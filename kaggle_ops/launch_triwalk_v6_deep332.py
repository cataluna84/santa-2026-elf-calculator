#!/usr/bin/env python3
"""Stage 344 target puzzles (Slice A: 267 shared+mult >=45b; Slice B: 77 mixed >=56b; 0% overlap with <=55b ind+mix),
curated multi-lineage pools + offline cp313 ortools wheels, push PRIVATE Kaggle dataset
cataluna84/santa-2026-triwalk-v6-deep332, and launch 5 concurrent strictly PRIVATE Kaggle CPU shards
running Stage 1 (Triwalk v6 150s/120s) -> Stage 2 (CP-SAT 15s) -> Stage 3 (targeted Triwalk v6 30s polish)."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Sequence

WORKSPACE_ROOT = Path("/home/cataluna84/Documents/Workspace/santa_2026_kaggle")
sys.path.insert(0, str(WORKSPACE_ROOT))

from kaggle_ops.common import (
    COMPETITION_SLUG,
    DEFAULT_GENERATED_DIR,
    DEFAULT_OUTPUTS_DIR,
    enforce_private_kernel_metadata,
    get_quota_summary,
    get_username,
    slugify_title_from_slug,
    verify_kernel_private_on_server,
)
from kaggle_ops.package_dataset import build_staged_dataset, push_private_dataset
from kaggle_ops.worker_template import render_worker_script
from src.verifier import load_puzzles, verify_program

csv.field_size_limit(16 * 1024 * 1024)

DATASET_SLUG = "santa-2026-triwalk-v6-deep332"
DATASET_TITLE = "Santa 2026 Triwalk v6 Deep332"
BATCH_ID = "triwalk_v6_deep332"
BASE_SEED = 8100
S3_BASE_SEED = 8200
NUM_SHARDS = 5
SLICE_A_SEC = 150
SLICE_B_SEC = 120
CPSAT_SEC = 15
S3_POLISH_SEC = 30

RUN_DIR = WORKSPACE_ROOT / "runs/kaggle_triwalk_v6_deep332"
SNAP_DIR = WORKSPACE_ROOT / "kaggle_ops/staging/triwalk_v6_deep332_snapshot"
WHEELS_SRC_DIR = WORKSPACE_ROOT / "kaggle_ops/staging/ortools_cp313_wheels"
GEN_DIR = DEFAULT_GENERATED_DIR / BATCH_ID
INIT_SRC = WORKSPACE_ROOT / "submissions/cleanroom_wave8_current.csv"
INIT_DST = RUN_DIR / "init_142048.csv"
META_PATH = WORKSPACE_ROOT / "benchmarks/scored_metadata.json"

POOL_SPECS: List[tuple[str, List[Path]]] = [
    ("pool_01_init_142048.csv", [INIT_DST]),
    ("pool_02_tw6_sm510_best.csv", [WORKSPACE_ROOT / "runs/kaggle_triwalk_v6_sm510/sm510_tw6_best.csv"]),
    ("pool_03_struct_v4_v6.csv", [
        WORKSPACE_ROOT / "runs/struct_v4/sm510_v4_best.csv",
        WORKSPACE_ROOT / "runs/struct_v6/struct_v6_bench60_best.csv",
    ]),
    ("pool_15_triwalk_v4_60s.csv", [WORKSPACE_ROOT / "runs/triwalk/kaggle_v4_60s_scored.csv"]),
    ("pool_04_gpu_synth_v2_60b_cold.csv", [WORKSPACE_ROOT / "runs/kaggle_gpu_synth_v2_60b/im137_v2_60b_cold_all.csv"]),
    ("pool_05_gpu_synth_v2_60b_best.csv", [WORKSPACE_ROOT / "runs/kaggle_gpu_synth_v2_60b/im137_v2_60b_best.csv"]),
    (
        "pool_06_gpu_synth_v2_60b_bm.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_gpu_synth_v2_60b/shard_00/shard_bm.csv",
            WORKSPACE_ROOT / "runs/kaggle_gpu_synth_v2_60b/shard_01/shard_bm.csv",
        ],
    ),
    (
        "pool_07_bmitm_v3.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_bmitm_v3/im474_bmitm_v3_60s_best.csv",
            WORKSPACE_ROOT / "runs/bilinear_mitm_v3/sm510/sm510_bmitm_v3_15s_best.csv",
        ],
    ),
    ("pool_08_bmitm_v2_60s.csv", [WORKSPACE_ROOT / "runs/kaggle_bmitm_v2/im474_bmitm_v2_60s_best.csv"]),
    ("pool_09_struct_v5_best.csv", [WORKSPACE_ROOT / "runs/struct_v5/smm742_v5_best.csv"]),
    ("pool_10_struct_v5_cold.csv", [WORKSPACE_ROOT / "runs/struct_v5/smm742_v5_cold.csv"]),
    (
        "pool_11_cpsat_w9_w10.csv",
        [
            WORKSPACE_ROOT / "runs/cpsat_wave9/sm510_cpsat_best.csv",
            WORKSPACE_ROOT / "runs/kaggle_cpsat_wave10/im414_cpsat_tw5_best.csv",
        ],
    ),
    ("pool_12_cpsat_w11.csv", [WORKSPACE_ROOT / "runs/kaggle_cpsat_wave11/w11_250_best.csv"]),
    ("pool_13_triwalk_v5_raw.csv", [WORKSPACE_ROOT / "runs/kaggle_triwalk_v5/scored1000_tw5_60s_raw.csv"]),
    ("pool_14_cuda_d2_v6_50s.csv", [WORKSPACE_ROOT / "runs/cuda_d2/kaggle_v6_50s_im474_final.csv"]),
]

WORKER_RUNNER_SRC = r'''#!/usr/bin/env python3
"""Remote Kaggle CPU 3-stage worker for Triwalk v6 Deep332 + CP-SAT sweep:
  Stage 0: Compile reg_sched_cli and triwalk_v6 (-Wall -Wextra -Wpedantic -Werror), unpack offline cp313 ortools wheels.
  Stage 1: Deep Triwalk v6 (150s/p on Slice A shared+mult >=45b; 120s/p on Slice B mixed >=56b; 4 threads; fresh seed 8100+s).
  Stage 2: Exact OR-Tools CP-SAT multi-lineage + bridge recombination (15s/p, 4 threads, --bridges --max-bridges 40 --max-lineages 8).
  Stage 3: Targeted Triwalk v6 polish (30s/p, 4 threads, seed 8200+s) on puzzles where CP-SAT found a strictly shorter or equal-distinct crossed basin.
"""

from __future__ import annotations

import csv
import json
import os
import shutil
import signal
import stat
import subprocess
import sys
import time
import zipfile
from pathlib import Path

csv.field_size_limit(16 * 1024 * 1024)


def load_csv_map(csv_path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    if not csv_path.is_file():
        return out
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        r = csv.reader(f)
        hdr = next(r, None)
        if not hdr:
            return out
        for row in r:
            if len(row) >= 2 and row[0].strip():
                out[row[0].strip()] = row[1].strip()
    return out


def write_csv_rows(dst: Path, rows: list[tuple[str, str]]) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    with dst.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["id", "program"])
        w.writerows(rows)


def program_len(prog_json_str: str | None) -> int:
    if not prog_json_str:
        return 10**9
    try:
        arr = json.loads(prog_json_str)
        if isinstance(arr, list):
            return len(arr)
    except Exception:
        pass
    return 10**9


def is_sane_prog(prog_str: str | None, max_len: int) -> bool:
    if prog_str is None:
        return False
    ln = program_len(prog_str)
    return ln <= max_len and ln <= 4096 and len(prog_str.encode("utf-8")) <= 131072


def find_scored_puzzles_csv(hint: str | None = None) -> Path:
    if hint and Path(hint).is_file():
        return Path(hint)
    for c in (
        Path("/kaggle/input/competitions/santa-2026/puzzles.csv"),
        Path("/kaggle/input/santa-2026/puzzles.csv"),
    ):
        if c.is_file():
            return c
    for p in Path("/kaggle/input").rglob("puzzles.csv"):
        if p.is_file():
            return p
    raise FileNotFoundError("Could not locate puzzles.csv under /kaggle/input")


def unpack_wheels(wheels_dir: Path, target_dir: Path) -> dict:
    t0 = time.perf_counter()
    if target_dir.exists():
        shutil.rmtree(target_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    wheels = sorted(wheels_dir.glob("*.whl")) if wheels_dir.is_dir() else []
    extracted = []
    for whl in wheels:
        with zipfile.ZipFile(whl, "r") as zf:
            for member in zf.infolist():
                zf.extract(member, target_dir)
                out_path = target_dir / member.filename
                unix_mode = member.external_attr >> 16
                if unix_mode and out_path.exists() and not out_path.is_dir():
                    try:
                        os.chmod(out_path, unix_mode)
                    except OSError:
                        pass
        extracted.append(whl.name)
    for so_path in target_dir.rglob("*.so*"):
        if so_path.is_file():
            try:
                cur = so_path.stat().st_mode
                os.chmod(so_path, cur | stat.S_IRUSR | stat.S_IXUSR | stat.S_IRGRP | stat.S_IXGRP)
            except OSError:
                pass
    return {
        "wheels_count": len(extracted),
        "wheels": extracted,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }


def run_subproc(cmd: list[str], cwd: Path, env: dict, timeout_sec: int) -> tuple[int, bool, float, str, str]:
    t0 = time.perf_counter()
    timed_out = False
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        stdout, stderr = proc.communicate(timeout=timeout_sec)
        rc = proc.returncode
    except subprocess.TimeoutExpired:
        timed_out = True
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            stdout, stderr = proc.communicate(timeout=25)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            stdout, stderr = proc.communicate()
        rc = proc.returncode if proc.returncode is not None else -15
    return rc, timed_out, round(time.perf_counter() - t0, 2), stdout or "", stderr or ""


def harvest_triwalk_dir(raw_csv: Path, out_dir: Path, pids: list[str]) -> tuple[dict[str, str], dict[str, dict], dict | None]:
    cand = load_csv_map(raw_csv)
    meta: dict[str, dict] = {}
    for pid in pids:
        jp = out_dir / f"{pid}.json"
        if jp.is_file():
            try:
                obj = json.loads(jp.read_text(encoding="utf-8"))
                prog = obj.get("program")
                meta[pid] = {
                    k: obj.get(k)
                    for k in ("valid", "length", "init_length", "peak_live_regs", "elapsed_sec", "total_moves")
                }
                if isinstance(prog, list) and obj.get("valid", True):
                    pstr = json.dumps(prog, separators=(",", ":"))
                    if pid not in cand or len(prog) < program_len(cand[pid]):
                        cand[pid] = pstr
            except Exception:
                pass
    summary = None
    sp = out_dir / "summary.json"
    if sp.is_file():
        try:
            summary = json.loads(sp.read_text(encoding="utf-8"))
        except Exception:
            summary = None
    return cand, meta, summary


def main() -> int:
    t_total = time.perf_counter()
    if len(sys.argv) < 2:
        print("Usage: triwalk_v6_deep332_runner.py <shard_spec.json>", file=sys.stderr)
        return 2

    spec = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    shard_idx = int(spec["shard_index"])
    puzzle_ids = list(spec["puzzle_ids"])
    work_dir = Path(spec["work_dir"])
    output_dir = Path(spec["output_dir"])
    threads = int(spec.get("threads", 4))
    seed_s1 = 8100 + shard_idx
    seed_s3 = 8200 + shard_idx

    puzzles_csv = find_scored_puzzles_csv(spec.get("puzzles_csv"))
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load shard slice manifests (with family hints for Triwalk v6)
    shard_a_json = work_dir / f"shards/shard_{shard_idx:02d}_slice_a.json"
    shard_b_json = work_dir / f"shards/shard_{shard_idx:02d}_slice_b.json"
    shard_all_json = work_dir / f"shards/shard_{shard_idx:02d}_all_ids.json"
    slice_a_items = json.loads(shard_a_json.read_text(encoding="utf-8"))
    slice_b_items = json.loads(shard_b_json.read_text(encoding="utf-8"))
    slice_a_ids = [x["id"] for x in slice_a_items]
    slice_b_ids = [x["id"] for x in slice_b_items]
    fam_by_id = {x["id"]: x["family"] for x in (slice_a_items + slice_b_items)}

    warmstart_csv = work_dir / "warmstart/init_142048.csv"
    if not warmstart_csv.is_file():
        raise FileNotFoundError(f"Missing warm-start CSV: {warmstart_csv}")
    warm_map = load_csv_map(warmstart_csv)

    pool_files = sorted((work_dir / "pools").glob("pool_*.csv"))
    if not pool_files:
        raise FileNotFoundError("No pool_*.csv found under /tmp/santa_work/pools")
    pool_csvs_arg = ",".join(str(p) for p in pool_files)

    # Stage 0: Compile reg_sched_cli + triwalk_v6 (0-warning enforcement) & unpack offline ortools wheels
    sched_bin = work_dir / "cpp/scheduler/reg_sched_cli"
    v6_bin = work_dir / "triwalk_v6"
    build_logs = []

    sched_cmd = [
        "g++", "-O3", "-std=c++20", "-march=native", "-pthread",
        "-I", str(work_dir / "cpp/scheduler"),
        str(work_dir / "cpp/scheduler/reg_sched_cli.cpp"),
        "-o", str(sched_bin),
    ]
    s_rc, _, s_build_sec, s_out, s_err = run_subproc(sched_cmd, work_dir, os.environ.copy(), 300)
    build_logs.append(f"$ {' '.join(sched_cmd)}\nrc={s_rc} elapsed={s_build_sec}s\n{s_out}\n{s_err}\n")

    v6_cmd = [
        "g++", "-O3", "-std=c++20", "-march=native", "-fopenmp", "-pthread",
        "-Wall", "-Wextra", "-Wpedantic", "-Werror",
        "-o", str(v6_bin), "triwalk_cli.cpp",
    ]
    v_rc, _, v_build_sec, v_out, v_err = run_subproc(v6_cmd, work_dir / "cpp/triwalk_v6", os.environ.copy(), 300)
    build_logs.append(f"$ {' '.join(v6_cmd)}\nrc={v_rc} elapsed={v_build_sec}s\n{v_out}\n{v_err}\n")

    (output_dir / f"shard_{shard_idx:02d}_build.log").write_text("\n".join(build_logs), encoding="utf-8")
    print(
        f"[Stage 0 s{shard_idx:02d}] reg_sched rc={s_rc} ({s_build_sec}s) | "
        f"triwalk_v6 rc={v_rc} ({v_build_sec}s)",
        flush=True,
    )
    if s_rc != 0 or v_rc != 0:
        print("\n".join(build_logs)[-4000:], flush=True)
        raise RuntimeError(f"Compilation failed: reg_sched={s_rc}, triwalk_v6={v_rc}")

    pydeps_dir = Path("/tmp/pydeps")
    wheel_info = unpack_wheels(work_dir / "wheels", pydeps_dir)

    sub_env = os.environ.copy()
    prev_pp = sub_env.get("PYTHONPATH", "")
    sub_env["PYTHONPATH"] = f"{pydeps_dir}:{work_dir}" + (f":{prev_pp}" if prev_pp else "")
    sub_env["WANDB_MODE"] = "disabled"
    sub_env["WANDB_DISABLED"] = "true"
    sub_env["OMP_NUM_THREADS"] = str(threads)

    chk_rc, _, _, chk_out, chk_err = run_subproc(
        [
            sys.executable,
            "-c",
            "import sys, ortools; from ortools.sat.python import cp_model; "
            "print(f'python={sys.version.split()[0]} ortools={ortools.__version__}')",
        ],
        cwd=work_dir,
        env=sub_env,
        timeout_sec=30,
    )
    ortools_ok = (chk_rc == 0)
    print(
        f"[Stage 0 s{shard_idx:02d}] wheels={wheel_info['wheels_count']} ({wheel_info['elapsed_sec']}s) "
        f"ortools_ok={ortools_ok} info={chk_out.strip()!r}",
        flush=True,
    )

    # =========================================================================
    # Stage 1: Deep Triwalk v6 (Slice A: 150s/p; Slice B: 120s/p; 4 threads)
    # =========================================================================
    s1_a_dir = work_dir / f"s1_a_out_{shard_idx:02d}"
    s1_a_dir.mkdir(parents=True, exist_ok=True)
    s1_a_raw = work_dir / f"s1_a_raw_{shard_idx:02d}.csv"
    cmd_s1_a = [
        str(v6_bin),
        "--puzzles", str(puzzles_csv),
        "--init", str(warmstart_csv),
        "--ids", str(shard_a_json),
        "--seconds-per-puzzle", "150",
        "--threads", str(threads),
        "--seed", str(seed_s1),
        "--pool-csvs", pool_csvs_arg,
        "--out-dir", str(s1_a_dir),
        "--out-csv", str(s1_a_raw),
    ]
    print(
        f"[Stage 1A s{shard_idx:02d}] Triwalk v6 Slice A (n={len(slice_a_ids)}, 150s/p, "
        f"threads={threads}, seed={seed_s1}, pools={len(pool_files)})",
        flush=True,
    )
    s1a_rc, s1a_to, s1a_sec, s1a_out, s1a_err = run_subproc(cmd_s1_a, work_dir, sub_env, timeout_sec=3600)
    (output_dir / f"shard_{shard_idx:02d}_tw6_s1_a.log").write_text(
        f"$ {' '.join(cmd_s1_a)}\nrc={s1a_rc} timed_out={s1a_to} elapsed={s1a_sec}s\n\n=== STDOUT ===\n{s1a_out}\n\n=== STDERR ===\n{s1a_err}\n",
        encoding="utf-8",
    )
    s1a_cand, s1a_meta, s1a_sum = harvest_triwalk_dir(s1_a_raw, s1_a_dir, slice_a_ids)
    if s1a_sum is not None:
        (output_dir / f"shard_{shard_idx:02d}_tw6_s1_a_summary.json").write_text(
            json.dumps(s1a_sum, indent=2) + "\n", encoding="utf-8"
        )
    print(f"[Stage 1A s{shard_idx:02d}] done rc={s1a_rc} to={s1a_to} elapsed={s1a_sec}s", flush=True)

    s1_b_dir = work_dir / f"s1_b_out_{shard_idx:02d}"
    s1_b_dir.mkdir(parents=True, exist_ok=True)
    s1_b_raw = work_dir / f"s1_b_raw_{shard_idx:02d}.csv"
    cmd_s1_b = [
        str(v6_bin),
        "--puzzles", str(puzzles_csv),
        "--init", str(warmstart_csv),
        "--ids", str(shard_b_json),
        "--seconds-per-puzzle", "120",
        "--threads", str(threads),
        "--seed", str(seed_s1),
        "--pool-csvs", pool_csvs_arg,
        "--out-dir", str(s1_b_dir),
        "--out-csv", str(s1_b_raw),
    ]
    print(
        f"[Stage 1B s{shard_idx:02d}] Triwalk v6 Slice B (n={len(slice_b_ids)}, 120s/p, "
        f"threads={threads}, seed={seed_s1}, pools={len(pool_files)})",
        flush=True,
    )
    s1b_rc, s1b_to, s1b_sec, s1b_out, s1b_err = run_subproc(cmd_s1_b, work_dir, sub_env, timeout_sec=1800)
    (output_dir / f"shard_{shard_idx:02d}_tw6_s1_b.log").write_text(
        f"$ {' '.join(cmd_s1_b)}\nrc={s1b_rc} timed_out={s1b_to} elapsed={s1b_sec}s\n\n=== STDOUT ===\n{s1b_out}\n\n=== STDERR ===\n{s1b_err}\n",
        encoding="utf-8",
    )
    s1b_cand, s1b_meta, s1b_sum = harvest_triwalk_dir(s1_b_raw, s1_b_dir, slice_b_ids)
    if s1b_sum is not None:
        (output_dir / f"shard_{shard_idx:02d}_tw6_s1_b_summary.json").write_text(
            json.dumps(s1b_sum, indent=2) + "\n", encoding="utf-8"
        )
    print(f"[Stage 1B s{shard_idx:02d}] done rc={s1b_rc} to={s1b_to} elapsed={s1b_sec}s", flush=True)

    s1_cand = {**s1a_cand, **s1b_cand}
    init_total = 0
    s1_total = 0
    s1_improved = 0
    s1_fallback = 0
    s1_map: dict[str, str] = {}
    s1_rows: list[tuple[str, str]] = []

    for pid in puzzle_ids:
        w_prog = warm_map[pid]
        w_len = program_len(w_prog)
        init_total += w_len

        c_prog = s1_cand.get(pid)
        if is_sane_prog(c_prog, w_len):
            chosen = c_prog
            chosen_len = program_len(c_prog)
            if chosen_len < w_len:
                s1_improved += 1
        else:
            chosen = w_prog
            chosen_len = w_len
            s1_fallback += 1

        s1_total += chosen_len
        s1_map[pid] = chosen
        s1_rows.append((pid, chosen))

    # Immediate Stage 1 checkpoint to /kaggle/working/
    s1_out_csv = output_dir / "shard_tw6_s1.csv"
    write_csv_rows(s1_out_csv, s1_rows)
    print(
        f"[Stage 1 CKPT s{shard_idx:02d}] init={init_total} -> s1={s1_total} "
        f"(delta={s1_total - init_total}, imp={s1_improved}, fb={s1_fallback}) "
        f"t={round(s1a_sec + s1b_sec, 1)}s",
        flush=True,
    )

    # =========================================================================
    # Stage 2: Exact OR-Tools CP-SAT Recombination (15s/p, 4 threads, bridges=40, max_lineages=8)
    # =========================================================================
    cpsat_raw_csv = work_dir / f"shard_{shard_idx:02d}_cpsat_raw.csv"
    cpsat_ckpt = work_dir / f"shard_{shard_idx:02d}_cpsat_ckpt.jsonl"
    cpsat_report_out = output_dir / f"shard_{shard_idx:02d}_cpsat_report.json"
    cpsat_out_csv = output_dir / "shard_cpsat.csv"

    # Stage 1's brand-new Triwalk v6 basins FIRST, followed by warmstart + all curated historical lineages
    cpsat_sources = ",".join([str(s1_out_csv)] + [str(p) for p in pool_files])
    cpsat_rc = -1
    cpsat_to = False
    cpsat_sec = 0.0
    cpsat_out = ""
    cpsat_err = ""

    if ortools_ok:
        cpsat_cmd = [
            sys.executable,
            "-m",
            "src.cpsat_recomb",
            "--puzzles", str(puzzles_csv),
            "--sources", cpsat_sources,
            "--ids", str(shard_all_json),
            "--out-csv", str(cpsat_raw_csv),
            "--out-report", str(cpsat_report_out),
            "--checkpoint-jsonl", str(cpsat_ckpt),
            "--bridges",
            "--max-bridges", "40",
            "--max-lineages", "8",
            "--time-limit", "15",
            "--workers", str(threads),
            "--jobs", "1",
            "--sched-cli", str(sched_bin),
        ]
        print(
            f"[Stage 2 s{shard_idx:02d}] CP-SAT ({len(puzzle_ids)}p, 15s/p, workers={threads}, "
            f"bridges=40, max_lineages=8, sources={1 + len(pool_files)})",
            flush=True,
        )
        cpsat_rc, cpsat_to, cpsat_sec, cpsat_out, cpsat_err = run_subproc(
            cpsat_cmd, work_dir, sub_env, timeout_sec=2400
        )
        (output_dir / f"shard_{shard_idx:02d}_cpsat.log").write_text(
            f"$ {' '.join(cpsat_cmd)}\nrc={cpsat_rc} timed_out={cpsat_to} elapsed={cpsat_sec}s\n\n=== STDOUT ===\n{cpsat_out}\n\n=== STDERR ===\n{cpsat_err}\n",
            encoding="utf-8",
        )
        print(
            f"[Stage 2 s{shard_idx:02d}] done rc={cpsat_rc} to={cpsat_to} elapsed={cpsat_sec}s",
            flush=True,
        )
    else:
        print(f"[Stage 2 s{shard_idx:02d}] WARNING: ortools unavailable, skipping CP-SAT", flush=True)

    cpsat_cand = load_csv_map(cpsat_raw_csv)
    if cpsat_ckpt.is_file():
        with cpsat_ckpt.open("r", encoding="utf-8") as cf:
            for line in cf:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    pid = rec.get("id")
                    prog = rec.get("program")
                    if pid and rec.get("valid") and isinstance(prog, list):
                        pstr = json.dumps(prog, separators=(",", ":"))
                        if pid not in cpsat_cand or len(prog) < program_len(cpsat_cand[pid]):
                            cpsat_cand[pid] = pstr
                except Exception:
                    pass

    cpsat_total = 0
    cpsat_improved_vs_s1 = 0
    cpsat_eq_distinct_vs_s1 = 0
    cpsat_map: dict[str, str] = {}
    cpsat_rows: list[tuple[str, str]] = []
    s3_target_ids: list[str] = []

    for pid in puzzle_ids:
        b_prog = s1_map[pid]
        b_len = program_len(b_prog)
        c_prog = cpsat_cand.get(pid)
        if is_sane_prog(c_prog, b_len):
            chosen = c_prog
            chosen_len = program_len(c_prog)
            if chosen_len < b_len:
                cpsat_improved_vs_s1 += 1
                s3_target_ids.append(pid)
            elif chosen != b_prog:
                cpsat_eq_distinct_vs_s1 += 1
                s3_target_ids.append(pid)
        else:
            chosen = b_prog
            chosen_len = b_len
        cpsat_total += chosen_len
        cpsat_map[pid] = chosen
        cpsat_rows.append((pid, chosen))

    write_csv_rows(cpsat_out_csv, cpsat_rows)
    print(
        f"[Stage 2 CKPT s{shard_idx:02d}] s1={s1_total} -> cpsat={cpsat_total} "
        f"(d_cpsat={cpsat_total - s1_total}, imp={cpsat_improved_vs_s1}, "
        f"eq_distinct={cpsat_eq_distinct_vs_s1}, s3_targets={len(s3_target_ids)})",
        flush=True,
    )

    # =========================================================================
    # Stage 3: Targeted Triwalk v6 Polish (30s/p, 4 threads) on CP-SAT crossed basins
    # =========================================================================
    s3_rc = 0
    s3_to = False
    s3_sec = 0.0
    s3_out = ""
    s3_err = ""
    s3_sum = None
    s3_cand: dict[str, str] = {}
    s3_meta: dict[str, dict] = {}

    if s3_target_ids:
        s3_ids_json = work_dir / f"shard_{shard_idx:02d}_s3_ids.json"
        s3_ids_json.write_text(
            json.dumps([{"id": pid, "family": fam_by_id.get(pid, "")} for pid in s3_target_ids], indent=2) + "\n",
            encoding="utf-8",
        )
        s3_dir = work_dir / f"s3_out_{shard_idx:02d}"
        s3_dir.mkdir(parents=True, exist_ok=True)
        s3_raw = work_dir / f"s3_raw_{shard_idx:02d}.csv"
        s3_pools_arg = ",".join([str(s1_out_csv)] + [str(p) for p in pool_files])

        cmd_s3 = [
            str(v6_bin),
            "--puzzles", str(puzzles_csv),
            "--init", str(cpsat_out_csv),
            "--ids", str(s3_ids_json),
            "--seconds-per-puzzle", "30",
            "--threads", str(threads),
            "--seed", str(seed_s3),
            "--pool-csvs", s3_pools_arg,
            "--out-dir", str(s3_dir),
            "--out-csv", str(s3_raw),
        ]
        print(
            f"[Stage 3 s{shard_idx:02d}] Triwalk v6 targeted polish (n={len(s3_target_ids)}, 30s/p, "
            f"threads={threads}, seed={seed_s3})",
            flush=True,
        )
        s3_rc, s3_to, s3_sec, s3_out, s3_err = run_subproc(cmd_s3, work_dir, sub_env, timeout_sec=1200)
        (output_dir / f"shard_{shard_idx:02d}_tw6_s3.log").write_text(
            f"$ {' '.join(cmd_s3)}\nrc={s3_rc} timed_out={s3_to} elapsed={s3_sec}s\n\n=== STDOUT ===\n{s3_out}\n\n=== STDERR ===\n{s3_err}\n",
            encoding="utf-8",
        )
        s3_cand, s3_meta, s3_sum = harvest_triwalk_dir(s3_raw, s3_dir, s3_target_ids)
        if s3_sum is not None:
            (output_dir / f"shard_{shard_idx:02d}_tw6_s3_summary.json").write_text(
                json.dumps(s3_sum, indent=2) + "\n", encoding="utf-8"
            )
        print(f"[Stage 3 s{shard_idx:02d}] done rc={s3_rc} to={s3_to} elapsed={s3_sec}s", flush=True)
    else:
        print(f"[Stage 3 s{shard_idx:02d}] skipped (0 CP-SAT crossed targets)", flush=True)

    s3_total = 0
    s3_improved_vs_cpsat = 0
    total_improved_vs_init = 0
    s3_rows: list[tuple[str, str]] = []

    for pid in puzzle_ids:
        w_len = program_len(warm_map[pid])
        base_prog = cpsat_map[pid]
        base_len = program_len(base_prog)
        p_prog = s3_cand.get(pid)
        if is_sane_prog(p_prog, base_len):
            chosen = p_prog
            chosen_len = program_len(p_prog)
            if chosen_len < base_len:
                s3_improved_vs_cpsat += 1
        else:
            chosen = base_prog
            chosen_len = base_len
        if chosen_len < w_len:
            total_improved_vs_init += 1
        s3_total += chosen_len
        s3_rows.append((pid, chosen))

    s3_out_csv = output_dir / "shard_tw6_s3.csv"
    write_csv_rows(s3_out_csv, s3_rows)

    stats = {
        "shard_index": shard_idx,
        "seed_s1": seed_s1,
        "seed_s3": seed_s3,
        "puzzle_count": len(puzzle_ids),
        "slice_a_count": len(slice_a_ids),
        "slice_b_count": len(slice_b_ids),
        "reg_sched_build_sec": s_build_sec,
        "triwalk_v6_build_sec": v_build_sec,
        "ortools_ok": ortools_ok,
        "ortools_info": chk_out.strip(),
        "wheel_info": wheel_info,
        "pool_files": [p.name for p in pool_files],
        "init_total_ops": init_total,
        "s1_total_ops": s1_total,
        "s1_delta_ops": s1_total - init_total,
        "s1_improved_puzzles": s1_improved,
        "s1_fallback_puzzles": s1_fallback,
        "s1a_rc": s1a_rc,
        "s1a_timed_out": s1a_to,
        "s1a_elapsed_sec": s1a_sec,
        "s1b_rc": s1b_rc,
        "s1b_timed_out": s1b_to,
        "s1b_elapsed_sec": s1b_sec,
        "cpsat_total_ops": cpsat_total,
        "cpsat_delta_vs_s1": cpsat_total - s1_total,
        "cpsat_improved_vs_s1": cpsat_improved_vs_s1,
        "cpsat_eq_distinct_vs_s1": cpsat_eq_distinct_vs_s1,
        "cpsat_rc": cpsat_rc,
        "cpsat_timed_out": cpsat_to,
        "cpsat_elapsed_sec": cpsat_sec,
        "s3_target_count": len(s3_target_ids),
        "s3_target_ids": s3_target_ids,
        "s3_total_ops": s3_total,
        "s3_delta_vs_cpsat": s3_total - cpsat_total,
        "s3_improved_vs_cpsat": s3_improved_vs_cpsat,
        "s3_rc": s3_rc,
        "s3_timed_out": s3_to,
        "s3_elapsed_sec": s3_sec,
        "total_delta_ops": s3_total - init_total,
        "total_improved_vs_init": total_improved_vs_init,
        "total_elapsed_sec": round(time.perf_counter() - t_total, 2),
        "s1a_summary": s1a_sum,
        "s1b_summary": s1b_sum,
        "s3_summary": s3_sum,
    }
    (output_dir / f"shard_{shard_idx:02d}_stats.json").write_text(
        json.dumps(stats, indent=2) + "\n", encoding="utf-8"
    )

    print(
        f"[DONE s{shard_idx:02d}] n={len(puzzle_ids)} init={init_total} -> s1={s1_total} ({s1_total-init_total:+d}) "
        f"-> cpsat={cpsat_total} ({cpsat_total-s1_total:+d}) -> s3={s3_total} ({s3_total-cpsat_total:+d}) "
        f"| tot_delta={s3_total-init_total:+d} imp={total_improved_vs_init} elapsed={stats['total_elapsed_sec']}s",
        flush=True,
    )
    ok = (
        s1a_rc == 0 and not s1a_to
        and s1b_rc == 0 and not s1b_to
        and (not ortools_ok or (cpsat_rc == 0 and not cpsat_to))
        and s3_rc == 0 and not s3_to
    )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
'''


def _load_csv_filtered(path: Path, allowed: set[str] | None = None) -> Dict[str, str]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing required CSV: {path}")
    out: Dict[str, str] = {}
    with path.open("r", encoding="utf-8", newline="") as f:
        r = csv.reader(f)
        hdr = next(r, None)
        if hdr != ["id", "program"]:
            raise ValueError(f"Unexpected header in {path}: {hdr}")
        for row in r:
            if len(row) >= 2 and row[0].strip():
                pid = row[0].strip()
                if allowed is not None and pid not in allowed:
                    continue
                out[pid] = row[1].strip()
    return out


def _write_csv_map(dst: Path, rows: Sequence[tuple[str, str]]) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    with dst.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["id", "program"])
        w.writerows(rows)


def stage_local_artifacts() -> dict:
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    pools_dir = RUN_DIR / "pools"
    shards_dir = RUN_DIR / "shards"
    pools_dir.mkdir(parents=True, exist_ok=True)
    shards_dir.mkdir(parents=True, exist_ok=True)

    # 1. Snapshot cleanroom_wave8_current.csv -> init_142048.csv
    if not INIT_SRC.is_file():
        raise FileNotFoundError(f"Missing warmstart CSV: {INIT_SRC}")
    shutil.copy2(INIT_SRC, INIT_DST)
    init_map = _load_csv_filtered(INIT_DST, allowed=None)
    assert len(init_map) == 1000, f"Expected 1000 rows in {INIT_DST}, got {len(init_map)}"
    init_lens = {pid: len(json.loads(p)) for pid, p in init_map.items()}
    total_1000_ops = sum(init_lens.values())
    assert total_1000_ops == 142048, f"Expected 142,048 ops in store head, got {total_1000_ops}"

    # 2. Select Slice A (ALL shared+mult >=45b) and Slice B (ALL mixed >=56b)
    puzzles = load_puzzles(WORKSPACE_ROOT / "data/puzzles.csv")
    meta = json.loads(META_PATH.read_text(encoding="utf-8"))["puzzles"]

    slice_a = []
    slice_b = []
    im_le55 = set()
    for pid, p in puzzles.items():
        fam = meta[pid]["predicted_family"]
        mb = max(p.targets).bit_length()
        nt = len(set(p.targets))
        if fam in ("independent", "mixed") and mb <= 55:
            im_le55.add(pid)
        if fam in ("shared", "multiplicative") and mb >= 45:
            slice_a.append({
                "id": pid,
                "family": fam,
                "slice": "A_sm45",
                "max_bits": mb,
                "targets": nt,
                "init_len": init_lens[pid],
            })
        elif fam == "mixed" and mb >= 56:
            slice_b.append({
                "id": pid,
                "family": fam,
                "slice": "B_mix56",
                "max_bits": mb,
                "targets": nt,
                "init_len": init_lens[pid],
            })

    assert len(slice_b) == 77, f"Expected 77 Slice B mixed >=56b puzzles, got {len(slice_b)}"
    target_items = slice_a + slice_b
    target_set = {x["id"] for x in target_items}
    assert len(target_set) == len(target_items), "Duplicate IDs between Slice A and Slice B"
    assert len(target_set & im_le55) == 0, f"Non-zero overlap with <=55b ind+mix: {target_set & im_le55}"

    # 3. Sort descending by (family=='mixed', init_len, id) and deal round-robin into 5 balanced shards
    target_items.sort(
        key=lambda x: (1 if x["family"] == "mixed" else 0, x["init_len"], x["id"]),
        reverse=True,
    )
    buckets: list[list[dict]] = [[] for _ in range(NUM_SHARDS)]
    for idx, item in enumerate(target_items):
        buckets[idx % NUM_SHARDS].append(item)

    (RUN_DIR / "target_ids.txt").write_text("\n".join(x["id"] for x in target_items) + "\n", encoding="utf-8")

    shard_summaries = []
    for si, items in enumerate(buckets):
        a_items = [x for x in items if x["slice"] == "A_sm45"]
        b_items = [x for x in items if x["slice"] == "B_mix56"]
        pids = [x["id"] for x in items]

        (shards_dir / f"shard_{si:02d}_slice_a.json").write_text(
            json.dumps([{"id": x["id"], "family": x["family"]} for x in a_items], indent=2) + "\n",
            encoding="utf-8",
        )
        (shards_dir / f"shard_{si:02d}_slice_b.json").write_text(
            json.dumps([{"id": x["id"], "family": x["family"]} for x in b_items], indent=2) + "\n",
            encoding="utf-8",
        )
        (shards_dir / f"shard_{si:02d}_all_ids.json").write_text(
            json.dumps(pids, indent=2) + "\n",
            encoding="utf-8",
        )
        (shards_dir / f"shard_{si:02d}_ids.txt").write_text("\n".join(pids) + "\n", encoding="utf-8")

        fams = Counter(x["family"] for x in items)
        shard_summaries.append({
            "shard_index": si,
            "seed_s1": BASE_SEED + si,
            "seed_s3": S3_BASE_SEED + si,
            "count": len(items),
            "slice_a_count": len(a_items),
            "slice_b_count": len(b_items),
            "shared": fams["shared"],
            "multiplicative": fams["multiplicative"],
            "mixed": fams["mixed"],
            "init_ops": sum(x["init_len"] for x in items),
            "total_targets": sum(x["targets"] for x in items),
            "puzzle_ids": pids,
            "puzzle_slices": {x["id"]: x["slice"] for x in items},
        })

    # 4. Verify warmstart & curate compact verified multi-lineage pools filtered strictly to target_set
    for pid in sorted(target_set):
        vr = verify_program(puzzles[pid], init_map[pid], program_json=init_map[pid])
        if not vr.valid:
            raise RuntimeError(f"Warmstart invalid on {pid}: {vr.error}")

    for old_f in pools_dir.glob("pool_*.csv"):
        old_f.unlink()

    pool_summaries = []
    for dst_name, src_list in POOL_SPECS:
        merged: Dict[str, str] = {}
        merged_len: Dict[str, int] = {}
        used_sources = []
        for sp in src_list:
            if not sp.is_file():
                print(f"[POOL WARN] optional missing source skipped: {sp}", flush=True)
                continue
            used_sources.append(str(sp.relative_to(WORKSPACE_ROOT)))
            m = _load_csv_filtered(sp, allowed=target_set)
            for pid, pstr in m.items():
                vr = verify_program(puzzles[pid], pstr, program_json=pstr)
                if not vr.valid:
                    raise RuntimeError(f"Invalid program in pool {dst_name} ({sp}) for {pid}: {vr.error}")
                if pid not in merged or vr.length < merged_len[pid]:
                    merged[pid] = pstr
                    merged_len[pid] = vr.length
        rows = [(pid, merged[pid]) for pid in sorted(merged.keys())]
        out_p = pools_dir / dst_name
        _write_csv_map(out_p, rows)
        diff_from_init = sum(1 for pid, prog in rows if prog != init_map[pid])
        pool_summaries.append({
            "file": dst_name,
            "sources": used_sources,
            "rows": len(rows),
            "slice_a_rows": sum(1 for pid, _ in rows if meta[pid]["predicted_family"] in ("shared", "multiplicative")),
            "slice_b_rows": sum(1 for pid, _ in rows if meta[pid]["predicted_family"] == "mixed"),
            "diff_from_init": diff_from_init,
            "bytes": out_p.stat().st_size,
        })

    a_fams = Counter(x["family"] for x in slice_a)
    shards_manifest = {
        "batch_id": BATCH_ID,
        "dataset_slug": DATASET_SLUG,
        "init_csv": str(INIT_DST.relative_to(WORKSPACE_ROOT)),
        "init_1000_ops": total_1000_ops,
        "total_puzzles": len(target_items),
        "total_ops": sum(x["init_len"] for x in target_items),
        "slice_a_count": len(slice_a),
        "slice_a_shared": a_fams["shared"],
        "slice_a_mult": a_fams["multiplicative"],
        "slice_a_ops": sum(x["init_len"] for x in slice_a),
        "slice_b_count": len(slice_b),
        "slice_b_ops": sum(x["init_len"] for x in slice_b),
        "overlap_with_im_le55": 0,
        "pools": pool_summaries,
        "shards": shard_summaries,
    }
    (RUN_DIR / "shards_manifest.json").write_text(json.dumps(shards_manifest, indent=2) + "\n", encoding="utf-8")

    # 5. Prepare clean-room Kaggle dataset snapshot (competition puzzles.csv comes from competition_sources)
    if SNAP_DIR.exists():
        shutil.rmtree(SNAP_DIR)
    for sub in ("cpp/include", "cpp/scheduler", "cpp/triwalk_v6", "src", "warmstart", "pools", "shards", "wheels"):
        (SNAP_DIR / sub).mkdir(parents=True, exist_ok=True)

    shutil.copy2(WORKSPACE_ROOT / "cpp/include/verifier.hpp", SNAP_DIR / "cpp/include/verifier.hpp")
    for fname in ("Makefile", "reg_sched.hpp", "reg_sched_cli.cpp"):
        shutil.copy2(WORKSPACE_ROOT / "cpp/scheduler" / fname, SNAP_DIR / "cpp/scheduler" / fname)

    v6_src = WORKSPACE_ROOT / "cpp/triwalk_v6"
    for fname in (
        "Makefile", "io.hpp", "value_set.hpp", "factor_collapse.hpp", "cross_merge.hpp",
        "rebuilder.hpp", "hub_insert.hpp", "memetic_cross.hpp", "seeder.hpp",
        "mitm3_local.hpp", "internal_lll_hub.hpp", "midtree_rr.hpp",
        "engine.hpp", "triwalk_cli.cpp", "test_triwalk.cpp",
    ):
        src = v6_src / fname
        if not src.is_file():
            raise FileNotFoundError(f"Missing Triwalk v6 source: {src}")
        shutil.copy2(src, SNAP_DIR / "cpp/triwalk_v6" / fname)

    for fname in ("__init__.py", "verifier.py", "cpsat_recomb.py", "scheduler_cpsat.py"):
        shutil.copy2(WORKSPACE_ROOT / "src" / fname, SNAP_DIR / "src" / fname)

    wheels = sorted(WHEELS_SRC_DIR.glob("*.whl"))
    if len(wheels) < 5:
        raise FileNotFoundError(f"Expected >=5 offline cp313 ortools wheels in {WHEELS_SRC_DIR}, found {len(wheels)}")
    for whl in wheels:
        shutil.copy2(whl, SNAP_DIR / "wheels" / whl.name)

    _write_csv_map(
        SNAP_DIR / "warmstart/init_142048.csv",
        [(pid, init_map[pid]) for pid in sorted(target_set)],
    )
    for pf in sorted(pools_dir.glob("pool_*.csv")):
        shutil.copy2(pf, SNAP_DIR / "pools" / pf.name)
    for sf in sorted(shards_dir.glob("shard_*")):
        shutil.copy2(sf, SNAP_DIR / "shards" / sf.name)

    runner_path = SNAP_DIR / "triwalk_v6_deep332_runner.py"
    runner_path.write_text(WORKER_RUNNER_SRC, encoding="utf-8")
    runner_path.chmod(0o755)

    print(
        f"[STAGE] total={len(target_items)}p ({shards_manifest['total_ops']:,} ops) | "
        f"Slice A={len(slice_a)}p (shd={a_fams['shared']}, mul={a_fams['multiplicative']}, {shards_manifest['slice_a_ops']:,} ops) | "
        f"Slice B={len(slice_b)}p (mix=77, {shards_manifest['slice_b_ops']:,} ops) | "
        f"overlap_im_le55=0 | {len(pool_summaries)} pools ({sum(p['bytes'] for p in pool_summaries)/1e6:.2f} MB) | "
        f"{len(wheels)} wheels",
        flush=True,
    )
    for ss in shard_summaries:
        print(
            f"  shard {ss['shard_index']:02d} (s1={ss['seed_s1']}, s3={ss['seed_s3']}): "
            f"n={ss['count']} (A={ss['slice_a_count']}[shd={ss['shared']},mul={ss['multiplicative']}], "
            f"B={ss['slice_b_count']}[mix={ss['mixed']}]) ops={ss['init_ops']:,} T={ss['total_targets']}",
            flush=True,
        )
    for ps in pool_summaries:
        print(
            f"  pool {ps['file']:34s}: rows={ps['rows']:3d} (A={ps['slice_a_rows']:3d}, B={ps['slice_b_rows']:2d}) "
            f"diff_init={ps['diff_from_init']:3d} ({ps['bytes']/1e3:.1f} KB)",
            flush=True,
        )
    return shards_manifest


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage-only", action="store_true", help="Stage local artifacts & snapshot only")
    ap.add_argument("--package-only", action="store_true", help="Stage and push private dataset only")
    ap.add_argument("--skip-package", action="store_true", help="Skip dataset upload")
    ap.add_argument("--shards", default="0,1,2,3,4", help="Comma-separated shard indices to push")
    args = ap.parse_args()

    quota_before = get_quota_summary()
    print(f"[QUOTA BEFORE] GPU used={quota_before['resources']['GPU']['used_hours']}h", flush=True)

    shards_manifest = stage_local_artifacts()
    if args.stage_only:
        return 0

    username = get_username()
    dataset_ref = f"{username}/{DATASET_SLUG}"

    pkg_info = None
    if not args.skip_package:
        staged = build_staged_dataset(
            slug=DATASET_SLUG,
            title=DATASET_TITLE,
            username=username,
            includes=["cpp", "src", "warmstart", "pools", "shards", "wheels", "triwalk_v6_deep332_runner.py"],
            workspace_root=SNAP_DIR,
        )
        print(
            f"[PKG] staged {staged['file_count']} files, {staged['tar_bytes']/1e6:.2f} MB, "
            f"sha256={staged['tar_sha256'][:16]}...",
            flush=True,
        )
        pushed = push_private_dataset(
            stage_dir=Path(str(staged["stage_dir"])),
            dataset_ref=dataset_ref,
            version_notes=(
                "Clean-room Triwalk v6 (150s/120s) + CP-SAT (15s, 40 bridges, 8 lineages) + 30s polish "
                "across 344 puzzles (267 shared+mult >=45b + 77 mixed >=56b), 14 curated pools + offline cp313 ortools"
            ),
            wait_ready=True,
            wait_timeout=240,
        )
        if not pushed.get("is_private"):
            raise RuntimeError(f"PRIVACY VIOLATION: dataset {dataset_ref} is not private!")
        print(
            f"[PKG] PRIVATE dataset {dataset_ref} v{pushed['version_number']} "
            f"private={pushed['is_private']} status={pushed['status']} "
            f"upload={pushed['upload_sec']}s wait={pushed['ready_wait_sec']}s",
            flush=True,
        )
        pkg_info = {"staged": staged, "pushed": pushed}

    if args.package_only:
        return 0

    push_idxs = [int(x) for x in args.shards.split(",") if x.strip()]
    if len(push_idxs) > 5:
        raise ValueError(f"Refusing to push >5 concurrent CPU shards: {push_idxs}")

    GEN_DIR.mkdir(parents=True, exist_ok=True)
    RUN_DIR.mkdir(parents=True, exist_ok=True)

    import kaggle
    api = kaggle.api

    workers = []
    for ss in shards_manifest["shards"]:
        si = int(ss["shard_index"])
        pids = ss["puzzle_ids"]
        slug_tail = f"santa-2026-triwalk-v6-deep332-shard-{si:02d}"
        kernel_ref = f"{username}/{slug_tail}"
        title = slugify_title_from_slug(slug_tail)
        wdir = GEN_DIR / f"worker_{si:02d}"
        wdir.mkdir(parents=True, exist_ok=True)

        worker_cfg = {
            "batch_id": BATCH_ID,
            "shard_index": si,
            "num_shards": NUM_SHARDS,
            "split": "scored",
            "puzzle_ids": pids,
            "mode": "cpu",
            "threads": 4,
            "time_budget_sec": 9000,
            "build_timeout_sec": 300,
            "competition_slug": COMPETITION_SLUG,
            "dataset_ref": dataset_ref,
            "build_cmd": "true",
            "run_cmd": "python3 /tmp/santa_work/triwalk_v6_deep332_runner.py {shard_spec}",
        }
        (wdir / "worker.py").write_text(render_worker_script(worker_cfg), encoding="utf-8")

        meta = {
            "id": kernel_ref,
            "title": title,
            "code_file": "worker.py",
            "language": "python",
            "kernel_type": "script",
            "is_private": True,
            "enable_gpu": False,
            "enable_tpu": False,
            "enable_internet": False,
            "dataset_sources": [dataset_ref],
            "competition_sources": [COMPETITION_SLUG],
            "kernel_sources": [],
            "model_sources": [],
        }
        enforce_private_kernel_metadata(meta)
        (wdir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

        rec = {
            "shard_index": si,
            "seed_s1": ss["seed_s1"],
            "seed_s3": ss["seed_s3"],
            "kernel_ref": kernel_ref,
            "worker_dir": str(wdir),
            "puzzle_count": len(pids),
            "slice_a_count": ss["slice_a_count"],
            "slice_b_count": ss["slice_b_count"],
            "init_ops": ss["init_ops"],
            "shared": ss["shared"],
            "multiplicative": ss["multiplicative"],
            "mixed": ss["mixed"],
            "puzzle_ids": pids,
            "puzzle_slices": ss["puzzle_slices"],
            "pushed": False,
            "completed": False,
            "failed": False,
            "retries": 0,
        }

        if si in push_idxs:
            t0 = time.perf_counter()
            resp = api.kernels_push(str(wdir), timeout=None, acc=None, no_run=False)
            push_sec = round(time.perf_counter() - t0, 3)
            rec["push_sec"] = push_sec
            err = getattr(resp, "error", None) if resp is not None else "null response"
            if err:
                raise RuntimeError(f"Kernel push failed for {kernel_ref}: {err}")
            server_meta = verify_kernel_private_on_server(kernel_ref)
            if not server_meta.get("is_private"):
                raise RuntimeError(f"PRIVACY VIOLATION: {kernel_ref} is not private on server!")
            if server_meta.get("enable_gpu"):
                raise RuntimeError(f"QUOTA VIOLATION: {kernel_ref} has enable_gpu=True!")
            rec["pushed"] = True
            rec["version_number"] = (
                getattr(resp, "versionNumber", None)
                or getattr(resp, "version_number", None)
                or server_meta.get("current_version_number")
            )
            rec["server_metadata"] = server_meta
            rec["pushed_at_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            print(
                f"[PUSH s{si:02d}] PRIVATE CPU {kernel_ref} v{rec['version_number']} "
                f"is_private={server_meta['is_private']} gpu={server_meta['enable_gpu']} "
                f"net={server_meta['enable_internet']} ({push_sec}s, n={len(pids)}, s1={rec['seed_s1']})",
                flush=True,
            )

        workers.append(rec)

    manifest = {
        "batch_id": BATCH_ID,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "mode": "cpu",
        "enable_gpu": False,
        "enable_internet": False,
        "dataset_ref": dataset_ref,
        "competition_slug": COMPETITION_SLUG,
        "total_puzzles": shards_manifest["total_puzzles"],
        "slice_a_count": shards_manifest["slice_a_count"],
        "slice_b_count": shards_manifest["slice_b_count"],
        "num_workers": NUM_SHARDS,
        "base_seed_s1": BASE_SEED,
        "base_seed_s3": S3_BASE_SEED,
        "slice_a_sec": SLICE_A_SEC,
        "slice_b_sec": SLICE_B_SEC,
        "cpsat_sec": CPSAT_SEC,
        "s3_polish_sec": S3_POLISH_SEC,
        "output_dir": str(RUN_DIR),
        "quota_before": quota_before,
        "package": pkg_info,
        "workers": workers,
    }
    manifest_path = RUN_DIR / "batch_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    mirror_dir = DEFAULT_OUTPUTS_DIR / BATCH_ID
    mirror_dir.mkdir(parents=True, exist_ok=True)
    (mirror_dir / "batch_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    print(f"[LAUNCH DONE] pushed={sum(1 for w in workers if w['pushed'])}/{NUM_SHARDS} manifest={manifest_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
