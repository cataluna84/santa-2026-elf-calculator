#!/usr/bin/env python3
"""Prepare Wave 11 CP-SAT + deep Triwalk v5 private Kaggle 5xCPU batch across 250 puzzles
(Slice A: ALL 137 56-60b independent+mixed; Slice B: top 113 hardest shared+multiplicative),
push PRIVATE dataset (with offline cp313 ortools wheels), and launch all 5 strictly PRIVATE
CPU kernels (0.000h GPU quota)."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
import time
from pathlib import Path
from typing import Dict, List, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from kaggle_ops.common import (
    COMPETITION_SLUG,
    DEFAULT_GENERATED_DIR,
    DEFAULT_OUTPUTS_DIR,
    WORKSPACE_ROOT,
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

DATASET_SLUG = "santa-2026-cpsat-wave11"
DATASET_TITLE = "Santa 2026 CP-SAT Wave 11 Bundle"
BATCH_ID = "cpsat_wave11_w250"
NUM_SHARDS = 5
BASE_SEED = 11511

RUN_DIR = WORKSPACE_ROOT / "runs/kaggle_cpsat_wave11"
SNAP_DIR = WORKSPACE_ROOT / "kaggle_ops/staging/cpsat_wave11_snapshot"
WHEELS_SRC_DIR = WORKSPACE_ROOT / "kaggle_ops/staging/ortools_cp313_wheels"
WARMSTART_SRC = WORKSPACE_ROOT / "submissions/cleanroom_wave8_current.csv"
INIT_SNAPSHOT_PATH = RUN_DIR / "init_142442.csv"
SHARDS_FILE = RUN_DIR / "w11_250_shards.json"
MANIFEST_PATH = RUN_DIR / "batch_manifest.json"

POOL_SPECS: List[tuple[str, List[Path]]] = [
    (
        "pool_gpu_synth_v2_60b_cold.csv",
        [WORKSPACE_ROOT / "runs/kaggle_gpu_synth_v2_60b/im137_v2_60b_cold_all.csv"],
    ),
    (
        "pool_gpu_synth_v2_60b_bm.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_gpu_synth_v2_60b/shard_00/shard_bm.csv",
            WORKSPACE_ROOT / "runs/kaggle_gpu_synth_v2_60b/shard_01/shard_bm.csv",
        ],
    ),
    (
        "pool_gpu_synth_v2_60b_tw_a.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_gpu_synth_v2_60b/shard_00/shard_tw_a.csv",
            WORKSPACE_ROOT / "runs/kaggle_gpu_synth_v2_60b/shard_01/shard_tw_a.csv",
        ],
    ),
    (
        "pool_gpu_synth_v2_60b_tw_b.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_gpu_synth_v2_60b/shard_00/shard_tw_b.csv",
            WORKSPACE_ROOT / "runs/kaggle_gpu_synth_v2_60b/shard_01/shard_tw_b.csv",
        ],
    ),
    (
        "pool_bmitm_v3.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_bmitm_v3/im474_bmitm_v3_60s_best.csv",
            WORKSPACE_ROOT / "runs/bilinear_mitm_v3/sm510/sm510_bmitm_v3_15s_best.csv",
        ],
    ),
    (
        "pool_bmitm_v2_60s.csv",
        [WORKSPACE_ROOT / "runs/kaggle_bmitm_v2/im474_bmitm_v2_60s_best.csv"],
    ),
    (
        "pool_cuda_d2_v6_50s.csv",
        [WORKSPACE_ROOT / "runs/cuda_d2/kaggle_v6_50s_im474_final.csv"],
    ),
    (
        "pool_struct_v5_cold.csv",
        [WORKSPACE_ROOT / "runs/struct_v5/smm742_v5_cold.csv"],
    ),
    (
        "pool_struct_v5_best.csv",
        [WORKSPACE_ROOT / "runs/struct_v5/smm742_v5_best.csv"],
    ),
    (
        "pool_struct_v4_best.csv",
        [WORKSPACE_ROOT / "runs/struct_v4/sm510_v4_best.csv"],
    ),
    (
        "pool_struct_v3_final.csv",
        [WORKSPACE_ROOT / "runs/struct_solver/scored_v3_742_final.csv"],
    ),
    (
        "pool_cpsat_w9_w10.csv",
        [
            WORKSPACE_ROOT / "runs/cpsat_wave9/wave9_cpsat_best.csv",
            WORKSPACE_ROOT / "runs/kaggle_cpsat_wave10/im414_cpsat_tw5_best.csv",
        ],
    ),
    (
        "pool_triwalk_v5_60s.csv",
        [WORKSPACE_ROOT / "runs/kaggle_triwalk_v5/scored1000_tw5_60s_best.csv"],
    ),
    (
        "pool_triwalk_v4_60s.csv",
        [WORKSPACE_ROOT / "runs/triwalk/kaggle_v4_60s_scored.csv"],
    ),
]

RUNNER_SRC = r'''#!/usr/bin/env python3
"""Two-stage clean-room Kaggle CPU worker (Wave 11):
  Stage 0: Unpack bundled offline cp313 ortools wheels into /tmp/pydeps.
  Stage 1: Exact OR-Tools CP-SAT multi-lineage + bridge DAG recombination
           (20s/p, 4 threads, --bridges --max-bridges 40 --max-lineages 8).
  Stage 2: Deep Triwalk v5 memetic polish (60s/p, 4 threads, diverse multi-lineage pool).
"""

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


def load_csv_map(csv_path: Path) -> dict:
    out = {}
    if not csv_path.is_file():
        return out
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        header = next(reader, None)
        if not header:
            return out
        for row in reader:
            if len(row) >= 2 and row[0].strip():
                out[row[0].strip()] = row[1].strip()
    return out


def program_len(prog_json_str: str) -> int:
    try:
        arr = json.loads(prog_json_str)
        if isinstance(arr, list):
            return len(arr)
    except Exception:
        pass
    return 10**9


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


def run_subproc(cmd: list, cwd: Path, env: dict, timeout_sec: int) -> tuple:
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


def main() -> int:
    t_total = time.perf_counter()
    if len(sys.argv) < 2:
        print("Usage: cpsat_wave11_runner.py <shard_spec.json>", file=sys.stderr)
        return 2

    spec = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    shard_idx = int(spec["shard_index"])
    puzzle_ids = list(spec["puzzle_ids"])
    puzzles_csv = Path(spec["puzzles_csv"])
    work_dir = Path(spec["work_dir"])
    output_dir = Path(spec["output_dir"])
    threads = int(spec.get("threads", 4))
    seed = 11511 + shard_idx

    warmstart_csv = work_dir / "warmstart" / "init_142442.csv"
    if not warmstart_csv.is_file():
        raise FileNotFoundError(f"Missing warm-start CSV: {warmstart_csv}")
    warm_map = load_csv_map(warmstart_csv)

    all_pool_names = [
        "pool_gpu_synth_v2_60b_cold.csv",
        "pool_gpu_synth_v2_60b_bm.csv",
        "pool_gpu_synth_v2_60b_tw_a.csv",
        "pool_gpu_synth_v2_60b_tw_b.csv",
        "pool_bmitm_v3.csv",
        "pool_bmitm_v2_60s.csv",
        "pool_cuda_d2_v6_50s.csv",
        "pool_struct_v5_cold.csv",
        "pool_struct_v5_best.csv",
        "pool_struct_v4_best.csv",
        "pool_struct_v3_final.csv",
        "pool_cpsat_w9_w10.csv",
        "pool_triwalk_v5_60s.csv",
        "pool_triwalk_v4_60s.csv",
    ]
    pool_paths = [str(work_dir / "pools" / n) for n in all_pool_names if (work_dir / "pools" / n).is_file()]

    # Stage 0: Offline OR-Tools wheel setup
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
        f"[runner s{shard_idx:02d}] Stage 0 wheels={wheel_info['wheels_count']} "
        f"({wheel_info['elapsed_sec']}s) ortools_ok={ortools_ok} "
        f"info={chk_out.strip()!r} err={chk_err.strip()[-300:]!r}",
        flush=True,
    )

    ids_json_path = work_dir / f"shard_{shard_idx:02d}_ids.json"
    ids_json_path.write_text(json.dumps(puzzle_ids, indent=2) + "\n", encoding="utf-8")
    ids_txt_path = work_dir / f"shard_{shard_idx:02d}_ids.txt"
    ids_txt_path.write_text("\n".join(puzzle_ids) + "\n", encoding="utf-8")

    # Stage 1: Exact OR-Tools CP-SAT multi-lineage + bridge DAG recombination
    cpsat_raw_csv = work_dir / f"shard_{shard_idx:02d}_cpsat_raw.csv"
    cpsat_ckpt = work_dir / f"shard_{shard_idx:02d}_cpsat_ckpt.jsonl"
    cpsat_report_out = output_dir / f"shard_{shard_idx:02d}_cpsat_report.json"
    cpsat_out_csv = output_dir / f"shard_{shard_idx:02d}_cpsat.csv"
    sched_cli = work_dir / "cpp" / "scheduler" / "reg_sched_cli"

    cpsat_sources = ",".join([str(warmstart_csv)] + pool_paths)
    cpsat_rc = -1
    cpsat_timed_out = False
    cpsat_sec = 0.0
    cpsat_stdout = ""
    cpsat_stderr = ""

    if ortools_ok:
        cpsat_cmd = [
            sys.executable,
            "-m",
            "src.cpsat_recomb",
            "--puzzles", str(puzzles_csv),
            "--sources", cpsat_sources,
            "--ids", str(ids_json_path),
            "--out-csv", str(cpsat_raw_csv),
            "--out-report", str(cpsat_report_out),
            "--checkpoint-jsonl", str(cpsat_ckpt),
            "--bridges",
            "--max-bridges", "40",
            "--max-lineages", "8",
            "--time-limit", "20",
            "--workers", str(threads),
            "--jobs", "1",
            "--sched-cli", str(sched_cli),
        ]
        print(
            f"[runner s{shard_idx:02d}] Launching Stage 1 CP-SAT ({len(puzzle_ids)} puzzles, "
            f"20s/p, workers={threads}, bridges=40, max_lineages=8, sources={1 + len(pool_paths)})",
            flush=True,
        )
        cpsat_rc, cpsat_timed_out, cpsat_sec, cpsat_stdout, cpsat_stderr = run_subproc(
            cpsat_cmd, cwd=work_dir, env=sub_env, timeout_sec=2600
        )
        print(
            f"[runner s{shard_idx:02d}] Stage 1 CP-SAT done rc={cpsat_rc} "
            f"timed_out={cpsat_timed_out} elapsed={cpsat_sec}s",
            flush=True,
        )
    else:
        print(
            f"[runner s{shard_idx:02d}] WARNING: ortools unavailable; skipping Stage 1 CP-SAT and falling back to init!",
            flush=True,
        )

    # Harvest CP-SAT results (from raw CSV + checkpoint JSONL) and monotone-merge with warmstart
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

    init_total = 0
    cpsat_total = 0
    cpsat_improved = 0
    cpsat_equal_distinct = 0
    cpsat_rows = []
    cpsat_final_map = {}

    for pid in puzzle_ids:
        w_prog = warm_map[pid]
        w_len = program_len(w_prog)
        init_total += w_len

        c_prog = cpsat_cand.get(pid)
        c_len = program_len(c_prog) if c_prog is not None else 10**9
        # Preserve strict wins AND equal-length distinct crossed basins for Stage 2 Triwalk v5
        if c_prog is not None and c_len <= w_len and c_len <= 4096 and len(c_prog.encode("utf-8")) <= 131072:
            chosen = c_prog
            chosen_len = c_len
            if c_len < w_len:
                cpsat_improved += 1
            elif c_prog != w_prog:
                cpsat_equal_distinct += 1
        else:
            chosen = w_prog
            chosen_len = w_len

        cpsat_total += chosen_len
        cpsat_final_map[pid] = chosen
        cpsat_rows.append((pid, chosen))

    with cpsat_out_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["id", "program"])
        w.writerows(cpsat_rows)

    print(
        f"[runner s{shard_idx:02d}] Stage 1 summary: init={init_total} -> cpsat={cpsat_total} "
        f"(delta={cpsat_total - init_total}, improved={cpsat_improved}, eq_distinct={cpsat_equal_distinct})",
        flush=True,
    )

    # Stage 2: Deep Triwalk v5 memetic polish (60s/p, 4 threads, curated diverse multi-lineage pool CSVs)
    tw_pool_names = [
        "pool_gpu_synth_v2_60b_cold.csv",
        "pool_gpu_synth_v2_60b_bm.csv",
        "pool_gpu_synth_v2_60b_tw_b.csv",
        "pool_bmitm_v3.csv",
        "pool_bmitm_v2_60s.csv",
        "pool_cuda_d2_v6_50s.csv",
        "pool_struct_v5_cold.csv",
        "pool_struct_v5_best.csv",
        "pool_struct_v4_best.csv",
        "pool_struct_v3_final.csv",
        "pool_triwalk_v5_60s.csv",
        "pool_triwalk_v4_60s.csv",
    ]
    tw_pool_paths = [str(warmstart_csv)] + [
        str(work_dir / "pools" / n) for n in tw_pool_names if (work_dir / "pools" / n).is_file()
    ]

    tw_out_dir = work_dir / f"tw_out_{shard_idx:02d}"
    tw_out_dir.mkdir(parents=True, exist_ok=True)
    tw_raw_csv = work_dir / f"shard_{shard_idx:02d}_tw_raw.csv"
    tw_bin = work_dir / "triwalk_cli"

    tw_cmd = [
        str(tw_bin),
        "--puzzles", str(puzzles_csv),
        "--init", str(cpsat_out_csv),
        "--pool-csvs", ",".join(tw_pool_paths),
        "--ids", str(ids_txt_path),
        "--seconds-per-puzzle", "60",
        "--threads", str(threads),
        "--seed", str(seed),
        "--out-dir", str(tw_out_dir),
        "--out-csv", str(tw_raw_csv),
    ]
    print(
        f"[runner s{shard_idx:02d}] Launching Stage 2 Triwalk v5 ({len(puzzle_ids)} puzzles, "
        f"60s/p, threads={threads}, seed={seed}, pools={len(tw_pool_paths)})",
        flush=True,
    )
    tw_rc, tw_timed_out, tw_sec, tw_stdout, tw_stderr = run_subproc(
        tw_cmd, cwd=work_dir, env=sub_env, timeout_sec=2600
    )

    tw_summary_src = tw_out_dir / "summary.json"
    tw_summary = None
    if tw_summary_src.is_file():
        shutil.copy2(tw_summary_src, output_dir / f"shard_{shard_idx:02d}_tw_summary.json")
        try:
            tw_summary = json.loads(tw_summary_src.read_text(encoding="utf-8"))
        except Exception:
            tw_summary = None

    if tw_raw_csv.is_file():
        shutil.copy2(tw_raw_csv, output_dir / f"shard_{shard_idx:02d}_tw_raw.csv")

    tw_cand = load_csv_map(tw_raw_csv)
    for pid in puzzle_ids:
        jp = tw_out_dir / f"{pid}.json"
        if jp.is_file():
            try:
                obj = json.loads(jp.read_text(encoding="utf-8"))
                prog = obj.get("program")
                if isinstance(prog, list) and obj.get("valid", True):
                    pstr = json.dumps(prog, separators=(",", ":"))
                    if pid not in tw_cand or len(prog) < program_len(tw_cand[pid]):
                        tw_cand[pid] = pstr
            except Exception:
                pass

    # Monotone merge (init, cpsat, tw)
    final_total = 0
    tw_improved_vs_cpsat = 0
    total_improved_vs_init = 0
    tw_fallback = 0
    final_rows = []

    for pid in puzzle_ids:
        w_prog = warm_map[pid]
        w_len = program_len(w_prog)
        c_prog = cpsat_final_map[pid]
        c_len = program_len(c_prog)
        t_prog = tw_cand.get(pid)
        t_len = program_len(t_prog) if t_prog is not None else 10**9

        base_prog, base_len = (c_prog, c_len) if c_len <= w_len else (w_prog, w_len)
        if t_prog is not None and t_len <= base_len and t_len <= 4096 and len(t_prog.encode("utf-8")) <= 131072:
            chosen = t_prog
            chosen_len = t_len
            if t_len < c_len:
                tw_improved_vs_cpsat += 1
        else:
            chosen = base_prog
            chosen_len = base_len
            tw_fallback += 1

        if chosen_len < w_len:
            total_improved_vs_init += 1
        final_total += chosen_len
        final_rows.append((pid, chosen))

    tw_out_csv = output_dir / f"shard_{shard_idx:02d}_tw.csv"
    with tw_out_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["id", "program"])
        w.writerows(final_rows)

    stats = {
        "shard_index": shard_idx,
        "seed": seed,
        "puzzle_count": len(puzzle_ids),
        "ortools_ok": ortools_ok,
        "ortools_check_stdout": chk_out.strip(),
        "ortools_check_stderr": chk_err.strip()[-500:],
        "wheel_info": wheel_info,
        "init_total_ops": init_total,
        "cpsat_total_ops": cpsat_total,
        "cpsat_delta_ops": cpsat_total - init_total,
        "cpsat_improved_puzzles": cpsat_improved,
        "cpsat_equal_distinct_puzzles": cpsat_equal_distinct,
        "cpsat_rc": cpsat_rc,
        "cpsat_timed_out": cpsat_timed_out,
        "cpsat_elapsed_sec": cpsat_sec,
        "final_total_ops": final_total,
        "tw_delta_vs_cpsat": final_total - cpsat_total,
        "total_delta_ops": final_total - init_total,
        "tw_improved_vs_cpsat": tw_improved_vs_cpsat,
        "total_improved_vs_init": total_improved_vs_init,
        "tw_fallback_puzzles": tw_fallback,
        "tw_rc": tw_rc,
        "tw_timed_out": tw_timed_out,
        "tw_elapsed_sec": tw_sec,
        "total_elapsed_sec": round(time.perf_counter() - t_total, 2),
        "cpsat_stdout_tail": cpsat_stdout[-4000:],
        "cpsat_stderr_tail": cpsat_stderr[-2000:],
        "tw_stdout_tail": tw_stdout[-4000:],
        "tw_stderr_tail": tw_stderr[-2000:],
        "tw_summary": tw_summary,
    }
    stats_path = output_dir / f"shard_{shard_idx:02d}_stats.json"
    stats_path.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")

    print(
        f"[runner s{shard_idx:02d}] DONE n={len(puzzle_ids)} init={init_total} -> cpsat={cpsat_total} "
        f"(d={cpsat_total - init_total}) -> final={final_total} (d_tw={final_total - cpsat_total}, "
        f"d_tot={final_total - init_total}) imp={total_improved_vs_init} "
        f"cpsat_rc={cpsat_rc} tw_rc={tw_rc} elapsed={stats['total_elapsed_sec']}s",
        flush=True,
    )
    return 0 if (tw_rc == 0 and not tw_timed_out and (not ortools_ok or (cpsat_rc == 0 and not cpsat_timed_out))) else 1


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


def build_shards_and_snapshot() -> tuple[list[dict], dict]:
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    puzzles = load_puzzles(WORKSPACE_ROOT / "data/puzzles.csv")
    meta = json.loads((WORKSPACE_ROOT / "benchmarks/scored_metadata.json").read_text(encoding="utf-8"))["puzzles"]

    warm_all = _load_csv_filtered(WARMSTART_SRC, allowed=None)
    if len(warm_all) != 1000:
        raise ValueError(f"Expected 1000 rows in {WARMSTART_SRC}, got {len(warm_all)}")
    warm_total_1000 = sum(len(json.loads(v)) for v in warm_all.values())
    print(f"[INIT] Warmstart store head: {len(warm_all)} puzzles, {warm_total_1000:,} ops", flush=True)

    # Snapshot full 1000-row warmstart locally
    _write_csv_map(INIT_SNAPSHOT_PATH, [(pid, warm_all[pid]) for pid in sorted(warm_all.keys())])

    # Slice A (137p): ALL independent (60) + mixed (77) puzzles with max(targets).bit_length() >= 56
    slice_a = []
    sm_candidates = []
    for pid, p in puzzles.items():
        fam = meta[pid]["predicted_family"]
        mb = max(p.targets).bit_length()
        nt = len(set(p.targets))
        init_len = len(json.loads(warm_all[pid]))
        rec = {
            "id": pid,
            "family": fam,
            "max_bits": mb,
            "targets": nt,
            "init_len": init_len,
            "excess_ops": init_len - nt,
        }
        if fam in ("independent", "mixed") and mb >= 56:
            rec["slice"] = "A_60b_im"
            slice_a.append(rec)
        elif fam in ("shared", "multiplicative"):
            rec["slice"] = "B_hard_sm"
            sm_candidates.append(rec)

    sm_candidates.sort(key=lambda x: (x["excess_ops"], x["init_len"], x["id"]), reverse=True)
    slice_b = sm_candidates[:113]

    a_ind = sum(1 for x in slice_a if x["family"] == "independent")
    a_mix = sum(1 for x in slice_a if x["family"] == "mixed")
    b_shd = sum(1 for x in slice_b if x["family"] == "shared")
    b_mul = sum(1 for x in slice_b if x["family"] == "multiplicative")

    if len(slice_a) != 137 or a_ind != 60 or a_mix != 77:
        raise RuntimeError(f"Unexpected Slice A count: total={len(slice_a)} ind={a_ind} mix={a_mix}")
    if len(slice_b) != 113:
        raise RuntimeError(f"Unexpected Slice B count: total={len(slice_b)}")

    target_items = slice_a + slice_b
    if len({x["id"] for x in target_items}) != 250:
        raise RuntimeError(f"Expected 250 unique target puzzles, got {len({x['id'] for x in target_items})}")

    # Stratified round-robin dealing by (slice, family, init_len, id) into 5 balanced 50-puzzle shards
    fam_rank = {"independent": 3, "mixed": 2, "shared": 1, "multiplicative": 0}
    target_items.sort(
        key=lambda x: (1 if x["slice"] == "A_60b_im" else 0, fam_rank[x["family"]], x["init_len"], x["id"]),
        reverse=True,
    )
    buckets: list[list[dict]] = [[] for _ in range(NUM_SHARDS)]
    for idx, item in enumerate(target_items):
        buckets[idx % NUM_SHARDS].append(item)

    shards = []
    for si, b in enumerate(buckets):
        shards.append({
            "shard_index": si,
            "seed": BASE_SEED + si,
            "puzzle_count": len(b),
            "slice_a_count": sum(1 for x in b if x["slice"] == "A_60b_im"),
            "slice_b_count": sum(1 for x in b if x["slice"] == "B_hard_sm"),
            "ind_count": sum(1 for x in b if x["family"] == "independent"),
            "mix_count": sum(1 for x in b if x["family"] == "mixed"),
            "shared_count": sum(1 for x in b if x["family"] == "shared"),
            "mult_count": sum(1 for x in b if x["family"] == "multiplicative"),
            "total_targets": sum(x["targets"] for x in b),
            "init_total_ops": sum(x["init_len"] for x in b),
            "puzzle_ids": [x["id"] for x in b],
            "puzzle_slices": {x["id"]: x["slice"] for x in b},
        })
    SHARDS_FILE.write_text(json.dumps(shards, indent=2) + "\n", encoding="utf-8")
    for s in shards:
        print(
            f"[SHARD {s['shard_index']:02d}] n={s['puzzle_count']} "
            f"(A={s['slice_a_count']}[ind={s['ind_count']},mix={s['mix_count']}], "
            f"B={s['slice_b_count']}[shd={s['shared_count']},mul={s['mult_count']}]) "
            f"T={s['total_targets']} init_ops={s['init_total_ops']:,} seed={s['seed']}",
            flush=True,
        )

    target_set = {x["id"] for x in target_items}

    # Build clean staging snapshot
    if SNAP_DIR.exists():
        shutil.rmtree(SNAP_DIR)
    for sub in ("cpp/include", "cpp/scheduler", "cpp/triwalk", "src", "warmstart", "pools", "wheels"):
        (SNAP_DIR / sub).mkdir(parents=True, exist_ok=True)

    # C++20 sources (verifier + reg_sched_cli + triwalk v5)
    shutil.copy2(WORKSPACE_ROOT / "cpp/include/verifier.hpp", SNAP_DIR / "cpp/include/verifier.hpp")
    for fname in ("Makefile", "reg_sched.hpp", "reg_sched_cli.cpp"):
        shutil.copy2(WORKSPACE_ROOT / "cpp/scheduler" / fname, SNAP_DIR / "cpp/scheduler" / fname)

    triwalk_src = WORKSPACE_ROOT / "cpp/triwalk"
    for fname in (
        "Makefile",
        "io.hpp",
        "value_set.hpp",
        "factor_collapse.hpp",
        "cross_merge.hpp",
        "rebuilder.hpp",
        "hub_insert.hpp",
        "memetic_cross.hpp",
        "seeder.hpp",
        "engine.hpp",
        "triwalk_cli.cpp",
    ):
        shutil.copy2(triwalk_src / fname, SNAP_DIR / "cpp/triwalk" / fname)

    # Python sources for CP-SAT recombination
    for fname in ("__init__.py", "verifier.py", "cpsat_recomb.py", "scheduler_cpsat.py"):
        shutil.copy2(WORKSPACE_ROOT / "src" / fname, SNAP_DIR / "src" / fname)

    # Offline cp313 manylinux wheels for ortools + deps
    wheels = sorted(WHEELS_SRC_DIR.glob("*.whl"))
    if len(wheels) < 5:
        raise FileNotFoundError(f"Expected >=5 wheels in {WHEELS_SRC_DIR}, found {[w.name for w in wheels]}")
    for whl in wheels:
        shutil.copy2(whl, SNAP_DIR / "wheels" / whl.name)

    # Warmstart CSV (250 target puzzles, verified)
    warm_250_rows = []
    for pid in sorted(target_set):
        vr = verify_program(puzzles[pid], warm_all[pid], program_json=warm_all[pid])
        if not vr.valid:
            raise RuntimeError(f"Warmstart invalid on {pid}: {vr.error}")
        warm_250_rows.append((pid, warm_all[pid]))
    _write_csv_map(SNAP_DIR / "warmstart/init_142442.csv", warm_250_rows)

    # Curated verified multi-lineage pool CSVs (filtered strictly to 250 target IDs)
    pool_summary = {}
    for pool_name, src_list in POOL_SPECS:
        merged: Dict[str, str] = {}
        merged_len: Dict[str, int] = {}
        for sp in src_list:
            if not sp.is_file():
                print(f"[POOL WARN] optional missing source skipped: {sp}", flush=True)
                continue
            m = _load_csv_filtered(sp, allowed=target_set)
            for pid, pstr in m.items():
                vr = verify_program(puzzles[pid], pstr, program_json=pstr)
                if not vr.valid:
                    raise RuntimeError(f"Invalid program in pool {pool_name} ({sp}) for {pid}: {vr.error}")
                if pid not in merged or vr.length < merged_len[pid]:
                    merged[pid] = pstr
                    merged_len[pid] = vr.length
        rows = [(pid, merged[pid]) for pid in sorted(merged.keys())]
        _write_csv_map(SNAP_DIR / "pools" / pool_name, rows)
        pool_summary[pool_name] = len(rows)
        print(f"[POOL] {pool_name:30s}: {len(rows):3d} verified rows", flush=True)

    runner_path = SNAP_DIR / "cpsat_wave11_runner.py"
    runner_path.write_text(RUNNER_SRC, encoding="utf-8")
    runner_path.chmod(0o755)

    meta_summary = {
        "warmstart_1000_ops": warm_total_1000,
        "target_250_ops": sum(x["init_len"] for x in target_items),
        "slice_a_count": len(slice_a),
        "slice_a_ind_count": a_ind,
        "slice_a_mix_count": a_mix,
        "slice_a_ops": sum(x["init_len"] for x in slice_a),
        "slice_b_count": len(slice_b),
        "slice_b_shared_count": b_shd,
        "slice_b_mult_count": b_mul,
        "slice_b_ops": sum(x["init_len"] for x in slice_b),
        "slice_b_excess_min": slice_b[-1]["excess_ops"],
        "slice_b_excess_max": slice_b[0]["excess_ops"],
        "pool_counts": pool_summary,
        "wheels": [w.name for w in wheels],
    }
    return shards, meta_summary


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-package", action="store_true")
    parser.add_argument("--package-only", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Build snapshot and stage dataset locally without pushing")
    args = parser.parse_args()

    username = get_username()
    dataset_ref = f"{username}/{DATASET_SLUG}"
    quota_before = get_quota_summary()
    print(f"[QUOTA BEFORE] GPU used={quota_before['resources']['GPU']['used_hours']}h", flush=True)

    shards, snap_meta = build_shards_and_snapshot()

    pkg_info = None
    if not args.skip_package:
        staged = build_staged_dataset(
            slug=DATASET_SLUG,
            title=DATASET_TITLE,
            username=username,
            includes=["cpp", "src", "warmstart", "pools", "wheels", "cpsat_wave11_runner.py"],
            workspace_root=SNAP_DIR,
        )
        print(
            f"[PKG] staged {staged['file_count']} files, {staged['tar_bytes'] / 1e6:.2f} MB, "
            f"sha256={staged['tar_sha256'][:16]}...",
            flush=True,
        )
        if args.dry_run:
            print("[DRY-RUN] Stopping before Kaggle upload.")
            return 0
        pushed = push_private_dataset(
            stage_dir=Path(str(staged["stage_dir"])),
            dataset_ref=dataset_ref,
            version_notes=(
                "Wave 11 clean-room CP-SAT (20s/p, 40 bridges, 8 lineages) + deep Triwalk v5 (60s/p) "
                "bundle (250 puzzles: 137 56-60b ind+mix + 113 hardest shared+mult, 14 curated pools + "
                "init_142442 + offline cp313 ortools 9.15.6755 wheels)"
            ),
            wait_ready=True,
            wait_timeout=240,
        )
        if not pushed.get("is_private"):
            raise RuntimeError(f"PRIVACY VIOLATION: dataset {dataset_ref} is not private!")
        print(
            f"[PKG] pushed {dataset_ref} v{pushed['version_number']} private={pushed['is_private']} "
            f"status={pushed['status']} upload={pushed['upload_sec']}s wait={pushed['ready_wait_sec']}s",
            flush=True,
        )
        pkg_info = {"staged": staged, "pushed": pushed}

    if args.package_only or args.dry_run:
        return 0

    batch_gen_dir = DEFAULT_GENERATED_DIR / BATCH_ID
    batch_gen_dir.mkdir(parents=True, exist_ok=True)
    batch_out_dir = RUN_DIR
    batch_out_dir.mkdir(parents=True, exist_ok=True)

    manifest = {
        "batch_id": BATCH_ID,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "mode": "cpu",
        "dataset_ref": dataset_ref,
        "competition_slug": COMPETITION_SLUG,
        "total_puzzles": 250,
        "num_workers": len(shards),
        "base_seed": BASE_SEED,
        "cpsat_time_limit_sec": 20,
        "cpsat_max_bridges": 40,
        "cpsat_max_lineages": 8,
        "triwalk_seconds_per_puzzle": 60,
        "output_dir": str(batch_out_dir),
        "quota_before": quota_before,
        "snapshot_meta": snap_meta,
        "package": pkg_info,
        "workers": [],
    }

    build_cmd = (
        "g++ -O3 -std=c++20 -march=native -pthread "
        "-I/tmp/santa_work/cpp/scheduler "
        "/tmp/santa_work/cpp/scheduler/reg_sched_cli.cpp "
        "-o /tmp/santa_work/cpp/scheduler/reg_sched_cli && "
        "g++ -O3 -std=c++20 -march=native -fopenmp -pthread "
        "-I/tmp/santa_work/cpp/include -I/tmp/santa_work/cpp/scheduler "
        "/tmp/santa_work/cpp/triwalk/triwalk_cli.cpp "
        "-o /tmp/santa_work/triwalk_cli"
    )
    run_cmd = "python3 /tmp/santa_work/cpsat_wave11_runner.py {shard_spec}"

    import kaggle

    for shard in shards:
        si = int(shard["shard_index"])
        slug_tail = f"santa-2026-cpsat-wave11-shard-{si:02d}"
        kernel_ref = f"{username}/{slug_tail}"
        title = slugify_title_from_slug(slug_tail)
        worker_dir = batch_gen_dir / f"shard_{si:02d}"
        worker_dir.mkdir(parents=True, exist_ok=True)

        worker_cfg = {
            "batch_id": BATCH_ID,
            "shard_index": si,
            "num_shards": len(shards),
            "split": "scored",
            "puzzle_ids": shard["puzzle_ids"],
            "mode": "cpu",
            "threads": 4,
            "time_budget_sec": 7200,
            "build_timeout_sec": 600,
            "competition_slug": COMPETITION_SLUG,
            "dataset_ref": dataset_ref,
            "build_cmd": build_cmd,
            "run_cmd": run_cmd,
        }
        (worker_dir / "worker.py").write_text(render_worker_script(worker_cfg), encoding="utf-8")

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
        (worker_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

        t0 = time.perf_counter()
        resp = kaggle.api.kernels_push(str(worker_dir), timeout=None, acc=None, no_run=False)
        push_sec = round(time.perf_counter() - t0, 3)

        rec = {
            "shard_index": si,
            "seed": shard["seed"],
            "kernel_ref": kernel_ref,
            "worker_dir": str(worker_dir),
            "puzzle_count": shard["puzzle_count"],
            "slice_a_count": shard["slice_a_count"],
            "slice_b_count": shard["slice_b_count"],
            "ind_count": shard["ind_count"],
            "mix_count": shard["mix_count"],
            "shared_count": shard["shared_count"],
            "mult_count": shard["mult_count"],
            "total_targets": shard["total_targets"],
            "init_total_ops": shard["init_total_ops"],
            "puzzle_ids": shard["puzzle_ids"],
            "puzzle_slices": shard["puzzle_slices"],
            "push_sec": push_sec,
            "pushed": False,
            "completed": False,
            "failed": False,
            "push_error": None,
        }

        if resp is None or getattr(resp, "error", None):
            err = getattr(resp, "error", "unknown push error")
            rec["push_error"] = str(err)
            print(f"[PUSH s{si:02d}] REJECTED ({push_sec}s): {err}", flush=True)
        else:
            server_meta = verify_kernel_private_on_server(kernel_ref)
            if not server_meta["is_private"]:
                raise RuntimeError(f"PRIVACY VIOLATION on {kernel_ref}!")
            if server_meta["enable_gpu"]:
                raise RuntimeError(f"GPU VIOLATION on {kernel_ref}: enable_gpu=True!")
            if server_meta["enable_internet"]:
                raise RuntimeError(f"INTERNET VIOLATION on {kernel_ref}: enable_internet=True!")
            rec["pushed"] = True
            rec["version_number"] = getattr(resp, "versionNumber", None) or server_meta["current_version_number"]
            rec["server_metadata"] = server_meta
            rec["pushed_at_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            print(
                f"[PUSH s{si:02d}] OK v{rec['version_number']} private={server_meta['is_private']} "
                f"gpu={server_meta['enable_gpu']} net={server_meta['enable_internet']} "
                f"({push_sec}s, n={rec['puzzle_count']}, seed={rec['seed']})",
                flush=True,
            )

        manifest["workers"].append(rec)
        MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    # Mirror manifest under kaggle_ops/outputs/<batch_id>/
    mirror_dir = DEFAULT_OUTPUTS_DIR / BATCH_ID
    mirror_dir.mkdir(parents=True, exist_ok=True)
    (mirror_dir / "batch_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    pushed_cnt = sum(1 for w in manifest["workers"] if w["pushed"])
    print(f"[LAUNCH DONE] pushed={pushed_cnt}/{len(shards)} manifest={MANIFEST_PATH}", flush=True)
    return 0 if pushed_cnt == len(shards) else 1


if __name__ == "__main__":
    raise SystemExit(main())
