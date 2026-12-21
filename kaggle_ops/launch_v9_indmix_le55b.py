#!/usr/bin/env python3
"""TASK-81: Long-budget Triwalk v9 CPU sweep on all 337 scored <=55b independent (182)
+ mixed (155) puzzles from frozen 139,772 store head.

Stages 5 balanced shards (~67-68 puzzles/shard, snake-balanced per bit-band & family by
init ops), curates 12 enriched diverse parent pools (including post-TASK-77/TASK-78 BM v4-Lean
DAGs), pushes strictly PRIVATE Kaggle dataset cataluna84/santa-2026-v9-indmix-le55b, and
launches 5 strictly PRIVATE 4-core CPU kernels
cataluna84/santa-2026-v9-indmix-le55b-shard-00..04 (enable_gpu=False, 0.000h GPU quota,
enable_tpu=False, enable_internet=False, server-verified is_private=True).

Solver: clean-room cpp/triwalk_v9 compiled remotely with strict -Wall -Wextra -Wpedantic -Werror:
  - Move 17F ON, Move 19 (soft_reg_cap=52) ON, Move 11 Memetic ON
  - Dead-move pruning ON on all ind+mix bands (TASK-73 / TASK-76 GO config + 17E pruning):
    --no-17d --no-17e --no-move18 --no-hub-insert
  - Proven bit-band discipline (TASK-65 / TASK-76):
    * sub40 (<=39b): 190s/p, Move 14-16 ON
    * 40_45 (40-45b): 190s/p, + --no-internal-lll --no-midtree-rr (Move 14 mitm3 ON)
    * 46_55 (46-55b): 210s/p, + --no-mitm3 --no-internal-lll --no-midtree-rr
  - Fresh per-shard seeds: 20268100 + shard_idx (distinct from TASK-76's 20261226+shard)
Warm-start: exact frozen snapshot of submissions/cleanroom_wave8_current.csv
(1,000 rows / 139,772 ops) as runs/kaggle_v9_indmix_le55b/init_139772.csv.
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Sequence

WORKSPACE_ROOT = Path("/home/cataluna84/Documents/Workspace/santa_2026_kaggle")
sys.path.insert(0, str(WORKSPACE_ROOT))

from kaggle_ops.common import (
    COMPETITION_SLUG,
    DEFAULT_GENERATED_DIR,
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

DATASET_SLUG = "santa-2026-v9-indmix-le55b"
DATASET_TITLE = "Santa 2026 V9 Indmix Le55b"
KERNEL_PREFIX = "santa-2026-v9-indmix-le55b-shard"
BATCH_ID = "v9_indmix_le55b"
NUM_SHARDS = 5
BASE_SEED = 20268100

RUN_DIR = WORKSPACE_ROOT / "runs/kaggle_v9_indmix_le55b"
SNAP_DIR = WORKSPACE_ROOT / "kaggle_ops/staging/v9_indmix_le55b_snapshot"
GEN_DIR = DEFAULT_GENERATED_DIR / BATCH_ID
INIT_SRC = WORKSPACE_ROOT / "submissions/cleanroom_wave8_current.csv"
INIT_DST = RUN_DIR / "init_139772.csv"
META_PATH = WORKSPACE_ROOT / "benchmarks/scored_metadata.json"

BAND_ORDER = ("sub40", "40_45", "46_55")
BAND_SEC = {"sub40": 190, "40_45": 190, "46_55": 210}
BAND_FLAGS = {
    "sub40": ["--no-17d", "--no-17e", "--no-move18", "--no-hub-insert"],
    "40_45": ["--no-internal-lll", "--no-midtree-rr", "--no-17d", "--no-17e", "--no-move18", "--no-hub-insert"],
    "46_55": ["--no-mitm3", "--no-internal-lll", "--no-midtree-rr", "--no-17d", "--no-17e", "--no-move18", "--no-hub-insert"],
}

# Enriched 12-parent diverse memetic pool covering <=55b ind+mix (including post-TASK-77/78 BM v4-Lean DAGs).
POOL_SPECS: List[tuple[str, List[Path]]] = [
    ("pool_01_init_139772.csv", [INIT_DST]),
    (
        "pool_02_task78_bm4_v9_pk46.csv",
        [
            WORKSPACE_ROOT / "runs/bm4_v9_flywheel_pk46/bm4_v9_flywheel_pk46_bm4_lean.csv",
            WORKSPACE_ROOT / "runs/bm4_v9_flywheel_pk46/bm4_v9_flywheel_pk46_best.csv",
        ],
    ),
    ("pool_03_task77_bm4_40_45b.csv", [WORKSPACE_ROOT / "runs/bm_v4_lean_40_45b/bm_v4_lean_40_45b_bm4_lean.csv"]),
    ("pool_04_task76_v9_indmix474_raw.csv", [WORKSPACE_ROOT / "runs/kaggle_v9_indmix474/v9_indmix474_raw.csv"]),
    (
        "pool_05_task75_bm4_unseen46_55b.csv",
        [WORKSPACE_ROOT / "runs/bm_v4_lean_unseen46_60b/bm_v4_lean_unseen46_60b_bm4_lean.csv"],
    ),
    (
        "pool_06_task74_bm4_pk46.csv",
        [
            WORKSPACE_ROOT / "runs/bm_v4_lean_pk46/bm_v4_lean_pk46_bm4_lean.csv",
            WORKSPACE_ROOT / "runs/bm_v4_lean_pk46/bm_v4_lean_pk46_best.csv",
        ],
    ),
    ("pool_07_task68_bm3_le55b337.csv", [WORKSPACE_ROOT / "runs/bm3_tw8_le55b337/bm3_tw8_le55b337_bm3.csv"]),
    ("pool_08_task68_bm3_tw8_le55b337_best.csv", [WORKSPACE_ROOT / "runs/bm3_tw8_le55b337/bm3_tw8_le55b337_best.csv"]),
    ("pool_09_task65_tw8_indmix428.csv", [WORKSPACE_ROOT / "runs/kaggle_tw8_indmix428/tw8_indmix428_best.csv"]),
    ("pool_10_wave10_rolling_synth_337.csv", [WORKSPACE_ROOT / "runs/bm_v4_lean_unseen46_60b/pool_rolling_synth_337.csv"]),
    (
        "pool_11_wave12_gpu_synth_le55.csv",
        [
            WORKSPACE_ROOT / "runs/gpu_synth/ind_le55b/ind_le55b_best.csv",
            WORKSPACE_ROOT / "runs/kaggle_gpu_synth_mix/mix_le55b_best.csv",
        ],
    ),
    (
        "pool_12_bmitm_v3_cpsat_w10.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_bmitm_v3/im474_bmitm_v3_60s_best.csv",
            WORKSPACE_ROOT / "runs/kaggle_cpsat_wave10/im414_cpsat_tw5_best.csv",
        ],
    ),
]

WORKER_RUNNER_SRC = r'''#!/usr/bin/env python3
"""Remote Kaggle 4-core CPU worker for TASK-81: Long-budget Triwalk v9 production sweep
across all 337 <=55b independent + mixed puzzles.

Stage 0: Compile cpp/triwalk_v9 remotely with strict flags:
  g++ -O3 -std=c++20 -march=native -fopenmp -pthread -Wall -Wextra -Wpedantic -Werror
Stage 1: Band-stratified Triwalk v9 sweep (4 threads, 12 enriched diverse --pool-csvs,
  Move 17F + Move 19 soft-reg-cap 52 + Move 11 Memetic ON,
  --no-17d --no-17e --no-move18 --no-hub-insert pruning ON, seed=20268100+shard):
  - sub40 (<=39b): 190s/p, Move 14-16 ON
  - 40_45 (40-45b): 190s/p, + --no-internal-lll --no-midtree-rr
  - 46_55 (46-55b): 210s/p, + --no-mitm3 --no-internal-lll --no-midtree-rr
Stage 2: Strict per-puzzle verification & monotone min vs init_139772.csv
  (with peak_live_regs tie-break).
"""

from __future__ import annotations

import csv
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

csv.field_size_limit(16 * 1024 * 1024)

BAND_CONFIGS = [
    ("sub40", 190, ["--no-17d", "--no-17e", "--no-move18", "--no-hub-insert"]),
    ("40_45", 190, ["--no-internal-lll", "--no-midtree-rr", "--no-17d", "--no-17e", "--no-move18", "--no-hub-insert"]),
    ("46_55", 210, ["--no-mitm3", "--no-internal-lll", "--no-midtree-rr", "--no-17d", "--no-17e", "--no-move18", "--no-hub-insert"]),
]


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
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["id", "program"])
        w.writerows(rows)
    tmp.replace(dst)


def program_len(pstr: str | None) -> int:
    if not pstr:
        return 10**9
    try:
        arr = json.loads(pstr)
        if isinstance(arr, list):
            return len(arr)
    except Exception:
        pass
    return 10**9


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
    raise FileNotFoundError("Could not locate competition puzzles.csv under /kaggle/input")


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


def harvest_triwalk_dir(raw_csv: Path, out_dir: Path, pids: list[str]) -> tuple[dict[str, str], dict | None]:
    cand = load_csv_map(raw_csv)
    for pid in pids:
        jp = out_dir / f"{pid}.json"
        if jp.is_file():
            try:
                obj = json.loads(jp.read_text(encoding="utf-8"))
                prog = obj.get("program")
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
    return cand, summary


def main() -> int:
    t_total = time.perf_counter()
    if len(sys.argv) < 2:
        print("Usage: v9_indmix_le55b_worker.py <shard_spec.json>", file=sys.stderr)
        return 2

    spec = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    shard_idx = int(spec["shard_index"])
    puzzle_ids = list(spec["puzzle_ids"])
    work_dir = Path(spec["work_dir"])
    output_dir = Path(spec["output_dir"])
    threads = int(spec.get("threads", 4))
    seed_s1 = 20268100 + shard_idx

    sys.path.insert(0, str(work_dir))
    from src.verifier import load_puzzles, verify_program

    puzzles_csv = find_scored_puzzles_csv(spec.get("puzzles_csv"))
    puzzles = load_puzzles(puzzles_csv)
    output_dir.mkdir(parents=True, exist_ok=True)

    shard_items = json.loads((work_dir / f"shards/shard_{shard_idx:02d}_items.json").read_text(encoding="utf-8"))

    warmstart_csv = work_dir / "warmstart/init_139772.csv"
    warm_map = load_csv_map(warmstart_csv)

    pool_files = sorted((work_dir / "pools").glob("pool_*.csv"))
    if not pool_files:
        raise FileNotFoundError("No pool_*.csv found under /tmp/santa_work/pools")
    pool_csvs_arg = ",".join(str(p) for p in pool_files)

    warm_vr = {}
    for pid in puzzle_ids:
        vr = verify_program(puzzles[pid], warm_map[pid], program_json=warm_map[pid], compute_diagnostics=True)
        if not vr.valid:
            raise RuntimeError(f"Invalid warmstart on {pid}: {vr.error}")
        warm_vr[pid] = vr

    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = str(threads)

    # =========================================================================
    # Stage 0: Strict -Wall -Wextra -Wpedantic -Werror compilation of triwalk_v9
    # =========================================================================
    v9_bin = work_dir / "triwalk_v9"
    build_cmd = [
        "g++", "-O3", "-std=c++20", "-march=native", "-fopenmp", "-pthread",
        "-Wall", "-Wextra", "-Wpedantic", "-Werror",
        "-o", str(v9_bin), "triwalk_cli.cpp",
    ]
    b_rc, b_to, b_sec, b_out, b_err = run_subproc(build_cmd, work_dir / "cpp/triwalk_v9", env, timeout_sec=300)
    (output_dir / f"shard_{shard_idx:02d}_build.log").write_text(
        f"$ {' '.join(build_cmd)}\nrc={b_rc} timed_out={b_to} elapsed={b_sec}s\n{b_out}\n{b_err}\n",
        encoding="utf-8",
    )
    print(f"[Stage 0 s{shard_idx:02d}] triwalk_v9 build rc={b_rc} ({b_sec}s) pools={len(pool_files)}", flush=True)
    if b_rc != 0 or b_to:
        print((b_out + "\n" + b_err)[-4000:], flush=True)
        raise RuntimeError(f"triwalk_v9 compilation failed: rc={b_rc} to={b_to}")

    # =========================================================================
    # Stage 1: Band-stratified long-budget Triwalk v9 sweep (190-210s/p)
    # =========================================================================
    s1_cand: dict[str, str] = {}
    s1_band_summaries: dict[str, dict] = {}
    s1_band_timing: dict[str, dict] = {}
    s1_rc_all = 0

    for band, sec_per_p, extra_flags in BAND_CONFIGS:
        band_items = [x for x in shard_items if x["band"] == band]
        if not band_items:
            continue
        # Order longest/hardest first so dynamic OpenMP scheduling finishes evenly
        band_items.sort(key=lambda x: (-int(x["init_len"]), -int(x["bits"]), x["id"]))
        band_ids = [x["id"] for x in band_items]
        band_json = work_dir / f"s1_{shard_idx:02d}_{band}_ids.json"
        band_json.write_text(
            json.dumps([{"id": x["id"], "family": x["family"]} for x in band_items], indent=2) + "\n",
            encoding="utf-8",
        )

        b_dir = work_dir / f"s1_{shard_idx:02d}_{band}_dir"
        b_dir.mkdir(parents=True, exist_ok=True)
        b_raw = work_dir / f"s1_{shard_idx:02d}_{band}_raw.csv"

        expected_wall = int(((len(band_ids) + threads - 1) // threads) * sec_per_p)
        band_timeout = max(1800, expected_wall * 2 + 900)

        cmd = [
            str(v9_bin),
            "--puzzles", str(puzzles_csv),
            "--init", str(warmstart_csv),
            "--ids", str(band_json),
            "--seconds-per-puzzle", str(sec_per_p),
            "--threads", str(threads),
            "--seed", str(seed_s1),
            "--pool-csvs", pool_csvs_arg,
            "--out-dir", str(b_dir),
            "--out-csv", str(b_raw),
        ] + extra_flags

        print(
            f"[Stage 1 s{shard_idx:02d} {band}] n={len(band_ids)} sec/p={sec_per_p} "
            f"seed={seed_s1} flags={' '.join(extra_flags)}",
            flush=True,
        )
        rc, to, dt, out, err = run_subproc(cmd, work_dir, env, timeout_sec=band_timeout)
        (output_dir / f"shard_{shard_idx:02d}_s1_{band}.log").write_text(
            f"$ {' '.join(cmd)}\nrc={rc} timed_out={to} elapsed={dt}s\n\n=== STDOUT ===\n{out}\n\n=== STDERR ===\n{err}\n",
            encoding="utf-8",
        )
        if rc != 0 or to:
            s1_rc_all = rc if rc != 0 else 124
        b_cand, b_sum = harvest_triwalk_dir(b_raw, b_dir, band_ids)
        s1_cand.update(b_cand)
        if b_sum is not None:
            s1_band_summaries[band] = b_sum
            (output_dir / f"shard_{shard_idx:02d}_s1_{band}_summary.json").write_text(
                json.dumps(b_sum, indent=2) + "\n", encoding="utf-8",
            )
        s1_band_timing[band] = {
            "count": len(band_ids),
            "sec_per_puzzle": sec_per_p,
            "flags": extra_flags,
            "rc": rc,
            "timed_out": to,
            "elapsed_sec": dt,
            "delta_ops": b_sum.get("delta_ops") if b_sum else None,
        }
        ckpt_rows = [(pid, b_cand.get(pid, warm_map[pid])) for pid in band_ids]
        write_csv_rows(output_dir / f"shard_{shard_idx:02d}_s1_{band}_ckpt.csv", ckpt_rows)
        print(
            f"[Stage 1 s{shard_idx:02d} {band} DONE] rc={rc} to={to} dt={dt}s "
            f"delta={b_sum.get('delta_ops') if b_sum else 'NA'} "
            f"mps={b_sum.get('moves_per_sec_per_thread') if b_sum else 'NA'} "
            f"ed2_imp={b_sum.get('exact_d2_improves') if b_sum else 'NA'} "
            f"17f={b_sum.get('exact_d2_hits_17f') if b_sum else 'NA'}/"
            f"{b_sum.get('exact_d2_accepts_17f') if b_sum else 'NA'}/"
            f"{b_sum.get('exact_d2_improves_17f') if b_sum else 'NA'} "
            f"m19_tries={b_sum.get('soft_cap_rescue_tries') if b_sum else 'NA'} "
            f"m19_resc={b_sum.get('soft_cap_rescued_sched') if b_sum else 'NA'}/"
            f"{b_sum.get('soft_cap_rescued_remat') if b_sum else 'NA'} "
            f"mem_imp={b_sum.get('memetic_improves') if b_sum else 'NA'}",
            flush=True,
        )

    # =========================================================================
    # Stage 2: Strict verification & monotone min vs init_139772.csv
    # =========================================================================
    init_total = 0
    best_total = 0
    improved_cnt = 0
    lower_peak_cnt = 0
    fallback_cnt = 0
    regressed_blocked = 0
    invalid_blocked = 0
    init_pk48 = 0
    best_pk48 = 0
    final_rows: list[tuple[str, str]] = []
    raw_rows: list[tuple[str, str]] = []

    for pid in puzzle_ids:
        w_prog = warm_map[pid]
        w_vr = warm_vr[pid]
        init_total += w_vr.length
        if w_vr.peak_live_at_cap:
            init_pk48 += 1

        c_prog = s1_cand.get(pid)
        raw_rows.append((pid, c_prog if c_prog is not None else w_prog))

        chosen = w_prog
        chosen_vr = w_vr
        if c_prog is not None:
            c_vr = verify_program(puzzles[pid], c_prog, program_json=c_prog, compute_diagnostics=True)
            if not c_vr.valid:
                invalid_blocked += 1
                fallback_cnt += 1
            elif c_vr.length < w_vr.length:
                chosen = c_prog
                chosen_vr = c_vr
                improved_cnt += 1
            elif c_vr.length == w_vr.length:
                if c_vr.peak_live_regs < w_vr.peak_live_regs:
                    chosen = c_prog
                    chosen_vr = c_vr
                    lower_peak_cnt += 1
            else:
                regressed_blocked += 1
                fallback_cnt += 1
        else:
            fallback_cnt += 1

        best_total += chosen_vr.length
        if chosen_vr.peak_live_at_cap:
            best_pk48 += 1
        final_rows.append((pid, chosen))

    write_csv_rows(output_dir / f"shard_{shard_idx:02d}_v9_best.csv", final_rows)
    write_csv_rows(output_dir / f"shard_{shard_idx:02d}_v9_raw.csv", raw_rows)

    stats = {
        "shard_index": shard_idx,
        "seed_s1": seed_s1,
        "puzzle_count": len(puzzle_ids),
        "triwalk_v9_build_sec": b_sec,
        "pool_files": [p.name for p in pool_files],
        "init_total_ops": init_total,
        "init_pk48": init_pk48,
        "best_total_ops": best_total,
        "delta_ops": best_total - init_total,
        "improved_puzzles": improved_cnt,
        "lower_peak_ties": lower_peak_cnt,
        "fallback_puzzles": fallback_cnt,
        "regressed_blocked": regressed_blocked,
        "invalid_blocked": invalid_blocked,
        "best_pk48": best_pk48,
        "pk48_delta": best_pk48 - init_pk48,
        "rc_all": s1_rc_all,
        "band_timing": s1_band_timing,
        "band_summaries": s1_band_summaries,
        "total_elapsed_sec": round(time.perf_counter() - t_total, 2),
    }
    (output_dir / f"shard_{shard_idx:02d}_stats.json").write_text(
        json.dumps(stats, indent=2) + "\n", encoding="utf-8",
    )
    print(
        f"[DONE s{shard_idx:02d}] n={len(puzzle_ids)} init={init_total} -> best={best_total} "
        f"(delta={best_total - init_total:+d}, imp={improved_cnt}, lower_pk={lower_peak_cnt}, fb={fallback_cnt}) "
        f"pk48 {init_pk48}->{best_pk48} rc={s1_rc_all} elapsed={stats['total_elapsed_sec']}s",
        flush=True,
    )
    return 0 if s1_rc_all == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
'''


def _load_csv_filtered(path: Path, allowed: set[str] | None = None) -> Dict[str, str]:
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


def classify_band(bits: int) -> str:
    if bits < 40:
        return "sub40"
    if bits <= 45:
        return "40_45"
    return "46_55"


def classify_ceiling(ratio: float) -> str:
    if ratio <= 0.5:
        return "<=0.5"
    if ratio <= 0.7:
        return "0.5-0.7"
    if ratio <= 0.9:
        return "0.7-0.9"
    return ">0.9"


def stage_all() -> dict[str, Any]:
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    pools_dir = RUN_DIR / "pools"
    shards_dir = RUN_DIR / "shards"
    pools_dir.mkdir(parents=True, exist_ok=True)
    shards_dir.mkdir(parents=True, exist_ok=True)

    # 1. Freeze verified store head -> runs/kaggle_v9_indmix_le55b/init_139772.csv
    if not INIT_SRC.is_file():
        raise FileNotFoundError(f"Missing store head CSV: {INIT_SRC}")
    shutil.copy2(INIT_SRC, INIT_DST)
    init_map = _load_csv_filtered(INIT_DST)
    assert len(init_map) == 1000, f"Expected 1000 scored rows, got {len(init_map)}"
    total_1000 = sum(len(json.loads(p)) for p in init_map.values())
    assert total_1000 == 139772, f"Expected 139772 store head ops, got {total_1000}"

    puzzles = load_puzzles(WORKSPACE_ROOT / "data/puzzles.csv")
    meta = json.loads(META_PATH.read_text(encoding="utf-8"))["puzzles"]

    items: List[dict] = []
    for pid in sorted(puzzles.keys()):
        fam = meta[pid]["predicted_family"]
        if fam not in ("independent", "mixed"):
            continue
        pz = puzzles[pid]
        bits = max(pz.targets).bit_length()
        if bits > 55:
            continue
        vr = verify_program(pz, init_map[pid], program_json=init_map[pid], compute_diagnostics=True)
        if not vr.valid:
            raise RuntimeError(f"Invalid warmstart on {pid}: {vr.error}")
        band = classify_band(bits)
        ceil_ratio = max(pz.targets) / float(pz.value_limit)
        items.append({
            "id": pid,
            "family": fam,
            "bits": bits,
            "band": band,
            "ceiling_ratio": round(ceil_ratio, 6),
            "ceiling_band": classify_ceiling(ceil_ratio),
            "n_targets": len(set(pz.targets)),
            "init_len": vr.length,
            "ops_per_target": round(vr.length / max(1, len(set(pz.targets))), 4),
            "init_peak": vr.peak_live_regs,
            "pk48": bool(vr.peak_live_at_cap),
        })

    assert len(items) == 337, f"Expected 337 <=55b ind+mix puzzles, got {len(items)}"
    fc_all = Counter(x["family"] for x in items)
    bc_all = Counter(x["band"] for x in items)
    assert fc_all["independent"] == 182 and fc_all["mixed"] == 155, f"Unexpected families: {fc_all}"
    assert (
        bc_all["sub40"] == 46 and bc_all["40_45"] == 140 and bc_all["46_55"] == 151
    ), f"Unexpected bands: {bc_all}"
    target_set = {x["id"] for x in items}

    # 2. Stratified snake-deal across 5 balanced shards per (band, family) by init_len
    buckets: List[List[dict]] = [[] for _ in range(NUM_SHARDS)]
    global_idx = 0
    for band in BAND_ORDER:
        for fam in ("independent", "mixed"):
            sub = [x for x in items if x["band"] == band and x["family"] == fam]
            sub.sort(key=lambda x: (1 if x["pk48"] else 0, x["init_len"], x["ops_per_target"], x["id"]), reverse=True)
            for it in sub:
                cycle = global_idx // NUM_SHARDS
                pos = global_idx % NUM_SHARDS
                si = pos if (cycle % 2 == 0) else (NUM_SHARDS - 1 - pos)
                buckets[si].append(it)
                global_idx += 1

    assert sum(len(b) for b in buckets) == 337
    assert max(len(b) for b in buckets) - min(len(b) for b in buckets) <= 1

    # 3. Curate & strictly verify all 12 enriched diverse parent pools filtered to the 337 cohort
    for old_f in pools_dir.glob("pool_*.csv"):
        old_f.unlink()

    pool_summaries = []
    for dst_name, src_list in POOL_SPECS:
        merged: Dict[str, str] = {}
        merged_len: Dict[str, int] = {}
        used_sources = []
        for sp in src_list:
            if not sp.is_file():
                print(f"[POOL WARN] missing optional source skipped: {sp}", flush=True)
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
        if not merged:
            continue
        rows = [(pid, merged[pid]) for pid in sorted(merged.keys())]
        out_p = pools_dir / dst_name
        _write_csv_map(out_p, rows)
        diff_from_init = sum(1 for pid, prog in rows if prog != init_map[pid])
        pool_summaries.append({
            "file": dst_name,
            "sources": used_sources,
            "rows": len(rows),
            "diff_from_init": diff_from_init,
            "bytes": out_p.stat().st_size,
        })

    # 4. Write shard files & metadata
    shard_summaries = []
    for si, b_items in enumerate(buckets):
        b_items.sort(key=lambda x: (BAND_ORDER.index(x["band"]), x["id"]))
        pids = [x["id"] for x in b_items]
        (shards_dir / f"shard_{si:02d}_items.json").write_text(
            json.dumps(b_items, indent=2) + "\n", encoding="utf-8",
        )
        (shards_dir / f"shard_{si:02d}_ids.txt").write_text("\n".join(pids) + "\n", encoding="utf-8")
        bc = Counter(x["band"] for x in b_items)
        fc = Counter(x["family"] for x in b_items)
        est_s1_wall = sum(((bc[b] + 3) // 4) * BAND_SEC[b] for b in BAND_ORDER)
        pk48_cnt = sum(1 for x in b_items if x["pk48"])
        shard_summaries.append({
            "shard_index": si,
            "seed_s1": BASE_SEED + si,
            "count": len(b_items),
            "independent": fc["independent"],
            "mixed": fc["mixed"],
            "bands": {b: bc[b] for b in BAND_ORDER},
            "init_ops": sum(x["init_len"] for x in b_items),
            "init_pk48": pk48_cnt,
            "est_s1_wall_sec": est_s1_wall,
            "est_total_wall_min": round((est_s1_wall + 100) / 60.0, 1),
            "puzzle_ids": pids,
        })

    (RUN_DIR / "indmix_le55b_meta.json").write_text(json.dumps(items, indent=2) + "\n", encoding="utf-8")

    # 5. Build clean-room dataset snapshot (NO competition data/puzzles.csv — mounted via competition_sources)
    if SNAP_DIR.exists():
        shutil.rmtree(SNAP_DIR)
    for sub in ("cpp/include", "cpp/scheduler", "cpp/triwalk_v9", "src", "warmstart", "pools", "shards"):
        (SNAP_DIR / sub).mkdir(parents=True, exist_ok=True)

    shutil.copy2(WORKSPACE_ROOT / "cpp/include/verifier.hpp", SNAP_DIR / "cpp/include/verifier.hpp")
    shutil.copy2(WORKSPACE_ROOT / "cpp/scheduler/reg_sched.hpp", SNAP_DIR / "cpp/scheduler/reg_sched.hpp")

    tw9_src = WORKSPACE_ROOT / "cpp/triwalk_v9"
    for p in sorted(tw9_src.iterdir()):
        if p.is_file() and (p.name == "Makefile" or (p.suffix in (".hpp", ".cpp") and p.name != "test_triwalk.cpp")):
            shutil.copy2(p, SNAP_DIR / "cpp/triwalk_v9" / p.name)

    for fname in ("__init__.py", "verifier.py"):
        shutil.copy2(WORKSPACE_ROOT / "src" / fname, SNAP_DIR / "src" / fname)

    _write_csv_map(SNAP_DIR / "warmstart/init_139772.csv", [(pid, init_map[pid]) for pid in sorted(target_set)])
    for pf in sorted(pools_dir.glob("pool_*.csv")):
        shutil.copy2(pf, SNAP_DIR / "pools" / pf.name)
    for sf in sorted(shards_dir.glob("shard_*")):
        shutil.copy2(sf, SNAP_DIR / "shards" / sf.name)

    runner_path = SNAP_DIR / "v9_indmix_le55b_worker.py"
    runner_path.write_text(WORKER_RUNNER_SRC, encoding="utf-8")
    runner_path.chmod(0o755)

    return {
        "init_1000_ops": total_1000,
        "cohort_ops": sum(x["init_len"] for x in items),
        "cohort_pk48": sum(1 for x in items if x["pk48"]),
        "pools": pool_summaries,
        "shards": shard_summaries,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage-only", action="store_true")
    ap.add_argument("--skip-package", action="store_true")
    args = ap.parse_args()

    quota_before = get_quota_summary()
    print(
        f"[QUOTA BEFORE] GPU used={quota_before['resources']['GPU']['used_hours']}h "
        f"TPU used={quota_before['resources']['TPU']['used_hours']}h",
        flush=True,
    )

    info = stage_all()
    print(
        f"[STAGE] 337p verified (init_1000={info['init_1000_ops']:,}, cohort_ops={info['cohort_ops']:,}, "
        f"pk48={info['cohort_pk48']}) | {len(info['pools'])} enriched pools",
        flush=True,
    )
    for p in info["pools"]:
        print(
            f"  pool {p['file']:40s}: rows={p['rows']:3d} diff_from_init={p['diff_from_init']:3d} ({p['bytes']/1e3:6.1f} KB)",
            flush=True,
        )
    for ss in info["shards"]:
        print(
            f"  shard_{ss['shard_index']:02d}: n={ss['count']:2d} (ind={ss['independent']:2d}, mix={ss['mixed']:2d}) "
            f"bands={ss['bands']} ops={ss['init_ops']:,} pk48={ss['init_pk48']:2d} "
            f"est_wall={ss['est_total_wall_min']}m seed={ss['seed_s1']}",
            flush=True,
        )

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
            includes=["cpp", "src", "warmstart", "pools", "shards", "v9_indmix_le55b_worker.py"],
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
            version_notes="TASK-81: Long-budget Triwalk v9 (190-210s/p, 17F+M19+M11 ON, --no-17d --no-17e --no-move18) + 12 enriched diverse pools across all 337 <=55b ind+mix puzzles vs 139,772 store head",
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

    import kaggle
    api = kaggle.api
    GEN_DIR.mkdir(parents=True, exist_ok=True)
    workers = []
    for ss in info["shards"]:
        si = ss["shard_index"]
        pids = ss["puzzle_ids"]
        slug_tail = f"{KERNEL_PREFIX}-{si:02d}"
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
            "time_budget_sec": 14400,
            "build_timeout_sec": 300,
            "competition_slug": COMPETITION_SLUG,
            "dataset_ref": dataset_ref,
            "build_cmd": "true",
            "run_cmd": "python3 /tmp/santa_work/v9_indmix_le55b_worker.py {shard_spec}",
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

        t0 = time.perf_counter()
        resp = api.kernels_push(str(wdir), timeout=None, acc=None, no_run=False)
        push_sec = round(time.perf_counter() - t0, 3)
        err = getattr(resp, "error", None) if resp is not None else "null response"
        if err:
            raise RuntimeError(f"Kernel push failed for {kernel_ref}: {err}")
        srv = verify_kernel_private_on_server(kernel_ref)
        if not srv.get("is_private"):
            raise RuntimeError(f"PRIVACY VIOLATION: {kernel_ref} is not private!")
        if srv.get("enable_gpu"):
            raise RuntimeError(f"QUOTA VIOLATION: {kernel_ref} has enable_gpu=True!")
        if srv.get("enable_tpu"):
            raise RuntimeError(f"QUOTA VIOLATION: {kernel_ref} has enable_tpu=True!")
        if srv.get("enable_internet"):
            raise RuntimeError(f"NETWORK VIOLATION: {kernel_ref} has enable_internet=True!")
        print(
            f"[PUSH] {kernel_ref} v{srv.get('current_version_number')} "
            f"private={srv['is_private']} gpu={srv['enable_gpu']} tpu={srv['enable_tpu']} "
            f"internet={srv.get('enable_internet')} ({push_sec}s)",
            flush=True,
        )
        workers.append({
            **ss,
            "kernel_ref": kernel_ref,
            "version_number": srv.get("current_version_number"),
            "is_private": srv["is_private"],
            "enable_gpu": srv["enable_gpu"],
            "enable_tpu": srv["enable_tpu"],
            "enable_internet": srv.get("enable_internet", False),
            "push_sec": push_sec,
            "pulled_dir": str(RUN_DIR / f"shard_{si:02d}"),
        })

    quota_after = get_quota_summary()
    manifest = {
        "batch_id": BATCH_ID,
        "dataset_ref": dataset_ref,
        "init_csv": str(INIT_DST),
        "init_1000_ops": info["init_1000_ops"],
        "cohort_ops": info["cohort_ops"],
        "cohort_pk48": info["cohort_pk48"],
        "band_flags": BAND_FLAGS,
        "band_sec": BAND_SEC,
        "pools": info["pools"],
        "package_info": pkg_info,
        "workers": workers,
        "quota_before": quota_before,
        "quota_after_push": quota_after,
        "pushed_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    (RUN_DIR / "batch_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[MANIFEST] Wrote {RUN_DIR / 'batch_manifest.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
