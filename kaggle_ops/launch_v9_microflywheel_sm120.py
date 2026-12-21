#!/usr/bin/env python3
"""TASK-116: Wave 21 3xCPU 2-Stage Micro-Flywheel (`min_peak_sched` -> `Triwalk v9`)
on 120 High-ROI >=46b Puzzles (`14` TASK-114 Winners + ALL Remaining >=46b
Stage-C Rewired / Improved `shared + multiplicative` Puzzles from TASK-111/112 +
Top `>=46b` `shared + multiplicative` Fill).

Runs strictly remotely on EXACTLY 3 existing idle private Kaggle 4-core CPU shards:
  - cataluna84/santa-2026-cpsat-w20-360-s00 (shard 0, seed 202611600)
  - cataluna84/santa-2026-cpu-worker-03     (shard 1, seed 202611601)
  - cataluna84/santa-2026-cpu-worker-04     (shard 2, seed 202611602)
0.000h GPU quota, ZERO local compute.

Surgical Cohort (120 unique puzzles — 100% max_bits >= 46, ZERO <=45b dead weight):
  - Tier 1 (14p TASK-114 Fresh Winners):
      ALL 14 strict op winners from runs/kaggle_v9_stagec_sm_harvest150/
      (5 shared, 2 multiplicative, 5 mixed, 2 independent; all >=46b).
  - Tier 2 (67p ALL Remaining >=46b Improved shared + mult from TASK-111 + TASK-112 NOT in TASK-114):
      62 Stage-C rewired (40 T111 shared + 13 T111 mult + 9 T112 shared, drop==1)
      + 5 Stage-B-only (1 T111 shared + 4 T111 mult, drop==1).
  - Tier 3 (39p Fill to exact 120):
      Highest-ops remaining >=46b shared + multiplicative puzzles NOT in TASK-114 or Tier 2.

2-Stage Micro-Flywheel per shard (40p/shard):
  - Stage 0: Compile cpp/min_peak_sched/ & cpp/triwalk_v9/ remotely with:
      g++ -O3 -std=c++20 -march=native -fopenmp -pthread -Wall -Wextra -Wpedantic -Werror
  - Stage 1: Fresh cpp/min_peak_sched/ Stage-C Rewire (15s/p, 4 threads, pure_topo_frac=0.62)
      -> ~600s/shard, picking strictly shorter ops or equal ops + strictly lower peak_live.
  - Stage 2: cpp/triwalk_v9/ (230s/p, --threads 4, active curated parents from 22-parent
      Memetic Pool + Stage 1 output as --init, proven family GO flags):
      - pass_sm_le45 (shared+mult):  --no-17d --no-move18
      - pass_ge46_indmix (>=46b ind+mix): --no-17d --no-17e --no-move18 --no-hub-insert
                                          --no-mitm3 --no-internal-lll --no-midtree-rr
  - Stage 3: Strict per-puzzle verification & monotone best across {init_139037, Stage 1, Stage 2}.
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
from typing import Any, Dict, List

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
from src.verifier import Puzzle, load_puzzles, verify_program

csv.field_size_limit(16 * 1024 * 1024)

DATASET_SLUG = "santa-2026-v9-microflywheel-sm120"
DATASET_TITLE = "Santa 2026 V9 Microflywheel Sm120"
WORKER_SLUGS = (
    "santa-2026-cpsat-w20-360-s00",
    "santa-2026-cpu-worker-03",
    "santa-2026-cpu-worker-04",
)
BATCH_ID = "v9_microflywheel_sm120"
NUM_SHARDS = 3
BASE_SEED = 202611600
STAGE1_SEC_PER_PUZZLE = 15
STAGE1_PURE_TOPO_FRAC = 0.62
STAGE2_SEC_PER_PUZZLE = 230

PASS_ORDER = ("pass_sm_le45", "pass_ge46_indmix")
PASS_SEC = {
    "pass_sm_le45": STAGE2_SEC_PER_PUZZLE,
    "pass_ge46_indmix": STAGE2_SEC_PER_PUZZLE,
}
PASS_FLAGS = {
    "pass_sm_le45": ["--no-17d", "--no-move18"],
    "pass_ge46_indmix": [
        "--no-17d",
        "--no-17e",
        "--no-move18",
        "--no-hub-insert",
        "--no-mitm3",
        "--no-internal-lll",
        "--no-midtree-rr",
    ],
}

RUN_DIR = WORKSPACE_ROOT / "runs/kaggle_v9_microflywheel_sm120"
SNAP_DIR = WORKSPACE_ROOT / "kaggle_ops/staging/v9_microflywheel_sm120_snapshot"
GEN_DIR = DEFAULT_GENERATED_DIR / BATCH_ID
INIT_SRC = WORKSPACE_ROOT / "submissions/cleanroom_wave8_current.csv"
INIT_DST = RUN_DIR / "init_139037.csv"
META_PATH = WORKSPACE_ROOT / "benchmarks/scored_metadata.json"

EXPECTED_HEAD_OPS = 139037
EXPECTED_HEAD_PK48 = 10

# Upstream cohort & 22-parent pool CSV sources
TASK114_SUMMARY_JSON = WORKSPACE_ROOT / "runs/kaggle_v9_stagec_sm_harvest150/finalize_summary.json"
TASK114_COHORT_JSON = WORKSPACE_ROOT / "runs/kaggle_v9_stagec_sm_harvest150/cohort150_meta.json"
TASK114_BEST_CSV = WORKSPACE_ROOT / "runs/kaggle_v9_stagec_sm_harvest150/v9_stagec_sm_harvest150_best.csv"
TASK114_RAW_CSV = WORKSPACE_ROOT / "runs/kaggle_v9_stagec_sm_harvest150/v9_stagec_sm_harvest150_raw.csv"

TASK113_BEST_CSV = WORKSPACE_ROOT / "runs/kaggle_d3_warm_decomp40/d3_warm_decomp40_best.csv"
TASK113_INIT_CSV = WORKSPACE_ROOT / "runs/kaggle_d3_warm_decomp40/init_frozen_40.csv"

TASK112_SUMMARY_JSON = WORKSPACE_ROOT / "runs/kaggle_min_peak_sched_sm_tail/analysis_summary.json"
TASK112_INIT_CSV = WORKSPACE_ROOT / "runs/kaggle_min_peak_sched_sm_tail/init_frozen_tail.csv"
TASK112_BEST_CSV = WORKSPACE_ROOT / "runs/kaggle_min_peak_sched_sm_tail/min_peak_sched_sm_tail_best.csv"

TASK111_SUMMARY_JSON = WORKSPACE_ROOT / "runs/kaggle_min_peak_sched_sm300/analysis_summary.json"
TASK111_INIT_CSV = WORKSPACE_ROOT / "runs/kaggle_min_peak_sched_sm300/init_frozen_300.csv"
TASK111_BEST_CSV = WORKSPACE_ROOT / "runs/kaggle_min_peak_sched_sm300/min_peak_sched_sm300_best.csv"

TASK110_BEST_CSV = WORKSPACE_ROOT / "runs/kaggle_v9_t108_decomp113/v9_t108_decomp113_best.csv"
TASK110_RAW_CSV = WORKSPACE_ROOT / "runs/kaggle_v9_t108_decomp113/v9_t108_decomp113_raw.csv"

TASK109_BEST_CSV = WORKSPACE_ROOT / "runs/kaggle_v9_t106_decomp150/v9_t106_decomp150_best.csv"
TASK109_RAW_CSV = WORKSPACE_ROOT / "runs/kaggle_v9_t106_decomp150/v9_t106_decomp150_raw.csv"

TASK108_INIT_CSV = WORKSPACE_ROOT / "runs/kaggle_min_peak_sched_rest200/init_frozen_200.csv"
TASK108_BEST_CSV = WORKSPACE_ROOT / "runs/kaggle_min_peak_sched_rest200/min_peak_sched_rest200_best.csv"

TASK106_INIT_CSV = WORKSPACE_ROOT / "runs/kaggle_min_peak_sched240/init_frozen_240.csv"
TASK106_BEST_CSV = WORKSPACE_ROOT / "runs/kaggle_min_peak_sched240/min_peak_sched240_best.csv"

TASK105_BEST_CSV = WORKSPACE_ROOT / "runs/kaggle_v9_t102_decomp84/v9_t102_decomp84_best.csv"
TASK105_RAW_CSV = WORKSPACE_ROOT / "runs/kaggle_v9_t102_decomp84/v9_t102_decomp84_raw.csv"

TASK104_BEST_CSV = WORKSPACE_ROOT / "runs/kaggle_v9_t103_cascade/v9_t103_cascade_best.csv"
TASK104_RAW_CSV = WORKSPACE_ROOT / "runs/kaggle_v9_t103_cascade/v9_t103_cascade_raw.csv"

TASK103_CROSSED_CSV = WORKSPACE_ROOT / "runs/kaggle_cpsat_w20_final360/cpsat_w20_final360_crossed_pool.csv"
TASK103_BEST_CSV = WORKSPACE_ROOT / "runs/kaggle_cpsat_w20_final360/cpsat_w20_final360_best.csv"

TASK102_INIT_CSV = WORKSPACE_ROOT / "runs/kaggle_min_peak_sched90/init_frozen_90.csv"
TASK102_BEST_CSV = WORKSPACE_ROOT / "runs/kaggle_min_peak_sched90/min_peak_sched90_best.csv"

TASK101_BEST_CSV = WORKSPACE_ROOT / "runs/kaggle_v9_t99_t98_cascade/v9_t99_t98_cascade_best.csv"
TASK101_RAW_CSV = WORKSPACE_ROOT / "runs/kaggle_v9_t99_t98_cascade/v9_t99_t98_cascade_raw.csv"

TASK100_BEST_CSV = WORKSPACE_ROOT / "runs/kaggle_d3_warm_collapse40/d3_warm_collapse40_best.csv"

TASK99_CROSSED_CSV = WORKSPACE_ROOT / "runs/kaggle_cpsat_w20_unseen360/cpsat_w20_unseen360_crossed_pool.csv"
TASK99_BEST_CSV = WORKSPACE_ROOT / "runs/kaggle_cpsat_w20_unseen360/cpsat_w20_unseen360_best.csv"

TASK98_BEST_CSV = WORKSPACE_ROOT / "runs/kaggle_v9_cpsat_t96_cascade/v9_cpsat_t96_cascade_best.csv"
TASK98_RAW_CSV = WORKSPACE_ROOT / "runs/kaggle_v9_cpsat_t96_cascade/v9_cpsat_t96_cascade_raw.csv"

TASK96_BEST_CSV = WORKSPACE_ROOT / "runs/kaggle_v9_bm5_decoupled96/v9_bm5_decoupled96_best.csv"
TASK96_RAW_CSV = WORKSPACE_ROOT / "runs/kaggle_v9_bm5_decoupled96/v9_bm5_decoupled96_raw.csv"

TASK95_CROSSED_CSV = WORKSPACE_ROOT / "runs/kaggle_cpsat_w20_360/cpsat_w20_360_crossed_pool.csv"
TASK95_BEST_CSV = WORKSPACE_ROOT / "runs/kaggle_cpsat_w20_360/cpsat_w20_360_best.csv"

TASK94_BEST_CSV = WORKSPACE_ROOT / "runs/kaggle_bm5_lean_t92_evo52/bm5_lean_t92_evo52_best.csv"

TASK92_BEST_CSV = WORKSPACE_ROOT / "runs/kaggle_v9_decoupled230/v9_decoupled230_best.csv"
TASK92_RAW_CSV = WORKSPACE_ROOT / "runs/kaggle_v9_decoupled230/v9_decoupled230_raw.csv"

POOL_SPECS_22: List[tuple[str, List[Path]]] = [
    ("pool_01_init_139037.csv", [INIT_DST]),
    ("pool_02_task114_v9_stagec_sm_harvest150.csv", [TASK114_RAW_CSV, TASK114_BEST_CSV]),
    ("pool_03_task113_d3_warm_decomp40.csv", [TASK113_BEST_CSV, TASK113_INIT_CSV]),
    ("pool_04_task112_min_peak_sched_sm_tail.csv", [TASK112_BEST_CSV, TASK112_INIT_CSV]),
    ("pool_05_task111_min_peak_sched_sm300.csv", [TASK111_BEST_CSV, TASK111_INIT_CSV]),
    ("pool_06_task110_v9_t108_decomp113.csv", [TASK110_RAW_CSV, TASK110_BEST_CSV]),
    ("pool_07_task109_v9_t106_decomp150.csv", [TASK109_RAW_CSV, TASK109_BEST_CSV]),
    ("pool_08_task108_min_peak_sched_rest200.csv", [TASK108_BEST_CSV, TASK108_INIT_CSV]),
    ("pool_09_task106_min_peak_sched240.csv", [TASK106_BEST_CSV, TASK106_INIT_CSV]),
    ("pool_10_task105_v9_t102_decomp84.csv", [TASK105_RAW_CSV, TASK105_BEST_CSV]),
    ("pool_11_task104_v9_t103_cascade.csv", [TASK104_RAW_CSV, TASK104_BEST_CSV]),
    ("pool_12_task103_crossed_pool.csv", [TASK103_CROSSED_CSV, TASK103_BEST_CSV]),
    ("pool_13_task102_min_peak_sched90.csv", [TASK102_BEST_CSV, TASK102_INIT_CSV]),
    ("pool_14_task101_v9_t99_t98.csv", [TASK101_RAW_CSV, TASK101_BEST_CSV]),
    ("pool_15_task100_d3_warm_collapse40.csv", [TASK100_BEST_CSV]),
    ("pool_16_task99_crossed_pool.csv", [TASK99_CROSSED_CSV, TASK99_BEST_CSV]),
    ("pool_17_task98_v9_cpsat_t96.csv", [TASK98_RAW_CSV, TASK98_BEST_CSV]),
    ("pool_18_task96_v9_bm5_decoupled96.csv", [TASK96_RAW_CSV, TASK96_BEST_CSV]),
    ("pool_19_task95_crossed_pool.csv", [TASK95_CROSSED_CSV, TASK95_BEST_CSV]),
    ("pool_20_task94_bm5_evo52.csv", [TASK94_BEST_CSV]),
    ("pool_21_task92_v9_decoupled230.csv", [TASK92_RAW_CSV, TASK92_BEST_CSV]),
    (
        "pool_22_bm_v4_lean.csv",
        [
            WORKSPACE_ROOT / "runs/bm4_v9_flywheel_pk46/bm4_v9_flywheel_pk46_bm4_lean.csv",
            WORKSPACE_ROOT / "runs/bm4_v9_flywheel_pk46/bm4_v9_flywheel_pk46_best.csv",
            WORKSPACE_ROOT / "runs/bm_v4_lean_pk46/bm_v4_lean_pk46_bm4_lean.csv",
            WORKSPACE_ROOT / "runs/bm_v4_lean_pk46/bm_v4_lean_pk46_best.csv",
            WORKSPACE_ROOT / "runs/bm_v4_lean_unseen46_60b/bm_v4_lean_unseen46_60b_bm4_lean.csv",
            WORKSPACE_ROOT / "runs/bm_v4_lean_unseen46_60b/bm_v4_lean_unseen46_60b_best.csv",
            WORKSPACE_ROOT / "runs/bm_v4_lean_40_45b/bm_v4_lean_40_45b_bm4_lean.csv",
            WORKSPACE_ROOT / "runs/bm_v4_lean_40_45b/bm_v4_lean_40_45b_best.csv",
        ],
    ),
]

WORKER_RUNNER_SRC = r'''#!/usr/bin/env python3
"""Remote Kaggle 4-core CPU worker for TASK-116: Wave 21 3xCPU 2-Stage Micro-Flywheel
(`min_peak_sched` 15s/p -> `Triwalk v9` 230s/p) on 120 >=46b puzzles (40/40/40 per shard).

Stage 0: Compile cpp/min_peak_sched/ and cpp/triwalk_v9/ remotely with strict -Werror flags:
  g++ -O3 -std=c++20 -march=native -fopenmp -pthread -Wall -Wextra -Wpedantic -Werror
Stage 1: Fresh cpp/min_peak_sched/ Stage-C rewire (15s/p, 4 threads, pure_topo_frac=0.62)
  on all 40 shard puzzles (~600s/shard), strictly picking shorter ops or equal ops + lower peak.
Stage 2: Stratum-specific Triwalk v9 passes (230s/p, 4 threads, seed=202611600+shard,
  curated active parents from 22-parent Memetic Pool, --init = Stage 1 output):
  - pass_sm_le45 (shared+mult):        --no-17d --no-move18
  - pass_ge46_indmix (>=46b ind+mix):  --no-17d --no-17e --no-move18 --no-hub-insert
                                       --no-mitm3 --no-internal-lll --no-midtree-rr
Stage 3: Strict per-puzzle verification & monotone best across {init_139037, Stage 1, Stage 2}.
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

BASE_SEED = 202611600
STAGE1_SEC = 15
STAGE1_PURE_TOPO_FRAC = "0.62"
PASS_CONFIGS = [
    (
        "pass_sm_le45",
        230,
        BASE_SEED,
        ["--no-17d", "--no-move18"],
    ),
    (
        "pass_ge46_indmix",
        230,
        BASE_SEED,
        [
            "--no-17d",
            "--no-17e",
            "--no-move18",
            "--no-hub-insert",
            "--no-mitm3",
            "--no-internal-lll",
            "--no-midtree-rr",
        ],
    ),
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
        print("Usage: v9_microflywheel_sm120_worker.py <shard_spec.json>", file=sys.stderr)
        return 2

    spec = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    shard_idx = int(spec["shard_index"])
    puzzle_ids = list(spec["puzzle_ids"])
    work_dir = Path(spec["work_dir"])
    output_dir = Path(spec["output_dir"])
    threads = int(spec.get("threads", 4))

    sys.path.insert(0, str(work_dir))
    from src.verifier import load_puzzles, verify_program

    puzzles_csv = find_scored_puzzles_csv(spec.get("puzzles_csv"))
    puzzles = load_puzzles(puzzles_csv)
    output_dir.mkdir(parents=True, exist_ok=True)

    shard_items = json.loads((work_dir / f"shards/shard_{shard_idx:02d}_items.json").read_text(encoding="utf-8"))
    warmstart_csv = work_dir / "warmstart/init_139037.csv"
    warm_map = load_csv_map(warmstart_csv)

    warm_vr = {}
    for pid in puzzle_ids:
        vr = verify_program(puzzles[pid], warm_map[pid], program_json=warm_map[pid], compute_diagnostics=True)
        if not vr.valid:
            raise RuntimeError(f"Invalid warmstart on {pid}: {vr.error}")
        warm_vr[pid] = vr

    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = str(threads)

    # =========================================================================
    # Stage 0: Strict -Wall -Wextra -Wpedantic -Werror compilation of BOTH solvers
    # =========================================================================
    mps_bin = work_dir / "min_peak_sched"
    mps_cmd = [
        "g++", "-O3", "-std=c++20", "-march=native", "-fopenmp", "-pthread",
        "-Wall", "-Wextra", "-Wpedantic", "-Werror",
        "-o", str(mps_bin), "main.cpp",
    ]
    mb_rc, mb_to, mb_sec, mb_out, mb_err = run_subproc(mps_cmd, work_dir / "cpp/min_peak_sched", env, timeout_sec=300)

    v9_bin = work_dir / "triwalk_v9"
    v9_cmd = [
        "g++", "-O3", "-std=c++20", "-march=native", "-fopenmp", "-pthread",
        "-Wall", "-Wextra", "-Wpedantic", "-Werror",
        "-o", str(v9_bin), "triwalk_cli.cpp",
    ]
    vb_rc, vb_to, vb_sec, vb_out, vb_err = run_subproc(v9_cmd, work_dir / "cpp/triwalk_v9", env, timeout_sec=300)

    (output_dir / f"shard_{shard_idx:02d}_build.log").write_text(
        f"$ {' '.join(mps_cmd)}\nrc={mb_rc} timed_out={mb_to} elapsed={mb_sec}s\n{mb_out}\n{mb_err}\n\n"
        f"$ {' '.join(v9_cmd)}\nrc={vb_rc} timed_out={vb_to} elapsed={vb_sec}s\n{vb_out}\n{vb_err}\n",
        encoding="utf-8",
    )
    print(
        f"[Stage 0 s{shard_idx:02d}] min_peak_sched rc={mb_rc}({mb_sec}s) | triwalk_v9 rc={vb_rc}({vb_sec}s)",
        flush=True,
    )
    if mb_rc != 0 or mb_to or vb_rc != 0 or vb_to:
        print((mb_out + "\n" + mb_err + "\n" + vb_out + "\n" + vb_err)[-4000:], flush=True)
        raise RuntimeError(f"Compilation failed: mps=({mb_rc},{mb_to}) v9=({vb_rc},{vb_to})")

    # =========================================================================
    # Stage 1: Fresh min_peak_sched Stage-C Rewire (15s/p, 4 threads, sequential)
    # =========================================================================
    s1_raw_csv = work_dir / f"shard_{shard_idx:02d}_stage1_raw.csv"
    s1_json_path = output_dir / f"shard_{shard_idx:02d}_stage1_mps_stats.json"
    s1_seed = BASE_SEED + shard_idx
    s1_cmd = [
        str(mps_bin),
        "--puzzles", str(puzzles_csv),
        "--init", str(warmstart_csv),
        "--ids", ",".join(puzzle_ids),
        "--seconds-tier1", str(STAGE1_SEC),
        "--seconds-tier2", str(STAGE1_SEC),
        "--pure-topo-frac", STAGE1_PURE_TOPO_FRAC,
        "--threads", str(threads),
        "--seed", str(s1_seed),
        "--out-csv", str(s1_raw_csv),
        "--out-json", str(s1_json_path),
    ]
    print(
        f"[Stage 1 s{shard_idx:02d}] min_peak_sched n={len(puzzle_ids)} sec/p={STAGE1_SEC} "
        f"threads={threads} seed={s1_seed}",
        flush=True,
    )
    s1_rc, s1_to, s1_dt, s1_out, s1_err = run_subproc(s1_cmd, work_dir, env, timeout_sec=1800)
    (output_dir / f"shard_{shard_idx:02d}_stage1_mps.log").write_text(
        f"$ {' '.join(s1_cmd)}\nrc={s1_rc} timed_out={s1_to} elapsed={s1_dt}s\n\n=== STDOUT ===\n{s1_out}\n\n=== STDERR ===\n{s1_err}\n",
        encoding="utf-8",
    )
    if s1_rc != 0 or s1_to:
        print((s1_out + "\n" + s1_err)[-4000:], flush=True)
        raise RuntimeError(f"Stage 1 min_peak_sched failed: rc={s1_rc} to={s1_to}")

    s1_raw_map = load_csv_map(s1_raw_csv)
    s1_best_map: dict[str, str] = {}
    s1_best_vr = {}
    s1_ops_improved = 0
    s1_peak_improved = 0
    s1_delta_ops = 0
    s1_total_pk_drop = 0
    s1_invalid_blocked = 0
    s1_rows: list[tuple[str, str]] = []

    for pid in puzzle_ids:
        w_prog = warm_map[pid]
        w_vr = warm_vr[pid]
        c_prog = s1_raw_map.get(pid)
        chosen = w_prog
        chosen_vr = w_vr
        if c_prog is not None and c_prog != w_prog:
            c_vr = verify_program(puzzles[pid], c_prog, program_json=c_prog, compute_diagnostics=True)
            if not c_vr.valid:
                s1_invalid_blocked += 1
            elif c_vr.length < w_vr.length:
                chosen = c_prog
                chosen_vr = c_vr
                s1_ops_improved += 1
                s1_delta_ops += (c_vr.length - w_vr.length)
                if c_vr.peak_live_regs < w_vr.peak_live_regs:
                    s1_total_pk_drop += (w_vr.peak_live_regs - c_vr.peak_live_regs)
            elif c_vr.length == w_vr.length and c_vr.peak_live_regs < w_vr.peak_live_regs:
                chosen = c_prog
                chosen_vr = c_vr
                s1_peak_improved += 1
                s1_total_pk_drop += (w_vr.peak_live_regs - c_vr.peak_live_regs)
        s1_best_map[pid] = chosen
        s1_best_vr[pid] = chosen_vr
        s1_rows.append((pid, chosen))

    s1_best_csv = output_dir / f"shard_{shard_idx:02d}_stage1_best.csv"
    write_csv_rows(s1_best_csv, s1_rows)
    print(
        f"[Stage 1 s{shard_idx:02d} DONE] dt={s1_dt}s ops_imp={s1_ops_improved}({s1_delta_ops:+d}) "
        f"peak_imp={s1_peak_improved}(total_drop={s1_total_pk_drop}) inv_blk={s1_invalid_blocked}",
        flush=True,
    )

    # =========================================================================
    # Stage 2: Stratum-specific Triwalk v9 passes (230s/p, --init = Stage 1 output,
    #          curated active parents from 22-parent Memetic Pool incl. init_139037)
    # =========================================================================
    pool_files = sorted((work_dir / "pools").glob("pool_*.csv"))
    if not pool_files:
        raise RuntimeError(f"Expected pool_*.csv under {work_dir / 'pools'}, found 0")
    pool_csvs_arg = ",".join(str(p) for p in pool_files)
    pools_used = [p.name for p in pool_files]

    s2_cand: dict[str, str] = {}
    s2_pass_summaries: dict[str, dict] = {}
    s2_pass_timing: dict[str, dict] = {}
    s2_rc_all = 0

    for pass_name, sec_per_p, base_seed, extra_flags in PASS_CONFIGS:
        pass_items = [x for x in shard_items if x["pass_key"] == pass_name]
        if not pass_items:
            continue
        pass_items.sort(key=lambda x: (-int(x["init_len"]), -int(x["bits"]), x["id"]))
        pass_ids = [x["id"] for x in pass_items]
        pass_json = work_dir / f"s2_{shard_idx:02d}_{pass_name}_ids.json"
        pass_json.write_text(
            json.dumps([{"id": x["id"], "family": x["family"]} for x in pass_items], indent=2) + "\n",
            encoding="utf-8",
        )

        p_dir = work_dir / f"s2_{shard_idx:02d}_{pass_name}_dir"
        p_dir.mkdir(parents=True, exist_ok=True)
        p_raw = work_dir / f"s2_{shard_idx:02d}_{pass_name}_raw.csv"

        seed_pass = base_seed + shard_idx
        expected_wall = int(((len(pass_ids) + threads - 1) // threads) * sec_per_p)
        pass_timeout = max(3600, expected_wall * 2 + 1200)

        cmd = [
            str(v9_bin),
            "--puzzles", str(puzzles_csv),
            "--init", str(s1_best_csv),
            "--ids", str(pass_json),
            "--seconds-per-puzzle", str(sec_per_p),
            "--threads", str(threads),
            "--seed", str(seed_pass),
            "--pool-csvs", pool_csvs_arg,
            "--out-dir", str(p_dir),
            "--out-csv", str(p_raw),
        ] + list(extra_flags)

        print(
            f"[Stage 2 s{shard_idx:02d} {pass_name}] n={len(pass_ids)} sec/p={sec_per_p} "
            f"seed={seed_pass} pools={len(pool_files)} flags={' '.join(extra_flags)}",
            flush=True,
        )
        rc, to, dt, out, err = run_subproc(cmd, work_dir, env, timeout_sec=pass_timeout)
        (output_dir / f"shard_{shard_idx:02d}_s2_{pass_name}.log").write_text(
            f"$ {' '.join(cmd)}\nrc={rc} timed_out={to} elapsed={dt}s\n\n=== STDOUT ===\n{out}\n\n=== STDERR ===\n{err}\n",
            encoding="utf-8",
        )
        if rc != 0 or to:
            s2_rc_all = rc if rc != 0 else 124
        p_cand, p_sum = harvest_triwalk_dir(p_raw, p_dir, pass_ids)
        s2_cand.update(p_cand)
        if p_sum is not None:
            s2_pass_summaries[pass_name] = p_sum
            (output_dir / f"shard_{shard_idx:02d}_s2_{pass_name}_summary.json").write_text(
                json.dumps(p_sum, indent=2) + "\n", encoding="utf-8",
            )
        s2_pass_timing[pass_name] = {
            "count": len(pass_ids),
            "sec_per_puzzle": sec_per_p,
            "seed": seed_pass,
            "flags": list(extra_flags),
            "pool_count": len(pool_files),
            "rc": rc,
            "timed_out": to,
            "elapsed_sec": dt,
            "delta_ops_vs_s1": p_sum.get("delta_ops") if p_sum else None,
        }
        ckpt_rows = [(pid, p_cand.get(pid, s1_best_map[pid])) for pid in pass_ids]
        write_csv_rows(output_dir / f"shard_{shard_idx:02d}_s2_{pass_name}_ckpt.csv", ckpt_rows)
        print(
            f"[Stage 2 s{shard_idx:02d} {pass_name} DONE] rc={rc} to={to} dt={dt}s "
            f"delta_vs_s1={p_sum.get('delta_ops') if p_sum else 'NA'} "
            f"mps={p_sum.get('moves_per_sec_per_thread') if p_sum else 'NA'} "
            f"ed2_imp={p_sum.get('exact_d2_improves') if p_sum else 'NA'} "
            f"mem_imp={p_sum.get('memetic_improves') if p_sum else 'NA'}",
            flush=True,
        )

    # =========================================================================
    # Stage 3: Strict verification & monotone best across {init_139037, Stage 1, Stage 2}
    # =========================================================================
    init_total = 0
    s1_total = 0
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

        s1_prog = s1_best_map[pid]
        s1_vr = s1_best_vr[pid]
        s1_total += s1_vr.length

        # Baseline after Stage 1 (monotone vs init_139037)
        chosen = s1_prog
        chosen_vr = s1_vr

        c_prog = s2_cand.get(pid)
        raw_rows.append((pid, c_prog if c_prog is not None else s1_prog))

        if c_prog is not None:
            c_vr = verify_program(puzzles[pid], c_prog, program_json=c_prog, compute_diagnostics=True)
            if not c_vr.valid:
                invalid_blocked += 1
                fallback_cnt += 1
            elif c_vr.length < chosen_vr.length:
                chosen = c_prog
                chosen_vr = c_vr
            elif c_vr.length == chosen_vr.length and c_vr.peak_live_regs < chosen_vr.peak_live_regs:
                chosen = c_prog
                chosen_vr = c_vr
            elif c_vr.length > chosen_vr.length:
                regressed_blocked += 1
                fallback_cnt += 1
        else:
            fallback_cnt += 1

        if chosen_vr.length < w_vr.length:
            improved_cnt += 1
        elif chosen_vr.length == w_vr.length and chosen_vr.peak_live_regs < w_vr.peak_live_regs:
            lower_peak_cnt += 1

        best_total += chosen_vr.length
        if chosen_vr.peak_live_at_cap:
            best_pk48 += 1
        final_rows.append((pid, chosen))

    write_csv_rows(output_dir / f"shard_{shard_idx:02d}_v9_best.csv", final_rows)
    write_csv_rows(output_dir / f"shard_{shard_idx:02d}_v9_raw.csv", raw_rows)

    stats = {
        "shard_index": shard_idx,
        "puzzle_count": len(puzzle_ids),
        "min_peak_sched_build_sec": mb_sec,
        "triwalk_v9_build_sec": vb_sec,
        "stage1_elapsed_sec": s1_dt,
        "stage1_ops_improved": s1_ops_improved,
        "stage1_delta_ops": s1_delta_ops,
        "stage1_peak_improved": s1_peak_improved,
        "stage1_total_pk_drop": s1_total_pk_drop,
        "stage1_invalid_blocked": s1_invalid_blocked,
        "init_total_ops": init_total,
        "stage1_total_ops": s1_total,
        "best_total_ops": best_total,
        "delta_ops": best_total - init_total,
        "improved_puzzles": improved_cnt,
        "lower_peak_ties": lower_peak_cnt,
        "fallback_puzzles": fallback_cnt,
        "regressed_blocked": regressed_blocked,
        "invalid_blocked": invalid_blocked,
        "init_pk48": init_pk48,
        "best_pk48": best_pk48,
        "rc_all": s2_rc_all,
        "pools_used": pools_used,
        "pass_timing": s2_pass_timing,
        "pass_summaries": s2_pass_summaries,
        "total_elapsed_sec": round(time.perf_counter() - t_total, 2),
    }
    (output_dir / f"shard_{shard_idx:02d}_stats.json").write_text(
        json.dumps(stats, indent=2) + "\n", encoding="utf-8",
    )
    print(
        f"[DONE s{shard_idx:02d}] init={init_total} s1={s1_total} best={best_total} "
        f"delta={best_total - init_total:+d} imp={improved_cnt} lower_pk={lower_peak_cnt} "
        f"pk48={init_pk48}->{best_pk48} reg_blk={regressed_blocked} inv_blk={invalid_blocked} "
        f"elapsed={stats['total_elapsed_sec']}s",
        flush=True,
    )
    return 0 if s2_rc_all == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
'''


def _load_csv_filtered(path: Path, allowed: set[str] | None = None) -> Dict[str, str]:
    out: Dict[str, str] = {}
    with path.open("r", encoding="utf-8", newline="") as f:
        r = csv.reader(f)
        hdr = next(r, None)
        if not hdr or hdr[:2] != ["id", "program"]:
            raise ValueError(f"Unexpected CSV header in {path}: {hdr}")
        for row in r:
            if len(row) >= 2:
                pid = row[0].strip()
                if pid and (allowed is None or pid in allowed):
                    out[pid] = row[1].strip()
    return out


def _write_csv_map(dst: Path, rows: List[tuple[str, str]]) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    with dst.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["id", "program"])
        w.writerows(rows)


def extract_recipe_multiset(pz: Puzzle, prog_json: str) -> List[tuple[str, int, int, int]]:
    ops = json.loads(prog_json)
    regs: List[int | None] = [None] * pz.registers
    for idx, sv in enumerate(pz.starting_values):
        regs[idx] = sv
    recipes: List[tuple[str, int, int, int]] = []
    for op, i, j, d in ops:
        vi = regs[i]
        vj = regs[j]
        assert vi is not None and vj is not None
        if op == "+":
            v = vi + vj
            recipes.append(("+", min(vi, vj), max(vi, vj), v))
        elif op == "-":
            v = vi - vj
            recipes.append(("-", vi, vj, v))
        elif op == "*":
            v = vi * vj
            recipes.append(("*", min(vi, vj), max(vi, vj), v))
        elif op == "/":
            v = vi // vj
            recipes.append(("/", vi, vj, v))
        else:
            raise ValueError(f"Unknown op: {op}")
        regs[d] = v
    recipes.sort()
    return recipes


def classify_bit_band(bits: int) -> str:
    if bits <= 45:
        return "<=45b"
    if bits <= 55:
        return "46-55b"
    return "56-60b"


def classify_ceiling(ratio: float) -> str:
    if ratio <= 0.5:
        return "<=0.5"
    if ratio <= 0.7:
        return "0.5-0.7"
    if ratio <= 0.9:
        return "0.7-0.9"
    return ">0.9"


def pass_key_for(family: str, bits: int) -> str:
    if family in ("shared", "multiplicative", "tiny"):
        return "pass_sm_le45"
    if bits <= 45:
        return "pass_sm_le45"
    return "pass_ge46_indmix"


def stratum_for(family: str, bits: int) -> str:
    if family in ("shared", "multiplicative", "tiny"):
        return "shared_mult"
    if bits <= 45:
        return "le45_indmix"
    return "ge46_indmix"


def curate_pools(
    pool_specs: List[tuple[str, List[Path]]],
    out_dir: Path,
    allowed_ids: set[str],
    puzzles: dict,
    init_map: Dict[str, str],
) -> List[dict]:
    out_dir.mkdir(parents=True, exist_ok=True)
    for old_f in out_dir.glob("pool_*.csv"):
        old_f.unlink()

    summaries = []
    parent_counts: Counter[str] = Counter()
    distinct_parent_sets: Dict[str, set[str]] = {pid: set() for pid in allowed_ids}
    active_count = 0

    for dst_name, src_list in pool_specs:
        merged: Dict[str, str] = {}
        merged_len: Dict[str, int] = {}
        used_sources = []
        for sp in src_list:
            if not sp.is_file():
                raise FileNotFoundError(f"Missing required pool source for {dst_name}: {sp}")
            used_sources.append(str(sp.relative_to(WORKSPACE_ROOT)))
            m = _load_csv_filtered(sp, allowed=allowed_ids)
            for pid, pstr in m.items():
                vr = verify_program(puzzles[pid], pstr, program_json=pstr)
                if not vr.valid:
                    raise RuntimeError(f"Invalid program in pool {dst_name} ({sp}) for {pid}: {vr.error}")
                is_better = (
                    pid not in merged
                    or vr.length < merged_len[pid]
                    or (
                        vr.length == merged_len[pid]
                        and merged[pid] == init_map[pid]
                        and pstr != init_map[pid]
                    )
                )
                if is_better:
                    merged[pid] = pstr
                    merged_len[pid] = vr.length
        if not merged:
            summaries.append({
                "file": dst_name,
                "sources": used_sources,
                "rows": 0,
                "diff_from_init": 0,
                "bytes": 0,
                "active": False,
            })
            continue
        active_count += 1
        rows = [(pid, merged[pid]) for pid in sorted(merged.keys())]
        out_p = out_dir / dst_name
        _write_csv_map(out_p, rows)
        diff_from_init = sum(1 for pid, prog in rows if prog != init_map[pid])
        for pid, prog in rows:
            parent_counts[pid] += 1
            distinct_parent_sets[pid].add(prog)
        summaries.append({
            "file": dst_name,
            "sources": used_sources,
            "rows": len(rows),
            "diff_from_init": diff_from_init,
            "bytes": out_p.stat().st_size,
            "active": True,
        })

    min_parents = min(parent_counts[pid] for pid in allowed_ids)
    min_distinct = min(len(distinct_parent_sets[pid]) for pid in allowed_ids)
    mean_distinct = round(sum(len(distinct_parent_sets[pid]) for pid in allowed_ids) / len(allowed_ids), 2)
    print(
        f"[POOLS] {len(summaries)} parent specs queried ({active_count} active on cohort): "
        f"min_pool_entries/puzzle={min_parents}, min_distinct_DAGs={min_distinct}, "
        f"mean_distinct_DAGs={mean_distinct}",
        flush=True,
    )
    return summaries


def build_item(
    *,
    pid: str,
    src_task: str,
    tier: str,
    primary_origin: str,
    puzzles: dict,
    meta: dict,
    init_map: Dict[str, str],
    stage_c_rewired: bool | None = None,
    prior_info: dict | None = None,
) -> dict:
    pz = puzzles[pid]
    vr = verify_program(pz, init_map[pid], program_json=init_map[pid], compute_diagnostics=True)
    if not vr.valid:
        raise RuntimeError(f"Invalid warmstart on {pid}: {vr.error}")
    fam = meta[pid]["predicted_family"]
    bits = max(pz.targets).bit_length()
    assert bits >= 46, f"Cohort invariant violated: {pid} has bits={bits} < 46"
    ceil_ratio = max(pz.targets) / float(pz.value_limit)
    nt = len(set(pz.targets))

    origins_all: List[str] = [tier, primary_origin, f"src_{src_task}"]
    tags: List[str] = [src_task]
    if stage_c_rewired is True:
        origins_all.extend(["all_prior_stage_c_rewired", f"{tier}_prior_stage_c_rewired"])
        tags.append("prior_stageC_rewired")
    elif stage_c_rewired is False:
        origins_all.extend(["all_prior_stage_b_only", f"{tier}_prior_stage_b_only"])
        tags.append("prior_stageB_only")

    extra = prior_info or {}
    if extra.get("t114_delta_ops", 0) < 0:
        tags.append(f"t114({extra['t114_delta_ops']:+d})")
    if extra.get("src_peak_drop", 0) > 0:
        tags.append(f"prior_pk_drop({extra['src_peak_drop']})")

    return {
        "id": pid,
        "tier": tier,
        "primary_origin": primary_origin,
        "src_task": src_task,
        "origins_all": sorted(set(origins_all)),
        "prior_tags": tags,
        "prior_stage_c_rewired": stage_c_rewired,
        "prior_peak_drop": int(extra.get("src_peak_drop", 0)),
        "t114_delta_ops": int(extra.get("t114_delta_ops", 0)),
        "pass_key": pass_key_for(fam, bits),
        "stratum": stratum_for(fam, bits),
        "family": fam,
        "bits": bits,
        "bit_band": classify_bit_band(bits),
        "ceiling_ratio": round(ceil_ratio, 6),
        "ceiling_band": classify_ceiling(ceil_ratio),
        "n_targets": nt,
        "init_len": vr.length,
        "ops_per_target": round(vr.length / max(1, nt), 4),
        "init_peak": vr.peak_live_regs,
        "pk48": bool(vr.peak_live_at_cap),
    }


def stage_all() -> dict[str, Any]:
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    shards_dir = RUN_DIR / "shards"
    shards_dir.mkdir(parents=True, exist_ok=True)

    # 1. Freeze verified store head -> runs/kaggle_v9_microflywheel_sm120/init_139037.csv
    if not INIT_SRC.is_file():
        raise FileNotFoundError(f"Missing store head CSV: {INIT_SRC}")
    shutil.copy2(INIT_SRC, INIT_DST)
    init_map = _load_csv_filtered(INIT_DST)
    assert len(init_map) == 1000, f"Expected 1000 scored rows, got {len(init_map)}"

    puzzles = load_puzzles(WORKSPACE_ROOT / "data/puzzles.csv")
    meta = json.loads(META_PATH.read_text(encoding="utf-8"))["puzzles"]

    total_1000 = 0
    head_pk48 = 0
    for pid, prog in init_map.items():
        vr = verify_program(puzzles[pid], prog, program_json=prog, compute_diagnostics=True)
        assert vr.valid, f"Invalid store head on {pid}: {vr.error}"
        total_1000 += vr.length
        if vr.peak_live_at_cap:
            head_pk48 += 1
    assert total_1000 == EXPECTED_HEAD_OPS, f"Expected {EXPECTED_HEAD_OPS} store head ops, got {total_1000}"
    assert head_pk48 == EXPECTED_HEAD_PK48, f"Expected {EXPECTED_HEAD_PK48} head pk48, got {head_pk48}"

    # Load upstream TASK-114, TASK-111, TASK-112
    t114_sum = json.loads(TASK114_SUMMARY_JSON.read_text(encoding="utf-8"))
    t114_meta = json.loads(TASK114_COHORT_JSON.read_text(encoding="utf-8"))
    t114_ids = {x["id"] for x in t114_meta}
    t114_winners = list(t114_sum["all_drops"])
    assert len(t114_winners) == 14, f"Expected 14 TASK-114 winners, got {len(t114_winners)}"

    t111_sum = json.loads(TASK111_SUMMARY_JSON.read_text(encoding="utf-8"))
    t111_init_map = _load_csv_filtered(TASK111_INIT_CSV)
    t111_best_map = _load_csv_filtered(TASK111_BEST_CSV)

    t112_sum = json.loads(TASK112_SUMMARY_JSON.read_text(encoding="utf-8"))
    t112_init_map = _load_csv_filtered(TASK112_INIT_CSV)
    t112_best_map = _load_csv_filtered(TASK112_BEST_CSV)

    def is_sc_rewired(pid: str, im: Dict[str, str], bm: Dict[str, str]) -> bool:
        return extract_recipe_multiset(puzzles[pid], im[pid]) != extract_recipe_multiset(puzzles[pid], bm[pid])

    items: List[dict] = []
    seen_ids: set[str] = set()

    # =========================================================================
    # Tier 1 (14p): ALL 14 TASK-114 fresh strict op winners (100% >=46b)
    # =========================================================================
    for w in sorted(t114_winners, key=lambda r: (int(r["delta_ops"]), -int(r["after_ops"]), r["id"])):
        pid = w["id"]
        assert pid not in seen_ids
        seen_ids.add(pid)
        porig = "t1_t114_winner_sm" if w["family"] in ("shared", "multiplicative") else "t1_t114_winner_indmix"
        items.append(
            build_item(
                pid=pid,
                src_task="task114",
                tier="tier1_t114_winners",
                primary_origin=porig,
                puzzles=puzzles,
                meta=meta,
                init_map=init_map,
                stage_c_rewired=bool(w.get("stage_c_rewired", False)),
                prior_info={
                    "t114_delta_ops": int(w["delta_ops"]),
                    "src_peak_drop": int(w.get("src_peak_drop", 0)),
                },
            )
        )
    assert len(items) == 14

    # =========================================================================
    # Tier 2 (67p): ALL remaining >=46b improved shared + mult from T111 & T112 NOT in TASK-114
    # =========================================================================
    t2_candidates = []
    for src_task, recs, im, bm in (
        ("task111", t111_sum["per_puzzle"], t111_init_map, t111_best_map),
        ("task112", t112_sum["per_puzzle"], t112_init_map, t112_best_map),
    ):
        for x in recs:
            pid = x["id"]
            if pid in t114_ids or pid in seen_ids:
                continue
            fam = meta[pid]["predicted_family"]
            bits = max(puzzles[pid].targets).bit_length()
            if fam not in ("shared", "multiplicative") or bits < 46:
                continue
            if int(x["delta_ops"]) < 0 or int(x["delta_peak"]) < 0:
                sc_rew = is_sc_rewired(pid, im, bm)
                t2_candidates.append((src_task, x, sc_rew))

    t2_candidates.sort(
        key=lambda t: (
            not t[2],
            -int(t[1]["peak_drop"]),
            -int(t[1]["final_ops"]),
            t[1]["id"],
        )
    )
    for src_task, x, sc_rew in t2_candidates:
        pid = x["id"]
        assert pid not in seen_ids
        seen_ids.add(pid)
        porig = f"t2_{src_task}_stagec" if sc_rew else f"t2_{src_task}_stageb"
        items.append(
            build_item(
                pid=pid,
                src_task=src_task,
                tier="tier2_stagec_sm_rem",
                primary_origin=porig,
                puzzles=puzzles,
                meta=meta,
                init_map=init_map,
                stage_c_rewired=sc_rew,
                prior_info={"src_peak_drop": int(x["peak_drop"])},
            )
        )
    assert len(t2_candidates) == 67, f"Expected 67 Tier-2 puzzles, got {len(t2_candidates)}"

    # =========================================================================
    # Tier 3 (39p): Highest-ops remaining >=46b shared + mult NOT in TASK-114 or Tier 2
    # =========================================================================
    need_fill = 120 - len(items)
    assert need_fill == 39, f"Expected 39 Tier-3 fill slots, got {need_fill}"

    t3_candidates = []
    for pid, m in meta.items():
        if pid in t114_ids or pid in seen_ids:
            continue
        fam = m["predicted_family"]
        bits = max(puzzles[pid].targets).bit_length()
        if fam in ("shared", "multiplicative") and bits >= 46:
            ops_len = len(json.loads(init_map[pid]))
            t3_candidates.append((ops_len, pid, fam, bits))

    t3_candidates.sort(key=lambda r: (-r[0], r[1]))
    assert len(t3_candidates) >= need_fill
    for ops_len, pid, fam, bits in t3_candidates[:need_fill]:
        assert pid not in seen_ids
        seen_ids.add(pid)
        porig = f"t3_top_ops_{fam}"
        items.append(
            build_item(
                pid=pid,
                src_task="top_ops_fill",
                tier="tier3_top_sm_fill",
                primary_origin=porig,
                puzzles=puzzles,
                meta=meta,
                init_map=init_map,
                stage_c_rewired=None,
            )
        )

    assert len(items) == 120, f"Expected 120 total puzzles, got {len(items)}"
    assert all(int(x["bits"]) >= 46 for x in items), "Found <46b puzzle in cohort!"
    target_set = {x["id"] for x in items}
    assert len(target_set) == 120

    # 3. Snake-balance 40/40/40 puzzles across 3 shards preserving pass_key, tier, primary_origin, family & bit-band
    buckets: List[List[dict]] = [[] for _ in range(NUM_SHARDS)]
    global_idx = 0
    for pk in PASS_ORDER:
        sub_pk = [x for x in items if x["pass_key"] == pk]
        sub_pk.sort(
            key=lambda x: (
                x["tier"],
                x["primary_origin"],
                x["family"],
                x["bit_band"],
                -int(x["init_len"]),
                x["id"],
            )
        )
        for it in sub_pk:
            cycle = global_idx // NUM_SHARDS
            pos = global_idx % NUM_SHARDS
            si = pos if (cycle % 2 == 0) else (NUM_SHARDS - 1 - pos)
            buckets[si].append(it)
            global_idx += 1

    assert [len(b) for b in buckets] == [40, 40, 40], f"Unbalanced shards: {[len(b) for b in buckets]}"

    # 4. Curate & strictly verify 22-parent Memetic Pool specs
    pools_summary = curate_pools(POOL_SPECS_22, RUN_DIR / "pools", target_set, puzzles, init_map)

    # 5. Write shard files & cohort metadata
    shard_summaries = []
    for si, b_items in enumerate(buckets):
        b_items.sort(key=lambda x: (PASS_ORDER.index(x["pass_key"]), -x["init_len"], x["id"]))
        pids = [x["id"] for x in b_items]
        (shards_dir / f"shard_{si:02d}_items.json").write_text(
            json.dumps(b_items, indent=2) + "\n", encoding="utf-8",
        )
        (shards_dir / f"shard_{si:02d}_ids.txt").write_text("\n".join(pids) + "\n", encoding="utf-8")
        pc = Counter(x["pass_key"] for x in b_items)
        fc = Counter(x["family"] for x in b_items)
        tc = Counter(x["tier"] for x in b_items)
        oc = Counter(x["primary_origin"] for x in b_items)
        bc = Counter(x["bit_band"] for x in b_items)
        est_s1_wall = len(b_items) * STAGE1_SEC_PER_PUZZLE
        est_s2_wall = sum(((pc[pk] + 3) // 4) * PASS_SEC[pk] for pk in PASS_ORDER if pc[pk] > 0)
        shard_summaries.append({
            "shard_index": si,
            "worker_slug": WORKER_SLUGS[si],
            "seed": BASE_SEED + si,
            "count": len(b_items),
            "passes": {pk: pc[pk] for pk in PASS_ORDER},
            "families": dict(sorted(fc.items())),
            "tiers": dict(sorted(tc.items())),
            "primary_origins": dict(sorted(oc.items())),
            "bit_bands": dict(sorted(bc.items())),
            "s2_waves": sum((pc[pk] + 3) // 4 for pk in PASS_ORDER if pc[pk] > 0),
            "init_ops": sum(x["init_len"] for x in b_items),
            "init_pk48": sum(1 for x in b_items if x["pk48"]),
            "est_s1_wall_sec": est_s1_wall,
            "est_s2_wall_sec": est_s2_wall,
            "est_total_wall_min": round((est_s1_wall + est_s2_wall + 110) / 60.0, 1),
            "puzzle_ids": pids,
        })

    (RUN_DIR / "cohort120_meta.json").write_text(json.dumps(items, indent=2) + "\n", encoding="utf-8")

    # 6. Build clean-room dataset snapshot (NO competition data/puzzles.csv — mounted via competition_sources)
    if SNAP_DIR.exists():
        shutil.rmtree(SNAP_DIR)
    for sub in ("cpp/include", "cpp/scheduler", "cpp/min_peak_sched", "cpp/triwalk_v9", "src", "warmstart", "pools", "shards"):
        (SNAP_DIR / sub).mkdir(parents=True, exist_ok=True)

    shutil.copy2(WORKSPACE_ROOT / "cpp/include/verifier.hpp", SNAP_DIR / "cpp/include/verifier.hpp")
    shutil.copy2(WORKSPACE_ROOT / "cpp/scheduler/reg_sched.hpp", SNAP_DIR / "cpp/scheduler/reg_sched.hpp")

    mps_src = WORKSPACE_ROOT / "cpp/min_peak_sched"
    for p in sorted(mps_src.iterdir()):
        if p.is_file() and (p.name == "Makefile" or (p.suffix in (".hpp", ".cpp") and p.name != "test_min_peak_sched.cpp")):
            shutil.copy2(p, SNAP_DIR / "cpp/min_peak_sched" / p.name)

    tw9_src = WORKSPACE_ROOT / "cpp/triwalk_v9"
    for p in sorted(tw9_src.iterdir()):
        if p.is_file() and (p.name == "Makefile" or (p.suffix in (".hpp", ".cpp") and p.name != "test_triwalk.cpp")):
            shutil.copy2(p, SNAP_DIR / "cpp/triwalk_v9" / p.name)

    for fname in ("__init__.py", "verifier.py"):
        shutil.copy2(WORKSPACE_ROOT / "src" / fname, SNAP_DIR / "src" / fname)

    _write_csv_map(SNAP_DIR / "warmstart/init_139037.csv", [(pid, init_map[pid]) for pid in sorted(target_set)])
    for pf in sorted((RUN_DIR / "pools").glob("pool_*.csv")):
        shutil.copy2(pf, SNAP_DIR / "pools" / pf.name)
    for sf in sorted(shards_dir.glob("shard_*")):
        shutil.copy2(sf, SNAP_DIR / "shards" / sf.name)

    runner_path = SNAP_DIR / "v9_microflywheel_sm120_worker.py"
    runner_path.write_text(WORKER_RUNNER_SRC, encoding="utf-8")
    runner_path.chmod(0o755)

    origin_membership = Counter()
    for it in items:
        for o in it["origins_all"]:
            origin_membership[o] += 1

    return {
        "cohort_size": len(items),
        "init_1000_ops": total_1000,
        "init_1000_pk48": head_pk48,
        "cohort_ops": sum(x["init_len"] for x in items),
        "cohort_pk48": sum(1 for x in items if x["pk48"]),
        "min_bits": min(int(x["bits"]) for x in items),
        "passes": dict(Counter(x["pass_key"] for x in items)),
        "strata": dict(Counter(x["stratum"] for x in items)),
        "tiers": dict(Counter(x["tier"] for x in items)),
        "primary_origins": dict(Counter(x["primary_origin"] for x in items)),
        "origin_membership_all": dict(origin_membership),
        "families": dict(Counter(x["family"] for x in items)),
        "bit_bands": dict(Counter(x["bit_band"] for x in items)),
        "pools": pools_summary,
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
        f"[STAGE] {info['cohort_size']}p verified (min_bits={info['min_bits']}b, "
        f"init_1000={info['init_1000_ops']:,}, head_pk48={info['init_1000_pk48']}, "
        f"cohort_ops={info['cohort_ops']:,}, cohort_pk48={info['cohort_pk48']})\n"
        f"  passes={info['passes']}\n"
        f"  tiers={info['tiers']}\n"
        f"  primary_origins={info['primary_origins']}\n"
        f"  families={info['families']}\n"
        f"  bit_bands={info['bit_bands']}",
        flush=True,
    )
    print("  22-Parent Memetic Pool:")
    for p in info["pools"]:
        status = "ACTIVE" if p["active"] else "0-OVERLAP"
        print(
            f"    {p['file']:44s}: {status:9s} rows={p['rows']:3d} diff_from_init={p['diff_from_init']:3d} ({p['bytes']/1e3:6.1f} KB)",
            flush=True,
        )
    for ss in info["shards"]:
        print(
            f"  shard_{ss['shard_index']:02d} ({ss['worker_slug']}): n={ss['count']:2d} s2_waves={ss['s2_waves']} "
            f"passes={ss['passes']} families={ss['families']} bit_bands={ss['bit_bands']} "
            f"tiers={ss['tiers']} ops={ss['init_ops']:,} pk48={ss['init_pk48']} "
            f"est_wall={ss['est_total_wall_min']}m seed={ss['seed']}",
            flush=True,
        )

    if args.stage_only:
        return 0

    username = get_username()
    dataset_ref = f"{username}/{DATASET_SLUG}"

    import kaggle
    api = kaggle.api

    # Pre-push server verification on ALL 3 reusable private CPU worker slots
    assert len(info["shards"]) == 3, "CONCURRENCY GUARDRAIL: TASK-116 must launch EXACTLY 3 CPU shards!"
    for ss in info["shards"]:
        kernel_ref = f"{username}/{ss['worker_slug']}"
        st = api.kernels_status(kernel_ref)
        s_str = str(getattr(st, "status", st)).upper()
        if "RUNNING" in s_str or "QUEUED" in s_str:
            raise RuntimeError(f"WORKER BUSY: {kernel_ref} is currently {s_str}; aborting push!")
        pre_srv = verify_kernel_private_on_server(kernel_ref)
        if not pre_srv.get("is_private") or pre_srv.get("enable_gpu") or pre_srv.get("enable_tpu") or pre_srv.get("enable_internet"):
            raise RuntimeError(f"PRE-PUSH SAFETY CHECK FAILED for {kernel_ref}: {pre_srv}")
        print(
            f"[PRE-CHECK] {kernel_ref} status={s_str} v{pre_srv.get('current_version_number')} "
            f"private={pre_srv['is_private']} gpu={pre_srv['enable_gpu']} tpu={pre_srv['enable_tpu']} "
            f"internet={pre_srv.get('enable_internet')}",
            flush=True,
        )

    pkg_info = None
    if not args.skip_package:
        staged = build_staged_dataset(
            slug=DATASET_SLUG,
            title=DATASET_TITLE,
            username=username,
            includes=[
                "cpp",
                "src",
                "warmstart",
                "pools",
                "shards",
                "v9_microflywheel_sm120_worker.py",
            ],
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
                "TASK-116: Wave 21 3xCPU 2-stage micro-flywheel (min_peak_sched 15s/p -> "
                "Triwalk v9 230s/p, 22-parent pool) on 120 >=46b puzzles (T1 14p + T2 67p + T3 39p) vs 139,037 head"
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

    GEN_DIR.mkdir(parents=True, exist_ok=True)
    workers = []

    for ss in info["shards"]:
        si = ss["shard_index"]
        pids = ss["puzzle_ids"]
        slug_tail = ss["worker_slug"]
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
            "time_budget_sec": 10800,
            "build_timeout_sec": 300,
            "competition_slug": COMPETITION_SLUG,
            "dataset_ref": dataset_ref,
            "build_cmd": "true",
            "run_cmd": "python3 /tmp/santa_work/v9_microflywheel_sm120_worker.py {shard_spec}",
        }
        (wdir / "worker.py").write_text(render_worker_script(worker_cfg), encoding="utf-8")
        meta_k = {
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
        enforce_private_kernel_metadata(meta_k)
        (wdir / "kernel-metadata.json").write_text(json.dumps(meta_k, indent=2) + "\n", encoding="utf-8")

        push_sec = 0.0
        for attempt in range(5):
            t0 = time.perf_counter()
            try:
                resp = api.kernels_push(str(wdir), timeout=None, acc=None, no_run=False)
                push_sec = round(time.perf_counter() - t0, 3)
                err = getattr(resp, "error", None) if resp is not None else "null response"
                if err:
                    raise RuntimeError(f"Kernel push failed for {kernel_ref}: {err}")
                break
            except Exception as exc:
                if "429" in str(exc) and attempt < 4:
                    wait_s = 10 * (attempt + 1)
                    print(f"[RETRY 429] {kernel_ref} sleeping {wait_s}s...", flush=True)
                    time.sleep(wait_s)
                    continue
                raise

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
        "cohort_size": info["cohort_size"],
        "init_1000_ops": info["init_1000_ops"],
        "init_1000_pk48": info["init_1000_pk48"],
        "cohort_ops": info["cohort_ops"],
        "cohort_pk48": info["cohort_pk48"],
        "min_bits": info["min_bits"],
        "passes": info["passes"],
        "strata": info["strata"],
        "tiers": info["tiers"],
        "primary_origins": info["primary_origins"],
        "origin_membership_all": info["origin_membership_all"],
        "families": info["families"],
        "bit_bands": info["bit_bands"],
        "stage1_sec_per_puzzle": STAGE1_SEC_PER_PUZZLE,
        "stage1_pure_topo_frac": STAGE1_PURE_TOPO_FRAC,
        "pass_flags": PASS_FLAGS,
        "pass_sec": PASS_SEC,
        "base_seed": BASE_SEED,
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
