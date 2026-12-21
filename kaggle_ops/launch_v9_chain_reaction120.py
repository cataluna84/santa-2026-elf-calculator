#!/usr/bin/env python3
"""TASK-120: Wave 21 3xCPU 2-Stage Chain-Reaction Micro-Flywheel
(`min_peak_sched` 15s/p -> `Triwalk v9` 230s/p) on ALL 54 Unchained Wave-21 >=46b Heads
(EXP-099..EXP-112) + Top 66 Highest-Ops Un-Decompressed >=46b Raw-Solver Heads
(120 Puzzles Total, 40p/shard, 10 exact full 4-core waves/shard).

Runs strictly remotely on EXACTLY 3 existing idle private Kaggle 4-core CPU shards:
  - cataluna84/santa-2026-cpsat-w20-360-s00 (shard 0, seed 202612000)
  - cataluna84/santa-2026-cpu-worker-03     (shard 1, seed 202612001)
  - cataluna84/santa-2026-cpu-worker-04     (shard 2, seed 202612002)
0.000h GPU quota, ZERO local compute.

Cohort (120 unique >=46b puzzles, 40/40/40 per shard = exact 10 full 4-core waves/shard):
  - Tier 1 (54p — ALL unchained Wave-21 >=46b heads):
      Every scored >=46b puzzle whose current store/best/<pid>.json `run_id` matches any of:
        EXP-099, EXP-103, EXP-104, EXP-107, EXP-108, EXP-109, EXP-110, EXP-112
      (Includes scored_0370 at pk=48, all 10 TASK-118 strict op winners + 12 T118 ties,
       13 TASK-116 heads, 10 unchained TASK-105 60b winners, 4 T115, 3 T109, 2 T113.)
      Always kept regardless of TASK-119 overlap because TASK-119 froze pre-TASK-118 and
      does not run Stage-1 min_peak_sched.
  - Tier 2 (66p — Top 66 highest-ops un-decompressed >=46b raw-solver heads):
      Top 66 highest-ops >=46b puzzles NOT in Tier 1 and NOT in TASK-119's active cohort
      whose current store/best/<pid>.json `solver` does NOT contain `min_peak`.

2-Stage Micro-Flywheel per shard (40p/shard, ~50 min wall):
  - Stage 0: Compile cpp/min_peak_sched/ & cpp/triwalk_v9/ remotely with:
      g++ -O3 -std=c++20 -march=native -fopenmp -pthread -Wall -Wextra -Wpedantic -Werror
  - Stage 1: Fresh cpp/min_peak_sched/ Stage-C Rewire (15s/p, 4 threads, pure_topo_frac=0.62)
      -> ~600s/shard, accepting strictly better (ops, peak_live) into live stage1_best.csv.
  - Stage 2: cpp/triwalk_v9/ (230s/p, --threads 4, --init = stage1_best.csv, full updated
      Wave 15-21 33-spec multi-parent Memetic Pool, exact 17F + Move 19 cap 52 flags):
      - pass_sm_le45 (64p total: 24/20/20):      --soft-reg-cap 52 --no-17d --no-move18
      - pass_ge46_indmix (56p total: 16/20/20):  --soft-reg-cap 52 --no-17d --no-17e --no-move18
                                                 --no-hub-insert --no-mitm3 --no-internal-lll --no-midtree-rr
  - Stage 3: Strict per-puzzle verification & monotone best across {init_139012, Stage 1, Stage 2}.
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

DATASET_SLUG = "santa-2026-v9-chain-reaction120"
DATASET_TITLE = "Santa 2026 V9 Chain Reaction120"
WORKER_SLUGS = (
    "santa-2026-cpsat-w20-360-s00",
    "santa-2026-cpu-worker-03",
    "santa-2026-cpu-worker-04",
)
BATCH_ID = "v9_chain_reaction120"
NUM_SHARDS = 3
BASE_SEED = 202612000
STAGE1_SEC_PER_PUZZLE = 15
STAGE1_PURE_TOPO_FRAC = 0.62
STAGE2_SEC_PER_PUZZLE = 230

PASS_ORDER = ("pass_sm_le45", "pass_ge46_indmix")
PASS_SEC = {
    "pass_sm_le45": STAGE2_SEC_PER_PUZZLE,
    "pass_ge46_indmix": STAGE2_SEC_PER_PUZZLE,
}
PASS_FLAGS = {
    "pass_sm_le45": ["--soft-reg-cap", "52", "--no-17d", "--no-move18"],
    "pass_ge46_indmix": [
        "--soft-reg-cap",
        "52",
        "--no-17d",
        "--no-17e",
        "--no-move18",
        "--no-hub-insert",
        "--no-mitm3",
        "--no-internal-lll",
        "--no-midtree-rr",
    ],
}

RUN_DIR = WORKSPACE_ROOT / "runs/kaggle_v9_chain_reaction120"
SNAP_DIR = WORKSPACE_ROOT / "kaggle_ops/staging/v9_chain_reaction120_snapshot"
GEN_DIR = DEFAULT_GENERATED_DIR / BATCH_ID
INIT_SRC = WORKSPACE_ROOT / "submissions/cleanroom_wave8_current.csv"
INIT_DST = RUN_DIR / "init_139012.csv"
STORE_BEST_DIR = WORKSPACE_ROOT / "store/best"
META_PATH = WORKSPACE_ROOT / "benchmarks/scored_metadata.json"
TASK119_MANIFEST_PATH = WORKSPACE_ROOT / "runs/kaggle_v9_sibling_harvest60/batch_manifest.json"
TASK118_SUMMARY_PATH = WORKSPACE_ROOT / "runs/kaggle_v9_microflywheel_ge46_tail120/finalize_summary.json"

EXPECTED_HEAD_OPS = 139012
EXPECTED_HEAD_PK48 = 11

TIER1_RUN_PREFIXES = (
    "EXP-099",
    "EXP-103",
    "EXP-104",
    "EXP-107",
    "EXP-108",
    "EXP-109",
    "EXP-110",
    "EXP-112",
)

RUN_ID_TO_TAG = {
    "EXP-099": ("task105", "t1_exp099_t105_decomp84"),
    "EXP-103": ("task109", "t1_exp103_t109_decomp150"),
    "EXP-104": ("task110", "t1_exp104_t110_decomp113"),
    "EXP-107": ("task114", "t1_exp107_t114_stagec_sm150"),
    "EXP-108": ("task113", "t1_exp108_t113_d3_decomp40"),
    "EXP-109": ("task115", "t1_exp109_t115_ultra_deep_pk48"),
    "EXP-110": ("task116", "t1_exp110_t116_microflywheel_sm120"),
    "EXP-112": ("task118", "t1_exp112_t118_microflywheel_ge46"),
}

# Full updated Wave 15-21 Multi-Parent Memetic Pool (33 specs, including TASK-118 + TASK-117 siblings)
POOL_SPECS_33: List[tuple[str, List[Path]]] = [
    ("pool_01_init_139012.csv", [INIT_DST]),
    (
        "pool_02_task118_v9_microflywheel_ge46_tail120.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_v9_microflywheel_ge46_tail120/v9_microflywheel_ge46_tail120_raw.csv",
            WORKSPACE_ROOT / "runs/kaggle_v9_microflywheel_ge46_tail120/v9_microflywheel_ge46_tail120_best.csv",
            WORKSPACE_ROOT / "runs/kaggle_v9_microflywheel_ge46_tail120/v9_microflywheel_ge46_tail120_stage1.csv",
        ],
    ),
    (
        "pool_03_task117_min_peak_siblings200_best.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_min_peak_siblings200/min_peak_siblings200_best.csv",
            WORKSPACE_ROOT / "runs/kaggle_min_peak_siblings200/init_cohort200.csv",
        ],
    ),
    (
        "pool_04_task117_siblings_L1.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_min_peak_siblings200/siblings/shard_00_L1.csv",
            WORKSPACE_ROOT / "runs/kaggle_min_peak_siblings200/siblings/shard_01_L1.csv",
        ],
    ),
    (
        "pool_05_task117_siblings_L2.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_min_peak_siblings200/siblings/shard_00_L2.csv",
            WORKSPACE_ROOT / "runs/kaggle_min_peak_siblings200/siblings/shard_01_L2.csv",
        ],
    ),
    (
        "pool_06_task117_siblings_L3.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_min_peak_siblings200/siblings/shard_00_L3.csv",
            WORKSPACE_ROOT / "runs/kaggle_min_peak_siblings200/siblings/shard_01_L3.csv",
        ],
    ),
    (
        "pool_07_task116_v9_microflywheel_sm120.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_v9_microflywheel_sm120/v9_microflywheel_sm120_raw.csv",
            WORKSPACE_ROOT / "runs/kaggle_v9_microflywheel_sm120/v9_microflywheel_sm120_best.csv",
            WORKSPACE_ROOT / "runs/kaggle_v9_microflywheel_sm120/v9_microflywheel_sm120_stage1.csv",
        ],
    ),
    (
        "pool_08_task115_ultra_deep_pk48_30.csv",
        [WORKSPACE_ROOT / "runs/kaggle_ultra_deep_pk48_30/ultra_deep_pk48_30_best.csv"],
    ),
    (
        "pool_09_task114_v9_stagec_sm_harvest150.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_v9_stagec_sm_harvest150/v9_stagec_sm_harvest150_raw.csv",
            WORKSPACE_ROOT / "runs/kaggle_v9_stagec_sm_harvest150/v9_stagec_sm_harvest150_best.csv",
        ],
    ),
    (
        "pool_10_task113_d3_warm_decomp40.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_d3_warm_decomp40/d3_warm_decomp40_best.csv",
            WORKSPACE_ROOT / "runs/kaggle_d3_warm_decomp40/init_frozen_40.csv",
        ],
    ),
    (
        "pool_11_task112_min_peak_sched_sm_tail.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_min_peak_sched_sm_tail/min_peak_sched_sm_tail_best.csv",
            WORKSPACE_ROOT / "runs/kaggle_min_peak_sched_sm_tail/init_frozen_tail.csv",
        ],
    ),
    (
        "pool_12_task111_min_peak_sched_sm300.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_min_peak_sched_sm300/min_peak_sched_sm300_best.csv",
            WORKSPACE_ROOT / "runs/kaggle_min_peak_sched_sm300/init_frozen_300.csv",
        ],
    ),
    (
        "pool_13_task110_v9_t108_decomp113.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_v9_t108_decomp113/v9_t108_decomp113_raw.csv",
            WORKSPACE_ROOT / "runs/kaggle_v9_t108_decomp113/v9_t108_decomp113_best.csv",
        ],
    ),
    (
        "pool_14_task109_v9_t106_decomp150.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_v9_t106_decomp150/v9_t106_decomp150_raw.csv",
            WORKSPACE_ROOT / "runs/kaggle_v9_t106_decomp150/v9_t106_decomp150_best.csv",
        ],
    ),
    (
        "pool_15_task108_min_peak_sched_rest200.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_min_peak_sched_rest200/min_peak_sched_rest200_best.csv",
            WORKSPACE_ROOT / "runs/kaggle_min_peak_sched_rest200/init_frozen_200.csv",
        ],
    ),
    (
        "pool_16_task106_min_peak_sched240.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_min_peak_sched240/min_peak_sched240_best.csv",
            WORKSPACE_ROOT / "runs/kaggle_min_peak_sched240/init_frozen_240.csv",
        ],
    ),
    (
        "pool_17_task105_v9_t102_decomp84.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_v9_t102_decomp84/v9_t102_decomp84_raw.csv",
            WORKSPACE_ROOT / "runs/kaggle_v9_t102_decomp84/v9_t102_decomp84_best.csv",
        ],
    ),
    (
        "pool_18_task104_v9_t103_cascade.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_v9_t103_cascade/v9_t103_cascade_raw.csv",
            WORKSPACE_ROOT / "runs/kaggle_v9_t103_cascade/v9_t103_cascade_best.csv",
        ],
    ),
    (
        "pool_19_task103_crossed_pool.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_cpsat_w20_final360/cpsat_w20_final360_crossed_pool.csv",
            WORKSPACE_ROOT / "runs/kaggle_cpsat_w20_final360/cpsat_w20_final360_best.csv",
        ],
    ),
    (
        "pool_20_task102_min_peak_sched90.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_min_peak_sched90/min_peak_sched90_best.csv",
            WORKSPACE_ROOT / "runs/kaggle_min_peak_sched90/init_frozen_90.csv",
        ],
    ),
    (
        "pool_21_task101_v9_t99_t98.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_v9_t99_t98_cascade/v9_t99_t98_cascade_raw.csv",
            WORKSPACE_ROOT / "runs/kaggle_v9_t99_t98_cascade/v9_t99_t98_cascade_best.csv",
        ],
    ),
    (
        "pool_22_task100_d3_warm_collapse40.csv",
        [WORKSPACE_ROOT / "runs/kaggle_d3_warm_collapse40/d3_warm_collapse40_best.csv"],
    ),
    (
        "pool_23_task99_crossed_pool.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_cpsat_w20_unseen360/cpsat_w20_unseen360_crossed_pool.csv",
            WORKSPACE_ROOT / "runs/kaggle_cpsat_w20_unseen360/cpsat_w20_unseen360_best.csv",
        ],
    ),
    (
        "pool_24_task98_v9_cpsat_t96.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_v9_cpsat_t96_cascade/v9_cpsat_t96_cascade_raw.csv",
            WORKSPACE_ROOT / "runs/kaggle_v9_cpsat_t96_cascade/v9_cpsat_t96_cascade_best.csv",
        ],
    ),
    (
        "pool_25_task96_v9_bm5_decoupled96.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_v9_bm5_decoupled96/v9_bm5_decoupled96_raw.csv",
            WORKSPACE_ROOT / "runs/kaggle_v9_bm5_decoupled96/v9_bm5_decoupled96_best.csv",
        ],
    ),
    (
        "pool_26_task95_crossed_pool.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_cpsat_w20_360/cpsat_w20_360_crossed_pool.csv",
            WORKSPACE_ROOT / "runs/kaggle_cpsat_w20_360/cpsat_w20_360_best.csv",
        ],
    ),
    (
        "pool_27_task94_bm5_evo52.csv",
        [WORKSPACE_ROOT / "runs/kaggle_bm5_lean_t92_evo52/bm5_lean_t92_evo52_best.csv"],
    ),
    (
        "pool_28_task92_v9_decoupled230.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_v9_decoupled230/v9_decoupled230_raw.csv",
            WORKSPACE_ROOT / "runs/kaggle_v9_decoupled230/v9_decoupled230_best.csv",
        ],
    ),
    (
        "pool_29_w19_bm5_lean.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_bm5_lean_p2_140/bm5_lean_p2_140_best.csv",
            WORKSPACE_ROOT / "runs/kaggle_bm5_lean_56_60b/bm5_lean_56_60b_best.csv",
            WORKSPACE_ROOT / "runs/kaggle_bm5_lean_46_55b/bm5_lean_46_55b_best.csv",
        ],
    ),
    (
        "pool_30_w18_v9_cascade_sm.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_v9_cascade240/v9_cascade240_raw.csv",
            WORKSPACE_ROOT / "runs/kaggle_v9_mix56_sm227/v9_mix56_sm227_raw.csv",
            WORKSPACE_ROOT / "runs/kaggle_v9_sm_rem300/v9_sm_rem300_raw.csv",
        ],
    ),
    (
        "pool_31_w17_v9_indmix474_sm510.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_v9_indmix474/v9_indmix474_raw.csv",
            WORKSPACE_ROOT / "runs/kaggle_v9_sm510/v9_sm510_raw.csv",
        ],
    ),
    (
        "pool_32_w16_tw8_indmix_sm.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_tw8_indmix428/tw8_indmix428_best.csv",
            WORKSPACE_ROOT / "runs/kaggle_tw8_sm510/tw8_sm510_raw.csv",
        ],
    ),
    (
        "pool_33_bm_v4_lean.csv",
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
"""Remote Kaggle 4-core CPU worker for TASK-120: Wave 21 3xCPU 2-Stage Chain-Reaction Micro-Flywheel
(`min_peak_sched` 15s/p -> `Triwalk v9` 230s/p) on 120 >=46b puzzles (40/40/40 per shard,
exact 10 full 4-core waves/shard).

Stage 0: Compile cpp/min_peak_sched/ and cpp/triwalk_v9/ remotely with strict -Werror flags:
  g++ -O3 -std=c++20 -march=native -fopenmp -pthread -Wall -Wextra -Wpedantic -Werror
Stage 1: Fresh cpp/min_peak_sched/ Stage-C rewire (15s/p, 4 threads, pure_topo_frac=0.62)
  on all 40 shard puzzles (~600s/shard), strictly picking shorter ops or equal ops + lower peak.
Stage 2: Stratum-specific Triwalk v9 passes (230s/p, 4 threads, seed=202612000+shard,
  curated active parents from updated Wave 15-21 33-spec Memetic Pool, --init = Stage 1 output):
  - pass_sm_le45:      --soft-reg-cap 52 --no-17d --no-move18
  - pass_ge46_indmix:  --soft-reg-cap 52 --no-17d --no-17e --no-move18
                       --no-hub-insert --no-mitm3 --no-internal-lll --no-midtree-rr
Stage 3: Strict per-puzzle verification & monotone best across {init_139012, Stage 1, Stage 2}.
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

BASE_SEED = 202612000
STAGE1_SEC = 15
STAGE1_PURE_TOPO_FRAC = "0.62"
PASS_CONFIGS = [
    (
        "pass_sm_le45",
        230,
        BASE_SEED,
        ["--soft-reg-cap", "52", "--no-17d", "--no-move18"],
    ),
    (
        "pass_ge46_indmix",
        230,
        BASE_SEED,
        [
            "--soft-reg-cap",
            "52",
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
        print("Usage: v9_chain_reaction120_worker.py <shard_spec.json>", file=sys.stderr)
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
    warmstart_csv = work_dir / "warmstart/init_139012.csv"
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
    # Stage 1: Fresh min_peak_sched Stage-C Rewire (15s/p, 4 threads)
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
    #          curated active parents from Wave 15-21 33-spec Memetic Pool)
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
    # Stage 3: Strict verification & monotone best across {init_139012, Stage 1, Stage 2}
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
    store_run_id: str,
    store_solver: str,
    puzzles: dict,
    meta: dict,
    init_map: Dict[str, str],
    extra_origins: List[str] | None = None,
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
    if extra_origins:
        origins_all.extend(extra_origins)

    return {
        "id": pid,
        "tier": tier,
        "primary_origin": primary_origin,
        "src_task": src_task,
        "store_run_id": store_run_id,
        "store_solver": store_solver,
        "origins_all": sorted(set(origins_all)),
        "prior_info": prior_info or {},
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


def snake_balance_with_caps(
    items: List[dict],
    capacities: List[int],
) -> List[List[dict]]:
    """Snake-balance items sorted by (ops desc, bits desc, id asc) into shards with exact capacities."""
    n_shards = len(capacities)
    assert sum(capacities) == len(items), f"Capacity sum {sum(capacities)} != len(items) {len(items)}"
    ordered = sorted(items, key=lambda x: (-int(x["init_len"]), -int(x["bits"]), x["id"]))
    buckets: List[List[dict]] = [[] for _ in range(n_shards)]
    rem = list(capacities)
    direction = 1
    while ordered:
        seq = range(n_shards) if direction == 1 else range(n_shards - 1, -1, -1)
        progressed = False
        for si in seq:
            if rem[si] > 0 and ordered:
                buckets[si].append(ordered.pop(0))
                rem[si] -= 1
                progressed = True
        assert progressed
        direction *= -1
    return buckets


def stage_all() -> dict[str, Any]:
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    shards_dir = RUN_DIR / "shards"
    shards_dir.mkdir(parents=True, exist_ok=True)

    # 1. Freeze verified store head -> runs/kaggle_v9_chain_reaction120/init_139012.csv
    if not INIT_SRC.is_file():
        raise FileNotFoundError(f"Missing store head CSV: {INIT_SRC}")
    shutil.copy2(INIT_SRC, INIT_DST)
    init_map = _load_csv_filtered(INIT_DST)
    assert len(init_map) == 1000, f"Expected 1000 scored rows, got {len(init_map)}"

    puzzles = load_puzzles(WORKSPACE_ROOT / "data/puzzles.csv")
    meta = json.loads(META_PATH.read_text(encoding="utf-8"))["puzzles"]

    total_1000 = 0
    head_pk48 = 0
    vrs = {}
    for pid, prog in init_map.items():
        vr = verify_program(puzzles[pid], prog, program_json=prog, compute_diagnostics=True)
        assert vr.valid, f"Invalid store head on {pid}: {vr.error}"
        vrs[pid] = vr
        total_1000 += vr.length
        if vr.peak_live_at_cap:
            head_pk48 += 1
    assert total_1000 == EXPECTED_HEAD_OPS, f"Expected {EXPECTED_HEAD_OPS} store head ops, got {total_1000}"
    assert head_pk48 == EXPECTED_HEAD_PK48, f"Expected {EXPECTED_HEAD_PK48} head pk48, got {head_pk48}"

    # 2. Check TASK-119's active cohort (if present) so Tier 2 avoids redundant overlap
    t119_ids: set[str] = set()
    if TASK119_MANIFEST_PATH.is_file():
        t119_m = json.loads(TASK119_MANIFEST_PATH.read_text(encoding="utf-8"))
        for w in t119_m.get("workers", []):
            t119_ids.update(w.get("puzzle_ids", []))

    t118_op_winners: set[str] = set()
    t118_lower_peak_ties: set[str] = set()
    if TASK118_SUMMARY_PATH.is_file():
        t118_s = json.loads(TASK118_SUMMARY_PATH.read_text(encoding="utf-8"))
        t118_op_winners = {d["id"] for d in t118_s.get("all_drops", [])}
        t118_lower_peak_ties = {d["id"] for d in t118_s.get("lower_peak_ties", [])}

    # 3. Construct exact 120-puzzle cohort:
    #    - Tier 1 (54p): ALL >=46b puzzles whose live store/best/<pid>.json run_id matches EXP-099..EXP-112
    #    - Tier 2 (66p): Top 66 highest-ops >=46b puzzles NOT in Tier 1 and NOT in TASK-119 whose
    #                    store/best/<pid>.json solver does NOT contain `min_peak`
    tier1_items: List[dict] = []
    tier2_cands: List[tuple[int, int, str, str, str]] = []
    seen_ids: set[str] = set()

    for pid in sorted(puzzles.keys()):
        pz = puzzles[pid]
        bits = max(pz.targets).bit_length()
        if bits < 46:
            continue
        sp = STORE_BEST_DIR / f"{pid}.json"
        if not sp.is_file():
            raise FileNotFoundError(f"Missing store/best file for {pid}: {sp}")
        sobj = json.loads(sp.read_text(encoding="utf-8"))
        rid = str(sobj.get("run_id") or "")
        sol = str(sobj.get("solver") or "")

        matched_pref = next((pref for pref in TIER1_RUN_PREFIXES if rid.startswith(pref) or pref in rid), None)
        if matched_pref is not None:
            src_task, porig = RUN_ID_TO_TAG[matched_pref]
            extra_o: List[str] = []
            if pid in t118_op_winners:
                extra_o.append("t1_t118_op_winner")
            elif pid in t118_lower_peak_ties:
                extra_o.append("t1_t118_lower_peak_tie")
            if pid in t119_ids:
                extra_o.append("overlaps_t119")
            seen_ids.add(pid)
            tier1_items.append(
                build_item(
                    pid=pid,
                    src_task=src_task,
                    tier="tier1_unchained_w21_54",
                    primary_origin=porig,
                    store_run_id=rid,
                    store_solver=sol,
                    puzzles=puzzles,
                    meta=meta,
                    init_map=init_map,
                    extra_origins=extra_o,
                )
            )
        elif "min_peak" not in sol.lower() and pid not in t119_ids:
            tier2_cands.append((vrs[pid].length, bits, pid, rid, sol))

    assert len(tier1_items) == 54, f"Expected 54 Tier-1 unchained Wave-21 >=46b heads, got {len(tier1_items)}"
    assert "scored_0370" in seen_ids, "Expected scored_0370 (pk=48) in Tier 1!"
    assert t118_op_winners.issubset(seen_ids), f"Missing T118 op winners in Tier 1: {t118_op_winners - seen_ids}"

    tier2_cands.sort(key=lambda t: (-t[0], -t[1], t[2]))
    assert len(tier2_cands) >= 66, f"Expected >=66 Tier-2 raw-solver candidates, got {len(tier2_cands)}"

    tier2_items: List[dict] = []
    for _, _, pid, rid, sol in tier2_cands[:66]:
        assert pid not in seen_ids
        seen_ids.add(pid)
        sol_low = sol.lower()
        if "triwalk_v9" in sol_low:
            porig = "t2_raw_triwalk_v9"
        elif "triwalk_v8" in sol_low or "tw8" in sol_low:
            porig = "t2_raw_triwalk_v8"
        elif "triwalk_v6" in sol_low or "tw6" in sol_low or "triwalk_v7" in sol_low:
            porig = "t2_raw_triwalk_v6_v7"
        elif "bm" in sol_low or "bilinear" in sol_low:
            porig = "t2_raw_bmitm"
        else:
            porig = "t2_raw_other"
        tier2_items.append(
            build_item(
                pid=pid,
                src_task=rid or sol or "raw",
                tier="tier2_raw_solver_66",
                primary_origin=porig,
                store_run_id=rid,
                store_solver=sol,
                puzzles=puzzles,
                meta=meta,
                init_map=init_map,
                extra_origins=["t2_raw_non_min_peak"],
            )
        )

    items = tier1_items + tier2_items
    assert len(items) == 120, f"Expected 120 total puzzles, got {len(items)}"
    assert all(int(x["bits"]) >= 46 for x in items), "Found <46b puzzle in cohort!"
    target_set = {x["id"] for x in items}
    assert len(target_set) == 120

    t119_overlap_t1 = sorted(x["id"] for x in tier1_items if x["id"] in t119_ids)
    t119_overlap_t2 = sorted(x["id"] for x in tier2_items if x["id"] in t119_ids)
    assert len(t119_overlap_t2) == 0, f"Tier 2 must have 0 overlap with TASK-119, got {t119_overlap_t2}"

    # 4. Snake-balance 40/40/40 puzzles across 3 shards sorted by (ops desc, max_bits desc, id)
    #    with exact 4-core wave alignment per pass when pass totals are multiples of 4:
    #      pass_sm_le45 (64p) -> [24, 20, 20] (6, 5, 5 full waves)
    #      pass_ge46_indmix (56p) -> [16, 20, 20] (4, 5, 5 full waves)
    #    => Every shard has exact 40 puzzles and exact 10 full 4-core waves (0 idle cores)!
    sm_items = [x for x in items if x["pass_key"] == "pass_sm_le45"]
    im_items = [x for x in items if x["pass_key"] == "pass_ge46_indmix"]
    if len(sm_items) == 64 and len(im_items) == 56:
        sm_buckets = snake_balance_with_caps(sm_items, [24, 20, 20])
        im_buckets = snake_balance_with_caps(im_items, [16, 20, 20])
        buckets = [sm_buckets[si] + im_buckets[si] for si in range(NUM_SHARDS)]
    else:
        # Generic fallback: per-pass snake across 3 shards
        buckets = [[] for _ in range(NUM_SHARDS)]
        for pk in PASS_ORDER:
            sub_pk = [x for x in items if x["pass_key"] == pk]
            sub_pk.sort(key=lambda x: (-int(x["init_len"]), -int(x["bits"]), x["id"]))
            for idx, it in enumerate(sub_pk):
                cycle = idx // NUM_SHARDS
                pos = idx % NUM_SHARDS
                si = pos if (cycle % 2 == 0) else (NUM_SHARDS - 1 - pos)
                buckets[si].append(it)

    assert [len(b) for b in buckets] == [40, 40, 40], f"Unbalanced shards: {[len(b) for b in buckets]}"

    # 5. Curate & strictly verify Wave 15-21 33-spec multi-parent Memetic Pool
    pools_summary = curate_pools(POOL_SPECS_33, RUN_DIR / "pools", target_set, puzzles, init_map)

    # 6. Write shard files & cohort metadata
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

    # 7. Build clean-room dataset snapshot (NO competition data/puzzles.csv — mounted via competition_sources)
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

    _write_csv_map(SNAP_DIR / "warmstart/init_139012.csv", [(pid, init_map[pid]) for pid in sorted(target_set)])
    for pf in sorted((RUN_DIR / "pools").glob("pool_*.csv")):
        shutil.copy2(pf, SNAP_DIR / "pools" / pf.name)
    for sf in sorted(shards_dir.glob("shard_*")):
        shutil.copy2(sf, SNAP_DIR / "shards" / sf.name)

    runner_path = SNAP_DIR / "v9_chain_reaction120_worker.py"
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
        "t119_overlap_tier1": t119_overlap_t1,
        "t119_overlap_tier2": t119_overlap_t2,
        "tier2_raw_candidates_total": len(tier2_cands),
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
        f"  t119_overlap_t1={info['t119_overlap_tier1']} t119_overlap_t2={info['t119_overlap_tier2']}\n"
        f"  passes={info['passes']}\n"
        f"  tiers={info['tiers']}\n"
        f"  primary_origins={info['primary_origins']}\n"
        f"  families={info['families']}\n"
        f"  bit_bands={info['bit_bands']}",
        flush=True,
    )
    print("  Wave 15-21 Multi-Parent Memetic Pool:")
    for p in info["pools"]:
        status = "ACTIVE" if p["active"] else "0-OVERLAP"
        print(
            f"    {p['file']:48s}: {status:9s} rows={p['rows']:3d} diff_from_init={p['diff_from_init']:3d} ({p['bytes']/1e3:6.1f} KB)",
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
    assert len(info["shards"]) == 3, "CONCURRENCY GUARDRAIL: TASK-120 must launch EXACTLY 3 CPU shards!"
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
                "v9_chain_reaction120_worker.py",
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
                "TASK-120: Wave 21 3xCPU 2-stage chain-reaction micro-flywheel (min_peak_sched 15s/p -> "
                "Triwalk v9 230s/p, Wave 15-21 33-spec pool) on 54 unchained Wave-21 >=46b heads "
                "+ 66 highest-ops raw-solver heads (120p total) vs 139,012 head"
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
            "run_cmd": "python3 /tmp/santa_work/v9_chain_reaction120_worker.py {shard_spec}",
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
        "t119_overlap_tier1": info["t119_overlap_tier1"],
        "t119_overlap_tier2": info["t119_overlap_tier2"],
        "tier2_raw_candidates_total": info["tier2_raw_candidates_total"],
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
