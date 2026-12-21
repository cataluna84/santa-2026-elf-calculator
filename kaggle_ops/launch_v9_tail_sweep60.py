#!/usr/bin/env python3
"""TASK-122: Wave 21 3xCPU 2-Stage Tail Sweep 60 (`min_peak_sched` 15s/p Tier-1 /
60s/p multi-lineage Tier-2 -> `Triwalk v9` 230s/p) on ALL 48 Remaining Un-Decompressed
Raw-Solver `>=46b` Heads (`ops <= 114`, below TASK-120's Tier-2 ops cutoff) + ALL 12
Current `pk48 == 48` Puzzles (60 Puzzles Total, 20p/shard, exact 5 full 4-core waves/shard).

Runs strictly remotely on EXACTLY 3 existing idle private Kaggle 4-core CPU shards:
  - cataluna84/santa-2026-cpsat-w20-360-s00 (shard 0, seed 202612300)
  - cataluna84/santa-2026-cpu-worker-03     (shard 1, seed 202612301)
  - cataluna84/santa-2026-cpu-worker-04     (shard 2, seed 202612302)
0.000h GPU quota, ZERO local compute.

Cohort (60 unique >=46b puzzles, 20/20/20 per shard = exact 5 full 4-core waves/shard):
  - Tier 1 (48p — ALL remaining un-decompressed raw-solver >=46b heads below TASK-120's
    Tier-2 ops cutoff): every scored >=46b puzzle whose current head ops <= 114 and whose
    store/best/<pid>.json `solver` does NOT contain `min_peak`, NOT in TASK-120's cohort
    (runs/kaggle_v9_chain_reaction120/) and NOT in TASK-119's active cohort
    (runs/kaggle_v9_sibling_harvest60/). TASK-120's Tier 2 hit 7.58% strict op wins on
    exactly this raw-solver class (its top-66 by ops covered 302..114; these are the 48
    remaining below that cutoff, ops 83..113). Overlap with TASK-121's active cohort is
    KEPT (raw-solver heads; TASK-121 runs no Stage-1 min_peak_sched).
  - Tier 2 (12p — ALL current pk48 == 48 puzzles in the frozen 138,999 head):
      scored_0002 (265), scored_0183 (309), scored_0258 (295), scored_0321 (302),
      scored_0331 (273), scored_0370 (288), scored_0450 (298), scored_0493 (259),
      scored_0638 (297), scored_0719 (271), scored_0744 (307), scored_0771 (280).
      Deep Stage-1 min_peak_sched multi-lineage pass (60s/p no-sib, 45s L0 + 40s/sib
      with up to 3 distinct equal-length value-set sibling DAGs from the Wave 15-21
      archive, exactly TASK-115's Stage-1 design).

2-Stage Micro-Flywheel per shard (20p/shard, ~37-42 min wall):
  - Stage 0: Compile cpp/min_peak_sched/ & cpp/triwalk_v9/ remotely with:
      g++ -O3 -std=c++20 -march=native -fopenmp -pthread -Wall -Wextra -Wpedantic -Werror
  - Stage 1a: cpp/min_peak_sched/ (15s/p, 4 threads, pure_topo_frac=0.62) on the 16
      shard Tier-1 puzzles -> ~240s/shard, accepting strictly better (ops, peak_live).
  - Stage 1b: multi-lineage min_peak_sched on the 4 shard Tier-2 pk48 puzzles
      (L0 init + up to 3 equal-length sibling DAGs, T115 budgets) -> strictly best
      verified (ops, peak, steps_at_peak, sum_live) per puzzle.
  - Stage 2: cpp/triwalk_v9/ (230s/p, --threads 4, --init = stage1_best.csv, full updated
      Wave 15-21 36-spec multi-parent Memetic Pool incl. CP-SAT crossed pools +
      TASK-102..120 best CSVs + the frozen 138,999 head itself):
      - pass_sm_le45 (48p: 16/16/16):     --soft-reg-cap 52 --no-17d --no-move18
      - pass_ge46_indmix (12p: 4/4/4):    --soft-reg-cap 52 --no-17d --no-17e --no-move18
                                           --no-hub-insert --no-mitm3 --no-internal-lll --no-midtree-rr
  - Stage 3: Strict per-puzzle verification & monotone best across {init_138999, Stage 1, Stage 2}.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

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

DATASET_SLUG = "santa-2026-v9-tail-sweep60"
DATASET_TITLE = "Santa 2026 V9 Tail Sweep60"
WORKER_SLUGS = (
    "santa-2026-cpsat-w20-360-s00",
    "santa-2026-cpu-worker-03",
    "santa-2026-cpu-worker-04",
)
BATCH_ID = "v9_tail_sweep60"
NUM_SHARDS = 3
BASE_SEED = 202612300
STAGE1_SEC_PER_PUZZLE = 15
STAGE1_PURE_TOPO_FRAC = 0.62
# TASK-115 Stage-1 multi-lineage budgets for the deep pk48 pass (60s/p nominal)
T2_S1_NO_SIB_SEC = 60.0
T2_S1_WITH_SIB_INIT_SEC = 45.0
T2_S1_SIB_SEC = 40.0
MAX_SIBLINGS_PER_PUZZLE = 3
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

RUN_DIR = WORKSPACE_ROOT / "runs/kaggle_v9_tail_sweep60"
SNAP_DIR = WORKSPACE_ROOT / "kaggle_ops/staging/v9_tail_sweep60_snapshot"
GEN_DIR = DEFAULT_GENERATED_DIR / BATCH_ID
INIT_SRC = WORKSPACE_ROOT / "submissions/cleanroom_wave8_current.csv"
INIT_DST = RUN_DIR / "init_138999.csv"
STORE_BEST_DIR = WORKSPACE_ROOT / "store/best"
META_PATH = WORKSPACE_ROOT / "benchmarks/scored_metadata.json"
TASK120_MANIFEST_PATH = WORKSPACE_ROOT / "runs/kaggle_v9_chain_reaction120/batch_manifest.json"
TASK119_MANIFEST_PATH = WORKSPACE_ROOT / "runs/kaggle_v9_sibling_harvest60/batch_manifest.json"
TASK121_MANIFEST_PATH = WORKSPACE_ROOT / "runs/kaggle_v9_eqpeak_siblings97/batch_manifest.json"

EXPECTED_HEAD_OPS = 138999
EXPECTED_HEAD_PK48 = 12
TIER1_EXPECTED = 48
TIER2_EXPECTED = 12

# Full updated Wave 15-21 Multi-Parent Memetic Pool (36 specs: the frozen 138,999 head
# itself + TASK-102..120 best/raw CSVs incl. CP-SAT crossed pools, on top of the
# proven Wave 15-21 lineage pools from TASK-120).
POOL_SPECS_36: List[Tuple[str, List[Path]]] = [
    ("pool_01_init_138999.csv", [INIT_DST]),
    (
        "pool_02_task120_v9_chain_reaction120.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_v9_chain_reaction120/v9_chain_reaction120_raw.csv",
            WORKSPACE_ROOT / "runs/kaggle_v9_chain_reaction120/v9_chain_reaction120_best.csv",
            WORKSPACE_ROOT / "runs/kaggle_v9_chain_reaction120/v9_chain_reaction120_stage1.csv",
        ],
    ),
    (
        "pool_03_task119_v9_sibling_harvest60.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_v9_sibling_harvest60/v9_sibling_harvest60_raw.csv",
            WORKSPACE_ROOT / "runs/kaggle_v9_sibling_harvest60/v9_sibling_harvest60_best.csv",
        ],
    ),
    (
        "pool_04_task118_v9_microflywheel_ge46_tail120.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_v9_microflywheel_ge46_tail120/v9_microflywheel_ge46_tail120_raw.csv",
            WORKSPACE_ROOT / "runs/kaggle_v9_microflywheel_ge46_tail120/v9_microflywheel_ge46_tail120_best.csv",
            WORKSPACE_ROOT / "runs/kaggle_v9_microflywheel_ge46_tail120/v9_microflywheel_ge46_tail120_stage1.csv",
        ],
    ),
    (
        "pool_05_task117_min_peak_siblings200_best.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_min_peak_siblings200/min_peak_siblings200_best.csv",
            WORKSPACE_ROOT / "runs/kaggle_min_peak_siblings200/init_cohort200.csv",
        ],
    ),
    (
        "pool_06_task117_siblings_L1.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_min_peak_siblings200/siblings/shard_00_L1.csv",
            WORKSPACE_ROOT / "runs/kaggle_min_peak_siblings200/siblings/shard_01_L1.csv",
        ],
    ),
    (
        "pool_07_task117_siblings_L2.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_min_peak_siblings200/siblings/shard_00_L2.csv",
            WORKSPACE_ROOT / "runs/kaggle_min_peak_siblings200/siblings/shard_01_L2.csv",
        ],
    ),
    (
        "pool_08_task117_siblings_L3.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_min_peak_siblings200/siblings/shard_00_L3.csv",
            WORKSPACE_ROOT / "runs/kaggle_min_peak_siblings200/siblings/shard_01_L3.csv",
        ],
    ),
    (
        "pool_09_task116_v9_microflywheel_sm120.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_v9_microflywheel_sm120/v9_microflywheel_sm120_raw.csv",
            WORKSPACE_ROOT / "runs/kaggle_v9_microflywheel_sm120/v9_microflywheel_sm120_best.csv",
            WORKSPACE_ROOT / "runs/kaggle_v9_microflywheel_sm120/v9_microflywheel_sm120_stage1.csv",
        ],
    ),
    (
        "pool_10_task115_ultra_deep_pk48_30.csv",
        [WORKSPACE_ROOT / "runs/kaggle_ultra_deep_pk48_30/ultra_deep_pk48_30_best.csv"],
    ),
    (
        "pool_11_task114_v9_stagec_sm_harvest150.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_v9_stagec_sm_harvest150/v9_stagec_sm_harvest150_raw.csv",
            WORKSPACE_ROOT / "runs/kaggle_v9_stagec_sm_harvest150/v9_stagec_sm_harvest150_best.csv",
        ],
    ),
    (
        "pool_12_task113_d3_warm_decomp40.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_d3_warm_decomp40/d3_warm_decomp40_best.csv",
            WORKSPACE_ROOT / "runs/kaggle_d3_warm_decomp40/init_frozen_40.csv",
        ],
    ),
    (
        "pool_13_task112_min_peak_sched_sm_tail.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_min_peak_sched_sm_tail/min_peak_sched_sm_tail_best.csv",
            WORKSPACE_ROOT / "runs/kaggle_min_peak_sched_sm_tail/init_frozen_tail.csv",
        ],
    ),
    (
        "pool_14_task111_min_peak_sched_sm300.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_min_peak_sched_sm300/min_peak_sched_sm300_best.csv",
            WORKSPACE_ROOT / "runs/kaggle_min_peak_sched_sm300/init_frozen_300.csv",
        ],
    ),
    (
        "pool_15_task110_v9_t108_decomp113.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_v9_t108_decomp113/v9_t108_decomp113_raw.csv",
            WORKSPACE_ROOT / "runs/kaggle_v9_t108_decomp113/v9_t108_decomp113_best.csv",
        ],
    ),
    (
        "pool_16_task109_v9_t106_decomp150.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_v9_t106_decomp150/v9_t106_decomp150_raw.csv",
            WORKSPACE_ROOT / "runs/kaggle_v9_t106_decomp150/v9_t106_decomp150_best.csv",
        ],
    ),
    (
        "pool_17_task108_min_peak_sched_rest200.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_min_peak_sched_rest200/min_peak_sched_rest200_best.csv",
            WORKSPACE_ROOT / "runs/kaggle_min_peak_sched_rest200/init_frozen_200.csv",
        ],
    ),
    (
        "pool_18_task106_min_peak_sched240.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_min_peak_sched240/min_peak_sched240_best.csv",
            WORKSPACE_ROOT / "runs/kaggle_min_peak_sched240/init_frozen_240.csv",
        ],
    ),
    (
        "pool_19_task105_v9_t102_decomp84.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_v9_t102_decomp84/v9_t102_decomp84_raw.csv",
            WORKSPACE_ROOT / "runs/kaggle_v9_t102_decomp84/v9_t102_decomp84_best.csv",
        ],
    ),
    (
        "pool_20_task104_v9_t103_cascade.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_v9_t103_cascade/v9_t103_cascade_raw.csv",
            WORKSPACE_ROOT / "runs/kaggle_v9_t103_cascade/v9_t103_cascade_best.csv",
        ],
    ),
    (
        "pool_21_task103_crossed_pool.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_cpsat_w20_final360/cpsat_w20_final360_crossed_pool.csv",
            WORKSPACE_ROOT / "runs/kaggle_cpsat_w20_final360/cpsat_w20_final360_best.csv",
        ],
    ),
    (
        "pool_22_task102_min_peak_sched90.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_min_peak_sched90/min_peak_sched90_best.csv",
            WORKSPACE_ROOT / "runs/kaggle_min_peak_sched90/init_frozen_90.csv",
        ],
    ),
    (
        "pool_23_task101_v9_t99_t98.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_v9_t99_t98_cascade/v9_t99_t98_cascade_raw.csv",
            WORKSPACE_ROOT / "runs/kaggle_v9_t99_t98_cascade/v9_t99_t98_cascade_best.csv",
        ],
    ),
    (
        "pool_24_task100_d3_warm_collapse40.csv",
        [WORKSPACE_ROOT / "runs/kaggle_d3_warm_collapse40/d3_warm_collapse40_best.csv"],
    ),
    (
        "pool_25_task99_crossed_pool.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_cpsat_w20_unseen360/cpsat_w20_unseen360_crossed_pool.csv",
            WORKSPACE_ROOT / "runs/kaggle_cpsat_w20_unseen360/cpsat_w20_unseen360_best.csv",
        ],
    ),
    (
        "pool_26_task98_v9_cpsat_t96.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_v9_cpsat_t96_cascade/v9_cpsat_t96_cascade_raw.csv",
            WORKSPACE_ROOT / "runs/kaggle_v9_cpsat_t96_cascade/v9_cpsat_t96_cascade_best.csv",
        ],
    ),
    (
        "pool_27_task96_v9_bm5_decoupled96.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_v9_bm5_decoupled96/v9_bm5_decoupled96_raw.csv",
            WORKSPACE_ROOT / "runs/kaggle_v9_bm5_decoupled96/v9_bm5_decoupled96_best.csv",
        ],
    ),
    (
        "pool_28_task95_crossed_pool.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_cpsat_w20_360/cpsat_w20_360_crossed_pool.csv",
            WORKSPACE_ROOT / "runs/kaggle_cpsat_w20_360/cpsat_w20_360_best.csv",
        ],
    ),
    (
        "pool_29_task94_bm5_evo52.csv",
        [WORKSPACE_ROOT / "runs/kaggle_bm5_lean_t92_evo52/bm5_lean_t92_evo52_best.csv"],
    ),
    (
        "pool_30_task92_v9_decoupled230.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_v9_decoupled230/v9_decoupled230_raw.csv",
            WORKSPACE_ROOT / "runs/kaggle_v9_decoupled230/v9_decoupled230_best.csv",
        ],
    ),
    (
        "pool_31_w19_bm5_lean.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_bm5_lean_p2_140/bm5_lean_p2_140_best.csv",
            WORKSPACE_ROOT / "runs/kaggle_bm5_lean_56_60b/bm5_lean_56_60b_best.csv",
            WORKSPACE_ROOT / "runs/kaggle_bm5_lean_46_55b/bm5_lean_46_55b_best.csv",
        ],
    ),
    (
        "pool_32_w18_v9_cascade_sm.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_v9_cascade240/v9_cascade240_raw.csv",
            WORKSPACE_ROOT / "runs/kaggle_v9_mix56_sm227/v9_mix56_sm227_raw.csv",
            WORKSPACE_ROOT / "runs/kaggle_v9_sm_rem300/v9_sm_rem300_raw.csv",
        ],
    ),
    (
        "pool_33_w17_v9_indmix474_sm510.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_v9_indmix474/v9_indmix474_raw.csv",
            WORKSPACE_ROOT / "runs/kaggle_v9_sm510/v9_sm510_raw.csv",
        ],
    ),
    (
        "pool_34_w16_tw8_indmix_sm.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_tw8_indmix428/tw8_indmix428_best.csv",
            WORKSPACE_ROOT / "runs/kaggle_tw8_sm510/tw8_sm510_raw.csv",
        ],
    ),
    (
        "pool_35_bm_v4_lean.csv",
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
    (
        "pool_36_task121_init_head_139006.csv",
        [WORKSPACE_ROOT / "runs/kaggle_v9_eqpeak_siblings97/head_139006.csv"],
    ),
]

WORKER_RUNNER_SRC = r'''#!/usr/bin/env python3
"""Remote Kaggle 4-core CPU worker for TASK-122: Wave 21 3xCPU 2-Stage Tail Sweep 60
(`min_peak_sched` 15s/p Tier-1 / 60s/p multi-lineage Tier-2 -> `Triwalk v9` 230s/p)
on 60 puzzles (20/20/20 per shard, exact 5 full 4-core waves/shard).

Stage 0: Compile cpp/min_peak_sched/ and cpp/triwalk_v9/ remotely with strict -Werror flags:
  g++ -O3 -std=c++20 -march=native -fopenmp -pthread -Wall -Wextra -Wpedantic -Werror
Stage 1a: cpp/min_peak_sched/ on the shard's 16 Tier-1 raw-solver tail puzzles
  (15s/p, 4 threads, pure_topo_frac=0.62), strictly picking shorter ops or equal ops + lower peak.
Stage 1b: Multi-lineage cpp/min_peak_sched/ on the shard's 4 Tier-2 pk48 puzzles
  (L0 init + up to 3 distinct equal-length value-set sibling DAGs, T115 budgets:
   60s no-sib / 45s L0 + 40s/sib) -> strictly best verified DAG per puzzle.
Stage 2: Stratum-specific Triwalk v9 passes (230s/p, 4 threads, seed=202612300+shard,
  curated active parents from updated Wave 15-21 36-spec Memetic Pool, --init = Stage 1 output):
  - pass_sm_le45 (16p/shard):     --soft-reg-cap 52 --no-17d --no-move18
  - pass_ge46_indmix (4p/shard):  --soft-reg-cap 52 --no-17d --no-17e --no-move18
                                  --no-hub-insert --no-mitm3 --no-internal-lll --no-midtree-rr
Stage 3: Strict per-puzzle verification & monotone best across {init_138999, Stage 1, Stage 2}.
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

BASE_SEED = 202612300
STAGE1_SEC = 15
STAGE1_PURE_TOPO_FRAC = "0.62"
T2_S1_NO_SIB_SEC = 60.0
T2_S1_WITH_SIB_INIT_SEC = 45.0
T2_S1_SIB_SEC = 40.0
PASS_CONFIGS = [
    (
        "pass_sm_le45",
        230,
        ["--soft-reg-cap", "52", "--no-17d", "--no-move18"],
    ),
    (
        "pass_ge46_indmix",
        230,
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
        print("Usage: v9_tail_sweep60_worker.py <shard_spec.json>", file=sys.stderr)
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
    item_by_id = {x["id"]: x for x in shard_items}
    warmstart_csv = work_dir / "warmstart/init_138999.csv"
    warm_map = load_csv_map(warmstart_csv)
    siblings_manifest = json.loads((work_dir / "siblings/siblings_manifest.json").read_text(encoding="utf-8"))

    warm_vr = {}
    for pid in puzzle_ids:
        vr = verify_program(puzzles[pid], warm_map[pid], program_json=warm_map[pid], compute_diagnostics=True)
        if not vr.valid:
            raise RuntimeError(f"Invalid warmstart on {pid}: {vr.error}")
        warm_vr[pid] = vr

    tier1_ids = [pid for pid in puzzle_ids if not str(item_by_id[pid]["tier"]).startswith("tier2")]
    tier2_ids = [pid for pid in puzzle_ids if str(item_by_id[pid]["tier"]).startswith("tier2")]
    tier1_ids.sort(key=lambda p: (-warm_vr[p].length, item_by_id[p]["id"]))
    tier2_ids.sort(key=lambda p: (-warm_vr[p].length, item_by_id[p]["id"]))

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
    # Stage 1a: min_peak_sched on Tier-1 raw-solver tail puzzles (15s/p, 4 threads)
    # =========================================================================
    s1_best_map: dict[str, str] = {}
    s1_best_vr: dict[str, object] = {}
    s1_ops_improved = 0
    s1_peak_improved = 0
    s1_delta_ops = 0
    s1_total_pk_drop = 0
    s1_invalid_blocked = 0
    s1a_elapsed = 0.0

    if tier1_ids:
        s1a_raw_csv = work_dir / f"shard_{shard_idx:02d}_stage1a_raw.csv"
        s1a_json_path = output_dir / f"shard_{shard_idx:02d}_stage1a_mps_stats.json"
        s1a_seed = BASE_SEED + shard_idx
        s1a_cmd = [
            str(mps_bin),
            "--puzzles", str(puzzles_csv),
            "--init", str(warmstart_csv),
            "--ids", ",".join(tier1_ids),
            "--seconds-tier1", str(STAGE1_SEC),
            "--seconds-tier2", str(STAGE1_SEC),
            "--pure-topo-frac", STAGE1_PURE_TOPO_FRAC,
            "--threads", str(threads),
            "--seed", str(s1a_seed),
            "--out-csv", str(s1a_raw_csv),
            "--out-json", str(s1a_json_path),
        ]
        print(
            f"[Stage 1a s{shard_idx:02d}] min_peak_sched n={len(tier1_ids)} sec/p={STAGE1_SEC} "
            f"threads={threads} seed={s1a_seed}",
            flush=True,
        )
        exp_wall = len(tier1_ids) * STAGE1_SEC
        s1a_rc, s1a_to, s1a_dt, s1a_out, s1a_err = run_subproc(
            s1a_cmd, work_dir, env, timeout_sec=max(1800, exp_wall * 3 + 600)
        )
        s1a_elapsed = s1a_dt
        (output_dir / f"shard_{shard_idx:02d}_stage1a_mps.log").write_text(
            f"$ {' '.join(s1a_cmd)}\nrc={s1a_rc} timed_out={s1a_to} elapsed={s1a_dt}s\n\n=== STDOUT ===\n{s1a_out}\n\n=== STDERR ===\n{s1a_err}\n",
            encoding="utf-8",
        )
        if s1a_rc != 0 or s1a_to:
            print((s1a_out + "\n" + s1a_err)[-4000:], flush=True)
            raise RuntimeError(f"Stage 1a min_peak_sched failed: rc={s1a_rc} to={s1a_to}")

        s1a_raw_map = load_csv_map(s1a_raw_csv)
        for pid in tier1_ids:
            w_prog = warm_map[pid]
            w_vr = warm_vr[pid]
            c_prog = s1a_raw_map.get(pid)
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
        print(
            f"[Stage 1a s{shard_idx:02d} DONE] dt={s1a_dt}s n={len(tier1_ids)} ops_imp={s1_ops_improved}({s1_delta_ops:+d}) "
            f"peak_imp={s1_peak_improved}(drop={s1_total_pk_drop}) inv_blk={s1_invalid_blocked}",
            flush=True,
        )

    # =========================================================================
    # Stage 1b: Multi-lineage min_peak_sched on Tier-2 pk48 puzzles (T115 design)
    # =========================================================================
    s1b_records: list[dict] = []
    s1b_t0 = time.perf_counter()
    for p_idx, pid in enumerate(tier2_ids):
        sibs = siblings_manifest.get(pid, [])
        n_sibs = len(sibs)
        if n_sibs > 0:
            l0_sec = T2_S1_WITH_SIB_INIT_SEC
            sib_sec = T2_S1_SIB_SEC
        else:
            l0_sec = T2_S1_NO_SIB_SEC
            sib_sec = 0.0

        lineages = [("L0_init", "init_138999.csv", warmstart_csv, l0_sec)]
        for s_idx, s_meta in enumerate(sibs, start=1):
            sib_csv = work_dir / "siblings" / s_meta["file"]
            lineages.append((f"L{s_idx}_sib", s_meta["source"], sib_csv, sib_sec))

        best_prog = warm_map[pid]
        best_vr = warm_vr[pid]
        best_tie = (best_vr.length, best_vr.peak_live_regs, 10**9, 10**18)
        best_lineage = "L0_init_unmodified"
        best_lineage_src = "init_138999.csv"
        lineage_runs = []

        for l_idx, (l_tag, l_src, l_csv, l_sec) in enumerate(lineages):
            out_c = work_dir / f"s1b_{pid}_{l_tag}.csv"
            out_j = output_dir / f"s1b_{pid}_{l_tag}.json"
            l_seed = BASE_SEED + 1000 + shard_idx * 100 + p_idx * 7 + l_idx
            cmd = [
                str(mps_bin),
                "--puzzles", str(puzzles_csv),
                "--init", str(l_csv),
                "--ids", pid,
                "--out-csv", str(out_c),
                "--out-json", str(out_j),
                "--seconds-tier1", f"{l_sec:.1f}",
                "--seconds-tier2", f"{l_sec:.1f}",
                "--pure-topo-frac", STAGE1_PURE_TOPO_FRAC,
                "--threads", str(threads),
                "--seed", str(l_seed),
            ]
            rc, to, dt, out, err = run_subproc(cmd, work_dir, env, timeout_sec=int(l_sec * 3 + 120))
            rec = {"lineage": l_tag, "source": l_src, "budget_sec": l_sec, "rc": rc, "timed_out": to, "elapsed_sec": dt}
            if rc == 0 and out_c.is_file() and out_j.is_file():
                cm = load_csv_map(out_c)
                try:
                    jm = json.loads(out_j.read_text(encoding="utf-8"))
                except Exception:
                    jm = {}
                jrow = (jm.get("results") or [{}])[0]
                rec.update({
                    "init_ops": jrow.get("init_ops"),
                    "final_ops": jrow.get("final_ops"),
                    "init_peak": jrow.get("init_peak"),
                    "final_peak": jrow.get("final_peak"),
                    "final_steps_at_peak": jrow.get("final_steps_at_peak"),
                    "final_sum_live": jrow.get("final_sum_live"),
                    "rewire_accepts": jrow.get("rewire_accepts", 0),
                    "accepted": jrow.get("accepted", False),
                })
                cand_p = cm.get(pid)
                if cand_p:
                    cvr = verify_program(puzzles[pid], cand_p, program_json=cand_p, compute_diagnostics=True)
                    rec["verified_valid"] = cvr.valid
                    if cvr.valid:
                        st_pk = int(jrow.get("final_steps_at_peak", 10**9))
                        sm_lv = int(jrow.get("final_sum_live", 10**18))
                        cand_tie = (cvr.length, cvr.peak_live_regs, st_pk, sm_lv)
                        monotone_ok = (
                            cvr.length < warm_vr[pid].length
                            or (cvr.length == warm_vr[pid].length and cvr.peak_live_regs <= warm_vr[pid].peak_live_regs)
                        )
                        if monotone_ok and cand_tie < best_tie:
                            best_prog = cand_p
                            best_vr = cvr
                            best_tie = cand_tie
                            best_lineage = l_tag
                            best_lineage_src = l_src
            lineage_runs.append(rec)

        if best_prog != warm_map[pid]:
            if best_vr.length < warm_vr[pid].length:
                s1_ops_improved += 1
                s1_delta_ops += (best_vr.length - warm_vr[pid].length)
            if best_vr.peak_live_regs < warm_vr[pid].peak_live_regs:
                s1_total_pk_drop += (warm_vr[pid].peak_live_regs - best_vr.peak_live_regs)
        else:
            s1_peak_improved += 0

        s1_best_map[pid] = best_prog
        s1_best_vr[pid] = best_vr
        s1b_records.append({
            "id": pid,
            "n_siblings": n_sibs,
            "init_ops": warm_vr[pid].length,
            "init_peak": warm_vr[pid].peak_live_regs,
            "s1_ops": best_vr.length,
            "s1_peak": best_vr.peak_live_regs,
            "winning_lineage": best_lineage,
            "winning_source": best_lineage_src,
            "sibling_won": best_lineage.startswith("L") and not best_lineage.startswith("L0"),
            "lineages": lineage_runs,
        })
        print(
            f"[Stage 1b s{shard_idx:02d} {p_idx+1}/{len(tier2_ids)}] {pid} "
            f"ops={warm_vr[pid].length}->{best_vr.length} pk={warm_vr[pid].peak_live_regs}->{best_vr.peak_live_regs} "
            f"sibs={n_sibs} winner={best_lineage}",
            flush=True,
        )
    s1b_elapsed = round(time.perf_counter() - s1b_t0, 2)
    (output_dir / f"shard_{shard_idx:02d}_stage1b_lineages.json").write_text(
        json.dumps(s1b_records, indent=2) + "\n", encoding="utf-8",
    )
    print(f"[Stage 1b s{shard_idx:02d} DONE] n={len(tier2_ids)} dt={s1b_elapsed}s", flush=True)

    s1_rows = [(pid, s1_best_map[pid]) for pid in puzzle_ids]
    s1_best_csv = output_dir / f"shard_{shard_idx:02d}_stage1_best.csv"
    write_csv_rows(s1_best_csv, s1_rows)

    # =========================================================================
    # Stage 2: Stratum-specific Triwalk v9 passes (230s/p, --init = Stage 1 output,
    #          curated active parents from Wave 15-21 36-spec Memetic Pool)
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

    for pass_name, sec_per_p, extra_flags in PASS_CONFIGS:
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

        seed_pass = BASE_SEED + shard_idx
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
    # Stage 3: Strict verification & monotone best across {init_138999, Stage 1, Stage 2}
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
        "tier1_count": len(tier1_ids),
        "tier2_count": len(tier2_ids),
        "min_peak_sched_build_sec": mb_sec,
        "triwalk_v9_build_sec": vb_sec,
        "stage1a_elapsed_sec": s1a_elapsed,
        "stage1b_elapsed_sec": s1b_elapsed,
        "stage1_elapsed_sec": round(s1a_elapsed + s1b_elapsed, 2),
        "stage1_ops_improved": s1_ops_improved,
        "stage1_delta_ops": s1_delta_ops,
        "stage1_peak_improved": s1_peak_improved,
        "stage1_total_pk_drop": s1_total_pk_drop,
        "stage1_invalid_blocked": s1_invalid_blocked,
        "stage1b_lineage_records": s1b_records,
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


def canonical_value_set_sig(pz: Puzzle, prog_json: str) -> str:
    ops = json.loads(prog_json)
    regs: List[int | None] = [None] * pz.registers
    for idx, sv in enumerate(pz.starting_values):
        regs[idx] = sv
    vals: List[int] = []
    for op, i, j, d in ops:
        vi = regs[i]
        vj = regs[j]
        assert vi is not None and vj is not None
        if op == "+":
            v = vi + vj
        elif op == "-":
            v = vi - vj
        elif op == "*":
            v = vi * vj
        elif op == "/":
            v = vi // vj
        else:
            raise ValueError(f"Unknown op: {op}")
        regs[d] = v
        vals.append(v)
    return hashlib.sha1(json.dumps(sorted(set(vals))).encode("utf-8")).hexdigest()[:16]


def discover_equal_length_siblings(
    cohort_items: List[dict],
    puzzles: Dict[str, Puzzle],
    init_map: Dict[str, str],
    out_dir: Path,
    max_per_puzzle: int = 3,
) -> Dict[str, List[dict]]:
    """Scan the Wave 15-21 archive under runs/ for up to `max_per_puzzle` distinct
    equal-length value-set sibling DAGs per Tier-2 cohort puzzle (TASK-115 Stage-1 design)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for old_f in out_dir.glob("sib_*.csv"):
        old_f.unlink()

    cohort_ids = {x["id"] for x in cohort_items}
    init_ops = {x["id"]: int(x["init_len"]) for x in cohort_items}
    init_vsig = {pid: canonical_value_set_sig(puzzles[pid], init_map[pid]) for pid in cohort_ids}

    all_csvs = sorted(
        (WORKSPACE_ROOT / "runs").rglob("*.csv"),
        key=lambda p: (len(p.parts), -p.stat().st_mtime, str(p)),
    )

    cands: Dict[str, Dict[str, Tuple[int, str, str]]] = defaultdict(dict)

    for cf in all_csvs:
        rel = str(cf.relative_to(WORKSPACE_ROOT))
        if "dataset_snapshot" in rel or "tail_sweep60" in rel:
            continue
        try:
            m = _load_csv_filtered(cf, allowed=cohort_ids)
        except Exception:
            continue
        for pid, pstr in m.items():
            try:
                arr = json.loads(pstr)
                if not isinstance(arr, list) or len(arr) != init_ops[pid]:
                    continue
            except Exception:
                continue
            vr = verify_program(puzzles[pid], pstr, program_json=pstr, compute_diagnostics=True)
            if not vr.valid or vr.length != init_ops[pid]:
                continue
            vsig = canonical_value_set_sig(puzzles[pid], pstr)
            if vsig == init_vsig[pid]:
                continue
            prev = cands[pid].get(vsig)
            if prev is None or vr.peak_live_regs < prev[0]:
                cands[pid][vsig] = (vr.peak_live_regs, rel, pstr)

    manifest: Dict[str, List[dict]] = {}
    total_sibs = 0
    for it in cohort_items:
        pid = it["id"]
        entries = sorted(cands[pid].items(), key=lambda kv: (kv[1][0], kv[1][1]))[:max_per_puzzle]
        sib_list = []
        for idx, (vsig, (pk, rel, pstr)) in enumerate(entries, start=1):
            fname = f"sib_{pid}_L{idx}.csv"
            _write_csv_map(out_dir / fname, [(pid, pstr)])
            sib_list.append({
                "lineage": f"L{idx}_sib",
                "file": fname,
                "source": rel,
                "vset_sig": vsig,
                "init_ops": init_ops[pid],
                "init_peak": pk,
            })
            total_sibs += 1
        manifest[pid] = sib_list

    (out_dir / "siblings_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    n_puz_with_sibs = sum(1 for v in manifest.values() if v)
    print(
        f"[SIBLINGS] Curated {total_sibs} distinct equal-length value-set sibling DAGs "
        f"across {n_puz_with_sibs}/{len(cohort_items)} Tier-2 pk48 puzzles (max {max_per_puzzle}/puzzle).",
        flush=True,
    )
    return manifest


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
    pool_specs: List[Tuple[str, List[Path]]],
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
    tier: str,
    primary_origin: str,
    src_task: str,
    store_run_id: str,
    store_solver: str,
    puzzles: dict,
    meta: dict,
    init_map: Dict[str, str],
    extra_origins: List[str] | None = None,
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


def load_manifest_ids(path: Path) -> set[str]:
    ids: set[str] = set()
    if path.is_file():
        m = json.loads(path.read_text(encoding="utf-8"))
        for w in m.get("workers", []):
            ids.update(w.get("puzzle_ids", []))
    return ids


def stage_all() -> dict[str, Any]:
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    shards_dir = RUN_DIR / "shards"
    shards_dir.mkdir(parents=True, exist_ok=True)

    # 1. Freeze verified store head -> runs/kaggle_v9_tail_sweep60/init_138999.csv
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

    # 2. Load prior cohort exclusions: TASK-120 (tier-2 ops cutoff coverage) + TASK-119
    t120_ids = load_manifest_ids(TASK120_MANIFEST_PATH)
    t119_ids = load_manifest_ids(TASK119_MANIFEST_PATH)
    t121_ids = load_manifest_ids(TASK121_MANIFEST_PATH)
    assert len(t120_ids) == 120, f"Expected 120 TASK-120 cohort ids, got {len(t120_ids)}"
    assert len(t119_ids) == 60, f"Expected 60 TASK-119 cohort ids, got {len(t119_ids)}"

    # 3. Construct exact 60-puzzle cohort:
    #    - Tier 1 (48p): ALL remaining un-decompressed raw-solver >=46b heads with
    #      head ops <= 114 (below TASK-120's Tier-2 ops cutoff), NOT in TASK-120's
    #      cohort and NOT in TASK-119's active cohort. TASK-121 overlap is KEPT
    #      (raw-solver heads; TASK-121 runs no Stage-1 min_peak_sched).
    #    - Tier 2 (12p): ALL pk48 == 48 puzzles in the frozen 138,999 head.
    tier1_items: List[dict] = []
    tier2_items: List[dict] = []
    raw_candidates_total = 0

    # Tier 2 first: ALL pk48 == 48 puzzles in the frozen 138,999 head
    for pid in sorted(puzzles.keys()):
        if vrs[pid].peak_live_at_cap:
            sobj = json.loads((STORE_BEST_DIR / f"{pid}.json").read_text(encoding="utf-8"))
            tier2_items.append(
                build_item(
                    pid=pid,
                    tier="tier2_pk48_deep_12",
                    primary_origin="t2_pk48_deep_multilineage",
                    src_task=str(sobj.get("run_id") or "pk48_head"),
                    store_run_id=str(sobj.get("run_id") or ""),
                    store_solver=str(sobj.get("solver") or ""),
                    puzzles=puzzles,
                    meta=meta,
                    init_map=init_map,
                    extra_origins=["t2_pk48_all12"],
                )
            )
    assert len(tier2_items) == TIER2_EXPECTED, (
        f"Expected {TIER2_EXPECTED} Tier-2 pk48 puzzles, got {len(tier2_items)}"
    )
    t2_names = {x["id"] for x in tier2_items}
    for must in ("scored_0370", "scored_0002", "scored_0183", "scored_0258"):
        assert must in t2_names, f"Expected {must} in Tier 2!"

    # Tier 1: ALL remaining un-decompressed raw-solver >=46b heads below TASK-120's cutoff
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
        sol_low = sol.lower()
        if "min_peak" in sol_low:
            continue
        raw_candidates_total += 1
        if pid in t120_ids or pid in t119_ids or pid in t2_names:
            continue
        if vrs[pid].length <= 114:
            extra_o: List[str] = ["t1_raw_below_t120_cutoff"]
            if pid in t121_ids:
                extra_o.append("overlaps_t121_kept_raw_head")
            if "triwalk_v9" in sol_low:
                porig = "t1_raw_triwalk_v9"
            elif "triwalk_v8" in sol_low or "tw8" in sol_low:
                porig = "t1_raw_triwalk_v8"
            elif "triwalk_v6" in sol_low or "tw6" in sol_low or "triwalk_v7" in sol_low:
                porig = "t1_raw_triwalk_v6_v7"
            elif "triwalk_v5" in sol_low or "triwalk_v4" in sol_low or "triwalk_v3" in sol_low:
                porig = "t1_raw_triwalk_v3_v5"
            elif "bm" in sol_low or "bilinear" in sol_low:
                porig = "t1_raw_bmitm"
            elif "struct" in sol_low:
                porig = "t1_raw_struct"
            else:
                porig = "t1_raw_other"
            tier1_items.append(
                build_item(
                    pid=pid,
                    tier="tier1_raw_tail_48",
                    primary_origin=porig,
                    src_task=rid or sol or "raw",
                    store_run_id=rid,
                    store_solver=sol,
                    puzzles=puzzles,
                    meta=meta,
                    init_map=init_map,
                    extra_origins=extra_o,
                )
            )

    assert len(tier1_items) == TIER1_EXPECTED, (
        f"Expected {TIER1_EXPECTED} Tier-1 raw-solver tail heads, got {len(tier1_items)}"
    )
    assert max(int(x["init_len"]) for x in tier1_items) <= 114
    assert min(int(x["init_len"]) for x in tier1_items) >= 1

    items = tier1_items + tier2_items
    assert len(items) == 60, f"Expected 60 total puzzles, got {len(items)}"
    assert all(int(x["bits"]) >= 46 for x in items), "Found <46b puzzle in cohort!"
    target_set = {x["id"] for x in items}
    assert len(target_set) == 60

    t121_overlap_t1 = sorted(x["id"] for x in tier1_items if x["id"] in t121_ids)
    t121_overlap_t2 = sorted(x["id"] for x in tier2_items if x["id"] in t121_ids)
    t120_overlap_t1 = sorted(x["id"] for x in tier1_items if x["id"] in t120_ids)
    t120_overlap_t2 = sorted(x["id"] for x in tier2_items if x["id"] in t120_ids)
    t119_overlap_t1 = sorted(x["id"] for x in tier1_items if x["id"] in t119_ids)
    t119_overlap_t2 = sorted(x["id"] for x in tier2_items if x["id"] in t119_ids)
    # Tier 1 must be fully disjoint from TASK-120 / TASK-119 coverage; Tier 2 is ALL
    # pk48 puzzles by definition (scored_0002 newly reached pk48 via TASK-119 and is kept).
    assert not t120_overlap_t1, f"Tier-1 must have 0 overlap with TASK-120, got {t120_overlap_t1}"
    assert not t119_overlap_t1, f"Tier-1 must have 0 overlap with TASK-119, got {t119_overlap_t1}"

    # 4. Snake-balance 16+4 per shard: pass_sm_le45 (48p) -> [16,16,16] (4 full waves),
    #    pass_ge46_indmix (12p) -> [4,4,4] (1 full wave) => 20p/shard, exact 5 full 4-core waves.
    sm_items = [x for x in items if x["pass_key"] == "pass_sm_le45"]
    im_items = [x for x in items if x["pass_key"] == "pass_ge46_indmix"]
    assert len(sm_items) == 48 and len(im_items) == 12, (
        f"Expected 48 pass_sm_le45 + 12 pass_ge46_indmix, got {len(sm_items)} + {len(im_items)}"
    )
    assert all(x["tier"] == "tier1_raw_tail_48" for x in sm_items)
    assert all(x["tier"] == "tier2_pk48_deep_12" for x in im_items)
    sm_buckets = snake_balance_with_caps(sm_items, [16, 16, 16])
    im_buckets = snake_balance_with_caps(im_items, [4, 4, 4])
    buckets = [sm_buckets[si] + im_buckets[si] for si in range(NUM_SHARDS)]
    assert [len(b) for b in buckets] == [20, 20, 20], f"Unbalanced shards: {[len(b) for b in buckets]}"

    # 5. Curate equal-length sibling DAGs for the 12 Tier-2 pk48 puzzles (T115 Stage-1 design)
    siblings_manifest = discover_equal_length_siblings(
        tier2_items, puzzles, init_map, RUN_DIR / "siblings", max_per_puzzle=MAX_SIBLINGS_PER_PUZZLE
    )
    for it in tier2_items:
        it["n_siblings"] = len(siblings_manifest[it["id"]])
        if it["n_siblings"] > 0:
            it["est_s1_sec"] = T2_S1_WITH_SIB_INIT_SEC + it["n_siblings"] * T2_S1_SIB_SEC
        else:
            it["est_s1_sec"] = T2_S1_NO_SIB_SEC
    for it in tier1_items:
        it["n_siblings"] = 0
        it["est_s1_sec"] = STAGE1_SEC_PER_PUZZLE

    # 6. Curate & strictly verify Wave 15-21 36-spec multi-parent Memetic Pool
    pools_summary = curate_pools(POOL_SPECS_36, RUN_DIR / "pools", target_set, puzzles, init_map)

    # 7. Write shard files & cohort metadata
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
        est_s1_wall = sum(float(x["est_s1_sec"]) for x in b_items)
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
            "total_siblings": sum(x["n_siblings"] for x in b_items),
            "est_s1_wall_sec": round(est_s1_wall, 1),
            "est_s2_wall_sec": est_s2_wall,
            "est_total_wall_min": round((est_s1_wall + est_s2_wall + 110) / 60.0, 1),
            "puzzle_ids": pids,
        })

    (RUN_DIR / "cohort60_meta.json").write_text(json.dumps(items, indent=2) + "\n", encoding="utf-8")

    # 8. Build clean-room dataset snapshot (NO competition data/puzzles.csv — mounted via competition_sources)
    if SNAP_DIR.exists():
        shutil.rmtree(SNAP_DIR)
    for sub in ("cpp/include", "cpp/scheduler", "cpp/min_peak_sched", "cpp/triwalk_v9", "src", "warmstart", "pools", "shards", "siblings"):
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

    _write_csv_map(SNAP_DIR / "warmstart/init_138999.csv", [(pid, init_map[pid]) for pid in sorted(target_set)])
    for pf in sorted((RUN_DIR / "pools").glob("pool_*.csv")):
        shutil.copy2(pf, SNAP_DIR / "pools" / pf.name)
    for sf in sorted(shards_dir.glob("shard_*")):
        shutil.copy2(sf, SNAP_DIR / "shards" / sf.name)
    for sf in sorted((RUN_DIR / "siblings").iterdir()):
        if sf.is_file():
            shutil.copy2(sf, SNAP_DIR / "siblings" / sf.name)

    runner_path = SNAP_DIR / "v9_tail_sweep60_worker.py"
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
        "raw_candidates_total": raw_candidates_total,
        "t121_overlap_tier1": t121_overlap_t1,
        "t121_overlap_tier2": t121_overlap_t2,
        "t120_overlap_tier1": t120_overlap_t1,
        "t120_overlap_tier2": t120_overlap_t2,
        "t119_overlap_tier1": t119_overlap_t1,
        "t119_overlap_tier2": t119_overlap_t2,
        "total_siblings": sum(x["n_siblings"] for x in items),
        "puzzles_with_siblings": sum(1 for x in items if x["n_siblings"] > 0),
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
        f"  raw_candidates_total={info['raw_candidates_total']} "
        f"t121_overlap_t1={info['t121_overlap_tier1']} t121_overlap_t2={info['t121_overlap_tier2']}\n"
        f"  t120_overlap_t1={info['t120_overlap_tier1']} t119_overlap_t1={info['t119_overlap_tier1']}\n"
        f"  passes={info['passes']}\n"
        f"  tiers={info['tiers']}\n"
        f"  primary_origins={info['primary_origins']}\n"
        f"  families={info['families']}\n"
        f"  bit_bands={info['bit_bands']}\n"
        f"  siblings={info['total_siblings']} across {info['puzzles_with_siblings']}/12 Tier-2 pk48 puzzles",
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
            f"passes={ss['passes']} sibs={ss['total_siblings']} bit_bands={ss['bit_bands']} "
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
    assert len(info["shards"]) == 3, "CONCURRENCY GUARDRAIL: TASK-122 must launch EXACTLY 3 CPU shards!"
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
                "siblings",
                "v9_tail_sweep60_worker.py",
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
                "TASK-122: Wave 21 3xCPU 2-stage tail sweep (min_peak_sched 15s/p Tier-1 / 60s/p "
                "multi-lineage Tier-2 -> Triwalk v9 230s/p, Wave 15-21 36-spec pool) on 48 remaining "
                "un-decompressed raw-solver >=46b heads (ops<=114) + all 12 pk48 puzzles vs 138,999 head"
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
            "run_cmd": "python3 /tmp/santa_work/v9_tail_sweep60_worker.py {shard_spec}",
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
        "raw_candidates_total": info["raw_candidates_total"],
        "t121_overlap_tier1": info["t121_overlap_tier1"],
        "t121_overlap_tier2": info["t121_overlap_tier2"],
        "t120_overlap_tier1": info["t120_overlap_tier1"],
        "t120_overlap_tier2": info["t120_overlap_tier2"],
        "t119_overlap_tier1": info["t119_overlap_tier1"],
        "t119_overlap_tier2": info["t119_overlap_tier2"],
        "total_siblings": info["total_siblings"],
        "puzzles_with_siblings": info["puzzles_with_siblings"],
        "passes": info["passes"],
        "strata": info["strata"],
        "tiers": info["tiers"],
        "primary_origins": info["primary_origins"],
        "origin_membership_all": info["origin_membership_all"],
        "families": info["families"],
        "bit_bands": info["bit_bands"],
        "stage1_sec_per_puzzle": STAGE1_SEC_PER_PUZZLE,
        "stage1_pure_topo_frac": STAGE1_PURE_TOPO_FRAC,
        "stage1_tier2_budgets": {
            "no_sib_sec": T2_S1_NO_SIB_SEC,
            "with_sib_init_sec": T2_S1_WITH_SIB_INIT_SEC,
            "sib_sec": T2_S1_SIB_SEC,
            "max_siblings": MAX_SIBLINGS_PER_PUZZLE,
        },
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
