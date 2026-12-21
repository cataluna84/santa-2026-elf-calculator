#!/usr/bin/env python3
"""TASK-119: Wave 21 2xCPU Deep Triwalk v9 Harvest (320s/p) on ALL 36 Brand-New
Lower-Peak Novel Sibling Basins from TASK-117 + Top 24 High-Ops >=46b Multi-Sibling
Puzzles (60 Puzzles Total, 30p/shard).

Runs strictly remotely on EXACTLY 2 existing idle private Kaggle 4-core CPU shards:
  - cataluna84/santa-2026-cpu-worker-01 (shard 0, seed 202611900)
  - cataluna84/santa-2026-cpu-worker-02 (shard 1, seed 202611901)
0.000h GPU quota, ZERO local compute.
(Concurrency guardrail: TASK-118 uses cpsat-w20-360-s00, worker-03, worker-04 -> 3 + 2 = 5 exact cap.)

Cohort (60 unique >=46b puzzles, 30p/shard = 4 pass_sm_le45 + 26 pass_ge46_indmix -> exact 8 waves):
  - Tier 1 (36p — ALL 36 brand-new strictly lower-peak novel sibling basins from TASK-117):
      Every puzzle in runs/kaggle_min_peak_siblings200/finalize_summary.json ->
      peak_only_switched_puzzles (19 mixed, 9 independent, 5 shared, 3 multiplicative;
      -47 peak-live regs total, 12/36 from CP-SAT crossed pools, 100% >=46b;
      ALL 36 kept even if overlapping TASK-118 since TASK-118 froze pre-TASK-117 ingest).
  - Tier 2 (24p — Top high-ops >=46b multi-sibling puzzles):
      Highest-ops >=46b puzzles NOT in Tier 1, NOT in TASK-118's active cohort, and
      NOT among the 10 pinned pk48 puzzles from TASK-115 / current head, prioritized by
      having >=2 distinct equal-length siblings in runs/kaggle_min_peak_siblings200/,
      then ops descending.

Solver Config (~44.5 min wall-clock per shard):
  - Stage 0: Compile cpp/triwalk_v9/ remotely with:
      g++ -O3 -std=c++20 -march=native -fopenmp -pthread -Wall -Wextra -Wpedantic -Werror
  - Stage 1: cpp/triwalk_v9/ (--seconds-per-puzzle 320, --threads 4, exact TASK-114/116/118
      17F + Move 19 cap 52 flags, FULL updated Wave 15-21 32-spec multi-parent Memetic Pool
      including TASK-117 pre-switch init + L1/L2/L3 sibling DAGs + TASK-95/99/103 crossed pools):
      - pass_sm_le45 (4p/shard, 1 wave):       --soft-reg-cap 52 --no-17d --no-move18
      - pass_ge46_indmix (26p/shard, 7 waves): --soft-reg-cap 52 --no-17d --no-17e --no-move18
                                               --no-hub-insert --no-mitm3 --no-internal-lll --no-midtree-rr
  - Stage 2: Strict per-puzzle verification & monotone best (min ops, then min peak_live)
      vs frozen post-TASK-117 init (139,026 ops, pk48 = 10).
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
from src.verifier import load_puzzles, verify_program

csv.field_size_limit(16 * 1024 * 1024)

DATASET_SLUG = "santa-2026-v9-sibling-harvest60"
DATASET_TITLE = "Santa 2026 V9 Sibling Harvest60"
WORKER_SLUGS = (
    "santa-2026-cpu-worker-01",
    "santa-2026-cpu-worker-02",
)
BATCH_ID = "v9_sibling_harvest60"
NUM_SHARDS = 2
BASE_SEED = 202611900
SEC_PER_PUZZLE = 320

PASS_ORDER = ("pass_sm_le45", "pass_ge46_indmix")
PASS_SEC = {
    "pass_sm_le45": SEC_PER_PUZZLE,
    "pass_ge46_indmix": SEC_PER_PUZZLE,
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

RUN_DIR = WORKSPACE_ROOT / "runs/kaggle_v9_sibling_harvest60"
SNAP_DIR = WORKSPACE_ROOT / "kaggle_ops/staging/v9_sibling_harvest60_snapshot"
GEN_DIR = DEFAULT_GENERATED_DIR / BATCH_ID
INIT_SRC = WORKSPACE_ROOT / "submissions/cleanroom_wave8_current.csv"
INIT_DST = RUN_DIR / "init_139026_post_t117.csv"
META_PATH = WORKSPACE_ROOT / "benchmarks/scored_metadata.json"

EXPECTED_HEAD_OPS = 139026
EXPECTED_HEAD_PK48 = 10

# Upstream cohort references
TASK117_SUMMARY_JSON = WORKSPACE_ROOT / "runs/kaggle_min_peak_siblings200/finalize_summary.json"
TASK117_COHORT_JSON = WORKSPACE_ROOT / "runs/kaggle_min_peak_siblings200/cohort_siblings200.json"
TASK117_BEST_CSV = WORKSPACE_ROOT / "runs/kaggle_min_peak_siblings200/min_peak_siblings200_best.csv"
TASK117_INIT_CSV = WORKSPACE_ROOT / "runs/kaggle_min_peak_siblings200/init_cohort200.csv"
TASK118_COHORT_JSON = WORKSPACE_ROOT / "runs/kaggle_v9_microflywheel_ge46_tail120/cohort120_meta.json"
TASK115_COHORT_JSON = WORKSPACE_ROOT / "runs/kaggle_ultra_deep_pk48_30/cohort30_meta.json"

# Full updated Wave 15-21 Multi-Parent Memetic Pool (32 specs: post-T117 init + T117 pre-init
# + T117 L1/L2/L3 sibling basins + all TASK-92..116 & Wave 15-19 best/raw/crossed pools)
POOL_SPECS_32: List[tuple[str, List[Path]]] = [
    ("pool_01_init_139026_post_t117.csv", [INIT_DST]),
    ("pool_02_task117_pre_t117_init.csv", [TASK117_INIT_CSV]),
    (
        "pool_03_task117_siblings_L1.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_min_peak_siblings200/siblings/shard_00_L1.csv",
            WORKSPACE_ROOT / "runs/kaggle_min_peak_siblings200/siblings/shard_01_L1.csv",
        ],
    ),
    (
        "pool_04_task117_siblings_L2.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_min_peak_siblings200/siblings/shard_00_L2.csv",
            WORKSPACE_ROOT / "runs/kaggle_min_peak_siblings200/siblings/shard_01_L2.csv",
        ],
    ),
    (
        "pool_05_task117_siblings_L3.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_min_peak_siblings200/siblings/shard_00_L3.csv",
            WORKSPACE_ROOT / "runs/kaggle_min_peak_siblings200/siblings/shard_01_L3.csv",
        ],
    ),
    (
        "pool_06_task116_v9_microflywheel_sm120.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_v9_microflywheel_sm120/v9_microflywheel_sm120_raw.csv",
            WORKSPACE_ROOT / "runs/kaggle_v9_microflywheel_sm120/v9_microflywheel_sm120_best.csv",
            WORKSPACE_ROOT / "runs/kaggle_v9_microflywheel_sm120/v9_microflywheel_sm120_stage1.csv",
        ],
    ),
    (
        "pool_07_task115_ultra_deep_pk48_30.csv",
        [WORKSPACE_ROOT / "runs/kaggle_ultra_deep_pk48_30/ultra_deep_pk48_30_best.csv"],
    ),
    (
        "pool_08_task114_v9_stagec_sm_harvest150.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_v9_stagec_sm_harvest150/v9_stagec_sm_harvest150_raw.csv",
            WORKSPACE_ROOT / "runs/kaggle_v9_stagec_sm_harvest150/v9_stagec_sm_harvest150_best.csv",
        ],
    ),
    (
        "pool_09_task113_d3_warm_decomp40.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_d3_warm_decomp40/d3_warm_decomp40_best.csv",
            WORKSPACE_ROOT / "runs/kaggle_d3_warm_decomp40/init_frozen_40.csv",
        ],
    ),
    (
        "pool_10_task112_min_peak_sched_sm_tail.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_min_peak_sched_sm_tail/min_peak_sched_sm_tail_best.csv",
            WORKSPACE_ROOT / "runs/kaggle_min_peak_sched_sm_tail/init_frozen_tail.csv",
        ],
    ),
    (
        "pool_11_task111_min_peak_sched_sm300.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_min_peak_sched_sm300/min_peak_sched_sm300_best.csv",
            WORKSPACE_ROOT / "runs/kaggle_min_peak_sched_sm300/init_frozen_300.csv",
        ],
    ),
    (
        "pool_12_task110_v9_t108_decomp113.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_v9_t108_decomp113/v9_t108_decomp113_raw.csv",
            WORKSPACE_ROOT / "runs/kaggle_v9_t108_decomp113/v9_t108_decomp113_best.csv",
        ],
    ),
    (
        "pool_13_task109_v9_t106_decomp150.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_v9_t106_decomp150/v9_t106_decomp150_raw.csv",
            WORKSPACE_ROOT / "runs/kaggle_v9_t106_decomp150/v9_t106_decomp150_best.csv",
        ],
    ),
    (
        "pool_14_task108_min_peak_sched_rest200.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_min_peak_sched_rest200/min_peak_sched_rest200_best.csv",
            WORKSPACE_ROOT / "runs/kaggle_min_peak_sched_rest200/init_frozen_200.csv",
        ],
    ),
    (
        "pool_15_task106_min_peak_sched240.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_min_peak_sched240/min_peak_sched240_best.csv",
            WORKSPACE_ROOT / "runs/kaggle_min_peak_sched240/init_frozen_240.csv",
        ],
    ),
    (
        "pool_16_task105_v9_t102_decomp84.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_v9_t102_decomp84/v9_t102_decomp84_raw.csv",
            WORKSPACE_ROOT / "runs/kaggle_v9_t102_decomp84/v9_t102_decomp84_best.csv",
        ],
    ),
    (
        "pool_17_task104_v9_t103_cascade.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_v9_t103_cascade/v9_t103_cascade_raw.csv",
            WORKSPACE_ROOT / "runs/kaggle_v9_t103_cascade/v9_t103_cascade_best.csv",
        ],
    ),
    (
        "pool_18_task103_crossed_pool.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_cpsat_w20_final360/cpsat_w20_final360_crossed_pool.csv",
            WORKSPACE_ROOT / "runs/kaggle_cpsat_w20_final360/cpsat_w20_final360_best.csv",
        ],
    ),
    (
        "pool_19_task102_min_peak_sched90.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_min_peak_sched90/min_peak_sched90_best.csv",
            WORKSPACE_ROOT / "runs/kaggle_min_peak_sched90/init_frozen_90.csv",
        ],
    ),
    (
        "pool_20_task101_v9_t99_t98.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_v9_t99_t98_cascade/v9_t99_t98_cascade_raw.csv",
            WORKSPACE_ROOT / "runs/kaggle_v9_t99_t98_cascade/v9_t99_t98_cascade_best.csv",
        ],
    ),
    (
        "pool_21_task100_d3_warm_collapse40.csv",
        [WORKSPACE_ROOT / "runs/kaggle_d3_warm_collapse40/d3_warm_collapse40_best.csv"],
    ),
    (
        "pool_22_task99_crossed_pool.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_cpsat_w20_unseen360/cpsat_w20_unseen360_crossed_pool.csv",
            WORKSPACE_ROOT / "runs/kaggle_cpsat_w20_unseen360/cpsat_w20_unseen360_best.csv",
        ],
    ),
    (
        "pool_23_task98_v9_cpsat_t96.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_v9_cpsat_t96_cascade/v9_cpsat_t96_cascade_raw.csv",
            WORKSPACE_ROOT / "runs/kaggle_v9_cpsat_t96_cascade/v9_cpsat_t96_cascade_best.csv",
        ],
    ),
    (
        "pool_24_task96_v9_bm5_decoupled96.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_v9_bm5_decoupled96/v9_bm5_decoupled96_raw.csv",
            WORKSPACE_ROOT / "runs/kaggle_v9_bm5_decoupled96/v9_bm5_decoupled96_best.csv",
        ],
    ),
    (
        "pool_25_task95_crossed_pool.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_cpsat_w20_360/cpsat_w20_360_crossed_pool.csv",
            WORKSPACE_ROOT / "runs/kaggle_cpsat_w20_360/cpsat_w20_360_best.csv",
        ],
    ),
    (
        "pool_26_task94_bm5_evo52.csv",
        [WORKSPACE_ROOT / "runs/kaggle_bm5_lean_t92_evo52/bm5_lean_t92_evo52_best.csv"],
    ),
    (
        "pool_27_task92_v9_decoupled230.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_v9_decoupled230/v9_decoupled230_raw.csv",
            WORKSPACE_ROOT / "runs/kaggle_v9_decoupled230/v9_decoupled230_best.csv",
        ],
    ),
    (
        "pool_28_w19_bm5_lean.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_bm5_lean_p2_140/bm5_lean_p2_140_best.csv",
            WORKSPACE_ROOT / "runs/kaggle_bm5_lean_56_60b/bm5_lean_56_60b_best.csv",
            WORKSPACE_ROOT / "runs/kaggle_bm5_lean_46_55b/bm5_lean_46_55b_best.csv",
        ],
    ),
    (
        "pool_29_w18_v9_cascade_sm.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_v9_cascade240/v9_cascade240_raw.csv",
            WORKSPACE_ROOT / "runs/kaggle_v9_mix56_sm227/v9_mix56_sm227_raw.csv",
            WORKSPACE_ROOT / "runs/kaggle_v9_sm_rem300/v9_sm_rem300_raw.csv",
        ],
    ),
    (
        "pool_30_w17_v9_indmix474_sm510.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_v9_indmix474/v9_indmix474_raw.csv",
            WORKSPACE_ROOT / "runs/kaggle_v9_sm510/v9_sm510_raw.csv",
        ],
    ),
    (
        "pool_31_w16_tw8_indmix_sm.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_tw8_indmix428/tw8_indmix428_best.csv",
            WORKSPACE_ROOT / "runs/kaggle_tw8_sm510/tw8_sm510_raw.csv",
        ],
    ),
    (
        "pool_32_bm_v4_lean.csv",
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
"""Remote Kaggle 4-core CPU worker for TASK-119: Wave 21 2xCPU Deep Triwalk v9 Harvest
(320s/p) on 36 TASK-117 novel lower-peak sibling basins + 24 high-ops multi-sibling
>=46b puzzles (30p/shard, 8 exact waves = ~42.7 min compute + ~1.5 min overhead).

Stage 0: Compile cpp/triwalk_v9 remotely with strict flags:
  g++ -O3 -std=c++20 -march=native -fopenmp -pthread -Wall -Wextra -Wpedantic -Werror
Stage 1: Stratum-specific Triwalk v9 passes (320s/p, 4 threads, seed=202611900+shard,
  curated active Wave 15-21 multi-parent Memetic Pool, exact 17F + Move 19 cap 52 flags):
  - pass_sm_le45 (4p/shard, 1 wave):       --soft-reg-cap 52 --no-17d --no-move18
  - pass_ge46_indmix (26p/shard, 7 waves): --soft-reg-cap 52 --no-17d --no-17e --no-move18
                                           --no-hub-insert --no-mitm3 --no-internal-lll --no-midtree-rr
Stage 2: Strict per-puzzle verification & monotone best (min ops, then min peak_live)
  vs init_139026_post_t117.csv.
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

BASE_SEED = 202611900
PASS_CONFIGS = [
    (
        "pass_sm_le45",
        320,
        BASE_SEED,
        ["--soft-reg-cap", "52", "--no-17d", "--no-move18"],
    ),
    (
        "pass_ge46_indmix",
        320,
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
        print("Usage: v9_sibling_harvest60_worker.py <shard_spec.json>", file=sys.stderr)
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
    warmstart_csv = work_dir / "warmstart/init_139026_post_t117.csv"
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
    print(f"[Stage 0 s{shard_idx:02d}] triwalk_v9 build rc={b_rc} ({b_sec}s)", flush=True)
    if b_rc != 0 or b_to:
        print((b_out + "\n" + b_err)[-4000:], flush=True)
        raise RuntimeError(f"triwalk_v9 compilation failed: rc={b_rc} to={b_to}")

    # =========================================================================
    # Stage 1: Stratum-specific Triwalk v9 passes (320s/p, updated Wave 15-21 pool)
    # =========================================================================
    pool_files = sorted((work_dir / "pools").glob("pool_*.csv"))
    if not pool_files:
        raise RuntimeError(f"Expected pool_*.csv under {work_dir / 'pools'}, found 0")
    pool_csvs_arg = ",".join(str(p) for p in pool_files)
    pools_used = [p.name for p in pool_files]

    s1_cand: dict[str, str] = {}
    s1_pass_summaries: dict[str, dict] = {}
    s1_pass_timing: dict[str, dict] = {}
    s1_rc_all = 0

    for pass_name, sec_per_p, base_seed, extra_flags in PASS_CONFIGS:
        pass_items = [x for x in shard_items if x["pass_key"] == pass_name]
        if not pass_items:
            continue
        pass_items.sort(key=lambda x: (-int(x["init_len"]), -int(x["bits"]), x["id"]))
        pass_ids = [x["id"] for x in pass_items]
        pass_json = work_dir / f"s1_{shard_idx:02d}_{pass_name}_ids.json"
        pass_json.write_text(
            json.dumps([{"id": x["id"], "family": x["family"]} for x in pass_items], indent=2) + "\n",
            encoding="utf-8",
        )

        p_dir = work_dir / f"s1_{shard_idx:02d}_{pass_name}_dir"
        p_dir.mkdir(parents=True, exist_ok=True)
        p_raw = work_dir / f"s1_{shard_idx:02d}_{pass_name}_raw.csv"

        seed_pass = base_seed + shard_idx
        expected_wall = int(((len(pass_ids) + threads - 1) // threads) * sec_per_p)
        pass_timeout = max(3600, expected_wall * 2 + 1200)

        cmd = [
            str(v9_bin),
            "--puzzles", str(puzzles_csv),
            "--init", str(warmstart_csv),
            "--ids", str(pass_json),
            "--seconds-per-puzzle", str(sec_per_p),
            "--threads", str(threads),
            "--seed", str(seed_pass),
            "--pool-csvs", pool_csvs_arg,
            "--out-dir", str(p_dir),
            "--out-csv", str(p_raw),
        ] + list(extra_flags)

        print(
            f"[Stage 1 s{shard_idx:02d} {pass_name}] n={len(pass_ids)} sec/p={sec_per_p} "
            f"seed={seed_pass} pools={len(pool_files)} flags={' '.join(extra_flags)}",
            flush=True,
        )
        rc, to, dt, out, err = run_subproc(cmd, work_dir, env, timeout_sec=pass_timeout)
        (output_dir / f"shard_{shard_idx:02d}_s1_{pass_name}.log").write_text(
            f"$ {' '.join(cmd)}\nrc={rc} timed_out={to} elapsed={dt}s\n\n=== STDOUT ===\n{out}\n\n=== STDERR ===\n{err}\n",
            encoding="utf-8",
        )
        if rc != 0 or to:
            s1_rc_all = rc if rc != 0 else 124
        p_cand, p_sum = harvest_triwalk_dir(p_raw, p_dir, pass_ids)
        s1_cand.update(p_cand)
        if p_sum is not None:
            s1_pass_summaries[pass_name] = p_sum
        s1_pass_timing[pass_name] = {
            "count": len(pass_ids),
            "sec_per_puzzle": sec_per_p,
            "seed": seed_pass,
            "rc": rc,
            "timed_out": to,
            "elapsed_sec": dt,
            "harvested": len(p_cand),
        }
        print(
            f"[Stage 1 s{shard_idx:02d} {pass_name} DONE] rc={rc} to={to} dt={dt}s harvested={len(p_cand)}/{len(pass_ids)}",
            flush=True,
        )

    # =========================================================================
    # Stage 2: Strict per-puzzle verification & monotone best vs init
    # =========================================================================
    init_total = 0
    best_total = 0
    init_pk48 = 0
    best_pk48 = 0
    improved_cnt = 0
    lower_peak_cnt = 0
    fallback_cnt = 0
    regressed_blocked = 0
    invalid_blocked = 0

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
            elif c_vr.length == w_vr.length and c_vr.peak_live_regs < w_vr.peak_live_regs:
                chosen = c_prog
                chosen_vr = c_vr
                lower_peak_cnt += 1
            elif c_vr.length > w_vr.length:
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
        "puzzle_count": len(puzzle_ids),
        "triwalk_v9_build_sec": b_sec,
        "init_total_ops": init_total,
        "best_total_ops": best_total,
        "delta_ops": best_total - init_total,
        "improved_puzzles": improved_cnt,
        "lower_peak_ties": lower_peak_cnt,
        "fallback_puzzles": fallback_cnt,
        "regressed_blocked": regressed_blocked,
        "invalid_blocked": invalid_blocked,
        "init_pk48": init_pk48,
        "best_pk48": best_pk48,
        "rc_all": s1_rc_all,
        "pools_used": pools_used,
        "pass_timing": s1_pass_timing,
        "pass_summaries": s1_pass_summaries,
        "total_elapsed_sec": round(time.perf_counter() - t_total, 2),
    }
    (output_dir / f"shard_{shard_idx:02d}_stats.json").write_text(
        json.dumps(stats, indent=2) + "\n", encoding="utf-8",
    )
    print(
        f"[DONE s{shard_idx:02d}] init={init_total} best={best_total} "
        f"delta={best_total - init_total:+d} imp={improved_cnt} lower_pk={lower_peak_cnt} "
        f"pk48={init_pk48}->{best_pk48} reg_blk={regressed_blocked} inv_blk={invalid_blocked} "
        f"elapsed={stats['total_elapsed_sec']}s",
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
    tier: str,
    primary_origin: str,
    puzzles: dict,
    meta: dict,
    init_map: Dict[str, str],
    t117_info: dict,
    in_t118: bool,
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

    return {
        "id": pid,
        "tier": tier,
        "primary_origin": primary_origin,
        "in_t118_pre_t117_freeze": in_t118,
        "t117_info": t117_info,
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

    # 1. Freeze verified post-TASK-117 store head -> init_139026_post_t117.csv
    if not INIT_SRC.is_file():
        raise FileNotFoundError(f"Missing store head CSV: {INIT_SRC}")
    shutil.copy2(INIT_SRC, INIT_DST)
    init_map = _load_csv_filtered(INIT_DST)
    assert len(init_map) == 1000, f"Expected 1000 scored rows, got {len(init_map)}"

    puzzles = load_puzzles(WORKSPACE_ROOT / "data/puzzles.csv")
    meta = json.loads(META_PATH.read_text(encoding="utf-8"))["puzzles"]

    total_1000 = 0
    head_pk48_ids: set[str] = set()
    vrs = {}
    for pid, prog in init_map.items():
        vr = verify_program(puzzles[pid], prog, program_json=prog, compute_diagnostics=True)
        assert vr.valid, f"Invalid store head on {pid}: {vr.error}"
        vrs[pid] = vr
        total_1000 += vr.length
        if vr.peak_live_at_cap:
            head_pk48_ids.add(pid)
    assert total_1000 == EXPECTED_HEAD_OPS, f"Expected {EXPECTED_HEAD_OPS} store head ops, got {total_1000}"
    assert len(head_pk48_ids) == EXPECTED_HEAD_PK48, f"Expected {EXPECTED_HEAD_PK48} head pk48, got {len(head_pk48_ids)}"

    # 2. Load TASK-117 switched basins, TASK-118 active cohort, and TASK-115 pinned pk48 set
    t117_sum = json.loads(TASK117_SUMMARY_JSON.read_text(encoding="utf-8"))
    t117_coh = json.loads(TASK117_COHORT_JSON.read_text(encoding="utf-8"))
    t117_best_map = _load_csv_filtered(TASK117_BEST_CSV)

    t118_ids: set[str] = set()
    if TASK118_COHORT_JSON.is_file():
        t118_ids = {x["id"] for x in json.loads(TASK118_COHORT_JSON.read_text(encoding="utf-8"))}

    t115_pk48_ids: set[str] = set()
    if TASK115_COHORT_JSON.is_file():
        t115_pk48_ids = {
            x["id"]
            for x in json.loads(TASK115_COHORT_JSON.read_text(encoding="utf-8"))
            if x.get("tier") == "tier1_pk48" or x.get("pk48")
        }
    excluded_pk48 = head_pk48_ids | t115_pk48_ids

    switched_36 = list(t117_sum["peak_only_switched_puzzles"])
    assert len(switched_36) == 36, f"Expected 36 TASK-117 switched puzzles, got {len(switched_36)}"

    # Verify all 36 TASK-117 novel lower-peak sibling basins are live in init_map
    for x in switched_36:
        pid = x["id"]
        assert init_map[pid] == t117_best_map[pid], (
            f"TASK-117 switched basin for {pid} is NOT live in {INIT_SRC}!"
        )
        assert vrs[pid].peak_live_regs == int(x["final_peak"]), (
            f"Peak mismatch on {pid}: head={vrs[pid].peak_live_regs} vs T117={x['final_peak']}"
        )

    items: List[dict] = []
    seen_ids: set[str] = set()

    # Tier 1 (36p): ALL 36 brand-new strictly lower-peak novel sibling basins from TASK-117
    for x in sorted(switched_36, key=lambda r: (-int(r["init_ops"]), -int(r["peak_drop"]), r["id"])):
        pid = x["id"]
        assert pid not in seen_ids
        seen_ids.add(pid)
        wsrc = str(x.get("winning_source", ""))
        is_cpsat_src = ("cpsat" in wsrc.lower()) or ("crossed_pool" in wsrc.lower())
        porig = "t1_t117_cpsat_sibling" if is_cpsat_src else "t1_t117_archive_sibling"
        items.append(
            build_item(
                pid=pid,
                tier="tier1_t117_novel_siblings36",
                primary_origin=porig,
                puzzles=puzzles,
                meta=meta,
                init_map=init_map,
                t117_info={
                    "pre_t117_peak": int(x["init_peak"]),
                    "post_t117_peak": int(x["final_peak"]),
                    "t117_peak_drop": int(x["peak_drop"]),
                    "winning_lineage": x.get("winning_lineage"),
                    "winning_source": wsrc,
                    "is_cpsat_source": is_cpsat_src,
                    "total_archive_siblings": int(x.get("total_archive_siblings", 0)),
                },
                in_t118=(pid in t118_ids),
            )
        )
    assert len(items) == 36

    # Tier 2 (24p): Highest-ops >=46b puzzles (NOT in Tier 1, NOT in TASK-118, NOT in pinned pk48)
    # prioritized by having >=2 distinct equal-length siblings in TASK-117 archive, then ops desc
    tier2_cands = []
    for x in t117_coh["puzzles"]:
        pid = x["id"]
        if pid in seen_ids or pid in t118_ids or pid in excluded_pk48:
            continue
        bits = max(puzzles[pid].targets).bit_length()
        if bits < 46:
            continue
        n_sib = int(x["total_archive_siblings"])
        if n_sib >= 2:
            tier2_cands.append((vrs[pid].length, n_sib, bits, pid, x))

    tier2_cands.sort(key=lambda t: (-t[0], -t[1], -t[2], t[3]))
    assert len(tier2_cands) >= 24, f"Expected >=24 Tier 2 multi-sibling candidates, got {len(tier2_cands)}"

    for _, n_sib, _, pid, x in tier2_cands[:24]:
        assert pid not in seen_ids
        seen_ids.add(pid)
        items.append(
            build_item(
                pid=pid,
                tier="tier2_high_ops_multisib24",
                primary_origin="t2_ge46_multisib_high_ops",
                puzzles=puzzles,
                meta=meta,
                init_map=init_map,
                t117_info={
                    "pre_t117_peak": int(x["init_peak"]),
                    "post_t117_peak": vrs[pid].peak_live_regs,
                    "t117_peak_drop": 0,
                    "winning_lineage": "init_frozen",
                    "winning_source": "init_frozen.csv",
                    "is_cpsat_source": False,
                    "total_archive_siblings": n_sib,
                },
                in_t118=False,
            )
        )

    assert len(items) == 60, f"Expected 60 total puzzles, got {len(items)}"
    assert all(int(x["bits"]) >= 46 for x in items), "Found <46b puzzle in cohort!"
    target_set = {x["id"] for x in items}
    assert len(target_set) == 60
    assert not any(x["id"] in t118_ids for x in items if x["tier"] == "tier2_high_ops_multisib24")
    assert not any(x["id"] in excluded_pk48 for x in items if x["tier"] == "tier2_high_ops_multisib24")

    # 3. Snake-balance 30/30 puzzles across worker-01 and worker-02 sorted by (ops desc, max_bits desc, id)
    #    within each pass so both shards get exact 4 pass_sm_le45 + 26 pass_ge46_indmix (8 exact waves!)
    buckets: List[List[dict]] = [[] for _ in range(NUM_SHARDS)]
    for pk in PASS_ORDER:
        sub_pk = [x for x in items if x["pass_key"] == pk]
        sub_pk.sort(key=lambda x: (-int(x["init_len"]), -int(x["bits"]), x["id"]))
        for idx, it in enumerate(sub_pk):
            cycle = idx // NUM_SHARDS
            pos = idx % NUM_SHARDS
            si = pos if (cycle % 2 == 0) else (NUM_SHARDS - 1 - pos)
            buckets[si].append(it)

    assert [len(b) for b in buckets] == [30, 30], f"Unbalanced shards: {[len(b) for b in buckets]}"

    # 4. Curate & strictly verify FULL updated Wave 15-21 Multi-Parent Memetic Pool
    pools_summary = curate_pools(POOL_SPECS_32, RUN_DIR / "pools", target_set, puzzles, init_map)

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
        bc = Counter(x["bit_band"] for x in b_items)
        waves = sum((pc[pk] + 3) // 4 for pk in PASS_ORDER if pc[pk] > 0)
        est_search_wall = sum(((pc[pk] + 3) // 4) * PASS_SEC[pk] for pk in PASS_ORDER if pc[pk] > 0)
        shard_summaries.append({
            "shard_index": si,
            "worker_slug": WORKER_SLUGS[si],
            "seed": BASE_SEED + si,
            "count": len(b_items),
            "passes": {pk: pc[pk] for pk in PASS_ORDER},
            "families": dict(sorted(fc.items())),
            "tiers": dict(sorted(tc.items())),
            "bit_bands": dict(sorted(bc.items())),
            "waves": waves,
            "init_ops": sum(x["init_len"] for x in b_items),
            "init_pk48": sum(1 for x in b_items if x["pk48"]),
            "est_search_wall_sec": est_search_wall,
            "est_total_wall_min": round((est_search_wall + 95) / 60.0, 1),
            "puzzle_ids": pids,
        })

    (RUN_DIR / "cohort60_meta.json").write_text(json.dumps(items, indent=2) + "\n", encoding="utf-8")

    # 6. Build clean-room dataset snapshot (NO competition data/puzzles.csv — mounted via competition_sources)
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

    _write_csv_map(SNAP_DIR / "warmstart/init_139026_post_t117.csv", [(pid, init_map[pid]) for pid in sorted(target_set)])
    for pf in sorted((RUN_DIR / "pools").glob("pool_*.csv")):
        shutil.copy2(pf, SNAP_DIR / "pools" / pf.name)
    for sf in sorted(shards_dir.glob("shard_*")):
        shutil.copy2(sf, SNAP_DIR / "shards" / sf.name)

    runner_path = SNAP_DIR / "v9_sibling_harvest60_worker.py"
    runner_path.write_text(WORKER_RUNNER_SRC, encoding="utf-8")
    runner_path.chmod(0o755)

    return {
        "cohort_size": len(items),
        "init_1000_ops": total_1000,
        "init_1000_pk48": len(head_pk48_ids),
        "cohort_ops": sum(x["init_len"] for x in items),
        "cohort_pk48": sum(1 for x in items if x["pk48"]),
        "min_bits": min(int(x["bits"]) for x in items),
        "t118_overlap_tier1": sorted(x["id"] for x in items if x["tier"] == "tier1_t117_novel_siblings36" and x["in_t118_pre_t117_freeze"]),
        "t118_overlap_tier2": sorted(x["id"] for x in items if x["tier"] == "tier2_high_ops_multisib24" and x["in_t118_pre_t117_freeze"]),
        "passes": dict(Counter(x["pass_key"] for x in items)),
        "strata": dict(Counter(x["stratum"] for x in items)),
        "tiers": dict(Counter(x["tier"] for x in items)),
        "primary_origins": dict(Counter(x["primary_origin"] for x in items)),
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
        f"  bit_bands={info['bit_bands']}\n"
        f"  t118_overlap_tier1={info['t118_overlap_tier1']} t118_overlap_tier2={info['t118_overlap_tier2']}",
        flush=True,
    )
    print("  Wave 15-21 Multi-Parent Memetic Pool:")
    for p in info["pools"]:
        status = "ACTIVE" if p["active"] else "0-OVERLAP"
        print(
            f"    {p['file']:44s}: {status:9s} rows={p['rows']:3d} diff_from_init={p['diff_from_init']:3d} ({p['bytes']/1e3:6.1f} KB)",
            flush=True,
        )
    for ss in info["shards"]:
        print(
            f"  shard_{ss['shard_index']:02d} ({ss['worker_slug']}): n={ss['count']:2d} waves={ss['waves']} "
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

    # Pre-push server verification on EXACTLY 2 reusable private CPU worker slots
    assert len(info["shards"]) == 2, "CONCURRENCY GUARDRAIL: TASK-119 must launch EXACTLY 2 CPU shards!"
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
                "v9_sibling_harvest60_worker.py",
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
                "TASK-119: Wave 21 2xCPU deep Triwalk v9 harvest (320s/p, 17F + Move 19 cap 52, "
                "full updated Wave 15-21 32-spec pool) on 36 brand-new TASK-117 lower-peak novel "
                "sibling basins + 24 high-ops >=46b multi-sibling puzzles (60p total) vs post-T117 139,026 head"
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
            "run_cmd": "python3 /tmp/santa_work/v9_sibling_harvest60_worker.py {shard_spec}",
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
        "t118_overlap_tier1": info["t118_overlap_tier1"],
        "t118_overlap_tier2": info["t118_overlap_tier2"],
        "passes": info["passes"],
        "strata": info["strata"],
        "tiers": info["tiers"],
        "primary_origins": info["primary_origins"],
        "families": info["families"],
        "bit_bands": info["bit_bands"],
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
