#!/usr/bin/env python3
"""TASK-121: Wave 21 2xCPU Triwalk v9 Equal-Peak Novel Sibling Basin Harvest
(Already-Decompressed Stage-C Novel Sibling Basins from TASK-117, 210s/p).

Runs strictly remotely on EXACTLY 2 existing idle private Kaggle 4-core CPU shards:
  - cataluna84/santa-2026-cpu-worker-01 (shard 0, seed 202612100)
  - cataluna84/santa-2026-cpu-worker-02 (shard 1, seed 202612101)
0.000h GPU quota, ZERO local compute.
(Concurrency guardrail: TASK-120 uses cpsat-w20-360-s00, worker-03, worker-04 -> 3 + 2 = 5 exact cap.)

Cohort construction:
  1. Freeze live store head submissions/cleanroom_wave8_current.csv (139,006 ops, pk48=12)
     to runs/kaggle_v9_eqpeak_siblings97/head_139006.csv.
  2. Read runs/kaggle_min_peak_siblings200/shard_{0,1}/shard_0{0,1}_selection_stats.json.
  3. Select EVERY puzzle where switched_to_sibling == false AND at least one valid lineage L
     satisfies L.final_ops == head_139006[pid].ops AND L.final_peak == head_139006[pid].peak.
     Pick the lineage with lowest final_sum_live (tie-break: highest rewire_accepts) and
     extract its ALREADY-DECOMPRESSED Stage-C program from sched_s{s}_L{k}.csv into
     init_novel_sibling.csv.
  4. Snake-balance across worker-01 and worker-02 sorted by (ops desc, peak desc, bits desc, id)
     within each pass (exact 48/48 split, 13/13 waves -> ~45.5m search + ~1.5m compile).

Monotone rule:
  Compare every Triwalk v9 output against head_139006.csv (NOT init_novel_sibling.csv) and
  keep it ONLY if ops < head_ops OR (ops == head_ops and peak < head_peak); otherwise emit
  head_139006.csv.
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

DATASET_SLUG = "santa-2026-v9-eqpeak-siblings97"
DATASET_TITLE = "Santa 2026 V9 Eqpeak Siblings97"
WORKER_SLUGS = (
    "santa-2026-cpu-worker-01",
    "santa-2026-cpu-worker-02",
)
BATCH_ID = "v9_eqpeak_siblings97"
NUM_SHARDS = 2
BASE_SEED = 202612100
SEC_PER_PUZZLE = 210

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

RUN_DIR = WORKSPACE_ROOT / "runs/kaggle_v9_eqpeak_siblings97"
SNAP_DIR = WORKSPACE_ROOT / "kaggle_ops/staging/v9_eqpeak_siblings97_snapshot"
GEN_DIR = DEFAULT_GENERATED_DIR / BATCH_ID
HEAD_SRC = WORKSPACE_ROOT / "submissions/cleanroom_wave8_current.csv"
HEAD_DST = RUN_DIR / "head_139006.csv"
NOVEL_INIT_DST = RUN_DIR / "init_novel_sibling.csv"
META_PATH = WORKSPACE_ROOT / "benchmarks/scored_metadata.json"

EXPECTED_HEAD_OPS = 139006
EXPECTED_HEAD_PK48 = 12

TASK117_DIR = WORKSPACE_ROOT / "runs/kaggle_min_peak_siblings200"
TASK117_INIT_CSV = TASK117_DIR / "init_cohort200.csv"

# Full updated Wave 15-21 Multi-Parent Memetic Pool (37 specs: live head_139006.csv +
# init_novel_sibling.csv + TASK-119 + TASK-118 + TASK-117 Stage-C sched & raw L1/L2/L3 +
# all TASK-92..116 & Wave 15-19 best/raw/crossed pools)
POOL_SPECS: List[tuple[str, List[Path]]] = [
    ("pool_01_head_139006.csv", [HEAD_DST]),
    ("pool_02_init_novel_sibling.csv", [NOVEL_INIT_DST]),
    (
        "pool_03_task119_sibling_harvest60.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_v9_sibling_harvest60/v9_sibling_harvest60_raw.csv",
            WORKSPACE_ROOT / "runs/kaggle_v9_sibling_harvest60/v9_sibling_harvest60_best.csv",
        ],
    ),
    (
        "pool_04_task118_microflywheel_ge46_tail120.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_v9_microflywheel_ge46_tail120/v9_microflywheel_ge46_tail120_raw.csv",
            WORKSPACE_ROOT / "runs/kaggle_v9_microflywheel_ge46_tail120/v9_microflywheel_ge46_tail120_best.csv",
            WORKSPACE_ROOT / "runs/kaggle_v9_microflywheel_ge46_tail120/v9_microflywheel_ge46_tail120_stage1.csv",
        ],
    ),
    (
        "pool_05_task117_sched_L1.csv",
        [
            TASK117_DIR / "shard_0/sched_s0_L1.csv",
            TASK117_DIR / "shard_1/sched_s1_L1.csv",
        ],
    ),
    (
        "pool_06_task117_sched_L2.csv",
        [
            TASK117_DIR / "shard_0/sched_s0_L2.csv",
            TASK117_DIR / "shard_1/sched_s1_L2.csv",
        ],
    ),
    (
        "pool_07_task117_sched_L3.csv",
        [
            TASK117_DIR / "shard_0/sched_s0_L3.csv",
            TASK117_DIR / "shard_1/sched_s1_L3.csv",
        ],
    ),
    ("pool_08_task117_pre_t117_init.csv", [TASK117_INIT_CSV]),
    (
        "pool_09_task117_raw_siblings_L1.csv",
        [
            TASK117_DIR / "siblings/shard_00_L1.csv",
            TASK117_DIR / "siblings/shard_01_L1.csv",
        ],
    ),
    (
        "pool_10_task117_raw_siblings_L2.csv",
        [
            TASK117_DIR / "siblings/shard_00_L2.csv",
            TASK117_DIR / "siblings/shard_01_L2.csv",
        ],
    ),
    (
        "pool_11_task117_raw_siblings_L3.csv",
        [
            TASK117_DIR / "siblings/shard_00_L3.csv",
            TASK117_DIR / "siblings/shard_01_L3.csv",
        ],
    ),
    (
        "pool_12_task116_v9_microflywheel_sm120.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_v9_microflywheel_sm120/v9_microflywheel_sm120_raw.csv",
            WORKSPACE_ROOT / "runs/kaggle_v9_microflywheel_sm120/v9_microflywheel_sm120_best.csv",
            WORKSPACE_ROOT / "runs/kaggle_v9_microflywheel_sm120/v9_microflywheel_sm120_stage1.csv",
        ],
    ),
    (
        "pool_13_task115_ultra_deep_pk48_30.csv",
        [WORKSPACE_ROOT / "runs/kaggle_ultra_deep_pk48_30/ultra_deep_pk48_30_best.csv"],
    ),
    (
        "pool_14_task114_v9_stagec_sm_harvest150.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_v9_stagec_sm_harvest150/v9_stagec_sm_harvest150_raw.csv",
            WORKSPACE_ROOT / "runs/kaggle_v9_stagec_sm_harvest150/v9_stagec_sm_harvest150_best.csv",
        ],
    ),
    (
        "pool_15_task113_d3_warm_decomp40.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_d3_warm_decomp40/d3_warm_decomp40_best.csv",
            WORKSPACE_ROOT / "runs/kaggle_d3_warm_decomp40/init_frozen_40.csv",
        ],
    ),
    (
        "pool_16_task112_min_peak_sched_sm_tail.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_min_peak_sched_sm_tail/min_peak_sched_sm_tail_best.csv",
            WORKSPACE_ROOT / "runs/kaggle_min_peak_sched_sm_tail/init_frozen_tail.csv",
        ],
    ),
    (
        "pool_17_task111_min_peak_sched_sm300.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_min_peak_sched_sm300/min_peak_sched_sm300_best.csv",
            WORKSPACE_ROOT / "runs/kaggle_min_peak_sched_sm300/init_frozen_300.csv",
        ],
    ),
    (
        "pool_18_task110_v9_t108_decomp113.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_v9_t108_decomp113/v9_t108_decomp113_raw.csv",
            WORKSPACE_ROOT / "runs/kaggle_v9_t108_decomp113/v9_t108_decomp113_best.csv",
        ],
    ),
    (
        "pool_19_task109_v9_t106_decomp150.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_v9_t106_decomp150/v9_t106_decomp150_raw.csv",
            WORKSPACE_ROOT / "runs/kaggle_v9_t106_decomp150/v9_t106_decomp150_best.csv",
        ],
    ),
    (
        "pool_20_task108_min_peak_sched_rest200.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_min_peak_sched_rest200/min_peak_sched_rest200_best.csv",
            WORKSPACE_ROOT / "runs/kaggle_min_peak_sched_rest200/init_frozen_200.csv",
        ],
    ),
    (
        "pool_21_task106_min_peak_sched240.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_min_peak_sched240/min_peak_sched240_best.csv",
            WORKSPACE_ROOT / "runs/kaggle_min_peak_sched240/init_frozen_240.csv",
        ],
    ),
    (
        "pool_22_task105_v9_t102_decomp84.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_v9_t102_decomp84/v9_t102_decomp84_raw.csv",
            WORKSPACE_ROOT / "runs/kaggle_v9_t102_decomp84/v9_t102_decomp84_best.csv",
        ],
    ),
    (
        "pool_23_task104_v9_t103_cascade.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_v9_t103_cascade/v9_t103_cascade_raw.csv",
            WORKSPACE_ROOT / "runs/kaggle_v9_t103_cascade/v9_t103_cascade_best.csv",
        ],
    ),
    (
        "pool_24_task103_crossed_pool.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_cpsat_w20_final360/cpsat_w20_final360_crossed_pool.csv",
            WORKSPACE_ROOT / "runs/kaggle_cpsat_w20_final360/cpsat_w20_final360_best.csv",
        ],
    ),
    (
        "pool_25_task102_min_peak_sched90.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_min_peak_sched90/min_peak_sched90_best.csv",
            WORKSPACE_ROOT / "runs/kaggle_min_peak_sched90/init_frozen_90.csv",
        ],
    ),
    (
        "pool_26_task101_v9_t99_t98.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_v9_t99_t98_cascade/v9_t99_t98_cascade_raw.csv",
            WORKSPACE_ROOT / "runs/kaggle_v9_t99_t98_cascade/v9_t99_t98_cascade_best.csv",
        ],
    ),
    (
        "pool_27_task100_d3_warm_collapse40.csv",
        [WORKSPACE_ROOT / "runs/kaggle_d3_warm_collapse40/d3_warm_collapse40_best.csv"],
    ),
    (
        "pool_28_task99_crossed_pool.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_cpsat_w20_unseen360/cpsat_w20_unseen360_crossed_pool.csv",
            WORKSPACE_ROOT / "runs/kaggle_cpsat_w20_unseen360/cpsat_w20_unseen360_best.csv",
        ],
    ),
    (
        "pool_29_task98_v9_cpsat_t96.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_v9_cpsat_t96_cascade/v9_cpsat_t96_cascade_raw.csv",
            WORKSPACE_ROOT / "runs/kaggle_v9_cpsat_t96_cascade/v9_cpsat_t96_cascade_best.csv",
        ],
    ),
    (
        "pool_30_task96_v9_bm5_decoupled96.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_v9_bm5_decoupled96/v9_bm5_decoupled96_raw.csv",
            WORKSPACE_ROOT / "runs/kaggle_v9_bm5_decoupled96/v9_bm5_decoupled96_best.csv",
        ],
    ),
    (
        "pool_31_task95_crossed_pool.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_cpsat_w20_360/cpsat_w20_360_crossed_pool.csv",
            WORKSPACE_ROOT / "runs/kaggle_cpsat_w20_360/cpsat_w20_360_best.csv",
        ],
    ),
    (
        "pool_32_task94_bm5_evo52.csv",
        [WORKSPACE_ROOT / "runs/kaggle_bm5_lean_t92_evo52/bm5_lean_t92_evo52_best.csv"],
    ),
    (
        "pool_33_task92_v9_decoupled230.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_v9_decoupled230/v9_decoupled230_raw.csv",
            WORKSPACE_ROOT / "runs/kaggle_v9_decoupled230/v9_decoupled230_best.csv",
        ],
    ),
    (
        "pool_34_w19_bm5_lean.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_bm5_lean_p2_140/bm5_lean_p2_140_best.csv",
            WORKSPACE_ROOT / "runs/kaggle_bm5_lean_56_60b/bm5_lean_56_60b_best.csv",
            WORKSPACE_ROOT / "runs/kaggle_bm5_lean_46_55b/bm5_lean_46_55b_best.csv",
        ],
    ),
    (
        "pool_35_w18_v9_cascade_sm.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_v9_cascade240/v9_cascade240_raw.csv",
            WORKSPACE_ROOT / "runs/kaggle_v9_mix56_sm227/v9_mix56_sm227_raw.csv",
            WORKSPACE_ROOT / "runs/kaggle_v9_sm_rem300/v9_sm_rem300_raw.csv",
        ],
    ),
    (
        "pool_36_w17_v9_indmix474_sm510.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_v9_indmix474/v9_indmix474_raw.csv",
            WORKSPACE_ROOT / "runs/kaggle_v9_sm510/v9_sm510_raw.csv",
        ],
    ),
    (
        "pool_37_w16_tw8_and_bm4.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_tw8_indmix428/tw8_indmix428_best.csv",
            WORKSPACE_ROOT / "runs/kaggle_tw8_sm510/tw8_sm510_raw.csv",
            WORKSPACE_ROOT / "runs/bm4_v9_flywheel_pk46/bm4_v9_flywheel_pk46_bm4_lean.csv",
            WORKSPACE_ROOT / "runs/bm4_v9_flywheel_pk46/bm4_v9_flywheel_pk46_best.csv",
            WORKSPACE_ROOT / "runs/bm_v4_lean_pk46/bm_v4_lean_pk46_bm4_lean.csv",
            WORKSPACE_ROOT / "runs/bm_v4_lean_pk46/bm_v4_lean_pk46_best.csv",
            WORKSPACE_ROOT / "runs/bm_v4_lean_unseen46_60b/bm_v4_lean_unseen46_60b_bm4_lean.csv",
            WORKSPACE_ROOT / "runs/bm_v4_lean_unseen46_60b/bm_v4_lean_unseen46_60b_best.csv",
        ],
    ),
]

WORKER_RUNNER_SRC = r'''#!/usr/bin/env python3
"""Remote Kaggle 4-core CPU worker for TASK-121: Wave 21 2xCPU Triwalk v9 Harvest
(210s/p) on already-decompressed Stage-C equal-peak novel sibling basins from TASK-117.

Stage 0: Compile cpp/triwalk_v9 remotely with strict flags:
  g++ -O3 -std=c++20 -march=native -fopenmp -pthread -Wall -Wextra -Wpedantic -Werror
Stage 1: Stratum-specific Triwalk v9 passes (210s/p, 4 threads, seed=202612100+shard),
  initialized from warmstart/init_novel_sibling.csv, with full Wave 15-21 multi-parent
  Memetic Pool (including head_139006.csv itself) and exact TASK-119 17F + Move 19 cap 52 flags.
Stage 2: Strict monotone selection vs warmstart/head_139006.csv: keep candidate ONLY if
  (ops < head_ops) or (ops == head_ops and peak < head_peak); otherwise emit head_139006.csv.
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

BASE_SEED = 202612100
PASS_CONFIGS = [
    (
        "pass_sm_le45",
        210,
        BASE_SEED,
        ["--soft-reg-cap", "52", "--no-17d", "--no-move18"],
    ),
    (
        "pass_ge46_indmix",
        210,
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
        print("Usage: v9_eqpeak_siblings97_worker.py <shard_spec.json>", file=sys.stderr)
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
    novel_init_csv = work_dir / "warmstart/init_novel_sibling.csv"
    head_csv = work_dir / "warmstart/head_139006.csv"
    novel_map = load_csv_map(novel_init_csv)
    head_map = load_csv_map(head_csv)

    head_vr = {}
    for pid in puzzle_ids:
        hvr = verify_program(puzzles[pid], head_map[pid], program_json=head_map[pid], compute_diagnostics=True)
        nvr = verify_program(puzzles[pid], novel_map[pid], program_json=novel_map[pid], compute_diagnostics=True)
        if not hvr.valid:
            raise RuntimeError(f"Invalid head on {pid}: {hvr.error}")
        if not nvr.valid:
            raise RuntimeError(f"Invalid novel init on {pid}: {nvr.error}")
        if nvr.length != hvr.length or nvr.peak_live_regs != hvr.peak_live_regs:
            raise RuntimeError(
                f"Equal-peak invariant violated on {pid}: novel=({nvr.length},{nvr.peak_live_regs}) "
                f"vs head=({hvr.length},{hvr.peak_live_regs})"
            )
        head_vr[pid] = hvr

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
    # Stage 1: Stratum-specific Triwalk v9 passes (210s/p) initialized from
    #          init_novel_sibling.csv with full Wave 15-21 multi-parent pool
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
        pass_items.sort(key=lambda x: (-int(x["init_len"]), -int(x["init_peak"]), -int(x["bits"]), x["id"]))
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
            "--init", str(novel_init_csv),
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
    # Stage 2: Strict per-puzzle verification & monotone best vs head_139006.csv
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
        h_prog = head_map[pid]
        h_vr = head_vr[pid]
        init_total += h_vr.length
        if h_vr.peak_live_at_cap:
            init_pk48 += 1

        c_prog = s1_cand.get(pid)
        raw_rows.append((pid, c_prog if c_prog is not None else novel_map[pid]))

        chosen = h_prog
        chosen_vr = h_vr

        if c_prog is not None:
            c_vr = verify_program(puzzles[pid], c_prog, program_json=c_prog, compute_diagnostics=True)
            if not c_vr.valid:
                invalid_blocked += 1
                fallback_cnt += 1
            elif c_vr.length < h_vr.length:
                chosen = c_prog
                chosen_vr = c_vr
                improved_cnt += 1
            elif c_vr.length == h_vr.length and c_vr.peak_live_regs < h_vr.peak_live_regs:
                chosen = c_prog
                chosen_vr = c_vr
                lower_peak_cnt += 1
            elif c_vr.length > h_vr.length:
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
        f"[DONE s{shard_idx:02d}] head={init_total} best={best_total} "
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


def classify_lineage_source(src: str) -> str:
    s = src.lower()
    if "cpsat" in s or "crossed_pool" in s:
        return "cpsat"
    if any(tok in s for tok in ("bm5", "bm4", "bm_v4", "bm_v5", "bm3", "v4lean")):
        return "bm4_bm5"
    if any(tok in s for tok in ("triwalk", "tw8", "tw9", "tw10", "v9_", "ultra_deep", "shard_tw_")):
        return "tw"
    return "gpu_synth"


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
    head_map: Dict[str, str],
    novel_map: Dict[str, str],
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
                if pid not in merged or vr.length < merged_len[pid]:
                    merged[pid] = pstr
                    merged_len[pid] = vr.length
                elif vr.length == merged_len[pid]:
                    cur_is_known = merged[pid] in (head_map[pid], novel_map[pid])
                    new_is_known = pstr in (head_map[pid], novel_map[pid])
                    if cur_is_known and not new_is_known:
                        merged[pid] = pstr
                        merged_len[pid] = vr.length
        if not merged:
            summaries.append({
                "file": dst_name,
                "sources": used_sources,
                "rows": 0,
                "diff_from_novel": 0,
                "diff_from_head": 0,
                "bytes": 0,
                "active": False,
            })
            continue
        active_count += 1
        rows = [(pid, merged[pid]) for pid in sorted(merged.keys())]
        out_p = out_dir / dst_name
        _write_csv_map(out_p, rows)
        diff_from_novel = sum(1 for pid, prog in rows if prog != novel_map[pid])
        diff_from_head = sum(1 for pid, prog in rows if prog != head_map[pid])
        for pid, prog in rows:
            parent_counts[pid] += 1
            distinct_parent_sets[pid].add(prog)
        summaries.append({
            "file": dst_name,
            "sources": used_sources,
            "rows": len(rows),
            "diff_from_novel": diff_from_novel,
            "diff_from_head": diff_from_head,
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


def stage_all() -> dict[str, Any]:
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    shards_dir = RUN_DIR / "shards"
    shards_dir.mkdir(parents=True, exist_ok=True)

    # 1. Freeze verified live store head -> head_139006.csv
    if not HEAD_SRC.is_file():
        raise FileNotFoundError(f"Missing store head CSV: {HEAD_SRC}")
    shutil.copy2(HEAD_SRC, HEAD_DST)
    head_map = _load_csv_filtered(HEAD_DST)
    assert len(head_map) == 1000, f"Expected 1000 scored rows, got {len(head_map)}"

    puzzles = load_puzzles(WORKSPACE_ROOT / "data/puzzles.csv")
    meta = json.loads(META_PATH.read_text(encoding="utf-8"))["puzzles"]

    total_1000 = 0
    head_pk48_ids: set[str] = set()
    head_vrs = {}
    for pid, prog in head_map.items():
        vr = verify_program(puzzles[pid], prog, program_json=prog, compute_diagnostics=True)
        assert vr.valid, f"Invalid store head on {pid}: {vr.error}"
        head_vrs[pid] = vr
        total_1000 += vr.length
        if vr.peak_live_at_cap:
            head_pk48_ids.add(pid)
    assert total_1000 == EXPECTED_HEAD_OPS, f"Expected {EXPECTED_HEAD_OPS} store head ops, got {total_1000}"
    assert len(head_pk48_ids) == EXPECTED_HEAD_PK48, f"Expected {EXPECTED_HEAD_PK48} head pk48, got {len(head_pk48_ids)}"

    # 2. Load TASK-117 shard selection stats & already-decompressed Stage-C sched CSVs
    sched_maps: Dict[tuple[int, str], Dict[str, str]] = {}
    for s in (0, 1):
        for k in (1, 2, 3):
            p = TASK117_DIR / f"shard_{s}/sched_s{s}_L{k}.csv"
            sched_maps[(s, f"L{k}_sib")] = _load_csv_filtered(p) if p.is_file() else {}

    items: List[dict] = []
    novel_map: Dict[str, str] = {}
    seen_ids: set[str] = set()
    skipped_switched = 0
    skipped_shortened: List[dict] = []
    skipped_lower_peak_head: List[dict] = []
    skipped_no_eqpeak = 0

    for s in (0, 1):
        st_path = TASK117_DIR / f"shard_{s}/shard_0{s}_selection_stats.json"
        st = json.loads(st_path.read_text(encoding="utf-8"))
        for rec in st["results"]:
            pid = rec["id"]
            if rec.get("switched_to_sibling"):
                skipped_switched += 1
                continue
            h_vr = head_vrs[pid]
            h_ops = h_vr.length
            h_pk = h_vr.peak_live_regs
            if h_ops < int(rec["init_ops"]):
                skipped_shortened.append({"id": pid, "t117_ops": int(rec["init_ops"]), "head_ops": h_ops})
                continue
            cands = [
                lin
                for lin in rec.get("lineages", [])
                if lin.get("valid") and int(lin["final_ops"]) == h_ops and int(lin["final_peak"]) == h_pk
            ]
            if not cands:
                if h_pk < int(rec["init_peak"]):
                    skipped_lower_peak_head.append(
                        {"id": pid, "t117_peak": int(rec["init_peak"]), "head_peak": h_pk, "ops": h_ops}
                    )
                else:
                    skipped_no_eqpeak += 1
                continue

            # Lowest final_sum_live, tie-break highest rewire_accepts, then lineage name
            cands.sort(key=lambda l: (int(l["final_sum_live"]), -int(l["rewire_accepts"]), str(l["lineage"])))
            best = cands[0]
            lin_name = str(best["lineage"])
            prog = sched_maps[(s, lin_name)].get(pid)
            assert prog is not None, f"Missing sched CSV row for {pid} shard={s} lineage={lin_name}"
            n_vr = verify_program(puzzles[pid], prog, program_json=prog, compute_diagnostics=True)
            assert n_vr.valid, f"Invalid Stage-C sibling program for {pid}: {n_vr.error}"
            assert n_vr.length == h_ops, f"Ops mismatch for {pid}: {n_vr.length} != {h_ops}"
            assert n_vr.peak_live_regs == h_pk, f"Peak mismatch for {pid}: {n_vr.peak_live_regs} != {h_pk}"
            assert prog != head_map[pid], f"Novel sibling unexpectedly identical to head on {pid}!"
            assert pid not in seen_ids
            seen_ids.add(pid)
            novel_map[pid] = prog

            pz = puzzles[pid]
            fam = meta[pid]["predicted_family"]
            bits = max(pz.targets).bit_length()
            assert bits >= 46, f"Expected >=46b puzzle, got {pid} {bits}b"
            ceil_ratio = max(pz.targets) / float(pz.value_limit)
            nt = len(set(pz.targets))
            src_str = str(best["source"])
            src_grp = classify_lineage_source(src_str)

            items.append({
                "id": pid,
                "t117_shard": s,
                "winning_lineage": lin_name,
                "winning_source": src_str,
                "lineage_source_group": src_grp,
                "vset_sig": best.get("vset_sig"),
                "n_eqpeak_lineages": len(cands),
                "final_sum_live": int(best["final_sum_live"]),
                "final_steps_at_peak": int(best.get("final_steps_at_peak", 0)),
                "rewire_accepts": int(best["rewire_accepts"]),
                "sib_init_peak": int(best.get("sib_init_peak", h_pk)),
                "pass_key": pass_key_for(fam, bits),
                "stratum": stratum_for(fam, bits),
                "family": fam,
                "bits": bits,
                "bit_band": classify_bit_band(bits),
                "ceiling_ratio": round(ceil_ratio, 6),
                "ceiling_band": classify_ceiling(ceil_ratio),
                "n_targets": nt,
                "init_len": h_ops,
                "ops_per_target": round(h_ops / max(1, nt), 4),
                "init_peak": h_pk,
                "pk48": bool(h_vr.peak_live_at_cap),
            })

    items.sort(key=lambda x: (-int(x["init_len"]), -int(x["init_peak"]), -int(x["bits"]), x["id"]))
    target_set = {x["id"] for x in items}
    assert 95 <= len(items) <= 97, f"Expected 95..97 equal-peak novel sibling puzzles, got {len(items)}"

    # Write init_novel_sibling.csv (exact cohort programs)
    _write_csv_map(NOVEL_INIT_DST, [(pid, novel_map[pid]) for pid in sorted(target_set)])

    # 3. Snake-balance evenly across worker-01 and worker-02 sorted by (ops desc, peak desc)
    #    within each pass so both shards match wave counts exactly (48/48 -> 13/13 waves)
    buckets: List[List[dict]] = [[] for _ in range(NUM_SHARDS)]
    for pk in PASS_ORDER:
        sub_pk = [x for x in items if x["pass_key"] == pk]
        sub_pk.sort(key=lambda x: (-int(x["init_len"]), -int(x["init_peak"]), -int(x["bits"]), x["id"]))
        for idx, it in enumerate(sub_pk):
            cycle = idx // NUM_SHARDS
            pos = idx % NUM_SHARDS
            si = pos if (cycle % 2 == 0) else (NUM_SHARDS - 1 - pos)
            buckets[si].append(it)

    counts = [len(b) for b in buckets]
    assert abs(counts[0] - counts[1]) <= 1, f"Unbalanced shards: {counts}"

    # 4. Curate & strictly verify FULL updated Wave 15-21 Multi-Parent Memetic Pool
    pools_summary = curate_pools(POOL_SPECS, RUN_DIR / "pools", target_set, puzzles, head_map, novel_map)

    # 5. Write shard files & cohort metadata
    shard_summaries = []
    for si, b_items in enumerate(buckets):
        b_items.sort(key=lambda x: (PASS_ORDER.index(x["pass_key"]), -x["init_len"], -x["init_peak"], x["id"]))
        pids = [x["id"] for x in b_items]
        (shards_dir / f"shard_{si:02d}_items.json").write_text(
            json.dumps(b_items, indent=2) + "\n", encoding="utf-8",
        )
        (shards_dir / f"shard_{si:02d}_ids.txt").write_text("\n".join(pids) + "\n", encoding="utf-8")
        pc = Counter(x["pass_key"] for x in b_items)
        fc = Counter(x["family"] for x in b_items)
        sc = Counter(x["lineage_source_group"] for x in b_items)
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
            "lineage_source_groups": dict(sorted(sc.items())),
            "bit_bands": dict(sorted(bc.items())),
            "waves": waves,
            "init_ops": sum(x["init_len"] for x in b_items),
            "init_pk48": sum(1 for x in b_items if x["pk48"]),
            "est_search_wall_sec": est_search_wall,
            "est_total_wall_min": round((est_search_wall + 100) / 60.0, 1),
            "puzzle_ids": pids,
        })

    (RUN_DIR / "cohort_meta.json").write_text(json.dumps(items, indent=2) + "\n", encoding="utf-8")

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

    _write_csv_map(SNAP_DIR / "warmstart/init_novel_sibling.csv", [(pid, novel_map[pid]) for pid in sorted(target_set)])
    _write_csv_map(SNAP_DIR / "warmstart/head_139006.csv", [(pid, head_map[pid]) for pid in sorted(target_set)])
    for pf in sorted((RUN_DIR / "pools").glob("pool_*.csv")):
        shutil.copy2(pf, SNAP_DIR / "pools" / pf.name)
    for sf in sorted(shards_dir.glob("shard_*")):
        shutil.copy2(sf, SNAP_DIR / "shards" / sf.name)

    runner_path = SNAP_DIR / "v9_eqpeak_siblings97_worker.py"
    runner_path.write_text(WORKER_RUNNER_SRC, encoding="utf-8")
    runner_path.chmod(0o755)

    return {
        "cohort_size": len(items),
        "init_1000_ops": total_1000,
        "init_1000_pk48": len(head_pk48_ids),
        "cohort_ops": sum(x["init_len"] for x in items),
        "cohort_pk48": sum(1 for x in items if x["pk48"]),
        "min_bits": min(int(x["bits"]) for x in items),
        "max_len_puzzle": items[0]["id"],
        "max_len_ops": items[0]["init_len"],
        "skipped_switched": skipped_switched,
        "skipped_shortened": skipped_shortened,
        "skipped_lower_peak_head": skipped_lower_peak_head,
        "skipped_no_eqpeak": skipped_no_eqpeak,
        "passes": dict(Counter(x["pass_key"] for x in items)),
        "strata": dict(Counter(x["stratum"] for x in items)),
        "families": dict(Counter(x["family"] for x in items)),
        "lineage_source_groups": dict(Counter(x["lineage_source_group"] for x in items)),
        "winning_lineages": dict(Counter(x["winning_lineage"] for x in items)),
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
        f"cohort_ops={info['cohort_ops']:,}, cohort_pk48={info['cohort_pk48']}, "
        f"max_len={info['max_len_puzzle']}:{info['max_len_ops']})\n"
        f"  skipped: switched={info['skipped_switched']} shortened={info['skipped_shortened']} "
        f"lower_peak_head={info['skipped_lower_peak_head']} no_eqpeak={info['skipped_no_eqpeak']}\n"
        f"  passes={info['passes']}\n"
        f"  families={info['families']}\n"
        f"  lineage_source_groups={info['lineage_source_groups']}\n"
        f"  winning_lineages={info['winning_lineages']}\n"
        f"  bit_bands={info['bit_bands']}",
        flush=True,
    )
    print("  Wave 15-21 Multi-Parent Memetic Pool:")
    for p in info["pools"]:
        status = "ACTIVE" if p["active"] else "0-OVERLAP"
        print(
            f"    {p['file']:46s}: {status:9s} rows={p['rows']:3d} "
            f"diff_novel={p['diff_from_novel']:3d} diff_head={p['diff_from_head']:3d} ({p['bytes']/1e3:6.1f} KB)",
            flush=True,
        )
    for ss in info["shards"]:
        print(
            f"  shard_{ss['shard_index']:02d} ({ss['worker_slug']}): n={ss['count']:2d} waves={ss['waves']} "
            f"passes={ss['passes']} families={ss['families']} src_grp={ss['lineage_source_groups']} "
            f"ops={ss['init_ops']:,} pk48={ss['init_pk48']} est_wall={ss['est_total_wall_min']}m seed={ss['seed']}",
            flush=True,
        )

    if args.stage_only:
        return 0

    username = get_username()
    dataset_ref = f"{username}/{DATASET_SLUG}"

    import kaggle
    api = kaggle.api

    # Pre-push server verification on EXACTLY 2 reusable private CPU worker slots
    assert len(info["shards"]) == 2, "CONCURRENCY GUARDRAIL: TASK-121 must launch EXACTLY 2 CPU shards!"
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
                "v9_eqpeak_siblings97_worker.py",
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
                f"TASK-121: Wave 21 2xCPU Triwalk v9 equal-peak novel sibling harvest "
                f"({info['cohort_size']}p, 210s/p, 17F + Move 19 cap 52, full Wave 15-21 pool "
                f"including head_139006.csv) from TASK-117 Stage-C rewired novel basins"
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
            "run_cmd": "python3 /tmp/santa_work/v9_eqpeak_siblings97_worker.py {shard_spec}",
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
        "head_csv": str(HEAD_DST),
        "novel_init_csv": str(NOVEL_INIT_DST),
        "cohort_size": info["cohort_size"],
        "init_1000_ops": info["init_1000_ops"],
        "init_1000_pk48": info["init_1000_pk48"],
        "cohort_ops": info["cohort_ops"],
        "cohort_pk48": info["cohort_pk48"],
        "min_bits": info["min_bits"],
        "max_len_puzzle": info["max_len_puzzle"],
        "max_len_ops": info["max_len_ops"],
        "skipped_switched": info["skipped_switched"],
        "skipped_shortened": info["skipped_shortened"],
        "skipped_lower_peak_head": info["skipped_lower_peak_head"],
        "skipped_no_eqpeak": info["skipped_no_eqpeak"],
        "passes": info["passes"],
        "strata": info["strata"],
        "families": info["families"],
        "lineage_source_groups": info["lineage_source_groups"],
        "winning_lineages": info["winning_lineages"],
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
