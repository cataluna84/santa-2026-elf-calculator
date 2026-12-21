#!/usr/bin/env python3
"""TASK-109: Wave 21 3xCPU Triwalk v9 Post-Decompression Harvest on Top 150
Most-Decompressed TASK-106 High-Bit ind+mix Puzzles
(EXACTLY 3 strictly PRIVATE Kaggle 4-core CPU shards reusing:
  - cataluna84/santa-2026-cpsat-w20-360-s00
  - cataluna84/santa-2026-cpu-worker-03
  - cataluna84/santa-2026-cpu-worker-04
0.000h GPU quota, ZERO local compute).

Cohort (150 unique TASK-106-decompressed puzzles):
  - Tier 1 (ALL 23 TASK-106 Tier-1 improved puzzles):
      - 8 newly pk48-freed 60b puzzles (scored_0060, 0069, 0264, 0405, 0424, 0690, 0781, 0982)
      - 15 other Tier-1 decompressed TASK-105/104 puzzles (incl. scored_0079 shared, scored_0574 mult)
  - Tier 2 (127 highest-impact Tier-2 unseen ind+mix puzzles from the 182 decompressed):
      Ranked by (stage_c_rewired or peak_drop >= 2) desc, peak_drop desc, final_ops desc, id asc.

Solver & Proven Family-Specific GO Configs (cpp/triwalk_v9/, -Werror 0 warnings, 230s/p, 4 threads):
  - pass_sm_le45 (shared+mult & <=45b ind+mix): --no-17d --no-move18
  - pass_ge46_indmix (>=46b ind+mix):          --no-17d --no-17e --no-move18 --no-hub-insert
                                               --no-mitm3 --no-internal-lll --no-midtree-rr
  - Rich 20-parent Memetic Pool (--pool-csvs):
      init_139077, TASK-106 (best+pre), TASK-105, TASK-104, TASK-103 (crossed+best),
      TASK-102, TASK-101, TASK-100, TASK-99 (crossed+best), TASK-98, TASK-96,
      TASK-95 (crossed+best), TASK-94, TASK-92, TASK-91, TASK-90, TASK-89, TASK-88, BM v4-Lean.
  - Fresh per-shard seeds: 202610900 (s00), 202610901 (s01), 202610902 (s02).
  - Warm-start: frozen snapshot of submissions/cleanroom_wave8_current.csv (139,077 ops, pk48=9)
    as runs/kaggle_v9_t106_decomp150/init_139077.csv.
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

DATASET_SLUG = "santa-2026-v9-t106-decomp150"
DATASET_TITLE = "Santa 2026 V9 T106 Decomp150"
WORKER_SLUGS = (
    "santa-2026-cpsat-w20-360-s00",
    "santa-2026-cpu-worker-03",
    "santa-2026-cpu-worker-04",
)
BATCH_ID = "v9_t106_decomp150"
NUM_SHARDS = 3
BASE_SEED = 202610900
SEC_PER_PUZZLE = 230

PASS_ORDER = ("pass_sm_le45", "pass_ge46_indmix")
PASS_SEC = {
    "pass_sm_le45": SEC_PER_PUZZLE,
    "pass_ge46_indmix": SEC_PER_PUZZLE,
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

RUN_DIR = WORKSPACE_ROOT / "runs/kaggle_v9_t106_decomp150"
SNAP_DIR = WORKSPACE_ROOT / "kaggle_ops/staging/v9_t106_decomp150_snapshot"
GEN_DIR = DEFAULT_GENERATED_DIR / BATCH_ID
INIT_SRC = WORKSPACE_ROOT / "submissions/cleanroom_wave8_current.csv"
INIT_DST = RUN_DIR / "init_139077.csv"
META_PATH = WORKSPACE_ROOT / "benchmarks/scored_metadata.json"

EXPECTED_HEAD_OPS = 139077

# Upstream cohort & pool CSV sources
TASK106_SUMMARY_JSON = WORKSPACE_ROOT / "runs/kaggle_min_peak_sched240/analysis_summary.json"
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

TASK91_BEST_CSV = WORKSPACE_ROOT / "runs/kaggle_bm5_lean_40_45b_evo/bm5_lean_40_45b_evo_best.csv"
TASK90_BEST_CSV = WORKSPACE_ROOT / "runs/kaggle_bm5_lean_p2_140/bm5_lean_p2_140_best.csv"

TASK89_BEST_CSV = WORKSPACE_ROOT / "runs/kaggle_v9_cascade240/v9_cascade240_best.csv"
TASK89_RAW_CSV = WORKSPACE_ROOT / "runs/kaggle_v9_cascade240/v9_cascade240_raw.csv"

TASK88_BEST_CSV = WORKSPACE_ROOT / "runs/kaggle_bm5_lean_46_55b/bm5_lean_46_55b_best.csv"

POOL_SPECS_20: List[tuple[str, List[Path]]] = [
    ("pool_01_init_139077.csv", [INIT_DST]),
    ("pool_02_task106_min_peak_sched240.csv", [TASK106_BEST_CSV, TASK106_INIT_CSV]),
    ("pool_03_task105_v9_t102_decomp84.csv", [TASK105_RAW_CSV, TASK105_BEST_CSV]),
    ("pool_04_task104_v9_t103_cascade.csv", [TASK104_RAW_CSV, TASK104_BEST_CSV]),
    ("pool_05_task103_crossed_pool.csv", [TASK103_CROSSED_CSV]),
    ("pool_06_task103_best.csv", [TASK103_BEST_CSV]),
    ("pool_07_task102_min_peak_sched90.csv", [TASK102_BEST_CSV, TASK102_INIT_CSV]),
    ("pool_08_task101_v9_t99_t98.csv", [TASK101_RAW_CSV, TASK101_BEST_CSV]),
    ("pool_09_task100_d3_warm_collapse40.csv", [TASK100_BEST_CSV]),
    ("pool_10_task99_crossed_pool.csv", [TASK99_CROSSED_CSV, TASK99_BEST_CSV]),
    ("pool_11_task98_v9_cpsat_t96.csv", [TASK98_RAW_CSV, TASK98_BEST_CSV]),
    ("pool_12_task96_v9_bm5_decoupled96.csv", [TASK96_RAW_CSV, TASK96_BEST_CSV]),
    ("pool_13_task95_crossed_pool.csv", [TASK95_CROSSED_CSV, TASK95_BEST_CSV]),
    ("pool_14_task94_bm5_evo52.csv", [TASK94_BEST_CSV]),
    ("pool_15_task92_v9_decoupled230.csv", [TASK92_RAW_CSV, TASK92_BEST_CSV]),
    ("pool_16_task91_bm5_40_45b_evo.csv", [TASK91_BEST_CSV]),
    ("pool_17_task90_bm5_p2_140.csv", [TASK90_BEST_CSV]),
    ("pool_18_task89_v9_cascade240.csv", [TASK89_RAW_CSV, TASK89_BEST_CSV]),
    ("pool_19_task88_bm5_46_55b.csv", [TASK88_BEST_CSV]),
    (
        "pool_20_bm_v4_lean.csv",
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
"""Remote Kaggle 4-core CPU worker for TASK-109: Wave 21 3xCPU Triwalk v9
Post-Decompression Harvest on Top 150 Most-Decompressed TASK-106 Puzzles (50/50/50 per shard).

Stage 0: Compile cpp/triwalk_v9 remotely with strict flags:
  g++ -O3 -std=c++20 -march=native -fopenmp -pthread -Wall -Wextra -Wpedantic -Werror
Stage 1: Stratum-specific Triwalk v9 passes (230s/p, 4 threads, seed=202610900+shard,
  20-parent Memetic pool):
  - pass_sm_le45 (shared+mult & <=45b ind+mix): --no-17d --no-move18
  - pass_ge46_indmix (>=46b ind+mix):          --no-17d --no-17e --no-move18 --no-hub-insert --no-mitm3 --no-internal-lll --no-midtree-rr
Stage 2: Strict per-puzzle verification & monotone min vs init_139077.csv
  (tie-breaking equal ops by strictly lower peak_live_regs).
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

BASE_SEED = 202610900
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
        print("Usage: v9_t106_decomp150_worker.py <shard_spec.json>", file=sys.stderr)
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

    warmstart_csv = work_dir / "warmstart/init_139077.csv"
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
    # Stage 1: Stratum-specific Triwalk v9 passes (230s/p, 20-parent pool)
    # =========================================================================
    pool_files = sorted((work_dir / "pools").glob("pool_*.csv"))
    if len(pool_files) != 20:
        raise RuntimeError(f"Expected 20 pool CSVs under {work_dir / 'pools'}, found {len(pool_files)}")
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
            (output_dir / f"shard_{shard_idx:02d}_s1_{pass_name}_summary.json").write_text(
                json.dumps(p_sum, indent=2) + "\n", encoding="utf-8",
            )
        s1_pass_timing[pass_name] = {
            "count": len(pass_ids),
            "sec_per_puzzle": sec_per_p,
            "seed": seed_pass,
            "flags": list(extra_flags),
            "pool_count": len(pool_files),
            "rc": rc,
            "timed_out": to,
            "elapsed_sec": dt,
            "delta_ops": p_sum.get("delta_ops") if p_sum else None,
        }
        ckpt_rows = [(pid, p_cand.get(pid, warm_map[pid])) for pid in pass_ids]
        write_csv_rows(output_dir / f"shard_{shard_idx:02d}_s1_{pass_name}_ckpt.csv", ckpt_rows)
        print(
            f"[Stage 1 s{shard_idx:02d} {pass_name} DONE] rc={rc} to={to} dt={dt}s "
            f"delta={p_sum.get('delta_ops') if p_sum else 'NA'} "
            f"mps={p_sum.get('moves_per_sec_per_thread') if p_sum else 'NA'} "
            f"ed2_imp={p_sum.get('exact_d2_improves') if p_sum else 'NA'} "
            f"17f={p_sum.get('exact_d2_hits_17f') if p_sum else 'NA'}/"
            f"{p_sum.get('exact_d2_accepts_17f') if p_sum else 'NA'}/"
            f"{p_sum.get('exact_d2_improves_17f') if p_sum else 'NA'} "
            f"mem_imp={p_sum.get('memetic_improves') if p_sum else 'NA'} "
            f"m19={p_sum.get('soft_cap_rescue_tries') if p_sum else 'NA'}/"
            f"{p_sum.get('soft_cap_rescued_sched') if p_sum else 'NA'}",
            flush=True,
        )

    # =========================================================================
    # Stage 2: Strict verification & monotone min vs init_139077.csv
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
        f"[DONE s{shard_idx:02d}] init={init_total} best={best_total} delta={best_total - init_total:+d} "
        f"imp={improved_cnt} lower_pk={lower_peak_cnt} pk48={init_pk48}->{best_pk48} "
        f"fallback={fallback_cnt} reg_blk={regressed_blocked} inv_blk={invalid_blocked} "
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
            raise RuntimeError(f"Pool {dst_name} has 0 overlapping rows for the cohort!")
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
        })
    min_parents = min(parent_counts[pid] for pid in allowed_ids)
    min_distinct = min(len(distinct_parent_sets[pid]) for pid in allowed_ids)
    mean_distinct = round(sum(len(distinct_parent_sets[pid]) for pid in allowed_ids) / len(allowed_ids), 2)
    print(
        f"[POOLS] {len(summaries)} parents curated: "
        f"min_pool_entries/puzzle={min_parents}, min_distinct_DAGs={min_distinct}, "
        f"mean_distinct_DAGs={mean_distinct}",
        flush=True,
    )
    return summaries


def build_item(
    t106_rec: dict,
    puzzles: dict,
    meta: dict,
    init_map: Dict[str, str],
    stage_c_rewired: bool,
) -> dict:
    pid = t106_rec["id"]
    pz = puzzles[pid]
    vr = verify_program(pz, init_map[pid], program_json=init_map[pid], compute_diagnostics=True)
    if not vr.valid:
        raise RuntimeError(f"Invalid warmstart on {pid}: {vr.error}")
    fam = meta[pid]["predicted_family"]
    bits = max(pz.targets).bit_length()
    ceil_ratio = max(pz.targets) / float(pz.value_limit)
    nt = len(set(pz.targets))

    t106_tier = t106_rec["tier"]
    t106_d_ops = int(t106_rec["delta_ops"])
    t106_d_pk = int(t106_rec["delta_peak"])
    t106_pk_drop = int(t106_rec["peak_drop"])
    t106_init_pk = int(t106_rec["init_peak"])
    t106_stage_a_pk = int(t106_rec["stage_a_peak"])
    t106_pure_topo_pk = int(t106_rec["pure_topo_peak"])
    t106_final_pk = int(t106_rec["final_peak"])
    t106_dce = int(t106_rec.get("dce_saved_ops", 0))
    t106_dedup = int(t106_rec.get("dedup_saved_ops", 0))
    in_pk48 = bool(t106_rec.get("in_pk48", False))
    stage_c_peak_imp = (t106_final_pk < t106_pure_topo_pk) or (t106_dce > 0)

    origins_all: List[str] = []
    tags: List[str] = []
    if t106_tier == "tier1_pk48_evolved":
        tier = "tier1_t106_evolved"
        origins_all.append("t106_tier1")
        if in_pk48:
            primary_origin = "t106_tier1_pk48_freed"
            origins_all.append("t106_tier1_pk48_freed")
        else:
            primary_origin = "t106_tier1_other_decomp"
            origins_all.append("t106_tier1_other_decomp")
        if stage_c_rewired:
            origins_all.append("t106_tier1_stage_c_rewired")
        else:
            origins_all.append("t106_tier1_stage_b_only")
    else:
        tier = "tier2_unseen_indmix"
        origins_all.append("t106_tier2")
        if stage_c_rewired:
            primary_origin = "t106_tier2_stage_c_rewired"
            origins_all.append("t106_tier2_stage_c_rewired")
        else:
            primary_origin = "t106_tier2_stage_b_only"
            origins_all.append("t106_tier2_stage_b_only")
        if stage_c_peak_imp:
            origins_all.append("t106_tier2_stage_c_peak_imp")
        else:
            origins_all.append("t106_tier2_stage_b_peak_only")

    if stage_c_rewired:
        origins_all.append("all_stage_c_rewired")
        tags.append("stageC_rewired")
    else:
        origins_all.append("all_stage_b_only")
        tags.append("stageB_only")
    if stage_c_peak_imp:
        origins_all.append("all_stage_c_peak_imp")
        tags.append(f"stageC_pk({t106_pure_topo_pk}->{t106_final_pk})")
    if in_pk48:
        tags.append("pk48_freed")
    if t106_d_ops < 0:
        tags.append(f"t106_ops({t106_d_ops:+d})")
    if t106_d_pk < 0:
        tags.append(f"t106_pk({t106_init_pk}->{t106_final_pk})")

    return {
        "id": pid,
        "tier": tier,
        "primary_origin": primary_origin,
        "origins_all": origins_all,
        "prior_tags": tags,
        "in_t106_pk48_freed": in_pk48,
        "stage_c_rewired": stage_c_rewired,
        "stage_c_peak_imp": stage_c_peak_imp,
        "t106_init_ops": int(t106_rec["init_ops"]),
        "t106_final_ops": int(t106_rec["final_ops"]),
        "t106_delta_ops": t106_d_ops,
        "t106_init_peak": t106_init_pk,
        "t106_stage_a_peak": t106_stage_a_pk,
        "t106_pure_topo_peak": t106_pure_topo_pk,
        "t106_final_peak": t106_final_pk,
        "t106_delta_peak": t106_d_pk,
        "t106_peak_drop": t106_pk_drop,
        "t106_peak_drop_band": f"drop_{t106_pk_drop}" if t106_pk_drop > 0 else "drop_0",
        "t106_dce_saved_ops": t106_dce,
        "t106_dedup_saved_ops": t106_dedup,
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

    # 1. Freeze verified store head -> runs/kaggle_v9_t106_decomp150/init_139077.csv
    if not INIT_SRC.is_file():
        raise FileNotFoundError(f"Missing store head CSV: {INIT_SRC}")
    shutil.copy2(INIT_SRC, INIT_DST)
    init_map = _load_csv_filtered(INIT_DST)
    assert len(init_map) == 1000, f"Expected 1000 scored rows, got {len(init_map)}"
    total_1000 = sum(len(json.loads(p)) for p in init_map.values())
    assert total_1000 == EXPECTED_HEAD_OPS, f"Expected {EXPECTED_HEAD_OPS} store head ops, got {total_1000}"

    puzzles = load_puzzles(WORKSPACE_ROOT / "data/puzzles.csv")
    meta = json.loads(META_PATH.read_text(encoding="utf-8"))["puzzles"]

    # 2. Extract exact 205 TASK-106-accepted puzzles (cross-checked against CSV diff)
    t106_sum = json.loads(TASK106_SUMMARY_JSON.read_text(encoding="utf-8"))
    t106_init_map = _load_csv_filtered(TASK106_INIT_CSV)
    t106_best_map = _load_csv_filtered(TASK106_BEST_CSV)
    diff_ids = {pid for pid in t106_best_map if t106_best_map[pid] != t106_init_map[pid]}

    acc_recs = [x for x in t106_sum["per_puzzle"] if int(x["delta_ops"]) < 0 or int(x["delta_peak"]) < 0]
    acc_ids = {x["id"] for x in acc_recs}
    assert acc_ids == diff_ids, f"TASK-106 summary vs CSV diff mismatch: {acc_ids ^ diff_ids}"
    assert len(acc_recs) == 205, f"Expected 205 TASK-106-accepted puzzles, got {len(acc_recs)}"

    # Determine exact Stage-C recipe rewiring per puzzle (exact DAG recipe multiset changed)
    sc_rewired_map: Dict[str, bool] = {}
    for x in acc_recs:
        pid = x["id"]
        sc_rewired_map[pid] = (
            extract_recipe_multiset(puzzles[pid], t106_init_map[pid])
            != extract_recipe_multiset(puzzles[pid], t106_best_map[pid])
        )

    t1_recs = [x for x in acc_recs if x["tier"] == "tier1_pk48_evolved"]
    t2_recs = [x for x in acc_recs if x["tier"] == "tier2_unseen_indmix"]
    assert len(t1_recs) == 23, f"Expected 23 Tier-1 accepted puzzles, got {len(t1_recs)}"
    assert len(t2_recs) == 182, f"Expected 182 Tier-2 accepted puzzles, got {len(t2_recs)}"

    # Rank Tier-2 by (stage_c_rewired or peak_drop >= 2) desc, peak_drop desc, final_ops desc, id asc
    t2_ranked = sorted(
        t2_recs,
        key=lambda x: (
            not (sc_rewired_map[x["id"]] or int(x["peak_drop"]) >= 2),
            -int(x["peak_drop"]),
            -int(x["final_ops"]),
            x["id"],
        ),
    )
    selected_recs = t1_recs + t2_ranked[:127]
    assert len(selected_recs) == 150, f"Expected 150 selected puzzles, got {len(selected_recs)}"

    items = [build_item(rec, puzzles, meta, init_map, sc_rewired_map[rec["id"]]) for rec in selected_recs]
    target_set = {x["id"] for x in items}
    assert len(target_set) == 150

    # Verify all 8 newly pk48-freed puzzles are included
    expected_freed_pk48 = {
        "scored_0060", "scored_0069", "scored_0264", "scored_0405",
        "scored_0424", "scored_0690", "scored_0781", "scored_0982",
    }
    actual_freed_pk48 = {x["id"] for x in items if x["in_t106_pk48_freed"]}
    assert actual_freed_pk48 == expected_freed_pk48, f"pk48-freed mismatch: {actual_freed_pk48 ^ expected_freed_pk48}"

    # 3. Snake-balance 50/50/50 puzzles across 3 shards preserving pass_key, tier, primary_origin, family & bit-band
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
                -int(x["t106_peak_drop"]),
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

    assert [len(b) for b in buckets] == [50, 50, 50], f"Unbalanced shards: {[len(b) for b in buckets]}"

    # 4. Curate & strictly verify 20-parent Memetic Pool
    pools_summary = curate_pools(POOL_SPECS_20, RUN_DIR / "pools", target_set, puzzles, init_map)
    assert len(pools_summary) == 20, f"Expected 20 curated pool files, got {len(pools_summary)}"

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
        est_s1_wall = sum(((pc[pk] + 3) // 4) * PASS_SEC[pk] for pk in PASS_ORDER if pc[pk] > 0)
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
            "waves": sum((pc[pk] + 3) // 4 for pk in PASS_ORDER if pc[pk] > 0),
            "init_ops": sum(x["init_len"] for x in b_items),
            "init_pk48": sum(1 for x in b_items if x["pk48"]),
            "est_s1_wall_sec": est_s1_wall,
            "est_total_wall_min": round((est_s1_wall + 90) / 60.0, 1),
            "puzzle_ids": pids,
        })

    (RUN_DIR / "cohort150_meta.json").write_text(json.dumps(items, indent=2) + "\n", encoding="utf-8")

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

    _write_csv_map(SNAP_DIR / "warmstart/init_139077.csv", [(pid, init_map[pid]) for pid in sorted(target_set)])
    for pf in sorted((RUN_DIR / "pools").glob("pool_*.csv")):
        shutil.copy2(pf, SNAP_DIR / "pools" / pf.name)
    for sf in sorted(shards_dir.glob("shard_*")):
        shutil.copy2(sf, SNAP_DIR / "shards" / sf.name)

    runner_path = SNAP_DIR / "v9_t106_decomp150_worker.py"
    runner_path.write_text(WORKER_RUNNER_SRC, encoding="utf-8")
    runner_path.chmod(0o755)

    origin_membership = Counter()
    for it in items:
        for o in it["origins_all"]:
            origin_membership[o] += 1

    return {
        "cohort_size": len(items),
        "init_1000_ops": total_1000,
        "cohort_ops": sum(x["init_len"] for x in items),
        "cohort_pk48": sum(1 for x in items if x["pk48"]),
        "passes": dict(Counter(x["pass_key"] for x in items)),
        "strata": dict(Counter(x["stratum"] for x in items)),
        "tiers": dict(Counter(x["tier"] for x in items)),
        "primary_origins": dict(Counter(x["primary_origin"] for x in items)),
        "origin_membership_all": dict(origin_membership),
        "families": dict(Counter(x["family"] for x in items)),
        "bit_bands": dict(Counter(x["bit_band"] for x in items)),
        "t106_peak_drop_bands": dict(sorted(Counter(x["t106_peak_drop_band"] for x in items).items())),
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
        f"[STAGE] {info['cohort_size']}p verified (init_1000={info['init_1000_ops']:,}, "
        f"cohort_ops={info['cohort_ops']:,}, cohort_pk48={info['cohort_pk48']})\n"
        f"  passes={info['passes']}\n"
        f"  strata={info['strata']}\n"
        f"  tiers={info['tiers']}\n"
        f"  primary_origins={info['primary_origins']}\n"
        f"  origin_membership_all={info['origin_membership_all']}\n"
        f"  families={info['families']}\n"
        f"  bit_bands={info['bit_bands']}\n"
        f"  t106_peak_drop_bands={info['t106_peak_drop_bands']}",
        flush=True,
    )
    print("  Rich 20-parent Memetic Pool:")
    for p in info["pools"]:
        print(
            f"    {p['file']:42s}: rows={p['rows']:3d} diff_from_init={p['diff_from_init']:3d} ({p['bytes']/1e3:6.1f} KB)",
            flush=True,
        )
    for ss in info["shards"]:
        print(
            f"  shard_{ss['shard_index']:02d} ({ss['worker_slug']}): n={ss['count']:2d} waves={ss['waves']} "
            f"passes={ss['passes']} families={ss['families']} bit_bands={ss['bit_bands']} "
            f"tiers={ss['tiers']} origins={ss['primary_origins']} "
            f"ops={ss['init_ops']:,} pk48={ss['init_pk48']} est_wall={ss['est_total_wall_min']}m seed={ss['seed']}",
            flush=True,
        )

    if args.stage_only:
        return 0

    username = get_username()
    dataset_ref = f"{username}/{DATASET_SLUG}"

    import kaggle
    api = kaggle.api

    # Pre-push server verification on ALL 3 reusable private CPU worker slots
    assert len(info["shards"]) == 3, "CONCURRENCY GUARDRAIL: TASK-109 must launch EXACTLY 3 CPU shards!"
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
                "v9_t106_decomp150_worker.py",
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
                "TASK-109: Wave 21 3xCPU Triwalk v9 post-decompression harvest (230s/p, 20-parent pool) "
                "on top 150 most-decompressed TASK-106 puzzles vs 139,077 head"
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
            "run_cmd": "python3 /tmp/santa_work/v9_t106_decomp150_worker.py {shard_spec}",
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
        "cohort_ops": info["cohort_ops"],
        "cohort_pk48": info["cohort_pk48"],
        "passes": info["passes"],
        "strata": info["strata"],
        "tiers": info["tiers"],
        "primary_origins": info["primary_origins"],
        "origin_membership_all": info["origin_membership_all"],
        "families": info["families"],
        "bit_bands": info["bit_bands"],
        "t106_peak_drop_bands": info["t106_peak_drop_bands"],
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
