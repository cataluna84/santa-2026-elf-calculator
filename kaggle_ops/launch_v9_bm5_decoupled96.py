#!/usr/bin/env python3
"""TASK-96: Laser-Targeted Decoupled 2xCPU Triwalk v9 Polish on 96 Fresh 0s-TW9
Pure-GPU BM v5-Lean (TASK-90/91/94/88) + TASK-92-Evolved Puzzles
(EXACTLY 2 strictly PRIVATE Kaggle 4-core CPU shards, 0.000h GPU quota, ZERO local compute).

Priority-deduplicated 96-puzzle cohort:
  - Tier 1 (53 unique puzzles — 0s-TW9 Pure-GPU BM v5-Lean DAGs):
      * ALL 13 TASK-94-evolved puzzles (9 improved + 4 lower-peak ties)
      * ALL 23 TASK-91-evolved puzzles (18 improved + 5 lower-peak ties; +20 net new)
      * ALL 26 TASK-90-evolved puzzles (19 improved + 7 lower-peak ties; +20 net new)
      * ALL TASK-88-evolved puzzles NOT run in TASK-92 (16 puzzles; all covered by T90/T91/T94,
        tagged in prior_tags for explicit attribution)
  - Tier 2 (20 unique puzzles — TASK-92-evolved shared + multiplicative Pass-6 cascade):
      * ALL 20 TASK-92-evolved shared + mult puzzles (8 improved + 12 lower-peak ties)
  - Tier 3 (23 unique puzzles — fill to 96):
      * ALL remaining TASK-93 lower-peak-tie puzzles (6 total -> +4 net new not in Tiers 1-2)
      * 19 highest current-ops fill puzzles balanced across shared (8) + 46-55b mixed (11)
        not yet in Tiers 1-2 / T93, giving exact 48/48 shards and optimal 4-thread wave packing.

Solver & Proven Family-Specific GO Configs (cpp/triwalk_v9/, -Werror 0 warnings, 240s/p, 4 threads):
  - pass_sm          (32p: 16/shard, 4 waves): --no-17d --no-move18
  - pass_le45_indmix (17p: 9/8/shard):         --no-17d --no-move18
  - pass_ge46_indmix (47p: 23/24/shard):       --no-17d --no-17e --no-move18 --no-hub-insert
                                               --no-mitm3 --no-internal-lll --no-midtree-rr
                                               --soft-reg-cap 52
  - Rich 16-parent Memetic Pool (--pool-csvs):
      init_139165 + TASK-94, 93, 92, 91, 90, 89, 88, 87, 86, 85, 83, 81, 79, BM v4-Lean, TW8.
  - Fresh per-shard seeds: 20269600 (s00), 20269601 (s01).
  - Warm-start: frozen snapshot of submissions/cleanroom_wave8_current.csv (139,165 ops)
    as runs/kaggle_v9_bm5_decoupled96/init_139165.csv.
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

DATASET_SLUG = "santa-2026-v9-bm5-decoupled96"
DATASET_TITLE = "Santa 2026 V9 Bm5 Decoupled96"
KERNEL_PREFIX = "santa-2026-v9-bm5-decoupled96"
BATCH_ID = "v9_bm5_decoupled96"
NUM_SHARDS = 2
BASE_SEED = 20269600
SEC_PER_PUZZLE = 240

PASS_ORDER = ("pass_sm", "pass_le45_indmix", "pass_ge46_indmix")
PASS_SEC = {
    "pass_sm": SEC_PER_PUZZLE,
    "pass_le45_indmix": SEC_PER_PUZZLE,
    "pass_ge46_indmix": SEC_PER_PUZZLE,
}
PASS_FLAGS = {
    "pass_sm": ["--no-17d", "--no-move18"],
    "pass_le45_indmix": ["--no-17d", "--no-move18"],
    "pass_ge46_indmix": [
        "--no-17d",
        "--no-17e",
        "--no-move18",
        "--no-hub-insert",
        "--no-mitm3",
        "--no-internal-lll",
        "--no-midtree-rr",
        "--soft-reg-cap",
        "52",
    ],
}

RUN_DIR = WORKSPACE_ROOT / "runs/kaggle_v9_bm5_decoupled96"
SNAP_DIR = WORKSPACE_ROOT / "kaggle_ops/staging/v9_bm5_decoupled96_snapshot"
GEN_DIR = DEFAULT_GENERATED_DIR / BATCH_ID
INIT_SRC = WORKSPACE_ROOT / "submissions/cleanroom_wave8_current.csv"
INIT_DST = RUN_DIR / "init_139165.csv"
META_PATH = WORKSPACE_ROOT / "benchmarks/scored_metadata.json"

EXPECTED_HEAD_OPS = 139165

# Upstream run paths for cohort extraction and 16-parent Memetic pool
TASK94_INIT_CSV = WORKSPACE_ROOT / "runs/kaggle_bm5_lean_t92_evo52/init_139178.csv"
TASK94_BEST_CSV = WORKSPACE_ROOT / "runs/kaggle_bm5_lean_t92_evo52/bm5_lean_t92_evo52_best.csv"

TASK93_H2H_JSON = WORKSPACE_ROOT / "runs/kaggle_tw10_pilot30/h2h_analysis.json"
TASK93_BEST_CSV = WORKSPACE_ROOT / "runs/kaggle_tw10_pilot30/tw10_pilot30_best.csv"
TASK93_TW10_CSV = WORKSPACE_ROOT / "runs/kaggle_tw10_pilot30/tw10_pilot30_tw10_only.csv"
TASK93_TW9_CSV = WORKSPACE_ROOT / "runs/kaggle_tw10_pilot30/tw10_pilot30_tw9_only.csv"

TASK92_META_JSON = WORKSPACE_ROOT / "runs/kaggle_v9_decoupled230/decoupled230_meta.json"
TASK92_INIT_CSV = WORKSPACE_ROOT / "runs/kaggle_v9_decoupled230/init_139228.csv"
TASK92_BEST_CSV = WORKSPACE_ROOT / "runs/kaggle_v9_decoupled230/v9_decoupled230_best.csv"
TASK92_RAW_CSV = WORKSPACE_ROOT / "runs/kaggle_v9_decoupled230/v9_decoupled230_raw.csv"

TASK91_INIT_CSV = WORKSPACE_ROOT / "runs/kaggle_bm5_lean_40_45b_evo/init_139228.csv"
TASK91_BEST_CSV = WORKSPACE_ROOT / "runs/kaggle_bm5_lean_40_45b_evo/bm5_lean_40_45b_evo_best.csv"

TASK90_INIT_CSV = WORKSPACE_ROOT / "runs/kaggle_bm5_lean_p2_140/init_139299.csv"
TASK90_BEST_CSV = WORKSPACE_ROOT / "runs/kaggle_bm5_lean_p2_140/bm5_lean_p2_140_best.csv"

TASK89_BEST_CSV = WORKSPACE_ROOT / "runs/kaggle_v9_cascade240/v9_cascade240_best.csv"
TASK89_RAW_CSV = WORKSPACE_ROOT / "runs/kaggle_v9_cascade240/v9_cascade240_raw.csv"

TASK88_INIT_CSV = WORKSPACE_ROOT / "runs/kaggle_bm5_lean_46_55b/init_139413.csv"
TASK88_BEST_CSV = WORKSPACE_ROOT / "runs/kaggle_bm5_lean_46_55b/bm5_lean_46_55b_best.csv"

TASK87_BEST_CSV = WORKSPACE_ROOT / "runs/kaggle_v9_sm_top260_p3/v9_sm_top260_p3_best.csv"
TASK87_RAW_CSV = WORKSPACE_ROOT / "runs/kaggle_v9_sm_top260_p3/v9_sm_top260_p3_raw.csv"

TASK86_BEST_CSV = WORKSPACE_ROOT / "runs/kaggle_bm5_lean_56_60b/bm5_lean_56_60b_best.csv"
TASK86_S1_CSV = WORKSPACE_ROOT / "runs/kaggle_bm5_lean_56_60b/bm5_lean_56_60b_s1.csv"

TASK85_BEST_CSV = WORKSPACE_ROOT / "runs/kaggle_v9_sm_rem300/v9_sm_rem300_best.csv"
TASK85_RAW_CSV = WORKSPACE_ROOT / "runs/kaggle_v9_sm_rem300/v9_sm_rem300_raw.csv"

TASK84_BEST_CSV = WORKSPACE_ROOT / "runs/kaggle_bm_v5_pilot30/bm_v5_pilot30_best.csv"
TASK84_ARMB_CSV = WORKSPACE_ROOT / "runs/kaggle_bm_v5_pilot30/arm_b_v5.csv"

TASK83_BEST_CSV = WORKSPACE_ROOT / "runs/kaggle_v9_mix56_sm227/v9_mix56_sm227_best.csv"
TASK83_RAW_CSV = WORKSPACE_ROOT / "runs/kaggle_v9_mix56_sm227/v9_mix56_sm227_raw.csv"

TASK81_BEST_CSV = WORKSPACE_ROOT / "runs/kaggle_v9_indmix_le55b/v9_indmix_le55b_best.csv"
TASK81_RAW_CSV = WORKSPACE_ROOT / "runs/kaggle_v9_indmix_le55b/v9_indmix_le55b_raw.csv"

TASK79_BEST_CSV = WORKSPACE_ROOT / "runs/kaggle_v9_sm510/v9_sm510_best.csv"
TASK79_RAW_CSV = WORKSPACE_ROOT / "runs/kaggle_v9_sm510/v9_sm510_raw.csv"

# Rich 16-parent Memetic Pool covering all requested lineages
POOL_SPECS_16: List[tuple[str, List[Path]]] = [
    ("pool_01_init_139165.csv", [INIT_DST]),
    ("pool_02_task94_bm5_evo52.csv", [TASK94_BEST_CSV]),
    ("pool_03_task93_tw10_pilot30.csv", [TASK93_BEST_CSV, TASK93_TW10_CSV, TASK93_TW9_CSV]),
    ("pool_04_task92_v9_decoupled230.csv", [TASK92_RAW_CSV, TASK92_BEST_CSV]),
    ("pool_05_task91_bm5_40_45b_evo.csv", [TASK91_BEST_CSV]),
    ("pool_06_task90_bm5_p2_140.csv", [TASK90_BEST_CSV]),
    ("pool_07_task89_v9_cascade240.csv", [TASK89_RAW_CSV, TASK89_BEST_CSV]),
    ("pool_08_task88_bm5_46_55b.csv", [TASK88_BEST_CSV]),
    ("pool_09_task87_v9_sm_top260_p3.csv", [TASK87_RAW_CSV, TASK87_BEST_CSV]),
    ("pool_10_task86_bm5_56_60b.csv", [TASK86_BEST_CSV, TASK86_S1_CSV, TASK84_BEST_CSV, TASK84_ARMB_CSV]),
    ("pool_11_task85_v9_sm_rem300.csv", [TASK85_RAW_CSV, TASK85_BEST_CSV]),
    ("pool_12_task83_v9_mix56_sm227.csv", [TASK83_RAW_CSV, TASK83_BEST_CSV]),
    ("pool_13_task81_v9_indmix_le55b.csv", [TASK81_RAW_CSV, TASK81_BEST_CSV]),
    ("pool_14_task79_v9_sm510.csv", [TASK79_RAW_CSV, TASK79_BEST_CSV]),
    (
        "pool_15_bm_v4_lean.csv",
        [
            WORKSPACE_ROOT / "runs/bm_v4_lean_40_45b/bm_v4_lean_40_45b_best.csv",
            WORKSPACE_ROOT / "runs/bm_v4_lean_unseen46_60b/bm_v4_lean_unseen46_60b_bm4_lean.csv",
            WORKSPACE_ROOT / "runs/bm_v4_lean_unseen46_60b/bm_v4_lean_unseen46_60b_best.csv",
            WORKSPACE_ROOT / "runs/bm_v4_lean_pk46/bm_v4_lean_pk46_bm4_lean.csv",
            WORKSPACE_ROOT / "runs/bm_v4_lean_pk46/bm_v4_lean_pk46_best.csv",
            WORKSPACE_ROOT / "runs/bm4_v9_flywheel_pk46/bm4_v9_flywheel_pk46_bm4_lean.csv",
            WORKSPACE_ROOT / "runs/bm4_v9_flywheel_pk46/bm4_v9_flywheel_pk46_best.csv",
        ],
    ),
    (
        "pool_16_tw8.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_tw8_sm510/tw8_sm510_raw.csv",
            WORKSPACE_ROOT / "runs/kaggle_tw8_sm510/tw8_sm510_best.csv",
            WORKSPACE_ROOT / "runs/kaggle_tw8_indmix428/tw8_indmix428_best.csv",
            WORKSPACE_ROOT / "runs/bm3_tw8_le55b337/bm3_tw8_le55b337_best.csv",
            WORKSPACE_ROOT / "runs/bm3_tw8_60b137/bm3_tw8_60b137_best.csv",
        ],
    ),
]

WORKER_RUNNER_SRC = r'''#!/usr/bin/env python3
"""Remote Kaggle 4-core CPU worker for TASK-96: Decoupled 2xCPU Triwalk v9 Polish
on 96 Fresh 0s-TW9 BM v5-Lean (TASK-90/91/94/88) + TASK-92-Evolved Puzzles (48/shard).

Stage 0: Compile cpp/triwalk_v9 remotely with strict flags:
  g++ -O3 -std=c++20 -march=native -fopenmp -pthread -Wall -Wextra -Wpedantic -Werror
Stage 1: Three stratum-specific Triwalk v9 passes (240s/p, 4 threads, seed=20269600+shard, 16-parent Memetic pool):
  - pass_sm          (shared+mult):   --no-17d --no-move18
  - pass_le45_indmix (<=45b ind+mix): --no-17d --no-move18
  - pass_ge46_indmix (>=46b ind+mix): --no-17d --no-17e --no-move18 --no-hub-insert --no-mitm3 --no-internal-lll --no-midtree-rr --soft-reg-cap 52
Stage 2: Strict per-puzzle verification & monotone min vs init_139165.csv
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

BASE_SEED = 20269600
PASS_CONFIGS = [
    (
        "pass_sm",
        240,
        BASE_SEED,
        ["--no-17d", "--no-move18"],
    ),
    (
        "pass_le45_indmix",
        240,
        BASE_SEED,
        ["--no-17d", "--no-move18"],
    ),
    (
        "pass_ge46_indmix",
        240,
        BASE_SEED,
        [
            "--no-17d",
            "--no-17e",
            "--no-move18",
            "--no-hub-insert",
            "--no-mitm3",
            "--no-internal-lll",
            "--no-midtree-rr",
            "--soft-reg-cap",
            "52",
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
        print("Usage: v9_bm5_decoupled96_worker.py <shard_spec.json>", file=sys.stderr)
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

    warmstart_csv = work_dir / "warmstart/init_139165.csv"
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
    # Stage 1: Three stratum-specific Triwalk v9 passes (240s/p, 16-parent pool)
    # =========================================================================
    pool_files = sorted((work_dir / "pools").glob("pool_*.csv"))
    if len(pool_files) != 16:
        raise RuntimeError(f"Expected 16 pool CSVs under {work_dir / 'pools'}, found {len(pool_files)}")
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
        pass_timeout = max(2400, expected_wall * 2 + 1200)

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
            f"17e={p_sum.get('exact_d2_hits_17e') if p_sum else 'NA'}/"
            f"{p_sum.get('exact_d2_accepts_17e') if p_sum else 'NA'}/"
            f"{p_sum.get('exact_d2_improves_17e') if p_sum else 'NA'} "
            f"17f={p_sum.get('exact_d2_hits_17f') if p_sum else 'NA'}/"
            f"{p_sum.get('exact_d2_accepts_17f') if p_sum else 'NA'}/"
            f"{p_sum.get('exact_d2_improves_17f') if p_sum else 'NA'} "
            f"mem_imp={p_sum.get('memetic_improves') if p_sum else 'NA'}",
            flush=True,
        )

    # =========================================================================
    # Stage 2: Strict verification & monotone min vs init_139165.csv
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
        f"[DONE s{shard_idx:02d}] init={init_total} best={best_total} "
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


def classify_bit_band(bits: int) -> str:
    if bits < 40:
        return "<=39b"
    if bits <= 45:
        return "40-45b"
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
    if family in ("shared", "multiplicative"):
        return "pass_sm"
    if bits <= 45:
        return "pass_le45_indmix"
    return "pass_ge46_indmix"


def detect_changes(
    init_csv: Path,
    best_csv: Path,
    puzzles: dict,
    tag_prefix: str,
    allowed_ids: set[str] | None = None,
) -> Dict[str, dict]:
    init_m = _load_csv_filtered(init_csv, allowed=allowed_ids)
    best_m = _load_csv_filtered(best_csv, allowed=allowed_ids)
    out: Dict[str, dict] = {}
    for pid, bp in best_m.items():
        if pid not in init_m:
            continue
        ip = init_m[pid]
        if bp == ip:
            continue
        il = len(json.loads(ip))
        bl = len(json.loads(bp))
        if bl < il:
            out[pid] = {
                "delta": bl - il,
                "kind": "imp",
                "tag": f"{tag_prefix}_imp({bl - il:+d})",
            }
        elif bl == il:
            ivr = verify_program(puzzles[pid], ip, program_json=ip, compute_diagnostics=True)
            bvr = verify_program(puzzles[pid], bp, program_json=bp, compute_diagnostics=True)
            if bvr.peak_live_regs < ivr.peak_live_regs:
                out[pid] = {
                    "delta": 0,
                    "kind": "pk",
                    "pk_before": ivr.peak_live_regs,
                    "pk_after": bvr.peak_live_regs,
                    "tag": f"{tag_prefix}_pk({ivr.peak_live_regs}->{bvr.peak_live_regs})",
                }
    return out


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
            raise RuntimeError(f"Pool {dst_name} has 0 overlapping rows for the 96-puzzle cohort!")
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
        f"[POOLS] 16 parents curated: min_pool_entries/puzzle={min_parents}, "
        f"min_distinct_DAGs={min_distinct}, mean_distinct_DAGs={mean_distinct}",
        flush=True,
    )
    return summaries


def build_item(
    pid: str,
    tier: str,
    primary_origin: str,
    origins_all: List[str],
    prior_tags: List[str],
    puzzles: dict,
    meta: dict,
    init_map: Dict[str, str],
) -> dict:
    pz = puzzles[pid]
    vr = verify_program(pz, init_map[pid], program_json=init_map[pid], compute_diagnostics=True)
    if not vr.valid:
        raise RuntimeError(f"Invalid warmstart on {pid}: {vr.error}")
    fam = meta[pid]["predicted_family"]
    bits = max(pz.targets).bit_length()
    ceil_ratio = max(pz.targets) / float(pz.value_limit)
    nt = len(set(pz.targets))
    return {
        "id": pid,
        "tier": tier,
        "primary_origin": primary_origin,
        "origins_all": origins_all,
        "prior_tags": prior_tags,
        "pass_key": pass_key_for(fam, bits),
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

    # 1. Freeze verified store head -> runs/kaggle_v9_bm5_decoupled96/init_139165.csv
    if not INIT_SRC.is_file():
        raise FileNotFoundError(f"Missing store head CSV: {INIT_SRC}")
    shutil.copy2(INIT_SRC, INIT_DST)
    init_map = _load_csv_filtered(INIT_DST)
    assert len(init_map) == 1000, f"Expected 1000 scored rows, got {len(init_map)}"
    total_1000 = sum(len(json.loads(p)) for p in init_map.values())
    assert total_1000 == EXPECTED_HEAD_OPS, f"Expected {EXPECTED_HEAD_OPS} store head ops, got {total_1000}"

    puzzles = load_puzzles(WORKSPACE_ROOT / "data/puzzles.csv")
    meta = json.loads(META_PATH.read_text(encoding="utf-8"))["puzzles"]
    head_len = {pid: len(json.loads(p)) for pid, p in init_map.items()}

    # 2. Extract exact evolved puzzle sets per upstream task
    t94_ch = detect_changes(TASK94_INIT_CSV, TASK94_BEST_CSV, puzzles, "t94")
    t91_ch = detect_changes(TASK91_INIT_CSV, TASK91_BEST_CSV, puzzles, "t91")
    t90_ch = detect_changes(TASK90_INIT_CSV, TASK90_BEST_CSV, puzzles, "t90")
    t88_all_ch = detect_changes(TASK88_INIT_CSV, TASK88_BEST_CSV, puzzles, "t88")
    t92_cohort = {x["id"] for x in json.loads(TASK92_META_JSON.read_text(encoding="utf-8"))}
    t88_untouched_ch = {pid: v for pid, v in t88_all_ch.items() if pid not in t92_cohort}

    sm_ids = {pid for pid in puzzles if meta[pid]["predicted_family"] in ("shared", "multiplicative")}
    t92_sm_ch = detect_changes(TASK92_INIT_CSV, TASK92_BEST_CSV, puzzles, "t92_sm", allowed_ids=sm_ids)

    t93_h2h = json.loads(TASK93_H2H_JSON.read_text(encoding="utf-8"))
    t93_lpk_ch: Dict[str, dict] = {}
    for r in t93_h2h["per_puzzle"]:
        if r["best_ops"] == r["init_ops"] and r["best_peak"] < r["init_peak"]:
            t93_lpk_ch[r["id"]] = {
                "delta": 0,
                "kind": "pk",
                "pk_before": r["init_peak"],
                "pk_after": r["best_peak"],
                "tag": f"t93_pk({r['init_peak']}->{r['best_peak']})",
            }

    assert len(t94_ch) == 13, f"Expected 13 TASK-94 evolved, got {len(t94_ch)}"
    assert len(t91_ch) == 23, f"Expected 23 TASK-91 evolved, got {len(t91_ch)}"
    assert len(t90_ch) == 26, f"Expected 26 TASK-90 evolved, got {len(t90_ch)}"
    assert len(t92_sm_ch) == 20, f"Expected 20 TASK-92 SM evolved, got {len(t92_sm_ch)}"
    assert len(t93_lpk_ch) == 6, f"Expected 6 TASK-93 lower-peak ties, got {len(t93_lpk_ch)}"

    # Helper to gather all membership origins & prior tags for multi-membership attribution
    def collect_origins(pid: str) -> tuple[List[str], List[str]]:
        origins: List[str] = []
        tags: List[str] = []
        for oname, ch_map in (
            ("t94_bm5_0s_tw9", t94_ch),
            ("t91_bm5_0s_tw9", t91_ch),
            ("t90_bm5_0s_tw9", t90_ch),
            ("t88_bm5_0s_tw9_untouched", t88_untouched_ch),
            ("t92_sm_p6_cascade", t92_sm_ch),
            ("t93_lower_peak_tie", t93_lpk_ch),
        ):
            if pid in ch_map:
                origins.append(oname)
                tags.append(ch_map[pid]["tag"])
        return origins, tags

    # 3. Build exact priority-deduplicated 96-puzzle union
    items: List[dict] = []
    seen: set[str] = set()

    def add_group(pids: Sequence[str], tier: str, primary_origin: str) -> int:
        added = 0
        for pid in pids:
            if pid in seen:
                continue
            seen.add(pid)
            origins_all, prior_tags = collect_origins(pid)
            if primary_origin not in origins_all:
                origins_all.append(primary_origin)
            items.append(build_item(pid, tier, primary_origin, origins_all, prior_tags, puzzles, meta, init_map))
            added += 1
        return added

    # Tier 1: ALL 0s-TW9 pure-GPU BM v5-Lean DAGs (T94 -> T91 -> T90 -> untouched T88)
    n_t94 = add_group(sorted(t94_ch.keys(), key=lambda p: (-head_len[p], p)), "tier1_bm5_0s_tw9", "t94_bm5_0s_tw9")
    n_t91 = add_group(sorted(t91_ch.keys(), key=lambda p: (-head_len[p], p)), "tier1_bm5_0s_tw9", "t91_bm5_0s_tw9")
    n_t90 = add_group(sorted(t90_ch.keys(), key=lambda p: (-head_len[p], p)), "tier1_bm5_0s_tw9", "t90_bm5_0s_tw9")
    n_t88 = add_group(sorted(t88_untouched_ch.keys(), key=lambda p: (-head_len[p], p)), "tier1_bm5_0s_tw9", "t88_bm5_0s_tw9_untouched")
    assert n_t94 == 13 and n_t91 == 20 and n_t90 == 20 and n_t88 == 0
    assert len(items) == 53

    # Tier 2: ALL 20 TASK-92-evolved shared + multiplicative puzzles (Pass-6 cascade)
    n_t92 = add_group(sorted(t92_sm_ch.keys(), key=lambda p: (-head_len[p], p)), "tier2_t92_sm_p6", "t92_sm_p6_cascade")
    assert n_t92 == 20
    assert len(items) == 73

    # Tier 3: Remaining TASK-93 lower-peak ties (+4 net new -> 77), then balanced fill (8 shared + 11 46-55b mixed -> 96)
    n_t93 = add_group(sorted(t93_lpk_ch.keys(), key=lambda p: (-head_len[p], p)), "tier3_t93_and_fill", "t93_lower_peak_tie")
    assert n_t93 == 4
    assert len(items) == 77

    need_fill = 96 - len(items)
    assert need_fill == 19
    shared_fill_k = 8
    mix46_55_fill_k = need_fill - shared_fill_k  # 11

    shared_cand = sorted(
        [pid for pid in puzzles if meta[pid]["predicted_family"] == "shared" and pid not in seen],
        key=lambda p: (-head_len[p], -max(puzzles[p].targets).bit_length(), p),
    )
    mix46_55_cand = sorted(
        [
            pid for pid in puzzles
            if meta[pid]["predicted_family"] == "mixed"
            and 46 <= max(puzzles[pid].targets).bit_length() <= 55
            and pid not in seen
        ],
        key=lambda p: (-head_len[p], -max(puzzles[p].targets).bit_length(), p),
    )
    n_fill_sh = add_group(shared_cand[:shared_fill_k], "tier3_t93_and_fill", "t3_fill_shared_top_ops")
    n_fill_mx = add_group(mix46_55_cand[:mix46_55_fill_k], "tier3_t93_and_fill", "t3_fill_mix46_55_top_ops")
    assert n_fill_sh == 8 and n_fill_mx == 11
    assert len(items) == 96, f"Expected 96 unique puzzles, got {len(items)}"
    target_set = {x["id"] for x in items}
    assert len(target_set) == 96, "Duplicate puzzle IDs!"

    # 4. Snake-balance 48 puzzles/shard across 2 shards preserving pass & family balance
    buckets: List[List[dict]] = [[] for _ in range(NUM_SHARDS)]
    # Order by pass_key -> family -> tier -> descending init_len so every family & tier is balanced 50/50
    global_idx = 0
    for pk in PASS_ORDER:
        sub_pk = [x for x in items if x["pass_key"] == pk]
        sub_pk.sort(key=lambda x: (x["family"], x["tier"], -x["init_len"], -x["bits"], x["id"]))
        # Use continuous alternating snake across passes so shard 0 gets (16, 9, 23) = 48 and shard 1 gets (16, 8, 24) = 48
        for it in sub_pk:
            cycle = global_idx // NUM_SHARDS
            pos = global_idx % NUM_SHARDS
            si = pos if (cycle % 2 == 0) else (NUM_SHARDS - 1 - pos)
            buckets[si].append(it)
            global_idx += 1

    assert [len(b) for b in buckets] == [48, 48], f"Unbalanced shards: {[len(b) for b in buckets]}"
    for si, b in enumerate(buckets):
        pc = Counter(x["pass_key"] for x in b)
        assert pc["pass_sm"] == 16, f"Shard {si} pass_sm != 16: {pc}"

    # 5. Curate & strictly verify 16-parent Memetic Pool
    pools_summary = curate_pools(POOL_SPECS_16, RUN_DIR / "pools", target_set, puzzles, init_map)
    assert len(pools_summary) == 16, f"Expected 16 curated pool files, got {len(pools_summary)}"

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
        est_s1_wall = sum(((pc[pk] + 3) // 4) * PASS_SEC[pk] for pk in PASS_ORDER)
        shard_summaries.append({
            "shard_index": si,
            "seed": BASE_SEED + si,
            "count": len(b_items),
            "passes": {pk: pc[pk] for pk in PASS_ORDER},
            "families": dict(sorted(fc.items())),
            "tiers": dict(sorted(tc.items())),
            "waves": sum((pc[pk] + 3) // 4 for pk in PASS_ORDER),
            "init_ops": sum(x["init_len"] for x in b_items),
            "init_pk48": sum(1 for x in b_items if x["pk48"]),
            "est_s1_wall_sec": est_s1_wall,
            "est_total_wall_min": round((est_s1_wall + 60) / 60.0, 1),
            "puzzle_ids": pids,
        })

    (RUN_DIR / "decoupled96_meta.json").write_text(json.dumps(items, indent=2) + "\n", encoding="utf-8")

    # 7. Build clean-room dataset snapshot (NO competition data/puzzles.csv — mounted via competition_sources)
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

    _write_csv_map(SNAP_DIR / "warmstart/init_139165.csv", [(pid, init_map[pid]) for pid in sorted(target_set)])
    for pf in sorted((RUN_DIR / "pools").glob("pool_*.csv")):
        shutil.copy2(pf, SNAP_DIR / "pools" / pf.name)
    for sf in sorted(shards_dir.glob("shard_*")):
        shutil.copy2(sf, SNAP_DIR / "shards" / sf.name)

    runner_path = SNAP_DIR / "v9_bm5_decoupled96_worker.py"
    runner_path.write_text(WORKER_RUNNER_SRC, encoding="utf-8")
    runner_path.chmod(0o755)

    origin_membership = Counter()
    for it in items:
        for o in it["origins_all"]:
            origin_membership[o] += 1

    return {
        "init_1000_ops": total_1000,
        "cohort_ops": sum(x["init_len"] for x in items),
        "cohort_pk48": sum(1 for x in items if x["pk48"]),
        "passes": dict(Counter(x["pass_key"] for x in items)),
        "tiers": dict(Counter(x["tier"] for x in items)),
        "primary_origins": dict(Counter(x["primary_origin"] for x in items)),
        "origin_membership_all": dict(origin_membership),
        "families": dict(Counter(x["family"] for x in items)),
        "pass_families": dict(Counter(f"{x['pass_key']}:{x['family']}" for x in items)),
        "bit_bands": dict(Counter(x["bit_band"] for x in items)),
        "pools": pools_summary,
        "shards": shard_summaries,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage-only", action="store_true")
    ap.add_argument("--skip-package", action="store_true")
    ap.add_argument("--only-missing", action="store_true")
    args = ap.parse_args()

    quota_before = get_quota_summary()
    print(
        f"[QUOTA BEFORE] GPU used={quota_before['resources']['GPU']['used_hours']}h "
        f"TPU used={quota_before['resources']['TPU']['used_hours']}h",
        flush=True,
    )

    info = stage_all()
    print(
        f"[STAGE] 96p verified (init_1000={info['init_1000_ops']:,}, cohort_ops={info['cohort_ops']:,}, "
        f"cohort_pk48={info['cohort_pk48']})\n"
        f"  passes={info['passes']}\n"
        f"  tiers={info['tiers']}\n"
        f"  primary_origins={info['primary_origins']}\n"
        f"  origin_membership_all={info['origin_membership_all']}\n"
        f"  families={info['families']}\n"
        f"  pass_families={info['pass_families']}\n"
        f"  bit_bands={info['bit_bands']}",
        flush=True,
    )
    print(f"  Enriched 16-parent Memetic Pool:")
    for p in info["pools"]:
        print(
            f"    {p['file']:40s}: rows={p['rows']:2d} diff_from_init={p['diff_from_init']:2d} ({p['bytes']/1e3:6.1f} KB)",
            flush=True,
        )
    for ss in info["shards"]:
        print(
            f"  shard_{ss['shard_index']:02d}: n={ss['count']:2d} waves={ss['waves']} passes={ss['passes']} "
            f"families={ss['families']} ops={ss['init_ops']:,} pk48={ss['init_pk48']} "
            f"est_wall={ss['est_total_wall_min']}m seed={ss['seed']}",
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
            includes=[
                "cpp",
                "src",
                "warmstart",
                "pools",
                "shards",
                "v9_bm5_decoupled96_worker.py",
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
                "TASK-96: Decoupled 2xCPU Triwalk v9 polish (240s/p, 16-parent Memetic pool) "
                "on 96 fresh 0s-TW9 BM v5-Lean (T94/T91/T90/T88) + T92 SM Pass-6 + T93/fill vs 139,165 head"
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

    import kaggle
    api = kaggle.api
    GEN_DIR.mkdir(parents=True, exist_ok=True)
    workers = []
    assert len(info["shards"]) == 2, "CONCURRENCY GUARDRAIL: TASK-96 must launch EXACTLY 2 CPU shards!"

    for ss in info["shards"]:
        si = ss["shard_index"]
        pids = ss["puzzle_ids"]
        slug_tail = f"{KERNEL_PREFIX}-s{si:02d}"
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
            "run_cmd": "python3 /tmp/santa_work/v9_bm5_decoupled96_worker.py {shard_spec}",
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

        srv = None
        push_sec = 0.0
        if args.only_missing:
            try:
                srv = verify_kernel_private_on_server(kernel_ref)
                print(
                    f"[EXISTS] {kernel_ref} v{srv.get('current_version_number')} "
                    f"private={srv['is_private']} gpu={srv['enable_gpu']} tpu={srv['enable_tpu']}",
                    flush=True,
                )
            except Exception:
                srv = None
        if srv is None:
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
        "init_1000_ops": info["init_1000_ops"],
        "cohort_ops": info["cohort_ops"],
        "cohort_pk48": info["cohort_pk48"],
        "passes": info["passes"],
        "tiers": info["tiers"],
        "primary_origins": info["primary_origins"],
        "origin_membership_all": info["origin_membership_all"],
        "families": info["families"],
        "pass_families": info["pass_families"],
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
