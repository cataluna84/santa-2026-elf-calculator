#!/usr/bin/env python3
"""TASK-92: Decoupled CPU Triwalk v9 Cascade Sweep on 230 zero-overlap puzzles
(5 strictly PRIVATE Kaggle 4-core CPU shards, 0.000h GPU quota, ZERO local compute):
  - Stratum A1 (stratum_a1_sm30, 30 puzzles, 300s/p, Pass-5 cascade):
      ALL 30 TASK-89-evolved shared+multiplicative puzzles (17 strictly improved +
      13 lower-peak ties). Flags: --no-17d --no-move18 (17E, 17F, M14-16, hub_insert,
      Move 19, 15-parent Memetic pool ON).
  - Stratum A2 (stratum_a2_sm70, 70 puzzles, 220s/p):
      70 next-highest-priority shared+multiplicative puzzles (35 shared + 35 mult),
      prioritizing TASK-87/TASK-85 evolved puzzles NOT already in A1, then highest
      current ops. Same Stratum A GO flags & 15-parent Memetic pool.
  - Stratum B (stratum_b_46_60b130, 130 puzzles, 210s/p, decoupled CPU TW9):
      130 46-60b ind+mix puzzles STRICTLY EXCLUDING the 26 TASK-90-evolved IDs:
        1) ALL 26 non-TASK-90 TASK-88-evolved 46-60b puzzles (0s prior TW9!)
        2) ALL 7 non-TASK-90 TASK-89-evolved 56-60b puzzles
        3) Top 97 remaining highest-ops 46-55b ind+mix puzzles NOT in TASK-90-evolved
      Flags: --no-17d --no-17e --no-move18 --no-hub-insert --no-mitm3 --no-internal-lll
      --no-midtree-rr --soft-reg-cap 52 (Move 17F, Move 19 soft-reg-cap 52, 14-parent
      Memetic pool ON).

100% disjoint from BOTH TASK-90's 26 evolved IDs AND all 140 40-45b ind+mix puzzles
(TASK-91's GPU cohort), asserted programmatically.
Snake-balanced per pass across 5 shards: 46 puzzles/shard (6 A1 + 14 A2 + 26 B).
Fresh per-shard seeds: 20269200..20269204.
Warm-start: frozen snapshot of submissions/cleanroom_wave8_current.csv (139,228 ops)
  as runs/kaggle_v9_decoupled230/init_139228.csv.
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

DATASET_SLUG = "santa-2026-v9-decoupled230"
DATASET_TITLE = "Santa 2026 V9 Decoupled230"
KERNEL_PREFIX = "santa-2026-v9-decoupled230-shard"
BATCH_ID = "v9_decoupled230"
NUM_SHARDS = 5
BASE_SEED = 20269200

PASS_ORDER = ("stratum_a1_sm30", "stratum_a2_sm70", "stratum_b_46_60b130")
PASS_SEC = {
    "stratum_a1_sm30": 300,
    "stratum_a2_sm70": 220,
    "stratum_b_46_60b130": 210,
}
PASS_FLAGS = {
    "stratum_a1_sm30": ["--no-17d", "--no-move18"],
    "stratum_a2_sm70": ["--no-17d", "--no-move18"],
    "stratum_b_46_60b130": [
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

RUN_DIR = WORKSPACE_ROOT / "runs/kaggle_v9_decoupled230"
SNAP_DIR = WORKSPACE_ROOT / "kaggle_ops/staging/v9_decoupled230_snapshot"
GEN_DIR = DEFAULT_GENERATED_DIR / BATCH_ID
INIT_SRC = WORKSPACE_ROOT / "submissions/cleanroom_wave8_current.csv"
INIT_DST = RUN_DIR / "init_139228.csv"
META_PATH = WORKSPACE_ROOT / "benchmarks/scored_metadata.json"

TASK90_INIT_CSV = WORKSPACE_ROOT / "runs/kaggle_bm5_lean_p2_140/init_139299.csv"
TASK90_BEST_CSV = WORKSPACE_ROOT / "runs/kaggle_bm5_lean_p2_140/bm5_lean_p2_140_best.csv"

TASK89_INIT_CSV = WORKSPACE_ROOT / "runs/kaggle_v9_cascade240/init_139354.csv"
TASK89_BEST_CSV = WORKSPACE_ROOT / "runs/kaggle_v9_cascade240/v9_cascade240_best.csv"
TASK89_RAW_CSV = WORKSPACE_ROOT / "runs/kaggle_v9_cascade240/v9_cascade240_raw.csv"

TASK88_INIT_CSV = WORKSPACE_ROOT / "runs/kaggle_bm5_lean_46_55b/init_139413.csv"
TASK88_BEST_CSV = WORKSPACE_ROOT / "runs/kaggle_bm5_lean_46_55b/bm5_lean_46_55b_best.csv"

TASK87_INIT_CSV = WORKSPACE_ROOT / "runs/kaggle_v9_sm_top260_p3/init_139487.csv"
TASK87_BEST_CSV = WORKSPACE_ROOT / "runs/kaggle_v9_sm_top260_p3/v9_sm_top260_p3_best.csv"
TASK87_RAW_CSV = WORKSPACE_ROOT / "runs/kaggle_v9_sm_top260_p3/v9_sm_top260_p3_raw.csv"

TASK86_INIT_CSV = WORKSPACE_ROOT / "runs/kaggle_bm5_lean_56_60b/init_139531.csv"
TASK86_BEST_CSV = WORKSPACE_ROOT / "runs/kaggle_bm5_lean_56_60b/bm5_lean_56_60b_best.csv"
TASK86_S1_CSV = WORKSPACE_ROOT / "runs/kaggle_bm5_lean_56_60b/bm5_lean_56_60b_s1.csv"

TASK85_INIT_CSV = WORKSPACE_ROOT / "runs/kaggle_v9_sm_rem300/init_139556.csv"
TASK85_BEST_CSV = WORKSPACE_ROOT / "runs/kaggle_v9_sm_rem300/v9_sm_rem300_best.csv"
TASK85_RAW_CSV = WORKSPACE_ROOT / "runs/kaggle_v9_sm_rem300/v9_sm_rem300_raw.csv"

TASK84_INIT_CSV = WORKSPACE_ROOT / "runs/kaggle_bm_v5_pilot30/init_139646.csv"
TASK84_BEST_CSV = WORKSPACE_ROOT / "runs/kaggle_bm_v5_pilot30/bm_v5_pilot30_best.csv"
TASK84_ARMB_CSV = WORKSPACE_ROOT / "runs/kaggle_bm_v5_pilot30/arm_b_v5.csv"
TASK84_ARMA_CSV = WORKSPACE_ROOT / "runs/kaggle_bm_v5_pilot30/arm_a_v4lean.csv"

TASK83_BEST_CSV = WORKSPACE_ROOT / "runs/kaggle_v9_mix56_sm227/v9_mix56_sm227_best.csv"
TASK83_RAW_CSV = WORKSPACE_ROOT / "runs/kaggle_v9_mix56_sm227/v9_mix56_sm227_raw.csv"

TASK81_INIT_CSV = WORKSPACE_ROOT / "runs/kaggle_v9_indmix_le55b/init_139772.csv"
TASK81_BEST_CSV = WORKSPACE_ROOT / "runs/kaggle_v9_indmix_le55b/v9_indmix_le55b_best.csv"
TASK81_RAW_CSV = WORKSPACE_ROOT / "runs/kaggle_v9_indmix_le55b/v9_indmix_le55b_raw.csv"

TASK79_BEST_CSV = WORKSPACE_ROOT / "runs/kaggle_v9_sm510/v9_sm510_best.csv"
TASK79_RAW_CSV = WORKSPACE_ROOT / "runs/kaggle_v9_sm510/v9_sm510_raw.csv"

EXPECTED_HEAD_OPS = 139228

# Stratum A: 15-parent enriched Memetic pool for shared + multiplicative (Pass-5 cascade)
# Includes TASK-89, TASK-87, TASK-85, TASK-83, TASK-79, TASK-67 + deep structural/CP-SAT/BMITM/TW lineages
POOL_SPECS_A: List[tuple[str, List[Path]]] = [
    ("pool_01_init_139228_t89.csv", [INIT_DST, TASK89_BEST_CSV, TASK89_RAW_CSV]),
    ("pool_02_task87_pre_t89.csv", [TASK89_INIT_CSV, TASK87_BEST_CSV, TASK87_RAW_CSV]),
    ("pool_03_task87_pre_init139487.csv", [TASK87_INIT_CSV]),
    ("pool_04_task85_v9_sm_rem300.csv", [TASK85_RAW_CSV, TASK85_BEST_CSV]),
    ("pool_05_task83_v9_mix56_sm227.csv", [TASK83_RAW_CSV, TASK83_BEST_CSV]),
    ("pool_06_task79_v9_sm510.csv", [TASK79_RAW_CSV, TASK79_BEST_CSV]),
    (
        "pool_07_task67_tw8_sm510.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_tw8_sm510/tw8_sm510_raw.csv",
            WORKSPACE_ROOT / "runs/kaggle_tw8_sm510/tw8_sm510_best.csv",
        ],
    ),
    (
        "pool_08_tw6_deep332.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_triwalk_v6_deep332/deep332_tw6_best.csv",
            WORKSPACE_ROOT / "runs/kaggle_triwalk_v6_deep332/deep332_cpsat_only.csv",
        ],
    ),
    ("pool_09_tpu_deep_sweep.csv", [WORKSPACE_ROOT / "runs/kaggle_tpu_deep/deep_sweep_best.csv"]),
    (
        "pool_10_tw6_sm510.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_triwalk_v6_sm510/sm510_tw6_raw.csv",
            WORKSPACE_ROOT / "runs/kaggle_triwalk_v6_sm510/sm510_tw6_best.csv",
        ],
    ),
    (
        "pool_11_cpsat_w9_w11.csv",
        [
            WORKSPACE_ROOT / "runs/cpsat_wave9/sm510_cpsat_raw.csv",
            WORKSPACE_ROOT / "runs/kaggle_cpsat_wave11/w11_250_best.csv",
        ],
    ),
    ("pool_12_bmitm_v3_sm510.csv", [WORKSPACE_ROOT / "runs/bilinear_mitm_v3/sm510/sm510_bmitm_v3_15s_best.csv"]),
    (
        "pool_13_tw5_h2h60_v9.csv",
        [
            WORKSPACE_ROOT / "runs/triwalk_v9_h2h60/triwalk_v9_h2h60_v9_only.csv",
            WORKSPACE_ROOT / "runs/kaggle_triwalk_v5/scored1000_tw5_60s_raw.csv",
        ],
    ),
    (
        "pool_14_struct_v5_v6_lnsv2.csv",
        [
            WORKSPACE_ROOT / "runs/struct_v5/smm742_v5_best.csv",
            WORKSPACE_ROOT / "runs/struct_lns_v2_pilot60/treatment_b_slnsv2_60.csv",
            WORKSPACE_ROOT / "runs/struct_lns_v2_pilot60/treatment_c_slnsv2_tw8_60.csv",
            WORKSPACE_ROOT / "runs/struct_lns_v2_pilot60/struct_lns_v2_pilot60_best.csv",
            WORKSPACE_ROOT / "runs/struct_v6/struct_v6_bench60_best.csv",
            WORKSPACE_ROOT / "runs/struct_v4/sm510_v4_best.csv",
        ],
    ),
    (
        "pool_15_tw4_tw3_struct_v3_cold.csv",
        [
            WORKSPACE_ROOT / "runs/triwalk/kaggle_v4_60s_scored.csv",
            WORKSPACE_ROOT / "runs/triwalk/kaggle_v3_60s_scored.csv",
            WORKSPACE_ROOT / "runs/struct_solver/scored_v3_742_final.csv",
            WORKSPACE_ROOT / "runs/struct_v5/tw_cold_top226_15s.csv",
            WORKSPACE_ROOT / "runs/struct_v5/smm742_v5_cold.csv",
        ],
    ),
]

# Stratum B: 14-parent enriched Memetic pool for 46-60b ind+mix (decoupled CPU TW9 cascade)
# Includes TASK-90, TASK-89, TASK-88, TASK-86, TASK-84, TASK-83, TASK-81, TASK-78, TASK-76, TASK-74, TASK-68, TASK-66
POOL_SPECS_B: List[tuple[str, List[Path]]] = [
    ("pool_01_init_139228_t90_t89_t88.csv", [INIT_DST, TASK90_BEST_CSV, TASK89_BEST_CSV, TASK88_BEST_CSV]),
    ("pool_02_pre_t88_t89_init139413.csv", [TASK88_INIT_CSV]),
    ("pool_03_task89_t86_t84_bm5.csv", [TASK89_RAW_CSV, TASK86_BEST_CSV, TASK86_S1_CSV, TASK84_BEST_CSV, TASK84_ARMB_CSV]),
    ("pool_04_task83_t81_v9_indmix.csv", [TASK83_RAW_CSV, TASK83_BEST_CSV, TASK81_RAW_CSV, TASK81_BEST_CSV]),
    ("pool_05_pre_t81_t84_init.csv", [TASK81_INIT_CSV, TASK84_INIT_CSV]),
    (
        "pool_06_task78_bm4_flywheel_cold.csv",
        [
            WORKSPACE_ROOT / "runs/bm4_v9_flywheel_pk46/bm4_v9_flywheel_pk46_bm4_lean.csv",
            WORKSPACE_ROOT / "runs/bm4_v9_flywheel_pk46/bm4_v9_flywheel_pk46_best.csv",
            WORKSPACE_ROOT / "runs/kaggle_cold_basin_scale50/cold_basin_scale50_best.csv",
            WORKSPACE_ROOT / "runs/kaggle_cold_basin_v2_bm4_v9_pilot20/cold_basin_pilot20_best.csv",
        ],
    ),
    (
        "pool_07_task76_v9_indmix474.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_v9_indmix474/v9_indmix474_raw.csv",
            WORKSPACE_ROOT / "runs/kaggle_v9_indmix474/v9_indmix474_best.csv",
        ],
    ),
    (
        "pool_08_task75_74_bm4_46_60b.csv",
        [
            WORKSPACE_ROOT / "runs/bm_v4_lean_unseen46_60b/bm_v4_lean_unseen46_60b_bm4_lean.csv",
            WORKSPACE_ROOT / "runs/bm_v4_lean_unseen46_60b/bm_v4_lean_unseen46_60b_best.csv",
            WORKSPACE_ROOT / "runs/bm_v4_lean_pk46/bm_v4_lean_pk46_bm4_lean.csv",
            WORKSPACE_ROOT / "runs/bm_v4_lean_pk46/bm_v4_lean_pk46_best.csv",
            TASK84_ARMA_CSV,
        ],
    ),
    (
        "pool_09_task68_66_bm3_raw.csv",
        [
            WORKSPACE_ROOT / "runs/bm3_tw8_le55b337/bm3_tw8_le55b337_bm3.csv",
            WORKSPACE_ROOT / "runs/bm3_tw8_60b137/bm3_tw8_60b137_bm3.csv",
        ],
    ),
    (
        "pool_10_task68_66_bm3_tw8_best.csv",
        [
            WORKSPACE_ROOT / "runs/bm3_tw8_le55b337/bm3_tw8_le55b337_best.csv",
            WORKSPACE_ROOT / "runs/bm3_tw8_60b137/bm3_tw8_60b137_best.csv",
        ],
    ),
    ("pool_11_task65_tw8_indmix428.csv", [WORKSPACE_ROOT / "runs/kaggle_tw8_indmix428/tw8_indmix428_best.csv"]),
    ("pool_12_tw7_indmix474.csv", [WORKSPACE_ROOT / "runs/kaggle_tw7_indmix474/tw7_indmix474_best.csv"]),
    (
        "pool_13_wave10_12_rolling_gpusynth.csv",
        [
            WORKSPACE_ROOT / "runs/bm_v4_lean_unseen46_60b/pool_rolling_synth_337.csv",
            WORKSPACE_ROOT / "runs/gpu_synth/ind_le55b/ind_le55b_best.csv",
            WORKSPACE_ROOT / "runs/kaggle_gpu_synth_mix/mix_le55b_best.csv",
            WORKSPACE_ROOT / "runs/kaggle_gpu_synth_v2_60b/im137_v2_60b_best.csv",
        ],
    ),
    (
        "pool_14_bmitm_v3_cpsat_tw5.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_bmitm_v3/im474_bmitm_v3_60s_best.csv",
            WORKSPACE_ROOT / "runs/kaggle_cpsat_wave10/im414_cpsat_tw5_best.csv",
            WORKSPACE_ROOT / "runs/kaggle_triwalk_v5/scored1000_tw5_60s_raw.csv",
        ],
    ),
]

WORKER_RUNNER_SRC = r'''#!/usr/bin/env python3
"""Remote Kaggle 4-core CPU worker for TASK-92: Decoupled CPU Triwalk v9 Cascade
Sweep on 230 zero-overlap puzzles (46/shard: 6 A1 + 14 A2 + 26 B).

Stage 0: Compile cpp/triwalk_v9 remotely with strict flags:
  g++ -O3 -std=c++20 -march=native -fopenmp -pthread -Wall -Wextra -Wpedantic -Werror
Stage 1: Three stratum-specific Triwalk v9 passes (4 threads, fresh seed=20269200+shard):
  - stratum_a1_sm30      ( 6/shard, 300s/p, pools_a [15]): --no-17d --no-move18
  - stratum_a2_sm70      (14/shard, 220s/p, pools_a [15]): --no-17d --no-move18
  - stratum_b_46_60b130  (26/shard, 210s/p, pools_b [14]): --no-17d --no-17e --no-move18 --no-hub-insert --no-mitm3 --no-internal-lll --no-midtree-rr --soft-reg-cap 52
Stage 2: Strict per-puzzle verification & monotone min vs init_139228.csv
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

BASE_SEED = 20269200
PASS_CONFIGS = [
    (
        "stratum_a1_sm30",
        300,
        BASE_SEED,
        "pools_a",
        ["--no-17d", "--no-move18"],
    ),
    (
        "stratum_a2_sm70",
        220,
        BASE_SEED,
        "pools_a",
        ["--no-17d", "--no-move18"],
    ),
    (
        "stratum_b_46_60b130",
        210,
        BASE_SEED,
        "pools_b",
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
        print("Usage: v9_decoupled230_worker.py <shard_spec.json>", file=sys.stderr)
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

    warmstart_csv = work_dir / "warmstart/init_139228.csv"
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
    # Stage 1: Stratified Triwalk v9 passes (A1: 300s, A2: 220s, B: 210s)
    # =========================================================================
    s1_cand: dict[str, str] = {}
    s1_pass_summaries: dict[str, dict] = {}
    s1_pass_timing: dict[str, dict] = {}
    s1_rc_all = 0
    pools_used: dict[str, list[str]] = {}

    for pass_name, sec_per_p, base_seed, pool_subdir, extra_flags in PASS_CONFIGS:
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

        pool_files = sorted((work_dir / pool_subdir).glob("pool_*.csv"))
        if not pool_files:
            raise FileNotFoundError(f"No pool_*.csv found under {work_dir / pool_subdir}")
        pools_used[pass_name] = [p.name for p in pool_files]
        pool_csvs_arg = ",".join(str(p) for p in pool_files)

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
    # Stage 2: Strict verification & monotone min vs init_139228.csv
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


def detect_changes(
    init_csv: Path,
    best_csv: Path,
    puzzles: dict,
    tag_prefix: str,
    allowed_ids: set[str] | None = None,
) -> Dict[str, dict]:
    """Return {pid: {'delta': int, 'kind': 'imp'|'pk', 'tag': str, ...}}
    for puzzles strictly improved or lower-peak tied."""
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
    for dst_name, src_list in pool_specs:
        merged: Dict[str, str] = {}
        merged_len: Dict[str, int] = {}
        used_sources = []
        for sp in src_list:
            if not sp.is_file():
                print(f"[POOL WARN] missing optional source skipped: {sp}", flush=True)
                continue
            used_sources.append(str(sp.relative_to(WORKSPACE_ROOT)))
            m = _load_csv_filtered(sp, allowed=allowed_ids)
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
        out_p = out_dir / dst_name
        _write_csv_map(out_p, rows)
        diff_from_init = sum(1 for pid, prog in rows if prog != init_map[pid])
        summaries.append({
            "file": dst_name,
            "sources": used_sources,
            "rows": len(rows),
            "diff_from_init": diff_from_init,
            "bytes": out_p.stat().st_size,
        })
    return summaries


def build_item(
    pid: str,
    stratum: str,
    sub_tier: str,
    pass_key: str,
    tags: List[str],
    puzzles: dict,
    meta: dict,
    init_map: Dict[str, str],
) -> dict:
    pz = puzzles[pid]
    vr = verify_program(pz, init_map[pid], program_json=init_map[pid], compute_diagnostics=True)
    if not vr.valid:
        raise RuntimeError(f"Invalid warmstart on {pid}: {vr.error}")
    bits = max(pz.targets).bit_length()
    ceil_ratio = max(pz.targets) / float(pz.value_limit)
    nt = len(set(pz.targets))
    return {
        "id": pid,
        "stratum": stratum,
        "sub_tier": sub_tier,
        "pass_key": pass_key,
        "prior_tags": tags,
        "family": meta[pid]["predicted_family"],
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

    # 1. Freeze verified store head -> runs/kaggle_v9_decoupled230/init_139228.csv
    if not INIT_SRC.is_file():
        raise FileNotFoundError(f"Missing store head CSV: {INIT_SRC}")
    shutil.copy2(INIT_SRC, INIT_DST)
    init_map = _load_csv_filtered(INIT_DST)
    assert len(init_map) == 1000, f"Expected 1000 scored rows, got {len(init_map)}"
    total_1000 = sum(len(json.loads(p)) for p in init_map.values())
    assert total_1000 == EXPECTED_HEAD_OPS, f"Expected {EXPECTED_HEAD_OPS} store head ops, got {total_1000}"

    puzzles = load_puzzles(WORKSPACE_ROOT / "data/puzzles.csv")
    meta = json.loads(META_PATH.read_text(encoding="utf-8"))["puzzles"]

    # Compute EXACT 26 TASK-90-evolved IDs AND all 140 40-45b ind+mix IDs (TASK-91 GPU cohort)
    t90_changes = detect_changes(TASK90_INIT_CSV, TASK90_BEST_CSV, puzzles, "t90")
    t90_evolved_ids = set(t90_changes.keys())
    assert len(t90_evolved_ids) == 26, f"Expected 26 TASK-90 evolved IDs, got {len(t90_evolved_ids)}"

    im_40_45b_ids = {
        pid for pid, pz in puzzles.items()
        if meta[pid]["predicted_family"] in ("independent", "mixed")
        and 40 <= max(pz.targets).bit_length() <= 45
    }
    assert len(im_40_45b_ids) == 140, f"Expected 140 40-45b ind+mix IDs, got {len(im_40_45b_ids)}"
    forbidden_task91_ids = t90_evolved_ids | im_40_45b_ids

    # -------------------------------------------------------------------------
    # Stratum A1: ALL 30 TASK-89-evolved shared + multiplicative puzzles (300s/p, Pass-5)
    # -------------------------------------------------------------------------
    sm_ids = {pid for pid in puzzles if meta[pid]["predicted_family"] in ("shared", "multiplicative")}
    t89_sm_changes = detect_changes(TASK89_INIT_CSV, TASK89_BEST_CSV, puzzles, "t89", allowed_ids=sm_ids)
    assert len(t89_sm_changes) == 30, f"Expected 30 TASK-89 evolved SM puzzles, got {len(t89_sm_changes)}"
    t89_sm_ids = set(t89_sm_changes.keys())

    stratum_a1_items: List[dict] = []
    for pid in sorted(t89_sm_ids):
        ch = t89_sm_changes[pid]
        sub_tier = "t89_p5_improved" if ch["kind"] == "imp" else "t89_p5_lower_peak"
        stratum_a1_items.append(
            build_item(pid, "stratum_a_sm100", sub_tier, "stratum_a1_sm30", [ch["tag"]], puzzles, meta, init_map)
        )
    assert len(stratum_a1_items) == 30

    # -------------------------------------------------------------------------
    # Stratum A2: 70 next-highest-priority shared + mult (35 shared + 35 mult, 220s/p)
    #   Prioritize TASK-87 / TASK-85 evolved NOT in A1, then highest current ops.
    # -------------------------------------------------------------------------
    t87_sm_changes = detect_changes(TASK87_INIT_CSV, TASK87_BEST_CSV, puzzles, "t87", allowed_ids=sm_ids - t89_sm_ids)
    t85_sm_changes = detect_changes(TASK85_INIT_CSV, TASK85_BEST_CSV, puzzles, "t85", allowed_ids=sm_ids - t89_sm_ids)

    def pick_a2_family(fam: str, k: int) -> List[dict]:
        cand = [pid for pid in (sm_ids - t89_sm_ids) if meta[pid]["predicted_family"] == fam]
        def sort_key(pid: str):
            in_t87 = pid in t87_sm_changes
            in_t85 = pid in t85_sm_changes
            if in_t87:
                tier = 0 if t87_sm_changes[pid]["kind"] == "imp" else 1
            elif in_t85:
                tier = 2 if t85_sm_changes[pid]["kind"] == "imp" else 3
            else:
                tier = 4
            return (tier, -len(json.loads(init_map[pid])), pid)
        cand.sort(key=sort_key)
        chosen = cand[:k]
        out_items = []
        for pid in chosen:
            tags = []
            if pid in t87_sm_changes:
                tags.append(t87_sm_changes[pid]["tag"])
            if pid in t85_sm_changes:
                tags.append(t85_sm_changes[pid]["tag"])
            if pid in t87_sm_changes:
                sub_tier = "t87_evolved_fill"
            elif pid in t85_sm_changes:
                sub_tier = "t85_evolved_fill"
            else:
                sub_tier = "top_ops_sm_fill"
            out_items.append(
                build_item(pid, "stratum_a_sm100", sub_tier, "stratum_a2_sm70", tags, puzzles, meta, init_map)
            )
        return out_items

    stratum_a2_items = pick_a2_family("shared", 35) + pick_a2_family("multiplicative", 35)
    assert len(stratum_a2_items) == 70

    # -------------------------------------------------------------------------
    # Stratum B: 130 46-60b ind+mix puzzles (210s/p), STRICTLY EXCLUDING t90_evolved_ids!
    #   1) ALL TASK-88-evolved 46-60b NOT in t90_evolved_ids (0s prior TW9!)
    #   2) ALL TASK-89-evolved 56-60b NOT in t90_evolved_ids
    #   3) Fill up to 130 from highest-ops remaining 46-55b ind+mix (then 56-60b if needed)
    # -------------------------------------------------------------------------
    im_46_60_avail = {
        pid for pid, pz in puzzles.items()
        if meta[pid]["predicted_family"] in ("independent", "mixed")
        and 46 <= max(pz.targets).bit_length() <= 60
        and pid not in t90_evolved_ids
    }
    t88_changes = detect_changes(TASK88_INIT_CSV, TASK88_BEST_CSV, puzzles, "t88", allowed_ids=im_46_60_avail)
    t89_56_60_avail = {
        pid for pid in im_46_60_avail if 56 <= max(puzzles[pid].targets).bit_length() <= 60
    }
    t89_56_60_changes = detect_changes(TASK89_INIT_CSV, TASK89_BEST_CSV, puzzles, "t89", allowed_ids=t89_56_60_avail)

    t88_ids = sorted(
        t88_changes.keys(),
        key=lambda pid: (t88_changes[pid]["delta"], -len(json.loads(init_map[pid])), pid),
    )
    t89_b_ids = sorted(
        [pid for pid in t89_56_60_changes.keys() if pid not in t88_changes],
        key=lambda pid: (t89_56_60_changes[pid]["delta"], -len(json.loads(init_map[pid])), pid),
    )
    assert len(t88_ids) == 26, f"Expected 26 non-T90 TASK-88-evolved IDs, got {len(t88_ids)}"
    assert len(t89_b_ids) == 7, f"Expected 7 non-T90 TASK-89-evolved 56-60b IDs, got {len(t89_b_ids)}"

    used_b = set(t88_ids) | set(t89_b_ids)
    rem_46_55 = sorted(
        [
            pid for pid in im_46_60_avail
            if pid not in used_b and 46 <= max(puzzles[pid].targets).bit_length() <= 55
        ],
        key=lambda pid: (-len(json.loads(init_map[pid])), -max(puzzles[pid].targets).bit_length(), pid),
    )
    rem_56_60 = sorted(
        [
            pid for pid in im_46_60_avail
            if pid not in used_b and 56 <= max(puzzles[pid].targets).bit_length() <= 60
        ],
        key=lambda pid: (-len(json.loads(init_map[pid])), -max(puzzles[pid].targets).bit_length(), pid),
    )
    need_b = 130 - len(used_b)
    fill_b_ids = (rem_46_55 + rem_56_60)[:need_b]
    assert len(fill_b_ids) == need_b == 97

    stratum_b_items: List[dict] = []
    for pid in t88_ids:
        ch = t88_changes[pid]
        bb = classify_bit_band(max(puzzles[pid].targets).bit_length())
        sub_tier = f"t88_bm5_0s_tw9_{bb.replace('-', '_')}"
        stratum_b_items.append(
            build_item(pid, "stratum_b_46_60b130", sub_tier, "stratum_b_46_60b130", [ch["tag"]], puzzles, meta, init_map)
        )
    for pid in t89_b_ids:
        ch = t89_56_60_changes[pid]
        stratum_b_items.append(
            build_item(pid, "stratum_b_46_60b130", "t89_evolved_56_60b", "stratum_b_46_60b130", [ch["tag"]], puzzles, meta, init_map)
        )
    for pid in fill_b_ids:
        bb = classify_bit_band(max(puzzles[pid].targets).bit_length())
        sub_tier = f"top_ops_fill_{bb.replace('-', '_')}"
        stratum_b_items.append(
            build_item(pid, "stratum_b_46_60b130", sub_tier, "stratum_b_46_60b130", [], puzzles, meta, init_map)
        )
    assert len(stratum_b_items) == 130

    items = stratum_a1_items + stratum_a2_items + stratum_b_items
    assert len(items) == 230, f"Expected 230 total puzzles, got {len(items)}"
    target_set = {x["id"] for x in items}
    assert len(target_set) == 230, "Duplicate puzzle IDs across strata!"

    # HARD ZERO-OVERLAP ASSERTIONS WITH TASK-91 (26 TASK-90-evolved + 140 40-45b ind+mix)
    overlap_t90 = target_set & t90_evolved_ids
    overlap_40_45 = target_set & im_40_45b_ids
    overlap_all = target_set & forbidden_task91_ids
    assert len(overlap_t90) == 0, f"ZERO-OVERLAP VIOLATION with TASK-90 evolved: {sorted(overlap_t90)}"
    assert len(overlap_40_45) == 0, f"ZERO-OVERLAP VIOLATION with 40-45b ind+mix: {sorted(overlap_40_45)}"
    assert len(overlap_all) == 0

    # 2. Snake-balance per pass across 5 shards (exact 46/shard: 6 A1 + 14 A2 + 26 B)
    buckets: List[List[dict]] = [[] for _ in range(NUM_SHARDS)]
    for pass_key in PASS_ORDER:
        sub = [x for x in items if x["pass_key"] == pass_key]
        sub.sort(
            key=lambda x: (x["init_len"], x["bits"], x["ops_per_target"], x["id"]),
            reverse=True,
        )
        for idx, it in enumerate(sub):
            cycle = idx // NUM_SHARDS
            pos = idx % NUM_SHARDS
            si = pos if (cycle % 2 == 0) else (NUM_SHARDS - 1 - pos)
            buckets[si].append(it)

    assert all(len(b) == 46 for b in buckets), f"Unbalanced shard counts: {[len(b) for b in buckets]}"
    for si, b in enumerate(buckets):
        pc = Counter(x["pass_key"] for x in b)
        assert pc["stratum_a1_sm30"] == 6 and pc["stratum_a2_sm70"] == 14 and pc["stratum_b_46_60b130"] == 26, (
            f"Shard {si} pass imbalance: {pc}"
        )

    # 3. Curate & strictly verify stratum-specific Memetic parent pools
    ids_a = {x["id"] for x in (stratum_a1_items + stratum_a2_items)}
    ids_b = {x["id"] for x in stratum_b_items}
    pools_a_summary = curate_pools(POOL_SPECS_A, RUN_DIR / "pools_a", ids_a, puzzles, init_map)
    pools_b_summary = curate_pools(POOL_SPECS_B, RUN_DIR / "pools_b", ids_b, puzzles, init_map)
    assert len(pools_a_summary) == 15, f"Expected 15 Stratum A pools, got {len(pools_a_summary)}"
    assert len(pools_b_summary) == 14, f"Expected 14 Stratum B pools, got {len(pools_b_summary)}"

    # 4. Write shard files & metadata
    shard_summaries = []
    for si, b_items in enumerate(buckets):
        b_items.sort(key=lambda x: (PASS_ORDER.index(x["pass_key"]), -x["init_len"], x["id"]))
        pids = [x["id"] for x in b_items]
        (shards_dir / f"shard_{si:02d}_items.json").write_text(
            json.dumps(b_items, indent=2) + "\n", encoding="utf-8",
        )
        (shards_dir / f"shard_{si:02d}_ids.txt").write_text("\n".join(pids) + "\n", encoding="utf-8")
        pc = Counter(x["pass_key"] for x in b_items)
        est_s1_wall = sum(((pc[pk] + 3) // 4) * PASS_SEC[pk] for pk in PASS_ORDER)
        shard_summaries.append({
            "shard_index": si,
            "seed": BASE_SEED + si,
            "count": len(b_items),
            "passes": {pk: pc[pk] for pk in PASS_ORDER},
            "waves": sum((pc[pk] + 3) // 4 for pk in PASS_ORDER),
            "init_ops": sum(x["init_len"] for x in b_items),
            "init_pk48": sum(1 for x in b_items if x["pk48"]),
            "est_s1_wall_sec": est_s1_wall,
            "est_total_wall_min": round((est_s1_wall + 100) / 60.0, 1),
            "puzzle_ids": pids,
        })

    (RUN_DIR / "decoupled230_meta.json").write_text(json.dumps(items, indent=2) + "\n", encoding="utf-8")
    (RUN_DIR / "excluded_task91_ids.json").write_text(
        json.dumps(
            {
                "task90_evolved_26": sorted(t90_evolved_ids),
                "im_40_45b_140": sorted(im_40_45b_ids),
                "overlap_with_cohort230": 0,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    # 5. Build clean-room dataset snapshot (NO competition data/puzzles.csv — mounted via competition_sources)
    if SNAP_DIR.exists():
        shutil.rmtree(SNAP_DIR)
    for sub in ("cpp/include", "cpp/scheduler", "cpp/triwalk_v9", "src", "warmstart", "pools_a", "pools_b", "shards"):
        (SNAP_DIR / sub).mkdir(parents=True, exist_ok=True)

    shutil.copy2(WORKSPACE_ROOT / "cpp/include/verifier.hpp", SNAP_DIR / "cpp/include/verifier.hpp")
    shutil.copy2(WORKSPACE_ROOT / "cpp/scheduler/reg_sched.hpp", SNAP_DIR / "cpp/scheduler/reg_sched.hpp")

    tw9_src = WORKSPACE_ROOT / "cpp/triwalk_v9"
    for p in sorted(tw9_src.iterdir()):
        if p.is_file() and (p.name == "Makefile" or (p.suffix in (".hpp", ".cpp") and p.name != "test_triwalk.cpp")):
            shutil.copy2(p, SNAP_DIR / "cpp/triwalk_v9" / p.name)

    for fname in ("__init__.py", "verifier.py"):
        shutil.copy2(WORKSPACE_ROOT / "src" / fname, SNAP_DIR / "src" / fname)

    _write_csv_map(SNAP_DIR / "warmstart/init_139228.csv", [(pid, init_map[pid]) for pid in sorted(target_set)])
    for psub in ("pools_a", "pools_b"):
        for pf in sorted((RUN_DIR / psub).glob("pool_*.csv")):
            shutil.copy2(pf, SNAP_DIR / psub / pf.name)
    for sf in sorted(shards_dir.glob("shard_*")):
        shutil.copy2(sf, SNAP_DIR / "shards" / sf.name)

    runner_path = SNAP_DIR / "v9_decoupled230_worker.py"
    runner_path.write_text(WORKER_RUNNER_SRC, encoding="utf-8")
    runner_path.chmod(0o755)

    return {
        "init_1000_ops": total_1000,
        "cohort_ops": sum(x["init_len"] for x in items),
        "verified_disjoint_task90_evolved_count": len(t90_evolved_ids),
        "verified_disjoint_im_40_45b_count": len(im_40_45b_ids),
        "passes": dict(Counter(x["pass_key"] for x in items)),
        "strata": dict(Counter(x["stratum"] for x in items)),
        "sub_tiers": dict(Counter(x["sub_tier"] for x in items)),
        "families": dict(Counter(x["family"] for x in items)),
        "pass_families": dict(Counter(f"{x['pass_key']}:{x['family']}" for x in items)),
        "stratum_bit_bands": dict(Counter(f"{x['stratum']}:{x['bit_band']}" for x in items)),
        "pools": {
            "pools_a": pools_a_summary,
            "pools_b": pools_b_summary,
        },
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
        f"[STAGE] 230p verified (init_1000={info['init_1000_ops']:,}, cohort_ops={info['cohort_ops']:,}, "
        f"disjoint_t90={info['verified_disjoint_task90_evolved_count']}p [0 overlap], "
        f"disjoint_40_45b={info['verified_disjoint_im_40_45b_count']}p [0 overlap])\n"
        f"  passes={info['passes']}\n"
        f"  pass_families={info['pass_families']}\n"
        f"  stratum_bit_bands={info['stratum_bit_bands']}\n"
        f"  sub_tiers={info['sub_tiers']}",
        flush=True,
    )
    for psub, plist in info["pools"].items():
        print(f"  Enriched {psub} ({len(plist)} parents):")
        for p in plist:
            print(
                f"    {p['file']:44s}: rows={p['rows']:3d} diff_from_init={p['diff_from_init']:3d} ({p['bytes']/1e3:6.1f} KB)",
                flush=True,
            )
    for ss in info["shards"]:
        print(
            f"  shard_{ss['shard_index']:02d}: n={ss['count']:2d} waves={ss['waves']} passes={ss['passes']} "
            f"ops={ss['init_ops']:,} pk48={ss['init_pk48']} "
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
                "pools_a",
                "pools_b",
                "shards",
                "v9_decoupled230_worker.py",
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
                "TASK-92: Decoupled CPU Triwalk v9 cascade sweep on 230 zero-overlap puzzles "
                "(30 TASK-89-evolved SM @300s + 70 next-priority SM @220s + 130 non-TASK-91 46-60b ind+mix @210s) "
                "vs 139,228 store head"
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
            "run_cmd": "python3 /tmp/santa_work/v9_decoupled230_worker.py {shard_spec}",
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
        "verified_disjoint_task90_evolved_count": info["verified_disjoint_task90_evolved_count"],
        "verified_disjoint_im_40_45b_count": info["verified_disjoint_im_40_45b_count"],
        "passes": info["passes"],
        "strata": info["strata"],
        "sub_tiers": info["sub_tiers"],
        "families": info["families"],
        "pass_families": info["pass_families"],
        "stratum_bit_bands": info["stratum_bit_bands"],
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
