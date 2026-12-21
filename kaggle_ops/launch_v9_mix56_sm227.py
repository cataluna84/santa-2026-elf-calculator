#!/usr/bin/env python3
"""TASK-83: Long-budget Triwalk v9 CPU sweep on 300 zero-overlap puzzles:
  - Stratum A (73 puzzles): ALL scored 56-60b mixed puzzles NOT in TASK-82
  - Stratum B (227 puzzles): ALL 121 TASK-79 improved/peak-reduced shared+mult puzzles
    + top-106 highest-ops remaining shared+mult puzzles (139 shared + 88 multiplicative)

Stages 5 balanced shards (60 puzzles/shard, continuous snake-balanced across strata and
families so every shard runs 14-15 mix56 + 27-28 shared + 17-18 multiplicative = 16 exact
4-thread waves = ~56 min solver + ~1.5 min build), curates stratum-specific 12-parent
enriched pools (pools_a/ for Stratum A, pools_b/ for Stratum B), pushes strictly PRIVATE
Kaggle dataset cataluna84/santa-2026-v9-mix56-sm227, and launches 5 strictly PRIVATE
4-core CPU kernels cataluna84/santa-2026-v9-mix56-sm227-shard-00..04
(enable_gpu=False, 0.000h GPU quota, enable_tpu=False, enable_internet=False,
server-verified is_private=True).

Solver: clean-room cpp/triwalk_v9 compiled remotely with strict
  g++ -O3 -std=c++20 -march=native -fopenmp -pthread -Wall -Wextra -Wpedantic -Werror
Stratum-specific GO configs (210s/p on all 300 puzzles):
  - mix56 (Stratum A, 56-60b mixed):
      --no-17d --no-17e --no-move18 --no-hub-insert --no-mitm3 --no-internal-lll --no-midtree-rr
      (Move 17F ON, Move 19 soft-reg-cap 52 ON, Move 11 Memetic ON, 12 enriched pools_a)
  - shared (Stratum B shared):
      --no-17d --no-move18
      (Move 17E/17F + Moves 14-16 + hub_insert + Move 11 Memetic + Move 19 ON, 12 pools_b)
  - multiplicative (Stratum B multiplicative):
      --no-17d
      (Move 17E/17F + Moves 14-16 + Move 18 + hub_insert + Move 11 Memetic + Move 19 ON, 12 pools_b)
Fresh per-shard seeds:
  - mix56: 20268300 + shard_idx
  - shared: 20268310 + shard_idx
  - multiplicative: 20268320 + shard_idx
Warm-start: exact frozen snapshot of submissions/cleanroom_wave8_current.csv
  (1,000 rows / 139,653 ops) as runs/kaggle_v9_mix56_sm227/init_139653.csv.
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

DATASET_SLUG = "santa-2026-v9-mix56-sm227"
DATASET_TITLE = "Santa 2026 V9 Mix56 Sm227"
KERNEL_PREFIX = "santa-2026-v9-mix56-sm227-shard"
BATCH_ID = "v9_mix56_sm227"
NUM_SHARDS = 5
SECONDS_PER_PUZZLE = 210

PASS_ORDER = ("mix56", "shared", "multiplicative")
PASS_SEC = {"mix56": SECONDS_PER_PUZZLE, "shared": SECONDS_PER_PUZZLE, "multiplicative": SECONDS_PER_PUZZLE}
PASS_SEEDS = {"mix56": 20268300, "shared": 20268310, "multiplicative": 20268320}
PASS_FLAGS = {
    "mix56": [
        "--no-17d",
        "--no-17e",
        "--no-move18",
        "--no-hub-insert",
        "--no-mitm3",
        "--no-internal-lll",
        "--no-midtree-rr",
    ],
    "shared": ["--no-17d", "--no-move18"],
    "multiplicative": ["--no-17d"],
}

RUN_DIR = WORKSPACE_ROOT / "runs/kaggle_v9_mix56_sm227"
SNAP_DIR = WORKSPACE_ROOT / "kaggle_ops/staging/v9_mix56_sm227_snapshot"
GEN_DIR = DEFAULT_GENERATED_DIR / BATCH_ID
INIT_SRC = WORKSPACE_ROOT / "submissions/cleanroom_wave8_current.csv"
INIT_DST = RUN_DIR / "init_frozen.csv"
META_PATH = WORKSPACE_ROOT / "benchmarks/scored_metadata.json"
TASK82_COHORT_PATH = WORKSPACE_ROOT / "runs/kaggle_cold_basin_scale50/scale50_cohort.json"
TASK79_INIT_CSV = WORKSPACE_ROOT / "runs/kaggle_v9_sm510/init_139940.csv"
TASK79_BEST_CSV = WORKSPACE_ROOT / "runs/kaggle_v9_sm510/v9_sm510_best.csv"

EXPECTED_HEAD_OPS = 139653

# 12 enriched diverse parent pools for Stratum A (73 56-60b mixed puzzles)
POOL_SPECS_A: List[tuple[str, List[Path]]] = [
    ("pool_01_init_frozen.csv", [INIT_DST]),
    (
        "pool_02_task80_pilot20_cold.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_cold_basin_v2_bm4_v9_pilot20/pulled/shard_00/pilot20_c0_star.csv",
            WORKSPACE_ROOT / "runs/kaggle_cold_basin_v2_bm4_v9_pilot20/pulled/shard_00/pilot20_c1_star.csv",
            WORKSPACE_ROOT / "runs/kaggle_cold_basin_v2_bm4_v9_pilot20/pulled/shard_00/pilot20_best_cold.csv",
            WORKSPACE_ROOT / "runs/kaggle_cold_basin_v2_bm4_v9_pilot20/pulled/shard_00/pilot20_c2.csv",
        ],
    ),
    (
        "pool_03_task78_bm4_v9_pk46.csv",
        [
            WORKSPACE_ROOT / "runs/bm4_v9_flywheel_pk46/bm4_v9_flywheel_pk46_bm4_lean.csv",
            WORKSPACE_ROOT / "runs/bm4_v9_flywheel_pk46/bm4_v9_flywheel_pk46_best.csv",
        ],
    ),
    ("pool_04_task76_v9_indmix474_raw.csv", [WORKSPACE_ROOT / "runs/kaggle_v9_indmix474/v9_indmix474_raw.csv"]),
    (
        "pool_05_task75_bm4_unseen46_60b.csv",
        [
            WORKSPACE_ROOT / "runs/bm_v4_lean_unseen46_60b/bm_v4_lean_unseen46_60b_bm4_lean.csv",
            WORKSPACE_ROOT / "runs/bm_v4_lean_unseen46_60b/bm_v4_lean_unseen46_60b_best.csv",
        ],
    ),
    (
        "pool_06_task74_bm4_pk46.csv",
        [
            WORKSPACE_ROOT / "runs/bm_v4_lean_pk46/bm_v4_lean_pk46_bm4_lean.csv",
            WORKSPACE_ROOT / "runs/bm_v4_lean_pk46/bm_v4_lean_pk46_best.csv",
        ],
    ),
    ("pool_07_task66_bm3_60b137_bm3.csv", [WORKSPACE_ROOT / "runs/bm3_tw8_60b137/bm3_tw8_60b137_bm3.csv"]),
    ("pool_08_task66_bm3_tw8_60b137_best.csv", [WORKSPACE_ROOT / "runs/bm3_tw8_60b137/bm3_tw8_60b137_best.csv"]),
    ("pool_09_task65_tw8_indmix428.csv", [WORKSPACE_ROOT / "runs/kaggle_tw8_indmix428/tw8_indmix428_best.csv"]),
    ("pool_10_wave11_gpu_synth_v2_60b_cold.csv", [WORKSPACE_ROOT / "runs/kaggle_gpu_synth_v2_60b/im137_v2_60b_cold_all.csv"]),
    ("pool_11_wave11_gpu_synth_v2_60b_best.csv", [WORKSPACE_ROOT / "runs/kaggle_gpu_synth_v2_60b/im137_v2_60b_best.csv"]),
    (
        "pool_12_bmitm_v3_cpsat_struct.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_bmitm_v3/im474_bmitm_v3_60s_best.csv",
            WORKSPACE_ROOT / "runs/kaggle_cpsat_wave10/im414_cpsat_tw5_best.csv",
            WORKSPACE_ROOT / "runs/struct_v5/smm742_v5_best.csv",
        ],
    ),
]

# 12 enriched diverse parent pools for Stratum B (227 shared + multiplicative puzzles)
POOL_SPECS_B: List[tuple[str, List[Path]]] = [
    ("pool_01_init_frozen.csv", [INIT_DST]),
    (
        "pool_02_task79_v9_sm510.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_v9_sm510/v9_sm510_raw.csv",
            WORKSPACE_ROOT / "runs/kaggle_v9_sm510/v9_sm510_best.csv",
        ],
    ),
    ("pool_03_task67_tw8_sm510_best.csv", [WORKSPACE_ROOT / "runs/kaggle_tw8_sm510/tw8_sm510_best.csv"]),
    ("pool_04_task67_tw8_sm510_raw.csv", [WORKSPACE_ROOT / "runs/kaggle_tw8_sm510/tw8_sm510_raw.csv"]),
    ("pool_05_tw6_sm510_best.csv", [WORKSPACE_ROOT / "runs/kaggle_triwalk_v6_sm510/sm510_tw6_best.csv"]),
    ("pool_06_tw6_sm510_raw.csv", [WORKSPACE_ROOT / "runs/kaggle_triwalk_v6_sm510/sm510_tw6_raw.csv"]),
    ("pool_07_struct_v5_best.csv", [WORKSPACE_ROOT / "runs/struct_v5/smm742_v5_best.csv"]),
    ("pool_08_struct_v5_cold.csv", [WORKSPACE_ROOT / "runs/struct_v5/smm742_v5_cold.csv"]),
    ("pool_09_struct_v4_best.csv", [WORKSPACE_ROOT / "runs/struct_v4/sm510_v4_best.csv"]),
    ("pool_10_bmitm_v3_sm510.csv", [WORKSPACE_ROOT / "runs/bilinear_mitm_v3/sm510/sm510_bmitm_v3_15s_best.csv"]),
    (
        "pool_11_cpsat_w9_w11.csv",
        [
            WORKSPACE_ROOT / "runs/cpsat_wave9/sm510_cpsat_raw.csv",
            WORKSPACE_ROOT / "runs/kaggle_cpsat_wave11/w11_250_best.csv",
        ],
    ),
    (
        "pool_12_tw5_struct_v3_h2h.csv",
        [
            WORKSPACE_ROOT / "runs/triwalk_v9_h2h60/triwalk_v9_h2h60_best.csv",
            WORKSPACE_ROOT / "runs/kaggle_triwalk_v5/scored1000_tw5_60s_raw.csv",
            WORKSPACE_ROOT / "runs/struct_solver/scored_v3_742_final.csv",
        ],
    ),
]

WORKER_RUNNER_SRC = r'''#!/usr/bin/env python3
"""Remote Kaggle 4-core CPU worker for TASK-83: Long-budget Triwalk v9 sweep (210s/p)
on 300 zero-overlap puzzles (73 non-TASK-82 56-60b mixed + 227 top shared+multiplicative).

Stage 0: Compile cpp/triwalk_v9 remotely with strict flags:
  g++ -O3 -std=c++20 -march=native -fopenmp -pthread -Wall -Wextra -Wpedantic -Werror
Stage 1: Stratum- and family-stratified Triwalk v9 passes (4 threads, 210s/p, 12 pools each):
  - mix56 (56-60b mixed):          --no-17d --no-17e --no-move18 --no-hub-insert --no-mitm3 --no-internal-lll --no-midtree-rr, seed=20268300+shard, pools_a/
  - shared (Stratum B shared):     --no-17d --no-move18, seed=20268310+shard, pools_b/
  - multiplicative (Stratum B):    --no-17d, seed=20268320+shard, pools_b/
Stage 2: Strict per-puzzle verification & monotone min vs init_139653.csv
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

PASS_CONFIGS = [
    (
        "mix56",
        210,
        20268300,
        "pools_a",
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
    ("shared", 210, 20268310, "pools_b", ["--no-17d", "--no-move18"]),
    ("multiplicative", 210, 20268320, "pools_b", ["--no-17d"]),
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
        print("Usage: v9_mix56_sm227_worker.py <shard_spec.json>", file=sys.stderr)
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

    warmstart_csv = work_dir / "warmstart/init_frozen.csv"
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
    # Stage 1: Stratum- & family-stratified long-budget Triwalk v9 sweep (210s/p)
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
        # Order longest/hardest first for balanced OpenMP dynamic scheduling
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
        pass_timeout = max(1800, expected_wall * 2 + 900)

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
        ] + extra_flags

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
            "flags": extra_flags,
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
    # Stage 2: Strict verification & monotone min vs init_139653.csv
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
        "pools_used": pools_used,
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
        "pass_timing": s1_pass_timing,
        "pass_summaries": s1_pass_summaries,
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


def stage_all() -> dict[str, Any]:
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    pools_a_dir = RUN_DIR / "pools_a"
    pools_b_dir = RUN_DIR / "pools_b"
    shards_dir = RUN_DIR / "shards"
    shards_dir.mkdir(parents=True, exist_ok=True)

    # 1. Freeze verified store head -> runs/kaggle_v9_mix56_sm227/init_139653.csv
    if not INIT_SRC.is_file():
        raise FileNotFoundError(f"Missing store head CSV: {INIT_SRC}")
    shutil.copy2(INIT_SRC, INIT_DST)
    init_map = _load_csv_filtered(INIT_DST)
    assert len(init_map) == 1000, f"Expected 1000 scored rows, got {len(init_map)}"
    total_1000 = sum(len(json.loads(p)) for p in init_map.values())
    assert total_1000 <= EXPECTED_HEAD_OPS, f"Expected <= {EXPECTED_HEAD_OPS} store head ops, got {total_1000}"

    puzzles = load_puzzles(WORKSPACE_ROOT / "data/puzzles.csv")
    meta = json.loads(META_PATH.read_text(encoding="utf-8"))["puzzles"]

    # 2. Load TASK-82 staged 50-puzzle ID list and enforce ZERO overlap
    t82_obj = json.loads(TASK82_COHORT_PATH.read_text(encoding="utf-8"))
    t82_ids = set(t82_obj["all_ids"])
    assert len(t82_ids) == 50, f"Expected 50 TASK-82 IDs, got {len(t82_ids)}"
    t80_ids = set(t82_obj.get("excluded_task80_ids", []))

    # Identify TASK-79 improved or peak-reduced shared+mult puzzles
    t79_init = _load_csv_filtered(TASK79_INIT_CSV)
    t79_best = _load_csv_filtered(TASK79_BEST_CSV)
    t79_imp_ids: set[str] = set()
    t79_tlp_ids: set[str] = set()
    for pid, bprog in t79_best.items():
        vr_i = verify_program(puzzles[pid], t79_init[pid], program_json=t79_init[pid], compute_diagnostics=True)
        vr_b = verify_program(puzzles[pid], bprog, program_json=bprog, compute_diagnostics=True)
        if vr_b.length < vr_i.length:
            t79_imp_ids.add(pid)
        elif vr_b.length == vr_i.length and vr_b.peak_live_regs < vr_i.peak_live_regs:
            t79_tlp_ids.add(pid)
    t79_touched_ids = t79_imp_ids | t79_tlp_ids
    assert len(t79_touched_ids) == 121, f"Expected 121 TASK-79 touched puzzles, got {len(t79_touched_ids)}"

    def make_item(pid: str, stratum: str, pass_key: str, reason: str) -> dict:
        pz = puzzles[pid]
        fam = meta[pid]["predicted_family"]
        bits = max(pz.targets).bit_length()
        vr = verify_program(pz, init_map[pid], program_json=init_map[pid], compute_diagnostics=True)
        if not vr.valid:
            raise RuntimeError(f"Invalid warmstart on {pid}: {vr.error}")
        ceil_ratio = max(pz.targets) / float(pz.value_limit)
        nt = len(set(pz.targets))
        return {
            "id": pid,
            "stratum": stratum,
            "pass_key": pass_key,
            "selection_reason": reason,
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
            "in_task80": pid in t80_ids,
            "t79_improved": pid in t79_imp_ids,
            "t79_lower_peak": pid in t79_tlp_ids,
            "t79_touched": pid in t79_touched_ids,
        }

    # 3. Stratum A: ALL scored 56-60b mixed puzzles NOT in TASK-82 (73 puzzles)
    stratum_a_items: List[dict] = []
    for pid in sorted(puzzles.keys()):
        if meta[pid]["predicted_family"] != "mixed":
            continue
        if max(puzzles[pid].targets).bit_length() < 56:
            continue
        if pid in t82_ids:
            continue
        stratum_a_items.append(make_item(pid, "stratum_a_mix56", "mix56", "all_non_task82_56_60b_mixed"))
    assert len(stratum_a_items) == 73, f"Expected 73 Stratum A puzzles, got {len(stratum_a_items)}"

    # 4. Stratum B: ALL 121 TASK-79 touched + top-ops remaining shared+mult up to 300 total (227 puzzles)
    need_b = 300 - len(stratum_a_items)
    assert need_b == 227
    sm_all_ids = sorted(
        pid for pid in puzzles.keys() if meta[pid]["predicted_family"] in ("shared", "multiplicative")
    )
    assert len(set(sm_all_ids) & t82_ids) == 0, "Unexpected shared+mult overlap with TASK-82"

    # Compute lengths for ranking remaining shared+mult
    sm_len = {pid: len(json.loads(init_map[pid])) for pid in sm_all_ids}
    touched_ordered = sorted(t79_touched_ids, key=lambda p: (-sm_len[p], p))
    rem_ordered = sorted([p for p in sm_all_ids if p not in t79_touched_ids], key=lambda p: (-sm_len[p], p))
    selected_rem = rem_ordered[: need_b - len(touched_ordered)]

    stratum_b_items: List[dict] = []
    for pid in touched_ordered:
        fam = meta[pid]["predicted_family"]
        reason = "task79_improved" if pid in t79_imp_ids else "task79_lower_peak"
        stratum_b_items.append(make_item(pid, "stratum_b_sm", fam, reason))
    for pid in selected_rem:
        fam = meta[pid]["predicted_family"]
        stratum_b_items.append(make_item(pid, "stratum_b_sm", fam, "top_ops_sm"))

    items = stratum_a_items + stratum_b_items
    assert len(items) == 300, f"Expected 300 total puzzles, got {len(items)}"
    target_set = {x["id"] for x in items}
    assert len(target_set) == 300, "Duplicate puzzle IDs in cohort"
    assert len(target_set & t82_ids) == 0, f"OVERLAP WITH TASK-82: {target_set & t82_ids}"

    stratum_a_set = {x["id"] for x in stratum_a_items}
    stratum_b_set = {x["id"] for x in stratum_b_items}
    assert len(stratum_a_set & stratum_b_set) == 0

    # 5. Continuous snake-balance across 5 shards (exact 60/shard, balanced across mix56/shared/mult)
    buckets: List[List[dict]] = [[] for _ in range(NUM_SHARDS)]
    global_idx = 0
    for pass_key in PASS_ORDER:
        sub = [x for x in items if x["pass_key"] == pass_key]
        sub.sort(
            key=lambda x: (
                1 if x["init_peak"] >= 46 else 0,
                1 if x["t79_touched"] else 0,
                x["init_len"],
                x["ops_per_target"],
                x["id"],
            ),
            reverse=True,
        )
        for it in sub:
            cycle = global_idx // NUM_SHARDS
            pos = global_idx % NUM_SHARDS
            si = pos if (cycle % 2 == 0) else (NUM_SHARDS - 1 - pos)
            buckets[si].append(it)
            global_idx += 1

    assert all(len(b) == 60 for b in buckets), f"Unbalanced shard counts: {[len(b) for b in buckets]}"

    # 6. Curate & strictly verify 12 pools for Stratum A and 12 pools for Stratum B
    pools_a_summary = curate_pools(POOL_SPECS_A, pools_a_dir, stratum_a_set, puzzles, init_map)
    pools_b_summary = curate_pools(POOL_SPECS_B, pools_b_dir, stratum_b_set, puzzles, init_map)

    # 7. Write shard files & metadata
    shard_summaries = []
    for si, b_items in enumerate(buckets):
        b_items.sort(key=lambda x: (PASS_ORDER.index(x["pass_key"]), x["id"]))
        pids = [x["id"] for x in b_items]
        (shards_dir / f"shard_{si:02d}_items.json").write_text(
            json.dumps(b_items, indent=2) + "\n", encoding="utf-8",
        )
        (shards_dir / f"shard_{si:02d}_ids.txt").write_text("\n".join(pids) + "\n", encoding="utf-8")
        pc = Counter(x["pass_key"] for x in b_items)
        est_s1_wall = sum(((pc[pk] + 3) // 4) * PASS_SEC[pk] for pk in PASS_ORDER)
        shard_summaries.append({
            "shard_index": si,
            "seeds": {pk: PASS_SEEDS[pk] + si for pk in PASS_ORDER},
            "count": len(b_items),
            "passes": {pk: pc[pk] for pk in PASS_ORDER},
            "init_ops": sum(x["init_len"] for x in b_items),
            "init_pk48": sum(1 for x in b_items if x["pk48"]),
            "est_s1_wall_sec": est_s1_wall,
            "est_total_wall_min": round((est_s1_wall + 100) / 60.0, 1),
            "puzzle_ids": pids,
        })

    (RUN_DIR / "mix56_sm227_meta.json").write_text(json.dumps(items, indent=2) + "\n", encoding="utf-8")

    # 8. Build clean-room dataset snapshot (NO competition data/puzzles.csv — mounted via competition_sources)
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

    _write_csv_map(SNAP_DIR / "warmstart/init_frozen.csv", [(pid, init_map[pid]) for pid in sorted(target_set)])
    for pf in sorted(pools_a_dir.glob("pool_*.csv")):
        shutil.copy2(pf, SNAP_DIR / "pools_a" / pf.name)
    for pf in sorted(pools_b_dir.glob("pool_*.csv")):
        shutil.copy2(pf, SNAP_DIR / "pools_b" / pf.name)
    for sf in sorted(shards_dir.glob("shard_*")):
        shutil.copy2(sf, SNAP_DIR / "shards" / sf.name)

    runner_path = SNAP_DIR / "v9_mix56_sm227_worker.py"
    runner_path.write_text(WORKER_RUNNER_SRC, encoding="utf-8")
    runner_path.chmod(0o755)

    return {
        "init_1000_ops": total_1000,
        "cohort_ops": sum(x["init_len"] for x in items),
        "stratum_a_count": len(stratum_a_items),
        "stratum_a_ops": sum(x["init_len"] for x in stratum_a_items),
        "stratum_b_count": len(stratum_b_items),
        "stratum_b_ops": sum(x["init_len"] for x in stratum_b_items),
        "stratum_b_families": dict(Counter(x["family"] for x in stratum_b_items)),
        "task82_excluded_count": len(t82_ids),
        "task82_overlap_count": len(target_set & t82_ids),
        "pools_a": pools_a_summary,
        "pools_b": pools_b_summary,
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
        f"[STAGE] 300p verified (init_1000={info['init_1000_ops']:,}, cohort_ops={info['cohort_ops']:,}, "
        f"A={info['stratum_a_count']} mix56 [{info['stratum_a_ops']:,}], "
        f"B={info['stratum_b_count']} sm {info['stratum_b_families']} [{info['stratum_b_ops']:,}], "
        f"TASK-82 overlap={info['task82_overlap_count']}/{info['task82_excluded_count']})",
        flush=True,
    )
    print(f"  Stratum A pools ({len(info['pools_a'])}):")
    for p in info["pools_a"]:
        print(
            f"    {p['file']:42s}: rows={p['rows']:3d} diff_from_init={p['diff_from_init']:3d} ({p['bytes']/1e3:6.1f} KB)",
            flush=True,
        )
    print(f"  Stratum B pools ({len(info['pools_b'])}):")
    for p in info["pools_b"]:
        print(
            f"    {p['file']:42s}: rows={p['rows']:3d} diff_from_init={p['diff_from_init']:3d} ({p['bytes']/1e3:6.1f} KB)",
            flush=True,
        )
    for ss in info["shards"]:
        print(
            f"  shard_{ss['shard_index']:02d}: n={ss['count']:2d} passes={ss['passes']} "
            f"ops={ss['init_ops']:,} pk48={ss['init_pk48']} est_wall={ss['est_total_wall_min']}m "
            f"seeds={ss['seeds']}",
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
            includes=["cpp", "src", "warmstart", "pools_a", "pools_b", "shards", "v9_mix56_sm227_worker.py"],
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
            version_notes="TASK-83: Long-budget Triwalk v9 (210s/p, stratum-specific GO configs, 12 enriched pools/stratum) on 300 zero-overlap puzzles (73 non-TASK-82 56-60b mixed + 227 top shared+mult) vs 139,653 store head",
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
            "run_cmd": "python3 /tmp/santa_work/v9_mix56_sm227_worker.py {shard_spec}",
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
        "stratum_a_count": info["stratum_a_count"],
        "stratum_a_ops": info["stratum_a_ops"],
        "stratum_b_count": info["stratum_b_count"],
        "stratum_b_ops": info["stratum_b_ops"],
        "stratum_b_families": info["stratum_b_families"],
        "task82_excluded_count": info["task82_excluded_count"],
        "task82_overlap_count": info["task82_overlap_count"],
        "pass_flags": PASS_FLAGS,
        "pass_sec": PASS_SEC,
        "pass_seeds": PASS_SEEDS,
        "pools_a": info["pools_a"],
        "pools_b": info["pools_b"],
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
