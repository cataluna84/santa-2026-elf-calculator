#!/usr/bin/env python3
"""TASK-79: Long-budget Triwalk v9 sweep on all 510 scored shared (281) + multiplicative
(229) puzzles. Stage 5 balanced shards (102 puzzles each, snake-drafted by init ops),
curate 20 lean diverse parent pools, push strictly PRIVATE Kaggle dataset
cataluna84/santa-2026-v9-sm510, and launch 5 strictly PRIVATE 4-core CPU kernels
cataluna84/santa-2026-v9-sm510-shard-00..04 (enable_gpu=False, 0.000h GPU quota,
enable_internet=False, server-verified is_private=True).

Solver: clean-room cpp/triwalk_v9, long-budget stratum config (TASK-79):
  - Moves 14-16 (mitm3 / internal_lll / midtree_rr) + Move 11 Memetic fully ON
    (TASK-67 TW8 telemetry on this exact stratum: 591 + 570 improves from M14-16 + M11)
  - Move 17E / 17F / Move 19 (soft_reg_cap=52 default) ON (v9 defaults)
  - Move 18 + hub_insert ON (58 + 6 improves on this stratum in TASK-67)
  - --no-17d only (0 hits on this stratum in TASK-67)
  - 165s/puzzle (~1.6x TASK-67's 105s/p; est ~73-76 min wall/shard)
Warm-start: exact frozen snapshot of submissions/cleanroom_wave8_current.csv
(1,000 rows / 139,940 ops) as runs/kaggle_v9_sm510/init_139940.csv.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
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

DATASET_SLUG = "santa-2026-v9-sm510"
DATASET_TITLE = "Santa 2026 Triwalk v9 SM510"
KERNEL_PREFIX = "santa-2026-v9-sm510-shard"
BATCH_ID = "v9_sm510"
NUM_SHARDS = 5
SECONDS_PER_PUZZLE = 165
# v9 shared+mult config: only 17D pruned (0 hits on this stratum in TASK-67);
# 17E/17F/19 + M11/M14/M15/M16 + move18 + hub_insert all ON (v9 defaults).
EXTRA_FLAGS = ["--no-17d"]
BASE_SEED_SHARED = 20267910
BASE_SEED_MULT = 20267920

RUN_DIR = WORKSPACE_ROOT / "runs/kaggle_v9_sm510"
SNAP_DIR = WORKSPACE_ROOT / "kaggle_ops/staging/v9_sm510_snapshot"
GEN_DIR = DEFAULT_GENERATED_DIR / BATCH_ID
INIT_SRC = WORKSPACE_ROOT / "submissions/cleanroom_wave8_current.csv"
INIT_DST = RUN_DIR / "init_139940.csv"
META_PATH = WORKSPACE_ROOT / "benchmarks/scored_metadata.json"

# 19 pools reuse TASK-67's proven TW8 sm510 parent set (already filtered to the 510
# shared+mult targets and strictly verified during TASK-67 staging), plus the v9 H2H
# lineage from TASK-73. pool_01 is rebuilt from the frozen 139,940 head.
TW8_POOLS_DIR = WORKSPACE_ROOT / "runs/kaggle_tw8_sm510/pools"
POOL_SPECS: List[tuple[str, List[Path]]] = [
    ("pool_02_tw6_sm510_best.csv", [WORKSPACE_ROOT / "runs/kaggle_triwalk_v6_sm510/sm510_tw6_best.csv"]),
    ("pool_03_tw6_sm510_raw.csv", [WORKSPACE_ROOT / "runs/kaggle_triwalk_v6_sm510/sm510_tw6_raw.csv"]),
    (
        "pool_04_tw6_deep332.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_triwalk_v6_deep332/deep332_cpsat_only.csv",
            WORKSPACE_ROOT / "runs/kaggle_triwalk_v6_deep332/deep332_tw6_s1_only.csv",
            WORKSPACE_ROOT / "runs/kaggle_triwalk_v6_deep332/deep332_tw6_best.csv",
        ],
    ),
    ("pool_05_struct_v6_bench60.csv", [WORKSPACE_ROOT / "runs/struct_v6/struct_v6_bench60_best.csv"]),
    ("pool_06_struct_v5_best.csv", [WORKSPACE_ROOT / "runs/struct_v5/smm742_v5_best.csv"]),
    ("pool_07_struct_v5_cold.csv", [WORKSPACE_ROOT / "runs/struct_v5/smm742_v5_cold.csv"]),
    ("pool_08_struct_v5_tw_cold.csv", [WORKSPACE_ROOT / "runs/struct_v5/tw_cold_top226_15s.csv"]),
    ("pool_09_struct_v4_best.csv", [WORKSPACE_ROOT / "runs/struct_v4/sm510_v4_best.csv"]),
    ("pool_10_struct_v4_cold.csv", [WORKSPACE_ROOT / "runs/struct_v4/sm510_v4_cold.csv"]),
    ("pool_11_struct_v3_final.csv", [WORKSPACE_ROOT / "runs/struct_solver/scored_v3_742_final.csv"]),
    ("pool_12_struct_v3_cold.csv", [WORKSPACE_ROOT / "runs/struct_solver/scored_v3_742_cold.csv"]),
    (
        "pool_13_struct_v2_recomb.csv",
        [
            WORKSPACE_ROOT / "runs/struct_solver/shared281_recomb_tw10.csv",
            WORKSPACE_ROOT / "runs/struct_solver/mm461_final.csv",
        ],
    ),
    ("pool_14_bmitm_v3_sm510.csv", [WORKSPACE_ROOT / "runs/bilinear_mitm_v3/sm510/sm510_bmitm_v3_15s_best.csv"]),
    ("pool_15_cpsat_w9_raw.csv", [WORKSPACE_ROOT / "runs/cpsat_wave9/sm510_cpsat_raw.csv"]),
    (
        "pool_16_cpsat_w11.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_cpsat_wave11/w11_250_cpsat_only.csv",
            WORKSPACE_ROOT / "runs/kaggle_cpsat_wave11/w11_250_best.csv",
        ],
    ),
    ("pool_17_triwalk_v5_raw.csv", [WORKSPACE_ROOT / "runs/kaggle_triwalk_v5/scored1000_tw5_60s_raw.csv"]),
    ("pool_18_triwalk_v4_60s.csv", [WORKSPACE_ROOT / "runs/triwalk/kaggle_v4_60s_scored.csv"]),
    ("pool_19_triwalk_v3_60s.csv", [WORKSPACE_ROOT / "runs/triwalk/kaggle_v3_60s_scored.csv"]),
]
EXTRA_POOL_SPECS: List[tuple[str, List[Path]]] = [
    ("pool_20_triwalk_v9_h2h60.csv", [WORKSPACE_ROOT / "runs/triwalk_v9_h2h60/triwalk_v9_h2h60_best.csv"]),
]

WORKER_RUNNER_SRC = r'''#!/usr/bin/env python3
"""Remote Kaggle 4-core CPU worker for TASK-79: Long-budget Triwalk v9 sweep across all 510
shared + multiplicative puzzles.

Stage 0: Compile cpp/triwalk_v9 remotely with strict flags:
  g++ -O3 -std=c++20 -march=native -fopenmp -pthread -Wall -Wextra -Wpedantic -Werror
Stage 1: Run Triwalk v9 separately for `shared` and `multiplicative` subsets of this shard
  (4 concurrent OpenMP threads, 165s/puzzle, 20 diverse parent pools, Move 11 Memetic +
  Moves 14-16 + Move 17E/17F + Move 18 + Move 19 + hub_insert all ON, only --no-17d)
  so exact per-family move telemetry is emitted cleanly.
Stage 2: Strict per-puzzle verification & monotone min vs init_139940.csv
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

SECONDS_PER_PUZZLE = 165
EXTRA_FLAGS = ["--no-17d"]
BASE_SEED_BY_FAM = {"shared": 20267910, "multiplicative": 20267920}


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
        print("Usage: v9_sm510_worker.py <shard_spec.json>", file=sys.stderr)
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
    warmstart_csv = work_dir / "warmstart/init_139940.csv"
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
    # Stage 0: Compile cpp/triwalk_v9 remotely on Kaggle 4-core CPU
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
    # Stage 1: Per-family Triwalk v9 passes (`shared`, then `multiplicative`)
    #          (17E + 17F + Move 19 + M11-M16 + move18 + hub_insert ON, --no-17d only)
    # =========================================================================
    all_cand: dict[str, str] = {}
    fam_summaries: dict[str, dict] = {}
    fam_timing: dict[str, dict] = {}
    rc_all = 0

    for fam in ("shared", "multiplicative"):
        fam_items = [x for x in shard_items if x["family"] == fam]
        if not fam_items:
            continue
        # Order longest/hardest first so dynamic OpenMP scheduling finishes evenly
        fam_items.sort(key=lambda x: (-int(x["init_len"]), -int(x["bits"]), x["id"]))
        fam_ids = [x["id"] for x in fam_items]
        fam_json = work_dir / f"shard_{shard_idx:02d}_{fam}_ids.json"
        fam_json.write_text(
            json.dumps([{"id": x["id"], "family": fam} for x in fam_items], indent=2) + "\n",
            encoding="utf-8",
        )
        f_dir = work_dir / f"v9_{shard_idx:02d}_{fam}_dir"
        f_dir.mkdir(parents=True, exist_ok=True)
        f_raw = work_dir / f"v9_{shard_idx:02d}_{fam}_raw.csv"
        seed = BASE_SEED_BY_FAM[fam] + shard_idx

        expected_wall = int(((len(fam_ids) + threads - 1) // threads) * SECONDS_PER_PUZZLE)
        fam_timeout = max(1800, expected_wall * 2 + 600)

        cmd = [
            str(v9_bin),
            "--puzzles", str(puzzles_csv),
            "--init", str(warmstart_csv),
            "--ids", str(fam_json),
            "--seconds-per-puzzle", str(SECONDS_PER_PUZZLE),
            "--threads", str(threads),
            "--seed", str(seed),
            "--pool-csvs", pool_csvs_arg,
            "--out-dir", str(f_dir),
            "--out-csv", str(f_raw),
        ] + EXTRA_FLAGS
        print(
            f"[Pass s{shard_idx:02d} {fam}] n={len(fam_ids)} sec/p={SECONDS_PER_PUZZLE} "
            f"threads={threads} seed={seed} pools={len(pool_files)} flags={' '.join(EXTRA_FLAGS)}",
            flush=True,
        )
        rc, to, dt, out, err = run_subproc(cmd, work_dir, env, timeout_sec=fam_timeout)
        (output_dir / f"shard_{shard_idx:02d}_{fam}.log").write_text(
            f"$ {' '.join(cmd)}\nrc={rc} timed_out={to} elapsed={dt}s\n\n=== STDOUT ===\n{out}\n\n=== STDERR ===\n{err}\n",
            encoding="utf-8",
        )
        if rc != 0 or to:
            rc_all = rc if rc != 0 else 124

        f_cand, f_sum = harvest_triwalk_dir(f_raw, f_dir, fam_ids)
        all_cand.update(f_cand)
        if f_sum is not None:
            fam_summaries[fam] = f_sum
            (output_dir / f"shard_{shard_idx:02d}_{fam}_summary.json").write_text(
                json.dumps(f_sum, indent=2) + "\n", encoding="utf-8"
            )
        fam_timing[fam] = {
            "count": len(fam_ids),
            "sec_per_puzzle": SECONDS_PER_PUZZLE,
            "seed": seed,
            "flags": EXTRA_FLAGS,
            "rc": rc,
            "timed_out": to,
            "elapsed_sec": dt,
            "delta_ops": f_sum.get("delta_ops") if f_sum else None,
        }
        # Save family checkpoint CSV
        ckpt_rows = [(pid, f_cand.get(pid, warm_map[pid])) for pid in fam_ids]
        write_csv_rows(output_dir / f"shard_{shard_idx:02d}_{fam}_raw.csv", ckpt_rows)

        print(
            f"[Pass s{shard_idx:02d} {fam} DONE] rc={rc} to={to} dt={dt}s "
            f"delta={f_sum.get('delta_ops') if f_sum else 'NA'} "
            f"mps={f_sum.get('moves_per_sec_per_thread') if f_sum else 'NA'} "
            f"ed2_imp={f_sum.get('exact_d2_improves') if f_sum else 'NA'} "
            f"17e={f_sum.get('exact_d2_hits_17e') if f_sum else 'NA'}/"
            f"{f_sum.get('exact_d2_accepts_17e') if f_sum else 'NA'}/"
            f"{f_sum.get('exact_d2_improves_17e') if f_sum else 'NA'} "
            f"17f={f_sum.get('exact_d2_hits_17f') if f_sum else 'NA'}/"
            f"{f_sum.get('exact_d2_accepts_17f') if f_sum else 'NA'}/"
            f"{f_sum.get('exact_d2_improves_17f') if f_sum else 'NA'} "
            f"17d={f_sum.get('exact_d2_hits_17d') if f_sum else 'NA'}/"
            f"{f_sum.get('exact_d2_improves_17d') if f_sum else 'NA'} "
            f"m18_h/a/i={f_sum.get('move18_tries') if f_sum else 'NA'}/"
            f"{f_sum.get('move18_accepts') if f_sum else 'NA'}/"
            f"{f_sum.get('move18_improves') if f_sum else 'NA'} "
            f"hub_ins_i={f_sum.get('hub_insert_improves') if f_sum else 'NA'} "
            f"mem_imp={f_sum.get('memetic_improves') if f_sum else 'NA'} "
            f"mitm3_i={f_sum.get('mitm3_improves') if f_sum else 'NA'} "
            f"illl_i={f_sum.get('illl_improves') if f_sum else 'NA'} "
            f"mtrr_i={f_sum.get('mtrr_improves') if f_sum else 'NA'} "
            f"m19_tries={f_sum.get('soft_cap_rescue_tries') if f_sum else 'NA'} "
            f"m19_resc={f_sum.get('soft_cap_rescued_sched') if f_sum else 'NA'}/"
            f"{f_sum.get('soft_cap_rescued_remat') if f_sum else 'NA'}",
            flush=True,
        )

    # =========================================================================
    # Stage 2: Strict verification & monotone min vs init_139940.csv
    # =========================================================================
    init_total = 0
    best_total = 0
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

        c_prog = all_cand.get(pid)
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
        final_rows.append((pid, chosen))

    write_csv_rows(output_dir / f"shard_{shard_idx:02d}_v9_best.csv", final_rows)
    write_csv_rows(output_dir / f"shard_{shard_idx:02d}_v9_raw.csv", raw_rows)

    stats = {
        "shard_index": shard_idx,
        "puzzle_count": len(puzzle_ids),
        "seconds_per_puzzle": SECONDS_PER_PUZZLE,
        "threads": threads,
        "extra_flags": EXTRA_FLAGS,
        "triwalk_v9_build_sec": b_sec,
        "pool_files": [p.name for p in pool_files],
        "init_total_ops": init_total,
        "best_total_ops": best_total,
        "delta_ops": best_total - init_total,
        "improved_puzzles": improved_cnt,
        "lower_peak_ties": lower_peak_cnt,
        "fallback_puzzles": fallback_cnt,
        "regressed_blocked": regressed_blocked,
        "invalid_blocked": invalid_blocked,
        "rc_all": rc_all,
        "family_timing": fam_timing,
        "family_summaries": fam_summaries,
        "total_elapsed_sec": round(time.perf_counter() - t_total, 2),
    }
    (output_dir / f"shard_{shard_idx:02d}_stats.json").write_text(
        json.dumps(stats, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"[DONE s{shard_idx:02d}] n={len(puzzle_ids)} init={init_total} -> best={best_total} "
        f"(delta={best_total - init_total:+d}, imp={improved_cnt}, lower_pk={lower_peak_cnt}, "
        f"fb={fallback_cnt}) rc={rc_all} elapsed={stats['total_elapsed_sec']}s",
        flush=True,
    )
    return 0 if rc_all == 0 else 1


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


def stage_all() -> dict[str, Any]:
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    pools_dir = RUN_DIR / "pools"
    shards_dir = RUN_DIR / "shards"
    pools_dir.mkdir(parents=True, exist_ok=True)
    shards_dir.mkdir(parents=True, exist_ok=True)

    # 1. Freeze exact snapshot of current store head -> init_139940.csv
    if not INIT_SRC.is_file():
        raise FileNotFoundError(f"Missing store head CSV: {INIT_SRC}")
    shutil.copy2(INIT_SRC, INIT_DST)
    init_map = _load_csv_filtered(INIT_DST)
    assert len(init_map) == 1000, f"Expected 1000 scored rows, got {len(init_map)}"
    total_1000 = sum(len(json.loads(p)) for p in init_map.values())
    assert total_1000 == 139940, f"Expected 139940 store head ops, got {total_1000}"

    puzzles = load_puzzles(WORKSPACE_ROOT / "data/puzzles.csv")
    meta = json.loads(META_PATH.read_text(encoding="utf-8"))["puzzles"]

    items: List[dict] = []
    for pid in sorted(puzzles.keys()):
        fam = meta[pid]["predicted_family"]
        if fam not in ("shared", "multiplicative"):
            continue
        pz = puzzles[pid]
        bits = max(pz.targets).bit_length()
        vr = verify_program(pz, init_map[pid], program_json=init_map[pid], compute_diagnostics=True)
        if not vr.valid:
            raise RuntimeError(f"Invalid warmstart on {pid}: {vr.error}")
        items.append({
            "id": pid,
            "family": fam,
            "bits": bits,
            "log2_bits": round(float(meta[pid]["log10_max_target"]) * math.log2(10.0), 2),
            "ceiling_band": meta[pid]["ceiling_band"],
            "n_targets": len(set(pz.targets)),
            "init_len": vr.length,
            "ops_per_target": round(vr.length / max(1, len(set(pz.targets))), 4),
            "init_peak": vr.peak_live_regs,
            "pk48": bool(vr.peak_live_at_cap),
        })

    assert len(items) == 510, f"Expected 510 shared+multiplicative puzzles, got {len(items)}"
    fam_counts = Counter(x["family"] for x in items)
    assert fam_counts["shared"] == 281 and fam_counts["multiplicative"] == 229, f"Unexpected families: {fam_counts}"
    sh_ops = sum(x["init_len"] for x in items if x["family"] == "shared")
    mu_ops = sum(x["init_len"] for x in items if x["family"] == "multiplicative")
    assert sh_ops == 28392 and mu_ops == 21067, f"Unexpected family ops: shared={sh_ops} mult={mu_ops}"
    target_set = {x["id"] for x in items}

    # 2. Stratified snake-deal per family across 5 shards (exact 102 puzzles/shard)
    buckets: List[List[dict]] = [[] for _ in range(NUM_SHARDS)]
    global_idx = 0
    for fam in ("shared", "multiplicative"):
        sub = [x for x in items if x["family"] == fam]
        sub.sort(key=lambda x: (-x["init_len"], -x["bits"], x["id"]))
        for it in sub:
            cycle = global_idx // NUM_SHARDS
            pos = global_idx % NUM_SHARDS
            si = pos if (cycle % 2 == 0) else (NUM_SHARDS - 1 - pos)
            buckets[si].append(it)
            global_idx += 1

    assert all(len(b) == 102 for b in buckets), f"Expected 102/shard, got {[len(b) for b in buckets]}"

    # 3. Curate lean diverse parent pools filtered to sm510
    for old_f in pools_dir.glob("pool_*.csv"):
        old_f.unlink()

    # pool_01: fresh frozen head (already strictly verified above)
    _write_csv_map(
        pools_dir / "pool_01_init_139940.csv",
        [(pid, init_map[pid]) for pid in sorted(target_set)],
    )
    pool_summaries = [{
        "file": "pool_01_init_139940.csv",
        "sources": [str(INIT_DST.relative_to(WORKSPACE_ROOT))],
        "rows": len(target_set),
        "diff_from_init": 0,
        "bytes": (pools_dir / "pool_01_init_139940.csv").stat().st_size,
    }]

    # pools 02-19: reuse TASK-67's proven TW8 sm510 pools (already filtered to the
    # same 510 target ids and strictly verified during TASK-67 staging) as-is.
    for dst_name, _src in POOL_SPECS:
        src = TW8_POOLS_DIR / dst_name
        if not src.is_file():
            print(f"[POOL WARN] missing TW8 staged pool skipped: {src}", flush=True)
            continue
        m = _load_csv_filtered(src, allowed=target_set)
        if not m:
            continue
        out_p = pools_dir / dst_name
        _write_csv_map(out_p, [(pid, m[pid]) for pid in sorted(m.keys())])
        diff_from_init = sum(1 for pid, prog in m.items() if prog != init_map[pid])
        pool_summaries.append({
            "file": dst_name,
            "sources": [f"runs/kaggle_tw8_sm510/pools/{dst_name} (TASK-67 staged, verified)"],
            "rows": len(m),
            "diff_from_init": diff_from_init,
            "bytes": out_p.stat().st_size,
        })

    # extra pools: strictly verify against current puzzles before staging.
    for dst_name, src_list in EXTRA_POOL_SPECS:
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
        out_p = pools_dir / dst_name
        _write_csv_map(out_p, [(pid, merged[pid]) for pid in sorted(merged.keys())])
        diff_from_init = sum(1 for pid, prog in merged.items() if prog != init_map[pid])
        pool_summaries.append({
            "file": dst_name,
            "sources": used_sources,
            "rows": len(merged),
            "diff_from_init": diff_from_init,
            "bytes": out_p.stat().st_size,
        })

    # 4. Write shard definitions & metadata
    shard_summaries = []
    for si, b_items in enumerate(buckets):
        b_items.sort(key=lambda x: (0 if x["family"] == "shared" else 1, -x["init_len"], x["id"]))
        pids = [x["id"] for x in b_items]
        (shards_dir / f"shard_{si:02d}_items.json").write_text(
            json.dumps(b_items, indent=2) + "\n", encoding="utf-8"
        )
        (shards_dir / f"shard_{si:02d}_ids.txt").write_text("\n".join(pids) + "\n", encoding="utf-8")
        fc = Counter(x["family"] for x in b_items)
        est_wall_sec = (((fc["shared"] + 3) // 4) + ((fc["multiplicative"] + 3) // 4)) * SECONDS_PER_PUZZLE + 90
        shard_summaries.append({
            "shard_index": si,
            "seed_shared": BASE_SEED_SHARED + si,
            "seed_mult": BASE_SEED_MULT + si,
            "count": len(b_items),
            "shared": fc["shared"],
            "multiplicative": fc["multiplicative"],
            "init_ops": sum(x["init_len"] for x in b_items),
            "total_targets": sum(x["n_targets"] for x in b_items),
            "est_wall_min": round(est_wall_sec / 60.0, 1),
            "puzzle_ids": pids,
        })

    (RUN_DIR / "sm510_meta.json").write_text(json.dumps(items, indent=2) + "\n", encoding="utf-8")

    # 5. Build clean-room dataset snapshot (NO data/puzzles.csv — mounted via competition_sources!)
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

    _write_csv_map(SNAP_DIR / "warmstart/init_139940.csv", [(pid, init_map[pid]) for pid in sorted(target_set)])
    for pf in sorted(pools_dir.glob("pool_*.csv")):
        shutil.copy2(pf, SNAP_DIR / "pools" / pf.name)
    for sf in sorted(shards_dir.glob("shard_*")):
        shutil.copy2(sf, SNAP_DIR / "shards" / sf.name)

    runner_path = SNAP_DIR / "v9_sm510_worker.py"
    runner_path.write_text(WORKER_RUNNER_SRC, encoding="utf-8")
    runner_path.chmod(0o755)

    return {
        "init_1000_ops": total_1000,
        "shared_ops": sh_ops,
        "multiplicative_ops": mu_ops,
        "sm510_ops": sh_ops + mu_ops,
        "seconds_per_puzzle": SECONDS_PER_PUZZLE,
        "extra_flags": EXTRA_FLAGS,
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
        f"[STAGE] 510p verified (init_1000={info['init_1000_ops']:,}, shared=281:{info['shared_ops']:,}, "
        f"mult=229:{info['multiplicative_ops']:,}, sm510={info['sm510_ops']:,}) | {len(info['pools'])} diverse pools",
        flush=True,
    )
    for p in info["pools"]:
        print(
            f"  pool {p['file']:32s}: rows={p['rows']:3d} diff_from_init={p['diff_from_init']:3d} ({p['bytes']/1e3:6.1f} KB)",
            flush=True,
        )
    for ss in info["shards"]:
        print(
            f"  shard_{ss['shard_index']:02d}: n={ss['count']:3d} (shared={ss['shared']:2d}, mult={ss['multiplicative']:2d}) "
            f"ops={ss['init_ops']:,} T={ss['total_targets']:,} est_wall={ss['est_wall_min']}m "
            f"seeds=({ss['seed_shared']},{ss['seed_mult']})",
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
            includes=["cpp", "src", "warmstart", "pools", "shards", "v9_sm510_worker.py"],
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
            version_notes="TASK-79: Clean-room Triwalk v9 long-budget sweep (17E+17F+M19+M11+M14-16+M18+hub_insert ON, --no-17d) + 20 lean pools across all 510 shared+mult puzzles vs 139,940 store head, 165s/p",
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
            "run_cmd": "python3 /tmp/santa_work/v9_sm510_worker.py {shard_spec}",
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
            "push_sec": push_sec,
            "pulled_dir": str(RUN_DIR / f"shard_{si:02d}"),
        })

    quota_after = get_quota_summary()
    manifest = {
        "batch_id": BATCH_ID,
        "dataset_ref": dataset_ref,
        "init_csv": str(INIT_DST),
        "init_1000_ops": info["init_1000_ops"],
        "shared_ops": info["shared_ops"],
        "multiplicative_ops": info["multiplicative_ops"],
        "sm510_ops": info["sm510_ops"],
        "seconds_per_puzzle": SECONDS_PER_PUZZLE,
        "extra_flags": EXTRA_FLAGS,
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
