#!/usr/bin/env python3
"""TASK-87: Long-budget Pass-3 Cascade Triwalk v9 CPU sweep (240s/p) on top 260
shared+multiplicative puzzles (130 multiplicative + 130 shared):
  - Pass 1 (mult_p3, 130 puzzles):   ALL multiplicative puzzles improved or peak-reduced
    in TASK-85, TASK-83, or TASK-79 (83 puzzles), filled to 130 by descending current ops length.
  - Pass 2 (shared_p3, 130 puzzles): ALL shared puzzles improved or peak-reduced
    in TASK-85, TASK-83, or TASK-79 (98 puzzles), filled to 130 by descending current ops length.
Total = 260 puzzles (100% disjoint from TASK-86 ind+mix GPU sweep).

Stages 5 snake-balanced shards (52 puzzles/shard: 26 mult_p3 + 26 shared_p3,
14 waves/shard = ~56 min solve + ~1.3 min build), curates an enriched 14-parent pool
(init_139487 + TASK-85 best/raw + TASK-83 best/raw + TASK-79 best/raw + TASK-67 TW8 best/raw +
TW6 + struct_v5 best/cold + struct_lns_v2/v6/v4 + bmitm_v3 + CP-SAT/TW5/struct_v3/h2h60),
pushes strictly PRIVATE Kaggle dataset cataluna84/santa-2026-v9-sm-top260-p3, and launches
5 strictly PRIVATE 4-core CPU kernels cataluna84/santa-2026-v9-sm-top260-p3-shard-00..04
(enable_gpu=False, 0.000h GPU quota, enable_tpu=False, enable_internet=False,
server-verified is_private=True).

Solver: clean-room cpp/triwalk_v9 compiled remotely with strict:
  g++ -O3 -std=c++20 -march=native -fopenmp -pthread -Wall -Wextra -Wpedantic -Werror
Unified pruned GO config for BOTH multiplicative and shared:
  --no-17d --no-move18
Fresh per-shard seeds: 20268700..20268704.
Warm-start: exact frozen snapshot of submissions/cleanroom_wave8_current.csv (139,487 ops)
  as runs/kaggle_v9_sm_top260_p3/init_139487.csv.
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

DATASET_SLUG = "santa-2026-v9-sm-top260-p3"
DATASET_TITLE = "Santa 2026 V9 Sm Top260 P3"
KERNEL_PREFIX = "santa-2026-v9-sm-top260-p3-shard"
BATCH_ID = "v9_sm_top260_p3"
NUM_SHARDS = 5
SECONDS_PER_PUZZLE = 240
BASE_SEED = 20268700
UNIFIED_FLAGS = ["--no-17d", "--no-move18"]

PASS_ORDER = ("mult_p3", "shared_p3")
PASS_SEC = {pk: SECONDS_PER_PUZZLE for pk in PASS_ORDER}
PASS_FLAGS = {pk: list(UNIFIED_FLAGS) for pk in PASS_ORDER}

RUN_DIR = WORKSPACE_ROOT / "runs/kaggle_v9_sm_top260_p3"
SNAP_DIR = WORKSPACE_ROOT / "kaggle_ops/staging/v9_sm_top260_p3_snapshot"
GEN_DIR = DEFAULT_GENERATED_DIR / BATCH_ID
INIT_SRC = WORKSPACE_ROOT / "submissions/cleanroom_wave8_current.csv"
INIT_DST = RUN_DIR / "init_139487.csv"
META_PATH = WORKSPACE_ROOT / "benchmarks/scored_metadata.json"

TASK85_INIT_CSV = WORKSPACE_ROOT / "runs/kaggle_v9_sm_rem300/init_139556.csv"
TASK85_BEST_CSV = WORKSPACE_ROOT / "runs/kaggle_v9_sm_rem300/v9_sm_rem300_best.csv"
TASK85_RAW_CSV = WORKSPACE_ROOT / "runs/kaggle_v9_sm_rem300/v9_sm_rem300_raw.csv"

TASK83_INIT_CSV = WORKSPACE_ROOT / "runs/kaggle_v9_mix56_sm227/init_frozen.csv"
TASK83_BEST_CSV = WORKSPACE_ROOT / "runs/kaggle_v9_mix56_sm227/v9_mix56_sm227_best.csv"
TASK83_RAW_CSV = WORKSPACE_ROOT / "runs/kaggle_v9_mix56_sm227/v9_mix56_sm227_raw.csv"

TASK79_INIT_CSV = WORKSPACE_ROOT / "runs/kaggle_v9_sm510/init_139940.csv"
TASK79_BEST_CSV = WORKSPACE_ROOT / "runs/kaggle_v9_sm510/v9_sm510_best.csv"
TASK79_RAW_CSV = WORKSPACE_ROOT / "runs/kaggle_v9_sm510/v9_sm510_raw.csv"

EXPECTED_HEAD_OPS = 139487
TARGET_MULT = 130
TARGET_SHARED = 130

# Enriched 14-parent diverse pool for Pass-3 cascade shared + multiplicative
POOL_SPECS: List[tuple[str, List[Path]]] = [
    ("pool_01_init_139487_t85.csv", [INIT_DST, TASK85_BEST_CSV, TASK85_RAW_CSV]),
    ("pool_02_task83_v9_mix56_sm227.csv", [TASK83_RAW_CSV, TASK83_BEST_CSV]),
    ("pool_03_task79_v9_sm510.csv", [TASK79_RAW_CSV, TASK79_BEST_CSV]),
    (
        "pool_04_task67_tw8_sm510.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_tw8_sm510/tw8_sm510_raw.csv",
            WORKSPACE_ROOT / "runs/kaggle_tw8_sm510/tw8_sm510_best.csv",
        ],
    ),
    (
        "pool_05_tw6_deep332.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_triwalk_v6_deep332/deep332_tw6_best.csv",
            WORKSPACE_ROOT / "runs/kaggle_triwalk_v6_deep332/deep332_cpsat_only.csv",
        ],
    ),
    ("pool_06_tpu_deep_sweep.csv", [WORKSPACE_ROOT / "runs/kaggle_tpu_deep/deep_sweep_best.csv"]),
    (
        "pool_07_tw6_sm510.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_triwalk_v6_sm510/sm510_tw6_raw.csv",
            WORKSPACE_ROOT / "runs/kaggle_triwalk_v6_sm510/sm510_tw6_best.csv",
        ],
    ),
    (
        "pool_08_cpsat_w9_w11.csv",
        [
            WORKSPACE_ROOT / "runs/cpsat_wave9/sm510_cpsat_raw.csv",
            WORKSPACE_ROOT / "runs/kaggle_cpsat_wave11/w11_250_best.csv",
        ],
    ),
    ("pool_09_bmitm_v3_sm510.csv", [WORKSPACE_ROOT / "runs/bilinear_mitm_v3/sm510/sm510_bmitm_v3_15s_best.csv"]),
    (
        "pool_10_tw5_h2h60_v9.csv",
        [
            WORKSPACE_ROOT / "runs/triwalk_v9_h2h60/triwalk_v9_h2h60_v9_only.csv",
            WORKSPACE_ROOT / "runs/kaggle_triwalk_v5/scored1000_tw5_60s_raw.csv",
        ],
    ),
    ("pool_11_struct_v5_best.csv", [WORKSPACE_ROOT / "runs/struct_v5/smm742_v5_best.csv"]),
    (
        "pool_12_struct_lnsv2_v6_v4.csv",
        [
            WORKSPACE_ROOT / "runs/struct_lns_v2_pilot60/treatment_b_slnsv2_60.csv",
            WORKSPACE_ROOT / "runs/struct_lns_v2_pilot60/treatment_c_slnsv2_tw8_60.csv",
            WORKSPACE_ROOT / "runs/struct_lns_v2_pilot60/struct_lns_v2_pilot60_best.csv",
            WORKSPACE_ROOT / "runs/struct_v6/struct_v6_bench60_best.csv",
            WORKSPACE_ROOT / "runs/struct_v4/sm510_v4_best.csv",
        ],
    ),
    (
        "pool_13_tw4_tw3_struct_v3.csv",
        [
            WORKSPACE_ROOT / "runs/triwalk/kaggle_v4_60s_scored.csv",
            WORKSPACE_ROOT / "runs/triwalk/kaggle_v3_60s_scored.csv",
            WORKSPACE_ROOT / "runs/struct_solver/scored_v3_742_final.csv",
        ],
    ),
    (
        "pool_14_struct_v5_cold.csv",
        [
            WORKSPACE_ROOT / "runs/struct_v5/tw_cold_top226_15s.csv",
            WORKSPACE_ROOT / "runs/struct_v5/smm742_v5_cold.csv",
        ],
    ),
]

WORKER_RUNNER_SRC = r'''#!/usr/bin/env python3
"""Remote Kaggle 4-core CPU worker for TASK-87: Long-budget Pass-3 cascade Triwalk v9
sweep (240s/p) on top 260 shared+multiplicative puzzles (130 mult + 130 shared).

Stage 0: Compile cpp/triwalk_v9 remotely with strict flags:
  g++ -O3 -std=c++20 -march=native -fopenmp -pthread -Wall -Wextra -Wpedantic -Werror
Stage 1: Stratified Triwalk v9 passes (4 threads, 240s/p, 14 enriched pools, unified GO config):
  - mult_p3   (26 multiplicative/shard): --no-17d --no-move18, seed=20268700+shard
  - shared_p3 (26 shared/shard):         --no-17d --no-move18, seed=20268700+shard
Stage 2: Strict per-puzzle verification & monotone min vs init_139487.csv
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

UNIFIED_FLAGS = ["--no-17d", "--no-move18"]
BASE_SEED = 20268700
PASS_CONFIGS = [
    ("mult_p3", 240, BASE_SEED, "pools", UNIFIED_FLAGS),
    ("shared_p3", 240, BASE_SEED, "pools", UNIFIED_FLAGS),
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
        print("Usage: v9_sm_top260_p3_worker.py <shard_spec.json>", file=sys.stderr)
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

    warmstart_csv = work_dir / "warmstart/init_139487.csv"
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
    # Stage 1: Stratified Pass-3 cascade Triwalk v9 sweep (240s/p, 14 pools)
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
        # Longest/hardest first for balanced OpenMP dynamic scheduling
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
    # Stage 2: Strict verification & monotone min vs init_139487.csv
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


def detect_evolved(
    init_csv: Path,
    best_csv: Path,
    puzzles: dict,
    meta: dict,
    tag_prefix: str,
) -> Dict[str, List[str]]:
    """Return {pid: [tag, ...]} for shared+mult puzzles strictly improved or peak-reduced."""
    init_m = _load_csv_filtered(init_csv)
    best_m = _load_csv_filtered(best_csv)
    out: Dict[str, List[str]] = {}
    for pid, bp in best_m.items():
        fam = meta[pid]["predicted_family"]
        if fam not in ("shared", "multiplicative"):
            continue
        ip = init_m[pid]
        if bp == ip:
            continue
        il = len(json.loads(ip))
        bl = len(json.loads(bp))
        if bl < il:
            out.setdefault(pid, []).append(f"{tag_prefix}_imp({bl - il:+d})")
        elif bl == il:
            ivr = verify_program(puzzles[pid], ip, program_json=ip, compute_diagnostics=True)
            bvr = verify_program(puzzles[pid], bp, program_json=bp, compute_diagnostics=True)
            if bvr.peak_live_regs < ivr.peak_live_regs:
                out.setdefault(pid, []).append(
                    f"{tag_prefix}_pk({ivr.peak_live_regs}->{bvr.peak_live_regs})"
                )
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


def stage_all() -> dict[str, Any]:
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    pools_dir = RUN_DIR / "pools"
    shards_dir = RUN_DIR / "shards"
    shards_dir.mkdir(parents=True, exist_ok=True)

    # 1. Freeze verified store head -> runs/kaggle_v9_sm_top260_p3/init_139487.csv
    if not INIT_SRC.is_file():
        raise FileNotFoundError(f"Missing store head CSV: {INIT_SRC}")
    shutil.copy2(INIT_SRC, INIT_DST)
    init_map = _load_csv_filtered(INIT_DST)
    assert len(init_map) == 1000, f"Expected 1000 scored rows, got {len(init_map)}"
    total_1000 = sum(len(json.loads(p)) for p in init_map.values())
    assert total_1000 == EXPECTED_HEAD_OPS, f"Expected {EXPECTED_HEAD_OPS} store head ops, got {total_1000}"

    puzzles = load_puzzles(WORKSPACE_ROOT / "data/puzzles.csv")
    meta = json.loads(META_PATH.read_text(encoding="utf-8"))["puzzles"]

    # 2. Identify ALL recently-evolved (improved or peak-reduced) puzzles across TASK-85, TASK-83, TASK-79
    ev_t85 = detect_evolved(TASK85_INIT_CSV, TASK85_BEST_CSV, puzzles, meta, "t85")
    ev_t83 = detect_evolved(TASK83_INIT_CSV, TASK83_BEST_CSV, puzzles, meta, "t83")
    ev_t79 = detect_evolved(TASK79_INIT_CSV, TASK79_BEST_CSV, puzzles, meta, "t79")

    def select_family_cohort(family: str, pass_key: str, target_count: int) -> List[dict]:
        fam_ids = sorted(pid for pid in puzzles if meta[pid]["predicted_family"] == family)
        evolved_ids: List[str] = []
        fill_candidates: List[tuple[int, float, int, str]] = []

        for pid in fam_ids:
            is_ev = (pid in ev_t85) or (pid in ev_t83) or (pid in ev_t79)
            if is_ev:
                evolved_ids.append(pid)
            else:
                l_cur = len(json.loads(init_map[pid]))
                nt = max(1, len(set(puzzles[pid].targets)))
                bits = max(puzzles[pid].targets).bit_length()
                fill_candidates.append((l_cur, l_cur / nt, bits, pid))

        assert len(evolved_ids) <= target_count, (
            f"More evolved {family} puzzles ({len(evolved_ids)}) than target {target_count}"
        )
        fill_candidates.sort(key=lambda x: (-x[0], -x[1], -x[2], x[3]))
        needed_fill = target_count - len(evolved_ids)
        fill_ids = [x[3] for x in fill_candidates[:needed_fill]]

        out_items: List[dict] = []
        for pid in evolved_ids + fill_ids:
            pz = puzzles[pid]
            vr = verify_program(pz, init_map[pid], program_json=init_map[pid], compute_diagnostics=True)
            if not vr.valid:
                raise RuntimeError(f"Invalid warmstart on {pid}: {vr.error}")
            bits = max(pz.targets).bit_length()
            ceil_ratio = max(pz.targets) / float(pz.value_limit)
            nt = len(set(pz.targets))
            ev_tags = ev_t85.get(pid, []) + ev_t83.get(pid, []) + ev_t79.get(pid, [])
            if pid in ev_t85:
                tier = "t85_evolved"
                stratum = "recently_evolved"
            elif pid in ev_t83:
                tier = "t83_evolved"
                stratum = "recently_evolved"
            elif pid in ev_t79:
                tier = "t79_evolved"
                stratum = "recently_evolved"
            else:
                tier = "top_ops_fill"
                stratum = "top_ops_fill"
            out_items.append({
                "id": pid,
                "stratum": stratum,
                "evolved_tier": tier,
                "evolved_tags": ev_tags,
                "pass_key": pass_key,
                "family": family,
                "bits": bits,
                "bit_band": classify_bit_band(bits),
                "ceiling_ratio": round(ceil_ratio, 6),
                "ceiling_band": classify_ceiling(ceil_ratio),
                "n_targets": nt,
                "init_len": vr.length,
                "ops_per_target": round(vr.length / max(1, nt), 4),
                "init_peak": vr.peak_live_regs,
                "pk48": bool(vr.peak_live_at_cap),
            })
        assert len(out_items) == target_count
        return out_items

    mult_items = select_family_cohort("multiplicative", "mult_p3", TARGET_MULT)
    shared_items = select_family_cohort("shared", "shared_p3", TARGET_SHARED)
    items = mult_items + shared_items

    assert len(items) == 260, f"Expected 260 total puzzles, got {len(items)}"
    target_set = {x["id"] for x in items}
    assert len(target_set) == 260, "Duplicate puzzle IDs in cohort"
    assert all(x["family"] in ("shared", "multiplicative") for x in items), "Cohort must be strictly shared+mult"

    # 3. Continuous snake-balance across 5 shards by current ops length (exact 52/shard: 26 mult + 26 shared)
    buckets: List[List[dict]] = [[] for _ in range(NUM_SHARDS)]
    global_idx = 0
    for pass_key in PASS_ORDER:
        sub = [x for x in items if x["pass_key"] == pass_key]
        sub.sort(
            key=lambda x: (
                x["init_len"],
                x["bits"],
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

    assert all(len(b) == 52 for b in buckets), f"Unbalanced shard counts: {[len(b) for b in buckets]}"
    for si, b in enumerate(buckets):
        pc = Counter(x["pass_key"] for x in b)
        assert pc["mult_p3"] == 26 and pc["shared_p3"] == 26, f"Shard {si} family imbalance: {pc}"

    # 4. Curate & strictly verify enriched 14-parent pool
    pools_summary = curate_pools(POOL_SPECS, pools_dir, target_set, puzzles, init_map)
    assert len(pools_summary) == 14, f"Expected 14 parent pools, got {len(pools_summary)}"

    # 5. Write shard files & metadata
    shard_summaries = []
    for si, b_items in enumerate(buckets):
        # Grouped cleanly by family (mult_p3 then shared_p3) inside each shard, descending init_len
        b_items.sort(key=lambda x: (PASS_ORDER.index(x["pass_key"]), -x["init_len"], x["id"]))
        pids = [x["id"] for x in b_items]
        (shards_dir / f"shard_{si:02d}_items.json").write_text(
            json.dumps(b_items, indent=2) + "\n", encoding="utf-8",
        )
        (shards_dir / f"shard_{si:02d}_ids.txt").write_text("\n".join(pids) + "\n", encoding="utf-8")
        pc = Counter(x["pass_key"] for x in b_items)
        sc = Counter(x["stratum"] for x in b_items)
        est_s1_wall = sum(((pc[pk] + 3) // 4) * PASS_SEC[pk] for pk in PASS_ORDER)
        shard_summaries.append({
            "shard_index": si,
            "seed": BASE_SEED + si,
            "count": len(b_items),
            "passes": {pk: pc[pk] for pk in PASS_ORDER},
            "strata": dict(sc),
            "waves": sum((pc[pk] + 3) // 4 for pk in PASS_ORDER),
            "init_ops": sum(x["init_len"] for x in b_items),
            "init_pk48": sum(1 for x in b_items if x["pk48"]),
            "est_s1_wall_sec": est_s1_wall,
            "est_total_wall_min": round((est_s1_wall + 100) / 60.0, 1),
            "puzzle_ids": pids,
        })

    (RUN_DIR / "sm_top260_p3_meta.json").write_text(json.dumps(items, indent=2) + "\n", encoding="utf-8")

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

    _write_csv_map(SNAP_DIR / "warmstart/init_139487.csv", [(pid, init_map[pid]) for pid in sorted(target_set)])
    for pf in sorted(pools_dir.glob("pool_*.csv")):
        shutil.copy2(pf, SNAP_DIR / "pools" / pf.name)
    for sf in sorted(shards_dir.glob("shard_*")):
        shutil.copy2(sf, SNAP_DIR / "shards" / sf.name)

    runner_path = SNAP_DIR / "v9_sm_top260_p3_worker.py"
    runner_path.write_text(WORKER_RUNNER_SRC, encoding="utf-8")
    runner_path.chmod(0o755)

    return {
        "init_1000_ops": total_1000,
        "cohort_ops": sum(x["init_len"] for x in items),
        "families": dict(Counter(x["family"] for x in items)),
        "strata": dict(Counter(x["stratum"] for x in items)),
        "evolved_tiers": dict(Counter(x["evolved_tier"] for x in items)),
        "fam_strata": dict(Counter(f"{x['family']}:{x['stratum']}" for x in items)),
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
        f"[STAGE] 260p verified (init_1000={info['init_1000_ops']:,}, cohort_ops={info['cohort_ops']:,}, "
        f"families={info['families']}, strata={info['strata']}, "
        f"tiers={info['evolved_tiers']}, fam_strata={info['fam_strata']})",
        flush=True,
    )
    print(f"  Enriched parent pools ({len(info['pools'])}):")
    for p in info["pools"]:
        print(
            f"    {p['file']:44s}: rows={p['rows']:3d} diff_from_init={p['diff_from_init']:3d} ({p['bytes']/1e3:6.1f} KB)",
            flush=True,
        )
    for ss in info["shards"]:
        print(
            f"  shard_{ss['shard_index']:02d}: n={ss['count']:2d} waves={ss['waves']} passes={ss['passes']} "
            f"strata={ss['strata']} ops={ss['init_ops']:,} pk48={ss['init_pk48']} "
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
            includes=["cpp", "src", "warmstart", "pools", "shards", "v9_sm_top260_p3_worker.py"],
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
            version_notes="TASK-87: Pass-3 cascade Triwalk v9 (240s/p, unified --no-17d --no-move18, 14 enriched pools) on top 260 shared+mult (130 mult + 130 shared) vs 139,487 store head",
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
            "run_cmd": "python3 /tmp/santa_work/v9_sm_top260_p3_worker.py {shard_spec}",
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
        "families": info["families"],
        "strata": info["strata"],
        "evolved_tiers": info["evolved_tiers"],
        "fam_strata": info["fam_strata"],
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
