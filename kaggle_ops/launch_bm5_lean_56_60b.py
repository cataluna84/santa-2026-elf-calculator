#!/usr/bin/env python3
"""Prepare & launch TASK-86 Production Scale-Up of BM v5-Lean (Dense-K5, 16M core + 3M wing,
Soft-Reg-Cap <= 54) -> Triwalk v9 GO across 129 unseen puzzles:
  - ALL 117 unseen 56-60b ind+mix (48 ind + 69 mix, disjoint from TASK-84 pilot30 & TASK-85)
  - PLUS 12 unseen pk>=46 46-55b ind+mix (ranked by -peak_live_regs, -ops, id)
  - Frozen baseline snapshot: runs/kaggle_bm5_lean_56_60b/init_139531.csv (139,531 ops)
  - 2 concurrent strictly PRIVATE Kaggle 2x Tesla T4 GPU shards:
      * cataluna84/santa-2026-bm5-lean-56-60b-00 (65 puzzles: 33 GPU0 + 32 GPU1)
      * cataluna84/santa-2026-bm5-lean-56-60b-01 (64 puzzles: 32 GPU0 + 32 GPU1)
  - Step 0: Remote 0-warning build of cuda/bilinear_mitm_v5 (sm_75) + cpp/triwalk_v9 (-Werror);
            Shard 0 runs ./test_bilinear_mitm_v5 (86/86 PASS gate).
  - Stage 1 (2x T4 parallel, 60s/p):
      bilinear_mitm_v5 --warm-only --lean --cold-restarts 0 --bloom-mb 8192
                       --no-ediv-k5 --no-pass-c3
                       --k5-samples 16777216 --k5-wing-samples 3145728
                       --seconds-per-puzzle 60 --gpus 1 --gpu 0 --k7-mode fast
  - Stage 2 (4-core CPU, 35s/p, band-grouped sub-batches, 10-parent pool):
      triwalk_v9 --no-17d --no-17e --no-move18 --no-hub-insert
                 --no-mitm3 --no-internal-lll --no-midtree-rr --soft-reg-cap 52
  - Strict per-puzzle monotone min(init_139531, bm5_lean, tw9).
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

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from kaggle_ops.common import (
    COMPETITION_SLUG,
    DEFAULT_GENERATED_DIR,
    WORKSPACE_ROOT,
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

DATASET_SLUG = "santa-2026-bm5-lean-56-60b"
DATASET_TITLE = "Santa 2026 BM5 Lean 56-60b Bundle"
BATCH_ID = "kaggle_bm5_lean_56_60b"
KERNEL_PREFIX = "santa-2026-bm5-lean-56-60b"

RUN_DIR = WORKSPACE_ROOT / "runs/kaggle_bm5_lean_56_60b"
INIT_SNAP_CSV = RUN_DIR / "init_139531.csv"
SHARDS_JSON = RUN_DIR / "cohort129_shards.json"
MANIFEST_PATH = RUN_DIR / "batch_manifest.json"

SNAP_DIR = WORKSPACE_ROOT / "kaggle_ops/staging/bm5_lean_56_60b_snapshot"
WARMSTART_SRC = WORKSPACE_ROOT / "submissions/cleanroom_wave8_current.csv"
TASK84_CSV = WORKSPACE_ROOT / "runs/kaggle_bm_v5_pilot30/bm_v5_pilot30_best.csv"
PUZZLES_CSV = WORKSPACE_ROOT / "data/puzzles.csv"
SCORED_META_PATH = WORKSPACE_ROOT / "benchmarks/scored_metadata.json"

EXPECTED_HEAD_OPS = 139531

# 8 diverse historical parent CSV groups -> + init_139531 + Stage 1 bm5_lean = 10-parent pool
DIVERSE_POOL_GROUPS = [
    ("pool_01_task83_v9_mix56_sm227.csv", [
        WORKSPACE_ROOT / "runs/kaggle_v9_mix56_sm227/v9_mix56_sm227_best.csv",
    ]),
    ("pool_02_task80_82_cold_basin.csv", [
        WORKSPACE_ROOT / "runs/kaggle_cold_basin_scale50/cold_basin_scale50_best.csv",
        WORKSPACE_ROOT / "runs/kaggle_cold_basin_v2_bm4_v9_pilot20/cold_basin_pilot20_best.csv",
    ]),
    ("pool_03_task78_bm4_v9_flywheel_pk46.csv", [
        WORKSPACE_ROOT / "runs/bm4_v9_flywheel_pk46/bm4_v9_flywheel_pk46_best.csv",
    ]),
    ("pool_04_task76_v9_indmix474.csv", [
        WORKSPACE_ROOT / "runs/kaggle_v9_indmix474/v9_indmix474_best.csv",
    ]),
    ("pool_05_task75_bm4_lean_unseen46_60b.csv", [
        WORKSPACE_ROOT / "runs/bm_v4_lean_unseen46_60b/bm_v4_lean_unseen46_60b_best.csv",
    ]),
    ("pool_06_task74_bm4_lean_pk46.csv", [
        WORKSPACE_ROOT / "runs/bm_v4_lean_pk46/bm_v4_lean_pk46_best.csv",
    ]),
    ("pool_07_task66_bm3_tw8.csv", [
        WORKSPACE_ROOT / "runs/bm3_tw8_60b137/bm3_tw8_60b137_best.csv",
        WORKSPACE_ROOT / "runs/bm3_tw8_le55b337/bm3_tw8_le55b337_best.csv",
    ]),
    ("pool_08_w11_gpu_synth_v2_60b.csv", [
        WORKSPACE_ROOT / "runs/kaggle_gpu_synth_v2_60b/im137_v2_60b_best.csv",
    ]),
]

WORKER_RUNNER_SRC = r'''#!/usr/bin/env python3
"""Private Kaggle 2x Tesla T4 GPU worker runner for TASK-86 (BM v5-Lean -> Triwalk v9):
  Step 0:  0-warning build of cuda/bilinear_mitm_v5 (sm_75) + cpp/triwalk_v9 (-Werror);
           Shard 0 runs ./test_bilinear_mitm_v5 (86/86 PASS gate).
  Stage 1: bilinear_mitm_v5 (--warm-only --lean --cold-restarts 0 --bloom-mb 8192
           --no-ediv-k5 --no-pass-c3 --k5-samples 16777216 --k5-wing-samples 3145728,
           60s/p, Soft-Reg-Cap <= 54 ON, 2 parallel T4 GPUs, 2 checkpointed sub-batches/GPU).
  Stage 2: triwalk_v9 GO config (--no-17d --no-17e --no-move18 --no-hub-insert
           --no-mitm3 --no-internal-lll --no-midtree-rr --soft-reg-cap 52;
           Move 17F ON, Move 19 ON, Move 11 Memetic ON), 35s/p, 4 CPUs,
           10-parent pool, band-grouped sub-batches.
  Strict per-puzzle monotone min(init_139531, bm5_lean, tw9).
"""

import csv
import json
import os
import shutil
import signal
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

csv.field_size_limit(16 * 1024 * 1024)

BMITM_SEC = 60
BMITM_BLOOM_MB = 8192
BMITM_K7_MODE = "fast"
BMITM_K5_CORE = 16777216   # 16M core streamed D2 probes
BMITM_K5_WING = 3145728    # 3M outer-wing streamed D2 probes
BM_SUB_BATCHES = 2

TW_SEC = 35
TW_THREADS = 4

# Proven >=46b ind+mix pruned config (Move 17F ON, Move 19 soft-reg-cap 52 ON, Move 11 Memetic ON)
TW_PRUNED_FLAGS = [
    "--no-17d",
    "--no-17e",
    "--no-move18",
    "--no-hub-insert",
    "--no-mitm3",
    "--no-internal-lll",
    "--no-midtree-rr",
    "--soft-reg-cap",
    "52",
]
TW_BAND_ORDER = ["56_60", "46_55"]

SHARD_GPU_SEEDS = {
    0: {0: 86100, 1: 86101},
    1: {0: 86102, 1: 86103},
}
SHARD_TW_BASE_SEEDS = {0: 86300, 1: 86400}


def band_of(max_bits: int) -> str:
    return "56_60" if max_bits >= 56 else "46_55"


def load_csv_map(csv_path: Path) -> dict:
    out = {}
    if not csv_path.is_file():
        return out
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        header = next(reader, None)
        if not header:
            return out
        for row in reader:
            if len(row) >= 2 and row[0].strip():
                out[row[0].strip()] = row[1].strip()
    return out


def write_csv_atomic(path: Path, ordered_ids: list, prog_map: dict) -> int:
    tmp = path.with_suffix(path.suffix + ".tmp")
    written = 0
    with tmp.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["id", "program"])
        for pid in ordered_ids:
            if pid in prog_map:
                writer.writerow([pid, prog_map[pid]])
                written += 1
    tmp.replace(path)
    return written


def program_len(prog_json_str: str) -> int:
    try:
        arr = json.loads(prog_json_str)
        if isinstance(arr, list):
            return len(arr)
    except Exception:
        pass
    return 10**9


def stage_ops_summary(ordered_ids: list, stage_map: dict, init_map: dict) -> dict:
    present = 0
    init_sum = 0
    stage_sum = 0
    strict_wins = 0
    ties = 0
    worse = 0
    best_vs_init_sum = 0
    for pid in ordered_ids:
        il = program_len(init_map[pid])
        init_sum += il
        if pid in stage_map:
            present += 1
            sl = program_len(stage_map[pid])
            stage_sum += sl
            best_vs_init_sum += min(il, sl)
            if sl < il:
                strict_wins += 1
            elif sl == il:
                ties += 1
            else:
                worse += 1
        else:
            best_vs_init_sum += il
    return {
        "present": present,
        "expected": len(ordered_ids),
        "init_total_ops": init_sum,
        "stage_raw_total_ops": stage_sum if present == len(ordered_ids) else None,
        "monotone_vs_init_ops": best_vs_init_sum,
        "monotone_delta_vs_init": best_vs_init_sum - init_sum,
        "strict_wins_vs_init": strict_wins,
        "ties_vs_init": ties,
        "worse_vs_init": worse,
    }


def split_chunks(items: list, n_chunks: int) -> list:
    n = len(items)
    if n_chunks <= 1 or n <= 1:
        return [list(items)]
    base, rem = divmod(n, n_chunks)
    out = []
    pos = 0
    for i in range(n_chunks):
        take = base + (1 if i < rem else 0)
        if take > 0:
            out.append(list(items[pos : pos + take]))
            pos += take
    return out


def run_capture(cmd, cwd=None, timeout=180, env=None):
    t0 = time.perf_counter()
    proc = subprocess.run(
        cmd,
        cwd=str(cwd) if cwd else None,
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )
    return {
        "cmd": cmd,
        "rc": proc.returncode,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "stdout": proc.stdout,
        "stderr": proc.stderr,
    }


def run_logged_proc(cmd, log_path: Path, cwd: Path, timeout_sec: int, env=None) -> dict:
    t0 = time.perf_counter()
    timed_out = False
    with log_path.open("w", encoding="utf-8") as logf:
        proc = subprocess.Popen(
            cmd,
            cwd=str(cwd),
            env=env,
            stdout=logf,
            stderr=subprocess.STDOUT,
            text=True,
            start_new_session=True,
        )
        try:
            rc = proc.wait(timeout=max(120, int(timeout_sec)))
        except subprocess.TimeoutExpired:
            timed_out = True
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                rc = proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                rc = proc.wait()
            if rc is None:
                rc = -15
    elapsed = round(time.perf_counter() - t0, 2)
    tail = log_path.read_text(encoding="utf-8", errors="replace")[-3500:] if log_path.is_file() else ""
    return {
        "cmd": cmd,
        "rc": rc,
        "timed_out": timed_out,
        "elapsed_sec": elapsed,
        "log_file": log_path.name,
        "log_tail": tail,
    }


def query_nvidia_smi_rows():
    proc = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=index,name,memory.used,memory.total,utilization.gpu,utilization.memory,temperature.gpu,power.draw",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    rows = []
    if proc.returncode == 0:
        for ln in proc.stdout.splitlines():
            parts = [p.strip() for p in ln.split(",")]
            if len(parts) >= 7:
                try:
                    rec = {
                        "index": int(parts[0]),
                        "name": parts[1],
                        "mem_used_mib": float(parts[2]),
                        "mem_total_mib": float(parts[3]),
                        "util_gpu_pct": float(parts[4]),
                        "util_mem_pct": float(parts[5]),
                        "temp_c": float(parts[6]),
                    }
                    if len(parts) >= 8:
                        try:
                            rec["power_w"] = float(parts[7])
                        except ValueError:
                            rec["power_w"] = None
                    rows.append(rec)
                except ValueError:
                    pass
    return rows


def count_compiler_warnings(stderr_text: str) -> int:
    return sum(1 for ln in stderr_text.splitlines() if "warning:" in ln.lower())


def build_binaries_parallel(work_dir: Path, build_dir: Path, puzzles_csv: Path, output_dir: Path, build_tests: bool) -> dict:
    if build_dir.exists():
        shutil.rmtree(build_dir)
    build_dir.mkdir(parents=True, exist_ok=True)
    shutil.copytree(work_dir / "cuda", build_dir / "cuda")
    shutil.copytree(work_dir / "cpp", build_dir / "cpp")

    data_dir = build_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    os.symlink(str(puzzles_csv), str(data_dir / "puzzles.csv"))

    results = {}

    def build_bm_v5():
        bm_dir = build_dir / "cuda" / "bilinear_mitm_v5"
        targets = ["bilinear_mitm_v5", "test_bilinear_mitm_v5"] if build_tests else ["bilinear_mitm_v5"]
        attempts = []
        r1 = run_capture(["make", "-C", str(bm_dir), "CUDA_ARCH=sm_75", "-j2"] + targets, cwd=build_dir, timeout=600)
        attempts.append({
            "attempt": "make_cpp20_sm75",
            "rc": r1["rc"],
            "elapsed_sec": r1["elapsed_sec"],
            "warning_count": count_compiler_warnings(r1["stderr"]),
            "stderr_tail": r1["stderr"][-4000:],
        })
        (output_dir / "build_bm_v5.log").write_text(r1["stdout"] + "\n--- STDERR ---\n" + r1["stderr"], encoding="utf-8")
        want_ok = (bm_dir / "bilinear_mitm_v5").is_file() and (not build_tests or (bm_dir / "test_bilinear_mitm_v5").is_file())
        if r1["rc"] != 0 or not want_ok:
            run_capture(["make", "-C", str(bm_dir), "clean"], cwd=build_dir, timeout=60)
            r2 = run_capture(
                [
                    "make", "-C", str(bm_dir), "CUDA_ARCH=sm_75",
                    "NVCC_FLAGS=-O3 -std=c++17 -arch=sm_75 -Xcompiler -Wall,-Wextra",
                    "-j2",
                ] + targets,
                cwd=build_dir,
                timeout=600,
            )
            attempts.append({
                "attempt": "make_nvcc_cpp17_sm75",
                "rc": r2["rc"],
                "elapsed_sec": r2["elapsed_sec"],
                "warning_count": count_compiler_warnings(r2["stderr"]),
                "stderr_tail": r2["stderr"][-4000:],
            })
            (output_dir / "build_bm_v5_cpp17.log").write_text(
                r2["stdout"] + "\n--- STDERR ---\n" + r2["stderr"], encoding="utf-8"
            )
        bm_bin = bm_dir / "bilinear_mitm_v5"
        t_bin = bm_dir / "test_bilinear_mitm_v5"
        results["bilinear_mitm_v5"] = {
            "ok": bm_bin.is_file() and (not build_tests or t_bin.is_file()),
            "binary": str(bm_bin) if bm_bin.is_file() else None,
            "test_binary": str(t_bin) if t_bin.is_file() else None,
            "warning_count": attempts[-1]["warning_count"],
            "attempts": attempts,
        }

    def build_tw9():
        tw_bin = build_dir / "triwalk_v9"
        tw_dir = build_dir / "cpp" / "triwalk_v9"
        attempts = []
        tw_cmd1 = [
            "g++", "-O3", "-std=c++20", "-march=native", "-fopenmp", "-pthread",
            "-Wall", "-Wextra", "-Wpedantic", "-Werror",
            "-o", str(tw_bin), "triwalk_cli.cpp",
        ]
        r1 = run_capture(tw_cmd1, cwd=tw_dir, timeout=600)
        attempts.append({
            "attempt": "g++_native_openmp_werror",
            "rc": r1["rc"],
            "elapsed_sec": r1["elapsed_sec"],
            "warning_count": count_compiler_warnings(r1["stderr"]),
            "stderr_tail": r1["stderr"][-2500:],
        })
        if r1["rc"] != 0 or not tw_bin.is_file():
            tw_cmd2 = [
                "g++", "-O3", "-std=c++20", "-fopenmp", "-pthread",
                "-Wall", "-Wextra", "-Wpedantic", "-Werror",
                "-o", str(tw_bin), "triwalk_cli.cpp",
            ]
            r2 = run_capture(tw_cmd2, cwd=tw_dir, timeout=600)
            attempts.append({
                "attempt": "g++_generic_openmp_werror",
                "rc": r2["rc"],
                "elapsed_sec": r2["elapsed_sec"],
                "warning_count": count_compiler_warnings(r2["stderr"]),
                "stderr_tail": r2["stderr"][-2500:],
            })
        results["triwalk_v9"] = {
            "ok": tw_bin.is_file(),
            "binary": str(tw_bin) if tw_bin.is_file() else None,
            "warning_count": attempts[-1]["warning_count"],
            "attempts": attempts,
        }

    th_bm = threading.Thread(target=build_bm_v5)
    th_tw = threading.Thread(target=build_tw9)
    th_bm.start()
    th_tw.start()
    th_bm.join()
    th_tw.join()

    results["all_ok"] = bool(results.get("bilinear_mitm_v5", {}).get("ok") and results.get("triwalk_v9", {}).get("ok"))
    return results


def summarize_telemetry(samples_ts: list, n_gpus: int) -> dict:
    per_gpu = {i: {"mem_used": [], "util_gpu": [], "util_mem": [], "temp": [], "power": []} for i in range(n_gpus)}
    by_phase = {}
    for entry in samples_ts:
        ph = entry.get("phase", "unknown")
        by_phase.setdefault(ph, {i: {"util_gpu": [], "mem_used": []} for i in range(n_gpus)})
        for r in entry.get("gpus", []):
            idx = r["index"]
            if idx in per_gpu:
                per_gpu[idx]["mem_used"].append(r["mem_used_mib"])
                per_gpu[idx]["util_gpu"].append(r["util_gpu_pct"])
                per_gpu[idx]["util_mem"].append(r["util_mem_pct"])
                per_gpu[idx]["temp"].append(r["temp_c"])
                if r.get("power_w") is not None:
                    per_gpu[idx]["power"].append(r["power_w"])
                by_phase[ph][idx]["util_gpu"].append(r["util_gpu_pct"])
                by_phase[ph][idx]["mem_used"].append(r["mem_used_mib"])

    summary = {}
    for idx, d in per_gpu.items():
        if d["mem_used"]:
            summary[f"gpu_{idx}"] = {
                "samples": len(d["mem_used"]),
                "mem_used_peak_mib": round(max(d["mem_used"]), 1),
                "mem_used_median_mib": round(statistics.median(d["mem_used"]), 1),
                "util_gpu_mean_pct": round(statistics.mean(d["util_gpu"]), 1),
                "util_gpu_median_pct": round(statistics.median(d["util_gpu"]), 1),
                "util_gpu_max_pct": round(max(d["util_gpu"]), 1),
                "util_mem_mean_pct": round(statistics.mean(d["util_mem"]), 1),
                "temp_max_c": round(max(d["temp"]), 1),
                "power_mean_w": round(statistics.mean(d["power"]), 1) if d["power"] else None,
            }

    phase_summary = {}
    for ph, gdict in by_phase.items():
        phase_summary[ph] = {}
        for idx, d in gdict.items():
            if d["util_gpu"]:
                phase_summary[ph][f"gpu_{idx}"] = {
                    "samples": len(d["util_gpu"]),
                    "util_gpu_mean_pct": round(statistics.mean(d["util_gpu"]), 1),
                    "mem_used_peak_mib": round(max(d["mem_used"]), 1),
                }
    return {"overall": summary, "by_phase": phase_summary}


def merge_bench_summaries(batch_jsons: list) -> dict:
    """Aggregate summary counters, timing_ms, wins_by_kernel, v4_attribution, and v5_attribution across sub-batches."""
    agg = {
        "batches": len(batch_jsons),
        "puzzles": 0,
        "all_verified": True,
        "gpu_bank_builds": 0,
        "d3_bank_builds": 0,
        "d2_bank_builds": 0,
        "gpu_target_queries": 0,
        "d3_bloom_candidates": 0,
        "d3_false_positives": 0,
        "verified_hits": 0,
        "warm_strict_wins": 0,
        "warm_lateral_moves": 0,
        "warm_joint_wins": 0,
        "warm_pass_c2_wins": 0,
        "e1_wins": 0,
        "e1_d3_wins": 0,
        "e2_wins": 0,
        "e2_d3_wins": 0,
        "warm_peak_decomps": 0,
        "warm_remat_rescues": 0,
        "shared_d1_wins": 0,
        "pk48_init": 0,
        "pk48_final": 0,
        "timing_ms": {},
        "wins_by_kernel": {},
        "ops_saved_by_kernel": {},
        "hits_by_kernel": {},
        "wins_by_rsrc": {},
        "v4_attribution": {},
        "v5_attribution": {},
    }
    scalar_keys = [
        "puzzles", "gpu_bank_builds", "d3_bank_builds", "d2_bank_builds", "gpu_target_queries",
        "d3_bloom_candidates", "d3_false_positives", "verified_hits",
        "warm_strict_wins", "warm_lateral_moves", "warm_joint_wins", "warm_pass_c2_wins",
        "e1_wins", "e1_d3_wins", "e2_wins", "e2_d3_wins", "warm_peak_decomps", "warm_remat_rescues",
        "shared_d1_wins", "pk48_init", "pk48_final",
    ]
    dict_keys = ["timing_ms", "wins_by_kernel", "ops_saved_by_kernel", "hits_by_kernel", "wins_by_rsrc"]
    v5_avg_keys = {"avg_ms_k5", "avg_ms_ediv_k5"}

    for bj in batch_jsons:
        s = bj.get("summary") or {}
        if not s.get("all_verified", False):
            agg["all_verified"] = False
        for k in scalar_keys:
            agg[k] += int(s.get(k, 0) or 0)
        for dk in dict_keys:
            src = s.get(dk) or {}
            for k, v in src.items():
                agg[dk][k] = agg[dk].get(k, 0) + v
        for ak in ("v4_attribution", "v5_attribution"):
            src_a = s.get(ak) or {}
            for k, v in src_a.items():
                if ak == "v5_attribution" and k in v5_avg_keys:
                    continue
                if isinstance(v, dict):
                    sub = agg[ak].setdefault(k, {})
                    for sk, sv in v.items():
                        sub[sk] = sub.get(sk, 0) + sv
                elif isinstance(v, (int, float)):
                    agg[ak][k] = agg[ak].get(k, 0) + v

    if agg["gpu_bank_builds"] > 0:
        agg["mean_build_ms"] = round(agg["timing_ms"].get("build", 0.0) / agg["gpu_bank_builds"], 3)
    if agg["gpu_target_queries"] > 0:
        agg["mean_query_ms"] = round(agg["timing_ms"].get("query", 0.0) / agg["gpu_target_queries"], 3)
        agg["v5_attribution"]["avg_ms_k5"] = round(agg["timing_ms"].get("k5", 0.0) / agg["gpu_target_queries"], 3)
        agg["v5_attribution"]["avg_ms_ediv_k5"] = round(agg["timing_ms"].get("ediv_k5", 0.0) / agg["gpu_target_queries"], 3)
    return agg


def main() -> int:
    t0 = time.perf_counter()
    if len(sys.argv) < 2:
        print("Usage: bm5_lean_56_60b_worker_runner.py <shard_spec.json>", file=sys.stderr)
        return 2

    spec = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    shard_idx = int(spec["shard_index"])
    all_puzzle_ids = list(spec["puzzle_ids"])
    puzzles_csv = Path(spec["puzzles_csv"])
    work_dir = Path(spec["work_dir"])
    output_dir = Path(spec["output_dir"])
    outer_budget = int(spec.get("time_budget_sec", 4800))
    deadline = t0 + max(1200, outer_budget - 180)

    shards_meta = json.loads((work_dir / "shards" / "cohort129_shards.json").read_text(encoding="utf-8"))
    shard_info = shards_meta["shards"][shard_idx]
    gpu_halves = [list(shard_info["gpu0_ids"]), list(shard_info["gpu1_ids"])]
    assert set(gpu_halves[0]) | set(gpu_halves[1]) == set(all_puzzle_ids)

    init_csv = work_dir / "warmstart" / "init_139531.csv"
    if not init_csv.is_file():
        raise FileNotFoundError(f"Missing warm-start CSV: {init_csv}")
    init_map = load_csv_map(init_csv)

    pool_dir = work_dir / "pools"
    extra_pool_csvs = sorted(p for p in pool_dir.glob("*.csv") if p.is_file() and p.stat().st_size > 20) if pool_dir.is_dir() else []

    # 1. Hardware inspection
    smi_full = run_capture(["nvidia-smi"], timeout=30)
    gpu_rows_init = query_nvidia_smi_rows()
    n_gpus = len(gpu_rows_init)
    nvcc_bin = shutil.which("nvcc") or "/usr/local/cuda/bin/nvcc"
    nvcc_ver = run_capture([nvcc_bin, "--version"], timeout=30) if Path(nvcc_bin).exists() else {"stdout": "missing"}
    gxx_ver = run_capture(["g++", "--version"], timeout=30)

    print("=== nvidia-smi ===", flush=True)
    print(smi_full["stdout"], flush=True)
    print(
        f"[runner] TASK-86 bm5_lean_56_60b shard={shard_idx}: n={len(all_puzzle_ids)} "
        f"(gpu0={len(gpu_halves[0])}, gpu1={len(gpu_halves[1])}) n_gpus={n_gpus} extra_pools={len(extra_pool_csvs)}",
        flush=True,
    )
    print(f"[runner] nvcc: {nvcc_ver['stdout'].strip()}", flush=True)
    print(f"[runner] g++: {gxx_ver['stdout'].splitlines()[0] if gxx_ver['stdout'] else ''}", flush=True)
    if n_gpus < 1:
        raise RuntimeError("No CUDA GPUs detected!")

    # 2. Step 0: Remote parallel build of bilinear_mitm_v5 + triwalk_v9
    build_dir = Path("/tmp/build_bm5_lean_56_60b")
    run_unit_tests = (shard_idx == 0)
    print(f"[runner] Compiling bilinear_mitm_v5 (sm_75, build_tests={run_unit_tests}) and triwalk_v9 (-Werror) in parallel...", flush=True)
    build_info = build_binaries_parallel(work_dir, build_dir, puzzles_csv, output_dir, build_tests=run_unit_tests)
    if not build_info["all_ok"]:
        err_stats = {
            "status": "build_failed",
            "shard_index": shard_idx,
            "n_gpus": n_gpus,
            "gpus_init": gpu_rows_init,
            "build_info": build_info,
            "elapsed_sec": round(time.perf_counter() - t0, 2),
        }
        (output_dir / f"shard_{shard_idx}_stats.json").write_text(json.dumps(err_stats, indent=2) + "\n", encoding="utf-8")
        print("[runner] BUILD FAILED!", json.dumps(build_info, indent=2), file=sys.stderr, flush=True)
        return 1

    bm_warns = build_info["bilinear_mitm_v5"]["warning_count"]
    tw_warns = build_info["triwalk_v9"]["warning_count"]
    print(
        f"[runner] Builds OK: bm_v5={build_info['bilinear_mitm_v5']['attempts'][-1]['elapsed_sec']}s (warnings={bm_warns}), "
        f"tw9={build_info['triwalk_v9']['attempts'][-1]['elapsed_sec']}s (warnings={tw_warns})",
        flush=True,
    )

    # 2b. Step 0b (Shard 0): Execute GPU unit test suite ./test_bilinear_mitm_v5
    unit_test_info = {"skipped": not run_unit_tests}
    if run_unit_tests:
        t_bin = build_info["bilinear_mitm_v5"]["test_binary"]
        t_env = os.environ.copy()
        t_env["CUDA_VISIBLE_DEVICES"] = "0"
        ut_log = output_dir / "unit_test_bm_v5.log"
        print("[runner] Running ./test_bilinear_mitm_v5 on GPU 0...", flush=True)
        ut_res = run_logged_proc([t_bin], ut_log, build_dir, timeout_sec=300, env=t_env)
        ut_text = ut_log.read_text(encoding="utf-8", errors="replace") if ut_log.is_file() else ""
        unit_test_info = {
            "skipped": False,
            "rc": ut_res["rc"],
            "elapsed_sec": ut_res["elapsed_sec"],
            "log_file": ut_log.name,
            "tail": ut_text[-2000:],
        }
        print(f"[runner] Unit test DONE rc={ut_res['rc']} elapsed={ut_res['elapsed_sec']}s", flush=True)
        for ln in ut_text.splitlines()[-8:]:
            print("  [ut] " + ln, flush=True)
        if ut_res["rc"] != 0:
            err_stats = {
                "status": "unit_test_failed",
                "shard_index": shard_idx,
                "build_info": build_info,
                "unit_test": unit_test_info,
                "elapsed_sec": round(time.perf_counter() - t0, 2),
            }
            (output_dir / f"shard_{shard_idx}_stats.json").write_text(json.dumps(err_stats, indent=2) + "\n", encoding="utf-8")
            return 1

    # 3. Background nvidia-smi telemetry sampler every 20s
    stop_tel = threading.Event()
    current_phase = {"name": "stage1_bm5_lean_parallel_2xt4"}
    tel_samples_ts = []

    def telemetry_loop():
        while True:
            try:
                rows = query_nvidia_smi_rows()
                tel_samples_ts.append({
                    "t_sec": round(time.perf_counter() - t0, 1),
                    "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "phase": current_phase["name"],
                    "gpus": rows,
                })
            except Exception:
                pass
            if stop_tel.wait(20.0):
                break

    tel_thread = threading.Thread(target=telemetry_loop, daemon=True)
    tel_thread.start()

    run_tmp = Path("/tmp/run_tmp_bm5_lean_56_60b")
    if run_tmp.exists():
        shutil.rmtree(run_tmp)
    run_tmp.mkdir(parents=True, exist_ok=True)

    # 4. Stage 1: bilinear_mitm_v5 (BM v5-Lean, Dense-K5 16M+3M, 60s/p, 8192 MiB Bloom) on 2x T4 parallel
    gpu_worker_reports = {}
    bm_bin = build_info["bilinear_mitm_v5"]["binary"]

    def run_gpu_worker(g_idx: int):
        ids_g = gpu_halves[g_idx]
        cuda_dev = str(g_idx if n_gpus >= 2 else 0)
        w_env = os.environ.copy()
        w_env["CUDA_VISIBLE_DEVICES"] = cuda_dev

        batches = split_chunks(ids_g, BM_SUB_BATCHES)
        base_seed = SHARD_GPU_SEEDS[shard_idx][g_idx]
        gpu_bm_map = {}
        batch_reports = []
        bench_puzzles = []
        bench_jsons = []

        for b_idx, b_ids in enumerate(batches):
            b_seed = base_seed + b_idx * 100
            ids_file = run_tmp / f"gpu{g_idx}_b{b_idx}_ids.txt"
            ids_file.write_text("\n".join(b_ids) + "\n", encoding="utf-8")

            b_csv = output_dir / f"gpu{g_idx}_b{b_idx}_bm5_lean.csv"
            b_bench = output_dir / f"gpu{g_idx}_b{b_idx}_bm5_lean_bench.json"
            b_dir = run_tmp / f"gpu{g_idx}_b{b_idx}_bm5_lean_jsons"
            b_log = output_dir / f"gpu{g_idx}_b{b_idx}_bm5_lean.log"

            cmd = [
                bm_bin,
                "--puzzles", str(puzzles_csv),
                "--warm-start", str(init_csv),
                "--ids", str(ids_file),
                "--out-dir", str(b_dir),
                "--out-csv", str(b_csv),
                "--bench-json", str(b_bench),
                "--warm-only",
                "--lean",
                "--cold-restarts", "0",
                "--no-ediv-k5",
                "--no-pass-c3",
                "--k5-samples", str(BMITM_K5_CORE),
                "--k5-wing-samples", str(BMITM_K5_WING),
                "--seconds-per-puzzle", str(BMITM_SEC),
                "--bloom-mb", str(BMITM_BLOOM_MB),
                "--gpus", "1",
                "--gpu", "0",
                "--k7-mode", BMITM_K7_MODE,
                "--seed", str(b_seed),
            ]
            print(
                f"[gpu{g_idx} batch {b_idx+1}/{len(batches)}] Starting BM v5-Lean: n={len(b_ids)} "
                f"{BMITM_SEC}s/p bloom={BMITM_BLOOM_MB}MiB k5={BMITM_K5_CORE}+{BMITM_K5_WING} "
                f"CUDA_VISIBLE_DEVICES={cuda_dev} seed={b_seed}",
                flush=True,
            )
            rem = max(300, int(deadline - time.perf_counter() - 720))
            res = run_logged_proc(cmd, b_log, build_dir, timeout_sec=rem, env=w_env)

            b_map = load_csv_map(b_csv)
            for pid in b_ids:
                if pid not in b_map:
                    jp = b_dir / f"{pid}.json"
                    if jp.is_file():
                        try:
                            obj = json.loads(jp.read_text(encoding="utf-8"))
                            if isinstance(obj.get("program"), list):
                                b_map[pid] = json.dumps(obj["program"], separators=(",", ":"))
                        except Exception:
                            pass
                if pid not in b_map or program_len(b_map[pid]) > program_len(init_map[pid]):
                    b_map[pid] = init_map[pid]
            write_csv_atomic(b_csv, b_ids, b_map)
            gpu_bm_map.update(b_map)
            write_csv_atomic(output_dir / f"gpu{g_idx}_bm5_lean.csv", [p for p in ids_g if p in gpu_bm_map], gpu_bm_map)

            if b_bench.is_file():
                try:
                    bj = json.loads(b_bench.read_text(encoding="utf-8"))
                    bench_jsons.append(bj)
                    bench_puzzles.extend(bj.get("puzzles", []))
                except Exception:
                    pass

            b_sum = stage_ops_summary(b_ids, b_map, init_map)
            print(
                f"[gpu{g_idx} batch {b_idx+1}/{len(batches)}] DONE rc={res['rc']} elapsed={res['elapsed_sec']}s "
                f"wins={b_sum['strict_wins_vs_init']}/{len(b_ids)} delta={b_sum['monotone_delta_vs_init']}",
                flush=True,
            )
            batch_reports.append({"batch": b_idx, "count": len(b_ids), "seed": b_seed, "proc": res, "ops": b_sum})

        gpu_sum = stage_ops_summary(ids_g, gpu_bm_map, init_map)
        gpu_worker_reports[g_idx] = {
            "gpu_index": g_idx,
            "cuda_visible_devices": cuda_dev,
            "puzzle_count": len(ids_g),
            "batches": batch_reports,
            "ops": gpu_sum,
            "rc": 0 if all(br["proc"]["rc"] == 0 for br in batch_reports) else 1,
            "bench_puzzles": bench_puzzles,
            "bench_jsons": bench_jsons,
        }

    t_gpu0 = time.perf_counter()
    if n_gpus >= 2:
        th0 = threading.Thread(target=run_gpu_worker, args=(0,))
        th1 = threading.Thread(target=run_gpu_worker, args=(1,))
        th0.start()
        th1.start()
        th0.join()
        th1.join()
    else:
        run_gpu_worker(0)
        run_gpu_worker(1)
    gpu_wall_sec = round(time.perf_counter() - t_gpu0, 2)

    # Combine GPU 0 + GPU 1 Stage 1 outputs
    bm5_map = {}
    all_bm_bench_puzzles = []
    all_bm_bench_jsons = []
    for g_idx in (0, 1):
        bm5_map.update(load_csv_map(output_dir / f"gpu{g_idx}_bm5_lean.csv"))
        all_bm_bench_puzzles.extend(gpu_worker_reports[g_idx].pop("bench_puzzles", []))
        all_bm_bench_jsons.extend(gpu_worker_reports[g_idx].pop("bench_jsons", []))

    for pid in all_puzzle_ids:
        if pid not in bm5_map or program_len(bm5_map[pid]) > program_len(init_map[pid]):
            bm5_map[pid] = init_map[pid]

    bm5_csv = output_dir / f"shard_{shard_idx}_bm5_lean.csv"
    write_csv_atomic(bm5_csv, all_puzzle_ids, bm5_map)

    merged_bench_summary = merge_bench_summaries(all_bm_bench_jsons)
    by_pid_bench = {p["id"]: p for p in all_bm_bench_puzzles if isinstance(p, dict) and "id" in p}
    ordered_bench = [by_pid_bench[pid] for pid in all_puzzle_ids if pid in by_pid_bench]
    sample_cfg = all_bm_bench_jsons[0].get("config") if all_bm_bench_jsons else {}
    sample_gpu = all_bm_bench_jsons[0].get("gpu") if all_bm_bench_jsons else {}
    (output_dir / f"shard_{shard_idx}_bm5_lean_bench.json").write_text(
        json.dumps(
            {
                "engine": "bilinear_mitm_v5_lean",
                "shard_index": shard_idx,
                "seconds_per_puzzle": BMITM_SEC,
                "bloom_mb": BMITM_BLOOM_MB,
                "k5_core_samples": BMITM_K5_CORE,
                "k5_wing_samples": BMITM_K5_WING,
                "k7_mode": BMITM_K7_MODE,
                "gpu_wall_sec": gpu_wall_sec,
                "gpu": sample_gpu,
                "config": sample_cfg,
                "summary": merged_bench_summary,
                "puzzles": ordered_bench,
            },
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )

    bm5_sum = stage_ops_summary(all_puzzle_ids, bm5_map, init_map)
    v4a = merged_bench_summary.get("v4_attribution") or {}
    v5a = merged_bench_summary.get("v5_attribution") or {}
    print(
        f"[runner] Stage 1 BM v5-Lean DONE ({gpu_wall_sec}s wall): "
        f"init={bm5_sum['init_total_ops']} -> bm5_lean={bm5_sum['stage_raw_total_ops']} "
        f"(delta={bm5_sum['monotone_delta_vs_init']}, wins={bm5_sum['strict_wins_vs_init']}/{len(all_puzzle_ids)}, "
        f"pk48={merged_bench_summary.get('pk48_init')}->{merged_bench_summary.get('pk48_final')}, "
        f"k5_total={v5a.get('k5_total_wins')}(-{v5a.get('k5_total_ops_saved')}), "
        f"k5_stream={v5a.get('k5_stream_wins')}(-{v5a.get('k5_stream_ops_saved')}, avg={v5a.get('avg_ms_k5')}ms), "
        f"soft_wins={v4a.get('soft_reg_cap_wins')}/{v4a.get('soft_reg_cap_attempts')})",
        flush=True,
    )

    # 5. Stage 2: triwalk_v9 GO config (Move 17F ON, Move 19 soft-reg-cap 52 ON, Move 11 Memetic ON) on 4 CPUs
    current_phase["name"] = "stage2_triwalk_v9_4cpu"
    tw_bin = build_info["triwalk_v9"]["binary"]

    # Seed from strict monotone min(init, bm5_lean), preferring bm5_lean on equal ops (preserves Soft-Reg-Cap decompressions!)
    s2_init_map = {}
    for pid in all_puzzle_ids:
        if pid in bm5_map and program_len(bm5_map[pid]) <= program_len(init_map[pid]):
            s2_init_map[pid] = bm5_map[pid]
        else:
            s2_init_map[pid] = init_map[pid]
    s2_init_csv = run_tmp / "stage2_init.csv"
    write_csv_atomic(s2_init_csv, all_puzzle_ids, s2_init_map)

    pool_paths = [str(init_csv), str(bm5_csv)] + [str(p) for p in extra_pool_csvs]
    pool_csvs_str = ",".join(pool_paths)
    print(f"[runner] Stage 2 Triwalk v9 pool ({len(pool_paths)} CSVs): {[Path(p).name for p in pool_paths]}", flush=True)

    band_by_pid = {}
    for it in shards_meta.get("puzzles", []):
        band_by_pid[it["id"]] = band_of(int(it["max_bits"]))
    for pid in all_puzzle_ids:
        if pid not in band_by_pid:
            band_by_pid[pid] = "56_60"

    tw_map = {}
    tw_batch_reports = []
    tw_band_summaries = {}
    tw_base_seed = SHARD_TW_BASE_SEEDS[shard_idx]

    t_tw0 = time.perf_counter()
    band_seq = 0
    for band in TW_BAND_ORDER:
        band_ids_all = [p for p in all_puzzle_ids if band_by_pid[p] == band]
        if not band_ids_all:
            continue
        band_ids_all.sort(key=lambda p: (-program_len(s2_init_map[p]), p))
        b_seed = tw_base_seed + band_seq * 31
        band_seq += 1
        ids_file = run_tmp / f"tw9_{band}_ids.txt"
        ids_file.write_text("\n".join(band_ids_all) + "\n", encoding="utf-8")
        b_dir = run_tmp / f"tw9_{band}_jsons"
        b_csv = output_dir / f"shard_{shard_idx}_tw9_{band}.csv"
        b_log = output_dir / f"shard_{shard_idx}_tw9_{band}.log"

        cmd = [
            tw_bin,
            "--puzzles", str(puzzles_csv),
            "--init", str(s2_init_csv),
            "--ids", str(ids_file),
            "--seconds-per-puzzle", str(TW_SEC),
            "--threads", str(TW_THREADS),
            "--seed", str(b_seed),
            "--pool-csvs", pool_csvs_str,
            "--out-dir", str(b_dir),
            "--out-csv", str(b_csv),
        ] + TW_PRUNED_FLAGS

        expected_wall = int(((len(band_ids_all) + TW_THREADS - 1) // TW_THREADS) * TW_SEC)
        rem = max(240, int(deadline - time.perf_counter()))
        band_timeout = min(max(900, expected_wall * 2 + 480), rem)
        print(
            f"[tw9 band {band} #{band_seq}] Starting: n={len(band_ids_all)} {TW_SEC}s/p threads={TW_THREADS} "
            f"seed={b_seed} flags={' '.join(TW_PRUNED_FLAGS)} timeout={band_timeout}s",
            flush=True,
        )
        res = run_logged_proc(cmd, b_log, build_dir, timeout_sec=band_timeout)
        b_map = load_csv_map(b_csv)
        for pid in band_ids_all:
            if pid not in b_map:
                jp = b_dir / f"{pid}.json"
                if jp.is_file():
                    try:
                        obj = json.loads(jp.read_text(encoding="utf-8"))
                        if isinstance(obj.get("program"), list):
                            b_map[pid] = json.dumps(obj["program"], separators=(",", ":"))
                    except Exception:
                        pass
            if pid not in b_map or program_len(b_map[pid]) > program_len(s2_init_map[pid]):
                b_map[pid] = s2_init_map[pid]
        write_csv_atomic(b_csv, band_ids_all, b_map)
        tw_map.update(b_map)
        write_csv_atomic(output_dir / f"shard_{shard_idx}_tw9.csv", [p for p in all_puzzle_ids if p in tw_map], tw_map)

        band_summary = None
        sp = b_dir / "summary.json"
        if sp.is_file():
            try:
                band_summary = json.loads(sp.read_text(encoding="utf-8"))
            except Exception:
                band_summary = None
        if band_summary is not None:
            tw_band_summaries[band] = band_summary

        b_sum = stage_ops_summary(band_ids_all, b_map, init_map)
        b_vs_bm = stage_ops_summary(band_ids_all, b_map, bm5_map)
        tel_suffix = ""
        if band_summary:
            tel_suffix = (
                f" 17f={band_summary.get('exact_d2_hits_17f')}/{band_summary.get('exact_d2_accepts_17f')}/{band_summary.get('exact_d2_improves_17f')}"
                f" m19={band_summary.get('soft_cap_rescue_tries')}({band_summary.get('soft_cap_rescued_sched')}+{band_summary.get('soft_cap_rescued_remat')})"
            )
        print(
            f"[tw9 band {band} DONE] rc={res['rc']} elapsed={res['elapsed_sec']}s "
            f"delta_vs_init={b_sum['monotone_delta_vs_init']} delta_vs_bm5={b_vs_bm['monotone_delta_vs_init']} "
            f"tw9_wins_vs_bm5={b_vs_bm['strict_wins_vs_init']}{tel_suffix}",
            flush=True,
        )
        tw_batch_reports.append({
            "band": band,
            "count": len(band_ids_all),
            "seed": b_seed,
            "proc": {"rc": res["rc"], "timed_out": res["timed_out"], "elapsed_sec": res["elapsed_sec"]},
            "ops_vs_init": b_sum,
            "ops_vs_bm5_lean": b_vs_bm,
            "summary": band_summary,
        })

    tw_wall_sec = round(time.perf_counter() - t_tw0, 2)
    tw_csv = output_dir / f"shard_{shard_idx}_tw9.csv"
    write_csv_atomic(tw_csv, all_puzzle_ids, tw_map)
    tw_sum = stage_ops_summary(all_puzzle_ids, tw_map, init_map)
    tw_vs_bm_sum = stage_ops_summary(all_puzzle_ids, tw_map, bm5_map)

    stop_tel.set()
    tel_thread.join(timeout=5.0)
    tel_summary = summarize_telemetry(tel_samples_ts, n_gpus)
    (output_dir / f"shard_{shard_idx}_gpu_telemetry.json").write_text(
        json.dumps({"n_gpus": n_gpus, "interval_sec": 20, "summary": tel_summary, "samples": tel_samples_ts}, indent=2) + "\n",
        encoding="utf-8",
    )

    # 6. Strict per-puzzle monotone min(init_139531, bm5_lean, tw9)
    best_map = {}
    per_puzzle = []
    init_total = bm5_total = tw9_total = best_total = 0
    best_wins = 0
    src_counts = {"init_139531": 0, "bm5_lean": 0, "bm5_lean_v9": 0}

    for pid in all_puzzle_ids:
        il = program_len(init_map[pid])
        bl = program_len(bm5_map[pid]) if pid in bm5_map else il
        tl = program_len(tw_map[pid]) if pid in tw_map else bl
        init_total += il
        bm5_total += bl
        tw9_total += tl

        cands = [
            (tl, 0, "bm5_lean_v9", tw_map.get(pid, init_map[pid])),
            (bl, 1, "bm5_lean", bm5_map.get(pid, init_map[pid])),
            (il, 2, "init_139531", init_map[pid]),
        ]
        cands.sort(key=lambda x: (x[0], x[1]))
        win_len, _, win_src, win_prog = cands[0]
        best_map[pid] = win_prog
        best_total += win_len
        if win_len < il:
            best_wins += 1
            src_counts[win_src] += 1
        else:
            src_counts["init_139531"] += 1

        per_puzzle.append({
            "id": pid,
            "init": il,
            "bm5_lean": bl,
            "bm5_lean_v9": tl,
            "best": win_len,
            "delta_bm5_lean": bl - il,
            "delta_v9_extra": tl - bl,
            "delta_total": win_len - il,
            "best_src": win_src if win_len < il else "tie",
        })

    best_csv = output_dir / f"shard_{shard_idx}_best.csv"
    write_csv_atomic(best_csv, all_puzzle_ids, best_map)

    all_rcs = [
        gpu_worker_reports[0]["rc"],
        gpu_worker_reports[1]["rc"],
        0 if all(r["proc"]["rc"] == 0 for r in tw_batch_reports) else 1,
    ]
    any_fail = any(rc != 0 for rc in all_rcs)
    total_sec = round(time.perf_counter() - t0, 2)

    stats = {
        "status": "completed" if not any_fail else "partial_or_error",
        "shard_index": shard_idx,
        "puzzle_count": len(all_puzzle_ids),
        "n_gpus": n_gpus,
        "gpus_init": gpu_rows_init,
        "nvcc_version": nvcc_ver["stdout"].strip(),
        "gxx_version": gxx_ver["stdout"].splitlines()[0] if gxx_ver["stdout"] else "",
        "build_info": build_info,
        "unit_test": unit_test_info,
        "gpu_wall_sec": gpu_wall_sec,
        "tw9_wall_sec": tw_wall_sec,
        "total_elapsed_sec": total_sec,
        "config": {
            "bm5_lean_sec": BMITM_SEC,
            "bm5_lean_bloom_mb": BMITM_BLOOM_MB,
            "bm5_lean_k5_core": BMITM_K5_CORE,
            "bm5_lean_k5_wing": BMITM_K5_WING,
            "bm5_lean_k7_mode": BMITM_K7_MODE,
            "bm5_lean_flags": [
                "--warm-only", "--lean", "--cold-restarts", "0",
                "--no-ediv-k5", "--no-pass-c3",
                "--k5-samples", str(BMITM_K5_CORE),
                "--k5-wing-samples", str(BMITM_K5_WING),
            ],
            "tw9_sec": TW_SEC,
            "tw9_threads": TW_THREADS,
            "tw9_flags": TW_PRUNED_FLAGS,
            "pool_names": [Path(p).name for p in pool_paths],
        },
        "gpu_workers": gpu_worker_reports,
        "tw9_batches": tw_batch_reports,
        "tw9_band_summaries": tw_band_summaries,
        "bm5_lean_bench_summary": merged_bench_summary,
        "stage_ops": {
            "init_total_ops": init_total,
            "bm5_lean": bm5_sum,
            "tw9_vs_init": tw_sum,
            "tw9_vs_bm5_lean": tw_vs_bm_sum,
            "combined_monotone": {
                "init_total_ops": init_total,
                "best_total_ops": best_total,
                "delta_ops": best_total - init_total,
                "improved_puzzles": best_wins,
                "win_src_counts": src_counts,
            },
        },
        "per_puzzle": per_puzzle,
        "gpu_telemetry_summary": tel_summary,
        "all_rcs": all_rcs,
    }
    (output_dir / f"shard_{shard_idx}_stats.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")

    print(
        f"[runner] SHARD {shard_idx} ALL DONE n={len(all_puzzle_ids)} "
        f"init={init_total} bm5_lean={bm5_total} (d={bm5_total-init_total}) "
        f"tw9={tw9_total} (d={tw9_total-init_total}, extra={tw9_total-bm5_total}) "
        f"best={best_total} (d={best_total-init_total}, wins={best_wins}) "
        f"gpu_wall={gpu_wall_sec}s tw9_wall={tw_wall_sec}s total={total_sec}s rcs={all_rcs}",
        flush=True,
    )
    return 0 if not any_fail else 1


if __name__ == "__main__":
    raise SystemExit(main())
'''


def verify_or_create_snapshot() -> tuple[dict[str, str], dict[str, int]]:
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    src_csv = INIT_SNAP_CSV if INIT_SNAP_CSV.is_file() else WARMSTART_SRC
    if not src_csv.is_file():
        raise FileNotFoundError(f"Missing warm-start CSV: {src_csv}")

    rows: list[tuple[str, str]] = []
    progs: dict[str, str] = {}
    lens: dict[str, int] = {}
    with src_csv.open("r", encoding="utf-8", newline="") as f:
        r = csv.reader(f)
        hdr = next(r, None)
        if hdr != ["id", "program"]:
            raise ValueError(f"Unexpected header in {src_csv}: {hdr}")
        for row in r:
            if len(row) >= 2 and row[0].strip():
                pid = row[0].strip()
                prog = row[1].strip()
                rows.append((pid, prog))
                progs[pid] = prog
                lens[pid] = len(json.loads(prog))

    if len(rows) != 1000:
        raise ValueError(f"Expected 1000 rows in {src_csv}, got {len(rows)}")
    total_ops = sum(lens.values())
    if total_ops != EXPECTED_HEAD_OPS:
        raise ValueError(f"Expected {EXPECTED_HEAD_OPS} total ops in head {src_csv}, got {total_ops}")
    if not INIT_SNAP_CSV.is_file():
        with INIT_SNAP_CSV.open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(["id", "program"])
            w.writerows(rows)
    print(f"[SNAP] Verified {INIT_SNAP_CSV} ({len(rows)} rows, {total_ops} ops)", flush=True)
    return progs, lens


def load_task84_ids() -> set[str]:
    if not TASK84_CSV.is_file():
        raise FileNotFoundError(f"Missing TASK-84 pilot30 CSV: {TASK84_CSV}")
    ids: set[str] = set()
    with TASK84_CSV.open("r", encoding="utf-8", newline="") as f:
        r = csv.reader(f)
        hdr = next(r, None)
        if hdr != ["id", "program"]:
            raise ValueError(f"Unexpected header in {TASK84_CSV}: {hdr}")
        for row in r:
            if len(row) >= 2 and row[0].strip():
                ids.add(row[0].strip())
    if len(ids) != 30:
        raise ValueError(f"Expected 30 TASK-84 IDs, got {len(ids)}")
    return ids


def build_cohort129_shards(init_progs: dict[str, str], init_lens: dict[str, int]) -> dict:
    task84_ids = load_task84_ids()
    meta = json.loads(SCORED_META_PATH.read_text(encoding="utf-8"))["puzzles"]
    puzzles = load_puzzles(str(PUZZLES_CSV))

    unseen_56_60_ind: list[dict] = []
    unseen_56_60_mix: list[dict] = []
    unseen_46_55_pk46: list[dict] = []
    unseen_46_55_ind_other: list[dict] = []

    for pid, puz in sorted(puzzles.items()):
        if pid in task84_ids:
            continue
        m = meta[pid]
        fam = m.get("predicted_family", "")
        if fam not in ("independent", "mixed"):
            continue
        max_bits = max(t.bit_length() for t in puz.targets)
        if max_bits < 46:
            continue

        prog = json.loads(init_progs[pid])
        vr = verify_program(puz, prog, compute_diagnostics=True)
        if not vr.valid:
            raise RuntimeError(f"Invalid warm-start program for {pid}: {vr.error}")
        pk = int(vr.peak_live_regs)

        if max_bits >= 56:
            stratum = "56_60b_ind" if fam == "independent" else "56_60b_mix"
            sub_stratum = (
                ("56_60b_ind_pk48" if pk >= 48 else "56_60b_ind_pk<=47")
                if fam == "independent"
                else "56_60b_mix"
            )
            band = "56_60"
        else:
            stratum = "46_55b_pk>=46" if pk >= 46 else "46_55b_ind_fill"
            sub_stratum = stratum
            band = "46_55"

        rec = {
            "id": pid,
            "family": fam,
            "stratum": stratum,
            "sub_stratum": sub_stratum,
            "band": band,
            "max_bits": max_bits,
            "n_targets": len(puz.targets),
            "target_bits": sum(t.bit_length() for t in puz.targets),
            "ceiling_ratio": round(max(puz.targets) / puz.value_limit, 5),
            "ceiling_band": m.get("ceiling_band", "unknown"),
            "init_len": int(init_lens[pid]),
            "init_peak": pk,
        }

        if max_bits >= 56:
            if fam == "independent":
                unseen_56_60_ind.append(rec)
            else:
                unseen_56_60_mix.append(rec)
        else:
            if pk >= 46:
                unseen_46_55_pk46.append(rec)
            elif fam == "independent":
                unseen_46_55_ind_other.append(rec)

    assert len(unseen_56_60_ind) == 48, f"Expected 48 unseen 56-60b ind, got {len(unseen_56_60_ind)}"
    assert len(unseen_56_60_mix) == 69, f"Expected 69 unseen 56-60b mix, got {len(unseen_56_60_mix)}"

    unseen_46_55_pk46.sort(key=lambda r: (-r["init_peak"], -r["init_len"], r["id"]))
    unseen_46_55_ind_other.sort(key=lambda r: (-r["init_len"], -r["init_peak"], r["id"]))
    sel_46_55 = unseen_46_55_pk46[:12]
    if len(sel_46_55) < 12:
        sel_46_55.extend(unseen_46_55_ind_other[: 12 - len(sel_46_55)])
    assert len(sel_46_55) == 12, f"Expected 12 46-55b puzzles, got {len(sel_46_55)}"

    items = unseen_56_60_ind + unseen_56_60_mix + sel_46_55
    assert len(items) == 129, f"Expected 129 puzzles, got {len(items)}"
    assert len({x["id"] for x in items}) == 129
    assert not ({x["id"] for x in items} & task84_ids), "Cohort overlaps TASK-84!"

    # Sort by descending current ops (-init_len, -init_peak, id) and snake-balance across 4 GPU slots:
    # slots 0,2 -> shard 0 (gpu0=33, gpu1=32 -> 65); slots 1,3 -> shard 1 (gpu0=32, gpu1=32 -> 64)
    items.sort(key=lambda x: (-x["init_len"], -x["init_peak"], x["id"]))
    gpu_buckets: list[list[dict]] = [[], [], [], []]
    for idx, item in enumerate(items):
        blk, pos = divmod(idx, 4)
        slot = pos if (blk % 2 == 0) else (3 - pos)
        gpu_buckets[slot].append(item)

    s0_g0 = [x["id"] for x in gpu_buckets[0]]
    s0_g1 = [x["id"] for x in gpu_buckets[2]]
    s1_g0 = [x["id"] for x in gpu_buckets[1]]
    s1_g1 = [x["id"] for x in gpu_buckets[3]]
    assert len(s0_g0) == 33 and len(s0_g1) == 32 and len(s1_g0) == 32 and len(s1_g1) == 32

    by_id = {x["id"]: x for x in items}
    shards = []
    for s_idx, (g0, g1) in enumerate(((s0_g0, s0_g1), (s1_g0, s1_g1))):
        s_ids = g0 + g1
        shards.append({
            "shard_index": s_idx,
            "count": len(s_ids),
            "init_ops": sum(init_lens[pid] for pid in s_ids),
            "gpu0_ids": g0,
            "gpu0_ops": sum(init_lens[pid] for pid in g0),
            "gpu1_ids": g1,
            "gpu1_ops": sum(init_lens[pid] for pid in g1),
            "puzzle_ids": s_ids,
            "strata": dict(sorted(Counter(by_id[pid]["stratum"] for pid in s_ids).items())),
            "peaks": dict(sorted(Counter(str(by_id[pid]["init_peak"]) for pid in s_ids).items())),
        })

    spec = {
        "cohort_rule": "ALL 117 unseen 56-60b ind+mix (48 ind + 69 mix) + 12 unseen pk>=46 46-55b ind+mix (disjoint from TASK-84 & TASK-85)",
        "total_puzzles": len(items),
        "init_total_ops": sum(x["init_len"] for x in items),
        "total_targets": sum(x["n_targets"] for x in items),
        "strata": dict(sorted(Counter(x["stratum"] for x in items).items())),
        "sub_strata": dict(sorted(Counter(x["sub_stratum"] for x in items).items())),
        "peaks": dict(sorted(Counter(str(x["init_peak"]) for x in items).items())),
        "excluded_task84_count": len(task84_ids),
        "all_ids": [x["id"] for x in items],
        "shards": shards,
        "puzzles": items,
    }
    SHARDS_JSON.write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")
    return spec


def write_merged_filtered_csv(srcs: list[Path], dst: Path, allowed_ids: list[str]) -> int:
    allowed = set(allowed_ids)
    progs: dict[str, tuple[int, str]] = {}
    for src in srcs:
        if not src.is_file():
            raise FileNotFoundError(f"Missing pool CSV: {src}")
        with src.open("r", encoding="utf-8", newline="") as f:
            r = csv.reader(f)
            hdr = next(r, None)
            if not hdr:
                continue
            for row in r:
                if len(row) >= 2 and row[0].strip() in allowed:
                    pid = row[0].strip()
                    pstr = row[1].strip()
                    plen = len(json.loads(pstr))
                    if pid not in progs or plen < progs[pid][0]:
                        progs[pid] = (plen, pstr)
    written = 0
    with dst.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["id", "program"])
        for pid in allowed_ids:
            if pid in progs:
                w.writerow([pid, progs[pid][1]])
                written += 1
    return written


def prepare_snapshot(shards_spec: dict) -> dict:
    if SNAP_DIR.exists():
        shutil.rmtree(SNAP_DIR)

    for rel in (
        "cuda/bilinear_mitm_v5",
        "cpp/include",
        "cpp/scheduler",
        "cpp/triwalk_v9",
        "warmstart",
        "pools",
        "shards",
    ):
        (SNAP_DIR / rel).mkdir(parents=True, exist_ok=True)

    # 1. Clean-room cuda/bilinear_mitm_v5 sources + unit tests ONLY
    v5_files = (
        "Makefile",
        "arith_utils.hpp",
        "bilinear_oracle.cuh",
        "bilinear_oracle.cu",
        "bilinear_solver.hpp",
        "bilinear_solver.cpp",
        "io_csv.hpp",
        "main.cpp",
        "ssa_sched.hpp",
        "test_bilinear_mitm_v5.cpp",
    )
    for fname in v5_files:
        src = WORKSPACE_ROOT / "cuda/bilinear_mitm_v5" / fname
        if not src.is_file():
            raise FileNotFoundError(f"Missing bilinear_mitm_v5 source: {src}")
        shutil.copy2(src, SNAP_DIR / "cuda/bilinear_mitm_v5" / fname)

    # 2. Shared headers + ALL cpp/triwalk_v9 sources (except unit-test main)
    shutil.copy2(WORKSPACE_ROOT / "cpp/include/verifier.hpp", SNAP_DIR / "cpp/include/verifier.hpp")
    shutil.copy2(WORKSPACE_ROOT / "cpp/scheduler/reg_sched.hpp", SNAP_DIR / "cpp/scheduler/reg_sched.hpp")
    shutil.copy2(WORKSPACE_ROOT / "cpp/scheduler/Makefile", SNAP_DIR / "cpp/scheduler/Makefile")

    tw9_src = WORKSPACE_ROOT / "cpp/triwalk_v9"
    copied_tw9 = 0
    for p in sorted(tw9_src.iterdir()):
        if p.is_file() and (p.name == "Makefile" or (p.suffix in (".hpp", ".cpp") and p.name != "test_triwalk.cpp")):
            shutil.copy2(p, SNAP_DIR / "cpp/triwalk_v9" / p.name)
            copied_tw9 += 1
    if copied_tw9 < 15:
        raise RuntimeError(f"Unexpectedly few triwalk_v9 sources copied: {copied_tw9}")

    # 3. Filtered 129-row warmstart + 8 diverse historical pool CSVs (NO competition data/puzzles.csv!)
    all_ids = shards_spec["all_ids"]
    init_n = write_merged_filtered_csv([INIT_SNAP_CSV], SNAP_DIR / "warmstart/init_139531.csv", all_ids)
    assert init_n == 129, f"Expected 129 warmstart rows, got {init_n}"

    pool_summary = {}
    for pname, src_paths in DIVERSE_POOL_GROUPS:
        dst = SNAP_DIR / "pools" / pname
        cnt = write_merged_filtered_csv(src_paths, dst, all_ids)
        if cnt == 0:
            dst.unlink(missing_ok=True)
        pool_summary[pname] = {
            "sources": [str(p.relative_to(WORKSPACE_ROOT)) for p in src_paths],
            "rows": cnt,
        }

    shutil.copy2(SHARDS_JSON, SNAP_DIR / "shards/cohort129_shards.json")

    runner_path = SNAP_DIR / "bm5_lean_56_60b_worker_runner.py"
    runner_path.write_text(WORKER_RUNNER_SRC, encoding="utf-8")
    runner_path.chmod(0o755)
    return pool_summary


def check_live_gpu_concurrency(username: str) -> list[tuple[str, str]]:
    import kaggle

    ks = kaggle.api.kernels_list(user=username, page_size=20, sort_by="dateRun")
    active = []
    cpu_hints = ("triwalk", "v9-", "tw8-", "tw6-", "cpsat", "lns", "-cpu-")
    for k in ks:
        ref = getattr(k, "ref", "")
        low = ref.lower()
        if any(h in low for h in cpu_hints) and "gpu" not in low and "bm" not in low:
            continue
        try:
            st = str(kaggle.api.kernels_status(ref).status)
        except Exception:
            continue
        if "RUNNING" in st.upper() or "QUEUED" in st.upper():
            active.append((ref, st))
    return active


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--skip-package", action="store_true")
    parser.add_argument("--accelerator", default="NvidiaTeslaT4")
    args = parser.parse_args()

    username = get_username()
    dataset_ref = f"{username}/{DATASET_SLUG}"

    quota_before = get_quota_summary()
    print(
        f"[QUOTA BEFORE] GPU used={quota_before['resources']['GPU']['used_hours']}h "
        f"remaining={quota_before['resources']['GPU']['remaining_hours']}h",
        flush=True,
    )

    if not args.dry_run:
        active_gpu = check_live_gpu_concurrency(username)
        print(f"[CONCURRENCY CHECK] Active GPU kernels ({len(active_gpu)}): {active_gpu}", flush=True)
        if len(active_gpu) > 0:
            raise RuntimeError(
                f"GPU concurrency guard: {len(active_gpu)} GPU kernels already active ({active_gpu}); "
                "need both GPU slots free for 2 concurrent shards!"
            )

    init_progs, init_lens = verify_or_create_snapshot()
    shards_spec = build_cohort129_shards(init_progs, init_lens)
    print(
        f"[COHORT129] n={shards_spec['total_puzzles']} total_ops={shards_spec['init_total_ops']} "
        f"targets={shards_spec['total_targets']} strata={shards_spec['strata']} sub_strata={shards_spec['sub_strata']} "
        f"peaks={shards_spec['peaks']}",
        flush=True,
    )
    for sh in shards_spec["shards"]:
        print(
            f"  shard {sh['shard_index']}: n={sh['count']} ops={sh['init_ops']} "
            f"(gpu0={len(sh['gpu0_ids'])}/{sh['gpu0_ops']}ops, gpu1={len(sh['gpu1_ids'])}/{sh['gpu1_ops']}ops) "
            f"strata={sh['strata']}",
            flush=True,
        )

    pkg_info = None
    pool_summary = None
    if not args.skip_package:
        pool_summary = prepare_snapshot(shards_spec)
        print(f"[POOLS] {json.dumps(pool_summary)}", flush=True)
        staged = build_staged_dataset(
            slug=DATASET_SLUG,
            title=DATASET_TITLE,
            username=username,
            includes=["cuda", "cpp", "warmstart", "pools", "shards", "bm5_lean_56_60b_worker_runner.py"],
            workspace_root=SNAP_DIR,
        )
        print(
            f"[PKG] staged {staged['file_count']} files, {staged['tar_bytes']} bytes, "
            f"sha256={staged['tar_sha256'][:16]}...",
            flush=True,
        )
        if not args.dry_run:
            pushed = push_private_dataset(
                stage_dir=Path(str(staged["stage_dir"])),
                dataset_ref=dataset_ref,
                version_notes="TASK-86 BM v5-Lean (Dense-K5 16M+3M, Soft-Reg-Cap<=54) + Triwalk v9 GO on 129 unseen 46-60b ind+mix from init_139531",
                wait_ready=True,
                wait_timeout=180,
            )
            if not pushed.get("is_private"):
                raise RuntimeError(f"SECURITY FAILURE: dataset {dataset_ref} is not private!")
            print(
                f"[PKG] pushed PRIVATE {dataset_ref} v{pushed['version_number']} "
                f"status={pushed['status']} upload={pushed['upload_sec']}s wait={pushed['ready_wait_sec']}s",
                flush=True,
            )
            pkg_info = {"staged": staged, "pushed": pushed}
        else:
            pkg_info = {"staged": staged, "pushed": None}

    workers = []
    for sh in shards_spec["shards"]:
        s_idx = sh["shard_index"]
        k_slug = f"{KERNEL_PREFIX}-{s_idx:02d}"
        kernel_ref = f"{username}/{k_slug}"
        worker_dir = DEFAULT_GENERATED_DIR / BATCH_ID / f"worker_{s_idx:02d}"
        worker_dir.mkdir(parents=True, exist_ok=True)

        run_cmd = "python3 /tmp/santa_work/bm5_lean_56_60b_worker_runner.py {shard_spec}"
        worker_cfg = {
            "batch_id": BATCH_ID,
            "shard_index": s_idx,
            "num_shards": 2,
            "split": f"bm5_lean_56_60b_s{s_idx:02d}",
            "puzzle_ids": sh["puzzle_ids"],
            "mode": "gpu",
            "threads": 4,
            "time_budget_sec": 4800,
            "build_timeout_sec": 600,
            "competition_slug": COMPETITION_SLUG,
            "dataset_ref": dataset_ref,
            "build_cmd": "",
            "run_cmd": run_cmd,
        }
        (worker_dir / "worker.py").write_text(render_worker_script(worker_cfg), encoding="utf-8")

        meta = {
            "id": kernel_ref,
            "title": slugify_title_from_slug(k_slug),
            "code_file": "worker.py",
            "language": "python",
            "kernel_type": "script",
            "is_private": True,
            "enable_gpu": True,
            "enable_tpu": False,
            "enable_internet": False,
            "machine_shape": args.accelerator,
            "dataset_sources": [dataset_ref],
            "competition_sources": [COMPETITION_SLUG],
            "kernel_sources": [],
            "model_sources": [],
        }
        enforce_private_kernel_metadata(meta)
        (worker_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

        w_rec = {
            "shard_index": s_idx,
            "kernel_ref": kernel_ref,
            "worker_dir": str(worker_dir),
            "puzzle_ids": sh["puzzle_ids"],
            "count": sh["count"],
            "init_ops": sh["init_ops"],
            "version_number": None,
            "server_privacy_check": None,
            "completed": False,
            "failed": False,
        }

        if not args.dry_run:
            import kaggle

            t_p = time.perf_counter()
            resp = kaggle.api.kernels_push(
                str(worker_dir),
                timeout=None,
                acc=args.accelerator,
                no_run=False,
            )
            push_sec = round(time.perf_counter() - t_p, 3)
            if resp is None or getattr(resp, "error", None):
                raise RuntimeError(f"Failed to push {kernel_ref}: {getattr(resp, 'error', 'unknown')}")
            ver = getattr(resp, "versionNumber", None) or getattr(resp, "version_number", None)
            srv = verify_kernel_private_on_server(kernel_ref)
            if not srv.get("is_private"):
                raise RuntimeError(f"SECURITY FAILURE: kernel {kernel_ref} is not private on server! {srv}")
            if not srv.get("enable_gpu", True) or srv.get("enable_internet", False):
                raise RuntimeError(f"CONFIG FAILURE on server for {kernel_ref}: {srv}")
            w_rec["version_number"] = ver
            w_rec["push_sec"] = push_sec
            w_rec["server_privacy_check"] = srv
            print(
                f"[KERNEL] pushed PRIVATE {kernel_ref} v{ver} ({push_sec}s) "
                f"server_check={srv} acc={args.accelerator}",
                flush=True,
            )
        else:
            print(f"[DRY-RUN] kernel metadata verified private for {kernel_ref}", flush=True)

        workers.append(w_rec)

    manifest = {
        "batch_id": BATCH_ID,
        "task_id": "TASK-86",
        "experiment_id": "EXP-080_bm5_lean_56_60b",
        "created_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "dry_run": args.dry_run,
        "dataset_ref": dataset_ref,
        "init_snapshot_csv": str(INIT_SNAP_CSV),
        "shards_json": str(SHARDS_JSON),
        "pool_summary": pool_summary,
        "quota_before": quota_before,
        "package_info": pkg_info,
        "workers": workers,
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[MANIFEST] saved {MANIFEST_PATH}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
