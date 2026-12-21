#!/usr/bin/env python3
"""Prepare & launch TASK-82 Wave 20 Multi-Basin Cold Reseeding 50-puzzle 56-60b scale run:
  - Frozen head: submissions/cleanroom_wave8_current.csv (139,755 ops)
  - Cohort: 50 unseen 56-60b puzzles (46 remaining independent + 3 pk48 mixed + 1 top pk47 mixed),
            100% >=56b and 100% disjoint from TASK-80 (pilot20) & TASK-81 (<=55b CPU sweep).
            Sorted by descending current ops and snake-balanced across 2 shards (25 + 25),
            and within each shard snake-balanced across GPU 0 (13) and GPU 1 (12).
  - Private dataset: cataluna84/santa-2026-cold-basin-scale50
  - 2 Concurrent Private 2x Tesla T4 Kaggle GPU kernels (~0.62h/shard, ~1.25-1.30h total):
      Step 0:  Parallel 0-warning build of gpu_synth_v2 (sm_75) + bilinear_mitm_v4 (sm_75)
               + triwalk_v9 (-Werror); parallel GPU unit tests + CLI check on shard 0.
      Stage 1: gpu_synth_v2 (55s/p, 4096 MiB Bloom, seed 202612160+shard, --top-k 3 --emit-elites-dir)
               -> diverse cold basins C0, C1, C2 (peak <= 44).
      Stage 2: BM v4-Lean (--warm-only --lean, 8192 MiB Bloom):
               Pass 2a: C0 at 45s/p -> C0*
               Pass 2b: C1 at 35s/p -> C1*
      Stage 3: Triwalk v9 GO config (4 CPU threads, --no-17d --no-17e --no-move18 + 56-60b band flags):
               TW9_B (25s/p): init=best(C0*, C1*), pool=[warm_139755, C0*, C1*, C2]
               TW9_A (20s/p): init=warm_139755,    pool=[warm_139755, C0*, C1*, C2]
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

DATASET_SLUG = "santa-2026-cold-basin-scale50"
DATASET_TITLE = "Santa 2026 Cold Basin Scale50 Bundle"
BATCH_ID = "cold_basin_scale50"
KERNEL_PREFIX = "santa-2026-cold-basin-scale50"
NUM_SHARDS = 2

RUN_DIR = WORKSPACE_ROOT / "runs/kaggle_cold_basin_scale50"
INIT_SNAP_CSV = RUN_DIR / "init_139755.csv"
COHORT_JSON = RUN_DIR / "scale50_cohort.json"
MANIFEST_PATH = RUN_DIR / "batch_manifest.json"

SNAP_DIR = WORKSPACE_ROOT / "kaggle_ops/staging/cold_basin_scale50_snapshot"
WARMSTART_SRC = WORKSPACE_ROOT / "submissions/cleanroom_wave8_current.csv"
PILOT20_EXCL_CSV = WORKSPACE_ROOT / "runs/kaggle_cold_basin_v2_bm4_v9_pilot20/cold_basin_pilot20_best.csv"
PUZZLES_CSV = WORKSPACE_ROOT / "data/puzzles.csv"
SCORED_META_PATH = WORKSPACE_ROOT / "benchmarks/scored_metadata.json"

EXPECTED_HEAD_OPS = 139755

WORKER_RUNNER_SRC = r'''#!/usr/bin/env python3
"""Private Kaggle 2x Tesla T4 GPU worker runner for TASK-82 (Wave 20 Cold Basin Scale50):
  Step 0:  Parallel 0-warning build of cuda/gpu_synth_v2 (sm_75), cuda/bilinear_mitm_v4 (sm_75),
           and cpp/triwalk_v9 (-Werror); parallel GPU unit tests + CLI check on shard 0.
  Stage 1: gpu_synth_v2 (55s/p, 4096 MiB Bloom, fresh per-shard seed 202612160+shard,
           --top-k 3 --emit-elites-dir) on 2x T4 parallel -> C0, C1, C2.
  Stage 2: bilinear_mitm_v4 (--warm-only --lean, 8192 MiB Bloom) on 2x T4 parallel:
           Pass 2a: polish C0 at 45s/p -> C0*
           Pass 2b: polish C1 at 35s/p -> C1*
  Stage 3: triwalk_v9 GO config (4 CPU threads, --no-17d --no-17e --no-move18 + 56-60b flags):
           TW9_B (25s/p): init=best(C0*, C1*), pool=[warm_139755, C0*, C1*, C2]
           TW9_A (20s/p): init=warm_139755,    pool=[warm_139755, C0*, C1*, C2]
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

GS_SEC = 55
GS_BLOOM_MB = 4096
GS_SEED_BASE = 202612160
GS_TOP_K = 3

BM_C0_SEC = 45
BM_C1_SEC = 35
BM_BLOOM_MB = 8192
BM_K7_MODE = "fast"

TW_B_SEC = 25
TW_A_SEC = 20
TW_THREADS = 4
TW_FLAGS_56_60 = [
    "--no-mitm3",
    "--no-internal-lll",
    "--no-midtree-rr",
    "--no-move18",
    "--no-17d",
    "--no-17e",
    "--no-hub-insert",
]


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


def stage_ops_summary(ordered_ids: list, stage_map: dict, ref_map: dict) -> dict:
    present = 0
    ref_sum = 0
    stage_sum = 0
    strict_wins = 0
    ties = 0
    worse = 0
    best_vs_ref_sum = 0
    for pid in ordered_ids:
        rl = program_len(ref_map[pid])
        ref_sum += rl
        if pid in stage_map:
            present += 1
            sl = program_len(stage_map[pid])
            stage_sum += sl
            best_vs_ref_sum += min(rl, sl)
            if sl < rl:
                strict_wins += 1
            elif sl == rl:
                ties += 1
            else:
                worse += 1
        else:
            best_vs_ref_sum += rl
    return {
        "present": present,
        "expected": len(ordered_ids),
        "ref_total_ops": ref_sum,
        "stage_raw_total_ops": stage_sum if present == len(ordered_ids) else None,
        "raw_delta_vs_ref": (stage_sum - ref_sum) if present == len(ordered_ids) else None,
        "monotone_vs_ref_ops": best_vs_ref_sum,
        "monotone_delta_vs_ref": best_vs_ref_sum - ref_sum,
        "strict_wins_vs_ref": strict_wins,
        "ties_vs_ref": ties,
        "worse_vs_ref": worse,
    }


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


def build_all_binaries_parallel(
    work_dir: Path, build_dir: Path, puzzles_csv: Path, output_dir: Path, build_tests: bool
) -> dict:
    if build_dir.exists():
        shutil.rmtree(build_dir)
    build_dir.mkdir(parents=True, exist_ok=True)
    shutil.copytree(work_dir / "cuda", build_dir / "cuda")
    shutil.copytree(work_dir / "cpp", build_dir / "cpp")

    data_dir = build_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    os.symlink(str(puzzles_csv), str(data_dir / "puzzles.csv"))

    results = {}

    def build_gs_v2():
        gs_dir = build_dir / "cuda" / "gpu_synth_v2"
        targets = ["gpu_synth_v2", "test_gpu_synth_v2"] if build_tests else ["gpu_synth_v2"]
        attempts = []
        r1 = run_capture(["make", "-C", str(gs_dir), "CUDA_ARCH=sm_75", "-j2"] + targets, cwd=build_dir, timeout=600)
        attempts.append({
            "attempt": "make_cpp20_sm75",
            "rc": r1["rc"],
            "elapsed_sec": r1["elapsed_sec"],
            "warning_count": count_compiler_warnings(r1["stderr"]),
            "stderr_tail": r1["stderr"][-4000:],
        })
        (output_dir / "build_gpu_synth_v2.log").write_text(r1["stdout"] + "\n--- STDERR ---\n" + r1["stderr"], encoding="utf-8")
        want_ok = (gs_dir / "gpu_synth_v2").is_file() and (not build_tests or (gs_dir / "test_gpu_synth_v2").is_file())
        if r1["rc"] != 0 or not want_ok:
            run_capture(["make", "-C", str(gs_dir), "clean"], cwd=build_dir, timeout=60)
            r2 = run_capture(
                [
                    "make", "-C", str(gs_dir), "CUDA_ARCH=sm_75",
                    "NVCC_FLAGS=-O3 -std=c++17 -arch=sm_75 -Xcompiler -Wall,-Wextra -isystem ../../cpp/include -isystem ../../cpp/scheduler -I.",
                    "-j2",
                ] + targets,
                cwd=build_dir, timeout=600,
            )
            attempts.append({
                "attempt": "make_nvcc_cpp17_sm75",
                "rc": r2["rc"],
                "elapsed_sec": r2["elapsed_sec"],
                "warning_count": count_compiler_warnings(r2["stderr"]),
                "stderr_tail": r2["stderr"][-4000:],
            })
            (output_dir / "build_gpu_synth_v2_cpp17.log").write_text(r2["stdout"] + "\n--- STDERR ---\n" + r2["stderr"], encoding="utf-8")
        gs_bin = gs_dir / "gpu_synth_v2"
        t_bin = gs_dir / "test_gpu_synth_v2"
        results["gpu_synth_v2"] = {
            "ok": gs_bin.is_file() and (not build_tests or t_bin.is_file()),
            "binary": str(gs_bin) if gs_bin.is_file() else None,
            "test_binary": str(t_bin) if t_bin.is_file() else None,
            "warning_count": attempts[-1]["warning_count"],
            "attempts": attempts,
        }

    def build_bm_v4():
        bm_dir = build_dir / "cuda" / "bilinear_mitm_v4"
        targets = ["bilinear_mitm_v4", "test_bilinear_mitm_v4"] if build_tests else ["bilinear_mitm_v4"]
        attempts = []
        r1 = run_capture(["make", "-C", str(bm_dir), "CUDA_ARCH=sm_75", "-j2"] + targets, cwd=build_dir, timeout=600)
        attempts.append({
            "attempt": "make_cpp20_sm75",
            "rc": r1["rc"],
            "elapsed_sec": r1["elapsed_sec"],
            "warning_count": count_compiler_warnings(r1["stderr"]),
            "stderr_tail": r1["stderr"][-4000:],
        })
        (output_dir / "build_bm_v4.log").write_text(r1["stdout"] + "\n--- STDERR ---\n" + r1["stderr"], encoding="utf-8")
        want_ok = (bm_dir / "bilinear_mitm_v4").is_file() and (not build_tests or (bm_dir / "test_bilinear_mitm_v4").is_file())
        if r1["rc"] != 0 or not want_ok:
            run_capture(["make", "-C", str(bm_dir), "clean"], cwd=build_dir, timeout=60)
            r2 = run_capture(
                ["make", "-C", str(bm_dir), "CUDA_ARCH=sm_75", "NVCC_FLAGS=-O3 -std=c++17 -arch=sm_75 -Xcompiler -Wall,-Wextra", "-j2"] + targets,
                cwd=build_dir, timeout=600,
            )
            attempts.append({
                "attempt": "make_nvcc_cpp17_sm75",
                "rc": r2["rc"],
                "elapsed_sec": r2["elapsed_sec"],
                "warning_count": count_compiler_warnings(r2["stderr"]),
                "stderr_tail": r2["stderr"][-4000:],
            })
            (output_dir / "build_bm_v4_cpp17.log").write_text(r2["stdout"] + "\n--- STDERR ---\n" + r2["stderr"], encoding="utf-8")
        bm_bin = bm_dir / "bilinear_mitm_v4"
        t_bin = bm_dir / "test_bilinear_mitm_v4"
        results["bilinear_mitm_v4"] = {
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

    threads = [
        threading.Thread(target=build_gs_v2),
        threading.Thread(target=build_bm_v4),
        threading.Thread(target=build_tw9),
    ]
    for th in threads:
        th.start()
    for th in threads:
        th.join()

    results["all_ok"] = all(
        results.get(k, {}).get("ok") for k in ("gpu_synth_v2", "bilinear_mitm_v4", "triwalk_v9")
    )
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


def merge_bm_bench_summaries(batch_jsons: list) -> dict:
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
        "pk48_init": 0,
        "pk48_final": 0,
        "timing_ms": {},
        "wins_by_kernel": {},
        "ops_saved_by_kernel": {},
        "hits_by_kernel": {},
        "wins_by_rsrc": {},
        "v4_attribution": {},
    }
    scalar_keys = [
        "puzzles", "gpu_bank_builds", "d3_bank_builds", "d2_bank_builds", "gpu_target_queries",
        "d3_bloom_candidates", "d3_false_positives", "verified_hits",
        "warm_strict_wins", "warm_lateral_moves", "warm_joint_wins", "warm_pass_c2_wins",
        "e1_wins", "e1_d3_wins", "e2_wins", "e2_d3_wins", "warm_peak_decomps", "warm_remat_rescues",
        "pk48_init", "pk48_final",
    ]
    dict_keys = ["timing_ms", "wins_by_kernel", "ops_saved_by_kernel", "hits_by_kernel", "wins_by_rsrc"]
    for bj in batch_jsons:
        s = bj.get("summary") or {}
        if not s.get("all_verified", False):
            agg["all_verified"] = False
        for k in scalar_keys:
            agg[k] += int(s.get(k, 0) or 0)
        for dk in dict_keys:
            for k, v in (s.get(dk) or {}).items():
                agg[dk][k] = agg[dk].get(k, 0) + v
        for k, v in (s.get("v4_attribution") or {}).items():
            if isinstance(v, dict):
                sub = agg["v4_attribution"].setdefault(k, {})
                for sk, sv in v.items():
                    sub[sk] = sub.get(sk, 0) + sv
            elif isinstance(v, (int, float)):
                agg["v4_attribution"][k] = agg["v4_attribution"].get(k, 0) + v
    if agg["gpu_bank_builds"] > 0:
        agg["mean_build_ms"] = round(agg["timing_ms"].get("build", 0.0) / agg["gpu_bank_builds"], 3)
    if agg["gpu_target_queries"] > 0:
        agg["mean_query_ms"] = round(agg["timing_ms"].get("query", 0.0) / agg["gpu_target_queries"], 3)
    return agg


def main() -> int:
    t0 = time.perf_counter()
    if len(sys.argv) < 2:
        print("Usage: cold_basin_scale50_worker_runner.py <shard_spec.json>", file=sys.stderr)
        return 2

    spec = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    shard_index = int(spec["shard_index"])
    all_puzzle_ids = list(spec["puzzle_ids"])
    puzzles_csv = Path(spec["puzzles_csv"])
    work_dir = Path(spec["work_dir"])
    output_dir = Path(spec["output_dir"])
    outer_budget = int(spec.get("time_budget_sec", 4200))
    deadline = t0 + max(1800, outer_budget - 180)

    cohort_meta = json.loads((work_dir / "shards" / "scale50_cohort.json").read_text(encoding="utf-8"))
    shard_info = cohort_meta["shards"][shard_index]
    gpu_halves = [list(shard_info["gpu0_ids"]), list(shard_info["gpu1_ids"])]
    assert set(gpu_halves[0]) | set(gpu_halves[1]) == set(all_puzzle_ids)

    gs_seed = GS_SEED_BASE + shard_index
    bm_c0_seeds = {0: 91101 + shard_index * 1000, 1: 91151 + shard_index * 1000}
    bm_c1_seeds = {0: 91201 + shard_index * 1000, 1: 91251 + shard_index * 1000}
    tw_b_seed = 96201 + shard_index * 1000
    tw_a_seed = 96101 + shard_index * 1000

    warm_csv = work_dir / "warmstart" / "init_139755.csv"
    if not warm_csv.is_file():
        raise FileNotFoundError(f"Missing warm-start CSV: {warm_csv}")
    warm_map = load_csv_map(warm_csv)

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
        f"[runner] TASK-82 cold_basin_scale50 shard={shard_index}: n={len(all_puzzle_ids)} "
        f"(gpu0={len(gpu_halves[0])}, gpu1={len(gpu_halves[1])}) n_gpus={n_gpus} gs_seed={gs_seed}",
        flush=True,
    )
    print(f"[runner] nvcc: {nvcc_ver['stdout'].strip()}", flush=True)
    print(f"[runner] g++: {gxx_ver['stdout'].splitlines()[0] if gxx_ver['stdout'] else ''}", flush=True)
    if n_gpus < 1:
        raise RuntimeError("No CUDA GPUs detected!")

    # 2. Step 0: Parallel remote build (unit tests only on shard 0)
    run_unit_tests = (shard_index == 0)
    build_dir = Path(f"/tmp/build_cold_basin_scale50_s{shard_index}")
    print(
        f"[runner] Compiling gpu_synth_v2 (sm_75), bilinear_mitm_v4 (sm_75), triwalk_v9 (-Werror) "
        f"in parallel (build_tests={run_unit_tests})...",
        flush=True,
    )
    build_info = build_all_binaries_parallel(work_dir, build_dir, puzzles_csv, output_dir, build_tests=run_unit_tests)
    if not build_info["all_ok"]:
        err_stats = {
            "status": "build_failed",
            "shard_index": shard_index,
            "n_gpus": n_gpus,
            "gpus_init": gpu_rows_init,
            "build_info": build_info,
            "elapsed_sec": round(time.perf_counter() - t0, 2),
        }
        (output_dir / f"shard_{shard_index:02d}_stats.json").write_text(json.dumps(err_stats, indent=2) + "\n", encoding="utf-8")
        print("[runner] BUILD FAILED!", json.dumps(build_info, indent=2), file=sys.stderr, flush=True)
        return 1

    print(
        f"[runner] Builds OK: "
        f"gs_v2={build_info['gpu_synth_v2']['attempts'][-1]['elapsed_sec']}s (warn={build_info['gpu_synth_v2']['warning_count']}), "
        f"bm_v4={build_info['bilinear_mitm_v4']['attempts'][-1]['elapsed_sec']}s (warn={build_info['bilinear_mitm_v4']['warning_count']}), "
        f"tw9={build_info['triwalk_v9']['attempts'][-1]['elapsed_sec']}s (warn={build_info['triwalk_v9']['warning_count']})",
        flush=True,
    )

    # 2b. Step 0b: Parallel GPU unit tests + CLI --emit-elites-dir verification (shard 0 only)
    unit_tests = {"skipped_on_shard": shard_index} if not run_unit_tests else {}
    if run_unit_tests:
        def run_gs_tests():
            t_env = os.environ.copy()
            t_env["CUDA_VISIBLE_DEVICES"] = "0"
            ut_log = output_dir / "unit_test_gpu_synth_v2.log"
            gs_cwd = build_dir / "cuda" / "gpu_synth_v2"
            ut_res = run_logged_proc([build_info["gpu_synth_v2"]["test_binary"]], ut_log, gs_cwd, timeout_sec=300, env=t_env)
            ut_text = ut_log.read_text(encoding="utf-8", errors="replace") if ut_log.is_file() else ""

            cli_dir = Path("/tmp/cli_elites_check")
            if cli_dir.exists():
                shutil.rmtree(cli_dir)
            cli_dir.mkdir(parents=True, exist_ok=True)
            cli_out_csv = cli_dir / "out.csv"
            cli_elites_dir = cli_dir / "elites"
            cli_log = output_dir / "unit_test_emit_elites_cli.log"
            cli_cmd = [
                build_info["gpu_synth_v2"]["binary"],
                "--puzzles", str(puzzles_csv),
                "--ids", "scored_0703",
                "--out-csv", str(cli_out_csv),
                "--emit-elites-dir", str(cli_elites_dir),
                "--top-k", "3",
                "--seconds-per-puzzle", "3",
                "--bloom-mb", "2048",
                "--gpu", "0",
                "--seed", str(gs_seed),
            ]
            cli_res = run_logged_proc(cli_cmd, cli_log, build_dir, timeout_sec=120, env=t_env)
            cli_ok = (cli_res["rc"] == 0)
            cli_detail = {}
            if cli_ok:
                out_m = load_csv_map(cli_out_csv)
                el_maps = [load_csv_map(cli_elites_dir / f"elite_{k}.csv") for k in range(3)]
                has_all = ("scored_0703" in out_m) and all("scored_0703" in em for em in el_maps)
                e0_eq = has_all and (el_maps[0]["scored_0703"] == out_m["scored_0703"])
                distinct_cnt = len({em["scored_0703"] for em in el_maps}) if has_all else 0
                cli_ok = bool(has_all and e0_eq and distinct_cnt >= 2)
                cli_detail = {
                    "has_all_3_csvs": has_all,
                    "elite_0_eq_out_csv": e0_eq,
                    "distinct_elites_on_scored_0703": distinct_cnt,
                    "elite_lens": [program_len(em["scored_0703"]) for em in el_maps] if has_all else [],
                }

            unit_tests["gpu_synth_v2"] = {
                "rc": ut_res["rc"],
                "elapsed_sec": ut_res["elapsed_sec"],
                "tail": ut_text[-1500:],
                "cli_emit_elites_ok": cli_ok,
                "cli_emit_elites_rc": cli_res["rc"],
                "cli_emit_elites_detail": cli_detail,
            }

        def run_bm_tests():
            t_env = os.environ.copy()
            t_env["CUDA_VISIBLE_DEVICES"] = "1" if n_gpus >= 2 else "0"
            ut_log = output_dir / "unit_test_bm_v4.log"
            ut_res = run_logged_proc([build_info["bilinear_mitm_v4"]["test_binary"]], ut_log, build_dir, timeout_sec=300, env=t_env)
            ut_text = ut_log.read_text(encoding="utf-8", errors="replace") if ut_log.is_file() else ""
            unit_tests["bilinear_mitm_v4"] = {
                "rc": ut_res["rc"],
                "elapsed_sec": ut_res["elapsed_sec"],
                "tail": ut_text[-1500:],
            }

        print("[runner] Running GPU unit tests (gpu_synth_v2 + emit-elites CLI on GPU 0, bm_v4 on GPU 1)...", flush=True)
        if n_gpus >= 2:
            t_ut0 = threading.Thread(target=run_gs_tests)
            t_ut1 = threading.Thread(target=run_bm_tests)
            t_ut0.start()
            t_ut1.start()
            t_ut0.join()
            t_ut1.join()
        else:
            run_gs_tests()
            run_bm_tests()

        gs_ut_ok = (unit_tests["gpu_synth_v2"]["rc"] == 0 and unit_tests["gpu_synth_v2"]["cli_emit_elites_ok"])
        bm_ut_ok = (unit_tests["bilinear_mitm_v4"]["rc"] == 0)
        print(
            f"[runner] Unit tests DONE: gs_v2_rc={unit_tests['gpu_synth_v2']['rc']} "
            f"cli_elites={unit_tests['gpu_synth_v2']['cli_emit_elites_ok']} "
            f"detail={unit_tests['gpu_synth_v2']['cli_emit_elites_detail']} | "
            f"bm_v4_rc={unit_tests['bilinear_mitm_v4']['rc']}",
            flush=True,
        )
        if not (gs_ut_ok and bm_ut_ok):
            err_stats = {
                "status": "unit_test_failed",
                "shard_index": shard_index,
                "build_info": build_info,
                "unit_tests": unit_tests,
                "elapsed_sec": round(time.perf_counter() - t0, 2),
            }
            (output_dir / f"shard_{shard_index:02d}_stats.json").write_text(json.dumps(err_stats, indent=2) + "\n", encoding="utf-8")
            return 1

    # 3. Background nvidia-smi telemetry sampler every 20s
    stop_tel = threading.Event()
    current_phase = {"name": "stage1_gpu_synth_v2_top3"}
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

    run_tmp = Path(f"/tmp/run_tmp_cold_basin_scale50_s{shard_index}")
    if run_tmp.exists():
        shutil.rmtree(run_tmp)
    run_tmp.mkdir(parents=True, exist_ok=True)

    gs_bin = build_info["gpu_synth_v2"]["binary"]
    bm_bin = build_info["bilinear_mitm_v4"]["binary"]
    tw_bin = build_info["triwalk_v9"]["binary"]
    s_tag = f"shard_{shard_index:02d}"

    # =========================================================================
    # STAGE 1: gpu_synth_v2 (55s/p, 4096 MiB Bloom, fresh per-shard seed, top-3)
    # =========================================================================
    gs_reports = {}
    t_s1 = time.perf_counter()

    def run_gs_worker(g_idx: int):
        ids_g = gpu_halves[g_idx]
        cuda_dev = str(g_idx if n_gpus >= 2 else 0)
        w_env = os.environ.copy()
        w_env["CUDA_VISIBLE_DEVICES"] = cuda_dev

        ids_file = run_tmp / f"gpu{g_idx}_ids.txt"
        ids_file.write_text("\n".join(ids_g) + "\n", encoding="utf-8")
        elites_dir = run_tmp / f"gpu{g_idx}_elites"
        out_csv = run_tmp / f"gpu{g_idx}_c0_out.csv"
        bench_path = output_dir / f"{s_tag}_gpu{g_idx}_gs_v2_bench.json"
        log_path = output_dir / f"{s_tag}_gpu{g_idx}_gs_v2.log"

        cmd = [
            gs_bin,
            "--puzzles", str(puzzles_csv),
            "--ids", str(ids_file),
            "--out-csv", str(out_csv),
            "--emit-elites-dir", str(elites_dir),
            "--top-k", str(GS_TOP_K),
            "--bench-json", str(bench_path),
            "--seconds-per-puzzle", str(GS_SEC),
            "--bloom-mb", str(GS_BLOOM_MB),
            "--gpu", "0",
            "--seed", str(gs_seed),
        ]
        print(
            f"[stage1 {s_tag} gpu{g_idx}] Starting gpu_synth_v2: n={len(ids_g)} {GS_SEC}s/p "
            f"bloom={GS_BLOOM_MB}MiB top_k={GS_TOP_K} seed={gs_seed} CUDA_VISIBLE_DEVICES={cuda_dev}",
            flush=True,
        )
        rem = max(400, int(deadline - time.perf_counter() - 1200))
        res = run_logged_proc(cmd, log_path, build_dir, timeout_sec=rem, env=w_env)

        c_maps = [load_csv_map(elites_dir / f"elite_{k}.csv") for k in range(GS_TOP_K)]
        bench_obj = json.loads(bench_path.read_text(encoding="utf-8")) if bench_path.is_file() else {}
        c0_sum = stage_ops_summary(ids_g, c_maps[0], warm_map)
        print(
            f"[stage1 {s_tag} gpu{g_idx}] DONE rc={res['rc']} elapsed={res['elapsed_sec']}s "
            f"c0_raw={c0_sum['stage_raw_total_ops']} vs warm={c0_sum['ref_total_ops']} "
            f"(gap={c0_sum['raw_delta_vs_ref']}, wins={c0_sum['strict_wins_vs_ref']})",
            flush=True,
        )
        gs_reports[g_idx] = {
            "gpu_index": g_idx,
            "cuda_visible_devices": cuda_dev,
            "puzzle_count": len(ids_g),
            "proc": res,
            "c_maps": c_maps,
            "bench": bench_obj,
        }

    if n_gpus >= 2:
        th0 = threading.Thread(target=run_gs_worker, args=(0,))
        th1 = threading.Thread(target=run_gs_worker, args=(1,))
        th0.start()
        th1.start()
        th0.join()
        th1.join()
    else:
        run_gs_worker(0)
        run_gs_worker(1)
    s1_wall_sec = round(time.perf_counter() - t_s1, 2)

    c0_map, c1_map, c2_map = {}, {}, {}
    gs_bench_puzzles = []
    for g_idx in (0, 1):
        cm = gs_reports[g_idx].pop("c_maps")
        c0_map.update(cm[0])
        c1_map.update(cm[1])
        c2_map.update(cm[2])
        bobj = gs_reports[g_idx].pop("bench", {})
        gs_bench_puzzles.extend(bobj.get("puzzles", []))

    c0_csv = output_dir / f"{s_tag}_c0.csv"
    c1_csv = output_dir / f"{s_tag}_c1.csv"
    c2_csv = output_dir / f"{s_tag}_c2.csv"
    write_csv_atomic(c0_csv, all_puzzle_ids, c0_map)
    write_csv_atomic(c1_csv, all_puzzle_ids, c1_map)
    write_csv_atomic(c2_csv, all_puzzle_ids, c2_map)

    by_pid_gs = {p["id"]: p for p in gs_bench_puzzles if isinstance(p, dict) and "id" in p}
    ordered_gs_bench = [by_pid_gs[pid] for pid in all_puzzle_ids if pid in by_pid_gs]
    (output_dir / f"{s_tag}_gpu_synth_v2_bench.json").write_text(
        json.dumps(
            {
                "engine": "gpu_synth_v2",
                "shard_index": shard_index,
                "seconds_per_puzzle": GS_SEC,
                "bloom_mb": GS_BLOOM_MB,
                "seed": gs_seed,
                "top_k": GS_TOP_K,
                "wall_sec": s1_wall_sec,
                "puzzles": ordered_gs_bench,
            },
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )

    c0_vs_warm = stage_ops_summary(all_puzzle_ids, c0_map, warm_map)
    c1_vs_warm = stage_ops_summary(all_puzzle_ids, c1_map, warm_map)
    c2_vs_warm = stage_ops_summary(all_puzzle_ids, c2_map, warm_map)
    distinct_c0_c1 = sum(1 for pid in all_puzzle_ids if c0_map.get(pid) != c1_map.get(pid))
    distinct_c0_c2 = sum(1 for pid in all_puzzle_ids if c0_map.get(pid) != c2_map.get(pid))
    distinct_c1_c2 = sum(1 for pid in all_puzzle_ids if c1_map.get(pid) != c2_map.get(pid))
    print(
        f"[runner] Stage 1 DONE ({s1_wall_sec}s wall): warm={c0_vs_warm['ref_total_ops']} | "
        f"C0={c0_vs_warm['stage_raw_total_ops']} (gap={c0_vs_warm['raw_delta_vs_ref']}, wins={c0_vs_warm['strict_wins_vs_ref']}) | "
        f"C1={c1_vs_warm['stage_raw_total_ops']} | C2={c2_vs_warm['stage_raw_total_ops']} | "
        f"distinct: c0!=c1:{distinct_c0_c1}/{len(all_puzzle_ids)} c0!=c2:{distinct_c0_c2}/{len(all_puzzle_ids)} c1!=c2:{distinct_c1_c2}/{len(all_puzzle_ids)}",
        flush=True,
    )

    # =========================================================================
    # STAGE 2: BM v4-Lean (--warm-only --lean, 8192 MiB Bloom) on C0 (45s) & C1 (35s)
    # =========================================================================
    def run_bm4_pass(pass_tag: str, src_csv: Path, src_map: dict, sec_per_p: int, seeds_by_gpu: dict):
        current_phase["name"] = f"stage2_bm4_lean_{pass_tag}"
        t_p = time.perf_counter()
        w_reports = {}

        def _worker(g_idx: int):
            ids_g = gpu_halves[g_idx]
            cuda_dev = str(g_idx if n_gpus >= 2 else 0)
            w_env = os.environ.copy()
            w_env["CUDA_VISIBLE_DEVICES"] = cuda_dev

            ids_file = run_tmp / f"gpu{g_idx}_{pass_tag}_ids.txt"
            ids_file.write_text("\n".join(ids_g) + "\n", encoding="utf-8")
            out_csv = run_tmp / f"gpu{g_idx}_{pass_tag}.csv"
            out_dir_j = run_tmp / f"gpu{g_idx}_{pass_tag}_jsons"
            bench_path = output_dir / f"{s_tag}_gpu{g_idx}_bm4_{pass_tag}_bench.json"
            log_path = output_dir / f"{s_tag}_gpu{g_idx}_bm4_{pass_tag}.log"
            seed = seeds_by_gpu[g_idx]

            cmd = [
                bm_bin,
                "--puzzles", str(puzzles_csv),
                "--warm-start", str(src_csv),
                "--ids", str(ids_file),
                "--out-dir", str(out_dir_j),
                "--out-csv", str(out_csv),
                "--bench-json", str(bench_path),
                "--warm-only",
                "--lean",
                "--cold-restarts", "0",
                "--seconds-per-puzzle", str(sec_per_p),
                "--bloom-mb", str(BM_BLOOM_MB),
                "--gpus", "1",
                "--gpu", "0",
                "--k7-mode", BM_K7_MODE,
                "--seed", str(seed),
            ]
            print(
                f"[stage2 {s_tag} {pass_tag} gpu{g_idx}] Starting BM v4-Lean: n={len(ids_g)} {sec_per_p}s/p "
                f"bloom={BM_BLOOM_MB}MiB seed={seed} CUDA_VISIBLE_DEVICES={cuda_dev}",
                flush=True,
            )
            rem = max(400, int(deadline - time.perf_counter() - 500))
            res = run_logged_proc(cmd, log_path, build_dir, timeout_sec=rem, env=w_env)

            pmap = load_csv_map(out_csv)
            for pid in ids_g:
                if pid not in pmap:
                    jp = out_dir_j / f"{pid}.json"
                    if jp.is_file():
                        try:
                            obj = json.loads(jp.read_text(encoding="utf-8"))
                            if isinstance(obj.get("program"), list):
                                pmap[pid] = json.dumps(obj["program"], separators=(",", ":"))
                        except Exception:
                            pass
                if pid not in pmap or program_len(pmap[pid]) > program_len(src_map[pid]):
                    pmap[pid] = src_map[pid]

            bobj = json.loads(bench_path.read_text(encoding="utf-8")) if bench_path.is_file() else {}
            s_vs_src = stage_ops_summary(ids_g, pmap, src_map)
            s_vs_warm = stage_ops_summary(ids_g, pmap, warm_map)
            print(
                f"[stage2 {s_tag} {pass_tag} gpu{g_idx}] DONE rc={res['rc']} elapsed={res['elapsed_sec']}s "
                f"delta_vs_cold={s_vs_src['monotone_delta_vs_ref']} raw_vs_warm={s_vs_warm['raw_delta_vs_ref']} "
                f"outright_cold_wins={s_vs_warm['strict_wins_vs_ref']}/{len(ids_g)}",
                flush=True,
            )
            w_reports[g_idx] = {
                "gpu_index": g_idx,
                "cuda_visible_devices": cuda_dev,
                "seed": seed,
                "proc": res,
                "ops_vs_cold": s_vs_src,
                "ops_vs_warm": s_vs_warm,
                "pmap": pmap,
                "bench": bobj,
            }

        if n_gpus >= 2:
            th0 = threading.Thread(target=_worker, args=(0,))
            th1 = threading.Thread(target=_worker, args=(1,))
            th0.start()
            th1.start()
            th0.join()
            th1.join()
        else:
            _worker(0)
            _worker(1)

        wall_sec = round(time.perf_counter() - t_p, 2)
        merged_map = {}
        bench_jsons = []
        bench_puzzles = []
        for g_idx in (0, 1):
            merged_map.update(w_reports[g_idx].pop("pmap"))
            bobj = w_reports[g_idx].pop("bench", {})
            if bobj:
                bench_jsons.append(bobj)
                bench_puzzles.extend(bobj.get("puzzles", []))

        merged_csv = output_dir / f"{s_tag}_{pass_tag}_star.csv"
        write_csv_atomic(merged_csv, all_puzzle_ids, merged_map)

        merged_summary = merge_bm_bench_summaries(bench_jsons)
        by_pid = {p["id"]: p for p in bench_puzzles if isinstance(p, dict) and "id" in p}
        ordered_p = [by_pid[pid] for pid in all_puzzle_ids if pid in by_pid]
        (output_dir / f"{s_tag}_bm4_{pass_tag}_bench.json").write_text(
            json.dumps(
                {
                    "engine": "bilinear_mitm_v4_lean",
                    "shard_index": shard_index,
                    "pass": pass_tag,
                    "seconds_per_puzzle": sec_per_p,
                    "bloom_mb": BM_BLOOM_MB,
                    "wall_sec": wall_sec,
                    "summary": merged_summary,
                    "puzzles": ordered_p,
                },
                indent=2,
            ) + "\n",
            encoding="utf-8",
        )
        return merged_map, merged_csv, wall_sec, w_reports, merged_summary

    c0s_map, c0s_csv, s2a_wall_sec, s2a_reports, s2a_bench_sum = run_bm4_pass("c0", c0_csv, c0_map, BM_C0_SEC, bm_c0_seeds)
    c1s_map, c1s_csv, s2b_wall_sec, s2b_reports, s2b_bench_sum = run_bm4_pass("c1", c1_csv, c1_map, BM_C1_SEC, bm_c1_seeds)
    s2_wall_sec = round(s2a_wall_sec + s2b_wall_sec, 2)

    # Best polished cold basin per puzzle: min(C0*, C1*)
    best_cold_map = {}
    outright_cold_wins = 0
    outright_cold_ties = 0
    outright_cold_ids = []
    for pid in all_puzzle_ids:
        l0 = program_len(c0s_map[pid])
        l1 = program_len(c1s_map[pid])
        if l1 < l0:
            best_cold_map[pid] = c1s_map[pid]
            bl = l1
        else:
            best_cold_map[pid] = c0s_map[pid]
            bl = l0
        wl = program_len(warm_map[pid])
        if bl < wl:
            outright_cold_wins += 1
            outright_cold_ids.append(pid)
        elif bl == wl:
            outright_cold_ties += 1

    best_cold_csv = output_dir / f"{s_tag}_best_cold.csv"
    write_csv_atomic(best_cold_csv, all_puzzle_ids, best_cold_map)

    c0s_vs_warm = stage_ops_summary(all_puzzle_ids, c0s_map, warm_map)
    c1s_vs_warm = stage_ops_summary(all_puzzle_ids, c1s_map, warm_map)
    bcold_vs_warm = stage_ops_summary(all_puzzle_ids, best_cold_map, warm_map)
    print(
        f"[runner] Stage 2 DONE ({s2_wall_sec}s wall = {s2a_wall_sec}s + {s2b_wall_sec}s): "
        f"C0*={c0s_vs_warm['stage_raw_total_ops']} (vs warm={c0s_vs_warm['raw_delta_vs_ref']}, wins={c0s_vs_warm['strict_wins_vs_ref']}) | "
        f"C1*={c1s_vs_warm['stage_raw_total_ops']} (vs warm={c1s_vs_warm['raw_delta_vs_ref']}, wins={c1s_vs_warm['strict_wins_vs_ref']}) | "
        f"best(C0*,C1*)={bcold_vs_warm['stage_raw_total_ops']} (outright_cold_wins={outright_cold_wins}, ties={outright_cold_ties}, ids={outright_cold_ids})",
        flush=True,
    )

    # =========================================================================
    # STAGE 3: Triwalk v9 GO config (4 CPU threads, bidirectional multi-parent)
    #   TW9_B (25s/p): init=best(C0*, C1*), pool=[warm_139755, C0*, C1*, C2]
    #   TW9_A (20s/p): init=warm_139755,    pool=[warm_139755, C0*, C1*, C2]
    # =========================================================================
    current_phase["name"] = "stage3_triwalk_v9_bidirectional"
    pool_csvs_str = ",".join([str(warm_csv), str(c0s_csv), str(c1s_csv), str(c2_csv)])
    t_s3 = time.perf_counter()

    def run_tw9_pass(tag: str, init_csv_path: Path, init_ref_map: dict, sec_per_p: int, seed: int):
        ordered = sorted(all_puzzle_ids, key=lambda p: (-program_len(init_ref_map[p]), p))
        ids_file = run_tmp / f"{tag}_ids.txt"
        ids_file.write_text("\n".join(ordered) + "\n", encoding="utf-8")
        out_dir_j = run_tmp / f"{tag}_jsons"
        out_csv = output_dir / f"{s_tag}_{tag}.csv"
        log_path = output_dir / f"{s_tag}_{tag}.log"

        cmd = [
            tw_bin,
            "--puzzles", str(puzzles_csv),
            "--init", str(init_csv_path),
            "--ids", str(ids_file),
            "--seconds-per-puzzle", str(sec_per_p),
            "--threads", str(TW_THREADS),
            "--seed", str(seed),
            "--pool-csvs", pool_csvs_str,
            "--out-dir", str(out_dir_j),
            "--out-csv", str(out_csv),
        ] + TW_FLAGS_56_60

        rem = max(240, int(deadline - time.perf_counter()))
        print(
            f"[stage3 {s_tag} {tag}] Starting Triwalk v9: n={len(ordered)} {sec_per_p}s/p threads={TW_THREADS} "
            f"seed={seed} init={init_csv_path.name} pool=[warm,C0*,C1*,C2] timeout={rem}s",
            flush=True,
        )
        res = run_logged_proc(cmd, log_path, build_dir, timeout_sec=rem)
        tmap = load_csv_map(out_csv)
        for pid in all_puzzle_ids:
            if pid not in tmap:
                jp = out_dir_j / f"{pid}.json"
                if jp.is_file():
                    try:
                        obj = json.loads(jp.read_text(encoding="utf-8"))
                        if isinstance(obj.get("program"), list):
                            tmap[pid] = json.dumps(obj["program"], separators=(",", ":"))
                    except Exception:
                        pass
            if pid not in tmap or program_len(tmap[pid]) > program_len(init_ref_map[pid]):
                tmap[pid] = init_ref_map[pid]
        write_csv_atomic(out_csv, all_puzzle_ids, tmap)

        sp = out_dir_j / "summary.json"
        tw_summary = json.loads(sp.read_text(encoding="utf-8")) if sp.is_file() else None
        vs_init = stage_ops_summary(all_puzzle_ids, tmap, init_ref_map)
        vs_warm = stage_ops_summary(all_puzzle_ids, tmap, warm_map)
        print(
            f"[stage3 {s_tag} {tag}] DONE rc={res['rc']} elapsed={res['elapsed_sec']}s "
            f"delta_vs_its_init={vs_init['monotone_delta_vs_ref']} "
            f"monotone_vs_warm={vs_warm['monotone_delta_vs_ref']} (wins={vs_warm['strict_wins_vs_ref']}) "
            f"memetic_imp={tw_summary.get('memetic_improves') if tw_summary else None}",
            flush=True,
        )
        return tmap, out_csv, {"proc": res, "seed": seed, "ops_vs_its_init": vs_init, "ops_vs_warm": vs_warm, "summary": tw_summary}

    tw9_b_map, tw9_b_csv, tw9_b_rep = run_tw9_pass("tw9_b", best_cold_csv, best_cold_map, TW_B_SEC, tw_b_seed)
    tw9_a_map, tw9_a_csv, tw9_a_rep = run_tw9_pass("tw9_a", warm_csv, warm_map, TW_A_SEC, tw_a_seed)
    s3_wall_sec = round(time.perf_counter() - t_s3, 2)

    stop_tel.set()
    tel_thread.join(timeout=5.0)
    tel_summary = summarize_telemetry(tel_samples_ts, n_gpus)
    (output_dir / f"{s_tag}_gpu_telemetry.json").write_text(
        json.dumps({"shard_index": shard_index, "n_gpus": n_gpus, "interval_sec": 20, "summary": tel_summary, "samples": tel_samples_ts}, indent=2) + "\n",
        encoding="utf-8",
    )

    # =========================================================================
    # STAGE 4: Strict monotone best across {warm_139755, C0*, C1*, C2, TW9_A, TW9_B}
    # =========================================================================
    best_map = {}
    per_puzzle = []
    warm_total = best_total = 0
    best_wins = 0
    win_src_counts = {}

    for pid in all_puzzle_ids:
        wl = program_len(warm_map[pid])
        l_c0 = program_len(c0_map[pid])
        l_c1 = program_len(c1_map[pid])
        l_c2 = program_len(c2_map[pid])
        l_c0s = program_len(c0s_map[pid])
        l_c1s = program_len(c1s_map[pid])
        l_twa = program_len(tw9_a_map[pid])
        l_twb = program_len(tw9_b_map[pid])

        cands = [
            (l_twb, 0, "tw9_b", tw9_b_map[pid]),
            (l_twa, 1, "tw9_a", tw9_a_map[pid]),
            (l_c0s, 2, "c0_star", c0s_map[pid]),
            (l_c1s, 3, "c1_star", c1s_map[pid]),
            (l_c2, 4, "c2", c2_map[pid]),
            (wl, 5, "warm_139755", warm_map[pid]),
        ]
        cands.sort(key=lambda x: (x[0], x[1]))
        win_len, _, win_src, win_prog = cands[0]
        best_map[pid] = win_prog
        warm_total += wl
        best_total += win_len
        if win_len < wl:
            best_wins += 1
            win_src_counts[win_src] = win_src_counts.get(win_src, 0) + 1
        else:
            win_src_counts["warm_139755"] = win_src_counts.get("warm_139755", 0) + 1

        per_puzzle.append({
            "id": pid,
            "warm": wl,
            "c0": l_c0,
            "c1": l_c1,
            "c2": l_c2,
            "c0_star": l_c0s,
            "c1_star": l_c1s,
            "best_cold": min(l_c0s, l_c1s),
            "tw9_a": l_twa,
            "tw9_b": l_twb,
            "best": win_len,
            "delta_total": win_len - wl,
            "outright_cold_win": min(l_c0s, l_c1s) < wl,
            "best_src": win_src if win_len < wl else "tie",
        })

    best_csv = output_dir / f"{s_tag}_best.csv"
    write_csv_atomic(best_csv, all_puzzle_ids, best_map)

    all_rcs = [
        gs_reports[0]["proc"]["rc"],
        gs_reports[1]["proc"]["rc"],
        s2a_reports[0]["proc"]["rc"],
        s2a_reports[1]["proc"]["rc"],
        s2b_reports[0]["proc"]["rc"],
        s2b_reports[1]["proc"]["rc"],
        tw9_b_rep["proc"]["rc"],
        tw9_a_rep["proc"]["rc"],
    ]
    any_fail = any(rc != 0 for rc in all_rcs)
    total_sec = round(time.perf_counter() - t0, 2)

    stats = {
        "status": "completed" if not any_fail else "partial_or_error",
        "shard_index": shard_index,
        "puzzle_count": len(all_puzzle_ids),
        "n_gpus": n_gpus,
        "gpus_init": gpu_rows_init,
        "nvcc_version": nvcc_ver["stdout"].strip(),
        "gxx_version": gxx_ver["stdout"].splitlines()[0] if gxx_ver["stdout"] else "",
        "build_info": build_info,
        "unit_tests": unit_tests,
        "wall_sec": {
            "stage1_gs_v2": s1_wall_sec,
            "stage2a_bm4_c0": s2a_wall_sec,
            "stage2b_bm4_c1": s2b_wall_sec,
            "stage2_total": s2_wall_sec,
            "stage3_tw9_total": s3_wall_sec,
            "total_elapsed": total_sec,
        },
        "config": {
            "gs_sec": GS_SEC,
            "gs_bloom_mb": GS_BLOOM_MB,
            "gs_seed": gs_seed,
            "gs_top_k": GS_TOP_K,
            "bm_c0_sec": BM_C0_SEC,
            "bm_c1_sec": BM_C1_SEC,
            "bm_bloom_mb": BM_BLOOM_MB,
            "bm_k7_mode": BM_K7_MODE,
            "bm_c0_seeds": bm_c0_seeds,
            "bm_c1_seeds": bm_c1_seeds,
            "tw_b_sec": TW_B_SEC,
            "tw_a_sec": TW_A_SEC,
            "tw_b_seed": tw_b_seed,
            "tw_a_seed": tw_a_seed,
            "tw_threads": TW_THREADS,
            "tw_flags": TW_FLAGS_56_60,
        },
        "elite_diversity": {
            "distinct_c0_c1": distinct_c0_c1,
            "distinct_c0_c2": distinct_c0_c2,
            "distinct_c1_c2": distinct_c1_c2,
        },
        "stage_ops": {
            "warm_total_ops": warm_total,
            "c0": c0_vs_warm,
            "c1": c1_vs_warm,
            "c2": c2_vs_warm,
            "c0_star": c0s_vs_warm,
            "c1_star": c1s_vs_warm,
            "best_cold": bcold_vs_warm,
            "outright_cold_wins": outright_cold_wins,
            "outright_cold_ties": outright_cold_ties,
            "outright_cold_ids": outright_cold_ids,
            "tw9_b": tw9_b_rep["ops_vs_warm"],
            "tw9_a": tw9_a_rep["ops_vs_warm"],
            "combined_monotone": {
                "warm_total_ops": warm_total,
                "best_total_ops": best_total,
                "delta_ops": best_total - warm_total,
                "improved_puzzles": best_wins,
                "win_src_counts": win_src_counts,
            },
        },
        "stage1_workers": gs_reports,
        "stage2a_workers": s2a_reports,
        "stage2b_workers": s2b_reports,
        "stage2a_bm4_summary": s2a_bench_sum,
        "stage2b_bm4_summary": s2b_bench_sum,
        "stage3_tw9_b": tw9_b_rep,
        "stage3_tw9_a": tw9_a_rep,
        "per_puzzle": per_puzzle,
        "gpu_telemetry_summary": tel_summary,
        "all_rcs": all_rcs,
    }
    (output_dir / f"{s_tag}_stats.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")

    print(
        f"[runner] SCALE50 {s_tag} ALL DONE n={len(all_puzzle_ids)} warm={warm_total} -> best={best_total} "
        f"(delta={best_total - warm_total}, wins={best_wins}, outright_cold_wins={outright_cold_wins}) "
        f"s1={s1_wall_sec}s s2={s2_wall_sec}s s3={s3_wall_sec}s total={total_sec}s rcs={all_rcs}",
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


def load_exclusion_ids() -> set[str]:
    if not PILOT20_EXCL_CSV.is_file():
        raise FileNotFoundError(f"Missing TASK-80 exclusion CSV: {PILOT20_EXCL_CSV}")
    excl: set[str] = set()
    with PILOT20_EXCL_CSV.open("r", encoding="utf-8", newline="") as f:
        r = csv.reader(f)
        next(r, None)
        for row in r:
            if len(row) >= 2 and row[0].strip():
                excl.add(row[0].strip())
    if len(excl) != 20:
        raise ValueError(f"Expected 20 TASK-80 exclusion IDs, got {len(excl)}")
    return excl


def snake_split(items: list[dict], num_buckets: int) -> list[list[dict]]:
    buckets: list[list[dict]] = [[] for _ in range(num_buckets)]
    for idx, item in enumerate(items):
        blk, pos = divmod(idx, num_buckets)
        slot = pos if (blk % 2 == 0) else (num_buckets - 1 - pos)
        buckets[slot].append(item)
    return buckets


def build_scale50_cohort(init_progs: dict[str, str], init_lens: dict[str, int]) -> dict:
    meta = json.loads(SCORED_META_PATH.read_text(encoding="utf-8"))["puzzles"]
    puzzles = load_puzzles(str(PUZZLES_CSV))
    excl_ids = load_exclusion_ids()

    unseen_ind: list[dict] = []
    unseen_mix_pk48: list[dict] = []
    unseen_mix_pk47: list[dict] = []

    for pid, puz in sorted(puzzles.items()):
        if pid in excl_ids:
            continue
        max_bits = max(int(t).bit_length() for t in puz.targets)
        if max_bits < 56:
            continue
        m = meta[pid]
        fam = m.get("predicted_family", "")
        if fam not in ("independent", "mixed"):
            continue
        prog = json.loads(init_progs[pid])
        vr = verify_program(puz, prog, compute_diagnostics=True)
        if not vr.valid:
            raise RuntimeError(f"Invalid warm-start program for {pid}: {vr.error}")
        rec = {
            "id": pid,
            "family": fam,
            "max_bits": max_bits,
            "n_targets": len(puz.targets),
            "init_len": int(init_lens[pid]),
            "ops_per_target": round(init_lens[pid] / len(puz.targets), 4),
            "init_peak": int(vr.peak_live_regs),
            "ceiling_band": m.get("ceiling_band", "unknown"),
        }
        if fam == "independent":
            unseen_ind.append(rec)
        elif fam == "mixed":
            if rec["init_peak"] >= 48:
                unseen_mix_pk48.append(rec)
            elif rec["init_peak"] == 47:
                unseen_mix_pk47.append(rec)

    unseen_mix_pk47.sort(key=lambda x: (-x["init_len"], x["id"]))
    selected = list(unseen_ind) + list(unseen_mix_pk48)
    if len(selected) == 49 and unseen_mix_pk47:
        selected.append(unseen_mix_pk47[0])

    assert len(selected) == 50, f"Expected 50 selected puzzles, got {len(selected)}"
    assert all(x["max_bits"] >= 56 for x in selected), "All puzzles MUST be >=56b (disjoint from TASK-81)"
    assert set(x["id"] for x in selected).isdisjoint(excl_ids), "Must be 100% disjoint from TASK-80"

    # Sort by descending current ops and snake-balance across 2 shards
    selected.sort(key=lambda x: (-x["init_len"], x["id"]))
    shard_buckets = snake_split(selected, NUM_SHARDS)

    shards_meta = []
    all_ids: list[str] = []
    for s_idx, s_items in enumerate(shard_buckets):
        # Within each shard, already sorted by descending current ops -> snake-balance across GPU 0 & GPU 1
        s_items_sorted = sorted(s_items, key=lambda x: (-x["init_len"], x["id"]))
        gpu_buckets = snake_split(s_items_sorted, 2)
        g0 = [x["id"] for x in gpu_buckets[0]]
        g1 = [x["id"] for x in gpu_buckets[1]]
        s_ids = g0 + g1
        all_ids.extend(s_ids)
        shards_meta.append({
            "shard_index": s_idx,
            "count": len(s_ids),
            "init_ops": sum(init_lens[p] for p in s_ids),
            "pk48_count": sum(1 for x in s_items_sorted if x["init_peak"] >= 48),
            "families": dict(sorted(Counter(x["family"] for x in s_items_sorted).items())),
            "gpu0_ids": g0,
            "gpu0_ops": sum(init_lens[p] for p in g0),
            "gpu1_ids": g1,
            "gpu1_ops": sum(init_lens[p] for p in g1),
            "puzzle_ids": s_ids,
        })

    pk48_cnt = sum(1 for x in selected if x["init_peak"] >= 48)
    spec = {
        "cohort_rule": (
            "All remaining unseen 56-60b independent (46) + all unseen pk48 56-60b mixed (3) + "
            "top-1 highest-ops unseen pk47 56-60b mixed (1) = 50 puzzles on frozen 139,755 head; "
            "100% >=56b, 100% disjoint from TASK-80 (20 excluded) & TASK-81 (<=55b)"
        ),
        "excluded_task80_ids": sorted(excl_ids),
        "total_puzzles": len(selected),
        "init_total_ops": sum(x["init_len"] for x in selected),
        "total_targets": sum(x["n_targets"] for x in selected),
        "families": dict(sorted(Counter(x["family"] for x in selected).items())),
        "peaks": dict(sorted(Counter(str(x["init_peak"]) for x in selected).items())),
        "pk48_count": pk48_cnt,
        "pk_le47_count": len(selected) - pk48_cnt,
        "shards": shards_meta,
        "all_ids": all_ids,
        "puzzles": selected,
    }
    COHORT_JSON.write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")
    return spec


def write_filtered_csv(src: Path, dst: Path, allowed_ids: list[str]) -> int:
    allowed = set(allowed_ids)
    progs: dict[str, str] = {}
    with src.open("r", encoding="utf-8", newline="") as f:
        r = csv.reader(f)
        hdr = next(r, None)
        if not hdr:
            raise ValueError(f"Empty CSV: {src}")
        for row in r:
            if len(row) >= 2 and row[0].strip() in allowed:
                progs[row[0].strip()] = row[1].strip()
    written = 0
    with dst.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["id", "program"])
        for pid in allowed_ids:
            if pid in progs:
                w.writerow([pid, progs[pid]])
                written += 1
    return written


def prepare_snapshot(cohort_spec: dict) -> None:
    if SNAP_DIR.exists():
        shutil.rmtree(SNAP_DIR)

    for rel in (
        "cuda/gpu_synth_v2",
        "cuda/bilinear_mitm_v4",
        "cpp/include",
        "cpp/scheduler",
        "cpp/triwalk_v9",
        "warmstart",
        "shards",
    ):
        (SNAP_DIR / rel).mkdir(parents=True, exist_ok=True)

    gs_files = (
        "Makefile",
        "arith.hpp",
        "bank_gen.hpp",
        "compiler.hpp",
        "gpu_oracle.cuh",
        "gpu_oracle.cu",
        "io_utils.hpp",
        "main.cpp",
        "synth_engine.hpp",
        "synth_engine.cpp",
        "test_gpu_synth_v2.cu",
    )
    for fname in gs_files:
        src = WORKSPACE_ROOT / "cuda/gpu_synth_v2" / fname
        if not src.is_file():
            raise FileNotFoundError(f"Missing gpu_synth_v2 source: {src}")
        shutil.copy2(src, SNAP_DIR / "cuda/gpu_synth_v2" / fname)

    bm_files = (
        "Makefile",
        "arith_utils.hpp",
        "bilinear_oracle.cuh",
        "bilinear_oracle.cu",
        "bilinear_solver.hpp",
        "bilinear_solver.cpp",
        "io_csv.hpp",
        "main.cpp",
        "ssa_sched.hpp",
        "test_bilinear_mitm_v4.cpp",
    )
    for fname in bm_files:
        src = WORKSPACE_ROOT / "cuda/bilinear_mitm_v4" / fname
        if not src.is_file():
            raise FileNotFoundError(f"Missing bilinear_mitm_v4 source: {src}")
        shutil.copy2(src, SNAP_DIR / "cuda/bilinear_mitm_v4" / fname)

    shutil.copy2(WORKSPACE_ROOT / "cpp/include/verifier.hpp", SNAP_DIR / "cpp/include/verifier.hpp")
    shutil.copy2(WORKSPACE_ROOT / "cpp/scheduler/reg_sched.hpp", SNAP_DIR / "cpp/scheduler/reg_sched.hpp")

    tw9_src = WORKSPACE_ROOT / "cpp/triwalk_v9"
    copied_tw9 = 0
    for p in sorted(tw9_src.iterdir()):
        if p.is_file() and (p.name == "Makefile" or (p.suffix in (".hpp", ".cpp") and p.name != "test_triwalk.cpp")):
            shutil.copy2(p, SNAP_DIR / "cpp/triwalk_v9" / p.name)
            copied_tw9 += 1
    if copied_tw9 < 15:
        raise RuntimeError(f"Unexpectedly few triwalk_v9 sources copied: {copied_tw9}")

    all_ids = cohort_spec["all_ids"]
    init_n = write_filtered_csv(INIT_SNAP_CSV, SNAP_DIR / "warmstart/init_139755.csv", all_ids)
    assert init_n == len(all_ids), f"Expected {len(all_ids)} warmstart rows, got {init_n}"

    shutil.copy2(COHORT_JSON, SNAP_DIR / "shards/scale50_cohort.json")

    runner_path = SNAP_DIR / "cold_basin_scale50_worker_runner.py"
    runner_path.write_text(WORKER_RUNNER_SRC, encoding="utf-8")
    runner_path.chmod(0o755)


def push_kernel_with_retry(worker_dir: Path, accelerator: str, max_attempts: int = 5, retry_sleep_sec: int = 60):
    import kaggle

    last_err = None
    for attempt in range(1, max_attempts + 1):
        t0 = time.perf_counter()
        resp = kaggle.api.kernels_push(
            str(worker_dir),
            timeout=None,
            acc=accelerator,
            no_run=False,
        )
        push_sec = round(time.perf_counter() - t0, 3)
        invalid_sources = {
            "dataset": list(getattr(resp, "invalidDatasetSources", None) or []),
            "competition": list(getattr(resp, "invalidCompetitionSources", None) or []),
            "kernel": list(getattr(resp, "invalidKernelSources", None) or []),
        }
        if resp is not None and not getattr(resp, "error", None) and not any(invalid_sources.values()):
            return resp, push_sec, None

        err = str(getattr(resp, "error", None) or f"invalid_sources={invalid_sources}")
        last_err = err
        low = err.lower()
        retryable = any(tok in low for tok in ("maximum", "limit", "throttle", "rate", "concurrent", "busy", "429", "503", "502", "timeout"))
        if retryable and attempt < max_attempts:
            print(f"[PUSH RETRY {attempt}/{max_attempts}] transient error ({push_sec}s): {err} — sleeping {retry_sleep_sec}s...", flush=True)
            time.sleep(retry_sleep_sec)
            continue
        return None, push_sec, last_err
    return None, 0.0, last_err


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--skip-package", action="store_true")
    parser.add_argument("--accelerator", default="NvidiaTeslaT4")
    parser.add_argument("--max-push-attempts", type=int, default=5)
    parser.add_argument("--retry-sleep", type=int, default=60)
    args = parser.parse_args()

    username = get_username()
    dataset_ref = f"{username}/{DATASET_SLUG}"

    quota_before = get_quota_summary()
    print(
        f"[QUOTA BEFORE] GPU used={quota_before['resources']['GPU']['used_hours']}h "
        f"remaining={quota_before['resources']['GPU']['remaining_hours']}h",
        flush=True,
    )

    init_progs, init_lens = verify_or_create_snapshot()
    cohort_spec = build_scale50_cohort(init_progs, init_lens)
    print(
        f"[COHORT] n={cohort_spec['total_puzzles']} ops={cohort_spec['init_total_ops']} "
        f"targets={cohort_spec['total_targets']} fam={cohort_spec['families']} "
        f"peaks={cohort_spec['peaks']} pk48={cohort_spec['pk48_count']} pk<=47={cohort_spec['pk_le47_count']}",
        flush=True,
    )
    for sh in cohort_spec["shards"]:
        print(
            f"  [SHARD {sh['shard_index']:02d}] n={sh['count']} ops={sh['init_ops']} pk48={sh['pk48_count']} "
            f"fam={sh['families']} gpu0={len(sh['gpu0_ids'])}({sh['gpu0_ops']}ops) "
            f"gpu1={len(sh['gpu1_ids'])}({sh['gpu1_ops']}ops)",
            flush=True,
        )

    pkg_info = None
    if not args.skip_package:
        prepare_snapshot(cohort_spec)
        staged = build_staged_dataset(
            slug=DATASET_SLUG,
            title=DATASET_TITLE,
            username=username,
            includes=["cuda", "cpp", "warmstart", "shards", "cold_basin_scale50_worker_runner.py"],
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
                version_notes=(
                    "TASK-82 Wave 20 Multi-Basin Cold Reseeding 50-puzzle 56-60b scale run: "
                    "gpu_synth_v2 top-3 elites (55s) -> BM v4-Lean (45s C0 + 35s C1) -> "
                    "TW9 bidirectional crossover (25s cold-init + 20s warm-init)"
                ),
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

    workers_recs = []
    run_cmd = "python3 /tmp/santa_work/cold_basin_scale50_worker_runner.py {shard_spec}"

    for sh in cohort_spec["shards"]:
        s_idx = sh["shard_index"]
        slug_tail = f"{KERNEL_PREFIX}-{s_idx:02d}"
        kernel_ref = f"{username}/{slug_tail}"
        worker_dir = DEFAULT_GENERATED_DIR / BATCH_ID / f"worker_{s_idx:02d}"
        worker_dir.mkdir(parents=True, exist_ok=True)

        worker_cfg = {
            "batch_id": BATCH_ID,
            "shard_index": s_idx,
            "num_shards": NUM_SHARDS,
            "split": f"scale50_56_60b_s{s_idx:02d}",
            "puzzle_ids": sh["puzzle_ids"],
            "mode": "gpu",
            "threads": 4,
            "time_budget_sec": 4200,
            "build_timeout_sec": 600,
            "competition_slug": COMPETITION_SLUG,
            "dataset_ref": dataset_ref,
            "build_cmd": "",
            "run_cmd": run_cmd,
        }
        (worker_dir / "worker.py").write_text(render_worker_script(worker_cfg), encoding="utf-8")

        meta = {
            "id": kernel_ref,
            "title": slugify_title_from_slug(slug_tail),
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
            resp, push_sec, err = push_kernel_with_retry(
                worker_dir, args.accelerator, max_attempts=args.max_push_attempts, retry_sleep_sec=args.retry_sleep
            )
            if err:
                raise RuntimeError(f"Failed to push {kernel_ref}: {err}")
            ver = getattr(resp, "versionNumber", None) or getattr(resp, "version_number", None)
            srv = verify_kernel_private_on_server(kernel_ref)
            if not srv.get("is_private"):
                raise RuntimeError(f"SECURITY FAILURE: server reports {kernel_ref} is not private!")
            if not srv.get("enable_gpu") or srv.get("enable_internet"):
                raise RuntimeError(f"CONFIG FAILURE: server reports gpu={srv.get('enable_gpu')} net={srv.get('enable_internet')} for {kernel_ref}!")
            w_rec["version_number"] = ver or srv.get("current_version_number")
            w_rec["push_sec"] = push_sec
            w_rec["server_privacy_check"] = srv
            print(
                f"[PUSHED PRIVATE] {kernel_ref} v{w_rec['version_number']} "
                f"is_private={srv['is_private']} gpu={srv['enable_gpu']} net={srv['enable_internet']} "
                f"shape={srv['machine_shape']} ({push_sec}s)",
                flush=True,
            )

        workers_recs.append(w_rec)

    manifest = {
        "batch_id": BATCH_ID,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "mode": "gpu",
        "accelerator": args.accelerator,
        "dataset_ref": dataset_ref,
        "competition_slug": COMPETITION_SLUG,
        "total_puzzles": cohort_spec["total_puzzles"],
        "init_total_ops": cohort_spec["init_total_ops"],
        "init_snap_csv": str(INIT_SNAP_CSV),
        "cohort_json": str(COHORT_JSON),
        "quota_before": quota_before,
        "package_info": pkg_info,
        "workers": workers_recs,
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[MANIFEST] Wrote {MANIFEST_PATH}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
