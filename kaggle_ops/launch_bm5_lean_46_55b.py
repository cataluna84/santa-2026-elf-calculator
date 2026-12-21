#!/usr/bin/env python3
"""Prepare & launch TASK-88 Pure-GPU BM v5-Lean (Dense-K5 16M+3M, Soft-Reg-Cap <= 54)
across 140 puzzles (100% ind+mix, 100% disjoint from TASK-87):
  - ALL 129 remaining unseen 46-55b ind+mix (57 ind + 72 mix, disjoint from TASK-84 & TASK-86)
  - PLUS 11 56-60b puzzles from TASK-86: all 10 newly decompressed pk48 -> <=47 puzzles
    plus 1 fill from highest-delta TASK-86 56-60b winners (scored_0405, -4 ops, 299 ops)
  - Frozen baseline snapshot: runs/kaggle_bm5_lean_46_55b/init_139413.csv (139,413 ops, pk48=46)
  - 2 concurrent strictly PRIVATE Kaggle 2x Tesla T4 GPU shards (~1.10h GPU total, <= 1.30h cap):
      * cataluna84/santa-2026-bm5-lean-46-55b-00 (70 puzzles: 35 GPU0 + 35 GPU1)
      * cataluna84/santa-2026-bm5-lean-46-55b-01 (70 puzzles: 35 GPU0 + 35 GPU1)
  - Pure-GPU efficiency rule (from TASK-86 +33% ROI finding):
      * NO Stage 2 CPU Triwalk v9 build or run on GPU kernels!
      * Remote 0-warning build of cuda/bilinear_mitm_v5 (sm_75) only (skip redundant unit tests).
      * bilinear_mitm_v5 --warm-only --lean --cold-restarts 0 --bloom-mb 8192
                         --no-ediv-k5 --no-pass-c3
                         --k5-samples 16777216 --k5-wing-samples 3145728
                         --seconds-per-puzzle 55 --gpus 1 --gpu 0 --k7-mode fast
  - Strict per-puzzle monotone min(init_139413, bm5_lean).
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

DATASET_SLUG = "santa-2026-bm5-lean-46-55b"
DATASET_TITLE = "Santa 2026 BM5 Lean 46-55b Bundle"
BATCH_ID = "kaggle_bm5_lean_46_55b"
KERNEL_PREFIX = "santa-2026-bm5-lean-46-55b"

RUN_DIR = WORKSPACE_ROOT / "runs/kaggle_bm5_lean_46_55b"
INIT_SNAP_CSV = RUN_DIR / "init_139413.csv"
SHARDS_JSON = RUN_DIR / "cohort140_shards.json"
MANIFEST_PATH = RUN_DIR / "batch_manifest.json"

SNAP_DIR = WORKSPACE_ROOT / "kaggle_ops/staging/bm5_lean_46_55b_snapshot"
WARMSTART_SRC = WORKSPACE_ROOT / "submissions/cleanroom_wave8_current.csv"
TASK84_CSV = WORKSPACE_ROOT / "runs/kaggle_bm_v5_pilot30/bm_v5_pilot30_best.csv"
TASK86_BEST_CSV = WORKSPACE_ROOT / "runs/kaggle_bm5_lean_56_60b/bm5_lean_56_60b_best.csv"
TASK86_SUMMARY_JSON = WORKSPACE_ROOT / "runs/kaggle_bm5_lean_56_60b/analysis_summary.json"
TASK87_META_JSON = WORKSPACE_ROOT / "runs/kaggle_v9_sm_top260_p3/sm_top260_p3_meta.json"
PUZZLES_CSV = WORKSPACE_ROOT / "data/puzzles.csv"
SCORED_META_PATH = WORKSPACE_ROOT / "benchmarks/scored_metadata.json"

EXPECTED_HEAD_OPS = 139413

WORKER_RUNNER_SRC = r'''#!/usr/bin/env python3
"""Private Kaggle 2x Tesla T4 PURE-GPU worker runner for TASK-88 (BM v5-Lean only):
  Step 0:  Remote 0-warning build of cuda/bilinear_mitm_v5 (sm_75) only (no TW9, no redundant unit tests).
  Stage 1: bilinear_mitm_v5 (--warm-only --lean --cold-restarts 0 --bloom-mb 8192
           --no-ediv-k5 --no-pass-c3 --k5-samples 16777216 --k5-wing-samples 3145728,
           55s/p, Soft-Reg-Cap <= 54 ON, 2 parallel T4 GPUs, 2 checkpointed sub-batches/GPU).
  NO Stage 2 CPU Triwalk v9 on GPU (TASK-86 +33% GPU ROI rule).
  Strict per-puzzle monotone min(init_139413, bm5_lean), preserving equal-ops bm5_lean candidates
  so finalize_bm5_lean_46_55b.py can tie-break by strictly lower peak_live_regs.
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

BMITM_SEC = 55
BMITM_BLOOM_MB = 8192
BMITM_K7_MODE = "fast"
BMITM_K5_CORE = 16777216   # 16M core streamed D2 probes
BMITM_K5_WING = 3145728    # 3M outer-wing streamed D2 probes
BM_SUB_BATCHES = 2

SHARD_GPU_SEEDS = {
    0: {0: 88100, 1: 88101},
    1: {0: 88102, 1: 88103},
}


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


def build_bm_v5_only(work_dir: Path, build_dir: Path, puzzles_csv: Path, output_dir: Path) -> dict:
    if build_dir.exists():
        shutil.rmtree(build_dir)
    build_dir.mkdir(parents=True, exist_ok=True)
    shutil.copytree(work_dir / "cuda", build_dir / "cuda")
    shutil.copytree(work_dir / "cpp", build_dir / "cpp")

    data_dir = build_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    os.symlink(str(puzzles_csv), str(data_dir / "puzzles.csv"))

    bm_dir = build_dir / "cuda" / "bilinear_mitm_v5"
    attempts = []
    r1 = run_capture(["make", "-C", str(bm_dir), "CUDA_ARCH=sm_75", "-j4", "bilinear_mitm_v5"], cwd=build_dir, timeout=600)
    attempts.append({
        "attempt": "make_cpp20_sm75",
        "rc": r1["rc"],
        "elapsed_sec": r1["elapsed_sec"],
        "warning_count": count_compiler_warnings(r1["stderr"]),
        "stderr_tail": r1["stderr"][-4000:],
    })
    (output_dir / "build_bm_v5.log").write_text(r1["stdout"] + "\n--- STDERR ---\n" + r1["stderr"], encoding="utf-8")
    bm_bin = bm_dir / "bilinear_mitm_v5"
    if r1["rc"] != 0 or not bm_bin.is_file():
        run_capture(["make", "-C", str(bm_dir), "clean"], cwd=build_dir, timeout=60)
        r2 = run_capture(
            [
                "make", "-C", str(bm_dir), "CUDA_ARCH=sm_75",
                "NVCC_FLAGS=-O3 -std=c++17 -arch=sm_75 -Xcompiler -Wall,-Wextra",
                "-j4", "bilinear_mitm_v5",
            ],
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

    help_check = run_capture([str(bm_bin), "--help"], cwd=build_dir, timeout=30) if bm_bin.is_file() else {"rc": -1}
    ok = bm_bin.is_file() and (help_check["rc"] in (0, 1))
    return {
        "all_ok": ok,
        "bilinear_mitm_v5": {
            "ok": ok,
            "binary": str(bm_bin) if bm_bin.is_file() else None,
            "warning_count": attempts[-1]["warning_count"],
            "help_rc": help_check["rc"],
            "attempts": attempts,
        },
    }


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
        print("Usage: bm5_lean_46_55b_worker_runner.py <shard_spec.json>", file=sys.stderr)
        return 2

    spec = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    shard_idx = int(spec["shard_index"])
    all_puzzle_ids = list(spec["puzzle_ids"])
    puzzles_csv = Path(spec["puzzles_csv"])
    work_dir = Path(spec["work_dir"])
    output_dir = Path(spec["output_dir"])
    outer_budget = int(spec.get("time_budget_sec", 3600))
    deadline = t0 + max(1200, outer_budget - 120)

    shards_meta = json.loads((work_dir / "shards" / "cohort140_shards.json").read_text(encoding="utf-8"))
    shard_info = shards_meta["shards"][shard_idx]
    gpu_halves = [list(shard_info["gpu0_ids"]), list(shard_info["gpu1_ids"])]
    assert set(gpu_halves[0]) | set(gpu_halves[1]) == set(all_puzzle_ids)

    init_csv = work_dir / "warmstart" / "init_139413.csv"
    if not init_csv.is_file():
        raise FileNotFoundError(f"Missing warm-start CSV: {init_csv}")
    init_map = load_csv_map(init_csv)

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
        f"[runner] TASK-88 PURE-GPU bm5_lean_46_55b shard={shard_idx}: n={len(all_puzzle_ids)} "
        f"(gpu0={len(gpu_halves[0])}, gpu1={len(gpu_halves[1])}) n_gpus={n_gpus} {BMITM_SEC}s/p",
        flush=True,
    )
    print(f"[runner] nvcc: {nvcc_ver['stdout'].strip()}", flush=True)
    print(f"[runner] g++: {gxx_ver['stdout'].splitlines()[0] if gxx_ver['stdout'] else ''}", flush=True)
    if n_gpus < 1:
        raise RuntimeError("No CUDA GPUs detected!")

    # 2. Step 0: Remote 0-warning build of bilinear_mitm_v5 (sm_75) ONLY
    build_dir = Path("/tmp/build_bm5_lean_46_55b")
    print("[runner] Compiling bilinear_mitm_v5 (sm_75, pure-GPU, no TW9, skip redundant unit tests)...", flush=True)
    build_info = build_bm_v5_only(work_dir, build_dir, puzzles_csv, output_dir)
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
    print(
        f"[runner] Build OK: bm_v5={build_info['bilinear_mitm_v5']['attempts'][-1]['elapsed_sec']}s "
        f"(warnings={bm_warns}, help_rc={build_info['bilinear_mitm_v5']['help_rc']})",
        flush=True,
    )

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

    run_tmp = Path("/tmp/run_tmp_bm5_lean_46_55b")
    if run_tmp.exists():
        shutil.rmtree(run_tmp)
    run_tmp.mkdir(parents=True, exist_ok=True)

    # 4. Pure-GPU Stage 1: bilinear_mitm_v5 (Dense-K5 16M+3M, 55s/p, 8192 MiB Bloom) on 2x T4 parallel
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
            rem = max(300, int(deadline - time.perf_counter()))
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

    stop_tel.set()
    tel_thread.join(timeout=5.0)
    tel_summary = summarize_telemetry(tel_samples_ts, n_gpus)
    (output_dir / f"shard_{shard_idx}_gpu_telemetry.json").write_text(
        json.dumps({"n_gpus": n_gpus, "interval_sec": 20, "summary": tel_summary, "samples": tel_samples_ts}, indent=2) + "\n",
        encoding="utf-8",
    )

    # Merge GPU 0 + GPU 1 outputs & bench JSONs
    bm5_map = {}
    all_bm_bench_puzzles = []
    all_bm_bench_jsons = []
    for g_idx in (0, 1):
        gm = load_csv_map(output_dir / f"gpu{g_idx}_bm5_lean.csv")
        bm5_map.update(gm)
        all_bm_bench_puzzles.extend(gpu_worker_reports[g_idx].pop("bench_puzzles", []))
        all_bm_bench_jsons.extend(gpu_worker_reports[g_idx].pop("bench_jsons", []))

    for pid in all_puzzle_ids:
        if pid not in bm5_map or program_len(bm5_map[pid]) > program_len(init_map[pid]):
            bm5_map[pid] = init_map[pid]

    bm5_csv = output_dir / f"shard_{shard_idx}_bm5_lean.csv"
    write_csv_atomic(bm5_csv, all_puzzle_ids, bm5_map)

    best_csv = output_dir / f"shard_{shard_idx}_best.csv"
    write_csv_atomic(best_csv, all_puzzle_ids, bm5_map)

    merged_bench_summary = merge_bench_summaries(all_bm_bench_jsons)
    by_pid_bench = {p["id"]: p for p in all_bm_bench_puzzles if isinstance(p, dict) and "id" in p}
    ordered_bench = [by_pid_bench[pid] for pid in all_puzzle_ids if pid in by_pid_bench]
    sample_cfg = all_bm_bench_jsons[0].get("config") if all_bm_bench_jsons else {}
    sample_gpu = all_bm_bench_jsons[0].get("gpu") if all_bm_bench_jsons else {}
    (output_dir / f"shard_{shard_idx}_bm5_lean_bench.json").write_text(
        json.dumps(
            {
                "engine": "bilinear_mitm_v5_lean_pure_gpu",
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
    per_puzzle = []
    for pid in all_puzzle_ids:
        il = program_len(init_map[pid])
        bl = program_len(bm5_map[pid])
        per_puzzle.append({
            "id": pid,
            "init": il,
            "bm5_lean": bl,
            "best": min(il, bl),
            "delta_total": min(il, bl) - il,
        })

    all_rcs = [gpu_worker_reports[0]["rc"], gpu_worker_reports[1]["rc"]]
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
        "gpu_wall_sec": gpu_wall_sec,
        "total_elapsed_sec": total_sec,
        "config": {
            "pure_gpu": True,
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
        },
        "gpu_workers": gpu_worker_reports,
        "bm5_lean_bench_summary": merged_bench_summary,
        "stage_ops": {
            "init_total_ops": bm5_sum["init_total_ops"],
            "bm5_lean": bm5_sum,
            "combined_monotone": {
                "init_total_ops": bm5_sum["init_total_ops"],
                "best_total_ops": bm5_sum["monotone_vs_init_ops"],
                "delta_ops": bm5_sum["monotone_delta_vs_init"],
                "improved_puzzles": bm5_sum["strict_wins_vs_init"],
            },
        },
        "per_puzzle": per_puzzle,
        "gpu_telemetry_summary": tel_summary,
        "all_rcs": all_rcs,
    }
    (output_dir / f"shard_{shard_idx}_stats.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")

    print(
        f"[runner] SHARD {shard_idx} PURE-GPU ALL DONE n={len(all_puzzle_ids)} "
        f"init={bm5_sum['init_total_ops']} -> bm5_lean={bm5_sum['monotone_vs_init_ops']} "
        f"(delta={bm5_sum['monotone_delta_vs_init']}, wins={bm5_sum['strict_wins_vs_init']}/{len(all_puzzle_ids)}, "
        f"pk48={merged_bench_summary.get('pk48_init')}->{merged_bench_summary.get('pk48_final')}, "
        f"k5_total={v5a.get('k5_total_wins')}(-{v5a.get('k5_total_ops_saved')}), "
        f"k5_stream={v5a.get('k5_stream_wins')}(-{v5a.get('k5_stream_ops_saved')}, avg={v5a.get('avg_ms_k5')}ms), "
        f"soft_wins={v4a.get('soft_reg_cap_wins')}/{v4a.get('soft_reg_cap_attempts')}) "
        f"gpu_wall={gpu_wall_sec}s total={total_sec}s rcs={all_rcs}",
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


def load_csv_ids(path: Path, expected_count: int) -> set[str]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing CSV: {path}")
    ids: set[str] = set()
    with path.open("r", encoding="utf-8", newline="") as f:
        r = csv.reader(f)
        hdr = next(r, None)
        if hdr != ["id", "program"]:
            raise ValueError(f"Unexpected header in {path}: {hdr}")
        for row in r:
            if len(row) >= 2 and row[0].strip():
                ids.add(row[0].strip())
    if len(ids) != expected_count:
        raise ValueError(f"Expected {expected_count} IDs in {path}, got {len(ids)}")
    return ids


def build_cohort140_shards(init_progs: dict[str, str], init_lens: dict[str, int]) -> dict:
    task84_ids = load_csv_ids(TASK84_CSV, 30)
    task86_ids = load_csv_ids(TASK86_BEST_CSV, 129)
    seen_bm5_ids = task84_ids | task86_ids

    task87_ids: set[str] = set()
    if TASK87_META_JSON.is_file():
        t87_rows = json.loads(TASK87_META_JSON.read_text(encoding="utf-8"))
        task87_ids = {r["id"] for r in t87_rows if isinstance(r, dict) and "id" in r}

    meta = json.loads(SCORED_META_PATH.read_text(encoding="utf-8"))["puzzles"]
    puzzles = load_puzzles(str(PUZZLES_CSV))

    # 1. ALL 129 unseen 46-55b ind+mix puzzles (not in TASK-84 or TASK-86)
    unseen_46_55: list[dict] = []
    for pid, puz in sorted(puzzles.items()):
        m = meta[pid]
        fam = m.get("predicted_family", "")
        if fam not in ("independent", "mixed"):
            continue
        max_bits = max(t.bit_length() for t in puz.targets)
        if not (46 <= max_bits <= 55):
            continue
        if pid in seen_bm5_ids:
            continue

        prog = json.loads(init_progs[pid])
        vr = verify_program(puz, prog, compute_diagnostics=True)
        if not vr.valid:
            raise RuntimeError(f"Invalid warm-start program for {pid}: {vr.error}")
        pk = int(vr.peak_live_regs)
        stratum = "46_55b_ind" if fam == "independent" else "46_55b_mix"
        unseen_46_55.append({
            "id": pid,
            "family": fam,
            "stratum": stratum,
            "sub_stratum": stratum,
            "band": "46_55",
            "max_bits": max_bits,
            "n_targets": len(puz.targets),
            "target_bits": sum(t.bit_length() for t in puz.targets),
            "ceiling_ratio": round(max(puz.targets) / puz.value_limit, 5),
            "ceiling_band": m.get("ceiling_band", "unknown"),
            "init_len": int(init_lens[pid]),
            "init_peak": pk,
        })

    assert len(unseen_46_55) == 129, f"Expected 129 unseen 46-55b ind+mix, got {len(unseen_46_55)}"

    # 2. PLUS 11 56-60b puzzles from TASK-86:
    #    prioritize all newly decompressed pk48 -> <=47 56-60b puzzles (10),
    #    then fill up to 11 from highest-delta TASK-86 56-60b winners (scored_0405, -4 ops).
    s86 = json.loads(TASK86_SUMMARY_JSON.read_text(encoding="utf-8"))
    rows86_56_60 = [r for r in s86["per_puzzle"] if r.get("band") == "56_60"]

    decomp_56_60 = [r for r in rows86_56_60 if int(r["init_peak"]) >= 48 and int(r["best_peak"]) < 48]
    decomp_56_60.sort(key=lambda r: (r["delta_total"], -int(init_lens[r["id"]]), r["id"]))
    decomp_ids = {r["id"] for r in decomp_56_60}

    rem_winners = [r for r in rows86_56_60 if int(r["delta_total"]) < 0 and r["id"] not in decomp_ids]
    rem_winners.sort(key=lambda r: (int(r["delta_total"]), -int(init_lens[r["id"]]), r["id"]))

    sel_56_60_meta = decomp_56_60[:11]
    if len(sel_56_60_meta) < 11:
        sel_56_60_meta.extend(rem_winners[: 11 - len(sel_56_60_meta)])
    assert len(sel_56_60_meta) == 11, f"Expected 11 56-60b puzzles, got {len(sel_56_60_meta)}"

    sel_56_60: list[dict] = []
    for r86 in sel_56_60_meta:
        pid = r86["id"]
        puz = puzzles[pid]
        m = meta[pid]
        fam = m.get("predicted_family", "")
        max_bits = max(t.bit_length() for t in puz.targets)
        assert max_bits >= 56 and fam in ("independent", "mixed")
        prog = json.loads(init_progs[pid])
        vr = verify_program(puz, prog, compute_diagnostics=True)
        if not vr.valid:
            raise RuntimeError(f"Invalid warm-start program for {pid}: {vr.error}")
        pk = int(vr.peak_live_regs)
        is_decomp = pid in decomp_ids
        sel_56_60.append({
            "id": pid,
            "family": fam,
            "stratum": "56_60b_decompressed",
            "sub_stratum": "56_60b_decomp_pk48" if is_decomp else "56_60b_top_win_fill",
            "band": "56_60",
            "max_bits": max_bits,
            "n_targets": len(puz.targets),
            "target_bits": sum(t.bit_length() for t in puz.targets),
            "ceiling_ratio": round(max(puz.targets) / puz.value_limit, 5),
            "ceiling_band": m.get("ceiling_band", "unknown"),
            "init_len": int(init_lens[pid]),
            "init_peak": pk,
            "task86_init_peak": int(r86["init_peak"]),
            "task86_best_peak": int(r86["best_peak"]),
            "task86_delta": int(r86["delta_total"]),
        })

    items = unseen_46_55 + sel_56_60
    assert len(items) == 140, f"Expected 140 puzzles, got {len(items)}"
    all_id_set = {x["id"] for x in items}
    assert len(all_id_set) == 140
    assert not (all_id_set & task87_ids), f"Cohort overlaps TASK-87: {all_id_set & task87_ids}"

    # Sort by descending current ops (-init_len, -init_peak, id) and snake-balance across 4 GPU slots:
    # slots 0,2 -> shard 0 (gpu0=35, gpu1=35 -> 70); slots 1,3 -> shard 1 (gpu0=35, gpu1=35 -> 70)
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
    assert len(s0_g0) == 35 and len(s0_g1) == 35 and len(s1_g0) == 35 and len(s1_g1) == 35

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
        "cohort_rule": (
            "ALL 129 unseen 46-55b ind+mix (57 ind + 72 mix, disjoint from TASK-84 & TASK-86) + "
            "11 56-60b from TASK-86 (10 newly decompressed pk48->=47 + 1 top-delta -4 winner scored_0405); "
            "100% disjoint from TASK-87"
        ),
        "total_puzzles": len(items),
        "init_total_ops": sum(x["init_len"] for x in items),
        "total_targets": sum(x["n_targets"] for x in items),
        "strata": dict(sorted(Counter(x["stratum"] for x in items).items())),
        "sub_strata": dict(sorted(Counter(x["sub_stratum"] for x in items).items())),
        "peaks": dict(sorted(Counter(str(x["init_peak"]) for x in items).items())),
        "excluded_task84_count": len(task84_ids),
        "excluded_task86_46_55b_count": 12,
        "verified_disjoint_task87_count": len(task87_ids),
        "all_ids": [x["id"] for x in items],
        "shards": shards,
        "puzzles": items,
    }
    SHARDS_JSON.write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")
    return spec


def write_filtered_csv(src: Path, dst: Path, allowed_ids: list[str]) -> int:
    allowed = set(allowed_ids)
    progs: dict[str, str] = {}
    with src.open("r", encoding="utf-8", newline="") as f:
        r = csv.reader(f)
        hdr = next(r, None)
        if hdr != ["id", "program"]:
            raise ValueError(f"Unexpected header in {src}: {hdr}")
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


def prepare_snapshot(shards_spec: dict) -> None:
    if SNAP_DIR.exists():
        shutil.rmtree(SNAP_DIR)

    for rel in (
        "cuda/bilinear_mitm_v5",
        "cpp/include",
        "cpp/scheduler",
        "warmstart",
        "shards",
    ):
        (SNAP_DIR / rel).mkdir(parents=True, exist_ok=True)

    # 1. Clean-room cuda/bilinear_mitm_v5 sources ONLY (no TW9, no redundant tests)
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
    )
    for fname in v5_files:
        src = WORKSPACE_ROOT / "cuda/bilinear_mitm_v5" / fname
        if not src.is_file():
            raise FileNotFoundError(f"Missing bilinear_mitm_v5 source: {src}")
        shutil.copy2(src, SNAP_DIR / "cuda/bilinear_mitm_v5" / fname)

    # 2. Required shared headers for bilinear_mitm_v5 Makefile (-I../../cpp/include -I../../cpp/scheduler)
    shutil.copy2(WORKSPACE_ROOT / "cpp/include/verifier.hpp", SNAP_DIR / "cpp/include/verifier.hpp")
    shutil.copy2(WORKSPACE_ROOT / "cpp/scheduler/reg_sched.hpp", SNAP_DIR / "cpp/scheduler/reg_sched.hpp")

    # 3. Filtered 140-row warmstart (NO competition data/puzzles.csv!)
    all_ids = shards_spec["all_ids"]
    init_n = write_filtered_csv(INIT_SNAP_CSV, SNAP_DIR / "warmstart/init_139413.csv", all_ids)
    assert init_n == 140, f"Expected 140 warmstart rows, got {init_n}"

    shutil.copy2(SHARDS_JSON, SNAP_DIR / "shards/cohort140_shards.json")

    runner_path = SNAP_DIR / "bm5_lean_46_55b_worker_runner.py"
    runner_path.write_text(WORKER_RUNNER_SRC, encoding="utf-8")
    runner_path.chmod(0o755)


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
    shards_spec = build_cohort140_shards(init_progs, init_lens)
    print(
        f"[COHORT140] n={shards_spec['total_puzzles']} total_ops={shards_spec['init_total_ops']} "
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
    if not args.skip_package:
        prepare_snapshot(shards_spec)
        staged = build_staged_dataset(
            slug=DATASET_SLUG,
            title=DATASET_TITLE,
            username=username,
            includes=["cuda", "cpp", "warmstart", "shards", "bm5_lean_46_55b_worker_runner.py"],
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
                version_notes="TASK-88 Pure-GPU BM v5-Lean (Dense-K5 16M+3M, Soft-Reg-Cap<=54, 55s/p) on 129 unseen 46-55b ind+mix + 11 decompressed 56-60b from init_139413",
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

        run_cmd = "python3 /tmp/santa_work/bm5_lean_46_55b_worker_runner.py {shard_spec}"
        worker_cfg = {
            "batch_id": BATCH_ID,
            "shard_index": s_idx,
            "num_shards": 2,
            "split": f"bm5_lean_46_55b_s{s_idx:02d}",
            "puzzle_ids": sh["puzzle_ids"],
            "mode": "gpu",
            "threads": 4,
            "time_budget_sec": 3600,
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
        "task_id": "TASK-88",
        "experiment_id": "EXP-082_bm5_lean_46_55b",
        "created_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "dry_run": args.dry_run,
        "dataset_ref": dataset_ref,
        "init_snapshot_csv": str(INIT_SNAP_CSV),
        "shards_json": str(SHARDS_JSON),
        "quota_before": quota_before,
        "package_info": pkg_info,
        "workers": workers,
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[MANIFEST] saved {MANIFEST_PATH}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
