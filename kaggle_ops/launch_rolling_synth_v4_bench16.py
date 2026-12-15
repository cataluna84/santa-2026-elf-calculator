#!/usr/bin/env python3
"""Prepare TASK-58 Rolling-Synth v4 Hyper-MITM (16-puzzle 46-60b benchmark) snapshot,
push strictly PRIVATE Kaggle dataset cataluna84/santa-2026-rolling-synth-v4-dev, and launch
1 strictly PRIVATE Kaggle 2x Tesla T4 GPU benchmark kernel (cataluna84/santa-2026-rolling-synth-v4-bench16):
  0) Remote compile (sm_75) of rolling_synth_v4, test_rolling_synth_v4, bilinear_mitm v3, triwalk_v8
     + run ./test_rolling_synth_v4 on Tesla T4 (fail-fast)
  1) 2 parallel Tesla T4 GPU workers (8 puzzles per GPU, balanced 3x 46-55b + 5x 56-60b >0.9):
       Stage 1: rolling_synth_v4 (65s/p, 6144 MiB Bloom, --init-csv init_141121.csv, --warm-fraction 0.45)
                -> v4_cold.csv (pure cold) + v4_best.csv (cold_or_warm) + v4_bench.json
       Stage 2: bilinear_mitm v3 (25s/p, 4096 MiB Bloom, --warm-only --cold-restarts 0 --gpus 1 --k7-mode fast)
                on monotone best min(init_141121, v4_best) -> v4_bm.csv
  2) Stage 3: triwalk_v8 on 4 Kaggle CPUs (band46=--no-mitm3 --no-internal-lll; band56=+--no-midtree-rr):
       Pass 3C (25s/p, pure cold):    init=v4_cold.csv, pool=v4_cold.csv -> v4_tw_pure.csv
       Pass 3A (45s/p, crossover A):  init=v4_bm.csv,   pool=init_141121.csv,v4_best.csv,v4_cold.csv -> v4_tw_a.csv
       Pass 3B (30s/p, crossover B):  init=opposite_basin.csv, pool=v4_bm.csv,init_141121.csv,v4_best.csv,v4_cold.csv -> v4_tw_b.csv
  3) Outputs v4_cold.csv, v4_best.csv, v4_bm.csv, v4_tw_pure.csv, v4_tw_a.csv, v4_tw_b.csv,
     v4_pure_best.csv, rolling_v4_bench16_best.csv, v4_bench.json, bench_stats.json, gpu_telemetry.json.
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from kaggle_ops.common import (
    COMPETITION_SLUG,
    DEFAULT_GENERATED_DIR,
    WORKSPACE_ROOT,
    enforce_private_kernel_metadata,
    get_username,
    slugify_title_from_slug,
    verify_kernel_private_on_server,
)
from kaggle_ops.package_dataset import build_staged_dataset, push_private_dataset
from kaggle_ops.worker_template import render_worker_script

csv.field_size_limit(16 * 1024 * 1024)

DATASET_SLUG = "santa-2026-rolling-synth-v4-dev"
DATASET_TITLE = "Santa 2026 Rolling Synth v4 Dev Bundle"
KERNEL_SLUG_TAIL = "santa-2026-rolling-synth-v4-bench16"
BATCH_ID = "rolling_synth_v4_bench16"

RUN_DIR = WORKSPACE_ROOT / "runs/rolling_synth_v4"
KAGGLE_OUT_DIR = RUN_DIR / "kaggle_bench"
INIT_SNAP_CSV = RUN_DIR / "init_141121.csv"
BENCH16_IDS_TXT = RUN_DIR / "bench16_ids.txt"
SPEC_JSON = KAGGLE_OUT_DIR / "bench16_spec.json"
MANIFEST_PATH = KAGGLE_OUT_DIR / "batch_manifest.json"

SNAP_DIR = WORKSPACE_ROOT / "kaggle_ops/staging/rolling_synth_v4_dev_snapshot"
WARMSTART_SRC = WORKSPACE_ROOT / "submissions/cleanroom_wave8_current.csv"
PUZZLES_CSV = WORKSPACE_ROOT / "data/puzzles.csv"
SCORED_META_PATH = WORKSPACE_ROOT / "benchmarks/scored_metadata.json"

# Locked 16-puzzle 46-60b hard benchmark split evenly across 2 Tesla T4 GPUs
# Each GPU gets 3x 46-55b (ind+mix) and 5x 56-60b >0.9 (ind+mix)
GPU0_IDS = [
    "scored_0837", "scored_0661", "scored_0037",
    "scored_0255", "scored_0982", "scored_0051", "scored_0119", "scored_0168",
]
GPU1_IDS = [
    "scored_0905", "scored_1000", "scored_0671",
    "scored_0728", "scored_0848", "scored_0218", "scored_0819", "scored_0405",
]
BAND46_IDS = ["scored_0837", "scored_0661", "scored_0037", "scored_0905", "scored_1000", "scored_0671"]
BAND56_IDS = [
    "scored_0255", "scored_0982", "scored_0051", "scored_0119", "scored_0168",
    "scored_0728", "scored_0848", "scored_0218", "scored_0819", "scored_0405",
]

WORKER_RUNNER_SRC = r'''#!/usr/bin/env python3
"""Private Kaggle 2x Tesla T4 GPU worker runner for TASK-58 Rolling-Synth v4 Hyper-MITM 16-puzzle benchmark."""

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

V4_SEC = 65
V4_BLOOM_MB = 6144
V4_WARM_FRAC = 0.45
BMITM_SEC = 25
BMITM_BLOOM_MB = 4096
BMITM_K7_MODE = "fast"
TW_PURE_SEC = 25
TW_A_SEC = 45
TW_B_SEC = 30
TW_THREADS = 4

GPU_SEEDS = {0: 84001, 1: 84002}
TW_BASE_SEED = 94000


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


def build_all_binaries(work_dir: Path, build_dir: Path, puzzles_csv: Path) -> dict:
    if build_dir.exists():
        shutil.rmtree(build_dir)
    build_dir.mkdir(parents=True, exist_ok=True)
    shutil.copytree(work_dir / "cuda", build_dir / "cuda")
    shutil.copytree(work_dir / "cpp", build_dir / "cpp")

    data_dir = build_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    os.symlink(str(puzzles_csv), str(data_dir / "puzzles.csv"))

    results = {}

    # 1. Build rolling_synth_v4 + test_rolling_synth_v4 (sm_75, C++20 with C++17 nvcc fallback)
    v4_dir = build_dir / "cuda" / "rolling_synth_v4"
    v4_attempts = []
    r1 = run_capture(["make", "-C", str(v4_dir), "CUDA_ARCH=sm_75", "-j4", "all"], cwd=build_dir, timeout=600)
    v4_attempts.append({"attempt": "make_cpp20_sm75", "rc": r1["rc"], "elapsed_sec": r1["elapsed_sec"], "stdout_tail": r1["stdout"][-1500:], "stderr_tail": r1["stderr"][-2500:]})
    if r1["rc"] != 0 or not (v4_dir / "rolling_synth_v4").is_file() or not (v4_dir / "test_rolling_synth_v4").is_file():
        run_capture(["make", "-C", str(v4_dir), "clean"], cwd=build_dir, timeout=60)
        r2 = run_capture(
            [
                "make", "-C", str(v4_dir), "CUDA_ARCH=sm_75",
                "NVCC_FLAGS=-O3 -std=c++17 -arch=sm_75 -Xcompiler -Wall,-Wextra -isystem ../../cpp/include -isystem ../../cpp/scheduler -I.",
                "-j4", "all",
            ],
            cwd=build_dir, timeout=600,
        )
        v4_attempts.append({"attempt": "make_nvcc_cpp17_sm75", "rc": r2["rc"], "elapsed_sec": r2["elapsed_sec"], "stdout_tail": r2["stdout"][-1500:], "stderr_tail": r2["stderr"][-2500:]})
    v4_bin = v4_dir / "rolling_synth_v4"
    v4_test_bin = v4_dir / "test_rolling_synth_v4"
    results["rolling_synth_v4"] = {
        "ok": v4_bin.is_file() and v4_test_bin.is_file(),
        "binary": str(v4_bin) if v4_bin.is_file() else None,
        "test_binary": str(v4_test_bin) if v4_test_bin.is_file() else None,
        "attempts": v4_attempts,
    }

    # 2. Build bilinear_mitm v3 (sm_75)
    bm_dir = build_dir / "cuda" / "bilinear_mitm"
    bm_attempts = []
    r1 = run_capture(["make", "-C", str(bm_dir), "CUDA_ARCH=sm_75", "-j4", "bilinear_mitm"], cwd=build_dir, timeout=600)
    bm_attempts.append({"attempt": "make_cpp20_sm75", "rc": r1["rc"], "elapsed_sec": r1["elapsed_sec"], "stderr_tail": r1["stderr"][-2000:]})
    if r1["rc"] != 0 or not (bm_dir / "bilinear_mitm").is_file():
        run_capture(["make", "-C", str(bm_dir), "clean"], cwd=build_dir, timeout=60)
        r2 = run_capture(
            ["make", "-C", str(bm_dir), "CUDA_ARCH=sm_75", "NVCC_FLAGS=-O3 -std=c++17 -arch=sm_75 -Xcompiler -Wall,-Wextra", "-j4", "bilinear_mitm"],
            cwd=build_dir, timeout=600,
        )
        bm_attempts.append({"attempt": "make_nvcc_cpp17_sm75", "rc": r2["rc"], "elapsed_sec": r2["elapsed_sec"], "stderr_tail": r2["stderr"][-2000:]})
    bm_bin = bm_dir / "bilinear_mitm"
    results["bilinear_mitm"] = {"ok": bm_bin.is_file(), "binary": str(bm_bin) if bm_bin.is_file() else None, "attempts": bm_attempts}

    # 3. Build triwalk_v8
    tw_bin = build_dir / "triwalk_v8"
    tw_attempts = []
    tw_cmd1 = [
        "g++", "-O3", "-std=c++20", "-march=native", "-fopenmp", "-pthread",
        "-Wall", "-Wextra", "-Wpedantic",
        f"-I{build_dir / 'cpp' / 'include'}",
        f"-I{build_dir / 'cpp' / 'scheduler'}",
        str(build_dir / "cpp" / "triwalk_v8" / "triwalk_cli.cpp"),
        "-o", str(tw_bin),
    ]
    r1 = run_capture(tw_cmd1, cwd=build_dir, timeout=600)
    tw_attempts.append({"attempt": "g++_native_openmp", "rc": r1["rc"], "elapsed_sec": r1["elapsed_sec"], "stderr_tail": r1["stderr"][-2000:]})
    if r1["rc"] != 0 or not tw_bin.is_file():
        tw_cmd2 = [
            "g++", "-O3", "-std=c++20", "-fopenmp", "-pthread",
            "-Wall", "-Wextra", "-Wpedantic",
            f"-I{build_dir / 'cpp' / 'include'}",
            f"-I{build_dir / 'cpp' / 'scheduler'}",
            str(build_dir / "cpp" / "triwalk_v8" / "triwalk_cli.cpp"),
            "-o", str(tw_bin),
        ]
        r2 = run_capture(tw_cmd2, cwd=build_dir, timeout=600)
        tw_attempts.append({"attempt": "g++_generic_openmp", "rc": r2["rc"], "elapsed_sec": r2["elapsed_sec"], "stderr_tail": r2["stderr"][-2000:]})
    results["triwalk_v8"] = {"ok": tw_bin.is_file(), "binary": str(tw_bin) if tw_bin.is_file() else None, "attempts": tw_attempts}

    results["all_ok"] = all(results[k]["ok"] for k in ("rolling_synth_v4", "bilinear_mitm", "triwalk_v8"))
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


def run_triwalk_band_split(
    tw_bin: str,
    puzzles_csv: Path,
    init_csv: Path,
    pool_csvs: str,
    band46_ids: list,
    band56_ids: list,
    all_ids: list,
    sec_per_p: int,
    seed: int,
    tag: str,
    run_tmp: Path,
    output_dir: Path,
    build_dir: Path,
    deadline: float,
) -> tuple:
    """Run triwalk_v8 with --no-mitm3 --no-internal-lll on 46-55b and +--no-midtree-rr on 56-60b, then merge."""
    merged_map = {}
    reports = {}

    for bname, bids, extra_flags, seed_off in (
        ("band46", band46_ids, ["--no-mitm3", "--no-internal-lll"], 10),
        ("band56", band56_ids, ["--no-mitm3", "--no-internal-lll", "--no-midtree-rr"], 20),
    ):
        ids_file = run_tmp / f"{tag}_{bname}_ids.txt"
        ids_file.write_text("\n".join(bids) + "\n", encoding="utf-8")
        out_csv = run_tmp / f"{tag}_{bname}.csv"
        out_dir = run_tmp / f"{tag}_{bname}_jsons"
        log_path = output_dir / f"{tag}_{bname}.log"
        cmd = [
            tw_bin,
            "--puzzles", str(puzzles_csv),
            "--init", str(init_csv),
            "--pool-csvs", pool_csvs,
            "--ids", str(ids_file),
            "--seconds-per-puzzle", str(sec_per_p),
            "--threads", str(TW_THREADS),
            "--seed", str(seed + seed_off),
            "--out-dir", str(out_dir),
            "--out-csv", str(out_csv),
        ] + extra_flags
        rem = max(180, int(deadline - time.perf_counter()))
        res = run_logged_proc(cmd, log_path, build_dir, timeout_sec=rem)
        m = load_csv_map(out_csv)
        merged_map.update(m)
        reports[bname] = res
        print(
            f"[triwalk_v8 {tag}/{bname}] rc={res['rc']} elapsed={res['elapsed_sec']}s "
            f"present={len(m)}/{len(bids)} extra={extra_flags}",
            flush=True,
        )

    final_csv = output_dir / f"{tag}.csv"
    write_csv_atomic(final_csv, all_ids, merged_map)
    rc = 0 if all(reports[k]["rc"] == 0 for k in reports) else 1
    return final_csv, merged_map, {"rc": rc, "bands": reports}


def main() -> int:
    t0 = time.perf_counter()
    if len(sys.argv) < 2:
        print("Usage: rolling_synth_v4_worker_runner.py <shard_spec.json>", file=sys.stderr)
        return 2

    spec = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    all_puzzle_ids = list(spec["puzzle_ids"])
    puzzles_csv = Path(spec["puzzles_csv"])
    work_dir = Path(spec["work_dir"])
    output_dir = Path(spec["output_dir"])
    outer_budget = int(spec.get("time_budget_sec", 7200))
    deadline = t0 + max(900, outer_budget - 180)

    bench_spec = json.loads((work_dir / "shards" / "bench16_spec.json").read_text(encoding="utf-8"))
    gpu_halves = [list(bench_spec["gpu_halves"]["gpu0"]), list(bench_spec["gpu_halves"]["gpu1"])]
    band46_ids = list(bench_spec["bands"]["band46"])
    band56_ids = list(bench_spec["bands"]["band56"])
    assert set(gpu_halves[0]) | set(gpu_halves[1]) == set(all_puzzle_ids)
    assert set(band46_ids) | set(band56_ids) == set(all_puzzle_ids)

    init_csv = work_dir / "warmstart" / "init_141121.csv"
    if not init_csv.is_file():
        raise FileNotFoundError(f"Missing warm-start CSV: {init_csv}")
    init_map = load_csv_map(init_csv)

    # 1. Hardware inspection
    smi_full = run_capture(["nvidia-smi"], timeout=30)
    lscpu_out = run_capture(["lscpu"], timeout=30)
    gpu_rows_init = query_nvidia_smi_rows()
    n_gpus = len(gpu_rows_init)
    nvcc_bin = shutil.which("nvcc") or "/usr/local/cuda/bin/nvcc"
    nvcc_ver = run_capture([nvcc_bin, "--version"], timeout=30) if Path(nvcc_bin).exists() else {"stdout": "missing"}
    gxx_ver = run_capture(["g++", "--version"], timeout=30)

    print("=== nvidia-smi ===", flush=True)
    print(smi_full["stdout"], flush=True)
    print(f"[runner] TASK-58 Rolling-Synth v4 bench16: n={len(all_puzzle_ids)} n_gpus={n_gpus}", flush=True)
    print(f"[runner] nvcc: {nvcc_ver['stdout'].strip()}", flush=True)
    print(f"[runner] g++: {gxx_ver['stdout'].splitlines()[0] if gxx_ver['stdout'] else ''}", flush=True)
    if n_gpus < 1:
        raise RuntimeError("No CUDA GPUs detected!")

    # 2. Build all binaries in /tmp/build
    build_dir = Path("/tmp/build")
    print("[runner] Building rolling_synth_v4 + test_rolling_synth_v4 + bilinear_mitm v3 + triwalk_v8...", flush=True)
    build_info = build_all_binaries(work_dir, build_dir, puzzles_csv)
    if not build_info["all_ok"]:
        err_stats = {
            "status": "build_failed",
            "n_gpus": n_gpus,
            "gpus_init": gpu_rows_init,
            "build_info": build_info,
            "elapsed_sec": round(time.perf_counter() - t0, 2),
        }
        (output_dir / "bench_stats.json").write_text(json.dumps(err_stats, indent=2) + "\n", encoding="utf-8")
        print("[runner] BUILD FAILED!", json.dumps(build_info, indent=2), file=sys.stderr, flush=True)
        return 1
    print(
        f"[runner] Builds OK: v4={build_info['rolling_synth_v4']['attempts'][-1]['elapsed_sec']}s, "
        f"bm={build_info['bilinear_mitm']['attempts'][-1]['elapsed_sec']}s, "
        f"tw8={build_info['triwalk_v8']['attempts'][-1]['elapsed_sec']}s",
        flush=True,
    )

    # 3. Fail-fast GPU unit tests on GPU 0
    test_env = os.environ.copy()
    test_env["CUDA_VISIBLE_DEVICES"] = "0"
    print("[runner] Running ./test_rolling_synth_v4 on Tesla T4 GPU 0...", flush=True)
    test_res = run_capture(
        [build_info["rolling_synth_v4"]["test_binary"]],
        cwd=build_dir / "cuda" / "rolling_synth_v4",
        timeout=300,
        env=test_env,
    )
    print(test_res["stdout"], flush=True)
    if test_res["stderr"]:
        print(test_res["stderr"], file=sys.stderr, flush=True)
    if test_res["rc"] != 0:
        err_stats = {
            "status": "unit_test_failed",
            "test_res": test_res,
            "build_info": build_info,
            "elapsed_sec": round(time.perf_counter() - t0, 2),
        }
        (output_dir / "bench_stats.json").write_text(json.dumps(err_stats, indent=2) + "\n", encoding="utf-8")
        print(f"[runner] UNIT TESTS FAILED rc={test_res['rc']}", file=sys.stderr, flush=True)
        return 1

    # 4. Background nvidia-smi telemetry sampler every 20s
    stop_tel = threading.Event()
    current_phase = {"name": "stage1_2_gpu_parallel"}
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

    run_tmp = Path("/tmp/run_tmp_rs_v4")
    if run_tmp.exists():
        shutil.rmtree(run_tmp)
    run_tmp.mkdir(parents=True, exist_ok=True)

    # 5. Run 2 parallel GPU workers (Stage 1: rolling_synth_v4 -> Stage 2: bilinear_mitm v3)
    gpu_worker_reports = {}

    def run_gpu_worker(g_idx: int):
        ids_g = gpu_halves[g_idx]
        cuda_dev = str(g_idx if n_gpus >= 2 else 0)
        w_env = os.environ.copy()
        w_env["CUDA_VISIBLE_DEVICES"] = cuda_dev

        ids_file = run_tmp / f"gpu{g_idx}_ids.txt"
        ids_file.write_text("\n".join(ids_g) + "\n", encoding="utf-8")

        s1_seed = GPU_SEEDS[g_idx]
        s2_seed = s1_seed + 100

        v4_best_csv = output_dir / f"gpu{g_idx}_v4_best.csv"
        v4_cold_csv = output_dir / f"gpu{g_idx}_v4_cold.csv"
        v4_bench = output_dir / f"gpu{g_idx}_v4_bench.json"
        v4_dir = run_tmp / f"gpu{g_idx}_v4_jsons"
        s1_log = output_dir / f"gpu{g_idx}_stage1_v4.log"

        s1_cmd = [
            build_info["rolling_synth_v4"]["binary"],
            "--puzzles", str(puzzles_csv),
            "--ids", str(ids_file),
            "--init-csv", str(init_csv),
            "--warm-fraction", str(V4_WARM_FRAC),
            "--out-dir", str(v4_dir),
            "--out-csv", str(v4_best_csv),
            "--out-cold-csv", str(v4_cold_csv),
            "--bench-json", str(v4_bench),
            "--seconds-per-puzzle", str(V4_SEC),
            "--bloom-mb", str(V4_BLOOM_MB),
            "--gpu", "0",
            "--seed", str(s1_seed),
        ]
        print(
            f"[gpu{g_idx}] Starting Stage 1 (rolling_synth_v4): n={len(ids_g)} {V4_SEC}s/p "
            f"bloom={V4_BLOOM_MB}MiB warm_frac={V4_WARM_FRAC} CUDA_VISIBLE_DEVICES={cuda_dev}",
            flush=True,
        )
        rem_s1 = max(600, int(deadline - time.perf_counter() - 1200))
        s1_res = run_logged_proc(s1_cmd, s1_log, build_dir, timeout_sec=rem_s1, env=w_env)

        v4_best_map = load_csv_map(v4_best_csv)
        v4_cold_map = load_csv_map(v4_cold_csv)
        for pid in ids_g:
            if pid not in v4_best_map:
                jp = v4_dir / f"{pid}.json"
                if jp.is_file():
                    try:
                        obj = json.loads(jp.read_text(encoding="utf-8"))
                        if isinstance(obj.get("program"), list):
                            v4_best_map[pid] = json.dumps(obj["program"], separators=(",", ":"))
                    except Exception:
                        pass
        write_csv_atomic(v4_best_csv, ids_g, v4_best_map)
        write_csv_atomic(v4_cold_csv, ids_g, v4_cold_map)
        s1_cold_sum = stage_ops_summary(ids_g, v4_cold_map, init_map)
        s1_best_sum = stage_ops_summary(ids_g, v4_best_map, init_map)
        print(
            f"[gpu{g_idx}] Stage 1 DONE rc={s1_res['rc']} elapsed={s1_res['elapsed_sec']}s "
            f"cold={s1_cold_sum['stage_raw_total_ops']} best={s1_best_sum['stage_raw_total_ops']} "
            f"init={s1_best_sum['init_total_ops']} wins={s1_best_sum['strict_wins_vs_init']}",
            flush=True,
        )

        # Stage 2: bilinear_mitm v3 warm-started from monotone best min(init_141121, v4_best) (ties -> v4_best)
        s2_init_map = {}
        for pid in ids_g:
            if pid in v4_best_map and program_len(v4_best_map[pid]) <= program_len(init_map[pid]):
                s2_init_map[pid] = v4_best_map[pid]
            else:
                s2_init_map[pid] = init_map[pid]
        s2_init_csv = run_tmp / f"gpu{g_idx}_stage2_init.csv"
        write_csv_atomic(s2_init_csv, ids_g, s2_init_map)

        bm_csv = output_dir / f"gpu{g_idx}_bm.csv"
        bm_bench = output_dir / f"gpu{g_idx}_bm_bench.json"
        bm_dir = run_tmp / f"gpu{g_idx}_bm_jsons"
        s2_log = output_dir / f"gpu{g_idx}_stage2_bm.log"

        s2_cmd = [
            build_info["bilinear_mitm"]["binary"],
            "--puzzles", str(puzzles_csv),
            "--warm-start", str(s2_init_csv),
            "--ids", str(ids_file),
            "--out-dir", str(bm_dir),
            "--out-csv", str(bm_csv),
            "--bench-json", str(bm_bench),
            "--warm-only",
            "--cold-restarts", "0",
            "--seconds-per-puzzle", str(BMITM_SEC),
            "--bloom-mb", str(BMITM_BLOOM_MB),
            "--gpus", "1",
            "--gpu", "0",
            "--k7-mode", BMITM_K7_MODE,
            "--seed", str(s2_seed),
        ]
        print(
            f"[gpu{g_idx}] Starting Stage 2 (bilinear_mitm v3): n={len(ids_g)} {BMITM_SEC}s/p "
            f"bloom={BMITM_BLOOM_MB}MiB k7={BMITM_K7_MODE}",
            flush=True,
        )
        rem_s2 = max(600, int(deadline - time.perf_counter() - 600))
        s2_res = run_logged_proc(s2_cmd, s2_log, build_dir, timeout_sec=rem_s2, env=w_env)

        bm_map = load_csv_map(bm_csv)
        for pid in ids_g:
            if pid not in bm_map:
                jp = bm_dir / f"{pid}.json"
                if jp.is_file():
                    try:
                        obj = json.loads(jp.read_text(encoding="utf-8"))
                        if isinstance(obj.get("program"), list):
                            bm_map[pid] = json.dumps(obj["program"], separators=(",", ":"))
                    except Exception:
                        pass
            if pid not in bm_map or program_len(bm_map[pid]) > program_len(s2_init_map[pid]):
                bm_map[pid] = s2_init_map[pid]
        write_csv_atomic(bm_csv, ids_g, bm_map)
        s2_sum = stage_ops_summary(ids_g, bm_map, init_map)
        print(
            f"[gpu{g_idx}] Stage 2 DONE rc={s2_res['rc']} elapsed={s2_res['elapsed_sec']}s "
            f"raw_ops={s2_sum['stage_raw_total_ops']} wins={s2_sum['strict_wins_vs_init']} "
            f"mono_delta={s2_sum['monotone_delta_vs_init']}",
            flush=True,
        )

        gpu_worker_reports[g_idx] = {
            "gpu_index": g_idx,
            "cuda_visible_devices": cuda_dev,
            "puzzle_count": len(ids_g),
            "stage1_seed": s1_seed,
            "stage2_seed": s2_seed,
            "stage1": s1_res,
            "stage1_cold_ops": s1_cold_sum,
            "stage1_best_ops": s1_best_sum,
            "stage2": s2_res,
            "stage2_ops": s2_sum,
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

    # 6. Combine gpu0 + gpu1 -> v4_cold.csv, v4_best.csv, v4_bm.csv, v4_bench.json
    v4_cold_map, v4_best_map, v4_bm_map = {}, {}, {}
    merged_puzzles_bench = []
    for g_idx in (0, 1):
        v4_cold_map.update(load_csv_map(output_dir / f"gpu{g_idx}_v4_cold.csv"))
        v4_best_map.update(load_csv_map(output_dir / f"gpu{g_idx}_v4_best.csv"))
        v4_bm_map.update(load_csv_map(output_dir / f"gpu{g_idx}_bm.csv"))
        bp = output_dir / f"gpu{g_idx}_v4_bench.json"
        if bp.is_file():
            merged_puzzles_bench.extend(json.loads(bp.read_text(encoding="utf-8")).get("puzzles", []))

    v4_cold_csv = output_dir / "v4_cold.csv"
    v4_best_csv = output_dir / "v4_best.csv"
    v4_bm_csv = output_dir / "v4_bm.csv"
    write_csv_atomic(v4_cold_csv, all_puzzle_ids, v4_cold_map)
    write_csv_atomic(v4_best_csv, all_puzzle_ids, v4_best_map)
    write_csv_atomic(v4_bm_csv, all_puzzle_ids, v4_bm_map)

    by_pid_bench = {p["id"]: p for p in merged_puzzles_bench}
    ordered_bench = [by_pid_bench[pid] for pid in all_puzzle_ids if pid in by_pid_bench]
    (output_dir / "v4_bench.json").write_text(
        json.dumps(
            {
                "engine": "rolling_synth_v4",
                "bloom_mb": V4_BLOOM_MB,
                "seconds_per_puzzle": V4_SEC,
                "warm_fraction": V4_WARM_FRAC,
                "puzzles": ordered_bench,
            },
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )

    cold_ops_sum = stage_ops_summary(all_puzzle_ids, v4_cold_map, init_map)
    best_v4_ops_sum = stage_ops_summary(all_puzzle_ids, v4_best_map, init_map)
    bm_ops_sum = stage_ops_summary(all_puzzle_ids, v4_bm_map, init_map)
    print(
        f"[runner] Combined GPU checkpoints ({gpu_wall_sec}s wall): "
        f"v4_cold={cold_ops_sum['stage_raw_total_ops']} v4_best={best_v4_ops_sum['stage_raw_total_ops']} "
        f"v4_bm={bm_ops_sum['stage_raw_total_ops']} (init={cold_ops_sum['init_total_ops']}, "
        f"bm_wins={bm_ops_sum['strict_wins_vs_init']}, mono_delta={bm_ops_sum['monotone_delta_vs_init']})",
        flush=True,
    )

    # 7. Stage 3: triwalk_v8 on 4 Kaggle CPUs (band46=--no-mitm3 --no-internal-lll, band56=+--no-midtree-rr)
    tw_bin = build_info["triwalk_v8"]["binary"]

    current_phase["name"] = "stage3c_triwalk_v8_pure"
    tw_pure_csv, tw_pure_map, tw_pure_res = run_triwalk_band_split(
        tw_bin, puzzles_csv, v4_cold_csv, str(v4_cold_csv),
        band46_ids, band56_ids, all_puzzle_ids,
        TW_PURE_SEC, TW_BASE_SEED + 300, "v4_tw_pure",
        run_tmp, output_dir, build_dir, deadline,
    )
    tw_pure_ops_sum = stage_ops_summary(all_puzzle_ids, tw_pure_map, init_map)

    current_phase["name"] = "stage3a_triwalk_v8"
    tw_a_csv, tw_a_map, tw_a_res = run_triwalk_band_split(
        tw_bin, puzzles_csv, v4_bm_csv, f"{init_csv},{v4_cold_csv},{v4_best_csv}",
        band46_ids, band56_ids, all_puzzle_ids,
        TW_A_SEC, TW_BASE_SEED + 100, "v4_tw_a",
        run_tmp, output_dir, build_dir, deadline,
    )
    tw_a_ops_sum = stage_ops_summary(all_puzzle_ids, tw_a_map, init_map)

    # Opposite basin for Pass 3B: init_141121 if v4_best <= init else v4_best
    opp_map = {}
    for pid in all_puzzle_ids:
        if pid in v4_best_map and program_len(v4_best_map[pid]) <= program_len(init_map[pid]):
            opp_map[pid] = init_map[pid]
        elif pid in v4_best_map:
            opp_map[pid] = v4_best_map[pid]
        else:
            opp_map[pid] = init_map[pid]
    opp_csv = run_tmp / "stage3b_opposite_init.csv"
    write_csv_atomic(opp_csv, all_puzzle_ids, opp_map)

    current_phase["name"] = "stage3b_triwalk_v8"
    tw_b_csv, tw_b_map, tw_b_res = run_triwalk_band_split(
        tw_bin, puzzles_csv, opp_csv, f"{v4_bm_csv},{init_csv},{v4_best_csv},{v4_cold_csv}",
        band46_ids, band56_ids, all_puzzle_ids,
        TW_B_SEC, TW_BASE_SEED + 200, "v4_tw_b",
        run_tmp, output_dir, build_dir, deadline,
    )
    tw_b_ops_sum = stage_ops_summary(all_puzzle_ids, tw_b_map, init_map)

    stop_tel.set()
    tel_thread.join(timeout=5.0)
    tel_summary = summarize_telemetry(tel_samples_ts, n_gpus)
    (output_dir / "gpu_telemetry.json").write_text(
        json.dumps({"n_gpus": n_gpus, "interval_sec": 20, "summary": tel_summary, "samples": tel_samples_ts}, indent=2) + "\n",
        encoding="utf-8",
    )

    # 8. Build monotone best CSVs:
    #    v4_pure_best.csv = min(v4_cold, v4_tw_pure)
    #    rolling_v4_bench16_best.csv = min(init_141121, v4_cold, v4_best, v4_bm, v4_tw_pure, v4_tw_a, v4_tw_b)
    pure_best_map = {}
    best_map = {}
    per_puzzle_table = []
    init_total = pure_total = best_total = best_wins = pure_wins = 0

    for pid in all_puzzle_ids:
        il = program_len(init_map[pid])
        init_total += il

        pure_cands = []
        for name, m in (("v4_cold", v4_cold_map), ("v4_tw_pure", tw_pure_map)):
            if pid in m:
                pure_cands.append((program_len(m[pid]), name, m[pid]))
        pure_cands.sort(key=lambda x: x[0])
        pure_len, pure_src, pure_prog = pure_cands[0]
        pure_best_map[pid] = pure_prog
        pure_total += pure_len
        if pure_len < il:
            pure_wins += 1

        all_cands = [(il, "init_141121", init_map[pid])]
        for name, m in (
            ("v4_cold", v4_cold_map),
            ("v4_best", v4_best_map),
            ("v4_bm", v4_bm_map),
            ("v4_tw_pure", tw_pure_map),
            ("v4_tw_a", tw_a_map),
            ("v4_tw_b", tw_b_map),
        ):
            if pid in m:
                all_cands.append((program_len(m[pid]), name, m[pid]))
        all_cands.sort(key=lambda x: x[0])
        bl, bsrc, bprog = all_cands[0]
        best_map[pid] = bprog
        best_total += bl
        if bl < il:
            best_wins += 1

        per_puzzle_table.append({
            "id": pid,
            "band": "46-55b" if pid in band46_ids else "56-60b",
            "init_141121": il,
            "v4_cold": program_len(v4_cold_map[pid]) if pid in v4_cold_map else None,
            "v4_best": program_len(v4_best_map[pid]) if pid in v4_best_map else None,
            "v4_bm": program_len(v4_bm_map[pid]) if pid in v4_bm_map else None,
            "v4_tw_pure": program_len(tw_pure_map[pid]) if pid in tw_pure_map else None,
            "v4_tw_a": program_len(tw_a_map[pid]) if pid in tw_a_map else None,
            "v4_tw_b": program_len(tw_b_map[pid]) if pid in tw_b_map else None,
            "pure_best": pure_len,
            "pure_src": pure_src,
            "best": bl,
            "best_src": bsrc,
            "delta_vs_init": bl - il,
        })

    write_csv_atomic(output_dir / "v4_pure_best.csv", all_puzzle_ids, pure_best_map)
    write_csv_atomic(output_dir / "rolling_v4_bench16_best.csv", all_puzzle_ids, best_map)

    all_rcs = [
        test_res["rc"],
        gpu_worker_reports[0]["stage1"]["rc"],
        gpu_worker_reports[1]["stage1"]["rc"],
        gpu_worker_reports[0]["stage2"]["rc"],
        gpu_worker_reports[1]["stage2"]["rc"],
        tw_pure_res["rc"],
        tw_a_res["rc"],
        tw_b_res["rc"],
    ]
    any_fail = any(rc != 0 for rc in all_rcs)
    total_sec = round(time.perf_counter() - t0, 2)

    final_stats = {
        "status": "completed" if not any_fail else "partial_or_error",
        "puzzle_count": len(all_puzzle_ids),
        "n_gpus": n_gpus,
        "gpus_init": gpu_rows_init,
        "nvcc_version": nvcc_ver["stdout"].strip(),
        "gxx_version": gxx_ver["stdout"].splitlines()[0] if gxx_ver["stdout"] else "",
        "lscpu_head": "\n".join(lscpu_out["stdout"].splitlines()[:25]),
        "build_info": build_info,
        "unit_test": {"rc": test_res["rc"], "elapsed_sec": test_res["elapsed_sec"], "stdout": test_res["stdout"]},
        "gpu_wall_sec": gpu_wall_sec,
        "total_elapsed_sec": total_sec,
        "gpu_workers": gpu_worker_reports,
        "stage_ops": {
            "v4_cold": cold_ops_sum,
            "v4_best": best_v4_ops_sum,
            "v4_bm": bm_ops_sum,
            "v4_tw_pure": tw_pure_ops_sum,
            "v4_tw_a": tw_a_ops_sum,
            "v4_tw_b": tw_b_ops_sum,
            "pure_cleanroom_best": {
                "init_total_ops": init_total,
                "pure_total_ops": pure_total,
                "delta_vs_init": pure_total - init_total,
                "strict_wins_vs_init": pure_wins,
            },
            "combined_monotone": {
                "init_total_ops": init_total,
                "best_total_ops": best_total,
                "delta_ops": best_total - init_total,
                "improved_puzzles": best_wins,
            },
        },
        "per_puzzle": per_puzzle_table,
        "stage3c_pure": tw_pure_res,
        "stage3a": tw_a_res,
        "stage3b": tw_b_res,
        "gpu_telemetry_summary": tel_summary,
        "all_rcs": all_rcs,
    }
    (output_dir / "bench_stats.json").write_text(json.dumps(final_stats, indent=2) + "\n", encoding="utf-8")

    print(
        f"[runner] ALL DONE n={len(all_puzzle_ids)} init={init_total} "
        f"pure_best={pure_total} (delta={pure_total - init_total}, wins={pure_wins}) "
        f"combined_best={best_total} (delta={best_total - init_total}, imp={best_wins}) "
        f"gpu_wall={gpu_wall_sec}s total={total_sec}s all_rcs={all_rcs}",
        flush=True,
    )
    return 0 if not any_fail else 1


if __name__ == "__main__":
    raise SystemExit(main())
'''


def verify_or_create_snapshot() -> dict[str, int]:
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    KAGGLE_OUT_DIR.mkdir(parents=True, exist_ok=True)
    src_csv = INIT_SNAP_CSV if INIT_SNAP_CSV.is_file() else WARMSTART_SRC
    if not src_csv.is_file():
        raise FileNotFoundError(f"Missing warm-start CSV: {src_csv}")

    rows: list[tuple[str, str]] = []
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
                lens[pid] = len(json.loads(prog))

    if len(rows) != 1000:
        raise ValueError(f"Expected 1000 rows in {src_csv}, got {len(rows)}")
    if not INIT_SNAP_CSV.is_file():
        with INIT_SNAP_CSV.open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(["id", "program"])
            w.writerows(rows)
    print(f"[SNAP] Verified {INIT_SNAP_CSV} ({len(rows)} rows, {sum(lens.values())} ops)", flush=True)
    return lens


def build_bench16_spec(init_lens: dict[str, int]) -> dict:
    bench_ids = [ln.strip() for ln in BENCH16_IDS_TXT.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(bench_ids) == 16, f"Expected 16 benchmark IDs, got {len(bench_ids)}"
    assert set(GPU0_IDS) | set(GPU1_IDS) == set(bench_ids)
    assert set(BAND46_IDS) | set(BAND56_IDS) == set(bench_ids)

    meta = json.loads(SCORED_META_PATH.read_text(encoding="utf-8"))["puzzles"]
    puz_info: dict[str, tuple[int, int, float]] = {}
    with PUZZLES_CSV.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            pid = row["id"].strip()
            targets = json.loads(row["targets"])
            lim = int(row["value_limit"])
            puz_info[pid] = (len(targets), max(int(t).bit_length() for t in targets), max(targets) / lim)

    items = []
    for pid in bench_ids:
        nt, mb, rat = puz_info[pid]
        items.append({
            "id": pid,
            "family": meta[pid]["predicted_family"],
            "max_bits": mb,
            "n_targets": nt,
            "ceiling_ratio": round(rat, 5),
            "ceiling_band": meta[pid]["ceiling_band"],
            "band": "46-55b" if pid in BAND46_IDS else "56-60b",
            "init_len": int(init_lens[pid]),
            "gpu": 0 if pid in GPU0_IDS else 1,
        })

    spec = {
        "puzzle_ids": bench_ids,
        "init_total_ops": sum(x["init_len"] for x in items),
        "gpu_halves": {"gpu0": GPU0_IDS, "gpu1": GPU1_IDS},
        "bands": {"band46": BAND46_IDS, "band56": BAND56_IDS},
        "gpu0_init_ops": sum(init_lens[pid] for pid in GPU0_IDS),
        "gpu1_init_ops": sum(init_lens[pid] for pid in GPU1_IDS),
        "band46_init_ops": sum(init_lens[pid] for pid in BAND46_IDS),
        "band56_init_ops": sum(init_lens[pid] for pid in BAND56_IDS),
        "puzzles": items,
    }
    SPEC_JSON.parent.mkdir(parents=True, exist_ok=True)
    SPEC_JSON.write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")
    return spec


def prepare_snapshot() -> None:
    if SNAP_DIR.exists():
        shutil.rmtree(SNAP_DIR)

    for rel in (
        "cuda/rolling_synth_v4",
        "cuda/bilinear_mitm",
        "cpp/include",
        "cpp/scheduler",
        "cpp/triwalk_v8",
        "warmstart",
        "shards",
    ):
        (SNAP_DIR / rel).mkdir(parents=True, exist_ok=True)

    # 1. Clean-room cuda/rolling_synth_v4 sources ONLY
    v4_files = (
        "Makefile",
        "arith.hpp",
        "io_utils.hpp",
        "main.cpp",
        "pool_manager.hpp",
        "rolling_engine.hpp",
        "rolling_engine.cpp",
        "rolling_oracle.cuh",
        "rolling_oracle.cu",
        "test_rolling_synth_v4.cu",
    )
    for fname in v4_files:
        src = WORKSPACE_ROOT / "cuda/rolling_synth_v4" / fname
        if not src.is_file():
            raise FileNotFoundError(f"Missing rolling_synth_v4 source: {src}")
        shutil.copy2(src, SNAP_DIR / "cuda/rolling_synth_v4" / fname)

    # 2. Clean-room cuda/bilinear_mitm v3 sources ONLY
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
    )
    for fname in bm_files:
        src = WORKSPACE_ROOT / "cuda/bilinear_mitm" / fname
        if not src.is_file():
            raise FileNotFoundError(f"Missing bilinear_mitm source: {src}")
        shutil.copy2(src, SNAP_DIR / "cuda/bilinear_mitm" / fname)

    # 3. Shared headers + cpp/triwalk_v8 sources ONLY
    shutil.copy2(WORKSPACE_ROOT / "cpp/include/verifier.hpp", SNAP_DIR / "cpp/include/verifier.hpp")
    shutil.copy2(WORKSPACE_ROOT / "cpp/scheduler/reg_sched.hpp", SNAP_DIR / "cpp/scheduler/reg_sched.hpp")
    shutil.copy2(WORKSPACE_ROOT / "cpp/scheduler/Makefile", SNAP_DIR / "cpp/scheduler/Makefile")

    tw8_files = (
        "Makefile",
        "io.hpp",
        "value_set.hpp",
        "factor_collapse.hpp",
        "cross_merge.hpp",
        "rebuilder.hpp",
        "hub_insert.hpp",
        "memetic_cross.hpp",
        "seeder.hpp",
        "mitm3_local.hpp",
        "internal_lll_hub.hpp",
        "midtree_rr.hpp",
        "exact_d2_bilin.hpp",
        "exact_d2_v8.hpp",
        "engine.hpp",
        "triwalk_cli.cpp",
    )
    for fname in tw8_files:
        src = WORKSPACE_ROOT / "cpp/triwalk_v8" / fname
        if not src.is_file():
            raise FileNotFoundError(f"Missing triwalk_v8 source: {src}")
        shutil.copy2(src, SNAP_DIR / "cpp/triwalk_v8" / fname)

    # 4. Warm-start snapshot + benchmark spec + remote runner
    shutil.copy2(INIT_SNAP_CSV, SNAP_DIR / "warmstart/init_141121.csv")
    shutil.copy2(SPEC_JSON, SNAP_DIR / "shards/bench16_spec.json")

    runner_path = SNAP_DIR / "rolling_synth_v4_worker_runner.py"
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
    kernel_ref = f"{username}/{KERNEL_SLUG_TAIL}"

    init_lens = verify_or_create_snapshot()
    bench_spec = build_bench16_spec(init_lens)
    print(
        f"[BENCH16] n=16 init_ops={bench_spec['init_total_ops']} "
        f"(46-55b=6/{bench_spec['band46_init_ops']}ops, 56-60b=10/{bench_spec['band56_init_ops']}ops; "
        f"gpu0={bench_spec['gpu0_init_ops']}, gpu1={bench_spec['gpu1_init_ops']})",
        flush=True,
    )

    pkg_info = None
    if not args.skip_package:
        prepare_snapshot()
        staged = build_staged_dataset(
            slug=DATASET_SLUG,
            title=DATASET_TITLE,
            username=username,
            includes=["cuda", "cpp", "warmstart", "shards", "rolling_synth_v4_worker_runner.py"],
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
                version_notes="TASK-58 Rolling-Synth v4 Hyper-MITM (6 GiB Bloom, 7-op D3+/-D3, 8-op D4+/-D3, warm-prefix, init_141121) + Bilinear-MITM v3 + Triwalk v8 16-puzzle benchmark bundle",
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

    worker_dir = DEFAULT_GENERATED_DIR / BATCH_ID / "worker_00"
    worker_dir.mkdir(parents=True, exist_ok=True)
    KAGGLE_OUT_DIR.mkdir(parents=True, exist_ok=True)

    run_cmd = "python3 /tmp/santa_work/rolling_synth_v4_worker_runner.py {shard_spec}"
    worker_cfg = {
        "batch_id": BATCH_ID,
        "shard_index": 0,
        "num_shards": 1,
        "split": "bench16_46_60b",
        "puzzle_ids": bench_spec["puzzle_ids"],
        "mode": "gpu",
        "threads": 4,
        "time_budget_sec": 7200,
        "build_timeout_sec": 600,
        "competition_slug": COMPETITION_SLUG,
        "dataset_ref": dataset_ref,
        "build_cmd": "",
        "run_cmd": run_cmd,
    }
    (worker_dir / "worker.py").write_text(render_worker_script(worker_cfg), encoding="utf-8")

    meta = {
        "id": kernel_ref,
        "title": slugify_title_from_slug(KERNEL_SLUG_TAIL),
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

    manifest = {
        "batch_id": BATCH_ID,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "mode": "gpu",
        "accelerator": args.accelerator,
        "dataset_ref": dataset_ref,
        "kernel_ref": kernel_ref,
        "competition_slug": COMPETITION_SLUG,
        "total_puzzles": 16,
        "puzzle_ids": bench_spec["puzzle_ids"],
        "init_total_ops": bench_spec["init_total_ops"],
        "output_dir": str(KAGGLE_OUT_DIR),
        "worker_dir": str(worker_dir),
        "package": pkg_info,
        "pushed": False,
        "completed": False,
        "failed": False,
    }

    if not args.dry_run:
        resp, push_sec, err = push_kernel_with_retry(
            worker_dir, args.accelerator,
            max_attempts=args.max_push_attempts,
            retry_sleep_sec=args.retry_sleep,
        )
        manifest["push_sec"] = push_sec
        if err is not None or resp is None:
            manifest["push_error"] = str(err)
            MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
            print(f"[PUSH] REJECTED ({push_sec}s): {err}", flush=True)
            return 1
        server_meta = verify_kernel_private_on_server(kernel_ref)
        manifest["pushed"] = True
        manifest["push_error"] = None
        manifest["version_number"] = getattr(resp, "versionNumber", None) or server_meta["current_version_number"]
        manifest["server_metadata"] = server_meta
        manifest["pushed_at_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        print(
            f"[PUSH] OK {kernel_ref} v{manifest['version_number']} private={server_meta['is_private']} "
            f"gpu={server_meta['enable_gpu']} internet={server_meta['enable_internet']} "
            f"shape={server_meta['machine_shape']} ({push_sec}s)",
            flush=True,
        )

    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[LAUNCH SUMMARY] pushed={manifest['pushed']} manifest={MANIFEST_PATH}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
