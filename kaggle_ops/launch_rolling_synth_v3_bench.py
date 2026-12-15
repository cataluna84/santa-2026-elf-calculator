#!/usr/bin/env python3
"""Prepare TASK-50 Rolling-Pool GPU-Synth v3 (16-puzzle multi-band benchmark) snapshot,
push strictly PRIVATE Kaggle dataset cataluna84/santa-2026-rolling-synth-v3-dev, and launch
1 strictly PRIVATE Kaggle 2x Tesla T4 GPU benchmark kernel (cataluna84/santa-2026-rolling-synth-v3-bench):
  0) Remote compile (sm_75, 0 warnings) + ./test_rolling_synth unit tests on T4
  1) 2 parallel Tesla T4 GPU workers (8 puzzles per GPU, balanced across all 4 bands):
       Stage 1: cuda/rolling_synth (45s/p, 4096 MiB Bloom) -> rs_cold.csv + rs_cold_bench.json
       Stage 2: cuda/bilinear_mitm v3 (30s/p, 8192 MiB Bloom, --warm-only --cold-restarts 0 --gpus 1 --k7-mode fast) -> rs_bm.csv
  2) Stage 3: cpp/triwalk v5 on 4 Kaggle CPUs:
       Pass 3C (20s/p, pure clean-room): init=rs_bm.csv, pool=rs_cold.csv -> rs_tw_pure.csv
       Pass 3A (30s/p, crossover A):     init=rs_bm.csv, pool=rs_cold.csv,init_143049.csv -> rs_tw_a.csv
       Pass 3B (15s/p, crossover B):     init=init_143049.csv, pool=rs_bm.csv,rs_cold.csv -> rs_tw_b.csv
  3) Outputs rs_pure_best.csv, rs_best.csv, bench_stats.json, gpu_telemetry.json.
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

DATASET_SLUG = "santa-2026-rolling-synth-v3-dev"
DATASET_TITLE = "Santa 2026 Rolling Synth v3 Dev Bundle"
KERNEL_SLUG_TAIL = "santa-2026-rolling-synth-v3-bench"
BATCH_ID = "rolling_synth_v3_bench"

RUN_DIR = WORKSPACE_ROOT / "runs/rolling_synth"
KAGGLE_OUT_DIR = RUN_DIR / "kaggle_bench"
INIT_SNAP_CSV = RUN_DIR / "init_143049.csv"
BENCH16_IDS_TXT = RUN_DIR / "bench16_ids.txt"
SPEC_JSON = KAGGLE_OUT_DIR / "bench16_spec.json"
MANIFEST_PATH = KAGGLE_OUT_DIR / "batch_manifest.json"

SNAP_DIR = WORKSPACE_ROOT / "kaggle_ops/staging/rolling_synth_v3_dev_snapshot"
WARMSTART_SRC = WORKSPACE_ROOT / "submissions/cleanroom_wave8_current.csv"
PUZZLES_CSV = WORKSPACE_ROOT / "data/puzzles.csv"
SCORED_META_PATH = WORKSPACE_ROOT / "benchmarks/scored_metadata.json"

# Locked 16-puzzle multi-band benchmark split evenly across 2 Tesla T4 GPUs
# (each GPU gets 2x 40b ind, 2x 50b ind, 2x 60b ind >0.9, 2x 46-60b mixed)
GPU0_IDS = [
    "scored_0703", "scored_0239",  # 40b ind
    "scored_0837", "scored_0702",  # 50b ind
    "scored_0255", "scored_0982",  # 60b ind (>0.9)
    "scored_0037", "scored_0119",  # mixed 46-60b
]
GPU1_IDS = [
    "scored_0724", "scored_0544",  # 40b ind
    "scored_0905", "scored_0661",  # 50b ind
    "scored_0728", "scored_0051",  # 60b ind (>0.9)
    "scored_0671", "scored_0819",  # mixed 46-60b
]

WORKER_RUNNER_SRC = r'''#!/usr/bin/env python3
"""Private Kaggle 2x Tesla T4 GPU worker runner for TASK-50 Rolling-Pool GPU-Synth v3 benchmark:
  0) Compile rolling_synth, test_rolling_synth, bilinear_mitm v3, triwalk v5; run ./test_rolling_synth
  1) 2 parallel Tesla T4 GPU workers (8 puzzles each):
       Stage 1: rolling_synth (--seconds-per-puzzle 45 --bloom-mb 4096)
       Stage 2: bilinear_mitm v3 (--warm-start <cold> --warm-only --cold-restarts 0
                                  --seconds-per-puzzle 30 --bloom-mb 8192 --gpus 1 --k7-mode fast)
  2) Stage 3: triwalk v5 on 4 Kaggle CPUs:
       Pass 3C (20s/p, pure clean-room): --init rs_bm.csv --pool-csvs rs_cold.csv -> rs_tw_pure.csv
       Pass 3A (30s/p, crossover A):     --init rs_bm.csv --pool-csvs rs_cold.csv,init_143049.csv -> rs_tw_a.csv
       Pass 3B (15s/p, crossover B):     --init init_143049.csv --pool-csvs rs_bm.csv,rs_cold.csv -> rs_tw_b.csv
  3) Combine monotone bests -> rs_pure_best.csv and rs_best.csv + bench_stats.json + gpu_telemetry.json.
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

RS_SEC = 45
RS_BLOOM_MB = 4096
BMITM_SEC = 30
BMITM_BLOOM_MB = 8192
BMITM_K7_MODE = "fast"
TW_PURE_SEC = 20
TW_A_SEC = 30
TW_B_SEC = 15
TW_THREADS = 4

GPU_SEEDS = {0: 61001, 1: 61002}
TW_BASE_SEED = 71000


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

    # Symlink Kaggle competition puzzles.csv so test_rolling_synth finds ../../data/puzzles.csv cleanly
    data_dir = build_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    os.symlink(str(puzzles_csv), str(data_dir / "puzzles.csv"))

    results = {}

    # 1. Build rolling_synth + test_rolling_synth (sm_75, CUDA C++20, fallback C++17)
    rs_dir = build_dir / "cuda" / "rolling_synth"
    rs_attempts = []
    r1 = run_capture(["make", "-C", str(rs_dir), "CUDA_ARCH=sm_75", "-j4", "all"], cwd=build_dir, timeout=600)
    rs_attempts.append({"attempt": "make_cpp20_sm75", "rc": r1["rc"], "elapsed_sec": r1["elapsed_sec"], "stdout_tail": r1["stdout"][-1500:], "stderr_tail": r1["stderr"][-2000:]})
    if r1["rc"] != 0 or not (rs_dir / "rolling_synth").is_file() or not (rs_dir / "test_rolling_synth").is_file():
        run_capture(["make", "-C", str(rs_dir), "clean"], cwd=build_dir, timeout=60)
        r2 = run_capture(
            [
                "make", "-C", str(rs_dir), "CUDA_ARCH=sm_75",
                "NVCC_FLAGS=-O3 -std=c++17 -arch=sm_75 -Xcompiler -Wall,-Wextra -isystem ../../cpp/include -isystem ../../cpp/scheduler -I.",
                "-j4", "all",
            ],
            cwd=build_dir, timeout=600,
        )
        rs_attempts.append({"attempt": "make_nvcc_cpp17_sm75", "rc": r2["rc"], "elapsed_sec": r2["elapsed_sec"], "stdout_tail": r2["stdout"][-1500:], "stderr_tail": r2["stderr"][-2000:]})
    rs_bin = rs_dir / "rolling_synth"
    rs_test_bin = rs_dir / "test_rolling_synth"
    results["rolling_synth"] = {
        "ok": rs_bin.is_file() and rs_test_bin.is_file(),
        "binary": str(rs_bin) if rs_bin.is_file() else None,
        "test_binary": str(rs_test_bin) if rs_test_bin.is_file() else None,
        "attempts": rs_attempts,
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

    # 3. Build triwalk v5
    tw_bin = build_dir / "triwalk"
    tw_attempts = []
    tw_cmd1 = [
        "g++", "-O3", "-std=c++20", "-march=x86-64-v3", "-fopenmp", "-pthread",
        "-Wall", "-Wextra", "-Wpedantic",
        f"-I{build_dir / 'cpp' / 'include'}",
        f"-I{build_dir / 'cpp' / 'scheduler'}",
        str(build_dir / "cpp" / "triwalk" / "triwalk_cli.cpp"),
        "-o", str(tw_bin),
    ]
    r1 = run_capture(tw_cmd1, cwd=build_dir, timeout=600)
    tw_attempts.append({"attempt": "g++_x86_64_v3_openmp", "rc": r1["rc"], "elapsed_sec": r1["elapsed_sec"], "stderr_tail": r1["stderr"][-2000:]})
    if r1["rc"] != 0 or not tw_bin.is_file():
        tw_cmd2 = [
            "g++", "-O3", "-std=c++20", "-fopenmp", "-pthread",
            "-Wall", "-Wextra", "-Wpedantic",
            f"-I{build_dir / 'cpp' / 'include'}",
            f"-I{build_dir / 'cpp' / 'scheduler'}",
            str(build_dir / "cpp" / "triwalk" / "triwalk_cli.cpp"),
            "-o", str(tw_bin),
        ]
        r2 = run_capture(tw_cmd2, cwd=build_dir, timeout=600)
        tw_attempts.append({"attempt": "g++_generic_openmp", "rc": r2["rc"], "elapsed_sec": r2["elapsed_sec"], "stderr_tail": r2["stderr"][-2000:]})
    results["triwalk"] = {"ok": tw_bin.is_file(), "binary": str(tw_bin) if tw_bin.is_file() else None, "attempts": tw_attempts}

    results["all_ok"] = all(results[k]["ok"] for k in ("rolling_synth", "bilinear_mitm", "triwalk"))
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


def main() -> int:
    t0 = time.perf_counter()
    if len(sys.argv) < 2:
        print("Usage: rolling_synth_v3_worker_runner.py <shard_spec.json>", file=sys.stderr)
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
    assert set(gpu_halves[0]) | set(gpu_halves[1]) == set(all_puzzle_ids)
    assert len(gpu_halves[0]) + len(gpu_halves[1]) == len(all_puzzle_ids)

    init_csv = work_dir / "warmstart" / "init_143049.csv"
    if not init_csv.is_file():
        raise FileNotFoundError(f"Missing warm-start CSV: {init_csv}")
    init_map = load_csv_map(init_csv)

    # 1. Inspect hardware & toolchains
    smi_full = run_capture(["nvidia-smi"], timeout=30)
    lscpu_out = run_capture(["lscpu"], timeout=30)
    gpu_rows_init = query_nvidia_smi_rows()
    n_gpus = len(gpu_rows_init)
    nvcc_bin = shutil.which("nvcc") or "/usr/local/cuda/bin/nvcc"
    nvcc_ver = run_capture([nvcc_bin, "--version"], timeout=30) if Path(nvcc_bin).exists() else {"stdout": "missing"}
    gxx_ver = run_capture(["g++", "--version"], timeout=30)

    print("=== nvidia-smi ===", flush=True)
    print(smi_full["stdout"], flush=True)
    print(f"[runner] TASK-50 Rolling-Synth v3 bench: n={len(all_puzzle_ids)} (gpu0={len(gpu_halves[0])}, gpu1={len(gpu_halves[1])}) n_gpus={n_gpus}", flush=True)
    print(f"[runner] nvcc: {nvcc_ver['stdout'].strip()}", flush=True)
    print(f"[runner] g++: {gxx_ver['stdout'].splitlines()[0] if gxx_ver['stdout'] else ''}", flush=True)
    if n_gpus < 1:
        raise RuntimeError("No CUDA GPUs detected!")

    # 2. Build all binaries in /tmp/build
    build_dir = Path("/tmp/build")
    print("[runner] Building rolling_synth + test_rolling_synth + bilinear_mitm v3 + triwalk v5 in /tmp/build...", flush=True)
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
        f"[runner] Builds OK: rolling_synth={build_info['rolling_synth']['attempts'][-1]['elapsed_sec']}s, "
        f"bilinear_mitm={build_info['bilinear_mitm']['attempts'][-1]['elapsed_sec']}s, "
        f"triwalk={build_info['triwalk']['attempts'][-1]['elapsed_sec']}s ({build_info['triwalk']['attempts'][-1]['attempt']})",
        flush=True,
    )

    # 3. Run ./test_rolling_synth unit tests on GPU 0 first!
    test_env = os.environ.copy()
    test_env["CUDA_VISIBLE_DEVICES"] = "0"
    print("[runner] Running ./test_rolling_synth on Tesla T4 GPU 0...", flush=True)
    test_res = run_capture(
        [build_info["rolling_synth"]["test_binary"]],
        cwd=build_dir / "cuda" / "rolling_synth",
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

    # 4. Start background nvidia-smi telemetry sampler every 20s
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

    run_tmp = Path("/tmp/run_tmp_rs_v3")
    if run_tmp.exists():
        shutil.rmtree(run_tmp)
    run_tmp.mkdir(parents=True, exist_ok=True)

    # 5. Run 2 parallel GPU workers (Stage 1: rolling_synth -> Stage 2: bilinear_mitm v3)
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

        cold_csv = output_dir / f"gpu{g_idx}_cold.csv"
        cold_bench = output_dir / f"gpu{g_idx}_cold_bench.json"
        cold_dir = run_tmp / f"gpu{g_idx}_cold_jsons"
        s1_log = output_dir / f"gpu{g_idx}_stage1_rs.log"

        s1_cmd = [
            build_info["rolling_synth"]["binary"],
            "--puzzles", str(puzzles_csv),
            "--ids", str(ids_file),
            "--out-dir", str(cold_dir),
            "--out-csv", str(cold_csv),
            "--bench-json", str(cold_bench),
            "--seconds-per-puzzle", str(RS_SEC),
            "--bloom-mb", str(RS_BLOOM_MB),
            "--gpu", "0",
            "--seed", str(s1_seed),
        ]
        print(f"[gpu{g_idx}] Starting Stage 1 (rolling_synth): n={len(ids_g)} {RS_SEC}s/p bloom={RS_BLOOM_MB}MiB CUDA_VISIBLE_DEVICES={cuda_dev} seed={s1_seed}", flush=True)
        rem_s1 = max(600, int(deadline - time.perf_counter() - 1200))
        s1_res = run_logged_proc(s1_cmd, s1_log, build_dir, timeout_sec=rem_s1, env=w_env)

        cold_map = load_csv_map(cold_csv)
        for pid in ids_g:
            if pid not in cold_map:
                jp = cold_dir / f"{pid}.json"
                if jp.is_file():
                    try:
                        obj = json.loads(jp.read_text(encoding="utf-8"))
                        if isinstance(obj.get("program"), list):
                            cold_map[pid] = json.dumps(obj["program"], separators=(",", ":"))
                    except Exception:
                        pass
        write_csv_atomic(cold_csv, ids_g, cold_map)
        s1_summary = stage_ops_summary(ids_g, cold_map, init_map)
        print(
            f"[gpu{g_idx}] Stage 1 DONE rc={s1_res['rc']} elapsed={s1_res['elapsed_sec']}s "
            f"present={s1_summary['present']}/{len(ids_g)} raw_ops={s1_summary['stage_raw_total_ops']} "
            f"init_ops={s1_summary['init_total_ops']} wins={s1_summary['strict_wins_vs_init']}",
            flush=True,
        )

        # Stage 2: bilinear_mitm v3 warm-started ONLY from Stage 1 rolling_synth cold output
        s2_init_map = dict(cold_map)
        s2_cold_fallbacks = 0
        for pid in ids_g:
            if pid not in s2_init_map:
                s2_init_map[pid] = init_map[pid]
                s2_cold_fallbacks += 1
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
        print(f"[gpu{g_idx}] Starting Stage 2 (bilinear_mitm v3): n={len(ids_g)} {BMITM_SEC}s/p bloom={BMITM_BLOOM_MB}MiB k7={BMITM_K7_MODE} seed={s2_seed}", flush=True)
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
        s2_summary = stage_ops_summary(ids_g, bm_map, init_map)
        print(
            f"[gpu{g_idx}] Stage 2 DONE rc={s2_res['rc']} elapsed={s2_res['elapsed_sec']}s "
            f"present={s2_summary['present']}/{len(ids_g)} raw_ops={s2_summary['stage_raw_total_ops']} "
            f"wins_vs_init={s2_summary['strict_wins_vs_init']} mono_delta={s2_summary['monotone_delta_vs_init']}",
            flush=True,
        )

        gpu_worker_reports[g_idx] = {
            "gpu_index": g_idx,
            "cuda_visible_devices": cuda_dev,
            "puzzle_count": len(ids_g),
            "stage1_seed": s1_seed,
            "stage2_seed": s2_seed,
            "stage1": s1_res,
            "stage1_ops": s1_summary,
            "stage2_cold_fallbacks": s2_cold_fallbacks,
            "stage2": s2_res,
            "stage2_ops": s2_summary,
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

    # 6. Combine gpu0 + gpu1 -> rs_cold.csv and rs_bm.csv
    rs_cold_map = {}
    rs_bm_map = {}
    for g_idx in (0, 1):
        rs_cold_map.update(load_csv_map(output_dir / f"gpu{g_idx}_cold.csv"))
        rs_bm_map.update(load_csv_map(output_dir / f"gpu{g_idx}_bm.csv"))

    rs_cold_csv = output_dir / "rs_cold.csv"
    rs_bm_csv = output_dir / "rs_bm.csv"
    write_csv_atomic(rs_cold_csv, all_puzzle_ids, rs_cold_map)
    write_csv_atomic(rs_bm_csv, all_puzzle_ids, rs_bm_map)

    # Merge gpu0_cold_bench.json + gpu1_cold_bench.json -> rs_cold_bench.json
    merged_puzzles_bench = []
    for g_idx in (0, 1):
        bp = output_dir / f"gpu{g_idx}_cold_bench.json"
        if bp.is_file():
            obj = json.loads(bp.read_text(encoding="utf-8"))
            merged_puzzles_bench.extend(obj.get("puzzles", []))
    by_pid_bench = {p["id"]: p for p in merged_puzzles_bench}
    ordered_bench = [by_pid_bench[pid] for pid in all_puzzle_ids if pid in by_pid_bench]
    (output_dir / "rs_cold_bench.json").write_text(
        json.dumps({"engine": "rolling_synth_v3", "bloom_mb": RS_BLOOM_MB, "seconds_per_puzzle": RS_SEC, "puzzles": ordered_bench}, indent=2) + "\n",
        encoding="utf-8",
    )

    cold_ops_sum = stage_ops_summary(all_puzzle_ids, rs_cold_map, init_map)
    bm_ops_sum = stage_ops_summary(all_puzzle_ids, rs_bm_map, init_map)
    print(
        f"[runner] Combined GPU checkpoints ({gpu_wall_sec}s wall): "
        f"rs_cold={cold_ops_sum['stage_raw_total_ops']} (init={cold_ops_sum['init_total_ops']}), "
        f"rs_bm={bm_ops_sum['stage_raw_total_ops']} (wins={bm_ops_sum['strict_wins_vs_init']}, mono_delta={bm_ops_sum['monotone_delta_vs_init']})",
        flush=True,
    )

    all_ids_file = run_tmp / "bench16_ids.txt"
    all_ids_file.write_text("\n".join(all_puzzle_ids) + "\n", encoding="utf-8")

    # 7. Stage 3C: Pure clean-room Triwalk v5 (20s/p, 4 CPUs): init=rs_bm, pool=rs_cold (NO init_143049!)
    tw_pure_dir = run_tmp / "tw_pure_jsons"
    tw_pure_csv = output_dir / "rs_tw_pure.csv"
    tw_pure_log = output_dir / "stage3c_tw_pure.log"
    current_phase["name"] = "stage3c_triwalk_pure"
    tw_pure_cmd = [
        build_info["triwalk"]["binary"],
        "--puzzles", str(puzzles_csv),
        "--init", str(rs_bm_csv),
        "--pool-csvs", str(rs_cold_csv),
        "--ids", str(all_ids_file),
        "--seconds-per-puzzle", str(TW_PURE_SEC),
        "--threads", str(TW_THREADS),
        "--seed", str(TW_BASE_SEED + 3),
        "--out-dir", str(tw_pure_dir),
        "--out-csv", str(tw_pure_csv),
    ]
    print(f"[runner] Starting Stage 3C (Pure Clean-Room Triwalk v5): n={len(all_puzzle_ids)} {TW_PURE_SEC}s/p init=rs_bm pool=rs_cold", flush=True)
    tw_pure_res = run_logged_proc(tw_pure_cmd, tw_pure_log, build_dir, timeout_sec=max(300, int(deadline - time.perf_counter() - 400)))
    tw_pure_map = load_csv_map(tw_pure_csv)
    write_csv_atomic(tw_pure_csv, all_puzzle_ids, tw_pure_map)
    tw_pure_ops_sum = stage_ops_summary(all_puzzle_ids, tw_pure_map, init_map)
    print(f"[runner] Stage 3C DONE rc={tw_pure_res['rc']} elapsed={tw_pure_res['elapsed_sec']}s raw_ops={tw_pure_ops_sum['stage_raw_total_ops']} wins_vs_init={tw_pure_ops_sum['strict_wins_vs_init']}", flush=True)

    # 8. Stage 3A: Triwalk v5 Pass A (30s/p, 4 CPUs): init=rs_bm, pool=rs_cold,init_143049
    tw_a_dir = run_tmp / "tw_a_jsons"
    tw_a_csv = output_dir / "rs_tw_a.csv"
    tw_a_log = output_dir / "stage3a_tw.log"
    current_phase["name"] = "stage3a_triwalk"
    tw_a_cmd = [
        build_info["triwalk"]["binary"],
        "--puzzles", str(puzzles_csv),
        "--init", str(rs_bm_csv),
        "--pool-csvs", f"{rs_cold_csv},{init_csv}",
        "--ids", str(all_ids_file),
        "--seconds-per-puzzle", str(TW_A_SEC),
        "--threads", str(TW_THREADS),
        "--seed", str(TW_BASE_SEED + 1),
        "--out-dir", str(tw_a_dir),
        "--out-csv", str(tw_a_csv),
    ]
    print(f"[runner] Starting Stage 3A (Triwalk v5 Crossover A): n={len(all_puzzle_ids)} {TW_A_SEC}s/p init=rs_bm pool=rs_cold,init_143049", flush=True)
    tw_a_res = run_logged_proc(tw_a_cmd, tw_a_log, build_dir, timeout_sec=max(300, int(deadline - time.perf_counter() - 200)))
    tw_a_map = load_csv_map(tw_a_csv)
    write_csv_atomic(tw_a_csv, all_puzzle_ids, tw_a_map)
    tw_a_ops_sum = stage_ops_summary(all_puzzle_ids, tw_a_map, init_map)
    print(f"[runner] Stage 3A DONE rc={tw_a_res['rc']} elapsed={tw_a_res['elapsed_sec']}s raw_ops={tw_a_ops_sum['stage_raw_total_ops']} wins_vs_init={tw_a_ops_sum['strict_wins_vs_init']} mono_delta={tw_a_ops_sum['monotone_delta_vs_init']}", flush=True)

    # 9. Stage 3B: Triwalk v5 Pass B (15s/p, 4 CPUs): init=init_143049, pool=rs_bm,rs_cold
    tw_b_dir = run_tmp / "tw_b_jsons"
    tw_b_csv = output_dir / "rs_tw_b.csv"
    tw_b_log = output_dir / "stage3b_tw.log"
    current_phase["name"] = "stage3b_triwalk"
    tw_b_cmd = [
        build_info["triwalk"]["binary"],
        "--puzzles", str(puzzles_csv),
        "--init", str(init_csv),
        "--pool-csvs", f"{rs_bm_csv},{rs_cold_csv}",
        "--ids", str(all_ids_file),
        "--seconds-per-puzzle", str(TW_B_SEC),
        "--threads", str(TW_THREADS),
        "--seed", str(TW_BASE_SEED + 2),
        "--out-dir", str(tw_b_dir),
        "--out-csv", str(tw_b_csv),
    ]
    print(f"[runner] Starting Stage 3B (Triwalk v5 Crossover B): n={len(all_puzzle_ids)} {TW_B_SEC}s/p init=init_143049 pool=rs_bm,rs_cold", flush=True)
    tw_b_res = run_logged_proc(tw_b_cmd, tw_b_log, build_dir, timeout_sec=max(200, int(deadline - time.perf_counter())))
    tw_b_map = load_csv_map(tw_b_csv)
    write_csv_atomic(tw_b_csv, all_puzzle_ids, tw_b_map)
    tw_b_ops_sum = stage_ops_summary(all_puzzle_ids, tw_b_map, init_map)
    print(f"[runner] Stage 3B DONE rc={tw_b_res['rc']} elapsed={tw_b_res['elapsed_sec']}s raw_ops={tw_b_ops_sum['stage_raw_total_ops']} wins_vs_init={tw_b_ops_sum['strict_wins_vs_init']} mono_delta={tw_b_ops_sum['monotone_delta_vs_init']}", flush=True)

    # Stop telemetry and write gpu_telemetry.json
    stop_tel.set()
    tel_thread.join(timeout=5.0)
    tel_summary = summarize_telemetry(tel_samples_ts, n_gpus)
    (output_dir / "gpu_telemetry.json").write_text(
        json.dumps({"n_gpus": n_gpus, "interval_sec": 20, "summary": tel_summary, "samples": tel_samples_ts}, indent=2) + "\n",
        encoding="utf-8",
    )

    # Build monotone best CSVs:
    # 1) rs_pure_best.csv: pure clean-room min(rs_cold, rs_bm, rs_tw_pure)
    # 2) rs_best.csv: overall monotone min(init_143049, rs_cold, rs_bm, rs_tw_pure, rs_tw_a, rs_tw_b)
    pure_best_map = {}
    best_map = {}
    per_puzzle_table = []
    init_total = 0
    pure_total = 0
    best_total = 0
    best_wins = 0
    pure_wins = 0

    for pid in all_puzzle_ids:
        il = program_len(init_map[pid])
        init_total += il

        pure_cands = []
        for name, m in (("rs_cold", rs_cold_map), ("rs_bm", rs_bm_map), ("rs_tw_pure", tw_pure_map)):
            if pid in m:
                pure_cands.append((program_len(m[pid]), name, m[pid]))
        pure_cands.sort(key=lambda x: x[0])
        pure_len, pure_src, pure_prog = pure_cands[0]
        pure_best_map[pid] = pure_prog
        pure_total += pure_len
        if pure_len < il:
            pure_wins += 1

        all_cands = [(il, "init_143049", init_map[pid])]
        for name, m in (("rs_cold", rs_cold_map), ("rs_bm", rs_bm_map), ("rs_tw_pure", tw_pure_map), ("rs_tw_a", tw_a_map), ("rs_tw_b", tw_b_map)):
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
            "init_143049": il,
            "rs_cold": program_len(rs_cold_map[pid]) if pid in rs_cold_map else None,
            "rs_bm": program_len(rs_bm_map[pid]) if pid in rs_bm_map else None,
            "rs_tw_pure": program_len(tw_pure_map[pid]) if pid in tw_pure_map else None,
            "rs_tw_a": program_len(tw_a_map[pid]) if pid in tw_a_map else None,
            "rs_tw_b": program_len(tw_b_map[pid]) if pid in tw_b_map else None,
            "pure_best": pure_len,
            "pure_src": pure_src,
            "best": bl,
            "best_src": bsrc,
            "delta_vs_init": bl - il,
        })

    write_csv_atomic(output_dir / "rs_pure_best.csv", all_puzzle_ids, pure_best_map)
    write_csv_atomic(output_dir / "rs_best.csv", all_puzzle_ids, best_map)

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
            "cold": cold_ops_sum,
            "bm": bm_ops_sum,
            "tw_pure": tw_pure_ops_sum,
            "tw_a": tw_a_ops_sum,
            "tw_b": tw_b_ops_sum,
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
    """Ensure runs/rolling_synth/init_143049.csv exists and return its length map."""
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
    assert len(GPU0_IDS) == 8 and len(GPU1_IDS) == 8

    meta = json.loads(SCORED_META_PATH.read_text(encoding="utf-8"))["puzzles"]
    puz_info: dict[str, tuple[int, int]] = {}
    with PUZZLES_CSV.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            pid = row["id"].strip()
            targets = json.loads(row["targets"])
            puz_info[pid] = (len(targets), max(int(t).bit_length() for t in targets))

    items = []
    for pid in bench_ids:
        nt, mb = puz_info[pid]
        items.append({
            "id": pid,
            "family": meta[pid]["predicted_family"],
            "max_bits": mb,
            "n_targets": nt,
            "ceiling_band": meta[pid]["ceiling_band"],
            "init_len": int(init_lens[pid]),
            "gpu": 0 if pid in GPU0_IDS else 1,
        })

    spec = {
        "puzzle_ids": bench_ids,
        "init_total_ops": sum(x["init_len"] for x in items),
        "gpu_halves": {"gpu0": GPU0_IDS, "gpu1": GPU1_IDS},
        "gpu0_init_ops": sum(init_lens[pid] for pid in GPU0_IDS),
        "gpu1_init_ops": sum(init_lens[pid] for pid in GPU1_IDS),
        "puzzles": items,
    }
    SPEC_JSON.parent.mkdir(parents=True, exist_ok=True)
    SPEC_JSON.write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")
    return spec


def prepare_snapshot() -> None:
    if SNAP_DIR.exists():
        shutil.rmtree(SNAP_DIR)

    for rel in (
        "cuda/rolling_synth",
        "cuda/bilinear_mitm",
        "cpp/include",
        "cpp/scheduler",
        "cpp/triwalk",
        "warmstart",
        "shards",
    ):
        (SNAP_DIR / rel).mkdir(parents=True, exist_ok=True)

    # 1. Clean-room cuda/rolling_synth sources ONLY (no .o or compiled binaries!)
    rs_files = (
        "Makefile",
        "arith.hpp",
        "io_utils.hpp",
        "main.cpp",
        "pool_manager.hpp",
        "rolling_engine.hpp",
        "rolling_engine.cpp",
        "rolling_oracle.cuh",
        "rolling_oracle.cu",
        "test_rolling_synth.cu",
    )
    for fname in rs_files:
        src = WORKSPACE_ROOT / "cuda/rolling_synth" / fname
        if not src.is_file():
            raise FileNotFoundError(f"Missing rolling_synth source: {src}")
        shutil.copy2(src, SNAP_DIR / "cuda/rolling_synth" / fname)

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

    # 3. Shared headers + cpp/triwalk v5 sources ONLY
    shutil.copy2(WORKSPACE_ROOT / "cpp/include/verifier.hpp", SNAP_DIR / "cpp/include/verifier.hpp")
    shutil.copy2(WORKSPACE_ROOT / "cpp/scheduler/reg_sched.hpp", SNAP_DIR / "cpp/scheduler/reg_sched.hpp")
    shutil.copy2(WORKSPACE_ROOT / "cpp/scheduler/Makefile", SNAP_DIR / "cpp/scheduler/Makefile")

    tw_files = (
        "Makefile",
        "io.hpp",
        "value_set.hpp",
        "factor_collapse.hpp",
        "cross_merge.hpp",
        "rebuilder.hpp",
        "hub_insert.hpp",
        "memetic_cross.hpp",
        "seeder.hpp",
        "engine.hpp",
        "triwalk_cli.cpp",
    )
    for fname in tw_files:
        src = WORKSPACE_ROOT / "cpp/triwalk" / fname
        if not src.is_file():
            raise FileNotFoundError(f"Missing triwalk source: {src}")
        shutil.copy2(src, SNAP_DIR / "cpp/triwalk" / fname)

    # 4. Warm-start snapshot + benchmark spec + remote runner
    shutil.copy2(INIT_SNAP_CSV, SNAP_DIR / "warmstart/init_143049.csv")
    shutil.copy2(SPEC_JSON, SNAP_DIR / "shards/bench16_spec.json")

    runner_path = SNAP_DIR / "rolling_synth_v3_worker_runner.py"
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
    args = parser.parse_args()

    username = get_username()
    dataset_ref = f"{username}/{DATASET_SLUG}"
    kernel_ref = f"{username}/{KERNEL_SLUG_TAIL}"

    init_lens = verify_or_create_snapshot()
    bench_spec = build_bench16_spec(init_lens)
    print(
        f"[BENCH16] n=16 init_ops={bench_spec['init_total_ops']} "
        f"(gpu0=8/{bench_spec['gpu0_init_ops']}ops, gpu1=8/{bench_spec['gpu1_init_ops']}ops)",
        flush=True,
    )

    pkg_info = None
    if not args.skip_package:
        prepare_snapshot()
        staged = build_staged_dataset(
            slug=DATASET_SLUG,
            title=DATASET_TITLE,
            username=username,
            includes=["cuda", "cpp", "warmstart", "shards", "rolling_synth_v3_worker_runner.py"],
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
                version_notes="TASK-50 Rolling-Pool GPU-Synth v3 (42-reg rolling pool) + Bilinear-MITM v3 + Triwalk v5 16-puzzle multi-band benchmark bundle",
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

    run_cmd = "python3 /tmp/santa_work/rolling_synth_v3_worker_runner.py {shard_spec}"
    worker_cfg = {
        "batch_id": BATCH_ID,
        "shard_index": 0,
        "num_shards": 1,
        "split": "bench16_multiband",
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
        resp, push_sec, err = push_kernel_with_retry(worker_dir, args.accelerator)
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
