#!/usr/bin/env python3
"""Prepare TASK-68 <=55b ind+mix (337 puzzles) snapshot + stratified 2-shard (4-GPU) split,
push strictly PRIVATE Kaggle dataset cataluna84/santa-2026-bm3-tw8-le55b337, and launch
2 concurrent strictly PRIVATE Kaggle 2x Tesla T4 GPU kernels:
  - Remote compile: cuda/bilinear_mitm v3 (nvcc -O3 -arch=sm_75) + cpp/triwalk_v8 (g++ -O3 -std=c++20 -pthread)
  - Stage 1 (2x T4 parallel, CUDA_VISIBLE_DEVICES=0 and 1):
      bilinear_mitm v3 --warm-only --cold-restarts 0 --seconds-per-puzzle 32 --bloom-mb 8192 --gpus 1 --gpu 0 --k7-mode fast
      (3 checkpointed sub-batches per GPU)
  - Stage 2 (4-core CPU on the same Kaggle kernel right after Stage 1):
      triwalk_v8 --seconds-per-puzzle 32 --threads 4 with telemetry-pruned flags by bit band:
        * <40b   : full moves
        * 40-45b : --no-internal-lll --no-midtree-rr
        * 46-55b : --no-internal-lll --no-midtree-rr --no-mitm3
      seeded from min(init_140606, bm3_out) with --pool-csvs containing init_140606, bm3_out, and 7 diverse parent CSVs
      (4 checkpointed bit-band chunks)
  - Strict per-puzzle monotone min(init_140606, bm3_out, tw8_out).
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

csv.field_size_limit(16 * 1024 * 1024)

DATASET_SLUG = "santa-2026-bm3-tw8-le55b337"
DATASET_TITLE = "Santa 2026 BM3 TW8 le55b337 Bundle"
BATCH_ID = "bm3_tw8_le55b337"
KERNEL_PREFIX = "santa-2026-bm3-tw8-le55b337-shard"

RUN_DIR = WORKSPACE_ROOT / "runs/bm3_tw8_le55b337"
INIT_SNAP_CSV = RUN_DIR / "init_140606.csv"
SHARDS_JSON = RUN_DIR / "im337_shards.json"
MANIFEST_PATH = RUN_DIR / "batch_manifest.json"

SNAP_DIR = WORKSPACE_ROOT / "kaggle_ops/staging/bm3_tw8_le55b337_snapshot"
WARMSTART_SRC = WORKSPACE_ROOT / "submissions/cleanroom_wave8_current.csv"
PUZZLES_CSV = WORKSPACE_ROOT / "data/puzzles.csv"
SCORED_META_PATH = WORKSPACE_ROOT / "benchmarks/scored_metadata.json"

# Diverse parent pool sources (each entry maps pool filename -> list of source CSV paths to union/merge)
DIVERSE_POOL_SOURCES: list[tuple[str, list[Path]]] = [
    (
        "pool_rs337_tw_a.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_rolling_synth_337/shard_00/shard_tw_a.csv",
            WORKSPACE_ROOT / "runs/kaggle_rolling_synth_337/shard_01/shard_tw_a.csv",
        ],
    ),
    (
        "pool_rs337_tw_b.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_rolling_synth_337/shard_00/shard_tw_b.csv",
            WORKSPACE_ROOT / "runs/kaggle_rolling_synth_337/shard_01/shard_tw_b.csv",
        ],
    ),
    (
        "pool_rs337_bm.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_rolling_synth_337/shard_00/shard_bm.csv",
            WORKSPACE_ROOT / "runs/kaggle_rolling_synth_337/shard_01/shard_bm.csv",
        ],
    ),
    (
        "pool_tw7_best.csv",
        [WORKSPACE_ROOT / "runs/kaggle_tw7_indmix474/tw7_indmix474_best.csv"],
    ),
    (
        "pool_tw8_init140998.csv",
        [WORKSPACE_ROOT / "runs/kaggle_tw8_indmix428/init_140998.csv"],
    ),
    (
        "pool_gpu_synth_mix_best.csv",
        [WORKSPACE_ROOT / "runs/kaggle_gpu_synth_mix/mix_le55b_best.csv"],
    ),
    (
        "pool_cpsat_w10_tw5.csv",
        [WORKSPACE_ROOT / "runs/kaggle_cpsat_wave10/im414_cpsat_tw5_best.csv"],
    ),
]

WORKER_RUNNER_SRC = r'''#!/usr/bin/env python3
"""Private Kaggle 2x Tesla T4 GPU worker runner for TASK-68 (337 <=55b ind+mix puzzles):
  Stage 1: bilinear_mitm v3 (--warm-only, 32s/p, 8192 MiB Bloom, 2 parallel T4 GPUs, 3 checkpointed sub-batches/GPU)
  Stage 2: triwalk_v8 (32s/p, 4 CPUs, multi-parent pool, bit-band telemetry-pruned flags):
      - <40b   : full moves
      - 40-45b : --no-internal-lll --no-midtree-rr
      - 46-55b : --no-internal-lll --no-midtree-rr --no-mitm3
  Monotone min(init_140606, bm3_out, tw8_out).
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

BMITM_SEC = 32
BMITM_BLOOM_MB = 8192
BMITM_K7_MODE = "fast"
BM_SUB_BATCHES = 3

TW_SEC = 32
TW_THREADS = 4

SHARD_GPU_SEEDS = {
    0: {0: 68101, 1: 68151},
    1: {0: 68201, 1: 68251},
}
SHARD_TW_BASE_SEEDS = {0: 78100, 1: 78200}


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


def build_binaries_parallel(work_dir: Path, build_dir: Path, puzzles_csv: Path) -> dict:
    if build_dir.exists():
        shutil.rmtree(build_dir)
    build_dir.mkdir(parents=True, exist_ok=True)
    shutil.copytree(work_dir / "cuda", build_dir / "cuda")
    shutil.copytree(work_dir / "cpp", build_dir / "cpp")

    data_dir = build_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    os.symlink(str(puzzles_csv), str(data_dir / "puzzles.csv"))

    results = {}

    def build_bm():
        bm_dir = build_dir / "cuda" / "bilinear_mitm"
        attempts = []
        r1 = run_capture(["make", "-C", str(bm_dir), "CUDA_ARCH=sm_75", "-j2", "bilinear_mitm"], cwd=build_dir, timeout=600)
        attempts.append({"attempt": "make_cpp20_sm75", "rc": r1["rc"], "elapsed_sec": r1["elapsed_sec"], "stderr_tail": r1["stderr"][-2500:]})
        if r1["rc"] != 0 or not (bm_dir / "bilinear_mitm").is_file():
            run_capture(["make", "-C", str(bm_dir), "clean"], cwd=build_dir, timeout=60)
            r2 = run_capture(
                ["make", "-C", str(bm_dir), "CUDA_ARCH=sm_75", "NVCC_FLAGS=-O3 -std=c++17 -arch=sm_75 -Xcompiler -Wall,-Wextra", "-j2", "bilinear_mitm"],
                cwd=build_dir, timeout=600,
            )
            attempts.append({"attempt": "make_nvcc_cpp17_sm75", "rc": r2["rc"], "elapsed_sec": r2["elapsed_sec"], "stderr_tail": r2["stderr"][-2500:]})
        bm_bin = bm_dir / "bilinear_mitm"
        results["bilinear_mitm"] = {"ok": bm_bin.is_file(), "binary": str(bm_bin) if bm_bin.is_file() else None, "attempts": attempts}

    def build_tw8():
        tw_bin = build_dir / "triwalk_v8"
        attempts = []
        tw_cmd1 = [
            "g++", "-O3", "-std=c++20", "-march=native", "-fopenmp", "-pthread",
            "-Wall", "-Wextra", "-Wpedantic",
            f"-I{build_dir / 'cpp' / 'include'}",
            f"-I{build_dir / 'cpp' / 'scheduler'}",
            str(build_dir / "cpp" / "triwalk_v8" / "triwalk_cli.cpp"),
            "-o", str(tw_bin),
        ]
        r1 = run_capture(tw_cmd1, cwd=build_dir, timeout=600)
        attempts.append({"attempt": "g++_native_openmp", "rc": r1["rc"], "elapsed_sec": r1["elapsed_sec"], "stderr_tail": r1["stderr"][-2500:]})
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
            attempts.append({"attempt": "g++_generic_openmp", "rc": r2["rc"], "elapsed_sec": r2["elapsed_sec"], "stderr_tail": r2["stderr"][-2500:]})
        results["triwalk_v8"] = {"ok": tw_bin.is_file(), "binary": str(tw_bin) if tw_bin.is_file() else None, "attempts": attempts}

    th_bm = threading.Thread(target=build_bm)
    th_tw = threading.Thread(target=build_tw8)
    th_bm.start()
    th_tw.start()
    th_bm.join()
    th_tw.join()

    results["all_ok"] = bool(results.get("bilinear_mitm", {}).get("ok") and results.get("triwalk_v8", {}).get("ok"))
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
        print("Usage: bm3_tw8_le55b337_worker_runner.py <shard_spec.json>", file=sys.stderr)
        return 2

    spec = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    shard_idx = int(spec["shard_index"])
    all_puzzle_ids = list(spec["puzzle_ids"])
    puzzles_csv = Path(spec["puzzles_csv"])
    work_dir = Path(spec["work_dir"])
    output_dir = Path(spec["output_dir"])
    outer_budget = int(spec.get("time_budget_sec", 7200))
    deadline = t0 + max(1800, outer_budget - 240)

    shards_meta = json.loads((work_dir / "shards" / "im337_shards.json").read_text(encoding="utf-8"))
    shard_info = shards_meta["shards"][shard_idx]
    gpu_halves = [list(shard_info["gpu0_ids"]), list(shard_info["gpu1_ids"])]
    assert set(gpu_halves[0]) | set(gpu_halves[1]) == set(all_puzzle_ids)

    bit_band_by_id = {p["id"]: p["bit_band"] for p in shards_meta["puzzles"]}

    init_csv = work_dir / "warmstart" / "init_140606.csv"
    if not init_csv.is_file():
        raise FileNotFoundError(f"Missing warm-start CSV: {init_csv}")
    init_map = load_csv_map(init_csv)

    pool_dir = work_dir / "pools"
    extra_pool_csvs = sorted(p for p in pool_dir.glob("*.csv") if p.is_file()) if pool_dir.is_dir() else []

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
        f"[runner] TASK-68 bm3_tw8_le55b337 shard={shard_idx}: n={len(all_puzzle_ids)} "
        f"(gpu0={len(gpu_halves[0])}, gpu1={len(gpu_halves[1])}) n_gpus={n_gpus} extra_pools={len(extra_pool_csvs)}",
        flush=True,
    )
    print(f"[runner] nvcc: {nvcc_ver['stdout'].strip()}", flush=True)
    print(f"[runner] g++: {gxx_ver['stdout'].splitlines()[0] if gxx_ver['stdout'] else ''}", flush=True)
    if n_gpus < 1:
        raise RuntimeError("No CUDA GPUs detected!")

    # 2. Remote parallel build of bilinear_mitm v3 + triwalk_v8
    build_dir = Path("/tmp/build_bm3_tw8_le55b337")
    print("[runner] Compiling bilinear_mitm v3 (sm_75) and triwalk_v8 (C++20 -O3 -fopenmp) in parallel...", flush=True)
    build_info = build_binaries_parallel(work_dir, build_dir, puzzles_csv)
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
    print(
        f"[runner] Builds OK: bm3={build_info['bilinear_mitm']['attempts'][-1]['elapsed_sec']}s, "
        f"tw8={build_info['triwalk_v8']['attempts'][-1]['elapsed_sec']}s",
        flush=True,
    )

    # 3. Background nvidia-smi telemetry sampler every 20s
    stop_tel = threading.Event()
    current_phase = {"name": "stage1_bm3_parallel_2xt4"}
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

    run_tmp = Path("/tmp/run_tmp_bm3_tw8_le55b337")
    if run_tmp.exists():
        shutil.rmtree(run_tmp)
    run_tmp.mkdir(parents=True, exist_ok=True)

    # 4. Stage 1: bilinear_mitm v3 (--warm-only, 32s/p, 8192 MiB Bloom) on 2x T4 parallel
    gpu_worker_reports = {}
    bm_bin = build_info["bilinear_mitm"]["binary"]

    def run_gpu_worker(g_idx: int):
        ids_g = gpu_halves[g_idx]
        cuda_dev = str(g_idx if n_gpus >= 2 else 0)
        w_env = os.environ.copy()
        w_env["CUDA_VISIBLE_DEVICES"] = cuda_dev

        batches = split_chunks(ids_g, BM_SUB_BATCHES)
        base_seed = SHARD_GPU_SEEDS.get(shard_idx, {0: 68001, 1: 68051})[g_idx]
        gpu_bm_map = {}
        batch_reports = []
        bench_puzzles = []

        for b_idx, b_ids in enumerate(batches):
            b_seed = base_seed + b_idx * 17
            ids_file = run_tmp / f"gpu{g_idx}_b{b_idx}_ids.txt"
            ids_file.write_text("\n".join(b_ids) + "\n", encoding="utf-8")

            b_csv = output_dir / f"gpu{g_idx}_b{b_idx}_bm3.csv"
            b_bench = output_dir / f"gpu{g_idx}_b{b_idx}_bm3_bench.json"
            b_dir = run_tmp / f"gpu{g_idx}_b{b_idx}_bm3_jsons"
            b_log = output_dir / f"gpu{g_idx}_b{b_idx}_bm3.log"

            cmd = [
                bm_bin,
                "--puzzles", str(puzzles_csv),
                "--warm-start", str(init_csv),
                "--ids", str(ids_file),
                "--out-dir", str(b_dir),
                "--out-csv", str(b_csv),
                "--bench-json", str(b_bench),
                "--warm-only",
                "--cold-restarts", "0",
                "--seconds-per-puzzle", str(BMITM_SEC),
                "--bloom-mb", str(BMITM_BLOOM_MB),
                "--gpus", "1",
                "--gpu", "0",
                "--k7-mode", BMITM_K7_MODE,
                "--seed", str(b_seed),
            ]
            print(
                f"[gpu{g_idx} batch {b_idx+1}/{len(batches)}] Starting BM v3: n={len(b_ids)} "
                f"{BMITM_SEC}s/p bloom={BMITM_BLOOM_MB}MiB k7={BMITM_K7_MODE} CUDA_VISIBLE_DEVICES={cuda_dev} seed={b_seed}",
                flush=True,
            )
            rem = max(300, int(deadline - time.perf_counter() - 1200))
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
            # Incremental per-GPU checkpoint flush
            write_csv_atomic(output_dir / f"gpu{g_idx}_bm3.csv", [p for p in ids_g if p in gpu_bm_map], gpu_bm_map)

            if b_bench.is_file():
                try:
                    bench_puzzles.extend(json.loads(b_bench.read_text(encoding="utf-8")).get("puzzles", []))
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
    bm3_map = {}
    all_bm_bench_puzzles = []
    for g_idx in (0, 1):
        bm3_map.update(load_csv_map(output_dir / f"gpu{g_idx}_bm3.csv"))
        all_bm_bench_puzzles.extend(gpu_worker_reports[g_idx].pop("bench_puzzles", []))

    for pid in all_puzzle_ids:
        if pid not in bm3_map or program_len(bm3_map[pid]) > program_len(init_map[pid]):
            bm3_map[pid] = init_map[pid]

    bm3_csv = output_dir / f"shard_{shard_idx}_bm3.csv"
    write_csv_atomic(bm3_csv, all_puzzle_ids, bm3_map)

    by_pid_bench = {p["id"]: p for p in all_bm_bench_puzzles if isinstance(p, dict) and "id" in p}
    ordered_bench = [by_pid_bench[pid] for pid in all_puzzle_ids if pid in by_pid_bench]
    (output_dir / f"shard_{shard_idx}_bm3_bench.json").write_text(
        json.dumps(
            {
                "engine": "bilinear_mitm_v3",
                "shard_index": shard_idx,
                "seconds_per_puzzle": BMITM_SEC,
                "bloom_mb": BMITM_BLOOM_MB,
                "k7_mode": BMITM_K7_MODE,
                "gpu_wall_sec": gpu_wall_sec,
                "puzzles": ordered_bench,
            },
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )

    bm3_sum = stage_ops_summary(all_puzzle_ids, bm3_map, init_map)
    print(
        f"[runner] Stage 1 BM v3 DONE ({gpu_wall_sec}s wall): "
        f"init={bm3_sum['init_total_ops']} -> bm3={bm3_sum['stage_raw_total_ops']} "
        f"(delta={bm3_sum['monotone_delta_vs_init']}, wins={bm3_sum['strict_wins_vs_init']}/{len(all_puzzle_ids)})",
        flush=True,
    )

    # 5. Stage 2: triwalk_v8 on 4 CPUs with telemetry-pruned flags by bit band:
    #    - <40b   : full moves
    #    - 40-45b : --no-internal-lll --no-midtree-rr
    #    - 46-55b : --no-internal-lll --no-midtree-rr --no-mitm3
    current_phase["name"] = "stage2_triwalk_v8_4cpu"
    tw_bin = build_info["triwalk_v8"]["binary"]

    # Seed from strict monotone min(init, bm3), preferring bm3 on ties for fresh topology
    s2_init_map = {}
    for pid in all_puzzle_ids:
        if pid in bm3_map and program_len(bm3_map[pid]) <= program_len(init_map[pid]):
            s2_init_map[pid] = bm3_map[pid]
        else:
            s2_init_map[pid] = init_map[pid]
    s2_init_csv = run_tmp / "stage2_init.csv"
    write_csv_atomic(s2_init_csv, all_puzzle_ids, s2_init_map)

    pool_paths = [str(init_csv), str(bm3_csv)] + [str(p) for p in extra_pool_csvs]
    pool_csvs_str = ",".join(pool_paths)
    print(f"[runner] Stage 2 Triwalk v8 pool ({len(pool_paths)} CSVs): {[Path(p).name for p in pool_paths]}", flush=True)

    ids_lt40 = [pid for pid in all_puzzle_ids if bit_band_by_id[pid] == "<40b"]
    ids_40_45 = [pid for pid in all_puzzle_ids if bit_band_by_id[pid] == "40-45b"]
    ids_46_55 = [pid for pid in all_puzzle_ids if bit_band_by_id[pid] == "46-55b"]
    ids_46_55_halves = split_chunks(ids_46_55, 2)

    tw_chunk_specs = []
    if ids_lt40:
        tw_chunk_specs.append(("lt40b", "<40b", ids_lt40, []))
    if ids_40_45:
        tw_chunk_specs.append(("40_45b", "40-45b", ids_40_45, ["--no-internal-lll", "--no-midtree-rr"]))
    for h_i, h_ids in enumerate(ids_46_55_halves):
        if h_ids:
            tw_chunk_specs.append((f"46_55b_{h_i}", "46-55b", h_ids, ["--no-internal-lll", "--no-midtree-rr", "--no-mitm3"]))

    assert sum(len(x[2]) for x in tw_chunk_specs) == len(all_puzzle_ids)

    tw_map = {}
    tw_batch_reports = []
    tw_base_seed = SHARD_TW_BASE_SEEDS.get(shard_idx, 78000)

    t_tw0 = time.perf_counter()
    for c_idx, (c_tag, c_band, c_ids, c_flags) in enumerate(tw_chunk_specs):
        c_seed = tw_base_seed + c_idx * 31
        c_ids_file = run_tmp / f"tw8_{c_tag}_ids.txt"
        c_ids_file.write_text("\n".join(c_ids) + "\n", encoding="utf-8")
        c_csv = output_dir / f"shard_{shard_idx}_tw8_{c_tag}.csv"
        c_dir = run_tmp / f"tw8_{c_tag}_jsons"
        c_log = output_dir / f"shard_{shard_idx}_tw8_{c_tag}.log"

        cmd = [
            tw_bin,
            "--puzzles", str(puzzles_csv),
            "--init", str(s2_init_csv),
            "--pool-csvs", pool_csvs_str,
            "--ids", str(c_ids_file),
            "--seconds-per-puzzle", str(TW_SEC),
            "--threads", str(TW_THREADS),
            "--seed", str(c_seed),
            "--out-dir", str(c_dir),
            "--out-csv", str(c_csv),
        ] + list(c_flags)

        rem = max(240, int(deadline - time.perf_counter()))
        print(
            f"[tw8 chunk {c_idx+1}/{len(tw_chunk_specs)} {c_tag} ({c_band})] Starting: n={len(c_ids)} {TW_SEC}s/p "
            f"threads={TW_THREADS} flags={c_flags} seed={c_seed} rem={rem}s",
            flush=True,
        )
        res = run_logged_proc(cmd, c_log, build_dir, timeout_sec=rem)
        c_map = load_csv_map(c_csv)
        for pid in c_ids:
            if pid not in c_map:
                jp = c_dir / f"{pid}.json"
                if jp.is_file():
                    try:
                        obj = json.loads(jp.read_text(encoding="utf-8"))
                        if isinstance(obj.get("program"), list):
                            c_map[pid] = json.dumps(obj["program"], separators=(",", ":"))
                    except Exception:
                        pass
            if pid not in c_map or program_len(c_map[pid]) > program_len(s2_init_map[pid]):
                c_map[pid] = s2_init_map[pid]
        write_csv_atomic(c_csv, c_ids, c_map)
        tw_map.update(c_map)
        write_csv_atomic(output_dir / f"shard_{shard_idx}_tw8.csv", [p for p in all_puzzle_ids if p in tw_map], tw_map)

        c_sum = stage_ops_summary(c_ids, c_map, init_map)
        c_vs_bm = stage_ops_summary(c_ids, c_map, bm3_map)
        print(
            f"[tw8 chunk {c_idx+1}/{len(tw_chunk_specs)} {c_tag}] DONE rc={res['rc']} elapsed={res['elapsed_sec']}s "
            f"delta_vs_init={c_sum['monotone_delta_vs_init']} delta_vs_bm3={c_vs_bm['monotone_delta_vs_init']} "
            f"tw8_wins_vs_bm3={c_vs_bm['strict_wins_vs_init']}",
            flush=True,
        )
        tw_batch_reports.append({
            "chunk": c_idx,
            "tag": c_tag,
            "bit_band": c_band,
            "flags": c_flags,
            "count": len(c_ids),
            "seed": c_seed,
            "proc": res,
            "ops_vs_init": c_sum,
            "ops_vs_bm3": c_vs_bm,
        })

    tw_wall_sec = round(time.perf_counter() - t_tw0, 2)
    tw_csv = output_dir / f"shard_{shard_idx}_tw8.csv"
    write_csv_atomic(tw_csv, all_puzzle_ids, tw_map)
    tw_sum = stage_ops_summary(all_puzzle_ids, tw_map, init_map)
    tw_vs_bm_sum = stage_ops_summary(all_puzzle_ids, tw_map, bm3_map)

    stop_tel.set()
    tel_thread.join(timeout=5.0)
    tel_summary = summarize_telemetry(tel_samples_ts, n_gpus)
    (output_dir / f"shard_{shard_idx}_gpu_telemetry.json").write_text(
        json.dumps({"n_gpus": n_gpus, "interval_sec": 20, "summary": tel_summary, "samples": tel_samples_ts}, indent=2) + "\n",
        encoding="utf-8",
    )

    # 6. Strict per-puzzle monotone min(init_140606, bm3, tw8)
    best_map = {}
    per_puzzle = []
    init_total = bm3_total = tw8_total = best_total = 0
    best_wins = 0
    src_counts = {"init_140606": 0, "bm3": 0, "bm3_tw8": 0}

    for pid in all_puzzle_ids:
        il = program_len(init_map[pid])
        bl = program_len(bm3_map[pid]) if pid in bm3_map else il
        tl = program_len(tw_map[pid]) if pid in tw_map else bl
        init_total += il
        bm3_total += bl
        tw8_total += tl

        # Priority on equal ops: prefer bm3_tw8 (often lower peak regs) -> bm3 -> init_140606
        cands = [
            (tl, 0, "bm3_tw8", tw_map.get(pid, init_map[pid])),
            (bl, 1, "bm3", bm3_map.get(pid, init_map[pid])),
            (il, 2, "init_140606", init_map[pid]),
        ]
        cands.sort(key=lambda x: (x[0], x[1]))
        win_len, _, win_src, win_prog = cands[0]
        best_map[pid] = win_prog
        best_total += win_len
        if win_len < il:
            best_wins += 1
            src_counts[win_src] += 1
        else:
            src_counts["init_140606"] += 1

        per_puzzle.append({
            "id": pid,
            "bit_band": bit_band_by_id[pid],
            "init": il,
            "bm3": bl,
            "tw8": tl,
            "best": win_len,
            "delta_bm3": bl - il,
            "delta_tw8_extra": tl - bl,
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
        "gpu_wall_sec": gpu_wall_sec,
        "tw8_wall_sec": tw_wall_sec,
        "total_elapsed_sec": total_sec,
        "config": {
            "bm3_sec": BMITM_SEC,
            "bm3_bloom_mb": BMITM_BLOOM_MB,
            "bm3_k7_mode": BMITM_K7_MODE,
            "bm3_sub_batches": BM_SUB_BATCHES,
            "tw8_sec": TW_SEC,
            "tw8_threads": TW_THREADS,
            "tw8_flags_by_bit_band": {
                "<40b": [],
                "40-45b": ["--no-internal-lll", "--no-midtree-rr"],
                "46-55b": ["--no-internal-lll", "--no-midtree-rr", "--no-mitm3"],
            },
            "pool_names": [Path(p).name for p in pool_paths],
        },
        "gpu_workers": gpu_worker_reports,
        "tw8_batches": tw_batch_reports,
        "stage_ops": {
            "init_total_ops": init_total,
            "bm3": bm3_sum,
            "tw8_vs_init": tw_sum,
            "tw8_vs_bm3": tw_vs_bm_sum,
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
        f"init={init_total} bm3={bm3_total} (d={bm3_total-init_total}) "
        f"tw8={tw8_total} (d={tw8_total-init_total}, extra={tw8_total-bm3_total}) "
        f"best={best_total} (d={best_total-init_total}, wins={best_wins}) "
        f"gpu_wall={gpu_wall_sec}s tw8_wall={tw_wall_sec}s total={total_sec}s rcs={all_rcs}",
        flush=True,
    )
    return 0 if not any_fail else 1


if __name__ == "__main__":
    raise SystemExit(main())
'''


def bit_band_of(max_bits: int) -> str:
    if max_bits < 40:
        return "<40b"
    if max_bits <= 45:
        return "40-45b"
    return "46-55b"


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
    if not INIT_SNAP_CSV.is_file():
        with INIT_SNAP_CSV.open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(["id", "program"])
            w.writerows(rows)
    print(f"[SNAP] Verified {INIT_SNAP_CSV} ({len(rows)} rows, {sum(lens.values())} ops)", flush=True)
    return progs, lens


def build_stratified_shards(init_lens: dict[str, int]) -> dict:
    meta = json.loads(SCORED_META_PATH.read_text(encoding="utf-8"))["puzzles"]
    puz_info: dict[str, tuple[int, int, float]] = {}
    with PUZZLES_CSV.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            pid = row["id"].strip()
            targets = json.loads(row["targets"])
            lim = int(row["value_limit"])
            puz_info[pid] = (len(targets), max(int(t).bit_length() for t in targets), max(targets) / lim)

    band_order = {"<40b": 0, "40-45b": 1, "46-55b": 2}
    items = []
    for pid, m in meta.items():
        fam = m.get("predicted_family", "")
        nt, mb, rat = puz_info[pid]
        if fam in ("independent", "mixed") and mb <= 55:
            items.append({
                "id": pid,
                "family": fam,
                "max_bits": mb,
                "bit_band": bit_band_of(mb),
                "n_targets": nt,
                "ceiling_ratio": round(rat, 5),
                "ceiling_band": m.get("ceiling_band", "unknown"),
                "init_len": int(init_lens[pid]),
            })

    if len(items) != 337:
        raise RuntimeError(f"Expected 337 ind+mix max_bits<=55 puzzles, got {len(items)}")

    # Sort deterministically by (bit_band, family, -max_bits, -init_len, id) and snake-draft across 4 GPU slots
    items.sort(key=lambda x: (band_order[x["bit_band"]], x["family"], -x["max_bits"], -x["init_len"], x["id"]))

    gpu_buckets: list[list[dict]] = [[], [], [], []]
    for idx, item in enumerate(items):
        blk, pos = divmod(idx, 4)
        slot = pos if (blk % 2 == 0) else (3 - pos)
        gpu_buckets[slot].append(item)

    s0_g0 = [x["id"] for x in gpu_buckets[0]]
    s0_g1 = [x["id"] for x in gpu_buckets[2]]
    s1_g0 = [x["id"] for x in gpu_buckets[1]]
    s1_g1 = [x["id"] for x in gpu_buckets[3]]

    item_by_id = {x["id"]: x for x in items}
    shards = []
    for s_idx, (g0, g1) in enumerate(((s0_g0, s0_g1), (s1_g0, s1_g1))):
        s_ids = g0 + g1
        fam_cnt = Counter(item_by_id[pid]["family"] for pid in s_ids)
        bb_cnt = Counter(item_by_id[pid]["bit_band"] for pid in s_ids)
        cb_cnt = Counter(item_by_id[pid]["ceiling_band"] for pid in s_ids)
        shards.append({
            "shard_index": s_idx,
            "count": len(s_ids),
            "init_ops": sum(init_lens[pid] for pid in s_ids),
            "gpu0_ids": g0,
            "gpu0_ops": sum(init_lens[pid] for pid in g0),
            "gpu1_ids": g1,
            "gpu1_ops": sum(init_lens[pid] for pid in g1),
            "puzzle_ids": s_ids,
            "families": dict(fam_cnt),
            "bit_bands": dict(bb_cnt),
            "ceiling_bands": dict(cb_cnt),
        })

    spec = {
        "total_puzzles": len(items),
        "init_total_ops": sum(x["init_len"] for x in items),
        "all_ids": [x["id"] for x in items],
        "shards": shards,
        "puzzles": items,
    }
    SHARDS_JSON.write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")
    return spec


def write_filtered_merged_csv(srcs: list[Path], dst: Path, allowed_ids: list[str]) -> int:
    allowed = set(allowed_ids)
    progs: dict[str, str] = {}
    for src in srcs:
        if not src.is_file():
            raise FileNotFoundError(f"Missing pool CSV: {src}")
        with src.open("r", encoding="utf-8", newline="") as f:
            r = csv.reader(f)
            hdr = next(r, None)
            if not hdr:
                raise ValueError(f"Empty CSV: {src}")
            for row in r:
                if len(row) >= 2 and row[0].strip() in allowed:
                    pid = row[0].strip()
                    prog = row[1].strip()
                    if pid not in progs or len(json.loads(prog)) < len(json.loads(progs[pid])):
                        progs[pid] = prog
    written = 0
    with dst.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["id", "program"])
        for pid in allowed_ids:
            if pid in progs:
                w.writerow([pid, progs[pid]])
                written += 1
    return written


def prepare_snapshot(shards_spec: dict) -> dict:
    if SNAP_DIR.exists():
        shutil.rmtree(SNAP_DIR)

    for rel in (
        "cuda/bilinear_mitm",
        "cpp/include",
        "cpp/scheduler",
        "cpp/triwalk_v8",
        "warmstart",
        "pools",
        "shards",
    ):
        (SNAP_DIR / rel).mkdir(parents=True, exist_ok=True)

    # 1. Clean-room cuda/bilinear_mitm v3 sources ONLY (no .o, no binaries)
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

    # 2. Shared headers + cpp/triwalk_v8 sources ONLY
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

    # 3. Lean 337-row warmstart + diverse parent CSVs (competition puzzles.csv mounted via competition_sources!)
    all_ids = shards_spec["all_ids"]
    init_n = write_filtered_merged_csv([INIT_SNAP_CSV], SNAP_DIR / "warmstart/init_140606.csv", all_ids)
    assert init_n == 337, f"Expected 337 warmstart rows, got {init_n}"

    pool_summary = {}
    for pname, src_paths in DIVERSE_POOL_SOURCES:
        cnt = write_filtered_merged_csv(src_paths, SNAP_DIR / "pools" / pname, all_ids)
        pool_summary[pname] = {
            "sources": [str(p.relative_to(WORKSPACE_ROOT)) for p in src_paths],
            "rows": cnt,
        }

    shutil.copy2(SHARDS_JSON, SNAP_DIR / "shards/im337_shards.json")

    runner_path = SNAP_DIR / "bm3_tw8_le55b337_worker_runner.py"
    runner_path.write_text(WORKER_RUNNER_SRC, encoding="utf-8")
    runner_path.chmod(0o755)
    return pool_summary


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
    print(f"[QUOTA BEFORE] GPU used={quota_before['resources']['GPU']['used_hours']}h remaining={quota_before['resources']['GPU']['remaining_hours']}h", flush=True)

    _, init_lens = verify_or_create_snapshot()
    shards_spec = build_stratified_shards(init_lens)
    for s in shards_spec["shards"]:
        print(
            f"[SHARD {s['shard_index']}] n={s['count']} ops={s['init_ops']} "
            f"(gpu0={len(s['gpu0_ids'])}/{s['gpu0_ops']}, gpu1={len(s['gpu1_ids'])}/{s['gpu1_ops']}) "
            f"fam={s['families']} bit_bands={s['bit_bands']}",
            flush=True,
        )

    pkg_info = None
    pool_summary = {}
    if not args.skip_package:
        pool_summary = prepare_snapshot(shards_spec)
        staged = build_staged_dataset(
            slug=DATASET_SLUG,
            title=DATASET_TITLE,
            username=username,
            includes=["cuda", "cpp", "warmstart", "pools", "shards", "bm3_tw8_le55b337_worker_runner.py"],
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
                version_notes="TASK-68 BM v3 (32s/p, 8192MiB Bloom) + TW8 (32s/p, bit-band flags, 9-parent pool) 337 <=55b ind+mix bundle from init_140606",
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
    for s in shards_spec["shards"]:
        s_idx = s["shard_index"]
        slug_tail = f"{KERNEL_PREFIX}-{s_idx:02d}"
        kernel_ref = f"{username}/{slug_tail}"
        worker_dir = DEFAULT_GENERATED_DIR / BATCH_ID / f"worker_{s_idx:02d}"
        worker_dir.mkdir(parents=True, exist_ok=True)

        run_cmd = "python3 /tmp/santa_work/bm3_tw8_le55b337_worker_runner.py {shard_spec}"
        worker_cfg = {
            "batch_id": BATCH_ID,
            "shard_index": s_idx,
            "num_shards": 2,
            "split": "im337_le55b",
            "puzzle_ids": s["puzzle_ids"],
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
            "puzzle_ids": s["puzzle_ids"],
            "count": s["count"],
            "init_ops": s["init_ops"],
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
            w_rec["version_number"] = ver or srv.get("current_version_number")
            w_rec["push_sec"] = push_sec
            w_rec["server_privacy_check"] = srv
            print(
                f"[PUSHED PRIVATE] {kernel_ref} v{w_rec['version_number']} "
                f"is_private={srv['is_private']} gpu={srv['enable_gpu']} net={srv['enable_internet']} "
                f"shape={srv['machine_shape']} ({push_sec}s)",
                flush=True,
            )
        workers.append(w_rec)

    manifest = {
        "batch_id": BATCH_ID,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "mode": "gpu",
        "accelerator": args.accelerator,
        "dataset_ref": dataset_ref,
        "competition_slug": COMPETITION_SLUG,
        "total_puzzles": shards_spec["total_puzzles"],
        "init_total_ops_337": shards_spec["init_total_ops"],
        "init_snap_csv": str(INIT_SNAP_CSV),
        "quota_before": quota_before,
        "pool_summary": pool_summary,
        "package_info": pkg_info,
        "workers": workers,
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[MANIFEST] Wrote {MANIFEST_PATH}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
