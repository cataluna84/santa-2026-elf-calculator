#!/usr/bin/env python3
"""Prepare TASK-52 Wave 12 Rolling-Pool GPU-Synth v3.1 sweep across ALL 337 <=55b
independent (182) + mixed (155) puzzles, push strictly PRIVATE Kaggle dataset
cataluna84/santa-2026-rolling-synth-v31-337, and launch 2 concurrent strictly PRIVATE
Kaggle 2x Tesla T4 GPU shards (4 T4 GPUs in parallel, ~84 puzzles/GPU in 2 checkpointed
sub-batches of ~42p):
  - cataluna84/santa-2026-rolling-synth-v31-337-shard-00 (169 puzzles: gpu0=85 [43+42], gpu1=84 [42+42])
  - cataluna84/santa-2026-rolling-synth-v31-337-shard-01 (168 puzzles: gpu0=84 [42+42], gpu1=84 [42+42])

Inside each 2x T4 shard:
  0) Remote compile (sm_75, 0 warnings) + ./test_rolling_synth unit tests on T4
  1) Two sequential checkpointed sub-batches (sub0, sub1):
       - 2 parallel Tesla T4 GPU workers (CUDA_VISIBLE_DEVICES=0 and 1):
           Stage 1: rolling_synth v3.1 (--seconds-per-puzzle 45 --bloom-mb 4096) -> cold.csv
           Stage 2: bilinear_mitm v3 (--warm-start cold.csv --warm-only --cold-restarts 0
                                      --seconds-per-puzzle 30 --bloom-mb 8192 --gpus 1 --k7-mode fast) -> bm.csv
       - Save sub{k}_cold.csv + sub{k}_bm.csv checkpoints to /kaggle/working/
       - Stage 3 (Bidirectional Triwalk v5 on 4 Kaggle CPUs):
           Pass 3A (30s/p, --threads 4): --init sub{k}_bm.csv --pool-csvs sub{k}_cold.csv,init_142397.csv -> sub{k}_tw_a.csv
           Pass 3B (15s/p, --threads 4): --init init_142397.csv --pool-csvs sub{k}_bm.csv,sub{k}_cold.csv -> sub{k}_tw_b.csv
  2) Combine sub0 + sub1 into shard_cold.csv, shard_bm.csv, shard_tw_a.csv, shard_tw_b.csv,
     shard_cold_bench.json, shard_bm_bench.json, gpu_telemetry.json, shard_stats.json.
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
    get_username,
    slugify_title_from_slug,
    verify_kernel_private_on_server,
)
from kaggle_ops.package_dataset import build_staged_dataset, push_private_dataset
from kaggle_ops.worker_template import render_worker_script

csv.field_size_limit(16 * 1024 * 1024)

DATASET_SLUG = "santa-2026-rolling-synth-v31-337"
DATASET_TITLE = "Santa 2026 Rolling Synth v31 337 Bundle"
BATCH_ID = "rolling_synth_v31_337"

RUN_DIR = WORKSPACE_ROOT / "runs/kaggle_rolling_synth_337"
INIT_SNAP_CSV = RUN_DIR / "init_142397.csv"
SHARDS_JSON = RUN_DIR / "shards_spec.json"
MANIFEST_PATH = RUN_DIR / "batch_manifest.json"
SNAP_DIR = WORKSPACE_ROOT / "kaggle_ops/staging/rolling_synth_v31_337_snapshot"

WARMSTART_SRC = WORKSPACE_ROOT / "submissions/cleanroom_wave8_current.csv"
PUZZLES_CSV = WORKSPACE_ROOT / "data/puzzles.csv"
SCORED_META_PATH = WORKSPACE_ROOT / "benchmarks/scored_metadata.json"

WORKER_RUNNER_SRC = r'''#!/usr/bin/env python3
"""Private Kaggle 2x Tesla T4 GPU worker runner for TASK-52 Wave 12 Rolling-Pool GPU-Synth v3.1
337-puzzle <=55b independent+mixed sweep (2 checkpointed sub-batches per shard):
  0) Remote build rolling_synth v3.1, test_rolling_synth, bilinear_mitm v3, triwalk v5; run ./test_rolling_synth
  1) For sub_k in (0, 1):
       - 2 parallel T4 workers (CUDA_VISIBLE_DEVICES=0, 1):
           Stage 1: rolling_synth v3.1 (45s/p, 4096 MiB Bloom) -> cold.csv
           Stage 2: bilinear_mitm v3 (30s/p, 8192 MiB Bloom, --warm-only --cold-restarts 0 --gpus 1 --k7-mode fast) -> bm.csv
       - Save sub{k}_cold.csv, sub{k}_bm.csv checkpoints to /kaggle/working/
       - Stage 3A: triwalk v5 (30s/p, 4 CPUs): init=sub{k}_bm, pool=sub{k}_cold,init_142397 -> sub{k}_tw_a.csv
       - Stage 3B: triwalk v5 (15s/p, 4 CPUs): init=init_142397, pool=sub{k}_bm,sub{k}_cold -> sub{k}_tw_b.csv
  2) Combine sub0 + sub1 into shard_cold.csv, shard_bm.csv, shard_tw_a.csv, shard_tw_b.csv,
     shard_cold_bench.json, shard_bm_bench.json, gpu_telemetry.json, shard_stats.json.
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
TW_A_SEC = 30
TW_B_SEC = 15
TW_THREADS = 4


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

    # 1. Build rolling_synth v3.1 + test_rolling_synth (sm_75, C++20 with C++17 fallback)
    rs_dir = build_dir / "cuda" / "rolling_synth"
    rs_attempts = []
    r1 = run_capture(["make", "-C", str(rs_dir), "CUDA_ARCH=sm_75", "-j4", "all"], cwd=build_dir, timeout=600)
    rs_attempts.append({
        "attempt": "make_cpp20_sm75",
        "rc": r1["rc"],
        "elapsed_sec": r1["elapsed_sec"],
        "stderr_len": len(r1["stderr"]),
        "stdout_tail": r1["stdout"][-1500:],
        "stderr_tail": r1["stderr"][-2000:],
    })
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
        rs_attempts.append({
            "attempt": "make_nvcc_cpp17_sm75",
            "rc": r2["rc"],
            "elapsed_sec": r2["elapsed_sec"],
            "stderr_len": len(r2["stderr"]),
            "stdout_tail": r2["stdout"][-1500:],
            "stderr_tail": r2["stderr"][-2000:],
        })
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
    bm_attempts.append({
        "attempt": "make_cpp20_sm75",
        "rc": r1["rc"],
        "elapsed_sec": r1["elapsed_sec"],
        "stderr_len": len(r1["stderr"]),
        "stderr_tail": r1["stderr"][-2000:],
    })
    if r1["rc"] != 0 or not (bm_dir / "bilinear_mitm").is_file():
        run_capture(["make", "-C", str(bm_dir), "clean"], cwd=build_dir, timeout=60)
        r2 = run_capture(
            ["make", "-C", str(bm_dir), "CUDA_ARCH=sm_75", "NVCC_FLAGS=-O3 -std=c++17 -arch=sm_75 -Xcompiler -Wall,-Wextra", "-j4", "bilinear_mitm"],
            cwd=build_dir, timeout=600,
        )
        bm_attempts.append({
            "attempt": "make_nvcc_cpp17_sm75",
            "rc": r2["rc"],
            "elapsed_sec": r2["elapsed_sec"],
            "stderr_len": len(r2["stderr"]),
            "stderr_tail": r2["stderr"][-2000:],
        })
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
        print("Usage: rolling_synth_337_worker_runner.py <shard_spec.json>", file=sys.stderr)
        return 2

    spec = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    shard_idx = int(spec["shard_index"])
    shard_puzzle_ids = list(spec["puzzle_ids"])
    puzzles_csv = Path(spec["puzzles_csv"])
    work_dir = Path(spec["work_dir"])
    output_dir = Path(spec["output_dir"])
    outer_budget = int(spec.get("time_budget_sec", 18000))
    deadline = t0 + max(3600, outer_budget - 180)

    all_shards = json.loads((work_dir / "shards" / "shards_spec.json").read_text(encoding="utf-8"))
    my_shard = next(s for s in all_shards if int(s["shard_index"]) == shard_idx)
    sub_batches = my_shard["sub_batches"]
    assert len(sub_batches) == 2, f"Expected 2 sub-batches, got {len(sub_batches)}"
    union_ids = []
    for sb in sub_batches:
        union_ids.extend(sb["puzzle_ids"])
    assert set(union_ids) == set(shard_puzzle_ids) and len(union_ids) == len(shard_puzzle_ids)

    init_csv = work_dir / "warmstart" / "init_142397.csv"
    if not init_csv.is_file():
        raise FileNotFoundError(f"Missing warm-start CSV: {init_csv}")
    init_map = load_csv_map(init_csv)

    # 1. Hardware & toolchain inspection
    smi_full = run_capture(["nvidia-smi"], timeout=30)
    lscpu_out = run_capture(["lscpu"], timeout=30)
    gpu_rows_init = query_nvidia_smi_rows()
    n_gpus = len(gpu_rows_init)
    nvcc_bin = shutil.which("nvcc") or "/usr/local/cuda/bin/nvcc"
    nvcc_ver = run_capture([nvcc_bin, "--version"], timeout=30) if Path(nvcc_bin).exists() else {"stdout": "missing"}
    gxx_ver = run_capture(["g++", "--version"], timeout=30)

    print("=== nvidia-smi ===", flush=True)
    print(smi_full["stdout"], flush=True)
    print(
        f"[runner] TASK-52 Rolling-Synth v3.1 337p shard={shard_idx:02d} n={len(shard_puzzle_ids)} "
        f"sub0={len(sub_batches[0]['puzzle_ids'])} ({len(sub_batches[0]['gpu0'])}+{len(sub_batches[0]['gpu1'])}) "
        f"sub1={len(sub_batches[1]['puzzle_ids'])} ({len(sub_batches[1]['gpu0'])}+{len(sub_batches[1]['gpu1'])}) "
        f"n_gpus={n_gpus}",
        flush=True,
    )
    print(f"[runner] nvcc: {nvcc_ver['stdout'].strip()}", flush=True)
    print(f"[runner] g++: {gxx_ver['stdout'].splitlines()[0] if gxx_ver['stdout'] else ''}", flush=True)
    if n_gpus < 1:
        raise RuntimeError("No CUDA GPUs detected!")

    # 2. Build all binaries remotely in /tmp/build
    build_dir = Path("/tmp/build")
    print("[runner] Building rolling_synth v3.1 + test_rolling_synth + bilinear_mitm v3 + triwalk v5 in /tmp/build...", flush=True)
    build_info = build_all_binaries(work_dir, build_dir, puzzles_csv)
    if not build_info["all_ok"]:
        err_stats = {
            "shard_index": shard_idx,
            "status": "build_failed",
            "n_gpus": n_gpus,
            "gpus_init": gpu_rows_init,
            "build_info": build_info,
            "elapsed_sec": round(time.perf_counter() - t0, 2),
        }
        (output_dir / "shard_stats.json").write_text(json.dumps(err_stats, indent=2) + "\n", encoding="utf-8")
        print("[runner] BUILD FAILED!", json.dumps(build_info, indent=2), file=sys.stderr, flush=True)
        return 1
    print(
        f"[runner] Builds OK: rolling_synth={build_info['rolling_synth']['attempts'][-1]['elapsed_sec']}s "
        f"(stderr={build_info['rolling_synth']['attempts'][-1]['stderr_len']}B), "
        f"bilinear_mitm={build_info['bilinear_mitm']['attempts'][-1]['elapsed_sec']}s "
        f"(stderr={build_info['bilinear_mitm']['attempts'][-1]['stderr_len']}B), "
        f"triwalk={build_info['triwalk']['attempts'][-1]['elapsed_sec']}s ({build_info['triwalk']['attempts'][-1]['attempt']})",
        flush=True,
    )

    # 3. Run ./test_rolling_synth FIRST on Tesla T4 GPU 0!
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
            "shard_index": shard_idx,
            "status": "unit_test_failed",
            "test_res": test_res,
            "build_info": build_info,
            "elapsed_sec": round(time.perf_counter() - t0, 2),
        }
        (output_dir / "shard_stats.json").write_text(json.dumps(err_stats, indent=2) + "\n", encoding="utf-8")
        print(f"[runner] UNIT TESTS FAILED rc={test_res['rc']}", file=sys.stderr, flush=True)
        return 1

    # 4. Start background nvidia-smi telemetry sampler every 30s
    stop_tel = threading.Event()
    current_phase = {"name": "init"}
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
            if stop_tel.wait(30.0):
                break

    tel_thread = threading.Thread(target=telemetry_loop, daemon=True)
    tel_thread.start()

    run_tmp = Path("/tmp/run_tmp_rs_v31_337")
    if run_tmp.exists():
        shutil.rmtree(run_tmp)
    run_tmp.mkdir(parents=True, exist_ok=True)

    # 5. Execute 2 checkpointed sub-batches sequentially
    shard_cold_map = {}
    shard_bm_map = {}
    shard_tw_a_map = {}
    shard_tw_b_map = {}
    all_cold_bench_puzzles = []
    all_bm_bench_puzzles = []
    sub_reports = []
    all_rcs = [test_res["rc"]]
    total_gpu_wall_sec = 0.0
    total_tw_a_sec = 0.0
    total_tw_b_sec = 0.0

    for sub_k, sb in enumerate(sub_batches):
        sub_t0 = time.perf_counter()
        sub_ids = list(sb["puzzle_ids"])
        gpu_sub_ids = [list(sb["gpu0"]), list(sb["gpu1"])]
        gpu_worker_reports = {}

        current_phase["name"] = f"sub{sub_k}_stage1_2_gpu"

        def run_gpu_worker(g_idx: int, sub_idx: int = sub_k):
            ids_g = gpu_sub_ids[g_idx]
            cuda_dev = str(g_idx if n_gpus >= 2 else 0)
            w_env = os.environ.copy()
            w_env["CUDA_VISIBLE_DEVICES"] = cuda_dev

            ids_file = run_tmp / f"sub{sub_idx}_gpu{g_idx}_ids.txt"
            ids_file.write_text("\n".join(ids_g) + "\n", encoding="utf-8")

            s1_seed = 80000 + shard_idx * 1000 + sub_idx * 200 + g_idx * 10 + 1
            s2_seed = s1_seed + 100

            cold_csv = run_tmp / f"sub{sub_idx}_gpu{g_idx}_cold.csv"
            cold_bench = output_dir / f"sub{sub_idx}_gpu{g_idx}_cold_bench.json"
            cold_dir = run_tmp / f"sub{sub_idx}_gpu{g_idx}_cold_jsons"
            s1_log = output_dir / f"sub{sub_idx}_gpu{g_idx}_stage1_rs.log"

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
            print(
                f"[sub{sub_idx} gpu{g_idx}] Starting Stage 1 (rolling_synth v3.1): n={len(ids_g)} "
                f"{RS_SEC}s/p bloom={RS_BLOOM_MB}MiB CUDA_VISIBLE_DEVICES={cuda_dev} seed={s1_seed}",
                flush=True,
            )
            rem_s1 = max(2400, int(min(5400, deadline - time.perf_counter() - 1200)))
            s1_res = run_logged_proc(s1_cmd, s1_log, build_dir, timeout_sec=rem_s1, env=w_env)

            cold_map = load_csv_map(cold_csv)
            for pid in ids_g:
                if pid not in cold_map:
                    jp = cold_dir / f"{pid}.json"
                    if jp.is_file():
                        try:
                            obj = json.loads(jp.read_text(encoding="utf-8"))
                            if isinstance(obj.get("program"), list) and obj.get("valid", True):
                                cold_map[pid] = json.dumps(obj["program"], separators=(",", ":"))
                        except Exception:
                            pass
            write_csv_atomic(cold_csv, ids_g, cold_map)
            s1_summary = stage_ops_summary(ids_g, cold_map, init_map)
            print(
                f"[sub{sub_idx} gpu{g_idx}] Stage 1 DONE rc={s1_res['rc']} elapsed={s1_res['elapsed_sec']}s "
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
            s2_init_csv = run_tmp / f"sub{sub_idx}_gpu{g_idx}_stage2_init.csv"
            write_csv_atomic(s2_init_csv, ids_g, s2_init_map)

            bm_csv = run_tmp / f"sub{sub_idx}_gpu{g_idx}_bm.csv"
            bm_bench = output_dir / f"sub{sub_idx}_gpu{g_idx}_bm_bench.json"
            bm_dir = run_tmp / f"sub{sub_idx}_gpu{g_idx}_bm_jsons"
            s2_log = output_dir / f"sub{sub_idx}_gpu{g_idx}_stage2_bm.log"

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
                f"[sub{sub_idx} gpu{g_idx}] Starting Stage 2 (bilinear_mitm v3): n={len(ids_g)} "
                f"{BMITM_SEC}s/p bloom={BMITM_BLOOM_MB}MiB k7={BMITM_K7_MODE} seed={s2_seed}",
                flush=True,
            )
            rem_s2 = max(1800, int(min(3600, deadline - time.perf_counter() - 900)))
            s2_res = run_logged_proc(s2_cmd, s2_log, build_dir, timeout_sec=rem_s2, env=w_env)

            bm_map = load_csv_map(bm_csv)
            for pid in ids_g:
                if pid not in bm_map:
                    jp = bm_dir / f"{pid}.json"
                    if jp.is_file():
                        try:
                            obj = json.loads(jp.read_text(encoding="utf-8"))
                            if isinstance(obj.get("program"), list) and obj.get("valid", True):
                                bm_map[pid] = json.dumps(obj["program"], separators=(",", ":"))
                        except Exception:
                            pass
                if pid not in bm_map or program_len(bm_map[pid]) > program_len(s2_init_map[pid]):
                    bm_map[pid] = s2_init_map[pid]
            write_csv_atomic(bm_csv, ids_g, bm_map)
            s2_summary = stage_ops_summary(ids_g, bm_map, init_map)
            print(
                f"[sub{sub_idx} gpu{g_idx}] Stage 2 DONE rc={s2_res['rc']} elapsed={s2_res['elapsed_sec']}s "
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
            th0 = threading.Thread(target=run_gpu_worker, args=(0, sub_k))
            th1 = threading.Thread(target=run_gpu_worker, args=(1, sub_k))
            th0.start()
            th1.start()
            th0.join()
            th1.join()
        else:
            run_gpu_worker(0, sub_k)
            run_gpu_worker(1, sub_k)
        sub_gpu_wall = round(time.perf_counter() - t_gpu0, 2)
        total_gpu_wall_sec += sub_gpu_wall

        # Combine gpu0 + gpu1 for sub_k and checkpoint to /kaggle/working/
        sub_cold_map = {}
        sub_bm_map = {}
        for g_idx in (0, 1):
            sub_cold_map.update(load_csv_map(run_tmp / f"sub{sub_k}_gpu{g_idx}_cold.csv"))
            sub_bm_map.update(load_csv_map(run_tmp / f"sub{sub_k}_gpu{g_idx}_bm.csv"))
            cbp = output_dir / f"sub{sub_k}_gpu{g_idx}_cold_bench.json"
            if cbp.is_file():
                all_cold_bench_puzzles.extend(json.loads(cbp.read_text(encoding="utf-8")).get("puzzles", []))
            bbp = output_dir / f"sub{sub_k}_gpu{g_idx}_bm_bench.json"
            if bbp.is_file():
                all_bm_bench_puzzles.extend(json.loads(bbp.read_text(encoding="utf-8")).get("puzzles", []))

        sub_cold_csv = output_dir / f"sub{sub_k}_cold.csv"
        sub_bm_csv = output_dir / f"sub{sub_k}_bm.csv"
        write_csv_atomic(sub_cold_csv, sub_ids, sub_cold_map)
        write_csv_atomic(sub_bm_csv, sub_ids, sub_bm_map)

        sub_cold_sum = stage_ops_summary(sub_ids, sub_cold_map, init_map)
        sub_bm_sum = stage_ops_summary(sub_ids, sub_bm_map, init_map)
        print(
            f"[sub{sub_k}] GPU checkpoint saved ({sub_gpu_wall}s wall): "
            f"cold={sub_cold_sum['present']}/{len(sub_ids)} (raw={sub_cold_sum['stage_raw_total_ops']}, init={sub_cold_sum['init_total_ops']}), "
            f"bm={sub_bm_sum['present']}/{len(sub_ids)} (raw={sub_bm_sum['stage_raw_total_ops']}, wins={sub_bm_sum['strict_wins_vs_init']}, mono_delta={sub_bm_sum['monotone_delta_vs_init']})",
            flush=True,
        )

        # Stage 3A: Triwalk v5 Pass A (30s/p, 4 CPUs): init=sub{k}_bm, pool=sub{k}_cold,init_142397
        sub_ids_file = run_tmp / f"sub{sub_k}_ids.txt"
        sub_ids_file.write_text("\n".join(sub_ids) + "\n", encoding="utf-8")

        tw_seed_base = 90000 + shard_idx * 1000 + sub_k * 100
        tw_a_dir = run_tmp / f"sub{sub_k}_tw_a_jsons"
        tw_a_csv = output_dir / f"sub{sub_k}_tw_a.csv"
        tw_a_log = output_dir / f"sub{sub_k}_stage3a_tw.log"

        current_phase["name"] = f"sub{sub_k}_stage3a_tw"
        tw_a_cmd = [
            build_info["triwalk"]["binary"],
            "--puzzles", str(puzzles_csv),
            "--init", str(sub_bm_csv),
            "--pool-csvs", f"{sub_cold_csv},{init_csv}",
            "--ids", str(sub_ids_file),
            "--seconds-per-puzzle", str(TW_A_SEC),
            "--threads", str(TW_THREADS),
            "--seed", str(tw_seed_base + 1),
            "--out-dir", str(tw_a_dir),
            "--out-csv", str(tw_a_csv),
        ]
        print(
            f"[sub{sub_k}] Starting Stage 3A (Triwalk v5 Pass A): n={len(sub_ids)} "
            f"{TW_A_SEC}s/p threads={TW_THREADS} init=sub{sub_k}_bm pool=sub{sub_k}_cold,init_142397",
            flush=True,
        )
        rem_3a = max(1200, int(min(2400, deadline - time.perf_counter() - 600)))
        tw_a_res = run_logged_proc(tw_a_cmd, tw_a_log, build_dir, timeout_sec=rem_3a)
        total_tw_a_sec += tw_a_res["elapsed_sec"]

        if (tw_a_dir / "summary.json").is_file():
            shutil.copy2(tw_a_dir / "summary.json", output_dir / f"sub{sub_k}_tw_a_summary.json")
        sub_tw_a_map = load_csv_map(tw_a_csv)
        for pid in sub_ids:
            if pid not in sub_tw_a_map:
                jp = tw_a_dir / f"{pid}.json"
                if jp.is_file():
                    try:
                        obj = json.loads(jp.read_text(encoding="utf-8"))
                        if isinstance(obj.get("program"), list) and obj.get("valid", True):
                            sub_tw_a_map[pid] = json.dumps(obj["program"], separators=(",", ":"))
                    except Exception:
                        pass
        write_csv_atomic(tw_a_csv, sub_ids, sub_tw_a_map)
        sub_tw_a_sum = stage_ops_summary(sub_ids, sub_tw_a_map, init_map)
        print(
            f"[sub{sub_k}] Stage 3A DONE rc={tw_a_res['rc']} elapsed={tw_a_res['elapsed_sec']}s "
            f"present={sub_tw_a_sum['present']}/{len(sub_ids)} wins={sub_tw_a_sum['strict_wins_vs_init']} "
            f"mono_delta={sub_tw_a_sum['monotone_delta_vs_init']}",
            flush=True,
        )

        # Stage 3B: Triwalk v5 Pass B (15s/p, 4 CPUs): init=init_142397, pool=sub{k}_bm,sub{k}_cold
        tw_b_dir = run_tmp / f"sub{sub_k}_tw_b_jsons"
        tw_b_csv = output_dir / f"sub{sub_k}_tw_b.csv"
        tw_b_log = output_dir / f"sub{sub_k}_stage3b_tw.log"

        current_phase["name"] = f"sub{sub_k}_stage3b_tw"
        tw_b_cmd = [
            build_info["triwalk"]["binary"],
            "--puzzles", str(puzzles_csv),
            "--init", str(init_csv),
            "--pool-csvs", f"{sub_bm_csv},{sub_cold_csv}",
            "--ids", str(sub_ids_file),
            "--seconds-per-puzzle", str(TW_B_SEC),
            "--threads", str(TW_THREADS),
            "--seed", str(tw_seed_base + 2),
            "--out-dir", str(tw_b_dir),
            "--out-csv", str(tw_b_csv),
        ]
        print(
            f"[sub{sub_k}] Starting Stage 3B (Triwalk v5 Pass B): n={len(sub_ids)} "
            f"{TW_B_SEC}s/p threads={TW_THREADS} init=init_142397 pool=sub{sub_k}_bm,sub{sub_k}_cold",
            flush=True,
        )
        rem_3b = max(900, int(min(1800, deadline - time.perf_counter() - 180)))
        tw_b_res = run_logged_proc(tw_b_cmd, tw_b_log, build_dir, timeout_sec=rem_3b)
        total_tw_b_sec += tw_b_res["elapsed_sec"]

        if (tw_b_dir / "summary.json").is_file():
            shutil.copy2(tw_b_dir / "summary.json", output_dir / f"sub{sub_k}_tw_b_summary.json")
        sub_tw_b_map = load_csv_map(tw_b_csv)
        for pid in sub_ids:
            if pid not in sub_tw_b_map:
                jp = tw_b_dir / f"{pid}.json"
                if jp.is_file():
                    try:
                        obj = json.loads(jp.read_text(encoding="utf-8"))
                        if isinstance(obj.get("program"), list) and obj.get("valid", True):
                            sub_tw_b_map[pid] = json.dumps(obj["program"], separators=(",", ":"))
                    except Exception:
                        pass
        write_csv_atomic(tw_b_csv, sub_ids, sub_tw_b_map)
        sub_tw_b_sum = stage_ops_summary(sub_ids, sub_tw_b_map, init_map)
        print(
            f"[sub{sub_k}] Stage 3B DONE rc={tw_b_res['rc']} elapsed={tw_b_res['elapsed_sec']}s "
            f"present={sub_tw_b_sum['present']}/{len(sub_ids)} wins={sub_tw_b_sum['strict_wins_vs_init']} "
            f"mono_delta={sub_tw_b_sum['monotone_delta_vs_init']}",
            flush=True,
        )

        # Merge into shard-level maps & write rolling checkpoint
        shard_cold_map.update(sub_cold_map)
        shard_bm_map.update(sub_bm_map)
        shard_tw_a_map.update(sub_tw_a_map)
        shard_tw_b_map.update(sub_tw_b_map)

        sub_rcs = [
            gpu_worker_reports[0]["stage1"]["rc"],
            gpu_worker_reports[1]["stage1"]["rc"],
            gpu_worker_reports[0]["stage2"]["rc"],
            gpu_worker_reports[1]["stage2"]["rc"],
            tw_a_res["rc"],
            tw_b_res["rc"],
        ]
        all_rcs.extend(sub_rcs)

        sub_comb_best = 0
        sub_comb_wins = 0
        sub_init_total = 0
        for pid in sub_ids:
            il = program_len(init_map[pid])
            sub_init_total += il
            cands = [il]
            for m in (sub_cold_map, sub_bm_map, sub_tw_a_map, sub_tw_b_map):
                if pid in m:
                    cands.append(program_len(m[pid]))
            bl = min(cands)
            sub_comb_best += bl
            if bl < il:
                sub_comb_wins += 1

        sub_rep = {
            "sub_index": sub_k,
            "puzzle_count": len(sub_ids),
            "gpu0_count": len(gpu_sub_ids[0]),
            "gpu1_count": len(gpu_sub_ids[1]),
            "gpu_wall_sec": sub_gpu_wall,
            "stage3a_sec": tw_a_res["elapsed_sec"],
            "stage3b_sec": tw_b_res["elapsed_sec"],
            "sub_elapsed_sec": round(time.perf_counter() - sub_t0, 2),
            "gpu_workers": gpu_worker_reports,
            "stage3a": tw_a_res,
            "stage3b": tw_b_res,
            "stage_ops": {
                "cold": sub_cold_sum,
                "bm": sub_bm_sum,
                "tw_a": sub_tw_a_sum,
                "tw_b": sub_tw_b_sum,
                "combined_monotone": {
                    "init_total_ops": sub_init_total,
                    "best_total_ops": sub_comb_best,
                    "delta_ops": sub_comb_best - sub_init_total,
                    "improved_puzzles": sub_comb_wins,
                },
            },
            "sub_rcs": sub_rcs,
        }
        sub_reports.append(sub_rep)
        (output_dir / f"sub{sub_k}_checkpoint.json").write_text(
            json.dumps(sub_rep, indent=2) + "\n", encoding="utf-8"
        )
        print(
            f"[sub{sub_k}] CHECKPOINT COMPLETE n={len(sub_ids)} init={sub_init_total} -> best={sub_comb_best} "
            f"(delta={sub_comb_best - sub_init_total}, imp={sub_comb_wins}/{len(sub_ids)}) "
            f"sub_elapsed={sub_rep['sub_elapsed_sec']}s rcs={sub_rcs}",
            flush=True,
        )

    # 6. Combine sub0 + sub1 -> final shard CSVs & merged bench JSONs
    write_csv_atomic(output_dir / "shard_cold.csv", shard_puzzle_ids, shard_cold_map)
    write_csv_atomic(output_dir / "shard_bm.csv", shard_puzzle_ids, shard_bm_map)
    write_csv_atomic(output_dir / "shard_tw_a.csv", shard_puzzle_ids, shard_tw_a_map)
    write_csv_atomic(output_dir / "shard_tw_b.csv", shard_puzzle_ids, shard_tw_b_map)

    by_pid_cold_bench = {p["id"]: p for p in all_cold_bench_puzzles}
    ordered_cold_bench = [by_pid_cold_bench[pid] for pid in shard_puzzle_ids if pid in by_pid_cold_bench]
    (output_dir / "shard_cold_bench.json").write_text(
        json.dumps(
            {"engine": "rolling_synth_v3.1", "bloom_mb": RS_BLOOM_MB, "seconds_per_puzzle": RS_SEC, "puzzles": ordered_cold_bench},
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )

    by_pid_bm_bench = {p["id"]: p for p in all_bm_bench_puzzles}
    ordered_bm_bench = [by_pid_bm_bench[pid] for pid in shard_puzzle_ids if pid in by_pid_bm_bench]
    (output_dir / "shard_bm_bench.json").write_text(
        json.dumps(
            {"engine": "bilinear_mitm_v3", "bloom_mb": BMITM_BLOOM_MB, "seconds_per_puzzle": BMITM_SEC, "puzzles": ordered_bm_bench},
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )

    # 7. Stop telemetry and write gpu_telemetry.json
    stop_tel.set()
    tel_thread.join(timeout=5.0)
    tel_summary = summarize_telemetry(tel_samples_ts, n_gpus)
    (output_dir / "gpu_telemetry.json").write_text(
        json.dumps(
            {"shard_index": shard_idx, "n_gpus": n_gpus, "interval_sec": 30, "summary": tel_summary, "samples": tel_samples_ts},
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )

    # 8. Final shard-level summary
    cold_ops_sum = stage_ops_summary(shard_puzzle_ids, shard_cold_map, init_map)
    bm_ops_sum = stage_ops_summary(shard_puzzle_ids, shard_bm_map, init_map)
    tw_a_ops_sum = stage_ops_summary(shard_puzzle_ids, shard_tw_a_map, init_map)
    tw_b_ops_sum = stage_ops_summary(shard_puzzle_ids, shard_tw_b_map, init_map)

    comb_best = 0
    comb_wins = 0
    init_total = 0
    for pid in shard_puzzle_ids:
        il = program_len(init_map[pid])
        init_total += il
        cands = [il]
        for m in (shard_cold_map, shard_bm_map, shard_tw_a_map, shard_tw_b_map):
            if pid in m:
                cands.append(program_len(m[pid]))
        bl = min(cands)
        comb_best += bl
        if bl < il:
            comb_wins += 1

    any_fail = any(rc != 0 for rc in all_rcs)
    total_sec = round(time.perf_counter() - t0, 2)

    final_stats = {
        "shard_index": shard_idx,
        "status": "completed" if not any_fail else "partial_or_error",
        "puzzle_count": len(shard_puzzle_ids),
        "n_gpus": n_gpus,
        "gpus_init": gpu_rows_init,
        "nvcc_version": nvcc_ver["stdout"].strip(),
        "gxx_version": gxx_ver["stdout"].splitlines()[0] if gxx_ver["stdout"] else "",
        "lscpu_head": "\n".join(lscpu_out["stdout"].splitlines()[:25]),
        "build_info": build_info,
        "unit_test": {"rc": test_res["rc"], "elapsed_sec": test_res["elapsed_sec"], "stdout": test_res["stdout"]},
        "gpu_wall_sec": round(total_gpu_wall_sec, 2),
        "tw_a_total_sec": round(total_tw_a_sec, 2),
        "tw_b_total_sec": round(total_tw_b_sec, 2),
        "total_elapsed_sec": total_sec,
        "sub_batches": sub_reports,
        "stage_ops": {
            "cold": cold_ops_sum,
            "bm": bm_ops_sum,
            "tw_a": tw_a_ops_sum,
            "tw_b": tw_b_ops_sum,
            "combined_monotone": {
                "init_total_ops": init_total,
                "best_total_ops": comb_best,
                "delta_ops": comb_best - init_total,
                "improved_puzzles": comb_wins,
            },
        },
        "gpu_telemetry_summary": tel_summary,
        "all_rcs": all_rcs,
    }
    (output_dir / "shard_stats.json").write_text(json.dumps(final_stats, indent=2) + "\n", encoding="utf-8")

    print(
        f"[runner] ALL DONE shard={shard_idx:02d} n={len(shard_puzzle_ids)} "
        f"init={init_total} -> combined_best={comb_best} (delta={comb_best - init_total}, imp={comb_wins}/{len(shard_puzzle_ids)}) "
        f"gpu_wall={round(total_gpu_wall_sec, 1)}s tw_a={round(total_tw_a_sec, 1)}s tw_b={round(total_tw_b_sec, 1)}s "
        f"total={total_sec}s all_rcs={all_rcs}",
        flush=True,
    )
    return 0 if not any_fail else 1


if __name__ == "__main__":
    raise SystemExit(main())
'''


def snapshot_baseline() -> dict[str, int]:
    """Snapshot submissions/cleanroom_wave8_current.csv -> runs/kaggle_rolling_synth_337/init_142397.csv (or reuse frozen snapshot)."""
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    src_csv = INIT_SNAP_CSV if INIT_SNAP_CSV.is_file() else WARMSTART_SRC
    if not src_csv.is_file():
        raise FileNotFoundError(f"Missing warm-start source: {src_csv}")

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

    total_ops = sum(lens.values())
    if len(rows) != 1000:
        raise ValueError(f"Expected 1000 rows in {src_csv}, got {len(rows)}")
    if total_ops != 142397:
        raise ValueError(f"Expected baseline 142397 ops in {src_csv}, got {total_ops}")

    if src_csv != INIT_SNAP_CSV:
        with INIT_SNAP_CSV.open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(["id", "program"])
            w.writerows(rows)
        print(f"[SNAP] Wrote {INIT_SNAP_CSV} ({len(rows)} rows, {total_ops} ops)", flush=True)
    else:
        print(f"[SNAP] Reusing frozen {INIT_SNAP_CSV} ({len(rows)} rows, {total_ops} ops)", flush=True)
    return lens


def build_balanced_shards(init_lens: dict[str, int]) -> list[dict]:
    """Select ALL 337 independent (182) + mixed (155) puzzles with max(targets).bit_length() <= 55,
    sort descending by (family=='independent', max_bits, init_len), deal round-robin into 2 shards
    (169, 168), each split round-robin into 2 GPU halves (85/84 and 84/84), and each GPU half split
    round-robin into 2 balanced checkpointed sub-batches (~42p each)."""
    meta = json.loads(SCORED_META_PATH.read_text(encoding="utf-8"))["puzzles"]

    puz_info: dict[str, tuple[int, int]] = {}
    with PUZZLES_CSV.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            pid = row["id"].strip()
            targets = json.loads(row["targets"])
            max_bits = max(int(t).bit_length() for t in targets)
            puz_info[pid] = (len(targets), max_bits)

    selected = []
    for pid, info in meta.items():
        fam = str(info["predicted_family"])
        if fam not in ("independent", "mixed"):
            continue
        n_targets, max_bits = puz_info[pid]
        if max_bits <= 55:
            selected.append({
                "id": pid,
                "family": fam,
                "max_bits": max_bits,
                "n_targets": n_targets,
                "init_len": int(init_lens[pid]),
                "ceiling_band": str(info["ceiling_band"]),
            })

    fc = Counter(x["family"] for x in selected)
    assert len(selected) == 337, f"Expected 337 <=55b independent+mixed puzzles, got {len(selected)}"
    assert fc["independent"] == 182 and fc["mixed"] == 155, f"Unexpected family counts: {dict(fc)}"

    # Sort descending by (family=='independent', max_bits, init_len), tiebreak ascending id
    selected.sort(key=lambda x: (-(1 if x["family"] == "independent" else 0), -x["max_bits"], -x["init_len"], x["id"]))

    # Deal round-robin into 2 shards: shard00 = 169, shard01 = 168
    shard_items = [selected[0::2], selected[1::2]]
    assert len(shard_items[0]) == 169 and len(shard_items[1]) == 168

    shards = []
    for si, items in enumerate(shard_items):
        # Split round-robin into 2 GPU halves
        gpu0_items = items[0::2]
        gpu1_items = items[1::2]
        # Split each GPU half round-robin into 2 checkpointed sub-batches (~42p each)
        gpu0_subs = [gpu0_items[0::2], gpu0_items[1::2]]
        gpu1_subs = [gpu1_items[0::2], gpu1_items[1::2]]

        sub_batches = []
        for sk in (0, 1):
            g0 = gpu0_subs[sk]
            g1 = gpu1_subs[sk]
            sb_items = g0 + g1
            sub_batches.append({
                "sub_index": sk,
                "puzzle_count": len(sb_items),
                "total_targets": sum(x["n_targets"] for x in sb_items),
                "init_total_ops": sum(x["init_len"] for x in sb_items),
                "families": dict(Counter(x["family"] for x in sb_items)),
                "puzzle_ids": [x["id"] for x in sb_items],
                "gpu0": [x["id"] for x in g0],
                "gpu1": [x["id"] for x in g1],
                "gpu0_init_ops": sum(x["init_len"] for x in g0),
                "gpu1_init_ops": sum(x["init_len"] for x in g1),
            })

        shards.append({
            "shard_index": si,
            "puzzle_count": len(items),
            "total_targets": sum(x["n_targets"] for x in items),
            "init_total_ops": sum(x["init_len"] for x in items),
            "families": dict(Counter(x["family"] for x in items)),
            "bit_bands": dict(Counter(
                "<=25b" if x["max_bits"] <= 25 else
                "26-35b" if x["max_bits"] <= 35 else
                "36-45b" if x["max_bits"] <= 45 else "46-55b"
                for x in items
            )),
            "ceiling_bands": dict(Counter(x["ceiling_band"] for x in items)),
            "puzzle_ids": [x["id"] for x in items],
            "gpu_halves": {
                "gpu0": [x["id"] for x in gpu0_items],
                "gpu1": [x["id"] for x in gpu1_items],
            },
            "sub_batches": sub_batches,
        })

    SHARDS_JSON.parent.mkdir(parents=True, exist_ok=True)
    SHARDS_JSON.write_text(json.dumps(shards, indent=2) + "\n", encoding="utf-8")
    return shards


def prepare_snapshot(shards: list[dict]) -> None:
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

    # 1. Clean-room cuda/rolling_synth v3.1 sources ONLY (zero .o or compiled binaries!)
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

    # 4. Warm-start snapshot + shard/GPU/sub-batch ID files + runner
    shutil.copy2(INIT_SNAP_CSV, SNAP_DIR / "warmstart/init_142397.csv")
    shutil.copy2(SHARDS_JSON, SNAP_DIR / "shards/shards_spec.json")
    for s in shards:
        si = int(s["shard_index"])
        (SNAP_DIR / f"shards/shard{si:02d}_ids.txt").write_text("\n".join(s["puzzle_ids"]) + "\n", encoding="utf-8")
        for sb in s["sub_batches"]:
            sk = int(sb["sub_index"])
            (SNAP_DIR / f"shards/shard{si:02d}_sub{sk}_ids.txt").write_text("\n".join(sb["puzzle_ids"]) + "\n", encoding="utf-8")
            (SNAP_DIR / f"shards/shard{si:02d}_gpu0_sub{sk}_ids.txt").write_text("\n".join(sb["gpu0"]) + "\n", encoding="utf-8")
            (SNAP_DIR / f"shards/shard{si:02d}_gpu1_sub{sk}_ids.txt").write_text("\n".join(sb["gpu1"]) + "\n", encoding="utf-8")

    runner_path = SNAP_DIR / "rolling_synth_337_worker_runner.py"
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
    parser.add_argument("--force-repush", action="store_true")
    parser.add_argument("--shards", default="0,1")
    parser.add_argument("--accelerator", default="NvidiaTeslaT4")
    args = parser.parse_args()

    username = get_username()
    dataset_ref = f"{username}/{DATASET_SLUG}"

    init_lens = snapshot_baseline()
    shards = build_balanced_shards(init_lens)
    for s in shards:
        sb0, sb1 = s["sub_batches"][0], s["sub_batches"][1]
        print(
            f"[SHARD {s['shard_index']:02d}] n={s['puzzle_count']} init_ops={s['init_total_ops']} "
            f"fam={s['families']} bit_bands={s['bit_bands']} "
            f"sub0={sb0['puzzle_count']}({len(sb0['gpu0'])}+{len(sb0['gpu1'])}) "
            f"sub1={sb1['puzzle_count']}({len(sb1['gpu0'])}+{len(sb1['gpu1'])})",
            flush=True,
        )

    pkg_info = None
    if not args.skip_package:
        prepare_snapshot(shards)
        staged = build_staged_dataset(
            slug=DATASET_SLUG,
            title=DATASET_TITLE,
            username=username,
            includes=["cuda", "cpp", "warmstart", "shards", "rolling_synth_337_worker_runner.py"],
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
                version_notes="Wave 12 TASK-52 clean-room Rolling-Pool GPU-Synth v3.1 (deep_rescue [-32..+32]) + Bilinear-MITM v3 + bidirectional Triwalk v5 bundle for all 337 <=55b independent+mixed puzzles (init 142,397)",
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

    push_now_indices = {int(x) for x in args.shards.split(",") if x.strip()}
    batch_gen_dir = DEFAULT_GENERATED_DIR / BATCH_ID
    batch_gen_dir.mkdir(parents=True, exist_ok=True)
    RUN_DIR.mkdir(parents=True, exist_ok=True)

    if MANIFEST_PATH.is_file():
        manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        workers_by_idx = {w["shard_index"]: w for w in manifest.get("workers", [])}
    else:
        manifest = {
            "batch_id": BATCH_ID,
            "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "mode": "gpu",
            "accelerator": args.accelerator,
            "dataset_ref": dataset_ref,
            "competition_slug": COMPETITION_SLUG,
            "split": "scored_im_le55b",
            "total_puzzles": 337,
            "init_snapshot_csv": str(INIT_SNAP_CSV),
            "init_full_1000_ops": sum(init_lens.values()),
            "num_workers": len(shards),
            "output_dir": str(RUN_DIR),
            "package": pkg_info,
            "workers": [],
        }
        workers_by_idx = {}

    if pkg_info:
        manifest["package"] = pkg_info
    manifest["accelerator"] = args.accelerator
    manifest["init_full_1000_ops"] = sum(init_lens.values())

    run_cmd = "python3 /tmp/santa_work/rolling_synth_337_worker_runner.py {shard_spec}"

    for shard in shards:
        si = int(shard["shard_index"])
        slug_tail = f"santa-2026-rolling-synth-v31-337-shard-{si:02d}"
        kernel_ref = f"{username}/{slug_tail}"
        title = slugify_title_from_slug(slug_tail)
        worker_dir = batch_gen_dir / f"worker_{si:02d}"
        worker_dir.mkdir(parents=True, exist_ok=True)

        worker_cfg = {
            "batch_id": BATCH_ID,
            "shard_index": si,
            "num_shards": len(shards),
            "split": "scored_im_le55b",
            "puzzle_ids": shard["puzzle_ids"],
            "mode": "gpu",
            "threads": 4,
            "time_budget_sec": 18000,
            "build_timeout_sec": 600,
            "competition_slug": COMPETITION_SLUG,
            "dataset_ref": dataset_ref,
            "build_cmd": "",
            "run_cmd": run_cmd,
        }
        (worker_dir / "worker.py").write_text(render_worker_script(worker_cfg), encoding="utf-8")

        meta = {
            "id": kernel_ref,
            "title": title,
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

        prev = workers_by_idx.get(si, {})
        reset_prev = args.force_repush and si in push_now_indices
        rec = {
            "shard_index": si,
            "kernel_ref": kernel_ref,
            "worker_dir": str(worker_dir),
            "accelerator": args.accelerator,
            "puzzle_count": len(shard["puzzle_ids"]),
            "total_targets": shard["total_targets"],
            "init_total_ops": shard["init_total_ops"],
            "families": shard["families"],
            "bit_bands": shard["bit_bands"],
            "puzzle_ids": shard["puzzle_ids"],
            "gpu_halves": shard["gpu_halves"],
            "sub_batches": [
                {"sub_index": sb["sub_index"], "count": sb["puzzle_count"], "gpu0_count": len(sb["gpu0"]), "gpu1_count": len(sb["gpu1"])}
                for sb in shard["sub_batches"]
            ],
            "pushed": False if reset_prev else bool(prev.get("pushed", False)),
            "completed": False if reset_prev else bool(prev.get("completed", False)),
            "failed": False if reset_prev else bool(prev.get("failed", False)),
            "push_error": prev.get("push_error"),
        }
        if prev.get("version_number") and not reset_prev:
            rec["version_number"] = prev["version_number"]

        if not args.dry_run and si in push_now_indices and not rec["pushed"] and not rec["completed"]:
            resp, push_sec, err = push_kernel_with_retry(worker_dir, args.accelerator)
            rec["push_sec"] = push_sec
            if err is not None or resp is None:
                rec["push_error"] = str(err)
                print(f"[PUSH s{si:02d}] REJECTED ({push_sec}s): {err}", flush=True)
            else:
                server_meta = verify_kernel_private_on_server(kernel_ref)
                rec["pushed"] = True
                rec["push_error"] = None
                rec["version_number"] = getattr(resp, "versionNumber", None) or server_meta["current_version_number"]
                rec["server_metadata"] = server_meta
                rec["pushed_at_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
                print(
                    f"[PUSH s{si:02d}] OK v{rec['version_number']} private={server_meta['is_private']} "
                    f"gpu={server_meta['enable_gpu']} internet={server_meta['enable_internet']} "
                    f"shape={server_meta['machine_shape']} ({push_sec}s, {rec['puzzle_count']} puzzles)",
                    flush=True,
                )

        workers_by_idx[si] = rec
        manifest["workers"] = [workers_by_idx[k] for k in sorted(workers_by_idx.keys())]
        MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    pushed_cnt = sum(1 for w in manifest["workers"] if w.get("pushed"))
    print(f"[LAUNCH SUMMARY] pushed={pushed_cnt}/{len(shards)} manifest={MANIFEST_PATH}", flush=True)
    return 0 if (args.dry_run or pushed_cnt == len(shards)) else 1


if __name__ == "__main__":
    raise SystemExit(main())
