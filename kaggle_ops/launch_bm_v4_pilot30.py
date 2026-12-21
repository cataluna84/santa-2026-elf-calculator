#!/usr/bin/env python3
"""Prepare TASK-72 BM v4 + Soft-Reg-Cap 30-puzzle causal pilot on 1 strictly PRIVATE Kaggle 2x Tesla T4 GPU kernel:
  - Frozen baseline snapshot: runs/bm_v4_pilot30/init_140277.csv (from submissions/cleanroom_wave8_current.csv)
  - Cohort (30 puzzles): 15 hardest 60b ind (12 pk48, 3 pk47) + 15 hardest 46-60b mixed
  - Remote build (nvcc -O3 -arch=sm_75, 0 warnings check): cuda/bilinear_mitm_v4, test_bilinear_mitm_v4,
    cuda/bilinear_mitm (v3 control), cpp/triwalk_v8
  - Remote GPU unit tests: ./test_bilinear_mitm_v4 (all 4 upgrades)
  - Matched Causal Control (identical 2x T4 split, identical seeds, identical init_140277.csv):
      * Control  (v3): bilinear_mitm v3 (--warm-only, 35s/p, 8192 MiB Bloom) -> triwalk_v8 (20s/p, 4 CPUs)
      * Treatment(v4): bilinear_mitm_v4 (--warm-only, 35s/p, 9216 MiB Bloom) -> triwalk_v8 (20s/p, 4 CPUs)
  - Expected wall time: ~25-27 min (<= 0.5h GPU quota, safely under 0.7h cap).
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

DATASET_SLUG = "santa-2026-bm-v4-pilot30"
DATASET_TITLE = "Santa 2026 BM v4 Pilot30 Bundle"
BATCH_ID = "bm_v4_pilot30"
KERNEL_SLUG = "santa-2026-bm-v4-pilot30-run"

RUN_DIR = WORKSPACE_ROOT / "runs/bm_v4_pilot30"
INIT_SNAP_CSV = RUN_DIR / "init_140277.csv"
COHORT_JSON = RUN_DIR / "cohort30.json"
MANIFEST_PATH = RUN_DIR / "batch_manifest.json"

SNAP_DIR = WORKSPACE_ROOT / "kaggle_ops/staging/bm_v4_pilot30_snapshot"
WARMSTART_SRC = WORKSPACE_ROOT / "submissions/cleanroom_wave8_current.csv"
PUZZLES_CSV = WORKSPACE_ROOT / "data/puzzles.csv"
SCORED_META_PATH = WORKSPACE_ROOT / "benchmarks/scored_metadata.json"

WORKER_RUNNER_SRC = r'''#!/usr/bin/env python3
"""Private Kaggle 2x Tesla T4 GPU worker runner for TASK-72 BM v4 Pilot30:
  0. Parallel compile: bilinear_mitm_v4 (+ test_bilinear_mitm_v4), bilinear_mitm v3, triwalk_v8
  1. Run ./test_bilinear_mitm_v4 on GPU 0 (must pass 100%)
  2. Control Arm (v3): bilinear_mitm v3 (--warm-only, 35s/p, 8192MiB) across 2x T4 parallel
  3. Treatment Arm (v4): bilinear_mitm_v4 (--warm-only, 35s/p, 9216MiB) across 2x T4 parallel
  4. Matched Post-Pass: triwalk_v8 (20s/p, 4 CPUs) on Control (min(init,v3)) and Treatment (min(init,v4))
  5. Strict monotone CSVs + full per-upgrade attribution JSON + GPU telemetry JSON.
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

BM_SEC = 35
V3_BLOOM_MB = 8192
V4_BLOOM_MB = 9216
BM_K7_MODE = "fast"
BM_GPU_SEEDS = {0: 72001, 1: 72051}

TW_SEC = 20
TW_THREADS = 4
TW_SEED = 72501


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


def run_capture(cmd, cwd=None, timeout=600, env=None):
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


def build_all_binaries(work_dir: Path, build_dir: Path, puzzles_csv: Path, output_dir: Path) -> dict:
    if build_dir.exists():
        shutil.rmtree(build_dir)
    build_dir.mkdir(parents=True, exist_ok=True)
    shutil.copytree(work_dir / "cuda", build_dir / "cuda")
    shutil.copytree(work_dir / "cpp", build_dir / "cpp")

    data_dir = build_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    os.symlink(str(puzzles_csv), str(data_dir / "puzzles.csv"))

    results = {}

    def build_bm_v4():
        d = build_dir / "cuda" / "bilinear_mitm_v4"
        attempts = []
        r1 = run_capture(["make", "-C", str(d), "CUDA_ARCH=sm_75", "-j2", "bilinear_mitm_v4", "test_bilinear_mitm_v4"], cwd=build_dir, timeout=600)
        attempts.append({
            "attempt": "make_cpp20_sm75",
            "rc": r1["rc"],
            "elapsed_sec": r1["elapsed_sec"],
            "warning_count": count_compiler_warnings(r1["stderr"]),
            "stderr_tail": r1["stderr"][-4000:],
        })
        (output_dir / "build_bm_v4.log").write_text(r1["stdout"] + "\n--- STDERR ---\n" + r1["stderr"], encoding="utf-8")
        if r1["rc"] != 0 or not (d / "bilinear_mitm_v4").is_file() or not (d / "test_bilinear_mitm_v4").is_file():
            run_capture(["make", "-C", str(d), "clean"], cwd=build_dir, timeout=60)
            r2 = run_capture(
                ["make", "-C", str(d), "CUDA_ARCH=sm_75", "NVCC_FLAGS=-O3 -std=c++17 -arch=sm_75 -Xcompiler -Wall,-Wextra", "-j2", "bilinear_mitm_v4", "test_bilinear_mitm_v4"],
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
        b_bin = d / "bilinear_mitm_v4"
        t_bin = d / "test_bilinear_mitm_v4"
        results["bilinear_mitm_v4"] = {
            "ok": b_bin.is_file() and t_bin.is_file(),
            "binary": str(b_bin) if b_bin.is_file() else None,
            "test_binary": str(t_bin) if t_bin.is_file() else None,
            "warning_count": attempts[-1]["warning_count"],
            "attempts": attempts,
        }

    def build_bm_v3():
        d = build_dir / "cuda" / "bilinear_mitm"
        attempts = []
        r1 = run_capture(["make", "-C", str(d), "CUDA_ARCH=sm_75", "-j2", "bilinear_mitm"], cwd=build_dir, timeout=600)
        attempts.append({"attempt": "make_cpp20_sm75", "rc": r1["rc"], "elapsed_sec": r1["elapsed_sec"], "stderr_tail": r1["stderr"][-2500:]})
        if r1["rc"] != 0 or not (d / "bilinear_mitm").is_file():
            run_capture(["make", "-C", str(d), "clean"], cwd=build_dir, timeout=60)
            r2 = run_capture(
                ["make", "-C", str(d), "CUDA_ARCH=sm_75", "NVCC_FLAGS=-O3 -std=c++17 -arch=sm_75 -Xcompiler -Wall,-Wextra", "-j2", "bilinear_mitm"],
                cwd=build_dir, timeout=600,
            )
            attempts.append({"attempt": "make_nvcc_cpp17_sm75", "rc": r2["rc"], "elapsed_sec": r2["elapsed_sec"], "stderr_tail": r2["stderr"][-2500:]})
        b_bin = d / "bilinear_mitm"
        results["bilinear_mitm_v3"] = {"ok": b_bin.is_file(), "binary": str(b_bin) if b_bin.is_file() else None, "attempts": attempts}

    def build_tw8():
        tw_bin = build_dir / "triwalk_v8"
        attempts = []
        cmd1 = [
            "g++", "-O3", "-std=c++20", "-march=native", "-fopenmp", "-pthread",
            "-Wall", "-Wextra", "-Wpedantic",
            f"-I{build_dir / 'cpp' / 'include'}",
            f"-I{build_dir / 'cpp' / 'scheduler'}",
            str(build_dir / "cpp" / "triwalk_v8" / "triwalk_cli.cpp"),
            "-o", str(tw_bin),
        ]
        r1 = run_capture(cmd1, cwd=build_dir, timeout=600)
        attempts.append({"attempt": "g++_native_openmp", "rc": r1["rc"], "elapsed_sec": r1["elapsed_sec"], "stderr_tail": r1["stderr"][-2500:]})
        if r1["rc"] != 0 or not tw_bin.is_file():
            cmd2 = [
                "g++", "-O3", "-std=c++20", "-fopenmp", "-pthread",
                "-Wall", "-Wextra", "-Wpedantic",
                f"-I{build_dir / 'cpp' / 'include'}",
                f"-I{build_dir / 'cpp' / 'scheduler'}",
                str(build_dir / "cpp" / "triwalk_v8" / "triwalk_cli.cpp"),
                "-o", str(tw_bin),
            ]
            r2 = run_capture(cmd2, cwd=build_dir, timeout=600)
            attempts.append({"attempt": "g++_generic_openmp", "rc": r2["rc"], "elapsed_sec": r2["elapsed_sec"], "stderr_tail": r2["stderr"][-2500:]})
        results["triwalk_v8"] = {"ok": tw_bin.is_file(), "binary": str(tw_bin) if tw_bin.is_file() else None, "attempts": attempts}

    t1 = threading.Thread(target=build_bm_v4)
    t2 = threading.Thread(target=build_bm_v3)
    t3 = threading.Thread(target=build_tw8)
    t1.start(); t2.start(); t3.start()
    t1.join(); t2.join(); t3.join()

    results["all_ok"] = bool(
        results.get("bilinear_mitm_v4", {}).get("ok")
        and results.get("bilinear_mitm_v3", {}).get("ok")
        and results.get("triwalk_v8", {}).get("ok")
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


def run_gpu_arm(
    arm_name: str,
    binary: str,
    bloom_mb: int,
    gpu_halves: list,
    all_puzzle_ids: list,
    puzzles_csv: Path,
    init_csv: Path,
    init_map: dict,
    build_dir: Path,
    run_tmp: Path,
    output_dir: Path,
    n_gpus: int,
    deadline: float,
) -> dict:
    worker_reports = {}
    bench_summaries = {}

    def run_one_gpu(g_idx: int):
        ids_g = gpu_halves[g_idx]
        cuda_dev = str(g_idx if n_gpus >= 2 else 0)
        w_env = os.environ.copy()
        w_env["CUDA_VISIBLE_DEVICES"] = cuda_dev

        seed = BM_GPU_SEEDS[g_idx]
        ids_file = run_tmp / f"{arm_name}_gpu{g_idx}_ids.txt"
        ids_file.write_text("\n".join(ids_g) + "\n", encoding="utf-8")

        out_csv = output_dir / f"{arm_name}_gpu{g_idx}.csv"
        out_bench = output_dir / f"{arm_name}_gpu{g_idx}_bench.json"
        out_dir = run_tmp / f"{arm_name}_gpu{g_idx}_jsons"
        out_log = output_dir / f"{arm_name}_gpu{g_idx}.log"

        cmd = [
            binary,
            "--puzzles", str(puzzles_csv),
            "--warm-start", str(init_csv),
            "--ids", str(ids_file),
            "--out-dir", str(out_dir),
            "--out-csv", str(out_csv),
            "--bench-json", str(out_bench),
            "--warm-only",
            "--cold-restarts", "0",
            "--seconds-per-puzzle", str(BM_SEC),
            "--bloom-mb", str(bloom_mb),
            "--gpus", "1",
            "--gpu", "0",
            "--k7-mode", BM_K7_MODE,
            "--seed", str(seed),
        ]
        print(
            f"[{arm_name} gpu{g_idx}] Starting n={len(ids_g)} {BM_SEC}s/p bloom={bloom_mb}MiB "
            f"CUDA_VISIBLE_DEVICES={cuda_dev} seed={seed}",
            flush=True,
        )
        rem = max(300, int(deadline - time.perf_counter() - 400))
        res = run_logged_proc(cmd, out_log, build_dir, timeout_sec=rem, env=w_env)

        g_map = load_csv_map(out_csv)
        for pid in ids_g:
            if pid not in g_map:
                jp = out_dir / f"{pid}.json"
                if jp.is_file():
                    try:
                        obj = json.loads(jp.read_text(encoding="utf-8"))
                        if isinstance(obj.get("program"), list):
                            g_map[pid] = json.dumps(obj["program"], separators=(",", ":"))
                    except Exception:
                        pass
            if pid not in g_map or program_len(g_map[pid]) > program_len(init_map[pid]):
                g_map[pid] = init_map[pid]
        write_csv_atomic(out_csv, ids_g, g_map)

        b_obj = {}
        if out_bench.is_file():
            try:
                b_obj = json.loads(out_bench.read_text(encoding="utf-8"))
            except Exception:
                b_obj = {}
        bench_summaries[g_idx] = b_obj

        g_sum = stage_ops_summary(ids_g, g_map, init_map)
        print(
            f"[{arm_name} gpu{g_idx}] DONE rc={res['rc']} elapsed={res['elapsed_sec']}s "
            f"wins={g_sum['strict_wins_vs_init']}/{len(ids_g)} delta={g_sum['monotone_delta_vs_init']}",
            flush=True,
        )
        worker_reports[g_idx] = {
            "gpu_index": g_idx,
            "cuda_visible_devices": cuda_dev,
            "puzzle_count": len(ids_g),
            "seed": seed,
            "proc": res,
            "ops": g_sum,
            "rc": res["rc"],
        }

    t0 = time.perf_counter()
    if n_gpus >= 2:
        th0 = threading.Thread(target=run_one_gpu, args=(0,))
        th1 = threading.Thread(target=run_one_gpu, args=(1,))
        th0.start(); th1.start()
        th0.join(); th1.join()
    else:
        run_one_gpu(0)
        run_one_gpu(1)
    wall_sec = round(time.perf_counter() - t0, 2)

    arm_map = {}
    all_bench_puzzles = []
    for g_idx in (0, 1):
        arm_map.update(load_csv_map(output_dir / f"{arm_name}_gpu{g_idx}.csv"))
        all_bench_puzzles.extend(bench_summaries.get(g_idx, {}).get("puzzles", []))

    for pid in all_puzzle_ids:
        if pid not in arm_map or program_len(arm_map[pid]) > program_len(init_map[pid]):
            arm_map[pid] = init_map[pid]

    arm_csv = output_dir / f"{arm_name}.csv"
    write_csv_atomic(arm_csv, all_puzzle_ids, arm_map)

    by_pid = {p["id"]: p for p in all_bench_puzzles if isinstance(p, dict) and "id" in p}
    ordered_bench = [by_pid[pid] for pid in all_puzzle_ids if pid in by_pid]
    combined_bench = {
        "arm": arm_name,
        "seconds_per_puzzle": BM_SEC,
        "bloom_mb": bloom_mb,
        "wall_sec": wall_sec,
        "gpu0_summary": bench_summaries.get(0, {}).get("summary", {}),
        "gpu1_summary": bench_summaries.get(1, {}).get("summary", {}),
        "gpu0_device": bench_summaries.get(0, {}).get("gpu", {}),
        "gpu1_device": bench_summaries.get(1, {}).get("gpu", {}),
        "puzzles": ordered_bench,
    }
    (output_dir / f"{arm_name}_bench.json").write_text(json.dumps(combined_bench, indent=2) + "\n", encoding="utf-8")

    arm_sum = stage_ops_summary(all_puzzle_ids, arm_map, init_map)
    print(
        f"[{arm_name}] COMBINED DONE ({wall_sec}s wall): init={arm_sum['init_total_ops']} -> "
        f"{arm_sum['stage_raw_total_ops']} (delta={arm_sum['monotone_delta_vs_init']}, "
        f"wins={arm_sum['strict_wins_vs_init']}/{len(all_puzzle_ids)})",
        flush=True,
    )
    return {
        "arm": arm_name,
        "csv": arm_csv,
        "map": arm_map,
        "wall_sec": wall_sec,
        "ops": arm_sum,
        "workers": worker_reports,
        "rc": 0 if all(worker_reports[g]["rc"] == 0 for g in (0, 1)) else 1,
    }


def run_tw8_arm(
    arm_name: str,
    tw_bin: str,
    all_puzzle_ids: list,
    puzzles_csv: Path,
    init_csv: Path,
    init_map: dict,
    bm_csv: Path,
    bm_map: dict,
    build_dir: Path,
    run_tmp: Path,
    output_dir: Path,
    deadline: float,
) -> dict:
    s2_init = {}
    for pid in all_puzzle_ids:
        if pid in bm_map and program_len(bm_map[pid]) <= program_len(init_map[pid]):
            s2_init[pid] = bm_map[pid]
        else:
            s2_init[pid] = init_map[pid]
    s2_init_csv = run_tmp / f"{arm_name}_tw8_init.csv"
    write_csv_atomic(s2_init_csv, all_puzzle_ids, s2_init)

    ids_file = run_tmp / f"{arm_name}_tw8_ids.txt"
    ids_file.write_text("\n".join(all_puzzle_ids) + "\n", encoding="utf-8")

    out_csv = output_dir / f"{arm_name}_tw8.csv"
    out_dir = run_tmp / f"{arm_name}_tw8_jsons"
    out_log = output_dir / f"{arm_name}_tw8.log"

    pool_csvs = f"{init_csv},{bm_csv}"
    cmd = [
        tw_bin,
        "--puzzles", str(puzzles_csv),
        "--init", str(s2_init_csv),
        "--pool-csvs", pool_csvs,
        "--ids", str(ids_file),
        "--seconds-per-puzzle", str(TW_SEC),
        "--threads", str(TW_THREADS),
        "--seed", str(TW_SEED),
        "--out-dir", str(out_dir),
        "--out-csv", str(out_csv),
        "--no-internal-lll",
        "--no-midtree-rr",
        "--no-mitm3",
    ]
    rem = max(180, int(deadline - time.perf_counter()))
    print(f"[{arm_name}_tw8] Starting n={len(all_puzzle_ids)} {TW_SEC}s/p threads={TW_THREADS} seed={TW_SEED} rem={rem}s", flush=True)
    res = run_logged_proc(cmd, out_log, build_dir, timeout_sec=rem)

    tw_map = load_csv_map(out_csv)
    for pid in all_puzzle_ids:
        if pid not in tw_map:
            jp = out_dir / f"{pid}.json"
            if jp.is_file():
                try:
                    obj = json.loads(jp.read_text(encoding="utf-8"))
                    if isinstance(obj.get("program"), list):
                        tw_map[pid] = json.dumps(obj["program"], separators=(",", ":"))
                except Exception:
                    pass
        if pid not in tw_map or program_len(tw_map[pid]) > program_len(s2_init[pid]):
            tw_map[pid] = s2_init[pid]
    write_csv_atomic(out_csv, all_puzzle_ids, tw_map)

    vs_init = stage_ops_summary(all_puzzle_ids, tw_map, init_map)
    vs_bm = stage_ops_summary(all_puzzle_ids, tw_map, bm_map)
    print(
        f"[{arm_name}_tw8] DONE rc={res['rc']} elapsed={res['elapsed_sec']}s "
        f"delta_vs_init={vs_init['monotone_delta_vs_init']} extra_vs_bm={vs_bm['monotone_delta_vs_init']} "
        f"tw8_wins={vs_bm['strict_wins_vs_init']}",
        flush=True,
    )
    return {
        "arm": f"{arm_name}_tw8",
        "csv": out_csv,
        "map": tw_map,
        "proc": res,
        "ops_vs_init": vs_init,
        "ops_vs_bm": vs_bm,
        "rc": res["rc"],
    }


def main() -> int:
    t0 = time.perf_counter()
    if len(sys.argv) < 2:
        print("Usage: bm_v4_pilot30_worker_runner.py <shard_spec.json>", file=sys.stderr)
        return 2

    spec = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    all_puzzle_ids = list(spec["puzzle_ids"])
    puzzles_csv = Path(spec["puzzles_csv"])
    work_dir = Path(spec["work_dir"])
    output_dir = Path(spec["output_dir"])
    outer_budget = int(spec.get("time_budget_sec", 3000))
    deadline = t0 + max(1200, outer_budget - 120)

    cohort = json.loads((work_dir / "shards" / "cohort30.json").read_text(encoding="utf-8"))
    gpu_halves = [list(cohort["gpu0_ids"]), list(cohort["gpu1_ids"])]
    assert set(gpu_halves[0]) | set(gpu_halves[1]) == set(all_puzzle_ids)

    init_csv = work_dir / "warmstart" / "init_140277.csv"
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
        f"[runner] TASK-72 bm_v4_pilot30: n={len(all_puzzle_ids)} "
        f"(gpu0={len(gpu_halves[0])}, gpu1={len(gpu_halves[1])}) n_gpus={n_gpus}",
        flush=True,
    )
    print(f"[runner] nvcc: {nvcc_ver['stdout'].strip()}", flush=True)
    print(f"[runner] g++: {gxx_ver['stdout'].splitlines()[0] if gxx_ver['stdout'] else ''}", flush=True)
    if n_gpus < 1:
        raise RuntimeError("No CUDA GPUs detected!")

    # 2. Remote parallel build: BM v4 (+ unit tests), BM v3 (control), triwalk_v8
    build_dir = Path("/tmp/build_bm_v4_pilot30")
    print("[runner] Compiling bilinear_mitm_v4 (+ unit tests), bilinear_mitm v3, and triwalk_v8 in parallel...", flush=True)
    build_info = build_all_binaries(work_dir, build_dir, puzzles_csv, output_dir)
    if not build_info["all_ok"]:
        err_stats = {
            "status": "build_failed",
            "n_gpus": n_gpus,
            "gpus_init": gpu_rows_init,
            "build_info": build_info,
            "elapsed_sec": round(time.perf_counter() - t0, 2),
        }
        (output_dir / "pilot30_stats.json").write_text(json.dumps(err_stats, indent=2) + "\n", encoding="utf-8")
        print("[runner] BUILD FAILED!", json.dumps(build_info, indent=2), file=sys.stderr, flush=True)
        return 1
    print(
        f"[runner] Builds OK: bm_v4={build_info['bilinear_mitm_v4']['attempts'][-1]['elapsed_sec']}s "
        f"(warnings={build_info['bilinear_mitm_v4']['warning_count']}), "
        f"bm_v3={build_info['bilinear_mitm_v3']['attempts'][-1]['elapsed_sec']}s, "
        f"tw8={build_info['triwalk_v8']['attempts'][-1]['elapsed_sec']}s",
        flush=True,
    )

    # 3. Run GPU unit tests (test_bilinear_mitm_v4) on GPU 0
    test_env = os.environ.copy()
    test_env["CUDA_VISIBLE_DEVICES"] = "0"
    print("[runner] Running ./test_bilinear_mitm_v4 on GPU 0...", flush=True)
    test_res = run_logged_proc(
        [build_info["bilinear_mitm_v4"]["test_binary"]],
        output_dir / "test_bilinear_mitm_v4.log",
        build_dir,
        timeout_sec=300,
        env=test_env,
    )
    print(test_res["log_tail"], flush=True)
    if test_res["rc"] != 0:
        err_stats = {
            "status": "unit_tests_failed",
            "n_gpus": n_gpus,
            "build_info": build_info,
            "unit_tests": test_res,
            "elapsed_sec": round(time.perf_counter() - t0, 2),
        }
        (output_dir / "pilot30_stats.json").write_text(json.dumps(err_stats, indent=2) + "\n", encoding="utf-8")
        print(f"[runner] UNIT TESTS FAILED rc={test_res['rc']}", file=sys.stderr, flush=True)
        return 1

    # 4. Background nvidia-smi telemetry sampler every 15s
    stop_tel = threading.Event()
    current_phase = {"name": "arm_control_v3_2xt4"}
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
            if stop_tel.wait(15.0):
                break

    tel_thread = threading.Thread(target=telemetry_loop, daemon=True)
    tel_thread.start()

    run_tmp = Path("/tmp/run_tmp_bm_v4_pilot30")
    if run_tmp.exists():
        shutil.rmtree(run_tmp)
    run_tmp.mkdir(parents=True, exist_ok=True)

    # 5. Control Arm (v3) on 2x T4 parallel
    ctrl_gpu = run_gpu_arm(
        arm_name="ctrl_v3",
        binary=build_info["bilinear_mitm_v3"]["binary"],
        bloom_mb=V3_BLOOM_MB,
        gpu_halves=gpu_halves,
        all_puzzle_ids=all_puzzle_ids,
        puzzles_csv=puzzles_csv,
        init_csv=init_csv,
        init_map=init_map,
        build_dir=build_dir,
        run_tmp=run_tmp,
        output_dir=output_dir,
        n_gpus=n_gpus,
        deadline=deadline,
    )

    # 6. Treatment Arm (v4) on 2x T4 parallel
    current_phase["name"] = "arm_treatment_v4_2xt4"
    treat_gpu = run_gpu_arm(
        arm_name="treat_v4",
        binary=build_info["bilinear_mitm_v4"]["binary"],
        bloom_mb=V4_BLOOM_MB,
        gpu_halves=gpu_halves,
        all_puzzle_ids=all_puzzle_ids,
        puzzles_csv=puzzles_csv,
        init_csv=init_csv,
        init_map=init_map,
        build_dir=build_dir,
        run_tmp=run_tmp,
        output_dir=output_dir,
        n_gpus=n_gpus,
        deadline=deadline,
    )

    # 7. Matched triwalk_v8 post-pass (20s/p, 4 CPUs) on Control then Treatment
    current_phase["name"] = "arm_control_tw8_4cpu"
    ctrl_tw8 = run_tw8_arm(
        arm_name="ctrl_v3",
        tw_bin=build_info["triwalk_v8"]["binary"],
        all_puzzle_ids=all_puzzle_ids,
        puzzles_csv=puzzles_csv,
        init_csv=init_csv,
        init_map=init_map,
        bm_csv=ctrl_gpu["csv"],
        bm_map=ctrl_gpu["map"],
        build_dir=build_dir,
        run_tmp=run_tmp,
        output_dir=output_dir,
        deadline=deadline,
    )

    current_phase["name"] = "arm_treatment_tw8_4cpu"
    treat_tw8 = run_tw8_arm(
        arm_name="treat_v4",
        tw_bin=build_info["triwalk_v8"]["binary"],
        all_puzzle_ids=all_puzzle_ids,
        puzzles_csv=puzzles_csv,
        init_csv=init_csv,
        init_map=init_map,
        bm_csv=treat_gpu["csv"],
        bm_map=treat_gpu["map"],
        build_dir=build_dir,
        run_tmp=run_tmp,
        output_dir=output_dir,
        deadline=deadline,
    )

    stop_tel.set()
    tel_thread.join(timeout=5.0)
    tel_summary = summarize_telemetry(tel_samples_ts, n_gpus)
    (output_dir / "pilot30_gpu_telemetry.json").write_text(
        json.dumps({"n_gpus": n_gpus, "interval_sec": 15, "summary": tel_summary, "samples": tel_samples_ts}, indent=2) + "\n",
        encoding="utf-8",
    )

    # 8. Build strict monotone per-arm and combined best CSVs
    ctrl_best = {}
    treat_best = {}
    overall_best = {}
    per_puzzle = []
    for pid in all_puzzle_ids:
        i_p = init_map[pid]
        c_bm = ctrl_gpu["map"][pid]
        c_tw = ctrl_tw8["map"][pid]
        t_bm = treat_gpu["map"][pid]
        t_tw = treat_tw8["map"][pid]

        il = program_len(i_p)
        c_bml = program_len(c_bm)
        c_twl = program_len(c_tw)
        t_bml = program_len(t_bm)
        t_twl = program_len(t_tw)

        cb_cands = sorted([(c_twl, 0, c_tw), (c_bml, 1, c_bm), (il, 2, i_p)], key=lambda x: (x[0], x[1]))
        tb_cands = sorted([(t_twl, 0, t_tw), (t_bml, 1, t_bm), (il, 2, i_p)], key=lambda x: (x[0], x[1]))
        ob_cands = sorted(
            [(t_twl, 0, "v4_tw8", t_tw), (t_bml, 1, "v4", t_bm), (c_twl, 2, "v3_tw8", c_tw), (c_bml, 3, "v3", c_bm), (il, 4, "init", i_p)],
            key=lambda x: (x[0], x[1]),
        )
        ctrl_best[pid] = cb_cands[0][2]
        treat_best[pid] = tb_cands[0][2]
        overall_best[pid] = ob_cands[0][3]
        per_puzzle.append({
            "id": pid,
            "init": il,
            "v3": c_bml,
            "v3_tw8": c_twl,
            "ctrl_best": cb_cands[0][0],
            "v4": t_bml,
            "v4_tw8": t_twl,
            "treat_best": tb_cands[0][0],
            "overall_best": ob_cands[0][0],
            "v4_vs_v3_raw": t_bml - c_bml,
            "v4_vs_v3_post_tw8": tb_cands[0][0] - cb_cands[0][0],
        })

    write_csv_atomic(output_dir / "ctrl_best.csv", all_puzzle_ids, ctrl_best)
    write_csv_atomic(output_dir / "treat_best.csv", all_puzzle_ids, treat_best)
    write_csv_atomic(output_dir / "pilot30_best.csv", all_puzzle_ids, overall_best)

    all_rcs = [ctrl_gpu["rc"], treat_gpu["rc"], ctrl_tw8["rc"], treat_tw8["rc"]]
    any_fail = any(rc != 0 for rc in all_rcs)
    total_sec = round(time.perf_counter() - t0, 2)

    stats = {
        "status": "completed" if not any_fail else "partial_or_error",
        "puzzle_count": len(all_puzzle_ids),
        "n_gpus": n_gpus,
        "gpus_init": gpu_rows_init,
        "nvcc_version": nvcc_ver["stdout"].strip(),
        "gxx_version": gxx_ver["stdout"].splitlines()[0] if gxx_ver["stdout"] else "",
        "build_info": build_info,
        "unit_tests": test_res,
        "wall_sec": {
            "ctrl_v3_gpu": ctrl_gpu["wall_sec"],
            "treat_v4_gpu": treat_gpu["wall_sec"],
            "ctrl_tw8": ctrl_tw8["proc"]["elapsed_sec"],
            "treat_tw8": treat_tw8["proc"]["elapsed_sec"],
            "total": total_sec,
        },
        "ops_summary": {
            "ctrl_v3": ctrl_gpu["ops"],
            "ctrl_v3_tw8": ctrl_tw8["ops_vs_init"],
            "treat_v4": treat_gpu["ops"],
            "treat_v4_tw8": treat_tw8["ops_vs_init"],
        },
        "per_puzzle": per_puzzle,
        "gpu_telemetry_summary": tel_summary,
        "all_rcs": all_rcs,
    }
    (output_dir / "pilot30_stats.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")

    print(
        f"[runner] PILOT30 ALL DONE total={total_sec}s "
        f"v3_delta={ctrl_gpu['ops']['monotone_delta_vs_init']} "
        f"v3+tw8_delta={ctrl_tw8['ops_vs_init']['monotone_delta_vs_init']} | "
        f"v4_delta={treat_gpu['ops']['monotone_delta_vs_init']} "
        f"v4+tw8_delta={treat_tw8['ops_vs_init']['monotone_delta_vs_init']} "
        f"rcs={all_rcs}",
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
    tot = sum(lens.values())
    if tot != 140277:
        raise ValueError(f"Expected frozen baseline 140277 ops, got {tot}")
    if not INIT_SNAP_CSV.is_file():
        with INIT_SNAP_CSV.open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(["id", "program"])
            w.writerows(rows)
    print(f"[SNAP] Verified {INIT_SNAP_CSV} ({len(rows)} rows, {tot} ops)", flush=True)
    return progs, lens


def build_cohort30(init_progs: dict[str, str]) -> dict:
    meta = json.loads(SCORED_META_PATH.read_text(encoding="utf-8"))["puzzles"]
    puzzles = load_puzzles(PUZZLES_CSV)

    ind_60 = []
    mix_46_60 = []
    for pid, pz in puzzles.items():
        fam = meta[pid].get("predicted_family", "unknown")
        bits = [int(t).bit_length() for t in pz.targets]
        mb = max(bits)
        if not ((fam == "independent" and mb >= 58) or (fam == "mixed" and 46 <= mb <= 60)):
            continue
        ins = json.loads(init_progs[pid])
        vr = verify_program(pz, ins, compute_diagnostics=True)
        assert vr.valid, f"Invalid baseline {pid}: {vr.error}"
        rec = {
            "id": pid,
            "family": fam,
            "cohort_bucket": "60b_ind" if fam == "independent" else "46_60b_mixed",
            "n_targets": len(pz.targets),
            "min_bits": min(bits),
            "max_bits": mb,
            "ceiling_band": meta[pid].get("ceiling_band", "unknown"),
            "init_ops": len(ins),
            "init_peak": int(vr.peak_live_regs),
        }
        if fam == "independent":
            ind_60.append(rec)
        else:
            mix_46_60.append(rec)

    # 15 hardest 60b ind (highest ops, peak desc -> 12 pk48 + 3 pk47, ops 302..314)
    ind_60.sort(key=lambda r: (-r["init_ops"], -r["init_peak"], r["id"]))
    sel_ind = ind_60[:15]

    # 15 hardest 46-60b mixed (highest ops, peak desc -> ops 244..260)
    mix_46_60.sort(key=lambda r: (-r["init_ops"], -r["init_peak"], r["id"]))
    sel_mix = mix_46_60[:15]

    selected = sel_ind + sel_mix
    assert len(selected) == 30

    # Stratified snake-draft split onto GPU 0 (15 puzzles) and GPU 1 (15 puzzles)
    gpu0, gpu1 = [], []
    for bucket in (sel_ind, sel_mix):
        for i, rec in enumerate(bucket):
            blk, pos = divmod(i, 2)
            slot = pos if (blk % 2 == 0) else (1 - pos)
            if slot == 0:
                gpu0.append(rec["id"])
            else:
                gpu1.append(rec["id"])
    # Ensure exact 15/15 split
    if len(gpu0) > 15:
        gpu1.append(gpu0.pop())
    elif len(gpu1) > 15:
        gpu0.append(gpu1.pop())
    assert len(gpu0) == 15 and len(gpu1) == 15

    all_ids = [r["id"] for r in selected]
    spec = {
        "total_puzzles": 30,
        "init_total_ops": sum(r["init_ops"] for r in selected),
        "ind60_count": len(sel_ind),
        "ind60_ops": sum(r["init_ops"] for r in sel_ind),
        "ind60_peaks": dict(Counter(r["init_peak"] for r in sel_ind)),
        "mix46_60_count": len(sel_mix),
        "mix46_60_ops": sum(r["init_ops"] for r in sel_mix),
        "mix46_60_peaks": dict(Counter(r["init_peak"] for r in sel_mix)),
        "all_ids": all_ids,
        "gpu0_ids": gpu0,
        "gpu1_ids": gpu1,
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
        "cuda/bilinear_mitm_v4",
        "cuda/bilinear_mitm",
        "cpp/include",
        "cpp/scheduler",
        "cpp/triwalk_v8",
        "warmstart",
        "shards",
    ):
        (SNAP_DIR / rel).mkdir(parents=True, exist_ok=True)

    # 1. Clean-room cuda/bilinear_mitm_v4 sources + unit tests ONLY
    v4_files = (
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
    for fname in v4_files:
        src = WORKSPACE_ROOT / "cuda/bilinear_mitm_v4" / fname
        if not src.is_file():
            raise FileNotFoundError(f"Missing bilinear_mitm_v4 source: {src}")
        shutil.copy2(src, SNAP_DIR / "cuda/bilinear_mitm_v4" / fname)

    # 2. Clean-room cuda/bilinear_mitm v3 sources (control arm)
    v3_files = (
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
    for fname in v3_files:
        src = WORKSPACE_ROOT / "cuda/bilinear_mitm" / fname
        if not src.is_file():
            raise FileNotFoundError(f"Missing bilinear_mitm v3 source: {src}")
        shutil.copy2(src, SNAP_DIR / "cuda/bilinear_mitm" / fname)

    # 3. Shared headers + cpp/triwalk_v8 sources ONLY
    shutil.copy2(WORKSPACE_ROOT / "cpp/include/verifier.hpp", SNAP_DIR / "cpp/include/verifier.hpp")
    shutil.copy2(WORKSPACE_ROOT / "cpp/scheduler/reg_sched.hpp", SNAP_DIR / "cpp/scheduler/reg_sched.hpp")
    shutil.copy2(WORKSPACE_ROOT / "cpp/scheduler/Makefile", SNAP_DIR / "cpp/scheduler/Makefile")

    tw8_files = (
        "Makefile", "io.hpp", "value_set.hpp", "factor_collapse.hpp", "cross_merge.hpp",
        "rebuilder.hpp", "hub_insert.hpp", "memetic_cross.hpp", "seeder.hpp",
        "mitm3_local.hpp", "internal_lll_hub.hpp", "midtree_rr.hpp",
        "exact_d2_bilin.hpp", "exact_d2_v8.hpp", "engine.hpp", "triwalk_cli.cpp",
    )
    for fname in tw8_files:
        src = WORKSPACE_ROOT / "cpp/triwalk_v8" / fname
        if not src.is_file():
            raise FileNotFoundError(f"Missing triwalk_v8 source: {src}")
        shutil.copy2(src, SNAP_DIR / "cpp/triwalk_v8" / fname)

    # 4. Lean 30-row warmstart + cohort JSON (NO competition data/puzzles.csv!)
    n_rows = write_filtered_csv(INIT_SNAP_CSV, SNAP_DIR / "warmstart/init_140277.csv", cohort_spec["all_ids"])
    assert n_rows == 30, f"Expected 30 warmstart rows, got {n_rows}"
    shutil.copy2(COHORT_JSON, SNAP_DIR / "shards/cohort30.json")

    runner_path = SNAP_DIR / "bm_v4_pilot30_worker_runner.py"
    runner_path.write_text(WORKER_RUNNER_SRC, encoding="utf-8")
    runner_path.chmod(0o755)


def check_live_gpu_concurrency(username: str) -> list[tuple[str, str]]:
    import kaggle

    ks = kaggle.api.kernels_list(user=username, page_size=15, sort_by="dateRun")
    active = []
    for k in ks:
        ref = getattr(k, "ref", "")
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
        active = check_live_gpu_concurrency(username)
        print(f"[CONCURRENCY CHECK] Active Kaggle kernels ({len(active)}): {active}", flush=True)
        if len(active) >= 2:
            raise RuntimeError(f"Concurrency guard: {len(active)} active Kaggle kernels already running (>= 2); wait before pushing!")

    init_progs, _ = verify_or_create_snapshot()
    cohort_spec = build_cohort30(init_progs)
    print(
        f"[COHORT30] n=30 total_ops={cohort_spec['init_total_ops']} | "
        f"60b_ind={cohort_spec['ind60_count']} ({cohort_spec['ind60_ops']} ops, peaks={cohort_spec['ind60_peaks']}) | "
        f"46_60b_mix={cohort_spec['mix46_60_count']} ({cohort_spec['mix46_60_ops']} ops, peaks={cohort_spec['mix46_60_peaks']})",
        flush=True,
    )

    pkg_info = None
    if not args.skip_package:
        prepare_snapshot(cohort_spec)
        staged = build_staged_dataset(
            slug=DATASET_SLUG,
            title=DATASET_TITLE,
            username=username,
            includes=["cuda", "cpp", "warmstart", "shards", "bm_v4_pilot30_worker_runner.py"],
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
                version_notes="TASK-72 BM v4 (+4 upgrades & unit tests) vs BM v3 + triwalk_v8 30-puzzle causal pilot from init_140277",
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

    kernel_ref = f"{username}/{KERNEL_SLUG}"
    worker_dir = DEFAULT_GENERATED_DIR / BATCH_ID / "worker_00"
    worker_dir.mkdir(parents=True, exist_ok=True)

    run_cmd = "python3 /tmp/santa_work/bm_v4_pilot30_worker_runner.py {shard_spec}"
    worker_cfg = {
        "batch_id": BATCH_ID,
        "shard_index": 0,
        "num_shards": 1,
        "split": "pilot30_v4_vs_v3",
        "puzzle_ids": cohort_spec["all_ids"],
        "mode": "gpu",
        "threads": 4,
        "time_budget_sec": 3000,
        "build_timeout_sec": 600,
        "competition_slug": COMPETITION_SLUG,
        "dataset_ref": dataset_ref,
        "build_cmd": "",
        "run_cmd": run_cmd,
    }
    (worker_dir / "worker.py").write_text(render_worker_script(worker_cfg), encoding="utf-8")

    meta = {
        "id": kernel_ref,
        "title": slugify_title_from_slug(KERNEL_SLUG),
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
        "shard_index": 0,
        "kernel_ref": kernel_ref,
        "worker_dir": str(worker_dir),
        "puzzle_ids": cohort_spec["all_ids"],
        "count": 30,
        "init_ops": cohort_spec["init_total_ops"],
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

    manifest = {
        "batch_id": BATCH_ID,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "mode": "gpu",
        "accelerator": args.accelerator,
        "dataset_ref": dataset_ref,
        "competition_slug": COMPETITION_SLUG,
        "total_puzzles": 30,
        "init_total_ops_30": cohort_spec["init_total_ops"],
        "init_snap_csv": str(INIT_SNAP_CSV),
        "quota_before": quota_before,
        "package_info": pkg_info,
        "workers": [w_rec],
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[MANIFEST] Wrote {MANIFEST_PATH}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
