#!/usr/bin/env python3
"""TASK-70: Stage strictly PRIVATE Kaggle dataset and launch 1-kernel 2x Tesla T4 pilot
for cuda/cosynth_gpu/ on 40 hard ind+mix puzzles:
  - 20 hardest 60b ind (>0.9 ceiling)
  - 10 hardest 46-55b ind
  - 10 hardest 56-60b mixed (including 4 pk48 puzzles)
Remote kernel steps:
  1. Remote compile cuda/cosynth_gpu (nvcc -O3 -arch=sm_75, 0 warnings) + cpp/triwalk_v8 (g++ -O3 -std=c++20 -pthread)
  2. Run ./test_cosynth_gpu FIRST on GPU 0 (100% PASS gate before pilot!)
  3. Dual-GPU data-parallel CoSynth-GPU (20 puzzles/GPU, 60s/p, 10240 MiB D3 Bloom)
  4. Causal attribution TriWalk v8 post-passes: phase1+2_cold+tw8 and phase3_warm_lns+tw8
  5. Strict monotone best CSV + complete per-bucket / template / cluster-k / Bloom FPR / ms-per-step telemetry.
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
    sha256_file,
    slugify_title_from_slug,
    verify_kernel_private_on_server,
)
from kaggle_ops.package_dataset import build_staged_dataset, push_private_dataset
from kaggle_ops.worker_template import render_worker_script

csv.field_size_limit(16 * 1024 * 1024)

DATASET_SLUG = "santa-2026-cosynth-gpu-pilot40"
DATASET_TITLE = "Santa 2026 Cosynth GPU Pilot40"
BATCH_ID = "cosynth_gpu_pilot40"
KERNEL_SLUG_TAIL = "santa-2026-cosynth-gpu-pilot40-run"

RUN_DIR = WORKSPACE_ROOT / "runs/cosynth_gpu_pilot40"
INIT_SNAP_CSV = RUN_DIR / "init_140277_pilot40.csv"
COHORT_JSON = RUN_DIR / "pilot40_cohort.json"
MANIFEST_PATH = RUN_DIR / "batch_manifest.json"
SNAP_DIR = WORKSPACE_ROOT / "kaggle_ops/staging/cosynth_gpu_pilot40_snapshot"

WARMSTART_SRC = WORKSPACE_ROOT / "submissions/cleanroom_wave8_current.csv"
PUZZLES_CSV = WORKSPACE_ROOT / "data/puzzles.csv"
SCORED_META_PATH = WORKSPACE_ROOT / "benchmarks/scored_metadata.json"
STORE_BEST_DIR = WORKSPACE_ROOT / "store/best"


WORKER_RUNNER_SRC = r'''#!/usr/bin/env python3
"""Private Kaggle 2x Tesla T4 GPU worker runner for TASK-70 CoSynth-GPU 40-puzzle pilot."""

import csv
import json
import os
import shutil
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

csv.field_size_limit(16 * 1024 * 1024)

COSYNTH_SEC = 60
COSYNTH_BLOOM_MB = 10240
COSYNTH_P1_GENS = 150
COSYNTH_P2_BANKS = 3
COSYNTH_MAX_BANK = 40
COSYNTH_LNS_WIN = 42

TW_COLD_SEC = 22
TW_LNS_SEC = 28
TW_THREADS = 4


def run_capture(cmd, cwd=None, timeout=600, env=None):
    t0 = time.perf_counter()
    try:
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
            "timed_out": False,
            "elapsed_sec": round(time.perf_counter() - t0, 2),
            "stdout": proc.stdout,
            "stderr": proc.stderr,
        }
    except subprocess.TimeoutExpired as exc:
        return {
            "cmd": cmd,
            "rc": -1,
            "timed_out": True,
            "elapsed_sec": round(time.perf_counter() - t0, 2),
            "stdout": (exc.stdout or "") if isinstance(exc.stdout, str) else "",
            "stderr": (exc.stderr or "") if isinstance(exc.stderr, str) else "",
        }


def run_logged_proc(cmd, log_path: Path, cwd: Path, timeout_sec: int, env=None) -> dict:
    t0 = time.perf_counter()
    timed_out = False
    rc = -1
    with log_path.open("w", encoding="utf-8") as lf:
        lf.write(f"$ {' '.join(cmd)}\n")
        lf.flush()
        proc = subprocess.Popen(
            cmd,
            cwd=str(cwd),
            env=env,
            stdout=lf,
            stderr=subprocess.STDOUT,
            text=True,
        )
        try:
            rc = proc.wait(timeout=timeout_sec)
        except subprocess.TimeoutExpired:
            timed_out = True
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=10)
            rc = proc.returncode if proc.returncode is not None else -1
    elapsed = round(time.perf_counter() - t0, 2)
    tail = ""
    try:
        txt = log_path.read_text(encoding="utf-8", errors="replace")
        tail = txt[-3000:]
    except Exception:
        pass
    return {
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


def load_csv_map(csv_path: Path) -> dict:
    out = {}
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


def write_csv_atomic(path: Path, ordered_ids: list, prog_map: dict) -> int:
    tmp = path.with_suffix(path.suffix + ".tmp")
    written = 0
    with tmp.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["id", "program"])
        for pid in ordered_ids:
            if pid in prog_map:
                w.writerow([pid, prog_map[pid]])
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


def build_binaries_parallel(work_dir: Path, build_dir: Path) -> dict:
    if build_dir.exists():
        shutil.rmtree(build_dir)
    build_dir.mkdir(parents=True, exist_ok=True)
    shutil.copytree(work_dir / "cuda", build_dir / "cuda")
    shutil.copytree(work_dir / "cpp", build_dir / "cpp")

    results = {}

    def build_cosynth():
        cs_dir = build_dir / "cuda" / "cosynth_gpu"
        r = run_capture(["make", "-C", str(cs_dir), "CUDA_ARCH=sm_75", "-j2", "all"], cwd=build_dir, timeout=600)
        cs_bin = cs_dir / "cosynth_gpu"
        test_bin = cs_dir / "test_cosynth_gpu"
        warn_lines = [ln for ln in (r["stdout"] + "\n" + r["stderr"]).splitlines() if "warning:" in ln.lower()]
        results["cosynth_gpu"] = {
            "ok": bool(r["rc"] == 0 and cs_bin.is_file() and test_bin.is_file()),
            "binary": str(cs_bin) if cs_bin.is_file() else None,
            "test_binary": str(test_bin) if test_bin.is_file() else None,
            "rc": r["rc"],
            "elapsed_sec": r["elapsed_sec"],
            "warning_count": len(warn_lines),
            "warnings_sample": warn_lines[:20],
            "stdout_tail": r["stdout"][-2500:],
            "stderr_tail": r["stderr"][-2500:],
        }

    def build_tw8():
        tw_bin = build_dir / "triwalk_v8"
        cmd = [
            "g++", "-O3", "-std=c++20", "-march=native", "-fopenmp", "-pthread",
            f"-I{build_dir / 'cpp' / 'include'}",
            f"-I{build_dir / 'cpp' / 'scheduler'}",
            str(build_dir / "cpp" / "triwalk_v8" / "triwalk_cli.cpp"),
            "-o", str(tw_bin),
        ]
        r = run_capture(cmd, cwd=build_dir, timeout=600)
        results["triwalk_v8"] = {
            "ok": bool(r["rc"] == 0 and tw_bin.is_file()),
            "binary": str(tw_bin) if tw_bin.is_file() else None,
            "rc": r["rc"],
            "elapsed_sec": r["elapsed_sec"],
            "stderr_tail": r["stderr"][-2000:],
        }

    t1 = threading.Thread(target=build_cosynth)
    t2 = threading.Thread(target=build_tw8)
    t1.start()
    t2.start()
    t1.join()
    t2.join()

    results["all_ok"] = bool(results["cosynth_gpu"]["ok"] and results["triwalk_v8"]["ok"])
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
    spec = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    puzzles_csv = Path(spec["puzzles_csv"])
    work_dir = Path(spec["work_dir"])
    output_dir = Path(spec["output_dir"])
    outer_budget = int(spec.get("time_budget_sec", 4800))
    deadline = t0 + max(1200, outer_budget - 180)

    cohort = json.loads((work_dir / "shards" / "pilot40_cohort.json").read_text(encoding="utf-8"))
    all_ids = list(cohort["all_ids"])
    gpu_halves = [list(cohort["gpu0_ids"]), list(cohort["gpu1_ids"])]
    bucket_by_id = {p["id"]: p["bucket"] for p in cohort["puzzles"]}

    init_csv = work_dir / "warmstart" / "init_140277_pilot40.csv"
    init_map = load_csv_map(init_csv)
    assert len(init_map) == len(all_ids), f"Init map mismatch: {len(init_map)} vs {len(all_ids)}"

    # 1. Hardware inspection
    smi_full = run_capture(["nvidia-smi"], timeout=30)
    gpu_rows_init = query_nvidia_smi_rows()
    n_gpus = len(gpu_rows_init)
    nvcc_bin = shutil.which("nvcc") or "/usr/local/cuda/bin/nvcc"
    nvcc_ver = run_capture([nvcc_bin, "--version"], timeout=30) if Path(nvcc_bin).exists() else {"stdout": "missing"}
    gxx_ver = run_capture(["g++", "--version"], timeout=30)
    print("=== nvidia-smi ===", flush=True)
    print(smi_full["stdout"], flush=True)
    print(f"[runner] TASK-70 CoSynth-GPU Pilot40: n={len(all_ids)} (gpu0={len(gpu_halves[0])}, gpu1={len(gpu_halves[1])}) n_gpus={n_gpus}", flush=True)
    print(f"[runner] nvcc: {nvcc_ver['stdout'].strip()}", flush=True)
    print(f"[runner] g++: {gxx_ver['stdout'].splitlines()[0] if gxx_ver['stdout'] else ''}", flush=True)
    if n_gpus < 1:
        raise RuntimeError("No CUDA GPUs detected!")

    # 2. Step 1: Remote parallel compile
    build_dir = Path("/tmp/build_cosynth_pilot40")
    print("[runner] Step 1: Compiling cuda/cosynth_gpu (sm_75) and cpp/triwalk_v8 (C++20) in parallel...", flush=True)
    build_info = build_binaries_parallel(work_dir, build_dir)
    if not build_info["all_ok"]:
        err_stats = {
            "status": "build_failed",
            "n_gpus": n_gpus,
            "gpus_init": gpu_rows_init,
            "nvcc_version": nvcc_ver["stdout"].strip(),
            "gxx_version": gxx_ver["stdout"].splitlines()[0] if gxx_ver["stdout"] else "",
            "build_info": build_info,
            "elapsed_sec": round(time.perf_counter() - t0, 2),
        }
        (output_dir / "pilot40_stats.json").write_text(json.dumps(err_stats, indent=2) + "\n", encoding="utf-8")
        print("[runner] BUILD FAILED!", json.dumps(build_info, indent=2), file=sys.stderr, flush=True)
        return 1
    print(
        f"[runner] Step 1 BUILD OK: cosynth={build_info['cosynth_gpu']['elapsed_sec']}s "
        f"(warnings={build_info['cosynth_gpu']['warning_count']}), tw8={build_info['triwalk_v8']['elapsed_sec']}s",
        flush=True,
    )
    if build_info["cosynth_gpu"]["warning_count"] > 0:
        print("[runner] WARNINGS in cosynth_gpu build:", build_info["cosynth_gpu"]["warnings_sample"], flush=True)

    # 3. Step 2: Run ./test_cosynth_gpu FIRST on GPU 0!
    test_bin = build_info["cosynth_gpu"]["test_binary"]
    test_log = output_dir / "unit_test.log"
    t_env = os.environ.copy()
    t_env["CUDA_VISIBLE_DEVICES"] = "0"
    print("[runner] Step 2: Running ./test_cosynth_gpu on GPU 0...", flush=True)
    test_res = run_logged_proc([test_bin], test_log, build_dir, timeout_sec=180, env=t_env)
    test_txt = test_log.read_text(encoding="utf-8", errors="replace") if test_log.is_file() else ""
    print("=== test_cosynth_gpu output ===\n" + test_txt, flush=True)
    unit_test_passed = (test_res["rc"] == 0 and "[ALL UNIT TESTS PASSED]" in test_txt)
    if not unit_test_passed:
        err_stats = {
            "status": "unit_test_failed",
            "n_gpus": n_gpus,
            "gpus_init": gpu_rows_init,
            "build_info": build_info,
            "unit_test": test_res,
            "unit_test_output": test_txt,
            "elapsed_sec": round(time.perf_counter() - t0, 2),
        }
        (output_dir / "pilot40_stats.json").write_text(json.dumps(err_stats, indent=2) + "\n", encoding="utf-8")
        print("[runner] UNIT TESTS FAILED! Aborting before pilot.", file=sys.stderr, flush=True)
        return 1
    print(f"[runner] Step 2 UNIT TESTS PASSED in {test_res['elapsed_sec']}s!", flush=True)

    # Start background nvidia-smi telemetry sampler
    stop_tel = threading.Event()
    current_phase = {"name": "step3_cosynth_2xt4"}
    tel_samples_ts = []

    def tel_loop():
        while True:
            try:
                tel_samples_ts.append({
                    "t_sec": round(time.perf_counter() - t0, 1),
                    "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "phase": current_phase["name"],
                    "gpus": query_nvidia_smi_rows(),
                })
            except Exception:
                pass
            if stop_tel.wait(20.0):
                break

    tel_thread = threading.Thread(target=tel_loop, daemon=True)
    tel_thread.start()

    run_tmp = Path("/tmp/run_cosynth_pilot40")
    if run_tmp.exists():
        shutil.rmtree(run_tmp)
    run_tmp.mkdir(parents=True, exist_ok=True)

    # 4. Step 3: Dual-GPU data-parallel CoSynth-GPU on 40 puzzles (20 per T4)
    cs_bin = build_info["cosynth_gpu"]["binary"]
    gpu_reports = {}

    def run_gpu_half(g_idx: int):
        ids_g = gpu_halves[g_idx]
        cuda_dev = str(g_idx if n_gpus >= 2 else 0)
        w_env = os.environ.copy()
        w_env["CUDA_VISIBLE_DEVICES"] = cuda_dev

        ids_file = run_tmp / f"gpu{g_idx}_ids.txt"
        ids_file.write_text("\n".join(ids_g) + "\n", encoding="utf-8")

        out_best = output_dir / f"gpu{g_idx}_cosynth_best.csv"
        out_cold = output_dir / f"gpu{g_idx}_cosynth_cold.csv"
        out_lns = output_dir / f"gpu{g_idx}_cosynth_lns.csv"
        out_stats = output_dir / f"gpu{g_idx}_cosynth_stats.json"
        out_log = output_dir / f"gpu{g_idx}_cosynth.log"
        seed = 70001 + g_idx * 101

        cmd = [
            cs_bin,
            "--puzzles", str(puzzles_csv),
            "--ids", str(ids_file),
            "--init-csv", str(init_csv),
            "--out-csv", str(out_best),
            "--out-cold-csv", str(out_cold),
            "--out-lns-csv", str(out_lns),
            "--stats-json", str(out_stats),
            "--gpu", "0",
            "--bloom-mb", str(COSYNTH_BLOOM_MB),
            "--seconds-per-puzzle", str(COSYNTH_SEC),
            "--phase1-gens", str(COSYNTH_P1_GENS),
            "--phase2-top-banks", str(COSYNTH_P2_BANKS),
            "--max-bank-size", str(COSYNTH_MAX_BANK),
            "--lns-window-size", str(COSYNTH_LNS_WIN),
            "--seed", str(seed),
        ]
        print(
            f"[gpu{g_idx}] Launching CoSynth-GPU: n={len(ids_g)} {COSYNTH_SEC}s/p "
            f"bloom={COSYNTH_BLOOM_MB}MiB CUDA_VISIBLE_DEVICES={cuda_dev} seed={seed}",
            flush=True,
        )
        rem = max(600, int(deadline - time.perf_counter() - 780))
        res = run_logged_proc(cmd, out_log, build_dir, timeout_sec=rem, env=w_env)
        print(f"[gpu{g_idx}] CoSynth-GPU DONE rc={res['rc']} elapsed={res['elapsed_sec']}s", flush=True)
        gpu_reports[g_idx] = {
            "gpu_index": g_idx,
            "cuda_visible_devices": cuda_dev,
            "puzzle_count": len(ids_g),
            "seed": seed,
            "proc": res,
        }

    t_gpu0 = time.perf_counter()
    if n_gpus >= 2:
        th0 = threading.Thread(target=run_gpu_half, args=(0,))
        th1 = threading.Thread(target=run_gpu_half, args=(1,))
        th0.start()
        th1.start()
        th0.join()
        th1.join()
    else:
        run_gpu_half(0)
        run_gpu_half(1)
    cosynth_wall_sec = round(time.perf_counter() - t_gpu0, 2)

    # Merge GPU 0 + GPU 1 CoSynth outputs
    cold_map = {}
    lns_map = {}
    cs_best_map = {}
    cosynth_puzzle_attrs = {}
    agg_tpl = {}
    agg_k = {"k1": 0, "k2": 0, "k3": 0, "k4p": 0}
    agg_exact_div = 0
    agg_shifted = 0
    agg_tah = 0
    agg_lns_acc = 0

    for g_idx in (0, 1):
        cold_map.update(load_csv_map(output_dir / f"gpu{g_idx}_cosynth_cold.csv"))
        lns_map.update(load_csv_map(output_dir / f"gpu{g_idx}_cosynth_lns.csv"))
        cs_best_map.update(load_csv_map(output_dir / f"gpu{g_idx}_cosynth_best.csv"))
        sp = output_dir / f"gpu{g_idx}_cosynth_stats.json"
        if sp.is_file():
            try:
                sd = json.loads(sp.read_text(encoding="utf-8"))
                for k, v in sd.get("template_hits", {}).items():
                    agg_tpl[k] = agg_tpl.get(k, 0) + int(v)
                for k, v in sd.get("cluster_k_hits", {}).items():
                    agg_k[k] = agg_k.get(k, 0) + int(v)
                agg_exact_div += int(sd.get("exact_div_hits", 0))
                agg_shifted += int(sd.get("shifted_hub_hits", 0))
                agg_tah += int(sd.get("target_as_hub_hits", 0))
                agg_lns_acc += int(sd.get("lns_accepted_moves", 0))
                for p in sd.get("puzzles", []):
                    cosynth_puzzle_attrs[p["id"]] = p
            except Exception as exc:
                print(f"[WARN] Failed reading {sp}: {exc}", flush=True)

    cold_csv = output_dir / "pilot40_phase12_cold.csv"
    lns_csv = output_dir / "pilot40_phase3_warm_lns.csv"
    write_csv_atomic(cold_csv, all_ids, cold_map)
    write_csv_atomic(lns_csv, all_ids, lns_map)

    print(
        f"[runner] Step 3 CoSynth-GPU DONE ({cosynth_wall_sec}s wall): "
        f"cold={len(cold_map)}/{len(all_ids)}, lns={len(lns_map)}/{len(all_ids)}, "
        f"tpl={agg_tpl}, k={agg_k}, div={agg_exact_div}, shift={agg_shifted}, lns_acc={agg_lns_acc}",
        flush=True,
    )

    # 5. Step 4: Causal attribution TriWalk v8 post-passes (4-core CPU)
    tw_bin = build_info["triwalk_v8"]["binary"]
    all_ids_file = run_tmp / "all40_ids.txt"
    all_ids_file.write_text("\n".join(all_ids) + "\n", encoding="utf-8")

    # Pass 4A: phase1+2_cold + triwalk_v8 (pure cold seeded, NO init_140277 in pool!)
    current_phase["name"] = "step4a_cold_plus_tw8"
    cold_tw8_csv = output_dir / "pilot40_phase12_cold_tw8.csv"
    cold_tw8_log = output_dir / "pilot40_cold_tw8.log"
    cold_tw8_dir = run_tmp / "cold_tw8_jsons"
    cold_tw8_res = {"rc": -1, "elapsed_sec": 0.0, "skipped": True}
    cold_tw8_map = {}
    if len(cold_map) > 0 and time.perf_counter() < deadline - 240:
        cold_ids_avail = [pid for pid in all_ids if pid in cold_map]
        cold_ids_file = run_tmp / "cold_ids.txt"
        cold_ids_file.write_text("\n".join(cold_ids_avail) + "\n", encoding="utf-8")
        cmd_4a = [
            tw_bin,
            "--puzzles", str(puzzles_csv),
            "--init", str(cold_csv),
            "--ids", str(cold_ids_file),
            "--seconds-per-puzzle", str(TW_COLD_SEC),
            "--threads", str(TW_THREADS),
            "--seed", "70401",
            "--out-dir", str(cold_tw8_dir),
            "--out-csv", str(cold_tw8_csv),
            "--no-internal-lll",
            "--no-midtree-rr",
            "--no-mitm3",
        ]
        rem = max(180, int(deadline - time.perf_counter() - 360))
        print(f"[runner] Step 4A (phase1+2_cold+tw8): n={len(cold_ids_avail)} {TW_COLD_SEC}s/p threads={TW_THREADS} rem={rem}s", flush=True)
        cold_tw8_res = run_logged_proc(cmd_4a, cold_tw8_log, build_dir, timeout_sec=rem)
        cold_tw8_map = load_csv_map(cold_tw8_csv)
        for pid in cold_ids_avail:
            if pid not in cold_tw8_map or program_len(cold_tw8_map[pid]) > program_len(cold_map[pid]):
                cold_tw8_map[pid] = cold_map[pid]
        write_csv_atomic(cold_tw8_csv, all_ids, cold_tw8_map)
        print(f"[runner] Step 4A DONE rc={cold_tw8_res['rc']} elapsed={cold_tw8_res['elapsed_sec']}s", flush=True)

    # Pass 4B: phase3_warm_lns + triwalk_v8 (seeded from min(init, cold, lns) with full CoSynth pool)
    current_phase["name"] = "step4b_lns_plus_tw8"
    lns_seed_map = {}
    for pid in all_ids:
        cands = [(program_len(init_map[pid]), 2, init_map[pid])]
        if pid in cold_map:
            cands.append((program_len(cold_map[pid]), 1, cold_map[pid]))
        if pid in lns_map:
            cands.append((program_len(lns_map[pid]), 0, lns_map[pid]))
        cands.sort(key=lambda x: (x[0], x[1]))
        lns_seed_map[pid] = cands[0][2]
    lns_seed_csv = run_tmp / "lns_seed.csv"
    write_csv_atomic(lns_seed_csv, all_ids, lns_seed_map)

    pool_csvs = [str(init_csv)]
    if cold_csv.is_file() and len(cold_map) > 0:
        pool_csvs.append(str(cold_csv))
    if cold_tw8_csv.is_file() and len(cold_tw8_map) > 0:
        pool_csvs.append(str(cold_tw8_csv))
    if lns_csv.is_file() and len(lns_map) > 0:
        pool_csvs.append(str(lns_csv))

    lns_tw8_csv = output_dir / "pilot40_phase3_warm_lns_tw8.csv"
    lns_tw8_log = output_dir / "pilot40_lns_tw8.log"
    lns_tw8_dir = run_tmp / "lns_tw8_jsons"
    lns_tw8_res = {"rc": -1, "elapsed_sec": 0.0, "skipped": True}
    lns_tw8_map = {}
    if time.perf_counter() < deadline - 120:
        cmd_4b = [
            tw_bin,
            "--puzzles", str(puzzles_csv),
            "--init", str(lns_seed_csv),
            "--pool-csvs", ",".join(pool_csvs),
            "--ids", str(all_ids_file),
            "--seconds-per-puzzle", str(TW_LNS_SEC),
            "--threads", str(TW_THREADS),
            "--seed", "70501",
            "--out-dir", str(lns_tw8_dir),
            "--out-csv", str(lns_tw8_csv),
            "--no-internal-lll",
            "--no-midtree-rr",
            "--no-mitm3",
        ]
        rem = max(180, int(deadline - time.perf_counter()))
        print(f"[runner] Step 4B (phase3_warm_lns+tw8): n={len(all_ids)} {TW_LNS_SEC}s/p threads={TW_THREADS} pool={len(pool_csvs)} rem={rem}s", flush=True)
        lns_tw8_res = run_logged_proc(cmd_4b, lns_tw8_log, build_dir, timeout_sec=rem)
        lns_tw8_map = load_csv_map(lns_tw8_csv)
        for pid in all_ids:
            if pid not in lns_tw8_map or program_len(lns_tw8_map[pid]) > program_len(lns_seed_map[pid]):
                lns_tw8_map[pid] = lns_seed_map[pid]
        write_csv_atomic(lns_tw8_csv, all_ids, lns_tw8_map)
        print(f"[runner] Step 4B DONE rc={lns_tw8_res['rc']} elapsed={lns_tw8_res['elapsed_sec']}s", flush=True)

    stop_tel.set()
    tel_thread.join(timeout=5.0)
    tel_summary = summarize_telemetry(tel_samples_ts, n_gpus)
    (output_dir / "pilot40_gpu_telemetry.json").write_text(
        json.dumps({"n_gpus": n_gpus, "interval_sec": 20, "summary": tel_summary, "samples": tel_samples_ts}, indent=2) + "\n",
        encoding="utf-8",
    )

    # 6. Build strict monotone best & full causal attribution table
    best_map = {}
    per_puzzle = []
    buckets = {}

    for pid in all_ids:
        bkt = bucket_by_id[pid]
        buckets.setdefault(bkt, {
            "count": 0, "init": 0, "cold": 0, "cold_valid": 0, "cold_tw8": 0,
            "lns": 0, "lns_tw8": 0, "best": 0, "wins": 0,
        })
        il = program_len(init_map[pid])
        cl = program_len(cold_map[pid]) if pid in cold_map else None
        ctl = program_len(cold_tw8_map[pid]) if pid in cold_tw8_map else None
        ll = program_len(lns_map[pid]) if pid in lns_map else il
        ltl = program_len(lns_tw8_map[pid]) if pid in lns_tw8_map else ll

        cands = [
            (ltl, 0, "phase3_warm_lns+tw8", lns_tw8_map.get(pid, init_map[pid])),
            (ll, 1, "phase3_warm_lns", lns_map.get(pid, init_map[pid])),
            (il, 4, "init_140277", init_map[pid]),
        ]
        if ctl is not None:
            cands.append((ctl, 2, "phase1+2_cold+tw8", cold_tw8_map[pid]))
        if cl is not None:
            cands.append((cl, 3, "phase1+2_cold", cold_map[pid]))
        cands.sort(key=lambda x: (x[0], x[1]))
        bl, _, bsrc, bprog = cands[0]
        if bl == il:
            # Keep strict tie-break preferring init unless new program strictly shorter (or equal with lower peak)
            pass
        best_map[pid] = bprog

        b = buckets[bkt]
        b["count"] += 1
        b["init"] += il
        if cl is not None:
            b["cold"] += cl
            b["cold_valid"] += 1
        if ctl is not None:
            b["cold_tw8"] += ctl
        b["lns"] += ll
        b["lns_tw8"] += ltl
        b["best"] += bl
        if bl < il:
            b["wins"] += 1

        attr = cosynth_puzzle_attrs.get(pid, {})
        per_puzzle.append({
            "id": pid,
            "bucket": bkt,
            "init_140277": il,
            "phase12_cold": cl,
            "phase12_cold_tw8": ctl,
            "phase3_warm_lns": ll,
            "phase3_warm_lns_tw8": ltl,
            "monotone_best": bl,
            "delta_cold": (cl - il) if cl is not None else None,
            "delta_cold_tw8": (ctl - il) if ctl is not None else None,
            "delta_lns": ll - il,
            "delta_lns_tw8": ltl - il,
            "delta_best": bl - il,
            "best_source": bsrc if bl < il else "init_140277",
            "cosynth_attr": attr,
        })

    best_csv = output_dir / "cosynth_gpu_pilot40_best.csv"
    write_csv_atomic(best_csv, all_ids, best_map)

    for bkt, b in buckets.items():
        n = max(1, b["count"])
        b["delta_best"] = b["best"] - b["init"]
        b["delta_best_per_p"] = round((b["best"] - b["init"]) / n, 3)
        b["delta_lns_per_p"] = round((b["lns"] - b["init"]) / n, 3)
        b["delta_lns_tw8_per_p"] = round((b["lns_tw8"] - b["init"]) / n, 3)
        if b["cold_valid"] == b["count"]:
            b["delta_cold_per_p"] = round((b["cold"] - b["init"]) / n, 3)
            b["delta_cold_tw8_per_p"] = round((b["cold_tw8"] - b["init"]) / n, 3)

    tot_init = sum(r["init_140277"] for r in per_puzzle)
    tot_lns = sum(r["phase3_warm_lns"] for r in per_puzzle)
    tot_lns_tw8 = sum(r["phase3_warm_lns_tw8"] for r in per_puzzle)
    tot_best = sum(r["monotone_best"] for r in per_puzzle)
    tot_wins = sum(1 for r in per_puzzle if r["delta_best"] < 0)

    total_sec = round(time.perf_counter() - t0, 2)
    stats = {
        "status": "completed",
        "puzzle_count": len(all_ids),
        "n_gpus": n_gpus,
        "gpus_init": gpu_rows_init,
        "nvcc_version": nvcc_ver["stdout"].strip(),
        "gxx_version": gxx_ver["stdout"].splitlines()[0] if gxx_ver["stdout"] else "",
        "build_info": build_info,
        "unit_test": {"passed": unit_test_passed, "elapsed_sec": test_res["elapsed_sec"], "output": test_txt},
        "cosynth_wall_sec": cosynth_wall_sec,
        "tw8_cold_proc": cold_tw8_res,
        "tw8_lns_proc": lns_tw8_res,
        "total_elapsed_sec": total_sec,
        "config": {
            "cosynth_sec": COSYNTH_SEC,
            "bloom_mb": COSYNTH_BLOOM_MB,
            "phase1_gens": COSYNTH_P1_GENS,
            "phase2_top_banks": COSYNTH_P2_BANKS,
            "max_bank_size": COSYNTH_MAX_BANK,
            "lns_window_size": COSYNTH_LNS_WIN,
            "tw_cold_sec": TW_COLD_SEC,
            "tw_lns_sec": TW_LNS_SEC,
        },
        "gpu_reports": gpu_reports,
        "totals": {
            "init_140277": tot_init,
            "phase3_warm_lns": tot_lns,
            "phase3_warm_lns_tw8": tot_lns_tw8,
            "monotone_best": tot_best,
            "delta_best": tot_best - tot_init,
            "delta_best_per_p": round((tot_best - tot_init) / max(1, len(all_ids)), 3),
            "wins": tot_wins,
        },
        "buckets": buckets,
        "template_hits": agg_tpl,
        "cluster_k_hits": agg_k,
        "exact_div_hits": agg_exact_div,
        "shifted_hub_hits": agg_shifted,
        "target_as_hub_hits": agg_tah,
        "lns_accepted_moves": agg_lns_acc,
        "gpu_telemetry_summary": tel_summary,
        "per_puzzle": per_puzzle,
    }
    (output_dir / "pilot40_stats.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")

    print(
        f"[runner] PILOT40 ALL DONE: init={tot_init} lns={tot_lns} lns+tw8={tot_lns_tw8} "
        f"best={tot_best} (delta={tot_best - tot_init}, {round((tot_best - tot_init)/len(all_ids), 2)}/p, wins={tot_wins}/40) "
        f"wall={total_sec}s",
        flush=True,
    )
    for bkt, b in sorted(buckets.items()):
        print(f"  [{bkt}] n={b['count']} init={b['init']} best={b['best']} delta={b['delta_best']} ({b['delta_best_per_p']}/p) wins={b['wins']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''


def select_pilot40_cohort() -> tuple[dict, dict[str, str]]:
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    meta = json.loads(SCORED_META_PATH.read_text(encoding="utf-8"))["puzzles"]

    progs: dict[str, str] = {}
    ops_map: dict[str, int] = {}
    with WARMSTART_SRC.open("r", encoding="utf-8", newline="") as f:
        r = csv.reader(f)
        hdr = next(r, None)
        if hdr != ["id", "program"]:
            raise ValueError(f"Unexpected header in {WARMSTART_SRC}: {hdr}")
        for row in r:
            if len(row) >= 2 and row[0].strip():
                pid = row[0].strip()
                prog = row[1].strip()
                progs[pid] = prog
                ops_map[pid] = len(json.loads(prog))
    total_head = sum(ops_map.values())
    print(f"[SNAP] Loaded {WARMSTART_SRC} ({len(progs)} puzzles, {total_head} ops)", flush=True)

    puz_info: dict[str, dict] = {}
    with PUZZLES_CSV.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            pid = row["id"].strip()
            targs = json.loads(row["targets"])
            vlim = int(row["value_limit"])
            max_t = max(targs)
            puz_info[pid] = {
                "n_targets": len(targs),
                "max_b": max_t.bit_length(),
                "ceil_ratio": max_t / float(vlim) if vlim > 0 else 0.0,
            }

    pk_map: dict[str, int] = {}
    for p in STORE_BEST_DIR.glob("scored_*.json"):
        d = json.loads(p.read_text(encoding="utf-8"))
        pid = d.get("id", p.stem)
        diag = d.get("diagnostics") or d.get("verify") or {}
        pk_map[pid] = int(diag.get("peak_live_regs") or d.get("peak_live_regs") or d.get("peak_live") or 0)

    ind60, ind50, mix60 = [], [], []
    for pid, op_len in ops_map.items():
        fam = meta[pid].get("predicted_family", "")
        pi = puz_info[pid]
        rec = {
            "id": pid,
            "family": fam,
            "max_bits": pi["max_b"],
            "n_targets": pi["n_targets"],
            "ceiling_ratio": round(pi["ceil_ratio"], 5),
            "init_ops": op_len,
            "init_peak": pk_map.get(pid, 0),
        }
        if fam == "independent" and 56 <= pi["max_b"] <= 60 and pi["ceil_ratio"] > 0.9:
            rec["bucket"] = "ind_60b_gt09"
            ind60.append(rec)
        elif fam == "independent" and 46 <= pi["max_b"] <= 55:
            rec["bucket"] = "ind_46_55b"
            ind50.append(rec)
        elif fam == "mixed" and 56 <= pi["max_b"] <= 60:
            rec["bucket"] = "mix_56_60b"
            mix60.append(rec)

    key_fn = lambda x: (-x["init_ops"], -x["init_peak"], x["id"])
    ind60.sort(key=key_fn)
    ind50.sort(key=key_fn)
    mix60.sort(key=key_fn)

    sel_ind60 = ind60[:20]
    sel_ind50 = ind50[:10]
    # Select top 8 hardest mix60 + next 2 pk48 mix60 puzzles (so 4 pk48 mixed puzzles included!)
    sel_mix60 = list(mix60[:8])
    chosen_mix = {x["id"] for x in sel_mix60}
    for x in mix60[8:]:
        if len(sel_mix60) >= 10:
            break
        if x["init_peak"] >= 48 and x["id"] not in chosen_mix:
            sel_mix60.append(x)
            chosen_mix.add(x["id"])
    for x in mix60[8:]:
        if len(sel_mix60) >= 10:
            break
        if x["id"] not in chosen_mix:
            sel_mix60.append(x)
            chosen_mix.add(x["id"])
    sel_mix60.sort(key=key_fn)

    # Snake-draft within each bucket across GPU 0 and GPU 1 for balanced 20 + 20 split
    gpu0_ids: list[str] = []
    gpu1_ids: list[str] = []
    for grp in (sel_ind60, sel_ind50, sel_mix60):
        for idx, item in enumerate(grp):
            blk, pos = divmod(idx, 2)
            slot = pos if (blk % 2 == 0) else (1 - pos)
            if slot == 0:
                gpu0_ids.append(item["id"])
            else:
                gpu1_ids.append(item["id"])

    selected = sel_ind60 + sel_ind50 + sel_mix60
    all_ids = [x["id"] for x in selected]
    assert len(all_ids) == 40 and len(set(all_ids)) == 40
    assert len(gpu0_ids) == 20 and len(gpu1_ids) == 20

    # Write frozen 40-row init snapshot CSV
    with INIT_SNAP_CSV.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["id", "program"])
        for pid in all_ids:
            w.writerow([pid, progs[pid]])

    cohort = {
        "head_total_ops": total_head,
        "head_csv_sha256": sha256_file(WARMSTART_SRC),
        "init_snap_sha256": sha256_file(INIT_SNAP_CSV),
        "total_puzzles": 40,
        "init_total_ops": sum(x["init_ops"] for x in selected),
        "pk48_count": sum(1 for x in selected if x["init_peak"] >= 48),
        "bucket_counts": dict(Counter(x["bucket"] for x in selected)),
        "all_ids": all_ids,
        "gpu0_ids": gpu0_ids,
        "gpu1_ids": gpu1_ids,
        "gpu0_init_ops": sum(ops_map[pid] for pid in gpu0_ids),
        "gpu1_init_ops": sum(ops_map[pid] for pid in gpu1_ids),
        "puzzles": selected,
    }
    COHORT_JSON.write_text(json.dumps(cohort, indent=2) + "\n", encoding="utf-8")
    return cohort, progs


def prepare_snapshot() -> None:
    if SNAP_DIR.exists():
        shutil.rmtree(SNAP_DIR)
    for rel in ("cuda/cosynth_gpu", "cpp/include", "cpp/scheduler", "cpp/triwalk_v8", "warmstart", "shards"):
        (SNAP_DIR / rel).mkdir(parents=True, exist_ok=True)

    cs_files = (
        "Makefile",
        "cosynth_arith.cuh",
        "cosynth_oracle.cuh",
        "cosynth_oracle.cu",
        "cosynth_solver.hpp",
        "cosynth_solver.cpp",
        "main.cpp",
        "test_cosynth_gpu.cu",
    )
    for fname in cs_files:
        shutil.copy2(WORKSPACE_ROOT / "cuda/cosynth_gpu" / fname, SNAP_DIR / "cuda/cosynth_gpu" / fname)

    shutil.copy2(WORKSPACE_ROOT / "cpp/include/verifier.hpp", SNAP_DIR / "cpp/include/verifier.hpp")
    shutil.copy2(WORKSPACE_ROOT / "cpp/scheduler/reg_sched.hpp", SNAP_DIR / "cpp/scheduler/reg_sched.hpp")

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
        shutil.copy2(WORKSPACE_ROOT / "cpp/triwalk_v8" / fname, SNAP_DIR / "cpp/triwalk_v8" / fname)

    shutil.copy2(INIT_SNAP_CSV, SNAP_DIR / "warmstart/init_140277_pilot40.csv")
    shutil.copy2(COHORT_JSON, SNAP_DIR / "shards/pilot40_cohort.json")

    runner_path = SNAP_DIR / "cosynth_pilot40_runner.py"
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
    parser.add_argument("--version-notes", default="TASK-70 CoSynth-GPU Wave 19 40-puzzle 2xT4 pilot (10GiB D3 Bloom + TW8 attribution)")
    args = parser.parse_args()

    username = get_username()
    dataset_ref = f"{username}/{DATASET_SLUG}"
    kernel_ref = f"{username}/{KERNEL_SLUG_TAIL}"

    quota_before = get_quota_summary()
    print(f"[QUOTA BEFORE] GPU used={quota_before['resources']['GPU']['used_hours']}h remaining={quota_before['resources']['GPU']['remaining_hours']}h", flush=True)

    cohort, _ = select_pilot40_cohort()
    print(
        f"[COHORT] 40 puzzles | init_ops={cohort['init_total_ops']} | pk48={cohort['pk48_count']} | "
        f"buckets={cohort['bucket_counts']} | gpu0={len(cohort['gpu0_ids'])}/{cohort['gpu0_init_ops']}ops | "
        f"gpu1={len(cohort['gpu1_ids'])}/{cohort['gpu1_init_ops']}ops",
        flush=True,
    )

    pkg_info = None
    if not args.skip_package:
        prepare_snapshot()
        staged = build_staged_dataset(
            slug=DATASET_SLUG,
            title=DATASET_TITLE,
            username=username,
            includes=["cuda", "cpp", "warmstart", "shards", "cosynth_pilot40_runner.py"],
            workspace_root=SNAP_DIR,
        )
        print(f"[PKG] staged {staged['file_count']} files, {staged['tar_bytes']} bytes, sha256={staged['tar_sha256'][:16]}...", flush=True)
        if not args.dry_run:
            pushed = push_private_dataset(
                stage_dir=Path(str(staged["stage_dir"])),
                dataset_ref=dataset_ref,
                version_notes=args.version_notes,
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
    worker_cfg = {
        "batch_id": BATCH_ID,
        "shard_index": 0,
        "num_shards": 1,
        "split": "pilot40",
        "puzzle_ids": cohort["all_ids"],
        "mode": "gpu",
        "threads": 4,
        "time_budget_sec": 4800,
        "build_timeout_sec": 600,
        "competition_slug": COMPETITION_SLUG,
        "dataset_ref": dataset_ref,
        "build_cmd": "",
        "run_cmd": "python3 /tmp/santa_work/cosynth_pilot40_runner.py {shard_spec}",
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

    w_rec = {
        "shard_index": 0,
        "kernel_ref": kernel_ref,
        "worker_dir": str(worker_dir),
        "puzzle_ids": cohort["all_ids"],
        "count": 40,
        "init_ops": cohort["init_total_ops"],
        "version_number": None,
        "server_privacy_check": None,
    }

    if not args.dry_run:
        resp, push_sec, err = push_kernel_with_retry(worker_dir, args.accelerator)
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

    manifest = {
        "batch_id": BATCH_ID,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "mode": "gpu",
        "accelerator": args.accelerator,
        "dataset_ref": dataset_ref,
        "kernel_ref": kernel_ref,
        "competition_slug": COMPETITION_SLUG,
        "cohort_json": str(COHORT_JSON),
        "init_snap_csv": str(INIT_SNAP_CSV),
        "quota_before": quota_before,
        "package_info": pkg_info,
        "worker": w_rec,
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[MANIFEST] Wrote {MANIFEST_PATH}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
