#!/usr/bin/env python3
"""Prepare CUDA D2 v6 snapshot + stratified 2-shard IDs (474 independent+mixed),
push PRIVATE Kaggle dataset cataluna84/santa-2026-cuda-v6, and launch 2 private 2x T4 GPU shards."""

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
    DEFAULT_OUTPUTS_DIR,
    WORKSPACE_ROOT,
    enforce_private_kernel_metadata,
    get_username,
    slugify_title_from_slug,
    verify_kernel_private_on_server,
)
from kaggle_ops.package_dataset import build_staged_dataset, push_private_dataset
from kaggle_ops.worker_template import render_worker_script

csv.field_size_limit(16 * 1024 * 1024)

DATASET_SLUG = "santa-2026-cuda-v6"
DATASET_TITLE = "Santa 2026 CUDA D2 v6 Bundle"
BATCH_ID = "cuda_v6_50s_im474"
SNAP_DIR = WORKSPACE_ROOT / "kaggle_ops/staging/cuda_v6_snapshot"
SHARDS_FILE = WORKSPACE_ROOT / "kaggle_ops/staging/cuda_v6_shards/stratified_im474_2_shards.json"
WARMSTART_SRC = WORKSPACE_ROOT / "submissions/cleanroom_wave7_current.csv"
SCORED_META_PATH = WORKSPACE_ROOT / "benchmarks/scored_metadata.json"

CUDA_V6_RUNNER_SRC = '''#!/usr/bin/env python3
"""Private Kaggle 2x T4 GPU worker runner for clean-room CUDA D2 v6 (50s/puzzle)."""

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


def load_csv_map(csv_path: Path) -> dict:
    out = {}
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        header = next(reader, None)
        if not header:
            return out
        for row in reader:
            if len(row) >= 2 and row[0].strip():
                out[row[0].strip()] = row[1].strip()
    return out


def program_len(prog_json_str: str) -> int:
    try:
        arr = json.loads(prog_json_str)
        if isinstance(arr, list):
            return len(arr)
    except Exception:
        pass
    return 10**9


def run_capture(cmd, cwd=None, timeout=120):
    t0 = time.perf_counter()
    proc = subprocess.run(
        cmd,
        cwd=str(cwd) if cwd else None,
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


def query_nvidia_smi_rows():
    proc = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=index,name,memory.used,memory.total,utilization.gpu,utilization.memory,temperature.gpu",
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
                    rows.append({
                        "index": int(parts[0]),
                        "name": parts[1],
                        "mem_used_mib": float(parts[2]),
                        "mem_total_mib": float(parts[3]),
                        "util_gpu_pct": float(parts[4]),
                        "util_mem_pct": float(parts[5]),
                        "temp_c": float(parts[6]),
                    })
                except ValueError:
                    pass
    return rows


def compile_d2_engine(work_dir: Path) -> dict:
    d2_dir = work_dir / "cuda" / "d2_engine"
    attempts = []

    # Attempt 1: Standard Makefile with C++20 and sm_75
    r1 = run_capture(
        ["make", "-C", str(d2_dir), "CUDA_ARCH=sm_75", "-j2", "d2_engine"],
        cwd=work_dir,
        timeout=480,
    )
    attempts.append({
        "attempt": "make_cpp20_sm75",
        "rc": r1["rc"],
        "elapsed_sec": r1["elapsed_sec"],
        "stdout_tail": r1["stdout"][-2000:],
        "stderr_tail": r1["stderr"][-3000:],
    })
    if r1["rc"] == 0 and (d2_dir / "d2_engine").is_file():
        return {"ok": True, "used": "make_cpp20_sm75", "binary": str(d2_dir / "d2_engine"), "attempts": attempts}

    # Attempt 2: Fallback if nvcc rejects -std=c++20 -> compile .cu with -std=c++17 and .cpp with -std=c++20
    run_capture(["make", "-C", str(d2_dir), "clean"], cwd=work_dir, timeout=60)
    r2 = run_capture(
        [
            "make",
            "-C",
            str(d2_dir),
            "CUDA_ARCH=sm_75",
            "NVCC_FLAGS=-O3 -std=c++17 -arch=sm_75 -Xcompiler -Wall,-Wextra",
            "-j2",
            "d2_engine",
        ],
        cwd=work_dir,
        timeout=480,
    )
    attempts.append({
        "attempt": "make_nvcc_cpp17_sm75",
        "rc": r2["rc"],
        "elapsed_sec": r2["elapsed_sec"],
        "stdout_tail": r2["stdout"][-2000:],
        "stderr_tail": r2["stderr"][-3000:],
    })
    if r2["rc"] == 0 and (d2_dir / "d2_engine").is_file():
        return {"ok": True, "used": "make_nvcc_cpp17_sm75", "binary": str(d2_dir / "d2_engine"), "attempts": attempts}

    return {"ok": False, "used": None, "binary": None, "attempts": attempts}


def main() -> int:
    t0 = time.perf_counter()
    if len(sys.argv) < 2:
        print("Usage: cuda_v6_worker_runner.py <shard_spec.json>", file=sys.stderr)
        return 2

    spec_path = Path(sys.argv[1])
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    shard_idx = int(spec["shard_index"])
    puzzle_ids = list(spec["puzzle_ids"])
    puzzles_csv = Path(spec["puzzles_csv"])
    work_dir = Path(spec["work_dir"])
    output_dir = Path(spec["output_dir"])
    outer_budget = int(spec.get("time_budget_sec", 21600))
    solver_timeout = max(600, outer_budget - 420)

    # 1. Inspect GPUs & toolchains
    smi_full = run_capture(["nvidia-smi"], timeout=30)
    print("=== nvidia-smi ===", flush=True)
    print(smi_full["stdout"], flush=True)
    if smi_full["stderr"]:
        print(smi_full["stderr"], file=sys.stderr, flush=True)

    gpu_rows_init = query_nvidia_smi_rows()
    n_gpus = len(gpu_rows_init)
    if n_gpus < 1:
        raise RuntimeError("No CUDA GPUs detected via nvidia-smi!")
    print(f"[runner] Detected N_GPUS={n_gpus}: {gpu_rows_init}", flush=True)

    nvcc_bin = shutil.which("nvcc") or "/usr/local/cuda/bin/nvcc"
    nvcc_ver = run_capture([nvcc_bin, "--version"], timeout=30) if Path(nvcc_bin).exists() else {"rc": -1, "stdout": "", "stderr": "nvcc not found"}
    gxx_ver = run_capture(["g++", "--version"], timeout=30)
    print(f"[runner] nvcc: {nvcc_ver['stdout'].strip()}", flush=True)
    print(f"[runner] g++: {gxx_ver['stdout'].splitlines()[0] if gxx_ver['stdout'] else ''}", flush=True)

    # 2. Compile d2_engine for sm_75
    print("[runner] Compiling cuda/d2_engine for sm_75...", flush=True)
    build_info = compile_d2_engine(work_dir)
    if not build_info["ok"]:
        err_path = output_dir / f"shard_{shard_idx:02d}_stats.json"
        err_path.write_text(
            json.dumps({
                "shard_index": shard_idx,
                "status": "build_failed",
                "n_gpus": n_gpus,
                "gpus_init": gpu_rows_init,
                "nvcc_version": nvcc_ver["stdout"],
                "gxx_version": gxx_ver["stdout"],
                "build_info": build_info,
                "elapsed_sec": round(time.perf_counter() - t0, 2),
            }, indent=2) + "\\n",
            encoding="utf-8",
        )
        print("[runner] BUILD FAILED!", json.dumps(build_info, indent=2), file=sys.stderr, flush=True)
        return 1
    print(f"[runner] Compiled OK via {build_info['used']} in {build_info['attempts'][-1]['elapsed_sec']}s", flush=True)

    warmstart_csv = work_dir / "warmstart" / "cleanroom_wave7_current.csv"
    if not warmstart_csv.is_file():
        raise FileNotFoundError(f"Missing warm-start CSV: {warmstart_csv}")

    ids_file = work_dir / f"shard_{shard_idx:02d}_ids.txt"
    ids_file.write_text("\\n".join(puzzle_ids) + "\\n", encoding="utf-8")

    raw_out_dir = work_dir / f"raw_out_{shard_idx:02d}"
    raw_out_dir.mkdir(parents=True, exist_ok=True)
    raw_csv = work_dir / f"raw_shard_{shard_idx:02d}.csv"
    bench_json = output_dir / f"shard_{shard_idx:02d}_bench.json"
    engine_log = output_dir / f"shard_{shard_idx:02d}_d2_engine.log"

    seed = 137 + shard_idx * 1000
    cmd = [
        build_info["binary"],
        "--puzzles", str(puzzles_csv),
        "--init", str(warmstart_csv),
        "--ids", str(ids_file),
        "--out-dir", str(raw_out_dir),
        "--out-csv", str(raw_csv),
        "--bench-json", str(bench_json),
        "--seconds-per-puzzle", "50",
        "--gpus", str(n_gpus),
        "--bloom-mb", "3072",
        "--max-d2-pairs", "24000000",
        "--seed", str(seed),
    ]

    print(
        f"[runner] Launching d2_engine shard={shard_idx:02d} n={len(puzzle_ids)} "
        f"50s/p gpus={n_gpus} bloom_mb=3072 max_d2_pairs=24000000 seed={seed}",
        flush=True,
    )

    # Background GPU telemetry sampler (every 15s)
    stop_tel = threading.Event()
    tel_samples = {i: {"mem_used": [], "util_gpu": [], "util_mem": [], "temp": []} for i in range(n_gpus)}

    def telemetry_loop():
        while not stop_tel.wait(15.0):
            try:
                rows = query_nvidia_smi_rows()
                for r in rows:
                    idx = r["index"]
                    if idx in tel_samples:
                        tel_samples[idx]["mem_used"].append(r["mem_used_mib"])
                        tel_samples[idx]["util_gpu"].append(r["util_gpu_pct"])
                        tel_samples[idx]["util_mem"].append(r["util_mem_pct"])
                        tel_samples[idx]["temp"].append(r["temp_c"])
            except Exception:
                pass

    tel_thread = threading.Thread(target=telemetry_loop, daemon=True)
    tel_thread.start()

    timed_out = False
    t_solve0 = time.perf_counter()
    with engine_log.open("w", encoding="utf-8") as logf:
        proc = subprocess.Popen(
            cmd,
            cwd=str(work_dir),
            stdout=logf,
            stderr=subprocess.STDOUT,
            text=True,
            start_new_session=True,
        )
        try:
            rc = proc.wait(timeout=solver_timeout)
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

    solve_elapsed = round(time.perf_counter() - t_solve0, 2)
    stop_tel.set()
    tel_thread.join(timeout=5.0)

    # Summarize GPU telemetry
    gpu_telemetry = {}
    for idx, d in tel_samples.items():
        if d["mem_used"]:
            gpu_telemetry[f"gpu_{idx}"] = {
                "samples": len(d["mem_used"]),
                "mem_used_peak_mib": round(max(d["mem_used"]), 1),
                "mem_used_median_mib": round(statistics.median(d["mem_used"]), 1),
                "util_gpu_mean_pct": round(statistics.mean(d["util_gpu"]), 1),
                "util_gpu_median_pct": round(statistics.median(d["util_gpu"]), 1),
                "util_gpu_max_pct": round(max(d["util_gpu"]), 1),
                "util_mem_mean_pct": round(statistics.mean(d["util_mem"]), 1),
                "temp_max_c": round(max(d["temp"]), 1),
            }

    # Monotone safety merge against Wave 7 warm-start
    warm_map = load_csv_map(warmstart_csv)
    cand_map = load_csv_map(raw_csv) if raw_csv.is_file() else {}

    # Harvest per-puzzle JSONs from raw_out_dir (ensures recovery even on partial/timeout)
    json_harvested = 0
    for pid in puzzle_ids:
        jp = raw_out_dir / f"{pid}.json"
        if jp.is_file():
            try:
                obj = json.loads(jp.read_text(encoding="utf-8"))
                prog = obj.get("program")
                if isinstance(prog, list) and obj.get("valid", True):
                    prog_str = json.dumps(prog, separators=(",", ":"))
                    if pid not in cand_map or len(prog) < program_len(cand_map[pid]):
                        cand_map[pid] = prog_str
                    json_harvested += 1
            except Exception:
                pass

    final_rows = []
    init_total = 0
    best_total = 0
    improved_cnt = 0
    fallback_cnt = 0
    regressed_blocked_cnt = 0

    for pid in puzzle_ids:
        w_prog = warm_map[pid]
        w_len = program_len(w_prog)
        init_total += w_len

        c_prog = cand_map.get(pid)
        c_len = program_len(c_prog) if c_prog is not None else 10**9

        if c_prog is not None and c_len <= w_len and c_len <= 4096 and len(c_prog.encode("utf-8")) <= 131072:
            chosen = c_prog
            chosen_len = c_len
            if c_len < w_len:
                improved_cnt += 1
        else:
            chosen = w_prog
            chosen_len = w_len
            fallback_cnt += 1
            if c_prog is not None and c_len > w_len:
                regressed_blocked_cnt += 1

        best_total += chosen_len
        final_rows.append((pid, chosen))

    out_csv = output_dir / f"shard_{shard_idx:02d}.csv"
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "program"])
        writer.writerows(final_rows)

    log_tail = ""
    if engine_log.is_file():
        log_txt = engine_log.read_text(encoding="utf-8", errors="replace")
        log_tail = log_txt[-6000:]

    stats = {
        "shard_index": shard_idx,
        "puzzle_count": len(puzzle_ids),
        "n_gpus": n_gpus,
        "gpus_init": gpu_rows_init,
        "gpu_telemetry": gpu_telemetry,
        "nvcc_version": nvcc_ver["stdout"].strip(),
        "gxx_version": gxx_ver["stdout"].splitlines()[0] if gxx_ver["stdout"] else "",
        "build_used": build_info["used"],
        "build_sec": build_info["attempts"][-1]["elapsed_sec"],
        "d2_engine_rc": rc,
        "d2_engine_timed_out": timed_out,
        "solve_elapsed_sec": solve_elapsed,
        "total_elapsed_sec": round(time.perf_counter() - t0, 2),
        "json_harvested": json_harvested,
        "init_total_ops": init_total,
        "best_total_ops": best_total,
        "delta_ops": best_total - init_total,
        "improved_puzzles": improved_cnt,
        "fallback_puzzles": fallback_cnt,
        "regressed_blocked": regressed_blocked_cnt,
        "out_csv": str(out_csv),
        "bench_json": str(bench_json) if bench_json.is_file() else None,
        "log_tail": log_tail,
    }
    stats_path = output_dir / f"shard_{shard_idx:02d}_stats.json"
    stats_path.write_text(json.dumps(stats, indent=2) + "\\n", encoding="utf-8")

    print(
        f"[runner] DONE shard={shard_idx:02d} n={len(puzzle_ids)} gpus={n_gpus} "
        f"init={init_total} best={best_total} delta={best_total - init_total} "
        f"improved={improved_cnt} fallback={fallback_cnt} rc={rc} timed_out={timed_out} "
        f"solve_sec={solve_elapsed}s",
        flush=True,
    )
    print(f"[runner] GPU telemetry: {json.dumps(gpu_telemetry)}", flush=True)
    return 0 if (rc == 0 and not timed_out) else 1


if __name__ == "__main__":
    raise SystemExit(main())
'''


def build_stratified_shards() -> list[dict]:
    meta = json.loads(SCORED_META_PATH.read_text(encoding="utf-8"))["puzzles"]

    warm_lens: dict[str, int] = {}
    with WARMSTART_SRC.open("r", encoding="utf-8", newline="") as f:
        r = csv.reader(f)
        hdr = next(r, None)
        if hdr != ["id", "program"]:
            raise ValueError(f"Unexpected warmstart header: {hdr}")
        for row in r:
            if len(row) >= 2 and row[0].strip():
                warm_lens[row[0].strip()] = len(json.loads(row[1]))

    # Collect all 474 independent (242) + mixed (232) scored puzzles
    by_family: dict[str, list[dict]] = {"independent": [], "mixed": []}
    for pid, info in meta.items():
        fam = info["predicted_family"]
        if fam in by_family:
            by_family[fam].append({
                "id": pid,
                "family": fam,
                "log10_max_target": float(info["log10_max_target"]),
                "ceiling_band": str(info["ceiling_band"]),
                "n_targets": int(info["n_targets"]),
                "warm_ops": int(warm_lens[pid]),
            })

    assert len(by_family["independent"]) == 242, len(by_family["independent"])
    assert len(by_family["mixed"]) == 232, len(by_family["mixed"])

    # Stratified snake assignment within each family sorted by bit-width, ceiling_band, targets, warm_ops
    buckets: list[list[dict]] = [[], []]
    for fam in ("independent", "mixed"):
        items = sorted(
            by_family[fam],
            key=lambda x: (x["log10_max_target"], x["ceiling_band"], x["n_targets"], x["warm_ops"], x["id"]),
        )
        for i, item in enumerate(items):
            # Snake pattern: 0, 1, 1, 0, 0, 1, 1, 0 ...
            pair_idx = i // 2
            slot = (i % 2) if (pair_idx % 2 == 0) else (1 - (i % 2))
            buckets[slot].append(item)

    shards = []
    for si, items in enumerate(buckets):
        # Order descending by (n_targets, log10_max_target) for zero tail imbalance across 2 GPUs
        items_ordered = sorted(
            items,
            key=lambda x: (-x["n_targets"], -x["log10_max_target"], x["id"]),
        )
        fam_counts = dict(Counter(x["family"] for x in items_ordered))
        band_counts = dict(Counter(x["ceiling_band"] for x in items_ordered))
        shards.append({
            "shard_index": si,
            "puzzle_count": len(items_ordered),
            "family_counts": fam_counts,
            "ceiling_band_counts": band_counts,
            "total_targets": sum(x["n_targets"] for x in items_ordered),
            "warm_total_ops": sum(x["warm_ops"] for x in items_ordered),
            "mean_log10_max_target": round(
                sum(x["log10_max_target"] for x in items_ordered) / len(items_ordered), 4
            ),
            "puzzle_ids": [x["id"] for x in items_ordered],
        })

    assert shards[0]["puzzle_count"] == 237 and shards[1]["puzzle_count"] == 237
    assert len(set(shards[0]["puzzle_ids"]) | set(shards[1]["puzzle_ids"])) == 474

    SHARDS_FILE.parent.mkdir(parents=True, exist_ok=True)
    SHARDS_FILE.write_text(json.dumps(shards, indent=2) + "\n", encoding="utf-8")
    return shards


def prepare_snapshot() -> None:
    if SNAP_DIR.exists():
        shutil.rmtree(SNAP_DIR)
    (SNAP_DIR / "cuda" / "d2_engine").mkdir(parents=True, exist_ok=True)
    (SNAP_DIR / "cpp" / "include").mkdir(parents=True, exist_ok=True)
    (SNAP_DIR / "cpp" / "scheduler").mkdir(parents=True, exist_ok=True)
    (SNAP_DIR / "warmstart").mkdir(parents=True, exist_ok=True)
    (SNAP_DIR / "shards").mkdir(parents=True, exist_ok=True)

    # Copy exact clean-room CUDA D2 v6 source files (no .o or compiled binaries!)
    d2_src = WORKSPACE_ROOT / "cuda/d2_engine"
    d2_files = (
        "Makefile",
        "fast_arith.hpp",
        "gpu_d2_oracle.cuh",
        "gpu_d2_oracle.cu",
        "io_utils.hpp",
        "lateral_solver.hpp",
        "lateral_solver.cpp",
        "main.cpp",
        "num_theory.hpp",
        "seed_constructor.hpp",
    )
    for fname in d2_files:
        src = d2_src / fname
        if not src.is_file():
            raise FileNotFoundError(f"Missing required CUDA D2 v6 source: {src}")
        shutil.copy2(src, SNAP_DIR / "cuda/d2_engine" / fname)

    shutil.copy2(WORKSPACE_ROOT / "cpp/include/verifier.hpp", SNAP_DIR / "cpp/include/verifier.hpp")
    shutil.copy2(WORKSPACE_ROOT / "cpp/scheduler/reg_sched.hpp", SNAP_DIR / "cpp/scheduler/reg_sched.hpp")
    shutil.copy2(WORKSPACE_ROOT / "cpp/scheduler/Makefile", SNAP_DIR / "cpp/scheduler/Makefile")

    if not WARMSTART_SRC.is_file():
        raise FileNotFoundError(f"Missing warm-start CSV: {WARMSTART_SRC}")
    shutil.copy2(WARMSTART_SRC, SNAP_DIR / "warmstart/cleanroom_wave7_current.csv")
    shutil.copy2(SHARDS_FILE, SNAP_DIR / "shards/stratified_im474_2_shards.json")

    runner_path = SNAP_DIR / "cuda_v6_worker_runner.py"
    runner_path.write_text(CUDA_V6_RUNNER_SRC, encoding="utf-8")
    runner_path.chmod(0o755)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-package", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--accelerator", default="NvidiaTeslaT4")
    parser.add_argument(
        "--shards",
        default="0,1",
        help="Comma-separated shard indices to push immediately (default: 0,1)",
    )
    args = parser.parse_args()

    username = get_username()
    dataset_ref = f"{username}/{DATASET_SLUG}"

    shards = build_stratified_shards()
    for s in shards:
        print(
            f"[SHARD {s['shard_index']:02d}] n={s['puzzle_count']} fam={s['family_counts']} "
            f"bands={s['ceiling_band_counts']} targets={s['total_targets']} "
            f"warm_ops={s['warm_total_ops']} mean_log10={s['mean_log10_max_target']}",
            flush=True,
        )

    pkg_info = None
    if not args.skip_package:
        prepare_snapshot()
        staged = build_staged_dataset(
            slug=DATASET_SLUG,
            title=DATASET_TITLE,
            username=username,
            includes=["cuda", "cpp", "warmstart", "shards", "cuda_v6_worker_runner.py"],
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
                version_notes="Clean-room CUDA D2 v6 (sm_75, --gpus 2) + Wave 7 warm-start (149,221 ops) + stratified im474 2-shards",
                wait_ready=True,
                wait_timeout=180,
            )
            print(
                f"[PKG] pushed {dataset_ref} v{pushed['version_number']} private={pushed['is_private']} "
                f"status={pushed['status']} upload={pushed['upload_sec']}s wait={pushed['ready_wait_sec']}s",
                flush=True,
            )
            pkg_info = {"staged": staged, "pushed": pushed}
        else:
            pkg_info = {"staged": staged, "pushed": None}

    push_now_indices = {int(x) for x in args.shards.split(",") if x.strip()}

    batch_gen_dir = DEFAULT_GENERATED_DIR / BATCH_ID
    batch_out_dir = DEFAULT_OUTPUTS_DIR / BATCH_ID
    batch_gen_dir.mkdir(parents=True, exist_ok=True)
    batch_out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = batch_out_dir / "batch_manifest.json"

    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        workers_by_idx = {w["shard_index"]: w for w in manifest.get("workers", [])}
    else:
        manifest = {
            "batch_id": BATCH_ID,
            "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "mode": "gpu",
            "accelerator": args.accelerator,
            "dataset_ref": dataset_ref,
            "competition_slug": COMPETITION_SLUG,
            "split": "scored_im474",
            "total_puzzles": 474,
            "num_workers": len(shards),
            "output_dir": str(batch_out_dir),
            "package": pkg_info,
            "workers": [],
        }
        workers_by_idx = {}

    if pkg_info:
        manifest["package"] = pkg_info
    manifest["accelerator"] = args.accelerator

    import kaggle

    run_cmd = "python3 /tmp/santa_work/cuda_v6_worker_runner.py {shard_spec}"

    for shard in shards:
        si = int(shard["shard_index"])
        slug_tail = f"santa-2026-gpu-v6-shard-{si:02d}"
        kernel_ref = f"{username}/{slug_tail}"
        title = slugify_title_from_slug(slug_tail)
        worker_dir = batch_gen_dir / f"worker_{si:02d}"
        worker_dir.mkdir(parents=True, exist_ok=True)

        worker_cfg = {
            "batch_id": BATCH_ID,
            "shard_index": si,
            "num_shards": len(shards),
            "split": "scored_im474",
            "puzzle_ids": shard["puzzle_ids"],
            "mode": "gpu",
            "threads": 4,
            "time_budget_sec": 21600,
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
        rec = {
            "shard_index": si,
            "kernel_ref": kernel_ref,
            "worker_dir": str(worker_dir),
            "accelerator": args.accelerator,
            "puzzle_count": len(shard["puzzle_ids"]),
            "total_targets": shard["total_targets"],
            "warm_total_ops": shard["warm_total_ops"],
            "family_counts": shard["family_counts"],
            "puzzle_ids": shard["puzzle_ids"],
            "pushed": bool(prev.get("pushed", False)),
            "completed": bool(prev.get("completed", False)),
            "failed": bool(prev.get("failed", False)),
            "push_error": prev.get("push_error"),
        }
        if prev.get("version_number"):
            rec["version_number"] = prev["version_number"]

        if not args.dry_run and si in push_now_indices and not rec["pushed"] and not rec["completed"]:
            t0 = time.perf_counter()
            resp = kaggle.api.kernels_push(
                str(worker_dir),
                timeout=None,
                acc=args.accelerator,
                no_run=False,
            )
            push_sec = round(time.perf_counter() - t0, 3)
            rec["push_sec"] = push_sec

            invalid_sources = {
                "dataset": list(getattr(resp, "invalidDatasetSources", None) or []),
                "competition": list(getattr(resp, "invalidCompetitionSources", None) or []),
                "kernel": list(getattr(resp, "invalidKernelSources", None) or []),
            }
            if resp is None or getattr(resp, "error", None) or any(invalid_sources.values()):
                err = getattr(resp, "error", None) or f"invalid_sources={invalid_sources}"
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
                    f"gpu={server_meta['enable_gpu']} shape={server_meta['machine_shape']} "
                    f"({push_sec}s, {rec['puzzle_count']} puzzles)",
                    flush=True,
                )

        workers_by_idx[si] = rec
        manifest["workers"] = [workers_by_idx[k] for k in sorted(workers_by_idx.keys())]
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    pushed_cnt = sum(1 for w in manifest["workers"] if w.get("pushed"))
    deferred = [w["shard_index"] for w in manifest["workers"] if not w.get("pushed") and not w.get("completed")]
    print(f"[LAUNCH DONE] pushed={pushed_cnt}/{len(shards)} deferred={deferred} manifest={manifest_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
