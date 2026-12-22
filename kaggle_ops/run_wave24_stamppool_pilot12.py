#!/usr/bin/env python3
"""TASK-134: Wave 24 Rank 1 Pilot — StampPool-GPU (cuda/stamppool_gpu/).

Strict compliance:
  - ZERO local nvcc/g++/solver compute on workstation.
  - Private dataset: cataluna84/santa-2026-wave24-stamppool-pilot12 (server-verified private).
  - Idle private 2x Tesla T4 GPU slug ONLY: cataluna84/santa-2026-smoke-gpu
    (enable_gpu=True, machine_shape="NvidiaTeslaT4", is_private=True, enable_internet=False).
  - Hard GPU cap <= 0.50h total (Stage 0 ~0.015h + Pilot-12 ~0.30h).
  - Does NOT modify store/ or submissions/ (read-only).
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List

WORKSPACE_ROOT = Path("/home/cataluna84/Documents/Workspace/santa_2026_kaggle")
sys.path.insert(0, str(WORKSPACE_ROOT))

from kaggle_ops.common import (
    COMPETITION_SLUG,
    DEFAULT_GENERATED_DIR,
    enforce_private_kernel_metadata,
    get_kaggle_bin,
    get_quota_summary,
    get_username,
    run_cli,
    slugify_title_from_slug,
    verify_kernel_private_on_server,
)
from kaggle_ops.package_dataset import build_staged_dataset, push_private_dataset
from kaggle_ops.worker_template import render_worker_script

csv.field_size_limit(16 * 1024 * 1024)

DATASET_SLUG = "santa-2026-wave24-stamppool-pilot12"
DATASET_TITLE = "Santa 2026 Wave24 StampPool Pilot12"
BATCH_ID = "wave24_stamppool_pilot12"
KERNEL_SLUG = "santa-2026-smoke-gpu"

RUN_DIR = WORKSPACE_ROOT / "runs" / BATCH_ID
GEN_DIR = DEFAULT_GENERATED_DIR / BATCH_ID
HEAD_CSV = WORKSPACE_ROOT / "submissions" / "cleanroom_wave8_current.csv"

# 12 independent puzzles (max(sv) > 50): 4x 40b, 4x 50b, 4x 60b
ORDERED_IDS: List[str] = [
    # 40b (incl. scored_0098)
    "scored_0098", "scored_0850", "scored_0520", "scored_0481",
    # 50b (incl. scored_0001)
    "scored_0001", "scored_0813", "scored_0677", "scored_0941",
    # 60b (incl. scored_0002 and scored_0183)
    "scored_0002", "scored_0183", "scored_0075", "scored_0255",
]

STAGE0_RUNNER_SRC = r'''#!/usr/bin/env python3
"""Remote Kaggle 2xT4 Stage 0:
  - Clean nvcc -O3 -arch=sm_75 -std=c++17 build (0 warnings)
  - Run ./test_stamppool_gpu unit test suite
  - Quick 15s diagnostic smoke on scored_0098 (40b, GPU0), scored_0001 (50b, GPU1), and scored_0002 (60b, GPU0)
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path


def run(cmd: list[str], cwd: Path, timeout: int = 300) -> dict:
    t0 = time.perf_counter()
    cp = subprocess.run(cmd, cwd=str(cwd), capture_output=True, text=True, timeout=timeout, check=False)
    return {
        "cmd": " ".join(cmd),
        "returncode": cp.returncode,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "stdout": cp.stdout,
        "stderr": cp.stderr,
    }


def main() -> int:
    t_all = time.perf_counter()
    work_root = Path(os.environ.get("SANTA_WORK_DIR", "/tmp/santa_work")).resolve()
    out_dir = Path(os.environ.get("SANTA_OUTPUT_DIR", "/kaggle/working")).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    puzzles_csv = Path(os.environ.get("SANTA_PUZZLES_CSV", "/kaggle/input/competitions/santa-2026/puzzles.csv")).resolve()
    src_dir = work_root / "cuda" / "stamppool_gpu"

    smi = run(["nvidia-smi", "--query-gpu=index,name,memory.total,memory.free", "--format=csv"], src_dir, 30)
    nvcc_v = run(["nvcc", "--version"], src_dir, 30)
    run(["make", "clean"], src_dir, 30)
    build_r = run(["make", "all"], src_dir, 240)

    warn_lines = [
        ln for ln in (build_r["stderr"] + "\n" + build_r["stdout"]).splitlines()
        if "warning:" in ln.lower()
    ]

    test_r = None
    smoke_r = {}
    if build_r["returncode"] == 0:
        test_r = run(["./test_stamppool_gpu"], src_dir, 180)
        if test_r["returncode"] == 0:
            # Quick 15s/puzzle diagnostic smoke across 40b, 50b, 60b in parallel on 2xT4
            log0 = out_dir / "smoke_gpu0.log"
            log1 = out_dir / "smoke_gpu1.log"
            cmd0 = [
                str(src_dir / "stamppool_gpu"),
                "--puzzles", str(puzzles_csv),
                "--ids", "scored_0098,scored_0002",
                "--gpu", "0", "--time-sec", "15", "--max-regs", "47",
                "--out-csv", str(out_dir / "smoke_gpu0.csv"),
                "--stats-json", str(out_dir / "smoke_gpu0_stats.json"),
            ]
            cmd1 = [
                str(src_dir / "stamppool_gpu"),
                "--puzzles", str(puzzles_csv),
                "--ids", "scored_0001,scored_0183",
                "--gpu", "1", "--time-sec", "15", "--max-regs", "47",
                "--out-csv", str(out_dir / "smoke_gpu1.csv"),
                "--stats-json", str(out_dir / "smoke_gpu1_stats.json"),
            ]
            t_s0 = time.perf_counter()
            with log0.open("w", encoding="utf-8") as f0, log1.open("w", encoding="utf-8") as f1:
                p0 = subprocess.Popen(cmd0, cwd=str(src_dir), stdout=f0, stderr=subprocess.STDOUT)
                p1 = subprocess.Popen(cmd1, cwd=str(src_dir), stdout=f1, stderr=subprocess.STDOUT)
                rc0 = p0.wait()
                rc1 = p1.wait()
            smoke_r = {
                "rc0": rc0,
                "rc1": rc1,
                "wall_sec": round(time.perf_counter() - t_s0, 2),
                "log0": log0.read_text(encoding="utf-8", errors="replace"),
                "log1": log1.read_text(encoding="utf-8", errors="replace"),
            }

    report = {
        "stage": "stage0_build_tests_smoke",
        "nvidia_smi": smi["stdout"].strip(),
        "nvcc_version": nvcc_v["stdout"].strip(),
        "build": build_r,
        "warning_count": len(warn_lines),
        "warning_lines": warn_lines[:50],
        "unit_tests": test_r,
        "smoke": smoke_r,
        "wall_total_sec": round(time.perf_counter() - t_all, 2),
        "passed": (
            build_r["returncode"] == 0
            and test_r is not None
            and test_r["returncode"] == 0
            and smoke_r.get("rc0") == 0
            and smoke_r.get("rc1") == 0
        ),
    }
    (out_dir / "stage0_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("=== BUILD STDOUT ===\n" + build_r["stdout"])
    if build_r["stderr"]:
        print("=== BUILD STDERR ===\n" + build_r["stderr"])
    print(f"=== WARNING COUNT: {len(warn_lines)} ===")
    if test_r is not None:
        print("=== UNIT TESTS ===\n" + test_r["stdout"])
        if test_r["stderr"]:
            print(test_r["stderr"])
    if smoke_r:
        print("=== SMOKE GPU0 ===\n" + smoke_r["log0"])
        print("=== SMOKE GPU1 ===\n" + smoke_r["log1"])
    print(f"=== STAGE 0 PASSED: {report['passed']} (wall={report['wall_total_sec']}s) ===")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
'''

PILOT12_RUNNER_SRC = r'''#!/usr/bin/env python3
"""Remote Kaggle 2x Tesla T4 runner for Wave 24 StampPool-GPU 12-Puzzle Pilot:
  1. Build cuda/stamppool_gpu (nvcc -O3 -arch=sm_75 -std=c++17) + run unit tests
  2. Build cpp/triwalk_v9 (g++ -O3 -std=c++20 -march=native -fopenmp)
  3. Arm 1 (Raw Cold): 6 puzzles on GPU0 + 6 puzzles on GPU1 in parallel (125s/puzzle)
  4. Arm 2 (Cold -> TW9): 90s/puzzle CPU polish across 4 host CPU threads (zero extra GPU time)
"""

from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path

csv.field_size_limit(16 * 1024 * 1024)

ORDERED_IDS = [
    "scored_0098", "scored_0850", "scored_0520", "scored_0481",
    "scored_0001", "scored_0813", "scored_0677", "scored_0941",
    "scored_0002", "scored_0183", "scored_0075", "scored_0255",
]

GPU0_IDS = ["scored_0183", "scored_0075", "scored_0001", "scored_0677", "scored_0098", "scored_0520"]
GPU1_IDS = ["scored_0002", "scored_0255", "scored_0813", "scored_0941", "scored_0850", "scored_0481"]

BAND_40_IDS = ["scored_0098", "scored_0850", "scored_0520", "scored_0481"]
BAND_GE46_IDS = [
    "scored_0001", "scored_0813", "scored_0677", "scored_0941",
    "scored_0002", "scored_0183", "scored_0075", "scored_0255",
]

GPU_TIME_SEC = 125
TW9_SEC_PER_PUZZLE = 90
TW9_SEED = 202624134

FLAGS_40_45 = [
    "--soft-reg-cap", "52",
    "--no-17d", "--no-17e", "--no-move18",
    "--no-hub-insert", "--no-internal-lll", "--no-midtree-rr",
    "--no-cold-island",
]

FLAGS_GE46 = [
    "--soft-reg-cap", "52",
    "--no-17d", "--no-17e", "--no-move18",
    "--no-hub-insert", "--no-mitm3", "--no-internal-lll", "--no-midtree-rr",
    "--no-cold-island",
]


def load_csv_map(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    if not path.is_file():
        return out
    with path.open("r", encoding="utf-8", newline="") as f:
        r = csv.reader(f)
        next(r, None)
        for row in r:
            if len(row) >= 2 and row[0].strip():
                out[row[0].strip()] = row[1].strip()
    return out


def write_csv(path: Path, ids: list[str], prog_map: dict[str, str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["id", "program"])
        for pid in ids:
            if pid in prog_map:
                w.writerow([pid, prog_map[pid]])


def prog_len(prog_json: str) -> int:
    return len(json.loads(prog_json))


def main() -> int:
    t_all = time.perf_counter()
    work_root = Path(os.environ.get("SANTA_WORK_DIR", "/tmp/santa_work")).resolve()
    out_dir = Path(os.environ.get("SANTA_OUTPUT_DIR", "/kaggle/working")).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    puzzles_csv = Path(os.environ.get("SANTA_PUZZLES_CSV", "/kaggle/input/competitions/santa-2026/puzzles.csv")).resolve()

    cuda_dir = work_root / "cuda" / "stamppool_gpu"
    tw9_dir = work_root / "cpp" / "triwalk_v9"

    # 1) Build cuda/stamppool_gpu + unit tests
    print("=== [1/4] Building cuda/stamppool_gpu ===", flush=True)
    subprocess.run(["make", "clean"], cwd=str(cuda_dir), check=True)
    b_cuda = subprocess.run(["make", "all"], cwd=str(cuda_dir), capture_output=True, text=True, check=False)
    print(b_cuda.stdout, flush=True)
    if b_cuda.stderr:
        print(b_cuda.stderr, flush=True)
    if b_cuda.returncode != 0:
        print("[FATAL] cuda/stamppool_gpu build failed!", flush=True)
        return 1

    ut = subprocess.run(["./test_stamppool_gpu"], cwd=str(cuda_dir), capture_output=True, text=True, check=False)
    print(ut.stdout, flush=True)
    if ut.stderr:
        print(ut.stderr, flush=True)
    if ut.returncode != 0:
        print("[FATAL] unit tests failed!", flush=True)
        return 1

    # 2) Build cpp/triwalk_v9
    print("=== [2/4] Building cpp/triwalk_v9 ===", flush=True)
    b_tw9 = subprocess.run(
        [
            "g++", "-O3", "-std=c++20", "-march=native", "-fopenmp",
            "-Wall", "-Wextra", "-Wpedantic", "-Werror",
            "-o", "triwalk_v9", "triwalk_cli.cpp",
        ],
        cwd=str(tw9_dir), capture_output=True, text=True, check=False,
    )
    if b_tw9.stdout:
        print(b_tw9.stdout, flush=True)
    if b_tw9.stderr:
        print(b_tw9.stderr, flush=True)
    if b_tw9.returncode != 0:
        print("[FATAL] triwalk_v9 build failed!", flush=True)
        return 1

    # 3) Arm 1: StampPool-GPU Raw Cold (6 puzzles GPU0 + 6 puzzles GPU1 in parallel)
    print(f"=== [3/4] Arm 1: StampPool-GPU Raw Cold ({GPU_TIME_SEC}s/p, 2xT4 parallel) ===", flush=True)
    t_gpu0 = time.perf_counter()
    cold0_csv = out_dir / "cold_gpu0.csv"
    cold1_csv = out_dir / "cold_gpu1.csv"
    cold0_stats = out_dir / "cold_gpu0_stats.json"
    cold1_stats = out_dir / "cold_gpu1_stats.json"
    log0 = out_dir / "cold_gpu0.log"
    log1 = out_dir / "cold_gpu1.log"

    cmd0 = [
        str(cuda_dir / "stamppool_gpu"),
        "--puzzles", str(puzzles_csv),
        "--ids", ",".join(GPU0_IDS),
        "--gpu", "0", "--time-sec", str(GPU_TIME_SEC),
        "--max-regs", "47", "--seed", "2401001",
        "--out-csv", str(cold0_csv),
        "--stats-json", str(cold0_stats),
    ]
    cmd1 = [
        str(cuda_dir / "stamppool_gpu"),
        "--puzzles", str(puzzles_csv),
        "--ids", ",".join(GPU1_IDS),
        "--gpu", "1", "--time-sec", str(GPU_TIME_SEC),
        "--max-regs", "47", "--seed", "2402001",
        "--out-csv", str(cold1_csv),
        "--stats-json", str(cold1_stats),
    ]
    with log0.open("w", encoding="utf-8") as f0, log1.open("w", encoding="utf-8") as f1:
        p0 = subprocess.Popen(cmd0, cwd=str(cuda_dir), stdout=f0, stderr=subprocess.STDOUT)
        p1 = subprocess.Popen(cmd1, cwd=str(cuda_dir), stdout=f1, stderr=subprocess.STDOUT)
        rc0 = p0.wait()
        rc1 = p1.wait()
    wall_gpu = round(time.perf_counter() - t_gpu0, 2)
    print(f"=== Arm 1 finished: rc0={rc0} rc1={rc1} wall={wall_gpu}s ===", flush=True)
    print("--- cold_gpu0.log ---\n" + log0.read_text(encoding="utf-8", errors="replace"), flush=True)
    print("--- cold_gpu1.log ---\n" + log1.read_text(encoding="utf-8", errors="replace"), flush=True)

    cold_map: dict[str, str] = {}
    cold_map.update(load_csv_map(cold0_csv))
    cold_map.update(load_csv_map(cold1_csv))
    raw_cold_csv = out_dir / "stamppool_raw_cold.csv"
    write_csv(raw_cold_csv, ORDERED_IDS, cold_map)

    if rc0 != 0 or rc1 != 0 or len(cold_map) != len(ORDERED_IDS):
        print(f"[FATAL] Arm 1 incomplete: len(cold_map)={len(cold_map)}", flush=True)
        return 1

    # 4) Arm 2: Cold -> Triwalk v9 (90s/puzzle CPU polish across 4 threads)
    print(f"=== [4/4] Arm 2: Cold -> Triwalk v9 ({TW9_SEC_PER_PUZZLE}s/p, 4 CPU threads) ===", flush=True)
    t_tw0 = time.perf_counter()
    tw_work = work_root / "tw9_run"
    d40 = tw_work / "b40"
    d46 = tw_work / "b46"
    d40.mkdir(parents=True, exist_ok=True)
    d46.mkdir(parents=True, exist_ok=True)
    c40 = tw_work / "tw9_b40.csv"
    c46 = tw_work / "tw9_b46.csv"
    l40 = out_dir / "tw9_b40.log"
    l46 = out_dir / "tw9_b46.log"

    cmd_tw40 = [
        str(tw9_dir / "triwalk_v9"),
        "--puzzles", str(puzzles_csv),
        "--init", str(raw_cold_csv),
        "--ids", ",".join(BAND_40_IDS),
        "--seconds-per-puzzle", str(TW9_SEC_PER_PUZZLE),
        "--threads", "4",
        "--seed", str(TW9_SEED),
        *FLAGS_40_45,
        "--out-dir", str(d40),
        "--out-csv", str(c40),
    ]
    cmd_tw46 = [
        str(tw9_dir / "triwalk_v9"),
        "--puzzles", str(puzzles_csv),
        "--init", str(raw_cold_csv),
        "--ids", ",".join(BAND_GE46_IDS),
        "--seconds-per-puzzle", str(TW9_SEC_PER_PUZZLE),
        "--threads", "4",
        "--seed", str(TW9_SEED),
        *FLAGS_GE46,
        "--out-dir", str(d46),
        "--out-csv", str(c46),
    ]

    with l40.open("w", encoding="utf-8") as f40:
        rc_tw40 = subprocess.run(cmd_tw40, stdout=f40, stderr=subprocess.STDOUT, check=False).returncode
    with l46.open("w", encoding="utf-8") as f46:
        rc_tw46 = subprocess.run(cmd_tw46, stdout=f46, stderr=subprocess.STDOUT, check=False).returncode

    wall_tw9 = round(time.perf_counter() - t_tw0, 2)
    print(f"=== Arm 2 finished: rc40={rc_tw40} rc46={rc_tw46} wall={wall_tw9}s ===", flush=True)
    print("--- tw9_b40.log ---\n" + l40.read_text(encoding="utf-8", errors="replace"), flush=True)
    print("--- tw9_b46.log ---\n" + l46.read_text(encoding="utf-8", errors="replace"), flush=True)

    tw9_map: dict[str, str] = {}
    tw9_map.update(load_csv_map(c40))
    tw9_map.update(load_csv_map(c46))
    # Strict monotone fallback to raw cold if any TW9 puzzle didn't improve or failed
    final_tw9_map: dict[str, str] = {}
    for pid in ORDERED_IDS:
        cand = cold_map[pid]
        if pid in tw9_map and prog_len(tw9_map[pid]) < prog_len(cand):
            cand = tw9_map[pid]
        final_tw9_map[pid] = cand
    cold_tw9_csv = out_dir / "stamppool_cold_tw9.csv"
    write_csv(cold_tw9_csv, ORDERED_IDS, final_tw9_map)

    gpu_stats = []
    for sp in (cold0_stats, cold1_stats):
        if sp.is_file():
            gpu_stats.extend(json.loads(sp.read_text(encoding="utf-8")).get("puzzles", []))

    summary = {
        "batch_id": "wave24_stamppool_pilot12",
        "gpu_time_sec_per_puzzle": GPU_TIME_SEC,
        "tw9_sec_per_puzzle": TW9_SEC_PER_PUZZLE,
        "wall_gpu_sec": wall_gpu,
        "wall_tw9_sec": wall_tw9,
        "wall_total_sec": round(time.perf_counter() - t_all, 2),
        "rc": {"gpu0": rc0, "gpu1": rc1, "tw40": rc_tw40, "tw46": rc_tw46},
        "raw_cold_lengths": {pid: prog_len(cold_map[pid]) for pid in ORDERED_IDS},
        "cold_tw9_lengths": {pid: prog_len(final_tw9_map[pid]) for pid in ORDERED_IDS},
        "raw_cold_total": sum(prog_len(cold_map[pid]) for pid in ORDERED_IDS),
        "cold_tw9_total": sum(prog_len(final_tw9_map[pid]) for pid in ORDERED_IDS),
        "gpu_stats": gpu_stats,
    }
    (out_dir / "pilot12_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"=== PILOT12 COMPLETE: raw_cold={summary['raw_cold_total']} cold_tw9={summary['cold_tw9_total']} wall={summary['wall_total_sec']}s ===", flush=True)
    return 0 if (rc0 == 0 and rc1 == 0 and rc_tw40 == 0 and rc_tw46 == 0) else 1


if __name__ == "__main__":
    sys.exit(main())
'''


def stage_and_push_dataset(username: str) -> str:
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    stage0_runner = RUN_DIR / "stage0_runner.py"
    pilot12_runner = RUN_DIR / "pilot12_runner.py"
    stage0_runner.write_text(STAGE0_RUNNER_SRC, encoding="utf-8")
    pilot12_runner.write_text(PILOT12_RUNNER_SRC, encoding="utf-8")

    staged = build_staged_dataset(
        slug=DATASET_SLUG,
        title=DATASET_TITLE,
        username=username,
        includes=[
            "cuda/stamppool_gpu",
            "cpp/triwalk_v9",
            "cpp/include/verifier.hpp",
            "cpp/scheduler/reg_sched.hpp",
        ],
        extra_files=[
            (stage0_runner, "runners/stage0_runner.py"),
            (pilot12_runner, "runners/pilot12_runner.py"),
        ],
    )
    print(f"[dataset] Staged {staged['file_count']} files ({staged['tar_bytes']} bytes)")
    srv = push_private_dataset(
        stage_dir=Path(staged["stage_dir"]),
        dataset_ref=f"{username}/{DATASET_SLUG}",
        version_notes="Wave 24 StampPool-GPU clean-room bundle",
    )
    print(f"[dataset] Server-verified private: {json.dumps(srv)}")
    return f"{username}/{DATASET_SLUG}"


def push_gpu_kernel(username: str, dataset_ref: str, runner_rel: str, tag: str) -> str:
    kdir = GEN_DIR / tag
    kdir.mkdir(parents=True, exist_ok=True)
    script_path = kdir / f"{tag}.py"
    meta_path = kdir / "kernel-metadata.json"

    worker_cfg = {
        "batch_id": f"{BATCH_ID}_{tag}",
        "shard_index": 0,
        "num_shards": 1,
        "split": "scored",
        "mode": "gpu",
        "threads": 4,
        "time_budget_sec": 1500,  # <= 25 min hard cap
        "competition_slug": COMPETITION_SLUG,
        "dataset_ref": dataset_ref,
        "puzzle_ids": ORDERED_IDS,
        "run_cmd": f"python3 {{work_dir}}/{runner_rel}",
    }
    script_path.write_text(render_worker_script(worker_cfg), encoding="utf-8")

    meta = {
        "id": f"{username}/{KERNEL_SLUG}",
        "title": slugify_title_from_slug(KERNEL_SLUG),
        "code_file": script_path.name,
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": False,
        "dataset_sources": [dataset_ref],
        "competition_sources": [COMPETITION_SLUG],
        "kernel_sources": [],
        "model_sources": [],
        "machine_shape": "NvidiaTeslaT4",
    }
    enforce_private_kernel_metadata(meta)
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    kbin = get_kaggle_bin()
    cp = run_cli([kbin, "kernels", "push", "-p", str(kdir)], timeout=180)
    print(cp.stdout.strip())
    if cp.stderr.strip():
        print(cp.stderr.strip())
    if cp.returncode != 0 or "error" in (cp.stdout + cp.stderr).lower():
        raise RuntimeError(f"kaggle kernels push failed for {KERNEL_SLUG}: rc={cp.returncode} out={cp.stdout} err={cp.stderr}")

    srv = verify_kernel_private_on_server(f"{username}/{KERNEL_SLUG}")
    print(f"[kernel] Server-verified private GPU kernel: {json.dumps(srv)}")
    if not srv.get("is_private", False):
        raise RuntimeError(f"PRIVACY VIOLATION: server reported is_private={srv.get('is_private')}")
    return f"{username}/{KERNEL_SLUG}"


def poll_kernel(kernel_ref: str, poll_sec: int = 20, max_wait_sec: int = 2400) -> str:
    kbin = get_kaggle_bin()
    t0 = time.time()
    last_out = ""
    while True:
        cp = run_cli([kbin, "kernels", "status", kernel_ref], timeout=60)
        out = (cp.stdout + " " + cp.stderr).strip()
        if out != last_out:
            print(f"[poll +{int(time.time() - t0)}s] {out}", flush=True)
            last_out = out
        if "COMPLETE" in out:
            return "COMPLETE"
        if "ERROR" in out or "CANCEL" in out:
            return out
        if time.time() - t0 > max_wait_sec:
            return "TIMEOUT"
        time.sleep(poll_sec)


def pull_kernel_output(kernel_ref: str, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    kbin = get_kaggle_bin()
    cp = run_cli([kbin, "kernels", "output", kernel_ref, "-p", str(dest)], timeout=180)
    print(cp.stdout.strip())
    if cp.stderr.strip():
        print(cp.stderr.strip())
    if cp.returncode != 0:
        raise RuntimeError(f"kaggle kernels output failed: rc={cp.returncode}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage0", action="store_true", help="Stage private dataset and run Stage 0 build + unit tests + 15s smoke on 2xT4")
    ap.add_argument("--pilot12", action="store_true", help="Run full Pilot-12 (Raw Cold + Cold->TW9) on 2xT4")
    ap.add_argument("--repackage", action="store_true", help="Repackage and push private dataset before pilot12")
    ap.add_argument("--poll", action="store_true", help="Wait for pushed kernel to finish and pull outputs")
    ap.add_argument("--pull-stage0", action="store_true", help="Pull Stage 0 outputs")
    ap.add_argument("--pull-pilot12", action="store_true", help="Pull Pilot-12 outputs and verify via src.verifier")
    args = ap.parse_args()

    username = get_username()
    kref = f"{username}/{KERNEL_SLUG}"
    print("[quota_before]", json.dumps(get_quota_summary()))

    if args.stage0:
        ds_ref = stage_and_push_dataset(username)
        push_gpu_kernel(username, ds_ref, "runners/stage0_runner.py", "stage0")
        if args.poll:
            st = poll_kernel(kref, poll_sec=15, max_wait_sec=900)
            pull_kernel_output(kref, RUN_DIR / "stage0_out")
            print("[quota_after_stage0]", json.dumps(get_quota_summary()))
            if st != "COMPLETE":
                return 1
        return 0

    if args.pull_stage0:
        pull_kernel_output(kref, RUN_DIR / "stage0_out")
        print("[quota_now]", json.dumps(get_quota_summary()))
        return 0

    if args.pilot12:
        ds_ref = f"{username}/{DATASET_SLUG}"
        if args.repackage:
            ds_ref = stage_and_push_dataset(username)
        push_gpu_kernel(username, ds_ref, "runners/pilot12_runner.py", "pilot12")
        if args.poll:
            st = poll_kernel(kref, poll_sec=25, max_wait_sec=2400)
            pull_kernel_output(kref, RUN_DIR / "pilot12_out")
            for name in ("stamppool_raw_cold.csv", "stamppool_cold_tw9.csv", "pilot12_summary.json"):
                src = RUN_DIR / "pilot12_out" / name
                if src.is_file():
                    (RUN_DIR / name).write_bytes(src.read_bytes())
            print("[quota_after_pilot12]", json.dumps(get_quota_summary()))
            if st != "COMPLETE":
                return 1
        return 0

    if args.pull_pilot12:
        out_sub = RUN_DIR / "pilot12_out"
        pull_kernel_output(kref, out_sub)
        for name in ("stamppool_raw_cold.csv", "stamppool_cold_tw9.csv", "pilot12_summary.json"):
            src = out_sub / name
            if src.is_file():
                (RUN_DIR / name).write_bytes(src.read_bytes())
        print("[quota_after_pilot12]", json.dumps(get_quota_summary()))
        for csv_name in ("stamppool_raw_cold.csv", "stamppool_cold_tw9.csv"):
            p = RUN_DIR / csv_name
            if p.is_file():
                print(f"\n=== Verifying {csv_name} via src.verifier ===")
                cp = subprocess.run(
                    [str(WORKSPACE_ROOT / ".venv/bin/python"), "-m", "src.verifier",
                     "--puzzles", str(WORKSPACE_ROOT / "data" / "puzzles.csv"),
                     "--submission", str(p), "--allow-partial"],
                    cwd=str(WORKSPACE_ROOT),
                    check=False,
                )
                if cp.returncode != 0:
                    return cp.returncode
        return 0

    ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
