#!/usr/bin/env python3
"""TASK-136: Wave 25 Rank 2 Pilot — Hcub-SLP Mode B (cuda/hcub_slp_gpu/).

Strict compliance:
  - ZERO local nvcc/g++/solver compute on workstation.
  - Private dataset: cataluna84/santa-2026-wave25-hcub-slp-pilot12 (server-verified private).
  - Idle private 2x Tesla T4 GPU slug ONLY: cataluna84/santa-2026-smoke-gpu
    (enable_gpu=True, machine_shape="NvidiaTeslaT4", is_private=True, enable_internet=False).
  - Hard GPU cap <= 0.60h total across build + unit tests + 12-puzzle pilot.
  - Leaves store/ and submissions/cleanroom_wave8_current.csv strictly READ-ONLY.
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

DATASET_SLUG = "santa-2026-wave25-hcub-slp-pilot12"
DATASET_TITLE = "Santa 2026 Wave25 Hcub SLP Pilot12"
BATCH_ID = "wave25_hcub_slp_pilot12"
KERNEL_SLUG = "santa-2026-smoke-gpu"

RUN_DIR = WORKSPACE_ROOT / "runs" / BATCH_ID
GEN_DIR = DEFAULT_GENERATED_DIR / BATCH_ID
HEAD_CSV = WORKSPACE_ROOT / "submissions" / "cleanroom_wave8_current.csv"
INIT_SNAPSHOT_CSV = RUN_DIR / "init_head12.csv"

# 12 Rosetta Stone ind + mix puzzles from 138,665 head (6 ind + 6 mix, 40b..60b, incl. 3x pk48)
ORDERED_IDS: List[str] = [
    # 6 independent
    "scored_0098",  # 40b, K=32, 187 ops, pk44
    "scored_0703",  # 40b, K=29, 175 ops, pk33
    "scored_0001",  # 50b, K=32, 236 ops, pk45
    "scored_0865",  # 50b, K=32, 240 ops, pk43
    "scored_0002",  # 60b, K=28, 264 ops, pk46
    "scored_0183",  # 60b, K=32, 309 ops, pk48
    # 6 mixed
    "scored_0489",  # 40b, K=29, 151 ops, pk32
    "scored_0012",  # 50b, K=29, 187 ops, pk38
    "scored_0531",  # 55b, K=32, 194 ops, pk39
    "scored_0369",  # 60b, K=31, 251 ops, pk48
    "scored_0263",  # 60b, K=32, 253 ops, pk47
    "scored_0493",  # 60b, K=32, 257 ops, pk48
]

GPU0_IDS: List[str] = [
    "scored_0183", "scored_0493", "scored_0369",
    "scored_0001", "scored_0098", "scored_0489",
]
GPU1_IDS: List[str] = [
    "scored_0002", "scored_0263", "scored_0865",
    "scored_0531", "scored_0012", "scored_0703",
]

STAGE0_RUNNER_SRC = r'''#!/usr/bin/env python3
"""Remote Kaggle 2xT4 Stage 0:
  - Clean nvcc -O3 -arch=sm_75 -std=c++17 build (0 warnings)
  - Run ./test_hcub_slp_gpu unit test suite
  - Quick 20s diagnostic smoke on scored_0098 (GPU0) and scored_0183 (GPU1) in parallel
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
    init_csv = work_root / "inputs" / "init_head12.csv"
    src_dir = work_root / "cuda" / "hcub_slp_gpu"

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
        test_r = run(["./test_hcub_slp_gpu"], src_dir, 180)
        if test_r["returncode"] == 0:
            log0 = out_dir / "smoke_gpu0.log"
            log1 = out_dir / "smoke_gpu1.log"
            cmd0 = [
                str(src_dir / "hcub_slp_gpu"),
                "--puzzles", str(puzzles_csv),
                "--init-csv", str(init_csv),
                "--ids", "scored_0098,scored_0369",
                "--gpu", "0", "--time-sec", "20", "--seed", "25001",
                "--out-csv", str(out_dir / "smoke_gpu0.csv"),
                "--stats-json", str(out_dir / "smoke_gpu0_stats.json"),
            ]
            cmd1 = [
                str(src_dir / "hcub_slp_gpu"),
                "--puzzles", str(puzzles_csv),
                "--init-csv", str(init_csv),
                "--ids", "scored_0183,scored_0001",
                "--gpu", "1", "--time-sec", "20", "--seed", "25051",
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
    print("=== BUILD STDOUT ===\n" + build_r["stdout"], flush=True)
    if build_r["stderr"]:
        print("=== BUILD STDERR ===\n" + build_r["stderr"], flush=True)
    print(f"=== WARNING COUNT: {len(warn_lines)} ===", flush=True)
    if test_r is not None:
        print("=== UNIT TESTS ===\n" + test_r["stdout"], flush=True)
        if test_r["stderr"]:
            print(test_r["stderr"], flush=True)
    if smoke_r:
        print("=== SMOKE GPU0 ===\n" + smoke_r["log0"], flush=True)
        print("=== SMOKE GPU1 ===\n" + smoke_r["log1"], flush=True)
    print(f"=== STAGE 0 PASSED: {report['passed']} (wall={report['wall_total_sec']}s) ===", flush=True)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
'''

PILOT12_RUNNER_SRC = r'''#!/usr/bin/env python3
"""Remote Kaggle 2x Tesla T4 runner for Wave 25 Hcub-SLP Mode B 12-Puzzle Pilot:
  1. Clean nvcc -O3 -arch=sm_75 -std=c++17 build + unit tests
  2. Parallel 2xT4 execution: 6 puzzles on GPU0 + 6 puzzles on GPU1 (185s/puzzle => ~18.5 min wall)
  3. Monotone merge into hcub_slp_pilot12.csv + full pilot12_summary.json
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
    "scored_0098", "scored_0703", "scored_0001", "scored_0865", "scored_0002", "scored_0183",
    "scored_0489", "scored_0012", "scored_0531", "scored_0369", "scored_0263", "scored_0493",
]

GPU0_IDS = ["scored_0183", "scored_0493", "scored_0369", "scored_0001", "scored_0098", "scored_0489"]
GPU1_IDS = ["scored_0002", "scored_0263", "scored_0865", "scored_0531", "scored_0012", "scored_0703"]

TIME_SEC_PER_PUZZLE = 185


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
    init_csv = work_root / "inputs" / "init_head12.csv"
    src_dir = work_root / "cuda" / "hcub_slp_gpu"

    print("=== [1/3] Building cuda/hcub_slp_gpu ===", flush=True)
    subprocess.run(["make", "clean"], cwd=str(src_dir), check=True)
    b_res = subprocess.run(["make", "all"], cwd=str(src_dir), capture_output=True, text=True, check=False)
    print(b_res.stdout, flush=True)
    if b_res.stderr:
        print(b_res.stderr, flush=True)
    if b_res.returncode != 0:
        print("[FATAL] cuda/hcub_slp_gpu build failed!", flush=True)
        return 1

    print("=== [2/3] Running unit tests ===", flush=True)
    ut = subprocess.run(["./test_hcub_slp_gpu"], cwd=str(src_dir), capture_output=True, text=True, check=False)
    print(ut.stdout, flush=True)
    if ut.stderr:
        print(ut.stderr, flush=True)
    if ut.returncode != 0:
        print("[FATAL] unit tests failed!", flush=True)
        return 1

    print(f"=== [3/3] Running Pilot-12 ({TIME_SEC_PER_PUZZLE}s/puzzle, 6 GPU0 + 6 GPU1 parallel) ===", flush=True)
    t_gpu = time.perf_counter()
    out0_csv = out_dir / "pilot_gpu0.csv"
    out1_csv = out_dir / "pilot_gpu1.csv"
    stats0_json = out_dir / "pilot_gpu0_stats.json"
    stats1_json = out_dir / "pilot_gpu1_stats.json"
    log0 = out_dir / "pilot_gpu0.log"
    log1 = out_dir / "pilot_gpu1.log"

    cmd0 = [
        str(src_dir / "hcub_slp_gpu"),
        "--puzzles", str(puzzles_csv),
        "--init-csv", str(init_csv),
        "--ids", ",".join(GPU0_IDS),
        "--gpu", "0",
        "--time-sec", str(TIME_SEC_PER_PUZZLE),
        "--beam-width", "48",
        "--seed", "2501001",
        "--out-csv", str(out0_csv),
        "--stats-json", str(stats0_json),
    ]
    cmd1 = [
        str(src_dir / "hcub_slp_gpu"),
        "--puzzles", str(puzzles_csv),
        "--init-csv", str(init_csv),
        "--ids", ",".join(GPU1_IDS),
        "--gpu", "1",
        "--time-sec", str(TIME_SEC_PER_PUZZLE),
        "--beam-width", "48",
        "--seed", "2502001",
        "--out-csv", str(out1_csv),
        "--stats-json", str(stats1_json),
    ]

    with log0.open("w", encoding="utf-8") as f0, log1.open("w", encoding="utf-8") as f1:
        p0 = subprocess.Popen(cmd0, cwd=str(src_dir), stdout=f0, stderr=subprocess.STDOUT)
        p1 = subprocess.Popen(cmd1, cwd=str(src_dir), stdout=f1, stderr=subprocess.STDOUT)
        rc0 = p0.wait()
        rc1 = p1.wait()

    wall_gpu = round(time.perf_counter() - t_gpu, 2)
    print(f"=== Pilot-12 finished: rc0={rc0} rc1={rc1} wall={wall_gpu}s ===", flush=True)
    print("--- pilot_gpu0.log ---\n" + log0.read_text(encoding="utf-8", errors="replace"), flush=True)
    print("--- pilot_gpu1.log ---\n" + log1.read_text(encoding="utf-8", errors="replace"), flush=True)

    init_map = load_csv_map(init_csv)
    raw_map: dict[str, str] = {}
    raw_map.update(load_csv_map(out0_csv))
    raw_map.update(load_csv_map(out1_csv))

    best_map: dict[str, str] = {}
    for pid in ORDERED_IDS:
        cand = init_map[pid]
        if pid in raw_map and prog_len(raw_map[pid]) <= prog_len(cand):
            cand = raw_map[pid]
        best_map[pid] = cand

    final_csv = out_dir / "hcub_slp_pilot12.csv"
    write_csv(final_csv, ORDERED_IDS, best_map)

    puzzles_stats = []
    for sp in (stats0_json, stats1_json):
        if sp.is_file():
            puzzles_stats.extend(json.loads(sp.read_text(encoding="utf-8")).get("puzzles", []))

    head_total = sum(prog_len(init_map[pid]) for pid in ORDERED_IDS)
    final_total = sum(prog_len(best_map[pid]) for pid in ORDERED_IDS)

    summary = {
        "batch_id": "wave25_hcub_slp_pilot12",
        "time_sec_per_puzzle": TIME_SEC_PER_PUZZLE,
        "wall_gpu_sec": wall_gpu,
        "wall_total_sec": round(time.perf_counter() - t_all, 2),
        "rc": {"gpu0": rc0, "gpu1": rc1},
        "head_total": head_total,
        "final_total": final_total,
        "delta_total": final_total - head_total,
        "puzzles": puzzles_stats,
    }
    (out_dir / "pilot12_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"=== PILOT12 COMPLETE: head={head_total} final={final_total} delta={final_total - head_total:+d} wall={summary['wall_total_sec']}s ===", flush=True)
    return 0 if (rc0 == 0 and rc1 == 0 and len(best_map) == len(ORDERED_IDS)) else 1


if __name__ == "__main__":
    sys.exit(main())
'''


def freeze_init_head12() -> Path:
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    head_map: Dict[str, str] = {}
    with HEAD_CSV.open("r", encoding="utf-8", newline="") as f:
        r = csv.reader(f)
        next(r, None)
        for row in r:
            if len(row) >= 2 and row[0] in ORDERED_IDS:
                head_map[row[0]] = row[1]
    missing = [pid for pid in ORDERED_IDS if pid not in head_map]
    if missing:
        raise RuntimeError(f"Missing pilot IDs in {HEAD_CSV}: {missing}")
    with INIT_SNAPSHOT_CSV.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["id", "program"])
        for pid in ORDERED_IDS:
            w.writerow([pid, head_map[pid]])
    return INIT_SNAPSHOT_CSV


def stage_and_push_dataset(username: str) -> str:
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    init_csv = freeze_init_head12()
    stage0_runner = RUN_DIR / "stage0_runner.py"
    pilot12_runner = RUN_DIR / "pilot12_runner.py"
    stage0_runner.write_text(STAGE0_RUNNER_SRC, encoding="utf-8")
    pilot12_runner.write_text(PILOT12_RUNNER_SRC, encoding="utf-8")

    staged = build_staged_dataset(
        slug=DATASET_SLUG,
        title=DATASET_TITLE,
        username=username,
        includes=[
            "cuda/hcub_slp_gpu",
            "cpp/scheduler/reg_sched.hpp",
        ],
        extra_files=[
            (init_csv, "inputs/init_head12.csv"),
            (stage0_runner, "runners/stage0_runner.py"),
            (pilot12_runner, "runners/pilot12_runner.py"),
        ],
    )
    print(f"[dataset] Staged {staged['file_count']} files ({staged['tar_bytes']} bytes)")
    srv = push_private_dataset(
        stage_dir=Path(staged["stage_dir"]),
        dataset_ref=f"{username}/{DATASET_SLUG}",
        version_notes="Wave 25 Hcub-SLP Mode B clean-room GPU pilot bundle",
    )
    print(f"[dataset] Server-verified private: {json.dumps(srv)}")
    if not srv.get("is_private", False):
        raise RuntimeError(f"PRIVACY VIOLATION on dataset: {srv}")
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


def poll_kernel(kernel_ref: str, poll_sec: int = 20, max_wait_sec: int = 4200) -> str:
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


def verify_pilot_csv(csv_path: Path) -> int:
    print(f"\n=== Verifying {csv_path.name} via src.verifier ===", flush=True)
    cp = subprocess.run(
        [
            str(WORKSPACE_ROOT / ".venv/bin/python"), "-m", "src.verifier",
            "--puzzles", str(WORKSPACE_ROOT / "data" / "puzzles.csv"),
            "--submission", str(csv_path),
            "--allow-partial",
        ],
        cwd=str(WORKSPACE_ROOT),
        check=False,
    )
    return cp.returncode


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage0", action="store_true", help="Stage private dataset and run Stage 0 build + unit tests + 20s smoke on 2xT4")
    ap.add_argument("--pilot12", action="store_true", help="Run full Pilot-12 (12 puzzles, 6 GPU0 + 6 GPU1 parallel) on 2xT4")
    ap.add_argument("--repackage", action="store_true", help="Repackage and push private dataset before pilot12")
    ap.add_argument("--poll", action="store_true", help="Wait for pushed kernel to finish and pull outputs")
    ap.add_argument("--pull-stage0", action="store_true", help="Pull Stage 0 outputs")
    ap.add_argument("--pull-pilot12", action="store_true", help="Pull Pilot-12 outputs and verify via src.verifier")
    args = ap.parse_args()

    username = get_username()
    kref = f"{username}/{KERNEL_SLUG}"
    print("[quota_before]", json.dumps(get_quota_summary()), flush=True)

    if args.stage0:
        ds_ref = stage_and_push_dataset(username)
        push_gpu_kernel(username, ds_ref, "runners/stage0_runner.py", "stage0")
        if args.poll:
            st = poll_kernel(kref, poll_sec=15, max_wait_sec=900)
            pull_kernel_output(kref, RUN_DIR / "stage0_out")
            print("[quota_after_stage0]", json.dumps(get_quota_summary()), flush=True)
            if st != "COMPLETE":
                return 1
        return 0

    if args.pull_stage0:
        pull_kernel_output(kref, RUN_DIR / "stage0_out")
        print("[quota_now]", json.dumps(get_quota_summary()), flush=True)
        return 0

    if args.pilot12:
        ds_ref = f"{username}/{DATASET_SLUG}"
        if args.repackage:
            ds_ref = stage_and_push_dataset(username)
        push_gpu_kernel(username, ds_ref, "runners/pilot12_runner.py", "pilot12")
        if args.poll:
            st = poll_kernel(kref, poll_sec=25, max_wait_sec=2400)
            pull_kernel_output(kref, RUN_DIR / "pilot12_out")
            for name in ("hcub_slp_pilot12.csv", "pilot12_summary.json", "pilot_gpu0.log", "pilot_gpu1.log"):
                src = RUN_DIR / "pilot12_out" / name
                if src.is_file():
                    (RUN_DIR / name).write_bytes(src.read_bytes())
            print("[quota_after_pilot12]", json.dumps(get_quota_summary()), flush=True)
            if st != "COMPLETE":
                return 1
            csv_p = RUN_DIR / "hcub_slp_pilot12.csv"
            if csv_p.is_file():
                return verify_pilot_csv(csv_p)
        return 0

    if args.pull_pilot12:
        out_sub = RUN_DIR / "pilot12_out"
        pull_kernel_output(kref, out_sub)
        for name in ("hcub_slp_pilot12.csv", "pilot12_summary.json", "pilot_gpu0.log", "pilot_gpu1.log"):
            src = out_sub / name
            if src.is_file():
                (RUN_DIR / name).write_bytes(src.read_bytes())
        print("[quota_after_pilot12]", json.dumps(get_quota_summary()), flush=True)
        csv_p = RUN_DIR / "hcub_slp_pilot12.csv"
        if csv_p.is_file():
            return verify_pilot_csv(csv_p)
        return 0

    ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
