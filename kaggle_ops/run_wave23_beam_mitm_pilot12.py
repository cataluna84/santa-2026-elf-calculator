#!/usr/bin/env python3
"""TASK-130: Wave 23 GPU Pilot — cuda/beam_mitm_gpu/
Staging, Stage 0 Remote GPU Build + Unit Tests, Pilot-12 Execution, and Finalization.

Strict compliance:
  - ZERO local nvcc/g++/solver compute.
  - Private dataset: cataluna84/santa-2026-beam-mitm-dev (is_private=True, server-verified).
  - Existing private 2x Tesla T4 GPU slugs ONLY:
      * Stage 0: cataluna84/santa-2026-smoke-gpu
      * Pilot12: cataluna84/santa-2026-v9-bm5-decoupled96-s00
  - Hard GPU cap <= 1.0h total.
  - Does NOT modify store/ or submissions/.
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

DATASET_SLUG = "santa-2026-beam-mitm-dev"
DATASET_TITLE = "Santa 2026 Beam MITM Dev"
BATCH_ID = "wave23_beam_mitm_pilot12"

STAGE0_KERNEL_SLUG = "santa-2026-smoke-gpu"
PILOT12_KERNEL_SLUG = "santa-2026-v9-bm5-decoupled96-s00"

RUN_DIR = WORKSPACE_ROOT / "runs" / BATCH_ID
GEN_DIR = DEFAULT_GENERATED_DIR / BATCH_ID
HEAD_CSV = WORKSPACE_ROOT / "submissions" / "cleanroom_wave8_current.csv"
INIT_SNAPSHOT_CSV = RUN_DIR / "init_snapshot.csv"

ORDERED_IDS: List[str] = [
    # 4 independent
    "scored_0098", "scored_0001", "scored_0002", "scored_0183",
    # 4 mixed
    "scored_0493", "scored_0263", "scored_0369", "scored_0012",
    # 4 shared+mult
    "scored_0162", "scored_0383", "scored_0488", "scored_0528",
]

GPU0_WARM_IDS = ["scored_0183", "scored_0493", "scored_0369", "scored_0098", "scored_0162", "scored_0488"]
GPU1_WARM_IDS = ["scored_0002", "scored_0263", "scored_0001", "scored_0012", "scored_0383", "scored_0528"]

GPU0_COLD_IDS = ["scored_0098", "scored_0183"]
GPU1_COLD_IDS = ["scored_0001", "scored_0002"]

STAGE0_RUNNER_SRC = r'''#!/usr/bin/env python3
"""Remote Kaggle GPU Stage 0: clean nvcc -O3 -std=c++20 -arch=sm_75 build (0 warnings) + unit tests."""

import json
import os
import subprocess
import sys
import time
from pathlib import Path


def run(cmd: list[str], cwd: Path, env: dict, timeout: int = 300) -> dict:
    t0 = time.perf_counter()
    cp = subprocess.run(cmd, cwd=str(cwd), env=env, capture_output=True, text=True, timeout=timeout, check=False)
    return {
        "cmd": " ".join(cmd),
        "returncode": cp.returncode,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "stdout": cp.stdout,
        "stderr": cp.stderr,
    }


def main() -> int:
    work_root = Path(os.environ.get("SANTA_WORK_DIR", ".")).resolve()
    out_dir = Path(os.environ.get("SANTA_OUTPUT_DIR", "/kaggle/working")).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    src_dir = work_root / "cuda" / "beam_mitm_gpu"
    env = dict(os.environ)

    smi = run(["nvidia-smi", "--query-gpu=index,name,memory.total,memory.free", "--format=csv"], src_dir, env, 30)
    nvcc_v = run(["nvcc", "--version"], src_dir, env, 30)
    clean_r = run(["make", "clean"], src_dir, env, 30)
    build_r = run(["make", "all"], src_dir, env, 240)

    warn_lines = [
        ln for ln in (build_r["stderr"] + "\n" + build_r["stdout"]).splitlines()
        if "warning:" in ln.lower()
    ]

    test_r = None
    if build_r["returncode"] == 0:
        test_r = run(["./test_beam_mitm_gpu"], src_dir, env, 180)

    report = {
        "stage": "stage0_gpu_build_and_unit_tests",
        "nvidia_smi": smi["stdout"].strip(),
        "nvcc_version": nvcc_v["stdout"].strip(),
        "clean_rc": clean_r["returncode"],
        "build": build_r,
        "warning_count": len(warn_lines),
        "warning_lines": warn_lines[:50],
        "unit_tests": test_r,
        "passed": (
            build_r["returncode"] == 0
            and len(warn_lines) == 0
            and test_r is not None
            and test_r["returncode"] == 0
        ),
    }
    (out_dir / "stage0_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("=== BUILD STDOUT ===\n" + build_r["stdout"])
    print("=== BUILD STDERR ===\n" + build_r["stderr"])
    print(f"=== WARNING COUNT: {len(warn_lines)} ===")
    if test_r is not None:
        print("=== UNIT TEST STDOUT ===\n" + test_r["stdout"])
        print("=== UNIT TEST STDERR ===\n" + test_r["stderr"])
    print(f"=== STAGE 0 PASSED: {report['passed']} ===")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
'''

PILOT12_RUNNER_SRC = r'''#!/usr/bin/env python3
"""Remote Kaggle 2x Tesla T4 GPU runner for Wave 23 Pilot-12:
  - Build cuda/beam_mitm_gpu (0 warnings)
  - Arm 1 (Warm): 12 Rosetta Stone puzzles (6 on GPU 0 + 6 on GPU 1, 120s/puzzle)
  - Arm 2 (Cold): 4 independent puzzles (2 on GPU 0 + 2 on GPU 1, 90s/puzzle)
  - Strict monotone merge & full attribution summary JSON.
"""

import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path

csv.field_size_limit(16 * 1024 * 1024)

ORDERED_IDS = [
    "scored_0098", "scored_0001", "scored_0002", "scored_0183",
    "scored_0493", "scored_0263", "scored_0369", "scored_0012",
    "scored_0162", "scored_0383", "scored_0488", "scored_0528",
]
GPU0_WARM = ["scored_0183", "scored_0493", "scored_0369", "scored_0098", "scored_0162", "scored_0488"]
GPU1_WARM = ["scored_0002", "scored_0263", "scored_0001", "scored_0012", "scored_0383", "scored_0528"]
GPU0_COLD = ["scored_0098", "scored_0183"]
GPU1_COLD = ["scored_0001", "scored_0002"]

WARM_TIME_SEC = 150
COLD_TIME_SEC = 150
BLOOM_MB = 7680
BEAM_WIDTH = 65536
EXPAND_WIDTH = 32768
RANGE_RADIUS = 96


def load_csv_map(path: Path) -> dict[str, str]:
    out = {}
    if not path.is_file():
        return out
    with path.open("r", encoding="utf-8", newline="") as f:
        r = csv.reader(f)
        next(r, None)
        for row in r:
            if len(row) >= 2 and row[0].strip():
                out[row[0].strip()] = row[1].strip()
    return out


def prog_len(prog_json: str) -> int:
    return len(json.loads(prog_json))


def write_csv(path: Path, ids: list[str], prog_map: dict[str, str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "program"])
        for pid in ids:
            if pid in prog_map:
                w.writerow([pid, prog_map[pid]])


def launch_pair(cmd0: list[str], cmd1: list[str], cwd: Path, log0: Path, log1: Path) -> tuple[int, int, float]:
    t0 = time.perf_counter()
    with log0.open("w", encoding="utf-8") as f0, log1.open("w", encoding="utf-8") as f1:
        p0 = subprocess.Popen(cmd0, cwd=str(cwd), stdout=f0, stderr=subprocess.STDOUT)
        p1 = subprocess.Popen(cmd1, cwd=str(cwd), stdout=f1, stderr=subprocess.STDOUT)
        rc0 = p0.wait()
        rc1 = p1.wait()
    return rc0, rc1, round(time.perf_counter() - t0, 2)


def main() -> int:
    t_all = time.perf_counter()
    work_root = Path(os.environ.get("SANTA_WORK_DIR", ".")).resolve()
    out_dir = Path(os.environ.get("SANTA_OUTPUT_DIR", "/kaggle/working")).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    src_dir = work_root / "cuda" / "beam_mitm_gpu"
    puzzles_csv = Path(os.environ.get("SANTA_PUZZLES_CSV", "/kaggle/input/competitions/santa-2026/puzzles.csv")).resolve()
    init_csv = work_root / "snapshots" / "init_snapshot.csv"

    # 1) Build
    subprocess.run(["make", "clean"], cwd=str(src_dir), check=True)
    b = subprocess.run(["make", "all"], cwd=str(src_dir), capture_output=True, text=True, check=False)
    print(b.stdout)
    if b.stderr:
        print(b.stderr)
    if b.returncode != 0:
        print("[FATAL] Build failed!")
        return 1

    bin_path = str(src_dir / "beam_mitm_gpu")

    # 2) Arm 1 — Warm on 12 Rosetta Stone puzzles across 2x T4 in parallel
    warm0_csv = out_dir / "warm_gpu0.csv"
    warm1_csv = out_dir / "warm_gpu1.csv"
    warm0_stats = out_dir / "warm_gpu0_stats.json"
    warm1_stats = out_dir / "warm_gpu1_stats.json"

    cmd_w0 = [
        bin_path, "--puzzles", str(puzzles_csv), "--ids", ",".join(GPU0_WARM),
        "--init-csv", str(init_csv), "--mode", "warm",
        "--time-sec", str(WARM_TIME_SEC), "--bloom-mb", str(BLOOM_MB),
        "--beam-width", str(BEAM_WIDTH), "--expand-width", str(EXPAND_WIDTH),
        "--range-radius", str(RANGE_RADIUS), "--gpu", "0", "--seed", "230001",
        "--out-csv", str(warm0_csv), "--stats-json", str(warm0_stats),
    ]
    cmd_w1 = [
        bin_path, "--puzzles", str(puzzles_csv), "--ids", ",".join(GPU1_WARM),
        "--init-csv", str(init_csv), "--mode", "warm",
        "--time-sec", str(WARM_TIME_SEC), "--bloom-mb", str(BLOOM_MB),
        "--beam-width", str(BEAM_WIDTH), "--expand-width", str(EXPAND_WIDTH),
        "--range-radius", str(RANGE_RADIUS), "--gpu", "1", "--seed", "230051",
        "--out-csv", str(warm1_csv), "--stats-json", str(warm1_stats),
    ]
    print("=== Launching Arm 1 (Warm, 12 puzzles, 2x T4) ===", flush=True)
    rc_w0, rc_w1, wall_warm = launch_pair(
        cmd_w0, cmd_w1, src_dir, out_dir / "warm_gpu0.log", out_dir / "warm_gpu1.log"
    )
    print(f"=== Arm 1 finished: rc0={rc_w0} rc1={rc_w1} wall={wall_warm}s ===", flush=True)
    print("--- warm_gpu0.log ---\n" + (out_dir / "warm_gpu0.log").read_text(encoding="utf-8", errors="replace"))
    print("--- warm_gpu1.log ---\n" + (out_dir / "warm_gpu1.log").read_text(encoding="utf-8", errors="replace"))

    # 3) Arm 2 — Cold Probe on 4 independent puzzles across 2x T4 in parallel
    cold0_csv = out_dir / "cold_gpu0.csv"
    cold1_csv = out_dir / "cold_gpu1.csv"
    cold0_stats = out_dir / "cold_gpu0_stats.json"
    cold1_stats = out_dir / "cold_gpu1_stats.json"

    cmd_c0 = [
        bin_path, "--puzzles", str(puzzles_csv), "--ids", ",".join(GPU0_COLD),
        "--mode", "cold",
        "--time-sec", str(COLD_TIME_SEC), "--bloom-mb", str(BLOOM_MB),
        "--beam-width", str(BEAM_WIDTH), "--expand-width", str(EXPAND_WIDTH),
        "--range-radius", str(RANGE_RADIUS), "--gpu", "0", "--seed", "231001",
        "--out-csv", str(cold0_csv), "--stats-json", str(cold0_stats),
    ]
    cmd_c1 = [
        bin_path, "--puzzles", str(puzzles_csv), "--ids", ",".join(GPU1_COLD),
        "--mode", "cold",
        "--time-sec", str(COLD_TIME_SEC), "--bloom-mb", str(BLOOM_MB),
        "--beam-width", str(BEAM_WIDTH), "--expand-width", str(EXPAND_WIDTH),
        "--range-radius", str(RANGE_RADIUS), "--gpu", "1", "--seed", "231051",
        "--out-csv", str(cold1_csv), "--stats-json", str(cold1_stats),
    ]
    print("=== Launching Arm 2 (Cold Probe, 4 ind puzzles, 2x T4) ===", flush=True)
    rc_c0, rc_c1, wall_cold = launch_pair(
        cmd_c0, cmd_c1, src_dir, out_dir / "cold_gpu0.log", out_dir / "cold_gpu1.log"
    )
    print(f"=== Arm 2 finished: rc0={rc_c0} rc1={rc_c1} wall={wall_cold}s ===", flush=True)
    print("--- cold_gpu0.log ---\n" + (out_dir / "cold_gpu0.log").read_text(encoding="utf-8", errors="replace"))
    print("--- cold_gpu1.log ---\n" + (out_dir / "cold_gpu1.log").read_text(encoding="utf-8", errors="replace"))

    # 4) Merge Warm, Cold, and Monotone Best CSVs
    init_map = load_csv_map(init_csv)
    warm_map = {}
    warm_map.update(load_csv_map(warm0_csv))
    warm_map.update(load_csv_map(warm1_csv))
    cold_map = {}
    cold_map.update(load_csv_map(cold0_csv))
    cold_map.update(load_csv_map(cold1_csv))

    best_map = {}
    best_src = {}
    for pid in ORDERED_IDS:
        cand = init_map[pid]
        src = "init"
        if pid in warm_map and prog_len(warm_map[pid]) < prog_len(cand):
            cand = warm_map[pid]
            src = "warm"
        if pid in cold_map and prog_len(cold_map[pid]) < prog_len(cand):
            cand = cold_map[pid]
            src = "cold"
        best_map[pid] = cand
        best_src[pid] = src

    write_csv(out_dir / "beam_mitm_pilot12_warm.csv", ORDERED_IDS, warm_map)
    write_csv(out_dir / "beam_mitm_pilot12_cold.csv", GPU0_COLD + GPU1_COLD, cold_map)
    write_csv(out_dir / "beam_mitm_pilot12_best.csv", ORDERED_IDS, best_map)

    warm_puzzles = []
    for sp in (warm0_stats, warm1_stats):
        if sp.is_file():
            warm_puzzles.extend(json.loads(sp.read_text(encoding="utf-8")).get("puzzles", []))
    cold_puzzles = []
    for sp in (cold0_stats, cold1_stats):
        if sp.is_file():
            cold_puzzles.extend(json.loads(sp.read_text(encoding="utf-8")).get("puzzles", []))

    summary = {
        "wall_warm_sec": wall_warm,
        "wall_cold_sec": wall_cold,
        "wall_total_sec": round(time.perf_counter() - t_all, 2),
        "rc": {"warm0": rc_w0, "warm1": rc_w1, "cold0": rc_c0, "cold1": rc_c1},
        "best_source": best_src,
        "warm_puzzles": warm_puzzles,
        "cold_puzzles": cold_puzzles,
    }
    (out_dir / "pilot12_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return 0 if (rc_w0 == 0 and rc_w1 == 0 and rc_c0 == 0 and rc_c1 == 0) else 1


if __name__ == "__main__":
    sys.exit(main())
'''


def freeze_init_snapshot() -> Path:
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    head_map: Dict[str, str] = {}
    with HEAD_CSV.open("r", encoding="utf-8", newline="") as f:
        r = csv.reader(f)
        next(r, None)
        for row in r:
            if len(row) >= 2 and row[0].strip() in ORDERED_IDS:
                head_map[row[0].strip()] = row[1].strip()
    if len(head_map) != len(ORDERED_IDS):
        missing = [pid for pid in ORDERED_IDS if pid not in head_map]
        raise RuntimeError(f"Missing Rosetta Stone IDs in {HEAD_CSV}: {missing}")
    with INIT_SNAPSHOT_CSV.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "program"])
        for pid in ORDERED_IDS:
            w.writerow([pid, head_map[pid]])
    tot = sum(len(json.loads(head_map[pid])) for pid in ORDERED_IDS)
    print(f"[snapshot] Froze {len(ORDERED_IDS)} Rosetta Stone puzzles to {INIT_SNAPSHOT_CSV} (total_ops={tot})")
    return INIT_SNAPSHOT_CSV


def stage_and_push_dataset(username: str) -> str:
    snap = freeze_init_snapshot()
    # Write remote runner scripts locally into RUN_DIR so they get packaged cleanly
    stage0_runner = RUN_DIR / "stage0_runner.py"
    pilot12_runner = RUN_DIR / "pilot12_runner.py"
    stage0_runner.write_text(STAGE0_RUNNER_SRC, encoding="utf-8")
    pilot12_runner.write_text(PILOT12_RUNNER_SRC, encoding="utf-8")

    staged = build_staged_dataset(
        slug=DATASET_SLUG,
        title=DATASET_TITLE,
        username=username,
        includes=[
            "cuda/beam_mitm_gpu",
            "cpp/include/verifier.hpp",
            "cpp/scheduler/reg_sched.hpp",
        ],
        extra_files=[
            (snap, "snapshots/init_snapshot.csv"),
            (stage0_runner, "runners/stage0_runner.py"),
            (pilot12_runner, "runners/pilot12_runner.py"),
        ],
    )
    print(f"[dataset] Staged {staged['file_count']} files ({staged['tar_bytes']} bytes)")
    srv = push_private_dataset(
        stage_dir=Path(staged["stage_dir"]),
        dataset_ref=f"{username}/{DATASET_SLUG}",
        version_notes="Wave 23 beam_mitm_gpu clean-room bundle",
    )
    print(f"[dataset] Server-verified private: {json.dumps(srv)}")
    return f"{username}/{DATASET_SLUG}"


def push_gpu_kernel(username: str, kernel_slug: str, dataset_ref: str, runner_rel: str, tag: str) -> str:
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
        "time_budget_sec": 3600,
        "competition_slug": COMPETITION_SLUG,
        "dataset_ref": dataset_ref,
        "puzzle_ids": ORDERED_IDS,
        "run_cmd": f"python3 {{work_dir}}/{runner_rel}",
    }
    script_path.write_text(render_worker_script(worker_cfg), encoding="utf-8")

    meta = {
        "id": f"{username}/{kernel_slug}",
        "title": slugify_title_from_slug(kernel_slug),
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
    if cp.returncode != 0:
        raise RuntimeError(f"kaggle kernels push failed for {kernel_slug}: rc={cp.returncode}")

    srv = verify_kernel_private_on_server(f"{username}/{kernel_slug}")
    print(f"[kernel] Server-verified private GPU kernel: {json.dumps(srv)}")
    return f"{username}/{kernel_slug}"


def poll_kernel(kernel_ref: str, poll_sec: int = 20, max_wait_sec: int = 3600) -> str:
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
    ap.add_argument("--stage0", action="store_true", help="Stage dataset and run Stage 0 build+unit tests on smoke-gpu")
    ap.add_argument("--pilot12", action="store_true", help="Push Pilot-12 benchmark to v9-bm5-decoupled96-s00")
    ap.add_argument("--repackage", action="store_true", help="Rebuild and push private dataset before pilot12")
    ap.add_argument("--poll", action="store_true", help="Wait for pushed kernel to finish and pull outputs")
    ap.add_argument("--pull-stage0", action="store_true", help="Pull Stage 0 outputs")
    ap.add_argument("--pull-pilot12", action="store_true", help="Pull Pilot-12 outputs and verify via eval_bench")
    args = ap.parse_args()

    username = get_username()
    print("[quota_before]", json.dumps(get_quota_summary()))

    if args.stage0:
        ds_ref = stage_and_push_dataset(username)
        kref = push_gpu_kernel(username, STAGE0_KERNEL_SLUG, ds_ref, "runners/stage0_runner.py", "stage0")
        if args.poll:
            st = poll_kernel(kref, poll_sec=15, max_wait_sec=900)
            pull_kernel_output(kref, RUN_DIR / "stage0_out")
            print("[quota_after_stage0]", json.dumps(get_quota_summary()))
            if st != "COMPLETE":
                return 1
        return 0

    if args.pull_stage0:
        pull_kernel_output(f"{username}/{STAGE0_KERNEL_SLUG}", RUN_DIR / "stage0_out")
        print("[quota_now]", json.dumps(get_quota_summary()))
        return 0

    if args.pilot12:
        ds_ref = f"{username}/{DATASET_SLUG}"
        if args.repackage:
            ds_ref = stage_and_push_dataset(username)
        kref = push_gpu_kernel(username, PILOT12_KERNEL_SLUG, ds_ref, "runners/pilot12_runner.py", "pilot12")
        if args.poll:
            st = poll_kernel(kref, poll_sec=25, max_wait_sec=3000)
            pull_kernel_output(kref, RUN_DIR / "pilot12_out")
            print("[quota_after_pilot12]", json.dumps(get_quota_summary()))
            if st != "COMPLETE":
                return 1
        return 0

    if args.pull_pilot12:
        out_sub = RUN_DIR / "pilot12_out"
        pull_kernel_output(f"{username}/{PILOT12_KERNEL_SLUG}", out_sub)
        for name in ("beam_mitm_pilot12_best.csv", "beam_mitm_pilot12_warm.csv", "beam_mitm_pilot12_cold.csv", "pilot12_summary.json"):
            src = out_sub / name
            if src.is_file():
                (RUN_DIR / name).write_bytes(src.read_bytes())
        print("[quota_after_pilot12]", json.dumps(get_quota_summary()))
        cp = subprocess.run(
            [str(WORKSPACE_ROOT / ".venv/bin/python"), "-m", "src.eval_bench",
             "--suite", "scored", "--allow-partial",
             "--candidate", str(RUN_DIR / "beam_mitm_pilot12_best.csv")],
            cwd=str(WORKSPACE_ROOT),
            check=False,
        )
        return cp.returncode

    ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
