#!/usr/bin/env python3
"""TASK-133: Wave 24 Cold-Basin Triwalk v9 Head-to-Head Test on Private Kaggle 4-CPU Worker.

Compares 4 strictly matched arms (240s/puzzle, 1 dedicated Xeon thread/puzzle, identical seed
202624001, identical bit-band production flags, --no-cold-island so TW9's internal CPU cold
seeder never overwrites the Wave 23 GPU cold seeds) across the 4 independent cold seeds from
Wave 23 (`runs/wave23_beam_mitm_pilot12/beam_mitm_pilot12_cold.csv`):
  - scored_0098 (40b, T=32): cold 192 vs head 188
  - scored_0001 (50b, T=32): cold 239 vs head 236
  - scored_0002 (60b, T=28): cold 507 vs head 264
  - scored_0183 (60b, T=32): cold 552 vs head 309

Arms:
  - Arm A (Cold -> TW9):         --init cold_seeds.csv
  - Arm B (Head -> TW9 control): --init head_seeds.csv
  - Arm C (Memetic Raw):         --init head_seeds.csv --pool-csvs cold_seeds.csv
  - Arm D (Memetic Refined):     --init head_seeds.csv --pool-csvs cold_seeds.csv,arm_a_cold_tw9.csv

Strict compliance:
  - ZERO local g++/solver compute.
  - Private dataset: cataluna84/santa-2026-wave24-cold-tw9 (server-verified is_private=True).
  - Existing private 4-CPU worker slug ONLY: cataluna84/santa-2026-cpu-worker-01
    (enable_gpu=False, enable_tpu=False, enable_internet=False, is_private=True, 0.000h GPU).
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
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

DATASET_SLUG = "santa-2026-wave24-cold-tw9"
DATASET_TITLE = "Santa 2026 Wave24 Cold TW9"
BATCH_ID = "wave24_cold_basin_tw9_test"
KERNEL_SLUG = "santa-2026-cpu-worker-01"

RUN_DIR = WORKSPACE_ROOT / "runs" / BATCH_ID
GEN_DIR = DEFAULT_GENERATED_DIR / BATCH_ID
HEAD_CSV = WORKSPACE_ROOT / "submissions" / "cleanroom_wave8_current.csv"
COLD_CSV = WORKSPACE_ROOT / "runs" / "wave23_beam_mitm_pilot12" / "beam_mitm_pilot12_cold.csv"

ORDERED_IDS: List[str] = [
    "scored_0098",
    "scored_0001",
    "scored_0002",
    "scored_0183",
]

REMOTE_RUNNER_SRC = r'''#!/usr/bin/env python3
"""Remote Kaggle 4-CPU runner for Wave 24 Cold-Basin TW9 H2H Test (TASK-133)."""

from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path

csv.field_size_limit(16 * 1024 * 1024)

ORDERED_IDS = ["scored_0098", "scored_0001", "scored_0002", "scored_0183"]
BAND_40_IDS = ["scored_0098"]
BAND_GE46_IDS = ["scored_0001", "scored_0002", "scored_0183"]

SEC_PER_PUZZLE = 240
SEED = 202624001

FLAGS_40_45 = [
    "--soft-reg-cap", "52",
    "--no-17d",
    "--no-17e",
    "--no-move18",
    "--no-hub-insert",
    "--no-internal-lll",
    "--no-midtree-rr",
    "--no-cold-island",
]

FLAGS_GE46 = [
    "--soft-reg-cap", "52",
    "--no-17d",
    "--no-17e",
    "--no-move18",
    "--no-hub-insert",
    "--no-mitm3",
    "--no-internal-lll",
    "--no-midtree-rr",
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


def run_arm(
    arm_name: str,
    bin_path: Path,
    puzzles_csv: Path,
    init_csv: Path,
    pool_csvs: list[Path],
    work_dir: Path,
    out_dir: Path,
) -> dict:
    t0 = time.perf_counter()
    arm_dir = work_dir / f"run_{arm_name}"
    d40 = arm_dir / "b40"
    d46 = arm_dir / "b46"
    d40.mkdir(parents=True, exist_ok=True)
    d46.mkdir(parents=True, exist_ok=True)

    c40 = arm_dir / f"{arm_name}_b40.csv"
    c46 = arm_dir / f"{arm_name}_b46.csv"
    log40 = out_dir / f"{arm_name}_b40.log"
    log46 = out_dir / f"{arm_name}_b46.log"

    pool_args: list[str] = []
    valid_pools = [str(p) for p in pool_csvs if p.is_file()]
    if valid_pools:
        pool_args = ["--pool-csvs", ",".join(valid_pools)]

    cmd40 = [
        str(bin_path),
        "--puzzles", str(puzzles_csv),
        "--init", str(init_csv),
        *pool_args,
        "--ids", ",".join(BAND_40_IDS),
        "--seconds-per-puzzle", str(SEC_PER_PUZZLE),
        "--threads", "1",
        "--seed", str(SEED),
        *FLAGS_40_45,
        "--out-dir", str(d40),
        "--out-csv", str(c40),
    ]

    cmd46 = [
        str(bin_path),
        "--puzzles", str(puzzles_csv),
        "--init", str(init_csv),
        *pool_args,
        "--ids", ",".join(BAND_GE46_IDS),
        "--seconds-per-puzzle", str(SEC_PER_PUZZLE),
        "--threads", "3",
        "--seed", str(SEED),
        *FLAGS_GE46,
        "--out-dir", str(d46),
        "--out-csv", str(c46),
    ]

    print(f"=== Launching {arm_name} (1t 40b + 3t >=46b, {SEC_PER_PUZZLE}s/p) ===", flush=True)
    with log40.open("w", encoding="utf-8") as f40, log46.open("w", encoding="utf-8") as f46:
        p40 = subprocess.Popen(cmd40, stdout=f40, stderr=subprocess.STDOUT)
        p46 = subprocess.Popen(cmd46, stdout=f46, stderr=subprocess.STDOUT)
        rc40 = p40.wait()
        rc46 = p46.wait()

    wall = round(time.perf_counter() - t0, 2)
    out40 = log40.read_text(encoding="utf-8", errors="replace")
    out46 = log46.read_text(encoding="utf-8", errors="replace")
    print(f"=== Finished {arm_name}: rc40={rc40} rc46={rc46} wall={wall}s ===", flush=True)
    print(f"--- {arm_name} b40 ---\n{out40}", flush=True)
    print(f"--- {arm_name} b46 ---\n{out46}", flush=True)

    merged: dict[str, str] = {}
    merged.update(load_csv_map(c40))
    merged.update(load_csv_map(c46))

    arm_csv = out_dir / f"{arm_name}.csv"
    write_csv(arm_csv, ORDERED_IDS, merged)

    per_puzzle_meta: dict[str, dict] = {}
    for bdir in (d40, d46):
        for pid in ORDERED_IDS:
            jp = bdir / f"{pid}.json"
            if jp.is_file():
                jd = json.loads(jp.read_text(encoding="utf-8"))
                per_puzzle_meta[pid] = {
                    k: v for k, v in jd.items() if k != "program"
                }

    s40 = json.loads((d40 / "summary.json").read_text(encoding="utf-8")) if (d40 / "summary.json").is_file() else {}
    s46 = json.loads((d46 / "summary.json").read_text(encoding="utf-8")) if (d46 / "summary.json").is_file() else {}

    lengths = {pid: prog_len(merged[pid]) for pid in ORDERED_IDS if pid in merged}
    return {
        "arm": arm_name,
        "rc40": rc40,
        "rc46": rc46,
        "wall_sec": wall,
        "csv": str(arm_csv),
        "lengths": lengths,
        "total_ops": sum(lengths.values()),
        "per_puzzle_meta": per_puzzle_meta,
        "summary_b40": s40,
        "summary_b46": s46,
    }


def main() -> int:
    t_all = time.perf_counter()
    work_root = Path(os.environ.get("SANTA_WORK_DIR", "/tmp/santa_work")).resolve()
    out_dir = Path(os.environ.get("SANTA_OUTPUT_DIR", "/kaggle/working")).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    puzzles_csv = Path(os.environ.get("SANTA_PUZZLES_CSV", "/kaggle/input/competitions/santa-2026/puzzles.csv")).resolve()
    cold_csv = work_root / "snapshots" / "cold_seeds.csv"
    head_csv = work_root / "snapshots" / "head_seeds.csv"
    tw9_dir = work_root / "cpp" / "triwalk_v9"

    # 1) Compile cpp/triwalk_v9 remotely with strict flags
    print("=== Compiling cpp/triwalk_v9 (strict -Werror) ===", flush=True)
    t_b0 = time.perf_counter()
    build_cmd = [
        "g++", "-O3", "-std=c++20", "-march=native", "-fopenmp",
        "-Wall", "-Wextra", "-Wpedantic", "-Werror",
        "-o", "triwalk_v9", "triwalk_cli.cpp",
    ]
    bp = subprocess.run(build_cmd, cwd=str(tw9_dir), capture_output=True, text=True, check=False)
    build_sec = round(time.perf_counter() - t_b0, 2)
    print(f"build rc={bp.returncode} elapsed={build_sec}s", flush=True)
    if bp.stdout:
        print(bp.stdout, flush=True)
    if bp.stderr:
        print(bp.stderr, flush=True)
    if bp.returncode != 0:
        print("[FATAL] triwalk_v9 compilation failed!", flush=True)
        return 1

    bin_path = tw9_dir / "triwalk_v9"

    # 2) Run 4 matched arms
    arm_a = run_arm("arm_a_cold_tw9", bin_path, puzzles_csv, cold_csv, [], work_root, out_dir)
    arm_b = run_arm("arm_b_head_tw9", bin_path, puzzles_csv, head_csv, [], work_root, out_dir)
    arm_c = run_arm("arm_c_memetic_raw", bin_path, puzzles_csv, head_csv, [cold_csv], work_root, out_dir)
    arm_d = run_arm(
        "arm_d_memetic_refined",
        bin_path,
        puzzles_csv,
        head_csv,
        [cold_csv, Path(arm_a["csv"])],
        work_root,
        out_dir,
    )

    summary = {
        "batch_id": "wave24_cold_basin_tw9_test",
        "sec_per_puzzle": SEC_PER_PUZZLE,
        "seed": SEED,
        "flags_40_45": FLAGS_40_45,
        "flags_ge46": FLAGS_GE46,
        "build_sec": build_sec,
        "wall_total_sec": round(time.perf_counter() - t_all, 2),
        "arms": {
            "arm_a_cold_tw9": arm_a,
            "arm_b_head_tw9": arm_b,
            "arm_c_memetic_raw": arm_c,
            "arm_d_memetic_refined": arm_d,
        },
    }
    (out_dir / "wave24_cold_tw9_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )

    all_ok = all(
        a["rc40"] == 0 and a["rc46"] == 0 and len(a["lengths"]) == len(ORDERED_IDS)
        for a in (arm_a, arm_b, arm_c, arm_d)
    )
    print(f"=== ALL DONE: ok={all_ok} total_wall={summary['wall_total_sec']}s ===", flush=True)
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
'''


def freeze_snapshots() -> tuple[Path, Path]:
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    head_snap = RUN_DIR / "head_seeds.csv"
    cold_snap = RUN_DIR / "cold_seeds.csv"

    head_map: Dict[str, str] = {}
    with HEAD_CSV.open("r", encoding="utf-8", newline="") as f:
        r = csv.reader(f)
        next(r, None)
        for row in r:
            if len(row) >= 2 and row[0].strip() in ORDERED_IDS:
                head_map[row[0].strip()] = row[1].strip()
    if len(head_map) != len(ORDERED_IDS):
        raise RuntimeError(f"Missing IDs in {HEAD_CSV}: {set(ORDERED_IDS) - set(head_map)}")

    cold_map: Dict[str, str] = {}
    with COLD_CSV.open("r", encoding="utf-8", newline="") as f:
        r = csv.reader(f)
        next(r, None)
        for row in r:
            if len(row) >= 2 and row[0].strip() in ORDERED_IDS:
                cold_map[row[0].strip()] = row[1].strip()
    if len(cold_map) != len(ORDERED_IDS):
        raise RuntimeError(f"Missing IDs in {COLD_CSV}: {set(ORDERED_IDS) - set(cold_map)}")

    for dst, mp in ((head_snap, head_map), (cold_snap, cold_map)):
        with dst.open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(["id", "program"])
            for pid in ORDERED_IDS:
                w.writerow([pid, mp[pid]])

    print(
        f"[snapshots] head_ops={sum(len(json.loads(head_map[p])) for p in ORDERED_IDS)} "
        f"cold_ops={sum(len(json.loads(cold_map[p])) for p in ORDERED_IDS)}"
    )
    return head_snap, cold_snap


def stage_and_push_dataset(username: str) -> str:
    head_snap, cold_snap = freeze_snapshots()
    runner_path = RUN_DIR / "wave24_cold_tw9_runner.py"
    runner_path.write_text(REMOTE_RUNNER_SRC, encoding="utf-8")

    staged = build_staged_dataset(
        slug=DATASET_SLUG,
        title=DATASET_TITLE,
        username=username,
        includes=[
            "cpp/triwalk_v9",
            "cpp/include/verifier.hpp",
            "cpp/scheduler/reg_sched.hpp",
        ],
        extra_files=[
            (head_snap, "snapshots/head_seeds.csv"),
            (cold_snap, "snapshots/cold_seeds.csv"),
            (runner_path, "runners/wave24_cold_tw9_runner.py"),
        ],
    )
    print(f"[dataset] Staged {staged['file_count']} files ({staged['tar_bytes']} bytes)")
    srv = push_private_dataset(
        stage_dir=Path(staged["stage_dir"]),
        dataset_ref=f"{username}/{DATASET_SLUG}",
        version_notes="Wave 24 cold-basin TW9 H2H test clean-room bundle",
    )
    print(f"[dataset] Server-verified private: {json.dumps(srv)}")
    return f"{username}/{DATASET_SLUG}"


def push_cpu_kernel(username: str, dataset_ref: str) -> str:
    kdir = GEN_DIR / "cpu_worker_01"
    kdir.mkdir(parents=True, exist_ok=True)
    script_path = kdir / "wave24_cold_tw9.py"
    meta_path = kdir / "kernel-metadata.json"

    worker_cfg = {
        "batch_id": BATCH_ID,
        "shard_index": 0,
        "num_shards": 1,
        "split": "scored",
        "mode": "cpu",
        "threads": 4,
        "time_budget_sec": 3600,
        "competition_slug": COMPETITION_SLUG,
        "dataset_ref": dataset_ref,
        "puzzle_ids": ORDERED_IDS,
        "run_cmd": "python3 {work_dir}/runners/wave24_cold_tw9_runner.py",
    }
    script_path.write_text(render_worker_script(worker_cfg), encoding="utf-8")

    meta = {
        "id": f"{username}/{KERNEL_SLUG}",
        "title": slugify_title_from_slug(KERNEL_SLUG),
        "code_file": script_path.name,
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": False,
        "enable_tpu": False,
        "enable_internet": False,
        "dataset_sources": [dataset_ref],
        "competition_sources": [COMPETITION_SLUG],
        "kernel_sources": [],
        "model_sources": [],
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
    print(f"[kernel] Server-verified private 4-CPU kernel: {json.dumps(srv)}")
    if not srv.get("is_private", False):
        raise RuntimeError(f"PRIVACY VIOLATION: server reported is_private={srv.get('is_private')}")
    return f"{username}/{KERNEL_SLUG}"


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
    ap.add_argument("--launch", action="store_true", help="Stage dataset and push private 4-CPU kernel")
    ap.add_argument("--poll", action="store_true", help="Wait for kernel to finish and pull outputs")
    ap.add_argument("--pull", action="store_true", help="Pull kernel outputs into runs/wave24_cold_basin_tw9_test/")
    args = ap.parse_args()

    username = get_username()
    kref = f"{username}/{KERNEL_SLUG}"
    print("[quota_before]", json.dumps(get_quota_summary()))

    if args.launch:
        ds_ref = stage_and_push_dataset(username)
        kref = push_cpu_kernel(username, ds_ref)
        if not args.poll:
            return 0

    if args.poll:
        st = poll_kernel(kref, poll_sec=20, max_wait_sec=3000)
        print(f"[poll_final] status={st}")
        pull_kernel_output(kref, RUN_DIR / "kaggle_out")
        print("[quota_after]", json.dumps(get_quota_summary()))
        return 0 if st == "COMPLETE" else 1

    if args.pull:
        pull_kernel_output(kref, RUN_DIR / "kaggle_out")
        print("[quota_now]", json.dumps(get_quota_summary()))
        return 0

    ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
