#!/usr/bin/env python3
"""Wave 24 Rank 3 Pilot (TASK-135): Struct-Decompose-v2 30-Puzzle CPU Pilot on Kaggle.

Pipeline (100% remote on strictly PRIVATE Kaggle 4-CPU workers, 0.000h GPU):
  - Stage 0: Compile cpp/struct_decomp_v2 (strict -Wall -Wextra -Wpedantic -Werror) & cpp/triwalk_v9,
             run unit tests (`./test_sd2`).
  - Stage 1: C++20 global rational/affine/monomial hypergraph extraction (`./sd2_extract`).
  - Stage 2: Exact Steiner/hub-hypergraph MILP via `scipy.optimize.milp` (HiGHS) with iterative
             no-good cuts generating up to 5 diverse cold basins per puzzle (`milp_select.py`).
  - Stage 3: Joint small-constant compiler + bounded-depth (d <= 4) exact tail compression
             (single-target + shared residual pairs) + <= 48-reg scheduling (`./sd2_compile`).
  - Matched Arms (exact same 60s/puzzle TW9 budget, --no-cold-island):
      * Arm A (`Struct-Decompose-v2 Cold -> TW9`): top 3 diverse cold basins x 20s = 60s/puzzle.
      * Arm B (`Head -> TW9` matched control):    138,668 head x 60s = 60s/puzzle.

Strict compliance:
  - ZERO local g++/MILP/solver compute.
  - Private dataset: cataluna84/santa-2026-wave24-struct-decomp-pilot30 (server-verified).
  - Private 4-CPU workers ONLY: cataluna84/santa-2026-cpu-worker-02 & cpu-worker-03
    (enable_gpu=False, enable_tpu=False, enable_internet=False, is_private=True, 0.000h GPU).
  - Leaves store/ and submissions/cleanroom_wave8_current.csv strictly read-only.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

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

DATASET_SLUG = "santa-2026-wave24-struct-decomp-pilot30"
DATASET_TITLE = "Santa 2026 Wave24 Struct Decomp Pilot30"
BATCH_ID = "wave24_struct_decomp_v2_pilot30"

WORKER_SLUGS = [
    "santa-2026-cpu-worker-02",
    "santa-2026-cpu-worker-03",
]

# 15 worst excl>=3 shared puzzles (incl. scored_0162)
SHARED_15: List[str] = [
    "scored_0714", "scored_0653", "scored_0896", "scored_0509", "scored_0517",
    "scored_0923", "scored_0214", "scored_0182", "scored_0385", "scored_0041",
    "scored_0416", "scored_0524", "scored_0330", "scored_0803", "scored_0162",
]

# 15 worst excl>=3 multiplicative puzzles (incl. scored_0488 rank 3 & scored_0528 rank 5)
MULT_15: List[str] = [
    "scored_0477", "scored_0433", "scored_0488", "scored_0715", "scored_0528",
    "scored_0297", "scored_0985", "scored_0205", "scored_0778", "scored_0716",
    "scored_0193", "scored_0367", "scored_0948", "scored_0141", "scored_0960",
]

ORDERED_IDS: List[str] = SHARED_15 + MULT_15
FAMILY_MAP: Dict[str, str] = {pid: "shared" for pid in SHARED_15}
FAMILY_MAP.update({pid: "multiplicative" for pid in MULT_15})

# Balanced 2x15 sharding (interleaved difficulty across shared + mult)
SHARD_IDS: List[List[str]] = [
    [SHARED_15[i] for i in range(0, 15, 2)] + [MULT_15[i] for i in range(1, 15, 2)],
    [SHARED_15[i] for i in range(1, 15, 2)] + [MULT_15[i] for i in range(0, 15, 2)],
]

RUN_DIR = WORKSPACE_ROOT / "runs" / BATCH_ID
GEN_DIR = DEFAULT_GENERATED_DIR / BATCH_ID
HEAD_CSV = WORKSPACE_ROOT / "submissions" / "cleanroom_wave8_current.csv"

REMOTE_RUNNER_SRC = r'''#!/usr/bin/env python3
"""Remote Kaggle 4-CPU runner for Wave 24 Rank 3 Struct-Decompose-v2 30-Puzzle Pilot."""

from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path

csv.field_size_limit(16 * 1024 * 1024)


def run_step(name: str, cmd: list[str], cwd: Path, timeout: int = 1800) -> tuple[int, float, str, str]:
    t0 = time.perf_counter()
    print(f"=== [{name}] $ {' '.join(cmd)} ===", flush=True)
    cp = subprocess.run(cmd, cwd=str(cwd), capture_output=True, text=True, timeout=timeout, check=False)
    dt = round(time.perf_counter() - t0, 2)
    print(f"=== [{name}] rc={cp.returncode} dt={dt}s ===", flush=True)
    if cp.stdout:
        print(cp.stdout[-8000:], flush=True)
    if cp.stderr:
        print(cp.stderr[-4000:], flush=True)
    return cp.returncode, dt, cp.stdout, cp.stderr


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


def write_csv_map(path: Path, ids: list[str], mp: dict[str, str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["id", "program"])
        for pid in ids:
            if pid in mp:
                w.writerow([pid, mp[pid]])


def main() -> int:
    t_all = time.perf_counter()
    work_dir = Path(os.environ.get("SANTA_WORK_DIR", "/tmp/santa_work")).resolve()
    out_dir = Path(os.environ.get("SANTA_OUTPUT_DIR", "/kaggle/working")).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    spec = json.loads((work_dir / "shard_spec.json").read_text(encoding="utf-8"))
    shard_idx = int(spec["shard_index"])
    threads = int(spec.get("threads", 4))
    puzzles_csv = Path(spec["puzzles_csv"])
    shard_ids: list[str] = list(spec["puzzle_ids"])

    ids_file = work_dir / f"shard_{shard_idx}_ids.txt"
    ids_file.write_text("\n".join(shard_ids) + "\n", encoding="utf-8")

    sd2_dir = work_dir / "cpp" / "struct_decomp_v2"
    tw9_dir = work_dir / "cpp" / "triwalk_v9"
    head_csv = work_dir / "snapshots" / "head_pilot30.csv"

    timings: dict[str, float] = {}

    # Stage 0: Build struct_decomp_v2 (strict -Werror), run unit tests, build triwalk_v9
    rc, dt, out, err = run_step("build_sd2", ["make", "-j4", "all"], sd2_dir, timeout=300)
    (out_dir / f"build_sd2_s{shard_idx}.log").write_text(out + "\n" + err, encoding="utf-8")
    timings["build_sd2"] = dt
    if rc != 0:
        return 1

    rc, dt, out, err = run_step("test_sd2", ["./test_sd2"], sd2_dir, timeout=120)
    (out_dir / f"test_sd2_s{shard_idx}.log").write_text(out + "\n" + err, encoding="utf-8")
    timings["test_sd2"] = dt
    if rc != 0:
        return 1

    tw9_bin = tw9_dir / "triwalk_v9"
    rc, dt, out, err = run_step(
        "build_tw9",
        ["g++", "-O3", "-std=c++20", "-march=native", "-fopenmp",
         "-Wall", "-Wextra", "-Wpedantic", "-Werror",
         "-o", str(tw9_bin), "triwalk_cli.cpp"],
        tw9_dir,
        timeout=300,
    )
    (out_dir / f"build_tw9_s{shard_idx}.log").write_text(out + "\n" + err, encoding="utf-8")
    timings["build_tw9"] = dt
    if rc != 0:
        return 1

    # Stage 1: C++20 Global Rational/Affine/Monomial Hypergraph Extraction
    hg_json = work_dir / f"hypergraphs_s{shard_idx}.json"
    rc, dt, out, err = run_step(
        "stage1_extract",
        [str(sd2_dir / "sd2_extract"),
         "--puzzles", str(puzzles_csv),
         "--ids", str(ids_file),
         "--threads", str(threads),
         "--seed", str(20262401 + shard_idx * 100),
         "--out-json", str(hg_json)],
        work_dir,
        timeout=600,
    )
    (out_dir / f"stage1_extract_s{shard_idx}.log").write_text(out + "\n" + err, encoding="utf-8")
    timings["stage1_extract"] = dt
    if rc != 0:
        return 1

    # Stage 2: Exact Global Steiner/Hub MILP (scipy.optimize.milp / HiGHS) with No-Good Cuts
    basins_txt = work_dir / f"basins_s{shard_idx}.txt"
    milp_summary = out_dir / f"stage2_milp_s{shard_idx}.json"
    rc, dt, out, err = run_step(
        "stage2_milp",
        [sys.executable, str(sd2_dir / "milp_select.py"),
         "--hypergraphs", str(hg_json),
         "--out-basins", str(basins_txt),
         "--out-summary", str(milp_summary),
         "--num-basins", "5",
         "--time-limit", "3.5",
         "--mip-rel-gap", "0.01",
         "--threads", str(threads)],
        work_dir,
        timeout=900,
    )
    (out_dir / f"stage2_milp_s{shard_idx}.log").write_text(out + "\n" + err, encoding="utf-8")
    timings["stage2_milp"] = dt
    if rc != 0:
        return 1

    # Stage 3: Joint Small-Constant Compiler + Bounded-Depth (d <= 4) Exact Tail Compression
    raw_cold_csv = out_dir / f"raw_cold_s{shard_idx}.csv"
    basin_prefix = work_dir / f"cold_basin_s{shard_idx}"
    compile_json = out_dir / f"stage3_compile_s{shard_idx}.json"
    rc, dt, out, err = run_step(
        "stage3_compile",
        [str(sd2_dir / "sd2_compile"),
         "--puzzles", str(puzzles_csv),
         "--ids", str(ids_file),
         "--basins", str(basins_txt),
         "--keep-k", "3",
         "--threads", str(threads),
         "--out-csv", str(raw_cold_csv),
         "--out-basin-prefix", str(basin_prefix),
         "--out-json", str(compile_json)],
        work_dir,
        timeout=900,
    )
    (out_dir / f"stage3_compile_s{shard_idx}.log").write_text(out + "\n" + err, encoding="utf-8")
    timings["stage3_compile"] = dt
    if rc != 0:
        return 1

    # Arm A: Struct-Decompose-v2 Cold -> TW9 (3 diverse cold basins x 20s = 60s/puzzle total!)
    tw_common_flags = ["--no-cold-island"]
    best_arm_a: dict[str, str] = load_csv_map(raw_cold_csv)
    best_arm_a_src: dict[str, str] = {pid: "raw_cold" for pid in best_arm_a}
    arm_a_per_basin_ops: dict[str, dict[str, int]] = {pid: {} for pid in shard_ids}

    for bk in range(3):
        b_csv = Path(f"{basin_prefix}_b{bk}.csv")
        out_bk_csv = work_dir / f"arm_a_b{bk}_s{shard_idx}.csv"
        out_bk_dir = work_dir / f"arm_a_b{bk}_s{shard_idx}_dir"
        rc, dt, out, err = run_step(
            f"arm_a_tw9_b{bk}",
            [str(tw9_bin),
             "--puzzles", str(puzzles_csv),
             "--init", str(b_csv),
             "--ids", str(ids_file),
             "--seconds-per-puzzle", "20",
             "--threads", str(threads),
             "--seed", str(20262401 + bk * 17 + shard_idx * 1000),
             *tw_common_flags,
             "--out-csv", str(out_bk_csv),
             "--out-dir", str(out_bk_dir)],
            work_dir,
            timeout=900,
        )
        (out_dir / f"arm_a_b{bk}_s{shard_idx}.log").write_text(out + "\n" + err, encoding="utf-8")
        timings[f"arm_a_b{bk}"] = dt
        if rc != 0:
            return 1
        b_map = load_csv_map(out_bk_csv)
        for pid, pjson in b_map.items():
            plen = len(json.loads(pjson))
            arm_a_per_basin_ops[pid][f"b{bk}"] = plen
            if pid not in best_arm_a or plen < len(json.loads(best_arm_a[pid])):
                best_arm_a[pid] = pjson
                best_arm_a_src[pid] = f"cold_b{bk}_tw9"

    arm_a_csv = out_dir / f"cold_tw9_s{shard_idx}.csv"
    write_csv_map(arm_a_csv, shard_ids, best_arm_a)

    # Arm B: Matched Head -> TW9 control (exact same 60s/puzzle budget, identical --no-cold-island!)
    arm_b_csv = out_dir / f"head_tw9_s{shard_idx}.csv"
    arm_b_dir = work_dir / f"arm_b_s{shard_idx}_dir"
    rc, dt, out, err = run_step(
        "arm_b_head_tw9",
        [str(tw9_bin),
         "--puzzles", str(puzzles_csv),
         "--init", str(head_csv),
         "--ids", str(ids_file),
         "--seconds-per-puzzle", "60",
         "--threads", str(threads),
         "--seed", str(20262401 + shard_idx * 1000),
         *tw_common_flags,
         "--out-csv", str(arm_b_csv),
         "--out-dir", str(arm_b_dir)],
        work_dir,
        timeout=900,
    )
    (out_dir / f"arm_b_head_tw9_s{shard_idx}.log").write_text(out + "\n" + err, encoding="utf-8")
    timings["arm_b_head_tw9"] = dt
    if rc != 0:
        return 1

    head_map = load_csv_map(head_csv)
    raw_map = load_csv_map(raw_cold_csv)
    arm_b_map = load_csv_map(arm_b_csv)

    per_puzzle = []
    for pid in shard_ids:
        h_ops = len(json.loads(head_map[pid]))
        r_ops = len(json.loads(raw_map[pid]))
        a_ops = len(json.loads(best_arm_a[pid]))
        b_ops = len(json.loads(arm_b_map[pid]))
        per_puzzle.append({
            "id": pid,
            "head_ops": h_ops,
            "raw_cold_ops": r_ops,
            "cold_tw9_ops": a_ops,
            "head_tw9_ops": b_ops,
            "delta_vs_head": a_ops - h_ops,
            "delta_vs_ctrl": a_ops - b_ops,
            "ctrl_vs_head": b_ops - h_ops,
            "arm_a_winning_basin": best_arm_a_src[pid],
            "arm_a_basin_ops": arm_a_per_basin_ops[pid],
        })

    summary = {
        "shard_index": shard_idx,
        "n_puzzles": len(shard_ids),
        "timings_sec": timings,
        "total_wall_sec": round(time.perf_counter() - t_all, 2),
        "head_total": sum(x["head_ops"] for x in per_puzzle),
        "raw_cold_total": sum(x["raw_cold_ops"] for x in per_puzzle),
        "cold_tw9_total": sum(x["cold_tw9_ops"] for x in per_puzzle),
        "head_tw9_total": sum(x["head_tw9_ops"] for x in per_puzzle),
        "per_puzzle": per_puzzle,
    }
    (out_dir / f"pilot30_s{shard_idx}_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"=== SHARD {shard_idx} COMPLETE: wall={summary['total_wall_sec']}s "
        f"head={summary['head_total']} raw_cold={summary['raw_cold_total']} "
        f"cold_tw9={summary['cold_tw9_total']} head_tw9={summary['head_tw9_total']} ===",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''


def freeze_head_snapshot() -> Path:
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    snap = RUN_DIR / "head_pilot30.csv"
    head_map: Dict[str, str] = {}
    with HEAD_CSV.open("r", encoding="utf-8", newline="") as f:
        r = csv.reader(f)
        next(r, None)
        for row in r:
            if len(row) >= 2 and row[0].strip() in FAMILY_MAP:
                head_map[row[0].strip()] = row[1].strip()
    missing = set(ORDERED_IDS) - set(head_map)
    if missing:
        raise RuntimeError(f"Missing pilot IDs in {HEAD_CSV}: {sorted(missing)}")
    with snap.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["id", "program"])
        for pid in ORDERED_IDS:
            w.writerow([pid, head_map[pid]])
    sh_ops = sum(len(json.loads(head_map[p])) for p in SHARED_15)
    mu_ops = sum(len(json.loads(head_map[p])) for p in MULT_15)
    print(f"[snapshot] frozen 30 pilot head programs: shared15={sh_ops}, mult15={mu_ops}, total={sh_ops + mu_ops}")
    return snap


def stage_and_push_dataset(username: str) -> str:
    head_snap = freeze_head_snapshot()
    runner_path = RUN_DIR / "pilot30_remote_runner.py"
    runner_path.write_text(REMOTE_RUNNER_SRC, encoding="utf-8")

    staged = build_staged_dataset(
        slug=DATASET_SLUG,
        title=DATASET_TITLE,
        username=username,
        includes=[
            "cpp/struct_decomp_v2",
            "cpp/triwalk_v9",
            "cpp/include/verifier.hpp",
            "cpp/scheduler/reg_sched.hpp",
        ],
        extra_files=[
            (head_snap, "snapshots/head_pilot30.csv"),
            (runner_path, "runners/pilot30_remote_runner.py"),
        ],
    )
    print(f"[dataset] Staged {staged['file_count']} files ({staged['tar_bytes']} bytes)")
    srv = push_private_dataset(
        stage_dir=Path(staged["stage_dir"]),
        dataset_ref=f"{username}/{DATASET_SLUG}",
        version_notes="Wave 24 Rank 3 Struct-Decompose-v2 30-puzzle CPU pilot clean-room bundle",
    )
    print(f"[dataset] Server-verified private: {json.dumps(srv)}")
    return f"{username}/{DATASET_SLUG}"


def push_worker_shards(username: str, dataset_ref: str) -> List[str]:
    kbin = get_kaggle_bin()
    refs: List[str] = []
    for s_idx, (slug, s_ids) in enumerate(zip(WORKER_SLUGS, SHARD_IDS)):
        kdir = GEN_DIR / f"shard_{s_idx}"
        kdir.mkdir(parents=True, exist_ok=True)
        script_path = kdir / f"sd2_pilot30_s{s_idx}.py"
        meta_path = kdir / "kernel-metadata.json"

        worker_cfg = {
            "batch_id": BATCH_ID,
            "shard_index": s_idx,
            "num_shards": len(WORKER_SLUGS),
            "split": "scored",
            "mode": "cpu",
            "threads": 4,
            "time_budget_sec": 3600,
            "competition_slug": COMPETITION_SLUG,
            "dataset_ref": dataset_ref,
            "puzzle_ids": s_ids,
            "run_cmd": "python3 {work_dir}/runners/pilot30_remote_runner.py",
        }
        script_path.write_text(render_worker_script(worker_cfg), encoding="utf-8")

        meta = {
            "id": f"{username}/{slug}",
            "title": slugify_title_from_slug(slug),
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

        cp = run_cli([kbin, "kernels", "push", "-p", str(kdir)], timeout=180)
        print(f"[push s{s_idx} -> {slug}] {cp.stdout.strip()}")
        if cp.stderr.strip():
            print(cp.stderr.strip())
        if cp.returncode != 0 or "error" in (cp.stdout + cp.stderr).lower():
            raise RuntimeError(f"Push failed for {slug}: rc={cp.returncode} out={cp.stdout} err={cp.stderr}")

        kref = f"{username}/{slug}"
        srv = verify_kernel_private_on_server(kref)
        print(f"[verify s{s_idx}] Server-verified private 4-CPU kernel: {json.dumps(srv)}")
        if not srv.get("is_private", False):
            raise RuntimeError(f"PRIVACY VIOLATION on {kref}: {srv}")
        refs.append(kref)
    return refs


def check_status(refs: List[str]) -> Dict[str, str]:
    kbin = get_kaggle_bin()
    out: Dict[str, str] = {}
    for kref in refs:
        cp = run_cli([kbin, "kernels", "status", kref], timeout=60)
        out[kref] = (cp.stdout + " " + cp.stderr).strip()
    return out


def pull_and_merge(refs: List[str]) -> int:
    kbin = get_kaggle_bin()
    for s_idx, kref in enumerate(refs):
        dest = RUN_DIR / f"kaggle_out_s{s_idx}"
        dest.mkdir(parents=True, exist_ok=True)
        cp = run_cli([kbin, "kernels", "output", kref, "-p", str(dest), "-o"], timeout=180)
        print(f"[pull s{s_idx}] {cp.stdout.strip()}")
        if cp.stderr.strip():
            print(cp.stderr.strip())
        if cp.returncode != 0:
            raise RuntimeError(f"Output pull failed for {kref}: rc={cp.returncode}")

    def merge_csvs(pattern_fn, dst_path: Path) -> Dict[str, str]:
        merged: Dict[str, str] = {}
        for s_idx in range(len(refs)):
            src = RUN_DIR / f"kaggle_out_s{s_idx}" / pattern_fn(s_idx)
            if not src.is_file():
                raise FileNotFoundError(f"Missing output CSV: {src}")
            with src.open("r", encoding="utf-8", newline="") as f:
                r = csv.reader(f)
                next(r, None)
                for row in r:
                    if len(row) >= 2 and row[0].strip():
                        merged[row[0].strip()] = row[1].strip()
        with dst_path.open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(["id", "program"])
            for pid in ORDERED_IDS:
                if pid in merged:
                    w.writerow([pid, merged[pid]])
        print(f"[merge] wrote {dst_path.name} ({len(merged)}/{len(ORDERED_IDS)} puzzles)")
        return merged

    raw_m = merge_csvs(lambda s: f"raw_cold_s{s}.csv", RUN_DIR / "struct_decomp_raw_cold.csv")
    cold_m = merge_csvs(lambda s: f"cold_tw9_s{s}.csv", RUN_DIR / "struct_decomp_cold_tw9.csv")
    ctrl_m = merge_csvs(lambda s: f"head_tw9_s{s}.csv", RUN_DIR / "control_head_tw9.csv")

    print(
        f"[totals] raw_cold={sum(len(json.loads(raw_m[p])) for p in ORDERED_IDS)} "
        f"cold_tw9={sum(len(json.loads(cold_m[p])) for p in ORDERED_IDS)} "
        f"ctrl_head_tw9={sum(len(json.loads(ctrl_m[p])) for p in ORDERED_IDS)}"
    )
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Wave 24 Rank 3 Struct-Decompose-v2 30-Puzzle CPU Pilot")
    ap.add_argument("--launch", action="store_true", help="Stage dataset & launch 2x15 private 4-CPU shards")
    ap.add_argument("--status", action="store_true", help="Check status of both worker shards")
    ap.add_argument("--wait", action="store_true", help="Poll until both shards complete, then pull & merge")
    ap.add_argument("--pull", action="store_true", help="Pull outputs & merge into runs/wave24_struct_decomp_v2_pilot30/")
    ap.add_argument("--poll-interval", type=int, default=20)
    args = ap.parse_args()

    username = get_username()
    refs = [f"{username}/{s}" for s in WORKER_SLUGS]
    print("[quota_before]", json.dumps(get_quota_summary()))

    if args.launch:
        ds_ref = stage_and_push_dataset(username)
        refs = push_worker_shards(username, ds_ref)
        if not args.wait:
            return 0

    if args.status:
        st = check_status(refs)
        for k, v in st.items():
            print(f"  {k}: {v}")
        return 0

    if args.wait:
        t0 = time.time()
        last = {}
        while True:
            st = check_status(refs)
            if st != last:
                print(f"[poll +{int(time.time() - t0)}s]", json.dumps(st), flush=True)
                last = st
            vals = list(st.values())
            if all("COMPLETE" in v for v in vals):
                break
            if any("ERROR" in v or "CANCEL" in v for v in vals):
                print("[ERROR] At least one shard failed!", flush=True)
                # Still pull logs for diagnostics
                for s_idx, kref in enumerate(refs):
                    dest = RUN_DIR / f"kaggle_out_s{s_idx}"
                    dest.mkdir(parents=True, exist_ok=True)
                    run_cli([get_kaggle_bin(), "kernels", "output", kref, "-p", str(dest), "-o"], timeout=120)
                return 1
            time.sleep(args.poll_interval)
        rc = pull_and_merge(refs)
        print("[quota_after]", json.dumps(get_quota_summary()))
        return rc

    if args.pull:
        rc = pull_and_merge(refs)
        print("[quota_now]", json.dumps(get_quota_summary()))
        return rc

    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
