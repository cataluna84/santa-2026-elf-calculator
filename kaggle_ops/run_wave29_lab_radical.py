"""wave29 lab radical: prepare private worker files for the radical search."""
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

WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORKSPACE_ROOT))

from kaggle_ops.common import (
    COMPETITION_SLUG, DEFAULT_GENERATED_DIR, enforce_private_kernel_metadata,
    slugify_title_from_slug,
)
from kaggle_ops.cpu_archive import OWNER, dataset, worker
from kaggle_ops.cpu_archive import stage_bundle as build_staged_dataset
from kaggle_ops.worker_template import render_worker_script

csv.field_size_limit(16 * 1024 * 1024)

BATCH_ID = "wave29_lab_radical"
DATASET_SLUG = dataset(BATCH_ID)
DATASET_TITLE = "Santa 2026 Wave29 Lab Radical"

WORKER_SLUGS = [
    worker(1),
    worker(2),
]

PILLAR1_IDS = [
    "scored_0409",  # mult 17b, K=9, head=21
    "scored_0387",  # shared 17b, K=8, head=24
    "scored_0113",  # mixed 15b, K=11, head=26
    "scored_0701",  # ind 20b, K=8, head=27
    "scored_0024",  # mixed 15b, K=13, head=29
]

PILLAR2_IDS = [
    "scored_0098",  # ind 40b, K=32, vl/maxT=2.84x, head=187
    "scored_0001",  # ind 50b, K=32, vl/maxT=1.51x, head=236
    "scored_0002",  # ind 60b, K=28, vl/maxT=1.01x, pk48, head=264
    "scored_0162",  # shared 38-59b, K=32, vl/maxT=1.76x, head=135
    "scored_0528",  # mult 20-54b, K=30, vl/maxT=2.43x, head=144
    "scored_0383",  # shared 28-50b, K=32, vl/maxT=1.06x, head=129
    "scored_0369",  # mixed 35-60b, K=31, vl/maxT=1.00x, pk48, head=251
    "scored_0170",  # mixed 38-60b, K=32, vl/maxT=1.03x, pk48, head=247
]

ALL_IDS = PILLAR1_IDS + PILLAR2_IDS

RUN_DIR = WORKSPACE_ROOT / "runs" / BATCH_ID
SNAP_DIR = WORKSPACE_ROOT / "kaggle_ops/staging" / f"{BATCH_ID}_snapshot"
GEN_DIR = DEFAULT_GENERATED_DIR / BATCH_ID
HEAD_CSV = WORKSPACE_ROOT / "submissions/cleanroom_wave8_current.csv"
HEAD_SNAPSHOT_CSV = RUN_DIR / "head_lab_radical.csv"

REMOTE_WORKER_SRC = r'''#!/usr/bin/env python3
"""Remote Kaggle 4-CPU worker for Wave 29 Lab Radical (Pillar 1 or Pillar 2)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path


def run_cmd(cmd: list[str], cwd: Path, env: dict, timeout: int) -> tuple[int, bool, float, str, str]:
    t0 = time.perf_counter()
    try:
        cp = subprocess.run(
            cmd, cwd=str(cwd), env=env, capture_output=True, text=True, timeout=timeout, check=False
        )
        return cp.returncode, False, round(time.perf_counter() - t0, 2), cp.stdout, cp.stderr
    except subprocess.TimeoutExpired as exc:
        out = exc.stdout if isinstance(exc.stdout, str) else ""
        err = exc.stderr if isinstance(exc.stderr, str) else ""
        return 124, True, round(time.perf_counter() - t0, 2), out, err


def find_puzzles_csv(hint: str | None) -> Path:
    cands = []
    if hint:
        cands.append(Path(hint))
    cands.extend([
        Path("/kaggle/input/competitions/santa-2026/puzzles.csv"),
        Path("/kaggle/input/santa-2026/puzzles.csv"),
    ])
    for p in cands:
        if p.is_file():
            return p
    raise FileNotFoundError(f"Could not locate puzzles.csv among {cands}")


def main() -> int:
    t_total = time.perf_counter()
    if len(sys.argv) < 3:
        print("Usage: lab_radical_worker.py <shard_spec.json> <pillar1|pillar2>", file=sys.stderr)
        return 2

    spec = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    pillar = sys.argv[2]
    work_dir = Path(spec["work_dir"])
    out_dir = Path(spec["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    puzzles_csv = find_puzzles_csv(spec.get("puzzles_csv"))
    head_csv = work_dir / "head_lab_radical.csv"
    ids_csv = ",".join(spec["puzzle_ids"])

    env = dict(os.environ)
    env["OMP_NUM_THREADS"] = str(spec.get("threads", 4))

    src_name = "pillar1_exact_beam.cpp" if pillar == "pillar1" else "pillar2_paradigms.cpp"
    bin_path = work_dir / f"{pillar}_bin"
    build_cmd = [
        "g++", "-O3", "-std=c++20", "-march=native", "-fopenmp",
        "-Wall", "-Wextra",
        f"-I{work_dir}/cpp/include",
        f"-I{work_dir}/cpp/scheduler",
        str(work_dir / "cpp/lab_radical" / src_name),
        "-o", str(bin_path),
    ]
    print(f"[BUILD] {' '.join(build_cmd)}", flush=True)
    rc, to, sec, bout, berr = run_cmd(build_cmd, work_dir, env, timeout=240)
    print(f"[BUILD] rc={rc} timeout={to} sec={sec}", flush=True)
    if bout:
        print(bout, flush=True)
    if berr:
        print(berr, file=sys.stderr, flush=True)
    if rc != 0:
        (out_dir / f"{pillar}_build_error.txt").write_text(bout + "\n" + berr, encoding="utf-8")
        return rc

    if pillar == "pillar1":
        run_args = [
            str(bin_path),
            "--puzzles", str(puzzles_csv),
            "--head", str(head_csv),
            "--ids", ids_csv,
            "--out-dir", str(out_dir),
            "--beam-width", "12000",
            "--time-per-pz", "160",
        ]
        run_timeout = 1800
    else:
        run_args = [
            str(bin_path),
            "--puzzles", str(puzzles_csv),
            "--head", str(head_csv),
            "--ids", ids_csv,
            "--out-dir", str(out_dir),
        ]
        run_timeout = 1800

    print(f"[RUN] {' '.join(run_args)}", flush=True)
    rc2, to2, sec2, rout, rerr = run_cmd(run_args, work_dir, env, timeout=run_timeout)
    print(f"[RUN] rc={rc2} timeout={to2} sec={sec2}", flush=True)
    (out_dir / f"{pillar}_stdout.log").write_text(rout, encoding="utf-8")
    (out_dir / f"{pillar}_stderr.log").write_text(rerr, encoding="utf-8")
    print(rout[-12000:], flush=True)
    if rerr:
        print(rerr[-4000:], file=sys.stderr, flush=True)

    meta = {
        "pillar": pillar,
        "build_rc": rc,
        "build_sec": sec,
        "run_rc": rc2,
        "run_timeout": to2,
        "run_sec": sec2,
        "total_sec": round(time.perf_counter() - t_total, 2),
        "ids": spec["puzzle_ids"],
    }
    (out_dir / f"{pillar}_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return rc2


if __name__ == "__main__":
    raise SystemExit(main())
'''


def load_csv_map(path: Path) -> Dict[str, str]:
    out: Dict[str, str] = {}
    with path.open("r", encoding="utf-8", newline="") as f:
        r = csv.reader(f)
        next(r, None)
        for row in r:
            if len(row) >= 2 and row[0].strip():
                out[row[0].strip()] = row[1].strip()
    return out


def write_csv(path: Path, ids: List[str], mp: Dict[str, str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["id", "program"])
        for pid in ids:
            if pid in mp:
                w.writerow([pid, mp[pid]])


def freeze_head_snapshot() -> Dict[str, str]:
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    head = load_csv_map(HEAD_CSV)
    missing = [pid for pid in ALL_IDS if pid not in head]
    if missing:
        raise RuntimeError(f"Missing IDs in {HEAD_CSV}: {missing}")
    subset = {pid: head[pid] for pid in ALL_IDS}
    write_csv(HEAD_SNAPSHOT_CSV, ALL_IDS, subset)
    tot = sum(len(json.loads(subset[p])) for p in ALL_IDS)
    print(f"[SNAPSHOT] Froze {len(ALL_IDS)} head programs -> {HEAD_SNAPSHOT_CSV} (total={tot} ops)", flush=True)
    return subset


def stage_cleanroom_dataset() -> str:
    freeze_head_snapshot()
    SNAP_DIR.mkdir(parents=True, exist_ok=False)
    for sub in ("cpp/lab_radical", "cpp/include", "cpp/scheduler"):
        (SNAP_DIR / sub).mkdir(parents=True, exist_ok=True)

    for p in sorted((WORKSPACE_ROOT / "cpp/lab_radical").iterdir()):
        if p.is_file() and p.suffix in (".hpp", ".cpp"):
            shutil.copy2(p, SNAP_DIR / "cpp/lab_radical" / p.name)
    shutil.copy2(WORKSPACE_ROOT / "cpp/include/verifier.hpp", SNAP_DIR / "cpp/include/verifier.hpp")
    shutil.copy2(WORKSPACE_ROOT / "cpp/scheduler/reg_sched.hpp", SNAP_DIR / "cpp/scheduler/reg_sched.hpp")
    shutil.copy2(HEAD_SNAPSHOT_CSV, SNAP_DIR / "head_lab_radical.csv")

    runner_p = SNAP_DIR / "lab_radical_worker.py"
    runner_p.write_text(REMOTE_WORKER_SRC, encoding="utf-8")
    runner_p.chmod(0o755)

    username = OWNER
    dataset_ref = f"{username}/{DATASET_SLUG}"
    staged = build_staged_dataset(
        slug=DATASET_SLUG,
        title=DATASET_TITLE,
        username=username,
        includes=["cpp", "head_lab_radical.csv", "lab_radical_worker.py"],
        workspace_root=SNAP_DIR,
    )
    print(
        f"[STAGE] {staged['file_count']} files, {staged['tar_bytes']/1e3:.1f} KB, "
        f"sha256={staged['tar_sha256'][:16]}...",
        flush=True,
    )
    return dataset_ref


def render_worker(shard_idx: int, slug_tail: str, ids: List[str], dataset_ref: str, pillar: str) -> None:
    username = OWNER
    kernel_ref = f"{username}/{slug_tail}"
    title = slugify_title_from_slug(slug_tail)
    wdir = GEN_DIR / f"worker_{shard_idx:02d}_{pillar}"
    wdir.mkdir(parents=True, exist_ok=True)

    worker_cfg = {
        "batch_id": BATCH_ID,
        "shard_index": shard_idx,
        "num_shards": 2,
        "split": "scored",
        "puzzle_ids": ids,
        "mode": "cpu",
        "threads": 4,
        "time_budget_sec": 2400,
        "build_timeout_sec": 300,
        "competition_slug": COMPETITION_SLUG,
        "dataset_ref": dataset_ref,
        "build_cmd": "true",
        "run_cmd": f"python3 {{work_dir}}/lab_radical_worker.py {{shard_spec}} {pillar}",
    }
    (wdir / "worker.py").write_text(render_worker_script(worker_cfg), encoding="utf-8")

    meta = {
        "id": kernel_ref,
        "title": title,
        "code_file": "worker.py",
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
    (wdir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["stage"])
    parser.parse_args()
    ref = stage_cleanroom_dataset()
    render_worker(0, WORKER_SLUGS[0], PILLAR1_IDS, ref, "pillar1")
    render_worker(1, WORKER_SLUGS[1], PILLAR2_IDS, ref, "pillar2")
