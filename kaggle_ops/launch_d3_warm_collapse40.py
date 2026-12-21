#!/usr/bin/env python3
"""TASK-100: Stage clean-room cpp/d3_warm_collapse/ + cpp/scheduler/reg_sched.hpp + frozen
40-puzzle Wave-20 warm init CSV into PRIVATE Kaggle dataset
cataluna84/santa-2026-d3-warm-collapse-dev and launch 2 strictly PRIVATE Kaggle 4-core
CPU shards (cataluna84/santa-2026-cpu-worker-03 and -04, is_private=True, enable_gpu=False,
enable_tpu=False, enable_internet=False, 0.000h GPU quota, ZERO local compute).
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
import time
from pathlib import Path
from typing import List

WORKSPACE_ROOT = Path("/home/cataluna84/Documents/Workspace/santa_2026_kaggle")
sys.path.insert(0, str(WORKSPACE_ROOT))

from kaggle_ops.common import (
    COMPETITION_SLUG,
    DEFAULT_GENERATED_DIR,
    enforce_private_kernel_metadata,
    get_quota_summary,
    get_username,
    slugify_title_from_slug,
    verify_kernel_private_on_server,
)
from kaggle_ops.package_dataset import build_staged_dataset, push_private_dataset
from kaggle_ops.worker_template import render_worker_script

csv.field_size_limit(16 * 1024 * 1024)

DATASET_SLUG = "santa-2026-d3-warm-collapse-dev"
DATASET_TITLE = "Santa 2026 D3 Warm Collapse Dev"
BATCH_ID = "d3_warm_collapse40"

WORKER_SLUGS = [
    "santa-2026-cpu-worker-03",
    "santa-2026-cpu-worker-04",
]

RUN_DIR = WORKSPACE_ROOT / "runs/kaggle_d3_warm_collapse40"
COHORT_PATH = RUN_DIR / "cohort40.json"
INIT_CSV_PATH = RUN_DIR / "init_frozen_40.csv"
SNAP_DIR = WORKSPACE_ROOT / "kaggle_ops/staging/d3_warm_collapse40_snapshot"
GEN_DIR = DEFAULT_GENERATED_DIR / BATCH_ID

WORKER_RUNNER_SRC = r'''#!/usr/bin/env python3
"""Remote Kaggle 4-core CPU worker for TASK-100 D3 Warm-DAG Cone-Collapse."""

from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path

csv.field_size_limit(16 * 1024 * 1024)


def run_cmd(cmd: list[str], cwd: Path, env: dict, timeout: int) -> tuple[int, bool, float, str, str]:
    t0 = time.perf_counter()
    try:
        cp = subprocess.run(
            cmd,
            cwd=str(cwd),
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        return cp.returncode, False, round(time.perf_counter() - t0, 2), cp.stdout, cp.stderr
    except subprocess.TimeoutExpired as exc:
        out = exc.stdout if isinstance(exc.stdout, str) else (exc.stdout.decode("utf-8", "replace") if exc.stdout else "")
        err = exc.stderr if isinstance(exc.stderr, str) else (exc.stderr.decode("utf-8", "replace") if exc.stderr else "")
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
    if len(sys.argv) < 2:
        print("Usage: d3_warm_collapse_worker.py <shard_spec.json>", file=sys.stderr)
        return 2

    spec = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    shard_idx = int(spec["shard_index"])
    all_ids = list(spec["puzzle_ids"])
    work_dir = Path(spec["work_dir"])
    output_dir = Path(spec["output_dir"])
    threads = int(spec.get("threads", 4))
    puzzles_csv = find_puzzles_csv(spec.get("puzzles_csv"))
    init_csv = work_dir / "init_frozen_40.csv"
    output_dir.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = str(threads)

    src_dir = work_dir / "cpp/d3_warm_collapse"
    bin_path = work_dir / "d3_warm_collapse"
    asan_bin = work_dir / "test_d3_warm_collapse_asan"

    # =========================================================================
    # Stage 0: 0-warning compilation + ASan+UBSan unit tests (fail-fast!)
    # =========================================================================
    build_logs = []
    rel_cmd = [
        "g++", "-O3", "-std=c++20", "-march=native", "-pthread", "-fopenmp",
        "-Wall", "-Wextra", "-Wpedantic", "-Werror",
        "-o", str(bin_path), "main.cpp",
    ]
    rel_rc, _, rel_dt, rel_out, rel_err = run_cmd(rel_cmd, src_dir, env, 300)
    build_logs.append(f"$ {' '.join(rel_cmd)}\nrc={rel_rc} dt={rel_dt}s\n{rel_out}\n{rel_err}\n")

    asan_cmd = [
        "g++", "-O1", "-g", "-std=c++20", "-pthread", "-fopenmp",
        "-fsanitize=address,undefined", "-fno-omit-frame-pointer",
        "-Wall", "-Wextra", "-Wpedantic", "-Werror",
        "-o", str(asan_bin), "test_d3_warm_collapse.cpp",
    ]
    asan_rc, _, asan_dt, asan_out, asan_err = run_cmd(asan_cmd, src_dir, env, 300)
    build_logs.append(f"$ {' '.join(asan_cmd)}\nrc={asan_rc} dt={asan_dt}s\n{asan_out}\n{asan_err}\n")

    (output_dir / f"build_s{shard_idx}.log").write_text("\n".join(build_logs), encoding="utf-8")
    print(f"[Stage 0 Build s{shard_idx}] rel={rel_rc}({rel_dt}s) asan={asan_rc}({asan_dt}s)", flush=True)
    if rel_rc != 0 or asan_rc != 0:
        print("\n".join(build_logs)[-5000:], flush=True)
        raise RuntimeError(f"Build failed: rel={rel_rc} asan={asan_rc}")

    t_rc, t_to, t_dt, t_out, t_err = run_cmd([str(asan_bin)], work_dir, env, 300)
    (output_dir / f"asan_test_s{shard_idx}.log").write_text(
        f"rc={t_rc} to={t_to} dt={t_dt}s\n{t_out}\n{t_err}\n", encoding="utf-8"
    )
    print(f"[Stage 0 ASan+UBSan s{shard_idx}] rc={t_rc} to={t_to} dt={t_dt}s\n{t_out}", flush=True)
    if t_rc != 0 or t_to:
        print(t_err[-3000:], flush=True)
        raise RuntimeError(f"ASan+UBSan tests failed: rc={t_rc} to={t_to}")

    # =========================================================================
    # Stage 1: Run D3 Warm-DAG Cone-Collapse on shard's 20 stratified puzzles
    # =========================================================================
    out_csv = output_dir / f"collapsed_s{shard_idx}.csv"
    out_json = output_dir / f"collapsed_s{shard_idx}_stats.json"
    run_args = [
        str(bin_path),
        "--puzzles", str(puzzles_csv),
        "--init", str(init_csv),
        "--ids", ",".join(all_ids),
        "--max-bank", "44",
        "--min-cone", "3",
        "--max-d3", "50000000",
        "--seconds-per-puzzle", "140",
        "--threads", str(threads),
        "--seed", str(10001 + shard_idx),
        "--out-csv", str(out_csv),
        "--out-json", str(out_json),
    ]
    r_rc, r_to, r_dt, r_out, r_err = run_cmd(run_args, work_dir, env, 3600)
    (output_dir / f"collapse_s{shard_idx}.log").write_text(
        f"$ {' '.join(run_args)}\nrc={r_rc} to={r_to} dt={r_dt}s\n{r_out}\n{r_err}\n",
        encoding="utf-8",
    )
    print(f"[Stage 1 Collapse s{shard_idx}] rc={r_rc} to={r_to} dt={r_dt}s\n{r_out}", flush=True)
    if r_rc != 0 or r_to:
        print(r_err[-3000:], flush=True)
        raise RuntimeError(f"Warm collapse failed: rc={r_rc} to={r_to}")

    stats = json.loads(out_json.read_text(encoding="utf-8"))
    rows = stats.get("results", [])
    init_ops = sum(int(r["init_ops"]) for r in rows)
    final_ops = sum(int(r["final_ops"]) for r in rows)
    summary = {
        "shard_index": shard_idx,
        "n_puzzles": len(rows),
        "puzzle_ids": all_ids,
        "asan_rc": t_rc,
        "asan_dt": t_dt,
        "collapse_rc": r_rc,
        "collapse_dt": r_dt,
        "init_ops": init_ops,
        "final_ops": final_ops,
        "delta_ops": final_ops - init_ops,
        "strict_alg_hits": sum(int(r["strict_alg_hits"]) for r in rows),
        "accepted_op_wins": sum(int(r["accepted_op_wins"]) for r in rows),
        "accepted_peak_ties": sum(int(r["accepted_peak_ties"]) for r in rows),
        "reg_rejects_total": sum(int(r["reg_rejects_total"]) for r in rows),
        "total_wall_sec": round(time.perf_counter() - t_total, 2),
    }
    (output_dir / f"warm_collapse_s{shard_idx}_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"[DONE s{shard_idx}] init={init_ops} final={final_ops} ({final_ops - init_ops:+d}) "
        f"wins={summary['accepted_op_wins']} ties={summary['accepted_peak_ties']} "
        f"reg_rej={summary['reg_rejects_total']} wall={summary['total_wall_sec']}s",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''


def stage_cleanroom_snapshot() -> None:
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    if SNAP_DIR.exists():
        shutil.rmtree(SNAP_DIR)
    for sub in ("cpp/d3_warm_collapse", "cpp/scheduler"):
        (SNAP_DIR / sub).mkdir(parents=True, exist_ok=True)

    for p in sorted((WORKSPACE_ROOT / "cpp/d3_warm_collapse").iterdir()):
        if p.is_file() and (p.name == "Makefile" or p.suffix in (".hpp", ".cpp")):
            shutil.copy2(p, SNAP_DIR / "cpp/d3_warm_collapse" / p.name)

    shutil.copy2(WORKSPACE_ROOT / "cpp/scheduler/reg_sched.hpp", SNAP_DIR / "cpp/scheduler/reg_sched.hpp")
    shutil.copy2(INIT_CSV_PATH, SNAP_DIR / "init_frozen_40.csv")

    runner_p = SNAP_DIR / "d3_warm_collapse_worker.py"
    runner_p.write_text(WORKER_RUNNER_SRC, encoding="utf-8")
    runner_p.chmod(0o755)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    cohort = json.loads(COHORT_PATH.read_text(encoding="utf-8"))
    shard_ids: List[List[str]] = [list(cohort["shard_0_ids"]), list(cohort["shard_1_ids"])]

    quota_before = get_quota_summary()
    print(f"[QUOTA BEFORE] GPU used={quota_before['resources']['GPU']['used_hours']}h", flush=True)

    stage_cleanroom_snapshot()
    username = get_username()
    dataset_ref = f"{username}/{DATASET_SLUG}"

    staged = build_staged_dataset(
        slug=DATASET_SLUG,
        title=DATASET_TITLE,
        username=username,
        includes=["cpp", "init_frozen_40.csv", "d3_warm_collapse_worker.py"],
        workspace_root=SNAP_DIR,
    )
    print(
        f"[STAGE] {staged['file_count']} files, {staged['tar_bytes']/1e3:.1f} KB, "
        f"sha256={staged['tar_sha256'][:16]}...",
        flush=True,
    )
    if args.dry_run:
        return 0

    pushed = push_private_dataset(
        stage_dir=Path(str(staged["stage_dir"])),
        dataset_ref=dataset_ref,
        version_notes="TASK-100 clean-room D3 Warm-DAG Cone-Collapse prototype + 40-puzzle Wave-20 warm init",
        wait_ready=True,
        wait_timeout=240,
    )
    if not pushed.get("is_private"):
        raise RuntimeError(f"PRIVACY VIOLATION: dataset {dataset_ref} is not private!")
    print(
        f"[PKG] PRIVATE dataset {dataset_ref} v{pushed['version_number']} "
        f"private={pushed['is_private']} status={pushed['status']}",
        flush=True,
    )

    GEN_DIR.mkdir(parents=True, exist_ok=True)
    import kaggle
    api = kaggle.api

    workers = []
    for s_idx, (slug_tail, ids) in enumerate(zip(WORKER_SLUGS, shard_ids)):
        kernel_ref = f"{username}/{slug_tail}"
        title = slugify_title_from_slug(slug_tail)
        wdir = GEN_DIR / f"worker_{s_idx:02d}"
        wdir.mkdir(parents=True, exist_ok=True)

        worker_cfg = {
            "batch_id": BATCH_ID,
            "shard_index": s_idx,
            "num_shards": len(WORKER_SLUGS),
            "split": "scored",
            "puzzle_ids": ids,
            "mode": "cpu",
            "threads": 4,
            "time_budget_sec": 3900,
            "build_timeout_sec": 300,
            "competition_slug": COMPETITION_SLUG,
            "dataset_ref": dataset_ref,
            "build_cmd": "true",
            "run_cmd": "python3 /tmp/santa_work/d3_warm_collapse_worker.py {shard_spec}",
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

        resp = api.kernels_push(str(wdir), timeout=None, acc=None, no_run=False)
        err = getattr(resp, "error", None) if resp is not None else "null response"
        if err:
            raise RuntimeError(f"Kernel push error for {kernel_ref}: {err}")
        smeta = verify_kernel_private_on_server(kernel_ref)
        if smeta["enable_gpu"]:
            raise RuntimeError(f"GPU POLICY VIOLATION: {kernel_ref} has enable_gpu=True!")
        ver = (
            getattr(resp, "versionNumber", None)
            or getattr(resp, "version_number", None)
            or smeta.get("current_version_number")
        )
        print(
            f"[PUSHED] shard {s_idx}: {kernel_ref} v{ver} private={smeta['is_private']} "
            f"gpu={smeta['enable_gpu']} net={smeta['enable_internet']} n_ids={len(ids)}",
            flush=True,
        )
        workers.append({
            "shard_index": s_idx,
            "kernel_ref": kernel_ref,
            "worker_dir": str(wdir),
            "version_number": ver,
            "server_metadata": smeta,
            "puzzle_ids": ids,
            "pushed_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        })

    manifest = {
        "batch_id": BATCH_ID,
        "dataset_ref": dataset_ref,
        "output_dir": str(RUN_DIR),
        "quota_before": quota_before,
        "workers": workers,
    }
    manifest_path = RUN_DIR / "launch_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[MANIFEST] {manifest_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
