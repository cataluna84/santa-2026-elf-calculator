#!/usr/bin/env python3
"""Package triwalk v1 snapshot and launch 10 stratified private Kaggle CPU workers (TASK-11)."""

from __future__ import annotations

import argparse
import json
import sys
import time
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

DATASET_SLUG = "santa-2026-triwalk-v1"
DATASET_TITLE = "Santa 2026 Triwalk v1 Bundle"
BATCH_ID = "triwalk_v1_30s_scored"
SNAP_DIR = WORKSPACE_ROOT / "kaggle_ops/staging/triwalk_v1_snapshot"
SHARDS_FILE = WORKSPACE_ROOT / "kaggle_ops/staging/triwalk_v1_shards/stratified_10_shards.json"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-package", action="store_true")
    parser.add_argument("--shards", default=None, help="Comma-separated shard indices to push (default: all 0..9)")
    args = parser.parse_args()

    username = get_username()
    dataset_ref = f"{username}/{DATASET_SLUG}"

    # 1. Package & push private dataset (no competition CSVs, no credentials)
    pkg_info = None
    if not args.skip_package:
        staged = build_staged_dataset(
            slug=DATASET_SLUG,
            title=DATASET_TITLE,
            username=username,
            includes=["cpp", "warmstart", "triwalk_worker_runner.py"],
            workspace_root=SNAP_DIR,
        )
        print(f"[PKG] staged {staged['file_count']} files, {staged['tar_bytes']} bytes, sha256={staged['tar_sha256'][:16]}...", flush=True)
        pushed = push_private_dataset(
            stage_dir=Path(str(staged["stage_dir"])),
            dataset_ref=dataset_ref,
            version_notes="Frozen clean-room triwalk v1 + wave2 warm-start (173,209 ops)",
            wait_ready=True,
            wait_timeout=180,
        )
        print(f"[PKG] pushed {dataset_ref} v{pushed['version_number']} private={pushed['is_private']} status={pushed['status']} upload={pushed['upload_sec']}s wait={pushed['ready_wait_sec']}s", flush=True)
        pkg_info = {"staged": staged, "pushed": pushed}

    # 2. Load stratified 10 shards
    shards = json.loads(SHARDS_FILE.read_text(encoding="utf-8"))
    target_indices = (
        {int(x) for x in args.shards.split(",") if x.strip()}
        if args.shards
        else set(range(len(shards)))
    )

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
            "mode": "cpu",
            "dataset_ref": dataset_ref,
            "competition_slug": COMPETITION_SLUG,
            "split": "scored",
            "total_puzzles": 1000,
            "num_workers": len(shards),
            "output_dir": str(batch_out_dir),
            "package": pkg_info,
            "workers": [],
        }
        workers_by_idx = {}

    if pkg_info:
        manifest["package"] = pkg_info

    import kaggle

    build_cmd = (
        "g++ -O3 -std=c++20 -march=native -fopenmp -pthread "
        "-I/tmp/santa_work/cpp/include -I/tmp/santa_work/cpp/scheduler "
        "/tmp/santa_work/cpp/triwalk/triwalk_cli.cpp -o /tmp/santa_work/triwalk"
    )
    run_cmd = "python3 /tmp/santa_work/triwalk_worker_runner.py {shard_spec}"

    # 3. Render & push each selected worker shard (strictly private!)
    for shard in shards:
        si = int(shard["shard_index"])
        if si not in target_indices:
            continue

        slug_tail = f"santa-2026-cpu-worker-{si:02d}"
        kernel_ref = f"{username}/{slug_tail}"
        title = slugify_title_from_slug(slug_tail)
        worker_dir = batch_gen_dir / f"worker_{si:02d}"
        worker_dir.mkdir(parents=True, exist_ok=True)

        worker_cfg = {
            "batch_id": BATCH_ID,
            "shard_index": si,
            "num_shards": len(shards),
            "split": "scored",
            "puzzle_ids": shard["puzzle_ids"],
            "mode": "cpu",
            "threads": 4,
            "time_budget_sec": 7200,
            "build_timeout_sec": 600,
            "competition_slug": COMPETITION_SLUG,
            "dataset_ref": dataset_ref,
            "build_cmd": build_cmd,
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
            "enable_gpu": False,
            "enable_tpu": False,
            "enable_internet": False,
            "dataset_sources": [dataset_ref],
            "competition_sources": [COMPETITION_SLUG],
            "kernel_sources": [],
            "model_sources": [],
        }
        enforce_private_kernel_metadata(meta)
        (worker_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

        rec = {
            "shard_index": si,
            "kernel_ref": kernel_ref,
            "worker_dir": str(worker_dir),
            "puzzle_count": len(shard["puzzle_ids"]),
            "total_targets": shard["total_targets"],
            "puzzle_ids": shard["puzzle_ids"],
            "pushed": False,
            "push_error": None,
        }

        t0 = time.perf_counter()
        resp = kaggle.api.kernels_push(str(worker_dir), timeout=None, acc=None, no_run=False)
        push_sec = round(time.perf_counter() - t0, 3)
        rec["push_sec"] = push_sec

        if resp is None or getattr(resp, "error", None):
            err = getattr(resp, "error", "unknown push error")
            rec["push_error"] = err
            print(f"[PUSH s{si:02d}] REJECTED ({push_sec}s): {err}", flush=True)
        else:
            server_meta = verify_kernel_private_on_server(kernel_ref)
            rec["pushed"] = True
            rec["version_number"] = getattr(resp, "versionNumber", None) or server_meta["current_version_number"]
            rec["server_metadata"] = server_meta
            rec["pushed_at_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            print(
                f"[PUSH s{si:02d}] OK v{rec['version_number']} private={server_meta['is_private']} "
                f"({push_sec}s, {rec['puzzle_count']} puzzles)",
                flush=True,
            )

        workers_by_idx[si] = rec
        manifest["workers"] = [workers_by_idx[k] for k in sorted(workers_by_idx.keys())]
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    pushed_cnt = sum(1 for w in manifest["workers"] if w.get("pushed"))
    deferred = [w["shard_index"] for w in manifest["workers"] if not w.get("pushed")]
    print(f"[LAUNCH DONE] pushed={pushed_cnt}/{len(shards)} deferred={deferred} manifest={manifest_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
