#!/usr/bin/env python3
"""Unit tests for kaggle_ops security guardrails, partitioning, and staging."""

import json
import py_compile
import tempfile
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from kaggle_ops.common import (
    WORKSPACE_ROOT,
    enforce_private_kernel_metadata,
    is_forbidden_upload_path,
    load_puzzle_ids,
    partition_ids,
    slugify_title_from_slug,
)
from kaggle_ops.package_dataset import build_staged_dataset, collect_bundle_files
from kaggle_ops.worker_template import render_worker_script


def test_forbidden_paths():
    must_block = [
        "data/puzzles.csv",
        "data/practice_puzzles.csv",
        "data/sample_submission.csv",
        "data/santa-2026.zip",
        "subdir/puzzles.csv",
        "access_token",
        ".kaggle/access_token",
        "kaggle.json",
        "secrets/my_kaggle.json",
        ".env",
        ".venv/bin/python",
        "cpp/build.o",
        "src/libfoo.so",
        "bundle.zip",
        "runs/exp1/out.json",
        "submissions/sub.csv",
        "store/backups/old.json",
        "../outside.txt",
    ]
    for p in must_block:
        reason = is_forbidden_upload_path(p)
        assert reason is not None, f"Expected '{p}' to be blocked, but it was allowed!"

    must_allow = [
        "cpp/include/verifier.hpp",
        "cpp/constructor/main.cpp",
        "src/verifier.py",
        "store/best_programs.json",
        "kaggle_ops/smoke_batch_probe.cpp",
    ]
    for p in must_allow:
        reason = is_forbidden_upload_path(p)
        assert reason is None, f"Expected '{p}' to be allowed, but got: {reason}"


def test_private_enforcement():
    enforce_private_kernel_metadata({"id": "u/k", "is_private": True})
    for bad in [
        {"id": "u/k", "is_private": False},
        {"id": "u/k", "is_private": "true"},
        {"id": "u/k"},
    ]:
        try:
            enforce_private_kernel_metadata(bad)
            raise AssertionError(f"Expected ValueError for {bad}")
        except ValueError:
            pass


def test_slugify_consistency():
    from slugify import slugify

    for slug_tail in [
        "santa-2026-smoke-cpu",
        "santa-2026-smoke-gpu",
        "santa-2026-cpu-worker-00",
        "santa-2026-gpu-worker-03",
    ]:
        title = slugify_title_from_slug(slug_tail)
        assert slugify(title) == slug_tail, f"{title!r} slugified to {slugify(title)!r} != {slug_tail!r}"


def test_partition_scored_ids():
    ids = load_puzzle_ids("scored")
    assert len(ids) == 1000, f"Expected 1000 scored IDs, got {len(ids)}"
    assert ids[0] == "scored_0001" and ids[-1] == "scored_1000"

    for mode in ("round_robin", "contiguous"):
        shards = partition_ids(ids, 7, mode=mode)
        assert len(shards) == 7
        flat = [x for s in shards for x in s]
        assert len(flat) == 1000
        assert set(flat) == set(ids)
        sizes = [len(s) for s in shards]
        assert max(sizes) - min(sizes) <= 1


def test_staging_blocks_data_and_packages_clean_file():
    try:
        collect_bundle_files(["data"])
        raise AssertionError("collect_bundle_files(['data']) should have failed")
    except ValueError:
        pass

    with tempfile.TemporaryDirectory() as td:
        info = build_staged_dataset(
            slug="santa-2026-test-bundle",
            title="Santa 2026 Test Bundle",
            username="cataluna84",
            includes=["kaggle_ops/smoke_batch_probe.cpp"],
            stage_dir=Path(td),
        )
        assert info["file_count"] == 1
        meta = json.loads((Path(td) / "dataset-metadata.json").read_text())
        assert meta["id"] == "cataluna84/santa-2026-test-bundle"
        manifest = json.loads((Path(td) / "bundle_manifest.json").read_text())
        assert manifest["file_count"] == 1
        assert manifest["files"][0]["path"] == "kaggle_ops/smoke_batch_probe.cpp"


def test_worker_script_renders_valid_python():
    src = render_worker_script({
        "batch_id": "test_batch",
        "shard_index": 0,
        "num_shards": 2,
        "split": "scored",
        "puzzle_ids": ["scored_0001", "scored_0003"],
        "mode": "cpu",
        "threads": 4,
        "time_budget_sec": 60,
        "build_timeout_sec": 60,
        "competition_slug": "santa-2026",
        "dataset_ref": "cataluna84/santa-2026-solver-bundle",
        "build_cmd": "echo build",
        "run_cmd": "echo run {shard_spec}",
    })
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "worker.py"
        p.write_text(src, encoding="utf-8")
        py_compile.compile(str(p), doraise=True)


def test_dev40_and_program_merging():
    from kaggle_ops.run_batch import merge_pulled_programs, resolve_puzzle_ids

    dev40 = WORKSPACE_ROOT / "benchmarks" / "dev40.json"
    if dev40.is_file():
        scored = resolve_puzzle_ids("scored", None, str(dev40))
        practice = resolve_puzzle_ids("practice", None, str(dev40))
        both = resolve_puzzle_ids("all", None, str(dev40))
        assert len(scored) == 32, f"Expected 32 scored in dev40, got {len(scored)}"
        assert len(practice) == 8, f"Expected 8 practice in dev40, got {len(practice)}"
        assert len(both) == 40, f"Expected 40 total in dev40, got {len(both)}"

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        (root / "worker_00").mkdir()
        (root / "worker_01").mkdir()
        (root / "worker_00" / "shard_00_summary.json").write_text('{"status": "ok"}')
        (root / "worker_00" / "programs.json").write_text(json.dumps({
            "scored_0001": [["+", 0, 0, 1], ["+", 1, 0, 2]],
            "scored_0002": [["+", 0, 0, 1]],
        }))
        (root / "worker_01" / "scored_0001.json").write_text(json.dumps({
            "id": "scored_0001",
            "program": [["+", 0, 0, 1]],
        }))
        merged_path = root / "merged_programs.json"
        info = merge_pulled_programs(root, merged_path)
        assert info["program_count"] == 2
        merged = json.loads(merged_path.read_text())
        assert len(merged["scored_0001"]) == 1, "Expected shortest program to win merge"
        assert len(merged["scored_0002"]) == 1


def main():
    test_forbidden_paths()
    test_private_enforcement()
    test_slugify_consistency()
    test_partition_scored_ids()
    test_staging_blocks_data_and_packages_clean_file()
    test_worker_script_renders_valid_python()
    test_dev40_and_program_merging()
    print("ALL_KAGGLE_OPS_UNIT_TESTS_PASSED")


if __name__ == "__main__":
    main()
