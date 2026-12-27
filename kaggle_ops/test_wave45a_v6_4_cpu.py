#!/usr/bin/env python3
"""Offline test wave45a v6 4 cpu recipe. See the RegBeam preparation report for prerequisites."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
import sys

sys.path.insert(0, str(WORKSPACE_ROOT))

from kaggle_ops.common import COMPETITION_SLUG, DEFAULT_GENERATED_DIR
from kaggle_ops.package_dataset import build_staged_dataset
from kaggle_ops.worker_template import render_worker_script

BATCH_ID = "wave45a_regbeam_v6_4_gate1"
DATASET_SLUG = Path(__file__).stem.replace("_", "-")
DATASET_TITLE = "Santa 2026 Wave45A RegBeam v6.4 Gate1 CPU"

RUN_DIR = WORKSPACE_ROOT / "runs" / BATCH_ID

BUILD_CMD = "make -C cuda/regbeam_v6_4_gpu clean && make -C cuda/regbeam_v6_4_gpu host_test"
RUN_CMD = "cd cuda/regbeam_v6_4_gpu && ./test_regbeam_v6_4_host"
TEST_PASS_MARKER = "ALL REGBEAM_V6_4_GPU TESTS PASSED"


def build_stage(username: str) -> Dict[str, Any]:
    RUN_DIR.mkdir(parents=True, exist_ok=True)

    bundle_info = build_staged_dataset(
        slug=DATASET_SLUG,
        title=DATASET_TITLE,
        username=username,
        includes=[
            "cuda/regbeam_v6_4_gpu",
            "cpp/include/verifier.hpp",
            "cpp/scheduler/reg_sched.hpp",
        ],
        extra_files=[],
        workspace_root=WORKSPACE_ROOT,
    )

    gen_dir = DEFAULT_GENERATED_DIR / BATCH_ID
    gen_dir.mkdir(parents=True, exist_ok=True)
    kdir = gen_dir / "shard_00"
    kdir.mkdir(parents=True, exist_ok=True)

    worker_cfg = {
        "batch_id": BATCH_ID,
        "shard_index": 0,
        "num_shards": 1,
        "split": "scored",
        "puzzle_ids": [],
        "mode": "cpu",
        "threads": 4,
        "time_budget_sec": 900,
        "build_timeout_sec": 900,
        "competition_slug": COMPETITION_SLUG,
        "dataset_ref": f"{username}/{DATASET_SLUG}",
        "build_cmd": BUILD_CMD,
        "run_cmd": RUN_CMD,
    }
    code_file = "worker_00.py"
    (kdir / code_file).write_text(render_worker_script(worker_cfg), encoding="utf-8")

    return bundle_info


def analyze_gate() -> None:
    out_root = RUN_DIR / "outputs"
    summary_path = out_root / "shard_00" / "shard_00_summary.json"
    if not summary_path.is_file():
        raise RuntimeError(f"Missing shard_00_summary.json in kernel output ({summary_path})")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))

    build = summary.get("build") or {}
    run = summary.get("run") or {}
    build_rc = int(build.get("returncode", -1))
    run_rc = int(run.get("returncode", -1))
    build_err = (build.get("stderr_tail") or "")
    build_out = (build.get("stdout_tail") or "")
    run_out = (run.get("stdout_tail") or "")
    run_err = (run.get("stderr_tail") or "")

    warnings = [ln for ln in (build_err + build_out).splitlines() if "warning" in ln.lower()]

    print("=== WAVE 45A GATE-1 (CPU) RESULT ===", flush=True)
    print(f"status={summary.get('status')} build_rc={build_rc} run_rc={run_rc} "
          f"build_sec={build.get('elapsed_sec')} run_sec={run.get('elapsed_sec')} "
          f"warning_lines={len(warnings)}", flush=True)
    print("--- unit test stdout (tail) ---", flush=True)
    print(run_out, flush=True)
    if run_err.strip():
        print("--- unit test stderr (tail) ---", flush=True)
        print(run_err, flush=True)

    gate_ok = (
        build_rc == 0
        and not build.get("timed_out")
        and run_rc == 0
        and not run.get("timed_out")
        and TEST_PASS_MARKER in run_out
        and not warnings
    )
    result = {
        "gate": "wave45a_regbeam_v6_4_gate1_cpu",
        "passed": gate_ok,
        "build_rc": build_rc,
        "run_rc": run_rc,
        "build_sec": build.get("elapsed_sec"),
        "run_sec": run.get("elapsed_sec"),
        "warnings": warnings,
        "test_pass_marker_seen": TEST_PASS_MARKER in run_out,
        "summary": summary,
    }
    (RUN_DIR / "gate1_result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    if not gate_ok:
        raise SystemExit(f"[GATE 1 FAIL] build_rc={build_rc} run_rc={run_rc} warnings={len(warnings)}")
    print(f"[GATE 1 PASS] 0-warning host build + all host unit tests passed "
          f"(build {build.get('elapsed_sec')}s, tests {run.get('elapsed_sec')}s)", flush=True)
