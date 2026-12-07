"""Parameterized Kaggle private worker script generator for Santa 2026 shards."""

from __future__ import annotations

import json
from typing import Any, Dict

WORKER_SCRIPT_TEMPLATE = '''#!/usr/bin/env python3
"""Auto-generated private Kaggle worker for Santa 2026 shard execution."""

import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import tarfile
import time
from pathlib import Path

WORKER_CONFIG = __WORKER_CONFIG_JSON__


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def find_competition_dir(comp_slug: str) -> Path:
    candidates = [
        Path(f"/kaggle/input/competitions/{comp_slug}"),
        Path(f"/kaggle/input/{comp_slug}"),
    ]
    for p in candidates:
        if p.is_dir():
            return p
    raise FileNotFoundError(
        f"Competition dir for '{comp_slug}' not found in {[str(c) for c in candidates]}"
    )


def find_dataset_dir(dataset_ref: str) -> Path:
    owner, slug = dataset_ref.split("/", 1)
    candidates = [
        Path(f"/kaggle/input/datasets/{owner}/{slug}"),
        Path(f"/kaggle/input/{slug}"),
        Path(f"/kaggle/input/{owner}/{slug}"),
    ]
    for p in candidates:
        if p.is_dir():
            return p
    # Fallback: scan under /kaggle/input for bundle_manifest.json or solver_bundle archive
    root = Path("/kaggle/input")
    if root.is_dir():
        for name in ("bundle_manifest.json", "solver_bundle.bundle", "solver_bundle.tar.gz"):
            for match in root.rglob(name):
                return match.parent
    raise FileNotFoundError(
        f"Dataset dir for '{dataset_ref}' not found under /kaggle/input"
    )


def detect_gpu_count() -> int:
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        if proc.returncode == 0:
            lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
            return len(lines)
    except Exception:
        pass
    return 0


def run_shell(cmd: str, cwd: Path, timeout_sec: int, env: dict) -> dict:
    t0 = time.perf_counter()
    timed_out = False
    proc = subprocess.Popen(
        cmd,
        shell=True,
        cwd=str(cwd),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        stdout, stderr = proc.communicate(timeout=timeout_sec)
        rc = proc.returncode
    except subprocess.TimeoutExpired:
        timed_out = True
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            stdout, stderr = proc.communicate(timeout=15)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            stdout, stderr = proc.communicate()
        rc = proc.returncode if proc.returncode is not None else -15
    elapsed = round(time.perf_counter() - t0, 4)
    # Cap logged stdout/stderr to avoid massive JSON blobs
    return {
        "cmd": cmd,
        "returncode": rc,
        "timed_out": timed_out,
        "elapsed_sec": elapsed,
        "stdout_tail": stdout[-8000:] if stdout else "",
        "stderr_tail": stderr[-8000:] if stderr else "",
    }


def extract_bundle(dataset_dir: Path, work_dir: Path) -> dict:
    manifest_path = dataset_dir / "bundle_manifest.json"
    archive_candidates = [
        dataset_dir / "solver_bundle.bundle",
        dataset_dir / "solver_bundle.tar.gz",
    ]
    tar_path = next((p for p in archive_candidates if p.is_file()), None)
    unpacked_dir = dataset_dir / "solver_bundle"

    info = {
        "dataset_dir": str(dataset_dir),
        "archive_path": str(tar_path) if tar_path else None,
        "unpacked_dir_exists": unpacked_dir.is_dir(),
        "manifest_exists": manifest_path.is_file(),
        "extracted_files": 0,
    }

    if work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else None
    if manifest:
        info["manifest_file_count"] = manifest.get("file_count")

    if tar_path is not None:
        tar_sha = sha256_file(tar_path)
        info["tar_sha256"] = tar_sha
        if manifest and manifest.get("bundle_tar_sha256") and manifest["bundle_tar_sha256"] != tar_sha:
            raise RuntimeError(
                f"Bundle SHA256 mismatch: expected {manifest['bundle_tar_sha256']}, got {tar_sha}"
            )
        with tarfile.open(tar_path, "r:gz") as tf:
            members = tf.getmembers()
            for m in members:
                if m.name.startswith("/") or ".." in Path(m.name).parts:
                    raise RuntimeError(f"Unsafe tar member path: {m.name}")
            tf.extractall(path=work_dir)
            info["extracted_files"] = len(members)
    elif unpacked_dir.is_dir():
        shutil.copytree(unpacked_dir, work_dir, dirs_exist_ok=True)
        copied = [p for p in work_dir.rglob("*") if p.is_file()]
        info["extracted_files"] = len(copied)
        if manifest and isinstance(manifest.get("files"), list):
            for rec in manifest["files"]:
                fp = work_dir / rec["path"]
                if not fp.is_file():
                    raise FileNotFoundError(f"Missing unpacked bundle file: {fp}")
                got = sha256_file(fp)
                if got != rec["sha256"]:
                    raise RuntimeError(f"SHA256 mismatch on {rec['path']}: expected {rec['sha256']}, got {got}")
    else:
        entries = sorted(p.name for p in dataset_dir.iterdir()) if dataset_dir.is_dir() else []
        raise FileNotFoundError(
            f"No solver_bundle.bundle, solver_bundle.tar.gz, or solver_bundle/ dir in {dataset_dir} (entries={entries})"
        )
    return info


def main() -> int:
    t0 = time.perf_counter()
    cfg = WORKER_CONFIG
    comp_dir = find_competition_dir(cfg["competition_slug"])
    puzzles_csv = comp_dir / "puzzles.csv"
    practice_csv = comp_dir / "practice_puzzles.csv"

    work_dir = Path("/tmp/santa_work")
    work_dir.mkdir(parents=True, exist_ok=True)
    # Write flat files directly under /kaggle/working so `kaggle kernels output` fetches everything reliably.
    output_dir = Path("/kaggle/working")
    output_dir.mkdir(parents=True, exist_ok=True)

    bundle_info = None
    dataset_dir_str = None
    if cfg.get("dataset_ref"):
        ds_dir = find_dataset_dir(cfg["dataset_ref"])
        dataset_dir_str = str(ds_dir)
        bundle_info = extract_bundle(ds_dir, work_dir)

    gpu_count = detect_gpu_count() if cfg.get("mode") == "gpu" else 0
    threads = int(cfg.get("threads") or os.cpu_count() or 1)

    shard_spec = {
        "batch_id": cfg["batch_id"],
        "shard_index": cfg["shard_index"],
        "num_shards": cfg["num_shards"],
        "split": cfg["split"],
        "puzzle_ids": cfg["puzzle_ids"],
        "mode": cfg["mode"],
        "threads": threads,
        "gpu_count": gpu_count,
        "time_budget_sec": cfg["time_budget_sec"],
        "competition_dir": str(comp_dir),
        "puzzles_csv": str(puzzles_csv),
        "practice_csv": str(practice_csv),
        "dataset_dir": dataset_dir_str,
        "work_dir": str(work_dir),
        "output_dir": str(output_dir),
    }
    shard_spec_path = work_dir / "shard_spec.json"
    shard_spec_path.write_text(json.dumps(shard_spec, indent=2) + "\\n", encoding="utf-8")

    fmt_vars = {
        "shard_spec": str(shard_spec_path),
        "puzzles_csv": str(puzzles_csv),
        "practice_csv": str(practice_csv),
        "competition_dir": str(comp_dir),
        "work_dir": str(work_dir),
        "output_dir": str(output_dir),
        "shard_index": str(cfg["shard_index"]),
        "num_shards": str(cfg["num_shards"]),
        "threads": str(threads),
        "gpu_count": str(gpu_count),
        "time_budget_sec": str(cfg["time_budget_sec"]),
        "batch_id": str(cfg["batch_id"]),
    }

    env = os.environ.copy()
    env.update({
        "SANTA_BATCH_ID": str(cfg["batch_id"]),
        "SANTA_SHARD_INDEX": str(cfg["shard_index"]),
        "SANTA_NUM_SHARDS": str(cfg["num_shards"]),
        "SANTA_SHARD_SPEC": str(shard_spec_path),
        "SANTA_PUZZLES_CSV": str(puzzles_csv),
        "SANTA_PRACTICE_CSV": str(practice_csv),
        "SANTA_OUTPUT_DIR": str(output_dir),
        "SANTA_WORK_DIR": str(work_dir),
        "SANTA_THREADS": str(threads),
        "SANTA_TIME_BUDGET_SEC": str(cfg["time_budget_sec"]),
        "OMP_NUM_THREADS": str(threads),
    })

    build_result = None
    if cfg.get("build_cmd"):
        build_cmd = cfg["build_cmd"].format(**fmt_vars)
        build_result = run_shell(build_cmd, cwd=work_dir, timeout_sec=int(cfg.get("build_timeout_sec", 600)), env=env)
        if build_result["returncode"] != 0:
            summary = {
                "status": "build_failed",
                "batch_id": cfg["batch_id"],
                "shard_index": cfg["shard_index"],
                "num_shards": cfg["num_shards"],
                "bundle_info": bundle_info,
                "build": build_result,
                "total_sec": round(time.perf_counter() - t0, 4),
            }
            (output_dir / f"shard_{cfg['shard_index']:02d}_summary.json").write_text(
                json.dumps(summary, indent=2) + "\\n", encoding="utf-8"
            )
            print(json.dumps(summary, indent=2))
            return 1

    run_cmd = cfg["run_cmd"].format(**fmt_vars)
    run_result = run_shell(run_cmd, cwd=work_dir, timeout_sec=int(cfg["time_budget_sec"]), env=env)

    # Catalog produced files in /kaggle/working (excluding our own summary written last)
    summary_name = f"shard_{cfg['shard_index']:02d}_summary.json"
    produced_files = []
    for fpath in sorted(output_dir.rglob("*")):
        if not fpath.is_file():
            continue
        rel = fpath.relative_to(output_dir).as_posix()
        if rel == summary_name or rel.startswith("__notebook__"):
            continue
        produced_files.append({
            "rel_path": rel,
            "size_bytes": fpath.stat().st_size,
            "sha256": sha256_file(fpath),
        })

    summary = {
        "status": "ok" if run_result["returncode"] == 0 else ("timeout" if run_result["timed_out"] else "run_failed"),
        "batch_id": cfg["batch_id"],
        "shard_index": cfg["shard_index"],
        "num_shards": cfg["num_shards"],
        "puzzle_count": len(cfg["puzzle_ids"]),
        "mode": cfg["mode"],
        "logical_cores": os.cpu_count(),
        "threads": threads,
        "gpu_count": gpu_count,
        "competition_dir": str(comp_dir),
        "dataset_dir": dataset_dir_str,
        "bundle_info": bundle_info,
        "build": build_result,
        "run": run_result,
        "produced_files": produced_files,
        "total_sec": round(time.perf_counter() - t0, 4),
    }
    (output_dir / summary_name).write_text(json.dumps(summary, indent=2) + "\\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0 if run_result["returncode"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
'''


def render_worker_script(config: Dict[str, Any]) -> str:
    encoded = json.dumps(config, indent=2, sort_keys=True)
    return WORKER_SCRIPT_TEMPLATE.replace("__WORKER_CONFIG_JSON__", encoded)
