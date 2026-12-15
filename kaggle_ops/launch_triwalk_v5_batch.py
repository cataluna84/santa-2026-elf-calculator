#!/usr/bin/env python3
"""Prepare Triwalk v5 snapshot (with multi-solver memetic pool CSVs), push PRIVATE Kaggle dataset,
and launch Wave 1 (<=5 concurrent CPU workers)."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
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

csv.field_size_limit(16 * 1024 * 1024)

DATASET_SLUG = "santa-2026-triwalk-v5"
DATASET_TITLE = "Santa 2026 Triwalk v5 Bundle"
BATCH_ID = "triwalk_v5_60s_scored"
SNAP_DIR = WORKSPACE_ROOT / "kaggle_ops/staging/triwalk_v5_snapshot"
SHARDS_FILE = WORKSPACE_ROOT / "kaggle_ops/staging/triwalk_v1_shards/stratified_10_shards.json"
WARMSTART_SRC = WORKSPACE_ROOT / "submissions/cleanroom_wave8_current.csv"

POOL_DIRECT_SRCS = [
    ("smm742_v5_cold.csv", WORKSPACE_ROOT / "runs/struct_v5/smm742_v5_cold.csv", 742),
    ("mixed232_v5_warm.csv", WORKSPACE_ROOT / "runs/struct_v5/mixed232_v5_warm.csv", 232),
    ("sm510_v4_cold.csv", WORKSPACE_ROOT / "runs/struct_v4/sm510_v4_cold.csv", 510),
]
BMITM_SHARD_SRCS = [
    WORKSPACE_ROOT / "runs/bilinear_mitm/shard0_237_bmitm_25s_final.csv",
    WORKSPACE_ROOT / "runs/bilinear_mitm/shard1_237_bmitm_25s_final.csv",
]
BMITM_MERGED_NAME = "bmitm_v1_474.csv"
BMITM_EXPECTED_ROWS = 474

TRIWALK_RUNNER_SRC = '''#!/usr/bin/env python3
"""Safe monotone Kaggle worker wrapper for clean-room Triwalk v5 (60s/puzzle, seed 5027+shard, multi-solver pool)."""

import csv
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

csv.field_size_limit(16 * 1024 * 1024)


def load_csv_map(csv_path: Path) -> dict:
    out = {}
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        header = next(reader, None)
        if not header:
            return out
        for row in reader:
            if len(row) >= 2 and row[0].strip():
                out[row[0].strip()] = row[1].strip()
    return out


def program_len(prog_json_str: str) -> int:
    try:
        arr = json.loads(prog_json_str)
        if isinstance(arr, list):
            return len(arr)
    except Exception:
        pass
    return 10**9


def main() -> int:
    t0 = time.perf_counter()
    if len(sys.argv) < 2:
        print("Usage: triwalk_worker_runner.py <shard_spec.json>", file=sys.stderr)
        return 2

    spec_path = Path(sys.argv[1])
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    shard_idx = int(spec["shard_index"])
    puzzle_ids = list(spec["puzzle_ids"])
    puzzles_csv = Path(spec["puzzles_csv"])
    work_dir = Path(spec["work_dir"])
    output_dir = Path(spec["output_dir"])
    threads = int(spec.get("threads", 4))
    outer_budget = int(spec.get("time_budget_sec", 7200))
    solver_timeout = max(300, outer_budget - 180)
    seed = 5027 + shard_idx

    warmstart_csv = work_dir / "warmstart" / "cleanroom_wave8_current.csv"
    if not warmstart_csv.is_file():
        raise FileNotFoundError(f"Missing warm-start CSV: {warmstart_csv}")

    pool_names = [
        "smm742_v5_cold.csv",
        "mixed232_v5_warm.csv",
        "sm510_v4_cold.csv",
        "bmitm_v1_474.csv",
    ]
    pool_paths = []
    for pname in pool_names:
        pp = work_dir / "pools" / pname
        if not pp.is_file():
            raise FileNotFoundError(f"Missing memetic pool CSV: {pp}")
        pool_paths.append(str(pp))
    pool_csvs_arg = ",".join(pool_paths)

    ids_file = work_dir / f"shard_{shard_idx:02d}_ids.txt"
    ids_file.write_text("\\n".join(puzzle_ids) + "\\n", encoding="utf-8")

    raw_out_dir = work_dir / f"raw_out_{shard_idx:02d}"
    raw_out_dir.mkdir(parents=True, exist_ok=True)
    raw_csv = work_dir / f"raw_shard_{shard_idx:02d}.csv"

    triwalk_bin = work_dir / "triwalk_cli"
    cmd = [
        str(triwalk_bin),
        "--puzzles", str(puzzles_csv),
        "--init", str(warmstart_csv),
        "--pool-csvs", pool_csvs_arg,
        "--ids", str(ids_file),
        "--seconds-per-puzzle", "60",
        "--threads", str(threads),
        "--seed", str(seed),
        "--out-dir", str(raw_out_dir),
        "--out-csv", str(raw_csv),
    ]

    print(
        f"[runner] Launching Triwalk v5 shard {shard_idx:02d} "
        f"({len(puzzle_ids)} puzzles, 60s/p, threads={threads}, seed={seed}, pools={len(pool_paths)})",
        flush=True,
    )
    timed_out = False
    proc = subprocess.Popen(
        cmd,
        cwd=str(work_dir),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        stdout, stderr = proc.communicate(timeout=solver_timeout)
        rc = proc.returncode
    except subprocess.TimeoutExpired:
        timed_out = True
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            stdout, stderr = proc.communicate(timeout=25)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            stdout, stderr = proc.communicate()
        rc = proc.returncode if proc.returncode is not None else -15

    # Copy triwalk summary.json and raw shard CSV if present
    tw_summary_src = raw_out_dir / "summary.json"
    tw_summary = None
    if tw_summary_src.is_file():
        shutil.copy2(tw_summary_src, output_dir / f"shard_{shard_idx:02d}_triwalk_summary.json")
        try:
            tw_summary = json.loads(tw_summary_src.read_text(encoding="utf-8"))
        except Exception:
            tw_summary = None

    if raw_csv.is_file():
        shutil.copy2(raw_csv, output_dir / f"shard_{shard_idx:02d}_raw.csv")

    # Monotone merge: warm-start baseline vs triwalk CSV + per-puzzle JSONs (never regress!)
    warm_map = load_csv_map(warmstart_csv)
    cand_map = load_csv_map(raw_csv) if raw_csv.is_file() else {}

    # Harvest per-puzzle JSONs from raw_out_dir (also recovers partial work if soft timeout hit)
    for pid in puzzle_ids:
        jp = raw_out_dir / f"{pid}.json"
        if jp.is_file():
            try:
                obj = json.loads(jp.read_text(encoding="utf-8"))
                prog = obj.get("program")
                if isinstance(prog, list) and obj.get("valid", True):
                    prog_str = json.dumps(prog, separators=(",", ":"))
                    if pid not in cand_map or len(prog) < program_len(cand_map[pid]):
                        cand_map[pid] = prog_str
            except Exception:
                pass

    final_rows = []
    init_total = 0
    best_total = 0
    improved_cnt = 0
    fallback_cnt = 0
    regressed_blocked_cnt = 0

    for pid in puzzle_ids:
        w_prog = warm_map[pid]
        w_len = program_len(w_prog)
        init_total += w_len

        c_prog = cand_map.get(pid)
        c_len = program_len(c_prog) if c_prog is not None else 10**9

        if c_prog is not None and c_len <= w_len and c_len <= 4096 and len(c_prog.encode("utf-8")) <= 131072:
            chosen = c_prog
            chosen_len = c_len
            if c_len < w_len:
                improved_cnt += 1
        else:
            chosen = w_prog
            chosen_len = w_len
            fallback_cnt += 1
            if c_prog is not None and c_len > w_len:
                regressed_blocked_cnt += 1

        best_total += chosen_len
        final_rows.append((pid, chosen))

    out_csv = output_dir / f"shard_{shard_idx:02d}.csv"
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\\n")
        writer.writerow(["id", "program"])
        writer.writerows(final_rows)

    stats = {
        "shard_index": shard_idx,
        "seed": seed,
        "puzzle_count": len(puzzle_ids),
        "triwalk_rc": rc,
        "triwalk_timed_out": timed_out,
        "init_total_ops": init_total,
        "best_total_ops": best_total,
        "delta_ops": best_total - init_total,
        "improved_puzzles": improved_cnt,
        "fallback_puzzles": fallback_cnt,
        "regressed_blocked": regressed_blocked_cnt,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "out_csv": str(out_csv),
        "pool_files": pool_names,
        "triwalk_summary": tw_summary,
        "stdout_tail": stdout[-4000:] if stdout else "",
        "stderr_tail": stderr[-2000:] if stderr else "",
    }
    stats_path = output_dir / f"shard_{shard_idx:02d}_stats.json"
    stats_path.write_text(json.dumps(stats, indent=2) + "\\n", encoding="utf-8")

    print(
        f"[runner] shard={shard_idx:02d} seed={seed} n={len(puzzle_ids)} init={init_total} best={best_total} "
        f"delta={best_total - init_total} improved={improved_cnt} fallback={fallback_cnt} "
        f"rc={rc} timed_out={timed_out} elapsed={stats['elapsed_sec']}s",
        flush=True,
    )
    return 0 if (rc == 0 and not timed_out) else 1


if __name__ == "__main__":
    raise SystemExit(main())
'''


def _normalize_copy_csv(src: Path, dst: Path, expected_rows: int) -> int:
    if not src.is_file():
        raise FileNotFoundError(f"Missing required CSV: {src}")
    rows = []
    seen = set()
    with src.open("r", encoding="utf-8", newline="") as f:
        r = csv.reader(f)
        hdr = next(r, None)
        if hdr != ["id", "program"]:
            raise ValueError(f"Unexpected header in {src}: {hdr}")
        for row in r:
            if len(row) >= 2 and row[0].strip():
                pid = row[0].strip()
                if pid in seen:
                    continue
                seen.add(pid)
                rows.append((pid, row[1].strip()))
    if len(rows) != expected_rows:
        raise ValueError(f"Row count mismatch in {src}: got {len(rows)}, expected {expected_rows}")
    with dst.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["id", "program"])
        w.writerows(rows)
    return len(rows)


def _merge_bmitm_csvs(srcs: list[Path], dst: Path, expected_rows: int) -> int:
    rows = []
    seen = set()
    for src in srcs:
        if not src.is_file():
            raise FileNotFoundError(f"Missing required Bilinear-MITM shard CSV: {src}")
        with src.open("r", encoding="utf-8", newline="") as f:
            r = csv.reader(f)
            hdr = next(r, None)
            if hdr != ["id", "program"]:
                raise ValueError(f"Unexpected header in {src}: {hdr}")
            for row in r:
                if len(row) >= 2 and row[0].strip():
                    pid = row[0].strip()
                    if pid in seen:
                        raise ValueError(f"Duplicate puzzle ID across Bilinear-MITM shards: {pid}")
                    seen.add(pid)
                    rows.append((pid, row[1].strip()))
    if len(rows) != expected_rows:
        raise ValueError(f"Merged Bilinear-MITM row count mismatch: got {len(rows)}, expected {expected_rows}")
    with dst.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["id", "program"])
        w.writerows(rows)
    return len(rows)


def prepare_snapshot() -> None:
    if SNAP_DIR.exists():
        shutil.rmtree(SNAP_DIR)
    (SNAP_DIR / "cpp" / "include").mkdir(parents=True, exist_ok=True)
    (SNAP_DIR / "cpp" / "scheduler").mkdir(parents=True, exist_ok=True)
    (SNAP_DIR / "cpp" / "triwalk").mkdir(parents=True, exist_ok=True)
    (SNAP_DIR / "warmstart").mkdir(parents=True, exist_ok=True)
    (SNAP_DIR / "pools").mkdir(parents=True, exist_ok=True)

    # Copy exact clean-room C++20 sources required to build Triwalk v5
    shutil.copy2(WORKSPACE_ROOT / "cpp/include/verifier.hpp", SNAP_DIR / "cpp/include/verifier.hpp")
    shutil.copy2(WORKSPACE_ROOT / "cpp/scheduler/reg_sched.hpp", SNAP_DIR / "cpp/scheduler/reg_sched.hpp")
    shutil.copy2(WORKSPACE_ROOT / "cpp/scheduler/Makefile", SNAP_DIR / "cpp/scheduler/Makefile")

    triwalk_src = WORKSPACE_ROOT / "cpp/triwalk"
    for fname in (
        "Makefile",
        "io.hpp",
        "value_set.hpp",
        "factor_collapse.hpp",
        "cross_merge.hpp",
        "rebuilder.hpp",
        "hub_insert.hpp",
        "memetic_cross.hpp",
        "seeder.hpp",
        "engine.hpp",
        "triwalk_cli.cpp",
    ):
        src = triwalk_src / fname
        if not src.is_file():
            raise FileNotFoundError(f"Missing required Triwalk v5 source: {src}")
        shutil.copy2(src, SNAP_DIR / "cpp/triwalk" / fname)

    if not WARMSTART_SRC.is_file():
        raise FileNotFoundError(f"Missing warm-start CSV: {WARMSTART_SRC}")
    _normalize_copy_csv(WARMSTART_SRC, SNAP_DIR / "warmstart/cleanroom_wave8_current.csv", 1000)

    total_pool_rows = 0
    for dst_name, src_path, exp_rows in POOL_DIRECT_SRCS:
        total_pool_rows += _normalize_copy_csv(src_path, SNAP_DIR / "pools" / dst_name, exp_rows)
    total_pool_rows += _merge_bmitm_csvs(BMITM_SHARD_SRCS, SNAP_DIR / "pools" / BMITM_MERGED_NAME, BMITM_EXPECTED_ROWS)
    print(f"[SNAP] Staged Triwalk v5 + warm-start (1000) + 4 memetic pool CSVs ({total_pool_rows} parent basins)", flush=True)

    runner_path = SNAP_DIR / "triwalk_worker_runner.py"
    runner_path.write_text(TRIWALK_RUNNER_SRC, encoding="utf-8")
    runner_path.chmod(0o755)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-package", action="store_true")
    parser.add_argument("--package-only", action="store_true")
    parser.add_argument(
        "--shards",
        default="0,1,2,3,4",
        help="Comma-separated shard indices to push immediately (default: 0,1,2,3,4 for <=5 cap; remaining deferred for monitor)",
    )
    args = parser.parse_args()

    username = get_username()
    dataset_ref = f"{username}/{DATASET_SLUG}"

    pkg_info = None
    if not args.skip_package:
        prepare_snapshot()
        staged = build_staged_dataset(
            slug=DATASET_SLUG,
            title=DATASET_TITLE,
            username=username,
            includes=["cpp", "warmstart", "pools", "triwalk_worker_runner.py"],
            workspace_root=SNAP_DIR,
        )
        print(
            f"[PKG] staged {staged['file_count']} files, {staged['tar_bytes']} bytes, "
            f"sha256={staged['tar_sha256'][:16]}...",
            flush=True,
        )
        pushed = push_private_dataset(
            stage_dir=Path(str(staged["stage_dir"])),
            dataset_ref=dataset_ref,
            version_notes="Frozen clean-room Triwalk v5 (Moves 10-13 + 1958-basin multi-solver pool) + Wave 8 warm-start (146,276 ops)",
            wait_ready=True,
            wait_timeout=180,
        )
        if not pushed.get("is_private"):
            raise RuntimeError(f"PRIVACY VIOLATION: dataset {dataset_ref} is not private!")
        print(
            f"[PKG] pushed {dataset_ref} v{pushed['version_number']} private={pushed['is_private']} "
            f"status={pushed['status']} upload={pushed['upload_sec']}s wait={pushed['ready_wait_sec']}s",
            flush=True,
        )
        pkg_info = {"staged": staged, "pushed": pushed}

    if args.package_only:
        return 0

    shards = json.loads(SHARDS_FILE.read_text(encoding="utf-8"))
    push_now_indices = {int(x) for x in args.shards.split(",") if x.strip()}
    if len(push_now_indices) > 5:
        raise ValueError(f"Refusing to push >5 shards at once (requested {sorted(push_now_indices)})")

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
            "base_seed": 5027,
            "seconds_per_puzzle": 60,
            "output_dir": str(batch_out_dir),
            "package": pkg_info,
            "workers": [],
        }
        workers_by_idx = {}

    if pkg_info:
        manifest["package"] = pkg_info

    import kaggle

    build_cmd = (
        "g++ -O3 -std=c++20 -march=native -fopenmp -pthread -Wall -Wextra -Wpedantic "
        "-I/tmp/santa_work/cpp/include -I/tmp/santa_work/cpp/scheduler "
        "/tmp/santa_work/cpp/triwalk/triwalk_cli.cpp -o /tmp/santa_work/triwalk_cli"
    )
    run_cmd = "python3 /tmp/santa_work/triwalk_worker_runner.py {shard_spec}"

    # Render ALL 10 worker directories (so monitor can push deferred shards 5..9 automatically)
    for shard in shards:
        si = int(shard["shard_index"])
        slug_tail = f"santa-2026-cpu-v5-worker-{si:02d}"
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

        prev = workers_by_idx.get(si, {})
        rec = {
            "shard_index": si,
            "seed": 5027 + si,
            "kernel_ref": kernel_ref,
            "worker_dir": str(worker_dir),
            "puzzle_count": len(shard["puzzle_ids"]),
            "total_targets": shard["total_targets"],
            "puzzle_ids": shard["puzzle_ids"],
            "pushed": bool(prev.get("pushed", False)),
            "completed": bool(prev.get("completed", False)),
            "failed": bool(prev.get("failed", False)),
            "push_error": prev.get("push_error"),
        }
        if prev.get("version_number"):
            rec["version_number"] = prev["version_number"]

        if si in push_now_indices and not rec["pushed"] and not rec["completed"]:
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
                rec["push_error"] = None
                rec["version_number"] = getattr(resp, "versionNumber", None) or server_meta["current_version_number"]
                rec["server_metadata"] = server_meta
                rec["pushed_at_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
                print(
                    f"[PUSH s{si:02d}] OK v{rec['version_number']} private={server_meta['is_private']} "
                    f"({push_sec}s, {rec['puzzle_count']} puzzles, seed={rec['seed']})",
                    flush=True,
                )

        workers_by_idx[si] = rec
        manifest["workers"] = [workers_by_idx[k] for k in sorted(workers_by_idx.keys())]
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    pushed_cnt = sum(1 for w in manifest["workers"] if w.get("pushed"))
    deferred = [w["shard_index"] for w in manifest["workers"] if not w.get("pushed") and not w.get("completed")]
    print(f"[LAUNCH DONE] pushed={pushed_cnt}/{len(shards)} deferred={deferred} manifest={manifest_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
