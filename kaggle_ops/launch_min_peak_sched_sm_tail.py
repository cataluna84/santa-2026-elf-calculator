#!/usr/bin/env python3
"""TASK-112: Build Wave 21 2xCPU min_peak_sched final completion cohort from frozen
submissions/cleanroom_wave8_current.csv (139,058 ops):
  - Tier 1 (4p): ALL TASK-110-evolved puzzles (scored_0484, scored_0351, scored_0843, scored_0154)
    unless already in TASK-111.
  - Tier 2a (~78p): ALL remaining unseen `shared` puzzles (excluding TASK-102/106/108/111).
  - Tier 2b (~122p): ALL remaining unseen `multiplicative` puzzles (excluding TASK-102/106/108/111).
Completes 100.0% (984/984) non-tiny scored puzzle coverage under cpp/min_peak_sched/!

Stage clean-room cpp/min_peak_sched/ + frozen init CSV into PRIVATE Kaggle dataset
cataluna84/santa-2026-min-peak-sched-sm-tail, and launch EXACTLY 2 strictly PRIVATE
Kaggle 4-core CPU shards:
  - cataluna84/santa-2026-cpu-worker-01 (shard 0)
  - cataluna84/santa-2026-cpu-worker-02 (shard 1)
Hard invariants: is_private=True, enable_gpu=False, enable_tpu=False,
enable_internet=False, 0.000h GPU quota, ZERO local compute.
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, List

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
from src.verifier import load_puzzles, verify_program

csv.field_size_limit(16 * 1024 * 1024)

DATASET_SLUG = "santa-2026-min-peak-sched-sm-tail"
DATASET_TITLE = "Santa 2026 Min Peak Sched Sm Tail"
BATCH_ID = "min_peak_sched_sm_tail"

WORKER_SLUGS = [
    "santa-2026-cpu-worker-01",
    "santa-2026-cpu-worker-02",
]

RUN_DIR = WORKSPACE_ROOT / "runs/kaggle_min_peak_sched_sm_tail"
COHORT_PATH = RUN_DIR / "cohort_tail.json"
INIT_CSV_PATH = RUN_DIR / "init_frozen_tail.csv"
SNAP_DIR = WORKSPACE_ROOT / "kaggle_ops/staging/min_peak_sched_sm_tail_snapshot"
GEN_DIR = DEFAULT_GENERATED_DIR / BATCH_ID

SOURCE_CSV = WORKSPACE_ROOT / "submissions/cleanroom_wave8_current.csv"
META_JSON = WORKSPACE_ROOT / "benchmarks/scored_metadata.json"

T102_COHORT_JSON = WORKSPACE_ROOT / "runs/kaggle_min_peak_sched90/cohort90.json"
T106_COHORT_JSON = WORKSPACE_ROOT / "runs/kaggle_min_peak_sched240/cohort240.json"
T108_COHORT_JSON = WORKSPACE_ROOT / "runs/kaggle_min_peak_sched_rest200/cohort200.json"
T111_COHORT_JSON = WORKSPACE_ROOT / "runs/kaggle_min_peak_sched_sm300/cohort300.json"

T110_EVOLVED_IDS = ["scored_0484", "scored_0351", "scored_0843", "scored_0154"]

SECONDS_PER_PUZZLE = 25
PURE_TOPO_FRAC = 0.62

WORKER_RUNNER_SRC = r'''#!/usr/bin/env python3
"""Remote Kaggle 4-core CPU worker for TASK-112 Min-Peak-Live Topological Scheduler (sm_tail)."""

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
        print("Usage: min_peak_sched_sm_tail_worker.py <shard_spec.json>", file=sys.stderr)
        return 2

    spec = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    shard_idx = int(spec["shard_index"])
    all_ids = list(spec["puzzle_ids"])
    work_dir = Path(spec["work_dir"])
    output_dir = Path(spec["output_dir"])
    threads = int(spec.get("threads", 4))
    puzzles_csv = find_puzzles_csv(spec.get("puzzles_csv"))
    init_csv = work_dir / "init_frozen_tail.csv"
    output_dir.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    src_dir = work_dir / "cpp/min_peak_sched"
    bin_path = work_dir / "min_peak_sched"
    asan_bin = work_dir / "test_min_peak_sched_asan"

    # =========================================================================
    # Stage 0: 0-warning compilation + ASan+UBSan unit tests (fail-fast!)
    # =========================================================================
    build_logs = []
    rel_cmd = [
        "g++", "-O3", "-std=c++20", "-march=native", "-pthread",
        "-Wall", "-Wextra", "-Wpedantic", "-Werror",
        "-o", str(bin_path), "main.cpp",
    ]
    rel_rc, _, rel_dt, rel_out, rel_err = run_cmd(rel_cmd, src_dir, env, 300)
    build_logs.append(f"$ {' '.join(rel_cmd)}\nrc={rel_rc} dt={rel_dt}s\n{rel_out}\n{rel_err}\n")

    asan_cmd = [
        "g++", "-O1", "-g", "-std=c++20", "-pthread",
        "-fsanitize=address,undefined", "-fno-omit-frame-pointer",
        "-Wall", "-Wextra", "-Wpedantic", "-Werror",
        "-o", str(asan_bin), "test_min_peak_sched.cpp",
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
    # Stage 1: Run Min-Peak-Live Topological DAG Scheduler (25s/puzzle, 4 threads)
    # =========================================================================
    out_csv = output_dir / f"sched_s{shard_idx}.csv"
    out_json = output_dir / f"sched_s{shard_idx}_stats.json"
    run_args = [
        str(bin_path),
        "--puzzles", str(puzzles_csv),
        "--init", str(init_csv),
        "--ids", ",".join(all_ids),
        "--seconds-tier1", "25",
        "--seconds-tier2", "25",
        "--pure-topo-frac", "0.62",
        "--threads", str(threads),
        "--seed", str(11201 + shard_idx),
        "--out-csv", str(out_csv),
        "--out-json", str(out_json),
    ]
    r_rc, r_to, r_dt, r_out, r_err = run_cmd(run_args, work_dir, env, 4500)
    (output_dir / f"sched_s{shard_idx}.log").write_text(
        f"$ {' '.join(run_args)}\nrc={r_rc} to={r_to} dt={r_dt}s\n{r_out}\n{r_err}\n",
        encoding="utf-8",
    )
    print(f"[Stage 1 Sched s{shard_idx}] rc={r_rc} to={r_to} dt={r_dt}s\n{r_out}", flush=True)
    if r_rc != 0 or r_to:
        print(r_err[-3000:], flush=True)
        raise RuntimeError(f"Min-peak sched failed: rc={r_rc} to={r_to}")

    stats = json.loads(out_json.read_text(encoding="utf-8"))
    rows = stats.get("results", [])
    init_ops = sum(int(r["init_ops"]) for r in rows)
    final_ops = sum(int(r["final_ops"]) for r in rows)
    pk_drop = sum(int(r["init_peak"]) - int(r["final_peak"]) for r in rows)
    freed_pk48 = sum(1 for r in rows if int(r["init_peak"]) == 48 and int(r["final_peak"]) < 48)
    summary = {
        "shard_index": shard_idx,
        "n_puzzles": len(rows),
        "puzzle_ids": all_ids,
        "build_rel_dt": rel_dt,
        "build_asan_dt": asan_dt,
        "asan_rc": t_rc,
        "asan_dt": t_dt,
        "sched_rc": r_rc,
        "sched_dt": r_dt,
        "init_ops": init_ops,
        "final_ops": final_ops,
        "delta_ops": final_ops - init_ops,
        "total_pk_drop": pk_drop,
        "freed_pk48": freed_pk48,
        "total_wall_sec": round(time.perf_counter() - t_total, 2),
    }
    (output_dir / f"min_peak_sched_sm_tail_s{shard_idx}_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"[DONE s{shard_idx}] ops={init_ops}->{final_ops}({final_ops - init_ops:+d}) "
        f"pk_drop={pk_drop} freed_pk48={freed_pk48} wall={summary['total_wall_sec']}s",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''


def load_csv_map(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    with path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            out[row["id"].strip()] = row["program"].strip()
    return out


def build_cohort_and_frozen_init() -> dict[str, Any]:
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    puzzles = load_puzzles(WORKSPACE_ROOT / "data/puzzles.csv")
    scored_meta = json.loads(META_JSON.read_text(encoding="utf-8"))["puzzles"]
    cur_map = load_csv_map(SOURCE_CSV)
    assert len(cur_map) == 1000, f"Expected 1000 rows in {SOURCE_CSV}, got {len(cur_map)}"

    # Strict exclusion set: ALL prior min_peak_sched cohorts (TASK-102, 106, 108, 111)
    t102_ids = {r["id"] for r in json.loads(T102_COHORT_JSON.read_text(encoding="utf-8"))["puzzles"]}
    t106_ids = {r["id"] for r in json.loads(T106_COHORT_JSON.read_text(encoding="utf-8"))["puzzles"]}
    t108_ids = {r["id"] for r in json.loads(T108_COHORT_JSON.read_text(encoding="utf-8"))["puzzles"]}
    t111_ids = {r["id"] for r in json.loads(T111_COHORT_JSON.read_text(encoding="utf-8"))["puzzles"]}
    prior_mps_ids = t102_ids | t106_ids | t108_ids | t111_ids

    all_info: dict[str, dict[str, Any]] = {}
    source_total_ops = 0
    source_pk48 = 0
    non_tiny_ids: set[str] = set()

    for pid, prog_js in cur_map.items():
        puz = puzzles[pid]
        vr = verify_program(puz, json.loads(prog_js), compute_diagnostics=True)
        assert vr.valid, f"Invalid current program for {pid}: {vr.error}"
        source_total_ops += vr.length
        if vr.peak_live_regs == 48:
            source_pk48 += 1
        fam = scored_meta[pid]["predicted_family"]
        if fam != "tiny":
            non_tiny_ids.add(pid)
        all_info[pid] = {
            "id": pid,
            "family": fam,
            "ceiling_band": scored_meta[pid]["ceiling_band"],
            "max_bits": max(t.bit_length() for t in puz.targets),
            "n_targets": len(puz.targets),
            "init_ops": vr.length,
            "init_peak": vr.peak_live_regs,
        }

    # Tier 1: ALL 4 TASK-110-evolved puzzles unless already in TASK-111
    tier1_rows: list[dict[str, Any]] = []
    for pid in T110_EVOLVED_IDS:
        if pid in t111_ids:
            continue
        row = dict(all_info[pid])
        assert row["family"] != "tiny", f"Unexpected tiny puzzle in T110 evolved: {pid}"
        row.update({
            "tier": "tier1_t110_evolved",
            "is_pk48": row["init_peak"] == 48,
            "budget_sec": SECONDS_PER_PUZZLE,
        })
        tier1_rows.append(row)
    tier1_rows.sort(key=lambda r: (-r["init_ops"], -r["init_peak"], r["id"]))
    tier1_ids = {r["id"] for r in tier1_rows}

    # Tier 2a: ALL remaining unseen `shared` puzzles
    tier2_shared: list[dict[str, Any]] = []
    for pid, info in all_info.items():
        if info["family"] != "shared":
            continue
        if pid in prior_mps_ids or pid in tier1_ids:
            continue
        row = dict(info)
        row.update({
            "tier": "tier2_unseen_shared",
            "is_pk48": row["init_peak"] == 48,
            "budget_sec": SECONDS_PER_PUZZLE,
        })
        tier2_shared.append(row)
    tier2_shared.sort(key=lambda r: (-r["init_ops"], -r["init_peak"], r["id"]))

    # Tier 2b: ALL remaining unseen `multiplicative` puzzles
    tier2_mult: list[dict[str, Any]] = []
    for pid, info in all_info.items():
        if info["family"] != "multiplicative":
            continue
        if pid in prior_mps_ids or pid in tier1_ids:
            continue
        row = dict(info)
        row.update({
            "tier": "tier2_unseen_multiplicative",
            "is_pk48": row["init_peak"] == 48,
            "budget_sec": SECONDS_PER_PUZZLE,
        })
        tier2_mult.append(row)
    tier2_mult.sort(key=lambda r: (-r["init_ops"], -r["init_peak"], r["id"]))

    selected = tier1_rows + tier2_shared + tier2_mult
    selected_ids = {r["id"] for r in selected}
    assert len(selected) == len(selected_ids), "Duplicate IDs in selection!"
    assert len(selected_ids & t111_ids) == 0, "Overlap with TASK-111!"
    tier2_ids = {r["id"] for r in tier2_shared} | {r["id"] for r in tier2_mult}
    assert len(tier2_ids & prior_mps_ids) == 0, "Tier 2 overlaps prior min_peak_sched!"
    assert all(r["family"] != "tiny" for r in selected), "Tiny puzzle leaked into selection!"

    cumulative_non_tiny = (prior_mps_ids | selected_ids) & non_tiny_ids
    assert len(cumulative_non_tiny) == len(non_tiny_ids) == 984, (
        f"Expected 984/984 non-tiny coverage, got {len(cumulative_non_tiny)}/{len(non_tiny_ids)}"
    )

    # Snake-balance each stratum independently across the 2 shards preserving family & ops balance
    n_shards = len(WORKER_SLUGS)
    shard_buckets: list[list[dict[str, Any]]] = [[] for _ in range(n_shards)]

    def snake_distribute(rows: list[dict[str, Any]], offset: int = 0) -> None:
        for idx, row in enumerate(rows):
            block = idx // n_shards
            pos = idx % n_shards
            s_idx = ((pos + offset) % n_shards) if (block % 2 == 0) else ((n_shards - 1 - pos + offset) % n_shards)
            shard_buckets[s_idx].append(row)

    snake_distribute(tier1_rows, offset=0)
    snake_distribute(tier2_shared, offset=0)
    snake_distribute(tier2_mult, offset=1)

    for s_idx, b in enumerate(shard_buckets):
        b.sort(key=lambda r: (
            0 if r["tier"] == "tier1_t110_evolved" else (1 if r["tier"] == "tier2_unseen_shared" else 2),
            -r["init_peak"],
            -r["init_ops"],
            r["id"],
        ))
        for r in b:
            r["shard_index"] = s_idx

    # Write frozen init CSV
    with INIT_CSV_PATH.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["id", "program"])
        for r in selected:
            w.writerow([r["id"], cur_map[r["id"]]])

    shard_stats = []
    for s_idx, b in enumerate(shard_buckets):
        shard_stats.append({
            "shard_index": s_idx,
            "worker_slug": WORKER_SLUGS[s_idx],
            "n_puzzles": len(b),
            "tier1_count": sum(1 for r in b if r["tier"] == "tier1_t110_evolved"),
            "tier2_shared_count": sum(1 for r in b if r["tier"] == "tier2_unseen_shared"),
            "tier2_mult_count": sum(1 for r in b if r["tier"] == "tier2_unseen_multiplicative"),
            "families": dict(Counter(r["family"] for r in b)),
            "init_ops": sum(r["init_ops"] for r in b),
            "init_peak_sum": sum(r["init_peak"] for r in b),
            "init_peak_max": max(r["init_peak"] for r in b),
            "expected_budget_sec": sum(r["budget_sec"] for r in b),
        })

    cohort = {
        "source_csv": str(SOURCE_CSV.relative_to(WORKSPACE_ROOT)),
        "source_total_ops": source_total_ops,
        "source_pk48_count": source_pk48,
        "excluded_t102_count": len(t102_ids),
        "excluded_t106_count": len(t106_ids),
        "excluded_t108_count": len(t108_ids),
        "excluded_t111_count": len(t111_ids),
        "prior_mps_union_count": len(prior_mps_ids),
        "overlap_with_t111": 0,
        "tier2_overlap_with_prior_mps": 0,
        "total_non_tiny_scored": len(non_tiny_ids),
        "prior_non_tiny_covered": len(prior_mps_ids & non_tiny_ids),
        "new_unseen_non_tiny_count": len(tier2_ids),
        "cumulative_non_tiny_covered": len(cumulative_non_tiny),
        "n_puzzles": len(selected),
        "tier1_t110_count": len(tier1_rows),
        "tier1_t110_ids": [r["id"] for r in tier1_rows],
        "tier2_shared_count": len(tier2_shared),
        "tier2_mult_count": len(tier2_mult),
        "seconds_per_puzzle": SECONDS_PER_PUZZLE,
        "pure_topo_frac": PURE_TOPO_FRAC,
        "init_ops_total": sum(r["init_ops"] for r in selected),
        "init_ops_tier1": sum(r["init_ops"] for r in tier1_rows),
        "init_ops_tier2_shared": sum(r["init_ops"] for r in tier2_shared),
        "init_ops_tier2_mult": sum(r["init_ops"] for r in tier2_mult),
        "families": dict(Counter(r["family"] for r in selected)),
        "shard_stats": shard_stats,
        "shard_0_ids": [r["id"] for r in shard_buckets[0]],
        "shard_1_ids": [r["id"] for r in shard_buckets[1]],
        "puzzles": selected,
    }
    COHORT_PATH.write_text(json.dumps(cohort, indent=2) + "\n", encoding="utf-8")
    return cohort


def stage_cleanroom_snapshot() -> None:
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    if SNAP_DIR.exists():
        shutil.rmtree(SNAP_DIR)
    (SNAP_DIR / "cpp/min_peak_sched").mkdir(parents=True, exist_ok=True)

    for p in sorted((WORKSPACE_ROOT / "cpp/min_peak_sched").iterdir()):
        if p.is_file() and (p.name == "Makefile" or p.suffix in (".hpp", ".cpp")):
            shutil.copy2(p, SNAP_DIR / "cpp/min_peak_sched" / p.name)

    shutil.copy2(INIT_CSV_PATH, SNAP_DIR / "init_frozen_tail.csv")

    runner_p = SNAP_DIR / "min_peak_sched_sm_tail_worker.py"
    runner_p.write_text(WORKER_RUNNER_SRC, encoding="utf-8")
    runner_p.chmod(0o755)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    cohort = build_cohort_and_frozen_init()
    print(
        f"[COHORT] n={cohort['n_puzzles']} (Tier1_t110={cohort['tier1_t110_count']} {cohort['tier1_t110_ids']}, "
        f"Tier2_shared={cohort['tier2_shared_count']}, Tier2_mult={cohort['tier2_mult_count']}) "
        f"non_tiny_coverage={cohort['cumulative_non_tiny_covered']}/{cohort['total_non_tiny_scored']} (100.0%) "
        f"overlap(T111)={cohort['overlap_with_t111']} overlap(T2_prior)={cohort['tier2_overlap_with_prior_mps']} "
        f"init_ops={cohort['init_ops_total']} source_total={cohort['source_total_ops']} source_pk48={cohort['source_pk48_count']} "
        f"families={cohort['families']}",
        flush=True,
    )
    for st in cohort["shard_stats"]:
        print(
            f"  shard {st['shard_index']} ({st['worker_slug']}): n={st['n_puzzles']} "
            f"T1={st['tier1_count']} sh={st['tier2_shared_count']} mu={st['tier2_mult_count']} "
            f"fam={st['families']} ops={st['init_ops']} peak_sum={st['init_peak_sum']} est_wall={st['expected_budget_sec']}s",
            flush=True,
        )

    shard_ids: List[List[str]] = [
        list(cohort["shard_0_ids"]),
        list(cohort["shard_1_ids"]),
    ]

    quota_before = get_quota_summary()
    print(f"[QUOTA BEFORE] GPU used={quota_before['resources']['GPU']['used_hours']}h", flush=True)

    stage_cleanroom_snapshot()
    username = get_username()
    dataset_ref = f"{username}/{DATASET_SLUG}"

    staged = build_staged_dataset(
        slug=DATASET_SLUG,
        title=DATASET_TITLE,
        username=username,
        includes=["cpp", "init_frozen_tail.csv", "min_peak_sched_sm_tail_worker.py"],
        workspace_root=SNAP_DIR,
    )
    print(
        f"[STAGE] {staged['file_count']} files, {staged['tar_bytes']/1e3:.1f} KB, "
        f"sha256={staged['tar_sha256'][:16]}...",
        flush=True,
    )
    if args.dry_run:
        return 0

    import kaggle
    api = kaggle.api

    # Safety guard: ensure worker-01 and worker-02 are idle before launching
    for slug_tail in WORKER_SLUGS:
        kref = f"{username}/{slug_tail}"
        st = api.kernels_status(kref)
        state = str(getattr(st, "status", st)).split(".")[-1].upper()
        if state in ("RUNNING", "QUEUED"):
            raise RuntimeError(f"Worker slot {kref} is busy ({state})! Refusing to overwrite active run.")
        print(f"[IDLE CHECK] {kref} -> {state} (OK)", flush=True)

    pushed = push_private_dataset(
        stage_dir=Path(str(staged["stage_dir"])),
        dataset_ref=dataset_ref,
        version_notes="TASK-112 clean-room Min-Peak-Live topological DAG scheduler + final completion tail init CSV (984/984 non-tiny)",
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
            "time_budget_sec": 4800,
            "build_timeout_sec": 300,
            "competition_slug": COMPETITION_SLUG,
            "dataset_ref": dataset_ref,
            "build_cmd": "true",
            "run_cmd": "python3 /tmp/santa_work/min_peak_sched_sm_tail_worker.py {shard_spec}",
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
        if smeta.get("enable_tpu"):
            raise RuntimeError(f"TPU POLICY VIOLATION: {kernel_ref} has enable_tpu=True!")
        if smeta.get("enable_internet"):
            raise RuntimeError(f"INTERNET POLICY VIOLATION: {kernel_ref} has enable_internet=True!")
        if not smeta["is_private"]:
            raise RuntimeError(f"PRIVACY VIOLATION: {kernel_ref} is not private!")
        ver = (
            getattr(resp, "versionNumber", None)
            or getattr(resp, "version_number", None)
            or smeta.get("current_version_number")
        )
        print(
            f"[PUSHED] shard {s_idx}: {kernel_ref} v{ver} private={smeta['is_private']} "
            f"gpu={smeta['enable_gpu']} tpu={smeta.get('enable_tpu')} net={smeta['enable_internet']} n_ids={len(ids)}",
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
        "dataset_version": pushed.get("version_number"),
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
