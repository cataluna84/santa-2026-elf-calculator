#!/usr/bin/env python3
"""Stage 510 shared+multiplicative puzzles, curated multi-lineage pools, push PRIVATE Kaggle dataset
cataluna84/santa-2026-triwalk-v6-sm510, and launch 5 concurrent PRIVATE Kaggle CPU shards."""

from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

WORKSPACE_ROOT = Path("/home/cataluna84/Documents/Workspace/santa_2026_kaggle")
sys.path.insert(0, str(WORKSPACE_ROOT))

from kaggle_ops.common import (
    COMPETITION_SLUG,
    DEFAULT_GENERATED_DIR,
    enforce_private_kernel_metadata,
    get_username,
    slugify_title_from_slug,
    verify_kernel_private_on_server,
)
from kaggle_ops.package_dataset import build_staged_dataset, push_private_dataset
from kaggle_ops.worker_template import render_worker_script

csv.field_size_limit(16 * 1024 * 1024)

DATASET_SLUG = "santa-2026-triwalk-v6-sm510"
DATASET_TITLE = "Santa 2026 Triwalk v6 SM510"
BATCH_ID = "triwalk_v6_sm510_60s"
BASE_SEED = 7100
NUM_SHARDS = 5
SECONDS_PER_PUZZLE = 60

RUN_DIR = WORKSPACE_ROOT / "runs/kaggle_triwalk_v6_sm510"
SNAP_DIR = WORKSPACE_ROOT / "kaggle_ops/staging/triwalk_v6_sm510_snapshot"
GEN_DIR = DEFAULT_GENERATED_DIR / BATCH_ID
INIT_SRC = WORKSPACE_ROOT / "submissions/cleanroom_wave8_current.csv"
INIT_DST = RUN_DIR / "init_142283.csv"
META_PATH = WORKSPACE_ROOT / "benchmarks/scored_metadata.json"

POOL_SPECS = [
    ("pool_01_init_142283.csv", INIT_DST),
    ("pool_02_struct_v5_best.csv", WORKSPACE_ROOT / "runs/struct_v5/smm742_v5_best.csv"),
    ("pool_03_struct_v5_cold.csv", WORKSPACE_ROOT / "runs/struct_v5/smm742_v5_cold.csv"),
    ("pool_04_bmitm_v3_sm510.csv", WORKSPACE_ROOT / "runs/bilinear_mitm_v3/sm510/sm510_bmitm_v3_15s_best.csv"),
    ("pool_05_cpsat_wave9.csv", WORKSPACE_ROOT / "runs/cpsat_wave9/sm510_cpsat_best.csv"),
    ("pool_06_kaggle_triwalk_v5_raw.csv", WORKSPACE_ROOT / "runs/kaggle_triwalk_v5/scored1000_tw5_60s_raw.csv"),
    ("pool_07_cpsat_wave11.csv", WORKSPACE_ROOT / "runs/kaggle_cpsat_wave11/w11_250_best.csv"),
    ("pool_08_struct_v6_bench60.csv", WORKSPACE_ROOT / "runs/struct_v6/struct_v6_bench60_best.csv"),
]

WORKER_RUNNER_SRC = r'''#!/usr/bin/env python3
"""Remote Kaggle CPU worker for Triwalk v6 SM510 sweep (102 puzzles/shard, 60s/p, 4 threads, monotone output)."""

from __future__ import annotations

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


def load_csv_map(csv_path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    if not csv_path.is_file():
        return out
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        r = csv.reader(f)
        hdr = next(r, None)
        if not hdr:
            return out
        for row in r:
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


def find_scored_puzzles_csv(hint: str | None = None) -> Path:
    if hint and Path(hint).is_file():
        return Path(hint)
    candidates = [
        Path("/kaggle/input/competitions/santa-2026/puzzles.csv"),
        Path("/kaggle/input/santa-2026/puzzles.csv"),
    ]
    for c in candidates:
        if c.is_file():
            return c
    for p in Path("/kaggle/input").rglob("puzzles.csv"):
        if p.is_file():
            return p
    raise FileNotFoundError("Could not locate puzzles.csv under /kaggle/input")


def main() -> int:
    t0 = time.perf_counter()
    if len(sys.argv) < 2:
        print("Usage: triwalk_v6_sm510_runner.py <shard_spec.json>", file=sys.stderr)
        return 2

    spec = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    shard_idx = int(spec["shard_index"])
    puzzle_ids = list(spec["puzzle_ids"])
    work_dir = Path(spec["work_dir"])
    output_dir = Path(spec["output_dir"])
    threads = int(spec.get("threads", 4))
    outer_budget = int(spec.get("time_budget_sec", 7200))
    solver_timeout = max(600, outer_budget - 180)
    seed = 7100 + shard_idx

    puzzles_csv = find_scored_puzzles_csv(spec.get("puzzles_csv"))
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Compile cpp/triwalk_v6/ remotely on Kaggle CPU with 0-warning enforcement
    v6_dir = work_dir / "cpp/triwalk_v6"
    v6_bin = work_dir / "triwalk_v6"
    compile_cmd = [
        "g++", "-O3", "-std=c++20", "-march=native", "-fopenmp", "-pthread",
        "-Wall", "-Wextra", "-Wpedantic", "-Werror",
        "-o", str(v6_bin), "triwalk_cli.cpp",
    ]
    t_build = time.perf_counter()
    bp = subprocess.run(
        compile_cmd,
        cwd=str(v6_dir),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    build_sec = round(time.perf_counter() - t_build, 2)
    (output_dir / f"shard_{shard_idx:02d}_build.log").write_text(
        f"$ {' '.join(compile_cmd)}\nrc={bp.returncode} elapsed={build_sec}s\n{bp.stdout or ''}",
        encoding="utf-8",
    )
    print(f"[build] shard={shard_idx:02d} rc={bp.returncode} elapsed={build_sec}s", flush=True)
    if bp.returncode != 0:
        print(bp.stdout[-4000:], flush=True)
        raise RuntimeError(f"triwalk_v6 compilation failed (rc={bp.returncode})")

    # 2. Locate warmstart CSV, shard IDs, and curated multi-lineage pools
    warmstart_csv = work_dir / "warmstart/init_142283.csv"
    if not warmstart_csv.is_file():
        raise FileNotFoundError(f"Missing warm-start CSV: {warmstart_csv}")

    ids_file = work_dir / f"shards/shard_{shard_idx:02d}_ids.txt"
    if not ids_file.is_file():
        ids_file = work_dir / f"shard_{shard_idx:02d}_ids.txt"
        ids_file.write_text("\n".join(puzzle_ids) + "\n", encoding="utf-8")

    pool_files = sorted((work_dir / "pools").glob("pool_*.csv"))
    if not pool_files:
        raise FileNotFoundError("No pool_*.csv found under /tmp/santa_work/pools")
    pool_csvs_arg = ",".join(str(p) for p in pool_files)

    raw_out_dir = work_dir / f"raw_out_{shard_idx:02d}"
    raw_out_dir.mkdir(parents=True, exist_ok=True)
    raw_csv = work_dir / f"raw_shard_{shard_idx:02d}.csv"

    cmd = [
        str(v6_bin),
        "--puzzles", str(puzzles_csv),
        "--init", str(warmstart_csv),
        "--ids", str(ids_file),
        "--seconds-per-puzzle", "60",
        "--threads", str(threads),
        "--seed", str(seed),
        "--pool-csvs", pool_csvs_arg,
        "--out-dir", str(raw_out_dir),
        "--out-csv", str(raw_csv),
    ]

    print(
        f"[runner] Launching Triwalk v6 shard {shard_idx:02d} "
        f"(n={len(puzzle_ids)}, 60s/p, threads={threads}, seed={seed}, pools={len(pool_files)})",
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

    # Save full telemetry log
    log_path = output_dir / f"shard_{shard_idx:02d}_triwalk_v6.log"
    log_path.write_text(
        f"$ {' '.join(cmd)}\nrc={rc} timed_out={timed_out}\n\n=== STDOUT ===\n{stdout or ''}\n\n=== STDERR ===\n{stderr or ''}\n",
        encoding="utf-8",
    )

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

    # Monotone merge: warmstart vs raw CSV + per-puzzle JSONs (never regress!)
    warm_map = load_csv_map(warmstart_csv)
    cand_map = load_csv_map(raw_csv) if raw_csv.is_file() else {}
    per_puzzle_meta = {}

    for pid in puzzle_ids:
        jp = raw_out_dir / f"{pid}.json"
        if jp.is_file():
            try:
                obj = json.loads(jp.read_text(encoding="utf-8"))
                prog = obj.get("program")
                per_puzzle_meta[pid] = {
                    k: obj.get(k)
                    for k in ("valid", "length", "init_length", "peak_live_regs", "elapsed_sec", "total_moves")
                }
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

    out_csv_generic = output_dir / "shard_tw6.csv"
    out_csv_indexed = output_dir / f"shard_{shard_idx:02d}_tw6.csv"
    for dst in (out_csv_generic, out_csv_indexed):
        with dst.open("w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(["id", "program"])
            writer.writerows(final_rows)

    (output_dir / f"shard_{shard_idx:02d}_per_puzzle.json").write_text(
        json.dumps(per_puzzle_meta, indent=2) + "\n", encoding="utf-8"
    )

    stats = {
        "shard_index": shard_idx,
        "seed": seed,
        "puzzle_count": len(puzzle_ids),
        "build_sec": build_sec,
        "triwalk_rc": rc,
        "triwalk_timed_out": timed_out,
        "init_total_ops": init_total,
        "best_total_ops": best_total,
        "delta_ops": best_total - init_total,
        "improved_puzzles": improved_cnt,
        "fallback_puzzles": fallback_cnt,
        "regressed_blocked": regressed_blocked_cnt,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "pool_files": [p.name for p in pool_files],
        "triwalk_summary": tw_summary,
        "stdout_tail": (stdout or "")[-4000:],
        "stderr_tail": (stderr or "")[-2000:],
    }
    (output_dir / f"shard_{shard_idx:02d}_stats.json").write_text(
        json.dumps(stats, indent=2) + "\n", encoding="utf-8"
    )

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


def load_csv_map(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    with path.open("r", encoding="utf-8", newline="") as f:
        r = csv.reader(f)
        hdr = next(r, None)
        if hdr != ["id", "program"]:
            raise ValueError(f"Unexpected header in {path}: {hdr}")
        for row in r:
            if len(row) >= 2 and row[0].strip():
                out[row[0].strip()] = row[1].strip()
    return out


def prog_ops(prog_str: str) -> int:
    return len(json.loads(prog_str))


def stage_local_artifacts() -> dict:
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    pools_dir = RUN_DIR / "pools"
    shards_dir = RUN_DIR / "shards"
    pools_dir.mkdir(parents=True, exist_ok=True)
    shards_dir.mkdir(parents=True, exist_ok=True)

    # 1. Snapshot cleanroom_wave8_current.csv -> init_142283.csv
    if not INIT_SRC.is_file():
        raise FileNotFoundError(f"Missing warmstart CSV: {INIT_SRC}")
    shutil.copy2(INIT_SRC, INIT_DST)
    init_map = load_csv_map(INIT_DST)
    assert len(init_map) == 1000, f"Expected 1000 rows in {INIT_DST}, got {len(init_map)}"
    init_lens = {pid: prog_ops(p) for pid, p in init_map.items()}
    total_1000_ops = sum(init_lens.values())
    assert total_1000_ops == 142283, f"Expected 142,283 ops in store head, got {total_1000_ops}"

    # 2. Select ALL 510 shared + multiplicative puzzles
    meta = json.loads(META_PATH.read_text(encoding="utf-8"))["puzzles"]
    sm510 = [
        pid for pid, m in meta.items()
        if m["predicted_family"] in ("shared", "multiplicative")
    ]
    fam_counts = Counter(meta[pid]["predicted_family"] for pid in sm510)
    assert len(sm510) == 510, f"Expected 510 puzzles, got {len(sm510)}"
    assert fam_counts["shared"] == 281 and fam_counts["multiplicative"] == 229, f"Unexpected family counts: {fam_counts}"

    sh_ops = sum(init_lens[p] for p in sm510 if meta[p]["predicted_family"] == "shared")
    mu_ops = sum(init_lens[p] for p in sm510 if meta[p]["predicted_family"] == "multiplicative")
    assert sh_ops == 28745 and mu_ops == 21191, f"Unexpected family ops: shared={sh_ops}, mult={mu_ops}"

    # 3. Sort descending by (init_len, family=='shared') with deterministic pid tiebreak, deal round-robin into 5 shards
    sm510_sorted = sorted(
        sm510,
        key=lambda pid: (-init_lens[pid], 0 if meta[pid]["predicted_family"] == "shared" else 1, pid),
    )
    shards: list[list[str]] = [[] for _ in range(NUM_SHARDS)]
    for idx, pid in enumerate(sm510_sorted):
        shards[idx % NUM_SHARDS].append(pid)

    assert all(len(s) == 102 for s in shards), f"Shard lengths: {[len(s) for s in shards]}"
    assert set(sum(shards, [])) == set(sm510)

    (RUN_DIR / "sm510_ids.txt").write_text("\n".join(sm510_sorted) + "\n", encoding="utf-8")
    shard_summaries = []
    for si, pids in enumerate(shards):
        (shards_dir / f"shard_{si:02d}_ids.txt").write_text("\n".join(pids) + "\n", encoding="utf-8")
        s_ops = sum(init_lens[p] for p in pids)
        s_fams = Counter(meta[p]["predicted_family"] for p in pids)
        s_targets = sum(int(meta[p]["n_targets"]) for p in pids)
        shard_summaries.append({
            "shard_index": si,
            "seed": BASE_SEED + si,
            "count": len(pids),
            "init_ops": s_ops,
            "total_targets": s_targets,
            "shared": s_fams["shared"],
            "multiplicative": s_fams["multiplicative"],
            "puzzle_ids": pids,
        })

    # 4. Curate compact multi-lineage pool CSVs filtered strictly to sm510
    sm510_set = set(sm510)
    pool_summaries = []
    for old_f in pools_dir.glob("pool_*.csv"):
        old_f.unlink()
    for dst_name, src_path in POOL_SPECS:
        if not src_path.is_file():
            raise FileNotFoundError(f"Missing pool CSV source: {src_path}")
        src_map = load_csv_map(src_path)
        filtered = [(pid, src_map[pid]) for pid in sm510_sorted if pid in src_map]
        out_p = pools_dir / dst_name
        with out_p.open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(["id", "program"])
            w.writerows(filtered)
        diff_from_init = sum(1 for pid, prog in filtered if prog != init_map[pid])
        pool_summaries.append({
            "file": dst_name,
            "source": str(src_path.relative_to(WORKSPACE_ROOT)),
            "rows": len(filtered),
            "diff_from_init": diff_from_init,
            "bytes": out_p.stat().st_size,
        })

    shards_manifest = {
        "batch_id": BATCH_ID,
        "dataset_slug": DATASET_SLUG,
        "init_csv": str(INIT_DST.relative_to(WORKSPACE_ROOT)),
        "init_1000_ops": total_1000_ops,
        "sm510_count": len(sm510),
        "shared_count": fam_counts["shared"],
        "multiplicative_count": fam_counts["multiplicative"],
        "shared_ops": sh_ops,
        "multiplicative_ops": mu_ops,
        "sm510_ops": sh_ops + mu_ops,
        "pools": pool_summaries,
        "shards": shard_summaries,
    }
    (RUN_DIR / "shards_manifest.json").write_text(json.dumps(shards_manifest, indent=2) + "\n", encoding="utf-8")

    # 5. Prepare clean-room Kaggle dataset snapshot (NEVER includes data/puzzles.csv!)
    if SNAP_DIR.exists():
        shutil.rmtree(SNAP_DIR)
    (SNAP_DIR / "cpp/include").mkdir(parents=True, exist_ok=True)
    (SNAP_DIR / "cpp/scheduler").mkdir(parents=True, exist_ok=True)
    (SNAP_DIR / "cpp/triwalk_v6").mkdir(parents=True, exist_ok=True)
    (SNAP_DIR / "warmstart").mkdir(parents=True, exist_ok=True)
    (SNAP_DIR / "pools").mkdir(parents=True, exist_ok=True)
    (SNAP_DIR / "shards").mkdir(parents=True, exist_ok=True)

    shutil.copy2(WORKSPACE_ROOT / "cpp/include/verifier.hpp", SNAP_DIR / "cpp/include/verifier.hpp")
    shutil.copy2(WORKSPACE_ROOT / "cpp/scheduler/reg_sched.hpp", SNAP_DIR / "cpp/scheduler/reg_sched.hpp")
    shutil.copy2(WORKSPACE_ROOT / "cpp/scheduler/Makefile", SNAP_DIR / "cpp/scheduler/Makefile")

    v6_src = WORKSPACE_ROOT / "cpp/triwalk_v6"
    for fname in (
        "Makefile", "io.hpp", "value_set.hpp", "factor_collapse.hpp", "cross_merge.hpp",
        "rebuilder.hpp", "hub_insert.hpp", "memetic_cross.hpp", "seeder.hpp",
        "mitm3_local.hpp", "internal_lll_hub.hpp", "midtree_rr.hpp",
        "engine.hpp", "triwalk_cli.cpp", "test_triwalk.cpp",
    ):
        src = v6_src / fname
        if not src.is_file():
            raise FileNotFoundError(f"Missing Triwalk v6 source: {src}")
        shutil.copy2(src, SNAP_DIR / "cpp/triwalk_v6" / fname)

    shutil.copy2(INIT_DST, SNAP_DIR / "warmstart/init_142283.csv")
    for pf in sorted(pools_dir.glob("pool_*.csv")):
        shutil.copy2(pf, SNAP_DIR / "pools" / pf.name)
    for sf in sorted(shards_dir.glob("shard_*_ids.txt")):
        shutil.copy2(sf, SNAP_DIR / "shards" / sf.name)

    runner_path = SNAP_DIR / "triwalk_v6_sm510_runner.py"
    runner_path.write_text(WORKER_RUNNER_SRC, encoding="utf-8")
    runner_path.chmod(0o755)

    print(
        f"[STAGE] sm510=510 (shared=281:{sh_ops}, mult=229:{mu_ops}, total={sh_ops+mu_ops}) "
        f"| 5 shards x 102p | {len(pool_summaries)} pools ({sum(p['rows'] for p in pool_summaries)} rows, "
        f"{sum(p['bytes'] for p in pool_summaries)/1e6:.2f} MB)",
        flush=True,
    )
    for ss in shard_summaries:
        print(
            f"  shard {ss['shard_index']:02d} (seed={ss['seed']}): n={ss['count']} "
            f"ops={ss['init_ops']} shared={ss['shared']} mult={ss['multiplicative']} T={ss['total_targets']}",
            flush=True,
        )
    for ps in pool_summaries:
        print(
            f"  pool {ps['file']}: rows={ps['rows']} diff_from_init={ps['diff_from_init']} ({ps['bytes']/1e3:.1f} KB)",
            flush=True,
        )
    return shards_manifest


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage-only", action="store_true", help="Only stage local artifacts & snapshot; do not push to Kaggle")
    ap.add_argument("--package-only", action="store_true", help="Stage and push private dataset; do not push kernels")
    ap.add_argument("--skip-package", action="store_true", help="Skip dataset upload (reuse already pushed dataset)")
    ap.add_argument("--shards", default="0,1,2,3,4", help="Comma-separated shard indices to launch (default: 0,1,2,3,4)")
    args = ap.parse_args()

    shards_manifest = stage_local_artifacts()
    if args.stage_only:
        return 0

    username = get_username()
    dataset_ref = f"{username}/{DATASET_SLUG}"

    pkg_info = None
    if not args.skip_package:
        staged = build_staged_dataset(
            slug=DATASET_SLUG,
            title=DATASET_TITLE,
            username=username,
            includes=["cpp", "warmstart", "pools", "shards", "triwalk_v6_sm510_runner.py"],
            workspace_root=SNAP_DIR,
        )
        print(
            f"[PKG] staged {staged['file_count']} files, {staged['tar_bytes']} bytes, sha256={staged['tar_sha256'][:16]}...",
            flush=True,
        )
        pushed = push_private_dataset(
            stage_dir=Path(str(staged["stage_dir"])),
            dataset_ref=dataset_ref,
            version_notes="Clean-room Triwalk v6 (Moves 14-16) + init_142283 + 8 curated multi-lineage pools + 5x102 SM510 shards",
            wait_ready=True,
            wait_timeout=180,
        )
        if not pushed.get("is_private"):
            raise RuntimeError(f"PRIVACY VIOLATION: dataset {dataset_ref} is not private!")
        print(
            f"[PKG] PRIVATE dataset {dataset_ref} v{pushed['version_number']} "
            f"private={pushed['is_private']} status={pushed['status']} "
            f"upload={pushed['upload_sec']}s wait={pushed['ready_wait_sec']}s",
            flush=True,
        )
        pkg_info = {"staged": staged, "pushed": pushed}

    if args.package_only:
        return 0

    push_idxs = [int(x) for x in args.shards.split(",") if x.strip()]
    if len(push_idxs) > 5:
        raise ValueError(f"Refusing to push >5 concurrent CPU shards: {push_idxs}")

    GEN_DIR.mkdir(parents=True, exist_ok=True)
    RUN_DIR.mkdir(parents=True, exist_ok=True)

    import kaggle
    api = kaggle.api

    workers = []
    for ss in shards_manifest["shards"]:
        si = int(ss["shard_index"])
        pids = ss["puzzle_ids"]
        slug_tail = f"santa-2026-triwalk-v6-sm510-shard-{si:02d}"
        kernel_ref = f"{username}/{slug_tail}"
        title = slugify_title_from_slug(slug_tail)
        wdir = GEN_DIR / f"worker_{si:02d}"
        wdir.mkdir(parents=True, exist_ok=True)

        worker_cfg = {
            "batch_id": BATCH_ID,
            "shard_index": si,
            "num_shards": NUM_SHARDS,
            "split": "scored",
            "puzzle_ids": pids,
            "mode": "cpu",
            "threads": 4,
            "time_budget_sec": 7200,
            "build_timeout_sec": 300,
            "competition_slug": COMPETITION_SLUG,
            "dataset_ref": dataset_ref,
            "build_cmd": "true",
            "run_cmd": "python3 /tmp/santa_work/triwalk_v6_sm510_runner.py {shard_spec}",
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

        rec = {
            "shard_index": si,
            "seed": BASE_SEED + si,
            "kernel_ref": kernel_ref,
            "worker_dir": str(wdir),
            "puzzle_count": len(pids),
            "init_ops": ss["init_ops"],
            "shared": ss["shared"],
            "multiplicative": ss["multiplicative"],
            "puzzle_ids": pids,
            "pushed": False,
            "completed": False,
            "failed": False,
            "retries": 0,
        }

        if si in push_idxs:
            t0 = time.perf_counter()
            resp = api.kernels_push(str(wdir), timeout=None, acc=None, no_run=False)
            push_sec = round(time.perf_counter() - t0, 3)
            rec["push_sec"] = push_sec
            err = getattr(resp, "error", None) if resp is not None else "null response"
            if err:
                raise RuntimeError(f"Kernel push failed for {kernel_ref}: {err}")
            server_meta = verify_kernel_private_on_server(kernel_ref)
            if not server_meta.get("is_private"):
                raise RuntimeError(f"PRIVACY VIOLATION: {kernel_ref} is not private on server!")
            rec["pushed"] = True
            rec["version_number"] = getattr(resp, "versionNumber", None) or getattr(resp, "version_number", None) or server_meta.get("current_version_number")
            rec["server_metadata"] = server_meta
            rec["pushed_at_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            print(
                f"[PUSH s{si:02d}] PRIVATE CPU {kernel_ref} v{rec['version_number']} "
                f"is_private={server_meta['is_private']} gpu=False internet=False "
                f"({push_sec}s, n={len(pids)}, seed={rec['seed']})",
                flush=True,
            )

        workers.append(rec)

    manifest = {
        "batch_id": BATCH_ID,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "mode": "cpu",
        "enable_gpu": False,
        "enable_internet": False,
        "dataset_ref": dataset_ref,
        "competition_slug": COMPETITION_SLUG,
        "total_puzzles": 510,
        "num_workers": NUM_SHARDS,
        "base_seed": BASE_SEED,
        "seconds_per_puzzle": SECONDS_PER_PUZZLE,
        "output_dir": str(RUN_DIR),
        "package": pkg_info,
        "workers": workers,
    }
    manifest_path = RUN_DIR / "batch_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[LAUNCH DONE] pushed={sum(1 for w in workers if w['pushed'])}/{NUM_SHARDS} manifest={manifest_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
