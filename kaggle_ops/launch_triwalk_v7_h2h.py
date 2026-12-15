#!/usr/bin/env python3
"""Stage 60-puzzle stratified benchmark (3 balanced 20-puzzle shards), push strictly PRIVATE
Kaggle dataset cataluna84/santa-2026-triwalk-v7-dev, and launch 3 strictly PRIVATE Kaggle CPU
kernels cataluna84/santa-2026-triwalk-v7-h2h-00..02 (enable_gpu=False, 0.000h GPU quota,
enable_internet=False, server-verified is_private=True):
  - Shard 00 runs strict -Werror compilation + ASan+UBSan ./test_triwalk_v7_asan FIRST (fail-fast!).
  - All 3 shards run STRICT MATCHED HEAD-TO-HEAD (60s/p, 4 threads, identical seeds & >=56b fast flags):
      1. v6_control  : triwalk_v6
      2. v7_exact_d2 : triwalk_v7 (Move 17 ON)
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence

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

DATASET_SLUG = "santa-2026-triwalk-v7-dev"
DATASET_TITLE = "Santa 2026 Triwalk v7 Dev"
KERNEL_PREFIX = "santa-2026-triwalk-v7-h2h"
BATCH_ID = "triwalk_v7_h2h60"
NUM_SHARDS = 3

RUN_DIR = WORKSPACE_ROOT / "runs/triwalk_v7"
SNAP_DIR = WORKSPACE_ROOT / "kaggle_ops/staging/triwalk_v7_dev_snapshot"
GEN_DIR = DEFAULT_GENERATED_DIR / BATCH_ID
INIT_SRC = WORKSPACE_ROOT / "submissions/cleanroom_wave8_current.csv"
INIT_DST = RUN_DIR / "init_141439.csv"

WORKER_RUNNER_SRC = r'''#!/usr/bin/env python3
"""Remote Kaggle 4-core CPU worker for Triwalk v7 vs v6 strict matched head-to-head (TASK-61)."""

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
    raise FileNotFoundError(f"Could not locate competition puzzles.csv among {cands}")


def load_csv_map(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    if not path.is_file():
        return out
    with path.open("r", encoding="utf-8", newline="") as f:
        r = csv.reader(f)
        hdr = next(r, None)
        if not hdr:
            return out
        for row in r:
            if len(row) >= 2 and row[0].strip():
                out[row[0].strip()] = row[1].strip()
    return out


def write_csv_ordered(dst: Path, ids: list[str], mp: dict[str, str]) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    with dst.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["id", "program"])
        for pid in ids:
            if pid not in mp:
                raise KeyError(f"Missing puzzle {pid} when writing {dst}")
            w.writerow([pid, mp[pid]])


def prog_len(pstr: str) -> int:
    return len(json.loads(pstr))


def run_solver_split(
    bin_path: Path,
    label: str,
    puzzles_csv: Path,
    init_csv: Path,
    lt56_ids_file: Path,
    ge56_ids_file: Path,
    all_ids: list[str],
    out_csv: Path,
    output_dir: Path,
    work_dir: Path,
    env: dict,
    threads: int,
    seed: int,
    sec_per_p: int = 60,
) -> tuple[int, float, dict[str, str], dict]:
    t0 = time.perf_counter()
    logs = []
    merged: dict[str, str] = {}
    sub_summaries: dict[str, dict] = {}
    rc_all = 0

    for tag, idf, extra_flags in [
        ("lt56", lt56_ids_file, []),
        ("ge56", ge56_ids_file, ["--no-mitm3", "--no-internal-lll", "--no-midtree-rr"]),
    ]:
        sub_ids = [ln.strip() for ln in idf.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if not sub_ids:
            continue
        sub_csv = work_dir / f"{label}_{tag}.csv"
        sub_dir = work_dir / f"{label}_{tag}_dir"
        sub_dir.mkdir(parents=True, exist_ok=True)
        cmd = [
            str(bin_path),
            "--puzzles", str(puzzles_csv),
            "--init", str(init_csv),
            "--ids", str(idf),
            "--seconds-per-puzzle", str(sec_per_p),
            "--threads", str(threads),
            "--seed", str(seed + (10 if tag == "ge56" else 0)),
            "--out-dir", str(sub_dir),
            "--out-csv", str(sub_csv),
        ] + extra_flags
        rc, to, dt, out, err = run_cmd(cmd, work_dir, env, timeout=2400)
        logs.append(f"=== {label}_{tag} ===\n$ {' '.join(cmd)}\nrc={rc} to={to} dt={dt}s\n{out}\n{err}\n")
        print(f"[{label}_{tag}] n={len(sub_ids)} rc={rc} to={to} dt={dt}s", flush=True)
        if rc != 0 or to:
            rc_all = rc if rc != 0 else 124
        sub_map = load_csv_map(sub_csv)
        merged.update(sub_map)
        sum_file = sub_dir / "summary.json"
        if sum_file.is_file():
            sdata = json.loads(sum_file.read_text(encoding="utf-8"))
            sub_summaries[tag] = sdata
            (output_dir / f"{label}_{tag}_summary.json").write_text(
                json.dumps(sdata, indent=2) + "\n", encoding="utf-8"
            )

    (output_dir / f"{label}.log").write_text("\n".join(logs), encoding="utf-8")
    init_map = load_csv_map(init_csv)
    for pid in all_ids:
        if pid not in merged and pid in init_map:
            merged[pid] = init_map[pid]
    write_csv_ordered(out_csv, all_ids, merged)
    return rc_all, round(time.perf_counter() - t0, 2), merged, sub_summaries


def main() -> int:
    t_total = time.perf_counter()
    if len(sys.argv) < 2:
        print("Usage: triwalk_v7_h2h_worker.py <shard_spec.json>", file=sys.stderr)
        return 2

    spec = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    shard_idx = int(spec["shard_index"])
    all_ids = list(spec["puzzle_ids"])
    work_dir = Path(spec["work_dir"])
    output_dir = Path(spec["output_dir"])
    threads = int(spec.get("threads", 4))
    puzzles_csv = find_puzzles_csv(spec.get("puzzles_csv"))
    output_dir.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = str(threads)

    init_csv = work_dir / "warmstart/init_141439.csv"
    lt56_file = work_dir / f"shards/shard_{shard_idx:02d}_lt56.txt"
    ge56_file = work_dir / f"shards/shard_{shard_idx:02d}_ge56.txt"

    # =========================================================================
    # Stage 0: Strict -Werror compilation (+ ASan/UBSan unit tests on shard 00!)
    # =========================================================================
    v7_dir = work_dir / "cpp/triwalk_v7"
    v6_dir = work_dir / "cpp/triwalk_v6"
    v7_bin = work_dir / "triwalk_v7"
    v6_bin = work_dir / "triwalk_v6"
    asan_bin = work_dir / "test_triwalk_v7_asan"

    build_logs = []
    v7_cmd = [
        "g++", "-O3", "-std=c++20", "-march=native", "-fopenmp", "-pthread",
        "-Wall", "-Wextra", "-Wpedantic", "-Werror",
        "-o", str(v7_bin), "triwalk_cli.cpp",
    ]
    v7_rc, _, v7_dt, v7_out, v7_err = run_cmd(v7_cmd, v7_dir, env, 300)
    build_logs.append(f"$ {' '.join(v7_cmd)}\nrc={v7_rc} dt={v7_dt}s\n{v7_out}\n{v7_err}\n")

    v6_cmd = [
        "g++", "-O3", "-std=c++20", "-march=native", "-fopenmp", "-pthread",
        "-Wall", "-Wextra", "-Wpedantic", "-Werror",
        "-o", str(v6_bin), "triwalk_cli.cpp",
    ]
    v6_rc, _, v6_dt, v6_out, v6_err = run_cmd(v6_cmd, v6_dir, env, 300)
    build_logs.append(f"$ {' '.join(v6_cmd)}\nrc={v6_rc} dt={v6_dt}s\n{v6_out}\n{v6_err}\n")

    asan_rc = 0
    asan_test_rc = 0
    asan_test_dt = 0.0
    if shard_idx == 0:
        asan_cmd = [
            "g++", "-O1", "-g", "-std=c++20", "-fopenmp", "-pthread",
            "-fsanitize=address,undefined", "-fno-omit-frame-pointer",
            "-Wall", "-Wextra", "-Wpedantic", "-Werror",
            "-o", str(asan_bin), "test_triwalk.cpp",
        ]
        asan_rc, _, asan_dt, asan_out, asan_err = run_cmd(asan_cmd, v7_dir, env, 300)
        build_logs.append(f"$ {' '.join(asan_cmd)}\nrc={asan_rc} dt={asan_dt}s\n{asan_out}\n{asan_err}\n")

    (output_dir / "build.log").write_text("\n".join(build_logs), encoding="utf-8")
    print(f"[Stage 0 Build s{shard_idx:02d}] v7_rc={v7_rc}({v7_dt}s) v6_rc={v6_rc}({v6_dt}s) asan_rc={asan_rc}", flush=True)
    if v7_rc != 0 or v6_rc != 0 or asan_rc != 0:
        print("\n".join(build_logs)[-4000:], flush=True)
        raise RuntimeError(f"Build failed: v7={v7_rc}, v6={v6_rc}, asan={asan_rc}")

    if shard_idx == 0:
        t_cmd = [str(asan_bin)]
        asan_test_rc, asan_to, asan_test_dt, t_out, t_err = run_cmd(t_cmd, work_dir, env, 480)
        (output_dir / "asan_test.log").write_text(
            f"$ {' '.join(t_cmd)}\nrc={asan_test_rc} to={asan_to} dt={asan_test_dt}s\n{t_out}\n{t_err}\n",
            encoding="utf-8",
        )
        print(f"[Stage 0 ASan+UBSan] rc={asan_test_rc} to={asan_to} dt={asan_test_dt}s\n{t_out}", flush=True)
        if asan_test_rc != 0 or asan_to:
            print(t_err[-3000:], flush=True)
            raise RuntimeError(f"ASan+UBSan unit tests failed: rc={asan_test_rc} to={asan_to}")

    # =========================================================================
    # Stage 1: v6_control (60s/p, 4 threads, seed=6100 / 6110)
    # =========================================================================
    v6_csv = output_dir / "v6_control.csv"
    v6_run_rc, v6_run_dt, v6_map, v6_sums = run_solver_split(
        v6_bin, "v6_control", puzzles_csv, init_csv, lt56_file, ge56_file, all_ids,
        v6_csv, output_dir, work_dir, env, threads, seed=6100, sec_per_p=60,
    )

    # =========================================================================
    # Stage 2: v7_exact_d2 (60s/p, 4 threads, IDENTICAL seed & flags, Move 17 ON)
    # =========================================================================
    v7_csv = output_dir / "v7_exact_d2.csv"
    v7_run_rc, v7_run_dt, v7_map, v7_sums = run_solver_split(
        v7_bin, "v7_exact_d2", puzzles_csv, init_csv, lt56_file, ge56_file, all_ids,
        v7_csv, output_dir, work_dir, env, threads, seed=6100, sec_per_p=60,
    )

    init_map = load_csv_map(init_csv)
    init_tot = sum(prog_len(init_map[p]) for p in all_ids)
    v6_tot = sum(prog_len(v6_map[p]) for p in all_ids)
    v7_tot = sum(prog_len(v7_map[p]) for p in all_ids)
    best_tot = sum(min(prog_len(init_map[p]), prog_len(v6_map[p]), prog_len(v7_map[p])) for p in all_ids)

    summary = {
        "shard_index": shard_idx,
        "puzzle_ids": all_ids,
        "asan_test_rc": asan_test_rc,
        "asan_test_dt": asan_test_dt,
        "v6_run_rc": v6_run_rc,
        "v6_run_dt": v6_run_dt,
        "v7_run_rc": v7_run_rc,
        "v7_run_dt": v7_run_dt,
        "init_ops": init_tot,
        "v6_ops": v6_tot,
        "v6_delta": v6_tot - init_tot,
        "v7_ops": v7_tot,
        "v7_delta": v7_tot - init_tot,
        "v7_vs_v6": v7_tot - v6_tot,
        "monotone_best_ops": best_tot,
        "delta_vs_init": best_tot - init_tot,
        "v6_summaries": v6_sums,
        "v7_summaries": v7_sums,
        "total_wall_sec": round(time.perf_counter() - t_total, 2),
    }
    (output_dir / "shard_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"[DONE s{shard_idx:02d}] init={init_tot} v6={v6_tot}({v6_tot-init_tot:+d}) "
        f"v7={v7_tot}({v7_tot-init_tot:+d}) v7_vs_v6={v7_tot-v6_tot:+d} "
        f"best={best_tot}({best_tot-init_tot:+d}) wall={summary['total_wall_sec']}s",
        flush=True,
    )
    return 0 if (v6_run_rc == 0 and v7_run_rc == 0) else 1


if __name__ == "__main__":
    raise SystemExit(main())
'''


def load_csv_map(path: Path) -> Dict[str, str]:
    out: Dict[str, str] = {}
    with path.open("r", encoding="utf-8", newline="") as f:
        r = csv.reader(f)
        hdr = next(r, None)
        if hdr != ["id", "program"]:
            raise ValueError(f"Unexpected CSV header in {path}: {hdr}")
        for row in r:
            if len(row) >= 2 and row[0].strip():
                out[row[0].strip()] = row[1].strip()
    return out


def write_csv_rows(dst: Path, rows: Sequence[tuple[str, str]]) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    with dst.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["id", "program"])
        w.writerows(rows)


def pick_even_spread(items: List[dict], k: int) -> List[dict]:
    """Deterministically pick k items evenly spread across sorted list `items`."""
    n = len(items)
    assert n >= k, f"Need {k} items, only have {n}"
    if k == n:
        return list(items)
    picked: List[dict] = []
    used = set()
    for i in range(k):
        idx = int(round(i * (n - 1) / max(1, k - 1)))
        while idx in used and idx + 1 < n:
            idx += 1
        while idx in used and idx - 1 >= 0:
            idx -= 1
        used.add(idx)
        picked.append(items[idx])
    return picked


def select_bench60(init_map: Dict[str, str]) -> tuple[List[dict], List[List[dict]]]:
    puzzles = load_puzzles(WORKSPACE_ROOT / "data/puzzles.csv")
    raw_meta = json.loads((WORKSPACE_ROOT / "benchmarks/scored_metadata.json").read_text(encoding="utf-8"))
    if isinstance(raw_meta, dict) and "puzzles" in raw_meta:
        pmeta = {r["id"]: r for r in raw_meta["puzzles"]} if isinstance(raw_meta["puzzles"], list) else raw_meta["puzzles"]
    elif isinstance(raw_meta, list):
        pmeta = {r["id"]: r for r in raw_meta}
    else:
        pmeta = raw_meta

    buckets: Dict[str, List[dict]] = {
        "shared_ge45": [],
        "mult_ge45": [],
        "ind_40_55": [],
        "mix_40_55": [],
        "ind_56_60": [],
        "mix_56_60": [],
    }
    for pid, pz in sorted(puzzles.items()):
        fam = str(pmeta[pid].get("predicted_family", "unknown"))
        bits = max(pz.targets).bit_length()
        vr = verify_program(pz, init_map[pid], program_json=init_map[pid])
        if not vr.valid:
            raise RuntimeError(f"Warm-start invalid on {pid}: {vr.error}")
        rec = {
            "id": pid,
            "family": fam,
            "bits": bits,
            "n_targets": len(pz.targets),
            "init_ops": vr.length,
            "ops_per_target": round(vr.length / max(1, len(pz.targets)), 4),
            "init_peak": vr.peak_live_regs,
        }
        if fam == "shared" and bits >= 45:
            rec["stratum"] = "shared_mult_ge45"
            buckets["shared_ge45"].append(rec)
        elif fam == "multiplicative" and bits >= 45:
            rec["stratum"] = "shared_mult_ge45"
            buckets["mult_ge45"].append(rec)
        elif fam == "independent" and 40 <= bits <= 55:
            rec["stratum"] = "ind_mix_40_55"
            buckets["ind_40_55"].append(rec)
        elif fam == "mixed" and 40 <= bits <= 55:
            rec["stratum"] = "ind_mix_40_55"
            buckets["mix_40_55"].append(rec)
        elif fam == "independent" and 56 <= bits <= 60:
            rec["stratum"] = "ind_mix_56_60"
            buckets["ind_56_60"].append(rec)
        elif fam == "mixed" and 56 <= bits <= 60:
            rec["stratum"] = "ind_mix_56_60"
            buckets["mix_56_60"].append(rec)

    # Sort each bucket by (bits, ops_per_target, id) so pick_even_spread spans all bit widths & difficulties
    for key in buckets:
        buckets[key].sort(key=lambda r: (r["bits"], r["ops_per_target"], r["id"]))

    # Stratified counts matching TASK-61 spec:
    #   20 shared+mult >=45b (12 shared, 8 mult)
    #   20 40-55b ind+mix    (12 ind, 8 mix)
    #   20 56-60b ind+mix    (14 ind incl pk48=48, 6 mix)
    sel_groups = [
        pick_even_spread(buckets["shared_ge45"], 12),
        pick_even_spread(buckets["mult_ge45"], 8),
        pick_even_spread(buckets["ind_40_55"], 12),
        pick_even_spread(buckets["mix_40_55"], 8),
        pick_even_spread(buckets["ind_56_60"], 14),
        pick_even_spread(buckets["mix_56_60"], 6),
    ]

    # Distribute each group round-robin across the 3 shards for balanced wall time & strata!
    shards: List[List[dict]] = [[] for _ in range(NUM_SHARDS)]
    rr = 0
    for grp in sel_groups:
        for rec in grp:
            shards[rr % NUM_SHARDS].append(rec)
            rr += 1

    all_recs = [rec for grp in sel_groups for rec in grp]
    assert len(all_recs) == 60 and len({r["id"] for r in all_recs}) == 60
    assert all(len(s) == 20 for s in shards)
    return all_recs, shards


def stage_local_artifacts() -> dict[str, Any]:
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    shards_dir = RUN_DIR / "shards"
    shards_dir.mkdir(parents=True, exist_ok=True)

    # 1. Snapshot cleanroom_wave8_current.csv -> runs/triwalk_v7/init_141439.csv
    shutil.copy2(INIT_SRC, INIT_DST)
    init_map = load_csv_map(INIT_DST)
    total_1000 = sum(len(json.loads(p)) for p in init_map.values())
    assert len(init_map) == 1000 and total_1000 == 141439, f"Unexpected store head: n={len(init_map)} ops={total_1000}"

    all_recs, shards = select_bench60(init_map)
    all_ids = [r["id"] for r in all_recs]
    (RUN_DIR / "bench60_ids.txt").write_text("\n".join(all_ids) + "\n", encoding="utf-8")
    (RUN_DIR / "bench60_meta.json").write_text(json.dumps(all_recs, indent=2) + "\n", encoding="utf-8")

    shard_meta = []
    for si, srecs in enumerate(shards):
        sids = [r["id"] for r in srecs]
        lt56 = [r["id"] for r in srecs if r["bits"] < 56]
        ge56 = [r["id"] for r in srecs if r["bits"] >= 56]
        (shards_dir / f"shard_{si:02d}_ids.txt").write_text("\n".join(sids) + "\n", encoding="utf-8")
        (shards_dir / f"shard_{si:02d}_lt56.txt").write_text("\n".join(lt56) + "\n", encoding="utf-8")
        (shards_dir / f"shard_{si:02d}_ge56.txt").write_text("\n".join(ge56) + "\n", encoding="utf-8")
        shard_meta.append({
            "shard_index": si,
            "puzzle_ids": sids,
            "lt56_ids": lt56,
            "ge56_ids": ge56,
            "init_ops": sum(r["init_ops"] for r in srecs),
            "pk48_count": sum(1 for r in srecs if r["init_peak"] == 48),
        })

    # 2. Clean-room staging snapshot (NO competition puzzles.csv — comes from competition_sources!)
    if SNAP_DIR.exists():
        shutil.rmtree(SNAP_DIR)
    for sub in ("cpp/include", "cpp/scheduler", "cpp/triwalk_v6", "cpp/triwalk_v7", "warmstart", "shards"):
        (SNAP_DIR / sub).mkdir(parents=True, exist_ok=True)

    shutil.copy2(WORKSPACE_ROOT / "cpp/include/verifier.hpp", SNAP_DIR / "cpp/include/verifier.hpp")
    shutil.copy2(WORKSPACE_ROOT / "cpp/scheduler/reg_sched.hpp", SNAP_DIR / "cpp/scheduler/reg_sched.hpp")

    for src_name in ("triwalk_v6", "triwalk_v7"):
        sdir = WORKSPACE_ROOT / "cpp" / src_name
        ddir = SNAP_DIR / "cpp" / src_name
        for p in sorted(sdir.iterdir()):
            if p.is_file() and (p.name == "Makefile" or p.suffix in (".hpp", ".cpp")):
                shutil.copy2(p, ddir / p.name)

    write_csv_rows(
        SNAP_DIR / "warmstart/init_141439.csv",
        [(pid, init_map[pid]) for pid in all_ids],
    )
    for sf in sorted(shards_dir.glob("shard_*")):
        shutil.copy2(sf, SNAP_DIR / "shards" / sf.name)

    runner_p = SNAP_DIR / "triwalk_v7_h2h_worker.py"
    runner_p.write_text(WORKER_RUNNER_SRC, encoding="utf-8")
    runner_p.chmod(0o755)

    return {
        "batch_id": BATCH_ID,
        "dataset_slug": DATASET_SLUG,
        "all_ids": all_ids,
        "all_recs": all_recs,
        "shards": shard_meta,
        "init_1000_ops": total_1000,
        "bench60_init_ops": sum(r["init_ops"] for r in all_recs),
        "bench60_pk48": sum(1 for r in all_recs if r["init_peak"] == 48),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage-only", action="store_true")
    ap.add_argument("--skip-package", action="store_true")
    ap.add_argument("--only-shards", type=str, default="", help="Comma-separated shard indices to push (preserves others in manifest)")
    args = ap.parse_args()
    only_shards = {int(x.strip()) for x in args.only_shards.split(",") if x.strip()} if args.only_shards.strip() else None

    quota_before = get_quota_summary()
    print(f"[QUOTA BEFORE] GPU used={quota_before['resources']['GPU']['used_hours']}h", flush=True)

    meta_info = stage_local_artifacts()
    print(
        f"[STAGE] 60 puzzles verified | init_141439 total={meta_info['init_1000_ops']} "
        f"| bench60_init={meta_info['bench60_init_ops']} ops | pk48={meta_info['bench60_pk48']}",
        flush=True,
    )
    for sm in meta_info["shards"]:
        print(
            f"  shard_{sm['shard_index']:02d}: n={len(sm['puzzle_ids'])} "
            f"(lt56={len(sm['lt56_ids'])}, ge56={len(sm['ge56_ids'])}) "
            f"init_ops={sm['init_ops']} pk48={sm['pk48_count']}",
            flush=True,
        )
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
            includes=["cpp", "warmstart", "shards", "triwalk_v7_h2h_worker.py"],
            workspace_root=SNAP_DIR,
        )
        print(
            f"[PKG] staged {staged['file_count']} files, {staged['tar_bytes']/1e3:.1f} KB, "
            f"sha256={staged['tar_sha256'][:16]}...",
            flush=True,
        )
        pushed = push_private_dataset(
            stage_dir=Path(str(staged["stage_dir"])),
            dataset_ref=dataset_ref,
            version_notes="Clean-room Triwalk v7 (exact_d2_bilin.hpp Move 17) vs Triwalk v6 matched 60-puzzle H2H",
            wait_ready=True,
            wait_timeout=240,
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

    GEN_DIR.mkdir(parents=True, exist_ok=True)
    import kaggle
    api = kaggle.api

    manifest_path = RUN_DIR / "batch_manifest.json"
    existing_workers = {}
    if only_shards is not None and manifest_path.exists():
        prev_m = json.loads(manifest_path.read_text(encoding="utf-8"))
        for pw in prev_m.get("workers", []):
            existing_workers[int(pw["shard_index"])] = pw

    workers = []
    for sm in meta_info["shards"]:
        si = sm["shard_index"]
        if only_shards is not None and si not in only_shards:
            if si in existing_workers:
                workers.append(existing_workers[si])
                print(f"[KEEP] shard_{si:02d} (completed={existing_workers[si].get('completed')})", flush=True)
            continue
        slug_tail = f"{KERNEL_PREFIX}-{si:02d}"
        kernel_ref = f"{username}/{slug_tail}"
        title = slugify_title_from_slug(slug_tail)
        wdir = GEN_DIR / f"worker_{si:02d}"
        wdir.mkdir(parents=True, exist_ok=True)

        worker_cfg = {
            "batch_id": BATCH_ID,
            "shard_index": si,
            "num_shards": NUM_SHARDS,
            "split": "scored",
            "puzzle_ids": sm["puzzle_ids"],
            "mode": "cpu",
            "threads": 4,
            "time_budget_sec": 5400,
            "build_timeout_sec": 300,
            "competition_slug": COMPETITION_SLUG,
            "dataset_ref": dataset_ref,
            "build_cmd": "true",
            "run_cmd": "python3 /tmp/santa_work/triwalk_v7_h2h_worker.py {shard_spec}",
        }
        (wdir / "worker.py").write_text(render_worker_script(worker_cfg), encoding="utf-8")

        kmeta = {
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
        enforce_private_kernel_metadata(kmeta)
        (wdir / "kernel-metadata.json").write_text(json.dumps(kmeta, indent=2) + "\n", encoding="utf-8")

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
            f"[PUSHED] {kernel_ref} v{ver} private={smeta['is_private']} "
            f"gpu={smeta['enable_gpu']} net={smeta['enable_internet']} "
            f"n={len(sm['puzzle_ids'])} ops={sm['init_ops']}",
            flush=True,
        )
        workers.append({
            "shard_index": si,
            "kernel_ref": kernel_ref,
            "worker_dir": str(wdir),
            "version_number": ver,
            "server_metadata": smeta,
            "puzzle_ids": sm["puzzle_ids"],
            "lt56_ids": sm["lt56_ids"],
            "ge56_ids": sm["ge56_ids"],
            "init_ops": sm["init_ops"],
            "pushed_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "completed": False,
            "failed": False,
        })

    manifest = {
        "batch_id": BATCH_ID,
        "dataset_ref": dataset_ref,
        "output_dir": str(RUN_DIR),
        "total_puzzles": 60,
        "bench60_init_ops": meta_info["bench60_init_ops"],
        "bench60_pk48": meta_info["bench60_pk48"],
        "init_1000_ops": meta_info["init_1000_ops"],
        "quota_before": quota_before,
        "package_info": pkg_info,
        "workers": workers,
    }
    manifest_path = RUN_DIR / "batch_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[MANIFEST] {manifest_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
