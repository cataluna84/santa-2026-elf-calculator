#!/usr/bin/env python3
"""Stage 20-puzzle multi-band benchmark suite, push strictly PRIVATE Kaggle dataset
cataluna84/santa-2026-cf-pairhub-dev, and launch 2 strictly PRIVATE Kaggle CPU kernels
(0.000h GPU quota, enable_internet=False, server-verified is_private=True):
  - Shard 00: ASan+UBSan unit tests + cf_cold (45s/p) + cf_warm (45s/p) + Triwalk v6 polish from cold & warm (45s/p)
  - Shard 01: cf_cold (45s/p) + cf_warm (45s/p) + Triwalk v6 polish from cold & warm (45s/p)
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
import time
from pathlib import Path
from typing import Dict, List, Sequence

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

DATASET_SLUG = "santa-2026-cf-pairhub-dev"
DATASET_TITLE = "Santa 2026 CF Pairhub Dev"
BATCH_ID = "cf_pairhub_bench20"
NUM_SHARDS = 2

RUN_DIR = WORKSPACE_ROOT / "runs/cf_pairhub"
SNAP_DIR = WORKSPACE_ROOT / "kaggle_ops/staging/cf_pairhub_dev_snapshot"
GEN_DIR = DEFAULT_GENERATED_DIR / BATCH_ID
INIT_SRC = WORKSPACE_ROOT / "submissions/cleanroom_wave8_current.csv"
INIT_DST = RUN_DIR / "init_141880.csv"

# Balanced 20-puzzle multi-band benchmark suite (10 per shard; 6 <56b + 4 >=56b per shard)
BENCH20_SHARDS: List[List[str]] = [
    [
        # <56b (6): 3 ind 40b, 2 ind 50b, 1 mix 55b
        "scored_0703", "scored_0239", "scored_0765",
        "scored_0837", "scored_0702", "scored_0037",
        # >=56b (4): 3 ind 60b >0.9, 1 mix 60b
        "scored_0255", "scored_0982", "scored_0051", "scored_0119",
    ],
    [
        # <56b (6): 2 ind 40b, 3 ind 50b, 1 mix 53b
        "scored_0724", "scored_0544",
        "scored_0905", "scored_0661", "scored_1000", "scored_0671",
        # >=56b (4): 3 ind 60b >0.9, 1 mix 60b
        "scored_0728", "scored_0848", "scored_0218", "scored_0819",
    ],
]

BAND_MAP: Dict[str, str] = {
    "scored_0703": "ind_40b", "scored_0724": "ind_40b", "scored_0239": "ind_40b",
    "scored_0544": "ind_40b", "scored_0765": "ind_40b",
    "scored_0837": "ind_50b", "scored_0905": "ind_50b", "scored_0702": "ind_50b",
    "scored_0661": "ind_50b", "scored_1000": "ind_50b",
    "scored_0255": "ind_60b", "scored_0728": "ind_60b", "scored_0982": "ind_60b",
    "scored_0848": "ind_60b", "scored_0051": "ind_60b", "scored_0218": "ind_60b",
    "scored_0037": "mix_46_60b", "scored_0671": "mix_46_60b",
    "scored_0119": "mix_46_60b", "scored_0819": "mix_46_60b",
}

WORKER_RUNNER_SRC = r'''#!/usr/bin/env python3
"""Remote Kaggle CPU worker for CF-PairHub (TASK-57):
  Stage 0: Compile cf_pairhub & triwalk_v6 (-O3 -std=c++20 -Wall -Wextra -Wpedantic -Werror).
           On shard 00, compile & run ASan+UBSan ./test_cf_pairhub_asan FIRST!
  Stage 1: Mode 1 cf_cold (45s/p, 4 threads) -> shard_cf_cold.csv
  Stage 2: Mode 2 cf_warm (45s/p, 4 threads, init=init_141880.csv) -> shard_cf_warm.csv
  Stage 3A: Triwalk v6 polish from cf_cold (45s/p, 4 threads, pool=cold,warm,init;
            --no-mitm3 --no-internal-lll --no-midtree-rr on >=56b) -> shard_cf_tw6_from_cold.csv
  Stage 3B: Triwalk v6 polish from cf_warm (45s/p, 4 threads, pool=cold,warm,init;
            --no-mitm3 --no-internal-lll --no-midtree-rr on >=56b) -> shard_cf_tw6_from_warm.csv
"""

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


def run_tw6_split(
    v6_bin: Path,
    puzzles_csv: Path,
    init_csv: Path,
    pool_csvs: str,
    lt56_ids_file: Path,
    ge56_ids_file: Path,
    all_ids: list[str],
    out_csv: Path,
    log_path: Path,
    work_dir: Path,
    env: dict,
    threads: int,
    seed: int,
    sec_per_p: int = 45,
) -> tuple[int, float, dict[str, str]]:
    t0 = time.perf_counter()
    logs = []
    merged: dict[str, str] = {}
    rc_all = 0

    for tag, idf, extra_flags in [
        ("lt56", lt56_ids_file, []),
        ("ge56", ge56_ids_file, ["--no-mitm3", "--no-internal-lll", "--no-midtree-rr"]),
    ]:
        sub_ids = [ln.strip() for ln in idf.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if not sub_ids:
            continue
        sub_csv = work_dir / f"tw6_{out_csv.stem}_{tag}.csv"
        sub_dir = work_dir / f"tw6_{out_csv.stem}_{tag}_dir"
        sub_dir.mkdir(parents=True, exist_ok=True)
        cmd = [
            str(v6_bin),
            "--puzzles", str(puzzles_csv),
            "--init", str(init_csv),
            "--pool-csvs", pool_csvs,
            "--ids", str(idf),
            "--seconds-per-puzzle", str(sec_per_p),
            "--threads", str(threads),
            "--seed", str(seed + (10 if tag == "ge56" else 0)),
            "--out-dir", str(sub_dir),
            "--out-csv", str(sub_csv),
        ] + extra_flags
        rc, to, dt, out, err = run_cmd(cmd, work_dir, env, timeout=1800)
        logs.append(f"=== {tag} ===\n$ {' '.join(cmd)}\nrc={rc} to={to} dt={dt}s\n{out}\n{err}\n")
        if rc != 0 or to:
            rc_all = rc if rc != 0 else 124
        sub_map = load_csv_map(sub_csv)
        merged.update(sub_map)

    log_path.write_text("\n".join(logs), encoding="utf-8")
    # Fill any missing from init_csv safely (should never happen if rc_all == 0)
    init_map = load_csv_map(init_csv)
    for pid in all_ids:
        if pid not in merged and pid in init_map:
            merged[pid] = init_map[pid]
    write_csv_ordered(out_csv, all_ids, merged)
    return rc_all, round(time.perf_counter() - t0, 2), merged


def main() -> int:
    t_total = time.perf_counter()
    if len(sys.argv) < 2:
        print("Usage: cf_pairhub_worker.py <shard_spec.json>", file=sys.stderr)
        return 2

    spec = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    si = int(spec["shard_index"])
    all_ids = list(spec["puzzle_ids"])
    work_dir = Path(spec["work_dir"])
    output_dir = Path(spec["output_dir"])
    threads = int(spec.get("threads", 4))
    puzzles_csv = find_puzzles_csv(spec.get("puzzles_csv"))
    output_dir.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = str(threads)

    init_csv = work_dir / "warmstart/init_141880.csv"
    ids_file = work_dir / f"shards/shard_{si:02d}_ids.txt"
    lt56_file = work_dir / f"shards/shard_{si:02d}_lt56.txt"
    ge56_file = work_dir / f"shards/shard_{si:02d}_ge56.txt"

    # =========================================================================
    # Stage 0: Strict 0-warning compilation + ASan/UBSan unit tests (shard 00)
    # =========================================================================
    cf_dir = work_dir / "cpp/cf_pairhub"
    v6_dir = work_dir / "cpp/triwalk_v6"
    cf_bin = work_dir / "cf_pairhub"
    v6_bin = work_dir / "triwalk_v6"
    asan_bin = work_dir / "test_cf_pairhub_asan"

    build_logs = []
    cf_cmd = [
        "g++", "-O3", "-std=c++20", "-march=native", "-fopenmp", "-pthread",
        "-Wall", "-Wextra", "-Wpedantic", "-Werror",
        "-o", str(cf_bin), "main.cpp",
    ]
    cf_rc, _, cf_dt, cf_out, cf_err = run_cmd(cf_cmd, cf_dir, env, 300)
    build_logs.append(f"$ {' '.join(cf_cmd)}\nrc={cf_rc} dt={cf_dt}s\n{cf_out}\n{cf_err}\n")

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
    if si == 0:
        asan_cmd = [
            "g++", "-O1", "-g", "-std=c++20", "-fopenmp", "-pthread",
            "-fsanitize=address,undefined", "-fno-omit-frame-pointer",
            "-Wall", "-Wextra", "-Wpedantic", "-Werror",
            "-o", str(asan_bin), "test_cf_pairhub.cpp",
        ]
        asan_rc, _, asan_dt, asan_out, asan_err = run_cmd(asan_cmd, cf_dir, env, 300)
        build_logs.append(f"$ {' '.join(asan_cmd)}\nrc={asan_rc} dt={asan_dt}s\n{asan_out}\n{asan_err}\n")

    (output_dir / f"shard_{si:02d}_build.log").write_text("\n".join(build_logs), encoding="utf-8")
    print(f"[Stage 0 s{si:02d}] cf_rc={cf_rc} ({cf_dt}s) v6_rc={v6_rc} ({v6_dt}s) asan_build_rc={asan_rc}", flush=True)
    if cf_rc != 0 or v6_rc != 0 or asan_rc != 0:
        print("\n".join(build_logs)[-4000:], flush=True)
        raise RuntimeError(f"Build failed: cf={cf_rc}, v6={v6_rc}, asan={asan_rc}")

    if si == 0:
        t_cmd = [str(asan_bin), str(puzzles_csv)]
        asan_test_rc, asan_to, asan_test_dt, t_out, t_err = run_cmd(t_cmd, work_dir, env, 300)
        (output_dir / "shard_00_asan_test.log").write_text(
            f"$ {' '.join(t_cmd)}\nrc={asan_test_rc} to={asan_to} dt={asan_test_dt}s\n{t_out}\n{t_err}\n",
            encoding="utf-8",
        )
        print(f"[Stage 0 ASan/UBSan] rc={asan_test_rc} to={asan_to} dt={asan_test_dt}s\n{t_out}", flush=True)
        if asan_test_rc != 0 or asan_to:
            print(t_err[-3000:], flush=True)
            raise RuntimeError(f"ASan/UBSan unit tests failed: rc={asan_test_rc} to={asan_to}")

    # =========================================================================
    # Stage 1: Mode 1 — Pure Cold-Start Recursive CF-PairHub (45s/p, 4 threads)
    # =========================================================================
    cold_csv = output_dir / "shard_cf_cold.csv"
    cold_json = output_dir / "shard_cf_cold_stats.json"
    cold_cmd = [
        str(cf_bin),
        "--puzzles", str(puzzles_csv),
        "--ids", str(ids_file),
        "--mode", "cold",
        "--seconds-per-puzzle", "45",
        "--threads", str(threads),
        "--seed", str(5700 + si),
        "--out-csv", str(cold_csv),
        "--out-json", str(cold_json),
    ]
    c_rc, c_to, c_dt, c_out, c_err = run_cmd(cold_cmd, work_dir, env, 1200)
    (output_dir / f"shard_{si:02d}_cf_cold.log").write_text(
        f"$ {' '.join(cold_cmd)}\nrc={c_rc} to={c_to} dt={c_dt}s\n{c_out}\n{c_err}\n",
        encoding="utf-8",
    )
    print(f"[Stage 1 cf_cold s{si:02d}] rc={c_rc} to={c_to} dt={c_dt}s\n{c_out}", flush=True)
    if c_rc != 0 or c_to:
        raise RuntimeError(f"cf_cold failed: rc={c_rc} to={c_to}")

    # =========================================================================
    # Stage 2: Mode 2 — Warm-Start Pair-Rip CF-PairHub (45s/p, 4 threads)
    # =========================================================================
    warm_csv = output_dir / "shard_cf_warm.csv"
    warm_json = output_dir / "shard_cf_warm_stats.json"
    warm_cmd = [
        str(cf_bin),
        "--puzzles", str(puzzles_csv),
        "--ids", str(ids_file),
        "--mode", "warm",
        "--init-csv", str(init_csv),
        "--seconds-per-puzzle", "45",
        "--threads", str(threads),
        "--seed", str(5800 + si),
        "--out-csv", str(warm_csv),
        "--out-json", str(warm_json),
    ]
    w_rc, w_to, w_dt, w_out, w_err = run_cmd(warm_cmd, work_dir, env, 1200)
    (output_dir / f"shard_{si:02d}_cf_warm.log").write_text(
        f"$ {' '.join(warm_cmd)}\nrc={w_rc} to={w_to} dt={w_dt}s\n{w_out}\n{w_err}\n",
        encoding="utf-8",
    )
    print(f"[Stage 2 cf_warm s{si:02d}] rc={w_rc} to={w_to} dt={w_dt}s\n{w_out}", flush=True)
    if w_rc != 0 or w_to:
        raise RuntimeError(f"cf_warm failed: rc={w_rc} to={w_to}")

    # =========================================================================
    # Stage 3A & 3B: Triwalk v6 Polish (45s/p, 4 threads, pool=cold,warm,init)
    # =========================================================================
    pool_csvs = f"{cold_csv},{warm_csv},{init_csv}"
    tw_cold_csv = output_dir / "shard_cf_tw6_from_cold.csv"
    tw_warm_csv = output_dir / "shard_cf_tw6_from_warm.csv"

    twc_rc, twc_dt, twc_map = run_tw6_split(
        v6_bin, puzzles_csv, cold_csv, pool_csvs, lt56_file, ge56_file, all_ids,
        tw_cold_csv, output_dir / f"shard_{si:02d}_tw6_from_cold.log",
        work_dir, env, threads, seed=5900 + si, sec_per_p=45,
    )
    print(f"[Stage 3A tw6_from_cold s{si:02d}] rc={twc_rc} dt={twc_dt}s", flush=True)

    tww_rc, tww_dt, tww_map = run_tw6_split(
        v6_bin, puzzles_csv, warm_csv, pool_csvs, lt56_file, ge56_file, all_ids,
        tw_warm_csv, output_dir / f"shard_{si:02d}_tw6_from_warm.log",
        work_dir, env, threads, seed=6000 + si, sec_per_p=45,
    )
    print(f"[Stage 3B tw6_from_warm s{si:02d}] rc={tww_rc} dt={tww_dt}s", flush=True)

    init_map = load_csv_map(init_csv)
    cold_map = load_csv_map(cold_csv)
    warm_map = load_csv_map(warm_csv)

    init_tot = sum(prog_len(init_map[p]) for p in all_ids)
    cold_tot = sum(prog_len(cold_map[p]) for p in all_ids)
    warm_tot = sum(prog_len(warm_map[p]) for p in all_ids)
    twc_tot = sum(prog_len(twc_map[p]) for p in all_ids)
    tww_tot = sum(prog_len(tww_map[p]) for p in all_ids)
    best_tot = sum(
        min(prog_len(init_map[p]), prog_len(cold_map[p]), prog_len(warm_map[p]),
            prog_len(twc_map[p]), prog_len(tww_map[p]))
        for p in all_ids
    )

    summary = {
        "shard_index": si,
        "puzzle_ids": all_ids,
        "asan_test_rc": asan_test_rc,
        "asan_test_dt": asan_test_dt,
        "cf_cold_rc": c_rc,
        "cf_cold_dt": c_dt,
        "cf_warm_rc": w_rc,
        "cf_warm_dt": w_dt,
        "tw6_from_cold_rc": twc_rc,
        "tw6_from_cold_dt": twc_dt,
        "tw6_from_warm_rc": tww_rc,
        "tw6_from_warm_dt": tww_dt,
        "init_ops": init_tot,
        "cf_cold_ops": cold_tot,
        "cf_warm_ops": warm_tot,
        "tw6_from_cold_ops": twc_tot,
        "tw6_from_warm_ops": tww_tot,
        "monotone_best_ops": best_tot,
        "delta_vs_init": best_tot - init_tot,
        "total_wall_sec": round(time.perf_counter() - t_total, 2),
    }
    (output_dir / f"shard_{si:02d}_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"[DONE s{si:02d}] init={init_tot} cold={cold_tot} warm={warm_tot}({warm_tot-init_tot:+d}) "
        f"tw6_cold={twc_tot} tw6_warm={tww_tot} best={best_tot}({best_tot-init_tot:+d}) "
        f"wall={summary['total_wall_sec']}s",
        flush=True,
    )
    return 0 if (c_rc == 0 and w_rc == 0 and twc_rc == 0 and tww_rc == 0) else 1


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


def stage_local_artifacts() -> dict:
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    shards_dir = RUN_DIR / "shards"
    shards_dir.mkdir(parents=True, exist_ok=True)

    # 1. Snapshot cleanroom_wave8_current.csv -> runs/cf_pairhub/init_141880.csv
    shutil.copy2(INIT_SRC, INIT_DST)
    init_map = load_csv_map(INIT_DST)
    total_1000 = sum(len(json.loads(p)) for p in init_map.values())
    assert len(init_map) == 1000 and total_1000 == 141880, f"Unexpected store head: n={len(init_map)} ops={total_1000}"

    all_ids = [pid for sh in BENCH20_SHARDS for pid in sh]
    assert len(all_ids) == 20 and len(set(all_ids)) == 20
    (RUN_DIR / "bench20_ids.txt").write_text("\n".join(all_ids) + "\n", encoding="utf-8")

    # Verify all 20 warm-start rows locally (single-threaded lightweight check)
    puzzles = load_puzzles(WORKSPACE_ROOT / "data/puzzles.csv")
    shard_infos = []
    for si, pids in enumerate(BENCH20_SHARDS):
        lt56 = []
        ge56 = []
        s_ops = 0
        for pid in pids:
            pz = puzzles[pid]
            vr = verify_program(pz, init_map[pid], program_json=init_map[pid])
            if not vr.valid:
                raise RuntimeError(f"Warm-start invalid on {pid}: {vr.error}")
            s_ops += vr.length
            mb = max(pz.targets).bit_length()
            if mb >= 56:
                ge56.append(pid)
            else:
                lt56.append(pid)
        (shards_dir / f"shard_{si:02d}_ids.txt").write_text("\n".join(pids) + "\n", encoding="utf-8")
        (shards_dir / f"shard_{si:02d}_lt56.txt").write_text("\n".join(lt56) + "\n", encoding="utf-8")
        (shards_dir / f"shard_{si:02d}_ge56.txt").write_text("\n".join(ge56) + "\n", encoding="utf-8")
        shard_infos.append({
            "shard_index": si,
            "puzzle_ids": pids,
            "lt56_ids": lt56,
            "ge56_ids": ge56,
            "init_ops": s_ops,
        })

    # 2. Clean-room staging snapshot (NO competition puzzles.csv — comes from competition_sources!)
    if SNAP_DIR.exists():
        shutil.rmtree(SNAP_DIR)
    for sub in ("cpp/include", "cpp/scheduler", "cpp/cf_pairhub", "cpp/triwalk_v6", "warmstart", "shards"):
        (SNAP_DIR / sub).mkdir(parents=True, exist_ok=True)

    shutil.copy2(WORKSPACE_ROOT / "cpp/include/verifier.hpp", SNAP_DIR / "cpp/include/verifier.hpp")
    shutil.copy2(WORKSPACE_ROOT / "cpp/scheduler/reg_sched.hpp", SNAP_DIR / "cpp/scheduler/reg_sched.hpp")

    for p in sorted((WORKSPACE_ROOT / "cpp/cf_pairhub").iterdir()):
        if p.is_file() and p.suffix in (".hpp", ".cpp", "") and p.name != "cf_pairhub":
            if p.name == "Makefile" or p.suffix in (".hpp", ".cpp"):
                shutil.copy2(p, SNAP_DIR / "cpp/cf_pairhub" / p.name)

    v6_src = WORKSPACE_ROOT / "cpp/triwalk_v6"
    for fname in (
        "Makefile", "io.hpp", "value_set.hpp", "factor_collapse.hpp", "cross_merge.hpp",
        "rebuilder.hpp", "hub_insert.hpp", "memetic_cross.hpp", "seeder.hpp",
        "mitm3_local.hpp", "internal_lll_hub.hpp", "midtree_rr.hpp",
        "engine.hpp", "triwalk_cli.cpp",
    ):
        shutil.copy2(v6_src / fname, SNAP_DIR / "cpp/triwalk_v6" / fname)

    write_csv_rows(
        SNAP_DIR / "warmstart/init_141880.csv",
        [(pid, init_map[pid]) for pid in all_ids],
    )
    for sf in sorted(shards_dir.glob("shard_*")):
        shutil.copy2(sf, SNAP_DIR / "shards" / sf.name)

    runner_p = SNAP_DIR / "cf_pairhub_worker.py"
    runner_p.write_text(WORKER_RUNNER_SRC, encoding="utf-8")
    runner_p.chmod(0o755)

    return {
        "batch_id": BATCH_ID,
        "dataset_slug": DATASET_SLUG,
        "all_ids": all_ids,
        "band_map": BAND_MAP,
        "init_1000_ops": total_1000,
        "bench20_init_ops": sum(s["init_ops"] for s in shard_infos),
        "shards": shard_infos,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage-only", action="store_true")
    ap.add_argument("--skip-package", action="store_true")
    args = ap.parse_args()

    quota_before = get_quota_summary()
    print(f"[QUOTA BEFORE] GPU used={quota_before['resources']['GPU']['used_hours']}h", flush=True)

    meta_info = stage_local_artifacts()
    print(
        f"[STAGE] 20 puzzles verified | init_141880 total={meta_info['init_1000_ops']} "
        f"| bench20_init={meta_info['bench20_init_ops']} ops",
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
            includes=["cpp", "warmstart", "shards", "cf_pairhub_worker.py"],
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
            version_notes="Clean-room CF-PairHub (Mode 1 cold recursive + Mode 2 warm pair-rip + 3D LLL) + Triwalk v6 bench20",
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

    workers = []
    for ss in meta_info["shards"]:
        si = int(ss["shard_index"])
        pids = ss["puzzle_ids"]
        slug_tail = f"santa-2026-cf-pairhub-bench-{si:02d}"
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
            "time_budget_sec": 3600,
            "build_timeout_sec": 300,
            "competition_slug": COMPETITION_SLUG,
            "dataset_ref": dataset_ref,
            "build_cmd": "true",
            "run_cmd": "python3 /tmp/santa_work/cf_pairhub_worker.py {shard_spec}",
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
            f"[PUSHED s{si:02d}] {kernel_ref} v{ver} private={smeta['is_private']} "
            f"gpu={smeta['enable_gpu']} net={smeta['enable_internet']} n={len(pids)} ops={ss['init_ops']}",
            flush=True,
        )
        workers.append({
            "shard_index": si,
            "kernel_ref": kernel_ref,
            "worker_dir": str(wdir),
            "version_number": ver,
            "server_metadata": smeta,
            "puzzle_ids": pids,
            "init_ops": ss["init_ops"],
            "pushed_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "completed": False,
            "failed": False,
        })

    manifest = {
        "batch_id": BATCH_ID,
        "dataset_ref": dataset_ref,
        "output_dir": str(RUN_DIR),
        "total_puzzles": 20,
        "bench20_init_ops": meta_info["bench20_init_ops"],
        "band_map": BAND_MAP,
        "quota_before": quota_before,
        "package_info": pkg_info,
        "workers": workers,
    }
    mpath = RUN_DIR / "batch_manifest.json"
    mpath.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[MANIFEST] saved to {mpath}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
