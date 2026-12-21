#!/usr/bin/env python3
"""Stage 60-puzzle strict matched benchmark (20 hardest 56-60b ind pk46-48 heavy +
20 hardest 46-55b ind+mix + 20 hardest shared+mult), push strictly PRIVATE Kaggle dataset
cataluna84/santa-2026-triwalk-v9-dev, and launch 2 concurrent strictly PRIVATE Kaggle
4-core CPU kernels (enable_gpu=False, 0.000h GPU quota, enable_internet=False,
server-verified is_private=True):
  - Shard 0 Stage 0 (fail-fast):
      Strict -Wall -Wextra -Wpedantic -Werror compilation of triwalk_v9, triwalk_v8,
      and test_triwalk_v9_asan + full ASan+UBSan ./test_triwalk_v9_asan run.
  - Shard 1 Stage 0:
      Strict -Wall -Wextra -Wpedantic -Werror compilation of triwalk_v9 and triwalk_v8.
  - Stages 1-2 (both shards, 30 puzzles/shard -> 60 puzzles total, 60s/p, 4 threads,
    identical seeds, warm-start snapshot, and diverse parent pools):
      1. v8_control   : frozen cpp/triwalk_v8 (production flags)
      2. v9_treatment : clean-room cpp/triwalk_v9 (17E + 17F + Move 19 soft-reg-cap<=52
                        + --no-move18 --no-17d --no-hub-insert on >=40b ind+mix,
                        kept ON for shared+mult)
"""

from __future__ import annotations

import argparse
import csv
import hashlib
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

DATASET_SLUG = "santa-2026-triwalk-v9-dev"
DATASET_TITLE = "Santa 2026 Triwalk v9 Dev"
KERNEL_PREFIX = "santa-2026-triwalk-v9-h2h60-s"
BATCH_ID = "triwalk_v9_h2h60"
NUM_SHARDS = 2

RUN_DIR = WORKSPACE_ROOT / "runs/triwalk_v9_h2h60"
SNAP_DIR = WORKSPACE_ROOT / "kaggle_ops/staging/triwalk_v9_dev_snapshot"
GEN_DIR = DEFAULT_GENERATED_DIR / BATCH_ID
INIT_SRC = WORKSPACE_ROOT / "submissions/cleanroom_wave8_current.csv"
INIT_DST = RUN_DIR / "init_snapshot.csv"

DIVERSE_POOL_SOURCES = [
    ("pool_wave7.csv", WORKSPACE_ROOT / "submissions/cleanroom_wave7_current.csv"),
    ("pool_wave6.csv", WORKSPACE_ROOT / "submissions/cleanroom_wave6_current.csv"),
    ("pool_tw7.csv", WORKSPACE_ROOT / "runs/kaggle_tw7_indmix474/tw7_indmix474_best.csv"),
    ("pool_cpsat_w11.csv", WORKSPACE_ROOT / "runs/kaggle_cpsat_wave11/w11_250_cpsat_only.csv"),
    ("pool_bmitm_v3.csv", WORKSPACE_ROOT / "runs/kaggle_bmitm_v3/im474_bmitm_v3_60s_raw.csv"),
    ("pool_gpu_v2.csv", WORKSPACE_ROOT / "runs/kaggle_gpu_synth_v2_60b/im137_v2_60b_best.csv"),
]

WORKER_RUNNER_SRC = r'''#!/usr/bin/env python3
"""Remote Kaggle 4-core CPU worker for Triwalk v9 vs v8 strict matched 60-puzzle H2H (TASK-73)."""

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


def run_solver_strata(
    bin_path: Path,
    label: str,
    is_v9: bool,
    puzzles_csv: Path,
    init_csv: Path,
    pool_csvs: list[Path],
    stratum_files: list[tuple[str, Path, int]],
    all_ids: list[str],
    out_csv: Path,
    output_dir: Path,
    work_dir: Path,
    env: dict,
    threads: int,
    sec_per_p: int = 60,
) -> tuple[int, float, dict[str, str], dict]:
    t0 = time.perf_counter()
    logs = []
    merged: dict[str, str] = {}
    sub_summaries: dict[str, dict] = {}
    rc_all = 0
    pool_arg = ",".join(str(p) for p in pool_csvs if p.is_file())

    for tag, idf, seed in stratum_files:
        sub_ids = [ln.strip() for ln in idf.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if not sub_ids:
            continue

        if tag == "ind_56_60":
            extra_flags = ["--no-mitm3", "--no-internal-lll", "--no-midtree-rr"]
            if is_v9:
                extra_flags += ["--no-move18", "--no-17d", "--no-hub-insert"]
        elif tag == "ind_mix_46_55":
            extra_flags = ["--no-mitm3", "--no-internal-lll"]
            if is_v9:
                extra_flags += ["--no-move18", "--no-17d", "--no-hub-insert"]
        else:
            # shared_mult: keep Move 18, 17D, hub_insert, mitm3, internal-lll, midtree-rr ON!
            extra_flags = []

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
            "--seed", str(seed),
            "--out-dir", str(sub_dir),
            "--out-csv", str(sub_csv),
        ]
        if pool_arg:
            cmd += ["--pool-csvs", pool_arg]
        cmd += extra_flags

        rc, to, dt, out, err = run_cmd(cmd, work_dir, env, timeout=3600)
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
        print("Usage: triwalk_v9_h2h_worker.py <shard_spec.json>", file=sys.stderr)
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

    init_csv = work_dir / "warmstart/init_snapshot.csv"
    pool_dir = work_dir / "pools"
    pool_csvs = sorted(pool_dir.glob("pool_*.csv")) if pool_dir.is_dir() else []

    s_tag = f"s{shard_idx}"
    stratum_files = [
        ("ind_56_60",     work_dir / f"shards/{s_tag}_ind_56_60.txt",     9100 + shard_idx * 100),
        ("ind_mix_46_55", work_dir / f"shards/{s_tag}_ind_mix_46_55.txt", 9110 + shard_idx * 100),
        ("shared_mult",   work_dir / f"shards/{s_tag}_shared_mult.txt",   9120 + shard_idx * 100),
    ]

    # =========================================================================
    # Stage 0: Strict -Wall -Wextra -Wpedantic -Werror compilation
    #          + ASan/UBSan unit tests FIRST on Shard 0 (fail-fast!)
    # =========================================================================
    v9_dir = work_dir / "cpp/triwalk_v9"
    v8_dir = work_dir / "cpp/triwalk_v8"
    v9_bin = work_dir / "triwalk_v9"
    v8_bin = work_dir / "triwalk_v8"
    asan_bin = work_dir / "test_triwalk_v9_asan"

    build_logs = []
    v9_cmd = [
        "g++", "-O3", "-std=c++20", "-march=native", "-fopenmp", "-pthread",
        "-Wall", "-Wextra", "-Wpedantic", "-Werror",
        "-o", str(v9_bin), "triwalk_cli.cpp",
    ]
    v9_rc, _, v9_dt, v9_out, v9_err = run_cmd(v9_cmd, v9_dir, env, 300)
    build_logs.append(f"$ {' '.join(v9_cmd)}\nrc={v9_rc} dt={v9_dt}s\n{v9_out}\n{v9_err}\n")

    v8_cmd = [
        "g++", "-O3", "-std=c++20", "-march=native", "-fopenmp", "-pthread",
        "-Wall", "-Wextra", "-Wpedantic", "-Werror",
        "-o", str(v8_bin), "triwalk_cli.cpp",
    ]
    v8_rc, _, v8_dt, v8_out, v8_err = run_cmd(v8_cmd, v8_dir, env, 300)
    build_logs.append(f"$ {' '.join(v8_cmd)}\nrc={v8_rc} dt={v8_dt}s\n{v8_out}\n{v8_err}\n")

    asan_rc = 0
    asan_dt = 0.0
    asan_test_rc = 0
    asan_test_dt = 0.0
    if shard_idx == 0:
        asan_cmd = [
            "g++", "-O1", "-g", "-std=c++20", "-fopenmp", "-pthread",
            "-fsanitize=address,undefined", "-fno-omit-frame-pointer",
            "-Wall", "-Wextra", "-Wpedantic", "-Werror",
            "-o", str(asan_bin), "test_triwalk.cpp",
        ]
        asan_rc, _, asan_dt, asan_out, asan_err = run_cmd(asan_cmd, v9_dir, env, 300)
        build_logs.append(f"$ {' '.join(asan_cmd)}\nrc={asan_rc} dt={asan_dt}s\n{asan_out}\n{asan_err}\n")

    (output_dir / "build.log").write_text("\n".join(build_logs), encoding="utf-8")
    print(
        f"[Stage 0 Build s{shard_idx}] v9_rc={v9_rc}({v9_dt}s) v8_rc={v8_rc}({v8_dt}s) asan_rc={asan_rc}({asan_dt}s)",
        flush=True,
    )
    if v9_rc != 0 or v8_rc != 0 or asan_rc != 0:
        print("\n".join(build_logs)[-5000:], flush=True)
        raise RuntimeError(f"Build failed: v9={v9_rc}, v8={v8_rc}, asan={asan_rc}")

    if shard_idx == 0:
        t_cmd = [str(asan_bin)]
        asan_test_rc, asan_to, asan_test_dt, t_out, t_err = run_cmd(t_cmd, work_dir, env, 480)
        (output_dir / "asan_test.log").write_text(
            f"$ {' '.join(t_cmd)}\nrc={asan_test_rc} to={asan_to} dt={asan_test_dt}s\n{t_out}\n{t_err}\n",
            encoding="utf-8",
        )
        print(f"[Stage 0 ASan+UBSan] rc={asan_test_rc} to={asan_to} dt={asan_test_dt}s\n{t_out}", flush=True)
        if asan_test_rc != 0 or asan_to:
            print(t_err[-4000:], flush=True)
            raise RuntimeError(f"ASan+UBSan unit tests failed: rc={asan_test_rc} to={asan_to}")

    # =========================================================================
    # Stage 1: v8_control (60s/p, 4 threads, identical seeds & parent pools)
    # =========================================================================
    v8_csv = output_dir / "v8_control.csv"
    v8_run_rc, v8_run_dt, v8_map, v8_sums = run_solver_strata(
        v8_bin, "v8_control", False, puzzles_csv, init_csv, pool_csvs,
        stratum_files, all_ids, v8_csv, output_dir, work_dir, env, threads, sec_per_p=60,
    )

    # =========================================================================
    # Stage 2: v9_treatment (60s/p, 4 threads, IDENTICAL seeds & parent pools)
    # =========================================================================
    v9_csv = output_dir / "v9_treatment.csv"
    v9_run_rc, v9_run_dt, v9_map, v9_sums = run_solver_strata(
        v9_bin, "v9_treatment", True, puzzles_csv, init_csv, pool_csvs,
        stratum_files, all_ids, v9_csv, output_dir, work_dir, env, threads, sec_per_p=60,
    )

    init_map = load_csv_map(init_csv)
    init_tot = sum(prog_len(init_map[p]) for p in all_ids)
    v8_tot = sum(prog_len(v8_map[p]) for p in all_ids)
    v9_tot = sum(prog_len(v9_map[p]) for p in all_ids)
    best_tot = sum(min(prog_len(init_map[p]), prog_len(v8_map[p]), prog_len(v9_map[p])) for p in all_ids)

    summary = {
        "shard_index": shard_idx,
        "puzzle_ids": all_ids,
        "asan_test_rc": asan_test_rc,
        "asan_test_dt": asan_test_dt,
        "v8_run_rc": v8_run_rc,
        "v8_run_dt": v8_run_dt,
        "v9_run_rc": v9_run_rc,
        "v9_run_dt": v9_run_dt,
        "init_ops": init_tot,
        "v8_ops": v8_tot,
        "v8_delta": v8_tot - init_tot,
        "v9_ops": v9_tot,
        "v9_delta": v9_tot - init_tot,
        "v9_vs_v8": v9_tot - v8_tot,
        "monotone_best_ops": best_tot,
        "delta_vs_init": best_tot - init_tot,
        "v8_summaries": v8_sums,
        "v9_summaries": v9_sums,
        "total_wall_sec": round(time.perf_counter() - t_total, 2),
    }
    (output_dir / "h2h_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"[DONE H2H60 s{shard_idx}] n={len(all_ids)} init={init_tot} "
        f"v8={v8_tot}({v8_tot-init_tot:+d}) v9={v9_tot}({v9_tot-init_tot:+d}) "
        f"v9_vs_v8={v9_tot-v8_tot:+d} best={best_tot}({best_tot-init_tot:+d}) "
        f"wall={summary['total_wall_sec']}s",
        flush=True,
    )
    return 0 if (v8_run_rc == 0 and v9_run_rc == 0) else 1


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


def select_bench60(init_map: Dict[str, str]) -> List[dict]:
    puzzles = load_puzzles(WORKSPACE_ROOT / "data/puzzles.csv")
    raw_meta = json.loads((WORKSPACE_ROOT / "benchmarks/scored_metadata.json").read_text(encoding="utf-8"))
    if isinstance(raw_meta, dict) and "puzzles" in raw_meta:
        pmeta = {r["id"]: r for r in raw_meta["puzzles"]} if isinstance(raw_meta["puzzles"], list) else raw_meta["puzzles"]
    elif isinstance(raw_meta, list):
        pmeta = {r["id"]: r for r in raw_meta}
    else:
        pmeta = raw_meta

    b_ind56: List[dict] = []
    b_ind46: List[dict] = []
    b_mix46: List[dict] = []
    b_shared: List[dict] = []
    b_mult: List[dict] = []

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
            "ceil_ratio": round(max(pz.targets) / pz.value_limit, 4),
        }
        if fam == "independent" and bits >= 56:
            rec["stratum"] = "ind_56_60"
            b_ind56.append(rec)
        elif fam == "independent" and 46 <= bits <= 55:
            rec["stratum"] = "ind_mix_46_55"
            b_ind46.append(rec)
        elif fam == "mixed" and 46 <= bits <= 55:
            rec["stratum"] = "ind_mix_46_55"
            b_mix46.append(rec)
        elif fam == "shared":
            rec["stratum"] = "shared_mult"
            b_shared.append(rec)
        elif fam == "multiplicative":
            rec["stratum"] = "shared_mult"
            b_mult.append(rec)

    # 1. 20 hardest 56-60b ind (pk46-48 heavy -> sort by init_peak desc, ops_per_target desc, bits desc)
    b_ind56.sort(key=lambda r: (-r["init_peak"], -r["ops_per_target"], -r["bits"], r["id"]))
    sel_ind56 = b_ind56[:20]

    # 2. 20 hardest 46-55b ind+mix (10 hardest ind + 10 hardest mix by ops_per_target desc, init_peak desc)
    b_ind46.sort(key=lambda r: (-r["ops_per_target"], -r["init_peak"], -r["bits"], r["id"]))
    b_mix46.sort(key=lambda r: (-r["ops_per_target"], -r["init_peak"], -r["bits"], r["id"]))
    sel_indmix46 = b_ind46[:10] + b_mix46[:10]
    sel_indmix46.sort(key=lambda r: (-r["ops_per_target"], -r["init_peak"], r["id"]))

    # 3. 20 hardest shared+mult (10 hardest shared + 10 hardest mult by ops_per_target desc, bits desc)
    b_shared.sort(key=lambda r: (-r["ops_per_target"], -r["bits"], -r["init_ops"], r["id"]))
    b_mult.sort(key=lambda r: (-r["ops_per_target"], -r["bits"], -r["init_ops"], r["id"]))
    sel_sm = b_shared[:10] + b_mult[:10]
    sel_sm.sort(key=lambda r: (-r["ops_per_target"], -r["bits"], r["id"]))

    # Assign balanced shards (even -> shard 0, odd -> shard 1 within each stratum!)
    all_recs: List[dict] = []
    for grp in (sel_ind56, sel_indmix46, sel_sm):
        for idx, rec in enumerate(grp):
            rec["shard"] = idx % NUM_SHARDS
            all_recs.append(rec)

    assert len(all_recs) == 60 and len({r["id"] for r in all_recs}) == 60
    return all_recs


def stage_local_artifacts() -> dict[str, Any]:
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    shards_dir = RUN_DIR / "shards"
    shards_dir.mkdir(parents=True, exist_ok=True)

    # 1. Snapshot frozen warmstart (never touches store/ or submissions/)
    shutil.copy2(INIT_SRC, INIT_DST)
    init_sha = hashlib.sha256(INIT_DST.read_bytes()).hexdigest()
    init_map = load_csv_map(INIT_DST)
    total_1000 = sum(len(json.loads(p)) for p in init_map.values())
    assert len(init_map) == 1000, f"Expected 1000 rows, got {len(init_map)}"

    all_recs = select_bench60(init_map)
    all_ids = [r["id"] for r in all_recs]
    id_set = set(all_ids)

    (RUN_DIR / "bench60_ids.txt").write_text("\n".join(all_ids) + "\n", encoding="utf-8")
    (RUN_DIR / "bench60_meta.json").write_text(json.dumps(all_recs, indent=2) + "\n", encoding="utf-8")

    shard_ids: Dict[int, List[str]] = {0: [], 1: []}
    for s in range(NUM_SHARDS):
        for st in ("ind_56_60", "ind_mix_46_55", "shared_mult"):
            sids = [r["id"] for r in all_recs if r["shard"] == s and r["stratum"] == st]
            assert len(sids) == 10, f"Expected 10 in s{s}/{st}, got {len(sids)}"
            (shards_dir / f"s{s}_{st}.txt").write_text("\n".join(sids) + "\n", encoding="utf-8")
            shard_ids[s].extend(sids)
        (shards_dir / f"s{s}_all.txt").write_text("\n".join(shard_ids[s]) + "\n", encoding="utf-8")

    # 2. Clean-room staging snapshot (NO competition puzzles.csv — comes from competition_sources!)
    if SNAP_DIR.exists():
        shutil.rmtree(SNAP_DIR)
    for sub in ("cpp/include", "cpp/scheduler", "cpp/triwalk_v8", "cpp/triwalk_v9", "warmstart", "pools", "shards"):
        (SNAP_DIR / sub).mkdir(parents=True, exist_ok=True)

    shutil.copy2(WORKSPACE_ROOT / "cpp/include/verifier.hpp", SNAP_DIR / "cpp/include/verifier.hpp")
    shutil.copy2(WORKSPACE_ROOT / "cpp/scheduler/reg_sched.hpp", SNAP_DIR / "cpp/scheduler/reg_sched.hpp")

    for src_name in ("triwalk_v8", "triwalk_v9"):
        sdir = WORKSPACE_ROOT / "cpp" / src_name
        ddir = SNAP_DIR / "cpp" / src_name
        for p in sorted(sdir.iterdir()):
            if p.is_file() and (p.name == "Makefile" or p.suffix in (".hpp", ".cpp")):
                shutil.copy2(p, ddir / p.name)

    write_csv_rows(
        SNAP_DIR / "warmstart/init_snapshot.csv",
        [(pid, init_map[pid]) for pid in all_ids],
    )

    pool_counts: Dict[str, int] = {}
    for pname, psrc in DIVERSE_POOL_SOURCES:
        if not psrc.is_file():
            continue
        pmap = load_csv_map(psrc)
        rows = [(pid, pmap[pid]) for pid in all_ids if pid in pmap]
        if rows:
            write_csv_rows(SNAP_DIR / "pools" / pname, rows)
            pool_counts[pname] = len(rows)

    for sf in sorted(shards_dir.glob("s*")):
        shutil.copy2(sf, SNAP_DIR / "shards" / sf.name)

    runner_p = SNAP_DIR / "triwalk_v9_h2h_worker.py"
    runner_p.write_text(WORKER_RUNNER_SRC, encoding="utf-8")
    runner_p.chmod(0o755)

    stratum_summary = {}
    for st in ("ind_56_60", "ind_mix_46_55", "shared_mult"):
        srecs = [r for r in all_recs if r["stratum"] == st]
        stratum_summary[st] = {
            "count": len(srecs),
            "init_ops": sum(r["init_ops"] for r in srecs),
            "pk48": sum(1 for r in srecs if r["init_peak"] == 48),
            "pk46_48": sum(1 for r in srecs if r["init_peak"] >= 46),
        }

    return {
        "batch_id": BATCH_ID,
        "dataset_slug": DATASET_SLUG,
        "all_ids": all_ids,
        "shard_ids": shard_ids,
        "all_recs": all_recs,
        "init_1000_ops": total_1000,
        "init_sha256": init_sha,
        "bench60_init_ops": sum(r["init_ops"] for r in all_recs),
        "bench60_pk48": sum(1 for r in all_recs if r["init_peak"] == 48),
        "stratum_summary": stratum_summary,
        "pool_counts": pool_counts,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage-only", action="store_true")
    ap.add_argument("--skip-package", action="store_true")
    ap.add_argument("--skip-push-shards", type=str, default="")
    args = ap.parse_args()
    skip_push_set = {int(x) for x in args.skip_push_shards.split(",") if x.strip()}

    quota_before = get_quota_summary()
    print(f"[QUOTA BEFORE] GPU used={quota_before['resources']['GPU']['used_hours']}h", flush=True)

    meta_info = stage_local_artifacts()
    print(
        f"[STAGE] 60 puzzles verified | head_1000={meta_info['init_1000_ops']} ops "
        f"| bench60_init={meta_info['bench60_init_ops']} ops | pk48={meta_info['bench60_pk48']} "
        f"| strata={json.dumps(meta_info['stratum_summary'])} "
        f"| pools={json.dumps(meta_info['pool_counts'])}",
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
            includes=["cpp", "warmstart", "pools", "shards", "triwalk_v9_h2h_worker.py"],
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
            version_notes="Clean-room Triwalk v9 (17E, 17F, Move 19 soft-reg-cap<=52, pruning) vs Triwalk v8 matched 60-puzzle H2H",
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
    for s in range(NUM_SHARDS):
        kslug = f"{KERNEL_PREFIX}{s}"
        kernel_ref = f"{username}/{kslug}"
        title = slugify_title_from_slug(kslug)
        wdir = GEN_DIR / f"worker_{s:02d}"
        wdir.mkdir(parents=True, exist_ok=True)

        worker_cfg = {
            "batch_id": BATCH_ID,
            "shard_index": s,
            "num_shards": NUM_SHARDS,
            "split": "scored",
            "puzzle_ids": meta_info["shard_ids"][s],
            "mode": "cpu",
            "threads": 4,
            "time_budget_sec": 7200,
            "build_timeout_sec": 300,
            "competition_slug": COMPETITION_SLUG,
            "dataset_ref": dataset_ref,
            "build_cmd": "true",
            "run_cmd": "python3 /tmp/santa_work/triwalk_v9_h2h_worker.py {shard_spec}",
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

        if s not in skip_push_set:
            api.kernels_push(str(wdir))
        priv = verify_kernel_private_on_server(kernel_ref)
        print(
            f"[LAUNCHED s{s}] {kernel_ref} | is_private={priv['is_private']} | enable_gpu=False | n={len(meta_info['shard_ids'][s])}",
            flush=True,
        )
        workers.append({
            "shard_index": s,
            "kernel_ref": kernel_ref,
            "worker_dir": str(wdir),
            "puzzle_ids": meta_info["shard_ids"][s],
            "server_privacy": priv,
            "launched_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "completed": False,
            "failed": False,
        })

    manifest = {
        "batch_id": BATCH_ID,
        "dataset_ref": dataset_ref,
        "output_dir": str(RUN_DIR),
        "init_snapshot": str(INIT_DST),
        "init_1000_ops": meta_info["init_1000_ops"],
        "init_sha256": meta_info["init_sha256"],
        "bench60_init_ops": meta_info["bench60_init_ops"],
        "stratum_summary": meta_info["stratum_summary"],
        "pool_counts": meta_info["pool_counts"],
        "quota_before": quota_before,
        "package_info": pkg_info,
        "workers": workers,
    }
    mpath = RUN_DIR / "batch_manifest.json"
    mpath.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[MANIFEST] wrote {mpath}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
