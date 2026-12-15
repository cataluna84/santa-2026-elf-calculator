#!/usr/bin/env python3
"""Stage 20-puzzle multi-band benchmark suite, push strictly PRIVATE Kaggle dataset
cataluna84/santa-2026-horner-mitm-dev, and launch 1 strictly PRIVATE Kaggle CPU kernel
cataluna84/santa-2026-horner-mitm-bench20 (enable_gpu=False, 0.000h GPU quota,
enable_internet=False, server-verified is_private=True):
  - Stage 0: Compile horner_mitm (-Werror), test_horner_mitm_asan (ASan+UBSan), triwalk_v6;
             run ./test_horner_mitm_asan FIRST (fail-fast!).
  - Stage 1: horner_warm (30s/p, 4 threads, --init-csv init_141576.csv)
  - Stage 2: horner_cold (30s/p, 4 threads)
  - Stage 3: tw6_from_horner (30s/p, 4 threads, --init horner_warm.csv,
             --pool-csvs init_141576.csv,horner_warm.csv,horner_cold.csv,
             --no-mitm3 --no-internal-lll --no-midtree-rr on >=56b)
  - Stage 4: tw6_init_only MATCHED CONTROL (30s/p, 4 threads, --init init_141576.csv,
             --pool-csvs init_141576.csv, IDENTICAL seed & flags!)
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

DATASET_SLUG = "santa-2026-horner-mitm-dev"
DATASET_TITLE = "Santa 2026 Horner MITM Dev"
KERNEL_SLUG_TAIL = "santa-2026-horner-mitm-bench20"
BATCH_ID = "horner_mitm_bench20"

RUN_DIR = WORKSPACE_ROOT / "runs/horner_mitm"
SNAP_DIR = WORKSPACE_ROOT / "kaggle_ops/staging/horner_mitm_dev_snapshot"
GEN_DIR = DEFAULT_GENERATED_DIR / BATCH_ID
INIT_SRC = WORKSPACE_ROOT / "submissions/cleanroom_wave8_current.csv"
INIT_DST = RUN_DIR / "init_141576.csv"

BENCH20_IDS: List[str] = [
    # 5x 40b
    "scored_0703", "scored_0239", "scored_0765", "scored_0724", "scored_0544",
    # 5x 50b
    "scored_0837", "scored_0702", "scored_0905", "scored_0661", "scored_1000",
    # 2x 53-55b
    "scored_0671", "scored_0037",
    # 8x 60b >0.94
    "scored_0255", "scored_0982", "scored_0051", "scored_0119",
    "scored_0728", "scored_0848", "scored_0218", "scored_0819",
]

BAND_MAP: Dict[str, str] = {
    "scored_0703": "ind_40b", "scored_0724": "ind_40b", "scored_0239": "ind_40b",
    "scored_0544": "ind_40b", "scored_0765": "ind_40b",
    "scored_0837": "ind_50b", "scored_0905": "ind_50b", "scored_0702": "ind_50b",
    "scored_0661": "ind_50b", "scored_1000": "ind_50b",
    "scored_0671": "mix_53_55b", "scored_0037": "mix_53_55b",
    "scored_0255": "ind_60b", "scored_0728": "ind_60b", "scored_0982": "ind_60b",
    "scored_0848": "ind_60b", "scored_0051": "ind_60b", "scored_0218": "ind_60b",
    "scored_0119": "mix_60b", "scored_0819": "mix_60b",
}

WORKER_RUNNER_SRC = r'''#!/usr/bin/env python3
"""Remote Kaggle 4-core CPU worker for Multi-Stage Backward Horner MITM (TASK-59)."""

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
    sec_per_p: int = 30,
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
    init_map = load_csv_map(init_csv)
    for pid in all_ids:
        if pid not in merged and pid in init_map:
            merged[pid] = init_map[pid]
    write_csv_ordered(out_csv, all_ids, merged)
    return rc_all, round(time.perf_counter() - t0, 2), merged


def main() -> int:
    t_total = time.perf_counter()
    if len(sys.argv) < 2:
        print("Usage: horner_mitm_worker.py <shard_spec.json>", file=sys.stderr)
        return 2

    spec = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    all_ids = list(spec["puzzle_ids"])
    work_dir = Path(spec["work_dir"])
    output_dir = Path(spec["output_dir"])
    threads = int(spec.get("threads", 4))
    puzzles_csv = find_puzzles_csv(spec.get("puzzles_csv"))
    output_dir.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = str(threads)

    init_csv = work_dir / "warmstart/init_141576.csv"
    ids_file = work_dir / "shards/bench20_ids.txt"
    lt56_file = work_dir / "shards/bench20_lt56.txt"
    ge56_file = work_dir / "shards/bench20_ge56.txt"

    # =========================================================================
    # Stage 0: Strict 0-warning compilation + ASan/UBSan unit tests (fail-fast!)
    # =========================================================================
    hm_dir = work_dir / "cpp/horner_mitm"
    v6_dir = work_dir / "cpp/triwalk_v6"
    hm_bin = work_dir / "horner_mitm"
    v6_bin = work_dir / "triwalk_v6"
    asan_bin = work_dir / "test_horner_mitm_asan"

    build_logs = []
    hm_cmd = [
        "g++", "-O3", "-std=c++20", "-march=native", "-fopenmp", "-pthread",
        "-Wall", "-Wextra", "-Wpedantic", "-Werror",
        "-o", str(hm_bin), "main.cpp",
    ]
    hm_rc, _, hm_dt, hm_out, hm_err = run_cmd(hm_cmd, hm_dir, env, 300)
    build_logs.append(f"$ {' '.join(hm_cmd)}\nrc={hm_rc} dt={hm_dt}s\n{hm_out}\n{hm_err}\n")

    asan_cmd = [
        "g++", "-O1", "-g", "-std=c++20", "-fopenmp", "-pthread",
        "-fsanitize=address,undefined", "-fno-omit-frame-pointer",
        "-Wall", "-Wextra", "-Wpedantic", "-Werror",
        "-o", str(asan_bin), "test_horner_mitm.cpp",
    ]
    asan_rc, _, asan_dt, asan_out, asan_err = run_cmd(asan_cmd, hm_dir, env, 300)
    build_logs.append(f"$ {' '.join(asan_cmd)}\nrc={asan_rc} dt={asan_dt}s\n{asan_out}\n{asan_err}\n")

    v6_cmd = [
        "g++", "-O3", "-std=c++20", "-march=native", "-fopenmp", "-pthread",
        "-Wall", "-Wextra", "-Wpedantic", "-Werror",
        "-o", str(v6_bin), "triwalk_cli.cpp",
    ]
    v6_rc, _, v6_dt, v6_out, v6_err = run_cmd(v6_cmd, v6_dir, env, 300)
    build_logs.append(f"$ {' '.join(v6_cmd)}\nrc={v6_rc} dt={v6_dt}s\n{v6_out}\n{v6_err}\n")

    (output_dir / "build.log").write_text("\n".join(build_logs), encoding="utf-8")
    print(f"[Stage 0 Build] hm_rc={hm_rc}({hm_dt}s) asan_rc={asan_rc}({asan_dt}s) v6_rc={v6_rc}({v6_dt}s)", flush=True)
    if hm_rc != 0 or asan_rc != 0 or v6_rc != 0:
        print("\n".join(build_logs)[-4000:], flush=True)
        raise RuntimeError(f"Build failed: hm={hm_rc}, asan={asan_rc}, v6={v6_rc}")

    t_cmd = [str(asan_bin), str(puzzles_csv)]
    asan_test_rc, asan_to, asan_test_dt, t_out, t_err = run_cmd(t_cmd, work_dir, env, 300)
    (output_dir / "asan_test.log").write_text(
        f"$ {' '.join(t_cmd)}\nrc={asan_test_rc} to={asan_to} dt={asan_test_dt}s\n{t_out}\n{t_err}\n",
        encoding="utf-8",
    )
    print(f"[Stage 0 ASan+UBSan] rc={asan_test_rc} to={asan_to} dt={asan_test_dt}s\n{t_out}", flush=True)
    if asan_test_rc != 0 or asan_to:
        print(t_err[-3000:], flush=True)
        raise RuntimeError(f"ASan+UBSan unit tests failed: rc={asan_test_rc} to={asan_to}")

    # =========================================================================
    # Stage 1: Mode 1 — Warm Target-Rip Horner MITM (30s/p, 4 threads)
    # =========================================================================
    warm_csv = output_dir / "horner_warm.csv"
    warm_json = output_dir / "horner_warm_stats.json"
    warm_cmd = [
        str(hm_bin),
        "--puzzles", str(puzzles_csv),
        "--ids", str(ids_file),
        "--mode", "warm",
        "--init-csv", str(init_csv),
        "--seconds-per-puzzle", "30",
        "--threads", str(threads),
        "--seed", "5901",
        "--out-csv", str(warm_csv),
        "--out-json", str(warm_json),
    ]
    w_rc, w_to, w_dt, w_out, w_err = run_cmd(warm_cmd, work_dir, env, 1500)
    (output_dir / "horner_warm.log").write_text(
        f"$ {' '.join(warm_cmd)}\nrc={w_rc} to={w_to} dt={w_dt}s\n{w_out}\n{w_err}\n",
        encoding="utf-8",
    )
    print(f"[Stage 1 horner_warm] rc={w_rc} to={w_to} dt={w_dt}s\n{w_out}", flush=True)
    if w_rc != 0 or w_to:
        raise RuntimeError(f"horner_warm failed: rc={w_rc} to={w_to}")

    # =========================================================================
    # Stage 2: Mode 2 — Cold Rolling-Pool Horner Synth (30s/p, 4 threads)
    # =========================================================================
    cold_csv = output_dir / "horner_cold.csv"
    cold_json = output_dir / "horner_cold_stats.json"
    cold_cmd = [
        str(hm_bin),
        "--puzzles", str(puzzles_csv),
        "--ids", str(ids_file),
        "--mode", "cold",
        "--seconds-per-puzzle", "30",
        "--threads", str(threads),
        "--seed", "5902",
        "--out-csv", str(cold_csv),
        "--out-json", str(cold_json),
    ]
    c_rc, c_to, c_dt, c_out, c_err = run_cmd(cold_cmd, work_dir, env, 1500)
    (output_dir / "horner_cold.log").write_text(
        f"$ {' '.join(cold_cmd)}\nrc={c_rc} to={c_to} dt={c_dt}s\n{c_out}\n{c_err}\n",
        encoding="utf-8",
    )
    print(f"[Stage 2 horner_cold] rc={c_rc} to={c_to} dt={c_dt}s\n{c_out}", flush=True)
    if c_rc != 0 or c_to:
        raise RuntimeError(f"horner_cold failed: rc={c_rc} to={c_to}")

    # =========================================================================
    # Stage 3: tw6_from_horner (30s/p, 4 threads, pool=init,warm,cold)
    # =========================================================================
    pool_horner = f"{init_csv},{warm_csv},{cold_csv}"
    tw_horner_csv = output_dir / "tw6_from_horner.csv"
    twh_rc, twh_dt, twh_map = run_tw6_split(
        v6_bin, puzzles_csv, warm_csv, pool_horner, lt56_file, ge56_file, all_ids,
        tw_horner_csv, output_dir / "tw6_from_horner.log",
        work_dir, env, threads, seed=5900, sec_per_p=30,
    )
    print(f"[Stage 3 tw6_from_horner] rc={twh_rc} dt={twh_dt}s", flush=True)

    # =========================================================================
    # Stage 4: tw6_init_only MATCHED CONTROL (30s/p, 4 threads, SAME seed & flags!)
    # =========================================================================
    tw_ctrl_csv = output_dir / "tw6_init_only.csv"
    twc_rc, twc_dt, twc_map = run_tw6_split(
        v6_bin, puzzles_csv, init_csv, str(init_csv), lt56_file, ge56_file, all_ids,
        tw_ctrl_csv, output_dir / "tw6_init_only.log",
        work_dir, env, threads, seed=5900, sec_per_p=30,
    )
    print(f"[Stage 4 tw6_init_only CONTROL] rc={twc_rc} dt={twc_dt}s", flush=True)

    init_map = load_csv_map(init_csv)
    warm_map = load_csv_map(warm_csv)
    cold_map = load_csv_map(cold_csv)

    init_tot = sum(prog_len(init_map[p]) for p in all_ids)
    warm_tot = sum(prog_len(warm_map[p]) for p in all_ids)
    cold_tot = sum(prog_len(cold_map[p]) for p in all_ids)
    twh_tot = sum(prog_len(twh_map[p]) for p in all_ids)
    twc_tot = sum(prog_len(twc_map[p]) for p in all_ids)
    best_tot = sum(
        min(prog_len(init_map[p]), prog_len(warm_map[p]), prog_len(cold_map[p]),
            prog_len(twh_map[p]), prog_len(twc_map[p]))
        for p in all_ids
    )

    summary = {
        "puzzle_ids": all_ids,
        "asan_test_rc": asan_test_rc,
        "asan_test_dt": asan_test_dt,
        "horner_warm_rc": w_rc,
        "horner_warm_dt": w_dt,
        "horner_cold_rc": c_rc,
        "horner_cold_dt": c_dt,
        "tw6_from_horner_rc": twh_rc,
        "tw6_from_horner_dt": twh_dt,
        "tw6_init_only_rc": twc_rc,
        "tw6_init_only_dt": twc_dt,
        "init_ops": init_tot,
        "horner_warm_ops": warm_tot,
        "horner_warm_delta": warm_tot - init_tot,
        "horner_cold_ops": cold_tot,
        "tw6_from_horner_ops": twh_tot,
        "tw6_from_horner_delta": twh_tot - init_tot,
        "tw6_init_only_ops": twc_tot,
        "tw6_init_only_delta": twc_tot - init_tot,
        "causal_horner_vs_ctrl": twh_tot - twc_tot,
        "monotone_best_ops": best_tot,
        "delta_vs_init": best_tot - init_tot,
        "total_wall_sec": round(time.perf_counter() - t_total, 2),
    }
    (output_dir / "bench20_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"[DONE] init={init_tot} horner_warm={warm_tot}({warm_tot-init_tot:+d}) "
        f"horner_cold={cold_tot} tw6_horner={twh_tot}({twh_tot-init_tot:+d}) "
        f"tw6_ctrl={twc_tot}({twc_tot-init_tot:+d}) causal={twh_tot-twc_tot:+d} "
        f"best={best_tot}({best_tot-init_tot:+d}) wall={summary['total_wall_sec']}s",
        flush=True,
    )
    return 0 if (w_rc == 0 and c_rc == 0 and twh_rc == 0 and twc_rc == 0) else 1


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

    # 1. Snapshot cleanroom_wave8_current.csv -> runs/horner_mitm/init_141576.csv
    shutil.copy2(INIT_SRC, INIT_DST)
    init_map = load_csv_map(INIT_DST)
    total_1000 = sum(len(json.loads(p)) for p in init_map.values())
    assert len(init_map) == 1000 and total_1000 == 141576, f"Unexpected store head: n={len(init_map)} ops={total_1000}"

    assert len(BENCH20_IDS) == 20 and len(set(BENCH20_IDS)) == 20
    (RUN_DIR / "bench20_ids.txt").write_text("\n".join(BENCH20_IDS) + "\n", encoding="utf-8")

    # Verify all 20 warm-start rows locally (single-threaded lightweight check)
    puzzles = load_puzzles(WORKSPACE_ROOT / "data/puzzles.csv")
    lt56: List[str] = []
    ge56: List[str] = []
    bench20_init_ops = 0
    for pid in BENCH20_IDS:
        pz = puzzles[pid]
        vr = verify_program(pz, init_map[pid], program_json=init_map[pid])
        if not vr.valid:
            raise RuntimeError(f"Warm-start invalid on {pid}: {vr.error}")
        bench20_init_ops += vr.length
        if max(pz.targets).bit_length() >= 56:
            ge56.append(pid)
        else:
            lt56.append(pid)

    (shards_dir / "bench20_ids.txt").write_text("\n".join(BENCH20_IDS) + "\n", encoding="utf-8")
    (shards_dir / "bench20_lt56.txt").write_text("\n".join(lt56) + "\n", encoding="utf-8")
    (shards_dir / "bench20_ge56.txt").write_text("\n".join(ge56) + "\n", encoding="utf-8")

    # 2. Clean-room staging snapshot (NO competition puzzles.csv — comes from competition_sources!)
    if SNAP_DIR.exists():
        shutil.rmtree(SNAP_DIR)
    for sub in ("cpp/include", "cpp/scheduler", "cpp/horner_mitm", "cpp/triwalk_v6", "warmstart", "shards"):
        (SNAP_DIR / sub).mkdir(parents=True, exist_ok=True)

    shutil.copy2(WORKSPACE_ROOT / "cpp/include/verifier.hpp", SNAP_DIR / "cpp/include/verifier.hpp")
    shutil.copy2(WORKSPACE_ROOT / "cpp/scheduler/reg_sched.hpp", SNAP_DIR / "cpp/scheduler/reg_sched.hpp")

    for p in sorted((WORKSPACE_ROOT / "cpp/horner_mitm").iterdir()):
        if p.is_file() and (p.name == "Makefile" or p.suffix in (".hpp", ".cpp")):
            shutil.copy2(p, SNAP_DIR / "cpp/horner_mitm" / p.name)

    v6_src = WORKSPACE_ROOT / "cpp/triwalk_v6"
    for fname in (
        "Makefile", "io.hpp", "value_set.hpp", "factor_collapse.hpp", "cross_merge.hpp",
        "rebuilder.hpp", "hub_insert.hpp", "memetic_cross.hpp", "seeder.hpp",
        "mitm3_local.hpp", "internal_lll_hub.hpp", "midtree_rr.hpp",
        "engine.hpp", "triwalk_cli.cpp",
    ):
        shutil.copy2(v6_src / fname, SNAP_DIR / "cpp/triwalk_v6" / fname)

    write_csv_rows(
        SNAP_DIR / "warmstart/init_141576.csv",
        [(pid, init_map[pid]) for pid in BENCH20_IDS],
    )
    for sf in sorted(shards_dir.glob("bench20_*")):
        shutil.copy2(sf, SNAP_DIR / "shards" / sf.name)

    runner_p = SNAP_DIR / "horner_mitm_worker.py"
    runner_p.write_text(WORKER_RUNNER_SRC, encoding="utf-8")
    runner_p.chmod(0o755)

    return {
        "batch_id": BATCH_ID,
        "dataset_slug": DATASET_SLUG,
        "all_ids": BENCH20_IDS,
        "lt56_ids": lt56,
        "ge56_ids": ge56,
        "band_map": BAND_MAP,
        "init_1000_ops": total_1000,
        "bench20_init_ops": bench20_init_ops,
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
        f"[STAGE] 20 puzzles verified | init_141576 total={meta_info['init_1000_ops']} "
        f"| bench20_init={meta_info['bench20_init_ops']} ops "
        f"(lt56={len(meta_info['lt56_ids'])}, ge56={len(meta_info['ge56_ids'])})",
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
            includes=["cpp", "warmstart", "shards", "horner_mitm_worker.py"],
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
            version_notes="Clean-room Multi-Stage Backward Horner MITM (cpp/horner_mitm) + Triwalk v6 matched control bench20",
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

    kernel_ref = f"{username}/{KERNEL_SLUG_TAIL}"
    title = slugify_title_from_slug(KERNEL_SLUG_TAIL)
    wdir = GEN_DIR / "worker_00"
    wdir.mkdir(parents=True, exist_ok=True)

    worker_cfg = {
        "batch_id": BATCH_ID,
        "shard_index": 0,
        "num_shards": 1,
        "split": "scored",
        "puzzle_ids": BENCH20_IDS,
        "mode": "cpu",
        "threads": 4,
        "time_budget_sec": 3600,
        "build_timeout_sec": 300,
        "competition_slug": COMPETITION_SLUG,
        "dataset_ref": dataset_ref,
        "build_cmd": "true",
        "run_cmd": "python3 /tmp/santa_work/horner_mitm_worker.py {shard_spec}",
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
        f"[PUSHED] {kernel_ref} v{ver} private={smeta['is_private']} "
        f"gpu={smeta['enable_gpu']} net={smeta['enable_internet']} n=20 ops={meta_info['bench20_init_ops']}",
        flush=True,
    )

    manifest = {
        "batch_id": BATCH_ID,
        "dataset_ref": dataset_ref,
        "output_dir": str(RUN_DIR),
        "total_puzzles": 20,
        "bench20_init_ops": meta_info["bench20_init_ops"],
        "init_1000_ops": meta_info["init_1000_ops"],
        "band_map": BAND_MAP,
        "quota_before": quota_before,
        "package_info": pkg_info,
        "workers": [
            {
                "shard_index": 0,
                "kernel_ref": kernel_ref,
                "worker_dir": str(wdir),
                "version_number": ver,
                "server_metadata": smeta,
                "puzzle_ids": BENCH20_IDS,
                "init_ops": meta_info["bench20_init_ops"],
                "pushed_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "completed": False,
                "failed": False,
            }
        ],
    }
    manifest_path = RUN_DIR / "batch_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[MANIFEST] {manifest_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
