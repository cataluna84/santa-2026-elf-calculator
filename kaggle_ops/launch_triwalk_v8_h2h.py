#!/usr/bin/env python3
"""Stage 40-puzzle hard ind+mix benchmark (20 46-55b + 20 56-60b), push strictly PRIVATE
Kaggle dataset cataluna84/santa-2026-triwalk-v8-dev, and launch 1 strictly PRIVATE Kaggle
4-core CPU kernel cataluna84/santa-2026-triwalk-v8-h2h40 (enable_gpu=False, 0.000h GPU quota,
enable_internet=False, server-verified is_private=True):
  - Stage 0: Strict -Werror compilation of triwalk_v8, triwalk_v7, test_triwalk_v8_asan +
             ASan+UBSan ./test_triwalk_v8_asan FIRST (fail-fast!).
  - Stage 1-2: STRICT MATCHED 40-puzzle HEAD-TO-HEAD (60s/p, 4 threads, identical seeds 8100/8110
               and flags: --no-mitm3 --no-internal-lll on >=46b, + --no-midtree-rr on >=56b):
      1. v7_control       : triwalk_v7
      2. v8_exact_d2_plus : triwalk_v8 (17B-rev + Move 18 CF Exact-D2 + 17D Shifted Exact-D2 ON)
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

DATASET_SLUG = "santa-2026-triwalk-v8-dev"
DATASET_TITLE = "Santa 2026 Triwalk v8 Dev"
KERNEL_SLUG = "santa-2026-triwalk-v8-h2h40"
BATCH_ID = "triwalk_v8_h2h40"

RUN_DIR = WORKSPACE_ROOT / "runs/triwalk_v8"
SNAP_DIR = WORKSPACE_ROOT / "kaggle_ops/staging/triwalk_v8_dev_snapshot"
GEN_DIR = DEFAULT_GENERATED_DIR / BATCH_ID
INIT_SRC = WORKSPACE_ROOT / "submissions/cleanroom_wave8_current.csv"
INIT_DST = RUN_DIR / "init_141376.csv"

WORKER_RUNNER_SRC = r'''#!/usr/bin/env python3
"""Remote Kaggle 4-core CPU worker for Triwalk v8 vs v7 strict matched 40-puzzle H2H (TASK-63)."""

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
        ("lt56", lt56_ids_file, ["--no-mitm3", "--no-internal-lll"]),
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
        print("Usage: triwalk_v8_h2h_worker.py <shard_spec.json>", file=sys.stderr)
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

    init_csv = work_dir / "warmstart/init_141376.csv"
    lt56_file = work_dir / "shards/bench40_lt56.txt"
    ge56_file = work_dir / "shards/bench40_ge56.txt"

    # =========================================================================
    # Stage 0: Strict -Werror compilation + ASan/UBSan unit tests FIRST (fail-fast!)
    # =========================================================================
    v8_dir = work_dir / "cpp/triwalk_v8"
    v7_dir = work_dir / "cpp/triwalk_v7"
    v8_bin = work_dir / "triwalk_v8"
    v7_bin = work_dir / "triwalk_v7"
    asan_bin = work_dir / "test_triwalk_v8_asan"

    build_logs = []
    v8_cmd = [
        "g++", "-O3", "-std=c++20", "-march=native", "-fopenmp", "-pthread",
        "-Wall", "-Wextra", "-Wpedantic", "-Werror",
        "-o", str(v8_bin), "triwalk_cli.cpp",
    ]
    v8_rc, _, v8_dt, v8_out, v8_err = run_cmd(v8_cmd, v8_dir, env, 300)
    build_logs.append(f"$ {' '.join(v8_cmd)}\nrc={v8_rc} dt={v8_dt}s\n{v8_out}\n{v8_err}\n")

    v7_cmd = [
        "g++", "-O3", "-std=c++20", "-march=native", "-fopenmp", "-pthread",
        "-Wall", "-Wextra", "-Wpedantic", "-Werror",
        "-o", str(v7_bin), "triwalk_cli.cpp",
    ]
    v7_rc, _, v7_dt, v7_out, v7_err = run_cmd(v7_cmd, v7_dir, env, 300)
    build_logs.append(f"$ {' '.join(v7_cmd)}\nrc={v7_rc} dt={v7_dt}s\n{v7_out}\n{v7_err}\n")

    asan_cmd = [
        "g++", "-O1", "-g", "-std=c++20", "-fopenmp", "-pthread",
        "-fsanitize=address,undefined", "-fno-omit-frame-pointer",
        "-Wall", "-Wextra", "-Wpedantic", "-Werror",
        "-o", str(asan_bin), "test_triwalk.cpp",
    ]
    asan_rc, _, asan_dt, asan_out, asan_err = run_cmd(asan_cmd, v8_dir, env, 300)
    build_logs.append(f"$ {' '.join(asan_cmd)}\nrc={asan_rc} dt={asan_dt}s\n{asan_out}\n{asan_err}\n")

    (output_dir / "build.log").write_text("\n".join(build_logs), encoding="utf-8")
    print(f"[Stage 0 Build] v8_rc={v8_rc}({v8_dt}s) v7_rc={v7_rc}({v7_dt}s) asan_rc={asan_rc}({asan_dt}s)", flush=True)
    if v8_rc != 0 or v7_rc != 0 or asan_rc != 0:
        print("\n".join(build_logs)[-4000:], flush=True)
        raise RuntimeError(f"Build failed: v8={v8_rc}, v7={v7_rc}, asan={asan_rc}")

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
    # Stage 1: v7_control (60s/p, 4 threads, seed=8100 / 8110)
    # =========================================================================
    v7_csv = output_dir / "v7_control.csv"
    v7_run_rc, v7_run_dt, v7_map, v7_sums = run_solver_split(
        v7_bin, "v7_control", puzzles_csv, init_csv, lt56_file, ge56_file, all_ids,
        v7_csv, output_dir, work_dir, env, threads, seed=8100, sec_per_p=60,
    )

    # =========================================================================
    # Stage 2: v8_exact_d2_plus (60s/p, 4 threads, IDENTICAL seed & flags, v8 D2 ON)
    # =========================================================================
    v8_csv = output_dir / "v8_exact_d2_plus.csv"
    v8_run_rc, v8_run_dt, v8_map, v8_sums = run_solver_split(
        v8_bin, "v8_exact_d2_plus", puzzles_csv, init_csv, lt56_file, ge56_file, all_ids,
        v8_csv, output_dir, work_dir, env, threads, seed=8100, sec_per_p=60,
    )

    init_map = load_csv_map(init_csv)
    init_tot = sum(prog_len(init_map[p]) for p in all_ids)
    v7_tot = sum(prog_len(v7_map[p]) for p in all_ids)
    v8_tot = sum(prog_len(v8_map[p]) for p in all_ids)
    best_tot = sum(min(prog_len(init_map[p]), prog_len(v7_map[p]), prog_len(v8_map[p])) for p in all_ids)

    summary = {
        "puzzle_ids": all_ids,
        "asan_test_rc": asan_test_rc,
        "asan_test_dt": asan_test_dt,
        "v7_run_rc": v7_run_rc,
        "v7_run_dt": v7_run_dt,
        "v8_run_rc": v8_run_rc,
        "v8_run_dt": v8_run_dt,
        "init_ops": init_tot,
        "v7_ops": v7_tot,
        "v7_delta": v7_tot - init_tot,
        "v8_ops": v8_tot,
        "v8_delta": v8_tot - init_tot,
        "v8_vs_v7": v8_tot - v7_tot,
        "monotone_best_ops": best_tot,
        "delta_vs_init": best_tot - init_tot,
        "v7_summaries": v7_sums,
        "v8_summaries": v8_sums,
        "total_wall_sec": round(time.perf_counter() - t_total, 2),
    }
    (output_dir / "h2h_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"[DONE H2H40] init={init_tot} v7={v7_tot}({v7_tot-init_tot:+d}) "
        f"v8={v8_tot}({v8_tot-init_tot:+d}) v8_vs_v7={v8_tot-v7_tot:+d} "
        f"best={best_tot}({best_tot-init_tot:+d}) wall={summary['total_wall_sec']}s",
        flush=True,
    )
    return 0 if (v7_run_rc == 0 and v8_run_rc == 0) else 1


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


def select_bench40(init_map: Dict[str, str]) -> List[dict]:
    puzzles = load_puzzles(WORKSPACE_ROOT / "data/puzzles.csv")
    raw_meta = json.loads((WORKSPACE_ROOT / "benchmarks/scored_metadata.json").read_text(encoding="utf-8"))
    if isinstance(raw_meta, dict) and "puzzles" in raw_meta:
        pmeta = {r["id"]: r for r in raw_meta["puzzles"]} if isinstance(raw_meta["puzzles"], list) else raw_meta["puzzles"]
    elif isinstance(raw_meta, list):
        pmeta = {r["id"]: r for r in raw_meta}
    else:
        pmeta = raw_meta

    buckets: Dict[str, List[dict]] = {
        "ind_46_55": [],
        "mix_46_55": [],
        "ind_56_60": [],
        "mix_56_60": [],
    }
    for pid, pz in sorted(puzzles.items()):
        fam = str(pmeta[pid].get("predicted_family", "unknown"))
        bits = max(pz.targets).bit_length()
        if fam not in ("independent", "mixed") or bits < 46:
            continue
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
        if fam == "independent" and 46 <= bits <= 55:
            rec["stratum"] = "ind_mix_46_55"
            buckets["ind_46_55"].append(rec)
        elif fam == "mixed" and 46 <= bits <= 55:
            rec["stratum"] = "ind_mix_46_55"
            buckets["mix_46_55"].append(rec)
        elif fam == "independent" and 56 <= bits <= 60:
            rec["stratum"] = "ind_mix_56_60"
            buckets["ind_56_60"].append(rec)
        elif fam == "mixed" and 56 <= bits <= 60:
            rec["stratum"] = "ind_mix_56_60"
            buckets["mix_56_60"].append(rec)

    # Sort each bucket by (bits, ops_per_target, id) so pick_even_spread spans all bit widths & hard cones
    for key in buckets:
        buckets[key].sort(key=lambda r: (r["bits"], r["ops_per_target"], r["id"]))

    # Stratified counts matching TASK-63 spec:
    #   20 46-55b ind+mix (14 ind, 6 mix)
    #   20 56-60b ind+mix (14 ind incl pk48==48, 6 mix)
    sel_groups = [
        pick_even_spread(buckets["ind_46_55"], 14),
        pick_even_spread(buckets["mix_46_55"], 6),
        pick_even_spread(buckets["ind_56_60"], 14),
        pick_even_spread(buckets["mix_56_60"], 6),
    ]
    all_recs = [rec for grp in sel_groups for rec in grp]
    assert len(all_recs) == 40 and len({r["id"] for r in all_recs}) == 40
    return all_recs


def stage_local_artifacts() -> dict[str, Any]:
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    shards_dir = RUN_DIR / "shards"
    shards_dir.mkdir(parents=True, exist_ok=True)

    # 1. Snapshot cleanroom_wave8_current.csv -> runs/triwalk_v8/init_141376.csv
    shutil.copy2(INIT_SRC, INIT_DST)
    init_map = load_csv_map(INIT_DST)
    total_1000 = sum(len(json.loads(p)) for p in init_map.values())
    assert len(init_map) == 1000 and total_1000 == 141376, f"Unexpected store head: n={len(init_map)} ops={total_1000}"

    all_recs = select_bench40(init_map)
    all_ids = [r["id"] for r in all_recs]
    lt56 = [r["id"] for r in all_recs if r["bits"] < 56]
    ge56 = [r["id"] for r in all_recs if r["bits"] >= 56]
    assert len(lt56) == 20 and len(ge56) == 20

    (RUN_DIR / "bench40_ids.txt").write_text("\n".join(all_ids) + "\n", encoding="utf-8")
    (RUN_DIR / "bench40_meta.json").write_text(json.dumps(all_recs, indent=2) + "\n", encoding="utf-8")
    (shards_dir / "bench40_ids.txt").write_text("\n".join(all_ids) + "\n", encoding="utf-8")
    (shards_dir / "bench40_lt56.txt").write_text("\n".join(lt56) + "\n", encoding="utf-8")
    (shards_dir / "bench40_ge56.txt").write_text("\n".join(ge56) + "\n", encoding="utf-8")

    # 2. Clean-room staging snapshot (NO competition puzzles.csv — comes from competition_sources!)
    if SNAP_DIR.exists():
        shutil.rmtree(SNAP_DIR)
    for sub in ("cpp/include", "cpp/scheduler", "cpp/triwalk_v7", "cpp/triwalk_v8", "warmstart", "shards"):
        (SNAP_DIR / sub).mkdir(parents=True, exist_ok=True)

    shutil.copy2(WORKSPACE_ROOT / "cpp/include/verifier.hpp", SNAP_DIR / "cpp/include/verifier.hpp")
    shutil.copy2(WORKSPACE_ROOT / "cpp/scheduler/reg_sched.hpp", SNAP_DIR / "cpp/scheduler/reg_sched.hpp")

    for src_name in ("triwalk_v7", "triwalk_v8"):
        sdir = WORKSPACE_ROOT / "cpp" / src_name
        ddir = SNAP_DIR / "cpp" / src_name
        for p in sorted(sdir.iterdir()):
            if p.is_file() and (p.name == "Makefile" or p.suffix in (".hpp", ".cpp")):
                shutil.copy2(p, ddir / p.name)

    write_csv_rows(
        SNAP_DIR / "warmstart/init_141376.csv",
        [(pid, init_map[pid]) for pid in all_ids],
    )
    for sf in sorted(shards_dir.glob("bench40_*")):
        shutil.copy2(sf, SNAP_DIR / "shards" / sf.name)

    runner_p = SNAP_DIR / "triwalk_v8_h2h_worker.py"
    runner_p.write_text(WORKER_RUNNER_SRC, encoding="utf-8")
    runner_p.chmod(0o755)

    return {
        "batch_id": BATCH_ID,
        "dataset_slug": DATASET_SLUG,
        "all_ids": all_ids,
        "lt56_ids": lt56,
        "ge56_ids": ge56,
        "all_recs": all_recs,
        "init_1000_ops": total_1000,
        "bench40_init_ops": sum(r["init_ops"] for r in all_recs),
        "bench40_pk48": sum(1 for r in all_recs if r["init_peak"] == 48),
        "lt56_init_ops": sum(r["init_ops"] for r in all_recs if r["bits"] < 56),
        "ge56_init_ops": sum(r["init_ops"] for r in all_recs if r["bits"] >= 56),
        "lt56_pk48": sum(1 for r in all_recs if r["bits"] < 56 and r["init_peak"] == 48),
        "ge56_pk48": sum(1 for r in all_recs if r["bits"] >= 56 and r["init_peak"] == 48),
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
        f"[STAGE] 40 puzzles verified | init_141376 total={meta_info['init_1000_ops']} "
        f"| bench40_init={meta_info['bench40_init_ops']} ops | pk48={meta_info['bench40_pk48']} "
        f"(lt56: ops={meta_info['lt56_init_ops']}, pk48={meta_info['lt56_pk48']}; "
        f"ge56: ops={meta_info['ge56_init_ops']}, pk48={meta_info['ge56_pk48']})",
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
            includes=["cpp", "warmstart", "shards", "triwalk_v8_h2h_worker.py"],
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
            version_notes="Clean-room Triwalk v8 (17B-rev, Move 18 CF Exact-D2, 17D Shifted Exact-D2) vs Triwalk v7 matched 40-puzzle H2H",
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

    kernel_ref = f"{username}/{KERNEL_SLUG}"
    title = slugify_title_from_slug(KERNEL_SLUG)
    wdir = GEN_DIR / "worker_00"
    wdir.mkdir(parents=True, exist_ok=True)

    worker_cfg = {
        "batch_id": BATCH_ID,
        "shard_index": 0,
        "num_shards": 1,
        "split": "scored",
        "puzzle_ids": meta_info["all_ids"],
        "mode": "cpu",
        "threads": 4,
        "time_budget_sec": 10800,
        "build_timeout_sec": 300,
        "competition_slug": COMPETITION_SLUG,
        "dataset_ref": dataset_ref,
        "build_cmd": "true",
        "run_cmd": "python3 /tmp/santa_work/triwalk_v8_h2h_worker.py {shard_spec}",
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
    if smeta.get("enable_internet"):
        raise RuntimeError(f"INTERNET POLICY VIOLATION: {kernel_ref} has enable_internet=True!")
    ver = (
        getattr(resp, "versionNumber", None)
        or getattr(resp, "version_number", None)
        or smeta.get("current_version_number")
    )
    print(
        f"[PUSHED] {kernel_ref} v{ver} private={smeta['is_private']} "
        f"gpu={smeta['enable_gpu']} net={smeta['enable_internet']} "
        f"n={len(meta_info['all_ids'])} ops={meta_info['bench40_init_ops']}",
        flush=True,
    )

    manifest = {
        "batch_id": BATCH_ID,
        "dataset_ref": dataset_ref,
        "output_dir": str(RUN_DIR),
        "total_puzzles": 40,
        "bench40_init_ops": meta_info["bench40_init_ops"],
        "bench40_pk48": meta_info["bench40_pk48"],
        "init_1000_ops": meta_info["init_1000_ops"],
        "quota_before": quota_before,
        "package_info": pkg_info,
        "workers": [
            {
                "shard_index": 0,
                "kernel_ref": kernel_ref,
                "worker_dir": str(wdir),
                "version_number": ver,
                "server_metadata": smeta,
                "puzzle_ids": meta_info["all_ids"],
                "lt56_ids": meta_info["lt56_ids"],
                "ge56_ids": meta_info["ge56_ids"],
                "init_ops": meta_info["bench40_init_ops"],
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
