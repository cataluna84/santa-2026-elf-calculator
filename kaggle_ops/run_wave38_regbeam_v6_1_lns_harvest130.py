#!/usr/bin/env python3
"""Offline wave38 regbeam v6 1 lns harvest130 recipe. See the RegBeam preparation report for prerequisites."""

from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Set, Tuple

WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORKSPACE_ROOT))

from kaggle_ops.package_dataset import build_staged_dataset

csv.field_size_limit(16 * 1024 * 1024)

DATASET_SLUG = Path(__file__).stem.replace("_", "-")
DATASET_TITLE = "Santa 2026 Wave38 RegBeam v6 1 LNS 130"
BATCH_ID = "wave38_regbeam_v6_1_lns_harvest130"


EXCL_MIX60_w37_pilot: Set[str] = {"scored_0179", "scored_0263", "scored_0369", "scored_0939"}
EXCL_IND50_w37_pilot: Set[str] = {"scored_0856", "scored_0941", "scored_0677", "scored_0796"}
W37_HARVEST_COHORT_JSON = WORKSPACE_ROOT / "runs" / "wave37_regbeam_v6_lns_harvest100" / "cohort_meta_100.json"

RUN_DIR = WORKSPACE_ROOT / "runs" / BATCH_ID
HEAD_CSV = WORKSPACE_ROOT / "submissions" / "cleanroom_wave8_current.csv"
INIT_HEAD_130_CSV = RUN_DIR / "init_head_130.csv"
COHORT_META_JSON = RUN_DIR / "cohort_meta_130.json"
SHARD0_IDS_TXT = RUN_DIR / "shard0_ids.txt"
SHARD1_IDS_TXT = RUN_DIR / "shard1_ids.txt"
PUZZLES_CSV = WORKSPACE_ROOT / "data" / "puzzles.csv"
META_JSON = WORKSPACE_ROOT / "benchmarks" / "scored_metadata.json"

STRATA_ORDER = ("mix60", "ind50", "mix50")


SHARD_RUNNER_SRC = r'''#!/usr/bin/env python3
"""Remote Kaggle 2x Tesla T4 GPU shard runner for Wave 38 Track B (GPU-LNS-RegBeam v6.1 Harvest130):
  - Shard 0: builds `make all` (0 warnings), runs `./test_regbeam_v6_lns_gpu` (16/16 PASS, aborts on any fail),
             then runs 33 puzzles on GPU0 + 32 puzzles on GPU1 concurrently (140s/pz, --lns-warm-sec 22, --lns-hub-heavy).
  - Shard 1: builds `make regbeam_v6_lns_gpu` (0 warnings),
             then runs 33 puzzles on GPU0 + 32 puzzles on GPU1 concurrently (140s/pz, --lns-warm-sec 22, --lns-hub-heavy).
  - Saves incremental per-puzzle CSV + JSON telemetry checkpoints directly in /kaggle/working after EVERY puzzle.
"""

import argparse
import csv
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

csv.field_size_limit(16 * 1024 * 1024)

LNS_TIME_SEC = 140
LNS_ITER_SEC = 10
LNS_WARM_SEC = 22
BLOOM_MB = 4096
BEAM_WIDTH = 32768
EXPAND_WIDTH = 16384
RANGE_RADIUS = 128
ALPHA_SHARED = 0.45
SEED_BASE = 381001


def run_cap(cmd: list[str], cwd: Path, env: dict, timeout: int = 420) -> dict:
    t0 = time.perf_counter()
    cp = subprocess.run(cmd, cwd=str(cwd), env=env, capture_output=True, text=True, timeout=timeout, check=False)
    return {
        "cmd": " ".join(cmd),
        "returncode": cp.returncode,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "stdout": cp.stdout,
        "stderr": cp.stderr,
    }


def load_csv_map(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    if not path.is_file():
        return out
    with path.open("r", encoding="utf-8", newline="") as f:
        r = csv.reader(f)
        next(r, None)
        for row in r:
            if len(row) >= 2 and row[0].strip():
                out[row[0].strip()] = row[1].strip()
    return out


def write_csv(path: Path, ids: list[str], prog_map: dict[str, str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "program"])
        for pid in ids:
            if pid in prog_map:
                w.writerow([pid, prog_map[pid]])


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
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=int, choices=[0, 1], required=True)
    ap.add_argument("--run-unit-tests", action="store_true")
    args = ap.parse_args()

    t_all = time.perf_counter()
    shard = args.shard
    work_root = Path(os.environ.get("SANTA_WORK_DIR", ".")).resolve()
    out_dir = Path(os.environ.get("SANTA_OUTPUT_DIR", "/kaggle/working")).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    src_dir = work_root / "cuda" / "regbeam_v6_lns_gpu"
    init_csv = work_root / "runners" / "init_head_130.csv"
    cohort_meta = json.loads((work_root / "runners" / "cohort_meta_130.json").read_text(encoding="utf-8"))
    puzzles_csv = find_puzzles_csv(os.environ.get("SANTA_PUZZLES_CSV"))
    env = dict(os.environ)

    gpu0_ids: list[str] = cohort_meta[f"shard{shard}_gpu0_ids"]
    gpu1_ids: list[str] = cohort_meta[f"shard{shard}_gpu1_ids"]
    shard_ids: list[str] = cohort_meta[f"shard{shard}_ids"]

    smi = run_cap(["nvidia-smi", "--query-gpu=index,name,memory.total,memory.free", "--format=csv"], src_dir, env, 30)
    nvcc_v = run_cap(["nvcc", "--version"], src_dir, env, 30)
    nproc_r = run_cap(["nproc"], src_dir, env, 15)
    print(f"=== SHARD {shard} NVIDIA-SMI ===\n" + smi["stdout"].strip(), flush=True)
    print("=== NVCC ===\n" + nvcc_v["stdout"].strip(), flush=True)
    print("=== NPROC === " + nproc_r["stdout"].strip(), flush=True)

    if not init_csv.is_file():
        print(f"[ERROR] Missing {init_csv}", flush=True)
        return 1

    run_cap(["make", "clean"], src_dir, env, 30)
    build_target = "all" if args.run_unit_tests else "regbeam_v6_lns_gpu"
    build_r = run_cap(["make", build_target], src_dir, env, 360)
    warn_lines = [
        ln for ln in (build_r["stderr"] + "\n" + build_r["stdout"]).splitlines()
        if "warning:" in ln.lower()
    ]
    print(
        f"=== BUILD make {build_target} rc={build_r['returncode']} dt={build_r['elapsed_sec']}s warnings={len(warn_lines)} ===",
        flush=True,
    )
    if build_r["returncode"] != 0 or len(warn_lines) > 0:
        print("=== BUILD STDOUT ===\n" + build_r["stdout"], flush=True)
        print("=== BUILD STDERR ===\n" + build_r["stderr"], flush=True)
        (out_dir / f"shard{shard}_build_fail.json").write_text(
            json.dumps({"build": build_r, "warnings": warn_lines}, indent=2) + "\n", encoding="utf-8"
        )
        return 1

    unit_test_report = None
    if args.run_unit_tests:
        test_r = run_cap(["./test_regbeam_v6_lns_gpu"], src_dir, env, 360)
        passed_16 = (test_r["returncode"] == 0 and "(16/16)" in test_r["stdout"])
        unit_test_report = {
            "returncode": test_r["returncode"],
            "elapsed_sec": test_r["elapsed_sec"],
            "passed_16_of_16": passed_16,
            "stdout": test_r["stdout"],
            "stderr": test_r["stderr"],
        }
        (out_dir / f"shard{shard}_unit_tests.json").write_text(
            json.dumps(unit_test_report, indent=2) + "\n", encoding="utf-8"
        )
        print("=== UNIT TEST STDOUT ===\n" + test_r["stdout"], flush=True)
        if test_r["stderr"].strip():
            print("=== UNIT TEST STDERR ===\n" + test_r["stderr"], flush=True)
        print(f"=== UNIT TESTS 16/16 PASSED: {passed_16} ({test_r['elapsed_sec']}s) ===", flush=True)
        if not passed_16:
            print("[ABORT] Unit tests failed; aborting immediately to save GPU quota!", flush=True)
            return 2

    bin_path = str(src_dir / "regbeam_v6_lns_gpu")
    gpu_env = dict(env)
    gpu_env["OMP_NUM_THREADS"] = "2"

    gpu_ids = [gpu0_ids, gpu1_ids]
    gpu_seeds = [
        SEED_BASE + shard * 100000 + 0 * 50000,
        SEED_BASE + shard * 100000 + 1 * 50000,
    ]
    gpu_rc = {0: -1, 1: -1}
    gpu_dt = {0: 0.0, 1: 0.0}

    def run_gpu_lane(gid: int) -> None:
        ids_csv = ",".join(gpu_ids[gid])
        out_csv = out_dir / f"lns_shard{shard}_gpu{gid}.csv"
        stats_json = out_dir / f"lns_shard{shard}_stats_gpu{gid}.json"
        log_path = out_dir / f"lns_shard{shard}_gpu{gid}.log"
        cmd = [
            bin_path,
            "--puzzles", str(puzzles_csv),
            "--ids", ids_csv,
            "--lns-init", str(init_csv),
            "--lns-time-sec", str(LNS_TIME_SEC),
            "--lns-iter-sec", str(LNS_ITER_SEC),
            "--lns-warm-sec", str(LNS_WARM_SEC),
            "--lns-hub-heavy",
            "--bloom-mb", str(BLOOM_MB),
            "--beam-width", str(BEAM_WIDTH),
            "--expand-width", str(EXPAND_WIDTH),
            "--range-radius", str(RANGE_RADIUS),
            "--alpha", str(ALPHA_SHARED),
            "--gpu", str(gid),
            "--seed", str(gpu_seeds[gid]),
            "--out-csv", str(out_csv),
            "--stats-json", str(stats_json),
        ]
        t0 = time.perf_counter()
        with log_path.open("w", encoding="utf-8") as lf:
            proc = subprocess.Popen(
                cmd,
                cwd=str(src_dir),
                env=gpu_env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            assert proc.stdout is not None
            for line in proc.stdout:
                lf.write(line)
                lf.flush()
                print(f"[s{shard}:gpu{gid}] {line.rstrip()}", flush=True)
            rc = proc.wait()
        gpu_rc[gid] = rc
        gpu_dt[gid] = round(time.perf_counter() - t0, 2)

    t_gpu0 = time.perf_counter()
    th0 = threading.Thread(target=run_gpu_lane, args=(0,))
    th1 = threading.Thread(target=run_gpu_lane, args=(1,))
    th0.start()
    th1.start()
    th0.join()
    th1.join()
    gpu_wall = round(time.perf_counter() - t_gpu0, 2)

    merged_progs: dict[str, str] = {}
    merged_stats: list[dict] = []
    for gid in (0, 1):
        merged_progs.update(load_csv_map(out_dir / f"lns_shard{shard}_gpu{gid}.csv"))
        sp = out_dir / f"lns_shard{shard}_stats_gpu{gid}.json"
        if sp.is_file():
            data = json.loads(sp.read_text(encoding="utf-8"))
            merged_stats.extend(data.get("puzzles", []))

    write_csv(out_dir / f"lns_shard{shard}_all.csv", shard_ids, merged_progs)

    stats_by_id = {x["id"]: x for x in merged_stats}
    ordered_stats = [stats_by_id[pid] for pid in shard_ids if pid in stats_by_id]

    summary = {
        "stage": f"wave38_regbeam_v6_1_lns_harvest130_shard{shard}",
        "shard": shard,
        "expected_count": len(shard_ids),
        "solved_count": len(merged_progs),
        "build_sec": build_r["elapsed_sec"],
        "build_warnings": len(warn_lines),
        "unit_tests": (
            {
                "passed_16_of_16": unit_test_report["passed_16_of_16"],
                "elapsed_sec": unit_test_report["elapsed_sec"],
            }
            if unit_test_report is not None else None
        ),
        "gpu_wall_sec": gpu_wall,
        "total_wall_sec": round(time.perf_counter() - t_all, 2),
        "gpu_rc": gpu_rc,
        "gpu_dt": gpu_dt,
        "config": {
            "version": "v6.1",
            "lns_time_sec": LNS_TIME_SEC,
            "lns_iter_sec": LNS_ITER_SEC,
            "lns_warm_sec": LNS_WARM_SEC,
            "hub_heavy_schedule": True,
            "max_hub_m": 11,
            "schedule": [
                "hub_cluster", "worst_m", "hub_cluster",
                "hub_cluster", "worst_m", "topo_window",
            ],
            "bloom_mb": BLOOM_MB,
            "beam_width": BEAM_WIDTH,
            "expand_width": EXPAND_WIDTH,
            "range_radius": RANGE_RADIUS,
            "alpha_shared": ALPHA_SHARED,
            "seed_gpu0": gpu_seeds[0],
            "seed_gpu1": gpu_seeds[1],
        },
        "puzzles": ordered_stats,
    }
    (out_dir / f"shard{shard}_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(
        f"=== SHARD {shard} COMPLETE solved={len(merged_progs)}/{len(shard_ids)} "
        f"gpu_rc={gpu_rc} gpu_dt={gpu_dt} total_wall={summary['total_wall_sec']}s ===",
        flush=True,
    )
    return 0 if (gpu_rc[0] == 0 and gpu_rc[1] == 0 and len(merged_progs) == len(shard_ids)) else 1


if __name__ == "__main__":
    sys.exit(main())
'''


def load_csv_map(path: Path) -> Dict[str, str]:
    out: Dict[str, str] = {}
    if not path.is_file():
        return out
    with path.open("r", encoding="utf-8", newline="") as f:
        r = csv.reader(f)
        next(r, None)
        for row in r:
            if len(row) >= 2 and row[0].strip():
                out[row[0].strip()] = row[1].strip()
    return out


def run_verifier_json(csv_path: Path) -> Dict:
    cp = subprocess.run(
        [
            sys.executable, "-m", "src.verifier",
            "--submission", str(csv_path),
            "--puzzles", str(PUZZLES_CSV),
            "--allow-partial",
            "--json",
        ],
        cwd=str(WORKSPACE_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    if cp.returncode != 0:
        raise RuntimeError(f"src.verifier failed on {csv_path}: rc={cp.returncode}\n{cp.stdout}\n{cp.stderr}")
    return json.loads(cp.stdout)


def prep_cohort() -> int:
    from src.verifier import load_puzzles, verify_program

    RUN_DIR.mkdir(parents=True, exist_ok=True)
    meta_raw = json.loads(META_JSON.read_text(encoding="utf-8"))["puzzles"]
    meta_by_id = {m["id"]: m for m in (meta_raw if isinstance(meta_raw, list) else meta_raw.values())}
    pzs = load_puzzles(PUZZLES_CSV)
    head_raw = load_csv_map(HEAD_CSV)

    assert len(head_raw) == 1000, f"Expected 1000 rows in Head CSV, got {len(head_raw)}"
    head_total = sum(len(json.loads(v)) for v in head_raw.values())
    print(f"[prep] Verified Head CSV: 1000 rows, total_ops={head_total}", flush=True)

    W37_HARVEST_meta = json.loads(W37_HARVEST_COHORT_JSON.read_text(encoding="utf-8"))
    excl_mix60_w37_harvest: Set[str] = {
        r["id"] for r in W37_HARVEST_meta["puzzles"] if r["cohort_family"] == "mix60"
    }
    assert len(excl_mix60_w37_harvest) == 44, f"Expected 44 mix60 in W37_HARVEST, got {len(excl_mix60_w37_harvest)}"

    mix60_pool: List[Dict] = []
    ind50_pool: List[Dict] = []
    mix50_pool: List[Dict] = []

    for pid, m in meta_by_id.items():
        fam = m["predicted_family"]
        pz = pzs[pid]
        mb = max(int(t).bit_length() for t in pz.targets)
        if mb < 46:
            continue

        stratum = None
        if fam == "mixed" and mb >= 55 and pid not in EXCL_MIX60_w37_pilot and pid not in excl_mix60_w37_harvest:
            stratum = "mix60"
        elif fam == "independent" and 46 <= mb <= 54 and pid not in EXCL_IND50_w37_pilot:
            stratum = "ind50"
        elif fam == "mixed" and 46 <= mb <= 54:
            stratum = "mix50"

        if stratum is None:
            continue

        vr = verify_program(pz, json.loads(head_raw[pid]))
        assert vr.valid and vr.peak_live_regs <= pz.registers, f"Invalid head row for {pid}"
        rec = {
            "id": pid,
            "cohort_family": stratum,
            "meta_family": fam,
            "max_bits": mb,
            "n_targets": len(pz.targets),
            "registers": pz.registers,
            "head_ops": vr.length,
            "head_pk": vr.peak_live_regs,
        }
        if stratum == "mix60":
            mix60_pool.append(rec)
        elif stratum == "ind50":
            ind50_pool.append(rec)
        elif stratum == "mix50":
            mix50_pool.append(rec)

    mix60_pool.sort(key=lambda r: (-r["head_ops"], r["id"]))
    ind50_pool.sort(key=lambda r: (-r["head_ops"], r["id"]))
    mix50_pool.sort(key=lambda r: (-r["head_ops"], r["id"]))

    assert len(mix60_pool) == 35, f"Expected 35 remaining mix60, got {len(mix60_pool)}"
    assert len(ind50_pool) == 70, f"Expected 70 remaining ind50, got {len(ind50_pool)}"
    assert len(mix50_pool) >= 25, f"Expected >=25 mix50, got {len(mix50_pool)}"

    mix50_selected = mix50_pool[:25]
    cohort = mix60_pool + ind50_pool + mix50_selected
    assert len(cohort) == 130
    assert len({r["id"] for r in cohort}) == 130

    # Round-robin / snake-draft across 4 GPU lanes by (stratum, Head length desc)
    # lane 0 = shard0_gpu0 (33), lane 1 = shard1_gpu0 (33), lane 2 = shard0_gpu1 (32), lane 3 = shard1_gpu1 (32)
    lanes: Dict[int, List[Dict]] = {0: [], 1: [], 2: [], 3: []}
    idx_global = 0
    for rec in cohort:
        blk = idx_global // 4
        pos = idx_global % 4
        lane = pos if (blk % 2 == 0) else (3 - pos)
        lanes[lane].append(rec)
        idx_global += 1

    # Interleave strata inside each GPU lane so telemetry covers all 3 strata early
    def interleave_strata(recs: List[Dict]) -> List[Dict]:
        buckets = {s: [r for r in recs if r["cohort_family"] == s] for s in STRATA_ORDER}
        out: List[Dict] = []
        max_len = max(len(v) for v in buckets.values())
        for i in range(max_len):
            for s in STRATA_ORDER:
                if i < len(buckets[s]):
                    out.append(buckets[s][i])
        return out

    for lid in lanes:
        lanes[lid] = interleave_strata(lanes[lid])

    s0_g0 = [r["id"] for r in lanes[0]]
    s0_g1 = [r["id"] for r in lanes[2]]
    s1_g0 = [r["id"] for r in lanes[1]]
    s1_g1 = [r["id"] for r in lanes[3]]
    shard0_ids = s0_g0 + s0_g1
    shard1_ids = s1_g0 + s1_g1
    ordered_ids = [r["id"] for r in cohort]

    assert len(s0_g0) == 33 and len(s0_g1) == 32 and len(s1_g0) == 33 and len(s1_g1) == 32
    assert len(shard0_ids) == 65 and len(shard1_ids) == 65
    assert set(shard0_ids) | set(shard1_ids) == set(ordered_ids)
    assert len(set(shard0_ids) & set(shard1_ids)) == 0

    for name, recs in [("s0_g0", lanes[0]), ("s0_g1", lanes[2]), ("s1_g0", lanes[1]), ("s1_g1", lanes[3])]:
        c_m60 = sum(1 for r in recs if r["cohort_family"] == "mix60")
        c_i50 = sum(1 for r in recs if r["cohort_family"] == "ind50")
        c_m50 = sum(1 for r in recs if r["cohort_family"] == "mix50")
        tot = sum(r["head_ops"] for r in recs)
        pk48 = sum(1 for r in recs if r["head_pk"] >= r["registers"])
        print(
            f"  [lane] {name}: n={len(recs)} (mix60={c_m60}, ind50={c_i50}, mix50={c_m50}) "
            f"sum_head_ops={tot} pk48={pk48}",
            flush=True,
        )

    with INIT_HEAD_130_CSV.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "program"])
        for pid in ordered_ids:
            w.writerow([pid, head_raw[pid]])

    SHARD0_IDS_TXT.write_text("\n".join(shard0_ids) + "\n", encoding="utf-8")
    SHARD1_IDS_TXT.write_text("\n".join(shard1_ids) + "\n", encoding="utf-8")

    meta_out = {
        "head_total_1000": head_total,
        "mix60_total_pool": 83,
        "mix60_excluded_w37_pilot": sorted(EXCL_MIX60_w37_pilot),
        "mix60_excluded_w37_harvest_count": len(excl_mix60_w37_harvest),
        "mix60_selected_count": len(mix60_pool),
        "ind50_total_pool": 74,
        "ind50_excluded_w37_pilot": sorted(EXCL_IND50_w37_pilot),
        "ind50_selected_count": len(ind50_pool),
        "mix50_total_pool": len(mix50_pool),
        "mix50_selected_count": len(mix50_selected),
        "mix50_remaining_after_wave38": len(mix50_pool) - len(mix50_selected),
        "total_selected": len(cohort),
        "head_ops_sum_130": sum(r["head_ops"] for r in cohort),
        "head_pk48_130": sum(1 for r in cohort if r["head_pk"] >= r["registers"]),
        "mix60_head_ops": sum(r["head_ops"] for r in mix60_pool),
        "mix60_head_pk48": sum(1 for r in mix60_pool if r["head_pk"] >= r["registers"]),
        "ind50_head_ops": sum(r["head_ops"] for r in ind50_pool),
        "ind50_head_pk48": sum(1 for r in ind50_pool if r["head_pk"] >= r["registers"]),
        "mix50_head_ops": sum(r["head_ops"] for r in mix50_selected),
        "mix50_head_pk48": sum(1 for r in mix50_selected if r["head_pk"] >= r["registers"]),
        "shard0_gpu0_ids": s0_g0,
        "shard0_gpu1_ids": s0_g1,
        "shard1_gpu0_ids": s1_g0,
        "shard1_gpu1_ids": s1_g1,
        "shard0_ids": shard0_ids,
        "shard1_ids": shard1_ids,
        "ordered_ids": ordered_ids,
        "puzzles": cohort,
    }
    COHORT_META_JSON.write_text(json.dumps(meta_out, indent=2) + "\n", encoding="utf-8")

    ver = run_verifier_json(INIT_HEAD_130_CSV)
    print(
        f"[VERIFIED] init_head_130.csv: valid={ver.get('valid_count')}/{ver.get('expected_count')} "
        f"errors={ver.get('error_count')} total_score={ver.get('total_score')} "
        f"pk48={ver.get('peak_live_at_cap_count')}",
        flush=True,
    )
    assert ver.get("valid_count") == 130 and ver.get("error_count") == 0
    return 0


def stage_dataset(username: str) -> dict:
    if not INIT_HEAD_130_CSV.is_file() or not COHORT_META_JSON.is_file():
        raise FileNotFoundError("Call prep_cohort() first.")

    runner_path = RUN_DIR / "shard_runner.py"
    runner_path.write_text(SHARD_RUNNER_SRC, encoding="utf-8")

    staged = build_staged_dataset(
        slug=DATASET_SLUG,
        title=DATASET_TITLE,
        username=username,
        includes=[
            "cuda/regbeam_v6_lns_gpu",
            "cpp/include/verifier.hpp",
            "cpp/scheduler/reg_sched.hpp",
        ],
        extra_files=[
            (INIT_HEAD_130_CSV, "runners/init_head_130.csv"),
            (COHORT_META_JSON, "runners/cohort_meta_130.json"),
            (runner_path, "runners/shard_runner.py"),
        ],
    )
    return staged


def replay_value_set(starts: List[int], prog_json: str) -> Set[int]:
    regs: Dict[int, int] = {i: v for i, v in enumerate(starts)}
    vals: Set[int] = set(starts)
    for op, i, j, d in json.loads(prog_json):
        a = regs[i]
        b = regs[j]
        if op == "+":
            v = a + b
        elif op == "-":
            v = a - b
        elif op == "*":
            v = a * b
        elif op == "/":
            v = a // b
        else:
            raise ValueError(f"Bad op {op}")
        regs[d] = v
        vals.add(v)
    return vals


def jaccard_dist(a: Set[int], b: Set[int]) -> float:
    u = a | b
    return 0.0 if not u else (1.0 - len(a & b) / len(u))


def analyze_and_verify() -> int:
    from src.verifier import load_puzzles, verify_program

    cohort_meta = json.loads(COHORT_META_JSON.read_text(encoding="utf-8"))
    ordered_ids: List[str] = cohort_meta["ordered_ids"]
    rec_by_id: Dict[str, Dict] = {r["id"]: r for r in cohort_meta["puzzles"]}

    merged_progs: Dict[str, str] = {}
    stats_by_id: Dict[str, Dict] = {}
    shard_summaries: Dict[str, Dict] = {}

    for s in (0, 1):
        sdir = RUN_DIR / f"shard{s}"
        for cand in [sdir / f"lns_shard{s}_gpu0.csv", sdir / f"lns_shard{s}_gpu1.csv", sdir / f"lns_shard{s}_all.csv"]:
            merged_progs.update(load_csv_map(cand))
        for sp in [sdir / f"lns_shard{s}_stats_gpu0.json", sdir / f"lns_shard{s}_stats_gpu1.json"]:
            if sp.is_file():
                d = json.loads(sp.read_text(encoding="utf-8"))
                for x in d.get("puzzles", []):
                    stats_by_id[x["id"]] = x
        sum_p = sdir / f"shard{s}_summary.json"
        if sum_p.is_file():
            sd = json.loads(sum_p.read_text(encoding="utf-8"))
            shard_summaries[f"shard{s}"] = {k: v for k, v in sd.items() if k != "puzzles"}
            for x in sd.get("puzzles", []):
                stats_by_id[x["id"]] = x

    missing = [pid for pid in ordered_ids if pid not in merged_progs]
    if missing:
        print(f"[ERROR] Missing {len(missing)} puzzle outputs: {missing[:10]}", flush=True)
        return 1

    final_csv = RUN_DIR / "lns_final_130.csv"
    with final_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "program"])
        for pid in ordered_ids:
            w.writerow([pid, merged_progs[pid]])

    ver_all = run_verifier_json(final_csv)
    print(
        f"[VERIFIED] lns_final_130.csv: valid={ver_all.get('valid_count')}/{ver_all.get('expected_count')} "
        f"errors={ver_all.get('error_count')} total_score={ver_all.get('total_score')} "
        f"pk48={ver_all.get('peak_live_at_cap_count')}",
        flush=True,
    )
    assert ver_all.get("valid_count") == 130 and ver_all.get("error_count") == 0

    pzs = load_puzzles(PUZZLES_CSV)
    head_map = load_csv_map(HEAD_CSV)
    init_map = load_csv_map(INIT_HEAD_130_CSV)
    live_head_total_1000 = sum(len(json.loads(v)) for v in head_map.values())
    print(f"[analyze] Live Head CSV ({HEAD_CSV.name}): {len(head_map)} rows, total_ops={live_head_total_1000}", flush=True)

    winners_rows: List[Tuple[str, str]] = []
    op_winners_rows: List[Tuple[str, str]] = []
    pk_only_winners_rows: List[Tuple[str, str]] = []
    rows_out: List[Dict] = []
    fam_agg: Dict[str, Dict] = {}
    nb_global: Dict[str, Dict] = {
        k: {"attempts": 0, "strict_wins": 0, "peak_wins": 0, "lateral_hops": 0, "ops_saved": 0}
        for k in ("hub_cluster", "worst_m", "early_epoch", "topo_window")
    }
    nb_by_fam: Dict[str, Dict[str, Dict]] = {
        fam: {
            k: {"attempts": 0, "strict_wins": 0, "ops_saved": 0}
            for k in ("hub_cluster", "worst_m", "early_epoch", "topo_window")
        }
        for fam in STRATA_ORDER
    }
    post_warm_global: Dict = {"wins": 0, "ops_saved": 0, "by_module": {}}
    post_warm_by_fam = {fam: {"wins": 0, "ops_saved": 0} for fam in STRATA_ORDER}

    for pid in ordered_ids:
        rec = rec_by_id[pid]
        fam = rec["cohort_family"]
        pz = pzs[pid]
        vr_init = verify_program(pz, json.loads(init_map[pid]))
        vr_h = verify_program(pz, json.loads(head_map[pid]))
        vr_l = verify_program(pz, json.loads(merged_progs[pid]))
        assert vr_init.valid and vr_h.valid and vr_l.valid and vr_l.peak_live_regs <= pz.registers

        d_ops_vs_init = vr_l.length - vr_init.length
        d_ops = vr_l.length - vr_h.length
        d_pk = vr_l.peak_live_regs - vr_h.peak_live_regs
        strict_op_win = d_ops < 0
        strict_pk_only_win = (d_ops == 0 and d_pk < 0)
        if strict_op_win:
            op_winners_rows.append((pid, merged_progs[pid]))
            winners_rows.append((pid, merged_progs[pid]))
        elif strict_pk_only_win:
            pk_only_winners_rows.append((pid, merged_progs[pid]))
            winners_rows.append((pid, merged_progs[pid]))

        jv_h = replay_value_set(pz.starting_values, head_map[pid])
        jv_l = replay_value_set(pz.starting_values, merged_progs[pid])
        jdist = round(jaccard_dist(jv_h, jv_l), 4)

        st = stats_by_id.get(pid, {})
        nbs = st.get("neighborhoods", {})
        for nb_name in nb_global:
            nbv = nbs.get(nb_name, {})
            nb_global[nb_name]["attempts"] += int(nbv.get("attempts", 0))
            nb_global[nb_name]["strict_wins"] += int(nbv.get("strict_wins", 0))
            nb_global[nb_name]["peak_wins"] += int(nbv.get("peak_wins", 0))
            nb_global[nb_name]["lateral_hops"] += int(nbv.get("lateral_hops", 0))
            nb_global[nb_name]["ops_saved"] += int(nbv.get("ops_saved", 0))
            nb_by_fam[fam][nb_name]["attempts"] += int(nbv.get("attempts", 0))
            nb_by_fam[fam][nb_name]["strict_wins"] += int(nbv.get("strict_wins", 0))
            nb_by_fam[fam][nb_name]["ops_saved"] += int(nbv.get("ops_saved", 0))

        pw_w = int(st.get("post_warm_wins", 0))
        pw_o = int(st.get("post_warm_ops_saved", 0))
        post_warm_global["wins"] += pw_w
        post_warm_global["ops_saved"] += pw_o
        post_warm_by_fam[fam]["wins"] += pw_w
        post_warm_by_fam[fam]["ops_saved"] += pw_o
        for mname, mvals in st.get("post_warm_attribution", {}).items():
            bm = post_warm_global["by_module"].setdefault(mname, {"wins": 0, "ops_saved": 0})
            bm["wins"] += int(mvals.get("wins", 0))
            bm["ops_saved"] += int(mvals.get("ops_saved", 0))

        row = {
            "id": pid,
            "cohort_family": fam,
            "meta_family": rec["meta_family"],
            "max_bits": rec["max_bits"],
            "n_targets": rec["n_targets"],
            "init_ops": vr_init.length,
            "init_pk": vr_init.peak_live_regs,
            "head_ops": vr_h.length,
            "head_pk": vr_h.peak_live_regs,
            "final_ops": vr_l.length,
            "final_pk": vr_l.peak_live_regs,
            "delta_ops_vs_init": d_ops_vs_init,
            "delta_ops": d_ops,
            "delta_pk": d_pk,
            "strict_op_win": strict_op_win,
            "strict_pk_only_win": strict_pk_only_win,
            "jaccard_vs_head": jdist,
            "lns_iters": st.get("lns_iters", 0),
            "lns_strict_wins": st.get("lns_strict_wins", 0),
            "lns_peak_wins": st.get("lns_peak_wins", 0),
            "lns_lateral_hops": st.get("lns_lateral_hops", 0),
            "post_warm_wins": pw_w,
            "post_warm_ops_saved": pw_o,
            "avg_freed_ops": st.get("avg_freed_ops", 0.0),
            "avg_freed_hubs": st.get("avg_freed_hubs", 0.0),
            "wall_sec": st.get("wall_sec", 0.0),
            "neighborhoods": nbs,
            "post_warm_attribution": st.get("post_warm_attribution", {}),
        }
        rows_out.append(row)

        fa = fam_agg.setdefault(fam, {
            "n": 0, "head_ops": 0, "final_ops": 0, "delta_ops": 0,
            "strict_op_wins": 0, "strict_pk_only_wins": 0, "ops_saved": 0,
            "head_pk48": 0, "final_pk48": 0, "pk48_cleared": 0, "pk48_introduced": 0,
            "jaccard_sum": 0.0, "iters_sum": 0, "freed_ops_sum": 0.0, "freed_hubs_sum": 0.0,
        })
        fa["n"] += 1
        fa["head_ops"] += vr_h.length
        fa["final_ops"] += vr_l.length
        fa["delta_ops"] += d_ops
        fa["strict_op_wins"] += int(strict_op_win)
        fa["strict_pk_only_wins"] += int(strict_pk_only_win)
        if strict_op_win:
            fa["ops_saved"] += -d_ops
        h48 = vr_h.peak_live_regs >= pz.registers
        f48 = vr_l.peak_live_regs >= pz.registers
        fa["head_pk48"] += int(h48)
        fa["final_pk48"] += int(f48)
        fa["pk48_cleared"] += int(h48 and not f48)
        fa["pk48_introduced"] += int(not h48 and f48)
        fa["jaccard_sum"] += jdist
        fa["iters_sum"] += int(st.get("lns_iters", 0))
        fa["freed_ops_sum"] += float(st.get("avg_freed_ops", 0.0))
        fa["freed_hubs_sum"] += float(st.get("avg_freed_hubs", 0.0))

    for fam, fa in fam_agg.items():
        n = max(1, fa["n"])
        fa["win_rate_pct"] = round(100.0 * fa["strict_op_wins"] / n, 1)
        fa["ops_per_puzzle"] = round(-fa["ops_saved"] / n, 3)
        fa["mean_jaccard"] = round(fa["jaccard_sum"] / n, 4)
        fa["mean_iters"] = round(fa["iters_sum"] / n, 1)
        fa["mean_freed_ops"] = round(fa["freed_ops_sum"] / n, 2)
        fa["mean_freed_hubs"] = round(fa["freed_hubs_sum"] / n, 2)
        del fa["jaccard_sum"], fa["iters_sum"], fa["freed_ops_sum"], fa["freed_hubs_sum"]

    winners_csv = RUN_DIR / "winners_v6_1_lns_130.csv"
    with winners_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "program"])
        for pid, pjson in winners_rows:
            w.writerow([pid, pjson])

    ver_win = run_verifier_json(winners_csv) if winners_rows else None
    if ver_win:
        print(
            f"[VERIFIED] winners_v6_1_lns_130.csv: valid={ver_win.get('valid_count')}/{ver_win.get('expected_count')} "
            f"errors={ver_win.get('error_count')} total_score={ver_win.get('total_score')} "
            f"pk48={ver_win.get('peak_live_at_cap_count')}",
            flush=True,
        )
        assert ver_win.get("valid_count") == len(winners_rows) and ver_win.get("error_count") == 0

    gpu_spend_sec = None
    gpu_spend_hr = None
    quota_before_p = RUN_DIR / "quota_before.json"
    quota_after_p = RUN_DIR / "quota_after.json"
    q_before = json.loads(quota_before_p.read_text(encoding="utf-8")) if quota_before_p.is_file() else None
    q_after = json.loads(quota_after_p.read_text(encoding="utf-8")) if quota_after_p.is_file() else None
    if q_before and q_after:
        s0 = q_before["resources"]["GPU"]["used_seconds"]
        s1 = q_after["resources"]["GPU"]["used_seconds"]
        gpu_spend_sec = s1 - s0
        gpu_spend_hr = round(gpu_spend_sec / 3600.0, 4)

    total_ops_saved = sum(-r["delta_ops"] for r in rows_out if r["strict_op_win"])
    ops_per_gpu_hr = round(total_ops_saved / gpu_spend_hr, 2) if (gpu_spend_hr and gpu_spend_hr > 0) else None

    top20 = sorted(rows_out, key=lambda r: (r["delta_ops"], r["delta_pk"], -r["head_ops"], r["id"]))[:20]

    analysis = {
        "batch_id": BATCH_ID,
        "head_total_1000_at_prep": cohort_meta["head_total_1000"],
        "head_total_1000_before": live_head_total_1000,
        "projected_new_head_1000": live_head_total_1000 - total_ops_saved,
        "head_total_130": sum(r["head_ops"] for r in rows_out),
        "final_total_130": sum(r["final_ops"] for r in rows_out),
        "delta_total_130": sum(r["delta_ops"] for r in rows_out),
        "total_strict_op_wins": len(op_winners_rows),
        "total_strict_pk_only_wins": len(pk_only_winners_rows),
        "total_winners_csv_rows": len(winners_rows),
        "total_ops_saved": total_ops_saved,
        "head_pk48_130": sum(fa["head_pk48"] for fa in fam_agg.values()),
        "final_pk48_130": sum(fa["final_pk48"] for fa in fam_agg.values()),
        "pk48_cleared_130": sum(fa["pk48_cleared"] for fa in fam_agg.values()),
        "pk48_introduced_130": sum(fa["pk48_introduced"] for fa in fam_agg.values()),
        "gpu_spend_sec": gpu_spend_sec,
        "gpu_spend_hr": gpu_spend_hr,
        "ops_per_gpu_hr": ops_per_gpu_hr,
        "quota_before": q_before,
        "quota_after": q_after,
        "shard_summaries": shard_summaries,
        "verifier_all_130": ver_all,
        "verifier_winners": ver_win,
        "by_family": fam_agg,
        "neighborhood_global": nb_global,
        "neighborhood_by_family": nb_by_fam,
        "post_warm_global": post_warm_global,
        "post_warm_by_family": post_warm_by_fam,
        "top20_wins": [
            {
                "id": r["id"], "family": r["cohort_family"], "max_bits": r["max_bits"], "n_targets": r["n_targets"],
                "head_ops": r["head_ops"], "head_pk": r["head_pk"], "final_ops": r["final_ops"], "final_pk": r["final_pk"],
                "delta_ops": r["delta_ops"], "delta_pk": r["delta_pk"], "jaccard_vs_head": r["jaccard_vs_head"],
                "lns_iters": r["lns_iters"], "post_warm_ops_saved": r["post_warm_ops_saved"],
                "nb_ops": {k: r["neighborhoods"].get(k, {}).get("ops_saved", 0) for k in ("hub_cluster", "worst_m", "early_epoch", "topo_window")},
            }
            for r in top20
        ],
        "pk_only_wins": [
            {"id": r["id"], "family": r["cohort_family"], "ops": r["final_ops"], "head_pk": r["head_pk"], "final_pk": r["final_pk"], "delta_pk": r["delta_pk"]}
            for r in rows_out if r["strict_pk_only_win"]
        ],
        "rows": rows_out,
    }
    (RUN_DIR / "local_analysis.json").write_text(json.dumps(analysis, indent=2) + "\n", encoding="utf-8")

    print("\n=== WAVE 38 HARVEST130 PER-FAMILY SUMMARY ===", flush=True)
    for fam in STRATA_ORDER:
        fa = fam_agg[fam]
        print(
            f"  {fam:6s} (n={fa['n']:2d}): op_wins={fa['strict_op_wins']:2d}/{fa['n']} ({fa['win_rate_pct']:5.1f}%) "
            f"pk_only={fa['strict_pk_only_wins']} saved=-{fa['ops_saved']} ({fa['ops_per_puzzle']:.2f}/pz) "
            f"pk48={fa['head_pk48']}->{fa['final_pk48']} (clr={fa['pk48_cleared']}, new={fa['pk48_introduced']}) "
            f"jdist={fa['mean_jaccard']:.4f}",
            flush=True,
        )
    print(
        f"=== TOTAL (130p): op_wins={analysis['total_strict_op_wins']}/130, "
        f"pk_only={analysis['total_strict_pk_only_wins']}, saved=-{total_ops_saved} ops "
        f"({analysis['head_total_1000_before']} -> {analysis['projected_new_head_1000']}), "
        f"pk48={analysis['head_pk48_130']}->{analysis['final_pk48_130']}, "
        f"gpu={gpu_spend_hr}h, ops/GPU-hr={ops_per_gpu_hr} ===",
        flush=True,
    )
    return 0
