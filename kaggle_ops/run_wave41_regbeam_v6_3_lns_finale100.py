#!/usr/bin/env python3
"""Offline wave41 regbeam v6 3 lns finale100 recipe. See the RegBeam preparation report for prerequisites."""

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
DATASET_TITLE = "Santa 2026 Wave41 RegBeam v6 3 LNS 100"
BATCH_ID = "wave41_regbeam_v6_3_lns_finale100"


W39_CSV = WORKSPACE_ROOT / "runs" / "wave39_cpu_tw9_hybrid160" / "new_head_160.csv"
W37_PILOT_ALL_CSV = WORKSPACE_ROOT / "runs" / "wave37_regbeam_v6_lns_pilot16" / "lns_pilot16_all.csv"
W37_HARVEST_FINAL_CSV = WORKSPACE_ROOT / "runs" / "wave37_regbeam_v6_lns_harvest100" / "lns_final_100.csv"
WAVE41_CPU_CSV = WORKSPACE_ROOT / "runs" / "wave41_cpu_tw9_freshlns160" / "new_head_160.csv"
WAVE41_GPU_EXCL_JSON = WORKSPACE_ROOT / "runs" / "wave41_cpu_tw9_freshlns160" / "gpu_100_excluded.json"

RUN_DIR = WORKSPACE_ROOT / "runs" / BATCH_ID
HEAD_CSV = WORKSPACE_ROOT / "submissions" / "cleanroom_wave8_current.csv"
INIT_HEAD_100_CSV = RUN_DIR / "init_head_100.csv"
COHORT_META_JSON = RUN_DIR / "cohort_meta_100.json"
SHARD0_IDS_TXT = RUN_DIR / "shard0_ids.txt"
SHARD1_IDS_TXT = RUN_DIR / "shard1_ids.txt"
PUZZLES_CSV = WORKSPACE_ROOT / "data" / "puzzles.csv"
META_JSON = WORKSPACE_ROOT / "benchmarks" / "scored_metadata.json"

TIERS_ORDER = ("tier1_v60_w39_ind", "tier2_top_ind50")
TIER1_TIME_SEC = 170
TIER2_TIME_SEC = 130
SEED_BASE = 410100


SHARD_RUNNER_SRC = r'''#!/usr/bin/env python3
"""Remote Kaggle 2x Tesla T4 GPU shard runner for Wave 41 Grand Finale (GPU-LNS-RegBeam v6.3 --lns-hub-only):
  - Both shards compile `make all` with strict 0-warning enforcement on v6.3 sources.
  - Shard 0 (--run-unit-tests) runs `./test_regbeam_v6_lns_gpu` (18/18 PASS required; aborts immediately on fail).
  - Each shard splits 50 puzzles evenly across 2xT4:
      GPU0 = 13 Tier 1 (170s/pz) + 12 Tier 2 (130s/pz) = 3,770s (62.8m)
      GPU1 = 12 Tier 1 (170s/pz) + 13 Tier 2 (130s/pz) = 3,730s (62.2m)
  - All 100 puzzles run with --lns-hub-only, --lns-warm-sec 22, --lns-iter-sec 10, fresh --seed base 410100.
  - Saves per-GPU CSV + JSON telemetry checkpoints directly in /kaggle/working.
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

TIER1_TIME_SEC = 170
TIER2_TIME_SEC = 130
LNS_ITER_SEC = 10
LNS_WARM_SEC = 22
BLOOM_MB = 4096
BEAM_WIDTH = 32768
EXPAND_WIDTH = 16384
RANGE_RADIUS = 128
ALPHA_SHARED = 0.45
SEED_BASE = 410100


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
    init_csv = work_root / "runners" / "init_head_100.csv"
    cohort_meta = json.loads((work_root / "runners" / "cohort_meta_100.json").read_text(encoding="utf-8"))
    puzzles_csv = find_puzzles_csv(os.environ.get("SANTA_PUZZLES_CSV"))
    env = dict(os.environ)

    tier_by_id = {r["id"]: r["cohort_tier"] for r in cohort_meta["puzzles"]}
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
    build_r = run_cap(["make", "all"], src_dir, env, 360)
    warn_lines = [
        ln for ln in (build_r["stderr"] + "\n" + build_r["stdout"]).splitlines()
        if "warning:" in ln.lower()
    ]
    print(
        f"=== BUILD make all rc={build_r['returncode']} dt={build_r['elapsed_sec']}s warnings={len(warn_lines)} ===",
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
        test_r = run_cap(["./test_regbeam_v6_lns_gpu"], src_dir, env, 480)
        passed_18 = (test_r["returncode"] == 0 and "(18/18)" in test_r["stdout"])
        unit_test_report = {
            "returncode": test_r["returncode"],
            "elapsed_sec": test_r["elapsed_sec"],
            "passed_18_of_18": passed_18,
            "stdout": test_r["stdout"],
            "stderr": test_r["stderr"],
        }
        (out_dir / f"shard{shard}_unit_tests.json").write_text(
            json.dumps(unit_test_report, indent=2) + "\n", encoding="utf-8"
        )
        print("=== UNIT TEST STDOUT ===\n" + test_r["stdout"], flush=True)
        if test_r["stderr"].strip():
            print("=== UNIT TEST STDERR ===\n" + test_r["stderr"], flush=True)
        print(f"=== UNIT TESTS 18/18 PASSED: {passed_18} ({test_r['elapsed_sec']}s) ===", flush=True)
        if not passed_18:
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
        lane_ids = gpu_ids[gid]
        t1_ids = [pid for pid in lane_ids if tier_by_id[pid] == "tier1_v60_w39_ind"]
        t2_ids = [pid for pid in lane_ids if tier_by_id[pid] == "tier2_top_ind50"]
        log_path = out_dir / f"lns_shard{shard}_gpu{gid}.log"
        lane_progs: dict[str, str] = {}
        lane_stats: list[dict] = []

        batches = []
        if t1_ids:
            batches.append(("tier1", t1_ids, TIER1_TIME_SEC, gpu_seeds[gid]))
        if t2_ids:
            batches.append(("tier2", t2_ids, TIER2_TIME_SEC, gpu_seeds[gid] + 10007))

        t0 = time.perf_counter()
        final_rc = 0
        with log_path.open("w", encoding="utf-8") as lf:
            for btag, bids, bsec, bseed in batches:
                sub_csv = out_dir / f"lns_shard{shard}_gpu{gid}_{btag}.csv"
                sub_stats = out_dir / f"lns_shard{shard}_stats_gpu{gid}_{btag}.json"
                cmd = [
                    bin_path,
                    "--puzzles", str(puzzles_csv),
                    "--ids", ",".join(bids),
                    "--lns-init", str(init_csv),
                    "--lns-time-sec", str(bsec),
                    "--lns-iter-sec", str(LNS_ITER_SEC),
                    "--lns-warm-sec", str(LNS_WARM_SEC),
                    "--lns-hub-only",
                    "--bloom-mb", str(BLOOM_MB),
                    "--beam-width", str(BEAM_WIDTH),
                    "--expand-width", str(EXPAND_WIDTH),
                    "--range-radius", str(RANGE_RADIUS),
                    "--alpha", str(ALPHA_SHARED),
                    "--gpu", str(gid),
                    "--seed", str(bseed),
                    "--out-csv", str(sub_csv),
                    "--stats-json", str(sub_stats),
                ]
                hdr = f"=== [s{shard}:gpu{gid}] batch={btag} n={len(bids)} time_sec={bsec} seed={bseed} ===\n"
                lf.write(hdr)
                lf.flush()
                print(hdr.rstrip(), flush=True)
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
                    print(f"[s{shard}:gpu{gid}:{btag}] {line.rstrip()}", flush=True)
                rc = proc.wait()
                lane_progs.update(load_csv_map(sub_csv))
                if sub_stats.is_file():
                    d = json.loads(sub_stats.read_text(encoding="utf-8"))
                    lane_stats.extend(d.get("puzzles", []))
                if rc != 0:
                    final_rc = rc
                    break

        write_csv(out_dir / f"lns_shard{shard}_gpu{gid}.csv", lane_ids, lane_progs)
        st_map = {x["id"]: x for x in lane_stats}
        ordered_lane_stats = [st_map[pid] for pid in lane_ids if pid in st_map]
        (out_dir / f"lns_shard{shard}_stats_gpu{gid}.json").write_text(
            json.dumps({"puzzles": ordered_lane_stats}, indent=2) + "\n", encoding="utf-8"
        )
        gpu_rc[gid] = final_rc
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
        "stage": f"wave41_regbeam_v6_3_lns_finale100_shard{shard}",
        "shard": shard,
        "expected_count": len(shard_ids),
        "solved_count": len(merged_progs),
        "build_sec": build_r["elapsed_sec"],
        "build_warnings": len(warn_lines),
        "unit_tests": (
            {
                "passed_18_of_18": unit_test_report["passed_18_of_18"],
                "elapsed_sec": unit_test_report["elapsed_sec"],
            }
            if unit_test_report is not None else None
        ),
        "gpu_wall_sec": gpu_wall,
        "total_wall_sec": round(time.perf_counter() - t_all, 2),
        "gpu_rc": gpu_rc,
        "gpu_dt": gpu_dt,
        "config": {
            "version": "v6.3",
            "tier1_time_sec": TIER1_TIME_SEC,
            "tier2_time_sec": TIER2_TIME_SEC,
            "lns_iter_sec": LNS_ITER_SEC,
            "lns_warm_sec": LNS_WARM_SEC,
            "lns_hub_only": True,
            "max_hub_m": 11,
            "schedule": ["hub_cluster (100%, worst_m fallback only if no valid hub)"],
            "bloom_mb": BLOOM_MB,
            "beam_width": BEAM_WIDTH,
            "expand_width": EXPAND_WIDTH,
            "range_radius": RANGE_RADIUS,
            "alpha_shared": ALPHA_SHARED,
            "seed_base": SEED_BASE,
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


def snake_assign_4lanes(recs_sorted: List[Dict], target_cap: Dict[int, int]) -> Dict[int, List[Dict]]:
    """Snake-balance sorted records across 4 lanes respecting exact per-lane capacities."""
    lanes: Dict[int, List[Dict]] = {0: [], 1: [], 2: [], 3: []}
    for idx, rec in enumerate(recs_sorted):
        blk = idx // 4
        order = [0, 1, 2, 3] if (blk % 2 == 0) else [3, 2, 1, 0]
        cands = [lid for lid in order if len(lanes[lid]) < target_cap[lid]]
        cands.sort(key=lambda lid: (len(lanes[lid]), sum(x["head_ops"] for x in lanes[lid]), order.index(lid)))
        lanes[cands[0]].append(rec)
    return lanes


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

    w39_ids = set(load_csv_map(W39_CSV).keys())
    assert len(w39_ids) == 160, f"Expected 160 W39 rows, got {len(w39_ids)}"

    w37_pilot_ids = set(load_csv_map(W37_PILOT_ALL_CSV).keys())
    w37_harvest_ids = set(load_csv_map(W37_HARVEST_FINAL_CSV).keys())
    v60_ids = w37_pilot_ids | w37_harvest_ids
    print(
        f"[prep] Pools: W39={len(w39_ids)}, W37 Pilot={len(w37_pilot_ids)}, W37 Harvest={len(w37_harvest_ids)}, v60_union={len(v60_ids)}",
        flush=True,
    )

    # Tier 1: ALL pid in (v60_ids & w39_ids) with predicted_family == "independent" and max_target_bits >= 46
    tier1_recs: List[Dict] = []
    for pid, m in meta_by_id.items():
        if pid not in (v60_ids & w39_ids):
            continue
        if m["predicted_family"] != "independent":
            continue
        pz = pzs[pid]
        mb = max(int(t).bit_length() for t in pz.targets)
        if mb < 46:
            continue
        vr = verify_program(pz, json.loads(head_raw[pid]))
        assert vr.valid and vr.peak_live_regs <= pz.registers, f"Invalid head row for {pid}"
        tier1_recs.append({
            "id": pid,
            "cohort_tier": "tier1_v60_w39_ind",
            "sub_stratum": "tier1_ind60" if mb >= 55 else "tier1_ind50",
            "meta_family": m["predicted_family"],
            "max_bits": mb,
            "n_targets": len(pz.targets),
            "registers": pz.registers,
            "head_ops": vr.length,
            "head_pk": vr.peak_live_regs,
            "time_budget_sec": TIER1_TIME_SEC,
            "in_w39": True,
            "v60_source": ("W37 Pilot" if pid in w37_pilot_ids else "W37 Harvest"),
        })

    tier1_recs.sort(key=lambda r: (-r["head_ops"], r["id"]))
    tier1_ids = {r["id"] for r in tier1_recs}
    t1_ind60 = sum(1 for r in tier1_recs if r["sub_stratum"] == "tier1_ind60")
    t1_ind50 = sum(1 for r in tier1_recs if r["sub_stratum"] == "tier1_ind50")
    assert len(tier1_recs) == 50 and t1_ind60 == 49 and t1_ind50 == 1, (
        f"Expected 50 Tier 1 (49 ind60 + 1 ind50), got {len(tier1_recs)} ({t1_ind60} + {t1_ind50})"
    )

    # Tier 2: Top 50 remaining predicted_family == "independent" with 46 <= max_target_bits <= 54
    # sorted by (0 if pid in w39_ids else 1, -head_len, pid)
    t2_cands: List[Dict] = []
    for pid, m in meta_by_id.items():
        if pid in tier1_ids or m["predicted_family"] != "independent":
            continue
        pz = pzs[pid]
        mb = max(int(t).bit_length() for t in pz.targets)
        if not (46 <= mb <= 54):
            continue
        vr = verify_program(pz, json.loads(head_raw[pid]))
        assert vr.valid and vr.peak_live_regs <= pz.registers, f"Invalid head row for {pid}"
        in_w39 = pid in w39_ids
        t2_cands.append({
            "id": pid,
            "cohort_tier": "tier2_top_ind50",
            "sub_stratum": "tier2_w39_ind50" if in_w39 else "tier2_other_ind50",
            "meta_family": m["predicted_family"],
            "max_bits": mb,
            "n_targets": len(pz.targets),
            "registers": pz.registers,
            "head_ops": vr.length,
            "head_pk": vr.peak_live_regs,
            "time_budget_sec": TIER2_TIME_SEC,
            "in_w39": in_w39,
            "v60_source": ("W37 Pilot" if pid in w37_pilot_ids else ("W37 Harvest" if pid in w37_harvest_ids else "v61_or_other")),
        })

    t2_cands.sort(key=lambda r: (0 if r["in_w39"] else 1, -r["head_ops"], r["id"]))
    tier2_recs = t2_cands[:50]
    t2_w39 = sum(1 for r in tier2_recs if r["in_w39"])
    t2_other = len(tier2_recs) - t2_w39
    assert len(tier2_recs) == 50 and t2_w39 == 9 and t2_other == 41, (
        f"Expected 50 Tier 2 (9 W39 + 41 other), got {len(tier2_recs)} ({t2_w39} + {t2_other})"
    )

    cohort = tier1_recs + tier2_recs
    cohort_id_set = {r["id"] for r in cohort}
    assert len(cohort) == 100 and len(cohort_id_set) == 100, f"Expected 100 unique puzzles, got {len(cohort_id_set)}"

    # Cross-check ZERO overlap with concurrent Wave 41 CPU sweep
    cpu_overlap_checked = False
    if WAVE41_CPU_CSV.is_file():
        w41_cpu_ids = set(load_csv_map(WAVE41_CPU_CSV).keys())
        ov = cohort_id_set & w41_cpu_ids
        assert len(ov) == 0, f"FATAL: Overlap with concurrent Wave 41 CPU sweep: {sorted(ov)}"
        cpu_overlap_checked = True
        print(f"[prep] Verified ZERO overlap with {WAVE41_CPU_CSV.name} ({len(w41_cpu_ids)} CPU puzzles)", flush=True)
    if WAVE41_GPU_EXCL_JSON.is_file():
        excl = json.loads(WAVE41_GPU_EXCL_JSON.read_text(encoding="utf-8"))
        assert tier1_ids == set(excl.get("gpu_t1", [])), "Tier 1 mismatch vs Wave 41 CPU gpu_100_excluded.json"
        assert {r["id"] for r in tier2_recs} == set(excl.get("gpu_t2", [])), (
            "Tier 2 mismatch vs Wave 41 CPU gpu_100_excluded.json"
        )
        print("[prep] Verified 100% exact match with gpu_100_excluded.json (Tier 1 = 50, Tier 2 = 50)", flush=True)

    # Snake-balance Tier 1 (50p @ 170s) across 4 lanes:
    # lane 0 = s0_g0 (13), lane 1 = s1_g0 (13), lane 2 = s0_g1 (12), lane 3 = s1_g1 (12)
    t1_lanes = snake_assign_4lanes(tier1_recs, {0: 13, 1: 13, 2: 12, 3: 12})

    # Snake-balance Tier 2 (50p @ 130s, sorted by -head_ops for tightest length balance) across 4 lanes:
    # lane 0 = s0_g0 (12), lane 1 = s1_g0 (12), lane 2 = s0_g1 (13), lane 3 = s1_g1 (13)
    t2_by_len = sorted(tier2_recs, key=lambda r: (-r["head_ops"], r["id"]))
    t2_lanes = snake_assign_4lanes(t2_by_len, {0: 12, 1: 12, 2: 13, 3: 13})

    lanes: Dict[int, List[Dict]] = {
        lid: sorted(t1_lanes[lid], key=lambda r: (-r["head_ops"], r["id"]))
        + sorted(t2_lanes[lid], key=lambda r: (-r["head_ops"], r["id"]))
        for lid in (0, 1, 2, 3)
    }

    s0_g0 = [r["id"] for r in lanes[0]]
    s0_g1 = [r["id"] for r in lanes[2]]
    s1_g0 = [r["id"] for r in lanes[1]]
    s1_g1 = [r["id"] for r in lanes[3]]
    shard0_ids = s0_g0 + s0_g1
    shard1_ids = s1_g0 + s1_g1
    ordered_ids = [r["id"] for r in cohort]

    assert len(s0_g0) == 25 and len(s0_g1) == 25 and len(s1_g0) == 25 and len(s1_g1) == 25
    assert len(shard0_ids) == 50 and len(shard1_ids) == 50
    assert set(shard0_ids) | set(shard1_ids) == set(ordered_ids)
    assert len(set(shard0_ids) & set(shard1_ids)) == 0

    for name, recs in [("s0_g0", lanes[0]), ("s0_g1", lanes[2]), ("s1_g0", lanes[1]), ("s1_g1", lanes[3])]:
        c_t1 = sum(1 for r in recs if r["cohort_tier"] == "tier1_v60_w39_ind")
        c_t2 = sum(1 for r in recs if r["cohort_tier"] == "tier2_top_ind50")
        tot = sum(r["head_ops"] for r in recs)
        tsec = sum(r["time_budget_sec"] for r in recs)
        pk48 = sum(1 for r in recs if r["head_pk"] >= r["registers"])
        print(
            f"  [lane] {name}: n={len(recs)} (tier1={c_t1}@170s, tier2={c_t2}@130s) "
            f"sum_head_ops={tot} est_gpu_sec={tsec} ({tsec/60.0:.2f}m) pk48={pk48}",
            flush=True,
        )

    with INIT_HEAD_100_CSV.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "program"])
        for pid in ordered_ids:
            w.writerow([pid, head_raw[pid]])

    SHARD0_IDS_TXT.write_text("\n".join(shard0_ids) + "\n", encoding="utf-8")
    SHARD1_IDS_TXT.write_text("\n".join(shard1_ids) + "\n", encoding="utf-8")

    meta_out = {
        "head_total_1000": head_total,
        "cpu_wave41_overlap_checked": cpu_overlap_checked,
        "cpu_wave41_overlap_count": 0,
        "tier1_count": len(tier1_recs),
        "tier1_ind60_count": t1_ind60,
        "tier1_ind50_count": t1_ind50,
        "tier2_count": len(tier2_recs),
        "tier2_w39_ind50_count": t2_w39,
        "tier2_other_ind50_count": t2_other,
        "total_puzzles": len(cohort),
        "tier1_time_sec": TIER1_TIME_SEC,
        "tier2_time_sec": TIER2_TIME_SEC,
        "seed_base": SEED_BASE,
        "ordered_ids": ordered_ids,
        "shard0_ids": shard0_ids,
        "shard1_ids": shard1_ids,
        "shard0_gpu0_ids": s0_g0,
        "shard0_gpu1_ids": s0_g1,
        "shard1_gpu0_ids": s1_g0,
        "shard1_gpu1_ids": s1_g1,
        "puzzles": cohort,
    }
    COHORT_META_JSON.write_text(json.dumps(meta_out, indent=2) + "\n", encoding="utf-8")

    ver_init = run_verifier_json(INIT_HEAD_100_CSV)
    print(
        f"[VERIFIED] init_head_100.csv: valid={ver_init.get('valid_count')}/{ver_init.get('expected_count')} "
        f"errors={ver_init.get('error_count')} total_score={ver_init.get('total_score')} "
        f"pk48={ver_init.get('peak_live_at_cap_count')}",
        flush=True,
    )
    assert ver_init.get("valid_count") == 100 and ver_init.get("error_count") == 0
    return 0


def stage_dataset(username: str) -> dict:
    if not INIT_HEAD_100_CSV.is_file() or not COHORT_META_JSON.is_file():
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
            (INIT_HEAD_100_CSV, "runners/init_head_100.csv"),
            (COHORT_META_JSON, "runners/cohort_meta_100.json"),
            (SHARD0_IDS_TXT, "runners/shard0_ids.txt"),
            (SHARD1_IDS_TXT, "runners/shard1_ids.txt"),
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


def summarize_slice(rows: List[Dict]) -> Dict:
    n = len(rows)
    if n == 0:
        return {"n": 0}
    op_wins = sum(1 for r in rows if r["strict_op_win"])
    pk_only = sum(1 for r in rows if r["strict_pk_only_win"])
    ops_saved = sum(-r["delta_ops"] for r in rows if r["strict_op_win"])
    return {
        "n": n,
        "head_ops_min": min(r["head_ops"] for r in rows),
        "head_ops_max": max(r["head_ops"] for r in rows),
        "strict_op_wins": op_wins,
        "win_rate_pct": round(100.0 * op_wins / n, 1),
        "strict_pk_only_wins": pk_only,
        "ops_saved": ops_saved,
        "ops_per_puzzle": round(-ops_saved / n, 3),
        "mean_jaccard": round(sum(r["jaccard_vs_head"] for r in rows) / n, 4),
    }


def analyze_and_verify() -> int:
    from src.verifier import load_puzzles, verify_program

    cohort_meta = json.loads(COHORT_META_JSON.read_text(encoding="utf-8"))
    ordered_ids: List[str] = cohort_meta["ordered_ids"]
    rec_by_id: Dict[str, Dict] = {r["id"]: r for r in cohort_meta["puzzles"]}

    merged_progs: Dict[str, str] = {}
    stats_by_id: Dict[str, Dict] = {}
    shard_summaries: Dict[str, Dict] = {}
    unit_tests_s0: Dict | None = None

    for s in (0, 1):
        sdir = RUN_DIR / f"shard{s}"
        for cand in [
            sdir / f"lns_shard{s}_gpu0_tier1.csv",
            sdir / f"lns_shard{s}_gpu0_tier2.csv",
            sdir / f"lns_shard{s}_gpu1_tier1.csv",
            sdir / f"lns_shard{s}_gpu1_tier2.csv",
            sdir / f"lns_shard{s}_gpu0.csv",
            sdir / f"lns_shard{s}_gpu1.csv",
            sdir / f"lns_shard{s}_all.csv",
        ]:
            merged_progs.update(load_csv_map(cand))
        for sp in [
            sdir / f"lns_shard{s}_stats_gpu0_tier1.json",
            sdir / f"lns_shard{s}_stats_gpu0_tier2.json",
            sdir / f"lns_shard{s}_stats_gpu1_tier1.json",
            sdir / f"lns_shard{s}_stats_gpu1_tier2.json",
            sdir / f"lns_shard{s}_stats_gpu0.json",
            sdir / f"lns_shard{s}_stats_gpu1.json",
        ]:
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
        ut_p = sdir / f"shard{s}_unit_tests.json"
        if s == 0 and ut_p.is_file():
            unit_tests_s0 = json.loads(ut_p.read_text(encoding="utf-8"))

    missing = [pid for pid in ordered_ids if pid not in merged_progs]
    if missing:
        print(f"[ERROR] Missing {len(missing)} puzzle outputs: {missing[:10]}", flush=True)
        return 1

    pzs = load_puzzles(PUZZLES_CSV)
    head_map = load_csv_map(HEAD_CSV)
    init_map = load_csv_map(INIT_HEAD_100_CSV)

    # Strict monotonicity guard vs init_head_100.csv
    monotone_progs: Dict[str, str] = {}
    regressions_guarded = 0
    for pid in ordered_ids:
        pz = pzs[pid]
        vr_i = verify_program(pz, json.loads(init_map[pid]))
        vr_c = verify_program(pz, json.loads(merged_progs[pid]))
        assert vr_i.valid and vr_i.peak_live_regs <= pz.registers
        assert vr_c.valid and vr_c.peak_live_regs <= pz.registers, f"Invalid solver output for {pid}: {vr_c.error}"
        if vr_c.length < vr_i.length or (vr_c.length == vr_i.length and vr_c.peak_live_regs <= vr_i.peak_live_regs):
            monotone_progs[pid] = merged_progs[pid]
        else:
            regressions_guarded += 1
            monotone_progs[pid] = init_map[pid]
    assert regressions_guarded == 0, f"Unexpected non-monotone outputs: {regressions_guarded}"

    final_csv = RUN_DIR / "lns_final_100.csv"
    with final_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "program"])
        for pid in ordered_ids:
            w.writerow([pid, monotone_progs[pid]])

    ver_all = run_verifier_json(final_csv)
    print(
        f"[VERIFIED] lns_final_100.csv: valid={ver_all.get('valid_count')}/{ver_all.get('expected_count')} "
        f"errors={ver_all.get('error_count')} total_score={ver_all.get('total_score')} "
        f"pk48={ver_all.get('peak_live_at_cap_count')}",
        flush=True,
    )
    assert ver_all.get("valid_count") == 100 and ver_all.get("error_count") == 0

    live_head_total_1000 = sum(len(json.loads(v)) for v in head_map.values())
    print(f"[analyze] Live Head CSV ({HEAD_CSV.name}): {len(head_map)} rows, total_ops={live_head_total_1000}", flush=True)

    winners_rows: List[Tuple[str, str]] = []
    op_winners_rows: List[Tuple[str, str]] = []
    pk_only_winners_rows: List[Tuple[str, str]] = []
    rows_out: List[Dict] = []
    tier_agg: Dict[str, Dict] = {}
    nb_global: Dict[str, Dict] = {
        k: {"attempts": 0, "strict_wins": 0, "peak_wins": 0, "lateral_hops": 0, "ops_saved": 0}
        for k in ("hub_cluster", "worst_m", "early_epoch", "topo_window")
    }
    nb_by_tier: Dict[str, Dict[str, Dict]] = {
        tier: {
            k: {"attempts": 0, "strict_wins": 0, "ops_saved": 0}
            for k in ("hub_cluster", "worst_m", "early_epoch", "topo_window")
        }
        for tier in TIERS_ORDER
    }
    post_warm_global: Dict = {"wins": 0, "ops_saved": 0, "by_module": {}}
    post_warm_by_tier = {tier: {"wins": 0, "ops_saved": 0} for tier in TIERS_ORDER}

    for pid in ordered_ids:
        rec = rec_by_id[pid]
        tier = rec["cohort_tier"]
        pz = pzs[pid]
        vr_init = verify_program(pz, json.loads(init_map[pid]))
        vr_h = verify_program(pz, json.loads(head_map[pid]))
        vr_l = verify_program(pz, json.loads(monotone_progs[pid]))
        assert vr_init.valid and vr_h.valid and vr_l.valid and vr_l.peak_live_regs <= pz.registers

        d_ops_vs_init = vr_l.length - vr_init.length
        d_ops = vr_l.length - vr_h.length
        d_pk = vr_l.peak_live_regs - vr_h.peak_live_regs
        strict_op_win = d_ops < 0
        strict_pk_only_win = (d_ops == 0 and d_pk < 0)
        if strict_op_win:
            op_winners_rows.append((pid, monotone_progs[pid]))
            winners_rows.append((pid, monotone_progs[pid]))
        elif strict_pk_only_win:
            pk_only_winners_rows.append((pid, monotone_progs[pid]))
            winners_rows.append((pid, monotone_progs[pid]))

        jv_h = replay_value_set(pz.starting_values, head_map[pid])
        jv_l = replay_value_set(pz.starting_values, monotone_progs[pid])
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
            nb_by_tier[tier][nb_name]["attempts"] += int(nbv.get("attempts", 0))
            nb_by_tier[tier][nb_name]["strict_wins"] += int(nbv.get("strict_wins", 0))
            nb_by_tier[tier][nb_name]["ops_saved"] += int(nbv.get("ops_saved", 0))

        pw_w = int(st.get("post_warm_wins", 0))
        pw_o = int(st.get("post_warm_ops_saved", 0))
        post_warm_global["wins"] += pw_w
        post_warm_global["ops_saved"] += pw_o
        post_warm_by_tier[tier]["wins"] += pw_w
        post_warm_by_tier[tier]["ops_saved"] += pw_o
        for mname, mvals in st.get("post_warm_attribution", {}).items():
            bm = post_warm_global["by_module"].setdefault(mname, {"wins": 0, "ops_saved": 0})
            bm["wins"] += int(mvals.get("wins", 0))
            bm["ops_saved"] += int(mvals.get("ops_saved", 0))

        row = {
            "id": pid,
            "cohort_tier": tier,
            "sub_stratum": rec["sub_stratum"],
            "meta_family": rec["meta_family"],
            "in_w39": rec["in_w39"],
            "v60_source": rec["v60_source"],
            "max_bits": rec["max_bits"],
            "n_targets": rec["n_targets"],
            "time_budget_sec": rec["time_budget_sec"],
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

        ta = tier_agg.setdefault(tier, {
            "n": 0, "head_ops": 0, "final_ops": 0, "delta_ops": 0,
            "strict_op_wins": 0, "strict_pk_only_wins": 0, "ops_saved": 0,
            "head_pk48": 0, "final_pk48": 0, "pk48_cleared": 0, "pk48_introduced": 0,
            "jaccard_sum": 0.0, "iters_sum": 0, "freed_ops_sum": 0.0, "freed_hubs_sum": 0.0,
        })
        ta["n"] += 1
        ta["head_ops"] += vr_h.length
        ta["final_ops"] += vr_l.length
        ta["delta_ops"] += d_ops
        ta["strict_op_wins"] += int(strict_op_win)
        ta["strict_pk_only_wins"] += int(strict_pk_only_win)
        if strict_op_win:
            ta["ops_saved"] += -d_ops
        h48 = vr_h.peak_live_regs >= pz.registers
        f48 = vr_l.peak_live_regs >= pz.registers
        ta["head_pk48"] += int(h48)
        ta["final_pk48"] += int(f48)
        ta["pk48_cleared"] += int(h48 and not f48)
        ta["pk48_introduced"] += int(not h48 and f48)
        ta["jaccard_sum"] += jdist
        ta["iters_sum"] += int(st.get("lns_iters", 0))
        ta["freed_ops_sum"] += float(st.get("avg_freed_ops", 0.0))
        ta["freed_hubs_sum"] += float(st.get("avg_freed_hubs", 0.0))

    for tier, ta in tier_agg.items():
        n = max(1, ta["n"])
        ta["win_rate_pct"] = round(100.0 * ta["strict_op_wins"] / n, 1)
        ta["ops_per_puzzle"] = round(-ta["ops_saved"] / n, 3)
        ta["mean_jaccard"] = round(ta["jaccard_sum"] / n, 4)
        ta["mean_iters"] = round(ta["iters_sum"] / n, 1)
        ta["mean_freed_ops"] = round(ta["freed_ops_sum"] / n, 2)
        ta["mean_freed_hubs"] = round(ta["freed_hubs_sum"] / n, 2)
        del ta["jaccard_sum"], ta["iters_sum"], ta["freed_ops_sum"], ta["freed_hubs_sum"]

    # Length-stratified yield curves & sub-strata breakdown
    length_slices: Dict[str, Dict] = {}
    for tier in TIERS_ORDER:
        trows = sorted([r for r in rows_out if r["cohort_tier"] == tier], key=lambda r: (-r["head_ops"], r["id"]))
        mid = len(trows) // 2
        length_slices[f"{tier}_top_half"] = summarize_slice(trows[:mid])
        length_slices[f"{tier}_bottom_half"] = summarize_slice(trows[mid:])

    for sub in ("tier1_ind60", "tier1_ind50", "tier2_w39_ind50", "tier2_other_ind50"):
        length_slices[sub] = summarize_slice([r for r in rows_out if r["sub_stratum"] == sub])

    winners_csv = RUN_DIR / "winners_v6_3_lns_100.csv"
    with winners_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "program"])
        for pid, pjson in winners_rows:
            w.writerow([pid, pjson])

    ver_win = run_verifier_json(winners_csv) if winners_rows else None
    if ver_win:
        print(
            f"[VERIFIED] winners_v6_3_lns_100.csv: valid={ver_win.get('valid_count')}/{ver_win.get('expected_count')} "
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
        "head_total_100": sum(r["head_ops"] for r in rows_out),
        "final_total_100": sum(r["final_ops"] for r in rows_out),
        "delta_total_100": sum(r["delta_ops"] for r in rows_out),
        "total_strict_op_wins": len(op_winners_rows),
        "total_strict_pk_only_wins": len(pk_only_winners_rows),
        "total_winners_csv_rows": len(winners_rows),
        "total_ops_saved": total_ops_saved,
        "head_pk48_100": sum(ta["head_pk48"] for ta in tier_agg.values()),
        "final_pk48_100": sum(ta["final_pk48"] for ta in tier_agg.values()),
        "pk48_cleared_100": sum(ta["pk48_cleared"] for ta in tier_agg.values()),
        "pk48_introduced_100": sum(ta["pk48_introduced"] for ta in tier_agg.values()),
        "gpu_spend_sec": gpu_spend_sec,
        "gpu_spend_hr": gpu_spend_hr,
        "ops_per_gpu_hr": ops_per_gpu_hr,
        "quota_before": q_before,
        "quota_after": q_after,
        "unit_tests_shard0": (
            {
                "passed_18_of_18": unit_tests_s0.get("passed_18_of_18"),
                "returncode": unit_tests_s0.get("returncode"),
                "elapsed_sec": unit_tests_s0.get("elapsed_sec"),
            }
            if unit_tests_s0 else None
        ),
        "shard_summaries": shard_summaries,
        "verifier_all_100": ver_all,
        "verifier_winners": ver_win,
        "by_tier": tier_agg,
        "length_slices": length_slices,
        "neighborhood_global": nb_global,
        "neighborhood_by_tier": nb_by_tier,
        "post_warm_global": post_warm_global,
        "post_warm_by_tier": post_warm_by_tier,
        "top20_wins": [
            {
                "id": r["id"], "tier": r["cohort_tier"], "sub_stratum": r["sub_stratum"],
                "max_bits": r["max_bits"], "n_targets": r["n_targets"], "in_w39": r["in_w39"],
                "head_ops": r["head_ops"], "head_pk": r["head_pk"], "final_ops": r["final_ops"], "final_pk": r["final_pk"],
                "delta_ops": r["delta_ops"], "delta_pk": r["delta_pk"], "jaccard_vs_head": r["jaccard_vs_head"],
                "lns_iters": r["lns_iters"], "post_warm_ops_saved": r["post_warm_ops_saved"],
                "nb_ops": {k: r["neighborhoods"].get(k, {}).get("ops_saved", 0) for k in ("hub_cluster", "worst_m", "early_epoch", "topo_window")},
            }
            for r in top20
        ],
        "pk_only_wins": [
            {"id": r["id"], "tier": r["cohort_tier"], "sub_stratum": r["sub_stratum"], "ops": r["final_ops"], "head_pk": r["head_pk"], "final_pk": r["final_pk"], "delta_pk": r["delta_pk"]}
            for r in rows_out if r["strict_pk_only_win"]
        ],
        "pk48_transitions": [
            {"id": r["id"], "tier": r["cohort_tier"], "sub_stratum": r["sub_stratum"], "head_ops": r["head_ops"], "final_ops": r["final_ops"], "head_pk": r["head_pk"], "final_pk": r["final_pk"]}
            for r in rows_out if (r["head_pk"] >= pzs[r["id"]].registers) != (r["final_pk"] >= pzs[r["id"]].registers)
        ],
        "rows": rows_out,
    }
    (RUN_DIR / "local_analysis.json").write_text(json.dumps(analysis, indent=2) + "\n", encoding="utf-8")

    print("\n=== WAVE 41 GRAND FINALE PER-TIER SUMMARY ===", flush=True)
    for tier in TIERS_ORDER:
        ta = tier_agg[tier]
        print(
            f"  {tier:20s} (n={ta['n']:2d}): op_wins={ta['strict_op_wins']:2d}/{ta['n']} ({ta['win_rate_pct']:5.1f}%) "
            f"pk_only={ta['strict_pk_only_wins']} saved=-{ta['ops_saved']} ({ta['ops_per_puzzle']:.3f}/pz) "
            f"pk48={ta['head_pk48']}->{ta['final_pk48']} (clr={ta['pk48_cleared']}, new={ta['pk48_introduced']}) "
            f"jdist={ta['mean_jaccard']:.4f}",
            flush=True,
        )
    print(
        f"=== TOTAL (100p): op_wins={analysis['total_strict_op_wins']}/100, "
        f"pk_only={analysis['total_strict_pk_only_wins']}, saved=-{total_ops_saved} ops "
        f"({analysis['head_total_1000_before']} -> {analysis['projected_new_head_1000']}), "
        f"pk48={analysis['head_pk48_100']}->{analysis['final_pk48_100']} "
        f"(clr={analysis['pk48_cleared_100']}, new={analysis['pk48_introduced_100']}), "
        f"hc_att={nb_global['hub_cluster']['attempts']}, wm_att={nb_global['worst_m']['attempts']}, "
        f"tw_att={nb_global['topo_window']['attempts']}, ee_att={nb_global['early_epoch']['attempts']}, "
        f"gpu={gpu_spend_hr}h, ops/GPU-hr={ops_per_gpu_hr} ===",
        flush=True,
    )
    return 0
