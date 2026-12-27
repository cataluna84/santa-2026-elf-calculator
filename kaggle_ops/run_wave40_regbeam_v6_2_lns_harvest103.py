#!/usr/bin/env python3
"""Offline wave40 regbeam v6 2 lns harvest103 recipe. See the RegBeam preparation report for prerequisites."""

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
DATASET_TITLE = "Santa 2026 Wave40 RegBeam v6 2 LNS 103"
BATCH_ID = "wave40_regbeam_v6_2_lns_harvest103"


W39_EXCL_CSV = WORKSPACE_ROOT / "runs" / "wave39_cpu_tw9_hybrid160" / "new_head_160.csv"
W37_PILOT_ALL_CSV = WORKSPACE_ROOT / "runs" / "wave37_regbeam_v6_lns_pilot16" / "lns_pilot16_all.csv"
W37_HARVEST_FINAL_CSV = WORKSPACE_ROOT / "runs" / "wave37_regbeam_v6_lns_harvest100" / "lns_final_100.csv"

RUN_DIR = WORKSPACE_ROOT / "runs" / BATCH_ID
HEAD_CSV = WORKSPACE_ROOT / "submissions" / "cleanroom_wave8_current.csv"
INIT_HEAD_103_CSV = RUN_DIR / "init_head_103.csv"
COHORT_META_JSON = RUN_DIR / "cohort_meta_103.json"
SHARD0_IDS_TXT = RUN_DIR / "shard0_ids.txt"
SHARD1_IDS_TXT = RUN_DIR / "shard1_ids.txt"
PUZZLES_CSV = WORKSPACE_ROOT / "data" / "puzzles.csv"
META_JSON = WORKSPACE_ROOT / "benchmarks" / "scored_metadata.json"

STRATA_ORDER = ("mix36_45", "v60_upgrade_mix60", "v60_upgrade_ind")
TIME_BUDGET_SEC = 135
SEED_BASE = 400103


SHARD_RUNNER_SRC = r'''#!/usr/bin/env python3
"""Remote Kaggle 2x Tesla T4 GPU shard runner for Wave 40 Track B (GPU-LNS-RegBeam v6.2 Harvest103):
  - Both shards compile `make all` with strict 0-warning enforcement on unmodified v6.2 sources.
  - Shard 0 runs 26 puzzles on GPU0 + 26 puzzles on GPU1 concurrently (52 total).
  - Shard 1 runs 26 puzzles on GPU0 + 25 puzzles on GPU1 concurrently (51 total).
  - All 103 puzzles run at 135s/pz, --lns-warm-sec 22, --lns-hub-heavy [hc, hc, hc, wm], fresh --seed base 400103.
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

LNS_TIME_SEC = 135
LNS_ITER_SEC = 10
LNS_WARM_SEC = 22
BLOOM_MB = 4096
BEAM_WIDTH = 32768
EXPAND_WIDTH = 16384
RANGE_RADIUS = 128
ALPHA_SHARED = 0.45
SEED_BASE = 400103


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
    args = ap.parse_args()

    t_all = time.perf_counter()
    shard = args.shard
    work_root = Path(os.environ.get("SANTA_WORK_DIR", ".")).resolve()
    out_dir = Path(os.environ.get("SANTA_OUTPUT_DIR", "/kaggle/working")).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    src_dir = work_root / "cuda" / "regbeam_v6_lns_gpu"
    init_csv = work_root / "runners" / "init_head_103.csv"
    cohort_meta = json.loads((work_root / "runners" / "cohort_meta_103.json").read_text(encoding="utf-8"))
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
        bseed = gpu_seeds[gid]
        log_path = out_dir / f"lns_shard{shard}_gpu{gid}.log"
        out_csv = out_dir / f"lns_shard{shard}_gpu{gid}.csv"
        out_stats = out_dir / f"lns_shard{shard}_stats_gpu{gid}.json"

        cmd = [
            bin_path,
            "--puzzles", str(puzzles_csv),
            "--ids", ",".join(lane_ids),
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
            "--seed", str(bseed),
            "--out-csv", str(out_csv),
            "--stats-json", str(out_stats),
        ]

        t0 = time.perf_counter()
        hdr = f"=== [s{shard}:gpu{gid}] n={len(lane_ids)} time_sec={LNS_TIME_SEC} seed={bseed} ===\n"
        with log_path.open("w", encoding="utf-8") as lf:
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
        "stage": f"wave40_regbeam_v6_2_lns_harvest103_shard{shard}",
        "shard": shard,
        "expected_count": len(shard_ids),
        "solved_count": len(merged_progs),
        "build_sec": build_r["elapsed_sec"],
        "build_warnings": len(warn_lines),
        "gpu_wall_sec": gpu_wall,
        "total_wall_sec": round(time.perf_counter() - t_all, 2),
        "gpu_rc": gpu_rc,
        "gpu_dt": gpu_dt,
        "config": {
            "version": "v6.2",
            "lns_time_sec": LNS_TIME_SEC,
            "lns_iter_sec": LNS_ITER_SEC,
            "lns_warm_sec": LNS_WARM_SEC,
            "hub_heavy_schedule": True,
            "max_hub_m": 11,
            "schedule": [
                "hub_cluster", "hub_cluster", "hub_cluster", "worst_m",
            ],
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

    w39_ids = set(load_csv_map(W39_EXCL_CSV).keys())
    assert len(w39_ids) == 160, f"Expected 160 W39 rows, got {len(w39_ids)}"

    w37_pilot_ids = set(load_csv_map(W37_PILOT_ALL_CSV).keys())
    w37_harvest_ids = set(load_csv_map(W37_HARVEST_FINAL_CSV).keys())
    v60_ids = w37_pilot_ids | w37_harvest_ids
    print(
        f"[prep] Exclusion & v6.0 pools: W39={len(w39_ids)}, W37 Pilot={len(w37_pilot_ids)}, "
        f"W37 Harvest={len(w37_harvest_ids)}, v60_union={len(v60_ids)}",
        flush=True,
    )

    pools: Dict[str, List[Dict]] = {s: [] for s in STRATA_ORDER}

    for pid, m in meta_by_id.items():
        fam = m["predicted_family"]
        pz = pzs[pid]
        mb = max(int(t).bit_length() for t in pz.targets)

        stratum = None
        sub_stratum = None
        if fam == "mixed" and 36 <= mb <= 45:
            stratum = "mix36_45"
            sub_stratum = "mix36_45"
        elif pid in v60_ids and pid not in w39_ids:
            if fam == "mixed" and mb >= 55:
                stratum = "v60_upgrade_mix60"
                sub_stratum = "mix60"
            elif fam == "independent" and mb >= 46:
                stratum = "v60_upgrade_ind"
                sub_stratum = "ind60" if mb >= 55 else "ind50"

        if stratum is None:
            continue

        vr = verify_program(pz, json.loads(head_raw[pid]))
        assert vr.valid and vr.peak_live_regs <= pz.registers, f"Invalid head row for {pid}"
        pools[stratum].append({
            "id": pid,
            "cohort_family": stratum,
            "sub_stratum": sub_stratum,
            "meta_family": fam,
            "max_bits": mb,
            "n_targets": len(pz.targets),
            "registers": pz.registers,
            "head_ops": vr.length,
            "head_pk": vr.peak_live_regs,
            "time_budget_sec": TIME_BUDGET_SEC,
            "v60_source": ("W37 Pilot" if pid in w37_pilot_ids else ("W37 Harvest" if pid in w37_harvest_ids else "untouched")),
        })

    for s in STRATA_ORDER:
        pools[s].sort(key=lambda r: (-r["head_ops"], r["id"]))

    assert len(pools["mix36_45"]) == 52, f"Expected 52 mix36_45, got {len(pools['mix36_45'])}"
    assert len(pools["v60_upgrade_mix60"]) == 37, f"Expected 37 v60_upgrade_mix60, got {len(pools['v60_upgrade_mix60'])}"
    assert len(pools["v60_upgrade_ind"]) == 14, f"Expected 14 v60_upgrade_ind, got {len(pools['v60_upgrade_ind'])}"
    ind60_cnt = sum(1 for r in pools["v60_upgrade_ind"] if r["sub_stratum"] == "ind60")
    ind50_cnt = sum(1 for r in pools["v60_upgrade_ind"] if r["sub_stratum"] == "ind50")
    assert ind60_cnt == 11 and ind50_cnt == 3, f"Expected 11 ind60 + 3 ind50, got {ind60_cnt} + {ind50_cnt}"

    cohort = pools["mix36_45"] + pools["v60_upgrade_mix60"] + pools["v60_upgrade_ind"]
    cohort_id_set = {r["id"] for r in cohort}
    assert len(cohort) == 103 and len(cohort_id_set) == 103, f"Expected 103 unique puzzles, got {len(cohort_id_set)}"
    assert len(cohort_id_set & w39_ids) == 0, f"FATAL: Overlap with W39: {cohort_id_set & w39_ids}"

    # Snake-balance across 4 GPU lanes stratified by (v60_upgrade_mix60, v60_upgrade_ind, mix36_45):
    # lane 0 = shard0_gpu0 (26), lane 1 = shard1_gpu0 (26), lane 2 = shard0_gpu1 (26), lane 3 = shard1_gpu1 (25).
    # Drafting each stratum in continuous snake order by (-head_ops, id) balances both stratum counts
    # and sum(head_ops) tightly across all 4 T4 lanes while respecting exact lane capacities (26, 26, 26, 25).
    target_cap = {0: 26, 1: 26, 2: 26, 3: 25}
    lanes: Dict[int, List[Dict]] = {0: [], 1: [], 2: [], 3: []}

    draft_seq = pools["v60_upgrade_mix60"] + pools["v60_upgrade_ind"] + pools["mix36_45"]
    for idx, rec in enumerate(draft_seq):
        blk = idx // 4
        order = [0, 1, 2, 3] if (blk % 2 == 0) else [3, 2, 1, 0]
        cands = [lid for lid in order if len(lanes[lid]) < target_cap[lid]]
        # Prefer fewest puzzles so far, then snake order, balancing head_ops across equal-count lanes
        cands.sort(key=lambda lid: (len(lanes[lid]), sum(x["head_ops"] for x in lanes[lid]), order.index(lid)))
        lanes[cands[0]].append(rec)

    # Interleave strata inside each GPU lane (sorted by head_ops desc within each stratum)
    def interleave_strata(recs: List[Dict]) -> List[Dict]:
        buckets = {
            s: sorted([r for r in recs if r["cohort_family"] == s], key=lambda r: (-r["head_ops"], r["id"]))
            for s in STRATA_ORDER
        }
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

    assert len(s0_g0) == 26 and len(s0_g1) == 26 and len(s1_g0) == 26 and len(s1_g1) == 25
    assert len(shard0_ids) == 52 and len(shard1_ids) == 51
    assert set(shard0_ids) | set(shard1_ids) == set(ordered_ids)
    assert len(set(shard0_ids) & set(shard1_ids)) == 0

    for name, recs in [("s0_g0", lanes[0]), ("s0_g1", lanes[2]), ("s1_g0", lanes[1]), ("s1_g1", lanes[3])]:
        c_m40 = sum(1 for r in recs if r["cohort_family"] == "mix36_45")
        c_m60 = sum(1 for r in recs if r["cohort_family"] == "v60_upgrade_mix60")
        c_ind = sum(1 for r in recs if r["cohort_family"] == "v60_upgrade_ind")
        tot = sum(r["head_ops"] for r in recs)
        tsec = sum(r["time_budget_sec"] for r in recs)
        pk48 = sum(1 for r in recs if r["head_pk"] >= r["registers"])
        print(
            f"  [lane] {name}: n={len(recs)} (mix36_45={c_m40}, v60_mix60={c_m60}, v60_ind={c_ind}) "
            f"sum_head_ops={tot} est_gpu_sec={tsec} ({tsec/60.0:.1f}m) pk48={pk48}",
            flush=True,
        )

    with INIT_HEAD_103_CSV.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "program"])
        for pid in ordered_ids:
            w.writerow([pid, head_raw[pid]])

    SHARD0_IDS_TXT.write_text("\n".join(shard0_ids) + "\n", encoding="utf-8")
    SHARD1_IDS_TXT.write_text("\n".join(shard1_ids) + "\n", encoding="utf-8")

    meta_out = {
        "head_total_1000": head_total,
        "w39_excluded_count": len(w39_ids),
        "w39_overlap_count": 0,
        "mix36_45_count": len(pools["mix36_45"]),
        "v60_upgrade_mix60_count": len(pools["v60_upgrade_mix60"]),
        "v60_upgrade_ind_count": len(pools["v60_upgrade_ind"]),
        "v60_upgrade_ind60_count": ind60_cnt,
        "v60_upgrade_ind50_count": ind50_cnt,
        "total_puzzles": len(cohort),
        "time_budget_sec": TIME_BUDGET_SEC,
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

    ver_init = run_verifier_json(INIT_HEAD_103_CSV)
    print(
        f"[VERIFIED] init_head_103.csv: valid={ver_init.get('valid_count')}/{ver_init.get('expected_count')} "
        f"errors={ver_init.get('error_count')} total_score={ver_init.get('total_score')} "
        f"pk48={ver_init.get('peak_live_at_cap_count')}",
        flush=True,
    )
    assert ver_init.get("valid_count") == 103 and ver_init.get("error_count") == 0
    return 0


def stage_dataset(username: str) -> dict:
    if not INIT_HEAD_103_CSV.is_file() or not COHORT_META_JSON.is_file():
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
            (INIT_HEAD_103_CSV, "runners/init_head_103.csv"),
            (COHORT_META_JSON, "runners/cohort_meta_103.json"),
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

    for s in (0, 1):
        sdir = RUN_DIR / f"shard{s}"
        for cand in [
            sdir / f"lns_shard{s}_gpu0.csv",
            sdir / f"lns_shard{s}_gpu1.csv",
            sdir / f"lns_shard{s}_all.csv",
        ]:
            merged_progs.update(load_csv_map(cand))
        for sp in [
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

    missing = [pid for pid in ordered_ids if pid not in merged_progs]
    if missing:
        print(f"[ERROR] Missing {len(missing)} puzzle outputs: {missing[:10]}", flush=True)
        return 1

    pzs = load_puzzles(PUZZLES_CSV)
    head_map = load_csv_map(HEAD_CSV)
    init_map = load_csv_map(INIT_HEAD_103_CSV)

    # Strict monotonicity guard vs init_head_103.csv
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

    final_csv = RUN_DIR / "lns_final_103.csv"
    with final_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "program"])
        for pid in ordered_ids:
            w.writerow([pid, monotone_progs[pid]])

    ver_all = run_verifier_json(final_csv)
    print(
        f"[VERIFIED] lns_final_103.csv: valid={ver_all.get('valid_count')}/{ver_all.get('expected_count')} "
        f"errors={ver_all.get('error_count')} total_score={ver_all.get('total_score')} "
        f"pk48={ver_all.get('peak_live_at_cap_count')}",
        flush=True,
    )
    assert ver_all.get("valid_count") == 103 and ver_all.get("error_count") == 0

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
            "sub_stratum": rec["sub_stratum"],
            "meta_family": rec["meta_family"],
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

    # Length-stratified yield curves + ind60/ind50 sub-strata breakdown
    length_slices: Dict[str, Dict] = {}
    for fam in STRATA_ORDER:
        frows = sorted([r for r in rows_out if r["cohort_family"] == fam], key=lambda r: (-r["head_ops"], r["id"]))
        mid = len(frows) // 2
        length_slices[f"{fam}_top_half"] = summarize_slice(frows[:mid])
        length_slices[f"{fam}_bottom_half"] = summarize_slice(frows[mid:])

    length_slices["v60_upgrade_ind60"] = summarize_slice([r for r in rows_out if r["sub_stratum"] == "ind60"])
    length_slices["v60_upgrade_ind50"] = summarize_slice([r for r in rows_out if r["sub_stratum"] == "ind50"])
    length_slices["v60_upgrade_all51"] = summarize_slice(
        [r for r in rows_out if r["cohort_family"] in ("v60_upgrade_mix60", "v60_upgrade_ind")]
    )

    winners_csv = RUN_DIR / "winners_v6_2_lns_103.csv"
    with winners_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "program"])
        for pid, pjson in winners_rows:
            w.writerow([pid, pjson])

    ver_win = run_verifier_json(winners_csv) if winners_rows else None
    if ver_win:
        print(
            f"[VERIFIED] winners_v6_2_lns_103.csv: valid={ver_win.get('valid_count')}/{ver_win.get('expected_count')} "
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
        "head_total_103": sum(r["head_ops"] for r in rows_out),
        "final_total_103": sum(r["final_ops"] for r in rows_out),
        "delta_total_103": sum(r["delta_ops"] for r in rows_out),
        "total_strict_op_wins": len(op_winners_rows),
        "total_strict_pk_only_wins": len(pk_only_winners_rows),
        "total_winners_csv_rows": len(winners_rows),
        "total_ops_saved": total_ops_saved,
        "head_pk48_103": sum(fa["head_pk48"] for fa in fam_agg.values()),
        "final_pk48_103": sum(fa["final_pk48"] for fa in fam_agg.values()),
        "pk48_cleared_103": sum(fa["pk48_cleared"] for fa in fam_agg.values()),
        "pk48_introduced_103": sum(fa["pk48_introduced"] for fa in fam_agg.values()),
        "gpu_spend_sec": gpu_spend_sec,
        "gpu_spend_hr": gpu_spend_hr,
        "ops_per_gpu_hr": ops_per_gpu_hr,
        "quota_before": q_before,
        "quota_after": q_after,
        "shard_summaries": shard_summaries,
        "verifier_all_103": ver_all,
        "verifier_winners": ver_win,
        "by_family": fam_agg,
        "length_slices": length_slices,
        "neighborhood_global": nb_global,
        "neighborhood_by_family": nb_by_fam,
        "post_warm_global": post_warm_global,
        "post_warm_by_family": post_warm_by_fam,
        "top20_wins": [
            {
                "id": r["id"], "family": r["cohort_family"], "sub_stratum": r["sub_stratum"],
                "max_bits": r["max_bits"], "n_targets": r["n_targets"],
                "head_ops": r["head_ops"], "head_pk": r["head_pk"], "final_ops": r["final_ops"], "final_pk": r["final_pk"],
                "delta_ops": r["delta_ops"], "delta_pk": r["delta_pk"], "jaccard_vs_head": r["jaccard_vs_head"],
                "lns_iters": r["lns_iters"], "post_warm_ops_saved": r["post_warm_ops_saved"],
                "nb_ops": {k: r["neighborhoods"].get(k, {}).get("ops_saved", 0) for k in ("hub_cluster", "worst_m", "early_epoch", "topo_window")},
            }
            for r in top20
        ],
        "pk_only_wins": [
            {"id": r["id"], "family": r["cohort_family"], "sub_stratum": r["sub_stratum"], "ops": r["final_ops"], "head_pk": r["head_pk"], "final_pk": r["final_pk"], "delta_pk": r["delta_pk"]}
            for r in rows_out if r["strict_pk_only_win"]
        ],
        "pk48_transitions": [
            {"id": r["id"], "family": r["cohort_family"], "head_ops": r["head_ops"], "final_ops": r["final_ops"], "head_pk": r["head_pk"], "final_pk": r["final_pk"]}
            for r in rows_out if (r["head_pk"] >= pzs[r["id"]].registers) != (r["final_pk"] >= pzs[r["id"]].registers)
        ],
        "rows": rows_out,
    }
    (RUN_DIR / "local_analysis.json").write_text(json.dumps(analysis, indent=2) + "\n", encoding="utf-8")

    print("\n=== WAVE 40 HARVEST103 PER-STRATUM SUMMARY ===", flush=True)
    for fam in STRATA_ORDER:
        fa = fam_agg[fam]
        print(
            f"  {fam:18s} (n={fa['n']:2d}): op_wins={fa['strict_op_wins']:2d}/{fa['n']} ({fa['win_rate_pct']:5.1f}%) "
            f"pk_only={fa['strict_pk_only_wins']} saved=-{fa['ops_saved']} ({fa['ops_per_puzzle']:.3f}/pz) "
            f"pk48={fa['head_pk48']}->{fa['final_pk48']} (clr={fa['pk48_cleared']}, new={fa['pk48_introduced']}) "
            f"jdist={fa['mean_jaccard']:.4f}",
            flush=True,
        )
    print(
        f"=== TOTAL (103p): op_wins={analysis['total_strict_op_wins']}/103, "
        f"pk_only={analysis['total_strict_pk_only_wins']}, saved=-{total_ops_saved} ops "
        f"({analysis['head_total_1000_before']} -> {analysis['projected_new_head_1000']}), "
        f"pk48={analysis['head_pk48_103']}->{analysis['final_pk48_103']} "
        f"(clr={analysis['pk48_cleared_103']}, new={analysis['pk48_introduced_103']}), "
        f"topo_window_att={nb_global['topo_window']['attempts']}, early_epoch_att={nb_global['early_epoch']['attempts']}, "
        f"gpu={gpu_spend_hr}h, ops/GPU-hr={ops_per_gpu_hr} ===",
        flush=True,
    )
    return 0
