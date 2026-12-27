#!/usr/bin/env python3
"""Offline wave45 regbeam v6 4 pilot12 recipe. See the RegBeam preparation report for prerequisites."""

from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORKSPACE_ROOT))

from kaggle_ops.package_dataset import build_staged_dataset
from src.verifier import load_puzzles, verify_program

csv.field_size_limit(16 * 1024 * 1024)

BATCH_ID = "wave45_regbeam_v6_4_pilot12"
DATASET_SLUG = Path(__file__).stem.replace("_", "-")
DATASET_TITLE = "Santa 2026 Wave45 RegBeam v6 4 Pilot12 AB"

IND60_IDS: Tuple[str, ...] = ("scored_0183", "scored_0444", "scored_0744", "scored_0051")
IND50_IDS: Tuple[str, ...] = ("scored_0661", "scored_0905", "scored_0865", "scored_0357")
MIX50_IDS: Tuple[str, ...] = ("scored_0030", "scored_0287")
IND36_45_IDS: Tuple[str, ...] = ("scored_0098", "scored_0338")
PILOT12_IDS: Tuple[str, ...] = IND60_IDS + IND50_IDS + MIX50_IDS + IND36_45_IDS

STRATUM_MAP: Dict[str, str] = {
    **{p: "ind60" for p in IND60_IDS},
    **{p: "ind50" for p in IND50_IDS},
    **{p: "mix50" for p in MIX50_IDS},
    **{p: "ind36_45" for p in IND36_45_IDS},
}

# Matched A/B parameters (wave41 production values).
LNS_TIME_SEC = 150
LNS_ITER_SEC = 10
LNS_WARM_SEC = 22
BLOOM_MB = 4096
BEAM_WIDTH = 32768
EXPAND_WIDTH = 16384
RANGE_RADIUS = 128
ALPHA_SHARED = 0.45
SEED_BASE = 450100

RUN_DIR = WORKSPACE_ROOT / "runs" / BATCH_ID
HEAD_CSV = WORKSPACE_ROOT / "submissions" / "cleanroom_wave8_current.csv"
PUZZLES_CSV = WORKSPACE_ROOT / "data" / "puzzles.csv"
INIT_HEAD_12_CSV = RUN_DIR / "init_head_12.csv"
COHORT_META_JSON = RUN_DIR / "cohort_meta_12.json"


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


def write_csv_map(path: Path, ids: List[str], prog_map: Dict[str, str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "program"])
        for pid in ids:
            if pid in prog_map:
                w.writerow([pid, prog_map[pid]])


# --------------------------------------------------------------------------------------
# Remote 2xT4 runner: builds BOTH solvers, then runs Arm A (v6.3, GPU0) and
# Arm B (v6.4, GPU1) in parallel lanes, verifies everything with src.verifier,
# and writes the per-puzzle A/B table.
# --------------------------------------------------------------------------------------
PILOT12_RUNNER_SRC = r'''#!/usr/bin/env python3
"""Remote Kaggle 2x Tesla T4 runner for Wave 45 Pilot-12 A/B (v6.3 vs v6.4).

  - Builds cuda/regbeam_v6_lns_gpu (arm A baseline) and cuda/regbeam_v6_4_gpu
    (arm B) with make -j4; aborts immediately on any build failure.
  - Arm A lane (GPU0): v6.3 --lns-hub-only over all 12 puzzles.
  - Arm B lane (GPU1): v6.4 --lns-mode hybrid --enable-overshoot-qr
    --enable-anchor-shift over all 12 puzzles.
  - Both arms: identical 150s/puzzle budget, identical seed (450100),
    identical init programs (cleanroom head).
  - Verifies every produced program with src.verifier and writes
    ab_results.csv + pilot12_summary.json to /kaggle/working.
"""

import csv
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

csv.field_size_limit(16 * 1024 * 1024)

BATCH_ID = "wave45_regbeam_v6_4_pilot12"
LNS_TIME_SEC = 150
LNS_ITER_SEC = 10
LNS_WARM_SEC = 22
BLOOM_MB = 4096
BEAM_WIDTH = 32768
EXPAND_WIDTH = 16384
RANGE_RADIUS = 128
ALPHA_SHARED = 0.45
SEED_BASE = 450100


def run_cap(cmd, cwd, env, timeout=420):
    t0 = time.perf_counter()
    cp = subprocess.run(cmd, cwd=str(cwd), env=env, capture_output=True, text=True, timeout=timeout, check=False)
    return {
        "cmd": " ".join(cmd),
        "returncode": cp.returncode,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "stdout": cp.stdout,
        "stderr": cp.stderr,
    }


def load_csv_map(path):
    out = {}
    p = Path(path)
    if not p.is_file():
        return out
    with p.open("r", encoding="utf-8", newline="") as f:
        r = csv.reader(f)
        next(r, None)
        for row in r:
            if len(row) >= 2 and row[0].strip():
                out[row[0].strip()] = row[1].strip()
    return out


def main():
    t_all = time.perf_counter()
    work_root = Path(os.environ.get("SANTA_WORK_DIR", ".")).resolve()
    out_dir = Path(os.environ.get("SANTA_OUTPUT_DIR", "/kaggle/working")).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    puzzles_csv = Path(os.environ.get("SANTA_PUZZLES_CSV", "/kaggle/input/competitions/santa-2026/puzzles.csv"))

    v63_dir = work_root / "cuda" / "regbeam_v6_lns_gpu"
    v64_dir = work_root / "cuda" / "regbeam_v6_4_gpu"
    init_csv = work_root / "runners" / "init_head_12.csv"
    cohort = json.loads((work_root / "runners" / "cohort_meta_12.json").read_text(encoding="utf-8"))
    pilot_ids = [r["id"] for r in cohort["puzzles"]]
    env = dict(os.environ)
    env["OMP_NUM_THREADS"] = "2"

    smi = run_cap(["nvidia-smi", "--query-gpu=index,name,memory.total,memory.free", "--format=csv"], v63_dir, env, 30)
    print("=== NVIDIA-SMI ===\n" + smi["stdout"].strip(), flush=True)

    if not init_csv.is_file():
        print(f"[ERROR] Missing {init_csv}", flush=True)
        return 1

    # ---- Build both solvers (abort on failure to save GPU quota) ----
    builds = {}
    for tag, src_dir, target in (
        ("v63", v63_dir, "regbeam_v6_lns_gpu"),
        ("v64", v64_dir, "regbeam_v6_4_gpu"),
    ):
        run_cap(["make", "clean"], src_dir, env, 60)
        b = run_cap(["make", "-j4", target], src_dir, env, 420)
        warns = [ln for ln in (b["stderr"] + "\n" + b["stdout"]).splitlines() if "warning:" in ln.lower()]
        builds[tag] = {"rc": b["returncode"], "sec": b["elapsed_sec"], "warnings": len(warns)}
        print(f"=== BUILD {tag} rc={b['returncode']} dt={b['elapsed_sec']}s warnings={len(warns)} ===", flush=True)
        if b["returncode"] != 0:
            print(b["stdout"][-4000:], flush=True)
            print(b["stderr"][-4000:], flush=True)
            (out_dir / "pilot12_build_fail.json").write_text(json.dumps(builds, indent=2), encoding="utf-8")
            return 1
    (out_dir / "pilot12_builds.json").write_text(json.dumps(builds, indent=2), encoding="utf-8")

    common_tail = [
        "--lns-time-sec", str(LNS_TIME_SEC),
        "--lns-iter-sec", str(LNS_ITER_SEC),
        "--lns-warm-sec", str(LNS_WARM_SEC),
        "--bloom-mb", str(BLOOM_MB),
        "--beam-width", str(BEAM_WIDTH),
        "--expand-width", str(EXPAND_WIDTH),
        "--range-radius", str(RANGE_RADIUS),
        "--alpha", str(ALPHA_SHARED),
        "--seed", str(SEED_BASE),
    ]

    lanes = {
        "A": {
            "gpu": 0,
            "bin": str(v63_dir / "regbeam_v6_lns_gpu"),
            "cwd": v63_dir,
            "extra": ["--lns-hub-only"],
            "tag": "v63_baseline",
        },
        "B": {
            "gpu": 1,
            "bin": str(v64_dir / "regbeam_v6_4_gpu"),
            "cwd": v64_dir,
            "extra": ["--lns-mode", "hybrid", "--enable-overshoot-qr", "--enable-anchor-shift"],
            "tag": "v64_upgrade",
        },
    }

    lane_rc = {}
    lane_dt = {}

    def run_lane(arm):
        cfg = lanes[arm]
        t0 = time.perf_counter()
        out_csv = out_dir / f"arm{arm}_{cfg['tag']}.csv"
        stats_json = out_dir / f"arm{arm}_{cfg['tag']}_stats.json"
        log_path = out_dir / f"arm{arm}_{cfg['tag']}.log"
        cmd = [
            cfg["bin"],
            "--puzzles", str(puzzles_csv),
            "--ids", ",".join(pilot_ids),
            "--lns-init", str(init_csv),
        ] + cfg["extra"] + common_tail + [
            "--gpu", str(cfg["gpu"]),
            "--out-csv", str(out_csv),
            "--stats-json", str(stats_json),
        ]
        hdr = f"=== [arm {arm}] n={len(pilot_ids)} time_sec={LNS_TIME_SEC} seed={SEED_BASE} gpu={cfg['gpu']} ==="
        with log_path.open("w", encoding="utf-8") as lf:
            lf.write("$ " + " ".join(cmd) + "\n" + hdr + "\n")
            lf.flush()
            print(hdr, flush=True)
            proc = subprocess.Popen(cmd, cwd=str(cfg["cwd"]), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
            for line in proc.stdout:
                lf.write(line)
                lf.flush()
            rc = proc.wait()
        lane_rc[arm] = rc
        lane_dt[arm] = round(time.perf_counter() - t0, 2)
        print(f"=== [arm {arm}] rc={rc} dt={lane_dt[arm]}s ===", flush=True)

    t_gpu = time.perf_counter()
    th_a = threading.Thread(target=run_lane, args=("A",))
    th_b = threading.Thread(target=run_lane, args=("B",))
    th_a.start()
    th_b.start()
    th_a.join()
    th_b.join()
    gpu_wall = round(time.perf_counter() - t_gpu, 2)

    # ---- Remote independent verification of every produced program ----
    sys.path.insert(0, str(work_root))
    from src.verifier import load_puzzles, verify_program

    puzzles = load_puzzles(puzzles_csv)
    head_map = load_csv_map(init_csv)
    arm_progs = {arm: load_csv_map(out_dir / f"arm{arm}_{lanes[arm]['tag']}.csv") for arm in ("A", "B")}
    head_ops_by_id = {r["id"]: r["head_ops"] for r in cohort["puzzles"]}
    stratum_by_id = {r["id"]: r["stratum"] for r in cohort["puzzles"]}

    ab_rows = []
    all_valid = True
    for pid in pilot_ids:
        row = {"id": pid, "stratum": stratum_by_id.get(pid, "?"), "head_ops": head_ops_by_id.get(pid, -1)}
        for arm in ("A", "B"):
            prog = arm_progs[arm].get(pid)
            key = "v63_ops" if arm == "A" else "v64_ops"
            if prog is None:
                row[key] = -1
                row[f"{arm}_valid"] = 0
                all_valid = False
                continue
            vr = verify_program(puzzles[pid], prog, program_json=prog, compute_diagnostics=True)
            row[key] = vr.length
            ok = vr.valid and vr.peak_live_regs <= puzzles[pid].registers
            row[f"{arm}_valid"] = 1 if ok else 0
            if not ok:
                all_valid = False
        row["delta_v63_vs_head"] = row["v63_ops"] - row["head_ops"]
        row["delta_v64_vs_head"] = row["v64_ops"] - row["head_ops"]
        row["delta_v64_vs_v63"] = row["v64_ops"] - row["v63_ops"]
        ab_rows.append(row)

    with (out_dir / "ab_results.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(ab_rows[0].keys()))
        w.writeheader()
        w.writerows(ab_rows)

    summary = {
        "stage": BATCH_ID,
        "builds": builds,
        "gpu_wall_sec": gpu_wall,
        "total_wall_sec": round(time.perf_counter() - t_all, 2),
        "lane_rc": lane_rc,
        "lane_dt": lane_dt,
        "all_programs_valid": all_valid,
        "config": {
            "lns_time_sec": LNS_TIME_SEC,
            "lns_iter_sec": LNS_ITER_SEC,
            "lns_warm_sec": LNS_WARM_SEC,
            "bloom_mb": BLOOM_MB,
            "beam_width": BEAM_WIDTH,
            "expand_width": EXPAND_WIDTH,
            "seed": SEED_BASE,
            "arm_a": "v6.3 --lns-hub-only",
            "arm_b": "v6.4 --lns-mode hybrid --enable-overshoot-qr --enable-anchor-shift",
        },
        "n_puzzles": len(pilot_ids),
        "v63_wins_vs_head": sum(1 for r in ab_rows if r["delta_v63_vs_head"] < 0),
        "v64_wins_vs_head": sum(1 for r in ab_rows if r["delta_v64_vs_head"] < 0),
        "v64_beats_v63": sum(1 for r in ab_rows if r["delta_v64_vs_v63"] < 0),
        "v63_beats_v64": sum(1 for r in ab_rows if r["delta_v64_vs_v63"] > 0),
        "sum_head_ops": sum(r["head_ops"] for r in ab_rows),
        "sum_v63_ops": sum(r["v63_ops"] for r in ab_rows),
        "sum_v64_ops": sum(r["v64_ops"] for r in ab_rows),
        "ab_rows": ab_rows,
    }
    (out_dir / "pilot12_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "ab_rows"}, indent=2), flush=True)

    if lane_rc.get("A", 1) != 0 or lane_rc.get("B", 1) != 0:
        print("[PILOT12 FAIL] a solver lane returned non-zero", flush=True)
        return 1
    if not all_valid:
        print("[PILOT12 FAIL] at least one produced program failed verification", flush=True)
        return 1
    print("[PILOT12 PASS] all 24 programs verified; A/B table written", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''


def build_cohort_meta() -> Dict[str, Any]:
    head = load_csv_map(HEAD_CSV)
    pzs = load_puzzles(PUZZLES_CSV)
    puzzles = []
    for pid in PILOT12_IDS:
        if pid not in head:
            raise RuntimeError(f"pilot puzzle {pid} missing from head CSV")
        vr = verify_program(pzs[pid], head[pid], program_json=head[pid], compute_diagnostics=True)
        if not vr.valid or vr.peak_live_regs > pzs[pid].registers:
            raise RuntimeError(f"invalid head row for {pid}")
        puzzles.append(
            {
                "id": pid,
                "stratum": STRATUM_MAP[pid],
                "max_bits": max(int(t).bit_length() for t in pzs[pid].targets),
                "n_targets": len(pzs[pid].targets),
                "registers": pzs[pid].registers,
                "head_ops": vr.length,
                "head_pk": vr.peak_live_regs,
                "time_budget_sec": LNS_TIME_SEC,
            }
        )
    return {
        "batch_id": BATCH_ID,
        "puzzles": puzzles,
        "arm_a": {
            "solver": "cuda/regbeam_v6_lns_gpu",
            "mode": "--lns-hub-only",
            "label": "v63_baseline",
        },
        "arm_b": {
            "solver": "cuda/regbeam_v6_4_gpu",
            "mode": "--lns-mode hybrid --enable-overshoot-qr --enable-anchor-shift",
            "label": "v64_upgrade",
        },
        "shared": {
            "lns_time_sec": LNS_TIME_SEC,
            "lns_iter_sec": LNS_ITER_SEC,
            "lns_warm_sec": LNS_WARM_SEC,
            "bloom_mb": BLOOM_MB,
            "beam_width": BEAM_WIDTH,
            "expand_width": EXPAND_WIDTH,
            "range_radius": RANGE_RADIUS,
            "alpha_shared": ALPHA_SHARED,
            "seed": SEED_BASE,
        },
    }


def do_stage() -> int:
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    meta = build_cohort_meta()
    COHORT_META_JSON.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    write_csv_map(INIT_HEAD_12_CSV, list(PILOT12_IDS), load_csv_map(HEAD_CSV))
    (RUN_DIR / "pilot12_runner.py").write_text(PILOT12_RUNNER_SRC, encoding="utf-8")
    # Local independent verification of the 12 init rows.
    cp = subprocess.run(
        [
            sys.executable,
            "-m",
            "src.verifier",
            "--submission",
            str(INIT_HEAD_12_CSV),
            "--puzzles",
            str(PUZZLES_CSV),
            "--allow-partial",
            "--json",
        ],
        cwd=str(WORKSPACE_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    ver = json.loads(cp.stdout) if cp.stdout.strip() else {}
    print(
        f"[VERIFIED] init_head_12.csv: valid={ver.get('valid_count')}/{ver.get('expected_count')} "
        f"errors={ver.get('error_count')} total_score={ver.get('total_score')}",
        flush=True,
    )
    if ver.get("valid_count") != len(PILOT12_IDS) or ver.get("error_count") != 0:
        print("[STAGE FAIL] init verification incomplete", flush=True)
        return 1
    print(f"[STAGED] {COHORT_META_JSON} + {INIT_HEAD_12_CSV} + pilot12_runner.py (NOT pushed)", flush=True)
    return 0


def stage_dataset(username: str) -> dict:
    if not COHORT_META_JSON.is_file() or not INIT_HEAD_12_CSV.is_file():
        raise FileNotFoundError("Run 'stage' first.")

    staged = build_staged_dataset(
        slug=DATASET_SLUG,
        title=DATASET_TITLE,
        username=username,
        includes=[
            "cuda/regbeam_v6_lns_gpu",
            "cuda/regbeam_v6_4_gpu",
            "cpp/include/verifier.hpp",
            "cpp/scheduler/reg_sched.hpp",
            "src/__init__.py",
            "src/verifier.py",
        ],
        extra_files=[
            (INIT_HEAD_12_CSV, "runners/init_head_12.csv"),
            (COHORT_META_JSON, "runners/cohort_meta_12.json"),
            (RUN_DIR / "pilot12_runner.py", "runners/pilot12_runner.py"),
        ],
        workspace_root=WORKSPACE_ROOT,
    )
    return staged


def analyze_and_verify() -> int:
    out_root = RUN_DIR / "outputs"
    summary_path = out_root / "shard_00" / "pilot12_summary.json"
    if not summary_path.is_file():
        print(f"[PULL FAIL] missing {summary_path}", flush=True)
        return 1
    remote = json.loads(summary_path.read_text(encoding="utf-8"))

    # Local independent re-verification of both arms + A/B table.
    pzs = load_puzzles(PUZZLES_CSV)
    head = load_csv_map(HEAD_CSV)
    arms = {
        "A": out_root / "shard_00" / "armA_v63_baseline.csv",
        "B": out_root / "shard_00" / "armB_v64_upgrade.csv",
    }
    rows = []
    all_valid = True
    for pid in PILOT12_IDS:
        vr_head = verify_program(pzs[pid], head[pid], program_json=head[pid], compute_diagnostics=True)
        row = {"id": pid, "stratum": STRATUM_MAP[pid], "head_ops": vr_head.length}
        for arm, path in arms.items():
            m = load_csv_map(path)
            prog = m.get(pid)
            key = "v63_ops" if arm == "A" else "v64_ops"
            if prog is None:
                row[key] = -1
                all_valid = False
                continue
            vr = verify_program(pzs[pid], prog, program_json=prog, compute_diagnostics=True)
            row[key] = vr.length
            if not (vr.valid and vr.peak_live_regs <= pzs[pid].registers):
                all_valid = False
        row["delta_v63_vs_head"] = row["v63_ops"] - row["head_ops"]
        row["delta_v64_vs_head"] = row["v64_ops"] - row["head_ops"]
        row["delta_v64_vs_v63"] = row["v64_ops"] - row["v63_ops"]
        rows.append(row)

    result = {
        "batch_id": BATCH_ID,
        "remote_summary": {k: v for k, v in remote.items() if k != "ab_rows"},
        "local_rows": rows,
        "local_all_valid": all_valid,
        "v64_beats_v63": sum(1 for r in rows if r["delta_v64_vs_v63"] < 0),
        "v63_beats_v64": sum(1 for r in rows if r["delta_v64_vs_v63"] > 0),
        "sum_delta_v64_vs_v63": sum(r["delta_v64_vs_v63"] for r in rows),
    }
    (RUN_DIR / "pilot12_result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "remote_summary"}, indent=2), flush=True)
    ok = all_valid and remote.get("all_programs_valid", False)
    print(f"[PILOT12 {'PASS' if ok else 'FAIL'}] local_all_valid={all_valid}", flush=True)
    return 0 if ok else 1
