#!/usr/bin/env python3
"""Offline wave34 regbeam v5 4 pilot10 recipe. See the RegBeam preparation report for prerequisites."""

from __future__ import annotations

import csv
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Set

WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORKSPACE_ROOT))

from kaggle_ops.package_dataset import build_staged_dataset

csv.field_size_limit(16 * 1024 * 1024)

DATASET_SLUG = Path(__file__).stem.replace("_", "-")
DATASET_TITLE = "Santa 2026 Wave34 RegBeam v5 4 Pilot10"
BATCH_ID = "wave34_regbeam_v5_4_pilot10"

# Exact 10-puzzle hardest 60b independent pilot cohort (identical to v5, v5.1, v5.2, v5.3)
ORDERED_IDS: List[str] = [
    "scored_0183",
    "scored_0051",
    "scored_0069",
    "scored_0774",
    "scored_0321",
    "scored_0218",
    "scored_0255",
    "scored_0269",
    "scored_0168",
    "scored_0450",
]

# Balanced 5 + 5 split across the 2x Tesla T4 cards
GPU0_IDS: List[str] = [
    "scored_0183",
    "scored_0774",
    "scored_0321",
    "scored_0269",
    "scored_0168",
]
GPU1_IDS: List[str] = [
    "scored_0051",
    "scored_0069",
    "scored_0218",
    "scored_0255",
    "scored_0450",
]

RUN_DIR = WORKSPACE_ROOT / "runs" / BATCH_ID
HEAD_CSV = WORKSPACE_ROOT / "submissions" / "cleanroom_wave8_current.csv"
PUZZLES_CSV = WORKSPACE_ROOT / "data" / "puzzles.csv"
V5_ANALYSIS_JSON = WORKSPACE_ROOT / "runs" / "wave31_regbeam_v5_ind60_mix14" / "local_analysis.json"
V51_ANALYSIS_JSON = WORKSPACE_ROOT / "runs" / "wave32_regbeam_v5_1_mono10" / "local_analysis.json"
V52_ANALYSIS_JSON = WORKSPACE_ROOT / "runs" / "wave33_regbeam_v5_2_coneremat10" / "local_analysis.json"
V53_ANALYSIS_JSON = WORKSPACE_ROOT / "runs" / "wave33_regbeam_v5_3_smoothremat10" / "local_analysis.json"


STAGE0_RUNNER_SRC = r'''#!/usr/bin/env python3
"""Remote Kaggle GPU Stage 0: clean nvcc build (0 warnings) + 9/9 unit tests for cuda/regbeam_v5_4_gpu."""

import json
import os
import subprocess
import sys
import time
from pathlib import Path


def run(cmd: list[str], cwd: Path, env: dict, timeout: int = 360) -> dict:
    t0 = time.perf_counter()
    cp = subprocess.run(cmd, cwd=str(cwd), env=env, capture_output=True, text=True, timeout=timeout, check=False)
    return {
        "cmd": " ".join(cmd),
        "returncode": cp.returncode,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "stdout": cp.stdout,
        "stderr": cp.stderr,
    }


def main() -> int:
    work_root = Path(os.environ.get("SANTA_WORK_DIR", ".")).resolve()
    out_dir = Path(os.environ.get("SANTA_OUTPUT_DIR", "/kaggle/working")).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    src_dir = work_root / "cuda" / "regbeam_v5_4_gpu"
    tw9_dir = work_root / "cpp" / "triwalk_v9"
    env = dict(os.environ)

    smi = run(["nvidia-smi", "--query-gpu=index,name,memory.total,memory.free", "--format=csv"], src_dir, env, 30)
    nvcc_v = run(["nvcc", "--version"], src_dir, env, 30)
    clean_r = run(["make", "clean"], src_dir, env, 30)
    build_r = run(["make", "all"], src_dir, env, 360)
    tw9_r = run(["make", "-j4", "triwalk_v9"], tw9_dir, env, 360)

    warn_lines = [
        ln for ln in (build_r["stderr"] + "\n" + build_r["stdout"]).splitlines()
        if "warning:" in ln.lower()
    ]

    test_r = None
    if build_r["returncode"] == 0:
        test_r = run(["./test_regbeam_v5_4_gpu"], src_dir, env, 300)

    report = {
        "stage": "stage0_regbeam_v5_4_gpu",
        "nvidia_smi": smi["stdout"].strip(),
        "nvcc_version": nvcc_v["stdout"].strip(),
        "clean_rc": clean_r["returncode"],
        "build": build_r,
        "tw9_build_rc": tw9_r["returncode"],
        "tw9_build_sec": tw9_r["elapsed_sec"],
        "warning_count": len(warn_lines),
        "warning_lines": warn_lines[:50],
        "unit_tests": test_r,
        "passed": (
            build_r["returncode"] == 0
            and tw9_r["returncode"] == 0
            and len(warn_lines) == 0
            and test_r is not None
            and test_r["returncode"] == 0
        ),
    }
    (out_dir / "stage0_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("=== NVIDIA-SMI ===\n" + smi["stdout"], flush=True)
    print("=== BUILD STDOUT ===\n" + build_r["stdout"], flush=True)
    print("=== BUILD STDERR ===\n" + build_r["stderr"], flush=True)
    print(f"=== WARNING COUNT: {len(warn_lines)} | TW9 RC: {tw9_r['returncode']} ===", flush=True)
    if test_r is not None:
        print("=== UNIT TEST STDOUT ===\n" + test_r["stdout"], flush=True)
        print("=== UNIT TEST STDERR ===\n" + test_r["stderr"], flush=True)
    print(f"=== STAGE 0 PASSED: {report['passed']} ===", flush=True)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
'''


PILOT10_RUNNER_SRC = r'''#!/usr/bin/env python3
"""Remote Kaggle 2x Tesla T4 GPU runner for Wave 34 Track A (RegBeam-v5.4 Pilot10):
  Pure Cold Isolation — NO Head CSV uploaded!
  5 puzzles on GPU0 + 5 puzzles on GPU1 in parallel:
    - Arm 1 (110s Cold regbeam_v5_4_gpu):
        --cold-sec 110 --warm-rounds 0 --seed 340001/345046 --soft-peak-cap 66
        --max-remat-ops 70 --bloom-mb 6144 --beam-width 32768 --beam-states 6
    - Arm 2a (125s Clone-Preserving GPU Warm + Phase C regbeam_v5_4_gpu):
        --warm-only --warm-sec 125 --warm-rounds 10 --soft-peak-cap 66 --max-remat-ops 48
    - Arm 2b (45s triwalk_v9 --no-cold-island --soft-reg-cap 56):
        2 concurrent 2-thread workers on the 4-core host (~2.5-3.5 min wall!)
"""

import csv
import json
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

csv.field_size_limit(16 * 1024 * 1024)

ORDERED_IDS = [
    "scored_0183", "scored_0051", "scored_0069", "scored_0774", "scored_0321",
    "scored_0218", "scored_0255", "scored_0269", "scored_0168", "scored_0450",
]
GPU0_IDS = ["scored_0183", "scored_0774", "scored_0321", "scored_0269", "scored_0168"]
GPU1_IDS = ["scored_0051", "scored_0069", "scored_0218", "scored_0255", "scored_0450"]

COLD_SEC = 110
WARM_SEC = 125
WARM_ROUNDS = 10
SEED_GPU0 = 340001
SEED_GPU1 = 340001 + 5 * 1009
SOFT_PEAK_CAP = 66
MAX_REMAT_OPS_COLD = 70
MAX_REMAT_OPS_WARM = 48
BLOOM_MB = 6144
BEAM_WIDTH = 32768
EXPAND_WIDTH = 16384
BEAM_STATES = 6
BRANCH_PER_STATE = 3
PROBE_TARGETS = 7
RANGE_RADIUS = 128
ALPHA_SHARED = 0.45
REG_CAP = 45
TW9_SEC = 45
TW9_SOFT_REG_CAP = 56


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
    out = {}
    if not path.is_file():
        return out
    with path.open("r", encoding="utf-8", newline="") as f:
        r = csv.reader(f)
        next(r, None)
        for row in r:
            if len(row) >= 2 and row[0].strip():
                out[row[0].strip()] = row[1].strip()
    return out


def prog_len(prog_json: str) -> int:
    return len(json.loads(prog_json))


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


def parse_tw9_log(log_text: str) -> tuple[dict[str, dict], dict]:
    per_id: dict[str, dict] = {}
    worker_meta: dict = {}
    row_re = re.compile(
        r"\[\s*\d+/\d+\]\s+(scored_\d+)\s+.*?"
        r"init=\s*(\d+)\s*->\s*best=\s*(\d+)\s*\(delta=\s*([+-]?\d+)\).*?"
        r"peak=(\d+)\s+moves=\s*(\d+)\s*\((\d+)/s\)\s+t=([\d.]+)s"
    )
    for ln in log_text.splitlines():
        m = row_re.search(ln)
        if m:
            pid = m.group(1)
            per_id[pid] = {
                "init_ops": int(m.group(2)),
                "best_ops": int(m.group(3)),
                "delta": int(m.group(4)),
                "peak": int(m.group(5)),
                "moves": int(m.group(6)),
                "moves_per_sec": int(m.group(7)),
                "elapsed_sec": float(m.group(8)),
            }
        elif ln.startswith("Wall:"):
            m_mv = re.search(r"Moves:\s*(\d+)", ln)
            if m_mv:
                worker_meta["total_moves"] = int(m_mv.group(1))
        elif ln.startswith("Improves:"):
            for k in ("neutral", "splice", "soft_reg_acc", "thorough_rescues", "m19_sched"):
                mk = re.search(rf"\b{k}=(\d+)", ln)
                if mk:
                    worker_meta[k] = int(mk.group(1))
    return per_id, worker_meta


def main() -> int:
    t_all = time.perf_counter()
    work_root = Path(os.environ.get("SANTA_WORK_DIR", ".")).resolve()
    out_dir = Path(os.environ.get("SANTA_OUTPUT_DIR", "/kaggle/working")).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    src_dir = work_root / "cuda" / "regbeam_v5_4_gpu"
    tw9_dir = work_root / "cpp" / "triwalk_v9"
    puzzles_csv = find_puzzles_csv(os.environ.get("SANTA_PUZZLES_CSV"))
    env = dict(os.environ)

    # Step 0: Environment + Clean Build
    smi = run_cap(["nvidia-smi", "--query-gpu=index,name,memory.total,memory.free", "--format=csv"], src_dir, env, 30)
    nvcc_v = run_cap(["nvcc", "--version"], src_dir, env, 30)
    nproc_r = run_cap(["nproc"], src_dir, env, 15)
    print("=== NVIDIA-SMI ===\n" + smi["stdout"].strip(), flush=True)
    print("=== NVCC ===\n" + nvcc_v["stdout"].strip(), flush=True)
    print("=== NPROC === " + nproc_r["stdout"].strip(), flush=True)

    run_cap(["make", "clean"], src_dir, env, 30)
    build_gpu = run_cap(["make", "regbeam_v5_4_gpu"], src_dir, env, 360)
    build_tw9 = run_cap(["make", "-j4", "triwalk_v9"], tw9_dir, env, 360)
    warn_lines = [
        ln for ln in (build_gpu["stderr"] + "\n" + build_gpu["stdout"]).splitlines()
        if "warning:" in ln.lower()
    ]
    print(f"=== BUILD regbeam_v5_4_gpu rc={build_gpu['returncode']} dt={build_gpu['elapsed_sec']}s warnings={len(warn_lines)} ===", flush=True)
    print(f"=== BUILD triwalk_v9 rc={build_tw9['returncode']} dt={build_tw9['elapsed_sec']}s ===", flush=True)
    if build_gpu["returncode"] != 0 or build_tw9["returncode"] != 0:
        print(build_gpu["stderr"], flush=True)
        print(build_tw9["stderr"], flush=True)
        return 1

    bin_path = str(src_dir / "regbeam_v5_4_gpu")
    tw9_bin = str(tw9_dir / "triwalk_v9")
    gpu_env = dict(env)
    gpu_env["OMP_NUM_THREADS"] = "2"

    # =========================================================================
    # Step 1 (PURE COLD): Arm 1 (110s Cold) -> Arm 2a (125s GPU Warm + Phase C) on 2xT4 (5+5)
    # =========================================================================
    gpu_ids = [GPU0_IDS, GPU1_IDS]
    gpu_seeds = [SEED_GPU0, SEED_GPU1]
    gpu_rc = {"cold0": -1, "cold1": -1, "warm0": -1, "warm1": -1}
    gpu_dt = {"cold0": 0.0, "cold1": 0.0, "warm0": 0.0, "warm1": 0.0}

    def run_gpu_lane(g: int) -> None:
        ids = gpu_ids[g]
        seed = gpu_seeds[g]
        arm1_p = out_dir / f"arm1_gpu{g}.csv"
        cold_out_p = out_dir / f"cold_out_gpu{g}.csv"
        st_cold_p = out_dir / f"stats_cold_gpu{g}.json"
        lg_cold_p = out_dir / f"regbeam_cold_gpu{g}.log"

        cmd_cold = [
            bin_path,
            "--puzzles", str(puzzles_csv),
            "--ids", ",".join(ids),
            "--cold-sec", str(COLD_SEC),
            "--warm-sec", "0",
            "--warm-rounds", "0",
            "--beam-states", str(BEAM_STATES),
            "--branch-per-state", str(BRANCH_PER_STATE),
            "--reg-cap", str(REG_CAP),
            "--soft-peak-cap", str(SOFT_PEAK_CAP),
            "--max-remat-ops", str(MAX_REMAT_OPS_COLD),
            "--probe-targets", str(PROBE_TARGETS),
            "--bloom-mb", str(BLOOM_MB),
            "--beam-width", str(BEAM_WIDTH),
            "--expand-width", str(EXPAND_WIDTH),
            "--range-radius", str(RANGE_RADIUS),
            "--alpha", str(ALPHA_SHARED),
            "--gpu", str(g),
            "--seed", str(seed),
            "--arm1-csv", str(arm1_p),
            "--out-csv", str(cold_out_p),
            "--stats-json", str(st_cold_p),
        ]
        t0 = time.perf_counter()
        with lg_cold_p.open("w", encoding="utf-8") as fl:
            cp_c = subprocess.run(cmd_cold, cwd=str(src_dir), env=gpu_env, stdout=fl, stderr=subprocess.STDOUT, check=False)
        gpu_rc[f"cold{g}"] = cp_c.returncode
        gpu_dt[f"cold{g}"] = round(time.perf_counter() - t0, 2)
        print(f"=== [GPU{g}] Arm 1 Cold finished: rc={cp_c.returncode} dt={gpu_dt[f'cold{g}']}s ===", flush=True)
        print(lg_cold_p.read_text(encoding="utf-8", errors="replace"), flush=True)

        if cp_c.returncode != 0 or not arm1_p.is_file():
            return

        # Arm 2a: 125s GPU Warm + Phase C (--warm-only --warm-rounds 10)
        arm2a_p = out_dir / f"arm2a_gpu{g}.csv"
        st_warm_p = out_dir / f"stats_warm_gpu{g}.json"
        lg_warm_p = out_dir / f"regbeam_warm_gpu{g}.log"

        cmd_warm = [
            bin_path,
            "--puzzles", str(puzzles_csv),
            "--ids", ",".join(ids),
            "--warm-only",
            "--init-csv", str(arm1_p),
            "--warm-sec", str(WARM_SEC),
            "--warm-rounds", str(WARM_ROUNDS),
            "--soft-peak-cap", str(SOFT_PEAK_CAP),
            "--max-remat-ops", str(MAX_REMAT_OPS_WARM),
            "--bloom-mb", str(BLOOM_MB),
            "--beam-width", str(BEAM_WIDTH),
            "--expand-width", str(EXPAND_WIDTH),
            "--range-radius", str(RANGE_RADIUS),
            "--gpu", str(g),
            "--seed", str(seed + 7777),
            "--out-csv", str(arm2a_p),
            "--stats-json", str(st_warm_p),
        ]
        t1 = time.perf_counter()
        with lg_warm_p.open("w", encoding="utf-8") as fl:
            cp_w = subprocess.run(cmd_warm, cwd=str(src_dir), env=gpu_env, stdout=fl, stderr=subprocess.STDOUT, check=False)
        gpu_rc[f"warm{g}"] = cp_w.returncode
        gpu_dt[f"warm{g}"] = round(time.perf_counter() - t1, 2)
        print(f"=== [GPU{g}] Arm 2a GPU Warm+PhaseC finished: rc={cp_w.returncode} dt={gpu_dt[f'warm{g}']}s ===", flush=True)
        print(lg_warm_p.read_text(encoding="utf-8", errors="replace"), flush=True)

    t_gpu0 = time.perf_counter()
    th0 = threading.Thread(target=run_gpu_lane, args=(0,), daemon=False)
    th1 = threading.Thread(target=run_gpu_lane, args=(1,), daemon=False)
    th0.start()
    th1.start()
    th0.join()
    th1.join()
    wall_gpu = round(time.perf_counter() - t_gpu0, 2)

    arm1_map = {}
    arm1_map.update(load_csv_map(out_dir / "arm1_gpu0.csv"))
    arm1_map.update(load_csv_map(out_dir / "arm1_gpu1.csv"))

    arm2a_raw = {}
    arm2a_raw.update(load_csv_map(out_dir / "arm2a_gpu0.csv"))
    arm2a_raw.update(load_csv_map(out_dir / "arm2a_gpu1.csv"))

    arm2a_map = {}
    for pid in ORDERED_IDS:
        cand = arm1_map.get(pid)
        if pid in arm2a_raw and (cand is None or prog_len(arm2a_raw[pid]) <= prog_len(cand)):
            cand = arm2a_raw[pid]
        if cand is not None:
            arm2a_map[pid] = cand

    write_csv(out_dir / "arm1_cold.csv", ORDERED_IDS, arm1_map)
    write_csv(out_dir / "arm2a_cold_gpuwarm.csv", ORDERED_IDS, arm2a_map)

    print(f"=== Step 1 GPU phase finished in {wall_gpu}s: solved={len(arm2a_map)}/10 ===", flush=True)
    if len(arm2a_map) != len(ORDERED_IDS):
        print(f"[FATAL] Incomplete GPU phase: {len(arm2a_map)}/10, rc={gpu_rc}", flush=True)
        return 1

    # =========================================================================
    # Step 2 (PURE COLD): Arm 2b — 45s triwalk_v9 (--no-cold-island --soft-reg-cap 56)
    #   2 concurrent 2-thread workers on the 4-core host (~2.5 min wall!)
    # =========================================================================
    tw9_env = dict(env)
    tw9_env["OMP_NUM_THREADS"] = "2"
    tw9_rc = {"w0": -1, "w1": -1}
    tw9_dt = {"w0": 0.0, "w1": 0.0}
    tw9_per_id: dict[str, dict] = {}
    tw9_worker_meta: dict[str, dict] = {}

    def run_tw9_worker(w_idx: int, ids: list[str], seed: int) -> None:
        w_dir = work_root / f"tw9_w{w_idx}_out"
        w_dir.mkdir(parents=True, exist_ok=True)
        raw_csv = out_dir / f"arm2b_tw9_w{w_idx}.csv"
        lg_p = out_dir / f"arm2b_tw9_w{w_idx}.log"
        cmd = [
            tw9_bin,
            "--puzzles", str(puzzles_csv),
            "--init", str(out_dir / "arm2a_cold_gpuwarm.csv"),
            "--ids", ",".join(ids),
            "--seconds-per-puzzle", str(TW9_SEC),
            "--threads", "2",
            "--seed", str(seed),
            "--soft-reg-cap", str(TW9_SOFT_REG_CAP),
            "--no-17d",
            "--no-move18",
            "--no-hub-insert",
            "--no-internal-lll",
            "--no-midtree-rr",
            "--no-cold-island",
            "--out-dir", str(w_dir),
            "--out-csv", str(raw_csv),
        ]
        t0 = time.perf_counter()
        with lg_p.open("w", encoding="utf-8") as fl:
            cp = subprocess.run(cmd, cwd=str(work_root), env=tw9_env, stdout=fl, stderr=subprocess.STDOUT, check=False)
        tw9_rc[f"w{w_idx}"] = cp.returncode
        tw9_dt[f"w{w_idx}"] = round(time.perf_counter() - t0, 2)
        log_txt = lg_p.read_text(encoding="utf-8", errors="replace")
        p_id, w_meta = parse_tw9_log(log_txt)
        tw9_per_id.update(p_id)
        tw9_worker_meta[f"w{w_idx}"] = w_meta
        print(f"=== [TW9 W{w_idx}] finished: rc={cp.returncode} dt={tw9_dt[f'w{w_idx}']}s meta={w_meta} ===", flush=True)
        print(log_txt, flush=True)

    t_tw0 = time.perf_counter()
    tw_th0 = threading.Thread(target=run_tw9_worker, args=(0, GPU0_IDS, 340501), daemon=False)
    tw_th1 = threading.Thread(target=run_tw9_worker, args=(1, GPU1_IDS, 340601), daemon=False)
    tw_th0.start()
    tw_th1.start()
    tw_th0.join()
    tw_th1.join()
    wall_tw9 = round(time.perf_counter() - t_tw0, 2)

    arm2b_raw = {}
    arm2b_raw.update(load_csv_map(out_dir / "arm2b_tw9_w0.csv"))
    arm2b_raw.update(load_csv_map(out_dir / "arm2b_tw9_w1.csv"))

    arm2_best = {}
    per_puzzle_lens = {}
    for pid in ORDERED_IDS:
        cand = arm1_map[pid]
        src = "arm1_cold"
        if prog_len(arm2a_map[pid]) < prog_len(cand):
            cand = arm2a_map[pid]
            src = "arm2a_gpuwarm"
        elif prog_len(arm2a_map[pid]) == prog_len(cand):
            cand = arm2a_map[pid]
        if pid in arm2b_raw and prog_len(arm2b_raw[pid]) < prog_len(cand):
            cand = arm2b_raw[pid]
            src = "arm2b_tw9"
        arm2_best[pid] = cand
        per_puzzle_lens[pid] = {
            "arm1_ops": prog_len(arm1_map[pid]),
            "arm2a_ops": prog_len(arm2a_map[pid]),
            "arm2b_raw_ops": prog_len(arm2b_raw[pid]) if pid in arm2b_raw else None,
            "arm2_ops": prog_len(cand),
            "best_src": src,
            "tw9": tw9_per_id.get(pid, {}),
        }

    write_csv(out_dir / "arm2_cold_polished.csv", ORDERED_IDS, arm2_best)

    cold_stats = []
    warm_stats = []
    for g in (0, 1):
        sc = out_dir / f"stats_cold_gpu{g}.json"
        sw = out_dir / f"stats_warm_gpu{g}.json"
        if sc.is_file():
            cold_stats.extend(json.loads(sc.read_text(encoding="utf-8")).get("puzzles", []))
        if sw.is_file():
            warm_stats.extend(json.loads(sw.read_text(encoding="utf-8")).get("puzzles", []))

    summary = {
        "batch_id": "wave34_regbeam_v5_4_pilot10",
        "config": {
            "cold_sec": COLD_SEC,
            "warm_sec": WARM_SEC,
            "warm_rounds": WARM_ROUNDS,
            "seed_gpu0": SEED_GPU0,
            "seed_gpu1": SEED_GPU1,
            "soft_peak_cap": SOFT_PEAK_CAP,
            "max_remat_ops_cold": MAX_REMAT_OPS_COLD,
            "max_remat_ops_warm": MAX_REMAT_OPS_WARM,
            "bloom_mb": BLOOM_MB,
            "beam_width": BEAM_WIDTH,
            "expand_width": EXPAND_WIDTH,
            "beam_states": BEAM_STATES,
            "branch_per_state": BRANCH_PER_STATE,
            "tw9_sec": TW9_SEC,
            "tw9_soft_reg_cap": TW9_SOFT_REG_CAP,
        },
        "build": {
            "gpu_rc": build_gpu["returncode"],
            "gpu_sec": build_gpu["elapsed_sec"],
            "gpu_warnings": len(warn_lines),
            "tw9_rc": build_tw9["returncode"],
            "tw9_sec": build_tw9["elapsed_sec"],
        },
        "timings": {
            "wall_gpu_sec": wall_gpu,
            "wall_tw9_sec": wall_tw9,
            "wall_total_sec": round(time.perf_counter() - t_all, 2),
            "gpu_lanes": gpu_dt,
            "tw9_workers": tw9_dt,
        },
        "rc": {"gpu": gpu_rc, "tw9": tw9_rc},
        "tw9_worker_meta": tw9_worker_meta,
        "tw9_per_id": tw9_per_id,
        "per_puzzle_lens": per_puzzle_lens,
        "cold_stats": cold_stats,
        "warm_stats": warm_stats,
    }
    (out_dir / "pilot10_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"=== WAVE 34 REGBEAM-V5.4 PILOT10 COMPLETE in {summary['timings']['wall_total_sec']}s ===", flush=True)
    ok = all(v == 0 for v in gpu_rc.values()) and all(v == 0 for v in tw9_rc.values())
    return 0 if ok else 1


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


def parse_tw9_log_local(path: Path) -> tuple[Dict[str, Dict], Dict]:
    per_id: Dict[str, Dict] = {}
    meta: Dict = {}
    if not path.is_file():
        return per_id, meta
    txt = path.read_text(encoding="utf-8", errors="replace")
    row_re = re.compile(
        r"\[\s*\d+/\d+\]\s+(scored_\d+)\s+.*?"
        r"init=\s*(\d+)\s*->\s*best=\s*(\d+)\s*\(delta=\s*([+-]?\d+)\).*?"
        r"peak=(\d+)\s+moves=\s*(\d+)\s*\((\d+)/s\)\s+t=([\d.]+)s"
    )
    for ln in txt.splitlines():
        m = row_re.search(ln)
        if m:
            pid = m.group(1)
            per_id[pid] = {
                "init_ops": int(m.group(2)),
                "best_ops": int(m.group(3)),
                "delta": int(m.group(4)),
                "peak": int(m.group(5)),
                "moves": int(m.group(6)),
                "moves_per_sec": int(m.group(7)),
                "elapsed_sec": float(m.group(8)),
            }
        elif ln.startswith("Wall:"):
            m_mv = re.search(r"Moves:\s*(\d+)", ln)
            if m_mv:
                meta["total_moves"] = int(m_mv.group(1))
        elif ln.startswith("Improves:"):
            for k in ("neutral", "splice", "soft_reg_acc", "thorough_rescues", "m19_sched"):
                mk = re.search(rf"\b{k}=(\d+)", ln)
                if mk:
                    meta[k] = int(mk.group(1))
    return per_id, meta


def stage_dataset(username: str) -> dict:
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    stage0_runner = RUN_DIR / "stage0_runner.py"
    pilot_runner = RUN_DIR / "pilot10_runner.py"
    stage0_runner.write_text(STAGE0_RUNNER_SRC, encoding="utf-8")
    pilot_runner.write_text(PILOT10_RUNNER_SRC, encoding="utf-8")

    staged = build_staged_dataset(
        slug=DATASET_SLUG,
        title=DATASET_TITLE,
        username=username,
        includes=[
            "cuda/regbeam_v5_4_gpu",
            "cpp/include/verifier.hpp",
            "cpp/scheduler/reg_sched.hpp",
            "cpp/triwalk_v9",
        ],
        extra_files=[
            (stage0_runner, "runners/stage0_runner.py"),
            (pilot_runner, "runners/pilot10_runner.py"),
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
    if not u:
        return 0.0
    return 1.0 - (len(a & b) / len(u))


def analyze_and_verify() -> int:
    from src.verifier import load_puzzles, verify_program

    pz_objs = load_puzzles(PUZZLES_CSV)
    head_map = load_csv_map(HEAD_CSV)
    arm1_map = load_csv_map(RUN_DIR / "arm1_cold.csv")
    arm2a_map = load_csv_map(RUN_DIR / "arm2a_cold_gpuwarm.csv")
    arm2_map = load_csv_map(RUN_DIR / "arm2_cold_polished.csv")

    def load_prior(path: Path) -> Dict[str, Dict]:
        out: Dict[str, Dict] = {}
        if path.is_file():
            for row in json.loads(path.read_text(encoding="utf-8")).get("rows", []):
                if row.get("id") in ORDERED_IDS:
                    out[row["id"]] = row
        return out

    v5_by_id = load_prior(V5_ANALYSIS_JSON)
    v51_by_id = load_prior(V51_ANALYSIS_JSON)
    v52_by_id = load_prior(V52_ANALYSIS_JSON)
    v53_by_id = load_prior(V53_ANALYSIS_JSON)

    summary_path = RUN_DIR / "pilot10_summary.json"
    summary_data = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.is_file() else {}
    cold_by_id = {x["id"]: x for x in summary_data.get("cold_stats", [])}
    warm_by_id = {x["id"]: x for x in summary_data.get("warm_stats", [])}

    tw9_per_id: Dict[str, Dict] = dict(summary_data.get("tw9_per_id", {}))
    tw9_worker_meta: Dict[str, Dict] = dict(summary_data.get("tw9_worker_meta", {}))
    for w_idx in (0, 1):
        p_id, w_meta = parse_tw9_log_local(RUN_DIR / f"arm2b_tw9_w{w_idx}.log")
        for pid, d in p_id.items():
            tw9_per_id.setdefault(pid, d)
        if w_meta:
            tw9_worker_meta.setdefault(f"w{w_idx}", w_meta)

    ver_results = {}
    all_ok = True
    for label, fname in [
        ("arm1", "arm1_cold.csv"),
        ("arm2a", "arm2a_cold_gpuwarm.csv"),
        ("arm2", "arm2_cold_polished.csv"),
    ]:
        csv_path = RUN_DIR / fname
        if not csv_path.is_file():
            print(f"[ERROR] Missing {csv_path}")
            all_ok = False
            continue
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
            print(f"[FAIL] src.verifier failed on {fname} (rc={cp.returncode}):\n{cp.stdout}\n{cp.stderr}")
            all_ok = False
        else:
            parsed = json.loads(cp.stdout)
            ver_results[label] = parsed
            print(
                f"[VERIFIED] {fname}: valid={parsed.get('valid_puzzles')}/{parsed.get('total_puzzles')} "
                f"errors={parsed.get('error_count')} total_score={parsed.get('total_score')}"
            )

    rows_out = []
    winners: Dict[str, str] = {}
    mono_count = 0
    clean_mono_count = 0
    strict_ops_wins = 0
    total_ops_saved = 0
    tot_head = tot_v5_a2 = tot_v51_a2 = tot_v52_a2 = tot_v53_a2 = tot_a1 = tot_a2a = tot_a2 = 0
    tot_s4a_trig = tot_s4a_ok = tot_s4b_trig = tot_s4b_ok = tot_nshed = tot_tw9_moves = 0
    tot_c1_wins = tot_c1_ops = tot_c2_wins = tot_c2_ops = tot_warm_rounds = 0
    pk_bef_list: List[int] = []
    rm_list: List[int] = []

    print("\n=== WAVE 34 REGBEAM-V5.4 PILOT10 RESULTS (vs v5, v5.1, v5.2, v5.3 & 136,962 HEAD) ===")
    print(
        f"{'ID':<12} {'Head':>7} {'v53A2':>5} {'Raw':>4} {'Arm1':>8} {'Arm2a':>8} {'Arm2':>8} {'dHead':>6} "
        f"{'Mode':<22} {'pkB':>3} {'rm':>4} {'rds':>3} {'C1':>6} {'C2':>6} {'tw9d':>4} {'Jac':>5}"
    )
    for pid in ORDERED_IDS:
        pz = pz_objs[pid]
        vr_h = verify_program(pz, head_map[pid])
        vr_1 = verify_program(pz, arm1_map[pid]) if pid in arm1_map else None
        vr_2a = verify_program(pz, arm2a_map[pid]) if pid in arm2a_map else None
        vr_2 = verify_program(pz, arm2_map[pid]) if pid in arm2_map else None

        non_t = set(pz.starting_values) | set(pz.targets)
        vs_h = replay_value_set(list(pz.starting_values), head_map[pid]) - non_t
        vs_2 = (replay_value_set(list(pz.starting_values), arm2_map[pid]) - non_t) if pid in arm2_map else set()
        jac = round(jaccard_dist(vs_h, vs_2), 4)

        cs = cold_by_id.get(pid, {})
        ws = warm_by_id.get(pid, {})
        tw = tw9_per_id.get(pid, {})
        v5r = v5_by_id.get(pid, {})
        v51r = v51_by_id.get(pid, {})
        v52r = v52_by_id.get(pid, {})
        v53r = v53_by_id.get(pid, {})

        mode = cs.get("winning_pass_kind", "unknown")
        rm_ops = cs.get("remat_ops_used_best", 0)
        pk_bef = cs.get("remat_peak_before_best", 0)
        if pk_bef > 0:
            pk_bef_list.append(pk_bef)
        rm_list.append(rm_ops)

        is_mono = mode.startswith("fullk_")
        is_clean_mono = is_mono and (rm_ops <= 60) and (not cs.get("lrm_fallback_used", False))
        if is_mono:
            mono_count += 1
        if is_clean_mono:
            clean_mono_count += 1

        lh = vr_h.length
        l1 = vr_1.length if vr_1 else -1
        l2a = vr_2a.length if vr_2a else -1
        l2 = vr_2.length if vr_2 else -1
        pk_h = vr_h.peak_live_regs
        pk_1 = vr_1.peak_live_regs if vr_1 else -1
        pk_2a = vr_2a.peak_live_regs if vr_2a else -1
        pk_2 = vr_2.peak_live_regs if vr_2 else -1
        d_head = (l2 - lh) if l2 > 0 else 9999
        raw_base = (l1 - rm_ops) if l1 > 0 else -1

        tot_head += lh
        if v5r.get("arm2_ops"):
            tot_v5_a2 += v5r["arm2_ops"]
        if v51r.get("arm2_ops"):
            tot_v51_a2 += v51r["arm2_ops"]
        if v52r.get("arm2_ops"):
            tot_v52_a2 += v52r["arm2_ops"]
        if v53r.get("arm2_ops"):
            tot_v53_a2 += v53r["arm2_ops"]
        if l1 > 0:
            tot_a1 += l1
        if l2a > 0:
            tot_a2a += l2a
        if l2 > 0:
            tot_a2 += l2

        s4a_t = cs.get("stage4a_triggers", 0)
        s4a_s = cs.get("stage4a_successes", 0)
        s4b_t = cs.get("stage4b_triggers", 0)
        s4b_s = cs.get("stage4b_successes", 0)
        ns = ws.get("warm_neutral_peak_sheds", 0)
        w_rds = ws.get("warm_rounds_completed", 0)
        c1_w = ws.get("clone_merge_wins", 0)
        c1_o = ws.get("clone_merge_ops", 0)
        c2_w = ws.get("clone_resynth_wins", 0)
        c2_o = ws.get("clone_resynth_ops", 0)
        tw_moves = tw.get("moves", 0)
        tw_delta = tw.get("delta", 0)

        tot_s4a_trig += s4a_t
        tot_s4a_ok += s4a_s
        tot_s4b_trig += s4b_t
        tot_s4b_ok += s4b_s
        tot_nshed += ns
        tot_warm_rounds += w_rds
        tot_c1_wins += c1_w
        tot_c1_ops += c1_o
        tot_c2_wins += c2_w
        tot_c2_ops += c2_o
        tot_tw9_moves += tw_moves

        is_win = (vr_2 is not None and vr_2.valid and pk_2 <= pz.registers and l2 < lh)
        if is_win:
            strict_ops_wins += 1
            total_ops_saved += (lh - l2)
            winners[pid] = arm2_map[pid]

        print(
            f"{pid:<12} {lh:>3}(p{pk_h:<2}) {v53r.get('arm2_ops', 0):>5} {raw_base:>4} "
            f"{l1:>4}(p{pk_1:<2}) {l2a:>4}(p{pk_2a:<2}) {l2:>4}(p{pk_2:<2}) {d_head:>+6} "
            f"{mode:<22} {pk_bef:>3} {rm_ops:>+4} {w_rds:>3} "
            f"{c1_w:>2}/-{c1_o:<2} {c2_w:>2}/-{c2_o:<2} {tw_delta:>+4} {jac:>5.3f}"
        )

        rows_out.append({
            "id": pid,
            "head_ops": lh,
            "head_pk": pk_h,
            "v5_arm2_ops": v5r.get("arm2_ops"),
            "v51_arm2_ops": v51r.get("arm2_ops"),
            "v52_arm2_ops": v52r.get("arm2_ops"),
            "v53_arm2_ops": v53r.get("arm2_ops"),
            "raw_base_ops": raw_base,
            "arm1_ops": l1,
            "arm1_pk": pk_1,
            "arm2a_ops": l2a,
            "arm2a_pk": pk_2a,
            "arm2_ops": l2,
            "arm2_pk": pk_2,
            "delta_head": d_head,
            "delta_a1_to_a2a": (l2a - l1) if (l1 > 0 and l2a > 0) else None,
            "delta_a2a_to_a2": (l2 - l2a) if (l2a > 0 and l2 > 0) else None,
            "delta_v53_arm2": (l2 - v53r["arm2_ops"]) if (l2 > 0 and v53r.get("arm2_ops")) else None,
            "strict_win": is_win,
            "winning_pass_kind": mode,
            "best_remat_stage": cs.get("best_remat_stage", "none"),
            "is_monolithic": is_mono,
            "is_clean_monolithic": is_clean_mono,
            "lrm_fallback_used": cs.get("lrm_fallback_used", False),
            "remat_attempts": cs.get("remat_attempts", 0),
            "remat_successes": cs.get("remat_successes", 0),
            "remat_ops_used_best": rm_ops,
            "remat_peak_before_best": pk_bef,
            "remat_peak_after_best": cs.get("remat_peak_after_best", 0),
            "stage4a_triggers": s4a_t,
            "stage4a_successes": s4a_s,
            "stage4b_triggers": s4b_t,
            "stage4b_successes": s4b_s,
            "warm_neutral_peak_sheds": ns,
            "warm_rounds_completed": w_rds,
            "warm_strict_found": ws.get("warm_strict_found", 0),
            "warm_strict_rejected": ws.get("warm_strict_rejected", 0),
            "clone_merge_wins": c1_w,
            "clone_merge_ops": c1_o,
            "clone_resynth_wins": c2_w,
            "clone_resynth_ops": c2_o,
            "warm_attribution": ws.get("warm_attribution", {}),
            "cold_qr_wins": cs.get("cold_qr_selected_wins", 0),
            "warm_qr_wins": ws.get("warm_qr_selected_wins", 0),
            "tw9_moves": tw_moves,
            "tw9_moves_per_sec": tw.get("moves_per_sec", 0),
            "tw9_delta": tw_delta,
            "tw9_peak": tw.get("peak", 0),
            "jaccard_vs_head": jac,
        })

    winners_csv = RUN_DIR / "winners_v5_4_pilot10.csv"
    with winners_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "program"])
        for pid in ORDERED_IDS:
            if pid in winners:
                w.writerow([pid, winners[pid]])

    winners_ver = None
    if winners:
        cp = subprocess.run(
            [
                sys.executable, "-m", "src.verifier",
                "--submission", str(winners_csv),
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
            print(f"[FAIL] src.verifier failed on winners_v5_4_pilot10.csv:\n{cp.stdout}\n{cp.stderr}")
            all_ok = False
        else:
            winners_ver = json.loads(cp.stdout)
            print(
                f"[VERIFIED] winners_v5_4_pilot10.csv: valid={winners_ver.get('valid_puzzles')}/{winners_ver.get('total_puzzles')} "
                f"errors={winners_ver.get('error_count')} total_score={winners_ver.get('total_score')}"
            )
    else:
        print("[INFO] 0 strict winners; wrote empty winners_v5_4_pilot10.csv header.")

    mean_pk_bef = round(sum(pk_bef_list) / len(pk_bef_list), 2) if pk_bef_list else 99.0
    mean_rm = round(sum(rm_list) / len(rm_list), 2) if rm_list else 99.0
    pass_gate = (
        clean_mono_count == 10
        and mean_pk_bef <= 55.0
        and mean_rm <= 16.0
        and tot_a2 <= 3030
        and strict_ops_wins >= 4
        and total_ops_saved >= 25
    )

    print(
        f"\nSUMMARY: CleanMono={clean_mono_count}/10 (gate 10/10) | "
        f"mean pk_before={mean_pk_bef:.2f} (gate <=55.0) | mean rm=+{mean_rm:.2f} (gate <=+16.0) | "
        f"Arm2={tot_a2} (gate <=3030) | StrictWins={strict_ops_wins}/10 (gate >=4) | "
        f"OpsSaved=-{total_ops_saved} (gate >=25) | "
        f"WarmRds={tot_warm_rounds} C1={tot_c1_wins}(-{tot_c1_ops}) C2={tot_c2_wins}(-{tot_c2_ops}) "
        f"TW9Moves={tot_tw9_moves} | "
        f"Totals: Head={tot_head}, v5A2={tot_v5_a2}, v5.1A2={tot_v51_a2}, v5.2A2={tot_v52_a2}, v5.3A2={tot_v53_a2}, "
        f"v5.4A1={tot_a1}, v5.4A2a={tot_a2a}, v5.4A2={tot_a2} | "
        f"GO_GATE={pass_gate}"
    )

    out_json = {
        "batch_id": BATCH_ID,
        "monolithic_landed": mono_count,
        "clean_monolithic_landed": clean_mono_count,
        "mean_pk_before": mean_pk_bef,
        "mean_remat_ops": mean_rm,
        "strict_ops_wins": strict_ops_wins,
        "total_ops_saved": total_ops_saved,
        "go_gate": pass_gate,
        "telemetry_totals": {
            "stage4a_triggers": tot_s4a_trig,
            "stage4a_successes": tot_s4a_ok,
            "stage4b_triggers": tot_s4b_trig,
            "stage4b_successes": tot_s4b_ok,
            "warm_rounds_completed": tot_warm_rounds,
            "warm_neutral_peak_sheds": tot_nshed,
            "clone_merge_wins": tot_c1_wins,
            "clone_merge_ops": tot_c1_ops,
            "clone_resynth_wins": tot_c2_wins,
            "clone_resynth_ops": tot_c2_ops,
            "tw9_total_moves": tot_tw9_moves,
            "tw9_worker_meta": tw9_worker_meta,
        },
        "totals": {
            "head_ops": tot_head,
            "v5_arm2_ops": tot_v5_a2,
            "v51_arm2_ops": tot_v51_a2,
            "v52_arm2_ops": tot_v52_a2,
            "v53_arm2_ops": tot_v53_a2,
            "v54_arm1_ops": tot_a1,
            "v54_arm2a_ops": tot_a2a,
            "v54_arm2_ops": tot_a2,
        },
        "verifier": ver_results,
        "winners_verifier": winners_ver,
        "rows": rows_out,
    }
    (RUN_DIR / "local_analysis.json").write_text(json.dumps(out_json, indent=2) + "\n", encoding="utf-8")
    return 0 if all_ok else 1
