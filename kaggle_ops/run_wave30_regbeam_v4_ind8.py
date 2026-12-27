#!/usr/bin/env python3
"""Offline wave30 regbeam v4 ind8 recipe. See the RegBeam preparation report for prerequisites."""

from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Set

WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORKSPACE_ROOT))

from kaggle_ops.package_dataset import build_staged_dataset

csv.field_size_limit(16 * 1024 * 1024)

DATASET_SLUG = Path(__file__).stem.replace("_", "-")
DATASET_TITLE = "Santa 2026 Wave30 RegBeam v4 Ind8"
BATCH_ID = "wave30_regbeam_v4_ind8"

ORDERED_IDS: List[str] = [
    # 40b independent
    "scored_0098", "scored_0703",
    # 50b independent
    "scored_0001", "scored_0865",
    # 60b independent (2 fixed + 1 highest med/max vl/T headroom + 1 tight pk48 >0.9 ceiling)
    "scored_0002", "scored_0183", "scored_0844", "scored_0744",
]

# Balanced 2xT4 split: each GPU gets 2x 60b + 1x 50b + 1x 40b
GPU0_IDS: List[str] = ["scored_0183", "scored_0844", "scored_0001", "scored_0098"]
GPU1_IDS: List[str] = ["scored_0002", "scored_0744", "scored_0865", "scored_0703"]

# Verified 138,605 Head + Wave 29 v3 cold reference (where overlapping)
HEAD_REF: Dict[str, Dict] = {
    "scored_0098": {"bits": "40b", "fam": "ind", "vl_maxT": 2.844, "head": 187, "head_pk": 44, "v3_a1": 191, "v3_a2": 185},
    "scored_0703": {"bits": "40b", "fam": "ind", "vl_maxT": 3.179, "head": 171, "head_pk": 45, "v3_a1": 172, "v3_a2": 171},
    "scored_0001": {"bits": "50b", "fam": "ind", "vl_maxT": 1.512, "head": 236, "head_pk": 45, "v3_a1": 244, "v3_a2": 235},
    "scored_0865": {"bits": "50b", "fam": "ind", "vl_maxT": 1.845, "head": 239, "head_pk": 46, "v3_a1": None, "v3_a2": None},
    "scored_0002": {"bits": "60b", "fam": "ind", "vl_maxT": 1.010, "head": 264, "head_pk": 46, "v3_a1": 313, "v3_a2": 291},
    "scored_0183": {"bits": "60b", "fam": "ind", "vl_maxT": 1.001, "head": 309, "head_pk": 48, "v3_a1": 422, "v3_a2": 367},
    "scored_0844": {"bits": "60b", "fam": "ind", "vl_maxT": 1.056, "head": 274, "head_pk": 47, "v3_a1": None, "v3_a2": None},
    "scored_0744": {"bits": "60b", "fam": "ind", "vl_maxT": 1.001, "head": 307, "head_pk": 48, "v3_a1": None, "v3_a2": None},
}

RUN_DIR = WORKSPACE_ROOT / "runs" / BATCH_ID
HEAD_CSV = WORKSPACE_ROOT / "submissions" / "cleanroom_wave8_current.csv"
PUZZLES_CSV = WORKSPACE_ROOT / "data" / "puzzles.csv"

STAGE0_RUNNER_SRC = r'''#!/usr/bin/env python3
"""Remote Kaggle GPU Stage 0: clean nvcc build (0 warnings) + unit tests for cuda/regbeam_v4_gpu."""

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
    src_dir = work_root / "cuda" / "regbeam_v4_gpu"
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
        test_r = run(["./test_regbeam_v4_gpu"], src_dir, env, 300)

    report = {
        "stage": "stage0_regbeam_v4_gpu",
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
            and test_r is not None
            and test_r["returncode"] == 0
        ),
    }
    (out_dir / "stage0_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("=== NVIDIA-SMI ===\n" + smi["stdout"])
    print("=== BUILD STDOUT ===\n" + build_r["stdout"])
    print("=== BUILD STDERR ===\n" + build_r["stderr"])
    print(f"=== WARNING COUNT: {len(warn_lines)} | TW9 RC: {tw9_r['returncode']} ===")
    if test_r is not None:
        print("=== UNIT TEST STDOUT ===\n" + test_r["stdout"])
        print("=== UNIT TEST STDERR ===\n" + test_r["stderr"])
    print(f"=== STAGE 0 PASSED: {report['passed']} ===")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
'''

PILOT8_RUNNER_SRC = r'''#!/usr/bin/env python3
"""Remote Kaggle 2x Tesla T4 GPU runner for Wave 30 RegBeam-v4 Ind8 3-Arm Pilot:
  Step 0: Clean build (cuda/regbeam_v4_gpu + cpp/triwalk_v9) + ./test_regbeam_v4_gpu (100% pass gate).
  Step 1 (Pure Cold): Arm 1 (RegBeam-v4 Raw Cold, 180s/pz) + Arm 2a (GPU Warm + LargeDiv, 60s/pz)
          across 2x T4 in parallel (4 puzzles GPU0 + 4 GPU1).
  Step 2 (Pure Cold): Arm 2b (triwalk_v9 --no-cold-island 90s/pz on 4 CPU threads, Move 17E active).
  Step 3 (Memetic):   Arm 3 (triwalk_v9 --init head_ind8.csv --pool-csvs arm2_cold_polished.csv,arm1_cold.csv
          --no-cold-island 90s/pz on 4 CPU threads, Move 11 + Move 17E active).
  Step 4: Monotone merges + pilot8_summary.json.
"""

import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path

csv.field_size_limit(16 * 1024 * 1024)

ORDERED_IDS = [
    "scored_0098", "scored_0703",
    "scored_0001", "scored_0865",
    "scored_0002", "scored_0183", "scored_0844", "scored_0744",
]
GPU0_IDS = ["scored_0183", "scored_0844", "scored_0001", "scored_0098"]
GPU1_IDS = ["scored_0002", "scored_0744", "scored_0865", "scored_0703"]

COLD_SEC = 180
WARM_SEC = 60
WARM_ROUNDS = 4
BEAM_STATES = 6
BRANCH_PER_STATE = 3
REG_CAP = 45
SOFT_PEAK_CAP = 62
MAX_REMAT_OPS = 16
PROBE_TARGETS = 7
BLOOM_MB = 6144
BEAM_WIDTH = 32768
EXPAND_WIDTH = 16384
RANGE_RADIUS = 128
ALPHA_SHARED = 0.45
TW9_SEC = 90


def run_cap(cmd: list[str], cwd: Path, env: dict, timeout: int = 360) -> dict:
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


def launch_pair(cmd0: list[str], cmd1: list[str], cwd: Path, env: dict, log0: Path, log1: Path) -> tuple[int, int, float]:
    t0 = time.perf_counter()
    with log0.open("w", encoding="utf-8") as f0, log1.open("w", encoding="utf-8") as f1:
        p0 = subprocess.Popen(cmd0, cwd=str(cwd), env=env, stdout=f0, stderr=subprocess.STDOUT)
        p1 = subprocess.Popen(cmd1, cwd=str(cwd), env=env, stdout=f1, stderr=subprocess.STDOUT)
        rc0 = p0.wait()
        rc1 = p1.wait()
    return rc0, rc1, round(time.perf_counter() - t0, 2)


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
    t_all = time.perf_counter()
    work_root = Path(os.environ.get("SANTA_WORK_DIR", ".")).resolve()
    out_dir = Path(os.environ.get("SANTA_OUTPUT_DIR", "/kaggle/working")).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    src_dir = work_root / "cuda" / "regbeam_v4_gpu"
    tw9_dir = work_root / "cpp" / "triwalk_v9"
    head_ind8_csv = work_root / "arm3_inputs" / "head_ind8.csv"
    puzzles_csv = find_puzzles_csv(os.environ.get("SANTA_PUZZLES_CSV"))
    env = dict(os.environ)

    # =========================================================================
    # Step 0: Environment info + Clean Build + Remote GPU Unit Tests
    # =========================================================================
    smi = run_cap(["nvidia-smi", "--query-gpu=index,name,memory.total,memory.free", "--format=csv"], src_dir, env, 30)
    nvcc_v = run_cap(["nvcc", "--version"], src_dir, env, 30)
    nproc_r = run_cap(["nproc"], src_dir, env, 15)
    print("=== NVIDIA-SMI ===\n" + smi["stdout"].strip(), flush=True)
    print("=== NVCC ===\n" + nvcc_v["stdout"].strip(), flush=True)
    print("=== NPROC === " + nproc_r["stdout"].strip(), flush=True)

    run_cap(["make", "clean"], src_dir, env, 30)
    build_gpu = run_cap(["make", "all"], src_dir, env, 360)
    build_tw9 = run_cap(["make", "-j4", "triwalk_v9"], tw9_dir, env, 360)

    warn_lines = [
        ln for ln in (build_gpu["stderr"] + "\n" + build_gpu["stdout"]).splitlines()
        if "warning:" in ln.lower()
    ]
    print(f"=== BUILD regbeam_v4_gpu rc={build_gpu['returncode']} dt={build_gpu['elapsed_sec']}s warnings={len(warn_lines)} ===", flush=True)
    if build_gpu["stdout"]:
        print(build_gpu["stdout"], flush=True)
    if build_gpu["stderr"]:
        print(build_gpu["stderr"], flush=True)
    print(f"=== BUILD triwalk_v9 rc={build_tw9['returncode']} dt={build_tw9['elapsed_sec']}s ===", flush=True)
    if build_tw9["returncode"] != 0:
        print(build_tw9["stderr"], flush=True)

    stage0_report = {
        "nvidia_smi": smi["stdout"].strip(),
        "nvcc_version": nvcc_v["stdout"].strip(),
        "nproc": nproc_r["stdout"].strip(),
        "build_gpu_rc": build_gpu["returncode"],
        "build_gpu_sec": build_gpu["elapsed_sec"],
        "build_gpu_warnings": len(warn_lines),
        "warning_lines": warn_lines[:50],
        "build_tw9_rc": build_tw9["returncode"],
        "build_tw9_sec": build_tw9["elapsed_sec"],
    }

    if build_gpu["returncode"] != 0 or build_tw9["returncode"] != 0:
        stage0_report["build_gpu_stderr"] = build_gpu["stderr"][-8000:]
        stage0_report["build_tw9_stderr"] = build_tw9["stderr"][-4000:]
        (out_dir / "stage0_report.json").write_text(json.dumps(stage0_report, indent=2) + "\n", encoding="utf-8")
        print("[FATAL] Compilation failed!", flush=True)
        return 1

    test_r = run_cap(["./test_regbeam_v4_gpu"], src_dir, env, 300)
    stage0_report["unit_test_rc"] = test_r["returncode"]
    stage0_report["unit_test_sec"] = test_r["elapsed_sec"]
    stage0_report["unit_test_stdout"] = test_r["stdout"]
    stage0_report["unit_test_stderr"] = test_r["stderr"]
    (out_dir / "stage0_report.json").write_text(json.dumps(stage0_report, indent=2) + "\n", encoding="utf-8")
    print(f"=== UNIT TESTS rc={test_r['returncode']} dt={test_r['elapsed_sec']}s ===", flush=True)
    print(test_r["stdout"], flush=True)
    if test_r["stderr"]:
        print(test_r["stderr"], flush=True)
    if test_r["returncode"] != 0:
        print("[FATAL] Unit tests failed!", flush=True)
        return 1

    # =========================================================================
    # Step 1 (PURE COLD): Arm 1 (RegBeam-v4 Cold) + Arm 2a (GPU Warm + LargeDiv)
    # =========================================================================
    bin_path = str(src_dir / "regbeam_v4_gpu")
    arm1_0 = out_dir / "arm1_gpu0.csv"
    arm1_1 = out_dir / "arm1_gpu1.csv"
    arm2a_0 = out_dir / "arm2a_gpu0.csv"
    arm2a_1 = out_dir / "arm2a_gpu1.csv"
    stats_0 = out_dir / "stats_gpu0.json"
    stats_1 = out_dir / "stats_gpu1.json"

    def make_gpu_cmd(gpu_idx: int, ids: list[str], seed: int, a1: Path, a2a: Path, sj: Path) -> list[str]:
        return [
            bin_path,
            "--puzzles", str(puzzles_csv),
            "--ids", ",".join(ids),
            "--cold-sec", str(COLD_SEC),
            "--warm-sec", str(WARM_SEC),
            "--warm-rounds", str(WARM_ROUNDS),
            "--beam-states", str(BEAM_STATES),
            "--branch-per-state", str(BRANCH_PER_STATE),
            "--reg-cap", str(REG_CAP),
            "--soft-peak-cap", str(SOFT_PEAK_CAP),
            "--max-remat-ops", str(MAX_REMAT_OPS),
            "--probe-targets", str(PROBE_TARGETS),
            "--bloom-mb", str(BLOOM_MB),
            "--beam-width", str(BEAM_WIDTH),
            "--expand-width", str(EXPAND_WIDTH),
            "--range-radius", str(RANGE_RADIUS),
            "--alpha", str(ALPHA_SHARED),
            "--gpu", str(gpu_idx),
            "--seed", str(seed),
            "--arm1-csv", str(a1),
            "--out-csv", str(a2a),
            "--stats-json", str(sj),
        ]

    cmd_g0 = make_gpu_cmd(0, GPU0_IDS, 300101, arm1_0, arm2a_0, stats_0)
    cmd_g1 = make_gpu_cmd(1, GPU1_IDS, 300201, arm1_1, arm2a_1, stats_1)

    gpu_env = dict(env)
    gpu_env["OMP_NUM_THREADS"] = "2"

    print("=== Launching Step 1: Arm 1 Cold + Arm 2a GPU Warm (4 on GPU0 + 4 on GPU1) ===", flush=True)
    rc_g0, rc_g1, wall_gpu = launch_pair(
        cmd_g0, cmd_g1, src_dir, gpu_env, out_dir / "regbeam_gpu0.log", out_dir / "regbeam_gpu1.log"
    )
    print(f"=== Step 1 finished: rc0={rc_g0} rc1={rc_g1} wall={wall_gpu}s ===", flush=True)
    print("--- regbeam_gpu0.log ---\n" + (out_dir / "regbeam_gpu0.log").read_text(encoding="utf-8", errors="replace"), flush=True)
    print("--- regbeam_gpu1.log ---\n" + (out_dir / "regbeam_gpu1.log").read_text(encoding="utf-8", errors="replace"), flush=True)

    arm1_map = {}
    arm1_map.update(load_csv_map(arm1_0))
    arm1_map.update(load_csv_map(arm1_1))

    arm2a_raw = {}
    arm2a_raw.update(load_csv_map(arm2a_0))
    arm2a_raw.update(load_csv_map(arm2a_1))

    arm2a_map = {}
    for pid in ORDERED_IDS:
        cand = arm1_map.get(pid)
        if pid in arm2a_raw and (cand is None or prog_len(arm2a_raw[pid]) <= prog_len(cand)):
            cand = arm2a_raw[pid]
        if cand is not None:
            arm2a_map[pid] = cand

    write_csv(out_dir / "arm1_cold.csv", ORDERED_IDS, arm1_map)
    write_csv(out_dir / "arm2a_cold_gpuwarm.csv", ORDERED_IDS, arm2a_map)

    if rc_g0 != 0 or rc_g1 != 0 or len(arm2a_map) != len(ORDERED_IDS):
        print(f"[FATAL] Step 1 failed or incomplete: rc0={rc_g0} rc1={rc_g1} solved={len(arm2a_map)}/8", flush=True)
        return 1

    # =========================================================================
    # Step 2 (PURE COLD): Arm 2b — Post-Cold triwalk_v9 (--no-cold-island, 90s/pz)
    #   Note: Move 17E (exact-division scaling) stays ENABLED!
    # =========================================================================
    tw9_bin = str(tw9_dir / "triwalk_v9")
    arm2b_raw_csv = out_dir / "arm2b_tw9_raw.csv"
    tw9_arm2b_work = work_root / "tw9_arm2b_out"
    tw9_arm2b_work.mkdir(parents=True, exist_ok=True)

    tw9_ids = [
        "scored_0183", "scored_0744", "scored_0844", "scored_0002",
        "scored_0865", "scored_0001", "scored_0098", "scored_0703",
    ]

    cmd_tw9_2b = [
        tw9_bin,
        "--puzzles", str(puzzles_csv),
        "--init", str(out_dir / "arm2a_cold_gpuwarm.csv"),
        "--ids", ",".join(tw9_ids),
        "--seconds-per-puzzle", str(TW9_SEC),
        "--threads", "4",
        "--seed", "300501",
        "--soft-reg-cap", "52",
        "--no-17d",
        "--no-move18",
        "--no-hub-insert",
        "--no-internal-lll",
        "--no-midtree-rr",
        "--no-cold-island",
        "--out-dir", str(tw9_arm2b_work),
        "--out-csv", str(arm2b_raw_csv),
    ]
    tw9_env = dict(env)
    tw9_env["OMP_NUM_THREADS"] = "4"

    print("=== Launching Step 2: Arm 2b Post-Cold triwalk_v9 (--no-cold-island, Move 17E ON, 90s/pz) ===", flush=True)
    tw9_2b_r = run_cap(cmd_tw9_2b, work_root, tw9_env, timeout=TW9_SEC * 4 + 300)
    (out_dir / "arm2b_tw9.log").write_text(
        f"$ {' '.join(cmd_tw9_2b)}\nrc={tw9_2b_r['returncode']} dt={tw9_2b_r['elapsed_sec']}s\n{tw9_2b_r['stdout']}\n{tw9_2b_r['stderr']}\n",
        encoding="utf-8",
    )
    print(f"=== Step 2 finished: rc={tw9_2b_r['returncode']} wall={tw9_2b_r['elapsed_sec']}s ===", flush=True)
    print(tw9_2b_r["stdout"], flush=True)

    arm2b_raw = load_csv_map(arm2b_raw_csv)
    arm2_best = {}
    for pid in ORDERED_IDS:
        cand = arm1_map[pid]
        if prog_len(arm2a_map[pid]) <= prog_len(cand):
            cand = arm2a_map[pid]
        if pid in arm2b_raw and prog_len(arm2b_raw[pid]) < prog_len(cand):
            cand = arm2b_raw[pid]
        arm2_best[pid] = cand
    write_csv(out_dir / "arm2_cold_polished.csv", ORDERED_IDS, arm2_best)

    # =========================================================================
    # Step 3 (MEMETIC CROSSOVER): Arm 3 — Head + Cold RegBeam-v4 -> 90s TW9
    #   Uses --init head_ind8.csv --pool-csvs arm2_cold_polished.csv,arm1_cold.csv
    #   Keep Move 11 (Memetic DAG Crossover) AND Move 17E (Exact-Div Scaling) ENABLED!
    # =========================================================================
    arm3_raw_csv = out_dir / "arm3_memetic_raw.csv"
    tw9_arm3_work = work_root / "tw9_arm3_out"
    tw9_arm3_work.mkdir(parents=True, exist_ok=True)

    if not head_ind8_csv.is_file():
        print(f"[FATAL] Missing Arm 3 input {head_ind8_csv}", flush=True)
        return 1

    cmd_tw9_3 = [
        tw9_bin,
        "--puzzles", str(puzzles_csv),
        "--init", str(head_ind8_csv),
        "--pool-csvs", f"{out_dir / 'arm2_cold_polished.csv'},{out_dir / 'arm1_cold.csv'}",
        "--ids", ",".join(tw9_ids),
        "--seconds-per-puzzle", str(TW9_SEC),
        "--threads", "4",
        "--seed", "300701",
        "--soft-reg-cap", "52",
        "--no-17d",
        "--no-move18",
        "--no-hub-insert",
        "--no-internal-lll",
        "--no-midtree-rr",
        "--no-cold-island",
        "--out-dir", str(tw9_arm3_work),
        "--out-csv", str(arm3_raw_csv),
    ]

    print("=== Launching Step 3: Arm 3 Memetic Crossover (Head + Cold RegBeam-v4 -> 90s TW9) ===", flush=True)
    tw9_3_r = run_cap(cmd_tw9_3, work_root, tw9_env, timeout=TW9_SEC * 4 + 300)
    (out_dir / "arm3_memetic_tw9.log").write_text(
        f"$ {' '.join(cmd_tw9_3)}\nrc={tw9_3_r['returncode']} dt={tw9_3_r['elapsed_sec']}s\n{tw9_3_r['stdout']}\n{tw9_3_r['stderr']}\n",
        encoding="utf-8",
    )
    print(f"=== Step 3 finished: rc={tw9_3_r['returncode']} wall={tw9_3_r['elapsed_sec']}s ===", flush=True)
    print(tw9_3_r["stdout"], flush=True)

    head_map = load_csv_map(head_ind8_csv)
    arm3_raw = load_csv_map(arm3_raw_csv)
    arm3_best = {}
    per_puzzle_lens = {}
    for pid in ORDERED_IDS:
        lh = prog_len(head_map[pid])
        l1 = prog_len(arm1_map[pid])
        l2a = prog_len(arm2a_map[pid])
        l2 = prog_len(arm2_best[pid])
        cand3 = head_map[pid]
        src3 = "head"
        if l2 < prog_len(cand3):
            cand3 = arm2_best[pid]
            src3 = "arm2_cold"
        l3_raw = None
        if pid in arm3_raw:
            l3_raw = prog_len(arm3_raw[pid])
            if l3_raw < prog_len(cand3):
                cand3 = arm3_raw[pid]
                src3 = "arm3_memetic"
        arm3_best[pid] = cand3
        per_puzzle_lens[pid] = {
            "head_ops": lh,
            "arm1_ops": l1,
            "arm2a_ops": l2a,
            "arm2_ops": l2,
            "arm3_raw_ops": l3_raw,
            "arm3_best_ops": prog_len(cand3),
            "arm3_src": src3,
        }

    write_csv(out_dir / "arm3_memetic_best.csv", ORDERED_IDS, arm3_best)

    gpu_puzzles = []
    for sp in (stats_0, stats_1):
        if sp.is_file():
            gpu_puzzles.extend(json.loads(sp.read_text(encoding="utf-8")).get("puzzles", []))

    summary = {
        "batch_id": "wave30_regbeam_v4_ind8",
        "config": {
            "cold_sec": COLD_SEC,
            "warm_sec": WARM_SEC,
            "warm_rounds": WARM_ROUNDS,
            "beam_states": BEAM_STATES,
            "branch_per_state": BRANCH_PER_STATE,
            "reg_cap": REG_CAP,
            "soft_peak_cap": SOFT_PEAK_CAP,
            "max_remat_ops": MAX_REMAT_OPS,
            "probe_targets": PROBE_TARGETS,
            "bloom_mb": BLOOM_MB,
            "beam_width": BEAM_WIDTH,
            "expand_width": EXPAND_WIDTH,
            "range_radius": RANGE_RADIUS,
            "alpha_shared": ALPHA_SHARED,
            "tw9_sec": TW9_SEC,
        },
        "stage0": stage0_report,
        "timings": {
            "wall_gpu_sec": wall_gpu,
            "wall_arm2b_tw9_sec": tw9_2b_r["elapsed_sec"],
            "wall_arm3_tw9_sec": tw9_3_r["elapsed_sec"],
            "wall_total_sec": round(time.perf_counter() - t_all, 2),
        },
        "rc": {"gpu0": rc_g0, "gpu1": rc_g1, "tw9_2b": tw9_2b_r["returncode"], "tw9_3": tw9_3_r["returncode"]},
        "per_puzzle_lens": per_puzzle_lens,
        "gpu_puzzles": gpu_puzzles,
    }
    (out_dir / "pilot8_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"=== WAVE 30 REGBEAM-V4 IND8 COMPLETE in {summary['timings']['wall_total_sec']}s ===", flush=True)
    return 0 if (rc_g0 == 0 and rc_g1 == 0 and tw9_2b_r["returncode"] == 0 and tw9_3_r["returncode"] == 0) else 1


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


def stage_dataset(username: str) -> dict:
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    stage0_runner = RUN_DIR / "stage0_runner.py"
    pilot8_runner = RUN_DIR / "pilot8_runner.py"
    head_ind8 = RUN_DIR / "head_ind8.csv"

    stage0_runner.write_text(STAGE0_RUNNER_SRC, encoding="utf-8")
    pilot8_runner.write_text(PILOT8_RUNNER_SRC, encoding="utf-8")

    # Extract 8-puzzle Head subset strictly for Arm 3 Memetic Crossover (leaving HEAD_CSV read-only!)
    head_map = load_csv_map(HEAD_CSV)
    with head_ind8.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "program"])
        for pid in ORDERED_IDS:
            if pid not in head_map:
                raise KeyError(f"Missing {pid} in {HEAD_CSV}")
            w.writerow([pid, head_map[pid]])

    staged = build_staged_dataset(
        slug=DATASET_SLUG,
        title=DATASET_TITLE,
        username=username,
        includes=[
            "cuda/regbeam_v4_gpu",
            "cpp/include/verifier.hpp",
            "cpp/scheduler/reg_sched.hpp",
            "cpp/triwalk_v9",
        ],
        extra_files=[
            (stage0_runner, "runners/stage0_runner.py"),
            (pilot8_runner, "runners/pilot8_runner.py"),
            (head_ind8, "arm3_inputs/head_ind8.csv"),
        ],
    )
    return staged


def replay_value_set_and_divs(starts: List[int], targets: Set[int], prog_json: str) -> tuple[Set[int], int, int, int]:
    regs: Dict[int, int] = {i: v for i, v in enumerate(starts)}
    vals: Set[int] = set(starts)
    tot_divs = 0
    large_divs = 0
    target_large_divs = 0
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
            tot_divs += 1
            if b > 10:
                large_divs += 1
                if v in targets:
                    target_large_divs += 1
        else:
            raise ValueError(f"Bad op {op}")
        regs[d] = v
        vals.add(v)
    return vals, tot_divs, large_divs, target_large_divs


def jaccard_dist(a: Set[int], b: Set[int]) -> float:
    u = a | b
    if not u:
        return 0.0
    return 1.0 - (len(a & b) / len(u))


def analyze_and_verify() -> int:
    puzzles: Dict[str, Dict] = {}
    with PUZZLES_CSV.open("r", encoding="utf-8", newline="") as f:
        r = csv.DictReader(f)
        for row in r:
            if row["id"] in ORDERED_IDS:
                puzzles[row["id"]] = {
                    "starts": json.loads(row["starting_values"]),
                    "targets": set(json.loads(row["targets"])),
                }

    head_map = load_csv_map(HEAD_CSV)
    arm1_map = load_csv_map(RUN_DIR / "arm1_cold.csv")
    arm2a_map = load_csv_map(RUN_DIR / "arm2a_cold_gpuwarm.csv")
    arm2_map = load_csv_map(RUN_DIR / "arm2_cold_polished.csv")
    arm3_map = load_csv_map(RUN_DIR / "arm3_memetic_best.csv")

    ver_results = {}
    all_ok = True
    for label, fname in [
        ("arm1", "arm1_cold.csv"),
        ("arm2a", "arm2a_cold_gpuwarm.csv"),
        ("arm2", "arm2_cold_polished.csv"),
        ("arm3", "arm3_memetic_best.csv"),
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
            print(f"[VERIFIED] {fname}: valid={parsed.get('valid_puzzles')}/{parsed.get('total_puzzles')} total_ops={parsed.get('total_ops')} peak_max={parsed.get('max_peak_live_regs')}")

    sys.path.insert(0, str(WORKSPACE_ROOT))
    from src.verifier import load_puzzles, verify_program

    pz_objs = load_puzzles(PUZZLES_CSV)
    rows_out = []
    winners = {}
    tot_head = tot_a1 = tot_a2a = tot_a2 = tot_a3 = 0
    wins_a1 = wins_a2 = wins_a3 = 0
    ties_a2 = 0

    print("\n=== WAVE 30 REGBEAM-V4 IND8 3-ARM COMPARISON (vs 138,605 HEAD) ===")
    print(f"{'ID':<12} {'Bits':<4} {'Head':>7} {'Arm1':>9} {'Arm2a':>9} {'Arm2':>9} {'Arm3':>9} {'d2':>5} {'d3':>5} {'Jac1':>5} {'LDiv2':>6}")
    for pid in ORDERED_IDS:
        ref = HEAD_REF[pid]
        pz = pz_objs[pid]
        vr_h = verify_program(pz, head_map[pid])
        vr_1 = verify_program(pz, arm1_map[pid]) if pid in arm1_map else None
        vr_2a = verify_program(pz, arm2a_map[pid]) if pid in arm2a_map else None
        vr_2 = verify_program(pz, arm2_map[pid]) if pid in arm2_map else None
        vr_3 = verify_program(pz, arm3_map[pid]) if pid in arm3_map else None

        non_t = set(puzzles[pid]["starts"]) | puzzles[pid]["targets"]
        vs_h, _, _, _ = replay_value_set_and_divs(puzzles[pid]["starts"], puzzles[pid]["targets"], head_map[pid])
        vs_h -= non_t
        vs_1, d1_tot, d1_big, d1_tbig = replay_value_set_and_divs(puzzles[pid]["starts"], puzzles[pid]["targets"], arm1_map[pid]) if pid in arm1_map else (set(), 0, 0, 0)
        vs_1 -= non_t
        vs_2, d2_tot, d2_big, d2_tbig = replay_value_set_and_divs(puzzles[pid]["starts"], puzzles[pid]["targets"], arm2_map[pid]) if pid in arm2_map else (set(), 0, 0, 0)
        vs_2 -= non_t
        vs_3, d3_tot, d3_big, d3_tbig = replay_value_set_and_divs(puzzles[pid]["starts"], puzzles[pid]["targets"], arm3_map[pid]) if pid in arm3_map else (set(), 0, 0, 0)
        vs_3 -= non_t

        j1 = jaccard_dist(vs_h, vs_1)
        j2 = jaccard_dist(vs_h, vs_2)
        j3 = jaccard_dist(vs_h, vs_3)

        lh = vr_h.length
        l1 = vr_1.length if vr_1 else -1
        l2a = vr_2a.length if vr_2a else -1
        l2 = vr_2.length if vr_2 else -1
        l3 = vr_3.length if vr_3 else -1
        d2 = l2 - lh if l2 > 0 else 9999
        d3 = l3 - lh if l3 > 0 else 9999

        tot_head += lh
        if l1 > 0:
            tot_a1 += l1
            if l1 < lh:
                wins_a1 += 1
        if l2a > 0:
            tot_a2a += l2a
        if l2 > 0:
            tot_a2 += l2
            if l2 < lh:
                wins_a2 += 1
            elif l2 == lh:
                ties_a2 += 1
        if l3 > 0:
            tot_a3 += l3
            if l3 < lh:
                wins_a3 += 1

        # Collect strict wins over Head across Arm 2 and Arm 3
        best_win_prog = None
        best_win_len = lh
        if l2 > 0 and l2 < best_win_len:
            best_win_len = l2
            best_win_prog = arm2_map[pid]
        if l3 > 0 and l3 < best_win_len:
            best_win_len = l3
            best_win_prog = arm3_map[pid]
        if best_win_prog is not None:
            winners[pid] = best_win_prog

        s1 = f"{l1}(p{vr_1.peak_live_regs})" if vr_1 else "ERR"
        s2a = f"{l2a}(p{vr_2a.peak_live_regs})" if vr_2a else "ERR"
        s2 = f"{l2}(p{vr_2.peak_live_regs})" if vr_2 else "ERR"
        s3 = f"{l3}(p{vr_3.peak_live_regs})" if vr_3 else "ERR"
        print(f"{pid:<12} {ref['bits']:<4} {lh:>3}(p{vr_h.peak_live_regs:<2}) {s1:>9} {s2a:>9} {s2:>9} {s3:>9} {d2:>+5} {d3:>+5} {j1:>5.2f} {d2_big:>2}/{d2_tot:<2}")

        rows_out.append({
            "id": pid,
            "bits": ref["bits"],
            "vl_maxT": ref["vl_maxT"],
            "head_ops": lh,
            "head_peak": vr_h.peak_live_regs,
            "v3_arm1": ref["v3_a1"],
            "v3_arm2": ref["v3_a2"],
            "arm1_ops": l1,
            "arm1_peak": vr_1.peak_live_regs if vr_1 else None,
            "arm2a_ops": l2a,
            "arm2a_peak": vr_2a.peak_live_regs if vr_2a else None,
            "arm2_ops": l2,
            "arm2_peak": vr_2.peak_live_regs if vr_2 else None,
            "arm3_ops": l3,
            "arm3_peak": vr_3.peak_live_regs if vr_3 else None,
            "delta_arm2_vs_head": d2,
            "delta_arm3_vs_head": d3,
            "jaccard_arm1_vs_head": round(j1, 4),
            "jaccard_arm2_vs_head": round(j2, 4),
            "jaccard_arm3_vs_head": round(j3, 4),
            "divs_arm1": {"total": d1_tot, "d_gt_10": d1_big, "target_d_gt_10": d1_tbig},
            "divs_arm2": {"total": d2_tot, "d_gt_10": d2_big, "target_d_gt_10": d2_tbig},
            "divs_arm3": {"total": d3_tot, "d_gt_10": d3_big, "target_d_gt_10": d3_tbig},
        })

    print(
        f"TOTALS: Head={tot_head} | Arm1={tot_a1} (wins={wins_a1}/8) | Arm2a={tot_a2a} "
        f"| Arm2={tot_a2} (wins={wins_a2}/8, ties={ties_a2}/8, d={tot_a2 - tot_head:+d}) "
        f"| Arm3={tot_a3} (wins={wins_a3}/8, d={tot_a3 - tot_head:+d})"
    )

    win_csv = RUN_DIR / "winners_v4_ind8.csv"
    with win_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "program"])
        for pid in ORDERED_IDS:
            if pid in winners:
                w.writerow([pid, winners[pid]])
    print(f"[WINNERS] Wrote {len(winners)} strict wins over Head to {win_csv}")

    if winners:
        cp_w = subprocess.run(
            [
                sys.executable, "-m", "src.verifier",
                "--submission", str(win_csv),
                "--puzzles", str(PUZZLES_CSV),
                "--allow-partial",
                "--json",
            ],
            cwd=str(WORKSPACE_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        if cp_w.returncode != 0:
            print(f"[FAIL] winners_v4_ind8.csv verifier failed!\n{cp_w.stdout}\n{cp_w.stderr}")
            all_ok = False
        else:
            pw = json.loads(cp_w.stdout)
            ver_results["winners"] = pw
            print(f"[VERIFIED] winners_v4_ind8.csv: valid={pw.get('valid_puzzles')}/{pw.get('total_puzzles')} total_ops={pw.get('total_ops')} peak_max={pw.get('max_peak_live_regs')}")

    analysis = {
        "tot_head": tot_head,
        "tot_arm1": tot_a1,
        "tot_arm2a": tot_a2a,
        "tot_arm2": tot_a2,
        "tot_arm3": tot_a3,
        "delta_arm2_vs_head": tot_a2 - tot_head,
        "delta_arm3_vs_head": tot_a3 - tot_head,
        "wins_arm1": wins_a1,
        "wins_arm2": wins_a2,
        "ties_arm2": ties_a2,
        "wins_arm3": wins_a3,
        "strict_winners_count": len(winners),
        "rows": rows_out,
        "verifier_summaries": ver_results,
    }
    (RUN_DIR / "local_analysis.json").write_text(json.dumps(analysis, indent=2) + "\n", encoding="utf-8")
    return 0 if all_ok else 1
