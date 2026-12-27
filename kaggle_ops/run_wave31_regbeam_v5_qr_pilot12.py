#!/usr/bin/env python3
"""Offline wave31 regbeam v5 qr pilot12 recipe. See the RegBeam preparation report for prerequisites."""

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
DATASET_TITLE = "Santa 2026 Wave31 RegBeam v5 QR Pilot12"
BATCH_ID = "wave31_regbeam_v5_qr_pilot12"

ORDERED_IDS: List[str] = [
    # 8 independent (exact prior experiment v4 overlap; v4 Arm 2 = 2,041, Head = 1,987)
    "scored_0098", "scored_0703",
    "scored_0001", "scored_0865",
    "scored_0002", "scored_0183", "scored_0844", "scored_0744",
    # 2 shared
    "scored_0517", "scored_0714",
    # 2 multiplicative
    "scored_0488", "scored_0341",
]
IND8_IDS: List[str] = ORDERED_IDS[:8]

# Balanced 2xT4 split: each GPU gets 2x 60b ind + 1x 50b ind + 1x 40b ind + 1x shared + 1x mul
GPU0_IDS: List[str] = [
    "scored_0183", "scored_0844", "scored_0001", "scored_0098", "scored_0714", "scored_0488"
]
GPU1_IDS: List[str] = [
    "scored_0002", "scored_0744", "scored_0865", "scored_0703", "scored_0517", "scored_0341"
]

# Verified 138,304 Head + prior experiment v4 Arm 1/2 reference (for the 8 independent puzzles)
HEAD_REF: Dict[str, Dict] = {
    "scored_0098": {"bits": "40b", "fam": "ind", "vl_maxT": 2.844, "head": 187, "head_pk": 44, "v4_a1": 191, "v4_a2a": 191, "v4_a2": 190},
    "scored_0703": {"bits": "40b", "fam": "ind", "vl_maxT": 3.179, "head": 171, "head_pk": 45, "v4_a1": 171, "v4_a2a": 171, "v4_a2": 171},
    "scored_0001": {"bits": "50b", "fam": "ind", "vl_maxT": 1.512, "head": 236, "head_pk": 45, "v4_a1": 240, "v4_a2a": 237, "v4_a2": 237},
    "scored_0865": {"bits": "50b", "fam": "ind", "vl_maxT": 1.845, "head": 239, "head_pk": 46, "v4_a1": 249, "v4_a2a": 245, "v4_a2": 243},
    "scored_0002": {"bits": "60b", "fam": "ind", "vl_maxT": 1.010, "head": 264, "head_pk": 46, "v4_a1": 298, "v4_a2a": 288, "v4_a2": 280},
    "scored_0183": {"bits": "60b", "fam": "ind", "vl_maxT": 1.001, "head": 309, "head_pk": 48, "v4_a1": 325, "v4_a2a": 318, "v4_a2": 318},
    "scored_0844": {"bits": "60b", "fam": "ind", "vl_maxT": 1.056, "head": 274, "head_pk": 47, "v4_a1": 298, "v4_a2a": 290, "v4_a2": 286},
    "scored_0744": {"bits": "60b", "fam": "ind", "vl_maxT": 1.001, "head": 307, "head_pk": 48, "v4_a1": 320, "v4_a2a": 316, "v4_a2": 316},
    "scored_0517": {"bits": "50b", "fam": "shr", "vl_maxT": 1.158, "head": 146, "head_pk": 28, "v4_a1": None, "v4_a2a": None, "v4_a2": None},
    "scored_0714": {"bits": "58b", "fam": "shr", "vl_maxT": 2.143, "head": 143, "head_pk": 27, "v4_a1": None, "v4_a2a": None, "v4_a2": None},
    "scored_0488": {"bits": "56b", "fam": "mul", "vl_maxT": 3.624, "head": 144, "head_pk": 30, "v4_a1": None, "v4_a2a": None, "v4_a2": None},
    "scored_0341": {"bits": "46b", "fam": "mul", "vl_maxT": 1.085, "head": 136, "head_pk": 32, "v4_a1": None, "v4_a2a": None, "v4_a2": None},
}

RUN_DIR = WORKSPACE_ROOT / "runs" / BATCH_ID
HEAD_CSV = WORKSPACE_ROOT / "submissions" / "cleanroom_wave8_current.csv"
PUZZLES_CSV = WORKSPACE_ROOT / "data" / "puzzles.csv"

STAGE0_RUNNER_SRC = r'''#!/usr/bin/env python3
"""Remote Kaggle GPU Stage 0: clean nvcc build (0 warnings) + 5/5 unit tests for cuda/regbeam_v5_gpu."""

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
    src_dir = work_root / "cuda" / "regbeam_v5_gpu"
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
        test_r = run(["./test_regbeam_v5_gpu"], src_dir, env, 300)

    report = {
        "stage": "stage0_regbeam_v5_gpu",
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

PILOT12_RUNNER_SRC = r'''#!/usr/bin/env python3
"""Remote Kaggle 2x Tesla T4 GPU runner for Wave 31 RegBeam-v5 QR-Product-MITM 12-Puzzle 3-Arm Pilot:
  Step 0: Clean build (cuda/regbeam_v5_gpu + cpp/triwalk_v9) + ./test_regbeam_v5_gpu (5/5 pass gate).
  Step 1 (PURE COLD): Arm 1 (RegBeam-v5 Raw Cold, 120s/pz) + Arm 2a (GPU Warm + QR-MITM, 45s/pz, 4 rounds)
          across 2x T4 in parallel (6 puzzles GPU0 + 6 puzzles GPU1). NO head CSV passed!
  Step 2 (PURE COLD): Arm 2b (triwalk_v9 --no-cold-island 60s/pz on 4 CPU threads).
  Step 3 (ARM 3a — HEAD WARM RIP-OUT WITH QR-PRODUCT-MITM):
          regbeam_v5_gpu --warm-only --init-csv arm3_inputs/head_pilot12.csv --warm-sec 90 --warm-rounds 6
          across 2x T4 in parallel (6 puzzles GPU0 + 6 puzzles GPU1).
  Step 4 (ARM 3b — POST-QR TW9 POLISH):
          triwalk_v9 --init arm3a_head_gpuwarm.csv --no-cold-island 60s/pz on 4 CPU threads.
  Step 5: Monotone merges + pilot12_summary.json.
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
    "scored_0517", "scored_0714",
    "scored_0488", "scored_0341",
]
GPU0_IDS = ["scored_0183", "scored_0844", "scored_0001", "scored_0098", "scored_0714", "scored_0488"]
GPU1_IDS = ["scored_0002", "scored_0744", "scored_0865", "scored_0703", "scored_0517", "scored_0341"]
TW9_IDS = [
    "scored_0183", "scored_0744", "scored_0844", "scored_0002",
    "scored_0865", "scored_0001", "scored_0098", "scored_0703",
    "scored_0714", "scored_0517", "scored_0488", "scored_0341",
]

COLD_SEC = 120
WARM_SEC_COLD = 45
WARM_ROUNDS_COLD = 4
WARM_SEC_ARM3 = 90
WARM_ROUNDS_ARM3 = 6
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
TW9_SEC = 60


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

    src_dir = work_root / "cuda" / "regbeam_v5_gpu"
    tw9_dir = work_root / "cpp" / "triwalk_v9"
    head_pilot12_csv = work_root / "arm3_inputs" / "head_pilot12.csv"
    puzzles_csv = find_puzzles_csv(os.environ.get("SANTA_PUZZLES_CSV"))
    env = dict(os.environ)

    # =========================================================================
    # Step 0: Environment + Clean Build + 5/5 Remote GPU Unit Tests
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
    print(f"=== BUILD regbeam_v5_gpu rc={build_gpu['returncode']} dt={build_gpu['elapsed_sec']}s warnings={len(warn_lines)} ===", flush=True)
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

    test_r = run_cap(["./test_regbeam_v5_gpu"], src_dir, env, 300)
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

    bin_path = str(src_dir / "regbeam_v5_gpu")
    tw9_bin = str(tw9_dir / "triwalk_v9")
    gpu_env = dict(env)
    gpu_env["OMP_NUM_THREADS"] = "2"
    tw9_env = dict(env)
    tw9_env["OMP_NUM_THREADS"] = "4"

    # =========================================================================
    # Step 1 (PURE COLD): Arm 1 (120s Cold) + Arm 2a (45s GPU Warm + QR-MITM)
    # =========================================================================
    arm1_0 = out_dir / "arm1_gpu0.csv"
    arm1_1 = out_dir / "arm1_gpu1.csv"
    arm2a_0 = out_dir / "arm2a_gpu0.csv"
    arm2a_1 = out_dir / "arm2a_gpu1.csv"
    stats_cold_0 = out_dir / "stats_cold_gpu0.json"
    stats_cold_1 = out_dir / "stats_cold_gpu1.json"

    def make_cold_cmd(gpu_idx: int, ids: list[str], seed: int, a1: Path, a2a: Path, sj: Path) -> list[str]:
        return [
            bin_path,
            "--puzzles", str(puzzles_csv),
            "--ids", ",".join(ids),
            "--cold-sec", str(COLD_SEC),
            "--warm-sec", str(WARM_SEC_COLD),
            "--warm-rounds", str(WARM_ROUNDS_COLD),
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

    print("=== Launching Step 1: Arm 1 Cold (120s) + Arm 2a GPU Warm (45s) on 2xT4 (6+6) ===", flush=True)
    rc_c0, rc_c1, wall_cold_gpu = launch_pair(
        make_cold_cmd(0, GPU0_IDS, 310101, arm1_0, arm2a_0, stats_cold_0),
        make_cold_cmd(1, GPU1_IDS, 310201, arm1_1, arm2a_1, stats_cold_1),
        src_dir, gpu_env, out_dir / "regbeam_cold_gpu0.log", out_dir / "regbeam_cold_gpu1.log"
    )
    print(f"=== Step 1 finished: rc0={rc_c0} rc1={rc_c1} wall={wall_cold_gpu}s ===", flush=True)
    print("--- regbeam_cold_gpu0.log ---\n" + (out_dir / "regbeam_cold_gpu0.log").read_text(encoding="utf-8", errors="replace"), flush=True)
    print("--- regbeam_cold_gpu1.log ---\n" + (out_dir / "regbeam_cold_gpu1.log").read_text(encoding="utf-8", errors="replace"), flush=True)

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

    if rc_c0 != 0 or rc_c1 != 0 or len(arm2a_map) != len(ORDERED_IDS):
        print(f"[FATAL] Step 1 failed or incomplete: rc0={rc_c0} rc1={rc_c1} solved={len(arm2a_map)}/12", flush=True)
        return 1

    # =========================================================================
    # Step 2 (PURE COLD): Arm 2b — Post-Cold triwalk_v9 (--no-cold-island, 60s/pz)
    # =========================================================================
    arm2b_raw_csv = out_dir / "arm2b_tw9_raw.csv"
    tw9_arm2b_work = work_root / "tw9_arm2b_out"
    tw9_arm2b_work.mkdir(parents=True, exist_ok=True)

    cmd_tw9_2b = [
        tw9_bin,
        "--puzzles", str(puzzles_csv),
        "--init", str(out_dir / "arm2a_cold_gpuwarm.csv"),
        "--ids", ",".join(TW9_IDS),
        "--seconds-per-puzzle", str(TW9_SEC),
        "--threads", "4",
        "--seed", "310501",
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
    print("=== Launching Step 2: Arm 2b Post-Cold triwalk_v9 (--no-cold-island, 60s/pz, 4 threads) ===", flush=True)
    tw9_2b_r = run_cap(cmd_tw9_2b, work_root, tw9_env, timeout=TW9_SEC * 5 + 300)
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
    # Step 3 (ARM 3a): Head Warm Rip-Out with RegBeam-v5 QR-Product-MITM
    #   --warm-only --init-csv head_pilot12.csv --warm-sec 90 --warm-rounds 6
    # =========================================================================
    if not head_pilot12_csv.is_file():
        print(f"[FATAL] Missing Arm 3 input {head_pilot12_csv}", flush=True)
        return 1

    arm3a_0 = out_dir / "arm3a_gpu0.csv"
    arm3a_1 = out_dir / "arm3a_gpu1.csv"
    stats_arm3_0 = out_dir / "stats_arm3_gpu0.json"
    stats_arm3_1 = out_dir / "stats_arm3_gpu1.json"

    def make_arm3_cmd(gpu_idx: int, ids: list[str], seed: int, outp: Path, sj: Path) -> list[str]:
        return [
            bin_path,
            "--puzzles", str(puzzles_csv),
            "--ids", ",".join(ids),
            "--init-csv", str(head_pilot12_csv),
            "--warm-only",
            "--warm-sec", str(WARM_SEC_ARM3),
            "--warm-rounds", str(WARM_ROUNDS_ARM3),
            "--bloom-mb", str(BLOOM_MB),
            "--beam-width", str(BEAM_WIDTH),
            "--expand-width", str(EXPAND_WIDTH),
            "--range-radius", str(RANGE_RADIUS),
            "--gpu", str(gpu_idx),
            "--seed", str(seed),
            "--out-csv", str(outp),
            "--stats-json", str(sj),
        ]

    print("=== Launching Step 3: Arm 3a Head Warm Rip-Out with QR-Product-MITM (90s/pz, 6 rounds, 2xT4) ===", flush=True)
    rc_w0, rc_w1, wall_arm3_gpu = launch_pair(
        make_arm3_cmd(0, GPU0_IDS, 310701, arm3a_0, stats_arm3_0),
        make_arm3_cmd(1, GPU1_IDS, 310801, arm3a_1, stats_arm3_1),
        src_dir, gpu_env, out_dir / "regbeam_arm3_gpu0.log", out_dir / "regbeam_arm3_gpu1.log"
    )
    print(f"=== Step 3 finished: rc0={rc_w0} rc1={rc_w1} wall={wall_arm3_gpu}s ===", flush=True)
    print("--- regbeam_arm3_gpu0.log ---\n" + (out_dir / "regbeam_arm3_gpu0.log").read_text(encoding="utf-8", errors="replace"), flush=True)
    print("--- regbeam_arm3_gpu1.log ---\n" + (out_dir / "regbeam_arm3_gpu1.log").read_text(encoding="utf-8", errors="replace"), flush=True)

    head_map = load_csv_map(head_pilot12_csv)
    arm3a_raw = {}
    arm3a_raw.update(load_csv_map(arm3a_0))
    arm3a_raw.update(load_csv_map(arm3a_1))

    arm3a_map = {}
    for pid in ORDERED_IDS:
        cand = head_map[pid]
        if pid in arm3a_raw and prog_len(arm3a_raw[pid]) <= prog_len(cand):
            cand = arm3a_raw[pid]
        arm3a_map[pid] = cand
    write_csv(out_dir / "arm3a_head_gpuwarm.csv", ORDERED_IDS, arm3a_map)

    if rc_w0 != 0 or rc_w1 != 0:
        print(f"[FATAL] Step 3 (Arm 3a) failed: rc0={rc_w0} rc1={rc_w1}", flush=True)
        return 1

    # =========================================================================
    # Step 4 (ARM 3b): Post-QR triwalk_v9 (--no-cold-island, 60s/pz, 4 threads)
    # =========================================================================
    arm3b_raw_csv = out_dir / "arm3b_tw9_raw.csv"
    tw9_arm3b_work = work_root / "tw9_arm3b_out"
    tw9_arm3b_work.mkdir(parents=True, exist_ok=True)

    cmd_tw9_3b = [
        tw9_bin,
        "--puzzles", str(puzzles_csv),
        "--init", str(out_dir / "arm3a_head_gpuwarm.csv"),
        "--ids", ",".join(TW9_IDS),
        "--seconds-per-puzzle", str(TW9_SEC),
        "--threads", "4",
        "--seed", "310901",
        "--soft-reg-cap", "52",
        "--no-17d",
        "--no-move18",
        "--no-hub-insert",
        "--no-internal-lll",
        "--no-midtree-rr",
        "--no-cold-island",
        "--out-dir", str(tw9_arm3b_work),
        "--out-csv", str(arm3b_raw_csv),
    ]
    print("=== Launching Step 4: Arm 3b Post-QR triwalk_v9 (--no-cold-island, 60s/pz, 4 threads) ===", flush=True)
    tw9_3b_r = run_cap(cmd_tw9_3b, work_root, tw9_env, timeout=TW9_SEC * 5 + 300)
    (out_dir / "arm3b_tw9.log").write_text(
        f"$ {' '.join(cmd_tw9_3b)}\nrc={tw9_3b_r['returncode']} dt={tw9_3b_r['elapsed_sec']}s\n{tw9_3b_r['stdout']}\n{tw9_3b_r['stderr']}\n",
        encoding="utf-8",
    )
    print(f"=== Step 4 finished: rc={tw9_3b_r['returncode']} wall={tw9_3b_r['elapsed_sec']}s ===", flush=True)
    print(tw9_3b_r["stdout"], flush=True)

    arm3b_raw = load_csv_map(arm3b_raw_csv)
    arm3_best = {}
    per_puzzle_lens = {}
    for pid in ORDERED_IDS:
        lh = prog_len(head_map[pid])
        l1 = prog_len(arm1_map[pid])
        l2a = prog_len(arm2a_map[pid])
        l2 = prog_len(arm2_best[pid])
        l3a = prog_len(arm3a_map[pid])
        cand3 = arm3a_map[pid]
        src3 = "arm3a_gpuwarm" if l3a < lh else "head"
        l3b_raw = None
        if pid in arm3b_raw:
            l3b_raw = prog_len(arm3b_raw[pid])
            if l3b_raw < prog_len(cand3):
                cand3 = arm3b_raw[pid]
                src3 = "arm3b_tw9"
        arm3_best[pid] = cand3
        per_puzzle_lens[pid] = {
            "head_ops": lh,
            "arm1_ops": l1,
            "arm2a_ops": l2a,
            "arm2_ops": l2,
            "arm3a_ops": l3a,
            "arm3b_raw_ops": l3b_raw,
            "arm3_ops": prog_len(cand3),
            "arm3_src": src3,
        }

    write_csv(out_dir / "arm3_head_qr_tw9.csv", ORDERED_IDS, arm3_best)

    cold_gpu_puzzles = []
    for sp in (stats_cold_0, stats_cold_1):
        if sp.is_file():
            cold_gpu_puzzles.extend(json.loads(sp.read_text(encoding="utf-8")).get("puzzles", []))

    arm3_gpu_puzzles = []
    for sp in (stats_arm3_0, stats_arm3_1):
        if sp.is_file():
            arm3_gpu_puzzles.extend(json.loads(sp.read_text(encoding="utf-8")).get("puzzles", []))

    summary = {
        "batch_id": "wave31_regbeam_v5_qr_pilot12",
        "config": {
            "cold_sec": COLD_SEC,
            "warm_sec_cold": WARM_SEC_COLD,
            "warm_rounds_cold": WARM_ROUNDS_COLD,
            "warm_sec_arm3": WARM_SEC_ARM3,
            "warm_rounds_arm3": WARM_ROUNDS_ARM3,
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
            "wall_cold_gpu_sec": wall_cold_gpu,
            "wall_arm2b_tw9_sec": tw9_2b_r["elapsed_sec"],
            "wall_arm3a_gpu_sec": wall_arm3_gpu,
            "wall_arm3b_tw9_sec": tw9_3b_r["elapsed_sec"],
            "wall_total_sec": round(time.perf_counter() - t_all, 2),
        },
        "rc": {
            "cold_gpu0": rc_c0, "cold_gpu1": rc_c1,
            "tw9_2b": tw9_2b_r["returncode"],
            "arm3_gpu0": rc_w0, "arm3_gpu1": rc_w1,
            "tw9_3b": tw9_3b_r["returncode"],
        },
        "per_puzzle_lens": per_puzzle_lens,
        "cold_gpu_puzzles": cold_gpu_puzzles,
        "arm3_gpu_puzzles": arm3_gpu_puzzles,
    }
    (out_dir / "pilot12_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"=== WAVE 31 REGBEAM-V5 QR PILOT12 COMPLETE in {summary['timings']['wall_total_sec']}s ===", flush=True)
    ok = (
        rc_c0 == 0 and rc_c1 == 0
        and tw9_2b_r["returncode"] == 0
        and rc_w0 == 0 and rc_w1 == 0
        and tw9_3b_r["returncode"] == 0
    )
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


def stage_dataset(username: str) -> dict:
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    stage0_runner = RUN_DIR / "stage0_runner.py"
    pilot12_runner = RUN_DIR / "pilot12_runner.py"
    head_pilot12 = RUN_DIR / "head_pilot12.csv"

    stage0_runner.write_text(STAGE0_RUNNER_SRC, encoding="utf-8")
    pilot12_runner.write_text(PILOT12_RUNNER_SRC, encoding="utf-8")

    # Extract 12-puzzle Head subset strictly for Arm 3 (leaving HEAD_CSV read-only!)
    head_map = load_csv_map(HEAD_CSV)
    with head_pilot12.open("w", encoding="utf-8", newline="") as f:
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
            "cuda/regbeam_v5_gpu",
            "cpp/include/verifier.hpp",
            "cpp/scheduler/reg_sched.hpp",
            "cpp/triwalk_v9",
        ],
        extra_files=[
            (stage0_runner, "runners/stage0_runner.py"),
            (pilot12_runner, "runners/pilot12_runner.py"),
            (head_pilot12, "arm3_inputs/head_pilot12.csv"),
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
    arm3a_map = load_csv_map(RUN_DIR / "arm3a_head_gpuwarm.csv")
    arm3_map = load_csv_map(RUN_DIR / "arm3_head_qr_tw9.csv")

    ver_results = {}
    all_ok = True
    for label, fname in [
        ("arm1", "arm1_cold.csv"),
        ("arm2a", "arm2a_cold_gpuwarm.csv"),
        ("arm2", "arm2_cold_polished.csv"),
        ("arm3a", "arm3a_head_gpuwarm.csv"),
        ("arm3", "arm3_head_qr_tw9.csv"),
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
                f"total_ops={parsed.get('total_ops')} peak_max={parsed.get('max_peak_live_regs')}"
            )

    sys.path.insert(0, str(WORKSPACE_ROOT))
    from src.verifier import load_puzzles, verify_program

    pz_objs = load_puzzles(PUZZLES_CSV)
    rows_out = []
    winners = {}
    winner_sources = {}

    tot_head = tot_a1 = tot_a2a = tot_a2 = tot_a3a = tot_a3 = 0
    ind_head = ind_a1 = ind_a2a = ind_a2 = ind_a3a = ind_a3 = ind_v4_a2 = 0
    wins_a1 = wins_a2 = wins_a3a = wins_a3 = 0
    ind_wins_a2 = ind_wins_a3 = 0

    print("\n=== WAVE 31 REGBEAM-V5 QR PILOT-12 COMPARISON (vs 138,304 HEAD & v4) ===")
    print(f"{'ID':<12} {'Fam':<3} {'Bits':<4} {'Head':>7} {'v4A2':>5} {'Arm1':>9} {'Arm2a':>9} {'Arm2':>9} {'Arm3a':>9} {'Arm3':>9} {'d2':>5} {'d3':>5} {'Jac2':>5}")
    for pid in ORDERED_IDS:
        ref = HEAD_REF[pid]
        pz = pz_objs[pid]
        vr_h = verify_program(pz, head_map[pid])
        vr_1 = verify_program(pz, arm1_map[pid]) if pid in arm1_map else None
        vr_2a = verify_program(pz, arm2a_map[pid]) if pid in arm2a_map else None
        vr_2 = verify_program(pz, arm2_map[pid]) if pid in arm2_map else None
        vr_3a = verify_program(pz, arm3a_map[pid]) if pid in arm3a_map else None
        vr_3 = verify_program(pz, arm3_map[pid]) if pid in arm3_map else None

        non_t = set(puzzles[pid]["starts"]) | puzzles[pid]["targets"]
        vs_h = replay_value_set(puzzles[pid]["starts"], head_map[pid]) - non_t
        vs_1 = (replay_value_set(puzzles[pid]["starts"], arm1_map[pid]) - non_t) if pid in arm1_map else set()
        vs_2 = (replay_value_set(puzzles[pid]["starts"], arm2_map[pid]) - non_t) if pid in arm2_map else set()
        vs_3 = (replay_value_set(puzzles[pid]["starts"], arm3_map[pid]) - non_t) if pid in arm3_map else set()

        j1 = jaccard_dist(vs_h, vs_1)
        j2 = jaccard_dist(vs_h, vs_2)
        j3 = jaccard_dist(vs_h, vs_3)

        lh = vr_h.length
        l1 = vr_1.length if vr_1 else -1
        l2a = vr_2a.length if vr_2a else -1
        l2 = vr_2.length if vr_2 else -1
        l3a = vr_3a.length if vr_3a else -1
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
        if l3a > 0:
            tot_a3a += l3a
            if l3a < lh:
                wins_a3a += 1
        if l3 > 0:
            tot_a3 += l3
            if l3 < lh:
                wins_a3 += 1

        if pid in IND8_IDS:
            ind_head += lh
            ind_v4_a2 += ref["v4_a2"]
            if l1 > 0:
                ind_a1 += l1
            if l2a > 0:
                ind_a2a += l2a
            if l2 > 0:
                ind_a2 += l2
                if l2 < lh:
                    ind_wins_a2 += 1
            if l3a > 0:
                ind_a3a += l3a
            if l3 > 0:
                ind_a3 += l3
                if l3 < lh:
                    ind_wins_a3 += 1

        # Strict best winner over Head across Arm 2 and Arm 3
        best_win_prog = None
        best_win_len = lh
        best_win_src = None
        for src_name, l_cand, m_cand in [
            ("arm1", l1, arm1_map),
            ("arm2a", l2a, arm2a_map),
            ("arm2", l2, arm2_map),
            ("arm3a", l3a, arm3a_map),
            ("arm3", l3, arm3_map),
        ]:
            if l_cand > 0 and l_cand < best_win_len:
                best_win_len = l_cand
                best_win_prog = m_cand[pid]
                best_win_src = src_name
        if best_win_prog is not None:
            winners[pid] = best_win_prog
            winner_sources[pid] = {"src": best_win_src, "ops": best_win_len, "delta_vs_head": best_win_len - lh}

        v4s = str(ref["v4_a2"]) if ref["v4_a2"] is not None else "-"
        s1 = f"{l1}(p{vr_1.peak_live_regs})" if vr_1 else "ERR"
        s2a = f"{l2a}(p{vr_2a.peak_live_regs})" if vr_2a else "ERR"
        s2 = f"{l2}(p{vr_2.peak_live_regs})" if vr_2 else "ERR"
        s3a = f"{l3a}(p{vr_3a.peak_live_regs})" if vr_3a else "ERR"
        s3 = f"{l3}(p{vr_3.peak_live_regs})" if vr_3 else "ERR"
        print(f"{pid:<12} {ref['fam']:<3} {ref['bits']:<4} {lh:>3}(p{vr_h.peak_live_regs:<2}) {v4s:>5} {s1:>9} {s2a:>9} {s2:>9} {s3a:>9} {s3:>9} {d2:>+5} {d3:>+5} {j2:>5.2f}")

        rows_out.append({
            "id": pid,
            "fam": ref["fam"],
            "bits": ref["bits"],
            "vl_maxT": ref["vl_maxT"],
            "head_ops": lh,
            "head_peak": vr_h.peak_live_regs,
            "v4_arm1": ref["v4_a1"],
            "v4_arm2a": ref["v4_a2a"],
            "v4_arm2": ref["v4_a2"],
            "arm1_ops": l1,
            "arm1_peak": vr_1.peak_live_regs if vr_1 else None,
            "arm2a_ops": l2a,
            "arm2a_peak": vr_2a.peak_live_regs if vr_2a else None,
            "arm2_ops": l2,
            "arm2_peak": vr_2.peak_live_regs if vr_2 else None,
            "arm3a_ops": l3a,
            "arm3a_peak": vr_3a.peak_live_regs if vr_3a else None,
            "arm3_ops": l3,
            "arm3_peak": vr_3.peak_live_regs if vr_3 else None,
            "delta_arm2_vs_head": d2,
            "delta_arm2_vs_v4": (l2 - ref["v4_a2"]) if (l2 > 0 and ref["v4_a2"] is not None) else None,
            "delta_arm3a_vs_head": (l3a - lh) if l3a > 0 else None,
            "delta_arm3_vs_head": d3,
            "jaccard_arm1_vs_head": round(j1, 4),
            "jaccard_arm2_vs_head": round(j2, 4),
            "jaccard_arm3_vs_head": round(j3, 4),
        })

    gate_a_pass = (ind_a2 <= ind_v4_a2 - 30) and (ind_wins_a2 >= 2)
    gate_b_pass = (wins_a3 >= 4) and ((tot_a3 - tot_head) <= -15)

    print(
        f"\nIND-8 TOTALS: Head={ind_head} | v4_Arm2={ind_v4_a2} | v5_Arm1={ind_a1} | v5_Arm2a={ind_a2a} "
        f"| v5_Arm2={ind_a2} (vs_v4={ind_a2 - ind_v4_a2:+d}, vs_Head={ind_a2 - ind_head:+d}, wins={ind_wins_a2}/8) "
        f"| v5_Arm3a={ind_a3a} | v5_Arm3={ind_a3} (vs_Head={ind_a3 - ind_head:+d}, wins={ind_wins_a3}/8)"
    )
    print(
        f"ALL-12 TOTALS: Head={tot_head} | Arm1={tot_a1} (wins={wins_a1}/12) | Arm2a={tot_a2a} "
        f"| Arm2={tot_a2} (wins={wins_a2}/12, d={tot_a2 - tot_head:+d}) "
        f"| Arm3a={tot_a3a} (wins={wins_a3a}/12, d={tot_a3a - tot_head:+d}) "
        f"| Arm3={tot_a3} (wins={wins_a3}/12, d={tot_a3 - tot_head:+d})"
    )
    print(f"PASS GATE A (Ind-8 Arm2 <= v4-30 AND >=2/8 Head wins): {gate_a_pass}")
    print(f"PASS GATE B (All-12 Arm3 >=4/12 wins AND <= -15 ops): {gate_b_pass}")
    print(f"OVERALL PASS GATE (A or B): {gate_a_pass or gate_b_pass}")

    win_csv = RUN_DIR / "winners_v5_qr_pilot12.csv"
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
            print(f"[FAIL] winners_v5_qr_pilot12.csv verifier failed!\n{cp_w.stdout}\n{cp_w.stderr}")
            all_ok = False
        else:
            pw = json.loads(cp_w.stdout)
            ver_results["winners"] = pw
            print(
                f"[VERIFIED] winners_v5_qr_pilot12.csv: valid={pw.get('valid_puzzles')}/{pw.get('total_puzzles')} "
                f"total_ops={pw.get('total_ops')} peak_max={pw.get('max_peak_live_regs')}"
            )

    analysis = {
        "tot_head": tot_head,
        "tot_arm1": tot_a1,
        "tot_arm2a": tot_a2a,
        "tot_arm2": tot_a2,
        "tot_arm3a": tot_a3a,
        "tot_arm3": tot_a3,
        "delta_arm2_vs_head": tot_a2 - tot_head,
        "delta_arm3a_vs_head": tot_a3a - tot_head,
        "delta_arm3_vs_head": tot_a3 - tot_head,
        "ind8": {
            "head": ind_head,
            "v4_arm2": ind_v4_a2,
            "arm1": ind_a1,
            "arm2a": ind_a2a,
            "arm2": ind_a2,
            "arm3a": ind_a3a,
            "arm3": ind_a3,
            "delta_arm2_vs_v4": ind_a2 - ind_v4_a2,
            "delta_arm2_vs_head": ind_a2 - ind_head,
            "delta_arm3_vs_head": ind_a3 - ind_head,
            "wins_arm2": ind_wins_a2,
            "wins_arm3": ind_wins_a3,
        },
        "wins_arm1": wins_a1,
        "wins_arm2": wins_a2,
        "wins_arm3a": wins_a3a,
        "wins_arm3": wins_a3,
        "gate_a_pass": gate_a_pass,
        "gate_b_pass": gate_b_pass,
        "overall_pass": gate_a_pass or gate_b_pass,
        "strict_winners_count": len(winners),
        "strict_winner_sources": winner_sources,
        "rows": rows_out,
        "verifier_summaries": ver_results,
    }
    (RUN_DIR / "local_analysis.json").write_text(json.dumps(analysis, indent=2) + "\n", encoding="utf-8")
    return 0 if all_ok else 1
