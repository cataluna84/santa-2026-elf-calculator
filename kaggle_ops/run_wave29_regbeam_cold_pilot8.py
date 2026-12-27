#!/usr/bin/env python3
"""Offline wave29 regbeam cold pilot8 recipe. See the RegBeam preparation report for prerequisites."""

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
DATASET_TITLE = "Santa 2026 Wave29 RegBeam Cold Pilot8"
BATCH_ID = "wave29_regbeam_cold_pilot8"

ORDERED_IDS: List[str] = [
    # 40b
    "scored_0098", "scored_0703",
    # 50b
    "scored_0001", "scored_0012",
    # 60b
    "scored_0002", "scored_0183", "scored_0369", "scored_0493",
]

# Balanced 2xT4 split: each GPU gets 2x 60b + 1x 50b + 1x 40b
GPU0_IDS: List[str] = ["scored_0183", "scored_0369", "scored_0001", "scored_0098"]
GPU1_IDS: List[str] = ["scored_0002", "scored_0493", "scored_0012", "scored_0703"]

# Verified 138,648 head + Wave 23 cold reference for local comparison table
HEAD_REF: Dict[str, Dict] = {
    "scored_0098": {"bits": "40b", "fam": "ind", "head": 187, "head_pk": 44, "w23_cold": 192},
    "scored_0703": {"bits": "40b", "fam": "ind", "head": 171, "head_pk": 45, "w23_cold": None},
    "scored_0001": {"bits": "50b", "fam": "ind", "head": 236, "head_pk": 45, "w23_cold": 239},
    "scored_0012": {"bits": "50b", "fam": "mix", "head": 187, "head_pk": 38, "w23_cold": None},
    "scored_0002": {"bits": "60b", "fam": "ind", "head": 264, "head_pk": 46, "w23_cold": 507},
    "scored_0183": {"bits": "60b", "fam": "ind", "head": 309, "head_pk": 48, "w23_cold": 552},
    "scored_0369": {"bits": "60b", "fam": "mix", "head": 251, "head_pk": 48, "w23_cold": None},
    "scored_0493": {"bits": "60b", "fam": "mix", "head": 257, "head_pk": 47, "w23_cold": None},
}

RUN_DIR = WORKSPACE_ROOT / "runs" / BATCH_ID
HEAD_CSV = WORKSPACE_ROOT / "submissions" / "cleanroom_wave8_current.csv"
PUZZLES_CSV = WORKSPACE_ROOT / "data" / "puzzles.csv"

STAGE0_RUNNER_SRC = r'''#!/usr/bin/env python3
"""Remote Kaggle GPU Stage 0: clean nvcc build + unit tests for cuda/regbeam_cold_gpu."""

import json
import os
import subprocess
import sys
import time
from pathlib import Path


def run(cmd: list[str], cwd: Path, env: dict, timeout: int = 300) -> dict:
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
    src_dir = work_root / "cuda" / "regbeam_cold_gpu"
    tw9_dir = work_root / "cpp" / "triwalk_v9"
    env = dict(os.environ)

    smi = run(["nvidia-smi", "--query-gpu=index,name,memory.total,memory.free", "--format=csv"], src_dir, env, 30)
    nvcc_v = run(["nvcc", "--version"], src_dir, env, 30)
    clean_r = run(["make", "clean"], src_dir, env, 30)
    build_r = run(["make", "all"], src_dir, env, 300)
    tw9_r = run(["make", "-j4", "triwalk_v9"], tw9_dir, env, 300)

    warn_lines = [
        ln for ln in (build_r["stderr"] + "\n" + build_r["stdout"]).splitlines()
        if "warning:" in ln.lower()
    ]

    test_r = None
    if build_r["returncode"] == 0:
        test_r = run(["./test_regbeam_cold_gpu"], src_dir, env, 240)

    report = {
        "stage": "stage0_regbeam_cold_gpu",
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
"""Remote Kaggle 2x Tesla T4 GPU runner for Wave 29 RegBeam-MITM-Cold-GPU Pilot-8:
  Step 0: Clean build (cuda/regbeam_cold_gpu + cpp/triwalk_v9) + ./test_regbeam_cold_gpu (must pass 100%).
  Step 1: Arm 1 (Cold Beam Raw) + Arm 2a (Post-Cold GPU Warm) across 2x T4 in parallel:
          GPU0: scored_0183, scored_0369, scored_0001, scored_0098
          GPU1: scored_0002, scored_0493, scored_0012, scored_0703
  Step 2: Arm 2b (Post-Cold triwalk_v9 --no-cold-island 90s/pz on 4 host CPU threads).
  Step 3: Monotone merge of arm1_cold.csv, arm2a_cold_gpuwarm.csv, arm2_cold_polished.csv + pilot8_summary.json.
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
    "scored_0001", "scored_0012",
    "scored_0002", "scored_0183", "scored_0369", "scored_0493",
]
GPU0_IDS = ["scored_0183", "scored_0369", "scored_0001", "scored_0098"]
GPU1_IDS = ["scored_0002", "scored_0493", "scored_0012", "scored_0703"]

COLD_SEC = 160
WARM_SEC = 60
WARM_ROUNDS = 4
BEAM_STATES = 8
BRANCH_PER_STATE = 3
REG_CAP = 45
PROBE_TARGETS = 7
BLOOM_MB = 6144
BEAM_WIDTH = 32768
EXPAND_WIDTH = 16384
RANGE_RADIUS = 128
ALPHA_SHARED = 0.45
TW9_SEC = 90


def run_cap(cmd: list[str], cwd: Path, env: dict, timeout: int = 300) -> dict:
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

    src_dir = work_root / "cuda" / "regbeam_cold_gpu"
    tw9_dir = work_root / "cpp" / "triwalk_v9"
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
    build_gpu = run_cap(["make", "all"], src_dir, env, 300)
    build_tw9 = run_cap(["make", "-j4", "triwalk_v9"], tw9_dir, env, 300)

    warn_lines = [
        ln for ln in (build_gpu["stderr"] + "\n" + build_gpu["stdout"]).splitlines()
        if "warning:" in ln.lower()
    ]
    print(f"=== BUILD regbeam_cold_gpu rc={build_gpu['returncode']} dt={build_gpu['elapsed_sec']}s warnings={len(warn_lines)} ===", flush=True)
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

    test_r = run_cap(["./test_regbeam_cold_gpu"], src_dir, env, 300)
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
    # Step 1: Arm 1 (Cold Beam Raw) + Arm 2a (Post-Cold GPU Warm) on 2x T4
    # =========================================================================
    bin_path = str(src_dir / "regbeam_cold_gpu")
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

    cmd_g0 = make_gpu_cmd(0, GPU0_IDS, 290101, arm1_0, arm2a_0, stats_0)
    cmd_g1 = make_gpu_cmd(1, GPU1_IDS, 290201, arm1_1, arm2a_1, stats_1)

    # Give each GPU process 2 OpenMP threads so 2x GPU processes share 4 host CPUs cleanly
    gpu_env = dict(env)
    gpu_env["OMP_NUM_THREADS"] = "2"

    print("=== Launching Step 1: Arm 1 Cold Beam + Arm 2a GPU Warm (4 on GPU0 + 4 on GPU1) ===", flush=True)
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
    # Step 2: Arm 2b — Post-Cold triwalk_v9 --no-cold-island (90s/pz, 4 threads)
    # =========================================================================
    tw9_bin = str(tw9_dir / "triwalk_v9")
    arm2b_raw_csv = out_dir / "arm2b_tw9_raw.csv"
    tw9_work = work_root / "tw9_arm2b_out"
    tw9_work.mkdir(parents=True, exist_ok=True)

    # Order hardest 60b first for OpenMP dynamic scheduling across 4 threads (2 waves x 90s = ~3 min wall)
    tw9_ids = ["scored_0183", "scored_0002", "scored_0493", "scored_0369",
               "scored_0001", "scored_0098", "scored_0012", "scored_0703"]

    cmd_tw9 = [
        tw9_bin,
        "--puzzles", str(puzzles_csv),
        "--init", str(out_dir / "arm2a_cold_gpuwarm.csv"),
        "--ids", ",".join(tw9_ids),
        "--seconds-per-puzzle", str(TW9_SEC),
        "--threads", "4",
        "--seed", "290501",
        "--soft-reg-cap", "52",
        "--no-17d",
        "--no-17e",
        "--no-move18",
        "--no-hub-insert",
        "--no-internal-lll",
        "--no-midtree-rr",
        "--no-cold-island",
        "--out-dir", str(tw9_work),
        "--out-csv", str(arm2b_raw_csv),
    ]
    tw9_env = dict(env)
    tw9_env["OMP_NUM_THREADS"] = "4"

    print("=== Launching Step 2: Arm 2b Post-Cold triwalk_v9 (--no-cold-island, 90s/pz, 4 threads) ===", flush=True)
    tw9_r = run_cap(cmd_tw9, work_root, tw9_env, timeout=TW9_SEC * 4 + 300)
    (out_dir / "arm2b_tw9.log").write_text(
        f"$ {' '.join(cmd_tw9)}\nrc={tw9_r['returncode']} dt={tw9_r['elapsed_sec']}s\n{tw9_r['stdout']}\n{tw9_r['stderr']}\n",
        encoding="utf-8",
    )
    print(f"=== Step 2 finished: rc={tw9_r['returncode']} wall={tw9_r['elapsed_sec']}s ===", flush=True)
    print(tw9_r["stdout"], flush=True)
    if tw9_r["stderr"]:
        print(tw9_r["stderr"][-3000:], flush=True)

    arm2b_raw = load_csv_map(arm2b_raw_csv)
    arm2_best = {}
    best_src = {}
    per_puzzle_lens = {}
    for pid in ORDERED_IDS:
        l1 = prog_len(arm1_map[pid])
        l2a = prog_len(arm2a_map[pid])
        cand = arm1_map[pid]
        src = "arm1_cold"
        if l2a <= prog_len(cand):
            cand = arm2a_map[pid]
            src = "arm2a_gpuwarm"
        l2b = None
        if pid in arm2b_raw:
            l2b = prog_len(arm2b_raw[pid])
            if l2b < prog_len(cand):
                cand = arm2b_raw[pid]
                src = "arm2b_tw9"
        arm2_best[pid] = cand
        best_src[pid] = src
        per_puzzle_lens[pid] = {
            "arm1_ops": l1,
            "arm2a_ops": l2a,
            "arm2b_raw_ops": l2b,
            "arm2_best_ops": prog_len(cand),
            "best_src": src,
        }

    write_csv(out_dir / "arm2_cold_polished.csv", ORDERED_IDS, arm2_best)

    gpu_puzzles = []
    for sp in (stats_0, stats_1):
        if sp.is_file():
            gpu_puzzles.extend(json.loads(sp.read_text(encoding="utf-8")).get("puzzles", []))

    summary = {
        "batch_id": "wave29_regbeam_cold_pilot8",
        "config": {
            "cold_sec": COLD_SEC,
            "warm_sec": WARM_SEC,
            "warm_rounds": WARM_ROUNDS,
            "beam_states": BEAM_STATES,
            "branch_per_state": BRANCH_PER_STATE,
            "reg_cap": REG_CAP,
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
            "wall_tw9_sec": tw9_r["elapsed_sec"],
            "wall_total_sec": round(time.perf_counter() - t_all, 2),
        },
        "rc": {"gpu0": rc_g0, "gpu1": rc_g1, "tw9": tw9_r["returncode"]},
        "per_puzzle_lens": per_puzzle_lens,
        "gpu_puzzles": gpu_puzzles,
    }
    (out_dir / "pilot8_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"=== WAVE 29 PILOT-8 COMPLETE in {summary['timings']['wall_total_sec']}s ===", flush=True)
    return 0 if (rc_g0 == 0 and rc_g1 == 0 and tw9_r["returncode"] == 0) else 1


if __name__ == "__main__":
    sys.exit(main())
'''


def stage_dataset(username: str) -> dict:
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    stage0_runner = RUN_DIR / "stage0_runner.py"
    pilot8_runner = RUN_DIR / "pilot8_runner.py"
    stage0_runner.write_text(STAGE0_RUNNER_SRC, encoding="utf-8")
    pilot8_runner.write_text(PILOT8_RUNNER_SRC, encoding="utf-8")

    staged = build_staged_dataset(
        slug=DATASET_SLUG,
        title=DATASET_TITLE,
        username=username,
        includes=[
            "cuda/regbeam_cold_gpu",
            "cpp/include/verifier.hpp",
            "cpp/scheduler/reg_sched.hpp",
            "cpp/triwalk_v9",
        ],
        extra_files=[
            (stage0_runner, "runners/stage0_runner.py"),
            (pilot8_runner, "runners/pilot8_runner.py"),
        ],
    )
    return staged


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
    # Load puzzles for starts/targets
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

    # Local strict verification via src.verifier on all 3 CSVs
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
            print(f"[VERIFIED] {fname}: valid={parsed.get('valid_puzzles')}/{parsed.get('total_puzzles')} total_ops={parsed.get('total_ops')} peak_max={parsed.get('max_peak_live_regs')}")

    # Detailed per-puzzle comparison using src.verifier Python API for exact peaks
    sys.path.insert(0, str(WORKSPACE_ROOT))
    from src.verifier import load_puzzles, verify_program

    pz_objs = load_puzzles(PUZZLES_CSV)
    rows_out = []
    winners = {}
    tot_head = tot_a1 = tot_a2a = tot_a2 = 0
    wins_a1 = wins_a2a = wins_a2 = 0
    ties_a2 = 0

    print("\n=== WAVE 29 PILOT-8 COMPARISON TABLE (vs 138,648 HEAD) ===")
    print(f"{'ID':<12} {'Bits':<4} {'Fam':<3} {'Head':>7} {'W23C':>5} {'Arm1':>9} {'Arm2a':>9} {'Arm2':>9} {'dHead':>6} {'Jac1':>6} {'Jac2':>6}")
    for pid in ORDERED_IDS:
        ref = HEAD_REF[pid]
        pz = pz_objs[pid]
        vr_h = verify_program(pz, head_map[pid])
        vr_1 = verify_program(pz, arm1_map[pid]) if pid in arm1_map else None
        vr_2a = verify_program(pz, arm2a_map[pid]) if pid in arm2a_map else None
        vr_2 = verify_program(pz, arm2_map[pid]) if pid in arm2_map else None

        non_t = set(puzzles[pid]["starts"]) | puzzles[pid]["targets"]
        vs_h = replay_value_set(puzzles[pid]["starts"], head_map[pid]) - non_t
        vs_1 = (replay_value_set(puzzles[pid]["starts"], arm1_map[pid]) - non_t) if pid in arm1_map else set()
        vs_2 = (replay_value_set(puzzles[pid]["starts"], arm2_map[pid]) - non_t) if pid in arm2_map else set()
        j1 = jaccard_dist(vs_h, vs_1)
        j2 = jaccard_dist(vs_h, vs_2)

        lh = vr_h.length
        l1 = vr_1.length if vr_1 else -1
        l2a = vr_2a.length if vr_2a else -1
        l2 = vr_2.length if vr_2 else -1
        d2 = l2 - lh if l2 > 0 else 9999

        tot_head += lh
        if l1 > 0:
            tot_a1 += l1
            if l1 < lh:
                wins_a1 += 1
        if l2a > 0:
            tot_a2a += l2a
            if l2a < lh:
                wins_a2a += 1
        if l2 > 0:
            tot_a2 += l2
            if l2 < lh:
                wins_a2 += 1
                winners[pid] = arm2_map[pid]
            elif l2 == lh:
                ties_a2 += 1

        w23_s = str(ref["w23_cold"]) if ref["w23_cold"] is not None else "-"
        s1 = f"{l1}(p{vr_1.peak_live_regs})" if vr_1 else "ERR"
        s2a = f"{l2a}(p{vr_2a.peak_live_regs})" if vr_2a else "ERR"
        s2 = f"{l2}(p{vr_2.peak_live_regs})" if vr_2 else "ERR"
        print(f"{pid:<12} {ref['bits']:<4} {ref['fam']:<3} {lh:>3}(p{vr_h.peak_live_regs:<2}) {w23_s:>5} {s1:>9} {s2a:>9} {s2:>9} {d2:>+6} {j1:>6.3f} {j2:>6.3f}")

        rows_out.append({
            "id": pid,
            "bits": ref["bits"],
            "family": ref["fam"],
            "head_ops": lh,
            "head_peak": vr_h.peak_live_regs,
            "w23_cold_ops": ref["w23_cold"],
            "arm1_ops": l1,
            "arm1_peak": vr_1.peak_live_regs if vr_1 else None,
            "arm1_valid": vr_1.valid if vr_1 else False,
            "arm2a_ops": l2a,
            "arm2a_peak": vr_2a.peak_live_regs if vr_2a else None,
            "arm2a_valid": vr_2a.valid if vr_2a else False,
            "arm2_ops": l2,
            "arm2_peak": vr_2.peak_live_regs if vr_2 else None,
            "arm2_valid": vr_2.valid if vr_2 else False,
            "delta_vs_head": d2,
            "jaccard_arm1_vs_head": round(j1, 4),
            "jaccard_arm2_vs_head": round(j2, 4),
        })

    print(f"TOTALS: Head={tot_head} | Arm1={tot_a1} (wins={wins_a1}/8) | Arm2a={tot_a2a} (wins={wins_a2a}/8) | Arm2={tot_a2} (wins={wins_a2}/8, ties={ties_a2}/8, delta={tot_a2 - tot_head:+d})")

    if winners:
        win_csv = RUN_DIR / "winners.csv"
        with win_csv.open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["id", "program"])
            for pid in ORDERED_IDS:
                if pid in winners:
                    w.writerow([pid, winners[pid]])
        print(f"[WINNERS] Wrote {len(winners)} strict wins to {win_csv}")

    analysis = {
        "tot_head": tot_head,
        "tot_arm1": tot_a1,
        "tot_arm2a": tot_a2a,
        "tot_arm2": tot_a2,
        "delta_arm2_vs_head": tot_a2 - tot_head,
        "wins_arm1": wins_a1,
        "wins_arm2a": wins_a2a,
        "wins_arm2": wins_a2,
        "ties_arm2": ties_a2,
        "rows": rows_out,
        "verifier_summaries": ver_results,
    }
    (RUN_DIR / "local_analysis.json").write_text(json.dumps(analysis, indent=2) + "\n", encoding="utf-8")
    return 0 if all_ok else 1
