#!/usr/bin/env python3
"""Offline wave30 regbeam v4 shmulmix12 recipe. See the RegBeam preparation report for prerequisites."""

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
DATASET_TITLE = "Santa 2026 Wave30 RegBeam v4 ShMulMix12"
BATCH_ID = "wave30_regbeam_v4_shmulmix12"

ORDERED_IDS: List[str] = [
    # 4 shared (46-64b)
    "scored_0517", "scored_0274", "scored_0714", "scored_0923",
    # 4 multiplicative (46-56b)
    "scored_0488", "scored_0528", "scored_0341", "scored_0205",
    # 2 mixed 46-54b
    "scored_0964", "scored_0293",
    # 2 mixed 36-45b
    "scored_0673", "scored_0935",
]

# Balanced 2xT4 split: 6 puzzles on GPU0 + 6 on GPU1 (2 shared + 2 mul + 1 mix46-54 + 1 mix36-45 each)
GPU0_IDS: List[str] = [
    "scored_0923", "scored_0517",
    "scored_0488", "scored_0341",
    "scored_0964", "scored_0673",
]
GPU1_IDS: List[str] = [
    "scored_0714", "scored_0274",
    "scored_0528", "scored_0205",
    "scored_0293", "scored_0935",
]

PUZZLE_META: Dict[str, Dict] = {
    # shared
    "scored_0517": {"slice": "shared", "family": "shared", "bits": 50, "vl_maxT": 1.158, "head": 146, "head_pk": 28},
    "scored_0274": {"slice": "shared", "family": "shared", "bits": 54, "vl_maxT": 3.144, "head": 143, "head_pk": 37},
    "scored_0714": {"slice": "shared", "family": "shared", "bits": 58, "vl_maxT": 2.143, "head": 143, "head_pk": 27},
    "scored_0923": {"slice": "shared", "family": "shared", "bits": 59, "vl_maxT": 1.106, "head": 138, "head_pk": 31},
    # multiplicative
    "scored_0488": {"slice": "multiplicative", "family": "multiplicative", "bits": 56, "vl_maxT": 3.624, "head": 144, "head_pk": 30},
    "scored_0528": {"slice": "multiplicative", "family": "multiplicative", "bits": 54, "vl_maxT": 2.426, "head": 144, "head_pk": 32},
    "scored_0341": {"slice": "multiplicative", "family": "multiplicative", "bits": 46, "vl_maxT": 1.085, "head": 136, "head_pk": 32},
    "scored_0205": {"slice": "multiplicative", "family": "multiplicative", "bits": 53, "vl_maxT": 2.360, "head": 133, "head_pk": 31},
    # mixed 46-54b
    "scored_0964": {"slice": "mixed_46_54b", "family": "mixed", "bits": 50, "vl_maxT": 3.909, "head": 212, "head_pk": 35},
    "scored_0293": {"slice": "mixed_46_54b", "family": "mixed", "bits": 50, "vl_maxT": 3.507, "head": 210, "head_pk": 42},
    # mixed 36-45b
    "scored_0673": {"slice": "mixed_36_45b", "family": "mixed", "bits": 45, "vl_maxT": 3.601, "head": 176, "head_pk": 37},
    "scored_0935": {"slice": "mixed_36_45b", "family": "mixed", "bits": 45, "vl_maxT": 1.400, "head": 172, "head_pk": 36},
}

RUN_DIR = WORKSPACE_ROOT / "runs" / BATCH_ID
HEAD_CSV = WORKSPACE_ROOT / "submissions" / "cleanroom_wave8_current.csv"
PUZZLES_CSV = WORKSPACE_ROOT / "data" / "puzzles.csv"

PILOT12_RUNNER_SRC = r'''#!/usr/bin/env python3
"""Remote Kaggle 2x Tesla T4 GPU runner for Wave 30 RegBeam-v4 12-Puzzle Cross-Family Pilot:
  Step 0: Clean build (cuda/regbeam_v4_gpu + cpp/triwalk_v9) — already unit-tested 4/4 in prior experiment.
  Step 1 (Pure Cold): Arm 1 (RegBeam-v4 Raw Cold, 120s/pz) + Arm 2a (GPU Warm + LargeDiv, 45s/pz, 4 rounds)
          across 2x T4 in parallel (6 puzzles GPU0 + 6 puzzles GPU1).
  Step 2 (Pure Cold): Arm 2b (triwalk_v9 --no-cold-island --soft-reg-cap 52, 60s/pz on 4 CPU threads).
  Step 3: Monotone merges + pilot12_summary.json.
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
    "scored_0517", "scored_0274", "scored_0714", "scored_0923",
    "scored_0488", "scored_0528", "scored_0341", "scored_0205",
    "scored_0964", "scored_0293", "scored_0673", "scored_0935",
]
GPU0_IDS = [
    "scored_0923", "scored_0517",
    "scored_0488", "scored_0341",
    "scored_0964", "scored_0673",
]
GPU1_IDS = [
    "scored_0714", "scored_0274",
    "scored_0528", "scored_0205",
    "scored_0293", "scored_0935",
]

COLD_SEC = 120
WARM_SEC = 45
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
TW9_SEC = 60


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
    puzzles_csv = find_puzzles_csv(os.environ.get("SANTA_PUZZLES_CSV"))
    env = dict(os.environ)

    # =========================================================================
    # Step 0: Environment info + Clean Build (regbeam_v4_gpu + triwalk_v9)
    # =========================================================================
    smi = run_cap(["nvidia-smi", "--query-gpu=index,name,memory.total,memory.free", "--format=csv"], src_dir, env, 30)
    nvcc_v = run_cap(["nvcc", "--version"], src_dir, env, 30)
    nproc_r = run_cap(["nproc"], src_dir, env, 15)
    print("=== NVIDIA-SMI ===\n" + smi["stdout"].strip(), flush=True)
    print("=== NVCC ===\n" + nvcc_v["stdout"].strip(), flush=True)
    print("=== NPROC === " + nproc_r["stdout"].strip(), flush=True)

    run_cap(["make", "clean"], src_dir, env, 30)
    t_b0 = time.perf_counter()
    build_gpu = run_cap(["make", "-j4", "regbeam_v4_gpu"], src_dir, env, 360)
    build_tw9 = run_cap(["make", "-j4", "triwalk_v9"], tw9_dir, env, 360)
    wall_build = round(time.perf_counter() - t_b0, 2)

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

    build_report = {
        "nvidia_smi": smi["stdout"].strip(),
        "nvcc_version": nvcc_v["stdout"].strip(),
        "nproc": nproc_r["stdout"].strip(),
        "build_gpu_rc": build_gpu["returncode"],
        "build_gpu_sec": build_gpu["elapsed_sec"],
        "build_gpu_warnings": len(warn_lines),
        "warning_lines": warn_lines[:50],
        "build_tw9_rc": build_tw9["returncode"],
        "build_tw9_sec": build_tw9["elapsed_sec"],
        "wall_build_sec": wall_build,
    }
    if build_gpu["returncode"] != 0 or build_tw9["returncode"] != 0:
        build_report["build_gpu_stderr"] = build_gpu["stderr"][-8000:]
        build_report["build_tw9_stderr"] = build_tw9["stderr"][-4000:]
        (out_dir / "build_report.json").write_text(json.dumps(build_report, indent=2) + "\n", encoding="utf-8")
        print("[FATAL] Compilation failed!", flush=True)
        return 1

    # =========================================================================
    # Step 1 (PURE COLD): Arm 1 (RegBeam-v4 Cold 120s/pz) + Arm 2a (GPU Warm 45s/pz, 4 rounds)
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

    cmd_g0 = make_gpu_cmd(0, GPU0_IDS, 303101, arm1_0, arm2a_0, stats_0)
    cmd_g1 = make_gpu_cmd(1, GPU1_IDS, 303201, arm1_1, arm2a_1, stats_1)

    gpu_env = dict(env)
    gpu_env["OMP_NUM_THREADS"] = "2"

    print("=== Launching Step 1: Arm 1 Cold (120s/pz) + Arm 2a GPU Warm (45s/pz, 4r) [6 GPU0 + 6 GPU1] ===", flush=True)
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
        print(f"[FATAL] Step 1 failed or incomplete: rc0={rc_g0} rc1={rc_g1} solved={len(arm2a_map)}/12", flush=True)
        return 1

    # =========================================================================
    # Step 2 (PURE COLD): Arm 2b — Post-Cold triwalk_v9 (--no-cold-island --soft-reg-cap 52, 60s/pz, 4 threads)
    #   4 threads run 4 puzzles concurrently => 12/4 = 3 waves x 60s = ~180s wall!
    # =========================================================================
    tw9_bin = str(tw9_dir / "triwalk_v9")
    arm2b_raw_csv = out_dir / "arm2b_tw9_raw.csv"
    tw9_arm2b_work = work_root / "tw9_arm2b_out"
    tw9_arm2b_work.mkdir(parents=True, exist_ok=True)

    tw9_ids = [
        "scored_0964", "scored_0293", "scored_0673", "scored_0935",
        "scored_0923", "scored_0714", "scored_0488", "scored_0528",
        "scored_0274", "scored_0517", "scored_0205", "scored_0341",
    ]

    cmd_tw9_2b = [
        tw9_bin,
        "--puzzles", str(puzzles_csv),
        "--init", str(out_dir / "arm2a_cold_gpuwarm.csv"),
        "--ids", ",".join(tw9_ids),
        "--seconds-per-puzzle", str(TW9_SEC),
        "--threads", "4",
        "--seed", "303501",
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

    print("=== Launching Step 2: Arm 2b Post-Cold triwalk_v9 (--no-cold-island --soft-reg-cap 52, 60s/pz, 4 threads) ===", flush=True)
    tw9_2b_r = run_cap(cmd_tw9_2b, work_root, tw9_env, timeout=TW9_SEC * 6 + 300)
    (out_dir / "arm2b_tw9.log").write_text(
        f"$ {' '.join(cmd_tw9_2b)}\nrc={tw9_2b_r['returncode']} dt={tw9_2b_r['elapsed_sec']}s\n{tw9_2b_r['stdout']}\n{tw9_2b_r['stderr']}\n",
        encoding="utf-8",
    )
    print(f"=== Step 2 finished: rc={tw9_2b_r['returncode']} wall={tw9_2b_r['elapsed_sec']}s ===", flush=True)
    print(tw9_2b_r["stdout"], flush=True)

    arm2b_raw = load_csv_map(arm2b_raw_csv)
    arm2_best = {}
    per_puzzle_lens = {}
    for pid in ORDERED_IDS:
        l1 = prog_len(arm1_map[pid])
        l2a = prog_len(arm2a_map[pid])
        cand = arm1_map[pid]
        if l2a <= l1:
            cand = arm2a_map[pid]
        l2b_raw = None
        if pid in arm2b_raw:
            l2b_raw = prog_len(arm2b_raw[pid])
            if l2b_raw < prog_len(cand):
                cand = arm2b_raw[pid]
        arm2_best[pid] = cand
        per_puzzle_lens[pid] = {
            "arm1_ops": l1,
            "arm2a_ops": l2a,
            "arm2b_raw_ops": l2b_raw,
            "arm2_ops": prog_len(cand),
        }
    write_csv(out_dir / "arm2_cold_polished.csv", ORDERED_IDS, arm2_best)

    gpu_puzzles = []
    for sp in (stats_0, stats_1):
        if sp.is_file():
            gpu_puzzles.extend(json.loads(sp.read_text(encoding="utf-8")).get("puzzles", []))

    summary = {
        "batch_id": "wave30_regbeam_v4_shmulmix12",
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
            "tw9_threads": 4,
            "tw9_soft_reg_cap": 52,
        },
        "build": build_report,
        "timings": {
            "wall_build_sec": wall_build,
            "wall_gpu_sec": wall_gpu,
            "wall_arm2b_tw9_sec": tw9_2b_r["elapsed_sec"],
            "wall_total_sec": round(time.perf_counter() - t_all, 2),
        },
        "rc": {"gpu0": rc_g0, "gpu1": rc_g1, "tw9_2b": tw9_2b_r["returncode"]},
        "per_puzzle_lens": per_puzzle_lens,
        "gpu_puzzles": gpu_puzzles,
    }
    (out_dir / "pilot12_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"=== WAVE 30 REGBEAM-V4 SHMULMIX12 COMPLETE in {summary['timings']['wall_total_sec']}s ===", flush=True)
    return 0 if (rc_g0 == 0 and rc_g1 == 0 and tw9_2b_r["returncode"] == 0) else 1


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
    pilot12_runner = RUN_DIR / "pilot12_runner.py"
    pilot12_runner.write_text(PILOT12_RUNNER_SRC, encoding="utf-8")

    # Pure cold isolation: NO head CSV is included in the dataset!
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
            (pilot12_runner, "runners/pilot12_runner.py"),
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

    summary_path = RUN_DIR / "pilot12_summary.json"
    gpu_stats_by_id: Dict[str, Dict] = {}
    if summary_path.is_file():
        summ = json.loads(summary_path.read_text(encoding="utf-8"))
        for g in summ.get("gpu_puzzles", []):
            gpu_stats_by_id[g["id"]] = g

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

    sys.path.insert(0, str(WORKSPACE_ROOT))
    from src.verifier import load_puzzles, verify_program

    pz_objs = load_puzzles(PUZZLES_CSV)
    rows_out = []
    winners = {}
    tot_head = tot_a1 = tot_a2a = tot_a2 = 0
    wins_a1 = wins_a2a = wins_a2 = 0
    ties_a2 = 0
    ops_saved_total = 0

    print("\n=== WAVE 30 REGBEAM-V4 SHMULMIX12 COMPARISON (vs 138,605 HEAD) ===")
    print(f"{'ID':<12} {'Slice':<14} {'Bits':>4} {'r':>5} {'Head':>8} {'Arm1':>9} {'Arm2a':>9} {'Arm2':>9} {'dA2':>5} {'Jac2':>5} {'LDiv2(t)':>9} {'Mode'}")
    for pid in ORDERED_IDS:
        meta = PUZZLE_META[pid]
        pz = pz_objs[pid]
        vr_h = verify_program(pz, head_map[pid])
        vr_1 = verify_program(pz, arm1_map[pid]) if pid in arm1_map else None
        vr_2a = verify_program(pz, arm2a_map[pid]) if pid in arm2a_map else None
        vr_2 = verify_program(pz, arm2_map[pid]) if pid in arm2_map else None

        non_t = set(puzzles[pid]["starts"]) | puzzles[pid]["targets"]
        vs_h, dh_tot, dh_big, dh_tbig = replay_value_set_and_divs(puzzles[pid]["starts"], puzzles[pid]["targets"], head_map[pid])
        vs_h -= non_t
        vs_1, d1_tot, d1_big, d1_tbig = replay_value_set_and_divs(puzzles[pid]["starts"], puzzles[pid]["targets"], arm1_map[pid]) if pid in arm1_map else (set(), 0, 0, 0)
        vs_1 -= non_t
        vs_2a, d2a_tot, d2a_big, d2a_tbig = replay_value_set_and_divs(puzzles[pid]["starts"], puzzles[pid]["targets"], arm2a_map[pid]) if pid in arm2a_map else (set(), 0, 0, 0)
        vs_2a -= non_t
        vs_2, d2_tot, d2_big, d2_tbig = replay_value_set_and_divs(puzzles[pid]["starts"], puzzles[pid]["targets"], arm2_map[pid]) if pid in arm2_map else (set(), 0, 0, 0)
        vs_2 -= non_t

        j1 = jaccard_dist(vs_h, vs_1)
        j2 = jaccard_dist(vs_h, vs_2)

        lh = vr_h.length
        l1 = vr_1.length if vr_1 else -1
        l2a = vr_2a.length if vr_2a else -1
        l2 = vr_2.length if vr_2 else -1
        d1 = l1 - lh if l1 > 0 else 9999
        d2a = l2a - lh if l2a > 0 else 9999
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
                ops_saved_total += (lh - l2)
                winners[pid] = arm2_map[pid]
            elif l2 == lh:
                ties_a2 += 1

        gs = gpu_stats_by_id.get(pid, {})
        eng = gs.get("engine", {})
        mode = gs.get("winning_pass_kind", "?")

        s1 = f"{l1}(p{vr_1.peak_live_regs})" if vr_1 else "ERR"
        s2a = f"{l2a}(p{vr_2a.peak_live_regs})" if vr_2a else "ERR"
        s2 = f"{l2}(p{vr_2.peak_live_regs})" if vr_2 else "ERR"
        print(
            f"{pid:<12} {meta['slice']:<14} {meta['bits']:>3}b {meta['vl_maxT']:>5.2f} "
            f"{lh:>3}(p{vr_h.peak_live_regs:<2}) {s1:>9} {s2a:>9} {s2:>9} {d2:>+5} {j2:>5.2f} "
            f"{d2_big:>2}/{d2_tot:<2}({d2_tbig}) {mode}"
        )

        rows_out.append({
            "id": pid,
            "slice": meta["slice"],
            "family": meta["family"],
            "bits": meta["bits"],
            "vl_maxT": meta["vl_maxT"],
            "head_ops": lh,
            "head_peak": vr_h.peak_live_regs,
            "arm1_ops": l1,
            "arm1_peak": vr_1.peak_live_regs if vr_1 else None,
            "arm2a_ops": l2a,
            "arm2a_peak": vr_2a.peak_live_regs if vr_2a else None,
            "arm2_ops": l2,
            "arm2_peak": vr_2.peak_live_regs if vr_2 else None,
            "delta_arm1_vs_head": d1,
            "delta_arm2a_vs_head": d2a,
            "delta_arm2_vs_head": d2,
            "ops_saved": max(0, lh - l2) if l2 > 0 else 0,
            "jaccard_arm1_vs_head": round(j1, 4),
            "jaccard_arm2_vs_head": round(j2, 4),
            "divs_head": {"total": dh_tot, "d_gt_10": dh_big, "target_d_gt_10": dh_tbig},
            "divs_arm1": {"total": d1_tot, "d_gt_10": d1_big, "target_d_gt_10": d1_tbig},
            "divs_arm2a": {"total": d2a_tot, "d_gt_10": d2a_big, "target_d_gt_10": d2a_tbig},
            "divs_arm2": {"total": d2_tot, "d_gt_10": d2_big, "target_d_gt_10": d2_tbig},
            "winning_pass_kind": mode,
            "lrm_fallback_used": gs.get("lrm_fallback_used"),
            "remat_attempts": gs.get("remat_attempts"),
            "remat_successes": gs.get("remat_successes"),
            "remat_ops_used_best": gs.get("remat_ops_used_best"),
            "beam_largediv_d10_hits": eng.get("beam_largediv_d10_hits"),
            "stream_largediv_d10_hits": eng.get("stream_largediv_d10_hits"),
            "batch_largediv_d10_hits": eng.get("batch_largediv_d10_hits"),
            "arm1_elapsed_sec": gs.get("arm1_elapsed_sec"),
            "arm2a_elapsed_sec": gs.get("arm2a_elapsed_sec"),
        })

    # Per-slice breakdown
    slice_order = ["shared", "multiplicative", "mixed_46_54b", "mixed_36_45b"]
    slice_stats = {}
    print("\n=== PER-SLICE SUMMARY ===")
    for sl in slice_order:
        sr = [x for x in rows_out if x["slice"] == sl]
        sh = sum(x["head_ops"] for x in sr)
        sa1 = sum(x["arm1_ops"] for x in sr)
        sa2a = sum(x["arm2a_ops"] for x in sr)
        sa2 = sum(x["arm2_ops"] for x in sr)
        w1 = sum(1 for x in sr if x["delta_arm1_vs_head"] < 0)
        w2a = sum(1 for x in sr if x["delta_arm2a_vs_head"] < 0)
        w2 = sum(1 for x in sr if x["delta_arm2_vs_head"] < 0)
        t2 = sum(1 for x in sr if x["delta_arm2_vs_head"] == 0)
        saved = sum(x["ops_saved"] for x in sr)
        mean_j2 = sum(x["jaccard_arm2_vs_head"] for x in sr) / len(sr)
        slice_stats[sl] = {
            "count": len(sr),
            "head_ops": sh,
            "arm1_ops": sa1,
            "arm2a_ops": sa2a,
            "arm2_ops": sa2,
            "delta_arm2_vs_head": sa2 - sh,
            "wins_arm1": w1,
            "wins_arm2a": w2a,
            "wins_arm2": w2,
            "ties_arm2": t2,
            "strict_ops_saved": saved,
            "mean_jaccard_arm2": round(mean_j2, 4),
        }
        print(
            f"{sl:<16} n={len(sr)} Head={sh:>4} Arm1={sa1:>4}(w={w1}) Arm2a={sa2a:>4}(w={w2a}) "
            f"Arm2={sa2:>4}(w={w2}, t={t2}, d={sa2-sh:+d}, saved=-{saved}) Jac2={mean_j2:.3f}"
        )

    print(
        f"\nTOTALS (12p): Head={tot_head} | Arm1={tot_a1} (wins={wins_a1}/12) | Arm2a={tot_a2a} (wins={wins_a2a}/12) "
        f"| Arm2={tot_a2} (wins={wins_a2}/12, ties={ties_a2}/12, d={tot_a2 - tot_head:+d}, strict_saved=-{ops_saved_total})"
    )

    win_csv = RUN_DIR / "winners_v4_shmulmix12.csv"
    with win_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "program"])
        for pid in ORDERED_IDS:
            if pid in winners:
                w.writerow([pid, winners[pid]])
    print(f"[WINNERS] Wrote {len(winners)} strict wins (-{ops_saved_total} ops) to {win_csv}")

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
            print(f"[FAIL] winners_v4_shmulmix12.csv verifier failed!\n{cp_w.stdout}\n{cp_w.stderr}")
            all_ok = False
        else:
            pw = json.loads(cp_w.stdout)
            ver_results["winners"] = pw
            print(f"[VERIFIED] winners_v4_shmulmix12.csv: valid={pw.get('valid_puzzles')}/{pw.get('total_puzzles')} total_ops={pw.get('total_ops')} peak_max={pw.get('max_peak_live_regs')}")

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
        "strict_winners_count": len(winners),
        "strict_ops_saved": ops_saved_total,
        "slices": slice_stats,
        "rows": rows_out,
        "verifier_summaries": ver_results,
    }
    (RUN_DIR / "local_analysis.json").write_text(json.dumps(analysis, indent=2) + "\n", encoding="utf-8")
    return 0 if all_ok else 1


def sync_pulled_files(out_sub: Path) -> None:
    for name in (
        "arm1_cold.csv", "arm2a_cold_gpuwarm.csv", "arm2_cold_polished.csv",
        "pilot12_summary.json", "build_report.json",
        "regbeam_gpu0.log", "regbeam_gpu1.log", "arm2b_tw9.log",
        "stats_gpu0.json", "stats_gpu1.json",
    ):
        src = out_sub / name
        if src.is_file():
            (RUN_DIR / name).write_bytes(src.read_bytes())
