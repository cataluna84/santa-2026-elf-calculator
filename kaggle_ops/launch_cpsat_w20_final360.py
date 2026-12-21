#!/usr/bin/env python3
"""Prepare Wave 20 Exact OR-Tools CP-SAT Multi-Lineage & Bridge-Node DAG Recombination
Pass-3 (TASK-103) across 360 puzzles:
  - Tier 1 (Final 280 Unseen Scored Puzzles — completing 100.0% of all 1,000 scored puzzles!):
      ALL scored puzzles NOT in TASK-95 (360) AND NOT in TASK-99 (360):
      142 independent, 53 shared, 69 multiplicative, 16 tiny = 280 exact.
  - Tier 2 (80 Newly Evolved Wave-20 Puzzles, 0 overlap with Tier 1):
      Deduplicated union of puzzles evolved (improved ops OR lower peak, plus raw new basins
      and Wave-20 head-evolved shared/mixed/mult) across TASK-101/100/98/96, prioritized by
      shared/mixed/mult first then independent, capped to bring total cohort to 360 exact.
Stage 24 verified Wave 15-20 lineage CSVs + offline cp313 ortools wheels into a strictly
PRIVATE Kaggle dataset (cataluna84/santa-2026-cpsat-w20-final360), and launch EXACTLY 3
strictly PRIVATE existing idle Kaggle 4-core CPU worker slots:
  - Shard 00: cataluna84/santa-2026-cpsat-w20-360-s00
  - Shard 01: cataluna84/santa-2026-cpu-worker-03
  - Shard 02: cataluna84/santa-2026-cpu-worker-04
(0.000h GPU quota; 2 + 3 = 5 exact Kaggle CPU cap alongside TASK-102 on -01/-02)."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from kaggle_ops.common import (
    COMPETITION_SLUG,
    DEFAULT_GENERATED_DIR,
    DEFAULT_OUTPUTS_DIR,
    WORKSPACE_ROOT,
    enforce_private_kernel_metadata,
    get_quota_summary,
    get_username,
    slugify_title_from_slug,
    verify_kernel_private_on_server,
)
from kaggle_ops.package_dataset import build_staged_dataset, push_private_dataset
from kaggle_ops.worker_template import render_worker_script
from src.verifier import Puzzle, load_puzzles, verify_program

csv.field_size_limit(16 * 1024 * 1024)

DATASET_SLUG = "santa-2026-cpsat-w20-final360"
DATASET_TITLE = "Santa 2026 CP-SAT Wave 20 Final 360"
BATCH_ID = "cpsat_w20_final360"
NUM_SHARDS = 3  # HARD GUARDRAIL: exactly 3 shards (TASK-102 uses -01/-02; 2 + 3 = 5 cap)
BASE_SEED = 21030

# HARD GUARDRAIL: reuse ONLY these 3 existing idle private CPU worker slots
WORKER_SLUGS = [
    "santa-2026-cpsat-w20-360-s00",
    "santa-2026-cpu-worker-03",
    "santa-2026-cpu-worker-04",
]

CPSAT_TIME_LIMIT_SEC = 24
CPSAT_MAX_BRIDGES = 80
CPSAT_MAX_LINEAGES = 12
CPSAT_JOBS = 1
CPSAT_WORKERS = 4
DIVERSITY_LEN_SLACK = 12
TARGET_TOTAL_PUZZLES = 360

RUN_DIR = WORKSPACE_ROOT / "runs/kaggle_cpsat_w20_final360"
TASK95_SHARDS_FILE = WORKSPACE_ROOT / "runs/kaggle_cpsat_w20_360/w20_360_shards.json"
TASK99_SHARDS_FILE = WORKSPACE_ROOT / "runs/kaggle_cpsat_w20_unseen360/w20_unseen360_shards.json"
SNAP_DIR = WORKSPACE_ROOT / "kaggle_ops/staging/cpsat_w20_final360_snapshot"
WHEELS_SRC_DIR = WORKSPACE_ROOT / "kaggle_ops/staging/ortools_cp313_wheels"
WARMSTART_SRC = WORKSPACE_ROOT / "submissions/cleanroom_wave8_current.csv"
INIT_SNAPSHOT_PATH = RUN_DIR / "init_139129.csv"
SHARDS_FILE = RUN_DIR / "w20_final360_shards.json"
MANIFEST_PATH = RUN_DIR / "batch_manifest.json"

# 23 curated pool CSVs + init_139129.csv = 24 verified lineage CSVs covering Waves 15-20.
POOL_SPECS: List[Tuple[str, List[Path]]] = [
    (
        "pool_01_t94_bm5_evo52_and_t87_v9_sm_p3.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_bm5_lean_t92_evo52/bm5_lean_t92_evo52_best.csv",
            WORKSPACE_ROOT / "runs/kaggle_v9_sm_top260_p3/v9_sm_top260_p3_raw.csv",
            WORKSPACE_ROOT / "runs/kaggle_v9_sm_top260_p3/v9_sm_top260_p3_best.csv",
        ],
    ),
    (
        "pool_02_t92_v9_dec230.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_v9_decoupled230/v9_decoupled230_raw.csv",
            WORKSPACE_ROOT / "runs/kaggle_v9_decoupled230/v9_decoupled230_best.csv",
        ],
    ),
    (
        "pool_03_t91_bm5_40_45b_and_t85_v9_sm_rem.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_bm5_lean_40_45b_evo/bm5_lean_40_45b_evo_best.csv",
            WORKSPACE_ROOT / "runs/kaggle_v9_sm_rem300/v9_sm_rem300_raw.csv",
            WORKSPACE_ROOT / "runs/kaggle_v9_sm_rem300/v9_sm_rem300_best.csv",
        ],
    ),
    (
        "pool_04_t90_bm5_p2_140_and_t79_v9_sm510.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_bm5_lean_p2_140/bm5_lean_p2_140_best.csv",
            WORKSPACE_ROOT / "runs/kaggle_v9_sm510/v9_sm510_raw.csv",
            WORKSPACE_ROOT / "runs/kaggle_v9_sm510/v9_sm510_best.csv",
        ],
    ),
    (
        "pool_05_t89_v9_casc240.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_v9_cascade240/v9_cascade240_raw.csv",
            WORKSPACE_ROOT / "runs/kaggle_v9_cascade240/v9_cascade240_best.csv",
        ],
    ),
    (
        "pool_06_t88_bm5_46_55b_and_struct_v4.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_bm5_lean_46_55b/bm5_lean_46_55b_best.csv",
            WORKSPACE_ROOT / "runs/struct_v4/sm510_v4_best.csv",
        ],
    ),
    (
        "pool_07_t86_bm5_56_60b_and_cpsat_w9_sm.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_bm5_lean_56_60b/bm5_lean_56_60b_best.csv",
            WORKSPACE_ROOT / "runs/cpsat_wave9/sm510_cpsat_best.csv",
        ],
    ),
    (
        "pool_08_t84_bm5_pilot30_and_tw6_sm510.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_bm_v5_pilot30/bm_v5_pilot30_best.csv",
            WORKSPACE_ROOT / "runs/kaggle_triwalk_v6_sm510/sm510_tw6_raw.csv",
            WORKSPACE_ROOT / "runs/kaggle_triwalk_v6_sm510/sm510_tw6_best.csv",
        ],
    ),
    (
        "pool_09_t83_v9_mix56_sm227.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_v9_mix56_sm227/v9_mix56_sm227_raw.csv",
            WORKSPACE_ROOT / "runs/kaggle_v9_mix56_sm227/v9_mix56_sm227_best.csv",
        ],
    ),
    (
        "pool_10_t82_t80_cold_basin_best.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_cold_basin_scale50/cold_basin_scale50_best.csv",
            WORKSPACE_ROOT / "runs/kaggle_cold_basin_v2_bm4_v9_pilot20/cold_basin_pilot20_best.csv",
        ],
    ),
    (
        "pool_11_t82_t80_cold_basin_elites_c0.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_cold_basin_scale50/pulled/shard_00/shard_00_c0_star.csv",
            WORKSPACE_ROOT / "runs/kaggle_cold_basin_scale50/pulled/shard_01/shard_01_c0_star.csv",
            WORKSPACE_ROOT / "runs/kaggle_cold_basin_v2_bm4_v9_pilot20/pulled/shard_00/pilot20_c0_star.csv",
        ],
    ),
    (
        "pool_12_t82_t80_cold_basin_elites_c1.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_cold_basin_scale50/pulled/shard_00/shard_00_c1_star.csv",
            WORKSPACE_ROOT / "runs/kaggle_cold_basin_scale50/pulled/shard_01/shard_01_c1_star.csv",
            WORKSPACE_ROOT / "runs/kaggle_cold_basin_v2_bm4_v9_pilot20/pulled/shard_00/pilot20_c1_star.csv",
            WORKSPACE_ROOT / "runs/kaggle_cold_basin_scale50/pulled/shard_00/shard_00_best_cold.csv",
            WORKSPACE_ROOT / "runs/kaggle_cold_basin_scale50/pulled/shard_01/shard_01_best_cold.csv",
            WORKSPACE_ROOT / "runs/kaggle_cold_basin_v2_bm4_v9_pilot20/pulled/shard_00/pilot20_best_cold.csv",
        ],
    ),
    (
        "pool_13_t81_v9_indmix.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_v9_indmix_le55b/v9_indmix_le55b_raw.csv",
            WORKSPACE_ROOT / "runs/kaggle_v9_indmix_le55b/v9_indmix_le55b_best.csv",
            WORKSPACE_ROOT / "runs/kaggle_v9_indmix474/v9_indmix474_raw.csv",
            WORKSPACE_ROOT / "runs/kaggle_v9_indmix474/v9_indmix474_best.csv",
        ],
    ),
    (
        "pool_14_bm4_lean.csv",
        [
            WORKSPACE_ROOT / "runs/bm4_v9_flywheel_pk46/bm4_v9_flywheel_pk46_bm4_lean.csv",
            WORKSPACE_ROOT / "runs/bm_v4_lean_40_45b/bm_v4_lean_40_45b_bm4_lean.csv",
            WORKSPACE_ROOT / "runs/bm_v4_lean_unseen46_60b/bm_v4_lean_unseen46_60b_bm4_lean.csv",
            WORKSPACE_ROOT / "runs/bm_v4_lean_pk46/bm_v4_lean_pk46_bm4_lean.csv",
        ],
    ),
    (
        "pool_15_tw8.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_tw8_indmix428/tw8_indmix428_best.csv",
            WORKSPACE_ROOT / "runs/kaggle_tw8_sm510/tw8_sm510_raw.csv",
            WORKSPACE_ROOT / "runs/kaggle_tw8_sm510/tw8_sm510_best.csv",
        ],
    ),
    (
        "pool_16_tw7_im474_and_bmitm3_sm510.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_tw7_indmix474/tw7_indmix474_best.csv",
            WORKSPACE_ROOT / "runs/bilinear_mitm_v3/sm510/sm510_bmitm_v3_15s_best.csv",
        ],
    ),
    (
        "pool_17_struct_v5_best.csv",
        [WORKSPACE_ROOT / "runs/struct_v5/smm742_v5_best.csv"],
    ),
    (
        "pool_18_struct_v5_cold.csv",
        [WORKSPACE_ROOT / "runs/struct_v5/smm742_v5_cold.csv"],
    ),
    (
        "pool_19_tw5_1000.csv",
        [WORKSPACE_ROOT / "runs/kaggle_triwalk_v5/scored1000_tw5_60s_best.csv"],
    ),
    (
        "pool_20_t96_v9_bm5_decoupled96.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_v9_bm5_decoupled96/v9_bm5_decoupled96_best.csv",
            WORKSPACE_ROOT / "runs/kaggle_v9_bm5_decoupled96/v9_bm5_decoupled96_raw.csv",
        ],
    ),
    (
        "pool_21_t95_t99_cpsat_and_heads.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_cpsat_w20_unseen360/cpsat_w20_unseen360_best.csv",
            WORKSPACE_ROOT / "runs/kaggle_cpsat_w20_360/cpsat_w20_360_best.csv",
            WORKSPACE_ROOT / "runs/kaggle_cpsat_w20_unseen360/init_139145.csv",
            WORKSPACE_ROOT / "runs/kaggle_cpsat_w20_360/init_139167.csv",
        ],
    ),
    (
        "pool_22_t101_t100_t98_w20_evolved_best.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_v9_t99_t98_cascade/v9_t99_t98_cascade_best.csv",
            WORKSPACE_ROOT / "runs/kaggle_d3_warm_collapse40/d3_warm_collapse40_best.csv",
            WORKSPACE_ROOT / "runs/kaggle_v9_cpsat_t96_cascade/v9_cpsat_t96_cascade_best.csv",
        ],
    ),
    (
        "pool_23_t99_t95_crossed_and_w20_raw.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_cpsat_w20_unseen360/cpsat_w20_unseen360_crossed_pool.csv",
            WORKSPACE_ROOT / "runs/kaggle_cpsat_w20_360/cpsat_w20_360_crossed_pool.csv",
            WORKSPACE_ROOT / "runs/kaggle_v9_t99_t98_cascade/v9_t99_t98_cascade_raw.csv",
            WORKSPACE_ROOT / "runs/kaggle_v9_cpsat_t96_cascade/v9_cpsat_t96_cascade_raw.csv",
        ],
    ),
]

EVOLVED_TASK_SOURCES = [
    (
        "TASK-101",
        WORKSPACE_ROOT / "runs/kaggle_v9_t99_t98_cascade/init_139138.csv",
        WORKSPACE_ROOT / "runs/kaggle_v9_t99_t98_cascade/v9_t99_t98_cascade_best.csv",
        WORKSPACE_ROOT / "runs/kaggle_v9_t99_t98_cascade/v9_t99_t98_cascade_raw.csv",
    ),
    (
        "TASK-100",
        WORKSPACE_ROOT / "runs/kaggle_d3_warm_collapse40/init_frozen_40.csv",
        WORKSPACE_ROOT / "runs/kaggle_d3_warm_collapse40/d3_warm_collapse40_best.csv",
        None,
    ),
    (
        "TASK-98",
        WORKSPACE_ROOT / "runs/kaggle_v9_cpsat_t96_cascade/init_139145.csv",
        WORKSPACE_ROOT / "runs/kaggle_v9_cpsat_t96_cascade/v9_cpsat_t96_cascade_best.csv",
        WORKSPACE_ROOT / "runs/kaggle_v9_cpsat_t96_cascade/v9_cpsat_t96_cascade_raw.csv",
    ),
    (
        "TASK-96",
        WORKSPACE_ROOT / "runs/kaggle_v9_bm5_decoupled96/init_139165.csv",
        WORKSPACE_ROOT / "runs/kaggle_v9_bm5_decoupled96/v9_bm5_decoupled96_best.csv",
        WORKSPACE_ROOT / "runs/kaggle_v9_bm5_decoupled96/v9_bm5_decoupled96_raw.csv",
    ),
]

RUNNER_SRC = r'''#!/usr/bin/env python3
"""Remote Kaggle 4-core CPU worker for Wave 20 Exact OR-Tools CP-SAT Multi-Lineage
& Bridge-Node DAG Recombination Pass-3 (TASK-103, final 280 unseen + 80 evolved = 360 puzzles):
  Stage 0: Install bundled offline cp313 OR-Tools wheels (--no-index --find-links) into /tmp/pydeps,
           verify ortools imports cleanly, and verify reg_sched_cli exists.
  Stage 1: Run src.cpsat_recomb with OR-Tools 4-worker portfolio:
           --bridges --max-bridges 80 --max-lineages 12 --time-limit 24 --workers 4 --jobs 1.
  Stage 2: Harvest verified outputs from CSV + checkpoint JSONL and write shard_XX_cpsat.csv,
           shard_XX_cpsat_report.json, and shard_XX_stats.json to /kaggle/working/.
"""

from __future__ import annotations

import csv
import json
import os
import shutil
import signal
import stat
import subprocess
import sys
import time
import zipfile
from pathlib import Path

csv.field_size_limit(16 * 1024 * 1024)


def load_csv_map(csv_path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    if not csv_path.is_file():
        return out
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        r = csv.reader(f)
        hdr = next(r, None)
        if not hdr:
            return out
        for row in r:
            if len(row) >= 2 and row[0].strip():
                out[row[0].strip()] = row[1].strip()
    return out


def program_len(prog_json_str: str | None) -> int:
    if not prog_json_str:
        return 10**9
    try:
        arr = json.loads(prog_json_str)
        if isinstance(arr, list):
            return len(arr)
    except Exception:
        pass
    return 10**9


def unpack_wheels_fallback(wheels_dir: Path, target_dir: Path) -> dict:
    t0 = time.perf_counter()
    if target_dir.exists():
        shutil.rmtree(target_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    wheels = sorted(wheels_dir.glob("*.whl")) if wheels_dir.is_dir() else []
    extracted = []
    for whl in wheels:
        with zipfile.ZipFile(whl, "r") as zf:
            for member in zf.infolist():
                zf.extract(member, target_dir)
                out_path = target_dir / member.filename
                unix_mode = member.external_attr >> 16
                if unix_mode and out_path.exists() and not out_path.is_dir():
                    try:
                        os.chmod(out_path, unix_mode)
                    except OSError:
                        pass
        extracted.append(whl.name)
    for so_path in target_dir.rglob("*.so*"):
        if so_path.is_file():
            try:
                cur = so_path.stat().st_mode
                os.chmod(so_path, cur | stat.S_IRUSR | stat.S_IXUSR | stat.S_IRGRP | stat.S_IXGRP)
            except OSError:
                pass
    return {
        "method": "zip_unpack_fallback",
        "wheels_count": len(extracted),
        "wheels": extracted,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }


def run_subproc(cmd: list[str], cwd: Path, env: dict, timeout_sec: int) -> tuple[int, bool, float, str, str]:
    t0 = time.perf_counter()
    timed_out = False
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        stdout, stderr = proc.communicate(timeout=timeout_sec)
        rc = proc.returncode
    except subprocess.TimeoutExpired:
        timed_out = True
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            stdout, stderr = proc.communicate(timeout=25)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            stdout, stderr = proc.communicate()
        rc = proc.returncode if proc.returncode is not None else -15
    return rc, timed_out, round(time.perf_counter() - t0, 2), stdout or "", stderr or ""


def install_offline_wheels(wheels_dir: Path, target_dir: Path, cwd: Path, env: dict) -> dict:
    t0 = time.perf_counter()
    if target_dir.exists():
        shutil.rmtree(target_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    wheels = sorted(wheels_dir.glob("*.whl")) if wheels_dir.is_dir() else []
    pip_cmd = [
        sys.executable,
        "-m",
        "pip",
        "install",
        "--no-index",
        "--find-links",
        str(wheels_dir),
        "--no-deps",
        "--target",
        str(target_dir),
        "ortools",
        "absl-py",
        "immutabledict",
        "protobuf",
        "typing-extensions",
    ]
    rc, timed_out, sec, out, err = run_subproc(pip_cmd, cwd=cwd, env=env, timeout_sec=180)
    if rc == 0 and not timed_out:
        return {
            "method": "pip_no_index_find_links",
            "wheels_count": len(wheels),
            "wheels": [w.name for w in wheels],
            "elapsed_sec": round(time.perf_counter() - t0, 3),
            "pip_stdout_tail": out[-500:],
        }
    fb = unpack_wheels_fallback(wheels_dir, target_dir)
    fb["pip_rc"] = rc
    fb["pip_stderr_tail"] = err[-500:]
    return fb


def main() -> int:
    t_total = time.perf_counter()
    if len(sys.argv) < 2:
        print("Usage: cpsat_w20_final360_runner.py <shard_spec.json>", file=sys.stderr)
        return 2

    spec = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    shard_idx = int(spec["shard_index"])
    puzzle_ids = list(spec["puzzle_ids"])
    puzzles_csv = Path(spec["puzzles_csv"])
    work_dir = Path(spec["work_dir"])
    output_dir = Path(spec["output_dir"])
    threads = int(spec.get("threads", 4))

    warmstart_csv = work_dir / "warmstart" / "init_139129.csv"
    if not warmstart_csv.is_file():
        raise FileNotFoundError(f"Missing warm-start CSV: {warmstart_csv}")
    warm_map = load_csv_map(warmstart_csv)

    pools_dir = work_dir / "pools"
    pool_paths = [str(p) for p in sorted(pools_dir.glob("pool_*.csv")) if p.is_file()]

    sched_cli = work_dir / "cpp" / "scheduler" / "reg_sched_cli"
    if not sched_cli.is_file():
        raise FileNotFoundError(f"Missing compiled reg_sched_cli: {sched_cli}")

    # Stage 0: Offline OR-Tools wheel install (--no-index --find-links) + import check
    pydeps_dir = Path("/tmp/pydeps")
    base_env = os.environ.copy()
    base_env["WANDB_MODE"] = "disabled"
    base_env["WANDB_DISABLED"] = "true"
    base_env["SANTA_DISABLE_WANDB"] = "1"
    wheel_info = install_offline_wheels(work_dir / "wheels", pydeps_dir, work_dir, base_env)

    sub_env = base_env.copy()
    prev_pp = sub_env.get("PYTHONPATH", "")
    sub_env["PYTHONPATH"] = f"{pydeps_dir}:{work_dir}" + (f":{prev_pp}" if prev_pp else "")
    sub_env["OMP_NUM_THREADS"] = str(threads)

    chk_rc, _, _, chk_out, chk_err = run_subproc(
        [
            sys.executable,
            "-c",
            "import sys, ortools; from ortools.sat.python import cp_model; "
            "print(f'python={sys.version.split()[0]} ortools={ortools.__version__}')",
        ],
        cwd=work_dir,
        env=sub_env,
        timeout_sec=30,
    )
    ortools_ok = (chk_rc == 0)
    print(
        f"[runner s{shard_idx:02d}] Stage 0 method={wheel_info.get('method')} "
        f"wheels={wheel_info['wheels_count']} ({wheel_info['elapsed_sec']}s) "
        f"ortools_ok={ortools_ok} info={chk_out.strip()!r} err={chk_err.strip()[-300:]!r}",
        flush=True,
    )
    if not ortools_ok:
        raise RuntimeError(f"OR-Tools import failed after offline install: {chk_err[-500:]}")

    ids_json_path = work_dir / f"shard_{shard_idx:02d}_ids.json"
    ids_json_path.write_text(json.dumps(puzzle_ids, indent=2) + "\n", encoding="utf-8")

    # Stage 1: Exact OR-Tools CP-SAT multi-lineage + bridge DAG recombination (--workers 4 --jobs 1)
    cpsat_raw_csv = work_dir / f"shard_{shard_idx:02d}_cpsat_raw.csv"
    cpsat_ckpt = work_dir / f"shard_{shard_idx:02d}_cpsat_ckpt.jsonl"
    cpsat_report_out = output_dir / f"shard_{shard_idx:02d}_cpsat_report.json"
    cpsat_out_csv = output_dir / f"shard_{shard_idx:02d}_cpsat.csv"

    cpsat_sources = ",".join([str(warmstart_csv)] + pool_paths)
    workers = max(1, min(4, threads))
    cpsat_cmd = [
        sys.executable,
        "-m",
        "src.cpsat_recomb",
        "--puzzles", str(puzzles_csv),
        "--sources", cpsat_sources,
        "--ids", str(ids_json_path),
        "--out-csv", str(cpsat_raw_csv),
        "--out-report", str(cpsat_report_out),
        "--checkpoint-jsonl", str(cpsat_ckpt),
        "--bridges",
        "--max-bridges", "80",
        "--max-lineages", "12",
        "--time-limit", "24",
        "--workers", str(workers),
        "--jobs", "1",
        "--sched-cli", str(sched_cli),
    ]
    print(
        f"[runner s{shard_idx:02d}] Launching CP-SAT ({len(puzzle_ids)} puzzles, 24s/p, "
        f"jobs=1, workers={workers}, bridges=80, max_lineages=12, sources={1 + len(pool_paths)})",
        flush=True,
    )
    cpsat_rc, cpsat_timed_out, cpsat_sec, cpsat_stdout, cpsat_stderr = run_subproc(
        cpsat_cmd, cwd=work_dir, env=sub_env, timeout_sec=5400
    )
    print(
        f"[runner s{shard_idx:02d}] CP-SAT done rc={cpsat_rc} timed_out={cpsat_timed_out} elapsed={cpsat_sec}s",
        flush=True,
    )

    # Harvest CP-SAT results (from raw CSV + checkpoint JSONL)
    cpsat_cand = load_csv_map(cpsat_raw_csv)
    ckpt_records: dict[str, dict] = {}
    if cpsat_ckpt.is_file():
        with cpsat_ckpt.open("r", encoding="utf-8") as cf:
            for line in cf:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    pid = rec.get("id")
                    prog = rec.get("program")
                    if pid and rec.get("valid") and isinstance(prog, list):
                        pstr = json.dumps(prog, separators=(",", ":"))
                        if pid not in cpsat_cand or len(prog) < program_len(cpsat_cand[pid]):
                            cpsat_cand[pid] = pstr
                        ckpt_records[pid] = {k: v for k, v in rec.items() if k != "program"}
                except Exception:
                    pass

    # If CP-SAT timed out before writing --out-report, synthesize report from checkpoint JSONL
    if not cpsat_report_out.is_file() and ckpt_records:
        synth_report = {
            "puzzles": len(puzzle_ids),
            "synthesized_from_checkpoint": True,
            "per_puzzle": [ckpt_records[pid] for pid in puzzle_ids if pid in ckpt_records],
        }
        cpsat_report_out.write_text(json.dumps(synth_report, indent=2) + "\n", encoding="utf-8")

    init_total = 0
    cpsat_total = 0
    cpsat_improved = 0
    cpsat_equal_distinct = 0
    cpsat_missing_fallback = 0
    cpsat_rows: list[tuple[str, str]] = []

    for pid in puzzle_ids:
        w_prog = warm_map[pid]
        w_len = program_len(w_prog)
        init_total += w_len

        c_prog = cpsat_cand.get(pid)
        c_len = program_len(c_prog) if c_prog is not None else 10**9
        # Preserve strict wins AND equal-length distinct crossed basins for finalize_cpsat_w20_final360.py
        if c_prog is not None and c_len <= w_len and c_len <= 4096 and len(c_prog.encode("utf-8")) <= 131072:
            chosen = c_prog
            chosen_len = c_len
            if c_len < w_len:
                cpsat_improved += 1
            elif c_prog != w_prog:
                cpsat_equal_distinct += 1
        else:
            chosen = w_prog
            chosen_len = w_len
            cpsat_missing_fallback += 1

        cpsat_total += chosen_len
        cpsat_rows.append((pid, chosen))

    with cpsat_out_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["id", "program"])
        w.writerows(cpsat_rows)

    stats = {
        "shard_index": shard_idx,
        "puzzle_count": len(puzzle_ids),
        "sources_count": 1 + len(pool_paths),
        "ortools_ok": ortools_ok,
        "ortools_check_stdout": chk_out.strip(),
        "ortools_check_stderr": chk_err.strip()[-500:],
        "wheel_info": wheel_info,
        "init_total_ops": init_total,
        "cpsat_total_ops": cpsat_total,
        "cpsat_delta_ops": cpsat_total - init_total,
        "cpsat_improved_puzzles": cpsat_improved,
        "cpsat_equal_distinct_puzzles": cpsat_equal_distinct,
        "cpsat_missing_fallback": cpsat_missing_fallback,
        "cpsat_rc": cpsat_rc,
        "cpsat_timed_out": cpsat_timed_out,
        "cpsat_elapsed_sec": cpsat_sec,
        "total_elapsed_sec": round(time.perf_counter() - t_total, 2),
        "cpsat_stdout_tail": cpsat_stdout[-6000:],
        "cpsat_stderr_tail": cpsat_stderr[-2000:],
    }
    stats_path = output_dir / f"shard_{shard_idx:02d}_stats.json"
    stats_path.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")

    print(
        f"[runner s{shard_idx:02d}] DONE n={len(puzzle_ids)} init={init_total} -> cpsat={cpsat_total} "
        f"(delta={cpsat_total - init_total}, imp={cpsat_improved}, eq_distinct={cpsat_equal_distinct}, "
        f"fallback={cpsat_missing_fallback}) rc={cpsat_rc} elapsed={stats['total_elapsed_sec']}s",
        flush=True,
    )
    return 0 if (cpsat_rc == 0 and not cpsat_timed_out) else 1


if __name__ == "__main__":
    raise SystemExit(main())
'''


def _load_csv_filtered(path: Path, allowed: set[str] | None = None) -> Dict[str, str]:
    if not path.is_file():
        return {}
    out: Dict[str, str] = {}
    with path.open("r", encoding="utf-8", newline="") as f:
        r = csv.reader(f)
        hdr = next(r, None)
        if hdr != ["id", "program"]:
            raise ValueError(f"Unexpected header in {path}: {hdr}")
        for row in r:
            if len(row) >= 2 and row[0].strip():
                pid = row[0].strip()
                if allowed is not None and pid not in allowed:
                    continue
                out[pid] = row[1].strip()
    return out


def _write_csv_map(dst: Path, rows: Sequence[Tuple[str, str]]) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    with dst.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["id", "program"])
        w.writerows(rows)


def _fast_extract_values(puz: Puzzle, prog_str: str) -> Tuple[int, frozenset[int]]:
    prog = json.loads(prog_str)
    regs: List[int | None] = [None] * puz.registers
    for i, sv in enumerate(puz.starting_values):
        regs[i] = sv
    vals = set(puz.starting_values)
    for op, i, j, d in prog:
        a = regs[i]
        b = regs[j]
        assert a is not None and b is not None
        if op == "+":
            v = a + b
        elif op == "-":
            v = a - b
        elif op == "*":
            v = a * b
        else:
            v = a // b
        regs[d] = v
        vals.add(v)
    return len(prog), frozenset(vals)


def _bit_band(mb: int) -> str:
    if mb >= 56:
        return "56-60b"
    if mb >= 46:
        return "46-55b"
    if mb >= 40:
        return "40-45b"
    return "<40b"


def build_shards_and_snapshot() -> tuple[list[dict], dict]:
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    puzzles = load_puzzles(WORKSPACE_ROOT / "data/puzzles.csv")
    meta = json.loads((WORKSPACE_ROOT / "benchmarks/scored_metadata.json").read_text(encoding="utf-8"))["puzzles"]

    t95_shards = json.loads(TASK95_SHARDS_FILE.read_text(encoding="utf-8"))
    t95_ids = {pid for s in t95_shards for pid in s["puzzle_ids"]}
    t99_shards = json.loads(TASK99_SHARDS_FILE.read_text(encoding="utf-8"))
    t99_ids = {pid for s in t99_shards for pid in s["puzzle_ids"]}
    if len(t95_ids) != 360 or len(t99_ids) != 360 or (t95_ids & t99_ids):
        raise RuntimeError(f"Unexpected TASK-95/99 sets: {len(t95_ids)}, {len(t99_ids)}, overlap={len(t95_ids & t99_ids)}")

    warm_all = _load_csv_filtered(WARMSTART_SRC, allowed=None)
    if len(warm_all) != 1000:
        raise ValueError(f"Expected 1000 rows in {WARMSTART_SRC}, got {len(warm_all)}")
    warm_total_1000 = sum(len(json.loads(v)) for v in warm_all.values())
    print(f"[INIT] Warmstart store head: {len(warm_all)} puzzles, {warm_total_1000:,} ops", flush=True)

    # Freeze full 1000-row warmstart locally
    _write_csv_map(INIT_SNAPSHOT_PATH, [(pid, warm_all[pid]) for pid in sorted(warm_all.keys())])

    # Load all 23 curated pool CSVs across scored puzzles
    raw_pools: Dict[str, Dict[str, str]] = {}
    for pool_name, src_list in POOL_SPECS:
        merged: Dict[str, str] = {}
        merged_len: Dict[str, int] = {}
        for sp in src_list:
            if not sp.is_file():
                print(f"[POOL WARN] missing optional source skipped: {sp}", flush=True)
                continue
            m = _load_csv_filtered(sp, allowed=None)
            for pid, pstr in m.items():
                if pid not in puzzles:
                    continue
                L = len(json.loads(pstr))
                if pid not in merged or L < merged_len[pid]:
                    merged[pid] = pstr
                    merged_len[pid] = L
        raw_pools[pool_name] = merged

    def make_item(pid: str, tier: str, tier2_subtier: str = "", evolved_sources: List[str] | None = None) -> dict:
        puz = puzzles[pid]
        fam = meta[pid]["predicted_family"]
        init_len, init_vals = _fast_extract_values(puz, warm_all[pid])
        distinct_sigs = {init_vals}
        union_vals = set(init_vals)
        for pmap in raw_pools.values():
            pstr = pmap.get(pid)
            if pstr is None:
                continue
            try:
                L, vs = _fast_extract_values(puz, pstr)
            except Exception:
                continue
            if L <= init_len + DIVERSITY_LEN_SLACK:
                distinct_sigs.add(vs)
                union_vals.update(vs)
        mb = max(puz.targets).bit_length()
        nt = len(set(puz.targets))
        return {
            "id": pid,
            "tier": tier,
            "tier2_subtier": tier2_subtier,
            "evolved_sources": evolved_sources or [],
            "family": fam,
            "max_bits": mb,
            "bit_band": _bit_band(mb),
            "targets": nt,
            "init_len": init_len,
            "distinct_lineages": len(distinct_sigs),
            "union_values": len(union_vals),
        }

    # Tier 1: Final 280 unseen scored puzzles (completes 100.0% of all 1,000 scored puzzles!)
    tier1_ids = sorted(set(puzzles.keys()) - t95_ids - t99_ids)
    if len(tier1_ids) != 280:
        raise RuntimeError(f"Expected exactly 280 final unseen puzzles, got {len(tier1_ids)}")
    tier1_set = set(tier1_ids)
    tier1_items = [make_item(pid, tier="tier1_unseen280") for pid in tier1_ids]
    tier1_fams = dict(Counter(x["family"] for x in tier1_items))
    print(f"[TIER 1] Final unseen puzzles: {len(tier1_items)} families={tier1_fams}", flush=True)

    # Tier 2: 80 freshly evolved Wave-20 puzzles (NOT in Tier 1)
    strict_evolved: Dict[str, List[str]] = defaultdict(list)
    raw_basin_evolved: Dict[str, List[str]] = defaultdict(list)

    for task_name, init_p, best_p, raw_p in EVOLVED_TASK_SOURCES:
        im = _load_csv_filtered(init_p, allowed=None)
        bm = _load_csv_filtered(best_p, allowed=None)
        rm = _load_csv_filtered(raw_p, allowed=None) if (raw_p is not None and raw_p.is_file()) else {}
        for pid, bprog in bm.items():
            if pid in tier1_set or pid not in im:
                continue
            iprog = im[pid]
            blen = len(json.loads(bprog))
            ilen = len(json.loads(iprog))
            if blen < ilen:
                strict_evolved[pid].append(f"{task_name}:ops({ilen}->{blen})")
            elif bprog != iprog and blen == ilen:
                vr_i = verify_program(puzzles[pid], iprog, program_json=iprog, compute_diagnostics=True)
                vr_b = verify_program(puzzles[pid], bprog, program_json=bprog, compute_diagnostics=True)
                if vr_b.valid and vr_b.peak_live_regs < vr_i.peak_live_regs:
                    strict_evolved[pid].append(f"{task_name}:peak({vr_i.peak_live_regs}->{vr_b.peak_live_regs})")
        for pid, rprog in rm.items():
            if pid in tier1_set or pid not in im:
                continue
            iprog = im[pid]
            if rprog != iprog and len(json.loads(rprog)) <= len(json.loads(iprog)):
                raw_basin_evolved[pid].append(f"{task_name}:raw_basin")

    # Also capture any additional Wave-20 head-evolved puzzles since TASK-95 init_139167
    init95 = _load_csv_filtered(WORKSPACE_ROOT / "runs/kaggle_cpsat_w20_360/init_139167.csv", allowed=None)
    head_evolved: Dict[str, List[str]] = defaultdict(list)
    for pid in puzzles:
        if pid in tier1_set or pid in strict_evolved or pid in raw_basin_evolved:
            continue
        if pid in init95 and warm_all[pid] != init95[pid]:
            head_evolved[pid].append("W20_head_evolved_since_139167")

    # Build Tier 2 candidates with explicit priority:
    #   1) strict_evolved (improved ops OR lower peak in TASK-101/100/98/96) — ALL included
    #   2) raw_basin_evolved + head_evolved — prioritized by shared/mixed/mult first, then ind
    tier2_needed = TARGET_TOTAL_PUZZLES - len(tier1_items)
    assert tier2_needed == 80, f"Expected 80 Tier 2 slots, got {tier2_needed}"

    fam_prio = {"shared": 3, "mixed": 3, "multiplicative": 3, "independent": 1, "tiny": 0}

    tier2_strict_items = [
        make_item(pid, tier="tier2_evolved80", tier2_subtier="strict_ops_or_peak", evolved_sources=srcs)
        for pid, srcs in sorted(strict_evolved.items())
    ]
    tier2_strict_items.sort(
        key=lambda r: (fam_prio.get(r["family"], 0), r["distinct_lineages"], r["union_values"], r["init_len"], r["id"]),
        reverse=True,
    )

    extra_pool_items: List[dict] = []
    for pid, srcs in sorted(raw_basin_evolved.items()):
        if pid in strict_evolved:
            continue
        extra_pool_items.append(make_item(pid, tier="tier2_evolved80", tier2_subtier="w20_raw_basin", evolved_sources=srcs))
    for pid, srcs in sorted(head_evolved.items()):
        extra_pool_items.append(make_item(pid, tier="tier2_evolved80", tier2_subtier="w20_head_evolved", evolved_sources=srcs))

    extra_pool_items.sort(
        key=lambda r: (
            fam_prio.get(r["family"], 0),
            1 if r["tier2_subtier"] == "w20_raw_basin" else 0,
            r["distinct_lineages"],
            r["union_values"],
            r["init_len"],
            r["id"],
        ),
        reverse=True,
    )

    if len(tier2_strict_items) >= tier2_needed:
        tier2_items = tier2_strict_items[:tier2_needed]
    else:
        rem = tier2_needed - len(tier2_strict_items)
        if len(extra_pool_items) < rem:
            raise RuntimeError(f"Not enough Tier 2 candidates: strict={len(tier2_strict_items)} extra={len(extra_pool_items)}")
        tier2_items = tier2_strict_items + extra_pool_items[:rem]

    tier2_fams = dict(Counter(x["family"] for x in tier2_items))
    tier2_subtiers = dict(Counter(x["tier2_subtier"] for x in tier2_items))
    print(
        f"[TIER 2] Freshly evolved Wave-20 puzzles: {len(tier2_items)} "
        f"families={tier2_fams} subtiers={tier2_subtiers}",
        flush=True,
    )

    selected_items = tier1_items + tier2_items
    target_set = {x["id"] for x in selected_items}
    if len(selected_items) != TARGET_TOTAL_PUZZLES or len(target_set) != TARGET_TOTAL_PUZZLES:
        raise RuntimeError(f"Expected 360 unique puzzles, got {len(selected_items)} / {len(target_set)}")
    if len(t95_ids | t99_ids | tier1_set) != 1000:
        raise RuntimeError("Coverage check failed: TASK-95 + TASK-99 + Tier 1 != 1,000 scored puzzles!")

    selection_stats: Dict[str, dict] = {}
    for tier_name, grp in (("tier1_unseen280", tier1_items), ("tier2_evolved80", tier2_items)):
        selection_stats[tier_name] = {
            "count": len(grp),
            "families": dict(Counter(r["family"] for r in grp)),
            "bit_bands": dict(Counter(r["bit_band"] for r in grp)),
            "ge2_lineages_count": sum(1 for r in grp if r["distinct_lineages"] >= 2),
            "ge3_lineages_count": sum(1 for r in grp if r["distinct_lineages"] >= 3),
            "avg_distinct_lineages": round(sum(r["distinct_lineages"] for r in grp) / len(grp), 2),
            "avg_union_values": round(sum(r["union_values"] for r in grp) / len(grp), 1),
            "init_ops": sum(r["init_len"] for r in grp),
            "targets": sum(r["targets"] for r in grp),
        }
        if tier_name == "tier2_evolved80":
            selection_stats[tier_name]["subtiers"] = tier2_subtiers

    # Snake-balance 120 puzzles/shard across EXACTLY 3 shards preserving tier, family & bit-band balance
    tier_order = {"tier2_evolved80": 1, "tier1_unseen280": 0}
    fam_order = {"mixed": 4, "shared": 3, "multiplicative": 2, "independent": 1, "tiny": 0}
    bb_order = {"56-60b": 3, "46-55b": 2, "40-45b": 1, "<40b": 0}
    selected_items.sort(
        key=lambda r: (
            tier_order[r["tier"]],
            fam_order[r["family"]],
            bb_order[r["bit_band"]],
            r["init_len"],
            r["union_values"],
            r["id"],
        ),
        reverse=True,
    )
    buckets: List[List[dict]] = [[] for _ in range(NUM_SHARDS)]
    for idx, item in enumerate(selected_items):
        row = idx // NUM_SHARDS
        col = idx % NUM_SHARDS
        si = col if (row % 2 == 0) else (NUM_SHARDS - 1 - col)
        buckets[si].append(item)

    shards = []
    for si, b in enumerate(buckets):
        assert len(b) == 120, f"Shard {si} expected 120 puzzles, got {len(b)}"
        bb_c = dict(Counter(x["bit_band"] for x in b))
        fam_c = dict(Counter(x["family"] for x in b))
        tier_c = dict(Counter(x["tier"] for x in b))
        shards.append({
            "shard_index": si,
            "worker_slug": WORKER_SLUGS[si],
            "seed": BASE_SEED + si,
            "puzzle_count": len(b),
            "tier_counts": tier_c,
            "family_counts": fam_c,
            "bit_bands": bb_c,
            "total_targets": sum(x["targets"] for x in b),
            "init_total_ops": sum(x["init_len"] for x in b),
            "avg_distinct_lineages": round(sum(x["distinct_lineages"] for x in b) / len(b), 2),
            "avg_union_values": round(sum(x["union_values"] for x in b) / len(b), 1),
            "puzzle_ids": [x["id"] for x in b],
            "puzzle_meta": {
                x["id"]: {
                    "tier": x["tier"],
                    "tier2_subtier": x["tier2_subtier"],
                    "evolved_sources": x["evolved_sources"],
                    "distinct_lineages": x["distinct_lineages"],
                    "union_values": x["union_values"],
                    "bit_band": x["bit_band"],
                }
                for x in b
            },
        })
    SHARDS_FILE.write_text(json.dumps(shards, indent=2) + "\n", encoding="utf-8")
    for s in shards:
        print(
            f"[SHARD {s['shard_index']:02d}] slot={s['worker_slug']} n={s['puzzle_count']} "
            f"tiers={s['tier_counts']} fams={s['family_counts']} bits={s['bit_bands']} "
            f"T={s['total_targets']} init_ops={s['init_total_ops']:,} avg_lin={s['avg_distinct_lineages']:.2f}",
            flush=True,
        )

    # Build clean staging snapshot
    if SNAP_DIR.exists():
        shutil.rmtree(SNAP_DIR)
    for sub in ("cpp/include", "cpp/scheduler", "src", "warmstart", "pools", "wheels"):
        (SNAP_DIR / sub).mkdir(parents=True, exist_ok=True)

    # C++20 sources for cpp/scheduler/reg_sched_cli (compiled remotely on Kaggle!)
    shutil.copy2(WORKSPACE_ROOT / "cpp/include/verifier.hpp", SNAP_DIR / "cpp/include/verifier.hpp")
    for fname in ("Makefile", "reg_sched.hpp", "reg_sched_cli.cpp"):
        shutil.copy2(WORKSPACE_ROOT / "cpp/scheduler" / fname, SNAP_DIR / "cpp/scheduler" / fname)

    # Python sources for exact OR-Tools CP-SAT recombination
    for fname in ("__init__.py", "verifier.py", "cpsat_recomb.py", "scheduler_cpsat.py"):
        shutil.copy2(WORKSPACE_ROOT / "src" / fname, SNAP_DIR / "src" / fname)

    # Offline cp313 manylinux wheels for ortools + deps
    wheels = sorted(WHEELS_SRC_DIR.glob("*.whl"))
    if len(wheels) < 5:
        raise FileNotFoundError(f"Expected >=5 wheels in {WHEELS_SRC_DIR}, found {[w.name for w in wheels]}")
    for whl in wheels:
        shutil.copy2(whl, SNAP_DIR / "wheels" / whl.name)

    # Strictly verify warmstart CSV for all 360 target puzzles
    warm_360_rows: List[Tuple[str, str]] = []
    for pid in sorted(target_set):
        vr = verify_program(puzzles[pid], warm_all[pid], program_json=warm_all[pid])
        if not vr.valid:
            raise RuntimeError(f"Warmstart invalid on {pid}: {vr.error}")
        warm_360_rows.append((pid, warm_all[pid]))
    _write_csv_map(SNAP_DIR / "warmstart/init_139129.csv", warm_360_rows)

    # Strictly verify and stage all 23 curated pool CSVs (filtered strictly to 360 target IDs)
    pool_summary: Dict[str, int] = {}
    invalid_pool_rows_skipped = 0
    for pool_name, src_list in POOL_SPECS:
        verified_map: Dict[str, str] = {}
        verified_len: Dict[str, int] = {}
        for sp in src_list:
            if not sp.is_file():
                continue
            m = _load_csv_filtered(sp, allowed=target_set)
            for pid, pstr in m.items():
                vr = verify_program(puzzles[pid], pstr, program_json=pstr)
                if not vr.valid:
                    invalid_pool_rows_skipped += 1
                    print(f"[POOL WARN] invalid program skipped in {pool_name} ({sp.name}) {pid}: {vr.error}", flush=True)
                    continue
                if pid not in verified_map or vr.length < verified_len[pid]:
                    verified_map[pid] = pstr
                    verified_len[pid] = vr.length
        rows = [(pid, verified_map[pid]) for pid in sorted(verified_map.keys())]
        _write_csv_map(SNAP_DIR / "pools" / pool_name, rows)
        pool_summary[pool_name] = len(rows)
        print(f"[POOL] {pool_name:44s}: {len(rows):3d} verified rows", flush=True)

    assert 1 + len(pool_summary) == 24, f"Expected 24 verified lineages, got {1 + len(pool_summary)}"

    runner_path = SNAP_DIR / "cpsat_w20_final360_runner.py"
    runner_path.write_text(RUNNER_SRC, encoding="utf-8")
    runner_path.chmod(0o755)

    meta_summary = {
        "warmstart_1000_ops": warm_total_1000,
        "target_360_ops": sum(x["init_len"] for x in selected_items),
        "target_360_targets": sum(x["targets"] for x in selected_items),
        "cumulative_scored_coverage": len(t95_ids | t99_ids | tier1_set),
        "total_pool_csvs_incl_init": 1 + len(pool_summary),
        "invalid_pool_rows_skipped": invalid_pool_rows_skipped,
        "selection_by_tier": selection_stats,
        "pool_counts": pool_summary,
        "wheels": [w.name for w in wheels],
    }
    return shards, meta_summary


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-package", action="store_true")
    parser.add_argument("--package-only", action="store_true")
    parser.add_argument("--resume", action="store_true", help="Resume pushing unpushed shards from existing manifest")
    parser.add_argument("--dry-run", action="store_true", help="Stage snapshot locally without pushing to Kaggle")
    args = parser.parse_args()

    username = get_username()
    dataset_ref = f"{username}/{DATASET_SLUG}"
    quota_before = get_quota_summary()
    print(f"[QUOTA BEFORE] GPU used={quota_before['resources']['GPU']['used_hours']}h", flush=True)

    existing_manifest = None
    if args.resume and MANIFEST_PATH.is_file() and SHARDS_FILE.is_file():
        existing_manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        shards = json.loads(SHARDS_FILE.read_text(encoding="utf-8"))
        snap_meta = existing_manifest.get("snapshot_meta", {})
        pkg_info = existing_manifest.get("package")
        print(f"[RESUME] Loaded existing manifest with {len(existing_manifest.get('workers', []))} workers", flush=True)
    else:
        shards, snap_meta = build_shards_and_snapshot()
        pkg_info = None
    assert len(shards) == 3, f"HARD GUARDRAIL VIOLATION: expected exactly 3 shards, got {len(shards)}"

    if not args.skip_package and not args.resume:
        staged = build_staged_dataset(
            slug=DATASET_SLUG,
            title=DATASET_TITLE,
            username=username,
            includes=["cpp", "src", "warmstart", "pools", "wheels", "cpsat_w20_final360_runner.py"],
            workspace_root=SNAP_DIR,
        )
        print(
            f"[PKG] staged {staged['file_count']} files, {staged['tar_bytes'] / 1e6:.2f} MB, "
            f"sha256={staged['tar_sha256'][:16]}...",
            flush=True,
        )
        if args.dry_run:
            print("[DRY-RUN] Stopping before Kaggle upload.")
            return 0
        pushed = push_private_dataset(
            stage_dir=Path(str(staged["stage_dir"])),
            dataset_ref=dataset_ref,
            version_notes=(
                "Wave 20 Pass-3 clean-room exact OR-Tools CP-SAT recombination bundle "
                "(360 puzzles: final 280 unseen completing 100% of 1,000 scored + 80 newly evolved Wave-20; "
                "24 verified Wave 15-20 lineage CSVs + offline cp313 ortools 9.15.6755 wheels)"
            ),
            wait_ready=True,
            wait_timeout=240,
        )
        if not pushed.get("is_private"):
            raise RuntimeError(f"PRIVACY VIOLATION: dataset {dataset_ref} is not private!")
        print(
            f"[PKG] pushed {dataset_ref} v{pushed['version_number']} private={pushed['is_private']} "
            f"status={pushed['status']} upload={pushed['upload_sec']}s wait={pushed['ready_wait_sec']}s",
            flush=True,
        )
        pkg_info = {"staged": staged, "pushed": pushed}

    if args.package_only or args.dry_run:
        return 0

    batch_gen_dir = DEFAULT_GENERATED_DIR / BATCH_ID
    batch_gen_dir.mkdir(parents=True, exist_ok=True)
    batch_out_dir = RUN_DIR
    batch_out_dir.mkdir(parents=True, exist_ok=True)

    if existing_manifest is not None:
        manifest = existing_manifest
    else:
        manifest = {
            "batch_id": BATCH_ID,
            "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "mode": "cpu",
            "dataset_ref": dataset_ref,
            "competition_slug": COMPETITION_SLUG,
            "total_puzzles": 360,
            "num_workers": len(shards),
            "base_seed": BASE_SEED,
            "cpsat_time_limit_sec": CPSAT_TIME_LIMIT_SEC,
            "cpsat_max_bridges": CPSAT_MAX_BRIDGES,
            "cpsat_max_lineages": CPSAT_MAX_LINEAGES,
            "cpsat_jobs": CPSAT_JOBS,
            "cpsat_workers": CPSAT_WORKERS,
            "output_dir": str(batch_out_dir),
            "quota_before": quota_before,
            "snapshot_meta": snap_meta,
            "package": pkg_info,
            "workers": [],
        }

    already_pushed = {
        int(w["shard_index"]): w for w in manifest.get("workers", []) if w.get("pushed")
    }

    build_cmd = (
        "g++ -O3 -std=c++20 -pthread "
        "-I/tmp/santa_work/cpp/scheduler -I/tmp/santa_work/cpp/include "
        "/tmp/santa_work/cpp/scheduler/reg_sched_cli.cpp "
        "-o /tmp/santa_work/cpp/scheduler/reg_sched_cli"
    )
    run_cmd = "python3 /tmp/santa_work/cpsat_w20_final360_runner.py {shard_spec}"

    import kaggle

    for shard in shards:
        si = int(shard["shard_index"])
        if si in already_pushed:
            print(f"[PUSH s{si:02d}] SKIP (already pushed v{already_pushed[si].get('version_number')})", flush=True)
            continue
        slug_tail = WORKER_SLUGS[si]
        kernel_ref = f"{username}/{slug_tail}"
        title = slugify_title_from_slug(slug_tail)
        worker_dir = batch_gen_dir / f"shard_{si:02d}"
        worker_dir.mkdir(parents=True, exist_ok=True)

        worker_cfg = {
            "batch_id": BATCH_ID,
            "shard_index": si,
            "num_shards": len(shards),
            "split": "scored",
            "puzzle_ids": shard["puzzle_ids"],
            "mode": "cpu",
            "threads": 4,
            "time_budget_sec": 7200,
            "build_timeout_sec": 300,
            "competition_slug": COMPETITION_SLUG,
            "dataset_ref": dataset_ref,
            "build_cmd": build_cmd,
            "run_cmd": run_cmd,
        }
        (worker_dir / "worker.py").write_text(render_worker_script(worker_cfg), encoding="utf-8")

        meta = {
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
        enforce_private_kernel_metadata(meta)
        (worker_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

        t0 = time.perf_counter()
        resp = kaggle.api.kernels_push(str(worker_dir), timeout=None, acc=None, no_run=False)
        push_sec = round(time.perf_counter() - t0, 3)
        time.sleep(3)

        rec = {
            "shard_index": si,
            "seed": shard["seed"],
            "kernel_ref": kernel_ref,
            "worker_dir": str(worker_dir),
            "puzzle_count": shard["puzzle_count"],
            "tier_counts": shard["tier_counts"],
            "family_counts": shard["family_counts"],
            "bit_bands": shard["bit_bands"],
            "total_targets": shard["total_targets"],
            "init_total_ops": shard["init_total_ops"],
            "puzzle_ids": shard["puzzle_ids"],
            "puzzle_meta": shard["puzzle_meta"],
            "push_sec": push_sec,
            "pushed": False,
            "completed": False,
            "failed": False,
            "push_error": None,
        }

        if resp is None or getattr(resp, "error", None):
            err = getattr(resp, "error", "unknown push error")
            rec["push_error"] = str(err)
            print(f"[PUSH s{si:02d}] REJECTED ({push_sec}s): {err}", flush=True)
        else:
            server_meta = verify_kernel_private_on_server(kernel_ref)
            if not server_meta["is_private"]:
                raise RuntimeError(f"PRIVACY VIOLATION on {kernel_ref}!")
            if server_meta["enable_gpu"]:
                raise RuntimeError(f"GPU VIOLATION on {kernel_ref}: enable_gpu=True!")
            if server_meta.get("enable_tpu"):
                raise RuntimeError(f"TPU VIOLATION on {kernel_ref}: enable_tpu=True!")
            if server_meta["enable_internet"]:
                raise RuntimeError(f"INTERNET VIOLATION on {kernel_ref}: enable_internet=True!")
            rec["pushed"] = True
            rec["version_number"] = getattr(resp, "versionNumber", None) or server_meta["current_version_number"]
            rec["server_metadata"] = server_meta
            rec["pushed_at_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            print(
                f"[PUSH s{si:02d}] OK {kernel_ref} v{rec['version_number']} private={server_meta['is_private']} "
                f"gpu={server_meta['enable_gpu']} tpu={server_meta.get('enable_tpu', False)} "
                f"net={server_meta['enable_internet']} ({push_sec}s, n={rec['puzzle_count']})",
                flush=True,
            )

        manifest["workers"].append(rec)
        MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    mirror_dir = DEFAULT_OUTPUTS_DIR / BATCH_ID
    mirror_dir.mkdir(parents=True, exist_ok=True)
    (mirror_dir / "batch_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    pushed_cnt = sum(1 for w in manifest["workers"] if w["pushed"])
    print(f"[LAUNCH DONE] pushed={pushed_cnt}/{len(shards)} manifest={MANIFEST_PATH}", flush=True)
    return 0 if pushed_cnt == len(shards) else 1


if __name__ == "__main__":
    raise SystemExit(main())
