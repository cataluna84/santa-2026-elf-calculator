#!/usr/bin/env python3
"""TASK-93: Triwalk v10 Clean-Room 30-Puzzle Stratified Paired Causal Pilot
(TW10 vs TW9 at 90s/puzzle, 2 strictly PRIVATE Kaggle 4-core CPU shards,
0.000h GPU quota, enable_internet=False, server-verified privacy, ZERO local compute).

Cohort (30 puzzles, 3 strata x 10 puzzles, snake-balanced 15p/shard):
  - shared_10 (10 shared): 5 hardest 46-60b + 5 hardest <=45b
  - mult_10   (10 multiplicative): 5 hardest 46-56b + 5 hardest other (<=45b / >56b)
  - indmix_10 (10 independent+mixed): 5 hardest 40-55b (2 40-45b + 3 46-55b)
                                    + 5 hardest 56-60b (pk48-heavy)

Remote Kaggle 4-core CPU worker stages:
  - Stage 0 (fail-fast):
      * Compile triwalk_v9 & triwalk_v10 with -O3 -std=c++20 -march=native -fopenmp
        -pthread -Wall -Wextra -Wpedantic -Werror
      * On Shard 0: compile & run test_triwalk_v10_asan under -fsanitize=address,undefined
  - Stage 1 (Arm A — TW9 control): 90s/p, 4 threads, identical pools & seeds
  - Stage 2 (Arm B — TW10 treatment): 90s/p, 4 threads, identical pools & seeds
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Sequence

WORKSPACE_ROOT = Path("/home/cataluna84/Documents/Workspace/santa_2026_kaggle")
sys.path.insert(0, str(WORKSPACE_ROOT))

from kaggle_ops.common import (
    COMPETITION_SLUG,
    DEFAULT_GENERATED_DIR,
    enforce_private_kernel_metadata,
    get_quota_summary,
    get_username,
    slugify_title_from_slug,
    verify_kernel_private_on_server,
)
from kaggle_ops.package_dataset import build_staged_dataset, push_private_dataset
from kaggle_ops.worker_template import render_worker_script
from src.verifier import load_puzzles, verify_program

csv.field_size_limit(16 * 1024 * 1024)

DATASET_SLUG = "santa-2026-tw10-pilot30"
DATASET_TITLE = "Santa 2026 TW10 Pilot30"
KERNEL_PREFIX = "santa-2026-tw10-pilot30-s"
BATCH_ID = "tw10_pilot30"
NUM_SHARDS = 2
BASE_SEED = 20269300
SEC_PER_PUZZLE = 90

RUN_DIR = WORKSPACE_ROOT / "runs/kaggle_tw10_pilot30"
SNAP_DIR = WORKSPACE_ROOT / "kaggle_ops/staging/tw10_pilot30_snapshot"
GEN_DIR = DEFAULT_GENERATED_DIR / BATCH_ID
INIT_SRC = WORKSPACE_ROOT / "submissions/cleanroom_wave8_current.csv"
META_PATH = WORKSPACE_ROOT / "benchmarks/scored_metadata.json"

PASS_ORDER = ("sm_pass", "indmix_40_45_pass", "indmix_46_60_pass")
PASS_FLAGS = {
    "sm_pass": ["--no-17d", "--no-move18"],
    "indmix_40_45_pass": [
        "--no-17d",
        "--no-move18",
        "--no-hub-insert",
        "--no-mitm3",
        "--no-internal-lll",
        "--no-midtree-rr",
        "--soft-reg-cap",
        "52",
    ],
    "indmix_46_60_pass": [
        "--no-17d",
        "--no-17e",
        "--no-move18",
        "--no-hub-insert",
        "--no-mitm3",
        "--no-internal-lll",
        "--no-midtree-rr",
        "--soft-reg-cap",
        "52",
    ],
}

# Diverse parent pool specs (shared identically by Arm A TW9 and Arm B TW10!)
POOL_SPECS_SM: List[tuple[str, List[Path]]] = [
    (
        "pool_01_t92_v9_decoupled230.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_v9_decoupled230/v9_decoupled230_best.csv",
            WORKSPACE_ROOT / "runs/kaggle_v9_decoupled230/v9_decoupled230_raw.csv",
        ],
    ),
    (
        "pool_02_t89_v9_cascade240.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_v9_cascade240/v9_cascade240_best.csv",
            WORKSPACE_ROOT / "runs/kaggle_v9_cascade240/v9_cascade240_raw.csv",
        ],
    ),
    (
        "pool_03_t87_v9_sm_top260.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_v9_sm_top260_p3/v9_sm_top260_p3_best.csv",
            WORKSPACE_ROOT / "runs/kaggle_v9_sm_top260_p3/v9_sm_top260_p3_raw.csv",
        ],
    ),
    (
        "pool_04_t85_v9_sm_rem300.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_v9_sm_rem300/v9_sm_rem300_best.csv",
            WORKSPACE_ROOT / "runs/kaggle_v9_sm_rem300/v9_sm_rem300_raw.csv",
        ],
    ),
    (
        "pool_05_t83_v9_mix56_sm227.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_v9_mix56_sm227/v9_mix56_sm227_best.csv",
            WORKSPACE_ROOT / "runs/kaggle_v9_mix56_sm227/v9_mix56_sm227_raw.csv",
        ],
    ),
    (
        "pool_06_t79_v9_sm510.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_v9_sm510/v9_sm510_best.csv",
            WORKSPACE_ROOT / "runs/kaggle_v9_sm510/v9_sm510_raw.csv",
        ],
    ),
    (
        "pool_07_t67_tw8_sm510.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_tw8_sm510/tw8_sm510_best.csv",
            WORKSPACE_ROOT / "runs/kaggle_tw8_sm510/tw8_sm510_raw.csv",
        ],
    ),
    (
        "pool_08_tw6_deep332.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_triwalk_v6_deep332/deep332_tw6_best.csv",
            WORKSPACE_ROOT / "runs/kaggle_triwalk_v6_deep332/deep332_cpsat_only.csv",
        ],
    ),
    ("pool_09_tpu_deep_sweep.csv", [WORKSPACE_ROOT / "runs/kaggle_tpu_deep/deep_sweep_best.csv"]),
    (
        "pool_10_tw6_sm510.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_triwalk_v6_sm510/sm510_tw6_best.csv",
            WORKSPACE_ROOT / "runs/kaggle_triwalk_v6_sm510/sm510_tw6_raw.csv",
        ],
    ),
    (
        "pool_11_cpsat_w9_w11.csv",
        [
            WORKSPACE_ROOT / "runs/cpsat_wave9/sm510_cpsat_raw.csv",
            WORKSPACE_ROOT / "runs/kaggle_cpsat_wave11/w11_250_best.csv",
        ],
    ),
    ("pool_12_bmitm_v3_sm510.csv", [WORKSPACE_ROOT / "runs/bilinear_mitm_v3/sm510/sm510_bmitm_v3_15s_best.csv"]),
    (
        "pool_13_struct_v5_v6_lnsv2.csv",
        [
            WORKSPACE_ROOT / "runs/struct_v5/smm742_v5_best.csv",
            WORKSPACE_ROOT / "runs/struct_lns_v2_pilot60/struct_lns_v2_pilot60_best.csv",
            WORKSPACE_ROOT / "runs/struct_v6/struct_v6_bench60_best.csv",
            WORKSPACE_ROOT / "runs/struct_v4/sm510_v4_best.csv",
        ],
    ),
    (
        "pool_14_tw5_tw4_struct_cold.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_triwalk_v5/scored1000_tw5_60s_raw.csv",
            WORKSPACE_ROOT / "runs/triwalk/kaggle_v4_60s_scored.csv",
            WORKSPACE_ROOT / "runs/struct_solver/scored_v3_742_final.csv",
            WORKSPACE_ROOT / "runs/struct_v5/smm742_v5_cold.csv",
        ],
    ),
]

POOL_SPECS_IM: List[tuple[str, List[Path]]] = [
    (
        "pool_01_t92_t90_t89_t88.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_v9_decoupled230/v9_decoupled230_best.csv",
            WORKSPACE_ROOT / "runs/kaggle_bm5_lean_p2_140/bm5_lean_p2_140_best.csv",
            WORKSPACE_ROOT / "runs/kaggle_v9_cascade240/v9_cascade240_best.csv",
            WORKSPACE_ROOT / "runs/kaggle_bm5_lean_46_55b/bm5_lean_46_55b_best.csv",
            WORKSPACE_ROOT / "runs/kaggle_bm5_lean_40_45b_evo/bm5_lean_40_45b_evo_best.csv",
        ],
    ),
    (
        "pool_02_t86_t84_bm5.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_bm5_lean_56_60b/bm5_lean_56_60b_best.csv",
            WORKSPACE_ROOT / "runs/kaggle_bm5_lean_56_60b/bm5_lean_56_60b_s1.csv",
            WORKSPACE_ROOT / "runs/kaggle_bm_v5_pilot30/bm_v5_pilot30_best.csv",
            WORKSPACE_ROOT / "runs/kaggle_bm_v5_pilot30/arm_b_v5.csv",
        ],
    ),
    (
        "pool_03_t83_t81_v9_indmix.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_v9_mix56_sm227/v9_mix56_sm227_best.csv",
            WORKSPACE_ROOT / "runs/kaggle_v9_indmix_le55b/v9_indmix_le55b_best.csv",
            WORKSPACE_ROOT / "runs/kaggle_v9_indmix_le55b/v9_indmix_le55b_raw.csv",
        ],
    ),
    (
        "pool_04_t78_bm4_flywheel_cold.csv",
        [
            WORKSPACE_ROOT / "runs/bm4_v9_flywheel_pk46/bm4_v9_flywheel_pk46_bm4_lean.csv",
            WORKSPACE_ROOT / "runs/bm4_v9_flywheel_pk46/bm4_v9_flywheel_pk46_best.csv",
            WORKSPACE_ROOT / "runs/kaggle_cold_basin_scale50/cold_basin_scale50_best.csv",
            WORKSPACE_ROOT / "runs/kaggle_cold_basin_v2_bm4_v9_pilot20/cold_basin_pilot20_best.csv",
        ],
    ),
    (
        "pool_05_t76_v9_indmix474.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_v9_indmix474/v9_indmix474_best.csv",
            WORKSPACE_ROOT / "runs/kaggle_v9_indmix474/v9_indmix474_raw.csv",
        ],
    ),
    (
        "pool_06_t75_74_bm4_46_60b.csv",
        [
            WORKSPACE_ROOT / "runs/bm_v4_lean_unseen46_60b/bm_v4_lean_unseen46_60b_bm4_lean.csv",
            WORKSPACE_ROOT / "runs/bm_v4_lean_unseen46_60b/bm_v4_lean_unseen46_60b_best.csv",
            WORKSPACE_ROOT / "runs/bm_v4_lean_pk46/bm_v4_lean_pk46_bm4_lean.csv",
            WORKSPACE_ROOT / "runs/bm_v4_lean_pk46/bm_v4_lean_pk46_best.csv",
        ],
    ),
    (
        "pool_07_t68_66_bm3_raw.csv",
        [
            WORKSPACE_ROOT / "runs/bm3_tw8_le55b337/bm3_tw8_le55b337_bm3.csv",
            WORKSPACE_ROOT / "runs/bm3_tw8_60b137/bm3_tw8_60b137_bm3.csv",
        ],
    ),
    (
        "pool_08_t68_66_bm3_tw8_best.csv",
        [
            WORKSPACE_ROOT / "runs/bm3_tw8_le55b337/bm3_tw8_le55b337_best.csv",
            WORKSPACE_ROOT / "runs/bm3_tw8_60b137/bm3_tw8_60b137_best.csv",
        ],
    ),
    ("pool_09_tw8_indmix428.csv", [WORKSPACE_ROOT / "runs/kaggle_tw8_indmix428/tw8_indmix428_best.csv"]),
    ("pool_10_tw7_indmix474.csv", [WORKSPACE_ROOT / "runs/kaggle_tw7_indmix474/tw7_indmix474_best.csv"]),
    (
        "pool_11_gpusynth_rolling.csv",
        [
            WORKSPACE_ROOT / "runs/bm_v4_lean_unseen46_60b/pool_rolling_synth_337.csv",
            WORKSPACE_ROOT / "runs/gpu_synth/ind_le55b/ind_le55b_best.csv",
            WORKSPACE_ROOT / "runs/kaggle_gpu_synth_mix/mix_le55b_best.csv",
            WORKSPACE_ROOT / "runs/kaggle_gpu_synth_v2_60b/im137_v2_60b_best.csv",
        ],
    ),
    (
        "pool_12_bmitm_v3_cpsat_tw5.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_bmitm_v3/im474_bmitm_v3_60s_best.csv",
            WORKSPACE_ROOT / "runs/kaggle_cpsat_wave10/im414_cpsat_tw5_best.csv",
            WORKSPACE_ROOT / "runs/kaggle_triwalk_v5/scored1000_tw5_60s_raw.csv",
        ],
    ),
]


WORKER_RUNNER_SRC = r'''#!/usr/bin/env python3
"""Remote Kaggle 4-core CPU worker for TASK-93: Triwalk v10 vs Triwalk v9
strict paired 30-puzzle causal pilot (15 puzzles/shard, 90s/p per arm).

Stage 0 (fail-fast):
  - Compile cpp/triwalk_v9/triwalk_cli.cpp with -O3 -std=c++20 -march=native -fopenmp -pthread -Wall -Wextra -Wpedantic -Werror
  - Compile cpp/triwalk_v10/triwalk_cli.cpp with -O3 -std=c++20 -march=native -fopenmp -pthread -Wall -Wextra -Wpedantic -Werror
  - On Shard 0: compile & run cpp/triwalk_v10/test_triwalk.cpp under -fsanitize=address,undefined
Stage 1 (Arm A — TW9 control): 90s/p, 4 threads, identical pools/seeds/flags
Stage 2 (Arm B — TW10 treatment): 90s/p, 4 threads, identical pools/seeds/flags
"""

from __future__ import annotations

import csv
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

csv.field_size_limit(16 * 1024 * 1024)

BASE_SEED = 20269300
SEC_PER_PUZZLE = 90
PASS_CONFIGS = [
    ("sm_pass", 0, "pools_sm", ["--no-17d", "--no-move18"]),
    (
        "indmix_40_45_pass",
        10,
        "pools_im",
        [
            "--no-17d",
            "--no-move18",
            "--no-hub-insert",
            "--no-mitm3",
            "--no-internal-lll",
            "--no-midtree-rr",
            "--soft-reg-cap",
            "52",
        ],
    ),
    (
        "indmix_46_60_pass",
        20,
        "pools_im",
        [
            "--no-17d",
            "--no-17e",
            "--no-move18",
            "--no-hub-insert",
            "--no-mitm3",
            "--no-internal-lll",
            "--no-midtree-rr",
            "--soft-reg-cap",
            "52",
        ],
    ),
]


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
            stdout, stderr = proc.communicate(timeout=20)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            stdout, stderr = proc.communicate()
        rc = proc.returncode if proc.returncode is not None else -15
    return rc, timed_out, round(time.perf_counter() - t0, 2), stdout or "", stderr or ""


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
    for p in Path("/kaggle/input").rglob("puzzles.csv"):
        if p.is_file():
            return p
    raise FileNotFoundError(f"Could not locate competition puzzles.csv among {cands}")


def load_csv_map(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    if not path.is_file():
        return out
    with path.open("r", encoding="utf-8", newline="") as f:
        r = csv.reader(f)
        hdr = next(r, None)
        if not hdr:
            return out
        for row in r:
            if len(row) >= 2 and row[0].strip():
                out[row[0].strip()] = row[1].strip()
    return out


def write_csv_ordered(dst: Path, ids: list[str], mp: dict[str, str]) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["id", "program"])
        for pid in ids:
            w.writerow([pid, mp[pid]])
    tmp.replace(dst)


def prog_len(pstr: str) -> int:
    return len(json.loads(pstr))


def run_arm(
    bin_path: Path,
    arm_label: str,
    shard_idx: int,
    shard_items: list[dict],
    all_ids: list[str],
    puzzles_csv: Path,
    init_csv: Path,
    work_dir: Path,
    output_dir: Path,
    env: dict,
    threads: int,
) -> tuple[int, float, dict[str, str], dict]:
    t0 = time.perf_counter()
    logs: list[str] = []
    merged: dict[str, str] = {}
    sub_summaries: dict[str, dict] = {}
    rc_all = 0

    for pass_name, seed_off, pool_subdir, extra_flags in PASS_CONFIGS:
        p_items = [x for x in shard_items if x["pass_key"] == pass_name]
        if not p_items:
            continue
        p_items.sort(key=lambda x: (-int(x["init_ops"]), -int(x["bits"]), x["id"]))
        p_ids = [x["id"] for x in p_items]
        p_json = work_dir / f"{arm_label}_s{shard_idx:02d}_{pass_name}_ids.json"
        p_json.write_text(
            json.dumps([{"id": x["id"], "family": x["family"]} for x in p_items], indent=2) + "\n",
            encoding="utf-8",
        )

        pool_dir = work_dir / pool_subdir
        pool_files = sorted(pool_dir.glob("pool_*.csv")) if pool_dir.is_dir() else []
        pool_arg = ",".join(str(p) for p in pool_files)

        sub_dir = work_dir / f"{arm_label}_{pass_name}_dir"
        sub_dir.mkdir(parents=True, exist_ok=True)
        sub_csv = work_dir / f"{arm_label}_{pass_name}.csv"
        seed = BASE_SEED + shard_idx * 100 + seed_off

        cmd = [
            str(bin_path),
            "--puzzles", str(puzzles_csv),
            "--init", str(init_csv),
            "--ids", str(p_json),
            "--seconds-per-puzzle", str(SEC_PER_PUZZLE),
            "--threads", str(threads),
            "--seed", str(seed),
            "--out-dir", str(sub_dir),
            "--out-csv", str(sub_csv),
        ]
        if pool_arg:
            cmd += ["--pool-csvs", pool_arg]
        cmd += list(extra_flags)

        waves = (len(p_ids) + threads - 1) // threads
        timeout_s = max(1200, waves * SEC_PER_PUZZLE * 2 + 600)
        rc, to, dt, out, err = run_subproc(cmd, work_dir, env, timeout_s)
        logs.append(f"=== {arm_label}_{pass_name} ===\n$ {' '.join(cmd)}\nrc={rc} to={to} dt={dt}s\n{out}\n{err}\n")
        print(
            f"[{arm_label}_{pass_name} s{shard_idx:02d}] n={len(p_ids)} pools={len(pool_files)} "
            f"seed={seed} rc={rc} to={to} dt={dt}s",
            flush=True,
        )
        if rc != 0 or to:
            rc_all = rc if rc != 0 else 124

        sub_map = load_csv_map(sub_csv)
        merged.update(sub_map)
        sum_file = sub_dir / "summary.json"
        if sum_file.is_file():
            sdata = json.loads(sum_file.read_text(encoding="utf-8"))
            sub_summaries[pass_name] = sdata
            (output_dir / f"{arm_label}_{pass_name}_summary.json").write_text(
                json.dumps(sdata, indent=2) + "\n", encoding="utf-8"
            )

    (output_dir / f"{arm_label}.log").write_text("\n".join(logs), encoding="utf-8")
    init_map = load_csv_map(init_csv)
    for pid in all_ids:
        if pid not in merged and pid in init_map:
            merged[pid] = init_map[pid]
    write_csv_ordered(output_dir / f"{arm_label}.csv", all_ids, merged)
    return rc_all, round(time.perf_counter() - t0, 2), merged, sub_summaries


def main() -> int:
    t_total = time.perf_counter()
    if len(sys.argv) < 2:
        print("Usage: tw10_pilot30_worker.py <shard_spec.json>", file=sys.stderr)
        return 2

    spec = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    shard_idx = int(spec["shard_index"])
    all_ids = list(spec["puzzle_ids"])
    work_dir = Path(spec["work_dir"])
    output_dir = Path(spec["output_dir"])
    threads = int(spec.get("threads", 4))
    puzzles_csv = find_puzzles_csv(spec.get("puzzles_csv"))
    output_dir.mkdir(parents=True, exist_ok=True)

    sys.path.insert(0, str(work_dir))
    from src.verifier import load_puzzles, verify_program

    shard_items = json.loads((work_dir / f"shards/shard_{shard_idx:02d}_items.json").read_text(encoding="utf-8"))
    init_csv = work_dir / "warmstart/init_snapshot.csv"

    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = str(threads)

    # =========================================================================
    # Stage 0: Strict -Wall -Wextra -Wpedantic -Werror compilation + ASan/UBSan
    # =========================================================================
    v9_dir = work_dir / "cpp/triwalk_v9"
    v10_dir = work_dir / "cpp/triwalk_v10"
    v9_bin = work_dir / "triwalk_v9"
    v10_bin = work_dir / "triwalk_v10"
    asan_bin = work_dir / "test_triwalk_v10_asan"

    build_logs: list[str] = []
    v9_cmd = [
        "g++", "-O3", "-std=c++20", "-march=native", "-fopenmp", "-pthread",
        "-Wall", "-Wextra", "-Wpedantic", "-Werror",
        "-o", str(v9_bin), "triwalk_cli.cpp",
    ]
    v9_rc, v9_to, v9_dt, v9_out, v9_err = run_subproc(v9_cmd, v9_dir, env, 300)
    build_logs.append(f"$ {' '.join(v9_cmd)}\nrc={v9_rc} to={v9_to} dt={v9_dt}s\n{v9_out}\n{v9_err}\n")

    v10_cmd = [
        "g++", "-O3", "-std=c++20", "-march=native", "-fopenmp", "-pthread",
        "-Wall", "-Wextra", "-Wpedantic", "-Werror",
        "-o", str(v10_bin), "triwalk_cli.cpp",
    ]
    v10_rc, v10_to, v10_dt, v10_out, v10_err = run_subproc(v10_cmd, v10_dir, env, 300)
    build_logs.append(f"$ {' '.join(v10_cmd)}\nrc={v10_rc} to={v10_to} dt={v10_dt}s\n{v10_out}\n{v10_err}\n")

    asan_rc = 0
    asan_dt = 0.0
    asan_test_rc = 0
    asan_test_dt = 0.0
    if shard_idx == 0:
        asan_cmd = [
            "g++", "-O1", "-g", "-std=c++20", "-fopenmp", "-pthread",
            "-fsanitize=address,undefined", "-fno-omit-frame-pointer",
            "-Wall", "-Wextra", "-Wpedantic", "-Werror",
            "-o", str(asan_bin), "test_triwalk.cpp",
        ]
        asan_rc, asan_to, asan_dt, asan_out, asan_err = run_subproc(asan_cmd, v10_dir, env, 300)
        build_logs.append(f"$ {' '.join(asan_cmd)}\nrc={asan_rc} to={asan_to} dt={asan_dt}s\n{asan_out}\n{asan_err}\n")
        if asan_to:
            asan_rc = 124

    (output_dir / "build.log").write_text("\n".join(build_logs), encoding="utf-8")
    print(
        f"[Stage 0 Build s{shard_idx:02d}] v9_rc={v9_rc}({v9_dt}s) v10_rc={v10_rc}({v10_dt}s) asan_rc={asan_rc}({asan_dt}s)",
        flush=True,
    )
    if v9_rc != 0 or v9_to or v10_rc != 0 or v10_to or asan_rc != 0:
        print("\n".join(build_logs)[-6000:], flush=True)
        raise RuntimeError(f"Stage 0 Build failed: v9={v9_rc}, v10={v10_rc}, asan={asan_rc}")

    if shard_idx == 0:
        t_cmd = [str(asan_bin)]
        asan_test_rc, asan_t_to, asan_test_dt, t_out, t_err = run_subproc(t_cmd, work_dir, env, 600)
        (output_dir / "asan_test.log").write_text(
            f"$ {' '.join(t_cmd)}\nrc={asan_test_rc} to={asan_t_to} dt={asan_test_dt}s\n=== STDOUT ===\n{t_out}\n=== STDERR ===\n{t_err}\n",
            encoding="utf-8",
        )
        print(f"[Stage 0 ASan+UBSan] rc={asan_test_rc} to={asan_t_to} dt={asan_test_dt}s\n{t_out}", flush=True)
        if asan_test_rc != 0 or asan_t_to:
            print(t_err[-5000:], flush=True)
            raise RuntimeError(f"Stage 0 ASan+UBSan unit tests failed: rc={asan_test_rc} to={asan_t_to}")

    # =========================================================================
    # Stage 1: Arm A (TW9 control, 90s/p, 4 threads)
    # =========================================================================
    tw9_rc, tw9_dt, tw9_map, tw9_sums = run_arm(
        v9_bin, "tw9_control", shard_idx, shard_items, all_ids,
        puzzles_csv, init_csv, work_dir, output_dir, env, threads,
    )

    # =========================================================================
    # Stage 2: Arm B (TW10 treatment, 90s/p, 4 threads, identical pools/seeds)
    # =========================================================================
    tw10_rc, tw10_dt, tw10_map, tw10_sums = run_arm(
        v10_bin, "tw10_treatment", shard_idx, shard_items, all_ids,
        puzzles_csv, init_csv, work_dir, output_dir, env, threads,
    )

    # Strict verification on remote worker before emitting summary
    puzzles = load_puzzles(puzzles_csv)
    init_map = load_csv_map(init_csv)
    invalid_cnt = 0
    for pid in all_ids:
        for lbl, mp in (("init", init_map), ("tw9", tw9_map), ("tw10", tw10_map)):
            vr = verify_program(puzzles[pid], mp[pid], program_json=mp[pid])
            if not vr.valid:
                print(f"[VERIFY ERROR] {pid} {lbl}: {vr.error}", flush=True)
                invalid_cnt += 1

    init_tot = sum(prog_len(init_map[p]) for p in all_ids)
    tw9_tot = sum(prog_len(tw9_map[p]) for p in all_ids)
    tw10_tot = sum(prog_len(tw10_map[p]) for p in all_ids)
    best_tot = sum(min(prog_len(init_map[p]), prog_len(tw9_map[p]), prog_len(tw10_map[p])) for p in all_ids)

    summary = {
        "shard_index": shard_idx,
        "puzzle_ids": all_ids,
        "invalid_cnt": invalid_cnt,
        "v9_build_dt": v9_dt,
        "v10_build_dt": v10_dt,
        "asan_build_dt": asan_dt,
        "asan_test_rc": asan_test_rc,
        "asan_test_dt": asan_test_dt,
        "tw9_run_rc": tw9_rc,
        "tw9_run_dt": tw9_dt,
        "tw10_run_rc": tw10_rc,
        "tw10_run_dt": tw10_dt,
        "init_ops": init_tot,
        "tw9_ops": tw9_tot,
        "tw9_delta": tw9_tot - init_tot,
        "tw10_ops": tw10_tot,
        "tw10_delta": tw10_tot - init_tot,
        "tw10_vs_tw9": tw10_tot - tw9_tot,
        "monotone_best_ops": best_tot,
        "delta_vs_init": best_tot - init_tot,
        "tw9_summaries": tw9_sums,
        "tw10_summaries": tw10_sums,
        "total_wall_sec": round(time.perf_counter() - t_total, 2),
    }
    (output_dir / "h2h_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(
        f"[DONE TW10 PILOT30 s{shard_idx:02d}] n={len(all_ids)} invalid={invalid_cnt} "
        f"init={init_tot} tw9={tw9_tot}({tw9_tot-init_tot:+d}) "
        f"tw10={tw10_tot}({tw10_tot-init_tot:+d}) tw10_vs_tw9={tw10_tot-tw9_tot:+d} "
        f"best={best_tot}({best_tot-init_tot:+d}) wall={summary['total_wall_sec']}s",
        flush=True,
    )
    return 0 if (tw9_rc == 0 and tw10_rc == 0 and invalid_cnt == 0) else 1


if __name__ == "__main__":
    raise SystemExit(main())
'''


def load_csv_map(path: Path, allowed: set[str] | None = None) -> Dict[str, str]:
    out: Dict[str, str] = {}
    with path.open("r", encoding="utf-8", newline="") as f:
        r = csv.reader(f)
        hdr = next(r, None)
        if hdr != ["id", "program"]:
            raise ValueError(f"Unexpected CSV header in {path}: {hdr}")
        for row in r:
            if len(row) >= 2 and row[0].strip():
                pid = row[0].strip()
                if allowed is None or pid in allowed:
                    out[pid] = row[1].strip()
    return out


def write_csv_rows(dst: Path, rows: Sequence[tuple[str, str]]) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["id", "program"])
        w.writerows(rows)
    tmp.replace(dst)


def curate_pools(
    pool_specs: List[tuple[str, List[Path]]],
    out_dir: Path,
    allowed_ids: set[str],
    puzzles: dict,
    init_map: Dict[str, str],
) -> List[dict]:
    out_dir.mkdir(parents=True, exist_ok=True)
    for old_f in out_dir.glob("pool_*.csv"):
        old_f.unlink()

    summaries = []
    for dst_name, src_list in pool_specs:
        merged: Dict[str, str] = {}
        merged_len: Dict[str, int] = {}
        used_sources: List[str] = []
        for sp in src_list:
            if not sp.is_file():
                continue
            used_sources.append(str(sp.relative_to(WORKSPACE_ROOT)))
            mp = load_csv_map(sp, allowed=allowed_ids)
            for pid, pstr in mp.items():
                vr = verify_program(puzzles[pid], pstr, program_json=pstr)
                if not vr.valid:
                    raise RuntimeError(f"Invalid program in pool {dst_name} ({sp}) on {pid}: {vr.error}")
                if pid not in merged or vr.length < merged_len[pid]:
                    merged[pid] = pstr
                    merged_len[pid] = vr.length
        if not merged:
            continue
        rows = [(pid, merged[pid]) for pid in sorted(merged.keys())]
        out_p = out_dir / dst_name
        write_csv_rows(out_p, rows)
        diff_from_init = sum(1 for pid, prog in rows if prog != init_map[pid])
        summaries.append({
            "file": dst_name,
            "sources": used_sources,
            "rows": len(rows),
            "diff_from_init": diff_from_init,
            "bytes": out_p.stat().st_size,
        })
    return summaries


def select_pilot30(init_map: Dict[str, str], puzzles: dict, pmeta: dict) -> List[dict]:
    b_sh_hi: List[dict] = []   # shared 46-60b
    b_sh_lo: List[dict] = []   # shared <=45b
    b_mu_hi: List[dict] = []   # multiplicative 46-56b
    b_mu_ot: List[dict] = []   # multiplicative <=45b or >56b
    b_im_40_45: List[dict] = []  # ind+mix 40-45b
    b_im_46_55: List[dict] = []  # ind+mix 46-55b
    b_im_56_60: List[dict] = []  # ind+mix 56-60b

    for pid, pz in sorted(puzzles.items()):
        fam = str(pmeta[pid].get("predicted_family", "unknown"))
        bits = max(pz.targets).bit_length()
        vr = verify_program(pz, init_map[pid], program_json=init_map[pid], compute_diagnostics=True)
        if not vr.valid:
            raise RuntimeError(f"Warm-start invalid on {pid}: {vr.error}")
        nt = len(set(pz.targets))
        rec = {
            "id": pid,
            "family": fam,
            "bits": bits,
            "n_targets": nt,
            "init_ops": vr.length,
            "ops_per_target": round(vr.length / max(1, nt), 4),
            "init_peak": vr.peak_live_regs,
            "pk48": bool(vr.peak_live_at_cap),
            "ceil_ratio": round(max(pz.targets) / float(pz.value_limit), 5),
        }
        if fam == "shared":
            rec["stratum"] = "shared_10"
            rec["pass_key"] = "sm_pass"
            if 46 <= bits <= 60:
                rec["sub_stratum"] = "shared_46_60b"
                b_sh_hi.append(rec)
            else:
                rec["sub_stratum"] = "shared_le45b"
                b_sh_lo.append(rec)
        elif fam == "multiplicative":
            rec["stratum"] = "mult_10"
            rec["pass_key"] = "sm_pass"
            if 46 <= bits <= 56:
                rec["sub_stratum"] = "mult_46_56b"
                b_mu_hi.append(rec)
            else:
                rec["sub_stratum"] = "mult_other"
                b_mu_ot.append(rec)
        elif fam in ("independent", "mixed"):
            rec["stratum"] = "indmix_10"
            if 40 <= bits <= 45:
                rec["sub_stratum"] = "indmix_40_45b"
                rec["pass_key"] = "indmix_40_45_pass"
                b_im_40_45.append(rec)
            elif 46 <= bits <= 55:
                rec["sub_stratum"] = "indmix_46_55b"
                rec["pass_key"] = "indmix_46_60_pass"
                b_im_46_55.append(rec)
            elif 56 <= bits <= 60:
                rec["sub_stratum"] = "indmix_56_60b"
                rec["pass_key"] = "indmix_46_60_pass"
                b_im_56_60.append(rec)

    # 1. 10 shared: 5 hardest 46-60b + 5 hardest <=45b
    b_sh_hi.sort(key=lambda r: (-r["ops_per_target"], -r["init_ops"], -r["bits"], r["id"]))
    b_sh_lo.sort(key=lambda r: (-r["ops_per_target"], -r["init_ops"], -r["bits"], r["id"]))
    sel_sh = b_sh_hi[:5] + b_sh_lo[:5]

    # 2. 10 multiplicative: 5 hardest 46-56b + 5 hardest other
    b_mu_hi.sort(key=lambda r: (-r["ops_per_target"], -r["init_ops"], -r["bits"], r["id"]))
    b_mu_ot.sort(key=lambda r: (-r["ops_per_target"], -r["init_ops"], -r["bits"], r["id"]))
    sel_mu = b_mu_hi[:5] + b_mu_ot[:5]

    # 3. 10 ind+mix: 2 hardest 40-45b (1 ind + 1 mix) + 3 hardest 46-55b (2 ind + 1 mix)
    #                + 5 hardest 56-60b (pk48-heavy!)
    b_im_40_45.sort(key=lambda r: (-r["ops_per_target"], -r["init_peak"], -r["init_ops"], r["id"]))
    im40_ind = [r for r in b_im_40_45 if r["family"] == "independent"][:1]
    im40_mix = [r for r in b_im_40_45 if r["family"] == "mixed"][:1]
    sel_im40 = im40_ind + im40_mix

    b_im_46_55.sort(key=lambda r: (-r["ops_per_target"], -r["init_peak"], -r["init_ops"], r["id"]))
    im46_ind = [r for r in b_im_46_55 if r["family"] == "independent"][:2]
    im46_mix = [r for r in b_im_46_55 if r["family"] == "mixed"][:1]
    sel_im46 = im46_ind + im46_mix

    b_im_56_60.sort(key=lambda r: (-r["init_peak"], -r["ops_per_target"], -r["init_ops"], -r["bits"], r["id"]))
    sel_im56 = b_im_56_60[:5]

    sel_im = sel_im40 + sel_im46 + sel_im56
    assert len(sel_sh) == 10 and len(sel_mu) == 10 and len(sel_im) == 10

    # Snake-balance per sub-group across 2 shards (exact 15p/shard: 5 shared + 5 mult + 5 indmix)
    all_recs: List[dict] = []
    shard_counts = [0, 0]
    for grp in (sel_sh, sel_mu, sel_im40, sel_im46, sel_im56):
        grp_sorted = sorted(grp, key=lambda r: (-r["init_ops"], -r["bits"], r["id"]))
        # For odd-sized groups, start on whichever shard currently has fewer puzzles (or lower total ops)
        if len(grp_sorted) % 2 == 1:
            # Snake of length 3 gives +1 to shard 1 when flip=0 (0,1,1); length 5 gives +1 to shard 0 (0,1,1,0,0)
            extra_if_flip0 = 0 if ((len(grp_sorted) // 2) % 2 == 0) else 1
            want_extra = 0 if shard_counts[0] <= shard_counts[1] else 1
            flip = 0 if extra_if_flip0 == want_extra else 1
        else:
            flip = 0
        for idx, rec in enumerate(grp_sorted):
            cycle = idx // NUM_SHARDS
            pos = idx % NUM_SHARDS
            si = (pos ^ flip) if (cycle % 2 == 0) else ((NUM_SHARDS - 1 - pos) ^ flip)
            rec["shard"] = si
            shard_counts[si] += 1
            all_recs.append(rec)

    assert len(all_recs) == 30 and len({r["id"] for r in all_recs}) == 30
    c_shard = Counter(r["shard"] for r in all_recs)
    assert c_shard[0] == 15 and c_shard[1] == 15, f"Shard imbalance: {c_shard}"
    return all_recs


def stage_local_artifacts() -> dict[str, Any]:
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    shards_dir = RUN_DIR / "shards"
    shards_dir.mkdir(parents=True, exist_ok=True)

    init_map = load_csv_map(INIT_SRC)
    assert len(init_map) == 1000, f"Expected 1000 scored rows, got {len(init_map)}"
    total_1000 = sum(len(json.loads(p)) for p in init_map.values())
    init_dst = RUN_DIR / f"init_{total_1000}.csv"
    shutil.copy2(INIT_SRC, init_dst)
    init_sha = hashlib.sha256(init_dst.read_bytes()).hexdigest()

    puzzles = load_puzzles(WORKSPACE_ROOT / "data/puzzles.csv")
    raw_meta = json.loads(META_PATH.read_text(encoding="utf-8"))
    pmeta = raw_meta["puzzles"] if isinstance(raw_meta, dict) and "puzzles" in raw_meta else raw_meta

    all_recs = select_pilot30(init_map, puzzles, pmeta)
    all_ids = [r["id"] for r in all_recs]
    id_set = set(all_ids)

    (RUN_DIR / "pilot30_ids.txt").write_text("\n".join(all_ids) + "\n", encoding="utf-8")
    (RUN_DIR / "pilot30_meta.json").write_text(json.dumps(all_recs, indent=2) + "\n", encoding="utf-8")

    shard_ids: Dict[int, List[str]] = {0: [], 1: []}
    shard_summaries: List[dict] = []
    for s in range(NUM_SHARDS):
        s_items = [r for r in all_recs if r["shard"] == s]
        s_items.sort(key=lambda r: (PASS_ORDER.index(r["pass_key"]), -r["init_ops"], r["id"]))
        sids = [r["id"] for r in s_items]
        shard_ids[s] = sids
        (shards_dir / f"shard_{s:02d}_items.json").write_text(json.dumps(s_items, indent=2) + "\n", encoding="utf-8")
        (shards_dir / f"shard_{s:02d}_ids.txt").write_text("\n".join(sids) + "\n", encoding="utf-8")
        pc = Counter(r["pass_key"] for r in s_items)
        waves_per_arm = sum((pc[pk] + 3) // 4 for pk in PASS_ORDER if pc[pk] > 0)
        shard_summaries.append({
            "shard_index": s,
            "count": len(s_items),
            "passes": {pk: pc[pk] for pk in PASS_ORDER},
            "strata": dict(Counter(r["stratum"] for r in s_items)),
            "init_ops": sum(r["init_ops"] for r in s_items),
            "init_pk48": sum(1 for r in s_items if r["pk48"]),
            "est_wall_min": round((waves_per_arm * 2 * SEC_PER_PUZZLE + (120 if s == 0 else 45)) / 60.0, 1),
            "puzzle_ids": sids,
        })

    # Curate diverse Memetic parent pools (verified via src.verifier)
    ids_sm = {r["id"] for r in all_recs if r["pass_key"] == "sm_pass"}
    ids_im = {r["id"] for r in all_recs if r["pass_key"] != "sm_pass"}
    pools_sm = curate_pools(POOL_SPECS_SM, RUN_DIR / "pools_sm", ids_sm, puzzles, init_map)
    pools_im = curate_pools(POOL_SPECS_IM, RUN_DIR / "pools_im", ids_im, puzzles, init_map)

    # Build clean-room staging snapshot (NO competition puzzles.csv — mounted via competition_sources)
    if SNAP_DIR.exists():
        shutil.rmtree(SNAP_DIR)
    for sub in (
        "cpp/include",
        "cpp/scheduler",
        "cpp/triwalk_v9",
        "cpp/triwalk_v10",
        "src",
        "warmstart",
        "pools_sm",
        "pools_im",
        "shards",
    ):
        (SNAP_DIR / sub).mkdir(parents=True, exist_ok=True)

    shutil.copy2(WORKSPACE_ROOT / "cpp/include/verifier.hpp", SNAP_DIR / "cpp/include/verifier.hpp")
    shutil.copy2(WORKSPACE_ROOT / "cpp/scheduler/reg_sched.hpp", SNAP_DIR / "cpp/scheduler/reg_sched.hpp")

    for src_name in ("triwalk_v9", "triwalk_v10"):
        sdir = WORKSPACE_ROOT / "cpp" / src_name
        ddir = SNAP_DIR / "cpp" / src_name
        for p in sorted(sdir.iterdir()):
            if p.is_file() and (p.name == "Makefile" or p.suffix in (".hpp", ".cpp")):
                shutil.copy2(p, ddir / p.name)

    for fname in ("__init__.py", "verifier.py"):
        shutil.copy2(WORKSPACE_ROOT / "src" / fname, SNAP_DIR / "src" / fname)

    write_csv_rows(
        SNAP_DIR / "warmstart/init_snapshot.csv",
        [(pid, init_map[pid]) for pid in sorted(id_set)],
    )
    for psub in ("pools_sm", "pools_im"):
        for pf in sorted((RUN_DIR / psub).glob("pool_*.csv")):
            shutil.copy2(pf, SNAP_DIR / psub / pf.name)
    for sf in sorted(shards_dir.glob("shard_*")):
        shutil.copy2(sf, SNAP_DIR / "shards" / sf.name)

    runner_p = SNAP_DIR / "tw10_pilot30_worker.py"
    runner_p.write_text(WORKER_RUNNER_SRC, encoding="utf-8")
    runner_p.chmod(0o755)

    stratum_summary = {}
    for st in ("shared_10", "mult_10", "indmix_10"):
        srecs = [r for r in all_recs if r["stratum"] == st]
        stratum_summary[st] = {
            "count": len(srecs),
            "sub_strata": dict(Counter(r["sub_stratum"] for r in srecs)),
            "init_ops": sum(r["init_ops"] for r in srecs),
            "pk48": sum(1 for r in srecs if r["pk48"]),
        }

    return {
        "batch_id": BATCH_ID,
        "dataset_slug": DATASET_SLUG,
        "init_dst": str(init_dst),
        "init_1000_ops": total_1000,
        "init_sha256": init_sha,
        "pilot30_init_ops": sum(r["init_ops"] for r in all_recs),
        "pilot30_pk48": sum(1 for r in all_recs if r["pk48"]),
        "stratum_summary": stratum_summary,
        "pools": {"pools_sm": pools_sm, "pools_im": pools_im},
        "shards": shard_summaries,
        "shard_ids": shard_ids,
        "all_ids": all_ids,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage-only", action="store_true")
    ap.add_argument("--skip-package", action="store_true")
    ap.add_argument("--skip-push-shards", type=str, default="")
    ap.add_argument("--shard-slug-override", type=str, default="", help="Comma-separated shard=slug overrides, e.g. 1=santa-2026-cpu-worker-01")
    args = ap.parse_args()
    skip_push_set = {int(x) for x in args.skip_push_shards.split(",") if x.strip()}
    slug_overrides = {}
    for tok in args.shard_slug_override.split(","):
        tok = tok.strip()
        if "=" in tok:
            k, v = tok.split("=", 1)
            slug_overrides[int(k.strip())] = v.strip()

    quota_before = get_quota_summary()
    print(
        f"[QUOTA BEFORE] GPU used={quota_before['resources']['GPU']['used_hours']}h "
        f"TPU used={quota_before['resources']['TPU']['used_hours']}h",
        flush=True,
    )

    info = stage_local_artifacts()
    print(
        f"[STAGE] 30 puzzles verified | head_1000={info['init_1000_ops']} ops "
        f"| pilot30_init={info['pilot30_init_ops']} ops | pk48={info['pilot30_pk48']} "
        f"| pools_sm={len(info['pools']['pools_sm'])} pools_im={len(info['pools']['pools_im'])}",
        flush=True,
    )
    print(f"  strata={json.dumps(info['stratum_summary'])}", flush=True)
    for ss in info["shards"]:
        print(
            f"  shard_{ss['shard_index']:02d}: n={ss['count']} passes={ss['passes']} "
            f"strata={ss['strata']} ops={ss['init_ops']} pk48={ss['init_pk48']} est_wall={ss['est_wall_min']}m",
            flush=True,
        )

    if args.stage_only:
        return 0

    username = get_username()
    dataset_ref = f"{username}/{DATASET_SLUG}"

    pkg_info = None
    if not args.skip_package:
        staged = build_staged_dataset(
            slug=DATASET_SLUG,
            title=DATASET_TITLE,
            username=username,
            includes=[
                "cpp",
                "src",
                "warmstart",
                "pools_sm",
                "pools_im",
                "shards",
                "tw10_pilot30_worker.py",
            ],
            workspace_root=SNAP_DIR,
        )
        print(
            f"[PKG] staged {staged['file_count']} files, {staged['tar_bytes']/1e6:.2f} MB, "
            f"sha256={staged['tar_sha256'][:16]}...",
            flush=True,
        )
        pushed = push_private_dataset(
            stage_dir=Path(str(staged["stage_dir"])),
            dataset_ref=dataset_ref,
            version_notes=(
                "TASK-93: Clean-room Triwalk v10 (Gen-Memetic+Tabu-Hub, Move 17G, Move 20 Pair-Collapse) "
                "vs Triwalk v9 strict matched 30-puzzle causal pilot @90s/p"
            ),
            wait_ready=True,
            wait_timeout=240,
        )
        if not pushed.get("is_private"):
            raise RuntimeError(f"PRIVACY VIOLATION: dataset {dataset_ref} is not private!")
        print(
            f"[PKG] PRIVATE dataset {dataset_ref} v{pushed['version_number']} "
            f"private={pushed['is_private']} status={pushed['status']} "
            f"upload={pushed['upload_sec']}s wait={pushed['ready_wait_sec']}s",
            flush=True,
        )
        pkg_info = {"staged": staged, "pushed": pushed}

    GEN_DIR.mkdir(parents=True, exist_ok=True)
    import kaggle
    api = kaggle.api

    workers = []
    for ss in info["shards"]:
        s = int(ss["shard_index"])
        kslug = slug_overrides.get(s, f"{KERNEL_PREFIX}{s:02d}")
        kernel_ref = f"{username}/{kslug}"
        title = slugify_title_from_slug(kslug)
        wdir = GEN_DIR / f"worker_{s:02d}"
        wdir.mkdir(parents=True, exist_ok=True)

        worker_cfg = {
            "batch_id": BATCH_ID,
            "shard_index": s,
            "num_shards": NUM_SHARDS,
            "split": "scored",
            "puzzle_ids": ss["puzzle_ids"],
            "mode": "cpu",
            "threads": 4,
            "time_budget_sec": 7200,
            "build_timeout_sec": 300,
            "competition_slug": COMPETITION_SLUG,
            "dataset_ref": dataset_ref,
            "build_cmd": "true",
            "run_cmd": "python3 /tmp/santa_work/tw10_pilot30_worker.py {shard_spec}",
        }
        (wdir / "worker.py").write_text(render_worker_script(worker_cfg), encoding="utf-8")

        kmeta = {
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
        enforce_private_kernel_metadata(kmeta)
        (wdir / "kernel-metadata.json").write_text(json.dumps(kmeta, indent=2) + "\n", encoding="utf-8")

        push_sec = 0.0
        if s not in skip_push_set:
            for attempt in range(5):
                t0 = time.perf_counter()
                try:
                    resp = api.kernels_push(str(wdir), timeout=None, acc=None, no_run=False)
                    push_sec = round(time.perf_counter() - t0, 3)
                    err = getattr(resp, "error", None) if resp is not None else "null response"
                    if err:
                        raise RuntimeError(f"Kernel push failed for {kernel_ref}: {err}")
                    break
                except Exception as exc:
                    if "429" in str(exc) and attempt < 4:
                        wait_s = 10 * (attempt + 1)
                        print(f"[RETRY 429] {kernel_ref} sleeping {wait_s}s...", flush=True)
                        time.sleep(wait_s)
                        continue
                    raise

        priv = verify_kernel_private_on_server(kernel_ref)
        if not priv.get("is_private"):
            raise RuntimeError(f"PRIVACY VIOLATION: {kernel_ref} is not private!")
        if priv.get("enable_gpu") or priv.get("enable_tpu") or priv.get("enable_internet"):
            raise RuntimeError(f"RESOURCE/NETWORK VIOLATION on {kernel_ref}: {priv}")
        print(
            f"[LAUNCHED s{s:02d}] {kernel_ref} v{priv.get('current_version_number')} "
            f"| is_private={priv['is_private']} | gpu={priv['enable_gpu']} "
            f"| tpu={priv['enable_tpu']} | internet={priv.get('enable_internet')} "
            f"| n={len(ss['puzzle_ids'])} ({push_sec}s)",
            flush=True,
        )
        workers.append({
            **ss,
            "kernel_ref": kernel_ref,
            "worker_dir": str(wdir),
            "version_number": priv.get("current_version_number"),
            "server_privacy": priv,
            "launched_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "pulled_dir": str(RUN_DIR / f"remote_s{s:02d}"),
            "completed": False,
            "failed": False,
        })

    manifest = {
        "batch_id": BATCH_ID,
        "dataset_ref": dataset_ref,
        "output_dir": str(RUN_DIR),
        "init_snapshot": info["init_dst"],
        "init_1000_ops": info["init_1000_ops"],
        "init_sha256": info["init_sha256"],
        "pilot30_init_ops": info["pilot30_init_ops"],
        "pilot30_pk48": info["pilot30_pk48"],
        "sec_per_puzzle": SEC_PER_PUZZLE,
        "base_seed": BASE_SEED,
        "pass_flags": PASS_FLAGS,
        "stratum_summary": info["stratum_summary"],
        "pools": info["pools"],
        "quota_before": quota_before,
        "package_info": pkg_info,
        "workers": workers,
    }
    mpath = RUN_DIR / "batch_manifest.json"
    mpath.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[MANIFEST] wrote {mpath}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
