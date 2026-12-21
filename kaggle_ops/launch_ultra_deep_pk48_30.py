#!/usr/bin/env python3
"""TASK-115: Wave 21 Ultra-Deep 2xCPU 3-Stage Sprint on ALL 10 Remaining pk48 == 48
Puzzles + Top 20 Highest-Ops 60b Puzzles (30 Puzzles Total).

3-Stage Zero-GPU Pipeline inside each Kaggle 4-core CPU worker (~50 min wall/shard):
  Stage 0: Remote -Werror build of cpp/min_peak_sched/ (+ ASan+UBSan self-test) and cpp/triwalk_v9/.
  Stage 1: Multi-lineage cpp/min_peak_sched/ (init_139057.csv + up to 3 distinct equal-length
           value-set sibling DAGs from Wave 18-21 parent CSVs) -> pick strictly shortest / lowest
           peak_live starting DAG per puzzle.
  Stage 2: Ultra-deep 480s/p Triwalk v9 (--threads 4, 4 waves = 1,920s, 22-parent Memetic Pool,
           proven >=46b ind+mix GO flags keeping 17F and Move 19 soft-reg-cap 52 ON) warm-started
           from Stage 1's best DAG.
  Stage 3: Final cpp/min_peak_sched/ post-polish decompression + Stage-C DCE (45s Tier-1 pk48 /
           20s Tier-2 pk<=47) on Stage 2's output.

STRICT CONCURRENCY & PRIVACY INVARIANTS:
  - ZERO local compilation or solver execution on workstation.
  - EXACTLY 2 existing idle PRIVATE Kaggle 4-core CPU shards (3 + 2 = 5 cap alongside TASK-114):
      * cataluna84/santa-2026-cpu-worker-01 (shard 0, 15 puzzles: 5 pk48 + 10 top-60b)
      * cataluna84/santa-2026-cpu-worker-02 (shard 1, 15 puzzles: 5 pk48 + 10 top-60b)
  - Private dataset: cataluna84/santa-2026-ultra-deep-pk48-30 (server-verified is_private=True).
  - is_private=True, enable_gpu=False, enable_tpu=False, enable_internet=False (0.000h GPU).
  - NEVER modifies store/, submissions/, cpp/triwalk_v9/, or cpp/min_peak_sched/.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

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
from src.verifier import Puzzle, load_puzzles, verify_program

csv.field_size_limit(16 * 1024 * 1024)

DATASET_SLUG = "santa-2026-ultra-deep-pk48-30"
DATASET_TITLE = "Santa 2026 Ultra Deep Pk48 30"
WORKER_SLUGS = (
    "santa-2026-cpu-worker-01",
    "santa-2026-cpu-worker-02",
)
BATCH_ID = "ultra_deep_pk48_30"
NUM_SHARDS = 2
BASE_SEED = 202611500

# Stage budgets (total wall/shard ~50 min, strictly <= 52 min)
S1_TIER1_NO_SIB_SEC = 60.0
S1_TIER1_WITH_SIB_INIT_SEC = 45.0
S1_TIER1_SIB_SEC = 40.0
S1_TIER2_NO_SIB_SEC = 24.0
S1_TIER2_WITH_SIB_INIT_SEC = 20.0
S1_TIER2_SIB_SEC = 14.0
S1_PURE_TOPO_FRAC = 0.62

S2_TW9_SEC_PER_PUZZLE = 480
S2_TW9_FLAGS = [
    "--soft-reg-cap",
    "52",
    "--no-17d",
    "--no-17e",
    "--no-move18",
    "--no-hub-insert",
    "--no-mitm3",
    "--no-internal-lll",
    "--no-midtree-rr",
]

S3_MPS_TIER1_SEC = 45.0
S3_MPS_TIER2_SEC = 20.0
S3_PURE_TOPO_FRAC = 0.62

RUN_DIR = WORKSPACE_ROOT / "runs/kaggle_ultra_deep_pk48_30"
SNAP_DIR = WORKSPACE_ROOT / "kaggle_ops/staging/ultra_deep_pk48_30_snapshot"
GEN_DIR = DEFAULT_GENERATED_DIR / BATCH_ID
INIT_SRC = WORKSPACE_ROOT / "submissions/cleanroom_wave8_current.csv"
INIT_DST = RUN_DIR / "init_frozen.csv"
META_PATH = WORKSPACE_ROOT / "benchmarks/scored_metadata.json"

MAX_HEAD_OPS = 139057
EXPECTED_HEAD_PK48 = 10

# Rich 22-parent Memetic Pool covering all 30 60b cohort puzzles across Waves 16-21
# (every slot verified non-empty with valid programs).
POOL_SPECS_22: List[Tuple[str, List[Path]]] = [
    ("pool_01_init_frozen.csv", [INIT_DST]),
    (
        "pool_02_d3_warm_decomp40.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_d3_warm_decomp40/d3_warm_decomp40_best.csv",
            WORKSPACE_ROOT / "runs/kaggle_d3_warm_collapse40/d3_warm_collapse40_best.csv",
        ],
    ),
    (
        "pool_03_min_peak_sched90.csv",
        [WORKSPACE_ROOT / "runs/kaggle_min_peak_sched90/min_peak_sched90_best.csv"],
    ),
    (
        "pool_04_tpu_deep_bmitm_v2.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_tpu_deep/deep_sweep_best.csv",
            WORKSPACE_ROOT / "runs/kaggle_bmitm_v2/im474_bmitm_v2_60s_best.csv",
        ],
    ),
    (
        "pool_05_v9_t102_decomp84_raw.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_v9_t102_decomp84/v9_t102_decomp84_raw.csv",
            WORKSPACE_ROOT / "runs/kaggle_v9_t102_decomp84/v9_t102_decomp84_best.csv",
        ],
    ),
    (
        "pool_06_v9_t106_t103_tw7.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_v9_t106_decomp150/v9_t106_decomp150_raw.csv",
            WORKSPACE_ROOT / "runs/kaggle_v9_t103_cascade/v9_t103_cascade_raw.csv",
            WORKSPACE_ROOT / "runs/kaggle_v9_stagec_sm_harvest150/v9_stagec_sm_harvest150_raw.csv",
            WORKSPACE_ROOT / "runs/kaggle_v9_bm5_decoupled96/v9_bm5_decoupled96_raw.csv",
            WORKSPACE_ROOT / "runs/kaggle_tw7_indmix474/tw7_indmix474_best.csv",
        ],
    ),
    (
        "pool_07_cpsat_w20_360_best.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_cpsat_w20_360/cpsat_w20_360_best.csv",
            WORKSPACE_ROOT / "runs/kaggle_cpsat_w20_final360/cpsat_w20_final360_best.csv",
        ],
    ),
    (
        "pool_08_cpsat_w11_w20_crossed.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_cpsat_w20_360/cpsat_w20_360_crossed_pool.csv",
            WORKSPACE_ROOT / "runs/kaggle_cpsat_w20_final360/cpsat_w20_final360_crossed_pool.csv",
            WORKSPACE_ROOT / "runs/kaggle_cpsat_w20_unseen360/cpsat_w20_unseen360_crossed_pool.csv",
            WORKSPACE_ROOT / "runs/kaggle_cpsat_wave11/w11_250_cpsat_only.csv",
        ],
    ),
    (
        "pool_09_cold_basin_scale50.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_cold_basin_scale50/cold_basin_scale50_best.csv",
            WORKSPACE_ROOT / "runs/kaggle_cold_basin_v2_bm4_v9_pilot20/cold_basin_pilot20_best.csv",
        ],
    ),
    (
        "pool_10_bm5_lean_56_60b.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_bm5_lean_56_60b/bm5_lean_56_60b_s1.csv",
            WORKSPACE_ROOT / "runs/kaggle_bm5_lean_56_60b/bm5_lean_56_60b_best.csv",
        ],
    ),
    (
        "pool_11_bm5_lean_p2_140.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_bm5_lean_p2_140/bm5_lean_p2_140_best.csv",
            WORKSPACE_ROOT / "runs/kaggle_bm5_lean_40_45b_evo/bm5_lean_40_45b_evo_best.csv",
        ],
    ),
    (
        "pool_12_bm_v5_pilot30.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_bm_v5_pilot30/arm_b_v5.csv",
            WORKSPACE_ROOT / "runs/kaggle_bm_v5_pilot30/arm_a_v4lean.csv",
        ],
    ),
    (
        "pool_13_v9_cascade240.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_v9_cascade240/v9_cascade240_raw.csv",
            WORKSPACE_ROOT / "runs/kaggle_v9_cascade240/v9_cascade240_best.csv",
        ],
    ),
    (
        "pool_14_bm4_v9_flywheel_bm4.csv",
        [WORKSPACE_ROOT / "runs/bm4_v9_flywheel_pk46/bm4_v9_flywheel_pk46_bm4_lean.csv"],
    ),
    (
        "pool_15_bm4_v9_flywheel_tw9.csv",
        [WORKSPACE_ROOT / "runs/bm4_v9_flywheel_pk46/bm4_v9_flywheel_pk46_tw9.csv"],
    ),
    (
        "pool_16_bm_v4_lean_pk46.csv",
        [WORKSPACE_ROOT / "runs/bm_v4_lean_pk46/bm_v4_lean_pk46_bm4_lean.csv"],
    ),
    (
        "pool_17_v9_indmix474_raw.csv",
        [WORKSPACE_ROOT / "runs/kaggle_v9_indmix474/v9_indmix474_raw.csv"],
    ),
    (
        "pool_18_bm3_tw8_60b137_bm3.csv",
        [WORKSPACE_ROOT / "runs/bm3_tw8_60b137/bm3_tw8_60b137_bm3.csv"],
    ),
    (
        "pool_19_tw8_indmix428.csv",
        [WORKSPACE_ROOT / "runs/kaggle_tw8_indmix428/tw8_indmix428_best.csv"],
    ),
    (
        "pool_20_cosynth_gpu_pilot40.csv",
        [
            WORKSPACE_ROOT / "runs/cosynth_gpu_pilot40/cosynth_gpu_pilot40_best.csv",
            WORKSPACE_ROOT / "runs/kaggle_gpu_synth_v2_60b/im137_v2_60b_best.csv",
        ],
    ),
    (
        "pool_21_gpu_synth_v2_cold.csv",
        [WORKSPACE_ROOT / "runs/kaggle_gpu_synth_v2_60b/im137_v2_60b_cold_all.csv"],
    ),
    (
        "pool_22_bmitm_v3_raw.csv",
        [
            WORKSPACE_ROOT / "runs/kaggle_bmitm_v3/im474_bmitm_v3_60s_raw.csv",
            WORKSPACE_ROOT / "runs/bilinear_mitm_v3/bmitm_v3_bench_merged.csv",
        ],
    ),
]


WORKER_RUNNER_SRC = r'''#!/usr/bin/env python3
"""Remote Kaggle 4-core CPU worker for TASK-115: Wave 21 Ultra-Deep 3-Stage Sprint
on 30 heaviest puzzles (15p/shard: 5 pk48 + 10 top-60b).

Stage 0: Remote -Werror compile of cpp/min_peak_sched/ (+ ASan+UBSan test) and cpp/triwalk_v9/.
Stage 1: Multi-lineage cpp/min_peak_sched/ across L0 (init_139057.csv) + up to 3 distinct
         equal-length value-set sibling DAGs per puzzle -> pick strictly best starting DAG.
Stage 2: Ultra-deep 480s/p Triwalk v9 (--threads 4, 22-parent Memetic Pool, >=46b ind+mix GO
         flags keeping 17F and Move 19 soft-reg-cap 52 ON) warm-started from Stage 1 best.
Stage 3: Final cpp/min_peak_sched/ post-polish decompression + Stage-C DCE on Stage 2 best.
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

BASE_SEED = 202611500
S1_TIER1_NO_SIB_SEC = 60.0
S1_TIER1_WITH_SIB_INIT_SEC = 45.0
S1_TIER1_SIB_SEC = 40.0
S1_TIER2_NO_SIB_SEC = 24.0
S1_TIER2_WITH_SIB_INIT_SEC = 20.0
S1_TIER2_SIB_SEC = 14.0
S1_PURE_TOPO_FRAC = 0.62

S2_TW9_SEC_PER_PUZZLE = 480
S2_TW9_FLAGS = [
    "--soft-reg-cap",
    "52",
    "--no-17d",
    "--no-17e",
    "--no-move18",
    "--no-hub-insert",
    "--no-mitm3",
    "--no-internal-lll",
    "--no-midtree-rr",
]

S3_MPS_TIER1_SEC = 45.0
S3_MPS_TIER2_SEC = 20.0
S3_PURE_TOPO_FRAC = 0.62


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


def write_csv_rows(dst: Path, rows: list[tuple[str, str]]) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["id", "program"])
        w.writerows(rows)
    tmp.replace(dst)


def program_len(pstr: str | None) -> int:
    if not pstr:
        return 10**9
    try:
        arr = json.loads(pstr)
        if isinstance(arr, list):
            return len(arr)
    except Exception:
        pass
    return 10**9


def find_scored_puzzles_csv(hint: str | None = None) -> Path:
    if hint and Path(hint).is_file():
        return Path(hint)
    for c in (
        Path("/kaggle/input/competitions/santa-2026/puzzles.csv"),
        Path("/kaggle/input/santa-2026/puzzles.csv"),
    ):
        if c.is_file():
            return c
    for p in Path("/kaggle/input").rglob("puzzles.csv"):
        if p.is_file():
            return p
    raise FileNotFoundError("Could not locate competition puzzles.csv under /kaggle/input")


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


def harvest_triwalk_dir(raw_csv: Path, out_dir: Path, pids: list[str]) -> tuple[dict[str, str], dict | None]:
    cand = load_csv_map(raw_csv)
    for pid in pids:
        jp = out_dir / f"{pid}.json"
        if jp.is_file():
            try:
                obj = json.loads(jp.read_text(encoding="utf-8"))
                prog = obj.get("program")
                if isinstance(prog, list) and obj.get("valid", True):
                    pstr = json.dumps(prog, separators=(",", ":"))
                    if pid not in cand or len(prog) < program_len(cand[pid]):
                        cand[pid] = pstr
            except Exception:
                pass
    summary = None
    sp = out_dir / "summary.json"
    if sp.is_file():
        try:
            summary = json.loads(sp.read_text(encoding="utf-8"))
        except Exception:
            summary = None
    return cand, summary


def main() -> int:
    t_total = time.perf_counter()
    if len(sys.argv) < 2:
        print("Usage: ultra_deep_pk48_30_worker.py <shard_spec.json>", file=sys.stderr)
        return 2

    spec = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    shard_idx = int(spec["shard_index"])
    puzzle_ids = list(spec["puzzle_ids"])
    work_dir = Path(spec["work_dir"])
    output_dir = Path(spec["output_dir"])
    threads = int(spec.get("threads", 4))

    sys.path.insert(0, str(work_dir))
    from src.verifier import load_puzzles, verify_program

    puzzles_csv = find_scored_puzzles_csv(spec.get("puzzles_csv"))
    puzzles = load_puzzles(puzzles_csv)
    output_dir.mkdir(parents=True, exist_ok=True)

    shard_items = json.loads((work_dir / f"shards/shard_{shard_idx:02d}_items.json").read_text(encoding="utf-8"))
    item_by_id = {x["id"]: x for x in shard_items}

    warmstart_csv = work_dir / "warmstart/init_frozen.csv"
    warm_map = load_csv_map(warmstart_csv)

    siblings_manifest = json.loads((work_dir / "siblings/siblings_manifest.json").read_text(encoding="utf-8"))

    init_vr = {}
    for pid in puzzle_ids:
        vr = verify_program(puzzles[pid], warm_map[pid], program_json=warm_map[pid], compute_diagnostics=True)
        if not vr.valid:
            raise RuntimeError(f"Invalid warmstart on {pid}: {vr.error}")
        init_vr[pid] = vr

    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = str(threads)

    # =========================================================================
    # Stage 0: Strict -Werror compilation (+ ASan+UBSan self-test for min_peak_sched)
    # =========================================================================
    mps_bin = work_dir / "min_peak_sched"
    mps_asan_bin = work_dir / "test_min_peak_sched_asan"
    v9_bin = work_dir / "triwalk_v9"

    build_logs = []

    cmd_mps = [
        "g++", "-O3", "-std=c++20", "-march=native", "-pthread",
        "-Wall", "-Wextra", "-Wpedantic", "-Werror",
        "-o", str(mps_bin), "main.cpp",
    ]
    rc1, to1, dt1, out1, err1 = run_subproc(cmd_mps, work_dir / "cpp/min_peak_sched", env, timeout_sec=300)
    build_logs.append(f"$ {' '.join(cmd_mps)}\nrc={rc1} to={to1} dt={dt1}s\n{out1}\n{err1}\n")

    cmd_mps_asan = [
        "g++", "-O1", "-g", "-std=c++20", "-pthread",
        "-fsanitize=address,undefined", "-fno-omit-frame-pointer",
        "-Wall", "-Wextra", "-Wpedantic", "-Werror",
        "-o", str(mps_asan_bin), "test_min_peak_sched.cpp",
    ]
    rc2, to2, dt2, out2, err2 = run_subproc(cmd_mps_asan, work_dir / "cpp/min_peak_sched", env, timeout_sec=300)
    build_logs.append(f"$ {' '.join(cmd_mps_asan)}\nrc={rc2} to={to2} dt={dt2}s\n{out2}\n{err2}\n")

    rc3, to3, dt3, out3, err3 = (1, False, 0.0, "", "skipped")
    if rc2 == 0 and not to2:
        rc3, to3, dt3, out3, err3 = run_subproc([str(mps_asan_bin)], work_dir / "cpp/min_peak_sched", env, timeout_sec=180)
        build_logs.append(f"$ {mps_asan_bin}\nrc={rc3} to={to3} dt={dt3}s\n{out3}\n{err3}\n")

    cmd_v9 = [
        "g++", "-O3", "-std=c++20", "-march=native", "-fopenmp", "-pthread",
        "-Wall", "-Wextra", "-Wpedantic", "-Werror",
        "-o", str(v9_bin), "triwalk_cli.cpp",
    ]
    rc4, to4, dt4, out4, err4 = run_subproc(cmd_v9, work_dir / "cpp/triwalk_v9", env, timeout_sec=300)
    build_logs.append(f"$ {' '.join(cmd_v9)}\nrc={rc4} to={to4} dt={dt4}s\n{out4}\n{err4}\n")

    (output_dir / f"shard_{shard_idx:02d}_build.log").write_text("\n".join(build_logs), encoding="utf-8")
    print(
        f"[Stage 0 s{shard_idx:02d}] mps={rc1}({dt1}s) mps_asan_build={rc2}({dt2}s) "
        f"mps_asan_run={rc3}({dt3}s) tw9={rc4}({dt4}s)",
        flush=True,
    )
    if any(r != 0 for r in (rc1, rc2, rc3, rc4)) or any((to1, to2, to3, to4)):
        print("\n".join(build_logs)[-4000:], flush=True)
        raise RuntimeError(f"Stage 0 build/test failed: rcs={(rc1, rc2, rc3, rc4)}")

    # =========================================================================
    # Stage 1: Multi-Lineage min_peak_sched (L0 init + up to 3 distinct value-set siblings)
    # =========================================================================
    t_s1 = time.perf_counter()
    s1_best_map: dict[str, str] = {}
    s1_best_vr: dict[str, object] = {}
    s1_per_puzzle: list[dict] = []
    s1_log_lines: list[str] = []

    for p_idx, pid in enumerate(puzzle_ids):
        it = item_by_id[pid]
        is_tier1 = (it["tier"] == "tier1_pk48")
        sibs = siblings_manifest.get(pid, [])
        n_sibs = len(sibs)

        if is_tier1:
            l0_sec = S1_TIER1_WITH_SIB_INIT_SEC if n_sibs > 0 else S1_TIER1_NO_SIB_SEC
            sib_sec = S1_TIER1_SIB_SEC
        else:
            l0_sec = S1_TIER2_WITH_SIB_INIT_SEC if n_sibs > 0 else S1_TIER2_NO_SIB_SEC
            sib_sec = S1_TIER2_SIB_SEC

        # Build list of (lineage_tag, source_label, input_csv_path, budget_sec)
        lineages: list[tuple[str, str, Path, float]] = [
            ("L0_init", "init_frozen.csv", warmstart_csv, l0_sec),
        ]
        for s_idx, s_meta in enumerate(sibs, start=1):
            sib_csv = work_dir / "siblings" / s_meta["file"]
            lineages.append((f"L{s_idx}_sib", s_meta["source"], sib_csv, sib_sec))

        # Baseline candidate is L0 init before running Stage 1
        best_prog = warm_map[pid]
        best_vr = init_vr[pid]
        best_tie = (best_vr.length, best_vr.peak_live_regs, 10**9, 10**18)
        best_lineage = "L0_init_unmodified"
        best_lineage_src = "init_frozen.csv"
        lineage_runs = []

        for l_idx, (l_tag, l_src, l_csv, l_sec) in enumerate(lineages):
            out_c = work_dir / f"s1_{pid}_{l_tag}.csv"
            out_j = work_dir / f"s1_{pid}_{l_tag}.json"
            l_seed = BASE_SEED + 1000 + shard_idx * 100 + p_idx * 7 + l_idx
            cmd = [
                str(mps_bin),
                "--puzzles", str(puzzles_csv),
                "--init", str(l_csv),
                "--ids", pid,
                "--out-csv", str(out_c),
                "--out-json", str(out_j),
                "--seconds-tier1", f"{l_sec:.1f}",
                "--seconds-tier2", f"{l_sec:.1f}",
                "--pure-topo-frac", f"{S1_PURE_TOPO_FRAC:.2f}",
                "--threads", str(threads),
                "--seed", str(l_seed),
            ]
            rc, to, dt, out, err = run_subproc(cmd, work_dir, env, timeout_sec=int(l_sec * 3 + 120))
            s1_log_lines.append(f"[{pid} {l_tag} ({l_src}) {l_sec:.0f}s] rc={rc} to={to} dt={dt}s\n{out.strip()}\n")
            rec_info = {
                "lineage": l_tag,
                "source": l_src,
                "budget_sec": l_sec,
                "rc": rc,
                "timed_out": to,
                "elapsed_sec": dt,
            }
            if rc == 0 and out_c.is_file() and out_j.is_file():
                cm = load_csv_map(out_c)
                jm = json.loads(out_j.read_text(encoding="utf-8"))
                jrow = (jm.get("results") or [{}])[0]
                rec_info.update({
                    "init_ops": jrow.get("init_ops"),
                    "final_ops": jrow.get("final_ops"),
                    "init_peak": jrow.get("init_peak"),
                    "stage_a_peak": jrow.get("stage_a_peak"),
                    "pure_topo_peak": jrow.get("pure_topo_peak"),
                    "final_peak": jrow.get("final_peak"),
                    "final_steps_at_peak": jrow.get("final_steps_at_peak"),
                    "final_sum_live": jrow.get("final_sum_live"),
                    "dedup_saved_ops": jrow.get("dedup_saved_ops", 0),
                    "dce_saved_ops": jrow.get("dce_saved_ops", 0),
                    "rewire_accepts": jrow.get("rewire_accepts", 0),
                    "accepted": jrow.get("accepted", False),
                })
                cand_p = cm.get(pid)
                if cand_p:
                    cvr = verify_program(puzzles[pid], cand_p, program_json=cand_p, compute_diagnostics=True)
                    rec_info["verified_valid"] = cvr.valid
                    if cvr.valid:
                        st_pk = int(jrow.get("final_steps_at_peak", 10**9))
                        sm_lv = int(jrow.get("final_sum_live", 10**18))
                        cand_tie = (cvr.length, cvr.peak_live_regs, st_pk, sm_lv)
                        # Strict monotone vs init_vr[pid]: never allow ops > init_ops,
                        # and if ops == init_ops never allow peak > init_peak.
                        monotone_ok = (
                            cvr.length < init_vr[pid].length
                            or (cvr.length == init_vr[pid].length and cvr.peak_live_regs <= init_vr[pid].peak_live_regs)
                        )
                        if monotone_ok and cand_tie < best_tie:
                            best_prog = cand_p
                            best_vr = cvr
                            best_tie = cand_tie
                            best_lineage = l_tag
                            best_lineage_src = l_src
            lineage_runs.append(rec_info)

        s1_best_map[pid] = best_prog
        s1_best_vr[pid] = best_vr
        s1_rec = {
            "id": pid,
            "tier": it["tier"],
            "n_siblings": n_sibs,
            "init_ops": init_vr[pid].length,
            "init_peak": init_vr[pid].peak_live_regs,
            "s1_ops": best_vr.length,
            "s1_peak": best_vr.peak_live_regs,
            "s1_delta_ops": best_vr.length - init_vr[pid].length,
            "s1_delta_peak": best_vr.peak_live_regs - init_vr[pid].peak_live_regs,
            "winning_lineage": best_lineage,
            "winning_source": best_lineage_src,
            "sibling_won": best_lineage.startswith("L") and not best_lineage.startswith("L0"),
            "lineages": lineage_runs,
        }
        s1_per_puzzle.append(s1_rec)
        print(
            f"[Stage 1 s{shard_idx:02d} {p_idx+1:2d}/{len(puzzle_ids)}] {pid} "
            f"ops={init_vr[pid].length}->{best_vr.length}({best_vr.length - init_vr[pid].length:+d}) "
            f"pk={init_vr[pid].peak_live_regs}->{best_vr.peak_live_regs}({best_vr.peak_live_regs - init_vr[pid].peak_live_regs:+d}) "
            f"sibs={n_sibs} winner={best_lineage}",
            flush=True,
        )

    s1_elapsed = round(time.perf_counter() - t_s1, 2)
    s1_csv = output_dir / f"shard_{shard_idx:02d}_stage1_best.csv"
    write_csv_rows(s1_csv, [(pid, s1_best_map[pid]) for pid in puzzle_ids])
    (output_dir / f"shard_{shard_idx:02d}_stage1.log").write_text("\n".join(s1_log_lines), encoding="utf-8")
    s1_summary = {
        "elapsed_sec": s1_elapsed,
        "init_total_ops": sum(init_vr[pid].length for pid in puzzle_ids),
        "s1_total_ops": sum(s1_best_vr[pid].length for pid in puzzle_ids),
        "s1_delta_ops": sum(s1_best_vr[pid].length - init_vr[pid].length for pid in puzzle_ids),
        "init_pk48": sum(1 for pid in puzzle_ids if init_vr[pid].peak_live_regs == 48),
        "s1_pk48": sum(1 for pid in puzzle_ids if s1_best_vr[pid].peak_live_regs == 48),
        "sibling_wins": sum(1 for r in s1_per_puzzle if r["sibling_won"]),
        "per_puzzle": s1_per_puzzle,
    }
    (output_dir / f"shard_{shard_idx:02d}_stage1_stats.json").write_text(
        json.dumps(s1_summary, indent=2) + "\n", encoding="utf-8",
    )
    print(
        f"[Stage 1 s{shard_idx:02d} DONE] dt={s1_elapsed}s "
        f"ops={s1_summary['init_total_ops']}->{s1_summary['s1_total_ops']}({s1_summary['s1_delta_ops']:+d}) "
        f"pk48={s1_summary['init_pk48']}->{s1_summary['s1_pk48']} sib_wins={s1_summary['sibling_wins']}",
        flush=True,
    )

    # =========================================================================
    # Stage 2: Ultra-Deep 480s/p Triwalk v9 (22-parent pool, 4 threads, >=46b GO flags)
    # =========================================================================
    t_s2 = time.perf_counter()
    pool_files = sorted((work_dir / "pools").glob("pool_*.csv"))
    if len(pool_files) != 22:
        raise RuntimeError(f"Expected 22 pool CSVs under {work_dir / 'pools'}, found {len(pool_files)}")
    pool_csvs_arg = ",".join(str(p) for p in pool_files)

    # Sort descending by init_len so longest puzzles start in Wave 1 of 4-thread OpenMP pool
    s2_items = sorted(shard_items, key=lambda x: (-int(s1_best_vr[x["id"]].length), x["id"]))
    s2_ids_json = work_dir / f"s2_{shard_idx:02d}_ids.json"
    s2_ids_json.write_text(
        json.dumps([{"id": x["id"], "family": x["family"]} for x in s2_items], indent=2) + "\n",
        encoding="utf-8",
    )
    s2_dir = work_dir / f"s2_{shard_idx:02d}_tw9_dir"
    s2_dir.mkdir(parents=True, exist_ok=True)
    s2_raw_csv = work_dir / f"s2_{shard_idx:02d}_tw9_raw.csv"
    s2_seed = BASE_SEED + 2000 + shard_idx

    s2_cmd = [
        str(v9_bin),
        "--puzzles", str(puzzles_csv),
        "--init", str(s1_csv),
        "--ids", str(s2_ids_json),
        "--seconds-per-puzzle", str(S2_TW9_SEC_PER_PUZZLE),
        "--threads", str(threads),
        "--seed", str(s2_seed),
        "--pool-csvs", pool_csvs_arg,
        "--out-dir", str(s2_dir),
        "--out-csv", str(s2_raw_csv),
    ] + list(S2_TW9_FLAGS)

    expected_s2_wall = ((len(puzzle_ids) + threads - 1) // threads) * S2_TW9_SEC_PER_PUZZLE
    print(
        f"[Stage 2 s{shard_idx:02d}] Triwalk v9 n={len(puzzle_ids)} sec/p={S2_TW9_SEC_PER_PUZZLE} "
        f"threads={threads} pools={len(pool_files)} seed={s2_seed} est_wall={expected_s2_wall}s",
        flush=True,
    )
    s2_rc, s2_to, s2_dt, s2_out, s2_err = run_subproc(
        s2_cmd, work_dir, env, timeout_sec=max(4200, expected_s2_wall * 2 + 1200)
    )
    (output_dir / f"shard_{shard_idx:02d}_stage2_tw9.log").write_text(
        f"$ {' '.join(s2_cmd)}\nrc={s2_rc} timed_out={s2_to} elapsed={s2_dt}s\n\n=== STDOUT ===\n{s2_out}\n\n=== STDERR ===\n{s2_err}\n",
        encoding="utf-8",
    )

    s2_cand, s2_tw9_sum = harvest_triwalk_dir(s2_raw_csv, s2_dir, puzzle_ids)
    if s2_tw9_sum is not None:
        (output_dir / f"shard_{shard_idx:02d}_stage2_tw9_summary.json").write_text(
            json.dumps(s2_tw9_sum, indent=2) + "\n", encoding="utf-8",
        )

    s2_best_map: dict[str, str] = {}
    s2_best_vr: dict[str, object] = {}
    s2_raw_rows: list[tuple[str, str]] = []
    s2_per_puzzle: list[dict] = []
    s2_invalid_blocked = 0
    s2_regressed_blocked = 0

    for pid in puzzle_ids:
        b1_p = s1_best_map[pid]
        b1_vr = s1_best_vr[pid]
        cp = s2_cand.get(pid)
        s2_raw_rows.append((pid, cp if cp is not None else b1_p))

        chosen_p = b1_p
        chosen_vr = b1_vr
        s2_status = "fallback"
        if cp is not None:
            cvr = verify_program(puzzles[pid], cp, program_json=cp, compute_diagnostics=True)
            if not cvr.valid:
                s2_invalid_blocked += 1
                s2_status = "invalid_blocked"
            elif cvr.length < b1_vr.length:
                chosen_p = cp
                chosen_vr = cvr
                s2_status = "improved_ops"
            elif cvr.length == b1_vr.length:
                if cvr.peak_live_regs < b1_vr.peak_live_regs:
                    chosen_p = cp
                    chosen_vr = cvr
                    s2_status = "tied_lower_peak"
                else:
                    s2_status = "tied"
            else:
                s2_regressed_blocked += 1
                s2_status = "regressed_blocked"

        s2_best_map[pid] = chosen_p
        s2_best_vr[pid] = chosen_vr
        s2_per_puzzle.append({
            "id": pid,
            "s1_ops": b1_vr.length,
            "s1_peak": b1_vr.peak_live_regs,
            "s2_ops": chosen_vr.length,
            "s2_peak": chosen_vr.peak_live_regs,
            "s2_delta_ops": chosen_vr.length - b1_vr.length,
            "s2_delta_peak": chosen_vr.peak_live_regs - b1_vr.peak_live_regs,
            "status": s2_status,
        })

    s2_elapsed = round(time.perf_counter() - t_s2, 2)
    s2_csv = output_dir / f"shard_{shard_idx:02d}_stage2_best.csv"
    write_csv_rows(s2_csv, [(pid, s2_best_map[pid]) for pid in puzzle_ids])
    write_csv_rows(output_dir / f"shard_{shard_idx:02d}_stage2_raw.csv", s2_raw_rows)

    s2_summary = {
        "rc": s2_rc,
        "timed_out": s2_to,
        "elapsed_sec": s2_elapsed,
        "seed": s2_seed,
        "pools_used": [p.name for p in pool_files],
        "s1_total_ops": sum(s1_best_vr[pid].length for pid in puzzle_ids),
        "s2_total_ops": sum(s2_best_vr[pid].length for pid in puzzle_ids),
        "s2_delta_ops": sum(s2_best_vr[pid].length - s1_best_vr[pid].length for pid in puzzle_ids),
        "s1_pk48": sum(1 for pid in puzzle_ids if s1_best_vr[pid].peak_live_regs == 48),
        "s2_pk48": sum(1 for pid in puzzle_ids if s2_best_vr[pid].peak_live_regs == 48),
        "invalid_blocked": s2_invalid_blocked,
        "regressed_blocked": s2_regressed_blocked,
        "tw9_summary": s2_tw9_sum,
        "per_puzzle": s2_per_puzzle,
    }
    (output_dir / f"shard_{shard_idx:02d}_stage2_stats.json").write_text(
        json.dumps(s2_summary, indent=2) + "\n", encoding="utf-8",
    )
    print(
        f"[Stage 2 s{shard_idx:02d} DONE] rc={s2_rc} to={s2_to} dt={s2_elapsed}s "
        f"ops={s2_summary['s1_total_ops']}->{s2_summary['s2_total_ops']}({s2_summary['s2_delta_ops']:+d}) "
        f"pk48={s2_summary['s1_pk48']}->{s2_summary['s2_pk48']}",
        flush=True,
    )

    # =========================================================================
    # Stage 3: Final min_peak_sched Post-Polish Decompression + Stage-C DCE
    # =========================================================================
    t_s3 = time.perf_counter()
    s3_raw_csv = work_dir / f"s3_{shard_idx:02d}_mps.csv"
    s3_raw_json = work_dir / f"s3_{shard_idx:02d}_mps.json"
    s3_seed = BASE_SEED + 3000 + shard_idx

    s3_cmd = [
        str(mps_bin),
        "--puzzles", str(puzzles_csv),
        "--init", str(s2_csv),
        "--ids", ",".join(puzzle_ids),
        "--out-csv", str(s3_raw_csv),
        "--out-json", str(s3_raw_json),
        "--seconds-tier1", f"{S3_MPS_TIER1_SEC:.1f}",
        "--seconds-tier2", f"{S3_MPS_TIER2_SEC:.1f}",
        "--pure-topo-frac", f"{S3_PURE_TOPO_FRAC:.2f}",
        "--threads", str(threads),
        "--seed", str(s3_seed),
    ]
    print(
        f"[Stage 3 s{shard_idx:02d}] min_peak_sched n={len(puzzle_ids)} "
        f"t1={S3_MPS_TIER1_SEC:.0f}s t2={S3_MPS_TIER2_SEC:.0f}s seed={s3_seed}",
        flush=True,
    )
    s3_rc, s3_to, s3_dt, s3_out, s3_err = run_subproc(s3_cmd, work_dir, env, timeout_sec=1800)
    (output_dir / f"shard_{shard_idx:02d}_stage3_mps.log").write_text(
        f"$ {' '.join(s3_cmd)}\nrc={s3_rc} timed_out={s3_to} elapsed={s3_dt}s\n\n=== STDOUT ===\n{s3_out}\n\n=== STDERR ===\n{s3_err}\n",
        encoding="utf-8",
    )

    s3_cand = load_csv_map(s3_raw_csv) if s3_raw_csv.is_file() else {}
    s3_mps_json = json.loads(s3_raw_json.read_text(encoding="utf-8")) if s3_raw_json.is_file() else {}
    s3_mps_by_id = {r["id"]: r for r in (s3_mps_json.get("results") or [])}

    final_map: dict[str, str] = {}
    final_vr: dict[str, object] = {}
    s3_per_puzzle: list[dict] = []
    final_rows: list[tuple[str, str]] = []

    for pid in puzzle_ids:
        b2_p = s2_best_map[pid]
        b2_vr = s2_best_vr[pid]
        cp = s3_cand.get(pid)
        chosen_p = b2_p
        chosen_vr = b2_vr
        s3_status = "tied"
        if cp is not None:
            cvr = verify_program(puzzles[pid], cp, program_json=cp, compute_diagnostics=True)
            if cvr.valid and (
                cvr.length < b2_vr.length
                or (cvr.length == b2_vr.length and cvr.peak_live_regs < b2_vr.peak_live_regs)
            ):
                chosen_p = cp
                chosen_vr = cvr
                s3_status = "improved_ops" if cvr.length < b2_vr.length else "decompressed"
        final_map[pid] = chosen_p
        final_vr[pid] = chosen_vr
        final_rows.append((pid, chosen_p))
        mr = s3_mps_by_id.get(pid, {})
        s3_per_puzzle.append({
            "id": pid,
            "s2_ops": b2_vr.length,
            "s2_peak": b2_vr.peak_live_regs,
            "s3_ops": chosen_vr.length,
            "s3_peak": chosen_vr.peak_live_regs,
            "s3_delta_ops": chosen_vr.length - b2_vr.length,
            "s3_delta_peak": chosen_vr.peak_live_regs - b2_vr.peak_live_regs,
            "dedup_saved_ops": mr.get("dedup_saved_ops", 0),
            "dce_saved_ops": mr.get("dce_saved_ops", 0),
            "rewire_accepts": mr.get("rewire_accepts", 0),
            "status": s3_status,
        })

    s3_elapsed = round(time.perf_counter() - t_s3, 2)
    write_csv_rows(output_dir / f"shard_{shard_idx:02d}_best.csv", final_rows)
    s3_summary = {
        "rc": s3_rc,
        "timed_out": s3_to,
        "elapsed_sec": s3_elapsed,
        "seed": s3_seed,
        "s2_total_ops": sum(s2_best_vr[pid].length for pid in puzzle_ids),
        "s3_total_ops": sum(final_vr[pid].length for pid in puzzle_ids),
        "s3_delta_ops": sum(final_vr[pid].length - s2_best_vr[pid].length for pid in puzzle_ids),
        "s2_pk48": sum(1 for pid in puzzle_ids if s2_best_vr[pid].peak_live_regs == 48),
        "s3_pk48": sum(1 for pid in puzzle_ids if final_vr[pid].peak_live_regs == 48),
        "per_puzzle": s3_per_puzzle,
    }
    (output_dir / f"shard_{shard_idx:02d}_stage3_stats.json").write_text(
        json.dumps(s3_summary, indent=2) + "\n", encoding="utf-8",
    )

    init_tot = sum(init_vr[pid].length for pid in puzzle_ids)
    s1_tot = sum(s1_best_vr[pid].length for pid in puzzle_ids)
    s2_tot = sum(s2_best_vr[pid].length for pid in puzzle_ids)
    s3_tot = sum(final_vr[pid].length for pid in puzzle_ids)

    stats = {
        "shard_index": shard_idx,
        "puzzle_count": len(puzzle_ids),
        "build_sec": {"mps": dt1, "mps_asan_build": dt2, "mps_asan_run": dt3, "tw9": dt4},
        "init_total_ops": init_tot,
        "s1_total_ops": s1_tot,
        "s2_total_ops": s2_tot,
        "best_total_ops": s3_tot,
        "delta_ops": s3_tot - init_tot,
        "stage_deltas_ops": {
            "stage1_mps": s1_tot - init_tot,
            "stage2_tw9": s2_tot - s1_tot,
            "stage3_mps": s3_tot - s2_tot,
        },
        "stage_pk48": {
            "init": sum(1 for pid in puzzle_ids if init_vr[pid].peak_live_regs == 48),
            "stage1": sum(1 for pid in puzzle_ids if s1_best_vr[pid].peak_live_regs == 48),
            "stage2": sum(1 for pid in puzzle_ids if s2_best_vr[pid].peak_live_regs == 48),
            "stage3": sum(1 for pid in puzzle_ids if final_vr[pid].peak_live_regs == 48),
        },
        "improved_puzzles": sum(1 for pid in puzzle_ids if final_vr[pid].length < init_vr[pid].length),
        "lower_peak_ties": sum(
            1 for pid in puzzle_ids
            if final_vr[pid].length == init_vr[pid].length and final_vr[pid].peak_live_regs < init_vr[pid].peak_live_regs
        ),
        "stage_elapsed_sec": {
            "stage1_mps": s1_elapsed,
            "stage2_tw9": s2_elapsed,
            "stage3_mps": s3_elapsed,
        },
        "rc": {"stage2_tw9": s2_rc, "stage3_mps": s3_rc},
        "total_elapsed_sec": round(time.perf_counter() - t_total, 2),
    }
    (output_dir / f"shard_{shard_idx:02d}_stats.json").write_text(
        json.dumps(stats, indent=2) + "\n", encoding="utf-8",
    )
    print(
        f"[DONE s{shard_idx:02d}] ops={init_tot}->{s1_tot}->{s2_tot}->{s3_tot} (net {s3_tot - init_tot:+d}) "
        f"pk48={stats['stage_pk48']['init']}->{stats['stage_pk48']['stage1']}->"
        f"{stats['stage_pk48']['stage2']}->{stats['stage_pk48']['stage3']} "
        f"imp={stats['improved_puzzles']} lower_pk={stats['lower_peak_ties']} "
        f"elapsed={stats['total_elapsed_sec']}s",
        flush=True,
    )
    return 0 if (s2_rc == 0 and s3_rc == 0 and not s2_to and not s3_to) else 1


if __name__ == "__main__":
    raise SystemExit(main())
'''


def _load_csv_filtered(path: Path, allowed: set[str] | None = None) -> Dict[str, str]:
    out: Dict[str, str] = {}
    with path.open("r", encoding="utf-8", newline="") as f:
        r = csv.reader(f)
        hdr = next(r, None)
        if not hdr or hdr[:2] != ["id", "program"]:
            return out
        for row in r:
            if len(row) >= 2:
                pid = row[0].strip()
                if pid and (allowed is None or pid in allowed):
                    out[pid] = row[1].strip()
    return out


def _write_csv_map(dst: Path, rows: List[Tuple[str, str]]) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    with dst.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["id", "program"])
        w.writerows(rows)


def canonical_value_set_sig(pz: Puzzle, prog_json: str) -> str:
    ops = json.loads(prog_json)
    regs: List[int] = [0] * pz.registers
    for idx, sv in enumerate(pz.starting_values):
        regs[idx] = sv
    vals = []
    for op, i, j, d in ops:
        if op == "+":
            v = regs[i] + regs[j]
        elif op == "-":
            v = regs[i] - regs[j]
        elif op == "*":
            v = regs[i] * regs[j]
        elif op == "/":
            v = regs[i] // regs[j]
        else:
            raise ValueError(f"Unknown op {op}")
        regs[d] = v
        vals.append(v)
    return hashlib.sha1(json.dumps(sorted(set(vals))).encode("utf-8")).hexdigest()[:16]


def discover_equal_length_siblings(
    cohort_items: List[dict],
    puzzles: Dict[str, Puzzle],
    init_map: Dict[str, str],
    out_dir: Path,
    max_per_puzzle: int = 3,
) -> Dict[str, List[dict]]:
    """Scan Wave 18-21 parent CSVs under runs/ for up to 3 distinct equal-length
    value-set sibling DAGs per cohort puzzle."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for old_f in out_dir.glob("sib_*.csv"):
        old_f.unlink()

    cohort_ids = {x["id"] for x in cohort_items}
    init_ops = {x["id"]: int(x["init_len"]) for x in cohort_items}
    init_vsig = {pid: canonical_value_set_sig(puzzles[pid], init_map[pid]) for pid in cohort_ids}

    # Scan run-level CSVs first (preferring newer Wave 18-21 runs over shard subfiles)
    all_csvs = sorted(
        (WORKSPACE_ROOT / "runs").rglob("*.csv"),
        key=lambda p: (len(p.parts), -p.stat().st_mtime, str(p)),
    )

    # pid -> {vsig: (peak_live, rel_source, prog_str)}
    cands: Dict[str, Dict[str, Tuple[int, str, str]]] = defaultdict(dict)

    for cf in all_csvs:
        rel = str(cf.relative_to(WORKSPACE_ROOT))
        if "dataset_snapshot" in rel or "ultra_deep_pk48_30" in rel:
            continue
        try:
            m = _load_csv_filtered(cf, allowed=cohort_ids)
        except Exception:
            continue
        for pid, pstr in m.items():
            try:
                arr = json.loads(pstr)
                if not isinstance(arr, list) or len(arr) != init_ops[pid]:
                    continue
            except Exception:
                continue
            vr = verify_program(puzzles[pid], pstr, program_json=pstr, compute_diagnostics=True)
            if not vr.valid or vr.length != init_ops[pid]:
                continue
            vsig = canonical_value_set_sig(puzzles[pid], pstr)
            if vsig == init_vsig[pid]:
                continue
            prev = cands[pid].get(vsig)
            if prev is None or vr.peak_live_regs < prev[0]:
                cands[pid][vsig] = (vr.peak_live_regs, rel, pstr)

    manifest: Dict[str, List[dict]] = {}
    total_sibs = 0
    for it in cohort_items:
        pid = it["id"]
        entries = sorted(cands[pid].items(), key=lambda kv: (kv[1][0], kv[1][1]))[:max_per_puzzle]
        sib_list = []
        for idx, (vsig, (pk, rel, pstr)) in enumerate(entries, start=1):
            fname = f"sib_{pid}_L{idx}.csv"
            _write_csv_map(out_dir / fname, [(pid, pstr)])
            sib_list.append({
                "lineage": f"L{idx}_sib",
                "file": fname,
                "source": rel,
                "vset_sig": vsig,
                "init_ops": init_ops[pid],
                "init_peak": pk,
            })
            total_sibs += 1
        manifest[pid] = sib_list

    (out_dir / "siblings_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    n_puz_with_sibs = sum(1 for v in manifest.values() if v)
    print(
        f"[SIBLINGS] Curated {total_sibs} distinct equal-length value-set sibling DAGs "
        f"across {n_puz_with_sibs}/{len(cohort_items)} cohort puzzles (max {max_per_puzzle}/puzzle).",
        flush=True,
    )
    return manifest


def curate_pools(
    pool_specs: List[Tuple[str, List[Path]]],
    out_dir: Path,
    allowed_ids: set[str],
    puzzles: Dict[str, Puzzle],
    init_map: Dict[str, str],
) -> List[dict]:
    out_dir.mkdir(parents=True, exist_ok=True)
    for old_f in out_dir.glob("pool_*.csv"):
        old_f.unlink()

    summaries = []
    parent_counts: Counter[str] = Counter()
    distinct_parent_sets: Dict[str, set[str]] = {pid: set() for pid in allowed_ids}
    for dst_name, src_list in pool_specs:
        merged: Dict[str, str] = {}
        merged_len: Dict[str, int] = {}
        used_sources = []
        for sp in src_list:
            if not sp.is_file():
                raise FileNotFoundError(f"Missing required pool source for {dst_name}: {sp}")
            used_sources.append(str(sp.relative_to(WORKSPACE_ROOT)))
            m = _load_csv_filtered(sp, allowed=allowed_ids)
            for pid, pstr in m.items():
                vr = verify_program(puzzles[pid], pstr, program_json=pstr)
                if not vr.valid:
                    raise RuntimeError(f"Invalid program in pool {dst_name} ({sp}) for {pid}: {vr.error}")
                is_better = (
                    pid not in merged
                    or vr.length < merged_len[pid]
                    or (
                        vr.length == merged_len[pid]
                        and merged[pid] == init_map[pid]
                        and pstr != init_map[pid]
                    )
                )
                if is_better:
                    merged[pid] = pstr
                    merged_len[pid] = vr.length
        if not merged:
            raise RuntimeError(f"Pool {dst_name} has 0 overlapping rows for the 30-puzzle cohort!")
        rows = [(pid, merged[pid]) for pid in sorted(merged.keys())]
        out_p = out_dir / dst_name
        _write_csv_map(out_p, rows)
        diff_from_init = sum(1 for pid, prog in rows if prog != init_map[pid])
        for pid, prog in rows:
            parent_counts[pid] += 1
            distinct_parent_sets[pid].add(prog)
        summaries.append({
            "file": dst_name,
            "sources": used_sources,
            "rows": len(rows),
            "diff_from_init": diff_from_init,
            "bytes": out_p.stat().st_size,
        })
    min_parents = min(parent_counts[pid] for pid in allowed_ids)
    min_distinct = min(len(distinct_parent_sets[pid]) for pid in allowed_ids)
    mean_distinct = round(sum(len(distinct_parent_sets[pid]) for pid in allowed_ids) / len(allowed_ids), 2)
    print(
        f"[POOLS] {len(summaries)} parents curated: "
        f"min_pool_entries/puzzle={min_parents}, min_distinct_DAGs={min_distinct}, "
        f"mean_distinct_DAGs={mean_distinct}",
        flush=True,
    )
    return summaries


def estimate_stage1_sec(item: dict, n_sibs: int) -> float:
    if item["tier"] == "tier1_pk48":
        if n_sibs > 0:
            return S1_TIER1_WITH_SIB_INIT_SEC + n_sibs * S1_TIER1_SIB_SEC
        return S1_TIER1_NO_SIB_SEC
    if n_sibs > 0:
        return S1_TIER2_WITH_SIB_INIT_SEC + n_sibs * S1_TIER2_SIB_SEC
    return S1_TIER2_NO_SIB_SEC


def stage_all() -> dict[str, Any]:
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    shards_dir = RUN_DIR / "shards"
    shards_dir.mkdir(parents=True, exist_ok=True)

    # 1. Freeze verified store head -> runs/kaggle_ultra_deep_pk48_30/init_139057.csv
    if not INIT_SRC.is_file():
        raise FileNotFoundError(f"Missing store head CSV: {INIT_SRC}")
    shutil.copy2(INIT_SRC, INIT_DST)
    init_map = _load_csv_filtered(INIT_DST)
    assert len(init_map) == 1000, f"Expected 1000 scored rows, got {len(init_map)}"

    puzzles = load_puzzles(WORKSPACE_ROOT / "data/puzzles.csv")
    meta = json.loads(META_PATH.read_text(encoding="utf-8"))["puzzles"]

    total_1000 = 0
    max_len_1000 = 0
    tier1_items: List[dict] = []
    tier2_pool: List[dict] = []

    for pid in sorted(init_map.keys()):
        pz = puzzles[pid]
        pstr = init_map[pid]
        vr = verify_program(pz, pstr, program_json=pstr, compute_diagnostics=True)
        if not vr.valid:
            raise RuntimeError(f"Invalid init program on {pid}: {vr.error}")
        total_1000 += vr.length
        max_len_1000 = max(max_len_1000, vr.length)
        fam = meta[pid]["predicted_family"]
        bits = max(pz.targets).bit_length()
        ceil_ratio = max(pz.targets) / float(pz.value_limit)
        nt = len(set(pz.targets))
        rec = {
            "id": pid,
            "family": fam,
            "bits": bits,
            "ceiling_ratio": round(ceil_ratio, 6),
            "ceiling_band": meta[pid].get("ceiling_band", "?"),
            "n_targets": nt,
            "init_len": vr.length,
            "ops_per_target": round(vr.length / max(1, nt), 4),
            "init_peak": vr.peak_live_regs,
            "pk48": bool(vr.peak_live_regs == 48),
        }
        if vr.peak_live_regs == 48:
            rec["tier"] = "tier1_pk48"
            tier1_items.append(rec)
        elif fam in ("independent", "mixed") and 56 <= bits <= 60:
            rec["tier"] = "tier2_top20_60b"
            tier2_pool.append(rec)

    assert total_1000 <= MAX_HEAD_OPS, f"Expected <= {MAX_HEAD_OPS} ops, got {total_1000}"
    assert len(tier1_items) == EXPECTED_HEAD_PK48, f"Expected {EXPECTED_HEAD_PK48} pk48 puzzles, got {len(tier1_items)}"

    tier1_items.sort(key=lambda x: (-x["init_len"], -x["bits"], x["id"]))
    tier2_pool.sort(key=lambda x: (-x["init_len"], -x["bits"], x["id"]))
    tier2_items = tier2_pool[:20]

    cohort_items = tier1_items + tier2_items
    target_set = {x["id"] for x in cohort_items}
    assert len(cohort_items) == 30 and len(target_set) == 30

    # 2. Discover up to 3 distinct equal-length value-set sibling DAGs per puzzle
    siblings_manifest = discover_equal_length_siblings(
        cohort_items, puzzles, init_map, RUN_DIR / "siblings", max_per_puzzle=3
    )
    for it in cohort_items:
        it["n_siblings"] = len(siblings_manifest[it["id"]])
        it["est_s1_sec"] = estimate_stage1_sec(it, it["n_siblings"])

    # 3. Curate & strictly verify 22-parent Memetic Pool
    pools_summary = curate_pools(POOL_SPECS_22, RUN_DIR / "pools", target_set, puzzles, init_map)
    assert len(pools_summary) == 22, f"Expected 22 curated pool files, got {len(pools_summary)}"

    # 4. Snake-balance 15 / 15 puzzles across worker-01 and worker-02 preserving
    #    exact 5/5 Tier-1 split, ops balance, AND Stage-1 sibling time balance
    buckets: List[List[dict]] = [[], []]
    for i, it in enumerate(tier1_items):
        si = (i % 2) if ((i // 2) % 2 == 0) else (1 - (i % 2))
        buckets[si].append(it)
    # Snake-balance Tier 2 sorted by (-est_s1_sec, -init_len, id) starting on the shard with fewer ops
    t2_sorted = sorted(tier2_items, key=lambda x: (-x["est_s1_sec"], -x["init_len"], x["id"]))
    flip_start = 1 if sum(x["init_len"] for x in buckets[0]) > sum(x["init_len"] for x in buckets[1]) else 0
    for i, it in enumerate(t2_sorted):
        pos = (i % 2) if ((i // 2) % 2 == 0) else (1 - (i % 2))
        si = pos ^ flip_start
        buckets[si].append(it)

    assert [len(b) for b in buckets] == [15, 15], f"Unbalanced shards: {[len(b) for b in buckets]}"
    assert [sum(1 for x in b if x["tier"] == "tier1_pk48") for b in buckets] == [5, 5]

    # 5. Write shard files & cohort metadata
    shard_summaries = []
    for si, b_items in enumerate(buckets):
        b_items.sort(key=lambda x: (0 if x["tier"] == "tier1_pk48" else 1, -x["init_len"], x["id"]))
        pids = [x["id"] for x in b_items]
        (shards_dir / f"shard_{si:02d}_items.json").write_text(
            json.dumps(b_items, indent=2) + "\n", encoding="utf-8",
        )
        (shards_dir / f"shard_{si:02d}_ids.txt").write_text("\n".join(pids) + "\n", encoding="utf-8")
        est_s1 = sum(x["est_s1_sec"] for x in b_items)
        est_s2 = ((len(b_items) + 3) // 4) * S2_TW9_SEC_PER_PUZZLE
        est_s3 = 5 * S3_MPS_TIER1_SEC + 10 * S3_MPS_TIER2_SEC
        shard_summaries.append({
            "shard_index": si,
            "worker_slug": WORKER_SLUGS[si],
            "count": len(b_items),
            "tier1_pk48": sum(1 for x in b_items if x["tier"] == "tier1_pk48"),
            "tier2_top20": sum(1 for x in b_items if x["tier"] == "tier2_top20_60b"),
            "families": dict(sorted(Counter(x["family"] for x in b_items).items())),
            "init_ops": sum(x["init_len"] for x in b_items),
            "init_pk48": sum(1 for x in b_items if x["pk48"]),
            "total_siblings": sum(x["n_siblings"] for x in b_items),
            "est_stage1_sec": round(est_s1, 1),
            "est_stage2_sec": est_s2,
            "est_stage3_sec": round(est_s3, 1),
            "est_total_wall_min": round((45 + est_s1 + est_s2 + est_s3) / 60.0, 1),
            "puzzle_ids": pids,
        })

    (RUN_DIR / "cohort30_meta.json").write_text(json.dumps(cohort_items, indent=2) + "\n", encoding="utf-8")

    # 6. Build clean-room dataset snapshot (NO competition data/puzzles.csv!)
    if SNAP_DIR.exists():
        shutil.rmtree(SNAP_DIR)
    for sub in ("cpp/include", "cpp/scheduler", "cpp/min_peak_sched", "cpp/triwalk_v9", "src", "warmstart", "siblings", "pools", "shards"):
        (SNAP_DIR / sub).mkdir(parents=True, exist_ok=True)

    shutil.copy2(WORKSPACE_ROOT / "cpp/include/verifier.hpp", SNAP_DIR / "cpp/include/verifier.hpp")
    shutil.copy2(WORKSPACE_ROOT / "cpp/scheduler/reg_sched.hpp", SNAP_DIR / "cpp/scheduler/reg_sched.hpp")

    for p in sorted((WORKSPACE_ROOT / "cpp/min_peak_sched").iterdir()):
        if p.is_file() and (p.name == "Makefile" or p.suffix in (".hpp", ".cpp")):
            shutil.copy2(p, SNAP_DIR / "cpp/min_peak_sched" / p.name)

    for p in sorted((WORKSPACE_ROOT / "cpp/triwalk_v9").iterdir()):
        if p.is_file() and (p.name == "Makefile" or (p.suffix in (".hpp", ".cpp") and p.name != "test_triwalk.cpp")):
            shutil.copy2(p, SNAP_DIR / "cpp/triwalk_v9" / p.name)

    for fname in ("__init__.py", "verifier.py"):
        shutil.copy2(WORKSPACE_ROOT / "src" / fname, SNAP_DIR / "src" / fname)

    _write_csv_map(SNAP_DIR / "warmstart/init_frozen.csv", [(pid, init_map[pid]) for pid in sorted(target_set)])
    for sf in sorted((RUN_DIR / "siblings").iterdir()):
        if sf.is_file():
            shutil.copy2(sf, SNAP_DIR / "siblings" / sf.name)
    for pf in sorted((RUN_DIR / "pools").glob("pool_*.csv")):
        shutil.copy2(pf, SNAP_DIR / "pools" / pf.name)
    for shf in sorted(shards_dir.glob("shard_*")):
        shutil.copy2(shf, SNAP_DIR / "shards" / shf.name)

    runner_path = SNAP_DIR / "ultra_deep_pk48_30_worker.py"
    runner_path.write_text(WORKER_RUNNER_SRC, encoding="utf-8")
    runner_path.chmod(0o755)

    return {
        "cohort_size": len(cohort_items),
        "init_1000_ops": total_1000,
        "init_1000_max_len": max_len_1000,
        "cohort_ops": sum(x["init_len"] for x in cohort_items),
        "cohort_pk48": sum(1 for x in cohort_items if x["pk48"]),
        "tiers": dict(Counter(x["tier"] for x in cohort_items)),
        "families": dict(Counter(x["family"] for x in cohort_items)),
        "total_siblings": sum(x["n_siblings"] for x in cohort_items),
        "puzzles_with_siblings": sum(1 for x in cohort_items if x["n_siblings"] > 0),
        "pools": pools_summary,
        "shards": shard_summaries,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage-only", action="store_true")
    ap.add_argument("--skip-package", action="store_true")
    args = ap.parse_args()

    quota_before = get_quota_summary()
    print(
        f"[QUOTA BEFORE] GPU used={quota_before['resources']['GPU']['used_hours']}h "
        f"TPU used={quota_before['resources']['TPU']['used_hours']}h",
        flush=True,
    )

    info = stage_all()
    print(
        f"[STAGE] {info['cohort_size']}p verified (init_1000={info['init_1000_ops']:,}, "
        f"max_len={info['init_1000_max_len']}, cohort_ops={info['cohort_ops']:,}, "
        f"cohort_pk48={info['cohort_pk48']})\n"
        f"  tiers={info['tiers']} families={info['families']}\n"
        f"  siblings={info['total_siblings']} across {info['puzzles_with_siblings']}/30 puzzles",
        flush=True,
    )
    print("  Rich 22-parent Memetic Pool:")
    for p in info["pools"]:
        print(
            f"    {p['file']:40s}: rows={p['rows']:2d}/30 diff_from_init={p['diff_from_init']:2d} ({p['bytes']/1e3:5.1f} KB)",
            flush=True,
        )
    for ss in info["shards"]:
        print(
            f"  shard_{ss['shard_index']:02d} ({ss['worker_slug']}): n={ss['count']:2d} "
            f"(T1={ss['tier1_pk48']}, T2={ss['tier2_top20']}) families={ss['families']} "
            f"ops={ss['init_ops']:,} sibs={ss['total_siblings']:2d} "
            f"est_wall={ss['est_total_wall_min']}m "
            f"[S1={ss['est_stage1_sec']:.0f}s + S2={ss['est_stage2_sec']}s + S3={ss['est_stage3_sec']:.0f}s]",
            flush=True,
        )

    if args.stage_only:
        return 0

    username = get_username()
    dataset_ref = f"{username}/{DATASET_SLUG}"

    import kaggle
    api = kaggle.api

    assert len(info["shards"]) == 2, "CONCURRENCY GUARDRAIL: TASK-115 must launch EXACTLY 2 CPU shards!"
    for ss in info["shards"]:
        kernel_ref = f"{username}/{ss['worker_slug']}"
        st = api.kernels_status(kernel_ref)
        s_str = str(getattr(st, "status", st)).upper()
        if "RUNNING" in s_str or "QUEUED" in s_str:
            raise RuntimeError(f"WORKER BUSY: {kernel_ref} is currently {s_str}; aborting push!")
        pre_srv = verify_kernel_private_on_server(kernel_ref)
        if not pre_srv.get("is_private") or pre_srv.get("enable_gpu") or pre_srv.get("enable_tpu") or pre_srv.get("enable_internet"):
            raise RuntimeError(f"PRE-PUSH SAFETY CHECK FAILED for {kernel_ref}: {pre_srv}")
        print(
            f"[PRE-CHECK] {kernel_ref} status={s_str} v{pre_srv.get('current_version_number')} "
            f"private={pre_srv['is_private']} gpu={pre_srv['enable_gpu']} tpu={pre_srv['enable_tpu']} "
            f"internet={pre_srv.get('enable_internet')}",
            flush=True,
        )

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
                "siblings",
                "pools",
                "shards",
                "ultra_deep_pk48_30_worker.py",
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
                "TASK-115: Wave 21 Ultra-Deep 2xCPU 3-stage sprint (multi-lineage min_peak_sched -> "
                "480s/p Triwalk v9 w/ 22-parent pool -> final min_peak_sched) on 10 pk48 + top 20 60b puzzles"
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
    workers = []

    for ss in info["shards"]:
        si = ss["shard_index"]
        pids = ss["puzzle_ids"]
        slug_tail = ss["worker_slug"]
        kernel_ref = f"{username}/{slug_tail}"
        title = slugify_title_from_slug(slug_tail)
        wdir = GEN_DIR / f"worker_{si:02d}"
        wdir.mkdir(parents=True, exist_ok=True)

        worker_cfg = {
            "batch_id": BATCH_ID,
            "shard_index": si,
            "num_shards": NUM_SHARDS,
            "split": "scored",
            "puzzle_ids": pids,
            "mode": "cpu",
            "threads": 4,
            "time_budget_sec": 10800,
            "build_timeout_sec": 300,
            "competition_slug": COMPETITION_SLUG,
            "dataset_ref": dataset_ref,
            "build_cmd": "true",
            "run_cmd": "python3 /tmp/santa_work/ultra_deep_pk48_30_worker.py {shard_spec}",
        }
        (wdir / "worker.py").write_text(render_worker_script(worker_cfg), encoding="utf-8")
        meta_k = {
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
        enforce_private_kernel_metadata(meta_k)
        (wdir / "kernel-metadata.json").write_text(json.dumps(meta_k, indent=2) + "\n", encoding="utf-8")

        push_sec = 0.0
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

        srv = verify_kernel_private_on_server(kernel_ref)
        if not srv.get("is_private"):
            raise RuntimeError(f"PRIVACY VIOLATION: {kernel_ref} is not private!")
        if srv.get("enable_gpu") or srv.get("enable_tpu") or srv.get("enable_internet"):
            raise RuntimeError(f"RESOURCE VIOLATION on {kernel_ref}: {srv}")

        pulled_dir = RUN_DIR / "pulled" / f"shard_{si:02d}"
        pulled_dir.mkdir(parents=True, exist_ok=True)
        wrec = {
            "shard_index": si,
            "kernel_ref": kernel_ref,
            "version_number": srv.get("current_version_number"),
            "push_sec": push_sec,
            "server_verified": srv,
            "pulled_dir": str(pulled_dir),
            "puzzle_ids": pids,
            "est_total_wall_min": ss["est_total_wall_min"],
        }
        workers.append(wrec)
        print(
            f"[LAUNCH] shard_{si:02d} -> {kernel_ref} v{srv.get('current_version_number')} "
            f"private={srv['is_private']} gpu={srv['enable_gpu']} tpu={srv['enable_tpu']} "
            f"internet={srv.get('enable_internet')} push={push_sec}s est_wall={ss['est_total_wall_min']}m",
            flush=True,
        )

    manifest = {
        "task": "TASK-115",
        "experiment": "EXP-109_ultra_deep_pk48_30",
        "batch_id": BATCH_ID,
        "dataset_ref": dataset_ref,
        "launched_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "quota_before": quota_before,
        "cohort_size": info["cohort_size"],
        "init_1000_ops": info["init_1000_ops"],
        "init_1000_max_len": info["init_1000_max_len"],
        "cohort_ops": info["cohort_ops"],
        "cohort_pk48": info["cohort_pk48"],
        "tiers": info["tiers"],
        "families": info["families"],
        "total_siblings": info["total_siblings"],
        "puzzles_with_siblings": info["puzzles_with_siblings"],
        "stage_config": {
            "stage1_mps": {
                "tier1_no_sib_sec": S1_TIER1_NO_SIB_SEC,
                "tier1_with_sib_init_sec": S1_TIER1_WITH_SIB_INIT_SEC,
                "tier1_sib_sec": S1_TIER1_SIB_SEC,
                "tier2_no_sib_sec": S1_TIER2_NO_SIB_SEC,
                "tier2_with_sib_init_sec": S1_TIER2_WITH_SIB_INIT_SEC,
                "tier2_sib_sec": S1_TIER2_SIB_SEC,
                "pure_topo_frac": S1_PURE_TOPO_FRAC,
            },
            "stage2_tw9": {
                "sec_per_puzzle": S2_TW9_SEC_PER_PUZZLE,
                "threads": 4,
                "flags": S2_TW9_FLAGS,
                "pool_size": len(info["pools"]),
            },
            "stage3_mps": {
                "tier1_sec": S3_MPS_TIER1_SEC,
                "tier2_sec": S3_MPS_TIER2_SEC,
                "pure_topo_frac": S3_PURE_TOPO_FRAC,
            },
        },
        "pools": info["pools"],
        "package": pkg_info,
        "workers": workers,
    }
    (RUN_DIR / "batch_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[MANIFEST] Wrote {RUN_DIR / 'batch_manifest.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
