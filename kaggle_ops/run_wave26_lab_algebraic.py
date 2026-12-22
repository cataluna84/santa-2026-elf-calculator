#!/usr/bin/env python3
"""TASK-138: Wave 26 Track B — 0h-GPU 20b-30b Breakthrough Lab (Algebraic / Factor-Split / Exact MITM+MILP Oracle).

Launches TWO parallel private Kaggle 4-CPU kernels (0.000h GPU, strictly private):
  - cataluna84/santa-2026-cpu-worker-02: Unit tests + Experiment 1 (Exact/MITM + HiGHS MILP Oracle on all 8 ind 20b)
  - cataluna84/santa-2026-cpu-worker-03: Unit tests + Experiment 2 (Factor-Split d*T±r across all 16) + Experiment 3 (B/3 3-Stage Scaling on 30b + 20b anchors)

Dedicated private dataset: cataluna84/santa-2026-wave26-lab-algebraic (server-verified is_private=True).
Leaves store/ and submissions/cleanroom_wave8_current.csv READ-ONLY.
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List

WORKSPACE_ROOT = Path("/home/cataluna84/Documents/Workspace/santa_2026_kaggle")
sys.path.insert(0, str(WORKSPACE_ROOT))

from kaggle_ops.common import (
    COMPETITION_SLUG,
    DEFAULT_GENERATED_DIR,
    enforce_private_kernel_metadata,
    get_kaggle_bin,
    get_quota_summary,
    get_username,
    run_cli,
    slugify_title_from_slug,
    verify_kernel_private_on_server,
)
from kaggle_ops.package_dataset import build_staged_dataset, push_private_dataset
from kaggle_ops.worker_template import render_worker_script

csv.field_size_limit(16 * 1024 * 1024)

DATASET_SLUG = "santa-2026-wave26-lab-algebraic"
DATASET_TITLE = "Santa 2026 Wave26 Lab Algebraic"
BATCH_ID = "wave26_lab_algebraic"
KERNEL_W02 = "santa-2026-cpu-worker-02"
KERNEL_W03 = "santa-2026-cpu-worker-03"

RUN_DIR = WORKSPACE_ROOT / "runs" / BATCH_ID
GEN_DIR = DEFAULT_GENERATED_DIR / BATCH_ID
HEAD_CSV = WORKSPACE_ROOT / "submissions" / "cleanroom_wave8_current.csv"

BENCH_16: List[str] = [
    # 8 independent 20b (ALL 8)
    "scored_0701", "scored_0635", "scored_0914", "scored_0584",
    "scored_0121", "scored_0005", "scored_0137", "scored_0877",
    # 4 independent 30b
    "scored_0541", "scored_0252", "scored_0911", "scored_0378",
    # 4 non-ind 20b/30b
    "scored_0211", "scored_0021", "scored_0078", "scored_0758",
]

IND_20B: List[str] = BENCH_16[:8]
IND_30B: List[str] = BENCH_16[8:12]

WORKER02_RUNNER_SRC = r'''#!/usr/bin/env python3
"""Remote Kaggle 4-CPU Worker 02: Unit Tests + Experiment 1 (Exact/MITM + HiGHS MILP Oracle on all 8 ind 20b)."""

from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

csv.field_size_limit(16 * 1024 * 1024)

IND_20B = [
    "scored_0701", "scored_0635", "scored_0914", "scored_0584",
    "scored_0121", "scored_0005", "scored_0137", "scored_0877",
]
DEEP_ANCHORS = {"scored_0701", "scored_0635", "scored_0914"}


def load_csv_map(path: Path) -> dict[str, str]:
    out = {}
    with path.open("r", encoding="utf-8", newline="") as f:
        r = csv.reader(f)
        next(r, None)
        for row in r:
            if len(row) >= 2 and row[0].strip():
                out[row[0].strip()] = row[1].strip()
    return out


def write_csv(path: Path, ids: list[str], prog_map: dict[str, str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["id", "program"])
        for pid in ids:
            if pid in prog_map and prog_map[pid]:
                w.writerow([pid, prog_map[pid]])


def run_cmd(cmd: list[str], cwd: Path | None = None) -> tuple[int, str]:
    p = subprocess.run(cmd, cwd=str(cwd) if cwd else None, capture_output=True, text=True, check=False)
    return p.returncode, (p.stdout or "") + (p.stderr or "")


def solve_and_schedule(
    bin_path: Path,
    milp_py: Path,
    puzzles_csv: Path,
    pid: str,
    hg_path: Path,
    work_dir: Path,
    milp_time: float,
) -> dict:
    milp_out = work_dir / f"{hg_path.stem}_milp.json"
    rc, log = run_cmd([
        sys.executable, str(milp_py),
        "--in", str(hg_path),
        "--out", str(milp_out),
        "--time-limit", str(milp_time),
        "--max-rounds", "15",
    ])
    if rc != 0 or not milp_out.is_file():
        return {"ok": False, "error": f"milp rc={rc}: {log[-400:]}"}
    mres = json.loads(milp_out.read_text(encoding="utf-8"))
    if not mres.get("ok"):
        return {"ok": False, "milp": mres}

    sdir = work_dir / f"sched_{hg_path.stem}"
    sdir.mkdir(parents=True, exist_ok=True)
    rc2, log2 = run_cmd([
        str(bin_path),
        "--mode", "schedule",
        "--puzzles", str(puzzles_csv),
        "--id", pid,
        "--in-values", str(milp_out),
        "--out-dir", str(sdir),
    ])
    sj = sdir / "scheduled.json"
    if rc2 != 0 or not sj.is_file():
        return {"ok": False, "milp": mres, "error": f"sched rc={rc2}: {log2[-300:]}"}
    sres = json.loads(sj.read_text(encoding="utf-8"))
    sres["milp_status"] = mres.get("status")
    sres["proven_optimal"] = mres.get("proven_optimal")
    sres["lower_bound"] = mres.get("lower_bound")
    sres["milp_rounds"] = mres.get("rounds")
    sres["milp_sec"] = mres.get("elapsed_sec")
    sres["graph_nodes"] = mres.get("num_nodes_in_graph")
    sres["graph_recipes"] = mres.get("num_recipes_in_graph")
    sres["values_path"] = str(milp_out)
    return sres


def main() -> int:
    t_all = time.perf_counter()
    work_root = Path(os.environ.get("SANTA_WORK_DIR", "/tmp/santa_work")).resolve()
    out_dir = Path(os.environ.get("SANTA_OUTPUT_DIR", "/kaggle/working")).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    puzzles_csv = Path(os.environ.get("SANTA_PUZZLES_CSV", "/kaggle/input/competitions/santa-2026/puzzles.csv")).resolve()
    head_csv = work_root / "snapshots" / "head_16.csv"
    lab_dir = work_root / "cpp" / "lab_algebraic"
    milp_py = lab_dir / "milp_cover.py"

    # 1) Compile C++20 lab_algebraic with strict warnings
    print("=== [W02] Compiling cpp/lab_algebraic (strict -Werror) ===", flush=True)
    t_b0 = time.perf_counter()
    rc, bout = run_cmd([
        "g++", "-O3", "-std=c++20", "-march=native", "-fopenmp",
        "-Wall", "-Wextra", "-Wpedantic", "-Werror",
        "-o", "lab_algebraic", "lab_algebraic_cli.cpp",
    ], cwd=lab_dir)
    print(f"build rc={rc} elapsed={time.perf_counter()-t_b0:.2f}s\n{bout}", flush=True)
    if rc != 0:
        return 1
    bin_path = lab_dir / "lab_algebraic"

    # 2) Run built-in unit tests (C++ + Python)
    print("=== [W02] Running built-in unit tests ===", flush=True)
    rc_cpp, out_cpp = run_cmd([str(bin_path), "--self-test"])
    print(out_cpp, flush=True)
    rc_py, out_py = run_cmd([sys.executable, str(milp_py), "--self-test"])
    print(out_py, flush=True)
    if rc_cpp != 0 or rc_py != 0:
        print("[FATAL] Unit tests failed!", flush=True)
        return 1

    head_map = load_csv_map(head_csv)
    head_lens = {pid: len(json.loads(head_map[pid])) for pid in IND_20B}

    exp1_dir = work_root / "exp1_work"
    exp1_dir.mkdir(parents=True, exist_ok=True)

    # 3) Run Exact L<=5 Oracle extraction for all 8 ind 20b puzzles (uses 4 OpenMP threads per puzzle)
    oracle_meta = {}
    for pid in IND_20B:
        max_n = 950 if pid in DEEP_ANCHORS else 800
        rc, log = run_cmd([
            str(bin_path), "--mode", "exp1",
            "--puzzles", str(puzzles_csv),
            "--head-csv", str(head_csv),
            "--id", pid,
            "--out-dir", str(exp1_dir),
            "--max-nodes", str(max_n),
            "--max-recipes", "28",
            "--ub-ops", str(head_lens[pid]),
        ])
        print(f"[exp1 extract {pid}] rc={rc}\n{log.strip()}", flush=True)
        if rc != 0:
            return 1
        oj = json.loads((exp1_dir / f"{pid}_oracle.json").read_text(encoding="utf-8"))
        lstars = [x["min_ops"] for x in oj["per_target"]]
        print(f"  -> {pid} head={head_lens[pid]} L*={lstars} sum(L*)={sum(lstars)} hubs>=2:{oj['shared_hubs_ge2']} hubs>=3:{oj['shared_hubs_ge3']} sec={oj['elapsed_sec']}", flush=True)
        oracle_meta[pid] = {k: v for k, v in oj.items() if k != "values"}

    # 4) Run HiGHS MILP (Round-1 Cold, Round-2 Iter Cold, Warm-Augmented) with 2 concurrent workers
    def run_puzzle_milps(pid: str) -> dict:
        tl_cold = 80.0 if pid in DEEP_ANCHORS else 40.0
        tl_iter = 80.0 if pid in DEEP_ANCHORS else 40.0
        tl_warm = 80.0 if pid in DEEP_ANCHORS else 40.0
        hd = head_lens[pid]

        cold_r1 = solve_and_schedule(
            bin_path, milp_py, puzzles_csv, pid,
            exp1_dir / f"{pid}_cold.hg", exp1_dir, tl_cold,
        )
        print(f"  [MILP {pid} cold_r1] ok={cold_r1.get('ok')} ops={cold_r1.get('num_ops')} (head={hd}) opt={cold_r1.get('proven_optimal')} lb={cold_r1.get('lower_bound')} sec={cold_r1.get('milp_sec')}", flush=True)

        cold_r2 = {"ok": False}
        if cold_r1.get("ok") and cold_r1.get("values_path"):
            rc_e, log_e = run_cmd([
                str(bin_path), "--mode", "exp1_expand",
                "--puzzles", str(puzzles_csv),
                "--id", pid,
                "--seed-values", cold_r1["values_path"],
                "--extra-hubs", str(exp1_dir / f"{pid}_oracle.json"),
                "--out-dir", str(exp1_dir),
                "--max-nodes", "1100",
                "--max-recipes", "24",
                "--ub-ops", str(cold_r1["num_ops"]),
            ])
            if rc_e == 0 and (exp1_dir / f"{pid}_iter2.hg").is_file():
                cold_r2 = solve_and_schedule(
                    bin_path, milp_py, puzzles_csv, pid,
                    exp1_dir / f"{pid}_iter2.hg", exp1_dir, tl_iter,
                )
                print(f"  [MILP {pid} cold_r2] ok={cold_r2.get('ok')} ops={cold_r2.get('num_ops')} (r1={cold_r1.get('num_ops')}, head={hd}) opt={cold_r2.get('proven_optimal')} sec={cold_r2.get('milp_sec')}", flush=True)

        # Warm-Augmented MILP (with upper bound = head so HiGHS focuses strictly on <= head!)
        warm_res = solve_and_schedule(
            bin_path, milp_py, puzzles_csv, pid,
            exp1_dir / f"{pid}_warm.hg", exp1_dir, tl_warm,
        )
        print(f"  [MILP {pid} warm]    ok={warm_res.get('ok')} ops={warm_res.get('num_ops')} (head={hd}) opt={warm_res.get('proven_optimal')} lb={warm_res.get('lower_bound')} sec={warm_res.get('milp_sec')}", flush=True)

        return {
            "id": pid,
            "head": hd,
            "oracle": oracle_meta[pid],
            "cold_r1": cold_r1,
            "cold_r2": cold_r2,
            "warm": warm_res,
        }

    results = {}
    with ThreadPoolExecutor(max_workers=2) as ex:
        for res in ex.map(run_puzzle_milps, IND_20B):
            results[res["id"]] = res

    # Save CSVs (Cold best, Warm best, Overall best vs head)
    cold_progs, warm_progs, best_progs = {}, {}, {}
    for pid in IND_20B:
        r = results[pid]
        # Best cold
        c_cands = [x for x in (r["cold_r1"], r["cold_r2"]) if x.get("ok") and x.get("program")]
        if c_cands:
            bc = min(c_cands, key=lambda x: x["num_ops"])
            cold_progs[pid] = bc["program"]
        if r["warm"].get("ok") and r["warm"].get("program"):
            warm_progs[pid] = r["warm"]["program"]
        # Overall best (including head fallback so CSV covers all 8)
        all_c = [(head_lens[pid], head_map[pid])]
        for x in (r["cold_r1"], r["cold_r2"], r["warm"]):
            if x.get("ok") and x.get("program"):
                all_c.append((x["num_ops"], x["program"]))
        best_progs[pid] = min(all_c, key=lambda t: t[0])[1]

    write_csv(out_dir / "exp1_cold.csv", IND_20B, cold_progs)
    write_csv(out_dir / "exp1_warm.csv", IND_20B, warm_progs)
    write_csv(out_dir / "exp1_best.csv", IND_20B, best_progs)

    # Strip raw program strings from summary JSON to keep it compact
    def slim(d: dict) -> dict:
        return {k: v for k, v in d.items() if k != "program"}

    summary = {
        "worker": "cpu-worker-02",
        "experiment": "exp1_exact_mitm_milp_oracle",
        "wall_sec": round(time.perf_counter() - t_all, 2),
        "puzzles": {
            pid: {
                "head": results[pid]["head"],
                "oracle": results[pid]["oracle"],
                "cold_r1": slim(results[pid]["cold_r1"]),
                "cold_r2": slim(results[pid]["cold_r2"]),
                "warm": slim(results[pid]["warm"]),
            }
            for pid in IND_20B
        },
    }
    (out_dir / "exp1_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"=== [W02] DONE wall={summary['wall_sec']}s ===", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
'''

WORKER03_RUNNER_SRC = r'''#!/usr/bin/env python3
"""Remote Kaggle 4-CPU Worker 03: Unit Tests + Experiment 2 (Factor-Split d*T±r across all 16)
+ Experiment 3 (B/3 3-Stage Nested Horner vs B/2 Scaling on 30b + 20b anchors)."""

from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

csv.field_size_limit(16 * 1024 * 1024)

BENCH_16 = [
    "scored_0701", "scored_0635", "scored_0914", "scored_0584",
    "scored_0121", "scored_0005", "scored_0137", "scored_0877",
    "scored_0541", "scored_0252", "scored_0911", "scored_0378",
    "scored_0211", "scored_0021", "scored_0078", "scored_0758",
]
EXP3_IDS = [
    "scored_0541", "scored_0252", "scored_0911", "scored_0378",  # 4 ind 30b
    "scored_0701", "scored_0635", "scored_0877",                 # 3 ind 20b scaling anchors
]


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


def write_csv(path: Path, ids: list[str], prog_map: dict[str, str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["id", "program"])
        for pid in ids:
            if pid in prog_map and prog_map[pid]:
                w.writerow([pid, prog_map[pid]])


def run_cmd(cmd: list[str], cwd: Path | None = None) -> tuple[int, str]:
    p = subprocess.run(cmd, cwd=str(cwd) if cwd else None, capture_output=True, text=True, check=False)
    return p.returncode, (p.stdout or "") + (p.stderr or "")


def solve_and_schedule(
    bin_path: Path,
    milp_py: Path,
    puzzles_csv: Path,
    pid: str,
    hg_path: Path,
    work_dir: Path,
    milp_time: float,
) -> dict:
    milp_out = work_dir / f"{hg_path.stem}_milp.json"
    rc, log = run_cmd([
        sys.executable, str(milp_py),
        "--in", str(hg_path),
        "--out", str(milp_out),
        "--time-limit", str(milp_time),
        "--max-rounds", "15",
    ])
    if rc != 0 or not milp_out.is_file():
        return {"ok": False, "error": f"milp rc={rc}: {log[-300:]}"}
    mres = json.loads(milp_out.read_text(encoding="utf-8"))
    if not mres.get("ok"):
        return {"ok": False, "milp": mres}

    sdir = work_dir / f"sched_{hg_path.stem}"
    sdir.mkdir(parents=True, exist_ok=True)
    rc2, log2 = run_cmd([
        str(bin_path),
        "--mode", "schedule",
        "--puzzles", str(puzzles_csv),
        "--id", pid,
        "--in-values", str(milp_out),
        "--out-dir", str(sdir),
    ])
    sj = sdir / "scheduled.json"
    if rc2 != 0 or not sj.is_file():
        return {"ok": False, "milp": mres, "error": f"sched rc={rc2}: {log2[-300:]}"}
    sres = json.loads(sj.read_text(encoding="utf-8"))
    sres["milp_status"] = mres.get("status")
    sres["proven_optimal"] = mres.get("proven_optimal")
    sres["lower_bound"] = mres.get("lower_bound")
    sres["milp_rounds"] = mres.get("rounds")
    sres["milp_sec"] = mres.get("elapsed_sec")
    sres["graph_nodes"] = mres.get("num_nodes_in_graph")
    sres["graph_recipes"] = mres.get("num_recipes_in_graph")
    return sres


def main() -> int:
    t_all = time.perf_counter()
    work_root = Path(os.environ.get("SANTA_WORK_DIR", "/tmp/santa_work")).resolve()
    out_dir = Path(os.environ.get("SANTA_OUTPUT_DIR", "/kaggle/working")).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    puzzles_csv = Path(os.environ.get("SANTA_PUZZLES_CSV", "/kaggle/input/competitions/santa-2026/puzzles.csv")).resolve()
    head_csv = work_root / "snapshots" / "head_16.csv"
    lab_dir = work_root / "cpp" / "lab_algebraic"
    tw9_dir = work_root / "cpp" / "triwalk_v9"
    milp_py = lab_dir / "milp_cover.py"

    # 1) Compile lab_algebraic + triwalk_v9
    print("=== [W03] Compiling cpp/lab_algebraic & cpp/triwalk_v9 ===", flush=True)
    rc1, out1 = run_cmd([
        "g++", "-O3", "-std=c++20", "-march=native", "-fopenmp",
        "-Wall", "-Wextra", "-Wpedantic", "-Werror",
        "-o", "lab_algebraic", "lab_algebraic_cli.cpp",
    ], cwd=lab_dir)
    print(f"lab_algebraic rc={rc1}\n{out1}", flush=True)
    if rc1 != 0:
        return 1
    bin_path = lab_dir / "lab_algebraic"

    rc2, out2 = run_cmd([
        "g++", "-O3", "-std=c++20", "-march=native", "-fopenmp",
        "-Wall", "-Wextra", "-Wpedantic", "-Werror",
        "-o", "triwalk_v9", "triwalk_cli.cpp",
    ], cwd=tw9_dir)
    print(f"triwalk_v9 rc={rc2}\n{out2}", flush=True)
    tw9_bin = tw9_dir / "triwalk_v9" if rc2 == 0 else None

    # 2) Run built-in unit tests
    rc_cpp, out_cpp = run_cmd([str(bin_path), "--self-test"])
    print(out_cpp, flush=True)
    rc_py, out_py = run_cmd([sys.executable, str(milp_py), "--self-test"])
    print(out_py, flush=True)
    if rc_cpp != 0 or rc_py != 0:
        return 1

    head_map = load_csv_map(head_csv)
    head_lens = {pid: len(json.loads(head_map[pid])) for pid in BENCH_16}

    # =========================================================================
    # EXPERIMENT 2: Multiplicative Scaling & Near-Factorization across ALL 16
    # =========================================================================
    print("=== [W03] Starting Experiment 2 (16 puzzles: cold_nodiv, cold_div, warm_div) ===", flush=True)
    exp2_dir = work_root / "exp2_work"
    exp2_dir.mkdir(parents=True, exist_ok=True)

    # Extract hypergraphs (C++ OpenMP uses 4 threads per puzzle, fast < 0.2s each!)
    exp2_stats = {pid: {} for pid in BENCH_16}
    for pid in BENCH_16:
        hd = head_lens[pid]
        for tag, allow_div, warm, ub in [
            ("cold_nodiv", 0, 0, -1),
            ("cold_div",   1, 0, -1),
            ("warm_div",   1, 1, hd),
        ]:
            rc, log = run_cmd([
                str(bin_path), "--mode", "exp2",
                "--puzzles", str(puzzles_csv),
                "--head-csv", str(head_csv),
                "--id", pid,
                "--out-dir", str(exp2_dir),
                "--allow-div", str(allow_div),
                "--warm", str(warm),
                "--max-nodes", "900",
                "--max-recipes", "24",
                "--ub-ops", str(ub),
            ])
            if rc != 0:
                print(f"[WARN] exp2 extract failed {pid} {tag}: {log}", flush=True)
            sf = exp2_dir / f"{pid}_{tag}_stats.json"
            if sf.is_file():
                exp2_stats[pid][tag] = json.loads(sf.read_text(encoding="utf-8"))
        st_d = exp2_stats[pid].get("cold_div", {})
        st_w = exp2_stats[pid].get("warm_div", {})
        print(
            f"[exp2 {pid}] cold_div hits(2f={st_d.get('hits_d1_2f')},3f={st_d.get('hits_d1_3f')},"
            f"outD={st_d.get('hits_div_outer')},inD={st_d.get('hits_div_inner')},difD={st_d.get('hits_div_diff')},"
            f"intF={st_d.get('hits_div_inter_factor')},cov={st_d.get('targets_covered_div')}) "
            f"| warm_div(outD={st_w.get('hits_div_outer')},inD={st_w.get('hits_div_inner')},difD={st_w.get('hits_div_diff')})",
            flush=True,
        )

    # Solve Exp 2 MILPs (2 workers in parallel -> 16 * 3 * 25s / 2 ≈ 6 min)
    def run_exp2_milp(pid: str) -> dict:
        r_nodiv = solve_and_schedule(
            bin_path, milp_py, puzzles_csv, pid,
            exp2_dir / f"{pid}_cold_nodiv.hg", exp2_dir, 22.0,
        )
        r_div = solve_and_schedule(
            bin_path, milp_py, puzzles_csv, pid,
            exp2_dir / f"{pid}_cold_div.hg", exp2_dir, 25.0,
        )
        r_warm = solve_and_schedule(
            bin_path, milp_py, puzzles_csv, pid,
            exp2_dir / f"{pid}_warm_div.hg", exp2_dir, 30.0,
        )
        print(
            f"  [EXP2 MILP {pid}] head={head_lens[pid]} "
            f"cold_nodiv={r_nodiv.get('num_ops')} "
            f"cold_div={r_div.get('num_ops')}(/={r_div.get('op_counts',{}).get('/',0)}) "
            f"warm_div={r_warm.get('num_ops')}(/={r_warm.get('op_counts',{}).get('/',0)})",
            flush=True,
        )
        return {"id": pid, "cold_nodiv": r_nodiv, "cold_div": r_div, "warm_div": r_warm}

    exp2_res = {}
    with ThreadPoolExecutor(max_workers=2) as ex:
        for r in ex.map(run_exp2_milp, BENCH_16):
            exp2_res[r["id"]] = r

    nodiv_progs, div_progs, warm_div_progs = {}, {}, {}
    for pid in BENCH_16:
        if exp2_res[pid]["cold_nodiv"].get("ok"):
            nodiv_progs[pid] = exp2_res[pid]["cold_nodiv"]["program"]
        if exp2_res[pid]["cold_div"].get("ok"):
            div_progs[pid] = exp2_res[pid]["cold_div"]["program"]
        if exp2_res[pid]["warm_div"].get("ok"):
            warm_div_progs[pid] = exp2_res[pid]["warm_div"]["program"]
        else:
            warm_div_progs[pid] = head_map[pid]

    write_csv(out_dir / "exp2_cold_nodiv.csv", BENCH_16, nodiv_progs)
    write_csv(out_dir / "exp2_cold_div.csv", BENCH_16, div_progs)
    write_csv(out_dir / "exp2_warm_div.csv", BENCH_16, warm_div_progs)

    # Optional light Triwalk v9 polish (15s/puzzle across 4 threads = ~65s total) on Cold Factor-Split seeds!
    tw9_cold_progs = {}
    if tw9_bin is not None and len(div_progs) == len(BENCH_16):
        print("=== [W03] Running light 15s/puzzle Triwalk v9 polish on Exp 2 cold_div seeds ===", flush=True)
        tw_dir = work_root / "exp2_tw9"
        tw_dir.mkdir(parents=True, exist_ok=True)
        tw_csv = out_dir / "exp2_cold_div_tw9.csv"
        rc_t, log_t = run_cmd([
            str(tw9_bin),
            "--puzzles", str(puzzles_csv),
            "--init", str(out_dir / "exp2_cold_div.csv"),
            "--ids", ",".join(BENCH_16),
            "--seconds-per-puzzle", "15",
            "--threads", "4",
            "--seed", "20262602",
            "--soft-reg-cap", "52",
            "--no-cold-island",
            "--out-dir", str(tw_dir),
            "--out-csv", str(tw_csv),
        ])
        print(f"[tw9 cold polish] rc={rc_t}\n{log_t[-1200:]}", flush=True)
        if rc_t == 0 and tw_csv.is_file():
            tw9_cold_progs = load_csv_map(tw_csv)

    # =========================================================================
    # EXPERIMENT 3: Recursive B/3 (3-Stage) vs B/2 Scaling Law (30b + 20b)
    # =========================================================================
    print("=== [W03] Starting Experiment 3 (B/3 Nested Horner vs B/2 on 4 ind 30b + 3 ind 20b) ===", flush=True)
    exp3_dir = work_root / "exp3_work"
    exp3_dir.mkdir(parents=True, exist_ok=True)

    exp3_res = {pid: {} for pid in EXP3_IDS}
    b2_progs, b3h_progs, hyb_progs, warm_b3_progs = {}, {}, {}, {}

    for pid in EXP3_IDS:
        hd = head_lens[pid]
        for b3_mode, tag, pmap in [
            (0, "b2", b2_progs),
            (1, "b3_horner", b3h_progs),
            (2, "b3_hybrid", hyb_progs),
        ]:
            rc, log = run_cmd([
                str(bin_path), "--mode", "exp3_beam",
                "--puzzles", str(puzzles_csv),
                "--id", pid,
                "--out-dir", str(exp3_dir),
                "--b3-mode", str(b3_mode),
                "--beam-width", "8",
            ])
            jf = exp3_dir / f"{pid}_{tag}.json"
            if rc == 0 and jf.is_file():
                jd = json.loads(jf.read_text(encoding="utf-8"))
                exp3_res[pid][tag] = {k: v for k, v in jd.items() if k != "program"}
                if jd.get("ok") and jd.get("program"):
                    pmap[pid] = jd["program"]
            else:
                exp3_res[pid][tag] = {"ok": False, "error": log[-300:]}

        # Warm B/3 Nested-Horner Injection into Head + HiGHS MILP
        rc_w, log_w = run_cmd([
            str(bin_path), "--mode", "exp3_warm",
            "--puzzles", str(puzzles_csv),
            "--head-csv", str(head_csv),
            "--id", pid,
            "--out-dir", str(exp3_dir),
            "--max-nodes", "1100",
            "--max-recipes", "24",
            "--ub-ops", str(hd),
        ])
        if rc_w == 0 and (exp3_dir / f"{pid}_warm_b3.hg").is_file():
            wb3 = solve_and_schedule(
                bin_path, milp_py, puzzles_csv, pid,
                exp3_dir / f"{pid}_warm_b3.hg", exp3_dir, 40.0,
            )
            exp3_res[pid]["warm_b3"] = {k: v for k, v in wb3.items() if k != "program"}
            if wb3.get("ok") and wb3.get("program"):
                warm_b3_progs[pid] = wb3["program"]
            else:
                warm_b3_progs[pid] = head_map[pid]
        else:
            exp3_res[pid]["warm_b3"] = {"ok": False, "error": log_w[-300:]}
            warm_b3_progs[pid] = head_map[pid]

        print(
            f"  [EXP3 {pid}] head={hd} "
            f"B2={exp3_res[pid]['b2'].get('num_ops')} "
            f"B3_horner={exp3_res[pid]['b3_horner'].get('num_ops')}(b3t={exp3_res[pid]['b3_horner'].get('targets_via_b3')}) "
            f"Hybrid={exp3_res[pid]['b3_hybrid'].get('num_ops')} "
            f"WarmB3={exp3_res[pid]['warm_b3'].get('num_ops')}",
            flush=True,
        )

    write_csv(out_dir / "exp3_b2.csv", EXP3_IDS, b2_progs)
    write_csv(out_dir / "exp3_b3_horner.csv", EXP3_IDS, b3h_progs)
    write_csv(out_dir / "exp3_hybrid.csv", EXP3_IDS, hyb_progs)
    write_csv(out_dir / "exp3_warm_b3.csv", EXP3_IDS, warm_b3_progs)

    def slim(d: dict) -> dict:
        return {k: v for k, v in d.items() if k != "program"}

    exp2_summary = {
        "worker": "cpu-worker-03",
        "experiment": "exp2_factorsplit_exact_div",
        "puzzles": {
            pid: {
                "head": head_lens[pid],
                "stats": exp2_stats[pid],
                "cold_nodiv": slim(exp2_res[pid]["cold_nodiv"]),
                "cold_div": slim(exp2_res[pid]["cold_div"]),
                "warm_div": slim(exp2_res[pid]["warm_div"]),
                "cold_div_tw9_ops": len(json.loads(tw9_cold_progs[pid])) if pid in tw9_cold_progs else -1,
            }
            for pid in BENCH_16
        },
    }
    exp3_summary = {
        "worker": "cpu-worker-03",
        "experiment": "exp3_b3_scaling",
        "wall_sec": round(time.perf_counter() - t_all, 2),
        "puzzles": {
            pid: {
                "head": head_lens[pid],
                **exp3_res[pid],
            }
            for pid in EXP3_IDS
        },
    }
    (out_dir / "exp2_summary.json").write_text(json.dumps(exp2_summary, indent=2) + "\n", encoding="utf-8")
    (out_dir / "exp3_summary.json").write_text(json.dumps(exp3_summary, indent=2) + "\n", encoding="utf-8")
    print(f"=== [W03] DONE wall={exp3_summary['wall_sec']}s ===", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
'''


def freeze_head_snapshot() -> Path:
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    snap = RUN_DIR / "head_16.csv"
    hmap: Dict[str, str] = {}
    with HEAD_CSV.open("r", encoding="utf-8", newline="") as f:
        r = csv.reader(f)
        next(r, None)
        for row in r:
            if len(row) >= 2 and row[0].strip() in BENCH_16:
                hmap[row[0].strip()] = row[1].strip()
    if len(hmap) != len(BENCH_16):
        raise RuntimeError(f"Missing IDs in head CSV: {set(BENCH_16) - set(hmap)}")
    with snap.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["id", "program"])
        for pid in BENCH_16:
            w.writerow([pid, hmap[pid]])
    tot = sum(len(json.loads(hmap[p])) for p in BENCH_16)
    print(f"[snapshot] Frozen 16-puzzle head snapshot: total={tot} ops ({snap})")
    return snap


WORKER_V3_RUNNER_SRC = r'''#!/usr/bin/env python3
"""Remote Kaggle 4-CPU Worker V3:
1) Upgraded Exp 3 (30b + 20b B/2 vs B/3_horner vs B/3_hybrid rolling beam).
2) Exact 1-target + 2-target + shared-hub Algebraic/Div/B3 Sub-DAG LNS & Certificate on all 16 heads.
3) Tight ub=head-1 HiGHS proof checks on the 6 puzzles where v2 warm_div timed out + scored_0701 exp1_warm.
"""

from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

csv.field_size_limit(16 * 1024 * 1024)

BENCH_16 = [
    "scored_0701", "scored_0635", "scored_0914", "scored_0584",
    "scored_0121", "scored_0005", "scored_0137", "scored_0877",
    "scored_0541", "scored_0252", "scored_0911", "scored_0378",
    "scored_0211", "scored_0021", "scored_0078", "scored_0758",
]
EXP3_IDS = [
    "scored_0541", "scored_0252", "scored_0911", "scored_0378",
    "scored_0701", "scored_0635", "scored_0877",
]
TIGHT_DIV_IDS = [
    "scored_0701", "scored_0635", "scored_0005", "scored_0137", "scored_0911", "scored_0021",
]


def load_csv_map(path: Path) -> dict[str, str]:
    out = {}
    with path.open("r", encoding="utf-8", newline="") as f:
        r = csv.reader(f)
        next(r, None)
        for row in r:
            if len(row) >= 2 and row[0].strip():
                out[row[0].strip()] = row[1].strip()
    return out


def write_csv(path: Path, ids: list[str], prog_map: dict[str, str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["id", "program"])
        for pid in ids:
            if pid in prog_map and prog_map[pid]:
                w.writerow([pid, prog_map[pid]])


def run_cmd(cmd: list[str], cwd: Path | None = None) -> tuple[int, str]:
    p = subprocess.run(cmd, cwd=str(cwd) if cwd else None, capture_output=True, text=True, check=False)
    return p.returncode, (p.stdout or "") + (p.stderr or "")


def main() -> int:
    t_all = time.perf_counter()
    work_root = Path(os.environ.get("SANTA_WORK_DIR", "/tmp/santa_work"))
    out_dir = Path(os.environ.get("SANTA_OUT_DIR", "/kaggle/working/out"))
    puzzles_csv = Path(os.environ["SANTA_PUZZLES_CSV"])
    head_csv = work_root / "snapshots" / "head_16.csv"
    lab_dir = work_root / "cpp" / "lab_algebraic"
    milp_py = lab_dir / "milp_cover.py"
    out_dir.mkdir(parents=True, exist_ok=True)

    head_map = load_csv_map(head_csv)
    head_lens = {pid: len(json.loads(head_map[pid])) for pid in BENCH_16}

    print("=== [V3] Compiling lab_algebraic_cli.cpp with -O3 -std=c++20 -march=native -fopenmp -Werror ===", flush=True)
    bin_path = work_root / "lab_algebraic"
    rc, log = run_cmd([
        "g++", "-O3", "-std=c++20", "-march=native", "-fopenmp",
        "-Wall", "-Wextra", "-Wpedantic", "-Werror",
        "-I", str(work_root / "cpp"),
        "-I", str(lab_dir),
        str(lab_dir / "lab_algebraic_cli.cpp"),
        "-o", str(bin_path),
    ])
    print(f"[compile] rc={rc}\n{log}", flush=True)
    if rc != 0:
        return 2

    rc, log = run_cmd([str(bin_path), "--self-test"])
    print(f"[self-test] rc={rc}\n{log}", flush=True)
    if rc != 0:
        return 3

    # 1. Upgraded Exp 3 (30b + 20b B/2 vs B/3_horner vs B/3_hybrid)
    print("=== [V3] Running upgraded Exp 3 (B/2 vs B/3_horner vs B/3_hybrid on 4x30b + 3x20b) ===", flush=True)
    e3_dir = work_root / "v3_exp3"
    e3_dir.mkdir(parents=True, exist_ok=True)
    e3_res = {pid: {"head": head_lens[pid]} for pid in EXP3_IDS}
    b2_p, b3_p, hyb_p = {}, {}, {}
    for pid in EXP3_IDS:
        for b3_mode, tag, pmap in [(0, "b2", b2_p), (1, "b3_horner", b3_p), (2, "b3_hybrid", hyb_p)]:
            rc, log = run_cmd([
                str(bin_path), "--mode", "exp3_beam",
                "--puzzles", str(puzzles_csv),
                "--id", pid,
                "--out-dir", str(e3_dir),
                "--b3-mode", str(b3_mode),
                "--beam-width", "8",
            ])
            jf = e3_dir / f"{pid}_{tag}.json"
            if rc == 0 and jf.is_file():
                jd = json.loads(jf.read_text(encoding="utf-8"))
                e3_res[pid][tag] = {k: v for k, v in jd.items() if k != "program"}
                if jd.get("ok") and jd.get("program"):
                    pmap[pid] = jd["program"]
            else:
                e3_res[pid][tag] = {"ok": False, "error": log[-300:]}
        print(
            f"  [V3 EXP3 {pid}] head={head_lens[pid]} "
            f"B2={e3_res[pid]['b2'].get('num_ops')}(ok={e3_res[pid]['b2'].get('ok')},b2={e3_res[pid]['b2'].get('targets_via_b2')}) "
            f"B3={e3_res[pid]['b3_horner'].get('num_ops')}(ok={e3_res[pid]['b3_horner'].get('ok')},b3={e3_res[pid]['b3_horner'].get('targets_via_b3')},b2={e3_res[pid]['b3_horner'].get('targets_via_b2')}) "
            f"Hyb={e3_res[pid]['b3_hybrid'].get('num_ops')}(ok={e3_res[pid]['b3_hybrid'].get('ok')},b3={e3_res[pid]['b3_hybrid'].get('targets_via_b3')},b2={e3_res[pid]['b3_hybrid'].get('targets_via_b2')})",
            flush=True,
        )
    write_csv(out_dir / "v3_exp3_b2.csv", EXP3_IDS, b2_p)
    write_csv(out_dir / "v3_exp3_b3_horner.csv", EXP3_IDS, b3_p)
    write_csv(out_dir / "v3_exp3_hybrid.csv", EXP3_IDS, hyb_p)

    # 2. Exhaustive Exact 1-target + 2-target + shared-hub Algebraic/Div/B3 Sub-DAG LNS on all 16 heads!
    print("=== [V3] Running exact warm_lns (1t + 2t + shared-hub algebraic/div/B3) on all 16 heads ===", flush=True)
    lns_dir = work_root / "v3_lns"
    lns_dir.mkdir(parents=True, exist_ok=True)
    lns_res = {}
    lns_progs = {}

    def run_lns_one(pid: str) -> dict:
        rc, log = run_cmd([
            str(bin_path), "--mode", "warm_lns",
            "--puzzles", str(puzzles_csv),
            "--head-csv", str(head_csv),
            "--id", pid,
            "--out-dir", str(lns_dir),
        ])
        jf = lns_dir / f"{pid}_warm_lns.json"
        if rc == 0 and jf.is_file():
            jd = json.loads(jf.read_text(encoding="utf-8"))
            print(
                f"  [V3 LNS {pid}] head={jd['head_ops']} -> final={jd['final_ops']} (delta={jd['delta']}) "
                f"1t={jd['subsets_tested_1t']}(maxF={jd['max_freed_1t']}) "
                f"2t={jd['subsets_tested_2t']}(maxF={jd['max_freed_2t']}) "
                f"hub={jd['subsets_tested_hub']} wins={jd['wins_accepted']}(div={jd['wins_using_div']},b3={jd['wins_using_b3']}) "
                f"t={jd['elapsed_sec']}s",
                flush=True,
            )
            return jd
        return {"id": pid, "error": log[-300:]}

    with ThreadPoolExecutor(max_workers=4) as ex:
        for jd in ex.map(run_lns_one, BENCH_16):
            pid = jd["id"]
            if jd.get("program"):
                lns_progs[pid] = jd["program"]
            lns_res[pid] = {k: v for k, v in jd.items() if k != "program"}
    write_csv(out_dir / "v3_warm_lns.csv", BENCH_16, lns_progs)

    # 3. Tight ub = head - 1 HiGHS infeasibility / win proof on the 6 puzzles where v2 warm_div timed out!
    print("=== [V3] Running tight ub=head-1 HiGHS proof checks on 6 warm_div puzzles + scored_0701 exp1 ===", flush=True)
    cert_dir = work_root / "v3_cert"
    cert_dir.mkdir(parents=True, exist_ok=True)
    cert_res = {}
    cert_wins = {}
    for pid in TIGHT_DIV_IDS:
        ub = head_lens[pid] - 1
        rc, log = run_cmd([
            str(bin_path), "--mode", "exp2",
            "--puzzles", str(puzzles_csv),
            "--head-csv", str(head_csv),
            "--id", pid,
            "--out-dir", str(cert_dir),
            "--allow-div", "1",
            "--warm", "1",
            "--max-nodes", "240",
            "--max-recipes", "12",
            "--ub-ops", str(ub),
        ])
        hg = cert_dir / f"{pid}_warm_div.hg"
        mo = cert_dir / f"{pid}_warm_div_cert.json"
        rc2, log2 = run_cmd([
            sys.executable, str(milp_py),
            "--in", str(hg),
            "--out", str(mo),
            "--time-limit", "25",
            "--max-rounds", "10",
        ])
        mr = json.loads(mo.read_text(encoding="utf-8")) if mo.is_file() else {"ok": False, "error": log2[-300:]}
        cert_res[pid] = {k: v for k, v in mr.items() if k != "values"}
        print(
            f"  [V3 CERT {pid}] ub={ub} ok={mr.get('ok')} ops={mr.get('num_ops')} "
            f"status={mr.get('status')} nodes={mr.get('num_nodes_in_graph')} "
            f"rec={mr.get('num_recipes_in_graph')} t={mr.get('elapsed_sec')}s",
            flush=True,
        )
        if mr.get("ok"):
            sdir = cert_dir / f"sched_{pid}"
            sdir.mkdir(parents=True, exist_ok=True)
            run_cmd([str(bin_path), "--mode", "schedule", "--puzzles", str(puzzles_csv), "--id", pid, "--in-values", str(mo), "--out-dir", str(sdir)])
            sj = sdir / "scheduled.json"
            if sj.is_file():
                sd = json.loads(sj.read_text(encoding="utf-8"))
                if sd.get("ok"):
                    cert_wins[pid] = sd["program"]
                    cert_res[pid]["scheduled_ops"] = sd["num_ops"]
    if cert_wins:
        write_csv(out_dir / "v3_cert_wins.csv", list(cert_wins.keys()), cert_wins)

    summary = {
        "worker": "cpu-worker-02-v3",
        "wall_sec": round(time.perf_counter() - t_all, 2),
        "v3_exp3": e3_res,
        "v3_warm_lns": lns_res,
        "v3_tight_cert": cert_res,
    }
    (out_dir / "v3_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"=== [V3] DONE wall={summary['wall_sec']}s ===", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
'''


def stage_and_push_dataset(username: str) -> str:
    snap = freeze_head_snapshot()
    r02 = RUN_DIR / "worker02_exp1_runner.py"
    r03 = RUN_DIR / "worker03_exp23_runner.py"
    rv3 = RUN_DIR / "worker_v3_verify_runner.py"
    r02.write_text(WORKER02_RUNNER_SRC, encoding="utf-8")
    r03.write_text(WORKER03_RUNNER_SRC, encoding="utf-8")
    rv3.write_text(WORKER_V3_RUNNER_SRC, encoding="utf-8")

    staged = build_staged_dataset(
        slug=DATASET_SLUG,
        title=DATASET_TITLE,
        username=username,
        includes=[
            "cpp/lab_algebraic",
            "cpp/include/verifier.hpp",
            "cpp/scheduler/reg_sched.hpp",
            "cpp/triwalk_v9",
        ],
        extra_files=[
            (snap, "snapshots/head_16.csv"),
            (r02, "runners/worker02_exp1_runner.py"),
            (r03, "runners/worker03_exp23_runner.py"),
            (rv3, "runners/worker_v3_verify_runner.py"),
        ],
    )
    print(f"[dataset] Staged {staged['file_count']} files ({staged['tar_bytes']} bytes)")
    srv = push_private_dataset(
        stage_dir=Path(staged["stage_dir"]),
        dataset_ref=f"{username}/{DATASET_SLUG}",
        version_notes="Wave 26 Track B lab_algebraic v3 (30b B/3 fix + exact 1t/2t/hub warm_lns + tight ub=head-1 certs)",
    )
    print(f"[dataset] Server-verified private: {json.dumps(srv)}")
    return f"{username}/{DATASET_SLUG}"


def push_cpu_worker(username: str, dataset_ref: str, kernel_slug: str, shard_idx: int, runner_rel: str, puzzle_ids: List[str]) -> str:
    kdir = GEN_DIR / kernel_slug.replace("-", "_")
    kdir.mkdir(parents=True, exist_ok=True)
    script_path = kdir / f"wave26_lab_alg_s{shard_idx}.py"
    meta_path = kdir / "kernel-metadata.json"

    worker_cfg = {
        "batch_id": BATCH_ID,
        "shard_index": shard_idx,
        "num_shards": 2,
        "split": "scored",
        "mode": "cpu",
        "threads": 4,
        "time_budget_sec": 3600,
        "competition_slug": COMPETITION_SLUG,
        "dataset_ref": dataset_ref,
        "puzzle_ids": puzzle_ids,
        "run_cmd": f"python3 {{work_dir}}/{runner_rel}",
    }
    script_path.write_text(render_worker_script(worker_cfg), encoding="utf-8")

    meta = {
        "id": f"{username}/{kernel_slug}",
        "title": slugify_title_from_slug(kernel_slug),
        "code_file": script_path.name,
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
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    kbin = get_kaggle_bin()
    cp = run_cli([kbin, "kernels", "push", "-p", str(kdir)], timeout=180)
    print(cp.stdout.strip())
    if cp.stderr.strip():
        print(cp.stderr.strip())
    if cp.returncode != 0 or "error" in (cp.stdout + cp.stderr).lower():
        raise RuntimeError(f"kaggle kernels push failed for {kernel_slug}: rc={cp.returncode} out={cp.stdout} err={cp.stderr}")

    srv = verify_kernel_private_on_server(f"{username}/{kernel_slug}")
    print(f"[kernel] Server-verified private 4-CPU kernel ({kernel_slug}): {json.dumps(srv)}")
    if not srv.get("is_private", False):
        raise RuntimeError(f"PRIVACY VIOLATION: server reported is_private={srv.get('is_private')}")
    return f"{username}/{kernel_slug}"


def poll_and_pull(refs: List[str], poll_sec: int = 20) -> None:
    kbin = get_kaggle_bin()
    pending = set(refs)
    t0 = time.time()
    while pending:
        for ref in sorted(list(pending)):
            cp = run_cli([kbin, "kernels", "status", ref], timeout=60)
            st = (cp.stdout + cp.stderr).strip()
            print(f"[{int(time.time()-t0):4d}s] {st}", flush=True)
            if "COMPLETE" in st or "ERROR" in st or "CANCEL" in st:
                pending.discard(ref)
        if pending:
            time.sleep(poll_sec)

    for ref in refs:
        slug = ref.split("/")[-1]
        odir = RUN_DIR / slug
        odir.mkdir(parents=True, exist_ok=True)
        cp = run_cli([kbin, "kernels", "output", ref, "-p", str(odir), "-o"], timeout=180)
        print(f"[pull {slug}] rc={cp.returncode}\n{cp.stdout.strip()}", flush=True)
        if cp.stderr.strip():
            print(cp.stderr.strip(), flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["launch", "poll", "run", "v3_verify"], default="run", nargs="?")
    args = ap.parse_args()

    username = get_username()
    q_before = get_quota_summary()
    print(f"[quota before] {json.dumps(q_before)}")

    if args.action == "v3_verify":
        dataset_ref = stage_and_push_dataset(username)
        ref = push_cpu_worker(username, dataset_ref, KERNEL_W02, 0, "runners/worker_v3_verify_runner.py", BENCH_16)
        kbin = get_kaggle_bin()
        t0 = time.time()
        while True:
            cp = run_cli([kbin, "kernels", "status", ref], timeout=60)
            st = (cp.stdout + cp.stderr).strip()
            print(f"[{int(time.time()-t0):4d}s] {st}", flush=True)
            if "COMPLETE" in st or "ERROR" in st or "CANCEL" in st:
                break
            time.sleep(15)
        odir = RUN_DIR / "v3_verify"
        odir.mkdir(parents=True, exist_ok=True)
        cp = run_cli([kbin, "kernels", "output", ref, "-p", str(odir), "-o"], timeout=180)
        print(f"[pull v3_verify] rc={cp.returncode}\n{cp.stdout.strip()}", flush=True)
        q_after = get_quota_summary()
        print(f"[quota after] {json.dumps(q_after)}")
        return 0

    refs = [f"{username}/{KERNEL_W02}", f"{username}/{KERNEL_W03}"]

    if args.action in ("launch", "run"):
        dataset_ref = stage_and_push_dataset(username)
        push_cpu_worker(username, dataset_ref, KERNEL_W02, 0, "runners/worker02_exp1_runner.py", IND_20B)
        push_cpu_worker(username, dataset_ref, KERNEL_W03, 1, "runners/worker03_exp23_runner.py", BENCH_16)

    if args.action in ("poll", "run"):
        poll_and_pull(refs, poll_sec=20)
        q_after = get_quota_summary()
        print(f"[quota after] {json.dumps(q_after)}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
