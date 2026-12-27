"""wave45b sm hub lns pilot20: prepare private worker files or verify existing outputs."""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORKSPACE_ROOT))

from kaggle_ops.common import (
    COMPETITION_SLUG, DEFAULT_GENERATED_DIR, enforce_private_kernel_metadata,
    slugify_title_from_slug,
)
from kaggle_ops.cpu_archive import OWNER, dataset, worker
from kaggle_ops.cpu_archive import stage_bundle as build_staged_dataset
from kaggle_ops.worker_template import render_worker_script
from src.verifier import load_puzzles, verify_program

csv.field_size_limit(16 * 1024 * 1024)

BATCH_ID = "wave45b_sm_hub_lns_pilot20"
DATASET_SLUG = dataset(BATCH_ID)
DATASET_TITLE = "Santa 2026 Wave45B SM-Hub-LNS Pilot20"

SHARED_55_64_IDS: Tuple[str, ...] = ("scored_0714", "scored_0923", "scored_0896", "scored_0691", "scored_0079")
SHARED_46_54_IDS: Tuple[str, ...] = ("scored_0517", "scored_0274", "scored_0653", "scored_0927", "scored_0383")
MULT_46_54_IDS: Tuple[str, ...] = ("scored_0528", "scored_0205", "scored_0740", "scored_0757", "scored_0824")
MULT_36_45_IDS: Tuple[str, ...] = ("scored_0972", "scored_0601", "scored_0704", "scored_0451", "scored_0960")
PILOT20_IDS: Tuple[str, ...] = SHARED_55_64_IDS + SHARED_46_54_IDS + MULT_46_54_IDS + MULT_36_45_IDS

STRATUM_MAP: Dict[str, str] = {
    **{p: "shared_55_64" for p in SHARED_55_64_IDS},
    **{p: "shared_46_54" for p in SHARED_46_54_IDS},
    **{p: "mult_46_54" for p in MULT_46_54_IDS},
    **{p: "mult_36_45" for p in MULT_36_45_IDS},
}

# 5 puzzles per worker (mixed shared/mult), strictly on the 4 assigned CPU workers.
SHARD_ASSIGNMENTS: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    (worker(2), ("scored_0714", "scored_0517", "scored_0528", "scored_0972", "scored_0896")),
    (worker(3), ("scored_0923", "scored_0274", "scored_0205", "scored_0601", "scored_0691")),
    (worker(4), ("scored_0927", "scored_0653", "scored_0740", "scored_0704", "scored_0079")),
    (worker(5), ("scored_0383", "scored_0757", "scored_0824", "scored_0451", "scored_0960")),
)

BASE_SEED = 450012
SEC_PER_PUZZLE = 150
TW9_POLISH_SEC = 20
RUN_DIR = WORKSPACE_ROOT / "runs" / BATCH_ID
HEAD_CSV = WORKSPACE_ROOT / "submissions" / "cleanroom_wave8_current.csv"
PUZZLES_CSV = WORKSPACE_ROOT / "data" / "puzzles.csv"
HEAD_TOTAL_REF = 135665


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


def run_cli_verifier(csv_path: Path, allow_partial: bool = True) -> Tuple[bool, Dict[str, Any]]:
    cmd = [
        sys.executable,
        "-m",
        "src.verifier",
        "--submission",
        str(csv_path),
        "--puzzles",
        str(PUZZLES_CSV),
        "--json",
    ]
    if allow_partial:
        cmd.append("--allow-partial")
    cp = subprocess.run(
        cmd,
        cwd=str(WORKSPACE_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    if cp.returncode != 0:
        print(f"[FAIL] src.verifier failed on {csv_path.name} (rc={cp.returncode}):\n{cp.stdout}\n{cp.stderr}", flush=True)
        return False, {"returncode": cp.returncode, "stdout": cp.stdout, "stderr": cp.stderr}
    parsed = json.loads(cp.stdout)
    print(
        f"[VERIFIED] {csv_path.name}: valid={parsed.get('valid_count')}/{parsed.get('expected_count')} "
        f"total_score={parsed.get('total_score')} pk48={parsed.get('peak_live_at_cap_count')} "
        f"errors={parsed.get('error_count')}",
        flush=True,
    )
    return True, parsed


REMOTE_WORKER_RUNNER_SRC = r'''#!/usr/bin/env python3
"""Remote Kaggle CPU worker for Wave 45B Pilot-20 (Clean-Room SM-Hub-LNS).

Sequence:
  Step 1: Compile cpp/sm_hub_lns (-Wall -Wextra -Wpedantic -Werror, 0 warnings)
          and cpp/triwalk_v9 (for 20s polish). Abort immediately on any error.
  Step 2: Run ./test_sm_hub_lns unit tests. Abort immediately on any failure.
  Step 3: For each assigned puzzle:
          - Run SM-Hub-LNS (150s) on the Head program.
          - Independently verify the raw candidate via src.verifier.
          - Run 20s triwalk_v9 polish on the raw candidate.
          - Monotone best selection vs Head; rolling verified checkpoints after EVERY puzzle.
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


def load_csv_map(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    if not path.is_file():
        return out
    with path.open("r", encoding="utf-8", newline="") as f:
        r = csv.reader(f)
        next(r, None)
        for row in r:
            if len(row) >= 2 and row[0].strip():
                out[row[0].strip()] = row[1].strip()
    return out


def write_csv_map(path: Path, ids: list[str], prog_map: dict[str, str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "program"])
        for pid in ids:
            if pid in prog_map:
                w.writerow([pid, prog_map[pid]])


def find_puzzles_csv(hint: str | None) -> Path:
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
    raise FileNotFoundError("Could not locate puzzles.csv under /kaggle/input")


def run_subproc(cmd: list[str], cwd: Path, env: dict[str, str], timeout_sec: int) -> tuple[int, bool, float, str, str]:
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
            stdout, stderr = proc.communicate(timeout=5)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            stdout, stderr = proc.communicate()
        rc = -15
    return rc, timed_out, round(time.perf_counter() - t0, 3), stdout, stderr


def main() -> int:
    t_all = time.perf_counter()
    spec_path = Path(sys.argv[1])
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    shard_idx = int(spec["shard_index"])
    work_dir = Path(spec["work_dir"])
    output_dir = Path(spec["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    puzzles_csv = find_puzzles_csv(spec.get("puzzles_csv"))

    sys.path.insert(0, str(work_dir))
    from src.verifier import load_puzzles, verify_program

    plan_path = work_dir / f"inputs/shard_{shard_idx:02d}_plan.json"
    init_csv = work_dir / f"inputs/shard_{shard_idx:02d}_init.csv"
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    ordered_ids: list[str] = list(plan["ordered_ids"])
    threads = int(plan.get("threads", 4))
    sec_per_pz = int(plan.get("sec_per_puzzle", 150))
    tw9_sec = int(plan.get("tw9_polish_sec", 20))
    base_seed = int(plan.get("base_seed", 450012))

    env = dict(os.environ)
    env["OMP_NUM_THREADS"] = str(threads)
    env["OMP_PROC_BIND"] = "false"

    puzzles = load_puzzles(puzzles_csv)
    init_map = load_csv_map(init_csv)
    init_vr = {
        pid: verify_program(puzzles[pid], init_map[pid], program_json=init_map[pid], compute_diagnostics=True)
        for pid in ordered_ids
    }

    # Step 1A: Build cpp/sm_hub_lns (strict 0-warning gate)
    solver_dir = work_dir / "cpp/sm_hub_lns"
    print(f"[Step 1A s{shard_idx:02d}] Compiling cpp/sm_hub_lns with -Wall -Wextra -Wpedantic -Werror...", flush=True)
    rc, to, dt, out, err = run_subproc(["make", "clean"], solver_dir, env, 60)
    rc, to, dt, out, err = run_subproc(["make", "all"], solver_dir, env, 300)
    (output_dir / f"shard_{shard_idx:02d}_build_sm.log").write_text(
        f"rc={rc} dt={dt}s\n=== STDOUT ===\n{out}\n=== STDERR ===\n{err}\n", encoding="utf-8"
    )
    if rc != 0 or to:
        print(f"[BUILD FAIL sm_hub_lns] rc={rc}\n{out}\n{err}", flush=True)
        return 1
    print(f"[Step 1A s{shard_idx:02d}] Build OK in {dt}s (0 warnings)", flush=True)

    # Step 1B: Build cpp/triwalk_v9 for short polish
    tw9_dir = work_dir / "cpp/triwalk_v9"
    print(f"[Step 1B s{shard_idx:02d}] Compiling cpp/triwalk_v9...", flush=True)
    rc2, to2, dt2, out2, err2 = run_subproc(["make", "clean"], tw9_dir, env, 60)
    rc2, to2, dt2, out2, err2 = run_subproc(["make", "triwalk_v9"], tw9_dir, env, 300)
    (output_dir / f"shard_{shard_idx:02d}_build_tw9.log").write_text(
        f"rc={rc2} dt={dt2}s\n=== STDOUT ===\n{out2}\n=== STDERR ===\n{err2}\n", encoding="utf-8"
    )
    tw9_available = (rc2 == 0 and not to2 and (tw9_dir / "triwalk_v9").is_file())
    print(f"[Step 1B s{shard_idx:02d}] triwalk_v9 build ok={tw9_available} in {dt2}s", flush=True)

    # Step 2: Run unit tests (strict gate — abort on any failure!)
    print(f"[Step 2 s{shard_idx:02d}] Running ./test_sm_hub_lns...", flush=True)
    trc, tto, tdt, tout, terr = run_subproc(["./test_sm_hub_lns"], solver_dir, env, 300)
    (output_dir / f"shard_{shard_idx:02d}_unit_tests.log").write_text(
        f"rc={trc} timed_out={tto} dt={tdt}s\n=== STDOUT ===\n{tout}\n=== STDERR ===\n{terr}\n",
        encoding="utf-8",
    )
    print(tout, flush=True)
    if trc != 0 or tto:
        print(f"[UNIT TEST FAIL] rc={trc} timed_out={tto}\n{terr}", flush=True)
        return 1
    print(f"[Step 2 s{shard_idx:02d}] All unit tests PASSED in {tdt}s", flush=True)

    # Step 3: Solve assigned Pilot-20 puzzles
    sm_bin = solver_dir / "sm_hub_lns"
    tw9_bin = tw9_dir / "triwalk_v9"

    sm_raw_map: dict[str, str] = {}
    tw9_pol_map: dict[str, str] = {}
    best_map: dict[str, str] = {pid: init_map[pid] for pid in ordered_ids}
    best_vr = {pid: init_vr[pid] for pid in ordered_ids}
    per_puzzle_records: list[dict] = []

    for idx, pid in enumerate(ordered_ids):
        p_dir = work_dir / f"pz_{pid}"
        p_dir.mkdir(parents=True, exist_ok=True)
        p_seed = base_seed + shard_idx * 10000 + idx * 101
        p_report = p_dir / "report.json"
        p_out_csv = p_dir / "sm_best.csv"

        cmd = [
            str(sm_bin),
            "--puzzles", str(puzzles_csv),
            "--init", str(init_csv),
            "--ids", pid,
            "--time-budget", str(sec_per_pz),
            "--threads", str(threads),
            "--seed", str(p_seed),
            "--beam", "48",
            "--max-ops", "6",
            "--out-csv", str(p_out_csv),
            "--json-report", str(p_report),
        ]
        print(
            f"[Puzzle {idx+1}/{len(ordered_ids)} s{shard_idx:02d}] {pid} "
            f"(stratum={plan['stratum_by_id'][pid]}, head={init_vr[pid].length}, pk={init_vr[pid].peak_live_regs})",
            flush=True,
        )
        rc, to, dt, out, err = run_subproc(cmd, work_dir, env, int(sec_per_pz * 1.6 + 180))
        (output_dir / f"shard_{shard_idx:02d}_{pid}_sm.log").write_text(
            f"$ {' '.join(cmd)}\nrc={rc} timed_out={to} dt={dt}s\n=== STDOUT ===\n{out}\n=== STDERR ===\n{err}\n",
            encoding="utf-8",
        )
        print(out.strip(), flush=True)

        # Independently verify the SM-Hub-LNS raw candidate via src.verifier
        sm_progs = load_csv_map(p_out_csv)
        sm_ops = -1
        sm_pk = -1
        if pid in sm_progs:
            vr_s = verify_program(puzzles[pid], sm_progs[pid], program_json=sm_progs[pid], compute_diagnostics=True)
            if vr_s.valid and vr_s.peak_live_regs <= puzzles[pid].registers:
                sm_raw_map[pid] = sm_progs[pid]
                sm_ops, sm_pk = vr_s.length, vr_s.peak_live_regs

        # Short triwalk_v9 polish on the raw candidate
        pol_ops = sm_ops
        pol_pk = sm_pk
        if pid in sm_raw_map:
            tw9_pol_map[pid] = sm_raw_map[pid]
        if tw9_available and pid in sm_raw_map:
            pol_in = p_dir / "tw9_in.csv"
            pol_out = p_dir / "tw9_out.csv"
            write_csv_map(pol_in, [pid], {pid: sm_raw_map[pid]})
            tcmd = [
                str(tw9_bin),
                "--puzzles", str(puzzles_csv),
                "--init", str(pol_in),
                "--ids", pid,
                "--seconds-per-puzzle", str(tw9_sec),
                "--threads", str(threads),
                "--seed", str(p_seed + 777),
                "--out-csv", str(pol_out),
                "--quiet",
            ]
            trc2, tto2, tdt2, tout2, terr2 = run_subproc(tcmd, work_dir, env, tw9_sec * 3 + 60)
            pmap = load_csv_map(pol_out)
            if pid in pmap:
                vrp = verify_program(puzzles[pid], pmap[pid], program_json=pmap[pid], compute_diagnostics=True)
                if vrp.valid and vrp.peak_live_regs <= puzzles[pid].registers:
                    if vrp.length < pol_ops or (vrp.length == pol_ops and vrp.peak_live_regs < pol_pk):
                        tw9_pol_map[pid] = pmap[pid]
                        pol_ops, pol_pk = vrp.length, vrp.peak_live_regs
            print(f"  [TW9 {tw9_sec}s] {pid}: sm_raw={sm_ops} -> pol={pol_ops} (pk={pol_pk}) dt={tdt2}s", flush=True)

        # Monotone best selection vs Head
        for cand_str in (sm_raw_map.get(pid), tw9_pol_map.get(pid)):
            if not cand_str:
                continue
            cvr = verify_program(puzzles[pid], cand_str, program_json=cand_str, compute_diagnostics=True)
            if not cvr.valid or cvr.peak_live_regs > puzzles[pid].registers:
                continue
            cur = best_vr[pid]
            if cvr.length < cur.length or (cvr.length == cur.length and cvr.peak_live_regs < cur.peak_live_regs):
                best_map[pid] = cand_str
                best_vr[pid] = cvr

        diag_obj = {}
        if p_report.is_file():
            try:
                rep_data = json.loads(p_report.read_text(encoding="utf-8"))
                if rep_data.get("puzzles"):
                    diag_obj = rep_data["puzzles"][0]
            except Exception:
                pass

        rec = {
            "id": pid,
            "stratum": plan["stratum_by_id"][pid],
            "head_ops": init_vr[pid].length,
            "head_peak": init_vr[pid].peak_live_regs,
            "sm_raw_ops": sm_ops,
            "sm_raw_peak": sm_pk,
            "tw9_pol_ops": pol_ops,
            "tw9_pol_peak": pol_pk,
            "best_ops": best_vr[pid].length,
            "best_peak": best_vr[pid].peak_live_regs,
            "delta_vs_head": best_vr[pid].length - init_vr[pid].length,
            "sm_elapsed_sec": dt,
            "diag": diag_obj,
        }
        per_puzzle_records.append(rec)

        # Rolling checkpoints after EVERY puzzle
        write_csv_map(output_dir / f"shard_{shard_idx:02d}_best.csv", ordered_ids, best_map)
        write_csv_map(output_dir / f"shard_{shard_idx:02d}_sm_raw.csv", [p for p in ordered_ids if p in sm_raw_map], sm_raw_map)
        write_csv_map(output_dir / f"shard_{shard_idx:02d}_tw9_pol.csv", [p for p in ordered_ids if p in tw9_pol_map], tw9_pol_map)

        telem = {
            "shard_index": shard_idx,
            "worker_slug": plan["worker_slug"],
            "unit_tests_passed": True,
            "build_zero_warnings": True,
            "completed_puzzles": len(per_puzzle_records),
            "total_puzzles": len(ordered_ids),
            "wall_sec": round(time.perf_counter() - t_all, 2),
            "per_puzzle": per_puzzle_records,
        }
        (output_dir / f"shard_{shard_idx:02d}_telemetry.json").write_text(
            json.dumps(telem, indent=2) + "\n", encoding="utf-8"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''


def build_stage() -> Dict[str, Any]:
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    staged_inputs = RUN_DIR / "staged_inputs"
    staged_inputs.mkdir(parents=True, exist_ok=True)

    puzzles = load_puzzles(PUZZLES_CSV)
    head_map = load_csv_map(HEAD_CSV)

    init_map: Dict[str, str] = {}
    for pid in PILOT20_IDS:
        pz = puzzles[pid]
        vr = verify_program(pz, head_map[pid], program_json=head_map[pid], compute_diagnostics=True)
        if not vr.valid:
            raise RuntimeError(f"Head invalid for {pid}: {vr.error}")
        init_map[pid] = head_map[pid]

    init_csv = RUN_DIR / "init_head_20.csv"
    write_csv_map(init_csv, list(PILOT20_IDS), init_map)
    ok_ver, ver_res = run_cli_verifier(init_csv)
    if not ok_ver:
        raise RuntimeError("init_head_20.csv failed local src.verifier!")

    extra_files: List[Tuple[Path, str]] = []
    worker_runner_path = staged_inputs / "wave45b_sm_hub_lns_worker.py"
    worker_runner_path.write_text(REMOTE_WORKER_RUNNER_SRC, encoding="utf-8")
    extra_files.append((worker_runner_path, "inputs/wave45b_sm_hub_lns_worker.py"))

    shard_plans: List[Dict[str, Any]] = []
    for si, (wslug, s_ids_tup) in enumerate(SHARD_ASSIGNMENTS):
        s_ids = list(s_ids_tup)
        s_init_csv = staged_inputs / f"shard_{si:02d}_init.csv"
        write_csv_map(s_init_csv, s_ids, init_map)
        extra_files.append((s_init_csv, f"inputs/shard_{si:02d}_init.csv"))

        s_plan = {
            "batch_id": BATCH_ID,
            "shard_index": si,
            "num_shards": len(SHARD_ASSIGNMENTS),
            "worker_slug": wslug,
            "ordered_ids": s_ids,
            "stratum_by_id": {p: STRATUM_MAP[p] for p in s_ids},
            "threads": 4,
            "sec_per_puzzle": SEC_PER_PUZZLE,
            "tw9_polish_sec": TW9_POLISH_SEC,
            "base_seed": BASE_SEED,
        }
        s_plan_path = staged_inputs / f"shard_{si:02d}_plan.json"
        s_plan_path.write_text(json.dumps(s_plan, indent=2) + "\n", encoding="utf-8")
        extra_files.append((s_plan_path, f"inputs/shard_{si:02d}_plan.json"))
        shard_plans.append(s_plan)

    username = OWNER
    bundle_info = build_staged_dataset(
        slug=DATASET_SLUG,
        title=DATASET_TITLE,
        username=username,
        includes=[
            "cpp/sm_hub_lns",
            "cpp/triwalk_v9",
            "cpp/include/verifier.hpp",
            "cpp/scheduler/reg_sched.hpp",
            "src/__init__.py",
            "src/verifier.py",
        ],
        extra_files=extra_files,
        workspace_root=WORKSPACE_ROOT,
    )

    gen_dir = DEFAULT_GENERATED_DIR / BATCH_ID
    gen_dir.mkdir(parents=True, exist_ok=True)
    kernel_dirs: List[Dict[str, Any]] = []

    for sp in shard_plans:
        si = int(sp["shard_index"])
        wslug = str(sp["worker_slug"])
        kdir = gen_dir / f"shard_{si:02d}"
        kdir.mkdir(parents=True, exist_ok=True)

        worker_cfg = {
            "batch_id": BATCH_ID,
            "shard_index": si,
            "num_shards": len(SHARD_ASSIGNMENTS),
            "split": "scored",
            "puzzle_ids": sp["ordered_ids"],
            "mode": "cpu",
            "threads": 4,
            "time_budget_sec": 3600,
            "competition_slug": COMPETITION_SLUG,
            "dataset_ref": f"{username}/{DATASET_SLUG}",
            "build_cmd": "",
            "run_cmd": "python3 inputs/wave45b_sm_hub_lns_worker.py {shard_spec}",
        }
        code_file = f"worker_{si:02d}.py"
        (kdir / code_file).write_text(render_worker_script(worker_cfg), encoding="utf-8")

        meta: Dict[str, Any] = {
            "id": f"{username}/{wslug}",
            "title": slugify_title_from_slug(wslug),
            "code_file": code_file,
            "language": "python",
            "kernel_type": "script",
            "is_private": True,
            "enable_gpu": False,
            "enable_tpu": False,
            "enable_internet": False,
            "dataset_sources": [f"{username}/{DATASET_SLUG}"],
            "competition_sources": [COMPETITION_SLUG],
            "kernel_sources": [],
            "model_sources": [],
        }
        enforce_private_kernel_metadata(meta)
        (kdir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        kernel_dirs.append({
            "shard_index": si,
            "kernel_ref": meta["id"],
            "kernel_dir": str(kdir),
            "is_private": meta["is_private"],
            "enable_gpu": meta["enable_gpu"],
            "enable_tpu": meta["enable_tpu"],
            "enable_internet": meta["enable_internet"],
            "puzzles": sp["ordered_ids"],
        })

    manifest = {
        "batch_id": BATCH_ID,
        "dataset_ref": f"{username}/{DATASET_SLUG}",
        "bundle_info": bundle_info,
        "init_verified": ver_res,
        "kernels": kernel_dirs,
    }
    (RUN_DIR / "stage_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[stage] Staged {bundle_info['file_count']} files ({bundle_info['tar_bytes']} bytes)", flush=True)
    for kd in kernel_dirs:
        print(
            f"[stage] shard {kd['shard_index']}: {kd['kernel_ref']} private={kd['is_private']} "
            f"gpu={kd['enable_gpu']} internet={kd['enable_internet']} puzzles={kd['puzzles']}",
            flush=True,
        )
    return manifest


def verify_outputs() -> None:
    m = json.loads((RUN_DIR / "stage_manifest.json").read_text(encoding="utf-8"))

    puzzles = load_puzzles(PUZZLES_CSV)
    init_map = load_csv_map(RUN_DIR / "init_head_20.csv")
    init_vr = {
        pid: verify_program(puzzles[pid], init_map[pid], program_json=init_map[pid], compute_diagnostics=True)
        for pid in PILOT20_IDS
    }

    sm_raw_all: Dict[str, str] = {}
    tw9_pol_all: Dict[str, str] = {}
    best_all: Dict[str, str] = dict(init_map)
    best_vr = dict(init_vr)
    telem_by_pid: Dict[str, Dict[str, Any]] = {}

    out_root = RUN_DIR / "outputs"
    out_root.mkdir(parents=True, exist_ok=True)

    for k in m["kernels"]:
        si = int(k["shard_index"])
        sdir = out_root / f"shard_{si:02d}"
        sdir.mkdir(parents=True, exist_ok=True)

        for fname, dst in (
            (f"shard_{si:02d}_sm_raw.csv", sm_raw_all),
            (f"shard_{si:02d}_tw9_pol.csv", tw9_pol_all),
        ):
            for pid, pstr in load_csv_map(sdir / fname).items():
                dst[pid] = pstr

        for pid, pstr in load_csv_map(sdir / f"shard_{si:02d}_best.csv").items():
            if pid not in puzzles:
                continue
            cvr = verify_program(puzzles[pid], pstr, program_json=pstr, compute_diagnostics=True)
            if cvr.valid and cvr.peak_live_regs <= puzzles[pid].registers:
                cur = best_vr[pid]
                if cvr.length < cur.length or (cvr.length == cur.length and cvr.peak_live_regs < cur.peak_live_regs):
                    best_all[pid] = pstr
                    best_vr[pid] = cvr

        tpath = sdir / f"shard_{si:02d}_telemetry.json"
        if tpath.is_file():
            tobj = json.loads(tpath.read_text(encoding="utf-8"))
            for rec in tobj.get("per_puzzle", []):
                if isinstance(rec, dict) and rec.get("id"):
                    telem_by_pid[str(rec["id"])] = rec

    # Write & strictly verify every candidate CSV locally with src.verifier
    for name, mp in (
        ("pilot20_sm_raw.csv", sm_raw_all),
        ("pilot20_tw9_pol.csv", tw9_pol_all),
        ("pilot20_best.csv", best_all),
    ):
        ids_present = [p for p in PILOT20_IDS if p in mp]
        if ids_present:
            cpath = RUN_DIR / name
            write_csv_map(cpath, ids_present, mp)
            ok, _ = run_cli_verifier(cpath)
            if not ok:
                raise RuntimeError(f"Local src.verifier FAILED on {name}!")

    # Crisp summary table
    print("\n=== WAVE 45B SM-HUB-LNS PILOT-20 SUMMARY ===", flush=True)
    print(f"{'ID':<12} {'Stratum':<12} {'Head':>5} {'SMRaw':>6} {'+TW9':>5} {'Best':>5} {'Delta':>6}", flush=True)
    wins: Dict[str, str] = {}
    for pid in PILOT20_IDS:
        h = init_vr[pid].length
        rec = telem_by_pid.get(pid, {})
        s_raw = rec.get("sm_raw_ops", -1)
        pol = rec.get("tw9_pol_ops", -1)
        b = best_vr[pid].length
        d = b - h
        print(f"{pid:<12} {STRATUM_MAP[pid]:<12} {h:>5} {s_raw:>6} {pol:>5} {b:>5} {d:>+6}", flush=True)
        if b < h or (b == h and best_vr[pid].peak_live_regs < init_vr[pid].peak_live_regs):
            wins[pid] = best_all[pid]

    tot_h = sum(init_vr[p].length for p in PILOT20_IDS)
    tot_b = sum(best_vr[p].length for p in PILOT20_IDS)
    print(f"TOTAL: Head={tot_h} -> Best={tot_b} (delta={tot_b - tot_h:+d}, strict_wins={len(wins)}/20)", flush=True)

    # Rip-mode / anchor diagnostics across the pilot
    agg: Dict[str, Any] = {
        "rip_attempts": {"hub_cluster": 0, "worst_cone": 0, "macro_suffix": 0},
        "rip_completes": {"hub_cluster": 0, "worst_cone": 0, "macro_suffix": 0},
        "rip_accepts": {"hub_cluster": 0, "worst_cone": 0, "macro_suffix": 0},
        "anchors_discovered": 0,
        "anchor_wins": 0,
        "beam_completes": 0,
        "pack_fails": 0,
    }
    for pid in PILOT20_IDS:
        rec = telem_by_pid.get(pid, {})
        diag = rec.get("diag", {}) if isinstance(rec, dict) else {}
        for key in ("rip_attempts", "rip_completes", "rip_accepts"):
            src = diag.get(key, {})
            for k2, v2 in src.items():
                if k2 in agg[key]:
                    agg[key][k2] += int(v2)
        for f in ("anchors_discovered", "anchor_wins", "beam_completes", "pack_fails"):
            agg[f] += int(diag.get(f, 0))
    print(f"RIP DIAG: {json.dumps(agg)}", flush=True)

    summary_out = {
        "total_head": tot_h,
        "total_best": tot_b,
        "total_delta": tot_b - tot_h,
        "strict_wins": list(wins.keys()),
        "aggregate": agg,
        "per_puzzle": telem_by_pid,
    }
    (RUN_DIR / "pilot20_summary.json").write_text(json.dumps(summary_out, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("stage", "verify"))
    if parser.parse_args().action == "stage":
        build_stage()
    else:
        verify_outputs()
