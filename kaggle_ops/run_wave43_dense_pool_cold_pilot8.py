"""wave43 dense pool cold pilot8: prepare private worker files or verify existing outputs."""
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

BATCH_ID = "wave43_dense_pool_cold_pilot8"
DATASET_SLUG = dataset(BATCH_ID)
DATASET_TITLE = "Santa 2026 Wave43 Dense Pool Cold Pilot8"
WORKER_SLUG = worker(5)

IND60_IDS: Tuple[str, ...] = (
    "scored_0444",
    "scored_0612",
    "scored_0183",
    "scored_0249",
)
IND50_IDS: Tuple[str, ...] = (
    "scored_0001",
    "scored_0004",
    "scored_0865",
    "scored_0447",
)
# Interleave ind60 and ind50 so rolling checkpoints report both strata early
PILOT8_IDS: Tuple[str, ...] = (
    "scored_0444",
    "scored_0001",
    "scored_0612",
    "scored_0004",
    "scored_0183",
    "scored_0865",
    "scored_0249",
    "scored_0447",
)

SEC_PER_PUZZLE = 360
THREADS = 4
TABLE_BITS = 28
BASE_SEED = 430181
WALL_GUARD_SEC = 4200  # 70 min soft guard (expected ~48 min + ~1 min build/tests)

RUN_DIR = WORKSPACE_ROOT / "runs" / BATCH_ID
HEAD_CSV = WORKSPACE_ROOT / "submissions" / "cleanroom_wave8_current.csv"
PUZZLES_CSV = WORKSPACE_ROOT / "data" / "puzzles.csv"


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


def run_cli_verifier(csv_path: Path) -> Tuple[bool, Dict[str, Any]]:
    cp = subprocess.run(
        [
            sys.executable,
            "-m",
            "src.verifier",
            "--submission",
            str(csv_path),
            "--puzzles",
            str(PUZZLES_CSV),
            "--allow-partial",
            "--json",
        ],
        cwd=str(WORKSPACE_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    if cp.returncode != 0:
        print(
            f"[FAIL] src.verifier failed on {csv_path.name} (rc={cp.returncode}):\n"
            f"{cp.stdout}\n{cp.stderr}",
            flush=True,
        )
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
"""Remote Kaggle CPU worker for Wave 43 (Clean-Room DensePool-First Cold-Basis Pilot-8).

Execution sequence (strictly zero local compute):
  Step 0: Quick hardware, RAM, CPU, and g++ version check.
  Step 1: Remote compilation (`make clean && make all` in cpp/dense_pool_cold) with
          -O3 -std=c++20 -march=native -fopenmp -pthread -Wall -Wextra -Wpedantic -Werror.
          Aborts immediately on any warning or build error.
  Step 2: Remote execution of `./test_dense_pool_cold` (10 unit tests).
          Aborts immediately on any test failure.
  Step 3: Pure-cold per-puzzle execution (`./dense_pool_cold`) on all 8 Pilot-8 puzzles,
          independent Python `src.verifier.verify_program` verification, and rolling
          checkpoints written to /kaggle/working/ after EVERY puzzle.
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
    raise FileNotFoundError("Could not locate competition puzzles.csv under /kaggle/input")


def run_subproc(
    cmd: list[str],
    cwd: Path,
    env: dict[str, str],
    timeout_sec: int,
) -> tuple[int, bool, float, str, str]:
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


def main() -> int:
    t_all = time.perf_counter()
    spec_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("shard_spec.json")
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    work_dir = Path(spec["work_dir"])
    output_dir = Path(spec["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    puzzles_csv = find_puzzles_csv(spec.get("puzzles_csv"))

    sys.path.insert(0, str(work_dir))
    from src.verifier import load_puzzles, verify_program

    plan = json.loads((work_dir / "inputs" / "pilot8_plan.json").read_text(encoding="utf-8"))
    ordered_ids: list[str] = list(plan["ordered_ids"])
    items_by_id = {it["id"]: it for it in plan["items"]}
    sec_per_puzzle = int(plan["sec_per_puzzle"])
    threads = int(plan["threads"])
    table_bits = int(plan["table_bits"])
    base_seed = int(plan["base_seed"])
    wall_guard_sec = int(plan["wall_guard_sec"])

    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = str(threads)

    # Step 0: Hardware check
    hw: dict[str, object] = {}
    for key, cmd in (
        ("nproc", ["nproc"]),
        ("gxx_version", ["g++", "--version"]),
        ("free_h", ["free", "-h"]),
    ):
        rc, _, _, out, err = run_subproc(cmd, work_dir, env, 15)
        hw[key] = (out or err).strip().splitlines()[:3]
    print(f"[Step 0] Hardware: {json.dumps(hw)}", flush=True)

    # Step 1: Remote -Werror build
    cpp_dir = work_dir / "cpp" / "dense_pool_cold"
    rc_b, to_b, dt_b, out_b, err_b = run_subproc(
        ["make", "clean"], cpp_dir, env, 60
    )
    rc_b, to_b, dt_b, out_b, err_b = run_subproc(
        ["make", "all"], cpp_dir, env, 180
    )
    build_info = {
        "rc": rc_b,
        "timed_out": to_b,
        "elapsed_sec": dt_b,
        "stdout": out_b[-4000:],
        "stderr": err_b[-4000:],
        "zero_warnings": (rc_b == 0 and "warning:" not in (out_b + err_b).lower()),
    }
    (output_dir / "build_result.json").write_text(
        json.dumps(build_info, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"[Step 1] Remote build rc={rc_b} dt={dt_b}s zero_warnings={build_info['zero_warnings']}",
        flush=True,
    )
    if rc_b != 0 or to_b:
        print(f"[FATAL] Build failed!\nSTDOUT:\n{out_b}\nSTDERR:\n{err_b}", flush=True)
        return 10

    # Step 2: Remote unit tests (10/10 must PASS!)
    rc_t, to_t, dt_t, out_t, err_t = run_subproc(
        ["./test_dense_pool_cold"], cpp_dir, env, 180
    )
    test_info = {
        "rc": rc_t,
        "timed_out": to_t,
        "elapsed_sec": dt_t,
        "stdout": out_t[-8000:],
        "stderr": err_t[-4000:],
    }
    (output_dir / "unit_test_result.json").write_text(
        json.dumps(test_info, indent=2) + "\n", encoding="utf-8"
    )
    print(f"[Step 2] Unit tests rc={rc_t} dt={dt_t}s\n{out_t}", flush=True)
    if rc_t != 0 or to_t:
        print(f"[FATAL] Unit tests failed!\nSTDERR:\n{err_t}", flush=True)
        return 11

    # Step 3: Pure-cold Pilot-8 solve with rolling checkpoints
    puzzles = load_puzzles(puzzles_csv)
    cold_map: dict[str, str] = {}
    winners_map: dict[str, str] = {}
    per_puzzle_records: list[dict[str, object]] = []
    solver_bin = cpp_dir / "dense_pool_cold"

    for idx, pid in enumerate(ordered_ids):
        elapsed_total = time.perf_counter() - t_all
        rem_wall = wall_guard_sec - elapsed_total
        if rem_wall < 60:
            print(f"[WARN] Wall guard reached before {pid} ({elapsed_total:.1f}s), stopping.", flush=True)
            break

        p_budget = min(sec_per_puzzle, max(60, int(rem_wall - 30)))
        out_json = output_dir / f"telem_{pid}.json"
        out_prog = output_dir / f"prog_{pid}.txt"
        seed = base_seed + idx * 1009

        cmd = [
            str(solver_bin),
            "--puzzles-csv", str(puzzles_csv),
            "--puzzle-id", pid,
            "--time-sec", str(p_budget),
            "--threads", str(threads),
            "--table-bits", str(table_bits),
            "--seed", str(seed),
            "--out-json", str(out_json),
            "--out-prog", str(out_prog),
        ]
        print(
            f"[Step 3][{idx+1}/{len(ordered_ids)}] Solving {pid} ({items_by_id[pid]['stratum']}, "
            f"Head={items_by_id[pid]['head_ops']} ops) budget={p_budget}s ...",
            flush=True,
        )
        rc_p, to_p, dt_p, out_p, err_p = run_subproc(cmd, cpp_dir, env, p_budget + 120)
        (output_dir / f"stderr_{pid}.log").write_text(err_p[-16000:], encoding="utf-8")

        head_ops = int(items_by_id[pid]["head_ops"])
        head_peak = int(items_by_id[pid]["head_peak"])
        rec: dict[str, object] = {
            "id": pid,
            "stratum": items_by_id[pid]["stratum"],
            "n_targets": int(items_by_id[pid]["n_targets"]),
            "head_ops": head_ops,
            "head_peak": head_peak,
            "rc": rc_p,
            "timed_out": to_p,
            "wall_sec": dt_p,
            "valid": False,
        }

        if rc_p == 0 and out_prog.is_file() and out_json.is_file():
            prog_str = out_prog.read_text(encoding="utf-8").strip()
            telem = json.loads(out_json.read_text(encoding="utf-8"))
            vr = verify_program(puzzles[pid], prog_str, program_json=prog_str, compute_diagnostics=True)
            rec["valid"] = bool(vr.valid)
            rec["verify_error"] = vr.error
            if vr.valid:
                cold_map[pid] = prog_str
                delta = vr.length - head_ops
                rec["cold_ops"] = vr.length
                rec["cold_ops_per_target"] = round(vr.length / max(1, rec["n_targets"]), 4)
                rec["head_ops_per_target"] = round(head_ops / max(1, rec["n_targets"]), 4)
                rec["delta_vs_head"] = delta
                rec["cold_peak"] = vr.peak_live_regs
                rec["best_arm"] = telem.get("best_arm")
                rec["arm_a_ops"] = telem.get("arm_a", {}).get("total_ops")
                rec["arm_b_ops"] = telem.get("arm_b", {}).get("total_ops")
                rec["arm_c_ops"] = telem.get("arm_c", {}).get("total_ops")
                rec["telemetry"] = telem
                if delta < 0:
                    winners_map[pid] = prog_str
                print(
                    f"  -> {pid}: COLD={vr.length} ({rec['cold_ops_per_target']:.3f}/T) vs "
                    f"Head={head_ops} ({rec['head_ops_per_target']:.3f}/T) delta={delta:+d} "
                    f"pk={vr.peak_live_regs} best={rec['best_arm']} "
                    f"(A={rec['arm_a_ops']} B={rec['arm_b_ops']} C={rec['arm_c_ops']}) dt={dt_p}s",
                    flush=True,
                )
            else:
                print(f"  -> [VERIFY FAIL] {pid}: {vr.error}", flush=True)
        else:
            print(f"  -> [SOLVER FAIL] {pid}: rc={rc_p} to={to_p}\n{err_p[-1500:]}", flush=True)

        per_puzzle_records.append(rec)

        # Rolling checkpoints after every puzzle!
        write_csv_map(output_dir / "cold_final_8.csv", ordered_ids, cold_map)
        write_csv_map(output_dir / "winners_dense_pool_cold_8.csv", ordered_ids, winners_map)
        summary = {
            "batch_id": plan["batch_id"],
            "hardware": hw,
            "build": {k: v for k, v in build_info.items() if k not in ("stdout", "stderr")},
            "unit_tests_rc": rc_t,
            "unit_tests_sec": dt_t,
            "completed_count": len(per_puzzle_records),
            "valid_count": sum(1 for r in per_puzzle_records if r.get("valid")),
            "winners_count": len(winners_map),
            "wall_sec": round(time.perf_counter() - t_all, 2),
            "per_puzzle": per_puzzle_records,
        }
        (output_dir / "pilot8_summary.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )

    print(
        f"[DONE] Completed {len(per_puzzle_records)}/{len(ordered_ids)} puzzles, "
        f"valid={len(cold_map)}, strict_head_beats={len(winners_map)}, "
        f"wall={time.perf_counter() - t_all:.1f}s",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''


def build_pilot8_stage() -> Dict[str, Any]:
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    staged_inputs_dir = RUN_DIR / "staged_inputs"
    staged_inputs_dir.mkdir(parents=True, exist_ok=True)

    puzzles = load_puzzles(PUZZLES_CSV)
    head_map = load_csv_map(HEAD_CSV)

    items: List[Dict[str, Any]] = []
    init_map: Dict[str, str] = {}
    for pid in PILOT8_IDS:
        stratum = "ind60" if pid in IND60_IDS else "ind50"
        pz = puzzles[pid]
        prog_str = head_map[pid]
        vr = verify_program(pz, prog_str, program_json=prog_str, compute_diagnostics=True)
        if not vr.valid:
            raise RuntimeError(f"Head program invalid on {pid}: {vr.error}")
        max_t = max(pz.targets)
        headroom = round(pz.value_limit / max_t, 4) if max_t > 0 else 0.0
        init_map[pid] = prog_str
        items.append({
            "id": pid,
            "stratum": stratum,
            "n_starts": len(pz.starting_values),
            "n_targets": len(pz.targets),
            "max_bits": max(t.bit_length() for t in pz.targets),
            "value_limit_headroom": headroom,
            "head_ops": vr.length,
            "head_ops_per_target": round(vr.length / len(pz.targets), 4),
            "head_peak": vr.peak_live_regs,
        })

    init_csv = RUN_DIR / "head_baseline_8.csv"
    write_csv_map(init_csv, list(PILOT8_IDS), init_map)
    ok_ver, ver_res = run_cli_verifier(init_csv)
    if not ok_ver:
        raise RuntimeError("Local src.verifier check failed on head_baseline_8.csv!")

    ind60_ops = sum(x["head_ops"] for x in items if x["stratum"] == "ind60")
    ind50_ops = sum(x["head_ops"] for x in items if x["stratum"] == "ind50")
    ind60_t = sum(x["n_targets"] for x in items if x["stratum"] == "ind60")
    ind50_t = sum(x["n_targets"] for x in items if x["stratum"] == "ind50")

    plan = {
        "batch_id": BATCH_ID,
        "dataset_slug": DATASET_SLUG,
        "worker_slug": WORKER_SLUG,
        "head_csv": str(HEAD_CSV),
        "sec_per_puzzle": SEC_PER_PUZZLE,
        "threads": THREADS,
        "table_bits": TABLE_BITS,
        "base_seed": BASE_SEED,
        "wall_guard_sec": WALL_GUARD_SEC,
        "ordered_ids": list(PILOT8_IDS),
        "ind60_head_ops": ind60_ops,
        "ind60_targets": ind60_t,
        "ind60_head_ops_per_t": round(ind60_ops / ind60_t, 4),
        "ind50_head_ops": ind50_ops,
        "ind50_targets": ind50_t,
        "ind50_head_ops_per_t": round(ind50_ops / ind50_t, 4),
        "total_head_ops": ind60_ops + ind50_ops,
        "head_verified": ver_res,
        "items": items,
    }
    plan_path = staged_inputs_dir / "pilot8_plan.json"
    plan_path.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    (RUN_DIR / "pilot8_plan.json").write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")

    worker_runner_path = staged_inputs_dir / "wave43_dense_pool_cold_worker.py"
    worker_runner_path.write_text(REMOTE_WORKER_RUNNER_SRC, encoding="utf-8")

    extra_files: List[Tuple[Path, str]] = [
        (plan_path, "inputs/pilot8_plan.json"),
        (worker_runner_path, "inputs/wave43_dense_pool_cold_worker.py"),
    ]

    username = OWNER
    bundle_info = build_staged_dataset(
        slug=DATASET_SLUG,
        title=DATASET_TITLE,
        username=username,
        includes=[
            "cpp/dense_pool_cold",
            "cpp/include/verifier.hpp",
            "src/__init__.py",
            "src/verifier.py",
        ],
        extra_files=extra_files,
        workspace_root=WORKSPACE_ROOT,
    )

    kdir = DEFAULT_GENERATED_DIR / BATCH_ID / "worker_00"
    kdir.mkdir(parents=True, exist_ok=True)
    worker_cfg = {
        "batch_id": BATCH_ID,
        "shard_index": 0,
        "num_shards": 1,
        "split": "scored",
        "puzzle_ids": list(PILOT8_IDS),
        "mode": "cpu",
        "threads": THREADS,
        "time_budget_sec": WALL_GUARD_SEC,
        "competition_slug": COMPETITION_SLUG,
        "dataset_ref": f"{username}/{DATASET_SLUG}",
        "build_cmd": "",
        "run_cmd": "python3 inputs/wave43_dense_pool_cold_worker.py {shard_spec}",
    }
    code_file = "worker_00.py"
    (kdir / code_file).write_text(render_worker_script(worker_cfg), encoding="utf-8")

    meta: Dict[str, Any] = {
        "id": f"{username}/{WORKER_SLUG}",
        "title": slugify_title_from_slug(WORKER_SLUG),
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

    manifest = {
        "batch_id": BATCH_ID,
        "dataset_ref": f"{username}/{DATASET_SLUG}",
        "kernel_ref": meta["id"],
        "kernel_dir": str(kdir),
        "bundle_info": bundle_info,
        "plan_path": str(RUN_DIR / "pilot8_plan.json"),
        "is_private": meta["is_private"],
        "enable_gpu": meta["enable_gpu"],
        "enable_tpu": meta["enable_tpu"],
        "enable_internet": meta["enable_internet"],
    }
    (RUN_DIR / "stage_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    print(
        f"[stage] cohort=8 (ind60={ind60_ops} ops, {plan['ind60_head_ops_per_t']:.3f}/T; "
        f"ind50={ind50_ops} ops, {plan['ind50_head_ops_per_t']:.3f}/T; total={ind60_ops + ind50_ops} ops)",
        flush=True,
    )
    print(
        f"[stage] bundle: {bundle_info['file_count']} files, {bundle_info['tar_bytes']} bytes -> "
        f"{bundle_info['stage_dir']}",
        flush=True,
    )
    print(
        f"[stage] kernel: {meta['id']} private={meta['is_private']} gpu={meta['enable_gpu']} "
        f"tpu={meta['enable_tpu']} net={meta['enable_internet']}",
        flush=True,
    )
    return manifest


def verify_outputs() -> None:
    raw_dir = RUN_DIR / "outputs_raw"
    cold_src = raw_dir / "cold_final_8.csv"
    win_src = raw_dir / "winners_dense_pool_cold_8.csv"
    if not cold_src.is_file():
        raise FileNotFoundError(f"Missing {cold_src} in downloaded kernel output!")

    puzzles = load_puzzles(PUZZLES_CSV)
    head_map = load_csv_map(HEAD_CSV)
    cold_map = load_csv_map(cold_src)

    cold_dst = RUN_DIR / "cold_final_8.csv"
    write_csv_map(cold_dst, list(PILOT8_IDS), cold_map)
    ok_cold, ver_cold = run_cli_verifier(cold_dst)
    if not ok_cold:
        raise RuntimeError("Local src.verifier FAILED on cold_final_8.csv!")

    winners_map: Dict[str, str] = {}
    rows: List[Dict[str, Any]] = []
    for pid in PILOT8_IDS:
        stratum = "ind60" if pid in IND60_IDS else "ind50"
        pz = puzzles[pid]
        vr_h = verify_program(pz, head_map[pid], program_json=head_map[pid], compute_diagnostics=True)
        vr_c = verify_program(pz, cold_map[pid], program_json=cold_map[pid], compute_diagnostics=True) if pid in cold_map else None
        if vr_c and vr_c.valid and vr_c.length < vr_h.length:
            winners_map[pid] = cold_map[pid]
        rows.append({
            "id": pid,
            "stratum": stratum,
            "n_targets": len(pz.targets),
            "head_ops": vr_h.length,
            "head_peak": vr_h.peak_live_regs,
            "cold_ops": vr_c.length if (vr_c and vr_c.valid) else None,
            "cold_peak": vr_c.peak_live_regs if (vr_c and vr_c.valid) else None,
            "delta_vs_head": (vr_c.length - vr_h.length) if (vr_c and vr_c.valid) else None,
        })

    win_dst = RUN_DIR / "winners_dense_pool_cold_8.csv"
    write_csv_map(win_dst, list(PILOT8_IDS), winners_map)
    ver_win = None
    if winners_map:
        ok_w, ver_win = run_cli_verifier(win_dst)
        if not ok_w:
            raise RuntimeError("Local src.verifier FAILED on winners_dense_pool_cold_8.csv!")

    # Copy remote summary & build/test JSONs into RUN_DIR for convenient access
    for fn in ("pilot8_summary.json", "build_result.json", "unit_test_result.json"):
        src_f = raw_dir / fn
        if src_f.is_file():
            (RUN_DIR / fn).write_text(src_f.read_text(encoding="utf-8"), encoding="utf-8")

    local_report = {
        "batch_id": BATCH_ID,
        "cold_verified": ver_cold,
        "winners_count": len(winners_map),
        "winners_verified": ver_win,
        "rows": rows,
    }
    (RUN_DIR / "local_verify_summary.json").write_text(
        json.dumps(local_report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(local_report, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("stage", "verify"))
    if parser.parse_args().action == "stage":
        build_pilot8_stage()
    else:
        verify_outputs()
