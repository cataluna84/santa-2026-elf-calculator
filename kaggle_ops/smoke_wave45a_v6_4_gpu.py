#!/usr/bin/env python3
"""Offline smoke wave45a v6 4 gpu recipe. See the RegBeam preparation report for prerequisites."""

from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict

WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORKSPACE_ROOT))

from kaggle_ops.common import COMPETITION_SLUG, DEFAULT_GENERATED_DIR
from kaggle_ops.package_dataset import build_staged_dataset
from kaggle_ops.worker_template import render_worker_script

csv.field_size_limit(16 * 1024 * 1024)

BATCH_ID = "wave45a_regbeam_v6_4_gate2"
DATASET_SLUG = Path(__file__).stem.replace("_", "-")
DATASET_TITLE = "Santa 2026 Wave45A RegBeam v6.4 Gate2 GPU Smoke"
SMOKE_PUZZLE_ID = "scored_0661"  # ind50 headroom puzzle

RUN_DIR = WORKSPACE_ROOT / "runs" / BATCH_ID
HEAD_CSV = WORKSPACE_ROOT / "submissions" / "cleanroom_wave8_current.csv"
PUZZLES_CSV = WORKSPACE_ROOT / "data" / "puzzles.csv"

GATE2_WORKER_SRC = r'''#!/usr/bin/env python3
"""Wave 45A Gate-2 GPU smoke worker (Tesla T4, strictly private, no internet)."""

from __future__ import annotations

import csv
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

SMOKE_PUZZLE_ID = "scored_0661"  # ind50 headroom puzzle


def run_subproc(cmd, cwd: Path, env: dict, timeout_sec: int):
    t0 = time.perf_counter()
    timed_out = False
    proc = subprocess.Popen(
        cmd, cwd=str(cwd), env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, start_new_session=True,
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
            stdout, stderr = proc.communicate(timeout=10)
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
    spec = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    work_dir = Path(spec["work_dir"])
    output_dir = Path(spec["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    puzzles_csv = Path(spec["puzzles_csv"])

    env = dict(os.environ)
    env["OMP_NUM_THREADS"] = "4"
    env["OMP_PROC_BIND"] = "false"

    solver_dir = work_dir / "cuda/regbeam_v6_4_gpu"
    result = {"gate": "wave45a_regbeam_v6_4_gate2_gpu", "steps": {}}

    # Step 1: parallel nvcc + g++ build (fresh workdir -> no clean needed)
    print("[Gate2 Step 1] make -j4 regbeam_v6_4_gpu test_regbeam_v6_4_gpu ...", flush=True)
    rc, to, dt, out, err = run_subproc(
        ["make", "-j4", "regbeam_v6_4_gpu", "test_regbeam_v6_4_gpu"],
        solver_dir, env, 170,
    )
    (output_dir / "gate2_build.log").write_text(
        f"rc={rc} timed_out={to} dt={dt}s\n=== STDOUT ===\n{out}\n=== STDERR ===\n{err}\n",
        encoding="utf-8",
    )
    result["steps"]["build"] = {"rc": rc, "timed_out": to, "sec": dt}
    if rc != 0 or to:
        print(f"[GATE2 BUILD FAIL] rc={rc} timed_out={to}\n{out[-4000:]}\n{err[-4000:]}", flush=True)
        result["passed"] = False
        result["error"] = "build_failed"
        (output_dir / "gate2_summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        return 1
    print(f"[Gate2 Step 1] Build OK in {dt}s", flush=True)

    # Step 2: trimmed GPU unit-test smoke (v6.4 filter: 5 suites)
    print("[Gate2 Step 2] ./test_regbeam_v6_4_gpu v6_4 ...", flush=True)
    trc, tto, tdt, tout, terr = run_subproc(
        ["./test_regbeam_v6_4_gpu", "v6_4"], solver_dir, env, 120,
    )
    (output_dir / "gate2_unit_tests.log").write_text(
        f"rc={trc} timed_out={tto} dt={tdt}s\n=== STDOUT ===\n{tout}\n=== STDERR ===\n{terr}\n",
        encoding="utf-8",
    )
    result["steps"]["unit_tests"] = {
        "rc": trc, "timed_out": tto, "sec": tdt,
        "pass_marker_seen": "ALL REGBEAM_V6_4_GPU TESTS PASSED (5 run" in tout,
    }
    print(tout, flush=True)
    if trc != 0 or tto or not result["steps"]["unit_tests"]["pass_marker_seen"]:
        print(f"[GATE2 UNIT TEST FAIL] rc={trc} timed_out={tto}\n{terr[-4000:]}", flush=True)
        result["passed"] = False
        result["error"] = "unit_tests_failed"
        (output_dir / "gate2_summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        return 1
    print(f"[Gate2 Step 2] GPU unit-test smoke PASSED in {tdt}s", flush=True)

    # Step 3: 20s scored_0661 1-puzzle e2e (hybrid + Overshoot-QR + Factor-Down + Anchor-Shift)
    init_csv = work_dir / "inputs/init_scored_0661.csv"
    out_csv = output_dir / "smoke_scored_0661_best.csv"
    stats_json = output_dir / "smoke_scored_0661_stats.json"
    print(f"[Gate2 Step 3] 20s {SMOKE_PUZZLE_ID} e2e (--lns-mode hybrid)...", flush=True)
    e2e_cmd = [
        str(solver_dir / "regbeam_v6_4_gpu"),
        "--puzzles", str(puzzles_csv),
        "--ids", "scored_0661",
        "--lns-init", str(init_csv),
        "--lns-time-sec", "20",
        "--lns-iter-sec", "4",
        "--lns-warm-sec", "3",
        "--lns-mode", "hybrid",
        "--enable-overshoot-qr",
        "--enable-anchor-shift",
        "--bloom-mb", "2048",
        "--beam-width", "16384",
        "--expand-width", "8192",
        "--seed", "450061",
        "--out-csv", str(out_csv),
        "--stats-json", str(stats_json),
    ]
    erc, eto, edt, eout, eerr = run_subproc(e2e_cmd, solver_dir, env, 90)
    (output_dir / "gate2_e2e.log").write_text(
        "$ " + " ".join(e2e_cmd) + f"\nrc={erc} timed_out={eto} dt={edt}s\n=== STDOUT ===\n{eout}\n=== STDERR ===\n{eerr}\n",
        encoding="utf-8",
    )
    result["steps"]["e2e"] = {"rc": erc, "timed_out": eto, "sec": edt}
    print(eout[-3000:], flush=True)
    if erc != 0 or eto or not out_csv.is_file():
        print(f"[GATE2 E2E FAIL] rc={erc} timed_out={eto}\n{eerr[-4000:]}", flush=True)
        result["passed"] = False
        result["error"] = "e2e_failed"
        (output_dir / "gate2_summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        return 1
    print(f"[Gate2 Step 3] e2e OK in {edt}s", flush=True)

    # Step 4: remote independent src.verifier check of the produced program
    sys.path.insert(0, str(work_dir))
    from src.verifier import load_puzzles, verify_program

    puzzles = load_puzzles(puzzles_csv)
    head_map = {}
    with init_csv.open("r", encoding="utf-8", newline="") as f:
        r = csv.reader(f)
        next(r, None)
        for row in r:
            if len(row) >= 2 and row[0].strip():
                head_map[row[0].strip()] = row[1].strip()
    best_map = {}
    with out_csv.open("r", encoding="utf-8", newline="") as f:
        r = csv.reader(f)
        next(r, None)
        for row in r:
            if len(row) >= 2 and row[0].strip():
                best_map[row[0].strip()] = row[1].strip()

    pid = "scored_0661"
    verify_rec = {"present": pid in best_map}
    if pid in best_map:
        vr = verify_program(puzzles[pid], best_map[pid], program_json=best_map[pid], compute_diagnostics=True)
        hv = verify_program(puzzles[pid], head_map[pid], program_json=head_map[pid], compute_diagnostics=True)
        verify_rec = {
            "present": True,
            "valid": vr.valid,
            "ops": vr.length,
            "peak_live_regs": vr.peak_live_regs,
            "head_ops": hv.length,
            "head_peak": hv.peak_live_regs,
            "delta_vs_head": vr.length - hv.length,
        }
        if not vr.valid or vr.peak_live_regs > puzzles[pid].registers:
            result["passed"] = False
            result["error"] = "remote_verify_failed"
            result["verify"] = verify_rec
            (output_dir / "gate2_summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
            return 1
    else:
        result["passed"] = False
        result["error"] = "missing_output_csv_row"
        result["verify"] = verify_rec
        (output_dir / "gate2_summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        return 1

    result["passed"] = True
    result["verify"] = verify_rec
    result["wall_sec"] = round(time.perf_counter() - t_all, 2)
    (output_dir / "gate2_summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)
    print(f"[GATE2 PASS] wall={result['wall_sec']}s verify={verify_rec}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''


def extract_head_program(pid: str) -> str:
    with HEAD_CSV.open("r", encoding="utf-8", newline="") as f:
        r = csv.reader(f)
        next(r, None)
        for row in r:
            if len(row) >= 2 and row[0].strip() == pid:
                return row[1].strip()
    raise RuntimeError(f"Head program for {pid} not found in {HEAD_CSV}")


def build_stage(username: str) -> Dict[str, Any]:
    RUN_DIR.mkdir(parents=True, exist_ok=True)

    staged_inputs = RUN_DIR / "staged_inputs"
    staged_inputs.mkdir(parents=True, exist_ok=True)
    extra_files = []

    init_csv = staged_inputs / "init_scored_0661.csv"
    prog = extract_head_program(SMOKE_PUZZLE_ID)
    with init_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "program"])
        w.writerow([SMOKE_PUZZLE_ID, prog])
    extra_files.append((init_csv, "inputs/init_scored_0661.csv"))

    worker_path = staged_inputs / "wave45a_gate2_worker.py"
    worker_path.write_text(GATE2_WORKER_SRC, encoding="utf-8")
    extra_files.append((worker_path, "inputs/wave45a_gate2_worker.py"))

    bundle_info = build_staged_dataset(
        slug=DATASET_SLUG,
        title=DATASET_TITLE,
        username=username,
        includes=[
            "cuda/regbeam_v6_4_gpu",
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
    kdir = gen_dir / "shard_00"
    kdir.mkdir(parents=True, exist_ok=True)

    worker_cfg = {
        "batch_id": BATCH_ID,
        "shard_index": 0,
        "num_shards": 1,
        "split": "scored",
        "puzzle_ids": [SMOKE_PUZZLE_ID],
        "mode": "gpu",
        "threads": 4,
        "time_budget_sec": 300,
        "build_timeout_sec": 200,
        "competition_slug": COMPETITION_SLUG,
        "dataset_ref": f"{username}/{DATASET_SLUG}",
        "build_cmd": "",
        "run_cmd": "python3 inputs/wave45a_gate2_worker.py {shard_spec}",
    }
    code_file = "worker_00.py"
    (kdir / code_file).write_text(render_worker_script(worker_cfg), encoding="utf-8")

    return bundle_info


def analyze_gate(gpu_remaining: float) -> None:
    out_root = RUN_DIR / "outputs"
    summary_path = out_root / "shard_00" / "gate2_summary.json"
    if not summary_path.is_file():
        raise RuntimeError(f"Missing gate2_summary.json in kernel output ({summary_path})")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    print("=== WAVE 45A GATE-2 (T4) RESULT ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)

    # Local independent verification of the smoke CSV with src.verifier
    smoke_csv = out_root / "shard_00" / "smoke_scored_0661_best.csv"
    local_ok = False
    local_vr: Dict[str, Any] = {}
    if smoke_csv.is_file():
        cp = subprocess.run(
            [
                sys.executable, "-m", "src.verifier",
                "--submission", str(smoke_csv),
                "--puzzles", str(PUZZLES_CSV),
                "--allow-partial", "--json",
            ],
            cwd=str(WORKSPACE_ROOT), capture_output=True, text=True, check=False,
        )
        if cp.returncode == 0:
            local_vr = json.loads(cp.stdout)
            local_ok = int(local_vr.get("valid_count", 0)) >= 1
            print(
                f"[local verify] valid={local_vr.get('valid_count')}/{local_vr.get('expected_count')} "
                f"total_score={local_vr.get('total_score')} errors={local_vr.get('error_count')}",
                flush=True,
            )
        else:
            print(f"[local verify FAILED] rc={cp.returncode}\n{cp.stdout}\n{cp.stderr}", flush=True)

    steps = summary.get("steps", {})
    gate_ok = (
        summary.get("passed") is True
        and local_ok
        and gpu_remaining >= 0.30
    )
    result = {
        "gate": "wave45a_regbeam_v6_4_gate2_gpu",
        "passed": gate_ok,
        "remote_summary": summary,
        "local_verify": local_vr,
        "gpu_remaining_hours": gpu_remaining,
        "build_sec": steps.get("build", {}).get("sec"),
        "unit_tests_sec": steps.get("unit_tests", {}).get("sec"),
        "e2e_sec": steps.get("e2e", {}).get("sec"),
        "worker_wall_sec": summary.get("wall_sec"),
    }
    (RUN_DIR / "gate2_result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    if not gate_ok:
        raise SystemExit(f"[GATE 2 FAIL] passed={summary.get('passed')} local_ok={local_ok} gpu_remaining={gpu_remaining}")
    print(
        f"[GATE 2 PASS] build={result['build_sec']}s tests={result['unit_tests_sec']}s "
        f"e2e={result['e2e_sec']}s worker_wall={result['worker_wall_sec']}s "
        f"gpu_remaining={gpu_remaining}h",
        flush=True,
    )
