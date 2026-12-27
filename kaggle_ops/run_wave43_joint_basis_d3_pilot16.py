"""wave43 joint basis d3 pilot16: prepare private worker files or verify existing outputs."""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import time
from collections import Counter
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

BATCH_ID = "wave43_1_joint_basis_qr_v2_pilot16"
DATASET_SLUG = dataset(BATCH_ID)
DATASET_TITLE = "Santa 2026 Wave43 Joint Basis D3 Pilot16"

IND60_IDS: Tuple[str, ...] = (
    "scored_0444",
    "scored_0612",
    "scored_0183",
    "scored_0002",
    "scored_0249",
    "scored_0774",
    "scored_0446",
    "scored_0581",
)
IND50_IDS: Tuple[str, ...] = (
    "scored_0001",
    "scored_0004",
    "scored_0865",
    "scored_0447",
    "scored_0661",
    "scored_0209",
    "scored_0357",
    "scored_0905",
)
PILOT16_IDS: Tuple[str, ...] = IND60_IDS + IND50_IDS

CPU4_WORKER_SLUGS: Tuple[str, ...] = (
    worker(1),
    worker(2),
    worker(3),
    worker(4),
)
TPU_WORKER_SLUG = "research-tpu"

BASE_SEED = 430016
GO_IND60_MEAN_DELTA = -10.0
GO_IND50_MEAN_DELTA = -6.0
GO_TOTAL_DELTA = -128
NOGO_MEAN_DELTA = -3.0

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
"""Remote Kaggle worker for Wave 43 Pilot-16 (Clean-Room JointBasis-D3-Exact).

Execution sequence (strictly zero local compute):
  Step 0: Hardware, cgroup RAM, CPU ISA, and OpenMP probe (5s on CPU, 30s on TPU).
  Step 1: Remote compilation (`make clean && make all` in cpp/joint_basis_d3) with
          -O3 -std=c++20 -march=native -fopenmp -pthread -Wall -Wextra -Wpedantic -Werror.
          Aborts immediately on any warning or build error.
  Step 2: Remote execution of `./test_joint_basis_d3` (14 unit tests).
          Aborts immediately on any test failure.
  Step 3: Per-puzzle Macro-LNS execution (`./joint_basis_d3 --mode macro-lns --ram-gb auto`)
          with independent `src.verifier.verify_program` checks, strict monotone acceptance
          on (length, peak_live_regs), and rolling checkpoints after EVERY puzzle.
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


def read_text_safe(path: str, max_chars: int = 4000) -> str:
    p = Path(path)
    if not p.is_file():
        return ""
    try:
        return p.read_text(encoding="utf-8", errors="replace")[:max_chars]
    except Exception as exc:
        return f"<err: {exc}>"


def run_hardware_probe(work_dir: Path, env: dict[str, str], backend: str) -> dict:
    t0 = time.perf_counter()
    _, _, _, nproc_out, _ = run_subproc(["nproc"], work_dir, env, 15)
    _, _, _, lscpu_out, _ = run_subproc(["lscpu"], work_dir, env, 15)
    _, _, _, gxx_out, _ = run_subproc(["g++", "--version"], work_dir, env, 15)
    _, _, _, free_out, _ = run_subproc(["free", "-h"], work_dir, env, 15)
    probe = {
        "backend": backend,
        "nproc": nproc_out.strip(),
        "gxx_version": gxx_out.strip().splitlines()[0] if gxx_out.strip() else "",
        "free_h": free_out.strip(),
        "cgroup_v2_memory_max": read_text_safe("/sys/fs/cgroup/memory.max", 128).strip(),
        "cgroup_v2_memory_current": read_text_safe("/sys/fs/cgroup/memory.current", 128).strip(),
        "cgroup_v2_cpu_max": read_text_safe("/sys/fs/cgroup/cpu.max", 128).strip(),
        "meminfo_head": "\n".join(read_text_safe("/proc/meminfo", 2000).splitlines()[:8]),
        "lscpu_head": "\n".join(lscpu_out.splitlines()[:24]),
    }
    if backend == "tpu":
        # Lightweight JAX device probe (bounded to <=20s inside the 30s probe window)
        jrc, jto, jdt, jout, jerr = run_subproc(
            [
                sys.executable,
                "-c",
                "import jax; devs = jax.devices(); print('jax_devices=', len(devs), [str(d) for d in devs])",
            ],
            work_dir,
            env,
            20,
        )
        probe["jax_probe"] = {
            "rc": jrc,
            "timed_out": jto,
            "elapsed_sec": jdt,
            "stdout": jout.strip()[:500],
            "stderr": jerr.strip()[:500],
        }
    probe["probe_elapsed_sec"] = round(time.perf_counter() - t0, 2)
    return probe


def main() -> int:
    t_all = time.perf_counter()
    if len(sys.argv) < 2:
        print("Usage: wave43_joint_basis_d3_worker.py <shard_spec.json>", file=sys.stderr)
        return 2

    spec = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    shard_idx = int(spec["shard_index"])
    work_dir = Path(spec["work_dir"]).resolve()
    output_dir = Path(spec["output_dir"]).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    sys.path.insert(0, str(work_dir))
    from src.verifier import load_puzzles, verify_program

    puzzles_csv = find_puzzles_csv(spec.get("puzzles_csv"))
    puzzles = load_puzzles(puzzles_csv)

    plan = json.loads((work_dir / f"inputs/shard_{shard_idx:02d}_plan.json").read_text(encoding="utf-8"))
    backend: str = str(plan["backend"])
    ordered_ids: list[str] = list(plan["ordered_ids"])
    sec_per_pz: int = int(plan["sec_per_puzzle"])
    threads: int = int(plan["threads"])
    beam_width: int = int(plan["beam_width"])
    ram_gb: str = str(plan["ram_gb"])
    base_seed: int = int(plan["base_seed"])
    wall_guard_sec: int = int(plan["wall_guard_sec"])
    item_by_id = {x["id"]: x for x in plan["items"]}

    init_csv = work_dir / f"inputs/shard_{shard_idx:02d}_init.csv"
    init_map = load_csv_map(init_csv)

    init_vr = {}
    for pid in ordered_ids:
        vr = verify_program(puzzles[pid], init_map[pid], program_json=init_map[pid], compute_diagnostics=True)
        if not vr.valid:
            raise RuntimeError(f"Invalid init program for {pid}: {vr.error}")
        init_vr[pid] = vr

    env = os.environ.copy()
    if threads > 0:
        env["OMP_NUM_THREADS"] = str(threads)

    # =========================================================================
    # Step 0: Hardware / RAM / cgroup / OpenMP Probe
    # =========================================================================
    hw_probe = run_hardware_probe(work_dir, env, backend)
    (output_dir / f"shard_{shard_idx:02d}_hw_probe.json").write_text(
        json.dumps(hw_probe, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"[Step 0 s{shard_idx:02d}] backend={backend} nproc={hw_probe['nproc']} "
        f"g++='{hw_probe['gxx_version']}' cg_mem_max={hw_probe['cgroup_v2_memory_max']} "
        f"probe_dt={hw_probe['probe_elapsed_sec']}s",
        flush=True,
    )

    # =========================================================================
    # Step 1: Remote strict -Werror compilation (`make clean && make all`)
    # =========================================================================
    solver_dir = work_dir / "cpp/joint_basis_d3"
    b_rc, b_to, b_dt, b_out, b_err = run_subproc(
        ["bash", "-lc", "make clean && make all"], solver_dir, env, 300
    )
    (output_dir / f"shard_{shard_idx:02d}_build.log").write_text(
        f"$ make clean && make all\nrc={b_rc} timed_out={b_to} elapsed={b_dt}s\n"
        f"=== STDOUT ===\n{b_out}\n=== STDERR ===\n{b_err}\n",
        encoding="utf-8",
    )
    print(f"[Step 1 s{shard_idx:02d}] make all rc={b_rc} dt={b_dt}s", flush=True)
    if b_rc != 0 or b_to:
        print((b_out + "\n" + b_err)[-4000:], flush=True)
        return 1

    # =========================================================================
    # Step 2: Remote Unit Tests (`./test_joint_basis_d3`, abort on any failure!)
    # =========================================================================
    t_rc, t_to, t_dt, t_out, t_err = run_subproc(
        [str(solver_dir / "test_joint_basis_d3")], solver_dir, env, 180
    )
    (output_dir / f"shard_{shard_idx:02d}_unit_tests.log").write_text(
        f"$ ./test_joint_basis_d3\nrc={t_rc} timed_out={t_to} elapsed={t_dt}s\n"
        f"=== STDOUT ===\n{t_out}\n=== STDERR ===\n{t_err}\n",
        encoding="utf-8",
    )
    print(f"[Step 2 s{shard_idx:02d}] unit_tests rc={t_rc} dt={t_dt}s", flush=True)
    print(t_out[-2000:], flush=True)
    if t_rc != 0 or t_to:
        print(t_err[-2000:], flush=True)
        return 1

    # =========================================================================
    # Step 3: Per-Puzzle Macro-LNS Solving + Independent Verifier + Checkpoints
    # =========================================================================
    bin_path = solver_dir / "joint_basis_d3"
    best_map = {pid: init_map[pid] for pid in ordered_ids}
    best_vr = {pid: init_vr[pid] for pid in ordered_ids}
    raw_map: dict[str, str] = {}
    per_puzzle_records: list[dict] = []
    invalid_blocked = 0
    regressed_blocked = 0

    for idx, pid in enumerate(ordered_ids):
        elapsed_now = time.perf_counter() - t_all
        if elapsed_now > wall_guard_sec:
            print(
                f"[GUARD s{shard_idx:02d}] elapsed={elapsed_now:.1f}s > {wall_guard_sec}s; stopping cleanly.",
                flush=True,
            )
            break

        p_dir = work_dir / f"pz_{pid}"
        p_dir.mkdir(parents=True, exist_ok=True)
        p_raw_csv = p_dir / "out.csv"
        p_seed = base_seed + shard_idx * 10000 + idx * 101
        cmd = [
            str(bin_path),
            "--puzzles", str(puzzles_csv),
            "--init", str(init_csv),
            "--mode", "macro-lns",
            "--ids", pid,
            "--seconds-per-puzzle", str(sec_per_pz),
            "--threads", str(threads),
            "--ram-gb", ram_gb,
            "--beam-width", str(beam_width),
            "--seed", str(p_seed),
            "--out-csv", str(p_raw_csv),
            "--out-dir", str(p_dir),
            "--verbose",
        ]
        p_timeout = int(sec_per_pz * 1.45 + 180)
        print(
            f"[Puzzle {idx+1}/{len(ordered_ids)} s{shard_idx:02d}] {pid} "
            f"({item_by_id[pid]['stratum']}, init_ops={init_vr[pid].length}, pk={init_vr[pid].peak_live_regs}) "
            f"sec={sec_per_pz} ram={ram_gb} elapsed={elapsed_now:.1f}s",
            flush=True,
        )
        rc, to, dt, out, err = run_subproc(cmd, work_dir, env, p_timeout)
        (output_dir / f"shard_{shard_idx:02d}_{pid}.log").write_text(
            f"$ {' '.join(cmd)}\nrc={rc} timed_out={to} elapsed={dt}s\n"
            f"=== STDOUT ===\n{out}\n=== STDERR ===\n{err}\n",
            encoding="utf-8",
        )

        # Harvest candidate from CSV or per-puzzle JSON
        cand_prog = None
        cand_map = load_csv_map(p_raw_csv)
        if pid in cand_map:
            cand_prog = cand_map[pid]
        p_json = p_dir / f"{pid}.json"
        p_stats = {}
        if p_json.is_file():
            try:
                raw_json_txt = p_json.read_text(encoding="utf-8")
                obj = json.loads(raw_json_txt)
                p_stats = obj.get("stats", {})
                # Persist per-puzzle telemetry (without duplicating full program) so worker_template.py cannot overwrite it!
                (output_dir / f"shard_{shard_idx:02d}_{pid}_stats.json").write_text(
                    json.dumps(
                        {
                            "id": pid,
                            "valid": obj.get("valid"),
                            "init_ops": obj.get("init_ops"),
                            "init_peak": obj.get("init_peak"),
                            "best_ops": obj.get("best_ops"),
                            "best_peak": obj.get("best_peak"),
                            "delta_ops": obj.get("delta_ops"),
                            "elapsed_sec": obj.get("elapsed_sec"),
                            "ram_budget_bytes": obj.get("ram_budget_bytes"),
                            "stats": p_stats,
                        },
                        indent=2,
                    )
                    + "\n",
                    encoding="utf-8",
                )
                if cand_prog is None and isinstance(obj.get("program"), list):
                    cand_prog = json.dumps(obj["program"], separators=(",", ":"))
            except Exception:
                pass

        if cand_prog is not None:
            raw_map[pid] = cand_prog
            cvr = verify_program(puzzles[pid], cand_prog, program_json=cand_prog, compute_diagnostics=True)
            if not cvr.valid or cvr.peak_live_regs > puzzles[pid].registers:
                invalid_blocked += 1
            else:
                ivr = best_vr[pid]
                if cvr.length < ivr.length or (
                    cvr.length == ivr.length and cvr.peak_live_regs < ivr.peak_live_regs
                ):
                    best_map[pid] = cand_prog
                    best_vr[pid] = cvr
                elif cvr.length > ivr.length or (
                    cvr.length == ivr.length and cvr.peak_live_regs > ivr.peak_live_regs
                ):
                    regressed_blocked += 1

        rec = {
            "id": pid,
            "stratum": item_by_id[pid]["stratum"],
            "init_ops": init_vr[pid].length,
            "best_ops": best_vr[pid].length,
            "delta_ops": best_vr[pid].length - init_vr[pid].length,
            "init_peak": init_vr[pid].peak_live_regs,
            "best_peak": best_vr[pid].peak_live_regs,
            "rc": rc,
            "timed_out": to,
            "elapsed_sec": dt,
            "stats": p_stats,
        }
        per_puzzle_records.append(rec)

        # Rolling verified monotone checkpoint after EVERY puzzle!
        write_csv_map(output_dir / f"shard_{shard_idx:02d}_best.csv", ordered_ids, best_map)
        write_csv_map(
            output_dir / f"shard_{shard_idx:02d}_raw.csv",
            [p for p in ordered_ids if p in raw_map],
            raw_map,
        )
        summary = {
            "shard_index": shard_idx,
            "backend": backend,
            "worker_slug": plan["worker_slug"],
            "completed_puzzles": len(per_puzzle_records),
            "total_puzzles": len(ordered_ids),
            "init_ops": sum(init_vr[p].length for p in ordered_ids),
            "best_ops": sum(best_vr[p].length for p in ordered_ids),
            "delta_ops": sum(best_vr[p].length - init_vr[p].length for p in ordered_ids),
            "init_pk48": sum(1 for p in ordered_ids if init_vr[p].peak_live_regs >= 48),
            "best_pk48": sum(1 for p in ordered_ids if best_vr[p].peak_live_regs >= 48),
            "invalid_blocked": invalid_blocked,
            "regressed_blocked": regressed_blocked,
            "wall_sec": round(time.perf_counter() - t_all, 2),
            "per_puzzle": per_puzzle_records,
        }
        (output_dir / f"shard_{shard_idx:02d}_solver_telemetry.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )
        print(
            f"  -> {pid}: ops {rec['init_ops']} -> {rec['best_ops']} (delta={rec['delta_ops']}) "
            f"pk {rec['init_peak']} -> {rec['best_peak']} "
            f"lns={p_stats.get('lns_attempts', 0)} pkr={p_stats.get('candidates_reaching_packer', 0)} "
            f"acc={p_stats.get('lns_accepts', 0)} qr_pair={p_stats.get('multi_qr_pair_hits', 0)} "
            f"oqr={p_stats.get('overshoot_multi_qr_hits', 0)} dt={dt}s",
            flush=True,
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''


def build_pilot16_stage(backend: str) -> Dict[str, Any]:
    if backend not in ("cpu4", "tpu"):
        raise ValueError(f"Unsupported backend: {backend}")

    RUN_DIR.mkdir(parents=True, exist_ok=True)
    staged_inputs_dir = RUN_DIR / f"staged_inputs_{backend}"
    staged_inputs_dir.mkdir(parents=True, exist_ok=True)

    puzzles = load_puzzles(PUZZLES_CSV)
    head_map = load_csv_map(HEAD_CSV)

    # Verify exact 16-puzzle Pilot 1 cohort against Head CSV
    items: List[Dict[str, Any]] = []
    init_map: Dict[str, str] = {}
    for stratum, id_list in (("ind60", IND60_IDS), ("ind50", IND50_IDS)):
        for pid in id_list:
            if pid not in puzzles:
                raise KeyError(f"Puzzle {pid} missing from {PUZZLES_CSV}")
            if pid not in head_map:
                raise KeyError(f"Puzzle {pid} missing from {HEAD_CSV}")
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
                "n_targets": len(pz.targets),
                "max_bits": max(t.bit_length() for t in pz.targets),
                "value_limit_headroom": headroom,
                "head_ops": vr.length,
                "head_peak": vr.peak_live_regs,
            })

    init_csv = RUN_DIR / "init_head_16.csv"
    write_csv_map(init_csv, list(PILOT16_IDS), init_map)
    ok_ver, ver_res = run_cli_verifier(init_csv)
    if not ok_ver:
        raise RuntimeError("Local src.verifier check failed on init_head_16.csv!")

    ind60_items = sorted([x for x in items if x["stratum"] == "ind60"], key=lambda x: (-x["head_ops"], x["id"]))
    ind50_items = sorted([x for x in items if x["stratum"] == "ind50"], key=lambda x: (-x["head_ops"], x["id"]))

    if backend == "cpu4":
        worker_slugs = list(CPU4_WORKER_SLUGS)
        num_shards = len(worker_slugs)
        sec_per_puzzle = 900
        threads = 4
        beam_width = 4
        wall_guard_sec = 5400  # 1.5h soft guard (expected ~1.0h)
        # Snake-balance 2 ind60 + 2 ind50 onto each of the 4 CPU shards!
        shards: List[List[Dict[str, Any]]] = [[] for _ in range(num_shards)]
        for grp in (ind60_items, ind50_items):
            for idx, item in enumerate(grp):
                row = idx // num_shards
                col = (idx % num_shards) if (row % 2 == 0) else (num_shards - 1 - (idx % num_shards))
                shards[col].append(item)
    else:
        worker_slugs = [TPU_WORKER_SLUG]
        num_shards = 1
        sec_per_puzzle = 1500
        threads = 0  # auto-use all TpuV5E8 host vCPUs
        beam_width = 6
        wall_guard_sec = 29400  # 8.17h soft guard (inside 9h TPU cap; expected ~6.7h)
        # Interleave ind60 and ind50 so rolling checkpoints report both strata early
        shards = [[x for pair in zip(ind60_items, ind50_items) for x in pair]]

    extra_files: List[Tuple[Path, str]] = []
    worker_runner_path = staged_inputs_dir / "wave43_joint_basis_d3_worker.py"
    worker_runner_path.write_text(REMOTE_WORKER_RUNNER_SRC, encoding="utf-8")
    extra_files.append((worker_runner_path, "inputs/wave43_joint_basis_d3_worker.py"))

    shard_plans: List[Dict[str, Any]] = []
    for si in range(num_shards):
        s_items = shards[si]
        s_ids = [x["id"] for x in s_items]
        s_init_csv = staged_inputs_dir / f"shard_{si:02d}_init.csv"
        write_csv_map(s_init_csv, s_ids, init_map)
        extra_files.append((s_init_csv, f"inputs/shard_{si:02d}_init.csv"))

        s_plan = {
            "batch_id": BATCH_ID,
            "backend": backend,
            "shard_index": si,
            "num_shards": num_shards,
            "worker_slug": worker_slugs[si],
            "sec_per_puzzle": sec_per_puzzle,
            "threads": threads,
            "beam_width": beam_width,
            "ram_gb": "auto",
            "base_seed": BASE_SEED,
            "wall_guard_sec": wall_guard_sec,
            "n_puzzles": len(s_items),
            "stratum_counts": dict(Counter(x["stratum"] for x in s_items)),
            "head_ops_sum": sum(x["head_ops"] for x in s_items),
            "n_pk48": sum(1 for x in s_items if x["head_peak"] >= 48),
            "ordered_ids": s_ids,
            "items": s_items,
        }
        s_plan_path = staged_inputs_dir / f"shard_{si:02d}_plan.json"
        s_plan_path.write_text(json.dumps(s_plan, indent=2) + "\n", encoding="utf-8")
        extra_files.append((s_plan_path, f"inputs/shard_{si:02d}_plan.json"))
        shard_plans.append(s_plan)

    ind60_ops = sum(x["head_ops"] for x in ind60_items)
    ind50_ops = sum(x["head_ops"] for x in ind50_items)
    ind60_pk48 = sum(1 for x in ind60_items if x["head_peak"] >= 48)
    ind50_pk48 = sum(1 for x in ind50_items if x["head_peak"] >= 48)
    plan_summary = {
        "batch_id": BATCH_ID,
        "backend": backend,
        "dataset_slug": DATASET_SLUG,
        "head_csv": str(HEAD_CSV),
        "cohort_size": len(items),
        "ind60_count": len(ind60_items),
        "ind50_count": len(ind50_items),
        "ind60_head_ops": ind60_ops,
        "ind50_head_ops": ind50_ops,
        "total_head_ops": ind60_ops + ind50_ops,
        "ind60_pk48": ind60_pk48,
        "ind50_pk48": ind50_pk48,
        "total_pk48": ind60_pk48 + ind50_pk48,
        "ind60_mean_headroom": round(sum(x["value_limit_headroom"] for x in ind60_items) / len(ind60_items), 4),
        "ind50_mean_headroom": round(sum(x["value_limit_headroom"] for x in ind50_items) / len(ind50_items), 4),
        "sec_per_puzzle": sec_per_puzzle,
        "estimated_wall_hours": round((max(len(s) for s in shards) * sec_per_puzzle) / 3600.0, 2),
        "go_gate": {
            "ind60_mean_delta_le": GO_IND60_MEAN_DELTA,
            "ind50_mean_delta_le": GO_IND50_MEAN_DELTA,
            "total_delta_le": GO_TOTAL_DELTA,
            "nogo_mean_delta_gt": NOGO_MEAN_DELTA,
        },
        "init_verified": ver_res,
        "shards": shard_plans,
    }
    plan_path = RUN_DIR / f"pilot16_plan_{backend}.json"
    plan_path.write_text(json.dumps(plan_summary, indent=2) + "\n", encoding="utf-8")

    # Stage clean-room dataset bundle locally (no upload yet!)
    username = OWNER
    bundle_info = build_staged_dataset(
        slug=DATASET_SLUG,
        title=DATASET_TITLE,
        username=username,
        includes=[
            "cpp/joint_basis_d3",
            "cpp/include/verifier.hpp",
            "cpp/scheduler/reg_sched.hpp",
            "src/__init__.py",
            "src/verifier.py",
        ],
        extra_files=extra_files,
        workspace_root=WORKSPACE_ROOT,
    )

    # Generate strictly private kernel directories locally
    gen_dir = DEFAULT_GENERATED_DIR / f"{BATCH_ID}_{backend}"
    gen_dir.mkdir(parents=True, exist_ok=True)
    kernel_dirs: List[Dict[str, Any]] = []

    for sp in shard_plans:
        si = int(sp["shard_index"])
        wslug = str(sp["worker_slug"])
        kdir = gen_dir / f"shard_{si:02d}"
        kdir.mkdir(parents=True, exist_ok=True)

        worker_cfg = {
            "batch_id": f"{BATCH_ID}_{backend}",
            "shard_index": si,
            "num_shards": num_shards,
            "split": "scored",
            "puzzle_ids": sp["ordered_ids"],
            "mode": "tpu" if backend == "tpu" else "cpu",
            "threads": sp["threads"] if sp["threads"] > 0 else 4,
            "time_budget_sec": sp["wall_guard_sec"],
            "competition_slug": COMPETITION_SLUG,
            "dataset_ref": f"{username}/{DATASET_SLUG}",
            "build_cmd": "",
            "run_cmd": "python3 inputs/wave43_joint_basis_d3_worker.py {shard_spec}",
        }
        script_text = render_worker_script(worker_cfg)
        code_file = f"worker_{si:02d}.py"
        (kdir / code_file).write_text(script_text, encoding="utf-8")

        meta: Dict[str, Any] = {
            "id": f"{username}/{wslug}",
            "title": slugify_title_from_slug(wslug),
            "code_file": code_file,
            "language": "python",
            "kernel_type": "script",
            "is_private": True,
            "enable_gpu": False,
            "enable_tpu": (backend == "tpu"),
            "enable_internet": False,
            "dataset_sources": [f"{username}/{DATASET_SLUG}"],
            "competition_sources": [COMPETITION_SLUG],
            "kernel_sources": [],
            "model_sources": [],
        }
        if backend == "tpu":
            meta["machine_shape"] = "TpuV5E8"
        enforce_private_kernel_metadata(meta)
        (kdir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        kernel_dirs.append({
            "shard_index": si,
            "kernel_ref": meta["id"],
            "kernel_dir": str(kdir),
            "is_private": meta["is_private"],
            "enable_gpu": meta["enable_gpu"],
            "enable_tpu": meta["enable_tpu"],
            "machine_shape": meta.get("machine_shape"),
            "n_puzzles": sp["n_puzzles"],
        })

    manifest = {
        "batch_id": BATCH_ID,
        "backend": backend,
        "dataset_ref": f"{username}/{DATASET_SLUG}",
        "bundle_info": bundle_info,
        "plan_path": str(plan_path),
        "kernels": kernel_dirs,
    }
    manifest_path = RUN_DIR / f"stage_manifest_{backend}.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    print(
        f"[dry-run-stage] backend={backend} cohort=16 (ind60={ind60_ops} ops pk48={ind60_pk48}/8 "
        f"headroom={plan_summary['ind60_mean_headroom']:.3f}x; "
        f"ind50={ind50_ops} ops pk48={ind50_pk48}/8 headroom={plan_summary['ind50_mean_headroom']:.3f}x; "
        f"total={ind60_ops + ind50_ops} ops, pk48={ind60_pk48 + ind50_pk48}/16)",
        flush=True,
    )
    print(
        f"[dry-run-stage] staged bundle: {bundle_info['file_count']} files, "
        f"{bundle_info['tar_bytes']} bytes -> {bundle_info['stage_dir']}",
        flush=True,
    )
    for kd in kernel_dirs:
        print(
            f"[dry-run-stage] shard {kd['shard_index']}: {kd['kernel_ref']} "
            f"n={kd['n_puzzles']} private={kd['is_private']} gpu={kd['enable_gpu']} "
            f"tpu={kd['enable_tpu']} shape={kd['machine_shape']}",
            flush=True,
        )
    return manifest


def completed_outputs(backend: str, manifest: dict, puzzles: dict, init_vr: dict) -> dict:
    plan = json.loads((RUN_DIR / f"pilot16_plan_{backend}.json").read_text(encoding="utf-8"))
    count = len(CPU4_WORKER_SLUGS) if backend == "cpu4" else 1
    for doc, key in ((manifest, "kernels"), (plan, "shards")):
        if (doc["backend"] != backend or doc["batch_id"] != BATCH_ID
                or sorted(s["shard_index"] for s in doc[key]) != list(range(count))):
            raise ValueError("Mismatched shard plan or manifest")
    if Counter(pid for s in plan["shards"] for pid in s["ordered_ids"]) != Counter(PILOT16_IDS):
        raise ValueError("Plan must cover every pilot ID exactly once")

    results = {}
    for shard in plan["shards"]:
        si = shard["shard_index"]
        ids = shard["ordered_ids"]
        prefix = f"shard_{si:02d}"
        folder = RUN_DIR / f"outputs_{backend}" / prefix
        summary = json.loads((folder / f"{prefix}_summary.json").read_text(encoding="utf-8"))
        if (not ids or summary["shard_index"] != si or summary["status"] != "ok"
                or summary["batch_id"] != f"{BATCH_ID}_{backend}"
                or summary["run"]["returncode"] != 0 or summary["run"]["timed_out"] is not False):
            raise ValueError(f"{prefix}: worker did not finish successfully")

        # Rolling CSVs include untouched initial rows even after a wall-guard stop.
        telemetry = json.loads((folder / f"{prefix}_solver_telemetry.json").read_text(encoding="utf-8"))
        records = telemetry["per_puzzle"]
        best = load_csv_map(folder / f"{prefix}_best.csv")
        if (telemetry["backend"] != backend or telemetry["shard_index"] != si
                or telemetry["completed_puzzles"] != len(ids) or telemetry["total_puzzles"] != len(ids)
                or Counter(r["id"] for r in records) != Counter(ids) or set(best) != set(ids)):
            raise ValueError(f"{prefix}: incomplete or mismatched puzzle coverage")
        for rec in records:
            pid = rec["id"]
            if rec["rc"] != 0 or rec["timed_out"] is not False or not isinstance(rec["stats"], dict):
                raise ValueError(f"{prefix}: unsuccessful solver record for {pid}")
            text = best[pid]
            vr = verify_program(puzzles[pid], text, program_json=text, compute_diagnostics=True)
            if (not vr.valid or vr.peak_live_regs > puzzles[pid].registers
                    or rec["best_ops"] != vr.length or rec["init_ops"] != init_vr[pid].length):
                raise ValueError(f"{prefix}: invalid or mismatched checkpoint for {pid}")
            results[pid] = text, vr, rec
    return results


def verify_outputs(backend: str) -> None:
    mpath = RUN_DIR / f"stage_manifest_{backend}.json"
    if not mpath.is_file():
        raise FileNotFoundError(f"No staged manifest found at {mpath}")
    puzzles = load_puzzles(PUZZLES_CSV)
    init_map = load_csv_map(RUN_DIR / "init_head_16.csv")
    best_map = dict(init_map)
    best_vr = {
        pid: verify_program(puzzles[pid], init_map[pid], program_json=init_map[pid], compute_diagnostics=True)
        for pid in PILOT16_IDS
    }
    init_vr = dict(best_vr)

    report_path = RUN_DIR / f"pilot16_report_{backend}.json"
    try:
        manifest = json.loads(mpath.read_text(encoding="utf-8"))
        results = completed_outputs(backend, manifest, puzzles, init_vr)
    except (OSError, ValueError, TypeError, KeyError, csv.Error) as exc:
        report = {"batch_id": BATCH_ID, "backend": backend, "decision": "INCOMPLETE", "reason": str(exc)}
        report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"[REPORT] backend={backend} decision=INCOMPLETE: {exc}", flush=True)
        return

    telemetry_per_puzzle: Dict[str, Dict[str, Any]] = {}
    for pid, (pstr, cvr, rec) in results.items():
        telemetry_per_puzzle[pid] = rec
        cur = best_vr[pid]
        if cvr.length < cur.length or (cvr.length == cur.length and cvr.peak_live_regs < cur.peak_live_regs):
            best_map[pid] = pstr
            best_vr[pid] = cvr

    merged_csv = RUN_DIR / f"pilot16_best_{backend}.csv"
    write_csv_map(merged_csv, list(PILOT16_IDS), best_map)
    ok_ver, ver_res = run_cli_verifier(merged_csv)
    if not ok_ver:
        raise RuntimeError("Merged Pilot-16 best CSV failed src.verifier!")

    ind60_delta = sum(best_vr[p].length - init_vr[p].length for p in IND60_IDS)
    ind50_delta = sum(best_vr[p].length - init_vr[p].length for p in IND50_IDS)
    tot_delta = ind60_delta + ind50_delta
    ind60_mean = ind60_delta / len(IND60_IDS)
    ind50_mean = ind50_delta / len(IND50_IDS)
    tot_mean = tot_delta / len(PILOT16_IDS)

    if ind60_mean <= GO_IND60_MEAN_DELTA and ind50_mean <= GO_IND50_MEAN_DELTA and tot_delta <= GO_TOTAL_DELTA:
        decision = "GO"
    elif tot_mean > NOGO_MEAN_DELTA:
        decision = "NO-GO"
    else:
        decision = "ITERATE"

    agg_stats: Dict[str, Any] = {
        "puzzles_with_telemetry": len(telemetry_per_puzzle),
        "cached_d3_entries_max": 0,
        "cached_d3_build_sec_total": 0.0,
        "d3_builds": 0,
        "lns_attempts": 0,
        "candidates_reaching_packer": 0,
        "lns_accepts": 0,
        "lns_ops_saved": 0,
        "lns_peak_drops": 0,
        "multi_qr_pair_hits": 0,
        "overshoot_multi_qr_hits": 0,
        "overshoot_div_hits": 0,
        "overshoot_div_ops_saved": 0,
        "qr_closer_calls": 0,
        "qr_closer_total_ops": 0,
        "qr_closer_overshoot_hits": 0,
        "single_hub_ops_saved": 0,
        "multi_qr_pair_ops_saved": 0,
        "worst_cone_ops_saved": 0,
        "decile_prefix_ops_saved": 0,
    }
    for rec in telemetry_per_puzzle.values():
        st = rec.get("stats", {}) or {}
        agg_stats["cached_d3_entries_max"] = max(agg_stats["cached_d3_entries_max"], int(st.get("cached_d3_entries", 0)))
        agg_stats["cached_d3_build_sec_total"] += float(st.get("cached_d3_build_sec", 0.0))
        for k_int in (
            "d3_builds",
            "lns_attempts",
            "candidates_reaching_packer",
            "lns_accepts",
            "lns_ops_saved",
            "lns_peak_drops",
            "multi_qr_pair_hits",
            "overshoot_multi_qr_hits",
            "overshoot_div_hits",
            "overshoot_div_ops_saved",
            "qr_closer_calls",
            "qr_closer_total_ops",
            "qr_closer_overshoot_hits",
            "single_hub_ops_saved",
            "multi_qr_pair_ops_saved",
            "worst_cone_ops_saved",
            "decile_prefix_ops_saved",
        ):
            agg_stats[k_int] += int(st.get(k_int, 0))
    agg_stats["cached_d3_build_sec_total"] = round(agg_stats["cached_d3_build_sec_total"], 3)
    agg_stats["qr_closer_avg_ops"] = (
        round(agg_stats["qr_closer_total_ops"] / agg_stats["qr_closer_calls"], 3)
        if agg_stats["qr_closer_calls"] > 0
        else 0.0
    )

    report = {
        "batch_id": BATCH_ID,
        "backend": backend,
        "decision": decision,
        "ind60_delta_ops": ind60_delta,
        "ind60_mean_delta": round(ind60_mean, 3),
        "ind50_delta_ops": ind50_delta,
        "ind50_mean_delta": round(ind50_mean, 3),
        "total_delta_ops": tot_delta,
        "total_mean_delta": round(tot_mean, 3),
        "init_pk48": sum(1 for p in PILOT16_IDS if init_vr[p].peak_live_regs >= 48),
        "best_pk48": sum(1 for p in PILOT16_IDS if best_vr[p].peak_live_regs >= 48),
        "telemetry_summary": agg_stats,
        "verifier": ver_res,
    }
    report_path.write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"[REPORT] backend={backend} decision={decision} "
        f"ind60={ind60_delta} ({ind60_mean:.2f}/pz) "
        f"ind50={ind50_delta} ({ind50_mean:.2f}/pz) "
        f"total={tot_delta} ({tot_mean:.2f}/pz)",
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("stage", "verify"))
    if parser.parse_args().action == "stage":
        build_pilot16_stage("cpu4")
    else:
        verify_outputs("cpu4")
