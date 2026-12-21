#!/usr/bin/env python3
"""TASK-127: Wave 22 Track A — Non-Monotone Whole-DAG SA & Multi-Target Cone LNS
Staging, Remote Kaggle CPU Execution, and Finalization Script.

Strictly enforces:
  - ZERO local C++ compilation or solver compute.
  - ONLY private Kaggle CPU workers: cataluna84/santa-2026-cpu-worker-01 and -02.
  - Private dataset cataluna84/santa-2026-dag-sa-lns-dev (is_private=True, server-verified).
  - 0.000h GPU quota (enable_gpu=False, enable_tpu=False, enable_internet=False).
  - Does NOT mutate store/ or submissions/.
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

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

DATASET_SLUG = "santa-2026-dag-sa-lns-dev"
DATASET_TITLE = "Santa 2026 DAG SA LNS Dev"
BATCH_ID = "wave22_dag_sa_lns_pilot12"

# STRICT WORKER OWNERSHIP: ONLY cpu-worker-01 and cpu-worker-02
WORKER_SLUGS = [
    "santa-2026-cpu-worker-01",
    "santa-2026-cpu-worker-02",
]

SHARD_IDS: List[List[str]] = [
    ["scored_0098", "scored_0002", "scored_0493", "scored_0369", "scored_0162", "scored_0528"],
    ["scored_0001", "scored_0183", "scored_0263", "scored_0012", "scored_0383", "scored_0488"],
]

COLD_IDS_BY_SHARD: List[List[str]] = [
    ["scored_0098", "scored_0162"],
    ["scored_0001", "scored_0488"],
]

ORDERED_IDS: List[str] = [
    # 4 independent
    "scored_0098", "scored_0001", "scored_0002", "scored_0183",
    # 4 mixed
    "scored_0493", "scored_0263", "scored_0369", "scored_0012",
    # 4 shared+mult
    "scored_0162", "scored_0383", "scored_0488", "scored_0528",
]

FAMILY_MAP: Dict[str, str] = {
    "scored_0098": "independent",
    "scored_0001": "independent",
    "scored_0002": "independent",
    "scored_0183": "independent",
    "scored_0493": "mixed",
    "scored_0263": "mixed",
    "scored_0369": "mixed",
    "scored_0012": "mixed",
    "scored_0162": "shared",
    "scored_0383": "shared",
    "scored_0488": "multiplicative",
    "scored_0528": "multiplicative",
}

RUN_DIR = WORKSPACE_ROOT / "runs/wave22_dag_sa_lns_pilot12"
SNAP_DIR = WORKSPACE_ROOT / "kaggle_ops/staging/wave22_dag_sa_lns_pilot12_snapshot"
GEN_DIR = DEFAULT_GENERATED_DIR / BATCH_ID
HEAD_CSV = WORKSPACE_ROOT / "submissions/cleanroom_wave8_current.csv"
INIT_SNAPSHOT_CSV = RUN_DIR / "init_snapshot.csv"

WORKER_RUNNER_SRC = r'''#!/usr/bin/env python3
"""Remote Kaggle 4-core CPU worker for TASK-127 Non-Monotone Whole-DAG SA + Multi-Target Cone LNS."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path


def run_cmd(cmd: list[str], cwd: Path, env: dict, timeout: int) -> tuple[int, bool, float, str, str]:
    t0 = time.perf_counter()
    try:
        cp = subprocess.run(
            cmd,
            cwd=str(cwd),
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        return cp.returncode, False, round(time.perf_counter() - t0, 2), cp.stdout, cp.stderr
    except subprocess.TimeoutExpired as exc:
        out = exc.stdout if isinstance(exc.stdout, str) else (exc.stdout.decode("utf-8", "replace") if exc.stdout else "")
        err = exc.stderr if isinstance(exc.stderr, str) else (exc.stderr.decode("utf-8", "replace") if exc.stderr else "")
        return 124, True, round(time.perf_counter() - t0, 2), out, err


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
    t_total = time.perf_counter()
    if len(sys.argv) < 3:
        print("Usage: dag_sa_worker.py <shard_spec.json> <smoke|full>", file=sys.stderr)
        return 2

    spec = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    run_mode = sys.argv[2]
    shard_idx = int(spec["shard_index"])
    all_ids = list(spec["puzzle_ids"])
    work_dir = Path(spec["work_dir"])
    output_dir = Path(spec["output_dir"])
    threads = int(spec.get("threads", 4))
    puzzles_csv = find_puzzles_csv(spec.get("puzzles_csv"))
    init_csv = work_dir / "init_snapshot.csv"
    output_dir.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = str(threads)

    src_dir = work_dir / "cpp/dag_sa_lns"
    solver_bin = work_dir / "dag_sa_lns"
    asan_bin = work_dir / "test_dag_sa_lns_asan"

    # =========================================================================
    # Stage 0: 0-warning -Werror compilation + ASan/UBSan unit tests (fail-fast!)
    # =========================================================================
    build_logs = []
    prod_cmd = [
        "g++", "-O3", "-std=c++20", "-march=native", "-pthread", "-fopenmp",
        "-Wall", "-Wextra", "-Wpedantic", "-Werror",
        "-o", str(solver_bin), "main.cpp",
    ]
    p_rc, _, p_dt, p_out, p_err = run_cmd(prod_cmd, src_dir, env, 300)
    build_logs.append(f"$ {' '.join(prod_cmd)}\nrc={p_rc} dt={p_dt}s\n{p_out}\n{p_err}\n")

    asan_cmd = [
        "g++", "-O1", "-g", "-std=c++20", "-pthread", "-fopenmp",
        "-fsanitize=address,undefined", "-fno-omit-frame-pointer",
        "-Wall", "-Wextra", "-Wpedantic", "-Werror",
        "-o", str(asan_bin), "test_dag_sa_lns.cpp",
    ]
    a_rc, _, a_dt, a_out, a_err = run_cmd(asan_cmd, src_dir, env, 300)
    build_logs.append(f"$ {' '.join(asan_cmd)}\nrc={a_rc} dt={a_dt}s\n{a_out}\n{a_err}\n")

    (output_dir / f"build_s{shard_idx}.log").write_text("\n".join(build_logs), encoding="utf-8")
    print(f"[Stage 0 Build s{shard_idx}] prod={p_rc}({p_dt}s) asan={a_rc}({a_dt}s)", flush=True)
    if p_rc != 0 or a_rc != 0:
        print("\n".join(build_logs)[-5000:], flush=True)
        raise RuntimeError(f"Build failed: prod={p_rc} asan={a_rc}")

    t_rc, t_to, t_dt, t_out, t_err = run_cmd([str(asan_bin)], work_dir, env, 300)
    (output_dir / f"asan_test_s{shard_idx}.log").write_text(
        f"rc={t_rc} to={t_to} dt={t_dt}s\n{t_out}\n{t_err}\n", encoding="utf-8"
    )
    print(f"[Stage 0 ASan+UBSan s{shard_idx}] rc={t_rc} to={t_to} dt={t_dt}s\n{t_out}", flush=True)
    if t_rc != 0 or t_to:
        print(t_err[-3000:], flush=True)
        raise RuntimeError(f"ASan+UBSan tests failed: rc={t_rc} to={t_to}")

    if run_mode == "smoke":
        smoke_ids = "scored_0098,scored_0183"
        for arm, mode_arg in [("arm_a_smoke", "sa"), ("arm_b_smoke", "monotone")]:
            cmd = [
                str(solver_bin),
                "--puzzles", str(puzzles_csv),
                "--init", str(init_csv),
                "--ids", smoke_ids,
                "--mode", mode_arg,
                "--seconds-per-puzzle", "15",
                "--threads", str(threads),
                "--seed", "22001",
                "--out-csv", str(output_dir / f"{arm}.csv"),
                "--out-json", str(output_dir / f"{arm}_stats.json"),
            ]
            rc, to, dt, out, err = run_cmd(cmd, work_dir, env, 300)
            (output_dir / f"{arm}.log").write_text(f"$ {' '.join(cmd)}\nrc={rc} to={to} dt={dt}s\n{out}\n{err}\n", encoding="utf-8")
            print(f"[SMOKE {arm}] rc={rc} dt={dt}s\n{out}", flush=True)
            if rc != 0 or to:
                print(err[-3000:], flush=True)
                raise RuntimeError(f"Smoke {arm} failed: rc={rc} to={to}")
        summary = {
            "mode": "smoke",
            "asan_rc": t_rc,
            "asan_dt": t_dt,
            "total_wall_sec": round(time.perf_counter() - t_total, 2),
        }
        (output_dir / "smoke_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        return 0

    # =========================================================================
    # Full Benchmark: Arm A (Non-Monotone SA), Arm B (Monotone Control), Cold-SA
    # =========================================================================
    ids_csv_arg = ",".join(all_ids)
    matched_seed = str(22001 + shard_idx * 100)

    # Arm A: Non-Monotone Metropolis SA (180s/puzzle, 4 threads)
    arm_a_csv = output_dir / f"arm_a_sa_s{shard_idx}.csv"
    arm_a_json = output_dir / f"arm_a_sa_s{shard_idx}_stats.json"
    cmd_a = [
        str(solver_bin),
        "--puzzles", str(puzzles_csv),
        "--init", str(init_csv),
        "--ids", ids_csv_arg,
        "--mode", "sa",
        "--seconds-per-puzzle", "180",
        "--threads", str(threads),
        "--seed", matched_seed,
        "--out-csv", str(arm_a_csv),
        "--out-json", str(arm_a_json),
    ]
    a1_rc, a1_to, a1_dt, a1_out, a1_err = run_cmd(cmd_a, work_dir, env, 2400)
    (output_dir / f"arm_a_sa_s{shard_idx}.log").write_text(
        f"$ {' '.join(cmd_a)}\nrc={a1_rc} to={a1_to} dt={a1_dt}s\n{a1_out}\n{a1_err}\n",
        encoding="utf-8",
    )
    print(f"[Arm A SA s{shard_idx}] rc={a1_rc} to={a1_to} dt={a1_dt}s\n{a1_out}", flush=True)
    if a1_rc != 0 or a1_to:
        print(a1_err[-3000:], flush=True)
        raise RuntimeError(f"Arm A failed: rc={a1_rc} to={a1_to}")

    # Arm B: Strictly Monotone Control (180s/puzzle, 4 threads, IDENTICAL seed)
    arm_b_csv = output_dir / f"arm_b_mono_s{shard_idx}.csv"
    arm_b_json = output_dir / f"arm_b_mono_s{shard_idx}_stats.json"
    cmd_b = [
        str(solver_bin),
        "--puzzles", str(puzzles_csv),
        "--init", str(init_csv),
        "--ids", ids_csv_arg,
        "--mode", "monotone",
        "--seconds-per-puzzle", "180",
        "--threads", str(threads),
        "--seed", matched_seed,
        "--out-csv", str(arm_b_csv),
        "--out-json", str(arm_b_json),
    ]
    b1_rc, b1_to, b1_dt, b1_out, b1_err = run_cmd(cmd_b, work_dir, env, 2400)
    (output_dir / f"arm_b_mono_s{shard_idx}.log").write_text(
        f"$ {' '.join(cmd_b)}\nrc={b1_rc} to={b1_to} dt={b1_dt}s\n{b1_out}\n{b1_err}\n",
        encoding="utf-8",
    )
    print(f"[Arm B Mono s{shard_idx}] rc={b1_rc} to={b1_to} dt={b1_dt}s\n{b1_out}", flush=True)
    if b1_rc != 0 or b1_to:
        print(b1_err[-3000:], flush=True)
        raise RuntimeError(f"Arm B failed: rc={b1_rc} to={b1_to}")

    # Cold-to-Warm SA Probe (120s/puzzle, 2 puzzles per shard)
    cold_ids = ["scored_0098", "scored_0162"] if shard_idx == 0 else ["scored_0001", "scored_0488"]
    cold_csv = output_dir / f"cold_sa_s{shard_idx}.csv"
    cold_json = output_dir / f"cold_sa_s{shard_idx}_stats.json"
    cmd_c = [
        str(solver_bin),
        "--puzzles", str(puzzles_csv),
        "--ids", ",".join(cold_ids),
        "--mode", "cold_sa",
        "--seconds-per-puzzle", "120",
        "--threads", str(threads),
        "--seed", str(22501 + shard_idx * 100),
        "--out-csv", str(cold_csv),
        "--out-json", str(cold_json),
    ]
    c1_rc, c1_to, c1_dt, c1_out, c1_err = run_cmd(cmd_c, work_dir, env, 900)
    (output_dir / f"cold_sa_s{shard_idx}.log").write_text(
        f"$ {' '.join(cmd_c)}\nrc={c1_rc} to={c1_to} dt={c1_dt}s\n{c1_out}\n{c1_err}\n",
        encoding="utf-8",
    )
    print(f"[Cold-SA s{shard_idx}] rc={c1_rc} to={c1_to} dt={c1_dt}s\n{c1_out}", flush=True)
    if c1_rc != 0 or c1_to:
        print(c1_err[-3000:], flush=True)
        raise RuntimeError(f"Cold-SA failed: rc={c1_rc} to={c1_to}")

    summary = {
        "shard_index": shard_idx,
        "puzzle_ids": all_ids,
        "cold_ids": cold_ids,
        "asan_rc": t_rc,
        "asan_dt": t_dt,
        "arm_a_rc": a1_rc,
        "arm_a_dt": a1_dt,
        "arm_b_rc": b1_rc,
        "arm_b_dt": b1_dt,
        "cold_rc": c1_rc,
        "cold_dt": c1_dt,
        "total_wall_sec": round(time.perf_counter() - t_total, 2),
    }
    (output_dir / f"pilot12_s{shard_idx}_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(f"[DONE s{shard_idx}] wall={summary['total_wall_sec']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''


def load_csv_map(path: Path) -> Dict[str, str]:
    out: Dict[str, str] = {}
    if not path.is_file():
        return out
    with path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row.get("id"):
                out[row["id"].strip()] = row["program"].strip()
    return out


def write_csv(path: Path, ids: List[str], mp: Dict[str, str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["id", "program"])
        for pid in ids:
            if pid in mp:
                w.writerow([pid, mp[pid]])


def freeze_init_snapshot() -> Dict[str, str]:
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    head = load_csv_map(HEAD_CSV)
    missing = [pid for pid in ORDERED_IDS if pid not in head]
    if missing:
        raise RuntimeError(f"Missing cohort IDs in {HEAD_CSV}: {missing}")
    subset = {pid: head[pid] for pid in ORDERED_IDS}
    write_csv(INIT_SNAPSHOT_CSV, ORDERED_IDS, subset)
    return subset


def stage_cleanroom_dataset(version_notes: str) -> str:
    freeze_init_snapshot()
    if SNAP_DIR.exists():
        shutil.rmtree(SNAP_DIR)
    for sub in ("cpp/dag_sa_lns", "cpp/include", "cpp/scheduler"):
        (SNAP_DIR / sub).mkdir(parents=True, exist_ok=True)

    for p in sorted((WORKSPACE_ROOT / "cpp/dag_sa_lns").iterdir()):
        if p.is_file() and (p.name == "Makefile" or p.suffix in (".hpp", ".cpp")):
            shutil.copy2(p, SNAP_DIR / "cpp/dag_sa_lns" / p.name)

    shutil.copy2(WORKSPACE_ROOT / "cpp/include/verifier.hpp", SNAP_DIR / "cpp/include/verifier.hpp")
    shutil.copy2(WORKSPACE_ROOT / "cpp/scheduler/reg_sched.hpp", SNAP_DIR / "cpp/scheduler/reg_sched.hpp")
    shutil.copy2(INIT_SNAPSHOT_CSV, SNAP_DIR / "init_snapshot.csv")

    runner_p = SNAP_DIR / "dag_sa_worker.py"
    runner_p.write_text(WORKER_RUNNER_SRC, encoding="utf-8")
    runner_p.chmod(0o755)

    username = get_username()
    dataset_ref = f"{username}/{DATASET_SLUG}"
    staged = build_staged_dataset(
        slug=DATASET_SLUG,
        title=DATASET_TITLE,
        username=username,
        includes=["cpp", "init_snapshot.csv", "dag_sa_worker.py"],
        workspace_root=SNAP_DIR,
    )
    print(
        f"[STAGE] {staged['file_count']} files, {staged['tar_bytes']/1e3:.1f} KB, "
        f"sha256={staged['tar_sha256'][:16]}...",
        flush=True,
    )
    pushed = push_private_dataset(
        stage_dir=Path(str(staged["stage_dir"])),
        dataset_ref=dataset_ref,
        version_notes=version_notes,
        wait_ready=True,
        wait_timeout=240,
    )
    if not pushed.get("is_private"):
        raise RuntimeError(f"PRIVACY VIOLATION: dataset {dataset_ref} is not private!")
    print(
        f"[PKG] PRIVATE dataset {dataset_ref} v{pushed['version_number']} "
        f"private={pushed['is_private']} status={pushed['status']}",
        flush=True,
    )
    return dataset_ref


def push_worker(
    shard_idx: int,
    slug_tail: str,
    ids: List[str],
    dataset_ref: str,
    run_mode: str,
    time_budget_sec: int,
) -> dict:
    import kaggle
    api = kaggle.api
    username = get_username()
    kernel_ref = f"{username}/{slug_tail}"
    title = slugify_title_from_slug(slug_tail)
    wdir = GEN_DIR / f"worker_{shard_idx:02d}_{run_mode}"
    wdir.mkdir(parents=True, exist_ok=True)

    worker_cfg = {
        "batch_id": BATCH_ID,
        "shard_index": shard_idx,
        "num_shards": 2,
        "split": "scored",
        "puzzle_ids": ids,
        "mode": "cpu",
        "threads": 4,
        "time_budget_sec": time_budget_sec,
        "build_timeout_sec": 300,
        "competition_slug": COMPETITION_SLUG,
        "dataset_ref": dataset_ref,
        "build_cmd": "true",
        "run_cmd": f"python3 /tmp/santa_work/dag_sa_worker.py {{shard_spec}} {run_mode}",
    }
    (wdir / "worker.py").write_text(render_worker_script(worker_cfg), encoding="utf-8")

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
    (wdir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    resp = api.kernels_push(str(wdir), timeout=None, acc=None, no_run=False)
    err = getattr(resp, "error", None) if resp is not None else "null response"
    if err:
        raise RuntimeError(f"Kernel push error for {kernel_ref}: {err}")
    smeta = verify_kernel_private_on_server(kernel_ref)
    if smeta["enable_gpu"]:
        raise RuntimeError(f"GPU POLICY VIOLATION: {kernel_ref} has enable_gpu=True!")
    ver = (
        getattr(resp, "versionNumber", None)
        or getattr(resp, "version_number", None)
        or smeta.get("current_version_number")
    )
    print(
        f"[PUSHED] shard {shard_idx} ({run_mode}): {kernel_ref} v{ver} "
        f"private={smeta['is_private']} gpu={smeta['enable_gpu']} net={smeta['enable_internet']} ids={ids}",
        flush=True,
    )
    return {
        "shard_index": shard_idx,
        "kernel_ref": kernel_ref,
        "worker_dir": str(wdir),
        "version_number": ver,
        "server_metadata": smeta,
        "puzzle_ids": ids,
        "run_mode": run_mode,
        "pushed_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


def poll_until_done(kernel_refs: List[str], poll_interval: int = 20) -> Dict[str, str]:
    import kaggle
    api = kaggle.api
    final_status: Dict[str, str] = {}
    while True:
        pending = []
        line_parts = []
        for kref in kernel_refs:
            st = api.kernels_status(kref)
            status_str = str(getattr(st, "status", st))
            fail_msg = getattr(st, "failureMessage", None) or getattr(st, "failure_message", None) or ""
            final_status[kref] = status_str
            line_parts.append(f"{kref.split('/')[-1]}={status_str}" + (f"({fail_msg})" if fail_msg else ""))
            if "COMPLETE" not in status_str and "ERROR" not in status_str and "CANCEL" not in status_str:
                pending.append(kref)
        print(f"[POLL {time.strftime('%H:%M:%S')}] " + " | ".join(line_parts), flush=True)
        if not pending:
            break
        time.sleep(poll_interval)
    return final_status


def pull_kernel_output(kernel_ref: str, dst_dir: Path) -> None:
    dst_dir.mkdir(parents=True, exist_ok=True)
    kaggle_bin = str(WORKSPACE_ROOT / ".venv/bin/kaggle")
    cp = subprocess.run(
        [kaggle_bin, "kernels", "output", kernel_ref, "-p", str(dst_dir), "-o"],
        capture_output=True,
        text=True,
        check=False,
    )
    print(f"[PULL] {kernel_ref} -> {dst_dir} rc={cp.returncode}\n{cp.stdout.strip()}", flush=True)
    if cp.returncode != 0:
        print(cp.stderr.strip(), file=sys.stderr, flush=True)
        raise RuntimeError(f"Failed to pull {kernel_ref}")


def finalize_full_run() -> int:
    quota_after = get_quota_summary()
    print(f"[QUOTA AFTER] GPU used={quota_after['resources']['GPU']['used_hours']}h", flush=True)

    puzzles = load_puzzles(WORKSPACE_ROOT / "data/puzzles.csv")
    init_map = load_csv_map(INIT_SNAPSHOT_CSV)

    arm_a_map: Dict[str, str] = {}
    arm_b_map: Dict[str, str] = {}
    cold_map: Dict[str, str] = {}
    arm_a_stats: Dict[str, dict] = {}
    arm_b_stats: Dict[str, dict] = {}
    cold_stats: Dict[str, dict] = {}
    shard_summaries: List[dict] = []

    for s in (0, 1):
        sdir = RUN_DIR / f"shard_{s}"
        arm_a_map.update(load_csv_map(sdir / f"arm_a_sa_s{s}.csv"))
        arm_b_map.update(load_csv_map(sdir / f"arm_b_mono_s{s}.csv"))
        cold_map.update(load_csv_map(sdir / f"cold_sa_s{s}.csv"))

        for fname, dst in [
            (f"arm_a_sa_s{s}_stats.json", arm_a_stats),
            (f"arm_b_mono_s{s}_stats.json", arm_b_stats),
            (f"cold_sa_s{s}_stats.json", cold_stats),
        ]:
            p = sdir / fname
            if p.is_file():
                for rec in json.loads(p.read_text(encoding="utf-8")).get("results", []):
                    dst[rec["puzzle_id"]] = rec
        ss = sdir / f"pilot12_s{s}_summary.json"
        if ss.is_file():
            shard_summaries.append(json.loads(ss.read_text(encoding="utf-8")))

    missing_a = [pid for pid in ORDERED_IDS if pid not in arm_a_map]
    missing_b = [pid for pid in ORDERED_IDS if pid not in arm_b_map]
    if missing_a or missing_b:
        print(f"MISSING results: arm_a={missing_a} arm_b={missing_b}", file=sys.stderr)
        return 1

    write_csv(RUN_DIR / "arm_a_sa.csv", ORDERED_IDS, arm_a_map)
    write_csv(RUN_DIR / "arm_b_monotone.csv", ORDERED_IDS, arm_b_map)
    cold_order = ["scored_0098", "scored_0001", "scored_0162", "scored_0488"]
    write_csv(RUN_DIR / "cold_sa_probe4.csv", cold_order, cold_map)

    best_map: Dict[str, str] = {}
    per_puzzle = []
    fam_agg = defaultdict(lambda: {
        "n": 0, "init_ops": 0, "arm_a_ops": 0, "arm_b_ops": 0, "best_ops": 0,
        "a_vs_init": 0, "b_vs_init": 0, "a_vs_b": 0,
        "a_wins_vs_init": 0, "b_wins_vs_init": 0, "a_beats_b": 0,
    })

    for pid in ORDERED_IDS:
        pz = puzzles[pid]
        vr_init = verify_program(pz, init_map[pid], program_json=init_map[pid])
        vr_a = verify_program(pz, arm_a_map[pid], program_json=arm_a_map[pid])
        vr_b = verify_program(pz, arm_b_map[pid], program_json=arm_b_map[pid])
        assert vr_init.valid and vr_a.valid and vr_b.valid, (pid, vr_a.error, vr_b.error)

        vr_cold = None
        if pid in cold_map:
            vr_cold = verify_program(pz, cold_map[pid], program_json=cold_map[pid])
            assert vr_cold.valid, (pid, vr_cold.error)

        # Monotone-best selection (init, arm_b, arm_a, cold_sa)
        cands = [("init", vr_init, init_map[pid]), ("arm_b", vr_b, arm_b_map[pid]), ("arm_a", vr_a, arm_a_map[pid])]
        if vr_cold is not None:
            cands.append(("cold_sa", vr_cold, cold_map[pid]))
        cands.sort(key=lambda x: (x[1].length, x[1].peak_live_regs))
        win_src, vr_best, best_prog = cands[0]
        best_map[pid] = best_prog

        st_a = arm_a_stats.get(pid, {})
        st_b = arm_b_stats.get(pid, {})
        st_c = cold_stats.get(pid, {})

        fam = FAMILY_MAP[pid]
        rec = {
            "id": pid,
            "family": fam,
            "max_bits": max(pz.targets).bit_length(),
            "n_targets": len(pz.targets),
            "init_ops": vr_init.length,
            "init_pk": vr_init.peak_live_regs,
            "init_shared": st_a.get("init_shared_ops", 0),
            "arm_b_ops": vr_b.length,
            "arm_b_pk": vr_b.peak_live_regs,
            "arm_b_delta": vr_b.length - vr_init.length,
            "arm_b_steps": st_b.get("total_steps", 0),
            "arm_b_moves": st_b.get("moves", {}),
            "arm_a_ops": vr_a.length,
            "arm_a_pk": vr_a.peak_live_regs,
            "arm_a_shared": st_a.get("best_shared_ops", 0),
            "arm_a_delta": vr_a.length - vr_init.length,
            "arm_a_vs_b": vr_a.length - vr_b.length,
            "arm_a_steps": st_a.get("total_steps", 0),
            "arm_a_uphill": st_a.get("total_uphill", 0),
            "arm_a_cascades": st_a.get("uphill_cascades", 0),
            "arm_a_soft_exc": st_a.get("soft_cap_excursions", 0),
            "arm_a_tier2": st_a.get("tier2_rescues", 0),
            "arm_a_moves": st_a.get("moves", {}),
            "cold_ops": vr_cold.length if vr_cold else None,
            "cold_pk": vr_cold.peak_live_regs if vr_cold else None,
            "cold_init_ops": st_c.get("init_ops") if st_c else None,
            "cold_vs_init": (vr_cold.length - vr_init.length) if vr_cold else None,
            "best_ops": vr_best.length,
            "best_pk": vr_best.peak_live_regs,
            "best_source": win_src,
            "best_delta": vr_best.length - vr_init.length,
        }
        per_puzzle.append(rec)

        for key in (fam, "ind+mix" if fam in ("independent", "mixed") else "shared+mult", "overall"):
            fa = fam_agg[key]
            fa["n"] += 1
            fa["init_ops"] += vr_init.length
            fa["arm_a_ops"] += vr_a.length
            fa["arm_b_ops"] += vr_b.length
            fa["best_ops"] += vr_best.length
            fa["a_vs_init"] += (vr_a.length - vr_init.length)
            fa["b_vs_init"] += (vr_b.length - vr_init.length)
            fa["a_vs_b"] += (vr_a.length - vr_b.length)
            if vr_a.length < vr_init.length:
                fa["a_wins_vs_init"] += 1
            if vr_b.length < vr_init.length:
                fa["b_wins_vs_init"] += 1
            if vr_a.length < vr_b.length:
                fa["a_beats_b"] += 1

    best_csv = RUN_DIR / "dag_sa_lns_pilot12_best.csv"
    write_csv(best_csv, ORDERED_IDS, best_map)

    # Aggregate move attribution
    move_agg_a = defaultdict(lambda: {"proposals": 0, "valid_cands": 0, "accepted": 0, "accepted_uphill": 0, "best_improvements": 0, "ops_saved_at_best": 0})
    move_agg_b = defaultdict(lambda: {"proposals": 0, "valid_cands": 0, "accepted": 0, "accepted_uphill": 0, "best_improvements": 0, "ops_saved_at_best": 0})
    for r in per_puzzle:
        for mk, mv in r["arm_a_moves"].items():
            for k, v in mv.items():
                move_agg_a[mk][k] += v
        for mk, mv in r["arm_b_moves"].items():
            for k, v in mv.items():
                move_agg_b[mk][k] += v

    ov = fam_agg["overall"]
    im = fam_agg["ind+mix"]
    ov_avg = ov["a_vs_init"] / max(1, ov["n"])
    im_avg = im["a_vs_init"] / max(1, im["n"])
    best_ov_avg = (ov["best_ops"] - ov["init_ops"]) / max(1, ov["n"])
    best_im_avg = (im["best_ops"] - im["init_ops"]) / max(1, im["n"])

    go_overall = (ov_avg <= -3.0) or (best_ov_avg <= -3.0)
    go_indmix = (im_avg <= -2.5) or (best_im_avg <= -2.5)
    verdict = "GO" if (go_overall and go_indmix) else "NO-GO"

    summary = {
        "quota_after": quota_after,
        "shard_summaries": shard_summaries,
        "per_puzzle": per_puzzle,
        "aggregates": dict(fam_agg),
        "move_attribution_arm_a": dict(move_agg_a),
        "move_attribution_arm_b": dict(move_agg_b),
        "gate": {
            "arm_a_overall_ops_per_puzzle": round(ov_avg, 3),
            "arm_a_indmix_ops_per_puzzle": round(im_avg, 3),
            "best_overall_ops_per_puzzle": round(best_ov_avg, 3),
            "best_indmix_ops_per_puzzle": round(best_im_avg, 3),
            "threshold_overall": -3.0,
            "threshold_indmix": -2.5,
            "verdict": verdict,
        },
    }
    (RUN_DIR / "analysis_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print("\n=== WAVE 22 PILOT-12 SUMMARY ===")
    for k in ("independent", "mixed", "ind+mix", "shared", "multiplicative", "shared+mult", "overall"):
        if k not in fam_agg:
            continue
        fa = fam_agg[k]
        print(
            f"  {k:14s} (n={fa['n']:2d}): init={fa['init_ops']:4d} | "
            f"ArmB(mono)={fa['arm_b_ops']:4d} ({fa['b_vs_init']:+4d}, {fa['b_vs_init']/fa['n']:+.2f}/pz) | "
            f"ArmA(SA)={fa['arm_a_ops']:4d} ({fa['a_vs_init']:+4d}, {fa['a_vs_init']/fa['n']:+.2f}/pz, vsB={fa['a_vs_b']:+d}) | "
            f"Best={fa['best_ops']:4d} ({fa['best_ops']-fa['init_ops']:+4d})"
        )
    print(f"  VERDICT: {verdict} (ArmA overall={ov_avg:+.2f}/pz vs -3.00, ind+mix={im_avg:+.2f}/pz vs -2.50)")
    print(f"  Best CSV written to: {best_csv}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage0-smoke", action="store_true")
    ap.add_argument("--launch-full", action="store_true")
    ap.add_argument("--wait", action="store_true")
    ap.add_argument("--pull-and-finalize", action="store_true")
    args = ap.parse_args()

    quota_before = get_quota_summary()
    print(f"[QUOTA] GPU used={quota_before['resources']['GPU']['used_hours']}h / {quota_before['resources']['GPU']['total_hours']}h", flush=True)

    if args.stage0_smoke:
        ds = stage_cleanroom_dataset("TASK-127 Stage 0 -Werror + ASan/UBSan + 15s smoke")
        w0 = push_worker(0, WORKER_SLUGS[0], ["scored_0098", "scored_0183"], ds, "smoke", 900)
        if args.wait:
            st = poll_until_done([w0["kernel_ref"]], poll_interval=15)
            pull_kernel_output(w0["kernel_ref"], RUN_DIR / "stage0_smoke")
            print(f"[STAGE 0 STATUS] {st}", flush=True)
        return 0

    if args.launch_full:
        ds = stage_cleanroom_dataset("TASK-127 Wave 22 Track A Full 12-puzzle matched SA vs Monotone + Cold-SA")
        workers = []
        for s_idx, (slug_tail, ids) in enumerate(zip(WORKER_SLUGS, SHARD_IDS)):
            workers.append(push_worker(s_idx, slug_tail, ids, ds, "full", 5400))
        manifest = {
            "batch_id": BATCH_ID,
            "dataset_ref": ds,
            "quota_before": quota_before,
            "workers": workers,
        }
        (RUN_DIR / "launch_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        if args.wait:
            refs = [w["kernel_ref"] for w in workers]
            st = poll_until_done(refs, poll_interval=30)
            print(f"[FULL STATUS] {st}", flush=True)
            for w in workers:
                pull_kernel_output(w["kernel_ref"], RUN_DIR / f"shard_{w['shard_index']}")
            return finalize_full_run()
        return 0

    if args.pull_and_finalize:
        manifest = json.loads((RUN_DIR / "launch_manifest.json").read_text(encoding="utf-8"))
        for w in manifest["workers"]:
            pull_kernel_output(w["kernel_ref"], RUN_DIR / f"shard_{w['shard_index']}")
        return finalize_full_run()

    ap.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
