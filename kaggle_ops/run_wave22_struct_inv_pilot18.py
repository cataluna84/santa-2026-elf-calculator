#!/usr/bin/env python3
"""TASK-126: Wave 22 Track B — Exact Generator-Inversion & Structural Compiler (cpp/struct_inv/)
Staging, Stage 0 Remote QA (-Werror + ASan/UBSan), 4-Arm 18-Puzzle Benchmark, and Finalization.

Strictly enforces:
  - ZERO local C++ compilation or solver compute.
  - ONLY private Kaggle CPU workers: cataluna84/santa-2026-cpu-worker-03 and -04.
  - Private dataset cataluna84/santa-2026-struct-inv-dev (is_private=True, server-verified).
  - 0.000h GPU quota (enable_gpu=False, enable_tpu=False, enable_internet=False).
  - Does NOT mutate store/, submissions/, or cpp/triwalk_v9/.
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

DATASET_SLUG = "santa-2026-struct-inv-dev"
DATASET_TITLE = "Santa 2026 Struct Inv Dev"
BATCH_ID = "wave22_struct_inv_pilot18"

# STRICT WORKER OWNERSHIP: ONLY cpu-worker-03 and cpu-worker-04
WORKER_SLUGS = [
    "santa-2026-cpu-worker-03",
    "santa-2026-cpu-worker-04",
]

SHARD_IDS: List[List[str]] = [
    # Shard 0 (cpu-worker-03): 3 shared + 3 mult + 3 mixed
    [
        "scored_0383", "scored_0162", "scored_0517",
        "scored_0528", "scored_0488", "scored_0477",
        "scored_0493", "scored_0263", "scored_0369",
    ],
    # Shard 1 (cpu-worker-04): 3 shared + 3 mult + 3 mixed
    [
        "scored_0484", "scored_0984", "scored_0274",
        "scored_0740", "scored_0193", "scored_0601",
        "scored_0403", "scored_0939", "scored_0170",
    ],
]

ORDERED_IDS: List[str] = [
    # 6 shared
    "scored_0383", "scored_0162", "scored_0517", "scored_0484", "scored_0984", "scored_0274",
    # 6 multiplicative
    "scored_0528", "scored_0488", "scored_0477", "scored_0740", "scored_0193", "scored_0601",
    # 6 mixed
    "scored_0493", "scored_0263", "scored_0369", "scored_0403", "scored_0939", "scored_0170",
]

FAMILY_MAP: Dict[str, str] = {
    "scored_0383": "shared",
    "scored_0162": "shared",
    "scored_0517": "shared",
    "scored_0484": "shared",
    "scored_0984": "shared",
    "scored_0274": "shared",
    "scored_0528": "multiplicative",
    "scored_0488": "multiplicative",
    "scored_0477": "multiplicative",
    "scored_0740": "multiplicative",
    "scored_0193": "multiplicative",
    "scored_0601": "multiplicative",
    "scored_0493": "mixed",
    "scored_0263": "mixed",
    "scored_0369": "mixed",
    "scored_0403": "mixed",
    "scored_0939": "mixed",
    "scored_0170": "mixed",
}

RUN_DIR = WORKSPACE_ROOT / "runs/wave22_struct_inv_pilot18"
SNAP_DIR = WORKSPACE_ROOT / "kaggle_ops/staging/wave22_struct_inv_pilot18_snapshot"
GEN_DIR = DEFAULT_GENERATED_DIR / BATCH_ID
HEAD_CSV = WORKSPACE_ROOT / "submissions/cleanroom_wave8_current.csv"
INIT_SNAPSHOT_CSV = RUN_DIR / "init_snapshot.csv"

WORKER_RUNNER_SRC = r'''#!/usr/bin/env python3
"""Remote Kaggle 4-core CPU worker for TASK-126 Exact Generator-Inversion & Structural Compiler."""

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
        print("Usage: struct_inv_worker.py <shard_spec.json> <stage0|full>", file=sys.stderr)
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

    si_dir = work_dir / "cpp/struct_inv"
    tw_dir = work_dir / "cpp/triwalk_v9"
    si_bin = work_dir / "struct_inv"
    asan_bin = work_dir / "test_struct_inv_asan"
    tw_bin = work_dir / "triwalk_v9"

    # =========================================================================
    # Stage 0: 0-warning -Werror compilation + ASan/UBSan unit tests (fail-fast!)
    # =========================================================================
    build_logs = []
    si_cmd = [
        "g++", "-O3", "-std=c++20", "-march=native", "-pthread", "-fopenmp",
        "-Wall", "-Wextra", "-Wpedantic", "-Werror",
        "-o", str(si_bin), "main.cpp",
    ]
    p_rc, _, p_dt, p_out, p_err = run_cmd(si_cmd, si_dir, env, 300)
    build_logs.append(f"$ {' '.join(si_cmd)}\nrc={p_rc} dt={p_dt}s\n{p_out}\n{p_err}\n")

    asan_cmd = [
        "g++", "-O1", "-g", "-std=c++20", "-pthread", "-fopenmp",
        "-fsanitize=address,undefined", "-fno-omit-frame-pointer",
        "-Wall", "-Wextra", "-Wpedantic", "-Werror",
        "-o", str(asan_bin), "test_struct_inv.cpp",
    ]
    a_rc, _, a_dt, a_out, a_err = run_cmd(asan_cmd, si_dir, env, 300)
    build_logs.append(f"$ {' '.join(asan_cmd)}\nrc={a_rc} dt={a_dt}s\n{a_out}\n{a_err}\n")

    tw_rc, tw_dt = 0, 0.0
    if run_mode == "full":
        tw_cmd = [
            "g++", "-O3", "-std=c++20", "-march=native", "-fopenmp",
            "-Wall", "-Wextra", "-Wpedantic", "-Werror",
            "-o", str(tw_bin), "triwalk_cli.cpp",
        ]
        tw_rc, _, tw_dt, tw_out, tw_err = run_cmd(tw_cmd, tw_dir, env, 300)
        build_logs.append(f"$ {' '.join(tw_cmd)}\nrc={tw_rc} dt={tw_dt}s\n{tw_out}\n{tw_err}\n")

    (output_dir / f"build_s{shard_idx}.log").write_text("\n".join(build_logs), encoding="utf-8")
    print(
        f"[Stage 0 Build s{shard_idx}] struct_inv={p_rc}({p_dt}s) "
        f"asan={a_rc}({a_dt}s) triwalk_v9={tw_rc}({tw_dt}s)",
        flush=True,
    )
    if p_rc != 0 or a_rc != 0 or tw_rc != 0:
        print("\n".join(build_logs)[-6000:], flush=True)
        raise RuntimeError(f"Build failed: struct_inv={p_rc} asan={a_rc} triwalk_v9={tw_rc}")

    t_rc, t_to, t_dt, t_out, t_err = run_cmd([str(asan_bin)], work_dir, env, 300)
    (output_dir / f"asan_test_s{shard_idx}.log").write_text(
        f"rc={t_rc} to={t_to} dt={t_dt}s\n{t_out}\n{t_err}\n", encoding="utf-8"
    )
    print(f"[Stage 0 ASan+UBSan s{shard_idx}] rc={t_rc} to={t_to} dt={t_dt}s\n{t_out}", flush=True)
    if t_rc != 0 or t_to:
        print(t_err[-4000:], flush=True)
        raise RuntimeError(f"ASan+UBSan tests failed: rc={t_rc} to={t_to}")

    if run_mode == "stage0":
        # Fast 3-puzzle smoke test: 1 shared + 1 mult + 1 mixed (cold + warm_inject)
        smoke_ids = "scored_0162,scored_0528,scored_0493"
        for tag, mode_arg, extra in [
            ("smoke_cold", "cold", []),
            ("smoke_warm", "warm_inject", ["--init", str(init_csv), "--inject-slack", "6"]),
        ]:
            cmd = [
                str(si_bin),
                "--puzzles", str(puzzles_csv),
                "--ids", smoke_ids,
                "--mode", mode_arg,
                "--threads", str(threads),
                "--seed", "22126",
                "--out-csv", str(output_dir / f"{tag}.csv"),
                "--out-json", str(output_dir / f"{tag}_stats.json"),
            ] + extra
            rc, to, dt, out, err = run_cmd(cmd, work_dir, env, 300)
            (output_dir / f"{tag}.log").write_text(
                f"$ {' '.join(cmd)}\nrc={rc} to={to} dt={dt}s\n{out}\n{err}\n", encoding="utf-8"
            )
            print(f"[STAGE0 {tag}] rc={rc} dt={dt}s\n{out}", flush=True)
            if rc != 0 or to:
                print(err[-3000:], flush=True)
                raise RuntimeError(f"Stage0 {tag} failed: rc={rc} to={to}")
        summary = {
            "mode": "stage0",
            "asan_rc": t_rc,
            "asan_dt": t_dt,
            "total_wall_sec": round(time.perf_counter() - t_total, 2),
        }
        (output_dir / "stage0_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        return 0

    # =========================================================================
    # Full 4-Arm Matched Benchmark on Shard (9 puzzles, 60s Triwalk v9 polish)
    # =========================================================================
    ids_csv_arg = ",".join(all_ids)
    matched_seed = str(22126 + shard_idx * 100)

    # 1) Arm 1: struct_inv Cold (from scratch, 0s Triwalk polish)
    arm1_csv = output_dir / f"arm1_cold_s{shard_idx}.csv"
    arm1_json = output_dir / f"arm1_cold_s{shard_idx}_stats.json"
    cmd_arm1 = [
        str(si_bin),
        "--puzzles", str(puzzles_csv),
        "--ids", ids_csv_arg,
        "--mode", "cold",
        "--threads", str(threads),
        "--seed", matched_seed,
        "--out-csv", str(arm1_csv),
        "--out-json", str(arm1_json),
    ]
    r1_rc, r1_to, r1_dt, r1_out, r1_err = run_cmd(cmd_arm1, work_dir, env, 600)
    (output_dir / f"arm1_cold_s{shard_idx}.log").write_text(
        f"$ {' '.join(cmd_arm1)}\nrc={r1_rc} to={r1_to} dt={r1_dt}s\n{r1_out}\n{r1_err}\n",
        encoding="utf-8",
    )
    print(f"[Arm 1 Cold s{shard_idx}] rc={r1_rc} dt={r1_dt}s\n{r1_out}", flush=True)
    if r1_rc != 0 or r1_to:
        print(r1_err[-3000:], flush=True)
        raise RuntimeError(f"Arm 1 Cold failed: rc={r1_rc} to={r1_to}")

    # 2) Arm 3 pre-step: Warm-Hub-Inject on init_snapshot.csv (slack=6)
    arm3_pre_csv = output_dir / f"arm3_warm_pre_s{shard_idx}.csv"
    arm3_pre_json = output_dir / f"arm3_warm_pre_s{shard_idx}_stats.json"
    cmd_arm3_pre = [
        str(si_bin),
        "--puzzles", str(puzzles_csv),
        "--ids", ids_csv_arg,
        "--mode", "warm_inject",
        "--init", str(init_csv),
        "--inject-slack", "6",
        "--threads", str(threads),
        "--seed", matched_seed,
        "--out-csv", str(arm3_pre_csv),
        "--out-json", str(arm3_pre_json),
    ]
    r3p_rc, r3p_to, r3p_dt, r3p_out, r3p_err = run_cmd(cmd_arm3_pre, work_dir, env, 600)
    (output_dir / f"arm3_warm_pre_s{shard_idx}.log").write_text(
        f"$ {' '.join(cmd_arm3_pre)}\nrc={r3p_rc} to={r3p_to} dt={r3p_dt}s\n{r3p_out}\n{r3p_err}\n",
        encoding="utf-8",
    )
    print(f"[Arm 3 Warm-Pre s{shard_idx}] rc={r3p_rc} dt={r3p_dt}s\n{r3p_out}", flush=True)
    if r3p_rc != 0 or r3p_to:
        print(r3p_err[-3000:], flush=True)
        raise RuntimeError(f"Arm 3 Warm-Pre failed: rc={r3p_rc} to={r3p_to}")

    # Helper to run unmodified Triwalk v9 for 60s/puzzle with IDENTICAL seed & thread config
    def run_triwalk_arm(tag: str, init_path: Path) -> tuple[int, float]:
        out_csv = output_dir / f"{tag}_s{shard_idx}.csv"
        out_dir_tw = output_dir / f"{tag}_s{shard_idx}_tw"
        cmd = [
            str(tw_bin),
            "--puzzles", str(puzzles_csv),
            "--init", str(init_path),
            "--ids", ids_csv_arg,
            "--seconds-per-puzzle", "60",
            "--threads", str(threads),
            "--seed", matched_seed,
            "--out-csv", str(out_csv),
            "--out-dir", str(out_dir_tw),
        ]
        rc, to, dt, out, err = run_cmd(cmd, work_dir, env, 1200)
        (output_dir / f"{tag}_s{shard_idx}.log").write_text(
            f"$ {' '.join(cmd)}\nrc={rc} to={to} dt={dt}s\n{out}\n{err}\n",
            encoding="utf-8",
        )
        print(f"[{tag} s{shard_idx}] rc={rc} to={to} dt={dt}s\n{out[-3000:]}", flush=True)
        if rc != 0 or to:
            print(err[-3000:], flush=True)
            raise RuntimeError(f"{tag} failed: rc={rc} to={to}")
        return rc, dt

    # 3) Control: 138,983 head + 60s Triwalk v9
    ctrl_rc, ctrl_dt = run_triwalk_arm("ctrl_tw60", init_csv)

    # 4) Arm 2: struct_inv Cold + 60s Triwalk v9
    arm2_rc, arm2_dt = run_triwalk_arm("arm2_cold_tw60", arm1_csv)

    # 5) Arm 3: Warm-Hub-Inject + 60s Triwalk v9
    arm3_rc, arm3_dt = run_triwalk_arm("arm3_warm_tw60", arm3_pre_csv)

    summary = {
        "shard_index": shard_idx,
        "puzzle_ids": all_ids,
        "asan_rc": t_rc,
        "asan_dt": t_dt,
        "arm1_cold_dt": r1_dt,
        "arm3_warm_pre_dt": r3p_dt,
        "ctrl_tw60_dt": ctrl_dt,
        "arm2_cold_tw60_dt": arm2_dt,
        "arm3_warm_tw60_dt": arm3_dt,
        "total_wall_sec": round(time.perf_counter() - t_total, 2),
    }
    (output_dir / f"pilot18_s{shard_idx}_summary.json").write_text(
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

    # Also write cohort_18.json for auditability
    cohort_meta = {
        "batch_id": BATCH_ID,
        "head_source": str(HEAD_CSV.relative_to(WORKSPACE_ROOT)),
        "ordered_ids": ORDERED_IDS,
        "family_map": FAMILY_MAP,
        "shards": [
            {"shard_index": i, "worker_slug": WORKER_SLUGS[i], "puzzle_ids": SHARD_IDS[i]}
            for i in range(len(WORKER_SLUGS))
        ],
    }
    (RUN_DIR / "cohort_18.json").write_text(json.dumps(cohort_meta, indent=2) + "\n", encoding="utf-8")
    return subset


def stage_cleanroom_dataset(version_notes: str) -> str:
    freeze_init_snapshot()
    if SNAP_DIR.exists():
        shutil.rmtree(SNAP_DIR)
    for sub in ("cpp/struct_inv", "cpp/triwalk_v9", "cpp/include", "cpp/scheduler"):
        (SNAP_DIR / sub).mkdir(parents=True, exist_ok=True)

    for folder in ("cpp/struct_inv", "cpp/triwalk_v9"):
        for p in sorted((WORKSPACE_ROOT / folder).iterdir()):
            if p.is_file() and (p.name == "Makefile" or p.suffix in (".hpp", ".cpp")):
                shutil.copy2(p, SNAP_DIR / folder / p.name)

    shutil.copy2(WORKSPACE_ROOT / "cpp/include/verifier.hpp", SNAP_DIR / "cpp/include/verifier.hpp")
    shutil.copy2(WORKSPACE_ROOT / "cpp/scheduler/reg_sched.hpp", SNAP_DIR / "cpp/scheduler/reg_sched.hpp")
    shutil.copy2(INIT_SNAPSHOT_CSV, SNAP_DIR / "init_snapshot.csv")

    runner_p = SNAP_DIR / "struct_inv_worker.py"
    runner_p.write_text(WORKER_RUNNER_SRC, encoding="utf-8")
    runner_p.chmod(0o755)

    username = get_username()
    dataset_ref = f"{username}/{DATASET_SLUG}"
    staged = build_staged_dataset(
        slug=DATASET_SLUG,
        title=DATASET_TITLE,
        username=username,
        includes=["cpp", "init_snapshot.csv", "struct_inv_worker.py"],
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
        "run_cmd": f"python3 /tmp/santa_work/struct_inv_worker.py {{shard_spec}} {run_mode}",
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
        f"private={smeta['is_private']} gpu={smeta['enable_gpu']} net={smeta['enable_internet']} n_ids={len(ids)}",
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

    arm_maps: Dict[str, Dict[str, str]] = {
        "ctrl": {},
        "arm1_cold": {},
        "arm2_cold_tw60": {},
        "arm3_warm_pre": {},
        "arm3_warm_tw60": {},
    }
    cold_stats: Dict[str, dict] = {}
    warm_stats: Dict[str, dict] = {}
    shard_summaries: List[dict] = []

    for s in (0, 1):
        sdir = RUN_DIR / f"shard_{s}"
        arm_maps["ctrl"].update(load_csv_map(sdir / f"ctrl_tw60_s{s}.csv"))
        arm_maps["arm1_cold"].update(load_csv_map(sdir / f"arm1_cold_s{s}.csv"))
        arm_maps["arm2_cold_tw60"].update(load_csv_map(sdir / f"arm2_cold_tw60_s{s}.csv"))
        arm_maps["arm3_warm_pre"].update(load_csv_map(sdir / f"arm3_warm_pre_s{s}.csv"))
        arm_maps["arm3_warm_tw60"].update(load_csv_map(sdir / f"arm3_warm_tw60_s{s}.csv"))

        for fname, dst in [
            (f"arm1_cold_s{s}_stats.json", cold_stats),
            (f"arm3_warm_pre_s{s}_stats.json", warm_stats),
        ]:
            p = sdir / fname
            if p.is_file():
                d = json.loads(p.read_text(encoding="utf-8"))
                for rec in d.get("puzzles", []):
                    dst[rec["id"]] = rec
        sp = sdir / f"pilot18_s{s}_summary.json"
        if sp.is_file():
            shard_summaries.append(json.loads(sp.read_text(encoding="utf-8")))

    def eval_prog(pid: str, prog_json: str) -> tuple[bool, int, int, str]:
        if not prog_json:
            return False, 10**9, 99, "missing"
        res = verify_program(puzzles[pid], json.loads(prog_json))
        return res.valid, res.length, res.peak_live_regs, res.error or ""

    rows = []
    best_map: Dict[str, str] = {}
    best_source: Dict[str, str] = {}
    fam_totals: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))

    for pid in ORDERED_IDS:
        fam = FAMILY_MAP[pid]
        iv, iops, ipk, ierr = eval_prog(pid, init_map.get(pid, ""))
        if not iv:
            raise RuntimeError(f"Init program invalid for {pid}: {ierr}")

        arm_res = {}
        candidates = [("init", iops, ipk, init_map[pid])]
        for k in ("ctrl", "arm1_cold", "arm2_cold_tw60", "arm3_warm_pre", "arm3_warm_tw60"):
            v, ops, pk, err = eval_prog(pid, arm_maps[k].get(pid, ""))
            if not v:
                raise RuntimeError(f"Arm {k} INVALID for {pid}: {err}")
            arm_res[k] = (ops, pk)
            candidates.append((k, ops, pk, arm_maps[k][pid]))

        # Strictly monotone best (lowest ops, then lowest peak)
        candidates.sort(key=lambda x: (x[1], x[2]))
        win_arm, win_ops, win_pk, win_prog = candidates[0]
        best_map[pid] = win_prog
        best_source[pid] = win_arm

        # Best struct_inv-attributed arm (Arm 1, Arm 2, Arm 3) vs Control
        si_best_ops = min(arm_res["arm1_cold"][0], arm_res["arm2_cold_tw60"][0], arm_res["arm3_warm_tw60"][0])
        ctrl_ops = arm_res["ctrl"][0]

        cs = cold_stats.get(pid, {})
        ws = warm_stats.get(pid, {})
        row = {
            "id": pid,
            "family": fam,
            "init_ops": iops,
            "init_peak": ipk,
            "ctrl_ops": ctrl_ops,
            "ctrl_peak": arm_res["ctrl"][1],
            "arm1_cold_ops": arm_res["arm1_cold"][0],
            "arm1_cold_peak": arm_res["arm1_cold"][1],
            "arm2_cold_tw60_ops": arm_res["arm2_cold_tw60"][0],
            "arm2_cold_tw60_peak": arm_res["arm2_cold_tw60"][1],
            "arm3_warm_pre_ops": arm_res["arm3_warm_pre"][0],
            "arm3_warm_tw60_ops": arm_res["arm3_warm_tw60"][0],
            "arm3_warm_tw60_peak": arm_res["arm3_warm_tw60"][1],
            "best_ops": win_ops,
            "best_peak": win_pk,
            "best_source": win_arm,
            "delta_ctrl_vs_init": ctrl_ops - iops,
            "delta_arm1_vs_init": arm_res["arm1_cold"][0] - iops,
            "delta_arm2_vs_ctrl": arm_res["arm2_cold_tw60"][0] - ctrl_ops,
            "delta_arm3_vs_ctrl": arm_res["arm3_warm_tw60"][0] - ctrl_ops,
            "delta_best_si_vs_ctrl": si_best_ops - ctrl_ops,
            "delta_best_vs_init": win_ops - iops,
            "cold_strategy": cs.get("winning_strategy", ""),
            "m1_ops": cs.get("m1_ops", -1),
            "m2_ops": cs.get("m2_ops", -1),
            "m3_ops": cs.get("m3_ops", -1),
            "warm_detail": ws.get("warm_mode_detail", ""),
            "warm_missing_hubs": ws.get("warm_missing_hubs", 0),
            "warm_injected_hubs": ws.get("warm_injected_hubs", 0),
        }
        rows.append(row)

        for bucket in (fam, "shared+mult" if fam in ("shared", "multiplicative") else "_other", "ALL"):
            if bucket == "_other":
                continue
            fam_totals[bucket]["n"] += 1
            fam_totals[bucket]["init"] += iops
            fam_totals[bucket]["ctrl"] += ctrl_ops
            fam_totals[bucket]["arm1"] += arm_res["arm1_cold"][0]
            fam_totals[bucket]["arm2"] += arm_res["arm2_cold_tw60"][0]
            fam_totals[bucket]["arm3"] += arm_res["arm3_warm_tw60"][0]
            fam_totals[bucket]["si_best"] += si_best_ops
            fam_totals[bucket]["best"] += win_ops

    best_csv = RUN_DIR / "struct_inv_pilot18_best.csv"
    write_csv(best_csv, ORDERED_IDS, best_map)

    summary_out = {
        "batch_id": BATCH_ID,
        "rows": rows,
        "family_totals": {k: dict(v) for k, v in fam_totals.items()},
        "shard_summaries": shard_summaries,
        "quota_after": quota_after,
    }
    (RUN_DIR / "pilot18_analysis.json").write_text(json.dumps(summary_out, indent=2) + "\n", encoding="utf-8")

    print("\n=== WAVE 22 STRUCT_INV PILOT 18 RESULTS ===", flush=True)
    hdr = (
        f"{'ID':12s} {'Fam':6s} {'Init':>5s} {'Ctrl':>5s} {'A1Cold':>6s} "
        f"{'A2C+60':>6s} {'A3Pre':>5s} {'A3W+60':>6s} {'Best':>5s} {'Src':>14s} {'dSI-C':>6s}"
    )
    print(hdr, flush=True)
    for r in rows:
        print(
            f"{r['id']:12s} {r['family'][:6]:6s} {r['init_ops']:5d} {r['ctrl_ops']:5d} "
            f"{r['arm1_cold_ops']:6d} {r['arm2_cold_tw60_ops']:6d} {r['arm3_warm_pre_ops']:5d} "
            f"{r['arm3_warm_tw60_ops']:6d} {r['best_ops']:5d} {r['best_source']:>14s} "
            f"{r['delta_best_si_vs_ctrl']:+6d}",
            flush=True,
        )

    print("\n=== FAMILY SUMMARY (mean ops/puzzle delta vs Control) ===", flush=True)
    for k in ("shared", "multiplicative", "shared+mult", "mixed", "ALL"):
        ft = fam_totals[k]
        n = max(1, ft["n"])
        print(
            f"  {k:15s} (n={n:2d}): init={ft['init']} ctrl={ft['ctrl']} "
            f"A1={ft['arm1']} A2={ft['arm2']}({(ft['arm2']-ft['ctrl'])/n:+.2f}/pz) "
            f"A3={ft['arm3']}({(ft['arm3']-ft['ctrl'])/n:+.2f}/pz) "
            f"SI_best={ft['si_best']}({(ft['si_best']-ft['ctrl'])/n:+.2f}/pz) "
            f"Best={ft['best']}({(ft['best']-ft['init'])/n:+.2f}/pz vs init)",
            flush=True,
        )
    print(f"\n[WROTE] {best_csv}", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage0", action="store_true", help="Run Stage 0 (-Werror + ASan/UBSan + 3-pz smoke) on cpu-worker-03")
    ap.add_argument("--full", action="store_true", help="Run full 4-arm 18-puzzle benchmark across cpu-worker-03 and -04")
    ap.add_argument("--pull", action="store_true", help="Pull outputs from cpu-worker-03 and -04 and finalize")
    ap.add_argument("--finalize", action="store_true", help="Finalize already-pulled outputs")
    ap.add_argument("--no-stage", action="store_true", help="Skip re-uploading dataset (reuse latest version)")
    ap.add_argument("--notes", default="Wave22 struct_inv pilot18", help="Dataset version notes")
    args = ap.parse_args()

    quota_before = get_quota_summary()
    print(f"[QUOTA BEFORE] GPU used={quota_before['resources']['GPU']['used_hours']}h", flush=True)

    username = get_username()
    dataset_ref = f"{username}/{DATASET_SLUG}"

    if args.stage0:
        if not args.no_stage:
            dataset_ref = stage_cleanroom_dataset(f"{args.notes} (stage0)")
        info = push_worker(
            shard_idx=0,
            slug_tail=WORKER_SLUGS[0],
            ids=SHARD_IDS[0],
            dataset_ref=dataset_ref,
            run_mode="stage0",
            time_budget_sec=900,
        )
        (RUN_DIR / "stage0_launch.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
        st = poll_until_done([info["kernel_ref"]], poll_interval=15)
        out_dir = RUN_DIR / "stage0_out"
        pull_kernel_output(info["kernel_ref"], out_dir)
        print(f"[STAGE0 STATUS] {st}", flush=True)
        for p in sorted(out_dir.glob("*.log")):
            print(f"\n--- {p.name} ---\n{p.read_text(encoding='utf-8')[-3000:]}", flush=True)
        if any("COMPLETE" not in v for v in st.values()):
            return 1
        return 0

    if args.full:
        if not args.no_stage:
            dataset_ref = stage_cleanroom_dataset(f"{args.notes} (full pilot18)")
        launches = []
        for s in (0, 1):
            info = push_worker(
                shard_idx=s,
                slug_tail=WORKER_SLUGS[s],
                ids=SHARD_IDS[s],
                dataset_ref=dataset_ref,
                run_mode="full",
                time_budget_sec=3600,
            )
            launches.append(info)
        (RUN_DIR / "full_launch.json").write_text(json.dumps(launches, indent=2) + "\n", encoding="utf-8")
        refs = [x["kernel_ref"] for x in launches]
        st = poll_until_done(refs, poll_interval=20)
        for s, kref in enumerate(refs):
            pull_kernel_output(kref, RUN_DIR / f"shard_{s}")
        print(f"[FULL STATUS] {st}", flush=True)
        if any("COMPLETE" not in v for v in st.values()):
            return 1
        return finalize_full_run()

    if args.pull:
        for s, slug in enumerate(WORKER_SLUGS):
            pull_kernel_output(f"{username}/{slug}", RUN_DIR / f"shard_{s}")
        return finalize_full_run()

    if args.finalize:
        return finalize_full_run()

    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
