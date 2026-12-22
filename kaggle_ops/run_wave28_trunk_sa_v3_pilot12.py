#!/usr/bin/env python3
"""Wave 28 (TASK-141): TrunkSA-v3 30b-40b Upper-Scale Midpoint-Hub CPU Pilot on Kaggle (0.000h GPU).

Matched 4-arm protocol on 12 independent 30b-40b puzzles (head = 1,165 ops from 138,648 head):
  - Arm 1 (arm1_cold):        Cold TrunkSA-v3 (Stage 1B 2B/3 + B-midpoint -> Upper-Scale SA, 180s/pz)
  - Arm 2 (arm2_cold_tw9):    Light 60s/pz triwalk_v9 polish on Arm 1's best cold basin (--no-cold-island)
  - Arm 3 (arm3_warm):        Warm TrunkSA-v3 directly from 138,648 head (120s/pz)
  - Arm 4 (arm4_memetic_tw9): Memetic Pool (138,648 Head + Arm 1 Cold TrunkSA-v3 -> 60s/pz triwalk_v9 --pool-csvs)

Strict compliance:
  - ZERO local g++ compilation or C++ solver execution.
  - Private dataset ONLY: cataluna84/santa-2026-wave28-trunk-sa-v3-pilot12 (server-verified).
  - Private 4-CPU workers ONLY: cataluna84/santa-2026-cpu-worker-01 & cpu-worker-02
    (enable_gpu=False, enable_tpu=False, enable_internet=False, is_private=True, 0.000h GPU).
  - Leaves store/ and submissions/cleanroom_wave8_current.csv strictly READ-ONLY.
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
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
    get_quota_summary,
    get_username,
    slugify_title_from_slug,
    verify_kernel_private_on_server,
)
from kaggle_ops.package_dataset import build_staged_dataset, push_private_dataset
from kaggle_ops.worker_template import render_worker_script

csv.field_size_limit(16 * 1024 * 1024)

DATASET_SLUG = "santa-2026-wave28-trunk-sa-v3-pilot12"
DATASET_TITLE = "Santa 2026 Wave28 TrunkSA v3 Pilot12"
BATCH_ID = "wave28_trunk_sa_v3_pilot12"

# STRICT WORKER OWNERSHIP: ONLY cpu-worker-01 and cpu-worker-02
WORKER_SLUGS = [
    "santa-2026-cpu-worker-01",
    "santa-2026-cpu-worker-02",
]

IND_30B = [
    "scored_0773", "scored_0541", "scored_0350",
    "scored_0252", "scored_0911", "scored_0378",
]
IND_40B = [
    "scored_0797", "scored_0478", "scored_0867",
    "scored_0703", "scored_0520", "scored_0098",
]
ORDERED_IDS: List[str] = IND_30B + IND_40B

# Balanced shards ordered hardest-first for OpenMP dynamic scheduling (identical to Wave 27)
SHARD_IDS: List[List[str]] = [
    # Shard 0 (cpu-worker-01): 3x 40b + 3x 30b (head = 551)
    ["scored_0098", "scored_0867", "scored_0478", "scored_0378", "scored_0252", "scored_0773"],
    # Shard 1 (cpu-worker-02): 3x 40b + 3x 30b (head = 614)
    ["scored_0520", "scored_0703", "scored_0797", "scored_0911", "scored_0350", "scored_0541"],
]

# 4-puzzle smoke micro-bench covering 30b small/large and 40b small/large (incl n_start=2)
SMOKE_IDS: List[str] = ["scored_0098", "scored_0797", "scored_0911", "scored_0773"]

RUN_DIR = WORKSPACE_ROOT / "runs" / BATCH_ID
SNAP_DIR = WORKSPACE_ROOT / "kaggle_ops/staging" / f"{BATCH_ID}_snapshot"
GEN_DIR = DEFAULT_GENERATED_DIR / BATCH_ID
HEAD_CSV = WORKSPACE_ROOT / "submissions/cleanroom_wave8_current.csv"
HEAD_SNAPSHOT_CSV = RUN_DIR / "head_pilot12.csv"

REMOTE_WORKER_SRC = r'''#!/usr/bin/env python3
"""Remote Kaggle 4-CPU worker for Wave 28 TrunkSA-v3 Pilot12 (4 arms)."""

from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path

csv.field_size_limit(16 * 1024 * 1024)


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
        print("Usage: tsa3_worker.py <shard_spec.json> <smoke|full>", file=sys.stderr)
        return 2

    spec = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    run_mode = sys.argv[2]
    shard_idx = int(spec["shard_index"])
    ids: list[str] = list(spec["puzzle_ids"])
    work_dir = Path(spec["work_dir"])
    out_dir = Path(spec["output_dir"])
    threads = int(spec.get("threads", 4))
    puzzles_csv = find_puzzles_csv(spec.get("puzzles_csv"))
    head_csv = work_dir / "head_pilot12.csv"
    out_dir.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = str(threads)
    tsa_dir = work_dir / "cpp/trunk_sa_v3"
    tw9_dir = work_dir / "cpp/triwalk_v9"

    # =========================================================================
    # Stage 0: Strict -Werror builds (trunk_sa_v3 + triwalk_v9) + ASan/UBSan tests
    # =========================================================================
    build_logs = []
    rc_tsa, _, dt_tsa, out_tsa, err_tsa = run_cmd(["make", "-j4", "all"], tsa_dir, env, 300)
    build_logs.append(f"$ make -j4 all (trunk_sa_v3)\nrc={rc_tsa} dt={dt_tsa}s\n{out_tsa}\n{err_tsa}\n")

    rc_asan_b, _, dt_ab, out_ab, err_ab = run_cmd(["make", "test_trunk_sa_v3_asan"], tsa_dir, env, 300)
    build_logs.append(f"$ make test_trunk_sa_v3_asan\nrc={rc_asan_b} dt={dt_ab}s\n{out_ab}\n{err_ab}\n")

    rc_tw9, _, dt_tw9, out_tw9, err_tw9 = run_cmd(["make", "-j4", "triwalk_v9"], tw9_dir, env, 300)
    build_logs.append(f"$ make -j4 triwalk_v9\nrc={rc_tw9} dt={dt_tw9}s\n{out_tw9}\n{err_tw9}\n")

    (out_dir / f"build_s{shard_idx}.log").write_text("\n".join(build_logs), encoding="utf-8")
    print(f"[Build s{shard_idx}] tsa3={rc_tsa}({dt_tsa}s) asan_b={rc_asan_b}({dt_ab}s) tw9={rc_tw9}({dt_tw9}s)", flush=True)
    if rc_tsa != 0 or rc_asan_b != 0 or rc_tw9 != 0:
        print("\n".join(build_logs)[-6000:], flush=True)
        return 1

    rc_t, to_t, dt_t, out_t, err_t = run_cmd(["./test_trunk_sa_v3_asan"], tsa_dir, env, 300)
    (out_dir / f"asan_test_s{shard_idx}.log").write_text(f"rc={rc_t} to={to_t} dt={dt_t}s\n{out_t}\n{err_t}\n", encoding="utf-8")
    print(f"[ASan/UBSan Unit Tests s{shard_idx}] rc={rc_t} to={to_t} dt={dt_t}s\n{out_t}", flush=True)
    if rc_t != 0 or to_t:
        print(err_t[-3000:], flush=True)
        return 1

    tsa_bin = tsa_dir / "trunk_sa_v3"
    tw9_bin = tw9_dir / "triwalk_v9"
    ids_arg = ",".join(ids)
    timings: dict[str, float] = {"build": round(dt_tsa + dt_ab + dt_tw9, 2), "asan_test": dt_t}

    if run_mode == "smoke":
        sec_arm1 = 20
        sec_arm2 = 15
        sec_arm3 = 15
        sec_arm4 = 15
    else:
        sec_arm1 = 180
        sec_arm2 = 60
        sec_arm3 = 120
        sec_arm4 = 60

    base_seed = 280001 + shard_idx * 1000

    # =========================================================================
    # Arm 1: Cold TrunkSA-v3 (pure cold, zero knowledge of warm head)
    # =========================================================================
    arm1_csv = out_dir / f"arm1_cold_s{shard_idx}.csv"
    arm1_json = out_dir / f"arm1_cold_s{shard_idx}_stats.json"
    cmd1 = [
        str(tsa_bin),
        "--puzzles", str(puzzles_csv),
        "--ids", ids_arg,
        "--arm", "cold_trunk_sa_v3",
        "--seconds-per-puzzle", str(sec_arm1),
        "--stage1-frac", "0.16",
        "--threads", str(threads),
        "--seed", str(base_seed + 11),
        "--out-csv", str(arm1_csv),
        "--out-json", str(arm1_json),
    ]
    rc1, to1, dt1, out1, err1 = run_cmd(cmd1, work_dir, env, max(300, sec_arm1 * len(ids) + 240))
    (out_dir / f"arm1_cold_s{shard_idx}.log").write_text(
        f"$ {' '.join(cmd1)}\nrc={rc1} to={to1} dt={dt1}s\n{out1}\n{err1}\n", encoding="utf-8"
    )
    timings["arm1_cold"] = dt1
    print(f"[Arm 1 Cold s{shard_idx}] rc={rc1} to={to1} dt={dt1}s\n{out1}", flush=True)
    if rc1 != 0 or to1:
        print(err1[-3000:], flush=True)
        return 1

    # =========================================================================
    # Arm 2: Cold TrunkSA-v3 -> Light TW9 Polish (strictly --no-cold-island!)
    # =========================================================================
    arm2_csv = out_dir / f"arm2_cold_tw9_s{shard_idx}.csv"
    arm2_dir = work_dir / f"tw9_arm2_s{shard_idx}"
    arm2_dir.mkdir(parents=True, exist_ok=True)
    cmd2 = [
        str(tw9_bin),
        "--puzzles", str(puzzles_csv),
        "--init", str(arm1_csv),
        "--ids", ids_arg,
        "--seconds-per-puzzle", str(sec_arm2),
        "--threads", str(threads),
        "--seed", str(base_seed + 22),
        "--soft-reg-cap", "52",
        "--no-17d",
        "--no-17e",
        "--no-move18",
        "--no-hub-insert",
        "--no-internal-lll",
        "--no-midtree-rr",
        "--no-cold-island",
        "--out-dir", str(arm2_dir),
        "--out-csv", str(arm2_csv),
    ]
    rc2, to2, dt2, out2, err2 = run_cmd(cmd2, work_dir, env, max(300, sec_arm2 * len(ids) + 240))
    (out_dir / f"arm2_cold_tw9_s{shard_idx}.log").write_text(
        f"$ {' '.join(cmd2)}\nrc={rc2} to={to2} dt={dt2}s\n{out2}\n{err2}\n", encoding="utf-8"
    )
    if (arm2_dir / "summary.json").is_file():
        (out_dir / f"arm2_cold_tw9_s{shard_idx}_summary.json").write_text(
            (arm2_dir / "summary.json").read_text(encoding="utf-8"), encoding="utf-8"
        )
    timings["arm2_cold_tw9"] = dt2
    print(f"[Arm 2 Cold->TW9 s{shard_idx}] rc={rc2} to={to2} dt={dt2}s\n{out2}", flush=True)
    if rc2 != 0 or to2:
        print(err2[-3000:], flush=True)
        return 1

    # =========================================================================
    # Arm 3: Warm TrunkSA-v3 (directly from 138,648 head)
    # =========================================================================
    arm3_csv = out_dir / f"arm3_warm_s{shard_idx}.csv"
    arm3_json = out_dir / f"arm3_warm_s{shard_idx}_stats.json"
    cmd3 = [
        str(tsa_bin),
        "--puzzles", str(puzzles_csv),
        "--ids", ids_arg,
        "--arm", "warm_trunk_sa_v3",
        "--init", str(head_csv),
        "--seconds-per-puzzle", str(sec_arm3),
        "--threads", str(threads),
        "--seed", str(base_seed + 33),
        "--out-csv", str(arm3_csv),
        "--out-json", str(arm3_json),
    ]
    rc3, to3, dt3, out3, err3 = run_cmd(cmd3, work_dir, env, max(300, sec_arm3 * len(ids) + 240))
    (out_dir / f"arm3_warm_s{shard_idx}.log").write_text(
        f"$ {' '.join(cmd3)}\nrc={rc3} to={to3} dt={dt3}s\n{out3}\n{err3}\n", encoding="utf-8"
    )
    timings["arm3_warm"] = dt3
    print(f"[Arm 3 Warm s{shard_idx}] rc={rc3} to={to3} dt={dt3}s\n{out3}", flush=True)
    if rc3 != 0 or to3:
        print(err3[-3000:], flush=True)
        return 1

    # =========================================================================
    # Arm 4: Memetic Pool (Head + Cold TrunkSA-v3 -> 60s/pz triwalk_v9 --pool-csvs!)
    # =========================================================================
    arm4_csv = out_dir / f"arm4_memetic_tw9_s{shard_idx}.csv"
    arm4_dir = work_dir / f"tw9_arm4_s{shard_idx}"
    arm4_dir.mkdir(parents=True, exist_ok=True)
    cmd4 = [
        str(tw9_bin),
        "--puzzles", str(puzzles_csv),
        "--init", str(head_csv),
        "--pool-csvs", str(arm1_csv),
        "--ids", ids_arg,
        "--seconds-per-puzzle", str(sec_arm4),
        "--threads", str(threads),
        "--seed", str(base_seed + 44),
        "--soft-reg-cap", "52",
        "--no-17d",
        "--no-17e",
        "--no-move18",
        "--no-hub-insert",
        "--no-internal-lll",
        "--no-midtree-rr",
        "--no-cold-island",
        "--out-dir", str(arm4_dir),
        "--out-csv", str(arm4_csv),
    ]
    rc4, to4, dt4, out4, err4 = run_cmd(cmd4, work_dir, env, max(300, sec_arm4 * len(ids) + 240))
    (out_dir / f"arm4_memetic_tw9_s{shard_idx}.log").write_text(
        f"$ {' '.join(cmd4)}\nrc={rc4} to={to4} dt={dt4}s\n{out4}\n{err4}\n", encoding="utf-8"
    )
    if (arm4_dir / "summary.json").is_file():
        (out_dir / f"arm4_memetic_tw9_s{shard_idx}_summary.json").write_text(
            (arm4_dir / "summary.json").read_text(encoding="utf-8"), encoding="utf-8"
        )
    timings["arm4_memetic_tw9"] = dt4
    print(f"[Arm 4 Memetic->TW9 s{shard_idx}] rc={rc4} to={to4} dt={dt4}s\n{out4}", flush=True)
    if rc4 != 0 or to4:
        print(err4[-3000:], flush=True)
        return 1

    summary = {
        "mode": run_mode,
        "shard_index": shard_idx,
        "puzzle_ids": ids,
        "timings_sec": timings,
        "total_wall_sec": round(time.perf_counter() - t_total, 2),
    }
    (out_dir / f"tsa3_{run_mode}_s{shard_idx}_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(f"=== WORKER s{shard_idx} ({run_mode}) COMPLETE in {summary['total_wall_sec']}s ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''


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


def write_csv(path: Path, ids: List[str], mp: Dict[str, str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["id", "program"])
        for pid in ids:
            if pid in mp:
                w.writerow([pid, mp[pid]])


def freeze_head_snapshot() -> Dict[str, str]:
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    head = load_csv_map(HEAD_CSV)
    missing = [pid for pid in ORDERED_IDS if pid not in head]
    if missing:
        raise RuntimeError(f"Missing pilot IDs in {HEAD_CSV}: {missing}")
    subset = {pid: head[pid] for pid in ORDERED_IDS}
    write_csv(HEAD_SNAPSHOT_CSV, ORDERED_IDS, subset)
    tot = sum(len(json.loads(subset[p])) for p in ORDERED_IDS)
    print(f"[SNAPSHOT] Froze 12 head programs -> {HEAD_SNAPSHOT_CSV} (total={tot} ops)", flush=True)
    return subset


def stage_cleanroom_dataset(version_notes: str) -> str:
    freeze_head_snapshot()
    if SNAP_DIR.exists():
        shutil.rmtree(SNAP_DIR)
    for sub in ("cpp/trunk_sa_v3", "cpp/triwalk_v9", "cpp/include", "cpp/scheduler"):
        (SNAP_DIR / sub).mkdir(parents=True, exist_ok=True)

    for p in sorted((WORKSPACE_ROOT / "cpp/trunk_sa_v3").iterdir()):
        if p.is_file() and (p.name == "Makefile" or p.suffix in (".hpp", ".cpp")):
            shutil.copy2(p, SNAP_DIR / "cpp/trunk_sa_v3" / p.name)

    for p in sorted((WORKSPACE_ROOT / "cpp/triwalk_v9").iterdir()):
        if p.is_file() and (p.name == "Makefile" or p.suffix in (".hpp", ".cpp")):
            shutil.copy2(p, SNAP_DIR / "cpp/triwalk_v9" / p.name)

    shutil.copy2(WORKSPACE_ROOT / "cpp/include/verifier.hpp", SNAP_DIR / "cpp/include/verifier.hpp")
    shutil.copy2(WORKSPACE_ROOT / "cpp/scheduler/reg_sched.hpp", SNAP_DIR / "cpp/scheduler/reg_sched.hpp")
    shutil.copy2(HEAD_SNAPSHOT_CSV, SNAP_DIR / "head_pilot12.csv")

    runner_p = SNAP_DIR / "tsa3_worker.py"
    runner_p.write_text(REMOTE_WORKER_SRC, encoding="utf-8")
    runner_p.chmod(0o755)

    username = get_username()
    dataset_ref = f"{username}/{DATASET_SLUG}"
    staged = build_staged_dataset(
        slug=DATASET_SLUG,
        title=DATASET_TITLE,
        username=username,
        includes=["cpp", "head_pilot12.csv", "tsa3_worker.py"],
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
        "build_timeout_sec": 360,
        "competition_slug": COMPETITION_SLUG,
        "dataset_ref": dataset_ref,
        "build_cmd": "true",
        "run_cmd": f"python3 /tmp/santa_work/tsa3_worker.py {{shard_spec}} {run_mode}",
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
        parts = []
        for kref in kernel_refs:
            st = api.kernels_status(kref)
            status_str = str(getattr(st, "status", st))
            fail_msg = getattr(st, "failureMessage", None) or getattr(st, "failure_message", None) or ""
            final_status[kref] = status_str
            parts.append(f"{kref.split('/')[-1]}={status_str}" + (f"({fail_msg})" if fail_msg else ""))
            if "COMPLETE" not in status_str and "ERROR" not in status_str and "CANCEL" not in status_str:
                pending.append(kref)
        print(f"[POLL {time.strftime('%H:%M:%S')}] " + " | ".join(parts), flush=True)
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


def verify_csv_locally(csv_path: Path) -> tuple[bool, str]:
    py = str(WORKSPACE_ROOT / ".venv/bin/python")
    cp = subprocess.run(
        [py, "-m", "src.verifier", "--puzzles", str(WORKSPACE_ROOT / "data/puzzles.csv"),
         "--allow-partial", "--submission", str(csv_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    out = (cp.stdout + "\n" + cp.stderr).strip()
    return (cp.returncode == 0), out


def merge_and_verify_full() -> int:
    arms = ["arm1_cold", "arm2_cold_tw9", "arm3_warm", "arm4_memetic_tw9"]
    head_map = load_csv_map(HEAD_SNAPSHOT_CSV)
    arm_maps: Dict[str, Dict[str, str]] = {a: {} for a in arms}

    for s in (0, 1):
        sdir = RUN_DIR / f"shard_{s}"
        for a in arms:
            arm_maps[a].update(load_csv_map(sdir / f"{a}_s{s}.csv"))

    for a in arms:
        if len(arm_maps[a]) == len(ORDERED_IDS):
            write_csv(RUN_DIR / f"{a}.csv", ORDERED_IDS, arm_maps[a])
        else:
            print(f"[WARN] Arm {a} has {len(arm_maps[a])}/{len(ORDERED_IDS)} puzzles", flush=True)

    best_all: Dict[str, str] = {}
    best_src: Dict[str, str] = {}
    winners: Dict[str, str] = {}

    for pid in ORDERED_IDS:
        hl = len(json.loads(head_map[pid]))
        bl = 10**9
        bp = head_map[pid]
        bs = "head"
        for a in arms:
            if pid in arm_maps[a]:
                l = len(json.loads(arm_maps[a][pid]))
                if l < bl:
                    bl = l
                    bp = arm_maps[a][pid]
                    bs = a
        best_all[pid] = bp
        best_src[pid] = bs
        if bl < hl:
            winners[pid] = bp

    write_csv(RUN_DIR / "best_all.csv", ORDERED_IDS, best_all)
    if winners:
        write_csv(RUN_DIR / "winners.csv", [p for p in ORDERED_IDS if p in winners], winners)

    print(f"\n{'id':12s} {'grp':4s} {'head':>4s} {'Arm1':>5s} {'Arm2':>5s} {'Arm3':>5s} {'Arm4':>5s} {'Best':>5s} {'dBest':>6s} src")
    tot = {"head": 0, "arm1_cold": 0, "arm2_cold_tw9": 0, "arm3_warm": 0, "arm4_memetic_tw9": 0, "best": 0}
    sub30 = dict(tot)
    sub40 = dict(tot)
    wins30 = 0
    wins40 = 0

    for pid in ORDERED_IDS:
        grp = "30b" if pid in IND_30B else "40b"
        hl = len(json.loads(head_map[pid]))
        l1 = len(json.loads(arm_maps["arm1_cold"][pid])) if pid in arm_maps["arm1_cold"] else -1
        l2 = len(json.loads(arm_maps["arm2_cold_tw9"][pid])) if pid in arm_maps["arm2_cold_tw9"] else -1
        l3 = len(json.loads(arm_maps["arm3_warm"][pid])) if pid in arm_maps["arm3_warm"] else -1
        l4 = len(json.loads(arm_maps["arm4_memetic_tw9"][pid])) if pid in arm_maps["arm4_memetic_tw9"] else -1
        lb = len(json.loads(best_all[pid]))
        d = lb - hl
        if d < 0:
            if grp == "30b":
                wins30 += 1
            else:
                wins40 += 1
        print(f"{pid:12s} {grp:4s} {hl:4d} {l1:5d} {l2:5d} {l3:5d} {l4:5d} {lb:5d} {d:+6d} {best_src[pid]}")
        for d_acc in (tot, sub30 if grp == "30b" else sub40):
            d_acc["head"] += hl
            if l1 >= 0: d_acc["arm1_cold"] += l1
            if l2 >= 0: d_acc["arm2_cold_tw9"] += l2
            if l3 >= 0: d_acc["arm3_warm"] += l3
            if l4 >= 0: d_acc["arm4_memetic_tw9"] += l4
            d_acc["best"] += lb

    print("-" * 76)
    for lbl, d_acc in [("30b (6)", sub30), ("40b (6)", sub40), ("ALL (12)", tot)]:
        print(
            f"{lbl:17s} {d_acc['head']:4d} {d_acc['arm1_cold']:5d} {d_acc['arm2_cold_tw9']:5d} "
            f"{d_acc['arm3_warm']:5d} {d_acc['arm4_memetic_tw9']:5d} {d_acc['best']:5d} "
            f"{d_acc['best'] - d_acc['head']:+6d}"
        )
    print(f"Strict wins: 30b={wins30}/6, 40b={wins40}/6 (total={wins30 + wins40}/12, winners={len(winners)})")

    to_verify = [RUN_DIR / f"{a}.csv" for a in arms] + [RUN_DIR / "best_all.csv"]
    if winners:
        to_verify.append(RUN_DIR / "winners.csv")
    all_ok = True
    for p in to_verify:
        if not p.is_file():
            all_ok = False
            continue
        ok, out = verify_csv_locally(p)
        first_lines = " | ".join(out.splitlines()[:4])
        print(f"[VERIFY] {p.name}: ok={ok} -> {first_lines}", flush=True)
        if not ok:
            all_ok = False
    return 0 if all_ok else 1


def main() -> int:
    ap = argparse.ArgumentParser(description="Wave 28 TrunkSA-v3 Pilot12 runner")
    ap.add_argument("cmd", choices=["smoke", "full", "pull"])
    ap.add_argument("--message", default="Wave 28 TrunkSA-v3 upper-scale midpoint-hub clean-room C++20")
    ap.add_argument("--no-wait", action="store_true")
    args = ap.parse_args()

    q_before = get_quota_summary()
    print(f"[QUOTA BEFORE] GPU used={q_before['resources']['GPU']['used_hours']}h / 30.0h", flush=True)

    if args.cmd == "smoke":
        ds_ref = stage_cleanroom_dataset(args.message + " (smoke)")
        rec = push_worker(0, WORKER_SLUGS[0], SMOKE_IDS, ds_ref, "smoke", time_budget_sec=900)
        (RUN_DIR / "smoke_launch.json").write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
        if args.no_wait:
            return 0
        st = poll_until_done([rec["kernel_ref"]], poll_interval=15)
        pull_kernel_output(rec["kernel_ref"], RUN_DIR / "smoke")
        q_after = get_quota_summary()
        print(f"[QUOTA AFTER] GPU used={q_after['resources']['GPU']['used_hours']}h / 30.0h", flush=True)
        return 0 if "COMPLETE" in st[rec["kernel_ref"]] else 1

    if args.cmd == "full":
        ds_ref = stage_cleanroom_dataset(args.message + " (full)")
        recs = []
        for s in (0, 1):
            recs.append(push_worker(s, WORKER_SLUGS[s], SHARD_IDS[s], ds_ref, "full", time_budget_sec=3600))
        (RUN_DIR / "full_launch.json").write_text(json.dumps(recs, indent=2) + "\n", encoding="utf-8")
        if args.no_wait:
            return 0
        krefs = [r["kernel_ref"] for r in recs]
        st = poll_until_done(krefs, poll_interval=25)
        for s, kref in enumerate(krefs):
            pull_kernel_output(kref, RUN_DIR / f"shard_{s}")
        q_after = get_quota_summary()
        print(f"[QUOTA AFTER] GPU used={q_after['resources']['GPU']['used_hours']}h / 30.0h", flush=True)
        if not all("COMPLETE" in st[k] for k in krefs):
            return 1
        return merge_and_verify_full()

    if args.cmd == "pull":
        username = get_username()
        for s in (0, 1):
            pull_kernel_output(f"{username}/{WORKER_SLUGS[s]}", RUN_DIR / f"shard_{s}")
        return merge_and_verify_full()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
