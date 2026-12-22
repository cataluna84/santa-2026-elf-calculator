#!/usr/bin/env python3
"""Wave 27 Track B (TASK-140): 0.000h-GPU Cold Beam + Trunk SA Sweep on Remaining 70 <=25b Puzzles.

Sweeps all 70 remaining 8..25b scored puzzles (head = 1,824 ops in
submissions/cleanroom_wave8_current.csv, excluding the 10 20b puzzles run in Wave 26)
across 2 parallel private Kaggle 4-CPU workers (35 puzzles/shard, 4 OpenMP threads/worker):
  - Arm 1 (b1_beam_sa Cold): a2_resid (15s) + a3_hcub (15s) Chokudai beam -> sa_trunk_slp cold (50s)
  - Arm 2 (b2_warm_sa Warm): sa_trunk_slp warm from 138,655 head (35s)
  - Arm 3 (c_triwalk_polish): 12s triwalk_v9 polish + memetic crossover on puzzles where
                              b1_beam_sa <= head + 2 or b2_warm_sa < head

Strict compliance:
  - ZERO local g++ compilation or C++ solver execution.
  - Private dataset: cataluna84/santa-2026-wave27-le25-sweep70 (server-verified).
  - Private 4-CPU workers ONLY: cataluna84/santa-2026-cpu-worker-03 & cpu-worker-04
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
from typing import Dict, List, Tuple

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

DATASET_SLUG = "santa-2026-wave27-le25-sweep70"
DATASET_TITLE = "Santa 2026 Wave27 Le25 Sweep70"
BATCH_ID = "wave27_le25_sweep70"

# STRICT WORKER OWNERSHIP: ONLY cpu-worker-03 and cpu-worker-04
WORKER_SLUGS = [
    "santa-2026-cpu-worker-03",
    "santa-2026-cpu-worker-04",
]

WAVE26_10_IDS = frozenset({
    "scored_0701", "scored_0635", "scored_0914", "scored_0584", "scored_0121",
    "scored_0005", "scored_0137", "scored_0877", "scored_0211", "scored_0021",
})

RUN_DIR = WORKSPACE_ROOT / "runs" / BATCH_ID
SNAP_DIR = WORKSPACE_ROOT / "kaggle_ops/staging" / f"{BATCH_ID}_snapshot"
GEN_DIR = DEFAULT_GENERATED_DIR / BATCH_ID
PUZZLES_CSV = WORKSPACE_ROOT / "data/puzzles.csv"
HEAD_CSV = WORKSPACE_ROOT / "submissions/cleanroom_wave8_current.csv"
HEAD_SNAPSHOT_CSV = RUN_DIR / "head_le25_70.csv"
META_JSON = RUN_DIR / "target_meta_70.json"


REMOTE_WORKER_SRC = r'''#!/usr/bin/env python3
"""Remote Kaggle 4-CPU worker for Wave 27 Track B (70 remaining <=25b puzzles)."""

from __future__ import annotations

import concurrent.futures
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


def write_csv_map(path: Path, ids: list[str], mp: dict[str, str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["id", "program"])
        for pid in ids:
            if pid in mp:
                w.writerow([pid, mp[pid]])


def prog_len(pjson: str) -> int:
    return len(json.loads(pjson))


def main() -> int:
    t_total = time.perf_counter()
    if len(sys.argv) < 2:
        print("Usage: sweep70_worker.py <shard_spec.json>", file=sys.stderr)
        return 2

    spec = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    shard_idx = int(spec["shard_index"])
    ids: list[str] = list(spec["puzzle_ids"])
    work_dir = Path(spec["work_dir"])
    out_dir = Path(spec["output_dir"])
    threads = int(spec.get("threads", 4))
    puzzles_csv = find_puzzles_csv(spec.get("puzzles_csv"))
    head_csv = work_dir / "head_le25_70.csv"
    out_dir.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = str(threads)

    lab_dir = work_dir / "cpp/lab_constructive"
    tw_dir = work_dir / "cpp/triwalk_v9"

    # =========================================================================
    # Stage 0: Strict -Werror parallel remote compilation
    # =========================================================================
    t_build0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        f_lab = ex.submit(run_cmd, ["make", "lab_constructive"], lab_dir, env, 300)
        f_tw = ex.submit(run_cmd, ["make", "triwalk_v9"], tw_dir, env, 300)
        rc_lab, _, dt_lab, out_lab, err_lab = f_lab.result()
        rc_tw, _, dt_tw, out_tw, err_tw = f_tw.result()
    dt_build = round(time.perf_counter() - t_build0, 2)

    build_log = (
        f"$ make lab_constructive\nrc={rc_lab} dt={dt_lab}s\n{out_lab}\n{err_lab}\n\n"
        f"$ make triwalk_v9\nrc={rc_tw} dt={dt_tw}s\n{out_tw}\n{err_tw}\n"
    )
    (out_dir / f"build_s{shard_idx}.log").write_text(build_log, encoding="utf-8")
    print(f"[Build s{shard_idx}] lab={rc_lab}({dt_lab}s) triwalk_v9={rc_tw}({dt_tw}s) wall={dt_build}s", flush=True)
    if rc_lab != 0:
        print(build_log[-5000:], flush=True)
        return 1
    tw_available = (rc_tw == 0)

    solver_bin = lab_dir / "lab_constructive"
    tw_bin = tw_dir / "triwalk_v9"
    ids_arg = ",".join(ids)
    timings: dict[str, float] = {"build": dt_build}
    base_seed = 270001 + shard_idx * 10000

    def run_lab_arm(tag: str, cli_arm: str, init_p: Path | None, sec_pz: int, seed_off: int) -> int:
        csv_p = out_dir / f"{tag}_s{shard_idx}.csv"
        json_p = out_dir / f"{tag}_s{shard_idx}_stats.json"
        cmd = [
            str(solver_bin),
            "--puzzles", str(puzzles_csv),
            "--ids", ids_arg,
            "--arm", cli_arm,
            "--seconds-per-puzzle", str(sec_pz),
            "--threads", str(threads),
            "--beam-width", "256",
            "--seed", str(base_seed + seed_off),
            "--out-csv", str(csv_p),
            "--out-json", str(json_p),
        ]
        if init_p is not None:
            cmd.extend(["--init", str(init_p)])
        timeout_s = max(400, int(sec_pz * len(ids) / max(1, threads) * 2.2) + 240)
        rc, to, dt, out, err = run_cmd(cmd, work_dir, env, timeout_s)
        (out_dir / f"{tag}_s{shard_idx}.log").write_text(
            f"$ {' '.join(cmd)}\nrc={rc} to={to} dt={dt}s\n{out}\n{err}\n", encoding="utf-8"
        )
        timings[tag] = dt
        print(f"[{tag} s{shard_idx}] rc={rc} to={to} dt={dt}s", flush=True)
        for line in out.strip().splitlines()[-8:]:
            print("  " + line, flush=True)
        if rc != 0 or to:
            print(err[-3000:], flush=True)
            return 1
        return 0

    # =========================================================================
    # Arm 1a & 1b: Cold Chokudai Beam (a2_resid 15s + a3_hcub 15s)
    # =========================================================================
    if run_lab_arm("a2_resid", "a2_resid", None, 15, 11) != 0:
        return 1
    if run_lab_arm("a3_hcub", "a3_hcub", None, 15, 29) != 0:
        return 1

    a2_map = load_csv_map(out_dir / f"a2_resid_s{shard_idx}.csv")
    a3_map = load_csv_map(out_dir / f"a3_hcub_s{shard_idx}.csv")
    a_best_map: dict[str, str] = {}
    for pid in ids:
        cands = []
        if pid in a2_map:
            cands.append((prog_len(a2_map[pid]), a2_map[pid]))
        if pid in a3_map:
            cands.append((prog_len(a3_map[pid]), a3_map[pid]))
        if cands:
            cands.sort(key=lambda x: x[0])
            a_best_map[pid] = cands[0][1]

    a_best_csv = work_dir / f"a_best_cold_s{shard_idx}.csv"
    write_csv_map(a_best_csv, ids, a_best_map)

    # =========================================================================
    # Arm 1c: Cold Whole-DAG Trunk SA seeded from best cold beam (50s/pz)
    # =========================================================================
    if run_lab_arm("b1_beam_sa", "b1_cold_sa", a_best_csv, 50, 101) != 0:
        return 1

    # =========================================================================
    # Arm 2: Warm Whole-DAG Trunk SA seeded from 138,655 head (35s/pz)
    # =========================================================================
    if run_lab_arm("b2_warm_sa", "b2_warm_sa", head_csv, 35, 211) != 0:
        return 1

    # =========================================================================
    # Arm 3: Quick 12s triwalk_v9 polish on cold basins within <= +2 ops of head
    #        (plus any warm SA winners), with full multi-basin memetic pool
    # =========================================================================
    head_map = load_csv_map(head_csv)
    b1_map = load_csv_map(out_dir / f"b1_beam_sa_s{shard_idx}.csv")
    b2_map = load_csv_map(out_dir / f"b2_warm_sa_s{shard_idx}.csv")

    polish_ids: list[str] = []
    polish_init: dict[str, str] = {}
    for pid in ids:
        h_len = prog_len(head_map[pid])
        b1_len = prog_len(b1_map[pid]) if pid in b1_map else 10**9
        b2_len = prog_len(b2_map[pid]) if pid in b2_map else 10**9
        if b1_len <= h_len + 2 or b2_len < h_len:
            polish_ids.append(pid)
            # Prefer the cold b1_beam_sa basin when within <= +2 of head so triwalk polishes
            # the brand-new cold basin (with head + b2 available in --pool-csvs for crossover)
            if b1_len <= h_len + 2 and b1_len <= b2_len + 2:
                polish_init[pid] = b1_map[pid]
            else:
                polish_init[pid] = b2_map[pid]

    if tw_available and polish_ids:
        polish_init_csv = work_dir / f"polish_init_s{shard_idx}.csv"
        write_csv_map(polish_init_csv, polish_ids, polish_init)
        tw_out_csv = out_dir / f"c_triwalk_polish_s{shard_idx}.csv"
        pool_csvs = ",".join([
            str(head_csv),
            str(out_dir / f"a2_resid_s{shard_idx}.csv"),
            str(out_dir / f"a3_hcub_s{shard_idx}.csv"),
            str(out_dir / f"b1_beam_sa_s{shard_idx}.csv"),
            str(out_dir / f"b2_warm_sa_s{shard_idx}.csv"),
        ])
        tw_cmd = [
            str(tw_bin),
            "--puzzles", str(puzzles_csv),
            "--ids", ",".join(polish_ids),
            "--init", str(polish_init_csv),
            "--pool-csvs", pool_csvs,
            "--seconds-per-puzzle", "12",
            "--threads", str(threads),
            "--seed", str(base_seed + 555),
            "--out-csv", str(tw_out_csv),
        ]
        tw_timeout = max(300, int(12 * len(polish_ids) / max(1, threads) * 2.5) + 180)
        rc_p, to_p, dt_p, out_p, err_p = run_cmd(tw_cmd, work_dir, env, tw_timeout)
        (out_dir / f"c_triwalk_polish_s{shard_idx}.log").write_text(
            f"$ {' '.join(tw_cmd)}\nrc={rc_p} to={to_p} dt={dt_p}s\n{out_p}\n{err_p}\n", encoding="utf-8"
        )
        timings["c_triwalk_polish"] = dt_p
        print(f"[c_triwalk_polish s{shard_idx}] n={len(polish_ids)}/{len(ids)} rc={rc_p} to={to_p} dt={dt_p}s", flush=True)
        for line in out_p.strip().splitlines()[-8:]:
            print("  " + line, flush=True)
    else:
        print(f"[c_triwalk_polish s{shard_idx}] skipped (tw_available={tw_available}, n={len(polish_ids)})", flush=True)

    summary = {
        "shard_index": shard_idx,
        "puzzle_count": len(ids),
        "puzzle_ids": ids,
        "polish_count": len(polish_ids),
        "polish_ids": polish_ids,
        "tw_available": tw_available,
        "timings_sec": timings,
        "total_wall_sec": round(time.perf_counter() - t_total, 2),
    }
    (out_dir / f"sweep70_s{shard_idx}_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(f"=== WORKER s{shard_idx} COMPLETE in {summary['total_wall_sec']}s ===", flush=True)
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


def discover_70_puzzles() -> Tuple[List[dict], List[List[str]], Dict[str, str]]:
    head = load_csv_map(HEAD_CSV)
    recs: List[dict] = []
    with PUZZLES_CSV.open("r", encoding="utf-8", newline="") as f:
        r = csv.DictReader(f)
        for row in r:
            pid = row["id"].strip()
            targets = json.loads(row["targets"])
            starts = json.loads(row["starting_values"])
            max_bits = max(int(t).bit_length() for t in targets)
            if 8 <= max_bits <= 25 and pid not in WAVE26_10_IDS:
                if pid not in head:
                    raise RuntimeError(f"Missing {pid} in {HEAD_CSV}")
                h_ops = len(json.loads(head[pid]))
                recs.append({
                    "id": pid,
                    "max_bits": max_bits,
                    "K": len(targets),
                    "n_start": len(starts),
                    "head_ops": h_ops,
                })

    if len(recs) != 70:
        raise RuntimeError(f"Expected 70 remaining 8..25b puzzles, found {len(recs)}")
    total_head = sum(r["head_ops"] for r in recs)
    if total_head != 1824:
        raise RuntimeError(f"Expected 1,824 head ops across 70 puzzles, found {total_head}")

    # Deterministic snake partition by (-head_ops, -max_bits, id) for balanced wall time
    sorted_recs = sorted(recs, key=lambda r: (-r["head_ops"], -r["max_bits"], r["id"]))
    shards: List[List[str]] = [[], []]
    for idx, rec in enumerate(sorted_recs):
        s = 0 if (idx % 4 in (0, 3)) else 1
        shards[s].append(rec["id"])

    assert len(shards[0]) == 35 and len(shards[1]) == 35
    subset = {r["id"]: head[r["id"]] for r in sorted_recs}
    return sorted_recs, shards, subset


def freeze_head_snapshot() -> Tuple[List[dict], List[List[str]], Dict[str, str]]:
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    recs, shards, subset = discover_70_puzzles()
    ordered_ids = [r["id"] for r in recs]
    write_csv(HEAD_SNAPSHOT_CSV, ordered_ids, subset)
    s0_ops = sum(len(json.loads(subset[p])) for p in shards[0])
    s1_ops = sum(len(json.loads(subset[p])) for p in shards[1])
    META_JSON.write_text(
        json.dumps({
            "count": len(recs),
            "total_head_ops": s0_ops + s1_ops,
            "shard_0_count": len(shards[0]),
            "shard_0_ops": s0_ops,
            "shard_1_count": len(shards[1]),
            "shard_1_ops": s1_ops,
            "shards": shards,
            "puzzles": recs,
        }, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        f"[SNAPSHOT] Froze 70 head programs -> {HEAD_SNAPSHOT_CSV} "
        f"(total={s0_ops + s1_ops} ops; s0={len(shards[0])} pz/{s0_ops} ops, s1={len(shards[1])} pz/{s1_ops} ops)",
        flush=True,
    )
    return recs, shards, subset


def stage_cleanroom_dataset(version_notes: str) -> Tuple[str, List[dict], List[List[str]]]:
    recs, shards, _ = freeze_head_snapshot()
    if SNAP_DIR.exists():
        shutil.rmtree(SNAP_DIR)
    for sub in ("cpp/lab_constructive", "cpp/triwalk_v9", "cpp/include", "cpp/scheduler"):
        (SNAP_DIR / sub).mkdir(parents=True, exist_ok=True)

    for sub in ("cpp/lab_constructive", "cpp/triwalk_v9"):
        for p in sorted((WORKSPACE_ROOT / sub).iterdir()):
            if p.is_file() and (p.name == "Makefile" or p.suffix in (".hpp", ".cpp")):
                shutil.copy2(p, SNAP_DIR / sub / p.name)

    shutil.copy2(WORKSPACE_ROOT / "cpp/include/verifier.hpp", SNAP_DIR / "cpp/include/verifier.hpp")
    shutil.copy2(WORKSPACE_ROOT / "cpp/scheduler/reg_sched.hpp", SNAP_DIR / "cpp/scheduler/reg_sched.hpp")
    shutil.copy2(HEAD_SNAPSHOT_CSV, SNAP_DIR / "head_le25_70.csv")

    runner_p = SNAP_DIR / "sweep70_worker.py"
    runner_p.write_text(REMOTE_WORKER_SRC, encoding="utf-8")
    runner_p.chmod(0o755)

    username = get_username()
    dataset_ref = f"{username}/{DATASET_SLUG}"
    staged = build_staged_dataset(
        slug=DATASET_SLUG,
        title=DATASET_TITLE,
        username=username,
        includes=["cpp", "head_le25_70.csv", "sweep70_worker.py"],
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
    return dataset_ref, recs, shards


def push_worker(
    shard_idx: int,
    slug_tail: str,
    ids: List[str],
    dataset_ref: str,
    time_budget_sec: int,
) -> dict:
    import kaggle
    api = kaggle.api
    username = get_username()
    kernel_ref = f"{username}/{slug_tail}"
    title = slugify_title_from_slug(slug_tail)
    wdir = GEN_DIR / f"worker_{shard_idx:02d}"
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
        "run_cmd": "python3 /tmp/santa_work/sweep70_worker.py {shard_spec}",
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
        f"[PUSHED] shard {shard_idx}: {kernel_ref} v{ver} "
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
        "pushed_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


def poll_until_done(kernel_refs: List[str], poll_interval: int = 25) -> Dict[str, str]:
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


def merge_and_verify() -> int:
    from src.verifier import load_puzzles, verify_program

    meta = json.loads(META_JSON.read_text(encoding="utf-8"))
    ordered_ids = [r["id"] for r in meta["puzzles"]]
    puzzles = load_puzzles(PUZZLES_CSV)
    head_map = load_csv_map(HEAD_SNAPSHOT_CSV)

    arms = ["a2_resid", "a3_hcub", "b1_beam_sa", "b2_warm_sa", "c_triwalk_polish"]
    arm_maps: Dict[str, Dict[str, str]] = {a: {} for a in arms}
    for s in (0, 1):
        sdir = RUN_DIR / f"shard_{s}"
        for a in arms:
            arm_maps[a].update(load_csv_map(sdir / f"{a}_s{s}.csv"))

    # Write per-arm merged CSVs
    for a in arms:
        if arm_maps[a]:
            a_ids = [pid for pid in ordered_ids if pid in arm_maps[a]]
            write_csv(RUN_DIR / f"{a}.csv", a_ids, arm_maps[a])

    # Verify every candidate program across every arm and pick best strictly-better solution
    head_vr = {pid: verify_program(puzzles[pid], json.loads(head_map[pid])) for pid in ordered_ids}
    for pid, vr in head_vr.items():
        if not vr.valid:
            raise RuntimeError(f"Head program invalid for {pid}: {vr.error}")

    # Priority order for ties: prefer pure cold (b1_beam_sa / a2_resid / a3_hcub) over warm over polish
    arm_priority = ["b1_beam_sa", "a2_resid", "a3_hcub", "b2_warm_sa", "c_triwalk_polish"]

    best_cold_map: Dict[str, str] = {}
    best_all_map: Dict[str, str] = {}
    winners_map: Dict[str, str] = {}
    per_puzzle_report: List[dict] = []

    invalid_cnt = 0
    for rec in meta["puzzles"]:
        pid = rec["id"]
        hvr = head_vr[pid]
        h_key = (hvr.length, hvr.peak_live_regs)

        arm_vrs: Dict[str, object] = {}
        for a in arm_priority:
            if pid in arm_maps[a]:
                vr = verify_program(puzzles[pid], json.loads(arm_maps[a][pid]))
                if vr.valid:
                    arm_vrs[a] = vr
                else:
                    invalid_cnt += 1
                    print(f"[INVALID] {a} {pid}: {vr.error}", flush=True)

        # Best pure cold
        bc_arm = None
        bc_key = (10**9, 10**9)
        for a in ("b1_beam_sa", "a2_resid", "a3_hcub"):
            if a in arm_vrs:
                vr = arm_vrs[a]
                k = (vr.length, vr.peak_live_regs)
                if k < bc_key:
                    bc_key = k
                    bc_arm = a
        if bc_arm is not None:
            best_cold_map[pid] = arm_maps[bc_arm][pid]

        # Best overall vs head (strict improvement: fewer ops, or equal ops and strictly lower peak_live_regs)
        best_arm = "head"
        best_key = h_key
        best_prog = head_map[pid]
        for a in arm_priority:
            if a in arm_vrs:
                vr = arm_vrs[a]
                k = (vr.length, vr.peak_live_regs)
                if k < best_key:
                    best_key = k
                    best_arm = a
                    best_prog = arm_maps[a][pid]

        best_all_map[pid] = best_prog
        is_strict_win = best_key < h_key
        if is_strict_win:
            winners_map[pid] = best_prog

        per_puzzle_report.append({
            "id": pid,
            "max_bits": rec["max_bits"],
            "K": rec["K"],
            "head_ops": hvr.length,
            "head_pk": hvr.peak_live_regs,
            "a2_ops": arm_vrs["a2_resid"].length if "a2_resid" in arm_vrs else None,
            "a3_ops": arm_vrs["a3_hcub"].length if "a3_hcub" in arm_vrs else None,
            "b1_ops": arm_vrs["b1_beam_sa"].length if "b1_beam_sa" in arm_vrs else None,
            "b1_pk": arm_vrs["b1_beam_sa"].peak_live_regs if "b1_beam_sa" in arm_vrs else None,
            "b2_ops": arm_vrs["b2_warm_sa"].length if "b2_warm_sa" in arm_vrs else None,
            "b2_pk": arm_vrs["b2_warm_sa"].peak_live_regs if "b2_warm_sa" in arm_vrs else None,
            "tw_ops": arm_vrs["c_triwalk_polish"].length if "c_triwalk_polish" in arm_vrs else None,
            "tw_pk": arm_vrs["c_triwalk_polish"].peak_live_regs if "c_triwalk_polish" in arm_vrs else None,
            "best_cold_arm": bc_arm,
            "best_cold_ops": bc_key[0] if bc_arm else None,
            "best_arm": best_arm,
            "best_ops": best_key[0],
            "best_pk": best_key[1],
            "delta_ops": best_key[0] - hvr.length,
            "delta_pk": best_key[1] - hvr.peak_live_regs,
            "strict_win": is_strict_win,
        })

    write_csv(RUN_DIR / "best_cold.csv", [p for p in ordered_ids if p in best_cold_map], best_cold_map)
    write_csv(RUN_DIR / "best_all.csv", ordered_ids, best_all_map)
    winner_ids = [r["id"] for r in per_puzzle_report if r["strict_win"]]
    write_csv(RUN_DIR / "winners_le25.csv", winner_ids, winners_map)

    head_tot = sum(r["head_ops"] for r in per_puzzle_report)
    best_tot = sum(r["best_ops"] for r in per_puzzle_report)
    b1_tot = sum(r["b1_ops"] for r in per_puzzle_report if r["b1_ops"] is not None)
    b2_tot = sum(r["b2_ops"] for r in per_puzzle_report if r["b2_ops"] is not None)
    ops_wins = [r for r in per_puzzle_report if r["delta_ops"] < 0]
    pk_only_wins = [r for r in per_puzzle_report if r["delta_ops"] == 0 and r["delta_pk"] < 0]

    summary = {
        "total_puzzles": len(per_puzzle_report),
        "invalid_candidates": invalid_cnt,
        "head_total_ops": head_tot,
        "best_total_ops": best_tot,
        "net_delta_ops": best_tot - head_tot,
        "b1_beam_sa_total_ops": b1_tot,
        "b2_warm_sa_total_ops": b2_tot,
        "ops_win_count": len(ops_wins),
        "pk_only_win_count": len(pk_only_wins),
        "total_strict_wins": len(winner_ids),
        "per_puzzle": per_puzzle_report,
    }
    (RUN_DIR / "merged_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print(
        f"\n=== MERGED 70 PUZZLES ===\n"
        f"head={head_tot} | b1_beam_sa={b1_tot} | b2_warm_sa={b2_tot} | best_all={best_tot} (delta={best_tot - head_tot:+d})\n"
        f"strict wins={len(winner_ids)} (ops_wins={len(ops_wins)}, pk_only_wins={len(pk_only_wins)}), invalid={invalid_cnt}\n",
        flush=True,
    )
    for r in ops_wins:
        print(
            f"  [OPS WIN] {r['id']} ({r['max_bits']}b K={r['K']:2d}): "
            f"{r['head_ops']} -> {r['best_ops']} ({r['delta_ops']:+d}) "
            f"pk {r['head_pk']}->{r['best_pk']} | b1={r['b1_ops']} b2={r['b2_ops']} tw={r['tw_ops']} | arm={r['best_arm']}",
            flush=True,
        )
    for r in pk_only_wins:
        print(
            f"  [PK  WIN] {r['id']} ({r['max_bits']}b K={r['K']:2d}): "
            f"ops={r['best_ops']} pk {r['head_pk']}->{r['best_pk']} ({r['delta_pk']:+d}) | arm={r['best_arm']}",
            flush=True,
        )
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Wave 27 Track B: 70-puzzle <=25b Cold Beam + Trunk SA Sweep")
    ap.add_argument("--launch", action="store_true", help="Stage private dataset & push cpu-worker-03 and cpu-worker-04")
    ap.add_argument("--wait", action="store_true", help="Poll until completion, pull outputs, merge & verify")
    ap.add_argument("--pull", action="store_true", help="Pull outputs from manifest & merge/verify")
    ap.add_argument("--poll-interval", type=int, default=25)
    args = ap.parse_args()

    quota_before = get_quota_summary()
    print(
        f"[QUOTA BEFORE] GPU used={quota_before['resources']['GPU']['used_hours']}h / "
        f"{quota_before['resources']['GPU']['total_hours']}h",
        flush=True,
    )

    if args.launch:
        ds, _, shards = stage_cleanroom_dataset(
            "Wave 27 Track B: 70 remaining 8..25b puzzles (lab_constructive cold beam + Trunk SA + triwalk_v9 polish)"
        )
        workers = []
        for s_idx, (slug_tail, ids) in enumerate(zip(WORKER_SLUGS, shards)):
            workers.append(push_worker(s_idx, slug_tail, ids, ds, 3600))
        manifest = {
            "batch_id": BATCH_ID,
            "dataset_ref": ds,
            "quota_before": quota_before,
            "workers": workers,
        }
        (RUN_DIR / "launch_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        if args.wait:
            refs = [w["kernel_ref"] for w in workers]
            st = poll_until_done(refs, poll_interval=args.poll_interval)
            print(f"[FINAL STATUS] {st}", flush=True)
            for w in workers:
                pull_kernel_output(w["kernel_ref"], RUN_DIR / f"shard_{w['shard_index']}")
            rc = merge_and_verify()
            quota_after = get_quota_summary()
            print(f"[QUOTA AFTER] GPU used={quota_after['resources']['GPU']['used_hours']}h", flush=True)
            return rc
        return 0

    if args.pull:
        manifest = json.loads((RUN_DIR / "launch_manifest.json").read_text(encoding="utf-8"))
        for w in manifest["workers"]:
            pull_kernel_output(w["kernel_ref"], RUN_DIR / f"shard_{w['shard_index']}")
        rc = merge_and_verify()
        quota_after = get_quota_summary()
        print(f"[QUOTA AFTER] GPU used={quota_after['resources']['GPU']['used_hours']}h", flush=True)
        return rc

    ap.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
