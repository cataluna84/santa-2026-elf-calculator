#!/usr/bin/env python3
"""Wave 26 Track A (TASK-137): 0h-GPU 20b-30b Constructive Breakthrough Lab.

Paradigms tested head-to-head on 16 20b-30b benchmark puzzles (head = 932 ops):
  - Paradigm A (`beam_whole_slp`, cold Chokudai/Beam search):
      * a1_cone:  H_cone (Backward-Anchored Multi-Target Cone Overlap)
      * a2_resid: H_resid (Multi-Target Quotient/Residual Energy)
      * a3_hcub:  H_hcub_cold (True Cold Hcub Admissible Lookahead)
  - Paradigm B (`sa_trunk_slp`, Whole-DAG Trunk-Mutating SA):
      * b1_cold_sa: Cold SA from fast greedy seed
      * b1_beam_sa: Cold SA from best Paradigm A cold beam seed
      * b2_warm_sa: Warm SA from 138,660 head

Strict compliance:
  - ZERO local g++ compilation or C++ solver execution.
  - Private dataset: cataluna84/santa-2026-wave26-lab-constructive (server-verified).
  - Private 4-CPU workers ONLY: cataluna84/santa-2026-cpu-worker-01 & cpu-worker-04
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

DATASET_SLUG = "santa-2026-wave26-lab-constructive"
DATASET_TITLE = "Santa 2026 Wave26 Lab Constructive"
BATCH_ID = "wave26_lab_constructive"

# STRICT WORKER OWNERSHIP: ONLY cpu-worker-01 and cpu-worker-04
WORKER_SLUGS = [
    "santa-2026-cpu-worker-01",
    "santa-2026-cpu-worker-04",
]

IND_20B = [
    "scored_0701", "scored_0635", "scored_0914", "scored_0584",
    "scored_0121", "scored_0005", "scored_0137", "scored_0877",
]
IND_30B = [
    "scored_0541", "scored_0252", "scored_0911", "scored_0378",
]
NONIND_CTRL = [
    "scored_0211", "scored_0021", "scored_0078", "scored_0758",
]
ORDERED_IDS: List[str] = IND_20B + IND_30B + NONIND_CTRL

SHARD_IDS: List[List[str]] = [
    # Shard 0 (cpu-worker-01): 4 ind20b + 2 ind30b + 2 non-ind
    ["scored_0701", "scored_0914", "scored_0121", "scored_0137",
     "scored_0541", "scored_0911", "scored_0211", "scored_0078"],
    # Shard 1 (cpu-worker-04): 4 ind20b + 2 ind30b + 2 non-ind
    ["scored_0635", "scored_0584", "scored_0005", "scored_0877",
     "scored_0252", "scored_0378", "scored_0021", "scored_0758"],
]

SMOKE_IDS: List[str] = ["scored_0701", "scored_0877", "scored_0541", "scored_0211"]

RUN_DIR = WORKSPACE_ROOT / "runs" / BATCH_ID
SNAP_DIR = WORKSPACE_ROOT / "kaggle_ops/staging" / f"{BATCH_ID}_snapshot"
GEN_DIR = DEFAULT_GENERATED_DIR / BATCH_ID
HEAD_CSV = WORKSPACE_ROOT / "submissions/cleanroom_wave8_current.csv"
HEAD_SNAPSHOT_CSV = RUN_DIR / "head_bench16.csv"

REMOTE_WORKER_SRC = r'''#!/usr/bin/env python3
"""Remote Kaggle 4-CPU worker for Wave 26 Track A Constructive Lab."""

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


def main() -> int:
    t_total = time.perf_counter()
    if len(sys.argv) < 3:
        print("Usage: lab_c_worker.py <shard_spec.json> <smoke|full>", file=sys.stderr)
        return 2

    spec = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    run_mode = sys.argv[2]
    shard_idx = int(spec["shard_index"])
    ids: list[str] = list(spec["puzzle_ids"])
    work_dir = Path(spec["work_dir"])
    out_dir = Path(spec["output_dir"])
    threads = int(spec.get("threads", 4))
    puzzles_csv = find_puzzles_csv(spec.get("puzzles_csv"))
    head_csv = work_dir / "head_bench16.csv"
    out_dir.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = str(threads)
    src_dir = work_dir / "cpp/lab_constructive"

    # =========================================================================
    # Stage 0: Strict -Werror build + ASan/UBSan unit tests
    # =========================================================================
    build_logs = []
    rc_prod, _, dt_prod, out_p, err_p = run_cmd(["make", "-j4", "all"], src_dir, env, 300)
    build_logs.append(f"$ make -j4 all\nrc={rc_prod} dt={dt_prod}s\n{out_p}\n{err_p}\n")

    rc_asan_b, _, dt_ab, out_ab, err_ab = run_cmd(["make", "test_lab_constructive_asan"], src_dir, env, 300)
    build_logs.append(f"$ make test_lab_constructive_asan\nrc={rc_asan_b} dt={dt_ab}s\n{out_ab}\n{err_ab}\n")
    (out_dir / f"build_s{shard_idx}.log").write_text("\n".join(build_logs), encoding="utf-8")
    print(f"[Build s{shard_idx}] prod={rc_prod}({dt_prod}s) asan_build={rc_asan_b}({dt_ab}s)", flush=True)
    if rc_prod != 0 or rc_asan_b != 0:
        print("\n".join(build_logs)[-6000:], flush=True)
        return 1

    rc_t, to_t, dt_t, out_t, err_t = run_cmd(["./test_lab_constructive_asan"], src_dir, env, 300)
    (out_dir / f"asan_test_s{shard_idx}.log").write_text(f"rc={rc_t} to={to_t} dt={dt_t}s\n{out_t}\n{err_t}\n", encoding="utf-8")
    print(f"[ASan/UBSan Unit Tests s{shard_idx}] rc={rc_t} to={to_t} dt={dt_t}s\n{out_t}", flush=True)
    if rc_t != 0 or to_t:
        print(err_t[-3000:], flush=True)
        return 1

    solver_bin = src_dir / "lab_constructive"
    ids_arg = ",".join(ids)
    timings: dict[str, float] = {"build": dt_prod + dt_ab, "asan_test": dt_t}

    if run_mode == "smoke":
        arm_specs = [
            ("a1_cone", "a1_cone", None, 10),
            ("a2_resid", "a2_resid", None, 10),
            ("a3_hcub", "a3_hcub", None, 10),
            ("b1_cold_sa", "b1_cold_sa", None, 15),
            ("b2_warm_sa", "b2_warm_sa", head_csv, 15),
        ]
    else:
        arm_specs = [
            ("a1_cone", "a1_cone", None, 60),
            ("a2_resid", "a2_resid", None, 60),
            ("a3_hcub", "a3_hcub", None, 60),
            ("b1_cold_sa", "b1_cold_sa", None, 100),
            # b1_beam_sa will be inserted dynamically right after Paradigm A finishes!
            ("b2_warm_sa", "b2_warm_sa", head_csv, 140),
        ]

    base_seed = 260001 + shard_idx * 1000
    a_best_map: dict[str, str] = {}

    def run_one_arm(tag: str, cli_arm: str, init_p: Path | None, sec_pz: int, seed_off: int) -> int:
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
        rc, to, dt, out, err = run_cmd(cmd, work_dir, env, max(300, sec_pz * len(ids) + 180))
        (out_dir / f"{tag}_s{shard_idx}.log").write_text(
            f"$ {' '.join(cmd)}\nrc={rc} to={to} dt={dt}s\n{out}\n{err}\n", encoding="utf-8"
        )
        timings[tag] = dt
        print(f"[{tag} s{shard_idx}] rc={rc} to={to} dt={dt}s\n{out}", flush=True)
        if rc != 0 or to:
            print(err[-3000:], flush=True)
            return 1
        return 0

    for idx_a, (tag, cli_arm, init_p, sec_pz) in enumerate(arm_specs):
        if run_one_arm(tag, cli_arm, init_p, sec_pz, idx_a * 37) != 0:
            return 1
        if tag in ("a1_cone", "a2_resid", "a3_hcub"):
            mp = load_csv_map(out_dir / f"{tag}_s{shard_idx}.csv")
            for pid, pj in mp.items():
                plen = len(json.loads(pj))
                if pid not in a_best_map or plen < len(json.loads(a_best_map[pid])):
                    a_best_map[pid] = pj

    # In full mode, also run b1_beam_sa (Cold Trunk SA seeded from best Paradigm A cold beam solution!)
    if run_mode == "full" and len(a_best_map) == len(ids):
        a_best_csv = work_dir / f"a_best_cold_s{shard_idx}.csv"
        write_csv_map(a_best_csv, ids, a_best_map)
        if run_one_arm("b1_beam_sa", "b1_cold_sa", a_best_csv, 100, 777) != 0:
            return 1

    summary = {
        "mode": run_mode,
        "shard_index": shard_idx,
        "puzzle_ids": ids,
        "timings_sec": timings,
        "total_wall_sec": round(time.perf_counter() - t_total, 2),
    }
    (out_dir / f"lab_c_{run_mode}_s{shard_idx}_summary.json").write_text(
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
        raise RuntimeError(f"Missing benchmark IDs in {HEAD_CSV}: {missing}")
    subset = {pid: head[pid] for pid in ORDERED_IDS}
    write_csv(HEAD_SNAPSHOT_CSV, ORDERED_IDS, subset)
    tot = sum(len(json.loads(subset[p])) for p in ORDERED_IDS)
    print(f"[SNAPSHOT] Froze 16 head programs -> {HEAD_SNAPSHOT_CSV} (total={tot} ops)", flush=True)
    return subset


def stage_cleanroom_dataset(version_notes: str) -> str:
    freeze_head_snapshot()
    if SNAP_DIR.exists():
        shutil.rmtree(SNAP_DIR)
    for sub in ("cpp/lab_constructive", "cpp/include", "cpp/scheduler"):
        (SNAP_DIR / sub).mkdir(parents=True, exist_ok=True)

    for p in sorted((WORKSPACE_ROOT / "cpp/lab_constructive").iterdir()):
        if p.is_file() and (p.name == "Makefile" or p.suffix in (".hpp", ".cpp")):
            shutil.copy2(p, SNAP_DIR / "cpp/lab_constructive" / p.name)

    shutil.copy2(WORKSPACE_ROOT / "cpp/include/verifier.hpp", SNAP_DIR / "cpp/include/verifier.hpp")
    shutil.copy2(WORKSPACE_ROOT / "cpp/scheduler/reg_sched.hpp", SNAP_DIR / "cpp/scheduler/reg_sched.hpp")
    shutil.copy2(HEAD_SNAPSHOT_CSV, SNAP_DIR / "head_bench16.csv")

    runner_p = SNAP_DIR / "lab_c_worker.py"
    runner_p.write_text(REMOTE_WORKER_SRC, encoding="utf-8")
    runner_p.chmod(0o755)

    username = get_username()
    dataset_ref = f"{username}/{DATASET_SLUG}"
    staged = build_staged_dataset(
        slug=DATASET_SLUG,
        title=DATASET_TITLE,
        username=username,
        includes=["cpp", "head_bench16.csv", "lab_c_worker.py"],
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
        "run_cmd": f"python3 /tmp/santa_work/lab_c_worker.py {{shard_spec}} {run_mode}",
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


def merge_full_outputs() -> int:
    arms = ["a1_cone", "a2_resid", "a3_hcub", "b1_cold_sa", "b1_beam_sa", "b2_warm_sa"]
    head_map = load_csv_map(HEAD_SNAPSHOT_CSV)
    arm_maps: Dict[str, Dict[str, str]] = {a: {} for a in arms}
    arm_stats: Dict[str, Dict[str, dict]] = {a: {} for a in arms}

    for s in (0, 1):
        sdir = RUN_DIR / f"shard_{s}"
        for a in arms:
            arm_maps[a].update(load_csv_map(sdir / f"{a}_s{s}.csv"))
            jp = sdir / f"{a}_s{s}_stats.json"
            if jp.is_file():
                for rec in json.loads(jp.read_text(encoding="utf-8")).get("results", []):
                    arm_stats[a][rec["id"]] = rec

    for a in arms:
        if len(arm_maps[a]) == len(ORDERED_IDS):
            write_csv(RUN_DIR / f"{a}.csv", ORDERED_IDS, arm_maps[a])
        else:
            print(f"[WARN] Arm {a} has {len(arm_maps[a])}/{len(ORDERED_IDS)} puzzles", flush=True)

    # Best cold (across a1, a2, a3, b1_cold_sa, b1_beam_sa) and best overall (incl b2_warm_sa)
    cold_arms = ["a1_cone", "a2_resid", "a3_hcub", "b1_cold_sa", "b1_beam_sa"]
    best_cold: Dict[str, str] = {}
    best_all: Dict[str, str] = {}
    best_cold_src: Dict[str, str] = {}
    best_all_src: Dict[str, str] = {}

    for pid in ORDERED_IDS:
        bc_len = 10**9
        for a in cold_arms:
            if pid in arm_maps[a]:
                l = len(json.loads(arm_maps[a][pid]))
                if l < bc_len:
                    bc_len = l
                    best_cold[pid] = arm_maps[a][pid]
                    best_cold_src[pid] = a
        ba_len = bc_len
        best_all[pid] = best_cold.get(pid, head_map[pid])
        best_all_src[pid] = best_cold_src.get(pid, "head")
        if pid in arm_maps["b2_warm_sa"]:
            l = len(json.loads(arm_maps["b2_warm_sa"][pid]))
            if l < ba_len:
                ba_len = l
                best_all[pid] = arm_maps["b2_warm_sa"][pid]
                best_all_src[pid] = "b2_warm_sa"

    write_csv(RUN_DIR / "best_cold.csv", ORDERED_IDS, best_cold)
    write_csv(RUN_DIR / "best_lab_constructive.csv", ORDERED_IDS, best_all)

    # Print quick summary table
    print(f"\n{'id':12s} {'head':>4s} {'A1cn':>4s} {'A2rs':>4s} {'A3hc':>4s} {'B1cl':>4s} {'B1bm':>4s} {'B2wm':>4s} {'BstC':>4s} {'BstA':>4s} {'dAll':>5s} src")
    totals = {k: 0 for k in ["head", *arms, "best_cold", "best_all"]}
    for pid in ORDERED_IDS:
        hl = len(json.loads(head_map[pid]))
        totals["head"] += hl
        row_lens = {}
        for a in arms:
            l = len(json.loads(arm_maps[a][pid])) if pid in arm_maps[a] else -1
            row_lens[a] = l
            if l >= 0:
                totals[a] += l
        bcl = len(json.loads(best_cold[pid])) if pid in best_cold else -1
        bal = len(json.loads(best_all[pid])) if pid in best_all else -1
        if bcl >= 0:
            totals["best_cold"] += bcl
        if bal >= 0:
            totals["best_all"] += bal
        print(
            f"{pid:12s} {hl:4d} {row_lens['a1_cone']:4d} {row_lens['a2_resid']:4d} "
            f"{row_lens['a3_hcub']:4d} {row_lens['b1_cold_sa']:4d} {row_lens['b1_beam_sa']:4d} "
            f"{row_lens['b2_warm_sa']:4d} {bcl:4d} {bal:4d} {bal - hl:+5d} {best_all_src[pid]}"
        )
    print(
        f"{'TOTAL':12s} {totals['head']:4d} {totals['a1_cone']:4d} {totals['a2_resid']:4d} "
        f"{totals['a3_hcub']:4d} {totals['b1_cold_sa']:4d} {totals['b1_beam_sa']:4d} "
        f"{totals['b2_warm_sa']:4d} {totals['best_cold']:4d} {totals['best_all']:4d} "
        f"{totals['best_all'] - totals['head']:+5d}"
    )
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Wave 26 Track A Constructive Lab Kaggle CPU Runner")
    ap.add_argument("--stage0-smoke", action="store_true", help="Compile -Werror + ASan tests + 4-puzzle quick smoke on cpu-worker-01")
    ap.add_argument("--launch-full", action="store_true", help="Stage & launch full 16-puzzle benchmark on cpu-worker-01 & cpu-worker-04")
    ap.add_argument("--wait", action="store_true", help="Poll until completion and pull outputs")
    ap.add_argument("--pull", action="store_true", help="Pull outputs & merge CSVs")
    ap.add_argument("--poll-interval", type=int, default=20)
    args = ap.parse_args()

    quota_before = get_quota_summary()
    print(f"[QUOTA BEFORE] GPU used={quota_before['resources']['GPU']['used_hours']}h / {quota_before['resources']['GPU']['total_hours']}h", flush=True)

    if args.stage0_smoke:
        ds = stage_cleanroom_dataset("Wave 26 Track A Stage 0: -Werror + ASan/UBSan + 4-puzzle smoke")
        w0 = push_worker(0, WORKER_SLUGS[0], SMOKE_IDS, ds, "smoke", 900)
        if args.wait:
            st = poll_until_done([w0["kernel_ref"]], poll_interval=15)
            pull_kernel_output(w0["kernel_ref"], RUN_DIR / "stage0_smoke")
            print(f"[STAGE 0 STATUS] {st}", flush=True)
            quota_after = get_quota_summary()
            print(f"[QUOTA AFTER] GPU used={quota_after['resources']['GPU']['used_hours']}h", flush=True)
        return 0

    if args.launch_full:
        ds = stage_cleanroom_dataset("Wave 26 Track A Full 16-puzzle 20b-30b Constructive Beam + Trunk SA Benchmark")
        workers = []
        for s_idx, (slug_tail, ids) in enumerate(zip(WORKER_SLUGS, SHARD_IDS)):
            workers.append(push_worker(s_idx, slug_tail, ids, ds, "full", 3600))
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
            print(f"[FULL STATUS] {st}", flush=True)
            for w in workers:
                pull_kernel_output(w["kernel_ref"], RUN_DIR / f"shard_{w['shard_index']}")
            rc = merge_full_outputs()
            quota_after = get_quota_summary()
            print(f"[QUOTA AFTER] GPU used={quota_after['resources']['GPU']['used_hours']}h", flush=True)
            return rc
        return 0

    if args.pull:
        manifest = json.loads((RUN_DIR / "launch_manifest.json").read_text(encoding="utf-8"))
        for w in manifest["workers"]:
            pull_kernel_output(w["kernel_ref"], RUN_DIR / f"shard_{w['shard_index']}")
        return merge_full_outputs()

    ap.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
