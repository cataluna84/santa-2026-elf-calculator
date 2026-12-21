#!/usr/bin/env python3
"""TASK-131: Wave 22 Track B — Final Zero-GPU Harvest Across Remaining Cold Basins
and Near-Misses Using ALL 5 Idle Private Kaggle CPU Workers.

Cohorts:
  - Cohort 1: All 122 untested Cold-TW near-misses (cold80_gap in {+1,+2,+3,+4})
              from saved 80s Stage B Cold-TW DAGs @ 240s unmodified Triwalk v9 (4 threads).
  - Cohort 2: All 41 still-dropping / newly-flipped Cold-TW basins (20 Part 1a winners
              that dropped + 21 Part 1b newly flipped wins) from TASK-129 240s DAGs
              @ 360s unmodified Triwalk v9 (4 threads).
  - Cohort 3: All 51 remaining untested `shared` Warm-Hub-Inject candidates
              @ 80s unmodified Triwalk v9 (4 threads).

Strictly enforces:
  - ZERO local C++ compilation or solver compute.
  - ALL 5 private Kaggle CPU workers:
      cataluna84/santa-2026-cpu-worker-01
      cataluna84/santa-2026-cpu-worker-02
      cataluna84/santa-2026-cpu-worker-03
      cataluna84/santa-2026-cpu-worker-04
      cataluna84/santa-2026-cpsat-w20-360-s00
  - Private dataset cataluna84/santa-2026-struct-inv-dev (is_private=True, server-verified).
  - 0.000h GPU quota (enable_gpu=False, enable_tpu=False, enable_internet=False).
  - Does NOT mutate store/, submissions/, or cpp/triwalk_v9/.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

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
BATCH_ID = "wave22_struct_inv_final_harvest"

WORKER_SLUGS = [
    "santa-2026-cpu-worker-01",
    "santa-2026-cpu-worker-02",
    "santa-2026-cpu-worker-03",
    "santa-2026-cpu-worker-04",
    "santa-2026-cpsat-w20-360-s00",
]

RUN_DIR = WORKSPACE_ROOT / "runs/wave22_struct_inv_final_harvest"
SNAP_DIR = WORKSPACE_ROOT / "kaggle_ops/staging/wave22_struct_inv_final_harvest_snapshot"
GEN_DIR = DEFAULT_GENERATED_DIR / BATCH_ID
META_JSON = WORKSPACE_ROOT / "benchmarks/scored_metadata.json"

TASK128_DIR = WORKSPACE_ROOT / "runs/wave22_struct_inv_shared_mult_sweep"
TASK129_DIR = WORKSPACE_ROOT / "runs/wave22_struct_inv_deep_mixed"

INIT_SNAPSHOT_742_CSV = TASK129_DIR / "init_snapshot_742.csv"
TASK129_BEST_CSV = TASK129_DIR / "track_b_wave22_all_best.csv"
TASK128_STAGE_A_WARM_CSV = TASK128_DIR / "stage_a_warm_all.csv"
TASK128_STAGE_A_JSON = TASK128_DIR / "stage_a_screen.json"
TASK128_ANALYSIS_JSON = TASK128_DIR / "sweep_analysis.json"
TASK129_ANALYSIS_JSON = TASK129_DIR / "deep_mixed_analysis.json"
TASK129_MANIFEST_JSON = TASK129_DIR / "polish_manifest.json"

HARVEST_WORKER_SRC = r'''#!/usr/bin/env python3
"""Remote Kaggle 4-core CPU worker for TASK-131 (Final Zero-GPU Track B Harvest)."""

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
    if len(sys.argv) < 2:
        print("Usage: harvest_worker.py <shard_spec.json>", file=sys.stderr)
        return 2

    spec = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    shard_idx = int(spec["shard_index"])
    work_dir = Path(spec["work_dir"])
    output_dir = Path(spec["output_dir"])
    threads = int(spec.get("threads", 4))
    puzzles_csv = find_puzzles_csv(spec.get("puzzles_csv"))
    output_dir.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = str(threads)

    manifest = json.loads((work_dir / "harvest_manifest.json").read_text(encoding="utf-8"))
    sh = manifest["shards"][shard_idx]
    c1_ids = list(sh["cohort1_ids"])
    c2_ids = list(sh["cohort2_ids"])
    c3_ids = list(sh["cohort3_ids"])
    sec_c1 = float(manifest["sec_c1"])
    sec_c2 = float(manifest["sec_c2"])
    sec_c3 = float(manifest["sec_c3"])

    tw_dir = work_dir / "cpp/triwalk_v9"
    tw_bin = work_dir / "triwalk_v9"
    tw_cmd = [
        "g++", "-O3", "-std=c++20", "-march=native", "-fopenmp",
        "-Wall", "-Wextra", "-Wpedantic", "-Werror",
        "-o", str(tw_bin), "triwalk_cli.cpp",
    ]
    b_rc, _, b_dt, b_out, b_err = run_cmd(tw_cmd, tw_dir, env, 300)
    (output_dir / f"build_harvest_s{shard_idx}.log").write_text(
        f"$ {' '.join(tw_cmd)}\nrc={b_rc} dt={b_dt}s\n{b_out}\n{b_err}\n", encoding="utf-8"
    )
    print(f"[Harvest Build triwalk_v9 s{shard_idx}] rc={b_rc} dt={b_dt}s", flush=True)
    if b_rc != 0:
        print(b_err[-4000:], flush=True)
        raise RuntimeError(f"triwalk_v9 build failed: rc={b_rc}")

    # Fresh deterministic RNG seeds distinct from TASK-128 (22228+) and TASK-129 (33129+)
    seed_base = 44131 + shard_idx * 1000
    timings = {"build_dt": b_dt}

    def run_tw_arm(arm_name: str, ids: list[str], seed_csv: Path, sec_per_job: float, seed_val: int) -> None:
        if not ids:
            timings[f"{arm_name}_dt"] = 0.0
            return
        id_file = work_dir / f"harvest_{arm_name}_ids_s{shard_idx}.txt"
        id_file.write_text("\n".join(ids) + "\n", encoding="utf-8")
        out_csv = output_dir / f"harvest_{arm_name}_s{shard_idx}.csv"
        out_tw_dir = output_dir / f"harvest_{arm_name}_s{shard_idx}_tw"
        est_sec = int(max(900, (len(ids) / max(1, threads) + 4) * sec_per_job * 1.5))
        cmd = [
            str(tw_bin),
            "--puzzles", str(puzzles_csv),
            "--init", str(seed_csv),
            "--ids", str(id_file),
            "--seconds-per-puzzle", str(sec_per_job),
            "--threads", str(threads),
            "--seed", str(seed_val),
            "--out-csv", str(out_csv),
            "--out-dir", str(out_tw_dir),
        ]
        rc, to, dt, out, err = run_cmd(cmd, work_dir, env, est_sec)
        (output_dir / f"harvest_{arm_name}_s{shard_idx}.log").write_text(
            f"$ {' '.join(cmd)}\nrc={rc} to={to} dt={dt}s\n{out}\n{err}\n", encoding="utf-8"
        )
        print(f"[Harvest {arm_name} s{shard_idx}] n={len(ids)} @{sec_per_job}s rc={rc} to={to} dt={dt}s", flush=True)
        print(out[-2000:], flush=True)
        if rc != 0 or to:
            print(err[-3000:], flush=True)
            raise RuntimeError(f"Harvest {arm_name} failed: rc={rc} to={to}")
        timings[f"{arm_name}_dt"] = dt

    run_tw_arm("c1_nearmiss240", c1_ids, work_dir / "cohort1_cold80_seeds.csv", sec_c1, seed_base)
    run_tw_arm("c2_deep360", c2_ids, work_dir / "cohort2_cold240_seeds.csv", sec_c2, seed_base + 300)
    run_tw_arm("c3_shared80", c3_ids, work_dir / "cohort3_shared_warm_seeds.csv", sec_c3, seed_base + 600)

    summary = {
        "stage": "final_harvest",
        "shard_index": shard_idx,
        "n_c1": len(c1_ids),
        "n_c2": len(c2_ids),
        "n_c3": len(c3_ids),
        "sec_c1": sec_c1,
        "sec_c2": sec_c2,
        "sec_c3": sec_c3,
        **timings,
        "total_wall_sec": round(time.perf_counter() - t_total, 2),
    }
    (output_dir / f"harvest_s{shard_idx}_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(f"[DONE Harvest s{shard_idx}] wall={summary['total_wall_sec']}s", flush=True)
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


def load_cohort_742() -> Tuple[List[str], Dict[str, str], Dict[str, dict]]:
    meta = json.loads(META_JSON.read_text(encoding="utf-8"))["puzzles"]
    shared_ids = sorted(pid for pid, v in meta.items() if v.get("predicted_family") == "shared")
    mult_ids = sorted(pid for pid, v in meta.items() if v.get("predicted_family") == "multiplicative")
    mixed_ids = sorted(pid for pid, v in meta.items() if v.get("predicted_family") == "mixed")
    assert len(shared_ids) == 281 and len(mult_ids) == 229 and len(mixed_ids) == 232
    ordered = shared_ids + mult_ids + mixed_ids
    fam_map = {pid: "shared" for pid in shared_ids}
    fam_map.update({pid: "multiplicative" for pid in mult_ids})
    fam_map.update({pid: "mixed" for pid in mixed_ids})
    return ordered, fam_map, meta


def replay_internal_nodes(pz: Any, prog: list) -> set[int]:
    regs = list(pz.starting_values) + [0] * (pz.registers - len(pz.starting_values))
    vals = set(pz.starting_values)
    for op, i, j, d in prog:
        a, b = regs[i], regs[j]
        v = a + b if op == "+" else a - b if op == "-" else a * b if op == "*" else a // b
        regs[d] = v
        vals.add(v)
    return vals - set(pz.targets) - set(pz.starting_values)


def build_harvest_manifest(sec_c1: float = 240.0, sec_c2: float = 360.0, sec_c3: float = 80.0) -> dict:
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    an128 = json.loads(TASK128_ANALYSIS_JSON.read_text(encoding="utf-8"))
    sc128 = json.loads(TASK128_STAGE_A_JSON.read_text(encoding="utf-8"))
    an129 = json.loads(TASK129_ANALYSIS_JSON.read_text(encoding="utf-8"))
    mf129 = json.loads(TASK129_MANIFEST_JSON.read_text(encoding="utf-8"))

    # Load saved seed DAGs
    cold80_map: Dict[str, str] = {}
    for s in range(3):
        cold80_map.update(load_csv_map(TASK128_DIR / f"stage_b/shard_{s}/stage_b_cold_s{s}.csv"))

    cold240_map: Dict[str, str] = {}
    for s in range(3):
        cold240_map.update(load_csv_map(TASK129_DIR / f"polish/shard_{s}/polish_part1_cold240_s{s}.csv"))

    shared_warm_map = load_csv_map(TASK128_STAGE_A_WARM_CSV)

    # Cohort 1: ALL 122 untested Cold-TW near-misses (cold80_gap in {+1,+2,+3,+4})
    tested_p1_129 = {r["id"] for r in mf129["part1_records"]}
    c1_recs = []
    for r in an128["rows"]:
        if r["stage_b_cold_ops"] is None:
            continue
        gap = r["stage_b_cold_ops"] - r["init_ops"]
        if 0 <= gap <= 4 and r["id"] not in tested_p1_129:
            c1_recs.append({
                "id": r["id"],
                "family": r["family"],
                "init_ops": r["init_ops"],
                "cold80_ops": r["stage_b_cold_ops"],
                "cold80_gap": gap,
            })
    c1_recs.sort(key=lambda x: (x["cold80_gap"], x["id"]))
    assert len(c1_recs) == 122, f"Expected 122 Cohort 1 puzzles, got {len(c1_recs)}"
    c1_ids = [r["id"] for r in c1_recs]

    # Cohort 2: ALL 41 still-dropping / newly-flipped Cold-TW basins from TASK-129
    c2_recs = []
    for r in an129["rows"]:
        if r["inc_delta_vs_128"] < 0 and r["best_src"] == "part1_cold240":
            c2_recs.append({
                "id": r["id"],
                "family": r["family"],
                "init_ops": r["init_ops"],
                "cold240_ops": r["part1_cold240_ops"],
                "p1_bucket": r["p1_bucket"],
            })
    c2_recs.sort(key=lambda x: (x["p1_bucket"], x["id"]))
    assert len(c2_recs) == 41, f"Expected 41 Cohort 2 puzzles, got {len(c2_recs)}"
    c2_ids = [r["id"] for r in c2_recs]

    # Cohort 3: ALL 51 remaining untested `shared` Warm-Hub-Inject candidates
    tested_warm_128 = {r["id"] for r in an128["rows"] if r["stage_b_warm_ops"] is not None}
    tested_warm_129 = set(mf129["part2_shared_ids"])
    c3_recs = [
        {
            "id": r["id"],
            "init_ops": r["init_ops"],
            "warm_pre_ops": r["warm_pre_ops"],
            "warm_gap": r["warm_gap"],
            "warm_injected_hubs": r["warm_injected_hubs"],
        }
        for r in sc128["rows"]
        if r["family"] == "shared"
        and r["init_ops"] >= 40
        and r.get("warm_distinct")
        and r["warm_gap"] <= 6
        and r["id"] not in tested_warm_128
        and r["id"] not in tested_warm_129
    ]
    c3_recs.sort(key=lambda x: (-x["warm_injected_hubs"], x["warm_gap"], x["id"]))
    assert len(c3_recs) == 51, f"Expected 51 Cohort 3 puzzles, got {len(c3_recs)}"
    c3_ids = [r["id"] for r in c3_recs]

    # Write exact seed CSVs
    write_csv(RUN_DIR / "cohort1_cold80_seeds.csv", c1_ids, cold80_map)
    write_csv(RUN_DIR / "cohort2_cold240_seeds.csv", c2_ids, cold240_map)
    write_csv(RUN_DIR / "cohort3_shared_warm_seeds.csv", c3_ids, shared_warm_map)

    # Optimal wave-aligned 5-worker sharding (minimizing makespan on 4 threads/worker):
    #   C1 counts: [24, 25, 25, 24, 24] = 122  -> waves [6, 7, 7, 6, 6] * 4.0m = [24, 28, 28, 24, 24]m
    #   C2 counts: [ 9,  8,  8,  8,  8] =  41  -> waves [3, 2, 2, 2, 2] * 6.0m = [18, 12, 12, 12, 12]m
    #   C3 counts: [ 4, 12, 12, 12, 11] =  51  -> waves [1, 3, 3, 3, 3] * 1.33m= [1.3, 4, 4, 4, 4]m
    #   Total compute wall per worker: [43.3, 44.0, 44.0, 40.0, 40.0]m (+ ~1.3m g++ build)
    c1_quotas = [24, 25, 25, 24, 24]
    c2_quotas = [9, 8, 8, 8, 8]
    c3_quotas = [4, 12, 12, 12, 11]

    def split_by_quotas(ids: List[str], quotas: List[int]) -> List[List[str]]:
        out: List[List[str]] = [[] for _ in quotas]
        # Interleave round-robin while respecting per-shard quota so difficulties stay balanced
        rem = list(quotas)
        idx = 0
        for pid in ids:
            while rem[idx] == 0:
                idx = (idx + 1) % len(quotas)
            out[idx].append(pid)
            rem[idx] -= 1
            idx = (idx + 1) % len(quotas)
        return out

    c1_shards = split_by_quotas(c1_ids, c1_quotas)
    c2_shards = split_by_quotas(c2_ids, c2_quotas)
    c3_shards = split_by_quotas(c3_ids, c3_quotas)

    shards = []
    est_mins = []
    for i in range(5):
        w1 = math.ceil(len(c1_shards[i]) / 4) * sec_c1 if c1_shards[i] else 0.0
        w2 = math.ceil(len(c2_shards[i]) / 4) * sec_c2 if c2_shards[i] else 0.0
        w3 = math.ceil(len(c3_shards[i]) / 4) * sec_c3 if c3_shards[i] else 0.0
        est = round((w1 + w2 + w3 + 80.0) / 60.0, 2)
        est_mins.append(est)
        shards.append({
            "shard_index": i,
            "worker_slug": WORKER_SLUGS[i],
            "cohort1_ids": c1_shards[i],
            "cohort2_ids": c2_shards[i],
            "cohort3_ids": c3_shards[i],
            "est_wall_min": est,
        })

    manifest = {
        "batch_id": BATCH_ID,
        "sec_c1": sec_c1,
        "sec_c2": sec_c2,
        "sec_c3": sec_c3,
        "n_c1": len(c1_ids),
        "n_c2": len(c2_ids),
        "n_c3": len(c3_ids),
        "est_wall_min_per_worker": est_mins,
        "c1_records": c1_recs,
        "c2_records": c2_recs,
        "c3_records": c3_recs,
        "shards": shards,
    }
    (RUN_DIR / "harvest_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(
        f"[HARVEST MANIFEST] C1={len(c1_ids)} @{sec_c1}s | C2={len(c2_ids)} @{sec_c2}s | "
        f"C3={len(c3_ids)} @{sec_c3}s | est_wall_min={est_mins}",
        flush=True,
    )
    return manifest


def stage_dataset(version_notes: str) -> str:
    if SNAP_DIR.exists():
        shutil.rmtree(SNAP_DIR)
    for sub in ("cpp/triwalk_v9", "cpp/include", "cpp/scheduler"):
        (SNAP_DIR / sub).mkdir(parents=True, exist_ok=True)

    for p in sorted((WORKSPACE_ROOT / "cpp/triwalk_v9").iterdir()):
        if p.is_file() and (p.name == "Makefile" or p.suffix in (".hpp", ".cpp")):
            shutil.copy2(p, SNAP_DIR / "cpp/triwalk_v9" / p.name)

    shutil.copy2(WORKSPACE_ROOT / "cpp/include/verifier.hpp", SNAP_DIR / "cpp/include/verifier.hpp")
    shutil.copy2(WORKSPACE_ROOT / "cpp/scheduler/reg_sched.hpp", SNAP_DIR / "cpp/scheduler/reg_sched.hpp")

    extra = [
        "harvest_manifest.json",
        "cohort1_cold80_seeds.csv",
        "cohort2_cold240_seeds.csv",
        "cohort3_shared_warm_seeds.csv",
    ]
    for name in extra:
        shutil.copy2(RUN_DIR / name, SNAP_DIR / name)

    runner_p = SNAP_DIR / "harvest_worker.py"
    runner_p.write_text(HARVEST_WORKER_SRC, encoding="utf-8")
    runner_p.chmod(0o755)

    username = get_username()
    dataset_ref = f"{username}/{DATASET_SLUG}"
    staged = build_staged_dataset(
        slug=DATASET_SLUG,
        title=DATASET_TITLE,
        username=username,
        includes=["cpp", "harvest_worker.py"] + extra,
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


def push_worker(shard_idx: int, slug_tail: str, ids: List[str], dataset_ref: str) -> dict:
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
        "num_shards": 5,
        "split": "scored",
        "puzzle_ids": ids,
        "mode": "cpu",
        "threads": 4,
        "time_budget_sec": 4800,
        "build_timeout_sec": 300,
        "competition_slug": COMPETITION_SLUG,
        "dataset_ref": dataset_ref,
        "build_cmd": "true",
        "run_cmd": "python3 /tmp/santa_work/harvest_worker.py {shard_spec}",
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
        "version_number": ver,
        "server_metadata": smeta,
        "n_ids": len(ids),
        "pushed_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


def poll_until_done(kernel_refs: List[str], poll_interval: int = 30) -> Dict[str, str]:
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
    print(f"[PULL] {kernel_ref} -> {dst_dir} rc={cp.returncode}", flush=True)
    if cp.returncode != 0:
        print(cp.stderr.strip(), file=sys.stderr, flush=True)
        raise RuntimeError(f"Failed to pull {kernel_ref}")


def cmd_launch(dry_run: bool) -> int:
    manifest = build_harvest_manifest()
    if dry_run:
        return 0

    dataset_ref = stage_dataset("TASK-131 Final Zero-GPU Harvest: 122x240s + 41x360s + 51x80s across 5 CPU workers (0 GPU)")
    pushed = []
    for s in range(5):
        sh = manifest["shards"][s]
        all_ids = sh["cohort1_ids"] + sh["cohort2_ids"] + sh["cohort3_ids"]
        pushed.append(push_worker(s, WORKER_SLUGS[s], all_ids, dataset_ref))
    (RUN_DIR / "harvest_launch.json").write_text(json.dumps(pushed, indent=2) + "\n", encoding="utf-8")
    return 0


def cmd_wait() -> int:
    pushed = json.loads((RUN_DIR / "harvest_launch.json").read_text(encoding="utf-8"))
    krefs = [p["kernel_ref"] for p in pushed]
    statuses = poll_until_done(krefs, poll_interval=30)
    for kref, st in statuses.items():
        if "COMPLETE" not in st:
            raise RuntimeError(f"Harvest worker failed: {kref} -> {st}")
    for s, kref in enumerate(krefs):
        pull_kernel_output(kref, RUN_DIR / f"outputs/shard_{s}")
    return 0


def cmd_finalize() -> int:
    ordered, fam_map, _ = load_cohort_742()
    puzzles = load_puzzles(WORKSPACE_ROOT / "data/puzzles.csv")
    init_map = load_csv_map(INIT_SNAPSHOT_742_CSV)
    base129_map = load_csv_map(TASK129_BEST_CSV)
    manifest = json.loads((RUN_DIR / "harvest_manifest.json").read_text(encoding="utf-8"))

    c1_meta = {r["id"]: r for r in manifest["c1_records"]}
    c2_meta = {r["id"]: r for r in manifest["c2_records"]}
    c3_meta = {r["id"]: r for r in manifest["c3_records"]}

    c1_out: Dict[str, str] = {}
    c2_out: Dict[str, str] = {}
    c3_out: Dict[str, str] = {}
    shard_sums = []
    for s in range(5):
        sdir = RUN_DIR / f"outputs/shard_{s}"
        c1_out.update(load_csv_map(sdir / f"harvest_c1_nearmiss240_s{s}.csv"))
        c2_out.update(load_csv_map(sdir / f"harvest_c2_deep360_s{s}.csv"))
        c3_out.update(load_csv_map(sdir / f"harvest_c3_shared80_s{s}.csv"))
        sp = sdir / f"harvest_s{s}_summary.json"
        if sp.is_file():
            shard_sums.append(json.loads(sp.read_text(encoding="utf-8")))

    assert len(c1_out) == 122, f"Expected 122 C1 outputs, got {len(c1_out)}"
    assert len(c2_out) == 41, f"Expected 41 C2 outputs, got {len(c2_out)}"
    assert len(c3_out) == 51, f"Expected 51 C3 outputs, got {len(c3_out)}"

    best_742_map: Dict[str, str] = {}
    rows = []

    c1_wins, c1_ops = 0, 0
    c2_win_cnt, c2_win_ops = 0, 0
    c2_flip_cnt, c2_flip_ops = 0, 0
    c3_wins, c3_ops = 0, 0

    for pid in ordered:
        pz = puzzles[pid]
        fam = fam_map[pid]
        vi = verify_program(pz, json.loads(init_map[pid]))
        v129 = verify_program(pz, json.loads(base129_map[pid]))
        if not (vi.valid and v129.valid):
            raise RuntimeError(f"Baseline invalid on {pid}")
        if v129.length > vi.length:
            raise RuntimeError(f"TASK-129 regressed vs init on {pid}")

        cands: List[Tuple[str, int, int, str]] = [("task129_base", v129.length, v129.peak_live_regs, base129_map[pid])]
        arm_ops: Dict[str, int | None] = {"c1_nearmiss240": None, "c2_deep360": None, "c3_shared80": None}
        for arm_name, mp in [
            ("c1_nearmiss240", c1_out),
            ("c2_deep360", c2_out),
            ("c3_shared80", c3_out),
        ]:
            if pid in mp and mp[pid]:
                vr = verify_program(pz, json.loads(mp[pid]))
                if not vr.valid:
                    raise RuntimeError(f"{arm_name} INVALID on {pid}: {vr.error}")
                arm_ops[arm_name] = vr.length
                cands.append((arm_name, vr.length, vr.peak_live_regs, mp[pid]))

        cands.sort(key=lambda x: (x[1], x[2], 0 if x[0] == "task129_base" else 1))
        win_src, win_ops, win_pk, win_prog = cands[0]
        best_742_map[pid] = win_prog

        inc_delta = win_ops - v129.length
        cum_delta = win_ops - vi.length

        jacc = 1.0
        if cum_delta < 0:
            s0 = replay_internal_nodes(pz, json.loads(init_map[pid]))
            sb = replay_internal_nodes(pz, json.loads(win_prog))
            jacc = round(len(s0 & sb) / max(1, len(s0 | sb)), 4)

        if inc_delta < 0:
            if win_src == "c1_nearmiss240":
                c1_wins += 1
                c1_ops += -inc_delta
            elif win_src == "c2_deep360":
                if c2_meta[pid]["p1_bucket"] == "winner":
                    c2_win_cnt += 1
                    c2_win_ops += -inc_delta
                else:
                    c2_flip_cnt += 1
                    c2_flip_ops += -inc_delta
            elif win_src == "c3_shared80":
                c3_wins += 1
                c3_ops += -inc_delta

        rows.append({
            "id": pid,
            "family": fam,
            "init_ops": vi.length,
            "base129_ops": v129.length,
            "c1_gap": c1_meta[pid]["cold80_gap"] if pid in c1_meta else None,
            "c2_bucket": c2_meta[pid]["p1_bucket"] if pid in c2_meta else None,
            "c1_ops": arm_ops["c1_nearmiss240"],
            "c2_ops": arm_ops["c2_deep360"],
            "c3_ops": arm_ops["c3_shared80"],
            "best_ops": win_ops,
            "best_peak": win_pk,
            "best_src": win_src,
            "inc_delta_vs_129": inc_delta,
            "cum_delta_vs_head": cum_delta,
            "jaccard_vs_head": jacc,
        })

    out_csv = RUN_DIR / "track_b_wave22_final_best.csv"
    write_csv(out_csv, ordered, best_742_map)

    # Gap flip-rate table for Cohort 1 (gaps +1, +2, +3, +4)
    gap_stats = {}
    for g in (1, 2, 3, 4):
        sub = [r for r in rows if r["c1_gap"] == g]
        flips = [r for r in sub if r["c1_ops"] is not None and r["c1_ops"] < r["init_ops"]]
        inc_flips = [r for r in sub if r["inc_delta_vs_129"] < 0 and r["best_src"] == "c1_nearmiss240"]
        gap_stats[str(g)] = {
            "tested": len(sub),
            "flipped_vs_head": len(flips),
            "flip_pct_vs_head": round(100.0 * len(flips) / max(1, len(sub)), 1),
            "net_inc_wins": len(inc_flips),
            "net_inc_ops": sum(-r["inc_delta_vs_129"] for r in inc_flips),
        }

    # Server-verify all 5 workers are strictly private & GPU-free
    worker_verif = []
    for slug in WORKER_SLUGS:
        kref = f"{get_username()}/{slug}"
        sm = verify_kernel_private_on_server(kref)
        worker_verif.append({
            "kernel_ref": kref,
            "version": sm.get("current_version_number"),
            "is_private": sm["is_private"],
            "enable_gpu": sm["enable_gpu"],
            "enable_tpu": sm.get("enable_tpu"),
            "enable_internet": sm["enable_internet"],
        })

    inc_total = sum(r["inc_delta_vs_129"] for r in rows)
    inc_wins = sum(1 for r in rows if r["inc_delta_vs_129"] < 0)
    cum_total = sum(r["cum_delta_vs_head"] for r in rows)
    cum_wins = sum(1 for r in rows if r["cum_delta_vs_head"] < 0)

    by_fam = {}
    for fam in ("shared", "multiplicative", "mixed"):
        fr = [r for r in rows if r["family"] == fam]
        by_fam[fam] = {
            "n": len(fr),
            "init_ops": sum(r["init_ops"] for r in fr),
            "base129_ops": sum(r["base129_ops"] for r in fr),
            "best_ops": sum(r["best_ops"] for r in fr),
            "inc_delta": sum(r["inc_delta_vs_129"] for r in fr),
            "inc_wins": sum(1 for r in fr if r["inc_delta_vs_129"] < 0),
            "cum_delta": sum(r["cum_delta_vs_head"] for r in fr),
            "cum_wins": sum(1 for r in fr if r["cum_delta_vs_head"] < 0),
        }

    summary = {
        "batch_id": BATCH_ID,
        "total_puzzles": len(rows),
        "track_b_gpu_hours": 0.0,
        "worker_server_verification": worker_verif,
        "incremental_vs_task129": {
            "delta_ops": inc_total,
            "n_improved": inc_wins,
            "cohort1_nearmiss240": {"tested": 122, "wins": c1_wins, "ops_saved": c1_ops},
            "cohort2_deep360_winners": {"tested": 20, "wins": c2_win_cnt, "ops_saved": c2_win_ops},
            "cohort2_deep360_flipped": {"tested": 21, "wins": c2_flip_cnt, "ops_saved": c2_flip_ops},
            "cohort3_shared80": {"tested": 51, "wins": c3_wins, "ops_saved": c3_ops},
        },
        "cohort1_gap_flip_rates": gap_stats,
        "cumulative_vs_head": {
            "init_ops": sum(r["init_ops"] for r in rows),
            "best_ops": sum(r["best_ops"] for r in rows),
            "delta_ops": cum_total,
            "n_improved": cum_wins,
        },
        "by_family": by_fam,
        "shard_summaries": shard_sums,
        "rows": rows,
    }
    (RUN_DIR / "final_harvest_analysis.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print("\n=== TASK-131 FINAL HARVEST RESULTS (742/742 VALID, 0 REGRESSIONS) ===", flush=True)
    print(f"Incremental over TASK-129: {inc_total:+d} ops across {inc_wins} puzzles", flush=True)
    print(f"  Cohort 1 (122 untested near-misses @240s):   -{c1_ops} ops ({c1_wins} wins)", flush=True)
    print(f"  Cohort 2a (20 dropping winners @360s):       -{c2_win_ops} ops ({c2_win_cnt} wins)", flush=True)
    print(f"  Cohort 2b (21 newly-flipped basins @360s):   -{c2_flip_ops} ops ({c2_flip_cnt} wins)", flush=True)
    print(f"  Cohort 3 (51 remaining shared warm @80s):    -{c3_ops} ops ({c3_wins} wins)", flush=True)
    print("\nCohort 1 flip rates by cold80_gap:", flush=True)
    for g in ("1", "2", "3", "4"):
        d = gap_stats[g]
        print(f"  gap=+{g}: tested={d['tested']:2d} flipped_vs_head={d['flipped_vs_head']:2d} ({d['flip_pct_vs_head']:4.1f}%) net_inc_wins={d['net_inc_wins']:2d} net_inc_ops=-{d['net_inc_ops']}", flush=True)
    print(f"\nCumulative Track B vs 138,983 head: {cum_total:+d} ops across {cum_wins} / 742 puzzles", flush=True)
    for fam, d in by_fam.items():
        print(f"  {fam:14s}: init={d['init_ops']:6d} -> best={d['best_ops']:6d} | inc={d['inc_delta']:+4d} ({d['inc_wins']:2d}w) | cum={d['cum_delta']:+4d} ({d['cum_wins']:2d}w)", flush=True)

    print("\nTop 20 incremental wins in TASK-131:", flush=True)
    inc_rows = sorted([r for r in rows if r["inc_delta_vs_129"] < 0], key=lambda r: (r["inc_delta_vs_129"], r["cum_delta_vs_head"], r["id"]))
    for r in inc_rows[:20]:
        tag = f"c1(g+{r['c1_gap']})" if r["best_src"] == "c1_nearmiss240" else (f"c2({r['c2_bucket']})" if r["best_src"] == "c2_deep360" else "c3_warm")
        print(
            f"  {r['id']} ({r['family'][:6]:6s}): head={r['init_ops']:3d} b129={r['base129_ops']:3d} -> best={r['best_ops']:3d} "
            f"(inc={r['inc_delta_vs_129']:+3d}, cum={r['cum_delta_vs_head']:+3d}) {tag:13s} J={r['jaccard_vs_head']:.3f}",
            flush=True,
        )
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cmd", choices=["launch", "wait", "finalize"], required=True)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    if args.cmd == "launch":
        return cmd_launch(args.dry_run)
    if args.cmd == "wait":
        return cmd_wait()
    if args.cmd == "finalize":
        return cmd_finalize()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
