#!/usr/bin/env python3
"""TASK-128: Wave 22 Track B — 2-Stage Zero-GPU Structural Inversion Sweep
across ALL 281 shared + 229 multiplicative puzzles (510 puzzles total).

Strictly enforces:
  - ZERO local C++ compilation or solver compute.
  - ONLY private Kaggle CPU workers:
      cataluna84/santa-2026-cpu-worker-03
      cataluna84/santa-2026-cpu-worker-04
      cataluna84/santa-2026-cpsat-w20-360-s00
    (NEVER touches cpu-worker-01 or cpu-worker-02!)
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
BATCH_ID = "wave22_struct_inv_shared_mult_sweep"

# STRICT WORKER OWNERSHIP: ONLY cpu-worker-03, cpu-worker-04, cpsat-w20-360-s00
WORKER_SLUGS = [
    "santa-2026-cpu-worker-03",
    "santa-2026-cpu-worker-04",
    "santa-2026-cpsat-w20-360-s00",
]

RUN_DIR = WORKSPACE_ROOT / "runs/wave22_struct_inv_shared_mult_sweep"
SNAP_DIR = WORKSPACE_ROOT / "kaggle_ops/staging/wave22_struct_inv_shared_mult_sweep_snapshot"
GEN_DIR = DEFAULT_GENERATED_DIR / BATCH_ID
HEAD_CSV = WORKSPACE_ROOT / "submissions/cleanroom_wave8_current.csv"
META_JSON = WORKSPACE_ROOT / "benchmarks/scored_metadata.json"
INIT_SNAPSHOT_CSV = RUN_DIR / "init_snapshot.csv"
PILOT18_BEST_CSV = WORKSPACE_ROOT / "runs/wave22_struct_inv_pilot18/struct_inv_pilot18_best.csv"

SWEEP_WORKER_SRC = r'''#!/usr/bin/env python3
"""Remote Kaggle 4-core CPU worker for TASK-128 (Stage A Fast Screen & Stage B Gated TW9 Polish)."""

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
        print("Usage: sweep_worker.py <shard_spec.json> <stage_a|stage_b>", file=sys.stderr)
        return 2

    spec = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    stage = sys.argv[2]
    shard_idx = int(spec["shard_index"])
    work_dir = Path(spec["work_dir"])
    output_dir = Path(spec["output_dir"])
    threads = int(spec.get("threads", 4))
    puzzles_csv = find_puzzles_csv(spec.get("puzzles_csv"))
    output_dir.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = str(threads)

    if stage == "stage_a":
        all_ids = list(spec["puzzle_ids"])
        ids_file = work_dir / f"stage_a_ids_s{shard_idx}.txt"
        ids_file.write_text("\n".join(all_ids) + "\n", encoding="utf-8")
        init_csv = work_dir / "init_snapshot.csv"

        si_dir = work_dir / "cpp/struct_inv"
        si_bin = work_dir / "struct_inv"
        build_cmd = [
            "g++", "-O3", "-std=c++20", "-march=native", "-pthread", "-fopenmp",
            "-Wall", "-Wextra", "-Wpedantic", "-Werror",
            "-o", str(si_bin), "main.cpp",
        ]
        b_rc, _, b_dt, b_out, b_err = run_cmd(build_cmd, si_dir, env, 300)
        (output_dir / f"build_stage_a_s{shard_idx}.log").write_text(
            f"$ {' '.join(build_cmd)}\nrc={b_rc} dt={b_dt}s\n{b_out}\n{b_err}\n", encoding="utf-8"
        )
        print(f"[Stage A Build s{shard_idx}] rc={b_rc} dt={b_dt}s", flush=True)
        if b_rc != 0:
            print(b_err[-4000:], flush=True)
            raise RuntimeError(f"struct_inv build failed: rc={b_rc}")

        seed = str(22128 + shard_idx * 1000)

        # 1) Cold screen across all shard puzzles
        cold_csv = output_dir / f"stage_a_cold_s{shard_idx}.csv"
        cold_json = output_dir / f"stage_a_cold_s{shard_idx}_stats.json"
        cmd_cold = [
            str(si_bin),
            "--puzzles", str(puzzles_csv),
            "--ids", str(ids_file),
            "--mode", "cold",
            "--threads", str(threads),
            "--seed", seed,
            "--out-csv", str(cold_csv),
            "--out-json", str(cold_json),
        ]
        c_rc, c_to, c_dt, c_out, c_err = run_cmd(cmd_cold, work_dir, env, 1800)
        (output_dir / f"stage_a_cold_s{shard_idx}.log").write_text(
            f"$ {' '.join(cmd_cold)}\nrc={c_rc} to={c_to} dt={c_dt}s\n{c_out}\n{c_err}\n", encoding="utf-8"
        )
        print(f"[Stage A Cold s{shard_idx}] n={len(all_ids)} rc={c_rc} to={c_to} dt={c_dt}s", flush=True)
        print(c_out[-1500:], flush=True)
        if c_rc != 0 or c_to:
            print(c_err[-3000:], flush=True)
            raise RuntimeError(f"Stage A Cold failed: rc={c_rc} to={c_to}")

        # 2) Warm-Hub-Inject screen across all shard puzzles (slack=6)
        warm_csv = output_dir / f"stage_a_warm_s{shard_idx}.csv"
        warm_json = output_dir / f"stage_a_warm_s{shard_idx}_stats.json"
        cmd_warm = [
            str(si_bin),
            "--puzzles", str(puzzles_csv),
            "--ids", str(ids_file),
            "--mode", "warm_inject",
            "--init", str(init_csv),
            "--inject-slack", "6",
            "--threads", str(threads),
            "--seed", seed,
            "--out-csv", str(warm_csv),
            "--out-json", str(warm_json),
        ]
        w_rc, w_to, w_dt, w_out, w_err = run_cmd(cmd_warm, work_dir, env, 1800)
        (output_dir / f"stage_a_warm_s{shard_idx}.log").write_text(
            f"$ {' '.join(cmd_warm)}\nrc={w_rc} to={w_to} dt={w_dt}s\n{w_out}\n{w_err}\n", encoding="utf-8"
        )
        print(f"[Stage A Warm s{shard_idx}] n={len(all_ids)} rc={w_rc} to={w_to} dt={w_dt}s", flush=True)
        print(w_out[-1500:], flush=True)
        if w_rc != 0 or w_to:
            print(w_err[-3000:], flush=True)
            raise RuntimeError(f"Stage A Warm failed: rc={w_rc} to={w_to}")

        summary = {
            "stage": "stage_a",
            "shard_index": shard_idx,
            "n_puzzles": len(all_ids),
            "build_dt": b_dt,
            "cold_dt": c_dt,
            "warm_dt": w_dt,
            "total_wall_sec": round(time.perf_counter() - t_total, 2),
        }
        (output_dir / f"stage_a_s{shard_idx}_summary.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )
        print(f"[DONE Stage A s{shard_idx}] wall={summary['total_wall_sec']}s", flush=True)
        return 0

    if stage == "stage_b":
        manifest = json.loads((work_dir / "stage_b_manifest.json").read_text(encoding="utf-8"))
        shard_cfg = manifest["shards"][shard_idx]
        cold_ids = list(shard_cfg["cold_ids"])
        warm_ids = list(shard_cfg["warm_ids"])
        sec_per_job = float(manifest["sec_per_job"])

        tw_dir = work_dir / "cpp/triwalk_v9"
        tw_bin = work_dir / "triwalk_v9"
        tw_cmd = [
            "g++", "-O3", "-std=c++20", "-march=native", "-fopenmp",
            "-Wall", "-Wextra", "-Wpedantic", "-Werror",
            "-o", str(tw_bin), "triwalk_cli.cpp",
        ]
        b_rc, _, b_dt, b_out, b_err = run_cmd(tw_cmd, tw_dir, env, 300)
        (output_dir / f"build_stage_b_s{shard_idx}.log").write_text(
            f"$ {' '.join(tw_cmd)}\nrc={b_rc} dt={b_dt}s\n{b_out}\n{b_err}\n", encoding="utf-8"
        )
        print(f"[Stage B Build triwalk_v9 s{shard_idx}] rc={b_rc} dt={b_dt}s", flush=True)
        if b_rc != 0:
            print(b_err[-4000:], flush=True)
            raise RuntimeError(f"triwalk_v9 build failed: rc={b_rc}")

        seed_base = 22228 + shard_idx * 1000
        timings = {"build_dt": b_dt}

        def run_tw_arm(arm_name: str, ids: list[str], seed_csv: Path, seed_val: int) -> None:
            if not ids:
                timings[f"{arm_name}_dt"] = 0.0
                return
            id_file = work_dir / f"stage_b_{arm_name}_ids_s{shard_idx}.txt"
            id_file.write_text("\n".join(ids) + "\n", encoding="utf-8")
            out_csv = output_dir / f"stage_b_{arm_name}_s{shard_idx}.csv"
            out_tw_dir = output_dir / f"stage_b_{arm_name}_s{shard_idx}_tw"
            est_sec = int(max(600, (len(ids) / max(1, threads) + 4) * sec_per_job * 1.5))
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
            (output_dir / f"stage_b_{arm_name}_s{shard_idx}.log").write_text(
                f"$ {' '.join(cmd)}\nrc={rc} to={to} dt={dt}s\n{out}\n{err}\n", encoding="utf-8"
            )
            print(f"[Stage B {arm_name} s{shard_idx}] n={len(ids)} rc={rc} to={to} dt={dt}s", flush=True)
            print(out[-2500:], flush=True)
            if rc != 0 or to:
                print(err[-3000:], flush=True)
                raise RuntimeError(f"Stage B {arm_name} failed: rc={rc} to={to}")
            timings[f"{arm_name}_dt"] = dt

        run_tw_arm("cold", cold_ids, work_dir / "stage_b_cold_seeds.csv", seed_base)
        run_tw_arm("warm", warm_ids, work_dir / "stage_b_warm_seeds.csv", seed_base + 500)

        summary = {
            "stage": "stage_b",
            "shard_index": shard_idx,
            "n_cold": len(cold_ids),
            "n_warm": len(warm_ids),
            "sec_per_job": sec_per_job,
            **timings,
            "total_wall_sec": round(time.perf_counter() - t_total, 2),
        }
        (output_dir / f"stage_b_s{shard_idx}_summary.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )
        print(f"[DONE Stage B s{shard_idx}] wall={summary['total_wall_sec']}s", flush=True)
        return 0

    raise ValueError(f"Unknown stage: {stage}")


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


def load_cohort_510() -> Tuple[List[str], Dict[str, str], Dict[str, dict]]:
    meta = json.loads(META_JSON.read_text(encoding="utf-8"))["puzzles"]
    shared_ids = sorted(pid for pid, v in meta.items() if v.get("predicted_family") == "shared")
    mult_ids = sorted(pid for pid, v in meta.items() if v.get("predicted_family") == "multiplicative")
    assert len(shared_ids) == 281, f"Expected 281 shared, got {len(shared_ids)}"
    assert len(mult_ids) == 229, f"Expected 229 multiplicative, got {len(mult_ids)}"
    ordered = shared_ids + mult_ids
    fam_map = {pid: "shared" for pid in shared_ids}
    fam_map.update({pid: "multiplicative" for pid in mult_ids})
    return ordered, fam_map, meta


def freeze_init_snapshot() -> Tuple[List[str], Dict[str, str], List[List[str]]]:
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    ordered, fam_map, _ = load_cohort_510()
    head = load_csv_map(HEAD_CSV)
    missing = [pid for pid in ordered if pid not in head]
    if missing:
        raise RuntimeError(f"Missing IDs in {HEAD_CSV}: {missing[:10]}")
    subset = {pid: head[pid] for pid in ordered}
    write_csv(INIT_SNAPSHOT_CSV, ordered, subset)

    # Balanced round-robin split across 3 workers (keeping shared & mult balanced per shard)
    shared = [pid for pid in ordered if fam_map[pid] == "shared"]
    mult = [pid for pid in ordered if fam_map[pid] == "multiplicative"]
    shards: List[List[str]] = [[], [], []]
    for idx, pid in enumerate(shared):
        shards[idx % 3].append(pid)
    for idx, pid in enumerate(mult):
        shards[idx % 3].append(pid)

    cohort_meta = {
        "batch_id": BATCH_ID,
        "head_source": str(HEAD_CSV.relative_to(WORKSPACE_ROOT)),
        "total_puzzles": len(ordered),
        "n_shared": len(shared),
        "n_mult": len(mult),
        "ordered_ids": ordered,
        "family_map": fam_map,
        "stage_a_shards": [
            {"shard_index": i, "worker_slug": WORKER_SLUGS[i], "n": len(shards[i]), "puzzle_ids": shards[i]}
            for i in range(3)
        ],
    }
    (RUN_DIR / "cohort_510.json").write_text(json.dumps(cohort_meta, indent=2) + "\n", encoding="utf-8")
    return ordered, fam_map, shards


def stage_dataset(extra_files: List[Tuple[Path, str]], version_notes: str) -> str:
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

    includes = ["cpp", "init_snapshot.csv", "sweep_worker.py"]
    for src, rel_dst in extra_files:
        dst = SNAP_DIR / rel_dst
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        includes.append(rel_dst)

    runner_p = SNAP_DIR / "sweep_worker.py"
    runner_p.write_text(SWEEP_WORKER_SRC, encoding="utf-8")
    runner_p.chmod(0o755)

    username = get_username()
    dataset_ref = f"{username}/{DATASET_SLUG}"
    staged = build_staged_dataset(
        slug=DATASET_SLUG,
        title=DATASET_TITLE,
        username=username,
        includes=includes,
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
    stage: str,
    time_budget_sec: int,
) -> dict:
    import kaggle

    api = kaggle.api
    username = get_username()
    kernel_ref = f"{username}/{slug_tail}"
    title = slugify_title_from_slug(slug_tail)
    wdir = GEN_DIR / f"worker_{shard_idx:02d}_{stage}"
    wdir.mkdir(parents=True, exist_ok=True)

    worker_cfg = {
        "batch_id": f"{BATCH_ID}_{stage}",
        "shard_index": shard_idx,
        "num_shards": 3,
        "split": "scored",
        "puzzle_ids": ids,
        "mode": "cpu",
        "threads": 4,
        "time_budget_sec": time_budget_sec,
        "build_timeout_sec": 300,
        "competition_slug": COMPETITION_SLUG,
        "dataset_ref": dataset_ref,
        "build_cmd": "true",
        "run_cmd": f"python3 /tmp/santa_work/sweep_worker.py {{shard_spec}} {stage}",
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
        f"[PUSHED] shard {shard_idx} ({stage}): {kernel_ref} v{ver} "
        f"private={smeta['is_private']} gpu={smeta['enable_gpu']} net={smeta['enable_internet']} n_ids={len(ids)}",
        flush=True,
    )
    return {
        "shard_index": shard_idx,
        "kernel_ref": kernel_ref,
        "version_number": ver,
        "server_metadata": smeta,
        "n_ids": len(ids),
        "stage": stage,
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
    print(f"[PULL] {kernel_ref} -> {dst_dir} rc={cp.returncode}", flush=True)
    if cp.returncode != 0:
        print(cp.stderr.strip(), file=sys.stderr, flush=True)
        raise RuntimeError(f"Failed to pull {kernel_ref}")


def analyze_stage_a() -> dict:
    ordered, fam_map, meta = load_cohort_510()
    puzzles = load_puzzles(WORKSPACE_ROOT / "data/puzzles.csv")
    init_map = load_csv_map(INIT_SNAPSHOT_CSV)

    cold_map: Dict[str, str] = {}
    warm_map: Dict[str, str] = {}
    cold_stats: Dict[str, dict] = {}
    warm_stats: Dict[str, dict] = {}
    shard_sums = []

    for s in range(3):
        sdir = RUN_DIR / f"stage_a/shard_{s}"
        cold_map.update(load_csv_map(sdir / f"stage_a_cold_s{s}.csv"))
        warm_map.update(load_csv_map(sdir / f"stage_a_warm_s{s}.csv"))
        for fname, dst in [
            (f"stage_a_cold_s{s}_stats.json", cold_stats),
            (f"stage_a_warm_s{s}_stats.json", warm_stats),
        ]:
            p = sdir / fname
            if p.is_file():
                for rec in json.loads(p.read_text(encoding="utf-8")).get("puzzles", []):
                    dst[rec["id"]] = rec
        sp = sdir / f"stage_a_s{s}_summary.json"
        if sp.is_file():
            shard_sums.append(json.loads(sp.read_text(encoding="utf-8")))

    write_csv(RUN_DIR / "stage_a_cold_all.csv", ordered, cold_map)
    write_csv(RUN_DIR / "stage_a_warm_all.csv", ordered, warm_map)

    rows = []
    direct_cold_wins = 0
    direct_warm_wins = 0
    for pid in ordered:
        pz = puzzles[pid]
        vi = verify_program(pz, json.loads(init_map[pid]))
        vc = verify_program(pz, json.loads(cold_map[pid]))
        vw = verify_program(pz, json.loads(warm_map[pid]))
        if not (vi.valid and vc.valid and vw.valid):
            raise RuntimeError(f"Stage A INVALID on {pid}: init={vi.valid} cold={vc.valid} warm={vw.valid}")
        cs = cold_stats.get(pid, {})
        ws = warm_stats.get(pid, {})
        cold_gap = vc.length - vi.length
        warm_gap = vw.length - vi.length
        if cold_gap < 0:
            direct_cold_wins += 1
        if warm_gap < 0:
            direct_warm_wins += 1
        n_t = int(meta[pid]["n_targets"])
        rows.append({
            "id": pid,
            "family": fam_map[pid],
            "n_targets": n_t,
            "init_ops": vi.length,
            "init_peak": vi.peak_live_regs,
            "init_ops_per_t": round(vi.length / max(1, n_t), 4),
            "cold_ops": vc.length,
            "cold_peak": vc.peak_live_regs,
            "cold_gap": cold_gap,
            "cold_strategy": cs.get("winning_strategy", ""),
            "m1_ops": cs.get("m1_ops", -1),
            "m2_ops": cs.get("m2_ops", -1),
            "atoms": len(cs.get("atoms", [])),
            "prefix_hits": cs.get("prefix_hits", 0),
            "warm_pre_ops": vw.length,
            "warm_pre_peak": vw.peak_live_regs,
            "warm_gap": warm_gap,
            "warm_missing_hubs": ws.get("warm_missing_hubs", 0),
            "warm_injected_hubs": ws.get("warm_injected_hubs", 0),
            "warm_targets_rewired": ws.get("warm_targets_rewired", 0),
            "warm_mode_detail": ws.get("warm_mode_detail", ""),
            "warm_distinct": (warm_map[pid] != init_map[pid]),
        })

    # Compute cold-gap bucket histogram per family
    hist: Dict[str, Dict[str, int]] = {"shared": defaultdict(int), "multiplicative": defaultdict(int)}
    for r in rows:
        g = r["cold_gap"]
        b = (
            "<=0 (direct win/tie)" if g <= 0 else
            "1..10" if g <= 10 else
            "11..20" if g <= 20 else
            "21..30" if g <= 30 else
            "31..38" if g <= 38 else
            "39..50" if g <= 50 else
            ">50"
        )
        hist[r["family"]][b] += 1

    screen = {
        "batch_id": BATCH_ID,
        "total_puzzles": len(rows),
        "direct_cold_wins": direct_cold_wins,
        "direct_warm_wins": direct_warm_wins,
        "cold_gap_histogram": {k: dict(v) for k, v in hist.items()},
        "shard_summaries": shard_sums,
        "rows": rows,
    }
    (RUN_DIR / "stage_a_screen.json").write_text(json.dumps(screen, indent=2) + "\n", encoding="utf-8")

    print("\n=== STAGE A 510-PUZZLE SCREEN SUMMARY ===", flush=True)
    print(f"All 510/510 VALID! Direct cold wins: {direct_cold_wins}, Direct warm wins: {direct_warm_wins}", flush=True)
    for fam in ("shared", "multiplicative"):
        frows = [r for r in rows if r["family"] == fam]
        print(f"\nFamily: {fam} (n={len(frows)})", flush=True)
        for b in ("<=0 (direct win/tie)", "1..10", "11..20", "21..30", "31..38", "39..50", ">50"):
            print(f"  cold_gap {b:22s}: {hist[fam].get(b, 0):3d}", flush=True)
        c30 = sum(1 for r in frows if r["cold_gap"] <= 30)
        c35 = sum(1 for r in frows if r["cold_gap"] <= 35)
        c38 = sum(1 for r in frows if r["cold_gap"] <= 38)
        w_inj = sum(1 for r in frows if r["warm_injected_hubs"] >= 1 and r["warm_distinct"])
        print(f"  cum <=30: {c30} | <=35: {c35} | <=38: {c38} | warm_injected_distinct: {w_inj}", flush=True)

    # Show top 15 tightest cold-gap puzzles
    top_cold = sorted(rows, key=lambda x: (x["cold_gap"], -x["init_ops_per_t"]))[:15]
    print("\nTop 15 tightest cold_gap puzzles:", flush=True)
    for r in top_cold:
        print(
            f"  {r['id']} ({r['family'][:6]}): init={r['init_ops']} cold={r['cold_ops']} "
            f"(gap={r['cold_gap']:+d}, {r['cold_strategy']}) warm={r['warm_pre_ops']} "
            f"(inj={r['warm_injected_hubs']})",
            flush=True,
        )
    return screen


def build_stage_b_manifest(
    shared_cold_gate: int,
    mult_cold_gate: int,
    max_cold_jobs: int,
    max_warm_mult_jobs: int,
    max_warm_shared_jobs: int,
    sec_per_job: float,
) -> dict:
    screen = json.loads((RUN_DIR / "stage_a_screen.json").read_text(encoding="utf-8"))
    rows = screen["rows"]
    cold_all = load_csv_map(RUN_DIR / "stage_a_cold_all.csv")
    warm_all = load_csv_map(RUN_DIR / "stage_a_warm_all.csv")

    # Select Cold Arm jobs: prioritize all big/med (init_ops >= 40) puzzles passing the cold-gap gate
    cold_cands = [
        r for r in rows
        if r["init_ops"] >= 40 and (
            (r["family"] == "shared" and r["cold_gap"] <= shared_cold_gate)
            or (r["family"] == "multiplicative" and r["cold_gap"] <= mult_cold_gate)
        )
    ]
    cold_cands.sort(key=lambda x: (x["cold_gap"], -x["init_ops_per_t"], x["id"]))
    cold_selected = cold_cands[:max_cold_jobs]
    cold_id_set = {r["id"] for r in cold_selected}

    # Select Warm-Inject Arm jobs:
    #  1) ALL big/med multiplicative with distinct hub injection (warm_gap <= 6), worst ops/T first
    #  2) Top big/med shared with distinct hub injection that did NOT enter the Cold Arm (cold_gap > gate)
    warm_mult = [
        r for r in rows
        if r["init_ops"] >= 40 and r["family"] == "multiplicative"
        and r["warm_injected_hubs"] >= 1 and r["warm_distinct"] and r["warm_gap"] <= 6
    ]
    warm_mult.sort(key=lambda x: (x["warm_gap"] < 0, x["init_ops_per_t"]), reverse=True)
    warm_mult_sel = warm_mult[:max_warm_mult_jobs]

    warm_shared = [
        r for r in rows
        if r["init_ops"] >= 40 and r["family"] == "shared"
        and r["id"] not in cold_id_set
        and r["warm_injected_hubs"] >= 1 and r["warm_distinct"] and r["warm_gap"] <= 6
    ]
    warm_shared.sort(key=lambda x: (x["warm_gap"] < 0, x["init_ops_per_t"]), reverse=True)
    warm_shared_sel = warm_shared[:max_warm_shared_jobs]

    warm_selected = warm_mult_sel + warm_shared_sel

    cold_ids = [r["id"] for r in cold_selected]
    warm_ids = [r["id"] for r in warm_selected]

    write_csv(RUN_DIR / "stage_b_cold_seeds.csv", cold_ids, cold_all)
    write_csv(RUN_DIR / "stage_b_warm_seeds.csv", warm_ids, warm_all)

    shards = [{"shard_index": i, "worker_slug": WORKER_SLUGS[i], "cold_ids": [], "warm_ids": []} for i in range(3)]
    for idx, pid in enumerate(cold_ids):
        shards[idx % 3]["cold_ids"].append(pid)
    for idx, pid in enumerate(warm_ids):
        shards[idx % 3]["warm_ids"].append(pid)

    total_jobs = len(cold_ids) + len(warm_ids)
    est_wall_min = (max(len(s["cold_ids"]) + len(s["warm_ids"]) for s in shards) / 4.0) * sec_per_job / 60.0 + 2.0

    manifest = {
        "batch_id": BATCH_ID,
        "shared_cold_gate": shared_cold_gate,
        "mult_cold_gate": mult_cold_gate,
        "sec_per_job": sec_per_job,
        "n_cold_shared": sum(1 for r in cold_selected if r["family"] == "shared"),
        "n_cold_mult": sum(1 for r in cold_selected if r["family"] == "multiplicative"),
        "n_warm_mult": len(warm_mult_sel),
        "n_warm_shared": len(warm_shared_sel),
        "total_jobs": total_jobs,
        "est_wall_min_per_worker": round(est_wall_min, 1),
        "shards": shards,
    }
    (RUN_DIR / "stage_b_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(
        f"[STAGE B PLAN] cold={len(cold_ids)} (shared={manifest['n_cold_shared']}, mult={manifest['n_cold_mult']}), "
        f"warm={len(warm_ids)} (mult={manifest['n_warm_mult']}, shared={manifest['n_warm_shared']}), "
        f"total={total_jobs} jobs @ {sec_per_job}s/job -> est ~{manifest['est_wall_min_per_worker']} min/worker",
        flush=True,
    )
    return manifest


def replay_internal_nodes(pz: Any, prog: list) -> set[int]:
    regs = list(pz.starting_values) + [0] * (pz.registers - len(pz.starting_values))
    vals = set(pz.starting_values)
    for op, i, j, d in prog:
        a, b = regs[i], regs[j]
        v = a + b if op == "+" else a - b if op == "-" else a * b if op == "*" else a // b
        regs[d] = v
        vals.add(v)
    return vals - set(pz.targets) - set(pz.starting_values)


def finalize_sweep() -> int:
    quota_after = get_quota_summary()
    print(f"[QUOTA AFTER] GPU used={quota_after['resources']['GPU']['used_hours']}h", flush=True)

    ordered, fam_map, meta = load_cohort_510()
    puzzles = load_puzzles(WORKSPACE_ROOT / "data/puzzles.csv")
    init_map = load_csv_map(INIT_SNAPSHOT_CSV)
    stage_a_cold = load_csv_map(RUN_DIR / "stage_a_cold_all.csv")
    stage_a_warm = load_csv_map(RUN_DIR / "stage_a_warm_all.csv")
    pilot18_map = load_csv_map(PILOT18_BEST_CSV) if PILOT18_BEST_CSV.is_file() else {}

    stage_b_cold: Dict[str, str] = {}
    stage_b_warm: Dict[str, str] = {}
    stage_b_sums = []
    for s in range(3):
        sdir = RUN_DIR / f"stage_b/shard_{s}"
        stage_b_cold.update(load_csv_map(sdir / f"stage_b_cold_s{s}.csv"))
        stage_b_warm.update(load_csv_map(sdir / f"stage_b_warm_s{s}.csv"))
        sp = sdir / f"stage_b_s{s}_summary.json"
        if sp.is_file():
            stage_b_sums.append(json.loads(sp.read_text(encoding="utf-8")))

    screen_rows = {r["id"]: r for r in json.loads((RUN_DIR / "stage_a_screen.json").read_text(encoding="utf-8"))["rows"]}

    best_510_map: Dict[str, str] = {}
    sweep_only_rows = []
    fam_stats: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))

    for pid in ordered:
        pz = puzzles[pid]
        fam = fam_map[pid]
        vi = verify_program(pz, json.loads(init_map[pid]))
        if not vi.valid:
            raise RuntimeError(f"Init invalid on {pid}")

        cands: List[Tuple[str, int, int, str]] = [("init", vi.length, vi.peak_live_regs, init_map[pid])]
        for src_name, mp in [
            ("stage_a_cold", stage_a_cold),
            ("stage_a_warm", stage_a_warm),
            ("stage_b_cold_tw", stage_b_cold),
            ("stage_b_warm_tw", stage_b_warm),
            ("pilot18", pilot18_map),
        ]:
            if pid in mp and mp[pid]:
                vr = verify_program(pz, json.loads(mp[pid]))
                if not vr.valid:
                    raise RuntimeError(f"{src_name} INVALID on {pid}: {vr.error}")
                cands.append((src_name, vr.length, vr.peak_live_regs, mp[pid]))

        # Strictly monotone best (lowest ops, then lowest peak; prefer non-pilot18 on tie if new sweep matched)
        cands.sort(key=lambda x: (x[1], x[2], 1 if x[0] == "pilot18" else 0))
        win_src, win_ops, win_pk, win_prog = cands[0]
        best_510_map[pid] = win_prog

        # Also track sweep-only best (excluding pilot18)
        sw_cands = [c for c in cands if c[0] != "pilot18"]
        sw_cands.sort(key=lambda x: (x[1], x[2]))
        sw_src, sw_ops, sw_pk, _ = sw_cands[0]

        jacc = 1.0
        if win_ops < vi.length:
            si = replay_internal_nodes(pz, json.loads(init_map[pid]))
            sb = replay_internal_nodes(pz, json.loads(win_prog))
            jacc = round(len(si & sb) / max(1, len(si | sb)), 4)

        sr = screen_rows[pid]
        row = {
            "id": pid,
            "family": fam,
            "n_targets": sr["n_targets"],
            "init_ops": vi.length,
            "init_peak": vi.peak_live_regs,
            "cold_ops": sr["cold_ops"],
            "cold_gap": sr["cold_gap"],
            "cold_strategy": sr["cold_strategy"],
            "warm_pre_ops": sr["warm_pre_ops"],
            "warm_injected_hubs": sr["warm_injected_hubs"],
            "stage_b_cold_ops": next((c[1] for c in cands if c[0] == "stage_b_cold_tw"), None),
            "stage_b_warm_ops": next((c[1] for c in cands if c[0] == "stage_b_warm_tw"), None),
            "sweep_only_ops": sw_ops,
            "sweep_only_src": sw_src,
            "sweep_only_delta": sw_ops - vi.length,
            "best_ops": win_ops,
            "best_peak": win_pk,
            "best_src": win_src,
            "delta_vs_init": win_ops - vi.length,
            "jaccard_vs_init": jacc,
        }
        sweep_only_rows.append(row)

        for bucket in (fam, "ALL_510"):
            fam_stats[bucket]["n"] += 1
            fam_stats[bucket]["init"] += vi.length
            fam_stats[bucket]["best"] += win_ops
            fam_stats[bucket]["sweep_only"] += sw_ops
            if win_ops < vi.length:
                fam_stats[bucket]["wins"] += 1
            if sw_ops < vi.length:
                fam_stats[bucket]["sweep_only_wins"] += 1
            if win_src == "stage_b_cold_tw" and win_ops < vi.length:
                fam_stats[bucket]["cold_tw_wins"] += 1
                fam_stats[bucket]["cold_tw_saved"] += (vi.length - win_ops)
            elif win_src == "stage_b_warm_tw" and win_ops < vi.length:
                fam_stats[bucket]["warm_tw_wins"] += 1
                fam_stats[bucket]["warm_tw_saved"] += (vi.length - win_ops)
            elif win_src == "pilot18" and win_ops < vi.length:
                fam_stats[bucket]["pilot18_only_wins"] += 1
                fam_stats[bucket]["pilot18_only_saved"] += (vi.length - win_ops)

    best_510_csv = RUN_DIR / "struct_inv_shared_mult_best.csv"
    write_csv(best_510_csv, ordered, best_510_map)

    # Also emit combined Track B CSV (510 shared+mult + scored_0170 mixed win from Pilot18)
    comb_ids = list(ordered)
    comb_map = dict(best_510_map)
    if "scored_0170" in pilot18_map and "scored_0170" not in comb_map:
        comb_ids.append("scored_0170")
        comb_map["scored_0170"] = pilot18_map["scored_0170"]
    comb_csv = RUN_DIR / "track_b_combined_best.csv"
    write_csv(comb_csv, comb_ids, comb_map)

    wins_sorted = sorted([r for r in sweep_only_rows if r["delta_vs_init"] < 0], key=lambda x: (x["delta_vs_init"], x["id"]))
    out_obj = {
        "batch_id": BATCH_ID,
        "family_stats": {k: dict(v) for k, v in fam_stats.items()},
        "stage_b_summaries": stage_b_sums,
        "quota_after": quota_after,
        "top_wins": wins_sorted[:40],
        "rows": sweep_only_rows,
    }
    (RUN_DIR / "sweep_analysis.json").write_text(json.dumps(out_obj, indent=2) + "\n", encoding="utf-8")

    print("\n=== TASK-128 STRUCT_INV 510-PUZZLE SWEEP RESULTS ===", flush=True)
    for k in ("shared", "multiplicative", "ALL_510"):
        st = fam_stats[k]
        d = st["best"] - st["init"]
        d_sw = st["sweep_only"] - st["init"]
        print(
            f"  {k:15s} (n={st['n']:3d}): init={st['init']} best={st['best']} (delta={d:+d}, wins={st['wins']}/{st['n']}, "
            f"{d/st['n']:+.3f}/pz) | sweep_only={d_sw:+d} ({st['sweep_only_wins']} wins) | "
            f"cold_tw={-st['cold_tw_saved']:+d}({st['cold_tw_wins']}) warm_tw={-st['warm_tw_saved']:+d}({st['warm_tw_wins']}) "
            f"p18_only={-st['pilot18_only_saved']:+d}({st['pilot18_only_wins']})",
            flush=True,
        )
    print(f"\nTop 25 Wins ({len(wins_sorted)} total improved):", flush=True)
    for r in wins_sorted[:25]:
        print(
            f"  {r['id']} ({r['family'][:6]}): {r['init_ops']}->{r['best_ops']} ({r['delta_vs_init']:+d}) "
            f"src={r['best_src']} cold_gap={r['cold_gap']:+d} jacc={r['jaccard_vs_init']:.3f}",
            flush=True,
        )
    print(f"\n[WROTE] {best_510_csv}", flush=True)
    print(f"[WROTE] {comb_csv}", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage-a", action="store_true", help="Run Stage A 510-puzzle fast screen across 3 CPU workers")
    ap.add_argument("--analyze-a", action="store_true", help="Re-analyze already-pulled Stage A outputs")
    ap.add_argument("--stage-b", action="store_true", help="Build Stage B manifest and run gated Triwalk v9 polish across 3 CPU workers")
    ap.add_argument("--pull-b", action="store_true", help="Pull Stage B outputs from all 3 workers and finalize")
    ap.add_argument("--finalize", action="store_true", help="Finalize already-pulled Stage B outputs")
    ap.add_argument("--shared-cold-gate", type=int, default=38)
    ap.add_argument("--mult-cold-gate", type=int, default=30)
    ap.add_argument("--max-cold-jobs", type=int, default=220)
    ap.add_argument("--max-warm-mult-jobs", type=int, default=80)
    ap.add_argument("--max-warm-shared-jobs", type=int, default=0)
    ap.add_argument("--sec-per-job", type=float, default=80.0)
    args = ap.parse_args()

    quota_before = get_quota_summary()
    print(f"[QUOTA BEFORE] GPU used={quota_before['resources']['GPU']['used_hours']}h", flush=True)
    username = get_username()

    if args.stage_a:
        _, _, shards = freeze_init_snapshot()
        dataset_ref = stage_dataset([], "Wave22 struct_inv TASK-128 Stage A 510-puzzle screen")
        launches = []
        for s in range(3):
            info = push_worker(s, WORKER_SLUGS[s], shards[s], dataset_ref, "stage_a", 3600)
            launches.append(info)
        (RUN_DIR / "stage_a_launch.json").write_text(json.dumps(launches, indent=2) + "\n", encoding="utf-8")
        refs = [x["kernel_ref"] for x in launches]
        st = poll_until_done(refs, poll_interval=20)
        for s, kref in enumerate(refs):
            pull_kernel_output(kref, RUN_DIR / f"stage_a/shard_{s}")
        print(f"[STAGE A STATUS] {st}", flush=True)
        if any("COMPLETE" not in v for v in st.values()):
            return 1
        analyze_stage_a()
        return 0

    if args.analyze_a:
        analyze_stage_a()
        return 0

    if args.stage_b:
        manifest = build_stage_b_manifest(
            shared_cold_gate=args.shared_cold_gate,
            mult_cold_gate=args.mult_cold_gate,
            max_cold_jobs=args.max_cold_jobs,
            max_warm_mult_jobs=args.max_warm_mult_jobs,
            max_warm_shared_jobs=args.max_warm_shared_jobs,
            sec_per_job=args.sec_per_job,
        )
        dataset_ref = stage_dataset(
            [
                (RUN_DIR / "stage_b_manifest.json", "stage_b_manifest.json"),
                (RUN_DIR / "stage_b_cold_seeds.csv", "stage_b_cold_seeds.csv"),
                (RUN_DIR / "stage_b_warm_seeds.csv", "stage_b_warm_seeds.csv"),
            ],
            "Wave22 struct_inv TASK-128 Stage B gated TW9 polish",
        )
        launches = []
        for s in range(3):
            sc = manifest["shards"][s]
            ids_all = sc["cold_ids"] + sc["warm_ids"]
            info = push_worker(s, WORKER_SLUGS[s], ids_all, dataset_ref, "stage_b", 18000)
            launches.append(info)
        (RUN_DIR / "stage_b_launch.json").write_text(json.dumps(launches, indent=2) + "\n", encoding="utf-8")
        refs = [x["kernel_ref"] for x in launches]
        st = poll_until_done(refs, poll_interval=30)
        for s, kref in enumerate(refs):
            pull_kernel_output(kref, RUN_DIR / f"stage_b/shard_{s}")
        print(f"[STAGE B STATUS] {st}", flush=True)
        if any("COMPLETE" not in v for v in st.values()):
            return 1
        return finalize_sweep()

    if args.pull_b:
        for s, slug in enumerate(WORKER_SLUGS):
            pull_kernel_output(f"{username}/{slug}", RUN_DIR / f"stage_b/shard_{s}")
        return finalize_sweep()

    if args.finalize:
        return finalize_sweep()

    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
