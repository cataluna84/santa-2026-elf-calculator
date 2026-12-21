#!/usr/bin/env python3
"""TASK-129: Wave 22 Track B — Zero-GPU Deep Continuation Polish (240s) on Fresh
Cold-TW Basins + Warm-Hub-Inject Sweep on 232 `mixed` + Remaining `shared`.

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
import math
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
BATCH_ID = "wave22_struct_inv_deep_mixed"

# STRICT WORKER OWNERSHIP: ONLY cpu-worker-03, cpu-worker-04, cpsat-w20-360-s00
WORKER_SLUGS = [
    "santa-2026-cpu-worker-03",
    "santa-2026-cpu-worker-04",
    "santa-2026-cpsat-w20-360-s00",
]

RUN_DIR = WORKSPACE_ROOT / "runs/wave22_struct_inv_deep_mixed"
SNAP_DIR = WORKSPACE_ROOT / "kaggle_ops/staging/wave22_struct_inv_deep_mixed_snapshot"
GEN_DIR = DEFAULT_GENERATED_DIR / BATCH_ID
HEAD_CSV = WORKSPACE_ROOT / "submissions/cleanroom_wave8_current.csv"
META_JSON = WORKSPACE_ROOT / "benchmarks/scored_metadata.json"

TASK128_DIR = WORKSPACE_ROOT / "runs/wave22_struct_inv_shared_mult_sweep"
TASK128_COMBINED_CSV = TASK128_DIR / "track_b_combined_best.csv"
TASK128_STAGE_A_WARM_CSV = TASK128_DIR / "stage_a_warm_all.csv"
TASK128_STAGE_A_JSON = TASK128_DIR / "stage_a_screen.json"
TASK128_ANALYSIS_JSON = TASK128_DIR / "sweep_analysis.json"
INIT_SNAPSHOT_742_CSV = RUN_DIR / "init_snapshot_742.csv"

DEEP_WORKER_SRC = r'''#!/usr/bin/env python3
"""Remote Kaggle 4-core CPU worker for TASK-129 (Mixed Warm-Inject Screen & Deep+Warm Polish)."""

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
        print("Usage: deep_worker.py <shard_spec.json> <screen_mixed|polish>", file=sys.stderr)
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

    if stage == "screen_mixed":
        all_ids = list(spec["puzzle_ids"])
        ids_file = work_dir / f"mixed_ids_s{shard_idx}.txt"
        ids_file.write_text("\n".join(all_ids) + "\n", encoding="utf-8")
        init_csv = work_dir / "init_snapshot_742.csv"

        si_dir = work_dir / "cpp/struct_inv"
        si_bin = work_dir / "struct_inv"
        build_cmd = [
            "g++", "-O3", "-std=c++20", "-march=native", "-pthread", "-fopenmp",
            "-Wall", "-Wextra", "-Wpedantic", "-Werror",
            "-o", str(si_bin), "main.cpp",
        ]
        b_rc, _, b_dt, b_out, b_err = run_cmd(build_cmd, si_dir, env, 300)
        (output_dir / f"build_screen_mixed_s{shard_idx}.log").write_text(
            f"$ {' '.join(build_cmd)}\nrc={b_rc} dt={b_dt}s\n{b_out}\n{b_err}\n", encoding="utf-8"
        )
        print(f"[Screen Mixed Build s{shard_idx}] rc={b_rc} dt={b_dt}s", flush=True)
        if b_rc != 0:
            print(b_err[-4000:], flush=True)
            raise RuntimeError(f"struct_inv build failed: rc={b_rc}")

        seed = str(29129 + shard_idx * 1000)
        warm_csv = output_dir / f"mixed_warm_s{shard_idx}.csv"
        warm_json = output_dir / f"mixed_warm_s{shard_idx}_stats.json"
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
        (output_dir / f"mixed_warm_s{shard_idx}.log").write_text(
            f"$ {' '.join(cmd_warm)}\nrc={w_rc} to={w_to} dt={w_dt}s\n{w_out}\n{w_err}\n", encoding="utf-8"
        )
        print(f"[Screen Mixed Warm s{shard_idx}] n={len(all_ids)} rc={w_rc} to={w_to} dt={w_dt}s", flush=True)
        print(w_out[-2000:], flush=True)
        if w_rc != 0 or w_to:
            print(w_err[-3000:], flush=True)
            raise RuntimeError(f"Screen Mixed Warm failed: rc={w_rc} to={w_to}")

        summary = {
            "stage": "screen_mixed",
            "shard_index": shard_idx,
            "n_puzzles": len(all_ids),
            "build_dt": b_dt,
            "warm_dt": w_dt,
            "total_wall_sec": round(time.perf_counter() - t_total, 2),
        }
        (output_dir / f"screen_mixed_s{shard_idx}_summary.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )
        print(f"[DONE Screen Mixed s{shard_idx}] wall={summary['total_wall_sec']}s", flush=True)
        return 0

    if stage == "polish":
        manifest = json.loads((work_dir / "polish_manifest.json").read_text(encoding="utf-8"))
        shard_cfg = manifest["shards"][shard_idx]
        part1_ids = list(shard_cfg["part1_ids"])
        part2_mixed_ids = list(shard_cfg["part2_mixed_ids"])
        part2_shared_ids = list(shard_cfg["part2_shared_ids"])
        sec_part1 = float(manifest["sec_part1"])
        sec_part2 = float(manifest["sec_part2"])

        tw_dir = work_dir / "cpp/triwalk_v9"
        tw_bin = work_dir / "triwalk_v9"
        tw_cmd = [
            "g++", "-O3", "-std=c++20", "-march=native", "-fopenmp",
            "-Wall", "-Wextra", "-Wpedantic", "-Werror",
            "-o", str(tw_bin), "triwalk_cli.cpp",
        ]
        b_rc, _, b_dt, b_out, b_err = run_cmd(tw_cmd, tw_dir, env, 300)
        (output_dir / f"build_polish_s{shard_idx}.log").write_text(
            f"$ {' '.join(tw_cmd)}\nrc={b_rc} dt={b_dt}s\n{b_out}\n{b_err}\n", encoding="utf-8"
        )
        print(f"[Polish Build triwalk_v9 s{shard_idx}] rc={b_rc} dt={b_dt}s", flush=True)
        if b_rc != 0:
            print(b_err[-4000:], flush=True)
            raise RuntimeError(f"triwalk_v9 build failed: rc={b_rc}")

        seed_base = 33129 + shard_idx * 1000
        timings = {"build_dt": b_dt}

        def run_tw_arm(arm_name: str, ids: list[str], seed_csv: Path, sec_per_job: float, seed_val: int) -> None:
            if not ids:
                timings[f"{arm_name}_dt"] = 0.0
                return
            id_file = work_dir / f"polish_{arm_name}_ids_s{shard_idx}.txt"
            id_file.write_text("\n".join(ids) + "\n", encoding="utf-8")
            out_csv = output_dir / f"polish_{arm_name}_s{shard_idx}.csv"
            out_tw_dir = output_dir / f"polish_{arm_name}_s{shard_idx}_tw"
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
            (output_dir / f"polish_{arm_name}_s{shard_idx}.log").write_text(
                f"$ {' '.join(cmd)}\nrc={rc} to={to} dt={dt}s\n{out}\n{err}\n", encoding="utf-8"
            )
            print(f"[Polish {arm_name} s{shard_idx}] n={len(ids)} @{sec_per_job}s rc={rc} to={to} dt={dt}s", flush=True)
            print(out[-2000:], flush=True)
            if rc != 0 or to:
                print(err[-3000:], flush=True)
                raise RuntimeError(f"Polish {arm_name} failed: rc={rc} to={to}")
            timings[f"{arm_name}_dt"] = dt

        run_tw_arm("part1_cold240", part1_ids, work_dir / "part1_cold80_seeds.csv", sec_part1, seed_base)
        run_tw_arm("part2_mixed80", part2_mixed_ids, work_dir / "part2_mixed_warm_seeds.csv", sec_part2, seed_base + 300)
        run_tw_arm("part2_shared80", part2_shared_ids, work_dir / "part2_shared_warm_seeds.csv", sec_part2, seed_base + 600)

        summary = {
            "stage": "polish",
            "shard_index": shard_idx,
            "n_part1": len(part1_ids),
            "n_part2_mixed": len(part2_mixed_ids),
            "n_part2_shared": len(part2_shared_ids),
            "sec_part1": sec_part1,
            "sec_part2": sec_part2,
            **timings,
            "total_wall_sec": round(time.perf_counter() - t_total, 2),
        }
        (output_dir / f"polish_s{shard_idx}_summary.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )
        print(f"[DONE Polish s{shard_idx}] wall={summary['total_wall_sec']}s", flush=True)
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


def load_cohort_742() -> Tuple[List[str], Dict[str, str], Dict[str, dict]]:
    meta = json.loads(META_JSON.read_text(encoding="utf-8"))["puzzles"]
    shared_ids = sorted(pid for pid, v in meta.items() if v.get("predicted_family") == "shared")
    mult_ids = sorted(pid for pid, v in meta.items() if v.get("predicted_family") == "multiplicative")
    mixed_ids = sorted(pid for pid, v in meta.items() if v.get("predicted_family") == "mixed")
    assert len(shared_ids) == 281, f"Expected 281 shared, got {len(shared_ids)}"
    assert len(mult_ids) == 229, f"Expected 229 multiplicative, got {len(mult_ids)}"
    assert len(mixed_ids) == 232, f"Expected 232 mixed, got {len(mixed_ids)}"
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


def freeze_init_742() -> Tuple[List[str], Dict[str, str], List[str]]:
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    ordered, fam_map, _ = load_cohort_742()
    head = load_csv_map(HEAD_CSV)
    missing = [pid for pid in ordered if pid not in head]
    if missing:
        raise RuntimeError(f"Missing IDs in {HEAD_CSV}: {missing[:10]}")
    write_csv(INIT_SNAPSHOT_742_CSV, ordered, {pid: head[pid] for pid in ordered})
    mixed_ids = [pid for pid in ordered if fam_map[pid] == "mixed"]
    return ordered, fam_map, mixed_ids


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
    shutil.copy2(INIT_SNAPSHOT_742_CSV, SNAP_DIR / "init_snapshot_742.csv")

    includes = ["cpp", "init_snapshot_742.csv", "deep_worker.py"]
    for src, rel_dst in extra_files:
        dst = SNAP_DIR / rel_dst
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        includes.append(rel_dst)

    runner_p = SNAP_DIR / "deep_worker.py"
    runner_p.write_text(DEEP_WORKER_SRC, encoding="utf-8")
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
        "run_cmd": f"python3 /tmp/santa_work/deep_worker.py {{shard_spec}} {stage}",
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


def cmd_screen_mixed() -> int:
    q0 = get_quota_summary()
    print(f"[QUOTA BEFORE SCREEN-MIXED] GPU used={q0['resources']['GPU']['used_hours']}h", flush=True)

    _, _, mixed_ids = freeze_init_742()
    shards: List[List[str]] = [[], [], []]
    for idx, pid in enumerate(mixed_ids):
        shards[idx % 3].append(pid)

    dataset_ref = stage_dataset([], "TASK-129 Phase 2a: 232 mixed warm_hub_inject screen (0 GPU)")
    pushed = []
    for s in range(3):
        pushed.append(push_worker(s, WORKER_SLUGS[s], shards[s], dataset_ref, "screen_mixed", 1800))

    (RUN_DIR / "screen_mixed_launch.json").write_text(json.dumps(pushed, indent=2) + "\n", encoding="utf-8")
    krefs = [p["kernel_ref"] for p in pushed]
    statuses = poll_until_done(krefs, poll_interval=15)
    for kref, st in statuses.items():
        if "COMPLETE" not in st:
            raise RuntimeError(f"Screen mixed worker failed: {kref} -> {st}")

    for s, kref in enumerate(krefs):
        pull_kernel_output(kref, RUN_DIR / f"screen_mixed/shard_{s}")

    # Analyze & verify all 232 mixed warm_inject results
    _, _, meta = load_cohort_742()
    puzzles = load_puzzles(WORKSPACE_ROOT / "data/puzzles.csv")
    init_map = load_csv_map(INIT_SNAPSHOT_742_CSV)
    warm_map: Dict[str, str] = {}
    warm_stats: Dict[str, dict] = {}
    shard_sums = []

    for s in range(3):
        sdir = RUN_DIR / f"screen_mixed/shard_{s}"
        warm_map.update(load_csv_map(sdir / f"mixed_warm_s{s}.csv"))
        sp = sdir / f"mixed_warm_s{s}_stats.json"
        if sp.is_file():
            for rec in json.loads(sp.read_text(encoding="utf-8")).get("puzzles", []):
                warm_stats[rec["id"]] = rec
        ss = sdir / f"screen_mixed_s{s}_summary.json"
        if ss.is_file():
            shard_sums.append(json.loads(ss.read_text(encoding="utf-8")))

    write_csv(RUN_DIR / "mixed_warm_all.csv", mixed_ids, warm_map)

    rows = []
    direct_wins = 0
    for pid in mixed_ids:
        pz = puzzles[pid]
        vi = verify_program(pz, json.loads(init_map[pid]))
        vw = verify_program(pz, json.loads(warm_map[pid]))
        if not (vi.valid and vw.valid):
            raise RuntimeError(f"Mixed screen INVALID on {pid}: init={vi.valid} warm={vw.valid} ({vw.error})")
        ws = warm_stats.get(pid, {})
        wgap = vw.length - vi.length
        if wgap < 0:
            direct_wins += 1
        n_t = int(meta[pid]["n_targets"])
        mode_detail = ws.get("warm_mode_detail", "")
        distinct = (warm_map[pid] != init_map[pid])
        eligible = distinct and vw.peak_live_regs <= 48 and (
            wgap <= 6 or ("sout_joint" in mode_detail and wgap <= 12)
        )
        rows.append({
            "id": pid,
            "n_targets": n_t,
            "init_ops": vi.length,
            "init_peak": vi.peak_live_regs,
            "init_ops_per_t": round(vi.length / max(1, n_t), 4),
            "warm_pre_ops": vw.length,
            "warm_pre_peak": vw.peak_live_regs,
            "warm_gap": wgap,
            "warm_missing_hubs": ws.get("warm_missing_hubs", 0),
            "warm_injected_hubs": ws.get("warm_injected_hubs", 0),
            "warm_targets_rewired": ws.get("warm_targets_rewired", 0),
            "warm_mode_detail": mode_detail,
            "warm_distinct": distinct,
            "eligible": eligible,
        })

    n_distinct = sum(1 for r in rows if r["warm_distinct"])
    n_elig = sum(1 for r in rows if r["eligible"])
    n_sout = sum(1 for r in rows if r["eligible"] and "sout_joint" in r["warm_mode_detail"])
    n_gap6 = sum(1 for r in rows if r["eligible"] and r["warm_gap"] <= 6)

    out = {
        "batch_id": BATCH_ID,
        "total_mixed": len(rows),
        "direct_warm_wins": direct_wins,
        "n_distinct": n_distinct,
        "n_eligible": n_elig,
        "n_eligible_gap6": n_gap6,
        "n_eligible_sout_joint": n_sout,
        "shard_summaries": shard_sums,
        "rows": rows,
    }
    (RUN_DIR / "mixed_warm_screen.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")

    q1 = get_quota_summary()
    print(f"\n=== MIXED WARM-HUB-INJECT SCREEN SUMMARY (232/232 VALID) ===", flush=True)
    print(f"GPU used={q1['resources']['GPU']['used_hours']}h | direct_wins={direct_wins}", flush=True)
    print(f"distinct={n_distinct} | eligible={n_elig} (gap<=6: {n_gap6}, sout_joint<=12: {n_sout})", flush=True)
    for r in sorted([x for x in rows if x["eligible"]], key=lambda x: (x["warm_gap"], -x["warm_injected_hubs"], -x["init_ops_per_t"]))[:15]:
        print(
            f"  {r['id']}: init={r['init_ops']} warm={r['warm_pre_ops']} (gap={r['warm_gap']:+d}, pk={r['warm_pre_peak']}) "
            f"hubs={r['warm_injected_hubs']} rewired={r['warm_targets_rewired']} mode={r['warm_mode_detail']}",
            flush=True,
        )
    return 0


def build_polish_manifest(
    max_near_misses: int,
    sec_part1: float,
    sec_part2: float,
    target_wall_min: float,
) -> dict:
    puzzles = load_puzzles(WORKSPACE_ROOT / "data/puzzles.csv")
    init_map = load_csv_map(INIT_SNAPSHOT_742_CSV)
    an128 = json.loads(TASK128_ANALYSIS_JSON.read_text(encoding="utf-8"))
    sc128 = json.loads(TASK128_STAGE_A_JSON.read_text(encoding="utf-8"))
    mx_scr = json.loads((RUN_DIR / "mixed_warm_screen.json").read_text(encoding="utf-8"))

    # Load ALL saved 80s Stage B Cold-TW DAGs from TASK-128
    cold80_map: Dict[str, str] = {}
    for s in range(3):
        cold80_map.update(load_csv_map(TASK128_DIR / f"stage_b/shard_{s}/stage_b_cold_s{s}.csv"))

    # Part 1a: All 39 Cold-TW winners
    part1_winners = []
    part1_near = []
    for r in an128["rows"]:
        c_ops = r["stage_b_cold_ops"]
        if c_ops is None:
            continue
        pid = r["id"]
        gap = c_ops - r["init_ops"]
        pz = puzzles[pid]
        s0 = replay_internal_nodes(pz, json.loads(init_map[pid]))
        sc = replay_internal_nodes(pz, json.loads(cold80_map[pid]))
        jacc = round(len(s0 & sc) / max(1, len(s0 | sc)), 4)
        rec = {
            "id": pid,
            "family": r["family"],
            "init_ops": r["init_ops"],
            "cold80_ops": c_ops,
            "cold80_gap": gap,
            "cold80_jaccard": jacc,
            "bucket": "winner" if gap < 0 else "near_miss",
        }
        if gap < 0:
            part1_winners.append(rec)
        elif 0 <= gap <= 4:
            part1_near.append(rec)

    part1_winners.sort(key=lambda x: (x["cold80_gap"], x["cold80_jaccard"], x["id"]))
    part1_near.sort(key=lambda x: (x["cold80_gap"], x["cold80_jaccard"], x["id"]))
    part1_near_sel = part1_near[:max_near_misses]
    part1_all = part1_winners + part1_near_sel
    part1_ids = [r["id"] for r in part1_all]

    # Part 2a: ALL eligible distinct mixed warm-injected DAGs
    mixed_warm_map = load_csv_map(RUN_DIR / "mixed_warm_all.csv")
    mixed_elig = [r for r in mx_scr["rows"] if r["eligible"]]
    mixed_elig.sort(key=lambda r: (r["warm_gap"] >= 0, -r["warm_injected_hubs"], -r["init_ops_per_t"], r["warm_gap"], r["id"]))
    part2_mixed_ids = [r["id"] for r in mixed_elig]

    # Compute remaining wall budget for untested shared warm-inject candidates
    # Overhead: ~1.5 min build + 1.0 min safety margin = 2.5 min
    p1_per_worker = math.ceil(len(part1_ids) / 3)
    p1_waves = math.ceil(p1_per_worker / 4)
    p1_wall_min = (p1_waves * sec_part1) / 60.0

    m_per_worker = math.ceil(len(part2_mixed_ids) / 3)
    m_waves = math.ceil(m_per_worker / 4) if m_per_worker > 0 else 0
    m_wall_min = (m_waves * sec_part2) / 60.0

    rem_min = max(0.0, target_wall_min - 2.5 - p1_wall_min - m_wall_min)
    s_waves = int(math.floor((rem_min * 60.0) / sec_part2))
    max_shared_warm = s_waves * 4 * 3

    tested_warm_128 = {r["id"] for r in an128["rows"] if r["stage_b_warm_ops"] is not None}
    untested_shared = [
        r for r in sc128["rows"]
        if r["family"] == "shared"
        and r["init_ops"] >= 40
        and r.get("warm_distinct")
        and r["warm_gap"] <= 6
        and r["id"] not in tested_warm_128
    ]
    untested_shared.sort(key=lambda r: (-r["warm_injected_hubs"], -r["init_ops_per_t"], r["warm_gap"], r["id"]))
    shared_sel = untested_shared[:max_shared_warm]
    part2_shared_ids = [r["id"] for r in shared_sel]

    shared_warm_map = load_csv_map(TASK128_STAGE_A_WARM_CSV)

    # Write exact seed CSVs
    write_csv(RUN_DIR / "part1_cold80_seeds.csv", part1_ids, cold80_map)
    write_csv(RUN_DIR / "part2_mixed_warm_seeds.csv", part2_mixed_ids, mixed_warm_map)
    write_csv(RUN_DIR / "part2_shared_warm_seeds.csv", part2_shared_ids, shared_warm_map)

    # Round-robin balance across 3 workers
    shards = [{"shard_index": i, "worker_slug": WORKER_SLUGS[i], "part1_ids": [], "part2_mixed_ids": [], "part2_shared_ids": []} for i in range(3)]
    for idx, pid in enumerate(part1_ids):
        shards[idx % 3]["part1_ids"].append(pid)
    for idx, pid in enumerate(part2_mixed_ids):
        shards[idx % 3]["part2_mixed_ids"].append(pid)
    for idx, pid in enumerate(part2_shared_ids):
        shards[idx % 3]["part2_shared_ids"].append(pid)

    est_per_worker = []
    for sh in shards:
        w1 = math.ceil(len(sh["part1_ids"]) / 4) * sec_part1 if sh["part1_ids"] else 0.0
        w2 = math.ceil(len(sh["part2_mixed_ids"]) / 4) * sec_part2 if sh["part2_mixed_ids"] else 0.0
        w3 = math.ceil(len(sh["part2_shared_ids"]) / 4) * sec_part2 if sh["part2_shared_ids"] else 0.0
        est_per_worker.append(round((w1 + w2 + w3 + 90.0) / 60.0, 2))

    manifest = {
        "batch_id": BATCH_ID,
        "sec_part1": sec_part1,
        "sec_part2": sec_part2,
        "target_wall_min": target_wall_min,
        "n_part1_winners": len(part1_winners),
        "n_part1_near_misses": len(part1_near_sel),
        "n_part1_total": len(part1_ids),
        "n_part2_mixed": len(part2_mixed_ids),
        "n_part2_shared": len(part2_shared_ids),
        "n_untested_shared_available": len(untested_shared),
        "est_wall_min_per_worker": est_per_worker,
        "part1_records": part1_all,
        "part2_mixed_ids": part2_mixed_ids,
        "part2_shared_ids": part2_shared_ids,
        "shards": shards,
    }
    (RUN_DIR / "polish_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(
        f"[POLISH MANIFEST] Part1={len(part1_ids)} ({len(part1_winners)} winners + {len(part1_near_sel)} near-misses) @{sec_part1}s | "
        f"Part2_mixed={len(part2_mixed_ids)} @{sec_part2}s | "
        f"Part2_shared={len(part2_shared_ids)}/{len(untested_shared)} @{sec_part2}s | "
        f"est_wall_min={est_per_worker}",
        flush=True,
    )
    return manifest


def cmd_launch_polish(max_near_misses: int, sec_part1: float, sec_part2: float, target_wall_min: float, dry_run: bool) -> int:
    manifest = build_polish_manifest(max_near_misses, sec_part1, sec_part2, target_wall_min)
    if dry_run:
        return 0

    q0 = get_quota_summary()
    print(f"[QUOTA BEFORE POLISH] GPU used={q0['resources']['GPU']['used_hours']}h", flush=True)

    dataset_ref = stage_dataset(
        [
            (RUN_DIR / "polish_manifest.json", "polish_manifest.json"),
            (RUN_DIR / "part1_cold80_seeds.csv", "part1_cold80_seeds.csv"),
            (RUN_DIR / "part2_mixed_warm_seeds.csv", "part2_mixed_warm_seeds.csv"),
            (RUN_DIR / "part2_shared_warm_seeds.csv", "part2_shared_warm_seeds.csv"),
        ],
        f"TASK-129 Polish: {manifest['n_part1_total']}x{int(sec_part1)}s cold-cont + {manifest['n_part2_mixed']} mixed + {manifest['n_part2_shared']} shared warm (0 GPU)",
    )

    pushed = []
    for s in range(3):
        sh = manifest["shards"][s]
        all_ids = sh["part1_ids"] + sh["part2_mixed_ids"] + sh["part2_shared_ids"]
        pushed.append(push_worker(s, WORKER_SLUGS[s], all_ids, dataset_ref, "polish", 5400))

    (RUN_DIR / "polish_launch.json").write_text(json.dumps(pushed, indent=2) + "\n", encoding="utf-8")
    return 0


def cmd_wait_polish() -> int:
    pushed = json.loads((RUN_DIR / "polish_launch.json").read_text(encoding="utf-8"))
    krefs = [p["kernel_ref"] for p in pushed]
    statuses = poll_until_done(krefs, poll_interval=30)
    for kref, st in statuses.items():
        if "COMPLETE" not in st:
            raise RuntimeError(f"Polish worker failed: {kref} -> {st}")

    for s, kref in enumerate(krefs):
        pull_kernel_output(kref, RUN_DIR / f"polish/shard_{s}")
    return 0


def cmd_polish(max_near_misses: int, sec_part1: float, sec_part2: float, target_wall_min: float, dry_run: bool) -> int:
    rc = cmd_launch_polish(max_near_misses, sec_part1, sec_part2, target_wall_min, dry_run)
    if rc != 0 or dry_run:
        return rc
    return cmd_wait_polish()


def cmd_finalize() -> int:
    q_after = get_quota_summary()
    print(f"[QUOTA AFTER TASK-129] GPU used={q_after['resources']['GPU']['used_hours']}h", flush=True)

    ordered, fam_map, meta = load_cohort_742()
    puzzles = load_puzzles(WORKSPACE_ROOT / "data/puzzles.csv")
    init_map = load_csv_map(INIT_SNAPSHOT_742_CSV)
    t128_map = load_csv_map(TASK128_COMBINED_CSV)
    mixed_warm_pre = load_csv_map(RUN_DIR / "mixed_warm_all.csv")
    manifest = json.loads((RUN_DIR / "polish_manifest.json").read_text(encoding="utf-8"))
    p1_meta = {r["id"]: r for r in manifest["part1_records"]}

    p1_out: Dict[str, str] = {}
    p2_mixed_out: Dict[str, str] = {}
    p2_shared_out: Dict[str, str] = {}
    shard_sums = []
    for s in range(3):
        sdir = RUN_DIR / f"polish/shard_{s}"
        p1_out.update(load_csv_map(sdir / f"polish_part1_cold240_s{s}.csv"))
        p2_mixed_out.update(load_csv_map(sdir / f"polish_part2_mixed80_s{s}.csv"))
        p2_shared_out.update(load_csv_map(sdir / f"polish_part2_shared80_s{s}.csv"))
        sp = sdir / f"polish_s{s}_summary.json"
        if sp.is_file():
            shard_sums.append(json.loads(sp.read_text(encoding="utf-8")))

    best_742_map: Dict[str, str] = {}
    rows = []

    # Detailed attribution counters
    p1_win_cont_count = 0
    p1_win_cont_ops = 0
    p1_near_flip_count = 0
    p1_near_flip_ops = 0
    p2_mixed_win_count = 0
    p2_mixed_win_ops = 0
    p2_shared_win_count = 0
    p2_shared_win_ops = 0

    for pid in ordered:
        pz = puzzles[pid]
        fam = fam_map[pid]
        vi = verify_program(pz, json.loads(init_map[pid]))
        if not vi.valid:
            raise RuntimeError(f"Init invalid on {pid}")

        # Baseline before TASK-129 = monotone best of init and TASK-128 combined
        base_src = "init"
        base_ops = vi.length
        base_pk = vi.peak_live_regs
        base_prog = init_map[pid]
        if pid in t128_map:
            v128 = verify_program(pz, json.loads(t128_map[pid]))
            if not v128.valid:
                raise RuntimeError(f"TASK-128 invalid on {pid}: {v128.error}")
            if (v128.length, v128.peak_live_regs) < (base_ops, base_pk):
                base_src = "task128"
                base_ops = v128.length
                base_pk = v128.peak_live_regs
                base_prog = t128_map[pid]

        cands: List[Tuple[str, int, int, str]] = [(base_src, base_ops, base_pk, base_prog)]
        arm_ops: Dict[str, int | None] = {
            "part1_cold240": None,
            "mixed_warm_pre": None,
            "part2_mixed80": None,
            "part2_shared80": None,
        }
        for arm_name, mp in [
            ("part1_cold240", p1_out),
            ("mixed_warm_pre", mixed_warm_pre),
            ("part2_mixed80", p2_mixed_out),
            ("part2_shared80", p2_shared_out),
        ]:
            if pid in mp and mp[pid]:
                vr = verify_program(pz, json.loads(mp[pid]))
                if not vr.valid:
                    raise RuntimeError(f"{arm_name} INVALID on {pid}: {vr.error}")
                arm_ops[arm_name] = vr.length
                cands.append((arm_name, vr.length, vr.peak_live_regs, mp[pid]))

        # Strictly monotone best: lowest ops, lowest peak, prefer existing base on exact tie
        cands.sort(key=lambda x: (x[1], x[2], 0 if x[0] == base_src else 1))
        win_src, win_ops, win_pk, win_prog = cands[0]
        best_742_map[pid] = win_prog

        inc_delta = win_ops - base_ops  # <= 0 incremental over TASK-128
        cum_delta = win_ops - vi.length  # <= 0 cumulative vs frozen 138,983 head

        jacc_vs_head = 1.0
        if cum_delta < 0:
            s0 = replay_internal_nodes(pz, json.loads(init_map[pid]))
            sb = replay_internal_nodes(pz, json.loads(win_prog))
            jacc_vs_head = round(len(s0 & sb) / max(1, len(s0 | sb)), 4)

        p1_bucket = p1_meta[pid]["bucket"] if pid in p1_meta else None
        if inc_delta < 0:
            if win_src == "part1_cold240":
                if p1_bucket == "winner":
                    p1_win_cont_count += 1
                    p1_win_cont_ops += -inc_delta
                else:
                    p1_near_flip_count += 1
                    p1_near_flip_ops += -inc_delta
            elif win_src in ("part2_mixed80", "mixed_warm_pre"):
                p2_mixed_win_count += 1
                p2_mixed_win_ops += -inc_delta
            elif win_src == "part2_shared80":
                p2_shared_win_count += 1
                p2_shared_win_ops += -inc_delta

        rows.append({
            "id": pid,
            "family": fam,
            "init_ops": vi.length,
            "base128_ops": base_ops,
            "base128_src": base_src,
            "p1_bucket": p1_bucket,
            "p1_cold80_ops": p1_meta[pid]["cold80_ops"] if pid in p1_meta else None,
            "part1_cold240_ops": arm_ops["part1_cold240"],
            "mixed_warm_pre_ops": arm_ops["mixed_warm_pre"],
            "part2_mixed80_ops": arm_ops["part2_mixed80"],
            "part2_shared80_ops": arm_ops["part2_shared80"],
            "best_ops": win_ops,
            "best_peak": win_pk,
            "best_src": win_src,
            "inc_delta_vs_128": inc_delta,
            "cum_delta_vs_head": cum_delta,
            "jaccard_vs_head": jacc_vs_head,
        })

    out_csv = RUN_DIR / "track_b_wave22_all_best.csv"
    write_csv(out_csv, ordered, best_742_map)

    inc_total = sum(r["inc_delta_vs_128"] for r in rows)
    inc_wins = sum(1 for r in rows if r["inc_delta_vs_128"] < 0)
    cum_total = sum(r["cum_delta_vs_head"] for r in rows)
    cum_wins = sum(1 for r in rows if r["cum_delta_vs_head"] < 0)

    by_fam = {}
    for fam in ("shared", "multiplicative", "mixed"):
        fr = [r for r in rows if r["family"] == fam]
        by_fam[fam] = {
            "n": len(fr),
            "init_ops": sum(r["init_ops"] for r in fr),
            "base128_ops": sum(r["base128_ops"] for r in fr),
            "best_ops": sum(r["best_ops"] for r in fr),
            "inc_delta": sum(r["inc_delta_vs_128"] for r in fr),
            "inc_wins": sum(1 for r in fr if r["inc_delta_vs_128"] < 0),
            "cum_delta": sum(r["cum_delta_vs_head"] for r in fr),
            "cum_wins": sum(1 for r in fr if r["cum_delta_vs_head"] < 0),
        }

    summary = {
        "batch_id": BATCH_ID,
        "gpu_used_hours": q_after["resources"]["GPU"]["used_hours"],
        "total_puzzles": len(rows),
        "incremental_vs_task128": {
            "delta_ops": inc_total,
            "n_improved": inc_wins,
            "part1_winner_continuations": {"count": p1_win_cont_count, "ops_saved": p1_win_cont_ops},
            "part1_flipped_near_misses": {"count": p1_near_flip_count, "ops_saved": p1_near_flip_ops},
            "part2_mixed_warm_wins": {"count": p2_mixed_win_count, "ops_saved": p2_mixed_win_ops},
            "part2_shared_warm_wins": {"count": p2_shared_win_count, "ops_saved": p2_shared_win_ops},
        },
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
    (RUN_DIR / "deep_mixed_analysis.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print("\n=== TASK-129 FINALIZED RESULTS (742/742 VALID, 0 REGRESSIONS) ===", flush=True)
    print(f"Incremental over TASK-128: {inc_total:+d} ops across {inc_wins} puzzles", flush=True)
    print(f"  Part 1a (39 winner continuations @240s): -{p1_win_cont_ops} ops ({p1_win_cont_count} puzzles)", flush=True)
    print(f"  Part 1b (flipped near-misses @240s):     -{p1_near_flip_ops} ops ({p1_near_flip_count} puzzles)", flush=True)
    print(f"  Part 2a (mixed warm-hub-inject @80s):    -{p2_mixed_win_ops} ops ({p2_mixed_win_count} puzzles)", flush=True)
    print(f"  Part 2b (shared warm-hub-inject @80s):   -{p2_shared_win_ops} ops ({p2_shared_win_count} puzzles)", flush=True)
    print(f"Cumulative Track B vs 138,983 head: {cum_total:+d} ops across {cum_wins} / 742 puzzles", flush=True)
    for fam, d in by_fam.items():
        print(f"  {fam:14s}: init={d['init_ops']:6d} -> best={d['best_ops']:6d} | inc={d['inc_delta']:+4d} ({d['inc_wins']:2d}w) | cum={d['cum_delta']:+4d} ({d['cum_wins']:2d}w)", flush=True)

    print("\nTop 20 incremental wins in TASK-129:", flush=True)
    inc_rows = sorted([r for r in rows if r["inc_delta_vs_128"] < 0], key=lambda r: (r["inc_delta_vs_128"], r["cum_delta_vs_head"], r["id"]))
    for r in inc_rows[:20]:
        print(
            f"  {r['id']} ({r['family'][:6]:6s}): head={r['init_ops']:3d} base128={r['base128_ops']:3d} -> best={r['best_ops']:3d} "
            f"(inc={r['inc_delta_vs_128']:+3d}, cum={r['cum_delta_vs_head']:+3d}) src={r['best_src']} ({r['p1_bucket'] or '-'}) J={r['jaccard_vs_head']:.3f}",
            flush=True,
        )
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cmd", choices=["screen-mixed", "polish", "launch-polish", "wait-polish", "finalize"], required=True)
    ap.add_argument("--max-near-misses", type=int, default=45)
    ap.add_argument("--sec-part1", type=float, default=240.0)
    ap.add_argument("--sec-part2", type=float, default=80.0)
    ap.add_argument("--target-wall-min", type=float, default=60.0)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    if args.cmd == "screen-mixed":
        return cmd_screen_mixed()
    if args.cmd == "launch-polish":
        return cmd_launch_polish(args.max_near_misses, args.sec_part1, args.sec_part2, args.target_wall_min, args.dry_run)
    if args.cmd == "wait-polish":
        return cmd_wait_polish()
    if args.cmd == "polish":
        return cmd_polish(args.max_near_misses, args.sec_part1, args.sec_part2, args.target_wall_min, args.dry_run)
    if args.cmd == "finalize":
        return cmd_finalize()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
