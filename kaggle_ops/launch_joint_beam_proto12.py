#!/usr/bin/env python3
"""TASK-107: Stage clean-room cpp/joint_beam_synth/ + cpp/triwalk_v9/ into PRIVATE
Kaggle dataset cataluna84/santa-2026-joint-beam-dev and launch EXACTLY 2 strictly PRIVATE
Kaggle 4-core CPU shards (cataluna84/santa-2026-cpu-worker-01 and -02 ONLY,
is_private=True, enable_gpu=False, enable_tpu=False, enable_internet=False,
0.000h GPU quota, ZERO local compute).

12 stratified puzzles across independent (4), mixed (4), shared (4):
  Shard 0 (worker-01): scored_0139 (ind 40b), scored_0001 (ind 50b),
                       scored_0531 (mix 55b), scored_0692 (mix 59b),
                       scored_0383 (shr 50b), scored_0162 (shr 59b)
  Shard 1 (worker-02): scored_0002 (ind 60b), scored_0331 (ind 60b),
                       scored_0012 (mix 50b), scored_0815 (mix 60b),
                       scored_0006 (shr 53b), scored_0361 (shr 60b)
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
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

DATASET_SLUG = "santa-2026-joint-beam-dev"
DATASET_TITLE = "Santa 2026 Joint Beam Dev"
BATCH_ID = "joint_beam_proto12"

# STRICT CONCURRENCY GUARDRAIL: ONLY worker-01 and worker-02 (TASK-106 uses 03, 04, cpsat)
WORKER_SLUGS = [
    "santa-2026-cpu-worker-01",
    "santa-2026-cpu-worker-02",
]

SHARD_IDS: List[List[str]] = [
    ["scored_0139", "scored_0001", "scored_0531", "scored_0692", "scored_0383", "scored_0162"],
    ["scored_0002", "scored_0331", "scored_0012", "scored_0815", "scored_0006", "scored_0361"],
]

FAMILY_MAP: Dict[str, str] = {
    "scored_0139": "independent", "scored_0001": "independent",
    "scored_0002": "independent", "scored_0331": "independent",
    "scored_0531": "mixed",       "scored_0012": "mixed",
    "scored_0692": "mixed",       "scored_0815": "mixed",
    "scored_0383": "shared",      "scored_0006": "shared",
    "scored_0162": "shared",      "scored_0361": "shared",
}

BAND_MAP: Dict[str, str] = {
    "scored_0139": "40-45b", "scored_0001": "46-55b",
    "scored_0002": "56-60b", "scored_0331": "56-60b",
    "scored_0531": "46-55b", "scored_0012": "46-55b",
    "scored_0692": "56-60b", "scored_0815": "56-60b",
    "scored_0383": "46-55b", "scored_0006": "46-55b",
    "scored_0162": "56-60b", "scored_0361": "56-60b",
}

RUN_DIR = WORKSPACE_ROOT / "runs/kaggle_joint_beam_proto12"
SNAP_DIR = WORKSPACE_ROOT / "kaggle_ops/staging/joint_beam_proto12_snapshot"
GEN_DIR = DEFAULT_GENERATED_DIR / BATCH_ID

WORKER_RUNNER_SRC = r'''#!/usr/bin/env python3
"""Remote Kaggle 4-core CPU worker for TASK-107 Multi-Target Joint Residual-Bit-Mass Beam Synth."""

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
        hdr = next(r, None)
        if not hdr:
            return out
        for row in r:
            if len(row) >= 2 and row[0].strip():
                out[row[0].strip()] = row[1].strip()
    return out


def write_csv_ordered(dst: Path, ids: list[str], mp: dict[str, str]) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    with dst.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["id", "program"])
        for pid in ids:
            w.writerow([pid, mp[pid]])


def main() -> int:
    t_total = time.perf_counter()
    if len(sys.argv) < 2:
        print("Usage: joint_beam_worker.py <shard_spec.json>", file=sys.stderr)
        return 2

    spec = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    shard_idx = int(spec["shard_index"])
    all_ids = list(spec["puzzle_ids"])
    work_dir = Path(spec["work_dir"])
    output_dir = Path(spec["output_dir"])
    threads = int(spec.get("threads", 4))
    puzzles_csv = find_puzzles_csv(spec.get("puzzles_csv"))
    output_dir.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = str(threads)

    jbs_dir = work_dir / "cpp/joint_beam_synth"
    tw9_dir = work_dir / "cpp/triwalk_v9"
    jbs_bin = work_dir / "joint_beam_synth"
    asan_bin = work_dir / "test_joint_beam_synth_asan"
    tw9_bin = work_dir / "triwalk_v9"

    # =========================================================================
    # Stage 0: 0-warning compilation + ASan+UBSan unit tests (fail-fast!)
    # =========================================================================
    build_logs = []
    jbs_cmd = [
        "g++", "-O3", "-std=c++20", "-march=native", "-pthread", "-fopenmp",
        "-Wall", "-Wextra", "-Wpedantic", "-Werror",
        "-o", str(jbs_bin), "main.cpp",
    ]
    jbs_rc, _, jbs_dt, jbs_out, jbs_err = run_cmd(jbs_cmd, jbs_dir, env, 300)
    build_logs.append(f"$ {' '.join(jbs_cmd)}\nrc={jbs_rc} dt={jbs_dt}s\n{jbs_out}\n{jbs_err}\n")

    asan_cmd = [
        "g++", "-O1", "-g", "-std=c++20", "-pthread", "-fopenmp",
        "-fsanitize=address,undefined", "-fno-omit-frame-pointer",
        "-Wall", "-Wextra", "-Wpedantic", "-Werror",
        "-o", str(asan_bin), "test_joint_beam_synth.cpp",
    ]
    asan_rc, _, asan_dt, asan_out, asan_err = run_cmd(asan_cmd, jbs_dir, env, 300)
    build_logs.append(f"$ {' '.join(asan_cmd)}\nrc={asan_rc} dt={asan_dt}s\n{asan_out}\n{asan_err}\n")

    tw9_cmd = [
        "g++", "-O3", "-std=c++20", "-march=native", "-fopenmp", "-pthread",
        "-Wall", "-Wextra", "-Wpedantic", "-Werror",
        "-o", str(tw9_bin), "triwalk_cli.cpp",
    ]
    tw9_rc, _, tw9_dt, tw9_out, tw9_err = run_cmd(tw9_cmd, tw9_dir, env, 300)
    build_logs.append(f"$ {' '.join(tw9_cmd)}\nrc={tw9_rc} dt={tw9_dt}s\n{tw9_out}\n{tw9_err}\n")

    (output_dir / f"build_s{shard_idx}.log").write_text("\n".join(build_logs), encoding="utf-8")
    print(f"[Stage 0 Build s{shard_idx}] jbs={jbs_rc}({jbs_dt}s) asan={asan_rc}({asan_dt}s) tw9={tw9_rc}({tw9_dt}s)", flush=True)
    if jbs_rc != 0 or asan_rc != 0 or tw9_rc != 0:
        print("\n".join(build_logs)[-5000:], flush=True)
        raise RuntimeError(f"Build failed: jbs={jbs_rc} asan={asan_rc} tw9={tw9_rc}")

    t_rc, t_to, t_dt, t_out, t_err = run_cmd([str(asan_bin)], work_dir, env, 300)
    (output_dir / f"asan_test_s{shard_idx}.log").write_text(
        f"rc={t_rc} to={t_to} dt={t_dt}s\n{t_out}\n{t_err}\n", encoding="utf-8"
    )
    print(f"[Stage 0 ASan+UBSan s{shard_idx}] rc={t_rc} to={t_to} dt={t_dt}s\n{t_out}", flush=True)
    if t_rc != 0 or t_to:
        print(t_err[-3000:], flush=True)
        raise RuntimeError(f"ASan+UBSan tests failed: rc={t_rc} to={t_to}")

    # =========================================================================
    # Stage 1: Cold Joint-Beam Synthesis (BOTH modes: add_mul_joint + deep_hub_bonus)
    # =========================================================================
    ids_csv_arg = ",".join(all_ids)
    cold_csv = output_dir / f"cold_s{shard_idx}.csv"
    cold_json = output_dir / f"cold_s{shard_idx}_stats.json"
    cold_cmd = [
        str(jbs_bin),
        "--puzzles", str(puzzles_csv),
        "--ids", ids_csv_arg,
        "--mode", "both",
        "--beam-width", "32",
        "--active-cap", "44",
        "--max-steps", "520",
        "--seconds-per-puzzle", "110",
        "--threads", str(threads),
        "--seed", str(10701 + shard_idx * 100),
        "--out-csv", str(cold_csv),
        "--out-json", str(cold_json),
    ]
    c_rc, c_to, c_dt, c_out, c_err = run_cmd(cold_cmd, work_dir, env, 1500)
    (output_dir / f"cold_s{shard_idx}.log").write_text(
        f"$ {' '.join(cold_cmd)}\nrc={c_rc} to={c_to} dt={c_dt}s\n{c_out}\n{c_err}\n",
        encoding="utf-8",
    )
    print(f"[Stage 1 Cold s{shard_idx}] rc={c_rc} to={c_to} dt={c_dt}s\n{c_out}", flush=True)
    if c_rc != 0 or c_to:
        print(c_err[-3000:], flush=True)
        raise RuntimeError(f"Cold synthesis failed: rc={c_rc} to={c_to}")

    # =========================================================================
    # Stage 2: Cold + 60s Triwalk v9 Basin Quality Check
    # =========================================================================
    le45_ids = [pid for pid in all_ids if pid == "scored_0139"]
    ge46_ids = [pid for pid in all_ids if pid != "scored_0139"]
    tw9_merged: dict[str, str] = {}
    tw9_logs = []
    tw9_all_rc = 0
    t_tw0 = time.perf_counter()

    for tag, sub_ids, extra_flags in [
        ("le45", le45_ids, ["--no-17d", "--no-move18"]),
        ("ge46", ge46_ids, [
            "--no-17d", "--no-17e", "--no-move18", "--no-hub-insert",
            "--no-mitm3", "--no-internal-lll", "--no-midtree-rr", "--soft-reg-cap", "52",
        ]),
    ]:
        if not sub_ids:
            continue
        sub_csv = work_dir / f"tw9_s{shard_idx}_{tag}.csv"
        sub_dir = work_dir / f"tw9_s{shard_idx}_{tag}_dir"
        sub_dir.mkdir(parents=True, exist_ok=True)
        cmd = [
            str(tw9_bin),
            "--puzzles", str(puzzles_csv),
            "--init", str(cold_csv),
            "--pool-csvs", str(cold_csv),
            "--ids", ",".join(sub_ids),
            "--seconds-per-puzzle", "60",
            "--threads", str(threads),
            "--seed", str(107100 + shard_idx * 10 + (1 if tag == "ge46" else 0)),
            "--out-dir", str(sub_dir),
            "--out-csv", str(sub_csv),
        ] + extra_flags
        rc, to, dt, out, err = run_cmd(cmd, work_dir, env, 900)
        tw9_logs.append(f"=== {tag} ===\n$ {' '.join(cmd)}\nrc={rc} to={to} dt={dt}s\n{out}\n{err}\n")
        if rc != 0 or to:
            tw9_all_rc = rc if rc != 0 else 124
        tw9_merged.update(load_csv_map(sub_csv))

    tw9_dt = round(time.perf_counter() - t_tw0, 2)
    (output_dir / f"tw9_s{shard_idx}.log").write_text("\n".join(tw9_logs), encoding="utf-8")
    cold_map = load_csv_map(cold_csv)
    for pid in all_ids:
        if pid not in tw9_merged and pid in cold_map:
            tw9_merged[pid] = cold_map[pid]
    tw9_csv = output_dir / f"tw9_s{shard_idx}.csv"
    write_csv_ordered(tw9_csv, all_ids, tw9_merged)

    cold_tot = sum(len(json.loads(cold_map[p])) for p in all_ids)
    tw9_tot = sum(len(json.loads(tw9_merged[p])) for p in all_ids)

    summary = {
        "shard_index": shard_idx,
        "puzzle_ids": all_ids,
        "asan_rc": t_rc,
        "asan_dt": t_dt,
        "cold_rc": c_rc,
        "cold_dt": c_dt,
        "tw9_rc": tw9_all_rc,
        "tw9_dt": tw9_dt,
        "cold_ops": cold_tot,
        "tw9_ops": tw9_tot,
        "tw9_delta_vs_cold": tw9_tot - cold_tot,
        "total_wall_sec": round(time.perf_counter() - t_total, 2),
    }
    (output_dir / f"proto12_s{shard_idx}_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(f"[DONE s{shard_idx}] cold={cold_tot} tw9={tw9_tot}({tw9_tot - cold_tot:+d}) wall={summary['total_wall_sec']}s", flush=True)
    return 0 if (c_rc == 0 and tw9_all_rc == 0) else 1


if __name__ == "__main__":
    raise SystemExit(main())
'''


def stage_cleanroom_snapshot() -> None:
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    if SNAP_DIR.exists():
        shutil.rmtree(SNAP_DIR)
    for sub in ("cpp/joint_beam_synth", "cpp/triwalk_v9", "cpp/include", "cpp/scheduler"):
        (SNAP_DIR / sub).mkdir(parents=True, exist_ok=True)

    for p in sorted((WORKSPACE_ROOT / "cpp/joint_beam_synth").iterdir()):
        if p.is_file() and (p.name == "Makefile" or p.suffix in (".hpp", ".cpp")):
            shutil.copy2(p, SNAP_DIR / "cpp/joint_beam_synth" / p.name)

    shutil.copy2(WORKSPACE_ROOT / "cpp/include/verifier.hpp", SNAP_DIR / "cpp/include/verifier.hpp")
    shutil.copy2(WORKSPACE_ROOT / "cpp/scheduler/reg_sched.hpp", SNAP_DIR / "cpp/scheduler/reg_sched.hpp")
    for p in sorted((WORKSPACE_ROOT / "cpp/triwalk_v9").iterdir()):
        if p.is_file() and (p.name == "Makefile" or p.suffix in (".hpp", ".cpp")):
            shutil.copy2(p, SNAP_DIR / "cpp/triwalk_v9" / p.name)

    runner_p = SNAP_DIR / "joint_beam_worker.py"
    runner_p.write_text(WORKER_RUNNER_SRC, encoding="utf-8")
    runner_p.chmod(0o755)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    quota_before = get_quota_summary()
    print(f"[QUOTA BEFORE] GPU used={quota_before['resources']['GPU']['used_hours']}h", flush=True)

    stage_cleanroom_snapshot()
    username = get_username()
    dataset_ref = f"{username}/{DATASET_SLUG}"

    staged = build_staged_dataset(
        slug=DATASET_SLUG,
        title=DATASET_TITLE,
        username=username,
        includes=["cpp", "joint_beam_worker.py"],
        workspace_root=SNAP_DIR,
    )
    print(
        f"[STAGE] {staged['file_count']} files, {staged['tar_bytes']/1e3:.1f} KB, "
        f"sha256={staged['tar_sha256'][:16]}...",
        flush=True,
    )
    if args.dry_run:
        return 0

    pushed = push_private_dataset(
        stage_dir=Path(str(staged["stage_dir"])),
        dataset_ref=dataset_ref,
        version_notes="TASK-107 clean-room Multi-Target Joint Residual-Bit-Mass Beam Synth + TW9 basin check",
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

    GEN_DIR.mkdir(parents=True, exist_ok=True)
    import kaggle
    api = kaggle.api

    workers = []
    for s_idx, (slug_tail, ids) in enumerate(zip(WORKER_SLUGS, SHARD_IDS)):
        kernel_ref = f"{username}/{slug_tail}"
        title = slugify_title_from_slug(slug_tail)
        wdir = GEN_DIR / f"worker_{s_idx:02d}"
        wdir.mkdir(parents=True, exist_ok=True)

        worker_cfg = {
            "batch_id": BATCH_ID,
            "shard_index": s_idx,
            "num_shards": len(WORKER_SLUGS),
            "split": "scored",
            "puzzle_ids": ids,
            "mode": "cpu",
            "threads": 4,
            "time_budget_sec": 3600,
            "build_timeout_sec": 300,
            "competition_slug": COMPETITION_SLUG,
            "dataset_ref": dataset_ref,
            "build_cmd": "true",
            "run_cmd": "python3 /tmp/santa_work/joint_beam_worker.py {shard_spec}",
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
            f"[PUSHED] shard {s_idx}: {kernel_ref} v{ver} private={smeta['is_private']} "
            f"gpu={smeta['enable_gpu']} net={smeta['enable_internet']} ids={ids}",
            flush=True,
        )
        workers.append({
            "shard_index": s_idx,
            "kernel_ref": kernel_ref,
            "worker_dir": str(wdir),
            "version_number": ver,
            "server_metadata": smeta,
            "puzzle_ids": ids,
            "pushed_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        })

    manifest = {
        "batch_id": BATCH_ID,
        "dataset_ref": dataset_ref,
        "output_dir": str(RUN_DIR),
        "family_map": FAMILY_MAP,
        "band_map": BAND_MAP,
        "quota_before": quota_before,
        "workers": workers,
    }
    manifest_path = RUN_DIR / "launch_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[MANIFEST] {manifest_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
