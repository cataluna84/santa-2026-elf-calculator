#!/usr/bin/env python3
"""Stage 60-puzzle Struct-LNS v2 pilot (20 shared, 20 mult, 20 46-60b mixed missing >=2 hubs),
push strictly PRIVATE Kaggle dataset cataluna84/santa-2026-struct-lns-v2-pilot60, and launch
3 strictly PRIVATE 4-core CPU kernels (0.000h GPU quota, enable_gpu=False, enable_internet=False,
server-verified is_private=True):
  - Shard 00: 20 hardest shared puzzles (incl. scored_0383, scored_0162)
  - Shard 01: 20 hardest multiplicative puzzles (incl. scored_0477, scored_0528, scored_0667)
  - Shard 02: 20 hardest 46-60b mixed puzzles missing >=2 hubs (incl. scored_0263)

Each shard runs:
  Stage 0: Strict -Wall -Wextra -Wpedantic -Werror compilation + ASan+UBSan unit tests FIRST (fail-fast!)
  Stage 1: Control A  (triwalk_v8 alone, 90s/p, 4 threads)
  Stage 2: Treatment B (struct_lns_v2 standalone, 45s/p, 4 threads, full per-module attribution)
  Stage 3: Treatment C (struct_lns_v2 45s/p -> triwalk_v8 45s/p = matched 90s/p budget, --pool-csvs init+B)
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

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

DATASET_SLUG = "santa-2026-struct-lns-v2-pilot60"
DATASET_TITLE = "Santa 2026 Struct LNS v2 Pilot60"
KERNEL_PREFIX = "santa-2026-slnsv2-p60-s"
BATCH_ID = "struct_lns_v2_pilot60"

RUN_DIR = WORKSPACE_ROOT / "runs/struct_lns_v2_pilot60"
SNAP_DIR = WORKSPACE_ROOT / "kaggle_ops/staging/struct_lns_v2_pilot60_snapshot"
GEN_DIR = DEFAULT_GENERATED_DIR / BATCH_ID
INIT_SRC = WORKSPACE_ROOT / "submissions/cleanroom_wave8_current.csv"
COHORT_PATH = RUN_DIR / "cohort_60.json"
HINTS_PATH = RUN_DIR / "pilot60_hints.json"

WORKER_SRC = r'''#!/usr/bin/env python3
"""Remote Kaggle 4-core CPU worker for TASK-72 Struct-LNS v2 60-puzzle causal pilot."""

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
            cmd, cwd=str(cwd), env=env, capture_output=True, text=True, timeout=timeout, check=False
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
    raise FileNotFoundError(f"puzzles.csv not found among {cands}")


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


def prog_len(s: str) -> int:
    return len(json.loads(s))


def main() -> int:
    spec_path = Path(sys.argv[1])
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    shard_idx = int(spec["shard_index"])
    work_dir = Path(spec["work_dir"])
    out_dir = Path(spec["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    threads = int(spec.get("threads", 4))
    puzzles_csv = find_puzzles_csv(spec.get("puzzles_csv"))

    fam_map = {0: "shared", 1: "multiplicative", 2: "mixed"}
    family = fam_map.get(shard_idx, f"shard_{shard_idx}")
    ids_file = work_dir / f"shards/shard_{shard_idx:02d}.txt"
    shard_ids = [ln.strip() for ln in ids_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
    init_csv = work_dir / "warmstart/init_140285_pilot60.csv"
    hints_json = work_dir / "hints/pilot60_hints.json"

    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = str(threads)
    env["ASAN_OPTIONS"] = "detect_leaks=1:halt_on_error=1"
    env["UBSAN_OPTIONS"] = "print_stacktrace=1:halt_on_error=1"

    summary: dict = {
        "shard_index": shard_idx,
        "family": family,
        "n_puzzles": len(shard_ids),
        "ids": shard_ids,
        "stages": {},
    }

    # ------------------------------------------------------------------
    # Stage 0: Compile & Run ASan+UBSan unit tests FIRST (fail-fast!)
    # ------------------------------------------------------------------
    slns_dir = work_dir / "cpp/struct_lns_v2"
    tw8_dir = work_dir / "cpp/triwalk_v8"

    build_steps = [
        ("build_asan_test", ["make", "test_struct_lns_v2_asan"], slns_dir, 180),
        ("run_asan_test", ["./test_struct_lns_v2_asan"], slns_dir, 120),
        ("build_struct_lns_v2", ["make", "struct_lns_v2"], slns_dir, 180),
        ("build_triwalk_v8", ["make", "triwalk_v8"], tw8_dir, 240),
    ]
    for name, cmd, cwd, to in build_steps:
        rc, timed_out, dt, so, se = run_cmd(cmd, cwd, env, to)
        summary["stages"][name] = {"rc": rc, "timeout": timed_out, "sec": dt}
        (out_dir / f"s{shard_idx:02d}_{name}.log").write_text(
            f"$ {' '.join(cmd)}\nrc={rc} timeout={timed_out} sec={dt}\n--- STDOUT ---\n{so}\n--- STDERR ---\n{se}\n",
            encoding="utf-8",
        )
        print(f"[STAGE0] {name}: rc={rc} sec={dt}s", flush=True)
        if rc != 0:
            (out_dir / f"pilot60_s{shard_idx:02d}_summary.json").write_text(
                json.dumps(summary, indent=2) + "\n", encoding="utf-8"
            )
            return 1

    slns_bin = slns_dir / "struct_lns_v2"
    tw8_bin = tw8_dir / "triwalk_v8"
    base_seed = 20267200 + shard_idx * 100

    # Match TW8's standard flags for 60b mixed vs shared/mult identically in Control A & Treatment C!
    tw8_extra = ["--no-mitm3", "--no-internal-lll", "--no-midtree-rr"] if family == "mixed" else []

    # ------------------------------------------------------------------
    # Stage 1: Control A — TriWalk v8 alone (90s/puzzle, 4 threads)
    # ------------------------------------------------------------------
    ctrl_csv = out_dir / f"s{shard_idx:02d}_control_a_tw8.csv"
    cmd_a = [
        str(tw8_bin),
        "--puzzles", str(puzzles_csv),
        "--init", str(init_csv),
        "--ids", str(ids_file),
        "--out-csv", str(ctrl_csv),
        "--seconds-per-puzzle", "90",
        "--threads", str(threads),
        "--seed", str(base_seed),
    ] + tw8_extra
    rc, to, dt, so, se = run_cmd(cmd_a, work_dir, env, 1800)
    (out_dir / f"s{shard_idx:02d}_control_a_tw8.log").write_text(so + "\n--- STDERR ---\n" + se, encoding="utf-8")
    summary["stages"]["control_a_tw8"] = {"rc": rc, "timeout": to, "sec": dt}
    print(f"[CONTROL A] tw8_90s: rc={rc} sec={dt}s", flush=True)

    # ------------------------------------------------------------------
    # Stage 2: Treatment B — Struct-LNS v2 standalone (45s/puzzle, 4 threads)
    # ------------------------------------------------------------------
    trb_csv = out_dir / f"s{shard_idx:02d}_treatment_b_slnsv2.csv"
    trb_stats = out_dir / f"s{shard_idx:02d}_treatment_b_stats.json"
    cmd_b = [
        str(slns_bin),
        "--puzzles", str(puzzles_csv),
        "--init", str(init_csv),
        "--hints-json", str(hints_json),
        "--ids", str(ids_file),
        "--out-csv", str(trb_csv),
        "--out-stats", str(trb_stats),
        "--seconds-per-puzzle", "45",
        "--threads", str(threads),
        "--seed", str(base_seed),
    ]
    rc, to, dt, so, se = run_cmd(cmd_b, work_dir, env, 1200)
    (out_dir / f"s{shard_idx:02d}_treatment_b_slnsv2.log").write_text(so + "\n--- STDERR ---\n" + se, encoding="utf-8")
    summary["stages"]["treatment_b_slnsv2"] = {"rc": rc, "timeout": to, "sec": dt}
    print(f"[TREATMENT B] slnsv2_45s: rc={rc} sec={dt}s", flush=True)

    # ------------------------------------------------------------------
    # Stage 3: Treatment C — Struct-LNS v2 (45s) -> TriWalk v8 (45s) [Matched 90s/p]
    # ------------------------------------------------------------------
    trc_csv = out_dir / f"s{shard_idx:02d}_treatment_c_slnsv2_tw8.csv"
    cmd_c = [
        str(tw8_bin),
        "--puzzles", str(puzzles_csv),
        "--init", str(trb_csv),
        "--pool-csvs", f"{init_csv},{trb_csv}",
        "--ids", str(ids_file),
        "--out-csv", str(trc_csv),
        "--seconds-per-puzzle", "45",
        "--threads", str(threads),
        "--seed", str(base_seed),
    ] + tw8_extra
    rc, to, dt, so, se = run_cmd(cmd_c, work_dir, env, 1200)
    (out_dir / f"s{shard_idx:02d}_treatment_c_slnsv2_tw8.log").write_text(so + "\n--- STDERR ---\n" + se, encoding="utf-8")
    summary["stages"]["treatment_c_slnsv2_tw8"] = {"rc": rc, "timeout": to, "sec": dt}
    print(f"[TREATMENT C] slnsv2_45s->tw8_45s: rc={rc} sec={dt}s", flush=True)

    # Compute exact quick summary table
    m_init = load_csv_map(init_csv)
    m_a = load_csv_map(ctrl_csv)
    m_b = load_csv_map(trb_csv)
    m_c = load_csv_map(trc_csv)

    tot_init = sum(prog_len(m_init[p]) for p in shard_ids)
    tot_a = sum(prog_len(m_a.get(p, m_init[p])) for p in shard_ids)
    tot_b = sum(prog_len(m_b.get(p, m_init[p])) for p in shard_ids)
    tot_c = sum(prog_len(m_c.get(p, m_init[p])) for p in shard_ids)
    tot_best = sum(
        min(prog_len(m_init[p]), prog_len(m_a.get(p, m_init[p])),
            prog_len(m_b.get(p, m_init[p])), prog_len(m_c.get(p, m_init[p])))
        for p in shard_ids
    )

    summary["scores"] = {
        "init": tot_init,
        "control_a_tw8": tot_a,
        "control_a_delta": tot_a - tot_init,
        "treatment_b_slnsv2": tot_b,
        "treatment_b_delta": tot_b - tot_init,
        "treatment_c_slnsv2_tw8": tot_c,
        "treatment_c_delta": tot_c - tot_init,
        "treatment_c_vs_control_a": tot_c - tot_a,
        "monotone_best": tot_best,
        "monotone_best_delta": tot_best - tot_init,
    }
    print(f"[SCORES {family}] {json.dumps(summary['scores'])}", flush=True)
    (out_dir / f"pilot60_s{shard_idx:02d}_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''


def stage_snapshot() -> Dict[str, Any]:
    cohort = json.loads(COHORT_PATH.read_text(encoding="utf-8"))
    all_ids: List[str] = cohort["all_ids"]
    shards = [
        ("shared", cohort["shared"]),
        ("multiplicative", cohort["multiplicative"]),
        ("mixed", cohort["mixed"]),
    ]

    if SNAP_DIR.exists():
        shutil.rmtree(SNAP_DIR)
    SNAP_DIR.mkdir(parents=True, exist_ok=True)

    # Copy read-only C++ headers & clean-room solver code
    for rel in ["cpp/include", "cpp/scheduler", "cpp/struct_lns_v2", "cpp/triwalk_v8"]:
        src = WORKSPACE_ROOT / rel
        dst = SNAP_DIR / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(
            src,
            dst,
            ignore=shutil.ignore_patterns(
                "*.o", "*.so", "*.out", "__pycache__", "reg_sched_cli", "test_reg_sched",
                "triwalk_v8", "test_triwalk_v8", "test_triwalk_v8_asan", "struct_lns_v2", "test_struct_lns_v2", "test_struct_lns_v2_asan"
            ),
        )

    # Filter frozen init snapshot to the 60 cohort puzzles
    init_map: Dict[str, str] = {}
    with INIT_SRC.open("r", encoding="utf-8", newline="") as f:
        r = csv.reader(f)
        next(r)
        for row in r:
            if len(row) >= 2:
                init_map[row[0]] = row[1]

    ws_dir = SNAP_DIR / "warmstart"
    ws_dir.mkdir(parents=True, exist_ok=True)
    init_60_path = ws_dir / "init_140285_pilot60.csv"
    with init_60_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["id", "program"])
        for pid in all_ids:
            w.writerow([pid, init_map[pid]])
    # Also save local copy under RUN_DIR for finalize
    shutil.copy2(init_60_path, RUN_DIR / "init_140285_pilot60.csv")

    # Copy hints JSON and shard files
    (SNAP_DIR / "hints").mkdir(parents=True, exist_ok=True)
    shutil.copy2(HINTS_PATH, SNAP_DIR / "hints/pilot60_hints.json")

    sh_dir = SNAP_DIR / "shards"
    sh_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(COHORT_PATH, sh_dir / "cohort_60.json")
    shard_infos = []
    for idx, (fam, pids) in enumerate(shards):
        (sh_dir / f"shard_{idx:02d}.txt").write_text("\n".join(pids) + "\n", encoding="utf-8")
        shard_infos.append({
            "shard_index": idx,
            "family": fam,
            "count": len(pids),
            "puzzle_ids": pids,
            "init_ops": sum(len(json.loads(init_map[p])) for p in pids),
        })

    (SNAP_DIR / "pilot60_worker.py").write_text(WORKER_SRC, encoding="utf-8")
    return {"shards": shard_infos, "cohort": cohort}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage-only", action="store_true")
    ap.add_argument("--skip-package", action="store_true")
    args = ap.parse_args()

    quota_before = get_quota_summary()
    info = stage_snapshot()
    print(f"[STAGE] Built snapshot at {SNAP_DIR}")
    for ss in info["shards"]:
        print(f"  shard_{ss['shard_index']:02d} ({ss['family']:14s}): n={ss['count']} init_ops={ss['init_ops']}")
    if args.stage_only:
        return 0

    username = get_username()
    dataset_ref = f"{username}/{DATASET_SLUG}"

    pkg_info = None
    if not args.skip_package:
        staged = build_staged_dataset(
            slug=DATASET_SLUG,
            title=DATASET_TITLE,
            username=username,
            includes=["cpp", "warmstart", "hints", "shards", "pilot60_worker.py"],
            workspace_root=SNAP_DIR,
        )
        print(
            f"[PKG] staged {staged['file_count']} files, {staged['tar_bytes']/1e6:.2f} MB, "
            f"sha256={staged['tar_sha256'][:16]}...",
            flush=True,
        )
        pushed = push_private_dataset(
            stage_dir=Path(str(staged["stage_dir"])),
            dataset_ref=dataset_ref,
            version_notes="TASK-72: Clean-room Struct-LNS v2 + TriWalk v8 + 60-puzzle pilot cohort & hints (0.000h GPU)",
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
        pkg_info = {"staged": staged, "pushed": pushed}

    import kaggle
    api = kaggle.api
    GEN_DIR.mkdir(parents=True, exist_ok=True)
    workers = []
    for ss in info["shards"]:
        si = ss["shard_index"]
        slug_tail = f"{KERNEL_PREFIX}{si:02d}"
        kernel_ref = f"{username}/{slug_tail}"
        title = slugify_title_from_slug(slug_tail)
        wdir = GEN_DIR / f"worker_{si:02d}"
        wdir.mkdir(parents=True, exist_ok=True)

        worker_cfg = {
            "batch_id": BATCH_ID,
            "shard_index": si,
            "num_shards": 3,
            "split": "scored",
            "puzzle_ids": ss["puzzle_ids"],
            "mode": "cpu",
            "threads": 4,
            "time_budget_sec": 7200,
            "build_timeout_sec": 300,
            "competition_slug": COMPETITION_SLUG,
            "dataset_ref": dataset_ref,
            "build_cmd": "true",
            "run_cmd": "python3 /tmp/santa_work/pilot60_worker.py {shard_spec}",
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

        t0 = time.perf_counter()
        resp = api.kernels_push(str(wdir), timeout=None, acc=None, no_run=False)
        push_sec = round(time.perf_counter() - t0, 3)
        err = getattr(resp, "error", None) if resp is not None else "null response"
        if err:
            raise RuntimeError(f"Kernel push failed for {kernel_ref}: {err}")
        srv = verify_kernel_private_on_server(kernel_ref)
        if not srv.get("is_private") or srv.get("enable_gpu") or srv.get("enable_tpu"):
            raise RuntimeError(f"SECURITY/QUOTA VIOLATION on {kernel_ref}: {srv}")
        print(
            f"[PUSH] {kernel_ref} v{srv.get('current_version_number')} "
            f"private={srv['is_private']} gpu={srv['enable_gpu']} tpu={srv['enable_tpu']} "
            f"internet={srv.get('enable_internet')} ({push_sec}s)",
            flush=True,
        )
        workers.append({
            **ss,
            "kernel_ref": kernel_ref,
            "version_number": srv.get("current_version_number"),
            "is_private": srv["is_private"],
            "enable_gpu": srv["enable_gpu"],
            "enable_tpu": srv["enable_tpu"],
            "pulled_dir": str(RUN_DIR / f"shard_{si:02d}"),
        })

    manifest = {
        "batch_id": BATCH_ID,
        "dataset_ref": dataset_ref,
        "workers": workers,
        "quota_before": quota_before,
        "quota_after_push": get_quota_summary(),
        "pushed_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    (RUN_DIR / "batch_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[MANIFEST] Wrote {RUN_DIR / 'batch_manifest.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
