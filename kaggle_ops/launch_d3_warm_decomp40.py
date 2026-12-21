#!/usr/bin/env python3
"""TASK-114: Build 40-puzzle decompressed (peak_live <= 47) 56-60b independent cohort from
frozen submissions/cleanroom_wave8_current.csv, stage clean-room cpp/d3_warm_collapse/ +
cpp/scheduler/reg_sched.hpp + init_frozen_40.csv into PRIVATE Kaggle dataset
cataluna84/santa-2026-d3-warm-decomp40, and launch EXACTLY 2 strictly PRIVATE Kaggle 4-core
CPU shards (cataluna84/santa-2026-cpu-worker-01 and -02, is_private=True, enable_gpu=False,
enable_tpu=False, enable_internet=False, 0.000h GPU quota, ZERO local compute).
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
import time
from collections import Counter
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
from src.verifier import load_puzzles, verify_program

csv.field_size_limit(16 * 1024 * 1024)

DATASET_SLUG = "santa-2026-d3-warm-decomp40"
DATASET_TITLE = "Santa 2026 D3 Warm Decomp40"
BATCH_ID = "d3_warm_decomp40"

WORKER_SLUGS = [
    "santa-2026-cpu-worker-01",
    "santa-2026-cpu-worker-02",
]

SOURCE_CSV = WORKSPACE_ROOT / "submissions/cleanroom_wave8_current.csv"
T100_COHORT_PATH = WORKSPACE_ROOT / "runs/kaggle_d3_warm_collapse40/cohort40.json"
T100_SUMMARY_PATH = WORKSPACE_ROOT / "runs/kaggle_d3_warm_collapse40/analysis_summary.json"
METADATA_PATH = WORKSPACE_ROOT / "benchmarks/scored_metadata.json"
PUZZLES_CSV = WORKSPACE_ROOT / "data/puzzles.csv"

RUN_DIR = WORKSPACE_ROOT / "runs/kaggle_d3_warm_decomp40"
COHORT_PATH = RUN_DIR / "cohort40.json"
INIT_CSV_PATH = RUN_DIR / "init_frozen_40.csv"
SNAP_DIR = WORKSPACE_ROOT / "kaggle_ops/staging/d3_warm_decomp40_snapshot"
GEN_DIR = DEFAULT_GENERATED_DIR / BATCH_ID

WORKER_RUNNER_SRC = r'''#!/usr/bin/env python3
"""Remote Kaggle 4-core CPU worker for TASK-114 Post-Decompression D3 Warm-DAG Cone-Collapse."""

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
    if len(sys.argv) < 2:
        print("Usage: d3_warm_decomp_worker.py <shard_spec.json>", file=sys.stderr)
        return 2

    spec = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    shard_idx = int(spec["shard_index"])
    all_ids = list(spec["puzzle_ids"])
    work_dir = Path(spec["work_dir"])
    output_dir = Path(spec["output_dir"])
    threads = int(spec.get("threads", 4))
    puzzles_csv = find_puzzles_csv(spec.get("puzzles_csv"))
    init_csv = work_dir / "init_frozen_40.csv"
    output_dir.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = str(threads)

    src_dir = work_dir / "cpp/d3_warm_collapse"
    bin_path = work_dir / "d3_warm_collapse"
    asan_bin = work_dir / "test_d3_warm_collapse_asan"

    # =========================================================================
    # Stage 0: 0-warning compilation + ASan+UBSan unit tests (fail-fast!)
    # =========================================================================
    build_logs = []
    rel_cmd = [
        "g++", "-O3", "-std=c++20", "-march=native", "-pthread", "-fopenmp",
        "-Wall", "-Wextra", "-Wpedantic", "-Werror",
        "-o", str(bin_path), "main.cpp",
    ]
    rel_rc, _, rel_dt, rel_out, rel_err = run_cmd(rel_cmd, src_dir, env, 300)
    build_logs.append(f"$ {' '.join(rel_cmd)}\nrc={rel_rc} dt={rel_dt}s\n{rel_out}\n{rel_err}\n")

    asan_cmd = [
        "g++", "-O1", "-g", "-std=c++20", "-pthread", "-fopenmp",
        "-fsanitize=address,undefined", "-fno-omit-frame-pointer",
        "-Wall", "-Wextra", "-Wpedantic", "-Werror",
        "-o", str(asan_bin), "test_d3_warm_collapse.cpp",
    ]
    asan_rc, _, asan_dt, asan_out, asan_err = run_cmd(asan_cmd, src_dir, env, 300)
    build_logs.append(f"$ {' '.join(asan_cmd)}\nrc={asan_rc} dt={asan_dt}s\n{asan_out}\n{asan_err}\n")

    (output_dir / f"build_s{shard_idx}.log").write_text("\n".join(build_logs), encoding="utf-8")
    print(f"[Stage 0 Build s{shard_idx}] rel={rel_rc}({rel_dt}s) asan={asan_rc}({asan_dt}s)", flush=True)
    if rel_rc != 0 or asan_rc != 0:
        print("\n".join(build_logs)[-5000:], flush=True)
        raise RuntimeError(f"Build failed: rel={rel_rc} asan={asan_rc}")

    t_rc, t_to, t_dt, t_out, t_err = run_cmd([str(asan_bin)], work_dir, env, 300)
    (output_dir / f"asan_test_s{shard_idx}.log").write_text(
        f"rc={t_rc} to={t_to} dt={t_dt}s\n{t_out}\n{t_err}\n", encoding="utf-8"
    )
    print(f"[Stage 0 ASan+UBSan s{shard_idx}] rc={t_rc} to={t_to} dt={t_dt}s\n{t_out}", flush=True)
    if t_rc != 0 or t_to:
        print(t_err[-3000:], flush=True)
        raise RuntimeError(f"ASan+UBSan tests failed: rc={t_rc} to={t_to}")

    # =========================================================================
    # Stage 1: Run D3 Warm-DAG Cone-Collapse on shard's 20 decompressed 56-60b puzzles
    # =========================================================================
    out_csv = output_dir / f"collapsed_s{shard_idx}.csv"
    out_json = output_dir / f"collapsed_s{shard_idx}_stats.json"
    run_args = [
        str(bin_path),
        "--puzzles", str(puzzles_csv),
        "--init", str(init_csv),
        "--ids", ",".join(all_ids),
        "--max-bank", "44",
        "--min-cone", "3",
        "--max-d3", "50000000",
        "--seconds-per-puzzle", "135",
        "--threads", str(threads),
        "--seed", str(11401 + shard_idx),
        "--out-csv", str(out_csv),
        "--out-json", str(out_json),
    ]
    r_rc, r_to, r_dt, r_out, r_err = run_cmd(run_args, work_dir, env, 4200)
    (output_dir / f"collapse_s{shard_idx}.log").write_text(
        f"$ {' '.join(run_args)}\nrc={r_rc} to={r_to} dt={r_dt}s\n{r_out}\n{r_err}\n",
        encoding="utf-8",
    )
    print(f"[Stage 1 Collapse s{shard_idx}] rc={r_rc} to={r_to} dt={r_dt}s\n{r_out}", flush=True)
    if r_rc != 0 or r_to:
        print(r_err[-3000:], flush=True)
        raise RuntimeError(f"Warm collapse failed: rc={r_rc} to={r_to}")

    stats = json.loads(out_json.read_text(encoding="utf-8"))
    rows = stats.get("results", [])
    init_ops = sum(int(r["init_ops"]) for r in rows)
    final_ops = sum(int(r["final_ops"]) for r in rows)
    summary = {
        "shard_index": shard_idx,
        "n_puzzles": len(rows),
        "puzzle_ids": all_ids,
        "asan_rc": t_rc,
        "asan_dt": t_dt,
        "collapse_rc": r_rc,
        "collapse_dt": r_dt,
        "init_ops": init_ops,
        "final_ops": final_ops,
        "delta_ops": final_ops - init_ops,
        "strict_alg_hits": sum(int(r["strict_alg_hits"]) for r in rows),
        "accepted_op_wins": sum(int(r["accepted_op_wins"]) for r in rows),
        "accepted_peak_ties": sum(int(r["accepted_peak_ties"]) for r in rows),
        "reg_rejects_total": sum(int(r["reg_rejects_total"]) for r in rows),
        "total_wall_sec": round(time.perf_counter() - t_total, 2),
    }
    (output_dir / f"warm_collapse_s{shard_idx}_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"[DONE s{shard_idx}] init={init_ops} final={final_ops} ({final_ops - init_ops:+d}) "
        f"wins={summary['accepted_op_wins']} ties={summary['accepted_peak_ties']} "
        f"reg_rej={summary['reg_rejects_total']} wall={summary['total_wall_sec']}s",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''


def compute_cone_stats(prog_list: list[list[Any]], puz: Any) -> tuple[int, int, int, dict[str, int]]:
    L = len(prog_list)
    reg_node: dict[int, int] = {}
    vals: dict[int, int] = {}
    for r_idx, v in enumerate(puz.starting_values):
        reg_node[r_idx] = -1
        vals[r_idx] = v

    parents: list[list[int]] = []
    target_set = set(puz.targets)
    node_val: list[int] = []
    for idx, ins in enumerate(prog_list):
        op, i, j, d = ins
        pi = reg_node.get(i, -1)
        pj = reg_node.get(j, -1)
        ps = []
        if pi >= 0:
            ps.append(pi)
        if pj >= 0 and pj != pi:
            ps.append(pj)
        parents.append(ps)
        vi, vj = vals[i], vals[j]
        if op == "+":
            v = vi + vj
        elif op == "-":
            v = vi - vj
        elif op == "*":
            v = vi * vj
        elif op == "/":
            v = vi // vj
        else:
            raise ValueError(f"Unknown op: {op}")
        vals[d] = v
        reg_node[d] = idx
        node_val.append(v)

    children: list[list[int]] = [[] for _ in range(L)]
    for u, ps in enumerate(parents):
        for p in ps:
            children[p].append(u)

    hit_target = set()
    is_target_node = [False] * L
    for u, v in enumerate(node_val):
        if v in target_set and v not in hit_target:
            hit_target.add(v)
            is_target_node[u] = True

    cone_hist: Counter[int] = Counter()
    ge4_cnt = 0
    ge4_mass = 0
    max_cone = 0
    for u in range(L):
        anc = set()
        stack = list(parents[u])
        while stack:
            x = stack.pop()
            if x not in anc:
                anc.add(x)
                for p in parents[x]:
                    if p not in anc:
                        stack.append(p)
        cone = {u}
        for v in sorted(anc, reverse=True):
            if is_target_node[v]:
                continue
            if children[v] and all(c in cone for c in children[v]):
                cone.add(v)
        sz = len(cone)
        cone_hist[sz] += 1
        if sz >= 4:
            ge4_cnt += 1
            ge4_mass += sz
        if sz > max_cone:
            max_cone = sz
    return ge4_cnt, ge4_mass, max_cone, {str(k): int(v) for k, v in sorted(cone_hist.items())}


def build_cohort_and_frozen_init() -> dict[str, Any]:
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    meta_raw = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    if isinstance(meta_raw, list):
        meta_by_id = {m["id"]: m for m in meta_raw}
    elif isinstance(meta_raw.get("puzzles"), dict):
        meta_by_id = meta_raw["puzzles"]
    elif isinstance(meta_raw.get("puzzles"), list):
        meta_by_id = {m["id"]: m for m in meta_raw["puzzles"]}
    else:
        meta_by_id = meta_raw

    t100_cohort = json.loads(T100_COHORT_PATH.read_text(encoding="utf-8"))
    t100_summary = json.loads(T100_SUMMARY_PATH.read_text(encoding="utf-8"))
    t100_ind56_ids = {p["id"] for p in t100_cohort["puzzles"] if p["stratum"] == "ind_56_60b"}
    t100_by_id = {r["id"]: r for r in t100_summary["per_puzzle"]}

    puzzles = load_puzzles(PUZZLES_CSV)
    prog_map: dict[str, str] = {}
    with SOURCE_CSV.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            prog_map[row["id"].strip()] = row["program"].strip()

    source_total_ops = 0
    source_pk48 = 0
    ind_cands: list[dict[str, Any]] = []
    mix_cands: list[dict[str, Any]] = []

    for pid, puz in puzzles.items():
        if not pid.startswith("scored_"):
            continue
        prog_str = prog_map[pid]
        prog = json.loads(prog_str)
        vr = verify_program(puz, prog)
        if not vr.valid:
            raise RuntimeError(f"Frozen source CSV has invalid program for {pid}")
        source_total_ops += vr.length
        if vr.peak_live_regs == 48:
            source_pk48 += 1

        fam = str(meta_by_id[pid].get("predicted_family", "unknown"))
        max_bits = max(int(t).bit_length() for t in puz.targets)
        if max_bits >= 56 and vr.peak_live_regs <= 47 and fam in ("independent", "mixed"):
            ge4_cnt, ge4_mass, max_cone, cone_hist = compute_cone_stats(prog, puz)
            in_t100 = pid in t100_ind56_ids
            t100_rec = t100_by_id.get(pid)
            rec = {
                "id": pid,
                "family": fam,
                "priority_tier": (
                    "p1_t100_decompressed" if (in_t100 and t100_rec and int(t100_rec["init_peak_live"]) == 48)
                    else ("p1_t100_already_lt48" if in_t100 else ("p2_ind_56_60b" if fam == "independent" else "p3_mix_56_60b"))
                ),
                "in_t100_ind56": in_t100,
                "t100_init_ops": int(t100_rec["init_ops"]) if (in_t100 and t100_rec) else None,
                "t100_init_peak_live": int(t100_rec["init_peak_live"]) if (in_t100 and t100_rec) else None,
                "t100_strict_hits": int(t100_rec["strict_alg_hits"]) if (in_t100 and t100_rec) else 0,
                "t100_reg_rejects": int(t100_rec["reg_rejects_total"]) if (in_t100 and t100_rec) else 0,
                "max_bits": max_bits,
                "n_targets": len(puz.targets),
                "init_ops": vr.length,
                "init_peak_live": vr.peak_live_regs,
                "ge4_mass": ge4_mass,
                "ge4_cnt": ge4_cnt,
                "max_cone": max_cone,
                "cone_hist": cone_hist,
            }
            if fam == "independent":
                ind_cands.append(rec)
            else:
                mix_cands.append(rec)

    # Priority 1: all TASK-100 ind_56_60b now at peak_live <= 47
    # Priority 2: remaining 56-60b independent with peak_live <= 47 ranked by highest ops (then ge4_mass)
    ind_cands.sort(key=lambda r: (-int(r["in_t100_ind56"]), -r["init_ops"], -r["ge4_mass"], -r["ge4_cnt"], r["id"]))
    selected = ind_cands[:40]
    if len(selected) < 40:
        mix_cands.sort(key=lambda r: (-r["init_ops"], -r["ge4_mass"], -r["ge4_cnt"], r["id"]))
        selected.extend(mix_cands[: (40 - len(selected))])
    assert len(selected) == 40, f"Expected 40 puzzles, got {len(selected)}"
    assert len({r["id"] for r in selected}) == 40, "Duplicate puzzle IDs!"

    # Snake-balance 20/shard across worker-01 (shard 0) and worker-02 (shard 1) by init_ops desc
    by_load = sorted(selected, key=lambda r: (-r["init_ops"], -r["ge4_mass"], r["id"]))
    shard_0: list[dict[str, Any]] = []
    shard_1: list[dict[str, Any]] = []
    for idx, rec in enumerate(by_load):
        if (idx % 4) in (0, 3):
            shard_0.append(rec)
        else:
            shard_1.append(rec)
    assert len(shard_0) == 20 and len(shard_1) == 20

    # Write frozen init CSV for the 40 selected puzzles
    with INIT_CSV_PATH.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["id", "program"])
        for rec in selected:
            w.writerow([rec["id"], prog_map[rec["id"]]])

    cohort = {
        "source_csv": str(SOURCE_CSV.relative_to(WORKSPACE_ROOT)),
        "source_total_ops": source_total_ops,
        "source_pk48": source_pk48,
        "n_puzzles": len(selected),
        "n_ind_56_60b": sum(1 for r in selected if r["family"] == "independent"),
        "n_mix_56_60b": sum(1 for r in selected if r["family"] == "mixed"),
        "n_t100_ind56_overlap": sum(1 for r in selected if r["in_t100_ind56"]),
        "n_t100_newly_decompressed": sum(1 for r in selected if r["priority_tier"] == "p1_t100_decompressed"),
        "selected_init_ops": sum(r["init_ops"] for r in selected),
        "selected_ge4_cnt": sum(r["ge4_cnt"] for r in selected),
        "selected_ge4_mass": sum(r["ge4_mass"] for r in selected),
        "max_init_peak_live": max(r["init_peak_live"] for r in selected),
        "shard_0_ids": [r["id"] for r in shard_0],
        "shard_1_ids": [r["id"] for r in shard_1],
        "shard_0_init_ops": sum(r["init_ops"] for r in shard_0),
        "shard_1_init_ops": sum(r["init_ops"] for r in shard_1),
        "shard_0_ge4_mass": sum(r["ge4_mass"] for r in shard_0),
        "shard_1_ge4_mass": sum(r["ge4_mass"] for r in shard_1),
        "puzzles": selected,
    }
    COHORT_PATH.write_text(json.dumps(cohort, indent=2) + "\n", encoding="utf-8")
    return cohort


def stage_cleanroom_snapshot() -> None:
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    if SNAP_DIR.exists():
        shutil.rmtree(SNAP_DIR)
    for sub in ("cpp/d3_warm_collapse", "cpp/scheduler"):
        (SNAP_DIR / sub).mkdir(parents=True, exist_ok=True)

    for p in sorted((WORKSPACE_ROOT / "cpp/d3_warm_collapse").iterdir()):
        if p.is_file() and (p.name == "Makefile" or p.suffix in (".hpp", ".cpp")):
            shutil.copy2(p, SNAP_DIR / "cpp/d3_warm_collapse" / p.name)

    shutil.copy2(WORKSPACE_ROOT / "cpp/scheduler/reg_sched.hpp", SNAP_DIR / "cpp/scheduler/reg_sched.hpp")
    shutil.copy2(INIT_CSV_PATH, SNAP_DIR / "init_frozen_40.csv")

    runner_p = SNAP_DIR / "d3_warm_decomp_worker.py"
    runner_p.write_text(WORKER_RUNNER_SRC, encoding="utf-8")
    runner_p.chmod(0o755)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    cohort = build_cohort_and_frozen_init()
    print(
        f"[COHORT] source={cohort['source_total_ops']} (pk48={cohort['source_pk48']}) | "
        f"n={cohort['n_puzzles']} (ind={cohort['n_ind_56_60b']}, mix={cohort['n_mix_56_60b']}, "
        f"t100_overlap={cohort['n_t100_ind56_overlap']}, newly_decomp={cohort['n_t100_newly_decompressed']}) | "
        f"init_ops={cohort['selected_init_ops']} max_pk={cohort['max_init_peak_live']} "
        f"ge4_cnt={cohort['selected_ge4_cnt']} ge4_mass={cohort['selected_ge4_mass']} | "
        f"s0_ops={cohort['shard_0_init_ops']} s1_ops={cohort['shard_1_init_ops']}",
        flush=True,
    )

    shard_ids: List[List[str]] = [list(cohort["shard_0_ids"]), list(cohort["shard_1_ids"])]
    quota_before = get_quota_summary()
    print(f"[QUOTA BEFORE] GPU used={quota_before['resources']['GPU']['used_hours']}h", flush=True)

    stage_cleanroom_snapshot()
    username = get_username()
    dataset_ref = f"{username}/{DATASET_SLUG}"

    staged = build_staged_dataset(
        slug=DATASET_SLUG,
        title=DATASET_TITLE,
        username=username,
        includes=["cpp", "init_frozen_40.csv", "d3_warm_decomp_worker.py"],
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
        version_notes="TASK-114 post-decompression 40-puzzle 56-60b ind D3 Warm-DAG Cone-Collapse harvest",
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
    for s_idx, (slug_tail, ids) in enumerate(zip(WORKER_SLUGS, shard_ids)):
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
            "time_budget_sec": 4500,
            "build_timeout_sec": 300,
            "competition_slug": COMPETITION_SLUG,
            "dataset_ref": dataset_ref,
            "build_cmd": "true",
            "run_cmd": "python3 /tmp/santa_work/d3_warm_decomp_worker.py {shard_spec}",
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
        if smeta.get("enable_tpu"):
            raise RuntimeError(f"TPU POLICY VIOLATION: {kernel_ref} has enable_tpu=True!")
        if smeta.get("enable_internet"):
            raise RuntimeError(f"INTERNET POLICY VIOLATION: {kernel_ref} has enable_internet=True!")
        ver = (
            getattr(resp, "versionNumber", None)
            or getattr(resp, "version_number", None)
            or smeta.get("current_version_number")
        )
        print(
            f"[PUSHED] shard {s_idx}: {kernel_ref} v{ver} private={smeta['is_private']} "
            f"gpu={smeta['enable_gpu']} net={smeta['enable_internet']} n_ids={len(ids)}",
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
        "quota_before": quota_before,
        "workers": workers,
    }
    manifest_path = RUN_DIR / "launch_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[MANIFEST] {manifest_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
