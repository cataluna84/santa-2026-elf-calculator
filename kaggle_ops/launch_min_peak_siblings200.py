#!/usr/bin/env python3
"""TASK-117: Wave 21 2xCPU Multi-Lineage cpp/min_peak_sched/ Sibling Mining Sweep
on the top 200 sibling-bearing non-tiny scored puzzles (up to 3 most-diverse distinct
equal-length value-set sibling DAGs per puzzle) mined from our full Wave 15-21 archive
(runs/**/*.csv + store/backups/*.json), excluding the 19 (pid, vset_sig) siblings
already tested in TASK-115.

Stages clean-room cpp/min_peak_sched/ + src/verifier.py + frozen cohort init + sibling
layer CSVs into PRIVATE Kaggle dataset cataluna84/santa-2026-min-peak-siblings200 and
launches EXACTLY 2 strictly PRIVATE Kaggle 4-core CPU shards:
  - cataluna84/santa-2026-cpu-worker-01 (shard 0)
  - cataluna84/santa-2026-cpu-worker-02 (shard 1)
Hard invariants: is_private=True, enable_gpu=False, enable_tpu=False,
enable_internet=False, 0.000h GPU quota, ZERO local compute.
NEVER modifies store/, submissions/, or cpp/min_peak_sched/.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import sys
import time
from collections import Counter, defaultdict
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
from src.verifier import Puzzle, load_puzzles, verify_program

csv.field_size_limit(16 * 1024 * 1024)

DATASET_SLUG = "santa-2026-min-peak-siblings200"
DATASET_TITLE = "Santa 2026 Min Peak Siblings200"
BATCH_ID = "min_peak_siblings200"
BASE_SEED = 117000

WORKER_SLUGS = (
    "santa-2026-cpu-worker-01",
    "santa-2026-cpu-worker-02",
)

RUN_DIR = WORKSPACE_ROOT / "runs/kaggle_min_peak_siblings200"
COHORT_PATH = RUN_DIR / "cohort_siblings200.json"
INIT_FROZEN_FULL_PATH = RUN_DIR / "init_frozen.csv"
INIT_COHORT_PATH = RUN_DIR / "init_cohort200.csv"
SIBLINGS_DIR = RUN_DIR / "siblings"
SHARDS_DIR = RUN_DIR / "shards"
SNAP_DIR = WORKSPACE_ROOT / "kaggle_ops/staging/min_peak_siblings200_snapshot"
GEN_DIR = DEFAULT_GENERATED_DIR / BATCH_ID

SOURCE_CSV = WORKSPACE_ROOT / "submissions/cleanroom_wave8_current.csv"
META_JSON = WORKSPACE_ROOT / "benchmarks/scored_metadata.json"
T115_SIBLINGS_MANIFEST = WORKSPACE_ROOT / "runs/kaggle_ultra_deep_pk48_30/siblings/siblings_manifest.json"

MAX_COHORT = 200
MAX_SIBS_PER_PUZZLE = 3
SECONDS_TIER1 = 15.0  # sib peak == 48
SECONDS_TIER2 = 12.5  # sib peak <= 47
PURE_TOPO_FRAC = 0.62


WORKER_RUNNER_SRC = r'''#!/usr/bin/env python3
"""Remote Kaggle 4-core CPU worker for TASK-117 Multi-Lineage min_peak_sched Sibling Mining."""

from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path

csv.field_size_limit(16 * 1024 * 1024)

BASE_SEED = 117000
SECONDS_TIER1 = 15.0
SECONDS_TIER2 = 12.5
PURE_TOPO_FRAC = 0.62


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
    for p in Path("/kaggle/input").rglob("puzzles.csv"):
        if p.is_file():
            return p
    raise FileNotFoundError(f"Could not locate puzzles.csv among {cands}")


def load_csv_map(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    if not path.is_file():
        return out
    with path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            out[row["id"].strip()] = row["program"].strip()
    return out


def write_csv_rows(dst: Path, rows: list[tuple[str, str]]) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    with dst.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["id", "program"])
        w.writerows(rows)


def main() -> int:
    t_total = time.perf_counter()
    if len(sys.argv) < 2:
        print("Usage: min_peak_siblings200_worker.py <shard_spec.json>", file=sys.stderr)
        return 2

    spec = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    shard_idx = int(spec["shard_index"])
    all_ids = list(spec["puzzle_ids"])
    work_dir = Path(spec["work_dir"])
    output_dir = Path(spec["output_dir"])
    threads = int(spec.get("threads", 4))
    puzzles_csv = find_puzzles_csv(spec.get("puzzles_csv"))
    output_dir.mkdir(parents=True, exist_ok=True)

    sys.path.insert(0, str(work_dir))
    from src.verifier import load_puzzles, verify_program

    puzzles = load_puzzles(puzzles_csv)
    init_map = load_csv_map(work_dir / "init_cohort200.csv")
    sib_manifest = json.loads((work_dir / "siblings/siblings_manifest.json").read_text(encoding="utf-8"))

    env = os.environ.copy()
    src_dir = work_dir / "cpp/min_peak_sched"
    bin_path = work_dir / "min_peak_sched"
    asan_bin = work_dir / "test_min_peak_sched_asan"

    # =========================================================================
    # Stage 0: 0-warning -Werror compilation + ASan+UBSan self-test (fail-fast)
    # =========================================================================
    build_logs = []
    rel_cmd = [
        "g++", "-O3", "-std=c++20", "-march=native", "-pthread",
        "-Wall", "-Wextra", "-Wpedantic", "-Werror",
        "-o", str(bin_path), "main.cpp",
    ]
    rel_rc, _, rel_dt, rel_out, rel_err = run_cmd(rel_cmd, src_dir, env, 300)
    build_logs.append(f"$ {' '.join(rel_cmd)}\nrc={rel_rc} dt={rel_dt}s\n{rel_out}\n{rel_err}\n")

    asan_cmd = [
        "g++", "-O1", "-g", "-std=c++20", "-pthread",
        "-fsanitize=address,undefined", "-fno-omit-frame-pointer",
        "-Wall", "-Wextra", "-Wpedantic", "-Werror",
        "-o", str(asan_bin), "test_min_peak_sched.cpp",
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
    # Stage 1: Run cpp/min_peak_sched/ across each sibling layer L1, L2, L3
    # =========================================================================
    layer_outputs: dict[int, dict[str, str]] = {}
    layer_stats: dict[int, dict[str, dict]] = {}
    layer_timing: dict[str, float] = {}
    total_sib_runs = 0

    for layer_idx in (1, 2, 3):
        layer_csv = work_dir / f"siblings/shard_{shard_idx:02d}_L{layer_idx}.csv"
        if not layer_csv.is_file():
            continue
        layer_in_map = load_csv_map(layer_csv)
        layer_ids = [pid for pid in all_ids if pid in layer_in_map]
        if not layer_ids:
            continue
        total_sib_runs += len(layer_ids)

        out_csv = output_dir / f"sched_s{shard_idx}_L{layer_idx}.csv"
        out_json = output_dir / f"sched_s{shard_idx}_L{layer_idx}_stats.json"
        run_args = [
            str(bin_path),
            "--puzzles", str(puzzles_csv),
            "--init", str(layer_csv),
            "--ids", ",".join(layer_ids),
            "--seconds-tier1", f"{SECONDS_TIER1:.1f}",
            "--seconds-tier2", f"{SECONDS_TIER2:.1f}",
            "--pure-topo-frac", f"{PURE_TOPO_FRAC:.2f}",
            "--threads", str(threads),
            "--seed", str(BASE_SEED + shard_idx * 100 + layer_idx),
            "--out-csv", str(out_csv),
            "--out-json", str(out_json),
        ]
        timeout_sec = max(600, int(len(layer_ids) * SECONDS_TIER1 * 2 + 300))
        r_rc, r_to, r_dt, r_out, r_err = run_cmd(run_args, work_dir, env, timeout_sec)
        (output_dir / f"sched_s{shard_idx}_L{layer_idx}.log").write_text(
            f"$ {' '.join(run_args)}\nrc={r_rc} to={r_to} dt={r_dt}s\n{r_out}\n{r_err}\n",
            encoding="utf-8",
        )
        print(
            f"[Stage 1 s{shard_idx} L{layer_idx}] n={len(layer_ids)} rc={r_rc} to={r_to} dt={r_dt}s",
            flush=True,
        )
        if r_rc != 0 or r_to:
            print(r_out[-2500:], flush=True)
            print(r_err[-2500:], flush=True)
            raise RuntimeError(f"Min-peak sched L{layer_idx} failed: rc={r_rc} to={r_to}")

        layer_timing[f"L{layer_idx}_sec"] = r_dt
        layer_outputs[layer_idx] = load_csv_map(out_csv)
        jobj = json.loads(out_json.read_text(encoding="utf-8"))
        layer_stats[layer_idx] = {r["id"]: r for r in jobj.get("results", [])}

    # =========================================================================
    # Stage 2: Exact verification & strict monotone best selection vs init_139033
    # =========================================================================
    best_rows: list[tuple[str, str]] = []
    per_puzzle: list[dict] = []

    init_ops_sum = 0
    final_ops_sum = 0
    init_pk48 = 0
    final_pk48 = 0
    total_pk_drop = 0
    switched_ops = 0
    switched_peak = 0

    for pid in all_ids:
        pz = puzzles[pid]
        init_p = init_map[pid]
        init_vr = verify_program(pz, json.loads(init_p), compute_diagnostics=True)
        if not init_vr.valid:
            raise RuntimeError(f"Invalid frozen init program for {pid}: {init_vr.error}")

        chosen_p = init_p
        chosen_vr = init_vr
        chosen_lineage = "init_frozen"
        chosen_source = "init_frozen.csv"
        chosen_jrow = None
        best_tie = (init_vr.length, init_vr.peak_live_regs, 10**9, 10**18, 99)

        sib_entries = sib_manifest.get(pid, [])
        sib_by_layer = {idx + 1: ent for idx, ent in enumerate(sib_entries)}
        lineage_results = []

        for layer_idx in (1, 2, 3):
            if layer_idx not in layer_outputs or pid not in layer_outputs[layer_idx]:
                continue
            cand_p = layer_outputs[layer_idx][pid]
            jrow = layer_stats[layer_idx].get(pid, {})
            cvr = verify_program(pz, json.loads(cand_p), compute_diagnostics=True)
            s_ent = sib_by_layer.get(layer_idx, {})

            lrec = {
                "lineage": f"L{layer_idx}_sib",
                "source": s_ent.get("source", ""),
                "vset_sig": s_ent.get("vset_sig", ""),
                "sib_init_dups": s_ent.get("dup_count", 0),
                "sib_init_peak": s_ent.get("init_peak"),
                "valid": cvr.valid,
                "final_ops": cvr.length if cvr.valid else None,
                "final_peak": cvr.peak_live_regs if cvr.valid else None,
                "stage_a_peak": jrow.get("stage_a_peak"),
                "pure_topo_peak": jrow.get("pure_topo_peak"),
                "final_steps_at_peak": jrow.get("final_steps_at_peak"),
                "final_sum_live": jrow.get("final_sum_live"),
                "dedup_saved_ops": jrow.get("dedup_saved_ops", 0),
                "dce_saved_ops": jrow.get("dce_saved_ops", 0),
                "rewire_accepts": jrow.get("rewire_accepts", 0),
                "total_ms": jrow.get("total_ms", 0.0),
            }
            lineage_results.append(lrec)

            if not cvr.valid:
                continue

            strictly_better_than_init = (
                cvr.length < init_vr.length
                or (cvr.length == init_vr.length and cvr.peak_live_regs < init_vr.peak_live_regs)
            )
            if strictly_better_than_init:
                st_pk = int(jrow.get("final_steps_at_peak", 10**9))
                sm_lv = int(jrow.get("final_sum_live", 10**18))
                cand_tie = (cvr.length, cvr.peak_live_regs, st_pk, sm_lv, layer_idx)
                if cand_tie < best_tie:
                    best_tie = cand_tie
                    chosen_p = cand_p
                    chosen_vr = cvr
                    chosen_lineage = f"L{layer_idx}_sib"
                    chosen_source = s_ent.get("source", "")
                    chosen_jrow = jrow

        best_rows.append((pid, chosen_p))
        init_ops_sum += init_vr.length
        final_ops_sum += chosen_vr.length
        if init_vr.peak_live_regs == 48:
            init_pk48 += 1
        if chosen_vr.peak_live_regs == 48:
            final_pk48 += 1
        pk_drop = init_vr.peak_live_regs - chosen_vr.peak_live_regs
        total_pk_drop += pk_drop
        delta_ops = chosen_vr.length - init_vr.length
        switched = chosen_lineage != "init_frozen"
        if delta_ops < 0:
            switched_ops += 1
        elif switched and pk_drop > 0:
            switched_peak += 1

        per_puzzle.append({
            "id": pid,
            "n_siblings_run": len(lineage_results),
            "init_ops": init_vr.length,
            "final_ops": chosen_vr.length,
            "delta_ops": delta_ops,
            "init_peak": init_vr.peak_live_regs,
            "final_peak": chosen_vr.peak_live_regs,
            "peak_drop": pk_drop,
            "switched_to_sibling": switched,
            "winning_lineage": chosen_lineage,
            "winning_source": chosen_source,
            "winning_dedup_saved_ops": int(chosen_jrow.get("dedup_saved_ops", 0)) if chosen_jrow else 0,
            "winning_dce_saved_ops": int(chosen_jrow.get("dce_saved_ops", 0)) if chosen_jrow else 0,
            "winning_stage_a_peak": chosen_jrow.get("stage_a_peak") if chosen_jrow else None,
            "winning_pure_topo_peak": chosen_jrow.get("pure_topo_peak") if chosen_jrow else None,
            "lineages": lineage_results,
        })

    write_csv_rows(output_dir / f"shard_{shard_idx:02d}_best.csv", best_rows)
    (output_dir / f"shard_{shard_idx:02d}_selection_stats.json").write_text(
        json.dumps({"shard_index": shard_idx, "results": per_puzzle}, indent=2) + "\n",
        encoding="utf-8",
    )

    summary = {
        "shard_index": shard_idx,
        "n_puzzles": len(all_ids),
        "total_sib_runs": total_sib_runs,
        "puzzle_ids": all_ids,
        "build_rel_dt": rel_dt,
        "build_asan_dt": asan_dt,
        "asan_rc": t_rc,
        "asan_dt": t_dt,
        "layer_timing": layer_timing,
        "init_ops": init_ops_sum,
        "final_ops": final_ops_sum,
        "delta_ops": final_ops_sum - init_ops_sum,
        "init_pk48": init_pk48,
        "final_pk48": final_pk48,
        "switched_ops": switched_ops,
        "switched_peak_only": switched_peak,
        "switched_total": switched_ops + switched_peak,
        "total_pk_drop": total_pk_drop,
        "total_wall_sec": round(time.perf_counter() - t_total, 2),
    }
    (output_dir / f"min_peak_siblings200_s{shard_idx}_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"[DONE s{shard_idx}] puzzles={len(all_ids)} sib_runs={total_sib_runs} "
        f"ops={init_ops_sum}->{final_ops_sum}({final_ops_sum - init_ops_sum:+d}) "
        f"switched={switched_ops}ops+{switched_peak}pk pk_drop={total_pk_drop} "
        f"pk48={init_pk48}->{final_pk48} wall={summary['total_wall_sec']}s",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''


def load_csv_map(path: Path) -> Dict[str, str]:
    out: Dict[str, str] = {}
    with path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            out[row["id"].strip()] = row["program"].strip()
    return out


def write_csv_rows(path: Path, rows: List[Tuple[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["id", "program"])
        w.writerows(rows)


def canonical_sigs(pz: Puzzle, ops: list) -> Tuple[str, frozenset[int], int]:
    """Compute canonical value-set hash (matching TASK-115), value frozenset, and rematerialized dup count."""
    regs: List[int] = [0] * pz.registers
    for idx, sv in enumerate(pz.starting_values):
        regs[idx] = sv
    seen = set(pz.starting_values)
    vals: List[int] = []
    dups = 0
    for op, i, j, d in ops:
        a = regs[i]
        b = regs[j]
        if op == "+":
            v = a + b
        elif op == "-":
            v = a - b
        elif op == "*":
            v = a * b
        elif op == "/":
            v = a // b
        else:
            raise ValueError(f"Unknown op {op}")
        regs[d] = v
        if v in seen:
            dups += 1
        seen.add(v)
        vals.append(v)
    vset = frozenset(vals)
    vsig = hashlib.sha1(json.dumps(sorted(vset)).encode("utf-8")).hexdigest()[:16]
    return vsig, vset, dups


def source_rank(rel: str) -> int:
    """Prefer high-signal run-level pools (crossed_pool, _best, _raw) over deep shard/backup copies."""
    if "crossed_pool.csv" in rel:
        return 0
    if rel.startswith("runs/") and rel.endswith("_best.csv") and "/pulled/" not in rel:
        return 1
    if rel.startswith("runs/") and "/pulled/" not in rel and "/pools/" not in rel:
        return 2
    if rel.startswith("runs/"):
        return 3
    return 4


def jaccard_distance(a: frozenset[int], b: frozenset[int]) -> float:
    u = len(a | b)
    if u == 0:
        return 0.0
    return 1.0 - (len(a & b) / u)


def select_diverse_siblings(
    init_vset: frozenset[int],
    cand_dict: Dict[str, dict],
    max_k: int = MAX_SIBS_PER_PUZZLE,
) -> List[dict]:
    """Select up to max_k most-diverse distinct equal-length siblings.
    Prioritize any sibling with dup_count > 0 (direct canonical-DAG dedup opportunity!),
    then greedily maximize minimum Jaccard distance to {init_vset} U chosen_vsets."""
    remaining = list(cand_dict.values())
    chosen: List[dict] = []
    chosen_vsets: List[frozenset[int]] = [init_vset]

    # 1. Always take dup_count > 0 candidates first (ordered by highest dup_count, max Jaccard from init, lowest peak)
    dup_cands = [c for c in remaining if c["dup_count"] > 0]
    dup_cands.sort(
        key=lambda c: (
            -c["dup_count"],
            -jaccard_distance(c["vset"], init_vset),
            c["init_peak"],
            c["src_rank"],
            c["source"],
        )
    )
    for c in dup_cands[:max_k]:
        chosen.append(c)
        chosen_vsets.append(c["vset"])
        remaining.remove(c)

    # 2. Greedy farthest-point diversity selection for remaining slots
    while len(chosen) < max_k and remaining:
        best_c = None
        best_key = None
        for c in remaining:
            min_dist = min(jaccard_distance(c["vset"], cv) for cv in chosen_vsets)
            dist_init = jaccard_distance(c["vset"], init_vset)
            # Maximize min_dist, then dist_init, then prefer lower peak and cleaner source
            key = (round(min_dist, 6), round(dist_init, 6), -c["init_peak"], -c["src_rank"], c["source"])
            if best_key is None or key > best_key:
                best_key = key
                best_c = c
        assert best_c is not None
        chosen.append(best_c)
        chosen_vsets.append(best_c["vset"])
        remaining.remove(best_c)

    return chosen


def build_cohort_and_siblings() -> dict[str, Any]:
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    SIBLINGS_DIR.mkdir(parents=True, exist_ok=True)
    SHARDS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Freeze submissions/cleanroom_wave8_current.csv -> init_139033.csv
    shutil.copy2(SOURCE_CSV, INIT_FROZEN_FULL_PATH)
    init_map = load_csv_map(INIT_FROZEN_FULL_PATH)
    assert len(init_map) == 1000, f"Expected 1000 scored rows in {SOURCE_CSV}, got {len(init_map)}"

    puzzles = load_puzzles(WORKSPACE_ROOT / "data/puzzles.csv")
    scored_meta = json.loads(META_JSON.read_text(encoding="utf-8"))["puzzles"]

    init_info: Dict[str, dict] = {}
    source_total_ops = 0
    source_pk48 = 0
    for pid, pstr in sorted(init_map.items()):
        pz = puzzles[pid]
        ops = json.loads(pstr)
        vr = verify_program(pz, ops, compute_diagnostics=True)
        assert vr.valid, f"Invalid init program for {pid}: {vr.error}"
        source_total_ops += vr.length
        if vr.peak_live_regs == 48:
            source_pk48 += 1
        vsig, vset, dups = canonical_sigs(pz, ops)
        init_info[pid] = {
            "id": pid,
            "family": scored_meta[pid]["predicted_family"],
            "ceiling_band": scored_meta[pid]["ceiling_band"],
            "max_bits": max(t.bit_length() for t in pz.targets),
            "n_targets": len(pz.targets),
            "init_ops": vr.length,
            "init_peak": vr.peak_live_regs,
            "init_vsig": vsig,
            "init_vset": vset,
            "init_dups": dups,
        }

    non_tiny_ids = {pid for pid, inf in init_info.items() if inf["family"] != "tiny"}

    # 2. Load TASK-115 already-tested (pid, vset_sig) exclusion map
    t115_tested: Dict[str, set[str]] = defaultdict(set)
    if T115_SIBLINGS_MANIFEST.is_file():
        t115_man = json.loads(T115_SIBLINGS_MANIFEST.read_text(encoding="utf-8"))
        for pid, slist in t115_man.items():
            for s in slist:
                t115_tested[pid].add(s["vset_sig"])

    # 3. Scan ALL clean-room CSVs in runs/ + store/backups/*.json
    # pid -> vsig -> candidate dict
    cands: Dict[str, Dict[str, dict]] = defaultdict(dict)
    csv_files_scanned = 0
    backup_files_scanned = 0

    def consider(pid: str, ops: list, pstr: str, rel: str) -> None:
        if pid not in non_tiny_ids:
            return
        inf = init_info[pid]
        if len(ops) != inf["init_ops"]:
            return
        try:
            vsig, vset, dups = canonical_sigs(puzzles[pid], ops)
        except Exception:
            return
        if vsig == inf["init_vsig"]:
            return
        if vsig in t115_tested.get(pid, set()):
            return
        srank = source_rank(rel)
        prev = cands[pid].get(vsig)
        # Skip expensive full verify if an existing candidate already has strictly better dup_count
        if prev is not None and dups < prev["dup_count"]:
            return
        vr = verify_program(puzzles[pid], ops, compute_diagnostics=True)
        if not vr.valid or vr.length != inf["init_ops"]:
            return
        key = (-dups, vr.peak_live_regs, srank, len(Path(rel).parts), rel)
        if prev is None or key < prev["sort_key"]:
            cands[pid][vsig] = {
                "sort_key": key,
                "vset_sig": vsig,
                "vset": vset,
                "dup_count": dups,
                "init_peak": vr.peak_live_regs,
                "src_rank": srank,
                "source": rel,
                "program_str": pstr,
            }

    for cf in sorted((WORKSPACE_ROOT / "runs").rglob("*.csv")):
        rel = str(cf.relative_to(WORKSPACE_ROOT))
        if "dataset_snapshot" in rel or "kaggle_min_peak_siblings200" in rel:
            continue
        try:
            with cf.open("r", encoding="utf-8", newline="") as f:
                r = csv.reader(f)
                hdr = next(r, None)
                if not hdr or hdr[:2] != ["id", "program"]:
                    continue
                csv_files_scanned += 1
                for row in r:
                    if len(row) < 2:
                        continue
                    pid = row[0].strip()
                    if pid not in non_tiny_ids:
                        continue
                    pstr = row[1].strip()
                    if pstr == init_map[pid]:
                        continue
                    try:
                        ops = json.loads(pstr)
                    except Exception:
                        continue
                    if isinstance(ops, list) and len(ops) == init_info[pid]["init_ops"]:
                        consider(pid, ops, pstr, rel)
        except Exception:
            continue

    for bf in sorted((WORKSPACE_ROOT / "store/backups").glob("*.json")):
        rel = str(bf.relative_to(WORKSPACE_ROOT))
        try:
            obj = json.loads(bf.read_text(encoding="utf-8"))
        except Exception:
            continue
        progs_d = obj.get("programs") if isinstance(obj, dict) else None
        if not isinstance(progs_d, dict):
            continue
        backup_files_scanned += 1
        for pid, entry in progs_d.items():
            if pid not in non_tiny_ids:
                continue
            ops = entry.get("program") if isinstance(entry, dict) else (entry if isinstance(entry, list) else None)
            if isinstance(ops, list) and len(ops) == init_info[pid]["init_ops"]:
                pstr = json.dumps(ops, separators=(",", ":"))
                if pstr != init_map[pid]:
                    consider(pid, ops, pstr, rel)

    total_sibling_bearing_puzzles = len(cands)
    total_distinct_siblings_discovered = sum(len(v) for v in cands.values())

    # 4. Rank all sibling-bearing puzzles by exact priority:
    #    max_bits >= 46 first, then peak_live desc, then n_distinct_siblings desc, then ops desc
    ranked_pids = sorted(
        cands.keys(),
        key=lambda pid: (
            0 if init_info[pid]["max_bits"] >= 46 else 1,
            -init_info[pid]["init_peak"],
            -len(cands[pid]),
            -init_info[pid]["init_ops"],
            pid,
        ),
    )
    selected_pids = ranked_pids[:MAX_COHORT]

    # 5. Select up to 3 most-diverse distinct equal-length siblings per selected puzzle
    selected_items: List[dict] = []
    siblings_manifest: Dict[str, List[dict]] = {}
    selected_sib_progs: Dict[str, List[Tuple[str, dict]]] = {}

    for rank_idx, pid in enumerate(selected_pids, start=1):
        inf = init_info[pid]
        chosen = select_diverse_siblings(inf["init_vset"], cands[pid], max_k=MAX_SIBS_PER_PUZZLE)
        sib_meta_list = []
        selected_sib_progs[pid] = []
        for l_idx, c in enumerate(chosen, start=1):
            jdist = round(jaccard_distance(c["vset"], inf["init_vset"]), 4)
            smeta = {
                "lineage": f"L{l_idx}_sib",
                "source": c["source"],
                "vset_sig": c["vset_sig"],
                "dup_count": c["dup_count"],
                "init_ops": inf["init_ops"],
                "init_peak": c["init_peak"],
                "jaccard_dist_vs_init": jdist,
            }
            sib_meta_list.append(smeta)
            selected_sib_progs[pid].append((c["program_str"], smeta))

        siblings_manifest[pid] = sib_meta_list
        est_sec = sum(SECONDS_TIER1 if sm["init_peak"] >= 48 else SECONDS_TIER2 for sm in sib_meta_list)
        selected_items.append({
            "rank": rank_idx,
            "id": pid,
            "family": inf["family"],
            "ceiling_band": inf["ceiling_band"],
            "max_bits": inf["max_bits"],
            "n_targets": inf["n_targets"],
            "init_ops": inf["init_ops"],
            "init_peak": inf["init_peak"],
            "total_archive_siblings": len(cands[pid]),
            "selected_siblings": len(sib_meta_list),
            "has_dup_sibling": any(sm["dup_count"] > 0 for sm in sib_meta_list),
            "t115_had_prior_siblings": pid in t115_tested and len(t115_tested[pid]) > 0,
            "est_sec": round(est_sec, 1),
        })

    # 6. Snake-balance each sibling-count stratum (3, 2, 1) across worker-01 and worker-02
    #    so puzzle count (100/100), sibling runs (~168/169), pk48 (1/1), and est_wall are all balanced!
    n_shards = len(WORKER_SLUGS)
    buckets: List[List[dict]] = [[] for _ in range(n_shards)]
    for k_sibs in (3, 2, 1):
        group = sorted(
            [x for x in selected_items if x["selected_siblings"] == k_sibs],
            key=lambda x: (-x["init_peak"], -x["est_sec"], -x["init_ops"], x["id"]),
        )
        start_s = 0 if len(buckets[0]) <= len(buckets[1]) else 1
        for idx, item in enumerate(group):
            block = idx // n_shards
            pos = idx % n_shards
            s_idx = ((pos + start_s) % n_shards) if (block % 2 == 0) else ((n_shards - 1 - pos + start_s) % n_shards)
            item["shard_index"] = s_idx
            buckets[s_idx].append(item)

    for s_idx, b in enumerate(buckets):
        b.sort(key=lambda x: (-x["init_peak"], -x["init_ops"], x["id"]))

    # 7. Write init_cohort200.csv, sibling layer CSVs per shard, manifests, and shard files
    write_csv_rows(INIT_COHORT_PATH, [(it["id"], init_map[it["id"]]) for it in selected_items])
    (SIBLINGS_DIR / "siblings_manifest.json").write_text(
        json.dumps(siblings_manifest, indent=2) + "\n", encoding="utf-8"
    )

    # Clear old sibling layer files
    for old_f in SIBLINGS_DIR.glob("shard_*_L*.csv"):
        old_f.unlink()

    shard_stats = []
    for s_idx, b in enumerate(buckets):
        (SHARDS_DIR / f"shard_{s_idx:02d}_items.json").write_text(
            json.dumps(b, indent=2) + "\n", encoding="utf-8"
        )
        layer_counts = {}
        for l_idx in (1, 2, 3):
            rows = []
            for it in b:
                pid = it["id"]
                plist = selected_sib_progs[pid]
                if len(plist) >= l_idx:
                    rows.append((pid, plist[l_idx - 1][0]))
            layer_counts[f"L{l_idx}"] = len(rows)
            if rows:
                write_csv_rows(SIBLINGS_DIR / f"shard_{s_idx:02d}_L{l_idx}.csv", rows)

        shard_stats.append({
            "shard_index": s_idx,
            "worker_slug": WORKER_SLUGS[s_idx],
            "n_puzzles": len(b),
            "total_sib_runs": sum(it["selected_siblings"] for it in b),
            "layer_counts": layer_counts,
            "families": dict(sorted(Counter(it["family"] for it in b).items())),
            "init_ops": sum(it["init_ops"] for it in b),
            "init_pk48": sum(1 for it in b if it["init_peak"] == 48),
            "init_pk47": sum(1 for it in b if it["init_peak"] == 47),
            "dup_sib_puzzles": sum(1 for it in b if it["has_dup_sibling"]),
            "est_sched_sec": round(sum(it["est_sec"] for it in b), 1),
            "est_total_wall_min": round((sum(it["est_sec"] for it in b) + 60.0) / 60.0, 1),
        })

    # Verify strict wall-clock safety <= 45 min
    for st in shard_stats:
        assert st["est_total_wall_min"] <= 45.0, f"Shard {st['shard_index']} est_wall {st['est_total_wall_min']}m > 45m!"

    total_sib_runs = sum(it["selected_siblings"] for it in selected_items)
    cohort = {
        "source_csv": str(SOURCE_CSV.relative_to(WORKSPACE_ROOT)),
        "source_total_ops": source_total_ops,
        "source_pk48_count": source_pk48,
        "csv_files_scanned": csv_files_scanned,
        "backup_files_scanned": backup_files_scanned,
        "t115_excluded_puzzles": sum(1 for v in t115_tested.values() if v),
        "t115_excluded_vsigs": sum(len(v) for v in t115_tested.values()),
        "total_sibling_bearing_puzzles_in_archive": total_sibling_bearing_puzzles,
        "total_distinct_siblings_in_archive": total_distinct_siblings_discovered,
        "n_puzzles": len(selected_items),
        "total_selected_siblings": total_sib_runs,
        "selected_sib_distribution": dict(sorted(Counter(it["selected_siblings"] for it in selected_items).items())),
        "bits_ge46_count": sum(1 for it in selected_items if it["max_bits"] >= 46),
        "init_ops_total": sum(it["init_ops"] for it in selected_items),
        "init_pk48_count": sum(1 for it in selected_items if it["init_peak"] == 48),
        "init_pk47_count": sum(1 for it in selected_items if it["init_peak"] == 47),
        "dup_sib_puzzles": [it["id"] for it in selected_items if it["has_dup_sibling"]],
        "t115_puzzles_with_new_siblings_included": [it["id"] for it in selected_items if it["t115_had_prior_siblings"]],
        "families": dict(sorted(Counter(it["family"] for it in selected_items).items())),
        "seconds_tier1": SECONDS_TIER1,
        "seconds_tier2": SECONDS_TIER2,
        "pure_topo_frac": PURE_TOPO_FRAC,
        "shard_stats": shard_stats,
        "shard_0_ids": [it["id"] for it in buckets[0]],
        "shard_1_ids": [it["id"] for it in buckets[1]],
        "puzzles": selected_items,
    }
    COHORT_PATH.write_text(json.dumps(cohort, indent=2) + "\n", encoding="utf-8")
    return cohort


def stage_cleanroom_snapshot() -> None:
    if SNAP_DIR.exists():
        shutil.rmtree(SNAP_DIR)
    for sub in ("cpp/min_peak_sched", "src", "siblings", "shards"):
        (SNAP_DIR / sub).mkdir(parents=True, exist_ok=True)

    for p in sorted((WORKSPACE_ROOT / "cpp/min_peak_sched").iterdir()):
        if p.is_file() and (p.name == "Makefile" or p.suffix in (".hpp", ".cpp")):
            shutil.copy2(p, SNAP_DIR / "cpp/min_peak_sched" / p.name)

    for fname in ("__init__.py", "verifier.py"):
        shutil.copy2(WORKSPACE_ROOT / "src" / fname, SNAP_DIR / "src" / fname)

    shutil.copy2(INIT_COHORT_PATH, SNAP_DIR / "init_cohort200.csv")

    for sf in sorted(SIBLINGS_DIR.iterdir()):
        if sf.is_file():
            shutil.copy2(sf, SNAP_DIR / "siblings" / sf.name)

    for shf in sorted(SHARDS_DIR.iterdir()):
        if shf.is_file():
            shutil.copy2(shf, SNAP_DIR / "shards" / shf.name)

    runner_p = SNAP_DIR / "min_peak_siblings200_worker.py"
    runner_p.write_text(WORKER_RUNNER_SRC, encoding="utf-8")
    runner_p.chmod(0o755)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    cohort = build_cohort_and_siblings()
    print(
        f"[COHORT] archive={cohort['total_sibling_bearing_puzzles_in_archive']}p "
        f"({cohort['total_distinct_siblings_in_archive']} distinct vsigs) -> "
        f"selected={cohort['n_puzzles']}p ({cohort['total_selected_siblings']} sibling runs, "
        f"dist={cohort['selected_sib_distribution']})\n"
        f"  source_1000={cohort['source_total_ops']} ops (pk48={cohort['source_pk48_count']}) | "
        f"cohort_init_ops={cohort['init_ops_total']} | bits>=46={cohort['bits_ge46_count']}/{cohort['n_puzzles']}\n"
        f"  families={cohort['families']} | pk48={cohort['init_pk48_count']} pk47={cohort['init_pk47_count']}\n"
        f"  dup_sib_puzzles={cohort['dup_sib_puzzles']}\n"
        f"  t115_puzzles_with_new_siblings={cohort['t115_puzzles_with_new_siblings_included']}",
        flush=True,
    )
    for st in cohort["shard_stats"]:
        print(
            f"  shard {st['shard_index']} ({st['worker_slug']}): n={st['n_puzzles']} "
            f"sib_runs={st['total_sib_runs']} layers={st['layer_counts']} "
            f"fam={st['families']} ops={st['init_ops']} pk48={st['init_pk48']} pk47={st['init_pk47']} "
            f"est_wall={st['est_total_wall_min']}m ({st['est_sched_sec']}s sched)",
            flush=True,
        )

    shard_ids = [list(cohort["shard_0_ids"]), list(cohort["shard_1_ids"])]

    quota_before = get_quota_summary()
    print(f"[QUOTA BEFORE] GPU used={quota_before['resources']['GPU']['used_hours']}h", flush=True)

    stage_cleanroom_snapshot()
    username = get_username()
    dataset_ref = f"{username}/{DATASET_SLUG}"

    staged = build_staged_dataset(
        slug=DATASET_SLUG,
        title=DATASET_TITLE,
        username=username,
        includes=["cpp", "src", "init_cohort200.csv", "siblings", "shards", "min_peak_siblings200_worker.py"],
        workspace_root=SNAP_DIR,
    )
    print(
        f"[STAGE] {staged['file_count']} files, {staged['tar_bytes']/1e6:.2f} MB, "
        f"sha256={staged['tar_sha256'][:16]}...",
        flush=True,
    )
    if args.dry_run:
        return 0

    import kaggle
    api = kaggle.api

    # Safety guard: ensure worker-01 and worker-02 are strictly idle and private CPU-only
    assert len(WORKER_SLUGS) == 2, "CONCURRENCY GUARDRAIL: must launch EXACTLY 2 CPU shards!"
    for slug_tail in WORKER_SLUGS:
        kref = f"{username}/{slug_tail}"
        st = api.kernels_status(kref)
        state = str(getattr(st, "status", st)).split(".")[-1].upper()
        if state in ("RUNNING", "QUEUED"):
            raise RuntimeError(f"Worker slot {kref} is busy ({state})! Refusing to overwrite active run.")
        pre_srv = verify_kernel_private_on_server(kref)
        if not pre_srv.get("is_private") or pre_srv.get("enable_gpu") or pre_srv.get("enable_tpu") or pre_srv.get("enable_internet"):
            raise RuntimeError(f"PRE-PUSH SAFETY CHECK FAILED for {kref}: {pre_srv}")
        print(f"[IDLE CHECK] {kref} -> {state} private={pre_srv['is_private']} gpu={pre_srv['enable_gpu']} (OK)", flush=True)

    pushed = push_private_dataset(
        stage_dir=Path(str(staged["stage_dir"])),
        dataset_ref=dataset_ref,
        version_notes="TASK-117 Wave 21 2xCPU Multi-Lineage min_peak_sched Sibling Mining Sweep (top 200 sibling-bearing puzzles, up to 3 diverse distinct equal-length siblings each)",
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
            "time_budget_sec": 3600,
            "build_timeout_sec": 300,
            "competition_slug": COMPETITION_SLUG,
            "dataset_ref": dataset_ref,
            "build_cmd": "true",
            "run_cmd": "python3 /tmp/santa_work/min_peak_siblings200_worker.py {shard_spec}",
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
        if not smeta["is_private"]:
            raise RuntimeError(f"PRIVACY VIOLATION: {kernel_ref} is not private!")
        ver = (
            getattr(resp, "versionNumber", None)
            or getattr(resp, "version_number", None)
            or smeta.get("current_version_number")
        )
        print(
            f"[PUSHED] shard {s_idx}: {kernel_ref} v{ver} private={smeta['is_private']} "
            f"gpu={smeta['enable_gpu']} tpu={smeta.get('enable_tpu')} net={smeta['enable_internet']} n_ids={len(ids)}",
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
        "dataset_version": pushed.get("version_number"),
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
