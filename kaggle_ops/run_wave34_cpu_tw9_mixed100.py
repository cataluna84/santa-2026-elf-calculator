"""wave34 cpu tw9 mixed100: prepare private worker files or verify existing outputs."""
from __future__ import annotations

import argparse
import csv
import glob
import json
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORKSPACE_ROOT))

from kaggle_ops.common import (
    COMPETITION_SLUG, DEFAULT_GENERATED_DIR, enforce_private_kernel_metadata,
    slugify_title_from_slug,
)
from kaggle_ops.cpu_archive import OWNER, dataset, worker
from kaggle_ops.cpu_archive import stage_bundle as build_staged_dataset
from kaggle_ops.worker_template import render_worker_script
from src.verifier import load_puzzles, verify_program

csv.field_size_limit(16 * 1024 * 1024)

BATCH_ID = "wave34_cpu_tw9_mixed100"
DATASET_SLUG = dataset(BATCH_ID)
DATASET_TITLE = "Santa 2026 Wave34 CPU TW9 Mixed100"

WORKER_SLUGS: Tuple[str, ...] = (
    worker(1),
    worker(2),
    worker(3),
    worker(4),
    worker(5),
)
NUM_SHARDS = len(WORKER_SLUGS)
TARGET_COHORT_SIZE = 100
BASE_SEED = 340202600
SEC_PER_PUZZLE = 360
ISLANDS_PER_PUZZLE = 4
THREADS = 4
CHUNK_SIZE = 4

RUN_DIR = WORKSPACE_ROOT / "runs" / BATCH_ID
GEN_DIR = DEFAULT_GENERATED_DIR / BATCH_ID
HEAD_CSV = WORKSPACE_ROOT / "submissions" / "cleanroom_wave8_current.csv"
PUZZLES_CSV = WORKSPACE_ROOT / "data" / "puzzles.csv"
META_JSON = WORKSPACE_ROOT / "benchmarks" / "scored_metadata.json"

EXCL_WAVE33_CSV = WORKSPACE_ROOT / "runs/wave33_cpu_tw9_memetic80/new_head_80.csv"
WAVE31_ANALYSIS_JSON = WORKSPACE_ROOT / "runs/wave31_cpu_tw9_memetic151/local_analysis.json"

WINNER_SOURCES: List[Tuple[str, Path]] = [
    ("w30_mix5564", WORKSPACE_ROOT / "runs/wave30_regbeam_mix5564/winners_mix5564.csv"),
    ("w30_mix3654", WORKSPACE_ROOT / "runs/wave30_regbeam_v4_mix3654/winners_v4_mix3654.csv"),
    ("w30_shmulmix12", WORKSPACE_ROOT / "runs/wave30_regbeam_v4_shmulmix12/winners_v4_shmulmix12.csv"),
    ("w31_ind60_mix14", WORKSPACE_ROOT / "runs/wave31_regbeam_v5_ind60_mix14/winners_v5_ind60_mix14.csv"),
]

MID_POOL_SOURCES: List[Tuple[str, Path]] = [
    ("w30_mix5564_arm1", WORKSPACE_ROOT / "runs/wave30_regbeam_mix5564/arm1_cold.csv"),
    ("w30_mix5564_arm2a", WORKSPACE_ROOT / "runs/wave30_regbeam_mix5564/arm2a_cold_gpuwarm.csv"),
    ("w30_mix5564_win", WORKSPACE_ROOT / "runs/wave30_regbeam_mix5564/winners_mix5564.csv"),
    ("w30_mix3654_arm1", WORKSPACE_ROOT / "runs/wave30_regbeam_v4_mix3654/arm1_cold.csv"),
    ("w30_mix3654_arm2a", WORKSPACE_ROOT / "runs/wave30_regbeam_v4_mix3654/arm2a_cold_gpuwarm.csv"),
    ("w30_mix3654_win", WORKSPACE_ROOT / "runs/wave30_regbeam_v4_mix3654/winners_v4_mix3654.csv"),
    ("w30_shmul12_arm1", WORKSPACE_ROOT / "runs/wave30_regbeam_v4_shmulmix12/arm1_cold.csv"),
    ("w30_shmul12_arm2a", WORKSPACE_ROOT / "runs/wave30_regbeam_v4_shmulmix12/arm2a_cold_gpuwarm.csv"),
    ("w30_shmul12_win", WORKSPACE_ROOT / "runs/wave30_regbeam_v4_shmulmix12/winners_v4_shmulmix12.csv"),
]

SNAP_BACKUP = WORKSPACE_ROOT / "store/backups/snapshot_20261221T110459_316998Z_manual.json"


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


def write_csv_map(path: Path, ids: List[str], prog_map: Dict[str, str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "program"])
        for pid in ids:
            if pid in prog_map:
                w.writerow([pid, prog_map[pid]])


def replay_intermediate_values(starts: List[int], targets: Set[int], prog_json: str, registers: int) -> Set[int]:
    regs = [0] * registers
    for idx, v in enumerate(starts):
        regs[idx] = v
    fixed = set(starts) | targets
    vals: Set[int] = set()
    for op, i, j, d in json.loads(prog_json):
        if op == 0 or op == "+":
            v = regs[i] + regs[j]
        elif op == 1 or op == "-":
            v = regs[i] - regs[j]
        elif op == 2 or op == "*":
            v = regs[i] * regs[j]
        elif op == 3 or op == "/":
            v = regs[i] // regs[j]
        else:
            raise ValueError(f"Unsupported op {op}")
        regs[d] = v
        if v not in fixed:
            vals.add(v)
    return vals


def jaccard_dist(a: Set[int], b: Set[int]) -> float:
    u = a | b
    if not u:
        return 0.0
    return 1.0 - (len(a & b) / len(u))


def run_cli_verifier(csv_path: Path) -> Tuple[bool, Dict[str, Any]]:
    cp = subprocess.run(
        [
            sys.executable,
            "-m",
            "src.verifier",
            "--submission",
            str(csv_path),
            "--puzzles",
            str(PUZZLES_CSV),
            "--allow-partial",
            "--json",
        ],
        cwd=str(WORKSPACE_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    if cp.returncode != 0:
        print(f"[FAIL] src.verifier failed on {csv_path.name} (rc={cp.returncode}):\n{cp.stdout}\n{cp.stderr}")
        return False, {"returncode": cp.returncode, "stdout": cp.stdout, "stderr": cp.stderr}
    parsed = json.loads(cp.stdout)
    print(
        f"[VERIFIED] {csv_path.name}: valid={parsed.get('valid_count')}/{parsed.get('expected_count')} "
        f"total_score={parsed.get('total_score')} pk48={parsed.get('peak_live_at_cap_count')} errors={parsed.get('error_count')}",
        flush=True,
    )
    return True, parsed


def stage_cohort_and_shards() -> Dict[str, Any]:
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    staged_inputs_dir = RUN_DIR / "staged_inputs"
    staged_inputs_dir.mkdir(parents=True, exist_ok=True)

    puzzles = load_puzzles(PUZZLES_CSV)
    head_map = load_csv_map(HEAD_CSV)

    # Verify all 1,000 Head puzzles (read-only)
    head_vr: Dict[str, Any] = {}
    head_total_ops = 0
    head_pk48_count = 0
    for pid, prog in sorted(head_map.items()):
        vr = verify_program(puzzles[pid], prog, program_json=prog, compute_diagnostics=True)
        if not vr.valid:
            raise RuntimeError(f"Invalid current head for {pid}: {vr.error}")
        head_vr[pid] = vr
        head_total_ops += vr.length
        if vr.peak_live_regs >= 48:
            head_pk48_count += 1

    print(
        f"[stage] Read-only Head CSV: {len(head_map)} puzzles, total_ops={head_total_ops}, pk48={head_pk48_count}",
        flush=True,
    )

    raw_meta = json.loads(META_JSON.read_text(encoding="utf-8"))
    if isinstance(raw_meta, list):
        meta_map = {m["id"]: m for m in raw_meta}
    elif isinstance(raw_meta, dict) and "puzzles" in raw_meta:
        pzs = raw_meta["puzzles"]
        meta_map = {m["id"]: m for m in pzs} if isinstance(pzs, list) else pzs
    else:
        meta_map = raw_meta

    if not EXCL_WAVE33_CSV.is_file():
        raise FileNotFoundError(f"Missing exclusion CSV: {EXCL_WAVE33_CSV}")
    excl_157 = set(load_csv_map(EXCL_WAVE33_CSV).keys())

    if not WAVE31_ANALYSIS_JSON.is_file():
        raise FileNotFoundError(f"Missing analysis JSON: {WAVE31_ANALYSIS_JSON}")
    a149 = json.loads(WAVE31_ANALYSIS_JSON.read_text(encoding="utf-8"))
    t149_op_wins: Dict[str, int] = {
        r["id"]: int(r["delta_ops"])
        for r in a149["per_puzzle"]
        if int(r["delta_ops"]) < 0
    }
    t149_pk_wins: Set[str] = {
        r["id"]
        for r in a149["per_puzzle"]
        if int(r["delta_ops"]) == 0 and int(r["delta_peak"]) < 0
    }

    # 1) Union of Wave 30-31 mixed winners, strictly excluding 's 78 puzzles
    cohort_sources: Dict[str, List[str]] = defaultdict(list)
    for src_name, src_path in WINNER_SOURCES:
        if not src_path.is_file():
            raise FileNotFoundError(f"Missing required winner CSV: {src_path}")
        m = load_csv_map(src_path)
        for pid in m:
            fam = meta_map.get(pid, {}).get("predicted_family", "unknown")
            if fam != "mixed":
                continue
            if pid in excl_157:
                continue
            cohort_sources[pid].append(src_name)

    cand_rows: List[Dict[str, Any]] = []
    for pid, srcs in cohort_sources.items():
        vr_h = head_vr[pid]
        max_bits = max(t.bit_length() for t in puzzles[pid].targets)
        min_bits = min(t.bit_length() for t in puzzles[pid].targets)
        cand_rows.append({
            "id": pid,
            "source": srcs[-1],
            "all_sources": srcs,
            "t149_op_win": pid in t149_op_wins,
            "t149_delta_ops": t149_op_wins.get(pid, 0),
            "t149_pk_win": pid in t149_pk_wins,
            "family": "mixed",
            "band": "55-64b" if max_bits >= 55 else "36-54b",
            "max_bits": max_bits,
            "min_bits": min_bits,
            "n_targets": len(puzzles[pid].targets),
            "head_ops": vr_h.length,
            "head_peak": vr_h.peak_live_regs,
        })

    # Prioritize: (1) ALL op winners first, (2) highest current head_ops, (3) highest head_peak, (4) id
    cand_rows.sort(key=lambda x: (-(1 if x["t149_op_win"] else 0), -x["head_ops"], -x["head_peak"], x["id"]))
    if len(cand_rows) < TARGET_COHORT_SIZE:
        raise RuntimeError(f"Only {len(cand_rows)} eligible mixed candidates; need {TARGET_COHORT_SIZE}")
    selected_rows = cand_rows[:TARGET_COHORT_SIZE]
    cohort_ids = [r["id"] for r in selected_rows]
    cohort_set = set(cohort_ids)

    n_op149 = sum(1 for r in selected_rows if r["t149_op_win"])
    n_55 = sum(1 for r in selected_rows if r["band"] == "55-64b")
    n_36 = sum(1 for r in selected_rows if r["band"] == "36-54b")
    print(
        f"[stage] Selected exact top {len(selected_rows)} Wave 30-31 mixed puzzles "
        f"(excluded ={len(excl_157)}, eligible_pool={len(cand_rows)}, "
        f"t149_op_winners={n_op149}, 55-64b={n_55}, 36-54b={n_36}, "
        f"ops_range={min(r['head_ops'] for r in selected_rows)}..{max(r['head_ops'] for r in selected_rows)})",
        flush=True,
    )

    # 2) Build Multi-Parent Reverse-Memetic Pools:
    #    (a) old_pool_100.csv: earliest pre-Wave-30 overwritten Head from store/backups/overwritten_20261222T*.json
    backup_files_22 = [
        Path(p) for p in sorted(glob.glob(str(WORKSPACE_ROOT / "store/backups/overwritten_20261222T*.json")))
    ]
    old_map: Dict[str, str] = {}
    old_src: Dict[str, str] = {}
    for bf in backup_files_22:
        data = json.loads(bf.read_text(encoding="utf-8")).get("programs", {})
        for pid in cohort_ids:
            if pid in old_map or pid not in data:
                continue
            prog = data[pid]["program"]
            pstr = prog if isinstance(prog, str) else json.dumps(prog, separators=(",", ":"))
            if pstr == head_map[pid]:
                continue
            vr = verify_program(puzzles[pid], pstr, program_json=pstr, compute_diagnostics=True)
            if vr.valid:
                old_map[pid] = pstr
                old_src[pid] = bf.name

    missing_old = [pid for pid in cohort_ids if pid not in old_map]
    if missing_old:
        raise RuntimeError(f"Missing pre-Wave-30 backup donors for {len(missing_old)} puzzles: {missing_old[:10]}")

    #    (b) mid_pool_100.csv: distinct valid intermediate Wave 30 cold program (arm1/arm2a/winners),
    #        picking highest Jaccard distance from current Head among valid distinct Wave 30 cold variants.
    mid_loaded: List[Tuple[str, Dict[str, str]]] = [(name, load_csv_map(path)) for name, path in MID_POOL_SOURCES]
    mid_map: Dict[str, str] = {}
    mid_src: Dict[str, str] = {}

    #    (c) extra_pool_100.csv: distinct valid pre-Wave-30 manual snapshot donors (when distinct from head/old/mid)
    snap_data = (
        json.loads(SNAP_BACKUP.read_text(encoding="utf-8")).get("programs", {})
        if SNAP_BACKUP.is_file()
        else {}
    )
    extra_map: Dict[str, str] = {}
    extra_src: Dict[str, str] = {}

    items: List[Dict[str, Any]] = []
    new_map: Dict[str, str] = {}

    for row in selected_rows:
        pid = row["id"]
        pz = puzzles[pid]
        hprog = head_map[pid]
        oprog = old_map[pid]
        vr_old = verify_program(pz, oprog, program_json=oprog, compute_diagnostics=True)

        vs_head = replay_intermediate_values(pz.starting_values, set(pz.targets), hprog, pz.registers)
        vs_old = replay_intermediate_values(pz.starting_values, set(pz.targets), oprog, pz.registers)
        j_old = round(jaccard_dist(vs_head, vs_old), 5)

        mid_cands: List[Tuple[float, int, str, str]] = []
        for mname, mmap in mid_loaded:
            if pid not in mmap:
                continue
            pstr = mmap[pid]
            if pstr == hprog or pstr == oprog:
                continue
            vr_m = verify_program(pz, pstr, program_json=pstr, compute_diagnostics=True)
            if not vr_m.valid:
                continue
            vs_m = replay_intermediate_values(pz.starting_values, set(pz.targets), pstr, pz.registers)
            jm = jaccard_dist(vs_head, vs_m)
            mid_cands.append((jm, vr_m.length, mname, pstr))

        j_mid = 0.0
        mid_ops = None
        if mid_cands:
            mid_cands.sort(key=lambda x: (-x[0], x[1], x[2]))
            best_m = mid_cands[0]
            mid_map[pid] = best_m[3]
            mid_src[pid] = best_m[2]
            j_mid = round(best_m[0], 5)
            mid_ops = best_m[1]

        if pid in snap_data:
            sprog = snap_data[pid]["program"]
            sstr = sprog if isinstance(sprog, str) else json.dumps(sprog, separators=(",", ":"))
            if sstr != hprog and sstr != oprog and sstr != mid_map.get(pid):
                vr_s = verify_program(pz, sstr, program_json=sstr, compute_diagnostics=True)
                if vr_s.valid:
                    extra_map[pid] = sstr
                    extra_src[pid] = SNAP_BACKUP.name

        new_map[pid] = hprog
        item = dict(row)
        item.update({
            "old_ops": vr_old.length,
            "old_peak": vr_old.peak_live_regs,
            "old_donor_backup": old_src[pid],
            "jaccard_old_vs_head": j_old,
            "has_mid_donor": pid in mid_map,
            "mid_ops": mid_ops,
            "mid_donor_source": mid_src.get(pid),
            "jaccard_mid_vs_head": j_mid,
            "has_extra_donor": pid in extra_map,
            "extra_donor_backup": extra_src.get(pid),
        })
        items.append(item)

    # Order for balanced round-robin sharding: by (55-64b vs 36-54b, t149_op_win, head_ops desc, id)
    items.sort(key=lambda x: (-(1 if x["band"] == "55-64b" else 0), -(1 if x["t149_op_win"] else 0), -x["head_ops"], x["id"]))
    ordered_ids = [x["id"] for x in items]

    new_head_csv = RUN_DIR / "new_head_100.csv"
    old_pool_csv = RUN_DIR / "old_pool_100.csv"
    mid_pool_csv = RUN_DIR / "mid_pool_100.csv"
    extra_pool_csv = RUN_DIR / "extra_pool_100.csv"
    write_csv_map(new_head_csv, ordered_ids, new_map)
    write_csv_map(old_pool_csv, ordered_ids, old_map)
    mid_ids = [pid for pid in ordered_ids if pid in mid_map]
    write_csv_map(mid_pool_csv, mid_ids, mid_map)
    extra_ids = [pid for pid in ordered_ids if pid in extra_map]
    write_csv_map(extra_pool_csv, extra_ids, extra_map)

    # Verify ALL staged CSVs via src.verifier CLI (--allow-partial --json)
    ok_new, ver_new = run_cli_verifier(new_head_csv)
    ok_old, ver_old = run_cli_verifier(old_pool_csv)
    ok_mid, ver_mid = run_cli_verifier(mid_pool_csv) if mid_ids else (True, {})
    ok_extra, ver_extra = run_cli_verifier(extra_pool_csv) if extra_ids else (True, {})
    if not (ok_new and ok_old and ok_mid and ok_extra):
        raise RuntimeError("Staged input CSV verification failed!")

    # Round-robin shard assignment across all 5 workers (exact 20 puzzles/worker)
    shards: List[List[Dict[str, Any]]] = [[] for _ in range(NUM_SHARDS)]
    for idx, item in enumerate(items):
        shards[idx % NUM_SHARDS].append(item)

    shard_records: List[Dict[str, Any]] = []
    extra_files: List[Tuple[Path, str]] = []

    for si in range(NUM_SHARDS):
        s_items = shards[si]
        # Order within shard: 55-64b first (t149_op_win desc, head_ops desc), then 36-54b (t149_op_win desc, head_ops desc)
        items_55 = sorted(
            [x for x in s_items if x["band"] == "55-64b"],
            key=lambda x: (-(1 if x["t149_op_win"] else 0), -x["head_ops"], x["id"]),
        )
        items_36 = sorted(
            [x for x in s_items if x["band"] == "36-54b"],
            key=lambda x: (-(1 if x["t149_op_win"] else 0), -x["head_ops"], x["id"]),
        )
        s_ordered = items_55 + items_36
        s_ids = [x["id"] for x in s_ordered]

        s_new_csv = staged_inputs_dir / f"shard_{si:02d}_new.csv"
        s_old_csv = staged_inputs_dir / f"shard_{si:02d}_old.csv"
        s_mid_csv = staged_inputs_dir / f"shard_{si:02d}_mid.csv"
        s_extra_csv = staged_inputs_dir / f"shard_{si:02d}_extra.csv"
        write_csv_map(s_new_csv, s_ids, new_map)
        write_csv_map(s_old_csv, s_ids, old_map)
        s_mid_ids = [pid for pid in s_ids if pid in mid_map]
        write_csv_map(s_mid_csv, s_mid_ids, mid_map)
        s_extra_ids = [pid for pid in s_ids if pid in extra_map]
        write_csv_map(s_extra_csv, s_extra_ids, extra_map)

        extra_files.append((s_new_csv, f"inputs/shard_{si:02d}_new.csv"))
        extra_files.append((s_old_csv, f"inputs/shard_{si:02d}_old.csv"))
        extra_files.append((s_mid_csv, f"inputs/shard_{si:02d}_mid.csv"))
        extra_files.append((s_extra_csv, f"inputs/shard_{si:02d}_extra.csv"))

        s_plan = {
            "shard_index": si,
            "worker_slug": WORKER_SLUGS[si],
            "n_puzzles": len(s_ordered),
            "n_55_64b": len(items_55),
            "n_36_54b": len(items_36),
            "n_t149_op_wins": sum(1 for x in s_ordered if x["t149_op_win"]),
            "n_pk48": sum(1 for x in s_ordered if x["head_peak"] >= 48),
            "head_ops_sum": sum(x["head_ops"] for x in s_ordered),
            "old_ops_sum": sum(x["old_ops"] for x in s_ordered),
            "n_mid_donors": len(s_mid_ids),
            "n_extra_donors": len(s_extra_ids),
            "ordered_ids": s_ids,
            "ids_55_64b": [x["id"] for x in items_55],
            "ids_36_54b": [x["id"] for x in items_36],
            "items": s_ordered,
        }
        s_plan_path = staged_inputs_dir / f"shard_{si:02d}_plan.json"
        s_plan_path.write_text(json.dumps(s_plan, indent=2) + "\n", encoding="utf-8")
        extra_files.append((s_plan_path, f"inputs/shard_{si:02d}_plan.json"))
        shard_records.append(s_plan)

        est_min = round(len(s_ordered) * SEC_PER_PUZZLE / 60.0, 1)
        print(
            f"[shard {si}] {WORKER_SLUGS[si]}: n={len(s_ordered)} (~{est_min}m) "
            f"(55-64b={len(items_55)}, 36-54b={len(items_36)}, op149={s_plan['n_t149_op_wins']}, "
            f"mid={len(s_mid_ids)}, extra={len(s_extra_ids)}, head_ops={s_plan['head_ops_sum']})",
            flush=True,
        )

    mean_j_old = round(sum(x["jaccard_old_vs_head"] for x in items) / len(items), 5)
    mean_j_mid = round(sum(x["jaccard_mid_vs_head"] for x in items if x["has_mid_donor"]) / max(1, len(mid_ids)), 5)
    plan_summary = {
        "batch_id": BATCH_ID,
        "head_csv": str(HEAD_CSV),
        "head_total_ops_1000": head_total_ops,
        "head_pk48_1000": head_pk48_count,
        "cohort_size": len(items),
        "eligible_mixed_pool_size": len(cand_rows),
        "excluded_wave33_size": len(excl_157),
        "cohort_t149_op_winners": n_op149,
        "cohort_55_64b": n_55,
        "cohort_36_54b": n_36,
        "cohort_head_ops": sum(x["head_ops"] for x in items),
        "cohort_old_ops": sum(x["old_ops"] for x in items),
        "cohort_pk48_count": sum(1 for x in items if x["head_peak"] >= 48),
        "mean_jaccard_old_vs_head": mean_j_old,
        "mid_donors": len(mid_ids),
        "mean_jaccard_mid_vs_head": mean_j_mid,
        "extra_donors": len(extra_ids),
        "sec_per_puzzle": SEC_PER_PUZZLE,
        "islands_per_puzzle": ISLANDS_PER_PUZZLE,
        "threads": THREADS,
        "chunk_size": CHUNK_SIZE,
        "new_head_verified": ver_new,
        "old_pool_verified": ver_old,
        "mid_pool_verified": ver_mid,
        "extra_pool_verified": ver_extra,
        "shards": shard_records,
    }
    (RUN_DIR / "shard_plan.json").write_text(json.dumps(plan_summary, indent=2) + "\n", encoding="utf-8")
    print(
        f"[stage] Done: cohort={len(items)} (op149={n_op149}, 55-64b={n_55}, 36-54b={n_36}, "
        f"pk48={plan_summary['cohort_pk48_count']}), "
        f"mean_jaccard_old={mean_j_old:.4f}, mid_donors={len(mid_ids)} (mean_j={mean_j_mid:.4f}), "
        f"extra_donors={len(extra_ids)}",
        flush=True,
    )
    return {
        "plan": plan_summary,
        "extra_files": extra_files,
        "items": items,
    }


WORKER_RUNNER_SRC = r'''#!/usr/bin/env python3
"""Remote Kaggle 4-core CPU worker for Wave 34 Track C (360s/pz triwalk_v9 + Multi-Parent Reverse-Memetic).

Runs on private Kaggle 4-core CPU (0.000h GPU):
  Step 0: Compile cpp/triwalk_v9/triwalk_cli.cpp with:
          g++ -O3 -std=c++20 -march=native -fopenmp -pthread -Wall -Wextra -Wpedantic -Werror
  Step 1: Run triwalk_v9 (--threads 4 --islands 4 --seconds-per-puzzle 360 --no-cold-island
          --soft-reg-cap 52 --init shard_new.csv --pool-csvs shard_old.csv,shard_mid.csv[,shard_extra.csv])
          in chunks of <=4 puzzles (55-64b first, then 36-54b).
  Step 2: After EVERY chunk (<=4 puzzles, ~24 min), verify every candidate via src.verifier.verify_program,
          merge monotonically by (length, peak_live_regs), and write rolling checkpoints to
          /kaggle/working/shard_XX_best.csv, shard_XX_raw.csv, and shard_XX_memetic_summary.json.
"""

from __future__ import annotations

import csv
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

csv.field_size_limit(16 * 1024 * 1024)

BASE_SEED = 340202600
SEC_PER_PUZZLE = 360
ISLANDS = 4
THREADS = 4
CHUNK_SIZE = 4
WALL_GUARD_SEC = 10800  # 3.0h soft guard (expected wall: ~2.00-2.10h)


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


def write_csv_map(path: Path, ids: list[str], prog_map: dict[str, str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "program"])
        for pid in ids:
            if pid in prog_map:
                w.writerow([pid, prog_map[pid]])


def find_puzzles_csv(hint: str | None) -> Path:
    if hint and Path(hint).is_file():
        return Path(hint)
    for c in (
        Path("/kaggle/input/competitions/santa-2026/puzzles.csv"),
        Path("/kaggle/input/santa-2026/puzzles.csv"),
    ):
        if c.is_file():
            return c
    for p in Path("/kaggle/input").rglob("puzzles.csv"):
        if p.is_file():
            return p
    raise FileNotFoundError("Could not locate competition puzzles.csv under /kaggle/input")


def run_subproc(cmd: list[str], cwd: Path, env: dict[str, str], timeout_sec: int) -> tuple[int, bool, float, str, str]:
    t0 = time.perf_counter()
    timed_out = False
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        stdout, stderr = proc.communicate(timeout=timeout_sec)
        rc = proc.returncode
    except subprocess.TimeoutExpired:
        timed_out = True
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            stdout, stderr = proc.communicate(timeout=25)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            stdout, stderr = proc.communicate()
        rc = proc.returncode if proc.returncode is not None else -15
    return rc, timed_out, round(time.perf_counter() - t0, 2), stdout or "", stderr or ""


def harvest_chunk(raw_csv: Path, out_dir: Path, pids: list[str]) -> tuple[dict[str, str], dict | None]:
    cand = load_csv_map(raw_csv)
    for pid in pids:
        jp = out_dir / f"{pid}.json"
        if jp.is_file():
            try:
                obj = json.loads(jp.read_text(encoding="utf-8"))
                prog = obj.get("program")
                if isinstance(prog, list) and obj.get("valid", True):
                    pstr = json.dumps(prog, separators=(",", ":"))
                    if pid not in cand or len(prog) < len(json.loads(cand[pid])):
                        cand[pid] = pstr
            except Exception:
                pass
    summary = None
    sp = out_dir / "summary.json"
    if sp.is_file():
        try:
            summary = json.loads(sp.read_text(encoding="utf-8"))
        except Exception:
            summary = None
    return cand, summary


def make_chunks(ids: list[str], sz: int) -> list[list[str]]:
    return [ids[i : i + sz] for i in range(0, len(ids), sz)]


def main() -> int:
    t_all = time.perf_counter()
    if len(sys.argv) < 2:
        print("Usage: wave34_tw9_worker.py <shard_spec.json>", file=sys.stderr)
        return 2

    spec = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    shard_idx = int(spec["shard_index"])
    work_dir = Path(spec["work_dir"]).resolve()
    output_dir = Path(spec["output_dir"]).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    sys.path.insert(0, str(work_dir))
    from src.verifier import load_puzzles, verify_program

    puzzles_csv = find_puzzles_csv(spec.get("puzzles_csv"))
    puzzles = load_puzzles(puzzles_csv)

    plan = json.loads((work_dir / f"inputs/shard_{shard_idx:02d}_plan.json").read_text(encoding="utf-8"))
    ordered_ids: list[str] = list(plan["ordered_ids"])
    ids_55: list[str] = list(plan["ids_55_64b"])
    ids_36: list[str] = list(plan["ids_36_54b"])
    item_by_id = {x["id"]: x for x in plan["items"]}

    new_csv = work_dir / f"inputs/shard_{shard_idx:02d}_new.csv"
    old_csv = work_dir / f"inputs/shard_{shard_idx:02d}_old.csv"
    mid_csv = work_dir / f"inputs/shard_{shard_idx:02d}_mid.csv"
    extra_csv = work_dir / f"inputs/shard_{shard_idx:02d}_extra.csv"
    new_map = load_csv_map(new_csv)
    mid_map = load_csv_map(mid_csv)
    extra_map = load_csv_map(extra_csv)

    pool_paths = [str(old_csv)]
    if mid_map:
        pool_paths.append(str(mid_csv))
    if extra_map:
        pool_paths.append(str(extra_csv))
    pool_csvs_arg = ",".join(pool_paths)

    init_vr = {}
    for pid in ordered_ids:
        vr = verify_program(puzzles[pid], new_map[pid], program_json=new_map[pid], compute_diagnostics=True)
        if not vr.valid:
            raise RuntimeError(f"Invalid init program on {pid}: {vr.error}")
        init_vr[pid] = vr

    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = str(THREADS)

    # =========================================================================
    # Step 0: Build triwalk_v9 cleanly (0 warnings enforced by -Werror)
    # =========================================================================
    nproc_rc, _, _, nproc_out, _ = run_subproc(["nproc"], work_dir, env, 15)
    gxx_rc, _, _, gxx_out, _ = run_subproc(["g++", "--version"], work_dir, env, 15)
    v9_bin = work_dir / "triwalk_v9"
    build_cmd = [
        "g++", "-O3", "-std=c++20", "-march=native", "-fopenmp", "-pthread",
        "-Wall", "-Wextra", "-Wpedantic", "-Werror",
        "-o", str(v9_bin), "triwalk_cli.cpp",
    ]
    b_rc, b_to, b_dt, b_out, b_err = run_subproc(build_cmd, work_dir / "cpp/triwalk_v9", env, 300)
    (output_dir / f"shard_{shard_idx:02d}_build.log").write_text(
        f"nproc={nproc_out.strip()} (rc={nproc_rc})\n{gxx_out.strip()}\n\n"
        f"$ {' '.join(build_cmd)}\nrc={b_rc} timed_out={b_to} elapsed={b_dt}s\n{b_out}\n{b_err}\n",
        encoding="utf-8",
    )
    print(f"[Stage 0 s{shard_idx:02d}] nproc={nproc_out.strip()} build triwalk_v9 rc={b_rc} dt={b_dt}s", flush=True)
    if b_rc != 0 or b_to:
        print((b_out + "\n" + b_err)[-4000:], flush=True)
        return 1

    # =========================================================================
    # Step 1: Chunked deep triwalk_v9 (360s/pz, 4 parallel islands, checkpoints every <=4 puzzles)
    # =========================================================================
    chunk_jobs: list[tuple[str, list[str], list[str]]] = []
    flags_55 = [
        "--no-cold-island",
        "--soft-reg-cap", "52",
        "--no-17d",
        "--no-17e",
        "--no-move18",
        "--no-hub-insert",
        "--no-internal-lll",
        "--no-midtree-rr",
    ]
    flags_36 = [
        "--no-cold-island",
        "--soft-reg-cap", "52",
        "--no-17d",
        "--no-move18",
        "--no-hub-insert",
        "--no-internal-lll",
        "--no-midtree-rr",
    ]
    for grp in make_chunks(ids_55, CHUNK_SIZE):
        chunk_jobs.append(("55-64b", grp, flags_55))
    for grp in make_chunks(ids_36, CHUNK_SIZE):
        chunk_jobs.append(("36-54b", grp, flags_36))

    best_map: dict[str, str] = {pid: new_map[pid] for pid in ordered_ids}
    best_vr = {pid: init_vr[pid] for pid in ordered_ids}
    raw_map: dict[str, str] = {}
    chunk_records: list[dict] = []
    agg_stats = {
        "total_moves": 0,
        "memetic_offspring": 0,
        "memetic_accepts": 0,
        "memetic_improves": 0,
        "memetic_won": 0,
        "peak48_decomp_accepts": 0,
        "soft_reg_accepts": 0,
        "soft_cap_rescue_tries": 0,
        "soft_cap_rescued_sched": 0,
        "soft_cap_rescued_remat": 0,
        "exact_d2_tries": 0,
        "exact_d2_accepts": 0,
        "exact_d2_improves": 0,
        "exact_d2_improves_17b_rev": 0,
        "exact_d2_improves_17e": 0,
        "exact_d2_improves_17f": 0,
        "cone_improves": 0,
        "lateral_improves": 0,
        "hub_improves": 0,
        "hdrop_improves": 0,
        "sfactor_improves": 0,
        "peak_shed_improves": 0,
        "peak_shed_drops": 0,
        "rr2_improves": 0,
        "cross_merge_improves": 0,
        "rrk_improves": 0,
        "backbone_rrk_improves": 0,
        "mitm3_improves": 0,
        "sweep_improves": 0,
        "splice_saves": 0,
    }
    invalid_blocked = 0
    regressed_blocked = 0
    any_error = False

    for ci, (band, c_ids, extra_flags) in enumerate(chunk_jobs):
        elapsed_now = time.perf_counter() - t_all
        if elapsed_now > WALL_GUARD_SEC:
            print(f"[GUARD s{shard_idx:02d}] Elapsed {elapsed_now:.1f}s > {WALL_GUARD_SEC}s before chunk {ci}; stopping cleanly.", flush=True)
            break

        c_work = work_dir / f"chunk_{ci:02d}_dir"
        c_work.mkdir(parents=True, exist_ok=True)
        c_raw = work_dir / f"chunk_{ci:02d}_raw.csv"
        c_ids_json = work_dir / f"chunk_{ci:02d}_ids.json"
        c_ids_json.write_text(
            json.dumps([{"id": pid, "family": item_by_id[pid]["family"]} for pid in c_ids], indent=2) + "\n",
            encoding="utf-8",
        )
        c_seed = BASE_SEED + shard_idx * 10000 + ci * 100
        c_timeout = int(len(c_ids) * SEC_PER_PUZZLE * 1.45 + 300)

        cmd = [
            str(v9_bin),
            "--puzzles", str(puzzles_csv),
            "--init", str(new_csv),
            "--pool-csvs", pool_csvs_arg,
            "--ids", str(c_ids_json),
            "--seconds-per-puzzle", str(SEC_PER_PUZZLE),
            "--threads", str(THREADS),
            "--islands", str(ISLANDS),
            "--seed", str(c_seed),
            "--out-dir", str(c_work),
            "--out-csv", str(c_raw),
        ] + extra_flags

        print(
            f"[Chunk {ci+1}/{len(chunk_jobs)} s{shard_idx:02d}] band={band} n={len(c_ids)} "
            f"ids={c_ids} sec/p={SEC_PER_PUZZLE} islands={ISLANDS} pools={len(pool_paths)} elapsed={elapsed_now:.1f}s",
            flush=True,
        )
        rc, to, dt, out, err = run_subproc(cmd, work_dir, env, timeout_sec=c_timeout)
        (output_dir / f"shard_{shard_idx:02d}_chunk_{ci:02d}.log").write_text(
            f"$ {' '.join(cmd)}\nrc={rc} timed_out={to} elapsed={dt}s\n\n=== STDOUT ===\n{out}\n\n=== STDERR ===\n{err}\n",
            encoding="utf-8",
        )
        if rc != 0 or to:
            any_error = True

        c_cand, c_sum = harvest_chunk(c_raw, c_work, c_ids)
        if c_sum is not None:
            (output_dir / f"shard_{shard_idx:02d}_chunk_{ci:02d}_summary.json").write_text(
                json.dumps(c_sum, indent=2) + "\n", encoding="utf-8",
            )
            for k in agg_stats:
                agg_stats[k] += int(c_sum.get(k, 0) or 0)

        c_ops_saved = 0
        c_ops_wins = 0
        c_peak_only_wins = 0
        for pid in c_ids:
            if pid not in c_cand:
                continue
            pstr = c_cand[pid]
            raw_map[pid] = pstr
            cvr = verify_program(puzzles[pid], pstr, program_json=pstr, compute_diagnostics=True)
            if not cvr.valid:
                invalid_blocked += 1
                continue
            ivr = best_vr[pid]
            if cvr.length < ivr.length:
                c_ops_saved += (ivr.length - cvr.length)
                c_ops_wins += 1
                best_map[pid] = pstr
                best_vr[pid] = cvr
            elif cvr.length == ivr.length and cvr.peak_live_regs < ivr.peak_live_regs:
                c_peak_only_wins += 1
                best_map[pid] = pstr
                best_vr[pid] = cvr
            elif cvr.length > ivr.length or (cvr.length == ivr.length and cvr.peak_live_regs > ivr.peak_live_regs):
                regressed_blocked += 1

        chunk_rec = {
            "chunk_index": ci,
            "band": band,
            "ids": c_ids,
            "rc": rc,
            "timed_out": to,
            "elapsed_sec": dt,
            "recovered": sum(1 for pid in c_ids if pid in c_cand),
            "ops_wins": c_ops_wins,
            "ops_saved": c_ops_saved,
            "peak_only_wins": c_peak_only_wins,
            "memetic_offspring": int(c_sum.get("memetic_offspring", 0)) if c_sum else 0,
            "memetic_accepts": int(c_sum.get("memetic_accepts", 0)) if c_sum else 0,
            "memetic_improves": int(c_sum.get("memetic_improves", 0)) if c_sum else 0,
            "memetic_won": int(c_sum.get("memetic_won", 0)) if c_sum else 0,
            "moves_per_sec_per_thread": c_sum.get("moves_per_sec_per_thread") if c_sum else None,
        }
        chunk_records.append(chunk_rec)

        # Rolling verified monotone checkpoint after EVERY chunk (<=4 puzzles)
        write_csv_map(output_dir / f"shard_{shard_idx:02d}_best.csv", ordered_ids, best_map)
        write_csv_map(output_dir / f"shard_{shard_idx:02d}_raw.csv", [pid for pid in ordered_ids if pid in raw_map], raw_map)

        tot_init_ops = sum(init_vr[pid].length for pid in ordered_ids)
        tot_best_ops = sum(best_vr[pid].length for pid in ordered_ids)
        tot_init_pk48 = sum(1 for pid in ordered_ids if init_vr[pid].peak_live_regs >= 48)
        tot_best_pk48 = sum(1 for pid in ordered_ids if best_vr[pid].peak_live_regs >= 48)
        summary_obj = {
            "shard_index": shard_idx,
            "worker_slug": plan["worker_slug"],
            "n_puzzles": len(ordered_ids),
            "completed_chunks": len(chunk_records),
            "total_chunks": len(chunk_jobs),
            "completed_puzzles": len(raw_map),
            "init_ops": tot_init_ops,
            "best_ops": tot_best_ops,
            "delta_ops": tot_best_ops - tot_init_ops,
            "init_pk48": tot_init_pk48,
            "best_pk48": tot_best_pk48,
            "invalid_blocked": invalid_blocked,
            "regressed_blocked": regressed_blocked,
            "wall_sec": round(time.perf_counter() - t_all, 2),
            "agg_move_stats": agg_stats,
            "chunks": chunk_records,
            "per_puzzle": [
                {
                    "id": pid,
                    "band": item_by_id[pid]["band"],
                    "source": item_by_id[pid]["source"],
                    "t149_op_win": item_by_id[pid]["t149_op_win"],
                    "init_ops": init_vr[pid].length,
                    "best_ops": best_vr[pid].length,
                    "delta_ops": best_vr[pid].length - init_vr[pid].length,
                    "init_peak": init_vr[pid].peak_live_regs,
                    "best_peak": best_vr[pid].peak_live_regs,
                    "completed": pid in raw_map,
                }
                for pid in ordered_ids
            ],
        }
        (output_dir / f"shard_{shard_idx:02d}_memetic_summary.json").write_text(
            json.dumps(summary_obj, indent=2) + "\n", encoding="utf-8",
        )
        print(
            f"[CKPT s{shard_idx:02d} {ci+1}/{len(chunk_jobs)}] rc={rc} dt={dt}s "
            f"chunk_saved=-{c_ops_saved} (ops_w={c_ops_wins}, pk_w={c_peak_only_wins}) "
            f"cum_delta={tot_best_ops - tot_init_ops:+d} pk48={tot_init_pk48}->{tot_best_pk48} "
            f"mem_imp={agg_stats['memetic_improves']}(won={agg_stats['memetic_won']})",
            flush=True,
        )

    print(
        f"[DONE s{shard_idx:02d}] completed={len(raw_map)}/{len(ordered_ids)} "
        f"delta={sum(best_vr[p].length - init_vr[p].length for p in ordered_ids):+d} "
        f"wall={round(time.perf_counter() - t_all, 2)}s",
        flush=True,
    )
    return 0 if not any_error else 1


if __name__ == "__main__":
    raise SystemExit(main())
'''


def package_dataset(username: str, extra_files: List[Tuple[Path, str]]) -> str:
    runner_path = RUN_DIR / "wave34_tw9_worker.py"
    runner_path.write_text(WORKER_RUNNER_SRC, encoding="utf-8")
    all_extra = list(extra_files) + [(runner_path, "runners/wave34_tw9_worker.py")]

    staged = build_staged_dataset(
        slug=DATASET_SLUG,
        title=DATASET_TITLE,
        username=username,
        includes=[
            "cpp/triwalk_v9",
            "cpp/include",
            "cpp/scheduler",
            "src",
        ],
        extra_files=all_extra,
    )
    print(f"[dataset] Staged {staged['file_count']} files ({staged['tar_bytes']} bytes)", flush=True)
    return f"{username}/{DATASET_SLUG}"


def render_workers(username: str, dataset_ref: str, plan: Dict[str, Any]) -> Dict[str, Any]:
    workers = []
    for ss in plan["shards"]:
        si = int(ss["shard_index"])
        slug = ss["worker_slug"]
        kernel_ref = f"{username}/{slug}"
        wdir = GEN_DIR / f"shard_{si:02d}"
        wdir.mkdir(parents=True, exist_ok=True)

        worker_cfg = {
            "batch_id": BATCH_ID,
            "shard_index": si,
            "num_shards": NUM_SHARDS,
            "split": "scored",
            "mode": "cpu",
            "threads": THREADS,
            "time_budget_sec": 12000,  # 3.33h wrapper timeout (> ~2.05h expected, > 3.0h inner guard)
            "competition_slug": COMPETITION_SLUG,
            "dataset_ref": dataset_ref,
            "puzzle_ids": ss["ordered_ids"],
            "build_cmd": "true",
            "run_cmd": "python3 {work_dir}/runners/wave34_tw9_worker.py {shard_spec}",
        }
        (wdir / "worker.py").write_text(render_worker_script(worker_cfg), encoding="utf-8")

        meta_k = {
            "id": kernel_ref,
            "title": slugify_title_from_slug(slug),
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
        enforce_private_kernel_metadata(meta_k)
        (wdir / "kernel-metadata.json").write_text(json.dumps(meta_k, indent=2) + "\n", encoding="utf-8")

        workers.append({
            "shard_index": si,
            "worker_slug": slug,
            "kernel_ref": kernel_ref,
            "n_puzzles": ss["n_puzzles"],
            "pulled_dir": str(RUN_DIR / f"shard_{si:02d}"),
        })

    manifest = {
        "batch_id": BATCH_ID,
        "dataset_ref": dataset_ref,
        "cohort_size": plan["cohort_size"],
        "workers": workers,
    }
    (RUN_DIR / "batch_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def verify_outputs() -> int:
    manifest = json.loads((RUN_DIR / "batch_manifest.json").read_text(encoding="utf-8"))
    plan = json.loads((RUN_DIR / "shard_plan.json").read_text(encoding="utf-8"))
    puzzles = load_puzzles(PUZZLES_CSV)
    head_map = load_csv_map(HEAD_CSV)
    old_map = load_csv_map(RUN_DIR / "old_pool_100.csv")
    mid_map = load_csv_map(RUN_DIR / "mid_pool_100.csv")

    item_by_id: Dict[str, Dict[str, Any]] = {}
    ordered_ids: List[str] = []
    for ss in plan["shards"]:
        for it in ss["items"]:
            item_by_id[it["id"]] = it
            ordered_ids.append(it["id"])
    ordered_ids = sorted(ordered_ids)

    merged_best_cand: Dict[str, str] = {}
    merged_raw_cand: Dict[str, str] = {}
    shard_summaries: List[Dict[str, Any]] = []
    agg_moves: Counter = Counter()

    for w in manifest["workers"]:
        si = int(w["shard_index"])
        dest = Path(w["pulled_dir"])
        bmap = load_csv_map(dest / f"shard_{si:02d}_best.csv")
        rmap = load_csv_map(dest / f"shard_{si:02d}_raw.csv")
        merged_best_cand.update(bmap)
        merged_raw_cand.update(rmap)
        sp = dest / f"shard_{si:02d}_memetic_summary.json"
        if sp.is_file():
            sobj = json.loads(sp.read_text(encoding="utf-8"))
            shard_summaries.append(sobj)
            for k, v in sobj.get("agg_move_stats", {}).items():
                agg_moves[k] += int(v or 0)

    # Strict local verification & monotone comparison against live Head CSV (READ-ONLY)
    winners_map: Dict[str, str] = {}
    full_merged_map: Dict[str, str] = {}
    rows_analysis: List[Dict[str, Any]] = []

    tot_head_ops = 0
    tot_after_ops = 0
    wins_ops_cnt = 0
    wins_peak_only_cnt = 0
    ties_cnt = 0
    missing_cnt = 0
    invalid_cnt = 0

    head_pk48_ids: List[str] = []
    after_pk48_ids: List[str] = []
    pk48_cleared_ids: List[str] = []
    pk48_introduced_ids: List[str] = []

    by_band = defaultdict(lambda: {"n": 0, "head_ops": 0, "after_ops": 0, "ops_wins": 0, "peak_only_wins": 0, "ops_saved": 0, "head_pk48": 0, "after_pk48": 0})
    by_source = defaultdict(lambda: {"n": 0, "head_ops": 0, "after_ops": 0, "ops_wins": 0, "peak_only_wins": 0, "ops_saved": 0, "head_pk48": 0, "after_pk48": 0})
    by_t149 = defaultdict(lambda: {"n": 0, "head_ops": 0, "after_ops": 0, "ops_wins": 0, "peak_only_wins": 0, "ops_saved": 0})

    for pid in ordered_ids:
        pz = puzzles[pid]
        hprog = head_map[pid]
        vr_h = verify_program(pz, hprog, program_json=hprog, compute_diagnostics=True)
        if not vr_h.valid:
            raise RuntimeError(f"Head invalid on {pid}: {vr_h.error}")
        tot_head_ops += vr_h.length
        if vr_h.peak_live_regs >= 48:
            head_pk48_ids.append(pid)

        meta = item_by_id[pid]
        band = meta["band"]
        src = meta["source"]
        t149_grp = "t149_op_win" if meta["t149_op_win"] else "t149_non_op_win"
        by_band[band]["n"] += 1
        by_band[band]["head_ops"] += vr_h.length
        if vr_h.peak_live_regs >= 48:
            by_band[band]["head_pk48"] += 1
        by_source[src]["n"] += 1
        by_source[src]["head_ops"] += vr_h.length
        if vr_h.peak_live_regs >= 48:
            by_source[src]["head_pk48"] += 1
        by_t149[t149_grp]["n"] += 1
        by_t149[t149_grp]["head_ops"] += vr_h.length

        best_prog = hprog
        best_vr = vr_h
        cand_seen = False
        for csrc in (merged_best_cand, merged_raw_cand):
            if pid not in csrc:
                continue
            cand_seen = True
            cp = csrc[pid]
            vr_c = verify_program(pz, cp, program_json=cp, compute_diagnostics=True)
            if not vr_c.valid:
                invalid_cnt += 1
                continue
            if (vr_c.length, vr_c.peak_live_regs) < (best_vr.length, best_vr.peak_live_regs):
                best_prog = cp
                best_vr = vr_c

        if not cand_seen:
            missing_cnt += 1

        full_merged_map[pid] = best_prog
        tot_after_ops += best_vr.length
        by_band[band]["after_ops"] += best_vr.length
        by_source[src]["after_ops"] += best_vr.length
        by_t149[t149_grp]["after_ops"] += best_vr.length

        if best_vr.peak_live_regs >= 48:
            after_pk48_ids.append(pid)
            by_band[band]["after_pk48"] += 1
            by_source[src]["after_pk48"] += 1

        if vr_h.peak_live_regs >= 48 and best_vr.peak_live_regs < 48:
            pk48_cleared_ids.append(pid)
        elif vr_h.peak_live_regs < 48 and best_vr.peak_live_regs >= 48:
            pk48_introduced_ids.append(pid)

        delta_ops = best_vr.length - vr_h.length
        delta_peak = best_vr.peak_live_regs - vr_h.peak_live_regs
        status = "tie"
        if delta_ops < 0:
            wins_ops_cnt += 1
            winners_map[pid] = best_prog
            by_band[band]["ops_wins"] += 1
            by_band[band]["ops_saved"] += -delta_ops
            by_source[src]["ops_wins"] += 1
            by_source[src]["ops_saved"] += -delta_ops
            by_t149[t149_grp]["ops_wins"] += 1
            by_t149[t149_grp]["ops_saved"] += -delta_ops
            status = "ops_win"
        elif delta_ops == 0 and delta_peak < 0:
            wins_peak_only_cnt += 1
            winners_map[pid] = best_prog
            by_band[band]["peak_only_wins"] += 1
            by_source[src]["peak_only_wins"] += 1
            by_t149[t149_grp]["peak_only_wins"] += 1
            status = "peak_win"
        else:
            ties_cnt += 1

        j_vs_head = 0.0
        j_vs_old = meta["jaccard_old_vs_head"]
        j_vs_mid = meta["jaccard_mid_vs_head"]
        if pid in winners_map:
            vs_w = replay_intermediate_values(pz.starting_values, set(pz.targets), best_prog, pz.registers)
            vs_h = replay_intermediate_values(pz.starting_values, set(pz.targets), hprog, pz.registers)
            vs_o = replay_intermediate_values(pz.starting_values, set(pz.targets), old_map[pid], pz.registers)
            j_vs_head = round(jaccard_dist(vs_w, vs_h), 5)
            j_vs_old = round(jaccard_dist(vs_w, vs_o), 5)
            if pid in mid_map:
                vs_m = replay_intermediate_values(pz.starting_values, set(pz.targets), mid_map[pid], pz.registers)
                j_vs_mid = round(jaccard_dist(vs_w, vs_m), 5)

        rows_analysis.append({
            "id": pid,
            "band": band,
            "source": src,
            "t149_op_win": meta["t149_op_win"],
            "t149_delta_ops": meta["t149_delta_ops"],
            "family": meta["family"],
            "max_bits": meta["max_bits"],
            "n_targets": meta["n_targets"],
            "head_ops": vr_h.length,
            "after_ops": best_vr.length,
            "delta_ops": delta_ops,
            "head_peak": vr_h.peak_live_regs,
            "after_peak": best_vr.peak_live_regs,
            "delta_peak": delta_peak,
            "status": status,
            "jaccard_vs_head": j_vs_head,
            "jaccard_vs_old_donor": j_vs_old,
            "jaccard_vs_mid_donor": j_vs_mid,
        })

    winners_ids = [
        r["id"]
        for r in sorted(rows_analysis, key=lambda x: (x["delta_ops"], x["delta_peak"], x["id"]))
        if r["id"] in winners_map
    ]
    winners_csv = RUN_DIR / "winners_tw9_mixed100.csv"
    full_csv = RUN_DIR / f"merged_all{len(ordered_ids)}_verified.csv"
    write_csv_map(winners_csv, winners_ids, winners_map)
    write_csv_map(full_csv, ordered_ids, full_merged_map)

    ok_full, ver_full = run_cli_verifier(full_csv)
    if winners_ids:
        ok_win, ver_win = run_cli_verifier(winners_csv)
    else:
        ok_win, ver_win = True, {"valid_count": 0, "expected_count": 0, "total_score": 0, "error_count": 0}

    if not (ok_full and ok_win):
        raise RuntimeError("Local CLI verification FAILED on merged/winners CSV!")

    head_total_1000 = sum(len(json.loads(v)) for v in head_map.values())
    head_pk48_1000 = sum(
        1 for pid, p in head_map.items()
        if verify_program(puzzles[pid], p, program_json=p, compute_diagnostics=True).peak_live_regs >= 48
    )
    ops_saved_total = tot_head_ops - tot_after_ops
    projected_head_1000 = head_total_1000 - ops_saved_total
    projected_pk48_1000 = head_pk48_1000 + (len(after_pk48_ids) - len(head_pk48_ids))

    analysis = {
        "batch_id": BATCH_ID,
        "cohort_size": len(ordered_ids),
        "completed_shards": len(shard_summaries),
        "missing_puzzles": missing_cnt,
        "invalid_candidates_blocked": invalid_cnt,
        "head_total_ops_1000": head_total_1000,
        "projected_head_ops_1000": projected_head_1000,
        "head_pk48_1000": head_pk48_1000,
        "projected_pk48_1000": projected_pk48_1000,
        "cohort_head_ops": tot_head_ops,
        "cohort_after_ops": tot_after_ops,
        "total_ops_saved": ops_saved_total,
        "wins_ops": wins_ops_cnt,
        "wins_peak_only": wins_peak_only_cnt,
        "total_strict_winners": len(winners_ids),
        "ties": ties_cnt,
        "head_pk48_count": len(head_pk48_ids),
        "head_pk48_ids": head_pk48_ids,
        "after_pk48_count": len(after_pk48_ids),
        "after_pk48_ids": after_pk48_ids,
        "pk48_cleared_ids": pk48_cleared_ids,
        "pk48_introduced_ids": pk48_introduced_ids,
        "pk48_net_delta": len(after_pk48_ids) - len(head_pk48_ids),
        "by_band": dict(by_band),
        "by_source": dict(by_source),
        "by_t149_group": dict(by_t149),
        "agg_move_stats": dict(agg_moves),
        "shard_wall_secs": {s["worker_slug"]: s.get("wall_sec") for s in shard_summaries},
        "shard_summaries": [
            {
                "shard_index": s["shard_index"],
                "worker_slug": s["worker_slug"],
                "n_puzzles": s["n_puzzles"],
                "completed_puzzles": s["completed_puzzles"],
                "delta_ops": s["delta_ops"],
                "init_pk48": s["init_pk48"],
                "best_pk48": s["best_pk48"],
                "wall_sec": s["wall_sec"],
                "memetic_offspring": s.get("agg_move_stats", {}).get("memetic_offspring", 0),
                "memetic_accepts": s.get("agg_move_stats", {}).get("memetic_accepts", 0),
                "memetic_improves": s.get("agg_move_stats", {}).get("memetic_improves", 0),
                "memetic_won": s.get("agg_move_stats", {}).get("memetic_won", 0),
            }
            for s in sorted(shard_summaries, key=lambda x: x["shard_index"])
        ],
        "winners_csv": str(winners_csv),
        "winners_cli_verifier": ver_win,
        "full_cli_verifier": ver_full,
        "top_ops_wins": sorted([r for r in rows_analysis if r["delta_ops"] < 0], key=lambda x: (x["delta_ops"], x["delta_peak"], x["id"]))[:35],
        "peak_only_wins": [r for r in rows_analysis if r["status"] == "peak_win"],
        "pk48_rows": [r for r in rows_analysis if r["head_peak"] >= 48 or r["after_peak"] >= 48],
        "per_puzzle": rows_analysis,
    }
    (RUN_DIR / "local_analysis.json").write_text(json.dumps(analysis, indent=2) + "\n", encoding="utf-8")

    print("\n=== WAVE 34 TRACK C LOCAL VERIFICATION SUMMARY ===", flush=True)
    print(f"Cohort: {len(ordered_ids)} puzzles (missing={missing_cnt}, invalid_blocked={invalid_cnt})", flush=True)
    print(f"Ops saved: -{ops_saved_total} ({tot_head_ops} -> {tot_after_ops}) | Projected Head: {head_total_1000} -> {projected_head_1000}", flush=True)
    print(f"Strict winners: {len(winners_ids)} (ops_wins={wins_ops_cnt}, peak_only_wins={wins_peak_only_cnt}, ties={ties_cnt})", flush=True)
    print(f"pk48 (cohort): {len(head_pk48_ids)} -> {len(after_pk48_ids)} (cleared={pk48_cleared_ids}, introduced={pk48_introduced_ids}) | 1000-Head pk48: {head_pk48_1000} -> {projected_pk48_1000}", flush=True)
    print(f"By band: {json.dumps(dict(by_band))}", flush=True)
    print(f"By group: {json.dumps(dict(by_t149))}", flush=True)
    print(f"Memetic stats: offspring={agg_moves['memetic_offspring']} accepts={agg_moves['memetic_accepts']} improves={agg_moves['memetic_improves']} won={agg_moves['memetic_won']}", flush=True)
    print(f"Winners CSV: {winners_csv}", flush=True)
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("stage", "verify"))
    args = parser.parse_args()
    if args.action == "stage":
        info = stage_cohort_and_shards()
        dataset_ref = package_dataset(OWNER, info["extra_files"])
        render_workers(OWNER, dataset_ref, info["plan"])
    else:
        raise SystemExit(verify_outputs())
