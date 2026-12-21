#!/usr/bin/env python3
"""Finalize TASK-103 (Wave 20 Exact OR-Tools CP-SAT Multi-Lineage & Bridge-Node DAG Recombination
Pass-3 across final 280 unseen puzzles [completing 100% of all 1,000 scored puzzles!] + 80 newly
evolved Wave-20 puzzles = 360 total):
  - Replay-verify every init_139129 and CP-SAT candidate program via src.verifier
    (compute_diagnostics=True) and extract exact value sets.
  - Save BOTH:
      1. Strict monotone best CSV:
         runs/kaggle_cpsat_w20_final360/cpsat_w20_final360_best.csv
         (strictly lower ops, OR equal ops with strictly lower peak_live_regs; else init)
      2. Distinct equal-length crossed-basin pool CSV:
         runs/kaggle_cpsat_w20_final360/cpsat_w20_final360_crossed_pool.csv
         (verified equal-length programs with distinct value sets vs init, for Triwalk v9 pooling)
  - Write full telemetry & Tier 1 vs Tier 2, per-family, bit-band, and ceiling-band summaries to
    runs/kaggle_cpsat_w20_final360/cpsat_w20_final360_merge_summary.json.
  - NEVER modifies store/ or submissions/.
"""

from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from kaggle_ops.common import WORKSPACE_ROOT, get_quota_summary
from src.verifier import Puzzle, load_puzzles, verify_program

csv.field_size_limit(16 * 1024 * 1024)

RUN_DIR = WORKSPACE_ROOT / "runs/kaggle_cpsat_w20_final360"
MANIFEST_PATH = RUN_DIR / "batch_manifest.json"
INIT_CSV = RUN_DIR / "init_139129.csv"
STORE_BEST_DIR = WORKSPACE_ROOT / "store/best"

OUT_BEST_CSV = RUN_DIR / "cpsat_w20_final360_best.csv"
OUT_CROSSED_CSV = RUN_DIR / "cpsat_w20_final360_crossed_pool.csv"
SUMMARY_JSON = RUN_DIR / "cpsat_w20_final360_merge_summary.json"


def load_csv_map(path: Path) -> Dict[str, str]:
    out: Dict[str, str] = {}
    with path.open("r", encoding="utf-8", newline="") as f:
        r = csv.reader(f)
        hdr = next(r, None)
        if hdr != ["id", "program"]:
            raise ValueError(f"Unexpected header in {path}: {hdr}")
        for row in r:
            if len(row) >= 2 and row[0].strip():
                out[row[0].strip()] = row[1].strip()
    return out


def extract_value_set(puz: Puzzle, prog_str: str) -> frozenset[int]:
    prog = json.loads(prog_str)
    regs: List[int | None] = [None] * puz.registers
    for i, sv in enumerate(puz.starting_values):
        regs[i] = sv
    vals = set(puz.starting_values)
    for op, i, j, d in prog:
        a, b = regs[i], regs[j]
        assert a is not None and b is not None
        if op == "+":
            v = a + b
        elif op == "-":
            v = a - b
        elif op == "*":
            v = a * b
        else:
            v = a // b
        regs[d] = v
        vals.add(v)
    return frozenset(vals)


def bit_band(mb: int) -> str:
    if mb < 40:
        return "<40b"
    if mb <= 45:
        return "40-45b"
    if mb <= 55:
        return "46-55b"
    return "56-60b"


def new_bucket() -> dict:
    return {
        "puzzles": 0,
        "targets": 0,
        "init_ops": 0,
        "final_ops": 0,
        "improved": 0,
        "tied_lower_peak": 0,
        "equal_distinct_crossed": 0,
        "optimal_proofs": 0,
        "bridge_strict_wins": 0,
        "bridge_ops_saved": 0,
        "bridge_eq_distinct": 0,
        "init_pk48": 0,
        "final_pk48": 0,
    }


def finalize_buckets(d: dict) -> dict:
    out = {}
    for k, v in sorted(d.items()):
        t = max(1, v["targets"])
        out[k] = {
            **v,
            "delta": v["final_ops"] - v["init_ops"],
            "pk48_delta": v["final_pk48"] - v["init_pk48"],
            "init_ops_per_t": round(v["init_ops"] / t, 4),
            "final_ops_per_t": round(v["final_ops"] / t, 4),
        }
    return out


def load_store_head_readonly(puzzle_ids: List[str]) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for pid in puzzle_ids:
        p = STORE_BEST_DIR / f"{pid}.json"
        if p.is_file():
            obj = json.loads(p.read_text(encoding="utf-8"))
            prog = obj.get("program")
            if isinstance(prog, list):
                out[pid] = json.dumps(prog, separators=(",", ":"))
    return out


def main() -> int:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    puzzles = load_puzzles(WORKSPACE_ROOT / "data/puzzles.csv")
    meta = json.loads((WORKSPACE_ROOT / "benchmarks/scored_metadata.json").read_text(encoding="utf-8"))["puzzles"]
    init_map = load_csv_map(INIT_CSV)

    cpsat_map: Dict[str, str] = {}
    cpsat_meta_by_id: Dict[str, dict] = {}
    pmeta_by_id: Dict[str, dict] = {}
    shard_summaries = []
    all_target_ids: List[str] = []

    for w in manifest["workers"]:
        si = int(w["shard_index"])
        sdir = RUN_DIR / f"shard_{si:02d}"
        c_csv = sdir / f"shard_{si:02d}_cpsat.csv"
        if not c_csv.is_file():
            raise FileNotFoundError(f"Missing pulled CP-SAT CSV for shard {si:02d}: {c_csv}")

        cmap = load_csv_map(c_csv)
        if set(cmap.keys()) != set(w["puzzle_ids"]):
            raise ValueError(f"Shard {si:02d} ID mismatch")
        pmeta = w.get("puzzle_meta", {})
        for pid in w["puzzle_ids"]:
            cpsat_map[pid] = cmap[pid]
            pmeta_by_id[pid] = pmeta.get(pid, {})
            all_target_ids.append(pid)

        creport_p = sdir / f"shard_{si:02d}_cpsat_report.json"
        creport = json.loads(creport_p.read_text(encoding="utf-8")) if creport_p.is_file() else {}
        for row in creport.get("per_puzzle", []):
            cpsat_meta_by_id[row["id"]] = row

        st_p = sdir / f"shard_{si:02d}_stats.json"
        st = json.loads(st_p.read_text(encoding="utf-8")) if st_p.is_file() else {}
        shard_summaries.append({
            "shard": si,
            "kernel_ref": w["kernel_ref"],
            "version_number": w.get("version_number"),
            "puzzles": len(w["puzzle_ids"]),
            "ortools_ok": st.get("ortools_ok"),
            "ortools_info": st.get("ortools_check_stdout"),
            "wheel_method": (st.get("wheel_info") or {}).get("method"),
            "init_ops": st.get("init_total_ops"),
            "cpsat_ops": st.get("cpsat_total_ops"),
            "cpsat_delta": st.get("cpsat_delta_ops"),
            "cpsat_improved": st.get("cpsat_improved_puzzles"),
            "cpsat_equal_distinct": st.get("cpsat_equal_distinct_puzzles"),
            "cpsat_elapsed_sec": st.get("cpsat_elapsed_sec"),
            "total_elapsed_sec": st.get("total_elapsed_sec"),
            "cpsat_rc": st.get("cpsat_rc"),
            "is_private": (w.get("server_metadata") or {}).get("is_private"),
            "enable_gpu": (w.get("server_metadata") or {}).get("enable_gpu"),
            "enable_tpu": (w.get("server_metadata") or {}).get("enable_tpu", False),
            "enable_internet": (w.get("server_metadata") or {}).get("enable_internet"),
        })

    all_target_ids = sorted(all_target_ids)
    assert len(all_target_ids) == 360, f"Expected 360 puzzles, got {len(all_target_ids)}"

    live_store_map = load_store_head_readonly(all_target_ids)

    init_total = 0
    final_total = 0
    live_store_total = 0
    live_merged_total = 0
    init_pk48 = 0
    final_pk48 = 0
    pk48_freed: List[dict] = []
    pk48_entered: List[dict] = []

    improved_cnt = 0
    tied_lower_peak_cnt = 0
    equal_distinct_cnt = 0
    invalid_blocked = 0
    regressed_blocked = 0

    cpsat_status_counts: Dict[str, int] = defaultdict(int)
    sched_counts: Dict[str, int] = defaultdict(int)
    bridges_added_total = 0
    bridges_used_total = 0
    bridges_used_puzzles = 0
    bridges_strict_win_puzzles = 0
    bridges_strict_win_ops_saved = 0
    bridges_eq_distinct_puzzles = 0
    pool_sizes: List[int] = []
    num_lineages_list: List[int] = []

    by_tier = defaultdict(new_bucket)
    by_tier_family = defaultdict(new_bucket)
    by_family = defaultdict(new_bucket)
    by_bit_band = defaultdict(new_bucket)
    by_ceiling = defaultdict(new_bucket)
    wins: List[dict] = []
    tied_lp_list: List[dict] = []
    optimal_list: List[dict] = []
    bridge_wins: List[dict] = []
    bridge_eq_list: List[dict] = []
    crossed_rows: List[Tuple[str, str]] = []
    best_rows: List[Tuple[str, str]] = []

    for pid in all_target_ids:
        p = puzzles[pid]
        mb = max(p.targets).bit_length()
        fam = meta[pid]["predicted_family"]
        bb = bit_band(mb)
        cband = meta[pid]["ceiling_band"]
        nt = len(set(p.targets))
        tier = str(pmeta_by_id.get(pid, {}).get("tier", "unknown"))

        i_prog = init_map[pid]
        i_vr = verify_program(p, i_prog, program_json=i_prog, compute_diagnostics=True)
        if not i_vr.valid:
            raise RuntimeError(f"Init invalid on {pid}: {i_vr.error}")
        i_vals = extract_value_set(p, i_prog)

        c_prog_raw = cpsat_map[pid]
        c_vr_raw = verify_program(p, c_prog_raw, program_json=c_prog_raw, compute_diagnostics=True)
        c_vals = extract_value_set(p, c_prog_raw) if c_vr_raw.valid else i_vals

        cm = cpsat_meta_by_id.get(pid, {})
        st_name = str(cm.get("cpsat_status", "UNKNOWN"))
        sched_name = str(cm.get("scheduler_used", "unknown"))
        cpsat_status_counts[st_name] += 1
        sched_counts[sched_name] += 1

        ba = int(cm.get("bridges_added", 0))
        bu = int(cm.get("bridges_used", 0))
        bridges_added_total += ba
        bridges_used_total += bu
        if cm.get("pool_size"):
            pool_sizes.append(int(cm["pool_size"]))
        if cm.get("num_lineages"):
            num_lineages_list.append(int(cm["num_lineages"]))

        # Strict monotone rule for best CSV:
        # strictly better length, OR equal length with strictly lower peak_live_regs
        if c_vr_raw.valid and (
            c_vr_raw.length < i_vr.length
            or (c_vr_raw.length == i_vr.length and c_vr_raw.peak_live_regs < i_vr.peak_live_regs)
        ):
            f_prog, f_vr = c_prog_raw, c_vr_raw
        else:
            if not c_vr_raw.valid:
                invalid_blocked += 1
            elif c_vr_raw.length > i_vr.length:
                regressed_blocked += 1
            f_prog, f_vr = i_prog, i_vr

        # Distinct equal-length crossed-basin pool (for Triwalk v9 memetic parent pooling)
        is_eq_distinct = (
            c_vr_raw.valid
            and c_vr_raw.length == i_vr.length
            and c_vals != i_vals
        )
        if is_eq_distinct:
            equal_distinct_cnt += 1
            crossed_rows.append((pid, c_prog_raw))

        is_strict_win = f_vr.length < i_vr.length
        is_tied_lp = (f_vr.length == i_vr.length) and (f_vr.peak_live_regs < i_vr.peak_live_regs)
        is_optimal = (st_name == "OPTIMAL")

        if is_optimal:
            optimal_list.append({
                "id": pid,
                "tier": tier,
                "family": fam,
                "max_bits": mb,
                "init_ops": i_vr.length,
                "final_ops": f_vr.length,
                "delta": f_vr.length - i_vr.length,
                "pool_size": int(cm.get("pool_size", 0)),
                "num_lineages": int(cm.get("num_lineages", 0)),
                "bridges_used": bu,
            })

        if bu > 0 and c_vr_raw.valid and c_vr_raw.length <= i_vr.length:
            bridges_used_puzzles += 1
            if is_strict_win:
                bridges_strict_win_puzzles += 1
                bridges_strict_win_ops_saved += (i_vr.length - f_vr.length)
            elif is_eq_distinct:
                bridges_eq_distinct_puzzles += 1
                bridge_eq_list.append({
                    "id": pid,
                    "tier": tier,
                    "family": fam,
                    "max_bits": mb,
                    "ops": c_vr_raw.length,
                    "bridges_used": bu,
                    "scheduler_used": sched_name,
                })

        # Read-only comparison against live store/best/
        ls_prog = live_store_map.get(pid, i_prog)
        ls_vr = verify_program(p, ls_prog, program_json=ls_prog, compute_diagnostics=True)
        live_store_total += ls_vr.length
        live_merged_total += min(ls_vr.length, f_vr.length)

        init_total += i_vr.length
        final_total += f_vr.length
        if i_vr.peak_live_at_cap:
            init_pk48 += 1
        if f_vr.peak_live_at_cap:
            final_pk48 += 1
        if i_vr.peak_live_at_cap and not f_vr.peak_live_at_cap:
            pk48_freed.append({
                "id": pid,
                "tier": tier,
                "family": fam,
                "delta": f_vr.length - i_vr.length,
                "peak_before": i_vr.peak_live_regs,
                "peak_after": f_vr.peak_live_regs,
            })
        elif not i_vr.peak_live_at_cap and f_vr.peak_live_at_cap:
            pk48_entered.append({
                "id": pid,
                "tier": tier,
                "family": fam,
                "delta": f_vr.length - i_vr.length,
                "peak_before": i_vr.peak_live_regs,
                "peak_after": f_vr.peak_live_regs,
            })

        if is_strict_win:
            improved_cnt += 1
            rec = {
                "id": pid,
                "tier": tier,
                "family": fam,
                "max_bits": mb,
                "bit_band": bb,
                "ceiling_band": cband,
                "targets": nt,
                "init_ops": i_vr.length,
                "final_ops": f_vr.length,
                "delta": f_vr.length - i_vr.length,
                "init_peak": i_vr.peak_live_regs,
                "final_peak": f_vr.peak_live_regs,
                "pool_size": int(cm.get("pool_size", 0)),
                "num_lineages": int(cm.get("num_lineages", 0)),
                "bridges_added": ba,
                "bridges_used": bu,
                "cpsat_status": st_name,
                "scheduler_used": sched_name,
                "elapsed_sec": float(cm.get("elapsed_sec", 0.0)),
            }
            wins.append(rec)
            if bu > 0:
                bridge_wins.append(rec)
        elif is_tied_lp:
            tied_lower_peak_cnt += 1
            tied_lp_list.append({
                "id": pid,
                "tier": tier,
                "family": fam,
                "max_bits": mb,
                "ops": f_vr.length,
                "init_peak": i_vr.peak_live_regs,
                "final_peak": f_vr.peak_live_regs,
                "bridges_used": bu,
            })

        for grp in (by_tier[tier], by_tier_family[f"{tier}:{fam}"], by_family[fam], by_bit_band[bb], by_ceiling[cband]):
            grp["puzzles"] += 1
            grp["targets"] += nt
            grp["init_ops"] += i_vr.length
            grp["final_ops"] += f_vr.length
            if is_strict_win:
                grp["improved"] += 1
                if bu > 0:
                    grp["bridge_strict_wins"] += 1
                    grp["bridge_ops_saved"] += (i_vr.length - f_vr.length)
            if is_tied_lp:
                grp["tied_lower_peak"] += 1
            if is_eq_distinct:
                grp["equal_distinct_crossed"] += 1
                if bu > 0:
                    grp["bridge_eq_distinct"] += 1
            if is_optimal:
                grp["optimal_proofs"] += 1
            if i_vr.peak_live_at_cap:
                grp["init_pk48"] += 1
            if f_vr.peak_live_at_cap:
                grp["final_pk48"] += 1

        best_rows.append((pid, f_prog))

    for out_p, rows in ((OUT_BEST_CSV, best_rows), (OUT_CROSSED_CSV, crossed_rows)):
        tmp = out_p.with_suffix(".csv.tmp")
        with tmp.open("w", encoding="utf-8", newline="") as f:
            wr = csv.writer(f, lineterminator="\n")
            wr.writerow(["id", "program"])
            wr.writerows(rows)
        tmp.replace(out_p)

    wins.sort(key=lambda d: (d["delta"], -d["init_ops"], d["id"]))
    bridge_wins.sort(key=lambda d: (d["delta"], -d["bridges_used"], d["id"]))

    quota_now = get_quota_summary()
    gpu_before = manifest.get("quota_before", {}).get("resources", {}).get("GPU", {}).get("used_hours")
    gpu_after = quota_now.get("resources", {}).get("GPU", {}).get("used_hours")
    warm_1000 = int(manifest.get("snapshot_meta", {}).get("warmstart_1000_ops", 139129))

    summary = {
        "out_best_csv": str(OUT_BEST_CSV),
        "out_crossed_pool_csv": str(OUT_CROSSED_CSV),
        "puzzles": len(all_target_ids),
        "crossed_pool_rows": len(crossed_rows),
        "store_head_1000_before": warm_1000,
        "projected_store_head_1000_after": warm_1000 + (final_total - init_total),
        "init_total_ops": init_total,
        "final_total_ops": final_total,
        "total_delta_ops": final_total - init_total,
        "live_store_360_ops": live_store_total,
        "live_store_merged_delta": live_merged_total - live_store_total,
        "improved_puzzles": improved_cnt,
        "tied_lower_peak_puzzles": tied_lower_peak_cnt,
        "equal_distinct_crossed_puzzles": equal_distinct_cnt,
        "optimal_proofs_count": len(optimal_list),
        "invalid_blocked": invalid_blocked,
        "regressed_blocked": regressed_blocked,
        "init_pk48": init_pk48,
        "final_pk48": final_pk48,
        "pk48_delta": final_pk48 - init_pk48,
        "pk48_freed_count": len(pk48_freed),
        "pk48_entered_count": len(pk48_entered),
        "pk48_freed": pk48_freed,
        "pk48_entered": pk48_entered,
        "cpsat_telemetry": {
            "status_counts": dict(cpsat_status_counts),
            "scheduler_counts": dict(sched_counts),
            "avg_pool_size": round(sum(pool_sizes) / max(1, len(pool_sizes)), 1),
            "avg_lineages_per_puzzle": round(sum(num_lineages_list) / max(1, len(num_lineages_list)), 2),
            "bridges_added_total": bridges_added_total,
            "bridges_used_total": bridges_used_total,
            "bridges_used_puzzles": bridges_used_puzzles,
            "bridges_strict_win_puzzles": bridges_strict_win_puzzles,
            "bridges_strict_win_ops_saved": bridges_strict_win_ops_saved,
            "bridges_eq_distinct_puzzles": bridges_eq_distinct_puzzles,
        },
        "all_kernels_cpu_only": all(s.get("enable_gpu") is False and s.get("enable_tpu") is False for s in shard_summaries),
        "all_kernels_private": all(s.get("is_private") is True for s in shard_summaries),
        "all_kernels_offline": all(s.get("enable_internet") is False for s in shard_summaries),
        "gpu_quota_before_hours": gpu_before,
        "gpu_quota_after_hours": gpu_after,
        "gpu_quota_delta_hours": round((gpu_after or 0.0) - (gpu_before or 0.0), 4),
        "by_tier": finalize_buckets(by_tier),
        "by_tier_family": finalize_buckets(by_tier_family),
        "by_family": finalize_buckets(by_family),
        "by_bit_band": finalize_buckets(by_bit_band),
        "by_ceiling_band": finalize_buckets(by_ceiling),
        "optimal_proofs": optimal_list,
        "tied_lower_peak_list": tied_lp_list,
        "bridge_strict_wins": bridge_wins,
        "bridge_eq_distinct_list": bridge_eq_list,
        "all_wins": wins,
        "all_wins_count": len(wins),
        "shards": shard_summaries,
    }
    SUMMARY_JSON.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
