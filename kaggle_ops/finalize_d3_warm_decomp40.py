#!/usr/bin/env python3
"""Merge TASK-114 2-shard Kaggle CPU outputs, build strict monotone 40-puzzle CSV
(strictly shorter ops OR equal ops with strictly lower peak_live_regs), compute full
priority-tier/template/cone-size/register-reject diagnostics vs TASK-100's 90.9% reject rate,
and verify zero regressions vs frozen init CSV."""

from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

WORKSPACE_ROOT = Path("/home/cataluna84/Documents/Workspace/santa_2026_kaggle")
sys.path.insert(0, str(WORKSPACE_ROOT))

from src.verifier import load_puzzles, verify_program

csv.field_size_limit(16 * 1024 * 1024)

RUN_DIR = WORKSPACE_ROOT / "runs/kaggle_d3_warm_decomp40"
COHORT_PATH = RUN_DIR / "cohort40.json"
INIT_CSV_PATH = RUN_DIR / "init_frozen_40.csv"


def load_csv_map(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    if not path.is_file():
        return out
    with path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            out[row["id"].strip()] = row["program"].strip()
    return out


def main() -> int:
    cohort = json.loads(COHORT_PATH.read_text(encoding="utf-8"))
    puzzles = load_puzzles(WORKSPACE_ROOT / "data/puzzles.csv")
    init_map = load_csv_map(INIT_CSV_PATH)
    meta_by_id = {r["id"]: r for r in cohort["puzzles"]}
    ordered_ids = [r["id"] for r in cohort["puzzles"]]

    cand_map: dict[str, str] = {}
    stats_by_id: dict[str, dict] = {}
    shard_summaries = []

    for s in (0, 1):
        sdir = RUN_DIR / f"shard_{s}"
        cand_map.update(load_csv_map(sdir / f"collapsed_s{s}.csv"))
        sp = sdir / f"collapsed_s{s}_stats.json"
        if sp.is_file():
            for row in json.loads(sp.read_text(encoding="utf-8")).get("results", []):
                stats_by_id[row["id"]] = row
        smp = sdir / f"warm_collapse_s{s}_summary.json"
        if smp.is_file():
            shard_summaries.append(json.loads(smp.read_text(encoding="utf-8")))

    best_map: dict[str, str] = {}
    per_puzzle = []
    by_tier = defaultdict(lambda: {
        "n": 0, "targets": 0, "init_ops": 0, "final_ops": 0, "delta_ops": 0,
        "improved_ops_puzzles": 0, "improved_peak_puzzles": 0,
        "init_pk48": 0, "final_pk48": 0,
        "strict_alg_hits": 0, "cones_with_strict_hit": 0,
        "accepted_op_wins": 0, "accepted_peak_ties": 0,
        "reg_rejects_total": 0, "reg_reject_cones": 0,
        "target_wins": 0, "hub_wins": 0, "cascade_wins": 0,
        "total_sec": 0.0,
    })
    by_init_pk = defaultdict(lambda: {
        "n": 0, "init_ops": 0, "final_ops": 0, "delta_ops": 0,
        "strict_alg_hits": 0, "accepted_op_wins": 0, "accepted_peak_ties": 0, "reg_rejects_total": 0,
    })
    tpl_agg = defaultdict(lambda: {"alg_hits": 0, "accepted_wins": 0, "accepted_ties": 0, "ops_saved": 0, "reg_rejects": 0})
    cone_sz_agg = defaultdict(lambda: {"init_all": 0, "init_target": 0, "init_hub": 0, "attempted": 0, "alg_hits": 0, "accepted_wins": 0, "ops_saved": 0, "reg_rejects": 0})
    sched_tiers = [0, 0, 0]
    bank_sources = {"skeleton": 0, "local": 0, "diverse": 0}
    timing_agg = {"table_build_ms": 0.0, "search_ms": 0.0, "sched_ms": 0.0, "total_ms": 0.0}
    d3_tables_tot = 0
    d3_size_weighted = 0.0
    max_d3_seen = 0

    for pid in ordered_ids:
        puz = puzzles[pid]
        m = meta_by_id[pid]
        init_js = init_map[pid]
        init_vr = verify_program(puz, json.loads(init_js))
        assert init_vr.valid, f"Invalid init program for {pid}"

        cand_js = cand_map.get(pid, init_js)
        cand_vr = verify_program(puz, json.loads(cand_js))

        # Strict monotone merge: strictly fewer ops, OR equal ops with strictly lower peak_live_regs!
        if cand_vr.valid and (
            cand_vr.length < init_vr.length
            or (cand_vr.length == init_vr.length and cand_vr.peak_live_regs < init_vr.peak_live_regs)
        ):
            chosen_js = cand_js
            chosen_vr = cand_vr
        else:
            chosen_js = init_js
            chosen_vr = init_vr

        best_map[pid] = chosen_js
        st = stats_by_id.get(pid, {})
        delta_ops = chosen_vr.length - init_vr.length
        delta_pk = chosen_vr.peak_live_regs - init_vr.peak_live_regs

        per_puzzle.append({
            "id": pid,
            "family": m["family"],
            "priority_tier": m["priority_tier"],
            "in_t100_ind56": m["in_t100_ind56"],
            "t100_init_peak_live": m.get("t100_init_peak_live"),
            "t100_strict_hits": m.get("t100_strict_hits", 0),
            "t100_reg_rejects": m.get("t100_reg_rejects", 0),
            "max_bits": m["max_bits"],
            "n_targets": len(puz.targets),
            "ge4_cnt": m["ge4_cnt"],
            "ge4_mass": m["ge4_mass"],
            "max_cone": m["max_cone"],
            "init_ops": init_vr.length,
            "final_ops": chosen_vr.length,
            "delta_ops": delta_ops,
            "init_peak_live": init_vr.peak_live_regs,
            "final_peak_live": chosen_vr.peak_live_regs,
            "delta_peak_live": delta_pk,
            "strict_alg_hits": int(st.get("strict_alg_hits", 0)),
            "cones_with_strict_hit": int(st.get("cones_with_strict_hit", 0)),
            "accepted_op_wins": int(st.get("accepted_op_wins", 0)),
            "accepted_peak_ties": int(st.get("accepted_peak_ties", 0)),
            "reg_rejects_total": int(st.get("reg_rejects_total", 0)),
            "reg_reject_cones": int(st.get("reg_reject_cones", 0)),
            "target_wins": int(st.get("target_wins", 0)),
            "hub_wins": int(st.get("hub_wins", 0)),
            "cascade_wins": int(st.get("cascade_wins", 0)),
            "d3_tables_built": int(st.get("d3_tables_built", 0)),
            "avg_d3_size": float(st.get("avg_d3_size", 0.0)),
            "max_d3_size": int(st.get("max_d3_size", 0)),
            "passes_completed": int(st.get("passes_completed", 0)),
            "total_sec": round(float(st.get("timing_ms", {}).get("total_ms", 0.0)) / 1000.0, 2),
        })

        sa = by_tier[m["priority_tier"]]
        sa["n"] += 1
        sa["targets"] += len(puz.targets)
        sa["init_ops"] += init_vr.length
        sa["final_ops"] += chosen_vr.length
        sa["delta_ops"] += delta_ops
        if delta_ops < 0:
            sa["improved_ops_puzzles"] += 1
        if delta_ops == 0 and delta_pk < 0:
            sa["improved_peak_puzzles"] += 1
        if init_vr.peak_live_regs == 48:
            sa["init_pk48"] += 1
        if chosen_vr.peak_live_regs == 48:
            sa["final_pk48"] += 1
        sa["strict_alg_hits"] += int(st.get("strict_alg_hits", 0))
        sa["cones_with_strict_hit"] += int(st.get("cones_with_strict_hit", 0))
        sa["accepted_op_wins"] += int(st.get("accepted_op_wins", 0))
        sa["accepted_peak_ties"] += int(st.get("accepted_peak_ties", 0))
        sa["reg_rejects_total"] += int(st.get("reg_rejects_total", 0))
        sa["reg_reject_cones"] += int(st.get("reg_reject_cones", 0))
        sa["target_wins"] += int(st.get("target_wins", 0))
        sa["hub_wins"] += int(st.get("hub_wins", 0))
        sa["cascade_wins"] += int(st.get("cascade_wins", 0))
        sa["total_sec"] += float(st.get("timing_ms", {}).get("total_ms", 0.0)) / 1000.0

        pk_k = str(init_vr.peak_live_regs)
        pkb = by_init_pk[pk_k]
        pkb["n"] += 1
        pkb["init_ops"] += init_vr.length
        pkb["final_ops"] += chosen_vr.length
        pkb["delta_ops"] += delta_ops
        pkb["strict_alg_hits"] += int(st.get("strict_alg_hits", 0))
        pkb["accepted_op_wins"] += int(st.get("accepted_op_wins", 0))
        pkb["accepted_peak_ties"] += int(st.get("accepted_peak_ties", 0))
        pkb["reg_rejects_total"] += int(st.get("reg_rejects_total", 0))

        for k, v in (st.get("per_template") or {}).items():
            for fld in ("alg_hits", "accepted_wins", "accepted_ties", "ops_saved", "reg_rejects"):
                tpl_agg[k][fld] += int(v.get(fld, 0))
        for sz_s, v in (st.get("init_cone_hist") or {}).items():
            sz = int(sz_s)
            cone_sz_agg[sz]["init_all"] += int(v.get("all", 0))
            cone_sz_agg[sz]["init_target"] += int(v.get("target", 0))
            cone_sz_agg[sz]["init_hub"] += int(v.get("hub", 0))
        for sz_s, v in (st.get("per_cone_size") or {}).items():
            sz = int(sz_s)
            for fld in ("attempted", "alg_hits", "accepted_wins", "ops_saved", "reg_rejects"):
                cone_sz_agg[sz][fld] += int(v.get(fld, 0))
        stc = st.get("sched_tier_counts") or [0, 0, 0]
        for i in range(3):
            sched_tiers[i] += int(stc[i])
        bank_sources["skeleton"] += int(st.get("skeleton_wins", 0))
        bank_sources["local"] += int(st.get("local_wins", 0))
        bank_sources["diverse"] += int(st.get("diverse_wins", 0))
        tm = st.get("timing_ms") or {}
        for k in timing_agg:
            timing_agg[k] += float(tm.get(k, 0.0))
        dtbl = int(st.get("d3_tables_built", 0))
        d3_tables_tot += dtbl
        d3_size_weighted += dtbl * float(st.get("avg_d3_size", 0.0))
        max_d3_seen = max(max_d3_seen, int(st.get("max_d3_size", 0)))

    best_csv = RUN_DIR / "d3_warm_decomp40_best.csv"
    with best_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["id", "program"])
        for pid in ordered_ids:
            w.writerow([pid, best_map[pid]])

    tot_init = sum(r["init_ops"] for r in per_puzzle)
    tot_final = sum(r["final_ops"] for r in per_puzzle)
    tot_hits = sum(r["strict_alg_hits"] for r in per_puzzle)
    tot_rej = sum(r["reg_rejects_total"] for r in per_puzzle)
    tot_cone_hits = sum(r["cones_with_strict_hit"] for r in per_puzzle)
    tot_cone_rej = sum(r["reg_reject_cones"] for r in per_puzzle)

    summary = {
        "source_total_ops": cohort["source_total_ops"],
        "source_pk48": cohort["source_pk48"],
        "best_csv": str(best_csv),
        "shard_summaries": shard_summaries,
        "overall": {
            "n_puzzles": len(per_puzzle),
            "init_ops": tot_init,
            "final_ops": tot_final,
            "delta_ops": tot_final - tot_init,
            "improved_ops_puzzles": sum(1 for r in per_puzzle if r["delta_ops"] < 0),
            "improved_peak_only_puzzles": sum(1 for r in per_puzzle if r["delta_ops"] == 0 and r["delta_peak_live"] < 0),
            "improved_peak_any_puzzles": sum(1 for r in per_puzzle if r["delta_peak_live"] < 0),
            "init_pk48": sum(1 for r in per_puzzle if r["init_peak_live"] == 48),
            "final_pk48": sum(1 for r in per_puzzle if r["final_peak_live"] == 48),
            "pk48_delta": sum(1 for r in per_puzzle if r["final_peak_live"] == 48) - sum(1 for r in per_puzzle if r["init_peak_live"] == 48),
            "strict_alg_hits": tot_hits,
            "accepted_op_wins": sum(r["accepted_op_wins"] for r in per_puzzle),
            "accepted_peak_ties": sum(r["accepted_peak_ties"] for r in per_puzzle),
            "target_wins": sum(r["target_wins"] for r in per_puzzle),
            "hub_wins": sum(r["hub_wins"] for r in per_puzzle),
            "cascade_wins": sum(r["cascade_wins"] for r in per_puzzle),
            "reg_rejects_total": tot_rej,
            "cand_reg_reject_rate": round(tot_rej / tot_hits, 4) if tot_hits > 0 else 0.0,
            "cones_with_strict_hit": tot_cone_hits,
            "reg_reject_cones": tot_cone_rej,
            "cone_reg_reject_rate": round(tot_cone_rej / tot_cone_hits, 4) if tot_cone_hits > 0 else 0.0,
            "d3_tables_built": d3_tables_tot,
            "avg_d3_size": round(d3_size_weighted / d3_tables_tot, 1) if d3_tables_tot > 0 else 0.0,
            "max_d3_size": max_d3_seen,
            "sched_tiers": {
                "tier1_order_preserving": sched_tiers[0],
                "tier2_fixed_dag_fast": sched_tiers[1],
                "tier3_valueset_thorough": sched_tiers[2],
            },
            "bank_sources": bank_sources,
            "timing_sec": {k.replace("_ms", "_s"): round(v / 1000.0, 2) for k, v in timing_agg.items()},
        },
        "by_tier": {k: dict(v) for k, v in sorted(by_tier.items())},
        "by_init_peak_live": {k: dict(v) for k, v in sorted(by_init_pk.items(), key=lambda kv: int(kv[0]))},
        "by_template": dict(sorted(tpl_agg.items(), key=lambda kv: (-kv[1]["ops_saved"], -kv[1]["alg_hits"], kv[0]))),
        "by_cone_size": {str(k): dict(cone_sz_agg[k]) for k in sorted(cone_sz_agg.keys())},
        "per_puzzle": per_puzzle,
    }
    out_summary = RUN_DIR / "analysis_summary.json"
    out_summary.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary["overall"], indent=2))
    print("\nBY PRIORITY TIER:")
    for k, s in summary["by_tier"].items():
        rej_pct = (100.0 * s["reg_rejects_total"] / s["strict_alg_hits"]) if s["strict_alg_hits"] else 0.0
        print(
            f"  {k:24s}: n={s['n']:2d} {s['init_ops']} -> {s['final_ops']} ({s['delta_ops']:+d} ops, "
            f"imp_ops={s['improved_ops_puzzles']}, imp_pk={s['improved_peak_puzzles']}, "
            f"hits={s['strict_alg_hits']}, wins={s['accepted_op_wins']}, reg_rej={s['reg_rejects_total']} [{rej_pct:.1f}%], sec={s['total_sec']:.1f}s)"
        )
    print("\nBY INIT PEAK_LIVE:")
    for k, s in summary["by_init_peak_live"].items():
        rej_pct = (100.0 * s["reg_rejects_total"] / s["strict_alg_hits"]) if s["strict_alg_hits"] else 0.0
        print(
            f"  pk={k}: n={s['n']:2d} {s['init_ops']} -> {s['final_ops']} ({s['delta_ops']:+d} ops, "
            f"hits={s['strict_alg_hits']}, wins={s['accepted_op_wins']}, ties={s['accepted_peak_ties']}, reg_rej={s['reg_rejects_total']} [{rej_pct:.1f}%])"
        )
    print("\nBY TEMPLATE:")
    for k, v in summary["by_template"].items():
        print(f"  {k:18s}: hits={v['alg_hits']:4d} wins={v['accepted_wins']:4d} ties={v['accepted_ties']:3d} saved={v['ops_saved']:4d} reg_rej={v['reg_rejects']:4d}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
