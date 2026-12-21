#!/usr/bin/env python3
"""Merge TASK-102 2-shard Kaggle CPU outputs, build strict monotone 90-puzzle CSV
(accept ONLY strictly shorter ops OR equal ops with strictly lower peak_live_regs),
compute full Tier 1 / Tier 2 / stage / family / move diagnostics, and verify zero regressions."""

from __future__ import annotations

import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

WORKSPACE_ROOT = Path("/home/cataluna84/Documents/Workspace/santa_2026_kaggle")
sys.path.insert(0, str(WORKSPACE_ROOT))

from src.verifier import load_puzzles, verify_program

csv.field_size_limit(16 * 1024 * 1024)

RUN_DIR = WORKSPACE_ROOT / "runs/kaggle_min_peak_sched90"
COHORT_PATH = RUN_DIR / "cohort90.json"
INIT_CSV_PATH = RUN_DIR / "init_frozen_90.csv"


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
        cand_map.update(load_csv_map(sdir / f"sched_s{s}.csv"))
        sp = sdir / f"sched_s{s}_stats.json"
        if sp.is_file():
            for row in json.loads(sp.read_text(encoding="utf-8")).get("results", []):
                stats_by_id[row["id"]] = row
        smp = sdir / f"min_peak_sched_s{s}_summary.json"
        if smp.is_file():
            shard_summaries.append(json.loads(smp.read_text(encoding="utf-8")))

    best_map: dict[str, str] = {}
    per_puzzle = []

    def empty_agg() -> dict:
        return {
            "n": 0, "init_ops": 0, "final_ops": 0, "delta_ops": 0,
            "init_peak_sum": 0, "stage_a_peak_sum": 0, "pure_topo_peak_sum": 0, "final_peak_sum": 0,
            "total_peak_drop": 0, "pure_topo_peak_drop": 0, "stage_a_peak_drop": 0,
            "puzzles_peak_improved": 0, "puzzles_ops_improved": 0,
            "init_pk48": 0, "stage_a_pk48": 0, "pure_topo_pk48": 0, "final_pk48": 0,
            "max_single_peak_drop": 0, "total_sec": 0.0,
        }

    by_tier = {"tier1_pk48": empty_agg(), "tier2_high_pk": empty_agg()}
    by_family = defaultdict(empty_agg)
    moves_agg = defaultdict(int)
    timing_agg = {"stage_a_ms": 0.0, "stage_b_ms": 0.0, "stage_c_ms": 0.0, "total_ms": 0.0}
    init_pk_hist = Counter()
    final_pk_hist = Counter()
    stage_a_strats = Counter()

    for pid in ordered_ids:
        puz = puzzles[pid]
        m = meta_by_id[pid]
        init_js = init_map[pid]
        init_vr = verify_program(puz, json.loads(init_js), compute_diagnostics=True)
        assert init_vr.valid, f"Invalid init for {pid}: {init_vr.error}"

        cand_js = cand_map.get(pid, init_js)
        cand_vr = verify_program(puz, json.loads(cand_js), compute_diagnostics=True)

        # Strict monotone rule: strictly fewer ops, OR equal ops with strictly lower peak_live_regs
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
        d_ops = chosen_vr.length - init_vr.length
        d_pk = chosen_vr.peak_live_regs - init_vr.peak_live_regs
        pk_drop = init_vr.peak_live_regs - chosen_vr.peak_live_regs

        st_a_pk = min(init_vr.peak_live_regs, int(st.get("stage_a_peak", init_vr.peak_live_regs)))
        pure_pk = min(st_a_pk, int(st.get("pure_topo_peak", st_a_pk)))
        init_pk_hist[init_vr.peak_live_regs] += 1
        final_pk_hist[chosen_vr.peak_live_regs] += 1
        if "stage_a_best_strategy" in st:
            stage_a_strats[int(st["stage_a_best_strategy"])] += 1

        row_info = {
            "id": pid,
            "tier": m["tier"],
            "family": m["family"],
            "max_bits": m["max_bits"],
            "n_targets": m["n_targets"],
            "init_ops": init_vr.length,
            "final_ops": chosen_vr.length,
            "delta_ops": d_ops,
            "init_peak": init_vr.peak_live_regs,
            "stage_a_peak": st_a_pk,
            "pure_topo_peak": pure_pk,
            "final_peak": chosen_vr.peak_live_regs,
            "delta_peak": d_pk,
            "peak_drop": pk_drop,
            "init_steps_at_peak": int(st.get("init_steps_at_peak", 0)),
            "final_steps_at_peak": int(st.get("final_steps_at_peak", 0)),
            "dedup_saved_ops": int(st.get("dedup_saved_ops", 0)),
            "dce_saved_ops": int(st.get("dce_saved_ops", 0)),
            "total_sec": round(float(st.get("total_ms", 0.0)) / 1000.0, 2),
        }
        per_puzzle.append(row_info)

        for bucket in (by_tier[m["tier"]], by_family[m["family"]]):
            bucket["n"] += 1
            bucket["init_ops"] += init_vr.length
            bucket["final_ops"] += chosen_vr.length
            bucket["delta_ops"] += d_ops
            bucket["init_peak_sum"] += init_vr.peak_live_regs
            bucket["stage_a_peak_sum"] += st_a_pk
            bucket["pure_topo_peak_sum"] += pure_pk
            bucket["final_peak_sum"] += chosen_vr.peak_live_regs
            bucket["total_peak_drop"] += pk_drop
            bucket["pure_topo_peak_drop"] += (init_vr.peak_live_regs - pure_pk)
            bucket["stage_a_peak_drop"] += (init_vr.peak_live_regs - st_a_pk)
            if pk_drop > 0:
                bucket["puzzles_peak_improved"] += 1
            if d_ops < 0:
                bucket["puzzles_ops_improved"] += 1
            if init_vr.peak_live_regs == 48:
                bucket["init_pk48"] += 1
            if st_a_pk == 48:
                bucket["stage_a_pk48"] += 1
            if pure_pk == 48:
                bucket["pure_topo_pk48"] += 1
            if chosen_vr.peak_live_regs == 48:
                bucket["final_pk48"] += 1
            if pk_drop > bucket["max_single_peak_drop"]:
                bucket["max_single_peak_drop"] = pk_drop
            bucket["total_sec"] += float(st.get("total_ms", 0.0)) / 1000.0

        for k in (
            "shift_tries", "shift_accepts", "block_tries", "block_accepts",
            "swap_tries", "swap_accepts", "lns_tries", "lns_accepts",
            "rewire_tries", "rewire_accepts", "dce_op_wins", "ils_kicks",
        ):
            moves_agg[k] += int(st.get(k, 0))
        for k in timing_agg:
            timing_agg[k] += float(st.get(k, 0.0))

    best_csv = RUN_DIR / "min_peak_sched90_best.csv"
    with best_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["id", "program"])
        for pid in ordered_ids:
            w.writerow([pid, best_map[pid]])

    max_drop_row = max(per_puzzle, key=lambda r: (r["peak_drop"], -r["delta_ops"], r["id"]))
    overall = {
        "n_puzzles": len(per_puzzle),
        "init_ops": sum(r["init_ops"] for r in per_puzzle),
        "final_ops": sum(r["final_ops"] for r in per_puzzle),
        "delta_ops": sum(r["delta_ops"] for r in per_puzzle),
        "puzzles_ops_improved": sum(1 for r in per_puzzle if r["delta_ops"] < 0),
        "puzzles_peak_improved": sum(1 for r in per_puzzle if r["peak_drop"] > 0),
        "init_pk48": sum(1 for r in per_puzzle if r["init_peak"] == 48),
        "stage_a_pk48": sum(1 for r in per_puzzle if r["stage_a_peak"] == 48),
        "pure_topo_pk48": sum(1 for r in per_puzzle if r["pure_topo_peak"] == 48),
        "final_pk48": sum(1 for r in per_puzzle if r["final_peak"] == 48),
        "freed_pk48": sum(1 for r in per_puzzle if r["init_peak"] == 48 and r["final_peak"] < 48),
        "total_peak_drop": sum(r["peak_drop"] for r in per_puzzle),
        "stage_a_peak_drop": sum(r["init_peak"] - r["stage_a_peak"] for r in per_puzzle),
        "pure_topo_peak_drop": sum(r["init_peak"] - r["pure_topo_peak"] for r in per_puzzle),
        "max_single_peak_drop": max_drop_row["peak_drop"],
        "max_single_peak_drop_id": max_drop_row["id"],
        "max_single_peak_drop_transition": f"{max_drop_row['init_peak']}->{max_drop_row['final_peak']}",
        "init_peak_hist": {str(k): int(v) for k, v in sorted(init_pk_hist.items(), reverse=True)},
        "final_peak_hist": {str(k): int(v) for k, v in sorted(final_pk_hist.items(), reverse=True)},
        "stage_a_best_strategy_hist": {str(k): int(v) for k, v in sorted(stage_a_strats.items())},
        "moves": dict(moves_agg),
        "timing_sec": {k.replace("_ms", "_s"): round(v / 1000.0, 2) for k, v in timing_agg.items()},
    }

    summary = {
        "source_total_ops": cohort["source_total_ops"],
        "best_csv": str(best_csv),
        "shard_summaries": shard_summaries,
        "overall": overall,
        "by_tier": by_tier,
        "by_family": dict(by_family),
        "per_puzzle": per_puzzle,
    }
    out_summary = RUN_DIR / "analysis_summary.json"
    out_summary.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print(json.dumps(overall, indent=2))
    for tname in ("tier1_pk48", "tier2_high_pk"):
        b = by_tier[tname]
        print(
            f"TIER {tname}: n={b['n']} ops={b['init_ops']}->{b['final_ops']}({b['delta_ops']:+d}) "
            f"pk_drop={b['total_peak_drop']} (stageA={b['stage_a_peak_drop']}, pureB={b['pure_topo_peak_drop']}) "
            f"imp_pk={b['puzzles_peak_improved']}/{b['n']} pk48={b['init_pk48']}->{b['final_pk48']} "
            f"max_drop={b['max_single_peak_drop']}"
        )
    print("\nTop 15 peak drops:")
    for r in sorted(per_puzzle, key=lambda x: (-x["peak_drop"], x["delta_ops"], x["id"]))[:15]:
        print(
            f"  {r['id']} ({r['tier']}, {r['family']}): peak {r['init_peak']}->{r['final_peak']} (-{r['peak_drop']}) "
            f"[A:{r['stage_a_peak']} B:{r['pure_topo_peak']}], ops {r['init_ops']}->{r['final_ops']} ({r['delta_ops']:+d})"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
