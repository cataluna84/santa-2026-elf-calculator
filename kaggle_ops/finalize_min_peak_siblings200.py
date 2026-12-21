#!/usr/bin/env python3
"""Merge TASK-117 2-shard Kaggle CPU multi-lineage sibling mining outputs,
build strict monotone CSV runs/kaggle_min_peak_siblings200/min_peak_siblings200_best.csv
(accept ONLY strictly shorter ops OR equal ops with strictly lower peak_live_regs vs init_139033.csv),
compute full breakdown by family / bit-band / sibling source / dedup vs DCE / pk48,
and verify zero errors and zero regressions."""

from __future__ import annotations

import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

WORKSPACE_ROOT = Path("/home/cataluna84/Documents/Workspace/santa_2026_kaggle")
sys.path.insert(0, str(WORKSPACE_ROOT))

from kaggle_ops.common import get_quota_summary
from src.verifier import load_puzzles, verify_program

csv.field_size_limit(16 * 1024 * 1024)

RUN_DIR = WORKSPACE_ROOT / "runs/kaggle_min_peak_siblings200"
COHORT_PATH = RUN_DIR / "cohort_siblings200.json"
INIT_COHORT_PATH = RUN_DIR / "init_cohort200.csv"
LAUNCH_MANIFEST_PATH = RUN_DIR / "launch_manifest.json"
OUT_CSV = RUN_DIR / "min_peak_siblings200_best.csv"
OUT_SUMMARY = RUN_DIR / "finalize_summary.json"


def load_csv_map(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    if not path.is_file():
        return out
    with path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            out[row["id"].strip()] = row["program"].strip()
    return out


def bit_band(bits: int) -> str:
    if bits >= 56:
        return "56-60b"
    if bits >= 46:
        return "46-55b"
    if bits >= 40:
        return "40-45b"
    if bits >= 26:
        return "26-39b"
    return "<=25b"


def empty_agg() -> dict:
    return {
        "n": 0,
        "sib_runs": 0,
        "init_ops": 0,
        "final_ops": 0,
        "delta_ops": 0,
        "init_pk48": 0,
        "final_pk48": 0,
        "freed_pk48": 0,
        "init_peak_sum": 0,
        "final_peak_sum": 0,
        "total_peak_drop": 0,
        "switched_total": 0,
        "switched_ops": 0,
        "switched_peak_only": 0,
        "dedup_saved_ops": 0,
        "dce_saved_ops": 0,
        "max_single_peak_drop": 0,
    }


def add_to_agg(b: dict, r: dict) -> None:
    b["n"] += 1
    b["sib_runs"] += r["n_siblings_run"]
    b["init_ops"] += r["init_ops"]
    b["final_ops"] += r["final_ops"]
    b["delta_ops"] += r["delta_ops"]
    if r["init_peak"] == 48:
        b["init_pk48"] += 1
    if r["final_peak"] == 48:
        b["final_pk48"] += 1
    if r["init_peak"] == 48 and r["final_peak"] < 48:
        b["freed_pk48"] += 1
    b["init_peak_sum"] += r["init_peak"]
    b["final_peak_sum"] += r["final_peak"]
    b["total_peak_drop"] += r["peak_drop"]
    if r["switched_to_sibling"]:
        b["switched_total"] += 1
        if r["delta_ops"] < 0:
            b["switched_ops"] += 1
        elif r["peak_drop"] > 0:
            b["switched_peak_only"] += 1
    b["dedup_saved_ops"] += r["winning_dedup_saved_ops"]
    b["dce_saved_ops"] += r["winning_dce_saved_ops"]
    if r["peak_drop"] > b["max_single_peak_drop"]:
        b["max_single_peak_drop"] = r["peak_drop"]


def main() -> int:
    cohort = json.loads(COHORT_PATH.read_text(encoding="utf-8"))
    init_map = load_csv_map(INIT_COHORT_PATH)
    puzzles = load_puzzles(WORKSPACE_ROOT / "data/puzzles.csv")
    launch_manifest = json.loads(LAUNCH_MANIFEST_PATH.read_text(encoding="utf-8")) if LAUNCH_MANIFEST_PATH.is_file() else {}

    meta_by_id = {p["id"]: p for p in cohort["puzzles"]}

    shard_best_maps: dict[str, str] = {}
    shard_sel_by_id: dict[str, dict] = {}
    shard_summaries = []

    for s_idx in (0, 1):
        sdir = RUN_DIR / f"shard_{s_idx}"
        smap = load_csv_map(sdir / f"shard_{s_idx:02d}_best.csv")
        shard_best_maps.update(smap)
        sel_obj = json.loads((sdir / f"shard_{s_idx:02d}_selection_stats.json").read_text(encoding="utf-8"))
        for r in sel_obj["results"]:
            shard_sel_by_id[r["id"]] = r
        sum_p = sdir / f"min_peak_siblings200_s{s_idx}_summary.json"
        if sum_p.is_file():
            shard_summaries.append(json.loads(sum_p.read_text(encoding="utf-8")))

    assert len(shard_best_maps) == len(meta_by_id), (
        f"Expected {len(meta_by_id)} shard best rows, got {len(shard_best_maps)}"
    )

    best_rows: list[tuple[str, str]] = []
    per_puzzle: list[dict] = []
    overall = empty_agg()
    by_family: dict[str, dict] = defaultdict(empty_agg)
    by_bit_band: dict[str, dict] = defaultdict(empty_agg)
    winning_source_counts: Counter[str] = Counter()
    winning_lineage_counts: Counter[str] = Counter()

    for pmeta in cohort["puzzles"]:
        pid = pmeta["id"]
        pz = puzzles[pid]
        init_p = init_map[pid]
        cand_p = shard_best_maps[pid]

        init_vr = verify_program(pz, json.loads(init_p), compute_diagnostics=True)
        assert init_vr.valid, f"Invalid init program on {pid}: {init_vr.error}"
        cand_vr = verify_program(pz, json.loads(cand_p), compute_diagnostics=True)
        assert cand_vr.valid, f"Invalid candidate program on {pid}: {cand_vr.error}"

        # Independent strict monotone gate against init_139033
        strictly_better = (
            cand_vr.length < init_vr.length
            or (cand_vr.length == init_vr.length and cand_vr.peak_live_regs < init_vr.peak_live_regs)
        )
        if strictly_better:
            chosen_p = cand_p
            chosen_vr = cand_vr
            switched = True
        else:
            assert cand_vr.length >= init_vr.length, f"Logic error on {pid}"
            chosen_p = init_p
            chosen_vr = init_vr
            switched = False

        sel = shard_sel_by_id[pid]
        winning_lineage = sel["winning_lineage"] if switched else "init_frozen"
        winning_source = sel["winning_source"] if switched else "init_frozen.csv"
        dedup_ops = int(sel.get("winning_dedup_saved_ops", 0)) if (switched and chosen_vr.length < init_vr.length) else 0
        dce_ops = int(sel.get("winning_dce_saved_ops", 0)) if (switched and chosen_vr.length < init_vr.length) else 0

        rec = {
            "id": pid,
            "rank": pmeta["rank"],
            "family": pmeta["family"],
            "max_bits": pmeta["max_bits"],
            "bit_band": bit_band(pmeta["max_bits"]),
            "shard_index": pmeta["shard_index"],
            "total_archive_siblings": pmeta["total_archive_siblings"],
            "n_siblings_run": int(sel["n_siblings_run"]),
            "init_ops": init_vr.length,
            "final_ops": chosen_vr.length,
            "delta_ops": chosen_vr.length - init_vr.length,
            "init_peak": init_vr.peak_live_regs,
            "final_peak": chosen_vr.peak_live_regs,
            "peak_drop": init_vr.peak_live_regs - chosen_vr.peak_live_regs,
            "switched_to_sibling": switched,
            "winning_lineage": winning_lineage,
            "winning_source": winning_source,
            "winning_dedup_saved_ops": dedup_ops,
            "winning_dce_saved_ops": dce_ops,
            "lineages": sel.get("lineages", []),
        }
        per_puzzle.append(rec)
        best_rows.append((pid, chosen_p))

        add_to_agg(overall, rec)
        add_to_agg(by_family[rec["family"]], rec)
        add_to_agg(by_bit_band[rec["bit_band"]], rec)
        winning_lineage_counts[winning_lineage] += 1
        if switched:
            top_dir = winning_source.split("/")[1] if "/" in winning_source else winning_source
            winning_source_counts[top_dir] += 1

    # Write strict monotone CSV
    with OUT_CSV.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["id", "program"])
        w.writerows(best_rows)

    quota_after = get_quota_summary()
    quota_before = launch_manifest.get("quota_before", {})
    gpu_before = quota_before.get("resources", {}).get("GPU", {}).get("used_hours")
    gpu_after = quota_after.get("resources", {}).get("GPU", {}).get("used_hours")

    summary = {
        "task": "TASK-117",
        "experiment": "EXP-111_min_peak_siblings200",
        "output_csv": str(OUT_CSV.relative_to(WORKSPACE_ROOT)),
        "source_total_ops": cohort["source_total_ops"],
        "projected_full_ops": cohort["source_total_ops"] + overall["delta_ops"],
        "source_pk48_count": cohort["source_pk48_count"],
        "projected_full_pk48_count": cohort["source_pk48_count"] + (overall["final_pk48"] - overall["init_pk48"]),
        "overall": overall,
        "by_family": dict(by_family),
        "by_bit_band": dict(by_bit_band),
        "winning_lineage_counts": dict(winning_lineage_counts),
        "winning_source_runs": dict(winning_source_counts.most_common()),
        "gpu_hours_before": gpu_before,
        "gpu_hours_after": gpu_after,
        "gpu_hours_delta": round(gpu_after - gpu_before, 4) if (gpu_before is not None and gpu_after is not None) else None,
        "shard_summaries": shard_summaries,
        "ops_improved_puzzles": sorted(
            [r for r in per_puzzle if r["delta_ops"] < 0],
            key=lambda x: (x["delta_ops"], -x["peak_drop"], x["id"]),
        ),
        "peak_only_switched_puzzles": sorted(
            [r for r in per_puzzle if r["switched_to_sibling"] and r["delta_ops"] == 0 and r["peak_drop"] > 0],
            key=lambda x: (-x["peak_drop"], -x["init_peak"], -x["init_ops"], x["id"]),
        ),
        "per_puzzle": per_puzzle,
    }
    OUT_SUMMARY.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print("=== OVERALL ===")
    print(json.dumps(overall, indent=2))
    print(
        f"Projected 1000-puzzle head: {summary['source_total_ops']} -> {summary['projected_full_ops']} "
        f"({overall['delta_ops']:+d}), pk48: {summary['source_pk48_count']} -> {summary['projected_full_pk48_count']} "
        f"({overall['final_pk48'] - overall['init_pk48']:+d})"
    )
    print(f"GPU quota: before={gpu_before}h after={gpu_after}h delta={summary['gpu_hours_delta']}h")
    print("Winning lineages:", dict(winning_lineage_counts))
    print("Top winning source runs:", winning_source_counts.most_common(12))

    print("\nBy family:")
    for fam, b in sorted(by_family.items()):
        print(
            f"  {fam:15s}: n={b['n']:3d} sibs={b['sib_runs']:3d} ops={b['init_ops']}->{b['final_ops']}({b['delta_ops']:+d}) "
            f"switched={b['switched_total']} ({b['switched_ops']}ops + {b['switched_peak_only']}pk) "
            f"pk_drop={b['total_peak_drop']} pk48={b['init_pk48']}->{b['final_pk48']}"
        )

    print("\nOp-saving puzzles:")
    for r in summary["ops_improved_puzzles"]:
        print(
            f"  {r['id']} ({r['family']}, {r['max_bits']}b): ops {r['init_ops']}->{r['final_ops']}({r['delta_ops']:+d}) "
            f"[dedup={r['winning_dedup_saved_ops']} dce={r['winning_dce_saved_ops']}] "
            f"pk {r['init_peak']}->{r['final_peak']} via {r['winning_lineage']} ({r['winning_source']})"
        )

    print("\nTop 20 peak-only sibling switches:")
    for r in summary["peak_only_switched_puzzles"][:20]:
        print(
            f"  {r['id']} ({r['family']}, {r['max_bits']}b): pk {r['init_peak']}->{r['final_peak']}(-{r['peak_drop']}) "
            f"ops={r['init_ops']} via {r['winning_lineage']} ({r['winning_source']})"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
