#!/usr/bin/env python3
"""Merge TASK-97 2-shard Kaggle CPU outputs, compute full diagnostics vs Wave-20 warm head,
and emit merged CSVs for strict local verification via src.eval_bench."""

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

RUN_DIR = WORKSPACE_ROOT / "runs/kaggle_d3_rolling_proto12"
WARM_CSV = WORKSPACE_ROOT / "submissions/cleanroom_wave8_current.csv"

ORDERED_IDS = [
    # 40-45b
    "scored_0139", "scored_0724", "scored_0544", "scored_0538",
    # 46-55b
    "scored_0001", "scored_0661", "scored_0565", "scored_0628",
    # 56-60b
    "scored_0682", "scored_0002", "scored_0183", "scored_0331",
]

BAND_MAP = {
    "scored_0139": "40-45b", "scored_0724": "40-45b",
    "scored_0544": "40-45b", "scored_0538": "40-45b",
    "scored_0001": "46-55b", "scored_0661": "46-55b",
    "scored_0565": "46-55b", "scored_0628": "46-55b",
    "scored_0682": "56-60b", "scored_0002": "56-60b",
    "scored_0183": "56-60b", "scored_0331": "56-60b",
}


def load_csv_map(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    if not path.is_file():
        return out
    with path.open("r", encoding="utf-8", newline="") as f:
        r = csv.DictReader(f)
        for row in r:
            out[row["id"].strip()] = row["program"].strip()
    return out


def write_csv(path: Path, ids: list[str], mp: dict[str, str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["id", "program"])
        for pid in ids:
            w.writerow([pid, mp[pid]])


def main() -> int:
    puzzles = load_puzzles(WORKSPACE_ROOT / "data/puzzles.csv")
    warm_map = load_csv_map(WARM_CSV)

    cold_map: dict[str, str] = {}
    tw9_map: dict[str, str] = {}
    stats_by_id: dict[str, dict] = {}

    for s in (0, 1):
        sdir = RUN_DIR / f"shard_{s}"
        cold_map.update(load_csv_map(sdir / f"cold_s{s}.csv"))
        tw9_map.update(load_csv_map(sdir / f"tw9_s{s}.csv"))
        sp = sdir / f"cold_s{s}_stats.json"
        if sp.is_file():
            data = json.loads(sp.read_text(encoding="utf-8"))
            for r in data.get("results", []):
                stats_by_id[r["puzzle_id"]] = r

    missing_cold = [pid for pid in ORDERED_IDS if pid not in cold_map]
    missing_tw9 = [pid for pid in ORDERED_IDS if pid not in tw9_map]
    if missing_cold or missing_tw9:
        print(f"MISSING: cold={missing_cold} tw9={missing_tw9}", file=sys.stderr)
        return 1

    cold_out = RUN_DIR / "d3_rolling_proto12_cold.csv"
    tw9_out = RUN_DIR / "d3_rolling_proto12_tw9.csv"
    write_csv(cold_out, ORDERED_IDS, cold_map)
    write_csv(tw9_out, ORDERED_IDS, tw9_map)

    audit_path = RUN_DIR / "shard_0/audit_exp_a.json"
    audit_data = json.loads(audit_path.read_text(encoding="utf-8")) if audit_path.is_file() else {}
    ab_path = RUN_DIR / "shard_0/static_ablation_s0_stats.json"
    ab_data = json.loads(ab_path.read_text(encoding="utf-8")) if ab_path.is_file() else {}

    per_puzzle = []
    band_agg = defaultdict(lambda: {
        "n": 0, "targets": 0, "bits_sum": 0,
        "warm_ops": 0, "cold_ops": 0, "tw9_ops": 0,
        "cost_hist": Counter(), "tpl_hist": Counter(),
        "setup_ops": 0, "dce_ops": 0, "max_d3": 0,
    })

    for pid in ORDERED_IDS:
        pz = puzzles[pid]
        band = BAND_MAP[pid]
        vr_warm = verify_program(pz, warm_map[pid], program_json=warm_map[pid])
        vr_cold = verify_program(pz, cold_map[pid], program_json=cold_map[pid])
        vr_tw9 = verify_program(pz, tw9_map[pid], program_json=tw9_map[pid])
        assert vr_warm.valid and vr_cold.valid and vr_tw9.valid, (pid, vr_cold.error, vr_tw9.error)

        st = stats_by_id.get(pid, {})
        n_t = len(pz.targets)
        max_b = max(pz.targets).bit_length()
        avg_b = sum(t.bit_length() for t in pz.targets) / n_t
        rec = {
            "id": pid,
            "band": band,
            "n_starts": len(pz.starting_values),
            "n_targets": n_t,
            "max_bits": max_b,
            "avg_bits": round(avg_b, 2),
            "ratio": round(max(pz.targets) / pz.value_limit, 3),
            "warm_ops": vr_warm.length,
            "warm_opt": round(vr_warm.length / n_t, 3),
            "cold_ops": vr_cold.length,
            "cold_opt": round(vr_cold.length / n_t, 3),
            "cold_bpo": round(sum(t.bit_length() for t in pz.targets) / vr_cold.length, 3),
            "cold_pk": vr_cold.peak_live_regs,
            "cold_vs_warm": vr_cold.length - vr_warm.length,
            "tw9_ops": vr_tw9.length,
            "tw9_opt": round(vr_tw9.length / n_t, 3),
            "tw9_pk": vr_tw9.peak_live_regs,
            "tw9_vs_cold": vr_tw9.length - vr_cold.length,
            "tw9_vs_warm": vr_tw9.length - vr_warm.length,
            "setup_ops": st.get("bank_setup_ops", 0),
            "dce_removed": st.get("dead_ops_removed", 0),
            "rebuilds": st.get("table_rebuilds", 0),
            "max_d1": st.get("max_d1_seen", 0),
            "max_d2": st.get("max_d2_seen", 0),
            "max_d3_unique": st.get("max_d3_unique_seen", 0),
            "elapsed_sec": st.get("elapsed_sec", 0.0),
            "table_build_sec": st.get("table_build_sec", 0.0),
            "search_sec": st.get("search_sec", 0.0),
            "cost_hist": st.get("cost_hist", {}),
            "template_hist": st.get("template_hist", {}),
        }
        per_puzzle.append(rec)

        ba = band_agg[band]
        ba["n"] += 1
        ba["targets"] += n_t
        ba["bits_sum"] += sum(t.bit_length() for t in pz.targets)
        ba["warm_ops"] += vr_warm.length
        ba["cold_ops"] += vr_cold.length
        ba["tw9_ops"] += vr_tw9.length
        ba["setup_ops"] += st.get("bank_setup_ops", 0)
        ba["dce_ops"] += st.get("dead_ops_removed", 0)
        ba["max_d3"] = max(ba["max_d3"], st.get("max_d3_unique_seen", 0))
        for k, v in st.get("cost_hist", {}).items():
            ba["cost_hist"][int(k)] += int(v)
        for k, v in st.get("template_hist", {}).items():
            ba["tpl_hist"][k] += int(v)

    summary = {
        "audit_exp_a": audit_data.get("audit", []),
        "static_ablation": ab_data.get("results", []),
        "per_puzzle": per_puzzle,
        "by_band": {},
        "overall": {
            "n_puzzles": len(per_puzzle),
            "total_targets": sum(r["n_targets"] for r in per_puzzle),
            "warm_ops": sum(r["warm_ops"] for r in per_puzzle),
            "cold_ops": sum(r["cold_ops"] for r in per_puzzle),
            "tw9_ops": sum(r["tw9_ops"] for r in per_puzzle),
            "cold_vs_warm": sum(r["cold_vs_warm"] for r in per_puzzle),
            "tw9_vs_warm": sum(r["tw9_vs_warm"] for r in per_puzzle),
            "tw9_beats_warm_count": sum(1 for r in per_puzzle if r["tw9_ops"] < r["warm_ops"]),
            "tw9_ties_warm_count": sum(1 for r in per_puzzle if r["tw9_ops"] == r["warm_ops"]),
            "cold_beats_warm_count": sum(1 for r in per_puzzle if r["cold_ops"] < r["warm_ops"]),
        },
    }
    for band in ("40-45b", "46-55b", "56-60b"):
        ba = band_agg[band]
        summary["by_band"][band] = {
            "n": ba["n"],
            "targets": ba["targets"],
            "warm_ops": ba["warm_ops"],
            "warm_opt": round(ba["warm_ops"] / ba["targets"], 3),
            "cold_ops": ba["cold_ops"],
            "cold_opt": round(ba["cold_ops"] / ba["targets"], 3),
            "cold_bpo": round(ba["bits_sum"] / ba["cold_ops"], 3),
            "tw9_ops": ba["tw9_ops"],
            "tw9_opt": round(ba["tw9_ops"] / ba["targets"], 3),
            "cold_vs_warm": ba["cold_ops"] - ba["warm_ops"],
            "tw9_vs_warm": ba["tw9_ops"] - ba["warm_ops"],
            "cost_hist": dict(sorted(ba["cost_hist"].items())),
            "template_hist": dict(ba["tpl_hist"].most_common()),
        }

    out_summary = RUN_DIR / "analysis_summary.json"
    out_summary.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary["overall"], indent=2))
    for band in ("40-45b", "46-55b", "56-60b"):
        b = summary["by_band"][band]
        print(
            f"BAND {band}: warm={b['warm_ops']} ({b['warm_opt']}/t) "
            f"cold={b['cold_ops']} ({b['cold_opt']}/t, {b['cold_vs_warm']:+d}, {b['cold_bpo']} b/op) "
            f"tw9={b['tw9_ops']} ({b['tw9_opt']}/t, {b['tw9_vs_warm']:+d})"
        )
        print(f"  cost_hist={b['cost_hist']}")
        print(f"  top_templates={list(b['template_hist'].items())[:8]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
