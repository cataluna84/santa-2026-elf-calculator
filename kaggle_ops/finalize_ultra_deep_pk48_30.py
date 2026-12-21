#!/usr/bin/env python3
"""Monotone-merge TASK-115 outputs across both private Kaggle CPU shards against init_139057.csv,
compute full 3-stage attribution (Stage 1 multi-lineage min_peak_sched vs Stage 2 480s Triwalk v9
vs Stage 3 final min_peak_sched), and verify 0 regressions.

Writes:
  - runs/kaggle_ultra_deep_pk48_30/ultra_deep_pk48_30_best.csv (30 verified monotone rows)
  - runs/kaggle_ultra_deep_pk48_30/finalize_summary.json (full per-stage, per-tier, per-puzzle,
    sibling-lineage, telemetry, and global max_len/pk48 impact diagnostics).
NEVER modifies store/ or submissions/.
"""

from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

csv.field_size_limit(16 * 1024 * 1024)

REPO = Path("/home/cataluna84/Documents/Workspace/santa_2026_kaggle")
sys.path.insert(0, str(REPO))

from kaggle_ops.common import get_quota_summary
from src.verifier import load_puzzles, verify_program

RUN_DIR = REPO / "runs/kaggle_ultra_deep_pk48_30"
MANIFEST_PATH = RUN_DIR / "batch_manifest.json"
META_PATH = RUN_DIR / "cohort30_meta.json"
INIT_CSV = RUN_DIR / "init_frozen.csv"
OUT_BEST_CSV = RUN_DIR / "ultra_deep_pk48_30_best.csv"
SUMMARY_JSON = RUN_DIR / "finalize_summary.json"

TELEMETRY_KEYS = (
    "total_moves",
    "memetic_offspring",
    "memetic_accepts",
    "memetic_improves",
    "memetic_won",
    "exact_d2_tries",
    "exact_d2_hits_17a",
    "exact_d2_hits_17b",
    "exact_d2_hits_17b_rev",
    "exact_d2_hits_17c",
    "exact_d2_hits_17f",
    "exact_d2_accepts",
    "exact_d2_improves",
    "exact_d2_accepts_17b_rev",
    "exact_d2_improves_17b_rev",
    "exact_d2_accepts_17f",
    "exact_d2_improves_17f",
    "soft_cap_rescue_tries",
    "soft_cap_rescued_sched",
    "soft_cap_rescued_remat",
    "peak48_decomp_accepts",
    "sweep_improves",
    "splice_saves",
    "soft_reg_accepts",
    "thorough_rescues",
    "cold_won",
)


def load_csv(path: Path) -> Dict[str, str]:
    out: Dict[str, str] = {}
    with path.open("r", encoding="utf-8", newline="") as f:
        r = csv.reader(f)
        hdr = next(r)
        assert hdr == ["id", "program"], f"Unexpected header in {path}: {hdr}"
        for row in r:
            if len(row) >= 2 and row[0].strip():
                out[row[0].strip()] = row[1].strip()
    return out


def find_file(root: Path, name: str) -> Path | None:
    direct = root / name
    if direct.is_file():
        return direct
    for p in root.rglob(name):
        if p.is_file():
            return p
    return None


def main() -> int:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    meta_list = json.loads(META_PATH.read_text(encoding="utf-8"))
    meta_by_id = {x["id"]: x for x in meta_list}
    ordered_ids = [x["id"] for x in meta_list]
    assert len(ordered_ids) == 30

    puzzles = load_puzzles(REPO / "data/puzzles.csv")
    init_map = load_csv(INIT_CSV)
    assert len(init_map) == 1000

    # Global max_len outside our 30-puzzle cohort so we know exact new global max_len!
    cohort_set = set(ordered_ids)
    non_cohort_max_len = 0
    non_cohort_pk48 = 0
    for pid, pstr in init_map.items():
        if pid in cohort_set:
            continue
        vr = verify_program(puzzles[pid], pstr, program_json=pstr, compute_diagnostics=True)
        non_cohort_max_len = max(non_cohort_max_len, vr.length)
        if vr.peak_live_regs == 48:
            non_cohort_pk48 += 1

    s1_map: Dict[str, str] = {}
    s2_map: Dict[str, str] = {}
    s3_map: Dict[str, str] = {}
    s1_stats_by_id: Dict[str, dict] = {}
    s2_stats_by_id: Dict[str, dict] = {}
    s3_stats_by_id: Dict[str, dict] = {}
    shard_stats_list: List[dict] = []
    tel_total = {k: 0 for k in TELEMETRY_KEYS}
    tw9_mps_vals: List[float] = []

    for w in manifest["workers"]:
        si = int(w["shard_index"])
        sdir = Path(w["pulled_dir"])
        f_s1 = find_file(sdir, f"shard_{si:02d}_stage1_best.csv")
        f_s2 = find_file(sdir, f"shard_{si:02d}_stage2_best.csv")
        f_s3 = find_file(sdir, f"shard_{si:02d}_best.csv")
        f_s1_j = find_file(sdir, f"shard_{si:02d}_stage1_stats.json")
        f_s2_j = find_file(sdir, f"shard_{si:02d}_stage2_stats.json")
        f_s3_j = find_file(sdir, f"shard_{si:02d}_stage3_stats.json")
        f_st = find_file(sdir, f"shard_{si:02d}_stats.json")
        if not (f_s1 and f_s2 and f_s3 and f_st):
            raise FileNotFoundError(f"Missing outputs in {sdir}: s1={f_s1} s2={f_s2} s3={f_s3} st={f_st}")

        for dst_map, src_f in ((s1_map, f_s1), (s2_map, f_s2), (s3_map, f_s3)):
            m = load_csv(src_f)
            assert set(m.keys()) == set(w["puzzle_ids"]), f"Shard {si:02d} ID mismatch in {src_f}"
            dst_map.update(m)

        if f_s1_j:
            for r in json.loads(f_s1_j.read_text(encoding="utf-8")).get("per_puzzle", []):
                s1_stats_by_id[r["id"]] = r
        if f_s2_j:
            s2j = json.loads(f_s2_j.read_text(encoding="utf-8"))
            for r in s2j.get("per_puzzle", []):
                s2_stats_by_id[r["id"]] = r
            tws = s2j.get("tw9_summary") or {}
            for k in TELEMETRY_KEYS:
                tel_total[k] += int(tws.get(k, 0))
            if tws.get("moves_per_sec_per_thread") is not None:
                tw9_mps_vals.append(float(tws["moves_per_sec_per_thread"]))
        if f_s3_j:
            for r in json.loads(f_s3_j.read_text(encoding="utf-8")).get("per_puzzle", []):
                s3_stats_by_id[r["id"]] = r
        shard_stats_list.append(json.loads(f_st.read_text(encoding="utf-8")))

    best_rows: List[tuple[str, str]] = []
    per_puzzle: List[dict] = []

    by_tier = defaultdict(lambda: {
        "n": 0, "targets": 0,
        "init_ops": 0, "s1_ops": 0, "s2_ops": 0, "final_ops": 0,
        "init_pk48": 0, "s1_pk48": 0, "s2_pk48": 0, "final_pk48": 0,
        "improved_ops": 0, "lower_peak_ties": 0,
        "s1_imp_ops": 0, "s1_imp_pk": 0, "s1_sib_wins": 0,
        "s2_imp_ops": 0, "s2_imp_pk": 0,
        "s3_imp_ops": 0, "s3_imp_pk": 0,
    })

    for pid in ordered_ids:
        pz = puzzles[pid]
        m = meta_by_id[pid]
        p0 = init_map[pid]
        vr0 = verify_program(pz, p0, program_json=p0, compute_diagnostics=True)
        assert vr0.valid

        # Re-verify each stage independently and enforce strict monotonicity at every boundary
        p1 = s1_map[pid]
        vr1 = verify_program(pz, p1, program_json=p1, compute_diagnostics=True)
        if not vr1.valid or vr1.length > vr0.length or (vr1.length == vr0.length and vr1.peak_live_regs > vr0.peak_live_regs):
            p1, vr1 = p0, vr0

        p2 = s2_map[pid]
        vr2 = verify_program(pz, p2, program_json=p2, compute_diagnostics=True)
        if not vr2.valid or vr2.length > vr1.length or (vr2.length == vr1.length and vr2.peak_live_regs > vr1.peak_live_regs):
            p2, vr2 = p1, vr1

        p3 = s3_map[pid]
        vr3 = verify_program(pz, p3, program_json=p3, compute_diagnostics=True)
        if not vr3.valid or vr3.length > vr2.length or (vr3.length == vr2.length and vr3.peak_live_regs > vr2.peak_live_regs):
            p3, vr3 = p2, vr2

        best_rows.append((pid, p3))

        s1r = s1_stats_by_id.get(pid, {})
        s3r = s3_stats_by_id.get(pid, {})
        rec = {
            "id": pid,
            "tier": m["tier"],
            "family": m["family"],
            "bits": m["bits"],
            "n_targets": m["n_targets"],
            "n_siblings": m["n_siblings"],
            "init_ops": vr0.length,
            "s1_ops": vr1.length,
            "s2_ops": vr2.length,
            "final_ops": vr3.length,
            "delta_s1_ops": vr1.length - vr0.length,
            "delta_s2_ops": vr2.length - vr1.length,
            "delta_s3_ops": vr3.length - vr2.length,
            "delta_net_ops": vr3.length - vr0.length,
            "init_peak": vr0.peak_live_regs,
            "s1_peak": vr1.peak_live_regs,
            "s2_peak": vr2.peak_live_regs,
            "final_peak": vr3.peak_live_regs,
            "delta_s1_peak": vr1.peak_live_regs - vr0.peak_live_regs,
            "delta_s2_peak": vr2.peak_live_regs - vr1.peak_live_regs,
            "delta_s3_peak": vr3.peak_live_regs - vr2.peak_live_regs,
            "delta_net_peak": vr3.peak_live_regs - vr0.peak_live_regs,
            "s1_winning_lineage": s1r.get("winning_lineage", "L0_init"),
            "s1_winning_source": s1r.get("winning_source", "init_frozen.csv"),
            "s1_sibling_won": bool(s1r.get("sibling_won", False)),
            "s3_dedup_saved_ops": int(s3r.get("dedup_saved_ops", 0)),
            "s3_dce_saved_ops": int(s3r.get("dce_saved_ops", 0)),
            "s3_rewire_accepts": int(s3r.get("rewire_accepts", 0)),
        }
        per_puzzle.append(rec)

        tb = by_tier[m["tier"]]
        tb["n"] += 1
        tb["targets"] += m["n_targets"]
        tb["init_ops"] += vr0.length
        tb["s1_ops"] += vr1.length
        tb["s2_ops"] += vr2.length
        tb["final_ops"] += vr3.length
        if vr0.peak_live_regs == 48: tb["init_pk48"] += 1
        if vr1.peak_live_regs == 48: tb["s1_pk48"] += 1
        if vr2.peak_live_regs == 48: tb["s2_pk48"] += 1
        if vr3.peak_live_regs == 48: tb["final_pk48"] += 1
        if vr3.length < vr0.length: tb["improved_ops"] += 1
        elif vr3.length == vr0.length and vr3.peak_live_regs < vr0.peak_live_regs: tb["lower_peak_ties"] += 1
        if vr1.length < vr0.length: tb["s1_imp_ops"] += 1
        if vr1.peak_live_regs < vr0.peak_live_regs: tb["s1_imp_pk"] += 1
        if rec["s1_sibling_won"]: tb["s1_sib_wins"] += 1
        if vr2.length < vr1.length: tb["s2_imp_ops"] += 1
        if vr2.peak_live_regs < vr1.peak_live_regs: tb["s2_imp_pk"] += 1
        if vr3.length < vr2.length: tb["s3_imp_ops"] += 1
        if vr3.peak_live_regs < vr2.peak_live_regs: tb["s3_imp_pk"] += 1

    with OUT_BEST_CSV.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["id", "program"])
        w.writerows(best_rows)

    init_tot = sum(r["init_ops"] for r in per_puzzle)
    s1_tot = sum(r["s1_ops"] for r in per_puzzle)
    s2_tot = sum(r["s2_ops"] for r in per_puzzle)
    final_tot = sum(r["final_ops"] for r in per_puzzle)

    cohort_final_max_len = max(r["final_ops"] for r in per_puzzle)
    new_global_max_len = max(non_cohort_max_len, cohort_final_max_len)
    init_pk48 = sum(1 for r in per_puzzle if r["init_peak"] == 48)
    s1_pk48 = sum(1 for r in per_puzzle if r["s1_peak"] == 48)
    s2_pk48 = sum(1 for r in per_puzzle if r["s2_peak"] == 48)
    final_pk48 = sum(1 for r in per_puzzle if r["final_peak"] == 48)

    for tb in by_tier.values():
        tb["delta_s1_ops"] = tb["s1_ops"] - tb["init_ops"]
        tb["delta_s2_ops"] = tb["s2_ops"] - tb["s1_ops"]
        tb["delta_s3_ops"] = tb["final_ops"] - tb["s2_ops"]
        tb["delta_net_ops"] = tb["final_ops"] - tb["init_ops"]
        tb["pk48_delta"] = tb["final_pk48"] - tb["init_pk48"]

    summary = {
        "task": "TASK-115",
        "experiment": "EXP-109_ultra_deep_pk48_30",
        "best_csv": str(OUT_BEST_CSV),
        "init_1000_ops": manifest["init_1000_ops"],
        "projected_1000_ops": manifest["init_1000_ops"] + (final_tot - init_tot),
        "init_global_max_len": manifest["init_1000_max_len"],
        "non_cohort_max_len": non_cohort_max_len,
        "cohort_final_max_len": cohort_final_max_len,
        "new_global_max_len": new_global_max_len,
        "non_cohort_pk48": non_cohort_pk48,
        "overall": {
            "n_puzzles": len(per_puzzle),
            "init_ops": init_tot,
            "s1_ops": s1_tot,
            "s2_ops": s2_tot,
            "final_ops": final_tot,
            "delta_net_ops": final_tot - init_tot,
            "stage_attribution_ops": {
                "stage1_multi_lineage_mps": s1_tot - init_tot,
                "stage2_tw9_480s": s2_tot - s1_tot,
                "stage3_final_mps": final_tot - s2_tot,
            },
            "stage_pk48": {
                "init": init_pk48,
                "stage1": s1_pk48,
                "stage2": s2_pk48,
                "final": final_pk48,
                "net_delta": final_pk48 - init_pk48,
            },
            "improved_ops_puzzles": sum(1 for r in per_puzzle if r["delta_net_ops"] < 0),
            "lower_peak_only_ties": sum(1 for r in per_puzzle if r["delta_net_ops"] == 0 and r["delta_net_peak"] < 0),
            "s1_sibling_wins": sum(1 for r in per_puzzle if r["s1_sibling_won"]),
            "tw9_mean_mps_per_thread": round(sum(tw9_mps_vals) / len(tw9_mps_vals), 1) if tw9_mps_vals else None,
        },
        "by_tier": dict(by_tier),
        "tw9_telemetry": tel_total,
        "shard_stats": shard_stats_list,
        "quota_before": manifest.get("quota_before"),
        "quota_after": get_quota_summary(),
        "improved_puzzles": [r for r in per_puzzle if r["delta_net_ops"] < 0],
        "decompressed_puzzles": [r for r in per_puzzle if r["delta_net_peak"] < 0],
        "pk48_freed_puzzles": [r for r in per_puzzle if r["init_peak"] == 48 and r["final_peak"] < 48],
        "pk48_remaining_puzzles": [r for r in per_puzzle if r["final_peak"] == 48],
        "per_puzzle": per_puzzle,
    }
    SUMMARY_JSON.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print("=== TASK-115 FINALIZE SUMMARY ===")
    print(f"Cohort (30p): {init_tot} -> S1:{s1_tot} ({s1_tot-init_tot:+d}) -> S2:{s2_tot} ({s2_tot-s1_tot:+d}) -> S3:{final_tot} ({final_tot-s2_tot:+d}) | NET: {final_tot-init_tot:+d} ops")
    print(f"Projected 1,000-puzzle total: {manifest['init_1000_ops']:,} -> {summary['projected_1000_ops']:,}")
    print(f"Global pk48: {init_pk48} -> S1:{s1_pk48} -> S2:{s2_pk48} -> Final:{final_pk48} (delta {final_pk48 - init_pk48:+d})")
    print(f"Global max_len: {manifest['init_1000_max_len']} -> {new_global_max_len}")
    print(f"Improved ops: {summary['overall']['improved_ops_puzzles']}/30 | Lower-peak ties: {summary['overall']['lower_peak_only_ties']}/30 | S1 sibling wins: {summary['overall']['s1_sibling_wins']}")
    print(f"Wrote {OUT_BEST_CSV} and {SUMMARY_JSON}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
