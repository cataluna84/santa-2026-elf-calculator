#!/usr/bin/env python3
"""Monotone-merge all 5 Kaggle CPU Triwalk v6 SM510 shards against init_142283.csv
with strict verification and peak_live_regs tie-breaking, producing sm510_tw6_best.csv
and full family / bit-width / ceiling-band / Move 14-16 telemetry analysis."""

from __future__ import annotations

import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

WORKSPACE_ROOT = Path("/home/cataluna84/Documents/Workspace/santa_2026_kaggle")
sys.path.insert(0, str(WORKSPACE_ROOT))

from src.verifier import load_puzzles, verify_program

csv.field_size_limit(16 * 1024 * 1024)

RUN_DIR = WORKSPACE_ROOT / "runs/kaggle_triwalk_v6_sm510"
MANIFEST_PATH = RUN_DIR / "batch_manifest.json"
INIT_CSV = RUN_DIR / "init_142283.csv"
META_PATH = WORKSPACE_ROOT / "benchmarks/scored_metadata.json"
OUT_BEST_CSV = RUN_DIR / "sm510_tw6_best.csv"
OUT_RAW_CSV = RUN_DIR / "sm510_tw6_raw.csv"
SUMMARY_JSON = RUN_DIR / "sm510_tw6_merge_summary.json"

TELEMETRY_INT_KEYS = (
    "total_moves",
    "cone_improves",
    "lateral_improves",
    "hub_improves",
    "hdrop_improves",
    "sfactor_tries",
    "sfactor_improves",
    "peak_shed_tries",
    "peak_shed_improves",
    "peak_shed_drops",
    "rr2_tries",
    "rr2_improves",
    "cross_merge_tries",
    "cross_merge_accepts",
    "cross_merge_improves",
    "ils_kicks",
    "ils_accepts",
    "ils_improves",
    "neutral_accepts",
    "rrk_tries",
    "rrk_accepts",
    "rrk_improves",
    "hub_insert_tries",
    "hub_insert_accepts",
    "hub_insert_improves",
    "memetic_offspring",
    "memetic_accepts",
    "memetic_improves",
    "memetic_won",
    "peak48_decomp_accepts",
    "backbone_rrk_tries",
    "backbone_rrk_accepts",
    "backbone_rrk_improves",
    "mitm3_tries",
    "mitm3_accepts",
    "mitm3_improves",
    "illl_tries",
    "illl_accepts",
    "illl_improves",
    "mtrr_tries",
    "mtrr_accepts",
    "mtrr_improves",
    "sweep_improves",
    "splice_saves",
    "soft_reg_accepts",
    "thorough_rescues",
    "cold_won",
)


def load_csv_map(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    with path.open("r", encoding="utf-8", newline="") as f:
        r = csv.reader(f)
        hdr = next(r, None)
        if hdr != ["id", "program"]:
            raise ValueError(f"Unexpected header in {path}: {hdr}")
        for row in r:
            if len(row) >= 2 and row[0].strip():
                out[row[0].strip()] = row[1].strip()
    return out


def bit_band(bits: float) -> str:
    if bits < 25.0:
        return "<25b"
    if bits < 35.0:
        return "25-35b"
    if bits < 45.0:
        return "35-45b"
    if bits < 55.0:
        return "45-55b"
    return ">=55b"


def new_bucket() -> dict:
    return {
        "puzzles": 0,
        "targets": 0,
        "before_ops": 0,
        "after_ops": 0,
        "improved_len": 0,
        "tied_lower_peak": 0,
        "before_pk48": 0,
        "after_pk48": 0,
    }


def finalize_buckets(d: dict) -> dict:
    out = {}
    for k, v in sorted(d.items()):
        t = max(1, v["targets"])
        out[k] = {
            **v,
            "delta_ops": v["after_ops"] - v["before_ops"],
            "pk48_delta": v["after_pk48"] - v["before_pk48"],
            "before_ops_per_t": round(v["before_ops"] / t, 4),
            "after_ops_per_t": round(v["after_ops"] / t, 4),
        }
    return out


def main() -> int:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    out_root = Path(manifest["output_dir"])
    warm_map = load_csv_map(INIT_CSV)
    meta = json.loads(META_PATH.read_text(encoding="utf-8"))["puzzles"]
    puzzles = load_puzzles(WORKSPACE_ROOT / "data/puzzles.csv")

    sm510_ids = sorted(
        pid for pid, m in meta.items()
        if m["predicted_family"] in ("shared", "multiplicative")
    )
    assert len(sm510_ids) == 510

    shard_rows: dict[str, str] = {}
    raw_rows: dict[str, str] = {}
    shard_summaries = []
    telemetry_totals = {k: 0 for k in TELEMETRY_INT_KEYS}
    telemetry_wall_sum = 0.0
    telemetry_mps_list = []

    for w in manifest["workers"]:
        si = int(w["shard_index"])
        s_dir = out_root / f"shard_{si:02d}"
        scsv = s_dir / f"shard_{si:02d}_tw6.csv"
        if not scsv.is_file():
            scsv = s_dir / "shard_tw6.csv"
        if not scsv.is_file():
            raise FileNotFoundError(f"Missing pulled shard CSV in {s_dir}")

        smap = load_csv_map(scsv)
        if set(smap.keys()) != set(w["puzzle_ids"]):
            raise ValueError(f"Shard {si:02d} IDs mismatch ({len(smap)} vs {len(w['puzzle_ids'])})")
        for pid, prog in smap.items():
            if pid in shard_rows:
                raise ValueError(f"Duplicate puzzle ID across shards: {pid}")
            shard_rows[pid] = prog

        rcsv = s_dir / f"shard_{si:02d}_raw.csv"
        rmap = load_csv_map(rcsv) if rcsv.is_file() else smap
        for pid in w["puzzle_ids"]:
            raw_rows[pid] = rmap.get(pid, smap[pid])

        stats_p = s_dir / f"shard_{si:02d}_stats.json"
        st = json.loads(stats_p.read_text(encoding="utf-8")) if stats_p.is_file() else {}
        tws_p = s_dir / f"shard_{si:02d}_triwalk_summary.json"
        tws = json.loads(tws_p.read_text(encoding="utf-8")) if tws_p.is_file() else (st.get("triwalk_summary") or {})
        if tws:
            for k in TELEMETRY_INT_KEYS:
                telemetry_totals[k] += int(tws.get(k, 0))
            telemetry_wall_sum += float(tws.get("wall_sec", 0.0))
            if tws.get("moves_per_sec_per_thread") is not None:
                telemetry_mps_list.append(float(tws["moves_per_sec_per_thread"]))

        shard_summaries.append({
            "shard": si,
            "seed": st.get("seed", 7100 + si),
            "puzzles": len(w["puzzle_ids"]),
            "init": st.get("init_total_ops"),
            "best": st.get("best_total_ops"),
            "delta": st.get("delta_ops"),
            "improved": st.get("improved_puzzles"),
            "fallback": st.get("fallback_puzzles"),
            "build_sec": st.get("build_sec"),
            "elapsed_sec": st.get("elapsed_sec"),
            "triwalk_rc": st.get("triwalk_rc"),
            "moves_per_sec_per_thread": tws.get("moves_per_sec_per_thread") if tws else None,
            "peak_48_count": tws.get("peak_48_count") if tws else None,
            "mitm3_improves": tws.get("mitm3_improves") if tws else None,
            "mitm3_tries": tws.get("mitm3_tries") if tws else None,
            "illl_improves": tws.get("illl_improves") if tws else None,
            "illl_tries": tws.get("illl_tries") if tws else None,
            "mtrr_improves": tws.get("mtrr_improves") if tws else None,
            "mtrr_tries": tws.get("mtrr_tries") if tws else None,
            "memetic_improves": tws.get("memetic_improves") if tws else None,
            "memetic_won": tws.get("memetic_won") if tws else None,
            "backbone_rrk_improves": tws.get("backbone_rrk_improves") if tws else None,
        })

    assert set(shard_rows.keys()) == set(sm510_ids), f"Expected 510 IDs, got {len(shard_rows)}"

    with OUT_RAW_CSV.open("w", encoding="utf-8", newline="") as f_raw:
        wr = csv.writer(f_raw, lineterminator="\n")
        wr.writerow(["id", "program"])
        for pid in sm510_ids:
            wr.writerow([pid, raw_rows[pid]])

    init_total = 0
    merged_total = 0
    improved_len = 0
    tied_lower_peak = 0
    tied_kept_warm = 0
    regressed_blocked = 0
    invalid_blocked = 0
    warm_pk48 = 0
    merged_pk48 = 0

    by_family = defaultdict(new_bucket)
    by_bit_band = defaultdict(new_bucket)
    by_ceiling = defaultdict(new_bucket)
    by_fam_bit = defaultdict(new_bucket)
    drops = []

    with OUT_BEST_CSV.open("w", encoding="utf-8", newline="") as f:
        wr = csv.writer(f, lineterminator="\n")
        wr.writerow(["id", "program"])
        for pid in sm510_ids:
            p = puzzles[pid]
            w_prog = warm_map[pid]
            c_prog = shard_rows[pid]
            w_vr = verify_program(p, w_prog, program_json=w_prog, compute_diagnostics=True)
            if not w_vr.valid:
                raise RuntimeError(f"Warmstart invalid on {pid}: {w_vr.error}")
            c_vr = verify_program(p, c_prog, program_json=c_prog, compute_diagnostics=True)

            init_total += w_vr.length
            if w_vr.peak_live_at_cap:
                warm_pk48 += 1

            bits = float(meta[pid]["log10_max_target"]) * math.log2(10.0)
            bb = bit_band(bits)
            fam = meta[pid]["predicted_family"]
            cband = meta[pid]["ceiling_band"]
            nt = len(set(p.targets))

            is_imp = False
            is_tlp = False
            if not c_vr.valid:
                chosen, chosen_vr = w_prog, w_vr
                invalid_blocked += 1
            elif c_vr.length < w_vr.length:
                chosen, chosen_vr = c_prog, c_vr
                improved_len += 1
                is_imp = True
                drops.append({
                    "id": pid,
                    "family": fam,
                    "bits": round(bits, 1),
                    "bit_band": bb,
                    "ceiling_band": cband,
                    "targets": nt,
                    "before_ops": w_vr.length,
                    "after_ops": c_vr.length,
                    "delta_ops": c_vr.length - w_vr.length,
                    "before_peak": w_vr.peak_live_regs,
                    "after_peak": c_vr.peak_live_regs,
                })
            elif c_vr.length == w_vr.length:
                if c_vr.peak_live_regs < w_vr.peak_live_regs:
                    chosen, chosen_vr = c_prog, c_vr
                    tied_lower_peak += 1
                    is_tlp = True
                else:
                    chosen, chosen_vr = w_prog, w_vr
                    tied_kept_warm += 1
            else:
                chosen, chosen_vr = w_prog, w_vr
                regressed_blocked += 1

            merged_total += chosen_vr.length
            if chosen_vr.peak_live_at_cap:
                merged_pk48 += 1

            for grp in (by_family[fam], by_bit_band[bb], by_ceiling[cband], by_fam_bit[f"{fam}:{bb}"]):
                grp["puzzles"] += 1
                grp["targets"] += nt
                grp["before_ops"] += w_vr.length
                grp["after_ops"] += chosen_vr.length
                if is_imp:
                    grp["improved_len"] += 1
                if is_tlp:
                    grp["tied_lower_peak"] += 1
                if w_vr.peak_live_at_cap:
                    grp["before_pk48"] += 1
                if chosen_vr.peak_live_at_cap:
                    grp["after_pk48"] += 1

            wr.writerow([pid, chosen])

    drops.sort(key=lambda d: (d["delta_ops"], -d["before_ops"], d["id"]))

    summary = {
        "out_best_csv": str(OUT_BEST_CSV),
        "out_raw_csv": str(OUT_RAW_CSV),
        "puzzles": len(sm510_ids),
        "init_total_ops": init_total,
        "merged_total_ops": merged_total,
        "delta_ops": merged_total - init_total,
        "projected_store_head_ops": 142283 + (merged_total - init_total),
        "improved_len_puzzles": improved_len,
        "tied_len_lower_peak_puzzles": tied_lower_peak,
        "tied_len_kept_warm_puzzles": tied_kept_warm,
        "regressed_blocked": regressed_blocked,
        "invalid_blocked": invalid_blocked,
        "warm_pk48": warm_pk48,
        "merged_pk48": merged_pk48,
        "pk48_delta": merged_pk48 - warm_pk48,
        "by_family": finalize_buckets(by_family),
        "by_bit_band": finalize_buckets(by_bit_band),
        "by_ceiling_band": finalize_buckets(by_ceiling),
        "by_family_and_bit_band": finalize_buckets(by_fam_bit),
        "avg_moves_per_sec_per_thread": round(sum(telemetry_mps_list) / len(telemetry_mps_list), 2) if telemetry_mps_list else None,
        "telemetry_wall_sum_sec": round(telemetry_wall_sum, 2),
        "telemetry_totals": telemetry_totals,
        "top_25_drops": drops[:25],
        "shards": shard_summaries,
    }
    SUMMARY_JSON.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "top_25_drops"}, indent=2))
    print("\nTop 20 drops:")
    for d in drops[:20]:
        print(f"  {d['id']} ({d['family']}, {d['bits']}b, {d['ceiling_band']}): {d['before_ops']} -> {d['after_ops']} ({d['delta_ops']:+d}, pk {d['before_peak']}->{d['after_peak']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
