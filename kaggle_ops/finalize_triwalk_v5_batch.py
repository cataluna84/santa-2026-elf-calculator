#!/usr/bin/env python3
"""Monotone-merge all 10 pulled Kaggle Triwalk v5 shard CSVs with peak_live tie-breaking,
save raw & best CSVs under runs/kaggle_triwalk_v5/, and compute full per-family,
per-ceiling-band, pk48, and v5 Move 10-13 telemetry summaries."""

from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from kaggle_ops.common import DEFAULT_OUTPUTS_DIR, WORKSPACE_ROOT, load_puzzle_ids
from src.verifier import load_puzzles, verify_program

csv.field_size_limit(16 * 1024 * 1024)

BATCH_ID = "triwalk_v5_60s_scored"
MANIFEST_PATH = DEFAULT_OUTPUTS_DIR / BATCH_ID / "batch_manifest.json"
WARMSTART_CSV = WORKSPACE_ROOT / "submissions/cleanroom_wave8_current.csv"
OUT_DIR = WORKSPACE_ROOT / "runs/kaggle_triwalk_v5"
OUT_BEST_CSV = OUT_DIR / "scored1000_tw5_60s_best.csv"
OUT_RAW_CSV = OUT_DIR / "scored1000_tw5_60s_raw.csv"
SUMMARY_JSON = OUT_DIR / "scored1000_tw5_60s_merge_summary.json"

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


def new_group_bucket() -> dict:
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


def finalize_group_dict(d: dict) -> dict:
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
    batch_out_dir = Path(manifest["output_dir"])
    warm_map = load_csv_map(WARMSTART_CSV)
    scored_ids = load_puzzle_ids("scored")
    puzzles = load_puzzles(WORKSPACE_ROOT / "data/puzzles.csv")
    assert len(scored_ids) == 1000

    meta = json.loads((WORKSPACE_ROOT / "benchmarks/scored_metadata.json").read_text(encoding="utf-8"))["puzzles"]

    shard_rows: dict[str, str] = {}
    raw_rows: dict[str, str] = {}
    shard_summaries = []
    telemetry_totals = {k: 0 for k in TELEMETRY_INT_KEYS}
    telemetry_wall_sum = 0.0
    telemetry_shards_present = 0

    for w in manifest["workers"]:
        si = int(w["shard_index"])
        w_dir = batch_out_dir / f"worker_{si:02d}"
        scsv = w_dir / f"shard_{si:02d}.csv"
        if not scsv.is_file():
            raise FileNotFoundError(f"Missing pulled shard CSV: {scsv}")
        smap = load_csv_map(scsv)
        if set(smap.keys()) != set(w["puzzle_ids"]):
            raise ValueError(f"Shard {si:02d} IDs mismatch ({len(smap)} vs {len(w['puzzle_ids'])})")
        for pid, prog in smap.items():
            if pid in shard_rows:
                raise ValueError(f"Duplicate puzzle ID across shards: {pid}")
            shard_rows[pid] = prog

        rcsv = w_dir / f"shard_{si:02d}_raw.csv"
        rmap = load_csv_map(rcsv) if rcsv.is_file() else smap
        for pid in w["puzzle_ids"]:
            raw_rows[pid] = rmap.get(pid, smap[pid])

        stats_p = w_dir / f"shard_{si:02d}_stats.json"
        st = json.loads(stats_p.read_text(encoding="utf-8")) if stats_p.is_file() else {}
        tws_p = w_dir / f"shard_{si:02d}_triwalk_summary.json"
        tws = json.loads(tws_p.read_text(encoding="utf-8")) if tws_p.is_file() else (st.get("triwalk_summary") or {})
        if tws:
            telemetry_shards_present += 1
            for k in TELEMETRY_INT_KEYS:
                telemetry_totals[k] += int(tws.get(k, 0))
            telemetry_wall_sum += float(tws.get("wall_sec", 0.0))

        shard_summaries.append({
            "shard": si,
            "seed": st.get("seed", 5027 + si),
            "init": st.get("init_total_ops"),
            "best": st.get("best_total_ops"),
            "delta": st.get("delta_ops"),
            "improved": st.get("improved_puzzles"),
            "fallback": st.get("fallback_puzzles"),
            "elapsed_sec": st.get("elapsed_sec"),
            "triwalk_rc": st.get("triwalk_rc"),
            "peak_48_count": tws.get("peak_48_count") if tws else None,
            "hub_insert_improves": tws.get("hub_insert_improves") if tws else None,
            "memetic_improves": tws.get("memetic_improves") if tws else None,
            "memetic_won": tws.get("memetic_won") if tws else None,
            "peak48_decomp_accepts": tws.get("peak48_decomp_accepts") if tws else None,
            "backbone_rrk_improves": tws.get("backbone_rrk_improves") if tws else None,
            "cross_merge_improves": tws.get("cross_merge_improves") if tws else None,
            "ils_improves": tws.get("ils_improves") if tws else None,
            "rrk_improves": tws.get("rrk_improves") if tws else None,
            "peak_shed_drops": tws.get("peak_shed_drops") if tws else None,
        })

    assert set(shard_rows.keys()) == set(scored_ids), f"Merged count={len(shard_rows)}"

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with OUT_RAW_CSV.open("w", encoding="utf-8", newline="") as f_raw:
        wr_raw = csv.writer(f_raw, lineterminator="\n")
        wr_raw.writerow(["id", "program"])
        for pid in scored_ids:
            wr_raw.writerow([pid, raw_rows[pid]])

    init_total = 0
    merged_total = 0
    improved_len = 0
    tied_len_lower_peak = 0
    tied_len_kept_warm = 0
    regressed_blocked = 0
    invalid_blocked = 0
    warm_pk48 = 0
    merged_pk48 = 0

    by_family = defaultdict(new_group_bucket)
    by_ceiling = defaultdict(new_group_bucket)
    drops = []

    with OUT_BEST_CSV.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["id", "program"])
        for pid in scored_ids:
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

            is_imp_len = False
            is_tied_lp = False
            if not c_vr.valid:
                chosen = w_prog
                chosen_vr = w_vr
                invalid_blocked += 1
            elif c_vr.length < w_vr.length:
                chosen = c_prog
                chosen_vr = c_vr
                improved_len += 1
                is_imp_len = True
                drops.append({
                    "id": pid,
                    "family": meta[pid]["predicted_family"],
                    "ceiling_band": meta[pid]["ceiling_band"],
                    "targets": len(set(p.targets)),
                    "before_ops": w_vr.length,
                    "after_ops": c_vr.length,
                    "delta_ops": c_vr.length - w_vr.length,
                    "before_peak": w_vr.peak_live_regs,
                    "after_peak": c_vr.peak_live_regs,
                })
            elif c_vr.length == w_vr.length:
                if c_vr.peak_live_regs < w_vr.peak_live_regs:
                    chosen = c_prog
                    chosen_vr = c_vr
                    tied_len_lower_peak += 1
                    is_tied_lp = True
                else:
                    chosen = w_prog
                    chosen_vr = w_vr
                    tied_len_kept_warm += 1
            else:
                chosen = w_prog
                chosen_vr = w_vr
                regressed_blocked += 1

            merged_total += chosen_vr.length
            if chosen_vr.peak_live_at_cap:
                merged_pk48 += 1

            fam = meta[pid]["predicted_family"]
            cband = meta[pid]["ceiling_band"]
            nt = len(set(p.targets))
            for grp in (by_family[fam], by_ceiling[cband]):
                grp["puzzles"] += 1
                grp["targets"] += nt
                grp["before_ops"] += w_vr.length
                grp["after_ops"] += chosen_vr.length
                if is_imp_len:
                    grp["improved_len"] += 1
                if is_tied_lp:
                    grp["tied_lower_peak"] += 1
                if w_vr.peak_live_at_cap:
                    grp["before_pk48"] += 1
                if chosen_vr.peak_live_at_cap:
                    grp["after_pk48"] += 1

            w.writerow([pid, chosen])

    drops.sort(key=lambda d: (d["delta_ops"], -d["before_ops"], d["id"]))

    summary = {
        "out_best_csv": str(OUT_BEST_CSV),
        "out_raw_csv": str(OUT_RAW_CSV),
        "puzzles": len(scored_ids),
        "init_total_ops": init_total,
        "merged_total_ops": merged_total,
        "delta_ops": merged_total - init_total,
        "improved_len_puzzles": improved_len,
        "tied_len_lower_peak_puzzles": tied_len_lower_peak,
        "tied_len_kept_warm_puzzles": tied_len_kept_warm,
        "regressed_blocked": regressed_blocked,
        "invalid_blocked": invalid_blocked,
        "warm_pk48": warm_pk48,
        "merged_pk48": merged_pk48,
        "pk48_delta": merged_pk48 - warm_pk48,
        "by_family": finalize_group_dict(by_family),
        "by_ceiling_band": finalize_group_dict(by_ceiling),
        "telemetry_shards_present": telemetry_shards_present,
        "telemetry_wall_sum_sec": round(telemetry_wall_sum, 2),
        "telemetry_totals": telemetry_totals,
        "top_15_drops": drops[:15],
        "shards": shard_summaries,
    }
    SUMMARY_JSON.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
