#!/usr/bin/env python3
"""Monotone-merge TASK-67 outputs across all 5 Kaggle CPU shards against init_140801.csv.

Writes:
  - runs/kaggle_tw8_sm510/tw8_sm510_best.csv (510 verified shared+mult rows, 0 regressions)
  - runs/kaggle_tw8_sm510/tw8_sm510_raw.csv (510 raw shard rows)
  - runs/kaggle_tw8_sm510/finalize_summary.json (complete per-family, bit-band, ceiling-band,
    and per-family Move 11/14/15/16/17A/17B/17B-rev/17C/17D/18 telemetry)
"""

from __future__ import annotations

import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

csv.field_size_limit(16 * 1024 * 1024)

REPO = Path("/home/cataluna84/Documents/Workspace/santa_2026_kaggle")
sys.path.insert(0, str(REPO))

from kaggle_ops.common import get_quota_summary
from src.verifier import load_puzzles, verify_program

RUN_DIR = REPO / "runs/kaggle_tw8_sm510"
MANIFEST_PATH = RUN_DIR / "batch_manifest.json"
META_PATH = RUN_DIR / "sm510_meta.json"
INIT_CSV = RUN_DIR / "init_140801.csv"
OUT_BEST_CSV = RUN_DIR / "tw8_sm510_best.csv"
OUT_RAW_CSV = RUN_DIR / "tw8_sm510_raw.csv"
SUMMARY_JSON = RUN_DIR / "finalize_summary.json"

TELEMETRY_KEYS = (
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
    "exact_d2_tries",
    "exact_d2_hits_17a",
    "exact_d2_hits_17b",
    "exact_d2_hits_17b_rev",
    "exact_d2_hits_17c",
    "exact_d2_hits_17d",
    "exact_d2_accepts",
    "exact_d2_improves",
    "exact_d2_accepts_17b_rev",
    "exact_d2_improves_17b_rev",
    "exact_d2_accepts_17d",
    "exact_d2_improves_17d",
    "move18_tries",
    "move18_cf_pairs",
    "move18_hits",
    "move18_accepts",
    "move18_improves",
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
    meta_list = json.loads(META_PATH.read_text(encoding="utf-8"))
    meta_by_id = {x["id"]: x for x in meta_list}
    target_ids = sorted(meta_by_id.keys())
    assert len(target_ids) == 510

    puzzles = load_puzzles(REPO / "data/puzzles.csv")
    init_map = load_csv(INIT_CSV)
    assert len(init_map) == 1000

    shard_best_map: Dict[str, str] = {}
    shard_raw_map: Dict[str, str] = {}
    shard_stats_list: List[dict] = []

    tel_total = {k: 0 for k in TELEMETRY_KEYS}
    tel_by_family = {
        "shared": {k: 0 for k in TELEMETRY_KEYS},
        "multiplicative": {k: 0 for k in TELEMETRY_KEYS},
    }
    mps_num = defaultdict(float)
    mps_den = defaultdict(int)
    wall_by_fam = defaultdict(float)

    for w in manifest["workers"]:
        si = int(w["shard_index"])
        sdir = Path(w["pulled_dir"])
        bf = find_file(sdir, f"shard_{si:02d}_tw8_best.csv") or find_file(sdir, "shard_tw8_best.csv")
        rf = find_file(sdir, f"shard_{si:02d}_tw8_raw.csv")
        st_f = find_file(sdir, f"shard_{si:02d}_stats.json")
        if not bf or not st_f:
            raise FileNotFoundError(f"Missing outputs in {sdir}: best={bf} stats={st_f}")

        bmap = load_csv(bf)
        assert set(bmap.keys()) == set(w["puzzle_ids"]), f"Shard {si:02d} ID mismatch"
        for k, v in bmap.items():
            assert k not in shard_best_map, f"Duplicate puzzle {k}"
            shard_best_map[k] = v

        rmap = load_csv(rf) if rf else bmap
        for k in w["puzzle_ids"]:
            shard_raw_map[k] = rmap.get(k, bmap[k])

        ss = json.loads(st_f.read_text(encoding="utf-8"))
        fsums = ss.get("family_summaries", {})
        for fam in ("shared", "multiplicative"):
            fsum = fsums.get(fam)
            if not fsum:
                fsum_f = find_file(sdir, f"shard_{si:02d}_{fam}_summary.json")
                if fsum_f:
                    fsum = json.loads(fsum_f.read_text(encoding="utf-8"))
            if fsum:
                np_f = int(fsum.get("puzzles", 0))
                mps_num[fam] += float(fsum.get("moves_per_sec_per_thread", 0.0)) * np_f
                mps_den[fam] += np_f
                mps_num["all"] += float(fsum.get("moves_per_sec_per_thread", 0.0)) * np_f
                mps_den["all"] += np_f
                wall_by_fam[fam] += float(fsum.get("wall_sec", 0.0))
                for k in TELEMETRY_KEYS:
                    val = int(fsum.get(k, 0))
                    tel_total[k] += val
                    tel_by_family[fam][k] += val

        shard_stats_list.append({
            "shard_index": si,
            "kernel_ref": w["kernel_ref"],
            "is_private": w["is_private"],
            "enable_gpu": w["enable_gpu"],
            "puzzle_count": ss["puzzle_count"],
            "build_sec": ss["triwalk_v8_build_sec"],
            "init_total_ops": ss["init_total_ops"],
            "best_total_ops": ss["best_total_ops"],
            "delta_ops": ss["delta_ops"],
            "improved_puzzles": ss["improved_puzzles"],
            "lower_peak_ties": ss["lower_peak_ties"],
            "fallback_puzzles": ss["fallback_puzzles"],
            "rc_all": ss["rc_all"],
            "total_elapsed_sec": ss["total_elapsed_sec"],
            "shared_delta": (fsums.get("shared") or {}).get("delta_ops"),
            "mult_delta": (fsums.get("multiplicative") or {}).get("delta_ops"),
            "shared_mps": (fsums.get("shared") or {}).get("moves_per_sec_per_thread"),
            "mult_mps": (fsums.get("multiplicative") or {}).get("moves_per_sec_per_thread"),
        })

    assert set(shard_best_map.keys()) == set(target_ids)

    with OUT_RAW_CSV.open("w", encoding="utf-8", newline="") as f_raw:
        wr = csv.writer(f_raw, lineterminator="\n")
        wr.writerow(["id", "program"])
        for pid in target_ids:
            wr.writerow([pid, shard_raw_map[pid]])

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
        for pid in target_ids:
            pz = puzzles[pid]
            m = meta_by_id[pid]
            w_prog = init_map[pid]
            c_prog = shard_best_map[pid]
            w_vr = verify_program(pz, w_prog, program_json=w_prog, compute_diagnostics=True)
            if not w_vr.valid:
                raise RuntimeError(f"Warmstart invalid on {pid}: {w_vr.error}")
            c_vr = verify_program(pz, c_prog, program_json=c_prog, compute_diagnostics=True)

            init_total += w_vr.length
            if w_vr.peak_live_at_cap:
                warm_pk48 += 1

            bits = float(m["log2_bits"])
            bb = bit_band(bits)
            fam = m["family"]
            cband = m["ceiling_band"]
            nt = int(m["n_targets"])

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
        "puzzles": len(target_ids),
        "init_1000_ops": int(manifest["init_1000_ops"]),
        "init_total_ops": init_total,
        "merged_total_ops": merged_total,
        "delta_ops": merged_total - init_total,
        "projected_store_head_ops": int(manifest["init_1000_ops"]) + (merged_total - init_total),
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
        "weighted_mps_per_thread": {
            k: round(mps_num[k] / max(1, mps_den[k]), 2) for k in ("all", "shared", "multiplicative")
        },
        "wall_sec_sum_by_family": {k: round(v, 2) for k, v in wall_by_fam.items()},
        "telemetry_totals": tel_total,
        "telemetry_by_family": tel_by_family,
        "top_30_drops": drops[:30],
        "shards": shard_stats_list,
        "quota_after": get_quota_summary(),
    }
    SUMMARY_JSON.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "top_30_drops"}, indent=2))
    print("\nTop 25 drops:")
    for d in drops[:25]:
        print(
            f"  {d['id']} ({d['family']}, {d['bits']}b, {d['ceiling_band']}): "
            f"{d['before_ops']} -> {d['after_ops']} ({d['delta_ops']:+d}, pk {d['before_peak']}->{d['after_peak']})"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
