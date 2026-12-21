#!/usr/bin/env python3
"""Monotone-merge TASK-109 outputs across all 3 private Kaggle CPU shards against init_139077.csv.

Writes:
  - runs/kaggle_v9_t106_decomp150/v9_t106_decomp150_best.csv (150 verified rows, 0 regressions)
  - runs/kaggle_v9_t106_decomp150/v9_t106_decomp150_raw.csv (150 raw shard rows)
  - runs/kaggle_v9_t106_decomp150/finalize_summary.json (per-tier / per-origin-membership
    [Tier 1 23p incl. 8 pk48-freed vs Tier 2 127p split by Stage-C rewired vs Stage-B-only AND
    Stage-C peak-improved vs Stage-B-peak-only] / per-t106-peak-drop-band / per-family /
    per-bit-band / per-ceiling / move telemetry, shard stats, all drops & lower-peak ties,
    live store diff).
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

RUN_DIR = REPO / "runs/kaggle_v9_t106_decomp150"
MANIFEST_PATH = RUN_DIR / "batch_manifest.json"
META_PATH = RUN_DIR / "cohort150_meta.json"
INIT_CSV = RUN_DIR / "init_139077.csv"
STORE_BEST_DIR = REPO / "store/best"
OUT_BEST_CSV = RUN_DIR / "v9_t106_decomp150_best.csv"
OUT_RAW_CSV = RUN_DIR / "v9_t106_decomp150_raw.csv"
SUMMARY_JSON = RUN_DIR / "finalize_summary.json"

PASS_ORDER = ("pass_sm_le45", "pass_ge46_indmix")

TELEMETRY_KEYS = (
    "total_moves",
    "memetic_offspring",
    "memetic_accepts",
    "memetic_improves",
    "memetic_won",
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
    "exact_d2_hits_17e",
    "exact_d2_accepts_17e",
    "exact_d2_improves_17e",
    "exact_d2_hits_17f",
    "exact_d2_accepts_17f",
    "exact_d2_improves_17f",
    "soft_cap_rescue_tries",
    "soft_cap_rescued_sched",
    "soft_cap_rescued_remat",
    "peak48_decomp_accepts",
    "move18_tries",
    "move18_accepts",
    "move18_improves",
    "hub_insert_tries",
    "hub_insert_accepts",
    "hub_insert_improves",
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


def load_store_readonly(pids: List[str]) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for pid in pids:
        p = STORE_BEST_DIR / f"{pid}.json"
        if p.is_file():
            obj = json.loads(p.read_text(encoding="utf-8"))
            prog = obj.get("program")
            if isinstance(prog, list):
                out[pid] = json.dumps(prog, separators=(",", ":"))
    return out


def find_file(root: Path, name: str) -> Path | None:
    direct = root / name
    if direct.is_file():
        return direct
    for p in root.rglob(name):
        if p.is_file():
            return p
    return None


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
        p = max(1, v["puzzles"])
        delta = v["after_ops"] - v["before_ops"]
        out[k] = {
            **v,
            "delta_ops": delta,
            "delta_ops_per_puzzle": round(delta / p, 4),
            "improve_rate_pct": round(100.0 * v["improved_len"] / p, 2),
            "evolved_rate_pct": round(100.0 * (v["improved_len"] + v["tied_lower_peak"]) / p, 2),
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
    expected_n = int(manifest["cohort_size"])
    assert len(target_ids) == expected_n, f"Expected {expected_n} target_ids, got {len(target_ids)}"

    puzzles = load_puzzles(REPO / "data/puzzles.csv")
    init_map = load_csv(INIT_CSV)
    assert len(init_map) == 1000
    live_store = load_store_readonly(target_ids)

    shard_best_map: Dict[str, str] = {}
    shard_raw_map: Dict[str, str] = {}
    shard_stats_list: List[dict] = []

    tel_total = {k: 0 for k in TELEMETRY_KEYS}
    tel_by_pass = {pk: {k: 0 for k in TELEMETRY_KEYS} for pk in PASS_ORDER}
    mps_num = defaultdict(float)
    mps_den = defaultdict(int)

    for w in manifest["workers"]:
        si = int(w["shard_index"])
        sdir = Path(w["pulled_dir"])
        bf = find_file(sdir, f"shard_{si:02d}_v9_best.csv")
        rf = find_file(sdir, f"shard_{si:02d}_v9_raw.csv")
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
        pass_sums = ss.get("pass_summaries", {})
        for pk, psum in pass_sums.items():
            if not psum:
                continue
            np_b = int(psum.get("puzzles", 0))
            mps_num[pk] += float(psum.get("moves_per_sec_per_thread", 0.0)) * np_b
            mps_den[pk] += np_b
            mps_num["all"] += float(psum.get("moves_per_sec_per_thread", 0.0)) * np_b
            mps_den["all"] += np_b
            for k in TELEMETRY_KEYS:
                tel_total[k] += int(psum.get(k, 0))
                tel_by_pass[pk][k] += int(psum.get(k, 0))

        shard_stats_list.append({
            "shard_index": si,
            "kernel_ref": w["kernel_ref"],
            "version_number": w.get("version_number"),
            "is_private": w["is_private"],
            "enable_gpu": w["enable_gpu"],
            "enable_tpu": w["enable_tpu"],
            "enable_internet": w["enable_internet"],
            "puzzle_count": ss["puzzle_count"],
            "build_sec": ss["triwalk_v9_build_sec"],
            "init_total_ops": ss["init_total_ops"],
            "best_total_ops": ss["best_total_ops"],
            "delta_ops": ss["delta_ops"],
            "improved_puzzles": ss["improved_puzzles"],
            "lower_peak_ties": ss["lower_peak_ties"],
            "fallback_puzzles": ss["fallback_puzzles"],
            "regressed_blocked": ss["regressed_blocked"],
            "invalid_blocked": ss["invalid_blocked"],
            "init_pk48": ss["init_pk48"],
            "best_pk48": ss["best_pk48"],
            "rc_all": ss["rc_all"],
            "total_elapsed_sec": ss["total_elapsed_sec"],
            "pass_timing": ss.get("pass_timing", {}),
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
    live_store_ops = 0
    live_store_net_delta = 0
    live_store_improved = 0
    live_store_regressed = 0

    by_tier = defaultdict(new_bucket)
    by_primary_origin = defaultdict(new_bucket)
    by_origin_membership = defaultdict(new_bucket)
    by_t106_peak_drop = defaultdict(new_bucket)
    by_pass = defaultdict(new_bucket)
    by_stratum = defaultdict(new_bucket)
    by_family = defaultdict(new_bucket)
    by_tier_fam = defaultdict(new_bucket)
    by_bit_band = defaultdict(new_bucket)
    by_ceiling = defaultdict(new_bucket)
    drops = []
    lower_peak_list = []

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

            tier = m["tier"]
            porig = m["primary_origin"]
            origins_all = m["origins_all"]
            drop_band = m["t106_peak_drop_band"]
            pass_key = m["pass_key"]
            stratum = m["stratum"]
            fam = m["family"]
            bb = m["bit_band"]
            cb = m["ceiling_band"]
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
                    "tier": tier,
                    "primary_origin": porig,
                    "origins_all": origins_all,
                    "prior_tags": m.get("prior_tags", []),
                    "in_t106_pk48_freed": m["in_t106_pk48_freed"],
                    "stage_c_rewired": m["stage_c_rewired"],
                    "stage_c_peak_imp": m["stage_c_peak_imp"],
                    "t106_init_peak": m["t106_init_peak"],
                    "t106_pure_topo_peak": m["t106_pure_topo_peak"],
                    "t106_final_peak": m["t106_final_peak"],
                    "t106_peak_drop": m["t106_peak_drop"],
                    "t106_delta_ops": m["t106_delta_ops"],
                    "pass_key": pass_key,
                    "stratum": stratum,
                    "family": fam,
                    "bits": int(m["bits"]),
                    "bit_band": bb,
                    "ceiling_band": cb,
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
                    lower_peak_list.append({
                        "id": pid,
                        "tier": tier,
                        "primary_origin": porig,
                        "origins_all": origins_all,
                        "prior_tags": m.get("prior_tags", []),
                        "in_t106_pk48_freed": m["in_t106_pk48_freed"],
                        "stage_c_rewired": m["stage_c_rewired"],
                        "stage_c_peak_imp": m["stage_c_peak_imp"],
                        "pass_key": pass_key,
                        "stratum": stratum,
                        "family": fam,
                        "bits": int(m["bits"]),
                        "ops": c_vr.length,
                        "before_peak": w_vr.peak_live_regs,
                        "after_peak": c_vr.peak_live_regs,
                    })
                else:
                    chosen, chosen_vr = w_prog, w_vr
                    tied_kept_warm += 1
            else:
                chosen, chosen_vr = w_prog, w_vr
                regressed_blocked += 1

            merged_total += chosen_vr.length
            if chosen_vr.peak_live_at_cap:
                merged_pk48 += 1

            if pid in live_store:
                ls_len = len(json.loads(live_store[pid]))
                live_store_ops += ls_len
                if chosen_vr.length < ls_len:
                    live_store_net_delta += chosen_vr.length - ls_len
                    live_store_improved += 1
                elif chosen_vr.length > ls_len:
                    live_store_regressed += 1

            buckets_to_update = [
                by_tier[tier],
                by_primary_origin[porig],
                by_t106_peak_drop[drop_band],
                by_pass[pass_key],
                by_stratum[stratum],
                by_family[fam],
                by_tier_fam[f"{tier}:{fam}"],
                by_bit_band[bb],
                by_ceiling[cb],
            ]
            for o in origins_all:
                buckets_to_update.append(by_origin_membership[o])

            for grp in buckets_to_update:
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
        "live_store_comparison": {
            "live_store_cohort_ops": live_store_ops,
            "live_store_net_merge_delta": live_store_net_delta,
            "live_store_improved_puzzles": live_store_improved,
            "live_store_regressed_puzzles": live_store_regressed,
        },
        "by_tier": finalize_buckets(by_tier),
        "by_primary_origin": finalize_buckets(by_primary_origin),
        "by_origin_membership": finalize_buckets(by_origin_membership),
        "by_t106_peak_drop": finalize_buckets(by_t106_peak_drop),
        "by_pass": finalize_buckets(by_pass),
        "by_stratum": finalize_buckets(by_stratum),
        "by_family": finalize_buckets(by_family),
        "by_tier_and_family": finalize_buckets(by_tier_fam),
        "by_bit_band": finalize_buckets(by_bit_band),
        "by_ceiling_band": finalize_buckets(by_ceiling),
        "weighted_mps_per_thread": {
            k: round(mps_num[k] / max(1, mps_den[k]), 2)
            for k in ("all", *PASS_ORDER)
            if mps_den[k] > 0
        },
        "telemetry_totals": tel_total,
        "telemetry_by_pass": tel_by_pass,
        "all_drops": drops,
        "lower_peak_ties": lower_peak_list,
        "shards": shard_stats_list,
        "quota_after": get_quota_summary(),
    }
    SUMMARY_JSON.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                k: v
                for k, v in summary.items()
                if k not in ("all_drops", "lower_peak_ties", "telemetry_by_pass")
            },
            indent=2,
        )
    )
    print(f"\nAll drops ({len(drops)} total):")
    for d in drops:
        print(
            f"  {d['id']} ({d['primary_origin']}, {d['family']}, {d['bits']}b): "
            f"{d['before_ops']} -> {d['after_ops']} ({d['delta_ops']:+d}, pk {d['before_peak']}->{d['after_peak']}) "
            f"tags={d['prior_tags']}"
        )
    print(f"\nLower-peak ties ({len(lower_peak_list)} total):")
    for lp in lower_peak_list:
        print(
            f"  {lp['id']} ({lp['primary_origin']}, {lp['family']}, {lp['bits']}b): "
            f"ops={lp['ops']}, pk {lp['before_peak']}->{lp['after_peak']} ({lp['after_peak']-lp['before_peak']:+d}) "
            f"tags={lp['prior_tags']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
