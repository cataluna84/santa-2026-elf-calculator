#!/usr/bin/env python3
"""Monotone-merge all 4 pulled Kaggle CPU Triwalk v6 + CP-SAT ind+mix 397 shards against init_141576.csv
with strict single-threaded verification and (length, peak_live_regs) tie-breaking.
Produces tw6_cpsat_indmix397_best.csv, stage intermediate CSVs, and full attribution/telemetry JSON."""

from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

WORKSPACE_ROOT = Path("/home/cataluna84/Documents/Workspace/santa_2026_kaggle")
sys.path.insert(0, str(WORKSPACE_ROOT))

from kaggle_ops.common import get_quota_summary
from src.verifier import load_puzzles, verify_program

csv.field_size_limit(16 * 1024 * 1024)

RUN_DIR = WORKSPACE_ROOT / "runs/kaggle_tw6_cpsat_indmix397"
MANIFEST_PATH = RUN_DIR / "batch_manifest.json"
INIT_CSV = RUN_DIR / "init_141576.csv"
META_PATH = WORKSPACE_ROOT / "benchmarks/scored_metadata.json"
OUT_BEST_CSV = RUN_DIR / "tw6_cpsat_indmix397_best.csv"
OUT_S1_CSV = RUN_DIR / "tw6_cpsat_indmix397_s1_only.csv"
OUT_CPSAT_CSV = RUN_DIR / "tw6_cpsat_indmix397_cpsat_only.csv"
SUMMARY_JSON = RUN_DIR / "indmix397_merge_summary.json"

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


def bit_band(mb: int) -> str:
    if mb < 40:
        return "<40b"
    if mb < 45:
        return "40-44b"
    if mb < 50:
        return "45-49b"
    if mb <= 55:
        return "50-55b"
    return ">=56b"


def new_bucket() -> dict:
    return {
        "puzzles": 0,
        "targets": 0,
        "init_ops": 0,
        "s1_ops": 0,
        "cpsat_ops": 0,
        "final_ops": 0,
        "s1_improved": 0,
        "cpsat_improved": 0,
        "s3_improved": 0,
        "total_improved": 0,
        "tied_lower_peak": 0,
        "init_pk48": 0,
        "s1_pk48": 0,
        "cpsat_pk48": 0,
        "final_pk48": 0,
    }


def finalize_buckets(d: dict) -> dict:
    out = {}
    for k, v in sorted(d.items()):
        t = max(1, v["targets"])
        out[k] = {
            **v,
            "s1_delta": v["s1_ops"] - v["init_ops"],
            "cpsat_delta": v["cpsat_ops"] - v["s1_ops"],
            "s3_delta": v["final_ops"] - v["cpsat_ops"],
            "total_delta": v["final_ops"] - v["init_ops"],
            "pk48_delta": v["final_pk48"] - v["init_pk48"],
            "init_ops_per_t": round(v["init_ops"] / t, 4),
            "final_ops_per_t": round(v["final_ops"] / t, 4),
        }
    return out


def choose_better(cur_prog: str, cur_vr, cand_prog: str | None, cand_vr):
    if cand_prog is None or cand_vr is None or not cand_vr.valid:
        return cur_prog, cur_vr, False, False
    if cand_vr.length < cur_vr.length:
        return cand_prog, cand_vr, True, False
    if cand_vr.length == cur_vr.length and cand_vr.peak_live_regs < cur_vr.peak_live_regs:
        return cand_prog, cand_vr, False, True
    return cur_prog, cur_vr, False, False


def main() -> int:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    out_root = Path(manifest["output_dir"])
    warm_map = load_csv_map(INIT_CSV)
    meta = json.loads(META_PATH.read_text(encoding="utf-8"))["puzzles"]
    puzzles = load_puzzles(WORKSPACE_ROOT / "data/puzzles.csv")
    quota_after = get_quota_summary()

    rs_s0_ids = set(load_csv_map(WORKSPACE_ROOT / "runs/kaggle_rolling_synth_337/shard_00/shard_cold.csv").keys())

    s1_raw_map: dict[str, str] = {}
    cpsat_raw_map: dict[str, str] = {}
    s3_raw_map: dict[str, str] = {}
    stratum_by_id: dict[str, str] = {}
    shard_by_id: dict[str, int] = {}

    telemetry_by_stage = {
        "s1_le55": {k: 0 for k in TELEMETRY_INT_KEYS},
        "s1_ge56": {k: 0 for k in TELEMETRY_INT_KEYS},
        "s3_le55": {k: 0 for k in TELEMETRY_INT_KEYS},
        "s3_ge56": {k: 0 for k in TELEMETRY_INT_KEYS},
        "all": {k: 0 for k in TELEMETRY_INT_KEYS},
    }
    mps_le55 = []
    mps_ge56 = []
    shard_summaries = []
    all_target_ids: list[str] = []

    for w in manifest["workers"]:
        si = int(w["shard_index"])
        s_dir = out_root / f"shard_{si:02d}"
        s1_csv = s_dir / "shard_tw6_s1.csv"
        c_csv = s_dir / "shard_cpsat.csv"
        s3_csv = s_dir / "shard_tw6_s3.csv"
        for pth in (s1_csv, c_csv, s3_csv):
            if not pth.is_file():
                raise FileNotFoundError(f"Missing pulled CSV: {pth}")

        m1 = load_csv_map(s1_csv)
        mc = load_csv_map(c_csv)
        m3 = load_csv_map(s3_csv)
        expected = set(w["puzzle_ids"])
        for tag, mp in (("s1", m1), ("cpsat", mc), ("s3", m3)):
            if set(mp.keys()) != expected:
                raise ValueError(f"Shard {si:02d} {tag} IDs mismatch ({len(mp)} vs {len(expected)})")

        for pid in w["puzzle_ids"]:
            if pid in s1_raw_map:
                raise ValueError(f"Duplicate puzzle ID across shards: {pid}")
            s1_raw_map[pid] = m1[pid]
            cpsat_raw_map[pid] = mc[pid]
            s3_raw_map[pid] = m3[pid]
            stratum_by_id[pid] = w["puzzle_strata"][pid]
            shard_by_id[pid] = si
            all_target_ids.append(pid)

        stats_p = s_dir / f"shard_{si:02d}_stats.json"
        st = json.loads(stats_p.read_text(encoding="utf-8")) if stats_p.is_file() else {}
        for stg_key, sum_key in (
            ("s1_le55", "s1a_summary"),
            ("s1_ge56", "s1b_summary"),
            ("s3_le55", "s3a_summary"),
            ("s3_ge56", "s3b_summary"),
        ):
            tws = st.get(sum_key)
            if isinstance(tws, dict):
                for k in TELEMETRY_INT_KEYS:
                    v = int(tws.get(k, 0))
                    telemetry_by_stage[stg_key][k] += v
                    telemetry_by_stage["all"][k] += v
                if stg_key == "s1_le55" and tws.get("moves_per_sec_per_thread") is not None:
                    mps_le55.append(float(tws["moves_per_sec_per_thread"]))
                if stg_key == "s1_ge56" and tws.get("moves_per_sec_per_thread") is not None:
                    mps_ge56.append(float(tws["moves_per_sec_per_thread"]))

        s1a_s = st.get("s1a_summary") or {}
        s1b_s = st.get("s1b_summary") or {}
        shard_summaries.append({
            "shard": si,
            "seed_s1": st.get("seed_s1"),
            "seed_s3": st.get("seed_s3"),
            "puzzles": len(w["puzzle_ids"]),
            "le55": w["le55_count"],
            "ge56": w["ge56_count"],
            "init_ops": st.get("init_total_ops"),
            "init_pk48": st.get("init_pk48"),
            "s1_ops": st.get("s1_total_ops"),
            "s1_delta": st.get("s1_delta_ops"),
            "cpsat_ops": st.get("cpsat_total_ops"),
            "cpsat_delta": st.get("cpsat_delta_vs_s1"),
            "cpsat_lower_peak": st.get("cpsat_lower_peak_vs_s1"),
            "cpsat_eq_distinct": st.get("cpsat_eq_distinct_vs_s1"),
            "s3_targets": st.get("s3_target_count"),
            "s3_ops": st.get("s3_total_ops"),
            "s3_delta": st.get("s3_delta_vs_cpsat"),
            "s3_pk48": st.get("s3_pk48"),
            "total_delta": st.get("total_delta_ops"),
            "total_improved": st.get("total_improved_vs_init"),
            "elapsed_sec": st.get("total_elapsed_sec"),
            "s1_le55_mps": s1a_s.get("moves_per_sec_per_thread"),
            "s1_ge56_mps": s1b_s.get("moves_per_sec_per_thread"),
        })

    all_target_ids = sorted(all_target_ids)
    assert len(all_target_ids) == 397, f"Expected 397 target IDs, got {len(all_target_ids)}"

    by_stratum = defaultdict(new_bucket)
    by_family = defaultdict(new_bucket)
    by_bit_band = defaultdict(new_bucket)
    by_ceiling = defaultdict(new_bucket)
    by_rs_s0 = defaultdict(new_bucket)
    drops = []

    tot_init = tot_s1 = tot_cpsat = tot_final = 0
    imp_s1 = imp_cpsat = imp_s3 = imp_total = tied_lower_peak = 0
    invalid_blocked = 0
    pk48_init = pk48_s1 = pk48_cpsat = pk48_final = 0

    best_rows = []
    s1_rows = []
    cpsat_rows = []

    for pid in all_target_ids:
        p = puzzles[pid]
        w_prog = warm_map[pid]
        w_vr = verify_program(p, w_prog, program_json=w_prog, compute_diagnostics=True)
        if not w_vr.valid:
            raise RuntimeError(f"Warmstart invalid on {pid}: {w_vr.error}")

        p1 = s1_raw_map[pid]
        vr1 = verify_program(p, p1, program_json=p1, compute_diagnostics=True)
        if not vr1.valid:
            invalid_blocked += 1

        pc = cpsat_raw_map[pid]
        vrc = verify_program(p, pc, program_json=pc, compute_diagnostics=True)
        if not vrc.valid:
            invalid_blocked += 1

        p3 = s3_raw_map[pid]
        vr3 = verify_program(p, p3, program_json=p3, compute_diagnostics=True)
        if not vr3.valid:
            invalid_blocked += 1

        m1_prog, m1_vr, s1_win, _ = choose_better(w_prog, w_vr, p1, vr1)
        mc_prog, mc_vr, cp_win, _ = choose_better(m1_prog, m1_vr, pc, vrc)
        m3_prog, m3_vr, s3_win, _ = choose_better(mc_prog, mc_vr, p3, vr3)

        s1_rows.append((pid, m1_prog))
        cpsat_rows.append((pid, mc_prog))
        best_rows.append((pid, m3_prog))

        tot_init += w_vr.length
        tot_s1 += m1_vr.length
        tot_cpsat += mc_vr.length
        tot_final += m3_vr.length

        if w_vr.peak_live_at_cap:
            pk48_init += 1
        if m1_vr.peak_live_at_cap:
            pk48_s1 += 1
        if mc_vr.peak_live_at_cap:
            pk48_cpsat += 1
        if m3_vr.peak_live_at_cap:
            pk48_final += 1

        is_tot_imp = m3_vr.length < w_vr.length
        is_tlp = (m3_vr.length == w_vr.length and m3_vr.peak_live_regs < w_vr.peak_live_regs)
        if s1_win:
            imp_s1 += 1
        if cp_win:
            imp_cpsat += 1
        if s3_win:
            imp_s3 += 1
        if is_tot_imp:
            imp_total += 1
        if is_tlp:
            tied_lower_peak += 1

        fam = meta[pid]["predicted_family"]
        st_k = stratum_by_id[pid]
        mb = max(p.targets).bit_length()
        bb = bit_band(mb)
        cband = meta[pid]["ceiling_band"]
        nt = len(set(p.targets))
        rs_tag = "rs_s0_reseeded_169" if pid in rs_s0_ids else ("other_le55_168" if mb <= 55 else "ind_ge56_60")

        for grp in (
            by_stratum[st_k],
            by_family[fam],
            by_bit_band[bb],
            by_ceiling[cband],
            by_rs_s0[rs_tag],
        ):
            grp["puzzles"] += 1
            grp["targets"] += nt
            grp["init_ops"] += w_vr.length
            grp["s1_ops"] += m1_vr.length
            grp["cpsat_ops"] += mc_vr.length
            grp["final_ops"] += m3_vr.length
            if s1_win:
                grp["s1_improved"] += 1
            if cp_win:
                grp["cpsat_improved"] += 1
            if s3_win:
                grp["s3_improved"] += 1
            if is_tot_imp:
                grp["total_improved"] += 1
            if is_tlp:
                grp["tied_lower_peak"] += 1
            if w_vr.peak_live_at_cap:
                grp["init_pk48"] += 1
            if m1_vr.peak_live_at_cap:
                grp["s1_pk48"] += 1
            if mc_vr.peak_live_at_cap:
                grp["cpsat_pk48"] += 1
            if m3_vr.peak_live_at_cap:
                grp["final_pk48"] += 1

        if is_tot_imp:
            drops.append({
                "id": pid,
                "stratum": st_k,
                "family": fam,
                "shard": shard_by_id[pid],
                "rs_s0": pid in rs_s0_ids,
                "max_bits": mb,
                "ceiling_band": cband,
                "targets": nt,
                "init_ops": w_vr.length,
                "s1_ops": m1_vr.length,
                "cpsat_ops": mc_vr.length,
                "final_ops": m3_vr.length,
                "s1_delta": m1_vr.length - w_vr.length,
                "cpsat_delta": mc_vr.length - m1_vr.length,
                "s3_delta": m3_vr.length - mc_vr.length,
                "total_delta": m3_vr.length - w_vr.length,
                "init_peak": w_vr.peak_live_regs,
                "final_peak": m3_vr.peak_live_regs,
            })

    for path, rows in ((OUT_S1_CSV, s1_rows), (OUT_CPSAT_CSV, cpsat_rows), (OUT_BEST_CSV, best_rows)):
        with path.open("w", encoding="utf-8", newline="") as f:
            wr = csv.writer(f, lineterminator="\n")
            wr.writerow(["id", "program"])
            wr.writerows(rows)

    drops.sort(key=lambda d: (d["total_delta"], -d["init_ops"], d["id"]))

    gpu_before = manifest.get("quota_before", {}).get("resources", {}).get("GPU", {}).get("used_hours")
    gpu_after = quota_after.get("resources", {}).get("GPU", {}).get("used_hours")

    summary = {
        "out_best_csv": str(OUT_BEST_CSV),
        "puzzles": len(all_target_ids),
        "init_total_ops": tot_init,
        "s1_total_ops": tot_s1,
        "cpsat_total_ops": tot_cpsat,
        "final_total_ops": tot_final,
        "s1_delta_ops": tot_s1 - tot_init,
        "cpsat_delta_ops": tot_cpsat - tot_s1,
        "s3_delta_ops": tot_final - tot_cpsat,
        "total_delta_ops": tot_final - tot_init,
        "projected_store_head_ops": 141576 + (tot_final - tot_init),
        "s1_improved_puzzles": imp_s1,
        "cpsat_improved_puzzles": imp_cpsat,
        "s3_improved_puzzles": imp_s3,
        "total_improved_puzzles": imp_total,
        "tied_lower_peak_puzzles": tied_lower_peak,
        "invalid_blocked": invalid_blocked,
        "pk48_init": pk48_init,
        "pk48_s1": pk48_s1,
        "pk48_cpsat": pk48_cpsat,
        "pk48_final": pk48_final,
        "pk48_delta": pk48_final - pk48_init,
        "gpu_quota_before_h": gpu_before,
        "gpu_quota_after_h": gpu_after,
        "gpu_quota_delta_h": round(gpu_after - gpu_before, 4) if (gpu_before is not None and gpu_after is not None) else None,
        "by_stratum": finalize_buckets(by_stratum),
        "by_family": finalize_buckets(by_family),
        "by_bit_band": finalize_buckets(by_bit_band),
        "by_ceiling_band": finalize_buckets(by_ceiling),
        "by_rs_s0_cohort": finalize_buckets(by_rs_s0),
        "avg_s1_le55_mps": round(sum(mps_le55) / len(mps_le55), 2) if mps_le55 else None,
        "avg_s1_ge56_mps": round(sum(mps_ge56) / len(mps_ge56), 2) if mps_ge56 else None,
        "telemetry": telemetry_by_stage,
        "top_25_drops": drops[:25],
        "shards": shard_summaries,
    }
    SUMMARY_JSON.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print(json.dumps({k: v for k, v in summary.items() if k not in ("top_25_drops", "telemetry")}, indent=2))
    print("\nTop 20 drops:")
    for d in drops[:20]:
        print(
            f"  {d['id']} ({d['stratum']}, {d['max_bits']}b, s{d['shard']}, rs0={d['rs_s0']}): "
            f"{d['init_ops']} -> {d['final_ops']} ({d['total_delta']:+d}; "
            f"s1={d['s1_delta']:+d}, cp={d['cpsat_delta']:+d}, s3={d['s3_delta']:+d}; "
            f"pk {d['init_peak']}->{d['final_peak']})"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
