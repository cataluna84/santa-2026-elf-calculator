#!/usr/bin/env python3
"""Monotone-merge all 5 pulled Kaggle Wave 11 CP-SAT + Triwalk v5 shards across all 250 target puzzles
(Slice A: 137 56-60b ind+mix; Slice B: 113 hardest shared+mult) with strict replay verification and
(length, peak_live_regs) tie-breaking."""

from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from kaggle_ops.common import WORKSPACE_ROOT, get_quota_summary
from src.verifier import load_puzzles, verify_program

csv.field_size_limit(16 * 1024 * 1024)

RUN_DIR = WORKSPACE_ROOT / "runs/kaggle_cpsat_wave11"
MANIFEST_PATH = RUN_DIR / "batch_manifest.json"
INIT_CSV = RUN_DIR / "init_142442.csv"
OUT_BEST_CSV = RUN_DIR / "w11_250_best.csv"
OUT_CPSAT_CSV = RUN_DIR / "w11_250_cpsat_only.csv"
SUMMARY_JSON = RUN_DIR / "w11_250_merge_summary.json"

TW_TELEMETRY_KEYS = (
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


def bit_band(mb: int) -> str:
    if mb <= 40:
        return "<=40b"
    if mb <= 48:
        return "41-48b"
    if mb <= 55:
        return "49-55b"
    return "56-60b"


def new_bucket() -> dict:
    return {
        "puzzles": 0,
        "targets": 0,
        "init_ops": 0,
        "cpsat_ops": 0,
        "final_ops": 0,
        "cpsat_improved": 0,
        "tw_improved_vs_cpsat": 0,
        "total_improved": 0,
        "tied_lower_peak": 0,
        "init_pk48": 0,
        "cpsat_pk48": 0,
        "final_pk48": 0,
    }


def finalize_buckets(d: dict) -> dict:
    out = {}
    for k, v in sorted(d.items()):
        t = max(1, v["targets"])
        out[k] = {
            **v,
            "cpsat_delta": v["cpsat_ops"] - v["init_ops"],
            "tw_delta": v["final_ops"] - v["cpsat_ops"],
            "total_delta": v["final_ops"] - v["init_ops"],
            "pk48_delta": v["final_pk48"] - v["init_pk48"],
            "init_ops_per_t": round(v["init_ops"] / t, 4),
            "final_ops_per_t": round(v["final_ops"] / t, 4),
        }
    return out


def main() -> int:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    puzzles = load_puzzles(WORKSPACE_ROOT / "data/puzzles.csv")
    meta = json.loads((WORKSPACE_ROOT / "benchmarks/scored_metadata.json").read_text(encoding="utf-8"))["puzzles"]
    init_map = load_csv_map(INIT_CSV)

    cpsat_map: dict[str, str] = {}
    tw_map: dict[str, str] = {}
    slice_by_id: dict[str, str] = {}
    cpsat_meta_by_id: dict[str, dict] = {}
    tw_telemetry = {k: 0 for k in TW_TELEMETRY_KEYS}
    tw_wall_sum = 0.0
    shard_summaries = []
    all_target_ids: list[str] = []

    for w in manifest["workers"]:
        si = int(w["shard_index"])
        sdir = RUN_DIR / f"shard_{si:02d}"
        c_csv = sdir / f"shard_{si:02d}_cpsat.csv"
        t_csv = sdir / f"shard_{si:02d}_tw.csv"
        if not c_csv.is_file() or not t_csv.is_file():
            raise FileNotFoundError(f"Missing pulled CSVs for shard {si:02d} in {sdir}")

        cmap = load_csv_map(c_csv)
        tmap = load_csv_map(t_csv)
        if set(cmap.keys()) != set(w["puzzle_ids"]) or set(tmap.keys()) != set(w["puzzle_ids"]):
            raise ValueError(f"Shard {si:02d} ID mismatch")
        pslices = w.get("puzzle_slices", {})
        for pid in w["puzzle_ids"]:
            cpsat_map[pid] = cmap[pid]
            tw_map[pid] = tmap[pid]
            slice_by_id[pid] = pslices.get(pid, "unknown")
            all_target_ids.append(pid)

        creport_p = sdir / f"shard_{si:02d}_cpsat_report.json"
        creport = json.loads(creport_p.read_text(encoding="utf-8")) if creport_p.is_file() else {}
        for row in creport.get("per_puzzle", []):
            cpsat_meta_by_id[row["id"]] = row

        tws_p = sdir / f"shard_{si:02d}_tw_summary.json"
        tws = json.loads(tws_p.read_text(encoding="utf-8")) if tws_p.is_file() else {}
        if tws:
            for k in TW_TELEMETRY_KEYS:
                tw_telemetry[k] += int(tws.get(k, 0))
            tw_wall_sum += float(tws.get("wall_sec", 0.0))

        st_p = sdir / f"shard_{si:02d}_stats.json"
        st = json.loads(st_p.read_text(encoding="utf-8")) if st_p.is_file() else {}
        shard_summaries.append({
            "shard": si,
            "seed": st.get("seed", w["seed"]),
            "puzzles": len(w["puzzle_ids"]),
            "ortools_ok": st.get("ortools_ok"),
            "init_ops": st.get("init_total_ops"),
            "cpsat_ops": st.get("cpsat_total_ops"),
            "cpsat_delta": st.get("cpsat_delta_ops"),
            "final_ops": st.get("final_total_ops"),
            "tw_delta": st.get("tw_delta_vs_cpsat"),
            "total_delta": st.get("total_delta_ops"),
            "cpsat_elapsed_sec": st.get("cpsat_elapsed_sec"),
            "tw_elapsed_sec": st.get("tw_elapsed_sec"),
            "total_elapsed_sec": st.get("total_elapsed_sec"),
            "cpsat_rc": st.get("cpsat_rc"),
            "tw_rc": st.get("tw_rc"),
            "enable_gpu": w.get("server_metadata", {}).get("enable_gpu"),
            "is_private": w.get("server_metadata", {}).get("is_private"),
        })

    all_target_ids = sorted(all_target_ids)
    assert len(all_target_ids) == 250, f"Expected 250 puzzles, got {len(all_target_ids)}"

    init_total = 0
    cpsat_total = 0
    final_total = 0
    init_pk48 = 0
    cpsat_pk48 = 0
    final_pk48 = 0
    cpsat_imp_cnt = 0
    cpsat_eq_distinct_cnt = 0
    cpsat_eq_distinct_tw_wins = 0
    tw_imp_cnt = 0
    total_imp_cnt = 0
    tied_lower_peak_cnt = 0
    invalid_blocked = 0
    regressed_blocked = 0

    cpsat_status_counts = defaultdict(int)
    bridges_added_total = 0
    bridges_used_total = 0
    bridges_used_puzzles = 0
    bridges_strict_win_puzzles = 0
    pool_sizes = []

    by_slice = defaultdict(new_bucket)
    by_family = defaultdict(new_bucket)
    by_slice_family = defaultdict(new_bucket)
    by_bit_band = defaultdict(new_bucket)
    by_ceiling = defaultdict(new_bucket)
    wins = []

    cpsat_rows = []
    best_rows = []

    for pid in all_target_ids:
        p = puzzles[pid]
        mb = max(p.targets).bit_length()
        fam = meta[pid]["predicted_family"]
        slc = slice_by_id.get(pid, "A_60b_im" if fam in ("independent", "mixed") else "B_hard_sm")
        sfam = f"{slc}:{fam}"
        bb = bit_band(mb)
        cband = meta[pid]["ceiling_band"]
        nt = len(set(p.targets))

        i_prog = init_map[pid]
        i_vr = verify_program(p, i_prog, program_json=i_prog, compute_diagnostics=True)
        if not i_vr.valid:
            raise RuntimeError(f"Init invalid on {pid}: {i_vr.error}")

        c_prog_raw = cpsat_map[pid]
        c_vr_raw = verify_program(p, c_prog_raw, program_json=c_prog_raw, compute_diagnostics=True)
        if c_vr_raw.valid and (
            c_vr_raw.length < i_vr.length
            or (c_vr_raw.length == i_vr.length and c_vr_raw.peak_live_regs <= i_vr.peak_live_regs)
        ):
            c_prog, c_vr = c_prog_raw, c_vr_raw
        else:
            if not c_vr_raw.valid:
                invalid_blocked += 1
            elif c_vr_raw.length > i_vr.length:
                regressed_blocked += 1
            c_prog, c_vr = i_prog, i_vr

        cm = cpsat_meta_by_id.get(pid, {})
        st_name = str(cm.get("cpsat_status", "UNKNOWN"))
        cpsat_status_counts[st_name] += 1
        ba = int(cm.get("bridges_added", 0))
        bu = int(cm.get("bridges_used", 0))
        bridges_added_total += ba
        bridges_used_total += bu
        if bu > 0:
            bridges_used_puzzles += 1
            if c_vr.length < i_vr.length:
                bridges_strict_win_puzzles += 1
        if cm.get("pool_size"):
            pool_sizes.append(int(cm["pool_size"]))

        is_eq_distinct = (
            c_vr_raw.valid
            and c_vr_raw.length == i_vr.length
            and c_prog_raw != i_prog
            and "equal_distinct" in str(cm.get("scheduler_used", ""))
        )
        if is_eq_distinct:
            cpsat_eq_distinct_cnt += 1

        t_prog_raw = tw_map[pid]
        t_vr_raw = verify_program(p, t_prog_raw, program_json=t_prog_raw, compute_diagnostics=True)

        candidates = [("init", i_prog, i_vr)]
        if c_vr_raw.valid:
            candidates.append(("cpsat", c_prog_raw, c_vr_raw))
        if t_vr_raw.valid:
            candidates.append(("tw5", t_prog_raw, t_vr_raw))
        else:
            invalid_blocked += 1

        candidates.sort(key=lambda item: (item[2].length, item[2].peak_live_regs))
        win_src, f_prog, f_vr = candidates[0]

        init_total += i_vr.length
        cpsat_total += c_vr.length
        final_total += f_vr.length
        if i_vr.peak_live_at_cap:
            init_pk48 += 1
        if c_vr.peak_live_at_cap:
            cpsat_pk48 += 1
        if f_vr.peak_live_at_cap:
            final_pk48 += 1

        c_imp = c_vr.length < i_vr.length
        t_imp = f_vr.length < c_vr.length
        tot_imp = f_vr.length < i_vr.length
        tied_lp = (f_vr.length == i_vr.length) and (f_vr.peak_live_regs < i_vr.peak_live_regs)

        if c_imp:
            cpsat_imp_cnt += 1
        if t_imp:
            tw_imp_cnt += 1
            if is_eq_distinct:
                cpsat_eq_distinct_tw_wins += 1
        if tot_imp:
            total_imp_cnt += 1
            wins.append({
                "id": pid,
                "slice": slc,
                "family": fam,
                "max_bits": mb,
                "ceiling_band": cband,
                "targets": nt,
                "init_ops": i_vr.length,
                "cpsat_ops": c_vr.length,
                "final_ops": f_vr.length,
                "cpsat_delta": c_vr.length - i_vr.length,
                "tw_delta": f_vr.length - c_vr.length,
                "total_delta": f_vr.length - i_vr.length,
                "init_peak": i_vr.peak_live_regs,
                "final_peak": f_vr.peak_live_regs,
                "bridges_used": bu,
                "cpsat_status": st_name,
                "eq_distinct_seed": is_eq_distinct,
                "winning_stage": win_src,
            })
        elif tied_lp:
            tied_lower_peak_cnt += 1

        for grp in (
            by_slice[slc],
            by_family[fam],
            by_slice_family[sfam],
            by_bit_band[bb],
            by_ceiling[cband],
        ):
            grp["puzzles"] += 1
            grp["targets"] += nt
            grp["init_ops"] += i_vr.length
            grp["cpsat_ops"] += c_vr.length
            grp["final_ops"] += f_vr.length
            if c_imp:
                grp["cpsat_improved"] += 1
            if t_imp:
                grp["tw_improved_vs_cpsat"] += 1
            if tot_imp:
                grp["total_improved"] += 1
            if tied_lp:
                grp["tied_lower_peak"] += 1
            if i_vr.peak_live_at_cap:
                grp["init_pk48"] += 1
            if c_vr.peak_live_at_cap:
                grp["cpsat_pk48"] += 1
            if f_vr.peak_live_at_cap:
                grp["final_pk48"] += 1

        cpsat_rows.append((pid, c_prog))
        best_rows.append((pid, f_prog))

    for out_p, rows in ((OUT_CPSAT_CSV, cpsat_rows), (OUT_BEST_CSV, best_rows)):
        with out_p.open("w", encoding="utf-8", newline="") as f:
            wr = csv.writer(f, lineterminator="\n")
            wr.writerow(["id", "program"])
            wr.writerows(rows)

    wins.sort(key=lambda d: (d["total_delta"], d["cpsat_delta"], -d["init_ops"], d["id"]))

    quota_now = get_quota_summary()
    gpu_before = manifest.get("quota_before", {}).get("resources", {}).get("GPU", {}).get("used_hours")
    gpu_after = quota_now.get("resources", {}).get("GPU", {}).get("used_hours")
    warm_1000 = int(manifest.get("snapshot_meta", {}).get("warmstart_1000_ops", 142442))

    summary = {
        "out_best_csv": str(OUT_BEST_CSV),
        "out_cpsat_csv": str(OUT_CPSAT_CSV),
        "puzzles": len(all_target_ids),
        "store_head_1000_before": warm_1000,
        "projected_store_head_1000_after": warm_1000 + (final_total - init_total),
        "init_total_ops": init_total,
        "cpsat_total_ops": cpsat_total,
        "final_total_ops": final_total,
        "cpsat_delta_ops": cpsat_total - init_total,
        "tw_delta_vs_cpsat_ops": final_total - cpsat_total,
        "total_delta_ops": final_total - init_total,
        "cpsat_improved_puzzles": cpsat_imp_cnt,
        "cpsat_equal_distinct_puzzles": cpsat_eq_distinct_cnt,
        "cpsat_eq_distinct_tw_wins": cpsat_eq_distinct_tw_wins,
        "tw_improved_vs_cpsat_puzzles": tw_imp_cnt,
        "total_improved_puzzles": total_imp_cnt,
        "tied_lower_peak_puzzles": tied_lower_peak_cnt,
        "invalid_blocked": invalid_blocked,
        "regressed_blocked": regressed_blocked,
        "init_pk48": init_pk48,
        "cpsat_pk48": cpsat_pk48,
        "final_pk48": final_pk48,
        "pk48_delta": final_pk48 - init_pk48,
        "cpsat_telemetry": {
            "status_counts": dict(cpsat_status_counts),
            "avg_pool_size": round(sum(pool_sizes) / max(1, len(pool_sizes)), 1),
            "bridges_added_total": bridges_added_total,
            "bridges_used_total": bridges_used_total,
            "bridges_used_puzzles": bridges_used_puzzles,
            "bridges_strict_win_puzzles": bridges_strict_win_puzzles,
        },
        "tw_telemetry_wall_sum_sec": round(tw_wall_sum, 2),
        "tw_telemetry_totals": tw_telemetry,
        "all_kernels_cpu_only": all(s.get("enable_gpu") is False for s in shard_summaries),
        "all_kernels_private": all(s.get("is_private") is True for s in shard_summaries),
        "gpu_quota_before_hours": gpu_before,
        "gpu_quota_after_hours": gpu_after,
        "gpu_quota_delta_hours": round((gpu_after or 0.0) - (gpu_before or 0.0), 4),
        "by_slice": finalize_buckets(by_slice),
        "by_family": finalize_buckets(by_family),
        "by_slice_family": finalize_buckets(by_slice_family),
        "by_bit_band": finalize_buckets(by_bit_band),
        "by_ceiling_band": finalize_buckets(by_ceiling),
        "top_20_wins": wins[:20],
        "all_wins_count": len(wins),
        "shards": shard_summaries,
    }
    SUMMARY_JSON.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
