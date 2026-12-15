#!/usr/bin/env python3
"""Monotone-merge both Kaggle CUDA Bilinear-MITM v2 2x T4 GPU shard CSVs (474 independent+mixed)
against submissions/cleanroom_wave8_current.csv with peak_live tie-breaking,
emitting runs/kaggle_bmitm_v2/im474_bmitm_v2_60s_{best,raw}.csv and detailed merge summary JSON."""

from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from kaggle_ops.common import DEFAULT_OUTPUTS_DIR, WORKSPACE_ROOT
from src.verifier import load_puzzles, verify_program

csv.field_size_limit(16 * 1024 * 1024)

BATCH_ID = "bmitm_v2_60s_im474"
MANIFEST_PATH = DEFAULT_OUTPUTS_DIR / BATCH_ID / "batch_manifest.json"
WARMSTART_ORIG_CSV = WORKSPACE_ROOT / "kaggle_ops/staging/bmitm_v2_snapshot/warmstart/cleanroom_wave8_current.csv"
WARMSTART_CURR_CSV = WORKSPACE_ROOT / "submissions/cleanroom_wave8_current.csv"
OUT_DIR = WORKSPACE_ROOT / "runs/kaggle_bmitm_v2"
OUT_BEST_CSV = OUT_DIR / "im474_bmitm_v2_60s_best.csv"
OUT_RAW_CSV = OUT_DIR / "im474_bmitm_v2_60s_raw.csv"
SUMMARY_JSON = OUT_DIR / "im474_bmitm_v2_60s_merge_summary.json"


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


def finalize_group_dict(d):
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
    orig_map = load_csv_map(WARMSTART_ORIG_CSV) if WARMSTART_ORIG_CSV.is_file() else load_csv_map(WARMSTART_CURR_CSV)
    curr_map = load_csv_map(WARMSTART_CURR_CSV)
    puzzles = load_puzzles(WORKSPACE_ROOT / "data/puzzles.csv")
    meta = json.loads((WORKSPACE_ROOT / "benchmarks/scored_metadata.json").read_text(encoding="utf-8"))["puzzles"]

    expected_im_ids = sorted(
        pid for pid, info in meta.items() if info["predicted_family"] in ("independent", "mixed")
    )
    assert len(expected_im_ids) == 474, len(expected_im_ids)

    shard_rows: dict[str, str] = {}
    shard_raw_rows: dict[str, str] = {}
    shard_summaries = []

    bench_totals = {
        "gpu_bank_builds": 0,
        "gpu_target_queries": 0,
        "d3_bloom_candidates": 0,
        "d3_false_positives": 0,
        "verified_hits": 0,
        "pollard_factors": 0,
        "pollard_pairs": 0,
        "warm_strict_wins": 0,
        "warm_lateral_moves": 0,
        "warm_joint_wins": 0,
        "warm_pass_c2_wins": 0,
        "warm_peak_decomps": 0,
        "warm_remat_rescues": 0,
        "shared_d1_wins": 0,
        "pk48_init_reported": 0,
        "pk48_final_reported": 0,
        "timing_ms": defaultdict(float),
        "wins_by_kernel": defaultdict(int),
        "hits_by_kernel": defaultdict(int),
        "wins_by_rsrc": defaultdict(int),
        "winning_modes": defaultdict(int),
    }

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

        sraw = w_dir / f"shard_{si:02d}_raw.csv"
        if sraw.is_file():
            rmap = load_csv_map(sraw)
            for pid, prog in rmap.items():
                shard_raw_rows[pid] = prog

        stats_p = w_dir / f"shard_{si:02d}_stats.json"
        st = json.loads(stats_p.read_text(encoding="utf-8")) if stats_p.is_file() else {}
        bench_p = w_dir / f"shard_{si:02d}_bench.json"
        bj = json.loads(bench_p.read_text(encoding="utf-8")) if bench_p.is_file() else {}
        bsum = bj.get("summary", {})
        bgpu = bj.get("gpu", {})

        for k in (
            "gpu_bank_builds",
            "gpu_target_queries",
            "d3_bloom_candidates",
            "d3_false_positives",
            "verified_hits",
            "pollard_factors",
            "pollard_pairs",
            "warm_strict_wins",
            "warm_lateral_moves",
            "warm_joint_wins",
            "warm_pass_c2_wins",
            "warm_peak_decomps",
            "warm_remat_rescues",
            "shared_d1_wins",
        ):
            bench_totals[k] += int(bsum.get(k, 0))
        bench_totals["pk48_init_reported"] += int(bsum.get("pk48_init", 0))
        bench_totals["pk48_final_reported"] += int(bsum.get("pk48_final", 0))
        for tk, tv in (bsum.get("timing_ms") or {}).items():
            bench_totals["timing_ms"][tk] += float(tv)
        for fk, fv in (bsum.get("wins_by_kernel") or {}).items():
            bench_totals["wins_by_kernel"][fk] += int(fv)
        for fk, fv in (bsum.get("hits_by_kernel") or {}).items():
            bench_totals["hits_by_kernel"][fk] += int(fv)
        for fk, fv in (bsum.get("wins_by_rsrc") or {}).items():
            bench_totals["wins_by_rsrc"][fk] += int(fv)
        for fk, fv in (bsum.get("winning_modes") or {}).items():
            bench_totals["winning_modes"][fk] += int(fv)

        shard_summaries.append({
            "shard": si,
            "kernel_ref": w.get("kernel_ref"),
            "version_number": w.get("version_number"),
            "status": st.get("status"),
            "batches_completed": st.get("batches_completed"),
            "batches_total": st.get("batches_total"),
            "n_gpus": st.get("n_gpus"),
            "gpus_init": st.get("gpus_init"),
            "gpu_bench_info": bgpu,
            "gpu_telemetry": st.get("gpu_telemetry"),
            "build_used": st.get("build_used"),
            "build_sec": st.get("build_sec"),
            "solve_elapsed_sec": st.get("solve_elapsed_sec"),
            "total_elapsed_sec": st.get("total_elapsed_sec"),
            "bmitm_rc": st.get("bmitm_rc"),
            "bmitm_timed_out": st.get("bmitm_timed_out"),
            "init_ops": st.get("init_total_ops"),
            "best_ops": st.get("best_total_ops"),
            "delta_ops": st.get("delta_ops"),
            "improved": st.get("improved_puzzles"),
            "fallback": st.get("fallback_puzzles"),
            "batches": st.get("batches"),
            "bench_summary": {
                "mean_build_ms": bsum.get("mean_build_ms"),
                "mean_query_ms": bsum.get("mean_query_ms"),
                "gpu_bank_builds": bsum.get("gpu_bank_builds"),
                "gpu_target_queries": bsum.get("gpu_target_queries"),
                "warm_strict_wins": bsum.get("warm_strict_wins"),
                "warm_joint_wins": bsum.get("warm_joint_wins"),
                "warm_pass_c2_wins": bsum.get("warm_pass_c2_wins"),
                "warm_peak_decomps": bsum.get("warm_peak_decomps"),
                "warm_remat_rescues": bsum.get("warm_remat_rescues"),
                "wins_by_kernel": bsum.get("wins_by_kernel"),
                "wins_by_rsrc": bsum.get("wins_by_rsrc"),
            },
        })

    assert set(shard_rows.keys()) == set(expected_im_ids), f"Merged count={len(shard_rows)}"

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Write raw CSV (474 rows: raw shard output where present, else shard_rows fallback)
    with OUT_RAW_CSV.open("w", encoding="utf-8", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["id", "program"])
        for pid in expected_im_ids:
            wr.writerow([pid, shard_raw_rows.get(pid, shard_rows[pid])])

    def new_grp():
        return {
            "puzzles": 0,
            "targets": 0,
            "before_ops": 0,
            "after_ops": 0,
            "improved": 0,
            "before_pk48": 0,
            "after_pk48": 0,
        }

    orig_total = 0
    pure_kaggle_total = 0
    curr_total = 0
    merged_total = 0
    total_targets = 0

    orig_pk48 = 0
    pure_pk48 = 0
    curr_pk48 = 0
    merged_pk48 = 0

    pure_improved = 0
    improved_vs_curr = 0
    tied_curr_lower_peak = 0
    tied_curr_kept_curr = 0
    kept_curr_shorter = 0
    invalid_blocked = 0

    by_family_vs_orig = defaultdict(new_grp)
    by_band_vs_orig = defaultdict(new_grp)
    by_family_vs_curr = defaultdict(new_grp)
    by_band_vs_curr = defaultdict(new_grp)
    drops_vs_orig = []
    drops_vs_curr = []

    with OUT_BEST_CSV.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "program"])
        for pid in expected_im_ids:
            p = puzzles[pid]
            o_prog = orig_map[pid]
            w_prog = curr_map[pid]
            c_prog = shard_rows[pid]

            o_vr = verify_program(p, o_prog, program_json=o_prog, compute_diagnostics=True)
            w_vr = verify_program(p, w_prog, program_json=w_prog, compute_diagnostics=True)
            c_vr = verify_program(p, c_prog, program_json=c_prog, compute_diagnostics=True)
            if not o_vr.valid or not w_vr.valid:
                raise RuntimeError(f"Warmstart invalid on {pid}")

            n_t = len(set(p.targets))
            fam = meta[pid]["predicted_family"]
            band = meta[pid]["ceiling_band"]
            total_targets += n_t

            # Pure sweep vs Wave 8 warm-start snapshot (146,586)
            orig_total += o_vr.length
            if o_vr.peak_live_at_cap:
                orig_pk48 += 1

            if c_vr.valid and (
                c_vr.length < o_vr.length
                or (c_vr.length == o_vr.length and c_vr.peak_live_regs < o_vr.peak_live_regs)
            ):
                pure_vr = c_vr
            else:
                pure_vr = o_vr
            pure_kaggle_total += pure_vr.length
            if pure_vr.peak_live_at_cap:
                pure_pk48 += 1
            if pure_vr.length < o_vr.length:
                pure_improved += 1
                drops_vs_orig.append({
                    "id": pid,
                    "family": fam,
                    "ceiling_band": band,
                    "targets": n_t,
                    "before_ops": o_vr.length,
                    "after_ops": pure_vr.length,
                    "delta_ops": pure_vr.length - o_vr.length,
                    "before_peak": o_vr.peak_live_regs,
                    "after_peak": pure_vr.peak_live_regs,
                })
            for grp in (by_family_vs_orig[fam], by_band_vs_orig[band]):
                grp["puzzles"] += 1
                grp["targets"] += n_t
                grp["before_ops"] += o_vr.length
                grp["after_ops"] += pure_vr.length
                if o_vr.peak_live_at_cap:
                    grp["before_pk48"] += 1
                if pure_vr.peak_live_at_cap:
                    grp["after_pk48"] += 1
                if pure_vr.length < o_vr.length:
                    grp["improved"] += 1

            # Monotone merge vs live submissions/cleanroom_wave8_current.csv
            curr_total += w_vr.length
            if w_vr.peak_live_at_cap:
                curr_pk48 += 1

            is_imp_curr = False
            if not c_vr.valid:
                chosen = w_prog
                chosen_vr = w_vr
                invalid_blocked += 1
            elif c_vr.length < w_vr.length:
                chosen = c_prog
                chosen_vr = c_vr
                improved_vs_curr += 1
                is_imp_curr = True
                drops_vs_curr.append({
                    "id": pid,
                    "family": fam,
                    "ceiling_band": band,
                    "targets": n_t,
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
                    tied_curr_lower_peak += 1
                else:
                    chosen = w_prog
                    chosen_vr = w_vr
                    tied_curr_kept_curr += 1
            else:
                chosen = w_prog
                chosen_vr = w_vr
                kept_curr_shorter += 1

            merged_total += chosen_vr.length
            if chosen_vr.peak_live_at_cap:
                merged_pk48 += 1

            for grp in (by_family_vs_curr[fam], by_band_vs_curr[band]):
                grp["puzzles"] += 1
                grp["targets"] += n_t
                grp["before_ops"] += w_vr.length
                grp["after_ops"] += chosen_vr.length
                if w_vr.peak_live_at_cap:
                    grp["before_pk48"] += 1
                if chosen_vr.peak_live_at_cap:
                    grp["after_pk48"] += 1
                if is_imp_curr:
                    grp["improved"] += 1

            w.writerow([pid, chosen])

    drops_vs_orig.sort(key=lambda d: (d["delta_ops"], -d["before_ops"], d["id"]))
    drops_vs_curr.sort(key=lambda d: (d["delta_ops"], -d["before_ops"], d["id"]))

    bench_totals["timing_ms"] = {k: round(v, 3) for k, v in bench_totals["timing_ms"].items()}
    bench_totals["wins_by_kernel"] = dict(bench_totals["wins_by_kernel"])
    bench_totals["hits_by_kernel"] = dict(bench_totals["hits_by_kernel"])
    bench_totals["wins_by_rsrc"] = dict(bench_totals["wins_by_rsrc"])
    bench_totals["winning_modes"] = dict(bench_totals["winning_modes"])

    summary = {
        "out_best_csv": str(OUT_BEST_CSV),
        "out_raw_csv": str(OUT_RAW_CSV),
        "puzzles": len(expected_im_ids),
        "total_targets": total_targets,
        "vs_orig_wave8_146586": {
            "before_ops": orig_total,
            "after_ops": pure_kaggle_total,
            "delta_ops": pure_kaggle_total - orig_total,
            "before_ops_per_t": round(orig_total / max(1, total_targets), 4),
            "after_ops_per_t": round(pure_kaggle_total / max(1, total_targets), 4),
            "improved_puzzles": pure_improved,
            "before_pk48": orig_pk48,
            "after_pk48": pure_pk48,
            "pk48_delta": pure_pk48 - orig_pk48,
            "by_family": finalize_group_dict(by_family_vs_orig),
            "by_ceiling_band": finalize_group_dict(by_band_vs_orig),
            "top_15_drops": drops_vs_orig[:15],
        },
        "vs_curr_wave8": {
            "before_ops": curr_total,
            "after_ops": merged_total,
            "delta_ops": merged_total - curr_total,
            "before_ops_per_t": round(curr_total / max(1, total_targets), 4),
            "after_ops_per_t": round(merged_total / max(1, total_targets), 4),
            "improved_len_puzzles": improved_vs_curr,
            "tied_len_lower_peak_puzzles": tied_curr_lower_peak,
            "tied_len_kept_curr_puzzles": tied_curr_kept_curr,
            "kept_curr_shorter_puzzles": kept_curr_shorter,
            "invalid_blocked": invalid_blocked,
            "curr_pk48": curr_pk48,
            "merged_pk48": merged_pk48,
            "pk48_delta": merged_pk48 - curr_pk48,
            "by_family": finalize_group_dict(by_family_vs_curr),
            "by_ceiling_band": finalize_group_dict(by_band_vs_curr),
            "top_15_drops": drops_vs_curr[:15],
        },
        "bench_totals": bench_totals,
        "shards": shard_summaries,
    }
    SUMMARY_JSON.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
