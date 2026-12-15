#!/usr/bin/env python3
"""Monotone-merge both Kaggle CUDA Bilinear-MITM v3 2x T4 GPU shard CSVs (474 independent+mixed)
against BOTH the 145,531 launch warm-start snapshot AND live store/ (read-only) with peak_live
tie-breaking, emitting runs/kaggle_bmitm_v3/im474_bmitm_v3_60s_{best,raw}.csv and detailed JSON."""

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

BATCH_ID = "bmitm_v3_60s_im474"
MANIFEST_PATH = DEFAULT_OUTPUTS_DIR / BATCH_ID / "batch_manifest.json"
WARMSTART_ORIG_CSV = WORKSPACE_ROOT / "kaggle_ops/staging/bmitm_v3_snapshot/warmstart/cleanroom_wave8_current.csv"
WARMSTART_CURR_CSV = WORKSPACE_ROOT / "submissions/cleanroom_wave8_current.csv"
STORE_BEST_DIR = WORKSPACE_ROOT / "store/best"
OUT_DIR = WORKSPACE_ROOT / "runs/kaggle_bmitm_v3"
OUT_BEST_CSV = OUT_DIR / "im474_bmitm_v3_60s_best.csv"
OUT_RAW_CSV = OUT_DIR / "im474_bmitm_v3_60s_raw.csv"
SUMMARY_JSON = OUT_DIR / "im474_bmitm_v3_60s_merge_summary.json"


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


def load_store_map_readonly(puzzle_ids: list[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for pid in puzzle_ids:
        p = STORE_BEST_DIR / f"{pid}.json"
        if p.is_file():
            obj = json.loads(p.read_text(encoding="utf-8"))
            prog = obj.get("program")
            if isinstance(prog, list):
                out[pid] = json.dumps(prog, separators=(",", ":"))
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
    puzzles = load_puzzles(WORKSPACE_ROOT / "data/puzzles.csv")
    meta = json.loads((WORKSPACE_ROOT / "benchmarks/scored_metadata.json").read_text(encoding="utf-8"))["puzzles"]

    expected_im_ids = sorted(
        pid for pid, info in meta.items() if info["predicted_family"] in ("independent", "mixed")
    )
    assert len(expected_im_ids) == 474, len(expected_im_ids)

    orig_map = load_csv_map(WARMSTART_ORIG_CSV) if WARMSTART_ORIG_CSV.is_file() else load_csv_map(WARMSTART_CURR_CSV)
    curr_csv_map = load_csv_map(WARMSTART_CURR_CSV)
    store_map = load_store_map_readonly(expected_im_ids)

    shard_rows: dict[str, str] = {}
    shard_raw_rows: dict[str, str] = {}
    shard_summaries = []

    bench_totals = {
        "gpu_bank_builds": 0,
        "d3_bank_builds": 0,
        "d2_bank_builds": 0,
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
        "e1_wins": 0,
        "e1_d3_wins": 0,
        "e2_wins": 0,
        "e2_d3_wins": 0,
        "e1_queries": 0,
        "e2_queries": 0,
        "c2_wins": 0,
        "k5_wins": 0,
        "k6_wins": 0,
        "k7_wins": 0,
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
            "d3_bank_builds",
            "d2_bank_builds",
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
            "e1_wins",
            "e1_d3_wins",
            "e2_wins",
            "e2_d3_wins",
            "e1_queries",
            "e2_queries",
            "c2_wins",
            "k5_wins",
            "k6_wins",
            "k7_wins",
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
            "gpu_name": bgpu.get("name"),
            "alloc_bloom_mb": bgpu.get("alloc_bloom_mb"),
            "bloom_bytes": bgpu.get("bloom_bytes"),
            "build_used": st.get("build_used"),
            "build_sec": st.get("build_sec"),
            "solve_elapsed_sec": st.get("solve_elapsed_sec"),
            "total_elapsed_sec": st.get("total_elapsed_sec"),
            "gpu_telemetry": st.get("gpu_telemetry"),
            "v3_telemetry": st.get("v3_telemetry"),
            "batches": st.get("batches"),
            "shard_init_ops": st.get("init_total_ops"),
            "shard_best_ops": st.get("best_total_ops"),
            "shard_delta_ops": st.get("delta_ops"),
            "shard_improved": st.get("improved_puzzles"),
            "shard_fallbacks": st.get("fallback_puzzles"),
            "gpu_bank_builds": bsum.get("gpu_bank_builds"),
            "d3_bank_builds": bsum.get("d3_bank_builds"),
            "d2_bank_builds": bsum.get("d2_bank_builds"),
            "gpu_target_queries": bsum.get("gpu_target_queries"),
            "mean_build_ms": bsum.get("mean_build_ms"),
            "mean_query_ms": bsum.get("mean_query_ms"),
            "wins_by_kernel": bsum.get("wins_by_kernel"),
            "wins_by_rsrc": bsum.get("wins_by_rsrc"),
        })

    assert set(shard_rows.keys()) == set(expected_im_ids), "Missing puzzles in merged shards"

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Write raw CSV (all 474 Kaggle v3 outputs)
    with OUT_RAW_CSV.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "program"])
        for pid in expected_im_ids:
            w.writerow([pid, shard_raw_rows.get(pid, shard_rows[pid])])

    # Strict verification & monotone merge against BOTH 145,531 launch snapshot AND live store/
    orig_total = 0
    pure_kaggle_total = 0
    live_total = 0
    merged_total = 0
    total_targets = 0

    orig_pk48 = 0
    pure_pk48 = 0
    live_pk48 = 0
    merged_pk48 = 0

    pure_improved = 0
    improved_vs_live = 0
    tied_live_lower_peak = 0
    tied_live_kept_live = 0
    kept_live_shorter = 0
    invalid_blocked = 0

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

    by_family_vs_orig = defaultdict(new_grp)
    by_band_vs_orig = defaultdict(new_grp)
    by_family_vs_live = defaultdict(new_grp)
    by_band_vs_live = defaultdict(new_grp)

    drops_vs_orig = []
    drops_vs_live = []

    with OUT_BEST_CSV.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "program"])

        for pid in expected_im_ids:
            puz = puzzles[pid]
            info = meta[pid]
            fam = info["predicted_family"]
            band = str(info["ceiling_band"])
            n_t = int(info["n_targets"])
            total_targets += n_t

            o_prog = orig_map[pid]
            o_vr = verify_program(puz, o_prog)
            assert o_vr.valid, f"Launch warmstart invalid for {pid}: {o_vr.error}"

            # Live baseline = strictly best among live store/best/<pid>.json, current CSV, and launch snapshot
            base_prog = o_prog
            base_vr = o_vr
            for alt_map in (curr_csv_map, store_map):
                alt_prog = alt_map.get(pid)
                if alt_prog is not None and alt_prog != base_prog:
                    alt_vr = verify_program(puz, alt_prog)
                    if alt_vr.valid and (
                        alt_vr.length < base_vr.length
                        or (alt_vr.length == base_vr.length and alt_vr.peak_live_regs < base_vr.peak_live_regs)
                    ):
                        base_prog = alt_prog
                        base_vr = alt_vr

            c_prog = shard_rows[pid]
            c_vr = verify_program(puz, c_prog)

            # 1) Pure Kaggle v3 vs launch warm-start (145,531)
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

            # 2) Monotone merge vs live store / launch head (strictly <= both!)
            live_total += base_vr.length
            if base_vr.peak_live_at_cap:
                live_pk48 += 1

            is_imp_live = False
            if not c_vr.valid:
                chosen = base_prog
                chosen_vr = base_vr
                invalid_blocked += 1
            elif c_vr.length < base_vr.length:
                chosen = c_prog
                chosen_vr = c_vr
                improved_vs_live += 1
                is_imp_live = True
                drops_vs_live.append({
                    "id": pid,
                    "family": fam,
                    "ceiling_band": band,
                    "targets": n_t,
                    "before_ops": base_vr.length,
                    "after_ops": c_vr.length,
                    "delta_ops": c_vr.length - base_vr.length,
                    "before_peak": base_vr.peak_live_regs,
                    "after_peak": c_vr.peak_live_regs,
                })
            elif c_vr.length == base_vr.length:
                if c_vr.peak_live_regs < base_vr.peak_live_regs:
                    chosen = c_prog
                    chosen_vr = c_vr
                    tied_live_lower_peak += 1
                else:
                    chosen = base_prog
                    chosen_vr = base_vr
                    tied_live_kept_live += 1
            else:
                chosen = base_prog
                chosen_vr = base_vr
                kept_live_shorter += 1

            merged_total += chosen_vr.length
            if chosen_vr.peak_live_at_cap:
                merged_pk48 += 1

            for grp in (by_family_vs_live[fam], by_band_vs_live[band]):
                grp["puzzles"] += 1
                grp["targets"] += n_t
                grp["before_ops"] += base_vr.length
                grp["after_ops"] += chosen_vr.length
                if base_vr.peak_live_at_cap:
                    grp["before_pk48"] += 1
                if chosen_vr.peak_live_at_cap:
                    grp["after_pk48"] += 1
                if is_imp_live:
                    grp["improved"] += 1

            w.writerow([pid, chosen])

    drops_vs_orig.sort(key=lambda d: (d["delta_ops"], -d["before_ops"], d["id"]))
    drops_vs_live.sort(key=lambda d: (d["delta_ops"], -d["before_ops"], d["id"]))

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
        "vs_launch_145531": {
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
        "vs_live_store": {
            "before_ops": live_total,
            "after_ops": merged_total,
            "delta_ops": merged_total - live_total,
            "before_ops_per_t": round(live_total / max(1, total_targets), 4),
            "after_ops_per_t": round(merged_total / max(1, total_targets), 4),
            "improved_len_puzzles": improved_vs_live,
            "tied_len_lower_peak_puzzles": tied_live_lower_peak,
            "tied_len_kept_live_puzzles": tied_live_kept_live,
            "kept_live_shorter_puzzles": kept_live_shorter,
            "invalid_blocked": invalid_blocked,
            "live_pk48": live_pk48,
            "merged_pk48": merged_pk48,
            "pk48_delta": merged_pk48 - live_pk48,
            "by_family": finalize_group_dict(by_family_vs_live),
            "by_ceiling_band": finalize_group_dict(by_band_vs_live),
            "top_15_drops": drops_vs_live[:15],
        },
        "bench_totals": bench_totals,
        "shards": shard_summaries,
    }
    SUMMARY_JSON.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
