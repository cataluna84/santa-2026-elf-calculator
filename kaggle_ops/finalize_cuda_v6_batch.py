#!/usr/bin/env python3
"""Monotone-merge both Kaggle CUDA D2 v6 2x T4 GPU shard CSVs (474 independent+mixed)
against submissions/cleanroom_wave7_current.csv with peak_live tie-breaking and full telemetry."""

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

BATCH_ID = "cuda_v6_50s_im474"
MANIFEST_PATH = DEFAULT_OUTPUTS_DIR / BATCH_ID / "batch_manifest.json"
WARMSTART_CSV = WORKSPACE_ROOT / "submissions/cleanroom_wave7_current.csv"
OUT_CSV = WORKSPACE_ROOT / "runs/cuda_d2/kaggle_v6_50s_im474_final.csv"
SUMMARY_JSON = WORKSPACE_ROOT / "runs/cuda_d2/kaggle_v6_50s_im474_merge_summary.json"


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


def main() -> int:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    batch_out_dir = Path(manifest["output_dir"])
    warm_map = load_csv_map(WARMSTART_CSV)
    puzzles = load_puzzles(WORKSPACE_ROOT / "data/puzzles.csv")
    meta = json.loads((WORKSPACE_ROOT / "benchmarks/scored_metadata.json").read_text(encoding="utf-8"))["puzzles"]

    expected_im_ids = sorted(
        pid for pid, info in meta.items() if info["predicted_family"] in ("independent", "mixed")
    )
    assert len(expected_im_ids) == 474, len(expected_im_ids)

    shard_rows: dict[str, str] = {}
    shard_summaries = []
    bench_totals = {
        "gpu_d2_builds": 0,
        "gpu_target_queries": 0,
        "total_d2_inserted": 0,
        "total_raw_bloom_hits": 0,
        "total_verified_hits": 0,
        "total_div_pairs_probed": 0,
        "reconstruct_failures": 0,
        "accepted_strict_moves": 0,
        "accepted_lateral_moves": 0,
        "accepted_quench_drops": 0,
        "accepted_cone_moves": 0,
        "accepted_joint_moves": 0,
        "accepted_remat_rescues": 0,
        "accepted_windowed_k_wins": 0,
        "accepted_shifted_factor_wins": 0,
        "wins_by_form": defaultdict(int),
        "hits_by_form": defaultdict(int),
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

        stats_p = w_dir / f"shard_{si:02d}_stats.json"
        st = json.loads(stats_p.read_text(encoding="utf-8")) if stats_p.is_file() else {}
        bench_p = w_dir / f"shard_{si:02d}_bench.json"
        bj = json.loads(bench_p.read_text(encoding="utf-8")) if bench_p.is_file() else {}
        bsum = bj.get("summary", {})

        for k in (
            "gpu_d2_builds",
            "gpu_target_queries",
            "total_d2_inserted",
            "total_raw_bloom_hits",
            "total_verified_hits",
            "total_div_pairs_probed",
            "reconstruct_failures",
            "accepted_strict_moves",
            "accepted_lateral_moves",
            "accepted_quench_drops",
            "accepted_cone_moves",
            "accepted_joint_moves",
            "accepted_remat_rescues",
            "accepted_windowed_k_wins",
            "accepted_shifted_factor_wins",
        ):
            bench_totals[k] += int(bsum.get(k, 0))
        for fk, fv in (bsum.get("wins_by_form") or {}).items():
            bench_totals["wins_by_form"][fk] += int(fv)
        for fk, fv in (bsum.get("hits_by_form") or {}).items():
            bench_totals["hits_by_form"][fk] += int(fv)

        shard_summaries.append({
            "shard": si,
            "n_gpus": st.get("n_gpus"),
            "gpus_init": st.get("gpus_init"),
            "gpu_telemetry": st.get("gpu_telemetry"),
            "build_used": st.get("build_used"),
            "build_sec": st.get("build_sec"),
            "solve_elapsed_sec": st.get("solve_elapsed_sec"),
            "total_elapsed_sec": st.get("total_elapsed_sec"),
            "d2_engine_rc": st.get("d2_engine_rc"),
            "d2_engine_timed_out": st.get("d2_engine_timed_out"),
            "init_ops": st.get("init_total_ops"),
            "best_ops": st.get("best_total_ops"),
            "delta_ops": st.get("delta_ops"),
            "improved": st.get("improved_puzzles"),
            "fallback": st.get("fallback_puzzles"),
            "bench_summary": {
                "mean_build_ms": bsum.get("mean_build_ms"),
                "mean_query_ms": bsum.get("mean_query_ms"),
                "accepted_remat_rescues": bsum.get("accepted_remat_rescues"),
                "accepted_windowed_k_wins": bsum.get("accepted_windowed_k_wins"),
                "accepted_shifted_factor_wins": bsum.get("accepted_shifted_factor_wins"),
                "reconstruct_failures": bsum.get("reconstruct_failures"),
            },
        })

    assert set(shard_rows.keys()) == set(expected_im_ids), f"Merged count={len(shard_rows)}"

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    init_total = 0
    merged_total = 0
    total_targets = 0
    improved_len = 0
    tied_len_lower_peak = 0
    tied_len_kept_warm = 0
    regressed_blocked = 0
    invalid_blocked = 0
    warm_pk48 = 0
    merged_pk48 = 0

    by_family = defaultdict(lambda: {"puzzles": 0, "targets": 0, "before_ops": 0, "after_ops": 0, "improved": 0})
    by_band = defaultdict(lambda: {"puzzles": 0, "targets": 0, "before_ops": 0, "after_ops": 0, "improved": 0})
    drops = []

    with OUT_CSV.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "program"])
        for pid in expected_im_ids:
            p = puzzles[pid]
            w_prog = warm_map[pid]
            c_prog = shard_rows[pid]
            w_vr = verify_program(p, w_prog, program_json=w_prog, compute_diagnostics=True)
            if not w_vr.valid:
                raise RuntimeError(f"Warmstart invalid on {pid}: {w_vr.error}")
            c_vr = verify_program(p, c_prog, program_json=c_prog, compute_diagnostics=True)

            n_t = len(set(p.targets))
            fam = meta[pid]["predicted_family"]
            band = meta[pid]["ceiling_band"]
            init_total += w_vr.length
            total_targets += n_t
            if w_vr.peak_live_at_cap:
                warm_pk48 += 1

            is_imp = False
            if not c_vr.valid:
                chosen = w_prog
                chosen_vr = w_vr
                invalid_blocked += 1
            elif c_vr.length < w_vr.length:
                chosen = c_prog
                chosen_vr = c_vr
                improved_len += 1
                is_imp = True
                drops.append({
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
                    tied_len_lower_peak += 1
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

            for grp in (by_family[fam], by_band[band]):
                grp["puzzles"] += 1
                grp["targets"] += n_t
                grp["before_ops"] += w_vr.length
                grp["after_ops"] += chosen_vr.length
                if is_imp:
                    grp["improved"] += 1

            w.writerow([pid, chosen])

    def finalize_group_dict(d):
        out = {}
        for k, v in sorted(d.items()):
            t = max(1, v["targets"])
            out[k] = {
                **v,
                "delta_ops": v["after_ops"] - v["before_ops"],
                "before_ops_per_t": round(v["before_ops"] / t, 4),
                "after_ops_per_t": round(v["after_ops"] / t, 4),
            }
        return out

    drops.sort(key=lambda d: (d["delta_ops"], -d["before_ops"], d["id"]))

    bench_totals["wins_by_form"] = dict(bench_totals["wins_by_form"])
    bench_totals["hits_by_form"] = dict(bench_totals["hits_by_form"])

    summary = {
        "out_csv": str(OUT_CSV),
        "puzzles": len(expected_im_ids),
        "total_targets": total_targets,
        "init_total_ops": init_total,
        "merged_total_ops": merged_total,
        "delta_ops": merged_total - init_total,
        "before_ops_per_t": round(init_total / max(1, total_targets), 4),
        "after_ops_per_t": round(merged_total / max(1, total_targets), 4),
        "improved_len_puzzles": improved_len,
        "tied_len_lower_peak_puzzles": tied_len_lower_peak,
        "tied_len_kept_warm_puzzles": tied_len_kept_warm,
        "regressed_blocked": regressed_blocked,
        "invalid_blocked": invalid_blocked,
        "warm_pk48": warm_pk48,
        "merged_pk48": merged_pk48,
        "pk48_delta": merged_pk48 - warm_pk48,
        "by_family": finalize_group_dict(by_family),
        "by_ceiling_band": finalize_group_dict(by_band),
        "bench_totals": bench_totals,
        "top_15_drops": drops[:15],
        "shards": shard_summaries,
    }
    SUMMARY_JSON.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
