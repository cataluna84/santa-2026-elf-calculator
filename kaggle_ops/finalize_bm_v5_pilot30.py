#!/usr/bin/env python3
"""Finalize TASK-84 Bilinear-MITM v5 30-puzzle causal H2H pilot:
  - Strictly verify every program (init, Arm A BM v4-Lean, Arm B BM v5) via src.verifier
  - Write strict monotone CSVs (with lowest peak_live_regs tie-break):
      * runs/kaggle_bm_v5_pilot30/arm_a_v4lean.csv
      * runs/kaggle_bm_v5_pilot30/arm_b_v5.csv
      * runs/kaggle_bm_v5_pilot30/bm_v5_pilot30_best.csv
  - Compute exact causal H2H breakdown by stratum and per-upgrade attribution
    (Dense-K5, Exact-Div K5 Dual, GPU Pass C3, Soft-Reg-Cap)
  - Record post-run Kaggle GPU quota & ops/GPU-hr
  - NEVER modifies store/ or submissions/.
"""

from __future__ import annotations

import csv
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from kaggle_ops.common import WORKSPACE_ROOT, get_quota_summary
from src.verifier import load_puzzles, verify_program

csv.field_size_limit(16 * 1024 * 1024)

RUN_DIR = WORKSPACE_ROOT / "runs/kaggle_bm_v5_pilot30"
PULLED_DIR = RUN_DIR / "pulled"
MANIFEST_PATH = RUN_DIR / "batch_manifest.json"
COHORT_JSON = RUN_DIR / "cohort30.json"
INIT_SNAP_CSV = RUN_DIR / "init_139646.csv"

OUT_ARM_A_CSV = RUN_DIR / "arm_a_v4lean.csv"
OUT_ARM_B_CSV = RUN_DIR / "arm_b_v5.csv"
OUT_BEST_CSV = RUN_DIR / "bm_v5_pilot30_best.csv"
SUMMARY_JSON = RUN_DIR / "analysis_summary.json"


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


def write_csv(path: Path, ordered_ids: list[str], prog_map: dict[str, str]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["id", "program"])
        for pid in ordered_ids:
            w.writerow([pid, prog_map[pid]])
    tmp.replace(path)


def verify_str(puzzle, prog_str: str) -> tuple[int, int]:
    prog = json.loads(prog_str)
    vr = verify_program(puzzle, prog, compute_diagnostics=True)
    if not vr.valid:
        raise ValueError(f"INVALID program for {puzzle.id}: {vr.error}")
    return len(prog), int(vr.peak_live_regs)


def merge_dict_sum(d1: dict, d2: dict) -> dict:
    out = {}
    keys = set(d1.keys()) | set(d2.keys())
    for k in sorted(keys):
        v1, v2 = d1.get(k), d2.get(k)
        if isinstance(v1, dict) or isinstance(v2, dict):
            out[k] = merge_dict_sum(v1 or {}, v2 or {})
        elif isinstance(v1, list) and isinstance(v2, list) and len(v1) == len(v2):
            out[k] = [
                round(a + b, 4) if isinstance(a, float) or isinstance(b, float) else int(a + b)
                for a, b in zip(v1, v2)
            ]
        elif isinstance(v1, (int, float)) or isinstance(v2, (int, float)):
            a = v1 or 0
            b = v2 or 0
            out[k] = round(a + b, 4) if isinstance(a, float) or isinstance(b, float) else int(a + b)
    return out


def agg_bucket(rows: list[dict]) -> dict:
    n = max(1, len(rows))
    t = max(1, sum(r["n_targets"] for r in rows))
    init_ops = sum(r["init_ops"] for r in rows)
    a_ops = sum(r["arm_a_ops"] for r in rows)
    b_ops = sum(r["arm_b_ops"] for r in rows)
    best_ops = sum(r["overall_best_ops"] for r in rows)
    return {
        "puzzles": len(rows),
        "targets": t,
        "init_ops": init_ops,
        "arm_a_ops": a_ops,
        "arm_a_delta": a_ops - init_ops,
        "arm_a_ops_per_p": round((a_ops - init_ops) / n, 3),
        "arm_b_ops": b_ops,
        "arm_b_delta": b_ops - init_ops,
        "arm_b_ops_per_p": round((b_ops - init_ops) / n, 3),
        "overall_best_ops": best_ops,
        "overall_best_delta": best_ops - init_ops,
        "v5_vs_v4lean_delta": b_ops - a_ops,
        "v5_vs_v4lean_per_p": round((b_ops - a_ops) / n, 3),
        "init_pk48": sum(1 for r in rows if r["init_peak"] >= 48),
        "arm_a_pk48": sum(1 for r in rows if r["arm_a_peak"] >= 48),
        "arm_b_pk48": sum(1 for r in rows if r["arm_b_peak"] >= 48),
        "overall_best_pk48": sum(1 for r in rows if r["overall_best_peak"] >= 48),
        "arm_a_strict_wins": sum(1 for r in rows if r["arm_a_ops"] < r["init_ops"]),
        "arm_b_strict_wins": sum(1 for r in rows if r["arm_b_ops"] < r["init_ops"]),
        "v5_beats_v4lean": sum(1 for r in rows if r["arm_b_ops"] < r["arm_a_ops"]),
        "v4lean_beats_v5": sum(1 for r in rows if r["arm_a_ops"] < r["arm_b_ops"]),
        "ties_v5_vs_v4lean": sum(1 for r in rows if r["arm_b_ops"] == r["arm_a_ops"]),
    }


def main() -> int:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    cohort = json.loads(COHORT_JSON.read_text(encoding="utf-8"))
    all_ids = list(cohort["all_ids"])
    bucket_by_id = {p["id"]: p["cohort_bucket"] for p in cohort["puzzles"]}
    macro_by_id = {p["id"]: p["macro_bucket"] for p in cohort["puzzles"]}

    puzzles = load_puzzles(WORKSPACE_ROOT / "data/puzzles.csv")
    init_map = load_csv_map(INIT_SNAP_CSV)
    a_map = load_csv_map(PULLED_DIR / "arm_a_v4lean.csv")
    b_map = load_csv_map(PULLED_DIR / "arm_b_v5.csv")

    a_bench = json.loads((PULLED_DIR / "arm_a_v4lean_bench.json").read_text(encoding="utf-8"))
    b_bench = json.loads((PULLED_DIR / "arm_b_v5_bench.json").read_text(encoding="utf-8"))
    pilot_stats = json.loads((PULLED_DIR / "pilot30_stats.json").read_text(encoding="utf-8"))

    a_puz_by_id = {p["id"]: p for p in a_bench.get("puzzles", [])}
    b_puz_by_id = {p["id"]: p for p in b_bench.get("puzzles", [])}

    out_a: dict[str, str] = {}
    out_b: dict[str, str] = {}
    out_best: dict[str, str] = {}
    rows: list[dict] = []

    for pid in all_ids:
        pz = puzzles[pid]
        il, ipk = verify_str(pz, init_map[pid])
        al, apk = verify_str(pz, a_map[pid])
        bl, bpk = verify_str(pz, b_map[pid])

        a_best = sorted([(al, apk, 0, a_map[pid]), (il, ipk, 1, init_map[pid])], key=lambda x: (x[0], x[1], x[2]))[0]
        b_best = sorted([(bl, bpk, 0, b_map[pid]), (il, ipk, 1, init_map[pid])], key=lambda x: (x[0], x[1], x[2]))[0]
        o_best = sorted(
            [
                (bl, bpk, 0, "arm_b_v5", b_map[pid]),
                (al, apk, 1, "arm_a_v4lean", a_map[pid]),
                (il, ipk, 2, "init", init_map[pid]),
            ],
            key=lambda x: (x[0], x[1], x[2]),
        )[0]

        out_a[pid] = a_best[3]
        out_b[pid] = b_best[3]
        out_best[pid] = o_best[4]

        pa = a_puz_by_id.get(pid, {})
        pb = b_puz_by_id.get(pid, {})
        rows.append({
            "id": pid,
            "bucket": bucket_by_id[pid],
            "macro_bucket": macro_by_id[pid],
            "n_targets": len(pz.targets),
            "init_ops": il,
            "init_peak": ipk,
            "arm_a_ops": a_best[0],
            "arm_a_peak": a_best[1],
            "arm_b_ops": b_best[0],
            "arm_b_peak": b_best[1],
            "overall_best_ops": o_best[0],
            "overall_best_peak": o_best[1],
            "overall_winner": o_best[3],
            "v5_vs_v4lean": b_best[0] - a_best[0],
            "a_wins": pa.get("warm_strict_wins", 0),
            "b_wins": pb.get("warm_strict_wins", 0),
            "b_k5_stream_wins": pb.get("k5_stream_wins", 0),
            "b_k5_stream_ops_saved": pb.get("k5_stream_ops_saved", 0),
            "b_ediv_k5_wins": pb.get("ediv_k5_wins", 0),
            "b_ediv_k5_ops_saved": pb.get("ediv_k5_ops_saved", 0),
            "b_c3_runs": pb.get("c3_runs", 0),
            "b_c3_hubs_2t": pb.get("c3_collided_hubs_2t", 0),
            "b_c3_hubs_3t": pb.get("c3_collided_hubs_3t", 0),
            "b_c3_splices_attempted": pb.get("c3_splices_attempted", 0),
            "b_c3_wins": pb.get("c3_wins", 0),
            "b_c3_ops_saved": pb.get("c3_ops_saved", 0),
            "b_soft_reg_rescues": pb.get("soft_reg_cap_rescued", 0),
            "b_k5_ms": pb.get("k5_ms", 0.0),
            "b_ediv_k5_ms": pb.get("ediv_k5_ms", 0.0),
            "b_c3_ms": pb.get("c3_ms", 0.0),
        })

    write_csv(OUT_ARM_A_CSV, all_ids, out_a)
    write_csv(OUT_ARM_B_CSV, all_ids, out_b)
    write_csv(OUT_BEST_CSV, all_ids, out_best)

    by_bucket: dict[str, list[dict]] = defaultdict(list)
    by_macro: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_bucket[r["bucket"]].append(r)
        by_macro[r["macro_bucket"]].append(r)

    overall_agg = agg_bucket(rows)
    bucket_aggs = {k: agg_bucket(v) for k, v in sorted(by_bucket.items())}
    macro_aggs = {k: agg_bucket(v) for k, v in sorted(by_macro.items())}

    a_merged = merge_dict_sum(a_bench.get("gpu0_summary", {}), a_bench.get("gpu1_summary", {}))
    b_merged = merge_dict_sum(b_bench.get("gpu0_summary", {}), b_bench.get("gpu1_summary", {}))

    quota_after = get_quota_summary()
    q_before = manifest.get("quota_before", {}).get("resources", {}).get("GPU", {}).get("used_hours")
    q_after = quota_after.get("resources", {}).get("GPU", {}).get("used_hours")
    actual_gpu_hours = round(q_after - q_before, 4) if (q_before is not None and q_after is not None) else None

    wall_a_hr = float(pilot_stats.get("wall_sec", {}).get("arm_a_v4lean_gpu", 0.0)) / 3600.0
    wall_b_hr = float(pilot_stats.get("wall_sec", {}).get("arm_b_v5_gpu", 0.0)) / 3600.0
    arm_a_ops_per_gpu_hr = round((-overall_agg["arm_a_delta"]) / wall_a_hr, 1) if wall_a_hr > 0 else None
    arm_b_ops_per_gpu_hr = round((-overall_agg["arm_b_delta"]) / wall_b_hr, 1) if wall_b_hr > 0 else None

    v5_attr = b_merged.get("v5_attribution", {})
    summary = {
        "finalized_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "task_id": "TASK-84",
        "experiment_id": "EXP-078_bm_v5_pilot30",
        "kernel_ref": manifest["workers"][0]["kernel_ref"],
        "kernel_version": manifest["workers"][0].get("version_number"),
        "unit_tests_rc": pilot_stats.get("unit_tests", {}).get("rc"),
        "unit_tests_tail": pilot_stats.get("unit_tests", {}).get("log_tail", "")[-1500:],
        "build_warnings_v5": pilot_stats.get("build_info", {}).get("bilinear_mitm_v5", {}).get("warning_count"),
        "build_warnings_v4": pilot_stats.get("build_info", {}).get("bilinear_mitm_v4", {}).get("warning_count"),
        "wall_sec": pilot_stats.get("wall_sec", {}),
        "quota_before_gpu_hr": q_before,
        "quota_after_gpu_hr": q_after,
        "actual_gpu_hours_used": actual_gpu_hours,
        "arm_a_ops_per_gpu_hr": arm_a_ops_per_gpu_hr,
        "arm_b_ops_per_gpu_hr": arm_b_ops_per_gpu_hr,
        "overall": overall_agg,
        "by_macro_bucket": macro_aggs,
        "by_bucket": bucket_aggs,
        "arm_a_merged_summary": a_merged,
        "arm_b_merged_summary": b_merged,
        "v5_attribution": v5_attr,
        "gpu_telemetry_summary": pilot_stats.get("gpu_telemetry_summary", {}),
        "per_puzzle": rows,
        "deliverables": {
            "arm_a_csv": str(OUT_ARM_A_CSV),
            "arm_b_csv": str(OUT_ARM_B_CSV),
            "best_csv": str(OUT_BEST_CSV),
        },
    }
    SUMMARY_JSON.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print("=== TASK-84 BM v5 Pilot30 Finalized (30/30 STRICTLY VERIFIED) ===")
    print(f"Overall: init={overall_agg['init_ops']} | Arm A (v4-Lean)={overall_agg['arm_a_ops']} ({overall_agg['arm_a_delta']:+d}) | "
          f"Arm B (v5)={overall_agg['arm_b_ops']} ({overall_agg['arm_b_delta']:+d}) | "
          f"v5 vs v4-Lean = {overall_agg['v5_vs_v4lean_delta']:+d} ops ({overall_agg['v5_vs_v4lean_per_p']:+.3f}/p) | "
          f"Best={overall_agg['overall_best_ops']} ({overall_agg['overall_best_delta']:+d})")
    print(f"Wins H2H: v5 beats v4-Lean={overall_agg['v5_beats_v4lean']}, ties={overall_agg['ties_v5_vs_v4lean']}, v4-Lean beats v5={overall_agg['v4lean_beats_v5']}")
    print(f"GPU hours: wall_A={wall_a_hr:.3f}h ({arm_a_ops_per_gpu_hr} ops/GPU-hr), wall_B={wall_b_hr:.3f}h ({arm_b_ops_per_gpu_hr} ops/GPU-hr), quota_delta={actual_gpu_hours}h")
    print(f"v5 Attribution: {json.dumps(v5_attr)}")
    for bk, agg in bucket_aggs.items():
        print(f"  [{bk:18s}] n={agg['puzzles']:2d} A={agg['arm_a_delta']:+4d} B={agg['arm_b_delta']:+4d} (B-A={agg['v5_vs_v4lean_delta']:+4d}) best={agg['overall_best_delta']:+4d}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
