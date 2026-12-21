#!/usr/bin/env python3
"""Finalize TASK-72 BM v4 Pilot30:
  - Strictly verify every program (init, ctrl_v3, ctrl_v3_tw8, treat_v4, treat_v4_tw8) via src.verifier
  - Build strict monotone runs/bm_v4_pilot30/bm_v4_pilot30_best.csv (with lowest peak_live_regs tie-break)
  - Compute exact causal comparison: Control (v3 -> tw8) vs Treatment (v4 -> tw8), broken down by:
      * 60b ind (15 puzzles, pk48/pk47) vs 46-60b mixed (15 puzzles)
      * Per-upgrade hit attribution: Windowed D3, K8 (D3*D2)+-D1, K9 (D2+-D2)*D1+-D1, K10 Exact-Div T*b, Soft-Reg-Cap
  - Record exact post-run Kaggle GPU quota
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

RUN_DIR = WORKSPACE_ROOT / "runs/bm_v4_pilot30"
PULLED_DIR = RUN_DIR / "pulled"
MANIFEST_PATH = RUN_DIR / "batch_manifest.json"
COHORT_JSON = RUN_DIR / "cohort30.json"
INIT_SNAP_CSV = RUN_DIR / "init_140277.csv"

OUT_BEST_CSV = RUN_DIR / "bm_v4_pilot30_best.csv"
OUT_TREAT_BEST_CSV = RUN_DIR / "bm_v4_pilot30_treat_best.csv"
OUT_CTRL_BEST_CSV = RUN_DIR / "bm_v4_pilot30_ctrl_best.csv"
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


def agg_bucket(rows: list[dict]) -> dict:
    n = max(1, len(rows))
    t = max(1, sum(r["n_targets"] for r in rows))
    init_ops = sum(r["init_ops"] for r in rows)
    v3_ops = sum(r["v3_ops"] for r in rows)
    v3_tw_ops = sum(r["ctrl_best_ops"] for r in rows)
    v4_ops = sum(r["v4_ops"] for r in rows)
    v4_tw_ops = sum(r["treat_best_ops"] for r in rows)
    best_ops = sum(r["overall_best_ops"] for r in rows)
    return {
        "puzzles": len(rows),
        "targets": t,
        "init_ops": init_ops,
        "v3_ops": v3_ops,
        "v3_delta": v3_ops - init_ops,
        "v3_ops_per_p": round((v3_ops - init_ops) / n, 3),
        "ctrl_tw8_ops": v3_tw_ops,
        "ctrl_tw8_delta": v3_tw_ops - init_ops,
        "ctrl_tw8_ops_per_p": round((v3_tw_ops - init_ops) / n, 3),
        "v4_ops": v4_ops,
        "v4_delta": v4_ops - init_ops,
        "v4_ops_per_p": round((v4_ops - init_ops) / n, 3),
        "treat_tw8_ops": v4_tw_ops,
        "treat_tw8_delta": v4_tw_ops - init_ops,
        "treat_tw8_ops_per_p": round((v4_tw_ops - init_ops) / n, 3),
        "overall_best_ops": best_ops,
        "overall_best_delta": best_ops - init_ops,
        "v4_vs_v3_raw_delta": v4_ops - v3_ops,
        "v4_vs_v3_raw_per_p": round((v4_ops - v3_ops) / n, 3),
        "v4_vs_v3_post_tw8_delta": v4_tw_ops - v3_tw_ops,
        "v4_vs_v3_post_tw8_per_p": round((v4_tw_ops - v3_tw_ops) / n, 3),
        "init_pk48": sum(1 for r in rows if r["init_peak"] >= 48),
        "v3_pk48": sum(1 for r in rows if r["v3_peak"] >= 48),
        "ctrl_tw8_pk48": sum(1 for r in rows if r["ctrl_best_peak"] >= 48),
        "v4_pk48": sum(1 for r in rows if r["v4_peak"] >= 48),
        "treat_tw8_pk48": sum(1 for r in rows if r["treat_best_peak"] >= 48),
        "overall_best_pk48": sum(1 for r in rows if r["overall_best_peak"] >= 48),
        "v3_strict_wins": sum(1 for r in rows if r["v3_ops"] < r["init_ops"]),
        "v4_strict_wins": sum(1 for r in rows if r["v4_ops"] < r["init_ops"]),
        "v4_beats_v3_raw": sum(1 for r in rows if r["v4_ops"] < r["v3_ops"]),
        "v3_beats_v4_raw": sum(1 for r in rows if r["v3_ops"] < r["v4_ops"]),
        "v4_beats_v3_post_tw8": sum(1 for r in rows if r["treat_best_ops"] < r["ctrl_best_ops"]),
        "v3_beats_v4_post_tw8": sum(1 for r in rows if r["ctrl_best_ops"] < r["treat_best_ops"]),
    }


def merge_dict_sum(d1: dict, d2: dict) -> dict:
    out = {}
    keys = set(d1.keys()) | set(d2.keys())
    for k in sorted(keys):
        v1, v2 = d1.get(k), d2.get(k)
        if isinstance(v1, dict) or isinstance(v2, dict):
            out[k] = merge_dict_sum(v1 or {}, v2 or {})
        elif isinstance(v1, (int, float)) or isinstance(v2, (int, float)):
            a = v1 or 0
            b = v2 or 0
            out[k] = round(a + b, 4) if isinstance(a, float) or isinstance(b, float) else int(a + b)
    return out


def main() -> int:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    cohort = json.loads(COHORT_JSON.read_text(encoding="utf-8"))
    all_ids = list(cohort["all_ids"])
    bucket_by_id = {p["id"]: p["cohort_bucket"] for p in cohort["puzzles"]}

    puzzles = load_puzzles(WORKSPACE_ROOT / "data/puzzles.csv")
    init_map = load_csv_map(INIT_SNAP_CSV)
    v3_map = load_csv_map(PULLED_DIR / "ctrl_v3.csv")
    v3_tw_map = load_csv_map(PULLED_DIR / "ctrl_v3_tw8.csv")
    v4_map = load_csv_map(PULLED_DIR / "treat_v4.csv")
    v4_tw_map = load_csv_map(PULLED_DIR / "treat_v4_tw8.csv")

    v3_bench = json.loads((PULLED_DIR / "ctrl_v3_bench.json").read_text(encoding="utf-8"))
    v4_bench = json.loads((PULLED_DIR / "treat_v4_bench.json").read_text(encoding="utf-8"))
    pilot_stats = json.loads((PULLED_DIR / "pilot30_stats.json").read_text(encoding="utf-8"))

    v4_puz_by_id = {p["id"]: p for p in v4_bench.get("puzzles", [])}
    v3_puz_by_id = {p["id"]: p for p in v3_bench.get("puzzles", [])}

    out_best: dict[str, str] = {}
    out_ctrl: dict[str, str] = {}
    out_treat: dict[str, str] = {}
    rows: list[dict] = []

    for pid in all_ids:
        pz = puzzles[pid]
        il, ipk = verify_str(pz, init_map[pid])
        v3l, v3pk = verify_str(pz, v3_map[pid])
        v3tl, v3tpk = verify_str(pz, v3_tw_map[pid])
        v4l, v4pk = verify_str(pz, v4_map[pid])
        v4tl, v4tpk = verify_str(pz, v4_tw_map[pid])

        # Monotone per-arm with peak_live_regs tie-break
        c_bm = sorted([(v3l, v3pk, 0, v3_map[pid]), (il, ipk, 1, init_map[pid])], key=lambda x: (x[0], x[1], x[2]))[0]
        c_all = sorted([(v3tl, v3tpk, 0, v3_tw_map[pid]), (v3l, v3pk, 1, v3_map[pid]), (il, ipk, 2, init_map[pid])], key=lambda x: (x[0], x[1], x[2]))[0]
        t_bm = sorted([(v4l, v4pk, 0, v4_map[pid]), (il, ipk, 1, init_map[pid])], key=lambda x: (x[0], x[1], x[2]))[0]
        t_all = sorted([(v4tl, v4tpk, 0, v4_tw_map[pid]), (v4l, v4pk, 1, v4_map[pid]), (il, ipk, 2, init_map[pid])], key=lambda x: (x[0], x[1], x[2]))[0]
        o_all = sorted(
            [
                (v4tl, v4tpk, 0, "v4_tw8", v4_tw_map[pid]),
                (v4l, v4pk, 1, "v4", v4_map[pid]),
                (v3tl, v3tpk, 2, "v3_tw8", v3_tw_map[pid]),
                (v3l, v3pk, 3, "v3", v3_map[pid]),
                (il, ipk, 4, "init", init_map[pid]),
            ],
            key=lambda x: (x[0], x[1], x[2]),
        )[0]

        out_ctrl[pid] = c_all[3]
        out_treat[pid] = t_all[3]
        out_best[pid] = o_all[4]

        vp4 = v4_puz_by_id.get(pid, {})
        vp3 = v3_puz_by_id.get(pid, {})
        rows.append({
            "id": pid,
            "bucket": bucket_by_id[pid],
            "n_targets": len(pz.targets),
            "init_ops": il,
            "init_peak": ipk,
            "v3_ops": c_bm[0],
            "v3_peak": c_bm[1],
            "ctrl_best_ops": c_all[0],
            "ctrl_best_peak": c_all[1],
            "v4_ops": t_bm[0],
            "v4_peak": t_bm[1],
            "treat_best_ops": t_all[0],
            "treat_best_peak": t_all[1],
            "overall_best_ops": o_all[0],
            "overall_best_peak": o_all[1],
            "overall_best_src": o_all[3],
            "v3_delta": c_bm[0] - il,
            "v4_delta": t_bm[0] - il,
            "v4_vs_v3_raw": t_bm[0] - c_bm[0],
            "v4_vs_v3_post_tw8": t_all[0] - c_all[0],
            "v3_d3_builds": vp3.get("d3_builds", 0),
            "v4_d3_builds": vp4.get("d3_builds", 0),
            "v4_win_d3_wins": vp4.get("win_d3_wins", 0),
            "v4_k8_wins": vp4.get("k8_wins", 0),
            "v4_k9_wins": vp4.get("k9_wins", 0),
            "v4_k10_wins": vp4.get("k10_wins", 0),
            "v4_soft_att": vp4.get("soft_att", 0),
            "v4_soft_wins": vp4.get("soft_wins", 0),
            "v4_soft_topo": vp4.get("soft_topo", 0),
            "v4_soft_remat": vp4.get("soft_remat", 0),
        })

    write_csv(OUT_CTRL_BEST_CSV, all_ids, out_ctrl)
    write_csv(OUT_TREAT_BEST_CSV, all_ids, out_treat)
    write_csv(OUT_BEST_CSV, all_ids, out_best)

    quota_after = get_quota_summary()
    q_before = (manifest.get("quota_before") or {}).get("resources", {}).get("GPU", {})
    q_after = (quota_after.get("resources") or {}).get("GPU", {})
    quota_delta_h = round(q_after.get("used_hours", 0.0) - q_before.get("used_hours", 0.0), 3)

    v3_sum_merged = merge_dict_sum(v3_bench.get("gpu0_summary", {}), v3_bench.get("gpu1_summary", {}))
    v4_sum_merged = merge_dict_sum(v4_bench.get("gpu0_summary", {}), v4_bench.get("gpu1_summary", {}))

    summary = {
        "finalized_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "all_30_verified": True,
        "zero_regressions": all(r["overall_best_ops"] <= r["init_ops"] for r in rows),
        "quota": {
            "before": q_before,
            "after": q_after,
            "delta_used_hours": quota_delta_h,
        },
        "build_warnings_v4": (pilot_stats.get("build_info") or {}).get("bilinear_mitm_v4", {}).get("warning_count"),
        "unit_tests_rc": (pilot_stats.get("unit_tests") or {}).get("rc"),
        "wall_sec": pilot_stats.get("wall_sec"),
        "buckets": {
            "all_30": agg_bucket(rows),
            "60b_ind": agg_bucket([r for r in rows if r["bucket"] == "60b_ind"]),
            "46_60b_mixed": agg_bucket([r for r in rows if r["bucket"] == "46_60b_mixed"]),
        },
        "v3_summary": v3_sum_merged,
        "v4_summary": v4_sum_merged,
        "gpu_telemetry": pilot_stats.get("gpu_telemetry_summary"),
        "per_puzzle": rows,
    }
    SUMMARY_JSON.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    b_all = summary["buckets"]["all_30"]
    b_ind = summary["buckets"]["60b_ind"]
    b_mix = summary["buckets"]["46_60b_mixed"]
    print(f"[FINALIZE OK] 30/30 VERIFIED | zero_regressions={summary['zero_regressions']} | GPU quota delta={quota_delta_h}h")
    print(f"  ALL 30:       v3={b_all['v3_delta']} ({b_all['v3_ops_per_p']}/p) -> +tw8={b_all['ctrl_tw8_delta']} | "
          f"v4={b_all['v4_delta']} ({b_all['v4_ops_per_p']}/p) -> +tw8={b_all['treat_tw8_delta']} | best={b_all['overall_best_delta']}")
    print(f"  60b ind (15): v3={b_ind['v3_delta']} ({b_ind['v3_ops_per_p']}/p) -> +tw8={b_ind['ctrl_tw8_delta']} ({b_ind['ctrl_tw8_ops_per_p']}/p) | "
          f"v4={b_ind['v4_delta']} ({b_ind['v4_ops_per_p']}/p) -> +tw8={b_ind['treat_tw8_delta']} ({b_ind['treat_tw8_ops_per_p']}/p)")
    print(f"  46-60b mix:   v3={b_mix['v3_delta']} ({b_mix['v3_ops_per_p']}/p) -> +tw8={b_mix['ctrl_tw8_delta']} ({b_mix['ctrl_tw8_ops_per_p']}/p) | "
          f"v4={b_mix['v4_delta']} ({b_mix['v4_ops_per_p']}/p) -> +tw8={b_mix['treat_tw8_delta']} ({b_mix['treat_tw8_ops_per_p']}/p)")
    print(f"  v4_attribution: {json.dumps(v4_sum_merged.get('v4_attribution', {}))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
