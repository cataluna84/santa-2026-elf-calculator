#!/usr/bin/env python3
"""Finalize TASK-80 (Wave 20 Multi-Basin Cold Reseeding 20-puzzle 56-60b ind+mix pilot):
  - Strictly verify EVERY stage program (warm_139865, C0, C1, C2, C0*, C1*, TW9_A, TW9_B) via src.verifier
  - Build strict monotone runs/kaggle_cold_basin_v2_bm4_v9_pilot20/cold_basin_pilot20_best.csv
    across {warm_139865, C0*, C1*, C2, TW9_A, TW9_B} with exact (length, peak_live_regs) tie-breaking
  - Compute exact causal attribution table, outright cold wins, pk48 delta, elite diversity,
    GPU quota delta, ops/GPU-hr, and explicit GO/NO-GO gate verdict
  - Compare read-only against live store/best/
  - NEVER modifies store/ or submissions/.
"""

from __future__ import annotations

import csv
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from kaggle_ops.common import WORKSPACE_ROOT, get_quota_summary
from src.verifier import load_puzzles, verify_program

csv.field_size_limit(16 * 1024 * 1024)

RUN_DIR = WORKSPACE_ROOT / "runs/kaggle_cold_basin_v2_bm4_v9_pilot20"
MANIFEST_PATH = RUN_DIR / "batch_manifest.json"
INIT_SNAP_CSV = RUN_DIR / "init_139865.csv"
COHORT_JSON = RUN_DIR / "pilot20_cohort.json"
STORE_BEST_DIR = WORKSPACE_ROOT / "store/best"

OUT_BEST_CSV = RUN_DIR / "cold_basin_pilot20_best.csv"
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


def verify_str(puzzle, prog_str: str) -> tuple[int, int, int]:
    prog = json.loads(prog_str)
    res = verify_program(puzzle, prog, compute_diagnostics=True)
    if not res.valid:
        raise ValueError(f"Invalid program for {puzzle.id}: {res.error}")
    return len(prog), int(res.peak_live_regs), len(prog_str.encode("utf-8"))


def agg_group(rows: list[dict], key_fn) -> dict:
    groups = defaultdict(lambda: {
        "puzzles": 0, "targets": 0,
        "warm_ops": 0, "c0_ops": 0, "c1_ops": 0, "c2_ops": 0,
        "c0s_ops": 0, "c1s_ops": 0, "best_cold_ops": 0,
        "tw9_a_ops": 0, "tw9_b_ops": 0, "best_ops": 0,
        "live_store_ops": 0, "live_merged_ops": 0,
        "warm_pk48": 0, "c0_pk48": 0, "c0s_pk48": 0, "c1s_pk48": 0,
        "tw9_a_pk48": 0, "tw9_b_pk48": 0, "best_pk48": 0,
        "outright_cold_wins": 0, "outright_cold_ties": 0,
        "tw9_a_wins_vs_warm": 0, "tw9_b_wins_vs_warm": 0,
        "best_wins": 0, "lower_peak_ties": 0,
        "c0_to_c0s_saved": 0, "c1_to_c1s_saved": 0,
    })
    for r in rows:
        g = groups[key_fn(r)]
        g["puzzles"] += 1
        g["targets"] += r["n_targets"]
        g["warm_ops"] += r["warm_ops"]
        g["c0_ops"] += r["c0_ops"]
        g["c1_ops"] += r["c1_ops"]
        g["c2_ops"] += r["c2_ops"]
        g["c0s_ops"] += r["c0s_ops"]
        g["c1s_ops"] += r["c1s_ops"]
        g["best_cold_ops"] += r["best_cold_ops"]
        g["tw9_a_ops"] += r["tw9_a_ops"]
        g["tw9_b_ops"] += r["tw9_b_ops"]
        g["best_ops"] += r["best_ops"]
        g["live_store_ops"] += r["live_store_ops"]
        g["live_merged_ops"] += r["live_merged_ops"]
        g["warm_pk48"] += 1 if r["warm_peak"] >= 48 else 0
        g["c0_pk48"] += 1 if r["c0_peak"] >= 48 else 0
        g["c0s_pk48"] += 1 if r["c0s_peak"] >= 48 else 0
        g["c1s_pk48"] += 1 if r["c1s_peak"] >= 48 else 0
        g["tw9_a_pk48"] += 1 if r["tw9_a_peak"] >= 48 else 0
        g["tw9_b_pk48"] += 1 if r["tw9_b_peak"] >= 48 else 0
        g["best_pk48"] += 1 if r["best_peak"] >= 48 else 0
        g["outright_cold_wins"] += 1 if r["best_cold_ops"] < r["warm_ops"] else 0
        g["outright_cold_ties"] += 1 if r["best_cold_ops"] == r["warm_ops"] else 0
        g["tw9_a_wins_vs_warm"] += 1 if r["tw9_a_ops"] < r["warm_ops"] else 0
        g["tw9_b_wins_vs_warm"] += 1 if r["tw9_b_ops"] < r["warm_ops"] else 0
        g["best_wins"] += 1 if r["best_ops"] < r["warm_ops"] else 0
        g["lower_peak_ties"] += 1 if (r["best_ops"] == r["warm_ops"] and r["best_peak"] < r["warm_peak"]) else 0
        g["c0_to_c0s_saved"] += r["c0_ops"] - r["c0s_ops"]
        g["c1_to_c1s_saved"] += r["c1_ops"] - r["c1s_ops"]

    out = {}
    for k, g in sorted(groups.items()):
        t = max(1, g["targets"])
        p = max(1, g["puzzles"])
        out[k] = {
            **g,
            "gap_c0_vs_warm": g["c0_ops"] - g["warm_ops"],
            "gap_c0s_vs_warm": g["c0s_ops"] - g["warm_ops"],
            "gap_c1s_vs_warm": g["c1s_ops"] - g["warm_ops"],
            "gap_best_cold_vs_warm": g["best_cold_ops"] - g["warm_ops"],
            "delta_tw9_a_vs_warm": g["tw9_a_ops"] - g["warm_ops"],
            "delta_best_vs_warm": g["best_ops"] - g["warm_ops"],
            "ops_per_p_best": round((g["best_ops"] - g["warm_ops"]) / p, 3),
            "warm_ops_per_t": round(g["warm_ops"] / t, 4),
            "best_ops_per_t": round(g["best_ops"] / t, 4),
            "net_merge_vs_live": g["live_merged_ops"] - g["live_store_ops"],
        }
    return out


def main() -> int:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    cohort = json.loads(COHORT_JSON.read_text(encoding="utf-8"))
    all_ids = sorted(cohort["all_ids"])

    puzzles = load_puzzles(str(WORKSPACE_ROOT / "data/puzzles.csv"))
    meta = json.loads((WORKSPACE_ROOT / "benchmarks/scored_metadata.json").read_text(encoding="utf-8"))["puzzles"]
    warm_map = load_csv_map(INIT_SNAP_CSV)
    live_store_map = load_store_map_readonly(all_ids)

    w = manifest["workers"][0]
    pdir = Path(w.get("pulled_dir") or (RUN_DIR / "pulled/shard_00"))
    c0_map = load_csv_map(pdir / "pilot20_c0.csv")
    c1_map = load_csv_map(pdir / "pilot20_c1.csv")
    c2_map = load_csv_map(pdir / "pilot20_c2.csv")
    c0s_map = load_csv_map(pdir / "pilot20_c0_star.csv")
    c1s_map = load_csv_map(pdir / "pilot20_c1_star.csv")
    tw9_a_map = load_csv_map(pdir / "pilot20_tw9_a.csv")
    tw9_b_map = load_csv_map(pdir / "pilot20_tw9_b.csv")

    stats = json.loads((pdir / "pilot20_stats.json").read_text(encoding="utf-8")) if (pdir / "pilot20_stats.json").is_file() else {}

    out_best_map: dict[str, str] = {}
    rows: list[dict] = []

    for pid in all_ids:
        pz = puzzles[pid]
        max_bits = max(int(t).bit_length() for t in pz.targets)
        fam = meta[pid]["predicted_family"]
        band = meta[pid]["ceiling_band"]

        warm_len, warm_pk, _ = verify_str(pz, warm_map[pid])
        c0_len, c0_pk, _ = verify_str(pz, c0_map[pid])
        c1_len, c1_pk, _ = verify_str(pz, c1_map[pid])
        c2_len, c2_pk, _ = verify_str(pz, c2_map[pid])
        c0s_len, c0s_pk, _ = verify_str(pz, c0s_map[pid])
        c1s_len, c1s_pk, _ = verify_str(pz, c1s_map[pid])
        twa_len, twa_pk, _ = verify_str(pz, tw9_a_map[pid])
        twb_len, twb_pk, _ = verify_str(pz, tw9_b_map[pid])
        live_prog = live_store_map.get(pid, warm_map[pid])
        live_len, live_pk, _ = verify_str(pz, live_prog)

        # Best cold basin: min(C0*, C1*) with peak tie-break
        cold_cands = [
            (c0s_len, c0s_pk, 0, "c0_star"),
            (c1s_len, c1s_pk, 1, "c1_star"),
        ]
        cold_cands.sort(key=lambda x: (x[0], x[1], x[2]))
        bcold_len, bcold_pk, _, bcold_src = cold_cands[0]

        # Monotone best across {warm_139865, C0*, C1*, C2, TW9_A, TW9_B} (tie-break by strictly lower peak_live_regs)
        best_cands = [
            (twa_len, twa_pk, 0, "tw9_a", tw9_a_map[pid]),
            (twb_len, twb_pk, 1, "tw9_b", tw9_b_map[pid]),
            (c0s_len, c0s_pk, 2, "c0_star", c0s_map[pid]),
            (c1s_len, c1s_pk, 3, "c1_star", c1s_map[pid]),
            (c2_len, c2_pk, 4, "c2", c2_map[pid]),
            (warm_len, warm_pk, 5, "warm_139865", warm_map[pid]),
        ]
        best_cands.sort(key=lambda x: (x[0], x[1], x[2]))
        best_len, best_pk, _, best_src, best_prog = best_cands[0]
        out_best_map[pid] = best_prog

        live_cands = [
            (best_len, best_pk, 0, best_prog),
            (live_len, live_pk, 1, live_prog),
        ]
        live_cands.sort(key=lambda x: (x[0], x[1], x[2]))
        lm_len, lm_pk, _, _ = live_cands[0]

        rows.append({
            "id": pid,
            "family": fam,
            "ceiling_band": band,
            "max_bits": max_bits,
            "n_targets": len(pz.targets),
            "warm_ops": warm_len,
            "warm_peak": warm_pk,
            "c0_ops": c0_len,
            "c0_peak": c0_pk,
            "c1_ops": c1_len,
            "c1_peak": c1_pk,
            "c2_ops": c2_len,
            "c2_peak": c2_pk,
            "c0s_ops": c0s_len,
            "c0s_peak": c0s_pk,
            "c1s_ops": c1s_len,
            "c1s_peak": c1s_pk,
            "best_cold_ops": bcold_len,
            "best_cold_peak": bcold_pk,
            "best_cold_src": bcold_src,
            "outright_cold_win": bcold_len < warm_len,
            "tw9_a_ops": twa_len,
            "tw9_a_peak": twa_pk,
            "tw9_b_ops": twb_len,
            "tw9_b_peak": twb_pk,
            "best_ops": best_len,
            "best_peak": best_pk,
            "best_src": best_src if (best_len < warm_len or best_pk < warm_pk) else "warm_139865",
            "delta_best_vs_warm": best_len - warm_len,
            "delta_tw9_a_vs_warm": twa_len - warm_len,
            "delta_tw9_b_vs_warm": twb_len - warm_len,
            "delta_cold_vs_warm": bcold_len - warm_len,
            "distinct_c0_c1": c0_map[pid] != c1_map[pid],
            "distinct_c0_c2": c0_map[pid] != c2_map[pid],
            "distinct_c1_c2": c1_map[pid] != c2_map[pid],
            "live_store_ops": live_len,
            "live_store_peak": live_pk,
            "live_merged_ops": lm_len,
            "live_merged_peak": lm_pk,
            "net_merge_vs_live": lm_len - live_len,
        })

    write_csv(OUT_BEST_CSV, all_ids, out_best_map)

    quota_after = get_quota_summary()
    q_before = (manifest.get("quota_before") or {}).get("resources", {}).get("GPU", {})
    q_after = (quota_after.get("resources") or {}).get("GPU", {})
    quota_delta_h = round(q_after.get("used_hours", 0.0) - q_before.get("used_hours", 0.0), 3)

    overall = agg_group(rows, lambda r: f"all_{len(rows)}")[f"all_{len(rows)}"]
    by_family = agg_group(rows, lambda r: r["family"])
    by_pk_group = agg_group(rows, lambda r: "pk48" if r["warm_peak"] >= 48 else "pk_le47")

    # Causal attribution: what did each stage contribute?
    monotone_after_cold = sum(min(r["warm_ops"], r["best_cold_ops"], r["c2_ops"]) for r in rows)
    monotone_after_twa = sum(min(r["warm_ops"], r["best_cold_ops"], r["c2_ops"], r["tw9_a_ops"]) for r in rows)
    monotone_final = overall["best_ops"]
    twa_only_monotone = sum(min(r["warm_ops"], r["tw9_a_ops"]) for r in rows)
    twb_only_monotone = sum(min(r["warm_ops"], r["tw9_b_ops"]) for r in rows)

    net_delta = overall["delta_best_vs_warm"]
    outright_cold_wins = overall["outright_cold_wins"]
    wall_h = round(((stats.get("wall_sec") or {}).get("total_elapsed", 0.0) or 0.0) / 3600.0, 4)
    gpu_h_eff = quota_delta_h if quota_delta_h > 0 else wall_h
    ops_per_gpu_hr = round((-net_delta) / gpu_h_eff, 2) if gpu_h_eff > 0 else 0.0

    # Explicit TASK-80 GO/NO-GO Gate:
    # STRONG GO: <= -25 net ops (>= 55 ops/GPU-hr) OR >= 3 outright cold wins (min(C0*, C1*) < warm)
    # CONDITIONAL GO: -12 .. -24 net ops
    # NO-GO: > -12 net ops
    if net_delta <= -25 or outright_cold_wins >= 3:
        verdict = "STRONG_GO"
    elif net_delta <= -12:
        verdict = "CONDITIONAL_GO"
    else:
        verdict = "NO_GO"

    win_src_counts = dict(sorted(Counter(r["best_src"] for r in rows if r["delta_best_vs_warm"] < 0).items()))

    summary = {
        "finalized_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "verdict": verdict,
        "verdict_criteria": {
            "net_delta_ops": net_delta,
            "outright_cold_wins": outright_cold_wins,
            "gpu_hours_quota": quota_delta_h,
            "gpu_hours_wall": wall_h,
            "ops_per_gpu_hr": ops_per_gpu_hr,
            "strong_go_rule": "net_delta <= -25 OR outright_cold_wins >= 3",
            "conditional_go_rule": "-24 <= net_delta <= -12",
            "no_go_rule": "net_delta > -12",
        },
        "artifacts": {
            "init_snap_csv": str(INIT_SNAP_CSV.relative_to(WORKSPACE_ROOT)),
            "best_csv": str(OUT_BEST_CSV.relative_to(WORKSPACE_ROOT)),
            "pulled_dir": str(pdir.relative_to(WORKSPACE_ROOT)),
        },
        "quota": {
            "before": q_before,
            "after": q_after,
            "delta_used_hours": quota_delta_h,
        },
        "remote_build_and_tests": {
            "build_info": stats.get("build_info"),
            "unit_tests": stats.get("unit_tests"),
            "wall_sec": stats.get("wall_sec"),
            "all_rcs": stats.get("all_rcs"),
            "gpu_telemetry_summary": stats.get("gpu_telemetry_summary"),
        },
        "elite_diversity": {
            "distinct_c0_c1": sum(1 for r in rows if r["distinct_c0_c1"]),
            "distinct_c0_c2": sum(1 for r in rows if r["distinct_c0_c2"]),
            "distinct_c1_c2": sum(1 for r in rows if r["distinct_c1_c2"]),
            "all_3_distinct": sum(1 for r in rows if r["distinct_c0_c1"] and r["distinct_c0_c2"] and r["distinct_c1_c2"]),
        },
        "causal_attribution": {
            "warm_ops": overall["warm_ops"],
            "c0_raw_ops": overall["c0_ops"],
            "c1_raw_ops": overall["c1_ops"],
            "c2_raw_ops": overall["c2_ops"],
            "c0_star_raw_ops": overall["c0s_ops"],
            "c1_star_raw_ops": overall["c1s_ops"],
            "best_cold_raw_ops": overall["best_cold_ops"],
            "monotone_warm_plus_cold_ops": monotone_after_cold,
            "delta_outright_cold_only": monotone_after_cold - overall["warm_ops"],
            "twa_only_monotone_ops": twa_only_monotone,
            "delta_twa_only": twa_only_monotone - overall["warm_ops"],
            "twb_only_monotone_ops": twb_only_monotone,
            "delta_twb_only": twb_only_monotone - overall["warm_ops"],
            "monotone_after_twa_ops": monotone_after_twa,
            "delta_twb_extra_over_twa_and_cold": monotone_final - monotone_after_twa,
            "monotone_final_ops": monotone_final,
            "delta_final": net_delta,
            "win_src_counts": win_src_counts,
        },
        "overall": overall,
        "by_family": by_family,
        "by_pk_group": by_pk_group,
        "peak_distributions": {
            "warm": dict(sorted(Counter(r["warm_peak"] for r in rows).items())),
            "c0": dict(sorted(Counter(r["c0_peak"] for r in rows).items())),
            "c0_star": dict(sorted(Counter(r["c0s_peak"] for r in rows).items())),
            "c1_star": dict(sorted(Counter(r["c1s_peak"] for r in rows).items())),
            "best": dict(sorted(Counter(r["best_peak"] for r in rows).items())),
        },
        "stage2a_bm4_summary": stats.get("stage2a_bm4_summary"),
        "stage2b_bm4_summary": stats.get("stage2b_bm4_summary"),
        "stage3_tw9_a_summary": (stats.get("stage3_tw9_a") or {}).get("summary"),
        "stage3_tw9_b_summary": (stats.get("stage3_tw9_b") or {}).get("summary"),
        "per_puzzle": rows,
    }
    SUMMARY_JSON.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print(
        f"[FINALIZED {len(rows)}/{len(rows)} VALID] VERDICT={verdict}\n"
        f"  warm={overall['warm_ops']} (pk48={overall['warm_pk48']}) -> best={overall['best_ops']} "
        f"(delta={net_delta}, wins={overall['best_wins']}/20, lower_pk_ties={overall['lower_peak_ties']}, pk48={overall['best_pk48']})\n"
        f"  Cold basins: C0={overall['c0_ops']} (pk<=44:{sum(1 for r in rows if r['c0_peak']<=44)}/20) -> C0*={overall['c0s_ops']} (saved {overall['c0_to_c0s_saved']}) | "
        f"C1={overall['c1_ops']} -> C1*={overall['c1s_ops']} (saved {overall['c1_to_c1s_saved']}) | C2={overall['c2_ops']}\n"
        f"  Outright cold wins (min(C0*,C1*) < warm): {outright_cold_wins}/20 (ties={overall['outright_cold_ties']}, delta={monotone_after_cold - overall['warm_ops']})\n"
        f"  TW9_A monotone delta={twa_only_monotone - overall['warm_ops']} | TW9_B monotone delta={twb_only_monotone - overall['warm_ops']} | "
        f"TW9_B extra over warm+cold+TW9_A={monotone_final - monotone_after_twa}\n"
        f"  Win sources: {win_src_counts} | Elite diversity (all 3 distinct): {summary['elite_diversity']['all_3_distinct']}/20\n"
        f"  GPU quota: {q_before.get('used_hours')}h -> {q_after.get('used_hours')}h (delta=+{quota_delta_h}h, wall={wall_h}h) => {ops_per_gpu_hr} ops/GPU-hr",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
