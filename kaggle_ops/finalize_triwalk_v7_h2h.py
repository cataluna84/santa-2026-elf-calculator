#!/usr/bin/env python3
"""Finalize and analyze the 60-puzzle strict matched Triwalk v7 vs v6 head-to-head.
Monotone-merges (init_141439, v6_control, v7_exact_d2) into
runs/triwalk_v7/triwalk_v7_bench60_best.csv (never writes to store/ or submissions/),
computes full per-stratum & Move 17 telemetry, and writes runs/triwalk_v7/h2h_analysis.json.
"""

from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

WORKSPACE_ROOT = Path("/home/cataluna84/Documents/Workspace/santa_2026_kaggle")
sys.path.insert(0, str(WORKSPACE_ROOT))

from src.verifier import load_puzzles, verify_program

csv.field_size_limit(16 * 1024 * 1024)

RUN_DIR = WORKSPACE_ROOT / "runs/triwalk_v7"
MANIFEST_PATH = RUN_DIR / "batch_manifest.json"
META_PATH = RUN_DIR / "bench60_meta.json"
INIT_PATH = RUN_DIR / "init_141439.csv"
BEST_CSV = RUN_DIR / "triwalk_v7_bench60_best.csv"
ANALYSIS_JSON = RUN_DIR / "h2h_analysis.json"


def load_csv_map(path: Path) -> Dict[str, str]:
    out: Dict[str, str] = {}
    with path.open("r", encoding="utf-8", newline="") as f:
        r = csv.reader(f)
        hdr = next(r, None)
        if hdr != ["id", "program"]:
            raise ValueError(f"Unexpected CSV header in {path}: {hdr}")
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


def main() -> int:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    meta_list: List[dict] = json.loads(META_PATH.read_text(encoding="utf-8"))
    meta_by_id = {r["id"]: r for r in meta_list}
    all_ids = [r["id"] for r in meta_list]

    puzzles = load_puzzles(WORKSPACE_ROOT / "data/puzzles.csv")
    init_map = load_csv_map(INIT_PATH)

    v6_map: Dict[str, str] = {}
    v7_map: Dict[str, str] = {}
    shard_summaries: List[dict] = []

    agg_v6_moves = 0
    agg_v7_moves = 0
    agg_v6_mps_num = 0.0
    agg_v6_mps_den = 0.0
    agg_v7_mps_num = 0.0
    agg_v7_mps_den = 0.0
    ed2_stats = defaultdict(int)
    v6_moves_by_band = defaultdict(lambda: {"moves": 0, "puzzles": 0, "mps_weighted": 0.0})
    v7_moves_by_band = defaultdict(lambda: {"moves": 0, "puzzles": 0, "mps_weighted": 0.0})

    for w in manifest["workers"]:
        si = int(w["shard_index"])
        pdir = Path(w.get("pulled_dir") or (RUN_DIR / f"remote_shard_{si:02d}"))
        v6_f = find_file(pdir, "v6_control.csv")
        v7_f = find_file(pdir, "v7_exact_d2.csv")
        sum_f = find_file(pdir, "shard_summary.json")
        if v6_f is None or v7_f is None or sum_f is None:
            raise FileNotFoundError(f"Missing outputs in {pdir}: v6={v6_f} v7={v7_f} sum={sum_f}")
        v6_map.update(load_csv_map(v6_f))
        v7_map.update(load_csv_map(v7_f))
        ss = json.loads(sum_f.read_text(encoding="utf-8"))
        shard_summaries.append(ss)

        for tag in ("lt56", "ge56"):
            s6 = ss.get("v6_summaries", {}).get(tag)
            if s6:
                n_p = int(s6.get("puzzles", 0))
                mps = float(s6.get("moves_per_sec_per_thread", 0.0))
                agg_v6_moves += int(s6.get("total_moves", 0))
                agg_v6_mps_num += mps * n_p
                agg_v6_mps_den += n_p
                v6_moves_by_band[tag]["moves"] += int(s6.get("total_moves", 0))
                v6_moves_by_band[tag]["puzzles"] += n_p
                v6_moves_by_band[tag]["mps_weighted"] += mps * n_p
            s7 = ss.get("v7_summaries", {}).get(tag)
            if s7:
                n_p = int(s7.get("puzzles", 0))
                mps = float(s7.get("moves_per_sec_per_thread", 0.0))
                agg_v7_moves += int(s7.get("total_moves", 0))
                agg_v7_mps_num += mps * n_p
                agg_v7_mps_den += n_p
                v7_moves_by_band[tag]["moves"] += int(s7.get("total_moves", 0))
                v7_moves_by_band[tag]["puzzles"] += n_p
                v7_moves_by_band[tag]["mps_weighted"] += mps * n_p
                for k in (
                    "exact_d2_tries",
                    "exact_d2_hits_17a",
                    "exact_d2_hits_17b",
                    "exact_d2_hits_17c",
                    "exact_d2_accepts",
                    "exact_d2_improves",
                ):
                    ed2_stats[k] += int(s7.get(k, 0))
                    ed2_stats[f"{tag}_{k}"] += int(s7.get(k, 0))

    assert len(v6_map) == 60 and len(v7_map) == 60, f"Expected 60 rows, got v6={len(v6_map)} v7={len(v7_map)}"

    rows_out = []
    per_puzzle = []
    strata_agg: Dict[str, Dict[str, Any]] = defaultdict(lambda: {
        "puzzles": 0, "targets": 0,
        "init_ops": 0, "v6_ops": 0, "v7_ops": 0, "best_ops": 0,
        "init_pk48": 0, "v6_pk48": 0, "v7_pk48": 0, "best_pk48": 0,
        "v7_wins": 0, "v6_wins": 0, "ties": 0,
        "v7_improved_vs_init": 0, "v6_improved_vs_init": 0,
    })

    for pid in all_ids:
        pz = puzzles[pid]
        m = meta_by_id[pid]
        st = m["stratum"]

        vr_i = verify_program(pz, init_map[pid], program_json=init_map[pid])
        vr_6 = verify_program(pz, v6_map[pid], program_json=v6_map[pid])
        vr_7 = verify_program(pz, v7_map[pid], program_json=v7_map[pid])
        assert vr_i.valid, f"init invalid on {pid}: {vr_i.error}"
        assert vr_6.valid, f"v6 invalid on {pid}: {vr_6.error}"
        assert vr_7.valid, f"v7 invalid on {pid}: {vr_7.error}"
        assert vr_6.length <= vr_i.length, f"v6 regressed on {pid}: {vr_6.length} > {vr_i.length}"
        assert vr_7.length <= vr_i.length, f"v7 regressed on {pid}: {vr_7.length} > {vr_i.length}"

        # Monotone best (length first, then lower peak_live_regs)
        cands = [
            ("init", vr_i.length, vr_i.peak_live_regs, init_map[pid]),
            ("v6", vr_6.length, vr_6.peak_live_regs, v6_map[pid]),
            ("v7", vr_7.length, vr_7.peak_live_regs, v7_map[pid]),
        ]
        cands.sort(key=lambda x: (x[1], x[2]))
        winner, best_len, best_pk, best_prog = cands[0]
        rows_out.append((pid, best_prog))

        per_puzzle.append({
            "id": pid,
            "stratum": st,
            "family": m["family"],
            "bits": m["bits"],
            "n_targets": m["n_targets"],
            "init_ops": vr_i.length,
            "v6_ops": vr_6.length,
            "v7_ops": vr_7.length,
            "best_ops": best_len,
            "v6_delta": vr_6.length - vr_i.length,
            "v7_delta": vr_7.length - vr_i.length,
            "v7_vs_v6": vr_7.length - vr_6.length,
            "init_peak": vr_i.peak_live_regs,
            "v6_peak": vr_6.peak_live_regs,
            "v7_peak": vr_7.peak_live_regs,
            "best_peak": best_pk,
            "winner": winner,
        })

        sa = strata_agg[st]
        sa["puzzles"] += 1
        sa["targets"] += m["n_targets"]
        sa["init_ops"] += vr_i.length
        sa["v6_ops"] += vr_6.length
        sa["v7_ops"] += vr_7.length
        sa["best_ops"] += best_len
        if vr_i.peak_live_regs == 48: sa["init_pk48"] += 1
        if vr_6.peak_live_regs == 48: sa["v6_pk48"] += 1
        if vr_7.peak_live_regs == 48: sa["v7_pk48"] += 1
        if best_pk == 48: sa["best_pk48"] += 1
        if vr_7.length < vr_6.length: sa["v7_wins"] += 1
        elif vr_6.length < vr_7.length: sa["v6_wins"] += 1
        else: sa["ties"] += 1
        if vr_7.length < vr_i.length: sa["v7_improved_vs_init"] += 1
        if vr_6.length < vr_i.length: sa["v6_improved_vs_init"] += 1

    with BEST_CSV.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["id", "program"])
        w.writerows(rows_out)

    tot_init = sum(r["init_ops"] for r in per_puzzle)
    tot_v6 = sum(r["v6_ops"] for r in per_puzzle)
    tot_v7 = sum(r["v7_ops"] for r in per_puzzle)
    tot_best = sum(r["best_ops"] for r in per_puzzle)
    tot_init_pk48 = sum(1 for r in per_puzzle if r["init_peak"] == 48)
    tot_v6_pk48 = sum(1 for r in per_puzzle if r["v6_peak"] == 48)
    tot_v7_pk48 = sum(1 for r in per_puzzle if r["v7_peak"] == 48)
    tot_best_pk48 = sum(1 for r in per_puzzle if r["best_peak"] == 48)

    v6_mps = agg_v6_mps_num / max(1.0, agg_v6_mps_den)
    v7_mps = agg_v7_mps_num / max(1.0, agg_v7_mps_den)
    q_before = manifest.get("quota_before", {}).get("resources", {}).get("GPU", {}).get("used_hours", 0.0)
    q_after = manifest.get("quota_after", {}).get("resources", {}).get("GPU", {}).get("used_hours", q_before)

    analysis = {
        "total_puzzles": len(per_puzzle),
        "init_ops": tot_init,
        "v6_ops": tot_v6,
        "v6_delta": tot_v6 - tot_init,
        "v7_ops": tot_v7,
        "v7_delta": tot_v7 - tot_init,
        "v7_vs_v6": tot_v7 - tot_v6,
        "monotone_best_ops": tot_best,
        "monotone_delta": tot_best - tot_init,
        "v7_wins": sum(1 for r in per_puzzle if r["v7_ops"] < r["v6_ops"]),
        "v6_wins": sum(1 for r in per_puzzle if r["v6_ops"] < r["v7_ops"]),
        "ties": sum(1 for r in per_puzzle if r["v6_ops"] == r["v7_ops"]),
        "pk48": {
            "init": tot_init_pk48,
            "v6": tot_v6_pk48,
            "v7": tot_v7_pk48,
            "best": tot_best_pk48,
        },
        "throughput": {
            "v6_total_moves": agg_v6_moves,
            "v7_total_moves": agg_v7_moves,
            "v6_avg_mps_per_thread": round(v6_mps, 2),
            "v7_avg_mps_per_thread": round(v7_mps, 2),
            "v7_vs_v6_ratio": round(v7_mps / max(1e-9, v6_mps), 4),
            "lt56_v6_mps": round(v6_moves_by_band["lt56"]["mps_weighted"] / max(1, v6_moves_by_band["lt56"]["puzzles"]), 2),
            "lt56_v7_mps": round(v7_moves_by_band["lt56"]["mps_weighted"] / max(1, v7_moves_by_band["lt56"]["puzzles"]), 2),
            "ge56_v6_mps": round(v6_moves_by_band["ge56"]["mps_weighted"] / max(1, v6_moves_by_band["ge56"]["puzzles"]), 2),
            "ge56_v7_mps": round(v7_moves_by_band["ge56"]["mps_weighted"] / max(1, v7_moves_by_band["ge56"]["puzzles"]), 2),
        },
        "exact_d2_telemetry": dict(ed2_stats),
        "gpu_quota_delta_hours": round(q_after - q_before, 4),
        "by_stratum": dict(strata_agg),
        "shard_summaries": [
            {
                "shard": s["shard_index"],
                "asan_rc": s["asan_test_rc"],
                "asan_dt": s["asan_test_dt"],
                "init_ops": s["init_ops"],
                "v6_ops": s["v6_ops"],
                "v7_ops": s["v7_ops"],
                "v7_vs_v6": s["v7_vs_v6"],
                "wall_sec": s["total_wall_sec"],
            }
            for s in shard_summaries
        ],
        "per_puzzle": per_puzzle,
    }
    ANALYSIS_JSON.write_text(json.dumps(analysis, indent=2) + "\n", encoding="utf-8")

    print(f"=== TRIWALK v7 vs v6 HEAD-TO-HEAD (60 PUZZLES, 60s/p) ===")
    print(f"Init:  {tot_init} (pk48={tot_init_pk48})")
    print(f"v6:    {tot_v6} ({tot_v6 - tot_init:+d}, pk48={tot_v6_pk48})")
    print(f"v7:    {tot_v7} ({tot_v7 - tot_init:+d}, pk48={tot_v7_pk48})")
    print(f"v7-v6: {tot_v7 - tot_v6:+d} | W/T/L = {analysis['v7_wins']}/{analysis['ties']}/{analysis['v6_wins']}")
    print(f"Best:  {tot_best} ({tot_best - tot_init:+d}, pk48={tot_best_pk48})")
    print(f"Throughput m/s/t: v6={v6_mps:.2f}, v7={v7_mps:.2f} (ratio={analysis['throughput']['v7_vs_v6_ratio']:.3f})")
    print(f"Move 17 telemetry: {dict(ed2_stats)}")
    print(f"GPU quota delta: {analysis['gpu_quota_delta_hours']:+.4f}h")
    for st_name, sa in strata_agg.items():
        print(
            f"  {st_name:18s}: n={sa['puzzles']:2d} init={sa['init_ops']:5d} "
            f"v6={sa['v6_ops']:5d}({sa['v6_ops']-sa['init_ops']:+4d}) "
            f"v7={sa['v7_ops']:5d}({sa['v7_ops']-sa['init_ops']:+4d}) "
            f"v7-v6={sa['v7_ops']-sa['v6_ops']:+4d} W/T/L={sa['v7_wins']}/{sa['ties']}/{sa['v6_wins']} "
            f"pk48={sa['init_pk48']}->{sa['v6_pk48']}/{sa['v7_pk48']}"
        )
    print(f"Wrote {BEST_CSV} and {ANALYSIS_JSON}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
