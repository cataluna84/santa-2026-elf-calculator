#!/usr/bin/env python3
"""Finalize and analyze the 40-puzzle strict matched Triwalk v8 vs v7 head-to-head.
Monotone-merges (init_141376, v7_control, v8_exact_d2_plus) into
runs/triwalk_v8/triwalk_v8_bench40_best.csv (never writes to store/ or submissions/),
computes full per-stratum & Move 17B-rev / Move 18 / Move 17D telemetry, and writes
runs/triwalk_v8/h2h_analysis.json.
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

RUN_DIR = WORKSPACE_ROOT / "runs/triwalk_v8"
MANIFEST_PATH = RUN_DIR / "batch_manifest.json"
META_PATH = RUN_DIR / "bench40_meta.json"
INIT_PATH = RUN_DIR / "init_141376.csv"
BEST_CSV = RUN_DIR / "triwalk_v8_bench40_best.csv"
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

    w = manifest["workers"][0]
    pdir = Path(w.get("pulled_dir") or (RUN_DIR / "remote_h2h40"))
    v7_f = find_file(pdir, "v7_control.csv")
    v8_f = find_file(pdir, "v8_exact_d2_plus.csv")
    sum_f = find_file(pdir, "h2h_summary.json")
    if v7_f is None or v8_f is None or sum_f is None:
        raise FileNotFoundError(f"Missing outputs in {pdir}: v7={v7_f} v8={v8_f} sum={sum_f}")

    v7_map = load_csv_map(v7_f)
    v8_map = load_csv_map(v8_f)
    hs = json.loads(sum_f.read_text(encoding="utf-8"))

    assert len(v7_map) == 40 and len(v8_map) == 40, f"Expected 40 rows, got v7={len(v7_map)} v8={len(v8_map)}"

    agg_v7_moves = 0
    agg_v8_moves = 0
    agg_v7_mps_num = 0.0
    agg_v7_mps_den = 0.0
    agg_v8_mps_num = 0.0
    agg_v8_mps_den = 0.0
    v7_ed2_stats = defaultdict(int)
    v8_ed2_stats = defaultdict(int)
    v7_moves_by_band = defaultdict(lambda: {"moves": 0, "puzzles": 0, "mps_weighted": 0.0})
    v8_moves_by_band = defaultdict(lambda: {"moves": 0, "puzzles": 0, "mps_weighted": 0.0})

    v7_keys = (
        "exact_d2_tries",
        "exact_d2_hits_17a",
        "exact_d2_hits_17b",
        "exact_d2_hits_17c",
        "exact_d2_accepts",
        "exact_d2_improves",
    )
    v8_keys = v7_keys + (
        "exact_d2_hits_17b_rev",
        "exact_d2_hits_17d",
        "exact_d2_accepts_17b_rev",
        "exact_d2_improves_17b_rev",
        "exact_d2_accepts_17d",
        "exact_d2_improves_17d",
        "move18_tries",
        "move18_cf_pairs",
        "move18_hits",
        "move18_accepts",
        "move18_improves",
    )

    for tag in ("lt56", "ge56"):
        s7 = hs.get("v7_summaries", {}).get(tag)
        if s7:
            n_p = int(s7.get("puzzles", 0))
            mps = float(s7.get("moves_per_sec_per_thread", 0.0))
            agg_v7_moves += int(s7.get("total_moves", 0))
            agg_v7_mps_num += mps * n_p
            agg_v7_mps_den += n_p
            v7_moves_by_band[tag]["moves"] += int(s7.get("total_moves", 0))
            v7_moves_by_band[tag]["puzzles"] += n_p
            v7_moves_by_band[tag]["mps_weighted"] += mps * n_p
            for k in v7_keys:
                v7_ed2_stats[k] += int(s7.get(k, 0))
                v7_ed2_stats[f"{tag}_{k}"] += int(s7.get(k, 0))

        s8 = hs.get("v8_summaries", {}).get(tag)
        if s8:
            n_p = int(s8.get("puzzles", 0))
            mps = float(s8.get("moves_per_sec_per_thread", 0.0))
            agg_v8_moves += int(s8.get("total_moves", 0))
            agg_v8_mps_num += mps * n_p
            agg_v8_mps_den += n_p
            v8_moves_by_band[tag]["moves"] += int(s8.get("total_moves", 0))
            v8_moves_by_band[tag]["puzzles"] += n_p
            v8_moves_by_band[tag]["mps_weighted"] += mps * n_p
            for k in v8_keys:
                v8_ed2_stats[k] += int(s8.get(k, 0))
                v8_ed2_stats[f"{tag}_{k}"] += int(s8.get(k, 0))

    rows_out = []
    per_puzzle = []
    strata_agg: Dict[str, Dict[str, Any]] = defaultdict(lambda: {
        "puzzles": 0, "targets": 0,
        "init_ops": 0, "v7_ops": 0, "v8_ops": 0, "best_ops": 0,
        "init_pk48": 0, "v7_pk48": 0, "v8_pk48": 0, "best_pk48": 0,
        "v8_wins": 0, "v7_wins": 0, "ties": 0,
        "v8_improved_vs_init": 0, "v7_improved_vs_init": 0,
    })

    for pid in all_ids:
        pz = puzzles[pid]
        m = meta_by_id[pid]
        st = m["stratum"]

        vr_i = verify_program(pz, init_map[pid], program_json=init_map[pid])
        vr_7 = verify_program(pz, v7_map[pid], program_json=v7_map[pid])
        vr_8 = verify_program(pz, v8_map[pid], program_json=v8_map[pid])
        assert vr_i.valid, f"init invalid on {pid}: {vr_i.error}"
        assert vr_7.valid, f"v7 invalid on {pid}: {vr_7.error}"
        assert vr_8.valid, f"v8 invalid on {pid}: {vr_8.error}"
        assert vr_7.length <= vr_i.length, f"v7 regressed on {pid}: {vr_7.length} > {vr_i.length}"
        assert vr_8.length <= vr_i.length, f"v8 regressed on {pid}: {vr_8.length} > {vr_i.length}"

        cands = [
            ("init", vr_i.length, vr_i.peak_live_regs, init_map[pid]),
            ("v7", vr_7.length, vr_7.peak_live_regs, v7_map[pid]),
            ("v8", vr_8.length, vr_8.peak_live_regs, v8_map[pid]),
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
            "ceil_ratio": m.get("ceil_ratio", 0.0),
            "init_ops": vr_i.length,
            "v7_ops": vr_7.length,
            "v8_ops": vr_8.length,
            "best_ops": best_len,
            "v7_delta": vr_7.length - vr_i.length,
            "v8_delta": vr_8.length - vr_i.length,
            "v8_vs_v7": vr_8.length - vr_7.length,
            "init_peak": vr_i.peak_live_regs,
            "v7_peak": vr_7.peak_live_regs,
            "v8_peak": vr_8.peak_live_regs,
            "best_peak": best_pk,
            "winner": winner,
        })

        sa = strata_agg[st]
        sa["puzzles"] += 1
        sa["targets"] += m["n_targets"]
        sa["init_ops"] += vr_i.length
        sa["v7_ops"] += vr_7.length
        sa["v8_ops"] += vr_8.length
        sa["best_ops"] += best_len
        if vr_i.peak_live_regs == 48: sa["init_pk48"] += 1
        if vr_7.peak_live_regs == 48: sa["v7_pk48"] += 1
        if vr_8.peak_live_regs == 48: sa["v8_pk48"] += 1
        if best_pk == 48: sa["best_pk48"] += 1
        if vr_8.length < vr_7.length: sa["v8_wins"] += 1
        elif vr_7.length < vr_8.length: sa["v7_wins"] += 1
        else: sa["ties"] += 1
        if vr_8.length < vr_i.length: sa["v8_improved_vs_init"] += 1
        if vr_7.length < vr_i.length: sa["v7_improved_vs_init"] += 1

    with BEST_CSV.open("w", encoding="utf-8", newline="") as f:
        w_csv = csv.writer(f, lineterminator="\n")
        w_csv.writerow(["id", "program"])
        w_csv.writerows(rows_out)

    tot_init = sum(r["init_ops"] for r in per_puzzle)
    tot_v7 = sum(r["v7_ops"] for r in per_puzzle)
    tot_v8 = sum(r["v8_ops"] for r in per_puzzle)
    tot_best = sum(r["best_ops"] for r in per_puzzle)
    tot_init_pk48 = sum(1 for r in per_puzzle if r["init_peak"] == 48)
    tot_v7_pk48 = sum(1 for r in per_puzzle if r["v7_peak"] == 48)
    tot_v8_pk48 = sum(1 for r in per_puzzle if r["v8_peak"] == 48)
    tot_best_pk48 = sum(1 for r in per_puzzle if r["best_peak"] == 48)

    v7_mps = agg_v7_mps_num / max(1.0, agg_v7_mps_den)
    v8_mps = agg_v8_mps_num / max(1.0, agg_v8_mps_den)
    q_before = manifest.get("quota_before", {}).get("resources", {}).get("GPU", {}).get("used_hours", 0.0)
    q_after = manifest.get("quota_after", {}).get("resources", {}).get("GPU", {}).get("used_hours", q_before)

    analysis = {
        "total_puzzles": len(per_puzzle),
        "init_ops": tot_init,
        "v7_ops": tot_v7,
        "v7_delta": tot_v7 - tot_init,
        "v8_ops": tot_v8,
        "v8_delta": tot_v8 - tot_init,
        "v8_vs_v7": tot_v8 - tot_v7,
        "monotone_best_ops": tot_best,
        "monotone_delta": tot_best - tot_init,
        "v8_wins": sum(1 for r in per_puzzle if r["v8_ops"] < r["v7_ops"]),
        "v7_wins": sum(1 for r in per_puzzle if r["v7_ops"] < r["v8_ops"]),
        "ties": sum(1 for r in per_puzzle if r["v7_ops"] == r["v8_ops"]),
        "pk48": {
            "init": tot_init_pk48,
            "v7": tot_v7_pk48,
            "v8": tot_v8_pk48,
            "best": tot_best_pk48,
        },
        "throughput": {
            "v7_total_moves": agg_v7_moves,
            "v8_total_moves": agg_v8_moves,
            "v7_avg_mps_per_thread": round(v7_mps, 2),
            "v8_avg_mps_per_thread": round(v8_mps, 2),
            "v8_vs_v7_ratio": round(v8_mps / max(1e-9, v7_mps), 4),
            "lt56_v7_mps": round(v7_moves_by_band["lt56"]["mps_weighted"] / max(1, v7_moves_by_band["lt56"]["puzzles"]), 2),
            "lt56_v8_mps": round(v8_moves_by_band["lt56"]["mps_weighted"] / max(1, v8_moves_by_band["lt56"]["puzzles"]), 2),
            "ge56_v7_mps": round(v7_moves_by_band["ge56"]["mps_weighted"] / max(1, v7_moves_by_band["ge56"]["puzzles"]), 2),
            "ge56_v8_mps": round(v8_moves_by_band["ge56"]["mps_weighted"] / max(1, v8_moves_by_band["ge56"]["puzzles"]), 2),
        },
        "v7_exact_d2_telemetry": dict(v7_ed2_stats),
        "v8_exact_d2_telemetry": dict(v8_ed2_stats),
        "gpu_quota_delta_hours": round(q_after - q_before, 4),
        "kernel_enable_gpu": bool(w.get("server_metadata", {}).get("enable_gpu", False)),
        "kernel_is_private": bool(w.get("server_metadata", {}).get("is_private", False)),
        "asan_test_rc": hs.get("asan_test_rc"),
        "asan_test_dt": hs.get("asan_test_dt"),
        "total_wall_sec": hs.get("total_wall_sec"),
        "by_stratum": dict(strata_agg),
        "per_puzzle": per_puzzle,
    }
    ANALYSIS_JSON.write_text(json.dumps(analysis, indent=2) + "\n", encoding="utf-8")

    print("=== TRIWALK v8 vs v7 HEAD-TO-HEAD (40 PUZZLES, 60s/p) ===")
    print(f"Init:  {tot_init} (pk48={tot_init_pk48})")
    print(f"v7:    {tot_v7} ({tot_v7 - tot_init:+d}, pk48={tot_v7_pk48})")
    print(f"v8:    {tot_v8} ({tot_v8 - tot_init:+d}, pk48={tot_v8_pk48})")
    print(f"v8-v7: {tot_v8 - tot_v7:+d} | W/T/L = {analysis['v8_wins']}/{analysis['ties']}/{analysis['v7_wins']}")
    print(f"Best:  {tot_best} ({tot_best - tot_init:+d}, pk48={tot_best_pk48})")
    print(f"Throughput m/s/t: v7={v7_mps:.2f}, v8={v8_mps:.2f} (ratio={analysis['throughput']['v8_vs_v7_ratio']:.3f})")
    print(f"v7 Exact-D2 telemetry: {dict(v7_ed2_stats)}")
    print(f"v8 Exact-D2+ telemetry: {dict(v8_ed2_stats)}")
    print(f"GPU quota delta: {analysis['gpu_quota_delta_hours']:+.4f}h (kernel enable_gpu={analysis['kernel_enable_gpu']})")
    for st_name, sa in strata_agg.items():
        print(
            f"  {st_name:18s}: n={sa['puzzles']:2d} init={sa['init_ops']:5d} "
            f"v7={sa['v7_ops']:5d}({sa['v7_ops']-sa['init_ops']:+4d}) "
            f"v8={sa['v8_ops']:5d}({sa['v8_ops']-sa['init_ops']:+4d}) "
            f"v8-v7={sa['v8_ops']-sa['v7_ops']:+4d} W/T/L={sa['v8_wins']}/{sa['ties']}/{sa['v7_wins']} "
            f"pk48={sa['init_pk48']}->{sa['v7_pk48']}/{sa['v8_pk48']}"
        )
    print(f"Wrote {BEST_CSV} and {ANALYSIS_JSON}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
