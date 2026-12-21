#!/usr/bin/env python3
"""Pull, verify, monotone-merge, and compute matched causal attribution for TASK-72 Struct-LNS v2 60-puzzle pilot."""

from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List

csv.field_size_limit(16 * 1024 * 1024)

REPO = Path("/home/cataluna84/Documents/Workspace/santa_2026_kaggle")
sys.path.insert(0, str(REPO))

from kaggle_ops.common import get_kaggle_bin, get_quota_summary
from src.verifier import load_puzzles, verify_program

RUN_DIR = REPO / "runs/struct_lns_v2_pilot60"
MANIFEST_PATH = RUN_DIR / "batch_manifest.json"
COHORT_PATH = RUN_DIR / "cohort_60.json"
INIT_CSV = RUN_DIR / "init_140285_pilot60.csv"


def load_csv(path: Path) -> Dict[str, str]:
    out: Dict[str, str] = {}
    if not path.is_file():
        return out
    with path.open("r", encoding="utf-8", newline="") as f:
        r = csv.reader(f)
        next(r, None)
        for row in r:
            if len(row) >= 2 and row[0].strip():
                out[row[0].strip()] = row[1].strip()
    return out


def write_csv(path: Path, ordered_ids: List[str], mp: Dict[str, str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["id", "program"])
        for pid in ordered_ids:
            w.writerow([pid, mp[pid]])


def pull_shards(manifest: Dict[str, Any]) -> None:
    kbin = get_kaggle_bin()
    for w in manifest["workers"]:
        ref = w["kernel_ref"]
        dst = Path(w["pulled_dir"])
        dst.mkdir(parents=True, exist_ok=True)
        cp = subprocess.run(
            [kbin, "kernels", "output", ref, "-p", str(dst), "-o"],
            capture_output=True, text=True, check=False,
        )
        if cp.returncode != 0:
            raise RuntimeError(f"Failed pulling {ref}: {cp.stderr or cp.stdout}")
        print(f"[PULL] {ref} -> {dst}")


def main() -> int:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    cohort = json.loads(COHORT_PATH.read_text(encoding="utf-8"))
    puzzles = load_puzzles(REPO / "data/puzzles.csv")

    pull_shards(manifest)

    init_map = load_csv(INIT_CSV)
    all_ids: List[str] = cohort["all_ids"]

    map_a: Dict[str, str] = {}
    map_b: Dict[str, str] = {}
    map_c: Dict[str, str] = {}
    stats_b: Dict[str, Dict[str, Any]] = {}
    shard_summaries: List[Dict[str, Any]] = []

    for w in manifest["workers"]:
        si = w["shard_index"]
        sdir = Path(w["pulled_dir"])
        sum_path = sdir / f"pilot60_s{si:02d}_summary.json"
        if sum_path.is_file():
            shard_summaries.append(json.loads(sum_path.read_text(encoding="utf-8")))
        map_a.update(load_csv(sdir / f"s{si:02d}_control_a_tw8.csv"))
        map_b.update(load_csv(sdir / f"s{si:02d}_treatment_b_slnsv2.csv"))
        map_c.update(load_csv(sdir / f"s{si:02d}_treatment_c_slnsv2_tw8.csv"))
        sp = sdir / f"s{si:02d}_treatment_b_stats.json"
        if sp.is_file():
            sd = json.loads(sp.read_text(encoding="utf-8"))
            for row in sd.get("puzzles", []):
                stats_b[row["id"]] = row

    def verified_best_of(pid: str, cands: List[str]) -> tuple[str, int, int, str]:
        pz = puzzles[pid]
        best_s = None
        best_len = 10**9
        best_pk = 999
        best_tag = "init"
        tags = ["init", "A", "B", "C"]
        for tag, s in zip(tags, cands):
            if not s:
                continue
            vr = verify_program(pz, s)
            if not vr.valid:
                continue
            if vr.length < best_len or (vr.length == best_len and vr.peak_live_regs < best_pk):
                best_s = s
                best_len = vr.length
                best_pk = vr.peak_live_regs
                best_tag = tag
        assert best_s is not None, f"No valid program for {pid}!"
        return best_s, best_len, best_pk, best_tag

    mono_a: Dict[str, str] = {}
    mono_b: Dict[str, str] = {}
    mono_c: Dict[str, str] = {}
    mono_best: Dict[str, str] = {}

    fam_of = {}
    for fam in ("shared", "multiplicative", "mixed"):
        for pid in cohort[fam]:
            fam_of[pid] = fam

    per_puzzle = []
    fam_agg: Dict[str, Dict[str, Any]] = {}
    for fam in ("shared", "multiplicative", "mixed", "total"):
        fam_agg[fam] = {
            "n": 0, "valid": 0, "init_ops": 0,
            "a_ops": 0, "b_ops": 0, "c_ops": 0, "best_ops": 0,
            "a_wins": 0, "b_wins": 0, "c_wins": 0, "best_wins": 0,
            "c_beats_a": 0, "a_beats_c": 0,
            "m1_hub": 0, "m1_mono": 0, "m1_prefix": 0,
            "m2_smooth": 0, "m2_ratio": 0, "m2_core": 0, "m3_window": 0,
            "init_pk_sum": 0, "best_pk_sum": 0,
        }

    for pid in all_ids:
        fam = fam_of[pid]
        s0 = init_map[pid]
        sa = map_a.get(pid, "")
        sb = map_b.get(pid, "")
        sc = map_c.get(pid, "")

        v0 = verify_program(puzzles[pid], s0)
        assert v0.valid, f"Invalid init for {pid}"
        best_a_s, len_a, pk_a, _ = verified_best_of(pid, [s0, sa])
        best_b_s, len_b, pk_b, _ = verified_best_of(pid, [s0, "", sb])
        best_c_s, len_c, pk_c, _ = verified_best_of(pid, [s0, "", sb, sc])
        best_all_s, len_all, pk_all, win_tag = verified_best_of(pid, [s0, sa, sb, sc])

        mono_a[pid] = best_a_s
        mono_b[pid] = best_b_s
        mono_c[pid] = best_c_s
        mono_best[pid] = best_all_s

        sb_row = stats_b.get(pid, {})
        row = {
            "id": pid,
            "family": fam,
            "init_ops": v0.length,
            "init_peak": v0.peak_live_regs,
            "a_ops": len_a,
            "b_ops": len_b,
            "c_ops": len_c,
            "best_ops": len_all,
            "best_peak": pk_all,
            "winner": win_tag,
            "delta_a": len_a - v0.length,
            "delta_b": len_b - v0.length,
            "delta_c": len_c - v0.length,
            "delta_best": len_all - v0.length,
            "c_vs_a": len_c - len_a,
            "m1_hub": sb_row.get("m1_hub_saved", 0),
            "m1_mono": sb_row.get("m1_mono_saved", 0),
            "m1_prefix": sb_row.get("m1_prefix_saved", 0),
            "m2_smooth": sb_row.get("m2_smooth_saved", 0),
            "m2_ratio": sb_row.get("m2_ratio_saved", 0),
            "m2_core": sb_row.get("m2_core_saved", 0),
            "m3_window": sb_row.get("m3_window_saved", 0),
        }
        per_puzzle.append(row)

        for key in (fam, "total"):
            g = fam_agg[key]
            g["n"] += 1
            g["valid"] += 1
            g["init_ops"] += v0.length
            g["a_ops"] += len_a
            g["b_ops"] += len_b
            g["c_ops"] += len_c
            g["best_ops"] += len_all
            g["init_pk_sum"] += v0.peak_live_regs
            g["best_pk_sum"] += pk_all
            if len_a < v0.length: g["a_wins"] += 1
            if len_b < v0.length: g["b_wins"] += 1
            if len_c < v0.length: g["c_wins"] += 1
            if len_all < v0.length: g["best_wins"] += 1
            if len_c < len_a: g["c_beats_a"] += 1
            elif len_a < len_c: g["a_beats_c"] += 1
            for mk in ("m1_hub", "m1_mono", "m1_prefix", "m2_smooth", "m2_ratio", "m2_core", "m3_window"):
                g[mk] += row[mk]

    write_csv(RUN_DIR / "control_a_tw8_60.csv", all_ids, mono_a)
    write_csv(RUN_DIR / "treatment_b_slnsv2_60.csv", all_ids, mono_b)
    write_csv(RUN_DIR / "treatment_c_slnsv2_tw8_60.csv", all_ids, mono_c)
    write_csv(RUN_DIR / "struct_lns_v2_pilot60_best.csv", all_ids, mono_best)

    # Derive deltas & per-puzzle rates
    for key, g in fam_agg.items():
        n = max(1, g["n"])
        g["delta_a"] = g["a_ops"] - g["init_ops"]
        g["delta_b"] = g["b_ops"] - g["init_ops"]
        g["delta_c"] = g["c_ops"] - g["init_ops"]
        g["delta_best"] = g["best_ops"] - g["init_ops"]
        g["c_vs_a"] = g["c_ops"] - g["a_ops"]
        g["delta_a_per_p"] = round(g["delta_a"] / n, 3)
        g["delta_b_per_p"] = round(g["delta_b"] / n, 3)
        g["delta_c_per_p"] = round(g["delta_c"] / n, 3)
        g["delta_best_per_p"] = round(g["delta_best"] / n, 3)
        g["c_vs_a_per_p"] = round(g["c_vs_a"] / n, 3)

    summary = {
        "quota_after": get_quota_summary(),
        "shard_summaries": shard_summaries,
        "family_summary": fam_agg,
        "per_puzzle": per_puzzle,
    }
    (RUN_DIR / "finalize_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print("\n=== STRUCT-LNS V2 60-PUZZLE CAUSAL PILOT SUMMARY ===")
    for key in ("shared", "multiplicative", "mixed", "total"):
        g = fam_agg[key]
        print(
            f"  [{key:14s}] n={g['n']:2d} init={g['init_ops']:5d} | "
            f"CtrlA(TW8 90s): {g['delta_a']:+4d} ({g['delta_a_per_p']:+.2f}/p, {g['a_wins']}w) | "
            f"TrB(SLNSv2 45s): {g['delta_b']:+4d} ({g['delta_b_per_p']:+.2f}/p, {g['b_wins']}w) | "
            f"TrC(SLNS+TW8 90s): {g['delta_c']:+4d} ({g['delta_c_per_p']:+.2f}/p, {g['c_wins']}w) | "
            f"C-vs-A: {g['c_vs_a']:+4d} ({g['c_beats_a']}W/{g['a_beats_c']}L) | "
            f"Best: {g['delta_best']:+4d} ({g['delta_best_per_p']:+.2f}/p)"
        )
        print(
            f"     Modules -> M1_hub=-{g['m1_hub']} M1_mono=-{g['m1_mono']} M1_pre=-{g['m1_prefix']} | "
            f"M2_smooth=-{g['m2_smooth']} M2_ratio=-{g['m2_ratio']} M2_core=-{g['m2_core']} | "
            f"M3_win=-{g['m3_window']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
