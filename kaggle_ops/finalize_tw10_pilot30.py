#!/usr/bin/env python3
"""Finalize and analyze TASK-93 Triwalk v10 vs v9 30-puzzle paired causal pilot.
- Verifies all 30 programs across (init, tw9_control, tw10_treatment) via src.verifier
- Writes monotone union CSVs (never touches store/ or submissions/):
    * runs/kaggle_tw10_pilot30/tw10_pilot30_best.csv
    * runs/kaggle_tw10_pilot30/tw10_pilot30_tw10_only.csv
    * runs/kaggle_tw10_pilot30/tw10_pilot30_tw9_only.csv
- Aggregates full per-stratum, per-puzzle, throughput, and v10 upgrade telemetry
  (Gen-Memetic, Tabu-Hub, Move 17G [17E-S1 & 17F-Wide], Move 20 Pair-Collapse)
- Writes runs/kaggle_tw10_pilot30/h2h_analysis.json.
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

from kaggle_ops.common import get_quota_summary
from src.verifier import load_puzzles, verify_program

csv.field_size_limit(16 * 1024 * 1024)

RUN_DIR = WORKSPACE_ROOT / "runs/kaggle_tw10_pilot30"
MANIFEST_PATH = RUN_DIR / "batch_manifest.json"
META_PATH = RUN_DIR / "pilot30_meta.json"
BEST_CSV = RUN_DIR / "tw10_pilot30_best.csv"
TW10_ONLY_CSV = RUN_DIR / "tw10_pilot30_tw10_only.csv"
TW9_ONLY_CSV = RUN_DIR / "tw10_pilot30_tw9_only.csv"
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


def write_csv_rows(dst: Path, rows: List[tuple[str, str]]) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["id", "program"])
        w.writerows(rows)
    tmp.replace(dst)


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
    init_map = load_csv_map(Path(manifest["init_snapshot"]))

    tw9_map: Dict[str, str] = {}
    tw10_map: Dict[str, str] = {}
    shard_summaries: List[dict] = []

    base_keys = (
        "memetic_offspring",
        "memetic_accepts",
        "memetic_improves",
        "memetic_won",
        "exact_d2_tries",
        "exact_d2_hits_17e",
        "exact_d2_hits_17f",
        "exact_d2_accepts",
        "exact_d2_improves",
        "exact_d2_accepts_17e",
        "exact_d2_improves_17e",
        "exact_d2_accepts_17f",
        "exact_d2_improves_17f",
        "soft_cap_rescue_tries",
        "soft_cap_rescued_sched",
        "soft_cap_rescued_remat",
    )
    v10_keys = base_keys + (
        "gen_memetic_rounds",
        "gen_memetic_offspring",
        "gen_memetic_accepts",
        "gen_memetic_improves",
        "gen_memetic_saved_ops",
        "gen_memetic_won",
        "tabu_hub_tries",
        "tabu_hub_accepts",
        "tabu_hub_improves",
        "tabu_hub_saved_ops",
        "exact_d2_hits_17e_s1",
        "exact_d2_accepts_17e_s1",
        "exact_d2_improves_17e_s1",
        "exact_d2_saved_ops_17e_s1",
        "exact_d2_hits_17f_wide",
        "exact_d2_accepts_17f_wide",
        "exact_d2_improves_17f_wide",
        "exact_d2_saved_ops_17f_wide",
        "pair_collapse_tries",
        "pair_collapse_pairs_tested",
        "pair_collapse_hits_2to0",
        "pair_collapse_hits_2to1",
        "pair_collapse_accepts",
        "pair_collapse_improves",
        "pair_collapse_saved_ops",
    )

    tw9_telem = defaultdict(int)
    tw10_telem = defaultdict(int)
    tw9_moves_by_pass = defaultdict(lambda: {"moves": 0, "puzzles": 0, "mps_w": 0.0})
    tw10_moves_by_pass = defaultdict(lambda: {"moves": 0, "puzzles": 0, "mps_w": 0.0})

    for w in manifest["workers"]:
        si = int(w["shard_index"])
        pdir = Path(w.get("pulled_dir") or (RUN_DIR / f"remote_s{si:02d}"))
        f9 = find_file(pdir, "tw9_control.csv")
        f10 = find_file(pdir, "tw10_treatment.csv")
        fsum = find_file(pdir, "h2h_summary.json")
        if f9 is None or f10 is None or fsum is None:
            raise FileNotFoundError(f"Missing outputs in {pdir}: tw9={f9} tw10={f10} sum={fsum}")

        tw9_map.update(load_csv_map(f9))
        tw10_map.update(load_csv_map(f10))
        hs = json.loads(fsum.read_text(encoding="utf-8"))
        shard_summaries.append(hs)

        for tag in ("sm_pass", "indmix_40_45_pass", "indmix_46_60_pass"):
            s9 = hs.get("tw9_summaries", {}).get(tag)
            if s9:
                n_p = int(s9.get("puzzles", 0))
                mps = float(s9.get("moves_per_sec_per_thread", 0.0))
                tw9_moves_by_pass[tag]["moves"] += int(s9.get("total_moves", 0))
                tw9_moves_by_pass[tag]["puzzles"] += n_p
                tw9_moves_by_pass[tag]["mps_w"] += mps * n_p
                for k in base_keys:
                    tw9_telem[k] += int(s9.get(k, 0))
                    tw9_telem[f"{tag}_{k}"] += int(s9.get(k, 0))

            s10 = hs.get("tw10_summaries", {}).get(tag)
            if s10:
                n_p = int(s10.get("puzzles", 0))
                mps = float(s10.get("moves_per_sec_per_thread", 0.0))
                tw10_moves_by_pass[tag]["moves"] += int(s10.get("total_moves", 0))
                tw10_moves_by_pass[tag]["puzzles"] += n_p
                tw10_moves_by_pass[tag]["mps_w"] += mps * n_p
                for k in v10_keys:
                    tw10_telem[k] += int(s10.get(k, 0))
                    tw10_telem[f"{tag}_{k}"] += int(s10.get(k, 0))

    assert len(tw9_map) == 30 and len(tw10_map) == 30, f"Expected 30 rows, got tw9={len(tw9_map)} tw10={len(tw10_map)}"

    rows_best: List[tuple[str, str]] = []
    rows_tw10: List[tuple[str, str]] = []
    rows_tw9: List[tuple[str, str]] = []
    per_puzzle: List[dict] = []

    def empty_agg() -> Dict[str, Any]:
        return {
            "puzzles": 0, "targets": 0,
            "init_ops": 0, "tw9_ops": 0, "tw10_ops": 0, "best_ops": 0,
            "init_pk48": 0, "tw9_pk48": 0, "tw10_pk48": 0, "best_pk48": 0,
            "tw10_wins": 0, "tw9_wins": 0, "ties": 0,
            "tw10_improved_vs_init": 0, "tw9_improved_vs_init": 0,
            "tw10_lower_peak_tie": 0, "tw9_lower_peak_tie": 0,
        }

    strata_agg: Dict[str, Dict[str, Any]] = defaultdict(empty_agg)
    sub_agg: Dict[str, Dict[str, Any]] = defaultdict(empty_agg)

    for pid in all_ids:
        pz = puzzles[pid]
        m = meta_by_id[pid]
        st = m["stratum"]
        sst = m["sub_stratum"]

        vr_init = verify_program(pz, init_map[pid], program_json=init_map[pid], compute_diagnostics=True)
        vr_9 = verify_program(pz, tw9_map[pid], program_json=tw9_map[pid], compute_diagnostics=True)
        vr_10 = verify_program(pz, tw10_map[pid], program_json=tw10_map[pid], compute_diagnostics=True)
        if not (vr_init.valid and vr_9.valid and vr_10.valid):
            raise RuntimeError(f"Invalid program on {pid}: init={vr_init.error} tw9={vr_9.error} tw10={vr_10.error}")
        if vr_9.length > vr_init.length:
            raise RuntimeError(f"TW9 regressed on {pid}: {vr_init.length} -> {vr_9.length}")
        if vr_10.length > vr_init.length:
            raise RuntimeError(f"TW10 regressed on {pid}: {vr_init.length} -> {vr_10.length}")

        cands = [
            (vr_init.length, vr_init.peak_live_regs, 0, "init", init_map[pid], vr_init),
            (vr_9.length,    vr_9.peak_live_regs,    2, "tw9",  tw9_map[pid],  vr_9),
            (vr_10.length,   vr_10.peak_live_regs,   1, "tw10", tw10_map[pid], vr_10),
        ]
        cands.sort(key=lambda t: (t[0], t[1], t[2]))
        best_src, best_prog, vr_best = cands[0][3], cands[0][4], cands[0][5]

        rows_best.append((pid, best_prog))
        rows_tw10.append((pid, tw10_map[pid]))
        rows_tw9.append((pid, tw9_map[pid]))

        for agg in (strata_agg[st], sub_agg[sst]):
            agg["puzzles"] += 1
            agg["targets"] += len(set(pz.targets))
            agg["init_ops"] += vr_init.length
            agg["tw9_ops"] += vr_9.length
            agg["tw10_ops"] += vr_10.length
            agg["best_ops"] += vr_best.length
            agg["init_pk48"] += int(vr_init.peak_live_regs >= 48)
            agg["tw9_pk48"] += int(vr_9.peak_live_regs >= 48)
            agg["tw10_pk48"] += int(vr_10.peak_live_regs >= 48)
            agg["best_pk48"] += int(vr_best.peak_live_regs >= 48)
            if vr_10.length < vr_9.length:
                agg["tw10_wins"] += 1
            elif vr_9.length < vr_10.length:
                agg["tw9_wins"] += 1
            else:
                agg["ties"] += 1
            agg["tw10_improved_vs_init"] += int(vr_10.length < vr_init.length)
            agg["tw9_improved_vs_init"] += int(vr_9.length < vr_init.length)
            agg["tw10_lower_peak_tie"] += int(vr_10.length == vr_init.length and vr_10.peak_live_regs < vr_init.peak_live_regs)
            agg["tw9_lower_peak_tie"] += int(vr_9.length == vr_init.length and vr_9.peak_live_regs < vr_init.peak_live_regs)

        per_puzzle.append({
            "id": pid,
            "stratum": st,
            "sub_stratum": sst,
            "family": m["family"],
            "bits": m["bits"],
            "n_targets": len(set(pz.targets)),
            "init_ops": vr_init.length,
            "tw9_ops": vr_9.length,
            "tw10_ops": vr_10.length,
            "best_ops": vr_best.length,
            "tw9_delta": vr_9.length - vr_init.length,
            "tw10_delta": vr_10.length - vr_init.length,
            "tw10_vs_tw9": vr_10.length - vr_9.length,
            "init_peak": vr_init.peak_live_regs,
            "tw9_peak": vr_9.peak_live_regs,
            "tw10_peak": vr_10.peak_live_regs,
            "best_peak": vr_best.peak_live_regs,
            "best_src": best_src,
        })

    write_csv_rows(BEST_CSV, rows_best)
    write_csv_rows(TW10_ONLY_CSV, rows_tw10)
    write_csv_rows(TW9_ONLY_CSV, rows_tw9)

    tot_init = sum(r["init_ops"] for r in per_puzzle)
    tot_9 = sum(r["tw9_ops"] for r in per_puzzle)
    tot_10 = sum(r["tw10_ops"] for r in per_puzzle)
    tot_best = sum(r["best_ops"] for r in per_puzzle)

    throughput = {}
    for tag in ("sm_pass", "indmix_40_45_pass", "indmix_46_60_pass"):
        n9 = tw9_moves_by_pass[tag]["puzzles"]
        n10 = tw10_moves_by_pass[tag]["puzzles"]
        if n9 == 0 and n10 == 0:
            continue
        mps9 = tw9_moves_by_pass[tag]["mps_w"] / max(1, n9)
        mps10 = tw10_moves_by_pass[tag]["mps_w"] / max(1, n10)
        throughput[tag] = {
            "puzzles": n10,
            "tw9_moves": tw9_moves_by_pass[tag]["moves"],
            "tw10_moves": tw10_moves_by_pass[tag]["moves"],
            "tw9_mps_per_thread": round(mps9, 2),
            "tw10_mps_per_thread": round(mps10, 2),
            "ratio_tw10_over_tw9": round(mps10 / max(1e-9, mps9), 3),
        }

    tot_9_moves = sum(v["moves"] for v in tw9_moves_by_pass.values())
    tot_10_moves = sum(v["moves"] for v in tw10_moves_by_pass.values())

    quota_now = get_quota_summary()
    gpu_before = manifest["quota_before"]["resources"]["GPU"]["used_hours"]
    gpu_after = quota_now["resources"]["GPU"]["used_hours"]

    analysis = {
        "batch_id": manifest["batch_id"],
        "init_1000_ops": manifest["init_1000_ops"],
        "gpu_quota_before_h": gpu_before,
        "gpu_quota_after_h": gpu_after,
        "gpu_quota_delta_h": round(gpu_after - gpu_before, 4),
        "totals": {
            "puzzles": 30,
            "init_ops": tot_init,
            "tw9_ops": tot_9,
            "tw10_ops": tot_10,
            "best_ops": tot_best,
            "tw9_delta": tot_9 - tot_init,
            "tw10_delta": tot_10 - tot_init,
            "tw10_vs_tw9": tot_10 - tot_9,
            "best_delta": tot_best - tot_init,
            "tw10_wins": sum(s["tw10_wins"] for s in strata_agg.values()),
            "tw9_wins": sum(s["tw9_wins"] for s in strata_agg.values()),
            "ties": sum(s["ties"] for s in strata_agg.values()),
            "tw10_improved_vs_init": sum(s["tw10_improved_vs_init"] for s in strata_agg.values()),
            "tw9_improved_vs_init": sum(s["tw9_improved_vs_init"] for s in strata_agg.values()),
            "init_pk48": sum(s["init_pk48"] for s in strata_agg.values()),
            "tw9_pk48": sum(s["tw9_pk48"] for s in strata_agg.values()),
            "tw10_pk48": sum(s["tw10_pk48"] for s in strata_agg.values()),
            "best_pk48": sum(s["best_pk48"] for s in strata_agg.values()),
            "tw9_total_moves": tot_9_moves,
            "tw10_total_moves": tot_10_moves,
            "moves_ratio_tw10_over_tw9": round(tot_10_moves / max(1, tot_9_moves), 3),
        },
        "strata": dict(strata_agg),
        "sub_strata": dict(sub_agg),
        "throughput": throughput,
        "tw9_telemetry": dict(tw9_telem),
        "tw10_telemetry": dict(tw10_telem),
        "shard_summaries": shard_summaries,
        "per_puzzle": per_puzzle,
    }
    ANALYSIS_JSON.write_text(json.dumps(analysis, indent=2) + "\n", encoding="utf-8")

    t = analysis["totals"]
    print(
        f"[FINALIZE TW10 PILOT30] 30/30 VALID | init={t['init_ops']} "
        f"tw9={t['tw9_ops']}({t['tw9_delta']:+d}) "
        f"tw10={t['tw10_ops']}({t['tw10_delta']:+d}) "
        f"tw10_vs_tw9={t['tw10_vs_tw9']:+d} "
        f"W/L/T={t['tw10_wins']}/{t['tw9_wins']}/{t['ties']} "
        f"monotone_best={t['best_ops']}({t['best_delta']:+d}) "
        f"GPU_delta={analysis['gpu_quota_delta_h']:+.3f}h",
        flush=True,
    )
    for st in ("shared_10", "mult_10", "indmix_10"):
        s = strata_agg[st]
        print(
            f"  [{st:10s}] init={s['init_ops']} tw9={s['tw9_ops']}({s['tw9_ops']-s['init_ops']:+d}) "
            f"tw10={s['tw10_ops']}({s['tw10_ops']-s['init_ops']:+d}) "
            f"tw10_vs_tw9={s['tw10_ops']-s['tw9_ops']:+d} W/L/T={s['tw10_wins']}/{s['tw9_wins']}/{s['ties']}",
            flush=True,
        )
    print(
        f"  [TW10 telem] GenMem: rnd={tw10_telem['gen_memetic_rounds']} off={tw10_telem['gen_memetic_offspring']} "
        f"acc={tw10_telem['gen_memetic_accepts']} imp={tw10_telem['gen_memetic_improves']} sav={tw10_telem['gen_memetic_saved_ops']} won={tw10_telem['gen_memetic_won']} | "
        f"TabuHub: tries={tw10_telem['tabu_hub_tries']} acc={tw10_telem['tabu_hub_accepts']} imp={tw10_telem['tabu_hub_improves']} sav={tw10_telem['tabu_hub_saved_ops']} | "
        f"17E-S1: h={tw10_telem['exact_d2_hits_17e_s1']} acc={tw10_telem['exact_d2_accepts_17e_s1']} imp={tw10_telem['exact_d2_improves_17e_s1']} sav={tw10_telem['exact_d2_saved_ops_17e_s1']} | "
        f"17F-Wide: h={tw10_telem['exact_d2_hits_17f_wide']} acc={tw10_telem['exact_d2_accepts_17f_wide']} imp={tw10_telem['exact_d2_improves_17f_wide']} sav={tw10_telem['exact_d2_saved_ops_17f_wide']} | "
        f"Move20: tries={tw10_telem['pair_collapse_tries']} pairs={tw10_telem['pair_collapse_pairs_tested']} "
        f"h20={tw10_telem['pair_collapse_hits_2to0']} h21={tw10_telem['pair_collapse_hits_2to1']} "
        f"acc={tw10_telem['pair_collapse_accepts']} imp={tw10_telem['pair_collapse_improves']} sav={tw10_telem['pair_collapse_saved_ops']}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
