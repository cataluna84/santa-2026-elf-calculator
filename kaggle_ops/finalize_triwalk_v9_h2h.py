#!/usr/bin/env python3
"""Finalize and analyze the 60-puzzle strict matched Triwalk v9 vs v8 head-to-head.
Monotone-merges (init_snapshot, v8_control, v9_treatment) into
runs/triwalk_v9_h2h60/triwalk_v9_h2h60_best.csv (never writes to store/ or submissions/),
computes full per-stratum, per-puzzle, throughput, and Move 17E / 17F / Move 19 telemetry,
and writes runs/triwalk_v9_h2h60/h2h_analysis.json.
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

RUN_DIR = WORKSPACE_ROOT / "runs/triwalk_v9_h2h60"
MANIFEST_PATH = RUN_DIR / "batch_manifest.json"
META_PATH = RUN_DIR / "bench60_meta.json"
INIT_PATH = RUN_DIR / "init_snapshot.csv"
BEST_CSV = RUN_DIR / "triwalk_v9_h2h60_best.csv"
V9_ONLY_CSV = RUN_DIR / "triwalk_v9_h2h60_v9_only.csv"
V8_ONLY_CSV = RUN_DIR / "triwalk_v9_h2h60_v8_only.csv"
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
    with dst.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["id", "program"])
        w.writerows(rows)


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

    v8_map: Dict[str, str] = {}
    v9_map: Dict[str, str] = {}
    shard_summaries: List[dict] = []

    v8_keys = (
        "exact_d2_tries",
        "exact_d2_hits_17a",
        "exact_d2_hits_17b",
        "exact_d2_hits_17b_rev",
        "exact_d2_hits_17c",
        "exact_d2_hits_17d",
        "exact_d2_accepts",
        "exact_d2_improves",
        "exact_d2_accepts_17b_rev",
        "exact_d2_improves_17b_rev",
        "exact_d2_accepts_17d",
        "exact_d2_improves_17d",
        "move18_tries",
        "move18_cf_pairs",
        "move18_hits",
        "move18_accepts",
        "move18_improves",
        "hub_insert_tries",
        "hub_insert_improves",
        "soft_reg_accepts",
        "thorough_rescues",
    )
    v9_keys = v8_keys + (
        "exact_d2_hits_17e",
        "exact_d2_hits_17f",
        "exact_d2_accepts_17e",
        "exact_d2_improves_17e",
        "exact_d2_accepts_17f",
        "exact_d2_improves_17f",
        "soft_cap_rescue_tries",
        "soft_cap_rescued_sched",
        "soft_cap_rescued_remat",
    )

    v8_telem = defaultdict(int)
    v9_telem = defaultdict(int)
    v8_moves_by_st = defaultdict(lambda: {"moves": 0, "puzzles": 0, "mps_w": 0.0})
    v9_moves_by_st = defaultdict(lambda: {"moves": 0, "puzzles": 0, "mps_w": 0.0})

    for w in manifest["workers"]:
        si = int(w["shard_index"])
        pdir = Path(w.get("pulled_dir") or (RUN_DIR / f"remote_s{si:02d}"))
        v8_f = find_file(pdir, "v8_control.csv")
        v9_f = find_file(pdir, "v9_treatment.csv")
        sum_f = find_file(pdir, "h2h_summary.json")
        if v8_f is None or v9_f is None or sum_f is None:
            raise FileNotFoundError(f"Missing outputs in {pdir}: v8={v8_f} v9={v9_f} sum={sum_f}")

        v8_map.update(load_csv_map(v8_f))
        v9_map.update(load_csv_map(v9_f))
        hs = json.loads(sum_f.read_text(encoding="utf-8"))
        shard_summaries.append(hs)

        for tag in ("ind_56_60", "ind_mix_46_55", "shared_mult"):
            s8 = hs.get("v8_summaries", {}).get(tag)
            if s8:
                n_p = int(s8.get("puzzles", 0))
                mps = float(s8.get("moves_per_sec_per_thread", 0.0))
                v8_moves_by_st[tag]["moves"] += int(s8.get("total_moves", 0))
                v8_moves_by_st[tag]["puzzles"] += n_p
                v8_moves_by_st[tag]["mps_w"] += mps * n_p
                for k in v8_keys:
                    v8_telem[k] += int(s8.get(k, 0))
                    v8_telem[f"{tag}_{k}"] += int(s8.get(k, 0))

            s9 = hs.get("v9_summaries", {}).get(tag)
            if s9:
                n_p = int(s9.get("puzzles", 0))
                mps = float(s9.get("moves_per_sec_per_thread", 0.0))
                v9_moves_by_st[tag]["moves"] += int(s9.get("total_moves", 0))
                v9_moves_by_st[tag]["puzzles"] += n_p
                v9_moves_by_st[tag]["mps_w"] += mps * n_p
                for k in v9_keys:
                    v9_telem[k] += int(s9.get(k, 0))
                    v9_telem[f"{tag}_{k}"] += int(s9.get(k, 0))

    assert len(v8_map) == 60 and len(v9_map) == 60, f"Expected 60 rows, got v8={len(v8_map)} v9={len(v9_map)}"

    rows_best: List[tuple[str, str]] = []
    rows_v9: List[tuple[str, str]] = []
    rows_v8: List[tuple[str, str]] = []
    per_puzzle: List[dict] = []
    strata_agg: Dict[str, Dict[str, Any]] = defaultdict(lambda: {
        "puzzles": 0, "targets": 0,
        "init_ops": 0, "v8_ops": 0, "v9_ops": 0, "best_ops": 0,
        "init_pk48": 0, "v8_pk48": 0, "v9_pk48": 0, "best_pk48": 0,
        "v9_wins": 0, "v8_wins": 0, "ties": 0,
        "v9_improved_vs_init": 0, "v8_improved_vs_init": 0,
    })

    for pid in all_ids:
        pz = puzzles[pid]
        m = meta_by_id[pid]
        st = m["stratum"]

        vr_init = verify_program(pz, init_map[pid], program_json=init_map[pid])
        vr_v8 = verify_program(pz, v8_map[pid], program_json=v8_map[pid])
        vr_v9 = verify_program(pz, v9_map[pid], program_json=v9_map[pid])
        if not (vr_init.valid and vr_v8.valid and vr_v9.valid):
            raise RuntimeError(
                f"Invalid program on {pid}: init={vr_init.error} v8={vr_v8.error} v9={vr_v9.error}"
            )
        if vr_v8.length > vr_init.length:
            raise RuntimeError(f"v8 regressed on {pid}: {vr_init.length} -> {vr_v8.length}")
        if vr_v9.length > vr_init.length:
            raise RuntimeError(f"v9 regressed on {pid}: {vr_init.length} -> {vr_v9.length}")

        # Monotone best (prefer v9 on tie with v8, prefer init on tie with both)
        cands = [
            (vr_init.length, vr_init.peak_live_regs, 0, "init", init_map[pid], vr_init),
            (vr_v8.length,   vr_v8.peak_live_regs,   2, "v8",   v8_map[pid],   vr_v8),
            (vr_v9.length,   vr_v9.peak_live_regs,   1, "v9",   v9_map[pid],   vr_v9),
        ]
        cands.sort(key=lambda t: (t[0], t[1], t[2]))
        best_src = cands[0][3]
        best_prog = cands[0][4]
        vr_best = cands[0][5]

        rows_best.append((pid, best_prog))
        rows_v9.append((pid, v9_map[pid]))
        rows_v8.append((pid, v8_map[pid]))

        sa = strata_agg[st]
        sa["puzzles"] += 1
        sa["targets"] += len(pz.targets)
        sa["init_ops"] += vr_init.length
        sa["v8_ops"] += vr_v8.length
        sa["v9_ops"] += vr_v9.length
        sa["best_ops"] += vr_best.length
        sa["init_pk48"] += int(vr_init.peak_live_regs == 48)
        sa["v8_pk48"] += int(vr_v8.peak_live_regs == 48)
        sa["v9_pk48"] += int(vr_v9.peak_live_regs == 48)
        sa["best_pk48"] += int(vr_best.peak_live_regs == 48)
        if vr_v9.length < vr_v8.length:
            sa["v9_wins"] += 1
        elif vr_v8.length < vr_v9.length:
            sa["v8_wins"] += 1
        else:
            sa["ties"] += 1
        sa["v9_improved_vs_init"] += int(vr_v9.length < vr_init.length)
        sa["v8_improved_vs_init"] += int(vr_v8.length < vr_init.length)

        per_puzzle.append({
            "id": pid,
            "stratum": st,
            "family": m["family"],
            "bits": m["bits"],
            "n_targets": len(pz.targets),
            "init_ops": vr_init.length,
            "v8_ops": vr_v8.length,
            "v9_ops": vr_v9.length,
            "best_ops": vr_best.length,
            "v8_delta": vr_v8.length - vr_init.length,
            "v9_delta": vr_v9.length - vr_init.length,
            "v9_vs_v8": vr_v9.length - vr_v8.length,
            "init_peak": vr_init.peak_live_regs,
            "v8_peak": vr_v8.peak_live_regs,
            "v9_peak": vr_v9.peak_live_regs,
            "best_peak": vr_best.peak_live_regs,
            "best_src": best_src,
        })

    write_csv_rows(BEST_CSV, rows_best)
    write_csv_rows(V9_ONLY_CSV, rows_v9)
    write_csv_rows(V8_ONLY_CSV, rows_v8)

    tot_init = sum(r["init_ops"] for r in per_puzzle)
    tot_v8 = sum(r["v8_ops"] for r in per_puzzle)
    tot_v9 = sum(r["v9_ops"] for r in per_puzzle)
    tot_best = sum(r["best_ops"] for r in per_puzzle)

    throughput = {}
    for st in ("ind_56_60", "ind_mix_46_55", "shared_mult"):
        n8 = max(1, v8_moves_by_st[st]["puzzles"])
        n9 = max(1, v9_moves_by_st[st]["puzzles"])
        mps8 = v8_moves_by_st[st]["mps_w"] / n8
        mps9 = v9_moves_by_st[st]["mps_w"] / n9
        throughput[st] = {
            "v8_moves": v8_moves_by_st[st]["moves"],
            "v9_moves": v9_moves_by_st[st]["moves"],
            "v8_mps_per_thread": round(mps8, 2),
            "v9_mps_per_thread": round(mps9, 2),
            "ratio_v9_over_v8": round(mps9 / max(1e-9, mps8), 3),
        }

    tot_v8_moves = sum(v8_moves_by_st[st]["moves"] for st in ("ind_56_60", "ind_mix_46_55", "shared_mult"))
    tot_v9_moves = sum(v9_moves_by_st[st]["moves"] for st in ("ind_56_60", "ind_mix_46_55", "shared_mult"))

    analysis = {
        "batch_id": manifest["batch_id"],
        "init_1000_ops": manifest["init_1000_ops"],
        "totals": {
            "puzzles": 60,
            "init_ops": tot_init,
            "v8_ops": tot_v8,
            "v9_ops": tot_v9,
            "best_ops": tot_best,
            "v8_delta": tot_v8 - tot_init,
            "v9_delta": tot_v9 - tot_init,
            "v9_vs_v8": tot_v9 - tot_v8,
            "best_delta": tot_best - tot_init,
            "v9_wins": sum(s["v9_wins"] for s in strata_agg.values()),
            "v8_wins": sum(s["v8_wins"] for s in strata_agg.values()),
            "ties": sum(s["ties"] for s in strata_agg.values()),
            "v9_improved_vs_init": sum(s["v9_improved_vs_init"] for s in strata_agg.values()),
            "v8_improved_vs_init": sum(s["v8_improved_vs_init"] for s in strata_agg.values()),
            "init_pk48": sum(s["init_pk48"] for s in strata_agg.values()),
            "v8_pk48": sum(s["v8_pk48"] for s in strata_agg.values()),
            "v9_pk48": sum(s["v9_pk48"] for s in strata_agg.values()),
            "best_pk48": sum(s["best_pk48"] for s in strata_agg.values()),
            "v8_total_moves": tot_v8_moves,
            "v9_total_moves": tot_v9_moves,
            "moves_ratio_v9_over_v8": round(tot_v9_moves / max(1, tot_v8_moves), 3),
        },
        "strata": dict(strata_agg),
        "throughput": throughput,
        "v8_telemetry": dict(v8_telem),
        "v9_telemetry": dict(v9_telem),
        "shard_summaries": shard_summaries,
        "per_puzzle": per_puzzle,
    }
    ANALYSIS_JSON.write_text(json.dumps(analysis, indent=2) + "\n", encoding="utf-8")

    t = analysis["totals"]
    print(
        f"[FINALIZE H2H60] 60/60 VALID | init={t['init_ops']} "
        f"v8={t['v8_ops']}({t['v8_delta']:+d}) "
        f"v9={t['v9_ops']}({t['v9_delta']:+d}) "
        f"v9_vs_v8={t['v9_vs_v8']:+d} "
        f"W/L/T={t['v9_wins']}/{t['v8_wins']}/{t['ties']} "
        f"monotone_best={t['best_ops']}({t['best_delta']:+d})",
        flush=True,
    )
    for st in ("ind_56_60", "ind_mix_46_55", "shared_mult"):
        s = strata_agg[st]
        tp = throughput[st]
        print(
            f"  [{st}] init={s['init_ops']} v8={s['v8_ops']}({s['v8_ops']-s['init_ops']:+d}) "
            f"v9={s['v9_ops']}({s['v9_ops']-s['init_ops']:+d}) "
            f"v9_vs_v8={s['v9_ops']-s['v8_ops']:+d} W/L/T={s['v9_wins']}/{s['v8_wins']}/{s['ties']} "
            f"mps={tp['v8_mps_per_thread']}->{tp['v9_mps_per_thread']} ({tp['ratio_v9_over_v8']}x)",
            flush=True,
        )
    print(
        f"  [v9 telem] 17E: hits={v9_telem['exact_d2_hits_17e']} acc={v9_telem['exact_d2_accepts_17e']} imp={v9_telem['exact_d2_improves_17e']} | "
        f"17F: hits={v9_telem['exact_d2_hits_17f']} acc={v9_telem['exact_d2_accepts_17f']} imp={v9_telem['exact_d2_improves_17f']} | "
        f"M19: tries={v9_telem['soft_cap_rescue_tries']} sched={v9_telem['soft_cap_rescued_sched']} remat={v9_telem['soft_cap_rescued_remat']}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
