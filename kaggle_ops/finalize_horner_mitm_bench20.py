#!/usr/bin/env python3
"""Verify all 4 stages of the remote Kaggle Horner MITM bench20 run, monotone-merge into
runs/horner_mitm/horner_mitm_bench20_best.csv, and emit full causal attribution JSON.
Does NOT touch store/ or submissions/cleanroom_wave8_current.csv.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import Dict, List

WORKSPACE_ROOT = Path("/home/cataluna84/Documents/Workspace/santa_2026_kaggle")
sys.path.insert(0, str(WORKSPACE_ROOT))

from src.verifier import load_puzzles, verify_program

csv.field_size_limit(16 * 1024 * 1024)

RUN_DIR = WORKSPACE_ROOT / "runs/horner_mitm"
REM_DIR = RUN_DIR / "remote_output"

BAND_MAP: Dict[str, str] = {
    "scored_0703": "ind_40b", "scored_0724": "ind_40b", "scored_0239": "ind_40b",
    "scored_0544": "ind_40b", "scored_0765": "ind_40b",
    "scored_0837": "ind_50b", "scored_0905": "ind_50b", "scored_0702": "ind_50b",
    "scored_0661": "ind_50b", "scored_1000": "ind_50b",
    "scored_0671": "mix_53_55b", "scored_0037": "mix_53_55b",
    "scored_0255": "ind_60b", "scored_0728": "ind_60b", "scored_0982": "ind_60b",
    "scored_0848": "ind_60b", "scored_0051": "ind_60b", "scored_0218": "ind_60b",
    "scored_0119": "mix_60b", "scored_0819": "mix_60b",
}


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


def main() -> int:
    puzzles = load_puzzles(WORKSPACE_ROOT / "data/puzzles.csv")
    ids = [ln.strip() for ln in (RUN_DIR / "bench20_ids.txt").read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(ids) == 20

    init_map = load_csv_map(RUN_DIR / "init_141576.csv")
    warm_map = load_csv_map(REM_DIR / "horner_warm.csv")
    cold_map = load_csv_map(REM_DIR / "horner_cold.csv")
    twh_map = load_csv_map(REM_DIR / "tw6_from_horner.csv")
    twc_map = load_csv_map(REM_DIR / "tw6_init_only.csv")

    stages = {
        "init": init_map,
        "horner_warm": warm_map,
        "horner_cold": cold_map,
        "tw6_from_horner": twh_map,
        "tw6_init_only": twc_map,
    }

    per_puzzle: List[dict] = []
    best_rows: List[tuple[str, str]] = []
    best_horner_only_rows: List[tuple[str, str]] = []

    for pid in ids:
        pz = puzzles[pid]
        sum_bits = sum(t.bit_length() for t in pz.targets)
        max_bits = max(t.bit_length() for t in pz.targets)
        ceil_ratio = max(pz.targets) / pz.value_limit
        row: dict = {
            "id": pid,
            "band": BAND_MAP[pid],
            "max_bits": max_bits,
            "sum_bits": sum_bits,
            "ceil_ratio": round(ceil_ratio, 4),
        }

        best_len = 10**9
        best_pk = 99
        best_prog = None
        best_src = None

        ho_len = 10**9
        ho_pk = 99
        ho_prog = None

        for sname, mp in stages.items():
            pstr = mp[pid]
            vr = verify_program(pz, pstr, program_json=pstr)
            if not vr.valid:
                raise RuntimeError(f"VERIFICATION FAILED: stage={sname} puzzle={pid}: {vr.error}")
            row[f"{sname}_ops"] = vr.length
            row[f"{sname}_pk"] = vr.peak_live_regs
            row[f"{sname}_bop"] = round(sum_bits / vr.length, 3)

            if vr.length < best_len or (vr.length == best_len and vr.peak_live_regs < best_pk):
                best_len = vr.length
                best_pk = vr.peak_live_regs
                best_prog = pstr
                best_src = sname

            if sname in ("init", "horner_warm", "horner_cold", "tw6_from_horner"):
                if vr.length < ho_len or (vr.length == ho_len and vr.peak_live_regs < ho_pk):
                    ho_len = vr.length
                    ho_pk = vr.peak_live_regs
                    ho_prog = pstr

        row["best_ops"] = best_len
        row["best_pk"] = best_pk
        row["best_src"] = best_src
        row["delta_warm"] = row["horner_warm_ops"] - row["init_ops"]
        row["delta_twh"] = row["tw6_from_horner_ops"] - row["init_ops"]
        row["delta_ctrl"] = row["tw6_init_only_ops"] - row["init_ops"]
        row["causal_twh_vs_ctrl"] = row["tw6_from_horner_ops"] - row["tw6_init_only_ops"]
        row["delta_best"] = best_len - row["init_ops"]
        per_puzzle.append(row)
        assert best_prog is not None and ho_prog is not None
        best_rows.append((pid, best_prog))
        best_horner_only_rows.append((pid, ho_prog))

    # Write monotone-merged best CSV (all stages) and Horner-arm-only best CSV
    best_csv = RUN_DIR / "horner_mitm_bench20_best.csv"
    with best_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["id", "program"])
        w.writerows(best_rows)

    ho_csv = RUN_DIR / "horner_mitm_bench20_horner_arm.csv"
    with ho_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["id", "program"])
        w.writerows(best_horner_only_rows)

    # Aggregate totals + per-band summaries
    def agg(rows: List[dict]) -> dict:
        sb = sum(r["sum_bits"] for r in rows)
        out = {"n": len(rows), "sum_bits": sb}
        for k in ("init", "horner_warm", "horner_cold", "tw6_from_horner", "tw6_init_only", "best"):
            ops = sum(r[f"{k}_ops"] for r in rows)
            pk48 = sum(1 for r in rows if r[f"{k}_pk"] == 48)
            out[f"{k}_ops"] = ops
            out[f"{k}_pk48"] = pk48
            out[f"{k}_bop"] = round(sb / ops, 3) if ops else 0.0
        out["delta_warm"] = out["horner_warm_ops"] - out["init_ops"]
        out["delta_twh"] = out["tw6_from_horner_ops"] - out["init_ops"]
        out["delta_ctrl"] = out["tw6_init_only_ops"] - out["init_ops"]
        out["causal_twh_vs_ctrl"] = out["tw6_from_horner_ops"] - out["tw6_init_only_ops"]
        out["delta_best"] = out["best_ops"] - out["init_ops"]
        return out

    bands = {}
    for b in ("ind_40b", "ind_50b", "mix_53_55b", "ind_60b", "mix_60b"):
        sub = [r for r in per_puzzle if r["band"] == b]
        if sub:
            bands[b] = agg(sub)

    summary = {
        "overall": agg(per_puzzle),
        "by_band": bands,
        "per_puzzle": per_puzzle,
    }
    (RUN_DIR / "finalized_attribution.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    ov = summary["overall"]
    print(
        f"[VERIFIED 20/20] init={ov['init_ops']} (pk48={ov['init_pk48']}) | "
        f"horner_warm={ov['horner_warm_ops']} ({ov['delta_warm']:+d}, b/op={ov['horner_warm_bop']}) | "
        f"horner_cold={ov['horner_cold_ops']} (b/op={ov['horner_cold_bop']}) | "
        f"tw6_horner={ov['tw6_from_horner_ops']} ({ov['delta_twh']:+d}) | "
        f"tw6_ctrl={ov['tw6_init_only_ops']} ({ov['delta_ctrl']:+d}) | "
        f"CAUSAL(twh-ctrl)={ov['causal_twh_vs_ctrl']:+d} | "
        f"monotone_best={ov['best_ops']} ({ov['delta_best']:+d}, pk48={ov['best_pk48']})"
    )
    print("\nBy band:")
    for b, d in bands.items():
        print(
            f"  {b:11s} (n={d['n']}): init={d['init_ops']:4d} warm={d['horner_warm_ops']:4d}({d['delta_warm']:+3d}) "
            f"cold={d['horner_cold_ops']:4d}(b/op={d['horner_cold_bop']:.2f}) "
            f"twh={d['tw6_from_horner_ops']:4d}({d['delta_twh']:+3d}) "
            f"ctrl={d['tw6_init_only_ops']:4d}({d['delta_ctrl']:+3d}) "
            f"causal={d['causal_twh_vs_ctrl']:+3d} best={d['best_ops']:4d}({d['delta_best']:+3d})"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
