"""Unified benchmark evaluation CLI for Santa 2026 candidate programs and submissions.

Evaluates a submission CSV, directory of per-puzzle JSONs, single JSON mapping,
or the current clean-room store itself (`--candidate store`) against:
  - `dev40`        : Locked 40-puzzle Tier 1 Dev Bench (32 scored + 8 practice)
  - `dev40_scored` : The 32 scored puzzles of dev40 (for scored-only CSVs)
  - `scored`       : All 1,000 scored puzzles (data/puzzles.csv)
  - `practice`     : All 200 practice puzzles (data/practice_puzzles.csv)

Reports exact score, validity, ops/target, bank/excess ops/target above LB,
per-family breakdown, ceiling-band breakdown, peak-48-register counts, delta vs
current clean-room store, and external benchmark gaps.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from src.analyzer import CEILING_BANDS, FAMILIES_ALL, ceiling_band_of
from src.store import BestProgramStore
from src.verifier import Puzzle, VerifyResult, load_puzzles, verify_program

PUBLIC_FRONTIER_SCORE = 125132
LB_TOP1_SCORE = 122596
SCORED_LOWER_BOUND_C = 26898


def _load_candidate_raw(
    candidate: str, store: BestProgramStore
) -> dict[str, Any]:
    """Load candidate programs without blocking sample_submission (for read-only eval)."""
    if candidate == "store":
        entries = store.load_all()
        return {pid: e["program"] for pid, e in entries.items()}

    p = Path(candidate)
    if not p.exists():
        raise FileNotFoundError(f"Candidate path does not exist: {p}")

    if p.is_dir():
        out: dict[str, Any] = {}
        for fp in sorted(p.glob("*.json")):
            with open(fp, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict) and "program" in data:
                out[str(data.get("id", fp.stem))] = data["program"]
            elif isinstance(data, list):
                out[fp.stem] = data
            else:
                raise ValueError(f"Unrecognized JSON structure in {fp}")
        return out

    if p.suffix.lower() == ".csv":
        prev_limit = csv.field_size_limit()
        csv.field_size_limit(max(prev_limit, 16 * 1024 * 1024))
        out = {}
        try:
            with open(p, "r", newline="", encoding="utf-8") as f:
                reader = csv.reader(f)
                header = next(reader, None)
                if header != ["id", "program"]:
                    raise ValueError(f"CSV header must be ['id', 'program'], got {header!r}")
                for line_no, row in enumerate(reader, start=2):
                    if len(row) != 2:
                        raise ValueError(f"Line {line_no}: expected 2 columns, got {len(row)}")
                    pid, prog_str = row
                    if pid in out:
                        raise ValueError(f"Line {line_no}: duplicate puzzle id {pid!r}")
                    out[pid] = prog_str
        finally:
            csv.field_size_limit(prev_limit)
        return out

    if p.suffix.lower() == ".json":
        with open(p, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict) and "program" in data and "id" in data:
            return {str(data["id"]): data["program"]}
        if isinstance(data, dict):
            return {str(k): v for k, v in data.items()}
        raise ValueError(f"Unrecognized JSON file format in {p}")

    raise ValueError(f"Unsupported candidate format: {p}")


def evaluate_suite(
    candidate: str,
    suite: str,
    *,
    puzzles_csv: Path = Path("data/puzzles.csv"),
    practice_csv: Path = Path("data/practice_puzzles.csv"),
    metadata_json: Path = Path("benchmarks/scored_metadata.json"),
    dev40_json: Path = Path("benchmarks/dev40.json"),
    store_dir: Path = Path("store"),
) -> dict[str, Any]:
    scored_puzzles = load_puzzles(puzzles_csv)
    practice_puzzles = load_puzzles(practice_csv)
    all_puzzles: dict[str, Puzzle] = {**scored_puzzles, **practice_puzzles}

    with open(metadata_json, "r", encoding="utf-8") as f:
        meta_doc = json.load(f)
    scored_meta: dict[str, dict[str, Any]] = meta_doc["puzzles"]

    with open(dev40_json, "r", encoding="utf-8") as f:
        dev40_doc = json.load(f)

    # Determine target puzzle IDs and per-puzzle metadata (family, ceiling band, sample len)
    suite_ids: list[str] = []
    puzzle_info: dict[str, dict[str, Any]] = {}

    if suite in ("dev40", "dev40_scored"):
        for item in dev40_doc["puzzles"]:
            if suite == "dev40_scored" and item["dataset"] != "scored":
                continue
            pid = item["id"]
            suite_ids.append(pid)
            puzzle_info[pid] = {
                "family": item["family"],
                "tier": item["tier"],
                "ceiling_band": item["ceiling_band"],
                "sample_submission_length": item["sample_submission_length"],
            }
    elif suite == "scored":
        for pid in scored_puzzles:
            suite_ids.append(pid)
            m = scored_meta[pid]
            puzzle_info[pid] = {
                "family": m["predicted_family"],
                "tier": m["predicted_tier"],
                "ceiling_band": m["ceiling_band"],
                "sample_submission_length": m["sample_submission_length"],
            }
    elif suite == "practice":
        for pid, p in practice_puzzles.items():
            suite_ids.append(pid)
            ratio = max(p.targets) / p.value_limit
            puzzle_info[pid] = {
                "family": p.family or "unknown",
                "tier": p.design_tier or "unknown",
                "ceiling_band": ceiling_band_of(ratio),
                "sample_submission_length": None,
            }
    else:
        raise ValueError(f"Unknown suite {suite!r}")

    store = BestProgramStore(
        store_dir=store_dir, puzzles_csv=puzzles_csv, practice_csv=practice_csv
    )
    store_entries = store.load_all(suite_ids)
    raw_cands = _load_candidate_raw(candidate, store)

    per_puzzle: dict[str, VerifyResult] = {}
    missing_ids: list[str] = []
    errors: list[str] = []

    for pid in suite_ids:
        if pid not in raw_cands:
            missing_ids.append(pid)
            continue
        p = all_puzzles[pid]
        raw = raw_cands[pid]
        if isinstance(raw, str):
            vr = verify_program(p, raw, program_json=raw, compute_diagnostics=True)
        else:
            vr = verify_program(p, raw, compute_diagnostics=True)
        per_puzzle[pid] = vr
        if not vr.valid:
            errors.append(f"{pid}: {vr.error}")

    def _agg_subset(pids: list[str]) -> dict[str, Any]:
        present = [pid for pid in pids if pid in per_puzzle]
        valid_ids = [pid for pid in present if per_puzzle[pid].valid]
        total_ops = sum(per_puzzle[pid].length for pid in valid_ids)
        tot_targets = sum(len(set(all_puzzles[pid].targets)) for pid in valid_ids)
        tot_lb = sum(all_puzzles[pid].missing_targets_lb for pid in valid_ids)
        peak48 = sum(1 for pid in valid_ids if per_puzzle[pid].peak_live_at_cap)
        def48 = sum(1 for pid in valid_ids if per_puzzle[pid].regs_defined_at_cap)
        peaks = [per_puzzle[pid].peak_live_regs for pid in valid_ids]
        lens = [per_puzzle[pid].length for pid in valid_ids]

        # Compare against clean-room store on overlapping valid puzzles
        overlap = [pid for pid in valid_ids if pid in store_entries]
        store_sum = sum(int(store_entries[pid]["length"]) for pid in overlap)
        cand_overlap_sum = sum(per_puzzle[pid].length for pid in overlap)
        improved = sum(
            1 for pid in overlap if per_puzzle[pid].length < int(store_entries[pid]["length"])
        )
        regressed = sum(
            1 for pid in overlap if per_puzzle[pid].length > int(store_entries[pid]["length"])
        )
        tied = len(overlap) - improved - regressed
        net_merge_gain = sum(
            min(per_puzzle[pid].length, int(store_entries[pid]["length"]))
            - int(store_entries[pid]["length"])
            for pid in overlap
        )
        new_vs_store = len(valid_ids) - len(overlap)

        # Sample submission baseline comparison where available
        sample_ids = [
            pid
            for pid in valid_ids
            if puzzle_info[pid]["sample_submission_length"] is not None
        ]
        sample_sum = sum(
            int(puzzle_info[pid]["sample_submission_length"]) for pid in sample_ids
        )
        cand_sample_sum = sum(per_puzzle[pid].length for pid in sample_ids)

        return {
            "expected": len(pids),
            "present": len(present),
            "valid": len(valid_ids),
            "total_ops": total_ops,
            "total_targets": tot_targets,
            "missing_targets_lb": tot_lb,
            "ops_per_target": round(total_ops / tot_targets, 4) if tot_targets else 0.0,
            "ops_per_missing_target": round(total_ops / tot_lb, 4) if tot_lb else 0.0,
            "bank_excess_ops_per_target": (
                round((total_ops - tot_lb) / tot_targets, 4) if tot_targets else 0.0
            ),
            "median_length": round(float(np.median(lens)), 1) if lens else 0.0,
            "max_length": max(lens) if lens else 0,
            "max_bytes": max((per_puzzle[pid].byte_length for pid in valid_ids), default=0),
            "peak_live_48_count": peak48,
            "regs_defined_48_count": def48,
            "median_peak_live_regs": round(float(np.median(peaks)), 1) if peaks else 0.0,
            "max_peak_live_regs": max(peaks) if peaks else 0,
            "vs_store": {
                "overlap": len(overlap),
                "new_coverage": new_vs_store,
                "store_sum": store_sum,
                "candidate_overlap_sum": cand_overlap_sum,
                "delta": (cand_overlap_sum - store_sum) if overlap else None,
                "net_merge_delta": net_merge_gain if overlap else None,
                "improved": improved,
                "tied": tied,
                "regressed": regressed,
            },
            "vs_sample_baseline": (
                {
                    "count": len(sample_ids),
                    "sample_sum": sample_sum,
                    "candidate_sum": cand_sample_sum,
                    "delta": cand_sample_sum - sample_sum,
                    "ratio": round(cand_sample_sum / sample_sum, 4) if sample_sum else None,
                }
                if sample_ids
                else None
            ),
        }

    overall = _agg_subset(suite_ids)
    all_valid = (
        len(missing_ids) == 0
        and len(errors) == 0
        and overall["valid"] == len(suite_ids)
    )

    by_family: dict[str, Any] = {}
    for fam in FAMILIES_ALL:
        fpids = [pid for pid in suite_ids if puzzle_info[pid]["family"] == fam]
        if fpids:
            by_family[fam] = _agg_subset(fpids)

    by_ceiling: dict[str, Any] = {}
    for band in CEILING_BANDS:
        bpids = [pid for pid in suite_ids if puzzle_info[pid]["ceiling_band"] == band]
        if bpids:
            by_ceiling[band] = _agg_subset(bpids)

    benchmarks: dict[str, Any] | None = None
    if suite == "scored" and all_valid:
        benchmarks = {
            "lower_bound_C": SCORED_LOWER_BOUND_C,
            "gap_above_LB_C": overall["total_ops"] - SCORED_LOWER_BOUND_C,
            "public_frontier": PUBLIC_FRONTIER_SCORE,
            "delta_vs_public_frontier": overall["total_ops"] - PUBLIC_FRONTIER_SCORE,
            "lb_top1": LB_TOP1_SCORE,
            "delta_vs_lb_top1": overall["total_ops"] - LB_TOP1_SCORE,
        }

    return {
        "suite": suite,
        "candidate": candidate,
        "all_valid": all_valid,
        "missing_count": len(missing_ids),
        "missing_preview": missing_ids[:10],
        "error_count": len(errors),
        "errors_preview": errors[:20],
        "overall": overall,
        "by_family": by_family,
        "by_ceiling_band": by_ceiling,
        "external_benchmarks": benchmarks,
    }


def format_report(rep: dict[str, Any]) -> str:
    ov = rep["overall"]
    lines: list[str] = []
    status = "VALID (COMPLETE)" if rep["all_valid"] else "INCOMPLETE / INVALID"
    lines.append(f"=== Santa 2026 Eval: suite={rep['suite']} | candidate={rep['candidate']} ===")
    lines.append(
        f"Status: {status} | Valid: {ov['valid']}/{ov['expected']} "
        f"(present={ov['present']}, missing={rep['missing_count']}, errors={rep['error_count']})"
    )
    lines.append(
        f"Score: {ov['total_ops']:,} ops | Targets: {ov['total_targets']:,} (LB={ov['missing_targets_lb']:,}) | "
        f"Ops/target: {ov['ops_per_target']:.4f} | Bank/excess ops/target: {ov['bank_excess_ops_per_target']:.4f}"
    )
    lines.append(
        f"Limits & Regs: max_len={ov['max_length']}/4096 | max_bytes={ov['max_bytes']:,}/131,072 | "
        f"peak_live==48: {ov['peak_live_48_count']} | regs_defined==48: {ov['regs_defined_48_count']} | "
        f"med/max peak_live: {ov['median_peak_live_regs']}/{ov['max_peak_live_regs']}"
    )

    vs = ov["vs_store"]
    if vs["overlap"] > 0:
        lines.append(
            f"Vs Store: overlap={vs['overlap']} (new={vs['new_coverage']}) | "
            f"delta={vs['delta']:+,} (net_merge={vs['net_merge_delta']:+,}) | "
            f"improved={vs['improved']} tied={vs['tied']} regressed={vs['regressed']}"
        )
    else:
        lines.append(
            f"Vs Store: overlap=0 (store empty on this suite; candidate covers {vs['new_coverage']} new puzzles)"
        )

    vsamp = ov["vs_sample_baseline"]
    if vsamp is not None:
        lines.append(
            f"Vs Sample Baseline #0 ({vsamp['count']} scored): "
            f"cand={vsamp['candidate_sum']:,} vs sample={vsamp['sample_sum']:,} "
            f"(delta={vsamp['delta']:+,}, ratio={vsamp['ratio']:.4f}x)"
        )

    if rep["external_benchmarks"] is not None:
        eb = rep["external_benchmarks"]
        lines.append(
            f"External Targets: vs Public Frontier (125,132) = {eb['delta_vs_public_frontier']:+,} | "
            f"vs #1 LB (122,596) = {eb['delta_vs_lb_top1']:+,} | above LB C (26,898) = {eb['gap_above_LB_C']:+,}"
        )

    lines.append("\nPer-Family Breakdown:")
    lines.append(
        f"  {'family':15s} {'valid':>8s} {'ops':>10s} {'ops/t':>8s} {'bank/t':>8s} "
        f"{'pk48':>5s} {'vs_store':>10s}"
    )
    for fam, d in rep["by_family"].items():
        d_str = (
            f"{d['vs_store']['delta']:+,d}"
            if d["vs_store"]["delta"] is not None
            else "n/a"
        )
        lines.append(
            f"  {fam:15s} {d['valid']:3d}/{d['expected']:<4d} {d['total_ops']:10,d} "
            f"{d['ops_per_target']:8.3f} {d['bank_excess_ops_per_target']:8.3f} "
            f"{d['peak_live_48_count']:5d} {d_str:>10s}"
        )

    lines.append("\nPer-Ceiling-Band Breakdown (max(T)/limit):")
    lines.append(
        f"  {'band':15s} {'valid':>8s} {'ops':>10s} {'ops/t':>8s} {'bank/t':>8s} "
        f"{'pk48':>5s} {'vs_store':>10s}"
    )
    for band, d in rep["by_ceiling_band"].items():
        d_str = (
            f"{d['vs_store']['delta']:+,d}"
            if d["vs_store"]["delta"] is not None
            else "n/a"
        )
        lines.append(
            f"  {band:15s} {d['valid']:3d}/{d['expected']:<4d} {d['total_ops']:10,d} "
            f"{d['ops_per_target']:8.3f} {d['bank_excess_ops_per_target']:8.3f} "
            f"{d['peak_live_48_count']:5d} {d_str:>10s}"
        )

    if rep["errors_preview"]:
        lines.append(f"\nErrors ({rep['error_count']}):")
        for e in rep["errors_preview"]:
            lines.append(f"  - {e}")

    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate candidate Santa 2026 solutions on dev40, scored, or practice."
    )
    parser.add_argument(
        "--candidate",
        required=True,
        help="Path to CSV, dir of <id>.json, JSON map, or 'store'.",
    )
    parser.add_argument(
        "--suite",
        choices=("dev40", "dev40_scored", "scored", "practice"),
        default="dev40",
        help="Benchmark suite (default: dev40).",
    )
    parser.add_argument("--store-dir", default="store")
    parser.add_argument("--puzzles", default="data/puzzles.csv")
    parser.add_argument("--practice", default="data/practice_puzzles.csv")
    parser.add_argument("--metadata", default="benchmarks/scored_metadata.json")
    parser.add_argument("--dev40", default="benchmarks/dev40.json")
    parser.add_argument("--allow-partial", action="store_true")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--out-json", default=None)
    parser.add_argument("--wandb", dest="wandb", action="store_true", default=None, help="Force enable W&B logging.")
    parser.add_argument("--no-wandb", dest="wandb", action="store_false", help="Disable W&B logging.")
    parser.add_argument("--wandb-name", default=None, help="Optional W&B run name.")
    parser.add_argument("--wandb-group", default=None, help="Optional W&B group.")
    parser.add_argument("--wandb-tags", default="", help="Comma-separated W&B tags.")
    args = parser.parse_args(argv)

    rep = evaluate_suite(
        candidate=args.candidate,
        suite=args.suite,
        puzzles_csv=Path(args.puzzles),
        practice_csv=Path(args.practice),
        metadata_json=Path(args.metadata),
        dev40_json=Path(args.dev40),
        store_dir=Path(args.store_dir),
    )

    if args.out_json:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        with open(out_p, "w", encoding="utf-8") as f:
            json.dump(rep, f, indent=2)

    if args.json:
        print(json.dumps(rep, indent=2))
    else:
        print(format_report(rep))

    try:
        from src.wandb_logger import log_eval_report

        tags = [t.strip() for t in args.wandb_tags.split(",") if t.strip()]
        log_eval_report(
            rep,
            run_name=args.wandb_name,
            group=args.wandb_group,
            tags=tags or None,
            explicit=args.wandb,
        )
    except Exception:
        pass

    if rep["all_valid"]:
        return 0
    if args.allow_partial and rep["error_count"] == 0 and rep["overall"]["valid"] > 0:
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
