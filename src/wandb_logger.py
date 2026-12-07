"""Weights & Biases (W&B) experiment tracking helpers for Santa 2026 clean-room runs.

Loads credentials and project defaults from the workspace `.env` file
(`WANDB_API_KEY`, `WANDB_PROJECT`, `WANDB_ENTITY`) without ever printing secrets.
Automatically disables itself under unit tests or when `WANDB_MODE=disabled` /
`WANDB_DISABLED=true` / `SANTA_DISABLE_WANDB=1`.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ENV_PATH = WORKSPACE_ROOT / ".env"

EXTERNAL_PUBLIC_FRONTIER = 125_132
EXTERNAL_LB_TOP1 = 122_596
EXTERNAL_LB_C = 26_898


def load_wandb_env(env_path: Path | None = None) -> dict[str, Any]:
    """Load `.env` into process environment (non-destructively) and return safe status."""
    path = env_path or DEFAULT_ENV_PATH
    if path.exists():
        try:
            from dotenv import load_dotenv

            load_dotenv(dotenv_path=path, override=False)
        except Exception:
            # Minimal fallback parser if python-dotenv is unavailable
            for raw in path.read_text(encoding="utf-8").splitlines():
                line = raw.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                k = k.strip()
                v = v.strip().strip('"').strip("'")
                if k and k not in os.environ:
                    os.environ[k] = v

    mode = os.environ.get("WANDB_MODE", "").strip().lower()
    disabled_flag = os.environ.get("WANDB_DISABLED", "").strip().lower() in (
        "1",
        "true",
        "yes",
    ) or os.environ.get("SANTA_DISABLE_WANDB", "").strip().lower() in (
        "1",
        "true",
        "yes",
    )
    in_tests = ("unittest" in sys.modules) or ("pytest" in sys.modules)
    project = os.environ.get("WANDB_PROJECT", "santa_2026_kaggle").strip() or "santa_2026_kaggle"
    entity = os.environ.get("WANDB_ENTITY", "").strip() or None
    has_api_key = bool(os.environ.get("WANDB_API_KEY", "").strip())

    return {
        "project": project,
        "entity": entity,
        "has_api_key": has_api_key,
        "mode": mode or "online",
        "disabled": disabled_flag or mode == "disabled",
        "in_tests": in_tests,
    }


def is_wandb_enabled(explicit: bool | None = None, env_path: Path | None = None) -> bool:
    """Return True if W&B logging should run for this invocation."""
    if explicit is False:
        return False
    info = load_wandb_env(env_path)
    if info["disabled"]:
        return False
    if explicit is None and info["in_tests"]:
        return False
    if info["mode"] == "offline":
        return True
    return bool(info["has_api_key"])


def flatten_eval_metrics(rep: Mapping[str, Any], prefix: str = "eval") -> dict[str, float | int]:
    """Convert an `src.eval_bench.evaluate_suite` report into flat W&B scalar metrics."""
    metrics: dict[str, float | int] = {}
    ov = rep.get("overall", {})
    for key in (
        "total_ops",
        "valid",
        "expected",
        "present",
        "total_targets",
        "missing_targets_lb",
        "ops_per_target",
        "bank_excess_ops_per_target",
        "max_length",
        "max_bytes",
        "peak_live_48_count",
        "regs_defined_48_count",
        "median_peak_live_regs",
        "max_peak_live_regs",
        "error_count",
    ):
        val = ov.get(key)
        if isinstance(val, (int, float)):
            metrics[f"{prefix}/{key}"] = val

    vs = ov.get("vs_store") or {}
    for key in ("overlap", "new_coverage", "delta", "net_merge_delta", "improved", "tied", "regressed"):
        val = vs.get(key)
        if isinstance(val, (int, float)):
            metrics[f"{prefix}/vs_store_{key}"] = val

    vsamp = ov.get("vs_sample_baseline")
    if isinstance(vsamp, Mapping):
        for key in ("delta", "ratio"):
            val = vsamp.get(key)
            if isinstance(val, (int, float)):
                metrics[f"{prefix}/vs_sample_{key}"] = val

    eb = rep.get("external_benchmarks")
    if isinstance(eb, Mapping):
        for key in ("delta_vs_public_frontier", "delta_vs_lb_top1", "gap_above_LB_C"):
            val = eb.get(key)
            if isinstance(val, (int, float)):
                metrics[f"{prefix}/{key}"] = val

    for fam, d in (rep.get("by_family") or {}).items():
        if not isinstance(d, Mapping):
            continue
        for key in ("total_ops", "ops_per_target", "bank_excess_ops_per_target", "peak_live_48_count", "valid"):
            val = d.get(key)
            if isinstance(val, (int, float)):
                metrics[f"family/{fam}/{key}"] = val
        fvs = d.get("vs_store") or {}
        if isinstance(fvs.get("delta"), (int, float)):
            metrics[f"family/{fam}/vs_store_delta"] = fvs["delta"]

    for band, d in (rep.get("by_ceiling_band") or {}).items():
        if not isinstance(d, Mapping):
            continue
        safe_band = str(band).replace("<=", "le_").replace(">", "gt_").replace(".", "p")
        for key in ("total_ops", "ops_per_target", "peak_live_48_count", "valid"):
            val = d.get(key)
            if isinstance(val, (int, float)):
                metrics[f"ceiling/{safe_band}/{key}"] = val
        bvs = d.get("vs_store") or {}
        if isinstance(bvs.get("delta"), (int, float)):
            metrics[f"ceiling/{safe_band}/vs_store_delta"] = bvs["delta"]

    return metrics


def _start_run(
    *,
    name: str,
    job_type: str,
    group: str | None = None,
    tags: Sequence[str] | None = None,
    config: Mapping[str, Any] | None = None,
    env_path: Path | None = None,
) -> Any | None:
    info = load_wandb_env(env_path)
    try:
        import wandb  # type: ignore

        os.environ.setdefault("WANDB_SILENT", "true")
        run = wandb.init(
            project=info["project"],
            entity=info["entity"],
            name=name,
            job_type=job_type,
            group=group,
            tags=list(tags) if tags else None,
            config=dict(config or {}),
            reinit="finish_previous",
        )
        return run
    except Exception as exc:
        print(f"[wandb_logger] warning: could not initialize W&B run ({exc})", file=sys.stderr)
        return None


def log_eval_report(
    rep: Mapping[str, Any],
    *,
    run_name: str | None = None,
    job_type: str = "eval",
    group: str | None = None,
    tags: Sequence[str] | None = None,
    extra_config: Mapping[str, Any] | None = None,
    explicit: bool | None = None,
    env_path: Path | None = None,
) -> str | None:
    """Log an `eval_bench` report to W&B. Returns run URL or None if disabled/failed."""
    if not is_wandb_enabled(explicit=explicit, env_path=env_path):
        return None

    cand_str = str(rep.get("candidate", "unknown"))
    cand_stem = Path(cand_str).stem if cand_str != "store" else "store"
    suite = str(rep.get("suite", "unknown"))
    name = run_name or f"eval-{suite}-{cand_stem}"
    all_tags = list(dict.fromkeys([suite, "eval", *(tags or [])]))
    cfg = {
        "suite": suite,
        "candidate": cand_str,
        "all_valid": bool(rep.get("all_valid", False)),
        **(extra_config or {}),
    }

    run = _start_run(
        name=name,
        job_type=job_type,
        group=group or f"eval-{suite}",
        tags=all_tags,
        config=cfg,
        env_path=env_path,
    )
    if run is None:
        return None

    try:
        metrics = flatten_eval_metrics(rep)
        run.log(metrics)
        for k, v in metrics.items():
            run.summary[k] = v
        url = getattr(run, "url", None)
        run.finish()
        return str(url) if url else None
    except Exception as exc:
        print(f"[wandb_logger] warning: failed logging eval to W&B ({exc})", file=sys.stderr)
        try:
            run.finish(exit_code=1)
        except Exception:
            pass
        return None


def log_store_ingest(
    ingest_summary: Mapping[str, Any],
    store_status: Mapping[str, Any],
    *,
    solver: str,
    run_id: str | None = None,
    input_path: str = "",
    notes: str = "",
    group: str | None = None,
    tags: Sequence[str] | None = None,
    explicit: bool | None = None,
    env_path: Path | None = None,
) -> str | None:
    """Log a `src.store ingest` event + updated store head metrics to W&B."""
    if not is_wandb_enabled(explicit=explicit, env_path=env_path):
        return None

    label = run_id or solver
    name = f"ingest-{label}"
    all_tags = list(dict.fromkeys(["store-ingest", solver, *(tags or [])]))
    cfg = {
        "solver": solver,
        "run_id": run_id or "",
        "input_path": str(input_path),
        "notes": notes,
    }

    run = _start_run(
        name=name,
        job_type="store-ingest",
        group=group or "store-ingests",
        tags=all_tags,
        config=cfg,
        env_path=env_path,
    )
    if run is None:
        return None

    try:
        scored_total = int(store_status.get("scored_total_ops", 0))
        metrics: dict[str, float | int] = {
            "ingest/total_candidates": int(ingest_summary.get("total_candidates", 0)),
            "ingest/accepted": int(ingest_summary.get("accepted", 0)),
            "ingest/improved_length": int(ingest_summary.get("improved_length", 0)),
            "ingest/improved_tiebreak_regs": int(ingest_summary.get("improved_tiebreak_regs", 0)),
            "ingest/newly_added": int(ingest_summary.get("newly_added", 0)),
            "ingest/rejected_invalid": int(ingest_summary.get("rejected_invalid", 0)),
            "ingest/total_length_saved": int(ingest_summary.get("total_length_saved", 0)),
            "store/scored_solved": int(store_status.get("scored_solved", 0)),
            "store/scored_total_ops": scored_total,
            "store/scored_peak_live_at_48": int(store_status.get("scored_peak_live_at_48", 0)),
            "store/delta_vs_public_frontier": scored_total - EXTERNAL_PUBLIC_FRONTIER,
            "store/delta_vs_lb_top1": scored_total - EXTERNAL_LB_TOP1,
        }
        run.log(metrics)
        for k, v in metrics.items():
            run.summary[k] = v
        url = getattr(run, "url", None)
        run.finish()
        return str(url) if url else None
    except Exception as exc:
        print(f"[wandb_logger] warning: failed logging ingest to W&B ({exc})", file=sys.stderr)
        try:
            run.finish(exit_code=1)
        except Exception:
            pass
        return None


def log_store_export(
    verify_summary: Mapping[str, Any],
    store_status: Mapping[str, Any],
    *,
    out_path: str,
    group: str | None = None,
    tags: Sequence[str] | None = None,
    explicit: bool | None = None,
    env_path: Path | None = None,
) -> str | None:
    """Log a verified `src.store export` milestone to W&B."""
    if not is_wandb_enabled(explicit=explicit, env_path=env_path):
        return None

    stem = Path(out_path).stem
    run = _start_run(
        name=f"export-{stem}",
        job_type="store-export",
        group=group or "store-exports",
        tags=list(dict.fromkeys(["store-export", *(tags or [])])),
        config={"out_path": str(out_path), "valid": bool(verify_summary.get("valid", False))},
        env_path=env_path,
    )
    if run is None:
        return None

    try:
        total_score = int(verify_summary.get("total_score", 0))
        metrics: dict[str, float | int] = {
            "export/total_score": total_score,
            "export/valid_count": int(verify_summary.get("valid_count", 0)),
            "export/ops_per_target": float(verify_summary.get("ops_per_target", 0.0)),
            "export/max_program_length": int(verify_summary.get("max_program_length", 0)),
            "export/max_program_bytes": int(verify_summary.get("max_program_bytes", 0)),
            "export/peak_live_at_cap_count": int(verify_summary.get("peak_live_at_cap_count", 0)),
            "export/delta_vs_public_frontier": total_score - EXTERNAL_PUBLIC_FRONTIER,
            "export/delta_vs_lb_top1": total_score - EXTERNAL_LB_TOP1,
            "store/scored_total_ops": int(store_status.get("scored_total_ops", total_score)),
        }
        run.log(metrics)
        for k, v in metrics.items():
            run.summary[k] = v
        url = getattr(run, "url", None)
        run.finish()
        return str(url) if url else None
    except Exception as exc:
        print(f"[wandb_logger] warning: failed logging export to W&B ({exc})", file=sys.stderr)
        try:
            run.finish(exit_code=1)
        except Exception:
            pass
        return None


def backfill_provenance_to_wandb(
    *,
    provenance_path: Path = WORKSPACE_ROOT / "store" / "provenance.jsonl",
    metadata_json: Path = WORKSPACE_ROOT / "benchmarks" / "scored_metadata.json",
    puzzles_csv: Path = WORKSPACE_ROOT / "data" / "puzzles.csv",
    run_name: str = "cleanroom-store-progression",
    env_path: Path | None = None,
) -> dict[str, Any]:
    """Replay `store/provenance.jsonl` into a W&B progression run with full family breakdown."""
    if not is_wandb_enabled(explicit=True, env_path=env_path):
        raise RuntimeError("W&B is not configured or is disabled.")

    with open(metadata_json, "r", encoding="utf-8") as f:
        meta_raw = json.load(f)
    if isinstance(meta_raw, list):
        meta_by_id = {m["id"]: m for m in meta_raw}
    elif isinstance(meta_raw.get("puzzles"), dict):
        meta_by_id = meta_raw["puzzles"]
    elif isinstance(meta_raw.get("puzzles"), list):
        meta_by_id = {m["id"]: m for m in meta_raw["puzzles"]}
    else:
        meta_by_id = meta_raw

    target_counts: dict[str, int] = {}
    with open(puzzles_csv, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["id"].startswith("scored_"):
                target_counts[row["id"]] = len(json.loads(row["targets"]))
    total_targets = sum(target_counts.values())

    # Group contiguous provenance events by (run_id, solver) in exact chronological order
    groups: list[tuple[str, str, list[dict[str, Any]]]] = []
    with open(provenance_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            rid = str(rec.get("run_id") or rec.get("solver") or "unknown")
            solver = str(rec.get("solver") or "unknown")
            if not groups or groups[-1][0] != rid or groups[-1][1] != solver:
                groups.append((rid, solver, [rec]))
            else:
                groups[-1][2].append(rec)

    run = _start_run(
        name=run_name,
        job_type="progression-backfill",
        group="cleanroom-progression",
        tags=["cleanroom", "progression", "scored-1000"],
        config={
            "num_ingest_events": len(groups),
            "total_targets": total_targets,
            "external_public_frontier": EXTERNAL_PUBLIC_FRONTIER,
            "external_lb_top1": EXTERNAL_LB_TOP1,
        },
        env_path=env_path,
    )
    if run is None:
        raise RuntimeError("Failed to start W&B backfill run.")

    import wandb  # type: ignore

    cur_len: dict[str, int] = {}
    cur_pk: dict[str, int] = {}
    table_rows: list[list[Any]] = []

    for step_idx, (rid, solver, recs) in enumerate(groups, start=1):
        saved_step = 0
        improved_len = 0
        tiebreaks = 0
        for r in recs:
            pid = str(r.get("puzzle_id", ""))
            if not pid.startswith("scored_"):
                continue
            new_l = int(r["new_length"])
            old_l = cur_len.get(pid)
            if old_l is None:
                cur_len[pid] = new_l
            elif new_l < old_l:
                saved_step += old_l - new_l
                improved_len += 1
                cur_len[pid] = new_l
            elif new_l == old_l:
                tiebreaks += 1
            if "new_peak_live_regs" in r and r["new_peak_live_regs"] is not None:
                cur_pk[pid] = int(r["new_peak_live_regs"])

        total_ops = sum(cur_len.values())
        pk48 = sum(1 for v in cur_pk.values() if v >= 48)
        fam_ops: dict[str, int] = defaultdict(int)
        fam_targets: dict[str, int] = defaultdict(int)
        for pid, length in cur_len.items():
            fam = str(meta_by_id.get(pid, {}).get("predicted_family", "unknown"))
            fam_ops[fam] += length
            fam_targets[fam] += target_counts.get(pid, 0)

        payload: dict[str, Any] = {
            "step_idx": step_idx,
            "store/scored_total_ops": total_ops,
            "store/ops_per_target": total_ops / max(1, total_targets),
            "store/peak_live_48_count": pk48,
            "store/step_length_saved": saved_step,
            "store/step_improved_puzzles": improved_len,
            "store/step_tiebreak_puzzles": tiebreaks,
            "store/delta_vs_public_frontier": total_ops - EXTERNAL_PUBLIC_FRONTIER,
            "store/delta_vs_lb_top1": total_ops - EXTERNAL_LB_TOP1,
            "store/gap_above_LB_C": total_ops - EXTERNAL_LB_C,
        }
        for fam, ops in fam_ops.items():
            payload[f"family/{fam}/total_ops"] = ops
            if fam_targets[fam] > 0:
                payload[f"family/{fam}/ops_per_target"] = ops / fam_targets[fam]

        run.log(payload, step=step_idx)
        table_rows.append(
            [
                step_idx,
                rid,
                solver,
                len(recs),
                improved_len,
                saved_step,
                total_ops,
                round(total_ops / max(1, total_targets), 4),
                pk48,
                total_ops - EXTERNAL_LB_TOP1,
            ]
        )

    tbl = wandb.Table(
        columns=[
            "step",
            "run_id",
            "solver",
            "accepted",
            "improved_len",
            "ops_saved",
            "scored_total_ops",
            "ops_per_target",
            "pk48",
            "delta_vs_lb1",
        ],
        data=table_rows,
    )
    run.log({"progression_table": tbl})
    final_total = sum(cur_len.values())
    run.summary["final_scored_total_ops"] = final_total
    run.summary["final_ops_per_target"] = final_total / max(1, total_targets)
    run.summary["final_delta_vs_lb_top1"] = final_total - EXTERNAL_LB_TOP1
    run.summary["num_ingest_events"] = len(groups)
    url = str(getattr(run, "url", ""))
    run.finish()
    return {"url": url, "steps": len(groups), "final_scored_total_ops": final_total}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="W&B experiment telemetry utilities for Santa 2026.")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check", help="Verify .env W&B settings (without printing secrets).")
    p_bf = sub.add_parser("backfill", help="Backfill store/provenance.jsonl progression into W&B.")
    p_bf.add_argument("--name", default="cleanroom-store-progression")
    args = parser.parse_args(argv)

    if args.cmd == "check":
        info = load_wandb_env()
        print(json.dumps(info, indent=2))
        return 0
    if args.cmd == "backfill":
        out = backfill_provenance_to_wandb(run_name=args.name)
        print(json.dumps(out, indent=2))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
