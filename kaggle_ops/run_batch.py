#!/usr/bin/env python3
"""Reusable private Kaggle CPU/GPU batch compute orchestrator for Santa 2026."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from kaggle_ops.common import (
    COMPETITION_SLUG,
    DEFAULT_DATASET_SLUG,
    DEFAULT_DATASET_TITLE,
    DEFAULT_GENERATED_DIR,
    DEFAULT_OUTPUTS_DIR,
    WORKSPACE_ROOT,
    enforce_private_kernel_metadata,
    get_kaggle_bin,
    get_quota_summary,
    get_username,
    load_puzzle_ids,
    partition_ids,
    run_cli,
    slugify_title_from_slug,
    verify_kernel_private_on_server,
)
from kaggle_ops.package_dataset import (
    build_staged_dataset,
    parse_extra_files,
    push_private_dataset,
)
from kaggle_ops.worker_template import render_worker_script

MAX_CONCURRENT_CPU_WORKERS = 5  # Verified live: Kaggle enforces "Maximum batch CPU session count of 5 reached."
MAX_CONCURRENT_GPU_WORKERS = 2  # Verified live: Kaggle enforces "Maximum batch GPU session count of 2 reached."


def resolve_puzzle_ids(
    split: str,
    puzzle_ids_csv: Optional[str],
    puzzle_ids_file: Optional[str],
) -> List[str]:
    if puzzle_ids_csv:
        ids = [tok.strip() for tok in puzzle_ids_csv.split(",") if tok.strip()]
        if not ids:
            raise ValueError("--puzzle-ids produced an empty list")
        return ids
    if puzzle_ids_file:
        p = Path(puzzle_ids_file)
        text = p.read_text(encoding="utf-8").strip()
        if p.suffix.lower() == ".json":
            obj = json.loads(text)
            if isinstance(obj, list):
                return [str(x) for x in obj]
            if isinstance(obj, dict) and "puzzle_ids" in obj:
                return [str(x) for x in obj["puzzle_ids"]]
            if isinstance(obj, dict) and isinstance(obj.get("puzzles"), list):
                # Supports benchmarks/dev40.json schema: {"puzzles": [{"id": ..., "dataset": ...}]}
                out_ids = []
                for item in obj["puzzles"]:
                    if not isinstance(item, dict) or "id" not in item:
                        continue
                    ds = str(item.get("dataset", "")).lower()
                    if split == "all" or not ds or ds == split:
                        out_ids.append(str(item["id"]))
                if not out_ids:
                    raise ValueError(f"No puzzle IDs matched split='{split}' in {p}")
                return out_ids
            raise ValueError(
                f"Unrecognized JSON structure in {p}; expected list, {{'puzzle_ids': [...]}}, or {{'puzzles': [{{'id': ...}}]}}"
            )
        ids = [ln.strip().split(",")[0].strip() for ln in text.splitlines() if ln.strip() and not ln.strip().startswith("#")]
        if ids and ids[0].lower() in ("id", "puzzle_id"):
            ids = ids[1:]
        return ids
    if split == "all":
        return load_puzzle_ids("scored") + load_puzzle_ids("practice")
    return load_puzzle_ids(split=split)


def cmd_quota(_args: argparse.Namespace) -> int:
    print(json.dumps(get_quota_summary(), indent=2))
    return 0


def cmd_package(args: argparse.Namespace) -> int:
    includes = args.include or [d for d in ("cpp", "src") if (WORKSPACE_ROOT / d).exists()]
    if not includes:
        raise ValueError("No --include paths provided and neither cpp/ nor src/ exists")
    username = get_username()
    staged = build_staged_dataset(
        slug=args.dataset_slug,
        title=args.dataset_title,
        username=username,
        includes=includes,
        extra_files=parse_extra_files(args.extra_file),
    )
    out: Dict[str, Any] = {"staged": staged, "dry_run": args.dry_run}
    if not args.dry_run:
        out["pushed"] = push_private_dataset(
            stage_dir=Path(str(staged["stage_dir"])),
            dataset_ref=str(staged["dataset_ref"]),
            version_notes=args.message,
            wait_ready=not args.no_wait,
            wait_timeout=args.wait_timeout,
            delete_old_versions=args.delete_old_versions,
        )
    print(json.dumps(out, indent=2))
    return 0


def launch_batch(args: argparse.Namespace) -> Dict[str, Any]:
    username = get_username()
    mode = args.mode
    num_workers = int(args.num_workers)
    max_allowed = MAX_CONCURRENT_GPU_WORKERS if mode == "gpu" else MAX_CONCURRENT_CPU_WORKERS
    if num_workers < 1 or num_workers > max_allowed:
        raise ValueError(
            f"--num-workers={num_workers} outside safe concurrency cap [1, {max_allowed}] for mode={mode}"
        )

    batch_id = args.batch_id or time.strftime(f"{mode}_%Y%m%d_%H%M%S", time.gmtime())
    ids = resolve_puzzle_ids(args.split, args.puzzle_ids, args.puzzle_ids_file)
    shards = partition_ids(ids, num_workers, mode=args.partition_mode)

    dataset_ref = None
    if args.dataset_slug:
        dataset_ref = args.dataset_slug if "/" in args.dataset_slug else f"{username}/{args.dataset_slug}"

    batch_gen_dir = DEFAULT_GENERATED_DIR / batch_id
    batch_out_dir = DEFAULT_OUTPUTS_DIR / batch_id
    batch_gen_dir.mkdir(parents=True, exist_ok=True)
    batch_out_dir.mkdir(parents=True, exist_ok=True)

    slot_prefix = args.slot_prefix or f"santa-2026-{mode}-worker"
    kaggle_bin = get_kaggle_bin()

    workers_info: List[Dict[str, Any]] = []
    for shard_idx, shard_ids in enumerate(shards):
        if not shard_ids:
            continue
        slug_tail = f"{slot_prefix}-{shard_idx:02d}"
        kernel_ref = f"{username}/{slug_tail}"
        title = slugify_title_from_slug(slug_tail)
        worker_dir = batch_gen_dir / f"worker_{shard_idx:02d}"
        worker_dir.mkdir(parents=True, exist_ok=True)

        worker_cfg = {
            "batch_id": batch_id,
            "shard_index": shard_idx,
            "num_shards": num_workers,
            "split": args.split,
            "puzzle_ids": shard_ids,
            "mode": mode,
            "threads": args.threads,
            "time_budget_sec": args.time_budget,
            "build_timeout_sec": args.build_timeout,
            "competition_slug": COMPETITION_SLUG,
            "dataset_ref": dataset_ref,
            "build_cmd": args.build_cmd,
            "run_cmd": args.run_cmd,
        }
        code_file = worker_dir / "worker.py"
        code_file.write_text(render_worker_script(worker_cfg), encoding="utf-8")

        meta: Dict[str, Any] = {
            "id": kernel_ref,
            "title": title,
            "code_file": "worker.py",
            "language": "python",
            "kernel_type": "script",
            "is_private": True,  # HARDCODED PRIVATE ALWAYS
            "enable_gpu": mode == "gpu",
            "enable_tpu": False,
            "enable_internet": bool(args.enable_internet),
            "dataset_sources": [dataset_ref] if dataset_ref else [],
            "competition_sources": [COMPETITION_SLUG],
            "kernel_sources": [],
            "model_sources": [],
        }
        if mode == "gpu" and args.accelerator:
            meta["machine_shape"] = args.accelerator
        enforce_private_kernel_metadata(meta)

        meta_file = worker_dir / "kernel-metadata.json"
        meta_file.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

        record: Dict[str, Any] = {
            "shard_index": shard_idx,
            "kernel_ref": kernel_ref,
            "worker_dir": str(worker_dir),
            "puzzle_count": len(shard_ids),
            "puzzle_ids": shard_ids,
            "pushed": False,
        }

        if not args.dry_run:
            import kaggle

            t0 = time.perf_counter()
            # Use KaggleApi.kernels_push directly instead of `kaggle kernels push` CLI because
            # CLI v2.2.5 prints "Kernel push error: ..." and still exits with return code 0!
            push_resp = kaggle.api.kernels_push(
                str(worker_dir),
                timeout=str(args.timeout) if args.timeout else None,
                acc=args.accelerator if (mode == "gpu" and args.accelerator) else None,
                no_run=False,
            )
            push_sec = round(time.perf_counter() - t0, 3)
            record["push_sec"] = push_sec
            record["push_url"] = getattr(push_resp, "url", "")
            record["push_error"] = getattr(push_resp, "error", None)
            invalid_sources = {
                "dataset": list(getattr(push_resp, "invalidDatasetSources", None) or []),
                "competition": list(getattr(push_resp, "invalidCompetitionSources", None) or []),
                "kernel": list(getattr(push_resp, "invalidKernelSources", None) or []),
            }
            if push_resp is None or getattr(push_resp, "error", None):
                raise RuntimeError(
                    f"Kaggle rejected push for {kernel_ref}: {getattr(push_resp, 'error', 'unknown error')}"
                )
            if any(invalid_sources.values()):
                raise RuntimeError(
                    f"Kaggle rejected data sources for {kernel_ref}: {invalid_sources}"
                )
            server_meta = verify_kernel_private_on_server(kernel_ref)
            record["pushed"] = True
            record["version_number"] = getattr(push_resp, "versionNumber", None) or server_meta["current_version_number"]
            record["server_metadata"] = server_meta
            record["pushed_at_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

        workers_info.append(record)

    manifest = {
        "batch_id": batch_id,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "mode": mode,
        "dry_run": bool(args.dry_run),
        "dataset_ref": dataset_ref,
        "competition_slug": COMPETITION_SLUG,
        "split": args.split,
        "total_puzzles": len(ids),
        "num_workers": len(workers_info),
        "timeout_sec": args.timeout,
        "time_budget_sec": args.time_budget,
        "accelerator": args.accelerator if mode == "gpu" else None,
        "output_dir": str(batch_out_dir),
        "workers": workers_info,
    }
    manifest_path = batch_out_dir / "batch_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    manifest["manifest_path"] = str(manifest_path)
    return manifest


def poll_batch(manifest_path: Path, wait: bool = False, poll_interval: int = 15, wait_timeout: int = 3600) -> Dict[str, Any]:
    import kaggle

    api = kaggle.api
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    workers = manifest["workers"]

    t0 = time.perf_counter()
    deadline = t0 + wait_timeout
    statuses: Dict[str, Dict[str, Any]] = {}

    while True:
        all_done = True
        for w in workers:
            ref = w["kernel_ref"]
            ver = w.get("version_number")
            query_ref = f"{ref}/{ver}" if ver else ref
            st = api.kernels_status(query_ref)
            st_name = str(st.status)
            statuses[ref] = {
                "shard_index": w["shard_index"],
                "kernel_ref": ref,
                "version_number": ver,
                "status": st_name,
                "failure_message": st.failure_message or "",
            }
            if not any(term in st_name.upper() for term in ("COMPLETE", "ERROR", "CANCEL")):
                all_done = False

        if not wait or all_done or time.perf_counter() >= deadline:
            break
        time.sleep(poll_interval)

    report = {
        "batch_id": manifest["batch_id"],
        "manifest_path": str(manifest_path),
        "elapsed_wait_sec": round(time.perf_counter() - t0, 2),
        "all_terminal": all(
            any(term in v["status"].upper() for term in ("COMPLETE", "ERROR", "CANCEL"))
            for v in statuses.values()
        ),
        "workers": list(statuses.values()),
    }
    return report


def merge_pulled_programs(batch_out_dir: Path, merged_out_path: Path) -> Dict[str, Any]:
    """Merge pulled shard program JSONs into one {puzzle_id: program} map (keeping shortest)."""
    merged: Dict[str, Any] = {}
    sources: List[str] = []
    for jf in sorted(batch_out_dir.glob("worker_*/*.json")):
        name = jf.name
        if name.endswith("_summary.json") or name in ("batch_manifest.json", "pull_report.json"):
            continue
        try:
            obj = json.loads(jf.read_text(encoding="utf-8"))
        except Exception:
            continue

        extracted: Dict[str, Any] = {}
        if isinstance(obj, dict) and isinstance(obj.get("id"), str) and isinstance(obj.get("program"), list):
            extracted[obj["id"]] = obj["program"]
        elif isinstance(obj, dict):
            # Map of {puzzle_id: [[op, i, j, d], ...]} or {puzzle_id: {"program": [...]}}
            for k, v in obj.items():
                if not isinstance(k, str) or not (k.startswith("scored_") or k.startswith("practice_")):
                    continue
                if isinstance(v, list):
                    extracted[k] = v
                elif isinstance(v, dict) and isinstance(v.get("program"), list):
                    extracted[k] = v["program"]
        elif isinstance(obj, list) and (jf.stem.startswith("scored_") or jf.stem.startswith("practice_")):
            extracted[jf.stem] = obj

        if extracted:
            sources.append(jf.relative_to(batch_out_dir).as_posix())
            for pid, prog in extracted.items():
                if pid not in merged or len(prog) < len(merged[pid]):
                    merged[pid] = prog

    merged_out_path.parent.mkdir(parents=True, exist_ok=True)
    merged_out_path.write_text(json.dumps(merged), encoding="utf-8")
    return {
        "merged_path": str(merged_out_path),
        "program_count": len(merged),
        "source_files": sources,
    }


def pull_batch(
    manifest_path: Path,
    verify_cmd: Optional[str] = None,
    merge_programs: bool = False,
    ingest_solver: Optional[str] = None,
) -> Dict[str, Any]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    batch_out_dir = Path(manifest["output_dir"])
    kaggle_bin = get_kaggle_bin()

    pulled_workers = []
    for w in manifest["workers"]:
        ref = w["kernel_ref"]
        ver = w.get("version_number")
        query_ref = f"{ref}/{ver}" if ver else ref
        w_dir = batch_out_dir / f"worker_{w['shard_index']:02d}"
        w_dir.mkdir(parents=True, exist_ok=True)

        t0 = time.perf_counter()
        proc = run_cli([kaggle_bin, "kernels", "output", query_ref, "-p", str(w_dir), "-o"], timeout=300)
        pull_sec = round(time.perf_counter() - t0, 3)

        json_files = []
        parse_errors = []
        for jf in sorted(w_dir.rglob("*.json")):
            try:
                json.loads(jf.read_text(encoding="utf-8"))
                json_files.append(jf.relative_to(w_dir).as_posix())
            except Exception as exc:
                parse_errors.append({"file": jf.relative_to(w_dir).as_posix(), "error": repr(exc)})

        summary_file = w_dir / f"shard_{w['shard_index']:02d}_summary.json"
        shard_summary = None
        if summary_file.is_file():
            try:
                shard_summary = json.loads(summary_file.read_text(encoding="utf-8"))
            except Exception:
                shard_summary = None

        pulled_workers.append({
            "shard_index": w["shard_index"],
            "kernel_ref": ref,
            "version_number": ver,
            "pull_rc": proc.returncode,
            "pull_sec": pull_sec,
            "output_dir": str(w_dir),
            "json_files": json_files,
            "json_parse_errors": parse_errors,
            "shard_status": shard_summary.get("status") if isinstance(shard_summary, dict) else None,
            "shard_run_sec": shard_summary.get("run", {}).get("elapsed_sec") if isinstance(shard_summary, dict) else None,
        })

    merged_info = None
    ingest_result = None
    if merge_programs or ingest_solver:
        merged_path = batch_out_dir / "merged_programs.json"
        merged_info = merge_pulled_programs(batch_out_dir, merged_path)
        if ingest_solver and merged_info["program_count"] > 0:
            py_bin = str(WORKSPACE_ROOT / ".venv" / "bin" / "python")
            iproc = run_cli(
                [
                    py_bin,
                    "-m",
                    "src.store",
                    "ingest",
                    "--input",
                    str(merged_path),
                    "--solver",
                    ingest_solver,
                    "--run-id",
                    str(manifest["batch_id"]),
                    "--notes",
                    f"Kaggle batch {manifest['batch_id']} ({manifest['mode']}, {manifest['num_workers']} workers)",
                ],
                timeout=600,
            )
            ingest_result = {
                "returncode": iproc.returncode,
                "stdout_tail": iproc.stdout[-4000:],
                "stderr_tail": iproc.stderr[-4000:],
            }

    verify_result = None
    if verify_cmd:
        cmd_str = verify_cmd.format(batch_dir=str(batch_out_dir), manifest=str(manifest_path))
        vproc = run_cli(["bash", "-c", cmd_str], timeout=600)
        verify_result = {
            "cmd": cmd_str,
            "returncode": vproc.returncode,
            "stdout_tail": vproc.stdout[-4000:],
            "stderr_tail": vproc.stderr[-4000:],
        }

    report = {
        "batch_id": manifest["batch_id"],
        "pulled_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "batch_output_dir": str(batch_out_dir),
        "workers": pulled_workers,
        "merged_programs": merged_info,
        "store_ingest": ingest_result,
        "verify": verify_result,
    }
    report_path = batch_out_dir / "pull_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    report["report_path"] = str(report_path)
    return report


def cmd_delete(args: argparse.Namespace) -> int:
    kaggle_bin = get_kaggle_bin()
    slugs: List[str] = []
    if args.slug:
        slugs.extend(args.slug)
    if args.manifest:
        m = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
        slugs.extend(w["kernel_ref"] for w in m.get("workers", []))
    if not slugs:
        raise ValueError("Provide --manifest or at least one --slug")
    results = []
    for slug in slugs:
        proc = run_cli([kaggle_bin, "kernels", "delete", "-y", slug], timeout=60)
        results.append({
            "kernel_ref": slug,
            "returncode": proc.returncode,
            "stdout": proc.stdout.strip(),
            "stderr": proc.stderr.strip(),
        })
    print(json.dumps({"deleted": results}, indent=2))
    return 0


def cmd_launch(args: argparse.Namespace) -> int:
    manifest = launch_batch(args)
    print(json.dumps(manifest, indent=2))
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    report = poll_batch(
        Path(args.manifest),
        wait=args.wait,
        poll_interval=args.poll_interval,
        wait_timeout=args.wait_timeout,
    )
    print(json.dumps(report, indent=2))
    return 0


def cmd_pull(args: argparse.Namespace) -> int:
    report = pull_batch(
        Path(args.manifest),
        verify_cmd=args.verify_cmd,
        merge_programs=args.merge_programs,
        ingest_solver=args.ingest_solver,
    )
    print(json.dumps(report, indent=2))
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    out: Dict[str, Any] = {}
    if args.include:
        username = get_username()
        staged = build_staged_dataset(
            slug=args.dataset_slug,
            title=args.dataset_title,
            username=username,
            includes=args.include,
            extra_files=parse_extra_files(args.extra_file),
        )
        out["package"] = {"staged": staged}
        if not args.dry_run:
            out["package"]["pushed"] = push_private_dataset(
                stage_dir=Path(str(staged["stage_dir"])),
                dataset_ref=str(staged["dataset_ref"]),
                version_notes=args.message,
                wait_ready=True,
                wait_timeout=args.wait_timeout,
            )

    manifest = launch_batch(args)
    out["launch"] = manifest
    if not args.dry_run:
        mpath = Path(manifest["manifest_path"])
        out["status"] = poll_batch(
            mpath,
            wait=True,
            poll_interval=args.poll_interval,
            wait_timeout=args.poll_timeout,
        )
        out["pull"] = pull_batch(
            mpath,
            verify_cmd=args.verify_cmd,
            merge_programs=args.merge_programs,
            ingest_solver=args.ingest_solver,
        )
    print(json.dumps(out, indent=2))
    return 0


def add_launch_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--mode", choices=("cpu", "gpu"), default="cpu")
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--batch-id", default=None)
    p.add_argument("--slot-prefix", default=None, help="Reusable private kernel slot prefix")
    p.add_argument("--dataset-slug", default=DEFAULT_DATASET_SLUG, help="Private bundle dataset slug (or empty string for none)")
    p.add_argument("--split", choices=("scored", "practice", "all"), default="scored")
    p.add_argument("--puzzle-ids", default=None, help="Comma-separated puzzle IDs override")
    p.add_argument("--puzzle-ids-file", default=None, help="Path to JSON (incl. benchmarks/dev40.json), CSV, or text list of puzzle IDs")
    p.add_argument("--partition-mode", choices=("round_robin", "contiguous"), default="round_robin")
    p.add_argument("--build-cmd", default=None, help="Shell build command inside /tmp/santa_work")
    p.add_argument("--run-cmd", required=True, help="Shell run command inside /tmp/santa_work")
    p.add_argument("--threads", type=int, default=4, help="OMP_NUM_THREADS / worker threads")
    p.add_argument("--time-budget", type=int, default=1800, help="Soft run_cmd timeout in seconds")
    p.add_argument("--build-timeout", type=int, default=600, help="Build command timeout in seconds")
    p.add_argument("--timeout", type=int, default=None, help="Optional Kaggle session timeout (-t seconds); omit to use Kaggle default")
    p.add_argument(
        "--accelerator",
        default="NvidiaTeslaT4",
        help="GPU machine shape when mode=gpu (default NvidiaTeslaT4 = GPU T4 x2; NvidiaRtxPro6000 is an observed fast-fallback to T4 x2 when T4 queue stalls)",
    )
    p.add_argument("--enable-internet", action="store_true", help="Enable internet inside kernel (default false)")
    p.add_argument("--dry-run", action="store_true", help="Generate files locally without pushing")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Private Kaggle CPU/GPU batch compute pipeline for Santa 2026.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_quota = sub.add_parser("quota", help="Show live Kaggle GPU/TPU quota")
    p_quota.set_defaults(func=cmd_quota)

    p_pkg = sub.add_parser("package", help="Package and push private solver bundle dataset")
    p_pkg.add_argument("--dataset-slug", default=DEFAULT_DATASET_SLUG)
    p_pkg.add_argument("--dataset-title", default=DEFAULT_DATASET_TITLE)
    p_pkg.add_argument("--include", action="append", default=None)
    p_pkg.add_argument("--extra-file", action="append", default=[])
    p_pkg.add_argument("--message", default="Update clean-room solver bundle")
    p_pkg.add_argument("--dry-run", action="store_true")
    p_pkg.add_argument("--no-wait", action="store_true")
    p_pkg.add_argument("--wait-timeout", type=int, default=180)
    p_pkg.add_argument("--delete-old-versions", action="store_true")
    p_pkg.set_defaults(func=cmd_package)

    p_launch = sub.add_parser("launch", help="Generate and push N private sharded worker kernels")
    add_launch_args(p_launch)
    p_launch.set_defaults(func=cmd_launch)

    p_status = sub.add_parser("status", help="Check or poll worker statuses for a batch manifest")
    p_status.add_argument("--manifest", required=True)
    p_status.add_argument("--wait", action="store_true")
    p_status.add_argument("--poll-interval", type=int, default=15)
    p_status.add_argument("--wait-timeout", type=int, default=3600)
    p_status.set_defaults(func=cmd_status)

    p_pull = sub.add_parser("pull", help="Pull outputs & logs for a batch manifest")
    p_pull.add_argument("--manifest", required=True)
    p_pull.add_argument("--merge-programs", action="store_true", help="Merge pulled shard program JSONs into merged_programs.json")
    p_pull.add_argument("--ingest-solver", default=None, help="Auto-verify & ingest merged programs into local store under this solver tag")
    p_pull.add_argument("--verify-cmd", default=None, help="Optional local verification command ({batch_dir}, {manifest})")
    p_pull.set_defaults(func=cmd_pull)

    p_del = sub.add_parser("delete", help="Delete worker kernels (e.g., to clear stuck queued runs)")
    p_del.add_argument("--manifest", default=None)
    p_del.add_argument("--slug", action="append", default=[])
    p_del.set_defaults(func=cmd_delete)

    p_run = sub.add_parser("run", help="End-to-end package -> launch -> wait -> pull")
    add_launch_args(p_run)
    p_run.add_argument("--dataset-title", default=DEFAULT_DATASET_TITLE)
    p_run.add_argument("--include", action="append", default=None, help="If given, package & push dataset first")
    p_run.add_argument("--extra-file", action="append", default=[])
    p_run.add_argument("--message", default="Update clean-room solver bundle")
    p_run.add_argument("--wait-timeout", type=int, default=180, help="Dataset ready wait timeout")
    p_run.add_argument("--poll-interval", type=int, default=15)
    p_run.add_argument("--poll-timeout", type=int, default=3600)
    p_run.add_argument("--merge-programs", action="store_true")
    p_run.add_argument("--ingest-solver", default=None)
    p_run.add_argument("--verify-cmd", default=None)
    p_run.set_defaults(func=cmd_run)

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
