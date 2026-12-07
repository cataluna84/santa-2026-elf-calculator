#!/usr/bin/env python3
"""Package clean-room solver code (and optional best store) into a PRIVATE Kaggle dataset."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tarfile
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from kaggle_ops.common import (
    DEFAULT_DATASET_SLUG,
    DEFAULT_DATASET_TITLE,
    DEFAULT_STAGING_DIR,
    WORKSPACE_ROOT,
    get_username,
    is_forbidden_upload_path,
    sha256_file,
    verify_dataset_private_on_server,
)


def collect_bundle_files(
    includes: Sequence[str],
    extra_files: Sequence[Tuple[Path, str]] = (),
    workspace_root: Path = WORKSPACE_ROOT,
) -> List[Tuple[Path, str]]:
    """Collect clean-room files to package, enforcing strict security/privacy exclusions."""
    collected: Dict[str, Path] = {}

    for inc in includes:
        target = (workspace_root / inc).resolve()
        try:
            rel_base = target.relative_to(workspace_root.resolve())
        except ValueError as exc:
            raise ValueError(f"Include path '{inc}' escapes workspace root") from exc

        if not target.exists():
            raise FileNotFoundError(f"Include path does not exist: {target}")

        if target.is_file():
            reason = is_forbidden_upload_path(rel_base)
            if reason:
                raise ValueError(f"Refusing to package '{rel_base}': {reason}")
            collected[rel_base.as_posix()] = target
        elif target.is_dir():
            for fpath in sorted(target.rglob("*")):
                if not fpath.is_file():
                    continue
                rel = fpath.relative_to(workspace_root.resolve())
                if is_forbidden_upload_path(rel):
                    continue
                collected[rel.as_posix()] = fpath

    for src_path, arc_rel in extra_files:
        src_resolved = src_path.resolve()
        if not src_resolved.is_file():
            raise FileNotFoundError(f"Extra file not found: {src_resolved}")
        reason = is_forbidden_upload_path(arc_rel)
        if reason:
            raise ValueError(f"Refusing to package extra file '{arc_rel}': {reason}")
        collected[Path(arc_rel).as_posix()] = src_resolved

    if not collected:
        raise ValueError("No eligible files found to package into solver bundle.")

    return [(collected[k], k) for k in sorted(collected.keys())]


def build_staged_dataset(
    slug: str,
    title: str,
    username: str,
    includes: Sequence[str],
    extra_files: Sequence[Tuple[Path, str]] = (),
    stage_dir: Optional[Path] = None,
    workspace_root: Path = WORKSPACE_ROOT,
) -> Dict[str, object]:
    """Build deterministic solver_bundle.tar.gz, bundle_manifest.json, and dataset-metadata.json."""
    if len(slug) < 6 or len(slug) > 50:
        raise ValueError(f"Dataset slug '{slug}' must be 6..50 characters")
    if len(title) < 6 or len(title) > 50:
        raise ValueError(f"Dataset title '{title}' must be 6..50 characters")

    out_dir = stage_dir or (DEFAULT_STAGING_DIR / slug)
    out_dir.mkdir(parents=True, exist_ok=True)
    # Remove stale files inside staging dir before rebuilding
    for old in list(out_dir.iterdir()):
        if old.is_file():
            old.unlink()

    files = collect_bundle_files(includes, extra_files=extra_files, workspace_root=workspace_root)
    # Use '.bundle' extension (gzip tar stream) so Kaggle's dataset backend does NOT
    # auto-extract or re-encode files on upload.
    tar_path = out_dir / "solver_bundle.bundle"

    file_records = []
    with tarfile.open(tar_path, "w:gz") as tf:
        for src_path, arc_name in files:
            info = tf.gettarinfo(str(src_path), arcname=arc_name)
            info.uid = 0
            info.gid = 0
            info.uname = "root"
            info.gname = "root"
            with src_path.open("rb") as f:
                tf.addfile(info, f)
            file_records.append({
                "path": arc_name,
                "size_bytes": src_path.stat().st_size,
                "sha256": sha256_file(src_path),
            })

    tar_sha256 = sha256_file(tar_path)
    manifest = {
        "dataset_ref": f"{username}/{slug}",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "bundle_tar_name": tar_path.name,
        "bundle_tar_bytes": tar_path.stat().st_size,
        "bundle_tar_sha256": tar_sha256,
        "file_count": len(file_records),
        "files": file_records,
    }
    manifest_path = out_dir / "bundle_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    metadata = {
        "title": title,
        "id": f"{username}/{slug}",
        "licenses": [{"name": "CC0-1.0"}],
    }
    meta_path = out_dir / "dataset-metadata.json"
    meta_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    return {
        "dataset_ref": f"{username}/{slug}",
        "stage_dir": str(out_dir),
        "tar_path": str(tar_path),
        "tar_bytes": tar_path.stat().st_size,
        "tar_sha256": tar_sha256,
        "file_count": len(file_records),
    }


def push_private_dataset(
    stage_dir: Path,
    dataset_ref: str,
    version_notes: str = "Update clean-room solver bundle",
    wait_ready: bool = True,
    wait_timeout: int = 180,
    delete_old_versions: bool = False,
) -> Dict[str, object]:
    """Create or version a STRICTLY PRIVATE Kaggle dataset and verify server-side privacy."""
    import kaggle
    from requests.exceptions import HTTPError

    api = kaggle.api
    exists = False
    prev_version = 0
    try:
        st_json = json.loads(api.dataset_status(dataset_ref, format="json(status,current_version_number)"))
        exists = True
        prev_version = int(st_json.get("current_version_number") or 0)
    except HTTPError as exc:
        if exc.response is not None and exc.response.status_code in (403, 404):
            exists = False
        else:
            raise

    t0 = time.perf_counter()
    if not exists:
        # CRITICAL: public=False ALWAYS!
        resp = api.dataset_create_new(
            str(stage_dir),
            public=False,
            quiet=True,
            convert_to_csv=False,
            dir_mode="skip",
        )
        action = "create_new"
        expected_min_version = 1
    else:
        resp = api.dataset_create_version(
            str(stage_dir),
            version_notes=version_notes,
            quiet=True,
            convert_to_csv=False,
            delete_old_versions=delete_old_versions,
            dir_mode="skip",
        )
        action = "create_version"
        expected_min_version = prev_version + 1
    upload_sec = round(time.perf_counter() - t0, 3)

    if getattr(resp, "error", None):
        raise RuntimeError(f"Kaggle dataset {action} failed for {dataset_ref}: {resp.error}")

    # Wait for Kaggle backend propagation before querying GetDataset (brand-new private
    # datasets briefly return 403/404 until initial provisioning completes).
    status = "unknown"
    current_version = 0
    ready_wait_sec = 0.0
    if wait_ready:
        w0 = time.perf_counter()
        deadline = w0 + wait_timeout
        while time.perf_counter() < deadline:
            try:
                st_json = json.loads(
                    api.dataset_status(dataset_ref, format="json(status,current_version_number)")
                )
                status = str(st_json.get("status", "")).lower()
                current_version = int(st_json.get("current_version_number") or 0)
                if status == "ready" and current_version >= expected_min_version:
                    break
                if status == "error":
                    raise RuntimeError(f"Dataset {dataset_ref} entered error status while processing.")
            except HTTPError as exc:
                if exc.response is None or exc.response.status_code not in (403, 404):
                    raise
            time.sleep(3)
        ready_wait_sec = round(time.perf_counter() - w0, 3)
        if status != "ready" or current_version < expected_min_version:
            raise TimeoutError(
                f"Timed out waiting for dataset {dataset_ref} v>={expected_min_version} "
                f"(status={status}, version={current_version})"
            )

    # Verify private status on server (with short propagation retry if --no-wait was used)
    server_info = None
    last_err: Optional[Exception] = None
    for _ in range(10):
        try:
            server_info = verify_dataset_private_on_server(dataset_ref)
            break
        except HTTPError as exc:
            last_err = exc
            if exc.response is not None and exc.response.status_code in (403, 404):
                time.sleep(2)
            else:
                raise
    if server_info is None:
        raise RuntimeError(f"Could not verify privacy of dataset {dataset_ref}") from last_err

    return {
        "action": action,
        "dataset_ref": dataset_ref,
        "upload_sec": upload_sec,
        "ready_wait_sec": ready_wait_sec,
        "status": status,
        "version_number": server_info["current_version_number"],
        "is_private": server_info["is_private"],
        "total_bytes": server_info["total_bytes"],
        "url": server_info["url"],
    }


def parse_extra_files(items: Sequence[str]) -> List[Tuple[Path, str]]:
    out = []
    for item in items:
        if ":" not in item:
            raise ValueError(f"--extra-file must have format LOCAL_PATH:ARCHIVE_REL_PATH, got '{item}'")
        local_s, arc_s = item.split(":", 1)
        out.append((Path(local_s), arc_s))
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Package & push a PRIVATE Kaggle solver bundle dataset.")
    parser.add_argument("--slug", default=DEFAULT_DATASET_SLUG, help="Dataset slug (without username)")
    parser.add_argument("--title", default=DEFAULT_DATASET_TITLE, help="Dataset title (6..50 chars)")
    parser.add_argument(
        "--include",
        action="append",
        default=None,
        help="Relative workspace path to include (repeatable; defaults to cpp and src if present)",
    )
    parser.add_argument(
        "--extra-file",
        action="append",
        default=[],
        help="Extra file mapping LOCAL_PATH:ARCHIVE_REL_PATH",
    )
    parser.add_argument("--stage-dir", default=None, help="Override local staging directory")
    parser.add_argument("--message", default="Update clean-room solver bundle", help="Version message")
    parser.add_argument("--dry-run", action="store_true", help="Build bundle locally without pushing")
    parser.add_argument("--no-wait", action="store_true", help="Do not poll until dataset is ready")
    parser.add_argument("--wait-timeout", type=int, default=180, help="Max seconds to wait for ready")
    parser.add_argument("--delete-old-versions", action="store_true", help="Prune old Kaggle dataset versions")
    args = parser.parse_args(argv)

    includes = args.include
    if not includes:
        includes = [d for d in ("cpp", "src") if (WORKSPACE_ROOT / d).exists()]
        if not includes:
            raise ValueError("No --include paths provided and neither cpp/ nor src/ exists")

    username = get_username()
    stage_dir = Path(args.stage_dir) if args.stage_dir else None
    staged = build_staged_dataset(
        slug=args.slug,
        title=args.title,
        username=username,
        includes=includes,
        extra_files=parse_extra_files(args.extra_file),
        stage_dir=stage_dir,
    )

    result: Dict[str, object] = {"staged": staged, "dry_run": args.dry_run}
    if not args.dry_run:
        pushed = push_private_dataset(
            stage_dir=Path(str(staged["stage_dir"])),
            dataset_ref=str(staged["dataset_ref"]),
            version_notes=args.message,
            wait_ready=not args.no_wait,
            wait_timeout=args.wait_timeout,
            delete_old_versions=args.delete_old_versions,
        )
        result["pushed"] = pushed

    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
