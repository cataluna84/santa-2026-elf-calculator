"""Shared utilities and strict privacy/clean-room guardrails for Kaggle ops."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import shutil
import subprocess
from datetime import timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
KAGGLE_OPS_DIR = WORKSPACE_ROOT / "kaggle_ops"
DEFAULT_OUTPUTS_DIR = KAGGLE_OPS_DIR / "outputs"
DEFAULT_GENERATED_DIR = KAGGLE_OPS_DIR / "generated_kernels"
DEFAULT_STAGING_DIR = KAGGLE_OPS_DIR / "staging"

COMPETITION_SLUG = "santa-2026"
DEFAULT_DATASET_SLUG = "santa-2026-solver-bundle"
DEFAULT_DATASET_TITLE = "Santa 2026 Solver Bundle"

# Strict denylist: NEVER upload competition CSVs, credentials, virtualenvs, or large dumps.
FORBIDDEN_DIR_NAMES = {
    "data",
    ".venv",
    ".git",
    "__pycache__",
    "runs",
    "submissions",
    "backups",
    "outputs",
    "generated_kernels",
    "staging",
}

FORBIDDEN_FILE_NAMES = {
    "puzzles.csv",
    "practice_puzzles.csv",
    "sample_submission.csv",
    "santa-2026.zip",
    "kaggle.json",
    "access_token",
    ".env",
}

FORBIDDEN_SUBSTRINGS = (
    "access_token",
    "kaggle.json",
)

FORBIDDEN_SUFFIXES = (
    ".o",
    ".so",
    ".out",
    ".pyc",
    ".pyo",
    ".pem",
    ".key",
    ".zip",
)


def get_kaggle_bin() -> str:
    venv_bin = WORKSPACE_ROOT / ".venv" / "bin" / "kaggle"
    if venv_bin.is_file():
        return str(venv_bin)
    found = shutil.which("kaggle")
    if found:
        return found
    raise FileNotFoundError("kaggle CLI not found in .venv/bin/kaggle or PATH")


def get_username() -> str:
    """Return configured Kaggle username without reading or logging any token."""
    import kaggle

    username = kaggle.api.get_config_value("username")
    if not username:
        raise RuntimeError(
            "Kaggle username not configured. Ensure Kaggle CLI authentication is active."
        )
    return str(username)


def is_forbidden_upload_path(rel_path: str | Path) -> Optional[str]:
    """Return a non-empty reason string if rel_path must NEVER be uploaded to Kaggle."""
    p = Path(rel_path)
    parts = [part for part in p.parts if part not in (".", "")]
    if not parts:
        return "empty relative path"
    if ".." in parts:
        return "parent traversal not allowed"

    lower_parts = [part.lower() for part in parts]
    for part in lower_parts[:-1]:
        if part in FORBIDDEN_DIR_NAMES:
            return f"forbidden directory '{part}'"
    if lower_parts[0] == "data":
        return "competition data/ directory must never be uploaded"

    fname = lower_parts[-1]
    if fname in FORBIDDEN_FILE_NAMES:
        return f"forbidden filename '{fname}'"
    for sub in FORBIDDEN_SUBSTRINGS:
        if sub in fname:
            return f"forbidden credential pattern '{sub}'"
    for suffix in FORBIDDEN_SUFFIXES:
        if fname.endswith(suffix):
            return f"forbidden file suffix '{suffix}'"
    return None


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def slugify_title_from_slug(slug_tail: str) -> str:
    """Convert a kebab-case slug tail into a Title Case string that re-slugifies identically."""
    tokens = [tok for tok in re.split(r"[^a-zA-Z0-9]+", slug_tail) if tok]
    return " ".join(tok.upper() if tok.lower() in ("cpu", "gpu", "tpu") else tok.capitalize() for tok in tokens)


def enforce_private_kernel_metadata(meta: Dict[str, Any]) -> None:
    """Hard guardrail: every kernel pushed by this pipeline MUST be private."""
    if meta.get("is_private") is not True:
        raise ValueError(
            f"SECURITY POLICY VIOLATION: kernel '{meta.get('id')}' must set is_private=true (boolean)."
        )


def verify_kernel_private_on_server(kernel_ref: str) -> Dict[str, Any]:
    """Verify on Kaggle's server that the pushed kernel is strictly private."""
    import kaggle
    from kagglesdk.kernels.types.kernels_api_service import ApiGetKernelRequest

    owner, slug = kernel_ref.split("/", 1)
    if "/" in slug:
        slug = slug.split("/", 1)[0]
    with kaggle.api.build_kaggle_client() as client:
        req = ApiGetKernelRequest()
        req.user_name = owner
        req.kernel_slug = slug
        resp = client.kernels.kernels_api_client.get_kernel(req)
        m = resp.metadata
        if not bool(m.is_private):
            raise RuntimeError(
                f"SECURITY FAILURE: server reports kernel '{kernel_ref}' has is_private={m.is_private}!"
            )
        return {
            "ref": m.ref,
            "is_private": bool(m.is_private),
            "enable_gpu": bool(m.enable_gpu),
            "enable_tpu": bool(m.enable_tpu),
            "enable_internet": bool(m.enable_internet),
            "machine_shape": m.machine_shape,
            "current_version_number": getattr(m, "current_version_number", None),
        }


def verify_dataset_private_on_server(dataset_ref: str) -> Dict[str, Any]:
    """Verify on Kaggle's server that the created/updated dataset is strictly private."""
    import kaggle
    from kagglesdk.datasets.types.dataset_api_service import ApiGetDatasetRequest

    owner, slug = dataset_ref.split("/", 1)
    with kaggle.api.build_kaggle_client() as client:
        req = ApiGetDatasetRequest()
        req.owner_slug = owner
        req.dataset_slug = slug
        resp = client.datasets.dataset_api_client.get_dataset(req)
        if not bool(resp.is_private):
            raise RuntimeError(
                f"SECURITY FAILURE: server reports dataset '{dataset_ref}' has is_private={resp.is_private}!"
            )
        return {
            "ref": resp.ref,
            "is_private": bool(resp.is_private),
            "current_version_number": resp.current_version_number,
            "total_bytes": resp.total_bytes,
            "url": resp.url,
        }


def get_quota_summary() -> Dict[str, Any]:
    """Fetch live GPU/TPU weekly quota with accurate total_seconds() hours calculation."""
    import kaggle

    resp = kaggle.api.quota_view()
    refresh = resp.quota_refresh_time
    if refresh is not None and refresh.utcoffset() is None:
        refresh = refresh.replace(tzinfo=timezone.utc)
    out: Dict[str, Any] = {
        "refresh_at_utc": refresh.isoformat() if refresh is not None else None,
        "resources": {},
    }
    for name, q in (("GPU", resp.gpu_quota), ("TPU", resp.tpu_quota)):
        if q is None:
            continue
        used_s = q.time_used.total_seconds()
        total_s = q.total_time_allowed.total_seconds()
        out["resources"][name] = {
            "used_hours": round(used_s / 3600.0, 3),
            "remaining_hours": round(max(0.0, total_s - used_s) / 3600.0, 3),
            "total_hours": round(total_s / 3600.0, 3),
            "used_seconds": int(used_s),
            "total_seconds": int(total_s),
        }
    return out


def load_puzzle_ids(split: str = "scored") -> List[str]:
    """Read ONLY puzzle IDs from local data CSV (never loads or prints targets/values)."""
    if split == "scored":
        csv_path = WORKSPACE_ROOT / "data" / "puzzles.csv"
    elif split == "practice":
        csv_path = WORKSPACE_ROOT / "data" / "practice_puzzles.csv"
    else:
        raise ValueError(f"Unsupported split '{split}' (expected 'scored' or 'practice')")
    if not csv_path.is_file():
        raise FileNotFoundError(f"Missing local puzzle file: {csv_path}")

    ids: List[str] = []
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        header = next(reader, None)
        if not header or header[0].strip().lower() not in ("id", "puzzle_id"):
            raise ValueError(f"Unexpected CSV header first column in {csv_path}: {header[:1] if header else None}")
        for row in reader:
            if row and row[0].strip():
                ids.append(row[0].strip())
    return ids


def partition_ids(
    ids: Sequence[str],
    num_shards: int,
    mode: str = "round_robin",
) -> List[List[str]]:
    """Partition puzzle IDs across num_shards worker buckets."""
    if num_shards < 1:
        raise ValueError("num_shards must be >= 1")
    shards: List[List[str]] = [[] for _ in range(num_shards)]
    if mode == "round_robin":
        for idx, pid in enumerate(ids):
            shards[idx % num_shards].append(pid)
    elif mode == "contiguous":
        n = len(ids)
        base, rem = divmod(n, num_shards)
        pos = 0
        for s in range(num_shards):
            take = base + (1 if s < rem else 0)
            shards[s] = list(ids[pos : pos + take])
            pos += take
    else:
        raise ValueError(f"Unknown partition mode '{mode}' (expected 'round_robin' or 'contiguous')")
    return shards


def run_cli(cmd: Sequence[str], timeout: int = 300) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        list(cmd),
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )
