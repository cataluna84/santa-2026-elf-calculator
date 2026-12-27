"""Offline names used when rendering CPU worker templates."""
import os


def slug(key, default):
    name = os.environ.get("SANTA_" + key, default)
    if not name or not name.replace("-", "").isalnum() or not name.isascii():
        raise ValueError("Expected a slug in SANTA_" + key)
    return name


OWNER = slug("OWNER", "example-owner")


def worker(index):
    return slug(f"CPU_SLOT_{index}", f"research-cpu-{index:02d}")


def dataset(name):
    return slug("DATASET", name.replace("_", "-"))


def stage_bundle(**kwargs):
    """Keep proprietary fixtures under the terms of their original sources."""
    import json
    from pathlib import Path
    from kaggle_ops.common import DEFAULT_STAGING_DIR
    from kaggle_ops.package_dataset import build_staged_dataset

    # The shared packer clears files under an existing stage directory.
    stage = kwargs.get("stage_dir") or DEFAULT_STAGING_DIR / kwargs["slug"]
    stage.mkdir(parents=True, exist_ok=False)
    info = build_staged_dataset(**kwargs)
    path = Path(info["stage_dir"]) / "dataset-metadata.json"
    metadata = json.loads(path.read_text())
    metadata["licenses"] = [{"name": "other"}]
    path.write_text(json.dumps(metadata, indent=2) + "\n")
    return info
