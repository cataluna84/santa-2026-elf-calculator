#!/usr/bin/env python3
"""Lightweight status watcher for TASK-72 Struct-LNS v2 60-puzzle pilot (3 private Kaggle CPU shards)."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

WORKSPACE_ROOT = Path("/home/cataluna84/Documents/Workspace/santa_2026_kaggle")
sys.path.insert(0, str(WORKSPACE_ROOT))

import kaggle

MANIFEST_PATH = WORKSPACE_ROOT / "runs/struct_lns_v2_pilot60/batch_manifest.json"


def check_status(kernel_ref: str) -> str:
    resp = kaggle.api.kernels_status(kernel_ref)
    st = getattr(resp, "status", None)
    return str(st) if st is not None else str(resp)


def main() -> int:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    workers = manifest["workers"]
    t0 = time.time()
    poll_interval = 30
    max_wait = 3600

    while True:
        statuses = {}
        all_done = True
        any_error = False
        for w in workers:
            ref = w["kernel_ref"]
            st = check_status(ref)
            statuses[ref] = st
            up = st.upper()
            if "COMPLETE" in up:
                continue
            if "ERROR" in up or "CANCEL" in up:
                any_error = True
                continue
            all_done = False

        elapsed = int(time.time() - t0)
        line = " | ".join(f"{k.split('/')[-1]}={v}" for k, v in statuses.items())
        print(f"[{elapsed:4d}s] {line}", flush=True)

        if any_error:
            print("DETECTED KERNEL ERROR/CANCEL — stopping monitor so agent can inspect logs!", flush=True)
            return 2
        if all_done:
            print("ALL 3 SHARDS COMPLETE!", flush=True)
            return 0
        if elapsed >= max_wait:
            print("TIMEOUT waiting for shards!", flush=True)
            return 124
        time.sleep(poll_interval)


if __name__ == "__main__":
    raise SystemExit(main())
