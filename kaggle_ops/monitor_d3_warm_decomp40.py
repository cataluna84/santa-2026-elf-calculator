#!/usr/bin/env python3
"""Wait for TASK-114 2-shard Kaggle CPU run (worker-01, worker-02) to finish (or fail fast) and pull outputs."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

WORKSPACE_ROOT = Path("/home/cataluna84/Documents/Workspace/santa_2026_kaggle")
sys.path.insert(0, str(WORKSPACE_ROOT))

import kaggle
from kaggle_ops.common import get_kaggle_bin

MANIFEST = WORKSPACE_ROOT / "runs/kaggle_d3_warm_decomp40/launch_manifest.json"
OUT_ROOT = WORKSPACE_ROOT / "runs/kaggle_d3_warm_decomp40"


def pull_shard(ref: str, dst: Path) -> int:
    dst.mkdir(parents=True, exist_ok=True)
    cmd = [get_kaggle_bin(), "kernels", "output", ref, "-p", str(dst)]
    cp = subprocess.run(cmd, capture_output=True, text=True, check=False)
    print(f"[PULL] {ref} -> {dst} rc={cp.returncode}\n{cp.stdout}{cp.stderr}", flush=True)
    return cp.returncode


def main() -> int:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    workers = manifest["workers"]
    t0 = time.time()
    max_wait = 5400  # 90 min hard cap

    terminal = {"COMPLETE", "ERROR", "CANCEL_ACKNOWLEDGED", "FAILED"}
    bad = {"ERROR", "CANCEL_ACKNOWLEDGED", "FAILED"}
    last_states: dict[str, str] = {}

    # Grace period so newly pushed kernels transition out of prior COMPLETE if needed.
    time.sleep(15)

    while time.time() - t0 < max_wait:
        states = {}
        for w in workers:
            ref = w["kernel_ref"]
            try:
                st = kaggle.api.kernels_status(ref)
                raw = str(getattr(st, "status", st))
                s = raw.split(".")[-1].upper()
                msg = str(getattr(st, "failure_message", "") or getattr(st, "failureMessage", "") or "")
                states[ref] = (s, msg)
            except Exception as exc:
                states[ref] = ("POLL_ERR", str(exc)[:120])

        summary = {k: v[0] for k, v in states.items()}
        if summary != last_states:
            elapsed = int(time.time() - t0)
            print(f"[{elapsed:4d}s] states={summary}", flush=True)
            for ref, (s, msg) in states.items():
                if msg:
                    print(f"  {ref} msg: {msg}", flush=True)
            last_states = summary

        if any(v[0] in bad for v in states.values()):
            print("[FAIL-FAST] At least one shard errored; pulling outputs/logs...", flush=True)
            for w in workers:
                pull_shard(w["kernel_ref"], OUT_ROOT / f"shard_{w['shard_index']}")
            return 1

        if all(v[0] in terminal for v in states.values()):
            print("[TERMINAL] All shards finished!", flush=True)
            for w in workers:
                pull_shard(w["kernel_ref"], OUT_ROOT / f"shard_{w['shard_index']}")
            failed = [k for k, v in states.items() if v[0] != "COMPLETE"]
            return 1 if failed else 0

        time.sleep(30)

    print("[TIMEOUT] Exceeded max_wait", flush=True)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
