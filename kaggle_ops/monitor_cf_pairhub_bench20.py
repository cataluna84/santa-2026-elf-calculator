#!/usr/bin/env python3
"""Hands-off monitor for the 2 private Kaggle CPU CF-PairHub bench20 shards."""

from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

WORKSPACE_ROOT = Path("/home/cataluna84/Documents/Workspace/santa_2026_kaggle")
sys.path.insert(0, str(WORKSPACE_ROOT))

from kaggle_ops.common import get_kaggle_bin, get_quota_summary, run_cli

csv.field_size_limit(16 * 1024 * 1024)

MANIFEST_PATH = WORKSPACE_ROOT / "runs/cf_pairhub/batch_manifest.json"
POLL_SEC = 45
MAX_WAIT_SEC = 7200  # 2h safety cap (expected ~20 min)


def save_manifest(m: dict) -> None:
    tmp = MANIFEST_PATH.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(m, indent=2) + "\n", encoding="utf-8")
    tmp.replace(MANIFEST_PATH)


def main() -> int:
    import kaggle

    api = kaggle.api
    kaggle_bin = get_kaggle_bin()
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    out_root = Path(manifest["output_dir"])
    workers = manifest["workers"]

    t0 = time.perf_counter()
    print(
        f"[MONITOR START] batch={manifest['batch_id']} shards={len(workers)} "
        f"poll={POLL_SEC}s utc={time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}",
        flush=True,
    )

    while time.perf_counter() - t0 < MAX_WAIT_SEC:
        done = 0
        failed = 0
        parts = []

        for w in workers:
            si = int(w["shard_index"])
            if w.get("completed"):
                done += 1
                parts.append(f"s{si}:DONE")
                continue
            if w.get("failed"):
                failed += 1
                parts.append(f"s{si}:FAIL")
                continue

            ref = w["kernel_ref"]
            try:
                st = api.kernels_status(ref)
                raw = str(getattr(st, "status", st)).upper()
                if "." in raw:
                    raw = raw.split(".")[-1]
                fmsg = getattr(st, "failure_message", None) or getattr(st, "failureMessage", None)
            except Exception as exc:
                raw = f"ERR({exc})"
                fmsg = None

            parts.append(f"s{si}:{raw}")

            if raw == "COMPLETE":
                sdir = out_root / f"shard_{si:02d}"
                sdir.mkdir(parents=True, exist_ok=True)
                cp = run_cli([kaggle_bin, "kernels", "output", ref, "-p", str(sdir), "-o"], timeout=300)
                if cp.returncode == 0:
                    w["completed"] = True
                    w["pulled_dir"] = str(sdir)
                    w["completed_at_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
                    done += 1
                    print(f"[PULLED s{si:02d}] {ref} -> {sdir}", flush=True)
                else:
                    print(f"[PULL ERR s{si:02d}] rc={cp.returncode} {cp.stderr}", flush=True)
                save_manifest(manifest)
            elif raw in ("ERROR", "CANCEL_ACKNOWLEDGED", "CANCELLED"):
                sdir = out_root / f"shard_{si:02d}"
                sdir.mkdir(parents=True, exist_ok=True)
                run_cli([kaggle_bin, "kernels", "output", ref, "-p", str(sdir), "-o"], timeout=300)
                w["failed"] = True
                w["failure_message"] = str(fmsg)
                failed += 1
                print(f"[FAILED s{si:02d}] {ref} status={raw} msg={fmsg}", flush=True)
                save_manifest(manifest)

        el = int(time.perf_counter() - t0)
        print(f"[TICK +{el}s] " + " | ".join(parts), flush=True)

        if done + failed == len(workers):
            break
        time.sleep(POLL_SEC)

    quota_after = get_quota_summary()
    manifest["quota_after"] = quota_after
    save_manifest(manifest)
    q_before = manifest["quota_before"]["resources"]["GPU"]["used_hours"]
    q_after = quota_after["resources"]["GPU"]["used_hours"]
    print(
        f"[MONITOR END] done={done}/{len(workers)} failed={failed} "
        f"GPU quota before={q_before}h after={q_after}h delta={q_after - q_before:+.3f}h",
        flush=True,
    )
    return 0 if (done == len(workers) and failed == 0) else 1


if __name__ == "__main__":
    raise SystemExit(main())
