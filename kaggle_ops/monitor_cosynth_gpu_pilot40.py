#!/usr/bin/env python3
"""Lightweight 45-second polling monitor & output puller for TASK-70 CoSynth-GPU 40-puzzle 2x T4 pilot."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from kaggle_ops.common import WORKSPACE_ROOT, get_kaggle_bin, get_quota_summary, run_cli

RUN_DIR = WORKSPACE_ROOT / "runs/cosynth_gpu_pilot40"
MANIFEST_PATH = RUN_DIR / "batch_manifest.json"
POLL_INTERVAL_SEC = 45
MAX_WAIT_SEC = 5400


def save_manifest(manifest: dict) -> None:
    tmp = MANIFEST_PATH.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    tmp.replace(MANIFEST_PATH)


def main() -> int:
    import kaggle

    api = kaggle.api
    kaggle_bin = get_kaggle_bin()
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    w = manifest["worker"]
    ref = w["kernel_ref"]
    ver = w.get("version_number")
    qref = f"{ref}/{ver}" if ver else ref

    t0 = time.perf_counter()
    last_state = None
    print(f"[MONITOR START] qref={qref} poll={POLL_INTERVAL_SEC}s utc={time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}", flush=True)

    while time.perf_counter() - t0 < MAX_WAIT_SEC:
        try:
            st = api.kernels_status(qref)
            st_str = str(st.status)
            fail_msg = st.failure_message or ""
        except Exception as exc:
            print(f"[POLL WARN] {exc}", flush=True)
            time.sleep(POLL_INTERVAL_SEC)
            continue

        elapsed = round(time.perf_counter() - t0, 1)
        if st_str != last_state:
            print(f"[t={elapsed:7.1f}s utc={time.strftime('%H:%M:%SZ', time.gmtime())}] {qref}: {st_str} {fail_msg}", flush=True)
            last_state = st_str
            w["last_status"] = st_str
            save_manifest(manifest)

        up = st_str.upper()
        if "COMPLETE" in up or "ERROR" in up or "CANCEL" in up:
            pulled_dir = RUN_DIR / "pulled"
            pulled_dir.mkdir(parents=True, exist_ok=True)
            p = run_cli([kaggle_bin, "kernels", "output", qref, "-p", str(pulled_dir), "-o"], timeout=300)
            quota_after = get_quota_summary()
            manifest["quota_after"] = quota_after
            w["pulled_dir"] = str(pulled_dir)
            w["pull_rc"] = p.returncode
            w["pulled_at_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            w["completed"] = ("COMPLETE" in up and p.returncode == 0)
            w["failed"] = not w["completed"]
            w["failure_reason"] = fail_msg
            save_manifest(manifest)

            stats_p = pulled_dir / "pilot40_stats.json"
            if stats_p.is_file():
                sd = json.loads(stats_p.read_text(encoding="utf-8"))
                print(
                    f"[PULLED] status={sd.get('status')} unit_test_passed={(sd.get('unit_test') or {}).get('passed')} "
                    f"totals={sd.get('totals')} wall={sd.get('total_elapsed_sec')}s "
                    f"quota_rem={quota_after['resources']['GPU']['remaining_hours']}h",
                    flush=True,
                )
            else:
                print(f"[PULLED NO STATS] status={st_str} pull_rc={p.returncode} fail={fail_msg}", flush=True)
            return 0 if w["completed"] else 1

        time.sleep(POLL_INTERVAL_SEC)

    print(f"[MONITOR TIMEOUT] exceeded {MAX_WAIT_SEC}s", flush=True)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
