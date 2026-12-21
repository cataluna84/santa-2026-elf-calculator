#!/usr/bin/env python3
"""Lightweight 45-second polling monitor & output puller for TASK-72 BM v4 Pilot30."""

from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from kaggle_ops.common import WORKSPACE_ROOT, get_kaggle_bin, run_cli

csv.field_size_limit(16 * 1024 * 1024)

RUN_DIR = WORKSPACE_ROOT / "runs/bm_v4_pilot30"
MANIFEST_PATH = RUN_DIR / "batch_manifest.json"
POLL_INTERVAL_SEC = 45
MAX_WAIT_SEC = 4200


def save_manifest(manifest: dict) -> None:
    tmp = MANIFEST_PATH.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    tmp.replace(MANIFEST_PATH)


def validate_outputs(pulled_dir: Path, expected_ids: list[str]) -> tuple[bool, str]:
    required_csvs = (
        "ctrl_v3.csv",
        "ctrl_v3_tw8.csv",
        "treat_v4.csv",
        "treat_v4_tw8.csv",
        "pilot30_best.csv",
    )
    missing = [name for name in required_csvs if not (pulled_dir / name).is_file()]
    if missing:
        return False, f"missing files: {missing}"
    exp_set = set(expected_ids)
    counts = {}
    for name in required_csvs:
        seen = []
        with (pulled_dir / name).open("r", encoding="utf-8", newline="") as f:
            r = csv.reader(f)
            hdr = next(r, None)
            if hdr != ["id", "program"]:
                return False, f"{name}: bad header {hdr}"
            for row in r:
                if len(row) >= 2 and row[0].strip():
                    seen.append(row[0].strip())
        counts[name] = len(seen)
        if set(seen) != exp_set or len(seen) != len(expected_ids):
            return False, f"{name}: id mismatch got {len(seen)} vs {len(expected_ids)}"
    return True, f"ok {counts}"


def main() -> int:
    import kaggle

    api = kaggle.api
    kaggle_bin = get_kaggle_bin()
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    w = manifest["workers"][0]
    ref = w["kernel_ref"]
    ver = w.get("version_number")
    qref = f"{ref}/{ver}" if ver else ref

    t0 = time.perf_counter()
    last_state = None
    print(f"[MONITOR START] {qref} poll={POLL_INTERVAL_SEC}s cap={MAX_WAIT_SEC}s", flush=True)

    while time.perf_counter() - t0 < MAX_WAIT_SEC:
        if w.get("completed") or w.get("failed"):
            break
        try:
            st = api.kernels_status(qref)
            st_str = str(st.status)
            fail_msg = st.failure_message or ""
        except Exception as exc:
            print(f"[POLL WARN] {exc}", flush=True)
            time.sleep(POLL_INTERVAL_SEC)
            continue

        elapsed = round(time.perf_counter() - t0, 1)
        if last_state != st_str:
            print(f"[{elapsed:6.1f}s] {qref} -> {st_str} {fail_msg}".strip(), flush=True)
            last_state = st_str
            w["last_status"] = st_str
            save_manifest(manifest)

        up = st_str.upper()
        if "COMPLETE" in up:
            pulled_dir = RUN_DIR / "pulled"
            pulled_dir.mkdir(parents=True, exist_ok=True)
            p = run_cli([kaggle_bin, "kernels", "output", qref, "-p", str(pulled_dir), "-o"], timeout=300)
            ok, reason = validate_outputs(pulled_dir, w["puzzle_ids"])
            stats_file = pulled_dir / "pilot30_stats.json"
            stats = json.loads(stats_file.read_text(encoding="utf-8")) if stats_file.is_file() else {}
            if p.returncode == 0 and ok:
                w["completed"] = True
                w["pulled_dir"] = str(pulled_dir)
                w["pulled_at_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
                w["stats_summary"] = {
                    "status": stats.get("status"),
                    "wall_sec": stats.get("wall_sec"),
                    "ops_summary": stats.get("ops_summary"),
                    "all_rcs": stats.get("all_rcs"),
                }
                save_manifest(manifest)
                print(f"[PULLED OK] {reason} wall={stats.get('wall_sec')} rcs={stats.get('all_rcs')}", flush=True)
                return 0
            else:
                w["failed"] = True
                w["failure_reason"] = f"pull_or_validate_fail:rc={p.returncode}:{reason}"
                save_manifest(manifest)
                print(f"[PULL/VALIDATE FAIL] rc={p.returncode} reason={reason}", flush=True)
                return 1
        elif "ERROR" in up or "CANCEL" in up:
            pulled_dir = RUN_DIR / "pulled"
            pulled_dir.mkdir(parents=True, exist_ok=True)
            run_cli([kaggle_bin, "kernels", "output", qref, "-p", str(pulled_dir), "-o"], timeout=180)
            w["failed"] = True
            w["failure_reason"] = f"{st_str}:{fail_msg}"
            save_manifest(manifest)
            print(f"[FAIL] status={st_str} fail={fail_msg}", flush=True)
            return 1

        time.sleep(POLL_INTERVAL_SEC)

    print(f"[MONITOR TIMEOUT] exceeded {MAX_WAIT_SEC}s", flush=True)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
