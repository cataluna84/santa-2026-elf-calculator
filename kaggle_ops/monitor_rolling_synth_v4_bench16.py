#!/usr/bin/env python3
"""Lightweight 60-second polling monitor & output puller for TASK-58
(Private Kaggle 2x Tesla T4 Rolling-Synth v4 Hyper-MITM 16-puzzle benchmark)."""

from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from kaggle_ops.common import WORKSPACE_ROOT, get_kaggle_bin, run_cli

csv.field_size_limit(16 * 1024 * 1024)

OUT_DIR = WORKSPACE_ROOT / "runs/rolling_synth_v4/kaggle_bench"
MANIFEST_PATH = OUT_DIR / "batch_manifest.json"
POLL_INTERVAL_SEC = 60
MAX_WAIT_SEC = 7200


def save_manifest(manifest: dict) -> None:
    tmp = MANIFEST_PATH.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    tmp.replace(MANIFEST_PATH)


def validate_pulled(out_dir: Path, expected_ids: list[str]) -> tuple[bool, str]:
    required_csvs = (
        "v4_cold.csv",
        "v4_best.csv",
        "v4_bm.csv",
        "v4_tw_pure.csv",
        "v4_tw_a.csv",
        "v4_tw_b.csv",
        "v4_pure_best.csv",
        "rolling_v4_bench16_best.csv",
    )
    missing = [name for name in required_csvs if not (out_dir / name).is_file()]
    if missing:
        return False, f"missing files: {missing}"
    exp_set = set(expected_ids)
    counts = {}
    for name in required_csvs:
        seen = []
        with (out_dir / name).open("r", encoding="utf-8", newline="") as f:
            r = csv.reader(f)
            hdr = next(r, None)
            if hdr != ["id", "program"]:
                return False, f"{name}: bad header {hdr}"
            for row in r:
                if len(row) >= 2 and row[0].strip():
                    seen.append(row[0].strip())
        counts[name] = len(seen)
        if set(seen) != exp_set or len(seen) != len(expected_ids):
            return False, f"{name}: id mismatch got {len(seen)} vs expected {len(expected_ids)}"
    return True, f"ok {counts}"


def main() -> int:
    import kaggle

    api = kaggle.api
    kaggle_bin = get_kaggle_bin()
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    ref = manifest["kernel_ref"]
    ver = manifest.get("version_number")
    qref = f"{ref}/{ver}" if ver else ref
    expected_ids = manifest["puzzle_ids"]

    t0 = time.perf_counter()
    last_state = None
    print(
        f"[MONITOR START] kernel={qref} poll={POLL_INTERVAL_SEC}s cap={MAX_WAIT_SEC}s "
        f"utc={time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}",
        flush=True,
    )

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
            print(
                f"[t={elapsed:7.1f}s utc={time.strftime('%H:%M:%SZ', time.gmtime())}] "
                f"{qref}: {st_str} {fail_msg}",
                flush=True,
            )
            last_state = st_str
            manifest["last_status"] = st_str
            save_manifest(manifest)

        up = st_str.upper()
        if "COMPLETE" in up:
            pulled_dir = OUT_DIR / "pulled"
            pulled_dir.mkdir(parents=True, exist_ok=True)
            p = run_cli([kaggle_bin, "kernels", "output", qref, "-p", str(pulled_dir), "-o"], timeout=300)
            ok, reason = validate_pulled(pulled_dir, expected_ids)
            stats_file = pulled_dir / "bench_stats.json"
            stats = json.loads(stats_file.read_text(encoding="utf-8")) if stats_file.is_file() else {}
            if p.returncode == 0 and ok:
                manifest["completed"] = True
                manifest["pulled_dir"] = str(pulled_dir)
                manifest["pulled_at_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
                manifest["stats_summary"] = {
                    "status": stats.get("status"),
                    "total_elapsed_sec": stats.get("total_elapsed_sec"),
                    "gpu_wall_sec": stats.get("gpu_wall_sec"),
                    "stage_ops": stats.get("stage_ops"),
                    "all_rcs": stats.get("all_rcs"),
                }
                save_manifest(manifest)
                comb = (stats.get("stage_ops") or {}).get("combined_monotone") or {}
                pure = (stats.get("stage_ops") or {}).get("pure_cleanroom_best") or {}
                print(
                    f"[PULLED OK] {reason} init={comb.get('init_total_ops')} "
                    f"pure_best={pure.get('pure_total_ops')} (delta={pure.get('delta_vs_init')}, wins={pure.get('strict_wins_vs_init')}) "
                    f"combined_best={comb.get('best_total_ops')} (delta={comb.get('delta_ops')}, imp={comb.get('improved_puzzles')}) "
                    f"gpu_wall={stats.get('gpu_wall_sec')}s total={stats.get('total_elapsed_sec')}s rcs={stats.get('all_rcs')}",
                    flush=True,
                )
                return 0
            else:
                manifest["failed"] = True
                manifest["failure_reason"] = f"pull_or_validate_fail:rc={p.returncode}:{reason}"
                save_manifest(manifest)
                print(f"[PULL/VALIDATE FAIL] rc={p.returncode} reason={reason}", flush=True)
                return 1
        elif "ERROR" in up or "CANCEL" in up:
            pulled_dir = OUT_DIR / "pulled"
            pulled_dir.mkdir(parents=True, exist_ok=True)
            run_cli([kaggle_bin, "kernels", "output", qref, "-p", str(pulled_dir), "-o"], timeout=180)
            manifest["failed"] = True
            manifest["failure_reason"] = f"{st_str}:{fail_msg}"
            save_manifest(manifest)
            print(f"[FAIL] status={st_str} fail={fail_msg}", flush=True)
            return 1

        time.sleep(POLL_INTERVAL_SEC)

    print(f"[MONITOR TIMEOUT] exceeded {MAX_WAIT_SEC}s", flush=True)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
