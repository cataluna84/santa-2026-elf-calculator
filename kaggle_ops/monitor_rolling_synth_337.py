#!/usr/bin/env python3
"""Lightweight 90-second polling monitor & output puller for TASK-52
(Private Kaggle 4xT4 Rolling-Pool GPU-Synth v3.1 -> Bilinear-MITM v3 -> bidirectional
Triwalk v5 crossover on all 337 <=55b independent+mixed puzzles)."""

from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from kaggle_ops.common import WORKSPACE_ROOT, get_kaggle_bin, run_cli

csv.field_size_limit(16 * 1024 * 1024)

RUN_DIR = WORKSPACE_ROOT / "runs/kaggle_rolling_synth_337"
MANIFEST_PATH = RUN_DIR / "batch_manifest.json"
POLL_INTERVAL_SEC = 90
MAX_WAIT_SEC = 21600  # 6 hours safety cap


def save_manifest(manifest: dict) -> None:
    tmp = MANIFEST_PATH.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    tmp.replace(MANIFEST_PATH)


def validate_pulled_shard(s_dir: Path, expected_ids: list[str]) -> tuple[bool, str]:
    required_csvs = ("shard_cold.csv", "shard_bm.csv", "shard_tw_a.csv", "shard_tw_b.csv")
    missing = [name for name in required_csvs if not (s_dir / name).is_file()]
    if missing:
        return False, f"missing files: {missing}"
    exp_set = set(expected_ids)
    counts = {}
    for name in required_csvs:
        seen = []
        with (s_dir / name).open("r", encoding="utf-8", newline="") as f:
            r = csv.reader(f)
            hdr = next(r, None)
            if hdr != ["id", "program"]:
                return False, f"{name}: bad header {hdr}"
            for row in r:
                if len(row) >= 2 and row[0].strip():
                    seen.append(row[0].strip())
        counts[name] = len(seen)
        if name != "shard_cold.csv":
            if set(seen) != exp_set or len(seen) != len(expected_ids):
                return False, f"{name}: id mismatch got {len(seen)} vs expected {len(expected_ids)}"
    return True, f"ok {counts}"


def main() -> int:
    import kaggle

    api = kaggle.api
    kaggle_bin = get_kaggle_bin()
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    workers = manifest["workers"]

    t0 = time.perf_counter()
    last_states: dict[int, str] = {}

    print(
        f"[MONITOR START] batch={manifest['batch_id']} shards={len(workers)} "
        f"poll={POLL_INTERVAL_SEC}s cap={MAX_WAIT_SEC}s utc={time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}",
        flush=True,
    )

    while time.perf_counter() - t0 < MAX_WAIT_SEC:
        active_count = 0
        completed_count = 0
        failed_count = 0

        for w in workers:
            si = int(w["shard_index"])
            if w.get("completed"):
                completed_count += 1
                continue
            if w.get("failed"):
                failed_count += 1
                continue
            if not w.get("pushed"):
                continue

            ref = w["kernel_ref"]
            ver = w.get("version_number")
            qref = f"{ref}/{ver}" if ver else ref
            try:
                st = api.kernels_status(qref)
                st_str = str(st.status)
                fail_msg = st.failure_message or ""
            except Exception as exc:
                print(f"[POLL WARN s{si:02d}] {exc}", flush=True)
                active_count += 1
                continue

            if last_states.get(si) != st_str:
                elapsed = round(time.perf_counter() - t0, 1)
                print(
                    f"[t={elapsed:7.1f}s utc={time.strftime('%H:%M:%SZ', time.gmtime())}] "
                    f"shard_{si:02d} ({qref}): {st_str} {fail_msg}",
                    flush=True,
                )
                last_states[si] = st_str
                w["last_status"] = st_str
                save_manifest(manifest)

            up = st_str.upper()
            if "COMPLETE" in up:
                s_dir = RUN_DIR / f"shard_{si:02d}"
                s_dir.mkdir(parents=True, exist_ok=True)
                p = run_cli([kaggle_bin, "kernels", "output", qref, "-p", str(s_dir), "-o"], timeout=300)
                ok, reason = validate_pulled_shard(s_dir, w["puzzle_ids"])
                stats_file = s_dir / "shard_stats.json"
                stats = json.loads(stats_file.read_text(encoding="utf-8")) if stats_file.is_file() else {}
                if p.returncode == 0 and ok:
                    w["completed"] = True
                    w["pulled_dir"] = str(s_dir)
                    w["pulled_at_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
                    w["stats_summary"] = {
                        "status": stats.get("status"),
                        "total_elapsed_sec": stats.get("total_elapsed_sec"),
                        "gpu_wall_sec": stats.get("gpu_wall_sec"),
                        "tw_a_total_sec": stats.get("tw_a_total_sec"),
                        "tw_b_total_sec": stats.get("tw_b_total_sec"),
                        "stage_ops": stats.get("stage_ops"),
                        "gpu_telemetry_summary": stats.get("gpu_telemetry_summary"),
                        "all_rcs": stats.get("all_rcs"),
                    }
                    completed_count += 1
                    comb = (stats.get("stage_ops") or {}).get("combined_monotone") or {}
                    print(
                        f"[PULLED OK s{si:02d}] {reason} "
                        f"init={comb.get('init_total_ops')} -> best={comb.get('best_total_ops')} "
                        f"(delta={comb.get('delta_ops')}, imp={comb.get('improved_puzzles')}) "
                        f"gpu_wall={stats.get('gpu_wall_sec')}s total={stats.get('total_elapsed_sec')}s "
                        f"rcs={stats.get('all_rcs')}",
                        flush=True,
                    )
                else:
                    w["failed"] = True
                    w["failure_reason"] = f"pull_or_validate_fail:rc={p.returncode}:{reason}"
                    failed_count += 1
                    print(f"[PULL/VALIDATE FAIL s{si:02d}] rc={p.returncode} reason={reason}", flush=True)
                save_manifest(manifest)
            elif "ERROR" in up or "CANCEL" in up:
                s_dir = RUN_DIR / f"shard_{si:02d}"
                s_dir.mkdir(parents=True, exist_ok=True)
                run_cli([kaggle_bin, "kernels", "output", qref, "-p", str(s_dir), "-o"], timeout=180)
                w["failed"] = True
                w["failure_reason"] = f"{st_str}:{fail_msg}"
                failed_count += 1
                print(f"[FAIL s{si:02d}] status={st_str} fail={fail_msg}", flush=True)
                save_manifest(manifest)
            else:
                active_count += 1

        if completed_count + failed_count == len(workers):
            total_wall = round(time.perf_counter() - t0, 1)
            print(
                f"[MONITOR COMPLETE] completed={completed_count}/{len(workers)} "
                f"failed={failed_count} wall_sec={total_wall}",
                flush=True,
            )
            return 0 if failed_count == 0 else 1

        print(
            f"[TICK t={time.perf_counter() - t0:7.1f}s utc={time.strftime('%H:%M:%SZ', time.gmtime())}] "
            f"completed={completed_count} active={active_count} failed={failed_count}",
            flush=True,
        )
        time.sleep(POLL_INTERVAL_SEC)

    print(f"[MONITOR TIMEOUT] exceeded {MAX_WAIT_SEC}s", flush=True)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
