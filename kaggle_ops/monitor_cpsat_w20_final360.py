#!/usr/bin/env python3
"""Hands-off monitor & auto-puller for the 3 private Kaggle CPU Wave 20 CP-SAT Pass-3 shards (TASK-103)."""

from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from kaggle_ops.common import (
    WORKSPACE_ROOT,
    get_kaggle_bin,
    get_quota_summary,
    run_cli,
    verify_kernel_private_on_server,
)

csv.field_size_limit(16 * 1024 * 1024)

RUN_DIR = WORKSPACE_ROOT / "runs/kaggle_cpsat_w20_final360"
MANIFEST_PATH = RUN_DIR / "batch_manifest.json"
POLL_INTERVAL_SEC = 45
MAX_WAIT_SEC = 7200
MAX_RETRIES = 1


def validate_pulled_shard(w_dir: Path, shard_idx: int, expected_ids: list[str]) -> tuple[bool, str]:
    csv_path = w_dir / f"shard_{shard_idx:02d}_cpsat.csv"
    if not csv_path.is_file():
        return False, f"missing {csv_path.name}"
    seen: list[str] = []
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        r = csv.reader(f)
        hdr = next(r, None)
        if hdr != ["id", "program"]:
            return False, f"bad header in {csv_path.name}: {hdr}"
        for row in r:
            if len(row) >= 2 and row[0].strip():
                seen.append(row[0].strip())
    if set(seen) != set(expected_ids) or len(seen) != len(expected_ids):
        return False, f"id mismatch in {csv_path.name}: got {len(seen)} vs expected {len(expected_ids)}"
    stats_path = w_dir / f"shard_{shard_idx:02d}_stats.json"
    if not stats_path.is_file():
        return False, f"missing {stats_path.name}"
    st_obj = json.loads(stats_path.read_text(encoding="utf-8"))
    if not st_obj.get("ortools_ok"):
        return False, f"ortools_ok=False in {stats_path.name}"
    return True, "ok"


def save_manifest(manifest: dict) -> None:
    tmp = MANIFEST_PATH.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    tmp.replace(MANIFEST_PATH)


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
        f"poll={POLL_INTERVAL_SEC}s utc={time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}",
        flush=True,
    )

    while time.perf_counter() - t0 < MAX_WAIT_SEC:
        completed_cnt = 0
        failed_cnt = 0
        active_cnt = 0

        for w in workers:
            si = int(w["shard_index"])
            ref = w["kernel_ref"]

            if w.get("completed"):
                completed_cnt += 1
                continue
            if w.get("failed"):
                failed_cnt += 1
                continue
            if not w.get("pushed"):
                failed_cnt += 1
                continue

            try:
                st = api.kernels_status(ref)
                raw_status = str(getattr(st, "status", "UNKNOWN"))
                if "." in raw_status:
                    raw_status = raw_status.split(".")[-1]
                raw_status = raw_status.upper()
                fail_msg = getattr(st, "failure_message", None) or getattr(st, "failureMessage", None)
            except Exception as exc:
                raw_status = f"POLL_ERR:{exc}"
                fail_msg = None

            if last_states.get(si) != raw_status:
                print(
                    f"[STATE t={time.perf_counter() - t0:6.1f}s] shard={si:02d} ({ref}) -> {raw_status}"
                    + (f" ({fail_msg})" if fail_msg else ""),
                    flush=True,
                )
                last_states[si] = raw_status

            if raw_status == "COMPLETE":
                w_out = RUN_DIR / f"shard_{si:02d}"
                w_out.mkdir(parents=True, exist_ok=True)
                pull_proc = run_cli(
                    [kaggle_bin, "kernels", "output", ref, "-p", str(w_out), "-o"],
                    timeout=300,
                )
                ok, reason = (False, f"pull rc={pull_proc.returncode}: {pull_proc.stderr[-300:]}")
                if pull_proc.returncode == 0:
                    ok, reason = validate_pulled_shard(w_out, si, w["puzzle_ids"])

                if ok:
                    w["completed"] = True
                    w["completed_at_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
                    w["pulled_dir"] = str(w_out)
                    stats_p = w_out / f"shard_{si:02d}_stats.json"
                    if stats_p.is_file():
                        st_obj = json.loads(stats_p.read_text(encoding="utf-8"))
                        w["stats_summary"] = {
                            "ortools_ok": st_obj.get("ortools_ok"),
                            "wheel_method": (st_obj.get("wheel_info") or {}).get("method"),
                            "init_total_ops": st_obj.get("init_total_ops"),
                            "cpsat_total_ops": st_obj.get("cpsat_total_ops"),
                            "cpsat_delta_ops": st_obj.get("cpsat_delta_ops"),
                            "cpsat_improved_puzzles": st_obj.get("cpsat_improved_puzzles"),
                            "cpsat_equal_distinct_puzzles": st_obj.get("cpsat_equal_distinct_puzzles"),
                            "cpsat_elapsed_sec": st_obj.get("cpsat_elapsed_sec"),
                            "total_elapsed_sec": st_obj.get("total_elapsed_sec"),
                        }
                    save_manifest(manifest)
                    completed_cnt += 1
                    print(f"[PULLED s{si:02d}] VALID summary={w.get('stats_summary')}", flush=True)
                else:
                    print(f"[PULL FAIL s{si:02d}] {reason}", flush=True)
                    retries = int(w.get("retries", 0))
                    if retries < MAX_RETRIES:
                        w["retries"] = retries + 1
                        resp = api.kernels_push(str(w["worker_dir"]), timeout=None, acc=None, no_run=False)
                        if resp is not None and not getattr(resp, "error", None):
                            w["server_metadata"] = verify_kernel_private_on_server(ref)
                            w["version_number"] = getattr(resp, "versionNumber", None)
                            last_states.pop(si, None)
                            active_cnt += 1
                            save_manifest(manifest)
                            print(f"[RETRY PUSH s{si:02d}] attempt={w['retries']} v{w['version_number']}", flush=True)
                        else:
                            w["failed"] = True
                            w["failure_reason"] = f"{reason}; retry push error: {getattr(resp, 'error', 'unknown')}"
                            save_manifest(manifest)
                            failed_cnt += 1
                    else:
                        w["failed"] = True
                        w["failure_reason"] = reason
                        save_manifest(manifest)
                        failed_cnt += 1

            elif raw_status in ("ERROR", "CANCEL_ACKNOWLEDGED", "CANCEL_REQUESTED"):
                w_out = RUN_DIR / f"shard_{si:02d}"
                w_out.mkdir(parents=True, exist_ok=True)
                run_cli([kaggle_bin, "kernels", "output", ref, "-p", str(w_out), "-o"], timeout=180)
                retries = int(w.get("retries", 0))
                if retries < MAX_RETRIES:
                    w["retries"] = retries + 1
                    resp = api.kernels_push(str(w["worker_dir"]), timeout=None, acc=None, no_run=False)
                    if resp is not None and not getattr(resp, "error", None):
                        w["server_metadata"] = verify_kernel_private_on_server(ref)
                        w["version_number"] = getattr(resp, "versionNumber", None)
                        last_states.pop(si, None)
                        active_cnt += 1
                        save_manifest(manifest)
                        print(f"[RETRY AFTER {raw_status} s{si:02d}] attempt={w['retries']} v{w['version_number']}", flush=True)
                    else:
                        w["failed"] = True
                        w["failure_reason"] = f"{raw_status} ({fail_msg})"
                        save_manifest(manifest)
                        failed_cnt += 1
                else:
                    w["failed"] = True
                    w["failure_reason"] = f"{raw_status} ({fail_msg})"
                    save_manifest(manifest)
                    failed_cnt += 1
            else:
                active_cnt += 1

        if completed_cnt + failed_cnt == len(workers):
            quota_after = get_quota_summary()
            manifest["quota_after"] = quota_after
            manifest["monitor_finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            save_manifest(manifest)
            gpu_before = manifest.get("quota_before", {}).get("resources", {}).get("GPU", {}).get("used_hours")
            gpu_after = quota_after.get("resources", {}).get("GPU", {}).get("used_hours")
            print(
                f"[MONITOR COMPLETE] completed={completed_cnt}/{len(workers)} failed={failed_cnt} "
                f"wall={time.perf_counter() - t0:.1f}s gpu_quota_before={gpu_before}h gpu_quota_after={gpu_after}h",
                flush=True,
            )
            return 0 if failed_cnt == 0 else 1

        print(
            f"[TICK t={time.perf_counter() - t0:6.1f}s utc={time.strftime('%H:%M:%SZ', time.gmtime())}] "
            f"completed={completed_cnt} active={active_cnt} failed={failed_cnt}",
            flush=True,
        )
        time.sleep(POLL_INTERVAL_SEC)

    print(f"[MONITOR TIMEOUT] exceeded {MAX_WAIT_SEC}s", flush=True)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
