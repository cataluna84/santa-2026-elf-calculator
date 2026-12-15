#!/usr/bin/env python3
"""Hands-off monitor for 4 concurrent private Kaggle CPU Triwalk v6 + CP-SAT ind+mix 397 shards (polls every 60s)."""

from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

WORKSPACE_ROOT = Path("/home/cataluna84/Documents/Workspace/santa_2026_kaggle")
sys.path.insert(0, str(WORKSPACE_ROOT))

from kaggle_ops.common import get_kaggle_bin, run_cli, verify_kernel_private_on_server

csv.field_size_limit(16 * 1024 * 1024)

MANIFEST_PATH = WORKSPACE_ROOT / "runs/kaggle_tw6_cpsat_indmix397/batch_manifest.json"
POLL_INTERVAL_SEC = 60
MAX_WAIT_SEC = 18000  # 5h safety cap (expected ~55-75 min)
MAX_RETRIES = 2


def validate_csv_ids(csv_path: Path, expected_ids: list[str]) -> tuple[bool, str]:
    if not csv_path.is_file():
        return False, f"missing {csv_path.name}"
    seen = []
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        r = csv.reader(f)
        hdr = next(r, None)
        if hdr != ["id", "program"]:
            return False, f"{csv_path.name} bad header {hdr}"
        for row in r:
            if len(row) >= 2 and row[0].strip():
                seen.append(row[0].strip())
    if len(seen) != len(expected_ids) or set(seen) != set(expected_ids):
        return False, f"{csv_path.name} id mismatch: got {len(seen)} vs {len(expected_ids)}"
    return True, "ok"


def validate_pulled_shard(s_dir: Path, expected_ids: list[str]) -> tuple[bool, str]:
    for fname in ("shard_tw6_s1.csv", "shard_cpsat.csv", "shard_tw6_s3.csv"):
        ok, reason = validate_csv_ids(s_dir / fname, expected_ids)
        if not ok:
            return False, reason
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
    out_root = Path(manifest["output_dir"])
    workers = manifest["workers"]

    t0 = time.perf_counter()
    last_states: dict[int, str] = {}

    print(
        f"[MONITOR START] batch={manifest['batch_id']} shards={len(workers)} "
        f"total_puzzles={manifest['total_puzzles']} poll={POLL_INTERVAL_SEC}s "
        f"utc={time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}",
        flush=True,
    )

    while time.perf_counter() - t0 < MAX_WAIT_SEC:
        completed = 0
        failed = 0
        tick_parts = []

        for w in workers:
            si = int(w["shard_index"])
            if w.get("completed"):
                completed += 1
                tick_parts.append(f"s{si}:DONE")
                continue
            if w.get("failed"):
                failed += 1
                tick_parts.append(f"s{si}:FAIL")
                continue

            ref = w["kernel_ref"]
            if not w.get("pushed"):
                try:
                    resp = api.kernels_push(str(w["worker_dir"]), timeout=None, acc=None, no_run=False)
                    err = getattr(resp, "error", None) if resp is not None else "null response"
                    if err:
                        print(f"[RETRY PUSH ERR s{si:02d}] {err}", flush=True)
                        tick_parts.append(f"s{si}:WAIT_PUSH")
                        continue
                    smeta = verify_kernel_private_on_server(ref)
                    if not smeta.get("is_private") or smeta.get("enable_gpu"):
                        raise RuntimeError(f"Privacy/GPU invariant violated on {ref}: {smeta}")
                    w["pushed"] = True
                    w["version_number"] = (
                        getattr(resp, "versionNumber", None)
                        or getattr(resp, "version_number", None)
                        or smeta.get("current_version_number")
                    )
                    w["server_metadata"] = smeta
                    w["pushed_at_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
                    last_states.pop(si, None)
                    save_manifest(manifest)
                    print(
                        f"[RETRY PUSHED s{si:02d}] {ref} v{w['version_number']} private={smeta['is_private']}",
                        flush=True,
                    )
                except Exception as exc:
                    print(f"[RETRY PUSH EXC s{si:02d}] {exc}", flush=True)
                tick_parts.append(f"s{si}:PUSHED")
                continue

            ver = w.get("version_number")
            qref = f"{ref}/{ver}" if ver else ref
            try:
                st = api.kernels_status(qref)
                st_str = str(getattr(st, "status", st))
                fail_msg = getattr(st, "failure_message", None) or getattr(st, "failureMessage", None) or ""
            except Exception as exc:
                print(f"[POLL WARN s{si:02d}] {exc}", flush=True)
                tick_parts.append(f"s{si}:POLL_ERR")
                continue

            if last_states.get(si) != st_str:
                print(f"[t={time.perf_counter()-t0:6.1f}s] shard_{si:02d} ({qref}): {st_str} {fail_msg}", flush=True)
                last_states[si] = st_str
                w["last_status"] = st_str
                save_manifest(manifest)

            up = st_str.upper()
            if "COMPLETE" in up:
                s_dir = out_root / f"shard_{si:02d}"
                s_dir.mkdir(parents=True, exist_ok=True)
                p = run_cli([kaggle_bin, "kernels", "output", qref, "-p", str(s_dir), "-o"], timeout=300)
                ok, reason = validate_pulled_shard(s_dir, w["puzzle_ids"])
                stats_f = s_dir / f"shard_{si:02d}_stats.json"
                stats = json.loads(stats_f.read_text(encoding="utf-8")) if stats_f.is_file() else {}
                if p.returncode == 0 and ok:
                    w["completed"] = True
                    w["pulled_at_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
                    w["stats_summary"] = {
                        k: stats.get(k)
                        for k in (
                            "init_total_ops", "init_pk48",
                            "s1_total_ops", "s1_delta_ops", "s1_improved_puzzles", "s1_pk48",
                            "cpsat_total_ops", "cpsat_delta_vs_s1", "cpsat_improved_vs_s1",
                            "cpsat_lower_peak_vs_s1", "cpsat_eq_distinct_vs_s1", "cpsat_pk48",
                            "s3_target_count", "s3_total_ops", "s3_delta_vs_cpsat",
                            "s3_improved_vs_cpsat", "s3_pk48",
                            "total_delta_ops", "total_improved_vs_init", "pk48_delta", "total_elapsed_sec",
                        )
                    }
                    completed += 1
                    print(
                        f"[PULLED OK s{si:02d}] init={stats.get('init_total_ops')} "
                        f"-> s1={stats.get('s1_total_ops')} ({stats.get('s1_delta_ops'):+d}) "
                        f"-> cpsat={stats.get('cpsat_total_ops')} ({stats.get('cpsat_delta_vs_s1'):+d}, eqd={stats.get('cpsat_eq_distinct_vs_s1')}) "
                        f"-> s3={stats.get('s3_total_ops')} ({stats.get('s3_delta_vs_cpsat'):+d}) "
                        f"| tot={stats.get('total_delta_ops'):+d} imp={stats.get('total_improved_vs_init')} "
                        f"pk48 {stats.get('init_pk48')}->{stats.get('s3_pk48')} t={stats.get('total_elapsed_sec')}s",
                        flush=True,
                    )
                    tick_parts.append(f"s{si}:DONE")
                else:
                    print(f"[PULL/VALIDATE FAIL s{si:02d}] rc={p.returncode} reason={reason}", flush=True)
                    retries = int(w.get("retries", 0))
                    if retries < MAX_RETRIES:
                        w["retries"] = retries + 1
                        w["pushed"] = False
                        w["push_error"] = f"retry_pull:{reason}"
                        tick_parts.append(f"s{si}:RETRY")
                    else:
                        w["failed"] = True
                        failed += 1
                        tick_parts.append(f"s{si}:FAIL")
                save_manifest(manifest)
            elif "ERROR" in up or "CANCEL" in up:
                s_dir = out_root / f"shard_{si:02d}"
                s_dir.mkdir(parents=True, exist_ok=True)
                run_cli([kaggle_bin, "kernels", "output", qref, "-p", str(s_dir), "-o"], timeout=180)
                retries = int(w.get("retries", 0))
                if retries < MAX_RETRIES:
                    w["retries"] = retries + 1
                    w["pushed"] = False
                    w["push_error"] = f"retry_status:{st_str}:{fail_msg}"
                    print(f"[ERROR -> RETRY s{si:02d}] status={st_str} attempt={w['retries']} msg={fail_msg}", flush=True)
                    tick_parts.append(f"s{si}:RETRY")
                else:
                    w["failed"] = True
                    failed += 1
                    print(f"[PERMANENT FAIL s{si:02d}] status={st_str} fail={fail_msg}", flush=True)
                    tick_parts.append(f"s{si}:FAIL")
                save_manifest(manifest)
            else:
                short_st = st_str.split(".")[-1]
                tick_parts.append(f"s{si}:{short_st}")

        print(
            f"[TICK +{time.perf_counter()-t0:6.0f}s utc={time.strftime('%H:%M:%SZ', time.gmtime())}] "
            + " | ".join(tick_parts),
            flush=True,
        )
        if completed + failed == len(workers):
            print(
                f"[MONITOR COMPLETE] completed={completed}/{len(workers)} failed={failed} "
                f"wall_sec={time.perf_counter()-t0:.1f}",
                flush=True,
            )
            return 0 if failed == 0 else 1

        time.sleep(POLL_INTERVAL_SEC)

    print(f"[MONITOR TIMEOUT] exceeded {MAX_WAIT_SEC}s", flush=True)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
