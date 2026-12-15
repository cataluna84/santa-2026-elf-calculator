#!/usr/bin/env python3
"""Rolling 5-slot private Kaggle CPU batch scheduler & puller for Triwalk v5 (10 shards, 60s/p, seeds 5027..5036)."""

from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from kaggle_ops.common import (
    DEFAULT_OUTPUTS_DIR,
    get_kaggle_bin,
    run_cli,
    verify_kernel_private_on_server,
)

csv.field_size_limit(16 * 1024 * 1024)

BATCH_ID = "triwalk_v5_60s_scored"
MANIFEST_PATH = DEFAULT_OUTPUTS_DIR / BATCH_ID / "batch_manifest.json"
MAX_ACTIVE_CPU = 5
POLL_INTERVAL_SEC = 120  # Calm 2-minute polling cadence
MAX_WAIT_SEC = 10800     # 180 min safety cap
MAX_RETRIES = 2


def validate_pulled_shard(w_dir: Path, shard_idx: int, expected_ids: list[str]) -> tuple[bool, str]:
    csv_path = w_dir / f"shard_{shard_idx:02d}.csv"
    if not csv_path.is_file():
        return False, f"missing {csv_path.name}"
    seen = []
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        r = csv.reader(f)
        hdr = next(r, None)
        if hdr != ["id", "program"]:
            return False, f"bad header {hdr}"
        for row in r:
            if len(row) >= 2:
                seen.append(row[0].strip())
    if set(seen) != set(expected_ids) or len(seen) != len(expected_ids):
        return False, f"id mismatch: got {len(seen)} rows vs expected {len(expected_ids)}"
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
    batch_out_dir = Path(manifest["output_dir"])
    workers = manifest["workers"]

    t0 = time.perf_counter()
    last_states: dict[int, str] = {}

    print(
        f"[MONITOR START] batch={BATCH_ID} shards={len(workers)} max_active={MAX_ACTIVE_CPU} "
        f"poll={POLL_INTERVAL_SEC}s utc={time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}",
        flush=True,
    )

    while time.perf_counter() - t0 < MAX_WAIT_SEC:
        active_count = 0
        completed_count = 0
        failed_count = 0

        # 1. Poll all currently pushed non-terminal workers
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
                print(f"[t={elapsed:6.1f}s] shard_{si:02d} ({qref}): {st_str} {fail_msg}", flush=True)
                last_states[si] = st_str
                w["last_status"] = st_str
                save_manifest(manifest)

            up = st_str.upper()
            if "COMPLETE" in up:
                w_dir = batch_out_dir / f"worker_{si:02d}"
                w_dir.mkdir(parents=True, exist_ok=True)
                p = run_cli([kaggle_bin, "kernels", "output", qref, "-p", str(w_dir), "-o"], timeout=300)
                ok, reason = validate_pulled_shard(w_dir, si, w["puzzle_ids"])
                stats_file = w_dir / f"shard_{si:02d}_stats.json"
                stats = json.loads(stats_file.read_text(encoding="utf-8")) if stats_file.is_file() else {}
                if p.returncode == 0 and ok:
                    w["completed"] = True
                    w["pulled_at_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
                    w["stats_summary"] = {
                        k: stats.get(k)
                        for k in (
                            "init_total_ops",
                            "best_total_ops",
                            "delta_ops",
                            "improved_puzzles",
                            "fallback_puzzles",
                            "elapsed_sec",
                            "triwalk_rc",
                            "triwalk_timed_out",
                        )
                    }
                    completed_count += 1
                    tws = stats.get("triwalk_summary") or {}
                    print(
                        f"[PULLED OK s{si:02d}] init={stats.get('init_total_ops')} -> best={stats.get('best_total_ops')} "
                        f"(delta={stats.get('delta_ops')}) imp={stats.get('improved_puzzles')} "
                        f"pk48={tws.get('peak_48_count')} hins={tws.get('hub_insert_improves')}/{tws.get('hub_insert_tries')} "
                        f"mem={tws.get('memetic_improves')}(won={tws.get('memetic_won')},off={tws.get('memetic_offspring')}) "
                        f"pk48d={tws.get('peak48_decomp_accepts')} "
                        f"bbrr={tws.get('backbone_rrk_improves')}/{tws.get('backbone_rrk_tries')} "
                        f"elapsed={stats.get('elapsed_sec')}s",
                        flush=True,
                    )
                else:
                    print(f"[PULL/VALIDATE FAIL s{si:02d}] rc={p.returncode} reason={reason}", flush=True)
                    retries = int(w.get("retries", 0))
                    if retries < MAX_RETRIES:
                        w["retries"] = retries + 1
                        w["pushed"] = False
                        w["push_error"] = f"retry_after_pull_fail:{reason}"
                        print(f"[RETRY QUEUED s{si:02d}] attempt={w['retries']}", flush=True)
                    else:
                        w["failed"] = True
                        failed_count += 1
                save_manifest(manifest)
            elif "ERROR" in up or "CANCEL" in up:
                w_dir = batch_out_dir / f"worker_{si:02d}"
                w_dir.mkdir(parents=True, exist_ok=True)
                run_cli([kaggle_bin, "kernels", "output", qref, "-p", str(w_dir), "-o"], timeout=180)
                retries = int(w.get("retries", 0))
                if retries < MAX_RETRIES:
                    w["retries"] = retries + 1
                    w["pushed"] = False
                    w["push_error"] = f"retry_after_{st_str}:{fail_msg}"
                    print(f"[ERROR -> RETRY QUEUED s{si:02d}] status={st_str} attempt={w['retries']}", flush=True)
                else:
                    w["failed"] = True
                    failed_count += 1
                    print(f"[PERMANENT FAIL s{si:02d}] status={st_str} fail={fail_msg}", flush=True)
                save_manifest(manifest)
            else:
                active_count += 1

        # 2. If slots are open (< MAX_ACTIVE_CPU), push next deferred/retry shards
        for w in workers:
            if active_count >= MAX_ACTIVE_CPU:
                break
            if w.get("completed") or w.get("failed") or w.get("pushed"):
                continue

            si = int(w["shard_index"])
            ref = w["kernel_ref"]
            t_push = time.perf_counter()
            try:
                resp = api.kernels_push(str(w["worker_dir"]), timeout=None, acc=None, no_run=False)
            except Exception as exc:
                print(f"[PUSH EXC s{si:02d}] {exc}", flush=True)
                break

            if resp is None or getattr(resp, "error", None):
                err = getattr(resp, "error", "unknown")
                w["push_error"] = err
                print(f"[PUSH WAIT s{si:02d}] {err}", flush=True)
                if "Maximum batch" in str(err):
                    break
                continue

            server_meta = verify_kernel_private_on_server(ref)
            w["pushed"] = True
            w["push_error"] = None
            w["version_number"] = getattr(resp, "versionNumber", None) or server_meta["current_version_number"]
            w["server_metadata"] = server_meta
            w["pushed_at_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            last_states.pop(si, None)
            active_count += 1
            save_manifest(manifest)
            print(
                f"[PUSHED s{si:02d}] v{w['version_number']} private={server_meta['is_private']} "
                f"({time.perf_counter() - t_push:.2f}s) active={active_count}/{MAX_ACTIVE_CPU}",
                flush=True,
            )

        # 3. Check termination
        if completed_count + failed_count == len(workers):
            total_wall = round(time.perf_counter() - t0, 1)
            print(
                f"[MONITOR COMPLETE] completed={completed_count}/{len(workers)} "
                f"failed={failed_count} wall_sec={total_wall}",
                flush=True,
            )
            return 0 if failed_count == 0 else 1

        deferred_cnt = sum(
            1 for w in workers if not w.get("pushed") and not w.get("completed") and not w.get("failed")
        )
        print(
            f"[TICK t={time.perf_counter() - t0:6.1f}s utc={time.strftime('%H:%M:%SZ', time.gmtime())}] "
            f"completed={completed_count} active={active_count} deferred={deferred_cnt} failed={failed_count}",
            flush=True,
        )
        time.sleep(POLL_INTERVAL_SEC)

    print(f"[MONITOR TIMEOUT] exceeded {MAX_WAIT_SEC}s", flush=True)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
