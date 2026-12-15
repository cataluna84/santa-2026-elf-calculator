#!/usr/bin/env python3
"""Hands-off monitor for 5 concurrent private Kaggle CPU Triwalk v6 SM510 shards (polls every 60s)."""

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

MANIFEST_PATH = WORKSPACE_ROOT / "runs/kaggle_triwalk_v6_sm510/batch_manifest.json"
POLL_INTERVAL_SEC = 60
MAX_WAIT_SEC = 10800  # 3h safety cap (expected ~30 min)
MAX_RETRIES = 2


def validate_pulled_shard(s_dir: Path, shard_idx: int, expected_ids: list[str]) -> tuple[bool, str]:
    candidates = [s_dir / f"shard_{shard_idx:02d}_tw6.csv", s_dir / "shard_tw6.csv"]
    csv_path = next((p for p in candidates if p.is_file()), None)
    if csv_path is None:
        return False, f"missing shard_{shard_idx:02d}_tw6.csv / shard_tw6.csv"
    seen = []
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        r = csv.reader(f)
        hdr = next(r, None)
        if hdr != ["id", "program"]:
            return False, f"bad header {hdr}"
        for row in r:
            if len(row) >= 2 and row[0].strip():
                seen.append(row[0].strip())
    if len(seen) != len(expected_ids) or set(seen) != set(expected_ids):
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
    out_root = Path(manifest["output_dir"])
    workers = manifest["workers"]

    t0 = time.perf_counter()
    last_states: dict[int, str] = {}

    print(
        f"[MONITOR START] batch={manifest['batch_id']} shards={len(workers)} "
        f"poll={POLL_INTERVAL_SEC}s utc={time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}",
        flush=True,
    )

    while time.perf_counter() - t0 < MAX_WAIT_SEC:
        completed = 0
        failed = 0
        active = 0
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
                        active += 1
                        tick_parts.append(f"s{si}:WAIT_PUSH")
                        continue
                    smeta = verify_kernel_private_on_server(ref)
                    w["pushed"] = True
                    w["version_number"] = getattr(resp, "versionNumber", None) or getattr(resp, "version_number", None) or smeta.get("current_version_number")
                    w["server_metadata"] = smeta
                    w["pushed_at_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
                    last_states.pop(si, None)
                    save_manifest(manifest)
                    print(f"[RETRY PUSHED s{si:02d}] {ref} v{w['version_number']} private={smeta['is_private']}", flush=True)
                except Exception as exc:
                    print(f"[RETRY PUSH EXC s{si:02d}] {exc}", flush=True)
                active += 1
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
                active += 1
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
                ok, reason = validate_pulled_shard(s_dir, si, w["puzzle_ids"])
                stats_f = s_dir / f"shard_{si:02d}_stats.json"
                stats = json.loads(stats_f.read_text(encoding="utf-8")) if stats_f.is_file() else {}
                if p.returncode == 0 and ok:
                    w["completed"] = True
                    w["pulled_at_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
                    w["stats_summary"] = {
                        k: stats.get(k)
                        for k in (
                            "init_total_ops", "best_total_ops", "delta_ops",
                            "improved_puzzles", "fallback_puzzles", "elapsed_sec",
                            "build_sec", "triwalk_rc", "triwalk_timed_out",
                        )
                    }
                    completed += 1
                    tws = stats.get("triwalk_summary") or {}
                    print(
                        f"[PULLED OK s{si:02d}] init={stats.get('init_total_ops')} -> best={stats.get('best_total_ops')} "
                        f"(delta={stats.get('delta_ops')}) imp={stats.get('improved_puzzles')} "
                        f"mitm3={tws.get('mitm3_improves')}/{tws.get('mitm3_tries')} "
                        f"illl={tws.get('illl_improves')}/{tws.get('illl_tries')} "
                        f"mtrr={tws.get('mtrr_improves')}/{tws.get('mtrr_tries')} "
                        f"mps={tws.get('moves_per_sec_per_thread')} elapsed={stats.get('elapsed_sec')}s",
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
                        active += 1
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
                    active += 1
                    print(f"[ERROR -> RETRY s{si:02d}] status={st_str} attempt={w['retries']}", flush=True)
                    tick_parts.append(f"s{si}:RETRY")
                else:
                    w["failed"] = True
                    failed += 1
                    print(f"[PERMANENT FAIL s{si:02d}] status={st_str} fail={fail_msg}", flush=True)
                    tick_parts.append(f"s{si}:FAIL")
                save_manifest(manifest)
            else:
                active += 1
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
