#!/usr/bin/env python3
"""Lightweight 60-second polling monitor & output puller for TASK-86
(2 concurrent private Kaggle 2x Tesla T4 shards: BM v5-Lean + Triwalk v9 on 129 unseen 46-60b ind+mix)."""

from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from kaggle_ops.common import WORKSPACE_ROOT, get_kaggle_bin, run_cli

csv.field_size_limit(16 * 1024 * 1024)

RUN_DIR = WORKSPACE_ROOT / "runs/kaggle_bm5_lean_56_60b"
MANIFEST_PATH = RUN_DIR / "batch_manifest.json"
POLL_INTERVAL_SEC = 60
MAX_WAIT_SEC = 7200


def save_manifest(manifest: dict) -> None:
    tmp = MANIFEST_PATH.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    tmp.replace(MANIFEST_PATH)


def validate_shard_outputs(pulled_dir: Path, shard_idx: int, expected_ids: list[str]) -> tuple[bool, str]:
    required_csvs = (
        f"shard_{shard_idx}_bm5_lean.csv",
        f"shard_{shard_idx}_tw9.csv",
        f"shard_{shard_idx}_best.csv",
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
            return False, f"{name}: id mismatch got {len(seen)} vs expected {len(expected_ids)}"
    return True, f"ok {counts}"


def main() -> int:
    import kaggle

    api = kaggle.api
    kaggle_bin = get_kaggle_bin()
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    workers = manifest["workers"]

    t0 = time.perf_counter()
    last_states = {}
    print(
        f"[MONITOR START] shards={len(workers)} poll={POLL_INTERVAL_SEC}s cap={MAX_WAIT_SEC}s "
        f"utc={time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}",
        flush=True,
    )

    while time.perf_counter() - t0 < MAX_WAIT_SEC:
        for w in workers:
            if w.get("completed") or w.get("failed"):
                continue
            s_idx = w["shard_index"]
            ref = w["kernel_ref"]
            ver = w.get("version_number")
            qref = f"{ref}/{ver}" if ver else ref
            try:
                st = api.kernels_status(qref)
                st_str = str(st.status)
                fail_msg = st.failure_message or ""
            except Exception as exc:
                print(f"[POLL WARN shard {s_idx}] {exc}", flush=True)
                continue

            elapsed = round(time.perf_counter() - t0, 1)
            if last_states.get(s_idx) != st_str:
                print(
                    f"[t={elapsed:7.1f}s utc={time.strftime('%H:%M:%SZ', time.gmtime())}] "
                    f"shard {s_idx} ({qref}): {st_str} {fail_msg}",
                    flush=True,
                )
                last_states[s_idx] = st_str
                w["last_status"] = st_str
                save_manifest(manifest)

            up = st_str.upper()
            if "COMPLETE" in up:
                pulled_dir = RUN_DIR / "pulled" / f"shard_{s_idx:02d}"
                pulled_dir.mkdir(parents=True, exist_ok=True)
                p = run_cli([kaggle_bin, "kernels", "output", qref, "-p", str(pulled_dir), "-o"], timeout=300)
                ok, reason = validate_shard_outputs(pulled_dir, s_idx, w["puzzle_ids"])
                stats_file = pulled_dir / f"shard_{s_idx}_stats.json"
                stats = json.loads(stats_file.read_text(encoding="utf-8")) if stats_file.is_file() else {}
                if p.returncode == 0 and ok:
                    w["completed"] = True
                    w["pulled_dir"] = str(pulled_dir)
                    w["pulled_at_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
                    w["stats_summary"] = {
                        "status": stats.get("status"),
                        "total_elapsed_sec": stats.get("total_elapsed_sec"),
                        "gpu_wall_sec": stats.get("gpu_wall_sec"),
                        "tw9_wall_sec": stats.get("tw9_wall_sec"),
                        "stage_ops": stats.get("stage_ops"),
                        "bm5_lean_warnings": (stats.get("build_info") or {}).get("bilinear_mitm_v5", {}).get("warning_count"),
                        "tw9_warnings": (stats.get("build_info") or {}).get("triwalk_v9", {}).get("warning_count"),
                        "unit_test_rc": (stats.get("unit_test") or {}).get("rc"),
                        "all_rcs": stats.get("all_rcs"),
                    }
                    save_manifest(manifest)
                    comb = (stats.get("stage_ops") or {}).get("combined_monotone") or {}
                    print(
                        f"[PULLED OK shard {s_idx}] {reason} "
                        f"init={comb.get('init_total_ops')} best={comb.get('best_total_ops')} "
                        f"delta={comb.get('delta_ops')} wins={comb.get('improved_puzzles')} "
                        f"gpu_wall={stats.get('gpu_wall_sec')}s tw9_wall={stats.get('tw9_wall_sec')}s "
                        f"total={stats.get('total_elapsed_sec')}s rcs={stats.get('all_rcs')}",
                        flush=True,
                    )
                else:
                    w["failed"] = True
                    w["failure_reason"] = f"pull_or_validate_fail:rc={p.returncode}:{reason}"
                    save_manifest(manifest)
                    print(f"[PULL/VALIDATE FAIL shard {s_idx}] rc={p.returncode} reason={reason}", flush=True)
            elif "ERROR" in up or "CANCEL" in up:
                pulled_dir = RUN_DIR / "pulled" / f"shard_{s_idx:02d}"
                pulled_dir.mkdir(parents=True, exist_ok=True)
                run_cli([kaggle_bin, "kernels", "output", qref, "-p", str(pulled_dir), "-o"], timeout=180)
                w["failed"] = True
                w["failure_reason"] = f"{st_str}:{fail_msg}"
                save_manifest(manifest)
                print(f"[FAIL shard {s_idx}] status={st_str} fail={fail_msg}", flush=True)

        if all(w.get("completed") or w.get("failed") for w in workers):
            ok_cnt = sum(1 for w in workers if w.get("completed"))
            print(f"[MONITOR DONE] completed={ok_cnt}/{len(workers)}", flush=True)
            return 0 if ok_cnt == len(workers) else 1

        time.sleep(POLL_INTERVAL_SEC)

    print(f"[MONITOR TIMEOUT] exceeded {MAX_WAIT_SEC}s", flush=True)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
