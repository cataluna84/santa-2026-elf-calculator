#!/usr/bin/env python3
"""Hands-off monitor for TASK-85 (5 private Kaggle 4-core CPU shards for Triwalk v9
on 283 unseen shared+multiplicative + 17 top TASK-83-improved multiplicative puzzles)."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

WORKSPACE_ROOT = Path("/home/cataluna84/Documents/Workspace/santa_2026_kaggle")
sys.path.insert(0, str(WORKSPACE_ROOT))

import kaggle
from kaggle_ops.common import get_quota_summary

RUN_DIR = WORKSPACE_ROOT / "runs/kaggle_v9_sm_rem300"
MANIFEST_PATH = RUN_DIR / "batch_manifest.json"


def is_terminal(status_str: str) -> bool:
    u = status_str.upper()
    return any(tok in u for tok in ("COMPLETE", "ERROR", "CANCEL"))


def main() -> int:
    t0 = time.time()
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    shards = [
        (f"{int(w['shard_index']):02d}", w["kernel_ref"], Path(w["pulled_dir"]))
        for w in manifest["workers"]
    ]
    shard_state: dict[str, dict] = {
        sid: {"ref": ref, "status": None, "failure": None, "done": False, "downloaded": []}
        for sid, ref, _ in shards
    }
    max_wait_sec = 4 * 3600  # 4h hard cap (expected ~55-58m)

    print(
        f"[MONITOR START] batch={manifest['batch_id']} shards={len(shards)} "
        f"utc={time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}",
        flush=True,
    )

    while time.time() - t0 < max_wait_sec:
        elapsed = round(time.time() - t0, 1)
        all_done = True
        for sid, ref, out_dir in shards:
            st_rec = shard_state[sid]
            if st_rec["done"]:
                continue
            try:
                st = kaggle.api.kernels_status(ref)
                s_str = str(getattr(st, "status", st))
                fmsg = getattr(st, "failure_message", None) or getattr(st, "failureMessage", None)
            except Exception as e:
                s_str = f"POLL_ERR: {e}"
                fmsg = None
            if s_str != st_rec["status"]:
                print(f"[{elapsed:7.1f}s] shard_{sid} status={s_str} failure={fmsg}", flush=True)
                st_rec["status"] = s_str
                st_rec["failure"] = fmsg
            if is_terminal(s_str):
                st_rec["done"] = True
                st_rec["finished_at_sec"] = elapsed
                out_dir.mkdir(parents=True, exist_ok=True)
                try:
                    files, _ = kaggle.api.kernels_output(ref, path=str(out_dir), force=True, quiet=True)
                    st_rec["downloaded"] = list(files or [])
                    st_f = out_dir / f"shard_{sid}_stats.json"
                    extra = ""
                    if st_f.is_file():
                        ss = json.loads(st_f.read_text(encoding="utf-8"))
                        extra = (
                            f" init={ss.get('init_total_ops')} best={ss.get('best_total_ops')} "
                            f"delta={ss.get('delta_ops')} imp={ss.get('improved_puzzles')} "
                            f"lower_pk={ss.get('lower_peak_ties')} "
                            f"elapsed={ss.get('total_elapsed_sec')}s"
                        )
                    print(
                        f"[{elapsed:7.1f}s] shard_{sid} downloaded {len(st_rec['downloaded'])} files{extra}",
                        flush=True,
                    )
                except Exception as e:
                    st_rec["download_error"] = str(e)
                    print(f"[{elapsed:7.1f}s] shard_{sid} download_error={e}", flush=True)
            else:
                all_done = False

        if all_done:
            break
        time.sleep(60)

    quota_after = get_quota_summary()
    summary = {
        "elapsed_sec": round(time.time() - t0, 1),
        "shards": shard_state,
        "quota_after": quota_after,
    }
    (RUN_DIR / "monitor_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("=== MONITOR SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    all_complete = all(
        "COMPLETE" in str(v.get("status", "")).upper() and not v.get("download_error")
        for v in shard_state.values()
    )
    return 0 if all_complete else 1


if __name__ == "__main__":
    raise SystemExit(main())
