#!/usr/bin/env python3
"""Merge all 10 pulled Kaggle shard CSVs into runs/triwalk/kaggle_v1_30s_scored.csv."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from kaggle_ops.common import DEFAULT_OUTPUTS_DIR, WORKSPACE_ROOT, load_puzzle_ids

csv.field_size_limit(10 * 1024 * 1024)

BATCH_ID = "triwalk_v1_30s_scored"
MANIFEST_PATH = DEFAULT_OUTPUTS_DIR / BATCH_ID / "batch_manifest.json"
WARMSTART_CSV = WORKSPACE_ROOT / "kaggle_ops/staging/triwalk_v1_snapshot/warmstart/cleanroom_wave2_current.csv"
OUT_CSV = WORKSPACE_ROOT / "runs/triwalk/kaggle_v1_30s_scored.csv"


def load_csv_map(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    with path.open("r", encoding="utf-8", newline="") as f:
        r = csv.reader(f)
        hdr = next(r, None)
        if hdr != ["id", "program"]:
            raise ValueError(f"Unexpected header in {path}: {hdr}")
        for row in r:
            if len(row) >= 2 and row[0].strip():
                out[row[0].strip()] = row[1].strip()
    return out


def prog_len(s: str) -> int:
    arr = json.loads(s)
    if not isinstance(arr, list):
        raise ValueError("program is not a JSON list")
    return len(arr)


def main() -> int:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    batch_out_dir = Path(manifest["output_dir"])
    warm_map = load_csv_map(WARMSTART_CSV)
    scored_ids = load_puzzle_ids("scored")
    assert len(scored_ids) == 1000

    shard_rows: dict[str, str] = {}
    shard_summaries = []
    for w in manifest["workers"]:
        si = int(w["shard_index"])
        w_dir = batch_out_dir / f"worker_{si:02d}"
        scsv = w_dir / f"shard_{si:02d}.csv"
        if not scsv.is_file():
            raise FileNotFoundError(f"Missing pulled shard CSV: {scsv}")
        smap = load_csv_map(scsv)
        if set(smap.keys()) != set(w["puzzle_ids"]):
            raise ValueError(f"Shard {si:02d} IDs mismatch ({len(smap)} vs {len(w['puzzle_ids'])})")
        for pid, prog in smap.items():
            if pid in shard_rows:
                raise ValueError(f"Duplicate puzzle ID across shards: {pid}")
            shard_rows[pid] = prog
        stats_p = w_dir / f"shard_{si:02d}_stats.json"
        if stats_p.is_file():
            st = json.loads(stats_p.read_text(encoding="utf-8"))
            shard_summaries.append({
                "shard": si,
                "init": st.get("init_total_ops"),
                "best": st.get("best_total_ops"),
                "delta": st.get("delta_ops"),
                "improved": st.get("improved_puzzles"),
                "fallback": st.get("fallback_puzzles"),
                "elapsed_sec": st.get("elapsed_sec"),
                "triwalk_rc": st.get("triwalk_rc"),
            })

    assert set(shard_rows.keys()) == set(scored_ids), f"Merged count={len(shard_rows)}"

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    init_total = 0
    merged_total = 0
    improved = 0
    tied = 0
    regressed_blocked = 0

    with OUT_CSV.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "program"])
        for pid in scored_ids:
            w_prog = warm_map[pid]
            c_prog = shard_rows[pid]
            w_len = prog_len(w_prog)
            c_len = prog_len(c_prog)
            init_total += w_len
            if c_len < w_len:
                chosen = c_prog
                merged_total += c_len
                improved += 1
            elif c_len == w_len:
                chosen = c_prog
                merged_total += c_len
                tied += 1
            else:
                chosen = w_prog
                merged_total += w_len
                regressed_blocked += 1
            w.writerow([pid, chosen])

    summary = {
        "out_csv": str(OUT_CSV),
        "puzzles": len(scored_ids),
        "init_total_ops": init_total,
        "merged_total_ops": merged_total,
        "delta_ops": merged_total - init_total,
        "improved_puzzles": improved,
        "tied_puzzles": tied,
        "regressed_blocked": regressed_blocked,
        "shards": shard_summaries,
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
