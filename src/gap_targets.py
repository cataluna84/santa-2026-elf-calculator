"""Rank puzzles by the gap between our programs and published per-puzzle lengths.

A published length shorter than ours is a proof that a shorter program exists,
so those puzzles are the highest-value targets for search engines (relwalk,
triwalk, pebble_sched).  Reads only lengths, never foreign programs.

Usage:
    python -m src.gap_targets --submission runs/base.csv \
        --lengths a/lengths.csv b/lengths.csv [--json gap.json] [--ids-only]
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

csv.field_size_limit(1 << 26)


def submission_lengths(path: str | Path) -> dict[str, int]:
    with open(path, encoding="utf-8-sig", newline="") as fh:
        return {r["id"]: len(json.loads(r["program"])) for r in csv.DictReader(fh)}


def published_lengths(path: str | Path) -> dict[str, int]:
    with open(path, encoding="utf-8-sig", newline="") as fh:
        rd = csv.DictReader(fh)
        col = next(c for c in rd.fieldnames or [] if c in ("length", "len", "n_ops"))
        return {r["id"]: int(r[col]) for r in rd if r.get(col, "").strip()}


def gap_targets(ours: dict[str, int], published: list[dict[str, int]]) -> list[dict]:
    """Return [{id, ours, best, gap}] sorted by gap desc then id."""
    rows = []
    for pid, mine in ours.items():
        best = min((p[pid] for p in published if pid in p), default=mine)
        if best < mine:
            rows.append({"id": pid, "ours": mine, "best": best, "gap": mine - best})
    rows.sort(key=lambda r: (-r["gap"], r["id"]))
    return rows


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--submission", required=True)
    ap.add_argument("--lengths", nargs="+", required=True)
    ap.add_argument("--json")
    ap.add_argument("--ids-only", action="store_true", help="print comma-separated ids for --ids")
    a = ap.parse_args(argv)
    rows = gap_targets(submission_lengths(a.submission), [published_lengths(p) for p in a.lengths])
    if a.json:
        Path(a.json).write_text(json.dumps(rows, indent=1))
    if a.ids_only and not rows:
        print("no puzzle has a shorter published length", file=sys.stderr)
        return 1
    if a.ids_only:
        print(",".join(r["id"] for r in rows))
    else:
        print(f"{len(rows)} puzzles, total gap {sum(r['gap'] for r in rows)}", file=sys.stderr)
        for r in rows:
            print(f"{r['id']}\t{r['ours']}\t{r['best']}\t{r['gap']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
