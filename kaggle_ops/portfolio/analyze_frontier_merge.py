#!/usr/bin/env python3
"""Wave 47 analysis: known-slack vs published lengths, per-stratum totals,
lineage enrichment from georgymamarin's public frontier tracker."""
from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "runs/wave47_public_frontier_merge"

def prog_len(text: str) -> int:
    return len(json.loads(text))

def main() -> None:
    if not __debug__:
        raise ValueError("Requires assertions")
    # merged head lengths
    merged: dict[str, int] = {}
    with open(ROOT / "submissions/frontier_merged_head_20261226.csv", newline="") as f:
        for row in csv.DictReader(f):
            merged[row["id"]] = prog_len(row["program"])
    old: dict[str, int] = {}
    with open(ROOT / "submissions/cleanroom_wave8_current.csv", newline="") as f:
        for row in csv.DictReader(f):
            old[row["id"]] = prog_len(row["program"])
    assert sum(merged.values()) == 123757 and sum(old.values()) == 135665

    # --- five public length datasets ---
    pub_best: dict[str, int] = {}
    pub_by_source: dict[str, dict[str, int]] = {}
    for folder in sorted((ROOT / "runs/ref_public/_lengths").iterdir()):
        src = folder.name
        for f in folder.glob("*.csv"):
            with open(f, newline="") as fh:
                for row in csv.DictReader(fh):
                    pid = row.get("id")
                    ln = row.get("length")
                    if pid and ln and ln.isdigit():
                        pub_by_source.setdefault(src, {})[pid] = int(ln)
    for src, m in pub_by_source.items():
        for pid, ln in m.items():
            if pid not in pub_best or ln < pub_best[pid]:
                pub_best[pid] = ln

    # known slack: a shorter program is known to exist (published length) but is not public
    slack = [(pid, merged[pid], pub_best[pid], merged[pid] - pub_best[pid])
             for pid in sorted(merged) if pid in pub_best and merged[pid] > pub_best[pid]]
    slack.sort(key=lambda t: -t[3])
    with open(BASE / "scan_out/known_slack.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["puzzle_id", "merged_length", "best_published_length", "slack"])
        w.writerows(slack)
    n_equal = sum(1 for pid in merged if pid in pub_best and merged[pid] == pub_best[pid])
    n_shorter = sum(1 for pid in merged if pid in pub_best and merged[pid] < pub_best[pid])
    print(f"known-slack: {len(slack)} puzzles longer than some published length "
          f"(total slack {sum(s[3] for s in slack)} ops); equal {n_equal}; shorter {n_shorter}")
    print("top slack puzzles:", slack[:8])

    # --- per-stratum totals (strata from wave42 anatomy) ---
    anat = json.loads((ROOT / "runs/wave42_tpu_probe_and_gap_audit/head_135783_anatomy.json").read_text())
    strata = {e["id"]: e["stratum"] for e in anat["per_puzzle_summary"]}
    per = defaultdict(lambda: {"n": 0, "old": 0, "new": 0})
    for pid in merged:
        s = per[strata[pid]]
        s["n"] += 1
        s["old"] += old[pid]
        s["new"] += merged[pid]
    table = [{"stratum": k, "puzzles": v["n"], "old_ops": v["old"], "new_ops": v["new"],
              "delta": v["new"] - v["old"]} for k, v in sorted(per.items(), key=lambda kv: -kv[1]["old"])]
    with open(BASE / "scan_out/per_stratum.json", "w") as f:
        json.dump(table, f, indent=2)
    print("per-stratum:")
    for t in table:
        print(f"  {t['stratum']:>14} n={t['puzzles']:>3} old={t['old_ops']:>6} new={t['new_ops']:>6} delta={t['delta']:>6}")

    # --- ours vs public composition ---
    attr = list(csv.DictReader(open(BASE / "scan_out/attribution.csv", newline="")))
    comp = Counter(r["origin"] for r in attr)
    print("composition:", dict(comp))
    src_counts = Counter((r["author"], r["source_ref"], r["license"]) for r in attr if r["origin"] == "public")
    print("immediate sources:", src_counts)

    # --- lineage enrichment via georgymamarin tracker (best-effort) ---
    tracker = {}
    with open(BASE / "datasets/georgymamarin__santa-2026-two-program-lineages/best_programs.csv", newline="") as f:
        for row in csv.DictReader(f):
            pid = row.get("id")
            prog = row.get("program")
            if pid and prog:
                try:
                    canon = json.dumps(json.loads(prog), separators=(",", ":"))
                except ValueError:
                    continue
                tracker[(pid, canon)] = row.get("source", "")
    with open(ROOT / "submissions/frontier_merged_head_20261226.csv", newline="") as f:
        merged_prog = {row["id"]: json.dumps(json.loads(row["program"]), separators=(",", ":"))
                       for row in csv.DictReader(f)}
    lineage = Counter()
    matched = 0
    for r in attr:
        if r["origin"] != "public":
            continue
        src = tracker.get((r["puzzle_id"], merged_prog[r["puzzle_id"]]))
        if src:
            matched += 1
            lineage[src] += 1
        else:
            lineage["(not in georgymamarin tracker snapshot)"] += 1
    print(f"lineage matched {matched}/929 in georgymamarin tracker")
    with open(BASE / "scan_out/lineage_counts.json", "w") as f:
        json.dump({"matched": matched, "counts": dict(lineage.most_common())}, f, indent=2)
    for s, c in lineage.most_common(15):
        print(f"  {c:>4}  {s}")


if __name__ == "__main__":
    main()
