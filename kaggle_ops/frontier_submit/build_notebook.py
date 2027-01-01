"""Builds the submission notebook: replay every id,program CSV under /kaggle/input, keep the shortest valid program per puzzle."""
import json
from pathlib import Path

CODE = r'''
import csv, glob, json, sys
csv.field_size_limit(1 << 26)
INPUT = "/kaggle/input"
puzzles_path = [p for p in glob.glob(INPUT + "/**/puzzles.csv", recursive=True) if "practice" not in p][0]
P = {}
for r in csv.DictReader(open(puzzles_path, encoding="utf-8-sig")):
    P[r["id"]] = (json.loads(r["starting_values"]), set(json.loads(r["targets"])), int(r["value_limit"]), int(r["registers"]))

def replay(pid, prog):
    start, targets, cap, nreg = P[pid]
    if not isinstance(prog, list) or len(prog) > 4096:
        return None
    regs = list(start) + [None] * (nreg - len(start))
    seen = set(start)
    for ins in prog:
        if not isinstance(ins, list) or len(ins) != 4:
            return None
        op, i, j, d = ins
        if any(type(x) is not int or not 0 <= x < nreg for x in (i, j, d)):
            return None
        a, b = regs[i], regs[j]
        if a is None or b is None:
            return None
        if op == "+": v = a + b
        elif op == "-": v = a - b
        elif op == "*": v = a * b
        elif op == "/" and b and a % b == 0: v = a // b
        else: return None
        if not 1 <= v <= cap:
            return None
        regs[d] = v
        seen.add(v)
    return len(prog) if targets <= seen else None

best, src = {}, {}
for f in sorted(glob.glob(INPUT + "/**/*.csv", recursive=True)):
    try:
        rd = csv.reader(open(f, encoding="utf-8-sig", newline=""))
        if next(rd) != ["id", "program"]:
            continue
        n = 0
        for row in rd:
            if len(row) != 2 or row[0] not in P or len(row[1].encode()) > 131072:
                continue
            pid, text = row
            try:
                L = replay(pid, json.loads(text))
            except ValueError:
                continue
            if L is not None and (pid not in best or L < len(json.loads(best[pid]))):
                best[pid], src[pid] = text, f
                n += 1
        print(f"{f}: {n} rows taken")
    except Exception as e:
        print("skip", f, e)

assert len(best) == len(P), f"missing {len(P) - len(best)} puzzles"
with open("/kaggle/working/submission.csv", "w", newline="") as fo:
    w = csv.writer(fo)
    w.writerow(["id", "program"])
    for pid in sorted(P):
        w.writerow([pid, best[pid]])
total = sum(len(json.loads(best[p])) for p in P)
print("TOTAL", total)
from collections import Counter
print(Counter(s.split("/")[3] for s in src.values()))
'''

MD = ("# Santa 2026 | Verified frontier merge\n\n"
      "Replays every `id,program` CSV attached under `/kaggle/input` with an exact referee "
      "(48 registers, exact division, `1 <= v <= value_limit`, all targets produced) and keeps the "
      "shortest valid program per puzzle. Inputs: the public frontier notebook "
      "[ozertuu/santa-2026-public-frontier-lb-123-242](https://www.kaggle.com/code/ozertuu/santa-2026-public-frontier-lb-123-242) "
      "(Apache 2.0) plus our own improved programs (cataluna84/santa-2026-elf-delta), found by `relwalk` and "
      "`pebble_sched` from https://github.com/cataluna84/santa-2026-elf-calculator.")

nb = {"nbformat": 4, "nbformat_minor": 5,
      "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}},
      "cells": [{"cell_type": "markdown", "metadata": {}, "source": MD},
                {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": CODE.strip()}]}
Path(__file__).with_name("frontier-merge.ipynb").write_text(json.dumps(nb, indent=1))
