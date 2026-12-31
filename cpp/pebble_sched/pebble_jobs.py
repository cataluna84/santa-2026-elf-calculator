"""Convert between puzzle/program CSV files and the job files that pebble_sched reads.

  pebble_jobs.py job      PUZZLES PROGRAMS ID JOB    program CSV row -> job file
  pebble_jobs.py wide     PUZZLES WIDE_TXT JOB       relwalk .wide.txt -> job file, one register per value
  pebble_jobs.py out      OUT_FILE                   solver output -> JSON program on stdout
  pebble_jobs.py overhead PUZZLES PROGRAMS           list rows that compute some value more than once
"""

from __future__ import annotations

import csv
import json
import sys
from itertools import count
from pathlib import Path

OPS = "+-*/"


def load_puzzles(path):
    with open(path, newline="", encoding="utf-8") as f:
        return {r["id"]: r for r in csv.DictReader(f)}


def load_programs(path):
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    programs = {r["id"]: r["program"] for r in rows}
    if len(programs) != len(rows):
        raise ValueError(f"duplicate ids in {path}")
    return programs


def write_job(path, puzzle, program, length_to_beat=None):
    lines = [
        puzzle["id"],
        f'{int(puzzle["value_limit"])} {int(puzzle["registers"])}',
        " ".join(str(int(v)) for v in json.loads(puzzle["starting_values"])),
        " ".join(str(int(v)) for v in json.loads(puzzle["targets"])),
        "".join(f"{op} {i} {j} {d};" for op, i, j, d in program),
    ]
    if length_to_beat is not None:
        lines.append(str(length_to_beat))
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def read_out(path):
    pid, body = Path(path).read_text(encoding="utf-8").splitlines()[:2]
    program = []
    for item in filter(None, (t.strip() for t in body.split(";"))):
        op, i, j, d = item.split()
        if op not in OPS:
            raise ValueError(f"unknown operation {op!r} in {path}")
        program.append([op, int(i), int(j), int(d)])
    return pid, program


def read_wide(path, puzzles):
    """Return (id, program with one register per value, length of the best program that fits)."""
    pid, sizes, body = Path(path).read_text(encoding="utf-8").splitlines()[:3]
    starts = [int(v) for v in json.loads(puzzles[pid]["starting_values"])]
    reg, program = {}, []
    for i, v in enumerate(starts):
        reg.setdefault(v, i)
    # A repeated start still occupies its own register, so count registers rather than values.
    free = count(len(starts))

    def dest(v):
        if v not in reg:
            reg[v] = next(free)
        return reg[v]

    for item in filter(None, body.split(";")):
        v, a, b = map(int, item.split())
        if a == b == 0:  # relwalk writes "1 0 0" for 1 = x / x, where any x works
            program.append(["/", 0, 0, dest(v)])
            continue
        x, y = max(a, b), min(a, b)
        op = "+" if x + y == v else "-" if x - y == v else "*" if x * y == v else "/"
        program.append([op, reg[x], reg[y], dest(v)])
    return pid, program, int(sizes.split()[2])


def length_and_distinct(puzzle, program):
    """Program length, and the number of distinct computed values its targets depend on."""
    reg = {i: int(v) for i, v in enumerate(json.loads(puzzle["starting_values"]))}
    parents = {v: None for v in reg.values()}
    for op, i, j, d in program:
        a, b = reg[i], reg[j]
        v = a + b if op == "+" else a - b if op == "-" else a * b if op == "*" else a // b
        parents.setdefault(v, (a, b))
        reg[d] = v
    needed, stack = set(), [int(t) for t in json.loads(puzzle["targets"])]
    while stack:
        v = stack.pop()
        if v not in needed:
            needed.add(v)
            stack += parents[v] or ()
    return len(program), sum(parents[v] is not None for v in needed)


def main(argv):
    if len(argv) == 5 and argv[0] == "job":
        _, puzzles, programs, pid, job = argv
        write_job(job, load_puzzles(puzzles)[pid], json.loads(load_programs(programs)[pid]))
    elif len(argv) == 4 and argv[0] == "wide":
        puzzles = load_puzzles(argv[1])
        pid, program, have = read_wide(argv[2], puzzles)
        write_job(argv[3], puzzles[pid], program, have)
    elif len(argv) == 2 and argv[0] == "out":
        print(json.dumps(read_out(argv[1])[1], separators=(",", ":")))
    elif len(argv) == 3 and argv[0] == "overhead":
        puzzles, total = load_puzzles(argv[1]), 0
        for pid, program in load_programs(argv[2]).items():
            length, distinct = length_and_distinct(puzzles[pid], json.loads(program))
            if length > distinct:
                total += length - distinct
                print(pid, length, distinct, length - distinct)
        print("total", total)
    else:
        print(__doc__, file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    csv.field_size_limit(1 << 30)
    raise SystemExit(main(sys.argv[1:]))
