"""Run d3hub on puzzles from CSV files and keep only verified, strictly shorter programs.

Unknown options go to the solver, for example:
  run_d3hub.py --puzzles data/puzzles.csv --init programs.csv --ids ID1,ID2 --out wins.csv --seconds 150
Add --cpu to use the CPU reference build instead of the GPU.
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from src.verifier import load_puzzles, serialize_program, verify_program  # noqa: E402


def job_text(puzzle, program):
    """Five lines: id; value limit and registers; starts; targets; program."""
    return "\n".join([
        puzzle.id,
        f"{puzzle.value_limit} {puzzle.registers}",
        " ".join(map(str, puzzle.starting_values)),
        " ".join(map(str, puzzle.targets)),
        "".join(f"{op} {i} {j} {d};" for op, i, j, d in program),
    ]) + "\n"


def read_output(path):
    steps = Path(path).read_text().splitlines()[1].split(";")
    return [[op, int(i), int(j), int(d)] for op, i, j, d in (s.split() for s in steps if s.strip())]


def solve(binary, puzzle, program, extra):
    with tempfile.TemporaryDirectory() as tmp:
        job, out = Path(tmp) / "job.txt", Path(tmp) / "out.txt"
        job.write_text(job_text(puzzle, program))
        run = subprocess.run([str(binary), "--job", str(job), "--out", str(out), *extra],
                             capture_output=True, text=True)
        if run.returncode:
            raise RuntimeError(f"{puzzle.id}: solver exit {run.returncode}: {run.stderr[-1000:]}")
        return read_output(out), json.loads(run.stdout.splitlines()[-1])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--puzzles", required=True)
    ap.add_argument("--init", required=True, help="id,program CSV with the starting programs")
    ap.add_argument("--ids", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cpu", action="store_true")
    args, extra = ap.parse_known_args(argv)
    binary = HERE / ("d3hub_cpu" if args.cpu else "d3hub_gpu")
    if args.cpu:
        extra.append("--cpu")
    csv.field_size_limit(1 << 24)
    puzzles = load_puzzles(args.puzzles)
    with open(args.init, newline="") as f:
        programs = {r["id"]: json.loads(r["program"]) for r in csv.DictReader(f)}
    with open(args.out, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "program"])
        for pid in args.ids.split(","):
            program, stats = solve(binary, puzzles[pid], programs[pid], extra)
            res = verify_program(puzzles[pid], program, compute_diagnostics=True)
            if not res.valid:
                raise RuntimeError(f"{pid}: invalid output: {res.error}")
            print(json.dumps({**stats, "verified_len": res.length, "verified_peak": res.peak_live_regs}), flush=True)
            if res.length < len(programs[pid]):
                writer.writerow([pid, serialize_program(program)])
                f.flush()


if __name__ == "__main__":
    main()
