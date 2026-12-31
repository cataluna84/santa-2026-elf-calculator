"""Command line for SM-GCGA: anneal programs from a CSV, or check the kernel on the GPU.

  sm_gcga.py --puzzles P.csv --init S.csv --ids ID1,ID2 --seconds 130 --out wins.csv
  sm_gcga.py --puzzles P.csv --init S.csv --ids ID1 --check

--check replays every replica on the CPU after runs of each move type, then plants 8 extra
operations in each program and requires the annealer to remove them.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "gpu_common"), str(HERE.parents[1])]
import dag_sched  # noqa: E402
import engine as E  # noqa: E402
from src.verifier import load_puzzles, serialize_program, verify_program  # noqa: E402


def check_moves(dev, fn, puzzle, program, replicas=144):
    """Number of replica states whose replay disagrees with the kernel's telemetry."""
    base, bad = E.from_program(program, puzzle), 0
    seeds = [E.corrupt(base, 8, random.Random(k)) for k in range(4)]
    for mask in (1, 2, 4, 8, 16, 32, 63):
        an = E.Annealer(dev, fn, seeds, R=replicas, seed=mask, mask=mask, t_hot=1.0)
        try:
            for steps in (1, 7, 300, 1500):
                _, tel = an.slice(steps)
                for t, blob in zip(tel, an.read(an.states)):
                    st = E.unpack(blob)
                    bad += bool(st.errors(puzzle.targets)) or st.ops != t[0] or st.peak() != t[1]
        finally:
            an.close()
    return bad


def check_recovery(dev, fn, puzzle, program, seconds=15):
    ok = True
    for name, plant in (("unused", E.corrupt), ("in use", E.corrupt_hard)):
        seeds = [plant(E.from_program(program, puzzle), 8, random.Random(100 + k)) for k in range(6)]
        rep = E.solve(dev, fn, puzzle, seeds, seeds[0].ops, seconds, verify_program, dag_sched, seed=17)
        good = rep["best"] <= len(program) and rep["invalid"] == 0
        print(f"{puzzle.id} 8 extra operations, {name}: {seeds[0].ops} -> {rep['best']} (start {len(program)})", "OK" if good else "FAILED")
        ok &= good
    return ok


def anneal(dev, fn, puzzle, program, seconds, seed):
    return E.solve(dev, fn, puzzle, [E.from_program(program, puzzle)], len(program), seconds, verify_program,
                   dag_sched, seed=seed)


def main(argv=None, dev=None, fn=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--puzzles", required=True)
    ap.add_argument("--init", required=True, help="id,program CSV with the starting programs")
    ap.add_argument("--ids", required=True)
    ap.add_argument("--seconds", type=float, default=130)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out")
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args(argv)
    if not args.check and not args.out:
        ap.error("--out is required unless --check is given")
    csv.field_size_limit(1 << 24)
    puzzles, ids = load_puzzles(args.puzzles), args.ids.split(",")
    with open(args.init, newline="") as f:
        programs = {r["id"]: json.loads(r["program"]) for r in csv.DictReader(f)}
    own = dev is None
    if own:
        import rtx_harness
        dev = rtx_harness.RtxDevice()
    try:
        if own:
            fn = dev.compile_unit("smg2", (HERE / "smg2_kernel.cu").read_text(), ["smg2_anneal"])["smg2_anneal"]
        if args.check:
            ok = True
            for pid in ids:
                bad = check_moves(dev, fn, puzzles[pid], programs[pid])
                print(pid, "replica states that disagree with the CPU replay:", bad)
                ok &= check_recovery(dev, fn, puzzles[pid], programs[pid]) and bad == 0
            return 0 if ok else 1
        with open(args.out, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["id", "program"])
            for pid in ids:
                rep = anneal(dev, fn, puzzles[pid], programs[pid], args.seconds, args.seed)
                wins = rep.pop("wins")
                print(json.dumps(rep), flush=True)
                if wins:
                    writer.writerow([pid, serialize_program(wins[-1]["program"])])
                    f.flush()
        return 0
    finally:
        if own:
            dev.close()


if __name__ == "__main__":
    raise SystemExit(main())
