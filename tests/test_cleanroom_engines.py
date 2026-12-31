"""End-to-end tests of relwalk, pebble_sched and early_hub_tail_lns on synthetic puzzles.

Every solver output is replayed through src/verifier.py.
"""

from __future__ import annotations

import csv
import importlib.util
import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from src.verifier import load_puzzles, verify_program

REPO = Path(__file__).resolve().parents[1]
CPP = REPO / "cpp"

_spec = importlib.util.spec_from_file_location("pebble_jobs", CPP / "pebble_sched/pebble_jobs.py")
pebble_jobs = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pebble_jobs)

STARTS = [3, 7, 11, 13]
TARGETS = [q * 98_765_431 for q in (5, 7, 11, 14, 33, 77, 91, 143, 1001, 2002)]
PID = "toy_0001"


def double_and_add_program():
    """Build every target from 1 on its own, so shared prefixes are computed repeatedly."""
    one, acc = len(STARTS), len(STARTS) + 1
    program = [["/", 0, 0, one]]
    for t in TARGETS:
        src = one
        for bit in bin(t)[3:]:
            program.append(["+", src, src, acc])
            src = acc
            if bit == "1":
                program.append(["+", acc, one, acc])
    return program


@unittest.skipUnless(shutil.which("make") and shutil.which("g++"), "needs make and g++")
class TestCleanroomEngines(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        for name in ("relwalk", "pebble_sched", "early_hub_tail_lns"):
            subprocess.run(["make", "-C", str(CPP / name), name], check=True, capture_output=True)
        subprocess.run(["make", "-C", str(CPP / "pebble_sched"), "pebble_sched_asan"], check=True, capture_output=True)

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.puzzles_csv, self.init_csv = self.dir / "puzzles.csv", self.dir / "init.csv"
        with self.puzzles_csv.open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["id", "starting_values", "targets", "value_limit", "registers"])
            w.writerow([PID, json.dumps(STARTS), json.dumps(TARGETS), 10**15, 48])
        self.head = double_and_add_program()
        with self.init_csv.open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["id", "program"])
            w.writerow([PID, json.dumps(self.head)])
        self.puzzle = load_puzzles(self.puzzles_csv)[PID]
        self.row = pebble_jobs.load_puzzles(self.puzzles_csv)[PID]
        self.assertTrue(verify_program(self.puzzle, self.head).valid)

    def check_shorter(self, program, than):
        res = verify_program(self.puzzle, program, compute_diagnostics=True)
        self.assertTrue(res.valid, res.error)
        self.assertLessEqual(res.peak_live_regs, 48)
        self.assertLess(res.length, than)
        return res.length

    def run_ok(self, *cmd):
        return subprocess.run([str(c) for c in cmd], check=True, capture_output=True, text=True, timeout=120)

    def test_relwalk_shortens_program(self):
        out = self.dir / "wins.csv"
        self.run_ok(CPP / "relwalk/relwalk", "--puzzles", self.puzzles_csv, "--init", self.init_csv, "--ids", PID,
                    "--seconds", 4, "--threads", 1, "--kmax", 25, "--cycle", 2, "--out", out)
        distinct = pebble_jobs.length_and_distinct(self.row, self.head)[1]
        self.check_shorter(json.loads(pebble_jobs.load_programs(out)[PID]), distinct)

    def test_relwalk_rejects_missing_arguments(self):
        res = subprocess.run([str(CPP / "relwalk/relwalk"), "--ids", PID], capture_output=True, text=True)
        self.assertEqual(res.returncode, 2)
        self.assertIn("missing --puzzles", res.stderr)

    def test_early_hub_shortens_program(self):
        out = self.dir / "wins.csv"
        self.run_ok(CPP / "early_hub_tail_lns/early_hub_tail_lns", "--puzzles", self.puzzles_csv, "--init", self.init_csv,
                    "--ids", PID, "--arm", "mix", "--seconds", 4, "--out-jsonl", self.dir / "log.jsonl", "--out-csv", out)
        self.check_shorter(json.loads(pebble_jobs.load_programs(out)[PID]), len(self.head))

    def run_pebble(self, job, binary="pebble_sched", seed=1):
        output = self.dir / f"{PID}.out"
        output.unlink(missing_ok=True)
        self.run_ok(CPP / "pebble_sched" / binary, 4, 1, seed, self.dir, job)
        pid, program = pebble_jobs.read_out(output)
        self.assertEqual(pid, PID)
        return program

    def test_pebble_removes_recomputation(self):
        length, distinct = pebble_jobs.length_and_distinct(self.row, self.head)
        self.assertGreater(length, distinct)
        job = self.dir / "toy.job"
        self.assertEqual(pebble_jobs.main(["job", str(self.puzzles_csv), str(self.init_csv), PID, str(job)]), 0)
        self.check_shorter(self.run_pebble(job), length)

    def test_pebble_fits_wide_program_into_48_registers(self):
        # Every product stays live until its "+ 5" step, so this order needs over 48 registers.
        factors, products = [101 + 2 * k for k in range(10)], []
        starts = factors + [5]
        lines = ["1 0 0"]
        for i, a in enumerate(factors):
            for b in factors[i:]:
                if a * b not in products:
                    products.append(a * b)
                    lines.append(f"{a * b} {a} {b}")
        self.assertGreater(len(products), 48)
        lines += [f"{v + 5} {v} 5" for v in products]
        targets = [v + 5 for v in products]
        row = {"id": PID, "starting_values": json.dumps(starts), "targets": json.dumps(targets),
               "value_limit": 10**15, "registers": 48}
        wide = self.dir / f"{PID}.wide.txt"
        wide.write_text(f"{PID}\n{len(lines)} 60 {len(lines) + 3}\n" + ";".join(lines) + ";\n")
        pid, program, have = pebble_jobs.read_wide(wide, {PID: row})
        self.assertEqual((pid, len(program), have), (PID, len(lines), len(lines) + 3))
        self.assertEqual(program[0][0], "/")
        job = self.dir / "wide.job"
        pebble_jobs.write_job(job, row, program, have)
        fitted = self.run_pebble(job)
        self.puzzle = type(self.puzzle)(PID, starting_values=tuple(starts), targets=tuple(targets), value_limit=10**15)
        self.check_shorter(fitted, have)

    def toy(self, starts, targets):
        """Same puzzle as a CSV-style row and as the verifier's type."""
        self.puzzle = type(self.puzzle)(PID, starting_values=tuple(starts), targets=tuple(targets), value_limit=10**15)
        return {"id": PID, "starting_values": json.dumps(starts), "targets": json.dumps(targets),
                "value_limit": 10**15, "registers": 48}

    def test_wide_program_keeps_registers_of_repeated_starts(self):
        row = self.toy([3, 3, 7], [10, 11])
        wide = self.dir / "repeated.wide.txt"
        wide.write_text(f"{PID}\n3 49 5\n1 0 0;10 7 3;11 10 1;\n")
        _, program, _ = pebble_jobs.read_wide(wide, {PID: row})
        res = verify_program(self.puzzle, program)
        self.assertTrue(res.valid, res.error)

    def test_pebble_accepts_more_than_256_live_values(self):
        # All odd numbers 5, 7, ..., then their running sum: each stays live until it is added.
        # A few sums repeat an earlier value, so 300 numbers leave a margin above 256.
        count = 300
        program = [["+", 0, 1, 2]] + [["+", k + 1, 0, k + 2] for k in range(1, count)]
        total, values = 5, [5 + 2 * k for k in range(count)]
        acc = 2
        for k in range(1, count):
            program.append(["+", acc, k + 2, count + 1 + k])
            acc, total = count + 1 + k, total + values[k]
        job = self.dir / "live.job"
        pebble_jobs.write_job(job, self.toy([2, 3], [total]), program, len(program) + 1)
        self.check_shorter(self.run_pebble(job, "pebble_sched_asan"), len(program) + 1)

    def test_pebble_returns_empty_program_when_targets_are_starts(self):
        job = self.dir / "empty.job"
        pebble_jobs.write_job(job, self.toy([3, 7], [3, 7]), [["+", 0, 1, 2], ["+", 0, 1, 2]])
        for seed in (1, 2, 3):
            with self.subTest(seed=seed):
                program = self.run_pebble(job, "pebble_sched_asan", seed)
                self.assertEqual(program, [])
                self.check_shorter(program, 2)


if __name__ == "__main__":
    unittest.main()
