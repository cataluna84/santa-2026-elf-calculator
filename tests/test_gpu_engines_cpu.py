"""CPU-only tests of the GPU solvers in cuda/. No GPU is opened.

d3hub runs through its CPU reference build. SM-GCGA runs its real host code against a stand-in
device whose "kernel" only drops unused values, so these tests do not cover the CUDA kernels.
"""

from __future__ import annotations

import csv
import io
import json
import random
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CUDA = ROOT / "cuda"
sys.path[:0] = [str(ROOT), str(CUDA / "gpu_common"), str(CUDA / "sm_gcga_gpu"), str(CUDA / "d3hub_gpu")]
import dag_sched  # noqa: E402
import engine as E  # noqa: E402
import run_d3hub  # noqa: E402
import sm_gcga  # noqa: E402
from src.verifier import load_puzzles, verify_program  # noqa: E402

LIMIT = 10**12


def write_csv(path, header, *rows):
    with open(path, "w", newline="") as f:
        csv.writer(f).writerows([header, *rows])


def wasteful_program():
    """Reaches 36, 1296, 1332 and 2628 with four unused steps."""
    return [
        ["+", 0, 1, 2],  # 5
        ["+", 2, 0, 3],  # 7, unused
        ["*", 0, 1, 4],  # 6
        ["*", 4, 4, 5],  # 36
        ["+", 5, 5, 6],  # 72
        ["*", 5, 5, 7],  # 1296
        ["+", 7, 5, 8],  # 1332
        ["+", 8, 7, 9],  # 2628
        ["*", 6, 6, 10],  # 5184, unused
    ]


class Toy(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.puzzles, self.init, self.out = (self.dir / n for n in ("puzzles.csv", "init.csv", "out.csv"))
        write_csv(self.puzzles, ["id", "starting_values", "targets", "value_limit", "registers"],
                  ["toy", "[2,3]", "[36,1296,1332,2628]", LIMIT, 48], ["pow", "[3]", "[33,66,99]", LIMIT, 48])
        self.toy = wasteful_program()
        # 33, 66 and 99 by repeated addition of 3.
        self.chain = [["+", 0, 0, 1]] + [["+", 1, 0, 1] for _ in range(9)] + [["+", 1, 1, 2], ["+", 2, 1, 3]]
        write_csv(self.init, ["id", "program"], ["toy", json.dumps(self.toy)], ["pow", json.dumps(self.chain)])
        self.puzzle = load_puzzles(self.puzzles)
        for pid, prog in (("toy", self.toy), ("pow", self.chain)):
            self.assertTrue(verify_program(self.puzzle[pid], prog).valid)

    def results(self):
        with self.out.open(newline="") as f:
            return {r["id"]: json.loads(r["program"]) for r in csv.DictReader(f)}


@unittest.skipUnless(shutil.which("g++") and shutil.which("make"), "needs g++ and make")
class TestD3Hub(Toy):
    @classmethod
    def setUpClass(cls):
        subprocess.run(["make", "-C", str(CUDA / "d3hub_gpu"), "d3hub_cpu"], check=True, capture_output=True)

    def test_cpu_reference_shortens_an_addition_chain(self):
        log = io.StringIO()
        with redirect_stdout(log):
            run_d3hub.main(["--puzzles", str(self.puzzles), "--init", str(self.init), "--ids", "pow", "--out",
                            str(self.out), "--cpu", "--table-log2", "20", "--kmin", "1", "--kmax", "3", "--seconds", "5",
                            "--max-iters", "20"])
        res = verify_program(self.puzzle["pow"], self.results()["pow"])
        self.assertTrue(res.valid)
        # 6, 12 (or 9), ..., 33, 66, 99: far below the 12-step chain.
        self.assertLessEqual(res.length, 7)
        self.assertEqual(json.loads(log.getvalue().splitlines()[-1])["verified_len"], res.length)

    def test_cpu_reference_preserves_empty_program_when_all_targets_are_starts(self):
        puzzles = self.dir / "trivial_puzzles.csv"
        init = self.dir / "trivial_init.csv"
        out = self.dir / "trivial_out.csv"
        write_csv(
            puzzles,
            ["id", "starting_values", "targets", "value_limit", "registers"],
            ["trivial", "[2,3]", "[2,3]", LIMIT, 48],
            ["redundant", "[2,3]", "[2,3]", LIMIT, 48],
        )
        write_csv(
            init,
            ["id", "program"],
            ["trivial", "[]"],
            ["redundant", json.dumps([["+", 0, 1, 2]])],
        )
        log = io.StringIO()
        with redirect_stdout(log):
            run_d3hub.main([
                "--puzzles", str(puzzles), "--init", str(init), "--ids", "trivial,redundant",
                "--out", str(out), "--cpu", "--table-log2", "16", "--seconds", "2", "--max-iters", "5",
            ])
        reports = [json.loads(line) for line in log.getvalue().splitlines()]
        self.assertEqual(len(reports), 2)
        self.assertEqual(reports[0]["verified_len"], 0)
        self.assertEqual(reports[1]["verified_len"], 0)
        with out.open(newline="") as f:
            wins = {r["id"]: json.loads(r["program"]) for r in csv.DictReader(f)}
        self.assertEqual(wins, {"redundant": []})

        # Also exercise --destroy-stats directly across all strategies on the empty-target job.
        job = self.dir / "trivial.job"
        job.write_text("trivial\n1000 48\n2 3\n2 3\n\n")
        proc = subprocess.run(
            [str(CUDA / "d3hub_gpu" / "d3hub_cpu"), "--job", str(job), "--destroy-stats", "20"],
            check=True, capture_output=True, text=True,
        )
        self.assertEqual(proc.returncode, 0)


class PruneDevice:
    """Stands in for the GPU: memory is host bytes and the kernel drops unused values."""

    def __init__(self):
        self.mem, self.next = {}, 1 << 20

    def alloc(self, n):
        ptr = E.C.c_uint64(self.next)
        self.mem[self.next] = bytearray(n)
        self.next += n + 4096
        return ptr

    def free(self, ptr):
        del self.mem[ptr.value]

    def _at(self, ptr, n):
        base = max(b for b in self.mem if b <= ptr.value)
        assert ptr.value - base + n <= len(self.mem[base])
        return self.mem[base], ptr.value - base

    def htod_chunked(self, ptr, buf, n):
        m, o = self._at(ptr, n)
        m[o:o + n] = bytes(buf)[:n]

    def dtoh_chunked(self, ptr, n):
        m, o = self._at(ptr, n)
        return bytes(m[o:o + n])

    def launch_1d(self, _name, _fn, replicas, _block, args, _shared=0):
        states, bests, _, out = (self.mem[a.value] for a in args[:4])
        for r in range(replicas):
            lo = r * E.PERSIST
            blob = bytes(states[lo:lo + E.PERSIST])
            best_ops, best_peak = struct.unpack_from("<2i", blob, E.H_BOPS)
            st = E.unpack(blob).pruned()
            peak = st.peak()
            improved = peak <= E.REGS and st.ops < best_ops
            if improved:
                best_ops, best_peak = st.ops, peak
            new = E.pack(st, struct.unpack_from("<Q", blob, E.H_RNG)[0], best_ops, best_peak)
            states[lo:lo + E.PERSIST] = new
            if improved:
                bests[lo:lo + E.PERSIST] = new
            tel = [st.ops, peak, best_ops, best_peak, st.n, args[4].value] + [0] * (E.NOUT - 6)
            struct.pack_into(f"<{E.NOUT}i", out, 4 * E.NOUT * r, *tel)
        return 0.01


class TestSmGcgaHost(Toy):
    def test_state_round_trip_and_peak_match_the_verifier(self):
        st = E.from_program(self.toy, self.puzzle["toy"])
        self.assertEqual(st.ops, 5)
        self.assertEqual(st.errors(self.puzzle["toy"].targets), [])
        again = E.unpack(E.pack(st, 7))
        self.assertEqual([getattr(st, k) for k in E.State.__slots__], [getattr(again, k) for k in E.State.__slots__])
        prog, peak = E.to_program(st, dag_sched, self.puzzle["toy"])
        res = verify_program(self.puzzle["toy"], prog, compute_diagnostics=True)
        self.assertTrue(res.valid)
        self.assertEqual((res.length, res.peak_live_regs), (5, peak))

    def test_peak_matches_the_verifier_on_random_programs(self):
        puzzle = self.puzzle["toy"]
        for seed in range(40):
            st = E.corrupt(E.from_program(self.toy, puzzle), 30, random.Random(seed))
            for k in random.Random(seed).sample(range(st.n), 12):
                st.tgt[k] = int(k >= st.s) or st.tgt[k]
            st = st.pruned()
            wide = type(puzzle)(puzzle.id, puzzle.starting_values, [v for v, t in zip(st.val, st.tgt) if t],
                                puzzle.value_limit, 48)
            prog, peak = E.to_program(st, dag_sched, wide)
            res = verify_program(wide, prog, compute_diagnostics=True)
            self.assertTrue(res.valid, res.error)
            self.assertEqual((res.length, res.peak_live_regs), (st.ops, peak))

    def test_damaged_states_are_reported(self):
        st = E.from_program(self.toy, self.puzzle["toy"])
        st.val[-1] += 1
        self.assertTrue(st.errors(self.puzzle["toy"].targets))

    def test_planted_waste_is_exactly_k_operations(self):
        puzzle = self.puzzle["pow"]
        base = E.from_program(self.chain, puzzle)
        unused = E.corrupt(base, 4, random.Random(1))
        self.assertEqual((unused.ops, unused.pruned().ops), (base.ops + 4, base.ops))
        used = E.corrupt_hard(base, 2, random.Random(1))
        self.assertEqual((used.ops, used.pruned().ops), (base.ops + 2, base.ops + 2))
        self.assertEqual(used.errors(puzzle.targets), [])

    def test_union_keeps_every_value_once(self):
        puzzle = self.puzzle["toy"]
        a = E.from_program(self.toy, puzzle)
        b = E.corrupt(a, 5, random.Random(3))
        c = E.union(a, b)
        self.assertEqual(sorted(c.val), sorted(set(a.val) | set(b.val)))
        self.assertEqual(c.errors(puzzle.targets), [])

    def test_command_line_writes_only_verified_savings(self):
        dev = PruneDevice()
        with redirect_stdout(io.StringIO()) as log:
            code = sm_gcga.main(["--puzzles", str(self.puzzles), "--init", str(self.init), "--ids", "toy,pow",
                                 "--seconds", "0.5", "--out", str(self.out)], dev=dev, fn=None)
        self.assertEqual(code, 0)
        self.assertEqual(dev.mem, {}, "device memory was not released")
        wins, reports = self.results(), [json.loads(x) for x in log.getvalue().splitlines()]
        self.assertEqual(list(wins), ["toy"])  # the chain has nothing unused to drop
        self.assertEqual(verify_program(self.puzzle["toy"], wins["toy"]).length, 5)
        self.assertEqual([(r["start"], r["best"], r["invalid"]) for r in reports], [(9, 5, 0), (12, 12, 0)])


if __name__ == "__main__":
    unittest.main()
