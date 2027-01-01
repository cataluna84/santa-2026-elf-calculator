"""Unit and regression tests for the clean-room solvers advancing 134,492 -> 134,223.

Covers:
  - pebble_sched speculative liveness boundary self-test and PEBBLE_MODE=reorder
  - cpp/scheduler SOS-Drag (Stage A SA, Stage B exact SOS-DP, Stage C Rawat rotation & Briggs remat)
  - cpp/cleanroom_gcg built-in self-tests and end-to-end CSV shortening verified by src.verifier
  - cuda/slide_sched single-helper arithmetic substitution, target-write instruction slide across
    a register-cap bottleneck, dependency rejection, dead-destination pressure, and binary parity
"""

from __future__ import annotations

import csv
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "cuda" / "slide_sched") not in sys.path:
    sys.path.insert(0, str(ROOT / "cuda" / "slide_sched"))

import helper_slide as HS  # noqa: E402
from src.verifier import Puzzle, verify_program  # noqa: E402

HAS_CPP = bool(shutil.which("g++") and shutil.which("make"))


@unittest.skipUnless(HAS_CPP, "needs g++ and make")
class TestPebbleUpdates(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        subprocess.run(["make", "-C", str(ROOT / "cpp" / "pebble_sched")], check=True, capture_output=True)
        cls.bin = ROOT / "cpp" / "pebble_sched" / "pebble_sched"

    def test_live_boundary_selftest(self):
        proc = subprocess.run([str(self.bin), "--test-live-boundary"], check=True, capture_output=True, text=True)
        self.assertIn("boundary cnt=1024 l=1023", proc.stdout)

    def test_reorder_mode_preserves_valid_program(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            job = td / "reord.job"
            outd = td / "out"
            outd.mkdir()
            # Starts [2, 3], targets [12, 18], initial 4-op program with 1 redundant op (2+3=5 unused)
            job.write_text("reord\n10000 4\n2 3\n12 18\n+ 0 1 2;* 0 1 3;+ 3 3 2;+ 2 3 0;\n5\n")
            env = {**os.environ, "PEBBLE_MODE": "reorder"}
            proc = subprocess.run(
                [str(self.bin), "1.0", "1", "7", str(outd), str(job)],
                check=True, capture_output=True, text=True, env=env,
            )
            stats = json.loads(proc.stdout.splitlines()[-1])
            self.assertEqual(stats["id"], "reord")
            self.assertLessEqual(stats["best"], 4)


@unittest.skipUnless(HAS_CPP, "needs g++ and make")
class TestSosDragScheduler(unittest.TestCase):
    def test_cpp_unit_and_adversarial_suite(self):
        proc = subprocess.run(
            ["make", "-C", str(ROOT / "cpp" / "scheduler"), "test"],
            check=True, capture_output=True, text=True,
        )
        self.assertEqual(proc.returncode, 0)
        self.assertIn("test_sos_drag", proc.stdout)


@unittest.skipUnless(HAS_CPP, "needs g++ and make")
class TestCleanroomGcg(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        subprocess.run(["make", "-C", str(ROOT / "cpp" / "cleanroom_gcg"), "all"], check=True, capture_output=True)
        cls.bin = ROOT / "cpp" / "cleanroom_gcg" / "cleanroom_gcg"

    def test_builtin_self_tests(self):
        proc = subprocess.run([str(self.bin), "--self-test"], check=True, capture_output=True, text=True)
        self.assertIn("ALL 5 TESTS PASSED", proc.stdout)

    def test_cli_shortens_bloated_program_and_verifies(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            puz_csv = td / "puzzles.csv"
            init_csv = td / "init.csv"
            out_csv = td / "out.csv"
            puz = Puzzle("syn_gcg", (2, 5), (10000,), 10**9, 48)
            bloated = [
                ["+", 1, 1, 2],  # 10
                ["+", 2, 2, 3],  # 20
                ["+", 3, 3, 4],  # 40
                ["+", 4, 2, 5],  # 50
                ["*", 5, 3, 6],  # 1000
                ["*", 6, 2, 7],  # 10000
            ]
            self.assertTrue(verify_program(puz, bloated).valid)
            with puz_csv.open("w", newline="") as f:
                csv.writer(f).writerows([
                    ["id", "starting_values", "targets", "value_limit", "registers"],
                    ["syn_gcg", "[2, 5]", "[10000]", 10**9, 48],
                ])
            with init_csv.open("w", newline="") as f:
                csv.writer(f).writerows([["id", "program"], ["syn_gcg", json.dumps(bloated)]])
            subprocess.run(
                [str(self.bin), "--puzzles", str(puz_csv), "--init", str(init_csv),
                 "--ids", "syn_gcg", "--out", str(out_csv), "--seconds", "1.0", "--cycle", "0.3", "--threads", "1"],
                check=True, capture_output=True, text=True,
            )
            with out_csv.open(newline="") as f:
                rows = {r["id"]: json.loads(r["program"]) for r in csv.DictReader(f)}
            self.assertIn("syn_gcg", rows)
            vr = verify_program(puz, rows["syn_gcg"], compute_diagnostics=True)
            self.assertTrue(vr.valid, vr.error)
            self.assertLessEqual(vr.length, 3)


@unittest.skipUnless(HAS_CPP, "needs g++ and make")
class TestHelperSlide(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        subprocess.run(["make", "-C", str(ROOT / "cuda" / "slide_sched"), "cpu"], check=True, capture_output=True)
        cls.bin = ROOT / "cuda" / "slide_sched" / "slides_cpu"

    def test_planted_target_write_slide_and_cpu_binary_parity(self):
        # Construct an SSA graph with n=3 starting values (2, 3, 5), cap=4 registers:
        #   step 0 (node 3): 2 + 3 = 5? Use distinct values: starts=(2, 3, 7), cap=4
        #   step 0 (node 3): 2 + 3 = 5
        #   step 1 (node 4): 5 + 7 = 12  (target with NO later consumers!)
        #     At step 1, live before is {2, 3, 7, 5} (4 live); 2, 3, 7, 5 are ALL still needed at steps 2..3!
        #     So writing node 4 needs a 5th register (post = 4 + 1 = 5 > cap=4 -> spike at step 1)!
        #   step 2 (node 5): 2 * 3 = 6   (last use of 2 and 3!)
        #   step 3 (node 6): 5 * 7 = 35  (last use of 5 and 7!)
        #   step 4 (node 7): 6 + 35 = 41 (target)
        # Sliding target-write step 1 past step 2 (1 -> 2) lets 2 and 3 die at step 1, dropping peak from 5 to 4!
        starts = (2, 3, 7)
        targets = {12, 41}
        lim = 10000
        ins = [
            ("+", 0, 1),  # node 3 = 5
            ("+", 3, 2),  # node 4 = 12 (dead target write at peak 5!)
            ("*", 0, 1),  # node 5 = 6  (2, 3 die here)
            ("*", 3, 2),  # node 6 = 35 (5, 7 die here)
            ("+", 5, 6),  # node 7 = 41 (target)
        ]
        vals = [2, 3, 7, 5, 12, 6, 35, 41]
        prof = HS.liveness_profile(3, ins)
        self.assertEqual(max(prof), 5)
        self.assertEqual(prof.index(5), 1)

        # Dependency violation check: sliding node 3 (step 0) past its consumer node 4 (step 1) must be rejected.
        self.assertIsNone(HS.apply_slide(vals, ins, 3, 0, 1))

        # CPU Python search vs compiled slides_cpu binary (which also checks forward-vs-backward parity on every move)
        py_wins = HS.search_slides_cpu(3, ins, spike=1, cap=4)
        bin_wins = HS.search_slides_binary(self.bin, [(3, ins, 1, 4)], use_cpu=True)[0]
        self.assertEqual(sorted(py_wins), sorted(bin_wins))
        self.assertTrue(any(src == 1 and dst >= 2 and pk <= 4 for src, dst, pk in bin_wins))

        src, dst, pk = bin_wins[0]
        slid = HS.apply_slide(vals, ins, 3, src, dst)
        self.assertIsNotNone(slid)
        prog = HS.allocate_registers(starts, targets, lim, slid[0], slid[1], reg_cap=4)
        puz = Puzzle("syn_slide", starts, tuple(sorted(targets)), lim, 4)
        vr = verify_program(puz, prog, compute_diagnostics=True)
        self.assertTrue(vr.valid, vr.error)
        self.assertEqual(vr.length, 5)
        self.assertLessEqual(vr.peak_live_regs, 4)

    def test_duplicate_deletion_and_single_helper_substitution_end_to_end(self):
        # Program with a recomputed value (5 = 2+3 computed twice) whose naive deletion creates a peak-5 spike
        # at cap=4, resolved by sliding the dead target write past the freeing step.
        puz = Puzzle("syn_dup_slide", (2, 3, 7), (12, 41), 10000, 4)
        prog_with_dup = [
            ["+", 0, 1, 3],  # r3 = 5
            ["+", 3, 2, 3],  # r3 = 12 (target, overwrites 5 -> forces recomputation below!)
            ["*", 0, 1, 3],  # r3 = 6  (2, 3 die? wait: need 2, 3 to recompute 5! Put in r3 after)
        ]
        # Build a clean valid 6-op cap=4 program that computes 5 twice so peak stays 4:
        # r0=2, r1=3, r2=7; step0: r3 = 2+3=5; step1: r3 = 5+7=12 (target); step2: r3 = 2+3=5 (dup!);
        # step3: r3 = 5*7=35 (7 dies -> r2 free!); step4: r2 = 2*3=6 (2,3 die); step5: r0 = 6+35=41 (target).
        prog_with_dup = [
            ["+", 0, 1, 3],  # 5
            ["+", 3, 2, 3],  # 12 (target)
            ["+", 0, 1, 3],  # 5 (duplicate!)
            ["*", 3, 2, 3],  # 35
            ["*", 0, 1, 2],  # 6
            ["+", 2, 3, 0],  # 41 (target)
        ]
        vr0 = verify_program(puz, prog_with_dup, compute_diagnostics=True)
        self.assertTrue(vr0.valid and vr0.length == 6 and vr0.peak_live_regs == 4)

        improved = HS.improve_program(puz, prog_with_dup, binary_path=self.bin, use_cpu=True)
        self.assertIsNotNone(improved)
        vr1 = verify_program(puz, improved, compute_diagnostics=True)
        self.assertTrue(vr1.valid, vr1.error)
        self.assertEqual(vr1.length, 5)
        self.assertLessEqual(vr1.peak_live_regs, 4)

        # Also exercise find_single_helper_substitutions directly on a helper node:
        # starts=[2, 3], h=2 (value 6 = 2*3), consumer j=3 (value 36 = 6*6):
        # substituting h -> 12 (6+6? no, fresh from [2,3]: 9=3*3 -> 9*4 no; 4=2+2 -> 36=4*9 no;
        # starts=[2, 3, 6], h=3 (value 12 = 6+6), consumer j=4 (value 24 = 12*2):
        # fresh helper x=4 (2+2) rewrites consumer j=4 to 4*6=24!
        sub_vals = [2, 3, 6, 12, 24]
        sub_ins = [("+", 2, 2), ("*", 3, 0)]
        subs = list(HS.find_single_helper_substitutions((2, 3, 6), {24}, 1000, sub_vals, sub_ins))
        self.assertTrue(any(h == 3 and x == 4 for h, x, _ in subs), f"Expected helper 12->4 substitution, got {subs}")


if __name__ == "__main__":
    unittest.main()
