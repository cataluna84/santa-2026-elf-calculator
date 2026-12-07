"""Unit tests for src/verifier.py covering every competition rule and edge case."""

from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path

from src.verifier import (
    MAX_INSTRUCTIONS,
    MAX_PROGRAM_BYTES,
    Puzzle,
    verify_program,
    verify_submission_csv,
)


class TestVerifier(unittest.TestCase):
    def test_target_already_in_starting_values_empty_program(self) -> None:
        p = Puzzle("t1", starting_values=(3, 7), targets=(3, 7), value_limit=100)
        res = verify_program(p, [])
        self.assertTrue(res.valid, res.error)
        self.assertEqual(res.length, 0)
        self.assertEqual(res.targets_covered, 2)
        self.assertEqual(res.missing_targets_lb, 0)
        self.assertEqual(res.peak_live_regs, 0)

    def test_self_overwrite_and_overwritten_target_stays_covered(self) -> None:
        # reg[0]=5 -> reg[0]=5+5=10 (target 10 covered) -> reg[0]=10*10=100 (target 100 covered)
        p = Puzzle("t2", starting_values=(5,), targets=(10, 100), value_limit=100)
        prog = [
            ["+", 0, 0, 0],
            ["*", 0, 0, 0],
        ]
        res = verify_program(p, prog)
        self.assertTrue(res.valid, res.error)
        self.assertEqual(res.length, 2)
        self.assertEqual(res.peak_live_regs, 1)
        self.assertEqual(res.distinct_regs_used, 1)
        self.assertEqual(res.max_value_seen, 100)
        self.assertEqual(res.dead_non_target_ops, 0)

    def test_subtraction_equal_or_negative_rejected(self) -> None:
        p = Puzzle("t3", starting_values=(5, 5, 8), targets=(3,), value_limit=100)
        # 5 - 5 == 0 -> must fail
        res_zero = verify_program(p, [["-", 0, 1, 3]])
        self.assertFalse(res_zero.valid)
        self.assertEqual(res_zero.error_step, 0)
        # 5 - 8 < 0 -> must fail
        res_neg = verify_program(p, [["-", 0, 2, 3]])
        self.assertFalse(res_neg.valid)
        self.assertEqual(res_neg.error_step, 0)
        # 8 - 5 == 3 -> valid
        res_ok = verify_program(p, [["-", 2, 0, 3]])
        self.assertTrue(res_ok.valid, res_ok.error)

    def test_division_remainder_rejected_and_exact_accepted(self) -> None:
        p = Puzzle("t4", starting_values=(10, 3, 2), targets=(5,), value_limit=100)
        res_bad = verify_program(p, [["/", 0, 1, 3]])
        self.assertFalse(res_bad.valid)
        self.assertEqual(res_bad.error_step, 0)

        res_ok = verify_program(p, [["/", 0, 2, 3]])
        self.assertTrue(res_ok.valid, res_ok.error)

    def test_overflow_above_value_limit_and_64bit_multiplication(self) -> None:
        limit = 10**18
        p = Puzzle("t5", starting_values=(10**10, 10**9), targets=(10**10,), value_limit=limit)
        # 10^10 * 10^9 = 10^19 > 10^18 -> must fail!
        res_over = verify_program(p, [["*", 0, 1, 2]])
        self.assertFalse(res_over.valid)
        self.assertEqual(res_over.error_step, 0)

        # Product > 2^64 (e.g. 10^18 * 10^18 = 10^36) must still fail, never wrap around!
        p2 = Puzzle("t5b", starting_values=(limit,), targets=(limit,), value_limit=limit)
        res_huge = verify_program(p2, [["*", 0, 0, 1]])
        self.assertFalse(res_huge.valid)

        # Addition overflow: limit + 1 > limit
        p3 = Puzzle("t5c", starting_values=(limit, 1), targets=(limit,), value_limit=limit)
        res_add = verify_program(p3, [["+", 0, 1, 2]])
        self.assertFalse(res_add.valid)

    def test_undefined_source_register_rejected(self) -> None:
        p = Puzzle("t6", starting_values=(2,), targets=(4,), value_limit=100)
        res = verify_program(p, [["+", 0, 1, 2]])
        self.assertFalse(res.valid)
        self.assertIn("undefined", res.error or "")

    def test_register_bounds_and_non_int_types_rejected(self) -> None:
        p = Puzzle("t7", starting_values=(2,), targets=(4,), value_limit=100, registers=48)
        for bad_prog in [
            [["+", 0, 0, 48]],
            [["+", -1, 0, 1]],
            [["+", 0, 48, 1]],
            [["+", True, 0, 1]],
            [["+", 0.0, 0, 1]],
            [["^", 0, 0, 1]],
            [["+", 0, 0]],
            "not json",
        ]:
            res = verify_program(p, bad_prog)
            self.assertFalse(res.valid, f"Should reject {bad_prog!r}")

        # Register 47 is valid
        res_47 = verify_program(p, [["+", 0, 0, 47]])
        self.assertTrue(res_47.valid, res_47.error)
        self.assertEqual(res_47.max_reg_index, 47)

    def test_instruction_length_and_byte_limits(self) -> None:
        p = Puzzle("t8", starting_values=(1,), targets=(1,), value_limit=10**9)
        too_long = [["/", 0, 0, 0]] * (MAX_INSTRUCTIONS + 1)
        res_len = verify_program(p, too_long)
        self.assertFalse(res_len.valid)
        self.assertIn("4096", res_len.error or "")

        # Byte limit check even with valid <= 4096 instructions (padded whitespace)
        padded = " " * (MAX_PROGRAM_BYTES + 1) + "[]"
        res_bytes = verify_program(p, padded)
        self.assertFalse(res_bytes.valid)
        self.assertIn("131072", res_bytes.error or "")

    def test_peak_live_regs_and_dead_ops(self) -> None:
        # reg[0]=2, reg[1]=3.
        # step 0: r2 = r0 + r1 = 5 (target 5); r0 and r1 both stay live -> write width = 3!
        # step 1: r3 = r0 * r1 = 6 (dead non-target op, never read)
        # step 2: r4 = r0 + r1 = 5 (wait: r0, r1 read; let's make r4 = r0 * r0 = 4, target 4)
        p = Puzzle("t9", starting_values=(2, 3), targets=(5, 4), value_limit=100)
        prog = [
            ["+", 0, 1, 2],  # covers target 5; r0 still live after; r2 dead after -> write_width=2 (r0, r2)
            ["*", 0, 1, 3],  # dead non-target op (6)
            ["*", 0, 0, 4],  # covers target 4
        ]
        res = verify_program(p, prog)
        self.assertTrue(res.valid, res.error)
        self.assertEqual(res.dead_non_target_ops, 1)
        # Wait: at step 0, live_after = {0, 1}, d=2 not in live_after -> write_width = 3!
        self.assertEqual(res.peak_live_regs, 3)

    def test_csv_verification_strictness(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            puz_csv = td_path / "puzzles.csv"
            with open(puz_csv, "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(["id", "starting_values", "targets", "value_limit", "registers"])
                w.writerow(["p1", "[2, 3]", "[5]", "100", "48"])
                w.writerow(["p2", "[4]", "[16]", "100", "48"])

            # Valid CSV
            sub_ok = td_path / "ok.csv"
            with open(sub_ok, "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(["id", "program"])
                w.writerow(["p1", json.dumps([["+", 0, 1, 2]], separators=(",", ":"))])
                w.writerow(["p2", json.dumps([["*", 0, 0, 1]], separators=(",", ":"))])
            r_ok = verify_submission_csv(sub_ok, puz_csv)
            self.assertTrue(r_ok.valid, r_ok.errors)
            self.assertEqual(r_ok.total_score, 2)
            self.assertEqual(r_ok.valid_count, 2)

            # Wrong header
            sub_bad_hdr = td_path / "bad_hdr.csv"
            with open(sub_bad_hdr, "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(["puzzle_id", "program"])
                w.writerow(["p1", '[["+",0,1,2]]'])
                w.writerow(["p2", '[["*",0,0,1]]'])
            self.assertFalse(verify_submission_csv(sub_bad_hdr, puz_csv).valid)

            # Missing ID (zero partial credit)
            sub_missing = td_path / "missing.csv"
            with open(sub_missing, "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(["id", "program"])
                w.writerow(["p1", '[["+",0,1,2]]'])
            r_miss = verify_submission_csv(sub_missing, puz_csv)
            self.assertFalse(r_miss.valid)

            # Duplicate ID
            sub_dup = td_path / "dup.csv"
            with open(sub_dup, "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(["id", "program"])
                w.writerow(["p1", '[["+",0,1,2]]'])
                w.writerow(["p1", '[["+",0,1,2]]'])
                w.writerow(["p2", '[["*",0,0,1]]'])
            self.assertFalse(verify_submission_csv(sub_dup, puz_csv).valid)


if __name__ == "__main__":
    unittest.main()
