"""Tests for src/gate_eval.py on synthetic puzzles."""

from __future__ import annotations

import csv
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from src import gate_eval as G

LIMIT = 10**15
WASTE = ["/", 0, 0, 1]  # always legal: writes 1 to a register that no later step reads


def chain(start, n, step):
    """`n` distinct values from `start`: v, v + step, ... using registers 0 (start), 2 (step), 3."""
    prog = [["+", 0, 0, 3]]
    prog += [["+", 3, 2, 3] for _ in range(n - 1)]
    return prog


def dump(prog):
    return json.dumps(prog, separators=(",", ":"))


def program_csv(programs):
    buf = io.StringIO(newline="")
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(["id", "program"])
    w.writerows((k, dump(v)) for k, v in programs.items())
    return buf.getvalue().encode()


class TestGate(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.puzzles = self.dir / "puzzles.csv"
        n = 60
        # b can be reached by steps of 5 or of 7, with no shared intermediate values.
        self.short = {"a": [["+", 0, 1, 2], ["*", 2, 2, 2]], "b": chain(1000, n, 5)}
        with self.puzzles.open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["id", "starting_values", "targets", "value_limit", "registers"])
            w.writerow(["a", "[3,7]", "[100]", LIMIT, 48])
            w.writerow(["b", "[1000,7,5]", json.dumps([2000 + 5 * (n - 1)]), LIMIT, 48])
        self.parent = {"a": self.short["a"] + [WASTE], "b": self.short["b"] + [WASTE]}
        self.parent_csv = program_csv(self.parent)

    def record(self, pid, prog, **over):
        row = {"id": pid, "length": len(prog), "sha256": G.sha(dump(prog).encode()), "lineage": "cleanroom",
               "author": "me", "source": "unit test", "license": "own", "input_sha256s": G.sha(self.parent_csv)}
        return {**row, **over}

    def lineage(self, *rows):
        buf = io.StringIO(newline="")
        w = csv.DictWriter(buf, G.LINEAGE_FIELDS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
        return buf.getvalue().encode()

    def run_gate(self, changes, *rows, **kw):
        return G.evaluate(self.puzzles, self.parent_csv, program_csv({**self.parent, **changes}),
                          self.lineage(*rows) if rows else None, **kw)

    def assert_only(self, report, component):
        self.assertFalse(report["passed"])
        self.assertEqual([k for k, v in report["components"].items() if v], [component])

    def test_unchanged_set_passes_with_no_saving(self):
        rep = self.run_gate({})
        self.assertTrue(rep["passed"])
        self.assertEqual(rep["delta_ops"], 0)

    def test_honest_saving_passes(self):
        rep = self.run_gate(self.short, *(self.record(p, prog) for p, prog in self.short.items()))
        self.assertTrue(rep["passed"], rep)
        self.assertEqual(rep["delta_ops"], -2)

    def test_changed_row_needs_lineage(self):
        self.assert_only(self.run_gate({"a": self.short["a"]}), "lineage_violations")

    def test_wrong_hash_author_label_and_input_are_rejected(self):
        prog = self.short["a"]
        for over in ({"sha256": "0" * 64}, {"length": 9}, {"author": ""}, {"lineage": "mystery"},
                     {"lineage": "public_apache2", "license": "MIT"}, {"input_sha256s": ""}, {"input_sha256s": "f" * 64}):
            with self.subTest(over):
                self.assert_only(self.run_gate({"a": prog}, self.record("a", prog, **over)), "lineage_violations")

    def test_listed_clean_input_is_accepted(self):
        prog = self.short["a"]
        row = self.record("a", prog, input_sha256s="f" * 64)
        self.assertTrue(self.run_gate({"a": prog}, row, clean_inputs=["f" * 64])["passed"])

    def test_require_cleanroom_rejects_public_label(self):
        prog = self.short["a"]
        row = self.record("a", prog, lineage="public_derived")
        self.assertTrue(self.run_gate({"a": prog}, row)["passed"])
        self.assert_only(self.run_gate({"a": prog}, row, require_cleanroom=True), "lineage_violations")

    def test_regression_hidden_behind_a_saving(self):
        worse = self.parent["b"] + [WASTE]
        short = [["+", 0, 1, 2], ["*", 2, 2, 2]]
        rep = self.run_gate({"a": short, "b": worse}, self.record("a", short), self.record("b", worse))
        self.assert_only(rep, "length_regressions")

    def test_change_without_saving(self):
        same = [["+", 1, 0, 2], ["*", 2, 2, 2], WASTE]
        self.assert_only(self.run_gate({"a": same}, self.record("a", same)), "changed_without_saving")

    def test_invalid_program_reports_no_total(self):
        rep = self.run_gate({"a": [["+", 0, 1, 48]]})
        self.assertFalse(rep["passed"])
        self.assertGreater(rep["components"]["verifier_errors"], 0)
        self.assertIsNone(rep["ops"])

    def test_missing_row(self):
        rep = G.evaluate(self.puzzles, self.parent_csv, program_csv({"a": self.parent["a"]}))
        self.assertGreater(rep["components"]["verifier_errors"], 0)

    def test_public_program_with_renamed_registers_is_caught(self):
        prog = self.short["b"]
        renamed = [[op, *(40 if r == 3 else r for r in (i, j, d))] for op, i, j, d in prog]
        rep = self.run_gate({"b": prog}, self.record("b", prog), public={"b": [dump(renamed)]})
        self.assert_only(rep, "lineage_violations")

    def test_public_overlap_counts_only_when_above_the_parent(self):
        puzzle = G.verifier.load_puzzles(self.puzzles)["b"]
        mine = self.short["b"]
        public = mine[:-6] + [["+", 2, 2, 4]] + [["+", 3, 4, 3]] * 3
        unrelated = [["+", 0, 0, 3]] + [["+", 3, 1, 3]] * 40
        self.assertIn("shared with a public program", G.public_match(puzzle, dump(mine), dump(unrelated), [dump(public)]))
        self.assertIsNone(G.public_match(puzzle, dump(mine), dump(self.parent["b"]), [dump(public)]))
        self.assertIsNone(G.public_match(puzzle, dump(mine), dump(unrelated), [dump(unrelated)]))

    def test_invalid_parent_cannot_be_checked(self):
        with self.assertRaises(G.GateError):
            G.evaluate(self.puzzles, program_csv({"a": self.parent["a"]}), self.parent_csv)

    def test_command_line_exit_codes(self):
        parent, good, lineage = self.dir / "p.csv", self.dir / "c.csv", self.dir / "l.csv"
        parent.write_bytes(self.parent_csv)
        good.write_bytes(program_csv({**self.parent, "a": self.short["a"]}))
        lineage.write_bytes(self.lineage(self.record("a", self.short["a"])))
        base = ["--puzzles", str(self.puzzles), "--parent", str(parent), "--candidate", str(good)]
        out = self.dir / "report.json"
        with redirect_stdout(io.StringIO()):
            self.assertEqual(G.main([*base, "--lineage", str(lineage), "--out", str(out)]), 0)
            self.assertEqual(G.main(base), 1)
            self.assertEqual(G.main([*base, "--lineage", str(parent)]), 2)
        self.assertEqual(json.loads(out.read_text())["delta_ops"], -1)


if __name__ == "__main__":
    unittest.main()
