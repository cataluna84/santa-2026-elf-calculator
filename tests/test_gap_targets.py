import csv
import json
import tempfile
import unittest
from pathlib import Path

from src.gap_targets import gap_targets, main, published_lengths, submission_lengths


class GapTargetsTest(unittest.TestCase):
    def test_ranks_only_provably_shorter(self):
        ours = {"a": 10, "b": 7, "c": 5}
        pubs = [{"a": 9, "b": 7}, {"a": 8, "c": 6}]
        self.assertEqual(gap_targets(ours, pubs), [{"id": "a", "ours": 10, "best": 8, "gap": 2}])

    def test_readers_accept_len_or_length_columns(self):
        with tempfile.TemporaryDirectory() as d:
            sub, l1, l2 = Path(d, "s.csv"), Path(d, "l1.csv"), Path(d, "l2.csv")
            with open(sub, "w", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(["id", "program"])
                w.writerow(["x", json.dumps([["+", 0, 1, 2]] * 3)])
            l1.write_text("id,len\nx,2\n")
            l2.write_text("id,length\nx,1\n")
            self.assertEqual(submission_lengths(sub), {"x": 3})
            rows = gap_targets(submission_lengths(sub), [published_lengths(l1), published_lengths(l2)])
            self.assertEqual(rows[0]["gap"], 2)

    def test_ids_only_fails_when_no_gap(self):
        with tempfile.TemporaryDirectory() as d:
            sub, l1 = Path(d, "s.csv"), Path(d, "l.csv")
            sub.write_text('id,program\nx,"[[""+"",0,1,2]]"\n')
            l1.write_text("id,length\nx,1\n")
            self.assertEqual(main(["--submission", str(sub), "--lengths", str(l1), "--ids-only"]), 1)


if __name__ == "__main__":
    unittest.main()
