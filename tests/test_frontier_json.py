import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from kaggle_ops.portfolio import scan_public_frontier as scan


class TestJsonRecords(unittest.TestCase):
    first = b'{"id":"scored_0001","program":[["+",0,0,1]]}'
    second = b'{"scored_0002":[["*",0,0,1]]}'

    def extract(self, content, suffix=".jsonl"):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / ("sample" + suffix)
            path.write_bytes(content)
            out, stats = {}, {"rows": 0, "parse_errors": 0}
            scan.extract_from_json(path, out, stats)
            return out, stats

    def test_multiple_records(self):
        out, stats = self.extract(self.first + b"\n" + self.second)
        self.assertEqual(set(out), {"scored_0001", "scored_0002"})
        self.assertEqual(stats, {"rows": 2, "parse_errors": 0})

    def test_invalid_records_do_not_hide_later_rows(self):
        data = b"\n".join([self.first, b"", b"  ", b"{", b"\xff", self.second, self.first])
        out, stats = self.extract(data, ".JSONL")
        self.assertEqual(stats, {"rows": 3, "parse_errors": 2})
        self.assertEqual(len(out["scored_0001"]), 1)
        self.assertIn("scored_0002", out)

    def test_limit_per_record_and_oversize_tail(self):
        limit = len(self.first)
        data = self.first + b"\r\n" + b" " * (limit + 2) + self.first + b"\n" + self.second
        with patch.object(scan, "MAX_CSV_FIELD", limit):
            out, stats = self.extract(data)
            self.assertEqual(stats, {"rows": 2, "parse_errors": 1})
            self.assertEqual(len(out), 2)
            self.assertEqual(self.extract(self.first + b" ", ".json")[0], {})

    def test_pretty_printed_json_is_still_one_document(self):
        data = json.dumps([json.loads(self.first), json.loads(self.second)], indent=2)
        out, stats = self.extract(data.encode(), ".json")
        self.assertEqual(len(out), 2)
        self.assertEqual(stats, {"rows": 2, "parse_errors": 0})
        self.assertEqual(self.extract(self.first + b"\n" + self.second, ".json")[1]["parse_errors"], 1)
        self.assertIn("skipped_no_id_program", self.extract(b"{}\n\n")[1])
