import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from kaggle_ops import run_wave43_joint_basis_d3_pilot16 as pilot


class TestPilotEvidence(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        puzzles = self.root / "synthetic.csv"
        cfg = patch.multiple(pilot, RUN_DIR=self.root, PUZZLES_CSV=puzzles)
        cfg.start()
        self.addCleanup(cfg.stop)
        with puzzles.open("w", newline="") as f:
            rows = csv.writer(f)
            rows.writerow(("id", "starting_values", "targets", "value_limit", "registers"))
            for pid in pilot.PILOT16_IDS:
                rows.writerow((pid, "[2]", "[4]", 100, 4))
        self.init = {pid: self.program(11) for pid in pilot.PILOT16_IDS}
        pilot.write_csv_map(self.root / "init_head_16.csv", pilot.PILOT16_IDS, self.init)
        self.shards = [{"shard_index": i, "ordered_ids": pilot.PILOT16_IDS[i::4]} for i in range(4)]
        common = {"batch_id": pilot.BATCH_ID, "backend": "cpu4"}
        self.write("pilot16_plan_cpu4.json", dict(common, shards=self.shards))
        self.write("stage_manifest_cpu4.json", dict(common, kernels=[{"shard_index": i} for i in range(4)]))

    @staticmethod
    def program(length):
        return json.dumps([["+", 0, 0, 1]] * length)

    def write(self, name, obj):
        (self.root / name).write_text(json.dumps(obj))

    def collect(self, saved=(0, 0), fault=None):
        for shard in self.shards:
            i, ids = shard["shard_index"], shard["ordered_ids"]
            prefix = f"shard_{i:02d}"
            folder = self.root / "outputs_cpu4" / prefix
            folder.mkdir(parents=True, exist_ok=True)
            summary = dict(shard_index=i, batch_id=pilot.BATCH_ID + "_cpu4", status="ok",
                           run=dict(returncode=0, timed_out=False))
            records = []
            best = {}
            for pid in ids:
                n = 11 - saved[0 if pid in pilot.IND60_IDS else 1]
                records.append(dict(id=pid, rc=0, timed_out=False, stats={}, init_ops=11, best_ops=n))
                best[pid] = self.program(n)
            telemetry = dict(backend="cpu4", shard_index=i, total_puzzles=4, completed_puzzles=4,
                             per_puzzle=records)
            if i == 3 and fault:
                fault(summary, telemetry, best)
            self.write(folder / f"{prefix}_summary.json", summary)
            self.write(folder / f"{prefix}_solver_telemetry.json", telemetry)
            pilot.write_csv_map(folder / f"{prefix}_best.csv", ids, best)

    def verify(self, decision):
        pilot.verify_outputs("cpu4")
        report = json.loads((self.root / "pilot16_report_cpu4.json").read_text())
        self.assertEqual(report["decision"], decision)
        if decision == "INCOMPLETE":
            self.assertNotIn("total_delta_ops", report)
            self.assertIn("reason", report)
        else:
            self.assertEqual(report["telemetry_summary"]["puzzles_with_telemetry"], 16)
            self.assertEqual(report["verifier"]["valid_count"], 16)

    def test_no_output(self):
        self.verify("INCOMPLETE")
        self.assertFalse((self.root / "pilot16_best_cpu4.csv").exists())

    def test_rolling_checkpoint_cannot_decide(self):
        faults = {
            "build": lambda s, t, b: s.update(status="build_failed"),
            "test": lambda s, t, b: s["run"].update(returncode=1),
            "worker_timeout": lambda s, t, b: s["run"].update(timed_out=True),
            "wall_guard": lambda s, t, b: t.update(completed_puzzles=3, per_puzzle=t["per_puzzle"][:3]),
            "duplicate": lambda s, t, b: t["per_puzzle"][0].update(id=t["per_puzzle"][1]["id"]),
            "foreign_id": lambda s, t, b: t["per_puzzle"][0].update(id=pilot.PILOT16_IDS[0]),
            "failed": lambda s, t, b: t["per_puzzle"][0].update(rc=1),
            "timeout": lambda s, t, b: t["per_puzzle"][0].update(timed_out=True),
            "missing_row": lambda s, t, b: b.popitem(),
            "invalid_row": lambda s, t, b: b.update({next(iter(b)): "[]"}),
        }
        for name, fault in faults.items():
            with self.subTest(name=name):
                self.collect((10, 6), fault)
                self.verify("INCOMPLETE")

    def test_complete_and_repeated_verification(self):
        for saved, decision in [((10, 6), "GO"), ((3, 3), "ITERATE"), ((0, 0), "NO-GO")]:
            self.collect(saved)
            self.verify(decision)
        self.write("outputs_cpu4/shard_01/shard_01_solver_telemetry.json", {})
        self.verify("INCOMPLETE")
