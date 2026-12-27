"""Unit tests for src/store.py and src/eval_bench.py (atomic writes, tie-breaks, round-trip export)."""

from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path

from src.eval_bench import evaluate_suite
from src.store import BestProgramStore, load_candidates_from_path


class TestStoreAndEval(unittest.TestCase):
    def _make_mini_env(self, td: Path) -> tuple[Path, Path, Path]:
        puz_csv = td / "puzzles.csv"
        with open(puz_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["id", "starting_values", "targets", "value_limit", "registers"])
            w.writerow(["scored_0001", "[2, 3]", "[5, 10]", "100", "48"])
            w.writerow(["scored_0002", "[4]", "[16]", "100", "48"])

        prac_csv = td / "practice.csv"
        with open(prac_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(
                [
                    "id",
                    "starting_values",
                    "targets",
                    "value_limit",
                    "registers",
                    "family",
                    "design_tier",
                    "lower_bound",
                ]
            )
            w.writerow(["practice_0001", "[2]", "[8]", "100", "48", "tiny", "easy", "1"])

        store_dir = td / "store"
        return puz_csv, prac_csv, store_dir

    def test_public_source_requires_explicit_tag_and_verification(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            puzzles, practice, folder = self._make_mini_env(Path(td))
            store = BestProgramStore(store_dir=folder, puzzles_csv=puzzles, practice_csv=practice)
            pid = "scored_0001"
            steps = [["+", 0, 1, 2], ["+", 2, 2, 3]]
            for solver, notes in (
                ("external", ""),
                ("own", "kaggle_public"),
                ("public:example", "sample_submission"),
                ("public:example", "scraped"),
            ):
                with self.assertRaises(ValueError):
                    store.ingest_one(pid, steps, solver=solver, notes=notes)
            tag = "public:example"
            self.assertFalse(store.ingest_one(pid, steps[:1], solver=tag).accepted)
            self.assertIsNone(store.get(pid))
            self.assertTrue(store.ingest_one(pid, steps, solver=tag, notes="external").accepted)
            self.assertTrue(store.get(pid)["public_source"])
            self.assertFalse(store.get(pid)["clean_room"])
            self.assertFalse(store.ingest_one(pid, steps, solver="own").accepted)
            self.assertEqual(store.get(pid)["solver"], tag)

    def test_store_strict_improvement_tiebreak_backup_and_roundtrip_export(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            puz_csv, prac_csv, store_dir = self._make_mini_env(td_p)
            store = BestProgramStore(
                store_dir=store_dir, puzzles_csv=puz_csv, practice_csv=prac_csv
            )

            # 1. Invalid candidate must be rejected
            out_bad = store.ingest_one(
                "scored_0001", [["+", 0, 1, 2]], solver="test_solver"
            )  # misses target 10
            self.assertFalse(out_bad.accepted)
            self.assertIsNone(store.get("scored_0001"))

            # 2. Valid 3-op candidate accepted (5, 6 dead, 10)
            prog3 = [["+", 0, 1, 2], ["+", 0, 0, 3], ["+", 2, 2, 4]]
            out1 = store.ingest_one("scored_0001", prog3, solver="solver_a")
            self.assertTrue(out1.accepted)
            self.assertEqual(out1.new_length, 3)
            self.assertTrue(store.get("scored_0001")["clean_room"])
            self.assertFalse(store.get("scored_0001")["public_source"])

            # 3. Worse 4-op candidate rejected
            prog4 = [["+", 0, 1, 2], ["+", 0, 0, 3], ["+", 0, 0, 4], ["+", 2, 2, 5]]
            out_worse = store.ingest_one("scored_0001", prog4, solver="solver_b")
            self.assertFalse(out_worse.accepted)
            self.assertEqual(store.get("scored_0001")["length"], 3)

            # 4. Strictly shorter 2-op candidate with higher peak live regs (3 regs: r0, r1, r2 -> r3)
            # Wait: r2 = r0 + r1 (5), r3 = r2 + r2 (10) -> peak live: step 0 live_before={0,1} (2), live_after={2} (1), write_width=1 -> peak=2!
            # Let's make a 2-op program with peak_live=3 vs peak_live=2!
            # For scored_0001 (sv=[2,3], targets=[5,10]):
            #   prog2_peak3: ["+", 0, 1, 2] (5), ["+", 0, 2, 3]? No 2+5=7.
            #   Actually: ["+", 0, 1, 2] (5), ["*", 0, 2, 3] (2*5=10):
            #     at step 1: live_before={0, 2} (2), write d=3 -> write_width=1
            #     at step 0: live_after={0, 2} -> write d=2 (in live_after), write_width=2, live_before={0,1} -> peak=2.
            #   Compare with: ["+", 0, 1, 0] (r0=5), ["+", 0, 0, 0] (r0=10):
            #     step 1: live_before={0}, write_width=1. step 0: live_after={0}, live_before={0,1} -> peak=2.
            #   Let's force peak=3 on a 3-op program first, then tie-break with peak=2 on a 3-op program!
            #   Wait: let's test tie-break on scored_0001 with length 2 vs length 2? Let's check:
            #   step 0: r2 = r0 + r1 = 5 (target 5)
            #   step 1: r3 = r2 + r2 = 10 (target 10) -> live_after[0]={2}, write_width=1, live_before[0]={0,1} -> peak=2!
            #   Wait: what about ["+", 0, 1, 2], ["*", 0, 2, 3] (r0 stays live across step 0 AND d=2 -> live_after[0]={0,2}, write_width=2).
            #   For peak=3 at length 3: r2=r0+r0(4), r3=r0+r1(5), r4=r3+r3(10) -> step 0: live_after={0,1} (2) and d=2 dead -> write_width=3!
            prog3_p3 = [["+", 0, 0, 2], ["+", 0, 1, 3], ["+", 3, 3, 4]]
            # Reset scored_0001 with a fresh store_dir2 or test tie-break on scored_0002 (sv=[4], targets=[16])!
            # For scored_0002 (sv=[4], targets=[16]):
            #   prog2_p2: ["+", 0, 0, 1] (8), ["+", 0, 1, 2]? No 4+8=12. ["+", 0, 0, 1] (8), ["+", 1, 1, 2] (16) -> peak=1!
            #   prog2_p2_higher: ["+", 0, 0, 1] (8), ["*", 0, 0, 2] (16) -> at step 0: live_after={0}, d=1 not in live_after -> write_width=2!
            out_s2_a = store.ingest_one(
                "scored_0002", [["+", 0, 0, 1], ["*", 0, 0, 2]], solver="solver_a"
            )
            self.assertTrue(out_s2_a.accepted)
            self.assertEqual(out_s2_a.new_length, 2)
            self.assertEqual(out_s2_a.new_peak_live_regs, 2)

            # Equal length (2) with LOWER peak_live_regs (1) MUST win tie-break!
            out_s2_tb = store.ingest_one(
                "scored_0002", [["+", 0, 0, 1], ["+", 1, 1, 2]], solver="solver_tb"
            )
            self.assertTrue(out_s2_tb.accepted)
            self.assertEqual(out_s2_tb.reason, "lower_peak_live_regs")
            self.assertEqual(store.get("scored_0002")["peak_live_regs"], 1)

            # Strictly shorter (1 op) beats 2 ops
            out_s2_best = store.ingest_one(
                "scored_0002", [["*", 0, 0, 1]], solver="solver_best"
            )
            self.assertTrue(out_s2_best.accepted)
            self.assertEqual(out_s2_best.reason, "shorter")
            self.assertEqual(store.get("scored_0002")["length"], 1)

            # Shorter 2-op for scored_0001
            out_s1_best = store.ingest_one(
                "scored_0001", [["+", 0, 1, 2], ["+", 2, 2, 3]], solver="solver_best"
            )
            self.assertTrue(out_s1_best.accepted)
            self.assertEqual(out_s1_best.new_length, 2)

            # Practice puzzle ingestion works too
            out_prac = store.ingest_one(
                "practice_0001", [["+", 0, 0, 1], ["+", 1, 1, 2]], solver="solver_best"
            )
            self.assertTrue(out_prac.accepted)

            # Clean-room policy rejects sample_submission / external tags
            with self.assertRaises(ValueError):
                store.ingest_one(
                    "scored_0001",
                    [["+", 0, 1, 2], ["+", 2, 2, 3]],
                    solver="sample_submission_copy",
                )

            # Provenance log has exact 6 accepted entries
            prov_lines = (store_dir / "provenance.jsonl").read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(prov_lines), 6)

            # Refusal to load sample_submission.csv as clean-room candidate
            fake_sample = td_p / "sample_submission.csv"
            fake_sample.write_text("id,program\nscored_0001,[]\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_candidates_from_path(fake_sample)

            # Backups directory has overwritten entries
            backups = list((store_dir / "backups").glob("overwritten_*.json"))
            self.assertGreaterEqual(len(backups), 3)

            # Full snapshot backup
            snap = store.create_backup("unit_test")
            self.assertTrue(snap.exists())

            # Full round-trip submission export & disk verification
            sub_csv = td_p / "submission.csv"
            exp_res = store.export_submission(sub_csv, require_all_scored=True)
            self.assertTrue(exp_res.valid)
            self.assertEqual(exp_res.total_score, 3)  # 2 + 1
            self.assertEqual(exp_res.valid_count, 2)

            # Directory loader test
            cand_dir = td_p / "cands"
            cand_dir.mkdir()
            (cand_dir / "scored_0001.json").write_text(
                json.dumps([["+", 0, 1, 2], ["+", 2, 2, 3]]), encoding="utf-8"
            )
            loaded = load_candidates_from_path(cand_dir)
            self.assertIn("scored_0001", loaded)

    def test_eval_bench_on_sample_submission_scored_and_dev40_scored(self) -> None:
        ws = Path("/home/cataluna84/Documents/Workspace/santa_2026_kaggle")
        with tempfile.TemporaryDirectory() as empty_store:
            rep = evaluate_suite(
                candidate=str(ws / "data/sample_submission.csv"),
                suite="dev40_scored",
                puzzles_csv=ws / "data/puzzles.csv",
                practice_csv=ws / "data/practice_puzzles.csv",
                metadata_json=ws / "benchmarks/scored_metadata.json",
                dev40_json=ws / "benchmarks/dev40.json",
                store_dir=Path(empty_store),
            )
            self.assertTrue(rep["all_valid"])
            self.assertEqual(rep["overall"]["valid"], 32)
            self.assertEqual(rep["overall"]["total_ops"], 46498)
            self.assertEqual(rep["overall"]["vs_sample_baseline"]["delta"], 0)

    def test_eval_bench_dir_and_vs_store_delta(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            puz_csv, prac_csv, store_dir = self._make_mini_env(td_p)
            store = BestProgramStore(
                store_dir=store_dir, puzzles_csv=puz_csv, practice_csv=prac_csv
            )
            # Put initial 3-op and 2-op solutions in store
            store.ingest_one("scored_0001", [["+", 0, 1, 2], ["+", 0, 0, 3], ["+", 2, 2, 4]], solver="init")
            store.ingest_one("scored_0002", [["+", 0, 0, 1], ["+", 1, 1, 2]], solver="init")

            # Build minimal metadata + dev40 files for mini env
            meta_json = td_p / "meta.json"
            meta_json.write_text(
                json.dumps(
                    {
                        "puzzles": {
                            "scored_0001": {
                                "predicted_family": "mixed",
                                "predicted_tier": "medium",
                                "ceiling_band": "<=0.5",
                                "sample_submission_length": 10,
                            },
                            "scored_0002": {
                                "predicted_family": "shared",
                                "predicted_tier": "medium",
                                "ceiling_band": "<=0.5",
                                "sample_submission_length": 8,
                            },
                        }
                    }
                ),
                encoding="utf-8",
            )
            dev_json = td_p / "dev40.json"
            dev_json.write_text(json.dumps({"puzzles": []}), encoding="utf-8")

            # Candidate dir improves scored_0001 (3->2) and regresses scored_0002 (2->3)
            cdir = td_p / "cand_dir"
            cdir.mkdir()
            (cdir / "scored_0001.json").write_text(
                json.dumps({"id": "scored_0001", "program": [["+", 0, 1, 2], ["+", 2, 2, 3]]}),
                encoding="utf-8",
            )
            (cdir / "scored_0002.json").write_text(
                json.dumps([["+", 0, 0, 1], ["+", 0, 0, 2], ["*", 0, 0, 3]]),
                encoding="utf-8",
            )

            rep = evaluate_suite(
                candidate=str(cdir),
                suite="scored",
                puzzles_csv=puz_csv,
                practice_csv=prac_csv,
                metadata_json=meta_json,
                dev40_json=dev_json,
                store_dir=store_dir,
            )
            self.assertTrue(rep["all_valid"])
            vs = rep["overall"]["vs_store"]
            self.assertEqual(vs["overlap"], 2)
            self.assertEqual(vs["delta"], 0)
            self.assertEqual(vs["net_merge_delta"], -1)
            self.assertEqual(vs["improved"], 1)
            self.assertEqual(vs["regressed"], 1)

            # Evaluate 'store' directly
            rep_store = evaluate_suite(
                candidate="store",
                suite="scored",
                puzzles_csv=puz_csv,
                practice_csv=prac_csv,
                metadata_json=meta_json,
                dev40_json=dev_json,
                store_dir=store_dir,
            )
            self.assertTrue(rep_store["all_valid"])
            self.assertEqual(rep_store["overall"]["total_ops"], 5)


if __name__ == "__main__":
    unittest.main()
