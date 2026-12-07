"""Unit tests for src/wandb_logger.py (offline, no network calls)."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from src.wandb_logger import flatten_eval_metrics, is_wandb_enabled, load_wandb_env


class TestWandbLogger(unittest.TestCase):
    def test_load_env_never_exposes_key_and_respects_disable(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            env_f = Path(td) / ".env"
            env_f.write_text(
                "WANDB_API_KEY=dummy_test_key_12345\n"
                "WANDB_PROJECT=test_proj\n"
                "WANDB_ENTITY=test_ent\n",
                encoding="utf-8",
            )
            with mock.patch.dict(os.environ, {}, clear=True):
                info = load_wandb_env(env_path=env_f)
                self.assertEqual(info["project"], "test_proj")
                self.assertEqual(info["entity"], "test_ent")
                self.assertTrue(info["has_api_key"])
                self.assertNotIn("WANDB_API_KEY", info)
                # Default under unittest is disabled unless explicitly enabled
                self.assertFalse(is_wandb_enabled(explicit=None, env_path=env_f))
                self.assertTrue(is_wandb_enabled(explicit=True, env_path=env_f))
                self.assertFalse(is_wandb_enabled(explicit=False, env_path=env_f))

    def test_flatten_eval_metrics(self) -> None:
        rep = {
            "suite": "scored",
            "candidate": "submissions/test.csv",
            "all_valid": True,
            "overall": {
                "total_ops": 151015,
                "valid": 1000,
                "expected": 1000,
                "ops_per_target": 5.6135,
                "peak_live_48_count": 147,
                "vs_store": {"overlap": 1000, "delta": -879, "net_merge_delta": -879, "improved": 311},
                "vs_sample_baseline": {"delta": -1339364, "ratio": 0.1013},
            },
            "external_benchmarks": {
                "delta_vs_public_frontier": 25883,
                "delta_vs_lb_top1": 28419,
                "gap_above_LB_C": 124117,
            },
            "by_family": {
                "shared": {
                    "total_ops": 30012,
                    "ops_per_target": 3.957,
                    "peak_live_48_count": 0,
                    "valid": 281,
                    "vs_store": {"delta": -535},
                }
            },
            "by_ceiling_band": {
                "<=0.5": {"total_ops": 75382, "ops_per_target": 5.021, "peak_live_48_count": 39, "valid": 564, "vs_store": {"delta": -439}},
                ">0.9": {"total_ops": 41625, "ops_per_target": 8.280, "peak_live_48_count": 90, "valid": 174, "vs_store": {"delta": -273}},
            },
        }
        m = flatten_eval_metrics(rep)
        self.assertEqual(m["eval/total_ops"], 151015)
        self.assertEqual(m["eval/vs_store_net_merge_delta"], -879)
        self.assertEqual(m["eval/delta_vs_lb_top1"], 28419)
        self.assertEqual(m["family/shared/total_ops"], 30012)
        self.assertEqual(m["ceiling/le_0p5/total_ops"], 75382)
        self.assertEqual(m["ceiling/gt_0p9/total_ops"], 41625)


if __name__ == "__main__":
    unittest.main()
