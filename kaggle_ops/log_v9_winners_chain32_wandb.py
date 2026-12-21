#!/usr/bin/env python3
"""TASK-123: verify the monotone 32-puzzle winners-chain32 CSV via src.eval_bench and log
it to W&B (run name EXP-117_v9_winners_chain32, group wave21-v9-harvest), capturing the URL.

Writes:
  - runs/kaggle_v9_winners_chain32/eval_32.json (eval_bench report)
  - runs/kaggle_v9_winners_chain32/wandb_url.txt (W&B run URL)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path("/home/cataluna84/Documents/Workspace/santa_2026_kaggle")
sys.path.insert(0, str(REPO))

from src.eval_bench import evaluate_suite, format_report
from src.wandb_logger import log_eval_report

RUN_DIR = REPO / "runs/kaggle_v9_winners_chain32"
CANDIDATE = RUN_DIR / "v9_winners_chain32_best.csv"
EVAL_JSON = RUN_DIR / "eval_32.json"
WANDB_URL_TXT = RUN_DIR / "wandb_url.txt"


def main() -> int:
    rep = evaluate_suite(
        candidate=str(CANDIDATE),
        suite="scored",
        puzzles_csv=REPO / "data/puzzles.csv",
        practice_csv=REPO / "data/practice_puzzles.csv",
        metadata_json=REPO / "benchmarks/scored_metadata.json",
        dev40_json=REPO / "benchmarks/dev40.json",
        store_dir=REPO / "store",
    )
    EVAL_JSON.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(format_report(rep))

    fin = {}
    fin_path = RUN_DIR / "finalize_summary.json"
    if fin_path.is_file():
        fin = json.loads(fin_path.read_text(encoding="utf-8"))

    url = log_eval_report(
        rep,
        # explicit=True: numpy (via src.eval_bench) imports unittest, which would
        # otherwise be misdetected as a test run and silently disable logging.
        explicit=True,
        run_name="EXP-117_v9_winners_chain32",
        group="wave21-v9-harvest",
        tags=["wave21", "winners_chain32", "chain_hop", "pk48"],
        extra_config={
            "task": "TASK-123",
            "cohort_size": 32,
            "stage1_sec_per_puzzle": 15,
            "stage1_pk48_sec_per_lineage": 60,
            "stage2_sec_per_puzzle": 420,
            "init_head_ops": 138996,
            "delta_ops": fin.get("delta_ops"),
            "improved_puzzles": fin.get("improved_len_puzzles"),
            "lower_peak_ties": fin.get("tied_len_lower_peak_puzzles"),
            "pk48_delta": fin.get("pk48_delta"),
        },
    )
    if url:
        WANDB_URL_TXT.write_text(url + "\n", encoding="utf-8")
        print(f"WANDB_URL={url}")
    else:
        print("WANDB_URL=none (logging disabled or failed)")
        return 1

    if rep["all_valid"]:
        return 0
    if rep["error_count"] == 0 and rep["overall"]["valid"] > 0:
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
