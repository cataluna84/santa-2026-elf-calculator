#!/usr/bin/env python3
"""TASK-122: verify the monotone 60-puzzle CSV via src.eval_bench and log it to W&B
(run name EXP-116_v9_tail_sweep60, group wave21-v9-harvest), capturing the run URL.

Writes:
  - runs/kaggle_v9_tail_sweep60/eval_60.json (eval_bench report)
  - runs/kaggle_v9_tail_sweep60/wandb_url.txt (W&B run URL)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path("/home/cataluna84/Documents/Workspace/santa_2026_kaggle")
sys.path.insert(0, str(REPO))

from src.eval_bench import evaluate_suite, format_report
from src.wandb_logger import log_eval_report

RUN_DIR = REPO / "runs/kaggle_v9_tail_sweep60"
CANDIDATE = RUN_DIR / "v9_tail_sweep60_best.csv"
EVAL_JSON = RUN_DIR / "eval_60.json"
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

    url = log_eval_report(
        rep,
        run_name="EXP-116_v9_tail_sweep60",
        group="wave21-v9-harvest",
        tags=["wave21", "tail_sweep60", "pk48"],
        extra_config={
            "task": "TASK-122",
            "cohort_size": 60,
            "tier1_raw_tail": 48,
            "tier2_pk48": 12,
            "init_head_ops": 138999,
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
