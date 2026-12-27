# Can annealing recover the cost of a longer start?

**No improvement in this screen.** On 12 puzzles × three seeds, the submitted
start (A) tied its reference in all 36 walks. A verified older start (B)
improved on itself 16 times. Even taking its best of three, B finished
4–55 writes behind A per puzzle. Across repeated trials B recovered 75 of
720 extra writes: three at initialization, 72 in search. These are trial
counts, not portfolio savings. The strict-only union was byte-identical
to the reference: 123,687 writes, 1,000 valid rows, peak 48, no regressions.
This was a scratch replay, not a new submission.

## Paired design

The hypothesis, inspired by [this public discussion](https://www.kaggle.com/competitions/santa-2026/discussion/772824),
was that a longer start with different helpers could reach a better basin.
`panel.py` selects one 10–30% longer row from eight historical snapshots.
It prefers unique helpers on both sides, then lower helper Jaccard overlap,
shorter length and filename. Starts and targets are excluded from helper sets.
The long group was enriched for known gaps, not a randomized length contrast.
Twelve holdouts were reserved and not searched.

The same single-island v11 moves, hard register limit and 60 s budget applied
to each arm. Each one-thread child received just one verified program. The
endpoint patch records the final state before best-state polishing; selection
uses verified best returns, never estimated cost. A synthetic removable write
and a minimal case checked initialization. Two historical controls tested
replay only. Two A/A pairs tied on length; wall-clock walks need not take
identical paths. All 36 pairs retained distinct helpers after initialization
(median Jaccard 0.0063), but none qualified for confirmation.

## Private prerequisites

- Requires the TriWalk v11 and D3 headers in the CPU search changes
  (research/cpu-search-waves-29-52). `panel.py` names the frozen reference,
  older baseline, eight snapshots, puzzle data and Wave 42/48/55 metadata.
  It writes the selection, warm starts and manifest under `runs/wave62_fresh/`.
  Do not use an existing run directory. Keep Python assertions enabled.
- In a separate private worker bundle with the same repository layout, apply
  `git apply kaggle_ops/wave62_fresh/endpoint.diff` from the root. Leave
  the analysis checkout unpatched. Copy `fresh.cpp`, `worker.py`,
  `verify62.py`, `manifest.json` and `warm.csv` to the worker root.
  `checks.json` maps each staged input and source path relative to that
  root to its SHA-256, including the patched engine but not the checks file.
- `worker.py` expects `SANTA_WORK_DIR`, `SANTA_OUTPUT_DIR`, `SANTA_PUZZLES_CSV`,
  `OMP_NUM_THREADS=1`, `E01_START` (monotonic), `E01_UTC` (Unix seconds)
  and `E01_EXPIRY` (deadline, at most an hour later). Use four isolated CPU
  lanes with a C++20/OpenMP compiler. Outputs include private programs.
- `audit.py` expects the worker outputs and CPU wrapper's `shard_00_summary.json`
  under the run's `outputs/`, and a run-local `provenance.json` with
  `engine_before` (original header SHA-256), `bundle` (worker bundle SHA-256)
  and `sources` (relative file names under this source directory mapped to
  SHA-256). Verify the reference and `scratch_union.csv` separately with
  `src.verifier`, saving their JSON as `baseline.json` and `score_union.json`
  in the run directory before `findings.py`. These checks target the original
  frozen cohort, not arbitrary replacement data.

The submitted starts and historical before controls came from
[goodpjw2008](https://www.kaggle.com/code/goodpjw2008/santa-2026-gap-guided-gpu-rebuild-lb-123-757);
the historical after controls came from
[ozertuu v335](https://www.kaggle.com/datasets/ozertuu/santa-2026-sota-portfolio-programs/versions/335)
(Apache 2.0). No portfolio, competition records, downloaded code or worker
deployment files are distributed here.
