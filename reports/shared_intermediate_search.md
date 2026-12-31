# Can two outputs pay for a shared intermediate?

The [search protocol](../kaggle_ops/shared_support/PLAN.md) asks whether allowing a
temporary input that cannot directly help any old output leads to a shorter legal
program. The control requires both inputs to have an immediate use. The expanded
search adds the remaining tuples on **the same requests**. A solution found in
both classes is not evidence for relaxing the rule. The shared enumeration is
not a speed comparison.

## Measurement

The reference uses **123,592 instructions**. A success needs at most 123,591
across all 1,000 distinct scored puzzles, all 26,902 targets, no longer rows,
no verifier errors and at most 48 live registers. Arithmetic must be positive,
within bounds and exact, including divisions. Preserve transient targets and
all readers. Count actual instructions in a legal placement, not graph costs.
Do not count earlier portfolio improvements or synthetic examples.

With an authorized copy of the competition puzzles and the exact external
portfolio, run the [unchanged verifier](../src/verifier.py) in a fresh process:

```sh
nice -n 15 python -B -m src.verifier \
  --puzzles "$PUZZLES" --submission "$REFERENCE" --json
```

For the candidate change only `"$REFERENCE"` to `"$OUT/scratch.csv"`.
Verify every returned program before selection. Keep at most one strict
improvement per puzzle. Preserve the original cells on ties and all untouched
rows, and reconcile the full score with the sum of verified row savings.

| Input | SHA-256 |
|---|---|
| Puzzle CSV | `b0c70d849eca078a0e1cf9a4f7b47fd40b7435663f6f84de6725f84724500428` |
| Reference CSV | `6d14c6e08bb05d4e55b17a354ad843f35a86c3babd7b8c51b527b90ea3dc44d0` |
| Row credits | `abf16c9590ac690744ef6f900b33a45d8c4df3d4bb10d4fd38465e38da2d252f` |
| Verifier | `2cf5ee4714c714319e1f2f06c5bd36c0989a48fe0f5e14a496cd9906bf647106` |

The competition inputs, reference, row credits, generated programs and raw
traces are not distributed. A different portfolio with the same total is not
an exact reproduction.

## Decision rule

Count pairs, payable requests, attempts, joins, reader-safe savings, placements
and verified instructions by class. Report truncation, the first failed gate,
per-case distribution, elapsed time and resource limits including the pilot.
A completed panel without a new verified expanded-only saving falsifies the
prediction for this bounded search, not all possible intermediate values.
A failed control, interrupted trial or incomplete verification is inconclusive,
not a measured tie. A single valid saving improves the portfolio but does not
establish general superiority.
