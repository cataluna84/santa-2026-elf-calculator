# Ten bounded search and placement experiments

**No generated improvement over the frozen 123,757-write baseline.**
Six retained portfolios tied it; four screens produced no candidate to score.
The comparison uses the original verifier and a 48-register limit. The
separate 123,687 public portfolio is not a result of these experiments.

## Recorded observations

1. **Two-branch joins** (`wave55_rtx`). All 1,076 signed directions on
   three unfinished cuts were checked. None matched.
2. **Divergent starts** (`wave55_cloud`). Two T4s walked 12 equal-cost
   pairs. All 24 returns and 6,889 neutral moves verified; each arm ended
   at 2,202 writes with no strict proposal.
3. **Shared operands** (`wave55_rtx_joint`). Nine of 41 paired cuts on
   22 puzzles yielded 183 combinations, all too costly. A dense product
   exceeded the initial safety bound. The second pass used bounded stripes,
   retaining only completed cuts; the third checked the compact reserve.
4. **Three targets** (`wave55_rtx_triple`). Among 36,429 combinations
   on 12 cuts, the best two on 0936 tied. Sharing did not shorten either.
5. **Helper deletion** (`wave55_rtx_delete`). None of 2,097 deletions
   across seven original and eight alternative programs restored every
   target. Individual equations can still form dependency cycles.
6. **Mixed parents** (`wave56_mixed`). Neither 380,881 donor graphs nor
   65,657 of 2,989,193 eligible repair contexts yielded a strict repair.
   The planted 8-to-7 control passed and pinning its upstream target
   blocked the saving. Diagnostic recipe switches were connected ties
   on 0964, while neutral single switches could not link the 0016 parents.
7. **Reversed dependencies** (`wave55_target_roles`, `wave55_rtx_direction`).
   Of 43 unambiguous historical shortenings, seven reversed a target
   dependency. After correcting a masked synthetic control, the arithmetic
   gate found 72 forward and 384 reverse combinations. All 32 sampled
   per direction needed a 49th slot in the tested order. No current score.
8. **Duplicate placement** (`wave59_0051_schedule`). After removing a
   duplicate on 0051, only 52 of 16,777,216 subsets were reachable in
   the fixed 106–129 window. No legal order within those boundaries.
9. **Wider boundaries** (`wave60_0051_boundaries`). Three larger windows
   were exhausted; two hit caps. Across 2,454,383 full-graph placement
   attempts the minimum was 49 slots. This is not global infeasibility.
10. **Pressure-aware insertion** (`wave61_pressure`). On the same 456
    historical DAGs the reverse fit count rose from 12 to 100 of 384;
    forward rose from zero to eight of 72. On three current cuts,
    1,895,122 combinations gave 72 ties and no strict graph to schedule.
    The historical export survived a tuple/list error before placement.
    The order-only continuation reused that pinned export once.

The transition diagnosis (`wave55_diagnosis`) found that 39 of those
43 historical differences touched more than three first targets or a
target with later readers. `wave55_recompute` traces repeated values and
live pressure. These are diagnostics, not additional screening trials.

## Source layout and private prerequisites

These are historical research sources, not a deployment pipeline. The PTX
files are hand-written kernels, not compiler output. `prepare.py` copies
the source modules, including the shared helpers in `common/`, to **new**
private `runs/wave*` directories in a separate checkout. It refuses an
existing destination. The two-level directory layout matters for imports,
relative input paths and audit outputs. Keep assertions enabled.

- Supply your own `data/puzzles.csv`, `submissions/frontier_merged_head_20261226.csv`
  and matching historical `submissions/head_current.csv`. The 0051 checks
  and pressure diagnosis additionally compare the independently sourced
  follow-up portfolio. The names and SHA-256 pins in each module identify
  the required private snapshots, manifests, attributed inputs and traces.
  No input data, programs, solver bundles or returned rows are included.
- The two-branch, shared-operand and triple screens use `frozen_graph.py`
  from `kaggle_ops/wave49_panel/` on research/cpu-search-waves-29-52.
  The archived and public helpers differ only by a trailing blank line.
  Historical warm starts and cohorts draw on Waves 37–54, including the
  Wave 47 attribution ledger and Wave 48 cohort.
- The guarded GPU experiments use the CUDA Driver API and `nvidia-smi`.
  `SANTA_DEVICE_NAME` must match the single assigned GPU. `SANTA_DEADLINE`
  is the authorized absolute Unix cutoff, also required by the Wave 55
  diagnostics and paired worker. Keep the original affinity, process
  priority, wall-time, memory and thermal checks. The phase-specific
  audits expect captured logs and independent verifier summaries, including
  failed phases of the historical run. They are not generic test suites.
- In `wave55_cloud` and `wave56_mixed`, `stage.stage(username)` builds a
  private local bundle only. The paired worker needs `nvcc` on PATH.
  Workers expect `SANTA_WORK_DIR`, `SANTA_OUTPUT_DIR`, `SANTA_PUZZLES_CSV`
  and a monotonic `W55_START` or `W56_START`. The mixed worker also takes
  `W56_UTC` and `W56_EXPIRY` in Unix seconds. Its panel depends on Wave 55.
- For 0051 the input helper derives `packet()` privately. Each worker
  reads that object from `packet.json` alongside its C++ source, using
  `SANTA_WORK_DIR`, `SANTA_OUTPUT_DIR` and `SANTA_QUEUE_EPOCH` (Unix seconds).
  Neither a puzzle nor a generated script is embedded.

## Attribution

Public ideas: [jone520, shared values](https://www.kaggle.com/datasets/jone520/santa-2026-123731-programs-and-search-source),
[kmmmvs, target removal](https://www.kaggle.com/datasets/kmmmvs/santa-2026-improver-programs)
and [rosswade, GPU matching](https://www.kaggle.com/datasets/rosswade/santa-2026-elf-calculator-proved).
The paired panel used our own returns and previously verified public rows
from goodpjw2008/santa-2026-gap-guided-gpu-rebuild-lb-123-757,
gamerdsinghvi/santa-2026-125020-programs,
georgymamarin/santa-2026-two-program-lineages,
aristophanivan/santa-2026-slowcool-124153 and
hillsidecollective/hillside-santa-2026-frontier.
Retain the input ledger and upstream notices (Apache 2.0, CC0 where
specified, and the per-source terms of the lineage collection). No
third-party implementation or competition row is redistributed here.
