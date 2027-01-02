# Public frontier learnings (Santa 2026, 2027-01-02)

## Where the competition stands

| Reference | Score |
|---|---|
| Public LB #1 | 117,976 |
| Public LB #20 | 120,311 |
| Best public notebook output (`ozertuu/santa-2026-public-frontier-lb-123-242`) | 123,242 |
| Our verified frontier-merge notebook (`cataluna84/santa-2026-verified-frontier-merge`, v1) | 123,242 public LB (submission 60836901), 1000/1000 valid |
| Our clean-room head | 134,492 |

Every public notebook in the top 11 replays to 123,242 with 1000/1000 valid programs: each one merges the same
shared public pool. Gold needs about 3,000 fewer instructions than that pool, roughly 2.5%, or about 3
instructions per puzzle.

## Techniques seen in public notebooks, mapped to our engines

| Public technique | Source notebook | Our equivalent | Gap |
|---|---|---|---|
| Triwalk value-set swap / cone rebuild / grow-shrink anneal | banany338, ozertuu | `cpp/triwalk_v9`, `cpp/relwalk` | Same idea |
| Register-aware scheduling of value-set DAG | all | `cpp/pebble_sched`, `cpp/min_peak_sched` | Ours also recomputes values |
| Backward beam (`v=c*f±r`, `v=a±c`) + Belady eviction, multi-order, pair ruin/recreate | alexchilton (Rudolph) | `cpp/struct_solver` (forward) | No backward reduction beam |
| GPU D2 lateral rebuild: drop a large value, rebuild from the 2-step closure, Bloom filter on GPU, exact check on CPU | goodpjw2008 | CUDA D2 / d3mitm | Same idea; needs nvcc on this VM |
| Horner cascade `((s op c) op b) op a` | goodpjw2008 | none | Missing |
| **Gap-guided allocation**: a published per-puzzle length below ours proves a shorter program exists | goodpjw2008 | **new `src/gap_targets.py`** | Added |
| Per-puzzle best-of merge over every replayed source | all | `src/gate_eval.py` | Same idea |

## Gap map

Four public length datasets (tuncaymamedov 123,223; taruki 123,199; yujiyyy 123,429; liyouyi) compared with
the 123,242 pool:

```
python -m src.gap_targets --submission <base.csv> --lengths pub/lengths/*/lengths.csv
44 puzzles, total gap 59
```

Closing every gap still gives only about 123,183, because published lengths are just a few instructions
better. To reach gold, the engines have to find new search wins; merging public work is not enough.

First pass: `relwalk --seconds 60 --threads 4 --kmax 25 --cycle 60` over all 44 gap puzzles, starting
from the 123,242 pool, found 0 wins. The pool programs already sit in deep local minima, so
60 s per puzzle is not enough to beat them.

### Second pass on the T4 GPU (CUDA 12.8, `sm_75`)

| Engine | Puzzles | Budget | Wins |
|---|---:|---|---:|
| `cuda/d3hub_gpu` | 44 gap puzzles | 120 s each | 0 |
| `cpp/relwalk` | 44 gap puzzles | 300 s each, 3 threads | 0 |
| `cpp/triwalk_v9` with all 11 public submissions as `--pool-csvs` | 44 gap puzzles | 120 s each | 0 |
| `cuda/d2_engine` | all 1000 | 4 s each, 2 GiB Bloom | 0 (1000/1000 verified) |
| `cpp/relwalk` | 441 of 956 non-gap puzzles | 20 s each | 0 |

None of our engines beats the 123,242 pool at these budgets. The leaderboard leaders (117,976 to
120,311) have private programs that are about 2.5% shorter. To close that gap we need new search
structure (the backward `c*f±r` beam, Horner cascades), not more time on the current engines.

## Next steps toward gold

1. Give search time to gap puzzles first: `relwalk --ids $(python -m src.gap_targets ... --ids-only)`.
2. Port the backward `c*f±r` reduction beam into `struct_solver` as a recipe generator for `pebble_sched`.
3. Add Horner-cascade candidates to the D2 rebuild kernel.
4. Install the CUDA toolkit in the blueprint; the driver alone is not enough to build the GPU engines.
