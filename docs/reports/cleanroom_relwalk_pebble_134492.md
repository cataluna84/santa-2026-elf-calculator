# Clean-Room 134,492: `relwalk`, `pebble_sched` and `early_hub_tail_lns`

The clean-room program set went from **135,665 to 134,492 ops** (−1,173, −0.86%), or 4.9993 ops per target. Two new CPU solvers account for nearly all of it: `relwalk` (−1,006) and `pebble_sched` (−153).

The final set was replayed with `src/verifier.py`: 1,000 of 1,000 puzzles valid, 26,902 targets covered, longest program 301 ops, peak register use 48. It has not been submitted to Kaggle. The earlier clean-room submission scored 138,648. The separate 123,525 leaderboard score came from a public notebook, not these solvers.

Only clean-room programs were used as search inputs. Public programs were read by the acceptance check alone, to reject results that looked too much like one (see [Limits](#limits)).

## Results

| Ops | Change | Puzzles shortened | What produced it |
|---:|---:|---:|---|
| 135,665 | | | Starting point |
| 135,664 | −1 | 1 | Cone and hub rebuild on GPU |
| 135,661 | −3 | 2 | `early_hub_tail_lns` |
| 135,238 | −423 | 169 | `relwalk` on the first half of the shared-factor puzzles |
| 135,233 | −5 | 4 | Distance-3 hub search on GPU (`d3hub`) |
| 134,821 | −412 | 197 | `relwalk` on the second half plus a second pass (−408), `d3hub` (−4) |
| **134,492** | −329 | 170 | `pebble_sched` (−153), `relwalk` (−175), `d3hub` (−1) |

The two GPU searches are not part of this change.

| Family | 135,665 set | 134,492 set | Change |
|---|---:|---:|---:|
| `multiplicative` | 20,709 | 20,225 | −484 |
| `shared` | 27,862 | 27,460 | −402 |
| `independent` | 48,507 | 48,354 | −153 |
| `mixed` | 38,530 | 38,396 | −134 |
| `tiny` | 57 | 57 | 0 |

The last step, by source. Each puzzle is credited to the source of its shortest program:

| Source | Puzzles run | Puzzles credited | Ops saved |
|---|---:|---:|---:|
| `pebble_sched` on `independent` | 242 | 42 | 146 |
| `relwalk` on `mixed`, 45 s each | 232 | 89 | 120 |
| `relwalk` on the 100 longest `shared` and `multiplicative`, 60 s each | 100 | 34 | 55 |
| Shorter programs that needed over 48 registers, fitted by `pebble_sched` | 4 | 4 | 7 |
| `d3hub` directly | 24 | 1 | 1 |

## `relwalk`: a local search that never breaks the program

Source: `cpp/relwalk/`.

The earlier hub search (`cpp/sm_hub_lns/`) removed a value many others depend on, then tried to rebuild the affected targets. In our runs, 0 of 6,296 of those rebuilds completed. Removing a hub also removed the intermediate values that the rebuild needed.

`relwalk` avoids the broken state:

- **State.** A program is a set of values. For every value it stores all pairs already in the set that produce it with one operation. The set is valid when every value can be reached from the starting values.
- **Moves.** Drop one or two values and repair the set with at most the same number of new ones, or insert a value that many others could use and drop what becomes redundant.
- **Heat cycles.** `--kmax` lets the set grow by a number of surplus values, then shrinks it again. The best setting we tried was `--kmax 25 --cycle 60`. It improved all 6 puzzles of the schedule test.
- **Scheduling.** Each shorter set goes through `cpp/scheduler/` and the C++ verifier. A result is kept only if it fits in the register limit.
- **`--wide-dir`** saves shorter sets that did not fit, so that `pebble_sched` can try them.

## `pebble_sched`: scheduling with recomputation

Source: `cpp/pebble_sched/`.

Some programs compute a value twice because holding it would take a 49th register. In the 134,821 set, 28 `independent` programs carried 138 such extra operations. `pebble_jobs.py overhead` lists them.

`pebble_sched` anneals three things together under the register limit: the instruction order, which recipe produces each value, and which values to compute again. It can also regroup a chain, turning `(x·z)·w` into `z·(x·w)`. The length stays the same, but the new intermediate value is sometimes one the program already has, which saves an operation.

- 27 of the 28 programs improved, by 127 ops in total at 90 s each.
- On the other 214 `independent` programs, 15 improved by 16 ops at only 5 s each.
- Regrouping helped: 47 ops saved with it and 32 without, on 6 programs at 20 s with one seed.
- The 134,492 set still has 39 recomputed operations.

## `early_hub_tail_lns`: rebuilding a cluster of targets

Source: `cpp/early_hub_tail_lns/`. It reuses the scheduler headers in `cpp/min_peak_sched/`.

- **`--arm tail`** keeps the ancestors of 40–70% of the early hubs and rebuilds every target. This did not work: rebuilt programs were 15–17% longer than the original.
- **`--arm region`** rebuilds only the values used by one connected cluster of targets. It often matches the original length but mostly finds the same program again.
- **`--arm local`** is the matched control, limited to windows of 10 values.
- **`--arm mix`** alternates them. It shortened 2 of the 27 clean-room puzzles it reached (`scored_0198` by 2, `scored_0328` by 1). The screen was cut short with 18 puzzles still to run.

## Limits

- **Mostly one seed.** Most puzzles got one `relwalk` run of 45–60 s. We did not measure how much results vary between seeds.
- **Held-back results.** The acceptance check rejects a new program when more than 65% of its intermediate values also appear in a public program. It held back shorter programs for six puzzles: `scored_0323`, `scored_0577`, `scored_0599`, `scored_0718`, `scored_0950` and `scored_0987`. They are not counted above. Near the optimum, independent searches may reach the same values, so the check may reject honest results.
- **Register use is tighter.** 71 programs now peak at exactly 48 registers, up from 47.
- **No optimality claim.** The searches are heuristic.

## Build, test and run

```bash
make -C cpp/relwalk all test
make -C cpp/pebble_sched
make -C cpp/early_hub_tail_lns
python -m unittest tests.test_cleanroom_engines -v
```

The Python tests run all three solvers on a small synthetic puzzle and replay each result through `src/verifier.py`. They need no competition data.

```bash
# relwalk: shorten selected programs
cpp/relwalk/relwalk --puzzles data/puzzles.csv --init programs.csv --ids ID1,ID2 \
    --seconds 60 --threads 4 --kmax 25 --cycle 60 --out wins.csv --log log.jsonl --wide-dir wide/

# pebble_sched: SECONDS THREADS SEED OUTDIR JOB...
python cpp/pebble_sched/pebble_jobs.py job data/puzzles.csv programs.csv ID1 ID1.job
cpp/pebble_sched/pebble_sched 90 4 1 out/ ID1.job
python cpp/pebble_sched/pebble_jobs.py out out/ID1.out

# early_hub_tail_lns
cpp/early_hub_tail_lns/early_hub_tail_lns --puzzles data/puzzles.csv --init programs.csv --ids ID1 \
    --arm mix --seconds 60 --out-jsonl log.jsonl --out-csv out.csv
```

`relwalk` writes only the puzzles it shortened. `out/` and `wide/` must already exist.
