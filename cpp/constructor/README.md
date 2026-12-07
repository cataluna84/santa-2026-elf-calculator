# Clean-Room C++20 Multi-Strategy Constructor (`cpp/constructor`)

100% original, clean-room C++20 arithmetic program constructor for **Kaggle Santa 2026 - The Elf Calculator**. Compiles with zero warnings under `-O3 -march=native -std=c++20 -fopenmp -Wall -Wextra -Wpedantic` using overflow-safe `__uint128_t` arithmetic and an exact built-in replay verifier.

## Architecture

| File | Responsibility |
|---|---|
| `types.hpp` | Core `Instr`, `Puzzle`, overflow-safe `apply_op` (`__uint128_t`), `isqrt_u64`, flat open-addressed `FlatHashMap`, and `BloomFilter`. |
| `io.hpp` | RFC-4180 CSV puzzle loader, compact JSON program serializer, and CSV escaper. |
| `verifier.hpp` | Exact Elf Calculator replay self-verifier checking register initialization, bounds `[1, value_limit]`, exact division, `<= 4,096` instructions, `<= 131,072` bytes, and full target coverage. |
| `tiny_solver.hpp` | Exact optimal bucketed A* BFS solver for `value_limit <= 63` (solves all 16 practice and 16 scored tiny puzzles to proven optimum). |
| `structure.hpp` | Puzzle classifier and structural analyzer: MDL-scored multi-scale hubs (exact pairwise GCDs, shifted ancestors, continued-fraction convergents up to `q <= 128`, `isqrt(T_i)`), shared small multiplicative atoms (`T_i +/- c`), structural parent-child forest, and DFS cluster ordering. |
| `num_theory.hpp` | Exact 64-bit deterministic Miller-Rabin primality test, batched-GCD Brent's Pollard-Rho factorization, and bounded divisor enumeration. |
| `pool_beam.hpp` | Dynamic 48-register `MachineState` with L1/L2 Bloom-filtered live & `P1` caches, reverse beam search over `R` and curated `P1` divisors, `isqrt` splitting for small initial pools, general live affine / shifted-ancestor / rational decompositions, hub+atom seeding (`HubAtomSeeded`), and guaranteed ceiling-safe fallback. |
| `p2_mitm.hpp` | Persistent-kit `P2Table` (`R`, `P1`, `P2`, ~185k entries) with precomputed 64-bit multiply-shift reciprocals (`p1_inv`) and L3-friendly Bloom filter: **P2-Guided Backward Beam** (`V = q * b +/- r`), **Reverse P2 Divisor Scan** (`b in P2`, largest divisors first), **Dual Delta-Chaining** (`prev + (T - prev)` and `(T + prev) - prev`), **Factor-MITM**, and **Hybrid Mixed** (dynamic Pool-Beam prefix + repurposed-register P2-Beam tail). |
| `dag_polish.hpp` | Value-DAG lifting, backward dead-code elimination, duplicate value collapse, iterative helper bypass, exclusive-cone 1-op/2-op shortcutting, register compaction, and strict re-verification. |
| `main.cpp` | OpenMP multi-strategy portfolio driver with per-puzzle time budgets, optional `--save-top-k K` diverse program export for Wave 2 LNS/Triwalk, summary reporting, and `metrics.jsonl` logging. |

## Build

```bash
make -C cpp/constructor clean all
```

Compiler flags: `g++ -O3 -march=native -std=c++20 -fopenmp -Wall -Wextra -Wpedantic` (zero warnings).

## Usage

```bash
./cpp/constructor/constructor \
  --puzzles data/puzzles.csv \
  --out-csv runs/constructor/baseline_v1.csv \
  --out-dir runs/constructor/baseline_v1 \
  --threads 4 \
  --budget-ms 900 \
  --save-top-k 3
```

Options:
- `--puzzles <csv>`: Input puzzles CSV (`practice_puzzles.csv` or `puzzles.csv`).
- `--out-csv <csv>`: Output submission CSV (`id,program`).
- `--out-dir <dir>`: Writes `summary.txt`, `metrics.jsonl`, and (when `--save-top-k > 0`) `top_k.jsonl`.
- `--threads N`: OpenMP worker thread count (default `4`).
- `--budget-ms MS`: Per-puzzle soft portfolio budget in milliseconds (default `600`).
- `--ids id1,id2,...`: Optional comma-separated subset of puzzle IDs.
- `--save-top-k K`: Export up to `K` deduplicated valid programs per puzzle to `<out-dir>/top_k.jsonl`.

## Verified Benchmark Results (`--threads 4 --budget-ms 900 --save-top-k 3`)

All outputs were independently verified with `.venv/bin/python -m src.verifier` and `.venv/bin/python -m src.eval_bench`.

### 1. Practice Suite (`data/practice_puzzles.csv`, 200 puzzles, 5,294 targets)
- **Output**: `runs/constructor/practice_v1.csv` (+ `runs/constructor/practice_v1/{summary.txt,metrics.jsonl,top_k.jsonl}`)
- **Validity**: **200 / 200 VALID** (0 errors, max len `349 / 4,096`, max bytes `5,031 / 131,072`)
- **Total Score**: **35,983 ops** (`6.7969 ops/target`, `5.7981 bank/excess ops/target`)
- **Wall Time**: `75.74 s` (`378.7 ms/puzzle` wall on 4 threads)
- **Register Pressure**: `peak_live == 48` on 17/200 puzzles (median `31.0 / 48`)

| Family | Puzzles | Targets | Total Ops | Ops / Target | Bank / Target | `peak_live == 48` |
|---|---:|---:|---:|---:|---:|---:|
| `tiny` | 16 | 42 | 50 | 1.190 | 0.333 | 0 |
| `multiplicative` | 40 | 1,161 | 4,827 | 4.158 | 3.158 | 0 |
| `shared` | 51 | 1,428 | 7,817 | 5.474 | 4.474 | 0 |
| `mixed` | 48 | 1,356 | 10,957 | 8.080 | 7.080 | 2 |
| `independent` | 45 | 1,307 | 12,332 | 9.435 | 8.435 | 15 |
| **Total** | **200** | **5,294** | **35,983** | **6.797** | **5.798** | **17** |

### 2. Scored Suite (`data/puzzles.csv`, 1,000 puzzles, 26,902 targets)
- **Output**: `runs/constructor/baseline_v1.csv` (+ `runs/constructor/baseline_v1/{summary.txt,metrics.jsonl,top_k.jsonl}`)
- **Validity**: **1,000 / 1,000 VALID** (0 errors, max len `349 / 4,096`, max bytes `5,005 / 131,072`)
- **Total Score**: **177,089 ops** (`6.5827 ops/target`, `5.5829 bank/excess ops/target`)
  - vs `sample_submission.csv` (`1,490,379`): **-1,313,290 ops** (`0.1188x`, 8.42x reduction)
  - `dev40` scored slice (32 puzzles, 802 targets): **5,598 ops** (`6.980 ops/target`) vs sample `46,498` (`57.978 ops/target`)
- **Wall Time**: `355.88 s` (`355.9 ms/puzzle` wall on 4 threads)
- **Register Pressure**: `peak_live == 48` on 89/1,000 puzzles (median `30.0 / 48`)

| Predicted Family | Puzzles | Total Ops | Ops / Target | Bank / Target | `peak_live == 48` |
|---|---:|---:|---:|---:|---:|
| `tiny` | 16 | 57 | 1.267 | 0.356 | 0 |
| `multiplicative` | 229 | 25,916 | 4.278 | 3.278 | 0 |
| `shared` | 281 | 40,406 | 5.327 | 4.327 | 0 |
| `mixed` | 232 | 49,878 | 7.787 | 6.787 | 10 |
| `independent` | 242 | 60,832 | 8.934 | 7.934 | 79 |
| **Total** | **1,000** | **177,089** | **6.583** | **5.583** | **89** |

### Strategy Win Distribution (1,000 Scored Puzzles)
All 13 portfolio strategies win puzzles: `PoolBeam_Min_Cheapest` (323), `PoolBeam_HubAtomSeeded` (166), `P2Beam_Medium_1` (163), `HybridMixed_BeamMedium` (102), `PoolBeam_SmallDense_Cheapest` (74), `PoolBeam_Min_Cluster` (49), `PoolBeam_Min_DeepBeam` (25), `P2Beam_Wide_2` (23), `PoolBeam_StartDerived_Cheapest` (19), `P2Beam_Medium_4` (18), `P2Beam_Compact_3` (17), `ExactTinyBFS` (16), `P2Beam_Medium` (5).

## Wave 2 Handoff & Next Optimization Frontier

1. **Multi-target joint bank synthesis for `independent` & `mixed` tails (62.5% of total ops)**:
   - Currently `P2Beam` builds a fixed 44-register kit (~42 ops) and solves each 60-bit target largely independently (~9.5 ops/target via 2-step `P2` chains + 1-register delta chaining).
   - Replacing the static kit with **joint value-set / Triwalk / LNS optimization** that shares 20–40 bit intermediates across targets (backed by `cpp/scheduler/reg_sched.hpp` to keep `peak_live <= 48`) is the primary lever to cut `independent` from `8.93 -> ~5.5–6.0 ops/t` and `mixed` from `7.79 -> ~5.0–5.5 ops/t`.
2. **Exact LLL/ACD + smooth-shift algebraic seeding for `shared` & `multiplicative`**:
   - Integrating `TASK-3`'s LLL SDA-ACD hub recovery and exact `T_i +/- c` smooth-factor atom trees directly into the C++ seed pool can shave ~1.0–1.5 ops/t off `shared` (`5.33 -> ~4.0`) and `multiplicative` (`4.28 -> ~3.2`).
3. **Top-K warm-start diversity**:
   - Both `runs/constructor/practice_v1/top_k.jsonl` and `runs/constructor/baseline_v1/top_k.jsonl` provide up to 3 distinct verified programs per puzzle (spanning PoolBeam, HubAtomSeeded, HybridMixed, and P2Beam topologies) for Wave 2 LNS/crossover seeding.
