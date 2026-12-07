# BigBank-v2 Benchmark Report (`TASK-17`)

## Summary

Built **BigBank-v2** (`cpp/bigbank/bigbank_v2_index.hpp`, `cpp/bigbank/bigbank_v2_opt.hpp`, `cpp/bigbank/bigbank_v2.cpp`, `cpp/bigbank/test_bigbank_v2.cpp`), a 100% clean-room C++20 CPU solver targeting `40b–60b` `independent` and `mixed` puzzles.

- **Build & Unit Tests**: `make -C cpp/bigbank clean all test` builds all 4 binaries with **0 warnings** (`-O3 -std=c++20 -Wall -Wextra -pthread`) and passes **47/47 unit tests** (`test_bigbank: 22 passed, 0 failed`; `test_bigbank_v2: 25 passed, 0 failed`).
- **Cold Benchmark (`dev40_bbv2_cold.csv`, 10s/puzzle, 4 threads, 40.54s wall)**:
  - **16/16 valid** (`0` errors, `0` fallbacks), **`3,488` ops (`8.634 ops/T`)** across `404` targets (`0.1259x` of Sample #0).
  - `independent` (8 puzzles, 203 T): **`1,861` ops (`9.168 ops/T`)** vs Wave 4 store head `1,713` (`+148`).
  - `mixed` (8 puzzles, 201 T): **`1,627` ops (`8.095 ops/T`)** vs Wave 4 store head `1,363` (`+264`).
- **+ Triwalk v2 15s Polish (`dev40_bbv2_tw15.csv`, 15s/puzzle, 4 threads, 60.56s wall)**:
  - **16/16 valid** (`0` errors), **`3,189` ops (`7.894 ops/T`, `-299` ops vs cold)**, **`net_merge = -8` vs Wave 4 store head** (1 new record: `scored_0661` **`257` vs `265`, `-8` ops**; beats the `0.7–0.9` ceiling band `484` vs `486`, `-2` ops).
  - `independent` (8 puzzles, 203 T): **`1,732` ops (`8.532 ops/T`)** — within **`+19` ops (`+0.094 ops/T`)** of the Wave 4 store head (`1,713`) from a 25s/puzzle cold+polish pipeline.
  - `mixed` (8 puzzles, 201 T): **`1,457` ops (`7.249 ops/T`)** vs Wave 4 store head `1,363` (`+94`).

## Per-Puzzle Results vs Wave 4 Store Head (`dev40_scored`, 16 Puzzles)

| Puzzle | Family | T | Bits | Store Head | BBv2 Cold (10s) | Cold/T | BBv2 + TW15 | TW15/T | TW15 vs Head |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|
| `scored_0255` | independent | 32 | 58–60b | 333 | 352 | 11.00 | 339 | 10.59 | +6 |
| `scored_0610` | independent | 31 | 57–60b | 325 | 341 | 11.00 | 326 | 10.52 | +1 |
| `scored_0661` | independent | 32 | 47–50b | 265 | 285 | 8.91 | **257** | **8.03** | **-8** |
| `scored_0702` | independent | 28 | 47–50b | 233 | 260 | 9.29 | 237 | 8.46 | +4 |
| `scored_0865` | independent | 32 | 47–50b | 265 | 290 | 9.06 | 277 | 8.66 | +12 |
| `scored_0703` | independent | 29 | 37–40b | 192 | 214 | 7.38 | 193 | 6.66 | +1 |
| `scored_0350` | independent | 11 | 28–30b | 59 | 69 | 6.27 | 60 | 5.45 | +1 |
| `scored_0773` | independent | 8 | 28–30b | 41 | 50 | 6.25 | 43 | 5.38 | +2 |
| **Subtotal** | **independent** | **203** | **28–60b** | **1,713** | **1,861** | **9.168** | **1,732** | **8.532** | **+19** |
| `scored_0815` | mixed | 29 | 40–60b | 235 | 278 | 9.59 | 255 | 8.79 | +20 |
| `scored_0939` | mixed | 32 | 38–60b | 264 | 312 | 9.75 | 289 | 9.03 | +25 |
| `scored_0692` | mixed | 31 | 31–59b | 221 | 259 | 8.35 | 227 | 7.32 | +6 |
| `scored_0876` | mixed | 31 | 30–58b | 218 | 265 | 8.55 | 230 | 7.42 | +12 |
| `scored_0531` | mixed | 32 | 26–55b | 205 | 255 | 7.97 | 228 | 7.12 | +23 |
| `scored_0489` | mixed | 29 | 22–40b | 163 | 190 | 6.55 | 169 | 5.83 | +6 |
| `scored_0130` | mixed | 6 | 16–21b | 22 | 27 | 4.50 | 23 | 3.83 | +1 |
| `scored_0221` | mixed | 11 | 17–20b | 35 | 41 | 3.73 | 36 | 3.27 | +1 |
| **Subtotal** | **mixed** | **201** | **16–60b** | **1,363** | **1,627** | **8.095** | **1,457** | **7.249** | **+94** |
| **Total** | **16 puzzles** | **404** | **16–60b** | **3,076** | **3,488** | **8.634** | **3,189** | **7.894** | **+113 (net -8)** |

## Ops/Target by Bit-Width Band

### Combined (All 16 Puzzles)

| Bit-Width Band | Puzzles | Targets | Store Head | BBv2 Cold | BBv2 + TW15 | TW15 vs Head |
|---|---:|---:|---:|---:|---:|---:|
| `<=35b` | 4 | 36 | 157 (4.361/T) | 187 (5.194/T) | 162 (4.500/T) | +5 |
| `40b` (36–45b) | 2 | 58 | 355 (6.121/T) | 404 (6.966/T) | 362 (6.241/T) | +7 |
| `50b` (46–55b) | 4 | 124 | 968 (7.806/T) | 1,090 (8.790/T) | 999 (8.056/T) | +31 |
| `60b` (56–60b) | 6 | 186 | 1,596 (8.581/T) | 1,807 (9.715/T) | 1,666 (8.957/T) | +70 |

### By Family x Bit-Width

| Family | Band | n | T | Head (ops/T) | Cold (ops/T) | TW15 (ops/T) | TW15 vs Head |
|---|---|---:|---:|---:|---:|---:|---:|
| independent | `<=35b` | 2 | 19 | 5.263 | 6.263 | 5.421 | +3 |
| independent | `40b` | 1 | 29 | 6.621 | 7.379 | 6.655 | +1 |
| independent | `50b` | 3 | 92 | 8.293 | 9.076 | 8.380 | +8 |
| independent | `60b` | 2 | 63 | 10.444 | 11.000 | 10.556 | +7 |
| mixed | `<=35b` | 2 | 17 | 3.353 | 4.000 | 3.471 | +2 |
| mixed | `40b` | 1 | 29 | 5.621 | 6.552 | 5.828 | +6 |
| mixed | `50b` | 1 | 32 | 6.406 | 7.969 | 7.125 | +23 |
| mixed | `60b` | 4 | 123 | 7.626 | 9.057 | 8.138 | +63 |

## Architecture & Mechanism Breakdown (Cold, 404 Targets)

Cold BigBank-v2 winning methods across the 404 targets (`FB = 0` fallbacks):

| Method | Targets Won | Share | Description |
|---|---:|---:|---|
| `SortedQR1` | 109 | 27.0% | 1-level `T = x*y ± r` over sorted `U2`/`Ext3` + symmetric `D2*(U2 U Ext3)` MITM |
| `Chained` | 75 | 18.6% | Delta, near-doubling `(2*prev - r)`, sum, and ratio `prev*q ± r` chaining |
| `Horner2L` | 74 | 18.3% | 2-level dynamic-radix Horner `T = q*z ± r` (`z ∈ B ∪ S1`) with recursive `q` closeout |
| `Beam` | 55 | 13.6% | Exact modular-inverse backward beam (`b_rem`, `s1_mod_b`, `d2_mod_b` binary search) |
| `Direct` | 38 | 9.4% | Cost 0–3 direct lookup (`B`, `S1`, `D2`, `Ext3`, dynamic `D3_cat`) & neighbor |
| `ExactDiv / Factored` | 31 | 7.7% | Deterministic Miller-Rabin + Pollard-Rho target factorization (`T = d*q`, `d1*d2*d3`, balanced split) + `T' = d*T` exact quotient |
| `SortedQR2` | 22 | 5.4% | 2-level residual closeout & associative `(base ± u*v) ± r2` |

### Key Algorithmic Engineering Wins
1. **Fast/Full Index Split (`build_core` ~40–60ms vs `build_extended` ~0.4s)**: Moving `s1_mod_b` construction out of `build_core` and precomputing `b_rem[bi][b2]` raised Bank SA throughput 8x (`4–7` -> `38–86` bank evals per 40b–60b puzzle in 10s).
2. **Adaptive-K Bank SA with 8 Multi-Scale Templates**: `PureQuarter`, `PureGapQuarter`, `QuarterCore`, `GapQuarterCore`, `DenseDualZone`, `HeavyMultiAnchor`, `SubThirdMaxD2`, `WideMixed`; exact backward-closure active bank op accounting and low-ref leaf replacement (`|U2|` up to `192k`, `|Ext3|` up to `1.35M`).
3. **Deterministic Pollard-Rho Exact Factor Decomposition (`Path 3b`)**: Precomputes proper divisors once per puzzle (`<0.5ms`), enabling O(1) 2-factor/3-factor `U2`/`Ext3` hits plus balanced `T = q * d` recursive closeout (`ED` jumped from `0` -> `31` targets won, including 5–6 hits each on 60b puzzles `scored_0255`, `scored_0610`, `scored_0939`).
4. **0-Op Intermediate Value Harvesting + Dynamic Target Promotion + Out-of-Order Rolling Pivots**: Redirects `8–30b` intermediate registers computed inside target plans into dead/low-use bank slots for 0 extra ops (`dyn = -4` on `scored_0255` and `scored_0815`, `-3` on `scored_0221`, `-2` on `scored_0702`, `-1` on `scored_0610` and `scored_0773`).
5. **Strong Triwalk v2 Synergy**: Keeping cold solutions compact with non-saturated register profiles (`med peak_live = 46`, only `1/16` at `peak48`) allowed Triwalk v2 (`15s`) to cut `-299` ops (`3,488 -> 3,189`), achieving **`8.532 ops/T` on `independent`** (only `+19` ops behind Wave 4 store head across 203 targets) and setting a new best on `scored_0661` (`257`, `-8` vs head).

## Remaining Gap Analysis & Next Leverage
- **`independent` (`+19` ops across 8 puzzles)**: Nearly at parity with Wave 4 store head (`1,732` vs `1,713`) from just 10s cold + 15s Triwalk; longer Triwalk polish (`30–60s`) or multi-seed BigBank-v2 cold restarts will readily push multiple 50b/60b `independent` puzzles past store head (note `scored_0610` is `+1`, `scored_0703` is `+1`, `scored_0702` is `+4`, `scored_0255` is `+6`).
- **`mixed` (`+94` ops across 8 puzzles)**: The remaining gap concentrates in `50b–60b` mixed puzzles (`scored_0939` `+25`, `scored_0531` `+23`, `scored_0815` `+20`), where ~50% of targets are multi-factor/smooth and optimal store solutions reuse ~90–102 intermediate nodes (vs ~41 in static-bank cold output). Extending BigBank-v2's streaming bank to perform multi-target shared-factor DAG construction before falling back to static-bank synthesis is the highest-leverage next step for `mixed`.

## Deliverables & Verification Commands
- Solver source: `cpp/bigbank/bigbank_v2_index.hpp`, `cpp/bigbank/bigbank_v2_opt.hpp`, `cpp/bigbank/bigbank_v2.cpp`, `cpp/bigbank/test_bigbank_v2.cpp`, `cpp/bigbank/Makefile`
- Cold CSV (verified 16/16): `runs/bigbank/dev40_bbv2_cold.csv`
- +Triwalk v2 15s CSV (verified 16/16): `runs/bigbank/dev40_bbv2_tw15.csv`
- Target ID list: `runs/bigbank/dev40_ind_mix_ids.txt`
- Build & tests: `make -C cpp/bigbank clean all test`
- Verification: `.venv/bin/python -m src.eval_bench --candidate runs/bigbank/dev40_bbv2_tw15.csv --suite dev40_scored --allow-partial`
