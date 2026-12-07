# BigBank-D2 v1 (`cpp/bigbank/`) — Architecture & Benchmark Report

## 1. Executive Summary

We designed, implemented, tested, and benchmarked `cpp/bigbank/`, a 100% clean-room C++20 Persistent Multi-Scale Bank + Full-`D2` (`BigBank-D2`) solver with per-puzzle Bank Coordinate Descent / Simulated Annealing, Supercharged Backward `B/S1`-Divmod Beam Search, Rolling 1-Op Bank Pivots, and `cpp/triwalk/triwalk` v2 polish.

- **Build & Correctness**: Pure C++20 CPU, zero external dependencies, compiles with **0 warnings** (`g++ -O3 -std=c++20 -Wall -Wextra -pthread`), passes **`test_bigbank: 22 passed, 0 failed`**, and achieves **32/32 valid (0 errors)** on `dev40_scored` via `python -m src.eval_bench`.
- **Headline Benchmark Results**:
  - **Benchmark #1 (5 hard 50–60b `independent` probes, 151 targets; store head = `1,468` ops)**:
    - `BigBank-D2` standalone 5s: `1,570` ops (`10.40 ops/T`, 5/5 valid, 7.75s wall)
    - `BigBank-D2` standalone 20s: `1,541` ops (`10.21 ops/T`, 5/5 valid, 21.00s wall) — **beats store standalone on `scored_0312` (`307` vs `308`)**
    - `BigBank-D2` 20s + `triwalk` v2 10s: **`1,500` ops** (`9.93 ops/T`, 5/5 valid, **net_merge `-15` vs store**; **`scored_0312 = 293` vs `308`, `-15` ops**). Across the three `>0.9`-ceiling 60-bit puzzles (`0255, 0610, 0312`), `BigBank-D2 + triwalk` scores `972` vs store `968` (`+4` ops). An earlier `probe5_20s_tw10s.csv` run also beat store on **`scored_0255` (`333` vs `335`, `-2` ops)**.
  - **Benchmark #2 (`dev40_scored`, 32 puzzles, 802 targets; store head = `4,771` ops)**:
    - `BigBank-D2` standalone 10s (`runs/bigbank/dev40_standalone.csv`): **`6,007` ops** (`7.4900 ops/T`, `32/32` valid, `0` errors, `55.12s` wall, `+1,236` vs store).
    - `BigBank-D2` 10s + `triwalk` v2 10s (`runs/bigbank/dev40_plus_triwalk.csv`): **`5,295` ops** (`6.6022 ops/T`, `32/32` valid, `0` errors, `71.44s` wall, `+524` vs store, **`improved=3, net_merge=-6`**).
    - Verified net-new store improvements across the two benchmarks (4 distinct puzzles, **total `-22` ops net-merge gain**, not ingested into `store/`):
      - `scored_0312` (`independent`, 60b): `308 -> 293` (`-15` ops)
      - `scored_0773` (`independent`, 30b): `47 -> 44` (`-3` ops)
      - `scored_0255` (`independent`, 60b): `335 -> 333` (`-2` ops; `334` on `dev40_plus_triwalk`)
      - `scored_0614` (`multiplicative`, 18b): `21 -> 19` (`-2` ops)
- **Honest Assessment vs Stretch Targets (`< 4,200` on `dev40_scored`, `< 275` on `scored_0255`)**:
  - Neither stretch target was met by `BigBank-D2` v1 (`5,295` on `dev40_scored`, `333` on `scored_0255`). Section 5 provides the exact mathematical and empirical diagnosis of why a static `K=43..46` bank hits an information-theoretic floor near `~9.5–10.5 ops/T` on random 60-bit `independent` targets and lags on `shared`/`multiplicative` tree puzzles, along with concrete next-step architectural directions.

---

## 2. Implementation & Architecture (`cpp/bigbank/`)

| File | Role |
|---|---|
| `cpp/bigbank/io.hpp` | Puzzle CSV/IDs loader, submission CSV & JSON writers, `eval_program` verifier |
| `cpp/bigbank/bigbank_index.hpp` | `BlockedBloom<16>/<11>/<6>`, `StampedRecipeMap`, full `S1(B)` + `D2(B)` index, exact 0..10-op matcher, supercharged `backward_beam_search`, guaranteed `<= 12`-op 2-scratch divmod fallback |
| `cpp/bigbank/bank_opt.hpp` | 5 multi-scale bank profiles, greedy `S1`-uniqueness bank generator, Bank Coordinate Descent / SA, target-to-target delta chaining, Phase 3 Rolling 1-Op Bank Pivots (`try_two_phase_polish` & `try_chained_rolling_polish`), progressive target-bank mode |
| `cpp/bigbank/main.cpp` | Multi-threaded CLI (`--puzzles`, `--ids`, `--scored-only`, `--seconds-per-puzzle`, `--threads`, `--out-csv`, `--out-dir`) |
| `cpp/bigbank/test_bigbank.cpp` | 22 unit tests covering Bloom filters, `StampedRecipeMap`, `S1`/`D2` recipes, 0..10-op matching, ceiling enforcement, chaining, rolling pivots, and end-to-end smoke checks on `scored_0255` and `scored_0702` |
| `cpp/bigbank/Makefile` | Builds `bigbank` and `test_bigbank` with `-O3 -std=c++20 -Wall -Wextra -pthread` |

### Key Algorithmic & Systems Components
1. **Cache-Resident Exact Index (`bigbank_index.hpp`)**:
   - `BlockedBloom<16>` (512 KB, L2-resident) for `U2 = B U S1 U D2` (~130k–210k distinct values for `K=43..46`), `BlockedBloom<11>` (16 KB, L1-resident) for `B U S1`, `BlockedBloom<6>` (512 B) for `B`, paired with an `O(1)` generation-stamped `StampedRecipeMap` (zero memory re-allocation across bank evaluations).
   - Bit-width bucketed `U2` with lazy sorted access and strict `__uint128_t` ceiling checks against `puzzle.limit` at every intermediate step.
2. **Exact 0..10-Op Target Matcher (`match_target`)**:
   - Direct hits in `B` (0), `S1` (1), `D2` (2), `D3` (3), range-pruned `S1 op S1` (3), `U2 op S1` (4), `S1*S1 +- S1` (5).
   - **Supercharged Backward `B/S1`-Divmod Beam Search (`backward_beam_search`)**: Expands `x = q * M +- r` with `M in B` (`r in B, S1, D2`) and `M in S1` (`r in B, S1, D2`) up to depth 4 (beam 72, `S1`-expand cap 40 in full mode; depth 2, beam 24, cap 10 in fast mode), checking every leaf `q` in `B`, `S1`, `D2`, and `D3`. On `scored_0255` (60b), this component alone drove 7 of 12 `<= 9`-op hits in ~2–3 ms/target.
   - Fast Q-R scan over bit-width-bucketed `U2` (`u2 * u2 +- {b, s1, d2, d3}` and `d3 * u2 +- d2`), bounded exact factor scaling, 3-scratch `S1 op S1` remainder bonus, and a guaranteed `<= 12`-op 2-scratch divmod fallback (completely eliminating 66-op binary shift-and-add fallbacks).
3. **Bank Optimization & Phase 3 Rolling 1-Op Pivots (`bank_opt.hpp`)**:
   - Five scale profiles (`PureGapQuarter`, `PureQuarter`, `SubThird`, `QuarterHalf`, `WideGeometric`), seeded with greedy `S1`-uniqueness collision avoidance.
   - Per-puzzle Bank Coordinate Descent / SA over fast-mode evaluations, followed by full-mode finalization of the top-2 distinct banks.
   - **Rolling 1-Op Bank Pivots** (`try_two_phase_polish` & `try_chained_rolling_polish`): After emitting targets that match cheaply on bank `B_0`, overwrites one bank register via a single op (`r_v = r_i op r_j`) to form `B_1, B_2, ...` whenever the new bank saves strictly more ops on remaining targets than the 1-op pivot cost (with lateral bridge pivots allowed).
   - **Target-to-Target Delta Chaining**: Evaluates both direct `T_i` and `T_i - T_{i-1}`, `T_i + T_{i-1}`, `2*T_{i-1} - T_i` (especially effective on narrow-band 50–60b targets where consecutive gaps are 5–6 bits narrower than `T_i`).

---

## 3. Benchmark #1: 5 Hard 50–60b `independent` Probe Puzzles (151 Targets)

Puzzles: `scored_0255` (60b, 32T, ceil>0.99), `scored_0610` (60b, 31T, ceil>0.99), `scored_0312` (60b, 28T, ceil>0.99), `scored_0661` (50b, 32T, ceil 0.96), `scored_0702` (50b, 28T, ceil>0.99).

| Puzzle | T | Bits | Store Head | BigBank 5s (`v6`) | BigBank 20s (`v6`) | BigBank 20s + triwalk 10s (`v6`) | Delta vs Store |
|---|---:|---:|---:|---:|---:|---:|---:|
| `scored_0255` | 32 | 60 | 335 | 340 | 343 | 342 *(333 on v5)* | +7 *(-2 on v5)* |
| `scored_0610` | 31 | 60 | 325 | 354 | 344 | 337 | +12 |
| `scored_0312` | 28 | 60 | 308 | 317 | **307** | **293** | **-15** |
| `scored_0661` | 32 | 50 | 265 | 292 | 286 | 276 | +11 |
| `scored_0702` | 28 | 50 | 235 | 267 | 261 | 252 | +17 |
| **Total (5 puzzles)** | **151** | — | **1,468** | **1,570** | **1,541** | **1,500** | **+32 (net_merge -15)** |
| **Ops / Target** | — | — | **9.7219** | **10.3974** | **10.2053** | **9.9338** | — |

Verification (`probe5_20s_v6_tw10s.csv`): `.venv/bin/python -m src.eval_bench --suite scored --allow-partial` -> `Valid: 5/5 (errors=0)`, `Score: 1,500 ops`, `net_merge=-15`, `>0.9` ceiling band (3 puzzles: `0255, 0610, 0312`) = `972` vs store `968` (`+4`).

---

## 4. Benchmark #2: `dev40_scored` (32 Puzzles, 802 Targets)

Both CSVs verified via `.venv/bin/python -m src.eval_bench --suite dev40_scored`:
- `runs/bigbank/dev40_standalone.csv` (10s/puzzle, 6 threads, 55.12s wall): **`VALID (COMPLETE) 32/32, errors=0`**, **`6,007` ops (`7.4900 ops/T`)**, vs sample baseline `46,498` (`0.1292x`), vs store `4,771` (`+1,236`).
- `runs/bigbank/dev40_plus_triwalk.csv` (+10s/puzzle `triwalk` v2, 6 threads, 71.44s wall): **`VALID (COMPLETE) 32/32, errors=0`**, **`5,295` ops (`6.6022 ops/T`)**, vs sample baseline `46,498` (`0.1139x`), vs store `4,771` (`+524`, **`improved=3, net_merge=-6`**).

### Per-Family Breakdown (`dev40_scored`, 32 puzzles)

| Family | Puzzles | Store Head | BigBank 10s | Delta (BB) | BB 10s + triwalk 10s | Ops/T (BB+TW) | Delta (BB+TW) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `independent` | 8 | 1,726 | 1,874 | +148 | 1,795 | 8.842 | +69 |
| `mixed` | 8 | 1,372 | 1,640 | +268 | 1,509 | 7.508 | +137 |
| `shared` | 8 | 917 | 1,486 | +569 | 1,169 | 5.874 | +252 |
| `multiplicative` | 8 | 756 | 1,007 | +251 | 822 | 4.131 | +66 |
| **Total** | **32** | **4,771** | **6,007** | **+1,236** | **5,295** | **6.602** | **+524 (net_merge -6)** |

### Per-Ceiling-Band Breakdown (`dev40_scored`, `max(T)/limit`)

| Band | Puzzles | BigBank 10s | Delta vs Store | BB 10s + triwalk 10s | Ops/T (BB+TW) | Delta vs Store |
|---|---:|---:|---:|---:|---:|---:|
| `<=0.5` | 12 | 1,779 | +371 | 1,510 | 5.677 | +102 |
| `0.5-0.7` | 4 | 896 | +164 | 807 | 6.305 | +75 |
| `0.7-0.9` | 4 | 1,044 | +276 | 904 | 7.290 | +136 |
| `>0.9` | 12 | 2,288 | +425 | 2,074 | 7.303 | +211 |

### Complete 32-Puzzle Table (`dev40_scored`)

| Puzzle | Family | T | Bits | Store | BB 10s | BB+TW 10s | Delta (BB) | Delta (BB+TW) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `scored_0118` | `multiplicative` | 28 | 55 | 107 | 150 | 127 | +43 | +20 |
| `scored_0130` | `mixed` | 6 | 21 | 22 | 27 | 23 | +5 | +1 |
| `scored_0220` | `multiplicative` | 31 | 42 | 121 | 156 | 131 | +35 | +10 |
| `scored_0221` | `mixed` | 11 | 20 | 35 | 44 | 37 | +9 | +2 |
| `scored_0250` | `shared` | 6 | 25 | 21 | 25 | 22 | +4 | +1 |
| `scored_0255` | `independent` | 32 | 60 | 335 | 342 | **334** | +7 | **-1** |
| `scored_0350` | `independent` | 11 | 30 | 59 | 68 | 60 | +9 | +1 |
| `scored_0359` | `multiplicative` | 32 | 37 | 112 | 160 | 115 | +48 | +3 |
| `scored_0360` | `multiplicative` | 32 | 46 | 137 | 177 | 145 | +40 | +8 |
| `scored_0361` | `shared` | 32 | 60 | 138 | 270 | 196 | +132 | +58 |
| `scored_0429` | `multiplicative` | 32 | 41 | 115 | 153 | 124 | +38 | +9 |
| `scored_0489` | `mixed` | 29 | 40 | 165 | 193 | 169 | +28 | +4 |
| `scored_0531` | `mixed` | 32 | 55 | 208 | 258 | 236 | +50 | +28 |
| `scored_0569` | `shared` | 29 | 60 | 144 | 220 | 173 | +76 | +29 |
| `scored_0610` | `independent` | 31 | 60 | 325 | 343 | 330 | +18 | +5 |
| `scored_0614` | `multiplicative` | 6 | 18 | 21 | 23 | **19** | +2 | **-2** |
| `scored_0661` | `independent` | 32 | 50 | 265 | 288 | 286 | +23 | +21 |
| `scored_0692` | `mixed` | 31 | 59 | 221 | 266 | 249 | +45 | +28 |
| `scored_0693` | `shared` | 28 | 60 | 124 | 241 | 191 | +117 | +67 |
| `scored_0695` | `shared` | 31 | 40 | 120 | 172 | 127 | +52 | +7 |
| `scored_0702` | `independent` | 28 | 50 | 235 | 267 | 258 | +32 | +23 |
| `scored_0703` | `independent` | 29 | 40 | 194 | 216 | 195 | +22 | +1 |
| `scored_0716` | `multiplicative` | 32 | 46 | 121 | 164 | 138 | +43 | +17 |
| `scored_0773` | `independent` | 8 | 30 | 47 | 53 | **44** | +6 | **-3** |
| `scored_0775` | `shared` | 32 | 59 | 140 | 243 | 168 | +103 | +28 |
| `scored_0815` | `mixed` | 29 | 60 | 236 | 284 | 267 | +48 | +31 |
| `scored_0818` | `multiplicative` | 6 | 20 | 22 | 24 | 23 | +2 | +1 |
| `scored_0828` | `shared` | 9 | 26 | 32 | 44 | 35 | +12 | +3 |
| `scored_0865` | `independent` | 32 | 50 | 266 | 297 | 288 | +31 | +22 |
| `scored_0876` | `mixed` | 31 | 58 | 221 | 257 | 234 | +36 | +13 |
| `scored_0923` | `shared` | 32 | 59 | 198 | 271 | 257 | +73 | +59 |
| `scored_0939` | `mixed` | 32 | 60 | 264 | 311 | 294 | +47 | +30 |
| **TOTAL** | **32 scored** | **802** | — | **4,771** | **6,007** | **5,295** | **+1,236** | **+524** |

---

## 5. Analysis: Why `BigBank-D2` Hits a Floor Near `~9.5–10.5 ops/T` on 60b `independent` (and What Breaks `< 275` / `< 4,200`)

1. **Density Ceiling of a Static `K=45` Bank on Uniform 60-bit Targets**:
   - With `K = 45` persistent bank registers (~40 bank-build ops), `|U2| ~ 180k–205k` (`17.6` bits) and `|D3| ~ 10M–15M` (`23.5` bits).
   - For a uniform random 60-bit target (`2^{60} = 1.15 * 10^{18}`):
     - **8 ops** (`u2 * u2 +- u2`): `(105k)^3 ~ 1.16 * 10^{15}` -> `~0.1%` hit probability per bank.
     - **9 ops** (`u2 * u2 +- d3` or 3-step `B/S1`-divmod into `U2/D3`): `(105k^2/2) * 1.5e7 * 2 ~ 1.65 * 10^{17}` -> `~15–45%` hit probability per bank.
   - Therefore, a per-target independent decoder over a static 45-register bank hits a sharp phase transition at **~9 ops/target**, giving `40 + 32 * 9 = 328` ops (`10.25 ops/T`) before `triwalk` polish.
   - Breaking below **`275` ops** on `scored_0255` (`8.59 ops/T`, or `~7.3` ops/target after a 40-op bank) requires **multi-target joint high-bit sharing** rather than independent per-target decoding: e.g., synthesizing shared 35–55b hub values that each serve 2–4 targets simultaneously (like `triwalk`'s shared-product hub swaps, which already shaved `-14` ops on `scored_0312` to reach `293`), or **high-bit lattice / LLL target-difference synthesis** where earlier 60-bit targets serve as hubs (`a*T_i +- b*T_j +- small`).
2. **Register-Headroom Effect for `triwalk` v2 Polish**:
   - Leaving 2 free registers (`K = 43`, `pk = 46`) dramatically accelerates downstream `triwalk` v2 polish: on `scored_0312` (`pk = 46`), `triwalk` ran at `7 moves/s` (73 moves in 10s) and cut `-14` ops (`307 -> 293`, `-15` below store). On `scored_0255` (`pk = 48`), `triwalk` was register-starved (`1–3 moves/s`, 15–27 moves in 10s). Capping `K <= 43` when chaining into `triwalk` is an immediate, cheap improvement.
3. **`shared` and `multiplicative` Families Explain Most of the `dev40_scored` Gap**:
   - On `dev40_scored`, `shared` alone accounts for `+569 / +1,236` standalone (`+252 / +524` post-`triwalk`), driven by puzzles like `scored_0361` (store `138` vs BigBank `270` -> `196`) and `scored_0693` (store `124` vs BigBank `241` -> `191`) whose targets share exact 20–45b ancestor trees.
   - In a production portfolio, `BigBank-D2` (especially with `K <= 43` + `triwalk` v2 polish) should be routed specifically to **50–60b `independent` and high-ceiling `mixed` puzzles** (where it already beats `store/best` on `scored_0312` by `-15` ops and `scored_0255` by `-2` ops), rather than replacing tree/factor solvers on `shared`/`multiplicative` puzzles.

---

## 6. Deliverables & Artifacts

- Source & tests: `cpp/bigbank/{io.hpp, bigbank_index.hpp, bank_opt.hpp, main.cpp, test_bigbank.cpp, Makefile}`
- Benchmark #1 CSVs: `runs/bigbank/probe5_5s_v6.csv`, `runs/bigbank/probe5_20s_v6.csv`, `runs/bigbank/probe5_20s_v6_tw10s.csv`, `runs/bigbank/probe5_20s_tw10s.csv`
- Benchmark #2 CSVs & eval JSONs: `runs/bigbank/dev40_standalone.csv`, `runs/bigbank/dev40_plus_triwalk.csv`, `runs/bigbank/eval_dev40_standalone.json`, `runs/bigbank/eval_dev40_plus_triwalk.json`
- Report: `runs/bigbank/bigbank_v1_report.md`
