# Triwalk v3 Benchmark & Engineering Report (`TASK-21`)

## 1. Executive Summary

Triwalk v3 (`cpp/triwalk/`) is a 100% original, clean-room C++20 upgrade targeting all four Santa 2026 puzzle families (`independent`, `mixed`, `shared`, `multiplicative`), high-ceiling bands (`0.7-0.9`, `>0.9`), and the `peak_live == 48` register bottleneck.

All benchmarks below start from the exact Wave 5 clean-room store head (`submissions/cleanroom_wave5_current.csv`, `4,630` ops on `dev40_scored`, 32 scored puzzles, 802 targets) using identical parameters (`--threads 4 --seed 42`) and are independently verified with `.venv/bin/python -m src.eval_bench --suite dev40_scored`:

| Run | Budget | Total Ops | Ops/T | Delta vs W5 | Improved / Tied / Regressed | `peak==48` | Med Peak | Valid |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Wave 5 store head (`cleanroom_wave5_current.csv`) | — | 4,630 | 5.7731 | 0 | — | 6 | 29.0 | 32/32 |
| Triwalk v2 control (`dev40_v2_15s_from_w5.csv`) | 15s | 4,621 | 5.7618 | **-9** | 7 / 25 / 0 | 4 | 28.0 | 32/32 |
| **Triwalk v3 stacked** (`dev40_v3_15s_stacked.csv`) | **15s** | **4,612** | **5.7506** | **-18** | **9 / 23 / 0** | **5** | **28.5** | **32/32** |
| **Triwalk v3 stacked** (`dev40_v3_30s_stacked.csv`) | **30s** | **4,596** | **5.7307** | **-34** | **13 / 19 / 0** | **4** | **27.0** | **32/32** |

Key takeaways:
- **2.0x gain at equal 15s compute:** Triwalk v3 doubles Triwalk v2's improvement on `dev40_scored` (`-18` vs `-9` ops), unlocking `mixed` (`-5` vs `0`) and tripling `independent` (`-6` vs `-2`).
- **Near-linear 15s -> 30s scaling:** Doubling the budget to 30s nearly doubles the gain (`-18 -> -34` ops, breaking below `4,600` at `4,596` ops / `5.7307 ops/T`).
- **Strict dominance:** `dev40_v3_30s_stacked.csv` matches or beats every single puzzle across Wave 5, v2-15s, and v3-15s (`Union all = 4,596`, 0 regressions on any puzzle).
- **Clean build & tests:** Compiles with **0 warnings** under `-O3 -std=c++20 -Wall -Wextra -Wpedantic` under both `-fopenmp` and `-pthread` (compatible with `g++ 13.3` on Modal). All **83/83** unit tests pass (`61` existing v1/v2 tests + `22` new v3 tests).

---

## 2. What Changed in Triwalk v3

### Files Added / Modified
- `cpp/triwalk/factor_collapse.hpp` *(new)*: Clean-room 64-bit deterministic Miller-Rabin (`is_prime_u64`), bounded Brent Pollard-Rho (`pollard_rho_brent`), `factorize_u64`, `enumerate_divisors`, `FullDagFactorIndex` (indexes live DAG `P` up to 360 nodes, `S1(P)` up to 140k entries, compact `D2` cache + `O(|P|)` full implicit `D2` check, and zero-copy temporary overlay), and `solve_shifted_factor(...)`.
- `cpp/triwalk/engine.hpp`: Splice-vs-Thorough scheduling fix, Move 5 (`global_shifted_factor_sweep` + stochastic Move 5), Move 6 (`analyze_program_bottlenecks` + `try_rematerialize_peak_shed` + stochastic Move 6), Move 7 (`R&R-2` 2-target joint ruin-and-recreate), and cold-probe gating for warm-started large puzzles.
- `cpp/triwalk/triwalk_cli.cpp`: Added `--no-shifted-factor`, `--no-peak-shed`, `--no-rr2` flags and v3 operator telemetry (`sfactor`, `pshed`, `peak_drops`, `rr2`).
- `cpp/triwalk/Makefile`: Added `factor_collapse.hpp` to `HEADERS`.
- `cpp/triwalk/test_triwalk.cpp`: Added suites `[11] v3_shifted_pollard_rho_and_overlay` and `[12] v3_peak_shedding_and_rr2_integration` (83/83 passing).

### The Four Core Upgrades
1. **Splice-vs-Thorough Scheduling Fix (`engine.hpp`):**
   - In v2, `try_splice_schedule` ran *before* `Mode::Thorough` on every candidate and rescued candidates pinned at `peak == 48`, causing `thorough_rescues == 0` and `soft_reg_acc == 0` across all 32 puzzles.
   - v3 runs `Mode::Thorough` first, prefers strictly lower `peak_live` on equal-length ties (in both scheduling and acceptance), and prevents pinned `peak == 48` splice rescues from masking `peak = 49..soft_reg_cap` saddle escapes on non-improving lateral moves.
2. **Move 5 — Full-DAG Shifted Pollard-Rho Cone Collapse (`factor_collapse.hpp`, `engine.hpp`):**
   - Targets both single-target cones and high-cost internal sub-cones (`4 <= |E(N)| <= 10`).
   - Indexes the full persistent live DAG `P`, `S1(P)`, and implicit `D2(P)`, then searches `N`, `N ± p`, `p - N`, exact-division lifts `d * N` and `d * N ± p`, and small `S1` shifts `N ± s1` for balanced 2-factor (`A * B`), 3-factor (`A * B * C`), full implicit `D2` cofactors, and 2-level shifted residuals (`B ± p2 = X * Y`), strictly guarding `1 <= val <= value_limit` via `u128`.
3. **Move 6 — Peak-Register Shedding & Rematerialization (`engine.hpp`):**
   - Fires when `cur_peak >= 46`. Computes exact register liveness profiles (`analyze_program_bottlenecks`) to find cross-peak live helpers, then tries: (6A) `Mode::Thorough` peak compaction, (6B) bottleneck helper elimination + immediate Move 5 probe when `+1` op sheds `>= 2` peak registers, and (6C) direct 1-op rematerialization of 1–2 bottleneck nodes + immediate Move 5 probe.
4. **Move 7 — 2-Target Joint Ruin-and-Recreate (`R&R-2`, `engine.hpp`):**
   - Destroys two target cones jointly (`T1, T2`) selected by high exclusive cost, shared ancestor overlap, or similar bit-length, and searches: (7A) direct additive/multiplicative bridges (`T2 = T1 ± p`, `T1 * p`, `T1 / p`, `T1 ± s1`) and shared latent hubs (`gcd(T1, T2)`, affine shifted-GCD `gcd(T1 ± p1, T2 ± p2)`, continued-fraction convergents of `T2 / T1`), plus (7B) bidirectional sequential synthesis (`T1 -> T2` and `T2 -> T1`) combining Deep MITM + Move 5 Shifted Pollard-Rho via the zero-copy overlay.

---

## 3. Per-Family & Per-Ceiling-Band Results (`dev40_scored`)

### Per-Family Breakdown (Delta vs Wave 5 Store Head)

| Family | Puzzles | W5 Ops | v2 15s (Delta) | v3 15s (Delta) | v3 30s (Delta) | v3 30s Ops/T | v3 30s `pk48` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `independent` | 8 | 1,702 | 1,700 (-2) | **1,696 (-6)** | **1,690 (-12)** | 8.325 | 2 |
| `mixed` | 8 | 1,363 | 1,363 (0) | **1,358 (-5)** | **1,355 (-8)** | 6.741 | 2 |
| `shared` | 8 | 819 | 814 (-5) | **813 (-6)** | **809 (-10)** | 4.065 | 0 |
| `multiplicative` | 8 | 746 | 744 (-2) | 745 (-1) | **742 (-4)** | 3.729 | 0 |
| **Total** | **32** | **4,630** | **4,621 (-9)** | **4,612 (-18)** | **4,596 (-34)** | **5.731** | **4** |

### Per-Ceiling-Band Breakdown (`max(T) / value_limit`)

| Ceiling Band | Puzzles | W5 Ops | v2 15s (Delta) | v3 15s (Delta) | v3 30s (Delta) | v3 30s `pk48` |
|---|---:|---:|---:|---:|---:|---:|
| `<= 0.5` | 12 | 1,361 | 1,358 (-3) | 1,358 (-3) | **1,354 (-7)** | 0 |
| `0.5 - 0.7` | 4 | 724 | 724 (0) | 724 (0) | 724 (0) | 0 |
| `0.7 - 0.9` | 4 | 740 | 737 (-3) | **731 (-9)** | **728 (-12)** | 1 |
| `> 0.9` | 12 | 1,805 | 1,802 (-3) | **1,799 (-6)** | **1,790 (-15)** | 3 |

---

## 4. Per-Operator Hit Counts

| Metric / Operator | v2 15s Control | v3 15s Stacked | v3 30s Stacked |
|---|---:|---:|---:|
| Total moves | 476,010 | 142,996 | 294,301 |
| Wall time (4 threads) | 119.5s | 119.8s | 238.3s |
| Move 1 (`cone` destroy/rebuild) | 57 | 29 | 56 |
| Move 2 (`lateral` / internal swap) | 31 | 22 | 33 |
| Move 3 (`hub` swap) | 12 | 6 | 17 |
| Move 4 (`hdrop` helper drop) | 18 | 12 | 27 |
| **Move 5 (`sfactor` Shifted Pollard-Rho)** | — | **18 / 28,511** | **33 / 58,660** |
| **Move 6 (`pshed` Peak-Shed: len / peak_drops)** | — | **0 (drop=34) / 229** | **1 (drop=72) / 429** |
| **Move 7 (`rr2` 2-Target Joint R&R)** | — | **16 / 18,694** | **28 / 38,380** |
| Initial / periodic `sweep` | 6 | 8 | 9 |
| `splice` rescues | 43 | 24 | 56 |
| **`thorough_rescues` (splice fix)** | **0** | **5** | **9** |
| **`soft_reg_acc` (saddle escapes)** | **0** | **1** | **0** |

*Note on Move 5 & Move 7:* Together `sfactor` (33 hits) and `rr2` (28 hits) account for **61 strict improvements** at 30s, directly driving the breakthrough on `independent` (`scored_0255: -6`, `scored_0661: -4`, `scored_0610: -2`) and `mixed` (`scored_0692: -5`, `scored_0489: -2`, `scored_0939: -1`). Move 6 delivered **72 peak-register drops** (breaking `scored_0661` from `peak 48 -> 46`, `scored_0702` from `48 -> 47`, and `scored_0876` from `48 -> 46`) plus 1 direct length reduction.

---

## 5. Per-Puzzle Highlights (Improved or High-Peak Puzzles)

| Puzzle | Family | T | Band | W5 (pk) | v2 15s (d, pk) | v3 15s (d, pk) | v3 30s (d, pk) |
|---|---|---:|---|---:|---:|---:|---:|
| `scored_0255` | `independent` | 32 | `>0.9` | 333 (48) | 333 (0, 48) | **331 (-2, 48)** | **327 (-6, 48)** |
| `scored_0692` | `mixed` | 31 | `0.7-0.9` | 221 (47) | 221 (0, 47) | **217 (-4, 48)** | **216 (-5, 48)** |
| `scored_0661` | `independent` | 32 | `0.7-0.9` | 257 (48) | 255 (-2, 48) | **253 (-4, 47)** | **253 (-4, 46)** |
| `scored_0695` | `shared` | 31 | `<=0.5` | 111 (27) | 109 (-2, 28) | 109 (-2, 28) | **107 (-4, 23)** |
| `scored_0220` | `multiplicative` | 31 | `>0.9` | 118 (30) | 117 (-1, 28) | 117 (-1, 28) | **115 (-3, 27)** |
| `scored_0610` | `independent` | 31 | `>0.9` | 322 (48) | 322 (0, 47) | 322 (0, 48) | **320 (-2, 48)** |
| `scored_0489` | `mixed` | 29 | `<=0.5` | 163 (38) | 163 (0, 38) | 163 (0, 37) | **161 (-2, 36)** |
| `scored_0361` | `shared` | 32 | `0.7-0.9` | 137 (30) | 136 (-1, 31) | 136 (-1, 30) | **135 (-2, 30)** |
| `scored_0923` | `shared` | 32 | `>0.9` | 151 (27) | 150 (-1, 28) | **149 (-2, 27)** | **149 (-2, 27)** |
| `scored_0939` | `mixed` | 32 | `>0.9` | 264 (48) | 264 (0, 48) | **263 (-1, 48)** | **263 (-1, 48)** |
| `scored_0359` | `multiplicative` | 32 | `>0.9` | 112 (24) | 111 (-1, 25) | 112 (0, 24) | **111 (-1, 25)** |
| `scored_0569` | `shared` | 29 | `0.7-0.9` | 125 (29) | 125 (0, 29) | 125 (0, 29) | **124 (-1, 27)** |
| `scored_0775` | `shared` | 32 | `<=0.5` | 119 (25) | 118 (-1, 22) | 118 (-1, 24) | **118 (-1, 24)** |
| `scored_0702` | `independent` | 28 | `<=0.5` | 233 (48) | 233 (0, 47) | 233 (0, 48) | 233 (0, **47**) |
| `scored_0876` | `mixed` | 31 | `<=0.5` | 218 (48) | 218 (0, 47) | 218 (0, 47) | 218 (0, **46**) |

---

## 6. Deployment Notes for Fleet / Modal Scaling

- **Compile command (g++ 13.3+, zero warnings):**
  `g++ -O3 -std=c++20 -march=native -fopenmp -Wall -Wextra -Wpedantic -o cpp/triwalk/triwalk cpp/triwalk/triwalk_cli.cpp`
  (or `-pthread` without OpenMP).
- **Recommended Wave 6 fleet run:** Because `15s -> 30s` scaled nearly 2x (`-18 -> -34` ops on 32 puzzles) with no saturation on large `>= 45b` `independent`/`mixed` puzzles (`scored_0255` dropped `-6` ops in 30s at 6 moves/s), deploying Triwalk v3 at **30s–90s per puzzle** (especially prioritizing `T >= 20`, `independent`/`mixed`, and `peak_live >= 46` puzzles, seeded via `--init` from the current store head) is projected to yield substantial additional store reductions across the 1,000 scored puzzles.
- **Store hygiene:** `store/` was not modified during this task. All artifacts reside in `runs/triwalk/`:
  - `runs/triwalk/dev40_v2_15s_from_w5.csv`
  - `runs/triwalk/dev40_v3_15s_stacked.csv`
  - `runs/triwalk/dev40_v3_30s_stacked.csv`
  - `runs/triwalk/triwalk_v3_report.md`
