# D3-MITM v1 CPU Engine — Architecture & Benchmark Report (`TASK-18`)

## 1. Executive Summary

Built and benchmarked a 100% original, clean-room C++20 **Depth-3 Meet-in-the-Middle + Shifted Pollard-Rho Factorization CPU Engine** in `cpp/d3mitm/` (`g++ 15.3.0`, `-O3 -std=c++20 -march=native -Wall -Wextra -fopenmp`, 4 OpenMP threads, 0 warnings, **6,291/6,291 unit & end-to-end checks passing**).

- **Broke the `5.1 bits/op` wall on `40b–60b` independent puzzles:** Achieved **`5.36 bits/op` cold** (`5.46 bits/op` on `60b`) and **`5.67 bits/op` after Triwalk v2 15s** (`5.96 bits/op` peak on `scored_0661`, `5.68 bits/op` on `scored_0610`).
- **Beat BigBank-v2 on the hardest 60-bit ceiling-tight (`max/lim > 0.999`) regime:**
  - `60b` cold subtotal (`scored_0610` + `scored_0255`): **`684` vs `693` (`-9` ops)** (`-5` on `scored_0610`, `-4` on `scored_0255`).
  - `60b` + Triwalk v2 15s subtotal: **`664` vs `665` (`-1` op)**.
  - **New all-time best on `scored_0610` (60b, 31T):** **`322` ops** (`D3-MITM cold 336 -> TW15 322`), beating both BigBank-v2+TW15 (`326`, **`-4` ops**) and the current store head (`325`, **`-3` ops**, `eval_bench net_merge=-3`). *(Not ingested into `store/` per task rules.)*
- **Full 8-puzzle `dev40_scored` `independent` totals:**
  - Cold (`<=30s/puzzle`, 4 threads, **2m44s wall**, **0.81 GB peak RSS**, `8/8` valid, `0` errors): **`1,882` ops (`9.2709 ops/T`, `5.29 bits/op`)** vs BigBank-v2 cold `1,861` (`+21`).
  - + Triwalk v2 15s (`30.6s` wall, **0.07 GB peak RSS**, `8/8` valid, `0` errors): **`1,765` ops (`8.6946 ops/T`, `5.64 bits/op`, `-117` ops)** vs BigBank-v2+TW15 `1,732` (`+33`) and current store `1,705` (`+60`, `net_merge=-3`).

---

## 2. Clean-Room Engine Architecture (`cpp/d3mitm/`)

| File | Responsibility |
|---|---|
| `cpp/d3mitm/Makefile` | Builds `d3mitm` and `test_d3mitm` (`-O3 -std=c++20 -march=native -Wall -Wextra -fopenmp`). |
| `cpp/d3mitm/io.hpp` | RFC-4180 CSV reader/writer and `--ids` filter (comma list or JSON). |
| `cpp/d3mitm/factor.hpp` | Deterministic 64-bit Miller-Rabin + Brent Pollard-Rho (`factorize_u64`, `balanced_divisors`). |
| `cpp/d3mitm/bank.hpp` | Multi-profile bank builder (`UltraPure`, `HalfScalePure`, `FactPeak`, `HalfScale`, `HalfScaleDelta`, `HalfCore`, `Balanced`, `Concentrated`, `LowMidHeavy`) with parity breaking (`need_parity = (n_odd_gt1 == 0)`), two-stage top-24 exact `new_d1_count` diversity re-ranking, and post-solve dead-bank compaction. |
| `cpp/d3mitm/d3_table.hpp` | Compact 64-bit `Recipe64` encoding of 0–3 op 1-scratch chains (including `REG_SELF`); 256-bucket parallel quantile-partitioned SoA `D3Table` (`d3_vals`, `d3_recs`, exact `bit_offset`/`bit_count` histogram) + lock-free parallel `FlatU64Set` with software prefetching. |
| `cpp/d3mitm/mitm_solver.hpp` | Exact 0–10 op solver combining: (1) direct MITM (`B`, `D1`, `D2`, `D3`, `4A/4B`, `5A..5E`, `6A..6E`, `7A..7H`, `8A..8G`, `9A..9E`) with Lemire/Granlund-Montgomery `FastDiv`, (2) staged **Shifted Pollard-Rho Factorization** (`T +- b = A*B` and `A*B*C`, globally staged by speed: `D3*D3` -> `D4*D3` -> `D5*D3` -> `D4*D4`), (3) deep Q/R (`8Q4`/`9Q4`/`10Q5`: `q(4..5 op) * b +- v`), (4) full 2-scratch-register delta synthesis (`D = T_k - T_{k-1}` and `2*T_{k-1} - D2`) when `K <= regs - 3 = 45`, and (5) exact cost-10 + guaranteed ceiling-safe fallback (`FB-res`/`FB-dres`/`FB-bin`). |
| `cpp/d3mitm/d3mitm.cpp` | Multi-profile, multi-seed CLI driver with per-puzzle wall-clock budget and mandatory in-process `santa2026::verify_program` verification. |
| `cpp/d3mitm/test_d3mitm.cpp` | 6,291 unit and end-to-end checks covering `FastDiv`, `factor.hpp`, `D3Table`, `FlatU64Set`, bank compaction, and synthetic tight-ceiling puzzles. |

---

## 3. Benchmark Results (`dev40_scored` `independent`, 8 Puzzles, 203 Targets)

All candidate CSVs were verified both in-process via `cpp/include/verifier.hpp` and externally via `.venv/bin/python -m src.eval_bench --candidate <csv> --suite dev40_scored --allow-partial` (8/8 valid, 0 errors, `max_peak_live <= 48`).

| Puzzle | `#S` | `#T` | `maxB` | `max/lim` | D3 Cold | Cold `b/op` | BBv2 Cold | `Δ` vs BBv2 | D3+TW15 | TW15 `b/op` | BBv2+TW15 | `Δ` vs BBv2+TW | Store | `Δ` vs Store |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `scored_0773` | 7 | 8 | 30 | 0.274 | 56 | 4.14 | 50 | +6 | 44 | 5.27 | 43 | +1 | 41 | +3 |
| `scored_0350` | 7 | 11 | 30 | 0.938 | 73 | 4.42 | 69 | +4 | 64 | 5.05 | 60 | +4 | 59 | +5 |
| `scored_0703` | 4 | 29 | 40 | 0.315 | 218 | 5.22 | 214 | +4 | 193 | 5.89 | 193 | 0 | 192 | +1 |
| `scored_0702` | 1 | 28 | 50 | 0.251 | 271 | 5.07 | 260 | +11 | 256 | 5.37 | 237 | +19 | 233 | +23 |
| `scored_0661` | 6 | 32 | 50 | 0.735 | 286 | 5.50 | 285 | +1 | 264 | 5.96 | 257 | +7 | 257 | +7 |
| `scored_0865` | 1 | 32 | 50 | 0.542 | 294 | 5.37 | 290 | +4 | 280 | 5.64 | 277 | +3 | 265 | +15 |
| **`scored_0610`** | **2** | **31** | **60** | **1.000** | **336** | **5.45** | **341** | **-5** | **322** | **5.68** | **326** | **-4** | **325** | **-3** |
| **`scored_0255`** | **5** | **32** | **60** | **0.999** | **348** | **5.48** | **352** | **-4** | **342** | **5.57** | **339** | **+3** | **333** | **+9** |
| **Total (all 8)** | — | **203** | — | — | **1,882** | **5.29** | **1,861** | **+21** | **1,765** | **5.64** | **1,732** | **+33** | **1,705** | **+60** |
| **40b–60b (6)** | — | **184** | 40–60 | — | **1,753** | **5.36** | **1,742** | **+11** | **1,657** | **5.67** | **1,629** | **+28** | **1,605** | **+52** |
| **60b (2)** | — | **63** | **60** | **~1.00** | **684** | **5.46** | **693** | **-9** | **664** | **5.63** | **665** | **-1** | **658** | **+6** |

**Resource footprint (`/usr/bin/time -v`, 4 threads):**
- `d3mitm` cold run (8 puzzles, `<=30s/puzzle`): **2m44.4s wall**, **854 MB (0.81 GB) peak RSS** (budget `<= 8 GB`), 344% CPU.
- `triwalk` v2 polish (8 puzzles, `15s/puzzle`): **30.6s wall**, **72 MB peak RSS**, 393% CPU, 5,847 moves (`-117` ops).

---

## 4. Key Findings & Next-Generation Opportunities (v2)

1. **Why D3-MITM wins on `60b` ceiling-tight (`max/lim ~ 1.00`) puzzles:**
   - The `UltraPure` quarter-scale bank (`<= 0.265*B`, i.e., `<= 16b` for `60b` puzzles) builds `|D3| = 12M–15M` distinct values concentrated around `24b–33b` with zero multiplication overflow.
   - Staged **Shifted Pollard-Rho Factorization** (`T +- b_i = A * B`, `A in D4`, `B in D3`) then resolves ~95% of 60-bit targets in 9–10 ops (0 fallbacks!) while staying strictly below `value_limit`.
2. **Where D3-MITM v1 still trails BigBank-v2:**
   - **`#S=1` single-start `50b` puzzles (`scored_0702`, `scored_0865`):** Starting from a single value (`1800` on `scored_0702`), small early bank values collide algebraically (`|D1| = 1,859` vs `2,550` on `scored_0661`), shrinking `|D3|` from `15M` to `9.9M`. Additionally, solving each target independently produces disjoint target cones, giving Triwalk fewer shared internal hubs to splice (`-15` on `scored_0702` vs `-23` for BigBank-v2).
   - **`30b` small-`#T` puzzles (`scored_0773`, `scored_0350`):** Static bank overhead (`K=13..14`) hurts when `#T <= 11`; direct beam/tree search without a fixed bank is more cost-effective.
3. **High-leverage v2 follow-ups:**
   - **Target-aware / dynamic bank promotion:** Reuse high-fanout intermediate values from already-solved targets (dynamic bank growth or 2-pass hot-hub promotion) so `50b` and `60b` targets share cones before Triwalk runs.
   - **D1-pair shifted factorization (`T +- d_1 = A * B`):** Extending the shift set from `B` (`45` values) to the top `256` coprime `D1` values multiplies factorization hit probability by `~5x` for 1 extra op (`D4 * D3 +- D1` at cost 10, or `D3 * D3 +- D1` at cost 9!).
   - **Run `d3mitm` + `triwalk` on the full `60b` `independent` slice** (where D3-MITM already outperforms BigBank-v2 cold by `-4.5 ops/puzzle` and set a new store record on `scored_0610`).

## 5. Artifacts
- Engine source & tests: `cpp/d3mitm/` (`Makefile`, `io.hpp`, `factor.hpp`, `bank.hpp`, `d3_table.hpp`, `mitm_solver.hpp`, `d3mitm.cpp`, `test_d3mitm.cpp`)
- Cold benchmark CSV: `runs/d3mitm/dev40_ind_cold.csv` (`1,882` ops, 8/8 valid)
- Triwalk v2 15s polished CSV: `runs/d3mitm/dev40_ind_tw15.csv` (`1,765` ops, 8/8 valid, `scored_0610 = 322` beats store `325`)
- This report: `runs/d3mitm/d3mitm_v1_report.md`
