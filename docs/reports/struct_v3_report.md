# StructSolver v3 Benchmark Report (`TASK-19`)

Clean-room C++20 (`-O3 -std=c++20 -march=native -fopenmp -Wall -Wextra`, 0 warnings) upgrade of `cpp/struct_solver/` adding **Rational-Ratio (`p/q`, `q >= 2`) Latent Hub Recovery, 6-Atom Bilinear Product Recovery, Exact-Division Cluster Synthesis, and Hard-Outlier Rescue**.

## 1. Architecture Summary (`cpp/struct_solver/`)

| File | Key Changes |
|---|---|
| `rational_hub_v3.hpp` (new) | **Component 1 (Rational-Ratio Latent Hubs):** `collect_cf_rationals` (continued-fraction convergents + semiconvergents for `q <= 128, p <= 4096` and `q == 1, p <= 16384`), `discover_rational_latent_hubs` (weighted least-squares seeding, common-quotient GCD division, exact integer `H` refinement via `refine_cluster_hub_exact`, and Level-2 hub discovery on top 36 Level-1 hubs). **Component 1b (`recover_bilinear_atoms_v3`):** recovers up to 6 latent 15–24 bit atoms via near-square `isqrt(val/k)` (`k <= 96`), tight triangle-sqrt `(H_i * H_j) / H_k`, deterministic 2-round partner division, two-stage O(1)+exact pre-scoring, and incremental MDL greedy selection. **Component 2 (Exact-Division & Cluster Synthesis):** `eval_exact_div_between` / `emit_exact_div_edge` supporting mul-then-div and ceiling-safe div-then-mul with pre-multiply shift `d_H` (`t = mul_k * ((u - e_u)/div_k + d_H) + e_t`), 2-factor divisor splitting, and direct Latent Hub vs Exact-Division comparison for 2-target `q >= 2` clusters. **Component 3 (Hard-Outlier Rescue):** `find_best_factored_plan` (O(1) near-square `k*s^2 +- e`, L1-cache small-prime sieve across `|d| <= 2048`, Pollard-Rho with `2^36` cofactor guard, square-factor extraction `U = A * B^2`), `find_best_linear3_edge` (`a*u + b*v + e` and close-pair diff interpolation), and incremental Prim target-tree. |
| `shared_solver.hpp` | Added semiconvergent capture (`q <= 128, p <= 4096`) to `discover_mdl_hubs`. |
| `portfolio.hpp` | Wired `rat_hub_v3_atoms` and `rat_hub_v3`, upgraded `mixed_v3_*`, added cross-bucket hybrid unions (`hybrid_shared_mult`, `hybrid_shared_mixed`, `hybrid_shared_beam`), guaranteed non-starvation of core v2 strategies (`rec_hub_v2`, `mult_steiner_v2`, `bank_beam_*`), and expanded runner-up compilation + LNS budget floor (`>= 380 ms`). |
| `main.cpp` | Fixed `fs::exists(arg)` crash (`File name too long`) when passing long comma-separated `--ids` lists. |
| `test_struct_v3.cpp` & `Makefile` | Added 7 C++20 unit tests covering CF semiconvergents, exact rational hub recovery, exact-div with pre-multiply shift, bilinear atom recovery, shifted factorization/square extraction, 3-term linear rescue, and end-to-end verified portfolio solving (`make -C cpp/struct_solver test`). |

## 2. Verification & Tests

- **Compilation:** `make -C cpp/struct_solver clean && make -C cpp/struct_solver` (`g++ -O3 -std=c++20 -march=native -fopenmp -Wall -Wextra`) — **0 errors, 0 warnings**.
- **StructSolver v3 C++20 unit tests (`make -C cpp/struct_solver test`):** **7/7 PASSED** (`test_cf_semiconvergents`, `test_rational_hub_recovery_and_refine`, `test_exact_div_with_premultiply_shift`, `test_bilinear_atom_recovery`, `test_shifted_factorization_and_square`, `test_linear3_rescue`, `test_end_to_end_portfolio_verify`).
- **Existing tests:** `cpp/scheduler/test_reg_sched` (**431/431 passed**), `.venv/bin/python -m unittest discover -s tests` (**13/13 passed**).
- **Strict CSV evaluation (`src.eval_bench`):** All 4 benchmark CSVs passed strict verification with **0 errors** (no ingestion into `store/` performed).

## 3. Probe #1 — 6 Worst Structural Puzzles

Run command:
- Cold: `./cpp/struct_solver/struct_solver --puzzles data/puzzles.csv --ids scored_0305,scored_0477,scored_0007,scored_0517,scored_0274,scored_0488 --threads 4 --budget-ms 1200 --out-csv runs/struct_solver/probe_v3_cold.csv` (**5.33s wall**)
- + Triwalk v2 (10s): `./cpp/triwalk/triwalk_cli --puzzles data/puzzles.csv --init runs/struct_solver/probe_v3_cold.csv --ids ... --seconds-per-puzzle 10 --threads 4 --seed 42 --out-csv runs/struct_solver/probe_v3_tw10.csv` (**20.10s wall**)

| Puzzle ID | Targets | Wave 4 Store | v2 Cold | v3 Cold | v3 - v2 | v3 + TW10 | TW10 - Wave 4 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `scored_0305` | 31 | 180 | 223 | **159** | -64 | **138** | **-42** |
| `scored_0477` | 29 | 177 | 225 | **178** | -47 | **147** | **-30** |
| `scored_0007` | 31 | 169 | 217 | 217 | +0 | **154** | **-15** |
| `scored_0517` | 32 | 169 | 211 | **195** | -16 | **168** | **-1** |
| `scored_0274` | 32 | 168 | 212 | **208** | -4 | 171 | +3 |
| `scored_0488` | 32 | 162 | 200 | **191** | -9 | 175 | +13 |
| **TOTAL** | **187** | **1,025** | **1,288** | **1,148** | **-140** | **953** | **-72** |

- **Highlight:** `StructSolver v3` cuts the cold gap vs Wave 4 in half (`+263 -> +123`, `-140` ops vs v2) and beats Wave 4 cold on `scored_0305` (`159` vs `180`, `-21` ops). Warm-starting Triwalk v2 for 10s/puzzle reaches **`953` ops (`5.096 ops/T`, MaxPeak `41`, `peak48=0`)**, beating Wave 4 store head by **`-72` ops** overall (**`net_merge = -88` ops** across 4/6 strictly improved puzzles).

## 4. Probe #2 — 24 `dev40_scored` Structural Puzzles (`shared + multiplicative + mixed`)

Run command:
- Cold: `./cpp/struct_solver/struct_solver --puzzles data/puzzles.csv --ids <24 ids> --threads 4 --budget-ms 1200 --out-csv runs/struct_solver/dev24_v3_cold.csv` (**13.08s wall**)
- + Triwalk v2 (10s): `./cpp/triwalk/triwalk_cli --puzzles data/puzzles.csv --init runs/struct_solver/dev24_v3_cold.csv --ids <24 ids> --seconds-per-puzzle 10 --threads 4 --seed 42 --out-csv runs/struct_solver/dev40_v3_tw10.csv` (**61.47s wall**)

### Per-Family Summary

| Family | N | Targets | Wave 4 Store | v2 Cold | v3 Cold | v3 - v2 | v3 + TW10 | TW10 - Wave 4 | pk48 (TW10) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `shared` | 8 | 199 | 833 | 1,103 | **993** | **-110** | **845** | **+12** | 0 |
| `multiplicative` | 8 | 199 | 746 | 891 | **877** | **-14** | **783** | +37 | 0 |
| `mixed` | 8 | 201 | 1,363 | 1,687 | **1,671** | **-16** | **1,549** | +186 | 3 |
| **TOTAL** | **24** | **599** | **2,942** | **3,681** | **3,541** | **-140** | **3,177** | **+235** | **3** |

### Per-Puzzle Breakdown (Probe #2)

| Puzzle ID | Family | T | Wave 4 | v2 Cold | v3 Cold | v3 - v2 | v3 + TW10 | TW10 - W4 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `scored_0250` | `shared` | 6 | 21 | 25 | 25 | +0 | 23 | +2 |
| `scored_0361` | `shared` | 32 | 137 | 173 | 153 | -20 | 145 | +8 |
| `scored_0569` | `shared` | 29 | 127 | 191 | 142 | -49 | **125** | **-2** |
| `scored_0693` | `shared` | 28 | 123 | 179 | 148 | -31 | 126 | +3 |
| `scored_0695` | `shared` | 31 | 120 | 137 | 127 | -10 | **111** | **-9** |
| `scored_0775` | `shared` | 32 | 122 | 135 | 140 | +5 | **119** | **-3** |
| `scored_0828` | `shared` | 9 | 32 | 39 | 39 | +0 | 32 | +0 |
| `scored_0923` | `shared` | 32 | 151 | 224 | 219 | -5 | 164 | +13 |
| `scored_0118` | `multiplicative` | 28 | 107 | 132 | 126 | -6 | 116 | +9 |
| `scored_0220` | `multiplicative` | 31 | 118 | 133 | 140 | +7 | 122 | +4 |
| `scored_0359` | `multiplicative` | 32 | 112 | 134 | 134 | +0 | 116 | +4 |
| `scored_0360` | `multiplicative` | 32 | 135 | 162 | 152 | -10 | 143 | +8 |
| `scored_0429` | `multiplicative` | 32 | 115 | 133 | 139 | +6 | 121 | +6 |
| `scored_0614` | `multiplicative` | 6 | 19 | 25 | 25 | +0 | 20 | +1 |
| `scored_0716` | `multiplicative` | 32 | 119 | 145 | 134 | -11 | 124 | +5 |
| `scored_0818` | `multiplicative` | 6 | 21 | 27 | 27 | +0 | 21 | +0 |
| `scored_0130` | `mixed` | 6 | 22 | 29 | 28 | -1 | 22 | +0 |
| `scored_0221` | `mixed` | 11 | 35 | 47 | 47 | +0 | 35 | +0 |
| `scored_0489` | `mixed` | 29 | 163 | 185 | 177 | -8 | 166 | +3 |
| `scored_0531` | `mixed` | 32 | 205 | 258 | 254 | -4 | 225 | +20 |
| `scored_0692` | `mixed` | 31 | 221 | 265 | 262 | -3 | 245 | +24 |
| `scored_0815` | `mixed` | 29 | 235 | 299 | 294 | -5 | 279 | +44 |
| `scored_0876` | `mixed` | 31 | 218 | 272 | 277 | +5 | 245 | +27 |
| `scored_0939` | `mixed` | 32 | 264 | 332 | 332 | +0 | 332 | +68 |

## 5. Key Findings & Next Opportunities

1. **`shared` is essentially closed:** `StructSolver v3` cuts cold `shared` by `-110` ops (`1,103 -> 993`), and with 10s Triwalk v2 reaches `845` vs Wave 4's `833` (`+12` ops total, 3 strictly better, 1 tied, 0 at 48-reg cap), while on Probe #1 (`4` `shared` + `2` `multiplicative` hardest puzzles) `v3 + TW10` beats Wave 4 by **`-72` ops** (`953` vs `1,025`, **`net_merge = -88`**).
2. **Remaining gap is concentrated in dense `mixed` puzzles (`+186` of `+235` total gap):** `scored_0939` (`+68`, 0 improving moves in 10s at `pk=46`, only 29 moves/10s), `scored_0815` (`+44`, 34 moves/10s at `pk=48`), `scored_0876` (`+27`), `scored_0692` (`+24`), `scored_0531` (`+20`). These have 20+ independent-like dominant-decade targets mixed with a few structural clusters; combining StructSolver v3's hub seed with a BigBank / D3-MITM dominant-decade constructor (or longer Triwalk budget) is the highest-leverage next step for `mixed`.

## 6. Deliverables Produced

- `cpp/struct_solver/rational_hub_v3.hpp`, `shared_solver.hpp`, `portfolio.hpp`, `main.cpp`, `test_struct_v3.cpp`, `Makefile`
- `runs/struct_solver/probe_v3_cold.csv` (6/6 valid, `1,148` ops)
- `runs/struct_solver/probe_v3_tw10.csv` (6/6 valid, **`953` ops**, `-72` vs Wave 4, `net_merge = -88`)
- `runs/struct_solver/dev24_v3_cold.csv` (24/24 valid, `3,541` ops)
- `runs/struct_solver/dev40_v3_tw10.csv` (24/24 valid, `3,177` ops, `net_merge = -14`)
- `runs/struct_solver/struct_v3_report.md`
