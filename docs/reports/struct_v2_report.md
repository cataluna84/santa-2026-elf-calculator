# StructSolver v2 + Exact CP-SAT Recombiner Report (`TASK-13`)

## Executive Summary
We upgraded `cpp/struct_solver/` to **StructSolver v2** and `src/cpsat_recomb.py` to a hub-aware, parallel multi-lineage exact recombiner, and validated the end-to-end structural basin-hopping + recombination + Triwalk v2 pipeline across all three required benchmarks (100% clean-room C++20/Python, zero warnings under `g++ -O3 -std=c++20 -pthread -Wall -Wextra`, `store/` untouched).

- **Probe #1 (6 worst structural puzzles):** **`1,186 -> 1,090 ops` (`-96 ops` vs wave-3 store, `6/6` wins, `0` regressions)**, led by `scored_0214` (`184 -> 142`, `-42`) and `scored_0923` (`198 -> 158`, `-40`).
- **Benchmark #2 (`dev40_scored`, 32 puzzles, `src.eval_bench` verified):** **`4,764 -> 4,673 ops` (`-91 ops` vs wave-3 store, `14/32` improved, `0` regressed, `32/32` VALID)**; `shared` dropped **`917 -> 844` (`-73 ops`, `-8.0%`, `4.241 ops/T`)**.
- **Benchmark #3 (Full 1,000-puzzle `scored_v2.csv` + `scored_v2_topk.jsonl`, 157.4s wall on 6 threads):** **`186,551 -> 183,773 ops` (`-2,778 ops` vs `scored_v1.csv`, `1,000/1,000` VALID)**, with **`net_merge = -82 ops` cold** (18 puzzles beating wave-3 store with zero Triwalk polish, led by `scored_0364` `-18`, `scored_0153` `-10`, `scored_0420` `-9`).

---

## 1. Key Upgrades Implemented

### A. `cpp/struct_solver/` v2 (Compiles with 0 warnings under `make` and portable `g++ -O3 -std=c++20 -pthread -Wall -Wextra`)
- **`cpp/struct_solver/shared_solver.hpp`**:
  - Upgraded `mdl_score_divisor` to exact prefix-optimal MDL scoring (aligning with `shared_decoder.py`).
  - Upgraded `discover_mdl_hubs` to all-pairs continued fractions (no stride skip for `n <= 48`) with exact least-squares hub centering, exact-hit alignment, common-quotient GCD scaling, and rounded-divisor splits.
- **`cpp/struct_solver/recursive_hub_v2.hpp`** *(new)*:
  - `solve_recursive_hub_v2`: Recursive multi-level MDL-ACD hub selection with non-redundant marginal-gain scoring (hub build cost, inter-hub derivations/GCDs, quotient-chain bonuses, remainder sharing), `emit_hub_multiples_chain` (quotient-chain Steiner DAG for `{q_i * H}` via `2*M`, `k*M`, `M_a +- M_b`, `2*M_a +- M_b`, and Steiner GCD quotients), `emit_joint_aux_chain` (shared remainder/aux chaining), and Prim target-tree residual synthesis.
  - `solve_mult_shifted_steiner_v2`: Shifted-factor Steiner DAG (`T_i + c`, `|c| <= 64`, ceiling-safe) + prime-power sharing (`p <= 1021`) + pairwise GCDs + M1 hubs + exact target-to-target ratios `(T_prev / v) * u`, avoiding pool bloat.
- **`cpp/struct_solver/bank_beam.hpp`**: Fixed `solve_shared_target_tree` to deduplicate hub multiples, divisors, and near-duplicates before synthesizing top-4 hubs.
- **`cpp/struct_solver/portfolio.hpp` & `cpp/struct_solver/main.cpp`**:
  - Added `solve_puzzle_portfolio_topk`, `--out-topk <jsonl>`, `--top-k <K>` (emitting diverse strategy lineages per puzzle for downstream CP-SAT recombination), cross-bucket `hybrid_shared_mult` union, and `#ifdef _OPENMP` portability guards.

### B. `src/cpsat_recomb.py` (3/3 `--self-test` PASS)
- **Hub-Aware 1-Step Cross-Lineage Bridges (`discover_bridge_nodes`)**: Computes per-value fanout across lineages so high-fanout structural hubs (e.g., from `rec_hub_v2`) are preserved in `anchors` and `prod_set`, and adds Phase C cross-lineage hub-multiple bridges `w = q * H` when `q` and `|T - q * H|` are present across pooled lineages.
- **Cross-File & Cross-Strategy Lineage Diversity (`--max-lineages`)**: Selects best lineage per file prefix first (`store`, `struct_v2`, `constructor_v1`), then distinct `tag:strategy` lineages from `.jsonl` top-K files.
- **Compacted Recipe Formulation + Complete Warm-Start Hints**: Short-circuits zero-dependency recipes (`UNIT1` or start-only operands to `rank == 1`), deduplicates identical operand-set recipes, preserves complete variable hints for CP-SAT LNS workers, and adds `--jobs N` parallel puzzle execution + comma-separated `--ids` support.

---

## 2. Probe #1: 6 Worst Structural Puzzles

Pipeline: `struct_solver v2` (`--budget-ms 1500 --top-k 5`) -> `triwalk v2` (10s basin-collapse on `struct_v2`) -> `cpsat_recomb` (`store + probe6_v2_tw + probe6_v2_topk + constructor_v1`, `--bridges --time-limit 12.0`) -> `triwalk v2` (10s polish).

| Puzzle | Family | Store (`wave3`) | `struct_v2` | `struct_v2 + tw10` | `cpsat_recomb` | Final `+tw10` | **Delta vs Store** | Peak Regs |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `scored_0923` | `shared` | `198` | `224` | `173` (`-25`) | `169` (`-4`) | **`158`** | **`-40`** (`4.94/T`) | `31` |
| `scored_0214` | `shared` | `184` | `178` (`-6`) | `142` (`-42`) | `142` | **`142`** | **`-42`** (`4.58/T`) | `29` |
| `scored_0819` | `mixed` | `282` | `324` | `312` | `282` | **`277`** | **`-5`** (`9.55/T`) | `48` |
| `scored_0477` | `shared` | `181` | `225` | `193` | `179` (`-2`) | **`178`** | **`-3`** (`6.14/T`) | `38` |
| `scored_0488` | `shared` | `167` | `194` | `164` (`-3`) | `164` | **`164`** | **`-3`** (`5.12/T`) | `37` |
| `scored_0182` | `shared` | `174` | `194` | `185` | `174` | **`171`** | **`-3`** (`5.90/T`) | `36` |
| **Total (6 probes)** | | **`1,186`** | `1,339` | `1,169` | **`1,110`** | **`1,090`** | **`-96`** (`5.989/T`) | max `48` |

**Mechanistic finding:** Running Triwalk 10s directly on wave-3 store for `scored_0923` yielded `198 -> 198` (`0` gain — trapped in a non-hub local optimum). Starting from `struct_solver v2`'s exact MDL hub basin (`H = 298018272144`) collapsed `224 -> 173` (`-25` vs store), CP-SAT Recombiner grafted store's best residual sub-DAGs (`173 -> 169`), and final Triwalk polish reached **`158` (`-40` vs store)**. Similarly, on `scored_0477`, even though `struct_v2 + tw10` (`193`) trailed store (`181`), CP-SAT Recombiner grafted its missed MDL hubs into store (`181 -> 179`), followed by Triwalk (`178`).

---

## 3. Benchmark #2: `dev40_scored` (32 Puzzles, Official `src.eval_bench`)

All candidates verified via `.venv/bin/python -m src.eval_bench --suite dev40_scored` (`32/32` VALID, `0` errors).

| Candidate CSV | Total Ops | Ops/T | `shared` (8) | `mult` (8) | `mixed` (8) | `indep` (8) | `vs_store` (`net_merge`) | Imp / Tie / Reg |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Wave-3 Store (`submissions/cleanroom_wave3_current.csv`) | `4,764` | `5.9401` | `917` | `754` | `1,372` | `1,721` | `+0` | `0 / 32 / 0` |
| `struct_solver v1` (`runs/struct_solver/scored_v1.csv`) | `5,953` | `7.4227` | `1,160` | `891` | `1,767` | `2,135` | `+1,189` (`+0`) | `0 / 0 / 32` |
| `dev40_v2.csv` (`struct_solver v2`, 8.5s wall) | `5,775` | `7.2007` | `1,070` (`-90` vs v1) | `885` (`-6`) | `1,696` (`-71`) | `2,124` (`-11`) | `+1,011` (`-5`) | `1 / 0 / 31` |
| `dev40_v2_recomb_direct.csv` (ablation: no tw5 pre-polish) | `4,752` | `5.9252` | `908` (`-9`) | `754` (`+0`) | `1,370` (`-2`) | `1,720` (`-1`) | **`-12`** | `6 / 26 / 0` |
| `dev40_v2_recomb.csv` (`store + v2_tw5 + v2_topk + constr_v1`) | `4,723` | `5.8890` | `881` (`-36`) | `753` (`-1`) | `1,371` (`-1`) | `1,718` (`-3`) | **`-41`** | `8 / 24 / 0` |
| **`dev40_v2_recomb_tw.csv`** (`+15s Triwalk v2`, 89.7s wall) | **`4,673`** | **`5.8267`** | **`844` (`-73`)** | **`751` (`-3`)** | **`1,364` (`-8`)** | **`1,714` (`-7`)** | **`-91`** | **`14 / 18 / 0`** |

Top individual `dev40_scored` wins in `dev40_v2_recomb_tw.csv`: `scored_0923` (`198 -> 158`, `-40`), `scored_0569` (`144 -> 127`, `-17`), `scored_0775` (`140 -> 125`, `-15`), `scored_0773` (`44 -> 41`, `-3`), `scored_0876` (`221 -> 218`, `-3`), `scored_0489` (`165 -> 163`, `-2`), `scored_0531` (`208 -> 206`, `-2`), `scored_0703` (`194 -> 192`, `-2`), `scored_0716` (`121 -> 119`, `-2`). Tight-ceiling band (`>0.9`) improved by **`-42 ops`** (`1,861 -> 1,819`), and median `peak_live` dropped from `30.5` to `29.0`.

---

## 4. Benchmark #3: Full 1,000-Puzzle `scored_v2` Sweep (`src.eval_bench --suite scored`)

Command: `./cpp/struct_solver/struct_solver --puzzles data/puzzles.csv --threads 6 --budget-ms 600 --top-k 4 --out-csv runs/struct_solver/scored_v2.csv --out-topk runs/struct_solver/scored_v2_topk.jsonl` (**157.43s wall**, 6 threads).

| Metric | `scored_v1.csv` | `scored_v2.csv` | Delta (v2 vs v1) |
|---|---:|---:|---:|
| Valid puzzles | `1,000 / 1,000` (`0` errors) | `1,000 / 1,000` (`0` errors) | — |
| Total Ops | `186,551` (`6.9345 ops/T`) | **`183,773`** (`6.8312 ops/T`) | **`-2,778 ops`** |
| `shared` (281) | `38,551` (`5.082/T`) | **`37,033`** (`4.882/T`) | **`-1,518 ops`** |
| `mixed` (232) | `54,301` (`8.478/T`) | **`53,430`** (`8.342/T`) | **`-871 ops`** |
| `independent` (242) | `67,557` (`9.922/T`) | **`67,316`** (`9.886/T`) | **`-241 ops`** |
| `multiplicative` (229) | `26,085` (`4.306/T`) | **`25,937`** (`4.281/T`) | **`-148 ops`** |
| `tiny` (16) | `57` (`1.267/T`) | `57` (`1.267/T`) | `0` |
| Standalone `net_merge` vs wave-3 store | `+0` (`0` improved, `18` tied) | **`-82`** (**`18` improved**, `20` tied) | **`-82 ops` cold** |

Winning strategies in `scored_v2.csv`: `rec_hub_v2*` (**350/1,000**), `mult_steiner_v2*` (**240/1,000**), `mixed_v2*` (**24**), `hybrid_shared_mult*` (**10**) — new v2 strategies won **624/1,000** puzzles.

Top standalone cold wins vs wave-3 store (zero Triwalk polish): `scored_0364` (`168 -> 150`, `-18`), `scored_0153` (`113 -> 103`, `-10`), `scored_0420` (`168 -> 159`, `-9`), `scored_0214` (`184 -> 178`, `-6`), `scored_0775` (`140 -> 135`, `-5`), plus 13 more puzzles (`-4` to `-1`).

---

## 5. Artifacts Produced (Ready for Store Ingestion / Cloud Scale-Out)

- Code: `cpp/struct_solver/recursive_hub_v2.hpp`, `cpp/struct_solver/shared_solver.hpp`, `cpp/struct_solver/bank_beam.hpp`, `cpp/struct_solver/portfolio.hpp`, `cpp/struct_solver/main.cpp`, `src/cpsat_recomb.py`.
- Probe #1: `runs/struct_solver/probe6_v2.csv`, `runs/struct_solver/probe6_v2_topk.jsonl`, `runs/struct_solver/probe6_v2_tw.csv`, `runs/struct_solver/probe6_tw_recomb.csv`, `runs/struct_solver/probe6_v2_recomb_tw.csv`.
- Benchmark #2 (`dev40_scored`): `runs/struct_solver/dev40_v2.csv`, `runs/struct_solver/dev40_v2_topk.jsonl`, `runs/struct_solver/dev40_v2_tw5.csv`, `runs/struct_solver/dev40_v2_recomb_direct.csv`, `runs/struct_solver/dev40_v2_recomb.csv`, `runs/struct_solver/dev40_v2_recomb_tw.csv`.
- Benchmark #3 (Full 1,000 scored): `runs/struct_solver/scored_v2.csv`, `runs/struct_solver/scored_v2_topk.jsonl`.

## 6. Cloud Scale-Out Recommendation (96-Core Machine)
On `dev40_scored`, `struct_v2` beat store cold on only 1/32 puzzles (`-5`), yet running the **3-stage hybrid pipeline** (`5s Triwalk basin-collapse on scored_v2 -> CP-SAT Recombiner pooling store + v2_tw5 + v2_topk + constructor_v1 -> 15s Triwalk polish`) jumped to **`-91 ops` across 14/32 puzzles** (`-73 ops` on the 8 `shared` puzzles alone = **-9.1 ops/shared puzzle**). Running this exact 3-stage pipeline across all 281 `shared`, 232 `mixed`, and 229 `multiplicative` scored puzzles (742 puzzles) on a 96-core box requires only **~4 minutes** for basin-collapse + **~8 minutes** for CP-SAT recombination + **~10 minutes** for Triwalk polish (~22 min total wall) and projects **`-1,500 to -2,500 ops`** net merge against the current wave-3 store.
