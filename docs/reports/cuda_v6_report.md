# CUDA D2 v6 GPU Engine Report (`TASK-25`)

## 1. Executive Summary

We upgraded, verified, and benchmarked the 100% original clean-room **CUDA D2/D3 Bloom Lateral Rebuild Engine** (`cuda/d2_engine/`, `sm_75` / C++20, `-lcudart -lpthread` only) from **v5 -> v6** on the local **NVIDIA GeForce RTX 2070** (8 GiB VRAM, 36 SMs, CUDA 13.5), starting from the Wave 6 baseline (`submissions/cleanroom_wave6_current.csv`, `dev40_scored` = **4,567 ops** across 32 puzzles / 802 targets; `hard6` = **1,642 ops**).

All v6 objectives were achieved and verified with **0 compiler warnings**, **13,916 / 13,916** unit tests passing, **0 reconstruction failures**, and **0 `eval_bench` errors**:

| Verified Artifact (`runs/cuda_d2/`) | Scope & Budget | Wave 6 Init | Final Ops | Delta vs Init | Improved / Tied / Regr. | `eval_bench` Errors | Wall Time |
|---|---|---:|---:|---:|---:|---:|---:|
| `hard6_v6_60s.csv` | **`hard6` (6 hardest 50-60b), 60s/p** | **1,642** | **1,624** | **-18** | **4 / 2 / 0** | **0** | **361.5s** |
| `dev40_v6_15s_stacked.csv` | **Full 32 `dev40_scored`, 15s/p** | **4,567** | **4,560** | **-7** | **4 / 28 / 0** | **0** | **356.7s** |
| `dev40_v6_best_merged.csv` | **Full 32 `dev40_scored` (15s + `hard6` 60s)** | **4,567** | **4,547** | **-20** | **6 / 26 / 0** | **0** | — |

Key highlights:
- **Broke the `scored_0610` 48-register wall:** `scored_0610` (`bits=60, ceil=1.000, peak_live=48`) dropped from **`320 -> 312` (`-8` ops, `10.06` ops/target)**, beating the `<= 315` target by 3 ops (`313` in just 15s verbose diagnostic, `312` at 60s).
- **Beat the `hard6 < 1,625` target:** `hard6` dropped from **`1,642 -> 1,624` (`-18` ops)**, led by `scored_0255` (`318 -> 310`, **-8 ops**) and `scored_0610` (`320 -> 312`, **-8 ops**), plus `scored_0865` (`260 -> 259`, **-1**) and `scored_0939` (`261 -> 260`, **-1**).
- **Strong gain against live concurrent `store/`:** Against the live workstream `store/` head (`4,551` ops on `dev40_scored` at eval time), `dev40_v6_best_merged.csv` contributes **`net_merge = -17` ops** (`-16` on `independent`, `-1` on `mixed`; projected post-merge store = **4,534 ops** on `dev40_scored`). *(Not ingested directly into `store/` per instructions; ready for orchestrator ingest.)*
- **Massive GPU throughput & VRAM scaling:** **156.7 billion** depth-2 values inserted across both runs (`74.95B` on `hard6`, `81.77B` on `dev40_scored`), **8.83 million** shifted Pollard-Rho divisor pairs probed in only `258 ms` total GPU time, **0** host-witness reconstruction failures across **2.05 million** verified GPU hits, **92%** live RTX 2070 compute utilization, and **3,104 / 8,192 MiB** VRAM (`bloom = 2048 MiB`, `max_d2_pairs = 20M`).

---

## 2. Root-Cause Diagnosis on `scored_0610` & v6 Architecture Upgrades

### Root Cause of v5's `peak = 52..60` Wall
Inspecting `scored_0610`'s 320-op program (`starts=[179, 195]`, 31 targets) revealed **318 non-start unique values + 2 existing recomputations** (`step 239: 16 = 195 - 179`, `step 289: 1 = 179 / 179`), with `peak_live = 48` at only 3 steps while tail steps `250..319` drop from 40 down to 2 live registers. In v5:
1. `try_splice_schedule` dropped existing recomputations (`!def_pos.count(res)`), immediately spiking live registers above 48 on every splice attempt.
2. `build_reg_safe_end_pool` lacked exact SSA liveness tracking around the target's original step and last bottleneck.
3. `num_theory.hpp` enumerated divisors in arbitrary prime order rather than balanced pairs near $\sqrt{Y}$, and did not overlap CPU Pollard-Rho factoring with GPU `build_d2`.

### Three v6 Upgrades (`cuda/d2_engine/`)

1. **Upgrade 1 — SSA-Preserving Splice, Liveness-Windowed `K` Pools, and Bounded Belady Rematerialization Rescue (`lateral_solver.hpp`, `lateral_solver.cpp`):**
   - Replaced the unique-value splice with an exact SSA representation (`SsaOp`, `compute_ssa_liveness`, `prune_dead_ssa`, `alloc_ssa_linear_scan`, `lift_kept_ssa_from_base`) that **preserves existing recomputations** and evaluates 5 candidate insertion windows (including the target's `orig_step` and true liveness valleys).
   - Added **bounded Belady rematerialization rescue (`try_belady_remat_ssa`)**: when a strict candidate saves $\ge 2$ ops but spikes peak live registers above $R = 48$, iteratively rematerializes cheap 1–2 op long-lived bottleneck values (`1 = r/r`, 1-op live-set recipes, original recipe, or 2-op live-set recipes) plus multi-order `reg_sched::schedule_fixed_dag` (`Mode::Thorough` with recomps) until peak $\le R$ with strictly shorter final length.
   - Added **liveness-windowed pools (`build_liveness_window_pools`)**: builds `K_tail` (values live or defined past the last `live >= R - 2` bottleneck) and `K_local` (values already live or low-peak-extended at `orig_step`), wired inline on register-blocked targets and in post-sweep pass 2B (including `query_d2_quot_nudge` on `K_win`).
   - **Impact:** Directly drove **9 Belady remat rescues** (`6` on `scored_0255`, `3` on `scored_0610`) and **1 windowed-K win** on `scored_0610` in `hard6_v6_60s`.

2. **Upgrade 2 — Overlapped GPU Shifted Pollard-Rho Factor Probe (`num_theory.hpp`, `gpu_d2_oracle.cuh`, `gpu_d2_oracle.cu`, `lateral_solver.cpp`):**
   - Upgraded `collect_divisor_pairs_for_goal` to sort primes largest-first, cap at 2,048 divisors $\le \sqrt{Y}$, and prioritize **75% most balanced pairs (closest to $\sqrt{Y}$) + 25% smallest-$a$ pairs**.
   - Added `build_shifted_factor_queries(X, K, S1, L, max_ops, time_budget_ms, 131072)` factoring $X$, $d \cdot X \le L$, $|X \pm k|$ (prioritizing closest $k$ to $X$ and small $k$), and $|X \pm s|$ for closest 512 $S_1$ neighbors + smallest 128 $S_1$ entries.
   - Split GPU D2 build into async 2-phase `build_d2_launch(...)` / `build_d2_finish()` so CPU shifted Pollard-Rho runs **completely overlapped** inside the ~90 ms GPU `build_d2` window (`45 ms` budget on full `K`, `18 ms` on `K_win`), plus standalone `query_divisor_pairs` and separate `q6d_ms` telemetry.
   - **Impact:** Probed **6.01 million** divisor pairs on `hard6` in only **119.9 ms** GPU time (**280** verified `6D_GOAL_MUL` hits) and **2.82 million** pairs on `dev40_scored` in **138.2 ms** (**128** verified hits) with zero wall-clock penalty.

3. **Upgrade 3 — VRAM Scaling (`bloom=2048 MiB`, `20M` D2 Pairs), CLI Flags, and Unit Tests (`gpu_d2_oracle.cuh`, `gpu_d2_oracle.cu`, `main.cpp`, `test_d2_engine.cpp`):**
   - Raised defaults to `bloom_mb = 2048` MiB (auto-clamped with $\ge 768$ MiB free headroom), `max_d2_pairs = 20,000,000`, `kMaxRawHits = 16,384`, `kMaxTailD1 = 4,000,000`, and `div_queries_cap = 131,072`.
   - Added `--no-windowed-k`, `--no-remat-rescue`, `--no-shifted-factor` CLI toggles and full v6 telemetry in stdout and `--bench-json`.
   - Added unit tests `test_v6_shifted_factor_and_async_overlap` and `test_v6_liveness_windows_and_remat_rescue`.
   - `make -C cuda/d2_engine clean all test` (`sm_75`, `-Wall -Wextra`): **0 compiler warnings**, **13,916 passed, 0 failed**.

---

## 3. Full `dev40_scored` Results (32 Puzzles, 15s/puzzle & Merged Best)

### Per-Family Breakdown (vs `submissions/cleanroom_wave6_current.csv`, 4,567 ops)

| Family | Puzzles | Wave 6 Baseline | v6 15s/p | Delta (15s) | v6 Merged (15s + `hard6` 60s) | Delta (Merged) |
|---|---:|---:|---:|---:|---:|---:|
| `independent` | 8 | 1,670 | 1,666 | -4 | **1,653** | **-17** |
| `mixed` | 8 | 1,346 | 1,345 | -1 | **1,345** | **-1** |
| `multiplicative` | 8 | 742 | 740 | -2 | **740** | **-2** |
| `shared` | 8 | 809 | 809 | 0 | 809 | 0 |
| **Total** | **32** | **4,567** | **4,560** | **-7** | **4,547** | **-20** |

### Per-Ceiling-Band Breakdown (`max(T) / limit`, vs Wave 6 Baseline)

| Ceiling Band | Puzzles | Wave 6 Baseline | v6 15s/p | Delta (15s) | v6 Merged | Delta (Merged) |
|---|---:|---:|---:|---:|---:|---:|
| `<= 0.5` | 12 | 1,353 | 1,352 | -1 | 1,352 | -1 |
| `0.5 - 0.7` | 4 | 715 | 715 | 0 | **714** | **-1** |
| `0.7 - 0.9` | 4 | 722 | 722 | 0 | 722 | 0 |
| `> 0.9` | 12 | 1,777 | 1,771 | -6 | **1,759** | **-18** |

### All Improved Puzzles on `dev40_scored`

| Puzzle ID | Family | Bits | Ceil Ratio | Wave 6 | v6 15s/p | v6 60s (`hard6`) | Best Delta | Peak Regs |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `scored_0255` | independent | 60 | 0.999 | 318 | 318 | **310** | **-8** | 48 |
| `scored_0610` | independent | 60 | 1.000 | 320 | 316 | **312** | **-8** | 48 |
| `scored_0220` | multiplicative | 42 | 0.938 | 115 | **114** | — | **-1** | 28 |
| `scored_0429` | multiplicative | 41 | 0.442 | 115 | **114** | — | **-1** | 27 |
| `scored_0865` | independent | 50 | 0.542 | 260 | 260 | **259** | **-1** | 48 |
| `scored_0939` | mixed | 60 | 1.000 | 261 | **260** | **260** | **-1** | 46 |

---

## 4. `hard6` 60s/Puzzle Detailed Breakdown

| Puzzle ID | Bits | Ceil | Wave 6 | v6 60s | Delta | Ops/T | Peak | Builds | Strict / Cone / Remat / WinK | Div Pairs Probed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| `scored_0255` | 60 | 0.999 | 318 | **310** | **-8** | 9.69 | 48 | 236 | 7 / 1 / **6** / 0 | 1,818,566 |
| `scored_0610` | 60 | 1.000 | 320 | **312** | **-8** | 10.06 | 48 | 172 | 6 / 1 / **3** / **1** (+1 qdrop) | 1,507,350 |
| `scored_0865` | 50 | 0.542 | 260 | **259** | **-1** | 8.09 | 48 | 408 | 1 / 1 / 0 / 0 | 446,641 |
| `scored_0661` | 50 | 0.735 | 249 | 249 | 0 | 7.78 | 48 | 477 | 0 / 0 / 0 / 0 | 324,546 |
| `scored_0939` | 60 | 1.000 | 261 | **260** | **-1** | 8.12 | 46 | 340 | 1 / 0 / 0 / 0 | 825,336 |
| `scored_0815` | 60 | 1.000 | 234 | 234 | 0 | 8.07 | 46 | 421 | 0 / 0 / 0 / 0 | 1,083,834 |
| **Total (`hard6`)** | — | — | **1,642** | **1,624** | **-18** | **8.64** | **48** | **2,054** | **15 / 3 / 9 / 1** | **6,006,273** |

**Strict wins by form on `hard6` (60s/p, 15 strict moves + 1 quench drop):**
- `D3_D2S1_D2`: **9**, `6B_D2K_D2`: **2**, `6C_GOAL_D2D2`: **1**, `4B_D2_K_K`: **1**, `7_REM_MITM`: **1**, `7_QUOT_SPLIT`: **1**.
- 10 of 15 strict moves were 7-op rebuilds and 3 were 6-op rebuilds, heavily rescued into `<= 48` registers by `try_splice_schedule_v6` (`remat = 9`).

---

## 5. GPU Utilization, VRAM, Throughput & Kaggle 2x T4 Readiness

| Metric | `hard6` (6p, 60s/p) | `dev40_scored` (32p, 15s/p) |
|---|---:|---:|
| Wall time | 361.54 s | 356.66 s |
| GPU D2 builds / target queries | 2,054 / 1,856 | 9,688 / 6,212 |
| Mean `build_d2` / `query_target` | 93.35 ms / 47.23 ms | 25.66 ms / 6.47 ms |
| Total D2 values inserted | **74.95 billion** | **81.77 billion** |
| Shifted Pollard-Rho pairs probed (`q6d_ms`) | **6,006,273** (`119.9 ms`) | **2,823,442** (`138.2 ms`) |
| CPU factoring time (overlapped inside `build_d2`) | 11,365 ms (vs 191,751 ms build) | 4,730 ms (vs 248,625 ms build) |
| Raw Bloom hits -> Verified hits | 263,757 -> 150,451 (57.0% prec.) | 6,103,012 -> 1,895,509 |
| Reconstruction failures | **0** | **0** |
| Live RTX 2070 telemetry (`nvidia-smi`) | — | **92% GPU util, 3,104 / 8,192 MiB VRAM, 115.1 W, 1,890 MHz** |

- **Kaggle 2x T4 (`sm_75`, 15,360 MiB/GPU) Ready:** Native `sm_75` build with 0 warnings, `<= 1` host thread per GPU, `--gpus 2` puzzle-level worker pool, and **3.1 GiB** peak VRAM at `bloom=2048 MiB, max_d2_pairs=20M` (leaves >12 GiB headroom per T4, or can scale directly to `--bloom-mb 4096 --max-d2-pairs 40000000` on T4!).

---

## 6. Verification & W&B Runs

All final CSV artifacts were independently verified with `.venv/bin/python3 -m src.eval_bench` (W&B group `cuda-d2-v6`, tags `cuda-v6`):
- `cuda-v6-hard6-60s`: `runs/cuda_d2/hard6_v6_60s.csv` -> `6/6` valid, `0` errors, **1,624 ops** (`-18` vs Wave 6, `-17` vs live store).
- `cuda-v6-dev40-15s-stacked`: `runs/cuda_d2/dev40_v6_15s_stacked.csv` -> `32/32` valid, `0` errors, **4,560 ops** (`-7` vs Wave 6).
- `cuda-v6-dev40-best-merged`: `runs/cuda_d2/dev40_v6_best_merged.csv` -> `32/32` valid, `0` errors, **4,547 ops** (`-20` vs Wave 6, **`net_merge = -17` vs live store `4,551`**).

## 7. Next Opportunities for v7 / Kaggle Scale-Out
1. **Run `cuda/d2_engine` v6 at 60s–120s/p on Kaggle 2x T4** across the full 1,000-puzzle `scored` benchmark (`--gpus 2 --bloom-mb 4096 --max-d2-pairs 40000000`) — `scored_0255` (`-8`) and `scored_0610` (`-8`) prove 60s scaling with Belady remat rescue unlocks huge wins on `peak_live==48`, `ceil > 0.9` puzzles.
2. **Convert `6D_GOAL_MUL` hits (`280` verified on `hard6`) into strict wins:** Many 6D shifted-factor hits currently land at `net_ops == budget` (lateral) or `budget - 1` on `peak==48` puzzles where `max_remat = 0`; adding a 1-remat peak-reducing lateral step or 2-target shared-factor `6D` hub could directly convert these into strict wins.
3. **Allow `max_remat` up to 4 on large `saving >= 5` cones** (e.g., `budget >= 10` cones where a 5–6 op rebuild spikes peak to ~55).
