# CUDA D2 v5 GPU Engine Report (`TASK-9`)

## 1. Executive Summary

We repaired, upgraded, verified, and benchmarked the 100% original clean-room **CUDA D2/D3 Bloom Lateral Rebuild Engine** (`cuda/d2_engine/`, `sm_75` / C++20) on the local **NVIDIA GeForce RTX 2070** (8 GiB VRAM, 36 SMs, CUDA 13.5) against the Wave 6 store head (`submissions/cleanroom_wave6_current.csv`, `dev40_scored` = **4,594 ops** across 32 puzzles / 802 targets; baseline was 4,596 prior to a concurrent `-2` update on `scored_0255`).

| Verified Artifact (`runs/cuda_d2/`) | Scope & Budget | Wave 6 Init | Final Ops | Delta vs Store | Improved / Tied / Regr. | `eval_bench` Errors | Wall Time |
|---|---|---:|---:|---:|---:|---:|---:|
| `dev40_v5_base_10s.csv` | 16 `indep+mixed`, 10s/p (v5-base) | 3,045 | 3,033 | **-12** | 7 / 9 / 0 | 0 | 121.5s |
| `dev40_v51_ab_10s.csv` | 16 `indep+mixed`, 10s/p (v5 upgraded) | 3,043 | 3,023 | **-20** | 9 / 7 / 0 | 0 | 135.0s |
| `dev40_v5_15s_stacked.csv` | **Full 32 `dev40_scored`, 15s/p** | **4,594** | **4,575** | **-19** | **8 / 24 / 0** | **0** | **352.1s** |
| `hard6_v5_60s.csv` | **`hard6` (6 hardest 50-60b), 60s/p** | **1,661** | **1,642** | **-19** | **5 / 1 / 0** | **0** | **328.3s** |
| `dev40_v5_best_merged.csv` | **Full 32 `dev40_scored` (15s + `hard6` 60s)** | **4,594** | **4,567** | **-27** | **9 / 23 / 0** | **0** | — |

Key highlights:
- **Zero regressions, zero errors, zero host-witness reconstruction failures** across **2,512,180+ verified GPU hits** (`dev40_15s` + `hard6_60s`) and **144.8 billion** depth-2 values inserted into GPU VRAM Bloom filters.
- **Strong 60s GPU scaling on 50-60b `peak_live==48` puzzles:** `hard6` improved from **`-11` ops at 15s/p** to **`-19` ops at 60s/p** (`+73%` extra savings), headlined by `scored_0255` (`bits=60, ceil=0.999`) dropping **`325 -> 318` (`-7` ops, `9.94` ops/target)**.
- **Kaggle 2x T4 (`sm_75`, 15,360 MiB VRAM/GPU) ready:** Compiles cleanly for `sm_75` with 0 warnings, passes **13,902 / 13,902** GPU unit tests, peaks at only **2,309 MiB VRAM** at `bloom=1024 MiB`, and supports native `--gpus 2` puzzle-level parallelism.

---

## 2. Architecture & Engine Upgrades (`cuda/d2_engine/`)

1. **Build Fix & Unit Test Expansion (`gpu_d2_oracle.cuh`, `test_d2_engine.cpp`):**
   - Fixed the return-type mismatch on `query_joint_pair_hubs` (`double` -> `GpuQueryStats`).
   - Added `test_v5_quot_nudge_and_joint_hubs` covering planted ceiling-safe `FORM_7_D2_QUOT_NUDGE`, `QuotSplitCand`, and 2-target Mode 1 `JointPairHit` scheduled via `reg_sched::try_schedule_48` and verified via `santa2026::verify_program`.
   - `make -C cuda/d2_engine clean all test`: **0 warnings, 13,902 passed, 0 failed**. On the 2s synthetic 55-bit 10-target integration test, final length improved from `193 -> 133` (v5-base) to `193 -> 121..129` (upgraded).

2. **GPU Throughput, Occupancy & VRAM Capacity (`fast_arith.hpp`, `gpu_d2_oracle.cuh`, `gpu_d2_oracle.cu`):**
   - Marked `modinv64_odd` and `make_fast_div64` `__host__ __device__` and added `build_s1_tables_kernel` to build `d_S1_f`, `d_S1_div`, and `d_htS1` directly on GPU from pinned host buffers (`p_S1`, `p_S1_d2_idx`), eliminating ~25 MiB H2D copies and CPU hash/FastDiv preprocessing per build.
   - Removed 24 KiB `__shared__ FastDiv64 sK_div[kMaxK]` from all 8 streaming D2 kernels (reading `d_K_div` via L1/TEX cache), doubling `sm_75` SM occupancy from 50% to 100%.
   - Raised default capacity to `bloom_mb = 1024` MiB (auto-clamped to free VRAM) and `max_d2_pairs = 12,000,000` (~30-45M D2 entries per build).
   - Balanced 3-op vs 4-op prefix scoring in `get_small_remainders` and widened Mode 2 hub bounds in `query_joint_pair_hubs`.

3. **Full v5 Algorithmic Wiring (`lateral_solver.cpp`, `main.cpp`):**
   - **Tier 7/8/9 Remainder MITM + Ceiling-Safe Quotient-Split & Exact-Div 6A:** Added `c.kind == 2` (`D2*S1` remainders) verification and 5-op deep remainder queries (`budget >= 9`), wired `run_quot_split_mitm` (`get_quot_splits()` + `query_6a_only()`), raised `max_ops` cap `7 -> 8` (unlocking 8-op `d1*d2 +- d3` in `query_d2_quot_nudge_kernel`), and raised deep lateral perturbation budget cap `7 -> 12`.
   - **Section 3A: Shared-Helper Cone Destroy:** Discovers intermediates whose removal breaks 2 or 3 targets (`b_cone > sum(b_i)`), builds `D2(K_cone)` once, and jointly rebuilds via GPU 2-target hubs + bidirectional sequential rebuild (contributed **6** strict wins in 10s A/B, **5** in 15s `dev40_scored`, and **3** in 60s `hard6`).
   - **Section 3B: 2-Target Joint GPU D2 Hub Discovery:** Runs Dirichlet + Shared-D2 Mode 1/Mode 2 hub search on independent/mixed target pairs (`b_pair == b1 + b2`).
   - **Section 2B: Post-Sweep Register-Safe End-Pool (`K_safe`) Fallback:** For `peak_live >= 47` targets whose full-`K` strict hits fail 48-register scheduling, runs a fast post-sweep GPU pass on values live past the last `live >= 45` bottleneck without delaying the primary target sweep.
   - **Observability & Budget Discipline:** Added per-form telemetry for all 17 `HitForm`s, cone/joint move counters, CLI toggle flags, and tight per-puzzle deadline checks.

---

## 3. Full `dev40_scored` Results (32 Puzzles, 15s/puzzle & Merged Best)

### Per-Family Breakdown (`eval_bench --suite dev40_scored`)

| Family | Puzzles | Wave 6 Store | v5 15s/p | Delta (15s) | v5 Merged (15s + `hard6` 60s) | Delta (Merged) |
|---|---:|---:|---:|---:|---:|---:|
| `independent` | 8 | 1,688 | 1,678 | -10 | **1,670** | **-18** |
| `mixed` | 8 | 1,355 | 1,346 | -9 | **1,346** | **-9** |
| `shared` | 8 | 809 | 809 | 0 | 809 | 0 |
| `multiplicative` | 8 | 742 | 742 | 0 | 742 | 0 |
| **Total** | **32** | **4,594** | **4,575** | **-19** | **4,567** | **-27** |

### Per-Ceiling-Band Breakdown (`max(T) / limit`)

| Ceiling Band | Puzzles | Wave 6 Store | v5 15s/p | Delta (15s) | v5 Merged | Delta (Merged) |
|---|---:|---:|---:|---:|---:|---:|
| `<= 0.5` | 12 | 1,354 | 1,353 | -1 | 1,353 | -1 |
| `0.5 - 0.7` | 4 | 724 | 716 | -8 | **715** | **-9** |
| `0.7 - 0.9` | 4 | 728 | 722 | -6 | **722** | **-6** |
| `> 0.9` | 12 | 1,788 | 1,784 | -4 | **1,777** | **-11** |

### All Improved Puzzles on `dev40_scored`

| Puzzle ID | Family | Bits | Ceil Ratio | Wave 6 | v5 15s/p | v5 60s (`hard6`) | Best Delta | Peak Regs |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `scored_0255` | independent | 60 | 0.999 | 325 | 325 | **318** | **-7** | 48 |
| `scored_0865` | independent | 50 | 0.542 | 265 | 261 | **260** | **-5** | 48 |
| `scored_0531` | mixed | 55 | 0.526 | 205 | **201** | — | **-4** | 45 |
| `scored_0661` | independent | 50 | 0.735 | 253 | **249** | **249** | **-4** | 48 |
| `scored_0692` | mixed | 59 | 0.863 | 216 | **214** | — | **-2** | 48 |
| `scored_0939` | mixed | 60 | 1.000 | 263 | **261** | **261** | **-2** | 47-48 |
| `scored_0350` | independent | 30 | 0.938 | 59 | **58** | — | **-1** | 17 |
| `scored_0703` | independent | 40 | 0.315 | 192 | **191** | — | **-1** | 41 |
| `scored_0815` | mixed | 60 | 1.000 | 235 | **234** | **234** | **-1** | 46 |

---

## 4. `hard6` Scaling Study (15s vs 60s per Puzzle)

| Puzzle ID | Bits | Ceil | Wave 6 | 15s/p | Delta (15s) | 60s/p | Delta (60s) | Extra 15s->60s | 60s Builds / Strict / Cone |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `scored_0255` | 60 | 0.999 | 325 | 325 | 0 | **318** | **-7** | **-7** | 168 / 4 / 1 |
| `scored_0610` | 60 | 1.000 | 320 | 320 | 0 | 320 | 0 | 0 | 88 / 0 / 0 |
| `scored_0661` | 50 | 0.735 | 253 | 249 | -4 | **249** | **-4** | 0 | 614 / 4 / 1 |
| `scored_0865` | 50 | 0.542 | 265 | 261 | -4 | **260** | **-5** | **-1** | 495 / 5 / 0 |
| `scored_0939` | 60 | 1.000 | 263 | 261 | -2 | **261** | **-2** | 0 | 435 / 2 / 1 |
| `scored_0815` | 60 | 1.000 | 235 | 234 | -1 | **234** | **-1** | 0 | 441 / 1 / 0 (peak 48->46) |
| **Total (`hard6`)** | — | — | **1,661** | **1,650** | **-11** | **1,642** | **-19** | **-8** | **2,241 / 16 / 3** |

**Strict wins by form on `hard6` (60s/p, 16 strict moves total):**
- `D3_D2S1_D2`: **5**, `6A_S1S1_D2`: **3**, `6B_D2K_D2`: **2**, `6C_GOAL_D2D2`: **2**, `5B_D2_D2`: **2**, `7_REM_MITM`: **1**, `7_D2_QNUDGE`: **1**.
- Both 7-op deep forms (`7_REM_MITM` and the new ceiling-safe v5 `7_D2_QNUDGE`) converted strict wins on 50-60b puzzles at 60s.

**Diagnostic finding on `scored_0610` (`320` ops, `peak_live == 48`):**
- GPU search is *not* algebraically starved on `scored_0610`: verbose traces show `44` mathematically valid strict candidates (`|V| = 315..319`, up to `-5` ops) on the very first target.
- Every candidate failed 48-register scheduling (`peak = 52..60 > 48`) because `scored_0610`'s current DAG is globally packed at 48 live registers and arbitrary full-`K` hits resurrect dead intermediates across the bottleneck.
- **Recommended next research direction (GPU+CPU synergy):** Couple `d2_engine` with a register-pressure-reducing CPU pass (or CP-SAT / simulated-annealing schedule repack to open 2-3 free registers on `scored_0610` before re-running GPU D2, or build `D2` over temporally localized windows around each target's live hole).

---

## 5. GPU Utilization, VRAM & Throughput Telemetry (RTX 2070 `sm_75`)

Sampled live via `nvidia-smi` every 3s during both full runs (`<= 1` host CPU thread used):

| Metric | `dev40_scored` (32p, 15s/p) | `hard6` (6p, 60s/p) |
|---|---:|---:|
| Wall time | 352.14 s | 328.26 s |
| GPU D2 builds / target queries | 10,460 / 6,674 | 2,241 / 2,000 |
| Mean `build_d2` / `query_target` | 21.53 ms / 5.47 ms | 69.16 ms / 35.45 ms |
| Total D2 values inserted | **82.23 billion** | **62.61 billion** |
| Sustained D2 insert rate (end-to-end / build-only) | **233.5M/s** / **365.1M/s** | **190.7M/s** / **404.0M/s** |
| Raw Bloom hits -> Verified hits | 6,712,086 -> 2,217,725 | 448,578 -> 294,455 |
| Reconstruction failures | **0** | **0** |
| GPU compute util (mean / p50 / p90 / max) | **77.1% / 82% / 90% / 92%** | **71.3% / 86% / 89% / 90%** |
| VRAM used (mean / peak of 8,192 MiB) | **2,073 / 2,214 MiB** | **2,102 / 2,309 MiB** |
| Board power (mean / peak) | 96.5 W / 126.1 W | 98.1 W / 132.1 W |
| Peak SM boost clock | 1,890 MHz | 1,890 MHz |

Time breakdown on `hard6` (60s/p, 328.3s wall): `build_d2` 155.0s (47.2%), `query_total` 70.9s (21.6%), `sched` 46.7s (14.2%), `cpu_s1` 17.1s (5.2%), `rem_mitm` 10.0s (3.0%), `joint` 7.9s (2.4%), `quot_split` 1.1s (0.3%).

---

## 6. Kaggle 2x T4 (`sm_75`) Deployment Readiness

- **Exact architecture match:** Built with `-arch=sm_75` (Turing, identical to Tesla T4; 40 SMs vs RTX 2070's 36 SMs, 15,360 MiB VRAM/GPU vs 8,192 MiB). No external libraries beyond `libcudart` and `libpthread`.
- **VRAM headroom for larger Bloom tables:** Peak VRAM at `bloom=1024 MiB, max_d2_pairs=12M` is only **2.31 GiB**. On Kaggle T4 (15 GiB/GPU), we can safely run `--bloom-mb 3072 --max-d2-pairs 24000000` (or `4096 / 32M`) with ~2x deeper D2 coverage and even lower Bloom false-positive rates.
- **Native dual-GPU command (1,000-puzzle production sweep):**
  ```bash
  make -C cuda/d2_engine clean all test CUDA_ARCH=sm_75
  ./cuda/d2_engine/d2_engine \
    --puzzles data/puzzles.csv \
    --init submissions/cleanroom_wave6_current.csv \
    --gpus 2 \
    --seconds-per-puzzle 45 \
    --bloom-mb 2048 \
    --max-d2-pairs 20000000 \
    --out-csv runs/cuda_d2/full1000_v5_t4x2.csv \
    --bench-json runs/cuda_d2/full1000_v5_t4x2_bench.json
  ```
- **Throughput projection on 2x T4:** Focusing 45-60s/p on the ~500 `independent + mixed` puzzles (where 100% of Wave 6 GPU gains occurred; `shared` and `multiplicative` can run a fast 5s check or be skipped) completes in **~3.1-4.2 hours wall** on a single 2x T4 Kaggle session (well within Kaggle's 12h limit), with projected full-1000 lift of **~600-900 ops** stacked on Wave 6 (`-27` ops on 16/32 `dev40_scored` extrapolates cleanly across ~500 `independent + mixed` puzzles).

---

## 7. Verified Deliverables (Ready for Store Ingestion Review)

*(Per constraints, `store/` was not modified directly.)*

- `runs/cuda_d2/dev40_v5_base_10s.csv` (+ `_bench.json`): 16 `indep+mixed`, 10s/p v5-base (`3,045 -> 3,033`, `-12`, 0 errors)
- `runs/cuda_d2/dev40_v51_ab_10s.csv` (+ `_bench.json`): 16 `indep+mixed`, 10s/p v5-upgraded (`3,043 -> 3,023`, `-20`, 0 errors)
- `runs/cuda_d2/dev40_v5_15s_stacked.csv` (+ `_bench.json`, `_gpu_telemetry.csv`): full 32 `dev40_scored`, 15s/p (`4,594 -> 4,575`, `-19`, 32/32 valid, 0 errors)
- `runs/cuda_d2/hard6_v5_60s.csv` (+ `_bench.json`, `_gpu_telemetry.csv`): `hard6`, 60s/p (`1,661 -> 1,642`, `-19`, 6/6 valid, 0 errors)
- `runs/cuda_d2/dev40_v5_best_merged.csv`: best-of merged full 32 `dev40_scored` (`4,594 -> 4,567`, **`-27` ops vs store head**, 32/32 valid, 0 errors)
- `runs/cuda_d2/cuda_v5_report.md` (and Shared File Space: `cuda_v5_report.md`)
