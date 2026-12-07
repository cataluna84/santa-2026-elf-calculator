# CUDA Depth-2 / Depth-3 Bloom Lateral Rebuild Engine (`TASK-6`)

**Status:** Complete & Verified (2026-12-06)  
**Codebase:** `cuda/d2_engine/` (`d2_engine`, `test_d2_engine`, `Makefile`, `README.md`)  
**Benchmark Artifacts:** `runs/cuda_d2/dev40_v4/`, `runs/cuda_d2/dev40_scored_v4_bench.json`, `runs/cuda_d2/dev40_practice_v4_bench.json`, `runs/cuda_d2/hard10_v{1..4}_bench.json`

---

## 1. Executive Summary

Built a 100% clean-room C++20 / CUDA (`-arch=sm_75`) Depth-2 and Depth-3 Bloom filter & exact witness-recovery oracle paired with a CPU value-set lateral walk, redundancy quencher, and order-preserving linear-scan splice scheduler.

- **Independent Python `src.eval_bench` verification on full `dev40` (initialized from clean-room Baseline #1, 5.0 s/puzzle, RTX 2070, `--bloom-mb 1024`):**
  - **`dev40_scored` (32 puzzles):** **`5,598 -> 5,073` ops (`-525` ops, `-9.38%`, `6.980 -> 6.325` ops/target)**, **32/32 valid**, `30` improved, `2` tied, `0` regressed, `124.7 s` wall time.
  - **`dev40_practice` (8 puzzles):** **`1,130 -> 1,059` ops (`-71` ops, `-6.28%`, `6.726 -> 6.304` ops/target)**, **8/8 valid**, `20.8 s` wall time.
  - **Combined `dev40` (40 puzzles):** **`6,728 -> 6,132` ops (`-596` ops, `-8.86%`, `6.322` ops/target)**, **40/40 valid**.
- **GPU Throughput (`dev40_scored`, 32 puzzles):** `2,797` GPU D2 Bloom builds (`mean 22.39 ms`), `3,037` GPU target queries (`mean 7.45 ms`), `21.60 billion` D2 values inserted, `421,549` verified GPU hits, **`0` reconstruction failures**.
- **Unit & Integration Tests:** `13,890 passed, 0 failed`, zero compiler warnings (`g++ -O3 -std=c++20 -Wall -Wextra`, `nvcc -O3 -std=c++20 -arch=sm_75`).
- **Portability:** Verified zero CUDA 13.5-only intrinsics and zero external dependencies beyond `cudart`, `cpp/include/verifier.hpp`, and `cpp/scheduler/reg_sched.hpp`; ready for both local RTX 2070 (CUDA 13.5) and Kaggle 2x Tesla T4 (CUDA 13.0, `g++ 13.3`, `--gpus 2 --bloom-mb 2048 --shard-spec ...`).

---

## 2. Key Architectural Findings & Optimizations

Four iterative architectural improvements on the 10 hardest 50–60 bit `dev40` puzzles (`hard10`, 5.0 s/puzzle, init `2,869` ops) drove savings from `-148` to `-237` ops while speeding up GPU queries by **7.4x**:

| Version | Key Architectural Change | Hard10 Ops | Delta vs Init | Ops/Target | Mean Build | Mean Query |
|---|---|---:|---:|---:|---:|---:|
| v1 | 2-half blocked Bloom filter + exact GPU witness verification + CPU lateral walk | 2,721 | -148 | 8.777 | 126.7 ms | 160.5 ms |
| v2 | Adaptive `|S1_d2|*|K| <= 6M` cap + tighter query kernels + Batch-4 sweep | 2,685 | -184 | 8.661 | 40.3 ms | 61.1 ms |
| v3 | Retain **full `S1`** on GPU (`HT_S1`, `3B`/`4A`/`6A`/`D3-B`) + strided `S1_d2` + **Tier 7–9 `7_REM_MITM`** | 2,643 | -226 | 8.526 | 42.1 ms | 21.6 ms |
| **v4** | **Order-preserving linear-scan splice scheduler (`try_splice_schedule`) + peak-48 de-pressurizer** | **2,632** | **-237** | **8.490** | **42.2 ms** | **21.9 ms** |

### Two High-Impact Findings Relevant to Other Tracks (`TASK-7`, `TASK-8`)

1. **Register-Ceiling Scheduling Wall on 60-bit Independent Puzzles (`scored_0255`, `scored_0610`):**
   - Re-scheduling an entire unordered `value_set` from scratch via `reg_sched::try_schedule_48` frequently rejected valid 60-bit GPU improvements with `peak = 49..52` even when the incumbent program already had a `<= 45`-register schedule.
   - **Fix (`try_splice_schedule`):** Preserving the surviving instruction order of the incumbent program and splicing only the new target's `<= 32` ops across 3 placement policies (eager, clustered-at-latest-leaf, end-of-program) with exact linear-scan allocation (`~0.1 ms/cand`), paired with a 20 ms `reg_sched::compact_program` peak-minimization pass whenever `peak == 48`, boosted combined savings on `scored_0255` + `scored_0610` from **`-6` ops (pre-splice) to `-20..-21` ops**.
2. **Two-Stage Small-Remainder MITM (`7_REM_MITM`) Reuses the Existing D2 Bloom Filter at ~1.3 ms/target:**
   - During `6A` (`S1*S1`) and `6B` (`D2*K`), lock-free GPU buckets capture the smallest remainders `R = |X - P|` and query the top remainders against the *already-built* `D2(K)` Bloom filter in 1–5 ops. On `dev40_scored`, `7_REM_MITM` produced `4,453` verified hits and **`16` accepted wins** (including 7-, 8-, and 9-op rebuilds on 60-bit Horner targets) at `0.81 s` total GPU time across all 32 puzzles.

---

## 3. Verified `dev40` Breakdown (`src.eval_bench`)

### By Family (`dev40_scored`, 32 puzzles)

| Family | Valid | Ops | Ops/Target | Bank/Excess Ops/T | Peak=48 Count | Delta vs Baseline #1 |
|---|---:|---:|---:|---:|---:|---:|
| `independent` | 8/8 | 1,757 | 8.655 | 7.655 | 5 | **-113** |
| `mixed` | 8/8 | 1,433 | 7.129 | 6.129 | 4 | **-172** |
| `shared` | 8/8 | 1,082 | 5.437 | 4.437 | 0 | **-144** |
| `multiplicative` | 8/8 | 801 | 4.025 | 3.025 | 0 | **-96** |
| **Total** | **32/32** | **5,073** | **6.325** | **5.325** | **9** | **-525** |

### By Ceiling Band (`max(T)/value_limit`, `dev40_scored`)

| Ceiling Band | Valid | Ops | Ops/Target | Peak=48 Count | Delta vs Baseline #1 |
|---|---:|---:|---:|---:|---:|
| `<= 0.5` | 12/12 | 1,477 | 5.553 | 2 | **-164** |
| `0.5 - 0.7` | 4/4 | 756 | 5.906 | 2 | **-89** |
| `0.7 - 0.9` | 4/4 | 845 | 6.814 | 1 | **-101** |
| `> 0.9` | 12/12 | 1,995 | 7.025 | 4 | **-171** |

### Accepted Strict Wins by GPU Rebuild Form (`dev40_scored`, 206 strict + 74 quench drops)

`4B_D2_K_K` (38), `6A_S1S1_D2` (33), `5A_D2_S1_K` (24), `5B_D2_D2` (20), `6D_GOAL_MUL` (16), `7_REM_MITM` (16), `6B_D2K_D2` (13), `D3_D2S1_D2` (12), `4A_D2_S1` (11), `6C_GOAL_D2D2` (9), `3A_D2_K` (4), `4C_S1_S1_K` (4), `3B_S1_S1` (2).

Notable 55–60 bit single-puzzle drops in 5.0 s: `scored_0876` (`272 -> 227`, `-45`), `scored_0692` (`271 -> 235`, `-36`), `scored_0923` (`259 -> 224`, `-35`), `scored_0361` (`204 -> 174`, `-30`), `scored_0693` (`203 -> 174`, `-29`), `scored_0939` (`296 -> 268`, `-28`, `ceil=1.000`), `practice_0088` (`202 -> 175`, `-27`), `scored_0531` (`241 -> 214`, `-27`).

---

## 4. Handoff & Deployment Notes

- **Store ingestion:** `runs/cuda_d2/dev40_v4/` contains all 40 verified `<id>.json` programs (32 scored + 8 practice) ready to evaluate or ingest into `store/`.
- **Kaggle 2x T4 batch runs:** Compatible directly with `kaggle_ops/run_batch.py` (`--shard-spec {shard_spec} --init store/best --out-dir {output_dir} --gpus {gpu_count} --bloom-mb 2048`). Building on Kaggle requires only `make -C cuda/d2_engine -j2 d2_engine` (auto-detects `/usr/local/cuda/bin/nvcc`, CUDA 13.0, `-arch=sm_75`, `g++ 13.3`).
- **Composability:** Runs warm-started from *any* clean-room program directory/CSV (`TASK-1` constructor, `TASK-7` structural solver, `TASK-8` Triwalk/Cone-LNS, or `store/best`) and monotonically improves programs with exact `__int128` verification.
