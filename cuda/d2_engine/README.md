# Santa 2026 Clean-Room CUDA Depth-2 / Depth-3 Bloom Lateral Rebuild Engine (`d2_engine`)

100% original, clean-room C++20 / CUDA (`-arch=sm_75`) Depth-2 and Depth-3 Bloom filter & witness-recovery oracle paired with a CPU value-set lateral walk, redundancy quencher, and order-preserving linear-scan splice scheduler for Kaggle **Santa 2026 - The Elf Calculator**.

## Architecture

- **`gpu_d2_oracle.cuh` / `gpu_d2_oracle.cu`**:
  - **Full-`S1` + Strided `S1_d2` representation**: Uploads the full Depth-1 set `S1(K)` (up to `262,144` values) into GPU `d_S1` and open-addressing hash table `HT_S1`, while selecting a strided subset `d_S1_d2_idx` (capped at `|S1_d2| * |K| <= max_d2_pairs`, default `6,000,000`) for Depth-2 Bloom build and high-arity queries.
  - **2-half 64-bit-word blocked Bloom filter** (`--bloom-mb`, default `512` MiB; `1024` MiB on RTX 2070, `2048` MiB per T4 on Kaggle 2x T4) + exact GPU witness verification (`verify_raw_hits_kernel`) eliminating 100% of Bloom false positives (`0` reconstruction failures).
  - **14 exact & MITM rebuild tiers** covering 3-op through 9-op target rebuilds:
    - 3-op: `3A_D2_K` (`D2 op K`), `3B_S1_S1` (`S1 op S1`)
    - 4-op: `4A_D2_S1`, `4B_D2_K_K`, `4C_S1_S1_K`
    - 5-op: `5A_D2_S1_K`, `5B_D2_D2` (`D2 +- D2`), `5C_D2_MUL` (`D2 * D2`)
    - 6-op: `6A_S1S1_D2` (`S1 * S1 +- D2`), `6B_D2K_D2` (`D2 * K +- D2`), `6C_GOAL_D2D2` (shifted/exact-div `D2 +- D2`), `6D_GOAL_MUL` (divisor-driven)
    - 7-op D3-lite: `D3_D2S1_D2` (`D2 * S1 +- D2`)
    - 7–9 op Two-Stage Remainder MITM: `7_REM_MITM` (collects smallest remainders `R = |X - P|` during `6A`/`6B` into lock-free GPU buckets and re-queries top remainders against the same built `D2(K)` Bloom filter).
- **`lateral_solver.hpp` / `lateral_solver.cpp`**:
  - **Batch-4 opening sweep** (multi-target value-cone rebuild under a single GPU D2 build) + **iterative single-cone lateral walk & basin hopping** + **CPU redundancy quencher**.
  - **Order-preserving linear-scan splice scheduler (`try_splice_schedule`)**: Preserves the surviving instruction order of the current `<= 48`-register program and splices new target ops across 3 placement policies in `~0.1 ms/cand`, with `cpp/scheduler/reg_sched.hpp` fallback and ceiling-peak de-pressurization (`compact_program`) when peak reaches 48.
  - Every accepted state is independently verified with exact `__int128` arithmetic via `cpp/include/verifier.hpp` (`santa2026::verify_program`).
- **`fast_arith.hpp` / `num_theory.hpp` / `seed_constructor.hpp` / `io_utils.hpp` / `main.cpp`**:
  - Overflow-safe 64-bit arithmetic (`__umul64hi` / `__uint128_t`), Pollard-rho + Miller-Rabin factoring for `6D`/`5C` divisor queries, cold-start constructor fallback (when `--init` is omitted), and multi-GPU (`--gpus`) + Kaggle `--shard-spec` CLI runner.

## Portability & Clean-Room Guarantees

- Targets **Compute Capability 7.5 (`-arch=sm_75`)** for both local **RTX 2070** (8 GiB VRAM, CUDA 13.5) and **Kaggle 2x Tesla T4** (15 GiB VRAM/card, CUDA 13.0, g++ 13.3).
- Uses only standard CUDA intrinsics (`__umul64hi`, `atomicOr`, `atomicAdd`, `__ldg`, `__syncthreads`, `__shfl_down_sync`) and standard C++20 STL headers — zero CUDA 13.5-only intrinsics and zero external dependencies beyond `cudart`, `cpp/include/verifier.hpp`, and `cpp/scheduler/reg_sched.hpp`.
- Never reads `sample_submission.csv`.

## Build & Unit Tests

```bash
cd cuda/d2_engine
make -j2 all
./test_d2_engine
```

Unit tests verify `fast_div64`, GPU Bloom zero-false-accept witness recovery, all planted 3–6 op rebuild forms, and an end-to-end 40-bit puzzle shrink (`13,890 passed, 0 failed`).

## Usage

### Local RTX 2070 (single GPU, `dev40_scored` from Baseline #1)

```bash
./cuda/d2_engine/d2_engine \
  --puzzles data/puzzles.csv \
  --init runs/constructor/baseline_v1.csv \
  --ids benchmarks/dev40.json \
  --out-dir runs/cuda_d2/dev40_v4 \
  --bench-json runs/cuda_d2/dev40_scored_v4_bench.json \
  --seconds-per-puzzle 5.0 \
  --bloom-mb 1024 \
  --seed 42
```

Cross-check with the independent Python evaluator:

```bash
.venv/bin/python -m src.eval_bench --candidate runs/cuda_d2/dev40_v4 --suite dev40_scored
```

### Kaggle 2x Tesla T4 Batch Worker (`kaggle_ops/run_batch.py`)

Package `cuda/`, `cpp/`, and current best seeds (`store/best`):

```bash
.venv/bin/python kaggle_ops/run_batch.py package \
  --dataset-slug santa-2026-solver-bundle \
  --include cuda \
  --include cpp \
  --include src \
  --include store/best \
  --message "Add clean-room CUDA D2/D3 engine"
```

Launch 2 concurrent private GPU workers (4 T4 cards total, 2048 MiB Bloom filter per GPU):

```bash
.venv/bin/python kaggle_ops/run_batch.py launch \
  --mode gpu \
  --num-workers 2 \
  --accelerator NvidiaTeslaT4 \
  --batch-id wave2_cuda_d2 \
  --dataset-slug santa-2026-solver-bundle \
  --split scored \
  --threads 4 \
  --time-budget 7200 \
  --build-cmd "make -C cuda/d2_engine -j2 d2_engine" \
  --run-cmd "./cuda/d2_engine/d2_engine --shard-spec {shard_spec} --init store/best --out-dir {output_dir} --bench-json {output_dir}/bench_s{shard_index}.json --gpus {gpu_count} --bloom-mb 2048 --seconds-per-puzzle 20.0"
```

## Verified Benchmarks (RTX 2070, 5.0 s/puzzle, `--bloom-mb 1024`)

### Full `dev40` (initialized from clean-room Baseline #1)

| Suite | Puzzles | Valid | Init Ops | Final Ops | Delta | Ops/Target | Wall Time |
|---|---:|---:|---:|---:|---:|---:|---:|
| `dev40_scored` | 32 | **32/32** | 5,598 | **5,073** | **-525 (-9.38%)** | 6.980 -> **6.325** | 124.7 s |
| `dev40_practice` | 8 | **8/8** | 1,130 | **1,059** | **-71 (-6.28%)** | 6.726 -> **6.304** | 20.8 s |
| **`dev40` (all)** | **40** | **40/40** | **6,728** | **6,132** | **-596 (-8.86%)** | **6.936 -> 6.322** | **145.6 s** |

- `dev40_scored` GPU throughput: `2,797` D2 builds (`mean 22.39 ms`), `3,037` target queries (`mean 7.45 ms`), `21.60B` D2 values inserted, `421,549` verified GPU hits, **`0` reconstruction failures**, `206` strict moves, `329` lateral moves, `74` quench drops, `0` regressions (`30` improved, `2` tied).
- Per-family `dev40_scored` savings vs Baseline #1: `independent` `-113`, `mixed` `-172`, `shared` `-144`, `multiplicative` `-96`.
- Per-ceiling-band `dev40_scored` savings: `<=0.5` `-164`, `0.5-0.7` `-89`, `0.7-0.9` `-101`, `>0.9` `-171`.

### Hard 50–60 bit 10-Puzzle Progression (`hard10`, 5.0 s/puzzle)

| Version | Key Upgrade | Total Ops (Init 2,869) | Delta | Ops/Target | Mean Build | Mean Query |
|---|---|---:|---:|---:|---:|---:|
| v1 | Initial GPU D2 Bloom + CPU lateral walk | 2,721 | -148 | 8.777 | 126.7 ms | 160.5 ms |
| v2 | Strided `S1_d2` cap + faster kernels + Batch-4 | 2,685 | -184 | 8.661 | 40.3 ms | 61.1 ms |
| v3 | Full `S1` retained + tighter windows + `7_REM_MITM` | 2,643 | -226 | 8.526 | 42.1 ms | 21.6 ms |
| **v4** | **Order-preserving splice scheduler + peak-48 de-pressurizer** | **2,632** | **-237** | **8.490** | **42.2 ms** | **21.9 ms** |

## CLI Reference

| Flag | Default | Description |
|---|---:|---|
| `--puzzles <csv>` | — | Primary puzzles CSV (`data/puzzles.csv`) |
| `--practice-puzzles <csv>` | — | Optional second puzzles CSV (`data/practice_puzzles.csv`) |
| `--init <csv\|dir\|json>` | — | Optional seed programs (CSV, dir of `<id>.json`, or JSON map); cold-starts if omitted |
| `--out-dir <dir>` | — | Directory for verified per-puzzle `<id>.json` outputs |
| `--out-csv <csv>` | — | Optional submission CSV output (`id,program`) |
| `--bench-json <json>` | — | Detailed aggregate + per-puzzle benchmark JSON |
| `--ids <file\|list>` | all | `dev40.json`, `shard_spec.json`, text file, or comma-separated IDs |
| `--shard-spec <json>` | — | Kaggle worker `shard_spec.json` (auto-reads `puzzles_csv`, `practice_csv`, `puzzle_ids`) |
| `--seconds-per-puzzle <f>` | `5.0` | Time budget per puzzle in seconds |
| `--bloom-mb <int>` | `512` | Bloom filter VRAM in MiB per GPU (`1024` RTX 2070, `2048` Kaggle T4) |
| `--gpu <id>` / `--gpus <n>` | `0` / `1` | Single GPU device ID or multi-GPU parallel worker count (`--gpus 2` on Kaggle 2x T4) |
| `--max-d2-pairs <u64>` | `6000000` | Adaptive cap on `|S1_d2| * |K|` for D2 Bloom build and high-arity queries |
| `--s1s1-window <int>` | `64` | Max half-window for `6A` (`S1*S1 +- D2`) |
| `--no-d3-lite`, `--no-6c`, `--no-rem-mitm`, `--no-batch-sweep`, `--no-lateral` | off | Ablation flags to disable individual search tiers |
| `--seed <u64>` | `42` | Deterministic RNG seed |
| `--verbose` | off | Per-iteration search and scheduling diagnostics |
