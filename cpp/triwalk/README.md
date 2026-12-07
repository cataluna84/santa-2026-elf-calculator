# `cpp/triwalk` — Clean-Room C++20 Value-Graph Triwalk Annealing & Cone-LNS Engine

100% original, zero-external-dependency C++20 optimizer for Santa 2026 - The Elf Calculator.
Integrates `cpp/include/verifier.hpp` (`__int128` exact replay verifier) and `cpp/scheduler/reg_sched.hpp` (48-register DAG scheduler) directly in the inner loop.

## Build & Test

Compiles cleanly with zero warnings on both local workstation (`g++ 15.3.0`) and Kaggle CPU workers (`g++ 13.3.0`):

```bash
cd cpp/triwalk
make -j2
make test
```

Build flags: `-O3 -std=c++20 -march=native -fopenmp -Wall -Wextra -Wpedantic`.
Unit & regression test suite (`./test_triwalk`): **45 passed, 0 failed** (covers forward closure, descendant-only quench exact equivalence, ceiling-safe division MITM, multi-target bridge/tabu, high-ceiling edge cases, CSV/JSON roundtrip, and Layer-5 beam acyclicity on hard real puzzles).

## Architecture

- **`value_set.hpp`**: Generation-stamped flat open-addressed hash maps/sets (`StampedU64Map`, compact 12-byte/slot `StampedU64Set`), exact Horn-SAT forward closure, exact monotonicity-accelerated descendant-only DAG quencher (`can_remove_helper_exact` + `quench_value_set`), fast bounded inner-loop quencher (`fast_quench_value_set`), exact cone destruction (`destroy_cone`), fast $O(|T|\cdot|V|)$ DAG target exclusive costs, and Zobrist cycle detection.
- **`rebuilder.hpp`**: `PoolIndex` for $S_1(K)$ with $O(1)$-clear zero-copy temporary overlay (`add_overlay_values` / `clear_overlay`), split-range Cost-2 and budgeted split-range Cost-3A with ceiling-safe division ($T \cdot w \le \min(L, \max S_1)$), prioritized Cost-3B caterpillar + Cost-3C algebraic self-reuse, Layer-4 $K \times S_1$ + $S_1 \times S_1$ product-residue search + shifted factoring + residue harvesting, Layer-5 acyclic (`solved_mask`) residue-seeded ceiling-aware backward beam search with 2-subgoal divmod splits, and zero-copy multi-target joint rebuild with hub discovery ($B_1$ bridge intersection, pairwise/shifted GCDs, continued-fraction convergents, shared quotients).
- **`seeder.hpp`**: Standalone clean-room seed generator (structural hub harvest, start-derived high-radix bases, ceiling-safe binary/Horner fallback) used when `--init` is omitted or missing a puzzle.
- **`engine.hpp`**: Multi-island OpenMP Value-Graph Triwalk Annealing + Cone-LNS + Joint-Hub optimizer (`outer * islands <= threads` enforced strictly):
  - **Move 1 (Cone-LNS)**: 1–3 target exclusive cone destroy & joint rebuild.
  - **Move 2 (Triwalk Lateral Basin Hopping)**: Tabu helper/cone rewrite forcing genuinely new value sets + immediate quench + cyclic SA + Zobrist cycle avoidance.
  - **Move 3 (Joint Shared-Hub Swap)**: Replaces a shared helper ($\ge 2$ consumers) with nearby, scaled, 1-op $S_1(K)$, or GCD/CF/bridge hubs using zero-copy overlay trials.
  - **Move 4 (Register-Wall Soft-Penalty + Thorough/Recomputation Rescue)**: Every candidate is scheduled by `reg_sched::try_schedule_48`; strict length records hitting 49–53 regs escalate to `reg_sched::Mode::Thorough` with bounded `max_recomputations <= min(4, savings - 1)`, plus end-of-island rescue of the shortest soft-register state (`best_soft_V`).
- **`io.hpp` & `triwalk_cli.cpp`**: RFC-4180 CSV parser/writer, comma-separated `--init` (CSV / dir / JSON), `--ids` filter (`dev40.json` + sibling `practice_puzzles.csv` auto-discovery), dual verification (`reg_sched::verify_program` + `santa2026::verify_program_json`), and `--save-lineages` JSONL export for downstream CP-SAT recombination.

## Paired `dev40` Benchmarks (Warm-Started from Clean-Room Baseline #1)

All runs verified 100% valid (`40/40` on `dev40`, `32/32` on `dev40_scored`) via `.venv/bin/python -m src.eval_bench` (3 local threads, `--seed 42`):

| Run | Budget | `dev40` (40p, 970T) | `dev40_scored` (32p, 802T) | Delta vs Baseline #1 (`5,598`) | Ops/T (`dev40_scored`) |
|---|---:|---:|---:|---:|---:|
| Baseline #1 (`TASK-1`) | — | 6,728 | 5,598 | 0 | 6.9800 |
| Ablation: `--no-lateral` | 5s/p | 6,226 | 5,151 | -447 (31/32 imp) | 6.4227 |
| Ablation: `--max-destroy 1` | 5s/p | 6,170 | 5,126 | -472 (32/32 imp) | 6.3915 |
| Ablation: `--no-hub-swap` | 5s/p | 6,170 | 5,107 | -491 (32/32 imp) | 6.3678 |
| Full Engine (default, `soft=50`) | 5s/p | 6,156 | 5,101 | -497 (32/32 imp) | 6.3603 |
| Ablation: `--no-soft-reg` | 5s/p | 6,141 | 5,098 | -500 (32/32 imp) | 6.3566 |
| **Full Engine (default, `soft=50`)** | **30s/p** | **6,017** | **4,979** | **-619 (32/32 imp)** | **6.2082** |

## CLI Usage

```bash
# Paired dev40 warm-start from Baseline #1 (<= 3 local threads)
./cpp/triwalk/triwalk \
  --puzzles data/puzzles.csv \
  --init runs/constructor/baseline_v1.csv,runs/constructor/practice_v1.csv \
  --ids benchmarks/dev40.json \
  --seconds-per-puzzle 30 \
  --threads 3 \
  --seed 42 \
  --out-dir runs/triwalk/dev40_30s \
  --out-csv runs/triwalk/dev40_30s.csv \
  --save-lineages runs/triwalk/dev40_30s_lineages

# Full 1,000-puzzle scored batch run (e.g. Kaggle 4-vCPU worker)
./cpp/triwalk/triwalk \
  --puzzles data/puzzles.csv \
  --init runs/constructor/baseline_v1.csv \
  --seconds-per-puzzle 30 \
  --threads 4 \
  --seed 42 \
  --out-dir runs/triwalk/scored_30s \
  --out-csv runs/triwalk/scored_30s.csv \
  --save-lineages runs/triwalk/scored_30s_lineages
```

Ablation & tuning flags: `--seed-only`, `--no-lateral`, `--max-destroy <1|2|3>`, `--no-hub-swap`, `--no-soft-reg`, `--soft-reg-cap <48..54>`, `--islands <K>`.
