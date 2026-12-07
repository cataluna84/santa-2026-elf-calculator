# Minimum-Register DAG Scheduler & 48-Register Compactor (`TASK-2`)

**Status**: Implemented, compiled cleanly (`-O3 -std=c++20 -Wall -Wextra -Wpedantic`), unit-tested, and benchmarked.  
**Owner**: `TASK-2` (`track: register-wall`)  
**Files in workspace (`.`)**:
- `cpp/scheduler/reg_sched.hpp` — Header-only C++20 scheduler, cross-recipe discovery engine, exact replay verifier, and 48-register allocator.
- `cpp/scheduler/reg_sched_cli.cpp` (binary: `cpp/scheduler/reg_sched_cli`) — CLI for JSON single-DAG compaction, JSONL batch scheduling, and CSV submission compaction.
- `cpp/scheduler/test_reg_sched.cpp` (binary: `cpp/scheduler/test_reg_sched`) — 431-assertion unit, exact-DP dominance, and synthetic stress test suite.
- `cpp/scheduler/Makefile` — Builds `reg_sched_cli` and `test_reg_sched` (`make -j2`).
- `src/scheduler_cpsat.py` — Exact OR-Tools CP-SAT minimum-register scheduler and `<= K` infeasibility prover (fixed-DAG and joint multi-recipe models).
- `runs/scheduler/` — Saved benchmark scripts and JSON/JSONL artifacts (`benchmark_summary.json`, `bench_sample_1000_nocr.json`, `bench_sample_100_cr.json`, `adv_nocr_rec2.jsonl`, `run_benchmarks.py`).

---

## 1. Machine Semantics & Exact Live-Range Model

The scheduler models the Elf Calculator register machine **without approximation**:
- **State**: $R$ registers (`0..47` in competition), initialized with `starting_values` in `reg[0..m-1]`; remaining registers start undefined.
- **Instructions**: `["op", i, j, d]` with `op` $\in \{+, -, *, /\}$, `i, j` defined, `d` $\in [0, R-1]$, result positive integer $\le \text{value\_limit} \le 10^{18}$ (evaluated using 128-bit `unsigned __int128` in C++ and arbitrary-precision `int` in Python), exact divisibility for `/`, strict $a > b$ for `-`, `<= 4,096` instructions, and `<= 131,072` UTF-8 JSON bytes.
- **Read-before-write (overwrite-on-last-use)**: Executing step $t$ reads `reg[i]` and `reg[j]` *before* writing `reg[d]`. Therefore:
  - If an operand dies at step $t$ (step $t$ is its final use), its register is freed *for* step $t$'s output `d` (`d` can overwrite `i` or `j` in place).
  - Peak registers required by a topological order $\pi$ equals the exact maximum over all steps $t \in [1..L]$ of the number of values whose half-open live interval $[\text{birth}(v), \text{death}(v))$ overlaps step $t$:
    - Starting values: $\text{birth}(v) = 0$ (each starting register occupies a slot at step 0; duplicate starting values are tracked accurately).
    - Computed node at step $t$: $\text{birth}(v) = t$.
    - Final use at step $t_{\text{last}}$: $\text{death}(v) = t_{\text{last}}$ if $v$ has consumers, or $\text{death}(v) = t + 1$ if $v$ is a sink/target with no later consumers (targets need only be produced at *some* step, not held until termination, and may be overwritten immediately on the next instruction).
  - At step $t$: if $k \in \{0, 1, 2\}$ distinct operands die at step $t$, the live register count after step $t$ is $\text{live\_before} - k + 1$, and the simultaneous register need at step $t$ is $\max(\text{live\_before}, \text{live\_before} - k + 1)$ (equivalently $\text{live\_before} + 1$ when $k = 0$, and $\text{live\_before}$ when $k \ge 1$).
  - Consequently, **exact interval coloring** (greedy free-register stack freeing dead operands *before* allocating `d`) is optimal for any fixed topological order $\pi$: it uses *exactly* `peak_registers(pi)` registers.
- **Zero-dependency unit (`1 = reg[0]/reg[0]`)**: Whenever `starting_values` is non-empty and value `1` is not itself a start, `["/", 0, 0, d]` computes `1` at *any* step with zero operand liveness dependencies (represented by `any_defined_unit` in `FixedDag` and recipe index `-2` in `ValueGraph`).

---

## 2. Algorithm Architecture

### 2.1 C++20 Scheduler (`cpp/scheduler/reg_sched.hpp`)
1. **Cross-Recipe Discovery (`build_value_graph`, `discover_recipes_inplace`, `lift_program_to_value_graph`)**:
   - Lifts any program or value set $V$ into a deduplicated `ValueGraph` discovering *all* valid $(a, b, \text{op}) \to v$ recipes among values in $V$ (using a flat power-of-2 open-addressed hash table `FlatU64Map`), including alternative recipes for starting values (used only in recomputation fallback) and the zero-dependency unit `1 = reg[0]/reg[0]`.
2. **Exact Dominance-Cascade Simulator**:
   - Proven exact against brute-force $2^n$ subset DP (`0/200` mismatches on random DAGs). Whenever ready nodes can fire without increasing peak live registers (killing 1 or 2 operands, or pure target sinks when `live` is already below peak), they fire immediately, collapsing the search space dramatically.
3. **Multi-Stage Pipeline**:
   - **Stage 1 (Deterministic Portfolio)**: Weighted kill-pressure heuristics, Sethi-Ullman sink-cluster focus (`heuristic_sink_cluster`, 3 variants), min-cost-to-kill-a-live-value, and 1-step dominance-cascade lookahead.
   - **Stage 2 (Multi-Start Perturbed Restarts)**: Randomized weighted priorities.
   - **Stage 3 (Bucketed Dominance-Cascade Beam Search)**: Branch-and-bound pruning states whose peak $\ge \text{best\_peak}$.
   - **Stage 4a (Bottleneck-Guided Simulated Annealing)**: Priority-vector SA targeting nodes crossing the peak-register bottleneck steps.
   - **Stage 4b (Cross-Recipe Joint Optimization)**: Bottleneck-targeted greedy recipe swaps + joint recipe-swap SA + final deep polish on the winning recipe DAG.
   - **Stage 5 (Optional Cheap Recomputation Fallback)**: Strictly gated on `peak > target_registers && max_recomputations > 0` (`1..2` extra instructions). Clones values crossing the peak bottleneck, redirects late consumers, and supports chained 2-step recomputations (mapping each value to its latest-born active clone). Never invoked if a 0-recomputation schedule fits in `target_registers`.

### 2.2 Exact OR-Tools CP-SAT Scheduler (`src/scheduler_cpsat.py`)
- **Fixed-DAG Model (`solve_fixed_dag_cpsat`)**: Integer step variables $\text{pos}[v] \in [1..n]$ with `AddAllDifferent`, precedence $\text{pos}[u] < \text{pos}[v]$, live-end variables $\text{end}[v] = \max(\text{pos}[v]+1, \max_{c \in \text{out}(v)} \text{pos}[c])$, half-open intervals $[\text{pos}[v], \text{end}[v])$, and `AddCumulative(intervals, demands=1, capacity=K)`. Warm-started from the best of `warm_start_order` and greedy dominance cascade.
  - Setting `check_k=48` uses constant capacity `48` for fast feasibility checks and **exact `INFEASIBLE` proofs** (typically 6–40 ms on 49–51 register traps).
  - Leaving `check_k=None` minimizes exact peak live registers $K^*$.
- **Multi-Recipe Joint Model (`solve_value_graph_cpsat`)**: Simultaneously chooses `active[v]` (pruning dead intermediates), one recipe `sel[v, r]` per active node (including `1 = reg[0]/reg[0]`), topological order `pos[v]` (enforcing acyclicity via `pos[a] < pos[v]` when `sel[v, r] = 1`), and half-open live intervals inside `AddCumulative`.

---

## 3. Public API Reference (for Wave 2 Solvers)

### 3.1 C++20 Header-Only API (`#include "cpp/scheduler/reg_sched.hpp"`)
All symbols live in `namespace reg_sched`. Compile with `-O3 -std=c++20` (no external libraries required).

#### Core Types
```cpp
enum class Op : uint8_t { Add = 0, Sub = 1, Mul = 2, Div = 3 };
struct Instruction { Op op; uint8_t i, j, d; };
struct PuzzleSpec {
    std::vector<uint64_t> starting_values;
    std::vector<uint64_t> targets;
    uint64_t value_limit = 1000000000000000000ULL;
    int num_registers = 48;
};
enum class Mode : uint8_t { Fast = 0, Thorough = 1, Custom = 2 };

struct ScheduleOptions {
    Mode mode = Mode::Fast;
    int target_registers = 48;
    bool early_stop_at_target = false;  // true for LNS/Triwalk feasibility probing
    bool allow_cross_recipes = true;    // discover & optimize all recipes in V
    bool prune_dead_nodes = true;       // drop non-targets not reaching targets
    bool minimize_peak_strictly = true; // false: prefer fewer instructions if <= target_registers
    int max_recomputations = 0;         // 0 = strict; 1..2 = fallback ONLY if peak > target_registers
    int num_restarts = -1;              // -1 => mode default
    int sa_iterations = -1;             // -1 => mode default
    int beam_width = -1;                // -1 => mode default
    double time_budget_ms = -1.0;       // -1 => mode default
    uint64_t seed = 0x9e3779b97f4a7c15ULL;
    bool verify = true;
    bool check_competition_limits = true;
};

struct ScheduleResult {
    bool feasible;               // valid && peak_registers <= target_registers
    bool valid_program;          // valid for max(target_registers, peak_registers) regs
    bool verified;               // verify_program passed
    int peak_registers;
    int baseline_peak_registers;
    int num_instructions;
    int num_recomputations;
    double elapsed_ms;
    std::vector<Instruction> program;
    std::vector<int> topo_order;
    std::string error;
};
```

#### Main Entry Points
```cpp
// 1. Inner-loop feasibility probe for Wave 2 LNS / Triwalk / annealing (~0.4 ms at N=100..180)
ScheduleResult try_schedule_48(const PuzzleSpec& spec,
                               const std::vector<uint64_t>& value_set,
                               int max_recomputations = 0,
                               uint64_t seed = 1);

// 2. Schedule an arbitrary value set V (discovers all valid cross-recipes inside V)
ScheduleResult schedule_value_set(const PuzzleSpec& spec,
                                  const std::vector<uint64_t>& value_set,
                                  const ScheduleOptions& opts = {});

// 3. Schedule a pre-built ValueGraph (avoids repeated O(|V|^2) recipe discovery)
ValueGraph build_value_graph(const PuzzleSpec& spec,
                             const std::vector<uint64_t>& value_set,
                             bool discover_all_recipes = true);
ScheduleResult schedule_value_graph(const PuzzleSpec& spec,
                                    const ValueGraph& vg,
                                    const ScheduleOptions& opts = {});

// 4. Schedule a fixed DAG (no recipe changes)
ScheduleResult schedule_fixed_dag(const PuzzleSpec& spec,
                                  const FixedDag& dag,
                                  const ScheduleOptions& opts = {});

// 5. Compact an existing program (lifts to FixedDag + deduplicated cross-recipe ValueGraph)
ScheduleResult compact_program(const PuzzleSpec& spec,
                               const std::vector<Instruction>& program,
                               const ScheduleOptions& opts = {});

// 6. Independent exact replay verifier & JSON serializer
VerifyResult verify_program(const PuzzleSpec& spec,
                            const std::vector<Instruction>& program,
                            int max_registers = -1,
                            bool check_competition_limits = true);
std::string program_to_json(const std::vector<Instruction>& program);
```

**Recommended usage for Wave 2 LNS / Triwalk / SA solvers**:
- **Hot inner-loop feasibility check**: call `try_schedule_48(spec, value_set, /*max_recomputations=*/0, seed)` (mean **0.39 ms** at $N=100..180$, 32 targets; stops as soon as peak $\le 48$).
- **Repairing 49–52 register near-feasible candidate value sets**: call `schedule_value_set(spec, value_set, opts)` with `opts.mode = Mode::Thorough`, `opts.allow_cross_recipes = true`, `opts.early_stop_at_target = true`, `opts.time_budget_ms = 150.0` (first with `max_recomputations = 0`, then optionally `max_recomputations = 2` if still $> 48$).
- **Compacting any valid submission program**: call `compact_program(spec, program, opts)` with `opts.minimize_peak_strictly = false` to deduplicate values and cut instructions while staying $\le 48$ registers, or `opts.minimize_peak_strictly = true` to push peak registers as low as possible before downstream value merging.

### 3.2 CLI Usage (`cpp/scheduler/reg_sched_cli`)
```bash
# Single JSON input (supports "program", "value_set", or "fixed_dag")
./cpp/scheduler/reg_sched_cli --input-json dag.json --mode thorough --recomp 2 --output-json out.json

# Batch JSONL (one puzzle/DAG JSON object per line, <= 4 threads)
./cpp/scheduler/reg_sched_cli --benchmark-jsonl batch.jsonl --mode fast --early-stop --threads 4 --output-json res.jsonl

# Compact a full submission CSV against puzzles.csv
./cpp/scheduler/reg_sched_cli --benchmark-csv data/puzzles.csv data/sample_submission.csv \
    --mode fast --minimize-instr --no-cross-recipes --threads 4 --output-json out.json
```
Flags: `--mode fast|thorough`, `--target-regs <K>`, `--recomp <0|1|2>`, `--no-cross-recipes`, `--minimize-instr`, `--early-stop`, `--time-ms <ms>`, `--limit <N>`, `--threads <1..4>`, `--output-json <path>`.

### 3.3 Python Exact CP-SAT API (`src/scheduler_cpsat.py`)
```python
from src.scheduler_cpsat import (
    PuzzleSpec, FixedDag, ValueGraph, CpSatResult,
    verify_program, lift_program_to_fixed_dag, lift_program_to_value_graph,
    build_value_graph, solve_fixed_dag_cpsat, solve_value_graph_cpsat,
    schedule_value_set_cpsat, compact_program_cpsat,
)
```
- `solve_fixed_dag_cpsat(spec, dag, *, check_k=None, target_registers=48, prune_dead=True, warm_start_order=None, time_limit_sec=30.0, num_workers=4, verify=True, check_competition_limits=True) -> CpSatResult`
- `solve_value_graph_cpsat(spec, vg, *, check_k=None, target_registers=48, allow_pruning=True, minimize_instructions=False, time_limit_sec=60.0, num_workers=4, verify=True, check_competition_limits=True) -> CpSatResult`
- `schedule_value_set_cpsat(spec, value_set, *, check_k=None, allow_pruning=True, minimize_instructions=False, time_limit_sec=60.0, num_workers=4) -> CpSatResult`
- `compact_program_cpsat(spec, program, *, allow_cross_recipes=True, check_k=None, time_limit_sec=60.0, num_workers=4) -> CpSatResult`
- CLI self-test & single-file mode: `.venv/bin/python src/scheduler_cpsat.py --self-test` or `--input-json <file> --check-k 48 --time-sec 30 --workers 4`.

---

## 4. Verification & Benchmark Results

All benchmarks were executed locally with $\le 4$ threads on the final compiled binaries, and every scheduled program was independently verified by exact replay (`verify_program` in both C++ and Python).

### 4.1 Unit & Exactness Suites
| Suite | Command | Result |
|---|---|---|
| C++ Unit & Stress Suite | `./cpp/scheduler/test_reg_sched` | **431 passed, 0 failed** |
| Dominance Cascade Theorem vs Exact $2^n$ DP | 200 random DAGs (`N <= 16`) | **0 / 200 mismatches**; C++ Fast hit exact $K^*$ on **200 / 200** (max gap = 0) |
| Frontier-Scale Inner-Loop Speed | 50 value sets (`N = 100..180`, 32 targets) | **50 / 50 feasible & verified**; mean peak `27.30 -> 22.84`; `try_schedule_48` mean **0.39 ms**; Fast mean **8.25 ms** |
| CP-SAT Exact Self-Test | `.venv/bin/python src/scheduler_cpsat.py --self-test` | **40 / 40 exact** vs $2^n$ DP + **39 / 39** $K^*-1$ `INFEASIBLE` proofs; 48-reg overwrite-on-last-use `FEASIBLE` (0.7 ms); Cross-Recipe Trap Fixed-DAG `INFEASIBLE` (5.9 ms) $\to$ Multi-Recipe `OPTIMAL` (725.1 ms); 49-reg wall `INFEASIBLE` at 48 (15.0 ms) / `FEASIBLE` at 49 (4.5 ms) |

### 4.2 Benchmark 1: Full `sample_submission.csv` (1,000 Competition Puzzles)
| Run | Puzzles | Feasible & Verified | Total Instructions | Delta | Wall Time (4 threads) | Mean ms / Puzzle |
|---|---:|---:|---:|---:|---:|---:|
| Fast (`--no-cross-recipes --minimize-instr`) | 1,000 | **1,000 / 1,000** | `1,490,379 -> 1,242,336` | **-248,043 (-16.6%)** | 2.18 s | 8.56 ms |
| Fast (`--minimize-instr`, full cross-recipes) | 100 | **100 / 100** | `150,628 -> 127,193` | **-23,435 (-15.6%)** | 1.32 s | 51.19 ms |

### 4.3 Benchmark 2: All 200 `practice_puzzles.csv` (Shared-Bank Base-32 Horner Value DAGs)
Each practice puzzle was lifted to a tight shared-bank base-32 Horner DAG whose naive topological order averages **52.91** peak registers (exceeding 48 on most puzzles).

| Mode | Feasible $\le 48$ | Python Verified | Mean Peak (Baseline 52.91) | Recomputations Used | Mean ms / Puzzle | Max ms |
|---|---:|---:|---:|---:|---:|---:|
| Probe (`Fast --early-stop`, 1 thread) | **200 / 200** | **200 / 200** | — | 0 | **3.97 ms** | 25.85 ms |
| Fast (`full minimize`, 4 threads) | **200 / 200** | **200 / 200** | **30.52** (-22.39) | 0 | **11.88 ms** | — |
| Thorough (`150 ms`, `--recomp 2`, 4 threads) | **200 / 200** | **200 / 200** | **29.50** (-23.41) | **0 puzzles** | **72.59 ms** | — |

Per-family breakdown across all 200 practice puzzles:

| Family | Count | Baseline Peak | Fast Peak | Thorough Peak | Feasible $\le 48$ | Fast Mean ms |
|---|---:|---:|---:|---:|---:|---:|
| `independent` | 45 | 60.91 | 36.80 | 35.38 | 45 / 45 | 14.90 ms |
| `mixed` | 48 | 58.71 | 34.08 | 33.23 | 48 / 48 | 13.57 ms |
| `multiplicative` | 40 | 53.40 | 28.43 | 27.25 | 40 / 40 | 10.24 ms |
| `shared` | 51 | 55.80 | 32.18 | 31.16 | 51 / 51 | 12.43 ms |
| `tiny` | 16 | 2.50 | 2.19 | 2.12 | 16 / 16 | 0.69 ms |

CP-SAT exact verification on 15 sampled practice puzzles (3 per family, 5 s limit, warm-started from C++ Fast):
- Proved `OPTIMAL` on 4/15 (`practice_0146` at $K^*=12$, plus all 3 `tiny` puzzles), matched C++ Fast on 11/12 solved instances, and improved by 1 register on 1 instance (`practice_0033`: 15 $\to$ 14).

### 4.4 Benchmark 3: 20 Tight 48–52 Register Adversarial Stress DAGs
Constructed to stress every failure mode at the 48-register wall:
- **Gated Multi-Cluster & Razor-Thin Boundary (12 cases, baseline BFS 53–65)**:
  - Fixed-DAG C++ (`FixC++`) compacted **12 / 12** to **39–48** (including `razor_c43_k4` at exact minimum 48).
  - CP-SAT confirmed `OPTIMAL` / `FEASIBLE` $\le 48$ on **12 / 12**.
- **Cross-Recipe Rescue Traps (4 cases, baseline 49–51)**:
  - Fixed-DAG CP-SAT proved **all 4 / 4 `INFEASIBLE` at 48 in 20–23 ms**.
  - C++ Fast with Cross-Recipes (`FastCR`) rescued **all 4 / 4** to **41–44** at **0 extra instructions** (verified in Python).
- **Recomputation Traps (4 cases, baseline 49–50)**:
  - Fixed-DAG CP-SAT proved **all 4 / 4 `INFEASIBLE` at 48 in 14–40 ms**.
  - With cross-recipes enabled (`FastCR`), **all 4 / 4** were rescued to **28–44** at **0 extra instructions**.
  - With cross-recipes explicitly disabled (`--no-cross-recipes --recomp 2`), **all 4 / 4** were rescued to **48** via pure recomputation / value deduplication (`recomp_1a`: +1 in 6.5 ms, `recomp_1b`: +1 in 6.6 ms, `recomp_2a`: +0 via dedup in 8.2 ms, `recomp_2b`: +2 chained recomputations in 9.2 ms), and **3 / 4** cross-recipe traps (`49–50` baseline) were also rescued to 48 via `+1/+2` recomputations (leaving only the 51-reg trap at 49 under `recomp=2`).

---

## 5. Practical Guidance & Caveats for Downstream Solvers
- **Cross-recipe discovery cost**: `build_value_graph` runs in $O(|V|^2)$ over unique values. For $|V| \le 250$ (typical LNS/Triwalk frontier sizes), `try_schedule_48` takes **~0.4 ms** end-to-end. For very large programs ($|V| > 1{,}000$), pass `--no-cross-recipes` if you only need fast topological compaction + deduplication, or reuse a pre-built `ValueGraph`.
- **CP-SAT scaling**: `solve_fixed_dag_cpsat(..., check_k=48)` proves infeasibility or finds 48-register schedules in milliseconds up to ~150 nodes when tight; full minimization (`check_k=None`) is best reserved for $N \le 120$ or warm-started from C++ Fast. Joint multi-recipe CP-SAT (`solve_value_graph_cpsat`) is practical for small critical sub-DAGs ($N \le 40$).
- **Zero-dependency unit (`1 = reg[0]/reg[0]`)**: Emitted automatically by both C++ and CP-SAT schedulers whenever `starting_values` is non-empty, which can free a long-lived register holding `1` at zero extra instruction cost.
