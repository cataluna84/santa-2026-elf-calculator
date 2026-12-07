# Architecture & Technical Deep Dive

## 1. Problem Formulation

**Santa 2026 — The Elf Calculator** asks for 1,000 straight-line arithmetic programs (`scored_0001`..`scored_1000`) minimizing total instruction count across `26,902` target integers.

### Machine Model & Hard Invariants
- **Registers:** 48 registers (`0..47`), initialized with puzzle-specific `starting_values` (2–4 small positive integers).
- **Instructions:** `[op, src_a, src_b, dst]` where `op ∈ {'+', '-', '*', '/'}`.
- **Arithmetic Validity (Zero Partial Credit):**
  - Every intermediate and final value $v$ must satisfy $1 \le v \le \text{value\_limit}$ ($\le 10^{18}$).
  - Subtraction requires strictly positive results ($a > b$).
  - Division requires exact divisibility ($a \bmod b = 0$).
  - Every puzzle target must appear in some register at some step during execution (targets do not need to remain simultaneously live at program end).
  - Hard format caps: $\le 4{,}096$ instructions and $\le 128\text{ KiB}$ per CSV cell.

### Empirical Puzzle Taxonomy (`src/analyzer.py`, `docs/research/structure_findings.md`)
Forensic algebraic analysis of the 1,000 scored puzzles partitions the benchmark into five structural families:
1. **`tiny` (16 puzzles, 45 targets):** Small bit-width instances solved near-optimally (`1.267` ops/target).
2. **`multiplicative` (229 puzzles, 6,058 targets):** Smooth / shared-factor multiplicative trees with small additive offsets (`3.549` ops/target).
3. **`shared` (281 puzzles, 7,584 targets):** Latent multi-hub rational/affine DAGs where targets share common high-bit trunks (`3.869` ops/target).
4. **`mixed` (232 puzzles, 6,405 targets):** Hybrid puzzles mixing structured rational/multiplicative targets with high-bit independent targets (`6.762` ops/target).
5. **`independent` (242 puzzles, 6,809 targets):** High-entropy targets up to 60 bits (`8.079` ops/target, `10.37` ops/target on 51–60b), where 48-register pressure (`peak_live == 48`) is the primary bottleneck.

---

## 2. Verification, Monotone Store & Telemetry (`src/`)

- **Independent Dual Verifiers (`src/verifier.py`, `cpp/include/verifier.hpp`):**
  Every C++/CUDA engine validates its own outputs via the C++ header verifier, and every ingest/export passes the independent Python verifier (`src/verifier.py`) checking register bounds, exact integer arithmetic (Python arbitrary-precision overflow check against `value_limit`), target coverage, liveness peak (`peak_live_regs`), and byte-size limits.
- **Monotone Best-Of Store (`src/store.py`):**
  Accepts a candidate program for puzzle `id` only if strictly valid AND either strictly shorter (`len_new < len_old`) or equal length with strictly lower `peak_live_regs` (reducing register pressure for downstream optimizers). Automatically writes JSON backups on overwrites.
- **Stratified Evaluation & W&B Logging (`src/eval_bench.py`, `src/wandb_logger.py`):**
  Reports overall ops, ops/target, bank-excess ops/target, `peak_live==48` counts, family breakdowns, and ceiling-band breakdowns (`<=0.5`, `0.5-0.7`, `0.7-0.9`, `>0.9` of `value_limit`). Automatically logs structured summaries to Weights & Biases when `.env` is configured while auto-disabling in unit tests.

---

## 3. Core C++20 & CUDA Solver Stack

### 3.1 Algebraic Structure Recovery (`cpp/struct_solver/`)
Targets `shared`, `multiplicative`, and the structured half of `mixed`:
- **Continued-Fraction Latent Rational Hubs (`rational_hub_v3.hpp`):** Extracts rational approximations $T_j / T_i \approx p/q$ ($q \le 128$) to recover hidden common hubs $H$ even when targets sit at distinct rational multiples with additive offsets.
- **6-Atom Bilinear Recovery & Steiner Multiplicative DAGs (`steiner_mult.hpp`, `recursive_hub_v2.hpp`):** Factors smooth/semi-smooth target clouds into shared prime/factor pools and reuses common sub-products.
- **LNS Pool & Bank Beam (`lns_pool.hpp`, `bank_beam.hpp`):** Polishes shared constant banks and outlier targets.

### 3.2 Shared-Bank & Depth-3 Meet-in-the-Middle (`cpp/bigbank/`, `cpp/d3mitm/`)
Targets `independent` and `mixed` high-bit puzzles:
- **`BigBank v2` (`cpp/bigbank/`):** Builds scale-stratified shared constant banks (`K`) and solves targets via Depth-2 tables (`D2`), quotient-remainder search, and bank-element swap optimization.
- **`D3-MITM` (`cpp/d3mitm/`):** Constructs compact Depth-3 tables (`D3`) paired with staged shifted Pollard-Rho factorization (`T ± k = d * q`) to solve 60-bit targets cold without hitting register exhaustion.

### 3.3 Straight-Line DAG Local Search & Basin-Hopping (`cpp/triwalk/` v4)
Operates directly on the SSA computation DAG of any valid solution, compiling back to 48 registers via `cpp/scheduler/reg_sched.hpp`:
- **Moves 1–4 (v1–v2):** Single-node algebraic rewrites, sub-cone replacement, dead-node pruning, and single-target Ruin-and-Recreate.
- **Move 5 (`factor_collapse.hpp`):** Full-DAG shifted Pollard-Rho factor collapse against all reachable DAG values.
- **Move 6:** Peak-register shedding to unlock space below the 48-register ceiling.
- **Moves 7 & 9 (`R&R-2` and `R&R-K`, `K=3..4`):** Jointly strips 2–4 target cones and rebuilds them together with dynamic cone orderings, lead-target helper tabu, and zero-copy overlay bridging.
- **Move 8 (`cross_merge.hpp` — Birthday-Paradox Braider):** Uses 512-bit exact descendant/exclusive-cone bitsets to discover cross-cone intermediate merges (`fan=1` braiding) via additive/subtractive (8A/8B), exact-division `S1` quotients (8C), 4-node affine parallelograms (8D), and 2-node common-parent probes (8E).
- **Diversity-Gated Neutral Walk & Bounded ILS:** An $O(1)$ 4,096-state `RecentTabuRing` with cone-concentration tiebreaking and a strict no-drift-into-`peak48` guard, paired with bounded 3–4 cone ruin kicks and global-best rollback.

### 3.4 CUDA GPU Depth-2 Oracle & Belady Rematerialization (`cuda/d2_engine/` v6)
Accelerates lateral target-cone re-synthesis on NVIDIA Turing (`sm_75`, RTX 2070 / Kaggle T4):
- **GPU `D2` Oracle (`gpu_d2_oracle.cu`):** Generates and indexes `20M+` Depth-2 values (`D1 op K`) into a 2 GiB GPU Bloom filter + compact verification table (`233M–404M` D2 ops/s, `3.1 GiB` peak VRAM on RTX 2070, auto-clamped with $\ge 768\text{ MiB}$ headroom, `--gpus 2` ready).
- **Async 2-Phase Overlap:** Launches GPU `D2` construction asynchronously while overlapping CPU shifted Pollard-Rho factoring (`X`, `d*X <= L`, `|X ± k|`, `|X ± s|`) and balanced divisor-pair prioritization (`75%` closest to $\sqrt{Y}$ + `25%` smallest factor).
- **Liveness-Windowed `K` & Bounded Belady Rematerialization (`lateral_solver.cpp`):** High-bit independent puzzles frequently yield strictly shorter DAGs whose naive schedule spikes to `peak_live = 52..60`. v6 preserves existing SSA recomputations on splice, restricts `K` candidates to liveness windows (`K_tail`/`K_local`), and applies bounded Belady rematerialization rescue (`try_belady_remat_ssa`) plus multi-order `reg_sched` fallback — directly unlocking `-8` ops each on 60-bit benchmarks `scored_0610` (`320 -> 312`) and `scored_0255` (`318 -> 310`).

---

## 4. Register Allocation & Scheduling (`cpp/scheduler/`)

A valid arithmetic DAG can fail 48-register execution if topological order keeps too many intermediates live simultaneously. `cpp/scheduler/reg_sched.hpp` implements:
- Fast multi-heuristic topological scheduling (Sethi-Ullman / fewest-live-registers / earliest-kill tiebreakers).
- Exact linear-time register assignment (`0..47`) with live-interval recycling and target-observation tracking.
- Optional OR-Tools CP-SAT minimum-peak scheduler (`src/scheduler_cpsat.py`) for hard boundary cases.

---

## 5. Distributed Kaggle Fleet (`kaggle_ops/`)

To scale heavy local search (`Triwalk v3/v4` 60s/puzzle, `CUDA D2 v6` 50s/puzzle) across all 1,000 puzzles without blocking local workstation R&D:
- `kaggle_ops/package_dataset.py` builds private Kaggle datasets containing only clean-room source code, warm-start inputs, and stratified shard manifests, enforcing a strict denylist against competition data (`data/`), credentials (`.env`, `kaggle.json`), and binaries.
- Workers mount the official `santa-2026` competition dataset directly inside Kaggle Cloud, compile native C++20/CUDA binaries on-worker, execute their assigned puzzle shard, and emit verified shard CSVs.
- Local orchestrator scripts enforce Kaggle's concurrency cap (5 concurrent CPU workers), monitor worker health, download shards, monotone-merge with zero regressions, and run full local `src.eval_bench` verification.
