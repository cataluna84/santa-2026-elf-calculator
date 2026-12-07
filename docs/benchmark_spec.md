# Santa 2026 - The Elf Calculator: Benchmark & Verification Specification

**Status:** Locked v1 (Clean-Room Harness)
**Space:** `<shared-workspace>`
**Owner:** Verification, Benchmarking & Clean-Room Store (`TASK-3`)

---

## 1. Strict Rules & Independent Replay Verifiers

Every candidate program and submission CSV MUST satisfy all competition rules enforced identically by both:
- **Python verifier:** `src/verifier.py`
- **C++20 header-only verifier:** `cpp/include/verifier.hpp`

### Machine & Submission Invariants
1. **Registers & Initialization:** 48 registers (`0..47`). `starting_values` occupy registers `0 .. len(starting_values) - 1`; all remaining registers start undefined.
2. **Instruction Semantics:** Each instruction is a 4-element JSON list `[op, i, j, d]` with `op` in `{"+", "-", "*", "/"}` and exact integer register indices `0 <= i, j, d < 48` (non-integer types, floats, booleans, and out-of-range indices are rejected). Both source registers `i` and `j` are read **before** writing `d` (self-overwrite is allowed), and both must be defined prior to execution.
3. **Exact Positive Integer Arithmetic:**
   - All intermediate and final register values must satisfy $1 \le v \le \text{value\_limit}$ (up to $10^{18} < 2^{60}$).
   - Subtraction `-` requires strictly $\text{reg}[i] > \text{reg}[j]$.
   - Division `/` requires exact divisibility $\text{reg}[i] \bmod \text{reg}[j] == 0$.
   - Python uses exact arbitrary-precision integers; C++20 `verifier.hpp` uses `__int128` for overflow-safe `+` and `*` checks (preventing 64-bit wrap-around on products up to $10^{36}$).
4. **Target Coverage:** A target value is marked covered the first time its exact value appears in any register (including initially in `starting_values`), and stays covered even if that register is later overwritten.
5. **Hard Limits & Zero Partial Credit:**
   - At most **4,096 instructions** per puzzle.
   - At most **131,072 UTF-8 bytes** per CSV `program` cell.
   - Exact 2-column CSV header `id,program` with no duplicate, unknown, or missing IDs across all 1,000 scored puzzles (`scored_0001`..`scored_1000`). Invalidating even one puzzle invalidates the entire submission.

---

## 2. Metrics & Diagnostics Definitions

| Metric | Definition |
|---|---|
| **Total Score (Primary)** | Sum of valid instruction counts $\sum_{p} |P_p|$ across all 1,000 scored puzzles (lower is better). |
| **Lower Bound $C$** | Count of missing targets not already in `starting_values`: $\sum_p |T_p \setminus S_p|$. Verified exact: **$C = 26,898$** on scored (26,902 total targets; 4 already in `starting_values`, all in `tiny`), **$C = 5,288$** on practice (5,294 total targets; 6 in `starting_values`). |
| **Ops / Target** | $\text{Total Score} / N_{\text{targets}}$ (and Ops / Missing Target $= \text{Total Score} / C$). |
| **Bank / Excess Ops / Target** | $(\text{Total Score} - C) / N_{\text{targets}}$: average non-target setup/bank/intermediate instructions amortized per target. |
| **Peak Live Registers (`peak_live_regs`)** | Exact backward liveness register width over instruction sequence: $\max_t \max(|\text{live\_before}[t]|, |\text{live\_after}[t] \cup \{d_t\}|)$, capturing exact simultaneous physical register demand when reading `i, j` before writing `d`. |
| **Peak-48 Count (`peak_live_48_count`)** | Number of puzzles where `peak_live_regs >= 48` (hitting the hardware register cap). Also tracks `regs_defined_48_count` (puzzles defining all 48 slots) and `dead_non_target_ops` (instructions writing a non-target value never subsequently read). |
| **Ceiling Ratio & Bands** | $\max(T_p) / \text{value\_limit}_p$, bucketed into `<=0.5`, `0.5-0.7`, `0.7-0.9`, and `>0.9` (tight headroom where doubling or multiplying large values overflows `value_limit`). |

### External Benchmark Targets (Reference Only - Strictly Clean-Room)
- **Theoretical Missing-Target Lower Bound $C$:** `26,898` (`1.000` ops/missing target)
- **External #1 Leaderboard Target:** `122,596` (`4.557` ops/target; `3.557` bank/excess ops/target)
- **External Public Frontier Target:** `125,132` (`4.651` ops/target; `3.652` bank/excess ops/target)
- **External Reference Baseline #0 (`data/sample_submission.csv`):** `1,490,379` (`55.400` ops/target) — verified 1,000/1,000 valid, **never ingested** into the clean-room store.

---

## 3. Dataset Statistics (All 200 Practice & 1,000 Scored Puzzles)

All 200 practice puzzles and all 1,000 scored puzzles have `registers == 48`, zero duplicate targets within any puzzle, and `value_limit <= 10^18`. On `practice_puzzles.csv`, the official `lower_bound` column equals $|T_p \setminus S_p|$ on **200/200** puzzles.

### 3.1 Practice Dataset (`data/practice_puzzles.csv`, 200 Puzzles, Ground-Truth Labels)

| Family | Count | Tiers (H/M/E) | Targets (LB) | Starts Range | Start Val Range | $\log_{10}(\text{limit})$ (med / max) | Median $\max(T)/\text{lim}$ | Puzzles $>0.9\text{ lim}$ | Target Frac $>0.9\text{ lim}$ |
|---|---:|---|---:|---|---|---|---:|---:|---:|
| `tiny` | 16 | 0 / 0 / 16 | 42 (36) | 1..3 | 1..13 | 1.06 / 1.20 | 0.8466 | 5 | 11.90% |
| `independent` | 45 | 42 / 3 / 0 | 1,307 (1,307) | 1..8 | 18..1,973 | 15.42 / 18.00 | 0.7323 | 18 | 4.90% |
| `mixed` | 48 | 44 / 4 / 0 | 1,356 (1,356) | 2..5 | 2..34 | 15.58 / 18.00 | 0.4870 | 17 | 2.95% |
| `shared` | 51 | 46 / 5 / 0 | 1,428 (1,428) | 2..5 | 2..34 | 15.42 / 18.00 | 0.4560 | 5 | 0.35% |
| `multiplicative` | 40 | 38 / 2 / 0 | 1,161 (1,161) | 2..5 | 2..34 | 11.72 / 17.12 | 0.4118 | 1 | 0.09% |
| **Total** | **200** | **170 / 14 / 16** | **5,294 (5,288)** | **1..8** | **1..1,973** | **14.69 / 18.00** | **0.5002** | **46** | **2.17%** |

### 3.2 Clean-Room Family & Tier Classifier Calibration

Calibrated strictly on `data/practice_puzzles.csv` (`src/analyzer.py`, saved to `benchmarks/scored_metadata.json`):
- **Stage 1 (`tiny`):** `value_limit <= 1000` (exact 16/16; actual range `7..16` vs next smallest `>= 7,570`).
- **Stage 2 (`independent`):** `max(starting_values) > 50` (exact 45/45; clean empty gap in scored puzzles: all `{mixed, shared, multiplicative}` have `max_start <= 34`, all `independent` have `max_start >= 156`).
- **Stage 3 (`mixed` vs `shared` vs `multiplicative`):** Balanced L2-regularized multinomial logistic regression ($\lambda = 5.0$) over 32 structural/number-theoretic features (exact integer decade concentration & uniformity, 200- and 10,000-smoothness, unfactored remainder compositeness via deterministic 64-bit Miller-Rabin, pairwise GCD ratios, and close relative differences).
- **Tier Classifier:** `easy` (`value_limit <= 1000` & `n_targets <= 4`), `medium` (`n_targets < 20`), `hard` (`n_targets >= 20`, clean empty gap 19..27 in scored). Accuracy on practice: **200/200 (100.00%)**.

#### Family Classifier Cross-Validation Results
- **Leave-One-Out CV (LOOCV):** **193 / 200 (96.50%)**
- **5-Fold Stratified CV (seed 42):** **189 / 200 (94.50%)**

#### LOOCV 5x5 Confusion Matrix (Rows = True, Columns = Predicted)

| True \ Pred | `tiny` | `independent` | `mixed` | `shared` | `multiplicative` | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `tiny` | **16** | 0 | 0 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 |
| `independent` | 0 | **45** | 0 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 |
| `mixed` | 0 | 0 | **48** | 0 | 0 | 1.0000 | 1.0000 | 1.0000 |
| `shared` | 0 | 0 | 0 | **47** | 4 | 0.9400 | 0.9216 | 0.9307 |
| `multiplicative` | 0 | 0 | 0 | 3 | **37** | 0.9024 | 0.9250 | 0.9136 |

### 3.3 Scored Dataset (`data/puzzles.csv`, 1,000 Puzzles, Predicted Families + Baseline #0)

| Predicted Family | Count | Tiers (H/M/E) | Targets (LB) | Start Val Range | $\log_{10}(\text{lim})$ Med | Puzzles $>0.9\text{ lim}$ | Target Frac $>0.9\text{ lim}$ | Baseline #0 Ops | Baseline #0 Ops/T |
|---|---:|---|---:|---|---:|---:|---:|---:|---:|
| `tiny` | 16 | 0 / 0 / 16 | 45 (41) | 1..16 | 1.08 | 3 | 6.67% | 166 | 3.69 |
| `independent` | 242 | 215 / 27 / 0 | 6,809 (6,809) | 3..1,998 | 15.19 | 67 | 3.45% | 478,088 | 70.21 |
| `mixed` | 232 | 206 / 26 / 0 | 6,405 (6,405) | 2..34 | 15.48 | 75 | 2.64% | 398,309 | 62.19 |
| `shared` | 281 | 238 / 43 / 0 | 7,585 (7,585) | 2..34 | 15.40 | 19 | 0.25% | 400,295 | 52.77 |
| `multiplicative` | 229 | 191 / 38 / 0 | 6,058 (6,058) | 2..34 | 11.81 | 10 | 0.20% | 213,521 | 35.25 |
| **Total** | **1,000** | **850 / 134 / 16** | **26,902 (26,898)** | **1..1,998** | **14.31** | **174** | **1.63%** | **1,490,379** | **55.40** |

**Scored Ceiling-Band Breakdown (`max(T)/value_limit`):**
- `<=0.5`: 564 puzzles (15,014 targets; Baseline #0 = 758,457 ops, 50.52 ops/t)
- `0.5-0.7`: 154 puzzles (4,029 targets; Baseline #0 = 206,916 ops, 51.36 ops/t)
- `0.7-0.9`: 108 puzzles (2,832 targets; Baseline #0 = 149,017 ops, 52.62 ops/t)
- `>0.9`: 174 puzzles (5,027 targets; Baseline #0 = 375,989 ops, 74.79 ops/t; 8.71% of targets exceed $0.9\times\text{limit}$)

**External Reference Baseline #0 (`data/sample_submission.csv`) Diagnostics:**
- Verified **1,000/1,000 VALID** by both Python `src/verifier.py` and C++20 `cpp/include/verifier.hpp`.
- Total score: `1,490,379` ops (`55.4003` ops/target, `55.4085` ops/missing target, `54.4005` bank/excess ops/target).
- Max program length: `2,873 / 4,096`; max UTF-8 bytes: `34,477 / 131,072`; max `peak_live_regs`: `2` (0 puzzles at 48-reg cap).
- Op breakdown: `+` = 1,462,481; `-` = 0; `*` = 26,898; `/` = 1,000 (binary double-and-add per missing target).

---

## 4. Locked Tier 1 Dev Bench (`benchmarks/dev40.json`)

Stratified 40-puzzle rapid A/B benchmark spanning all 4 non-tiny families, hard/medium tiers, register-stress sizes (13 puzzles with max `n_targets = 32`), and high-ceiling puzzles (`max(T)/limit > 0.9`):
- **Composition:** **32 scored + 8 practice = 40 puzzles** (exact **10 puzzles per family**: 8 scored + 2 ground-truth practice).
- **Tiers:** **28 hard + 12 medium** (7 hard + 3 medium per family).
- **Ceiling Bands:** `>0.9`: **16** (4 per family), `0.7-0.9`: **6**, `0.5-0.7`: **6**, `<=0.5`: **12**.
- **Totals:** 970 targets total (LB = 970); 802 targets across the 32 scored dev puzzles (Baseline #0 = `46,498` ops, `57.98` ops/target).

### Dev40 Puzzle Manifest (IDs & Aggregate Metadata Only)

| Puzzle ID | Dataset | Family | Source | Tier | Starts | Targets | $\log_{10}(\text{lim})$ | $\max(T)/\text{lim}$ | Ceiling Band | Baseline #0 Len |
|---|---|---|---|---|---:|---:|---:|---:|---|---:|
| `practice_0038` | practice | `independent` | ground_truth | medium | 4 | 8 | 6.11 | 0.7323 | `0.7-0.9` | n/a |
| `practice_0055` | practice | `independent` | ground_truth | hard | 2 | 32 | 17.98 | 0.9999 | `>0.9` | n/a |
| `scored_0255` | scored | `independent` | predicted (1.00) | hard | 5 | 32 | 18.00 | 0.9995 | `>0.9` | 2,839 |
| `scored_0350` | scored | `independent` | predicted (1.00) | medium | 7 | 11 | 8.89 | 0.9375 | `>0.9` | 481 |
| `scored_0610` | scored | `independent` | predicted (1.00) | hard | 2 | 31 | 18.00 | 0.9999 | `>0.9` | 2,730 |
| `scored_0661` | scored | `independent` | predicted (1.00) | hard | 6 | 32 | 15.12 | 0.7355 | `0.7-0.9` | 2,348 |
| `scored_0702` | scored | `independent` | predicted (1.00) | hard | 1 | 28 | 15.60 | 0.2512 | `<=0.5` | 2,028 |
| `scored_0703` | scored | `independent` | predicted (1.00) | hard | 4 | 29 | 12.50 | 0.3146 | `<=0.5` | 1,684 |
| `scored_0773` | scored | `independent` | predicted (1.00) | medium | 7 | 8 | 9.53 | 0.2736 | `<=0.5` | 334 |
| `scored_0865` | scored | `independent` | predicted (1.00) | hard | 1 | 32 | 15.26 | 0.5420 | `0.5-0.7` | 2,385 |
| `practice_0078` | practice | `mixed` | ground_truth | hard | 5 | 32 | 18.00 | 0.9995 | `>0.9` | n/a |
| `practice_0114` | practice | `mixed` | ground_truth | medium | 5 | 13 | 7.10 | 0.8593 | `0.7-0.9` | n/a |
| `scored_0130` | scored | `mixed` | predicted (0.99) | medium | 4 | 6 | 6.73 | 0.2866 | `<=0.5` | 167 |
| `scored_0221` | scored | `mixed` | predicted (0.97) | medium | 4 | 11 | 5.97 | 0.9226 | `>0.9` | 299 |
| `scored_0489` | scored | `mixed` | predicted (0.99) | hard | 5 | 29 | 12.51 | 0.2764 | `<=0.5` | 1,484 |
| `scored_0531` | scored | `mixed` | predicted (0.94) | hard | 5 | 32 | 16.68 | 0.5258 | `0.5-0.7` | 2,049 |
| `scored_0692` | scored | `mixed` | predicted (0.94) | hard | 2 | 31 | 17.75 | 0.8627 | `0.7-0.9` | 2,046 |
| `scored_0815` | scored | `mixed` | predicted (0.99) | hard | 3 | 29 | 18.00 | 1.0000 | `>0.9` | 2,283 |
| `scored_0876` | scored | `mixed` | predicted (0.94) | hard | 5 | 31 | 17.80 | 0.2667 | `<=0.5` | 2,000 |
| `scored_0939` | scored | `mixed` | predicted (0.99) | hard | 5 | 32 | 18.00 | 0.9996 | `>0.9` | 2,540 |
| `practice_0088` | practice | `shared` | ground_truth | hard | 3 | 32 | 17.99 | 0.9782 | `>0.9` | n/a |
| `practice_0166` | practice | `shared` | ground_truth | medium | 3 | 11 | 7.60 | 0.5019 | `0.5-0.7` | n/a |
| `scored_0250` | scored | `shared` | predicted (0.86) | medium | 4 | 6 | 7.84 | 0.3262 | `<=0.5` | 187 |
| `scored_0361` | scored | `shared` | predicted (0.94) | hard | 5 | 32 | 17.92 | 0.8862 | `0.7-0.9` | 2,000 |
| `scored_0569` | scored | `shared` | predicted (0.98) | hard | 2 | 29 | 17.96 | 0.8071 | `0.7-0.9` | 1,688 |
| `scored_0693` | scored | `shared` | predicted (0.90) | hard | 3 | 28 | 17.97 | 0.9962 | `>0.9` | 1,806 |
| `scored_0695` | scored | `shared` | predicted (0.94) | hard | 4 | 31 | 12.44 | 0.3013 | `<=0.5` | 1,345 |
| `scored_0775` | scored | `shared` | predicted (1.00) | hard | 2 | 32 | 18.00 | 0.3399 | `<=0.5` | 2,074 |
| `scored_0828` | scored | `shared` | predicted (0.97) | medium | 3 | 9 | 7.78 | 0.9334 | `>0.9` | 275 |
| `scored_0923` | scored | `shared` | predicted (0.96) | hard | 2 | 32 | 17.65 | 0.9045 | `>0.9` | 2,113 |
| `practice_0063` | practice | `multiplicative` | ground_truth | hard | 3 | 28 | 13.06 | 0.9393 | `>0.9` | n/a |
| `practice_0198` | practice | `multiplicative` | ground_truth | medium | 3 | 12 | 6.35 | 0.6461 | `0.5-0.7` | n/a |
| `scored_0118` | scored | `multiplicative` | predicted (0.95) | hard | 4 | 28 | 16.88 | 0.2851 | `<=0.5` | 1,062 |
| `scored_0220` | scored | `multiplicative` | predicted (0.96) | hard | 2 | 31 | 12.48 | 0.9378 | `>0.9` | 1,099 |
| `scored_0359` | scored | `multiplicative` | predicted (0.90) | hard | 3 | 32 | 10.97 | 0.9665 | `>0.9` | 1,282 |
| `scored_0360` | scored | `multiplicative` | predicted (0.92) | hard | 2 | 32 | 14.09 | 0.5707 | `0.5-0.7` | 1,312 |
| `scored_0429` | scored | `multiplicative` | predicted (0.94) | hard | 4 | 32 | 12.52 | 0.4419 | `<=0.5` | 1,142 |
| `scored_0614` | scored | `multiplicative` | predicted (0.99) | medium | 2 | 6 | 5.89 | 0.3106 | `<=0.5` | 126 |
| `scored_0716` | scored | `multiplicative` | predicted (0.94) | hard | 5 | 32 | 13.79 | 0.5913 | `0.5-0.7` | 1,153 |
| `scored_0818` | scored | `multiplicative` | predicted (0.99) | medium | 3 | 6 | 6.01 | 0.9357 | `>0.9` | 137 |

---

## 5. Exact CLI & API Usage for Sibling Agents

All commands run from `.` using `.venv/bin/python`.

### 5.1 Verify a Submission CSV Strictly
```bash
.venv/bin/python -m src.verifier \
  --submission submissions/candidate.csv \
  --puzzles data/puzzles.csv
```
Add `--json` for machine-readable output or `--allow-partial` for subset CSVs.

### 5.2 Evaluate a Candidate on `dev40`, `dev40_scored`, `scored`, or `practice`
Accepts a submission CSV, a directory of `<id>.json` files (`{"id":..., "program":[...]}` or bare `[[op,i,j,d],...]`), a single JSON mapping `{id: program}`, or `store`:
```bash
# Rapid A/B on Tier 1 Dev Bench (40 puzzles: 32 scored + 8 practice)
.venv/bin/python -m src.eval_bench \
  --candidate runs/my_solver/programs_dir \
  --suite dev40

# Full 1,000 scored evaluation with JSON report saved
.venv/bin/python -m src.eval_bench \
  --candidate runs/my_solver/submission.csv \
  --suite scored \
  --out-json runs/my_solver/eval_scored.json

# Evaluate current clean-room best-program store
.venv/bin/python -m src.eval_bench --candidate store --suite scored
```

### 5.3 Clean-Room Best-Program Store (`src/store.py`)
Every ingestion is protected by an exclusive `flock`, verifies every candidate via `src/verifier.py`, backs up overwritten programs under `store/backups/`, logs every update to `store/provenance.jsonl`, and accepts ONLY strictly shorter programs (or equal length with strictly lower `peak_live_regs`). External/`sample_submission` inputs are refused.
```bash
# Check store coverage and totals
.venv/bin/python -m src.store status

# Ingest clean-room candidate directory, JSON map, or CSV
.venv/bin/python -m src.store ingest \
  --input runs/my_solver/programs_dir \
  --solver my_solver_v1 \
  --run-id 20261206_v1 \
  --notes "short experiment description"

# Create a full timestamped store backup snapshot
.venv/bin/python -m src.store backup --tag pre_wave2

# Export verified Kaggle submission CSV (atomic write + round-trip disk verification)
.venv/bin/python -m src.store export --out submissions/clean_room_latest.csv
```

### 5.4 Include Exact C++20 Verifier in C++ Solvers
Include `-Icpp/include` and compile with `-std=c++20`:
```cpp
#include "verifier.hpp"

santa2026::Puzzle p{"scored_0001", starts, targets, value_limit, 48};
std::vector<santa2026::Instruction> prog = {{'+', 0, 1, 4}, /* ... */};
auto res = santa2026::verify_program(p, prog, /*compute_diagnostics=*/true);
if (!res.valid) { /* res.error, res.error_step */ }
// Serialize compactly: santa2026::serialize_program(prog)
```

### 5.5 Re-run Analyzer or Test Suites
```bash
# Regenerate benchmarks/scored_metadata.json and benchmarks/dev40.json
OPENBLAS_NUM_THREADS=2 .venv/bin/python -m src.analyzer

# Run Python + C++ verification unit tests
.venv/bin/python -m unittest discover -s tests -v
g++ -std=c++20 -O2 -Wall -Wextra -Werror -Wpedantic -Icpp/include \
  cpp/tests/test_verifier.cpp -o /tmp/test_verifier && /tmp/test_verifier && rm -f /tmp/test_verifier
```
