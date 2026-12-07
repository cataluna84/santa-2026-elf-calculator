# Santa 2026 - Clean-Room Experiment Log

**Policy:** 100% original clean-room algorithms and solutions ONLY. Every row below must come from strict local replay via `src/eval_bench.py` (`src/verifier.py`). External scores are listed strictly as benchmark targets and are NEVER ingested into `store/best/`.

---

## External Benchmark Targets (Reference Only)

| Benchmark | Scored 1,000 Total Ops | Ops / Target (26,902) | Bank/Excess Ops / Target | Notes |
|---|---:|---:|---:|---|
| **Lower Bound $C$** (missing targets) | `26,898` | `1.000` | `0.000` | Exact theoretical floor ($\|T_p \setminus S_p\|$; 4 targets in `starting_values`) |
| **External #1 LB Target** | `122,596` | `4.557` | `3.557` | Competition #1 benchmark target |
| **External Public Frontier** | `125,132` | `4.651` | `3.652` | Public leaderboard frontier benchmark target |

---

## Experiment Results Table

| Run ID | Date (UTC) | Agent / Solver | Clean-Room? | Suite | Valid | Total Ops | Ops/T | Bank/T | `ind` Ops/T | `mix` Ops/T | `shr` Ops/T | `mul` Ops/T | `>0.9` Ops/T | Peak-48 Cnt | Delta vs Store | Ingested? | Notes |
|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| `REF-0` | 2026-12-06 | External Ref: `data/sample_submission.csv` | **NO (External Ref)** | `scored` (1,000) | 1000/1000 | `1,490,379` | `55.400` | `54.401` | `70.214` | `62.187` | `52.775` | `35.246` | `74.794` | `0` | n/a | **NEVER** | Official baseline binary double-and-add (`+`: 1,462,481, `*`: 26,898, `/`: 1,000, `-`: 0; max_len=2,873; max_bytes=34,477; max peak_live=2) |
| `REF-0-dev` | 2026-12-06 | External Ref: `data/sample_submission.csv` | **NO (External Ref)** | `dev40_scored` (32) | 32/32 | `46,498` | `57.978` | `56.978` | `73.049` | `64.020` | `57.729` | `36.749` | `62.972` | `0` | n/a | **NEVER** | External baseline slice on the 32 scored puzzles of `benchmarks/dev40.json` (802 targets) |
| `EXP-001` | 2026-12-06 | `TASK-1` / `constructor_v1` | **YES** | `scored` (1,000) | 1000/1000 | `177,089` | `6.583` | `5.583` | `8.934` | `7.787` | `5.327` | `4.278` | `9.045` | `89` | `init (+1000)` | **YES** | Clean-Room Baseline #1: 13-strategy C++20 portfolio (`PoolBeam` + `P2Beam` + `HybridMixed` + `ExactTinyBFS` + `dag_polish`); `355.9s` wall (4 CPU threads); `-1,313,290` vs `REF-0` (8.42x); max_len=349, max_bytes=5,005; exported `submissions/exp001_constructor_v1.csv` |
| `EXP-001-dev` | 2026-12-06 | `TASK-1` / `constructor_v1` | **YES** | `dev40_scored` (32) | 32/32 | `5,598` | `6.980` | `5.980` | `9.212` | `7.985` | `6.161` | `4.508` | `7.627` | `1` | `init (+32)` | **YES** | `dev40_scored` slice of `store` after `EXP-001` ingestion (`-40,900` vs `REF-0-dev`, 0.1204x; max_len=347, med peak_live=31.5) |
| `EXP-001-prac` | 2026-12-06 | `TASK-1` / `constructor_v1` | **YES** | `practice` (200) | 200/200 | `35,983` | `6.797` | `5.798` | `9.435` | `8.080` | `5.474` | `4.158` | `9.277` | `17` | n/a | NO (eval only) | Verified `runs/constructor/practice_v1.csv` (`tiny`: 50 ops / 1.190 ops/t; `75.7s` wall on 4 CPU threads; max_len=349, med peak_live=31.0) |
| `EXP-002-dev` | 2026-12-06 | `TASK-6` / `cuda_d2_engine_v4` | **YES** | `dev40_scored` (32) | 32/32 | `5,073` | `6.325` | `5.325` | `8.655` | `7.129` | `5.437` | `4.025` | `7.025` | `9` | `-525 (-9.38% vs Base#1)` | **YES (Wave 2 merge)** | CUDA D2/D3 Bloom lateral walk + `7_REM_MITM` + `try_splice_schedule` + peak-48 de-pressurizer (`runs/cuda_d2/dev40_v4`, warm-start Baseline #1, 5.0s/puz, RTX 2070, `124.7s` wall; 30 improved, 2 tied, 0 regressed; max_len=337) |
| `EXP-002-dev40` | 2026-12-06 | `TASK-6` / `cuda_d2_engine_v4` | **YES** | `dev40` (40) | 40/40 | `6,132` | `6.322` | `5.322` | `8.770` | `7.102` | `5.343` | `4.021` | `7.098` | `10` | `-596 (-8.86% vs Base#1)` | **YES (Wave 2 merge)** | Full 40-puzzle `dev40` (32 scored `5,598->5,073` `-525` + 8 practice `1,130->1,059` `-71`, `145.5s` RTX 2070 wall) |
| `EXP-003-dev` | 2026-12-06 | `TASK-8` / `triwalk_v1_30s` | **YES** | `dev40_scored` (32) | 32/32 | `4,979` | `6.208` | `5.208` | `8.788` | `7.164` | `4.955` | `3.864` | `6.919` | `5` | `-619 (-11.06% vs Base#1)` | **YES (Wave 2 merge)** | C++20 Value-Graph Triwalk Annealing + 1-to-3 target Cone-LNS + Joint-Hub swap (`runs/triwalk/dev40_30s.csv`, 30s/puz on 3 CPU threads, 32/32 improved; 5s ablations: `--no-soft-reg` `5,098`, full `5,101`, `--no-hub` `5,107`, `--max-destroy 1` `5,126`, `--no-lateral` `5,151`) |
| `EXP-004` | 2026-12-06 | `TASK-7` / `struct_solver_v1` | **YES** | `scored` (1,000) | 1000/1000 | `186,551` | `6.935` | `5.935` | `9.922` | `8.478` | `5.082` | `4.306` | `10.284` | `173` | `+9,462` (`net_merge=-3,289`) | **YES (293 improved)** | Production C++20 structural family solver (`shared` MDL-ACD + prefix harvesting, `mult` Steiner subproducts, `mixed` decade split); beat `constructor_v1` on 293/1,000 puzzles (`shared` alone **`-1,855` ops** across 281 puzzles); `practice` 200 = `38,691` (`7.309` ops/t) |
| `EXP-005-dev` | 2026-12-06 | `TASK-7` / `cpsat_recomb_bridges` | **YES** | `dev40_scored` (32) | 32/32 | `5,437` | `6.779` | `5.779` | `9.163` | `7.876` | `5.668` | `4.352` | `7.352` | `3` | `-161` vs Base#1 (`-77` vs best input on dev40) | **YES (Wave 2 merge)** | Exact OR-Tools CP-SAT multi-lineage recombination + 1-step bridge nodes pooling `constructor_v1` + `struct_solver_v1` (`184.4s` on 40p; improved 26/40 over best input; 4 puzzles actively used bridge nodes) |
| `SUB-001` | 2026-12-06 | **Wave 2 Clean-Room Store Merge** | **YES** | `scored` (1,000) | 1000/1000 | **`173,209`** | **`6.439`** | **`5.439`** | `8.899` | `7.746` | `4.968` | `4.170` | `8.953` | `112` | **`-3,880` vs EXP-001** | **STORE HEAD** | **Live Kaggle Submission ref `59444090` (`submissions/cleanroom_wave2_current.csv`): Official Kaggle Public Score = `173209` (exact 100% parity!)**; note `Triwalk` & `CUDA D2` have only run on 32/1,000 puzzles so far (`dev40_scored` store head = **`4,890`**, `6.097` ops/t, `-708` / `-12.65%` vs Base#1) |

---

## Detailed Experiment Notes

### `EXP-001` — Clean-Room Baseline #1 (`constructor_v1`)
- **Date (UTC):** 2026-12-06 | **Run ID:** `exp001_constructor_v1` | **Solver:** `constructor_v1` (`cpp/constructor`, [constructor_v1_report.md](document://constructor_v1_report.md))
- **Hypothesis:** A 100% clean-room C++20 multi-strategy portfolio combining exact tiny BFS, dynamic 48-register `PoolBeam` with MDL hub/atom seeding, persistent-kit `P2Table` backward beam / reverse divisor scan / dual delta-chaining, `HybridMixed`, and value-DAG polishing will establish a strong, fast, 1,000/1,000 valid clean-room baseline an order of magnitude below `sample_submission.csv` while exposing the exact Wave 2 optimization bottlenecks by family.
- **Key Change:** Initial clean-room population of `store/best/` (`1,000/1,000` scored puzzles ingested with `0` invalid rejections). Round-trip verified local export written to `submissions/exp001_constructor_v1.csv`.
- **Compute Cost:** `355.9s` wall time on 4 CPU threads (`--budget-ms 900 --save-top-k 3`) for 1,000 scored puzzles (`355.9 ms/puzzle` wall); `75.7s` wall on 4 threads for 200 practice puzzles.
- **Takeaway for Wave 2:** `independent` (`60,832`) + `mixed` (`49,878`) account for **62.5%** of total scored ops and **100%** (89/89) of `peak_live==48` register-cap hits; `>0.9` high-ceiling puzzles average `9.045` ops/t vs `~6.0` ops/t below `0.9`.

### `EXP-002-dev` — Wave 2 CUDA D2/D3 Bloom Lateral Rebuild Engine v4 (`cuda_d2_engine_v4`)
- **Date (UTC):** 2026-12-06 | **Run ID:** `exp002_cuda_d2_v4_dev40` | **Solver:** `cuda/d2_engine` v4 (`TASK-6`, [cuda_d2_engine_report.md](document://cuda_d2_engine_report.md)) | **Candidate Dir:** `runs/cuda_d2/dev40_v4`
- **Hypothesis:** A GPU-accelerated Depth-2 / Depth-3 blocked Bloom filter (`--bloom-mb 1024`) with exact witness verification, full-`S1` GPU retention, two-stage small-remainder MITM (`7_REM_MITM`), CPU value-set lateral walk + redundancy quenching, and order-preserving splice scheduling (`try_splice_schedule`) + peak-48 de-pressurizer can systematically find shorter multi-op rebuilds across all 4 families.
- **Result:** `dev40_scored` `5,598 -> 5,073` (`-525` ops, `-9.38%`, `6.325` ops/t; 30/32 improved, 0 regressed; `>0.9` `-171` ops); full `dev40` `6,728 -> 6,132` (`-596`, `-8.86%`).
- **Compute Cost:** `124.7s` wall on RTX 2070 for `dev40_scored` (`22.39 ms` mean D2 build, `7.45 ms` mean query, `21.60B` values inserted, `0` false-accepts).

### `EXP-003-dev` — Wave 2 C++20 Value-Graph Triwalk Annealing & Cone-LNS (`triwalk_v1`)
- **Date (UTC):** 2026-12-06 | **Run ID:** `exp003_triwalk_30s` | **Solver:** `cpp/triwalk` (`TASK-8`) | **Candidate:** `runs/triwalk/dev40_30s.csv`
- **Hypothesis:** Value-set Triwalk annealing with lateral basin hopping, 1-to-3 target Cone-LNS, joint shared-hub swaps, and `reg_sched.hpp` integration will significantly compress shared value banks beyond constructive baselines.
- **Paired 5s Ablations on `dev40_scored` (3 threads, `--seed 42`, vs `5,598`):**
  - `--no-lateral`: `5,151` (`-447`) | `--max-destroy 1`: `5,126` (`-472`) | `--no-hub-swap`: `5,107` (`-491`) | Full (`soft=50`): `5,101` (`-497`) | `--no-soft-reg`: `5,098` (`-500`).
- **30s Result:** `dev40_scored` **`4,979`** (`-619` ops, `-11.06%`, 32/32 improved; `shared` `4.955` ops/t `-240`, `multiplicative` `3.864` ops/t `-128`, `mixed` `7.164` `-165`, `independent` `8.788` `-86`).
- **Diagnostic Finding:** On 60-bit `independent` puzzles (`scored_0255`: 345, `scored_0610`: 332), programs still retain 234–271 single-use private helpers from Baseline #1's Horner basin; closing the gap to ~255–265 requires multi-scale bank seeding + `T = d1 * d2 +- r` quotient-nudge search (scoped in `TASK-9` and `TASK-10`).

### `EXP-004` & `EXP-005-dev` — Wave 2 C++ Structural Solver (`struct_solver_v1`) & CP-SAT Recombiner (`cpsat_recomb`)
- **Date (UTC):** 2026-12-06 | **Solvers:** `cpp/struct_solver` + `src/cpsat_recomb.py` (`TASK-7`)
- **Result (`struct_solver_v1`):** `1,000/1,000` valid on `scored` (`186,551` standalone), beating `constructor_v1` on **293 puzzles** for **`-3,289` net merge savings** (dominated by `shared` `-1,855` ops across 281 puzzles, proving the MDL-ACD + binary-prefix harvesting hypothesis from `research/structure_findings.md`).
- **Result (`cpsat_recomb_bridges`):** `40/40` valid on `dev40` (`184.4s` wall), strictly improving **26/40 puzzles** (`6,582 -> 6,505`, `-77` ops over the per-puzzle best of `constructor_v1` + `struct_solver_v1`), with 4 puzzles actively using discovered 1-step bridge nodes.

### `SUB-001` — First Live Kaggle Submission (`173,209` Verified Parity)
- **Date (UTC):** 2026-12-06 | **Kaggle Ref:** `59444090` | **File:** `submissions/cleanroom_wave2_current.csv`
- **Local Store Score:** `173,209` (`1,000/1,000` valid; `dev40_scored` store head = `4,890`, `6.097` ops/t)
- **Official Kaggle Public Score:** **`173209`** (`SubmissionStatus.COMPLETE`, 0 discrepancies vs local verifier, 99 submissions remaining today).
- **Important Context:** `Triwalk v1` and `CUDA D2 v4` have only been run on the 32 `dev40_scored` puzzles so far (968 scored puzzles are still pure constructive baselines!). Running `Triwalk` + `CUDA D2` across the remaining 968 puzzles (on workstation + Kaggle's 10 private CPU workers and 2x T4 GPUs) is projected to immediately cut the live score into the `~150k` range before v2/v5 algorithmic breakthroughs (`TASK-9` & `TASK-10`) push toward `<130k -> <125k -> <122.5k`.

---

## Row Template (Copy When Logging New Clean-Room Runs)

```markdown
| `EXP-XXX` | YYYY-MM-DD | `<agent>/<solver_version>` | YES | `dev40` / `scored` | `40/40` / `1000/1000` | `<total_ops>` | `<ops_per_target>` | `<bank_excess_ops_per_target>` | `<ind>` | `<mix>` | `<shr>` | `<mul>` | `<gt09>` | `<peak_live_48_count>` | `<delta / net_merge>` | YES / NO | `<hypothesis, key change, runtime, store snapshot tag>` |
```
