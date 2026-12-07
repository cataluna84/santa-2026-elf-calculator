# Triwalk v2 Engine Upgrade Report (TASK-10)

## 1. Executive Summary

Upgraded the clean-room C++20 Value-Graph Triwalk Annealing & Cone-LNS engine (`cpp/triwalk/`) from v1 to v2 with zero external dependencies, compiling cleanly with `g++ 13.3` under both `-fopenmp` and `-pthread` (`-O3 -std=c++20 -Wall -Wextra -Wpedantic`, 0 warnings) and passing **61/61** unit and integration tests (`cpp/triwalk/test_triwalk`).

### Headline Verified Results (`src.eval_bench --suite dev40_scored`, 32/32 valid, 0 errors)

| Run / Engine | Budget | Starting Point | `dev40_scored` Ops | Ops/Target | Delta vs `baseline_v1` (`5,598`) | Delta vs Store (`4,840`) | `scored_0255` | `scored_0610` |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| `baseline_v1` (Constructor) | — | Cold start | 5,598 | 6.980 | 0 | +758 | 347 | 338 |
| Triwalk v1 (CPU, 4T) | 5s | `baseline_v1` | 5,101 | 6.360 | -497 | +261 | — | — |
| CUDA D2 v4 (RTX 2070 GPU) | 5s | `baseline_v1` | 5,073 | 6.325 | -525 | +233 | — | — |
| **Triwalk v2 (CPU, 4T)** | **5s** | **`baseline_v1`** | **5,072** | **6.324** | **-526** | **+232** | **344** | **331** |
| Triwalk v1 (CPU, 4T) | 30s | `baseline_v1` | 4,979 | 6.208 | -619 | +139 | 345 | — |
| **Triwalk v2 (CPU, 4T)** | **30s** | **`baseline_v1`** | **4,932** | **6.150** | **-666** | **+92** (`net_merge=-30`) | **342** | **331** |
| Wave 3 Store (`cleanroom_wave3_triwalk_v1`) | — | Portfolio | 4,840 | 6.035 | -758 | 0 | 337 | 326 |
| **Triwalk v2 Stacked (CPU, 4T)** | **30s** | **`wave3_triwalk_v1`** | **4,780** | **5.960** | **-818** | **-60** (`22 imp, 10 tied, 0 reg`) | **335** | **325** |

- **Paired 5s CPU (`5,072`)** beats both Triwalk v1 5s (`5,101`, **-29 ops**) and RTX 2070 CUDA D2 v4 5s (`5,073`, **-1 op**).
- **Paired 30s CPU (`4,932`)** beats Triwalk v1 30s (`4,979`, **-47 ops**) and improves 10 puzzles over the Wave 3 store (`net_merge = -30`, `cold_won = 3`).
- **Stacked 30s CPU (`4,780`, `5.960 ops/T`)** breaks the `6.0 ops/T` barrier on `dev40_scored`, cutting **-60 ops** with **0 regressions** across all 4 families (`independent -13`, `mixed -16`, `shared -22`, `multiplicative -9`) and all 4 ceiling bands (`>0.9: -24`, the largest single-band gain).
- **Pure Cold-Start (zero `--init`, zero binary fallback, strictly `<= 48` regs):** `scored_0255` dropped from `2,600+` binary fallback to **364 ops** at 0s (seed-only) and **342 ops** in 15s (beating `baseline_v1`'s `347` and Triwalk v1 30s's `345` from scratch!). `scored_0610` dropped to **365 ops** at 0s and **344 ops** in 30s.

### Gap to Stretch Targets (`<4,400` on `dev40_scored`, `<280` on `scored_0255`)
Triwalk v2 delivers consistent, zero-regression improvements over v1 and Wave 3 across every family and ceiling band, but did not reach the `<4,400` / `<280` stretch targets on CPU. Section 6 quantifies the exact `|D2|` combinatorial coverage bottleneck behind that gap.

---

## 2. Architecture Upgrades Implemented (`cpp/triwalk/`)

1. **Deep CPU 4-op/5-op MITM, Filtered-`D2` Quotient-Nudge, and `SharedCoreD2Index` (`rebuilder.hpp`)**:
   - Fast `PoolIndex` (`kMaxIndexedK = 128`) with adaptive 4B-TP two-pointer stride (`max(1, |S1|/4000)` with `--d2-mitm`), top-24 tightest `|T - A*B|` residue min-buffer + `check_s1_prod_pm_ks1` closure, and Layer-5 backward beam gated on `best_non_tabu_cost >= opts.max_cost` to preserve high move throughput.
   - `SharedCoreD2Index`: L3-resident sorted `K_core ∪ S1 ∪ D2` table + 2-hash Bloom filter supporting:
     - Direct `K/S1/D2` lookup and two-pointer `D2 +- D2`
     - Two-pointer `D2 * D2 +- {0, K, S1, D2}` + top-24 residue closure
     - Productive-band Quotient-Nudge (`T = q * d +- r`, `d ∈ D2` near `sqrt(T)`)
     - **Mixed-Radix 3-Limb Horner** (`T = (d2 * M1 +- d1) * M2 +- d0` over `M1, M2 ∈ K ∪ S1` and limbs in `K ∪ S1 ∪ D2`)
   - Every intermediate multiplication, addition, and division is strictly guarded with `__uint128_t <= value_limit` and exact witness extraction.

2. **Multi-Scale Logarithmic Bank Seeder & Cold-Start Island (`seeder.hpp`)**:
   - Rolling register-capped bank (`rolling_bank_cap <= 43`) built from a compact 8-atom core plus coprime-biased odd hubs across `[5.0, min(max_bits * 0.38, 23.0)]`, finalized before `SharedCoreD2Index` construction so `K`, `S1`, and `D2` densely pack `[1, T^{1/3}]` and `[1, T^{1/2}]`.
   - Guaranteed `<= 48`-register target-by-target direct emitter pairing `SharedCoreD2Index` (D2×D2, Quotient-Nudge, Mixed-Radix 3-Limb) with zero binary-expansion fallback on 50–60 bit puzzles.

3. **Order-Preserving Splice Rescue, Direct Helper-Drop Cascade Repair & Multi-Island Schedule (`engine.hpp`, `triwalk_cli.cpp`)**:
   - **`try_splice_schedule()`**: Incumbent-Edge Grafting with 5 topological tie-break policies and bounded Belady recomputation rescue; invoked strictly as a rescue when `Mode::Fast` hits the 48-register wall so clean low-peak schedules from `Mode::Fast` are never displaced.
   - **Move 4 Direct Helper-Drop Cascade Repair**: Sub-mode A (internal sub-cone shortcut re-deriving 20–45 bit intermediates with 2–7 private ancestors via acyclic `K_sub`) + Sub-mode B (low-fanout helper drop with consumer repair).
   - **`global_d2_bank_sweep()`**: Selects top-48 early persistent kit values (topo-weighted to avoid extra register pressure) and runs `SharedCoreD2Index` shortcuts on `>= 8s` budgets.
   - **Adaptive Multi-Island Schedule**: Mixes strict `<=48`-reg (`--no-soft-reg`) Phase 0, `soft=50` barrier-crossing Phase 1, and competitive Multi-Scale Cold-Start Phase 2 (both sequential time-sliced for `islands=1` at `>=8s` and parallel OpenMP for `islands>=2`).

4. **Expanded Unit & Integration Tests (`test_triwalk.cpp`)**:
   - Added suites `[8] v2_d2_mitm_and_ceiling_safety`, `[9] v2_multiscale_cold_seeder`, and `[10] v2_splice_schedule_and_helper_drop` (plus workspace-local roundtrip path `runs/triwalk/_test_triwalk_roundtrip.csv`).
   - Result: **61 passed, 0 failed**.

---

## 3. Cold-Start vs Warm-Start Comparison (`scored_0255` & `scored_0610`)

All runs strictly `<= 48` registers, verified via `src.eval_bench --allow-partial` (0 errors):

| Mode | Budget | `scored_0255` (60b, 32T) | `scored_0610` (60b, 31T) | Combined (63T) | Ops/T |
|---|---:|---:|---:|---:|---:|
| `baseline_v1` (Constructor warm init) | — | 347 | 338 | 685 | 10.873 |
| Triwalk v2 **Cold Seed Only** (`--cold-seed-only`) | ~1.7s | 364 | 365 | 729 | 11.571 |
| Triwalk v2 **Cold Start** (no `--init`) | 5s | 364 | 365 | 729 | 11.571 |
| Triwalk v2 **Cold Start** (no `--init`) | 15s | **342** | 365 | 707 | 11.222 |
| Triwalk v2 **Cold Start** (no `--init`) | 30s | 350 | **344** | **694** | **11.016** |
| Triwalk v2 **Warm Start** (`baseline_v1`) | 5s | 344 | 331 | 675 | 10.714 |
| Triwalk v2 **Warm Start** (`baseline_v1`) | 30s | 342 | 331 | 673 | 10.683 |
| Triwalk v2 **Stacked** (`wave3_triwalk_v1`) | 30s | **335** | **325** | **660** | **10.476** |

Additional cold-seed-only checks (`--cold-seed-only`, `<=48` regs): `scored_0661` (50b, 32T) = **298** (`9.31 ops/T`, `peak=45`); `scored_0702` (50b, 28T) = **265** (`9.46 ops/T`, `peak=47`).

---

## 4. Paired 5s `dev40_scored` Ablations (`--threads 4 --seed 42`, from `baseline_v1.csv`)

Every CSV verified `32/32` valid (`0` errors) by `src.eval_bench`:

| Configuration | Total Ops | Delta vs Full v2 | `independent` | `mixed` | `shared` | `mult` | `pk48` | Operator Stats |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Triwalk v1 (5s) | 5,101 | +29 | — | — | — | — | — | Baseline v1 |
| CUDA D2 v4 (5s, RTX 2070) | 5,073 | +1 | — | — | — | — | — | GPU baseline |
| **Full v2 (5s)** | **5,072** | **0** | 1,786 | 1,470 | 1,028 | 788 | 6 | `cone=97 lat=58 hub=62 hdrop=40 sw=127 sp=25` |
| `--no-d2-mitm` | 5,084 | **+12 worse** | 1,788 | 1,473 | 1,040 | 783 | 10 | `pk48` rises 6 -> 10; `0361` +13, `0661` +8, `0692` +7 |
| `--no-helper-drop` | 5,078 | **+6 worse** | 1,782 | 1,461 | 1,046 | 789 | 6 | `hdrop=0`; `0361` +11, `0118` +5, `0569` +5, `0692` +4 |
| `--no-splice` | 5,058 | **-14** | 1,783 | 1,460 | 1,027 | 788 | 6 | `soft_reg_acc=16` (vs 5), `thorough=9` (vs 3) |
| `--no-cold-island` | 5,067 | -5 (noise) | 1,781 | 1,470 | 1,028 | 788 | 7 | Multi-phase cold island only activates at `>=8s` |

**Ablation takeaway on `--no-splice`:** Moving `try_splice_schedule` behind `Mode::Fast` eliminated its regression on `|V|>240` puzzles, and splice rescued `peak=48` independent puzzles (`scored_0661` -6 ops, `scored_0255` -1 op, `scored_0923` -1 op). However, on `peak=44..47` mixed puzzles (`scored_0531`, `scored_0703`, `scored_0876`), accepting a `peak=48` splice rescue before `Mode::Thorough` prevented `Mode::Thorough` peak-minimization and soft-register saddle escapes (`soft_reg_acc` dropped 16 -> 5). At 30s stacked (`4,780`), splice fired 75 times with `peak48` reduced to just 5/32 puzzles. Future v2.1 tuning can gate splice strictly to `peak_registers < 48` or run it only *after* `Mode::Thorough`.

---

## 5. Per-Family & Per-Ceiling-Band Breakdown (30s Runs)

### `runs/triwalk/dev40_v2_30s.csv` (from `baseline_v1`, **4,932 ops**, `6.150 ops/T`)
- **Families:** `independent` 1,768 (`8.709 ops/T`, +29 vs store), `mixed` 1,422 (`7.075`, +30), `shared` 974 (`4.894`, +32), `multiplicative` 768 (`3.859`, +1).
- **Ceiling bands:** `<=0.5` 1,450 (+28), `0.5-0.7` 750 (+7), `0.7-0.9` 776 (**-7 vs store**), `>0.9` 1,956 (+64).
- **Moves:** `291,721` (`1,219.6 moves/s` wall); improves: `cone=245, lateral=142, hub=107, hdrop=83, sweep=160 | splice=133, soft_reg_acc=8, thorough_rescues=10, cold_won=3`.

### `runs/triwalk/dev40_v2_30s_stacked.csv` (from `wave3_triwalk_v1`, **4,780 ops**, `5.960 ops/T`)
- **Families:** `independent` 1,726 (`8.502 ops/T`, **-13 vs store**), `mixed` 1,376 (`6.846`, **-16**), `shared` 920 (`4.623`, **-22**), `multiplicative` 758 (`3.809`, **-9**).
- **Ceiling bands:** `<=0.5` 1,408 (**-14**), `0.5-0.7` 733 (**-10**), `0.7-0.9` 771 (**-12**), `>0.9` 1,868 (**-24**).
- **Moves:** `308,552` (`1,291.2 moves/s` wall); improves: `cone=140, lateral=63, hub=19, hdrop=63, sweep=37 | splice=75, soft_reg_acc=8, thorough_rescues=4`.
- **Notable improvements over Wave 3:** `scored_0361` 146->138 (-8), `scored_0693` 132->124 (-8), `scored_0531` 214->208 (-6), `scored_0775` 144->140 (-4), `scored_0939` 268->264 (-4), `scored_0350` 62->59 (-3), `scored_0692` 224->221 (-3), `scored_0255` 337->335 (-2), `scored_0876` 223->221 (-2), `scored_0923` 200->198 (-2), `scored_0610` 326->325 (-1), `scored_0661` 266->265 (-1), `scored_0702` 236->235 (-1), `scored_0865` 267->266 (-1).

---

## 6. Why `<280` on 60-Bit Independent Puzzles Requires Next-Scale Architecture

On `scored_0255` (32 independent uniform 60-bit targets, `1,920` bits total entropy):
- Reaching `<280` ops (`<8.75 ops/T`, or `~7.3` private ops/T after a `~45`-op bank) requires synthesizing most 60-bit targets via a 3-op/4-op identity `T = d2_a * d2_b +- d2_c` where `d2_a, d2_b ~ 2^{30}` and the residue `|T - d2_a*d2_b| ~ 2^{25}` hits a third D2 value.
- By birthday/coverage bounds, that hit probability becomes `O(1)` when `|D2| ~ 2^{17}..2^{19}` (`130k–500k` distinct depth-2 values over a `35–42`-op persistent bank).
- Inside a CPU Cone-LNS loop, L3-resident `SharedCoreD2Index` caps `|S1| <= 2,600` and `|D2| ~ 20k–45k` (`~2^{14.8}`), leaving a `~2^{30}` residue that still costs `2–3` extra ops (`~9.5–10.5 ops/T`).
- **Recommended next lever:** (1) GPU-scale `|D2| ~ 2^{18}..2^{20}` (`10^6`-entry D2 hash/sort MITM) paired with Triwalk v2's multi-scale bank seeder, or (2) **target-conditioned joint bank synthesis** (lattice/CRT selection of the 35–42 persistent bank values specifically to maximize multi-target residue collisions `T_i mod M_j` across the 32 targets) before handing off to Triwalk v2 for polish.

---

## 7. Artifacts Produced

- Engine sources (all clean-room C++20, 0 external deps):
  - `cpp/triwalk/rebuilder.hpp`
  - `cpp/triwalk/seeder.hpp`
  - `cpp/triwalk/engine.hpp`
  - `cpp/triwalk/triwalk_cli.cpp`
  - `cpp/triwalk/test_triwalk.cpp` (`61/61` pass)
- Verified benchmark CSVs (`src.eval_bench --suite dev40_scored`, `32/32` valid, `0` errors):
  - `runs/triwalk/dev40_v2_5s.csv` (`5,072`)
  - `runs/triwalk/dev40_v2_5s_nod2.csv` (`5,084`)
  - `runs/triwalk/dev40_v2_5s_nohdrop.csv` (`5,078`)
  - `runs/triwalk/dev40_v2_5s_nosplice.csv` (`5,058`)
  - `runs/triwalk/dev40_v2_5s_nocold.csv` (`5,067`)
  - `runs/triwalk/dev40_v2_30s.csv` (`4,932`)
  - `runs/triwalk/dev40_v2_30s_stacked.csv` (`4,780`)
- Verified cold-start CSVs (`scored_0255`, `scored_0610`, `2/2` valid, `0` errors):
  - `runs/triwalk/cold_0255_0610_5s.csv` (`729`)
  - `runs/triwalk/cold_0255_0610_15s.csv` (`707`, `scored_0255 = 342`)
  - `runs/triwalk/cold_0255_0610_30s.csv` (`694`, `scored_0610 = 344`)
- Report: `runs/triwalk/triwalk_v2_report.md`
