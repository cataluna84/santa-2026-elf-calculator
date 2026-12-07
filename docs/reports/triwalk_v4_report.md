# Triwalk v4 Report (`TASK-26`): Cross-Cone Braiding, Diversity-Gated Neutral Walk + ILS, and Multi-Target R&R-K

**Date:** 2026-12-07
**Author:** Triwalk C++ Specialist (`TASK-26`)
**Code:** `cpp/triwalk/cross_merge.hpp` (new), `cpp/triwalk/engine.hpp`, `cpp/triwalk/triwalk_cli.cpp`, `cpp/triwalk/test_triwalk.cpp`, `cpp/triwalk/Makefile`
**Benchmarks (strict paired 30s/puzzle, `--threads 4 --seed 2026`):**
- Control (`Triwalk v3`, `--no-cross-merge --no-ils --no-rrk`): `runs/triwalk/dev40_v3_ctrl_30s_w7.csv`
- Treatment (`Triwalk v4`, full Moves 1–9 + ILS): `runs/triwalk/dev40_v4_30s_w7.csv`

---

## 1. Executive Summary

Triwalk v4 upgrades `cpp/triwalk/` with three orthogonal algorithmic operators targeting deep cross-cone intermediate sharing, plateau/register-ceiling escape, and `K = 3..4` multi-target joint rewrites:

1. **Move 8 (`CrossMerge` / "Birthday-Paradox Braider", `cpp/triwalk/cross_merge.hpp`):** Bitset-exact acyclicity & exclusive sub-cone analysis across all private (`fanout == 1`) and low-fanout (`fanout <= 2`) intermediates, scanning 5 bridge families (8A/8B additive/subtractive `|v-u|`, `u+v` in `K ∪ S1 ∪ D2`; 8C small-multiple & full `S1`-quotient exact-division bridges; 8D 4-node affine birthday parallelograms `v1 ± u1 == v2 ± u2`; 8E 2-node common-parent midpoint `(u+v)/2`, `gcd(u,v)`, and deep shifted-factor probes).
2. **Diversity-Gated Neutral Walk + Bounded ILS Basin-Hopping (`cpp/triwalk/engine.hpp`):** O(1) 4,096-state 2-generation `RecentTabuRing` Zobrist filter, private-cone concentration tie-breaking (preferring strictly lower `peak_live` and blocking neutral drift into `peak == 48`), plus stagnation-triggered bounded ILS kicks (ruining 3–4 peak-overlapping / log-clustered / high-cost cones with strict helper tabu, tight `+1` uphill slack first, greedy `CrossMerge` + `Move 5` descent, and strict global-best rollback safety).
3. **Move 9 (`R&R-K`, `K = 3..4` Multi-Target Joint Ruin-and-Recreate with Dynamic Cone Ordering, `cpp/triwalk/engine.hpp`):** Simultaneously destroys 3 (or 4 when `peak_live >= 47`) related targets, evaluates 2–3 dynamic cone orderings (smallest-first, largest-first, highest-shared-factor/affinity-first) with lead-target helper tabu on secondary orderings, zero-copy overlays combining Deep MITM + Move 5 Shifted Pollard-Rho + inline Move-8 overlay bridging + joint hub pre-seeding.

### Headline Result (`dev40_scored`, 32 scored puzzles, 802 targets, 30s/puzzle)

Starting from a bit-identical snapshot of the post-`EXP-021` Wave 7 store head (`4,534` ops, SHA-256 `93b169e5...`, `--threads 4 --seed 2026`):

| Metric | Wave 7 Head | Triwalk v3 Control (30s) | Triwalk v4 Full (30s) | v4 vs v3 |
|---|---:|---:|---:|---:|
| **Valid programs** | 32/32 | 32/32 | 32/32 | — |
| **Total ops (`dev40_scored`)** | 4,534 | 4,527 (`-7`) | **4,526 (`-8`)** | **`-1` op** |
| **Ops / target** | 5.6534 | 5.6446 | **5.6434** | **`-0.0012`** |
| **Bank/excess ops/target** | 4.6534 | 4.6446 | **4.6434** | **`-0.0012`** |
| **`peak_live == 48` count** | 6 | 6 | **2** | **`-4` (`-67%`)** |
| **Median / Max `peak_live`** | — | 27.0 / 48 | **26.5 / 48** | **`-0.5`** |
| **Max length / bytes** | — | 312 / 4,468 | 312 / 4,468 | `0` |
| **Wall time (4 threads)** | — | 238.36s | 238.37s | `+0.01s` |
| **Total moves (moves/s/thread)** | — | 279,987 (293.9) | 238,824 (250.7) | `-14.7%` |
| **Ensemble `min(v3, v4)`** | 4,534 | — | **4,523 (`-11`)** | **`-4` vs v3** |

All builds compile with **0 warnings** (`-O3 -std=c++20 -Wall -Wextra -Wpedantic`) under both `-fopenmp` and `-pthread`, and **`132/132` unit tests pass** (`83` original + `49` new v4 checks).

---

## 2. Algorithmic Design Details

### 2.1 Move 8: Cross-Cone Private Intermediate Merging (`cpp/triwalk/cross_merge.hpp`)
- **Precomputation (~5–23 ms on `N = 165..322` Wave 7 DAGs):**
  - Exact 512-bit (`8 x uint64_t`) descendant bitsets `desc_bits[v]` in reverse topological order.
  - Exact exclusive ancestor sub-cone bitsets `e_bits[v]` (all non-start/non-target ancestors whose consumers all lie inside `E(v)`) with `forbid_bits[v] = desc_bits[v] | e_bits[v]`.
  - O(1) hash indices over `K_map` (`val -> node_id`), `S1_map` (`val -> {pa, pb}`), and compact `D2_map` (up to 12,000 2-step values from the top 40 core nodes).
  - Structural diagnostic on Wave 7 `dev40_scored` large DAGs confirmed abundant cross-cone structure: e.g., `scored_0255` (`N=322`, `fan1=200`, `84` private sub-cones with `|E(v)| >= 4`), `scored_0610` (`N=318`, `fan1=202`, `77` with `|E(v)| >= 4`), `scored_0939` (`N=266`, `fan1=120`, `33` with `|E(v)| >= 4`), with `10–15` immediate zero-cost cross-cone braids per DAG.
- **Scans & Safety:**
  - **Scan 1 (8A/8B/8C):** Every victim `v` (`|E(v)| >= 2`, `fanout <= 2`) against every acyclic donor `u` (`!forbid_bits[v].test(u)`): additive/subtractive (`|v-u|`, `u+v` in `K ∪ S1 ∪ D2`), multiplicative (`v = q*u ± rem` with `q ∈ K ∪ S1` — not capped to small `q <= 16` — and `rem ∈ {0} ∪ K ∪ S1`), and ceiling-safe exact-division (`u = q*v ± rem`, strictly checking `q*v <= value_limit`).
  - **Scan 2 (8D):** Birthday-paradox 4-node affine parallelograms hashing `v - u` and `v + u` across top-72 victims (`|E(v)| >= 2`) x top-96 donors to merge two disjoint pairs via one shared `d` (`E(v1) + E(v2) -> {d, v1, v2}`, strict saving whenever `c1 + c2 >= 4`).
  - **Scan 3 (8E):** 2-node common-parent merges for close victim pairs `(u, v)` testing midpoint `H = (u+v)/2`, `gcd(u, v)`, and optional deep shifted-factor probes.
  - Strict candidates (`net_saving >= 1`) are always tried first in descending saving order; neutral braids (`net_saving == 0`) are shuffled and capped to 1 hop per sweep to reshape cone boundaries for Moves 1/5/7/9.

### 2.2 Diversity-Gated Neutral Walk + Bounded ILS (`cpp/triwalk/engine.hpp`)
- **`RecentTabuRing`:** 2-generation O(1) open-addressing hash ring (`4,096` slots/generation) replacing v3's 512-entry `std::unordered_set`, eliminating neutral-walk short cycles.
- **Diversity Gate:** On `delta == 0` ties:
  - Strictly lower `peak_live` (`peak < cur_peak <= 48`): **always accept**.
  - Neutral drift from `< 48` into `peak == 48`: **strictly rejected** (protecting register headroom).
  - Unseen state (`!tabu.contains(zh)`): accept when private-cone concentration `(max_cone_cost, sum_cone_cost^2)` strictly increases OR `peak <= cur_peak` with genuine structural swap (`sym_diff >= 2`, or `peak <= 46` and `sym_diff >= 4`).
- **Bounded ILS Kicks (`run_ils_kick`):** Triggered after stagnation (`stag_moves` + `stag_sec` + cooldown), ruins `K = 3..4` targets selected via peak-live window overlap, log-value clustering, or highest private-cone cost; rebuilds with strict helper tabu on the first two ruined targets (tight `+1` uphill slack first, `+2` fallback), runs greedy descent (`CrossMerge` + Move 5 + Deep MITM on ruined + top-3 targets), grants `60` grace moves if within `+1` of global best, and strictly rolls back to `ir.best_V` otherwise.

### 2.3 Move 9: Multi-Target (`K = 3..4`) Joint R&R-K (`cpp/triwalk/engine.hpp`)
- Destroys `K = 3` (or `K = 4` when `peak_live >= 47`) related targets chosen by peak-window overlap, log/ratio proximity, or combined private-cone cost.
- Evaluates dynamic orderings (`smallest-first`, `largest-first`, `highest-shared-factor/affinity-first`; capped to 2 orderings on `|V| >= 200` for throughput) using zero-copy overlays over `pi_work` + `ff_work`, inline 1–2 op overlay bridging, lead-target helper tabu on secondary orderings, and optional joint hub pre-seeding via `discover_joint_hubs`.
- Also allows `Mode::Thorough` register scheduling rescue whenever a strict new global record (`cand_len < ir.best_len`) is found, preventing `-1` records on large `N >= 220` DAGs from being starved at `peak == 48`.

---

## 3. Paired 30s Head-to-Head Results (`src.eval_bench` Verified)

Both outputs were verified independently with `.venv/bin/python -m src.eval_bench --suite dev40_scored --wandb --wandb-tags triwalk-v4 --wandb-group triwalk-v4-dev40`:
- **Control W&B run:** `triwalk-v3-ctrl-30s-w7-dev40` (`run-20261207_084532-osjz5mth`)
- **Treatment W&B run:** `triwalk-v4-full-30s-w7-dev40` (`run-20261207_084540-gkit5j78`)

### 3.1 Per-Family Breakdown

| Family | Puzzles | Wave 7 Init | v3 Control (30s) | v4 Full (30s) | v4 vs v3 | `pk48` (v3 -> v4) | Ensemble `min` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `independent` | 8/8 | 1,653 | 1,653 (`+0`) | 1,653 (`+0`) | `+0` | **4 -> 2** | 1,653 (`+0`) |
| `mixed` | 8/8 | 1,344 | 1,340 (`-4`) | 1,340 (`-4`) | `+0` | **2 -> 0** | **1,338 (`-6`)** |
| `multiplicative` | 8/8 | 736 | 734 (`-2`) | **733 (`-3`)** | **`-1`** | 0 -> 0 | **733 (`-3`)** |
| `shared` | 8/8 | 801 | 800 (`-1`) | 800 (`-1`) | `+0` | 0 -> 0 | **799 (`-2`)** |
| **Total** | **32/32** | **4,534** | **4,527 (`-7`)** | **4,526 (`-8`)** | **`-1`** | **6 -> 2** | **4,523 (`-11`)** |

### 3.2 Per-Ceiling-Band Breakdown (`max(T) / value_limit`)

| Band | Puzzles | v3 Control (30s) | v4 Full (30s) | v4 vs v3 | `pk48` (v3 -> v4) |
|---|---:|---:|---:|---:|---:|
| `<= 0.5` | 12/12 | 1,349 (`-2`) | 1,349 (`-2`) | `0` | **1 -> 0** |
| `0.5 - 0.7` | 4/4 | 711 (`-1`) | **710 (`-2`)** | **`-1`** | **1 -> 0** |
| `0.7 - 0.9` | 4/4 | 716 (`+0`) | **715 (`-1`)** | **`-1`** | **1 -> 0** |
| `> 0.9` | 12/12 | 1,751 (`-4`) | 1,752 (`-3`) | `+1` | **3 -> 2** |

### 3.3 Notable Per-Puzzle Differences (v3 vs v4)

| Puzzle | Family | Init | v3 (ops, peak) | v4 (ops, peak) | v4 - v3 | Note |
|---|---|---:|---:|---:|---:|---|
| `scored_0876` | `mixed` | 218 | 218 (`pk=48`) | **216 (`pk=44`)** | **`-2` (`-4` reg)** | Major v4 win + 4-reg headroom unlock |
| `scored_0361` | `shared` | 132 | 132 (`pk=30`) | **131 (`pk=31`)** | **`-1`** | Unique v4 win |
| `scored_0716` | `multiplicative` | 119 | 119 (`pk=28`) | **118 (`pk=27`)** | **`-1`** | Unique v4 win |
| `scored_0939` | `mixed` | 260 | 259 (`pk=48`) | **259 (`pk=46`)** | `0` (**`-2` reg**) | Tied ops, escaped 48-reg wall |
| `scored_0661` | `independent` | 249 | 249 (`pk=48`) | **249 (`pk=47`)** | `0` (**`-1` reg**) | Escaped 48-reg wall |
| `scored_0865` | `independent` | 259 | 259 (`pk=48`) | **259 (`pk=47`)** | `0` (**`-1` reg**) | Escaped 48-reg wall |
| `scored_0220` | `multiplicative` | 112 | 110 (`pk=26`) | **110 (`pk=24`)** | `0` (**`-2` reg**) | Both `-2`, v4 lower peak |
| `scored_0531` | `mixed` | 201 | 200 (`pk=45`) | 200 (`pk=45`) | `0` | Both `-1` |
| `scored_0489` | `mixed` | 160 | **159 (`pk=36`)** | 160 (`pk=37`) | `+1` | Unique v3 win |
| `scored_0775` | `shared` | 118 | **117 (`pk=22`)** | 118 (`pk=24`) | `+1` | Unique v3 win |
| `scored_0815` | `mixed` | 234 | **233 (`pk=47`)** | 234 (`pk=45`) | `+1` (`-2` reg) | Unique v3 win; v4 `-2` reg |

### 3.4 Operator Telemetry (v3 Control vs v4 Full, 30s)

| Operator / Counter | v3 Control | v4 Full |
|---|---:|---:|
| Move 8 `CrossMerge` (`improves` / `accepts` / `tries`) | 0 / 0 / 0 | **46 / 1,454 / 5,976** |
| Move 9 `R&R-K` (`improves` / `accepts` / `tries`) | 0 / 0 / 0 | **14 / 936 / 14,289** |
| ILS kicks (`improves_inline` / `accepts` / `kicks`) | 0 / 0 / 0 | **0 / 189 / 345** |
| Neutral walk accepts | 9,780 | 9,687 |
| Move 7 `R&R-2` improves / tries | 13 / 36,131 | **31 / 28,591** |
| Move 5 `Shifted Pollard-Rho` improves / tries | 18 / 55,531 | 18 / 43,636 |
| `sweep_improves` / `splice_saves` | 2 / 23 | **48 / 183** |

**Key takeaway:** Beyond beating v3 control directly (`-8` vs `-7` ops on the tightened `4,534` Wave 7 head), v4's strongest structural advantage is **register-headroom liberation (`peak_live == 48` cut from 6 -> 2, `-67%`)** and **strong complementarity (`min(v3, v4) = 4,523`, `-11` ops)**. On `scored_0876`, `scored_0661`, `scored_0865`, and `scored_0939`, v4 broke the 48-register wall that trapped v3, opening new optimization room for longer Kaggle runs (60s–120s/puzzle). Note that `ils_improves` only counts improvements discovered inside `run_ils_kick`'s immediate descent lambda; improvements found during the 60 post-kick grace moves are credited to the closing operator (driving the `2.4x` jump in `rr2_improves` and `8.0x` jump in `splice_saves`).

---

## 4. Verification & Build Checklist

- `make -C cpp/triwalk clean all test`: **0 warnings**, **132 passed, 0 failed** (`[1]..[12]` existing + `[13] v4_cross_merge_braider` + `[14] v4_neutral_walk_ils_and_rrk`).
- Portable `-pthread` build (`g++ -O3 -std=c++20 -pthread -Wall -Wextra -Wpedantic cpp/triwalk/triwalk_cli.cpp`): **0 warnings**, exit `0` (ready for Kaggle `g++ 13.3` under either `-fopenmp` or `-pthread`).
- CLI ablation flags verified: `--no-cross-merge`, `--no-ils`, `--no-rrk`.
- `src.eval_bench`: `32/32 VALID (COMPLETE)` on both CSVs, logged to W&B.
- No direct writes to `store/` (both CSVs saved under `runs/triwalk/` for orchestrator review/ingestion).

---

## 5. Recommendations for Wave 8 / Kaggle Scale-Up

1. **Ingest both `dev40_v4_30s_w7.csv` and `dev40_v3_ctrl_30s_w7.csv`** (or merge `min(v3, v4)`) to capture the full **`-11` op** improvement (`4,534 -> 4,523`) plus the **`peak48: 6 -> 2`** register-headroom drop on `dev40_scored`.
2. **Deploy `Triwalk v4` as the default full-1,000 CPU polisher on Kaggle (60s–120s/puzzle):** Longer time budgets directly amplify ILS multi-kick basin-hopping and `R&R-K` + `CrossMerge` cascades on the `N = 200..320` `independent` and `mixed` puzzles where `v4` already freed 1–4 peak registers.
