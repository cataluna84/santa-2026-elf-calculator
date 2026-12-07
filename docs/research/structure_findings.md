# Hidden-Structure Forensics, Clean-Room Decoders & Joint-Bank Prototype (`TASK-5`)

**Status**: Complete, reproduced, and strictly verified against `src/verifier.py` (200/200 practice, 40/40 `dev40`, 1,000/1,000 scored structure scan).  
**Owner**: `TASK-5` (`track: structure-forensics`)  
**Policy**: 100% clean-room original code and analysis; no external submissions ingested; no raw competition puzzle rows published.  
**Owned Code & Artifacts** (`.`):
- `src/structure/shared_decoder.py` — Exact MDL-scored multi-scale LLL/ACD hub harvester, hub splitter, and degree-2 atom/monomial extractor.
- `src/structure/mult_exact_bench.py` — Exact PNT union-bound prime/GCD surprise detector and 31-smoothness excess scorer.
- `src/structure/rational_graph_decoder.py` — Exact Kraft-bound pairwise rational-ratio ($p T_i \approx q T_j$) graph detector.
- `src/structure/mixed_and_ceiling.py` — Dominant-decade (`width = 1.0`) mixed-family partitioner and ceiling-headroom analyzer.
- `src/structure/proto_solver.py` (`StructV1`) & `src/structure/proto_solver_v2.py` (`StructV2`) — Verified clean-room structural DAG + pinned constant-bank + shifted chunk-factoring prototype solvers.
- `src/structure/scored_generalization.py` — 1,000-puzzle scored generalization scan and `dev40` prototype verifier.
- `runs/structure/` — Saved JSON artifacts (`proto_practice_bench.json`, `proto_practice_v2_bench.json`, `scored_generalization.json`).

---

## 1. Executive Summary

1. **All 4 non-tiny competition families have distinct, cleanly recoverable mathematical structures** that generalize out-of-sample with near-identical statistics from `practice_puzzles.csv` (200 labeled puzzles) to `puzzles.csv` (1,000 scored puzzles).
2. **Exact Information-Theoretic MDL-ACD achieves 0.0% false positives on `independent`** (`0/45` practice, `0/242` scored predicted-`independent`) while detecting **`98.0%`** (`50/51`) of practice `shared` and **`96.4%`** (`271/281`) of scored predicted-`shared` puzzles. Combined with exact GCD/prime surprise and dominant-decade partitioning, detection reaches **`100%` practice / `98.6%` scored on `shared`** (~89% target coverage), **`80.0%` practice / `76.4%` scored on `multiplicative`**, and **`81.3%` practice / `78.4%` scored on `mixed`** (~100% of the structured half), with only **`0.41%` (`1/242`)** triggers on scored `independent`.
3. **Our clean-room Python prototype (`StructV2`, strictly verified by `src/verifier.py`, zero errors, `max_peak <= 46 < 48`) cuts total instruction count by `-81.2%` (`5.33x`) on all 200 practice puzzles and `-81.5%` (`5.40x`) on `dev40_scored`**:
   - **Practice (200 puzzles, 5,294 targets)**: `297,646` ops (`56.22` ops/T binary) $\to$ `77,326` (`14.61` bank-only) $\to$ `63,732` (`12.04` `StructV1`) $\to$ **`55,877` ops (`10.55` ops/T, `StructV2`)**.
   - **`dev40_scored` (32 scored puzzles, 802 targets)**: **`8,607` ops (`10.73` ops/T)** vs `sample_submission` (`REF-0-dev`: `46,498` ops, `57.98` ops/T) — `max_peak = 44 <= 48` in `20.7s`.
   - On `shared`, `StructV2` reaches **`7.77` ops/T** (`-43.0%` over bank-only, `6.8x` over binary; `4.22–5.52` ops/T on cleaner instances); on `multiplicative`, **`6.28` ops/T** (`-26.6%` over bank-only; `4.72` ops/T on strong hub instances).
4. **Clear Wave 2 path to `#1 LB` (~`4.56` ops/T)**: `StructV2` intentionally uses only a greedy static 18-slot bank and shallow hub selection without register-optimal DAG search or shared large-radix bases. Combining our structural decoders with (a) joint multi-target addition-chain/base-$B$ synthesis for `independent` + `mixed` halves, (b) degree-2 atom/binary-prefix DAG synthesis for `shared`, (c) prime-power / shifted-factor sharing for `multiplicative`, and (d) `TASK-2`'s C++20 `cpp/scheduler/reg_sched.hpp` (`schedule_value_set` / `try_schedule_48`) directly targets the remaining ~`6.0` ops/T gap.

---

## 2. Structural Anatomy by Family

### 2.1 `shared` (25.5% practice, ~28.1% scored)
- **Latent generative mechanism**: Puzzles hide **2 to 3 medium-sized base atoms** $\{a, b, (c)\}$ (typically 11–20 bits each). Targets are generated from:
  1. Direct base atoms and **degree-2 monomials** $M \in \{a, b, c, a^2, ab, ac, b^2, bc, c^2\}$ (22–40 bits),
  2. Multiplied by small integers $k$ **or binary prefixes of the base atoms themselves** (e.g., $k = \lfloor c / 2^s \rfloor$ or $\lfloor c / 2^s \rfloor \pm 1$, which appear automatically inside the binary addition chain constructing $c$!),
  3. Perturbed by small signed offsets $r$ (frequently $r = 0$, or $|r| \le 10^3$, or another atom/prefix).
- **Key consequence**: Across `practice_puzzles.csv`, `extract_shared_atoms` explains $\ge 50\%$ of targets via degree-2 monomials alone on **`37/51` (`72.5%`)** puzzles (`57.6%` of all targets); out-of-sample on `puzzles.csv`, **`206/281` (`73.3%`)** puzzles (`61.1%` of all targets). Full MDL-ACD hub extraction (which captures higher-degree hubs and non-monomial shared divisors as well) covers **`87.4%`** of practice `shared` targets and **`89.0%`** of scored `shared` targets.
- **Wave 2 goldmine**: Many multipliers $k_i$ are **intermediate nodes of the binary/NAF addition chains** that build $a, b, c$ (e.g., $c \gg s$ and $(c \gg s) \pm 1$). Building $a, b, c$ while harvesting their prefix intermediates into the live `ValueGraph` yields $k_i$ at **0–1 extra op** instead of synthesizing $k_i$ from scratch.

### 2.2 `multiplicative` (20.0% practice, ~22.9% scored)
Splits cleanly into **two sub-regimes** (often coexisting in the same puzzle):
- **Regime M1 (Large-hub / shifted-product)**: Targets share large multiplicative hubs $d$ with small quotients and zero/small offsets ($T_i = q_i d + r_i$). Detected directly by MDL-ACD (`20/40 = 50.0%` practice; `118/229 = 51.5%` scored).
- **Regime M2 (Smooth-factor / repeated-prime / exact-GCD)**: Targets are products (or tiny shifts $T_i \pm c$) of overlapping pools of small-to-medium primes and prime powers (often 100% or heavily smooth over small primes).
  - Measured via **31-smooth bit excess**: expected bit-length of the 31-smooth part of a random integer is $\sum_{p \le 31} \frac{\log_2 p}{p - 1} \approx 4.53$ bits.
  - Observed median 31-smooth excess: **`+1.98` bits/target** on practice `multiplicative` and **`+1.96`** on scored `multiplicative`, vs **`-0.12`** (practice) and **`-0.07`** (scored) on `independent`.
  - Combined M1 + M2 detection reaches **`32/40` (`80.0%`)** on practice and **`175/229` (`76.4%`)** on scored.
- **Why the remaining ~20% miss global pairwise detectors**: Medium-tier or diffuse smooth puzzles share small factors (e.g., powers of $2, 3, 5, 7, 11, 13$) across targets without a single large repeated prime $\ge 17$ or large ACD hub. Those are still crushed at synthesis time by **shifted chunk-factoring** ($T_i \pm c = \prod f_j$ with factors grouped into live bank values / shared sub-products), which is why `StructV2` achieves **`6.28` ops/T** across *all* 40 practice `multiplicative` puzzles (`-26.6%` over bank-only, best family overall).

### 2.3 `mixed` (24.0% practice, ~23.2% scored)
- **Exact bimodal structure**: Every `mixed` puzzle is a **clean union of two disjoint halves**:
  1. An **unstructured independent half** $C_{\text{dom}}$ tightly concentrated inside a single log10 decade ($\text{width} \le 1.0$, median `52.0%` of targets on practice and `53.3%` on scored).
  2. A **structured complement** $S_{\text{out}} = T \setminus C_{\text{dom}}$ (~47% of targets) drawn from a `shared`-like or `multiplicative`-like generator spanning lower/wider scales.
- **Clean-partition verification**:
  - Practice `mixed`: **`48/48` (`100.0%`)** have **zero** detected structure inside $C_{\text{dom}}$ (`MDL < 12` and no exact-mult surprise).
  - Scored predicted-`mixed`: **`219/232` (`94.4%`)** have zero structure inside $C_{\text{dom}}$ (consistent with the metadata classifier's `96.5%` LOOCV accuracy).
  - Median 31-smooth excess is **`+1.03` bits/target** on scored `mixed` — an exact 50/50 blend of structured (`+1.95`) and independent (`-0.07`).
- **Why partitioning is mandatory**: Running global MDL-ACD on all targets $T$ dilutes the $\log_2 \binom{n}{k}$ subset penalty and pollutes LLL windows with independent targets. Running the structural decoders **specifically on $S_{\text{out}}$** lifts `mixed` detection from `34/48` to **`39/48` (`81.3%`)** on practice (`44.6%` $\to$ `51.5%` target coverage, i.e., ~100% of the structured half) and from `165/232` to **`182/232` (`78.4%`)** on scored (`48.8%` total target coverage), with zero FP impact on `independent`. (4 of the 9 practice misses are `medium` puzzles whose $S_{\text{out}}$ has only 1–3 targets.)

### 2.4 `independent` (22.5% practice, ~24.2% scored)
- **No hidden inter-target algebra**: Targets are independently sampled within a tight decade (`log10_span <= 1.0`, up to ~50 bits on `hard`).
  - MDL-ACD detects **`0/45` (`0.0%`)** on practice and **`0/242` (`0.0%`)** on scored.
  - Pairwise rational-ratio graph detects **`0/45`** on practice.
  - Median 31-smooth excess is **`-0.12`** (practice) and **`-0.07`** (scored), matching uniform random integers.
- **Where ops savings come from**: Pure **multi-target synthesis engineering**! Even our naive shifted chunk-factoring (`T ± c` factored into bank-sized chunks) drops `independent` from `19.37` (bank-only) to **`16.02` ops/T** (`-17.3%`). For Wave 2, `independent` (plus the `C_dom` half of `mixed`) accounts for **~36% of all scored targets** and is the single biggest driver of total competition score: cutting `independent` from `16` ops/T to `5–6` ops/T via **joint shared-radix bases** ($B \in [2^{11}, 2^{16}]$) + **shared digit / sub-block tables** + **meet-in-the-middle shifted factorization ($T = A \cdot B + C$ with shared $A, B, C$)** + **exact 48-register scheduling** is the decisive Wave 2 lever.

### 2.5 `tiny` (8.0% practice, ~1.6% scored)
- Small targets (`nT <= 4`, small `value_limit`), trivially solved to near-optimal **`1.55` ops/T** by BFS / small-DAG search. Note that `tiny` puzzles can have `T == value_limit` (`min_gap = 0`), whereas all non-tiny puzzles have substantial headroom (see Section 2.6).

### 2.6 High-Ceiling & Overflow Constraints (Non-Tiny Puzzles, `value_limit > 10,000`)

| Dataset (non-tiny) | Puzzles | Targets | `> 0.5 * L` (doubling & final `/k` blocked) | `> 0.85 * L` | `> 0.99 * L` | `L - T <= 1,000` | `min(L - T)` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `practice_puzzles.csv` | 184 | 5,252 | **594 (11.31%)** | 164 (3.12%, 50p) | 15 | 0 | **71,619** |
| `puzzles.csv` (scored) | 983 | 26,846 | **2,456 (9.15%)** | 632 (2.35%, 205p) | 75 | 0 | **6,103** |

**Critical engineering implications for all Wave 2 solvers**:
1. **Never assume `2 * T <= L` or `(k * T) / k <= L`**: Over **9.15%** of scored non-tiny targets exceed `0.5 * L`, completely blocking final exact division by any $k \ge 2$ and blocking naive doubling on the top bit.
2. **Signed Horner / signed hub-rounding MUST guard overshoot**: Approximating $T = q \cdot d - r$ with $r > 0$ fails whenever $q \cdot d > L$. Always check `if q * d > L: use floor quotient q = T // d, r = T - q * d >= 0`.
3. **Small additive shifts `T + c` remain broadly viable**: Even on the tightest non-tiny scored target, `L - T >= 6,103`, so shifted-factorization $T = (T + c) - c$ with $|c| \le 512$ is safe on virtually every non-tiny target (still always guard `T + c <= L`!).

---

## 3. Clean-Room Detector Formulations & 1,000-Puzzle Generalization

### 3.1 Exact MDL-Scored Multi-Scale ACD (`shared_decoder.py`)
Naive relative-error divisor scoring (`|r| / d < eps`) fails catastrophically (43/45 false positives on `independent`) because small divisors fit random integers by chance. We replace it with exact **Minimum Description Length (MDL) bit gain**:

For candidate hub $d \ge 32$ and matched target subset $S = \{(i, q_i, r_i) : T_i = q_i d + r_i,\; q_i \ge 1\}$ of size $k = |S|$:
$$\text{MDL}(d) = \sum_{i \in S} \Big[ \log_2(T_i + 1) - \big(\log_2(q_i + 1) + \log_2(|r_i| + 1) + 3.5\big) \Big] - \log_2 d - \log_2 \binom{n}{k}$$

Only pairs with positive per-target saving enter $S$; a hub is accepted iff $\text{MDL}(d) \ge 12.0$ bits (and $k \ge 2$).

**5-source candidate harvester**:
1. Direct targets $d = T_i$ (catches exact/shifted multiples among targets),
2. Pairwise exact GCDs $\gcd(T_i, T_j) \ge 32$,
3. Pairwise continued-fraction convergents of $T_i / T_j$ (recovers $d \approx T_i / q_i$ when $T_i / T_j \approx q_i / q_j$),
4. Integer square roots $\lfloor \sqrt{T_i / k} \rfloor$ for $k \in \{1, 2, 3, 4, 6, 8, 9\}$ (directly harvests base atoms $a$ from $a^2$ targets),
5. Multi-scale LLL Simultaneous Diophantine Approximation (SDA-ACD) over sorted sliding target windows, followed by **hub splitting** (pairwise GCDs, small quotients $d / k$, and $\lfloor \sqrt{d} \rfloor$ of the top 40 hubs).

### 3.2 Exact GCD / Prime PNT Surprise & Smoothness (`mult_exact_bench.py`)
For each prime $p \ge 17$ dividing $k \ge 2$ targets (or composite exact pairwise GCD $g \ge 16$), we compute the exact binomial/PNT union-bound surprise in bits:
- Repeated prime $p \ge 17$ dividing $k$ targets: $\text{bits}(p, k) = k \log_2 p - \log_2 \binom{n}{k} - \log_2(\text{prime-count penalty})$.
- Trigger rule (zero FP on practice `independent`): `max_gcd_bits >= 8.5` OR `max_prime_bits >= 8.5` OR `smooth_excess >= 4.0`.

### 3.3 Practice (200) vs. Scored (1,000) Out-of-Sample Generalization

Scored family labels are predictions from `benchmarks/scored_metadata.json` (96.5% LOOCV accuracy); practice labels are ground truth. Identical thresholds (`MDL >= 12.0`, `exact_mult >= 8.5b / smooth >= 4.0`, `width = 1.0` partition) were run unchanged on all 1,000 scored puzzles (`180.1s` on 4 workers).

| Family | Practice Det (`MDL`) | Practice Det (`Combined`) | Practice Cov | Scored `N` (`nT`) | Scored Det (`MDL>=12`) | Scored Det (`ExMult`) | Scored Det (`Combined`) | Scored Cov | Scored Med SmoothEx | Scored `C_dom` Clean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `shared` | 50/51 (98.0%) | **51/51 (100%)** | 87.4% | 281 (7,585) | **271/281 (96.4%)** | 197/281 (70.1%) | **277/281 (98.6%)** | **89.0%** | `+1.91` | 67/281 |
| `multiplicative` | 20/40 (50.0%) | **32/40 (80.0%)** | 40.8% | 229 (6,058) | 118/229 (51.5%) | 157/229 (68.6%) | **175/229 (76.4%)** | 39.2% | **`+1.96`** | 200/229 |
| `mixed` | 34/48 (70.8%)* | **39/48 (81.3%)** | 51.5% | 232 (6,405) | 166/232 (71.6%) | 69/232 (29.7%) | **182/232 (78.4%)** | **48.8%** | `+1.03` | **219/232 (94.4%)** |
| `independent` | **0/45 (0.0%)** | **0/45 (0.0%)** | 0.0% | 242 (6,809) | **0/242 (0.0%)** | 1/242 (0.4%) | **1/242 (0.4%)** | 0.4% | **`-0.07`** | 241/242 |
| `tiny` | 0/16 (0.0%) | 0/16 (0.0%) | 0.0% | 16 (45) | 0/16 (0.0%) | 0/16 (0.0%) | 0/16 (0.0%) | 0.0% | `+0.00` | 16/16 |

*\*On practice `mixed`, full-set MDL without partitioning detects `34/48`; adding `S_out` partitioning lifts combined detection to `39/48` (`81.3%`) and scored `mixed` from `165/232` to `182/232` (`78.4%`).*  
*Note: The single trigger among 242 scored predicted-`independent` puzzles (`scored_0167`, `MDL = 0.0`, `exact_mult = True`) matches the theoretical tail expectation of an `8.5`-bit union bound ($242 \times 2^{-8.5} \approx 0.67$).*

---

## 4. Verified Clean-Room Prototype Ablation (`src/verifier.py`)

We built a 4-stage progressive clean-room prototype (`src/structure/proto_solver.py` and `src/structure/proto_solver_v2.py`) strictly verified with `src/verifier.py` (checking exact integer arithmetic, register bounds `0..47`, `<= value_limit`, exact division, strict subtraction, `<= 4,096` ops, `<= 131,072` bytes):

- **`Binary`**: Standard binary double-and-add baseline per target.
- **`BankOnly`**: 18-slot pinned small-constant bank (built once in 16–18 ops, covering key small integers & powers of 2/3/5/7/base-64) + ceiling-safe signed base-64 Horner expansion.
- **`StructV1`**: Adds partitioned MDL-ACD hub selection (on full $T$ + $S_{\text{out}}$), binary-prefix harvesting, affine target-to-target chains ($T_j = q T_i \pm r$), and shallow small-prime factor peeling.
- **`StructV2`**: Adds shifted recursive chunked factorization (`factor_into_chunks` over $T \pm c$ for bank-live offsets $c$, grouping prime powers into bank-sized / live-value chunks) + hub-quotient chunk factoring.

### 4.1 All 200 Practice Puzzles (`practice_puzzles.csv`, 5,294 targets — 200/200 VALID, `max_peak <= 46`)

| Family | Targets | `Binary` (ops/T) | `BankOnly` (ops/T) | `StructV1` (ops/T) | **`StructV2` (ops/T)** | `V2` vs `Binary` | `V2` vs `BankOnly` | `V2` MaxPeak |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `shared` | 1,428 | 52.86 | 13.64 | 9.33 | **7.77** | `-85.3%` (`6.8x`) | **`-43.0%`** | 44 |
| `multiplicative` | 1,161 | 33.71 | 8.55 | 6.77 | **6.28** | `-81.4%` (`5.4x`) | **`-26.6%`** | 42 |
| `mixed` | 1,356 | 63.67 | 16.62 | 14.22 | **12.16** | `-80.9%` (`5.2x`) | **`-26.8%`** | 46 |
| `independent` | 1,307 | 73.92 | 19.37 | 17.75 | **16.02** | `-78.3%` (`4.6x`) | **`-17.3%`** | 44 |
| `tiny` | 42 | 1.55 | 1.55 | 1.55 | **1.55** | `0.0%` (`1.0x`) | `0.0%` | 4 |
| **ALL 200** | **5,294** | **56.22** (`297,646`) | **14.61** (`77,326`) | **12.04** (`63,732`) | **10.55** (`55,877`) | **`-81.2%` (`5.33x`)** | **`-27.7%`** | **`<= 46`** |

*Spotlight verified `StructV2` practice scores*: `practice_0006` (`shared`, med): `4.22` ops/T (`38` ops); `practice_0004` (`shared`, hard, 29T): `5.52` ops/T (`160` ops); `practice_0007` (`mult`, hard, 29T): `4.72` ops/T (`137` ops); `practice_0014` (`mult`, hard, 32T): `5.62` ops/T (`180` ops); `practice_0010` (`mult`, hard, 32T): `5.75` ops/T (`184` ops).

### 4.2 Out-of-Sample `dev40` Benchmark (40/40 VALID, `max_peak = 44 <= 48`, `20.7s`)

| Slice | Puzzles | Targets | `sample_submission` (`REF-0-dev`) | **`StructV2` Verified** | Improvement |
|---|---:|---:|---:|---:|---:|
| **`dev40_scored` (all)** | **32** | **802** | `46,498` (`57.98` ops/T) | **`8,607` (`10.73` ops/T)** | **`-81.5%` (`5.40x`)** |
| — `shared` | 8 | 199 | `11,488` (`57.73` ops/T) | **`1,669` (`8.39` ops/T)** | `-85.5%` (`6.88x`) |
| — `multiplicative` | 8 | 199 | `7,313` (`36.75` ops/T) | **`1,347` (`6.77` ops/T)** | `-81.6%` (`5.43x`) |
| — `mixed` | 8 | 201 | `12,868` (`64.02` ops/T) | **`2,410` (`11.99` ops/T)** | `-81.3%` (`5.34x`) |
| — `independent` | 8 | 203 | `14,829` (`73.05` ops/T) | **`3,181` (`15.67` ops/T)** | `-78.6%` (`4.66x`) |
| `dev40_all` (scored + practice) | 40 | 970 | — | **`10,467` (`10.79` ops/T)** | — |

---

## 5. Concrete Wave 2 Solver Recommendations (Closing the Gap from `10.55` to `~4.5` ops/T)

Reference benchmark targets: `sample_submission` = `55.40` ops/T (`1,490,379` ops); our unoptimized Python `StructV2` = `~10.7` ops/T; `#1 LB` = `4.557` ops/T (`122,596` ops). Every family has a clear, quantifiable Wave 2 path:

### 5.1 Unified Integration with `TASK-2` C++20 Register Scheduler (`cpp/scheduler/reg_sched.hpp`)
- **Decouple value-DAG synthesis from register allocation**: `StructV2` currently burns ops maintaining a rigid static 18-slot constant bank and capping hub lifetimes manually. In Wave 2, solvers should emit a **candidate value set $V$ / multi-recipe `ValueGraph`** and hand it directly to `reg_sched::schedule_value_set` (or `try_schedule_48` inside LNS/SA inner loops at `~0.4 ms/call`), which automatically:
  1. Discovers **all hidden cross-recipes** $(a, b, \text{op}) \to v$ across the entire puzzle's intermediates,
  2. Prunes dead bank/prefix nodes,
  3. Compacts peak live registers to `<= 48` (with `src/scheduler_cpsat.py` available for exact minimum-register polish on hard instances).
- **Immediate free win**: Passing even a rough structural DAG's value set through `discover_recipes_inplace` recovers accidental collisions between targets, hubs, and prefixes at zero synthesis cost.

### 5.2 Family-Specific Wave 2 Synthesis Blueprints

1. **`independent` (`16.0` $\to$ target `~5.0–6.0` ops/T) & `mixed` $C_{\text{dom}}$ half (highest total leverage: ~36% of scored targets)**:
   - **Why `StructV2` is at `16.0` ops/T**: Base-64 Horner uses `~8–9` Horner steps (`16–18` ops) per 50-bit target because `B = 64` only buys 6 bits/step!
   - **Fix 1 — High-Radix Shared Base $B \in [2^{12}, 2^{17}]$ (3–4 limbs per 50-bit target)**: With a shared base $B \approx 2^{16}$ (built once in ~5 ops), any 50-bit target needs only **3 limbs**: $T_i = (d_{i,2} B + d_{i,1}) B + d_{i,0}$ (4 ops once limbs exist). Even better, optimize $B$ jointly across all 30 targets (e.g., LLL / beam search over $B$) or use **shared 2-factor decomposition** $T_i = A_i \cdot M + R_i$ where $A_i, R_i$ are generated by a **joint multi-target addition-subtraction chain (Olivos / Bos-Coster / Triwalk / LNS DAG search)** over the 30–90 limb values simultaneously!
   - **Fix 2 — Shifted Factorization into Shared Medium Pool**: Rather than factoring $T_i \pm c$ into tiny $\le 64$ bank chunks, factor $T_i \pm c$ into **2–3 balanced factors of 14–22 bits** and run **joint multi-target addition-chain / LNS optimization** across the resulting pool of ~60–80 factors (plus direct targets) so intermediates are aggressively reused across all 30 targets.
   - **Fix 3 — Start-Value Exploitation**: Competition puzzles give 1–4 non-trivial `starting_values` (often 10–12 bits, e.g., 600–1600). Always seed the joint pool and base-$B$ search with `starting_values` and their 1-op products/squares (`s_i * s_j` immediately yields a ~20-bit base $B$ in **1 op**!!).

2. **`shared` (`7.77` $\to$ target `~3.0–4.0` ops/T)**:
   - **Explicit Degree-2 Atom & Chain-Prefix Synthesis**: Run `discover_mdl_hubs` + `extract_shared_atoms` first to extract $\{a, b, (c)\}$ and monomials $\{a^2, ab, ac, b^2, bc, c^2\}$.
   - **Harvest Chain Prefixes Explicitly**: When constructing $a, b, c$ (via binary/NAF/addition-chain), explicitly expose **all shifted prefixes** $\lfloor a / 2^s \rfloor, \lfloor b / 2^s \rfloor, \lfloor c / 2^s \rfloor$ and their $\pm 1$ neighbors as zero/1-op multiplier candidates for every target $T_i = k_i M_j + r_i$. (On `practice_0019`, where `StructV2` scored `10.00` ops/T due to unharvested `c >> s ± 1` prefixes, exact prefix reuse reduces the entire 32-target puzzle toward `~3.5–4.0` ops/T.)
   - **Hub-Chain Compression**: Follow atom/monomial emission with affine-chain LNS (`T_j = q T_i ± r` and `T_j = T_i ± d`) and `reg_sched` cross-recipe compaction.

3. **`multiplicative` (`6.28` $\to$ target `~3.0–4.0` ops/T)**:
   - **Exact Sub-Product Hypergraph / Steiner Tree**: Factor every target $T_i$ (and small shifts $T_i \pm c$ for $|c| \le 128$ when $T_i$ is not smooth) into prime powers. Build the bipartite factor-target hypergraph and solve a **greedy / CP-SAT / LNS frequent-subproduct factoring DAG** (recursively extracting the pair of factors $(u, v)$ appearing in the most targets/shifts to form a single node $u \cdot v$, plus prime-power chains $p \to p^2 \to p^4 \dots$).
   - Combine with M1 MDL-ACD hubs (`discover_mdl_hubs`) for large non-smooth shifted-product hubs, and feed the merged value set into `reg_sched::schedule_value_set`.

4. **`mixed` (`12.16` $\to$ target `~4.5–5.5` ops/T)**:
   - **Always run `find_dominant_decade_window(T, width=1.0)` first** to split $T = C_{\text{dom}} \sqcup S_{\text{out}}$.
   - Decode $S_{\text{out}}$ with the `shared` + `multiplicative` pipelines (recovering hubs/atoms/sub-products cleanly without $C_{\text{dom}}$ dilution), pull any $C_{\text{dom}}$ targets accidentally explained by $S_{\text{out}}$ hubs into the structured set, and synthesize the remaining $C_{\text{dom}}$ with the joint high-radix / LNS `independent` solver — **sharing the same live constant/base/prefix pool** across both halves before final `reg_sched` compaction.

5. **Universal High-Ceiling Guard**:
   - Enforce `result <= value_limit` in every candidate generator (especially signed quotient rounding $q d - r$, shifted factoring $T + c$, and final division $(k T) / k$ on the `9.15%` of targets with $T > 0.5 L$).

---

## 6. Reproducibility Commands

All analysis and prototype verification scripts run clean-room inside `.venv/bin/python`:
```bash
# 1. Exact MDL-ACD + degree-2 atom benchmark on all 200 practice puzzles
.venv/bin/python src/structure/shared_decoder.py

# 2. Exact GCD / prime surprise + smoothness benchmark on all 200 practice puzzles
.venv/bin/python src/structure/mult_exact_bench.py

# 3. Mixed partitioner + ceiling analysis on practice & scored
.venv/bin/python src/structure/mixed_and_ceiling.py

# 4. Verified 4-way prototype ablation (Binary / BankOnly / StructV1 / StructV2) on all 200 practice puzzles
.venv/bin/python src/structure/proto_solver.py
.venv/bin/python src/structure/proto_solver_v2.py

# 5. Out-of-sample 1,000-puzzle scored generalization + verified dev40 benchmark (4 workers)
.venv/bin/python src/structure/scored_generalization.py
```
