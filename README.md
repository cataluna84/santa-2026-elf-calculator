# Santa 2026: The Elf Calculator — Clean-Room Multi-Engine C++20 & CUDA Solver Suite

A 100% clean-room, from-scratch research and high-performance optimization stack for **Kaggle's Santa 2026 — The Elf Calculator**: synthesizing minimum-length straight-line arithmetic programs over `+`, `-`, `*`, `/` on a 48-register machine across 1,000 scored puzzles (`26,902` target integers up to $10^{18}$).

Built with **C++20**, **CUDA (`sm_75`)**, **Python (OR-Tools CP-SAT, NumPy, SciPy, Weights & Biases)**, and orchestrated autonomously using **Factory Droid** multi-agent workflows across a local workstation (AMD FX-8350 + NVIDIA RTX 2070) and distributed Kaggle Cloud CPU/GPU fleets.

> **Competition Compliance Note:** In accordance with Kaggle competition rules, competition datasets (`data/`), private solution stores (`store/`), live submission files (`submissions/`), and credentials (`.env`) are strictly excluded via `.gitignore`. This repository contains the complete clean-room solver source code, verifiers, unit tests, distributed batch orchestration tooling, and full engineering reports.

---

## Headline Results (1,000/1,000 Strictly Verified, 0 Errors)

| Milestone | Scored 1,000 Ops | Ops / Target | Ratio vs Sample | `dev40_scored` (32p) | Key Engine / Breakthrough |
|---|---:|---:|---:|---:|---|
| Official Sample Baseline #0 | 1,490,379 | 55.400 | 1.0000× | 46,498 | Binary doubling baseline |
| Clean-Room Baseline #1 | 177,089 | 6.583 | 0.1188× | 5,598 | `Constructor v1` + `RegSched` |
| Wave 3 (`Triwalk v1` + `Struct v2`) | 156,957 | 5.834 | 0.1053× | 4,812 | Live Kaggle LB verified submission |
| Wave 4 (CPU Family Pipelines) | 152,724 | 5.677 | 0.1025× | 4,672 | `Triwalk v2` + `BigBank-D2` |
| Wave 5 (Algorithmic Engines) | 151,928 | 5.647 | 0.1019× | 4,630 | `BigBank v2` + `D3-MITM` + `StructSolver v3` |
| Wave 6 (`Triwalk v3` + `CUDA D2 v5`) | 150,988 | 5.613 | 0.1013× | 4,567 | Move 5–7 DAG rewrites + RTX 2070 GPU `D2` oracle |
| Wave 7 (Kaggle Fleet + `CUDA v6` + `Triwalk v4`) | 149,210 | 5.546 | 0.1001× | 4,523 | 10-worker Kaggle CPU sweep (`-1,750`), Belady remat GPU rescue, Move 8–9 + ILS |
| Waves 8–10 (`Triwalk v5` + `GPU-Synth v1` + `CP-SAT`) | 143,049 | 5.317 | 0.0960× | — | Memetic crossover, Peak-48 decompression, CUDA `GPU-Synth` (`<=55b`), offline OR-Tools |
| Waves 11–13 (`GPU-Synth v2 60b` + `Rolling-Synth v3` + `Triwalk v6`) | 141,880 | 5.274 | 0.0952× | — | 60-bit scale-matched bilinear GPU oracle, 42–44-reg rolling pool, `Triwalk v6` (`shared+mult` `-403`) |
| Waves 14–15 (`Rolling-Synth v3.1` + `CF-PairHub` + `TW6 IndMix397`) | 141,439 | 5.258 | 0.0949× | — | Live Kaggle LB verified `141,576` (`-15,381` vs prev), `shard-00` `-293`, `IndMix397` `-134` |
| Waves 16–17 (`Triwalk v7/v8` Exact-`D2` + `Rolling-Synth v3.1 s1`) | 140,998 | 5.241 | 0.0946× | — | Implicit zero-RAM `~103M` `D2(V_rem)` oracle (`Move 17/17B-rev/18`), `shard-01` `-235`, `TW7 474p` `-123` |
| Waves 19–21 (`Bilinear-MITM v4/v5` + `Triwalk v9` + `MinPeakSched`) | 138,983 | 5.166 | 0.0933× | — | 8 GiB `D2/D3` blocked Bloom GPU `BM v4/v5-Lean`, `Triwalk v9` soft-cap rescue, `pk48` 53→11 (`138,983` live ref `60202815`) |
| Wave 22 (`StructInv` Exact Generator-Inversion + Cold-Basin Harvest) | 138,675 | 5.155 | 0.0930× | — | Zero-GPU disjoint structural basins + `Triwalk v9` (`-308` ops across 105 puzzles; live Kaggle LB ref `60216021`) |
| Wave 23 (`Beam-MITM GPU` Multi-Step Backward Peel + Full-`D2` Stream) | 138,669 | 5.155 | 0.0930× | — | Zero-truncation `D2` Bloom, 6-op backward peel beam, 100% `D2` streaming & 2-target `pair_ripout` (`-6` ops on 60b pilot) |
| Waves 24–28 (`StampPool-GPU`, `Struct-Decompose-v2`, `Hcub-SLP`, `Lab Constructive/Algebraic`, `TrunkSA v2/v3`) | 138,648 | 5.154 | 0.0930× | — | Disjoint cold `Chokudai Beam + TrunkSA` breakthrough on `<=25b` (`-12` ops), `Hcub-SLP` (`-5`, `pk48` 14→13), verified live on Kaggle LB ref `60276428` |
| Later clean-room waves (start of the next stage) | 135,665 | 5.043 | 0.0910× | — | Local verifier only |
| `Relwalk` + `Pebble-Sched` + `Early-Hub LNS` | 134,492 | 4.999 | 0.0902× | — | Always-valid local search (`-1,006`) and scheduling with recomputation (`-153`); local verifier only ([report](docs/reports/cleanroom_relwalk_pebble_134492.md)) |
| `RegBeam v6.4` Wide Rescue + `SOS-Drag` + `Cleanroom-GCG` + `Helper-Slide` | **134,223** | **4.989** | **0.0901×** | — | Wide-schedule rescue (`-244`), exact sliding-window SOS-DP + Rawat rotation / Briggs remat (`-4`), value-set annealer with union-cooling & CF injection (`-20`), helper substitution + target-write slide (`-1`); verified live on Kaggle LB ref `60812082` |

**Total Reduction:** **`-1,356,156` ops (`-91.0%`)** vs official sample baseline and **`-42,866` ops (`-24.2%`)** vs Clean-Room Baseline #1. The `134,223` clean-room set passed `src/verifier.py` locally (`1,000/1,000` valid, `26,902` targets, `0` errors, `pk48 = 83`) and is verified live on the Kaggle leaderboard (ref `60812082`, improving on the earlier `138,648` clean-room submission ref `60276428`). A separate submission from a public notebook scored `123,525` on Kaggle. It is not part of the clean-room results.

### Per-Family Breakdown at Clean-Room Head (`134,223` ops)

| Puzzle Family | Puzzles | Targets | Total Ops | Ops / Target | Peak-48 Count | Latest Improving Solvers |
|---|---:|---:|---:|---:|---:|---|
| `tiny` | 16 | 45 | 57 | 1.267 | 0 | Exact BFS / `Constructor` |
| `multiplicative` | 229 | 6,058 | 20,216 | 3.337 | 0 | `Relwalk`, `Cleanroom-GCG` |
| `shared` | 281 | 7,585 | 27,444 | 3.618 | 0 | `Relwalk`, `Cleanroom-GCG` |
| `mixed` | 232 | 6,405 | 38,377 | 5.992 | 12 | `RegBeam v6.4`, `Pebble-Sched` |
| `independent` | 242 | 6,809 | 48,129 | 7.068 | 71 | `RegBeam v6.4`, `Pebble-Sched`, `SOS-Drag`, `Cleanroom-GCG`, `Helper-Slide` |
| **Total (`scored`)** | **1,000** | **26,902** | **134,223** | **4.989** | **83** | **All 1,000/1,000 strictly valid (`max_len=301/4096`)** |

---

## System Architecture

```mermaid
flowchart LR
    P[Puzzles CSV] --> A[Taxonomy & Algebraic Analyzer]
    A -->|shared / mult / mixed| S[StructSolver v3\nC++20]
    A -->|independent / mixed| B[BigBank v2 & D3-MITM\nC++20]
    S --> R[RegSched 48-Reg\n& Belady Remat]
    B --> R
    R --> T[Triwalk v4 DAG Optimizer\nC++20 / OpenMP]
    T <--> G[CUDA D2 v6 GPU Engine\nRTX 2070 / 2x T4]
    T --> K[Kaggle Distributed Fleet\nkaggle_ops/]
    K --> V[Strict Verifier & Monotone Store\nsrc/store.py + src/eval_bench.py]
    G --> V
    V --> W[Weights & Biases Telemetry\nsrc/wandb_logger.py]
```

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the complete technical deep dive into every subsystem.

---

## Solver Engines & Components

| Component | Path | Language / Tech | Core Algorithms & Verified Scale |
|---|---|---|---|
| **Exact Verifier & Store** | `src/verifier.py`, `cpp/include/verifier.hpp`, `src/store.py`, `src/eval_bench.py` | Python + C++20 | Zero-tolerance 48-reg / $10^{18}$ / exact-div / $a>b$ verifier, monotone best-of store with atomic backups, W&B auto-logging |
| **48-Register Scheduler** | `cpp/scheduler/`, `src/scheduler_cpsat.py` | C++20 + OR-Tools | Exact liveness analysis, multi-order minimum-peak-register scheduling, CP-SAT scheduling |
| **Algebraic Structure Solver v3** | `cpp/struct_solver/` | C++20 | Continued-fraction latent rational hub recovery ($p/q$, $q \le 128$), 6-atom bilinear factor recovery, Steiner multiplicative DAGs, LNS pooling ([report](docs/reports/struct_v3_report.md)) |
| **BigBank v2** | `cpp/bigbank/` | C++20 | Scale-stratified shared bank optimization, Depth-2 quotient/remainder & shifted-factor indexing (`47/47` unit tests, [report](docs/reports/bigbank_v2_report.md)) |
| **D3-MITM** | `cpp/d3mitm/` | C++20 | Exact Depth-3 Meet-in-the-Middle tables + staged shifted Pollard-Rho factoring (`6,291/6,291` test checks, [report](docs/reports/d3mitm_v1_report.md)) |
| **Triwalk v4** | `cpp/triwalk/` | C++20 / OpenMP | 9-move DAG local search: full-DAG shifted Pollard-Rho factor collapse (Move 5), peak-shedding (Move 6), `K=2..4` multi-target R&R (Moves 7 & 9), Birthday-Paradox Cross-Cone Intermediate Braiding (Move 8), diversity-gated neutral walk + bounded ILS (`132/132` unit tests, `-67%` `peak_live==48`, [report](docs/reports/triwalk_v4_report.md)) |
| **CUDA D2 GPU Engine v6** | `cuda/d2_engine/` | CUDA C++ (`sm_75`) | 20M+ VRAM `D2` pair Bloom/hash oracle (`233M–404M` ops/s on RTX 2070, 92% GPU util, 3.1 GiB VRAM), exact SSA splice, liveness-windowed `K` pools, async CPU factoring / GPU `D2` overlap, bounded Belady rematerialization rescue, `--gpus 2` multi-GPU support (`13,916/13,916` unit tests, [report](docs/reports/cuda_v6_report.md)) |
| **CP-SAT Recombiner** | `src/cpsat_recomb.py` | Python / OR-Tools | Multi-solution sub-DAG recombination with W&B logging |
| **Kaggle Cloud Fleet** | `kaggle_ops/` | Python + Kaggle API | Clean-room private dataset packaging (strictly blocking data/secrets), stratified sharding, concurrency-capped multi-worker CPU & GPU orchestration (`10/10` workers zero-failure 60s sweep saved `-1,750` ops in 56.5 min wall, [setup guide](docs/setup/kaggle_compute.md)) |
| **GPU-Synth v1 & v2 (60b)** | `cuda/gpu_synth/`, `cuda/gpu_synth_v2/` | CUDA C++20 (`sm_75`) | Multi-tier evolutionary bank synthesis + 60-bit scale-matched bilinear quotient-residue GPU oracle (`T = q*x ± r`), 4 GiB blocked Bloom filter, watchdog-safe chunking |
| **Rolling-Synth v3 & v4 Hyper-MITM** | `cuda/rolling_synth/`, `cuda/rolling_synth_v4/` | CUDA C++20 (`sm_75`) | 42–44-register rolling live-pool GPU synthesizer (`peak_live <= 47`); v4 adds 6 GiB Bloom, full streaming 7-op `D3 ± D3` / `D3 * D3`, 4M-entry `D3` buffer + streaming 8-op `D4 ± D3`, and warm-prefix checkpoint resynthesis |
| **Triwalk v5 / v6 / v7 / v8** | `cpp/triwalk/`, `cpp/triwalk_v6/`, `cpp/triwalk_v7/`, `cpp/triwalk_v8/` | C++20 / pthreads | Memetic crossover (Move 11), Peak-48 decompression (Move 12), `Off1×Off1` 3-op MITM / internal LLL / mid-tree R&R (v6), **Implicit Zero-RAM Exact-`D2(V_rem)` Bilinear Oracle** (`Move 17/17B-rev/17D` over `~103M` values in `~1.5 µs`) + 2-target CF shared-hub rebuild (`Move 18`), `222/222` ASan+UBSan passing |
| **Bilinear-MITM v4 & v5-Lean** | `cuda/bilinear_mitm_v4/`, `cuda/bilinear_mitm_v5/` | CUDA C++20 (`sm_75`) | 8 GiB 128-bit blocked `D2`/`D3` Bloom GPU bilinear & Dense-K5 / Exact-Div K5 Dual oracle with async Pollard-Rho, soft-reg-cap, and multi-target backward hub collision |
| **Beam-MITM GPU** | `cuda/beam_mitm_gpu/` | CUDA C++20 (`sm_75`) | Zero-truncation 8 GiB `D2`/`D3` Bloom, GPU-parallel 6-op multi-step backward Horner peel beam (`W=65k`), 100% full-`D2` streaming (`D2±D2`, `D2*K±D2`), 2-target `pair_ripout`, and clean-slate Cold growing-DAG probe |
| **D3-Hub & Cone-Hub LNS** | `cuda/d3hub_gpu/`, `cuda/cone_hub_lns/` | CUDA C++17 (`sm_75`) / Python | Removes groups of targets and rebuilds them around shared values, using an exact table of everything two steps away (`-11` ops, [report](docs/reports/turing_gpu_d3hub_smgcga_report.md)) |
| **SM-GCGA & BasisBeam (negative results)** | `cuda/sm_gcga_gpu/`, `cuda/gpu_basisbeam/` | CUDA C++17 (`sm_75`) / Python | Whole-program annealing (0 of 64 puzzles improved) and shared-basis growth (0 of 12). SM-GCGA is original code but [not isolated clean-room work](docs/reports/turing_gpu_d3hub_smgcga_report.md#sm_gcga_gpu-annealing-on-the-value-set) |
| **Candidate Check** | `src/gate_eval.py` | Python | Rejects invalid programs, regressions, changes that save nothing, and missing or false lineage records |
| **StructInv (Exact Generator-Inversion)** | `cpp/struct_inv/` | C++20 / OpenMP | First-principles latent atom + binary/NAF-prefix chain + target-Steiner compiler (`shared`), smooth-factor vector-chain + exact-div (`mult`), and bounded-slack `Warm-Hub-Inject` (`-308` ops at `0.0h` GPU) |
| **Triwalk v9 / v10 & MinPeakSched** | `cpp/triwalk_v9/`, `cpp/triwalk_v10/`, `cpp/min_peak_sched/` | C++20 / OpenMP | Soft-cap register rescue (`Triwalk v9`), pair collapse (`v10`), and standalone multi-heuristic minimum-peak register scheduler (`MinPeakSched`, cutting `pk48` from `53 -> 11`) |
| **Relwalk** | `cpp/relwalk/` | C++20 / OpenMP | Local search over the set of computed values that keeps a valid program at every step, with grow-and-shrink heat cycles (`-1,006` ops, [report](docs/reports/cleanroom_relwalk_pebble_134492.md)) |
| **Pebble-Sched** | `cpp/pebble_sched/` | C++20 / OpenMP | 48-register scheduler annealing instruction order, recipes, chain regrouping, and recomputation together with optional `PEBBLE_MODE` (`reorder`/`recompute`/`regroup`) and speculative liveness boundary self-test ([report](docs/reports/cleanroom_relwalk_pebble_134492.md#pebble_sched-scheduling-with-recomputation)) |
| **RegBeam v6.4 GPU** | `cuda/regbeam_v6_4_gpu/` | CUDA C++20 (`sm_75`) | Register-aware GPU beam search with optional wide-schedule capture (`WIDE_PATH`/`HEAD_LENGTH`) for downstream 48-register compaction rescue |
| **SOS-Drag Scheduler** | `cpp/scheduler/sos_drag_sched.hpp`, `cpp/scheduler/sos_drag_cli.cpp` | C++20 / pthreads | Three-stage 48-register scheduler: Stage A subcone-dragging SA, Stage B peak-first exact $O(w \cdot 2^w)$ sliding-window SOS-DP ($w \le 15$), and Stage C Rawat associative tree rotation + Briggs 1-op rematerialization (`7/7` unit & adversarial tests) |
| **Cleanroom-GCG** | `cpp/cleanroom_gcg/` | C++20 / OpenMP | Clean-room grand-canonical value-set annealer with continued-fraction latent-base injection, quotient-remainder MFFC collapse, and 2-lineage union-cooling recombination (`5/5` built-in self-tests) |
| **Helper-Slide Scheduler** | `cuda/slide_sched/` | CUDA C++17 (`sm_75`) / Python | Duplicate-value deletion, exhaustive single-helper arithmetic substitution, and GPU/CPU exact single-instruction slide pressure evaluation across residual peak bottlenecks |
| **Early-Hub Tail LNS** | `cpp/early_hub_tail_lns/` | C++20 | Rebuilds a connected cluster of targets around retained hubs (`-3` ops) |
| **Wave 19–22 Diagnostic & Research Prototypes** | `cpp/struct_solver_v6/`, `cpp/cf_pairhub/`, `cpp/horner_mitm/`, `cpp/dag_sa_lns/`, `cpp/d3_rolling_synth/`, `cpp/d3_warm_collapse/`, `cpp/joint_beam_synth/`, `cpp/struct_lns_v2/`, `cuda/cosynth_gpu/` | C++20 / CUDA | Matched causal ablation prototypes (Non-Monotone Whole-DAG SA + Cone LNS, `D3` Rolling/Warm Collapse, Joint Beam, `Struct-LNS v2`, `CoSynth-GPU`) — all ASan+UBSan / GPU unit-tested |
| **W&B Telemetry** | `src/wandb_logger.py` | Python / W&B | Automatic `.env` loading, zero secret leakage, auto-disabled during unit tests, wired across eval/store/CP-SAT (`15/15` Python tests passing) |

---

## Quickstart: Build & Verify All Engines

### Prerequisites
- Linux with `g++ >= 12` (`-std=c++20`), `make`
- Optional GPU support: NVIDIA CUDA Toolkit (`nvcc`, tested on CUDA 13.5 + RTX 2070 `sm_75`)
- Python 3.11+ (`python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt`)

### 1. Build & Run All C++20 Unit Test Suites
```bash
make -C cpp/scheduler test
make -C cpp/struct_solver test
make -C cpp/bigbank test
make -C cpp/d3mitm test
make -C cpp/triwalk clean all test
make -C cpp/relwalk all test
make -C cpp/cleanroom_gcg all test
```

### 2. Build & Run the CUDA D2 v6 GPU Test Suite (`13,916` Checks)
```bash
make -C cuda/d2_engine clean all test
```

### 3. Run Python Verification, Store, Kaggle Ops & W&B Unit Tests
```bash
python -m unittest discover -s tests -v
python kaggle_ops/test_kaggle_ops.py
```

### 4. Evaluate a Candidate Submission Locally (Requires Kaggle `data/puzzles.csv`)
Download the competition data into `data/` via `kaggle competitions download -c santa-2026 -p data`, then run:
```bash
python -m src.eval_bench --candidate path/to/candidate.csv --suite dev40_scored
python -m src.eval_bench --candidate path/to/candidate.csv --suite scored
```

To enable Weights & Biases logging, copy `.env.example` to `.env` and populate `WANDB_API_KEY`, `WANDB_PROJECT`, and `WANDB_ENTITY`.

---

## Documentation & Engineering Reports

Every algorithmic iteration in this project was validated with paired head-to-head benchmarks, strict zero-error verification, and written engineering reports:

- **System & Methodology**
  - [Architecture & Solver Pipeline](docs/ARCHITECTURE.md)
  - [Benchmark Specification & `dev40` Suite](docs/benchmark_spec.md)
  - [Full Experiment Log](docs/experiment_log.md)
  - [48-Register Scheduler API & Benchmarks](docs/scheduler_api_and_benchmarks.md)
  - [Puzzle Taxonomy & Algebraic Structure Findings](docs/research/structure_findings.md)
  - [Kaggle Cloud Distributed Compute Runbook](docs/setup/kaggle_compute.md)
- **Solver Reports (Chronological Progression)**
  - [Constructor v1](docs/reports/constructor_v1_report.md)
  - [StructSolver v2](docs/reports/struct_v2_report.md) · [StructSolver v3](docs/reports/struct_v3_report.md)
  - [BigBank v1](docs/reports/bigbank_v1_report.md) · [BigBank v2](docs/reports/bigbank_v2_report.md)
  - [D3-MITM v1](docs/reports/d3mitm_v1_report.md)
  - [Turing GPU searches: D3-Hub, Cone-Hub, SM-GCGA and BasisBeam](docs/reports/turing_gpu_d3hub_smgcga_report.md)
  - [Triwalk v2](docs/reports/triwalk_v2_report.md) · [Triwalk v3](docs/reports/triwalk_v3_report.md) · [Triwalk v4](docs/reports/triwalk_v4_report.md)
  - [CUDA D2 Engine (v1–v4)](docs/reports/cuda_d2_engine_report.md) · [CUDA D2 v5](docs/reports/cuda_v5_report.md) · [CUDA D2 v6](docs/reports/cuda_v6_report.md)
  - [Relwalk, Pebble-Sched and Early-Hub LNS (134,492 ops)](docs/reports/cleanroom_relwalk_pebble_134492.md)

---

## Engineering Methodology (Factory Multi-Agent Orchestration)

This repository was engineered through an autonomous research-and-implementation loop powered by **Factory Droid**:
1. **Strict Clean-Room Discipline:** Every solver, number-theoretic primitive, GPU kernel, and verifier was written from scratch; external leaderboard scores were tracked solely as benchmark targets. One exception to isolation is `cuda/sm_gcga_gpu/`: its code is original, but a third-party scheduler was open while it was written.
2. **Paired Ablation Discipline:** Every new engine (`StructSolver v3`, `BigBank v2`, `D3-MITM`, `Triwalk v3/v4`, `CUDA D2 v5/v6`) was evaluated head-to-head against a bit-identical warm-start control on the stratified `dev40_scored` benchmark before scaling to the 1,000-puzzle fleet.
3. **Hardware-Aware Concurrency:** Local CPU solver builds/sweeps, local RTX 2070 CUDA kernel development, and remote private Kaggle 10-worker CPU/GPU batches were scheduled concurrently with zero resource contention and monotone verification gates.
4. **Zero-Regression Store:** All candidate outputs pass an independent strict Python verifier before monotone ingestion into the best-of store, automatically logging score deltas, family breakdowns, and peak-register histograms to Weights & Biases.

---

## License

MIT License — see [LICENSE](LICENSE).
