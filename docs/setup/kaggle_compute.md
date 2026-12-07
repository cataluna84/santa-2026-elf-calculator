# Kaggle Private Batch Compute Pipeline (CPU & GPU)

**Status:** Verified end-to-end (2026-12-06)
**Owner:** Kaggle Batch Compute Infrastructure (`TASK-4`)
**Workspace tooling:** `kaggle_ops/`

---

## 1. Account, CLI & Security Policy

- **Kaggle username:** `cataluna84`
- **Competition slug:** `santa-2026` (entered; input files verified byte-identical to local `data/`)
- **CLI binary:** `.venv/bin/kaggle` (Kaggle CLI `2.2.5`, Python `kaggle` + `kagglesdk`)
- **Authentication:** Managed automatically by the `kaggle` CLI via `~/.kaggle/access_token`. **NEVER** read, print, log, or embed credentials into any script, notebook, dataset, git commit, or shared doc.
- **Privacy invariant (HARD ENFORCED):**
  - Every kernel pushed MUST set `"is_private": true` (boolean) and is server-verified via `ApiGetKernelRequest` after push.
  - Every dataset created/versioned MUST be private (`public=False`; never pass `-u/--public`) and is server-verified via `ApiGetDatasetRequest`.
  - `enable_internet` defaults to `false`.
  - Clean-room dataset packager (`kaggle_ops/package_dataset.py`) strictly blocks `data/`, `puzzles.csv`, `practice_puzzles.csv`, `sample_submission.csv`, `*.zip`, `*access_token*`, `*kaggle.json*`, `.env`, `.venv/`, `.git/`, `runs/`, `submissions/`, `store/backups/`, and compiled object files (`*.o`, `*.so`, `*.out`).

---

## 2. Verified Kaggle Hardware & Toolchain Specs

All values below were measured directly on private Kaggle sessions (`cataluna84/santa-2026-smoke-cpu` and `cataluna84/santa-2026-smoke-gpu`) and pulled locally to `kaggle_ops/outputs/smoke_cpu/smoke_cpu.json` and `kaggle_ops/outputs/smoke_gpu/smoke_gpu.json`.

### 2.1 CPU Worker Instance (`enable_gpu: false`)

| Property | Verified Value |
|---|---|
| **CPU Model** | `Intel(R) Xeon(R) CPU @ 2.20GHz` |
| **Cores / Threads** | **4 logical cores** (2 physical cores x 2 threads/core), 55 MiB L3 cache |
| **ISA Flags** | `AVX`, `AVX2`, `BMI2`, `POPCNT`, `FMA`, `SSE4.2` (no `AVX-512`) |
| **RAM** | **30.0 GiB** cgroup limit (31.35 GiB host, 30.45 GiB available, 0 swap) |
| **Disk** | `/kaggle/working`: **19.50 GiB free**; `/tmp`: **2.51 TiB free** |
| **OS / Python** | Linux `6.18.55+` (Ubuntu 24.04 container), Python `3.13.18` |
| **C/C++ Toolchain** | **`g++ 13.3.0`** (`Ubuntu 13.3.0-6ubuntu2~24.04.1`), `gcc 13.3.0`, `cmake 3.31.10`, `make 4.3` (no `clang++`) |
| **Python Packages** | `numpy 2.1.3`, `scipy 1.16.3`, `pandas 2.3.3`, `numba 0.61.2`, `cython 3.0.12`, `torch 2.11.0+cpu` (**no `ortools`**, **no `z3`**) |
| **C++20 Smoke Test** | `g++ -O3 -std=c++20 -march=native -fopenmp` (with `__uint128_t` + `<bit>` `std::popcount`): compiled in **1.14s**, ran in **0.008s** (`omp_get_max_threads() == 4`) |

### 2.2 GPU Worker Instance (`enable_gpu: true`)

| Property | Verified Value |
|---|---|
| **GPUs** | **2x NVIDIA Tesla T4** (`gpu0`, `gpu1`) |
| **VRAM** | **15,360 MiB each** (14,912 MiB free each; **30 GiB aggregate** across 2 discrete cards) |
| **Architecture** | Compute Capability **7.5** (`-arch=sm_75`), **40 SMs per GPU** (80 SMs / 5,120 CUDA cores total) |
| **Host CPU / RAM** | `Intel(R) Xeon(R) CPU @ 2.00GHz`, **4 logical cores**, **31.35 GiB RAM** (29.76 GiB available), **19.50 GiB free** on `/kaggle/working` |
| **OS / Python** | Linux `6.18.55+`, Python `3.13.16` |
| **CUDA & Driver** | **`nvcc 13.0.88`** (`/usr/local/cuda/bin/nvcc`, CUDA release `13.0`), NVIDIA Driver `580.178.04` (CUDA `13.0`) |
| **Host C++ / PyTorch** | **`g++ 13.3.0`**, `torch 2.11.0+cu130` (`torch.cuda.is_available() == True`, `device_count == 2`) |
| **CUDA Smoke Test** | `nvcc -O3 -std=c++20 -arch=sm_75`: compiled in **3.60s** (zero warnings), ran in **0.73s**; **both GPU 0 and GPU 1** verified independently (`ok=1 device_count=2`) |

> **Multi-GPU note:** The two Tesla T4 cards are separate 15 GiB GPUs. CUDA solvers should spawn 2 host threads/processes (one pinned via `cudaSetDevice(0)` and `cudaSetDevice(1)`, or `CUDA_VISIBLE_DEVICES=0` / `1`) to split puzzle shards across both cards for 2x throughput.

### 2.3 Verified Input Mount Paths

Kaggle's 2026 container mounts competition and dataset inputs under nested subdirectories (our `worker_template.py` checks both nested and legacy flat paths automatically):

- **Competition data:** `/kaggle/input/competitions/santa-2026/`
  - `puzzles.csv`: `416,612` bytes, `1,001` lines (`1,000` scored puzzles), SHA256 `b0c70d849eca078a0e1cf9a4f7b47fd40b7435663f6f84de6725f84724500428` (exact match with local `data/puzzles.csv`)
  - `practice_puzzles.csv`: `87,861` bytes
  - `sample_submission.csv`: `20,882,318` bytes
- **Private solver dataset:** `/kaggle/input/datasets/cataluna84/<dataset-slug>/`
  - Default verified bundle dataset: `cataluna84/santa-2026-solver-bundle` (mounted at `/kaggle/input/datasets/cataluna84/santa-2026-solver-bundle/`)

---

## 3. Quotas, Concurrency & Measured Latencies

### 3.1 Live Quotas (Checked 2026-12-06 via `kaggle quota`)

| Resource | Weekly Quota | Remaining | Max Concurrent Batch Sessions | Max Session Length |
|---|---:|---:|---:|---:|
| **CPU** | Unlimited | Unlimited | Up to **10** (4 parallel verified = 16 logical Xeon AVX2 cores, 120 GiB RAM) | 12 hours |
| **GPU (T4 x2)** | **30.00h / week** | **29.99h** (refreshes `2026-12-12T00:00:00Z`) | **2** (empirically verified hard limit!) | 12 hours |
| **TPU (v5e-8)** | 20.00h / week | 20.00h | 1 | 9 hours |

### 3.2 Measured End-to-End Latencies

- **Private dataset update (`package_dataset.py`):** ~4.6s upload + ~1.8–4.6s backend `ready` wait (**~6–9s total**).
- **Kernel push (`api.kernels_push`):** **1.8–4.2s** per worker.
- **CPU smoke & parallel burst:** Single CPU smoke completed in **30.9s**; **4 parallel private CPU workers** (`cataluna84/santa-2026-cpu-worker-00..03`) completed all 4 shards in **28.1s** total with zero queue delay!
- **GPU smoke (when not queued):** Completed in **29.3–33.4s** total (0.4–6.6s start, 11.8–14.4s script runtime).
- **Output pull (`kaggle kernels output ... -o`):** **1.9–3.4s** per worker.

---

## 4. Verified Platform & CLI Quirks (Handled Automatically by `kaggle_ops/`)

1. **Kaggle auto-unpacks `.tar.gz` dataset files:** Uploading `solver_bundle.tar.gz` causes Kaggle to unpack it into `solver_bundle/...` on the server. `package_dataset.py` writes the gzipped tar stream as **`solver_bundle.bundle`** (plus `bundle_manifest.json` with SHA256 hashes), preventing Kaggle from modifying or re-encoding files while extracting cleanly to `/tmp/santa_work` on the worker.
2. **`kaggle kernels push` CLI v2.2.5 exits `0` on server errors:** When Kaggle rejects a push (e.g., `Maximum batch GPU session count of 2 reached.`), the CLI prints `Kernel push error: ...` and still returns exit code `0`. `run_batch.py` calls `kaggle.api.kernels_push()` directly and raises immediately if `resp.error` or invalid sources are returned.
3. **Brand-new private datasets briefly return HTTP 403:** Right after `dataset_create_new`, `GetDataset` returns `403` for a few seconds until provisioning completes. `package_dataset.py` polls `dataset_status` until `"ready"` (retrying transient `403`/`404`) before calling `verify_dataset_private_on_server()`.
4. **Raw `kagglesdk` quota JSON drops `timedelta.days`:** Printing `ApiGetAcceleratorQuotaStatisticsResponse` renders `30h` (`1 day, 6h`) as `"21600s"` (6h). Always use `kaggle quota` or `kaggle_ops/run_batch.py quota` (which uses `.total_seconds() / 3600`).
5. **GPU T4 x2 batch queue congestion:** Since Kaggle retired P100 (Sept 15, 2026), all free GPU workloads share the T4 x2 pool (`NvidiaTeslaT4`). Direct `NvidiaTeslaT4` pushes can sit in `QUEUED` for 20+ minutes during peak load. On two smoke runs, `--accelerator NvidiaRtxPro6000` fallback-routed immediately onto free 2x Tesla T4 in 0.4–6.6s, though a 3rd run queued under shared load. Recommendation: use **4–10 parallel private CPU workers** for rapid C++20 `-O3 -march=native -fopenmp` bursts (near-zero queue!), and reserve the **2 GPU batch slots** for high-leverage CUDA runs where a few minutes of queue wait is amortized over long runtimes.
6. **Pushing a new version does NOT cancel a queued prior version:** Re-pushing a queued GPU kernel consumes both batch GPU slots (v1 + v2). Use `run_batch.py delete` (or `kaggle kernels delete -y <slug>`) to clear stuck queued test kernels before retrying.

---

## 5. Clean-Room Packaging & Batch Execution Workflow

All helper scripts live in `kaggle_ops/`:

- `kaggle_ops/common.py` — strict security denylist, private verification (`ApiGetKernelRequest`, `ApiGetDatasetRequest`), quota reader, puzzle ID partitioning.
- `kaggle_ops/package_dataset.py` — packages clean-room solver code (`cpp/`, `src/`, optional `store/best`) into `solver_bundle.bundle` + `bundle_manifest.json` and pushes/versions a strictly private Kaggle dataset.
- `kaggle_ops/worker_template.py` — renders self-contained private worker scripts that unpack `solver_bundle.bundle` to `/tmp/santa_work`, write `/tmp/santa_work/shard_spec.json`, compile (`--build-cmd`), execute (`--run-cmd`) with soft timeout protection, and save outputs directly under `/kaggle/working/` with a `shard_<k>_summary.json`.
- `kaggle_ops/run_batch.py` — end-to-end CLI (`quota`, `package`, `launch`, `status`, `pull`, `delete`, `run`) using reusable private worker slots (`cataluna84/santa-2026-cpu-worker-00..09`, `cataluna84/santa-2026-gpu-worker-00..01`).
- `kaggle_ops/smoke_cpu/` and `kaggle_ops/smoke_gpu/` — standalone hardware/toolchain smoke tests.
- `kaggle_ops/test_kaggle_ops.py` — unit tests for security guardrails, slugification, partitioning, Dev40 parsing, and program merging.

### 5.1 Check Live Quota
```bash
.venv/bin/python kaggle_ops/run_batch.py quota
# or directly:
.venv/bin/kaggle quota
```

### 5.2 Package & Push Clean-Room Solver Bundle (Private)
```bash
.venv/bin/python kaggle_ops/run_batch.py package \
  --dataset-slug santa-2026-solver-bundle \
  --include cpp \
  --include src \
  --include store/best \
  --message "Wave 2 C++ solver + current best store"
```
Add `--dry-run` to inspect staged contents in `kaggle_ops/staging/santa-2026-solver-bundle/bundle_manifest.json` before uploading.

### 5.3 Launch Parallel Private CPU Workers (All 1,000 Scored or Dev40)
```bash
# Example: 8 parallel CPU workers (32 Xeon AVX2 cores total) across all 1,000 scored puzzles
.venv/bin/python kaggle_ops/run_batch.py launch \
  --mode cpu \
  --num-workers 8 \
  --batch-id wave2_cpu_sweep \
  --dataset-slug santa-2026-solver-bundle \
  --split scored \
  --partition-mode round_robin \
  --threads 4 \
  --time-budget 3600 \
  --build-cmd "g++ -O3 -std=c++20 -march=native -fopenmp -Icpp/include cpp/my_solver.cpp -o solver" \
  --run-cmd "./solver --shard-spec {shard_spec} --out {output_dir}/programs_s{shard_index}.json"
```
To target only the locked 32 scored Dev40 puzzles, add `--puzzle-ids-file benchmarks/dev40.json --split scored` (or `--split all` for all 40).

### 5.4 Launch Parallel Private GPU Workers (Max 2 Concurrent)
```bash
.venv/bin/python kaggle_ops/run_batch.py launch \
  --mode gpu \
  --num-workers 2 \
  --accelerator NvidiaTeslaT4 \
  --batch-id wave2_cuda_sweep \
  --dataset-slug santa-2026-solver-bundle \
  --split scored \
  --threads 4 \
  --time-budget 7200 \
  --build-cmd "nvcc -O3 -std=c++20 -arch=sm_75 -Icpp/include cpp/my_cuda_solver.cu -o cuda_solver" \
  --run-cmd "./cuda_solver --shard-spec {shard_spec} --gpus {gpu_count} --out {output_dir}/programs_s{shard_index}.json"
```
If the `NvidiaTeslaT4` queue is stalled, `--accelerator NvidiaRtxPro6000` can be tried as an observed fallback that routes onto free 2x T4.

### 5.5 Poll Status, Pull Outputs, Verify & Ingest into Local Store
```bash
# Poll once or block until all workers finish:
.venv/bin/python kaggle_ops/run_batch.py status \
  --manifest kaggle_ops/outputs/wave2_cpu_sweep/batch_manifest.json \
  --wait --poll-interval 15

# Pull all worker JSONs + logs, merge shortest per puzzle, and auto-verify/ingest into store/:
.venv/bin/python kaggle_ops/run_batch.py pull \
  --manifest kaggle_ops/outputs/wave2_cpu_sweep/batch_manifest.json \
  --merge-programs \
  --ingest-solver wave2_cpu_sweep

# Or run package -> launch -> wait -> pull in a single command via `run_batch.py run ...`
```

### 5.6 Worker Contract (`shard_spec.json` & Environment Variables)
Every Kaggle worker writes `/tmp/santa_work/shard_spec.json` before executing `--build-cmd` and `--run-cmd`, containing:
- `batch_id`, `shard_index`, `num_shards`, `split`, `puzzle_ids` (exact assigned subset)
- `puzzles_csv` (`/kaggle/input/competitions/santa-2026/puzzles.csv`), `practice_csv`
- `work_dir` (`/tmp/santa_work`), `output_dir` (`/kaggle/working`)
- `mode` (`"cpu"` or `"gpu"`), `threads`, `gpu_count`, `time_budget_sec`

Supported command placeholders: `{shard_spec}`, `{puzzles_csv}`, `{practice_csv}`, `{competition_dir}`, `{work_dir}`, `{output_dir}`, `{shard_index}`, `{num_shards}`, `{threads}`, `{gpu_count}`, `{time_budget_sec}`, `{batch_id}`. Equivalent `SANTA_*` and `OMP_NUM_THREADS` environment variables are also exported.

Write solver output JSON files directly to `{output_dir}` (`/kaggle/working/`) in any format supported by `src/store.py` (`{puzzle_id: [[op, i, j, d], ...]}` or `<puzzle_id>.json` with `{"id": ..., "program": [...]}`).

### 5.7 Raw Kaggle CLI Equivalents
```bash
# Push a private kernel folder (contains kernel-metadata.json with "is_private": true)
.venv/bin/kaggle kernels push -p kaggle_ops/smoke_cpu

# Check status / stream logs / pull outputs / delete stuck kernel
.venv/bin/kaggle kernels status cataluna84/santa-2026-smoke-cpu
.venv/bin/kaggle kernels logs cataluna84/santa-2026-smoke-cpu
.venv/bin/kaggle kernels output cataluna84/santa-2026-smoke-cpu -p kaggle_ops/outputs/smoke_cpu -o
.venv/bin/kaggle kernels delete -y cataluna84/<slug>

# Check private dataset readiness
.venv/bin/kaggle datasets status cataluna84/santa-2026-solver-bundle
```

---

## 6. Local Verification Check
```bash
.venv/bin/python kaggle_ops/test_kaggle_ops.py
```
Verifies upload denylist (blocking competition CSVs, credentials, archives, and build artifacts), mandatory `is_private=True` metadata enforcement, slug-title consistency, 1,000-puzzle partitioning, `benchmarks/dev40.json` parsing, and shard program merging.
