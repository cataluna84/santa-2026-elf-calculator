# CPU search experiments

The `run_wave*` CPU scripts in this series are **offline staging and verification tools**, not unattended launchers. They do not upload, start jobs, update a solution store, or submit. They render private worker templates for a separate environment with access to the competition data. Run each stage in a fresh disposable checkout, using the matching historical files, and keep the generated packages and outputs private.

- `cpp/lab_radical` contains the two Wave 29 prototypes. `cpp/dense_pool_cold`, `cpp/joint_basis_d3`, `cpp/d3_twoptr_mitm`, `cpp/sm_hub_lns` and `cpp/triwalk_v11` include Makefiles and native tests. v11 depends on the D3 table and two-pointer matcher. The C++20 workers require a compatible compiler and OpenMP; the fixtures used in historical integration tests are not bundled.
- Waves 31–42 and 44b select old, structurally different starting programs for Triwalk v9. Waves 43, 44a and 45b stage solver-specific panels. Wave 48 measures matched arms on a previously merged portfolio. These scripts expect the private `data`, `submissions`, `benchmarks`, store backups and predecessor results named by each module's constants. Public program provenance must be retained; these files are not a license to redistribute a portfolio.
- `python kaggle_ops/run_wave48_cpu_tw9_public_head100.py stage` creates a plan, local dataset and worker directories. The other legacy runners use the same `stage` action. Override `SANTA_OWNER`, `SANTA_DATASET`, and `SANTA_CPU_SLOT_1` through `SANTA_CPU_SLOT_5` for the rendered slugs. Defaults are illustrative. No credentials are required. Verify privacy and disable internet and accelerators separately before any external execution.
- Put previously collected outputs in the shard paths from the batch manifest (`outputs_raw` for dense pool, `outputs_cpu4/shard_NN` for joint basis, `outputs/shard_NN` for the other standalone panels). `verify` reads local outputs only. The radical prototype stages only. Wave 48 requires `postflight.json`, a list of actual server observations keyed by `ref`, including version number, privacy and accelerator/internet flags. Its independent `wave48_panel` checks also expect the frozen reference, current portfolio and matching store.
- `python kaggle_ops/run_wave49_triwalk_v11.py gate stage` prepares the build and compatibility checks. Place collected outputs under the corresponding `gate/outputs` directory and use `gate verify` before `smoke stage` and `smoke verify`. The named private fixture portfolios and reference digest are intentional. `wave49_panel/launch.py` stages the subsequent paired screen using that gate's verified hashes and the frozen `runs/wave50_cpu_panel/panel.csv` roster. `wave52_joint/launch.py` stages a structural check with a pinned subset of the repository's own lineage parser. Its `audit.py` expects `manifest.json` containing the staged fields plus actual `version`, `server` and `dataset_private` observations. Both audit scripts read local `outputs/` from their own run directory.

## Synthetic checks

On a four-core Linux worker, from the repository root:

```sh
g++ -O2 -std=c++20 -fopenmp tests/test_cpu_search.cpp -o /tmp/test_cpu_search
OMP_NUM_THREADS=4 OMP_THREAD_LIMIT=1 /tmp/test_cpu_search
OMP_NUM_THREADS=4 OMP_THREAD_LIMIT=4 /tmp/test_cpu_search
python -m unittest tests.test_wave43_pilot
```

Wave 43 returns `INCOMPLETE` unless every planned shard has a successful worker summary, successful per-ID solver telemetry and a matching verified best CSV. A rolling CSV alone is not evidence of a completed run.

The D3 radix implementation changed. When staging a new v11 gate or dependent build, hash both `d3_table.hpp` and `twoptr_matcher.hpp` from the staged `cpp/d3_twoptr_mitm/` tree. Keep historical manifests with their original sources; do not reuse old checksums for new builds.

## Historical observations

- Wave 48 checked all 200 returns for 100 matched puzzles and found no strict improvement against the then-current portfolio.
- The paired v9/v11 screen tied on all 13 pairs. v11 completed none of three required five-write roots, below the two-root coverage gate. This was inconclusive.
- The eight-puzzle joint substitution screen classified 1,377 windows in two orientations each. One neutral half was available but no complete three-to-two exchange. This was a structural count, not a new portfolio score.

These are recorded outcomes on specific inputs, not measurements of the source packaging here. Synthetic cases and verification checks remain in the source; no competitor programs, puzzle tables, generated binaries, server metadata or raw job outputs are included.
