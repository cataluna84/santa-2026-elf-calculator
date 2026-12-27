# RegBeam v6.4 preparation and controls

These are historical experiments, not a new score. The CUDA directories keep
successive search variants separate so each cohort can use its original engine.
In v6.4 a macro move removes a suffix, then clears dead writes from the
prefix. The hybrid search mixes hub-cluster, coupled dual-hub and suffix
moves (50/25/25), with overshoot
quotient/remainder plus factor-down and a shifted anchor.

## Recorded checks

- Host stub: 66.6 s build with no warnings, 13/13 suites passed in 32.4 s.
- T4: 39.1 s build, test pass marker in 9.8 s. A 20.1 s one-puzzle smoke
  produced a verified tie at 225 writes, peak 45 live registers.

These are readiness checks only. The smoke does not establish that v6.4
beats v6.3 or that the cohort will improve.

## Using the research code

The `kaggle_ops` wave modules are offline recipes, not deployment tools.
Use an isolated checkout. Keep all competition inputs, historical heads,
cohorts, manifests, logs and generated bundles private. Supply your own
authorized `data/puzzles.csv`, historical CSVs under `submissions/`, and
any earlier wave results under `runs/` referenced by the corresponding module.
These are not distributed with the sources.

- Waves 29–45: inspect each module's selection or `prep_cohort` function,
  `stage_dataset(username, ...)` and embedded runner. For Wave 45 call
  `do_stage()` first. The username is for local bundle metadata only.
  Analysis functions expect existing output files, not a live service.
- Wave 45A: `build_stage(username)` prepares the host or GPU gate.
  `analyze_gate()` reads the CPU gate outputs; for the GPU gate supply the
  observed remaining GPU hours as `gpu_remaining` to replay its quota check.
- Waves 51 and 54: `stage(username, manifest_path)` checks the source hashes
  from the Wave 45 bundle manifest and the frozen 123,757 merged baseline.
  This baseline includes externally authored programs, not just our search
  output. It also requires Wave 47 slack data and the Wave 48 cohort with
  matching starts. The panel, bundle, generated worker and overlays belong
  in `runs/`, never in the source directories.
- Wave 53 uses Wave 51's pinned panel and source lines for the pruning audit.
  Its `launch.stage(username)` only stages a CPU bundle; `reconcile.py`
  checks the recorded outputs. Wave 54 compares the original cutoff to
  ranking only. Use the Wave 51 panel first and a frozen copy of the same
  baseline as `submissions/head_current.csv`. For trace comparisons supply
  the matching `audit_reference.csv` in the Wave 54 run directory.

The TPU probe is independent. Its metadata uses a placeholder owner, with
private execution enabled and networking disabled. No service access is needed to
inspect the code.
