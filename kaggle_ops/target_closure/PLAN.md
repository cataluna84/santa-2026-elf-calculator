# Target-only closure on the affordable handoffs

Can a smaller program discard an old reader’s intermediate result and still reach every target? This is a finite diagnosis, not an expanded solver sweep. The [reader-handoff experiment](https://github.com/cataluna84/santa-2026-elf-calculator/pull/8) found 32 affordable fresh substitutions, none able to restore all original reader results locally.

## Reconstruct the same cases

Reference revision aa62343f88931a3afb774a555b6b51c40c91f380. The parent file, external credit CSV, puzzle data and verifier are hash-pinned in `closure.py`. Input IDs 0993, 0580, 0992 (counted pilot) then 0400, 0442, 0581, 0748, 0840. Match each compact JSON parent digest and length against the original lineage. Rebuild the original candidates on device, including eligibility, new edge, inverse operations, one-write payment and per-site counts. Check the 31 prior counters using canonical sorted compact JSON SHA-256 before each row's closure, including the known zero joint-witness and placement counters. No accepted cases in that earlier run need placement replay. Require counts 4/6/8/3/1/2/2/6 and exactly one affordable fresh request per affordable real site. Any mismatch invalidates the run. No private solutions, new candidates, donors or extra panel rows. Keep opaque per-request keys from the parent hash, site, directed edge, operator and deterministic first generation recipe. These are new replay identifiers, not an assertion that the earlier run published per-request keys.

## One fixed point, two obligation sets

For each request drop private predecessor `P` and hub `H` from the distinct old values. Permit the single paid substitute `Z`, not any other new value. Index every legal bounded sum, positive difference, product and exact quotient, including repeated inputs. Formulas requiring their own output as an input cannot help reach it. Start with only actual starting values; advance a synchronous level only when both operands were reached in a previous round. Stop at the least fixed point. Counts of unreachable values with raw formulas do not prove any particular cycle.

- **A** requires all original direct-reader result values of `H` plus every target.
- **B** requires every target, including transient hits, but not intermediate readers.
- Use the same reachable graph in both arms. The old mandatory edge locates the support only. Neither arm mandates that edge, an original consumer recipe or a specific order. Also compute each reachability result with `Z` forbidden to identify old-value bypasses. Separate target-only reachability from successful scheduling and from wins requiring a new value.

Only when all obligations are reached, choose a deterministic lowest-index recipe among the earliest-level witnesses, require strict descent, prune unused values, order by level then original index and allocate registers on device. Validate actual instructions and obligated results independently on the host. This single schedule cannot prove infeasibility of other orders. New costs are never waived. Two old writes replaced by one save one before pruning; pruning may save more. At most 1,415 of 1,658 writes removable across these eight rows ignoring necessary helpers, not an expectation. Count a gain only after a fresh full 1,000-row CLI replay with all 26,902 targets, peak ≤48, 0 errors and no longer rows. Preserve all original cells on ties. Stop at first verified gain or the last fixed case. No retries, submission or portfolio edits.

## Controls

Use a synthetic 14→70 replacement, with 42 and 28 as the motivating reader results. Check a reachable A/B case, a B-only case where an unnecessary intermediate 27 can be dropped while retaining target 729 via 764−35, a required-target negative for 27, a cyclic 27/139 pair with recipes but no grounded derivation, and an old-value bypass. Multiple synthetic choices at the same site are limited to the first edge for these controlled fixtures; real requests must be unique per site. Recheck arithmetic, occupancy bitmask endpoints and the independent verifier.

## Source provenance

This standalone comparison adapts our own [prior implementation](https://github.com/cataluna84/santa-2026-elf-calculator/pull/8) of handoff indexing, exact arithmetic, runner, guard, witness allocation and immutable-file checks. New logic constructs the full recipe graph, computes synchronous closure, audits both obligation sets and checks no-substitute bypasses. For exact reuse provenance, the following SHA-256 hashes refer to the measured input sources from that earlier experiment, not the files in this change.

- `PLAN.md`: `4f7994f3b3a61036827157bb98a9b10167bdf9e7082b9fef45d360a44ceed0d8`
- `handoff.py`: `8d6830e0935883fcb605f2f9465e94303145884acd3311e18a342418005c91ce`
- `guard.py`: `dc0665b3badece6998da7ee78086481e346e8daa38dd3692624c1ba2e62a72c8`
- `handoff.cu`: `9a3b9a8efa5f99958b2a1ed34b04f8ea3f4641dfe51b5081bdff552b8f50ac3d`
- `driver.py`: `17f6f73b1eed3f52995fcc0101fd1cc3ac79df36fba6566aaf2b9a2c9ae51980`

## Running the protected test

Linux, Python 3.12, NVIDIA driver, `nvidia-smi` and NVRTC supporting sm_75. Device checks deliberately require a display-inactive 8 GiB RTX 2070 at physical index 0, PCI 0000:01:00.0. The watchdog masks CUDA to that device and checks memory, usage, power, temperature telemetry, process allocation, heartbeat and release. No temperature thresholds or device-setting changes. Pause at ≥110 W, utilization ≥68%, memory activity ≥65%, free memory below 4,550 MiB during preflight or 3,276 MiB later, or job ≥1,600 MiB. Stop at ≥155 W, <2,560 MiB free, >2,048 MiB allocated or sustained pressure. Run only on a suitable, explicitly authorized workstation with no competing research job. Never run the worker directly.

Supply a fresh private output directory and absolute paths to the puzzle file, verified reference CSV and row-credit CSV outside the checkout. The latter needs columns `id`, `sha256` (compact JSON instruction digest) and `selected_length`. Use the exact files matching the pinned input hashes. The program aborts on mismatch; input data, generated programs and notebook code are not included. Set `SANTA_NVRTC` to the local shared library path if it is not on the loader path.

```sh
env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 \
  nice -n 15 python -Bu kaggle_ops/target_closure/guard.py \
  "$OUT" "$PUZZLES" "$REFERENCE" "$LINEAGE" >"$LOG" 2>&1
```

Use a new private log path outside the checkout. Inspect the exit status, `guard.jsonl` release, `control_pass.json`, per-ID JSON, `pilot.json` for expansions, and `full.json` before using any result. The `scratch.csv` is private. In the prior counters only, `_a` and `_b` mean pinned and fresh. In the new per-request records `A` and `B` are the reader-plus-target and target-only obligations. `old_A` and `old_B` forbid the substitute; `obligations` and `fit` are separate checks.

Guard: one block, ≤1,800 s including shutdown; warmup/controls ≤90 s and pilot ≤120 s, then twice the slowest pilot row times remaining row count plus 5 s bookkeeping. Clip to leave 45 s shutdown. Independent monitor and hard child deadline. Worker and watchdog separately pinned, nice ≥15. Stale guard or worker, missing monitor or driver errors abort. One kernel batch ≤32,768 entries, zeroing ≤8 MiB, stop if a synchronized operation exceeds 80 ms; idle ≥12× measured synchronized duration, ≤40% job duty. Temperature is recorded only. No retry or automatic follow-up.
