# Reader-to-reader handoff

Can a new direct edge replace one private calculation? Find a non-target intermediate `H` with at least two distinct readers and a computed non-target operand `P` used only by `H`. Delete `P` and rewrite `H` as `Z` in one operation using only earlier survivors. Each old direct reader must still yield its exact old value with one operation using `Z` and an earlier available value, including a repeated read of `Z` if legal. Require that at least one later reader newly uses an earlier direct reader as an operand. Keep the order and recipes of every other instruction. Exact cost with `r` readers: `r+2` writes become `r+1`. All operands, targets and external readers must survive. No other removals count.

- A pins `Z` to the original `H`.
- B requires `Z` to be absent from the entire original value set. The measured arms are disjoint, not nested. Both require the new edge.

The idea differs from an affine shift with fixed operators: the reader operations and their dependencies can change. No borrowed values from another program. The [exclusive-cut study](https://www.kaggle.com/competitions/santa-2026/discussion/772904) motivated a different structure. [Temporary-value examples](https://www.kaggle.com/competitions/santa-2026/discussion/772731) show why retaining only original values can limit a search; neither source supplies the experiment’s code, answers or outcomes. The earlier [independent-branch test](https://github.com/cataluna84/santa-2026-elf-calculator/pull/7) used three fresh writes instead and did not require new dependencies among readers. The independent GPU supervisor, exact arithmetic checks and verifier wrapper here reuse our own implementation from that test.

Reference revision aa62343f88931a3afb774a555b6b51c40c91f380. External inputs and scorer pinned in `handoff.py`.
## Running the protected test

Linux, Python 3.12, NVIDIA driver, `nvidia-smi` and NVRTC supporting sm_75. Device checks deliberately require a display-inactive 8 GiB RTX 2070 at physical index 0, PCI 0000:01:00.0. The watchdog masks CUDA to that device and checks memory, usage, power, temperature telemetry, process allocation, heartbeat and release. No temperature thresholds or device-setting changes. Pause at ≥110 W, utilization ≥68%, memory activity ≥65%, free memory below 4,550 MiB during preflight or 3,276 MiB later, or job ≥1,600 MiB. Stop at ≥155 W, <2,560 MiB free, >2,048 MiB allocated or sustained pressure. Run only on a suitable, explicitly authorized workstation with no competing research job. Never run the worker directly.

Supply a fresh private output directory and absolute paths to the puzzle file, verified reference CSV and row-credit CSV outside the checkout. The latter needs columns `id`, `sha256` (compact JSON instruction digest) and `selected_length`. Use the exact files matching the pinned input hashes. The program aborts on mismatch; input data, generated programs and notebook code are not included. Set `SANTA_NVRTC` to the local shared library path if it is not on the loader path.

```sh
env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 \
  nice -n 15 python -Bu kaggle_ops/reader_handoff/guard.py \
  "$OUT" "$PUZZLES" "$REFERENCE" "$LINEAGE" >"$LOG" 2>&1
```

Use a new private log path outside the checkout. Inspect the exit status, `guard.jsonl` release, `control_pass.json`, per-ID JSON, `pilot.json` for expansions, and `full.json` before using any result. The `scratch.csv` is private. The fields ending in `_a` and `_b` describe pinned and fresh arms respectively. Counts are inverse requests unless labeled by site.

## Frozen scope

Current multi-gap IDs in order: 0993, 0580, 0992 (counted pilot including the largest), 0400, 0442, 0581, 0748, 0840. 1,658 total writes, at most one reduction per row for a ceiling of eight. The other 992 are unchanged sentinels. A full-file strict score below 123,592, all 1,000 IDs and 26,902 targets valid, no errors, no longer rows and peak ≤48 are mandatory. Keep the original raw CSV cells and credit trail everywhere except a strictly improved ID. A controlled negative uses the identical full scratch once. Incomplete checks do not get a score. No submissions.

One deterministic GPU trial, at most 248 distinct old values including starts per row. Reject duplicate productions and dead non-target writes instead of silently folding them. Count repeated operand reads once per consumer; if both inputs to `H` are `P`, consider that deletion site only once. Test every eligible site, every pair of its direct readers in chronological order, and every arithmetic orientation (+, two positive differences, product, two exact quotients). Skip existing edges. For each proposed new edge, the later output and earlier companion determine at most six inverse requests for `Z`. Reject old values other than `H`; classify the rest by the two arms. Independently count (i) one-write buildability before `H`, excluding `P`, (ii) exact compensation of all direct readers given `Z`, and (iii) their intersection on the same inverse request. Neither separate count proves a feasible edit.

All legal old one-step generation recipes are indexed. Per feasible site and arm the first new edge in `(earlier, later, orientation)` order and first eligible generation by source-index order enter placement. Each unforced reader uses the least `(companion index, orientation)` exact recipe. Count alternatives not tried for placement. These choices and fixed survivor order can miss a register fit; no placement claim for discarded alternatives. Allocate on device, reusing last-read operands and checking every source. Verify every returned concrete program, including chronology and every original reader’s actual value. Stop after the first row with a verified improvement. No widening or CPU solving on structural zero.

Synthetic controls: 4→3 by changing 14 to 70 and producing 28 from 70 and the earlier 42, a case also feasible with 14 pinned, repeated reader and repeated predecessor variants, extra external reader of `P`, transient `P` target, reversed handoff, already-present edge and a third unrepaired reader. Arithmetic and register bitmask primitives include overflow, nonpositive subtraction, exact and inexact division, and the last register.

Guard: one block, ≤1,800 s including shutdown; warmup/controls ≤90 s and pilot ≤120 s, then twice the slowest pilot row times remaining row count plus 5 s bookkeeping. Clip to leave 45 s shutdown. Independent monitor and hard child deadline. Worker and watchdog separately pinned, nice ≥15. Stale guard or worker, missing monitor or driver errors abort. One kernel batch ≤32,768 entries, zeroing ≤8 MiB, stop if a synchronized operation exceeds 80 ms; idle ≥12× measured synchronized duration, ≤40% job duty. Temperature is recorded only. No retry or automatic follow-up.
