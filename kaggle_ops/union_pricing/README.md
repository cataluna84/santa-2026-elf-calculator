# Six-output pricing probe

Read [the design](PLAN.md) before using these experimental sources. They implement one bounded paired comparison, not a submission generator. Running the code requires separate hardware clearance, a frozen private panel and a compatible local CUDA driver. Do not run the child directly. No dataset, programs, compiled kernels or private run logs are distributed here.

## Layout

- `layout.cuh` defines the shared ABI. `trace.cu` binds two reads before the write, traces the first occurrence of each target and collects groups of users. A group's fixed ancestry contains every unselected witness. Rows with dead baseline writes cannot get free deletion credit.
- `bank.cu`, `catalog.cuh` and `probe.cu` build the direct/one-write lookup and invert each final operation. Full integer equality is checked. The two minimum catalog token IDs per bucket and one minimum per retained support bin are deterministic, not complete. Catalog slots include all starts; other entries come from the retained region first, then the rest, each in cyclic order. Rotation does not delete any original ancestry.
- `canonical.cu` interns structurally identical new producers layer by layer. Old labels never coalesce. `price.cu` evaluates all six-way tuples in two halves and retains both top-four lists before the requested arm is read. `order.cu` assigns a single fixed topological order and carries physical register state between small launches. Rejection under this order does not imply that no feasible schedule exists.
- `policy.py` pins and bounds the inputs, `driver.py` handles the native interface and pacing, and `run.py` marshals inputs and verifies outputs using the unmodified repository verifier. Scheduling, matching and pricing run only on the GPU. `monitor.py` separates optional aggregate activity from required worker accounting. `guard.py` controls one child. `check_guard.py` uses inert safety fixtures and a disposable sleeping child. `fixtures.py` contains only constructed cases. `audit.py` checks receipts after exit. No host-side search or compatibility fallback is provided.

## Ordering and evidence

For each initial group use the cyclic target order starting at `(seed + 17*anchor) % target_count`. First complete the users of any selected target value; next choose roots that need no further users. Bank rotation starts at `(seed + 31*packet) % parent_length`. Both packet and anchor indexes start at zero. Probe slots consumed by invalid draws are never resampled. A proof mask is its paid old leaves' full ancestry plus interned new labels. Mask equality is not inferred from a bin match.

`out` in the native ABI contains unsigned 32-bit words. Counters before placement:

| Index | Meaning |
|---|---|
| 0–2 | invariant flags, state bytes, unrooted old writes |
| 3–7 | group seeds, escaped obligations, nonpositive bounds, duplicates, distinct groups |
| 8–13 | low/high selected target mask, released writes, shared released writes, bank size, truncations |
| 14–21 | catalog attempts, legal inserts, retained tokens, valid left probes, requested keys, hash mismatches, full matches, interned duplicates |
| 24–27 | identity/invalid final step, old final formula, repeated fresh result, packet intermediate |
| 28–30 | synthetic control flags |
| 31–37 | valid tuples, unchanged, singleton, disconnected, connected nonpositive, strict, joint-only strict |
| 38–39 | best connected and singleton savings plus 1,024, zero if absent |
| 40–57 | three sets of six counts: raw retained-eligible hits, occupied bins, distinct old support masks |
| 64–71 | four S then four J ranking keys, unused slots all ones |

The low 18 bits encode a six-choice tuple, first root most significant. Higher bits are 4,096 minus the signed ranking score. Answers start at word 80 in 400-word blocks. Status 1 means placed, 2 width rejected, 3 empty. A hosted replay must validate every placed program including width. Partial programs do not qualify.

## Guarded sequence

Use a clean checkout, isolated low-priority Python with assertions enabled, new private output files, and an independent supervisor. This is not an unattended launcher. The executable source digest hashes sorted `digest`, two spaces, `name` and newline for `policy.FILES` and `src/verifier.py`. The split digest hashes compact sorted JSON mapping the names `parents.csv` and `puzzles.csv` to lowercase SHA-256 digests. A protected directory holds exactly those two CSV files, with the same manifest for every phase of a split. Development and confirmation have separate access gates. Only requested ordinals are calculated. Keep all row evidence private.

1. `check_guard.py RECEIPT SOURCE` exercises no device or compiler. It requires the expected PCI address in the environment. It checks synthetic identities, pressure and activity parsing, private lock contention, duplicate authorizations, a stale heartbeat during setup, blocked work with a stalled telemetry source, worker-group cleanup, and the production parent-death path. Its receipt is `inert.json`.
2. Preserve stdout, stderr and outer wrapper status for each attempt. After normal exit only, `audit.py RESULT COMMAND_DIGEST SOURCE` uses the result prefix (`inert` for step 1) and the separate `.outer.json`, `.stdout` and `.stderr` files. Check the resulting `.audit.json` independently before approving any subsequent phase. The next phase takes the path and digest of that audit, not a child seal or release alone.
3. `guard.py RESULT PHASE PACK PACK_DIGEST SOURCE SECONDS UTC_CUTOFF PRIOR_AUDIT PRIOR_DIGEST` requires a new absolute result directory named for the phase, expected PCI address, approved NVRTC path, private card pin and a one-use authorization. `probe` takes `- -` instead of a pack. Only after audited readiness and separate approval may `pilot` read the development split. Later `rows_LL_HH` ranges are contiguous inclusive two-digit ordinals. Confirmation requires a genuine verified development gain in J and separate clearance. No automatic retry or advancement.

The hardware pin and approval are private, regular single-link files with mode 0400 in owner-only directories (0700), no symlinks. Never publish either. The card pin is exactly 64 lowercase hex bytes without a newline, the digest of the exact canonical ASCII device UUID including its prefix. Before any CUDA access, the guard compares the pin, physical index, board model, display state and bus. The child sees just that GPU and verifies identity and architecture again. An exclusive per-user lock outside all checkouts covers the launch through worker teardown and release. A durable one-use claim consumes the prior audit before input exposure or telemetry. The approval must match the exact outer command digest, prior audit, source, split, manifest and phase. See `lease.py` for the canonical encoding. Never hash the contents of an approval into the command it approves.

The guard supervises the dispatch-through-synchronization interval over a dedicated socket while telemetry runs separately. Pressure actions precede optional activity. Do not identify or gate unrelated applications. Temperature is descriptive only. Setup and worker clocks, previous guard freshness, actual rest intervals and both release deadlines are checked. Grace is for termination only. After successful group exit and post-release accounting, the guard syncs the receipt and directory before issuing the final completion record. A durable file alone cannot establish success.

Synthetic readiness requires all 2,176 operations to finish within 40 ms each, including START transmission, dispatch and synchronization. The independent 80 ms watchdog applies to every phase. Expiry on either clock stops the job, even if a timely END is waiting. The inert script checks the old and prospective readiness rules, boundary and late packets, lost supervision and slow child reaping. There is no runtime threshold option.

For a probe only, `diagnostics.py` reserves four fixed shared-memory samples per operation. The worker stamps START, send return, dispatch return and synchronization return, including thread CPU and context-switch counters. The guard retains both packet receipts and its decision. After reaping, it writes `timing.jsonl` and binds the file separately in the release. Missing stages are null; a missing packet receipt says nothing about delivery or work duration. A fault decision precedes termination. Signal, wait and group-absence observations are separate from the later log timestamp and do not establish when a device context was destroyed. These host measurements include instrumentation and scheduling delays. The audit checks the times against the committed operation stream, never against another arm's search digest.

For measured phases the audit binds the original ordered constraint record, ordinal, parent cell digest and parent length. It reconciles paired and repeated trial keys, offsets, raw pre-placement masks, signed solo costs, retirement or reuse, dispatch counts and times, and exact verifier replay of every placed program. Selected inputs and raw programs are private, not portable source. An independent custodian still needs to check the original inputs and regenerate strict results. Partial or interrupted attempts are unmeasured.
