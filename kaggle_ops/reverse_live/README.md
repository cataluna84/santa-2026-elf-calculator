# Reverse-live constructor

Build programs from starts and targets alone. The paired change is whether
equal pending values from different targets keep separate slots and prices
(`independent`) or share them immediately (`joint`). The constructor has no
reference scores, known answers, ID-specific rules or CPU search path.

## Mechanics

`index.cu` builds one deterministic, collision-limited start witness index.
Tickets favor cheaper arithmetic and then earlier offers. The index stores
a possible last step, **not** a paid prefix. `live.h` implements the reverse
write, including transient target coverage and both register cuts. A
target still needs to occur if it has merely become an operand. Equal
starts may use a single real source; two independently labeled requests
for the same non-start still occupy two slots.

`propose.cu` offers direct witnesses, differences, ratios and product
splits with signed residuals. One of eight islands forbids growth via a
ratio or a multi-step index witness. `select.cu` rotates groups of 32
offers within each island. The same ranking applies to both arms:
prioritize completion, then charge 64 per emitted write plus unpaid
estimates (64 times index cost, or 64 plus 18 per bit), squared live
width above 30, a bounded perturbation on deep exploratory moves, and
deterministic seed-based ties. Duplicate offers consume slots.

Selection uses one 32-thread block per parent. Each lane checks its
offer against earlier siblings. The warp counts matching offers once
each; only lane zero performs the ordered ranking and records history.
The logged selection range counts parents, not individual lanes.

`settle.cu` follows one retained history per island and pays for missing
inputs. `merge.cu` applies the reverse tape's register permutation. It
also tries a common first-definition merge, prunes unused expressions
and releases dying operands before choosing a destination. The legal
raw tape survives an unsuccessful merge. The host checks **every** placed
order with the pinned forward verifier. No return is inferred from cost.

`selected_reuse` counts winning expansions with a new origin on an
existing request. `changed_without_credit` counts local choices that
would change if the immediate saved price were restored, holding
the offers fixed. It is not a simulation of the other arm. In each
verified tape, `shared_writes` lists zero-based producer steps with
multiple downstream instructions reaching different sets of first
target hits. It excludes starting values and repeated reads in one op.

## No-device preflight

Use Linux, CPython and a fresh private work area. Set `SRC` to this
directory, `ROOT` to an absolute, nonexistent runtime path in that area,
`PACK` to an absolute read-only directory containing only `puzzles.csv`,
`SHA` to its precommitted SHA-256 and `CPU` to one available logical CPU.
The pack has exactly `id,starting_values,targets,value_limit,registers`
in that order and opaque IDs `case_01` through `case_24`. Arrays are JSON.
Do not give the runtime access to solutions or labels.
`COHORT_PIN` is the already committed one-line SHA-256 file for the
machine-private desktop cohort. Never collect a replacement.

```sh
mkdir -m 700 "$ROOT"
install -m 400 "$SRC"/*.h "$SRC"/*.cu "$SRC"/guard.py "$SRC"/driver.py \
    "$SRC"/policy.py "$SRC"/run.py "$SRC"/occupancy.py "$SRC"/../../src/verifier.py "$ROOT"
install -m 400 "$COHORT_PIN" "$ROOT/cohort.sha256"
chmod 500 "$ROOT"
taskset -c "$CPU" nice -n 14 python3 -IBu "$SRC/preflight.py" "$ROOT" "$PACK" "$SHA"
taskset -c "$CPU" nice -n 15 python3 -IBu "$SRC/test_occupancy.py" "$ROOT"
```

This starts from a normal nice-0 shell. Nice 14 is a negative check;
the script then lowers its own priority to nice 15. It exercises the real
time, pressure, isolation and process-group predicates with synthetic
clocks and a disposable non-CUDA child. It checks source hashes, CSV
integrity, declarations, parameter order, field widths and trial keys.
It does not compile, initialize CUDA, replay a tape or execute search.

## Gated execution

Only for a separately authorized, exclusive, display-inactive RTX 2070
at the PCI address required by `guard.py`. Require an independent outer
timeout, an isolated unbuffered assertion-enabled interpreter, nice 15,
two available logical CPUs (guard and driver pin separately) and a
fresh private output parent. Never invoke `run.py` directly. The guard
takes positional arguments:

```
guard.py OUT PACK SHA PHASE SECONDS UTC_CUTOFF SOURCE_SHA SETTINGS_SHA
```

Use absolute paths. `OUT` must be a new child named for `PHASE`.
Set `SANTA_DESKTOP_COHORT` for the guard only to the same protected
envelope on this machine for every block and reproduction. It binds the
device, sampler, pressure rules and one preapproved desktop cohort of up
to six stable mixed contexts. The runtime pin is part of the source hash.
Each sample checks the typed process list and memory from one driver XML
snapshot. Only the exact owned compute worker is exempt during execution.
An unverified entry, new compute application, changed identity or missing
member stops the run. Graphics-only entries are counted separately.
Never publish the envelope or copy its contents into the source tree.
`SOURCE_SHA` and `SETTINGS_SHA` are `source` and `settings` in the
preflight JSON. `UTC_CUTOFF` is a timezone-aware ISO timestamp.
`SANTA_NVRTC` may point to the installed NVRTC 13.5 library. The worker
checks architecture support and loads only native CUBIN. There is no
driver or compiler fallback. The first phase (`pilot`) includes setup,
adversarial controls, three counted cases, both first-seed A/A repeats
and shutdown. Keep total guarded time including the outer timeout within
900 s (896 s inner, 898 s outer plus 1 s kill grace). Stop for review.
Do not retry, tune, or advance on missing evidence,
unsafe operation, failed checks or no completions. The `remaining` phase
requires a successful pilot in the same output parent, a separately
authorized measured time budget and reserved independent reproduction.

## Private evidence

Each `case_NN.json` has the zero-based ordinal, index digest, six ordered
`trials` and separate `aa` list. A successful trial has `complete: true`,
zero invalid placements, statuses and counters, and a `returns` list in
tape order (raw before merged). `program` is a canonical JSON string.
An empty completed list is exhaustion; missing or aborted work is
unmeasured. Raw status −1 means no surviving state, −2 length, −3 stalled
completion. Merge status 0 means skipped, −4 bounded table probe loss,
−5 register pressure; 1 is a placed return in either order.

`indices.bin` contains the exact index bytes in build order, 1,179,664
bytes each. `traces.bin` has 491,520 bytes of ordered decisions and
25,040 bytes of output per trial in actual order, little endian. A decision
has four packed reverse writes, a count and a parent word: bits 0–5
parent, 6–10 winning slot, 11 immediate credit, 12 changed decision,
13–23 no-credit offer index. Each write packs opcode `+-*/` in the low
two bits, then three six-bit slots (source, source, destination).

`sealed.json` binds file bytes, execution keys, settings, input and source.
`release.json` separately binds the seal and watchdog log to successful
child exit and release. Retain the outer exit and streams as well. Hash
exact file bytes with SHA-256. A trial's `digest` covers all fields except
itself, encoded as UTF-8 JSON with ASCII escaping, sorted keys and compact
separators. No timings enter the trial digest. Preserve list order.
All returned programs, traces, logs and input material stay private.
