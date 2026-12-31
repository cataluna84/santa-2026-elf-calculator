# Can the targets survive without the original reader values?

The [reader-handoff search](https://github.com/cataluna84/santa-2026-elf-calculator/pull/8)
found 32 replacements that could be built in one write. None could restore
every reader by the local rule. Reconstruct those requests from the same
parents. Do not import generated substitutions or require another branch.

## One comparison

For each request remove a non-target hub and its private predecessor. Allow
the remaining original values plus the same single fresh substitute. Start
only from the puzzle's inputs. Repeatedly admit a pool value when both operands
of an exact legal recipe are already available, until nothing more can be
added. This is a least fixed point: circular support alone cannot make a
value available. A witness must descend strictly through earlier levels.

- **Reader retention:** require all targets and all original direct-reader
  result values.
- **Targets only:** require all targets, including transient hits. A reader
  that is itself a target is never optional.

Both arms permit reordering and neither requires a reader-to-reader edge.
Only the required result set differs. If the first arm already reaches all
its obligations, the second is not an exclusive reachability win. Separate
witnesses that bypass the substitute from ones using it. A reachable target
set is not a paid, register-feasible program or a score.

Require a planted difference and negative missing-target and cyclic-support
checks. Report requests, removed obligations, reachable targets and readers,
first losses, materialized witnesses, placements and strict verifications.
Reject a gain claim if it requires an omitted target, a free operand or an
invalid schedule. Failure to produce a strictly shorter legal program ends
the diagnostic; partial or failed measurements have no score.

## Scope and cost

The expected requests on 0993, 0580, 0992, 0400, 0442, 0581, 0748 and 0840
are respectively 4, 6, 8, 3, 1, 2, 2 and 6. Check each parent and count
before drawing conclusions. No widening. The panel has 1,658 writes and
243 mandatory non-start targets. Replacing two writes by one yields a
nominal one-write difference before pruning, not a cap on pruning savings.
A loose upper bound is 1,415 across the panel, not a prediction.

One monitored RTX 2070 block with a low-priority single-thread host,
independent watchdog and no CPU search. Include checks, representative pilot
and release in 1,800 s. Bound expansion by approximately twice the measured
projection plus bookkeeping, reserving time for shutdown. Stop at a verified
gain or the end of the finite panel. No retries.

## Full scoring

Use the [unchanged verifier](../src/verifier.py) on each full file in a
separate single-thread process:

```sh
nice -n 15 python -B -m src.verifier \
  --puzzles "$PUZZLES" --submission "$REFERENCE" --json
```

For the new measurements substitute only the private scratch CSV. Require
≤123,591 instructions against the 123,592 reference, all 1,000 unique scored
IDs, all 26,902 targets, no errors, no longer row and peak ≤48 live registers.
Keep original cells on ties. Verify all returns and reconcile measured savings
against the full score. Synthetic controls are not score improvements.

| External inputs and fixed scorer | SHA-256 |
|---|---|
| Puzzles | `b0c70d849eca078a0e1cf9a4f7b47fd40b7435663f6f84de6725f84724500428` |
| Reference | `6d14c6e08bb05d4e55b17a354ad843f35a86c3babd7b8c51b527b90ea3dc44d0` |
| Row credits | `abf16c9590ac690744ef6f900b33a45d8c4df3d4bb10d4fd38465e38da2d252f` |
| Verifier | `2cf5ee4714c714319e1f2f06c5bd36c0989a48fe0f5e14a496cd9906bf647106` |

Exact replication requires authorized access to the external inputs. Puzzle
data, portfolio and generated programs, third-party code and private traces
are not included.
