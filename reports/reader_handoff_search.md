# Can a new edge between readers pay for a deleted write?

A [previous shared-intermediate search](https://github.com/cataluna84/santa-2026-elf-calculator/pull/7)
found no funded replacement when it had to preserve two independent results.
Here, a later reader must instead use an earlier reader's result through a
**new** edge. Test whether changing their common input makes that possible.

## Matched comparison

For each non-target hub `H` with at least two distinct direct readers, find a
non-target predecessor `P` read only by `H`. Count each eligible `(P, H)` once.
Remove `P`. At `H`'s position, build a single value `Z` from earlier retained
operands. Compare two choices on the same sites:

- **Preserve:** `Z = H`. Recover the old value without the deleted predecessor.
- **Retarget:** `Z` must be absent from the original program's values.

Both require a genuinely new earlier-reader to later-reader dependency.
Every direct reader must recover its exact old result in one legal operation
using `Z`. Check repeated operands, external uses, target history, bounds,
exact division, acyclicity and concrete register placement. No additional
pruning or borrowing the deleted work. With `r` readers, `r + 2` instructions
become `r + 1`. Only a win unavailable under preservation supports retargeting.

Require a synthetic 4-to-3 rewrite and negative checks for an extra reader of
`P`, a reversed edge and an unrepaired reader of `H`. Report actual checks.
Count eligibility, constructible replacements, new handoffs, full reader
coverage, placements and verified returns by arm. Report caps and first losses.
No verified one-write reduction on a completed screen rejects this hypothesis
for the tested sites; an incomplete measurement is not a tie.

## Measurement

Use the same 8 high-gap rows (1,658 instructions) in order: 0993, 0580,
0992 as a counted pilot, then 0400, 0442, 0581, 0748 and 0840. Preserve the
other 992 rows. At most one instruction per row could be saved, not a forecast.
Stop on the first verified improvement. Use one protected RTX 2070 job, short
paced kernels, one low-priority host thread and a separate monitor. Budget
1,800 s including preflight, controls, pilot and release. Limit expansion to
about twice projected time plus bounded overhead. No CPU search or retries.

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
