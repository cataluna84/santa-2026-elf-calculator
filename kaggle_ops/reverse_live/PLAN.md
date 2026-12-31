# Build a live suffix backward from the targets

**Question:** When two targets need the same intermediate, does recognizing
that fact *before* building it produce shorter legal programs than pricing
the two requests separately and sharing only at the end?

This is a protocol, not a result. The [earlier recovery study](https://github.com/cataluna84/santa-2026-elf-calculator/pull/10)
removed parts of existing programs. Here there is no parent to repair.
Neither arm can read a solution, its length or a historical outcome. Both
construct a suffix from scratch, starting with the requested targets.

## The paired change

Track unmet targets `T`, values `L` needed on entry to a concrete suffix,
destinations and a reverse instruction tape. Initially `T` excludes targets
already present at the start, and the suffix and `L` are empty. Prepending
`x = op(a, b)` discharges `x` from `T` and replaces `L` with
`(L - {x}) union {a, b}`. Check both the new live set and the old live set
plus `x` against the puzzle's register capacity, at most 48. Check every
write inside a multi-write move.

Offer differences, exact ratios and signed product-plus-residual
decompositions, including neighboring quotients. An open residual can become
a pivot for another demand on the next step. A bounded start-derived index
can supply witnesses. Small constants, residuals and completion steps are
not free. Cost estimates rank possibilities, not certified lower bounds.

- **Independent:** keep outstanding helper requests labeled by their target
  of origin. Price the work to complete each origin separately.
- **Joint:** combine equal outstanding values across origins as they arise.
  Charge the common obligation once in the estimate. Record when this
  affects a decision and when the shared value is actually used.

Use the same target order families, arithmetic, scalar cost rules, candidate
slots, seeds, work limits, final merge opportunities and placement budget.
The states can diverge; neither arm sees the other's choices. Both may merge
identical completed expressions at finalization. Retain a legal unmerged
schedule if merging raises pressure. Report costs before and after merging.

Finish only if every target has appeared and every remaining live input
comes from a real start slot. No circular supply or reading before
definition. Starting values occupy registers when needed. Charge every
actual write, including support, completion and rematerialization. Check
physical placement and exact forward replay with the unmodified
[verifier](../../src/verifier.py). Read operands before overwriting a
destination. Count transient target hits. Require positive bounded integer
results and exact division. A forecast or an unscheduled graph cannot win.

## Blind comparison

Freeze the ordered input, reference digests, separate scorer, source,
settings and accounting before execution. Only opaque IDs and puzzle
constraints enter the constructor. No labels, answer lengths, solution
files, tuning on panel outcomes or fallback to a stored program. Seal both
arms and all seeds before scoring. Keep private data out of this repository.

The full references total **135,665 instructions** for a weaker historical
portfolio and **123,592** for the current one. A challenge has a weak minus
current difference of at least two. This establishes room against the
weaker reference only.

- From 1,000 puzzles, exclude the union of 54 prior study IDs and 34
  reserved priority IDs (5 overlap). No new tuning IDs. The 917 eligible
  puzzles are fresh for this method, not claimed globally unseen.
- Sort by maximum target bit length, breaking ties by a fixed salted
  SHA-256 of the full ID. Use zero-based tercile `floor(3*i/917)` at
  zero-based sorted position `i`. Take the first six qualifying challenges
  per tercile by the same digest.
- Select two controls per tercile from differences of at most one. Match
  challenge ranks 1 then 4 without replacement by absolute bit-length
  difference, then absolute target-count difference, then digest. Report
  equal and one-instruction controls separately. The salt, mapping and
  lengths remain with the scorer.
- Cycle through terciles in order for each challenge rank, then each
  control rank. The first three puzzles are the **counted pilot**, one
  first-ranked challenge from each tercile. The other 21 are a separate
  block. Do not tune between blocks or count pilot puzzles twice.

Loose ceiling = sum of reference writes minus distinct non-start targets
per puzzle. This is not a prediction or evidence of an improvement.

| Panel | Puzzles | Against weak | Against current |
| --- | ---: | ---: | ---: |
| Challenges | 18 | 1,872 | 1,659 |
| Controls | 6 | 367 | 362 |
| Combined | 24 | 2,239 | 2,021 |

## Execution order and limits

Use decimal seeds **104729, 130363, 155921**, in order. For each pair,
independent runs first if zero-based puzzle ordinal plus zero-based seed
index is even; otherwise joint runs first. One A/A check repeats **both**
arms on the first pilot puzzle and first seed in the same process. Clear
state and rebuild the common index. Require exact agreement of non-timing
digests and counters, including index, ordered decisions, tape and
verification. Charge the repeat separately. It is not a fourth seed.

| Scope | Upper limit |
| --- | --- |
| One common start index per puzzle | 1,048,576 arithmetic probes; 32,768 entries |
| One arm, one puzzle, one seed | 64 states × 32 slots × 320 rounds = 655,360 alternatives |
| Each alternative | 4 writes and 16 bounded index probes |
| Finalization per arm-seed trial | 8 tapes, 2 placement orders per tape |
| Full tape | 384 writes including completion; 16 probes per completion write |
| One complete pass including A/A | 146 arm-seed trials, 95,682,560 alternatives, 25 index builds, 1,168 final tapes |

Count duplicates and rejections. Bound inner work and report unused slots,
truncation, exhausted paths and missing work. Bill a separate independent
reproduction at the same limits. No automatic retries or extra seeds.

## Checks and stop conditions

Before device work, check runner isolation and priority, deadlines,
heartbeat handling, cleanup, input integrity, field widths and kernel
interfaces. Fail closed on unsupported inputs, including invalid or Boolean
integers, empty or oversized starts, values outside `1..limit`, a limit
outside unsigned 64-bit range, more than 32 distinct targets or a register
count outside 1–48. Do not silently drop a row.

Before any panel search, require a planted saving from prospective sharing
that survives identical final merging in both arms, and a no-sharing
control. Test duplicate starts, all-start targets, aliasing and overwritten
inputs, transient targets, cycles, missing operands, inexact division,
nonpositive results, overshoot and overflow. Test both live cuts and
placement at 48 versus 49, including equal values with distinct labels.

Use one exclusively reserved, display-inactive RTX 2070. Check index,
PCI address, model and device identity before CUDA; mask to its UUID
and confirm one matching device in the child. One low-priority,
single-thread host driver, separate watchdog and single-thread verifier.
No CPU search. Log UTC and monotonic time, preflight, progress, device
readings, attributed memory and post-release absence on every block.

- Bound native preparation to six self-contained units, each at most
  8 KiB expanded source and two kernels. Compile serially for `sm_75`;
  require native output at most 2 MiB per unit. No alternate flags, PTX
  fallback or retry. Record before/after markers for each setup call.
  Only completed stages advance progress. Stop at 6 s in one call, 30 s
  total setup or 12 s without a worker heartbeat. No synthetic heartbeat.
- Start at no more than 7.7% paced duty; cap sustained job duty at 40%
  and synchronized operations at 80 ms. Pause at 110 W, 68% GPU use,
  65% memory activity, 1,600 MiB attributed or free memory below
  4,550 MiB preflight / 3,276 MiB during a run.
- Stop at 155 W, above 2,048 MiB attributed, below 2,560 MiB free,
  12 s persistent pressure, failed monitoring, identity mismatch, driver
  error or failed check. Log temperature without software thermal cutoffs.
  Do not change device settings. Terminate only the owned process group
  and verify release before handoff.
- Pilot cap: 300 s including setup, controls, the first three puzzles at
  full settings, both A/A trials and shutdown. Stop if neither arm
  completes any pilot puzzle, or on any failed check. Otherwise pause
  for review. Continue only if roughly twice the measured projection
  plus shutdown and a complete reproduction fit. Separate ceilings of
  7,200 guarded seconds for the original and independent passes, both
  subject to the shared wall deadline. No simultaneous jobs.

## Scoring and decision

Replay every placed return. For each arm, report success on the first
seed and on any of the three (pass@1 and pass@3), paired results by seed,
verified lengths and gaps to both references, and savings including zeros.
A completed search without a valid return is not a win. A missing trial,
timeout or broken check is unmeasured, not a zero. Include work, actual
sharing, pressure, merge effects, coverage, first losses, controls, failures,
timings and resource extrema. Keep pilot, A/A and reproduction costs clear.

A puzzle is completed if at least one of three seeds yields a valid return.
Count each puzzle only once. Advance the joint method only if **all** hold:

1. Complete at least 16 of 18 challenges and 5 of 6 controls.
2. Beat the weak reference on at least four distinct challenges and on
   at least two more challenges than independent.
3. Reach current length plus one or better on at least two challenges,
   including at least one in the middle or highest tercile.
4. Confirm real cross-origin sharing, no invalid returns, complete work
   and independent reproduction.

These are spending criteria, not evidence of general superiority. Regardless
of that decision, independently confirm every strict current reduction from
either arm, individually and in a full scratch file. Preserve original
bytes on ties and failures and retain credits. Require all 1,000 valid
puzzles, all 26,902 targets, at most 48 live registers, zero errors and no
longer rows. Only a verified full total below 123,592 improves the current
portfolio. No submission, deployment or merge is part of this protocol.
