# Coordinated versus greedy rebuilding

Can two new prerequisite values unlock a shorter program when neither
justifies its cost alone? In [the earlier closure study](https://github.com/cataluna84/santa-2026-elf-calculator/pull/9),
adding one affordable substitute never unlocked another old value. This
comparison changes what can be bought together. It does not claim an
improvement to the current portfolio.

## Paired test

Start from the same historical predecessor in both arms. Remove regions of
4, 12 and 24 writes where possible. Recompute which values can be derived
from the given inputs. Use the same damage sites, deterministic proposal
stream, arithmetic rules and work limits in both arms.

- **Greedy:** accept a single useful purchase on its immediate effect.
- **Coordinated:** allow a jointly useful bundle even when the first member
  alone unlocks nothing.

Both can buy again within budget. Require every target, including transient
hits. Recompute reachability after purchases; a cycle cannot supply its own
inputs. Allow obsolete intermediate results to disappear. After pruning,
charge every retained write and every prerequisite. Replacing two writes
with two is a tie. Require a concrete schedule within 48 live registers and
strict replay under the [unchanged verifier](../../src/verifier.py).

Before historical search, require a planted reduction available only to the
coordinated arm. Reject unpaid support, unsupported cycles, invalid arithmetic
and a missing target. These checks cannot count as recoveries.

## Scope and limits

- Develop on 36 predecessors. Count the first three as the timing pilot.
  Freeze the implementation, runner, ordered inputs, parent hashes, settings
  and budgets before one evaluation on the other 18 IDs. The split has been
  studied before; this is blinded execution, not a pristine holdout.
- Supply only predecessor programs and corresponding puzzles. Do not expose
  successors, successor lengths, outcome traces or current solutions to the
  search. Seal both arms' outputs before evaluation review. The private
  inputs are not distributed.
- Per ID per arm, cap work at 4,096 alternatives and 8,192 proposed writes,
  including duplicates and rejections. A complete 54-ID paired pass allows
  at most 442,368 alternatives and 884,736 proposed writes. Report consumed
  work, truncation, missing cases and failures, not just successful returns.
- Use one protected RTX 2070 at a time, a single low-priority host driver
  and an independent watchdog. Size the remaining work from the pilot,
  allowing roughly twice the projection and reserving time for shutdown.
  No CPU search, partial comparisons or blind retries.

## Decision

One recovery means at least one independently verified program strictly
shorter than that ID's predecessor. Count each ID at most once per arm.
Report paired differences, the reduction distribution including zeroes,
and first losses from damage through generation, payment, target coverage,
placement and verification.

Advance only if the coordinated arm recovers **at least 2 of 18** evaluation
IDs and **at least one more ID than greedy**, with no invalid returns, a
complete comparison and independent reproduction. Reject the approach on a
completed failure. Report incomplete measurements as inconclusive. A pass
would justify a separate current-portfolio experiment, not a score gain or
proof of general superiority.
