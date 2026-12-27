# Joint affine window screen

This research prototype tests whether changing several shared intermediates together can preserve every observed output while removing an instruction. It is a bounded structural search, not a new portfolio or a proof of optimality.

## Historical result

On a previously verified 123,687-instruction reference, 530 of 997 inspected IDs had eligible structure. The selection reserved two historical controls (`0098`, `0105`) and excluded `0051` because this graph representation assumes unique produced values. Four priority IDs came first. The remaining slots rotated among peak register strata using region count, anchor count and a deterministic ID hash.

| Matched screen | Recorded result |
| --- | ---: |
| IDs at peak ≤39 / 40–47 / 48 | 6 / 10 / 8 |
| Regions with 3 / 4 / 5 helpers | 418 / 188 / 82 |
| No remaining free direction | 235 |
| Unsafe external dependency | 2 |
| Compared across all three arms | 451 |
| Unique ID and boundary signatures | 277 |
| Strict candidate graphs or allocation attempts | 0 |

The fixed-helper control reconstructed the old tuple 58 times, always without saving a write. The other 393 did not fit its one-step menu. The existing width-20 window rewriter returned no strict replacement. The joint arm found no nonzero tuple in the same safe-value and single-operation menu. No arm timed out. The 451 comparisons are not independent trials. The historical worker took 42.10 seconds including a 7.49-second build; its first 676 regions took 31.12 seconds. These are prior measurements, not timings of this packaging.

`solve.py` includes a planted seven-write program. It shortened to six in the joint arm and four with the existing rewriter. An extra reader removed the free direction. Neither result demonstrates a method advantage. Two historical programs were checked only for region extraction.

## Reproduction on an isolated CPU worker

Use a disposable Linux environment with four available CPU cores, Python 3.11 or newer, a C++20-capable `g++` and the repository checkout. There are no cloud operations. Do not use optimized Python (`-O`): the controls and replay rely on assertions.

Prepare the four files in one private input directory, matching `fixtures.py`:

- `puzzles.csv`: the official puzzles.
- `reference.csv`: the exact verified reference, not a refreshed portfolio.
- `previous.csv`: the earlier 123,757-instruction portfolio; only the two historical controls are extracted.
- `family.json`: an ID-to-family map serialized in the original metadata order with `json.dumps(mapping, indent=1)` and a trailing newline. Family labels are diagnostic only.

The reference retains programs from [goodpjw2008](https://www.kaggle.com/code/goodpjw2008/santa-2026-gap-guided-gpu-rebuild-lb-123-757) and [ozertuu v335](https://www.kaggle.com/datasets/ozertuu/santa-2026-sota-portfolio-programs/versions/335), both identified as Apache 2.0, alongside own programs. Retain all upstream credits and licenses. No data, external implementations or portfolio rows are distributed here.

```sh
python -B kaggle_ops/wave62_joint/supervise.py private-inputs
python -B kaggle_ops/wave62_joint/audit.py private-inputs
```

The supervisor refuses existing output directories. Both commands accept `--out`; the default is `runs/wave62_joint`. Keep the output directory private. The supervisor builds the repository's own rewriter in a temporary directory, runs synthetic controls, freezes at most 24 IDs with 32 regions per ID, then runs four independent processes. It bounds the whole worker below 600 seconds and each arm at three seconds per region, with a counted pilot and projection stop. The audit checks recorded source and input hashes, controls, arm counts, coverage and any verified strict rows. It writes a complete scratch portfolio only when an arm finds a verified shorter program. It never updates a store or submits.
