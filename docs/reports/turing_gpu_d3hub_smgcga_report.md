# Turing GPU Searches: `d3hub`, `cone_hub_lns`, `sm_gcga_gpu` and `gpu_basisbeam`

Four CUDA searches were built for one Turing GPU (`sm_75`, RTX 2070 or T4). **They saved 11 ops between them.** `d3hub` found 10 and `cone_hub_lns` found 1. The SM-GCGA annealer improved none of its 64 puzzles, and BasisBeam improved none of its 12.

They are kept because `d3hub` and `cone_hub_lns` did find programs that other searches missed, and because the negative results show what not to repeat.

| Search | Folder | Puzzles searched | Ops saved | Outcome |
|---|---|---|---:|---|
| Distance-3 hub search | `cuda/d3hub_gpu/` | Clean-room set, plus 12 from the public-derived set | 10 | Small gains on mid-sized values, none at 59–60 bits |
| Cone and hub-group rebuild | `cuda/cone_hub_lns/` | 17 clean-room, 35 public-derived | 1 | One win |
| SM-GCGA annealer | `cuda/sm_gcga_gpu/` | 64 public-derived | 0 | Correct and fast, but no gain |
| BasisBeam | `cuda/gpu_basisbeam/` | 12 | 0 | Cold programs were 42% longer than ours |

"Public-derived" means a separate program set that starts from solutions other competitors shared publicly. Results from it are never mixed into the clean-room set.

## `d3hub`: exact distance-3 hub search

It removes several targets and the values only they use, then looks for shared values ("hubs") that rebuild them in fewer steps.

- A dense hash table holds every value reachable within two steps of the surviving values.
- Working backwards from each target gives exact answers up to five steps, and a budgeted search covers six.
- Candidate hubs are scored by how many steps they save across all removed targets.
- One source file builds for the GPU and as a CPU reference. All 170 comparisons between the two matched.

Its 10 steps on the clean-room set came from three runs:

| Run | Steps saved | Puzzles |
|---|---:|---:|
| First | 5 | 4 (one found by a CPU scan) |
| Second | 4 | 3 |
| Third | 1 | 1 |

The third run shortened 7 of its 24 puzzles. Another search did as well or better on three of them. Three more needed over 48 registers until a register scheduler fitted them, so they are not counted here.

Puzzle size matters. In the first two runs, 6 of the 12 puzzles with values of 52–55 bits improved, and none at 59–60 bits did. The 12 public-derived puzzles gave no gains; the largest table there held 18.7 million values.

The loader drops repeated values. A shorter "over 48 registers" result can therefore be the starting program with duplicates removed, not a new find.

## `cone_hub_lns`: cone and hub-group rebuild

It destroys a connected group of targets with everything only they use, and rebuilds them jointly from a GPU table of short derivations. A second move removes a cluster of 8–14 hubs and searches for a replacement group.

- It saved one step on `scored_0257` (194 to 193), out of 17 clean-room puzzles.
- It saved nothing on 35 public-derived puzzles.
- On a synthetic check, a 43-step program padded to 49 steps came back down to 38 in 1.4 seconds.
- The hub-group move is weak. It recovered 2 of 61 planted hubs and produced no wins.

## `sm_gcga_gpu`: annealing on the value set

Each GPU thread block anneals one whole program, held as a set of distinct values with one recipe each. Replicas run at 16 temperatures and swap between them. All moves are applied and checked on the GPU, and the host verifies every program before accepting it.

| Measure | Result |
|---|---|
| Puzzles improved | **0 of 64** (24 on an RTX 2070 for 130 s each, 40 on T4s for 152 s each) |
| Proposed moves | 42.6 billion, about 4.4–4.8 million per second |
| Final states that failed the checks | 0 |
| States replayed on the CPU | 8,064, with no mismatch |
| Planted waste recovered | 4 of 4 programs padded with 8 extra steps |

This is one seed per puzzle, so it does not prove that no gain exists. The coldest replicas still held 59–92% of the starting values, so the search mostly stayed close to where it began.

The first kernel accepted none of 220,920 rewrites because it miscounted live registers. The version here is the rewrite.

**Where this code comes from.** The code is original and contains no third-party code. It is not isolated clean-room work, though: a third-party scheduler was open while it was being written, public solvers use the same general idea of annealing a value set, and it ran on public-derived programs. Label its output `public_derived` unless it is rerun from clean-room inputs and reviewed.

## `gpu_basisbeam`: growing a shared basis

It grows one pool of values from nothing, or from part of an existing program, and picks each new value by how many targets it brings closer.

It won on none of the 12 puzzles in either mode. From nothing, it needed 3,718 steps where our clean-room programs use 2,615.

## Checking a candidate set

`src/gate_eval.py` compares a candidate CSV with its parent. It rejects the set if any program is invalid, any puzzle got longer, any program changed without getting shorter, or any changed row lacks a matching lineage record. With a file of public programs it also rejects `cleanroom` rows that match one.

```bash
python -m src.gate_eval --parent parent.csv --candidate new.csv --lineage new.lineage.csv --require-cleanroom
```

## Running the searches

```bash
make -C cuda/d3hub_gpu
python cuda/d3hub_gpu/run_d3hub.py --puzzles data/puzzles.csv --init programs.csv --ids scored_0257 --out wins.csv --seconds 150

make -C cuda/cone_hub_lns
python cuda/cone_hub_lns/gpu_cone_hub_lns.py --init-csv programs.csv --ids scored_0257 --workdir runs/cone --tag s1

python cuda/sm_gcga_gpu/sm_gcga.py --puzzles data/puzzles.csv --init programs.csv --ids scored_0257 --out wins.csv

make -C cuda/gpu_basisbeam
python cuda/gpu_basisbeam/basisbeam_driver.py --ids scored_0257 --mode cold --backend gpu
```

`d3hub` takes `--gpu N`, or `--cpu` to run the CPU reference. The other three choose the GPU and lock file from the environment variables listed in `cuda/gpu_common/rtx_harness.py`. The working directory given to `cone_hub_lns` must exist.

## What has been checked

- The results above come from GPU runs made before this code was tidied for publication.
- The tidying changed the command lines, the device settings and some names. **The published versions have been compiled for `sm_75` but not rerun on a GPU.**
- The CPU tests cover the `d3hub` CPU reference, the SM-GCGA host code against a stand-in device, BasisBeam's CPU mode, and the candidate check.

```bash
python -m unittest tests.test_gpu_engines_cpu tests.test_gate_eval
make -C cuda/gpu_basisbeam test
```
