# gcg_slowcool — grand-canonical slow-cooling annealer (vendored)

Unmodified engine from fleongg's Kaggle dataset
[Santa 2026 Slow Cooling: Engine and Programs](https://www.kaggle.com/datasets/fleongg/santa-2026-slow-cooling-engine-and-programs),
Apache License 2.0 (see `LICENSE`). Credit: fleongg (fle3n).

It anneals the value set of a program: values are added and removed jointly under a cooled fugacity,
with near-miss rebuild moves and a 48-register scheduler. `anneal.cfg` is the from-scratch cooling,
`reheat.cfg` the short reheat of an incumbent. `kaggle_ops/frontier_loop.py` runs it with `reheat.cfg`.

    make
    ./gcg --puzzles data/puzzles.csv --best base.csv --jobs jobs.txt --threads 4 \
          --secs 300 --cyc 300 --rb 0.5 --keep best --cfg reheat.cfg --out out.txt

`jobs.txt`: blocks `J <id> <seconds> <seed> <n>` followed by `n` lines `<op> <a> <b> <d>`.
Output: blocks `R <id> <start length> <new length>` followed by the program.
`GC_CHECK=1` cross-checks the fast data structures; every result line must end with `miss 0`.
