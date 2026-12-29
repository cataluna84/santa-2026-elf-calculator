# Running the matched recovery screen

See the preregistered [comparison](PLAN.md). This code consumes **only** an approved predecessor pack. It does not read or modify a current submission. It is not a portfolio scorer. The device code and Python packing/validation are original, with the guarded CUDA driver adapted from the earlier [closure experiment](https://github.com/cataluna84/santa-2026-elf-calculator/pull/9). No external program is a source of solver code.

## Search and accounting

1. Decode each verified predecessor on the device. Collapse equal values to their first definition, counting repeated outputs. All other graphs use actual value identities, not register names. The bounded representation supports 48 slots, 512 distinct values including starts, 512 targets and up to 4,096 original writes. Unsupported input or index overflow fails the block.
2. Use shared nodes with two or more consuming instructions. Sample their topological order evenly, up to 16/10/6 sites at widths 4/12/24. Traverse adjacent producers and consumers, alternating the direction of priority. Stop at the requested size or the component boundary. Neither arm can draw a new site.
3. Freeze four successive reference graphs per site, retaining 0, 1/4, 1/2, 3/4 of the cut in original order, rounded down. These references generate offers, not free roots. Derive reachable values forward from starts. Walk unmet targets backward. Rotate priority among targets, cut nodes and other blocked prerequisites, requesting up to 24 nodes per graph.
4. For each numeric signature, store one early witness in a device-only arithmetic index. Index construction is separate from policy scoring: for `n` distinct values, at most `6n²` forward and `6n²` inverse indices, one additional inverse probe per absent admissible signature, 2²¹ table slots, ≤128 linear probes per key. The forward index considers unordered operand pairs with six orientations. Each demand graph consults at most `24 × 6n` index entries. Each rooted match goes into a deterministic 16-entry reservoir per family, ordered by mixed index bits then raw index, **not by candidate quality**. A shared-seed fork uses just one other request from the endpoints of the index range for that seed. Misses, index contacts, demand truncation and materialized offers are distinguished. There is no exhaustive multi-write join.
5. Round-robin families (one instruction, seed then output, three-step chain, shared seed then two outputs) fill two batches in each reference graph. Freeze the resulting instructions before either arm, including repeated offers. Reserve explicit single-instruction repairs for that quarter of the cut. Up to 16 leg slots per batch including reserved capacity, eight batches and 128 alternative slots per site. A length `k` offer spends `k` alternatives on **both** arms. Greedy sees each leg separately from the same state; coordinated sees each prefix independently. A three-leg offer therefore costs three actual singleton writes for greedy and six prefix writes for coordinated. Debit **both** budgets the larger triangular charge, including duplicates and failures. Each repair costs one alternative and one write even if skipped. The hard per-arm limits are 4,096 alternatives and 8,192 debited writes per ID. Counts of actual proposed instructions are also reported.
6. Replay only rooted, nonduplicate instructions. A progress step must make a currently needed old value reachable. Both arms rank immediate progress by cost of the pruned graph including unpaid original obligations, then targets covered, then needed nodes reached, then stream order. No future offer is consulted. Permit at most one provisional write of debt. Buy at most one winning alternative per batch, then explicitly offer the quarter's original repairs after each pair of batches. Missing or obsolete old results are not forced. No forecast is a return.
7. Prune backward from all targets. Charge every surviving write, including new support, and require real coverage and a strict length reduction. Try up to three deterministic dependency orders with last-use register reuse: original order with corrected dependencies, then forward and reverse target order. Replay **every** successfully placed program in the unmodified verifier. Invalid output aborts the block. Store all paired outcomes, checks, private instructions and timing locally. A case with no eligible site remains in the denominator. For each arm count at most one recovery per ID, with its largest verified saving.

## Isolated execution

Linux, Python 3.12+ with standard library, NVRTC with compute_75 support, NVIDIA driver and `nvidia-smi`. Only a single display-inactive 8 GiB RTX 2070 at index 0 and PCI `0000:01:00.0` passes this guard. **Do not run without an exclusive device reservation, signed-off work budget and a release check after every job.** No CPU fallback. Preparation uses a single low-priority host thread. The watchdog is independent. Never combine the blocks, run another block on failure, or reuse a measured directory.

An input directory contains exactly `manifest.json`, `predecessors.csv` (`id,program`) and `puzzles.csv` (`id,starting_values,targets,value_limit,registers`). CSV order must match ascending unique IDs. Cells are compact JSON for programs and JSON arrays for starts and targets. The manifest has `schema: precursors-v1`, `count`, `files` mapping both CSV names to SHA-256 and `parents` in order with `id` and `sha256` of the compact UTF-8 program cell, no newline. Keep the directory and all three files private and read-only. Supply an independently recorded manifest digest. Do not place outcomes, old results, successors, traces, current programs or other source code in the runtime. These precautions are not an OS security boundary.

From a clean source root with the pinned verifier, use fresh absolute paths in a private working area outside the checkout. The source signature is the SHA-256 of the concatenated lowercase hex file digests, in name order.

```sh
umask 077
mkdir "$RUNTIME" "$RUN"
install -m 400 kaggle_ops/coordinated_rebuild/{driver.py,guard.py,rebuild.cu,run.py} src/verifier.py "$RUNTIME/"
chmod 500 "$RUNTIME"
SOURCE=$(python3 -IB -c 'from pathlib import Path; import sys,hashlib; h=lambda x: hashlib.sha256(x).hexdigest(); print(h("".join(h(p.read_bytes()) for p in sorted(Path(sys.argv[1]).iterdir())).encode()))' "$RUNTIME")
```

Use Bash for brace expansion. Set `SANTA_NVRTC` if the library is not on the default path. Set `PHASE`, `PACK`, `MANIFEST`, `SECONDS_CAP` and the absolute ISO-8601 `STOP_UTC` before each separately cleared invocation. Run only from the isolated runtime with `SOURCE` checked against the preregistration.

```sh
cd "$RUNTIME"
nice -n 15 python3 -IBu "$RUNTIME/guard.py" "$RUN/$PHASE" "$PACK" "$MANIFEST" \
    "$PHASE" "$SECONDS_CAP" "$STOP_UTC" "$SOURCE"
```

`pilot` runs synthetic controls first, then ordinals 0–2 of the 36-case development pack, within 180 s. A failed control stops before historical search. `development` uses only ordinals 3–35 of that same pack after successful pilot review. `evaluation` is a separately gated single run on the disjoint 18-case pack after freezing sources and settings. Project from the counted pilot at the same concurrency; cap a block at about twice the projection plus setup and shutdown headroom. Reserve the full replay and closeout costs separately. A new independent pass requires a clean source and another exclusive handoff.

Review `guard.jsonl` for a zero exit, post-release absence and resource extrema. `sealed.json` records the hashes of every case, the launch log, any controls and measured costs. Check every digest before comparing outcomes. The files are private: share only aggregate metrics and vetted evidence. Failure, timeout, incomplete work, missing telemetry or an invalid replay is not a negative measurement or a win.
