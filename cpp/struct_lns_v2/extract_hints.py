#!/usr/bin/env python3
"""Clean-room structural hint extractor & 60-puzzle pilot cohort builder for Struct-LNS v2.

Lightweight single-threaded Python pre-pass:
  1. Selects the 60-puzzle pilot cohort (20 hardest shared with missing hubs,
     20 hardest multiplicative, 20 hardest 46-60b mixed missing >=2 high-MDL hubs).
  2. Extracts high-MDL hubs (multi-scale LLL SDA-ACD, GCD, CF, isqrt, quotient-graph
     splitting, shifted-hub refinement), candidate degree-2 atoms/monomials, and
     smooth/shifted prime bases + rational ratios into a compact JSON file for
     cpp/struct_lns_v2 (--hints-json).
"""

from __future__ import annotations

import csv
import json
import math
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

WORKSPACE_ROOT = Path("/home/cataluna84/Documents/Workspace/santa_2026_kaggle")
sys.path.insert(0, str(WORKSPACE_ROOT))
sys.path.insert(0, str(WORKSPACE_ROOT / "src/structure"))

from forensics import full_factor
from mult_decoder import best_smooth_shift, build_mult_atom_decoder
from shared_decoder import discover_mdl_hubs, extract_shared_atoms, mdl_score_divisor
from src.verifier import load_puzzles, verify_program

csv.field_size_limit(16 * 1024 * 1024)


def prog_values(pz, prog) -> set[int]:
    regs = list(pz.starting_values) + [0] * (pz.registers - len(pz.starting_values))
    vset = set(pz.starting_values)
    for op, i, j, d in prog:
        a, b = regs[i], regs[j]
        if op == "+":
            v = a + b
        elif op == "-":
            v = a - b
        elif op == "*":
            v = a * b
        else:
            v = a // b
        regs[d] = v
        vset.add(v)
    return vset


def classify_hub_presence(vset: set[int], d: int) -> str:
    if d in vset:
        return "exact"
    tol = max(1024, d >> 10)
    for v in vset:
        if abs(v - d) <= tol:
            return "near"
        for k in (2, 3, 4, 5, 6, 8):
            if abs(v - d * k) <= tol * k:
                return "near_mul"
            if d >= k * 32 and abs(v * k - d) <= tol:
                return "near_div"
    return "absent"


def extract_rich_hints_for_puzzle(pid: str, pz, prog) -> dict[str, Any]:
    T = list(pz.targets)
    vset = prog_values(pz, prog)

    # 1. Expanded multi-scale LLL + GCD + CF + isqrt + quotient-graph hub discovery
    raw_hubs = discover_mdl_hubs(T, seed=42, n_lll_trials=160, min_mdl=12.0)

    # 2. Extract candidate shared atoms & degree-2 monomials
    atom_info = extract_shared_atoms(T, raw_hubs)
    atoms = [int(a) for a in atom_info.get("atoms", []) if 16 <= int(a) <= pz.value_limit]

    # Add atom monomials and pairwise ratios/quotients of top hubs into hub pool
    extra_cands: set[int] = set()
    for i, a in enumerate(atoms):
        extra_cands.add(a)
        for j in range(i, len(atoms)):
            m = a * atoms[j]
            if 16 <= m <= pz.value_limit:
                extra_cands.add(m)

    top_ds = [d for _, d, _ in raw_hubs[:30]]
    for i in range(len(top_ds)):
        d1 = top_ds[i]
        for k in (2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 15, 16, 18, 20, 24, 25, 28, 30, 32):
            if d1 % k == 0 and d1 // k >= 32:
                extra_cands.add(d1 // k)
        for j in range(i + 1, len(top_ds)):
            g = math.gcd(d1, top_ds[j])
            if g >= 32:
                extra_cands.add(g)

    seen_d = {d for _, d, _ in raw_hubs}
    merged_hubs = list(raw_hubs)
    for d in extra_cands:
        if d in seen_d:
            continue
        sc, hits = mdl_score_divisor(T, d)
        if sc >= 11.0 and len(hits) >= 2:
            merged_hubs.append((sc, d, hits))
            seen_d.add(d)

    merged_hubs.sort(key=lambda x: x[0], reverse=True)

    # Deduplicate near-identical hubs (keep top 48 diverse hubs, prioritizing absent & high-MDL)
    hub_entries = []
    for sc, d, hits in merged_hubs:
        if d < 16 or d > pz.value_limit:
            continue
        status = classify_hub_presence(vset, d)
        hub_entries.append({
            "d": int(d),
            "mdl": round(float(sc), 2),
            "status": status,
            "targets": [int(i) for i, _, _ in hits],
        })
        if len(hub_entries) >= 48:
            break

    # 3. Multiplicative smooth/shifted prime basis extraction
    mdec = build_mult_atom_decoder(T, list(pz.starting_values), max_c=48, B_smooth=4096)
    basis_primes: Counter[int] = Counter()
    for cnt, pr in mdec.get("top_atoms", []):
        if 2 <= pr <= pz.value_limit:
            basis_primes[int(pr)] += int(cnt) * 3

    for t in T:
        c, cof, fac = best_smooth_shift(t, max_c=32, B=4096)
        if cof == 1:
            for pr in fac:
                basis_primes[int(pr)] += 1

    # Also add prime factors of pairwise GCDs
    for i in range(len(T)):
        for j in range(i + 1, len(T)):
            g = math.gcd(T[i], T[j])
            if g > 1 and g < 10**14:
                for pr in full_factor(g):
                    if 2 <= pr <= pz.value_limit:
                        basis_primes[int(pr)] += 1

    top_basis = [int(p) for p, _ in basis_primes.most_common(24)]

    return {
        "id": pid,
        "init_ops": len(prog),
        "atoms": atoms[:6],
        "basis_primes": top_basis,
        "hubs": hub_entries,
    }


def main() -> None:
    t0 = time.perf_counter()
    puzzles = load_puzzles(WORKSPACE_ROOT / "data/puzzles.csv")
    meta = json.loads((WORKSPACE_ROOT / "benchmarks/scored_metadata.json").read_text())["puzzles"]

    cur: dict[str, list] = {}
    with (WORKSPACE_ROOT / "submissions/cleanroom_wave8_current.csv").open("r", encoding="utf-8") as f:
        r = csv.reader(f)
        next(r)
        for row in r:
            cur[row[0]] = json.loads(row[1])

    # 1. Select 20 hardest shared with >=1 missing high-MDL hub (incl. scored_0383, scored_0162)
    sh_cands = sorted(
        [(len(cur[pid]), pid) for pid, m in meta.items() if m["predicted_family"] == "shared"],
        reverse=True,
    )
    shared_20: list[str] = []
    for ops, pid in sh_cands[:40]:
        pz = puzzles[pid]
        vset = prog_values(pz, cur[pid])
        hubs = discover_mdl_hubs(pz.targets, seed=42, n_lll_trials=60, min_mdl=15.0)
        n_miss = sum(1 for sc, d, _ in hubs[:15] if classify_hub_presence(vset, d) != "exact")
        if n_miss >= 1:
            shared_20.append(pid)
        if len(shared_20) == 20:
            break
    assert "scored_0383" in shared_20 and "scored_0162" in shared_20

    # 2. Select 20 hardest multiplicative puzzles by ops (incl. scored_0477)
    mu_cands = sorted(
        [(len(cur[pid]), pid) for pid, m in meta.items() if m["predicted_family"] == "multiplicative"],
        reverse=True,
    )
    mult_20: list[str] = [pid for _, pid in mu_cands[:20]]
    assert "scored_0477" in mult_20

    # 3. Select 20 hardest 46-60b mixed puzzles missing >=2 truly-absent high-MDL hubs (incl. scored_0263)
    mix_cands = sorted(
        [
            (len(cur[pid]), max(t.bit_length() for t in puzzles[pid].targets), pid)
            for pid, m in meta.items()
            if m["predicted_family"] == "mixed" and max(t.bit_length() for t in puzzles[pid].targets) >= 46
        ],
        reverse=True,
    )
    mixed_20: list[str] = []
    for ops, mb, pid in mix_cands[:80]:
        pz = puzzles[pid]
        vset = prog_values(pz, cur[pid])
        hubs = discover_mdl_hubs(pz.targets, seed=42, n_lll_trials=60, min_mdl=15.0)
        n_abs = sum(1 for sc, d, _ in hubs[:15] if classify_hub_presence(vset, d) == "absent")
        if n_abs >= 2:
            mixed_20.append(pid)
        if len(mixed_20) == 20:
            break
    assert "scored_0263" in mixed_20

    all_60 = shared_20 + mult_20 + mixed_20
    assert len(all_60) == 60 and len(set(all_60)) == 60

    out_dir = WORKSPACE_ROOT / "runs/struct_lns_v2_pilot60"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Save cohort manifest
    cohort = {
        "baseline_csv": "submissions/cleanroom_wave8_current.csv",
        "baseline_total_1000": sum(len(p) for p in cur.values()),
        "shared": shared_20,
        "multiplicative": mult_20,
        "mixed": mixed_20,
        "all_ids": all_60,
        "ops_by_family": {
            "shared": sum(len(cur[p]) for p in shared_20),
            "multiplicative": sum(len(cur[p]) for p in mult_20),
            "mixed": sum(len(cur[p]) for p in mixed_20),
            "total": sum(len(cur[p]) for p in all_60),
        },
    }
    (out_dir / "cohort_60.json").write_text(json.dumps(cohort, indent=2) + "\n", encoding="utf-8")

    # Extract rich hints for all 60 puzzles
    hints_map: dict[str, Any] = {}
    for pid in all_60:
        hints_map[pid] = extract_rich_hints_for_puzzle(pid, puzzles[pid], cur[pid])

    (out_dir / "pilot60_hints.json").write_text(json.dumps(hints_map, separators=(",", ":")) + "\n", encoding="utf-8")

    elapsed = time.perf_counter() - t0
    print(f"Built 60-puzzle cohort & hints in {elapsed:.1f}s")
    print(f"Cohort baseline ops: {cohort['ops_by_family']}")
    print(f"  shared (20): {shared_20}")
    print(f"  mult   (20): {mult_20}")
    print(f"  mixed  (20): {mixed_20}")
    n_abs_tot = sum(sum(1 for h in hints_map[p]["hubs"] if h["status"] == "absent") for p in all_60)
    print(f"Total hints hubs: {sum(len(hints_map[p]['hubs']) for p in all_60)} ({n_abs_tot} truly absent)")


if __name__ == "__main__":
    main()
