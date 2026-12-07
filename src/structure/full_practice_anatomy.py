"""Systematic anatomy of all 200 practice puzzles across all families."""
from __future__ import annotations

import math
from collections import Counter, defaultdict
from pathlib import Path

from forensics import full_factor, load_puzzles
from systematics import cf_convergents, find_hub_moduli, signed_mod

DATA_DIR = Path("/home/cataluna84/Documents/Workspace/santa_2026_kaggle/data")


def is_binary_prefix_of(small: int, big: int) -> bool:
    """Check if `small` (or small+-1..3) is a bit-prefix (big >> k) of `big`."""
    if small <= 16 or small >= big:
        return False
    sb = small.bit_length()
    bb = big.bit_length()
    shift = bb - sb
    pref = big >> shift
    return abs(pref - small) <= 2


def analyze_all_shared(practice: list[dict]) -> None:
    print("================ ALL 51 SHARED PUZZLES: AUTOMATED ATOM & MONOMIAL RECOVERY ================")
    shared = [p for p in practice if p["family"] == "shared"]
    recovered_puzzles = 0
    total_targets = 0
    covered_by_hubs = 0
    prefix_hit_puzzles = 0
    atom_bits_all = []
    atom_counts = Counter()

    for p in shared:
        T = p["targets"]
        n = len(T)
        total_targets += n
        hubs = find_hub_moduli(T, max_q=100, max_p=2000, max_rel=5e-4)

        # Extract candidate atoms from:
        # (a) pairwise GCDs of hubs
        # (b) integer square roots of targets / hubs (since a^2 + c often appears!)
        # (c) quotients hub / atom
        cand_atoms = Counter()
        hub_vals = [M for M, _ in hubs[:20]]
        for i in range(len(hub_vals)):
            for j in range(i + 1, len(hub_vals)):
                g = math.gcd(hub_vals[i], hub_vals[j])
                if g >= 100:
                    cand_atoms[g] += 3
                    q1, q2 = hub_vals[i] // g, hub_vals[j] // g
                    if q1 >= 100:
                        cand_atoms[q1] += 2
                    if q2 >= 100:
                        cand_atoms[q2] += 2
        # Also test exact square roots of smallest targets and hubs (a^2 + small c!)
        for v in T[:10] + hub_vals[:10]:
            s = math.isqrt(v)
            for ds in (-1, 0, 1):
                a = s + ds
                if a >= 100 and abs(v - a * a) <= max(50000, v // 200):
                    cand_atoms[a] += 2

        # Also check pairwise GCDs of T[i] + c? No, check ratios M1/M2 ≈ a/b?
        # Even simpler: check which targets are covered by top hubs
        cov = set()
        for M, hits in hubs[:15]:
            for idx, q, r in hits:
                cov.add(idx)
        covered_by_hubs += len(cov)

        # Check for binary-prefix multipliers in hubs!
        has_prefix = False
        top_atoms = [a for a, _ in cand_atoms.most_common(8) if a.bit_length() <= 24]
        for M, hits in hubs[:10]:
            for _, q, _ in hits:
                if q >= 64:
                    # strip factors of 2, 3, 5
                    q0 = q
                    for pr in (2, 3, 5):
                        while q0 % pr == 0:
                            q0 //= pr
                    for a in top_atoms:
                        if is_binary_prefix_of(q0, a):
                            has_prefix = True
                            break
        if has_prefix:
            prefix_hit_puzzles += 1
        if len(cov) >= max(3, n // 3):
            recovered_puzzles += 1

    print(f"Shared puzzles with >=1/3 targets covered by quick CF hubs: {recovered_puzzles}/{len(shared)}")
    print(f"Total targets covered by quick CF hubs: {covered_by_hubs}/{total_targets} ({100*covered_by_hubs/total_targets:.1f}%)")
    print(f"Shared puzzles showing binary-prefix multipliers of candidate atoms: {prefix_hit_puzzles}/{len(shared)}")


def analyze_all_multiplicative(practice: list[dict]) -> None:
    print("\n================ ALL 40 MULTIPLICATIVE PUZZLES: HUB & FACTOR ANATOMY ================")
    mult = [p for p in practice if p["family"] == "multiplicative"]
    total_targets = 0
    cov_cf = 0
    exact_zero_div_puzzles = 0
    # Inspect practice_0001 and practice_0010 and practice_0170 deeper:
    # Wait: in practice_0001 we saw T[13] = 2176 * 19682, T[24] = 2176 * 27 * 221447, T[29] = 272 * 675 * 307 * 2908^2
    # Check across all 40 multiplicative puzzles:
    # 1) How many targets have a large exact GCD >= 100 with another target?
    # 2) How many targets are covered by CF hub moduli?
    # 3) How many targets have exact/near-exact factorizations into small primes <= 4096?
    tot_gcd_cov = 0
    tot_smooth_t = 0
    for p in mult:
        T = p["targets"]
        n = len(T)
        total_targets += n
        hubs = find_hub_moduli(T, max_q=100, max_p=2000, max_rel=5e-4)
        cset = set()
        for M, hits in hubs[:15]:
            for idx, q, r in hits:
                cset.add(idx)
        cov_cf += len(cset)

        gset = set()
        for i in range(n):
            for j in range(i + 1, n):
                if math.gcd(T[i], T[j]) >= 100:
                    gset.add(i)
                    gset.add(j)
        tot_gcd_cov += len(gset)
        if gset:
            exact_zero_div_puzzles += 1

        # Count targets that are 4096-smooth EXACTLY (c=0)
        for t in T:
            fac = full_factor(t)
            if max(fac.keys(), default=1) <= 4096:
                tot_smooth_t += 1

    print(f"Total targets: {total_targets}")
    print(f"Covered by quick CF hubs: {cov_cf}/{total_targets} ({100*cov_cf/total_targets:.1f}%)")
    print(f"Targets sharing exact GCD >= 100 with another target: {tot_gcd_cov}/{total_targets} ({exact_zero_div_puzzles}/{len(mult)} puzzles)")
    print(f"Targets that are EXACTLY 4096-smooth (c=0): {tot_smooth_t}/{total_targets}")

    # Check ALL 40 multiplicative puzzles: print exact factorizations of any target that IS 4096-smooth!
    print("\nSample EXACT 4096-smooth targets across multiplicative puzzles:")
    shown = 0
    for p in mult:
        smooths = []
        for idx, t in enumerate(p["targets"]):
            fac = full_factor(t)
            if max(fac.keys(), default=1) <= 4096:
                smooths.append((idx, t, fac))
        if smooths and shown < 10:
            shown += 1
            print(f"  {p['id']} ({p['design_tier']}) starts={p['starting_values']}: {len(smooths)}/{len(p['targets'])} smooth -> {smooths[:4]}")


def analyze_all_mixed(practice: list[dict]) -> None:
    print("\n================ ALL 48 MIXED PUZZLES: PARTITIONING ANATOMY ================")
    mixed = [p for p in practice if p["family"] == "mixed"]
    ind_decades = Counter()
    split_ratios = []
    struct_types = Counter()

    for p in mixed:
        T = p["targets"]
        n = len(T)
        # Find the dominant decade d = argmax_d |{t in T : floor(log10(t)) == d}|
        dec = Counter(math.floor(math.log10(t)) for t in T)
        dom_d, dom_cnt = dec.most_common(1)[0]
        ind_decades[dom_d] += 1
        split_ratios.append(dom_cnt / n)
        # Check how many targets are BELOW dom_d, IN dom_d, and ABOVE dom_d
        below = [t for t in T if math.floor(math.log10(t)) < dom_d]
        in_d = [t for t in T if math.floor(math.log10(t)) == dom_d]
        above = [t for t in T if math.floor(math.log10(t)) > dom_d]

        # Test whether `below + above` has CF hubs!
        struct_cand = sorted(below + above)
        hubs_s = find_hub_moduli(struct_cand, max_q=100, max_p=2000, max_rel=5e-4)
        hubs_all = find_hub_moduli(T, max_q=100, max_p=2000, max_rel=5e-4)
        # Check if any target IN dom_d participates in a hub with a target outside dom_d!
        in_d_set = set(in_d)
        cross_hits = 0
        for M, hits in hubs_all[:10]:
            ts = [T[i] for i, _, _ in hits]
            has_in = any(t in in_d_set for t in ts)
            has_out = any(t not in in_d_set for t in ts)
            if has_in and has_out:
                cross_hits += 1
        struct_types[(len(above) > 0, len(hubs_s) > 0, cross_hits > 0)] += 1

    print(f"Dominant decade distribution in mixed (48 puzzles): {dict(sorted(ind_decades.items()))}")
    print(f"Dominant decade fraction min={min(split_ratios):.2f}, med={sorted(split_ratios)[len(split_ratios)//2]:.2f}, max={max(split_ratios):.2f}")
    print("Breakdown (has_above_dom_d, has_cf_hubs_outside_dom_d, has_cross_hub_into_dom_d):")
    for k, v in sorted(struct_types.items()):
        print(f"  {k}: {v}")


def analyze_practice_0016_and_hard_shared(practice: list[dict]) -> None:
    print("\n================ DEEP CHECK: WHY DID practice_0016 HAVE FEW HITS? ================")
    p = next(x for x in practice if x["id"] == "practice_0016")
    T = p["targets"]
    # Look at T[0..28] of practice_0016: earlier T[16] and T[27] shared gcd 33,488,640 = 2^8 * 3^4 * 5 * 17 * 19!
    # Wait: what is T[0] = 110,969,540,114? Take sqrt(T[0]) = 333,120!
    # Check ALL pairwise GCDs of T[i] and T[j] >= 100 in practice_0016, AND check T[i] / T[j] for ALL pairs!
    print("Square roots of smallest 10 targets of practice_0016:")
    for i in range(10):
        s = math.isqrt(T[i])
        print(f"  T[{i:2d}] = {T[i]:16d} | isqrt={s:8d} | T - s^2 = {T[i] - s*s:+d}")
    # Check pairwise ratios of T[12]=246435679378920, T[15]=336501074961072, T[16]=371812280520960, T[25]=94444598409739200, T[27]=346358127698668800
    print("\nCheck exact factorizations of T[16], T[25], T[27] and GCDs:")
    for i in [3, 5, 11, 12, 15, 16, 17, 25, 27, 28]:
        print(f"  T[{i:2d}] = {T[i]:20d} | {full_factor(T[i])}")


def main() -> None:
    practice = load_puzzles(DATA_DIR / "practice_puzzles.csv")
    analyze_all_shared(practice)
    analyze_all_multiplicative(practice)
    analyze_all_mixed(practice)
    analyze_practice_0016_and_hard_shared(practice)


if __name__ == "__main__":
    main()
