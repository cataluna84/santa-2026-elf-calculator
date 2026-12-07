"""Exact number-theoretic profile of ALL 40 multiplicative puzzles vs shared, mixed, independent."""
from __future__ import annotations

import math
from collections import Counter
from pathlib import Path

from forensics import full_factor, load_puzzles
from shared_decoder import discover_mdl_hubs

DATA_DIR = Path("/home/cataluna84/Documents/Workspace/santa_2026_kaggle/data")


def target_factor_stats(T: list[int]) -> dict:
    n = len(T)
    max_ps = []
    n_prime_factors = []
    log_maxp_ratios = []
    p_counts: Counter[int] = Counter()
    smooth_4096 = 0
    smooth_10k = 0
    very_composite = 0  # max_prime <= T^(1/3)
    for t in T:
        f = full_factor(t)
        mp = max(f) if f else 1
        max_ps.append(mp)
        om = sum(f.values())
        n_prime_factors.append(om)
        log_maxp_ratios.append(math.log2(mp) / max(1, t.bit_length()))
        if mp <= 4096:
            smooth_4096 += 1
        if mp <= 10000:
            smooth_10k += 1
        if mp ** 3 <= t:
            very_composite += 1
        for pr in f:
            if pr >= 7:
                p_counts[pr] += 1
    # Check repeated primes >= 17
    rep17 = [(pr, c) for pr, c in p_counts.items() if pr >= 17 and c >= 2]
    rep17.sort(key=lambda x: (-x[1], -x[0]))
    # Check max pairwise GCD
    max_g = 1
    for i in range(n):
        for j in range(i + 1, n):
            g = math.gcd(T[i], T[j])
            if g > max_g:
                max_g = g
    # Check shifted smoothness (|c| <= 16) where max_prime <= T^(1/3) (meaningful smoothness, NOT 20-bit trivial!)
    shift_vc = 0
    for t in T:
        if t < 10000:
            continue
        found = False
        for c in range(-16, 17):
            v = t + c
            if v <= 1:
                continue
            f = full_factor(v)
            if (max(f) if f else 1) ** 3 <= v:
                found = True
                break
        if found:
            shift_vc += 1
    return {
        "nT": n,
        "med_bits": sorted(t.bit_length() for t in T)[n // 2],
        "max_bits": max(t.bit_length() for t in T),
        "avg_omega": sum(n_prime_factors) / n,
        "avg_mp_ratio": sum(log_maxp_ratios) / n,
        "smooth_4096": smooth_4096,
        "very_comp": very_composite,
        "shift_vc": shift_vc,
        "max_gcd": max_g,
        "rep17": rep17[:6],
    }


def main() -> None:
    practice = load_puzzles(DATA_DIR / "practice_puzzles.csv")
    print("=== FAMILY-LEVEL EXACT FACTOR PROFILE (ALL 200 PRACTICE PUZZLES) ===")
    for fam in ["multiplicative", "shared", "mixed", "independent", "tiny"]:
        plist = [p for p in practice if p["family"] == fam]
        stats = [target_factor_stats(p["targets"]) for p in plist]
        tot_t = sum(s["nT"] for s in stats)
        avg_om = sum(s["avg_omega"] * s["nT"] for s in stats) / tot_t
        avg_mpr = sum(s["avg_mp_ratio"] * s["nT"] for s in stats) / tot_t
        vc = sum(s["very_comp"] for s in stats)
        svc = sum(s["shift_vc"] for s in stats)
        s4k = sum(s["smooth_4096"] for s in stats)
        print(
            f"  [{fam:14s}] n={len(plist):2d} | avg_Omega={avg_om:.2f} | avg(log_maxp/log_T)={avg_mpr:.3f} "
            f"| exact(maxp<=T^1/3): {vc:4d}/{tot_t:4d} ({100*vc/tot_t:5.1f}%) "
            f"| shift(|c|<=16, maxp<=T^1/3): {svc:4d}/{tot_t:4d} ({100*svc/tot_t:5.1f}%) "
            f"| exact<=4096: {100*s4k/tot_t:5.1f}%"
        )

    print("\n=== PER-PUZZLE BREAKDOWN OF ALL 40 MULTIPLICATIVE PUZZLES ===")
    mult = [p for p in practice if p["family"] == "multiplicative"]
    for p in mult:
        s = target_factor_stats(p["targets"])
        hubs = discover_mdl_hubs(p["targets"], n_lll_trials=40, min_mdl=10.0)
        mdl_cov = len({i for sc, d, hits in hubs if sc >= 12.0 for i, _, _ in hits})
        print(
            f"  {p['id']} ({p['design_tier']:6s}) nT={s['nT']:2d} bits={s['med_bits']:2d}..{s['max_bits']:2d} "
            f"| om={s['avg_omega']:4.1f} mpr={s['avg_mp_ratio']:.2f} "
            f"| vc={s['very_comp']:2d} svc={s['shift_vc']:2d} s4k={s['smooth_4096']:2d} "
            f"| mdl12={mdl_cov:2d} maxG={s['max_gcd']:10d} | rep17={s['rep17'][:4]}"
        )


if __name__ == "__main__":
    main()
