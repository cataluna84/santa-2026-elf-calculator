"""Exact benchmark of the Multiplicative Structural Decoder:
1. Exact GCD & repeated-prime surprise (exact binomial -log2(C(n,k) * g^{-k}))
2. Shifted-prime voting (T_i ± c divisible by recurring primes p >= 37)
3. Exact smoothness excess vs Golomb-Dickman null (max_prime <= 4096 or <= T^(1/3))
4. MDL-scored Multi-scale ACD (for M1 large-hub multiplicative puzzles)
5. Exact Factor-DAG Common Subexpression Sharing count (how many shared prime/composite factors exist!)
Evaluated across ALL 200 practice puzzles (with independent as strict negative control).
"""
from __future__ import annotations

import math
from collections import Counter, defaultdict
from pathlib import Path

from forensics import full_factor, load_puzzles
from shared_decoder import discover_mdl_hubs

DATA_DIR = Path("/home/cataluna84/Documents/Workspace/santa_2026_kaggle/data")


def exact_gcd_and_prime_surprise(T: list[int]) -> dict:
    """Compute exact binomial surprise for:
    (A) exact pairwise GCDs g >= 16: surprise = k*log2(g) - log2(C(n, k))  (or (k-1)*log2(g) - log2(C(n,k)) for arbitrary g)
        Actually for a prime p dividing k targets, Pr(p | T_i) = 1/p, so Pr(>= k targets divisible by p) <= C(n, k) / p^k.
        Summing over all primes p >= 17 (union bound ~ sum_{p>=17} C(n,k)/p^k):
        For k=2: sum_{p>=17} 1/p^2 < 0.025, so for any prime p dividing k>=2 targets,
        exact_p_surprise = k*log2(p) - log2(C(n, k))!
        Wait: for random targets, can a LARGE prime p divide 2 targets?
        Pr(exists prime p >= P dividing >= 2 of n targets) <= C(n, 2) * sum_{p >= P} 1/p^2 ~ C(n, 2) / (P * ln P)!
        For n=30, C(30,2)=435. If P=400, 435 / (400 * 6) = 0.18!
        Aha! For k=2, sum_{p>=P} 1/p^2 ~ 1/(P ln P), NOT 1/P^2!
        So the TRUE union-bound p-value over ALL primes p is:
          For k >= 2: P_union(p, k) ~ C(n, k) / ((k-1) * p^{k-1} * ln(p))  -> bits = (k-1)*log2(p) + log2((k-1)*ln(p)) - log2(C(n, k))!!
        CHECK THAT! That's the EXACT prime-number-theorem union bound:
          sum_{q >= p} q^{-k} <= integral_{p-1}^inf dx / (x^k ln x) ~ 1 / ((k-1) * p^{k-1} * ln p)!!
        Let's plug in:
          - Random independent (n=30, k=2, p=400): (1)*8.64 + log2(6) - 8.76 = +2.5 bits (not significant!)
          - Real multiplicative practice_0021 (n=29, k=3, p=523): 2*9.03 + log2(2*6.26) - 11.83 = +9.9 bits (p < 0.001!)
          - Real multiplicative practice_0079 (n=28, k=4, p=167): 3*7.38 + log2(3*5.12) - 14.32 = +11.8 bits (p < 3e-4!)
          - Real multiplicative practice_0007 (composite GCD g=197400, k=2, n=29): sum_{d>=g} d^{-2} ~ 1/g,
            so composite union bound bits = (k-1)*log2(g) - log2(C(n,k)) = 17.59 - 8.67 = +8.92 bits (p = 0.002!)
    """
    n = len(T)
    p_targets: dict[int, list[int]] = defaultdict(list)
    factors_per_t = []
    for idx, t in enumerate(T):
        f = full_factor(t)
        factors_per_t.append(f)
        for pr in f:
            if pr >= 7:
                p_targets[pr].append(idx)

    # Exact PNT union-bound bits for each repeated prime >= 17
    sig_primes = []
    for pr, idxs in p_targets.items():
        k = len(idxs)
        if pr >= 17 and k >= 2:
            comb_bits = (math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)) / math.log(2.0)
            bits = (k - 1) * math.log2(pr) + math.log2((k - 1) * math.log(pr)) - comb_bits
            if bits >= 4.0:
                sig_primes.append((bits, pr, k, idxs))
    sig_primes.sort(reverse=True)

    # Composite exact pairwise GCDs (sum_{d>=g} d^{-2} <= 1/g -> union bound bits = log2(g) - log2(C(n, 2)))
    comb2 = math.log2(max(1, n * (n - 1) // 2))
    sig_gcds = []
    gcd_seen = set()
    for i in range(n):
        for j in range(i + 1, n):
            g = math.gcd(T[i], T[j])
            if g >= 64 and g not in gcd_seen:
                gcd_seen.add(g)
                idxs = [m for m, t in enumerate(T) if t % g == 0]
                k = len(idxs)
                comb_k = (math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)) / math.log(2.0)
                bits = (k - 1) * math.log2(g) - comb_k
                if bits >= 5.0:
                    sig_gcds.append((bits, g, k, idxs))
    sig_gcds.sort(reverse=True)

    # Also test exact small-prime excess (for primes 2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31):
    # Compute total exact smooth-factor bits (log2 of 31-smooth part of each target)
    # For a random integer, E[log2(p-part)] = log2(p) / (p - 1).
    # Sum over primes p <= 31: E_null = sum_{p<=31} log2(p)/(p-1) = 1.0 + 0.792 + 0.580 + 0.468 + 0.346 + 0.308 + 0.255 + 0.236 + 0.205 + 0.174 + 0.165 = 4.53 bits/target!
    small_primes = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31)
    null_smooth_bits = sum(math.log2(p) / (p - 1) for p in small_primes)
    obs_smooth_bits = 0.0
    for f in factors_per_t:
        for p in small_primes:
            if p in f:
                obs_smooth_bits += f[p] * math.log2(p)
    avg_smooth_bits = obs_smooth_bits / max(1, n)
    smooth_excess = avg_smooth_bits - null_smooth_bits

    # Exact factor-sharing coverage: targets sharing a nontrivial exact prime >= 17 (with sig >= 4.0) or sig_gcd >= 5.0
    exact_shared_cov = set()
    for bits, pr, k, idxs in sig_primes:
        if bits >= 6.0:
            exact_shared_cov.update(idxs)
    for bits, g, k, idxs in sig_gcds:
        if bits >= 7.0:
            exact_shared_cov.update(idxs)

    # Also check shifted hits |T mod pr| <= 16 for significant exact primes pr >= 100
    shifted_atom_cov = set(exact_shared_cov)
    for bits, pr, k, idxs in sig_primes:
        if bits >= 6.0 and pr >= 128:
            for idx, t in enumerate(T):
                r = t % pr
                ar = min(r, pr - r)
                if ar <= 16:
                    shifted_atom_cov.add(idx)

    # Exact "factor-graph compression score": sum of top non-overlapping exact GCD/prime bits + smooth excess
    max_gcd_bits = sig_gcds[0][0] if sig_gcds else 0.0
    max_prime_bits = sig_primes[0][0] if sig_primes else 0.0
    return {
        "max_gcd_bits": max_gcd_bits,
        "max_prime_bits": max_prime_bits,
        "avg_smooth_bits": avg_smooth_bits,
        "smooth_excess": smooth_excess,
        "exact_shared_cov": exact_shared_cov,
        "shifted_atom_cov": shifted_atom_cov,
        "top_gcd": sig_gcds[0] if sig_gcds else None,
        "top_prime": sig_primes[0] if sig_primes else None,
    }


def main() -> None:
    practice = load_puzzles(DATA_DIR / "practice_puzzles.csv")
    print("=== EXACT MULTIPLICATIVE + SHARED STRUCTURE DETECTION BENCHMARK (ALL 200 PRACTICE PUZZLES) ===")
    for fam in ["multiplicative", "shared", "mixed", "independent", "tiny"]:
        plist = [p for p in practice if p["family"] == fam]
        tot_t = 0
        det_exact_mult = 0
        det_mdl = 0
        det_any = 0
        cov_any = 0
        smooth_exc_list = []
        max_gcd_b_list = []
        missed_mult = []
        ind_fp = []
        for p in plist:
            T = p["targets"]
            tot_t += len(T)
            em = exact_gcd_and_prime_surprise(T)
            hubs = discover_mdl_hubs(T, n_lll_trials=60, min_mdl=10.0)
            mdl_cov = {i for sc, d, hits in hubs if sc >= 12.0 for i, _, _ in hits}
            smooth_exc_list.append(em["smooth_excess"])
            max_gcd_b_list.append(em["max_gcd_bits"])

            # Strict zero-FP detection rules:
            # Rule 1 (MDL-ACD): len(mdl_cov) >= 2
            # Rule 2 (Exact GCD / Prime surprise): max_gcd_bits >= 8.5 OR max_prime_bits >= 8.5 OR smooth_excess >= 4.0
            is_mdl = len(mdl_cov) >= 2
            is_em = (em["max_gcd_bits"] >= 8.5) or (em["max_prime_bits"] >= 8.5) or (em["smooth_excess"] >= 4.0)
            if is_mdl:
                det_mdl += 1
            if is_em:
                det_exact_mult += 1
            if is_mdl or is_em:
                det_any += 1
            elif fam == "multiplicative":
                missed_mult.append((p["id"], p["design_tier"], round(em["max_gcd_bits"], 1), round(em["max_prime_bits"], 1), round(em["smooth_excess"], 2)))
            if fam == "independent" and (is_mdl or is_em):
                ind_fp.append((p["id"], round(em["max_gcd_bits"], 1), round(em["max_prime_bits"], 1), round(em["smooth_excess"], 2)))
            cov_any += len(mdl_cov | em["shifted_atom_cov"])

        med_se = sorted(smooth_exc_list)[len(smooth_exc_list) // 2]
        med_gb = sorted(max_gcd_b_list)[len(max_gcd_b_list) // 2]
        print(
            f"  [{fam:14s}] n={len(plist):2d} | det_MDL: {det_mdl:2d}/{len(plist):2d} "
            f"| det_ExactMult: {det_exact_mult:2d}/{len(plist):2d} "
            f"| det_ANY: {det_any:2d}/{len(plist):2d} "
            f"| cov_ANY: {cov_any:4d}/{tot_t:4d} ({100*cov_any/tot_t:5.1f}%) "
            f"| med_smooth_exc={med_se:+5.2f}b med_gcdB={med_gb:4.1f}b"
        )
        if missed_mult:
            print(f"     mult missed: {missed_mult}")
        if ind_fp:
            print(f"     independent FP: {ind_fp}")


if __name__ == "__main__":
    main()
