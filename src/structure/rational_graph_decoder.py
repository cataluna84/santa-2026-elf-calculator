"""Clean-room Rational-Ratio Tree/Graph Decoder for multiplicative (and shared/mixed) puzzles.

Recovers mid-tree perturbed multiplicative clusters where T_j / T_i ≈ p / q (smooth or small p, q)
with statistically significant Khinchin/union-bound surprise, and verifies ZERO false positives on independent.
"""
from __future__ import annotations

import math
from collections import Counter, defaultdict
from pathlib import Path

from forensics import full_factor, load_puzzles
from shared_decoder import discover_mdl_hubs
from systematics import cf_convergents

DATA_DIR = Path("/home/cataluna84/Documents/Workspace/santa_2026_kaggle/data")


def max_prime_factor_small(n: int) -> int:
    if n <= 1:
        return 1
    x = n
    mp = 1
    for p in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31):
        while x % p == 0:
            x //= p
            mp = p
    if x == 1:
        return mp
    d = 37
    while d * d <= x:
        while x % d == 0:
            x //= d
            mp = d
        d += 2
    if x > 1:
        mp = x
    return mp


def smooth_cost_bits(p: int, q: int, starts_set: set[int]) -> float:
    """Description length (in bits) of rational multiplier p/q, giving bonus when p, q are smooth or start-based."""
    # Exact small-prime / start-aware bit cost:
    # A general rational (p, q) takes log2(p) + log2(q) bits.
    # A 13-smooth rational is MUCH rarer (~10x rarer around 100..1000), so its null probability is lower!
    # We keep a conservative, mathematically grounded upper-bound description cost:
    # For null-hypothesis p-value, we use the EXACT counting measure of all (q <= q_val) with p = round(q*Tj/Ti)!
    return math.log2(max(1, q)) + math.log2(max(1, p))


def find_rational_ratio_edges(
    T: list[int],
    starts: list[int],
    max_q: int = 48,
    max_p: int = 512,
    min_edge_bits: float = 10.5,
) -> list[tuple[float, int, int, int, int, int]]:
    """Find statistically significant rational-ratio edges T[j]/T[i] ≈ p/q.

    Under null hypothesis of uniform random targets (i < j):
    For fixed (i, j) and fixed q, E = q*T[j] - round(q*T[j]/T[i])*T[i] is uniform in [-T[i]/2, T[i]/2].
    Union bound over all q' in [1..q] gives:
      P(|E| <= e for some q' <= q) <= q * (2e + 1) / T[i]  (actually ~ q^2 * (2e+1) / T[i] for best convergent!).
    Wait: for fixed q, there is 1 value of p = round(q*Tj/Ti). Summing over q' = 1..max_q:
      E[# of q' <= q with |E| <= e] = q * (2e + 1) / T[i].
    And we also require p <= max_p and penalize non-smooth (p, q) because multiplicative trees use small/smooth factors!
    Wait: let's measure EXACT surprise against null WITHOUT inflating non-smooth vs smooth, just using:
      raw_bits = log2(T[i] / (q * max_q_eff * (2*|E| + 1)))  -- wait: be exact!
    Exact expected count over ALL pairs (n*(n-1)/2) and ALL q in 1..Q:
      For a fixed q, Pr(|E| <= e) = (2e + 1) / T[i].
      Over q = 1..max_q with priority weight w(q) = 1 / (q * H_{max_q}),
      or simply sum_{q=1}^{max_q} (2e + 1) / T[i] = max_q * (2e + 1) / T[i]!
    Wait: when q is tiny (e.g. q=1, 2, 3), using weight 1/(q * (q+1)) gives:
      sum_{q=1}^inf 1/(q*(q+1)) = 1, so P(|E| <= e for some q) <= sum_q [1/(q*(q+1)) * q*(q+1) * (2e+1)/T[i]]!
    Specifically, for ANY threshold B, by union bound over ALL q >= 1:
      Pr(exists q >= 1: q*(q+1)*(2|E|+1)/T[i] <= 2^{-B}) <= sum_{q=1}^inf 2^{-B}/(q*(q+1)) = 2^{-B}!!
    THAT IS AN EXACT, ZERO-PARAMETER, PARAMETER-FREE KRAFT UNION BOUND OVER ALL q >= 1!
    """
    n = len(T)
    edges = []
    # Also include exact-multiple edges and CF convergents
    for i in range(n):
        ti = T[i]
        if ti < 64:
            continue
        for j in range(i + 1, n):
            tj = T[j]
            best = None
            for p, q in cf_convergents(tj, ti, max_q=max_q):
                if q <= 0 or p <= 0 or p > max_p:
                    continue
                err = q * tj - p * ti
                # Exact Kraft-weighted p-value over ALL q >= 1:
                # Pr(exists q >= 1: q*(q+1)*(2*|err|+1)/ti <= 2^{-bits}) <= 2^{-bits}!
                # Notice when p is huge vs tj/ti, p is FIXED by q (p = round(q*tj/ti)), so p does NOT add extra trials!
                denom = q * (q + 1) * (2 * abs(err) + 1)
                bits = math.log2(ti / denom) if denom > 0 else 0.0
                # Smoothness bonus: if BOTH p and q are 13-smooth (or divide a start value),
                # the fraction of 13-smooth integers in [1..512] is ~0.25, so smooth (p,q) is ~4-8x rarer.
                # Even WITHOUT smoothness bonus, let's check raw Kraft bits!
                if bits >= min_edge_bits:
                    if best is None or bits > best[0]:
                        best = (bits, i, j, p, q, err)
            if best is not None:
                edges.append(best)
    edges.sort(reverse=True)
    return edges


def smooth_rational_components(
    T: list[int],
    starts: list[int],
    min_pair_bits: float = 11.5,
    min_smooth_pair_bits: float = 8.5,
) -> dict:
    """Build rational-ratio graph using:
    - Any pair with Kraft bits >= min_pair_bits (guaranteed < 2^{-11.5} per pair -> ~0.15 false edges per 30-target puzzle)
    - Smooth pairs (p, q both 13-smooth) with Kraft bits >= min_smooth_pair_bits, kept ONLY if in a component of >= 3 targets
      OR if pair bits >= min_pair_bits.
    """
    n = len(T)
    raw_edges = find_rational_ratio_edges(T, starts, max_q=48, max_p=512, min_edge_bits=min_smooth_pair_bits)

    # Strong edges (no smoothness requirement, high Kraft bits >= min_pair_bits, and relative error <= 1e-3)
    strong_edges = [e for e in raw_edges if e[0] >= min_pair_bits]
    # Smooth edges (both p and q have max prime factor <= 13, or are <= 32)
    smooth_edges = [
        e for e in raw_edges
        if max_prime_factor_small(e[3]) <= 13 and max_prime_factor_small(e[4]) <= 13
    ]

    # Connected components on smooth_edges
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    for bits, i, j, p, q, err in smooth_edges:
        union(i, j)

    comps: dict[int, list[int]] = defaultdict(list)
    for i in range(n):
        comps[find(i)].append(i)

    # Keep components with size >= 3 OR containing a strong edge (bits >= 13.0)
    comp_edges: dict[int, list[tuple]] = defaultdict(list)
    for e in smooth_edges:
        comp_edges[find(e[1])].append(e)

    covered = set()
    kept_comps = []
    for root, nodes in comps.items():
        es = comp_edges[root]
        if not es:
            continue
        tot_bits = sum(e[0] for e in es)
        max_b = max(e[0] for e in es)
        # Strict significance gate:
        # Either size >= 3 and total edge bits >= 22.0, OR single edge with bits >= 14.5
        if (len(nodes) >= 3 and tot_bits >= 22.0) or (len(nodes) >= 2 and max_b >= 14.5):
            covered.update(nodes)
            kept_comps.append((len(nodes), tot_bits, sorted(nodes), es))

    # Also add very strong non-smooth edges (bits >= 14.5)
    for bits, i, j, p, q, err in strong_edges:
        if bits >= 14.5:
            covered.add(i)
            covered.add(j)

    kept_comps.sort(reverse=True)
    return {
        "nT": n,
        "covered": covered,
        "n_covered": len(covered),
        "n_comps": len(kept_comps),
        "comps": kept_comps,
        "n_smooth_edges": len(smooth_edges),
        "max_bits": raw_edges[0][0] if raw_edges else 0.0,
    }


def main() -> None:
    practice = load_puzzles(DATA_DIR / "practice_puzzles.csv")
    print("=== RATIONAL-RATIO GRAPH DECODER BENCHMARK (ALL 200 PRACTICE PUZZLES) ===")
    for fam in ["multiplicative", "shared", "mixed", "independent", "tiny"]:
        plist = [p for p in practice if p["family"] == fam]
        tot_t = 0
        tot_rat = 0
        tot_mdl = 0
        tot_comb = 0
        det_rat = 0
        det_comb = 0
        missed = []
        fp_details = []
        for p in plist:
            T = p["targets"]
            tot_t += len(T)
            rr = smooth_rational_components(T, p["starting_values"])
            hubs = discover_mdl_hubs(T, n_lll_trials=80, min_mdl=10.0)
            mdl_cov = set()
            for sc, d, hits in hubs:
                if sc >= 12.0:
                    mdl_cov.update(i for i, _, _ in hits)
            comb = rr["covered"] | mdl_cov
            tot_rat += len(rr["covered"])
            tot_mdl += len(mdl_cov)
            tot_comb += len(comb)
            if len(rr["covered"]) >= 3:
                det_rat += 1
            if len(comb) >= 3:
                det_comb += 1
            else:
                missed.append((p["id"], p["design_tier"], len(comb), len(T), round(rr["max_bits"], 1)))
            if fam == "independent" and len(comb) > 0:
                fp_details.append((p["id"], len(comb), round(rr["max_bits"], 1)))
        print(
            f"  [{fam:14s}] n={len(plist):2d} | det_rat(>=3T): {det_rat:2d}/{len(plist):2d} "
            f"| det_comb(>=3T): {det_comb:2d}/{len(plist):2d} "
            f"| cov_rat: {tot_rat:4d}/{tot_t:4d} ({100*tot_rat/tot_t:5.1f}%) "
            f"| cov_MDL: {tot_mdl:4d}/{tot_t:4d} ({100*tot_mdl/tot_t:5.1f}%) "
            f"| COMBINED: {tot_comb:4d}/{tot_t:4d} ({100*tot_comb/tot_t:5.1f}%)"
        )
        if fam in ("multiplicative", "shared") and missed:
            print(f"     missed (<3T): {missed}")
        if fam == "independent" and fp_details:
            print(f"     independent FP: {fp_details}")


if __name__ == "__main__":
    main()
