"""Exact MDL-scored multi-scale ACD + affine chain + atom/monomial decoder benchmark."""
from __future__ import annotations

import math
import random
from collections import Counter, defaultdict
from pathlib import Path

from forensics import full_factor, load_puzzles
from lll_acd_proto import sda_acd_candidates
from systematics import cf_convergents, signed_mod

DATA_DIR = Path("/home/cataluna84/Documents/Workspace/santa_2026_kaggle/data")


def mdl_score_divisor(T: list[int], d: int, max_abs_r: int | None = None) -> tuple[float, list[tuple[int, int, int]]]:
    """Information-theoretic MDL compression gain (in bits) of factoring a subset of T via divisor d.

    For each hit T_i = q_i * d + r_i (q_i >= 1):
      saving_i = bit_length(T_i) - (bit_length(q_i) + bit_length(2*|r_i| + 1) + 2)
    We keep only hits with positive individual saving > 2 bits (and |r_i| <= max_abs_r if set).
    Total MDL gain = sum(saving_i) - log2(d) - log2(C(n, k)) penalty.
    Positive MDL gain >> 0 is mathematically impossible by chance on random targets!
    """
    if d < 16:
        return -1e9, []
    logd = math.log2(d)
    hits: list[tuple[float, int, int, int]] = []
    for idx, t in enumerate(T):
        if t < d:
            continue
        q, r = signed_mod(t, d)
        if q <= 0:
            continue
        ar = abs(r)
        if max_abs_r is not None and ar > max_abs_r:
            continue
        if ar * 4 >= d:
            continue
        # Bits saved on target idx given d is already known
        t_bits = math.log2(t + 1)
        q_bits = math.log2(q + 1)
        r_bits = 0.0 if ar == 0 else (math.log2(ar + 1) + 1.5)  # sign + magnitude
        # Subtract small overhead (~2 bits) for describing an entry
        indiv = t_bits - (q_bits + r_bits + 2.0)
        if indiv > 2.0:
            hits.append((indiv, idx, q, r))
    if len(hits) < 2:
        return -1e9, []
    # Sort hits by individual saving descending and find optimal prefix k >= 2
    hits.sort(reverse=True)
    n = len(T)
    best_mdl = -1e9
    best_k = 0
    cum = 0.0
    for k, (indiv, idx, q, r) in enumerate(hits, 1):
        cum += indiv
        if k >= 2:
            # Combinatorial selection penalty log2(C(n, k))
            comb_pen = math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)
            comb_bits = comb_pen / math.log(2.0)
            mdl = cum - logd - comb_bits
            if mdl > best_mdl:
                best_mdl = mdl
                best_k = k
    if best_k < 2:
        return -1e9, []
    chosen = [(idx, q, r) for _, idx, q, r in hits[:best_k]]
    chosen.sort(key=lambda x: x[0])
    return best_mdl, chosen


def discover_mdl_hubs(
    T: list[int],
    seed: int = 42,
    n_lll_trials: int = 120,
    min_mdl: float = 12.0,
) -> list[tuple[float, int, list[tuple[int, int, int]]]]:
    """Harvest structural hubs using Exact GCD + Pairwise CF + isqrt + Multi-scale LLL SDA-ACD, scored by MDL."""
    rng = random.Random(seed)
    n = len(T)
    cands: set[int] = set()

    # 1) Exact pairwise GCDs >= 32
    for i in range(n):
        for j in range(i + 1, n):
            g = math.gcd(T[i], T[j])
            if g >= 32:
                cands.add(g)

    # 2) Pairwise CF convergents (bounded q and tight absolute residual check)
    for i in range(n):
        for j in range(i + 1, n):
            ti, tj = T[i], T[j]
            for p, q in cf_convergents(tj, ti, max_q=128):
                if q == 0 or p == 0 or p > 2000:
                    continue
                M = round((ti * q + tj * p) / (q * q + p * p))
                if M < 32:
                    continue
                ri = ti - q * M
                rj = tj - p * M
                # Only keep if (ri, rj) actually saves significant bits vs M
                if (abs(ri) + 1) * (abs(rj) + 1) * 256 < M:
                    cands.add(M)

    # 3) Square roots of targets (for a^2 + r in shared)
    for t in T:
        s = math.isqrt(t)
        for ds in (-1, 0, 1):
            d = s + ds
            if d >= 64 and (abs(t - d * d) + 1) * 64 < d:
                cands.add(d)

    # 4) Multi-scale LLL SDA-ACD across sorted windows
    pools = [T[: min(n, 16)], T[max(0, n - 16) :], T]
    for pool in pools:
        if len(pool) < 4:
            continue
        med_bits = pool[len(pool) // 2].bit_length()
        R_vals = sorted({
            max(4, 1 << max(2, med_bits // 4 - 3)),
            max(16, 1 << max(4, med_bits // 3 - 3)),
            max(64, 1 << max(6, med_bits // 2 - 5)),
        })
        for dim in (4, 5):
            if len(pool) < dim:
                continue
            for R in R_vals:
                if R * 16 >= pool[0]:
                    continue
                trials = max(5, n_lll_trials // (len(pools) * 2 * len(R_vals)))
                for _ in range(trials):
                    sub = sorted(rng.sample(pool, dim))
                    for d in sda_acd_candidates(sub, R):
                        cands.add(d)

    # 5) Also include pairwise GCDs of strong initial candidates (splits monomials a*b, a*c -> a!)
    prelim = []
    for d in cands:
        sc, hits = mdl_score_divisor(T, d)
        if sc >= min_mdl:
            # Local shift refinement around median r/q
            ratios = sorted(r / q for _, q, r in hits)
            sh0 = round(ratios[len(ratios) // 2])
            bd, bsc, bhits = d, sc, hits
            for sh in range(sh0 - 2, sh0 + 3):
                if d + sh < 16:
                    continue
                sc2, h2 = mdl_score_divisor(T, d + sh)
                if sc2 > bsc:
                    bd, bsc, bhits = d + sh, sc2, h2
            prelim.append((bsc, bd, bhits))

    prelim.sort(reverse=True)
    # Split top hubs via pairwise GCDs to recover base atoms!
    top_ds = [d for _, d, _ in prelim[:40]]
    extra: set[int] = set()
    for i in range(len(top_ds)):
        for j in range(i + 1, len(top_ds)):
            g = math.gcd(top_ds[i], top_ds[j])
            if g >= 32 and g not in cands:
                extra.add(g)
        # Also test small integer quotients d // k for k in 2..24
        for k in range(2, 25):
            if top_ds[i] % k == 0 and top_ds[i] // k >= 32:
                extra.add(top_ds[i] // k)
        # Also test isqrt(d) for degree-2 monomials a^2
        s = math.isqrt(top_ds[i])
        if s >= 32 and abs(top_ds[i] - s * s) <= 2 * s:
            extra.add(s)

    for d in extra:
        sc, hits = mdl_score_divisor(T, d)
        if sc >= min_mdl:
            prelim.append((sc, d, hits))

    prelim.sort(reverse=True)
    # Deduplicate by (d) and also track distinct hit sets
    seen_d = set()
    out = []
    for sc, d, hits in prelim:
        if d in seen_d:
            continue
        seen_d.add(d)
        out.append((sc, d, hits))
    return out


def affine_chain_links(T: list[int], max_m: int = 64, max_c: int = 4096) -> list[tuple[int, int, int, int]]:
    """Direct affine links T[j] = m * T[i] + c."""
    links = []
    n = len(T)
    for i in range(n):
        ti = T[i]
        for j in range(i + 1, n):
            tj = T[j]
            q, r = signed_mod(tj, ti)
            if 1 <= q <= max_m and abs(r) <= max_c:
                # Ensure genuine compression
                if (abs(r) + 1) * 32 < ti:
                    links.append((i, j, q, r))
    return links


def main() -> None:
    practice = load_puzzles(DATA_DIR / "practice_puzzles.csv")
    print("=== EXACT MDL-SCORED MULTI-SCALE ACD BENCHMARK (ALL 200 PRACTICE PUZZLES) ===")
    for fam in ["shared", "multiplicative", "mixed", "independent", "tiny"]:
        plist = [p for p in practice if p["family"] == fam]
        tot_t = 0
        tot_cov_mdl15 = 0
        tot_cov_mdl25 = 0
        tot_cov_with_affine = 0
        det15 = 0
        det25 = 0
        max_mdls = []
        missed = []
        for p in plist:
            T = p["targets"]
            tot_t += len(T)
            hubs = discover_mdl_hubs(T, n_lll_trials=100, min_mdl=12.0)
            c15 = set()
            c25 = set()
            top_mdl = hubs[0][0] if hubs else 0.0
            max_mdls.append(top_mdl)
            for sc, d, hits in hubs:
                if sc >= 15.0:
                    c15.update(i for i, _, _ in hits)
                if sc >= 25.0:
                    c25.update(i for i, _, _ in hits)
            # Also add direct affine links
            aff = affine_chain_links(T)
            c_aff = set(c15)
            for i, j, q, r in aff:
                c_aff.add(i)
                c_aff.add(j)
            tot_cov_mdl15 += len(c15)
            tot_cov_mdl25 += len(c25)
            tot_cov_with_affine += len(c_aff)
            if len(c15) >= 2:
                det15 += 1
            else:
                missed.append((p["id"], p["design_tier"], len(T), round(top_mdl, 1)))
            if len(c25) >= 2:
                det25 += 1
        max_mdls.sort()
        med_mdl = max_mdls[len(max_mdls) // 2] if max_mdls else 0.0
        p95_mdl = max_mdls[int(0.95 * (len(max_mdls) - 1))] if max_mdls else 0.0
        print(
            f"  [{fam:14s}] n={len(plist):2d} | det(MDL>=15): {det15:2d}/{len(plist):2d} "
            f"| det(MDL>=25): {det25:2d}/{len(plist):2d} "
            f"| cov(MDL>=15): {tot_cov_mdl15:4d}/{tot_t:4d} ({100*tot_cov_mdl15/tot_t:5.1f}%) "
            f"| +affine: {tot_cov_with_affine:4d}/{tot_t:4d} ({100*tot_cov_with_affine/tot_t:5.1f}%) "
            f"| med/p95 maxMDL={med_mdl:5.1f}/{p95_mdl:5.1f}"
        )
        if fam in ("shared", "multiplicative", "mixed") and missed:
            print(f"     missed (MDL<15): {missed}")


if __name__ == "__main__":
    main()
