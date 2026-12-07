"""Multi-scale LLL-ACD + factor analysis across ALL practice multiplicative & shared puzzles."""
from __future__ import annotations

import math
import random
from collections import Counter, defaultdict
from pathlib import Path

from forensics import full_factor, load_puzzles
from lll_acd_proto import lll_reduce, sda_acd_candidates, score_divisor
from systematics import cf_convergents, signed_mod

DATA_DIR = Path("/home/cataluna84/Documents/Workspace/santa_2026_kaggle/data")


def multiscale_acd(T: list[int], seed: int = 123, n_trials: int = 120) -> list[tuple[float, int, list[tuple[int, int, int]]]]:
    """Multi-scale SDA-ACD + pairwise CF + exact GCD candidate harvester."""
    rng = random.Random(seed)
    n = len(T)
    cands: set[int] = set()

    # 1) Exact pairwise GCDs >= 32
    for i in range(n):
        for j in range(i + 1, n):
            g = math.gcd(T[i], T[j])
            if g >= 32:
                cands.add(g)

    # 2) Pairwise continued fractions (small p, q)
    for i in range(n):
        for j in range(i + 1, n):
            ti, tj = T[i], T[j]
            for p, q in cf_convergents(tj, ti, max_q=100):
                if q == 0 or p == 0 or p > 1000:
                    continue
                M = round((ti * q + tj * p) / (q * q + p * p))
                if M >= 64:
                    ri = ti - q * M
                    rj = tj - p * M
                    if max(abs(ri), abs(rj)) * 50 < M:
                        cands.add(M)

    # 3) Square roots of targets
    for t in T:
        s = math.isqrt(t)
        for ds in (-1, 0, 1):
            if s + ds >= 64 and abs(t - (s + ds) ** 2) * 50 < t:
                cands.add(s + ds)

    # 4) Multi-scale SDA-ACD across lower, middle, upper, and full windows
    pools = [T[: min(n, 16)], T[max(0, n - 16) :], T]
    for pool in pools:
        if len(pool) < 4:
            continue
        med_t = pool[len(pool) // 2]
        med_bits = med_t.bit_length()
        # Scale R based on target bit-length
        R_vals = sorted({max(4, 1 << max(2, med_bits // 4 - 2)), max(16, 1 << max(4, med_bits // 3 - 2)), max(64, 1 << max(6, med_bits // 2 - 4))})
        for dim in (4, 5):
            if len(pool) < dim:
                continue
            for R in R_vals:
                if R * 16 >= pool[0]:
                    continue
                for _ in range(max(6, n_trials // (len(pools) * 2 * len(R_vals)))):
                    sub = sorted(rng.sample(pool, dim))
                    for d in sda_acd_candidates(sub, R):
                        cands.add(d)

    # Score all candidates with tight relative error <= 0.01 and absolute surprise
    scored = []
    for d in cands:
        sc, hits = score_divisor(T, d, max_rel=0.01)
        if len(hits) >= 2 and sc > 18.0:
            # Refine d by median shift
            ratios = sorted(r / q for _, q, r in hits)
            sh0 = round(ratios[len(ratios) // 2])
            best_d, best_sc, best_hits = d, sc, hits
            for sh in range(sh0 - 2, sh0 + 3):
                d2 = d + sh
                if d2 < 64:
                    continue
                sc2, h2 = score_divisor(T, d2, max_rel=0.01)
                if sc2 > best_sc:
                    best_d, best_sc, best_hits = d2, sc2, h2
            scored.append((best_sc, best_d, best_hits))

    scored.sort(reverse=True)
    # Deduplicate by target set
    seen = set()
    out = []
    for sc, d, hits in scored:
        key = frozenset(i for i, _, _ in hits)
        if key in seen:
            continue
        seen.add(key)
        out.append((sc, d, hits))
    return out


def analyze_mult_p0007_and_all(practice: list[dict]) -> None:
    print("=== MULTI-SCALE ACD ON practice_0007 & practice_0170 ===")
    for pid in ["practice_0007", "practice_0170", "practice_0001", "practice_0010", "practice_0014"]:
        p = next(x for x in practice if x["id"] == pid)
        T = p["targets"]
        hubs = multiscale_acd(T, n_trials=180)
        cov = set()
        print(f"\n--- {pid} ({p['design_tier']}) starts={p['starting_values']} nT={len(T)} ---")
        for sc, d, hits in hubs[:10]:
            cov.update(i for i, _, _ in hits)
            fac = full_factor(d)
            print(f"  d={d:12d} ({d.bit_length():2d}b) sc={sc:5.1f} hits={len(hits):2d} idxs={[i for i,_,_ in hits]} qs={[q for _,q,_ in hits]} rs={[r for _,_,r in hits]} | fac={fac}")
        print(f"  Covered by top 10 hubs: {len(cov)}/{len(T)}")

    # Benchmark across ALL 40 multiplicative and ALL 51 shared and ALL 45 independent (false positive check!)
    print("\n=== BENCHMARK MULTI-SCALE ACD ACROSS ALL FAMILIES (PRECISION / COVERAGE) ===")
    for fam in ["shared", "multiplicative", "mixed", "independent"]:
        plist = [p for p in practice if p["family"] == fam]
        tot_t = 0
        tot_cov_top15 = 0
        tot_cov_strong = 0  # score >= 30
        puzzles_detected = 0
        for p in plist:
            T = p["targets"]
            tot_t += len(T)
            hubs = multiscale_acd(T, n_trials=90)
            c15 = set()
            cstrong = set()
            for sc, d, hits in hubs[:15]:
                for i, _, _ in hits:
                    c15.add(i)
                    if sc >= 30.0:
                        cstrong.add(i)
            tot_cov_top15 += len(c15)
            tot_cov_strong += len(cstrong)
            if len(cstrong) >= 3:
                puzzles_detected += 1
        print(
            f"  [{fam:14s}] n={len(plist):2d} | puzzles_with_strong_hub(>=3T): {puzzles_detected:2d}/{len(plist):2d} "
            f"| cov(top15): {tot_cov_top15:4d}/{tot_t:4d} ({100*tot_cov_top15/tot_t:5.1f}%) "
            f"| cov(sc>=30): {tot_cov_strong:4d}/{tot_t:4d} ({100*tot_cov_strong/tot_t:5.1f}%)"
        )


def main() -> None:
    practice = load_puzzles(DATA_DIR / "practice_puzzles.csv")
    analyze_mult_p0007_and_all(practice)


if __name__ == "__main__":
    main()
