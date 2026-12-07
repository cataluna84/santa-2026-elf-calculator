"""Systematic reverse-engineering of shared, multiplicative, and mixed puzzles."""
from __future__ import annotations

import math
from collections import Counter, defaultdict
from pathlib import Path

from forensics import full_factor, load_puzzles

DATA_DIR = Path("/home/cataluna84/Documents/Workspace/santa_2026_kaggle/data")


def signed_mod(t: int, m: int) -> tuple[int, int]:
    q = (t + m // 2) // m
    return q, t - q * m


def cf_convergents(a: int, b: int, max_q: int = 500):
    p0, q0 = 0, 1
    p1, q1 = 1, 0
    x, y = a, b
    while y:
        k = x // y
        x, y = y, x % y
        p2, q2 = k * p1 + p0, k * q1 + q0
        if q2 > max_q:
            break
        yield p2, q2
        p0, q0, p1, q1 = p1, q1, p2, q2


def find_hub_moduli(T: list[int], max_q: int = 200, max_p: int = 2000, max_rel: float = 1e-4) -> list[tuple[int, list[tuple[int, int, int]]]]:
    """Find candidate large moduli M >= 1000 that explain >= 2 targets via T_i = q_i * M + r_i."""
    n = len(T)
    cand = set()
    for i in range(n):
        for j in range(i + 1, n):
            ti, tj = T[i], T[j]
            g = math.gcd(ti, tj)
            if g >= 1000:
                cand.add(g)
            for p, q in cf_convergents(tj, ti, max_q=max_q):
                if q == 0 or p == 0 or p > max_p:
                    continue
                M = round((ti * q + tj * p) / (q * q + p * p))
                if M < 1000:
                    continue
                ri = ti - q * M
                rj = tj - p * M
                if max(abs(ri), abs(rj)) <= M * max_rel:
                    cand.add(M)
    # Cluster and refine candidates
    results = []
    seen_tsets = set()
    scored = []
    for M in cand:
        hits = []
        bits = 0.0
        for idx, t in enumerate(T):
            q, r = signed_mod(t, M)
            if q >= 1 and abs(r) <= M * max_rel:
                surp = math.log2(M / (2 * abs(r) + 1)) - math.log2(q + 1)
                if surp > 5.0:
                    bits += surp
                    hits.append((idx, q, r))
        if len(hits) >= 2 and bits > 15.0:
            scored.append((bits, M, hits))
    scored.sort(reverse=True)
    for bits, M, hits in scored:
        # Refine M by weighted median of r/q
        ratios = sorted(r / q for _, q, r in hits)
        shift0 = round(ratios[len(ratios) // 2])
        best_M, best_rsum, best_hits = M, sum(abs(r) for _, _, r in hits), hits
        for sh in range(shift0 - 3, shift0 + 4):
            M2 = M + sh
            if M2 < 1000:
                continue
            h2 = [(idx, q, T[idx] - q * M2) for idx, q, _ in hits]
            rs = sum(abs(r) for _, _, r in h2)
            # Prefer exact r==0 hits as tiebreaker
            zeros = sum(1 for _, _, r in h2 if r == 0)
            if (rs - zeros * 10) < (best_rsum - sum(1 for _, _, r in best_hits if r == 0) * 10):
                best_M, best_rsum, best_hits = M2, rs, h2
        key = frozenset(i for i, _, _ in best_hits)
        if key in seen_tsets:
            continue
        seen_tsets.add(key)
        results.append((best_M, best_hits))
    return results


def check_shared_all_5(puzzles: list[dict]) -> None:
    print("================ SHARED: CHECK ATOM & PREFIX STRUCTURE ON 6 PUZZLES ================")
    for pid in ["practice_0004", "practice_0015", "practice_0016", "practice_0017", "practice_0019", "practice_0026"]:
        p = next(x for x in puzzles if x["id"] == pid)
        T = p["targets"]
        print(f"\n=== {pid} ({p['design_tier']}) starts={p['starting_values']} nT={len(T)} ===")
        hubs = find_hub_moduli(T, max_q=100, max_p=2000, max_rel=5e-4)
        # Print top 8 hubs and pairwise GCDs among hubs!
        top_hubs = hubs[:10]
        for M, hits in top_hubs:
            qs = [q for _, q, _ in hits]
            rs = [r for _, _, r in hits]
            idxs = [i for i, _, _ in hits]
            print(f"  M={M:16d} ({M.bit_length():2d}b) hits={len(hits):2d} idxs={idxs} q={qs} r={rs}")
        # Pairwise GCDs among top_hubs (and exact factors)
        glist = []
        for i in range(len(top_hubs)):
            for j in range(i + 1, len(top_hubs)):
                g = math.gcd(top_hubs[i][0], top_hubs[j][0])
                if g >= 500:
                    glist.append((g, top_hubs[i][0], top_hubs[j][0]))
        if glist:
            print("  Pairwise hub GCDs >= 500:")
            for g, m1, m2 in glist[:8]:
                print(f"    gcd({m1}, {m2}) = {g} ({g.bit_length()}b) | m1/g={m1//g}, m2/g={m2//g}")


def check_mult_hubs(puzzles: list[dict]) -> None:
    print("\n================ MULTIPLICATIVE: HUB MODULI ON 6 PUZZLES ================")
    for pid in ["practice_0001", "practice_0007", "practice_0009", "practice_0010", "practice_0011", "practice_0014"]:
        p = next(x for x in puzzles if x["id"] == pid)
        T = p["targets"]
        print(f"\n=== {pid} ({p['design_tier']}) starts={p['starting_values']} nT={len(T)} ===")
        hubs = find_hub_moduli(T, max_q=100, max_p=2000, max_rel=5e-4)
        covered = set()
        for M, hits in hubs[:10]:
            qs = [q for _, q, _ in hits]
            rs = [r for _, _, r in hits]
            idxs = [i for i, _, _ in hits]
            covered.update(idxs)
            fac = full_factor(M)
            print(f"  M={M:14d} ({M.bit_length():2d}b) hits={len(hits):2d} idxs={idxs} q={qs} r={rs} | fac={fac}")
        print(f"  Total targets covered by top 10 hubs: {len(covered)}/{len(T)}")


def check_p0004_atoms(puzzles: list[dict]) -> None:
    print("\n================ SPECIAL CHECK: practice_0004 EXACT ATOMS ================")
    p = next(x for x in puzzles if x["id"] == "practice_0004")
    T = p["targets"]
    # Earlier we saw M=10974276, M=59021859, M=10050185, M=54214059712!
    # Wait: check sqrt(T[0]) = sqrt(1867940) = 1366.7!
    # Check 10974276 / 1367 = 8028! WAIT A SECOND!!
    # CHECK 10974276 = 2^2 * 3^2 * 223 * 1367!!
    # Wait: 59021859 / 8028 = 7352.000!!
    # HOLD EVERYTHING!!
    # 54214059712 = 64 * 17 * 59 * 919^2 = 7352^2 * 1003?!
    # CHECK 7352^2 = 54,051,904! 54214059712 / 7352^2 = 1003.000!!
    print("Checking 1367, 8028, 7352 in practice_0004:")
    a, b, c = 1367, 7352, 8028
    print(f"  a={a} ({a.bit_length()}b), b={b} ({b.bit_length()}b), c={c} ({c.bit_length()}b)")
    print(f"  a^2={a*a}, ab={a*b}, ac={a*c}, b^2={b*b}, bc={b*c}, c^2={c*c}")
    # Also check degree-3 monomials!
    monoms = {
        "a^2": a*a, "ab": a*b, "ac": a*c, "b^2": b*b, "bc": b*c, "c^2": c*c,
        "a^3": a**3, "a^2b": a*a*b, "a^2c": a*a*c, "ab^2": a*b*b, "abc": a*b*c,
        "ac^2": a*c*c, "b^3": b**3, "b^2c": b*b*c, "bc^2": b*c*c, "c^3": c**3,
    }
    for idx, t in enumerate(T):
        best = None
        for mname, mv in monoms.items():
            q, r = signed_mod(t, mv)
            if q >= 1:
                rel = abs(r) / mv
                if best is None or rel < best[0]:
                    best = (rel, mname, q, r)
        rel, mname, q, r = best
        print(f"  T[{idx:2d}] = {t:15d} | {mname:4s} * {q:6d} + ({r:+8d}) (rel={rel:.2e})")


def main() -> None:
    practice = load_puzzles(DATA_DIR / "practice_puzzles.csv")
    check_p0004_atoms(practice)
    check_shared_all_5(practice)
    check_mult_hubs(practice)


if __name__ == "__main__":
    main()
