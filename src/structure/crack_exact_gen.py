"""Uncover the exact generative process of multiplicative, shared, and mixed puzzles."""
from __future__ import annotations

import math
from collections import Counter, defaultdict
from pathlib import Path

from forensics import full_factor, load_puzzles

DATA_DIR = Path("/home/cataluna84/Documents/Workspace/santa_2026_kaggle/data")


def inspect_p0001_deep(p: dict) -> None:
    print("=== DEEP INSPECTION: practice_0001 ===")
    T = p["targets"]
    print(f"starts = {p['starting_values']}")
    # Check pairwise ratios T[j]/T[i] up to small rational p/q (p, q <= 1000) with |q*T[j] - p*T[i]| small!
    # Wait: if T[i] = P_i + c_i and T[j] = P_j + c_j where P_j / P_i = p / q (rational of small num/den),
    # then q*T[j] - p*T[i] = q*c_j - p*c_i is TINY!
    print("\n1) Pairwise small-rational relations q*T[j] - p*T[i] ≈ 0 (p,q <= 200):")
    for i in range(len(T)):
        for j in range(i + 1, len(T)):
            ti, tj = T[i], T[j]
            # Continued fraction convergents of tj/ti
            p0, q0 = 0, 1
            p1, q1 = 1, 0
            x, y = tj, ti
            while y:
                k = x // y
                x, y = y, x % y
                p2, q2 = k * p1 + p0, k * q1 + q0
                if q2 > 200 or p2 > 2000:
                    break
                err = abs(q2 * tj - p2 * ti)
                if err <= 500 * max(p2, q2) and err * 1000 < ti * p2:
                    print(f"  ({i:2d},{j:2d}) {q2}*T[{j}] - {p2}*T[{i}] = {q2*tj - p2*ti:+8d} | T[{i}]={ti} T[{j}]={tj}")
                    break
                p0, q0, p1, q1 = p1, q1, p2, q2

    # 2) For every target, check T[i] + c for |c| <= 100 and list ALL shifts where ALL prime factors <= 1000
    print("\n2) For each target of practice_0001, shifts |c|<=100 giving B-smooth (B=1000) with few distinct primes:")
    prime_co = Counter()
    for idx, t in enumerate(T):
        cands = []
        for c in range(-100, 101):
            v = t + c
            if v <= 1:
                continue
            fac = full_factor(v)
            mp = max(fac.keys())
            if mp <= 1000:
                # Score by number of prime factors >= 11, or sum of distinct primes >= 7
                big_ps = [pr for pr in fac if pr >= 7]
                cands.append((len(big_ps), mp, abs(c), c, fac))
        cands.sort()
        if cands:
            print(f"  T[{idx:2d}]={t:16d} | top3: {[(c, f) for _, _, _, c, f in cands[:3]]}")
            for pr in cands[0][4]:
                if pr >= 7:
                    prime_co[pr] += 1
        else:
            print(f"  T[{idx:2d}]={t:16d} | NO 1000-smooth in |c|<=100")
    print("Top primes in best smooth shifts:", prime_co.most_common(15))

    # 3) Check what 221447, 60037, 757, 19682 look like!
    print("\n3) Check special quotients in practice_0001:")
    for name, val in [("T[13]/2176", T[13] // 2176), ("T[24]/58752", T[24] // 58752), ("T[27]/2176", T[27] // 2176), ("T[27]/(2176*288)", T[27] // (2176 * 288))]:
        print(f"  {name} = {val}")
        for c in range(-30, 31):
            f = full_factor(val + c)
            if max(f.keys()) <= 800 and len([k for k in f if k >= 7]) <= 3:
                print(f"    val + ({c:+3d}) = {val+c} -> {f}")


def inspect_p0004_shared_full(p: dict) -> None:
    print("\n=== DEEP INSPECTION: practice_0004 (shared) ===")
    T = p["targets"]
    print(f"starts = {p['starting_values']}")
    for idx, t in enumerate(T):
        print(f"  T[{idx:2d}] = {t:15d} | fac = {full_factor(t)}")


def inspect_p0006_shared_full(p: dict) -> None:
    print("\n=== DEEP INSPECTION: practice_0006 (shared, medium) ===")
    T = p["targets"]
    print(f"starts = {p['starting_values']}")
    # We already guessed a=213, b=572! Check ALL 9 targets in terms of a=213, b=572:
    a, b = 213, 572
    monoms = {"1": 1, "a": a, "b": b, "a^2": a*a, "ab": a*b, "b^2": b*b, "a^3": a**3, "a^2b": a*a*b, "ab^2": a*b*b, "b^3": b**3}
    for idx, t in enumerate(T):
        best = None
        for mname, mv in monoms.items():
            if mv == 1: continue
            q = round(t / mv)
            if q >= 1:
                r = t - q * mv
                if best is None or (abs(r) + q) < best[0]:
                    best = (abs(r) + q, mname, q, r)
        print(f"  T[{idx}] = {t:10d} -> {best[2]} * {best[1]} + ({best[3]:+d})")


def inspect_p0019_shared_atoms(p: dict) -> None:
    print("\n=== DEEP INSPECTION: practice_0019 (shared, hard) ===")
    T = p["targets"]
    print(f"starts = {p['starting_values']}")
    # Earlier we found:
    # M1 = 36553053514 = 2 * 199 * 233 * 277 * 1423 = 92734 * 394171
    # M2 = 50923948760 = 2^3 * 5 * 199 * 233 * 27457 = 92734 * 549140
    # Wait: what is 216455061765 (from T[7], T[8], T[9])?
    # Check 216455061765 / 394171 = 549140.000!!
    # OH!! 394171 * 549140 = 216,455,061,740!!
    a = 92734     # = 2 * 199 * 233 (or 46367? Let's check!)
    b = 394171    # = 277 * 1423
    c = 549140    # = 20 * 27457
    print(f"Test atoms: a={a} ({a.bit_length()}b), b={b} ({b.bit_length()}b), c={c} ({c.bit_length()}b)")
    print(f"  a*b = {a*b}")
    print(f"  a*c = {a*c}")
    print(f"  b*c = {b*c}")
    print(f"  a^2 = {a*a}")
    print(f"  b^2 = {b*b}")
    print(f"  c^2 = {c*c}")
    print(f"  a*b*c = {a*b*c}")
    monoms = {
        "a^2": a*a, "b^2": b*b, "c^2": c*c,
        "ab": a*b, "ac": a*c, "bc": b*c,
        "a^3": a**3, "a^2b": a*a*b, "a^2c": a*a*c,
        "ab^2": a*b*b, "abc": a*b*c, "ac^2": a*c*c,
        "b^3": b**3, "b^2c": b*b*c, "bc^2": b*c*c, "c^3": c**3,
    }
    for idx, t in enumerate(T):
        matches = []
        for mname, mv in monoms.items():
            q = round(t / mv)
            if 1 <= q <= 2000:
                r = t - q * mv
                if abs(r) <= max(100000, mv // 10000):
                    matches.append((abs(r) / mv, mname, q, r))
        matches.sort()
        if matches:
            _, mname, q, r = matches[0]
            print(f"  T[{idx:2d}] = {t:20d} -> {q:4d} * {mname:4s} + ({r:+10d})")
        else:
            print(f"  T[{idx:2d}] = {t:20d} -> UNMATCHED (t/abc={t/(a*b*c):.4f}, t/a^2={t/(a*a):.2f}, t/b^2={t/(b*b):.2f}, t/c^2={t/(c*c):.2f})")


def main() -> None:
    practice = load_puzzles(DATA_DIR / "practice_puzzles.csv")
    inspect_p0006_shared_full(next(x for x in practice if x["id"] == "practice_0006"))
    inspect_p0019_shared_atoms(next(x for x in practice if x["id"] == "practice_0019"))
    inspect_p0001_deep(next(x for x in practice if x["id"] == "practice_0001"))


if __name__ == "__main__":
    main()
