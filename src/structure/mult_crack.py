"""Test true offset & hidden-atom structure on multiplicative and shared puzzles."""
from __future__ import annotations

import ast
import csv
import math
from collections import Counter, defaultdict
from pathlib import Path

from forensics import full_factor, load_puzzles

DATA_DIR = Path("/home/cataluna84/Documents/Workspace/santa_2026_kaggle/data")


def test_p0001_true_offsets(p: dict) -> None:
    print("=== practice_0001: check T[i] - r where r = signed_mod(T[i], 2908) or 2176 ===")
    T = p["targets"]
    print(f"starts = {p['starting_values']}")
    for idx, c in [(7, 12), (17, 15), (18, -15), (23, 6), (25, -15), (28, -1), (29, 0), (13, 0), (24, 0), (27, 0)]:
        v = T[idx] + c
        print(f"  T[{idx:2d}] + ({c:+3d}) = {v:16d} | fac = {full_factor(v)}")

    # Now check ALL shifts c in [-32, 32] across ALL targets of practice_0001:
    # Count how many DISTINCT targets have a prime p (or prime power / divisor) dividing T[i] + c!
    # Wait: if |c| is drawn from a small set (like starts, or small ints <= 32), let's see which primes >= 100 appear in MANY targets!
    print("\n--- Co-occurring primes >= 50 across ALL (i, c) with |c| <= 16 in practice_0001 ---")
    prime_targets: dict[int, set[int]] = defaultdict(set)
    prime_hits: dict[int, list[tuple[int, int, dict[int, int]]]] = defaultdict(list)
    for idx, t in enumerate(T):
        for c in range(-16, 17):
            v = t + c
            if v <= 1:
                continue
            fac = full_factor(v)
            for pr in fac:
                if pr >= 50:
                    prime_targets[pr].add(idx)
                    prime_hits[pr].append((idx, c, fac))
    ranked = sorted(prime_targets.items(), key=lambda kv: (-len(kv[1]), -kv[0]))
    for pr, tset in ranked[:20]:
        if len(tset) >= 5:
            print(f"  prime {pr:5d}: {len(tset):2d}/30 targets -> sample (idx, c): {[(i, c) for i, c, _ in prime_hits[pr][:10]]}")


def test_mult_true_primes(puzzles: list[dict], pids: list[str], max_c: int = 32) -> None:
    print(f"\n=== MULTIPLICATIVE: Prime-voting over ALL |c| <= {max_c} ===")
    for pid in pids:
        p = next(x for x in puzzles if x["id"] == pid)
        T = p["targets"]
        n = len(T)
        # Compute z-score of each prime p >= 50 appearing in T[i] + c for some |c| <= max_c!
        # Prob a random number has a multiple of p in [t - max_c, t + max_c] is min(1, (2*max_c + 1)/p).
        prime_tsets: dict[int, list[tuple[int, int]]] = defaultdict(list)
        for idx, t in enumerate(T):
            seen_p = set()
            for c in range(-max_c, max_c + 1):
                v = t + c
                if v <= 1:
                    continue
                fac = full_factor(v)
                for pr in fac:
                    if pr >= 3 * max_c and pr not in seen_p:
                        seen_p.add(pr)
                        prime_tsets[pr].append((idx, c))
        scored = []
        for pr, hits in prime_tsets.items():
            cnt = len(hits)
            if cnt < 4:
                continue
            p0 = min(0.99, (2 * max_c + 1) / pr)
            mu = n * p0
            sd = math.sqrt(n * p0 * (1 - p0))
            z = (cnt - mu) / sd
            if z >= 3.5:
                scored.append((z, cnt, pr, hits))
        scored.sort(reverse=True)
        print(f"\n--- {pid} ({p['design_tier']}) starts={p['starting_values']} nT={n} ---")
        for z, cnt, pr, hits in scored[:10]:
            print(f"  p={pr:6d} z={z:5.1f} cnt={cnt:2d}/{n} | (idx,c)={hits[:12]}")


def check_p0001_all_targets_with_candidates(p: dict) -> None:
    print("\n=== Deep check: ALL targets of practice_0001 for larger |c| or composite atoms ===")
    T = p["targets"]
    # Wait: look at T[7]+12, T[17]+15, T[18]-15, T[23]+6, T[25]-15, T[28]-1, T[29]!
    # Also check ALL pairs of targets for gcd(T[i]+c1, T[j]+c2) where |c1|,|c2| <= 32?
    # Better yet: look at ALL divisors of T[25]-15 and T[29] and T[18]-15!
    # Wait: what about T[0..12] in practice_0001? Why did none of them hit 727 within +-16?
    # Let's check T[i] mod 727 and T[i] mod 307 and T[i] mod 17 and T[i] mod 2908 for ALL 30 targets!
    for idx, t in enumerate(T):
        r727 = t % 727
        if r727 > 363: r727 -= 727
        r307 = t % 307
        if r307 > 153: r307 -= 307
        r2908 = t % 2908
        if r2908 > 1454: r2908 -= 2908
        r2176 = t % 2176
        if r2176 > 1088: r2176 -= 2176
        print(f"  T[{idx:2d}]={t:16d} | %727={r727:+4d} | %2908={r2908:+5d} | %307={r307:+4d} | %2176={r2176:+5d}")


def main() -> None:
    practice = load_puzzles(DATA_DIR / "practice_puzzles.csv")
    p1 = next(x for x in practice if x["id"] == "practice_0001")
    test_p0001_true_offsets(p1)
    check_p0001_all_targets_with_candidates(p1)
    test_mult_true_primes(practice, ["practice_0001", "practice_0007", "practice_0009", "practice_0010", "practice_0011", "practice_0014", "practice_0170"], max_c=32)


if __name__ == "__main__":
    main()
