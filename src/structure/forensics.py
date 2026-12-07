"""Forensic factorization and algebraic decomposition of practice puzzles."""
from __future__ import annotations

import ast
import csv
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

DATA_DIR = Path("/home/cataluna84/Documents/Workspace/santa_2026_kaggle/data")


def load_puzzles(path: Path) -> list[dict]:
    rows = []
    with path.open("r", newline="") as f:
        for r in csv.DictReader(f):
            row = {
                "id": r["id"],
                "starting_values": ast.literal_eval(r["starting_values"]),
                "targets": sorted(ast.literal_eval(r["targets"])),
                "value_limit": int(r["value_limit"]),
                "registers": int(r["registers"]),
            }
            if "family" in r:
                row["family"] = r["family"]
                row["design_tier"] = r["design_tier"]
                row["lower_bound"] = int(r["lower_bound"])
            rows.append(row)
    return rows


def is_prime(n: int) -> bool:
    if n < 2:
        return False
    for p in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if n == p:
            return True
        if n % p == 0:
            return False
    d, s = n - 1, 0
    while d % 2 == 0:
        d //= 2
        s += 1
    for a in (2, 325, 9375, 28178, 450775, 9780504, 1795265022):
        if a % n == 0:
            continue
        x = pow(a, d, n)
        if x == 1 or x == n - 1:
            continue
        for _ in range(s - 1):
            x = (x * x) % n
            if x == n - 1:
                break
        else:
            return False
    return True


def pollard_rho(n: int) -> int:
    if n % 2 == 0:
        return 2
    if n % 3 == 0:
        return 3
    for c in range(1, 100):
        x = 2
        y = 2
        d = 1
        while d == 1:
            x = (x * x + c) % n
            y = (y * y + c) % n
            y = (y * y + c) % n
            d = math.gcd(abs(x - y), n)
        if d != n:
            return d
    while True:
        x = random.randrange(2, n - 1)
        y = x
        c = random.randrange(1, n - 1)
        d = 1
        while d == 1:
            x = (x * x + c) % n
            y = (y * y + c) % n
            y = (y * y + c) % n
            d = math.gcd(abs(x - y), n)
        if d != n:
            return d


def full_factor(n: int) -> dict[int, int]:
    res: dict[int, int] = {}
    if n <= 1:
        return res
    for p in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47):
        while n % p == 0:
            res[p] = res.get(p, 0) + 1
            n //= p
    stack = [n] if n > 1 else []
    while stack:
        m = stack.pop()
        if m == 1:
            continue
        if is_prime(m):
            res[m] = res.get(m, 0) + 1
        else:
            d = pollard_rho(m)
            stack.append(d)
            stack.append(m // d)
    return dict(sorted(res.items()))


def signed_mod(t: int, m: int) -> tuple[int, int]:
    q = (t + m // 2) // m
    return q, t - q * m


def dissect_practice_0001(p: dict) -> None:
    print("================ FORENSICS: practice_0001 (multiplicative) ================")
    T = p["targets"]
    print(f"starts={p['starting_values']} lim={p['value_limit']}")
    # We saw 2908 and 2176 and 307 in T[29] = 2^8 * 3^3 * 5^2 * 17 * 307 * 727^2!
    # Check EVERY target: full factor of T[i] + c for |c| <= 20, picking the one with smallest max prime factor!
    prime_freq = Counter()
    all_best = []
    for idx, t in enumerate(T):
        best = None
        for c in range(-25, 26):
            v = t + c
            if v <= 1:
                continue
            fac = full_factor(v)
            max_p = max(fac.keys())
            score = (max_p, abs(c))
            if best is None or score < best[0]:
                best = (score, c, fac)
        _, c, fac = best
        all_best.append((idx, t, c, fac))
        for pr in fac:
            if pr >= 7:
                prime_freq[pr] += 1
        print(f"  T[{idx:2d}] = {t:16d} | best c={c:+3d} -> {fac}")
    print("Prime frequency (>=7) across best |c|<=25 smooth shifts:", prime_freq.most_common(20))


def dissect_multiplicative_smooth_c(puzzles: list[dict], pids: list[str], max_c: int = 32) -> None:
    print(f"\n================ FORENSICS: MULTIPLICATIVE SMALL-OFFSET SMOOTHNESS (|c|<={max_c}) ================")
    for pid in pids:
        p = next(x for x in puzzles if x["id"] == pid)
        T = p["targets"]
        print(f"\n--- {pid} ({p['design_tier']}) starts={p['starting_values']} nT={len(T)} ---")
        # Find primes >= 11 that appear across multiple targets when shifted by |c| <= max_c
        # Better: for each target, find the shift c in [-max_c, max_c] minimizing max_prime_factor(T+c)
        pf = Counter()
        hits = []
        for idx, t in enumerate(T):
            best = None
            for c in range(-max_c, max_c + 1):
                v = t + c
                if v <= 1:
                    continue
                fac = full_factor(v)
                mp = max(fac.keys())
                if best is None or (mp, abs(c)) < best[0]:
                    best = ((mp, abs(c)), c, fac)
            _, c, fac = best
            hits.append((idx, t, c, fac))
            for pr in fac:
                if pr >= 11:
                    pf[pr] += 1
        print("  Top co-occurring primes (>=11):", pf.most_common(12))
        for idx, t, c, fac in hits[:15]:
            print(f"    T[{idx:2d}]={t:16d} | c={c:+4d} -> {fac}")
        # Also print last 5
        for idx, t, c, fac in hits[-5:]:
            print(f"    T[{idx:2d}]={t:16d} | c={c:+4d} -> {fac}")


def dissect_shared_atoms(puzzles: list[dict], pids: list[str]) -> None:
    print("\n================ FORENSICS: SHARED FULL TARGET DISSECTION ================")
    for pid in pids:
        p = next(x for x in puzzles if x["id"] == pid)
        T = p["targets"]
        print(f"\n--- {pid} ({p['design_tier']}) starts={p['starting_values']} nT={len(T)} ---")
        # Check T[i] + c for |c| <= 16? Wait: in practice_0016 offsets were 17377 and 509992!
        # Let's check exact factorizations of T[i] for ALL targets first, especially those divisible by something nice!
        for idx, t in enumerate(T):
            fac = full_factor(t)
            # Check if t has multiple medium/large prime factors
            print(f"  T[{idx:2d}] = {t:19d} ({t.bit_length():2d}b) | fac={fac}")


def main() -> None:
    practice = load_puzzles(DATA_DIR / "practice_puzzles.csv")
    dissect_practice_0001(next(x for x in practice if x["id"] == "practice_0001"))
    dissect_multiplicative_smooth_c(practice, ["practice_0170", "practice_0007", "practice_0009", "practice_0010", "practice_0011", "practice_0014"], max_c=32)
    dissect_shared_atoms(practice, ["practice_0019", "practice_0016"])


if __name__ == "__main__":
    main()
