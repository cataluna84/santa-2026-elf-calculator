"""Reverse-engineer exact algebraic structure of shared, multiplicative, and mixed puzzles."""
from __future__ import annotations

import ast
import csv
import math
from collections import Counter, defaultdict
from fractions import Fraction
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


def trial_factor(n: int, limit: int = 200000) -> tuple[dict[int, int], int]:
    fac = {}
    d = 2
    while d * d <= n and d <= limit:
        if n % d == 0:
            e = 0
            while n % d == 0:
                n //= d
                e += 1
            fac[d] = e
        d += 1 if d == 2 else 2
    return fac, n


def cf_convergents(a: int, b: int, max_q: int = 2000):
    """Yield (p, q) convergents and semiconvergents of a/b with q <= max_q."""
    p0, q0 = 0, 1
    p1, q1 = 1, 0
    x, y = a, b
    while y:
        k = x // y
        x, y = y, x % y
        p2 = k * p1 + p0
        q2 = k * q1 + q0
        if q2 > max_q:
            # also check largest valid semiconvergent
            if q1 > 0:
                k_max = (max_q - q0) // q1
                if k_max > 0:
                    yield k_max * p1 + p0, k_max * q1 + q0
            break
        yield p2, q2
        p0, q0, p1, q1 = p1, q1, p2, q2


def analyze_shared_structure(puzzles: list[dict]) -> None:
    print("================ SHARED: CONTINUED-FRACTION ACD + MONOMIAL DISCOVERY ================")
    shared = [p for p in puzzles if p["family"] == "shared"]
    for p in shared[:8]:
        T = p["targets"]
        n = len(T)
        print(f"\n--- {p['id']} ({p['design_tier']}) starts={p['starting_values']} nT={n} ---")
        # For every pair (i, j), find small rational approximations T[j]/T[i] ≈ p/q
        # If T[j] = p*M + c_j and T[i] = q*M + c_i, then |q*T[j] - p*T[i]| = |q*c_j - p*c_i| is tiny!
        mod_votes = Counter()
        pair_hits = []
        for i in range(n):
            for j in range(i + 1, n):
                ti, tj = T[i], T[j]
                for num, den in cf_convergents(tj, ti, max_q=200):
                    if den == 0 or num == 0 or num > 2000:
                        continue
                    err = abs(den * tj - num * ti)
                    # Estimate M ≈ round(ti / den)
                    M = round(ti / den)
                    if M < 1000:
                        continue
                    ci = ti - den * M
                    cj = tj - num * M
                    # Tight test: |ci| and |cj| small relative to M
                    if max(abs(ci), abs(cj)) <= max(2000, M // 1000) and err <= max(den, num) * 5000:
                        # Refine M so ci and cj are minimized around 0
                        # Any shift M -> M + d changes ci -> ci - den*d, cj -> cj - num*d
                        # Wait: ci, cj might already be tiny!
                        if abs(ci) <= 20000 and abs(cj) <= 20000:
                            mod_votes[M] += 1
                            pair_hits.append((i, j, den, num, M, ci, cj))
        # Cluster nearby M votes (within +-5) because offsets can shift round(ti/den) by +-1!
        # Better: for each candidate M, test across ALL targets T[k] how many have small signed remainder mod M!
        cand_Ms = set()
        for M, _ in mod_votes.most_common(60):
            for d in range(-3, 4):
                if M + d > 100:
                    cand_Ms.add(M + d)

        # Score each candidate M by number of targets with |T % M| <= 5000 (and small quotient <= 5000)
        best_Ms = []
        for M in cand_Ms:
            hits = []
            for idx, t in enumerate(T):
                q = round(t / M)
                if q >= 1:
                    r = t - q * M
                    if abs(r) <= 5000:
                        hits.append((idx, q, r))
            if len(hits) >= 2:
                # Also prefer small sum(|r|) and exact hits (r==0)
                score = len(hits) * 100000 - sum(abs(r) for _, _, r in hits)
                best_Ms.append((score, len(hits), M, hits))
        best_Ms.sort(reverse=True)

        # Deduplicate overlapping M (keep highest score per covered target set)
        shown = []
        seen_sets = set()
        for score, cnt, M, hits in best_Ms:
            tset = frozenset(idx for idx, _, _ in hits)
            if tset in seen_sets:
                continue
            seen_sets.add(tset)
            shown.append((M, hits))
            if len(shown) >= 12:
                break

        for M, hits in shown:
            fac, rem = trial_factor(M, 200000)
            bits = M.bit_length()
            qs = [q for _, q, _ in hits]
            rs = [r for _, _, r in hits]
            idxs = [idx for idx, _, _ in hits]
            print(f"  M={M:15d} ({bits:2d}b) hits={len(hits):2d} idxs={idxs} | q={qs[:10]} r={rs[:10]} | fac={fac} rem={rem}")


def analyze_multiplicative_structure(puzzles: list[dict]) -> None:
    print("\n================ MULTIPLICATIVE: EXACT INSPECTION ================")
    mult = [p for p in puzzles if p["family"] == "multiplicative"]
    for p in mult[:6]:
        T = p["targets"]
        n = len(T)
        print(f"\n--- {p['id']} ({p['design_tier']}) starts={p['starting_values']} nT={n} ---")
        # First print factorizations of the LAST 10 targets (largest!)
        print("  Largest 10 targets factorized (trial <= 500k):")
        for idx in range(max(0, n - 10), n):
            fac, rem = trial_factor(T[idx], 500000)
            print(f"    T[{idx:2d}] = {T[idx]:18d} | fac={fac} rem={rem}")

        # Now scan candidate moduli d in [16, 4096] for residue concentration!
        # Specifically: how many targets have T % d == 0, or |signed_mod(T, d)| <= 32, or <= 256?
        zero_hits = []
        small16_hits = []
        for d in range(16, 4097):
            z = 0
            s16 = 0
            for t in T:
                r = t % d
                if r == 0:
                    z += 1
                    s16 += 1
                elif r <= 16 or d - r <= 16:
                    s16 += 1
            if z >= 3:
                zero_hits.append((z, d))
            # Expected random s16 for d is n * 33 / d. Compute z-score!
            p0 = min(1.0, 33.0 / d)
            mu = n * p0
            sd = math.sqrt(max(1e-9, n * p0 * (1 - p0)))
            zscore = (s16 - mu) / sd
            if s16 >= 5 and zscore >= 4.0:
                small16_hits.append((zscore, s16, z, d))
        zero_hits.sort(key=lambda x: (-x[0], -x[1]))
        small16_hits.sort(reverse=True)
        print("  Top d in [16..4096] with exact T%d==0 (>=3):", zero_hits[:15])
        print("  Top d in [16..4096] with |T mod d|<=16 (z>=4):", [(round(zs, 1), s, z, d) for zs, s, z, d in small16_hits[:15]])

        # ALSO check pairwise continued fractions on multiplicative!
        pair_mods = Counter()
        for i in range(n):
            for j in range(i + 1, n):
                ti, tj = T[i], T[j]
                for num, den in cf_convergents(tj, ti, max_q=100):
                    if den == 0 or num == 0 or num > 500:
                        continue
                    M = round(ti / den)
                    if M < 200:
                        continue
                    ci = ti - den * M
                    cj = tj - num * M
                    if abs(ci) <= 2000 and abs(cj) <= 2000:
                        pair_mods[M] += 1
        print("  Top CF pair moduli (|c|<=2000):", pair_mods.most_common(10))


def main() -> None:
    practice = load_puzzles(DATA_DIR / "practice_puzzles.csv")
    analyze_shared_structure(practice)
    analyze_multiplicative_structure(practice)


if __name__ == "__main__":
    main()
