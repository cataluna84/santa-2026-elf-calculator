"""Crack exact generative patterns of shared, multiplicative, and mixed puzzles."""
from __future__ import annotations

import ast
import csv
import math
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


def trial_factor(n: int, limit: int = 500000) -> tuple[dict[int, int], int]:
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
    p0, q0 = 0, 1
    p1, q1 = 1, 0
    x, y = a, b
    while y:
        k = x // y
        x, y = y, x % y
        p2 = k * p1 + p0
        q2 = k * q1 + q0
        if q2 > max_q:
            if q1 > 0:
                k_max = (max_q - q0) // q1
                if k_max > 0:
                    yield k_max * p1 + p0, k_max * q1 + q0
            break
        yield p2, q2
        p0, q0, p1, q1 = p1, q1, p2, q2


def signed_mod(t: int, m: int) -> tuple[int, int]:
    q = (t + m // 2) // m
    return q, t - q * m


def crack_shared_info_theory(puzzles: list[dict]) -> None:
    print("================ CRACK SHARED (INFO-THEORETIC CF + GCD) ================")
    shared = [p for p in puzzles if p["family"] == "shared"]
    for p in shared[:8]:
        T = p["targets"]
        n = len(T)
        print(f"\n=== {p['id']} ({p['design_tier']}) starts={p['starting_values']} nT={n} ===")
        cand_M = set()
        # Method 1: CF convergents between all pairs (i, j)
        for i in range(n):
            for j in range(i + 1, n):
                ti, tj = T[i], T[j]
                for num, den in cf_convergents(tj, ti, max_q=100):
                    if den == 0 or num == 0 or num > 500:
                        continue
                    M = round(ti / den)
                    if M < 500:
                        continue
                    ci = ti - den * M
                    cj = tj - num * M
                    # Information-theoretic check: |ci|, |cj| << M
                    if max(abs(ci), abs(cj)) * 200 < M:
                        # Refine M using weighted average (ti/den, tj/num)
                        M_est = round((ti * den + tj * num) / (den * den + num * num))
                        for d in range(-2, 3):
                            if M_est + d >= 500:
                                cand_M.add(M_est + d)
        # Also add exact pairwise GCDs >= 500
        for i in range(n):
            for j in range(i + 1, n):
                g = math.gcd(T[i], T[j])
                if g >= 500:
                    cand_M.add(g)

        # Score each M by total bits of surprise across targets where |r| < M/100 and |r| <= 50000
        scored = []
        for M in cand_M:
            bits_saved = 0.0
            hits = []
            for idx, t in enumerate(T):
                q, r = signed_mod(t, M)
                if q >= 1 and abs(r) <= min(50000, M // 100):
                    # Surprise = log2(M / (2*|r| + 1)) - log2(q) penalty?
                    # Actually, random t hits |r| <= R with prob (2R+1)/M.
                    # Penalize per-hit parameter bits log2(q+1) to avoid tiny M with huge q
                    surp = math.log2(M / (2 * abs(r) + 1)) - math.log2(q + 1)
                    if surp > 5.0:
                        bits_saved += surp
                        hits.append((idx, q, r))
            if len(hits) >= 2 and bits_saved > 20.0:
                scored.append((bits_saved, len(hits), M, hits))
        scored.sort(reverse=True)

        # Keep distinct target-sets (and refine M to maximize exact hits / minimize sum(|r|))
        seen = set()
        shown = []
        for bs, cnt, M, hits in scored:
            key = frozenset(idx for idx, _, _ in hits)
            if key in seen:
                continue
            seen.add(key)
            # Check if shifting M by +-50 improves sum(|r|)
            best_M, best_cost, best_hits = M, sum(abs(r) for _, _, r in hits), hits
            # Linear regression: t_i = q_i * M + r_i -> delta_M = median(r_i / q_i)
            ratios = sorted(r / q for _, q, r in hits)
            med_shift = round(ratios[len(ratios) // 2])
            for shift in range(med_shift - 5, med_shift + 6):
                M2 = M + shift
                if M2 < 500:
                    continue
                h2 = []
                for idx, q, _ in hits:
                    r2 = T[idx] - q * M2
                    h2.append((idx, q, r2))
                c2 = sum(abs(r2) for _, _, r2 in h2)
                if c2 < best_cost:
                    best_cost, best_M, best_hits = c2, M2, h2
            shown.append((bs, best_M, best_hits))
            if len(shown) >= 12:
                break

        for bs, M, hits in shown:
            fac, rem = trial_factor(M, 300000)
            print(
                f"  M={M:15d} ({M.bit_length():2d}b) score={bs:6.1f} hits={len(hits):2d} "
                f"idxs={[i for i,_,_ in hits]} q={[q for _,q,_ in hits]} r={[r for _,_,r in hits]} | fac={fac} rem={rem}"
            )


def crack_practice_0016(puzzles: list[dict]) -> None:
    print("\n================ SPECIAL DEEP DIVE: practice_0016 (shared) ================")
    p = next(x for x in puzzles if x["id"] == "practice_0016")
    T = p["targets"]
    print(f"starts={p['starting_values']} lim={p['value_limit']}")
    for idx, t in enumerate(T):
        print(f"  T[{idx:2d}] = {t:20d} ({t.bit_length():2d}b)")
    # Check pairwise ratios T[j]/T[i] with larger max_q=1000 and larger |r|!
    print("  Checking pairwise CF ratios with max_q=500, |r|/M < 1e-4:")
    hits = []
    for i in range(len(T)):
        for j in range(i + 1, len(T)):
            ti, tj = T[i], T[j]
            for num, den in cf_convergents(tj, ti, max_q=500):
                if den == 0 or num == 0 or num > 5000:
                    continue
                M = round(ti / den)
                if M < 10000:
                    continue
                ci = ti - den * M
                cj = tj - num * M
                if max(abs(ci), abs(cj)) * 10000 < M:
                    hits.append((max(abs(ci), abs(cj)) / M, i, j, den, num, M, ci, cj))
    hits.sort()
    for ratio, i, j, den, num, M, ci, cj in hits[:25]:
        print(f"    ({i:2d},{j:2d}) q=({den},{num}) M={M} ci={ci} cj={cj} rel={ratio:.2e}")


def crack_multiplicative_detail(puzzles: list[dict]) -> None:
    print("\n================ CRACK MULTIPLICATIVE: practice_0170 & practice_0001 ================")
    for pid in ["practice_0170", "practice_0001", "practice_0007", "practice_0009", "practice_0010", "practice_0014"]:
        p = next(x for x in puzzles if x["id"] == pid)
        T = p["targets"]
        print(f"\n=== {pid} ({p['design_tier']}) starts={p['starting_values']} nT={len(T)} ===")
        if pid == "practice_0170":
            for idx, t in enumerate(T):
                facs = []
                for c in range(-15, 16):
                    f, r = trial_factor(t + c, 1000)
                    if r == 1 and max(f.keys(), default=1) <= 100:
                        facs.append((c, f))
                print(f"  T[{idx:2d}]={t:6d} | small-c 100-smooth: {facs[:4]}")
        if pid == "practice_0001":
            # Check residues mod 727, 2908, 307, 17, 272, 2176!
            for d in [727, 2908, 1454, 307, 17, 272, 1088, 2176, 307 * 4, 307 * 8]:
                rems = [signed_mod(t, d)[1] for t in T]
                small = [(i, r) for i, r in enumerate(rems) if abs(r) <= 16]
                print(f"  mod {d:4d}: {len(small):2d}/{len(T)} within +-16 -> {small}")
        # General residue scan over d in [32, 4096] with |r| <= 50 and |r| <= 200 (normalized by z-score)
        for R in [8, 32, 128]:
            best = []
            n = len(T)
            for d in range(max(32, 4 * R), 4097):
                cnt = 0
                zcnt = 0
                for t in T:
                    r = t % d
                    if r == 0:
                        cnt += 1
                        zcnt += 1
                    elif r <= R or d - r <= R:
                        cnt += 1
                p0 = (2 * R + 1) / d
                mu = n * p0
                sd = math.sqrt(max(1e-9, n * p0 * (1 - p0)))
                z = (cnt - mu) / sd
                if cnt >= 5 and z >= 4.5:
                    best.append((z, cnt, zcnt, d))
            best.sort(reverse=True)
            print(f"  Residue scan R={R:3d} (top 8): {[(round(z,1), c, zc, d) for z, c, zc, d in best[:8]]}")


def crack_mixed_detail(puzzles: list[dict]) -> None:
    print("\n================ CRACK MIXED: practice_0114, practice_0002, practice_0003 ================")
    for pid in ["practice_0114", "practice_0002", "practice_0003", "practice_0012", "practice_0023", "practice_0025"]:
        p = next(x for x in puzzles if x["id"] == pid)
        T = p["targets"]
        n = len(T)
        print(f"\n=== {pid} ({p['design_tier']}) starts={p['starting_values']} nT={n} ===")
        # Check decade histogram
        dec = Counter(math.floor(math.log10(t)) for t in T)
        print("  Decade histogram:", dict(sorted(dec.items())))
        # Run CF pair scan on all targets
        hits = []
        for i in range(n):
            for j in range(i + 1, n):
                ti, tj = T[i], T[j]
                for num, den in cf_convergents(tj, ti, max_q=100):
                    if den == 0 or num == 0 or num > 500:
                        continue
                    M = round(ti / den)
                    if M < 1000:
                        continue
                    ci = ti - den * M
                    cj = tj - num * M
                    if max(abs(ci), abs(cj)) * 1000 < M and max(abs(ci), abs(cj)) <= 50000:
                        hits.append((max(abs(ci), abs(cj)) / M, i, j, den, num, M, ci, cj))
        hits.sort()
        print(f"  CF tight pairs (|r|<M/1000, <=50k): {len(hits)}")
        for ratio, i, j, den, num, M, ci, cj in hits[:10]:
            fac, rem = trial_factor(M, 100000)
            print(f"    ({i:2d},{j:2d}) q=({den},{num}) M={M} ci={ci} cj={cj} fac={fac} rem={rem}")


def main() -> None:
    practice = load_puzzles(DATA_DIR / "practice_puzzles.csv")
    crack_shared_info_theory(practice)
    crack_practice_0016(practice)
    crack_multiplicative_detail(practice)
    crack_mixed_detail(practice)


if __name__ == "__main__":
    main()
