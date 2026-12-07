"""Deep structural inspection of practice_puzzles.csv across all families."""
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


def trial_factor(n: int, limit: int = 100000) -> tuple[dict[int, int], int]:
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


def inspect_shared(puzzles: list[dict], limit_n: int = 6) -> None:
    print("================ SHARED FAMILY INSPECTION ================")
    shared = [p for p in puzzles if p["family"] == "shared"]
    for p in shared[:limit_n]:
        T = p["targets"]
        print(f"\n[{p['id']}] tier={p['design_tier']} starts={p['starting_values']} nT={len(T)} lim={p['value_limit']}")
        # Find exact GCDs >= 100
        gcds = Counter()
        for i in range(len(T)):
            for j in range(i + 1, len(T)):
                g = math.gcd(T[i], T[j])
                if g >= 100:
                    gcds[g] += 1
        print("  Top exact pairwise GCDs (>=100):", gcds.most_common(12))

        # Check close pairs (diff <= 5000) and affine pairs (m <= 64, |c| <= 5000)
        aff_edges = []
        for i in range(len(T)):
            for j in range(i + 1, len(T)):
                m = round(T[j] / T[i])
                if 1 <= m <= 64:
                    c = T[j] - m * T[i]
                    if abs(c) <= 5000:
                        aff_edges.append((i, j, m, c))
        print(f"  Affine pairs (m<=64,|c|<=5000): {len(aff_edges)} -> {aff_edges[:15]}")

        # For targets with exact GCDs or ratios, factor them
        exact_zero_mod = []
        for idx, t in enumerate(T):
            fac, rem = trial_factor(t, 200000)
            if rem == 1 or len(fac) > 0:
                big_f = {k: v for k, v in fac.items() if k >= 100}
                if big_f or rem == 1:
                    exact_zero_mod.append((idx, t, fac, rem))
        print("  Targets with large factors (<=2e5) or smooth:")
        for idx, t, fac, rem in exact_zero_mod[:15]:
            print(f"    T[{idx:2d}] = {t:18d} | fac={fac} rem={rem}")


def inspect_multiplicative(puzzles: list[dict], limit_n: int = 6) -> None:
    print("\n================ MULTIPLICATIVE FAMILY INSPECTION ================")
    mult = [p for p in puzzles if p["family"] == "multiplicative"]
    for p in mult[:limit_n]:
        T = p["targets"]
        print(f"\n[{p['id']}] tier={p['design_tier']} starts={p['starting_values']} nT={len(T)} lim={p['value_limit']}")
        # Factor every target exactly (up to 100000)
        prime_counts = Counter()
        smooth_cnt = 0
        for idx, t in enumerate(T):
            fac, rem = trial_factor(t, 50000)
            if rem == 1:
                smooth_cnt += 1
                for pr in fac:
                    prime_counts[pr] += 1
            if idx < 15 or rem == 1:
                print(f"    T[{idx:2d}] = {t:18d} | fac={fac} rem={rem}")
        print(f"  Exact 50k-smooth targets: {smooth_cnt}/{len(T)} | top primes: {prime_counts.most_common(12)}")

        # For non-smooth targets, search small |c| <= 128 where T+c is 4096-smooth!
        smooth_offset_hits = []
        atom_prime_votes = Counter()
        for idx, t in enumerate(T):
            best = None
            for c in range(0, 513):
                for sgn in ([0] if c == 0 else [1, -1]):
                    val = t + sgn * c
                    if val <= 1:
                        continue
                    fac, rem = trial_factor(val, 4096)
                    if rem == 1:
                        best = (sgn * c, fac)
                        break
                if best is not None:
                    break
            if best is not None:
                c_hit, fac = best
                smooth_offset_hits.append((idx, c_hit, fac))
                for pr in fac:
                    if pr >= 17:
                        atom_prime_votes[pr] += 1
        print(f"  4096-smooth T+c (|c|<=512): {len(smooth_offset_hits)}/{len(T)}")
        for idx, c_hit, fac in smooth_offset_hits[:12]:
            print(f"    T[{idx:2d}] + ({c_hit:+4d}) -> {fac}")
        print("  Co-occurring primes (>=17) in smooth T+c:", atom_prime_votes.most_common(15))


def inspect_mixed(puzzles: list[dict], limit_n: int = 6) -> None:
    print("\n================ MIXED FAMILY INSPECTION ================")
    mixed = [p for p in puzzles if p["family"] == "mixed"]
    for p in mixed[:limit_n]:
        T = p["targets"]
        # Look at log10 distribution of targets
        logs = [round(math.log10(t), 2) for t in T]
        max_log = math.log10(max(T))
        top_decade = [t for t in T if math.log10(t) >= math.floor(max_log)]
        lower = [t for t in T if math.log10(t) < math.floor(max_log)]
        print(f"\n[{p['id']}] tier={p['design_tier']} starts={p['starting_values']} nT={len(T)} lim={p['value_limit']}")
        print(f"  max_decade=10^{math.floor(max_log)} | in_top_decade={len(top_decade)} | below_top_decade={len(lower)}")
        print(f"  log10(T): {logs}")
        # Check GCDs and affine pairs in lower vs top_decade
        aff_lower = 0
        for i in range(len(lower)):
            for j in range(i + 1, len(lower)):
                m = round(lower[j] / lower[i])
                if 1 <= m <= 64 and abs(lower[j] - m * lower[i]) <= 5000:
                    aff_lower += 1
        aff_top = 0
        for i in range(len(top_decade)):
            for j in range(i + 1, len(top_decade)):
                m = round(top_decade[j] / top_decade[i])
                if 1 <= m <= 64 and abs(top_decade[j] - m * top_decade[i]) <= 5000:
                    aff_top += 1
        # Check smooth factors in lower
        gcds_lower = Counter()
        for i in range(len(lower)):
            for j in range(i + 1, len(lower)):
                g = math.gcd(lower[i], lower[j])
                if g >= 100:
                    gcds_lower[g] += 1
        print(f"  aff_pairs(lower)={aff_lower}, aff_pairs(top)={aff_top}, top_gcds(lower)={gcds_lower.most_common(6)}")


def inspect_independent_and_ceiling(puzzles: list[dict]) -> None:
    print("\n================ INDEPENDENT & CEILING INSPECTION ================")
    ind = [p for p in puzzles if p["family"] == "independent"]
    dec_counts = Counter()
    for p in ind:
        T = p["targets"]
        min_d = math.floor(math.log10(min(T)))
        max_d = math.floor(math.log10(max(T)))
        dec_counts[(min_d, max_d)] += 1
    print("Independent (floor(log10(minT)), floor(log10(maxT))) counts:", dict(sorted(dec_counts.items())))

    # Check value_limit / max(T) distribution across ALL families
    for fam in ["shared", "multiplicative", "mixed", "independent", "tiny"]:
        fl = [p for p in puzzles if p["family"] == fam]
        ratios = sorted(max(p["targets"]) / p["value_limit"] for p in fl)
        q = [ratios[int(q * (len(ratios) - 1))] for q in [0, 0.25, 0.5, 0.75, 0.9, 1.0]]
        # Also check how many targets per puzzle exceed 0.5*lim, 0.85*lim, 0.95*lim
        c50 = sum(1 for p in fl for t in p["targets"] if t > 0.5 * p["value_limit"])
        c85 = sum(1 for p in fl for t in p["targets"] if t > 0.85 * p["value_limit"])
        c95 = sum(1 for p in fl for t in p["targets"] if t > 0.95 * p["value_limit"])
        tot = sum(len(p["targets"]) for p in fl)
        print(f"  [{fam:14s}] maxT/lim quantiles (0/25/50/75/90/100%): {[round(x,3) for x in q]} | T>0.5:{c50}/{tot}, T>0.85:{c85}/{tot}, T>0.95:{c95}/{tot}")


def main() -> None:
    practice = load_puzzles(DATA_DIR / "practice_puzzles.csv")
    inspect_shared(practice, 5)
    inspect_multiplicative(practice, 5)
    inspect_mixed(practice, 5)
    inspect_independent_and_ceiling(practice)


if __name__ == "__main__":
    main()
