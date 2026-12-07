"""Clean-room Multiplicative-Family Structural Decoder:
1. Smooth-offset factorization (T_i + c for small |c| <= C_max)
2. Shared prime / prime-power / composite-atom voting across targets
3. Exact pairwise GCD factor graph + LLL-ACD hub factorization
4. Subset-product / factor-peeling coverage benchmark across ALL 40 multiplicative + 45 independent puzzles.
"""
from __future__ import annotations

import math
from collections import Counter, defaultdict
from pathlib import Path

from forensics import full_factor, load_puzzles
from shared_decoder import discover_mdl_hubs

DATA_DIR = Path("/home/cataluna84/Documents/Workspace/santa_2026_kaggle/data")


def trial_smooth_part(n: int, B: int = 2000) -> tuple[dict[int, int], int]:
    """Extract all prime factors <= B and return (small_factors, cofactor)."""
    fac: dict[int, int] = {}
    x = n
    for p in (2, 3, 5):
        if x % p == 0:
            e = 0
            while x % p == 0:
                x //= p
                e += 1
            fac[p] = e
    d = 7
    step = 4
    while d * d <= x and d <= B:
        if x % d == 0:
            e = 0
            while x % d == 0:
                x //= d
                e += 1
            fac[d] = e
        d += step
        step = 6 - step
    if x > 1 and x <= B:
        fac[x] = fac.get(x, 0) + 1
        x = 1
    return fac, x


def best_smooth_shift(t: int, max_c: int = 32, B: int = 256) -> tuple[int, int, dict[int, int]]:
    """Find shift c in [-max_c, max_c] minimizing the unfactored cofactor of (t + c) over primes <= B.
    Prefers exact B-smooth (cofactor == 1) with smallest |c|; ties broken by smallest |c|.
    Returns (c, cofactor, small_factors).
    """
    best = (0, t, {})
    best_key = (1, t, 0)  # (is_not_smooth, cofactor_bits_plus_c_pen, abs(c))
    # Scan c = 0, +1, -1, +2, -2, ...
    shifts = [0]
    for k in range(1, max_c + 1):
        shifts.append(k)
        shifts.append(-k)
    for c in shifts:
        v = t + c
        if v <= 1:
            continue
        fac, cof = trial_smooth_part(v, B)
        if cof == 1:
            return c, 1, fac
        # Key: prefer much smaller cofactor, penalizing |c| slightly
        pen = cof.bit_length() + (0 if c == 0 else (abs(c).bit_length() + 1))
        key = (1, pen, abs(c))
        if key < best_key:
            best_key = key
            best = (c, cof, fac)
    return best


def dissect_mult_puzzle(p: dict) -> None:
    T = p["targets"]
    print(f"\n=== {p['id']} ({p['design_tier']}) starts={p['starting_values']} nT={len(T)} ===")
    prime_votes: Counter[int] = Counter()
    exact_smooth_256 = 0
    shift_smooth_256 = 0
    shift_smooth_4096 = 0
    for i, t in enumerate(T):
        f0 = full_factor(t)
        lp0 = max(f0)
        if lp0 <= 256:
            exact_smooth_256 += 1
        c256, cof256, fac256 = best_smooth_shift(t, max_c=64, B=256)
        c4096, cof4096, fac4096 = best_smooth_shift(t, max_c=64, B=4096)
        if cof256 == 1:
            shift_smooth_256 += 1
        if cof4096 == 1:
            shift_smooth_4096 += 1
            for pr in fac4096:
                if pr >= 7:
                    prime_votes[pr] += 1
        else:
            for pr in f0:
                if pr >= 7:
                    prime_votes[pr] += 1
        if i < 12 or i >= len(T) - 4:
            if cof4096 == 1:
                print(f"  T[{i:2d}]={t:14d} ({t.bit_length():2d}b) | c={c4096:+3d} -> 4096-SMOOTH: {fac4096}")
            else:
                print(f"  T[{i:2d}]={t:14d} ({t.bit_length():2d}b) | EXACT={f0} | best_c={c4096:+3d} cof={cof4096}")
    print(f"  Summary: exact<=256: {exact_smooth_256}/{len(T)} | shift<=256(|c|<=64): {shift_smooth_256}/{len(T)} | shift<=4096(|c|<=64): {shift_smooth_4096}/{len(T)}")
    print(f"  Top prime votes (>=7): {prime_votes.most_common(12)}")


def build_mult_atom_decoder(
    T: list[int],
    starts: list[int],
    max_c: int = 32,
    B_smooth: int = 4096,
) -> dict:
    """Clean-room multiplicative decoder combining:
    (1) Exact & shifted smooth factorization (|c| <= max_c, primes <= B_smooth)
    (2) Exact pairwise GCDs & MDL-ACD hub prime factors (recovers 10-20b non-smooth atoms!)
    (3) Shared prime/atom basis selection -> explains each T_i as (product of basis atoms & small primes) + c_i
    """
    n = len(T)
    # Harvest candidate large primes (> 31) from:
    # (a) exact factors of T_i that appear in >= 2 targets (via pairwise GCDs!)
    # (b) factors of MDL-ACD hubs (catches primes dividing T_i + c_i!)
    # (c) shifted 4096-smooth factorizations (|c| <= max_c)
    cand_primes: Counter[int] = Counter()
    target_best_shift: list[tuple[int, int, dict[int, int]]] = []

    # Step 1: exact pairwise GCDs
    for i in range(n):
        for j in range(i + 1, n):
            g = math.gcd(T[i], T[j])
            if g > 1:
                for pr in full_factor(g):
                    if pr > 31:
                        cand_primes[pr] += 1

    # Step 2: shifted smooth scan (|c| <= max_c, B = B_smooth)
    for t in T:
        c, cof, fac = best_smooth_shift(t, max_c=max_c, B=B_smooth)
        target_best_shift.append((c, cof, fac))
        if cof == 1:
            for pr in fac:
                if pr > 31:
                    cand_primes[pr] += 2

    # Step 3: MDL-ACD hubs (fast trial budget)
    hubs = discover_mdl_hubs(T, n_lll_trials=60, min_mdl=10.0)
    hub_divisors: list[int] = []
    for sc, d, hits in hubs[:15]:
        if sc >= 10.0:
            hub_divisors.append(d)
            if d < 10**13:
                for pr in full_factor(d):
                    if pr > 31:
                        cand_primes[pr] += len(hits)

    # Select recurring hidden prime atoms (appear in >= 2 distinct targets via exact or shifted mod)
    recurring_atoms: list[tuple[int, int]] = []  # (hit_count, prime)
    tested_primes = [pr for pr, _ in cand_primes.most_common(60)]
    for pr in tested_primes:
        # Count targets with |T mod pr| <= max_c (and require genuine surprise: (2*max_c+1)/pr < 0.25)
        if 2 * max_c + 1 >= pr * 0.25:
            # For small primes (32..256), only count exact or shifted-smooth hits!
            exact_hits = sum(1 for t in T if t % pr == 0)
            smooth_hits = sum(1 for c, cof, fac in target_best_shift if cof == 1 and pr in fac)
            hits = max(exact_hits, smooth_hits)
            if hits >= 3:
                recurring_atoms.append((hits, pr))
        else:
            hits = 0
            for t in T:
                r = t % pr
                ar = min(r, pr - r)
                if ar <= max_c:
                    hits += 1
            if hits >= 2:
                recurring_atoms.append((hits, pr))
    recurring_atoms.sort(reverse=True)
    atom_set = {pr for _, pr in recurring_atoms[:16]}

    # Evaluate genuine compression coverage per target:
    # A target T_i is "multiplicatively explained" if either:
    # (A) T_i + c (|c| <= max_c) factors completely over {primes <= 31} U atom_set (with log2(T_i) >= 14 and nontrivial savings), OR
    # (B) T_i is covered by a strong MDL hub (sc >= 12)
    mdl_cov = set()
    for sc, d, hits in hubs:
        if sc >= 12.0:
            mdl_cov.update(i for i, _, _ in hits)

    smooth_exact_cov = set()
    smooth_shift_cov = set()
    basis_cov = set()
    allowed_small = {2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31} | atom_set

    for idx, t in enumerate(T):
        c0, cof0, fac0 = trial_smooth_part(t, 4096)[1], 0, {}
        f_exact, cof_e = trial_smooth_part(t, 4096)
        if cof_e == 1:
            smooth_exact_cov.add(idx)
        c, cof, fac = target_best_shift[idx]
        if cof == 1:
            smooth_shift_cov.add(idx)
            # Check if all primes of (t + c) are in allowed_small (small primes <=31 + recurring atoms)
            if set(fac.keys()).issubset(allowed_small):
                basis_cov.add(idx)
        else:
            # Also check if t + c factors over allowed_small when cof is in atom_set or factors over atom_set!
            # Check dividing out known large atoms from t + c for |c| <= max_c
            for pr in sorted(atom_set, reverse=True):
                if pr <= 4096:
                    continue
                r = t % pr
                c_cand = -r if r <= pr - r else (pr - r)
                if abs(c_cand) <= max_c:
                    v = t + c_cand
                    # Strip all primes in allowed_small
                    for p_al in allowed_small:
                        while v % p_al == 0:
                            v //= p_al
                    if v == 1:
                        basis_cov.add(idx)
                        break

    combined = basis_cov | mdl_cov
    return {
        "nT": n,
        "exact_4096": len(smooth_exact_cov),
        "shift_4096": len(smooth_shift_cov),
        "basis_cov": len(basis_cov),
        "mdl_cov": len(mdl_cov),
        "combined_cov": len(combined),
        "n_atoms": len(atom_set),
        "top_atoms": recurring_atoms[:8],
    }


def main() -> None:
    practice = load_puzzles(DATA_DIR / "practice_puzzles.csv")
    by_id = {p["id"]: p for p in practice}

    # Deep dissect 4 missed multiplicative puzzles first
    for pid in ["practice_0007", "practice_0009", "practice_0011", "practice_0170"]:
        dissect_mult_puzzle(by_id[pid])

    # Benchmark across ALL 40 multiplicative + ALL 45 independent (negative control!) + 51 shared + 48 mixed
    print("\n=== MULTIPLICATIVE DECODER BENCHMARK ACROSS ALL FAMILIES (|c|<=32, B=4096) ===")
    for fam in ["multiplicative", "shared", "mixed", "independent", "tiny"]:
        plist = [p for p in practice if p["family"] == fam]
        tot_t = tot_ex = tot_sh = tot_bas = tot_mdl = tot_comb = 0
        det_puz = 0
        low_cov = []
        for p in plist:
            r = build_mult_atom_decoder(p["targets"], p["starting_values"], max_c=32, B_smooth=4096)
            tot_t += r["nT"]
            tot_ex += r["exact_4096"]
            tot_sh += r["shift_4096"]
            tot_bas += r["basis_cov"]
            tot_mdl += r["mdl_cov"]
            tot_comb += r["combined_cov"]
            if r["combined_cov"] >= max(3, int(0.35 * r["nT"])):
                det_puz += 1
            elif fam == "multiplicative":
                low_cov.append((p["id"], p["design_tier"], r["combined_cov"], r["nT"], r["shift_4096"], r["top_atoms"][:4]))
        print(
            f"  [{fam:14s}] n={len(plist):2d} | det(>=35%T): {det_puz:2d}/{len(plist):2d} "
            f"| exact4096: {100*tot_ex/tot_t:5.1f}% | shift4096: {100*tot_sh/tot_t:5.1f}% "
            f"| basis: {100*tot_bas/tot_t:5.1f}% | MDL: {100*tot_mdl/tot_t:5.1f}% "
            f"| COMBINED: {tot_comb:4d}/{tot_t:4d} ({100*tot_comb/tot_t:5.1f}%)"
        )
        if low_cov:
            print(f"     mult low_cov (<35%): {low_cov[:10]}")


if __name__ == "__main__":
    main()
