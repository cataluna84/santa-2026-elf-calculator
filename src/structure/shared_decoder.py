"""Clean-room Shared-Family Structural Decoder (MDL-scored Multi-Scale ACD + CF + isqrt + Atom/Monomial Recovery)."""
from __future__ import annotations

import math
import random
from collections import Counter, defaultdict
from pathlib import Path

from forensics import full_factor, load_puzzles
from lll_acd_proto import sda_acd_candidates
from systematics import cf_convergents, signed_mod

DATA_DIR = Path("/home/cataluna84/Documents/Workspace/santa_2026_kaggle/data")


def mdl_score_divisor(T: list[int], d: int) -> tuple[float, list[tuple[int, int, int]]]:
    """Information-theoretic MDL compression gain (in bits) of expressing a subset of T as q_i * d + r_i."""
    if d < 16:
        return -1e9, []
    logd = math.log2(d)
    hits: list[tuple[float, int, int, int]] = []
    for idx, t in enumerate(T):
        if 2 * t < d:
            continue
        q, r = signed_mod(t, d)
        if q <= 0:
            continue
        ar = abs(r)
        if ar * 4 >= d:
            continue
        t_bits = math.log2(t + 1)
        q_bits = math.log2(q + 1)
        r_bits = 0.0 if ar == 0 else (math.log2(ar + 1) + 1.5)
        indiv = t_bits - (q_bits + r_bits + 2.0)
        if indiv > 1.5:
            hits.append((indiv, idx, q, r))
    if len(hits) < 2:
        return -1e9, []
    hits.sort(reverse=True)
    n = len(T)
    best_mdl = -1e9
    best_k = 0
    cum = 0.0
    for k, (indiv, idx, q, r) in enumerate(hits, 1):
        cum += indiv
        if k >= 2:
            comb_bits = (math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)) / math.log(2.0)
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
    min_mdl: float = 10.0,
) -> list[tuple[float, int, list[tuple[int, int, int]]]]:
    """Harvest structural hubs using Exact GCD + Direct Target Hubs + Pairwise CF + isqrt + Multi-scale LLL SDA-ACD."""
    rng = random.Random(seed)
    n = len(T)
    cands: set[int] = set()

    # 0) Targets themselves (catches T[j] = q * T[i] + r directly, including close pairs q=1!)
    for t in T:
        if t >= 32:
            cands.add(t)

    # 1) Exact pairwise GCDs >= 32
    for i in range(n):
        for j in range(i + 1, n):
            g = math.gcd(T[i], T[j])
            if g >= 32:
                cands.add(g)

    # 2) Pairwise CF convergents (bounded q and strict MDL-friendly residual)
    for i in range(n):
        for j in range(i + 1, n):
            ti, tj = T[i], T[j]
            for p, q in cf_convergents(tj, ti, max_q=128):
                if q == 0 or p == 0 or p > 4096:
                    continue
                M = round((ti * q + tj * p) / (q * q + p * p))
                if M < 32:
                    continue
                ri = ti - q * M
                rj = tj - p * M
                if (abs(ri) + 1) * (abs(rj) + 1) * 128 < M:
                    cands.add(M)

    # 3) Square roots of targets AND of t // k for small k (e.g., T = 4*a^2 + r!)
    for t in T:
        for k in (1, 2, 3, 4, 6, 8, 9):
            s = math.isqrt(round(t / k))
            for ds in (-1, 0, 1):
                d = s + ds
                if d >= 64 and (abs(t - k * d * d) + 1) * 32 < d * d:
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

    # Score initial candidates
    prelim = []
    for d in cands:
        sc, hits = mdl_score_divisor(T, d)
        if sc >= min_mdl:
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
    # 5) Split top hubs via pairwise GCDs, small divisors, and isqrt to uncover base atoms
    top_ds = [d for _, d, _ in prelim[:40]]
    extra: set[int] = set()
    for i in range(len(top_ds)):
        for j in range(i + 1, len(top_ds)):
            g = math.gcd(top_ds[i], top_ds[j])
            if g >= 32 and g not in cands:
                extra.add(g)
        for k in range(2, 25):
            if top_ds[i] % k == 0 and top_ds[i] // k >= 32:
                extra.add(top_ds[i] // k)
        s = math.isqrt(top_ds[i])
        if s >= 32 and abs(top_ds[i] - s * s) <= 4 * s:
            extra.add(s)

    for d in extra:
        sc, hits = mdl_score_divisor(T, d)
        if sc >= min_mdl:
            prelim.append((sc, d, hits))

    prelim.sort(reverse=True)
    seen_d = set()
    out = []
    for sc, d, hits in prelim:
        if d in seen_d:
            continue
        seen_d.add(d)
        out.append((sc, d, hits))
    return out


def extract_shared_atoms(T: list[int], hubs: list[tuple[float, int, list[tuple[int, int, int]]]]) -> dict:
    """Attempt to recover 2-3 hidden base atoms {a, b, (c)} whose degree-2 monomials explain T."""
    # Candidate atoms come from:
    # (a) isqrt(T_i) where |T_i - s^2| is small (<= 4*s or <= 10^4)
    # (b) hubs themselves (if bit_length <= 26)
    # (c) quotients M_j / a for candidate atoms a
    atom_cands: set[int] = set()
    for t in T:
        for k in (1, 2, 4, 9):
            if t < 64 * k:
                continue
            s = math.isqrt(round(t / k))
            if s >= 32 and abs(t - k * s * s) <= max(2048, s // 4):
                atom_cands.add(s)
    for sc, d, hits in hubs[:25]:
        if sc < 10.0:
            continue
        if 32 <= d <= (1 << 28):
            atom_cands.add(d)
        s = math.isqrt(d)
        if s >= 32 and abs(d - s * s) <= max(2048, s // 2):
            atom_cands.add(s)

    # Also refine atom candidates by looking at near-square targets and dividing other hubs/targets
    base_atoms = sorted(atom_cands)
    derived: set[int] = set()
    for a in base_atoms[:60]:
        for t in T[:16]:
            q, r = signed_mod(t, a)
            if q >= 32 and abs(r) <= max(4096, a // 4):
                derived.add(q)
                # Also check small divisors of q
                for k in (2, 3, 4, 6, 8, 9, 12):
                    if q % k == 0 and q // k >= 32:
                        derived.add(q // k)
    atom_cands.update(derived)

    # Score each candidate atom by how many targets it explains (directly or via pairs with other candidates)
    # First score single atoms by how many targets have small |T mod a| or T ≈ a^2
    atom_hits: list[tuple[int, float, int]] = []
    for a in atom_cands:
        if a < 32 or a > (1 << 26):
            continue
        h_cnt = 0
        h_bits = 0.0
        for t in T:
            if 2 * t < a * a // 2:
                continue
            q, r = signed_mod(t, a)
            if q <= 0:
                continue
            ar = abs(r)
            if ar * 8 < a and (ar <= 4096 or ar * 64 < a):
                h_cnt += 1
                h_bits += math.log2(a / (2 * ar + 1))
        if h_cnt >= 3:
            atom_hits.append((h_cnt, h_bits, a))
    atom_hits.sort(reverse=True)
    # Prune multiples of already-selected atoms if the smaller atom explains >= hits
    selected: list[int] = []
    for cnt, bits, a in atom_hits:
        if any(a % s == 0 or s % a == 0 for s in selected):
            continue
        selected.append(a)
        if len(selected) >= 5:
            break

    # Evaluate degree-2 monomial coverage from selected atoms (up to top 3)
    top3 = selected[:3]
    monomials: list[tuple[str, int]] = []
    for i, a in enumerate(top3):
        monomials.append((f"a{i}", a))
        for j in range(i, len(top3)):
            monomials.append((f"a{i}*a{j}", a * top3[j]))
    explained_deg2 = set()
    for idx, t in enumerate(T):
        for name, m in monomials:
            if 2 * t < m:
                continue
            q, r = signed_mod(t, m)
            if q <= 0:
                continue
            # Check if remainder is genuinely small compared to m
            if (abs(r) + 1) * 32 < m and (abs(r) <= 10000 or (abs(r) + 1) * 512 < m):
                explained_deg2.add(idx)
                break
    return {"atoms": top3, "deg2_cov": len(explained_deg2), "nT": len(T)}


def main() -> None:
    practice = load_puzzles(DATA_DIR / "practice_puzzles.csv")
    print("=== FIXED MDL-SCORED MULTI-SCALE ACD BENCHMARK (ALL 200 PRACTICE PUZZLES) ===")
    for fam in ["shared", "multiplicative", "mixed", "independent", "tiny"]:
        plist = [p for p in practice if p["family"] == fam]
        tot_t = 0
        tot_cov12 = 0
        tot_cov15 = 0
        det12 = 0
        det15 = 0
        deg2_tot = 0
        deg2_puzzles = 0
        missed15 = []
        for p in plist:
            T = p["targets"]
            tot_t += len(T)
            hubs = discover_mdl_hubs(T, n_lll_trials=100, min_mdl=10.0)
            c12 = set()
            c15 = set()
            top_mdl = hubs[0][0] if hubs else 0.0
            for sc, d, hits in hubs:
                if sc >= 12.0:
                    c12.update(i for i, _, _ in hits)
                if sc >= 15.0:
                    c15.update(i for i, _, _ in hits)
            tot_cov12 += len(c12)
            tot_cov15 += len(c15)
            if len(c12) >= 2:
                det12 += 1
            if len(c15) >= 2:
                det15 += 1
            else:
                missed15.append((p["id"], p["design_tier"], len(T), round(top_mdl, 1)))
            if fam == "shared":
                res = extract_shared_atoms(T, hubs)
                deg2_tot += res["deg2_cov"]
                if res["deg2_cov"] >= len(T) // 2:
                    deg2_puzzles += 1
        extra_str = f" | deg2_atoms>=50%: {deg2_puzzles}/{len(plist)} ({100*deg2_tot/tot_t:.1f}% T)" if fam == "shared" else ""
        print(
            f"  [{fam:14s}] n={len(plist):2d} | det(>=12): {det12:2d}/{len(plist):2d} "
            f"| det(>=15): {det15:2d}/{len(plist):2d} "
            f"| cov(>=12): {tot_cov12:4d}/{tot_t:4d} ({100*tot_cov12/tot_t:5.1f}%) "
            f"| cov(>=15): {tot_cov15:4d}/{tot_t:4d} ({100*tot_cov15/tot_t:5.1f}%){extra_str}"
        )
        if fam == "shared" and missed15:
            print(f"     shared missed(>=15): {missed15}")


if __name__ == "__main__":
    main()
