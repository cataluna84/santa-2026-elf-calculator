"""Clean-room LLL & Orthogonal-Lattice / SDA Approximate Common Divisor (ACD) prototype."""
from __future__ import annotations

import math
import random
from collections import Counter, defaultdict
from pathlib import Path

from forensics import full_factor, load_puzzles
from systematics import signed_mod

DATA_DIR = Path("/home/cataluna84/Documents/Workspace/santa_2026_kaggle/data")


def lll_reduce(basis: list[list[int]], delta: float = 0.99) -> list[list[int]]:
    """Standard LLL lattice basis reduction (exact integer basis, float Gram-Schmidt with recomputation)."""
    n = len(basis)
    m = len(basis[0])
    B = [row[:] for row in basis]

    def compute_gso():
        ortho = [[0.0] * m for _ in range(n)]
        mu = [[0.0] * n for _ in range(n)]
        norm2 = [0.0] * n
        for i in range(n):
            v = [float(x) for x in B[i]]
            for j in range(i):
                if norm2[j] > 0.0:
                    dot = sum(v[c] * ortho[j][c] for c in range(m))
                    mu[i][j] = dot / norm2[j]
                    for c in range(m):
                        v[c] -= mu[i][j] * ortho[j][c]
            ortho[i] = v
            norm2[i] = sum(x * x for x in v)
        return ortho, mu, norm2

    ortho, mu, norm2 = compute_gso()
    k = 1
    iters = 0
    max_iters = 5000
    while k < n and iters < max_iters:
        iters += 1
        # Size-reduce B[k] against B[j] for j = k-1 down to 0
        changed = False
        for j in range(k - 1, -1, -1):
            if abs(mu[k][j]) > 0.5:
                q = round(mu[k][j])
                if q != 0:
                    for c in range(m):
                        B[k][c] -= q * B[j][c]
                    changed = True
        if changed:
            ortho, mu, norm2 = compute_gso()
        # Lovasz condition
        if norm2[k] >= (delta - mu[k][k - 1] * mu[k][k - 1]) * norm2[k - 1]:
            k += 1
        else:
            B[k], B[k - 1] = B[k - 1], B[k]
            ortho, mu, norm2 = compute_gso()
            k = max(k - 1, 1)
    return B


def sda_acd_candidates(subset: list[int], R: int) -> list[int]:
    """
    Howgrave-Graham / Nguyen-Stern Simultaneous Diophantine Approximation (SDA) lattice
    for Approximate Common Divisor: given x_0, x_1, ..., x_m with x_i = q_i * p + r_i, |r_i| <= R,
    build basis rows:
      row 0: [R, x_1, x_2, ..., x_m]
      row i: [0, 0, ..., -x_0, ..., 0]
    Short vector v = (q_0*R, q_0*x_1 - q_1*x_0, ...) yields q_0 = abs(v[0]) // R, p = round(x_0 / q_0).
    """
    x0 = subset[0]
    xs = subset[1:]
    m = len(xs)
    basis = [[0] * (m + 1) for _ in range(m + 1)]
    basis[0][0] = R
    for j in range(m):
        basis[0][j + 1] = xs[j]
        basis[j + 1][j + 1] = -x0
    red = lll_reduce(basis)
    cands = []
    for vec in red:
        if vec[0] == 0:
            continue
        q0 = abs(vec[0]) // R
        if q0 == 0:
            continue
        # Refine p from x0 / q0
        p = round(x0 / q0)
        if p >= 64:
            cands.append(p)
            if p - 1 >= 64:
                cands.append(p - 1)
            cands.append(p + 1)
    return cands


def score_divisor(T: list[int], p: int, max_rel: float = 0.01) -> tuple[float, list[tuple[int, int, int]]]:
    """Information-theoretic score of candidate hidden divisor p across targets T."""
    if p < 64:
        return 0.0, []
    bits = 0.0
    hits = []
    for idx, t in enumerate(T):
        q, r = signed_mod(t, p)
        if q >= 1 and abs(r) <= p * max_rel:
            # Surprise of landing within +-|r| mod p: log2(p / (2*|r|+1))
            s = math.log2(p / (2 * abs(r) + 1))
            if s > 5.5:
                bits += s - 4.0  # subtract selection threshold ~log2(n)
                hits.append((idx, q, r))
    return bits, hits


def discover_acd_atoms(T: list[int], seed: int = 42, n_trials: int = 120) -> list[tuple[float, int, list[tuple[int, int, int]]]]:
    """Run randomized SDA-ACD lattice trials on subsets of T to recover hidden divisors/atoms."""
    rng = random.Random(seed)
    n = len(T)
    # Use the smallest 18 targets primarily (lower degree -> larger beta/gamma ratio!)
    small_pool = T[: min(n, 20)]
    cands = set()

    for dim in (4, 5, 6):
        if len(small_pool) < dim:
            continue
        for R in (256, 2048, 32768):
            for _ in range(n_trials // 3):
                sub = rng.sample(small_pool, dim)
                sub.sort()
                for p in sda_acd_candidates(sub, R):
                    cands.add(p)

    # Also test exact square roots of smallest targets and pairwise GCDs
    for t in T[:12]:
        s = math.isqrt(t)
        for ds in (-2, -1, 0, 1, 2):
            if s + ds >= 64:
                cands.add(s + ds)

    # Score all candidates
    found = []
    for p in cands:
        sc, hits = score_divisor(T, p, max_rel=0.01)
        if len(hits) >= 3 and sc > 25.0:
            found.append((sc, p, hits))
    found.sort(reverse=True)

    # Refine each p via local shift and deduplicate by covered target set / prime factor
    best_by_set = {}
    for sc, p, hits in found:
        key = frozenset(i for i, _, _ in hits)
        if key in best_by_set and best_by_set[key][0] >= sc:
            continue
        best_by_set[key] = (sc, p, hits)
    res = sorted(best_by_set.values(), reverse=True)
    return res


def test_practice_0016(practice: list[dict]) -> None:
    print("================ LLL-ACD ON practice_0016 (shared, hard) ================")
    p = next(x for x in practice if x["id"] == "practice_0016")
    T = p["targets"]
    res = discover_acd_atoms(T, n_trials=200)
    print(f"Found {len(res)} significant hidden divisors:")
    for sc, d, hits in res[:15]:
        print(f"  d={d:12d} ({d.bit_length():2d}b) score={sc:6.1f} hits={len(hits):2d}/{len(T)} idxs={[i for i,_,_ in hits]} rs={[r for _,_,r in hits[:10]]}")


def test_several_puzzles(practice: list[dict], pids: list[str]) -> None:
    for pid in pids:
        p = next(x for x in practice if x["id"] == pid)
        T = p["targets"]
        res = discover_acd_atoms(T, n_trials=150)
        print(f"\n=== {pid} ({p['family']}, {p['design_tier']}) starts={p['starting_values']} nT={len(T)} ===")
        for sc, d, hits in res[:8]:
            print(f"  d={d:12d} ({d.bit_length():2d}b) score={sc:6.1f} hits={len(hits):2d}/{len(T)} idxs={[i for i,_,_ in hits[:12]]} rs={[r for _,_,r in hits[:8]]}")


def main() -> None:
    practice = load_puzzles(DATA_DIR / "practice_puzzles.csv")
    test_practice_0016(practice)
    test_several_puzzles(
        practice,
        [
            "practice_0004", "practice_0015", "practice_0017", "practice_0019", "practice_0026",
            "practice_0001", "practice_0007", "practice_0009", "practice_0010", "practice_0011", "practice_0014",
        ],
    )


if __name__ == "__main__":
    main()
