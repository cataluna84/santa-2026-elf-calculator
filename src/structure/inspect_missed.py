"""Deep forensic inspection of the 6 missed shared puzzles + missed multiplicative & mixed puzzles."""
from __future__ import annotations

import math
from pathlib import Path

from forensics import full_factor, load_puzzles
from systematics import cf_convergents, signed_mod

DATA_DIR = Path("/home/cataluna84/Documents/Workspace/santa_2026_kaggle/data")


def inspect_puzzle(p: dict) -> None:
    T = p["targets"]
    print(f"\n=== {p['id']} ({p['family']}, {p['design_tier']}) starts={p['starting_values']} nT={len(T)} lim={p['value_limit']} ===")
    for i, t in enumerate(T):
        # Also check pairwise GCDs with other targets
        best_g = 1
        best_j = -1
        for j, tj in enumerate(T):
            if i != j:
                g = math.gcd(t, tj)
                if g > best_g:
                    best_g = g
                    best_j = j
        # Check isqrt closeness
        s = math.isqrt(t)
        sq_err = t - s * s
        if abs(t - (s + 1) ** 2) < abs(sq_err):
            s += 1
            sq_err = t - s * s
        # Check affine to earlier targets
        aff = ""
        for j in range(i):
            q, r = signed_mod(t, T[j])
            if 1 <= q <= 256 and abs(r) <= 10000:
                aff = f" = {q}*T[{j}]+{r}"
                break
        # Check difference with neighbor
        diff = f" dprev={t - T[i-1]}" if i > 0 else ""
        print(f"  T[{i:2d}] = {t:19d} ({t.bit_length():2d}b) | maxgcd={best_g:10d}(w/{best_j:2d}) | isqrt_err={sq_err:+11d}{aff}")


def main() -> None:
    practice = load_puzzles(DATA_DIR / "practice_puzzles.csv")
    by_id = {p["id"]: p for p in practice}

    print("########## MISSED SHARED PUZZLES ##########")
    for pid in ["practice_0026", "practice_0027", "practice_0036", "practice_0115", "practice_0120", "practice_0148"]:
        inspect_puzzle(by_id[pid])

    print("\n########## SAMPLE MISSED MULTIPLICATIVE PUZZLES ##########")
    for pid in ["practice_0007", "practice_0009", "practice_0011", "practice_0170"]:
        inspect_puzzle(by_id[pid])

    print("\n########## SAMPLE MISSED MIXED PUZZLES ##########")
    for pid in ["practice_0025", "practice_0028", "practice_0114"]:
        inspect_puzzle(by_id[pid])


if __name__ == "__main__":
    main()
