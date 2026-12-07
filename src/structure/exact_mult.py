"""Print EXACT (c=0) factorizations + prime histograms + small-prime/start-value patterns of multiplicative puzzles."""
from __future__ import annotations

import math
from collections import Counter
from pathlib import Path

from forensics import full_factor, load_puzzles

DATA_DIR = Path("/home/cataluna84/Documents/Workspace/santa_2026_kaggle/data")


def show_exact(p: dict) -> None:
    T = p["targets"]
    print(f"\n=== {p['id']} ({p['design_tier']}) starts={p['starting_values']} nT={len(T)} lim={p['value_limit']} ===")
    p_cnt = Counter()
    for i, t in enumerate(T):
        f = full_factor(t)
        for pr in f:
            p_cnt[pr] += 1
        # Also check t ± s for s in starts or small |c| <= 4 giving MUCH smaller max prime factor
        maxp = max(f)
        best_alt = None
        for c in (-2, -1, 1, 2, -3, 3, -4, 4, -5, 5, -6, 6, -7, 7, -8, 8):
            if t + c <= 1:
                continue
            fc = full_factor(t + c)
            if max(fc) * 8 < maxp:
                best_alt = (c, fc)
                maxp = max(fc)
        alt_s = f"  | alt(c={best_alt[0]:+d})={best_alt[1]}" if best_alt else ""
        print(f"  T[{i:2d}] = {t:15d} ({t.bit_length():2d}b) = {f}{alt_s}")
    print(f"  Exact prime counts (top 15): {p_cnt.most_common(15)}")


def main() -> None:
    practice = load_puzzles(DATA_DIR / "practice_puzzles.csv")
    by_id = {p["id"]: p for p in practice}
    for pid in ["practice_0007", "practice_0009", "practice_0011", "practice_0049"]:
        show_exact(by_id[pid])


if __name__ == "__main__":
    main()
