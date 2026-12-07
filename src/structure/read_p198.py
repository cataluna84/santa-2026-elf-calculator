"""Read exact factorizations & mod-atom structure of practice_0198, 0021, 0045, 0079, 0109."""
from __future__ import annotations

from pathlib import Path
from forensics import full_factor, load_puzzles
from systematics import signed_mod

DATA_DIR = Path("/home/cataluna84/Documents/Workspace/santa_2026_kaggle/data")


def show(p: dict, watch_primes: list[int]) -> None:
    T = p["targets"]
    print(f"\n=== {p['id']} ({p['design_tier']}) starts={p['starting_values']} nT={len(T)} ===")
    for i, t in enumerate(T):
        f = full_factor(t)
        mods = []
        for pr in watch_primes:
            q, r = signed_mod(t, pr)
            if abs(r) <= 32:
                mods.append(f"{q}*{pr}{r:+d}")
        ms = " | " + ", ".join(mods) if mods else ""
        print(f"  T[{i:2d}] = {t:14d} ({t.bit_length():2d}b) = {str(f):42s}{ms}")


def main() -> None:
    practice = load_puzzles(DATA_DIR / "practice_puzzles.csv")
    by_id = {p["id"]: p for p in practice}
    show(by_id["practice_0198"], [691, 23, 43, 690, 476790])
    show(by_id["practice_0021"], [523, 137])
    show(by_id["practice_0079"], [167, 83, 67])
    show(by_id["practice_0109"], [131, 103, 37, 23])


if __name__ == "__main__":
    main()
