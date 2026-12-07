"""Forensic search for the EXACT hidden structure of practice_0007, 0009, 0011, 0049, 0170."""
from __future__ import annotations

import math
from collections import Counter, defaultdict
from pathlib import Path

from forensics import full_factor, load_puzzles
from systematics import cf_convergents, signed_mod

DATA_DIR = Path("/home/cataluna84/Documents/Workspace/santa_2026_kaggle/data")


def inspect_relations(p: dict) -> None:
    T = p["targets"]
    n = len(T)
    print(f"\n================ {p['id']} ({p['design_tier']}) starts={p['starting_values']} nT={n} ================")

    # 1. Near-exact ratios T[j] / T[i] ≈ p/q with small p, q (<= 64) and tiny |q*T[j] - p*T[i]| / T[j] < 0.005
    ratio_hits = []
    for i in range(n):
        for j in range(i + 1, n):
            ti, tj = T[i], T[j]
            for num, den in cf_convergents(tj, ti, max_q=32):
                if den == 0 or num == 0 or num > 256:
                    continue
                err = den * tj - num * ti
                # Check if |err| is small relative to T[i]
                if abs(err) <= max(256, ti // 200) and (abs(err) + 1) * 100 < ti:
                    ratio_hits.append((abs(err) / ti, i, j, num, den, err))
                    break
    ratio_hits.sort()
    print(f"  [1] Small-ratio pairs (|den*T[j] - num*T[i]| << T[i]): {len(ratio_hits)} found")
    for rel, i, j, num, den, err in ratio_hits[:18]:
        print(f"      {den:2d}*T[{j:2d}] - {num:3d}*T[{i:2d}] = {err:+8d}  (rel={rel:.2e}, T[{i}]={T[i]}, T[{j}]={T[j]})")

    # 2. Product relations T[k] ≈ (p/q) * T[i] * T[j]
    prod_hits = []
    for i in range(n):
        for j in range(i, n):
            prod = T[i] * T[j]
            if prod > T[-1] * 64:
                continue
            for k in range(j + 1, n):
                tk = T[k]
                # Check tk / prod ≈ p / q with p, q <= 16
                if prod > tk * 32 or tk > prod * 32:
                    continue
                for num, den in cf_convergents(tk, prod, max_q=16):
                    if den == 0 or num == 0 or num > 32:
                        continue
                    err = den * tk - num * prod
                    if abs(err) * 1000 < tk:
                        prod_hits.append((abs(err) / tk, i, j, k, num, den, err))
                        break
    prod_hits.sort()
    print(f"  [2] Product triples den*T[k] ≈ num*T[i]*T[j]: {len(prod_hits)} found")
    for rel, i, j, k, num, den, err in prod_hits[:12]:
        print(f"      {den:2d}*T[{k:2d}] - {num:2d}*T[{i:2d}]*T[{j:2d}] = {err:+12d} (rel={rel:.2e})")

    # 3. Check ALL small moduli m in [7..4096] for statistical clustering of T[i] mod m around 0 (|r| <= 16 or |r| <= 32)
    # Using exact binomial tail / log-likelihood against uniform!
    mod_scores = []
    for m in range(37, 4096):
        # Count hits with |r| <= min(20, m // 12)
        tol = min(20, m // 12)
        if tol < 1:
            continue
        p0 = (2 * tol + 1) / m
        hits = []
        exact_zero = 0
        for idx, t in enumerate(T):
            r = t % m
            if r > m // 2:
                r -= m
            if abs(r) <= tol:
                hits.append((idx, r))
                if r == 0:
                    exact_zero += 1
        k = len(hits)
        if k >= 4 and k > n * p0 + 3:
            # Binomial log-p-value approximation (KL divergence * n)
            q = k / n
            kl = q * math.log(q / p0) + (1 - q) * math.log((1 - q) / (1 - p0))
            stat = n * kl  # ~ -log(p_val)
            if stat > 10.0:
                mod_scores.append((stat, k, exact_zero, m, hits))
    mod_scores.sort(reverse=True)
    # Filter multiples
    kept = []
    for item in mod_scores:
        stat, k, ez, m, hits = item
        if any(m % km == 0 or km % m == 0 for _, _, _, km, _ in kept):
            continue
        kept.append(item)
        if len(kept) >= 12:
            break
    print(f"  [3] Statistically anomalous small moduli m in [37..4095] (n*KL > 10):")
    for stat, k, ez, m, hits in kept:
        fac = full_factor(m)
        print(f"      m={m:4d} fac={str(fac):22s} stat={stat:5.1f} hits={k:2d}/{n} (exact0={ez}) rs={hits[:10]}")

    # 4. Check 3-term linear relations a*T[i] + b*T[j] ≈ c*T[k] or T[j] - T[i] smooth
    diff_smooth = 0
    for i in range(n):
        for j in range(i + 1, n):
            d = T[j] - T[i]
            if d < 10000:
                print(f"      CLOSE PAIR: T[{j}] - T[{i}] = {d}")


def main() -> None:
    practice = load_puzzles(DATA_DIR / "practice_puzzles.csv")
    by_id = {p["id"]: p for p in practice}
    for pid in ["practice_0007", "practice_0009", "practice_0011", "practice_0049", "practice_0170", "practice_0001"]:
        inspect_relations(by_id[pid])


if __name__ == "__main__":
    main()
