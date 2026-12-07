"""Decode every target of practice_0019 (shared), practice_0001 (mult), practice_0170 (mult)."""
from __future__ import annotations

import math
from collections import Counter, defaultdict
from pathlib import Path

from forensics import full_factor, load_puzzles

DATA_DIR = Path("/home/cataluna84/Documents/Workspace/santa_2026_kaggle/data")


def signed_mod(t: int, m: int) -> tuple[int, int]:
    q = (t + m // 2) // m
    return q, t - q * m


def decode_p0019(p: dict) -> None:
    print("================ FULL DECODE: practice_0019 (shared, hard) ================")
    T = p["targets"]
    a, b, c = 92734, 394171, 549140
    monoms = {
        "a^2": a * a,
        "ab": a * b,
        "ac": a * c,
        "b^2": b * b,
        "bc": b * c,
        "c^2": c * c,
    }
    for idx, t in enumerate(T):
        best = None
        for mname, mv in monoms.items():
            q, r = signed_mod(t, mv)
            if q >= 1:
                rel = abs(r) / mv
                if best is None or rel < best[0]:
                    best = (rel, mname, q, r, mv)
        rel, mname, q, r, mv = best
        # Also check divisibility by 3079, etc., and factor q
        qfac = full_factor(q)
        print(f"  T[{idx:2d}] = {t:20d} | {mname:3s} * {q:9d} + ({r:+11d}) (rel={rel:.2e}) | q_fac={qfac}")


def decode_p0001(p: dict) -> None:
    print("\n================ FULL DECODE: practice_0001 (multiplicative, hard) ================")
    T = p["targets"]
    print("Check special numbers:")
    for x in [218839, 658877, 1313034, 2908, 2176, 307, 727, 221447, 60037]:
        print(f"  {x:10d} -> {full_factor(x)}")

    # Find ALL pairs (i, j) with small rational relation q*T[j] - p*T[i] tiny, and recover exact base M!
    # Specifically, search ALL exact and near-exact divisors >= 1000 of targets, and cluster targets by shared ratio!
    print("\nGraph of tight rational ratios (q*T[j] - p*T[i] small, |err| < T[i]*p / 1e4):")
    adj = defaultdict(list)
    for i in range(len(T)):
        for j in range(i + 1, len(T)):
            ti, tj = T[i], T[j]
            p0, q0 = 0, 1
            p1, q1 = 1, 0
            x, y = tj, ti
            while y:
                k = x // y
                x, y = y, x % y
                p2, q2 = k * p1 + p0, k * q1 + q0
                if q2 > 500 or p2 > 5000:
                    break
                err = abs(q2 * tj - p2 * ti)
                # Tight: |err / (p2 * ti)| < 1e-4 AND |err| / max(p2, q2) <= 200
                if err <= 200 * max(p2, q2) and err * 10000 < ti * p2:
                    adj[i].append((j, p2, q2, q2 * tj - p2 * ti))
                    adj[j].append((i, q2, p2, p2 * ti - q2 * tj))
                    break
                p0, q0, p1, q1 = p1, q1, p2, q2

    # Find connected components!
    vis = set()
    for i in range(len(T)):
        if i in vis or i not in adj:
            continue
        comp = []
        stack = [i]
        vis.add(i)
        while stack:
            u = stack.pop()
            comp.append(u)
            for v, _, _, _ in adj[u]:
                if v not in vis:
                    vis.add(v)
                    stack.append(v)
        comp.sort()
        print(f"\n  Component {comp}:")
        for u in comp:
            edges = [(v, p2, q2, e) for v, p2, q2, e in adj[u] if v > u]
            if edges:
                print(f"    T[{u:2d}]={T[u]:16d} -> {edges}")

    # Also test: what are ALL exact prime factors of T[i] for ALL 30 targets of practice_0001?
    print("\nAll 30 targets of practice_0001 exact factorizations:")
    for idx, t in enumerate(T):
        print(f"  T[{idx:2d}] = {t:16d} | fac = {full_factor(t)}")


def decode_p0170(p: dict) -> None:
    print("\n================ FULL DECODE: practice_0170 (multiplicative, medium) ================")
    T = p["targets"]
    print(f"starts = {p['starting_values']}")
    for idx, t in enumerate(T):
        print(f"  T[{idx:2d}] = {t:8d} | fac = {full_factor(t)}")
    print("Pairwise ratios T[j]/T[i] and diffs:")
    for i in range(len(T)):
        for j in range(i + 1, len(T)):
            ratio = T[j] / T[i]
            m = round(ratio)
            if abs(T[j] - m * T[i]) <= 30:
                print(f"  T[{j}] = {m}*T[{i}] + ({T[j] - m*T[i]:+d})")


def main() -> None:
    practice = load_puzzles(DATA_DIR / "practice_puzzles.csv")
    decode_p0019(next(x for x in practice if x["id"] == "practice_0019"))
    decode_p0001(next(x for x in practice if x["id"] == "practice_0001"))
    decode_p0170(next(x for x in practice if x["id"] == "practice_0170"))


if __name__ == "__main__":
    main()
