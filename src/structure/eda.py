"""Deep exploratory data analysis of practice_puzzles.csv and puzzles.csv."""
from __future__ import annotations

import ast
import csv
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path("/home/cataluna84/Documents/Workspace/santa_2026_kaggle/data")


def load_puzzles(path: Path) -> list[dict]:
    rows = []
    with path.open("r", newline="") as f:
        reader = csv.DictReader(f)
        for r in reader:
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


def analyze_basic(puzzles: list[dict], name: str) -> None:
    print(f"=== {name}: {len(puzzles)} puzzles ===")
    regs = Counter(p["registers"] for p in puzzles)
    print(f"registers counts: {dict(regs)}")
    if "family" in puzzles[0]:
        ft = Counter((p["family"], p["design_tier"]) for p in puzzles)
        fam = Counter(p["family"] for p in puzzles)
        print("family counts:", dict(fam))
        for k in sorted(ft):
            print(f"  {k}: {ft[k]}")

        # Check lower_bound vs len(targets - starting_values)
        lb_diffs = Counter(
            p["lower_bound"] - len(set(p["targets"]) - set(p["starting_values"]))
            for p in puzzles
        )
        print("lower_bound - |targets \\ starts|:", dict(lb_diffs))

    # Group stats by family (or 'all' for scored)
    groups = defaultdict(list)
    for p in puzzles:
        groups[p.get("family", "all")].append(p)

    for g, plist in sorted(groups.items()):
        n_starts = [len(p["starting_values"]) for p in plist]
        max_start = [max(p["starting_values"]) for p in plist]
        min_start = [min(p["starting_values"]) for p in plist]
        n_targets = [len(p["targets"]) for p in plist]
        log_min_t = [math.log10(min(p["targets"])) for p in plist]
        log_max_t = [math.log10(max(p["targets"])) for p in plist]
        log_span = [math.log10(max(p["targets"]) / min(p["targets"])) for p in plist]
        ceil_ratio = [max(p["targets"]) / p["value_limit"] for p in plist]
        high_ceil_cnt = sum(1 for r in ceil_ratio if r > 0.85)
        high_ceil_targets = sum(
            1 for p in plist for t in p["targets"] if t / p["value_limit"] > 0.85
        )
        total_targets = sum(len(p["targets"]) for p in plist)
        print(
            f"\n[{g}] n={len(plist)} | starts_len=[{min(n_starts)},{max(n_starts)}] "
            f"max_start=[{min(max_start)},{max(max_start)}] (med={int(np.median(max_start))}) "
            f"| n_targets=[{min(n_targets)},{max(n_targets)}] (tot={total_targets})"
        )
        print(
            f"  log10(minT)=[{min(log_min_t):.2f},{max(log_min_t):.2f}] "
            f"log10(maxT)=[{min(log_max_t):.2f},{max(log_max_t):.2f}] "
            f"log10(span)=[{min(log_span):.2f},{max(log_span):.2f}] (med={np.median(log_span):.2f})"
        )
        print(
            f"  maxT/limit=[{min(ceil_ratio):.4f},{max(ceil_ratio):.4f}] (med={np.median(ceil_ratio):.4f}) "
            f"| puzzles>0.85={high_ceil_cnt}/{len(plist)} | targets>0.85={high_ceil_targets}/{total_targets}"
        )

        # Tier breakdown if available
        if "design_tier" in plist[0]:
            by_tier = defaultdict(list)
            for p in plist:
                by_tier[p["design_tier"]].append(p)
            for tier in ["easy", "medium", "hard"]:
                if tier not in by_tier:
                    continue
                tl = by_tier[tier]
                nt = [len(p["targets"]) for p in tl]
                ms = [max(p["starting_values"]) for p in tl]
                lmax = [math.log10(max(p["targets"])) for p in tl]
                lspan = [math.log10(max(p["targets"]) / min(p["targets"])) for p in tl]
                cr = [max(p["targets"]) / p["value_limit"] for p in tl]
                print(
                    f"    tier={tier:6s} n={len(tl):2d} | nT=[{min(nt):2d},{max(nt):2d}] "
                    f"| maxStart=[{min(ms):4d},{max(ms):4d}] "
                    f"| log10(maxT)=[{min(lmax):.1f},{max(lmax):.1f}] "
                    f"| span=[{min(lspan):.2f},{max(lspan):.2f}] "
                    f"| maxT/lim=[{min(cr):.3f},{max(cr):.3f}]"
                )


def analyze_pairwise_relations(puzzles: list[dict], name: str) -> None:
    print(f"\n=== Pairwise quick diagnostics ({name}) ===")
    groups = defaultdict(list)
    for p in puzzles:
        groups[p.get("family", "all")].append(p)

    for g, plist in sorted(groups.items()):
        p_exact_div = 0
        p_close_diff_2k = 0
        p_affine_m64_c2k = 0
        p_large_gcd = 0
        tot_targets = 0
        tot_affine_hits = 0
        tot_close_hits = 0
        tot_exact_div_hits = 0

        for p in plist:
            T = p["targets"]
            n = len(T)
            tot_targets += n
            has_exact = False
            has_close = False
            has_affine = False
            has_gcd = False
            aff_covered = set()
            close_covered = set()
            div_covered = set()

            for i in range(n):
                for j in range(i + 1, n):
                    ti, tj = T[i], T[j]
                    if tj - ti <= 4096:
                        has_close = True
                        close_covered.add(j)
                    if tj % ti == 0:
                        has_exact = True
                        div_covered.add(j)
                    # Check tj = m * ti + c for small m (1..64) and |c| <= 4096
                    m = round(tj / ti)
                    if 1 <= m <= 64 and abs(tj - m * ti) <= 4096:
                        has_affine = True
                        aff_covered.add(j)
                    # Large GCD check
                    gval = math.gcd(ti, tj)
                    if gval >= 1000:
                        has_gcd = True

            p_exact_div += int(has_exact)
            p_close_diff_2k += int(has_close)
            p_affine_m64_c2k += int(has_affine)
            p_large_gcd += int(has_gcd)
            tot_affine_hits += len(aff_covered)
            tot_close_hits += len(close_covered)
            tot_exact_div_hits += len(div_covered)

        print(
            f"[{g:14s}] n={len(plist):4d} | exact_div: {p_exact_div:4d} ({tot_exact_div_hits}/{tot_targets} T) "
            f"| diff<=4096: {p_close_diff_2k:4d} ({tot_close_hits}/{tot_targets} T) "
            f"| affine(m<=64,|c|<=4096): {p_affine_m64_c2k:4d} ({tot_affine_hits}/{tot_targets} T) "
            f"| gcd>=1000: {p_large_gcd:4d}"
        )


def print_family_samples(practice: list[dict]) -> None:
    print("\n=== Detailed Samples per Family & Tier ===")
    for fam in ["shared", "multiplicative", "mixed", "independent"]:
        for tier in ["easy", "medium", "hard"]:
            cand = [p for p in practice if p["family"] == fam and p["design_tier"] == tier]
            if not cand:
                continue
            p = cand[0]
            T = p["targets"]
            print(f"\n--- {p['id']} ({fam}, {tier}) starts={p['starting_values']} limit={p['value_limit']} (maxT/lim={max(T)/p['value_limit']:.4f}) ---")
            print(f"  nT={len(T)}: {T}")


def main() -> None:
    practice = load_puzzles(DATA_DIR / "practice_puzzles.csv")
    scored = load_puzzles(DATA_DIR / "puzzles.csv")
    analyze_basic(practice, "practice_puzzles.csv")
    analyze_basic(scored, "puzzles.csv")
    analyze_pairwise_relations(practice, "practice_puzzles.csv")
    analyze_pairwise_relations(scored, "puzzles.csv")
    print_family_samples(practice)


if __name__ == "__main__":
    main()
