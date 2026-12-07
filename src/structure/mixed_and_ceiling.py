"""Step 5: Mixed-family automatic partitioner + High-ceiling (T / value_limit > 0.85) analysis."""
from __future__ import annotations

import math
from collections import Counter
from pathlib import Path

from forensics import full_factor, load_puzzles
from mult_exact_bench import exact_gcd_and_prime_surprise
from shared_decoder import discover_mdl_hubs

DATA_DIR = Path("/home/cataluna84/Documents/Workspace/santa_2026_kaggle/data")


def find_dominant_decade_window(T: list[int], width: float = 1.0) -> tuple[list[int], list[int], float, float]:
    """Find sliding log10 window of width `width` containing maximum number of targets.
    Returns (in_window_idxs, out_window_idxs, win_lo, win_hi).
    """
    logs = [math.log10(max(1, t)) for t in T]
    n = len(T)
    best_cnt = -1
    best_lo = 0.0
    best_hi = width
    best_in: list[int] = []
    for i in range(n):
        lo = logs[i]
        hi = lo + width
        in_idx = [j for j in range(n) if lo <= logs[j] <= hi + 1e-12]
        if len(in_idx) > best_cnt:
            best_cnt = len(in_idx)
            best_lo, best_hi = lo, hi
            best_in = in_idx
    in_set = set(best_in)
    out_idx = [j for j in range(n) if j not in in_set]
    return best_in, out_idx, best_lo, best_hi


def partition_mixed_puzzle(T: list[int]) -> dict:
    """Automatic partitioner for mixed puzzles:
    1. Locate dominant 1-decade cluster C_dom (and check if it looks uniform-independent:
       width <= 1.0, fraction in [0.35, 0.72], zero internal MDL hubs, smooth_excess ~ 0).
    2. Run MDL-ACD and exact-GCD/prime analysis SPECIFICALLY on the complement S_out = T \ C_dom
       (and also on T as a whole, then refine membership: any target in C_dom explained by a hub
       from S_out moves to structured!).
    """
    n = len(T)
    in_idx, out_idx, wlo, whi = find_dominant_decade_window(T, width=1.0)
    frac_dom = len(in_idx) / n

    # Run MDL-ACD on full T (baseline)
    hubs_full = discover_mdl_hubs(T, n_lll_trials=80, min_mdl=10.0)
    cov_full = {i for sc, d, hits in hubs_full if sc >= 12.0 for i, _, _ in hits}

    # Run MDL-ACD specifically on out_idx (uncontaminated by the independent half!)
    cov_part = set(cov_full)
    sub_hubs = []
    if len(out_idx) >= 4:
        T_sub = [T[i] for i in out_idx]
        sub_hubs = discover_mdl_hubs(T_sub, n_lll_trials=120, min_mdl=9.0)
        # Re-score every discovered sub-hub on FULL T using strict MDL >= 11.5 (or sub-MDL >= 10.5 on T_sub!)
        for sc_sub, d, hits_sub in sub_hubs:
            if sc_sub >= 10.5:
                for local_i, _, _ in hits_sub:
                    cov_part.add(out_idx[local_i])
                # Also check if any target in in_idx is hit with tiny residual
                for gi in in_idx:
                    t = T[gi]
                    if 2 * t < d:
                        continue
                    q = round(t / d)
                    r = t - q * d
                    if q >= 1 and (abs(r) + 1) * 128 < d:
                        cov_part.add(gi)

    # Also check exact GCD/prime surprise specifically on T_sub!
    em_sub = exact_gcd_and_prime_surprise([T[i] for i in out_idx]) if len(out_idx) >= 4 else None
    em_in = exact_gcd_and_prime_surprise([T[i] for i in in_idx]) if len(in_idx) >= 4 else None

    # Check if C_dom itself is clean independent (no strong hubs inside C_dom)
    in_hubs = discover_mdl_hubs([T[i] for i in in_idx], n_lll_trials=40, min_mdl=12.0) if len(in_idx) >= 4 else []
    in_mdl = in_hubs[0][0] if in_hubs else 0.0
    sub_mdl = sub_hubs[0][0] if sub_hubs else 0.0
    full_mdl = hubs_full[0][0] if hubs_full else 0.0

    # Classify whether S_out is shared-like or multiplicative-like
    sub_em_sig = (
        em_sub is not None
        and (em_sub["max_gcd_bits"] >= 8.0 or em_sub["max_prime_bits"] >= 8.0 or em_sub["smooth_excess"] >= 3.5)
    )
    in_em_sig = (
        em_in is not None
        and (em_in["max_gcd_bits"] >= 8.0 or em_in["max_prime_bits"] >= 8.0 or em_in["smooth_excess"] >= 3.5)
    )

    return {
        "nT": n,
        "n_dom": len(in_idx),
        "n_out": len(out_idx),
        "frac_dom": frac_dom,
        "wlo": wlo,
        "whi": whi,
        "cov_full": len(cov_full),
        "cov_part": len(cov_part),
        "full_mdl": full_mdl,
        "sub_mdl": sub_mdl,
        "in_mdl": in_mdl,
        "sub_em_sig": sub_em_sig,
        "in_em_sig": in_em_sig,
        "sub_smooth_exc": em_sub["smooth_excess"] if em_sub else 0.0,
        "in_smooth_exc": em_in["smooth_excess"] if em_in else 0.0,
    }


def analyze_mixed(practice: list[dict]) -> None:
    print("=== MIXED-FAMILY AUTOMATIC PARTITIONER BENCHMARK ===")
    for fam in ["mixed", "shared", "multiplicative", "independent"]:
        plist = [p for p in practice if p["family"] == fam]
        tot_t = 0
        tot_out = 0
        cov_full_tot = 0
        cov_part_tot = 0
        det_full = 0
        det_part = 0
        det_part_plus_em = 0
        in_fp = 0
        fracs = []
        sub_se = []
        in_se = []
        missed_mixed = []
        for p in plist:
            r = partition_mixed_puzzle(p["targets"])
            tot_t += r["nT"]
            tot_out += r["n_out"]
            cov_full_tot += r["cov_full"]
            cov_part_tot += r["cov_part"]
            fracs.append(r["frac_dom"])
            sub_se.append(r["sub_smooth_exc"])
            in_se.append(r["in_smooth_exc"])
            if r["cov_full"] >= 2:
                det_full += 1
            if r["cov_part"] >= 2:
                det_part += 1
            if r["cov_part"] >= 2 or r["sub_em_sig"]:
                det_part_plus_em += 1
            elif fam == "mixed":
                missed_mixed.append((p["id"], p["design_tier"], r["n_dom"], r["n_out"], round(r["sub_mdl"], 1), round(r["sub_smooth_exc"], 2)))
            if fam == "mixed" and (r["in_mdl"] >= 12.0 or r["in_em_sig"]):
                in_fp += 1
        med_f = sorted(fracs)[len(fracs) // 2]
        med_sse = sorted(sub_se)[len(sub_se) // 2]
        med_ise = sorted(in_se)[len(in_se) // 2]
        print(
            f"  [{fam:14s}] n={len(plist):2d} | med_dom_frac={med_f:.2f} "
            f"| det_full={det_full:2d}/{len(plist):2d} -> det_part={det_part:2d}/{len(plist):2d} (+EM={det_part_plus_em:2d}/{len(plist):2d}) "
            f"| cov: {100*cov_full_tot/tot_t:5.1f}% -> {100*cov_part_tot/tot_t:5.1f}% (out_frac={100*tot_out/tot_t:4.1f}%) "
            f"| med_SE(out/in)={med_sse:+5.2f}/{med_ise:+5.2f}"
        )
        if fam == "mixed":
            print(f"     mixed dom-cluster clean check: {len(plist) - in_fp}/{len(plist)} have ZERO structure in dom-cluster")
            if missed_mixed:
                print(f"     mixed missed (out): {missed_mixed}")


def analyze_high_ceiling(puzzles: list[dict], label: str) -> None:
    print(f"\n=== HIGH-CEILING ANALYSIS (T / value_limit > 0.85) on {label} (n={len(puzzles)}) ===")
    hc_puzzles = 0
    hc_targets = 0
    tot_targets = 0
    fam_counts = Counter()
    fam_hc_puz = Counter()
    ratios = []
    headrooms = []
    headroom_bits = []
    over_half = 0
    tight_1pct = 0  # T / L > 0.99
    tight_exact = 0  # L - T <= 1000
    exact_div_blocked = 0  # T > L / 2 => final op CANNOT be exact division!
    double_blocked = 0     # T > L / 2 => cannot compute 2*T!
    neg_rem_blocked_1k = 0  # L - T < 1000 => T = M - r with r >= 1000 is ILLEGAL!
    for p in puzzles:
        L = p["value_limit"]
        T = p["targets"]
        fam = p.get("family", "scored")
        tot_targets += len(T)
        has_hc = False
        for t in T:
            r = t / L
            if r > 0.5:
                over_half += 1
                exact_div_blocked += 1
                double_blocked += 1
            if r > 0.85:
                has_hc = True
                hc_targets += 1
                fam_counts[fam] += 1
                ratios.append(r)
                hr = L - t
                headrooms.append(hr)
                headroom_bits.append(hr.bit_length())
                if r > 0.99:
                    tight_1pct += 1
                if hr <= 1000:
                    tight_exact += 1
                    neg_rem_blocked_1k += 1
        if has_hc:
            hc_puzzles += 1
            fam_hc_puz[fam] += 1
    ratios.sort()
    headrooms.sort()
    print(f"  Total targets > 0.50*L (final exact-division impossible): {over_half}/{tot_targets} ({100*over_half/tot_targets:.1f}%)")
    print(f"  High-ceiling (> 0.85*L): {hc_puzzles}/{len(puzzles)} puzzles, {hc_targets}/{tot_targets} targets ({100*hc_targets/tot_targets:.2f}%)")
    print(f"  By family (puzzles): {dict(fam_hc_puz)} | (targets): {dict(fam_counts)}")
    if ratios:
        print(
            f"  T/L quantiles (on >0.85): min={ratios[0]:.4f}, med={ratios[len(ratios)//2]:.4f}, "
            f"p90={ratios[int(0.9*len(ratios))]:.4f}, max={ratios[-1]:.6f} | >0.99: {tight_1pct} | L-T<=1000: {tight_exact}"
        )
        print(
            f"  Headroom (L - T): min={headrooms[0]}, p10={headrooms[int(0.1*len(headrooms))]}, "
            f"med={headrooms[len(headrooms)//2]}, med_bits={sorted(headroom_bits)[len(headroom_bits)//2]}"
        )


def main() -> None:
    practice = load_puzzles(DATA_DIR / "practice_puzzles.csv")
    scored = load_puzzles(DATA_DIR / "puzzles.csv")
    analyze_mixed(practice)
    analyze_high_ceiling(practice, "practice_puzzles.csv")
    analyze_high_ceiling(scored, "puzzles.csv")


if __name__ == "__main__":
    main()
