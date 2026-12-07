#!/usr/bin/env python3
"""Generalization benchmark on all 1,000 scored puzzles (data/puzzles.csv) and verified dev40 prototype run."""
from __future__ import annotations

import json
import multiprocessing as mp
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path("/home/cataluna84/Documents/Workspace/santa_2026_kaggle")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src" / "structure"))

from src.verifier import load_puzzles, verify_program
from shared_decoder import discover_mdl_hubs, extract_shared_atoms
from mult_exact_bench import exact_gcd_and_prime_surprise
from mixed_and_ceiling import find_dominant_decade_window
from proto_solver_v2 import solve_structural_dag_v2


def is_exact_mult(em: dict) -> bool:
    return (
        em["max_gcd_bits"] >= 8.5
        or em["max_prime_bits"] >= 8.5
        or em["smooth_excess"] >= 4.0
    )


def analyze_one_scored(item: tuple[str, list[int], list[int], int, str, str, float]) -> dict:
    pid, starts, targets, L, pred_fam, pred_tier, fam_conf = item
    nT = len(targets)
    if nT == 0:
        return {"id": pid, "pred_fam": pred_fam, "pred_tier": pred_tier, "nT": 0}

    gt50 = sum(1 for t in targets if t > 0.5 * L)
    gt85 = sum(1 for t in targets if t > 0.85 * L)
    gt99 = sum(1 for t in targets if t > 0.99 * L)
    near1k = sum(1 for t in targets if L - t <= 1000)

    if pred_tier == "tiny" or nT <= 4:
        return {
            "id": pid, "pred_fam": pred_fam, "pred_tier": pred_tier, "fam_conf": fam_conf,
            "nT": nT, "gt50": gt50, "gt85": gt85, "gt99": gt99, "near1k": near1k,
            "mdl_full": 0.0, "mdl_cov_full": 0, "exact_full": False, "smooth_ex": 0.0,
            "dom_frac": 1.0, "dom_mdl": 0.0, "dom_exact": False,
            "out_n": 0, "out_mdl": 0.0, "out_cov": 0, "out_exact": False,
            "any_mdl": False, "any_exact": False, "any_det": False, "any_cov": 0,
            "atom_cov": 0, "atom_n": 0,
        }

    # 1. Full MDL-ACD
    hubs_full = discover_mdl_hubs(targets, n_lll_trials=60, min_mdl=12.0)
    top_mdl_full = float(hubs_full[0][0]) if hubs_full else 0.0
    cov_full_set: set[int] = {i for _, _, hits in hubs_full for i, _, _ in hits}

    # 2. Full exact GCD / prime / smoothness
    em_full = exact_gcd_and_prime_surprise(targets)
    exact_full = is_exact_mult(em_full)
    smooth_ex = float(em_full["smooth_excess"])

    # 3. Dominant-decade partition (mixed detector)
    in_dom, out_dom, _, _ = find_dominant_decade_window(targets, width=1.0)
    dom_frac = len(in_dom) / nT
    out_n = len(out_dom)

    dom_mdl = 0.0
    dom_exact = False
    if len(in_dom) >= 4:
        dom_vals = [targets[i] for i in in_dom]
        dh = discover_mdl_hubs(dom_vals, n_lll_trials=30, min_mdl=12.0)
        dom_mdl = float(dh[0][0]) if dh else 0.0
        dom_exact = is_exact_mult(exact_gcd_and_prime_surprise(dom_vals))

    out_mdl = 0.0
    out_cov_set: set[int] = set()
    out_exact = False
    out_exact_cov: set[int] = set()
    if out_n >= 3:
        out_vals = [targets[i] for i in out_dom]
        oh = discover_mdl_hubs(out_vals, n_lll_trials=40, min_mdl=12.0)
        out_mdl = float(oh[0][0]) if oh else 0.0
        for _, _, hits in oh:
            for li, _, _ in hits:
                out_cov_set.add(out_dom[li])
        oe = exact_gcd_and_prime_surprise(out_vals)
        out_exact = is_exact_mult(oe)
        if out_exact:
            for li in oe["shifted_atom_cov"]:
                out_exact_cov.add(out_dom[li])

    # Combined detection (identical rule to practice 0/45 FP check)
    comb_cov = set(cov_full_set) | out_cov_set | set(em_full["shifted_atom_cov"]) | out_exact_cov

    any_mdl = (len(cov_full_set) >= 2) or (len(out_cov_set) >= 2)
    any_exact = exact_full or out_exact
    any_det = any_mdl or any_exact

    # 4. Degree-2 shared atoms on predicted shared or detected MDL
    atom_cov = 0
    atom_n = 0
    if pred_fam == "shared" or len(cov_full_set) >= 2:
        atoms = extract_shared_atoms(targets, hubs_full)
        atom_n = len(atoms["atoms"])
        atom_cov = int(atoms["deg2_cov"])

    return {
        "id": pid, "pred_fam": pred_fam, "pred_tier": pred_tier, "fam_conf": fam_conf,
        "nT": nT, "gt50": gt50, "gt85": gt85, "gt99": gt99, "near1k": near1k,
        "mdl_full": round(top_mdl_full, 2), "mdl_cov_full": len(cov_full_set),
        "exact_full": exact_full, "smooth_ex": round(smooth_ex, 3),
        "dom_frac": round(dom_frac, 3), "dom_mdl": round(dom_mdl, 2), "dom_exact": dom_exact,
        "out_n": out_n, "out_mdl": round(out_mdl, 2), "out_cov": len(out_cov_set), "out_exact": out_exact,
        "any_mdl": any_mdl, "any_exact": any_exact, "any_det": any_det,
        "any_cov": len(comb_cov),
        "atom_cov": atom_cov, "atom_n": atom_n,
    }


def run_dev40_proto(scored_map: dict, practice_map: dict) -> dict:
    dev40 = json.loads((ROOT / "benchmarks" / "dev40.json").read_text())
    entries = dev40["puzzles"]
    results = []
    t0 = time.time()
    for e in entries:
        pid = e["id"]
        ds = e["dataset"]
        p = scored_map[pid] if ds == "scored" else practice_map[pid]
        prog = solve_structural_dag_v2(p)
        vr = verify_program(p, prog)
        if not vr.valid:
            raise RuntimeError(f"INVALID dev40 {pid}: {vr.error}")
        results.append({
            "id": pid, "dataset": ds, "family": e["family"], "tier": e["tier"],
            "ceiling_band": e.get("ceiling_band", ""),
            "nT": len(p.targets),
            "ops": vr.length, "peak": vr.peak_live_regs,
            "sample_ops": e.get("sample_submission_length"),
        })
    dt = time.time() - t0
    return {"elapsed_s": round(dt, 2), "results": results}


def main():
    t0 = time.time()
    scored_map = load_puzzles(ROOT / "data" / "puzzles.csv")
    practice_map = load_puzzles(ROOT / "data" / "practice_puzzles.csv")
    meta = json.loads((ROOT / "benchmarks" / "scored_metadata.json").read_text())["puzzles"]

    work = []
    for pid, p in scored_map.items():
        m = meta[pid]
        work.append((
            pid, list(p.starting_values), list(p.targets), int(p.value_limit),
            m["predicted_family"], m["predicted_tier"], float(m["family_confidence"])
        ))

    with mp.Pool(processes=4) as pool:
        rows = pool.map(analyze_one_scored, work)

    dt_scan = time.time() - t0
    print(f"Scanned ALL {len(rows)} scored puzzles in {dt_scan:.1f}s (4 workers)")

    by_fam = defaultdict(list)
    for r in rows:
        by_fam[r["pred_fam"]].append(r)

    print("\n=== GENERALIZATION ON ALL 1,000 SCORED PUZZLES (data/puzzles.csv) ===")
    print(f"{'PredFamily':14s} | {'N':4s} | {'nT':5s} | {'MDL>=12':15s} | {'ExMult':15s} | {'Combined':15s} | {'TargCov':7s} | {'MedSm':6s} | {'DomClean':8s}")
    print("-" * 112)
    summary = {}
    for fam in ["shared", "multiplicative", "mixed", "independent", "tiny"]:
        rs = by_fam[fam]
        n = len(rs)
        nt = sum(r["nT"] for r in rs)
        mdl_d = sum(1 for r in rs if r.get("any_mdl"))
        ex_d = sum(1 for r in rs if r.get("any_exact"))
        comb_d = sum(1 for r in rs if r.get("any_det"))
        cov_t = sum(r.get("any_cov", 0) for r in rs)
        med_sm = statistics.median([r["smooth_ex"] for r in rs]) if rs else 0.0
        dom_clean = sum(1 for r in rs if r["dom_mdl"] < 12.0 and not r["dom_exact"])
        print(
            f"{fam:14s} | {n:4d} | {nt:5d} | {mdl_d:3d}/{n:3d} ({100*mdl_d/max(1,n):5.1f}%) | "
            f"{ex_d:3d}/{n:3d} ({100*ex_d/max(1,n):5.1f}%) | {comb_d:3d}/{n:3d} ({100*comb_d/max(1,n):5.1f}%) | "
            f"{100*cov_t/max(1,nt):6.1f}% | {med_sm:+6.2f} | {dom_clean:3d}/{n:3d}"
        )
        summary[fam] = {
            "n_puzzles": n, "n_targets": nt,
            "mdl_detected": mdl_d, "exact_mult_detected": ex_d, "combined_detected": comb_d,
            "target_coverage_pct": round(100 * cov_t / max(1, nt), 2),
            "median_smooth_excess": round(med_sm, 3),
            "dom_window_clean": dom_clean,
        }

    sh = by_fam["shared"]
    sh_atom50 = sum(1 for r in sh if r["nT"] > 0 and r["atom_cov"] / r["nT"] >= 0.5)
    sh_atom_cov_pct = 100.0 * sum(r["atom_cov"] for r in sh) / max(1, sum(r["nT"] for r in sh))
    print(f"\nPredicted shared degree-2 atom coverage: {sh_atom50}/{len(sh)} ({100*sh_atom50/len(sh):.1f}%) have >=50% targets via deg-2 monomials ({sh_atom_cov_pct:.1f}% total targets)")

    mx = by_fam["mixed"]
    mx_full_det = sum(1 for r in mx if r["mdl_full"] >= 12.0 or r["exact_full"])
    mx_out_det = sum(1 for r in mx if r["out_mdl"] >= 12.0 or r["out_exact"])
    mx_dom_clean = sum(1 for r in mx if r["dom_mdl"] < 12.0 and not r["dom_exact"])
    mx_med_dom = statistics.median([r["dom_frac"] for r in mx])
    print(
        f"Predicted mixed partition: dom_clean={mx_dom_clean}/{len(mx)} ({100*mx_dom_clean/len(mx):.1f}%), "
        f"median dom_frac={mx_med_dom:.3f}, full_only_det={mx_full_det}/{len(mx)}, "
        f"part_out_det={mx_out_det}/{len(mx)}, combined={summary['mixed']['combined_detected']}/{len(mx)}"
    )

    ind_hits = [r for r in by_fam["independent"] if r.get("any_det")]
    print(f"\nPredicted independent detections: {len(ind_hits)}/{len(by_fam['independent'])} ({100*len(ind_hits)/len(by_fam['independent']):.2f}%):")
    for r in ind_hits[:12]:
        print(f"  {r['id']} tier={r['pred_tier']} conf={r['fam_conf']:.3f} mdl_full={r['mdl_full']} out_mdl={r['out_mdl']} exact={r['exact_full']}/{r['out_exact']} sm={r['smooth_ex']:+.2f}")

    tot_t = sum(r["nT"] for r in rows)
    c_gt50 = sum(r["gt50"] for r in rows)
    c_gt85 = sum(r["gt85"] for r in rows)
    c_gt99 = sum(r["gt99"] for r in rows)
    c_n1k = sum(r["near1k"] for r in rows)
    p_gt85 = sum(1 for r in rows if r["gt85"] > 0)
    print(f"\nScored 1,000 ceiling summary (nT={tot_t}): >0.5L={c_gt50} ({100*c_gt50/tot_t:.2f}%), >0.85L={c_gt85} ({100*c_gt85/tot_t:.2f}%, {p_gt85} puzzles), >0.99L={c_gt99}, L-T<=1000={c_n1k}")

    dev40_res = run_dev40_proto(scored_map, practice_map)
    sc_r = [r for r in dev40_res["results"] if r["dataset"] == "scored"]
    all_r = dev40_res["results"]
    sc_ops = sum(r["ops"] for r in sc_r)
    sc_nt = sum(r["nT"] for r in sc_r)
    sc_samp = sum(r["sample_ops"] for r in sc_r if r["sample_ops"])
    all_ops = sum(r["ops"] for r in all_r)
    all_nt = sum(r["nT"] for r in all_r)
    max_pk = max(r["peak"] for r in all_r)
    print(f"\n=== VERIFIED proto_solver_v2 ON dev40 (40/40 VALID, time={dev40_res['elapsed_s']}s, max_peak={max_pk}<=48) ===")
    print(f"dev40_scored (32 puzzles, {sc_nt} targets): {sc_ops:,} ops ({sc_ops/sc_nt:.2f} ops/T) vs sample_sub {sc_samp:,} ops ({sc_samp/sc_nt:.2f} ops/T) -> -{100*(1-sc_ops/sc_samp):.1f}% ({sc_samp/sc_ops:.2f}x)")
    print(f"dev40_all    (40 puzzles, {all_nt} targets): {all_ops:,} ops ({all_ops/all_nt:.2f} ops/T)")
    for fam in ["shared", "multiplicative", "mixed", "independent"]:
        fr = [r for r in sc_r if r["family"] == fam]
        fo = sum(r["ops"] for r in fr)
        fn = sum(r["nT"] for r in fr)
        fs = sum(r["sample_ops"] for r in fr if r["sample_ops"])
        print(f"  dev40_scored {fam:14s} (n={len(fr):2d}, nT={fn:3d}): {fo:5d} ops ({fo/fn:5.2f} ops/T) vs sample {fs:5d} ({fs/fn:5.2f} ops/T)")

    out_gen = {
        "scan_time_s": round(dt_scan, 2),
        "n_scored_puzzles": len(rows),
        "n_scored_targets": tot_t,
        "by_predicted_family": summary,
        "shared_atom_ge50_puzzles": sh_atom50,
        "shared_atom_total_cov_pct": round(sh_atom_cov_pct, 2),
        "mixed_dom_clean": mx_dom_clean,
        "mixed_median_dom_frac": round(mx_med_dom, 3),
        "mixed_full_only_det": mx_full_det,
        "mixed_out_only_det": mx_out_det,
        "predicted_ind_hits": len(ind_hits),
        "predicted_ind_hit_details": ind_hits,
        "ceiling_scored": {
            "gt_05L_targets": c_gt50, "gt_085L_targets": c_gt85,
            "gt_085L_puzzles": p_gt85, "gt_099L_targets": c_gt99, "le_1000_below_L": c_n1k
        },
        "dev40_proto_v2": {
            "elapsed_s": dev40_res["elapsed_s"],
            "verified_all": len(all_r),
            "max_peak_live_regs": max_pk,
            "dev40_scored_ops": sc_ops,
            "dev40_scored_targets": sc_nt,
            "dev40_scored_ops_per_t": round(sc_ops / sc_nt, 3),
            "dev40_scored_sample_ops": sc_samp,
            "dev40_all_ops": all_ops,
            "dev40_all_targets": all_nt,
            "dev40_all_ops_per_t": round(all_ops / all_nt, 3),
            "per_puzzle": dev40_res["results"],
        },
    }
    (ROOT / "runs" / "structure" / "scored_generalization.json").write_text(json.dumps(out_gen, indent=2))
    print("\nSaved runs/structure/scored_generalization.json")


if __name__ == "__main__":
    main()
