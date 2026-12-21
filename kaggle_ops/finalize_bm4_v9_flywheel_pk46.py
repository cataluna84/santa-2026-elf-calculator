#!/usr/bin/env python3
"""Finalize TASK-78 (second-pass BM v4-Lean -> TW9 flywheel on pk>=46 ind+mix + 56-60b ind from head 139940):
  - Strictly verify every program (init_139940, bm4_lean, bm4_lean_v9) via src.verifier
  - Build strict monotone runs/bm4_v9_flywheel_pk46/bm4_v9_flywheel_pk46_best.csv (tie-break by lowest peak_live_regs)
  - Compare read-only against live store/best/
  - Aggregate full BM v4-Lean oracle & Soft-Reg-Cap attribution + Triwalk v9 Move 17E/17F/19 telemetry
  - Record exact post-run Kaggle GPU quota
  - NEVER modifies store/ or submissions/.
"""

from __future__ import annotations

import csv
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from kaggle_ops.common import WORKSPACE_ROOT, get_quota_summary
from src.verifier import load_puzzles, verify_program

csv.field_size_limit(16 * 1024 * 1024)

RUN_DIR = WORKSPACE_ROOT / "runs/bm4_v9_flywheel_pk46"
MANIFEST_PATH = RUN_DIR / "batch_manifest.json"
INIT_SNAP_CSV = RUN_DIR / "init_139940.csv"
SHARDS_JSON = RUN_DIR / "pk46_shards.json"
STORE_BEST_DIR = WORKSPACE_ROOT / "store/best"

OUT_BM4_CSV = RUN_DIR / "bm4_v9_flywheel_pk46_bm4_lean.csv"
OUT_TW9_CSV = RUN_DIR / "bm4_v9_flywheel_pk46_tw9.csv"
OUT_BEST_CSV = RUN_DIR / "bm4_v9_flywheel_pk46_best.csv"
SUMMARY_JSON = RUN_DIR / "analysis_summary.json"


def load_csv_map(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    with path.open("r", encoding="utf-8", newline="") as f:
        r = csv.reader(f)
        hdr = next(r, None)
        if hdr != ["id", "program"]:
            raise ValueError(f"Unexpected header in {path}: {hdr}")
        for row in r:
            if len(row) >= 2 and row[0].strip():
                out[row[0].strip()] = row[1].strip()
    return out


def write_csv(path: Path, ordered_ids: list[str], prog_map: dict[str, str]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["id", "program"])
        for pid in ordered_ids:
            w.writerow([pid, prog_map[pid]])
    tmp.replace(path)


def load_store_map_readonly(puzzle_ids: list[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for pid in puzzle_ids:
        p = STORE_BEST_DIR / f"{pid}.json"
        if p.is_file():
            obj = json.loads(p.read_text(encoding="utf-8"))
            prog = obj.get("program")
            if isinstance(prog, list):
                out[pid] = json.dumps(prog, separators=(",", ":"))
    return out


def verify_str(puzzle, prog_str: str) -> tuple[int, int, int]:
    prog = json.loads(prog_str)
    res = verify_program(puzzle, prog, compute_diagnostics=True)
    if not res.valid:
        raise ValueError(f"Invalid program for {puzzle.id}: {res.error}")
    return len(prog), int(res.peak_live_regs), len(prog_str.encode("utf-8"))


def agg_group(rows: list[dict], key_fn) -> dict:
    groups = defaultdict(lambda: {
        "puzzles": 0, "targets": 0, "target_bits": 0,
        "init_ops": 0, "bm4_ops": 0, "tw9_ops": 0, "best_ops": 0,
        "live_store_ops": 0, "live_merged_ops": 0,
        "init_pk48": 0, "bm4_pk48": 0, "tw9_pk48": 0, "best_pk48": 0, "live_pk48": 0, "live_merged_pk48": 0,
        "init_pk46_47": 0, "bm4_pk46_47": 0, "best_pk46_47": 0,
        "bm4_wins": 0, "tw9_extra_wins": 0, "best_wins": 0, "live_net_wins": 0,
        "pk48_decompressed_s1": 0, "pk48_decompressed_best": 0,
        "pk46_47_decompressed_s1": 0, "pk46_47_decompressed_best": 0,
        "tw9_wins_after_s1_decomp": 0,
    })
    for r in rows:
        k = key_fn(r)
        g = groups[k]
        g["puzzles"] += 1
        g["targets"] += r["n_targets"]
        g["target_bits"] += r["target_bits"]
        g["init_ops"] += r["init_ops"]
        g["bm4_ops"] += r["bm4_ops"]
        g["tw9_ops"] += r["tw9_ops"]
        g["best_ops"] += r["best_ops"]
        g["live_store_ops"] += r["live_store_ops"]
        g["live_merged_ops"] += r["live_merged_ops"]
        g["init_pk48"] += 1 if r["init_peak"] >= 48 else 0
        g["bm4_pk48"] += 1 if r["bm4_peak"] >= 48 else 0
        g["tw9_pk48"] += 1 if r["v9_peak"] >= 48 else 0
        g["best_pk48"] += 1 if r["best_peak"] >= 48 else 0
        g["live_pk48"] += 1 if r["live_store_peak"] >= 48 else 0
        g["live_merged_pk48"] += 1 if r["live_merged_peak"] >= 48 else 0
        g["init_pk46_47"] += 1 if 46 <= r["init_peak"] <= 47 else 0
        g["bm4_pk46_47"] += 1 if 46 <= r["bm4_peak"] <= 47 else 0
        g["best_pk46_47"] += 1 if 46 <= r["best_peak"] <= 47 else 0
        if r["bm4_ops"] < r["init_ops"]:
            g["bm4_wins"] += 1
        if r["best_ops"] < r["bm4_ops"]:
            g["tw9_extra_wins"] += 1
            if r["bm4_peak"] < r["init_peak"]:
                g["tw9_wins_after_s1_decomp"] += 1
        if r["best_ops"] < r["init_ops"]:
            g["best_wins"] += 1
        if r["live_merged_ops"] < r["live_store_ops"]:
            g["live_net_wins"] += 1
        if r["init_peak"] == 48 and r["bm4_peak"] < 48:
            g["pk48_decompressed_s1"] += 1
        if r["init_peak"] == 48 and r["best_peak"] < 48:
            g["pk48_decompressed_best"] += 1
        if 46 <= r["init_peak"] <= 47 and r["bm4_peak"] < r["init_peak"]:
            g["pk46_47_decompressed_s1"] += 1
        if 46 <= r["init_peak"] <= 47 and r["best_peak"] < r["init_peak"]:
            g["pk46_47_decompressed_best"] += 1

    out = {}
    for k, g in sorted(groups.items()):
        t = max(1, g["targets"])
        p = max(1, g["puzzles"])
        out[k] = {
            **g,
            "delta_bm4": g["bm4_ops"] - g["init_ops"],
            "delta_v9_extra": g["best_ops"] - g["bm4_ops"],
            "delta_best_vs_init": g["best_ops"] - g["init_ops"],
            "ops_per_p_bm4": round((g["bm4_ops"] - g["init_ops"]) / p, 3),
            "ops_per_p_best": round((g["best_ops"] - g["init_ops"]) / p, 3),
            "net_merge_vs_live": g["live_merged_ops"] - g["live_store_ops"],
            "init_ops_per_t": round(g["init_ops"] / t, 4),
            "best_ops_per_t": round(g["best_ops"] / t, 4),
        }
    return out


def merge_bench_dicts(summaries: list[dict]) -> dict:
    agg = {
        "puzzles": 0,
        "all_verified": True,
        "gpu_bank_builds": 0,
        "d3_bank_builds": 0,
        "d2_bank_builds": 0,
        "gpu_target_queries": 0,
        "d3_bloom_candidates": 0,
        "d3_false_positives": 0,
        "verified_hits": 0,
        "warm_strict_wins": 0,
        "warm_lateral_moves": 0,
        "warm_joint_wins": 0,
        "warm_pass_c2_wins": 0,
        "e1_wins": 0,
        "e1_d3_wins": 0,
        "e2_wins": 0,
        "e2_d3_wins": 0,
        "warm_peak_decomps": 0,
        "warm_remat_rescues": 0,
        "timing_ms": {},
        "wins_by_kernel": {},
        "ops_saved_by_kernel": {},
        "hits_by_kernel": {},
        "wins_by_rsrc": {},
        "v4_attribution": {},
    }
    scalar_keys = [
        "puzzles", "gpu_bank_builds", "d3_bank_builds", "d2_bank_builds", "gpu_target_queries",
        "d3_bloom_candidates", "d3_false_positives", "verified_hits",
        "warm_strict_wins", "warm_lateral_moves", "warm_joint_wins", "warm_pass_c2_wins",
        "e1_wins", "e1_d3_wins", "e2_wins", "e2_d3_wins", "warm_peak_decomps", "warm_remat_rescues",
    ]
    dict_keys = ["timing_ms", "wins_by_kernel", "ops_saved_by_kernel", "hits_by_kernel", "wins_by_rsrc"]
    for s in summaries:
        if not s:
            continue
        if not s.get("all_verified", True):
            agg["all_verified"] = False
        for k in scalar_keys:
            agg[k] += int(s.get(k, 0) or 0)
        for dk in dict_keys:
            for k, v in (s.get(dk) or {}).items():
                agg[dk][k] = agg[dk].get(k, 0) + v
        for k, v in (s.get("v4_attribution") or {}).items():
            if isinstance(v, dict):
                sub = agg["v4_attribution"].setdefault(k, {})
                for sk, sv in v.items():
                    sub[sk] = sub.get(sk, 0) + sv
            elif isinstance(v, (int, float)):
                agg["v4_attribution"][k] = agg["v4_attribution"].get(k, 0) + v
    if agg["gpu_bank_builds"] > 0:
        agg["mean_build_ms"] = round(agg["timing_ms"].get("build", 0.0) / agg["gpu_bank_builds"], 3)
    if agg["gpu_target_queries"] > 0:
        agg["mean_query_ms"] = round(agg["timing_ms"].get("query", 0.0) / agg["gpu_target_queries"], 3)
    return agg


def main() -> int:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    shards_spec = json.loads(SHARDS_JSON.read_text(encoding="utf-8"))
    all_ids = sorted(shards_spec["all_ids"])

    puzzles = load_puzzles(str(WORKSPACE_ROOT / "data/puzzles.csv"))
    meta = json.loads((WORKSPACE_ROOT / "benchmarks/scored_metadata.json").read_text(encoding="utf-8"))["puzzles"]
    init_map = load_csv_map(INIT_SNAP_CSV)
    live_store_map = load_store_map_readonly(all_ids)

    bm4_raw_map: dict[str, str] = {}
    tw9_raw_map: dict[str, str] = {}
    bm4_bench_by_id: dict[str, dict] = {}
    shard_bench_summaries = []
    shard_summaries = []
    v9_band_summaries: dict[str, dict] = {}

    for w in manifest["workers"]:
        s_idx = int(w["shard_index"])
        pdir = Path(w.get("pulled_dir") or (RUN_DIR / "pulled" / f"shard_{s_idx:02d}"))
        s_bm4 = load_csv_map(pdir / f"shard_{s_idx}_bm4_lean.csv")
        s_tw9 = load_csv_map(pdir / f"shard_{s_idx}_tw9.csv")
        if set(s_bm4.keys()) != set(w["puzzle_ids"]) or set(s_tw9.keys()) != set(w["puzzle_ids"]):
            raise ValueError(f"Shard {s_idx} ID mismatch!")
        bm4_raw_map.update(s_bm4)
        tw9_raw_map.update(s_tw9)

        bp = pdir / f"shard_{s_idx}_bm4_lean_bench.json"
        if bp.is_file():
            bj = json.loads(bp.read_text(encoding="utf-8"))
            if bj.get("summary"):
                shard_bench_summaries.append(bj["summary"])
            for item in bj.get("puzzles", []):
                if isinstance(item, dict) and "id" in item:
                    bm4_bench_by_id[item["id"]] = item

        sp = pdir / f"shard_{s_idx}_stats.json"
        st = json.loads(sp.read_text(encoding="utf-8")) if sp.is_file() else {}
        for bname, bsum in (st.get("tw9_band_summaries") or {}).items():
            agg = v9_band_summaries.setdefault(bname, {})
            for k in (
                "exact_d2_hits_17e", "exact_d2_accepts_17e", "exact_d2_improves_17e",
                "exact_d2_hits_17f", "exact_d2_accepts_17f", "exact_d2_improves_17f",
                "soft_cap_rescue_tries", "soft_cap_rescued_sched", "soft_cap_rescued_remat",
                "memetic_improves", "exact_d2_improves", "exact_d2_accepts", "delta_ops",
                "improved_puzzles", "puzzles",
            ):
                agg[k] = agg.get(k, 0) + int(bsum.get(k, 0) or 0)
        shard_summaries.append({
            "shard_index": s_idx,
            "kernel_ref": w["kernel_ref"],
            "version_number": w.get("version_number"),
            "puzzle_count": len(w["puzzle_ids"]),
            "status": st.get("status"),
            "all_rcs": st.get("all_rcs"),
            "gpu_wall_sec": st.get("gpu_wall_sec"),
            "tw9_wall_sec": st.get("tw9_wall_sec"),
            "total_elapsed_sec": st.get("total_elapsed_sec"),
            "build_bm4_sec": (st.get("build_info") or {}).get("bilinear_mitm_v4", {}).get("attempts", [{}])[-1].get("elapsed_sec"),
            "build_bm4_warnings": (st.get("build_info") or {}).get("bilinear_mitm_v4", {}).get("warning_count"),
            "build_tw9_sec": (st.get("build_info") or {}).get("triwalk_v9", {}).get("attempts", [{}])[-1].get("elapsed_sec"),
            "build_tw9_warnings": (st.get("build_info") or {}).get("triwalk_v9", {}).get("warning_count"),
            "unit_test": st.get("unit_test"),
            "gpu_telemetry_summary": st.get("gpu_telemetry_summary"),
            "stage_ops": st.get("stage_ops"),
        })

    out_bm4_map: dict[str, str] = {}
    out_tw9_map: dict[str, str] = {}
    out_best_map: dict[str, str] = {}
    rows: list[dict] = []

    for pid in all_ids:
        pz = puzzles[pid]
        t_bits = sum(int(t).bit_length() for t in pz.targets)
        max_bits = max(int(t).bit_length() for t in pz.targets)
        fam = meta[pid]["predicted_family"]
        band = meta[pid]["ceiling_band"]
        bit_band = "56-60b" if max_bits >= 56 else "<=55b"

        init_len, init_pk, _ = verify_str(pz, init_map[pid])
        bm4_len, bm4_pk, _ = verify_str(pz, bm4_raw_map[pid])
        tw9_len, tw9_pk, _ = verify_str(pz, tw9_raw_map[pid])
        live_prog = live_store_map.get(pid, init_map[pid])
        live_len, live_pk, _ = verify_str(pz, live_prog)

        bm4_cands = [
            (bm4_len, bm4_pk, 0, "bm4_lean", bm4_raw_map[pid]),
            (init_len, init_pk, 1, "init_139940", init_map[pid]),
        ]
        bm4_cands.sort(key=lambda x: (x[0], x[1], x[2]))
        m_bm4_len, m_bm4_pk, _, _, m_bm4_prog = bm4_cands[0]
        out_bm4_map[pid] = m_bm4_prog
        out_tw9_map[pid] = tw9_raw_map[pid]

        best_cands = [
            (tw9_len, tw9_pk, 0, "bm4_lean_v9", tw9_raw_map[pid]),
            (bm4_len, bm4_pk, 1, "bm4_lean", bm4_raw_map[pid]),
            (init_len, init_pk, 2, "init_139940", init_map[pid]),
        ]
        best_cands.sort(key=lambda x: (x[0], x[1], x[2]))
        best_len, best_pk, _, best_src, best_prog = best_cands[0]
        out_best_map[pid] = best_prog

        live_cands = [
            (best_len, best_pk, 0, best_prog),
            (live_len, live_pk, 1, live_prog),
        ]
        live_cands.sort(key=lambda x: (x[0], x[1], x[2]))
        lm_len, lm_pk, _, _ = live_cands[0]

        bp = bm4_bench_by_id.get(pid, {})
        rows.append({
            "id": pid,
            "family": fam,
            "bit_band": bit_band,
            "bucket": f"{fam}_{bit_band}",
            "ceiling_band": band,
            "max_bits": max_bits,
            "n_targets": len(pz.targets),
            "target_bits": t_bits,
            "init_ops": init_len,
            "init_peak": init_pk,
            "bm4_ops": m_bm4_len,
            "bm4_peak": m_bm4_pk,
            "tw9_ops": tw9_len,
            "v9_peak": tw9_pk,
            "best_ops": best_len,
            "best_peak": best_pk,
            "best_src": best_src if (best_len < init_len or best_pk < init_pk) else "init_139940",
            "delta_bm4": m_bm4_len - init_len,
            "delta_v9_extra": best_len - m_bm4_len,
            "delta_best_vs_init": best_len - init_len,
            "live_store_ops": live_len,
            "live_store_peak": live_pk,
            "live_merged_ops": lm_len,
            "live_merged_peak": lm_pk,
            "net_merge_vs_live": lm_len - live_len,
            "bm4_attr": {
                "builds": bp.get("builds", 0),
                "d3_builds": bp.get("d3_builds", 0),
                "queries": bp.get("queries", 0),
                "warm_wins": bp.get("warm_wins", 0),
                "e1": bp.get("e1_wins", 0),
                "e2": bp.get("e2_wins", 0),
                "c1": bp.get("joint_wins", 0),
                "c2": bp.get("c2_wins", 0),
                "k5": bp.get("k5_wins", 0),
                "k8": bp.get("k8_wins", 0),
                "k9": bp.get("k9_wins", 0),
                "k10": bp.get("k10_wins", 0),
                "win_d3_builds": bp.get("win_d3_builds", 0),
                "soft_att": bp.get("soft_att", 0),
                "soft_wins": bp.get("soft_wins", 0),
                "soft_ops": bp.get("soft_ops", 0),
                "soft_topo": bp.get("soft_topo", 0),
                "soft_remat": bp.get("soft_remat", 0),
                "peak_decomps": bp.get("peak_decomps", 0),
                "remat": bp.get("remat", 0),
            },
        })

    write_csv(OUT_BM4_CSV, all_ids, out_bm4_map)
    write_csv(OUT_TW9_CSV, all_ids, out_tw9_map)
    write_csv(OUT_BEST_CSV, all_ids, out_best_map)

    quota_after = get_quota_summary()
    q_before = (manifest.get("quota_before") or {}).get("resources", {}).get("GPU", {})
    q_after = (quota_after.get("resources") or {}).get("GPU", {})
    quota_delta_h = round(q_after.get("used_hours", 0.0) - q_before.get("used_hours", 0.0), 3)

    overall = agg_group(rows, lambda r: f"all_{len(rows)}")[f"all_{len(rows)}"]
    by_bucket = agg_group(rows, lambda r: r["bucket"])
    by_init_peak = agg_group(rows, lambda r: f"pk{r['init_peak']}")
    by_band = agg_group(rows, lambda r: r["ceiling_band"])
    bm4_oracle_agg = merge_bench_dicts(shard_bench_summaries)

    peak_dist_init = dict(sorted(Counter(r["init_peak"] for r in rows).items()))
    peak_dist_s1 = dict(sorted(Counter(r["bm4_peak"] for r in rows).items()))
    peak_dist_best = dict(sorted(Counter(r["best_peak"] for r in rows).items()))

    top_wins = sorted(
        [r for r in rows if r["delta_best_vs_init"] < 0],
        key=lambda r: (r["delta_best_vs_init"], r["best_peak"] - r["init_peak"], r["id"]),
    )

    v9_tel_total = {
        k: sum(int(b.get(k, 0) or 0) for b in v9_band_summaries.values())
        for k in (
            "exact_d2_hits_17e", "exact_d2_accepts_17e", "exact_d2_improves_17e",
            "exact_d2_hits_17f", "exact_d2_accepts_17f", "exact_d2_improves_17f",
            "soft_cap_rescue_tries", "soft_cap_rescued_sched", "soft_cap_rescued_remat",
            "memetic_improves", "exact_d2_improves", "delta_ops", "puzzles",
        )
    }

    summary = {
        "finalized_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "artifacts": {
            "init_snap_csv": str(INIT_SNAP_CSV.relative_to(WORKSPACE_ROOT)),
            "bm4_lean_csv": str(OUT_BM4_CSV.relative_to(WORKSPACE_ROOT)),
            "tw9_csv": str(OUT_TW9_CSV.relative_to(WORKSPACE_ROOT)),
            "best_csv": str(OUT_BEST_CSV.relative_to(WORKSPACE_ROOT)),
        },
        "quota": {
            "before": q_before,
            "after": q_after,
            "delta_used_hours": quota_delta_h,
        },
        "shards": shard_summaries,
        "overall": overall,
        "by_bucket": by_bucket,
        "by_init_peak": by_init_peak,
        "by_band": by_band,
        "peak_distributions": {
            "init": peak_dist_init,
            "after_s1_bm4_lean": peak_dist_s1,
            "after_s2_best": peak_dist_best,
        },
        "bm4_lean_oracle_agg": bm4_oracle_agg,
        "v9_telemetry": {
            "by_band": v9_band_summaries,
            "total": v9_tel_total,
        },
        "top_wins": top_wins[:35],
        "improved_count": len(top_wins),
        "lower_peak_ties": sum(1 for r in rows if r["delta_best_vs_init"] == 0 and r["best_peak"] < r["init_peak"]),
        "regressed_count": sum(1 for r in rows if r["delta_best_vs_init"] > 0),
        "per_puzzle": rows,
    }
    SUMMARY_JSON.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    v4a = bm4_oracle_agg.get("v4_attribution") or {}
    print(
        f"[FINALIZED {len(rows)}/{len(rows)} VALID] init={overall['init_ops']} (pk48={overall['init_pk48']}) "
        f"-> bm4_lean={overall['bm4_ops']} (d={overall['delta_bm4']}, wins={overall['bm4_wins']}, pk48={overall['bm4_pk48']}) "
        f"-> best={overall['best_ops']} (d={overall['delta_best_vs_init']}, v9_extra={overall['delta_v9_extra']}, "
        f"wins={overall['best_wins']}, pk48={overall['best_pk48']})\n"
        f"[SOFT-REG-CAP] att={v4a.get('soft_reg_cap_attempts')} wins={v4a.get('soft_reg_cap_wins')} "
        f"(-{v4a.get('soft_reg_cap_ops_saved')} ops; topo={v4a.get('soft_reg_cap_topo_wins')}, "
        f"remat={v4a.get('soft_reg_cap_remat_wins')}, regsched={v4a.get('soft_reg_cap_regsched_wins')}, "
        f"decomps={v4a.get('soft_reg_cap_decomps')}) wd3_builds={v4a.get('windowed_d3_builds')}\n"
        f"[V9 TELEMETRY] 17e={v9_tel_total['exact_d2_hits_17e']}/{v9_tel_total['exact_d2_accepts_17e']}/{v9_tel_total['exact_d2_improves_17e']} "
        f"17f={v9_tel_total['exact_d2_hits_17f']}/{v9_tel_total['exact_d2_accepts_17f']}/{v9_tel_total['exact_d2_improves_17f']} "
        f"m19_tries={v9_tel_total['soft_cap_rescue_tries']} "
        f"(sched={v9_tel_total['soft_cap_rescued_sched']}, remat={v9_tel_total['soft_cap_rescued_remat']}) "
        f"memetic_imp={v9_tel_total['memetic_improves']} ed2_imp={v9_tel_total['exact_d2_improves']} "
        f"raw_delta={v9_tel_total['delta_ops']}\n"
        f"[PEAK DIST] init={peak_dist_init} -> s1={peak_dist_s1} -> best={peak_dist_best}\n"
        f"[VS LIVE STORE] live={overall['live_store_ops']} -> merged={overall['live_merged_ops']} "
        f"(net_merge={overall['net_merge_vs_live']}, net_wins={overall['live_net_wins']})\n"
        f"[GPU QUOTA] {q_before.get('used_hours')}h -> {q_after.get('used_hours')}h "
        f"(delta=+{quota_delta_h}h, remaining={q_after.get('remaining_hours')}h)",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
