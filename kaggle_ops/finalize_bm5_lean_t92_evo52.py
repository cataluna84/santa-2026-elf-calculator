#!/usr/bin/env python3
"""Finalize TASK-94 (Final Surgical Pure-GPU BM v5-Lean Dense-K5 16M+3M, Soft-Reg-Cap <= 54, 44s/p
on 43 TASK-92-evolved 46-60b + 9 TASK-91-evolved ind+mix = 52 puzzles from head 139,178):
  - Strictly verify every program (init_139178 and BM v5-Lean) via src.verifier
  - Build strict monotone CSV (tie-break equal ops by strictly lower peak_live_regs):
      * runs/kaggle_bm5_lean_t92_evo52/bm5_lean_t92_evo52_best.csv
  - Compare read-only against live store/best/
  - Aggregate full BM v5-Lean (Dense-K5 16M+3M + Soft-Reg-Cap + kernel) attribution
  - Record exact post-run Kaggle GPU quota & ops/GPU-hr
  - NEVER modifies store/ or submissions/.
"""

from __future__ import annotations

import csv
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from kaggle_ops.common import WORKSPACE_ROOT, get_quota_summary
from src.verifier import load_puzzles, verify_program

csv.field_size_limit(16 * 1024 * 1024)

RUN_DIR = WORKSPACE_ROOT / "runs/kaggle_bm5_lean_t92_evo52"
MANIFEST_PATH = RUN_DIR / "batch_manifest.json"
INIT_SNAP_CSV = RUN_DIR / "init_139178.csv"
SHARDS_JSON = RUN_DIR / "cohort52_shards.json"
STORE_BEST_DIR = WORKSPACE_ROOT / "store/best"

OUT_BEST_CSV = RUN_DIR / "bm5_lean_t92_evo52_best.csv"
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
        "init_ops": 0, "best_ops": 0,
        "live_store_ops": 0, "live_merged_ops": 0,
        "init_pk48": 0, "best_pk48": 0,
        "live_pk48": 0, "live_merged_pk48": 0,
        "best_wins": 0, "tie_pk_decomps": 0, "live_net_wins": 0,
        "k5_total_wins": 0, "k5_stream_wins": 0, "k5_stream_ops": 0,
        "soft_reg_wins": 0, "pk48_decompressed": 0,
    })
    for r in rows:
        k = key_fn(r)
        g = groups[k]
        g["puzzles"] += 1
        g["targets"] += r["n_targets"]
        g["target_bits"] += r["target_bits"]
        g["init_ops"] += r["init_ops"]
        g["best_ops"] += r["best_ops"]
        g["live_store_ops"] += r["live_store_ops"]
        g["live_merged_ops"] += r["live_merged_ops"]
        g["init_pk48"] += 1 if r["init_peak"] >= 48 else 0
        g["best_pk48"] += 1 if r["best_peak"] >= 48 else 0
        g["live_pk48"] += 1 if r["live_store_peak"] >= 48 else 0
        g["live_merged_pk48"] += 1 if r["live_merged_peak"] >= 48 else 0
        if r["best_ops"] < r["init_ops"]:
            g["best_wins"] += 1
        elif r["best_ops"] == r["init_ops"] and r["best_peak"] < r["init_peak"]:
            g["tie_pk_decomps"] += 1
        if r["live_merged_ops"] < r["live_store_ops"]:
            g["live_net_wins"] += 1
        g["k5_total_wins"] += r["k5_wins"]
        g["k5_stream_wins"] += r["k5_stream_wins"]
        g["k5_stream_ops"] += r["k5_stream_ops"]
        g["soft_reg_wins"] += r["soft_wins"]
        if r["init_peak"] >= 48 and r["best_peak"] < 48:
            g["pk48_decompressed"] += 1

    out = {}
    for k, g in sorted(groups.items()):
        t = max(1, g["targets"])
        p = max(1, g["puzzles"])
        out[k] = {
            **g,
            "delta_best_vs_init": g["best_ops"] - g["init_ops"],
            "ops_per_p_best": round((g["best_ops"] - g["init_ops"]) / p, 3),
            "pk48_delta_best": g["best_pk48"] - g["init_pk48"],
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
        "shared_d1_wins": 0,
        "timing_ms": {},
        "wins_by_kernel": {},
        "ops_saved_by_kernel": {},
        "hits_by_kernel": {},
        "wins_by_rsrc": {},
        "v4_attribution": {},
        "v5_attribution": {},
    }
    scalar_keys = [
        "puzzles", "gpu_bank_builds", "d3_bank_builds", "d2_bank_builds", "gpu_target_queries",
        "d3_bloom_candidates", "d3_false_positives", "verified_hits",
        "warm_strict_wins", "warm_lateral_moves", "warm_joint_wins", "warm_pass_c2_wins",
        "e1_wins", "e1_d3_wins", "e2_wins", "e2_d3_wins", "warm_peak_decomps", "warm_remat_rescues",
        "shared_d1_wins",
    ]
    dict_keys = ["timing_ms", "wins_by_kernel", "ops_saved_by_kernel", "hits_by_kernel", "wins_by_rsrc"]
    v5_avg_keys = {"avg_ms_k5", "avg_ms_ediv_k5"}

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
        for ak in ("v4_attribution", "v5_attribution"):
            for k, v in (s.get(ak) or {}).items():
                if ak == "v5_attribution" and k in v5_avg_keys:
                    continue
                if isinstance(v, dict):
                    sub = agg[ak].setdefault(k, {})
                    for sk, sv in v.items():
                        sub[sk] = sub.get(sk, 0) + sv
                elif isinstance(v, (int, float)):
                    agg[ak][k] = agg[ak].get(k, 0) + v

    if agg["gpu_bank_builds"] > 0:
        agg["mean_build_ms"] = round(agg["timing_ms"].get("build", 0.0) / agg["gpu_bank_builds"], 3)
    if agg["gpu_target_queries"] > 0:
        agg["mean_query_ms"] = round(agg["timing_ms"].get("query", 0.0) / agg["gpu_target_queries"], 3)
        agg["v5_attribution"]["avg_ms_k5"] = round(agg["timing_ms"].get("k5", 0.0) / agg["gpu_target_queries"], 3)
        agg["v5_attribution"]["avg_ms_ediv_k5"] = round(agg["timing_ms"].get("ediv_k5", 0.0) / agg["gpu_target_queries"], 3)
    return agg


def main() -> int:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    shards_spec = json.loads(SHARDS_JSON.read_text(encoding="utf-8"))
    all_ids = sorted(shards_spec["all_ids"])
    meta_by_id = {p["id"]: p for p in shards_spec["puzzles"]}

    puzzles = load_puzzles(str(WORKSPACE_ROOT / "data/puzzles.csv"))
    init_map = load_csv_map(INIT_SNAP_CSV)
    live_store_map = load_store_map_readonly(all_ids)

    bm5_raw_map: dict[str, str] = {}
    bm5_bench_by_id: dict[str, dict] = {}
    shard_bench_summaries = []
    shard_summaries = []

    for w in manifest["workers"]:
        s_idx = int(w["shard_index"])
        pdir = Path(w.get("pulled_dir") or (RUN_DIR / "pulled" / f"shard_{s_idx:02d}"))
        s_bm5 = load_csv_map(pdir / f"shard_{s_idx}_bm5_lean.csv")
        if set(s_bm5.keys()) != set(w["puzzle_ids"]):
            raise ValueError(f"Shard {s_idx} ID mismatch!")
        bm5_raw_map.update(s_bm5)

        bp = pdir / f"shard_{s_idx}_bm5_lean_bench.json"
        if bp.is_file():
            bj = json.loads(bp.read_text(encoding="utf-8"))
            if bj.get("summary"):
                shard_bench_summaries.append(bj["summary"])
            for item in bj.get("puzzles", []):
                if isinstance(item, dict) and "id" in item:
                    bm5_bench_by_id[item["id"]] = item

        sp = pdir / f"shard_{s_idx}_stats.json"
        st = json.loads(sp.read_text(encoding="utf-8")) if sp.is_file() else {}
        shard_summaries.append({
            "shard_index": s_idx,
            "kernel_ref": w["kernel_ref"],
            "version_number": w.get("version_number"),
            "server_privacy_check": w.get("server_privacy_check"),
            "status": st.get("status"),
            "count": w["count"],
            "gpu_wall_sec": st.get("gpu_wall_sec"),
            "total_elapsed_sec": st.get("total_elapsed_sec"),
            "bm5_warnings": (st.get("build_info") or {}).get("bilinear_mitm_v5", {}).get("warning_count"),
            "gpu_telemetry_summary": st.get("gpu_telemetry_summary"),
            "all_rcs": st.get("all_rcs"),
        })

    assert len(bm5_raw_map) == 52

    best_out_map: dict[str, str] = {}
    rows: list[dict] = []

    for pid in all_ids:
        pz = puzzles[pid]
        pm = meta_by_id[pid]
        il, ipk, _ = verify_str(pz, init_map[pid])
        b_l, b_pk, _ = verify_str(pz, bm5_raw_map[pid])

        # Strict monotone min(init_139178, bm5_lean), tie-break equal ops by strictly lower peak_live_regs
        best_choice = sorted(
            [
                (b_l, b_pk, 1, "bm5_lean", bm5_raw_map[pid]),
                (il, ipk, 0, "init", init_map[pid]),
            ],
            key=lambda x: (x[0], x[1], x[2]),
        )[0]
        best_out_map[pid] = best_choice[4]

        if pid in live_store_map:
            ll, lpk, _ = verify_str(pz, live_store_map[pid])
        else:
            ll, lpk = il, ipk
        lm = min((best_choice[0], best_choice[1]), (ll, lpk))

        bp = bm5_bench_by_id.get(pid, {})
        rows.append({
            "id": pid,
            "family": pm["family"],
            "macro_stratum": pm["macro_stratum"],
            "stratum": pm["stratum"],
            "sub_stratum": pm["sub_stratum"],
            "source_sub_tier": pm.get("source_sub_tier", "unknown"),
            "evo_origin": pm["evo_origin"],
            "evo_type": pm["evo_type"],
            "prior_delta_ops": pm["prior_delta_ops"],
            "prior_delta_pk": pm["prior_delta_pk"],
            "band": pm["band"],
            "max_bits": pm["max_bits"],
            "n_targets": pm["n_targets"],
            "target_bits": pm["target_bits"],
            "init_ops": il,
            "init_peak": ipk,
            "best_ops": best_choice[0],
            "best_peak": best_choice[1],
            "best_src": best_choice[3],
            "delta_total": best_choice[0] - il,
            "peak_delta": best_choice[1] - ipk,
            "live_store_ops": ll,
            "live_store_peak": lpk,
            "live_merged_ops": lm[0],
            "live_merged_peak": lm[1],
            "k5_wins": int(bp.get("k5_wins", 0) or 0),
            "k5_stream_wins": int(bp.get("k5_stream_wins", 0) or 0),
            "k5_stream_ops": int(bp.get("k5_stream_ops", 0) or 0),
            "soft_wins": int(bp.get("soft_wins", 0) or 0),
            "warm_wins": int(bp.get("warm_wins", 0) or 0),
            "joint_wins": int(bp.get("joint_wins", 0) or 0),
        })

    write_csv(OUT_BEST_CSV, all_ids, best_out_map)

    overall = agg_group(rows, lambda _: "all")["all"]
    by_macro_stratum = agg_group(rows, lambda r: r["macro_stratum"])
    by_stratum = agg_group(rows, lambda r: r["stratum"])
    by_sub_stratum = agg_group(rows, lambda r: r["sub_stratum"])
    by_family = agg_group(rows, lambda r: r["family"])
    by_band = agg_group(rows, lambda r: r["band"])

    merged_bm5_bench = merge_bench_dicts(shard_bench_summaries)

    quota_after = get_quota_summary()
    q_before = manifest.get("quota_before", {}).get("resources", {}).get("GPU", {}).get("used_hours")
    q_after = quota_after.get("resources", {}).get("GPU", {}).get("used_hours")
    actual_gpu_hours = round(q_after - q_before, 4) if (q_before is not None and q_after is not None) else None

    total_wall_hr = sum(float(s.get("total_elapsed_sec") or 0.0) for s in shard_summaries) / 3600.0
    gpu_wall_hr = sum(float(s.get("gpu_wall_sec") or 0.0) for s in shard_summaries) / 3600.0
    billed_hr = actual_gpu_hours if (actual_gpu_hours and actual_gpu_hours > 0) else total_wall_hr

    ops_per_gpu_hr_billed = round((-overall["delta_best_vs_init"]) / billed_hr, 2) if billed_hr > 0 else None
    ops_per_gpu_hr_wall = round((-overall["delta_best_vs_init"]) / total_wall_hr, 2) if total_wall_hr > 0 else None
    ops_per_gpu_hr_gpu_only = round((-overall["delta_best_vs_init"]) / gpu_wall_hr, 2) if gpu_wall_hr > 0 else None

    top_wins = sorted([r for r in rows if r["delta_total"] < 0], key=lambda r: (r["delta_total"], r["id"]))
    tie_decomps = sorted([r for r in rows if r["delta_total"] == 0 and r["peak_delta"] < 0], key=lambda r: (r["peak_delta"], r["id"]))

    summary = {
        "finalized_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "task_id": "TASK-94",
        "experiment_id": "EXP-088_bm5_lean_t92_evo52",
        "dataset_ref": manifest.get("dataset_ref"),
        "quota_before_gpu_hr": q_before,
        "quota_after_gpu_hr": q_after,
        "quota_remaining_gpu_hr": quota_after.get("resources", {}).get("GPU", {}).get("remaining_hours"),
        "actual_gpu_hours_used": actual_gpu_hours,
        "sum_shard_wall_hours": round(total_wall_hr, 4),
        "sum_gpu_wall_hours": round(gpu_wall_hr, 4),
        "ops_per_gpu_hr_billed": ops_per_gpu_hr_billed,
        "ops_per_gpu_hr_wall": ops_per_gpu_hr_wall,
        "ops_per_gpu_hr_gpu_only": ops_per_gpu_hr_gpu_only,
        "overall": overall,
        "by_macro_stratum": by_macro_stratum,
        "by_stratum": by_stratum,
        "by_sub_stratum": by_sub_stratum,
        "by_family": by_family,
        "by_band": by_band,
        "bm5_lean_bench_summary": merged_bm5_bench,
        "shards": shard_summaries,
        "top_wins": top_wins,
        "tie_decomps": tie_decomps,
        "per_puzzle": rows,
        "outputs": {
            "best_csv": str(OUT_BEST_CSV),
        },
    }
    SUMMARY_JSON.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    v5a = merged_bm5_bench.get("v5_attribution") or {}
    v4a = merged_bm5_bench.get("v4_attribution") or {}
    print(f"=== TASK-94 PURE-GPU FINALIZED ({len(rows)}/52 VALID) ===")
    print(
        f"Init={overall['init_ops']} -> BM v5-Lean (16M+3M)={overall['best_ops']} "
        f"(delta={overall['delta_best_vs_init']}, {overall['best_wins']} wins, {overall['tie_pk_decomps']} tie pk decomps)"
    )
    print(
        f"pk48: {overall['init_pk48']} -> {overall['best_pk48']} "
        f"(delta={overall['pk48_delta_best']}, decompressed={overall['pk48_decompressed']})"
    )
    print(
        f"Dense-K5 (16M+3M): total_wins={v5a.get('k5_total_wins')} (-{v5a.get('k5_total_ops_saved')} ops), "
        f"stream_wins={v5a.get('k5_stream_wins')} (-{v5a.get('k5_stream_ops_saved')} ops), "
        f"stream_hits={v5a.get('k5_stream_hits')}, avg_ms_k5={v5a.get('avg_ms_k5')}ms | "
        f"Soft-Reg-Cap wins={v4a.get('soft_reg_cap_wins')}/{v4a.get('soft_reg_cap_attempts')} (-{v4a.get('soft_reg_cap_ops_saved')} ops)"
    )
    print(
        f"GPU hours: billed={actual_gpu_hours}h, wall={round(total_wall_hr, 4)}h, gpu_only={round(gpu_wall_hr, 4)}h | "
        f"ops/GPU-hr: billed={ops_per_gpu_hr_billed}, wall={ops_per_gpu_hr_wall}, gpu_only={ops_per_gpu_hr_gpu_only}"
    )
    print(f"Read-only vs live store: net_merge_delta={overall['net_merge_vs_live']} ({overall['live_net_wins']} puzzles strictly improved)")
    for sname, sg in by_stratum.items():
        print(
            f"  {sname:20s}: n={sg['puzzles']:3d} init={sg['init_ops']:5d} best={sg['best_ops']:5d} "
            f"delta={sg['delta_best_vs_init']:4d} ({sg['ops_per_p_best']:+.3f}/p) wins={sg['best_wins']:2d} "
            f"tie_pk={sg['tie_pk_decomps']:2d} pk48={sg['init_pk48']}->{sg['best_pk48']} "
            f"k5_stream={sg['k5_stream_wins']} soft={sg['soft_reg_wins']}"
        )
    print(f"Saved: {OUT_BEST_CSV} & {SUMMARY_JSON}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
