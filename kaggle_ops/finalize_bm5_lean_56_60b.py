#!/usr/bin/env python3
"""Finalize TASK-86 (BM v5-Lean Dense-K5 -> Triwalk v9 GO on 129 unseen 46-60b ind+mix from head 139531):
  - Strictly verify every program (init_139531, Stage 1 bm5_lean, Stage 2 tw9) via src.verifier
  - Build strict monotone CSVs (tie-break equal ops by strictly lower peak_live_regs):
      * runs/kaggle_bm5_lean_56_60b/bm5_lean_56_60b_s1.csv
      * runs/kaggle_bm5_lean_56_60b/bm5_lean_56_60b_s2.csv
      * runs/kaggle_bm5_lean_56_60b/bm5_lean_56_60b_best.csv
  - Compare read-only against live store/best/
  - Aggregate full BM v5-Lean (Dense-K5 + Soft-Reg-Cap) + Triwalk v9 (Move 17F + Move 19) attribution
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

RUN_DIR = WORKSPACE_ROOT / "runs/kaggle_bm5_lean_56_60b"
MANIFEST_PATH = RUN_DIR / "batch_manifest.json"
INIT_SNAP_CSV = RUN_DIR / "init_139531.csv"
SHARDS_JSON = RUN_DIR / "cohort129_shards.json"
STORE_BEST_DIR = WORKSPACE_ROOT / "store/best"

OUT_S1_CSV = RUN_DIR / "bm5_lean_56_60b_s1.csv"
OUT_S2_CSV = RUN_DIR / "bm5_lean_56_60b_s2.csv"
OUT_BEST_CSV = RUN_DIR / "bm5_lean_56_60b_best.csv"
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
        "init_ops": 0, "s1_ops": 0, "s2_ops": 0, "best_ops": 0,
        "live_store_ops": 0, "live_merged_ops": 0,
        "init_pk48": 0, "s1_pk48": 0, "s2_pk48": 0, "best_pk48": 0,
        "live_pk48": 0, "live_merged_pk48": 0,
        "s1_wins": 0, "s2_extra_wins": 0, "best_wins": 0, "live_net_wins": 0,
        "k5_total_wins": 0, "k5_stream_wins": 0, "k5_stream_ops": 0,
        "soft_reg_wins": 0, "pk48_decompressed_s1": 0, "pk48_decompressed_best": 0,
    })
    for r in rows:
        k = key_fn(r)
        g = groups[k]
        g["puzzles"] += 1
        g["targets"] += r["n_targets"]
        g["target_bits"] += r["target_bits"]
        g["init_ops"] += r["init_ops"]
        g["s1_ops"] += r["s1_ops"]
        g["s2_ops"] += r["s2_ops"]
        g["best_ops"] += r["best_ops"]
        g["live_store_ops"] += r["live_store_ops"]
        g["live_merged_ops"] += r["live_merged_ops"]
        g["init_pk48"] += 1 if r["init_peak"] >= 48 else 0
        g["s1_pk48"] += 1 if r["s1_peak"] >= 48 else 0
        g["s2_pk48"] += 1 if r["s2_peak"] >= 48 else 0
        g["best_pk48"] += 1 if r["best_peak"] >= 48 else 0
        g["live_pk48"] += 1 if r["live_store_peak"] >= 48 else 0
        g["live_merged_pk48"] += 1 if r["live_merged_peak"] >= 48 else 0
        if r["s1_ops"] < r["init_ops"]:
            g["s1_wins"] += 1
        if r["best_ops"] < r["s1_ops"]:
            g["s2_extra_wins"] += 1
        if r["best_ops"] < r["init_ops"]:
            g["best_wins"] += 1
        if r["live_merged_ops"] < r["live_store_ops"]:
            g["live_net_wins"] += 1
        g["k5_total_wins"] += r["k5_wins"]
        g["k5_stream_wins"] += r["k5_stream_wins"]
        g["k5_stream_ops"] += r["k5_stream_ops"]
        g["soft_reg_wins"] += r["soft_wins"]
        if r["init_peak"] >= 48 and r["s1_peak"] < 48:
            g["pk48_decompressed_s1"] += 1
        if r["init_peak"] >= 48 and r["best_peak"] < 48:
            g["pk48_decompressed_best"] += 1

    out = {}
    for k, g in sorted(groups.items()):
        t = max(1, g["targets"])
        p = max(1, g["puzzles"])
        out[k] = {
            **g,
            "delta_s1": g["s1_ops"] - g["init_ops"],
            "delta_s2_extra": g["best_ops"] - g["s1_ops"],
            "delta_best_vs_init": g["best_ops"] - g["init_ops"],
            "ops_per_p_s1": round((g["s1_ops"] - g["init_ops"]) / p, 3),
            "ops_per_p_best": round((g["best_ops"] - g["init_ops"]) / p, 3),
            "pk48_delta_s1": g["s1_pk48"] - g["init_pk48"],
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

    s1_raw_map: dict[str, str] = {}
    s2_raw_map: dict[str, str] = {}
    bm5_bench_by_id: dict[str, dict] = {}
    shard_bench_summaries = []
    shard_summaries = []
    tw9_band_summaries: dict[str, dict] = {}

    for w in manifest["workers"]:
        s_idx = int(w["shard_index"])
        pdir = Path(w.get("pulled_dir") or (RUN_DIR / "pulled" / f"shard_{s_idx:02d}"))
        s_bm5 = load_csv_map(pdir / f"shard_{s_idx}_bm5_lean.csv")
        s_tw9 = load_csv_map(pdir / f"shard_{s_idx}_tw9.csv")
        if set(s_bm5.keys()) != set(w["puzzle_ids"]) or set(s_tw9.keys()) != set(w["puzzle_ids"]):
            raise ValueError(f"Shard {s_idx} ID mismatch!")
        s1_raw_map.update(s_bm5)
        s2_raw_map.update(s_tw9)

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
        for bname, bsum in (st.get("tw9_band_summaries") or {}).items():
            agg = tw9_band_summaries.setdefault(bname, {})
            for k, v in bsum.items():
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    agg[k] = agg.get(k, 0) + v
        shard_summaries.append({
            "shard_index": s_idx,
            "kernel_ref": w["kernel_ref"],
            "version_number": w.get("version_number"),
            "server_privacy_check": w.get("server_privacy_check"),
            "status": st.get("status"),
            "count": w["count"],
            "gpu_wall_sec": st.get("gpu_wall_sec"),
            "tw9_wall_sec": st.get("tw9_wall_sec"),
            "total_elapsed_sec": st.get("total_elapsed_sec"),
            "bm5_warnings": (st.get("build_info") or {}).get("bilinear_mitm_v5", {}).get("warning_count"),
            "tw9_warnings": (st.get("build_info") or {}).get("triwalk_v9", {}).get("warning_count"),
            "unit_test": st.get("unit_test"),
            "gpu_telemetry_summary": st.get("gpu_telemetry_summary"),
            "all_rcs": st.get("all_rcs"),
        })

    assert len(s1_raw_map) == 129 and len(s2_raw_map) == 129

    s1_out_map: dict[str, str] = {}
    s2_out_map: dict[str, str] = {}
    best_out_map: dict[str, str] = {}
    rows: list[dict] = []

    for pid in all_ids:
        pz = puzzles[pid]
        pm = meta_by_id[pid]
        il, ipk, _ = verify_str(pz, init_map[pid])
        b_l, b_pk, _ = verify_str(pz, s1_raw_map[pid])
        t_l, t_pk, _ = verify_str(pz, s2_raw_map[pid])

        # Stage 1 monotone vs init (tie-break strictly lower peak_live_regs)
        s1_best = sorted(
            [(b_l, b_pk, 0, s1_raw_map[pid]), (il, ipk, 1, init_map[pid])],
            key=lambda x: (x[0], x[1], x[2]),
        )[0]
        # Stage 2 monotone vs Stage 1 & init (tie-break strictly lower peak_live_regs)
        s2_best = sorted(
            [
                (t_l, t_pk, 0, "tw9", s2_raw_map[pid]),
                (b_l, b_pk, 1, "bm5_lean", s1_raw_map[pid]),
                (il, ipk, 2, "init", init_map[pid]),
            ],
            key=lambda x: (x[0], x[1], x[2]),
        )[0]

        s1_out_map[pid] = s1_best[3]
        s2_out_map[pid] = s2_raw_map[pid]
        best_out_map[pid] = s2_best[4]

        # Read-only comparison vs live store/best/
        if pid in live_store_map:
            ll, lpk, _ = verify_str(pz, live_store_map[pid])
        else:
            ll, lpk = il, ipk
        lm = min((s2_best[0], s2_best[1]), (ll, lpk))

        bp = bm5_bench_by_id.get(pid, {})
        rows.append({
            "id": pid,
            "family": pm["family"],
            "stratum": pm["stratum"],
            "sub_stratum": pm["sub_stratum"],
            "band": pm["band"],
            "max_bits": pm["max_bits"],
            "n_targets": pm["n_targets"],
            "target_bits": pm["target_bits"],
            "init_ops": il,
            "init_peak": ipk,
            "s1_ops": s1_best[0],
            "s1_peak": s1_best[1],
            "s2_ops": t_l,
            "s2_peak": t_pk,
            "best_ops": s2_best[0],
            "best_peak": s2_best[1],
            "best_src": s2_best[3] if (s2_best[0] < il or s2_best[1] < ipk) else "init",
            "delta_s1": s1_best[0] - il,
            "delta_s2_extra": s2_best[0] - s1_best[0],
            "delta_total": s2_best[0] - il,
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

    write_csv(OUT_S1_CSV, all_ids, s1_out_map)
    write_csv(OUT_S2_CSV, all_ids, s2_out_map)
    write_csv(OUT_BEST_CSV, all_ids, best_out_map)

    overall = agg_group(rows, lambda _: "all")["all"]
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
    s1_gpu_wall_hr = sum(float(s.get("gpu_wall_sec") or 0.0) for s in shard_summaries) / 3600.0
    billed_hr = actual_gpu_hours if (actual_gpu_hours and actual_gpu_hours > 0) else total_wall_hr

    ops_per_gpu_hr_total = round((-overall["delta_best_vs_init"]) / billed_hr, 2) if billed_hr > 0 else None
    ops_per_gpu_hr_s1_only = round((-overall["delta_s1"]) / s1_gpu_wall_hr, 2) if s1_gpu_wall_hr > 0 else None
    ops_per_gpu_hr_wall = round((-overall["delta_best_vs_init"]) / total_wall_hr, 2) if total_wall_hr > 0 else None

    top_wins = sorted([r for r in rows if r["delta_total"] < 0], key=lambda r: (r["delta_total"], r["id"]))[:25]

    summary = {
        "finalized_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "task_id": "TASK-86",
        "experiment_id": "EXP-080_bm5_lean_56_60b",
        "dataset_ref": manifest.get("dataset_ref"),
        "quota_before_gpu_hr": q_before,
        "quota_after_gpu_hr": q_after,
        "quota_remaining_gpu_hr": quota_after.get("resources", {}).get("GPU", {}).get("remaining_hours"),
        "actual_gpu_hours_used": actual_gpu_hours,
        "sum_shard_wall_hours": round(total_wall_hr, 4),
        "sum_s1_gpu_wall_hours": round(s1_gpu_wall_hr, 4),
        "ops_per_gpu_hr_billed": ops_per_gpu_hr_total,
        "ops_per_gpu_hr_wall": ops_per_gpu_hr_wall,
        "ops_per_gpu_hr_s1_only": ops_per_gpu_hr_s1_only,
        "overall": overall,
        "by_stratum": by_stratum,
        "by_sub_stratum": by_sub_stratum,
        "by_family": by_family,
        "by_band": by_band,
        "bm5_lean_bench_summary": merged_bm5_bench,
        "tw9_band_summaries": tw9_band_summaries,
        "shards": shard_summaries,
        "top_wins": top_wins,
        "per_puzzle": rows,
        "outputs": {
            "s1_csv": str(OUT_S1_CSV),
            "s2_csv": str(OUT_S2_CSV),
            "best_csv": str(OUT_BEST_CSV),
        },
    }
    SUMMARY_JSON.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    v5a = merged_bm5_bench.get("v5_attribution") or {}
    v4a = merged_bm5_bench.get("v4_attribution") or {}
    print(f"=== TASK-86 FINALIZED ({len(rows)}/129 VALID) ===")
    print(
        f"Init={overall['init_ops']} -> Stage1(BM v5-Lean)={overall['s1_ops']} (d={overall['delta_s1']}, {overall['s1_wins']} wins) "
        f"-> Final(BM5+TW9)={overall['best_ops']} (d={overall['delta_best_vs_init']}, S2_extra={overall['delta_s2_extra']}, {overall['best_wins']} wins)"
    )
    print(
        f"pk48: {overall['init_pk48']} -> S1:{overall['s1_pk48']} -> Best:{overall['best_pk48']} "
        f"(delta={overall['pk48_delta_best']}, decompressed={overall['pk48_decompressed_best']})"
    )
    print(
        f"Dense-K5: total_wins={v5a.get('k5_total_wins')} (-{v5a.get('k5_total_ops_saved')} ops), "
        f"stream_wins={v5a.get('k5_stream_wins')} (-{v5a.get('k5_stream_ops_saved')} ops), "
        f"stream_hits={v5a.get('k5_stream_hits')}, avg_ms_k5={v5a.get('avg_ms_k5')}ms | "
        f"Soft-Reg-Cap wins={v4a.get('soft_reg_cap_wins')}/{v4a.get('soft_reg_cap_attempts')} (-{v4a.get('soft_reg_cap_ops_saved')} ops)"
    )
    print(
        f"GPU hours: billed={actual_gpu_hours}h, wall={round(total_wall_hr, 4)}h, S1_only={round(s1_gpu_wall_hr, 4)}h | "
        f"ops/GPU-hr: billed={ops_per_gpu_hr_total}, wall={ops_per_gpu_hr_wall}, S1_only={ops_per_gpu_hr_s1_only}"
    )
    print(f"Read-only vs live store: net_merge_delta={overall['net_merge_vs_live']} ({overall['live_net_wins']} puzzles strictly improved)")
    for sname, sg in by_stratum.items():
        print(
            f"  {sname:15s}: n={sg['puzzles']:3d} init={sg['init_ops']:5d} s1={sg['delta_s1']:4d} "
            f"s2={sg['delta_s2_extra']:4d} total={sg['delta_best_vs_init']:4d} ({sg['ops_per_p_best']:+.3f}/p) "
            f"pk48={sg['init_pk48']}->{sg['best_pk48']} k5_stream={sg['k5_stream_wins']}"
        )
    print(f"Saved: {OUT_BEST_CSV} & {SUMMARY_JSON}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
