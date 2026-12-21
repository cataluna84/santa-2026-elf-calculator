#!/usr/bin/env python3
"""Finalize TASK-68: merge both private Kaggle 2x T4 GPU shard outputs (337 <=55b ind+mix puzzles),
verify every program with src.verifier, compute strict monotone min(init_140606, bm3, tw8) with
peak-live-register tie-breaking, compare read-only against live store/best/, record exact post-run
Kaggle GPU quota, and emit runs/bm3_tw8_le55b337/{bm3_tw8_le55b337_best.csv, analysis_summary.json}.
NEVER modifies store/ or submissions/.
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

RUN_DIR = WORKSPACE_ROOT / "runs/bm3_tw8_le55b337"
MANIFEST_PATH = RUN_DIR / "batch_manifest.json"
INIT_SNAP_CSV = RUN_DIR / "init_140606.csv"
SHARDS_JSON = RUN_DIR / "im337_shards.json"
STORE_BEST_DIR = WORKSPACE_ROOT / "store/best"

OUT_BM3_CSV = RUN_DIR / "bm3_tw8_le55b337_bm3.csv"
OUT_TW8_CSV = RUN_DIR / "bm3_tw8_le55b337_tw8.csv"
OUT_BEST_CSV = RUN_DIR / "bm3_tw8_le55b337_best.csv"
SUMMARY_JSON = RUN_DIR / "analysis_summary.json"


def bit_band_of(max_bits: int) -> str:
    if max_bits < 40:
        return "<40b"
    if max_bits <= 45:
        return "40-45b"
    return "46-55b"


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


def verify_str(puzzle, prog_str: str):
    prog = json.loads(prog_str)
    res = verify_program(puzzle, prog)
    if not res.valid:
        raise ValueError(f"Invalid program for {puzzle.id}: {res.error}")
    return len(prog), int(res.peak_live_regs), len(prog_str.encode("utf-8"))


def agg_group(rows: list[dict], key_fn) -> dict:
    groups = defaultdict(lambda: {
        "puzzles": 0, "targets": 0, "target_bits": 0,
        "init_ops": 0, "bm3_ops": 0, "tw8_ops": 0, "best_ops": 0, "live_store_ops": 0, "live_merged_ops": 0,
        "init_pk48": 0, "bm3_pk48": 0, "tw8_pk48": 0, "best_pk48": 0, "live_pk48": 0, "live_merged_pk48": 0,
        "bm3_wins": 0, "tw8_extra_wins": 0, "best_wins": 0, "live_net_wins": 0,
    })
    for r in rows:
        k = key_fn(r)
        g = groups[k]
        g["puzzles"] += 1
        g["targets"] += r["n_targets"]
        g["target_bits"] += r["target_bits"]
        g["init_ops"] += r["init_ops"]
        g["bm3_ops"] += r["bm3_ops"]
        g["tw8_ops"] += r["tw8_ops"]
        g["best_ops"] += r["best_ops"]
        g["live_store_ops"] += r["live_store_ops"]
        g["live_merged_ops"] += r["live_merged_ops"]
        g["init_pk48"] += 1 if r["init_peak"] >= 48 else 0
        g["bm3_pk48"] += 1 if r["bm3_peak"] >= 48 else 0
        g["tw8_pk48"] += 1 if r["tw8_peak"] >= 48 else 0
        g["best_pk48"] += 1 if r["best_peak"] >= 48 else 0
        g["live_pk48"] += 1 if r["live_store_peak"] >= 48 else 0
        g["live_merged_pk48"] += 1 if r["live_merged_peak"] >= 48 else 0
        if r["bm3_ops"] < r["init_ops"]:
            g["bm3_wins"] += 1
        if r["best_ops"] < r["bm3_ops"]:
            g["tw8_extra_wins"] += 1
        if r["best_ops"] < r["init_ops"]:
            g["best_wins"] += 1
        if r["live_merged_ops"] < r["live_store_ops"]:
            g["live_net_wins"] += 1

    out = {}
    for k, g in sorted(groups.items()):
        t = max(1, g["targets"])
        out[k] = {
            **g,
            "delta_bm3": g["bm3_ops"] - g["init_ops"],
            "delta_tw8_extra": g["best_ops"] - g["bm3_ops"],
            "delta_best_vs_init": g["best_ops"] - g["init_ops"],
            "net_merge_vs_live": g["live_merged_ops"] - g["live_store_ops"],
            "init_bits_per_op": round(g["target_bits"] / max(1, g["init_ops"]), 4),
            "best_bits_per_op": round(g["target_bits"] / max(1, g["best_ops"]), 4),
            "init_ops_per_t": round(g["init_ops"] / t, 4),
            "best_ops_per_t": round(g["best_ops"] / t, 4),
        }
    return out


def main() -> int:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    shards_spec = json.loads(SHARDS_JSON.read_text(encoding="utf-8"))
    all_ids = sorted(shards_spec["all_ids"])
    assert len(all_ids) == 337, len(all_ids)

    puzzles = load_puzzles(WORKSPACE_ROOT / "data/puzzles.csv")
    meta = json.loads((WORKSPACE_ROOT / "benchmarks/scored_metadata.json").read_text(encoding="utf-8"))["puzzles"]
    init_map = load_csv_map(INIT_SNAP_CSV)
    live_store_map = load_store_map_readonly(all_ids)

    bm3_raw_map: dict[str, str] = {}
    tw8_raw_map: dict[str, str] = {}
    bm3_bench_by_id: dict[str, dict] = {}
    shard_summaries = []

    for w in manifest["workers"]:
        s_idx = int(w["shard_index"])
        pdir = Path(w.get("pulled_dir") or (RUN_DIR / "pulled" / f"shard_{s_idx:02d}"))
        s_bm3 = load_csv_map(pdir / f"shard_{s_idx}_bm3.csv")
        s_tw8 = load_csv_map(pdir / f"shard_{s_idx}_tw8.csv")
        if set(s_bm3.keys()) != set(w["puzzle_ids"]) or set(s_tw8.keys()) != set(w["puzzle_ids"]):
            raise ValueError(f"Shard {s_idx} ID mismatch!")
        bm3_raw_map.update(s_bm3)
        tw8_raw_map.update(s_tw8)

        bp = pdir / f"shard_{s_idx}_bm3_bench.json"
        if bp.is_file():
            bj = json.loads(bp.read_text(encoding="utf-8"))
            for item in bj.get("puzzles", []):
                if isinstance(item, dict) and "id" in item:
                    bm3_bench_by_id[item["id"]] = item

        sp = pdir / f"shard_{s_idx}_stats.json"
        st = json.loads(sp.read_text(encoding="utf-8")) if sp.is_file() else {}
        shard_summaries.append({
            "shard_index": s_idx,
            "kernel_ref": w["kernel_ref"],
            "version_number": w.get("version_number"),
            "puzzle_count": len(w["puzzle_ids"]),
            "status": st.get("status"),
            "all_rcs": st.get("all_rcs"),
            "gpu_wall_sec": st.get("gpu_wall_sec"),
            "tw8_wall_sec": st.get("tw8_wall_sec"),
            "total_elapsed_sec": st.get("total_elapsed_sec"),
            "build_bm3_sec": (st.get("build_info") or {}).get("bilinear_mitm", {}).get("attempts", [{}])[-1].get("elapsed_sec"),
            "build_tw8_sec": (st.get("build_info") or {}).get("triwalk_v8", {}).get("attempts", [{}])[-1].get("elapsed_sec"),
            "gpu_telemetry_summary": st.get("gpu_telemetry_summary"),
            "stage_ops": st.get("stage_ops"),
        })

    # Verify every candidate and take strict monotone min with peak_live_regs tie-break
    out_bm3_map: dict[str, str] = {}
    out_tw8_map: dict[str, str] = {}
    out_best_map: dict[str, str] = {}
    rows: list[dict] = []

    for pid in all_ids:
        pz = puzzles[pid]
        t_bits = sum(int(t).bit_length() for t in pz.targets)
        max_bits = max(int(t).bit_length() for t in pz.targets)
        b_band = bit_band_of(max_bits)
        fam = meta[pid]["predicted_family"]
        c_band = meta[pid]["ceiling_band"]

        init_len, init_pk, _ = verify_str(pz, init_map[pid])
        bm3_len, bm3_pk, _ = verify_str(pz, bm3_raw_map[pid])
        tw8_len, tw8_pk, _ = verify_str(pz, tw8_raw_map[pid])
        live_prog = live_store_map.get(pid, init_map[pid])
        live_len, live_pk, _ = verify_str(pz, live_prog)

        # Monotone BM3 vs init (prefer strictly shorter, or equal len with lower peak_regs)
        bm3_cands = [
            (bm3_len, bm3_pk, 0, "bm3", bm3_raw_map[pid]),
            (init_len, init_pk, 1, "init", init_map[pid]),
        ]
        bm3_cands.sort(key=lambda x: (x[0], x[1], x[2]))
        m_bm3_len, m_bm3_pk, _, _, m_bm3_prog = bm3_cands[0]
        out_bm3_map[pid] = m_bm3_prog
        out_tw8_map[pid] = tw8_raw_map[pid]

        # Monotone BEST across (init, bm3, tw8): strict shortest ops, tie-break by lowest peak_live_regs
        best_cands = [
            (tw8_len, tw8_pk, 0, "bm3_tw8", tw8_raw_map[pid]),
            (bm3_len, bm3_pk, 1, "bm3", bm3_raw_map[pid]),
            (init_len, init_pk, 2, "init_140606", init_map[pid]),
        ]
        best_cands.sort(key=lambda x: (x[0], x[1], x[2]))
        best_len, best_pk, _, best_src, best_prog = best_cands[0]
        out_best_map[pid] = best_prog

        # Read-only comparison against live store/best/
        live_cands = [
            (best_len, best_pk, 0, best_prog),
            (live_len, live_pk, 1, live_prog),
        ]
        live_cands.sort(key=lambda x: (x[0], x[1], x[2]))
        lm_len, lm_pk, _, _ = live_cands[0]

        bp = bm3_bench_by_id.get(pid, {})
        rows.append({
            "id": pid,
            "family": fam,
            "bit_band": b_band,
            "ceiling_band": c_band,
            "max_bits": max_bits,
            "n_targets": len(pz.targets),
            "target_bits": t_bits,
            "init_ops": init_len,
            "init_peak": init_pk,
            "bm3_ops": m_bm3_len,
            "bm3_peak": m_bm3_pk,
            "tw8_ops": tw8_len,
            "tw8_peak": tw8_pk,
            "best_ops": best_len,
            "best_peak": best_pk,
            "best_src": best_src if (best_len < init_len or best_pk < init_pk) else "init_140606",
            "delta_bm3": m_bm3_len - init_len,
            "delta_tw8_extra": best_len - m_bm3_len,
            "delta_best_vs_init": best_len - init_len,
            "live_store_ops": live_len,
            "live_store_peak": live_pk,
            "live_merged_ops": lm_len,
            "live_merged_peak": lm_pk,
            "net_merge_vs_live": lm_len - live_len,
            "bm3_attr": {
                "e1": bp.get("warm_e1_wins", 0),
                "e2": bp.get("warm_e2_wins", 0),
                "c1": bp.get("warm_joint_wins", 0),
                "c2": bp.get("warm_pass_c2_wins", 0),
                "remat": bp.get("warm_remat_rescues", 0),
                "decomp": bp.get("warm_peak_decomps", 0),
                "wins_by_kernel": bp.get("wins_by_kernel", []),
            },
        })

    write_csv(OUT_BM3_CSV, all_ids, out_bm3_map)
    write_csv(OUT_TW8_CSV, all_ids, out_tw8_map)
    write_csv(OUT_BEST_CSV, all_ids, out_best_map)

    quota_after = get_quota_summary()
    q_before = (manifest.get("quota_before") or {}).get("resources", {}).get("GPU", {})
    q_after = (quota_after.get("resources") or {}).get("GPU", {})
    quota_delta_h = round(q_after.get("used_hours", 0.0) - q_before.get("used_hours", 0.0), 3)

    overall = agg_group(rows, lambda r: "all_337")["all_337"]
    by_family = agg_group(rows, lambda r: r["family"])
    by_bit_band = agg_group(rows, lambda r: r["bit_band"])
    by_family_bit_band = agg_group(rows, lambda r: f"{r['family']}|{r['bit_band']}")
    by_ceiling_band = agg_group(rows, lambda r: r["ceiling_band"])

    # Aggregate BM v3 oracle/pass stats across all 337 puzzles
    bm3_agg = defaultdict(int)
    bm3_kernel_wins = defaultdict(int)
    for pid in all_ids:
        bp = bm3_bench_by_id.get(pid, {})
        for k in (
            "gpu_bank_builds", "d3_bank_builds", "d2_bank_builds", "gpu_target_queries",
            "total_d3_bloom_cands", "total_d3_false_pos", "total_verified_hits",
            "total_pollard_factors", "total_pollard_pairs",
            "warm_strict_wins", "warm_lateral_moves", "warm_joint_wins", "warm_pass_c2_wins",
            "warm_e1_wins", "warm_e2_wins", "warm_e1_queries", "warm_e2_queries",
            "warm_peak_decomps", "warm_remat_rescues",
        ):
            bm3_agg[k] += int(bp.get(k, 0) or 0)
        wbk = bp.get("wins_by_kernel")
        if isinstance(wbk, list):
            for ki, cnt in enumerate(wbk):
                bm3_kernel_wins[f"K{ki}"] += int(cnt or 0)
        elif isinstance(wbk, dict):
            for kk, cnt in wbk.items():
                bm3_kernel_wins[str(kk)] += int(cnt or 0)

    top_wins = sorted(
        [r for r in rows if r["delta_best_vs_init"] < 0],
        key=lambda r: (r["delta_best_vs_init"], r["best_peak"] - r["init_peak"], r["id"]),
    )

    summary = {
        "finalized_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "artifacts": {
            "init_snap_csv": str(INIT_SNAP_CSV.relative_to(WORKSPACE_ROOT)),
            "bm3_csv": str(OUT_BM3_CSV.relative_to(WORKSPACE_ROOT)),
            "tw8_csv": str(OUT_TW8_CSV.relative_to(WORKSPACE_ROOT)),
            "best_csv": str(OUT_BEST_CSV.relative_to(WORKSPACE_ROOT)),
        },
        "quota": {
            "before": q_before,
            "after": q_after,
            "delta_used_hours": quota_delta_h,
        },
        "shards": shard_summaries,
        "overall": overall,
        "by_family": by_family,
        "by_bit_band": by_bit_band,
        "by_family_bit_band": by_family_bit_band,
        "by_ceiling_band": by_ceiling_band,
        "bm3_oracle_agg": dict(bm3_agg),
        "bm3_kernel_wins": dict(bm3_kernel_wins),
        "top_wins": top_wins[:25],
        "improved_count": len(top_wins),
        "lower_peak_ties": sum(1 for r in rows if r["delta_best_vs_init"] == 0 and r["best_peak"] < r["init_peak"]),
        "regressed_count": sum(1 for r in rows if r["delta_best_vs_init"] > 0),
        "per_puzzle": rows,
    }
    SUMMARY_JSON.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print(
        f"[FINALIZED 337/337 VALID] init={overall['init_ops']} (pk48={overall['init_pk48']}) "
        f"-> bm3={overall['bm3_ops']} (d={overall['delta_bm3']}, wins={overall['bm3_wins']}, pk48={overall['bm3_pk48']}) "
        f"-> best={overall['best_ops']} (d={overall['delta_best_vs_init']}, tw8_extra={overall['delta_tw8_extra']}, "
        f"wins={overall['best_wins']}, pk48={overall['best_pk48']})\n"
        f"[VS LIVE STORE] live={overall['live_store_ops']} -> merged={overall['live_merged_ops']} "
        f"(net_merge={overall['net_merge_vs_live']}, net_wins={overall['live_net_wins']})\n"
        f"[GPU QUOTA] {q_before.get('used_hours')}h -> {q_after.get('used_hours')}h "
        f"(delta=+{quota_delta_h}h, remaining={q_after.get('remaining_hours')}h)",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
