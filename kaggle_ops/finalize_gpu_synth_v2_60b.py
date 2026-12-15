#!/usr/bin/env python3
"""Monotone-merge all 4 stages (cold, bm, tw_a, tw_b) from both Kaggle 2xT4 shards against
runs/kaggle_gpu_synth_v2_60b/init_143179.csv (strictly shortest verified program, tiebreak lowest
peak_live_regs), emitting:
  - runs/kaggle_gpu_synth_v2_60b/im137_v2_60b_best.csv
  - runs/kaggle_gpu_synth_v2_60b/im137_v2_60b_cold_all.csv
  - runs/kaggle_gpu_synth_v2_60b/im137_v2_60b_merge_summary.json
Never modifies store/ or submissions/cleanroom_wave8_current.csv.
"""

from __future__ import annotations

import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from kaggle_ops.common import WORKSPACE_ROOT, get_quota_summary
from src.verifier import load_puzzles, verify_program

csv.field_size_limit(16 * 1024 * 1024)

RUN_DIR = WORKSPACE_ROOT / "runs/kaggle_gpu_synth_v2_60b"
MANIFEST_PATH = RUN_DIR / "batch_manifest.json"
INIT_CSV = RUN_DIR / "init_143179.csv"
OUT_BEST_CSV = RUN_DIR / "im137_v2_60b_best.csv"
OUT_COLD_CSV = RUN_DIR / "im137_v2_60b_cold_all.csv"
OUT_SUMMARY_JSON = RUN_DIR / "im137_v2_60b_merge_summary.json"


def load_csv_map(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    if not path.is_file():
        return out
    with path.open("r", encoding="utf-8", newline="") as f:
        r = csv.reader(f)
        hdr = next(r, None)
        if hdr != ["id", "program"]:
            raise ValueError(f"Unexpected header in {path}: {hdr}")
        for row in r:
            if len(row) >= 2 and row[0].strip():
                out[row[0].strip()] = row[1].strip()
    return out


def eval_cand(puzzle, prog_str: str | None) -> tuple[bool, int, int, str]:
    if not prog_str:
        return False, 10**9, 10**9, ""
    try:
        prog = json.loads(prog_str)
    except Exception:
        return False, 10**9, 10**9, ""
    if not isinstance(prog, list):
        return False, 10**9, 10**9, ""
    res = verify_program(puzzle, prog)
    if not res.valid:
        return False, 10**9, 10**9, ""
    norm = json.dumps(prog, separators=(",", ":"))
    if len(norm.encode("utf-8")) > 131072 or len(prog) > 4096:
        return False, 10**9, 10**9, ""
    return True, int(res.length), int(res.peak_live_regs), norm


def better(a: tuple[int, int], b: tuple[int, int]) -> bool:
    return a < b


def main() -> int:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    puzzles = load_puzzles(WORKSPACE_ROOT / "data/puzzles.csv")
    meta = json.loads((WORKSPACE_ROOT / "benchmarks/scored_metadata.json").read_text(encoding="utf-8"))["puzzles"]
    init_map = load_csv_map(INIT_CSV)

    all_ids: list[str] = []
    stage_maps: dict[str, dict[str, str]] = {"cold": {}, "bm": {}, "tw_a": {}, "tw_b": {}}
    shard_telemetry = []
    cold_bench_by_id: dict[str, dict] = {}
    bm_bench_by_id: dict[str, dict] = {}

    for w in manifest["workers"]:
        si = int(w["shard_index"])
        s_dir = RUN_DIR / f"shard_{si:02d}"
        if not s_dir.is_dir():
            raise FileNotFoundError(f"Missing pulled shard directory: {s_dir}")
        all_ids.extend(w["puzzle_ids"])
        for st_name, fname in (
            ("cold", "shard_cold.csv"),
            ("bm", "shard_bm.csv"),
            ("tw_a", "shard_tw_a.csv"),
            ("tw_b", "shard_tw_b.csv"),
        ):
            m = load_csv_map(s_dir / fname)
            stage_maps[st_name].update(m)

        for g in (0, 1):
            cb_p = s_dir / f"gpu{g}_cold_bench.json"
            if cb_p.is_file():
                cb = json.loads(cb_p.read_text(encoding="utf-8"))
                for rec in cb.get("puzzles", []):
                    cold_bench_by_id[rec["id"]] = rec
            bb_p = s_dir / f"gpu{g}_bm_bench.json"
            if bb_p.is_file():
                bb = json.loads(bb_p.read_text(encoding="utf-8"))
                for rec in bb.get("puzzles", []):
                    bm_bench_by_id[rec["id"]] = rec

        stats_p = s_dir / "shard_stats.json"
        tel_p = s_dir / "gpu_telemetry.json"
        st_obj = json.loads(stats_p.read_text(encoding="utf-8")) if stats_p.is_file() else {}
        tel_obj = json.loads(tel_p.read_text(encoding="utf-8")) if tel_p.is_file() else {}
        tw_a_sum = json.loads((s_dir / "shard_tw_a_summary.json").read_text(encoding="utf-8")) if (s_dir / "shard_tw_a_summary.json").is_file() else {}
        tw_b_sum = json.loads((s_dir / "shard_tw_b_summary.json").read_text(encoding="utf-8")) if (s_dir / "shard_tw_b_summary.json").is_file() else {}
        shard_telemetry.append({
            "shard_index": si,
            "puzzle_count": len(w["puzzle_ids"]),
            "status": st_obj.get("status"),
            "all_rcs": st_obj.get("all_rcs"),
            "gpu_wall_sec": st_obj.get("gpu_wall_sec"),
            "stage3a_sec": (st_obj.get("stage3a") or {}).get("elapsed_sec"),
            "stage3b_sec": (st_obj.get("stage3b") or {}).get("elapsed_sec"),
            "total_elapsed_sec": st_obj.get("total_elapsed_sec"),
            "gpu_telemetry_summary": tel_obj.get("summary") or st_obj.get("gpu_telemetry_summary"),
            "tw_a_summary": tw_a_sum,
            "tw_b_summary": tw_b_sum,
        })

    all_ids = sorted(set(all_ids))
    assert len(all_ids) == 137, f"Expected 137 unique puzzle IDs, got {len(all_ids)}"

    best_rows: list[tuple[str, str]] = []
    cold_rows: list[tuple[str, str]] = []

    invalid_counts = Counter()
    winner_stage_counts = Counter()
    strict_win_stage_counts = Counter()

    # Cumulative monotone totals at each stage: init -> +cold -> +bm -> +tw_a -> +tw_b
    cum_stages = ["init", "cold", "bm", "tw_a", "tw_b"]
    cum_ops = {s: 0 for s in cum_stages}
    cum_pk48 = {s: 0 for s in cum_stages}
    cum_wins_vs_init = {s: 0 for s in cum_stages}
    standalone_wins = Counter()
    standalone_delta_sum = Counter()

    twa_beats_twb = 0
    twb_beats_twa = 0
    twa_eq_twb = 0
    twb_incremental_over_twa_ops = 0
    twb_incremental_over_twa_puzzles = 0
    twa_incremental_over_twb_ops = 0
    twa_incremental_over_twb_puzzles = 0

    def mk_grp():
        return {"puzzles": 0, "targets": 0, "before_ops": 0, "after_ops": 0, "improved": 0, "before_pk48": 0, "after_pk48": 0}

    by_family = defaultdict(mk_grp)
    by_bits = defaultdict(mk_grp)
    by_band = defaultdict(mk_grp)
    by_family_band = defaultdict(mk_grp)
    per_puzzle_records = []

    for pid in all_ids:
        puz = puzzles[pid]
        info = meta[pid]
        fam = str(info["predicted_family"])
        max_bits = max(int(t).bit_length() for t in puz.targets)
        bkt = f"{max_bits}b"
        band = str(info["ceiling_band"])
        n_t = len(puz.targets)

        ev = {}
        ev["init"] = eval_cand(puz, init_map.get(pid))
        if not ev["init"][0]:
            raise RuntimeError(f"Init baseline invalid for {pid}!")

        for st in ("cold", "bm", "tw_a", "tw_b"):
            ev[st] = eval_cand(puz, stage_maps[st].get(pid))
            if stage_maps[st].get(pid) is not None and not ev[st][0]:
                invalid_counts[st] += 1

        if ev["cold"][0]:
            cold_rows.append((pid, ev["cold"][3]))

        # Cumulative monotone ladder: init -> +cold -> +bm -> +tw_a -> +tw_b
        cur_best_key = (ev["init"][1], ev["init"][2])
        cur_best_prog = ev["init"][3]
        cur_best_stage = "init"
        cum_ops["init"] += cur_best_key[0]
        cum_pk48["init"] += int(cur_best_key[1] >= 48)

        after_twa_key = None
        for st in ("cold", "bm", "tw_a", "tw_b"):
            if ev[st][0]:
                k = (ev[st][1], ev[st][2])
                if k[0] < ev["init"][1]:
                    standalone_wins[st] += 1
                    standalone_delta_sum[st] += (k[0] - ev["init"][1])
                if better(k, cur_best_key):
                    cur_best_key = k
                    cur_best_prog = ev[st][3]
                    cur_best_stage = st
            cum_ops[st] += cur_best_key[0]
            cum_pk48[st] += int(cur_best_key[1] >= 48)
            if cur_best_key[0] < ev["init"][1]:
                cum_wins_vs_init[st] += 1
            if st == "tw_a":
                after_twa_key = cur_best_key

        if ev["tw_a"][0] and ev["tw_b"][0]:
            la, lb = ev["tw_a"][1], ev["tw_b"][1]
            if la < lb:
                twa_beats_twb += 1
            elif lb < la:
                twb_beats_twa += 1
            else:
                twa_eq_twb += 1

        if cur_best_key[0] < after_twa_key[0]:
            twb_incremental_over_twa_ops += (cur_best_key[0] - after_twa_key[0])
            twb_incremental_over_twa_puzzles += 1

        without_twa = min(
            [(ev[s][1], ev[s][2]) for s in ("init", "cold", "bm", "tw_b") if ev[s][0]]
        )
        if cur_best_key[0] < without_twa[0]:
            twa_incremental_over_twb_ops += (cur_best_key[0] - without_twa[0])
            twa_incremental_over_twb_puzzles += 1

        best_rows.append((pid, cur_best_prog))
        winner_stage_counts[cur_best_stage] += 1
        delta = cur_best_key[0] - ev["init"][1]
        if delta < 0:
            strict_win_stage_counts[cur_best_stage] += 1

        for grp_dict, gkey in (
            (by_family, fam),
            (by_bits, bkt),
            (by_band, band),
            (by_family_band, f"{fam}|{band}"),
        ):
            g = grp_dict[gkey]
            g["puzzles"] += 1
            g["targets"] += n_t
            g["before_ops"] += ev["init"][1]
            g["after_ops"] += cur_best_key[0]
            g["improved"] += int(delta < 0)
            g["before_pk48"] += int(ev["init"][2] >= 48)
            g["after_pk48"] += int(cur_best_key[1] >= 48)

        cb_rec = cold_bench_by_id.get(pid, {})
        per_puzzle_records.append({
            "id": pid,
            "family": fam,
            "max_bits": max_bits,
            "ceiling_band": band,
            "n_targets": n_t,
            "init_ops": ev["init"][1],
            "cold_ops": ev["cold"][1] if ev["cold"][0] else None,
            "bm_ops": ev["bm"][1] if ev["bm"][0] else None,
            "tw_a_ops": ev["tw_a"][1] if ev["tw_a"][0] else None,
            "tw_b_ops": ev["tw_b"][1] if ev["tw_b"][0] else None,
            "best_ops": cur_best_key[0],
            "delta_ops": delta,
            "init_peak_regs": ev["init"][2],
            "best_peak_regs": cur_best_key[1],
            "winner_stage": cur_best_stage,
            "cold_banks_evaluated": cb_rec.get("banks_evaluated"),
            "cold_banks_per_sec": cb_rec.get("banks_per_sec"),
            "cold_bilin_targets": (cb_rec.get("src_counts") or [None] * 9)[2],
            "cold_t2t_bilin_targets": cb_rec.get("t2t_bilin_targets"),
        })

    # Write im137_v2_60b_best.csv and im137_v2_60b_cold_all.csv
    with OUT_BEST_CSV.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["id", "program"])
        w.writerows(best_rows)

    with OUT_COLD_CSV.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["id", "program"])
        w.writerows(cold_rows)

    def finalize_grp(d):
        out = {}
        for k, v in sorted(d.items()):
            t = max(1, v["targets"])
            out[k] = {
                **v,
                "delta_ops": v["after_ops"] - v["before_ops"],
                "mean_delta_per_puzzle": round((v["after_ops"] - v["before_ops"]) / max(1, v["puzzles"]), 3),
                "win_rate_pct": round(100.0 * v["improved"] / max(1, v["puzzles"]), 1),
                "pk48_delta": v["after_pk48"] - v["before_pk48"],
                "before_ops_per_t": round(v["before_ops"] / t, 4),
                "after_ops_per_t": round(v["after_ops"] / t, 4),
            }
        return out

    top25_wins = sorted(per_puzzle_records, key=lambda x: (x["delta_ops"], -x["max_bits"], x["id"]))[:25]

    # Aggregate gpu_synth_v2 bench stats across all 137 puzzles
    cold_src_totals = [0] * 9
    cold_banks_total = 0
    cold_sec_total = 0.0
    cold_t2t_bilin_total = 0
    for rec in cold_bench_by_id.values():
        cold_banks_total += int(rec.get("banks_evaluated") or 0)
        cold_sec_total += float(rec.get("elapsed_sec") or 0.0)
        cold_t2t_bilin_total += int(rec.get("t2t_bilin_targets") or 0)
        sc = rec.get("src_counts") or []
        for idx, val in enumerate(sc[:9]):
            cold_src_totals[idx] += int(val)

    try:
        quota_after = get_quota_summary()
    except Exception as exc:
        quota_after = {"error": str(exc)}

    total_targets = sum(r["n_targets"] for r in per_puzzle_records)
    init_full_1000_ops = sum(len(json.loads(p)) for p in init_map.values())
    summary = {
        "puzzles": len(all_ids),
        "cold_valid_count": len(cold_rows),
        "total_targets": total_targets,
        "init_full_1000_ops": init_full_1000_ops,
        "init_total_ops": cum_ops["init"],
        "best_total_ops": cum_ops["tw_b"],
        "delta_ops": cum_ops["tw_b"] - cum_ops["init"],
        "mean_delta_per_puzzle": round((cum_ops["tw_b"] - cum_ops["init"]) / len(all_ids), 3),
        "improved_puzzles": cum_wins_vs_init["tw_b"],
        "win_rate_pct": round(100.0 * cum_wins_vs_init["tw_b"] / len(all_ids), 1),
        "pk48_init": cum_pk48["init"],
        "pk48_final": cum_pk48["tw_b"],
        "pk48_delta": cum_pk48["tw_b"] - cum_pk48["init"],
        "init_ops_per_t": round(cum_ops["init"] / total_targets, 4),
        "best_ops_per_t": round(cum_ops["tw_b"] / total_targets, 4),
        "projected_full_1000_ops": init_full_1000_ops + (cum_ops["tw_b"] - cum_ops["init"]),
        "invalid_candidates_rejected": dict(invalid_counts),
        "stage_ladder_cumulative": {
            s: {
                "ops": cum_ops[s],
                "cum_delta_vs_init": cum_ops[s] - cum_ops["init"],
                "step_delta": 0 if i == 0 else cum_ops[s] - cum_ops[cum_stages[i - 1]],
                "pk48": cum_pk48[s],
                "wins_vs_init": cum_wins_vs_init[s],
            }
            for i, s in enumerate(cum_stages)
        },
        "standalone_vs_init": {
            s: {"wins": standalone_wins[s], "sum_strict_win_delta": standalone_delta_sum[s]}
            for s in ("cold", "bm", "tw_a", "tw_b")
        },
        "bidirectional_crossover": {
            "tw_a_beats_tw_b": twa_beats_twb,
            "tw_b_beats_tw_a": twb_beats_twa,
            "tw_a_eq_tw_b": twa_eq_twb,
            "tw_b_incremental_over_all_earlier_ops": twb_incremental_over_twa_ops,
            "tw_b_incremental_over_all_earlier_puzzles": twb_incremental_over_twa_puzzles,
            "tw_a_incremental_over_init_cold_bm_twb_ops": twa_incremental_over_twb_ops,
            "tw_a_incremental_over_init_cold_bm_twb_puzzles": twa_incremental_over_twb_puzzles,
        },
        "gpu_synth_v2_oracle_totals": {
            "puzzles_in_bench": len(cold_bench_by_id),
            "total_banks_evaluated": cold_banks_total,
            "avg_banks_per_sec": round(cold_banks_total / cold_sec_total, 2) if cold_sec_total > 0 else 0.0,
            "src_counts": {
                "P0": cold_src_totals[0],
                "P1": cold_src_totals[1],
                "BILIN_RES": cold_src_totals[2],
                "P2_WIDE": cold_src_totals[3],
                "P3A": cold_src_totals[4],
                "P3B": cold_src_totals[5],
                "P3C": cold_src_totals[6],
                "T2T_ANCHOR": cold_src_totals[7],
                "FALLBACK": cold_src_totals[8],
            },
            "t2t_bilin_targets": cold_t2t_bilin_total,
        },
        "winner_stage_counts_all": dict(winner_stage_counts),
        "winner_stage_counts_strict_wins": dict(strict_win_stage_counts),
        "by_family": finalize_grp(by_family),
        "by_bits": finalize_grp(by_bits),
        "by_ceiling_band": finalize_grp(by_band),
        "by_family_and_band": finalize_grp(by_family_band),
        "top25_wins": top25_wins,
        "shard_telemetry": shard_telemetry,
        "quota_after": quota_after,
        "outputs": {
            "best_csv": str(OUT_BEST_CSV),
            "cold_all_csv": str(OUT_COLD_CSV),
            "summary_json": str(OUT_SUMMARY_JSON),
        },
    }
    OUT_SUMMARY_JSON.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print(
        f"[FINALIZE] 137/137 verified! init={summary['init_total_ops']} -> best={summary['best_total_ops']} "
        f"(delta={summary['delta_ops']}, mean={summary['mean_delta_per_puzzle']}/p, "
        f"wins={summary['improved_puzzles']}/137 = {summary['win_rate_pct']}%) "
        f"pk48: {summary['pk48_init']} -> {summary['pk48_final']} "
        f"cold_saved={len(cold_rows)}/137",
        flush=True,
    )
    for s in cum_stages:
        r = summary["stage_ladder_cumulative"][s]
        print(f"  stage {s:4s}: ops={r['ops']} (cum={r['cum_delta_vs_init']:+d}, step={r['step_delta']:+d}) pk48={r['pk48']} wins={r['wins_vs_init']}", flush=True)
    for fam, g in summary["by_family"].items():
        print(f"  family {fam:11s}: n={g['puzzles']} {g['before_ops']} -> {g['after_ops']} (delta={g['delta_ops']:+d}, mean={g['mean_delta_per_puzzle']}/p, wins={g['improved']}/{g['puzzles']})", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
