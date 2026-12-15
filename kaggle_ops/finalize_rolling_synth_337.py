#!/usr/bin/env python3
"""Monotone-merge all 4 stages (cold, bm, tw_a, tw_b) from both Kaggle 2xT4 shards against
runs/kaggle_rolling_synth_337/init_142397.csv (strictly shortest verified program, tiebreak
lowest peak_live_regs), emitting:
  - runs/kaggle_rolling_synth_337/im337_rs_v31_best.csv
  - runs/kaggle_rolling_synth_337/im337_rs_v31_cold_all.csv
  - runs/kaggle_rolling_synth_337/im337_rs_v31_merge_summary.json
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

RUN_DIR = WORKSPACE_ROOT / "runs/kaggle_rolling_synth_337"
MANIFEST_PATH = RUN_DIR / "batch_manifest.json"
INIT_CSV = RUN_DIR / "init_142397.csv"
OUT_BEST_CSV = RUN_DIR / "im337_rs_v31_best.csv"
OUT_COLD_CSV = RUN_DIR / "im337_rs_v31_cold_all.csv"
OUT_SUMMARY_JSON = RUN_DIR / "im337_rs_v31_merge_summary.json"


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


def bit_width_band(max_bits: int) -> str:
    if max_bits <= 25:
        return "<=25b"
    if max_bits <= 35:
        return "26-35b"
    if max_bits <= 45:
        return "36-45b"
    return "46-55b"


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
            stage_maps[st_name].update(load_csv_map(s_dir / fname))

        cb_p = s_dir / "shard_cold_bench.json"
        if cb_p.is_file():
            for rec in json.loads(cb_p.read_text(encoding="utf-8")).get("puzzles", []):
                cold_bench_by_id[rec["id"]] = rec
        bb_p = s_dir / "shard_bm_bench.json"
        if bb_p.is_file():
            for rec in json.loads(bb_p.read_text(encoding="utf-8")).get("puzzles", []):
                bm_bench_by_id[rec["id"]] = rec

        stats_p = s_dir / "shard_stats.json"
        tel_p = s_dir / "gpu_telemetry.json"
        st_obj = json.loads(stats_p.read_text(encoding="utf-8")) if stats_p.is_file() else {}
        tel_obj = json.loads(tel_p.read_text(encoding="utf-8")) if tel_p.is_file() else {}

        sub_tw_summaries = {}
        for sk in (0, 1):
            for pass_name in ("tw_a", "tw_b"):
                sp = s_dir / f"sub{sk}_{pass_name}_summary.json"
                if sp.is_file():
                    sub_tw_summaries[f"sub{sk}_{pass_name}"] = json.loads(sp.read_text(encoding="utf-8"))

        shard_telemetry.append({
            "shard_index": si,
            "puzzle_count": len(w["puzzle_ids"]),
            "status": st_obj.get("status"),
            "all_rcs": st_obj.get("all_rcs"),
            "unit_test": st_obj.get("unit_test"),
            "gpu_wall_sec": st_obj.get("gpu_wall_sec"),
            "tw_a_total_sec": st_obj.get("tw_a_total_sec"),
            "tw_b_total_sec": st_obj.get("tw_b_total_sec"),
            "total_elapsed_sec": st_obj.get("total_elapsed_sec"),
            "gpu_telemetry_summary": tel_obj.get("summary") or st_obj.get("gpu_telemetry_summary"),
            "sub_tw_summaries": sub_tw_summaries,
        })

    all_ids = sorted(set(all_ids))
    assert len(all_ids) == 337, f"Expected 337 unique puzzle IDs, got {len(all_ids)}"

    best_rows: list[tuple[str, str]] = []
    cold_rows: list[tuple[str, str]] = []

    invalid_counts = Counter()
    winner_stage_counts = Counter()
    strict_win_stage_counts = Counter()

    cum_stages = ["init", "cold", "bm", "tw_a", "tw_b"]
    cum_ops = {s: 0 for s in cum_stages}
    cum_pk48 = {s: 0 for s in cum_stages}
    cum_wins_vs_init = {s: 0 for s in cum_stages}
    standalone_wins = Counter()
    standalone_delta_sum = Counter()
    raw_stage_ops = Counter()
    raw_stage_present = Counter()

    twa_beats_twb = 0
    twb_beats_twa = 0
    twa_eq_twb = 0
    twb_inc_ops = 0
    twb_inc_puzzles = 0
    twa_inc_ops = 0
    twa_inc_puzzles = 0

    def mk_grp():
        return {
            "puzzles": 0,
            "targets": 0,
            "target_bits": 0,
            "before_ops": 0,
            "after_ops": 0,
            "improved": 0,
            "before_pk48": 0,
            "after_pk48": 0,
        }

    by_family = defaultdict(mk_grp)
    by_bit_band = defaultdict(mk_grp)
    by_bits = defaultdict(mk_grp)
    by_ceiling_band = defaultdict(mk_grp)
    by_family_bit_band = defaultdict(mk_grp)
    per_puzzle_records = []

    total_target_bits = 0
    total_targets = 0

    for pid in all_ids:
        puz = puzzles[pid]
        info = meta[pid]
        fam = str(info["predicted_family"])
        max_bits = max(int(t).bit_length() for t in puz.targets)
        t_bits = sum(int(t).bit_length() for t in puz.targets)
        bband = bit_width_band(max_bits)
        bkt = f"{max_bits:02d}b"
        cband = str(info["ceiling_band"])
        n_t = len(puz.targets)
        total_targets += n_t
        total_target_bits += t_bits

        ev = {}
        ev["init"] = eval_cand(puz, init_map.get(pid))
        if not ev["init"][0]:
            raise RuntimeError(f"Init baseline invalid for {pid}!")

        for st in ("cold", "bm", "tw_a", "tw_b"):
            ev[st] = eval_cand(puz, stage_maps[st].get(pid))
            if stage_maps[st].get(pid) is not None and not ev[st][0]:
                invalid_counts[st] += 1
            if ev[st][0]:
                raw_stage_ops[st] += ev[st][1]
                raw_stage_present[st] += 1

        if ev["cold"][0]:
            cold_rows.append((pid, ev["cold"][3]))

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
            twb_inc_ops += (cur_best_key[0] - after_twa_key[0])
            twb_inc_puzzles += 1

        without_twa = min(
            [(ev[s][1], ev[s][2]) for s in ("init", "cold", "bm", "tw_b") if ev[s][0]]
        )
        if cur_best_key[0] < without_twa[0]:
            twa_inc_ops += (cur_best_key[0] - without_twa[0])
            twa_inc_puzzles += 1

        best_rows.append((pid, cur_best_prog))
        winner_stage_counts[cur_best_stage] += 1
        delta = cur_best_key[0] - ev["init"][1]
        if delta < 0:
            strict_win_stage_counts[cur_best_stage] += 1

        for grp_dict, gkey in (
            (by_family, fam),
            (by_bit_band, bband),
            (by_bits, bkt),
            (by_ceiling_band, cband),
            (by_family_bit_band, f"{fam}|{bband}"),
        ):
            g = grp_dict[gkey]
            g["puzzles"] += 1
            g["targets"] += n_t
            g["target_bits"] += t_bits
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
            "bit_band": bband,
            "ceiling_band": cband,
            "n_targets": n_t,
            "target_bits": t_bits,
            "init_ops": ev["init"][1],
            "cold_ops": ev["cold"][1] if ev["cold"][0] else None,
            "bm_ops": ev["bm"][1] if ev["bm"][0] else None,
            "tw_a_ops": ev["tw_a"][1] if ev["tw_a"][0] else None,
            "tw_b_ops": ev["tw_b"][1] if ev["tw_b"][0] else None,
            "best_ops": cur_best_key[0],
            "delta_ops": delta,
            "before_bits_per_op": round(t_bits / ev["init"][1], 4),
            "after_bits_per_op": round(t_bits / cur_best_key[0], 4),
            "init_peak_regs": ev["init"][2],
            "best_peak_regs": cur_best_key[1],
            "winner_stage": cur_best_stage,
            "cold_rollouts": cb_rec.get("rollouts_completed"),
            "cold_fallbacks": cb_rec.get("best_fallback_targets"),
            "cold_avg_step_ms": cb_rec.get("avg_step_ms"),
            "cold_peak_regs": cb_rec.get("peak_live_regs"),
        })

    # Write outputs atomically
    for path, rows in ((OUT_BEST_CSV, best_rows), (OUT_COLD_CSV, cold_rows)):
        tmp = path.with_suffix(".csv.tmp")
        with tmp.open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(["id", "program"])
            w.writerows(rows)
        tmp.replace(path)

    def finalize_grp(d):
        out = {}
        for k, v in sorted(d.items()):
            t = max(1, v["targets"])
            b_ops = max(1, v["before_ops"])
            a_ops = max(1, v["after_ops"])
            out[k] = {
                **v,
                "delta_ops": v["after_ops"] - v["before_ops"],
                "mean_delta_per_puzzle": round((v["after_ops"] - v["before_ops"]) / max(1, v["puzzles"]), 3),
                "win_rate_pct": round(100.0 * v["improved"] / max(1, v["puzzles"]), 1),
                "pk48_delta": v["after_pk48"] - v["before_pk48"],
                "before_ops_per_t": round(v["before_ops"] / t, 4),
                "after_ops_per_t": round(v["after_ops"] / t, 4),
                "before_bits_per_op": round(v["target_bits"] / b_ops, 4),
                "after_bits_per_op": round(v["target_bits"] / a_ops, 4),
                "bits_per_op_delta": round(v["target_bits"] / a_ops - v["target_bits"] / b_ops, 4),
            }
        return out

    top25_wins = sorted(per_puzzle_records, key=lambda x: (x["delta_ops"], -x["max_bits"], x["id"]))[:25]

    # Aggregate rolling_synth v3.1 oracle stats across all 337 puzzles
    total_rollouts = 0
    total_gpu_steps = 0
    total_fallbacks = 0
    puzzles_with_fallback = 0
    total_fp_rejected = 0
    step_ms_vals = []
    peak_d1_vals = []
    peak_d2_vals = []
    cold_pk_vals = []
    for rec in cold_bench_by_id.values():
        total_rollouts += int(rec.get("rollouts_completed") or 0)
        total_gpu_steps += int(rec.get("total_gpu_steps") or 0)
        fb = int(rec.get("best_fallback_targets") or 0)
        total_fallbacks += fb
        if fb > 0:
            puzzles_with_fallback += 1
        total_fp_rejected += int(rec.get("total_fp_rejected") or 0)
        if rec.get("avg_step_ms") is not None:
            step_ms_vals.append(float(rec["avg_step_ms"]))
        if rec.get("peak_n_d1") is not None:
            peak_d1_vals.append(int(rec["peak_n_d1"]))
        if rec.get("peak_n_d2") is not None:
            peak_d2_vals.append(int(rec["peak_n_d2"]))
        if rec.get("peak_live_regs") is not None:
            cold_pk_vals.append(int(rec["peak_live_regs"]))

    try:
        quota_after = get_quota_summary()
    except Exception as exc:
        quota_after = {"error": str(exc)}

    init_full_1000_ops = sum(len(json.loads(p)) for p in init_map.values())
    summary = {
        "puzzles": len(all_ids),
        "cold_valid_count": len(cold_rows),
        "total_targets": total_targets,
        "total_target_bits": total_target_bits,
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
        "init_bits_per_op": round(total_target_bits / cum_ops["init"], 4),
        "best_bits_per_op": round(total_target_bits / cum_ops["tw_b"], 4),
        "bits_per_op_delta": round(total_target_bits / cum_ops["tw_b"] - total_target_bits / cum_ops["init"], 4),
        "projected_full_1000_ops": init_full_1000_ops + (cum_ops["tw_b"] - cum_ops["init"]),
        "invalid_candidates_rejected": dict(invalid_counts),
        "stage_raw_totals": {
            s: {"present": raw_stage_present[s], "raw_ops": raw_stage_ops[s]}
            for s in ("cold", "bm", "tw_a", "tw_b")
        },
        "stage_ladder_cumulative": {
            s: {
                "ops": cum_ops[s],
                "cum_delta_vs_init": cum_ops[s] - cum_ops["init"],
                "step_delta": 0 if i == 0 else cum_ops[s] - cum_ops[cum_stages[i - 1]],
                "bits_per_op": round(total_target_bits / cum_ops[s], 4),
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
            "tw_b_incremental_over_all_earlier_ops": twb_inc_ops,
            "tw_b_incremental_over_all_earlier_puzzles": twb_inc_puzzles,
            "tw_a_incremental_over_init_cold_bm_twb_ops": twa_inc_ops,
            "tw_a_incremental_over_init_cold_bm_twb_puzzles": twa_inc_puzzles,
        },
        "rolling_synth_v31_oracle_totals": {
            "puzzles_in_bench": len(cold_bench_by_id),
            "total_rollouts": total_rollouts,
            "mean_rollouts_per_puzzle": round(total_rollouts / max(1, len(cold_bench_by_id)), 2),
            "total_gpu_steps": total_gpu_steps,
            "total_fallback_targets": total_fallbacks,
            "puzzles_with_fallback": puzzles_with_fallback,
            "total_fp_rejected": total_fp_rejected,
            "mean_step_ms": round(sum(step_ms_vals) / max(1, len(step_ms_vals)), 2) if step_ms_vals else None,
            "max_peak_n_d1": max(peak_d1_vals) if peak_d1_vals else None,
            "max_peak_n_d2": max(peak_d2_vals) if peak_d2_vals else None,
            "max_cold_peak_live_regs": max(cold_pk_vals) if cold_pk_vals else None,
        },
        "winner_stage_counts_all": dict(winner_stage_counts),
        "winner_stage_counts_strict_wins": dict(strict_win_stage_counts),
        "by_family": finalize_grp(by_family),
        "by_bit_band": finalize_grp(by_bit_band),
        "by_bits": finalize_grp(by_bits),
        "by_ceiling_band": finalize_grp(by_ceiling_band),
        "by_family_and_bit_band": finalize_grp(by_family_bit_band),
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
        f"[FINALIZE] 337/337 verified! init={summary['init_total_ops']} -> best={summary['best_total_ops']} "
        f"(delta={summary['delta_ops']}, mean={summary['mean_delta_per_puzzle']}/p, "
        f"wins={summary['improved_puzzles']}/337 = {summary['win_rate_pct']}%) "
        f"b/op: {summary['init_bits_per_op']} -> {summary['best_bits_per_op']} ({summary['bits_per_op_delta']:+.4f}) "
        f"pk48: {summary['pk48_init']} -> {summary['pk48_final']} "
        f"cold_saved={len(cold_rows)}/337 fallbacks={total_fallbacks}",
        flush=True,
    )
    for s in cum_stages:
        r = summary["stage_ladder_cumulative"][s]
        print(
            f"  stage {s:4s}: ops={r['ops']} (cum={r['cum_delta_vs_init']:+d}, step={r['step_delta']:+d}) "
            f"b/op={r['bits_per_op']} pk48={r['pk48']} wins={r['wins_vs_init']}",
            flush=True,
        )
    for fam, g in summary["by_family"].items():
        print(
            f"  family {fam:11s}: n={g['puzzles']} {g['before_ops']} -> {g['after_ops']} "
            f"(delta={g['delta_ops']:+d}, mean={g['mean_delta_per_puzzle']}/p, wins={g['improved']}/{g['puzzles']}, "
            f"b/op {g['before_bits_per_op']}->{g['after_bits_per_op']})",
            flush=True,
        )
    for bb in ("<=25b", "26-35b", "36-45b", "46-55b"):
        if bb in summary["by_bit_band"]:
            g = summary["by_bit_band"][bb]
            print(
                f"  band   {bb:11s}: n={g['puzzles']} {g['before_ops']} -> {g['after_ops']} "
                f"(delta={g['delta_ops']:+d}, mean={g['mean_delta_per_puzzle']}/p, wins={g['improved']}/{g['puzzles']}, "
                f"b/op {g['before_bits_per_op']}->{g['after_bits_per_op']})",
                flush=True,
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
