#!/usr/bin/env python3
"""Merge TASK-107 2-shard Kaggle CPU outputs, compute full per-family & per-mode
diagnostics vs 139,079 Wave-21 warm head (and vs TASK-97), emit merged CSVs for
strict local verification via src.eval_bench, and optionally log to W&B EXP-101."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

WORKSPACE_ROOT = Path("/home/cataluna84/Documents/Workspace/santa_2026_kaggle")
sys.path.insert(0, str(WORKSPACE_ROOT))

from src.verifier import load_puzzles, verify_program

csv.field_size_limit(16 * 1024 * 1024)

RUN_DIR = WORKSPACE_ROOT / "runs/kaggle_joint_beam_proto12"
WARM_CSV = WORKSPACE_ROOT / "submissions/cleanroom_wave8_current.csv"
D3_SUMMARY = WORKSPACE_ROOT / "runs/kaggle_d3_rolling_proto12/analysis_summary.json"

ORDERED_IDS = [
    # independent (4)
    "scored_0139", "scored_0001", "scored_0002", "scored_0331",
    # mixed (4)
    "scored_0531", "scored_0012", "scored_0692", "scored_0815",
    # shared (4)
    "scored_0383", "scored_0006", "scored_0162", "scored_0361",
]

FAMILY_MAP = {
    "scored_0139": "independent", "scored_0001": "independent",
    "scored_0002": "independent", "scored_0331": "independent",
    "scored_0531": "mixed",       "scored_0012": "mixed",
    "scored_0692": "mixed",       "scored_0815": "mixed",
    "scored_0383": "shared",      "scored_0006": "shared",
    "scored_0162": "shared",      "scored_0361": "shared",
}

BAND_MAP = {
    "scored_0139": "40-45b", "scored_0001": "46-55b",
    "scored_0002": "56-60b", "scored_0331": "56-60b",
    "scored_0531": "46-55b", "scored_0012": "46-55b",
    "scored_0692": "56-60b", "scored_0815": "56-60b",
    "scored_0383": "46-55b", "scored_0006": "46-55b",
    "scored_0162": "56-60b", "scored_0361": "56-60b",
}


def load_csv_map(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    if not path.is_file():
        return out
    with path.open("r", encoding="utf-8", newline="") as f:
        r = csv.DictReader(f)
        for row in r:
            out[row["id"].strip()] = row["program"].strip()
    return out


def write_csv(path: Path, ids: list[str], mp: dict[str, str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["id", "program"])
        for pid in ids:
            w.writerow([pid, mp[pid]])


def compute_dag_metrics(n_starts: int, prog_json: str) -> dict:
    prog = json.loads(prog_json)
    n_ops = len(prog)
    if n_ops == 0:
        return {"max_depth": 0, "avg_depth": 0.0, "shared_computed_nodes": 0, "shared_computed_pct": 0.0}
    reg_node = {idx: idx for idx in range(n_starts)}
    depth = {idx: 0 for idx in range(n_starts)}
    consumers = defaultdict(set)
    node_cnt = n_starts
    for _, i, j, d in prog:
        ni, nj = reg_node[i], reg_node[j]
        cur = node_cnt
        node_cnt += 1
        depth[cur] = max(depth[ni], depth[nj]) + 1
        consumers[ni].add(cur)
        consumers[nj].add(cur)
        reg_node[d] = cur
    max_d = max(depth.values())
    avg_d = sum(depth[nid] for nid in range(n_starts, node_cnt)) / n_ops
    shared_c = sum(1 for nid in range(n_starts, node_cnt) if len(consumers[nid]) >= 2)
    return {
        "max_depth": max_d,
        "avg_depth": round(avg_d, 2),
        "shared_computed_nodes": shared_c,
        "shared_computed_pct": round(100.0 * shared_c / n_ops, 2),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--log-wandb", action="store_true")
    args = ap.parse_args()

    puzzles = load_puzzles(WORKSPACE_ROOT / "data/puzzles.csv")
    warm_map = load_csv_map(WARM_CSV)

    d3_by_id = {}
    if D3_SUMMARY.is_file():
        d3_raw = json.loads(D3_SUMMARY.read_text(encoding="utf-8"))
        for r in d3_raw.get("per_puzzle", []):
            d3_by_id[r["id"]] = r

    cold_map: dict[str, str] = {}
    tw9_map: dict[str, str] = {}
    stats_by_id: dict[str, dict] = {}
    shard_summaries: list[dict] = []

    for s in (0, 1):
        sdir = RUN_DIR / f"shard_{s}"
        cold_map.update(load_csv_map(sdir / f"cold_s{s}.csv"))
        tw9_map.update(load_csv_map(sdir / f"tw9_s{s}.csv"))
        sp = sdir / f"cold_s{s}_stats.json"
        if sp.is_file():
            data = json.loads(sp.read_text(encoding="utf-8"))
            for r in data.get("results", []):
                stats_by_id[r["puzzle_id"]] = r
        ss = sdir / f"proto12_s{s}_summary.json"
        if ss.is_file():
            shard_summaries.append(json.loads(ss.read_text(encoding="utf-8")))

    missing_cold = [pid for pid in ORDERED_IDS if pid not in cold_map]
    missing_tw9 = [pid for pid in ORDERED_IDS if pid not in tw9_map]
    if missing_cold or missing_tw9:
        print(f"MISSING: cold={missing_cold} tw9={missing_tw9}", file=sys.stderr)
        return 1

    cold_out = RUN_DIR / "joint_beam_proto12_cold.csv"
    tw9_out = RUN_DIR / "joint_beam_proto12_tw9.csv"
    write_csv(cold_out, ORDERED_IDS, cold_map)
    write_csv(tw9_out, ORDERED_IDS, tw9_map)

    per_puzzle = []
    fam_agg = defaultdict(lambda: {
        "n": 0, "targets": 0, "bits_sum": 0,
        "warm_ops": 0, "cold_ops": 0, "tw9_ops": 0,
        "add_mul_ops": 0, "deep_hub_ops": 0,
        "beam_solved": 0, "fallback": 0,
        "cold_depths": [], "cold_shared_pcts": [],
        "warm_depths": [], "warm_shared_pcts": [],
        "tw9_depths": [], "tw9_shared_pcts": [],
        "ms_per_step": [],
    })

    for pid in ORDERED_IDS:
        pz = puzzles[pid]
        fam = FAMILY_MAP[pid]
        band = BAND_MAP[pid]
        vr_warm = verify_program(pz, warm_map[pid], program_json=warm_map[pid])
        vr_cold = verify_program(pz, cold_map[pid], program_json=cold_map[pid])
        vr_tw9 = verify_program(pz, tw9_map[pid], program_json=tw9_map[pid])
        assert vr_warm.valid and vr_cold.valid and vr_tw9.valid, (pid, vr_cold.error, vr_tw9.error)

        dag_warm = compute_dag_metrics(len(pz.starting_values), warm_map[pid])
        dag_cold = compute_dag_metrics(len(pz.starting_values), cold_map[pid])
        dag_tw9 = compute_dag_metrics(len(pz.starting_values), tw9_map[pid])

        st = stats_by_id.get(pid, {})
        best_st = st.get("best", {})
        modes = st.get("modes", {})
        am_st = modes.get("add_mul_joint", {})
        dh_st = modes.get("deep_hub_bonus", {})

        n_t = len(pz.targets)
        bits_sum = sum(t.bit_length() for t in pz.targets)
        d3_rec = d3_by_id.get(pid)

        rec = {
            "id": pid,
            "family": fam,
            "band": band,
            "n_starts": len(pz.starting_values),
            "n_targets": n_t,
            "max_bits": max(pz.targets).bit_length(),
            "ratio": round(max(pz.targets) / pz.value_limit, 3),
            "warm_ops": vr_warm.length,
            "warm_opt": round(vr_warm.length / n_t, 3),
            "warm_max_depth": dag_warm["max_depth"],
            "warm_shared_pct": dag_warm["shared_computed_pct"],
            "cold_ops": vr_cold.length,
            "cold_opt": round(vr_cold.length / n_t, 3),
            "cold_bpo": round(bits_sum / vr_cold.length, 3),
            "cold_pk": vr_cold.peak_live_regs,
            "cold_max_depth": dag_cold["max_depth"],
            "cold_avg_depth": dag_cold["avg_depth"],
            "cold_shared_pct": dag_cold["shared_computed_pct"],
            "cold_vs_warm": vr_cold.length - vr_warm.length,
            "winning_mode": st.get("winning_mode", ""),
            "add_mul_ops": am_st.get("final_ops", 0),
            "add_mul_beam_solved": am_st.get("beam_solved_targets", 0),
            "add_mul_depth": am_st.get("max_dag_depth", 0),
            "add_mul_shared_pct": am_st.get("shared_computed_pct", 0.0),
            "deep_hub_ops": dh_st.get("final_ops", 0),
            "deep_hub_beam_solved": dh_st.get("beam_solved_targets", 0),
            "deep_hub_depth": dh_st.get("max_dag_depth", 0),
            "deep_hub_shared_pct": dh_st.get("shared_computed_pct", 0.0),
            "beam_solved_targets": best_st.get("beam_solved_targets", 0),
            "fallback_targets": best_st.get("fallback_targets", 0),
            "d1_harvests": best_st.get("d1_harvests", 0),
            "d2_harvests": best_st.get("d2_harvests", 0),
            "dce_removed": best_st.get("dce_removed", 0),
            "winning_beam_width": best_st.get("winning_beam_width", 0),
            "runs_completed": best_st.get("runs_completed", 0),
            "avg_ms_per_step": best_st.get("avg_ms_per_step", 0.0),
            "first_run_ops": best_st.get("first_run_ops", 0),
            "tw9_ops": vr_tw9.length,
            "tw9_opt": round(vr_tw9.length / n_t, 3),
            "tw9_pk": vr_tw9.peak_live_regs,
            "tw9_max_depth": dag_tw9["max_depth"],
            "tw9_shared_pct": dag_tw9["shared_computed_pct"],
            "tw9_vs_cold": vr_tw9.length - vr_cold.length,
            "tw9_vs_warm": vr_tw9.length - vr_warm.length,
            "task97_cold_ops": d3_rec["cold_ops"] if d3_rec else None,
            "task97_tw9_ops": d3_rec["tw9_ops"] if d3_rec else None,
        }
        per_puzzle.append(rec)

        fa = fam_agg[fam]
        fa["n"] += 1
        fa["targets"] += n_t
        fa["bits_sum"] += bits_sum
        fa["warm_ops"] += vr_warm.length
        fa["cold_ops"] += vr_cold.length
        fa["tw9_ops"] += vr_tw9.length
        fa["add_mul_ops"] += am_st.get("final_ops", 0)
        fa["deep_hub_ops"] += dh_st.get("final_ops", 0)
        fa["beam_solved"] += best_st.get("beam_solved_targets", 0)
        fa["fallback"] += best_st.get("fallback_targets", 0)
        fa["cold_depths"].append(dag_cold["max_depth"])
        fa["cold_shared_pcts"].append(dag_cold["shared_computed_pct"])
        fa["warm_depths"].append(dag_warm["max_depth"])
        fa["warm_shared_pcts"].append(dag_warm["shared_computed_pct"])
        fa["tw9_depths"].append(dag_tw9["max_depth"])
        fa["tw9_shared_pcts"].append(dag_tw9["shared_computed_pct"])
        if best_st.get("avg_ms_per_step", 0.0) > 0:
            fa["ms_per_step"].append(best_st["avg_ms_per_step"])

    tot_targets = sum(r["n_targets"] for r in per_puzzle)
    tot_bits = sum(sum(t.bit_length() for t in puzzles[r["id"]].targets) for r in per_puzzle)
    tot_warm = sum(r["warm_ops"] for r in per_puzzle)
    tot_cold = sum(r["cold_ops"] for r in per_puzzle)
    tot_tw9 = sum(r["tw9_ops"] for r in per_puzzle)

    summary = {
        "shard_summaries": shard_summaries,
        "per_puzzle": per_puzzle,
        "by_family": {},
        "overall": {
            "n_puzzles": len(per_puzzle),
            "total_targets": tot_targets,
            "warm_ops": tot_warm,
            "warm_opt": round(tot_warm / tot_targets, 3),
            "cold_ops": tot_cold,
            "cold_opt": round(tot_cold / tot_targets, 3),
            "cold_bpo": round(tot_bits / tot_cold, 3),
            "add_mul_total_ops": sum(r["add_mul_ops"] for r in per_puzzle),
            "deep_hub_total_ops": sum(r["deep_hub_ops"] for r in per_puzzle),
            "tw9_ops": tot_tw9,
            "tw9_opt": round(tot_tw9 / tot_targets, 3),
            "cold_vs_warm": tot_cold - tot_warm,
            "tw9_vs_warm": tot_tw9 - tot_warm,
            "cold_beats_warm_count": sum(1 for r in per_puzzle if r["cold_ops"] < r["warm_ops"]),
            "tw9_beats_warm_count": sum(1 for r in per_puzzle if r["tw9_ops"] < r["warm_ops"]),
            "tw9_ties_warm_count": sum(1 for r in per_puzzle if r["tw9_ops"] == r["warm_ops"]),
            "beam_solved_total": sum(r["beam_solved_targets"] for r in per_puzzle),
            "fallback_total": sum(r["fallback_targets"] for r in per_puzzle),
            "avg_cold_max_depth": round(sum(r["cold_max_depth"] for r in per_puzzle) / len(per_puzzle), 2),
            "avg_cold_shared_pct": round(sum(r["cold_shared_pct"] for r in per_puzzle) / len(per_puzzle), 2),
            "avg_warm_max_depth": round(sum(r["warm_max_depth"] for r in per_puzzle) / len(per_puzzle), 2),
            "avg_warm_shared_pct": round(sum(r["warm_shared_pct"] for r in per_puzzle) / len(per_puzzle), 2),
            "avg_ms_per_step": round(
                sum(r["avg_ms_per_step"] for r in per_puzzle) / max(1, len(per_puzzle)), 3
            ),
        },
    }

    for fam in ("independent", "mixed", "shared"):
        fa = fam_agg[fam]
        summary["by_family"][fam] = {
            "n": fa["n"],
            "targets": fa["targets"],
            "warm_ops": fa["warm_ops"],
            "warm_opt": round(fa["warm_ops"] / fa["targets"], 3),
            "cold_ops": fa["cold_ops"],
            "cold_opt": round(fa["cold_ops"] / fa["targets"], 3),
            "cold_bpo": round(fa["bits_sum"] / fa["cold_ops"], 3),
            "add_mul_ops": fa["add_mul_ops"],
            "deep_hub_ops": fa["deep_hub_ops"],
            "tw9_ops": fa["tw9_ops"],
            "tw9_opt": round(fa["tw9_ops"] / fa["targets"], 3),
            "cold_vs_warm": fa["cold_ops"] - fa["warm_ops"],
            "tw9_vs_warm": fa["tw9_ops"] - fa["warm_ops"],
            "beam_solved": fa["beam_solved"],
            "fallback": fa["fallback"],
            "avg_cold_max_depth": round(sum(fa["cold_depths"]) / fa["n"], 2),
            "avg_cold_shared_pct": round(sum(fa["cold_shared_pcts"]) / fa["n"], 2),
            "avg_warm_max_depth": round(sum(fa["warm_depths"]) / fa["n"], 2),
            "avg_warm_shared_pct": round(sum(fa["warm_shared_pcts"]) / fa["n"], 2),
            "avg_tw9_max_depth": round(sum(fa["tw9_depths"]) / fa["n"], 2),
            "avg_tw9_shared_pct": round(sum(fa["tw9_shared_pcts"]) / fa["n"], 2),
            "avg_ms_per_step": round(sum(fa["ms_per_step"]) / max(1, len(fa["ms_per_step"])), 3),
        }

    out_summary = RUN_DIR / "analysis_summary.json"
    out_summary.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print(json.dumps(summary["overall"], indent=2))
    for fam in ("independent", "mixed", "shared"):
        f = summary["by_family"][fam]
        print(
            f"FAM {fam:11s}: warm={f['warm_ops']:4d} ({f['warm_opt']:.3f}/t) | "
            f"cold={f['cold_ops']:4d} ({f['cold_opt']:.3f}/t, {f['cold_vs_warm']:+d}, {f['cold_bpo']:.2f} b/op, "
            f"depth={f['avg_cold_max_depth']}, shared={f['avg_cold_shared_pct']}%, beam={f['beam_solved']}/{f['targets']}) | "
            f"am={f['add_mul_ops']} dh={f['deep_hub_ops']} | "
            f"tw9={f['tw9_ops']:4d} ({f['tw9_opt']:.3f}/t, {f['tw9_vs_warm']:+d})"
        )
    print("\nPER-PUZZLE:")
    for r in per_puzzle:
        d3s = f" | T97 cold={r['task97_cold_ops']} tw9={r['task97_tw9_ops']}" if r["task97_cold_ops"] is not None else ""
        print(
            f"  {r['id']} ({r['family'][:3]} {r['max_bits']}b): warm={r['warm_ops']:3d}({r['warm_opt']:.2f}) "
            f"cold={r['cold_ops']:4d}({r['cold_opt']:.2f}, {r['cold_vs_warm']:+4d}, d={r['cold_max_depth']:2d}, sh={r['cold_shared_pct']:4.1f}%, "
            f"am={r['add_mul_ops']}/dh={r['deep_hub_ops']}, bm={r['beam_solved_targets']}/{r['n_targets']}) "
            f"tw9={r['tw9_ops']:3d}({r['tw9_opt']:.2f}, {r['tw9_vs_warm']:+4d}){d3s}"
        )

    if args.log_wandb:
        from src.wandb_logger import load_wandb_env
        info = load_wandb_env()
        import os, wandb
        os.environ.setdefault("WANDB_SILENT", "true")
        run = wandb.init(
            project=info["project"],
            entity=info["entity"],
            name="EXP-101_joint_beam_proto12",
            job_type="breakthrough-rd",
            group="wave21-breakthrough-rd",
            tags=["TASK-107", "joint-beam-synth", "cold-synth", "proto12", "cpu-only"],
            config={
                "task": "TASK-107",
                "experiment": "EXP-101_joint_beam_proto12",
                "puzzles": ORDERED_IDS,
                "active_cap": 44,
                "beam_width_base": 32,
                "modes": ["add_mul_joint", "deep_hub_bonus"],
                "gpu_hours_used": 0.0,
            },
            reinit="finish_previous",
        )
        ov = summary["overall"]
        metrics = {f"overall/{k}": v for k, v in ov.items() if isinstance(v, (int, float))}
        for fam, fd in summary["by_family"].items():
            for k, v in fd.items():
                if isinstance(v, (int, float)):
                    metrics[f"family/{fam}/{k}"] = v
        run.log(metrics)
        for k, v in metrics.items():
            run.summary[k] = v
        tbl = wandb.Table(
            columns=[
                "id", "family", "max_bits", "warm_ops", "cold_ops", "cold_opt", "cold_bpo",
                "cold_max_depth", "cold_shared_pct", "add_mul_ops", "deep_hub_ops",
                "beam_solved", "fallback", "tw9_ops", "tw9_vs_warm",
            ],
            data=[
                [
                    r["id"], r["family"], r["max_bits"], r["warm_ops"], r["cold_ops"], r["cold_opt"],
                    r["cold_bpo"], r["cold_max_depth"], r["cold_shared_pct"], r["add_mul_ops"],
                    r["deep_hub_ops"], r["beam_solved_targets"], r["fallback_targets"],
                    r["tw9_ops"], r["tw9_vs_warm"],
                ]
                for r in per_puzzle
            ],
        )
        run.log({"proto12_per_puzzle": tbl})
        url = str(getattr(run, "url", ""))
        run.finish()
        print(f"WANDB_URL={url}")
        (RUN_DIR / "wandb_url.txt").write_text(url + "\n", encoding="utf-8")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
