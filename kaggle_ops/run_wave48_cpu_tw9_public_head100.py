"""wave48 cpu tw9 public head100: prepare private worker files or verify existing outputs."""
from __future__ import annotations

import argparse
import csv
import glob
import hashlib
import json
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORKSPACE_ROOT))

from kaggle_ops.common import (
    COMPETITION_SLUG, DEFAULT_GENERATED_DIR, enforce_private_kernel_metadata,
    slugify_title_from_slug,
)
from kaggle_ops.cpu_archive import OWNER, dataset, worker
from kaggle_ops.cpu_archive import stage_bundle as build_staged_dataset
from kaggle_ops.worker_template import render_worker_script
from src.verifier import load_puzzles, verify_program

csv.field_size_limit(16 * 1024 * 1024)

BATCH_ID = "wave48_cpu_tw9_public_head100"
DATASET_SLUG = dataset(BATCH_ID)
DATASET_TITLE = "Santa 2026 Wave48 CPU TW9 Public Head100"
SOLVER_NAME = "triwalk_v9"

WORKER_SLUGS: Tuple[str, ...] = (
    worker(1),
    worker(2),
    worker(3),
    worker(4),
)
NUM_SHARDS = len(WORKER_SLUGS)

TARGET_COHORT_SIZE = 100
N_SLACK_TARGET = 42
N_CONTROL_TARGET = 58
CONTROL_STRATA: Tuple[str, ...] = (
    "mix60",
    "ind60",
    "mix50",
    "ind50",
    "ind_36_45",
    "mix_36_45",
    "mult_36_45",
    "mult_46_54",
    "shared_46_54",
)

BASE_SEED = 48010090
SEC_PER_PUZZLE = 90
ISLANDS_PER_PUZZLE = 4
THREADS = 4
CHUNK_SIZE = 4

RUN_DIR = WORKSPACE_ROOT / "runs" / BATCH_ID
GEN_DIR = DEFAULT_GENERATED_DIR / BATCH_ID
HEAD_CSV_DEFAULT = WORKSPACE_ROOT / "submissions" / "head_current.csv"
PUZZLES_CSV = WORKSPACE_ROOT / "data" / "puzzles.csv"
KNOWN_SLACK_CSV = WORKSPACE_ROOT / "runs/wave47_public_frontier_merge/scan_out/known_slack.csv"
ATTRIBUTION_CSV = WORKSPACE_ROOT / "runs/wave47_public_frontier_merge/scan_out/attribution.csv"
ANATOMY_JSON = WORKSPACE_ROOT / "runs/wave42_tpu_probe_and_gap_audit/head_135783_anatomy.json"
WAVE22_STRUCT_INV_DIR = WORKSPACE_ROOT / "runs/wave22_struct_inv_final_harvest"
PRE_MERGE_SNAPSHOT = (
    WORKSPACE_ROOT / "store/backups/snapshot_20261226T043233_943020Z_pre_wave47_public_merge.json"
)
SNAPSHOT_DEC21 = WORKSPACE_ROOT / "store/backups/snapshot_20261221T110459_316998Z_manual.json"

# Our own earlier programs usable as arm-2 memetic parents (all clean-room ours).
DONOR_CSV_SOURCES: Tuple[Tuple[str, Path], ...] = (
    ("cr_w8_head", WORKSPACE_ROOT / "submissions/cleanroom_wave8_current.csv"),
    ("lns_init16", WORKSPACE_ROOT / "runs/wave37_regbeam_v6_lns_pilot16/init_head_16.csv"),
    ("lns_init100", WORKSPACE_ROOT / "runs/wave37_regbeam_v6_lns_harvest100/init_head_100.csv"),
    ("lns_init130", WORKSPACE_ROOT / "runs/wave38_regbeam_v6_1_lns_harvest130/init_head_130.csv"),
    ("lns_init134", WORKSPACE_ROOT / "runs/wave39_regbeam_v6_2_lns_harvest134/init_head_134.csv"),
    ("lns_init103", WORKSPACE_ROOT / "runs/wave40_regbeam_v6_2_lns_harvest103/init_head_103.csv"),
    ("lns_finale100", WORKSPACE_ROOT / "runs/wave41_regbeam_v6_3_lns_finale100/init_head_100.csv"),
    ("t172_init160", WORKSPACE_ROOT / "runs/wave39_cpu_tw9_hybrid160/new_head_160.csv"),
    ("t174_init160", WORKSPACE_ROOT / "runs/wave41_cpu_tw9_freshlns160/new_head_160.csv"),
    ("t177_init160", WORKSPACE_ROOT / "runs/wave42_cpu_tw9_postfinale160/new_head_160.csv"),
)


def load_csv_map(path: Path) -> Dict[str, str]:
    out: Dict[str, str] = {}
    if not path.is_file():
        return out
    with path.open("r", encoding="utf-8", newline="") as f:
        r = csv.reader(f)
        next(r, None)
        for row in r:
            if len(row) >= 2 and row[0].strip():
                out[row[0].strip()] = row[1].strip()
    return out


def write_csv_map(path: Path, ids: List[str], prog_map: Dict[str, str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "program"])
        for pid in ids:
            if pid in prog_map:
                w.writerow([pid, prog_map[pid]])


def bit_band(max_bits: int) -> str:
    if max_bits >= 55:
        return "55-64b"
    if max_bits >= 36:
        return "36-54b"
    return "25-35b"


def replay_intermediate_values(starts: List[int], targets: Set[int], prog_json: str, registers: int) -> Set[int]:
    regs = [0] * registers
    for idx, v in enumerate(starts):
        regs[idx] = v
    fixed = set(starts) | targets
    vals: Set[int] = set()
    for op, i, j, d in json.loads(prog_json):
        if op == 0 or op == "+":
            v = regs[i] + regs[j]
        elif op == 1 or op == "-":
            v = regs[i] - regs[j]
        elif op == 2 or op == "*":
            v = regs[i] * regs[j]
        elif op == 3 or op == "/":
            v = regs[i] // regs[j]
        else:
            raise ValueError(f"Unsupported op {op}")
        regs[d] = v
        if v not in fixed:
            vals.add(v)
    return vals


def jaccard_sim(a: Set[int], b: Set[int]) -> float:
    u = a | b
    if not u:
        return 1.0
    return len(a & b) / len(u)


def jaccard_dist(a: Set[int], b: Set[int]) -> float:
    return 1.0 - jaccard_sim(a, b)


def run_cli_verifier(csv_path: Path) -> Tuple[bool, Dict[str, Any]]:
    cp = subprocess.run(
        [
            sys.executable,
            "-m",
            "src.verifier",
            "--submission",
            str(csv_path),
            "--puzzles",
            str(PUZZLES_CSV),
            "--allow-partial",
            "--json",
        ],
        cwd=str(WORKSPACE_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    if cp.returncode != 0:
        print(f"[FAIL] src.verifier failed on {csv_path.name} (rc={cp.returncode}):\n{cp.stdout}\n{cp.stderr}")
        return False, {"returncode": cp.returncode, "stdout": cp.stdout, "stderr": cp.stderr}
    parsed = json.loads(cp.stdout)
    print(
        f"[VERIFIED] {csv_path.name}: valid={parsed.get('valid_count')}/{parsed.get('expected_count')} "
        f"total_score={parsed.get('total_score')} pk48={parsed.get('peak_live_at_cap_count')} errors={parsed.get('error_count')}",
        flush=True,
    )
    return True, parsed


def load_backup_programs(path: Path) -> Dict[str, str]:
    """Load {pid: canonical program JSON string} from a store backup JSON file."""
    data = json.loads(path.read_text(encoding="utf-8"))
    out: Dict[str, str] = {}
    programs = data.get("programs", {})
    for pid, obj in programs.items():
        prog = obj["program"] if isinstance(obj, dict) else obj
        if prog is None:
            continue
        pstr = prog if isinstance(prog, str) else json.dumps(prog, separators=(",", ":"))
        out[pid] = pstr
    return out


def select_two_diverse_donors(
    pz: Any,
    head_prog: str,
    head_len: int,
    head_vals: Set[int],
    cands: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Select 0..2 maximally diverse verified donors of our own via greedy max-Jaccard-distance.

    Donor 1: prefer compact orthogonal donors (ops <= head_len+20, j_head >= 0.45),
    tie-broken to the shortest; else max j_head with a mild compactness penalty.
    Donor 2: greedy max min-Jaccard vs {Head, D1} with the same mild penalty.
    """
    if not cands:
        return []

    chosen: List[Dict[str, Any]] = []
    selected_vals: List[Set[int]] = [head_vals]
    used: Set[int] = set()

    compact_orth = [c for c in cands if c["ops"] <= head_len + 20 and c["j_head"] >= 0.45]
    if compact_orth:
        best_j = max(c["j_head"] for c in compact_orth)
        near = [c for c in compact_orth if c["j_head"] >= best_j - 0.05]
        d1 = min(near, key=lambda c: (c["ops"], -c["j_head"], c["idx"]))
    else:
        d1 = max(cands, key=lambda c: (c["j_head"] - 0.004 * max(0, c["ops"] - head_len), c["j_head"], -c["ops"]))
    chosen.append(d1)
    selected_vals.append(d1["vals"])
    used.add(d1["idx"])

    rem = [c for c in cands if c["idx"] not in used]
    if rem:
        scored = [
            (min(jaccard_dist(c["vals"], sv) for sv in selected_vals), c["j_head"], c)
            for c in rem
        ]
        d2 = max(
            scored,
            key=lambda x: (x[0] - 0.004 * max(0, x[2]["ops"] - head_len), x[0], x[1], -x[2]["ops"]),
        )[2]
        chosen.append(d2)
        selected_vals.append(d2["vals"])

    return chosen


def stage_cohort_and_shards(head_csv: Path) -> Dict[str, Any]:
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    staged_inputs_dir = RUN_DIR / "staged_inputs"
    staged_inputs_dir.mkdir(parents=True, exist_ok=True)

    puzzles = load_puzzles(PUZZLES_CSV)
    head_map = load_csv_map(head_csv)
    if not head_map:
        raise RuntimeError(f"No programs found in head CSV {head_csv}")

    head_len: Dict[str, int] = {}
    for pid, prog in sorted(head_map.items()):
        head_len[pid] = len(json.loads(prog))

    # ------------------------------------------------------------------
    # Cohort group 1: the 42 known-slack puzzles
    # ------------------------------------------------------------------
    slack_rows: Dict[str, Dict[str, Any]] = {}
    with KNOWN_SLACK_CSV.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            pid = row["puzzle_id"].strip()
            if pid not in head_map:
                raise RuntimeError(f"known-slack puzzle {pid} not in head CSV")
            merged_len = int(row["merged_length"])
            if merged_len != head_len[pid]:
                raise RuntimeError(
                    f"known-slack merged_length mismatch on {pid}: csv={merged_len} head={head_len[pid]}"
                )
            slack_rows[pid] = {
                "merged_length": merged_len,
                "best_published_length": int(row["best_published_length"]),
                "slack": int(row["slack"]),
            }
    if len(slack_rows) != N_SLACK_TARGET:
        raise RuntimeError(f"Expected {N_SLACK_TARGET} known-slack puzzles, got {len(slack_rows)}")
    slack_ids = set(slack_rows.keys())
    total_known_slack = sum(r["slack"] for r in slack_rows.values())

    # ------------------------------------------------------------------
    # Strata + attribution
    # ------------------------------------------------------------------
    anatomy = json.loads(ANATOMY_JSON.read_text(encoding="utf-8"))
    strat_map: Dict[str, str] = {}
    fam_map: Dict[str, str] = {}
    for rec in anatomy["per_puzzle_summary"]:
        strat_map[rec["id"]] = rec["stratum"]
        fam_map[rec["id"]] = rec["family"]

    origin_map: Dict[str, str] = {}
    with ATTRIBUTION_CSV.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            origin_map[row["puzzle_id"].strip()] = row["origin"].strip()

    # ------------------------------------------------------------------
    # Cohort group 2: 58 control puzzles from the 9 larger strata
    # ------------------------------------------------------------------
    by_stratum_all: Dict[str, List[str]] = defaultdict(list)
    for pid in head_map:
        st = strat_map.get(pid, "unknown")
        if pid not in slack_ids and st in CONTROL_STRATA:
            by_stratum_all[st].append(pid)

    total_elig = sum(len(v) for v in by_stratum_all.values())
    if total_elig < N_CONTROL_TARGET:
        raise RuntimeError(f"Only {total_elig} eligible control puzzles; need {N_CONTROL_TARGET}")

    raw_alloc = {s: N_CONTROL_TARGET * len(v) / total_elig for s, v in by_stratum_all.items()}
    alloc = {s: int(raw_alloc[s]) for s in raw_alloc}
    remaining = N_CONTROL_TARGET - sum(alloc.values())
    by_frac = sorted(raw_alloc, key=lambda s: (raw_alloc[s] - alloc[s], s), reverse=True)
    for s in by_frac[:remaining]:
        alloc[s] += 1

    control_ids: Set[str] = set()
    alloc_detail: Dict[str, Dict[str, Any]] = {}
    for st in CONTROL_STRATA:
        k = alloc.get(st, 0)
        if k <= 0:
            continue
        elig_sorted = sorted(by_stratum_all[st], key=lambda p: (-head_len[p], p))
        n = len(elig_sorted)
        if k >= n:
            picks = elig_sorted
        elif k == 1:
            picks = [elig_sorted[n // 2]]
        else:
            idxs = sorted({round(i * (n - 1) / (k - 1)) for i in range(k)})
            picks = [elig_sorted[i] for i in idxs]
            for pid in elig_sorted:
                if len(picks) >= k:
                    break
                if pid not in picks:
                    picks.append(pid)
            picks = picks[:k]
        control_ids.update(picks)
        alloc_detail[st] = {"eligible": n, "picked": len(picks), "ids": picks}
    if len(control_ids) != N_CONTROL_TARGET:
        raise RuntimeError(f"Expected {N_CONTROL_TARGET} control puzzles, got {len(control_ids)}")

    cohort_entries: List[Tuple[str, str]] = (
        [(pid, "slack") for pid in sorted(slack_ids)] + [(pid, "control") for pid in sorted(control_ids)]
    )
    if len(cohort_entries) != TARGET_COHORT_SIZE:
        raise RuntimeError(f"Cohort size mismatch: {len(cohort_entries)}")
    cohort_ids = {pid for pid, _ in cohort_entries}

    print(
        f"[stage] Head CSV: {head_csv.name} ({len(head_map)} puzzles, "
        f"total_ops={sum(head_len.values())})",
        flush=True,
    )
    print(
        f"[stage] Cohort: 42 known-slack (known slack ops={total_known_slack}) "
        f"+ 58 controls; strata alloc={ {s: alloc.get(s, 0) for s in CONTROL_STRATA} }",
        flush=True,
    )

    # ------------------------------------------------------------------
    # Verify all 100 cohort head programs (read-only)
    # ------------------------------------------------------------------
    head_vr: Dict[str, Any] = {}
    head_vals_cache: Dict[str, Set[int]] = {}
    for pid, _g in cohort_entries:
        prog = head_map[pid]
        vr = verify_program(puzzles[pid], prog, program_json=prog, compute_diagnostics=True)
        if not vr.valid:
            raise RuntimeError(f"Invalid current head for {pid}: {vr.error}")
        head_vr[pid] = vr
        head_vals_cache[pid] = replay_intermediate_values(
            puzzles[pid].starting_values, set(puzzles[pid].targets), prog, puzzles[pid].registers
        )

    # ------------------------------------------------------------------
    # Collect our own historical programs as arm-2 donor candidates
    # ------------------------------------------------------------------
    raw_backups_by_pid: Dict[str, List[Tuple[str, str]]] = defaultdict(list)

    for tag, snap in (("snap_pre_merge", PRE_MERGE_SNAPSHOT), ("snap_dec21", SNAPSHOT_DEC21)):
        if snap.is_file():
            for pid, pstr in load_backup_programs(snap).items():
                if pid in cohort_ids and pstr != head_map[pid]:
                    raw_backups_by_pid[pid].append((tag, pstr))

    backup_files = [Path(p) for p in sorted(glob.glob(str(WORKSPACE_ROOT / "store/backups/overwritten_*.json")))]
    print(f"[stage] Scanning {len(backup_files)} overwritten backup files...", flush=True)
    for bf in backup_files:
        for pid, pstr in load_backup_programs(bf).items():
            if pid in cohort_ids and pstr != head_map[pid]:
                raw_backups_by_pid[pid].append((f"bk:{bf.name}", pstr))

    for tag, cpath in DONOR_CSV_SOURCES:
        if cpath.is_file():
            for pid, pstr in load_csv_map(cpath).items():
                if pid in cohort_ids and pstr != head_map[pid]:
                    raw_backups_by_pid[pid].append((tag, pstr))

    if WAVE22_STRUCT_INV_DIR.is_dir():
        for wf in sorted(WAVE22_STRUCT_INV_DIR.glob("*.csv")):
            for pid, pstr in load_csv_map(wf).items():
                if pid in cohort_ids and pstr != head_map[pid]:
                    raw_backups_by_pid[pid].append((f"w22:{wf.name}", pstr))

    n_cand_total = sum(len(v) for v in raw_backups_by_pid.values())
    print(f"[stage] Donor candidates (pre-dedup): {n_cand_total} across {len(raw_backups_by_pid)} puzzles", flush=True)

    # ------------------------------------------------------------------
    # Select up to 2 diverse verified donors per cohort puzzle
    # ------------------------------------------------------------------
    pool1_map: Dict[str, str] = {}
    pool2_map: Dict[str, str] = {}
    items: List[Dict[str, Any]] = []
    donor_count_hist: Counter = Counter()
    donor_source_hist: Counter = Counter()

    for pid, group in cohort_entries:
        pz = puzzles[pid]
        hprog = head_map[pid]
        hlen = head_vr[pid].length
        hpeak = head_vr[pid].peak_live_regs
        hv = head_vals_cache[pid]

        seen: Set[str] = {hprog}
        cands: List[Dict[str, Any]] = []
        idx_counter = 0
        for src_tag, pstr in raw_backups_by_pid.get(pid, []):
            if pstr in seen:
                continue
            seen.add(pstr)
            vr = verify_program(pz, pstr, program_json=pstr, compute_diagnostics=True)
            if not vr.valid:
                continue
            vals = replay_intermediate_values(pz.starting_values, set(pz.targets), pstr, pz.registers)
            cands.append({
                "idx": idx_counter,
                "source": src_tag,
                "program": pstr,
                "ops": vr.length,
                "peak": vr.peak_live_regs,
                "vals": vals,
                "j_head": jaccard_dist(hv, vals),
            })
            idx_counter += 1

        donors = select_two_diverse_donors(
            pz=pz,
            head_prog=hprog,
            head_len=hlen,
            head_vals=hv,
            cands=cands,
        )
        donor_count_hist[len(donors)] += 1
        for d in donors:
            donor_source_hist[d["source"].split(":")[0] if d["source"].startswith(("bk:", "w22:", "snap_")) else d["source"]] += 1

        if len(donors) >= 1:
            pool1_map[pid] = donors[0]["program"]
        if len(donors) >= 2:
            pool2_map[pid] = donors[1]["program"]

        max_b = max(t.bit_length() for t in pz.targets)
        items.append({
            "id": pid,
            "group": group,
            "stratum": strat_map.get(pid, "unknown"),
            "family": fam_map.get(pid, "unknown"),
            "origin": origin_map.get(pid, "unknown"),
            "band": bit_band(max_b),
            "max_bits": max_b,
            "n_targets": len(pz.targets),
            "head_ops": hlen,
            "head_peak": hpeak,
            "slack_ops": slack_rows[pid]["slack"] if pid in slack_rows else 0,
            "best_published_length": slack_rows[pid]["best_published_length"] if pid in slack_rows else None,
            "n_donors": len(donors),
            "donor_sources": [d["source"] for d in donors],
            "donor_ops": [d["ops"] for d in donors],
            "donor_j_head": [round(d["j_head"], 5) for d in donors],
        })

    group_counts = Counter(x["group"] for x in items)
    stratum_counts = Counter(x["stratum"] for x in items)
    origin_counts = Counter(x["origin"] for x in items)
    band_counts = Counter(x["band"] for x in items)
    print(
        f"[stage] Cohort built: groups={dict(group_counts)} strata={dict(stratum_counts)} "
        f"origins={dict(origin_counts)} bands={dict(band_counts)} donors_hist={dict(sorted(donor_count_hist.items()))}",
        flush=True,
    )

    # ------------------------------------------------------------------
    # Snake-balanced sharding across the 4 CPU workers (25 puzzles each)
    # ------------------------------------------------------------------
    items.sort(key=lambda x: (-x["head_ops"], x["id"]))
    shards: List[List[Dict[str, Any]]] = [[] for _ in range(NUM_SHARDS)]
    for idx, item in enumerate(items):
        row = idx // NUM_SHARDS
        col = (idx % NUM_SHARDS) if (row % 2 == 0) else (NUM_SHARDS - 1 - (idx % NUM_SHARDS))
        shards[col].append(item)

    shard_records: List[Dict[str, Any]] = []
    extra_files: List[Tuple[Path, str]] = []
    new_map_cohort = {pid: head_map[pid] for pid, _ in cohort_entries}

    for si in range(NUM_SHARDS):
        s_items = shards[si]
        s_ordered_55 = sorted([x for x in s_items if x["band"] == "55-64b"], key=lambda x: (-x["head_ops"], x["id"]))
        s_ordered_lt55 = sorted([x for x in s_items if x["band"] != "55-64b"], key=lambda x: (-x["head_ops"], x["id"]))
        s_ordered = s_ordered_55 + s_ordered_lt55
        s_ids = [x["id"] for x in s_ordered]

        s_new_csv = staged_inputs_dir / f"shard_{si:02d}_new.csv"
        s_p1_csv = staged_inputs_dir / f"shard_{si:02d}_p1.csv"
        s_p2_csv = staged_inputs_dir / f"shard_{si:02d}_p2.csv"
        write_csv_map(s_new_csv, s_ids, new_map_cohort)
        sp1_ids = [pid for pid in s_ids if pid in pool1_map]
        sp2_ids = [pid for pid in s_ids if pid in pool2_map]
        write_csv_map(s_p1_csv, sp1_ids, pool1_map)
        write_csv_map(s_p2_csv, sp2_ids, pool2_map)

        extra_files.append((s_new_csv, f"inputs/shard_{si:02d}_new.csv"))
        extra_files.append((s_p1_csv, f"inputs/shard_{si:02d}_p1.csv"))
        extra_files.append((s_p2_csv, f"inputs/shard_{si:02d}_p2.csv"))

        s_plan = {
            "shard_index": si,
            "worker_slug": WORKER_SLUGS[si],
            "n_puzzles": len(s_ordered),
            "group_counts": dict(Counter(x["group"] for x in s_ordered)),
            "stratum_counts": dict(Counter(x["stratum"] for x in s_ordered)),
            "band_counts": dict(Counter(x["band"] for x in s_ordered)),
            "head_ops_sum": sum(x["head_ops"] for x in s_ordered),
            "n_p1_donors": len(sp1_ids),
            "n_p2_donors": len(sp2_ids),
            "ordered_ids": s_ids,
            "ids_55_64b": [x["id"] for x in s_ordered_55],
            "ids_lt55": [x["id"] for x in s_ordered_lt55],
            "items": s_ordered,
        }
        s_plan_path = staged_inputs_dir / f"shard_{si:02d}_plan.json"
        s_plan_path.write_text(json.dumps(s_plan, indent=2) + "\n", encoding="utf-8")
        extra_files.append((s_plan_path, f"inputs/shard_{si:02d}_plan.json"))
        shard_records.append(s_plan)

        est_min = round(len(s_ordered) * 2 * SEC_PER_PUZZLE / 60.0, 1)
        print(
            f"[shard {si}] {WORKER_SLUGS[si]}: n={len(s_ordered)} x2 arms (~{est_min}m) "
            f"(groups={s_plan['group_counts']}, bands={s_plan['band_counts']}, "
            f"donors={len(sp1_ids)}/{len(sp2_ids)}, head_ops={s_plan['head_ops_sum']})",
            flush=True,
        )

    # Verify all staged shard CSVs locally before any push
    for si in range(NUM_SHARDS):
        ok_new, _ = run_cli_verifier(staged_inputs_dir / f"shard_{si:02d}_new.csv")
        ok_p1, _ = run_cli_verifier(staged_inputs_dir / f"shard_{si:02d}_p1.csv")
        ok_p2, _ = run_cli_verifier(staged_inputs_dir / f"shard_{si:02d}_p2.csv")
        if not (ok_new and ok_p1 and ok_p2):
            raise RuntimeError(f"Staged input verification failed for shard {si:02d}!")

    # Full-cohort head snapshot for the run record (read-only export of cohort head)
    write_csv_map(RUN_DIR / "cohort_head.csv", [pid for pid, _ in cohort_entries], new_map_cohort)

    plan_summary = {
        "batch_id": BATCH_ID,
        "head_csv": str(head_csv),
        "head_total_ops_1000": sum(head_len.values()),
        "cohort_size": len(items),
        "n_slack": int(group_counts["slack"]),
        "n_control": int(group_counts["control"]),
        "total_known_slack_ops": total_known_slack,
        "control_strata_alloc": {s: alloc.get(s, 0) for s in CONTROL_STRATA},
        "control_alloc_detail": alloc_detail,
        "group_counts": dict(group_counts),
        "stratum_counts": dict(stratum_counts),
        "origin_counts": dict(origin_counts),
        "band_counts": dict(band_counts),
        "cohort_head_ops": sum(x["head_ops"] for x in items),
        "slack_head_ops": sum(x["head_ops"] for x in items if x["group"] == "slack"),
        "control_head_ops": sum(x["head_ops"] for x in items if x["group"] == "control"),
        "pool1_donors": len(pool1_map),
        "pool2_donors": len(pool2_map),
        "donor_count_hist": dict(sorted(donor_count_hist.items())),
        "donor_source_prefix_hist": dict(donor_source_hist),
        "base_seed": BASE_SEED,
        "sec_per_puzzle": SEC_PER_PUZZLE,
        "sec_per_puzzle_per_arm": SEC_PER_PUZZLE,
        "islands_per_puzzle": ISLANDS_PER_PUZZLE,
        "threads": THREADS,
        "chunk_size": CHUNK_SIZE,
        "paired_seeds_across_arms": True,
        "worker_slugs": list(WORKER_SLUGS),
        "shards": shard_records,
        "cohort_items": items,
    }
    (RUN_DIR / "shard_plan.json").write_text(json.dumps(plan_summary, indent=2) + "\n", encoding="utf-8")

    # Human-readable cohort table for the report
    with (RUN_DIR / "cohort.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["puzzle_id", "group", "stratum", "family", "origin", "band", "head_ops", "head_peak", "slack_ops", "n_donors", "donor_sources", "shard"])
        shard_of = {x["id"]: si for si, sr in enumerate(shard_records) for x in sr["items"]}
        for x in sorted(items, key=lambda y: (y["group"], -y["head_ops"], y["id"])):
            w.writerow([
                x["id"], x["group"], x["stratum"], x["family"], x["origin"], x["band"],
                x["head_ops"], x["head_peak"], x["slack_ops"], x["n_donors"],
                ";".join(x["donor_sources"]), shard_of[x["id"]],
            ])

    print(
        f"[stage] Done: cohort={len(items)} (slack={group_counts['slack']}, control={group_counts['control']}), "
        f"cohort_head_ops={plan_summary['cohort_head_ops']}, donors p1/p2={len(pool1_map)}/{len(pool2_map)}, "
        f"donor_hist={dict(sorted(donor_count_hist.items()))}",
        flush=True,
    )
    return {
        "plan": plan_summary,
        "extra_files": extra_files,
        "items": items,
    }


WORKER_RUNNER_SRC = r'''#!/usr/bin/env python3
"""Remote Kaggle 4-core CPU worker for Wave 48 .

Two-arm A/B triwalk_v9 measurement on 25 merged-public-head puzzles per shard:
  Arm 1 (head-only):     triwalk_v9 from the head program alone (no --pool-csvs).
  Arm 2 (with lineages): identical seed/flags plus up to two of our own earlier
                         programs for the puzzle as --pool-csvs memetic parents.

90 s per puzzle per arm, 4 islands, 4 threads, chunks of <=4 puzzles
(55-64b band first with --no-17e). Both arms of a chunk share the same chunk seed,
so per-puzzle RNG streams are identical across arms (paired design).

Strict compliance: private Kaggle 4-core CPU only (0.000h GPU, 0.000h TPU, no
internet); cpp/triwalk_v9/triwalk_cli.cpp is compiled UNMODIFIED with -Werror;
every candidate is verified via src.verifier.verify_program before entering the
per-arm monotone best map.
"""

from __future__ import annotations

import csv
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

csv.field_size_limit(16 * 1024 * 1024)

BASE_SEED = 48010090
SEC_PER_PUZZLE = 90
ISLANDS = 4
THREADS = 4
CHUNK_SIZE = 4
WALL_GUARD_SEC = 7200  # 2.0h soft guard (expected wall: ~85 min for 25 puzzles x 2 arms)


def load_csv_map(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    if not path.is_file():
        return out
    with path.open("r", encoding="utf-8", newline="") as f:
        r = csv.reader(f)
        next(r, None)
        for row in r:
            if len(row) >= 2 and row[0].strip():
                out[row[0].strip()] = row[1].strip()
    return out


def write_csv_map(path: Path, ids: list[str], prog_map: dict[str, str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "program"])
        for pid in ids:
            if pid in prog_map:
                w.writerow([pid, prog_map[pid]])


def find_puzzles_csv(hint: str | None) -> Path:
    if hint and Path(hint).is_file():
        return Path(hint)
    for c in (
        Path("/kaggle/input/competitions/santa-2026/puzzles.csv"),
        Path("/kaggle/input/santa-2026/puzzles.csv"),
    ):
        if c.is_file():
            return c
    for p in Path("/kaggle/input").rglob("puzzles.csv"):
        if p.is_file():
            return p
    raise FileNotFoundError("Could not locate competition puzzles.csv under /kaggle/input")


def run_subproc(cmd: list[str], cwd: Path, env: dict[str, str], timeout_sec: int) -> tuple[int, bool, float, str, str]:
    t0 = time.perf_counter()
    timed_out = False
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        stdout, stderr = proc.communicate(timeout=timeout_sec)
        rc = proc.returncode
    except subprocess.TimeoutExpired:
        timed_out = True
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            stdout, stderr = proc.communicate(timeout=25)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            stdout, stderr = proc.communicate()
        rc = proc.returncode if proc.returncode is not None else -15
    return rc, timed_out, round(time.perf_counter() - t0, 2), stdout or "", stderr or ""


def harvest_chunk(raw_csv: Path, out_dir: Path, pids: list[str]) -> tuple[dict[str, str], dict | None]:
    cand = load_csv_map(raw_csv)
    for pid in pids:
        jp = out_dir / f"{pid}.json"
        if jp.is_file():
            try:
                obj = json.loads(jp.read_text(encoding="utf-8"))
                prog = obj.get("program")
                if isinstance(prog, list) and obj.get("valid", True):
                    pstr = json.dumps(prog, separators=(",", ":"))
                    if pid not in cand or len(prog) < len(json.loads(cand[pid])):
                        cand[pid] = pstr
            except Exception:
                pass
    summary = None
    sp = out_dir / "summary.json"
    if sp.is_file():
        try:
            summary = json.loads(sp.read_text(encoding="utf-8"))
        except Exception:
            summary = None
    return cand, summary


def make_chunks(ids: list[str], sz: int) -> list[list[str]]:
    return [ids[i : i + sz] for i in range(0, len(ids), sz)]


def fresh_agg_stats() -> dict[str, int]:
    return {
        "total_moves": 0,
        "memetic_offspring": 0,
        "memetic_accepts": 0,
        "memetic_improves": 0,
        "memetic_won": 0,
        "peak48_decomp_accepts": 0,
        "soft_reg_accepts": 0,
        "soft_cap_rescue_tries": 0,
        "soft_cap_rescued_sched": 0,
        "soft_cap_rescued_remat": 0,
        "exact_d2_tries": 0,
        "exact_d2_accepts": 0,
        "exact_d2_improves": 0,
        "exact_d2_improves_17b_rev": 0,
        "exact_d2_improves_17e": 0,
        "exact_d2_improves_17f": 0,
        "cone_improves": 0,
        "lateral_improves": 0,
        "hub_improves": 0,
        "hdrop_improves": 0,
        "sfactor_improves": 0,
        "peak_shed_improves": 0,
        "peak_shed_drops": 0,
        "rr2_improves": 0,
        "cross_merge_improves": 0,
        "rrk_improves": 0,
        "backbone_rrk_improves": 0,
        "mitm3_improves": 0,
        "sweep_improves": 0,
        "splice_saves": 0,
    }


def main() -> int:
    t_all = time.perf_counter()
    if len(sys.argv) < 2:
        print("Usage: wave48_tw9_public_head100_worker.py <shard_spec.json>", file=sys.stderr)
        return 2

    spec = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    shard_idx = int(spec["shard_index"])
    work_dir = Path(spec["work_dir"]).resolve()
    output_dir = Path(spec["output_dir"]).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    sys.path.insert(0, str(work_dir))
    from src.verifier import load_puzzles, verify_program

    puzzles_csv = find_puzzles_csv(spec.get("puzzles_csv"))
    puzzles = load_puzzles(puzzles_csv)

    plan = json.loads((work_dir / f"inputs/shard_{shard_idx:02d}_plan.json").read_text(encoding="utf-8"))
    ordered_ids: list[str] = list(plan["ordered_ids"])
    ids_55: list[str] = list(plan["ids_55_64b"])
    ids_lt55: list[str] = list(plan["ids_lt55"])
    item_by_id = {x["id"]: x for x in plan["items"]}

    new_csv = work_dir / f"inputs/shard_{shard_idx:02d}_new.csv"
    p1_csv = work_dir / f"inputs/shard_{shard_idx:02d}_p1.csv"
    p2_csv = work_dir / f"inputs/shard_{shard_idx:02d}_p2.csv"
    new_map = load_csv_map(new_csv)
    p1_map = load_csv_map(p1_csv)
    p2_map = load_csv_map(p2_csv)
    pool_paths = []
    if p1_map:
        pool_paths.append(str(p1_csv))
    if p2_map:
        pool_paths.append(str(p2_csv))
    pool_csvs_arg = ",".join(pool_paths)

    init_vr = {}
    for pid in ordered_ids:
        vr = verify_program(puzzles[pid], new_map[pid], program_json=new_map[pid], compute_diagnostics=True)
        if not vr.valid:
            raise RuntimeError(f"Invalid init program on {pid}: {vr.error}")
        init_vr[pid] = vr

    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = str(THREADS)

    # =========================================================================
    # Step 0: Remote compilation of cpp/triwalk_v9/triwalk_cli.cpp (UNMODIFIED)
    # =========================================================================
    nproc_rc, _, _, nproc_out, _ = run_subproc(["nproc"], work_dir, env, 30)
    _, _, _, gxx_out, _ = run_subproc(["g++", "--version"], work_dir, env, 30)
    v9_bin = work_dir / "cpp/triwalk_v9/triwalk_v9"
    build_cmd = [
        "g++", "-O3", "-std=c++20", "-march=native", "-fopenmp", "-pthread",
        "-I../include", "-I../scheduler",
        "-Wall", "-Wextra", "-Wpedantic", "-Werror",
        "-o", str(v9_bin), "triwalk_cli.cpp",
    ]
    b_rc, b_to, b_dt, b_out, b_err = run_subproc(build_cmd, work_dir / "cpp/triwalk_v9", env, 300)
    (output_dir / f"shard_{shard_idx:02d}_build.log").write_text(
        f"nproc={nproc_out.strip()} (rc={nproc_rc})\n{gxx_out.strip()}\n\n"
        f"$ {' '.join(build_cmd)}\nrc={b_rc} timed_out={b_to} elapsed={b_dt}s\n{b_out}\n{b_err}\n",
        encoding="utf-8",
    )
    print(f"[Stage 0 s{shard_idx:02d}] nproc={nproc_out.strip()} build triwalk_v9 rc={b_rc} dt={b_dt}s", flush=True)
    if b_rc != 0 or b_to:
        print((b_out + "\n" + b_err)[-4000:], flush=True)
        return 1

    # =========================================================================
    # Step 1: chunked two-arm triwalk_v9 (90s/pz/arm, paired chunk seeds)
    # =========================================================================
    chunk_jobs: list[tuple[str, list[str], list[str]]] = []
    flags_55 = [
        "--no-cold-island",
        "--soft-reg-cap", "52",
        "--no-17d",
        "--no-17e",
        "--no-move18",
        "--no-hub-insert",
        "--no-internal-lll",
        "--no-midtree-rr",
    ]
    flags_lt55 = [
        "--no-cold-island",
        "--soft-reg-cap", "52",
        "--no-17d",
        "--no-move18",
        "--no-hub-insert",
        "--no-internal-lll",
        "--no-midtree-rr",
    ]
    for grp in make_chunks(ids_55, CHUNK_SIZE):
        chunk_jobs.append(("55-64b", grp, flags_55))
    for grp in make_chunks(ids_lt55, CHUNK_SIZE):
        chunk_jobs.append(("<55b", grp, flags_lt55))

    best_map: dict[int, dict[str, str]] = {
        1: {pid: new_map[pid] for pid in ordered_ids},
        2: {pid: new_map[pid] for pid in ordered_ids},
    }
    best_vr: dict[int, dict] = {
        1: {pid: init_vr[pid] for pid in ordered_ids},
        2: {pid: init_vr[pid] for pid in ordered_ids},
    }
    raw_map: dict[int, dict[str, str]] = {1: {}, 2: {}}
    agg_stats: dict[int, dict[str, int]] = {1: fresh_agg_stats(), 2: fresh_agg_stats()}
    invalid_blocked: dict[int, int] = {1: 0, 2: 0}
    regressed_blocked: dict[int, int] = {1: 0, 2: 0}
    chunk_records: list[dict] = []
    any_error = False

    for ci, (band, c_ids, extra_flags) in enumerate(chunk_jobs):
        elapsed_now = time.perf_counter() - t_all
        if elapsed_now > WALL_GUARD_SEC:
            print(f"[GUARD s{shard_idx:02d}] Elapsed {elapsed_now:.1f}s > {WALL_GUARD_SEC}s before chunk {ci}; stopping cleanly.", flush=True)
            break

        c_ids_json = work_dir / f"chunk_{ci:02d}_ids.json"
        c_ids_json.write_text(
            json.dumps([{"id": pid, "family": item_by_id[pid]["family"]} for pid in c_ids], indent=2) + "\n",
            encoding="utf-8",
        )
        c_seed = BASE_SEED + shard_idx * 10000 + ci * 100
        c_timeout = int(len(c_ids) * SEC_PER_PUZZLE * 1.6 + 240)
        chunk_rec: dict = {"chunk_index": ci, "band": band, "ids": c_ids, "arms": {}}

        for arm in (1, 2):
            c_work = work_dir / f"chunk_{ci:02d}_arm{arm}_dir"
            c_work.mkdir(parents=True, exist_ok=True)
            c_raw = work_dir / f"chunk_{ci:02d}_arm{arm}_raw.csv"

            cmd = [
                str(v9_bin),
                "--puzzles", str(puzzles_csv),
                "--init", str(new_csv),
            ]
            if arm == 2 and pool_csvs_arg:
                cmd.extend(["--pool-csvs", pool_csvs_arg])
            cmd.extend([
                "--ids", str(c_ids_json),
                "--seconds-per-puzzle", str(SEC_PER_PUZZLE),
                "--threads", str(THREADS),
                "--islands", str(ISLANDS),
                "--seed", str(c_seed),
                "--out-dir", str(c_work),
                "--out-csv", str(c_raw),
            ])
            cmd.extend(extra_flags)

            print(
                f"[Chunk {ci+1}/{len(chunk_jobs)} s{shard_idx:02d} arm{arm}] band={band} n={len(c_ids)} "
                f"ids={c_ids} sec/p={SEC_PER_PUZZLE} islands={ISLANDS} pools={len(pool_paths) if arm == 2 else 0} "
                f"elapsed={elapsed_now:.1f}s",
                flush=True,
            )
            rc, to, dt, out, err = run_subproc(cmd, work_dir, env, timeout_sec=c_timeout)
            (output_dir / f"shard_{shard_idx:02d}_chunk_{ci:02d}_arm{arm}.log").write_text(
                f"$ {' '.join(cmd)}\nrc={rc} timed_out={to} elapsed={dt}s\n\n=== STDOUT ===\n{out}\n\n=== STDERR ===\n{err}\n",
                encoding="utf-8",
            )
            if rc != 0 or to:
                any_error = True

            c_cand, c_sum = harvest_chunk(c_raw, c_work, c_ids)
            if c_sum is not None:
                (output_dir / f"shard_{shard_idx:02d}_chunk_{ci:02d}_arm{arm}_summary.json").write_text(
                    json.dumps(c_sum, indent=2) + "\n", encoding="utf-8",
                )
                for k in agg_stats[arm]:
                    agg_stats[arm][k] += int(c_sum.get(k, 0) or 0)

            c_ops_saved = 0
            c_ops_wins = 0
            c_peak_only_wins = 0
            for pid in c_ids:
                if pid not in c_cand:
                    continue
                pstr = c_cand[pid]
                raw_map[arm][pid] = pstr
                cvr = verify_program(puzzles[pid], pstr, program_json=pstr, compute_diagnostics=True)
                if not cvr.valid:
                    invalid_blocked[arm] += 1
                    continue
                ivr = best_vr[arm][pid]
                if cvr.length < ivr.length:
                    c_ops_saved += (ivr.length - cvr.length)
                    c_ops_wins += 1
                    best_map[arm][pid] = pstr
                    best_vr[arm][pid] = cvr
                elif cvr.length == ivr.length and cvr.peak_live_regs < ivr.peak_live_regs:
                    c_peak_only_wins += 1
                    best_map[arm][pid] = pstr
                    best_vr[arm][pid] = cvr
                elif cvr.length > ivr.length or (cvr.length == ivr.length and cvr.peak_live_regs > ivr.peak_live_regs):
                    regressed_blocked[arm] += 1

            chunk_rec["arms"][str(arm)] = {
                "rc": rc,
                "timed_out": to,
                "elapsed_sec": dt,
                "recovered": sum(1 for pid in c_ids if pid in c_cand),
                "ops_wins": c_ops_wins,
                "ops_saved": c_ops_saved,
                "peak_only_wins": c_peak_only_wins,
                "memetic_offspring": int(c_sum.get("memetic_offspring", 0)) if c_sum else 0,
                "memetic_accepts": int(c_sum.get("memetic_accepts", 0)) if c_sum else 0,
                "memetic_improves": int(c_sum.get("memetic_improves", 0)) if c_sum else 0,
                "memetic_won": int(c_sum.get("memetic_won", 0)) if c_sum else 0,
            }

            # Rolling verified monotone checkpoint after EVERY solver run
            write_csv_map(output_dir / f"shard_{shard_idx:02d}_arm{arm}_best.csv", ordered_ids, best_map[arm])
            write_csv_map(output_dir / f"shard_{shard_idx:02d}_arm{arm}_raw.csv", [pid for pid in ordered_ids if pid in raw_map[arm]], raw_map[arm])

            print(
                f"[CKPT s{shard_idx:02d} c{ci+1} arm{arm}] rc={rc} dt={dt}s saved=-{c_ops_saved} "
                f"(ops_w={c_ops_wins}, pk_w={c_peak_only_wins}) cum1={sum(best_vr[1][p].length for p in ordered_ids) - sum(init_vr[p].length for p in ordered_ids):+d} "
                f"cum2={sum(best_vr[2][p].length for p in ordered_ids) - sum(init_vr[p].length for p in ordered_ids):+d}",
                flush=True,
            )

        chunk_records.append(chunk_rec)
        summary_obj = build_summary(
            shard_idx, plan, ordered_ids, init_vr, best_vr, raw_map,
            agg_stats, invalid_blocked, regressed_blocked,
            len(chunk_records), len(chunk_jobs), chunk_records, t_all,
        )
        (output_dir / f"shard_{shard_idx:02d}_tw9_summary.json").write_text(
            json.dumps(summary_obj, indent=2) + "\n", encoding="utf-8",
        )

    print(
        f"[DONE s{shard_idx:02d}] arm1_delta={sum(best_vr[1][p].length - init_vr[p].length for p in ordered_ids):+d} "
        f"arm2_delta={sum(best_vr[2][p].length - init_vr[p].length for p in ordered_ids):+d} "
        f"completed1={len(raw_map[1])}/{len(ordered_ids)} completed2={len(raw_map[2])}/{len(ordered_ids)} "
        f"wall={round(time.perf_counter() - t_all, 2)}s",
        flush=True,
    )
    return 0 if not any_error else 1


def build_summary(
    shard_idx, plan, ordered_ids, init_vr, best_vr, raw_map,
    agg_stats, invalid_blocked, regressed_blocked,
    completed_chunks, total_chunks, chunk_records, t_all,
) -> dict:
    def arm_block(arm: int) -> dict:
        tot_init_ops = sum(init_vr[pid].length for pid in ordered_ids)
        tot_best_ops = sum(best_vr[arm][pid].length for pid in ordered_ids)
        return {
            "arm": arm,
            "completed_puzzles": len(raw_map[arm]),
            "init_ops": tot_init_ops,
            "best_ops": tot_best_ops,
            "delta_ops": tot_best_ops - tot_init_ops,
            "init_pk48": sum(1 for pid in ordered_ids if init_vr[pid].peak_live_regs >= 48),
            "best_pk48": sum(1 for pid in ordered_ids if best_vr[arm][pid].peak_live_regs >= 48),
            "invalid_blocked": invalid_blocked[arm],
            "regressed_blocked": regressed_blocked[arm],
            "agg_move_stats": agg_stats[arm],
        }

    return {
        "shard_index": shard_idx,
        "worker_slug": plan["worker_slug"],
        "n_puzzles": len(ordered_ids),
        "completed_chunks": completed_chunks,
        "total_chunks": total_chunks,
        "per_arm": {"1": arm_block(1), "2": arm_block(2)},
        "wall_sec": round(time.perf_counter() - t_all, 2),
        "chunks": chunk_records,
        "per_puzzle": [
            {
                "id": pid,
                "group": item_by_id_plan(plan, pid)["group"],
                "stratum": item_by_id_plan(plan, pid)["stratum"],
                "family": item_by_id_plan(plan, pid)["family"],
                "band": item_by_id_plan(plan, pid)["band"],
                "head_ops": init_vr[pid].length,
                "head_peak": init_vr[pid].peak_live_regs,
                "n_donors": item_by_id_plan(plan, pid)["n_donors"],
                "arm1_ops": best_vr[1][pid].length,
                "arm1_peak": best_vr[1][pid].peak_live_regs,
                "arm1_completed": pid in raw_map[1],
                "arm2_ops": best_vr[2][pid].length,
                "arm2_peak": best_vr[2][pid].peak_live_regs,
                "arm2_completed": pid in raw_map[2],
            }
            for pid in ordered_ids
        ],
    }


def item_by_id_plan(plan: dict, pid: str) -> dict:
    for x in plan["items"]:
        if x["id"] == pid:
            return x
    return {"group": "?", "stratum": "?", "family": "?", "band": "?", "n_donors": 0}


if __name__ == "__main__":
    raise SystemExit(main())
'''


def package_dataset(username: str, extra_files: List[Tuple[Path, str]]) -> str:
    runner_path = RUN_DIR / "wave48_tw9_public_head100_worker.py"
    runner_path.write_text(WORKER_RUNNER_SRC, encoding="utf-8")
    all_extra = list(extra_files) + [(runner_path, "runners/wave48_tw9_public_head100_worker.py")]

    staged = build_staged_dataset(
        slug=DATASET_SLUG,
        title=DATASET_TITLE,
        username=username,
        includes=[
            "cpp/triwalk_v9",
            "cpp/include",
            "cpp/scheduler",
            "src",
        ],
        extra_files=all_extra,
    )
    print(f"[dataset] Staged {staged['file_count']} files ({staged['tar_bytes']} bytes)", flush=True)
    return f"{username}/{DATASET_SLUG}"


def render_workers(username: str, dataset_ref: str, plan: Dict[str, Any], head_csv: Path) -> Dict[str, Any]:
    workers = []
    for ss in plan["shards"]:
        si = int(ss["shard_index"])
        slug = ss["worker_slug"]
        kernel_ref = f"{username}/{slug}"
        wdir = GEN_DIR / f"shard_{si:02d}"
        wdir.mkdir(parents=True, exist_ok=True)

        worker_cfg = {
            "batch_id": BATCH_ID,
            "shard_index": si,
            "num_shards": NUM_SHARDS,
            "split": "scored",
            "mode": "cpu",
            "threads": THREADS,
            "time_budget_sec": 9600,  # 2.67h wrapper timeout (> ~85m expected, > 2.0h inner guard)
            "competition_slug": COMPETITION_SLUG,
            "dataset_ref": dataset_ref,
            "puzzle_ids": ss["ordered_ids"],
            "build_cmd": "true",
            "run_cmd": "python3 {work_dir}/runners/wave48_tw9_public_head100_worker.py {shard_spec}",
        }
        (wdir / "worker.py").write_text(render_worker_script(worker_cfg), encoding="utf-8")

        meta_k = {
            "id": kernel_ref,
            "title": slugify_title_from_slug(slug),
            "code_file": "worker.py",
            "language": "python",
            "kernel_type": "script",
            "is_private": True,
            "enable_gpu": False,
            "enable_tpu": False,
            "enable_internet": False,
            "dataset_sources": [dataset_ref],
            "competition_sources": [COMPETITION_SLUG],
            "kernel_sources": [],
            "model_sources": [],
        }
        enforce_private_kernel_metadata(meta_k)
        (wdir / "kernel-metadata.json").write_text(json.dumps(meta_k, indent=2) + "\n", encoding="utf-8")

        workers.append({
            "shard_index": si,
            "worker_slug": slug,
            "kernel_ref": kernel_ref,
            "n_puzzles": ss["n_puzzles"],
            "pulled_dir": str(RUN_DIR / f"shard_{si:02d}"),
        })

    manifest = {
        "batch_id": BATCH_ID,
        "dataset_ref": dataset_ref,
        "cohort_size": plan["cohort_size"],
        "head_csv": str(head_csv),
        "workers": workers,
    }
    (RUN_DIR / "batch_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def verify_outputs() -> int:
    metadata = json.loads((RUN_DIR / "postflight.json").read_text())
    workers = json.loads((RUN_DIR / "batch_manifest.json").read_text())["workers"]
    if {r["ref"] for r in metadata} != {w["kernel_ref"] for w in workers}:
        raise ValueError("Postflight worker mismatch")
    for r in metadata:
        if not r["is_private"] or r["enable_gpu"] or r["enable_tpu"] or r["enable_internet"]:
            raise ValueError("Expected private offline CPU outputs")
    return analyze_outputs(metadata, None)

def analyze_outputs(post_server_checks, quota_after) -> int:
    manifest = json.loads((RUN_DIR / "batch_manifest.json").read_text())
    plan = json.loads((RUN_DIR / "shard_plan.json").read_text())
    puzzles = load_puzzles(PUZZLES_CSV)
    head_map = load_csv_map(Path(manifest["head_csv"]))
    staged = load_csv_map(RUN_DIR / "cohort_head.csv")
    if len(staged) != TARGET_COHORT_SIZE or any(head_map.get(p) != v for p,v in staged.items()):
        raise RuntimeError("Cohort starts changed since launch")

    item_by_id: Dict[str, Dict[str, Any]] = {}
    ordered_ids: List[str] = []
    for ss in plan["shards"]:
        for it in ss["items"]:
            item_by_id[it["id"]] = it
            ordered_ids.append(it["id"])
    ordered_ids = sorted(ordered_ids)

    arm_best: Dict[int, Dict[str, str]] = {1: {}, 2: {}}
    arm_raw: Dict[int, Dict[str, str]] = {1: {}, 2: {}}
    shard_summaries: List[Dict[str, Any]] = []
    agg_moves: Dict[int, Counter] = {1: Counter(), 2: Counter()}

    for w in manifest["workers"]:
        si = int(w["shard_index"])
        dest = Path(w["pulled_dir"])
        for arm in (1, 2):
            bmap = load_csv_map(dest / f"shard_{si:02d}_arm{arm}_best.csv")
            rmap = load_csv_map(dest / f"shard_{si:02d}_arm{arm}_raw.csv")
            arm_best[arm].update(bmap)
            arm_raw[arm].update(rmap)
        sp = dest / f"shard_{si:02d}_tw9_summary.json"
        if sp.is_file():
            sobj = json.loads(sp.read_text(encoding="utf-8"))
            shard_summaries.append(sobj)
            for arm in (1, 2):
                for k, v in sobj.get("per_arm", {}).get(str(arm), {}).get("agg_move_stats", {}).items():
                    agg_moves[arm][k] += int(v or 0)

    # ------------------------------------------------------------------
    # Strict local verification & monotone comparison per arm, then combined
    # ------------------------------------------------------------------
    rows_analysis: List[Dict[str, Any]] = []
    winners_map: Dict[str, str] = {}
    full_merged_map: Dict[str, str] = {}

    tot_head_ops = 0
    tot_arm_ops = {1: 0, 2: 0}
    tot_combined_ops = 0
    arm_stats = {
        1: {"ops_wins": 0, "peak_only_wins": 0, "ties": 0, "missing": 0, "invalid_blocked": 0, "ops_saved": 0},
        2: {"ops_wins": 0, "peak_only_wins": 0, "ties": 0, "missing": 0, "invalid_blocked": 0, "ops_saved": 0},
    }
    combined_stats = {"ops_wins": 0, "peak_only_wins": 0, "ties": 0, "ops_saved": 0}

    def bucket() -> Dict[str, Any]:
        return {
            "n": 0,
            "head_ops": 0,
            "arm1_ops_saved": 0, "arm1_ops_wins": 0, "arm1_peak_only_wins": 0,
            "arm2_ops_saved": 0, "arm2_ops_wins": 0, "arm2_peak_only_wins": 0,
            "combined_ops_saved": 0, "combined_ops_wins": 0, "combined_peak_only_wins": 0,
        }

    by_group: Dict[str, Dict[str, Any]] = defaultdict(bucket)
    by_stratum: Dict[str, Dict[str, Any]] = defaultdict(bucket)
    by_family: Dict[str, Dict[str, Any]] = defaultdict(bucket)
    by_origin: Dict[str, Dict[str, Any]] = defaultdict(bucket)
    by_band: Dict[str, Dict[str, Any]] = defaultdict(bucket)

    for pid in ordered_ids:
        pz = puzzles[pid]
        meta = item_by_id[pid]
        hprog = head_map[pid]
        vr_h = verify_program(pz, hprog, program_json=hprog, compute_diagnostics=True)
        if not vr_h.valid:
            raise RuntimeError(f"Head invalid on {pid}: {vr_h.error}")
        tot_head_ops += vr_h.length

        keys = (
            (by_group, meta["group"]),
            (by_stratum, meta["stratum"]),
            (by_family, meta["family"]),
            (by_origin, meta["origin"]),
            (by_band, meta["band"]),
        )
        for bdict, key in keys:
            bdict[key]["n"] += 1
            bdict[key]["head_ops"] += vr_h.length

        arm_vr: Dict[int, Any] = {}
        arm_status: Dict[int, str] = {}
        arm_prog: Dict[int, str] = {}
        for arm in (1, 2):
            best_prog = hprog
            best_vr = vr_h
            cand_seen = False
            for csrc in (arm_best[arm], arm_raw[arm]):
                if pid not in csrc:
                    continue
                cand_seen = True
                cp = csrc[pid]
                vr_c = verify_program(pz, cp, program_json=cp, compute_diagnostics=True)
                if not vr_c.valid:
                    arm_stats[arm]["invalid_blocked"] += 1
                    continue
                if (vr_c.length, vr_c.peak_live_regs) < (best_vr.length, best_vr.peak_live_regs):
                    best_prog = cp
                    best_vr = vr_c
            if not cand_seen:
                arm_stats[arm]["missing"] += 1
                arm_status[arm] = "missing"
            else:
                d_ops = best_vr.length - vr_h.length
                d_peak = best_vr.peak_live_regs - vr_h.peak_live_regs
                if d_ops < 0:
                    arm_status[arm] = "ops_win"
                    arm_stats[arm]["ops_wins"] += 1
                    arm_stats[arm]["ops_saved"] += -d_ops
                elif d_ops == 0 and d_peak < 0:
                    arm_status[arm] = "peak_win"
                    arm_stats[arm]["peak_only_wins"] += 1
                else:
                    arm_status[arm] = "tie"
                    arm_stats[arm]["ties"] += 1
            arm_vr[arm] = best_vr
            arm_prog[arm] = best_prog
            tot_arm_ops[arm] += best_vr.length

            for bdict, key in keys:
                bdict[key][f"arm{arm}_ops_saved"] += vr_h.length - best_vr.length
                if arm_status[arm] == "ops_win":
                    bdict[key][f"arm{arm}_ops_wins"] += 1
                elif arm_status[arm] == "peak_win":
                    bdict[key][f"arm{arm}_peak_only_wins"] += 1

        # Keep peak-only results as diagnostics without replacing a tied head program.
        comb_prog = hprog
        comb_vr = vr_h
        winning_arm = "none"
        if (arm_vr[1].length, arm_vr[1].peak_live_regs) <= (arm_vr[2].length, arm_vr[2].peak_live_regs):
            comb_prog, comb_vr = arm_prog[1], arm_vr[1]
        else:
            comb_prog, comb_vr = arm_prog[2], arm_vr[2]
        if arm_status[1] == "missing" and arm_status[2] != "missing":
            comb_prog, comb_vr = arm_prog[2], arm_vr[2]
        if arm_status[2] == "missing" and arm_status[1] != "missing":
            comb_prog, comb_vr = arm_prog[1], arm_vr[1]

        if (arm_vr[1].length, arm_vr[1].peak_live_regs) == (arm_vr[2].length, arm_vr[2].peak_live_regs) and arm_status[1] == "ops_win":
            winning_arm = "both"
        elif arm_status[1] == "ops_win" and (arm_vr[1].length, arm_vr[1].peak_live_regs) <= (arm_vr[2].length, arm_vr[2].peak_live_regs):
            winning_arm = "arm1"
        elif arm_status[2] == "ops_win" and (arm_vr[2].length, arm_vr[2].peak_live_regs) <= (arm_vr[1].length, arm_vr[1].peak_live_regs):
            winning_arm = "arm2"
        elif arm_status[1] == "ops_win":
            winning_arm = "arm1"
        elif arm_status[2] == "ops_win":
            winning_arm = "arm2"
        elif arm_status[1] == "peak_win" or arm_status[2] == "peak_win":
            winning_arm = "arm1" if (arm_vr[1].peak_live_regs, arm_vr[1].length) <= (arm_vr[2].peak_live_regs, arm_vr[2].length) else "arm2"

        d_ops_c = comb_vr.length - vr_h.length
        d_peak_c = comb_vr.peak_live_regs - vr_h.peak_live_regs
        combined_status = "tie"
        if d_ops_c < 0:
            combined_status = "ops_win"
            combined_stats["ops_wins"] += 1
            combined_stats["ops_saved"] += -d_ops_c
        elif d_ops_c == 0 and d_peak_c < 0:
            combined_status = "peak_win"
            combined_stats["peak_only_wins"] += 1
        else:
            combined_stats["ties"] += 1
        tot_combined_ops += comb_vr.length
        full_merged_map[pid] = hprog
        if combined_status == "ops_win":
            full_merged_map[pid] = comb_prog
            winners_map[pid] = comb_prog

        for bdict, key in keys:
            bdict[key]["combined_ops_saved"] += vr_h.length - comb_vr.length
            if combined_status == "ops_win":
                bdict[key]["combined_ops_wins"] += 1
            elif combined_status == "peak_win":
                bdict[key]["combined_peak_only_wins"] += 1

        rows_analysis.append({
            "id": pid,
            "group": meta["group"],
            "stratum": meta["stratum"],
            "family": meta["family"],
            "origin": meta["origin"],
            "band": meta["band"],
            "n_donors": meta["n_donors"],
            "donor_sources": meta["donor_sources"],
            "slack_ops": meta["slack_ops"],
            "head_ops": vr_h.length,
            "head_peak": vr_h.peak_live_regs,
            "arm1_ops": arm_vr[1].length,
            "arm1_peak": arm_vr[1].peak_live_regs,
            "arm1_delta": arm_vr[1].length - vr_h.length,
            "arm1_status": arm_status[1],
            "arm2_ops": arm_vr[2].length,
            "arm2_peak": arm_vr[2].peak_live_regs,
            "arm2_delta": arm_vr[2].length - vr_h.length,
            "arm2_status": arm_status[2],
            "combined_ops": comb_vr.length,
            "combined_peak": comb_vr.peak_live_regs,
            "combined_delta": d_ops_c,
            "combined_status": combined_status,
            "winning_arm": winning_arm if combined_status == "ops_win" else "none",
        })

    winners_ids = [r["id"] for r in sorted(rows_analysis, key=lambda x: (x["combined_delta"], x["id"])) if r["id"] in winners_map]
    winners_csv = RUN_DIR / "winners_tw9_public_head100.csv"
    full_csv = RUN_DIR / f"merged_all{len(ordered_ids)}_verified.csv"
    write_csv_map(winners_csv, winners_ids, winners_map)
    write_csv_map(full_csv, ordered_ids, full_merged_map)

    ok_full, ver_full = run_cli_verifier(full_csv)
    ok_win, ver_win = (
        run_cli_verifier(winners_csv) if winners_ids else (True, {"valid_count": 0, "expected_count": 0, "total_score": 0, "error_count": 0})
    )
    if not (ok_full and ok_win):
        raise RuntimeError("Local CLI verification FAILED on merged/winners CSV!")

    head_total_1000 = sum(len(json.loads(v)) for v in head_map.values())
    combined_ops_saved = tot_head_ops - tot_combined_ops
    projected_head_1000 = head_total_1000 - combined_ops_saved

    # Known-slack recovery accounting
    slack_rows = [r for r in rows_analysis if r["group"] == "slack"]
    control_rows = [r for r in rows_analysis if r["group"] == "control"]
    known_slack_total = sum(r["slack_ops"] for r in slack_rows)
    slack_combined_saved = sum(-r["combined_delta"] for r in slack_rows)
    control_combined_saved = sum(-r["combined_delta"] for r in control_rows)

    wall_secs = {s["worker_slug"]: s.get("wall_sec") for s in shard_summaries}

    analysis = {
        "batch_id": BATCH_ID,
        "cohort_size": len(ordered_ids),
        "head_csv": manifest["head_csv"],
        "head_total_ops_1000": head_total_1000,
        "projected_head_ops_1000": projected_head_1000,
        "cohort_head_ops": tot_head_ops,
        "cohort_arm1_ops": tot_arm_ops[1],
        "cohort_arm2_ops": tot_arm_ops[2],
        "cohort_combined_ops": tot_combined_ops,
        "arm1_ops_saved": tot_head_ops - tot_arm_ops[1],
        "arm2_ops_saved": tot_head_ops - tot_arm_ops[2],
        "combined_ops_saved": combined_ops_saved,
        "arm1_stats": arm_stats[1],
        "arm2_stats": arm_stats[2],
        "combined_stats": combined_stats,
        "known_slack_total": known_slack_total,
        "slack_combined_saved": slack_combined_saved,
        "control_combined_saved": control_combined_saved,
        "slack_puzzles_improved": sum(r["combined_status"] == "ops_win" for r in slack_rows),
        "control_puzzles_improved": sum(r["combined_status"] == "ops_win" for r in control_rows),
        "arm1_slack_ops_saved": sum(-r["arm1_delta"] for r in slack_rows),
        "arm2_slack_ops_saved": sum(-r["arm2_delta"] for r in slack_rows),
        "arm1_control_ops_saved": sum(-r["arm1_delta"] for r in control_rows),
        "arm2_control_ops_saved": sum(-r["arm2_delta"] for r in control_rows),
        "by_group": dict(by_group),
        "by_stratum": dict(by_stratum),
        "by_family": dict(by_family),
        "by_origin": dict(by_origin),
        "by_band": dict(by_band),
        "agg_move_stats_arm1": dict(agg_moves[1]),
        "agg_move_stats_arm2": dict(agg_moves[2]),
        "shard_wall_secs": wall_secs,
        "shard_summaries": [
            {
                "shard_index": s["shard_index"],
                "worker_slug": s["worker_slug"],
                "n_puzzles": s["n_puzzles"],
                "completed_chunks": s["completed_chunks"],
                "total_chunks": s["total_chunks"],
                "wall_sec": s.get("wall_sec"),
                "per_arm": s.get("per_arm"),
            }
            for s in sorted(shard_summaries, key=lambda x: x["shard_index"])
        ],
        "post_server_checks": post_server_checks,
        "winners_csv": str(winners_csv),
        "winners_sha256": hashlib.sha256(winners_csv.read_bytes()).hexdigest(),
        "full_csv": str(full_csv),
        "winners_cli_verifier": ver_win,
        "full_cli_verifier": ver_full,
        "quota_after": quota_after,
        "improved_puzzles": [r for r in rows_analysis if r["combined_status"] == "ops_win"],
        "peak_only_diagnostics": [r["id"] for r in rows_analysis if r["combined_status"] == "peak_win"],
        "per_puzzle": rows_analysis,
    }
    (RUN_DIR / "local_analysis.json").write_text(json.dumps(analysis, indent=2) + "\n", encoding="utf-8")

    print("\n=== WAVE 48 LOCAL VERIFICATION SUMMARY ===", flush=True)
    print(f"Cohort: {len(ordered_ids)} puzzles (42 slack + {len(control_rows)} control)", flush=True)
    print(
        f"Ops saved: arm1=-{analysis['arm1_ops_saved']} arm2=-{analysis['arm2_ops_saved']} "
        f"combined=-{combined_ops_saved} ({tot_head_ops} -> {tot_combined_ops}) | "
        f"Projected 1000-head: {head_total_1000} -> {projected_head_1000}",
        flush=True,
    )
    print(
        f"By group: slack arm1=-{analysis['arm1_slack_ops_saved']} arm2=-{analysis['arm2_slack_ops_saved']} "
        f"combined=-{slack_combined_saved} (known slack={known_slack_total}) | "
        f"control arm1=-{analysis['arm1_control_ops_saved']} arm2=-{analysis['arm2_control_ops_saved']} "
        f"combined=-{control_combined_saved}",
        flush=True,
    )
    print(
        f"Shorter: {len(winners_ids)} (slack={analysis['slack_puzzles_improved']}, "
        f"control={analysis['control_puzzles_improved']}); peak-only diagnostics: {combined_stats['peak_only_wins']}",
        flush=True,
    )
    print(f"Shard walls: {json.dumps(wall_secs)}", flush=True)
    print(f"Strict winners CSV: {winners_csv}", flush=True)
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("stage", "verify"))
    args = parser.parse_args()
    if args.action == "stage":
        info = stage_cohort_and_shards(HEAD_CSV_DEFAULT)
        dataset_ref = package_dataset(OWNER, info["extra_files"])
        render_workers(OWNER, dataset_ref, info["plan"], HEAD_CSV_DEFAULT)
    else:
        raise SystemExit(verify_outputs())
