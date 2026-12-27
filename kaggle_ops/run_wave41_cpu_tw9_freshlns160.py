"""wave41 cpu tw9 freshlns160: prepare private worker files or verify existing outputs."""
from __future__ import annotations

import argparse
import csv
import glob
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

BATCH_ID = "wave41_cpu_tw9_freshlns160"
DATASET_SLUG = dataset(BATCH_ID)
DATASET_TITLE = "Santa 2026 Wave41 CPU TW9 FreshLNS160"

WORKER_SLUGS: Tuple[str, ...] = (
    worker(1),
    worker(2),
    worker(3),
    worker(4),
    worker(5),
)
NUM_SHARDS = len(WORKER_SLUGS)
TARGET_COHORT_SIZE = 160
BASE_SEED = 410160
SEC_PER_PUZZLE = 225
ISLANDS_PER_PUZZLE = 4
THREADS = 4
CHUNK_SIZE = 4

RUN_DIR = WORKSPACE_ROOT / "runs" / BATCH_ID
GEN_DIR = DEFAULT_GENERATED_DIR / BATCH_ID
HEAD_CSV = WORKSPACE_ROOT / "submissions" / "cleanroom_wave8_current.csv"
PUZZLES_CSV = WORKSPACE_ROOT / "data" / "puzzles.csv"
META_JSON = WORKSPACE_ROOT / "benchmarks" / "scored_metadata.json"

# Inputs for deterministic gpu_100 exclusion set (owned by concurrent GPU100)
T172_INIT_CSV = WORKSPACE_ROOT / "runs/wave39_cpu_tw9_hybrid160/new_head_160.csv"
T172_WINNERS_CSV = WORKSPACE_ROOT / "runs/wave39_cpu_tw9_hybrid160/winners_tw9_hybrid160.csv"
V60_PILOT16_CSV = WORKSPACE_ROOT / "runs/wave37_regbeam_v6_lns_pilot16/lns_pilot16_all.csv"
V60_HARVEST100_CSV = WORKSPACE_ROOT / "runs/wave37_regbeam_v6_lns_harvest100/lns_final_100.csv"

# Tier 3 source: (Wave 39 GPU-LNS v6.2)
T171_INIT_CSV = WORKSPACE_ROOT / "runs/wave39_regbeam_v6_2_lns_harvest134/init_head_134.csv"
T171_WINNERS_CSV = WORKSPACE_ROOT / "runs/wave39_regbeam_v6_2_lns_harvest134/winners_v6_2_lns_134.csv"

# Tier 4 source: (Wave 40 GPU-LNS v6.2)
T173_INIT_CSV = WORKSPACE_ROOT / "runs/wave40_regbeam_v6_2_lns_harvest103/init_head_103.csv"
T173_WINNERS_CSV = WORKSPACE_ROOT / "runs/wave40_regbeam_v6_2_lns_harvest103/winners_v6_2_lns_103.csv"

# Tier 5 source: (Wave 38 GPU-LNS v6.1)
T170_INIT_CSV = WORKSPACE_ROOT / "runs/wave38_regbeam_v6_1_lns_harvest130/init_head_130.csv"
T170_WINNERS_CSV = WORKSPACE_ROOT / "runs/wave38_regbeam_v6_1_lns_harvest130/winners_v6_1_lns_130.csv"

WAVE22_STRUCT_INV_DIR = WORKSPACE_ROOT / "runs/wave22_struct_inv_final_harvest"
EXTRA_PRE_SNAPSHOT_DONOR_CSVS: Tuple[Tuple[str, Path], ...] = (
    ("lns_init16", WORKSPACE_ROOT / "runs/wave37_regbeam_v6_lns_pilot16/init_head_16.csv"),
    ("lns_init100", WORKSPACE_ROOT / "runs/wave37_regbeam_v6_lns_harvest100/init_head_100.csv"),
    ("lns_init130", T170_INIT_CSV),
    ("lns_init134", T171_INIT_CSV),
    ("lns_init103", T173_INIT_CSV),
    ("t172_init160", T172_INIT_CSV),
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


def strict_op_winners(init_csv: Path, win_csv: Path) -> Dict[str, int]:
    if not init_csv.is_file() or not win_csv.is_file():
        raise FileNotFoundError(f"Missing required init/winner CSV: {init_csv} / {win_csv}")
    imap = load_csv_map(init_csv)
    wmap = load_csv_map(win_csv)
    out: Dict[str, int] = {}
    for pid, wprog in wmap.items():
        if pid not in imap:
            continue
        delta = len(json.loads(wprog)) - len(json.loads(imap[pid]))
        if delta < 0:
            out[pid] = delta
    return out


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


def select_three_diverse_donors(
    pz: Any,
    head_prog: str,
    head_len: int,
    head_vals: Set[int],
    raw_backups: List[Tuple[str, str]],
    w22_cands: List[Tuple[str, str]],
) -> List[Dict[str, Any]]:
    """Select 0..3 maximally diverse valid historical/LNS/cold-basin donors via greedy max-Jaccard-distance:
      - pool_1: Compact orthogonal donor maximizing Jaccard distance vs Head among tight donors
                (ops <= head_len + 20, j_head >= 0.45) so Move 11 cone grafting starts within slack;
                falls back to mild length-penalized max-Jaccard if no compact orthogonal donor exists.
      - pool_2: Greedy max min-Jaccard-distance vs {Head, pool_1} with mild length penalty.
      - pool_3: Pure farthest-point max min-Jaccard-distance vs {Head, pool_1, pool_2} (boosting
                distinct wave22 struct_inv basins on near-ties within 0.03, then shortest ops).
    Handles 0, 1, 2, or 3 available donors cleanly.
    """
    seen: Set[str] = {head_prog}
    cands: List[Dict[str, Any]] = []
    idx_counter = 0

    for bname, pstr in raw_backups:
        if pstr in seen:
            continue
        seen.add(pstr)
        vr = verify_program(pz, pstr, program_json=pstr, compute_diagnostics=True)
        if not vr.valid:
            continue
        vals = replay_intermediate_values(pz.starting_values, set(pz.targets), pstr, pz.registers)
        cands.append({
            "idx": idx_counter,
            "source": bname,
            "is_w22": False,
            "is_recent_overwritten": (
                "" in bname
                or "" in bname
                or "" in bname
                or "" in bname
                or "lns_init" in bname
                or "t172_init" in bname
            ),
            "program": pstr,
            "ops": vr.length,
            "peak": vr.peak_live_regs,
            "vals": vals,
            "j_head": jaccard_dist(head_vals, vals),
        })
        idx_counter += 1

    for wname, pstr in w22_cands:
        if pstr in seen:
            continue
        seen.add(pstr)
        vr = verify_program(pz, pstr, program_json=pstr, compute_diagnostics=True)
        if not vr.valid:
            continue
        vals = replay_intermediate_values(pz.starting_values, set(pz.targets), pstr, pz.registers)
        cands.append({
            "idx": idx_counter,
            "source": wname,
            "is_w22": True,
            "is_recent_overwritten": False,
            "program": pstr,
            "ops": vr.length,
            "peak": vr.peak_live_regs,
            "vals": vals,
            "j_head": jaccard_dist(head_vals, vals),
        })
        idx_counter += 1

    if not cands:
        return []

    chosen: List[Dict[str, Any]] = []
    selected_vals: List[Set[int]] = [head_vals]
    used: Set[int] = set()

    # Pool 1: Compact orthogonal donor from store/backups + pre-LNS snapshots (or any if needed)
    backup_only = [c for c in cands if not c["is_w22"]]
    p1_base = backup_only if backup_only else cands
    compact_orth = [c for c in p1_base if c["ops"] <= head_len + 20 and c["j_head"] >= 0.45]
    if compact_orth:
        best_j = max(c["j_head"] for c in compact_orth)
        near = [c for c in compact_orth if c["j_head"] >= best_j - 0.05]
        p1 = min(near, key=lambda c: (c["ops"], -c["j_head"], c["idx"]))
    else:
        p1 = max(p1_base, key=lambda c: (c["j_head"] - 0.004 * max(0, c["ops"] - head_len), c["j_head"], -c["ops"]))
    chosen.append(p1)
    selected_vals.append(p1["vals"])
    used.add(p1["idx"])

    # Pool 2: Greedy max min-Jaccard vs {Head, P1} with mild compactness balance
    rem2 = [c for c in cands if c["idx"] not in used]
    if rem2:
        scored2 = [
            (min(jaccard_dist(c["vals"], sv) for sv in selected_vals), c["j_head"], c)
            for c in rem2
        ]
        p2 = max(
            scored2,
            key=lambda x: (x[0] - 0.004 * max(0, x[2]["ops"] - head_len), x[0], x[1], -x[2]["ops"]),
        )[2]
        chosen.append(p2)
        selected_vals.append(p2["vals"])
        used.add(p2["idx"])

    # Pool 3: Pure farthest-point max min-Jaccard vs {Head, P1, P2} (w22 struct_inv boosted on near-ties)
    rem3 = [c for c in cands if c["idx"] not in used]
    if rem3:
        scored3 = [
            (min(jaccard_dist(c["vals"], sv) for sv in selected_vals), c["j_head"], c)
            for c in rem3
        ]
        best_min_j = max(x[0] for x in scored3)
        near3 = [x for x in scored3 if x[0] >= best_min_j - 0.03]
        p3 = min(
            near3,
            key=lambda x: (0 if x[2]["is_w22"] else 1, x[2]["ops"], -x[0], -x[1]),
        )[2]
        chosen.append(p3)
        selected_vals.append(p3["vals"])
        used.add(p3["idx"])

    return chosen


def stage_cohort_and_shards() -> Dict[str, Any]:
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    staged_inputs_dir = RUN_DIR / "staged_inputs"
    staged_inputs_dir.mkdir(parents=True, exist_ok=True)

    puzzles = load_puzzles(PUZZLES_CSV)
    head_map = load_csv_map(HEAD_CSV)

    # Verify all 1,000 live Head puzzles (strictly read-only)
    head_vr: Dict[str, Any] = {}
    head_len: Dict[str, int] = {}
    head_total_ops = 0
    head_pk48_ids: List[str] = []
    for pid, prog in sorted(head_map.items()):
        vr = verify_program(puzzles[pid], prog, program_json=prog, compute_diagnostics=True)
        if not vr.valid:
            raise RuntimeError(f"Invalid current head for {pid}: {vr.error}")
        head_vr[pid] = vr
        head_len[pid] = vr.length
        head_total_ops += vr.length
        if vr.peak_live_regs >= 48:
            head_pk48_ids.append(pid)

    print(
        f"[stage] Read-only Head CSV: {len(head_map)} puzzles, total_ops={head_total_ops}, pk48={len(head_pk48_ids)}",
        flush=True,
    )

    raw_meta = json.loads(META_JSON.read_text(encoding="utf-8"))
    if isinstance(raw_meta, dict) and "puzzles" in raw_meta:
        pzs = raw_meta["puzzles"]
        meta_map = {m["id"]: m for m in pzs} if isinstance(pzs, list) else pzs
    elif isinstance(raw_meta, list):
        meta_map = {m["id"]: m for m in raw_meta}
    else:
        meta_map = raw_meta

    max_target_bits = {pid: max(t.bit_length() for t in pz.targets) for pid, pz in puzzles.items()}

    # -------------------------------------------------------------------------
    # Exact deterministic 100-puzzle gpu_100 exclusion set (concurrent GPU100)
    # -------------------------------------------------------------------------
    for req in (T172_INIT_CSV, T172_WINNERS_CSV, V60_PILOT16_CSV, V60_HARVEST100_CSV):
        if not req.is_file():
            raise FileNotFoundError(f"Missing required exclusion/tier CSV: {req}")

    t172_ids = set(load_csv_map(T172_INIT_CSV).keys())
    v60_ids = set(load_csv_map(V60_PILOT16_CSV).keys()) | set(load_csv_map(V60_HARVEST100_CSV).keys())

    gpu_t1 = sorted(
        [p for p in (v60_ids & t172_ids) if meta_map[p]["predicted_family"] == "independent" and max_target_bits[p] >= 46],
        key=lambda p: (-head_len[p], p),
    )
    gpu_t2 = sorted(
        [p for p in meta_map if meta_map[p]["predicted_family"] == "independent" and 46 <= max_target_bits[p] <= 54 and p not in set(gpu_t1)],
        key=lambda p: (0 if p in t172_ids else 1, -head_len[p], p),
    )[:50]
    gpu_100 = set(gpu_t1) | set(gpu_t2)
    if len(gpu_t1) != 50 or len(gpu_t2) != 50 or len(gpu_100) != 100:
        raise RuntimeError(f"gpu_100 size mismatch: t1={len(gpu_t1)} t2={len(gpu_t2)} union={len(gpu_100)}")

    (RUN_DIR / "gpu_100_excluded.json").write_text(
        json.dumps({"gpu_t1": gpu_t1, "gpu_t2": gpu_t2, "gpu_100_sorted": sorted(gpu_100)}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"[stage] Computed exact concurrent GPU100 exclusion set: gpu_t1={len(gpu_t1)} + gpu_t2={len(gpu_t2)} = {len(gpu_100)}", flush=True)

    # -------------------------------------------------------------------------
    # Build exact 5-tier 160-puzzle cohort strictly disjoint from gpu_100
    # -------------------------------------------------------------------------
    t172_opw = strict_op_winners(T172_INIT_CSV, T172_WINNERS_CSV)
    t171_opw = strict_op_winners(T171_INIT_CSV, T171_WINNERS_CSV)
    t173_opw = strict_op_winners(T173_INIT_CSV, T173_WINNERS_CSV)
    t170_opw = strict_op_winners(T170_INIT_CSV, T170_WINNERS_CSV)

    used_ids: Set[str] = set()
    cohort_entries: List[Tuple[str, str, str, int, List[str]]] = []

    # Tier 1 (4p): ALL non-GPU pk48 puzzles in Head 135,831
    t1_ids = sorted([p for p in head_pk48_ids if p not in gpu_100])
    for pid in t1_ids:
        used_ids.add(pid)
        srcs = []
        best_d = 0
        for tag, mp in (("wave40_gpu", t173_opw), ("wave39", t172_opw), ("wave39_gpu", t171_opw), ("wave38_gpu", t170_opw)):
            if pid in mp:
                srcs.append(f"{tag}({mp[pid]})")
                if abs(mp[pid]) > abs(best_d):
                    best_d = mp[pid]
        st = "t1_pk48_t173_new" if pid in t173_opw else "t1_pk48_existing"
        cohort_entries.append((pid, "tier1_pk48", st, best_d, srcs))

    # Tier 2 (20p): ALL non-GPU active-dropping strict op winners
    t2_ids = sorted([p for p in t172_opw if p not in gpu_100 and p not in used_ids])
    for pid in t2_ids:
        used_ids.add(pid)
        fam = meta_map[pid]["predicted_family"]
        st = f"t2_t172_{fam}"
        cohort_entries.append((pid, "tier2_t172_dropping_sm", st, t172_opw[pid], [f"wave39({t172_opw[pid]})"]))

    # Tier 3 (75p): ALL freshly shaken GPU-LNS v6.2 strict op winners
    t3_ids = sorted([p for p in t171_opw if p not in gpu_100 and p not in used_ids])
    for pid in t3_ids:
        used_ids.add(pid)
        fam = meta_map[pid]["predicted_family"]
        st = "t3_ind36_45" if (fam == "independent" and max_target_bits[pid] <= 45) else "t3_mix50_rem"
        cohort_entries.append((pid, "tier3_t171_lns_v62", st, t171_opw[pid], [f"wave39_gpu({t171_opw[pid]})"]))

    # Tier 4 (29p): ALL non-GPU freshly shaken GPU-LNS v6.2 strict op winners
    t4_ids = sorted([p for p in t173_opw if p not in gpu_100 and p not in used_ids])
    for pid in t4_ids:
        used_ids.add(pid)
        st = "t4_v60_upgrade" if pid in v60_ids else "t4_mix36_45"
        cohort_entries.append((pid, "tier4_t173_lns_v62", st, t173_opw[pid], [f"wave40_gpu({t173_opw[pid]})"]))

    # Tier 5 (32p): Top 32 non-GPU freshly shaken GPU-LNS v6.1 strict op winners by (-head_len[p], p)
    t5_cands = sorted(
        [p for p in t170_opw if p not in gpu_100 and p not in used_ids],
        key=lambda p: (-head_len[p], p),
    )
    t5_ids = t5_cands[:32]
    for pid in t5_ids:
        used_ids.add(pid)
        fam = meta_map[pid]["predicted_family"]
        st = f"t5_t170_{fam}"
        cohort_entries.append((pid, "tier5_t170_lns_v61", st, t170_opw[pid], [f"wave38_gpu({t170_opw[pid]})"]))

    cohort_id_set = {e[0] for e in cohort_entries}
    if len(t1_ids) != 4 or len(t2_ids) != 20 or len(t3_ids) != 75 or len(t4_ids) != 29 or len(t5_ids) != 32:
        raise RuntimeError(
            f"Tier count mismatch: T1={len(t1_ids)} T2={len(t2_ids)} T3={len(t3_ids)} T4={len(t4_ids)} T5={len(t5_ids)}"
        )
    if len(cohort_id_set) != TARGET_COHORT_SIZE or len(cohort_entries) != TARGET_COHORT_SIZE:
        raise RuntimeError(f"Expected {TARGET_COHORT_SIZE} unique puzzles, got {len(cohort_id_set)}")
    if len(cohort_id_set & gpu_100) != 0:
        raise RuntimeError(f"DISJOINTNESS VIOLATION: overlap with gpu_100 = {sorted(cohort_id_set & gpu_100)}")

    print(
        f"[stage] Verified 160-puzzle cohort (0 overlap with gpu_100): "
        f"T1={len(t1_ids)} ({t1_ids}), T2={len(t2_ids)}, T3={len(t3_ids)}, T4={len(t4_ids)}, T5={len(t5_ids)}",
        flush=True,
    )

    # Load ALL store/backups/overwritten_*.json + pre-LNS/pre-T172 init CSVs + wave22_struct_inv CSVs
    backup_files = [
        Path(p) for p in sorted(glob.glob(str(WORKSPACE_ROOT / "store/backups/overwritten_*.json")))
    ]
    print(f"[stage] Scanning {len(backup_files)} backup files in store/backups/overwritten_*.json...", flush=True)
    raw_backups_by_pid: Dict[str, List[Tuple[str, str]]] = defaultdict(list)
    for bf in backup_files:
        data = json.loads(bf.read_text(encoding="utf-8")).get("programs", {})
        bname = bf.name
        for pid, obj in data.items():
            if pid not in cohort_id_set:
                continue
            prog = obj["program"]
            pstr = prog if isinstance(prog, str) else json.dumps(prog, separators=(",", ":"))
            if pstr != head_map[pid]:
                raw_backups_by_pid[pid].append((bname, pstr))

    for tag, lpath in EXTRA_PRE_SNAPSHOT_DONOR_CSVS:
        if lpath.is_file():
            for pid, pstr in load_csv_map(lpath).items():
                if pid in cohort_id_set and pstr != head_map[pid]:
                    raw_backups_by_pid[pid].append((tag, pstr))

    w22_by_pid: Dict[str, List[Tuple[str, str]]] = defaultdict(list)
    if WAVE22_STRUCT_INV_DIR.is_dir():
        for wf in sorted(WAVE22_STRUCT_INV_DIR.glob("*.csv")):
            wname = f"w22:{wf.name}"
            for pid, pstr in load_csv_map(wf).items():
                if pid in cohort_id_set and pstr != head_map[pid]:
                    w22_by_pid[pid].append((wname, pstr))
    print(f"[stage] Indexed wave22 struct_inv basins for {len(w22_by_pid)} cohort puzzles.", flush=True)

    # Build 0..3 maximally diverse verified donor pools (pool_1.csv, pool_2.csv, pool_3.csv)
    new_map: Dict[str, str] = {}
    pool1_map: Dict[str, str] = {}
    pool2_map: Dict[str, str] = {}
    pool3_map: Dict[str, str] = {}
    items: List[Dict[str, Any]] = []
    w22_used_any = 0
    w22_used_p3 = 0
    recent_bk_used_any = 0
    donor_count_hist: Counter = Counter()

    for pid, tier, subtier, prev_delta, prev_sources in cohort_entries:
        pz = puzzles[pid]
        hprog = head_map[pid]
        hlen = head_vr[pid].length
        hpeak = head_vr[pid].peak_live_regs
        fam = meta_map.get(pid, {}).get("predicted_family", "unknown")
        max_b = max(t.bit_length() for t in pz.targets)
        min_b = min(t.bit_length() for t in pz.targets)
        band = bit_band(max_b)
        vh = replay_intermediate_values(pz.starting_values, set(pz.targets), hprog, pz.registers)

        donors = select_three_diverse_donors(
            pz=pz,
            head_prog=hprog,
            head_len=hlen,
            head_vals=vh,
            raw_backups=raw_backups_by_pid.get(pid, []),
            w22_cands=w22_by_pid.get(pid, []),
        )
        donor_count_hist[len(donors)] += 1

        new_map[pid] = hprog
        if len(donors) >= 1:
            pool1_map[pid] = donors[0]["program"]
        if len(donors) >= 2:
            pool2_map[pid] = donors[1]["program"]
        if len(donors) >= 3:
            pool3_map[pid] = donors[2]["program"]

        if any(d["is_w22"] for d in donors):
            w22_used_any += 1
        if len(donors) >= 3 and donors[2]["is_w22"]:
            w22_used_p3 += 1
        if any(d["is_recent_overwritten"] for d in donors):
            recent_bk_used_any += 1

        all_v = [vh] + [d["vals"] for d in donors]
        pair_js = [
            jaccard_dist(all_v[a], all_v[b])
            for a in range(len(all_v))
            for b in range(a + 1, len(all_v))
        ]

        items.append({
            "id": pid,
            "tier": tier,
            "subtier": subtier,
            "prev_delta_ops": prev_delta,
            "prev_sources": prev_sources,
            "family": fam,
            "band": band,
            "max_bits": max_b,
            "min_bits": min_b,
            "n_targets": len(pz.targets),
            "head_ops": hlen,
            "head_peak": hpeak,
            "n_donors": len(donors),
            "min_pairwise_jaccard": round(min(pair_js), 5) if pair_js else 0.0,
            "pool1_ops": donors[0]["ops"] if len(donors) >= 1 else None,
            "pool1_source": donors[0]["source"] if len(donors) >= 1 else None,
            "jaccard_p1_vs_head": round(donors[0]["j_head"], 5) if len(donors) >= 1 else 0.0,
            "pool2_ops": donors[1]["ops"] if len(donors) >= 2 else None,
            "pool2_source": donors[1]["source"] if len(donors) >= 2 else None,
            "jaccard_p2_vs_head": round(donors[1]["j_head"], 5) if len(donors) >= 2 else 0.0,
            "pool3_ops": donors[2]["ops"] if len(donors) >= 3 else None,
            "pool3_source": donors[2]["source"] if len(donors) >= 3 else None,
            "pool3_is_w22": bool(donors[2]["is_w22"]) if len(donors) >= 3 else False,
            "uses_recent_overwritten_donor": any(d["is_recent_overwritten"] for d in donors),
            "jaccard_p3_vs_head": round(donors[2]["j_head"], 5) if len(donors) >= 3 else 0.0,
        })

    tier_counts = Counter(r["tier"] for r in items)
    subtier_counts = Counter(r["subtier"] for r in items)
    fam_counts = Counter(r["family"] for r in items)
    band_counts = Counter(r["band"] for r in items)
    print(
        f"[stage] Selected {len(items)} unique puzzles: "
        f"tiers={dict(tier_counts)} subtiers={dict(subtier_counts)} "
        f"families={dict(fam_counts)} bands={dict(band_counts)} donors_hist={dict(sorted(donor_count_hist.items()))}",
        flush=True,
    )

    # Snake-balanced sharding across all 5 CPU workers (exact 32 puzzles/worker, balanced across tiers & head_ops)
    tier_order = {
        "tier1_pk48": 0,
        "tier2_t172_dropping_sm": 1,
        "tier3_t171_lns_v62": 2,
        "tier4_t173_lns_v62": 3,
        "tier5_t170_lns_v61": 4,
    }
    items.sort(key=lambda x: (tier_order[x["tier"]], -x["head_ops"], x["family"], x["id"]))
    ordered_ids = [x["id"] for x in items]

    new_head_csv = RUN_DIR / f"new_head_{len(ordered_ids)}.csv"
    pool1_csv = RUN_DIR / "pool_1.csv"
    pool2_csv = RUN_DIR / "pool_2.csv"
    pool3_csv = RUN_DIR / "pool_3.csv"
    p1_ids = [pid for pid in ordered_ids if pid in pool1_map]
    p2_ids = [pid for pid in ordered_ids if pid in pool2_map]
    p3_ids = [pid for pid in ordered_ids if pid in pool3_map]
    write_csv_map(new_head_csv, ordered_ids, new_map)
    write_csv_map(pool1_csv, p1_ids, pool1_map)
    write_csv_map(pool2_csv, p2_ids, pool2_map)
    write_csv_map(pool3_csv, p3_ids, pool3_map)

    # Verify ALL staged CSVs locally via src.verifier CLI (--allow-partial --json)
    ok_new, ver_new = run_cli_verifier(new_head_csv)
    ok_p1, ver_p1 = run_cli_verifier(pool1_csv) if p1_ids else (True, {})
    ok_p2, ver_p2 = run_cli_verifier(pool2_csv) if p2_ids else (True, {})
    ok_p3, ver_p3 = run_cli_verifier(pool3_csv) if p3_ids else (True, {})
    if not (ok_new and ok_p1 and ok_p2 and ok_p3):
        raise RuntimeError("Staged input CSV verification failed!")

    shards: List[List[Dict[str, Any]]] = [[] for _ in range(NUM_SHARDS)]
    for idx, item in enumerate(items):
        row = idx // NUM_SHARDS
        col = (idx % NUM_SHARDS) if (row % 2 == 0) else (NUM_SHARDS - 1 - (idx % NUM_SHARDS))
        shards[col].append(item)

    shard_records: List[Dict[str, Any]] = []
    extra_files: List[Tuple[Path, str]] = []

    for si in range(NUM_SHARDS):
        s_items = shards[si]
        items_55 = sorted(
            [x for x in s_items if x["band"] == "55-64b"],
            key=lambda x: (tier_order[x["tier"]], -x["head_ops"], x["id"]),
        )
        items_lt55 = sorted(
            [x for x in s_items if x["band"] != "55-64b"],
            key=lambda x: (tier_order[x["tier"]], -x["head_ops"], x["id"]),
        )
        s_ordered = items_55 + items_lt55
        s_ids = [x["id"] for x in s_ordered]

        s_new_csv = staged_inputs_dir / f"shard_{si:02d}_new.csv"
        s_p1_csv = staged_inputs_dir / f"shard_{si:02d}_p1.csv"
        s_p2_csv = staged_inputs_dir / f"shard_{si:02d}_p2.csv"
        s_p3_csv = staged_inputs_dir / f"shard_{si:02d}_p3.csv"
        write_csv_map(s_new_csv, s_ids, new_map)
        sp1_ids = [pid for pid in s_ids if pid in pool1_map]
        sp2_ids = [pid for pid in s_ids if pid in pool2_map]
        sp3_ids = [pid for pid in s_ids if pid in pool3_map]
        write_csv_map(s_p1_csv, sp1_ids, pool1_map)
        write_csv_map(s_p2_csv, sp2_ids, pool2_map)
        write_csv_map(s_p3_csv, sp3_ids, pool3_map)

        extra_files.append((s_new_csv, f"inputs/shard_{si:02d}_new.csv"))
        extra_files.append((s_p1_csv, f"inputs/shard_{si:02d}_p1.csv"))
        extra_files.append((s_p2_csv, f"inputs/shard_{si:02d}_p2.csv"))
        extra_files.append((s_p3_csv, f"inputs/shard_{si:02d}_p3.csv"))

        s_plan = {
            "shard_index": si,
            "worker_slug": WORKER_SLUGS[si],
            "n_puzzles": len(s_ordered),
            "n_55_64b": len(items_55),
            "n_lt55": len(items_lt55),
            "band_counts": dict(Counter(x["band"] for x in s_ordered)),
            "tier_counts": dict(Counter(x["tier"] for x in s_ordered)),
            "family_counts": dict(Counter(x["family"] for x in s_ordered)),
            "n_pk48": sum(1 for x in s_ordered if x["head_peak"] >= 48),
            "head_ops_sum": sum(x["head_ops"] for x in s_ordered),
            "n_p1_donors": len(sp1_ids),
            "n_p2_donors": len(sp2_ids),
            "n_p3_donors": len(sp3_ids),
            "ordered_ids": s_ids,
            "ids_55_64b": [x["id"] for x in items_55],
            "ids_lt55": [x["id"] for x in items_lt55],
            "items": s_ordered,
        }
        s_plan_path = staged_inputs_dir / f"shard_{si:02d}_plan.json"
        s_plan_path.write_text(json.dumps(s_plan, indent=2) + "\n", encoding="utf-8")
        extra_files.append((s_plan_path, f"inputs/shard_{si:02d}_plan.json"))
        shard_records.append(s_plan)

        est_min = round(len(s_ordered) * SEC_PER_PUZZLE / 60.0, 1)
        print(
            f"[shard {si}] {WORKER_SLUGS[si]}: n={len(s_ordered)} (~{est_min}m) "
            f"(bands={s_plan['band_counts']}, tiers={s_plan['tier_counts']}, "
            f"pk48={s_plan['n_pk48']}, pools={len(sp1_ids)}/{len(sp2_ids)}/{len(sp3_ids)}, "
            f"head_ops={s_plan['head_ops_sum']})",
            flush=True,
        )

    mean_j_p1 = round(sum(x["jaccard_p1_vs_head"] for x in items if x["pool1_ops"] is not None) / max(1, len(p1_ids)), 5)
    mean_j_p2 = round(sum(x["jaccard_p2_vs_head"] for x in items if x["pool2_ops"] is not None) / max(1, len(p2_ids)), 5)
    mean_j_p3 = round(sum(x["jaccard_p3_vs_head"] for x in items if x["pool3_ops"] is not None) / max(1, len(p3_ids)), 5)
    mean_min_pair_j = round(sum(x["min_pairwise_jaccard"] for x in items) / len(items), 5)
    mean_p1_over = round(sum(x["pool1_ops"] - x["head_ops"] for x in items if x["pool1_ops"] is not None) / max(1, len(p1_ids)), 2)
    mean_p2_over = round(sum(x["pool2_ops"] - x["head_ops"] for x in items if x["pool2_ops"] is not None) / max(1, len(p2_ids)), 2)
    mean_p3_over = round(sum(x["pool3_ops"] - x["head_ops"] for x in items if x["pool3_ops"] is not None) / max(1, len(p3_ids)), 2)

    plan_summary = {
        "batch_id": BATCH_ID,
        "head_csv": str(HEAD_CSV),
        "head_total_ops_1000": head_total_ops,
        "head_pk48_1000": len(head_pk48_ids),
        "gpu_100_excluded_count": len(gpu_100),
        "overlap_with_gpu_100": len(cohort_id_set & gpu_100),
        "cohort_size": len(items),
        "tier_counts": dict(tier_counts),
        "subtier_counts": dict(subtier_counts),
        "family_counts": dict(fam_counts),
        "band_counts": dict(band_counts),
        "donor_count_hist": dict(sorted(donor_count_hist.items())),
        "cohort_head_ops": sum(x["head_ops"] for x in items),
        "cohort_pk48_count": sum(1 for x in items if x["head_peak"] >= 48),
        "cohort_pk48_ids": [x["id"] for x in items if x["head_peak"] >= 48],
        "pool1_donors": len(p1_ids),
        "pool2_donors": len(p2_ids),
        "pool3_donors": len(p3_ids),
        "w22_donors_used_any": w22_used_any,
        "w22_donors_used_pool3": w22_used_p3,
        "recent_overwritten_donors_used_any": recent_bk_used_any,
        "mean_jaccard_p1_vs_head": mean_j_p1,
        "mean_jaccard_p2_vs_head": mean_j_p2,
        "mean_jaccard_p3_vs_head": mean_j_p3,
        "mean_min_pairwise_jaccard": mean_min_pair_j,
        "mean_ops_overhead_p1": mean_p1_over,
        "mean_ops_overhead_p2": mean_p2_over,
        "mean_ops_overhead_p3": mean_p3_over,
        "base_seed": BASE_SEED,
        "sec_per_puzzle": SEC_PER_PUZZLE,
        "islands_per_puzzle": ISLANDS_PER_PUZZLE,
        "threads": THREADS,
        "chunk_size": CHUNK_SIZE,
        "new_head_verified": ver_new,
        "pool1_verified": ver_p1,
        "pool2_verified": ver_p2,
        "pool3_verified": ver_p3,
        "shards": shard_records,
    }
    (RUN_DIR / "shard_plan.json").write_text(json.dumps(plan_summary, indent=2) + "\n", encoding="utf-8")
    print(
        f"[stage] Done: cohort={len(items)} (gpu100_overlap=0) head_ops={plan_summary['cohort_head_ops']} "
        f"pk48={plan_summary['cohort_pk48_count']}, "
        f"donors={len(p1_ids)}/{len(p2_ids)}/{len(p3_ids)} "
        f"(w22_any={w22_used_any}, w22_p3={w22_used_p3}, recent_overwritten={recent_bk_used_any}), "
        f"mean_j=(p1={mean_j_p1:.4f}, p2={mean_j_p2:.4f}, p3={mean_j_p3:.4f}, min_pair={mean_min_pair_j:.4f}), "
        f"mean_ops_overhead=(+{mean_p1_over:.1f}, +{mean_p2_over:.1f}, +{mean_p3_over:.1f})",
        flush=True,
    )
    return {
        "plan": plan_summary,
        "extra_files": extra_files,
        "items": items,
    }


WORKER_RUNNER_SRC = r'''#!/usr/bin/env python3
"""Remote Kaggle 4-core CPU worker for Wave 41 Track A (225s/pz triwalk_v9 + 3-Parent Reverse-Memetic
on 160 disjoint high-yield puzzles: 4 non-GPU pk48 + 20 dropping SM + 75 LNS +
29 LNS + 32 top LNS).

Runs on private Kaggle 4-core CPU (0.000h GPU):
  Step 0: Compile cpp/triwalk_v9/triwalk_cli.cpp with:
          g++ -O3 -std=c++20 -march=native -fopenmp -pthread -Wall -Wextra -Wpedantic -Werror
  Step 1: Run triwalk_v9 (--threads 4 --islands 4 --seconds-per-puzzle 225 --seed 410160+offset
          --no-cold-island --soft-reg-cap 52 --init shard_new.csv
          [--pool-csvs shard_p1.csv,shard_p2.csv,shard_p3.csv])
          in chunks of <=4 puzzles (55-64b first with --no-17e, then <55b with 17e enabled).
  Step 2: After EVERY chunk (<=4 puzzles, ~15 min), verify every candidate via src.verifier.verify_program,
          merge monotonically by (length, peak_live_regs), and write rolling checkpoints to
          /kaggle/working/shard_XX_best.csv, shard_XX_raw.csv, and shard_XX_memetic_summary.json.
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

BASE_SEED = 410160
SEC_PER_PUZZLE = 225
ISLANDS = 4
THREADS = 4
CHUNK_SIZE = 4
WALL_GUARD_SEC = 12600  # 3.5h soft guard (expected wall: ~2.0h for 32 puzzles)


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


def main() -> int:
    t_all = time.perf_counter()
    if len(sys.argv) < 2:
        print("Usage: wave41_tw9_freshlns160_worker.py <shard_spec.json>", file=sys.stderr)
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
    p3_csv = work_dir / f"inputs/shard_{shard_idx:02d}_p3.csv"
    new_map = load_csv_map(new_csv)
    p1_map = load_csv_map(p1_csv)
    p2_map = load_csv_map(p2_csv)
    p3_map = load_csv_map(p3_csv)

    pool_paths = []
    if p1_map:
        pool_paths.append(str(p1_csv))
    if p2_map:
        pool_paths.append(str(p2_csv))
    if p3_map:
        pool_paths.append(str(p3_csv))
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
    # Step 0: Remote compilation of cpp/triwalk_v9/triwalk_cli.cpp (0 warnings!)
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
    # Step 1: Chunked deep triwalk_v9 (225s/pz, 4 parallel islands, checkpoints every <=4 puzzles)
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

    best_map: dict[str, str] = {pid: new_map[pid] for pid in ordered_ids}
    best_vr = {pid: init_vr[pid] for pid in ordered_ids}
    raw_map: dict[str, str] = {}
    chunk_records: list[dict] = []
    agg_stats = {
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
    invalid_blocked = 0
    regressed_blocked = 0
    any_error = False

    for ci, (band, c_ids, extra_flags) in enumerate(chunk_jobs):
        elapsed_now = time.perf_counter() - t_all
        if elapsed_now > WALL_GUARD_SEC:
            print(f"[GUARD s{shard_idx:02d}] Elapsed {elapsed_now:.1f}s > {WALL_GUARD_SEC}s before chunk {ci}; stopping cleanly.", flush=True)
            break

        c_work = work_dir / f"chunk_{ci:02d}_dir"
        c_work.mkdir(parents=True, exist_ok=True)
        c_raw = work_dir / f"chunk_{ci:02d}_raw.csv"
        c_ids_json = work_dir / f"chunk_{ci:02d}_ids.json"
        c_ids_json.write_text(
            json.dumps([{"id": pid, "family": item_by_id[pid]["family"]} for pid in c_ids], indent=2) + "\n",
            encoding="utf-8",
        )
        c_seed = BASE_SEED + shard_idx * 10000 + ci * 100
        c_timeout = int(len(c_ids) * SEC_PER_PUZZLE * 1.45 + 300)

        cmd = [
            str(v9_bin),
            "--puzzles", str(puzzles_csv),
            "--init", str(new_csv),
        ]
        if pool_csvs_arg:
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
            f"[Chunk {ci+1}/{len(chunk_jobs)} s{shard_idx:02d}] band={band} n={len(c_ids)} "
            f"ids={c_ids} sec/p={SEC_PER_PUZZLE} islands={ISLANDS} pools={len(pool_paths)} elapsed={elapsed_now:.1f}s",
            flush=True,
        )
        rc, to, dt, out, err = run_subproc(cmd, work_dir, env, timeout_sec=c_timeout)
        (output_dir / f"shard_{shard_idx:02d}_chunk_{ci:02d}.log").write_text(
            f"$ {' '.join(cmd)}\nrc={rc} timed_out={to} elapsed={dt}s\n\n=== STDOUT ===\n{out}\n\n=== STDERR ===\n{err}\n",
            encoding="utf-8",
        )
        if rc != 0 or to:
            any_error = True

        c_cand, c_sum = harvest_chunk(c_raw, c_work, c_ids)
        if c_sum is not None:
            (output_dir / f"shard_{shard_idx:02d}_chunk_{ci:02d}_summary.json").write_text(
                json.dumps(c_sum, indent=2) + "\n", encoding="utf-8",
            )
            for k in agg_stats:
                agg_stats[k] += int(c_sum.get(k, 0) or 0)

        c_ops_saved = 0
        c_ops_wins = 0
        c_peak_only_wins = 0
        for pid in c_ids:
            if pid not in c_cand:
                continue
            pstr = c_cand[pid]
            raw_map[pid] = pstr
            cvr = verify_program(puzzles[pid], pstr, program_json=pstr, compute_diagnostics=True)
            if not cvr.valid:
                invalid_blocked += 1
                continue
            ivr = best_vr[pid]
            if cvr.length < ivr.length:
                c_ops_saved += (ivr.length - cvr.length)
                c_ops_wins += 1
                best_map[pid] = pstr
                best_vr[pid] = cvr
            elif cvr.length == ivr.length and cvr.peak_live_regs < ivr.peak_live_regs:
                c_peak_only_wins += 1
                best_map[pid] = pstr
                best_vr[pid] = cvr
            elif cvr.length > ivr.length or (cvr.length == ivr.length and cvr.peak_live_regs > ivr.peak_live_regs):
                regressed_blocked += 1

        chunk_rec = {
            "chunk_index": ci,
            "band": band,
            "ids": c_ids,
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
            "peak48_decomp_accepts": int(c_sum.get("peak48_decomp_accepts", 0)) if c_sum else 0,
            "moves_per_sec_per_thread": c_sum.get("moves_per_sec_per_thread") if c_sum else None,
        }
        chunk_records.append(chunk_rec)

        # Rolling verified monotone checkpoint after EVERY chunk (<=4 puzzles)
        write_csv_map(output_dir / f"shard_{shard_idx:02d}_best.csv", ordered_ids, best_map)
        write_csv_map(output_dir / f"shard_{shard_idx:02d}_raw.csv", [pid for pid in ordered_ids if pid in raw_map], raw_map)

        tot_init_ops = sum(init_vr[pid].length for pid in ordered_ids)
        tot_best_ops = sum(best_vr[pid].length for pid in ordered_ids)
        tot_init_pk48 = sum(1 for pid in ordered_ids if init_vr[pid].peak_live_regs >= 48)
        tot_best_pk48 = sum(1 for pid in ordered_ids if best_vr[pid].peak_live_regs >= 48)
        summary_obj = {
            "shard_index": shard_idx,
            "worker_slug": plan["worker_slug"],
            "n_puzzles": len(ordered_ids),
            "completed_chunks": len(chunk_records),
            "total_chunks": len(chunk_jobs),
            "completed_puzzles": len(raw_map),
            "init_ops": tot_init_ops,
            "best_ops": tot_best_ops,
            "delta_ops": tot_best_ops - tot_init_ops,
            "init_pk48": tot_init_pk48,
            "best_pk48": tot_best_pk48,
            "invalid_blocked": invalid_blocked,
            "regressed_blocked": regressed_blocked,
            "wall_sec": round(time.perf_counter() - t_all, 2),
            "agg_move_stats": agg_stats,
            "chunks": chunk_records,
            "per_puzzle": [
                {
                    "id": pid,
                    "tier": item_by_id[pid]["tier"],
                    "subtier": item_by_id[pid]["subtier"],
                    "band": item_by_id[pid]["band"],
                    "family": item_by_id[pid]["family"],
                    "init_ops": init_vr[pid].length,
                    "best_ops": best_vr[pid].length,
                    "delta_ops": best_vr[pid].length - init_vr[pid].length,
                    "init_peak": init_vr[pid].peak_live_regs,
                    "best_peak": best_vr[pid].peak_live_regs,
                    "completed": pid in raw_map,
                }
                for pid in ordered_ids
            ],
        }
        (output_dir / f"shard_{shard_idx:02d}_memetic_summary.json").write_text(
            json.dumps(summary_obj, indent=2) + "\n", encoding="utf-8",
        )
        print(
            f"[CKPT s{shard_idx:02d} {ci+1}/{len(chunk_jobs)}] rc={rc} dt={dt}s "
            f"chunk_saved=-{c_ops_saved} (ops_w={c_ops_wins}, pk_w={c_peak_only_wins}) "
            f"cum_delta={tot_best_ops - tot_init_ops:+d} pk48={tot_init_pk48}->{tot_best_pk48} "
            f"mem_imp={agg_stats['memetic_improves']}(won={agg_stats['memetic_won']})",
            flush=True,
        )

    print(
        f"[DONE s{shard_idx:02d}] completed={len(raw_map)}/{len(ordered_ids)} "
        f"delta={sum(best_vr[p].length - init_vr[p].length for p in ordered_ids):+d} "
        f"pk48={sum(1 for p in ordered_ids if init_vr[p].peak_live_regs >= 48)}->"
        f"{sum(1 for p in ordered_ids if best_vr[p].peak_live_regs >= 48)} "
        f"wall={round(time.perf_counter() - t_all, 2)}s",
        flush=True,
    )
    return 0 if not any_error else 1


if __name__ == "__main__":
    raise SystemExit(main())
'''


def package_dataset(username: str, extra_files: List[Tuple[Path, str]]) -> str:
    runner_path = RUN_DIR / "wave41_tw9_freshlns160_worker.py"
    runner_path.write_text(WORKER_RUNNER_SRC, encoding="utf-8")
    all_extra = list(extra_files) + [(runner_path, "runners/wave41_tw9_freshlns160_worker.py")]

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


def render_workers(username: str, dataset_ref: str, plan: Dict[str, Any]) -> Dict[str, Any]:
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
            "time_budget_sec": 14400,  # 4.0h wrapper timeout (> ~2.0h expected, > 3.5h inner guard)
            "competition_slug": COMPETITION_SLUG,
            "dataset_ref": dataset_ref,
            "puzzle_ids": ss["ordered_ids"],
            "build_cmd": "true",
            "run_cmd": "python3 {work_dir}/runners/wave41_tw9_freshlns160_worker.py {shard_spec}",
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
        "workers": workers,
    }
    (RUN_DIR / "batch_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def verify_outputs() -> int:
    manifest = json.loads((RUN_DIR / "batch_manifest.json").read_text(encoding="utf-8"))
    plan = json.loads((RUN_DIR / "shard_plan.json").read_text(encoding="utf-8"))
    puzzles = load_puzzles(PUZZLES_CSV)
    head_map = load_csv_map(HEAD_CSV)
    p1_map = load_csv_map(RUN_DIR / "pool_1.csv")
    p2_map = load_csv_map(RUN_DIR / "pool_2.csv")
    p3_map = load_csv_map(RUN_DIR / "pool_3.csv")

    item_by_id: Dict[str, Dict[str, Any]] = {}
    ordered_ids: List[str] = []
    for ss in plan["shards"]:
        for it in ss["items"]:
            item_by_id[it["id"]] = it
            ordered_ids.append(it["id"])
    ordered_ids = sorted(ordered_ids)

    merged_best_cand: Dict[str, str] = {}
    merged_raw_cand: Dict[str, str] = {}
    shard_summaries: List[Dict[str, Any]] = []
    agg_moves: Counter = Counter()

    for w in manifest["workers"]:
        si = int(w["shard_index"])
        dest = Path(w["pulled_dir"])
        bmap = load_csv_map(dest / f"shard_{si:02d}_best.csv")
        rmap = load_csv_map(dest / f"shard_{si:02d}_raw.csv")
        merged_best_cand.update(bmap)
        merged_raw_cand.update(rmap)
        sp = dest / f"shard_{si:02d}_memetic_summary.json"
        if sp.is_file():
            sobj = json.loads(sp.read_text(encoding="utf-8"))
            shard_summaries.append(sobj)
            for k, v in sobj.get("agg_move_stats", {}).items():
                agg_moves[k] += int(v or 0)

    # Strict local verification & monotone comparison against latest live Head CSV (READ-ONLY)
    winners_map: Dict[str, str] = {}
    full_merged_map: Dict[str, str] = {}
    rows_analysis: List[Dict[str, Any]] = []

    tot_head_ops = 0
    tot_after_ops = 0
    wins_ops_cnt = 0
    wins_peak_only_cnt = 0
    ties_cnt = 0
    missing_cnt = 0
    invalid_cnt = 0

    head_pk48_ids: List[str] = []
    after_pk48_ids: List[str] = []
    pk48_cleared_ids: List[str] = []
    pk48_introduced_ids: List[str] = []

    def empty_bucket() -> Dict[str, int]:
        return {
            "n": 0,
            "head_ops": 0,
            "after_ops": 0,
            "ops_wins": 0,
            "peak_only_wins": 0,
            "ops_saved": 0,
            "head_pk48": 0,
            "after_pk48": 0,
            "pk48_cleared": 0,
            "pk48_introduced": 0,
        }

    by_tier: Dict[str, Dict[str, int]] = defaultdict(empty_bucket)
    by_subtier: Dict[str, Dict[str, int]] = defaultdict(empty_bucket)
    by_band: Dict[str, Dict[str, int]] = defaultdict(empty_bucket)
    by_family: Dict[str, Dict[str, int]] = defaultdict(empty_bucket)
    by_tier_fam: Dict[str, Dict[str, int]] = defaultdict(empty_bucket)
    by_fam_band: Dict[str, Dict[str, int]] = defaultdict(empty_bucket)

    for pid in ordered_ids:
        pz = puzzles[pid]
        hprog = head_map[pid]
        vr_h = verify_program(pz, hprog, program_json=hprog, compute_diagnostics=True)
        if not vr_h.valid:
            raise RuntimeError(f"Head invalid on {pid}: {vr_h.error}")
        tot_head_ops += vr_h.length
        if vr_h.peak_live_regs >= 48:
            head_pk48_ids.append(pid)

        meta = item_by_id[pid]
        tier = meta["tier"]
        subtier = meta["subtier"]
        band = meta["band"]
        fam = meta["family"]
        tf = f"{tier}__{fam}"
        fb = f"{fam}_{band}"

        buckets = (
            (by_tier, tier),
            (by_subtier, subtier),
            (by_band, band),
            (by_family, fam),
            (by_tier_fam, tf),
            (by_fam_band, fb),
        )
        for bdict, key in buckets:
            bdict[key]["n"] += 1
            bdict[key]["head_ops"] += vr_h.length
            if vr_h.peak_live_regs >= 48:
                bdict[key]["head_pk48"] += 1

        best_prog = hprog
        best_vr = vr_h
        cand_seen = False
        for csrc in (merged_best_cand, merged_raw_cand):
            if pid not in csrc:
                continue
            cand_seen = True
            cp = csrc[pid]
            vr_c = verify_program(pz, cp, program_json=cp, compute_diagnostics=True)
            if not vr_c.valid:
                invalid_cnt += 1
                continue
            if (vr_c.length, vr_c.peak_live_regs) < (best_vr.length, best_vr.peak_live_regs):
                best_prog = cp
                best_vr = vr_c

        if not cand_seen:
            missing_cnt += 1

        full_merged_map[pid] = best_prog
        tot_after_ops += best_vr.length
        for bdict, key in buckets:
            bdict[key]["after_ops"] += best_vr.length
            if best_vr.peak_live_regs >= 48:
                bdict[key]["after_pk48"] += 1

        if best_vr.peak_live_regs >= 48:
            after_pk48_ids.append(pid)

        if vr_h.peak_live_regs >= 48 and best_vr.peak_live_regs < 48:
            pk48_cleared_ids.append(pid)
            for bdict, key in buckets:
                bdict[key]["pk48_cleared"] += 1
        elif vr_h.peak_live_regs < 48 and best_vr.peak_live_regs >= 48:
            pk48_introduced_ids.append(pid)
            for bdict, key in buckets:
                bdict[key]["pk48_introduced"] += 1

        delta_ops = best_vr.length - vr_h.length
        delta_peak = best_vr.peak_live_regs - vr_h.peak_live_regs
        status = "tie"
        if delta_ops < 0:
            wins_ops_cnt += 1
            winners_map[pid] = best_prog
            for bdict, key in buckets:
                bdict[key]["ops_wins"] += 1
                bdict[key]["ops_saved"] += -delta_ops
            status = "ops_win"
        elif delta_ops == 0 and delta_peak < 0:
            wins_peak_only_cnt += 1
            winners_map[pid] = best_prog
            for bdict, key in buckets:
                bdict[key]["peak_only_wins"] += 1
            status = "peak_win"
        else:
            ties_cnt += 1

        j_vs_head = 0.0
        j_vs_p1 = meta["jaccard_p1_vs_head"]
        j_vs_p2 = meta["jaccard_p2_vs_head"]
        j_vs_p3 = meta["jaccard_p3_vs_head"]
        if pid in winners_map:
            vs_w = replay_intermediate_values(pz.starting_values, set(pz.targets), best_prog, pz.registers)
            vs_h = replay_intermediate_values(pz.starting_values, set(pz.targets), hprog, pz.registers)
            j_vs_head = round(jaccard_dist(vs_w, vs_h), 5)
            if pid in p1_map:
                j_vs_p1 = round(jaccard_dist(vs_w, replay_intermediate_values(pz.starting_values, set(pz.targets), p1_map[pid], pz.registers)), 5)
            if pid in p2_map:
                j_vs_p2 = round(jaccard_dist(vs_w, replay_intermediate_values(pz.starting_values, set(pz.targets), p2_map[pid], pz.registers)), 5)
            if pid in p3_map:
                j_vs_p3 = round(jaccard_dist(vs_w, replay_intermediate_values(pz.starting_values, set(pz.targets), p3_map[pid], pz.registers)), 5)

        rows_analysis.append({
            "id": pid,
            "tier": tier,
            "subtier": subtier,
            "prev_delta_ops": meta.get("prev_delta_ops", 0),
            "prev_sources": meta.get("prev_sources", []),
            "band": band,
            "family": fam,
            "max_bits": meta["max_bits"],
            "n_targets": meta["n_targets"],
            "n_donors": meta["n_donors"],
            "pool3_is_w22": meta.get("pool3_is_w22", False),
            "uses_recent_overwritten_donor": meta.get("uses_recent_overwritten_donor", False),
            "head_ops": vr_h.length,
            "after_ops": best_vr.length,
            "delta_ops": delta_ops,
            "head_peak": vr_h.peak_live_regs,
            "after_peak": best_vr.peak_live_regs,
            "delta_peak": delta_peak,
            "status": status,
            "jaccard_vs_head": j_vs_head,
            "jaccard_vs_p1": j_vs_p1,
            "jaccard_vs_p2": j_vs_p2,
            "jaccard_vs_p3": j_vs_p3,
        })

    winners_ids = [
        r["id"]
        for r in sorted(rows_analysis, key=lambda x: (x["delta_ops"], x["delta_peak"], x["id"]))
        if r["id"] in winners_map
    ]
    winners_csv = RUN_DIR / "winners_tw9_freshlns160.csv"
    full_csv = RUN_DIR / f"merged_all{len(ordered_ids)}_verified.csv"
    write_csv_map(winners_csv, winners_ids, winners_map)
    write_csv_map(full_csv, ordered_ids, full_merged_map)

    ok_full, ver_full = run_cli_verifier(full_csv)
    if winners_ids:
        ok_win, ver_win = run_cli_verifier(winners_csv)
    else:
        ok_win, ver_win = True, {"valid_count": 0, "expected_count": 0, "total_score": 0, "error_count": 0}

    if not (ok_full and ok_win):
        raise RuntimeError("Local CLI verification FAILED on merged/winners CSV!")

    head_total_1000 = sum(len(json.loads(v)) for v in head_map.values())
    head_pk48_1000 = sum(
        1 for pid, p in head_map.items()
        if verify_program(puzzles[pid], p, program_json=p, compute_diagnostics=True).peak_live_regs >= 48
    )
    ops_saved_total = tot_head_ops - tot_after_ops
    projected_head_1000 = head_total_1000 - ops_saved_total
    projected_pk48_1000 = head_pk48_1000 + (len(after_pk48_ids) - len(head_pk48_ids))

    analysis = {
        "batch_id": BATCH_ID,
        "cohort_size": len(ordered_ids),
        "completed_shards": len(shard_summaries),
        "missing_puzzles": missing_cnt,
        "invalid_candidates_blocked": invalid_cnt,
        "head_total_ops_1000": head_total_1000,
        "projected_head_ops_1000": projected_head_1000,
        "head_pk48_1000": head_pk48_1000,
        "projected_pk48_1000": projected_pk48_1000,
        "cohort_head_ops": tot_head_ops,
        "cohort_after_ops": tot_after_ops,
        "total_ops_saved": ops_saved_total,
        "wins_ops": wins_ops_cnt,
        "wins_peak_only": wins_peak_only_cnt,
        "total_strict_winners": len(winners_ids),
        "ties": ties_cnt,
        "head_pk48_count": len(head_pk48_ids),
        "head_pk48_ids": head_pk48_ids,
        "after_pk48_count": len(after_pk48_ids),
        "after_pk48_ids": after_pk48_ids,
        "pk48_cleared_ids": pk48_cleared_ids,
        "pk48_introduced_ids": pk48_introduced_ids,
        "pk48_net_delta": len(after_pk48_ids) - len(head_pk48_ids),
        "by_tier": dict(by_tier),
        "by_subtier": dict(by_subtier),
        "by_band": dict(by_band),
        "by_family": dict(by_family),
        "by_tier_fam": dict(by_tier_fam),
        "by_fam_band": dict(by_fam_band),
        "agg_move_stats": dict(agg_moves),
        "shard_wall_secs": {s["worker_slug"]: s.get("wall_sec") for s in shard_summaries},
        "shard_summaries": [
            {
                "shard_index": s["shard_index"],
                "worker_slug": s["worker_slug"],
                "n_puzzles": s["n_puzzles"],
                "completed_puzzles": s["completed_puzzles"],
                "delta_ops": s["delta_ops"],
                "init_pk48": s["init_pk48"],
                "best_pk48": s["best_pk48"],
                "wall_sec": s["wall_sec"],
                "memetic_offspring": s.get("agg_move_stats", {}).get("memetic_offspring", 0),
                "memetic_accepts": s.get("agg_move_stats", {}).get("memetic_accepts", 0),
                "memetic_improves": s.get("agg_move_stats", {}).get("memetic_improves", 0),
                "memetic_won": s.get("agg_move_stats", {}).get("memetic_won", 0),
                "peak48_decomp_accepts": s.get("agg_move_stats", {}).get("peak48_decomp_accepts", 0),
            }
            for s in sorted(shard_summaries, key=lambda x: x["shard_index"])
        ],
        "winners_csv": str(winners_csv),
        "full_csv": str(full_csv),
        "winners_cli_verifier": ver_win,
        "full_cli_verifier": ver_full,
        "top_ops_wins": sorted([r for r in rows_analysis if r["delta_ops"] < 0], key=lambda x: (x["delta_ops"], x["delta_peak"], x["id"])),
        "peak_only_wins": [r for r in rows_analysis if r["status"] == "peak_win"],
        "pk48_rows": [r for r in rows_analysis if r["head_peak"] >= 48 or r["after_peak"] >= 48],
        "per_puzzle": rows_analysis,
    }
    (RUN_DIR / "local_analysis.json").write_text(json.dumps(analysis, indent=2) + "\n", encoding="utf-8")

    print("\n=== WAVE 41 TRACK A LOCAL VERIFICATION SUMMARY ===", flush=True)
    print(f"Cohort: {len(ordered_ids)} puzzles (missing={missing_cnt}, invalid_blocked={invalid_cnt})", flush=True)
    print(f"Ops saved: -{ops_saved_total} ({tot_head_ops} -> {tot_after_ops}) | Projected Head: {head_total_1000} -> {projected_head_1000}", flush=True)
    print(f"Strict winners: {len(winners_ids)} (ops_wins={wins_ops_cnt}, peak_only_wins={wins_peak_only_cnt}, ties={ties_cnt})", flush=True)
    print(f"pk48 (cohort): {len(head_pk48_ids)} -> {len(after_pk48_ids)} (cleared={len(pk48_cleared_ids)}, introduced={len(pk48_introduced_ids)}) | 1000-Head pk48: {head_pk48_1000} -> {projected_pk48_1000}", flush=True)
    print(f"By tier: {json.dumps(dict(by_tier))}", flush=True)
    print(f"By subtier: {json.dumps(dict(by_subtier))}", flush=True)
    print(f"By family: {json.dumps(dict(by_family))}", flush=True)
    print(f"By band: {json.dumps(dict(by_band))}", flush=True)
    print(f"Memetic stats: offspring={agg_moves['memetic_offspring']} accepts={agg_moves['memetic_accepts']} improves={agg_moves['memetic_improves']} won={agg_moves['memetic_won']} pk48_decomp={agg_moves['peak48_decomp_accepts']}", flush=True)
    print(f"Winners CSV: {winners_csv}", flush=True)
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("stage", "verify"))
    args = parser.parse_args()
    if args.action == "stage":
        info = stage_cohort_and_shards()
        dataset_ref = package_dataset(OWNER, info["extra_files"])
        render_workers(OWNER, dataset_ref, info["plan"])
    else:
        raise SystemExit(verify_outputs())
