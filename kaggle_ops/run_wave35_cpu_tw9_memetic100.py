"""wave35 cpu tw9 memetic100: prepare private worker files or verify existing outputs."""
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
from typing import Any, Dict, List, Optional, Set, Tuple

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

BATCH_ID = "wave35_cpu_tw9_memetic100"
DATASET_SLUG = dataset(BATCH_ID)
DATASET_TITLE = "Santa 2026 Wave35 CPU TW9 Memetic100"

WORKER_SLUGS: Tuple[str, ...] = (
    worker(1),
    worker(2),
    worker(3),
    worker(4),
    worker(5),
)
NUM_SHARDS = len(WORKER_SLUGS)
TARGET_COHORT_SIZE = 100
BASE_SEED = 350137
SEC_PER_PUZZLE = 360
ISLANDS_PER_PUZZLE = 4
THREADS = 4
CHUNK_SIZE = 4

RUN_DIR = WORKSPACE_ROOT / "runs" / BATCH_ID
GEN_DIR = DEFAULT_GENERATED_DIR / BATCH_ID
HEAD_CSV = WORKSPACE_ROOT / "submissions" / "cleanroom_wave8_current.csv"
PUZZLES_CSV = WORKSPACE_ROOT / "data" / "puzzles.csv"
META_JSON = WORKSPACE_ROOT / "benchmarks" / "scored_metadata.json"

EXCL_WAVE33_CSV = WORKSPACE_ROOT / "runs/wave33_cpu_tw9_memetic80/new_head_80.csv"
EXCL_WAVE34_CSV = WORKSPACE_ROOT / "runs/wave34_cpu_tw9_mixed100/new_head_100.csv"
WAVE33_ANALYSIS_JSON = WORKSPACE_ROOT / "runs/wave33_cpu_tw9_memetic80/local_analysis.json"
WAVE34_ANALYSIS_JSON = WORKSPACE_ROOT / "runs/wave34_cpu_tw9_mixed100/local_analysis.json"
WAVE34_GPU_WINNERS_CSV = WORKSPACE_ROOT / "runs/wave34_regbeam_v5_5_pilot10/winners_v5_5_pilot10.csv"
WAVE34_GPU_EXPLICIT_IDS = ("scored_0069", "scored_0321", "scored_0051")

TIER1_WINNER_SOURCES: List[Tuple[str, Path]] = [
    ("w30_mix5564", WORKSPACE_ROOT / "runs/wave30_regbeam_mix5564/winners_mix5564.csv"),
    ("w30_mix3654", WORKSPACE_ROOT / "runs/wave30_regbeam_v4_mix3654/winners_v4_mix3654.csv"),
    ("w30_shmulmix12", WORKSPACE_ROOT / "runs/wave30_regbeam_v4_shmulmix12/winners_v4_shmulmix12.csv"),
    ("w31_ind60_mix14", WORKSPACE_ROOT / "runs/wave31_regbeam_v5_ind60_mix14/winners_v5_ind60_mix14.csv"),
]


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


def jaccard_dist(a: Set[int], b: Set[int]) -> float:
    u = a | b
    if not u:
        return 0.0
    return 1.0 - (len(a & b) / len(u))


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


def is_pre_wave30_backup(bname: str) -> bool:
    """An overwritten_<TS>_<tag>.json file stores the program that existed BEFORE <tag> overwrote it.
    Therefore any file dated before 20261222T220000 (including wave30_regbeam_* backups that hold the
    pre-Wave-30 Head) represents a genuine pre-Wave-30 solution."""
    ts = bname[len("overwritten_"):len("overwritten_") + 15]
    return ts <= "20261222T215959"


def select_three_diverse_donors(
    pz: Any,
    head_prog: str,
    head_len: int,
    head_vals: Set[int],
    raw_backups: List[Tuple[str, str]],
) -> List[Dict[str, Any]]:
    """Select up to 3 maximally diverse valid historical backups for a puzzle:
      - pool_1: Pre-Wave-30 orthogonal donor (preferring compact pre-Wave-30 Head right before Wave 30,
                with high Jaccard distance vs current Head).
      - pool_2: Mid-wave distinct donor (preferring Wave 30+ / mid-chronology compact backup distinct
                from Head and pool_1).
      - pool_3: Most-disjoint remaining valid backup maximizing min Jaccard distance vs {Head, pool_1, pool_2}.
    """
    # Deduplicate chronologically while verifying validity
    seen: Set[str] = {head_prog}
    cands: List[Dict[str, Any]] = []
    for idx, (bname, pstr) in enumerate(raw_backups):
        if pstr in seen:
            continue
        seen.add(pstr)
        vr = verify_program(pz, pstr, program_json=pstr, compute_diagnostics=True)
        if not vr.valid:
            continue
        vals = replay_intermediate_values(pz.starting_values, set(pz.targets), pstr, pz.registers)
        cands.append({
            "chrono_idx": idx,
            "backup": bname,
            "program": pstr,
            "ops": vr.length,
            "peak": vr.peak_live_regs,
            "vals": vals,
            "j_head": jaccard_dist(head_vals, vals),
            "pre_w30": is_pre_wave30_backup(bname),
        })

    if not cands:
        return []

    chosen: List[Dict[str, Any]] = []
    used_idx: Set[int] = set()

    # Pool 1: Pre-Wave-30 orthogonal donor
    # Prefer the compact pre-Wave-30 program (e.g. overwritten by Wave 30 or latest compact pre-W30 with j_head >= 0.5)
    pre_cands = [c for c in cands if c["pre_w30"]]
    pool1_pool = pre_cands if pre_cands else cands
    compact_orth = [c for c in pool1_pool if c["j_head"] >= 0.50 and c["ops"] <= head_len + 35]
    if compact_orth:
        # Shortest among high-Jaccard pre-Wave-30 backups (closest to Head length while orthogonal!)
        p1 = min(compact_orth, key=lambda c: (c["ops"], -c["j_head"], -c["chrono_idx"]))
    else:
        p1 = max(pool1_pool, key=lambda c: (c["j_head"], -c["ops"], c["chrono_idx"]))
    chosen.append(p1)
    used_idx.add(p1["chrono_idx"])

    # Pool 2: Mid-wave distinct donor
    rem2 = [c for c in cands if c["chrono_idx"] not in used_idx]
    if rem2:
        post_w29 = [c for c in rem2 if not c["pre_w30"]]
        if post_w29:
            # Among post-Wave-29 backups, prefer compact ones with max diversity vs {Head, p1}
            compact_mid = [c for c in post_w29 if c["ops"] <= head_len + 35]
            m_pool = compact_mid if compact_mid else post_w29
            p2 = max(
                m_pool,
                key=lambda c: (
                    min(c["j_head"], jaccard_dist(c["vals"], p1["vals"])),
                    c["j_head"],
                    -c["ops"],
                ),
            )
        else:
            # Mid-chronology backup among compact candidates maximizing diversity vs {Head, p1}
            compact_mid = [c for c in rem2 if c["ops"] <= head_len + 35]
            m_pool = compact_mid if compact_mid else rem2
            mid_pos = rem2[len(rem2) // 2]["chrono_idx"]
            p2 = max(
                m_pool,
                key=lambda c: (
                    round(min(c["j_head"], jaccard_dist(c["vals"], p1["vals"])), 2),
                    -abs(c["chrono_idx"] - mid_pos),
                    -c["ops"],
                ),
            )
        chosen.append(p2)
        used_idx.add(p2["chrono_idx"])

    # Pool 3: Most-disjoint remaining valid backup (farthest-point Jaccard vs {Head, p1, p2})
    rem3 = [c for c in cands if c["chrono_idx"] not in used_idx]
    if rem3:
        compact_rem3 = [c for c in rem3 if c["ops"] <= head_len + 45]
        # Only use compact subset if it still provides strong diversity (>= 0.35 min Jaccard)
        def min_j_chosen(c: Dict[str, Any]) -> float:
            ds = [c["j_head"]] + [jaccard_dist(c["vals"], ch["vals"]) for ch in chosen]
            return min(ds)

        best_compact = max(compact_rem3, key=lambda c: (min_j_chosen(c), c["j_head"], -c["ops"])) if compact_rem3 else None
        best_any = max(rem3, key=lambda c: (min_j_chosen(c), c["j_head"], -c["ops"]))
        if best_compact is not None and min_j_chosen(best_compact) >= max(0.35, min_j_chosen(best_any) - 0.10):
            p3 = best_compact
        else:
            p3 = best_any
        chosen.append(p3)
        used_idx.add(p3["chrono_idx"])

    return chosen


def stage_cohort_and_shards() -> Dict[str, Any]:
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    staged_inputs_dir = RUN_DIR / "staged_inputs"
    staged_inputs_dir.mkdir(parents=True, exist_ok=True)

    puzzles = load_puzzles(PUZZLES_CSV)
    head_map = load_csv_map(HEAD_CSV)

    # Verify all 1,000 Head puzzles (strictly read-only)
    head_vr: Dict[str, Any] = {}
    head_total_ops = 0
    head_pk48_count = 0
    for pid, prog in sorted(head_map.items()):
        vr = verify_program(puzzles[pid], prog, program_json=prog, compute_diagnostics=True)
        if not vr.valid:
            raise RuntimeError(f"Invalid current head for {pid}: {vr.error}")
        head_vr[pid] = vr
        head_total_ops += vr.length
        if vr.peak_live_regs >= 48:
            head_pk48_count += 1

    print(
        f"[stage] Read-only Head CSV: {len(head_map)} puzzles, total_ops={head_total_ops}, pk48={head_pk48_count}",
        flush=True,
    )

    raw_meta = json.loads(META_JSON.read_text(encoding="utf-8"))
    if isinstance(raw_meta, list):
        meta_map = {m["id"]: m for m in raw_meta}
    elif isinstance(raw_meta, dict) and "puzzles" in raw_meta:
        pzs = raw_meta["puzzles"]
        meta_map = {m["id"]: m for m in pzs} if isinstance(pzs, list) else pzs
    else:
        meta_map = raw_meta

    for req_path in (EXCL_WAVE33_CSV, EXCL_WAVE34_CSV, WAVE33_ANALYSIS_JSON, WAVE34_ANALYSIS_JSON):
        if not req_path.is_file():
            raise FileNotFoundError(f"Missing required prior run artifact: {req_path}")

    excl_157 = set(load_csv_map(EXCL_WAVE33_CSV).keys())
    excl_160 = set(load_csv_map(EXCL_WAVE34_CSV).keys())
    excl_157_160 = excl_157 | excl_160

    # Load ALL overwritten_*.json backups once into memory (chronological order)
    backup_files = [
        Path(p) for p in sorted(glob.glob(str(WORKSPACE_ROOT / "store/backups/overwritten_*.json")))
    ]
    print(f"[stage] Scanning {len(backup_files)} historical backup files in store/backups/overwritten_*.json...", flush=True)
    raw_backups_by_pid: Dict[str, List[Tuple[str, str]]] = defaultdict(list)
    for bf in backup_files:
        data = json.loads(bf.read_text(encoding="utf-8")).get("programs", {})
        bname = bf.name
        for pid, obj in data.items():
            if pid not in head_map:
                continue
            prog = obj["program"]
            pstr = prog if isinstance(prog, str) else json.dumps(prog, separators=(",", ":"))
            if pstr != head_map[pid]:
                raw_backups_by_pid[pid].append((bname, pstr))

    selected_rows: List[Dict[str, Any]] = []
    selected_ids: Set[str] = set()

    def make_row(pid: str, tier: str, sub_source: str, prior_delta_ops: int = 0) -> Dict[str, Any]:
        vr_h = head_vr[pid]
        pz = puzzles[pid]
        max_bits = max(t.bit_length() for t in pz.targets)
        min_bits = min(t.bit_length() for t in pz.targets)
        fam = meta_map.get(pid, {}).get("predicted_family", "unknown")
        return {
            "id": pid,
            "tier": tier,
            "source": sub_source,
            "prior_delta_ops": prior_delta_ops,
            "family": fam,
            "band": "55-64b" if max_bits >= 55 else "36-54b",
            "max_bits": max_bits,
            "min_bits": min_bits,
            "n_targets": len(pz.targets),
            "head_ops": vr_h.length,
            "head_peak": vr_h.peak_live_regs,
        }

    # =========================================================================
    # TIER 1: Remaining Untested Wave 30-31 mixed Pure-Cold RegBeam Winners
    # =========================================================================
    t1_sources: Dict[str, List[str]] = defaultdict(list)
    for src_name, src_path in TIER1_WINNER_SOURCES:
        if not src_path.is_file():
            raise FileNotFoundError(f"Missing Tier 1 winner CSV: {src_path}")
        m = load_csv_map(src_path)
        for pid in m:
            if meta_map.get(pid, {}).get("predicted_family") != "mixed":
                continue
            if pid in excl_157_160:
                continue
            t1_sources[pid].append(src_name)

    t1_rows = [make_row(pid, "tier1_w30_mixed", srcs[-1]) for pid, srcs in sorted(t1_sources.items())]
    t1_rows.sort(key=lambda r: (-r["head_ops"], -r["head_peak"], r["id"]))
    for r in t1_rows:
        selected_rows.append(r)
        selected_ids.add(r["id"])

    # =========================================================================
    # TIER 2: Active Dropping Basins from (19 op wins), (14 op wins),
    #         and (scored_0069, scored_0321, scored_0051) — incl. scored_0263 pk48!
    # =========================================================================
    a160 = json.loads(WAVE34_ANALYSIS_JSON.read_text(encoding="utf-8"))
    a157 = json.loads(WAVE33_ANALYSIS_JSON.read_text(encoding="utf-8"))

    t2_entries: Dict[str, Tuple[str, int]] = {}
    for rec in a160["per_puzzle"]:
        if int(rec["delta_ops"]) < 0:
            t2_entries[rec["id"]] = ("wave34_drop", int(rec["delta_ops"]))
    for rec in a157["per_puzzle"]:
        if int(rec["delta_ops"]) < 0 and rec["id"] not in t2_entries:
            t2_entries[rec["id"]] = ("wave33_drop", int(rec["delta_ops"]))
    for pid in WAVE34_GPU_EXPLICIT_IDS:
        if pid not in t2_entries:
            t2_entries[pid] = ("wave34_gpu_drop", -1)

    t2_rows = [
        make_row(pid, "tier2_active_drop", src, d_ops)
        for pid, (src, d_ops) in sorted(t2_entries.items())
        if pid not in selected_ids
    ]
    t2_rows.sort(key=lambda r: (r["prior_delta_ops"], -r["head_ops"], -r["head_peak"], r["id"]))
    for r in t2_rows:
        selected_rows.append(r)
        selected_ids.add(r["id"])

    # =========================================================================
    # TIER 3: Top shared & multiplicative puzzles (36-64b, length >= 100, >=3 distinct
    #         historical backups with highest disjointness * head_ops, untested in T157/T160)
    # =========================================================================
    need_t3 = TARGET_COHORT_SIZE - len(selected_rows)
    if need_t3 < 0:
        raise RuntimeError(f"Tier 1 + Tier 2 already exceed {TARGET_COHORT_SIZE}: {len(selected_rows)}")

    t3_cands: List[Tuple[float, int, int, str, Dict[str, Any]]] = []
    for pid, hprog in sorted(head_map.items()):
        if pid in selected_ids or pid in excl_157_160:
            continue
        fam = meta_map.get(pid, {}).get("predicted_family", "unknown")
        if fam not in ("shared", "multiplicative"):
            continue
        pz = puzzles[pid]
        max_b = max(t.bit_length() for t in pz.targets)
        hlen = head_vr[pid].length
        if not (36 <= max_b <= 64 and hlen >= 100):
            continue
        # Deduplicate raw backups quickly
        uniq_progs: List[str] = []
        seen_p: Set[str] = {hprog}
        for _, pstr in raw_backups_by_pid.get(pid, []):
            if pstr not in seen_p:
                seen_p.add(pstr)
                uniq_progs.append(pstr)
        if len(uniq_progs) < 3:
            continue
        vh = replay_intermediate_values(pz.starting_values, set(pz.targets), hprog, pz.registers)
        dists = sorted(
            [jaccard_dist(vh, replay_intermediate_values(pz.starting_values, set(pz.targets), ps, pz.registers)) for ps in uniq_progs],
            reverse=True,
        )
        top3_j = sum(dists[:3]) / 3.0
        row = make_row(pid, "tier3_shmul_backups", f"tier3_{fam}")
        row["n_distinct_backups"] = len(uniq_progs)
        row["top3_backup_jaccard"] = round(top3_j, 5)
        t3_cands.append((top3_j * hlen, len(uniq_progs), hlen, pid, row))

    t3_cands.sort(key=lambda x: (-x[0], -x[1], -x[2], x[3]))
    if len(t3_cands) < need_t3:
        raise RuntimeError(f"Only {len(t3_cands)} Tier 3 candidates; need {need_t3}")
    t3_rows = [x[4] for x in t3_cands[:need_t3]]
    for r in t3_rows:
        selected_rows.append(r)
        selected_ids.add(r["id"])

    assert len(selected_rows) == TARGET_COHORT_SIZE, f"Expected {TARGET_COHORT_SIZE}, got {len(selected_rows)}"
    assert len(selected_ids) == TARGET_COHORT_SIZE

    tier_counts = Counter(r["tier"] for r in selected_rows)
    fam_counts = Counter(r["family"] for r in selected_rows)
    band_counts = Counter(r["band"] for r in selected_rows)
    print(
        f"[stage] Selected exact {len(selected_rows)} puzzles: "
        f"tiers={dict(tier_counts)} families={dict(fam_counts)} bands={dict(band_counts)}",
        flush=True,
    )

    # =========================================================================
    # Build Multi-Parent Donor Pools: pool_1.csv, pool_2.csv, pool_3.csv
    # =========================================================================
    new_map: Dict[str, str] = {}
    pool1_map: Dict[str, str] = {}
    pool2_map: Dict[str, str] = {}
    pool3_map: Dict[str, str] = {}
    items: List[Dict[str, Any]] = []

    for row in selected_rows:
        pid = row["id"]
        pz = puzzles[pid]
        hprog = head_map[pid]
        hlen = head_vr[pid].length
        vh = replay_intermediate_values(pz.starting_values, set(pz.targets), hprog, pz.registers)

        donors = select_three_diverse_donors(
            pz=pz,
            head_prog=hprog,
            head_len=hlen,
            head_vals=vh,
            raw_backups=raw_backups_by_pid.get(pid, []),
        )
        if not donors:
            raise RuntimeError(f"No valid historical backup donor found for {pid}!")

        new_map[pid] = hprog
        pool1_map[pid] = donors[0]["program"]
        if len(donors) >= 2:
            pool2_map[pid] = donors[1]["program"]
        if len(donors) >= 3:
            pool3_map[pid] = donors[2]["program"]

        item = dict(row)
        item["n_donors"] = len(donors)
        item["pool1_ops"] = donors[0]["ops"]
        item["pool1_backup"] = donors[0]["backup"]
        item["jaccard_p1_vs_head"] = round(donors[0]["j_head"], 5)
        item["pool2_ops"] = donors[1]["ops"] if len(donors) >= 2 else None
        item["pool2_backup"] = donors[1]["backup"] if len(donors) >= 2 else None
        item["jaccard_p2_vs_head"] = round(donors[1]["j_head"], 5) if len(donors) >= 2 else 0.0
        item["pool3_ops"] = donors[2]["ops"] if len(donors) >= 3 else None
        item["pool3_backup"] = donors[2]["backup"] if len(donors) >= 3 else None
        item["jaccard_p3_vs_head"] = round(donors[2]["j_head"], 5) if len(donors) >= 3 else 0.0
        items.append(item)

    # Sort for balanced round-robin sharding across all 5 workers
    tier_order = {"tier1_w30_mixed": 0, "tier2_active_drop": 1, "tier3_shmul_backups": 2}
    items.sort(key=lambda x: (tier_order[x["tier"]], -(1 if x["band"] == "55-64b" else 0), -x["head_ops"], x["id"]))
    ordered_ids = [x["id"] for x in items]

    new_head_csv = RUN_DIR / "new_head_100.csv"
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

    # Verify ALL staged CSVs via src.verifier CLI (--allow-partial --json)
    ok_new, ver_new = run_cli_verifier(new_head_csv)
    ok_p1, ver_p1 = run_cli_verifier(pool1_csv)
    ok_p2, ver_p2 = run_cli_verifier(pool2_csv) if p2_ids else (True, {})
    ok_p3, ver_p3 = run_cli_verifier(pool3_csv) if p3_ids else (True, {})
    if not (ok_new and ok_p1 and ok_p2 and ok_p3):
        raise RuntimeError("Staged input CSV verification failed!")

    # Round-robin shard assignment across all 5 workers (exact 20 puzzles/worker)
    shards: List[List[Dict[str, Any]]] = [[] for _ in range(NUM_SHARDS)]
    for idx, item in enumerate(items):
        shards[idx % NUM_SHARDS].append(item)

    shard_records: List[Dict[str, Any]] = []
    extra_files: List[Tuple[Path, str]] = []

    for si in range(NUM_SHARDS):
        s_items = shards[si]
        items_55 = sorted(
            [x for x in s_items if x["band"] == "55-64b"],
            key=lambda x: (tier_order[x["tier"]], -x["head_ops"], x["id"]),
        )
        items_36 = sorted(
            [x for x in s_items if x["band"] == "36-54b"],
            key=lambda x: (tier_order[x["tier"]], -x["head_ops"], x["id"]),
        )
        s_ordered = items_55 + items_36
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
            "n_36_54b": len(items_36),
            "tier_counts": dict(Counter(x["tier"] for x in s_ordered)),
            "family_counts": dict(Counter(x["family"] for x in s_ordered)),
            "n_pk48": sum(1 for x in s_ordered if x["head_peak"] >= 48),
            "head_ops_sum": sum(x["head_ops"] for x in s_ordered),
            "n_p1_donors": len(sp1_ids),
            "n_p2_donors": len(sp2_ids),
            "n_p3_donors": len(sp3_ids),
            "ordered_ids": s_ids,
            "ids_55_64b": [x["id"] for x in items_55],
            "ids_36_54b": [x["id"] for x in items_36],
            "items": s_ordered,
        }
        s_plan_path = staged_inputs_dir / f"shard_{si:02d}_plan.json"
        s_plan_path.write_text(json.dumps(s_plan, indent=2) + "\n", encoding="utf-8")
        extra_files.append((s_plan_path, f"inputs/shard_{si:02d}_plan.json"))
        shard_records.append(s_plan)

        est_min = round(len(s_ordered) * SEC_PER_PUZZLE / 60.0, 1)
        print(
            f"[shard {si}] {WORKER_SLUGS[si]}: n={len(s_ordered)} (~{est_min}m) "
            f"(55-64b={len(items_55)}, 36-54b={len(items_36)}, tiers={s_plan['tier_counts']}, "
            f"pk48={s_plan['n_pk48']}, pools={len(sp1_ids)}/{len(sp2_ids)}/{len(sp3_ids)}, head_ops={s_plan['head_ops_sum']})",
            flush=True,
        )

    mean_j_p1 = round(sum(x["jaccard_p1_vs_head"] for x in items) / len(items), 5)
    mean_j_p2 = round(sum(x["jaccard_p2_vs_head"] for x in items if x["pool2_ops"] is not None) / max(1, len(p2_ids)), 5)
    mean_j_p3 = round(sum(x["jaccard_p3_vs_head"] for x in items if x["pool3_ops"] is not None) / max(1, len(p3_ids)), 5)
    plan_summary = {
        "batch_id": BATCH_ID,
        "head_csv": str(HEAD_CSV),
        "head_total_ops_1000": head_total_ops,
        "head_pk48_1000": head_pk48_count,
        "cohort_size": len(items),
        "tier_counts": dict(tier_counts),
        "family_counts": dict(fam_counts),
        "band_counts": dict(band_counts),
        "cohort_head_ops": sum(x["head_ops"] for x in items),
        "cohort_pk48_count": sum(1 for x in items if x["head_peak"] >= 48),
        "cohort_pk48_ids": [x["id"] for x in items if x["head_peak"] >= 48],
        "pool1_donors": len(p1_ids),
        "pool2_donors": len(p2_ids),
        "pool3_donors": len(p3_ids),
        "mean_jaccard_p1_vs_head": mean_j_p1,
        "mean_jaccard_p2_vs_head": mean_j_p2,
        "mean_jaccard_p3_vs_head": mean_j_p3,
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
        f"[stage] Done: cohort={len(items)} head_ops={plan_summary['cohort_head_ops']} "
        f"pk48={plan_summary['cohort_pk48_count']} ({plan_summary['cohort_pk48_ids']}), "
        f"donors={len(p1_ids)}/{len(p2_ids)}/{len(p3_ids)} "
        f"(mean_j: p1={mean_j_p1:.4f}, p2={mean_j_p2:.4f}, p3={mean_j_p3:.4f})",
        flush=True,
    )
    return {
        "plan": plan_summary,
        "extra_files": extra_files,
        "items": items,
    }


WORKER_RUNNER_SRC = r'''#!/usr/bin/env python3
"""Remote Kaggle 4-core CPU worker for Wave 35 Track B (360s/pz triwalk_v9 + 3-Parent Reverse-Memetic).

Runs on private Kaggle 4-core CPU (0.000h GPU):
  Step 0: Compile cpp/triwalk_v9/triwalk_cli.cpp with:
          g++ -O3 -std=c++20 -march=native -fopenmp -pthread -Wall -Wextra -Wpedantic -Werror
  Step 1: Run triwalk_v9 (--threads 4 --islands 4 --seconds-per-puzzle 360 --seed 350137+offset
          --no-cold-island --soft-reg-cap 52 --init shard_new.csv
          --pool-csvs shard_p1.csv,shard_p2.csv,shard_p3.csv)
          in chunks of <=4 puzzles (55-64b first, then 36-54b).
  Step 2: After EVERY chunk (<=4 puzzles, ~24 min), verify every candidate via src.verifier.verify_program,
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

BASE_SEED = 350137
SEC_PER_PUZZLE = 360
ISLANDS = 4
THREADS = 4
CHUNK_SIZE = 4
WALL_GUARD_SEC = 10800  # 3.0h soft guard (expected wall: ~2.00-2.10h)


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
        print("Usage: wave35_tw9_worker.py <shard_spec.json>", file=sys.stderr)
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
    ids_36: list[str] = list(plan["ids_36_54b"])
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
    # Step 0: Build triwalk_v9 cleanly (0 warnings enforced by -Werror)
    # =========================================================================
    nproc_rc, _, _, nproc_out, _ = run_subproc(["nproc"], work_dir, env, 15)
    gxx_rc, _, _, gxx_out, _ = run_subproc(["g++", "--version"], work_dir, env, 15)
    v9_bin = work_dir / "triwalk_v9"
    build_cmd = [
        "g++", "-O3", "-std=c++20", "-march=native", "-fopenmp", "-pthread",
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
    # Step 1: Chunked deep triwalk_v9 (360s/pz, 4 parallel islands, checkpoints every <=4 puzzles)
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
    flags_36 = [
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
    for grp in make_chunks(ids_36, CHUNK_SIZE):
        chunk_jobs.append(("36-54b", grp, flags_36))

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
            "--pool-csvs", pool_csvs_arg,
            "--ids", str(c_ids_json),
            "--seconds-per-puzzle", str(SEC_PER_PUZZLE),
            "--threads", str(THREADS),
            "--islands", str(ISLANDS),
            "--seed", str(c_seed),
            "--out-dir", str(c_work),
            "--out-csv", str(c_raw),
        ] + extra_flags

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
                    "band": item_by_id[pid]["band"],
                    "family": item_by_id[pid]["family"],
                    "source": item_by_id[pid]["source"],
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
        f"wall={round(time.perf_counter() - t_all, 2)}s",
        flush=True,
    )
    return 0 if not any_error else 1


if __name__ == "__main__":
    raise SystemExit(main())
'''


def package_dataset(username: str, extra_files: List[Tuple[Path, str]]) -> str:
    runner_path = RUN_DIR / "wave35_tw9_worker.py"
    runner_path.write_text(WORKER_RUNNER_SRC, encoding="utf-8")
    all_extra = list(extra_files) + [(runner_path, "runners/wave35_tw9_worker.py")]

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
            "time_budget_sec": 12000,  # 3.33h wrapper timeout (> ~2.05h expected, > 3.0h inner guard)
            "competition_slug": COMPETITION_SLUG,
            "dataset_ref": dataset_ref,
            "puzzle_ids": ss["ordered_ids"],
            "build_cmd": "true",
            "run_cmd": "python3 {work_dir}/runners/wave35_tw9_worker.py {shard_spec}",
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

    # Strict local verification & monotone comparison against live Head CSV (READ-ONLY)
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
        }

    by_tier: Dict[str, Dict[str, int]] = defaultdict(empty_bucket)
    by_band: Dict[str, Dict[str, int]] = defaultdict(empty_bucket)
    by_family: Dict[str, Dict[str, int]] = defaultdict(empty_bucket)
    by_source: Dict[str, Dict[str, int]] = defaultdict(empty_bucket)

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
        band = meta["band"]
        fam = meta["family"]
        src = meta["source"]

        for bdict, key in ((by_tier, tier), (by_band, band), (by_family, fam), (by_source, src)):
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
        for bdict, key in ((by_tier, tier), (by_band, band), (by_family, fam), (by_source, src)):
            bdict[key]["after_ops"] += best_vr.length
            if best_vr.peak_live_regs >= 48:
                bdict[key]["after_pk48"] += 1

        if best_vr.peak_live_regs >= 48:
            after_pk48_ids.append(pid)

        if vr_h.peak_live_regs >= 48 and best_vr.peak_live_regs < 48:
            pk48_cleared_ids.append(pid)
        elif vr_h.peak_live_regs < 48 and best_vr.peak_live_regs >= 48:
            pk48_introduced_ids.append(pid)

        delta_ops = best_vr.length - vr_h.length
        delta_peak = best_vr.peak_live_regs - vr_h.peak_live_regs
        status = "tie"
        if delta_ops < 0:
            wins_ops_cnt += 1
            winners_map[pid] = best_prog
            for bdict, key in ((by_tier, tier), (by_band, band), (by_family, fam), (by_source, src)):
                bdict[key]["ops_wins"] += 1
                bdict[key]["ops_saved"] += -delta_ops
            status = "ops_win"
        elif delta_ops == 0 and delta_peak < 0:
            wins_peak_only_cnt += 1
            winners_map[pid] = best_prog
            for bdict, key in ((by_tier, tier), (by_band, band), (by_family, fam), (by_source, src)):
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
            "band": band,
            "source": src,
            "family": fam,
            "prior_delta_ops": meta.get("prior_delta_ops", 0),
            "max_bits": meta["max_bits"],
            "n_targets": meta["n_targets"],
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
    winners_csv = RUN_DIR / "winners_tw9_memetic100.csv"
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
        "by_band": dict(by_band),
        "by_family": dict(by_family),
        "by_source": dict(by_source),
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
            }
            for s in sorted(shard_summaries, key=lambda x: x["shard_index"])
        ],
        "winners_csv": str(winners_csv),
        "winners_cli_verifier": ver_win,
        "full_cli_verifier": ver_full,
        "top_ops_wins": sorted([r for r in rows_analysis if r["delta_ops"] < 0], key=lambda x: (x["delta_ops"], x["delta_peak"], x["id"]))[:40],
        "peak_only_wins": [r for r in rows_analysis if r["status"] == "peak_win"],
        "pk48_rows": [r for r in rows_analysis if r["head_peak"] >= 48 or r["after_peak"] >= 48],
        "per_puzzle": rows_analysis,
    }
    (RUN_DIR / "local_analysis.json").write_text(json.dumps(analysis, indent=2) + "\n", encoding="utf-8")

    print("\n=== WAVE 35 TRACK B LOCAL VERIFICATION SUMMARY ===", flush=True)
    print(f"Cohort: {len(ordered_ids)} puzzles (missing={missing_cnt}, invalid_blocked={invalid_cnt})", flush=True)
    print(f"Ops saved: -{ops_saved_total} ({tot_head_ops} -> {tot_after_ops}) | Projected Head: {head_total_1000} -> {projected_head_1000}", flush=True)
    print(f"Strict winners: {len(winners_ids)} (ops_wins={wins_ops_cnt}, peak_only_wins={wins_peak_only_cnt}, ties={ties_cnt})", flush=True)
    print(f"pk48 (cohort): {len(head_pk48_ids)} -> {len(after_pk48_ids)} (cleared={pk48_cleared_ids}, introduced={pk48_introduced_ids}) | 1000-Head pk48: {head_pk48_1000} -> {projected_pk48_1000}", flush=True)
    print(f"By tier: {json.dumps(dict(by_tier))}", flush=True)
    print(f"By band: {json.dumps(dict(by_band))}", flush=True)
    print(f"By family: {json.dumps(dict(by_family))}", flush=True)
    print(f"Memetic stats: offspring={agg_moves['memetic_offspring']} accepts={agg_moves['memetic_accepts']} improves={agg_moves['memetic_improves']} won={agg_moves['memetic_won']}", flush=True)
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
