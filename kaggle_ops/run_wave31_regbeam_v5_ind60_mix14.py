#!/usr/bin/env python3
"""Offline wave31 regbeam v5 ind60 mix14 recipe. See the RegBeam preparation report for prerequisites."""

from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Set, Tuple

WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORKSPACE_ROOT))

from kaggle_ops.package_dataset import build_staged_dataset

csv.field_size_limit(16 * 1024 * 1024)

DATASET_SLUG = Path(__file__).stem.replace("_", "-")
DATASET_TITLE = "Santa 2026 Wave31 RegBeam v5 Ind60 Mix14"
BATCH_ID = "wave31_regbeam_v5_ind60_mix14"

EXCLUDED_IND_55_64 = {"scored_0002", "scored_0744"}
EXCLUDED_MIX_36_45 = {"scored_0673", "scored_0935"}

RUN_DIR = WORKSPACE_ROOT / "runs" / BATCH_ID
HEAD_CSV = WORKSPACE_ROOT / "submissions" / "cleanroom_wave8_current.csv"
PUZZLES_CSV = WORKSPACE_ROOT / "data" / "puzzles.csv"
META_JSON = WORKSPACE_ROOT / "benchmarks" / "scored_metadata.json"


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


def select_target_cohort() -> Tuple[List[Dict], Dict]:
    raw_meta = json.loads(META_JSON.read_text(encoding="utf-8"))
    if isinstance(raw_meta, list):
        meta_map = {m["id"]: m for m in raw_meta}
    elif isinstance(raw_meta, dict) and "puzzles" in raw_meta:
        pzs = raw_meta["puzzles"]
        meta_map = {m["id"]: m for m in pzs} if isinstance(pzs, list) else pzs
    else:
        meta_map = raw_meta

    head_map = load_csv_map(HEAD_CSV)
    ind_items: List[Dict] = []
    mix_items: List[Dict] = []

    with PUZZLES_CSV.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            pid = row["id"]
            if pid not in meta_map:
                continue
            fam = meta_map[pid].get("predicted_family")
            targets = json.loads(row["targets"])
            vl = int(row["value_limit"])
            max_t = max(targets)
            max_bits = max_t.bit_length()
            min_bits = min(targets).bit_length()
            r_ratio = vl / max_t
            head_ops = len(json.loads(head_map[pid]))

            if fam == "independent" and max_bits >= 55 and pid not in EXCLUDED_IND_55_64:
                ind_items.append({
                    "id": pid,
                    "slice": "ind_55_64b",
                    "family": "independent",
                    "max_bits": max_bits,
                    "min_bits": min_bits,
                    "n_targets": len(targets),
                    "vl_maxT": round(r_ratio, 4),
                    "head_ops": head_ops,
                })
            elif fam == "mixed" and 36 <= max_bits <= 45 and r_ratio < 2.0 and pid not in EXCLUDED_MIX_36_45:
                mix_items.append({
                    "id": pid,
                    "slice": "mix_36_45b",
                    "family": "mixed",
                    "max_bits": max_bits,
                    "min_bits": min_bits,
                    "n_targets": len(targets),
                    "vl_maxT": round(r_ratio, 4),
                    "head_ops": head_ops,
                })

    ind_items.sort(key=lambda x: (-x["head_ops"], x["id"]))
    mix_items.sort(key=lambda x: (-x["head_ops"], x["id"]))

    if len(ind_items) != 58 or len(mix_items) != 14:
        raise RuntimeError(
            f"Cohort mismatch: ind_55_64b={len(ind_items)} (expected 58), "
            f"mix_36_45b={len(mix_items)} (expected 14)"
        )

    # Balanced snake round-robin split by family & descending Head ops across 2 shards
    shard_ind: List[List[Dict]] = [[], []]
    for idx, item in enumerate(ind_items):
        s = 0 if (idx % 4) in (0, 3) else 1
        shard_ind[s].append(item)

    shard_mix: List[List[Dict]] = [[], []]
    for idx, item in enumerate(mix_items):
        s = 0 if (idx % 4) in (0, 3) else 1
        shard_mix[s].append(item)

    assert len(shard_ind[0]) == 29 and len(shard_ind[1]) == 29
    assert len(shard_mix[0]) == 7 and len(shard_mix[1]) == 7

    shards_plan = {}
    for s in (0, 1):
        # Within each shard: GPU0 gets 15 ind + 3 mix = 18; GPU1 gets 14 ind + 4 mix = 18
        g0_ind: List[str] = []
        g1_ind: List[str] = []
        for idx, item in enumerate(shard_ind[s]):
            if (idx % 4) in (0, 3):
                g0_ind.append(item["id"])
            else:
                g1_ind.append(item["id"])
        assert len(g0_ind) == 15 and len(g1_ind) == 14

        g0_mix: List[str] = []
        g1_mix: List[str] = []
        # Assign 3 mix to GPU0 (which has 15 ind) and 4 mix to GPU1 (which has 14 ind)
        for idx, item in enumerate(shard_mix[s]):
            if (idx % 4) in (0, 3):
                g0_mix.append(item["id"])
            else:
                g1_mix.append(item["id"])
        assert len(g0_mix) == 3 and len(g1_mix) == 4

        ordered_shard_ids = [x["id"] for x in shard_ind[s]] + [x["id"] for x in shard_mix[s]]
        shards_plan[str(s)] = {
            "shard_index": s,
            "ordered_ids": ordered_shard_ids,
            "gpu0_ind_ids": g0_ind,
            "gpu0_mix_ids": g0_mix,
            "gpu1_ind_ids": g1_ind,
            "gpu1_mix_ids": g1_mix,
        }

        for item in shard_ind[s] + shard_mix[s]:
            item["shard"] = s
            item["gpu"] = 0 if item["id"] in set(g0_ind + g0_mix) else 1

    all_selected = ind_items + mix_items
    plan = {
        "batch_id": BATCH_ID,
        "total_puzzles": len(all_selected),
        "ind_ids": [x["id"] for x in ind_items],
        "mix_ids": [x["id"] for x in mix_items],
        "shards": shards_plan,
    }
    return all_selected, plan


SHARD_RUNNER_SRC = r'''#!/usr/bin/env python3
"""Remote Kaggle 2x Tesla T4 GPU shard runner for Wave 31 Track C (RegBeam-v5 Ind60 + Mix14):
  Each shard runs 36 puzzles (29 55-64b ind + 7 36-45b mix) across 2x T4 in parallel:
    GPU0: 15 ind (chunks [5, 5, 5]) + 3 mix (chunk [3]) = 18 puzzles
    GPU1: 14 ind (chunks [5, 5, 4]) + 4 mix (chunk [4]) = 18 puzzles
  Pipeline per puzzle (100% pure cold — NO Head CSV uploaded!):
    55-64b independent:
      - Cold Seed A (110s, alpha=0.45, soft_pk=66, max_remat=24, bloom=6144, bw=32768, W=6)
      - Cold Seed B (110s, alpha=0.25, soft_pk=68, max_remat=24, bloom=6144, bw=32768, W=6)
      - Strictly better valid (ops, peak) -> arm1_best
      - GPU Warm (55s, 5 rounds, --warm-only, soft_pk=66, max_remat=24) -> arm2a
      - CPU Polish: triwalk_v9 --no-cold-island --soft-reg-cap 52 --seconds-per-puzzle 75 --threads 2 --islands 2 -> arm2b
    36-45b mixed r<2.0:
      - Cold (110s) + GPU Warm (45s, 4 rounds, alpha=0.45, soft_pk=62, max_remat=16, bloom=6144, bw=32768, W=6) -> arm1, arm2a
      - CPU Polish: triwalk_v9 --no-cold-island --soft-reg-cap 52 --seconds-per-puzzle 60 --threads 2 --islands 2 -> arm2b
  Incremental checkpoint CSVs saved after every chunk (~5-6 puzzles per GPU)!
"""

import csv
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

csv.field_size_limit(16 * 1024 * 1024)

# Ind 55-64b hyperparameters
IND_COLD_SEC = 110
IND_WARM_SEC = 55
IND_WARM_ROUNDS = 5
IND_SEED_A_BASE = 310001
IND_SEED_B_BASE = 420137
IND_ALPHA_A = 0.45
IND_ALPHA_B = 0.25
IND_SOFT_PK_A = 66
IND_SOFT_PK_B = 68
IND_MAX_REMAT = 24
IND_TW9_SEC = 75

# Mix 36-45b hyperparameters
MIX_COLD_SEC = 110
MIX_WARM_SEC = 45
MIX_WARM_ROUNDS = 4
MIX_SEED_BASE = 310001
MIX_ALPHA = 0.45
MIX_SOFT_PK = 62
MIX_MAX_REMAT = 16
MIX_TW9_SEC = 60

# Shared RegBeam-v5 params
BEAM_STATES = 6
BRANCH_PER_STATE = 3
REG_CAP = 45
PROBE_TARGETS = 7
BLOOM_MB = 6144
BEAM_WIDTH = 32768
EXPAND_WIDTH = 16384
RANGE_RADIUS = 128

GPU_PHASE_GUARD_SEC = 5800      # 1.61h: stop launching new GPU chunks beyond this
TOTAL_TARGET_GUARD_SEC = 7500   # 2.08h: target finish strictly under 2.25h/shard


def run_cap(cmd: list[str], cwd: Path, env: dict, timeout: int = 1800) -> dict:
    t0 = time.perf_counter()
    cp = subprocess.run(cmd, cwd=str(cwd), env=env, capture_output=True, text=True, timeout=timeout, check=False)
    return {
        "cmd": " ".join(cmd),
        "returncode": cp.returncode,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "stdout": cp.stdout,
        "stderr": cp.stderr,
    }


def load_csv_map(path: Path) -> dict[str, str]:
    out = {}
    if not path.is_file():
        return out
    with path.open("r", encoding="utf-8", newline="") as f:
        r = csv.reader(f)
        next(r, None)
        for row in r:
            if len(row) >= 2 and row[0].strip():
                out[row[0].strip()] = row[1].strip()
    return out


def prog_len(prog_json: str) -> int:
    return len(json.loads(prog_json))


def write_csv(path: Path, ids: list[str], prog_map: dict[str, str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "program"])
        for pid in ids:
            if pid in prog_map:
                w.writerow([pid, prog_map[pid]])
    tmp.replace(path)


def find_puzzles_csv(hint: str | None) -> Path:
    cands = []
    if hint:
        cands.append(Path(hint))
    cands.extend([
        Path("/kaggle/input/competitions/santa-2026/puzzles.csv"),
        Path("/kaggle/input/santa-2026/puzzles.csv"),
    ])
    for p in cands:
        if p.is_file():
            return p
    raise FileNotFoundError(f"Could not locate puzzles.csv among {cands}")


def chunk_list(items: list[str], max_sz: int = 5) -> list[list[str]]:
    return [items[i:i + max_sz] for i in range(0, len(items), max_sz)]


def main() -> int:
    t_all = time.perf_counter()
    work_root = Path(os.environ.get("SANTA_WORK_DIR", ".")).resolve()
    out_dir = Path(os.environ.get("SANTA_OUTPUT_DIR", "/kaggle/working")).resolve()
    ckpt_dir = out_dir / "checkpoints"
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    sys.path.insert(0, str(work_root))
    from src.verifier import load_puzzles, verify_program

    shard_idx = int(os.environ.get("SANTA_SHARD_INDEX", "0"))
    plan = json.loads((work_root / "runners" / "puzzle_plan.json").read_text(encoding="utf-8"))
    splan = plan["shards"][str(shard_idx)]

    ordered_ids: list[str] = splan["ordered_ids"]
    gpu_ind_ids = {0: splan["gpu0_ind_ids"], 1: splan["gpu1_ind_ids"]}
    gpu_mix_ids = {0: splan["gpu0_mix_ids"], 1: splan["gpu1_mix_ids"]}
    ind_set = set(gpu_ind_ids[0] + gpu_ind_ids[1])
    mix_set = set(gpu_mix_ids[0] + gpu_mix_ids[1])

    src_dir = work_root / "cuda" / "regbeam_v5_gpu"
    tw9_dir = work_root / "cpp" / "triwalk_v9"
    puzzles_csv = find_puzzles_csv(os.environ.get("SANTA_PUZZLES_CSV"))
    pz_objs = load_puzzles(puzzles_csv)
    env = dict(os.environ)

    def prog_key(pid: str, prog_json: str) -> tuple[int, int]:
        vr = verify_program(pz_objs[pid], prog_json)
        if not vr.valid or vr.peak_live_regs > pz_objs[pid].registers:
            return (999999, 999999)
        return (vr.length, vr.peak_live_regs)

    # =========================================================================
    # Step 0: Environment Info + Clean Build (regbeam_v5_gpu + triwalk_v9)
    # =========================================================================
    smi = run_cap(["nvidia-smi", "--query-gpu=index,name,memory.total,memory.free", "--format=csv"], src_dir, env, 30)
    nvcc_v = run_cap(["nvcc", "--version"], src_dir, env, 30)
    nproc_r = run_cap(["nproc"], src_dir, env, 15)
    print(f"=== SHARD {shard_idx}: n={len(ordered_ids)} (ind={len(ind_set)}, mix={len(mix_set)}) ===", flush=True)
    print("=== NVIDIA-SMI ===\n" + smi["stdout"].strip(), flush=True)
    print("=== NVCC ===\n" + nvcc_v["stdout"].strip(), flush=True)
    print("=== NPROC === " + nproc_r["stdout"].strip(), flush=True)

    run_cap(["make", "clean"], src_dir, env, 30)
    t_b0 = time.perf_counter()
    build_gpu = run_cap(["make", "-j4", "regbeam_v5_gpu"], src_dir, env, 360)
    build_tw9 = run_cap(["make", "-j4", "triwalk_v9"], tw9_dir, env, 360)
    wall_build = round(time.perf_counter() - t_b0, 2)

    warn_lines = [
        ln for ln in (build_gpu["stderr"] + "\n" + build_gpu["stdout"]).splitlines()
        if "warning:" in ln.lower()
    ]
    print(f"=== BUILD regbeam_v5_gpu rc={build_gpu['returncode']} dt={build_gpu['elapsed_sec']}s warnings={len(warn_lines)} ===", flush=True)
    print(f"=== BUILD triwalk_v9 rc={build_tw9['returncode']} dt={build_tw9['elapsed_sec']}s ===", flush=True)

    build_report = {
        "shard_index": shard_idx,
        "nvidia_smi": smi["stdout"].strip(),
        "nvcc_version": nvcc_v["stdout"].strip(),
        "nproc": nproc_r["stdout"].strip(),
        "build_gpu_rc": build_gpu["returncode"],
        "build_gpu_sec": build_gpu["elapsed_sec"],
        "build_gpu_warnings": len(warn_lines),
        "warning_lines": warn_lines[:50],
        "build_tw9_rc": build_tw9["returncode"],
        "build_tw9_sec": build_tw9["elapsed_sec"],
        "wall_build_sec": wall_build,
    }
    (out_dir / "build_report.json").write_text(json.dumps(build_report, indent=2) + "\n", encoding="utf-8")
    if build_gpu["returncode"] != 0 or build_tw9["returncode"] != 0:
        build_report["build_gpu_stderr"] = build_gpu["stderr"][-8000:]
        build_report["build_tw9_stderr"] = build_tw9["stderr"][-4000:]
        (out_dir / "build_report.json").write_text(json.dumps(build_report, indent=2) + "\n", encoding="utf-8")
        print("[FATAL] Compilation failed!", flush=True)
        return 1

    # =========================================================================
    # Step 1 (PURE COLD): 2xT4 Parallel GPU Phase
    #   GPU0: 15 ind ([5,5,5]) + 3 mix ([3])
    #   GPU1: 14 ind ([5,5,4]) + 4 mix ([4])
    # =========================================================================
    bin_path = str(src_dir / "regbeam_v5_gpu")
    gpu_env = dict(env)
    gpu_env["OMP_NUM_THREADS"] = "2"

    lock = threading.Lock()
    arm1_seedA_map: dict[str, str] = {}
    arm1_seedB_map: dict[str, str] = {}
    arm1_map: dict[str, str] = {}
    arm2a_map: dict[str, str] = {}
    seed_meta: dict[str, dict] = {}
    stats_seedA_list: list[dict] = []
    stats_seedB_list: list[dict] = []
    stats_warm_list: list[dict] = []
    stats_mix_list: list[dict] = []
    chunk_timings: list[dict] = []
    t_gpu_start = time.perf_counter()

    def load_stats(path: Path) -> list[dict]:
        if not path.is_file():
            return []
        try:
            return json.loads(path.read_text(encoding="utf-8")).get("puzzles", [])
        except Exception as exc:
            print(f"[WARN] Failed reading {path}: {exc}", flush=True)
            return []

    def gpu_worker(gpu_idx: int) -> None:
        ind_chunks = chunk_list(gpu_ind_ids[gpu_idx], 5)
        mix_chunks = [gpu_mix_ids[gpu_idx]] if gpu_mix_ids[gpu_idx] else []
        full_log = out_dir / f"regbeam_gpu{gpu_idx}.log"
        done_on_gpu = 0

        with full_log.open("w", encoding="utf-8") as flog:
            # --- 1A. 55-64b Independent: 2-Seed Cold (A & B) + GPU Warm ---
            ind_offset = 0
            for ci, c_ids in enumerate(ind_chunks):
                elapsed_now = time.perf_counter() - t_all
                if elapsed_now > GPU_PHASE_GUARD_SEC:
                    msg = f"[GUARD GPU{gpu_idx}] Elapsed {elapsed_now:.1f}s > {GPU_PHASE_GUARD_SEC}s before ind chunk {ci}; stopping."
                    print(msg, flush=True)
                    flog.write(msg + "\n")
                    flog.flush()
                    break

                seed_a = IND_SEED_A_BASE + shard_idx * 50000 + gpu_idx * 10000 + ind_offset * 1009
                seed_b = IND_SEED_B_BASE + shard_idx * 50000 + gpu_idx * 10000 + ind_offset * 1009
                seed_w = 530001 + shard_idx * 50000 + gpu_idx * 10000 + ind_offset * 1009
                ind_offset += len(c_ids)

                p_a1_a = ckpt_dir / f"ind_seedA_g{gpu_idx}_c{ci}.csv"
                p_out_a = ckpt_dir / f"ind_seedA_out_g{gpu_idx}_c{ci}.csv"
                p_st_a = ckpt_dir / f"stats_seedA_g{gpu_idx}_c{ci}.json"
                p_lg_a = ckpt_dir / f"log_seedA_g{gpu_idx}_c{ci}.log"

                p_a1_b = ckpt_dir / f"ind_seedB_g{gpu_idx}_c{ci}.csv"
                p_out_b = ckpt_dir / f"ind_seedB_out_g{gpu_idx}_c{ci}.csv"
                p_st_b = ckpt_dir / f"stats_seedB_g{gpu_idx}_c{ci}.json"
                p_lg_b = ckpt_dir / f"log_seedB_g{gpu_idx}_c{ci}.log"

                p_best = ckpt_dir / f"ind_arm1best_g{gpu_idx}_c{ci}.csv"
                p_a2a = ckpt_dir / f"ind_arm2a_g{gpu_idx}_c{ci}.csv"
                p_st_w = ckpt_dir / f"stats_warm_g{gpu_idx}_c{ci}.json"
                p_lg_w = ckpt_dir / f"log_warm_g{gpu_idx}_c{ci}.log"

                print(f"=== [GPU{gpu_idx} IND Chunk {ci+1}/{len(ind_chunks)}] n={len(c_ids)} ids={c_ids} @ t={elapsed_now:.1f}s ===", flush=True)
                t_c0 = time.perf_counter()

                # Seed A
                cmd_a = [
                    bin_path,
                    "--puzzles", str(puzzles_csv),
                    "--ids", ",".join(c_ids),
                    "--cold-sec", str(IND_COLD_SEC),
                    "--warm-sec", "0",
                    "--warm-rounds", "0",
                    "--beam-states", str(BEAM_STATES),
                    "--branch-per-state", str(BRANCH_PER_STATE),
                    "--reg-cap", str(REG_CAP),
                    "--soft-peak-cap", str(IND_SOFT_PK_A),
                    "--max-remat-ops", str(IND_MAX_REMAT),
                    "--probe-targets", str(PROBE_TARGETS),
                    "--bloom-mb", str(BLOOM_MB),
                    "--beam-width", str(BEAM_WIDTH),
                    "--expand-width", str(EXPAND_WIDTH),
                    "--range-radius", str(RANGE_RADIUS),
                    "--alpha", str(IND_ALPHA_A),
                    "--gpu", str(gpu_idx),
                    "--seed", str(seed_a),
                    "--arm1-csv", str(p_a1_a),
                    "--out-csv", str(p_out_a),
                    "--stats-json", str(p_st_a),
                ]
                with p_lg_a.open("w", encoding="utf-8") as fl:
                    cp_a = subprocess.run(cmd_a, cwd=str(src_dir), env=gpu_env, stdout=fl, stderr=subprocess.STDOUT, check=False)

                # Seed B
                cmd_b = [
                    bin_path,
                    "--puzzles", str(puzzles_csv),
                    "--ids", ",".join(c_ids),
                    "--cold-sec", str(IND_COLD_SEC),
                    "--warm-sec", "0",
                    "--warm-rounds", "0",
                    "--beam-states", str(BEAM_STATES),
                    "--branch-per-state", str(BRANCH_PER_STATE),
                    "--reg-cap", str(REG_CAP),
                    "--soft-peak-cap", str(IND_SOFT_PK_B),
                    "--max-remat-ops", str(IND_MAX_REMAT),
                    "--probe-targets", str(PROBE_TARGETS),
                    "--bloom-mb", str(BLOOM_MB),
                    "--beam-width", str(BEAM_WIDTH),
                    "--expand-width", str(EXPAND_WIDTH),
                    "--range-radius", str(RANGE_RADIUS),
                    "--alpha", str(IND_ALPHA_B),
                    "--gpu", str(gpu_idx),
                    "--seed", str(seed_b),
                    "--arm1-csv", str(p_a1_b),
                    "--out-csv", str(p_out_b),
                    "--stats-json", str(p_st_b),
                ]
                with p_lg_b.open("w", encoding="utf-8") as fl:
                    cp_b = subprocess.run(cmd_b, cwd=str(src_dir), env=gpu_env, stdout=fl, stderr=subprocess.STDOUT, check=False)

                map_a = load_csv_map(p_a1_a) or load_csv_map(p_out_a)
                map_b = load_csv_map(p_a1_b) or load_csv_map(p_out_b)
                st_a = load_stats(p_st_a)
                st_b = load_stats(p_st_b)
                st_a_by = {x["id"]: x for x in st_a}
                st_b_by = {x["id"]: x for x in st_b}

                # Pick strictly better valid cold program (lowest ops, tie-break lowest peak regs)
                chunk_best: dict[str, str] = {}
                chunk_meta: dict[str, dict] = {}
                for pid in c_ids:
                    pa = map_a.get(pid)
                    pb = map_b.get(pid)
                    ka = prog_key(pid, pa) if pa else (999999, 999999)
                    kb = prog_key(pid, pb) if pb else (999999, 999999)
                    if kb < ka and pb is not None:
                        chunk_best[pid] = pb
                        winner = "seedB"
                        best_k = kb
                    elif pa is not None:
                        chunk_best[pid] = pa
                        winner = "tie_seedA" if ka == kb else "seedA"
                        best_k = ka
                    elif pb is not None:
                        chunk_best[pid] = pb
                        winner = "seedB_only"
                        best_k = kb
                    else:
                        winner = "none"
                        best_k = (999999, 999999)

                    chunk_meta[pid] = {
                        "slice": "ind_55_64b",
                        "seedA_ops": ka[0] if ka[0] < 999999 else None,
                        "seedA_peak": ka[1] if ka[0] < 999999 else None,
                        "seedA_mode": st_a_by.get(pid, {}).get("winning_pass_kind"),
                        "seedA_fullk_best": st_a_by.get(pid, {}).get("fullk_best_ops"),
                        "seedA_ep2_best": st_a_by.get(pid, {}).get("epoch2_best_ops"),
                        "seedB_ops": kb[0] if kb[0] < 999999 else None,
                        "seedB_peak": kb[1] if kb[0] < 999999 else None,
                        "seedB_mode": st_b_by.get(pid, {}).get("winning_pass_kind"),
                        "seedB_fullk_best": st_b_by.get(pid, {}).get("fullk_best_ops"),
                        "seedB_ep2_best": st_b_by.get(pid, {}).get("epoch2_best_ops"),
                        "seed_winner": winner,
                        "arm1_best_ops": best_k[0] if best_k[0] < 999999 else None,
                        "arm1_best_peak": best_k[1] if best_k[0] < 999999 else None,
                    }

                warm_ids = [pid for pid in c_ids if pid in chunk_best]
                write_csv(p_best, warm_ids, chunk_best)

                # GPU Warm (55s, 5 rounds)
                cp_w_rc = 0
                map_w: dict[str, str] = {}
                st_w: list[dict] = []
                if warm_ids:
                    cmd_w = [
                        bin_path,
                        "--puzzles", str(puzzles_csv),
                        "--ids", ",".join(warm_ids),
                        "--warm-only",
                        "--init-csv", str(p_best),
                        "--warm-sec", str(IND_WARM_SEC),
                        "--warm-rounds", str(IND_WARM_ROUNDS),
                        "--beam-states", str(BEAM_STATES),
                        "--soft-peak-cap", str(IND_SOFT_PK_A),
                        "--max-remat-ops", str(IND_MAX_REMAT),
                        "--bloom-mb", str(BLOOM_MB),
                        "--beam-width", str(BEAM_WIDTH),
                        "--expand-width", str(EXPAND_WIDTH),
                        "--range-radius", str(RANGE_RADIUS),
                        "--gpu", str(gpu_idx),
                        "--seed", str(seed_w),
                        "--out-csv", str(p_a2a),
                        "--stats-json", str(p_st_w),
                    ]
                    with p_lg_w.open("w", encoding="utf-8") as fl:
                        cp_w = subprocess.run(cmd_w, cwd=str(src_dir), env=gpu_env, stdout=fl, stderr=subprocess.STDOUT, check=False)
                    cp_w_rc = cp_w.returncode
                    map_w = load_csv_map(p_a2a)
                    st_w = load_stats(p_st_w)

                dt_c = round(time.perf_counter() - t_c0, 2)
                for tag_l, lp, rc_l in [("SeedA", p_lg_a, cp_a.returncode), ("SeedB", p_lg_b, cp_b.returncode), ("Warm", p_lg_w, cp_w_rc)]:
                    txt = lp.read_text(encoding="utf-8", errors="replace") if lp.is_file() else ""
                    flog.write(f"=== IND Chunk {ci} {tag_l} rc={rc_l} ===\n{txt}\n")
                    for ln in txt.splitlines():
                        if ln.startswith("[GPU ") or ln.startswith("[DONE ") or "[ERROR]" in ln:
                            print(f"  [{tag_l}] {ln}", flush=True)
                flog.flush()

                done_on_gpu += len(warm_ids)
                with lock:
                    arm1_seedA_map.update(map_a)
                    arm1_seedB_map.update(map_b)
                    seed_meta.update(chunk_meta)
                    stats_seedA_list.extend(st_a)
                    stats_seedB_list.extend(st_b)
                    stats_warm_list.extend(st_w)
                    for pid in c_ids:
                        cand = chunk_best.get(pid)
                        if cand is not None:
                            arm1_map[pid] = cand
                        if pid in map_w:
                            if cand is None or prog_key(pid, map_w[pid]) <= prog_key(pid, cand):
                                cand = map_w[pid]
                        if cand is not None:
                            arm2a_map[pid] = cand

                    write_csv(out_dir / "arm1_seedA.csv", ordered_ids, arm1_seedA_map)
                    write_csv(out_dir / "arm1_seedB.csv", ordered_ids, arm1_seedB_map)
                    write_csv(out_dir / "arm1_cold.csv", ordered_ids, arm1_map)
                    write_csv(out_dir / "arm2a_cold_gpuwarm.csv", ordered_ids, arm2a_map)
                    write_csv(ckpt_dir / f"ckpt_g{gpu_idx}_n{done_on_gpu:02d}_arm1.csv", ordered_ids, arm1_map)
                    write_csv(ckpt_dir / f"ckpt_g{gpu_idx}_n{done_on_gpu:02d}_arm2a.csv", ordered_ids, arm2a_map)

                    cinfo = {
                        "gpu": gpu_idx,
                        "kind": "ind_55_64b",
                        "chunk": ci,
                        "n_puzzles": len(c_ids),
                        "rc_seedA": cp_a.returncode,
                        "rc_seedB": cp_b.returncode,
                        "rc_warm": cp_w_rc,
                        "wall_sec": dt_c,
                        "elapsed_total_sec": round(time.perf_counter() - t_all, 2),
                        "solved_total": len(arm2a_map),
                        "arm1_sum_ops": sum(prog_len(v) for v in arm1_map.values()),
                        "arm2a_sum_ops": sum(prog_len(v) for v in arm2a_map.values()),
                    }
                    chunk_timings.append(cinfo)
                    (ckpt_dir / "progress.json").write_text(
                        json.dumps({"gpu_chunks": chunk_timings}, indent=2) + "\n", encoding="utf-8"
                    )
                    print(
                        f"[CKPT GPU{gpu_idx} IND c{ci+1}/{len(ind_chunks)}] rc=({cp_a.returncode},{cp_b.returncode},{cp_w_rc}) "
                        f"dt={dt_c}s | solved={cinfo['solved_total']}/{len(ordered_ids)} "
                        f"arm1={cinfo['arm1_sum_ops']} arm2a={cinfo['arm2a_sum_ops']} elapsed={cinfo['elapsed_total_sec']}s",
                        flush=True,
                    )

            # --- 1B. 36-45b Mixed r<2.0: Cold (110s) + GPU Warm (45s, 4r) ---
            for ci, c_ids in enumerate(mix_chunks):
                elapsed_now = time.perf_counter() - t_all
                if elapsed_now > GPU_PHASE_GUARD_SEC:
                    msg = f"[GUARD GPU{gpu_idx}] Elapsed {elapsed_now:.1f}s > {GPU_PHASE_GUARD_SEC}s before mix chunk {ci}; stopping."
                    print(msg, flush=True)
                    flog.write(msg + "\n")
                    flog.flush()
                    break

                seed_m = MIX_SEED_BASE + shard_idx * 50000 + gpu_idx * 10000 + 5000 + ci * 1009
                p_a1 = ckpt_dir / f"mix_arm1_g{gpu_idx}_c{ci}.csv"
                p_a2a = ckpt_dir / f"mix_arm2a_g{gpu_idx}_c{ci}.csv"
                p_st = ckpt_dir / f"stats_mix_g{gpu_idx}_c{ci}.json"
                p_lg = ckpt_dir / f"log_mix_g{gpu_idx}_c{ci}.log"

                print(f"=== [GPU{gpu_idx} MIX Chunk {ci+1}/{len(mix_chunks)}] n={len(c_ids)} ids={c_ids} @ t={elapsed_now:.1f}s ===", flush=True)
                t_c0 = time.perf_counter()
                cmd_m = [
                    bin_path,
                    "--puzzles", str(puzzles_csv),
                    "--ids", ",".join(c_ids),
                    "--cold-sec", str(MIX_COLD_SEC),
                    "--warm-sec", str(MIX_WARM_SEC),
                    "--warm-rounds", str(MIX_WARM_ROUNDS),
                    "--beam-states", str(BEAM_STATES),
                    "--branch-per-state", str(BRANCH_PER_STATE),
                    "--reg-cap", str(REG_CAP),
                    "--soft-peak-cap", str(MIX_SOFT_PK),
                    "--max-remat-ops", str(MIX_MAX_REMAT),
                    "--probe-targets", str(PROBE_TARGETS),
                    "--bloom-mb", str(BLOOM_MB),
                    "--beam-width", str(BEAM_WIDTH),
                    "--expand-width", str(EXPAND_WIDTH),
                    "--range-radius", str(RANGE_RADIUS),
                    "--alpha", str(MIX_ALPHA),
                    "--gpu", str(gpu_idx),
                    "--seed", str(seed_m),
                    "--arm1-csv", str(p_a1),
                    "--out-csv", str(p_a2a),
                    "--stats-json", str(p_st),
                ]
                with p_lg.open("w", encoding="utf-8") as fl:
                    cp_m = subprocess.run(cmd_m, cwd=str(src_dir), env=gpu_env, stdout=fl, stderr=subprocess.STDOUT, check=False)
                dt_c = round(time.perf_counter() - t_c0, 2)

                txt = p_lg.read_text(encoding="utf-8", errors="replace") if p_lg.is_file() else ""
                flog.write(f"=== MIX Chunk {ci} rc={cp_m.returncode} dt={dt_c}s ===\n{txt}\n")
                flog.flush()
                for ln in txt.splitlines():
                    if ln.startswith("[GPU ") or ln.startswith("[DONE ") or "[ERROR]" in ln:
                        print(f"  [Mix] {ln}", flush=True)

                c_a1 = load_csv_map(p_a1)
                c_a2a = load_csv_map(p_a2a)
                c_st = load_stats(p_st)
                c_st_by = {x["id"]: x for x in c_st}

                done_on_gpu += len(c_a2a)
                with lock:
                    stats_mix_list.extend(c_st)
                    for pid in c_ids:
                        if pid in c_a1:
                            arm1_map[pid] = c_a1[pid]
                        cand = c_a1.get(pid)
                        if pid in c_a2a:
                            if cand is None or prog_key(pid, c_a2a[pid]) <= prog_key(pid, cand):
                                cand = c_a2a[pid]
                        if cand is not None:
                            arm2a_map[pid] = cand
                        k1 = prog_key(pid, arm1_map[pid]) if pid in arm1_map else (999999, 999999)
                        seed_meta[pid] = {
                            "slice": "mix_36_45b",
                            "seedA_ops": k1[0] if k1[0] < 999999 else None,
                            "seedA_peak": k1[1] if k1[0] < 999999 else None,
                            "seedA_mode": c_st_by.get(pid, {}).get("winning_pass_kind"),
                            "seedA_fullk_best": c_st_by.get(pid, {}).get("fullk_best_ops"),
                            "seedA_ep2_best": c_st_by.get(pid, {}).get("epoch2_best_ops"),
                            "seedB_ops": None,
                            "seedB_peak": None,
                            "seedB_mode": None,
                            "seed_winner": "single_seed",
                            "arm1_best_ops": k1[0] if k1[0] < 999999 else None,
                            "arm1_best_peak": k1[1] if k1[0] < 999999 else None,
                        }

                    write_csv(out_dir / "arm1_cold.csv", ordered_ids, arm1_map)
                    write_csv(out_dir / "arm2a_cold_gpuwarm.csv", ordered_ids, arm2a_map)
                    write_csv(ckpt_dir / f"ckpt_g{gpu_idx}_n{done_on_gpu:02d}_arm1.csv", ordered_ids, arm1_map)
                    write_csv(ckpt_dir / f"ckpt_g{gpu_idx}_n{done_on_gpu:02d}_arm2a.csv", ordered_ids, arm2a_map)

                    cinfo = {
                        "gpu": gpu_idx,
                        "kind": "mix_36_45b",
                        "chunk": ci,
                        "n_puzzles": len(c_ids),
                        "rc": cp_m.returncode,
                        "wall_sec": dt_c,
                        "elapsed_total_sec": round(time.perf_counter() - t_all, 2),
                        "solved_total": len(arm2a_map),
                        "arm1_sum_ops": sum(prog_len(v) for v in arm1_map.values()),
                        "arm2a_sum_ops": sum(prog_len(v) for v in arm2a_map.values()),
                    }
                    chunk_timings.append(cinfo)
                    (ckpt_dir / "progress.json").write_text(
                        json.dumps({"gpu_chunks": chunk_timings}, indent=2) + "\n", encoding="utf-8"
                    )
                    print(
                        f"[CKPT GPU{gpu_idx} MIX c{ci+1}/{len(mix_chunks)}] rc={cp_m.returncode} dt={dt_c}s | "
                        f"solved={cinfo['solved_total']}/{len(ordered_ids)} arm1={cinfo['arm1_sum_ops']} "
                        f"arm2a={cinfo['arm2a_sum_ops']} elapsed={cinfo['elapsed_total_sec']}s",
                        flush=True,
                    )

    th0 = threading.Thread(target=gpu_worker, args=(0,), daemon=False)
    th1 = threading.Thread(target=gpu_worker, args=(1,), daemon=False)
    th0.start()
    th1.start()
    th0.join()
    th1.join()

    wall_gpu = round(time.perf_counter() - t_gpu_start, 2)
    solved_ordered = [pid for pid in ordered_ids if pid in arm2a_map]
    print(f"=== Step 1 GPU phase complete: solved={len(solved_ordered)}/{len(ordered_ids)} wall_gpu={wall_gpu}s ===", flush=True)

    if not solved_ordered:
        print("[FATAL] Zero puzzles solved in Step 1!", flush=True)
        return 1

    # =========================================================================
    # Step 2 (PURE COLD): Arm 2b — Post-Cold triwalk_v9 (--no-cold-island --soft-reg-cap 52)
    #   2 concurrent 2-thread workers on the 4-core host (Worker 0 = GPU0 ids, Worker 1 = GPU1 ids)
    #   75s/pz for ind_55_64b, 60s/pz for mix_36_45b (~21.8 min wall!)
    # =========================================================================
    tw9_bin = str(tw9_dir / "triwalk_v9")
    tw9_work = work_root / "tw9_arm2b_out"
    tw9_work.mkdir(parents=True, exist_ok=True)
    tw9_env = dict(env)
    tw9_env["OMP_NUM_THREADS"] = "2"

    elapsed_before_tw9 = time.perf_counter() - t_all
    avail_for_tw9 = max(0.0, TOTAL_TARGET_GUARD_SEC - elapsed_before_tw9 - 90.0)
    # Estimate max per-worker nominal TW9 duration
    w0_ind = [pid for pid in gpu_ind_ids[0] if pid in arm2a_map]
    w0_mix = [pid for pid in gpu_mix_ids[0] if pid in arm2a_map]
    w1_ind = [pid for pid in gpu_ind_ids[1] if pid in arm2a_map]
    w1_mix = [pid for pid in gpu_mix_ids[1] if pid in arm2a_map]
    nom_w = max(
        len(w0_ind) * IND_TW9_SEC + len(w0_mix) * MIX_TW9_SEC,
        len(w1_ind) * IND_TW9_SEC + len(w1_mix) * MIX_TW9_SEC,
        1,
    )
    scale = min(1.0, avail_for_tw9 / float(nom_w)) if avail_for_tw9 > 0 else 0.5
    ind_tw9_sec = max(30, int(round(IND_TW9_SEC * scale)))
    mix_tw9_sec = max(25, int(round(MIX_TW9_SEC * scale)))
    print(
        f"=== Step 2 TW9 setup: solved={len(solved_ordered)} elapsed={elapsed_before_tw9:.1f}s "
        f"avail={avail_for_tw9:.1f}s nom={nom_w}s -> ind_tw9={ind_tw9_sec}s mix_tw9={mix_tw9_sec}s ===",
        flush=True,
    )

    arm2b_raw_map: dict[str, str] = {}
    tw9_chunk_stats: list[dict] = []
    tw9_errors: list[int] = []
    t_tw9_start = time.perf_counter()

    def tw9_worker(w_idx: int, ind_ids: list[str], mix_ids: list[str]) -> None:
        jobs: list[tuple[str, list[str], int]] = []
        for ci, c_ids in enumerate(chunk_list(ind_ids, 5)):
            jobs.append((f"ind_c{ci}", c_ids, ind_tw9_sec))
        if mix_ids:
            jobs.append(("mix_c0", mix_ids, mix_tw9_sec))

        w_log = out_dir / f"arm2b_tw9_w{w_idx}.log"
        with w_log.open("w", encoding="utf-8") as ftw:
            for ji, (tag, tids, sec) in enumerate(jobs):
                elapsed_now = time.perf_counter() - t_all
                if elapsed_now > TOTAL_TARGET_GUARD_SEC - 60:
                    msg = f"[GUARD TW9 W{w_idx}] Elapsed {elapsed_now:.1f}s near guard {TOTAL_TARGET_GUARD_SEC}s before {tag}; stopping."
                    print(msg, flush=True)
                    ftw.write(msg + "\n")
                    break

                c_out_csv = ckpt_dir / f"arm2b_tw9_w{w_idx}_{tag}.csv"
                c_work = tw9_work / f"w{w_idx}_{tag}"
                c_work.mkdir(parents=True, exist_ok=True)
                seed_tw = 610001 + shard_idx * 50000 + w_idx * 10000 + ji * 1000
                cmd_tw9 = [
                    tw9_bin,
                    "--puzzles", str(puzzles_csv),
                    "--init", str(out_dir / "arm2a_cold_gpuwarm.csv"),
                    "--ids", ",".join(tids),
                    "--seconds-per-puzzle", str(sec),
                    "--threads", "2",
                    "--islands", "2",
                    "--seed", str(seed_tw),
                    "--soft-reg-cap", "52",
                    "--no-17d",
                    "--no-move18",
                    "--no-hub-insert",
                    "--no-internal-lll",
                    "--no-midtree-rr",
                    "--no-cold-island",
                    "--out-dir", str(c_work),
                    "--out-csv", str(c_out_csv),
                ]
                print(f"=== [TW9 W{w_idx} {tag}] n={len(tids)} sec={sec}s @ t={elapsed_now:.1f}s ===", flush=True)
                tr = run_cap(cmd_tw9, work_root, tw9_env, timeout=sec * len(tids) + 300)
                ftw.write(f"=== W{w_idx} {tag} rc={tr['returncode']} dt={tr['elapsed_sec']}s ===\n{tr['stdout']}\n{tr['stderr']}\n")
                ftw.flush()

                c_map = load_csv_map(c_out_csv)
                with lock:
                    if tr["returncode"] != 0:
                        tw9_errors.append(tr["returncode"])
                    arm2b_raw_map.update(c_map)

                    arm2_best_tmp = {}
                    for pid in solved_ordered:
                        cand = arm1_map.get(pid)
                        if pid in arm2a_map and (cand is None or prog_key(pid, arm2a_map[pid]) <= prog_key(pid, cand)):
                            cand = arm2a_map[pid]
                        if pid in arm2b_raw_map and (cand is None or prog_key(pid, arm2b_raw_map[pid]) < prog_key(pid, cand)):
                            cand = arm2b_raw_map[pid]
                        if cand is not None:
                            arm2_best_tmp[pid] = cand

                    write_csv(out_dir / "arm2b_tw9_raw.csv", ordered_ids, arm2b_raw_map)
                    write_csv(out_dir / "arm2_cold_polished.csv", ordered_ids, arm2_best_tmp)

                    st_rec = {
                        "worker": w_idx,
                        "tag": tag,
                        "n_puzzles": len(tids),
                        "sec_per_puzzle": sec,
                        "rc": tr["returncode"],
                        "wall_sec": tr["elapsed_sec"],
                        "elapsed_total_sec": round(time.perf_counter() - t_all, 2),
                        "tw9_done_count": len(arm2b_raw_map),
                        "arm2_best_sum_ops": sum(prog_len(v) for v in arm2_best_tmp.values()),
                    }
                    tw9_chunk_stats.append(st_rec)
                    (ckpt_dir / "progress.json").write_text(
                        json.dumps({"gpu_chunks": chunk_timings, "tw9_chunks": tw9_chunk_stats}, indent=2) + "\n",
                        encoding="utf-8",
                    )
                    print(
                        f"[CKPT TW9 W{w_idx} {tag}] rc={tr['returncode']} dt={tr['elapsed_sec']}s | "
                        f"done={len(arm2b_raw_map)}/{len(solved_ordered)} arm2_sum={st_rec['arm2_best_sum_ops']} "
                        f"elapsed={st_rec['elapsed_total_sec']}s",
                        flush=True,
                    )

    tw_th0 = threading.Thread(target=tw9_worker, args=(0, w0_ind, w0_mix), daemon=False)
    tw_th1 = threading.Thread(target=tw9_worker, args=(1, w1_ind, w1_mix), daemon=False)
    tw_th0.start()
    tw_th1.start()
    tw_th0.join()
    tw_th1.join()
    wall_tw9 = round(time.perf_counter() - t_tw9_start, 2)

    # =========================================================================
    # Step 3: Final Monotone Merge & Shard Summary
    # =========================================================================
    arm2_best: dict[str, str] = {}
    per_puzzle_lens: dict[str, dict] = {}
    for pid in solved_ordered:
        k1 = prog_key(pid, arm1_map[pid]) if pid in arm1_map else None
        k2a = prog_key(pid, arm2a_map[pid]) if pid in arm2a_map else None
        cand = arm1_map.get(pid)
        best_k = k1
        src = "arm1_cold"
        if pid in arm2a_map and (best_k is None or k2a <= best_k):
            cand = arm2a_map[pid]
            best_k = k2a
            src = "arm2a_gpuwarm"
        k2b = None
        if pid in arm2b_raw_map:
            k2b = prog_key(pid, arm2b_raw_map[pid])
            if best_k is None or k2b < best_k:
                cand = arm2b_raw_map[pid]
                best_k = k2b
                src = "arm2b_tw9"
        arm2_best[pid] = cand
        sm = seed_meta.get(pid, {})
        per_puzzle_lens[pid] = {
            **sm,
            "arm1_ops": k1[0] if k1 else None,
            "arm1_peak": k1[1] if k1 else None,
            "arm2a_ops": k2a[0] if k2a else None,
            "arm2a_peak": k2a[1] if k2a else None,
            "arm2b_raw_ops": k2b[0] if k2b else None,
            "arm2b_raw_peak": k2b[1] if k2b else None,
            "arm2_ops": best_k[0] if best_k else None,
            "arm2_peak": best_k[1] if best_k else None,
            "best_src": src,
        }

    write_csv(out_dir / "arm1_cold.csv", ordered_ids, arm1_map)
    write_csv(out_dir / "arm2a_cold_gpuwarm.csv", ordered_ids, arm2a_map)
    write_csv(out_dir / "arm2b_tw9_raw.csv", ordered_ids, arm2b_raw_map)
    write_csv(out_dir / "arm2_cold_polished.csv", ordered_ids, arm2_best)

    gpu_rc_nonzero = sum(
        1 for c in chunk_timings
        if c.get("rc", 0) != 0 or c.get("rc_seedA", 0) != 0 or c.get("rc_seedB", 0) != 0 or c.get("rc_warm", 0) != 0
    )
    summary = {
        "batch_id": "wave31_regbeam_v5_ind60_mix14",
        "shard_index": shard_idx,
        "solved_count": len(solved_ordered),
        "expected_count": len(ordered_ids),
        "tw9_done_count": len(arm2b_raw_map),
        "config": {
            "ind_cold_sec": IND_COLD_SEC,
            "ind_warm_sec": IND_WARM_SEC,
            "ind_warm_rounds": IND_WARM_ROUNDS,
            "ind_alpha_a": IND_ALPHA_A,
            "ind_alpha_b": IND_ALPHA_B,
            "ind_soft_pk_a": IND_SOFT_PK_A,
            "ind_soft_pk_b": IND_SOFT_PK_B,
            "ind_max_remat": IND_MAX_REMAT,
            "ind_tw9_sec_used": ind_tw9_sec,
            "mix_cold_sec": MIX_COLD_SEC,
            "mix_warm_sec": MIX_WARM_SEC,
            "mix_warm_rounds": MIX_WARM_ROUNDS,
            "mix_soft_pk": MIX_SOFT_PK,
            "mix_max_remat": MIX_MAX_REMAT,
            "mix_tw9_sec_used": mix_tw9_sec,
            "bloom_mb": BLOOM_MB,
            "beam_width": BEAM_WIDTH,
            "beam_states": BEAM_STATES,
            "tw9_workers": 2,
            "tw9_threads_per_worker": 2,
            "tw9_soft_reg_cap": 52,
        },
        "build": build_report,
        "timings": {
            "wall_build_sec": wall_build,
            "wall_gpu_sec": wall_gpu,
            "wall_arm2b_tw9_sec": wall_tw9,
            "wall_total_sec": round(time.perf_counter() - t_all, 2),
        },
        "gpu_chunks": chunk_timings,
        "tw9_chunks": tw9_chunk_stats,
        "rc": {"gpu_nonzero_chunks": gpu_rc_nonzero, "tw9_errors": tw9_errors},
        "per_puzzle_lens": per_puzzle_lens,
        "stats_seedA": stats_seedA_list,
        "stats_seedB": stats_seedB_list,
        "stats_warm": stats_warm_list,
        "stats_mix": stats_mix_list,
    }
    (out_dir / "shard_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(
        f"=== WAVE 31 SHARD {shard_idx} COMPLETE: solved={len(solved_ordered)}/{len(ordered_ids)} "
        f"tw9={len(arm2b_raw_map)}/{len(solved_ordered)} wall={summary['timings']['wall_total_sec']}s ===",
        flush=True,
    )
    return 0 if (gpu_rc_nonzero == 0 and not tw9_errors and len(solved_ordered) == len(ordered_ids)) else 1


if __name__ == "__main__":
    sys.exit(main())
'''


def stage_dataset(username: str, selected: List[Dict], plan: Dict) -> dict:
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    runner_path = RUN_DIR / "shard_runner.py"
    runner_path.write_text(SHARD_RUNNER_SRC, encoding="utf-8")

    # Pure cold isolation: upload ONLY puzzle IDs & shard/GPU routing (ZERO Head ops/solutions!)
    plan_path = RUN_DIR / "puzzle_plan.json"
    plan_path.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")

    # Save full local cohort metadata (NOT uploaded to Kaggle)
    (RUN_DIR / "cohort_meta_local.json").write_text(json.dumps(selected, indent=2) + "\n", encoding="utf-8")

    staged = build_staged_dataset(
        slug=DATASET_SLUG,
        title=DATASET_TITLE,
        username=username,
        includes=[
            "cuda/regbeam_v5_gpu",
            "cpp/include/verifier.hpp",
            "cpp/scheduler/reg_sched.hpp",
            "cpp/triwalk_v9",
            "src/__init__.py",
            "src/verifier.py",
        ],
        extra_files=[
            (runner_path, "runners/shard_runner.py"),
            (plan_path, "runners/puzzle_plan.json"),
        ],
    )
    return staged


def replay_value_set(starts: List[int], prog_json: str) -> Set[int]:
    regs: Dict[int, int] = {i: v for i, v in enumerate(starts)}
    vals: Set[int] = set(starts)
    for op, i, j, d in json.loads(prog_json):
        a = regs[i]
        b = regs[j]
        if op == "+":
            v = a + b
        elif op == "-":
            v = a - b
        elif op == "*":
            v = a * b
        elif op == "/":
            v = a // b
        else:
            raise ValueError(f"Bad op {op}")
        regs[d] = v
        vals.add(v)
    return vals


def jaccard_dist(a: Set[int], b: Set[int]) -> float:
    u = a | b
    if not u:
        return 0.0
    return 1.0 - (len(a & b) / len(u))


def analyze_and_verify() -> int:
    from src.verifier import load_puzzles, verify_program

    selected, _ = select_target_cohort()
    ordered_all = [x["id"] for x in selected]
    meta_by_id = {x["id"]: x for x in selected}
    pz_objs = load_puzzles(PUZZLES_CSV)

    starts_by_id: Dict[str, List[int]] = {}
    with PUZZLES_CSV.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row["id"] in meta_by_id:
                starts_by_id[row["id"]] = json.loads(row["starting_values"])

    head_map = load_csv_map(HEAD_CSV)
    arm1_map = load_csv_map(RUN_DIR / "arm1_cold.csv")
    arm2a_map = load_csv_map(RUN_DIR / "arm2a_cold_gpuwarm.csv")
    arm2_map = load_csv_map(RUN_DIR / "arm2_cold_polished.csv")

    ver_results = {}
    all_ok = True
    for label, fname in [
        ("arm1", "arm1_cold.csv"),
        ("arm2a", "arm2a_cold_gpuwarm.csv"),
        ("arm2", "arm2_cold_polished.csv"),
    ]:
        csv_path = RUN_DIR / fname
        if not csv_path.is_file():
            print(f"[ERROR] Missing {csv_path}")
            all_ok = False
            continue
        cp = subprocess.run(
            [
                sys.executable, "-m", "src.verifier",
                "--submission", str(csv_path),
                "--puzzles", str(PUZZLES_CSV),
                "--allow-partial",
                "--json",
            ],
            cwd=str(WORKSPACE_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        if cp.returncode != 0:
            print(f"[FAIL] src.verifier failed on {fname} (rc={cp.returncode}):\n{cp.stdout}\n{cp.stderr}")
            all_ok = False
        else:
            parsed = json.loads(cp.stdout)
            ver_results[label] = parsed
            print(
                f"[VERIFIED] {fname}: valid={parsed.get('valid_puzzles')}/{parsed.get('total_puzzles')} "
                f"total_ops={parsed.get('total_ops')} peak_max={parsed.get('max_peak_live_regs')}"
            )

    # Load shard summaries for Seed A/B & QR telemetry
    shard_summaries = {}
    per_pz_shard = {}
    qr_stats_seedA = {}
    qr_stats_seedB = {}
    qr_stats_warm = {}
    qr_stats_mix = {}
    for s in (0, 1):
        sp = RUN_DIR / f"shard{s}" / "shard_summary.json"
        if sp.is_file():
            sd = json.loads(sp.read_text(encoding="utf-8"))
            shard_summaries[f"shard{s}"] = {
                "solved_count": sd.get("solved_count"),
                "expected_count": sd.get("expected_count"),
                "tw9_done_count": sd.get("tw9_done_count"),
                "timings": sd.get("timings"),
                "rc": sd.get("rc"),
                "config": sd.get("config"),
            }
            for pid, info in sd.get("per_puzzle_lens", {}).items():
                per_pz_shard[pid] = info
            for x in sd.get("stats_seedA", []):
                qr_stats_seedA[x["id"]] = x
            for x in sd.get("stats_seedB", []):
                qr_stats_seedB[x["id"]] = x
            for x in sd.get("stats_warm", []):
                qr_stats_warm[x["id"]] = x
            for x in sd.get("stats_mix", []):
                qr_stats_mix[x["id"]] = x

    rows_out = []
    winners: Dict[str, str] = {}
    winner_details = []

    slice_stats = {
        "ind_55_64b": {
            "count": 0, "head_ops": 0, "arm1_ops": 0, "arm2a_ops": 0, "arm2_ops": 0,
            "strict_ops_wins": 0, "eq_ops_pk_wins": 0, "ops_saved": 0,
            "head_pk48": 0, "post_pk48": 0, "pk48_cleared": 0, "pk48_introduced": 0,
            "monolithic_seedA": 0, "monolithic_seedB": 0, "monolithic_either": 0, "monolithic_both": 0,
            "monolithic_selected": 0, "seedA_won": 0, "seedB_won": 0, "seed_tie": 0,
        },
        "mix_36_45b": {
            "count": 0, "head_ops": 0, "arm1_ops": 0, "arm2a_ops": 0, "arm2_ops": 0,
            "strict_ops_wins": 0, "eq_ops_pk_wins": 0, "ops_saved": 0,
            "head_pk48": 0, "post_pk48": 0, "pk48_cleared": 0, "pk48_introduced": 0,
            "monolithic_selected": 0,
        },
    }

    for pid in ordered_all:
        if pid not in arm2_map:
            print(f"[WARN] Missing {pid} in arm2_cold_polished.csv")
            all_ok = False
            continue
        m = meta_by_id[pid]
        sl = m["slice"]
        ss = slice_stats[sl]
        vr_h = verify_program(pz_objs[pid], head_map[pid])
        vr_1 = verify_program(pz_objs[pid], arm1_map[pid])
        vr_2a = verify_program(pz_objs[pid], arm2a_map[pid])
        vr_2 = verify_program(pz_objs[pid], arm2_map[pid])
        assert vr_h.valid and vr_1.valid and vr_2a.valid and vr_2.valid

        # Pick best candidate among arm1, arm2a, arm2 (arm2 is already monotone best, double-check)
        cand_prog = arm2_map[pid]
        cand_vr = vr_2
        for p_c, v_c in [(arm2a_map[pid], vr_2a), (arm1_map[pid], vr_1)]:
            if (v_c.length, v_c.peak_live_regs) < (cand_vr.length, cand_vr.peak_live_regs):
                cand_prog = p_c
                cand_vr = v_c

        ss["count"] += 1
        ss["head_ops"] += vr_h.length
        ss["arm1_ops"] += vr_1.length
        ss["arm2a_ops"] += vr_2a.length
        ss["arm2_ops"] += cand_vr.length
        if vr_h.peak_live_regs >= 48:
            ss["head_pk48"] += 1

        is_ops_win = cand_vr.length < vr_h.length
        is_pk_win = (cand_vr.length == vr_h.length) and (cand_vr.peak_live_regs < vr_h.peak_live_regs)
        is_strict_win = is_ops_win or is_pk_win

        post_pk = cand_vr.peak_live_regs if is_strict_win else vr_h.peak_live_regs
        if post_pk >= 48:
            ss["post_pk48"] += 1
        if is_strict_win:
            if vr_h.peak_live_regs >= 48 and cand_vr.peak_live_regs < 48:
                ss["pk48_cleared"] += 1
            if vr_h.peak_live_regs < 48 and cand_vr.peak_live_regs >= 48:
                ss["pk48_introduced"] += 1

        jac = round(jaccard_dist(replay_value_set(starts_by_id[pid], head_map[pid]),
                                 replay_value_set(starts_by_id[pid], cand_prog)), 4)

        sp_info = per_pz_shard.get(pid, {})
        mode_a = sp_info.get("seedA_mode") or ""
        mode_b = sp_info.get("seedB_mode") or ""
        sw = sp_info.get("seed_winner") or ""
        sel_mode = mode_b if sw == "seedB" else mode_a

        if sl == "ind_55_64b":
            mono_a = mode_a.startswith("fullk")
            mono_b = mode_b.startswith("fullk")
            if mono_a:
                ss["monolithic_seedA"] += 1
            if mono_b:
                ss["monolithic_seedB"] += 1
            if mono_a or mono_b:
                ss["monolithic_either"] += 1
            if mono_a and mono_b:
                ss["monolithic_both"] += 1
            if sel_mode.startswith("fullk"):
                ss["monolithic_selected"] += 1
            if sw == "seedA":
                ss["seedA_won"] += 1
            elif sw == "seedB":
                ss["seedB_won"] += 1
            elif sw == "tie_seedA":
                ss["seed_tie"] += 1
        else:
            if sel_mode.startswith("fullk"):
                ss["monolithic_selected"] += 1

        if is_strict_win:
            winners[pid] = cand_prog
            if is_ops_win:
                ss["strict_ops_wins"] += 1
                ss["ops_saved"] += (vr_h.length - cand_vr.length)
            else:
                ss["eq_ops_pk_wins"] += 1
            winner_details.append({
                "id": pid,
                "slice": sl,
                "max_bits": m["max_bits"],
                "vl_maxT": m["vl_maxT"],
                "head_ops": vr_h.length,
                "head_pk": vr_h.peak_live_regs,
                "new_ops": cand_vr.length,
                "new_pk": cand_vr.peak_live_regs,
                "delta_ops": cand_vr.length - vr_h.length,
                "delta_pk": cand_vr.peak_live_regs - vr_h.peak_live_regs,
                "seed_winner": sw,
                "selected_mode": sel_mode,
                "best_src": sp_info.get("best_src"),
                "jaccard": jac,
            })

        # QR telemetry for this puzzle
        qa = qr_stats_seedA.get(pid)
        qb = qr_stats_seedB.get(pid)
        qw = qr_stats_warm.get(pid)
        qm = qr_stats_mix.get(pid)
        qr_ver = 0
        qr_wins = 0
        qr_ms = 0.0
        for rec in (qa, qb, qw, qm):
            if rec:
                eng = rec.get("engine", {})
                qr_ver += int(eng.get("qr_verified_chains", 0))
                qr_wins += int(rec.get("qr_selected_wins", 0))
                qr_ms += float(eng.get("qr_d1_ms", 0.0)) + float(eng.get("qr_d2_ms", 0.0))

        rows_out.append({
            "id": pid,
            "slice": sl,
            "shard": m["shard"],
            "gpu": m["gpu"],
            "max_bits": m["max_bits"],
            "vl_maxT": m["vl_maxT"],
            "head_ops": vr_h.length,
            "head_pk": vr_h.peak_live_regs,
            "seedA_ops": sp_info.get("seedA_ops"),
            "seedA_pk": sp_info.get("seedA_peak"),
            "seedA_mode": mode_a,
            "seedB_ops": sp_info.get("seedB_ops"),
            "seedB_pk": sp_info.get("seedB_peak"),
            "seedB_mode": mode_b,
            "seed_winner": sw,
            "selected_mode": sel_mode,
            "arm1_ops": vr_1.length,
            "arm1_pk": vr_1.peak_live_regs,
            "arm2a_ops": vr_2a.length,
            "arm2a_pk": vr_2a.peak_live_regs,
            "arm2_ops": cand_vr.length,
            "arm2_pk": cand_vr.peak_live_regs,
            "delta_ops": cand_vr.length - vr_h.length,
            "delta_pk": cand_vr.peak_live_regs - vr_h.peak_live_regs,
            "strict_win": is_strict_win,
            "win_type": "ops" if is_ops_win else ("eq_ops_pk" if is_pk_win else "none"),
            "best_src": sp_info.get("best_src"),
            "jaccard": jac,
            "qr_verified": qr_ver,
            "qr_selected_wins": qr_wins,
            "qr_ms": round(qr_ms, 1),
        })

    winner_details.sort(key=lambda x: (x["delta_ops"], x["delta_pk"], x["id"]))

    # Write strict winners CSV
    win_csv = RUN_DIR / "winners_v5_ind60_mix14.csv"
    with win_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "program"])
        for pid in ordered_all:
            if pid in winners:
                w.writerow([pid, winners[pid]])
    print(f"[WINNERS] Wrote {len(winners)} strict improvements over Head to {win_csv}")

    if winners:
        cp_w = subprocess.run(
            [
                sys.executable, "-m", "src.verifier",
                "--submission", str(win_csv),
                "--puzzles", str(PUZZLES_CSV),
                "--allow-partial",
                "--json",
            ],
            cwd=str(WORKSPACE_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        if cp_w.returncode != 0:
            print(f"[FAIL] winners_v5_ind60_mix14.csv verifier failed!\n{cp_w.stdout}\n{cp_w.stderr}")
            all_ok = False
        else:
            pw = json.loads(cp_w.stdout)
            ver_results["winners"] = pw
            print(
                f"[VERIFIED] winners_v5_ind60_mix14.csv: valid={pw.get('valid_puzzles')}/{pw.get('total_puzzles')} "
                f"total_ops={pw.get('total_ops')} peak_max={pw.get('max_peak_live_regs')}"
            )

    tot_ops_saved = sum(ss["ops_saved"] for ss in slice_stats.values())
    tot_ops_wins = sum(ss["strict_ops_wins"] for ss in slice_stats.values())
    tot_pk_wins = sum(ss["eq_ops_pk_wins"] for ss in slice_stats.values())

    print("\n=== SUMMARY BY SLICE ===")
    for sl, ss in slice_stats.items():
        print(
            f"  {sl}: n={ss['count']} head={ss['head_ops']} arm1={ss['arm1_ops']} arm2a={ss['arm2a_ops']} arm2={ss['arm2_ops']} "
            f"| ops_wins={ss['strict_ops_wins']} (-{ss['ops_saved']} ops) eq_pk_wins={ss['eq_ops_pk_wins']} "
            f"| pk48: {ss['head_pk48']}->{ss['post_pk48']} (cleared={ss['pk48_cleared']}, intro={ss['pk48_introduced']})"
        )
    print(f"=== TOTAL STRICT WINS: {len(winners)} ({tot_ops_wins} ops wins = -{tot_ops_saved} ops, {tot_pk_wins} eq-ops peak wins) ===")

    analysis = {
        "batch_id": BATCH_ID,
        "total_puzzles": len(rows_out),
        "strict_winners_total": len(winners),
        "strict_ops_wins": tot_ops_wins,
        "eq_ops_pk_wins": tot_pk_wins,
        "total_ops_saved": tot_ops_saved,
        "slice_stats": slice_stats,
        "shard_summaries": shard_summaries,
        "top_winners": winner_details[:30],
        "all_winners": winner_details,
        "verifier_summaries": ver_results,
        "rows": rows_out,
    }
    (RUN_DIR / "local_analysis.json").write_text(json.dumps(analysis, indent=2) + "\n", encoding="utf-8")
    return 0 if all_ok else 1
