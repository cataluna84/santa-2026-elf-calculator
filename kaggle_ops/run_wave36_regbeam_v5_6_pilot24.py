#!/usr/bin/env python3
"""Offline wave36 regbeam v5 6 pilot24 recipe. See the RegBeam preparation report for prerequisites."""

from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORKSPACE_ROOT))

from kaggle_ops.package_dataset import build_staged_dataset

csv.field_size_limit(16 * 1024 * 1024)

DATASET_SLUG = Path(__file__).stem.replace("_", "-")
DATASET_TITLE = "Santa 2026 Wave36 RegBeam v5 6 Pilot24"
BATCH_ID = "wave36_regbeam_v5_6_pilot24"

RUN_DIR = WORKSPACE_ROOT / "runs" / BATCH_ID
HEAD_CSV = WORKSPACE_ROOT / "submissions" / "cleanroom_wave8_current.csv"
PUZZLES_CSV = WORKSPACE_ROOT / "data" / "puzzles.csv"
SCORED_META_JSON = WORKSPACE_ROOT / "benchmarks" / "scored_metadata.json"

PRIOR_ANALYSES = {
    "mix5564": ("v3 (W30)", WORKSPACE_ROOT / "runs" / "wave30_regbeam_mix5564" / "local_analysis.json"),
    "mix4654": ("v4 (W30)", WORKSPACE_ROOT / "runs" / "wave30_regbeam_v4_mix3654" / "local_analysis.json"),
    "ind4654": ("v5.0 (W32)", WORKSPACE_ROOT / "runs" / "wave32_regbeam_v5_ind4654" / "local_analysis.json"),
}

STRATA_SPEC = [
    {
        "name": "mix5564",
        "label": "55-64b mixed",
        "family": "mixed",
        "min_bits": 55,
        "max_bits": 64,
        "quantiles": [0, 10, 20, 30, 40, 50, 60, 70],
        "prior_gen": "v3 (W30)",
    },
    {
        "name": "mix4654",
        "label": "46-54b mixed",
        "family": "mixed",
        "min_bits": 46,
        "max_bits": 54,
        "quantiles": [0, 7, 14, 21, 28, 35, 42, 49],
        "prior_gen": "v4 (W30)",
    },
    {
        "name": "ind4654",
        "label": "46-54b independent",
        "family": "independent",
        "min_bits": 46,
        "max_bits": 54,
        "quantiles": [0, 9, 18, 27, 36, 45, 54, 63],
        "prior_gen": "v5.0 (W32)",
    },
]

PILOT_SEED = 560361


SHARD_RUNNER_SRC = r'''#!/usr/bin/env python3
"""Remote Kaggle 2x Tesla T4 GPU shard runner for Wave 36 Track A (RegBeam-v5.6 Pilot 24):
  Pure Cold Isolation — NO Head CSV uploaded, NO TriWalk-v9!
  12 puzzles per shard (6 on GPU0 + 6 on GPU1 concurrently; 2 per stratum per GPU):
    - Exact proven v5.6 flags:
        --cold-sec 115 --warm-sec 140 --warm-rounds 12 --max-remat-ops 70
        --soft-peak-cap 66 --bloom-mb 6144 --beam-width 32768 --expand-width 16384
        --beam-states 6 --branch-per-state 3 --probe-targets 7 --range-radius 128
        --alpha 0.45 --reg-cap 45 --seed 560361
    - Incremental per-puzzle CSV + JSON telemetry checkpoints flushed after every puzzle!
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

COLD_SEC = 115
WARM_SEC = 140
WARM_ROUNDS = 12
SOFT_PEAK_CAP = 66
MAX_REMAT_OPS = 70
BLOOM_MB = 6144
BEAM_WIDTH = 32768
EXPAND_WIDTH = 16384
BEAM_STATES = 6
BRANCH_PER_STATE = 3
PROBE_TARGETS = 7
RANGE_RADIUS = 128
ALPHA_SHARED = 0.45
REG_CAP = 45
PILOT_SEED = 560361


def run_cap(cmd: list[str], cwd: Path, env: dict, timeout: int = 360) -> dict:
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


def load_stats(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    try:
        return json.loads(path.read_text(encoding="utf-8")).get("puzzles", [])
    except Exception:
        return []


def prog_len(prog_json: str) -> int:
    return len(json.loads(prog_json))


def write_csv(path: Path, ids: list[str], prog_map: dict[str, str]) -> None:
    tmp = path.with_suffix(".tmp")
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


def main() -> int:
    t_all = time.perf_counter()
    work_root = Path(os.environ.get("SANTA_WORK_DIR", ".")).resolve()
    out_dir = Path(os.environ.get("SANTA_OUTPUT_DIR", "/kaggle/working")).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    shard_idx = int(os.environ.get("SANTA_SHARD_INDEX", "0"))

    src_dir = work_root / "cuda" / "regbeam_v5_6_gpu"
    plan_path = work_root / "manifests" / "puzzle_plan.json"
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    shard_cfg = plan["shards"][str(shard_idx)]
    ordered_ids: list[str] = shard_cfg["ordered_ids"]
    gpu0_ids: list[str] = shard_cfg["gpu0_ids"]
    gpu1_ids: list[str] = shard_cfg["gpu1_ids"]

    puzzles_csv = find_puzzles_csv(os.environ.get("SANTA_PUZZLES_CSV"))
    env = dict(os.environ)

    smi = run_cap(["nvidia-smi", "--query-gpu=index,name,memory.total,memory.free", "--format=csv"], src_dir, env, 30)
    nvcc_v = run_cap(["nvcc", "--version"], src_dir, env, 30)
    nproc_r = run_cap(["nproc"], src_dir, env, 15)
    print(f"=== WAVE 36 REGBEAM-V5.6 PILOT24 SHARD {shard_idx} ({len(ordered_ids)} puzzles, seed={PILOT_SEED}) ===", flush=True)
    print("=== NVIDIA-SMI ===\n" + smi["stdout"].strip(), flush=True)
    print("=== NVCC ===\n" + nvcc_v["stdout"].strip(), flush=True)
    print("=== NPROC === " + nproc_r["stdout"].strip(), flush=True)
    print(f"=== ROUTING: GPU0={len(gpu0_ids)} {gpu0_ids} | GPU1={len(gpu1_ids)} {gpu1_ids} ===", flush=True)

    t_b0 = time.perf_counter()
    run_cap(["make", "clean"], src_dir, env, 30)
    build_gpu = run_cap(["make", "regbeam_v5_6_gpu"], src_dir, env, 360)
    wall_build = round(time.perf_counter() - t_b0, 2)
    warn_lines = [
        ln for ln in (build_gpu["stderr"] + "\n" + build_gpu["stdout"]).splitlines()
        if "warning:" in ln.lower()
    ]
    print(
        f"=== BUILD regbeam_v5_6_gpu rc={build_gpu['returncode']} dt={wall_build}s warnings={len(warn_lines)} ===",
        flush=True,
    )
    if build_gpu["returncode"] != 0:
        print(build_gpu["stdout"], flush=True)
        print(build_gpu["stderr"], flush=True)
        return 1

    bin_path = str(src_dir / "regbeam_v5_6_gpu")
    gpu_env = dict(env)
    gpu_env["OMP_NUM_THREADS"] = "2"

    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    merge_lock = threading.Lock()

    lane_files = [
        ("gpu0", 0, gpu0_ids, PILOT_SEED),
        ("gpu1", 1, gpu1_ids, PILOT_SEED),
    ]

    def flush_merged_checkpoints() -> tuple[int, int]:
        arm1_all = {}
        arm2_all = {}
        stats_by_id = {}
        for tag, _, _, _ in lane_files:
            arm1_all.update(load_csv_map(out_dir / f"arm1_{tag}.csv"))
            arm2_all.update(load_csv_map(out_dir / f"arm2_{tag}.csv"))
            for st in load_stats(out_dir / f"stats_{tag}.json"):
                if "id" in st:
                    stats_by_id[st["id"]] = st
        ordered_stats = [stats_by_id[pid] for pid in ordered_ids if pid in stats_by_id]
        write_csv(out_dir / "arm1_cold.csv", ordered_ids, arm1_all)
        write_csv(out_dir / "arm2_cold_polished.csv", ordered_ids, arm2_all)
        (ckpt_dir / "shard_stats_live.json").write_text(
            json.dumps({
                "shard_index": shard_idx,
                "solved": len(arm2_all),
                "expected": len(ordered_ids),
                "elapsed_sec": round(time.perf_counter() - t_all, 2),
                "puzzles": ordered_stats,
            }, indent=2) + "\n",
            encoding="utf-8",
        )
        return len(arm1_all), len(arm2_all)

    run_rc: dict[str, int] = {}
    run_dt: dict[str, float] = {}

    def run_inv(tag: str, gpu_id: int, ids: list[str], seed: int) -> int:
        if not ids:
            run_rc[tag] = 0
            run_dt[tag] = 0.0
            return 0
        arm1_p = out_dir / f"arm1_{tag}.csv"
        arm2_p = out_dir / f"arm2_{tag}.csv"
        st_p = out_dir / f"stats_{tag}.json"
        lg_p = out_dir / f"regbeam_{tag}.log"

        cmd = [
            bin_path,
            "--puzzles", str(puzzles_csv),
            "--ids", ",".join(ids),
            "--cold-sec", str(COLD_SEC),
            "--warm-sec", str(WARM_SEC),
            "--warm-rounds", str(WARM_ROUNDS),
            "--beam-states", str(BEAM_STATES),
            "--branch-per-state", str(BRANCH_PER_STATE),
            "--reg-cap", str(REG_CAP),
            "--soft-peak-cap", str(SOFT_PEAK_CAP),
            "--max-remat-ops", str(MAX_REMAT_OPS),
            "--probe-targets", str(PROBE_TARGETS),
            "--bloom-mb", str(BLOOM_MB),
            "--beam-width", str(BEAM_WIDTH),
            "--expand-width", str(EXPAND_WIDTH),
            "--range-radius", str(RANGE_RADIUS),
            "--alpha", str(ALPHA_SHARED),
            "--gpu", str(gpu_id),
            "--seed", str(seed),
            "--arm1-csv", str(arm1_p),
            "--out-csv", str(arm2_p),
            "--stats-json", str(st_p),
        ]

        t0 = time.perf_counter()
        with lg_p.open("w", encoding="utf-8") as fl:
            proc = subprocess.Popen(
                cmd,
                cwd=str(src_dir),
                env=gpu_env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            assert proc.stdout is not None
            for line in proc.stdout:
                fl.write(line)
                fl.flush()
                s = line.rstrip("\n")
                print(f"[{tag}] {s}", flush=True)
                if s.startswith("[GPU "):
                    with merge_lock:
                        n1, n2 = flush_merged_checkpoints()
                    print(
                        f"[CKPT shard={shard_idx}] merged={n2}/{len(ordered_ids)} "
                        f"elapsed={round(time.perf_counter() - t_all, 1)}s",
                        flush=True,
                    )
            rc = proc.wait()
        dt = round(time.perf_counter() - t0, 2)
        run_rc[tag] = rc
        run_dt[tag] = dt
        with merge_lock:
            flush_merged_checkpoints()
        print(f"=== [{tag}] finished rc={rc} dt={dt}s ===", flush=True)
        return rc

    t_gpu0 = time.perf_counter()
    th0 = threading.Thread(target=lambda: run_inv("gpu0", 0, gpu0_ids, PILOT_SEED), daemon=False)
    th1 = threading.Thread(target=lambda: run_inv("gpu1", 1, gpu1_ids, PILOT_SEED), daemon=False)
    th0.start()
    th1.start()
    th0.join()
    th1.join()
    wall_gpu = round(time.perf_counter() - t_gpu0, 2)

    with merge_lock:
        n1, n2 = flush_merged_checkpoints()

    arm1_map = load_csv_map(out_dir / "arm1_cold.csv")
    arm2_map = load_csv_map(out_dir / "arm2_cold_polished.csv")
    stats_by_id = {}
    for tag, _, _, _ in lane_files:
        for st in load_stats(out_dir / f"stats_{tag}.json"):
            if "id" in st:
                stats_by_id[st["id"]] = st
    ordered_stats = [stats_by_id[pid] for pid in ordered_ids if pid in stats_by_id]

    per_puzzle_lens = {}
    for pid in ordered_ids:
        if pid in arm2_map:
            per_puzzle_lens[pid] = {
                "arm1_ops": prog_len(arm1_map[pid]) if pid in arm1_map else None,
                "arm2_ops": prog_len(arm2_map[pid]),
            }

    summary = {
        "batch_id": "wave36_regbeam_v5_6_pilot24",
        "shard_index": shard_idx,
        "solved_count": len(arm2_map),
        "expected_count": len(ordered_ids),
        "config": {
            "cold_sec": COLD_SEC,
            "warm_sec": WARM_SEC,
            "warm_rounds": WARM_ROUNDS,
            "soft_peak_cap": SOFT_PEAK_CAP,
            "max_remat_ops": MAX_REMAT_OPS,
            "bloom_mb": BLOOM_MB,
            "beam_width": BEAM_WIDTH,
            "expand_width": EXPAND_WIDTH,
            "beam_states": BEAM_STATES,
            "branch_per_state": BRANCH_PER_STATE,
            "probe_targets": PROBE_TARGETS,
            "range_radius": RANGE_RADIUS,
            "alpha_shared": ALPHA_SHARED,
            "reg_cap": REG_CAP,
            "seed": PILOT_SEED,
            "tw9_dropped": True,
        },
        "build": {
            "rc": build_gpu["returncode"],
            "sec": wall_build,
            "warnings": len(warn_lines),
        },
        "timings": {
            "wall_build_sec": wall_build,
            "wall_gpu_sec": wall_gpu,
            "wall_total_sec": round(time.perf_counter() - t_all, 2),
            "invocations": run_dt,
        },
        "rc": run_rc,
        "per_puzzle_lens": per_puzzle_lens,
        "stats": ordered_stats,
    }
    (out_dir / "shard_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(
        f"=== WAVE 36 SHARD {shard_idx} COMPLETE: solved={len(arm2_map)}/{len(ordered_ids)} "
        f"wall={summary['timings']['wall_total_sec']}s rc={run_rc} ===",
        flush=True,
    )
    ok = (len(arm2_map) == len(ordered_ids)) and all(v == 0 for v in run_rc.values())
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
'''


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


def build_cohort_and_plan() -> Tuple[List[Dict], Dict, Dict[str, int]]:
    from src.verifier import load_puzzles, verify_program

    puzzles = load_puzzles(PUZZLES_CSV)
    meta_all = json.loads(SCORED_META_JSON.read_text(encoding="utf-8"))["puzzles"]
    head_map = load_csv_map(HEAD_CSV)

    pool_sizes: Dict[str, int] = {}
    stratum_picks: Dict[str, List[str]] = {}
    cohort_meta: List[Dict] = []

    for spec in STRATA_SPEC:
        sname = spec["name"]
        pool = [
            pid for pid, p in puzzles.items()
            if meta_all[pid].get("predicted_family") == spec["family"]
            and spec["min_bits"] <= max(p.targets).bit_length() <= spec["max_bits"]
        ]
        pool.sort(key=lambda pid: (-len(json.loads(head_map[pid])), pid))
        pool_sizes[sname] = len(pool)

        picks: List[str] = []
        for q_rank, q_idx in enumerate(spec["quantiles"]):
            pid = pool[q_idx]
            picks.append(pid)
            p = puzzles[pid]
            vr_h = verify_program(p, head_map[pid])
            shard = q_rank % 2  # even quantiles (0,2,4,6) -> shard 0; odd (1,3,5,7) -> shard 1
            # Snake balance across GPU0 / GPU1 within each shard:
            # Shard 0 gets q_rank 0,2,4,6 -> GPU0 gets 0,6; GPU1 gets 2,4
            # Shard 1 gets q_rank 1,3,5,7 -> GPU0 gets 1,7; GPU1 gets 3,5
            gpu = 0 if q_rank in (0, 6, 1, 7) else 1
            cohort_meta.append({
                "stratum": sname,
                "stratum_label": spec["label"],
                "pool_size": len(pool),
                "quantile_idx": q_idx,
                "quantile_rank": q_rank,
                "id": pid,
                "family": spec["family"],
                "max_bits": max(p.targets).bit_length(),
                "min_bits": min(p.targets).bit_length(),
                "n_targets": len(p.targets),
                "registers": p.registers,
                "head_ops": vr_h.length,
                "head_pk": vr_h.peak_live_regs,
                "shard": shard,
                "gpu": gpu,
            })
        stratum_picks[sname] = picks

    # Verify 24 unique IDs
    all_ids = [m["id"] for m in cohort_meta]
    assert len(all_ids) == 24 and len(set(all_ids)) == 24, f"Expected 24 unique puzzles, got {len(set(all_ids))}"

    # Interleave strata across each GPU: heavy pass (q_rank 0..3) then light pass (q_rank 4..7)
    def build_shard_routing(sidx: int) -> Dict:
        s_items = [m for m in cohort_meta if m["shard"] == sidx]
        # Order each GPU list: heavy mix5564, heavy ind4654, heavy mix4654, light mix5564, light ind4654, light mix4654
        st_order = {"mix5564": 0, "ind4654": 1, "mix4654": 2}
        gpu0_items = sorted(
            [m for m in s_items if m["gpu"] == 0],
            key=lambda m: (0 if m["quantile_rank"] < 4 else 1, st_order[m["stratum"]]),
        )
        gpu1_items = sorted(
            [m for m in s_items if m["gpu"] == 1],
            key=lambda m: (0 if m["quantile_rank"] < 4 else 1, st_order[m["stratum"]]),
        )
        gpu0_ids = [m["id"] for m in gpu0_items]
        gpu1_ids = [m["id"] for m in gpu1_items]
        assert len(gpu0_ids) == 6 and len(gpu1_ids) == 6
        ordered = []
        for a, b in zip(gpu0_ids, gpu1_ids):
            ordered.extend([a, b])
        return {
            "ordered_ids": ordered,
            "gpu0_ids": gpu0_ids,
            "gpu1_ids": gpu1_ids,
        }

    # Pure cold plan uploaded to Kaggle: IDs & GPU routing ONLY (ZERO Head ops/solutions!)
    plan = {
        "batch_id": BATCH_ID,
        "total_puzzles": 24,
        "seed": PILOT_SEED,
        "ordered_ids": all_ids,
        "strata_ids": stratum_picks,
        "shards": {
            "0": build_shard_routing(0),
            "1": build_shard_routing(1),
        },
    }
    return cohort_meta, plan, pool_sizes


def stage_dataset(username: str, cohort_meta: List[Dict], plan: Dict) -> dict:
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    runner_path = RUN_DIR / "pilot24_shard_runner.py"
    runner_path.write_text(SHARD_RUNNER_SRC, encoding="utf-8")

    plan_path = RUN_DIR / "puzzle_plan.json"
    plan_path.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")

    s0_txt = RUN_DIR / "shard0_ids.txt"
    s1_txt = RUN_DIR / "shard1_ids.txt"
    s0_txt.write_text("\n".join(plan["shards"]["0"]["ordered_ids"]) + "\n", encoding="utf-8")
    s1_txt.write_text("\n".join(plan["shards"]["1"]["ordered_ids"]) + "\n", encoding="utf-8")

    # Local-only cohort metadata (NOT uploaded to Kaggle!)
    (RUN_DIR / "cohort_meta_local.json").write_text(json.dumps(cohort_meta, indent=2) + "\n", encoding="utf-8")

    staged = build_staged_dataset(
        slug=DATASET_SLUG,
        title=DATASET_TITLE,
        username=username,
        includes=[
            "cuda/regbeam_v5_6_gpu",
            "cpp/include/verifier.hpp",
            "cpp/scheduler/reg_sched.hpp",
        ],
        extra_files=[
            (runner_path, "runners/pilot24_shard_runner.py"),
            (plan_path, "manifests/puzzle_plan.json"),
            (s0_txt, "manifests/shard0_ids.txt"),
            (s1_txt, "manifests/shard1_ids.txt"),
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


def write_csv(path: Path, ids: List[str], prog_map: Dict[str, str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "program"])
        for pid in ids:
            if pid in prog_map:
                w.writerow([pid, prog_map[pid]])


def run_verifier_json(csv_path: Path) -> Tuple[bool, Dict]:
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
        print(f"[FAIL] src.verifier failed on {csv_path.name} (rc={cp.returncode}):\n{cp.stdout}\n{cp.stderr}")
        return False, {"returncode": cp.returncode, "stdout": cp.stdout, "stderr": cp.stderr}
    parsed = json.loads(cp.stdout)
    print(
        f"[VERIFIED] {csv_path.name}: valid={parsed.get('valid_puzzles')}/{parsed.get('total_puzzles')} "
        f"errors={parsed.get('error_count')} total_score={parsed.get('total_score')}"
    )
    return (parsed.get("error_count", 1) == 0), parsed


def load_prior_reference() -> Dict[str, Dict]:
    """Load prior RegBeam generation results (v3/v4/v5.0) per puzzle ID when available."""
    out: Dict[str, Dict] = {}
    for sname, (gen_label, path) in PRIOR_ANALYSES.items():
        if not path.is_file():
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        rows = data.get("rows") or data.get("puzzles") or []
        for r in rows:
            pid = r.get("id")
            if not pid:
                continue
            a2 = r.get("arm2_ops") or r.get("arm2a_ops") or r.get("best_ops")
            a1 = r.get("arm1_ops")
            mode = r.get("winning_pass_kind") or r.get("selected_mode") or r.get("arm1_mode") or ""
            is_mono = bool(r.get("is_monolithic")) or str(mode).startswith("fullk_")
            out[pid] = {
                "prior_gen": gen_label,
                "prior_arm1_ops": a1,
                "prior_arm2_ops": a2,
                "prior_mode": mode,
                "prior_is_mono": is_mono,
            }
    return out


def classify_gate(strict_op_wins: int, ops_saved: int) -> str:
    if strict_op_wins >= 4 and ops_saved >= 16:
        return "STRONG GO"
    if strict_op_wins >= 3 and ops_saved >= 10:
        return "SELECTIVE GO"
    return "NO-GO"


def merge_and_verify() -> int:
    from src.verifier import load_puzzles, verify_program

    plan = json.loads((RUN_DIR / "puzzle_plan.json").read_text(encoding="utf-8"))
    cohort_meta = json.loads((RUN_DIR / "cohort_meta_local.json").read_text(encoding="utf-8"))
    meta_by_id = {m["id"]: m for m in cohort_meta}
    ordered_ids: List[str] = plan["ordered_ids"]

    arm1_map: Dict[str, str] = {}
    arm2_map: Dict[str, str] = {}
    stats_by_id: Dict[str, Dict] = {}
    shard_summaries: Dict[str, Dict] = {}

    for sidx in (0, 1):
        sdir = RUN_DIR / f"shard{sidx}"
        arm1_map.update(load_csv_map(sdir / "arm1_cold.csv"))
        arm2_map.update(load_csv_map(sdir / "arm2_cold_polished.csv"))
        sum_p = sdir / "shard_summary.json"
        if sum_p.is_file():
            sd = json.loads(sum_p.read_text(encoding="utf-8"))
            shard_summaries[str(sidx)] = sd
            for st in sd.get("stats", []):
                if "id" in st:
                    stats_by_id[st["id"]] = st

    write_csv(RUN_DIR / "arm1_cold.csv", ordered_ids, arm1_map)
    write_csv(RUN_DIR / "arm2_cold_polished.csv", ordered_ids, arm2_map)

    all_ok = (len(arm1_map) == len(ordered_ids)) and (len(arm2_map) == len(ordered_ids))
    if not all_ok:
        missing1 = [pid for pid in ordered_ids if pid not in arm1_map]
        missing2 = [pid for pid in ordered_ids if pid not in arm2_map]
        print(f"[WARN] Missing puzzles! arm1={len(arm1_map)}/24 (missing={missing1}), arm2={len(arm2_map)}/24 (missing={missing2})")

    ok1, ver1 = run_verifier_json(RUN_DIR / "arm1_cold.csv")
    ok2, ver2 = run_verifier_json(RUN_DIR / "arm2_cold_polished.csv")
    all_ok = all_ok and ok1 and ok2

    puzzles = load_puzzles(PUZZLES_CSV)
    head_map = load_csv_map(HEAD_CSV)
    prior_ref = load_prior_reference()

    rows_out: List[Dict] = []
    winners_map: Dict[str, str] = {}

    for pid in ordered_ids:
        pz = puzzles[pid]
        cm = meta_by_id[pid]
        vr_h = verify_program(pz, head_map[pid])
        vr_1 = verify_program(pz, arm1_map[pid]) if pid in arm1_map else None
        vr_2 = verify_program(pz, arm2_map[pid]) if pid in arm2_map else None

        non_t = set(pz.starting_values) | set(pz.targets)
        vs_h = replay_value_set(list(pz.starting_values), head_map[pid]) - non_t
        vs_2 = (replay_value_set(list(pz.starting_values), arm2_map[pid]) - non_t) if pid in arm2_map else set()
        jac = round(jaccard_dist(vs_h, vs_2), 4)

        st = stats_by_id.get(pid, {})
        pr = prior_ref.get(pid, {})

        lh, pkh = vr_h.length, vr_h.peak_live_regs
        l1 = vr_1.length if vr_1 else -1
        pk1 = vr_1.peak_live_regs if vr_1 else -1
        l2 = vr_2.length if vr_2 else -1
        pk2 = vr_2.peak_live_regs if vr_2 else -1

        mode = st.get("winning_pass_kind", "unknown")
        rm_pre = st.get("remat_ops_pre_c1_best", st.get("remat_ops_used_best", 0))
        pc1_best = st.get("post_s4a_c1_ops_saved", 0)
        pc1_all = st.get("post_s4a_c1_total_ops_saved", 0)
        rm_ops = st.get("remat_ops_used_best", 0)
        pk_bef = st.get("remat_peak_before_best", 0)

        is_mono = mode.startswith("fullk_")
        is_clean_mono = is_mono and (rm_ops <= 70) and (not st.get("lrm_fallback_used", False))

        is_op_win = (vr_2 is not None and vr_2.valid and pk2 <= pz.registers and l2 < lh)
        is_pk_tie_win = (vr_2 is not None and vr_2.valid and pk2 <= pz.registers and l2 == lh and pk2 < pkh)
        is_exact_tie = (vr_2 is not None and vr_2.valid and l2 == lh and pk2 == pkh)

        if is_op_win or is_pk_tie_win:
            winners_map[pid] = arm2_map[pid]

        rows_out.append({
            "id": pid,
            "stratum": cm["stratum"],
            "stratum_label": cm["stratum_label"],
            "pool_size": cm["pool_size"],
            "quantile_idx": cm["quantile_idx"],
            "quantile_rank": cm["quantile_rank"],
            "max_bits": cm["max_bits"],
            "n_targets": cm["n_targets"],
            "shard": cm["shard"],
            "gpu": cm["gpu"],
            "head_ops": lh,
            "head_pk": pkh,
            "prior_gen": pr.get("prior_gen"),
            "prior_arm2_ops": pr.get("prior_arm2_ops"),
            "prior_is_mono": pr.get("prior_is_mono"),
            "arm1_ops": l1,
            "arm1_pk": pk1,
            "arm2_ops": l2,
            "arm2_pk": pk2,
            "delta_head": (l2 - lh) if l2 > 0 else 9999,
            "delta_peak": (pk2 - pkh) if pk2 > 0 else 9999,
            "delta_a1_to_a2": (l2 - l1) if (l1 > 0 and l2 > 0) else None,
            "delta_vs_prior": (l2 - pr["prior_arm2_ops"]) if (l2 > 0 and pr.get("prior_arm2_ops")) else None,
            "strict_op_win": is_op_win,
            "strict_peak_tie_win": is_pk_tie_win,
            "exact_tie": is_exact_tie,
            "winning_pass_kind": mode,
            "best_remat_stage": st.get("best_remat_stage", "none"),
            "is_monolithic": is_mono,
            "is_clean_monolithic": is_clean_mono,
            "lrm_fallback_used": st.get("lrm_fallback_used", False),
            "remat_ops_pre_c1_best": rm_pre,
            "post_s4a_c1_ops_saved": pc1_best,
            "post_s4a_c1_total_ops_saved": pc1_all,
            "remat_ops_used_best": rm_ops,
            "remat_peak_before_best": pk_bef,
            "stage4a_triggers": st.get("stage4a_triggers", 0),
            "stage4a_successes": st.get("stage4a_successes", 0),
            "stage4b_triggers": st.get("stage4b_triggers", 0),
            "stage4b_successes": st.get("stage4b_successes", 0),
            "warm_rounds_completed": st.get("warm_rounds_completed", 0),
            "clone_merge_wins": st.get("clone_merge_wins", 0),
            "clone_merge_ops": st.get("clone_merge_ops", 0),
            "clone_resynth_wins": st.get("clone_resynth_wins", 0),
            "clone_resynth_ops": st.get("clone_resynth_ops", 0),
            "c3_peak_sheds": st.get("c3_peak_sheds", 0),
            "warm_neutral_peak_sheds": st.get("warm_neutral_peak_sheds", 0),
            "phaseA_safe_found": st.get("phaseA_safe_found", 0),
            "phaseA_safe_accepted": st.get("phaseA_safe_accepted", 0),
            "phaseA_safe_ops_saved": st.get("phaseA_safe_ops_saved", 0),
            "phaseB_safe_found": st.get("phaseB_safe_found", 0),
            "phaseB_safe_accepted": st.get("phaseB_safe_accepted", 0),
            "phaseB_safe_ops_saved": st.get("phaseB_safe_ops_saved", 0),
            "warm_strict_found": st.get("warm_strict_found", 0),
            "warm_strict_rejected": st.get("warm_strict_rejected", 0),
            "cold_qr_wins": st.get("cold_qr_selected_wins", 0),
            "warm_qr_wins": st.get("warm_qr_selected_wins", 0),
            "warm_attribution": st.get("warm_attribution") or {},
            "arm1_elapsed_sec": st.get("arm1_elapsed_sec", 0.0),
            "arm2a_elapsed_sec": st.get("arm2a_elapsed_sec", 0.0),
            "jaccard_vs_head": jac,
        })

    winners_csv = RUN_DIR / "winners_v5_6_pilot24.csv"
    write_csv(winners_csv, ordered_ids, winners_map)

    winners_ver = None
    if winners_map:
        okw, winners_ver = run_verifier_json(winners_csv)
        all_ok = all_ok and okw
    else:
        print("[INFO] 0 winners; wrote empty winners_v5_6_pilot24.csv header.")

    def summarize_slice(sub: List[Dict], pool_size: Optional[int] = None) -> Dict:
        n = len(sub)
        wins = [r for r in sub if r["strict_op_win"]]
        pk_wins = [r for r in sub if r["strict_peak_tie_win"]]
        ties = [r for r in sub if r["exact_tie"]]
        ops_saved = sum(r["head_ops"] - r["arm2_ops"] for r in wins)
        tot_head = sum(r["head_ops"] for r in sub)
        tot_a1 = sum(r["arm1_ops"] for r in sub if r["arm1_ops"] > 0)
        tot_a2 = sum(r["arm2_ops"] for r in sub if r["arm2_ops"] > 0)
        mono = sum(1 for r in sub if r["is_monolithic"])
        clean_mono = sum(1 for r in sub if r["is_clean_monolithic"])

        pk48_before = sum(1 for r in sub if r["head_pk"] >= 48)
        pk48_after = 0
        pk48_cleared = 0
        pk48_intro = 0
        for r in sub:
            eff_pk = r["arm2_pk"] if (r["strict_op_win"] or r["strict_peak_tie_win"]) else r["head_pk"]
            if eff_pk >= 48:
                pk48_after += 1
            if r["strict_op_win"] or r["strict_peak_tie_win"]:
                if r["head_pk"] >= 48 and r["arm2_pk"] < 48:
                    pk48_cleared += 1
                elif r["head_pk"] < 48 and r["arm2_pk"] >= 48:
                    pk48_intro += 1

        aS_f = sum(r["phaseA_safe_found"] for r in sub)
        aS_a = sum(r["phaseA_safe_accepted"] for r in sub)
        aS_o = sum(r["phaseA_safe_ops_saved"] for r in sub)
        bS_f = sum(r["phaseB_safe_found"] for r in sub)
        bS_a = sum(r["phaseB_safe_accepted"] for r in sub)
        bS_o = sum(r["phaseB_safe_ops_saved"] for r in sub)
        sf = sum(r["warm_strict_found"] for r in sub)
        sr = sum(r["warm_strict_rejected"] for r in sub)
        ksafe_f = aS_f + bS_f
        ksafe_a = aS_a + bS_a
        std_f = max(0, sf - ksafe_f)
        std_a = max(0, (sf - sr) - ksafe_a)

        warm_attr: Dict[str, Dict[str, int]] = {}
        for r in sub:
            for k, v in (r.get("warm_attribution") or {}).items():
                slot = warm_attr.setdefault(k, {"wins": 0, "ops_saved": 0})
                slot["wins"] += int(v.get("wins", 0))
                slot["ops_saved"] += int(v.get("ops_saved", 0))

        # Per-puzzle single-GPU solver time -> 2xT4 wall time = sum / 2 (plus ~65s build per shard)
        gpu_card_sec = sum((r["arm1_elapsed_sec"] + r["arm2a_elapsed_sec"]) for r in sub)
        avg_card_sec = gpu_card_sec / n if n else 0.0
        # On a 2xT4 kernel, 2 GPUs run concurrently so 1 kernel-hour = 2 card-hours
        est_2xt4_hr_for_slice = gpu_card_sec / (2.0 * 3600.0)

        proj_ops = None
        proj_gpu_hr = None
        proj_ops_per_gpu_hr = None
        if pool_size is not None and n > 0:
            proj_ops = round(ops_saved * (pool_size / n), 1)
            # Include ~70s build overhead per ~25-puzzle shard (~2.8s/puzzle)
            proj_gpu_hr = round((pool_size * avg_card_sec / 2.0 + (pool_size / 25.0) * 70.0) / 3600.0, 2)
            proj_ops_per_gpu_hr = round(proj_ops / proj_gpu_hr, 1) if proj_gpu_hr > 0 else None

        pk_bef_vals = [r["remat_peak_before_best"] for r in sub if r["remat_peak_before_best"] > 0]
        return {
            "n": n,
            "pool_size": pool_size,
            "strict_op_wins": len(wins),
            "win_rate_pct": round(100.0 * len(wins) / n, 1) if n else 0.0,
            "strict_peak_tie_wins": len(pk_wins),
            "exact_ties": len(ties),
            "ops_saved": ops_saved,
            "ops_saved_per_puzzle": round(ops_saved / n, 2) if n else 0.0,
            "ops_saved_per_win": round(ops_saved / len(wins), 2) if wins else 0.0,
            "gate_verdict": classify_gate(len(wins), ops_saved) if n == 8 else None,
            "head_ops": tot_head,
            "arm1_ops": tot_a1,
            "arm2_ops": tot_a2,
            "warm_delta_a1_to_a2": tot_a2 - tot_a1,
            "cohort_delta_vs_head": tot_a2 - tot_head,
            "monolithic_landed": mono,
            "clean_monolithic_landed": clean_mono,
            "pk48": {
                "before": pk48_before,
                "after_with_winners": pk48_after,
                "cleared": pk48_cleared,
                "introduced": pk48_intro,
            },
            "means": {
                "pk_before": round(sum(pk_bef_vals) / len(pk_bef_vals), 2) if pk_bef_vals else 0.0,
                "remat_pre_c1": round(sum(r["remat_ops_pre_c1_best"] for r in sub) / n, 2) if n else 0.0,
                "remat_post_c1": round(sum(r["remat_ops_used_best"] for r in sub) / n, 2) if n else 0.0,
                "jaccard_vs_head": round(sum(r["jaccard_vs_head"] for r in sub) / n, 4) if n else 0.0,
                "avg_gpu_card_sec": round(avg_card_sec, 1),
            },
            "telemetry": {
                "stage4a_triggers": sum(r["stage4a_triggers"] for r in sub),
                "stage4a_successes": sum(r["stage4a_successes"] for r in sub),
                "stage4b_triggers": sum(r["stage4b_triggers"] for r in sub),
                "stage4b_successes": sum(r["stage4b_successes"] for r in sub),
                "post_s4a_c1_ops_saved_best": sum(r["post_s4a_c1_ops_saved"] for r in sub),
                "post_s4a_c1_total_ops_saved": sum(r["post_s4a_c1_total_ops_saved"] for r in sub),
                "warm_rounds_completed": sum(r["warm_rounds_completed"] for r in sub),
                "clone_merge_wins": sum(r["clone_merge_wins"] for r in sub),
                "clone_merge_ops": sum(r["clone_merge_ops"] for r in sub),
                "clone_resynth_wins": sum(r["clone_resynth_wins"] for r in sub),
                "clone_resynth_ops": sum(r["clone_resynth_ops"] for r in sub),
                "c3_peak_sheds": sum(r["c3_peak_sheds"] for r in sub),
                "warm_neutral_peak_sheds": sum(r["warm_neutral_peak_sheds"] for r in sub),
                "phaseA_safe_found": aS_f,
                "phaseA_safe_accepted": aS_a,
                "phaseA_safe_ops_saved": aS_o,
                "phaseB_safe_found": bS_f,
                "phaseB_safe_accepted": bS_a,
                "phaseB_safe_ops_saved": bS_o,
                "ksafe_total_found": ksafe_f,
                "ksafe_total_accepted": ksafe_a,
                "ksafe_acceptance_pct": round(100.0 * ksafe_a / ksafe_f, 1) if ksafe_f else 0.0,
                "std_total_found": std_f,
                "std_total_accepted": std_a,
                "std_acceptance_pct": round(100.0 * std_a / std_f, 1) if std_f else 0.0,
                "cold_qr_wins": sum(r["cold_qr_wins"] for r in sub),
                "warm_qr_wins": sum(r["warm_qr_wins"] for r in sub),
                "warm_attribution": warm_attr,
            },
            "projection": {
                "slice_2xt4_solver_hr": round(est_2xt4_hr_for_slice, 4),
                "full_pool_size": pool_size,
                "projected_full_pool_ops_saved": proj_ops,
                "projected_full_pool_2xt4_gpu_hr": proj_gpu_hr,
                "projected_ops_per_gpu_hr": proj_ops_per_gpu_hr,
            },
        }

    per_stratum: Dict[str, Dict] = {}
    for spec in STRATA_SPEC:
        sname = spec["name"]
        sub = [r for r in rows_out if r["stratum"] == sname]
        ps = sub[0]["pool_size"] if sub else None
        per_stratum[sname] = summarize_slice(sub, pool_size=ps)

    overall = summarize_slice(rows_out, pool_size=sum(per_stratum[s["name"]]["pool_size"] for s in STRATA_SPEC))

    qb_p = RUN_DIR / "quota_before.json"
    qa_p = RUN_DIR / "quota_after.json"
    gpu_spend_sec = None
    gpu_spend_hr = None
    if qb_p.is_file() and qa_p.is_file():
        qb = json.loads(qb_p.read_text(encoding="utf-8"))
        qa = json.loads(qa_p.read_text(encoding="utf-8"))
        gpu_spend_sec = qa["resources"]["GPU"]["used_seconds"] - qb["resources"]["GPU"]["used_seconds"]
        gpu_spend_hr = round(gpu_spend_sec / 3600.0, 4)

    analysis = {
        "batch_id": BATCH_ID,
        "total_puzzles": len(ordered_ids),
        "solved_arm1": len(arm1_map),
        "solved_arm2": len(arm2_map),
        "total_winners_csv_rows": len(winners_map),
        "overall": overall,
        "per_stratum": per_stratum,
        "gpu_spend": {
            "seconds": gpu_spend_sec,
            "hours": gpu_spend_hr,
            "ops_per_gpu_hr": round(overall["ops_saved"] / gpu_spend_hr, 2) if (gpu_spend_hr and gpu_spend_hr > 0) else None,
        },
        "shard_timings": {k: v.get("timings") for k, v in shard_summaries.items()},
        "shard_builds": {k: v.get("build") for k, v in shard_summaries.items()},
        "verifier": {"arm1": ver1, "arm2": ver2, "winners": winners_ver},
        "rows": rows_out,
    }
    (RUN_DIR / "local_analysis.json").write_text(json.dumps(analysis, indent=2) + "\n", encoding="utf-8")

    print("\n=== WAVE 36 TRACK A REGBEAM-V5.6 PILOT24 SUMMARY ===")
    print(
        f"Overall: Solved={len(arm2_map)}/24 | CleanMono={overall['clean_monolithic_landed']}/24 "
        f"| StrictOpWins={overall['strict_op_wins']}/24 (-{overall['ops_saved']} ops, {overall['ops_saved_per_puzzle']}/pz) "
        f"| PeakTieWins={overall['strict_peak_tie_wins']} | ExactTies={overall['exact_ties']} "
        f"| GPU spend={gpu_spend_hr}h ({gpu_spend_sec}s)"
    )
    for spec in STRATA_SPEC:
        sname = spec["name"]
        sd = per_stratum[sname]
        pr = sd["projection"]
        print(
            f"  [{sname:7s} | {spec['label']:18s}] VERDICT={sd['gate_verdict']:12s} | "
            f"Wins={sd['strict_op_wins']}/8 (-{sd['ops_saved']} ops, -{sd['ops_saved_per_puzzle']}/pz) | "
            f"Mono={sd['clean_monolithic_landed']}/8 | dHead={sd['cohort_delta_vs_head']:+d} | "
            f"Proj(pool={pr['full_pool_size']}): ~-{pr['projected_full_pool_ops_saved']} ops in ~{pr['projected_full_pool_2xt4_gpu_hr']}h "
            f"({pr['projected_ops_per_gpu_hr']} ops/GPU-hr)"
        )

    wins_sorted = sorted(
        [r for r in rows_out if r["strict_op_win"] or r["strict_peak_tie_win"]],
        key=lambda r: (r["delta_head"], r["delta_peak"], r["id"]),
    )
    if wins_sorted:
        print("\nAll Winners:")
        for r in wins_sorted:
            print(
                f"  [{r['stratum']:7s}] {r['id']} ({r['max_bits']}b): Head={r['head_ops']}(p{r['head_pk']}) -> "
                f"v5.6={r['arm2_ops']}(p{r['arm2_pk']}) dOps={r['delta_head']:+d} dPk={r['delta_peak']:+d} "
                f"mode={r['winning_pass_kind']} jac={r['jaccard_vs_head']:.3f}"
            )
    return 0 if all_ok else 1
