#!/usr/bin/env python3
"""Offline wave35 regbeam v5 6 ind60 harvest50 recipe. See the RegBeam preparation report for prerequisites."""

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
DATASET_TITLE = "Santa 2026 Wave35 RegBeam v5 6 Ind60 50"
BATCH_ID = "wave35_regbeam_v5_6_ind60_harvest50"

EXCLUDED_8_WINNERS: Set[str] = {
    "scored_0183",
    "scored_0051",
    "scored_0069",
    "scored_0321",
    "scored_0218",
    "scored_0269",
    "scored_0168",
    "scored_0450",
}

ALT_SEED_IDS: Dict[str, int] = {
    "scored_0774": 560137,
    "scored_0255": 560137,
}

RUN_DIR = WORKSPACE_ROOT / "runs" / BATCH_ID
HEAD_CSV = WORKSPACE_ROOT / "submissions" / "cleanroom_wave8_current.csv"
PUZZLES_CSV = WORKSPACE_ROOT / "data" / "puzzles.csv"
SCORED_META_JSON = WORKSPACE_ROOT / "benchmarks" / "scored_metadata.json"
W31_ANALYSIS_JSON = WORKSPACE_ROOT / "runs" / "wave31_regbeam_v5_ind60_mix14" / "local_analysis.json"


SHARD_RUNNER_SRC = r'''#!/usr/bin/env python3
"""Remote Kaggle 2x Tesla T4 GPU shard runner for Wave 35 Track C (RegBeam-v5.6 Harvest 50):
  Pure Cold Isolation — NO Head CSV uploaded, NO TriWalk-v9!
  25 puzzles per shard (13 on GPU0 + 12 on GPU1 concurrently):
    - Exact proven v5.6 flags:
        --cold-sec 125 --warm-sec 155 --warm-rounds 12 --max-remat-ops 70
        --soft-peak-cap 66 --bloom-mb 6144 --beam-width 32768 --expand-width 16384
        --beam-states 6 --branch-per-state 3 --probe-targets 7 --range-radius 128
        --alpha 0.45 --reg-cap 45
    - Default seed (310001 base) on all 48 untouched puzzles;
      --seed 560137 on scored_0774 (Shard 0) and scored_0255 (Shard 1).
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

COLD_SEC = 125
WARM_SEC = 155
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
DEFAULT_SEED = 310001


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
    gpu0_default_ids: list[str] = shard_cfg["gpu0_default_ids"]
    gpu1_default_ids: list[str] = shard_cfg["gpu1_default_ids"]
    gpu1_alt_entries: list[dict] = shard_cfg["gpu1_alt_entries"]

    puzzles_csv = find_puzzles_csv(os.environ.get("SANTA_PUZZLES_CSV"))
    env = dict(os.environ)

    smi = run_cap(["nvidia-smi", "--query-gpu=index,name,memory.total,memory.free", "--format=csv"], src_dir, env, 30)
    nvcc_v = run_cap(["nvcc", "--version"], src_dir, env, 30)
    nproc_r = run_cap(["nproc"], src_dir, env, 15)
    print(f"=== WAVE 35 REGBEAM-V5.6 HARVEST50 SHARD {shard_idx} ({len(ordered_ids)} puzzles) ===", flush=True)
    print("=== NVIDIA-SMI ===\n" + smi["stdout"].strip(), flush=True)
    print("=== NVCC ===\n" + nvcc_v["stdout"].strip(), flush=True)
    print("=== NPROC === " + nproc_r["stdout"].strip(), flush=True)
    print(
        f"=== ROUTING: GPU0={len(gpu0_default_ids)} default-seed | "
        f"GPU1={len(gpu1_default_ids)} default-seed + {len(gpu1_alt_entries)} alt-seed ===",
        flush=True,
    )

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
        ("gpu0_default", 0, gpu0_default_ids, DEFAULT_SEED),
        ("gpu1_default", 1, gpu1_default_ids, DEFAULT_SEED),
    ]
    for ent in gpu1_alt_entries:
        lane_files.append((f"gpu1_alt_{ent['id']}", 1, [ent["id"]], int(ent["seed"])))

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

    def lane_gpu0() -> None:
        run_inv("gpu0_default", 0, gpu0_default_ids, DEFAULT_SEED)

    def lane_gpu1() -> None:
        # Run alt-seed tie puzzle(s) first on GPU1 (fast single-puzzle confirmation), then 11 default-seed puzzles
        for ent in gpu1_alt_entries:
            run_inv(f"gpu1_alt_{ent['id']}", 1, [ent["id"]], int(ent["seed"]))
        run_inv("gpu1_default", 1, gpu1_default_ids, DEFAULT_SEED)

    t_gpu0 = time.perf_counter()
    th0 = threading.Thread(target=lane_gpu0, daemon=False)
    th1 = threading.Thread(target=lane_gpu1, daemon=False)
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
        "batch_id": "wave35_regbeam_v5_6_ind60_harvest50",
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
            "default_seed": DEFAULT_SEED,
            "alt_seed_entries": gpu1_alt_entries,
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
        f"=== WAVE 35 SHARD {shard_idx} COMPLETE: solved={len(arm2_map)}/{len(ordered_ids)} "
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


def build_cohort_and_plan() -> Tuple[List[Dict], Dict]:
    from src.verifier import load_puzzles, verify_program

    puzzles = load_puzzles(PUZZLES_CSV)
    meta_all = json.loads(SCORED_META_JSON.read_text(encoding="utf-8"))["puzzles"]
    head_map = load_csv_map(HEAD_CSV)
    w31_rows = json.loads(W31_ANALYSIS_JSON.read_text(encoding="utf-8")).get("rows", [])
    w31_ind_ids = {r["id"] for r in w31_rows if r.get("slice") == "ind_55_64b"}

    # Cross-check against scored_metadata.json (predicted_family == "independent" and max_bits >= 55)
    meta_ind55 = {
        pid for pid, p in puzzles.items()
        if meta_all[pid].get("predicted_family") == "independent" and max(p.targets).bit_length() >= 55
    }
    assert w31_ind_ids.issubset(meta_ind55), f"Wave 31 IDs not subset of meta ind55: {w31_ind_ids - meta_ind55}"
    assert len(w31_ind_ids) == 58, f"Expected 58 Wave 31 ind_55_64b puzzles, got {len(w31_ind_ids)}"
    assert EXCLUDED_8_WINNERS.issubset(w31_ind_ids), "Excluded 8 winners not in Wave 31 ind_55_64b"
    assert set(ALT_SEED_IDS.keys()).issubset(w31_ind_ids - EXCLUDED_8_WINNERS), "Alt-seed tie IDs missing from cohort"

    cohort_ids = sorted(
        list(w31_ind_ids - EXCLUDED_8_WINNERS),
        key=lambda pid: (-len(json.loads(head_map[pid])), pid),
    )
    assert len(cohort_ids) == 50, f"Expected exactly 50 puzzles, got {len(cohort_ids)}"

    cohort_meta = []
    for rank, pid in enumerate(cohort_ids, start=1):
        p = puzzles[pid]
        vr_h = verify_program(p, head_map[pid])
        cohort_meta.append({
            "rank": rank,
            "id": pid,
            "max_bits": max(p.targets).bit_length(),
            "head_ops": vr_h.length,
            "head_pk": vr_h.peak_live_regs,
            "is_alt_seed_tie": pid in ALT_SEED_IDS,
            "seed_override": ALT_SEED_IDS.get(pid),
            "shard": (rank - 1) % 2,
        })

    # Round-robin split descending by Head length: Shard 0 = even indices, Shard 1 = odd indices
    shard0_ids = cohort_ids[0::2]
    shard1_ids = cohort_ids[1::2]
    assert len(shard0_ids) == 25 and len(shard1_ids) == 25

    def route_shard(s_ids: List[str]) -> Dict:
        # Separate alt-seed ties (placed on GPU1) and split default-seed puzzles round-robin (13 on GPU0, 11 on GPU1)
        alt_entries = [{"id": pid, "seed": ALT_SEED_IDS[pid]} for pid in s_ids if pid in ALT_SEED_IDS]
        def_ids = [pid for pid in s_ids if pid not in ALT_SEED_IDS]
        # Give GPU0 13 default-seed puzzles and GPU1 11 default-seed + 1 alt-seed = 12 puzzles
        gpu0_def = def_ids[0::2]  # 12
        gpu1_def = def_ids[1::2]  # 12
        # Move the shortest puzzle from gpu1_def to gpu0_def so GPU0 has 13 default and GPU1 has 11 default + 1 alt = 12
        if len(alt_entries) == 1 and len(gpu0_def) == 12 and len(gpu1_def) == 12:
            gpu0_def.append(gpu1_def.pop())
        assert len(gpu0_def) == 13 and len(gpu1_def) + len(alt_entries) == 12
        assert set(gpu0_def) | set(gpu1_def) | {e["id"] for e in alt_entries} == set(s_ids)
        return {
            "ordered_ids": s_ids,
            "gpu0_default_ids": gpu0_def,
            "gpu1_default_ids": gpu1_def,
            "gpu1_alt_entries": alt_entries,
        }

    # Pure cold plan uploaded to Kaggle: IDs & seed routing ONLY (ZERO Head ops/solutions!)
    plan = {
        "batch_id": BATCH_ID,
        "total_puzzles": len(cohort_ids),
        "ordered_ids": cohort_ids,
        "shards": {
            "0": route_shard(shard0_ids),
            "1": route_shard(shard1_ids),
        },
    }
    return cohort_meta, plan


def stage_dataset(username: str, cohort_meta: List[Dict], plan: Dict) -> dict:
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    runner_path = RUN_DIR / "harvest50_shard_runner.py"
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
            (runner_path, "runners/harvest50_shard_runner.py"),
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


def merge_and_verify() -> int:
    from src.verifier import load_puzzles, verify_program

    plan = json.loads((RUN_DIR / "puzzle_plan.json").read_text(encoding="utf-8"))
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
        print(f"[WARN] Missing puzzles! arm1={len(arm1_map)}/50 (missing={missing1}), arm2={len(arm2_map)}/50 (missing={missing2})")

    ok1, ver1 = run_verifier_json(RUN_DIR / "arm1_cold.csv")
    ok2, ver2 = run_verifier_json(RUN_DIR / "arm2_cold_polished.csv")
    all_ok = all_ok and ok1 and ok2

    puzzles = load_puzzles(PUZZLES_CSV)
    head_map = load_csv_map(HEAD_CSV)
    w31_rows = json.loads(W31_ANALYSIS_JSON.read_text(encoding="utf-8")).get("rows", [])
    v5_by_id = {r["id"]: r for r in w31_rows if r.get("slice") == "ind_55_64b"}

    rows_out: List[Dict] = []
    winners_map: Dict[str, str] = {}
    strict_op_wins = 0
    strict_peak_tie_wins = 0
    exact_ties = 0
    total_ops_saved = 0
    mono_count = 0
    clean_mono_count = 0
    v5_mono_count = 0
    pk48_before = 0
    pk48_after_wins = 0
    pk48_cleared = 0
    pk48_introduced = 0

    tot_head = tot_v5_a1 = tot_v5_a2 = tot_a1 = tot_a2 = 0
    tot_s4a_trig = tot_s4a_ok = tot_s4b_trig = tot_s4b_ok = 0
    tot_pc1_best = tot_pc1_all = tot_warm_rounds = 0
    tot_c1_wins = tot_c1_ops = tot_c2_wins = tot_c2_ops = tot_c3 = tot_nshed = 0
    tot_aS_found = tot_aS_acc = tot_aS_ops = 0
    tot_bS_found = tot_bS_acc = tot_bS_ops = 0
    tot_strict_found = tot_strict_rej = 0
    tot_cold_qr = tot_warm_qr = 0
    warm_attr_agg: Dict[str, Dict[str, int]] = {}
    rm_pre_list: List[int] = []
    rm_post_list: List[int] = []
    pk_bef_list: List[int] = []
    jac_list: List[float] = []

    for pid in ordered_ids:
        pz = puzzles[pid]
        vr_h = verify_program(pz, head_map[pid])
        vr_1 = verify_program(pz, arm1_map[pid]) if pid in arm1_map else None
        vr_2 = verify_program(pz, arm2_map[pid]) if pid in arm2_map else None

        non_t = set(pz.starting_values) | set(pz.targets)
        vs_h = replay_value_set(list(pz.starting_values), head_map[pid]) - non_t
        vs_2 = (replay_value_set(list(pz.starting_values), arm2_map[pid]) - non_t) if pid in arm2_map else set()
        jac = round(jaccard_dist(vs_h, vs_2), 4)
        jac_list.append(jac)

        st = stats_by_id.get(pid, {})
        v5r = v5_by_id.get(pid, {})

        lh, pkh = vr_h.length, vr_h.peak_live_regs
        l1 = vr_1.length if vr_1 else -1
        pk1 = vr_1.peak_live_regs if vr_1 else -1
        l2 = vr_2.length if vr_2 else -1
        pk2 = vr_2.peak_live_regs if vr_2 else -1

        v5_a1 = v5r.get("arm1_ops")
        v5_a2 = v5r.get("arm2_ops")
        v5_mode = v5r.get("selected_mode") or v5r.get("arm1_mode") or ""
        v5_is_mono = bool(v5r.get("is_monolithic")) or str(v5_mode).startswith("fullk_")
        if v5_is_mono:
            v5_mono_count += 1

        mode = st.get("winning_pass_kind", "unknown")
        rm_pre = st.get("remat_ops_pre_c1_best", st.get("remat_ops_used_best", 0))
        pc1_best = st.get("post_s4a_c1_ops_saved", 0)
        pc1_all = st.get("post_s4a_c1_total_ops_saved", 0)
        rm_ops = st.get("remat_ops_used_best", 0)
        pk_bef = st.get("remat_peak_before_best", 0)
        if pk_bef > 0:
            pk_bef_list.append(pk_bef)
        rm_pre_list.append(rm_pre)
        rm_post_list.append(rm_ops)

        is_mono = mode.startswith("fullk_")
        is_clean_mono = is_mono and (rm_ops <= 70) and (not st.get("lrm_fallback_used", False))
        if is_mono:
            mono_count += 1
        if is_clean_mono:
            clean_mono_count += 1

        tot_head += lh
        if v5_a1:
            tot_v5_a1 += v5_a1
        if v5_a2:
            tot_v5_a2 += v5_a2
        if l1 > 0:
            tot_a1 += l1
        if l2 > 0:
            tot_a2 += l2

        is_op_win = (vr_2 is not None and vr_2.valid and pk2 <= pz.registers and l2 < lh)
        is_pk_tie_win = (vr_2 is not None and vr_2.valid and pk2 <= pz.registers and l2 == lh and pk2 < pkh)
        is_exact_tie = (vr_2 is not None and vr_2.valid and l2 == lh and pk2 == pkh)

        if pkh >= 48:
            pk48_before += 1
        eff_pk = pk2 if (is_op_win or is_pk_tie_win) else pkh
        if eff_pk >= 48:
            pk48_after_wins += 1
        if is_op_win or is_pk_tie_win:
            winners_map[pid] = arm2_map[pid]
            if pkh >= 48 and pk2 < 48:
                pk48_cleared += 1
            elif pkh < 48 and pk2 >= 48:
                pk48_introduced += 1
        if is_op_win:
            strict_op_wins += 1
            total_ops_saved += (lh - l2)
        elif is_pk_tie_win:
            strict_peak_tie_wins += 1
        elif is_exact_tie:
            exact_ties += 1

        s4a_t = st.get("stage4a_triggers", 0)
        s4a_s = st.get("stage4a_successes", 0)
        s4b_t = st.get("stage4b_triggers", 0)
        s4b_s = st.get("stage4b_successes", 0)
        w_rds = st.get("warm_rounds_completed", 0)
        c1_w = st.get("clone_merge_wins", 0)
        c1_o = st.get("clone_merge_ops", 0)
        c2_w = st.get("clone_resynth_wins", 0)
        c2_o = st.get("clone_resynth_ops", 0)
        c3 = st.get("c3_peak_sheds", 0)
        ns = st.get("warm_neutral_peak_sheds", 0)
        aS_f = st.get("phaseA_safe_found", 0)
        aS_a = st.get("phaseA_safe_accepted", 0)
        aS_o = st.get("phaseA_safe_ops_saved", 0)
        bS_f = st.get("phaseB_safe_found", 0)
        bS_a = st.get("phaseB_safe_accepted", 0)
        bS_o = st.get("phaseB_safe_ops_saved", 0)
        sf = st.get("warm_strict_found", 0)
        sr = st.get("warm_strict_rejected", 0)
        cqr = st.get("cold_qr_selected_wins", 0)
        wqr = st.get("warm_qr_selected_wins", 0)

        tot_s4a_trig += s4a_t
        tot_s4a_ok += s4a_s
        tot_s4b_trig += s4b_t
        tot_s4b_ok += s4b_s
        tot_pc1_best += pc1_best
        tot_pc1_all += pc1_all
        tot_warm_rounds += w_rds
        tot_c1_wins += c1_w
        tot_c1_ops += c1_o
        tot_c2_wins += c2_w
        tot_c2_ops += c2_o
        tot_c3 += c3
        tot_nshed += ns
        tot_aS_found += aS_f
        tot_aS_acc += aS_a
        tot_aS_ops += aS_o
        tot_bS_found += bS_f
        tot_bS_acc += bS_a
        tot_bS_ops += bS_o
        tot_strict_found += sf
        tot_strict_rej += sr
        tot_cold_qr += cqr
        tot_warm_qr += wqr

        for k, v in (st.get("warm_attribution") or {}).items():
            slot = warm_attr_agg.setdefault(k, {"wins": 0, "ops_saved": 0})
            slot["wins"] += int(v.get("wins", 0))
            slot["ops_saved"] += int(v.get("ops_saved", 0))

        rows_out.append({
            "id": pid,
            "is_alt_seed_tie": pid in ALT_SEED_IDS,
            "seed_used": ALT_SEED_IDS.get(pid, 310001),
            "head_ops": lh,
            "head_pk": pkh,
            "v5_arm1_ops": v5_a1,
            "v5_arm2_ops": v5_a2,
            "v5_is_monolithic": v5_is_mono,
            "arm1_ops": l1,
            "arm1_pk": pk1,
            "arm2_ops": l2,
            "arm2_pk": pk2,
            "delta_head": (l2 - lh) if l2 > 0 else 9999,
            "delta_peak": (pk2 - pkh) if pk2 > 0 else 9999,
            "delta_v5_arm2": (l2 - v5_a2) if (l2 > 0 and v5_a2) else None,
            "delta_a1_to_a2": (l2 - l1) if (l1 > 0 and l2 > 0) else None,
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
            "remat_ops_used_best": rm_ops,
            "remat_peak_before_best": pk_bef,
            "stage4a_triggers": s4a_t,
            "stage4a_successes": s4a_s,
            "stage4b_triggers": s4b_t,
            "stage4b_successes": s4b_s,
            "warm_rounds_completed": w_rds,
            "clone_merge_wins": c1_w,
            "clone_merge_ops": c1_o,
            "clone_resynth_wins": c2_w,
            "clone_resynth_ops": c2_o,
            "c3_peak_sheds": c3,
            "warm_neutral_peak_sheds": ns,
            "phaseA_safe_found": aS_f,
            "phaseA_safe_accepted": aS_a,
            "phaseA_safe_ops_saved": aS_o,
            "phaseB_safe_found": bS_f,
            "phaseB_safe_accepted": bS_a,
            "phaseB_safe_ops_saved": bS_o,
            "warm_strict_found": sf,
            "warm_strict_rejected": sr,
            "cold_qr_wins": cqr,
            "warm_qr_wins": wqr,
            "arm1_elapsed_sec": st.get("arm1_elapsed_sec", 0.0),
            "arm2a_elapsed_sec": st.get("arm2a_elapsed_sec", 0.0),
            "jaccard_vs_head": jac,
        })

    winners_csv = RUN_DIR / "winners_v5_6_ind60_50.csv"
    write_csv(winners_csv, ordered_ids, winners_map)

    winners_ver = None
    if winners_map:
        okw, winners_ver = run_verifier_json(winners_csv)
        all_ok = all_ok and okw
    else:
        print("[INFO] 0 winners; wrote empty winners_v5_6_ind60_50.csv header.")

    ksafe_found = tot_aS_found + tot_bS_found
    ksafe_acc = tot_aS_acc + tot_bS_acc
    ksafe_pct = round(100.0 * ksafe_acc / ksafe_found, 1) if ksafe_found > 0 else 0.0
    std_found = max(0, tot_strict_found - ksafe_found)
    std_acc = max(0, (tot_strict_found - tot_strict_rej) - ksafe_acc)
    std_pct = round(100.0 * std_acc / std_found, 1) if std_found > 0 else 0.0

    # Quota spend if recorded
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
        "strict_op_wins": strict_op_wins,
        "strict_peak_tie_wins": strict_peak_tie_wins,
        "total_winners_csv_rows": len(winners_map),
        "exact_ties": exact_ties,
        "total_ops_saved": total_ops_saved,
        "monolithic_landed": mono_count,
        "clean_monolithic_landed": clean_mono_count,
        "v5_monolithic_landed": v5_mono_count,
        "pk48": {
            "before": pk48_before,
            "after_with_winners": pk48_after_wins,
            "cleared": pk48_cleared,
            "introduced": pk48_introduced,
        },
        "totals": {
            "head_ops": tot_head,
            "v5_arm1_ops": tot_v5_a1,
            "v5_arm2_ops": tot_v5_a2,
            "v56_arm1_ops": tot_a1,
            "v56_arm2_ops": tot_a2,
            "warm_delta_a1_to_a2": tot_a2 - tot_a1,
            "delta_v56_vs_v5_arm2": tot_a2 - tot_v5_a2,
            "delta_v56_vs_head_cohort": tot_a2 - tot_head,
        },
        "means": {
            "pk_before": round(sum(pk_bef_list) / len(pk_bef_list), 2) if pk_bef_list else 0.0,
            "remat_pre_c1": round(sum(rm_pre_list) / len(rm_pre_list), 2) if rm_pre_list else 0.0,
            "remat_post_c1": round(sum(rm_post_list) / len(rm_post_list), 2) if rm_post_list else 0.0,
            "jaccard_vs_head": round(sum(jac_list) / len(jac_list), 4) if jac_list else 0.0,
        },
        "telemetry_totals": {
            "stage4a_triggers": tot_s4a_trig,
            "stage4a_successes": tot_s4a_ok,
            "stage4b_triggers": tot_s4b_trig,
            "stage4b_successes": tot_s4b_ok,
            "post_s4a_c1_ops_saved_best": tot_pc1_best,
            "post_s4a_c1_total_ops_saved": tot_pc1_all,
            "warm_rounds_completed": tot_warm_rounds,
            "clone_merge_wins": tot_c1_wins,
            "clone_merge_ops": tot_c1_ops,
            "clone_resynth_wins": tot_c2_wins,
            "clone_resynth_ops": tot_c2_ops,
            "c3_peak_sheds": tot_c3,
            "warm_neutral_peak_sheds": tot_nshed,
            "phaseA_safe_found": tot_aS_found,
            "phaseA_safe_accepted": tot_aS_acc,
            "phaseA_safe_ops_saved": tot_aS_ops,
            "phaseB_safe_found": tot_bS_found,
            "phaseB_safe_accepted": tot_bS_acc,
            "phaseB_safe_ops_saved": tot_bS_ops,
            "ksafe_total_found": ksafe_found,
            "ksafe_total_accepted": ksafe_acc,
            "ksafe_acceptance_pct": ksafe_pct,
            "std_total_found": std_found,
            "std_total_accepted": std_acc,
            "std_acceptance_pct": std_pct,
            "warm_strict_found": tot_strict_found,
            "warm_strict_rejected": tot_strict_rej,
            "cold_qr_wins": tot_cold_qr,
            "warm_qr_wins": tot_warm_qr,
            "warm_attribution": warm_attr_agg,
        },
        "gpu_spend": {
            "seconds": gpu_spend_sec,
            "hours": gpu_spend_hr,
            "ops_per_gpu_hr": round(total_ops_saved / gpu_spend_hr, 2) if (gpu_spend_hr and gpu_spend_hr > 0) else None,
        },
        "shard_timings": {k: v.get("timings") for k, v in shard_summaries.items()},
        "shard_builds": {k: v.get("build") for k, v in shard_summaries.items()},
        "verifier": {"arm1": ver1, "arm2": ver2, "winners": winners_ver},
        "rows": rows_out,
    }
    (RUN_DIR / "local_analysis.json").write_text(json.dumps(analysis, indent=2) + "\n", encoding="utf-8")

    print("\n=== WAVE 35 TRACK C REGBEAM-V5.6 HARVEST50 SUMMARY ===")
    print(
        f"Solved: {len(arm2_map)}/50 | CleanMono: {clean_mono_count}/50 (Mono={mono_count}/50, v5.0={v5_mono_count}/50) | "
        f"StrictOpWins: {strict_op_wins}/50 (-{total_ops_saved} ops) | PeakTieWins: {strict_peak_tie_wins} | ExactTies: {exact_ties}"
    )
    print(
        f"Cohort Totals: Head={tot_head} | v5.0_A2={tot_v5_a2} | v5.6_A1={tot_a1} | v5.6_A2={tot_a2} "
        f"(dWarm={tot_a2 - tot_a1:+d}, dV5={tot_a2 - tot_v5_a2:+d}, dHead={tot_a2 - tot_head:+d})"
    )
    print(
        f"K_safe: A-Safe={tot_aS_acc}/{tot_aS_found}(-{tot_aS_ops}) B-Safe={tot_bS_acc}/{tot_bS_found}(-{tot_bS_ops}) "
        f"Combined={ksafe_acc}/{ksafe_found} ({ksafe_pct:.1f}%) vs Std={std_acc}/{std_found} ({std_pct:.1f}%) | "
        f"C1={tot_c1_wins}(-{tot_c1_ops}) C2={tot_c2_wins}(-{tot_c2_ops}) C3={tot_c3} nshed={tot_nshed}"
    )
    print(
        f"pk48: {pk48_before} -> {pk48_after_wins} (cleared={pk48_cleared}, intro={pk48_introduced}) | "
        f"GPU spend: {gpu_spend_hr}h ({gpu_spend_sec}s)"
    )

    wins_sorted = sorted(
        [r for r in rows_out if r["strict_op_win"] or r["strict_peak_tie_win"]],
        key=lambda r: (r["delta_head"], r["delta_peak"], r["id"]),
    )
    if wins_sorted:
        print("\nTop Winners:")
        for r in wins_sorted[:20]:
            print(
                f"  {r['id']}: Head={r['head_ops']}(p{r['head_pk']}) -> v5.6={r['arm2_ops']}(p{r['arm2_pk']}) "
                f"dOps={r['delta_head']:+d} dPk={r['delta_peak']:+d} v5.0={r['v5_arm2_ops']} mode={r['winning_pass_kind']} jac={r['jaccard_vs_head']:.3f}"
            )
    return 0 if all_ok else 1
