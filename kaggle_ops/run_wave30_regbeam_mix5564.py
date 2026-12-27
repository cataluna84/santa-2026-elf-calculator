#!/usr/bin/env python3
"""Offline wave30 regbeam mix5564 recipe. See the RegBeam preparation report for prerequisites."""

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
DATASET_TITLE = "Santa 2026 Wave30 RegBeam Mix5564"
BATCH_ID = "wave30_regbeam_mix5564"

EXCLUDED_IDS = {"scored_0493", "scored_0369"}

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


def select_target_puzzles() -> List[Dict]:
    raw_meta = json.loads(META_JSON.read_text(encoding="utf-8"))
    if isinstance(raw_meta, list):
        meta_map = {m["id"]: m for m in raw_meta}
    elif isinstance(raw_meta, dict) and "puzzles" in raw_meta:
        pzs = raw_meta["puzzles"]
        meta_map = {m["id"]: m for m in pzs} if isinstance(pzs, list) else pzs
    else:
        meta_map = raw_meta

    head_map = load_csv_map(HEAD_CSV)
    selected: List[Dict] = []
    with PUZZLES_CSV.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            pid = row["id"]
            if pid in EXCLUDED_IDS or pid not in meta_map:
                continue
            fam = meta_map[pid].get("predicted_family")
            if fam != "mixed":
                continue
            targets = json.loads(row["targets"])
            max_bits = max(t.bit_length() for t in targets)
            min_bits = min(t.bit_length() for t in targets)
            if max_bits < 55:
                continue
            head_ops = len(json.loads(head_map[pid]))
            selected.append({
                "id": pid,
                "max_bits": max_bits,
                "min_bits": min_bits,
                "n_targets": len(targets),
                "head_ops": head_ops,
            })

    selected.sort(key=lambda x: (-x["head_ops"], x["id"]))
    if len(selected) != 81:
        raise RuntimeError(f"Expected exactly 81 remaining 55-64b mixed puzzles, found {len(selected)}")
    return selected


MIX5564_RUNNER_SRC = r'''#!/usr/bin/env python3
"""Remote Kaggle 2x Tesla T4 GPU runner for Wave 30 RegBeam-MITM-Cold-GPU Production Harvest (81 55-64b mixed):
  Step 0: Clean build (cuda/regbeam_cold_gpu + cpp/triwalk_v9) + ./test_regbeam_cold_gpu (must pass 100%).
  Step 1: Arm 1 (Cold Beam Raw) + Arm 2a (Post-Cold GPU Warm) across 2x T4 in parallel:
          GPU0: 41 puzzles (4 chunks: 10+10+10+11)
          GPU1: 40 puzzles (4 chunks: 10+10+10+10)
          Saves incremental checkpoint CSVs after EVERY chunk (~20 puzzles) + per-puzzle writes inside C++.
  Step 2: Arm 2b (Post-Cold triwalk_v9 --no-cold-island on 4 host CPU threads in 4 chunks of ~20 puzzles)
          with dynamic budget guard staying safely under 3.17h total wall time (<= 3.50h GPU hard cap).
  Step 3: Monotone merge of arm1_cold.csv, arm2a_cold_gpuwarm.csv, arm2b_tw9_raw.csv, arm2_cold_polished.csv
          + mix5564_summary.json.
"""

import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path

csv.field_size_limit(16 * 1024 * 1024)

# Proven Wave 29 v3 hyperparameters tuned for 81 puzzles inside ~2.0-2.3h wall (<= 3.50h hard cap)
COLD_SEC = 135
WARM_SEC = 45
WARM_ROUNDS = 3
BEAM_STATES = 8
BRANCH_PER_STATE = 3
REG_CAP = 45
PROBE_TARGETS = 7
BLOOM_MB = 6144
BEAM_WIDTH = 32768
EXPAND_WIDTH = 16384
RANGE_RADIUS = 128
ALPHA_SHARED = 0.45

TW9_TARGET_SEC = 55
TW9_MIN_SEC = 25
GPU_PHASE_GUARD_SEC = 10400  # Stop launching new GPU chunks if elapsed > 2.89h
TOTAL_TARGET_GUARD_SEC = 11400  # Target total wall <= 3.17h (leaves >0.33h under 3.50h hard cap)


def run_cap(cmd: list[str], cwd: Path, env: dict, timeout: int = 300) -> dict:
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
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "program"])
        for pid in ids:
            if pid in prog_map:
                w.writerow([pid, prog_map[pid]])


def launch_pair(
    cmd0: list[str],
    cmd1: list[str],
    cwd: Path,
    env: dict,
    log0: Path,
    log1: Path,
) -> tuple[int, int, float]:
    t0 = time.perf_counter()
    with log0.open("w", encoding="utf-8") as f0, log1.open("w", encoding="utf-8") as f1:
        p0 = subprocess.Popen(cmd0, cwd=str(cwd), env=env, stdout=f0, stderr=subprocess.STDOUT)
        p1 = subprocess.Popen(cmd1, cwd=str(cwd), env=env, stdout=f1, stderr=subprocess.STDOUT)
        rc0 = p0.wait()
        rc1 = p1.wait()
    return rc0, rc1, round(time.perf_counter() - t0, 2)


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


def split_chunks(items: list[str], sizes: list[int]) -> list[list[str]]:
    out = []
    pos = 0
    for sz in sizes:
        out.append(items[pos:pos + sz])
        pos += sz
    if pos != len(items):
        raise ValueError(f"Chunk sizes {sizes} sum to {pos} != {len(items)}")
    return out


def main() -> int:
    t_all = time.perf_counter()
    work_root = Path(os.environ.get("SANTA_WORK_DIR", ".")).resolve()
    out_dir = Path(os.environ.get("SANTA_OUTPUT_DIR", "/kaggle/working")).resolve()
    ckpt_dir = out_dir / "checkpoints"
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    plan = json.loads((work_root / "runners" / "puzzle_plan.json").read_text(encoding="utf-8"))
    ordered_ids: list[str] = plan["ordered_ids"]
    gpu0_ids: list[str] = plan["gpu0_ids"]
    gpu1_ids: list[str] = plan["gpu1_ids"]
    assert len(ordered_ids) == 81 and len(gpu0_ids) == 41 and len(gpu1_ids) == 40

    src_dir = work_root / "cuda" / "regbeam_cold_gpu"
    tw9_dir = work_root / "cpp" / "triwalk_v9"
    puzzles_csv = find_puzzles_csv(os.environ.get("SANTA_PUZZLES_CSV"))
    env = dict(os.environ)

    # =========================================================================
    # Step 0: Environment info + Clean Build + Remote GPU Unit Tests
    # =========================================================================
    smi = run_cap(["nvidia-smi", "--query-gpu=index,name,memory.total,memory.free", "--format=csv"], src_dir, env, 30)
    nvcc_v = run_cap(["nvcc", "--version"], src_dir, env, 30)
    nproc_r = run_cap(["nproc"], src_dir, env, 15)
    print("=== NVIDIA-SMI ===\n" + smi["stdout"].strip(), flush=True)
    print("=== NVCC ===\n" + nvcc_v["stdout"].strip(), flush=True)
    print("=== NPROC === " + nproc_r["stdout"].strip(), flush=True)

    run_cap(["make", "clean"], src_dir, env, 30)
    build_gpu = run_cap(["make", "all"], src_dir, env, 300)
    build_tw9 = run_cap(["make", "-j4", "triwalk_v9"], tw9_dir, env, 300)

    warn_lines = [
        ln for ln in (build_gpu["stderr"] + "\n" + build_gpu["stdout"]).splitlines()
        if "warning:" in ln.lower()
    ]
    print(
        f"=== BUILD regbeam_cold_gpu rc={build_gpu['returncode']} dt={build_gpu['elapsed_sec']}s warnings={len(warn_lines)} ===",
        flush=True,
    )
    print(
        f"=== BUILD triwalk_v9 rc={build_tw9['returncode']} dt={build_tw9['elapsed_sec']}s ===",
        flush=True,
    )

    stage0_report = {
        "nvidia_smi": smi["stdout"].strip(),
        "nvcc_version": nvcc_v["stdout"].strip(),
        "nproc": nproc_r["stdout"].strip(),
        "build_gpu_rc": build_gpu["returncode"],
        "build_gpu_sec": build_gpu["elapsed_sec"],
        "build_gpu_warnings": len(warn_lines),
        "warning_lines": warn_lines[:50],
        "build_tw9_rc": build_tw9["returncode"],
        "build_tw9_sec": build_tw9["elapsed_sec"],
    }

    if build_gpu["returncode"] != 0 or build_tw9["returncode"] != 0:
        stage0_report["build_gpu_stderr"] = build_gpu["stderr"][-8000:]
        stage0_report["build_tw9_stderr"] = build_tw9["stderr"][-4000:]
        (out_dir / "stage0_report.json").write_text(json.dumps(stage0_report, indent=2) + "\n", encoding="utf-8")
        print("[FATAL] Compilation failed!", flush=True)
        return 1

    test_r = run_cap(["./test_regbeam_cold_gpu"], src_dir, env, 300)
    stage0_report["unit_test_rc"] = test_r["returncode"]
    stage0_report["unit_test_sec"] = test_r["elapsed_sec"]
    stage0_report["unit_test_stdout"] = test_r["stdout"]
    stage0_report["unit_test_stderr"] = test_r["stderr"]
    (out_dir / "stage0_report.json").write_text(json.dumps(stage0_report, indent=2) + "\n", encoding="utf-8")
    print(f"=== UNIT TESTS rc={test_r['returncode']} dt={test_r['elapsed_sec']}s ===", flush=True)
    print(test_r["stdout"].strip(), flush=True)
    if test_r["returncode"] != 0:
        print(test_r["stderr"], flush=True)
        print("[FATAL] Unit tests failed!", flush=True)
        return 1

    # =========================================================================
    # Step 1: Arm 1 (Cold Beam Raw) + Arm 2a (Post-Cold GPU Warm) on 2x T4
    #         in 4 balanced chunks (10+10+10+11 on GPU0, 10+10+10+10 on GPU1)
    # =========================================================================
    bin_path = str(src_dir / "regbeam_cold_gpu")
    gpu_env = dict(env)
    gpu_env["OMP_NUM_THREADS"] = "2"

    g0_chunks = split_chunks(gpu0_ids, [10, 10, 10, 11])
    g1_chunks = split_chunks(gpu1_ids, [10, 10, 10, 10])

    arm1_map: dict[str, str] = {}
    arm2a_map: dict[str, str] = {}
    gpu_puzzles: list[dict] = []
    chunk_timings: list[dict] = []
    gpu_rcs: list[dict] = []
    t_gpu_start = time.perf_counter()

    def make_gpu_cmd(gpu_idx: int, ids: list[str], seed: int, a1: Path, a2a: Path, sj: Path) -> list[str]:
        return [
            bin_path,
            "--puzzles", str(puzzles_csv),
            "--ids", ",".join(ids),
            "--cold-sec", str(COLD_SEC),
            "--warm-sec", str(WARM_SEC),
            "--warm-rounds", str(WARM_ROUNDS),
            "--beam-states", str(BEAM_STATES),
            "--branch-per-state", str(BRANCH_PER_STATE),
            "--reg-cap", str(REG_CAP),
            "--probe-targets", str(PROBE_TARGETS),
            "--bloom-mb", str(BLOOM_MB),
            "--beam-width", str(BEAM_WIDTH),
            "--expand-width", str(EXPAND_WIDTH),
            "--range-radius", str(RANGE_RADIUS),
            "--alpha", str(ALPHA_SHARED),
            "--gpu", str(gpu_idx),
            "--seed", str(seed),
            "--arm1-csv", str(a1),
            "--out-csv", str(a2a),
            "--stats-json", str(sj),
        ]

    for ci in range(4):
        elapsed_now = time.perf_counter() - t_all
        if elapsed_now > GPU_PHASE_GUARD_SEC:
            print(f"[GUARD] Elapsed {elapsed_now:.1f}s > {GPU_PHASE_GUARD_SEC}s before GPU chunk {ci}; moving to TW9.", flush=True)
            break

        c_g0 = g0_chunks[ci]
        c_g1 = g1_chunks[ci]
        a1_0 = ckpt_dir / f"arm1_c{ci}_gpu0.csv"
        a1_1 = ckpt_dir / f"arm1_c{ci}_gpu1.csv"
        a2a_0 = ckpt_dir / f"arm2a_c{ci}_gpu0.csv"
        a2a_1 = ckpt_dir / f"arm2a_c{ci}_gpu1.csv"
        st_0 = ckpt_dir / f"stats_c{ci}_gpu0.json"
        st_1 = ckpt_dir / f"stats_c{ci}_gpu1.json"
        log_0 = ckpt_dir / f"regbeam_c{ci}_gpu0.log"
        log_1 = ckpt_dir / f"regbeam_c{ci}_gpu1.log"

        cmd0 = make_gpu_cmd(0, c_g0, 300100 + ci * 10000, a1_0, a2a_0, st_0)
        cmd1 = make_gpu_cmd(1, c_g1, 300200 + ci * 10000, a1_1, a2a_1, st_1)

        print(
            f"=== [GPU Chunk {ci+1}/4] Launching GPU0({len(c_g0)}) + GPU1({len(c_g1)}) @ t={elapsed_now:.1f}s ===",
            flush=True,
        )
        rc0, rc1, dt_chunk = launch_pair(cmd0, cmd1, src_dir, gpu_env, log_0, log_1)
        gpu_rcs.append({"chunk": ci, "rc0": rc0, "rc1": rc1, "wall_sec": dt_chunk})

        print(f"=== [GPU Chunk {ci+1}/4] Finished rc0={rc0} rc1={rc1} wall={dt_chunk}s ===", flush=True)
        for lg_name, lg_path in ((f"c{ci}_gpu0", log_0), (f"c{ci}_gpu1", log_1)):
            if lg_path.is_file():
                lines = [ln for ln in lg_path.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()]
                print(f"--- {lg_name} ({len(lines)} lines) ---", flush=True)
                for ln in lines:
                    print(ln, flush=True)

        # Merge chunk results monotonically
        c_arm1 = {}
        c_arm1.update(load_csv_map(a1_0))
        c_arm1.update(load_csv_map(a1_1))
        c_arm2a_raw = {}
        c_arm2a_raw.update(load_csv_map(a2a_0))
        c_arm2a_raw.update(load_csv_map(a2a_1))

        for pid in (c_g0 + c_g1):
            if pid in c_arm1:
                arm1_map[pid] = c_arm1[pid]
            cand = c_arm1.get(pid)
            if pid in c_arm2a_raw and (cand is None or prog_len(c_arm2a_raw[pid]) <= prog_len(cand)):
                cand = c_arm2a_raw[pid]
            if cand is not None:
                arm2a_map[pid] = cand

        for sp in (st_0, st_1):
            if sp.is_file():
                try:
                    gpu_puzzles.extend(json.loads(sp.read_text(encoding="utf-8")).get("puzzles", []))
                except Exception as exc:
                    print(f"[WARN] Failed reading {sp}: {exc}", flush=True)

        # Write incremental rolling & chunk checkpoints
        write_csv(out_dir / "arm1_cold.csv", ordered_ids, arm1_map)
        write_csv(out_dir / "arm2a_cold_gpuwarm.csv", ordered_ids, arm2a_map)
        write_csv(ckpt_dir / f"ckpt_gpu_chunk{ci}_arm1.csv", ordered_ids, arm1_map)
        write_csv(ckpt_dir / f"ckpt_gpu_chunk{ci}_arm2a.csv", ordered_ids, arm2a_map)

        a1_sum = sum(prog_len(v) for v in arm1_map.values())
        a2a_sum = sum(prog_len(v) for v in arm2a_map.values())
        chunk_info = {
            "chunk": ci,
            "rc0": rc0,
            "rc1": rc1,
            "wall_sec": dt_chunk,
            "elapsed_total_sec": round(time.perf_counter() - t_all, 2),
            "solved_count": len(arm2a_map),
            "arm1_sum_ops": a1_sum,
            "arm2a_sum_ops": a2a_sum,
        }
        chunk_timings.append(chunk_info)
        (ckpt_dir / "progress.json").write_text(json.dumps({"gpu_chunks": chunk_timings}, indent=2) + "\n", encoding="utf-8")
        print(
            f"[CKPT GPU {ci+1}/4] solved={len(arm2a_map)}/81 arm1_sum={a1_sum} arm2a_sum={a2a_sum} elapsed={chunk_info['elapsed_total_sec']}s",
            flush=True,
        )

    wall_gpu = round(time.perf_counter() - t_gpu_start, 2)
    solved_ordered = [pid for pid in ordered_ids if pid in arm2a_map]
    print(f"=== Step 1 GPU phase complete: solved={len(solved_ordered)}/81 wall_gpu={wall_gpu}s ===", flush=True)

    if not solved_ordered:
        print("[FATAL] Zero puzzles solved in Step 1!", flush=True)
        return 1

    # =========================================================================
    # Step 2: Arm 2b — Post-Cold triwalk_v9 --no-cold-island (4 threads, 4 chunks)
    # =========================================================================
    tw9_bin = str(tw9_dir / "triwalk_v9")
    tw9_work = work_root / "tw9_arm2b_out"
    tw9_work.mkdir(parents=True, exist_ok=True)
    tw9_env = dict(env)
    tw9_env["OMP_NUM_THREADS"] = "4"

    elapsed_before_tw9 = time.perf_counter() - t_all
    waves_needed = max(1, (len(solved_ordered) + 3) // 4)
    avail_for_tw9 = max(0.0, TOTAL_TARGET_GUARD_SEC - elapsed_before_tw9)
    tw9_sec = min(TW9_TARGET_SEC, max(TW9_MIN_SEC, int(avail_for_tw9 / max(1, waves_needed + 1))))
    print(
        f"=== Step 2 TW9 setup: solved={len(solved_ordered)} elapsed={elapsed_before_tw9:.1f}s avail={avail_for_tw9:.1f}s -> tw9_sec={tw9_sec}s/pz ===",
        flush=True,
    )

    arm2b_raw_map: dict[str, str] = {}
    tw9_chunks = [solved_ordered[i:i + 20] for i in range(0, len(solved_ordered), 20)]
    tw9_chunk_stats: list[dict] = []
    t_tw9_start = time.perf_counter()
    tw9_all_rc = 0

    for ti, tids in enumerate(tw9_chunks):
        c_out_csv = ckpt_dir / f"arm2b_tw9_c{ti}.csv"
        c_work = tw9_work / f"c{ti}"
        c_work.mkdir(parents=True, exist_ok=True)
        cmd_tw9 = [
            tw9_bin,
            "--puzzles", str(puzzles_csv),
            "--init", str(out_dir / "arm2a_cold_gpuwarm.csv"),
            "--ids", ",".join(tids),
            "--seconds-per-puzzle", str(tw9_sec),
            "--threads", "4",
            "--seed", str(300500 + ti * 1000),
            "--soft-reg-cap", "52",
            "--no-17d",
            "--no-17e",
            "--no-move18",
            "--no-hub-insert",
            "--no-internal-lll",
            "--no-midtree-rr",
            "--no-cold-island",
            "--out-dir", str(c_work),
            "--out-csv", str(c_out_csv),
        ]
        print(f"=== [TW9 Chunk {ti+1}/{len(tw9_chunks)}] n={len(tids)} tw9_sec={tw9_sec}s ===", flush=True)
        tr = run_cap(cmd_tw9, work_root, tw9_env, timeout=tw9_sec * max(2, (len(tids) + 3) // 4) + 300)
        (ckpt_dir / f"arm2b_tw9_c{ti}.log").write_text(
            f"$ {' '.join(cmd_tw9)}\nrc={tr['returncode']} dt={tr['elapsed_sec']}s\n{tr['stdout']}\n{tr['stderr']}\n",
            encoding="utf-8",
        )
        print(f"=== [TW9 Chunk {ti+1}/{len(tw9_chunks)}] rc={tr['returncode']} wall={tr['elapsed_sec']}s ===", flush=True)
        for ln in tr["stdout"].splitlines():
            if ln.strip():
                print(ln, flush=True)
        if tr["returncode"] != 0:
            tw9_all_rc = tr["returncode"]

        arm2b_raw_map.update(load_csv_map(c_out_csv))

        # Monotone checkpoint update
        arm2_best_tmp = {}
        for pid in solved_ordered:
            cand = arm1_map.get(pid)
            if pid in arm2a_map and (cand is None or prog_len(arm2a_map[pid]) <= prog_len(cand)):
                cand = arm2a_map[pid]
            if pid in arm2b_raw_map and (cand is None or prog_len(arm2b_raw_map[pid]) < prog_len(cand)):
                cand = arm2b_raw_map[pid]
            if cand is not None:
                arm2_best_tmp[pid] = cand

        write_csv(out_dir / "arm2b_tw9_raw.csv", ordered_ids, arm2b_raw_map)
        write_csv(out_dir / "arm2_cold_polished.csv", ordered_ids, arm2_best_tmp)
        write_csv(ckpt_dir / f"ckpt_tw9_chunk{ti}.csv", ordered_ids, arm2_best_tmp)

        tw9_chunk_stats.append({
            "chunk": ti,
            "n_puzzles": len(tids),
            "rc": tr["returncode"],
            "wall_sec": tr["elapsed_sec"],
            "tw9_done_count": len(arm2b_raw_map),
            "arm2_best_sum_ops": sum(prog_len(v) for v in arm2_best_tmp.values()),
        })

    wall_tw9 = round(time.perf_counter() - t_tw9_start, 2)

    # =========================================================================
    # Step 3: Final Monotone Merge & Summary
    # =========================================================================
    arm2_best: dict[str, str] = {}
    per_puzzle_lens: dict[str, dict] = {}
    for pid in solved_ordered:
        l1 = prog_len(arm1_map[pid]) if pid in arm1_map else None
        l2a = prog_len(arm2a_map[pid]) if pid in arm2a_map else None
        cand = arm1_map.get(pid)
        src = "arm1_cold"
        if pid in arm2a_map and (cand is None or prog_len(arm2a_map[pid]) <= prog_len(cand)):
            cand = arm2a_map[pid]
            src = "arm2a_gpuwarm"
        l2b = None
        if pid in arm2b_raw_map:
            l2b = prog_len(arm2b_raw_map[pid])
            if cand is None or l2b < prog_len(cand):
                cand = arm2b_raw_map[pid]
                src = "arm2b_tw9"
        assert cand is not None
        arm2_best[pid] = cand
        per_puzzle_lens[pid] = {
            "arm1_ops": l1,
            "arm2a_ops": l2a,
            "arm2b_raw_ops": l2b,
            "arm2_best_ops": prog_len(cand),
            "best_src": src,
        }

    write_csv(out_dir / "arm1_cold.csv", ordered_ids, arm1_map)
    write_csv(out_dir / "arm2a_cold_gpuwarm.csv", ordered_ids, arm2a_map)
    write_csv(out_dir / "arm2b_tw9_raw.csv", ordered_ids, arm2b_raw_map)
    write_csv(out_dir / "arm2_cold_polished.csv", ordered_ids, arm2_best)

    summary = {
        "batch_id": "wave30_regbeam_mix5564",
        "target_count": len(ordered_ids),
        "solved_count": len(solved_ordered),
        "config": {
            "cold_sec": COLD_SEC,
            "warm_sec": WARM_SEC,
            "warm_rounds": WARM_ROUNDS,
            "beam_states": BEAM_STATES,
            "branch_per_state": BRANCH_PER_STATE,
            "reg_cap": REG_CAP,
            "probe_targets": PROBE_TARGETS,
            "bloom_mb": BLOOM_MB,
            "beam_width": BEAM_WIDTH,
            "expand_width": EXPAND_WIDTH,
            "range_radius": RANGE_RADIUS,
            "alpha_shared": ALPHA_SHARED,
            "tw9_sec_used": tw9_sec,
        },
        "stage0": stage0_report,
        "timings": {
            "wall_gpu_sec": wall_gpu,
            "wall_tw9_sec": wall_tw9,
            "wall_total_sec": round(time.perf_counter() - t_all, 2),
        },
        "gpu_chunks": chunk_timings,
        "tw9_chunks": tw9_chunk_stats,
        "rc": {"gpu_chunks": gpu_rcs, "tw9": tw9_all_rc},
        "totals": {
            "arm1_sum": sum(prog_len(arm1_map[p]) for p in solved_ordered if p in arm1_map),
            "arm2a_sum": sum(prog_len(arm2a_map[p]) for p in solved_ordered if p in arm2a_map),
            "arm2_best_sum": sum(prog_len(arm2_best[p]) for p in solved_ordered),
        },
        "per_puzzle_lens": per_puzzle_lens,
        "gpu_puzzles": gpu_puzzles,
    }
    (out_dir / "mix5564_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(
        f"=== WAVE 30 MIX5564 COMPLETE: solved={len(solved_ordered)}/81 "
        f"arm1={summary['totals']['arm1_sum']} arm2a={summary['totals']['arm2a_sum']} "
        f"arm2={summary['totals']['arm2_best_sum']} wall={summary['timings']['wall_total_sec']}s ===",
        flush=True,
    )
    all_gpu_ok = all(r["rc0"] == 0 and r["rc1"] == 0 for r in gpu_rcs)
    return 0 if (all_gpu_ok and tw9_all_rc == 0 and len(solved_ordered) == 81) else 1


if __name__ == "__main__":
    sys.exit(main())
'''


def stage_dataset(username: str, selected: List[Dict]) -> dict:
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    ordered_ids = [x["id"] for x in selected]
    gpu0_ids = [pid for i, pid in enumerate(ordered_ids) if i % 2 == 0]
    gpu1_ids = [pid for i, pid in enumerate(ordered_ids) if i % 2 == 1]

    runner_path = RUN_DIR / "mix5564_runner.py"
    plan_path = RUN_DIR / "puzzle_plan.json"
    runner_path.write_text(MIX5564_RUNNER_SRC, encoding="utf-8")
    # Pure cold isolation: only IDs and GPU sharding, zero head/warm data
    plan_path.write_text(
        json.dumps({"ordered_ids": ordered_ids, "gpu0_ids": gpu0_ids, "gpu1_ids": gpu1_ids}, indent=2) + "\n",
        encoding="utf-8",
    )

    staged = build_staged_dataset(
        slug=DATASET_SLUG,
        title=DATASET_TITLE,
        username=username,
        includes=[
            "cuda/regbeam_cold_gpu",
            "cpp/include/verifier.hpp",
            "cpp/scheduler/reg_sched.hpp",
            "cpp/triwalk_v9",
        ],
        extra_files=[
            (runner_path, "runners/mix5564_runner.py"),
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


def run_cli_verifier(csv_path: Path) -> Tuple[bool, Dict]:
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
        f"total_ops={parsed.get('total_ops')} peak_max={parsed.get('max_peak_live_regs')}"
    )
    return True, parsed


def analyze_and_verify(selected: List[Dict]) -> int:
    ordered_ids = [x["id"] for x in selected]
    meta_by_id = {x["id"]: x for x in selected}

    puzzles_raw: Dict[str, Dict] = {}
    with PUZZLES_CSV.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row["id"] in meta_by_id:
                puzzles_raw[row["id"]] = {
                    "starts": json.loads(row["starting_values"]),
                    "targets": set(json.loads(row["targets"])),
                }

    head_map = load_csv_map(HEAD_CSV)
    arm1_map = load_csv_map(RUN_DIR / "arm1_cold.csv")
    arm2a_map = load_csv_map(RUN_DIR / "arm2a_cold_gpuwarm.csv")
    arm2b_map = load_csv_map(RUN_DIR / "arm2b_tw9_raw.csv")
    arm2_map = load_csv_map(RUN_DIR / "arm2_cold_polished.csv")

    ver_results = {}
    all_ok = True
    for label, fname in [
        ("arm1", "arm1_cold.csv"),
        ("arm2a", "arm2a_cold_gpuwarm.csv"),
        ("arm2b", "arm2b_tw9_raw.csv"),
        ("arm2", "arm2_cold_polished.csv"),
    ]:
        p = RUN_DIR / fname
        if not p.is_file():
            print(f"[WARN] Missing {p}")
            if label != "arm2b":
                all_ok = False
            continue
        ok, parsed = run_cli_verifier(p)
        ver_results[label] = parsed
        if not ok:
            all_ok = False

    from src.verifier import load_puzzles, verify_program

    pz_objs = load_puzzles(PUZZLES_CSV)
    rows_out = []
    winners: Dict[str, str] = {}
    best_verified_map: Dict[str, str] = {}

    tot_head = tot_a1 = tot_a2a = tot_best = 0
    wins_ops = wins_peak_only = ties_exact = losses = missing = 0
    wins_arm1_ops = wins_arm2a_ops = 0
    total_ops_saved = 0
    head_pk48 = 0
    after_pk48 = 0
    pk48_cleared = 0
    pk48_introduced = 0

    for pid in ordered_ids:
        pz = pz_objs[pid]
        vr_h = verify_program(pz, head_map[pid])
        if not vr_h.valid:
            raise RuntimeError(f"Head invalid for {pid}: {vr_h.error}")
        tot_head += vr_h.length
        if vr_h.peak_live_regs == 48:
            head_pk48 += 1

        cands = []
        vr_by_arm = {}
        for arm_name, amap in (
            ("arm1_cold", arm1_map),
            ("arm2a_gpuwarm", arm2a_map),
            ("arm2b_tw9", arm2b_map),
            ("arm2_polished", arm2_map),
        ):
            if pid in amap:
                vr = verify_program(pz, amap[pid])
                vr_by_arm[arm_name] = vr
                if vr.valid:
                    cands.append((vr.length, vr.peak_live_regs, arm_name, amap[pid], vr))

        if not cands:
            missing += 1
            if vr_h.peak_live_regs == 48:
                after_pk48 += 1
            rows_out.append({"id": pid, "missing": True, "head_ops": vr_h.length, "head_peak": vr_h.peak_live_regs})
            continue

        cands.sort(key=lambda x: (x[0], x[1]))
        best_ops, best_pk, best_src, best_prog, vr_best = cands[0]
        best_verified_map[pid] = best_prog
        tot_best += best_ops

        vr_1 = vr_by_arm.get("arm1_cold")
        vr_2a = vr_by_arm.get("arm2a_gpuwarm")
        if vr_1 and vr_1.valid:
            tot_a1 += vr_1.length
            if vr_1.length < vr_h.length:
                wins_arm1_ops += 1
        if vr_2a and vr_2a.valid:
            tot_a2a += vr_2a.length
            if vr_2a.length < vr_h.length:
                wins_arm2a_ops += 1

        delta = best_ops - vr_h.length
        is_strict_win = (best_ops < vr_h.length) or (best_ops == vr_h.length and best_pk < vr_h.peak_live_regs)

        if best_ops < vr_h.length:
            wins_ops += 1
            total_ops_saved += (vr_h.length - best_ops)
            winners[pid] = best_prog
            final_pk = best_pk
        elif best_ops == vr_h.length and best_pk < vr_h.peak_live_regs:
            wins_peak_only += 1
            winners[pid] = best_prog
            final_pk = best_pk
        elif best_ops == vr_h.length:
            ties_exact += 1
            final_pk = vr_h.peak_live_regs
        else:
            losses += 1
            final_pk = vr_h.peak_live_regs

        if final_pk == 48:
            after_pk48 += 1
        if is_strict_win:
            if vr_h.peak_live_regs == 48 and best_pk < 48:
                pk48_cleared += 1
            elif vr_h.peak_live_regs < 48 and best_pk == 48:
                pk48_introduced += 1

        non_t = set(puzzles_raw[pid]["starts"]) | puzzles_raw[pid]["targets"]
        vs_h = replay_value_set(puzzles_raw[pid]["starts"], head_map[pid]) - non_t
        vs_b = replay_value_set(puzzles_raw[pid]["starts"], best_prog) - non_t
        jacc = jaccard_dist(vs_h, vs_b)

        rows_out.append({
            "id": pid,
            "max_bits": meta_by_id[pid]["max_bits"],
            "min_bits": meta_by_id[pid]["min_bits"],
            "n_targets": meta_by_id[pid]["n_targets"],
            "head_ops": vr_h.length,
            "head_peak": vr_h.peak_live_regs,
            "arm1_ops": vr_1.length if (vr_1 and vr_1.valid) else None,
            "arm1_peak": vr_1.peak_live_regs if (vr_1 and vr_1.valid) else None,
            "arm2a_ops": vr_2a.length if (vr_2a and vr_2a.valid) else None,
            "arm2a_peak": vr_2a.peak_live_regs if (vr_2a and vr_2a.valid) else None,
            "best_ops": best_ops,
            "best_peak": best_pk,
            "best_src": best_src,
            "delta_vs_head": delta,
            "strict_win": is_strict_win,
            "win_type": "ops" if best_ops < vr_h.length else ("peak" if is_strict_win else ("tie" if delta == 0 else "loss")),
            "jaccard_vs_head": round(jacc, 4),
        })

    # Write verified monotone best + strict winners patch CSV
    best_csv = RUN_DIR / "arm2_best_verified.csv"
    with best_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "program"])
        for pid in ordered_ids:
            if pid in best_verified_map:
                w.writerow([pid, best_verified_map[pid]])

    win_csv = RUN_DIR / "winners_mix5564.csv"
    with win_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "program"])
        for pid in ordered_ids:
            if pid in winners:
                w.writerow([pid, winners[pid]])

    ok_best, ver_best = run_cli_verifier(best_csv)
    ver_results["arm2_best_verified"] = ver_best
    if not ok_best:
        all_ok = False

    if winners:
        ok_win, ver_win = run_cli_verifier(win_csv)
        ver_results["winners_mix5564"] = ver_win
        if not ok_win:
            all_ok = False

    # Print summary & top 20 wins
    strict_rows = [r for r in rows_out if not r.get("missing") and r["strict_win"]]
    strict_rows.sort(key=lambda r: (r["delta_vs_head"], r["best_peak"] - r["head_peak"], r["id"]))

    print("\n=== WAVE 30 MIX5564 SUMMARY (vs 138,605 HEAD) ===")
    print(
        f"Solved={len(best_verified_map)}/81 (missing={missing}) | "
        f"Head={tot_head} | Arm1={tot_a1} (ops_wins={wins_arm1_ops}) | "
        f"Arm2a={tot_a2a} (ops_wins={wins_arm2a_ops}) | Best={tot_best}"
    )
    print(
        f"Strict Wins={len(winners)}/81 (ops_wins={wins_ops}, peak_only_wins={wins_peak_only}, "
        f"ties={ties_exact}, losses={losses}) | Total Ops Saved=-{total_ops_saved} "
        f"(new projected head={138605 - total_ops_saved})"
    )
    print(
        f"pk48 on 81 set: before={head_pk48} -> after={after_pk48} "
        f"(cleared={pk48_cleared}, introduced={pk48_introduced}, net={after_pk48 - head_pk48:+d})"
    )
    print("\nTop 20 Strict Wins:")
    print(f"{'Rank':>4} {'ID':<12} {'Bits':>4} {'Head':>9} {'Arm1':>9} {'Best':>9} {'Delta':>6} {'Src':<14} {'Jacc':>6}")
    for idx, r in enumerate(strict_rows[:20], 1):
        h_s = f"{r['head_ops']}(p{r['head_peak']})"
        a1_s = f"{r['arm1_ops']}(p{r['arm1_peak']})" if r["arm1_ops"] is not None else "-"
        b_s = f"{r['best_ops']}(p{r['best_peak']})"
        print(
            f"{idx:>4} {r['id']:<12} {r['max_bits']:>3}b {h_s:>9} {a1_s:>9} {b_s:>9} "
            f"{r['delta_vs_head']:>+6} {r['best_src']:<14} {r['jaccard_vs_head']:>6.3f}"
        )

    analysis = {
        "batch_id": BATCH_ID,
        "head_baseline_total": 138605,
        "target_count": len(ordered_ids),
        "solved_count": len(best_verified_map),
        "missing_count": missing,
        "tot_head_on_target": tot_head,
        "tot_arm1": tot_a1,
        "tot_arm2a": tot_a2a,
        "tot_best": tot_best,
        "wins_arm1_ops": wins_arm1_ops,
        "wins_arm2a_ops": wins_arm2a_ops,
        "strict_wins_total": len(winners),
        "wins_ops": wins_ops,
        "wins_peak_only": wins_peak_only,
        "ties_exact": ties_exact,
        "losses": losses,
        "total_ops_saved": total_ops_saved,
        "projected_new_head": 138605 - total_ops_saved,
        "pk48_before_on_81": head_pk48,
        "pk48_after_on_81": after_pk48,
        "pk48_cleared": pk48_cleared,
        "pk48_introduced": pk48_introduced,
        "pk48_net_delta": after_pk48 - head_pk48,
        "avg_jaccard_on_wins": round(
            sum(r["jaccard_vs_head"] for r in strict_rows) / len(strict_rows), 4
        ) if strict_rows else None,
        "top20_wins": strict_rows[:20],
        "rows": rows_out,
        "verifier_summaries": ver_results,
    }
    (RUN_DIR / "local_analysis.json").write_text(json.dumps(analysis, indent=2) + "\n", encoding="utf-8")
    print(f"\n[SAVED] {win_csv} ({len(winners)} strict wins) & {RUN_DIR / 'local_analysis.json'}")
    return 0 if all_ok else 1


def copy_pulled_outputs(out_sub: Path) -> None:
    for name in (
        "arm1_cold.csv",
        "arm2a_cold_gpuwarm.csv",
        "arm2b_tw9_raw.csv",
        "arm2_cold_polished.csv",
        "mix5564_summary.json",
        "stage0_report.json",
    ):
        src = out_sub / name
        if src.is_file():
            (RUN_DIR / name).write_bytes(src.read_bytes())
