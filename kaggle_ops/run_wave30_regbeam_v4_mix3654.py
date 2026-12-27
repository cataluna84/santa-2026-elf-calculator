#!/usr/bin/env python3
"""Offline wave30 regbeam v4 mix3654 recipe. See the RegBeam preparation report for prerequisites."""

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
DATASET_TITLE = "Santa 2026 Wave30 RegBeam v4 Mix3654"
BATCH_ID = "wave30_regbeam_v4_mix3654"

EXCLUDED_46_54 = {"scored_0012", "scored_0964", "scored_0293"}
EXCLUDED_36_45 = {"scored_0673"}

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


def select_target_cohort() -> Tuple[List[Dict], List[str], List[str]]:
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
    n_46_54 = 0
    n_36_45 = 0

    with PUZZLES_CSV.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            pid = row["id"]
            if pid not in meta_map:
                continue
            fam = meta_map[pid].get("predicted_family")
            if fam != "mixed":
                continue
            targets = json.loads(row["targets"])
            vl = int(row["value_limit"])
            max_t = max(targets)
            max_bits = max_t.bit_length()
            min_bits = min(targets).bit_length()
            r_ratio = vl / max_t

            slice_name = None
            if 46 <= max_bits <= 54:
                if pid in EXCLUDED_46_54:
                    continue
                slice_name = "mixed_46_54b"
                n_46_54 += 1
            elif 36 <= max_bits <= 45:
                if r_ratio < 2.0 or pid in EXCLUDED_36_45:
                    continue
                slice_name = "mixed_36_45b"
                n_36_45 += 1
            else:
                continue

            head_ops = len(json.loads(head_map[pid]))
            selected.append({
                "id": pid,
                "slice": slice_name,
                "family": "mixed",
                "max_bits": max_bits,
                "min_bits": min_bits,
                "n_targets": len(targets),
                "vl_maxT": round(r_ratio, 4),
                "head_ops": head_ops,
            })

    selected.sort(key=lambda x: (-x["head_ops"], x["id"]))
    if len(selected) != 104 or n_46_54 != 68 or n_36_45 != 36:
        raise RuntimeError(
            f"Cohort mismatch: total={len(selected)} (expected 104), "
            f"46-54b={n_46_54} (expected 68), 36-45b_r>=2={n_36_45} (expected 36)"
        )

    # Snake-interleave descending by Head ops so GPU0 and GPU1 have balanced difficulty & highest leverage first
    gpu0_ids: List[str] = []
    gpu1_ids: List[str] = []
    for idx, item in enumerate(selected):
        if (idx % 4) in (0, 3):
            gpu0_ids.append(item["id"])
        else:
            gpu1_ids.append(item["id"])
    assert len(gpu0_ids) == 52 and len(gpu1_ids) == 52
    return selected, gpu0_ids, gpu1_ids


MIX3654_RUNNER_SRC = r'''#!/usr/bin/env python3
"""Remote Kaggle 2x Tesla T4 GPU runner for Wave 30 Track D RegBeam-v4 Production Harvest
(104 remaining mixed 46-54b + high-headroom 36-45b r>=2.0 puzzles):
  Step 0: Clean build (cuda/regbeam_v4_gpu + cpp/triwalk_v9).
  Step 1 (Pure Cold): Arm 1 (RegBeam-v4 Raw Cold, 110s/pz) + Arm 2a (GPU Warm + LargeDiv, 35s/pz, 4 rounds)
          across 2x T4 in two independent concurrent threads (52 GPU0 + 52 GPU1 in 10 chunks of 5..6 each),
          writing incremental checkpoint CSVs every chunk (~10 puzzles) with zero GPU barrier skew.
  Step 2 (Pure Cold): Arm 2b (triwalk_v9 --no-cold-island --soft-reg-cap 52, 45s/pz on 4 CPU threads)
          in 9 chunks (12x8 + 8 = 104), saving incremental checkpoints after every chunk.
  Step 3: Exact (ops, peak_live_regs) monotone merges + mix3654_summary.json.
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

COLD_SEC = 110
WARM_SEC = 35
WARM_ROUNDS = 4
BEAM_STATES = 6
BRANCH_PER_STATE = 3
REG_CAP = 45
SOFT_PEAK_CAP = 62
MAX_REMAT_OPS = 16
PROBE_TARGETS = 7
BLOOM_MB = 6144
BEAM_WIDTH = 32768
EXPAND_WIDTH = 16384
RANGE_RADIUS = 128
ALPHA_SHARED = 0.45

TW9_TARGET_SEC = 45
TW9_MIN_SEC = 20
GPU_PHASE_GUARD_SEC = 9300      # 2.58h: stop launching new GPU chunks beyond this
TOTAL_TARGET_GUARD_SEC = 10800  # 3.00h: target finish well under 3.20h (11520s) hard cap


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

    sys.path.insert(0, str(work_root))
    from src.verifier import load_puzzles, verify_program

    plan = json.loads((work_root / "runners" / "puzzle_plan.json").read_text(encoding="utf-8"))
    ordered_ids: list[str] = plan["ordered_ids"]
    gpu0_ids: list[str] = plan["gpu0_ids"]
    gpu1_ids: list[str] = plan["gpu1_ids"]
    assert len(ordered_ids) == 104 and len(gpu0_ids) == 52 and len(gpu1_ids) == 52

    src_dir = work_root / "cuda" / "regbeam_v4_gpu"
    tw9_dir = work_root / "cpp" / "triwalk_v9"
    puzzles_csv = find_puzzles_csv(os.environ.get("SANTA_PUZZLES_CSV"))
    pz_objs = load_puzzles(puzzles_csv)
    env = dict(os.environ)

    def prog_key(pid: str, prog_json: str) -> tuple[int, int]:
        vr = verify_program(pz_objs[pid], prog_json)
        if not vr.valid:
            return (999999, 999999)
        return (vr.length, vr.peak_live_regs)

    # =========================================================================
    # Step 0: Environment info + Clean Build (regbeam_v4_gpu + triwalk_v9)
    # =========================================================================
    smi = run_cap(["nvidia-smi", "--query-gpu=index,name,memory.total,memory.free", "--format=csv"], src_dir, env, 30)
    nvcc_v = run_cap(["nvcc", "--version"], src_dir, env, 30)
    nproc_r = run_cap(["nproc"], src_dir, env, 15)
    print("=== NVIDIA-SMI ===\n" + smi["stdout"].strip(), flush=True)
    print("=== NVCC ===\n" + nvcc_v["stdout"].strip(), flush=True)
    print("=== NPROC === " + nproc_r["stdout"].strip(), flush=True)

    run_cap(["make", "clean"], src_dir, env, 30)
    t_b0 = time.perf_counter()
    build_gpu = run_cap(["make", "-j4", "regbeam_v4_gpu"], src_dir, env, 360)
    build_tw9 = run_cap(["make", "-j4", "triwalk_v9"], tw9_dir, env, 360)
    wall_build = round(time.perf_counter() - t_b0, 2)

    warn_lines = [
        ln for ln in (build_gpu["stderr"] + "\n" + build_gpu["stdout"]).splitlines()
        if "warning:" in ln.lower()
    ]
    print(f"=== BUILD regbeam_v4_gpu rc={build_gpu['returncode']} dt={build_gpu['elapsed_sec']}s warnings={len(warn_lines)} ===", flush=True)
    print(f"=== BUILD triwalk_v9 rc={build_tw9['returncode']} dt={build_tw9['elapsed_sec']}s ===", flush=True)

    build_report = {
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
    # Step 1 (PURE COLD): Arm 1 (Cold 110s/pz) + Arm 2a (GPU Warm 35s/pz, 4r)
    #   Two independent threads (GPU0 + GPU1) across 10 chunks [5x8 + 6x2 = 52]
    #   so neither GPU waits on the other, saving checkpoints every ~5-10 puzzles!
    # =========================================================================
    bin_path = str(src_dir / "regbeam_v4_gpu")
    gpu_env = dict(env)
    gpu_env["OMP_NUM_THREADS"] = "2"

    chunk_sizes = [5, 5, 5, 5, 5, 5, 5, 5, 6, 6]
    gpu_chunks = {
        0: split_chunks(gpu0_ids, chunk_sizes),
        1: split_chunks(gpu1_ids, chunk_sizes),
    }

    lock = threading.Lock()
    arm1_map: dict[str, str] = {}
    arm2a_map: dict[str, str] = {}
    gpu_puzzles: list[dict] = []
    chunk_timings: list[dict] = []
    last_ckpt_milestone = [0]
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
            "--soft-peak-cap", str(SOFT_PEAK_CAP),
            "--max-remat-ops", str(MAX_REMAT_OPS),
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

    def gpu_worker(gpu_idx: int) -> None:
        chunks = gpu_chunks[gpu_idx]
        full_log = out_dir / f"regbeam_gpu{gpu_idx}.log"
        with full_log.open("w", encoding="utf-8") as flog:
            for ci, c_ids in enumerate(chunks):
                elapsed_now = time.perf_counter() - t_all
                if elapsed_now > GPU_PHASE_GUARD_SEC:
                    msg = f"[GUARD GPU{gpu_idx}] Elapsed {elapsed_now:.1f}s > {GPU_PHASE_GUARD_SEC}s before chunk {ci}; stopping GPU{gpu_idx}."
                    print(msg, flush=True)
                    flog.write(msg + "\n")
                    flog.flush()
                    break

                a1_p = ckpt_dir / f"arm1_g{gpu_idx}_c{ci}.csv"
                a2a_p = ckpt_dir / f"arm2a_g{gpu_idx}_c{ci}.csv"
                st_p = ckpt_dir / f"stats_g{gpu_idx}_c{ci}.json"
                lg_p = ckpt_dir / f"regbeam_g{gpu_idx}_c{ci}.log"

                seed = 304100 + gpu_idx * 50000 + ci * 1000
                cmd = make_gpu_cmd(gpu_idx, c_ids, seed, a1_p, a2a_p, st_p)
                print(f"=== [GPU{gpu_idx} Chunk {ci+1}/{len(chunks)}] n={len(c_ids)} @ t={elapsed_now:.1f}s ===", flush=True)

                t_c0 = time.perf_counter()
                with lg_p.open("w", encoding="utf-8") as flc:
                    cp = subprocess.run(cmd, cwd=str(src_dir), env=gpu_env, stdout=flc, stderr=subprocess.STDOUT, check=False)
                dt_c = round(time.perf_counter() - t_c0, 2)

                chunk_log_txt = lg_p.read_text(encoding="utf-8", errors="replace") if lg_p.is_file() else ""
                flog.write(f"=== Chunk {ci} rc={cp.returncode} dt={dt_c}s ===\n{chunk_log_txt}\n")
                flog.flush()

                c_a1 = load_csv_map(a1_p)
                c_a2a = load_csv_map(a2a_p)
                c_stats = []
                if st_p.is_file():
                    try:
                        c_stats = json.loads(st_p.read_text(encoding="utf-8")).get("puzzles", [])
                    except Exception as exc:
                        print(f"[WARN] Failed reading {st_p}: {exc}", flush=True)

                with lock:
                    for pid in c_ids:
                        if pid in c_a1:
                            arm1_map[pid] = c_a1[pid]
                        cand = c_a1.get(pid)
                        if pid in c_a2a:
                            if cand is None or prog_key(pid, c_a2a[pid]) <= prog_key(pid, cand):
                                cand = c_a2a[pid]
                        if cand is not None:
                            arm2a_map[pid] = cand
                    gpu_puzzles.extend(c_stats)

                    write_csv(out_dir / "arm1_cold.csv", ordered_ids, arm1_map)
                    write_csv(out_dir / "arm2a_cold_gpuwarm.csv", ordered_ids, arm2a_map)

                    solved_n = len(arm2a_map)
                    if solved_n >= last_ckpt_milestone[0] + 10 or solved_n == len(ordered_ids):
                        last_ckpt_milestone[0] = (solved_n // 10) * 10
                        write_csv(ckpt_dir / f"ckpt_gpu_p{solved_n:03d}_arm1.csv", ordered_ids, arm1_map)
                        write_csv(ckpt_dir / f"ckpt_gpu_p{solved_n:03d}_arm2a.csv", ordered_ids, arm2a_map)

                    a1_sum = sum(prog_len(v) for v in arm1_map.values())
                    a2a_sum = sum(prog_len(v) for v in arm2a_map.values())
                    cinfo = {
                        "gpu": gpu_idx,
                        "chunk": ci,
                        "n_puzzles": len(c_ids),
                        "rc": cp.returncode,
                        "wall_sec": dt_c,
                        "elapsed_total_sec": round(time.perf_counter() - t_all, 2),
                        "solved_total": solved_n,
                        "arm1_sum_ops": a1_sum,
                        "arm2a_sum_ops": a2a_sum,
                    }
                    chunk_timings.append(cinfo)
                    (ckpt_dir / "progress.json").write_text(
                        json.dumps({"gpu_chunks": chunk_timings}, indent=2) + "\n", encoding="utf-8"
                    )
                    print(
                        f"[CKPT GPU{gpu_idx} c{ci+1}/{len(chunks)}] rc={cp.returncode} dt={dt_c}s | "
                        f"solved={solved_n}/104 arm1_sum={a1_sum} arm2a_sum={a2a_sum} elapsed={cinfo['elapsed_total_sec']}s",
                        flush=True,
                    )
                    for ln in chunk_log_txt.splitlines():
                        if ln.startswith("[GPU ") or ln.startswith("[DONE ") or "[ERROR]" in ln:
                            print("  " + ln, flush=True)

    th0 = threading.Thread(target=gpu_worker, args=(0,), daemon=False)
    th1 = threading.Thread(target=gpu_worker, args=(1,), daemon=False)
    th0.start()
    th1.start()
    th0.join()
    th1.join()

    wall_gpu = round(time.perf_counter() - t_gpu_start, 2)
    solved_ordered = [pid for pid in ordered_ids if pid in arm2a_map]
    print(f"=== Step 1 GPU phase complete: solved={len(solved_ordered)}/104 wall_gpu={wall_gpu}s ===", flush=True)

    if not solved_ordered:
        print("[FATAL] Zero puzzles solved in Step 1!", flush=True)
        return 1

    # =========================================================================
    # Step 2 (PURE COLD): Arm 2b — Post-Cold triwalk_v9 (--no-cold-island --soft-reg-cap 52)
    #   4 concurrent 1-thread workers across chunks of 12 puzzles (checkpoint every 12 puzzles)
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
        f"=== Step 2 TW9 setup: solved={len(solved_ordered)} elapsed={elapsed_before_tw9:.1f}s "
        f"avail={avail_for_tw9:.1f}s -> tw9_sec={tw9_sec}s/pz ===",
        flush=True,
    )

    arm2b_raw_map: dict[str, str] = {}
    tw9_chunks = [solved_ordered[i:i + 12] for i in range(0, len(solved_ordered), 12)]
    tw9_chunk_stats: list[dict] = []
    t_tw9_start = time.perf_counter()
    tw9_all_rc = 0
    tw9_full_log = out_dir / "arm2b_tw9.log"

    with tw9_full_log.open("w", encoding="utf-8") as ftw:
        for ti, tids in enumerate(tw9_chunks):
            elapsed_now = time.perf_counter() - t_all
            if elapsed_now > TOTAL_TARGET_GUARD_SEC - 120:
                msg = f"[GUARD TW9] Elapsed {elapsed_now:.1f}s near guard {TOTAL_TARGET_GUARD_SEC}s before chunk {ti}; stopping TW9."
                print(msg, flush=True)
                ftw.write(msg + "\n")
                break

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
                "--seed", str(304500 + ti * 1000),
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
            print(f"=== [TW9 Chunk {ti+1}/{len(tw9_chunks)}] n={len(tids)} tw9_sec={tw9_sec}s @ t={elapsed_now:.1f}s ===", flush=True)
            tr = run_cap(cmd_tw9, work_root, tw9_env, timeout=tw9_sec * max(2, (len(tids) + 3) // 4) + 300)
            ftw.write(f"=== TW9 Chunk {ti} rc={tr['returncode']} dt={tr['elapsed_sec']}s ===\n{tr['stdout']}\n{tr['stderr']}\n")
            ftw.flush()
            print(f"=== [TW9 Chunk {ti+1}/{len(tw9_chunks)}] rc={tr['returncode']} wall={tr['elapsed_sec']}s ===", flush=True)
            if tr["returncode"] != 0:
                tw9_all_rc = tr["returncode"]

            arm2b_raw_map.update(load_csv_map(c_out_csv))

            # Monotone checkpoint update by (length, peak_live_regs)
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
            write_csv(ckpt_dir / f"ckpt_tw9_c{ti}.csv", ordered_ids, arm2_best_tmp)

            tw9_chunk_stats.append({
                "chunk": ti,
                "n_puzzles": len(tids),
                "rc": tr["returncode"],
                "wall_sec": tr["elapsed_sec"],
                "elapsed_total_sec": round(time.perf_counter() - t_all, 2),
                "tw9_done_count": len(arm2b_raw_map),
                "arm2_best_sum_ops": sum(prog_len(v) for v in arm2_best_tmp.values()),
            })
            (ckpt_dir / "progress.json").write_text(
                json.dumps({"gpu_chunks": chunk_timings, "tw9_chunks": tw9_chunk_stats}, indent=2) + "\n",
                encoding="utf-8",
            )
            print(
                f"[CKPT TW9 {ti+1}/{len(tw9_chunks)}] done={len(arm2b_raw_map)}/{len(solved_ordered)} "
                f"arm2_best_sum={tw9_chunk_stats[-1]['arm2_best_sum_ops']} elapsed={tw9_chunk_stats[-1]['elapsed_total_sec']}s",
                flush=True,
            )

    wall_tw9 = round(time.perf_counter() - t_tw9_start, 2)

    # =========================================================================
    # Step 3: Final Monotone Merge & Summary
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
        per_puzzle_lens[pid] = {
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

    gpu_rc_nonzero = sum(1 for c in chunk_timings if c["rc"] != 0)
    summary = {
        "batch_id": "wave30_regbeam_v4_mix3654",
        "solved_count": len(solved_ordered),
        "expected_count": len(ordered_ids),
        "tw9_done_count": len(arm2b_raw_map),
        "config": {
            "cold_sec": COLD_SEC,
            "warm_sec": WARM_SEC,
            "warm_rounds": WARM_ROUNDS,
            "beam_states": BEAM_STATES,
            "branch_per_state": BRANCH_PER_STATE,
            "reg_cap": REG_CAP,
            "soft_peak_cap": SOFT_PEAK_CAP,
            "max_remat_ops": MAX_REMAT_OPS,
            "probe_targets": PROBE_TARGETS,
            "bloom_mb": BLOOM_MB,
            "beam_width": BEAM_WIDTH,
            "expand_width": EXPAND_WIDTH,
            "range_radius": RANGE_RADIUS,
            "alpha_shared": ALPHA_SHARED,
            "tw9_sec_used": tw9_sec,
            "tw9_threads": 4,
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
        "rc": {"gpu_nonzero_chunks": gpu_rc_nonzero, "tw9_all_rc": tw9_all_rc},
        "per_puzzle_lens": per_puzzle_lens,
        "gpu_puzzles": gpu_puzzles,
    }
    (out_dir / "mix3654_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(
        f"=== WAVE 30 REGBEAM-V4 MIX3654 COMPLETE: solved={len(solved_ordered)}/104 "
        f"tw9={len(arm2b_raw_map)}/104 wall={summary['timings']['wall_total_sec']}s ===",
        flush=True,
    )
    return 0 if (gpu_rc_nonzero == 0 and tw9_all_rc == 0 and len(solved_ordered) == len(ordered_ids)) else 1


if __name__ == "__main__":
    sys.exit(main())
'''


def stage_dataset(username: str, selected: List[Dict], gpu0_ids: List[str], gpu1_ids: List[str]) -> dict:
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    runner_path = RUN_DIR / "mix3654_runner.py"
    runner_path.write_text(MIX3654_RUNNER_SRC, encoding="utf-8")

    # Pure cold isolation: upload ONLY puzzle IDs (NO head ops or head solutions!)
    plan_path = RUN_DIR / "puzzle_plan.json"
    plan_obj = {
        "ordered_ids": [x["id"] for x in selected],
        "gpu0_ids": gpu0_ids,
        "gpu1_ids": gpu1_ids,
    }
    plan_path.write_text(json.dumps(plan_obj, indent=2) + "\n", encoding="utf-8")

    # Keep full metadata locally for post-run analysis (NOT uploaded to Kaggle)
    (RUN_DIR / "cohort_meta_local.json").write_text(json.dumps(selected, indent=2) + "\n", encoding="utf-8")

    staged = build_staged_dataset(
        slug=DATASET_SLUG,
        title=DATASET_TITLE,
        username=username,
        includes=[
            "cuda/regbeam_v4_gpu",
            "cpp/include/verifier.hpp",
            "cpp/scheduler/reg_sched.hpp",
            "cpp/triwalk_v9",
            "src/__init__.py",
            "src/verifier.py",
        ],
        extra_files=[
            (runner_path, "runners/mix3654_runner.py"),
            (plan_path, "runners/puzzle_plan.json"),
        ],
    )
    return staged


def sync_pulled_files(out_sub: Path) -> None:
    for name in (
        "arm1_cold.csv", "arm2a_cold_gpuwarm.csv", "arm2b_tw9_raw.csv", "arm2_cold_polished.csv",
        "mix3654_summary.json", "build_report.json",
        "regbeam_gpu0.log", "regbeam_gpu1.log", "arm2b_tw9.log",
    ):
        src = out_sub / name
        if src.is_file():
            (RUN_DIR / name).write_bytes(src.read_bytes())


def replay_value_set_and_divs(starts: List[int], targets: Set[int], prog_json: str) -> Tuple[Set[int], int, int, int]:
    regs: Dict[int, int] = {i: v for i, v in enumerate(starts)}
    vals: Set[int] = set(starts)
    tot_divs = 0
    large_divs = 0
    target_large_divs = 0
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
            tot_divs += 1
            if b > 10:
                large_divs += 1
                if v in targets:
                    target_large_divs += 1
        else:
            raise ValueError(f"Bad op {op}")
        regs[d] = v
        vals.add(v)
    return vals, tot_divs, large_divs, target_large_divs


def jaccard_dist(a: Set[int], b: Set[int]) -> float:
    u = a | b
    if not u:
        return 0.0
    return 1.0 - (len(a & b) / len(u))


def run_verifier_cli(csv_path: Path) -> Tuple[bool, Dict]:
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
        f"[VERIFIED] {csv_path.name}: valid={parsed.get('valid_count')}/{parsed.get('expected_count')} "
        f"total_score={parsed.get('total_score')} pk48={parsed.get('peak_live_at_cap_count')} "
        f"errors={parsed.get('error_count')}"
    )
    return True, parsed


def analyze_and_verify() -> int:
    selected, _, _ = select_target_cohort()
    ordered_ids = [x["id"] for x in selected]
    meta_by_id = {x["id"]: x for x in selected}

    puzzles: Dict[str, Dict] = {}
    with PUZZLES_CSV.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row["id"] in meta_by_id:
                puzzles[row["id"]] = {
                    "starts": json.loads(row["starting_values"]),
                    "targets": set(json.loads(row["targets"])),
                }

    head_map = load_csv_map(HEAD_CSV)
    arm1_map = load_csv_map(RUN_DIR / "arm1_cold.csv")
    arm2a_map = load_csv_map(RUN_DIR / "arm2a_cold_gpuwarm.csv")
    arm2b_map = load_csv_map(RUN_DIR / "arm2b_tw9_raw.csv")
    arm2_map = load_csv_map(RUN_DIR / "arm2_cold_polished.csv")

    summary_path = RUN_DIR / "mix3654_summary.json"
    gpu_stats_by_id: Dict[str, Dict] = {}
    if summary_path.is_file():
        summ = json.loads(summary_path.read_text(encoding="utf-8"))
        for g in summ.get("gpu_puzzles", []):
            gpu_stats_by_id[g["id"]] = g

    ver_results = {}
    all_ok = True
    for label, fname in [
        ("arm1", "arm1_cold.csv"),
        ("arm2a", "arm2a_cold_gpuwarm.csv"),
        ("arm2b_raw", "arm2b_tw9_raw.csv"),
        ("arm2", "arm2_cold_polished.csv"),
    ]:
        csv_path = RUN_DIR / fname
        if not csv_path.is_file():
            print(f"[WARN] Missing {csv_path}")
            if label in ("arm1", "arm2a", "arm2"):
                all_ok = False
            continue
        ok, parsed = run_verifier_cli(csv_path)
        ver_results[label] = parsed
        if not ok:
            all_ok = False

    from src.verifier import load_puzzles, verify_program

    pz_objs = load_puzzles(PUZZLES_CSV)
    rows_out = []
    winners: Dict[str, str] = {}
    tot_head = tot_a1 = tot_a2a = tot_a2 = 0
    wins_a1 = wins_a2a = wins_a2_ops = wins_a2_peak_only = 0
    ties_a2 = losses_a2 = 0
    ops_saved_total = 0
    head_pk48_cnt = 0
    arm2_pk48_cnt = 0
    best_post_merge_pk48_cnt = 0

    for pid in ordered_ids:
        meta = meta_by_id[pid]
        pz = pz_objs[pid]
        vr_h = verify_program(pz, head_map[pid])
        vr_1 = verify_program(pz, arm1_map[pid]) if pid in arm1_map else None
        vr_2a = verify_program(pz, arm2a_map[pid]) if pid in arm2a_map else None
        vr_2b = verify_program(pz, arm2b_map[pid]) if pid in arm2b_map else None
        vr_2 = verify_program(pz, arm2_map[pid]) if pid in arm2_map else None

        # Ensure strict monotone best across arm1, arm2a, arm2b, arm2
        best_prog = None
        best_vr = None
        best_src = None
        for src_name, pmap, vr in [
            ("arm1", arm1_map, vr_1),
            ("arm2a", arm2a_map, vr_2a),
            ("arm2b", arm2b_map, vr_2b),
            ("arm2", arm2_map, vr_2),
        ]:
            if vr is not None and vr.valid:
                if best_vr is None or (vr.length, vr.peak_live_regs) < (best_vr.length, best_vr.peak_live_regs):
                    best_vr = vr
                    best_prog = pmap[pid]
                    best_src = src_name

        non_t = set(puzzles[pid]["starts"]) | puzzles[pid]["targets"]
        vs_h, dh_tot, dh_big, dh_tbig = replay_value_set_and_divs(puzzles[pid]["starts"], puzzles[pid]["targets"], head_map[pid])
        vs_h -= non_t
        vs_1, d1_tot, d1_big, d1_tbig = replay_value_set_and_divs(puzzles[pid]["starts"], puzzles[pid]["targets"], arm1_map[pid]) if vr_1 and vr_1.valid else (set(), 0, 0, 0)
        vs_1 -= non_t
        vs_2, d2_tot, d2_big, d2_tbig = replay_value_set_and_divs(puzzles[pid]["starts"], puzzles[pid]["targets"], best_prog) if best_prog else (set(), 0, 0, 0)
        vs_2 -= non_t

        j1 = jaccard_dist(vs_h, vs_1) if vr_1 and vr_1.valid else 0.0
        j2 = jaccard_dist(vs_h, vs_2) if best_prog else 0.0

        lh, pkh = vr_h.length, vr_h.peak_live_regs
        l1 = vr_1.length if (vr_1 and vr_1.valid) else -1
        l2a = vr_2a.length if (vr_2a and vr_2a.valid) else -1
        l2 = best_vr.length if best_vr else -1
        pk2 = best_vr.peak_live_regs if best_vr else -1

        d1 = l1 - lh if l1 > 0 else 9999
        d2a = l2a - lh if l2a > 0 else 9999
        d2 = l2 - lh if l2 > 0 else 9999

        tot_head += lh
        if pkh >= pz.registers:
            head_pk48_cnt += 1
        if l1 > 0:
            tot_a1 += l1
            if l1 < lh:
                wins_a1 += 1
        if l2a > 0:
            tot_a2a += l2a
            if l2a < lh:
                wins_a2a += 1

        strict_win_kind = "none"
        post_merge_pk = pkh
        if l2 > 0:
            tot_a2 += l2
            if pk2 >= pz.registers:
                arm2_pk48_cnt += 1
            if l2 < lh:
                wins_a2_ops += 1
                ops_saved_total += (lh - l2)
                winners[pid] = best_prog
                strict_win_kind = "ops"
                post_merge_pk = pk2
            elif l2 == lh and pk2 < pkh:
                wins_a2_peak_only += 1
                winners[pid] = best_prog
                strict_win_kind = "peak_only"
                post_merge_pk = pk2
            elif l2 == lh:
                ties_a2 += 1
            else:
                losses_a2 += 1
        if post_merge_pk >= pz.registers:
            best_post_merge_pk48_cnt += 1

        gs = gpu_stats_by_id.get(pid, {})
        eng = gs.get("engine", {})
        rows_out.append({
            "id": pid,
            "slice": meta["slice"],
            "max_bits": meta["max_bits"],
            "n_targets": meta["n_targets"],
            "vl_maxT": meta["vl_maxT"],
            "head_ops": lh,
            "head_peak": pkh,
            "arm1_ops": l1,
            "arm1_peak": vr_1.peak_live_regs if (vr_1 and vr_1.valid) else None,
            "arm2a_ops": l2a,
            "arm2a_peak": vr_2a.peak_live_regs if (vr_2a and vr_2a.valid) else None,
            "arm2_ops": l2,
            "arm2_peak": pk2 if l2 > 0 else None,
            "best_src": best_src,
            "delta_arm1_vs_head": d1,
            "delta_arm2a_vs_head": d2a,
            "delta_arm2_vs_head": d2,
            "ops_saved": max(0, lh - l2) if l2 > 0 else 0,
            "peak_delta_if_win": (pk2 - pkh) if strict_win_kind != "none" else 0,
            "strict_win_kind": strict_win_kind,
            "jaccard_arm1_vs_head": round(j1, 4),
            "jaccard_arm2_vs_head": round(j2, 4),
            "divs_head": {"total": dh_tot, "d_gt_10": dh_big, "target_d_gt_10": dh_tbig},
            "divs_arm1": {"total": d1_tot, "d_gt_10": d1_big, "target_d_gt_10": d1_tbig},
            "divs_arm2": {"total": d2_tot, "d_gt_10": d2_big, "target_d_gt_10": d2_tbig},
            "winning_pass_kind": gs.get("winning_pass_kind", "?"),
            "lrm_fallback_used": gs.get("lrm_fallback_used"),
            "remat_ops_used_best": gs.get("remat_ops_used_best"),
            "beam_largediv_d10_hits": eng.get("beam_largediv_d10_hits", 0),
            "stream_largediv_d10_hits": eng.get("stream_largediv_d10_hits", 0),
            "batch_largediv_d10_hits": eng.get("batch_largediv_d10_hits", 0),
            "arm1_elapsed_sec": gs.get("arm1_elapsed_sec"),
            "arm2a_elapsed_sec": gs.get("arm2a_elapsed_sec"),
        })

    # Per-slice breakdown
    slice_stats = {}
    print("\n=== PER-SLICE SUMMARY (vs 138,579 HEAD) ===")
    for sl in ["mixed_46_54b", "mixed_36_45b"]:
        sr = [x for x in rows_out if x["slice"] == sl]
        solved = [x for x in sr if x["arm2_ops"] > 0]
        sh = sum(x["head_ops"] for x in solved)
        sa1 = sum(x["arm1_ops"] for x in solved if x["arm1_ops"] > 0)
        sa2a = sum(x["arm2a_ops"] for x in solved if x["arm2a_ops"] > 0)
        sa2 = sum(x["arm2_ops"] for x in solved)
        w1 = sum(1 for x in solved if x["delta_arm1_vs_head"] < 0)
        w2a = sum(1 for x in solved if x["delta_arm2a_vs_head"] < 0)
        w2_ops = sum(1 for x in solved if x["strict_win_kind"] == "ops")
        w2_pk = sum(1 for x in solved if x["strict_win_kind"] == "peak_only")
        t2 = sum(1 for x in solved if x["delta_arm2_vs_head"] == 0 and x["strict_win_kind"] == "none")
        saved = sum(x["ops_saved"] for x in solved)
        mean_j2 = sum(x["jaccard_arm2_vs_head"] for x in solved) / max(1, len(solved))
        slice_stats[sl] = {
            "count": len(sr),
            "solved": len(solved),
            "head_ops": sh,
            "arm1_ops": sa1,
            "arm2a_ops": sa2a,
            "arm2_ops": sa2,
            "net_delta_arm2_vs_head": sa2 - sh,
            "wins_arm1": w1,
            "wins_arm2a": w2a,
            "wins_arm2_ops": w2_ops,
            "wins_arm2_peak_only": w2_pk,
            "wins_arm2_strict_total": w2_ops + w2_pk,
            "ties_exact": t2,
            "strict_ops_saved": saved,
            "mean_jaccard_arm2": round(mean_j2, 4),
        }
        print(
            f"{sl:<14} n={len(solved)}/{len(sr)} Head={sh:>5} Arm1={sa1:>5}(w={w1}) Arm2a={sa2a:>5}(w={w2a}) "
            f"Arm2={sa2:>5}(ops_w={w2_ops}, pk_w={w2_pk}, net={sa2-sh:+d}, saved=-{saved}) Jac2={mean_j2:.3f}"
        )

    print(
        f"\nTOTALS ({len(rows_out)}p): Head={tot_head} | Arm1={tot_a1} (w={wins_a1}) | Arm2a={tot_a2a} (w={wins_a2a}) "
        f"| Arm2={tot_a2} (ops_wins={wins_a2_ops}, pk_only_wins={wins_a2_peak_only}, exact_ties={ties_a2}, "
        f"losses={losses_a2}, net={tot_a2 - tot_head:+d}, strict_saved=-{ops_saved_total})"
    )
    print(f"pk48: Head={head_pk48_cnt} -> Arm2_all={arm2_pk48_cnt} | Post-merge={best_post_merge_pk48_cnt}")

    top20 = sorted([x for x in rows_out if x["ops_saved"] > 0], key=lambda x: (-x["ops_saved"], x["id"]))[:20]
    print("\n=== TOP 20 WINS ===")
    for x in top20:
        print(
            f"  {x['id']} ({x['slice']}, {x['max_bits']}b, r={x['vl_maxT']:.2f}): "
            f"Head={x['head_ops']}(p{x['head_peak']}) -> Arm2={x['arm2_ops']}(p{x['arm2_peak']}) "
            f"delta={x['delta_arm2_vs_head']:+d} [{x['best_src']}, {x['winning_pass_kind']}]"
        )

    win_csv = RUN_DIR / "winners_v4_mix3654.csv"
    with win_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "program"])
        for pid in ordered_ids:
            if pid in winners:
                w.writerow([pid, winners[pid]])
    print(
        f"\n[WINNERS] Wrote {len(winners)} strict improvements "
        f"({wins_a2_ops} ops wins saving -{ops_saved_total} ops + {wins_a2_peak_only} peak-only wins) to {win_csv}"
    )

    if winners:
        ok_w, pw = run_verifier_cli(win_csv)
        ver_results["winners"] = pw
        if not ok_w:
            all_ok = False

    analysis = {
        "cohort_size": len(ordered_ids),
        "solved_count": sum(1 for x in rows_out if x["arm2_ops"] > 0),
        "tot_head": tot_head,
        "tot_arm1": tot_a1,
        "tot_arm2a": tot_a2a,
        "tot_arm2": tot_a2,
        "net_delta_arm2_vs_head": tot_a2 - tot_head,
        "wins_arm1": wins_a1,
        "wins_arm2a": wins_a2a,
        "wins_arm2_ops": wins_a2_ops,
        "wins_arm2_peak_only": wins_a2_peak_only,
        "wins_arm2_strict_total": len(winners),
        "ties_exact": ties_a2,
        "losses": losses_a2,
        "strict_ops_saved": ops_saved_total,
        "pk48_head": head_pk48_cnt,
        "pk48_arm2_all": arm2_pk48_cnt,
        "pk48_post_merge": best_post_merge_pk48_cnt,
        "slices": slice_stats,
        "top20": top20,
        "rows": rows_out,
        "verifier_summaries": ver_results,
    }
    (RUN_DIR / "local_analysis.json").write_text(json.dumps(analysis, indent=2) + "\n", encoding="utf-8")
    return 0 if all_ok else 1
