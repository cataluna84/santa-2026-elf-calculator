#!/usr/bin/env python3
"""Offline wave32 regbeam v5 ind4654 recipe. See the RegBeam preparation report for prerequisites."""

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
DATASET_TITLE = "Santa 2026 Wave32 RegBeam v5 Ind4654"
BATCH_ID = "wave32_regbeam_v5_ind4654"

SETTLED_9_IDS: Set[str] = {
    "scored_0001", "scored_0865", "scored_1000", "scored_0905",
    "scored_0970", "scored_0036", "scored_0104", "scored_0748", "scored_0445",
}
DEFAULT_SEED = 310001
ALT_SEED_MAP: Dict[str, int] = {"scored_0941": 420137}

RUN_DIR = WORKSPACE_ROOT / "runs" / BATCH_ID
HEAD_CSV = WORKSPACE_ROOT / "submissions" / "cleanroom_wave8_current.csv"
PUZZLES_CSV = WORKSPACE_ROOT / "data" / "puzzles.csv"
METADATA_JSON = WORKSPACE_ROOT / "benchmarks" / "scored_metadata.json"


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


def compute_target_cohort() -> Tuple[List[str], List[Dict], List[Dict]]:
    """Select all 65 remaining 46-54b independent puzzles (74 total minus 9 settled;
    includes scored_0941 with alternate seed 420137), sorted descending by current
    Head ops and round-robin balanced 33 GPU0 + 32 GPU1 in <=8-puzzle chunks.
    """
    meta = json.loads(METADATA_JSON.read_text(encoding="utf-8"))
    meta_by_id = meta["puzzles"]
    head_map = load_csv_map(HEAD_CSV)

    all_ind_46_54: List[Tuple[str, int, int]] = []
    with PUZZLES_CSV.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            pid = row["id"]
            if pid not in meta_by_id:
                continue
            if meta_by_id[pid].get("predicted_family") != "independent":
                continue
            targets = json.loads(row["targets"])
            max_bits = max(t.bit_length() for t in targets)
            if 46 <= max_bits <= 54:
                head_ops = len(json.loads(head_map[pid]))
                all_ind_46_54.append((pid, max_bits, head_ops))

    assert len(all_ind_46_54) == 74, f"Expected 74 46-54b ind puzzles, got {len(all_ind_46_54)}"
    remaining = [x for x in all_ind_46_54 if x[0] not in SETTLED_9_IDS]
    assert len(remaining) == 65, f"Expected 65 remaining puzzles, got {len(remaining)}"
    remaining.sort(key=lambda x: (-x[2], x[0]))

    ordered_ids = [x[0] for x in remaining]
    assert "scored_0941" in ordered_ids, "scored_0941 must be included!"

    # Round-robin balance: 33 GPU0 + 32 GPU1
    gpu0_ids = [pid for i, pid in enumerate(ordered_ids) if i % 2 == 0]
    gpu1_ids = [pid for i, pid in enumerate(ordered_ids) if i % 2 == 1]
    assert len(gpu0_ids) == 33 and len(gpu1_ids) == 32

    def make_chunks(gpu_idx: int, pids: List[str], chunk_size: int = 8) -> List[Dict]:
        """Group puzzles into <=chunk_size chunks with uniform seed per chunk."""
        chunks: List[Dict] = []
        # Separate alt-seed puzzles into dedicated chunk(s) first so every invocation has one clean --seed
        alt_by_seed: Dict[int, List[str]] = {}
        std_pids: List[str] = []
        for pid in pids:
            s = ALT_SEED_MAP.get(pid, DEFAULT_SEED)
            if s != DEFAULT_SEED:
                alt_by_seed.setdefault(s, []).append(pid)
            else:
                std_pids.append(pid)
        c_idx = 0
        for s, spids in sorted(alt_by_seed.items()):
            for i in range(0, len(spids), chunk_size):
                sub = spids[i : i + chunk_size]
                chunks.append({"tag": f"c{c_idx}_s{s}", "seed": s, "ids": sub})
                c_idx += 1
        for i in range(0, len(std_pids), chunk_size):
            sub = std_pids[i : i + chunk_size]
            chunks.append({"tag": f"c{c_idx}", "seed": DEFAULT_SEED, "ids": sub})
            c_idx += 1
        return chunks

    gpu0_chunks = make_chunks(0, gpu0_ids, chunk_size=8)
    gpu1_chunks = make_chunks(1, gpu1_ids, chunk_size=8)
    return ordered_ids, gpu0_chunks, gpu1_chunks


def build_puzzle_plan() -> Dict:
    """Pure cold plan: contains ONLY puzzle IDs, chunk routing, and RNG seeds (ZERO Head data)."""
    ordered_ids, gpu0_chunks, gpu1_chunks = compute_target_cohort()
    return {
        "batch_id": BATCH_ID,
        "ordered_ids": ordered_ids,
        "gpu0_chunks": gpu0_chunks,
        "gpu1_chunks": gpu1_chunks,
    }


IND4654_RUNNER_SRC = r'''#!/usr/bin/env python3
"""Remote Kaggle 2x Tesla T4 GPU runner for Wave 32 Track C:
RegBeam-v5 production harvest across ALL 65 remaining 46-54b independent puzzles
(64 untested + scored_0941 with alternate seed 420137), 100% pure cold.

Balanced 33 GPU0 + 32 GPU1 in <=8-puzzle checkpointed chunks:
  - Step 0: Clean build (cuda/regbeam_v5_gpu + cpp/triwalk_v9).
  - Step 1 (Arm 1 Raw Cold + Arm 2a GPU Warm, 2xT4 parallel):
      Arm 1: 120s/puzzle (--cold-sec 120 --warm-sec 0 --warm-rounds 0
             --soft-peak-cap 64 --max-remat-ops 20 --bloom-mb 6144 --beam-width 32768 --beam-states 6)
      Arm 2a: 45s/puzzle (--warm-only --warm-sec 45 --warm-rounds 4
             --soft-peak-cap 64 --max-remat-ops 20 --bloom-mb 6144 --beam-width 32768 --beam-states 6)
      Checkpoints written to /kaggle/working after EVERY <=8-puzzle chunk per GPU!
  - Step 2 (Arm 2b Post-Cold triwalk_v9):
      60s/puzzle via 2 concurrent 2-thread workers (--threads 2 --islands 2 --no-cold-island --soft-reg-cap 52)
      in <=8-puzzle checkpointed chunks!
  - Step 3: Monotone merges (lowest ops, tie-break lowest peak regs) + ind4654_summary.json.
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

COLD_SEC = 120
WARM_SEC = 45
WARM_ROUNDS = 4
BEAM_STATES = 6
BRANCH_PER_STATE = 3
REG_CAP = 45
SOFT_PEAK_CAP = 64
MAX_REMAT_OPS = 20
PROBE_TARGETS = 7
BLOOM_MB = 6144
BEAM_WIDTH = 32768
EXPAND_WIDTH = 16384
RANGE_RADIUS = 128
ALPHA_SHARED = 0.45
TW9_SEC = 60

# Hard wall guards strictly under 2.40h (8640s) GPU hard cap
GPU_PHASE_GUARD_SEC = 6200       # 1.72h max for build + Step 1 GPU phase
TOTAL_TARGET_GUARD_SEC = 8200    # 2.28h max total runtime (leaves 440s margin under 2.40h cap)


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


def load_stats(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    try:
        return json.loads(path.read_text(encoding="utf-8")).get("puzzles", [])
    except Exception as exc:
        print(f"[WARN] Failed reading {path}: {exc}", flush=True)
        return []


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
    gpu_chunks_plan: dict[int, list[dict]] = {
        0: plan["gpu0_chunks"],
        1: plan["gpu1_chunks"],
    }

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
    print(
        f"=== BUILD regbeam_v5_gpu rc={build_gpu['returncode']} dt={build_gpu['elapsed_sec']}s warnings={len(warn_lines)} ===",
        flush=True,
    )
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
    # Step 1 (PURE COLD): 2xT4 Parallel GPU Phase (Arm 1 Cold + Arm 2a GPU Warm)
    # =========================================================================
    bin_path = str(src_dir / "regbeam_v5_gpu")
    gpu_env = dict(env)
    gpu_env["OMP_NUM_THREADS"] = "2"

    lock = threading.Lock()
    arm1_map: dict[str, str] = {}
    arm2a_map: dict[str, str] = {}
    stats_arm1_list: list[dict] = []
    stats_arm2a_list: list[dict] = []
    chunk_timings: list[dict] = []
    t_gpu_start = time.perf_counter()

    def gpu_worker(gpu_idx: int) -> None:
        full_log = out_dir / f"regbeam_gpu{gpu_idx}.log"
        with full_log.open("w", encoding="utf-8") as flog:
            for ch in gpu_chunks_plan[gpu_idx]:
                tag = ch["tag"]
                c_ids = ch["ids"]
                c_seed = int(ch["seed"])
                elapsed_now = time.perf_counter() - t_all
                if elapsed_now > GPU_PHASE_GUARD_SEC:
                    msg = f"[GUARD GPU{gpu_idx}] Elapsed {elapsed_now:.1f}s > {GPU_PHASE_GUARD_SEC}s before {tag}; stopping."
                    print(msg, flush=True)
                    flog.write(msg + "\n")
                    flog.flush()
                    break

                p_a1 = ckpt_dir / f"g{gpu_idx}_{tag}_arm1.csv"
                p_a1_out = ckpt_dir / f"g{gpu_idx}_{tag}_arm1_out.csv"
                p_st1 = ckpt_dir / f"g{gpu_idx}_{tag}_stats_arm1.json"
                p_lg1 = ckpt_dir / f"g{gpu_idx}_{tag}_log_arm1.log"

                p_a2a = ckpt_dir / f"g{gpu_idx}_{tag}_arm2a.csv"
                p_st2a = ckpt_dir / f"g{gpu_idx}_{tag}_stats_arm2a.json"
                p_lg2a = ckpt_dir / f"g{gpu_idx}_{tag}_log_arm2a.log"

                print(
                    f"=== [GPU{gpu_idx} {tag}] Arm 1 Cold n={len(c_ids)} seed={c_seed} ids={c_ids} @ t={elapsed_now:.1f}s ===",
                    flush=True,
                )
                t_c0 = time.perf_counter()

                cmd_a1 = [
                    bin_path,
                    "--puzzles", str(puzzles_csv),
                    "--ids", ",".join(c_ids),
                    "--cold-sec", str(COLD_SEC),
                    "--warm-sec", "0",
                    "--warm-rounds", "0",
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
                    "--seed", str(c_seed),
                    "--arm1-csv", str(p_a1),
                    "--out-csv", str(p_a1_out),
                    "--stats-json", str(p_st1),
                ]
                with p_lg1.open("w", encoding="utf-8") as fl:
                    cp_1 = subprocess.run(cmd_a1, cwd=str(src_dir), env=gpu_env, stdout=fl, stderr=subprocess.STDOUT, check=False)
                dt_a1 = round(time.perf_counter() - t_c0, 2)

                map_a1 = load_csv_map(p_a1) or load_csv_map(p_a1_out)
                st_a1 = load_stats(p_st1)

                # Save Arm 1 incremental checkpoint immediately before Arm 2a
                warm_ids = [pid for pid in c_ids if pid in map_a1]
                p_init_warm = ckpt_dir / f"g{gpu_idx}_{tag}_warm_init.csv"
                write_csv(p_init_warm, warm_ids, map_a1)

                print(
                    f"=== [GPU{gpu_idx} {tag}] Arm 2a GPU Warm n={len(warm_ids)} seed={c_seed} @ t={time.perf_counter() - t_all:.1f}s ===",
                    flush=True,
                )
                t_w0 = time.perf_counter()
                cp_2a_rc = 0
                map_a2a: dict[str, str] = {}
                st_a2a: list[dict] = []
                if warm_ids:
                    cmd_a2a = [
                        bin_path,
                        "--puzzles", str(puzzles_csv),
                        "--ids", ",".join(warm_ids),
                        "--warm-only",
                        "--init-csv", str(p_init_warm),
                        "--warm-sec", str(WARM_SEC),
                        "--warm-rounds", str(WARM_ROUNDS),
                        "--beam-states", str(BEAM_STATES),
                        "--soft-peak-cap", str(SOFT_PEAK_CAP),
                        "--max-remat-ops", str(MAX_REMAT_OPS),
                        "--bloom-mb", str(BLOOM_MB),
                        "--beam-width", str(BEAM_WIDTH),
                        "--expand-width", str(EXPAND_WIDTH),
                        "--range-radius", str(RANGE_RADIUS),
                        "--gpu", str(gpu_idx),
                        "--seed", str(c_seed),
                        "--out-csv", str(p_a2a),
                        "--stats-json", str(p_st2a),
                    ]
                    with p_lg2a.open("w", encoding="utf-8") as fl:
                        cp_2a = subprocess.run(cmd_a2a, cwd=str(src_dir), env=gpu_env, stdout=fl, stderr=subprocess.STDOUT, check=False)
                    cp_2a_rc = cp_2a.returncode
                    map_a2a = load_csv_map(p_a2a)
                    st_a2a = load_stats(p_st2a)
                dt_a2a = round(time.perf_counter() - t_w0, 2)

                for tag_l, lp, rc_l in [("Arm1", p_lg1, cp_1.returncode), ("Arm2a", p_lg2a, cp_2a_rc)]:
                    txt = lp.read_text(encoding="utf-8", errors="replace") if lp.is_file() else ""
                    flog.write(f"=== {tag} {tag_l} rc={rc_l} ===\n{txt}\n")
                    for ln in txt.splitlines():
                        if ln.startswith("[GPU ") or ln.startswith("[DONE ") or "[ERROR]" in ln:
                            print(f"  [G{gpu_idx} {tag} {tag_l}] {ln}", flush=True)
                flog.flush()

                with lock:
                    stats_arm1_list.extend(st_a1)
                    stats_arm2a_list.extend(st_a2a)
                    for pid in c_ids:
                        cand = map_a1.get(pid)
                        if cand is not None:
                            arm1_map[pid] = cand
                        if pid in map_a2a:
                            if cand is None or prog_key(pid, map_a2a[pid]) <= prog_key(pid, cand):
                                cand = map_a2a[pid]
                        if cand is not None:
                            arm2a_map[pid] = cand

                    write_csv(out_dir / "arm1_cold.csv", ordered_ids, arm1_map)
                    write_csv(out_dir / "arm2a_cold_gpuwarm.csv", ordered_ids, arm2a_map)
                    write_csv(ckpt_dir / f"ckpt_g{gpu_idx}_{tag}_arm1.csv", c_ids, map_a1)
                    write_csv(ckpt_dir / f"ckpt_g{gpu_idx}_{tag}_arm2a.csv", c_ids, {p: arm2a_map[p] for p in c_ids if p in arm2a_map})
                    cinfo = {
                        "gpu": gpu_idx,
                        "tag": tag,
                        "seed": c_seed,
                        "n_puzzles": len(c_ids),
                        "rc_arm1": cp_1.returncode,
                        "rc_arm2a": cp_2a_rc,
                        "wall_arm1_sec": dt_a1,
                        "wall_arm2a_sec": dt_a2a,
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
                        f"[CKPT GPU{gpu_idx} {tag}] rc=({cp_1.returncode},{cp_2a_rc}) "
                        f"dt=({dt_a1}s+{dt_a2a}s) | solved={cinfo['solved_total']}/{len(ordered_ids)} "
                        f"arm1={cinfo['arm1_sum_ops']} arm2a={cinfo['arm2a_sum_ops']} "
                        f"elapsed={cinfo['elapsed_total_sec']}s",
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

    # Flush Step 1 stats immediately so nothing can be lost even if Step 2 hits guard
    (out_dir / "step1_stats.json").write_text(
        json.dumps({"stats_arm1": stats_arm1_list, "stats_arm2a": stats_arm2a_list, "gpu_chunks": chunk_timings}, indent=2) + "\n",
        encoding="utf-8",
    )

    if not solved_ordered:
        print("[FATAL] Zero puzzles solved in Step 1!", flush=True)
        return 1

    # =========================================================================
    # Step 2 (PURE COLD): Arm 2b — Post-Cold triwalk_v9 (--no-cold-island --soft-reg-cap 52)
    #   60s/puzzle via 2 concurrent 2-thread workers (~33 min wall!)
    # =========================================================================
    tw9_bin = str(tw9_dir / "triwalk_v9")
    tw9_work = work_root / "tw9_arm2b_out"
    tw9_work.mkdir(parents=True, exist_ok=True)
    tw9_env = dict(env)
    tw9_env["OMP_NUM_THREADS"] = "2"

    elapsed_before_tw9 = time.perf_counter() - t_all
    avail_for_tw9 = max(0.0, TOTAL_TARGET_GUARD_SEC - elapsed_before_tw9 - 90.0)
    w0_slices = [(ch["tag"], [pid for pid in ch["ids"] if pid in arm2a_map]) for ch in gpu_chunks_plan[0]]
    w1_slices = [(ch["tag"], [pid for pid in ch["ids"] if pid in arm2a_map]) for ch in gpu_chunks_plan[1]]
    max_per_worker = max(sum(len(ids) for _, ids in w0_slices), sum(len(ids) for _, ids in w1_slices), 1)
    tw9_sec_used = min(TW9_SEC, max(30, int(avail_for_tw9 // max_per_worker))) if avail_for_tw9 < TW9_SEC * max_per_worker else TW9_SEC
    print(
        f"=== Step 2 TW9 setup: solved={len(solved_ordered)} elapsed={elapsed_before_tw9:.1f}s "
        f"avail={avail_for_tw9:.1f}s -> tw9_sec={tw9_sec_used}s ===",
        flush=True,
    )

    arm2b_raw_map: dict[str, str] = {}
    tw9_chunk_stats: list[dict] = []
    tw9_errors: list[int] = []
    t_tw9_start = time.perf_counter()

    def tw9_worker(w_idx: int, slices_list: list[tuple[str, list[str]]]) -> None:
        w_log = out_dir / f"arm2b_tw9_w{w_idx}.log"
        with w_log.open("w", encoding="utf-8") as ftw:
            for ji, (tag, tids) in enumerate(slices_list):
                if not tids:
                    continue
                elapsed_now = time.perf_counter() - t_all
                if elapsed_now > TOTAL_TARGET_GUARD_SEC - 60:
                    msg = f"[GUARD TW9 W{w_idx}] Elapsed {elapsed_now:.1f}s near guard {TOTAL_TARGET_GUARD_SEC}s before {tag}; stopping."
                    print(msg, flush=True)
                    ftw.write(msg + "\n")
                    break

                c_out_csv = ckpt_dir / f"arm2b_tw9_w{w_idx}_{tag}.csv"
                c_work = tw9_work / f"w{w_idx}_{tag}"
                c_work.mkdir(parents=True, exist_ok=True)
                seed_tw = 710001 + w_idx * 10000 + ji * 1000
                cmd_tw9 = [
                    tw9_bin,
                    "--puzzles", str(puzzles_csv),
                    "--init", str(out_dir / "arm2a_cold_gpuwarm.csv"),
                    "--ids", ",".join(tids),
                    "--seconds-per-puzzle", str(tw9_sec_used),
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
                print(f"=== [TW9 W{w_idx} {tag}] n={len(tids)} sec={tw9_sec_used}s @ t={elapsed_now:.1f}s ===", flush=True)
                tr = run_cap(cmd_tw9, work_root, tw9_env, timeout=tw9_sec_used * len(tids) + 300)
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
                        "sec_per_puzzle": tw9_sec_used,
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

    tw_th0 = threading.Thread(target=tw9_worker, args=(0, w0_slices), daemon=False)
    tw_th1 = threading.Thread(target=tw9_worker, args=(1, w1_slices), daemon=False)
    tw_th0.start()
    tw_th1.start()
    tw_th0.join()
    tw_th1.join()
    wall_tw9 = round(time.perf_counter() - t_tw9_start, 2)

    # =========================================================================
    # Step 3: Final Monotone Merge + Summary JSON
    # =========================================================================
    arm2_best: dict[str, str] = {}
    per_puzzle_lens: dict[str, dict] = {}
    for pid in ordered_ids:
        k1 = prog_key(pid, arm1_map[pid]) if pid in arm1_map else None
        k2a = prog_key(pid, arm2a_map[pid]) if pid in arm2a_map else None
        k2b = prog_key(pid, arm2b_raw_map[pid]) if pid in arm2b_raw_map else None

        best_p = None
        best_k = None
        src = "none"
        for label, m, k in [("arm1", arm1_map, k1), ("arm2a", arm2a_map, k2a), ("arm2b", arm2b_raw_map, k2b)]:
            if k is not None and k[0] < 999999:
                if best_k is None or k < best_k:
                    best_k = k
                    best_p = m[pid]
                    src = label
        if best_p is not None:
            arm2_best[pid] = best_p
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

    gpu_rc_nonzero = sum(
        1 for c in chunk_timings
        if c.get("rc_arm1", 0) != 0 or c.get("rc_arm2a", 0) != 0
    )
    summary = {
        "batch_id": "wave32_regbeam_v5_ind4654",
        "solved_count": len(solved_ordered),
        "expected_count": len(ordered_ids),
        "tw9_done_count": len(arm2b_raw_map),
        "config": {
            "cold_sec": COLD_SEC,
            "warm_sec": WARM_SEC,
            "warm_rounds": WARM_ROUNDS,
            "default_seed": 310001,
            "alt_seeds": {"scored_0941": 420137},
            "soft_peak_cap": SOFT_PEAK_CAP,
            "max_remat_ops": MAX_REMAT_OPS,
            "bloom_mb": BLOOM_MB,
            "beam_width": BEAM_WIDTH,
            "beam_states": BEAM_STATES,
            "tw9_sec_used": tw9_sec_used,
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
        "stats_arm1": stats_arm1_list,
        "stats_arm2a": stats_arm2a_list,
    }
    (out_dir / "ind4654_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(
        f"=== WAVE 32 IND4654 COMPLETE: solved={len(solved_ordered)}/{len(ordered_ids)} "
        f"tw9={len(arm2b_raw_map)}/{len(solved_ordered)} wall={summary['timings']['wall_total_sec']}s ===",
        flush=True,
    )
    return 0 if (gpu_rc_nonzero == 0 and not tw9_errors and len(solved_ordered) == len(ordered_ids)) else 1


if __name__ == "__main__":
    sys.exit(main())
'''


def stage_dataset(username: str) -> dict:
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    runner_path = RUN_DIR / "ind4654_runner.py"
    runner_path.write_text(IND4654_RUNNER_SRC, encoding="utf-8")

    # Pure cold isolation: upload ONLY puzzle IDs, chunk routing & RNG seeds (ZERO Head ops/solutions!)
    plan_path = RUN_DIR / "puzzle_plan.json"
    plan_path.write_text(json.dumps(build_puzzle_plan(), indent=2) + "\n", encoding="utf-8")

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
            (runner_path, "runners/ind4654_runner.py"),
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

    ordered_ids, _, _ = compute_target_cohort()
    ordered_set = set(ordered_ids)
    pz_objs = load_puzzles(PUZZLES_CSV)
    starts_by_id: Dict[str, List[int]] = {}
    targets_by_id: Dict[str, Set[int]] = {}
    with PUZZLES_CSV.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row["id"] in ordered_set:
                starts_by_id[row["id"]] = json.loads(row["starting_values"])
                targets_by_id[row["id"]] = set(json.loads(row["targets"]))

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
                f"[VERIFIED] {fname}: valid={parsed.get('valid_count', parsed.get('valid_puzzles'))}/"
                f"{parsed.get('evaluated_count', parsed.get('total_puzzles'))} "
                f"total_score={parsed.get('total_score', parsed.get('total_ops'))} "
                f"errors={parsed.get('error_count', 0)}"
            )

    summary_path = RUN_DIR / "ind4654_summary.json"
    summary_data = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.is_file() else {}
    step1_path = RUN_DIR / "step1_stats.json"
    step1_data = json.loads(step1_path.read_text(encoding="utf-8")) if step1_path.is_file() else {}
    per_pz_sum = summary_data.get("per_puzzle_lens", {})
    st_a1_by = {x["id"]: x for x in (summary_data.get("stats_arm1") or step1_data.get("stats_arm1") or [])}
    st_a2a_by = {x["id"]: x for x in (summary_data.get("stats_arm2a") or step1_data.get("stats_arm2a") or [])}

    agg = {
        "count": 0, "solved": 0, "head_ops": 0, "arm1_ops": 0, "arm2a_ops": 0, "arm2_ops": 0,
        "strict_ops_wins": 0, "eq_ops_pk_wins": 0, "strict_total_wins": 0, "ops_saved": 0,
        "head_pk48": 0, "arm2_pk48": 0, "post_pk48": 0, "pk48_cleared": 0, "pk48_introduced": 0,
        "monolithic_count": 0, "lrm_fallback_count": 0, "remat_used_count": 0,
        "qr_d1_hits": 0, "qr_d2_hits": 0, "qr_verified": 0, "qr_selected_wins": 0,
        "qr_cold_wins": 0, "qr_warm_wins": 0, "qr_d1_ms": 0.0, "qr_d2_ms": 0.0,
        "warm_strict_found": 0, "warm_strict_rejected": 0,
        "arm1_beats_head": 0, "arm2a_beats_head": 0, "tw9_improved_over_arm2a": 0,
    }

    rows_out = []
    winners: Dict[str, str] = {}
    winner_details = []

    print("\n=== WAVE 32 TRACK C REGBEAM-V5 65-PUZZLE 46-54b INDEPENDENT HARVEST (vs 137,096 HEAD) ===")
    print(f"{'ID':<12} {'Bits':>4} {'r':>5} {'Head':>8} {'Arm1':>8} {'Arm2a':>8} {'Arm2':>8} {'dOps':>5} {'dPk':>4} {'Mode':<22} {'QRw':>3} {'Jac':>5}")
    for pid in ordered_ids:
        pz = pz_objs[pid]
        max_t = max(pz.targets)
        bits = max_t.bit_length()
        ratio = pz.value_limit / max_t
        vr_h = verify_program(pz, head_map[pid])
        assert vr_h.valid
        agg["count"] += 1
        if vr_h.peak_live_regs >= 48:
            agg["head_pk48"] += 1

        if pid not in arm2_map and pid not in arm2a_map and pid not in arm1_map:
            print(f"{pid:<12} {bits:>3}b {ratio:>5.2f} {vr_h.length:>3}(p{vr_h.peak_live_regs:<2}) MISSING")
            all_ok = False
            continue

        vr_1 = verify_program(pz, arm1_map[pid]) if pid in arm1_map else None
        vr_2a = verify_program(pz, arm2a_map[pid]) if pid in arm2a_map else None
        vr_2 = verify_program(pz, arm2_map[pid]) if pid in arm2_map else None
        assert (vr_1 is None or vr_1.valid) and (vr_2a is None or vr_2a.valid) and (vr_2 is None or vr_2.valid)

        cands = []
        if pid in arm1_map and vr_1:
            cands.append(("arm1", arm1_map[pid], vr_1))
        if pid in arm2a_map and vr_2a:
            cands.append(("arm2a", arm2a_map[pid], vr_2a))
        if pid in arm2_map and vr_2:
            cands.append(("arm2", arm2_map[pid], vr_2))
        cands.sort(key=lambda x: (x[2].length, x[2].peak_live_regs))
        best_lbl, cand_prog, cand_vr = cands[0]

        agg["solved"] += 1
        agg["head_ops"] += vr_h.length
        agg["arm1_ops"] += vr_1.length if vr_1 else cand_vr.length
        agg["arm2a_ops"] += vr_2a.length if vr_2a else cand_vr.length
        agg["arm2_ops"] += cand_vr.length
        if vr_1 and vr_1.length < vr_h.length:
            agg["arm1_beats_head"] += 1
        if vr_2a and vr_2a.length < vr_h.length:
            agg["arm2a_beats_head"] += 1
        if vr_2a and cand_vr.length < vr_2a.length:
            agg["tw9_improved_over_arm2a"] += 1
        if cand_vr.peak_live_regs >= 48:
            agg["arm2_pk48"] += 1

        is_ops_win = cand_vr.length < vr_h.length
        is_pk_win = (cand_vr.length == vr_h.length) and (cand_vr.peak_live_regs < vr_h.peak_live_regs)
        is_strict_win = is_ops_win or is_pk_win

        post_pk = cand_vr.peak_live_regs if is_strict_win else vr_h.peak_live_regs
        if post_pk >= 48:
            agg["post_pk48"] += 1
        if is_strict_win:
            agg["strict_total_wins"] += 1
            winners[pid] = cand_prog
            if is_ops_win:
                agg["strict_ops_wins"] += 1
                agg["ops_saved"] += (vr_h.length - cand_vr.length)
            else:
                agg["eq_ops_pk_wins"] += 1
            if vr_h.peak_live_regs >= 48 and cand_vr.peak_live_regs < 48:
                agg["pk48_cleared"] += 1
            if vr_h.peak_live_regs < 48 and cand_vr.peak_live_regs >= 48:
                agg["pk48_introduced"] += 1

        s1 = st_a1_by.get(pid, {})
        s2a = st_a2a_by.get(pid, {})
        mode = s1.get("winning_pass_kind", "")
        if mode.startswith("fullk"):
            agg["monolithic_count"] += 1
        if s1.get("lrm_fallback_used"):
            agg["lrm_fallback_count"] += 1
        if int(s1.get("remat_ops_used_best") or 0) > 0:
            agg["remat_used_count"] += 1

        e1 = s1.get("engine", {})
        e2 = s2a.get("engine", {})
        qr_d1_hits = int(e1.get("qr_d1_hits", 0)) + int(e2.get("qr_d1_hits", 0))
        qr_d2_hits = int(e1.get("qr_d2_hits", 0)) + int(e2.get("qr_d2_hits", 0))
        qr_ver = int(e1.get("qr_verified_chains", 0)) + int(e2.get("qr_verified_chains", 0))
        qr_d1_ms = float(e1.get("qr_d1_ms", 0.0)) + float(e2.get("qr_d1_ms", 0.0))
        qr_d2_ms = float(e1.get("qr_d2_ms", 0.0)) + float(e2.get("qr_d2_ms", 0.0))
        cold_qr_w = int(s1.get("cold_qr_selected_wins", 0))
        warm_qr_w = int(s2a.get("warm_qr_selected_wins", 0))
        qr_w = cold_qr_w + warm_qr_w
        w_found = int(s2a.get("warm_strict_found", 0))
        w_rej = int(s2a.get("warm_strict_rejected", 0))

        agg["qr_d1_hits"] += qr_d1_hits
        agg["qr_d2_hits"] += qr_d2_hits
        agg["qr_verified"] += qr_ver
        agg["qr_cold_wins"] += cold_qr_w
        agg["qr_warm_wins"] += warm_qr_w
        agg["qr_selected_wins"] += qr_w
        agg["qr_d1_ms"] = round(agg["qr_d1_ms"] + qr_d1_ms, 2)
        agg["qr_d2_ms"] = round(agg["qr_d2_ms"] + qr_d2_ms, 2)
        agg["warm_strict_found"] += w_found
        agg["warm_strict_rejected"] += w_rej

        non_t = set(starts_by_id[pid]) | targets_by_id[pid]
        vs_h = replay_value_set(starts_by_id[pid], head_map[pid]) - non_t
        vs_2 = replay_value_set(starts_by_id[pid], cand_prog) - non_t
        jac = round(jaccard_dist(vs_h, vs_2), 4)

        d_ops = cand_vr.length - vr_h.length
        d_pk = cand_vr.peak_live_regs - vr_h.peak_live_regs
        best_src = per_pz_sum.get(pid, {}).get("best_src", best_lbl)

        l1_s = f"{vr_1.length:>3}(p{vr_1.peak_live_regs:<2})" if vr_1 else "   -   "
        l2a_s = f"{vr_2a.length:>3}(p{vr_2a.peak_live_regs:<2})" if vr_2a else "   -   "
        print(
            f"{pid:<12} {bits:>3}b {ratio:>5.2f} "
            f"{vr_h.length:>3}(p{vr_h.peak_live_regs:<2}) "
            f"{l1_s} {l2a_s} "
            f"{cand_vr.length:>3}(p{cand_vr.peak_live_regs:<2}) "
            f"{d_ops:>+5} {d_pk:>+4} {mode:<22} {qr_w:>3} {jac:>5.2f}"
        )

        row_rec = {
            "id": pid,
            "seed": ALT_SEED_MAP.get(pid, DEFAULT_SEED),
            "max_bits": bits,
            "vl_maxT": round(ratio, 3),
            "head_ops": vr_h.length,
            "head_pk": vr_h.peak_live_regs,
            "arm1_ops": vr_1.length if vr_1 else None,
            "arm1_pk": vr_1.peak_live_regs if vr_1 else None,
            "arm2a_ops": vr_2a.length if vr_2a else None,
            "arm2a_pk": vr_2a.peak_live_regs if vr_2a else None,
            "arm2_ops": cand_vr.length,
            "arm2_pk": cand_vr.peak_live_regs,
            "delta_ops": d_ops,
            "delta_pk": d_pk,
            "strict_win": is_strict_win,
            "win_type": "ops" if is_ops_win else ("eq_ops_pk" if is_pk_win else "none"),
            "best_src": best_src,
            "winning_pass_kind": mode,
            "fullk_best_ops": s1.get("fullk_best_ops"),
            "epoch2_best_ops": s1.get("epoch2_best_ops"),
            "remat_ops_used_best": s1.get("remat_ops_used_best"),
            "lrm_fallback_used": bool(s1.get("lrm_fallback_used", False)),
            "cold_qr_selected_wins": cold_qr_w,
            "warm_qr_selected_wins": warm_qr_w,
            "qr_selected_wins": qr_w,
            "qr_selected_by_cost": s1.get("qr_selected_by_cost", {}),
            "qr_selected_by_tier": s1.get("qr_selected_by_tier", {}),
            "qr_d1_hits": qr_d1_hits,
            "qr_d2_hits": qr_d2_hits,
            "qr_verified": qr_ver,
            "qr_ms": round(qr_d1_ms + qr_d2_ms, 1),
            "warm_strict_found": w_found,
            "warm_strict_rejected": w_rej,
            "jaccard": jac,
        }
        rows_out.append(row_rec)
        if is_strict_win:
            winner_details.append(row_rec)

    winner_details.sort(key=lambda r: (r["delta_ops"], r["delta_pk"], r["id"]))

    win_csv = RUN_DIR / "winners_v5_ind4654.csv"
    with win_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "program"])
        for pid in ordered_ids:
            if pid in winners:
                w.writerow([pid, winners[pid]])
    print(f"\n[WINNERS] Wrote {len(winners)} strict improvements over Head to {win_csv}")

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
            print(f"[FAIL] winners_v5_ind4654.csv verifier failed!\n{cp_w.stdout}\n{cp_w.stderr}")
            all_ok = False
        else:
            pw = json.loads(cp_w.stdout)
            ver_results["winners"] = pw
            print(
                f"[VERIFIED] winners_v5_ind4654.csv: valid={pw.get('valid_count', pw.get('valid_puzzles'))}/"
                f"{pw.get('evaluated_count', pw.get('total_puzzles'))} "
                f"total_score={pw.get('total_score', pw.get('total_ops'))} "
                f"errors={pw.get('error_count', 0)}"
            )

    net_delta = agg["arm2_ops"] - agg["head_ops"]
    print("\n=== SUMMARY (65 REMAINING 46-54b INDEPENDENT PUZZLES) ===")
    print(
        f"  solved={agg['solved']}/{agg['count']} | head={agg['head_ops']} arm1={agg['arm1_ops']} "
        f"arm2a={agg['arm2a_ops']} arm2={agg['arm2_ops']} (net {net_delta:+d} ops)"
    )
    print(
        f"  strict_wins={agg['strict_total_wins']}/{agg['solved']} "
        f"({agg['strict_ops_wins']} ops wins = -{agg['ops_saved']} ops, {agg['eq_ops_pk_wins']} eq-ops peak wins)"
    )
    print(
        f"  monolithic_fullk={agg['monolithic_count']}/{agg['solved']} "
        f"| lrm_fallback={agg['lrm_fallback_count']} remat_used={agg['remat_used_count']}"
    )
    print(
        f"  pk48: head={agg['head_pk48']} -> post_merge={agg['post_pk48']} "
        f"(cleared={agg['pk48_cleared']}, introduced={agg['pk48_introduced']})"
    )
    print(
        f"  QR-MITM: selected_wins={agg['qr_selected_wins']} (cold={agg['qr_cold_wins']}, warm={agg['qr_warm_wins']}) "
        f"verified={agg['qr_verified']} qr_sec={(agg['qr_d1_ms']+agg['qr_d2_ms'])/1000.0:.1f}s"
    )
    print(
        f"  GPU warm: strict_found={agg['warm_strict_found']} rejected={agg['warm_strict_rejected']} "
        f"| TW9 improved over Arm2a: {agg['tw9_improved_over_arm2a']}/{agg['solved']}"
    )

    analysis = {
        "batch_id": BATCH_ID,
        "head_baseline_total_ops": 137096,
        "total_puzzles": agg["count"],
        "solved_puzzles": agg["solved"],
        "strict_winners_total": agg["strict_total_wins"],
        "strict_ops_wins": agg["strict_ops_wins"],
        "eq_ops_pk_wins": agg["eq_ops_pk_wins"],
        "total_ops_saved": agg["ops_saved"],
        "projected_new_head_ops": 137096 - agg["ops_saved"],
        "aggregate": agg,
        "timings": summary_data.get("timings", {}),
        "build": summary_data.get("build", {}),
        "rc": summary_data.get("rc", {}),
        "top20_winners": winner_details[:20],
        "winners": winner_details,
        "verifier_summaries": ver_results,
        "rows": rows_out,
    }
    (RUN_DIR / "local_analysis.json").write_text(json.dumps(analysis, indent=2) + "\n", encoding="utf-8")
    return 0 if all_ok else 1
