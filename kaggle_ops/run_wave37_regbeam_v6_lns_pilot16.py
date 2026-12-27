#!/usr/bin/env python3
"""Offline wave37 regbeam v6 lns pilot16 recipe. See the RegBeam preparation report for prerequisites."""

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
DATASET_TITLE = "Santa 2026 Wave37 RegBeam v6 LNS Pilot16"
BATCH_ID = "wave37_regbeam_v6_lns_pilot16"

# Exact 16-puzzle cross-family pilot cohort from 136,586 Head (4 per family)
COHORT: List[Tuple[str, str]] = [
    ("ind60", "scored_0168"),
    ("ind60", "scored_0269"),
    ("ind60", "scored_0774"),
    ("ind60", "scored_0255"),
    ("ind50", "scored_0856"),
    ("ind50", "scored_0941"),
    ("ind50", "scored_0677"),
    ("ind50", "scored_0796"),
    ("mix60", "scored_0179"),
    ("mix60", "scored_0939"),
    ("mix60", "scored_0369"),
    ("mix60", "scored_0263"),
    ("shared_mult", "scored_0714"),
    ("shared_mult", "scored_0923"),
    ("shared_mult", "scored_0477"),
    ("shared_mult", "scored_0488"),
]
ORDERED_IDS: List[str] = [pid for _, pid in COHORT]
FAMILY_BY_ID: Dict[str, str] = {pid: fam for fam, pid in COHORT}

# Balanced 8 + 8 split across 2x Tesla T4 (2 puzzles from each family per GPU)
GPU0_IDS: List[str] = [
    "scored_0255", "scored_0168",
    "scored_0941", "scored_0856",
    "scored_0939", "scored_0179",
    "scored_0714", "scored_0477",
]
GPU1_IDS: List[str] = [
    "scored_0774", "scored_0269",
    "scored_0677", "scored_0796",
    "scored_0369", "scored_0263",
    "scored_0923", "scored_0488",
]

RUN_DIR = WORKSPACE_ROOT / "runs" / BATCH_ID
HEAD_CSV = WORKSPACE_ROOT / "submissions" / "cleanroom_wave8_current.csv"
INIT_HEAD_16_CSV = RUN_DIR / "init_head_16.csv"
PUZZLES_CSV = WORKSPACE_ROOT / "data" / "puzzles.csv"
META_JSON = WORKSPACE_ROOT / "benchmarks" / "scored_metadata.json"


STAGE0_RUNNER_SRC = r'''#!/usr/bin/env python3
"""Remote Kaggle GPU Stage 0: clean nvcc build (0 warnings) + 16/16 unit tests for cuda/regbeam_v6_lns_gpu."""

import json
import os
import subprocess
import sys
import time
from pathlib import Path


def run(cmd: list[str], cwd: Path, env: dict, timeout: int = 360) -> dict:
    t0 = time.perf_counter()
    cp = subprocess.run(cmd, cwd=str(cwd), env=env, capture_output=True, text=True, timeout=timeout, check=False)
    return {
        "cmd": " ".join(cmd),
        "returncode": cp.returncode,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "stdout": cp.stdout,
        "stderr": cp.stderr,
    }


def main() -> int:
    work_root = Path(os.environ.get("SANTA_WORK_DIR", ".")).resolve()
    out_dir = Path(os.environ.get("SANTA_OUTPUT_DIR", "/kaggle/working")).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    src_dir = work_root / "cuda" / "regbeam_v6_lns_gpu"
    env = dict(os.environ)

    smi = run(["nvidia-smi", "--query-gpu=index,name,memory.total,memory.free", "--format=csv"], src_dir, env, 30)
    nvcc_v = run(["nvcc", "--version"], src_dir, env, 30)
    clean_r = run(["make", "clean"], src_dir, env, 30)
    build_r = run(["make", "all"], src_dir, env, 360)

    warn_lines = [
        ln for ln in (build_r["stderr"] + "\n" + build_r["stdout"]).splitlines()
        if "warning:" in ln.lower()
    ]

    test_r = None
    if build_r["returncode"] == 0:
        test_r = run(["./test_regbeam_v6_lns_gpu"], src_dir, env, 360)

    report = {
        "stage": "stage0_regbeam_v6_lns_gpu",
        "nvidia_smi": smi["stdout"].strip(),
        "nvcc_version": nvcc_v["stdout"].strip(),
        "clean_rc": clean_r["returncode"],
        "build": build_r,
        "warning_count": len(warn_lines),
        "warning_lines": warn_lines[:50],
        "unit_tests": test_r,
        "passed": (
            build_r["returncode"] == 0
            and len(warn_lines) == 0
            and test_r is not None
            and test_r["returncode"] == 0
        ),
    }
    (out_dir / "stage0_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("=== NVIDIA-SMI ===\n" + smi["stdout"], flush=True)
    print("=== BUILD STDOUT ===\n" + build_r["stdout"], flush=True)
    print("=== BUILD STDERR ===\n" + build_r["stderr"], flush=True)
    print(f"=== WARNING COUNT: {len(warn_lines)} ===", flush=True)
    if test_r is not None:
        print("=== UNIT TEST STDOUT ===\n" + test_r["stdout"], flush=True)
        print("=== UNIT TEST STDERR ===\n" + test_r["stderr"], flush=True)
    print(f"=== STAGE 0 PASSED: {report['passed']} ===", flush=True)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
'''


PILOT16_RUNNER_SRC = r'''#!/usr/bin/env python3
"""Remote Kaggle 2x Tesla T4 GPU runner for Wave 37 Track A (GPU-LNS-RegBeam v6 Pilot16):
  8 puzzles on GPU0 + 8 puzzles on GPU1 concurrently (180s/pz -> ~24 min wall = ~0.40h GPU).
  Warm-starts from verified 16-row init_head_16.csv extracted from 136,586 Head.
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

ORDERED_IDS = [
    "scored_0168", "scored_0269", "scored_0774", "scored_0255",
    "scored_0856", "scored_0941", "scored_0677", "scored_0796",
    "scored_0179", "scored_0939", "scored_0369", "scored_0263",
    "scored_0714", "scored_0923", "scored_0477", "scored_0488",
]
GPU0_IDS = [
    "scored_0255", "scored_0168",
    "scored_0941", "scored_0856",
    "scored_0939", "scored_0179",
    "scored_0714", "scored_0477",
]
GPU1_IDS = [
    "scored_0774", "scored_0269",
    "scored_0677", "scored_0796",
    "scored_0369", "scored_0263",
    "scored_0923", "scored_0488",
]

LNS_TIME_SEC = 180
LNS_ITER_SEC = 10
LNS_WARM_SEC = 15
BLOOM_MB = 4096
BEAM_WIDTH = 32768
EXPAND_WIDTH = 16384
RANGE_RADIUS = 128
ALPHA_SHARED = 0.45
SEED_GPU0 = 370001
SEED_GPU1 = 370001 + 8 * 1009


def run_cap(cmd: list[str], cwd: Path, env: dict, timeout: int = 420) -> dict:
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


def write_csv(path: Path, ids: list[str], prog_map: dict[str, str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "program"])
        for pid in ids:
            if pid in prog_map:
                w.writerow([pid, prog_map[pid]])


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

    src_dir = work_root / "cuda" / "regbeam_v6_lns_gpu"
    init_csv = work_root / "runners" / "init_head_16.csv"
    puzzles_csv = find_puzzles_csv(os.environ.get("SANTA_PUZZLES_CSV"))
    env = dict(os.environ)

    smi = run_cap(["nvidia-smi", "--query-gpu=index,name,memory.total,memory.free", "--format=csv"], src_dir, env, 30)
    nvcc_v = run_cap(["nvcc", "--version"], src_dir, env, 30)
    nproc_r = run_cap(["nproc"], src_dir, env, 15)
    print("=== NVIDIA-SMI ===\n" + smi["stdout"].strip(), flush=True)
    print("=== NVCC ===\n" + nvcc_v["stdout"].strip(), flush=True)
    print("=== NPROC === " + nproc_r["stdout"].strip(), flush=True)

    if not init_csv.is_file():
        print(f"[ERROR] Missing {init_csv}", flush=True)
        return 1

    run_cap(["make", "clean"], src_dir, env, 30)
    build_gpu = run_cap(["make", "regbeam_v6_lns_gpu"], src_dir, env, 360)
    warn_lines = [
        ln for ln in (build_gpu["stderr"] + "\n" + build_gpu["stdout"]).splitlines()
        if "warning:" in ln.lower()
    ]
    print(
        f"=== BUILD regbeam_v6_lns_gpu rc={build_gpu['returncode']} dt={build_gpu['elapsed_sec']}s warnings={len(warn_lines)} ===",
        flush=True,
    )
    if build_gpu["returncode"] != 0:
        print(build_gpu["stderr"], flush=True)
        return 1

    bin_path = str(src_dir / "regbeam_v6_lns_gpu")
    gpu_env = dict(env)
    gpu_env["OMP_NUM_THREADS"] = "2"

    gpu_ids = [GPU0_IDS, GPU1_IDS]
    gpu_seeds = [SEED_GPU0, SEED_GPU1]
    gpu_rc = {0: -1, 1: -1}
    gpu_dt = {0: 0.0, 1: 0.0}

    def run_gpu_lane(gid: int) -> None:
        ids_csv = ",".join(gpu_ids[gid])
        out_csv = out_dir / f"lns_gpu{gid}.csv"
        stats_json = out_dir / f"lns_stats_gpu{gid}.json"
        log_path = out_dir / f"lns_gpu{gid}.log"
        cmd = [
            bin_path,
            "--puzzles", str(puzzles_csv),
            "--ids", ids_csv,
            "--lns-init", str(init_csv),
            "--lns-time-sec", str(LNS_TIME_SEC),
            "--lns-iter-sec", str(LNS_ITER_SEC),
            "--lns-warm-sec", str(LNS_WARM_SEC),
            "--bloom-mb", str(BLOOM_MB),
            "--beam-width", str(BEAM_WIDTH),
            "--expand-width", str(EXPAND_WIDTH),
            "--range-radius", str(RANGE_RADIUS),
            "--alpha", str(ALPHA_SHARED),
            "--gpu", str(gid),
            "--seed", str(gpu_seeds[gid]),
            "--out-csv", str(out_csv),
            "--stats-json", str(stats_json),
        ]
        t0 = time.perf_counter()
        with log_path.open("w", encoding="utf-8") as lf:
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
                lf.write(line)
                lf.flush()
                print(f"[gpu{gid}] {line.rstrip()}", flush=True)
            rc = proc.wait()
        gpu_rc[gid] = rc
        gpu_dt[gid] = round(time.perf_counter() - t0, 2)

    t_gpu0 = time.perf_counter()
    th0 = threading.Thread(target=run_gpu_lane, args=(0,))
    th1 = threading.Thread(target=run_gpu_lane, args=(1,))
    th0.start()
    th1.start()
    th0.join()
    th1.join()
    gpu_wall = round(time.perf_counter() - t_gpu0, 2)

    merged_progs: dict[str, str] = {}
    merged_stats: list[dict] = []
    for gid in (0, 1):
        merged_progs.update(load_csv_map(out_dir / f"lns_gpu{gid}.csv"))
        sp = out_dir / f"lns_stats_gpu{gid}.json"
        if sp.is_file():
            data = json.loads(sp.read_text(encoding="utf-8"))
            merged_stats.extend(data.get("puzzles", []))

    write_csv(out_dir / "lns_pilot16_all.csv", ORDERED_IDS, merged_progs)

    stats_by_id = {x["id"]: x for x in merged_stats}
    ordered_stats = [stats_by_id[pid] for pid in ORDERED_IDS if pid in stats_by_id]

    summary = {
        "stage": "wave37_regbeam_v6_lns_pilot16",
        "build_sec": build_gpu["elapsed_sec"],
        "build_warnings": len(warn_lines),
        "gpu_wall_sec": gpu_wall,
        "total_wall_sec": round(time.perf_counter() - t_all, 2),
        "gpu_rc": gpu_rc,
        "gpu_dt": gpu_dt,
        "solved_count": len(merged_progs),
        "config": {
            "lns_time_sec": LNS_TIME_SEC,
            "lns_iter_sec": LNS_ITER_SEC,
            "lns_warm_sec": LNS_WARM_SEC,
            "bloom_mb": BLOOM_MB,
            "beam_width": BEAM_WIDTH,
            "expand_width": EXPAND_WIDTH,
            "range_radius": RANGE_RADIUS,
            "alpha_shared": ALPHA_SHARED,
            "seed_gpu0": SEED_GPU0,
            "seed_gpu1": SEED_GPU1,
        },
        "puzzles": ordered_stats,
    }
    (out_dir / "pilot16_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(
        f"=== PILOT16 COMPLETE solved={len(merged_progs)}/16 gpu_rc={gpu_rc} gpu_dt={gpu_dt} total_wall={summary['total_wall_sec']}s ===",
        flush=True,
    )
    return 0 if (gpu_rc[0] == 0 and gpu_rc[1] == 0 and len(merged_progs) == 16) else 1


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


def stage_dataset(username: str) -> dict:
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    if not INIT_HEAD_16_CSV.is_file():
        raise FileNotFoundError(f"Missing {INIT_HEAD_16_CSV}; extract and verify 16-row init CSV first.")

    stage0_runner = RUN_DIR / "stage0_runner.py"
    pilot_runner = RUN_DIR / "pilot16_runner.py"
    stage0_runner.write_text(STAGE0_RUNNER_SRC, encoding="utf-8")
    pilot_runner.write_text(PILOT16_RUNNER_SRC, encoding="utf-8")

    staged = build_staged_dataset(
        slug=DATASET_SLUG,
        title=DATASET_TITLE,
        username=username,
        includes=[
            "cuda/regbeam_v6_lns_gpu",
            "cpp/include/verifier.hpp",
            "cpp/scheduler/reg_sched.hpp",
        ],
        extra_files=[
            (INIT_HEAD_16_CSV, "runners/init_head_16.csv"),
            (stage0_runner, "runners/stage0_runner.py"),
            (pilot_runner, "runners/pilot16_runner.py"),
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
    return 0.0 if not u else (1.0 - len(a & b) / len(u))


def run_verifier_json(csv_path: Path) -> Dict:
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
        raise RuntimeError(f"src.verifier failed on {csv_path}: rc={cp.returncode}\n{cp.stdout}\n{cp.stderr}")
    return json.loads(cp.stdout)


def analyze_and_verify() -> int:
    from src.verifier import load_puzzles, verify_program

    pilot_dir = RUN_DIR / "pilot16"
    all_csv = pilot_dir / "lns_pilot16_all.csv"
    summary_path = pilot_dir / "pilot16_summary.json"
    if not all_csv.is_file():
        print(f"[ERROR] Missing {all_csv}")
        return 1

    # Copy canonical merged CSV to RUN_DIR root too
    canonical_all = RUN_DIR / "lns_pilot16_all.csv"
    canonical_all.write_text(all_csv.read_text(encoding="utf-8"), encoding="utf-8")

    ver_all = run_verifier_json(canonical_all)
    print(
        f"[VERIFIED] lns_pilot16_all.csv: valid={ver_all.get('valid_count')}/{ver_all.get('expected_count')} "
        f"errors={ver_all.get('error_count')} total_score={ver_all.get('total_score')} "
        f"pk48={ver_all.get('peak_live_at_cap_count')}"
    )

    pzs = load_puzzles(PUZZLES_CSV)
    head_map = load_csv_map(HEAD_CSV)
    lns_map = load_csv_map(canonical_all)
    summary_data = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.is_file() else {}
    stats_by_id = {x["id"]: x for x in summary_data.get("puzzles", [])}

    meta_raw = json.loads(META_JSON.read_text(encoding="utf-8"))["puzzles"]
    meta_by_id = {m["id"]: m for m in meta_raw} if isinstance(meta_raw, list) else meta_raw

    winners_rows: List[Tuple[str, str]] = []
    rows_out: List[Dict] = []
    fam_agg: Dict[str, Dict] = {}
    nb_global: Dict[str, Dict] = {
        k: {"attempts": 0, "strict_wins": 0, "peak_wins": 0, "lateral_hops": 0, "ops_saved": 0}
        for k in ("hub_cluster", "worst_m", "early_epoch", "topo_window")
    }
    post_warm_global = {"wins": 0, "ops_saved": 0}

    for fam, pid in COHORT:
        pz = pzs[pid]
        vr_h = verify_program(pz, json.loads(head_map[pid]))
        vr_l = verify_program(pz, json.loads(lns_map[pid]))
        assert vr_h.valid and vr_l.valid

        d_ops = vr_l.length - vr_h.length
        d_pk = vr_l.peak_live_regs - vr_h.peak_live_regs
        strict_op_win = d_ops < 0
        strict_pk_win = (d_ops == 0 and d_pk < 0)
        if strict_op_win or strict_pk_win:
            winners_rows.append((pid, lns_map[pid]))

        jv_h = replay_value_set(pz.starting_values, head_map[pid])
        jv_l = replay_value_set(pz.starting_values, lns_map[pid])
        jdist = round(jaccard_dist(jv_h, jv_l), 4)

        st = stats_by_id.get(pid, {})
        nbs = st.get("neighborhoods", {})
        for nb_name in nb_global:
            nbv = nbs.get(nb_name, {})
            nb_global[nb_name]["attempts"] += int(nbv.get("attempts", 0))
            nb_global[nb_name]["strict_wins"] += int(nbv.get("strict_wins", 0))
            nb_global[nb_name]["peak_wins"] += int(nbv.get("peak_wins", 0))
            nb_global[nb_name]["lateral_hops"] += int(nbv.get("lateral_hops", 0))
            nb_global[nb_name]["ops_saved"] += int(nbv.get("ops_saved", 0))
        post_warm_global["wins"] += int(st.get("post_warm_wins", 0))
        post_warm_global["ops_saved"] += int(st.get("post_warm_ops_saved", 0))

        row = {
            "id": pid,
            "cohort_family": fam,
            "meta_family": meta_by_id[pid]["predicted_family"],
            "max_bits": max(int(t).bit_length() for t in pz.targets),
            "n_targets": len(pz.targets),
            "head_ops": vr_h.length,
            "head_pk": vr_h.peak_live_regs,
            "final_ops": vr_l.length,
            "final_pk": vr_l.peak_live_regs,
            "delta_ops": d_ops,
            "delta_pk": d_pk,
            "strict_op_win": strict_op_win,
            "strict_pk_win": strict_pk_win,
            "jaccard_vs_head": jdist,
            "lns_iters": st.get("lns_iters", 0),
            "lns_strict_wins": st.get("lns_strict_wins", 0),
            "lns_peak_wins": st.get("lns_peak_wins", 0),
            "lns_lateral_hops": st.get("lns_lateral_hops", 0),
            "post_warm_wins": st.get("post_warm_wins", 0),
            "post_warm_ops_saved": st.get("post_warm_ops_saved", 0),
            "avg_freed_ops": st.get("avg_freed_ops", 0.0),
            "avg_freed_hubs": st.get("avg_freed_hubs", 0.0),
            "wall_sec": st.get("wall_sec", 0.0),
            "neighborhoods": nbs,
            "post_warm_attribution": st.get("post_warm_attribution", {}),
        }
        rows_out.append(row)

        fa = fam_agg.setdefault(fam, {
            "n": 0, "head_ops": 0, "final_ops": 0, "delta_ops": 0,
            "strict_op_wins": 0, "strict_pk_wins": 0, "ops_saved": 0,
            "head_pk48": 0, "final_pk48": 0, "jaccard_sum": 0.0,
        })
        fa["n"] += 1
        fa["head_ops"] += vr_h.length
        fa["final_ops"] += vr_l.length
        fa["delta_ops"] += d_ops
        fa["strict_op_wins"] += int(strict_op_win)
        fa["strict_pk_wins"] += int(strict_pk_win)
        if strict_op_win:
            fa["ops_saved"] += -d_ops
        fa["head_pk48"] += int(vr_h.peak_live_regs >= pz.registers)
        fa["final_pk48"] += int(vr_l.peak_live_regs >= pz.registers)
        fa["jaccard_sum"] += jdist

    for fam, fa in fam_agg.items():
        fa["mean_jaccard"] = round(fa["jaccard_sum"] / max(1, fa["n"]), 4)
        del fa["jaccard_sum"]
        ops_per_pz = fa["ops_saved"] / max(1, fa["n"])
        if ops_per_pz >= 4.0 and fa["strict_op_wins"] >= 2:
            fa["gate_verdict"] = "BREAKTHROUGH GO"
        elif fa["strict_op_wins"] >= 2 and fa["ops_saved"] >= 8:
            fa["gate_verdict"] = "STRONG GO"
        else:
            fa["gate_verdict"] = "NO-GO"

    winners_csv = RUN_DIR / "winners_v6_lns_pilot16.csv"
    with winners_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "program"])
        for pid, pjson in winners_rows:
            w.writerow([pid, pjson])

    ver_win = None
    if winners_rows:
        ver_win = run_verifier_json(winners_csv)
        print(
            f"[VERIFIED] winners_v6_lns_pilot16.csv: valid={ver_win.get('valid_count')}/{ver_win.get('expected_count')} "
            f"errors={ver_win.get('error_count')} total_score={ver_win.get('total_score')}"
        )
    else:
        print("[INFO] 0 strict winners; wrote empty header-only winners_v6_lns_pilot16.csv")

    analysis = {
        "batch_id": BATCH_ID,
        "head_total_16": sum(r["head_ops"] for r in rows_out),
        "final_total_16": sum(r["final_ops"] for r in rows_out),
        "delta_total_16": sum(r["delta_ops"] for r in rows_out),
        "total_strict_op_wins": sum(int(r["strict_op_win"]) for r in rows_out),
        "total_strict_pk_wins": sum(int(r["strict_pk_win"]) for r in rows_out),
        "total_ops_saved": sum(-r["delta_ops"] for r in rows_out if r["strict_op_win"]),
        "verifier_all": ver_all,
        "verifier_winners": ver_win,
        "by_family": fam_agg,
        "neighborhood_global": nb_global,
        "post_warm_global": post_warm_global,
        "rows": rows_out,
    }
    (RUN_DIR / "local_analysis.json").write_text(json.dumps(analysis, indent=2) + "\n", encoding="utf-8")

    print("\n=== PER-FAMILY VERDICTS ===")
    for fam in ("ind60", "ind50", "mix60", "shared_mult"):
        fa = fam_agg[fam]
        print(
            f"  {fam:11s}: wins={fa['strict_op_wins']}/{fa['n']} pk_wins={fa['strict_pk_wins']} "
            f"saved=-{fa['ops_saved']} ({-fa['ops_saved']/fa['n']:.2f}/pz) "
            f"pk48={fa['head_pk48']}->{fa['final_pk48']} jdist={fa['mean_jaccard']:.4f} "
            f"=> {fa['gate_verdict']}"
        )
    print(f"=== TOTAL: {analysis['total_strict_op_wins']}/16 strict op wins, {analysis['total_strict_pk_wins']} pk wins, -{analysis['total_ops_saved']} ops saved ===")
    return 0
