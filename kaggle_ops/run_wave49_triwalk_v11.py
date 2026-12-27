"""Stage and verify the private Triwalk build gate and six-puzzle smoke."""
import argparse
import csv
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from kaggle_ops.common import (
    COMPETITION_SLUG, enforce_private_kernel_metadata,
    slugify_title_from_slug,
)
from kaggle_ops.cpu_archive import stage_bundle as build_staged_dataset
from kaggle_ops.worker_template import render_worker_script
from src.verifier import load_puzzles, verify_program

from kaggle_ops.cpu_archive import OWNER, dataset, worker

WORKER = f"{OWNER}/{worker(1)}"
DATASET = f"{OWNER}/{dataset('wave49-triwalk-v11')}"
RUN = ROOT / "runs/wave49_triwalk_v11_build"
HEAD = ROOT / "submissions/frontier_merged_head_20261226.csv"
DIGEST = "69e8162b0105201dfa5cadf84790cf633cd2e8ca42692baa930b7edfc5d1b080"
IDS = ["scored_" + x for x in ("0350", "0478", "0693", "0098", "0265", "0729")]
ARMS = {"shift": ["--shifted-deep"], "hub": ["--hub-rebuild"],
        "both": ["--shifted-deep", "--hub-rebuild"]}
SOURCES = ["cpp/triwalk_v11", "cpp/triwalk_v9", "cpp/include/verifier.hpp",
           "cpp/scheduler/reg_sched.hpp", "cpp/d3_twoptr_mitm/d3_table.hpp",
           "cpp/d3_twoptr_mitm/twoptr_matcher.hpp"]


def fixture(source, ids, name):
    dest = RUN / name
    with source.open() as src:
        rows = {r["id"]: r["program"] for r in csv.DictReader(src) if r["id"] in ids}
    if set(rows) != set(ids):
        raise ValueError(f"Missing rows for {name}")
    with dest.open("w", newline="") as out:
        w = csv.writer(out)
        w.writerow(["id", "program"])
        w.writerows(rows.items())
    return dest, "fixtures/" + name


def stage(dest):
    if hashlib.sha256(HEAD.read_bytes()).hexdigest() != DIGEST:
        raise RuntimeError("Frozen head mismatch")
    extras = [
        fixture(HEAD, IDS, "head.csv"),
        fixture(ROOT / "runs/constructor/baseline_v1.csv",
                ["scored_0255", "scored_0361", "scored_0702"], "baseline.csv"),
        fixture(ROOT / "submissions/cleanroom_wave5_current.csv", ["scored_0661"], "w5.csv"),
        fixture(ROOT / "submissions/cleanroom_wave7_current.csv", ["scored_0661"], "w7.csv"),
    ]
    runner = RUN / "remote.py"
    runner.write_text(f"IDS = {IDS!r}\nARMS = {ARMS!r}\n" + REMOTE)
    bundle = build_staged_dataset(
        slug=DATASET.split("/")[1], username=DATASET.split("/")[0],
        title="Santa 2026 Wave49 Triwalk V11", includes=SOURCES,
        extra_files=extras + [(runner, "remote.py")], stage_dir=dest / "dataset")
    stage_dir = Path(bundle["stage_dir"])
    files = json.loads((stage_dir / "bundle_manifest.json").read_text())["files"]
    return stage_dir, {f["path"]: f["sha256"] for f in files}


REMOTE = r'''
import concurrent.futures
import os
from pathlib import Path
import resource
import subprocess
import sys
import time

out = Path(os.environ["SANTA_OUTPUT_DIR"])
puzzles = os.environ["SANTA_PUZZLES_CSV"]

def run(arm, pid, sec, version=11):
    label = arm + "_" + (pid if "," not in pid else "all")
    dest = out / label
    cmd = [f"cpp/triwalk_v{version}/triwalk_v{version}", "--puzzles", puzzles, "--ids", pid,
           "--init", "fixtures/head.csv", "--seconds-per-puzzle", str(sec),
           "--threads", "1", "--islands", "1", "--no-cold-island", "--no-multi-island",
           "--seed", "490190", "--out-dir", str(dest), "--out-csv", str(out / (label+".csv"))]
    cmd.extend(ARMS.get(arm, ["--seed-only"]))
    t0 = time.monotonic()
    subprocess.run(cmd, check=True, timeout=sec+45)
    print(label, "wall", round(time.monotonic()-t0, 3),
          "max_child_rss_kb", resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss, flush=True)

if sys.argv[1] == "gate":
    Path("fixtures/puzzles.csv").symlink_to(puzzles)
    Path("fixtures/practice_puzzles.csv").symlink_to(os.environ["SANTA_PRACTICE_CSV"])
    subprocess.run(["make", "-C", "cpp/triwalk_v11", "test"], check=True, timeout=240)
    for version in (9,11):
        run("off"+str(version), ",".join(IDS), 1, version)
    if (out/("off9_all.csv")).read_bytes() != (out/("off11_all.csv")).read_bytes():
        raise RuntimeError("flags-off seed output differs from v9")
    print("FLAGS_OFF_CSV_IDENTICAL", flush=True)
    run("both", IDS[-1], 35)
else:
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        jobs = [pool.submit(run, arm, pid, 60) for pid in reversed(IDS) for arm in ARMS]
        for job in jobs:
            job.result()
'''


def render(mode, dest):
    stage_dir, files = stage(dest)
    if mode == "smoke":
        gate = json.loads((RUN / "gate/verified.json").read_text())
        if gate["files"] != files:
            raise RuntimeError("Source or fixtures changed since the build gate")
    build = "make -C cpp/triwalk_v11 clean && make -C cpp/triwalk_v11 "
    build += "-j2 all && make -C cpp/triwalk_v9 triwalk_v9" if mode == "gate" else "triwalk_v11"
    cfg = dict(batch_id="wave49_triwalk_v11_" + mode, shard_index=0, num_shards=1,
               puzzle_ids=IDS, split="scored", mode="cpu", threads=4, time_budget_sec=510,
               build_timeout_sec=360, competition_slug=COMPETITION_SLUG, dataset_ref=DATASET,
               build_cmd=build, run_cmd="python remote.py " + mode)
    kernel = dest / "kernel"
    kernel.mkdir(exist_ok=True)
    (kernel / "worker.py").write_text(render_worker_script(cfg))
    meta = dict(id=WORKER, title=slugify_title_from_slug(WORKER.split("/")[1]),
                code_file="worker.py", language="python", kernel_type="script",
                is_private=True, enable_gpu=False, enable_tpu=False, enable_internet=False,
                competition_sources=[COMPETITION_SLUG], dataset_sources=[DATASET],
                kernel_sources=[], model_sources=[])
    enforce_private_kernel_metadata(meta)
    (kernel / "kernel-metadata.json").write_text(json.dumps(meta))
    (dest / "manifest.json").write_text(json.dumps(dict(files=files), indent=2))


def verify(mode, dest):
    manifest = json.loads((dest / "manifest.json").read_text())
    out = dest / "outputs"
    summary = json.loads((out / "shard_00_summary.json").read_text())
    for phase in ("build", "run"):
        block = summary.get(phase, {})
        print(phase, block.get("elapsed_sec"), block.get("returncode"))
        print(block.get("stdout_tail"), block.get("stderr_tail"))
    if summary["status"] != "ok":
        raise RuntimeError(summary["status"])
    if mode == "gate" and "FLAGS_OFF_CSV_IDENTICAL" not in summary["run"]["stdout_tail"]:
        raise RuntimeError("No compatibility evidence")
    puzzles = load_puzzles(ROOT / "data/puzzles.csv")
    with (RUN / "head.csv").open() as f:
        lens = {r["id"]: len(json.loads(r["program"])) for r in csv.DictReader(f)}
    results = []
    for path in sorted(out.glob("*.csv")):
        arm = path.stem.split("_")[0]
        base = out / path.stem
        info = json.loads((base / "summary.json").read_text())
        stats = {r["id"]: r for r in info.get("rebuilds", [])}
        with path.open() as f:
            for row in csv.DictReader(f):
                pid = row["id"]
                program = json.loads(row["program"])
                result = verify_program(puzzles[pid], program, program_json=row["program"])
                obj = json.loads((base / (pid + ".json")).read_text())
                if not (result.valid and result.peak_live_regs <= 48 and
                        len(program) <= lens[pid] == obj["init_length"] and obj["program"] == program):
                    raise RuntimeError((arm,pid,result.error))
                if arm in ARMS:
                    if not stats[pid]["used_init"]:
                        raise RuntimeError("Did not use head")
                    for name in ("shifted_deep","hub_rebuild"):
                        if "--"+name.replace("_","-") not in ARMS[arm] and stats[pid][name]["tries"]:
                            raise RuntimeError("Disabled move ran")
                results.append(dict(id=pid, arm=arm, head=lens[pid], length=len(program),
                                    peak=result.peak_live_regs, verified=result.valid,
                                    seconds=obj["elapsed_sec"], moves=stats.get(pid,{})))
    expected = ([(a,p) for a in ("off9","off11") for p in IDS]+[("both",IDS[-1])]
                if mode == "gate" else [(a,p) for a in ARMS for p in IDS])
    if sorted(expected) != sorted((r["arm"],r["id"]) for r in results):
        raise RuntimeError("Missing or extra results")
    print("Verified", len(results), "programs")
    (dest / "verified.json").write_text(json.dumps(dict(**manifest,results=results),indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["gate","smoke"])
    parser.add_argument("action", choices=["stage", "verify"])
    args = parser.parse_args()
    dest = RUN / args.mode
    if args.action == "stage":
        dest.mkdir(parents=True, exist_ok=False)
        render(args.mode, dest)
    else:
        verify(args.mode, dest)
