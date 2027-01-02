"""Harvest the public frontier, keep the shortest verified program per puzzle, and reheat
recently changed puzzles (300 s) with triwalk_v9 on the CPU and d2_engine on the GPU.

Recently changed programs are the only ones where short reheats still pay
(Kaggle discussion 773799: 31 finds/100 CPU-h within 36 h of a change, 0 in 497 older runs).

  python -m kaggle_ops.frontier_loop --seed-base runs/w70/base.csv --once
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import time
from pathlib import Path

from src.verifier import load_puzzles, verify_program

ROOT = Path(__file__).resolve().parents[1]
KAGGLE = str(ROOT / ".venv/bin/kaggle")
csv.field_size_limit(1 << 24)


def has_program_header(path: Path, allow_bom: bool = True) -> bool:
    with open(path, "rb") as fh:
        head = fh.readline()
    if allow_bom and head.startswith(b"\xef\xbb\xbf"):
        head = head[3:]
    return head.replace(b" ", b"").startswith(b"id,program")


def read_programs(path: Path) -> dict[str, str]:
    with open(path, encoding="utf-8-sig", errors="replace", newline="") as fh:
        rd = csv.DictReader(fh)
        if not rd.fieldnames or not {"id", "program"} <= set(rd.fieldnames):
            return {}
        return {r["id"]: r["program"] for r in rd if r.get("id") and r.get("program")}


def write_programs(path: Path, progs: dict[str, str]) -> None:
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "program"])
        for pid in sorted(progs):
            w.writerow([pid, progs[pid]])
    tmp.replace(path)


class Store:
    def __init__(self, root: Path, puzzles_csv: Path, seed_base: Path | None):
        self.root = root
        root.mkdir(parents=True, exist_ok=True)
        self.puzzles = load_puzzles(puzzles_csv)
        self.base_path = root / "base.csv"
        self.state_path = root / "state.json"
        self.log_path = root / "changes.jsonl"
        if not self.base_path.exists():
            if seed_base is None:
                sys.exit("no store yet: pass --seed-base")
            self.base = {}
            self.lens = {}
            self.state = {"changed": {}, "reheated": {}}
            self.offer(seed_base, "seed")
            missing = sorted(set(self.puzzles) - set(self.base))
            if missing:
                sys.exit(f"--seed-base lacks a valid program for {len(missing)} puzzles, e.g. {missing[:5]}")
            self.state = {"changed": {}, "reheated": {}}
            write_programs(self.base_path, self.base)
        self.base = read_programs(self.base_path)
        self.lens = {k: len(json.loads(v)) for k, v in self.base.items()}
        self.state = json.loads(self.state_path.read_text()) if self.state_path.exists() else {
            "changed": {}, "reheated": {}}

    def total(self) -> int:
        return sum(self.lens.values())

    def offer(self, path: Path, source: str) -> int:
        saved = 0
        for pid, text in read_programs(path).items():
            if pid not in self.puzzles or len(text.encode()) > 131072:
                continue
            try:
                prog = json.loads(text)
            except ValueError:
                continue
            if not isinstance(prog, list) or len(prog) >= self.lens.get(pid, 1 << 30):
                continue
            if not verify_program(self.puzzles[pid], prog, compute_diagnostics=False).valid:
                continue
            old = self.lens.get(pid)
            self.base[pid] = json.dumps(prog, separators=(",", ":"))
            self.lens[pid] = len(prog)
            self.state["changed"][pid] = time.time()
            saved += (old - len(prog)) if old else 0
            with open(self.log_path, "a") as fh:
                fh.write(json.dumps({"id": pid, "old": old, "new": len(prog), "source": source,
                                     "ts": time.time()}) + "\n")
        return saved

    def save(self) -> None:
        write_programs(self.base_path, self.base)
        self.state_path.write_text(json.dumps(self.state))


def harvest(store: Store, top: int) -> list[Path]:
    out = subprocess.run([KAGGLE, "kernels", "list", "--competition", "santa-2026", "--sort-by",
                          "scoreAscending", "--page-size", str(top), "--csv"],
                         capture_output=True, text=True, check=True).stdout
    refs = [r["ref"] for r in csv.DictReader(out.splitlines()) if r.get("ref")]
    files = []
    for ref in refs:
        dst = store.root / "pub" / ref.replace("/", "__")
        dst.mkdir(parents=True, exist_ok=True)
        r = subprocess.run([KAGGLE, "kernels", "output", ref, "-p", str(dst), "-o"],
                           capture_output=True, text=True)
        if r.returncode != 0:
            print(f"[harvest] {ref}: {r.stderr.strip()[:200]}", flush=True)
        files += [p for p in dst.rglob("*.csv") if has_program_header(p)]
    return files


def reheat(store: Store, puzzles_csv: Path, pools: list[Path], ids: list[str], sec: int,
           threads: int, seed: int) -> None:
    started = time.time()
    pools = [p for p in pools if has_program_header(p, allow_bom=False)]
    run = store.root / "reheat" / time.strftime("%Y%m%d_%H%M%S")
    run.mkdir(parents=True, exist_ok=True)
    idl = ",".join(ids)
    common = ["--puzzles", str(puzzles_csv), "--init", str(store.base_path), "--ids", idl,
              "--seconds-per-puzzle", str(sec), "--seed", str(seed)]
    tw = subprocess.Popen([str(ROOT / "cpp/triwalk_v9/triwalk_v9"), *common,
                           "--pool-csvs", ",".join(map(str, pools)), "--threads", str(threads),
                           "--out-csv", str(run / "tw.csv"), "--out-dir", str(run / "tw")],
                          stdout=open(run / "tw.log", "w"), stderr=subprocess.STDOUT)
    gpu = ROOT / "cuda/d2_engine/d2_engine"
    d2 = subprocess.Popen([str(gpu), *common, "--out-csv", str(run / "d2.csv"),
                           "--out-dir", str(run / "d2")],
                          stdout=open(run / "d2.log", "w"), stderr=subprocess.STDOUT) if gpu.exists() else None
    searched = False
    for name, proc in (("tw", tw), ("d2", d2)):
        if proc is None:
            continue
        searched |= proc.wait() == 0
        if proc.returncode != 0:
            print(f"[reheat] {name} exited {proc.returncode}, see {run / (name + '.log')}", flush=True)
        out = run / f"{name}.csv"
        if out.exists():
            print(f"[reheat] {name}: saved {store.offer(out, name)}", flush=True)
    if searched:
        for pid in ids:
            store.state["reheated"][pid] = started


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--puzzles", default="data/puzzles.csv", type=Path)
    ap.add_argument("--store", default="runs/frontier", type=Path)
    ap.add_argument("--seed-base", type=Path)
    ap.add_argument("--top", type=int, default=20)
    ap.add_argument("--window-h", type=float, default=36.0)
    ap.add_argument("--reheat-sec", type=int, default=300)
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--interval-min", type=float, default=25.0)
    ap.add_argument("--once", action="store_true")
    a = ap.parse_args()

    store = Store(a.store, a.puzzles, a.seed_base)
    while True:
        t0 = time.time()
        pools = harvest(store, a.top)
        for f in pools:
            s = store.offer(f, f"pub:{f.parent.name}")
            if s:
                print(f"[harvest] {f.parent.name}: -{s}", flush=True)
        store.save()
        ids = sorted((pid for pid, ts in store.state["changed"].items()
                      if t0 - ts < a.window_h * 3600 and store.state["reheated"].get(pid, 0) < ts),
                     key=lambda p: -store.lens[p])
        print(f"[loop] total={store.total()} reheat={len(ids)}", flush=True)
        if ids:
            reheat(store, a.puzzles, pools, ids, a.reheat_sec, a.threads, int(t0))
            store.save()
            print(f"[loop] total={store.total()}", flush=True)
        if a.once:
            return 0
        time.sleep(max(0.0, a.interval_min * 60 - (time.time() - t0)))


if __name__ == "__main__":
    sys.exit(main())
