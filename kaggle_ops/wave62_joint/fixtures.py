"""Paths and immutable inputs for the fixed joint-window experiment."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
WORKER = ("affine.py", "solve.py", "runner.py", "window.cpp")
DEPENDENCIES = (
    "cpp/include/verifier.hpp",
    "cpp/scheduler/reg_sched.hpp",
    "cpp/struct_lns_v2/common.hpp",
    "cpp/struct_lns_v2/window_rewriter.hpp",
    "src/verifier.py",
)
PINS = {
    "puzzles.csv": "b0c70d849eca078a0e1cf9a4f7b47fd40b7435663f6f84de6725f84724500428",
    "reference.csv": "fb6202a0e16cab7c2ee303789affa69f947724855f210281ccd150a1c2ac1ddc",
    "previous.csv": "69e8162b0105201dfa5cadf84790cf633cd2e8ca42692baa930b7edfc5d1b080",
    "family.json": "37324d48076ac67580c89264384f6544031c5c48ac81b5e8e36b1d4db8a4da5e",
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path):
    return json.loads(path.read_text())


def write(path, data):
    with path.open("x") as f:
        json.dump(data, f, indent=1)
        f.write("\n")


def paths():
    if not __debug__:
        raise RuntimeError("Assertions required")
    parser = argparse.ArgumentParser()
    parser.add_argument("inputs", type=Path, help="Private directory with the four pinned inputs")
    parser.add_argument("--out", type=Path, default=ROOT / "runs/wave62_joint")
    args = parser.parse_args()
    return args.inputs.resolve(), args.out.resolve()


def provenance(inputs):
    digests = {name: sha(inputs / name) for name in PINS}
    assert digests == PINS
    code = {name: sha(ROOT / name) for name in DEPENDENCIES}
    assert code["src/verifier.py"] == "2cf5ee4714c714319e1f2f06c5bd36c0989a48fe0f5e14a496cd9906bf647106"
    code.update({name: sha(HERE / name) for name in (*WORKER, "supervise.py", "fixtures.py")})
    return {"inputs": digests, "code": code}


def prepare(inputs, folder):
    # Only the two extraction controls should be accessible to the worker.
    with (inputs / "previous.csv").open(newline="") as src:
        rows = [r for r in csv.DictReader(src) if r["id"] in ("scored_0098", "scored_0105")]
    assert len(rows) == 2
    with (folder / "history.csv").open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["id", "program"])
        writer.writeheader()
        writer.writerows(rows)
    assert sha(folder / "history.csv") == "a11a0f0b6d74f669f0de45bcc2754f19e5f8537fb797cc71c363f2080f8ac2a5"
    for name in ("reference.csv", "family.json"):
        shutil.copyfile(inputs / name, folder / name)
    for name in WORKER:
        shutil.copyfile(HERE / name, folder / name)
    for name in DEPENDENCIES:
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, folder / name)
    (folder / "src/__init__.py").touch(exist_ok=False)
