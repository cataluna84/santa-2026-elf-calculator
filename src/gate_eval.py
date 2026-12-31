"""Acceptance check for a candidate program set against its parent.

  python -m src.gate_eval --puzzles data/puzzles.csv --parent parent.csv --candidate new.csv \
      --lineage new.lineage.csv [--public-corpus public.jsonl] [--clean-input SHA256 ...] [--out report.json]

A candidate passes only if every puzzle is valid, no puzzle is longer than in the parent, no
program changed without getting shorter, and every changed row has a matching lineage record.

Lineage CSV columns: id,length,sha256,lineage,author,source,license,input_sha256s. Only changed
rows need a record. `sha256` is the hash of the program text, and `input_sha256s` lists the
';'-separated hashes of the files the search read. A row labelled `cleanroom` may only name the
puzzles file, the parent, or a --clean-input hash.

--public-corpus takes JSON lines with `id` and `program`. A `cleanroom` row that matches one of
those programs, or shares most of its intermediate values with one, is a lineage violation.

Exit status: 0 pass, 1 violations, 2 the check could not run.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import sys
import tempfile
from pathlib import Path

from src import verifier

LINEAGE_FIELDS = ["id", "length", "sha256", "lineage", "author", "source", "license", "input_sha256s"]
LABELS = ("cleanroom", "public_derived", "public_apache2")

# Known-independent programs of 40+ ops shared at most 0.598 of their intermediate values with a
# public program, so a higher share suggests common ancestry. Shorter programs converge on their
# own, so for them only an identical value sequence counts, and below 10 ops only identical text.
OVERLAP_LIMIT = 0.65
OVERLAP_MIN_OPS = 40
TRACE_MIN_OPS = 10


class GateError(RuntimeError):
    """The check cannot produce a trustworthy result."""


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def parse_programs(data: bytes) -> dict[str, str]:
    csv.field_size_limit(16 * 1024 * 1024)
    out: dict[str, str] = {}
    try:
        for row in list(csv.reader(io.StringIO(data.decode("utf-8"), newline="")))[1:]:
            if len(row) == 2:
                out.setdefault(row[0], row[1])
    except (UnicodeDecodeError, csv.Error):
        pass  # the verifier reports the malformed file
    return out


def parse_lineage(data: bytes) -> dict[str, dict]:
    reader = csv.DictReader(io.StringIO(data.decode("utf-8"), newline=""))
    if reader.fieldnames != LINEAGE_FIELDS:
        raise GateError(f"lineage columns must be {','.join(LINEAGE_FIELDS)}")
    out: dict[str, dict] = {}
    for row in reader:
        if row["id"] in out:
            raise GateError(f"duplicate lineage row {row['id']}")
        out[row["id"]] = row
    return out


def trace(puzzle, text: str) -> list[int]:
    """Values in execution order; unchanged when registers are renamed."""
    regs = dict(enumerate(puzzle.starting_values))
    values = []
    for op, i, j, d in json.loads(text):
        a, b = regs[i], regs[j]
        regs[d] = a + b if op == "+" else a - b if op == "-" else a * b if op == "*" else a // b
        values.append(regs[d])
    return values


def intermediates(puzzle, text: str) -> set[int]:
    return set(trace(puzzle, text)) - set(puzzle.targets) - set(puzzle.starting_values)


def overlap(a: set[int], b: set[int]) -> float:
    return len(a & b) / len(a | b) if a | b else 0.0


def public_match(puzzle, text: str, parent_text: str, public_programs: list[str]) -> str | None:
    """Why `text` looks derived from a public program, or None."""
    steps, mine = trace(puzzle, text), intermediates(puzzle, text)
    to_parent = overlap(mine, intermediates(puzzle, parent_text))
    for other in public_programs:
        if json.loads(other) == json.loads(text) or (
            len(steps) >= TRACE_MIN_OPS and steps == trace(puzzle, other)
        ):
            return "same program as a public one"
        if len(steps) < OVERLAP_MIN_OPS:
            continue
        share = overlap(mine, intermediates(puzzle, other))
        if share > OVERLAP_LIMIT and share > to_parent:
            return f"{share:.2f} of intermediate values shared with a public program, {to_parent:.2f} with the parent"
    return None


def lineage_problems(puzzle, text, length, row, parent_text, clean_inputs, public_programs) -> list[str]:
    if row is None:
        return ["changed row has no lineage record"]
    bad = []
    if row["sha256"] != sha(text.encode()) or row["length"] != str(length):
        bad.append("sha256 or length does not match the program")
    if not row["author"] or not row["source"]:
        bad.append("missing author or source")
    if row["lineage"] not in LABELS:
        bad.append(f"unknown lineage {row['lineage']!r}")
    if row["lineage"] == "public_apache2" and "apache" not in row["license"].lower():
        bad.append("public_apache2 without an Apache license record")
    if row["lineage"] == "cleanroom":
        inputs = {x for x in row["input_sha256s"].split(";") if x}
        if not inputs or inputs - clean_inputs:
            bad.append("cleanroom label with missing or unlisted input_sha256s")
        match = public_match(puzzle, text, parent_text, public_programs)
        if match:
            bad.append(match)
    return bad


def evaluate(puzzles_csv, parent: bytes, candidate: bytes, lineage: bytes | None = None,
             public: dict[str, list[str]] | None = None, clean_inputs=(), require_cleanroom: bool = False) -> dict:
    puzzles = verifier.load_puzzles(puzzles_csv)
    with tempfile.TemporaryDirectory(prefix="gate_") as tmp:
        parent_path, path = Path(tmp) / "parent.csv", Path(tmp) / "candidate.csv"
        parent_path.write_bytes(parent)
        path.write_bytes(candidate)
        before = verifier.verify_submission_csv(parent_path, puzzles_csv)
        full = verifier.verify_submission_csv(path, puzzles_csv)
    if not before.valid:
        raise GateError(f"parent is not a valid program set: {before.errors[:3]}")

    old_text, new_text = parse_programs(parent), parse_programs(candidate)
    records = parse_lineage(lineage) if lineage else {}
    clean = {sha(Path(puzzles_csv).read_bytes()), sha(parent), *clean_inputs}
    regressions, ties, violations, improved = [], [], [], []
    for pid, res in full.per_puzzle.items():
        text, old = new_text[pid], old_text[pid]
        if not res.valid or text == old:
            continue
        old_len = before.per_puzzle[pid].length
        change = {"id": pid, "parent": old_len, "candidate": res.length, "peak": res.peak_live_regs}
        (improved if res.length < old_len else regressions if res.length > old_len else ties).append(change)
        why = lineage_problems(puzzles[pid], text, res.length, records.get(pid), old, clean, (public or {}).get(pid, []))
        if require_cleanroom and pid in records and records[pid]["lineage"] != "cleanroom":
            why.append(f"{records[pid]['lineage']} row in a clean-room set")
        if why:
            violations.append({"id": pid, "why": why})
    violations += [{"id": p, "why": ["lineage row for an unknown puzzle"]} for p in sorted(set(records) - set(puzzles))]

    components = {
        "verifier_errors": len(full.errors),
        "length_regressions": len(regressions),
        "changed_without_saving": len(ties),
        "lineage_violations": len(violations),
    }
    # The verifier's total skips invalid rows, which would look like a saving.
    ops = full.total_score if full.valid else None
    return {
        "passed": not any(components.values()),
        "ops": ops,
        "parent_ops": before.total_score,
        "delta_ops": None if ops is None else ops - before.total_score,
        "max_peak_registers": max((r.peak_live_regs for r in full.per_puzzle.values()), default=0),
        "components": components,
        "candidate_sha256": sha(candidate),
        "parent_sha256": sha(parent),
        "improved": improved,
        "regressions": regressions,
        "changed_without_saving": ties,
        "lineage_violations": violations,
        "verifier_errors": full.errors[:20],
    }


def load_public(path) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        program = row["program"]
        out.setdefault(row["id"], []).append(program if isinstance(program, str) else json.dumps(program))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--puzzles", type=Path, default=Path("data/puzzles.csv"))
    ap.add_argument("--parent", type=Path, required=True)
    ap.add_argument("--candidate", type=Path, required=True)
    ap.add_argument("--lineage", type=Path)
    ap.add_argument("--public-corpus", type=Path)
    ap.add_argument("--clean-input", action="append", default=[], metavar="SHA256")
    ap.add_argument("--require-cleanroom", action="store_true", help="reject changed rows with any other label")
    ap.add_argument("--out", type=Path, help="also write the JSON report here")
    args = ap.parse_args(argv)
    try:
        report = evaluate(
            args.puzzles, args.parent.read_bytes(), args.candidate.read_bytes(),
            args.lineage.read_bytes() if args.lineage else None,
            load_public(args.public_corpus) if args.public_corpus else None,
            args.clean_input, args.require_cleanroom,
        )
        code = 0 if report["passed"] else 1
    except (GateError, OSError, KeyError, ValueError) as exc:
        report, code = {"passed": False, "error": f"{type(exc).__name__}: {exc}"}, 2
    text = json.dumps(report, indent=2)
    if args.out:
        args.out.write_text(text + "\n", encoding="utf-8")
    print(text)
    return code


if __name__ == "__main__":
    sys.exit(main())
