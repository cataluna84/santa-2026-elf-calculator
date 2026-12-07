"""Independent strict replay verifier for Santa 2026 - The Elf Calculator.

Enforces every competition rule:
  1. Initial state: starting_values occupy registers 0..len(starting_values)-1;
     all remaining registers up to `registers - 1` (default 48) are undefined.
  2. Instructions: [op, i, j, d] with op in {'+', '-', '*', '/'} and exact integer
     register indices 0 <= i, j, d < registers. Reads reg[i] and reg[j] BEFORE
     writing reg[d] (self-overwrite allowed). Both reg[i] and reg[j] must be defined.
  3. Arithmetic: exact arbitrary-precision integers; all produced values must satisfy
     1 <= val <= value_limit. Subtraction requires reg[i] > reg[j]. Division requires
     reg[i] % reg[j] == 0.
  4. Target coverage: a target is covered once its exact value appears in any register
     (including initially in starting_values), even if overwritten later.
  5. Limits: <= 4,096 instructions per puzzle, <= 131,072 UTF-8 bytes per CSV program
     cell, exact CSV header `id,program` (2 columns), exact scored IDs with zero
     partial credit.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

MAX_INSTRUCTIONS = 4096
MAX_PROGRAM_BYTES = 131072
DEFAULT_REGISTERS = 48
VALID_OPS = frozenset(("+", "-", "*", "/"))


@dataclass(frozen=True)
class Puzzle:
    id: str
    starting_values: tuple[int, ...]
    targets: tuple[int, ...]
    value_limit: int
    registers: int = DEFAULT_REGISTERS
    family: str | None = None
    design_tier: str | None = None
    lower_bound: int | None = None

    @property
    def missing_targets_lb(self) -> int:
        return len(set(self.targets) - set(self.starting_values))


@dataclass
class VerifyResult:
    valid: bool
    puzzle_id: str
    length: int = 0
    byte_length: int = 0
    error: str | None = None
    error_step: int | None = None
    targets_total: int = 0
    targets_covered: int = 0
    missing_targets_lb: int = 0
    peak_live_regs: int = 0
    distinct_regs_used: int = 0
    regs_defined_total: int = 0
    max_reg_index: int = -1
    max_value_seen: int = 0
    max_value_ratio: float = 0.0
    op_counts: dict[str, int] = field(
        default_factory=lambda: {"+": 0, "-": 0, "*": 0, "/": 0}
    )
    dead_non_target_ops: int = 0
    peak_live_at_cap: bool = False
    regs_defined_at_cap: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "valid": self.valid,
            "puzzle_id": self.puzzle_id,
            "length": self.length,
            "byte_length": self.byte_length,
            "error": self.error,
            "error_step": self.error_step,
            "targets_total": self.targets_total,
            "targets_covered": self.targets_covered,
            "missing_targets_lb": self.missing_targets_lb,
            "peak_live_regs": self.peak_live_regs,
            "distinct_regs_used": self.distinct_regs_used,
            "regs_defined_total": self.regs_defined_total,
            "max_reg_index": self.max_reg_index,
            "max_value_seen": self.max_value_seen,
            "max_value_ratio": self.max_value_ratio,
            "op_counts": dict(self.op_counts),
            "dead_non_target_ops": self.dead_non_target_ops,
            "peak_live_at_cap": self.peak_live_at_cap,
            "regs_defined_at_cap": self.regs_defined_at_cap,
        }


@dataclass
class SubmissionVerifyResult:
    valid: bool
    total_score: int
    valid_count: int
    expected_count: int
    total_targets: int
    total_missing_lb: int
    max_program_length: int
    max_program_bytes: int
    peak_live_at_cap_count: int
    regs_defined_at_cap_count: int
    errors: list[str]
    per_puzzle: dict[str, VerifyResult]

    def to_summary_dict(self) -> dict[str, Any]:
        ops_per_target = (
            self.total_score / self.total_targets if self.total_targets > 0 else 0.0
        )
        ops_per_missing = (
            self.total_score / self.total_missing_lb
            if self.total_missing_lb > 0
            else 0.0
        )
        return {
            "valid": self.valid,
            "total_score": self.total_score,
            "valid_count": self.valid_count,
            "expected_count": self.expected_count,
            "total_targets": self.total_targets,
            "total_missing_lb": self.total_missing_lb,
            "ops_per_target": round(ops_per_target, 6),
            "ops_per_missing_target": round(ops_per_missing, 6),
            "max_program_length": self.max_program_length,
            "max_program_bytes": self.max_program_bytes,
            "peak_live_at_cap_count": self.peak_live_at_cap_count,
            "regs_defined_at_cap_count": self.regs_defined_at_cap_count,
            "error_count": len(self.errors),
            "errors_preview": self.errors[:20],
        }


def _is_exact_int(x: Any) -> bool:
    return type(x) is int


def serialize_program(program: Sequence[Sequence[Any]]) -> str:
    """Serialize a program into canonical compact JSON."""
    return json.dumps(program, separators=(",", ":"))


def load_puzzles(csv_path: str | Path) -> dict[str, Puzzle]:
    """Load puzzles from puzzles.csv or practice_puzzles.csv preserving row order."""
    puzzles: dict[str, Puzzle] = {}
    with open(csv_path, mode="r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError(f"Empty CSV: {csv_path}")
        required = {"id", "starting_values", "targets", "value_limit", "registers"}
        missing = required - set(reader.fieldnames)
        if missing:
            raise ValueError(f"Missing required columns {sorted(missing)} in {csv_path}")
        for row in reader:
            pid = row["id"]
            if pid in puzzles:
                raise ValueError(f"Duplicate puzzle id {pid} in {csv_path}")
            sv = tuple(int(v) for v in json.loads(row["starting_values"]))
            tg = tuple(int(v) for v in json.loads(row["targets"]))
            vl = int(row["value_limit"])
            rg = int(row["registers"])
            fam = row.get("family") or None
            tier = row.get("design_tier") or None
            lb = int(row["lower_bound"]) if row.get("lower_bound") else None
            puzzles[pid] = Puzzle(
                id=pid,
                starting_values=sv,
                targets=tg,
                value_limit=vl,
                registers=rg,
                family=fam,
                design_tier=tier,
                lower_bound=lb,
            )
    return puzzles


def _compute_liveness_diagnostics(
    program: Sequence[Sequence[Any]],
    n_starts: int,
    target_set: set[int],
    step_values: list[int],
    newly_covered_step: list[bool],
) -> tuple[int, int, int, int]:
    """Compute exact register-pressure diagnostics via backward liveness analysis.

    Returns (peak_live_regs, distinct_regs_used, max_reg_index, dead_non_target_ops).
    At step t with instruction [op, i, j, d]:
      live_before[t] = (live_after[t] - {d}) | {i, j}
      Registers simultaneously required across step t:
        max(|live_before[t]|, |live_after[t] | {d}|)
      because i, j are read before d is written (so d may alias a dying source
      register), whereas d must not clobber any register in live_after[t] - {d}.
    """
    n_ops = len(program)
    if n_ops == 0:
        max_idx = n_starts - 1 if n_starts > 0 else -1
        return 0, 0, max_idx, 0

    live_after: set[int] = set()
    peak_live = 0
    touched: set[int] = set()
    max_reg_idx = -1
    dead_non_target = 0

    for t in range(n_ops - 1, -1, -1):
        _, i, j, d = program[t]
        touched.add(i)
        touched.add(j)
        touched.add(d)
        if i > max_reg_idx:
            max_reg_idx = i
        if j > max_reg_idx:
            max_reg_idx = j
        if d > max_reg_idx:
            max_reg_idx = d

        is_d_read_later = d in live_after
        if not is_d_read_later and not newly_covered_step[t]:
            dead_non_target += 1

        # Active slots at write of step t: surviving registers union destination d
        write_width = len(live_after) if is_d_read_later else (len(live_after) + 1)
        if write_width > peak_live:
            peak_live = write_width

        # Backward transfer to live_before[t]
        if is_d_read_later:
            live_after.remove(d)
        live_after.add(i)
        live_after.add(j)

        if len(live_after) > peak_live:
            peak_live = len(live_after)

    return peak_live, len(touched), max_reg_idx, dead_non_target


def verify_program(
    puzzle: Puzzle,
    program: Any,
    *,
    program_json: str | None = None,
    compute_diagnostics: bool = True,
) -> VerifyResult:
    """Strictly replay and verify a single program against a Puzzle."""
    target_set = set(puzzle.targets)
    missing_lb = len(target_set - set(puzzle.starting_values))
    num_regs = puzzle.registers
    value_limit = puzzle.value_limit

    base = VerifyResult(
        valid=False,
        puzzle_id=puzzle.id,
        targets_total=len(target_set),
        missing_targets_lb=missing_lb,
    )

    # Validate puzzle invariants
    if num_regs <= 0:
        base.error = f"Invalid puzzle register count: {num_regs}"
        return base
    if len(puzzle.starting_values) > num_regs:
        base.error = (
            f"starting_values length {len(puzzle.starting_values)} exceeds registers {num_regs}"
        )
        return base
    if value_limit < 1:
        base.error = f"Invalid puzzle value_limit: {value_limit}"
        return base

    # Parse JSON string if program was supplied as raw JSON string
    if isinstance(program, str):
        program_json = program
        raw_bytes = len(program_json.encode("utf-8"))
        base.byte_length = raw_bytes
        if raw_bytes > MAX_PROGRAM_BYTES:
            base.error = (
                f"Program JSON exceeds {MAX_PROGRAM_BYTES} UTF-8 bytes ({raw_bytes} bytes)"
            )
            return base
        try:
            program = json.loads(program_json)
        except json.JSONDecodeError as exc:
            base.error = f"Invalid JSON in program: {exc}"
            return base
    elif program_json is not None:
        raw_bytes = len(program_json.encode("utf-8"))
        base.byte_length = raw_bytes
        if raw_bytes > MAX_PROGRAM_BYTES:
            base.error = (
                f"Program JSON exceeds {MAX_PROGRAM_BYTES} UTF-8 bytes ({raw_bytes} bytes)"
            )
            return base

    if type(program) is not list:
        base.error = f"Program must be a JSON list, got {type(program).__name__}"
        return base

    n_ops = len(program)
    base.length = n_ops
    if n_ops > MAX_INSTRUCTIONS:
        base.error = f"Program length {n_ops} exceeds limit {MAX_INSTRUCTIONS}"
        return base

    if program_json is None:
        # Check serialized UTF-8 byte length on canonical encoding
        try:
            encoded = serialize_program(program).encode("utf-8")
        except TypeError as exc:
            base.error = f"Program not JSON serializable: {exc}"
            return base
        base.byte_length = len(encoded)
        if base.byte_length > MAX_PROGRAM_BYTES:
            base.error = (
                f"Serialized program exceeds {MAX_PROGRAM_BYTES} UTF-8 bytes "
                f"({base.byte_length} bytes)"
            )
            return base

    # Initialize machine state
    regs: list[int | None] = [None] * num_regs
    defined_mask = [False] * num_regs
    defined_count = 0
    max_val_seen = 0
    covered: set[int] = set()

    for idx, v in enumerate(puzzle.starting_values):
        if not _is_exact_int(v) or v < 1 or v > value_limit:
            base.error = f"Invalid starting value at register {idx}: {v}"
            return base
        regs[idx] = v
        defined_mask[idx] = True
        defined_count += 1
        if v > max_val_seen:
            max_val_seen = v
        if v in target_set:
            covered.add(v)

    op_counts = {"+": 0, "-": 0, "*": 0, "/": 0}
    step_values: list[int] = []
    newly_covered_step: list[bool] = []

    for step, inst in enumerate(program):
        if type(inst) is not list or len(inst) != 4:
            base.error = f"Step {step}: instruction must be a 4-element list, got {inst!r}"
            base.error_step = step
            return base

        op, i, j, d = inst
        if type(op) is not str or op not in VALID_OPS:
            base.error = f"Step {step}: invalid op {op!r}"
            base.error_step = step
            return base
        if not (_is_exact_int(i) and _is_exact_int(j) and _is_exact_int(d)):
            base.error = (
                f"Step {step}: register indices must be exact ints, got ({i!r}, {j!r}, {d!r})"
            )
            base.error_step = step
            return base
        if not (0 <= i < num_regs and 0 <= j < num_regs and 0 <= d < num_regs):
            base.error = (
                f"Step {step}: register index out of bounds 0..{num_regs - 1}: "
                f"({i}, {j}, {d})"
            )
            base.error_step = step
            return base

        # Read both source registers BEFORE writing destination register
        a = regs[i]
        b = regs[j]
        if a is None:
            base.error = f"Step {step}: source register i={i} is undefined"
            base.error_step = step
            return base
        if b is None:
            base.error = f"Step {step}: source register j={j} is undefined"
            base.error_step = step
            return base

        if op == "+":
            val = a + b
        elif op == "-":
            if a <= b:
                base.error = (
                    f"Step {step}: subtraction requires reg[{i}] > reg[{j}] "
                    f"(got {a} - {b})"
                )
                base.error_step = step
                return base
            val = a - b
        elif op == "*":
            val = a * b
        else:  # op == "/"
            if b <= 0 or a % b != 0:
                base.error = (
                    f"Step {step}: division requires exact divisibility reg[{i}] % reg[{j}] == 0 "
                    f"(got {a} / {b})"
                )
                base.error_step = step
                return base
            val = a // b

        if val < 1 or val > value_limit:
            base.error = (
                f"Step {step}: value {val} out of bounds [1, {value_limit}] "
                f"(from {a} {op} {b})"
            )
            base.error_step = step
            return base

        regs[d] = val
        if not defined_mask[d]:
            defined_mask[d] = True
            defined_count += 1
        if val > max_val_seen:
            max_val_seen = val
        op_counts[op] += 1

        is_new_target = False
        if val in target_set and val not in covered:
            covered.add(val)
            is_new_target = True

        if compute_diagnostics:
            step_values.append(val)
            newly_covered_step.append(is_new_target)

    base.targets_covered = len(covered)
    base.regs_defined_total = defined_count
    base.max_value_seen = max_val_seen
    base.max_value_ratio = max_val_seen / value_limit
    base.op_counts = op_counts

    if len(covered) != len(target_set):
        uncovered = sorted(target_set - covered)
        preview = uncovered[:5]
        base.error = (
            f"Uncovered targets: {len(uncovered)} of {len(target_set)} missing "
            f"(first few: {preview})"
        )
        return base

    if compute_diagnostics:
        peak_live, distinct_used, max_idx, dead_non_t = _compute_liveness_diagnostics(
            program,
            len(puzzle.starting_values),
            target_set,
            step_values,
            newly_covered_step,
        )
        base.peak_live_regs = peak_live
        base.distinct_regs_used = distinct_used
        base.max_reg_index = max_idx
        base.dead_non_target_ops = dead_non_t
        base.peak_live_at_cap = peak_live >= num_regs
        base.regs_defined_at_cap = defined_count >= num_regs

    base.valid = True
    return base


def verify_submission_csv(
    submission_csv: str | Path,
    puzzles_csv: str | Path,
    *,
    require_all_ids: bool = True,
    compute_diagnostics: bool = True,
) -> SubmissionVerifyResult:
    """Strictly verify a submission CSV against a puzzles CSV.

    Enforces:
      - Exact header `id,program` (2 columns)
      - Exact 2 fields per row
      - No duplicate IDs, no unknown IDs, and (if require_all_ids) every puzzle ID covered
      - Every row passes verify_program() including UTF-8 byte limit <= 131,072
      - Zero partial credit: valid is True iff zero errors and all expected IDs valid
    """
    puzzles = load_puzzles(puzzles_csv)
    expected_ids = set(puzzles.keys())

    # Raise field size limit so oversized program cells are cleanly caught and reported
    prev_limit = csv.field_size_limit()
    csv.field_size_limit(max(prev_limit, 16 * 1024 * 1024))

    errors: list[str] = []
    per_puzzle: dict[str, VerifyResult] = {}
    seen_ids: set[str] = set()

    try:
        with open(submission_csv, mode="r", newline="", encoding="utf-8") as f:
            reader = csv.reader(f)
            try:
                header = next(reader)
            except StopIteration:
                errors.append(f"Submission CSV is empty: {submission_csv}")
                header = None

            if header is not None and header != ["id", "program"]:
                errors.append(
                    f"CSV header must be exactly ['id', 'program'], got {header!r}"
                )

            for line_no, row in enumerate(reader, start=2):
                if len(row) != 2:
                    errors.append(
                        f"Line {line_no}: expected exactly 2 CSV columns, got {len(row)}"
                    )
                    continue
                pid, prog_str = row
                if pid in seen_ids:
                    errors.append(f"Line {line_no}: duplicate puzzle id {pid!r}")
                    continue
                seen_ids.add(pid)

                puzzle = puzzles.get(pid)
                if puzzle is None:
                    errors.append(f"Line {line_no}: unknown puzzle id {pid!r}")
                    continue

                res = verify_program(
                    puzzle,
                    prog_str,
                    program_json=prog_str,
                    compute_diagnostics=compute_diagnostics,
                )
                per_puzzle[pid] = res
                if not res.valid:
                    errors.append(f"{pid}: {res.error}")
    except UnicodeDecodeError as exc:
        errors.append(f"Submission CSV is not valid UTF-8: {exc}")
    except csv.Error as exc:
        errors.append(f"CSV parsing error: {exc}")
    finally:
        csv.field_size_limit(prev_limit)

    if require_all_ids:
        missing_ids = sorted(expected_ids - seen_ids)
        if missing_ids:
            errors.append(
                f"Missing {len(missing_ids)} puzzle IDs (first few: {missing_ids[:10]})"
            )

    valid_count = sum(1 for r in per_puzzle.values() if r.valid)
    total_score = sum(r.length for r in per_puzzle.values() if r.valid)
    max_len = max((r.length for r in per_puzzle.values()), default=0)
    max_bytes = max((r.byte_length for r in per_puzzle.values()), default=0)
    peak_live_cap = sum(
        1 for r in per_puzzle.values() if r.valid and r.peak_live_at_cap
    )
    regs_def_cap = sum(
        1 for r in per_puzzle.values() if r.valid and r.regs_defined_at_cap
    )

    expected_count = len(expected_ids) if require_all_ids else len(per_puzzle)
    total_targets = sum(len(set(puzzles[pid].targets)) for pid in (expected_ids if require_all_ids else per_puzzle))
    total_missing_lb = sum(puzzles[pid].missing_targets_lb for pid in (expected_ids if require_all_ids else per_puzzle))

    all_valid = (len(errors) == 0) and (valid_count == expected_count)
    return SubmissionVerifyResult(
        valid=all_valid,
        total_score=total_score,
        valid_count=valid_count,
        expected_count=expected_count,
        total_targets=total_targets,
        total_missing_lb=total_missing_lb,
        max_program_length=max_len,
        max_program_bytes=max_bytes,
        peak_live_at_cap_count=peak_live_cap,
        regs_defined_at_cap_count=regs_def_cap,
        errors=errors,
        per_puzzle=per_puzzle,
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Strict local replay verifier for Santa 2026 submissions."
    )
    parser.add_argument(
        "--submission",
        required=True,
        help="Path to submission CSV (id,program).",
    )
    parser.add_argument(
        "--puzzles",
        default="data/puzzles.csv",
        help="Path to puzzles CSV (default: data/puzzles.csv).",
    )
    parser.add_argument(
        "--allow-partial",
        action="store_true",
        help="Allow verifying a subset of puzzle IDs instead of requiring all IDs.",
    )
    parser.add_argument(
        "--no-diagnostics",
        action="store_true",
        help="Skip backward liveness diagnostics for slightly faster replay.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON summary.",
    )
    args = parser.parse_args(argv)

    res = verify_submission_csv(
        args.submission,
        args.puzzles,
        require_all_ids=not args.allow_partial,
        compute_diagnostics=not args.no_diagnostics,
    )

    if args.json:
        print(json.dumps(res.to_summary_dict(), indent=2))
    else:
        status = "VALID" if res.valid else "INVALID"
        print(f"Status: {status}")
        print(f"Valid puzzles: {res.valid_count}/{res.expected_count}")
        print(f"Total instruction score: {res.total_score:,}")
        if res.total_targets:
            print(
                f"Ops / target: {res.total_score / res.total_targets:.4f} "
                f"(ops / missing target: {res.total_score / max(res.total_missing_lb, 1):.4f})"
            )
        print(
            f"Max length: {res.max_program_length} / {MAX_INSTRUCTIONS} | "
            f"Max bytes: {res.max_program_bytes:,} / {MAX_PROGRAM_BYTES:,}"
        )
        print(
            f"Register pressure: peak_live==48 on {res.peak_live_at_cap_count} puzzles | "
            f"regs_defined==48 on {res.regs_defined_at_cap_count} puzzles"
        )
        if res.errors:
            print(f"Errors ({len(res.errors)}):")
            for err in res.errors[:20]:
                print(f"  - {err}")

    return 0 if res.valid else 1


if __name__ == "__main__":
    raise SystemExit(main())
