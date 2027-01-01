"""Clean-room single-helper arithmetic substitution and instruction-slide scheduler.

Given a valid program with a recomputed (duplicate) value, removes the duplicate
computation, searches single-helper arithmetic substitutions that localize any
residual register-pressure spike above the register cap, and evaluates single-
instruction slides across the spike (on CPU or via the `slides_gpu` CUDA kernel)
to pack the shortened SSA graph back within the register cap.
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import tempfile
from collections import defaultdict
from itertools import product
from math import isqrt
from pathlib import Path
from typing import Iterator, Sequence

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.verifier import Puzzle, load_puzzles, serialize_program, verify_program  # noqa: E402

SsaIns = tuple[str, int, int]


def calc_op(op: str, x: int, y: int, value_limit: int) -> int:
    if op == "+":
        z = x + y
    elif op == "-":
        if x <= y:
            raise ValueError(f"Invalid subtraction: {x} - {y}")
        z = x - y
    elif op == "*":
        z = x * y
    elif op == "/":
        if y <= 0 or (x % y) != 0:
            raise ValueError(f"Invalid division: {x} / {y}")
        z = x // y
    else:
        raise ValueError(f"Unknown op: {op!r}")
    if z < 1 or z > value_limit:
        raise ValueError(f"Value out of bounds: {z}")
    return z


def walk_ssa(
    starting_values: Sequence[int],
    program: Sequence[Sequence],
    value_limit: int,
    registers: int = 48,
) -> tuple[list[int], list[SsaIns]]:
    """Convert a physical-register program to SSA values and (op, a, b) instructions."""
    values = [int(x) for x in starting_values]
    reg_map = {j: j for j in range(len(values))}
    ins: list[SsaIns] = []
    for op, i, j, d in program:
        if not (0 <= i < registers and 0 <= j < registers and 0 <= d < registers):
            raise ValueError(f"Register out of range: {(op, i, j, d)}")
        if i not in reg_map or j not in reg_map:
            raise ValueError(f"Undefined operand register in {(op, i, j, d)}")
        a, b = reg_map[i], reg_map[j]
        reg_map[d] = len(values)
        values.append(calc_op(op, values[a], values[b], value_limit))
        ins.append((op, a, b))
    return values, ins


def liveness_profile(n_starts: int, instructions: Sequence[SsaIns]) -> list[int]:
    """Exact backward-liveness register pressure at every instruction step."""
    live: set[int] = set()
    profile: list[int] = []
    for j in range(len(instructions) - 1, -1, -1):
        _, a, b = instructions[j]
        live.discard(j + n_starts)
        post = 1 + len(live)
        live.add(a)
        live.add(b)
        profile.append(max(len(live), post))
    profile.reverse()
    return profile


def drop_duplicate_node(
    instructions: Sequence[SsaIns],
    n_starts: int,
    remove_idx: int,
    reuse_idx: int,
) -> list[SsaIns]:
    """Delete SSA node `remove_idx` (>= n_starts) and redirect its readers to `reuse_idx` (< remove_idx)."""
    if reuse_idx >= remove_idx or remove_idx < n_starts:
        raise ValueError(f"Invalid duplicate drop: remove={remove_idx}, reuse={reuse_idx}")

    def remap(idx: int) -> int:
        if idx == remove_idx:
            return reuse_idx
        return idx - 1 if idx > remove_idx else idx

    return [
        (op, remap(a), remap(b))
        for node_id, (op, a, b) in enumerate(instructions, start=n_starts)
        if node_id != remove_idx
    ]


def _forward_ops(a: int, b: int, values: Sequence[int], value_limit: int) -> Iterator[tuple[int, SsaIns]]:
    x, y = values[a], values[b]
    if x + y <= value_limit:
        yield x + y, ("+", a, b)
    if x * y <= value_limit:
        yield x * y, ("*", a, b)
    if x > y:
        yield x - y, ("-", a, b)
    if y > x:
        yield y - x, ("-", b, a)
    if x % y == 0:
        yield x // y, ("/", a, b)
    if a != b and y % x == 0:
        yield y // x, ("/", b, a)


def _inverse_ops(h: int, j: int, values: Sequence[int], value_limit: int) -> Iterator[tuple[int, SsaIns]]:
    z = values[j]
    for i in range(j):
        if i == h:
            continue
        a = values[i]
        if z > a:
            yield z - a, ("+", h, i)
        if a + z <= value_limit:
            yield a + z, ("-", h, i)
        if a > z:
            yield a - z, ("-", i, h)
        if z % a == 0:
            yield z // a, ("*", h, i)
        if a * z <= value_limit:
            yield a * z, ("/", h, i)
        if a % z == 0:
            yield a // z, ("/", i, h)
    if z % 2 == 0:
        yield z // 2, ("+", h, h)
    root = isqrt(z)
    if root * root == z:
        yield root, ("*", h, h)


def find_single_helper_substitutions(
    starting_values: Sequence[int],
    targets: set[int],
    value_limit: int,
    values: Sequence[int],
    instructions: Sequence[SsaIns],
) -> Iterator[tuple[int, int, dict[int, tuple[SsaIns, ...]]]]:
    """Find every non-target helper node h replaceable by a fresh 1-op value x with 1-op consumer rewrites."""
    n = len(starting_values)
    pairs: dict[int, list[SsaIns]] = defaultdict(list)
    uses: dict[int, list[int]] = defaultdict(list)
    for j, (_, a, b) in enumerate(instructions, start=n):
        uses[a].append(j)
        if b != a:
            uses[b].append(j)
    orig = set(values)
    for h in range(1, len(values)):
        for a in range(h):
            for x, op in _forward_ops(a, h - 1, values, value_limit):
                if x not in orig:
                    pairs[x].append(op)
        if h < n or values[h] in targets or not uses[h]:
            continue
        valid: dict[int, dict[int, list[SsaIns]]] = {}
        for k, j in enumerate(uses[h]):
            found: dict[int, list[SsaIns]] = defaultdict(list)
            for x, op in _inverse_ops(h, j, values, value_limit):
                if x in pairs if k == 0 else x in valid:
                    found[x].append(op)
            valid = {x: {**valid.get(x, {}), j: li} for x, li in found.items()}
            if not valid:
                break
        for x, children in valid.items():
            menu = {h: tuple(pairs[x]), **{j: tuple(li) for j, li in children.items()}}
            yield h, x, menu


def iter_single_helper_variants(
    starting_values: Sequence[int],
    targets: set[int],
    value_limit: int,
    values: Sequence[int],
    instructions: Sequence[SsaIns],
) -> Iterator[tuple[int, int, list[int], list[SsaIns]]]:
    """Yield (helper_node, new_value, new_values, new_instructions) for each single-helper substitution."""
    n = len(starting_values)
    for h, x, menu in find_single_helper_substitutions(
        starting_values, targets, value_limit, values, instructions
    ):
        keys = list(menu.keys())
        for choice in product(*(menu[k] for k in keys)):
            new_vals = list(values)
            new_vals[h] = x
            new_ins = list(instructions)
            for node_id, op in zip(keys, choice):
                new_ins[node_id - n] = op
            yield h, x, new_vals, new_ins


def apply_slide(
    values: Sequence[int],
    instructions: Sequence[SsaIns],
    n_starts: int,
    src: int,
    dst: int,
) -> tuple[list[int], list[SsaIns]] | None:
    """Move instruction `src` to index `dst` (preserving relative order of all others); None if illegal."""
    m = len(instructions)
    order = list(range(m))
    item = order.pop(src)
    order.insert(dst, item)

    new_id = {i: i for i in range(n_starts)}
    for new_pos, old_pos in enumerate(order):
        new_id[n_starts + old_pos] = n_starts + new_pos

    new_ins: list[SsaIns] = []
    for new_pos, old_pos in enumerate(order):
        op, a, b = instructions[old_pos]
        na, nb = new_id[a], new_id[b]
        if na >= n_starts + new_pos or nb >= n_starts + new_pos:
            return None
        new_ins.append((op, na, nb))

    new_vals = list(values[:n_starts]) + [values[n_starts + old_pos] for old_pos in order]
    return new_vals, new_ins


def search_slides_cpu(
    n_starts: int,
    instructions: Sequence[SsaIns],
    spike: int,
    cap: int,
) -> list[tuple[int, int, int]]:
    """Return all dependency-legal (src, dst, peak) slides touching `spike` with peak <= cap."""
    m = len(instructions)
    dummy_vals = list(range(n_starts + m))
    wins: list[tuple[int, int, int]] = []
    for src in range(m):
        for dst in range(m):
            if src == dst or not (min(src, dst) <= spike <= max(src, dst)):
                continue
            slid = apply_slide(dummy_vals, instructions, n_starts, src, dst)
            if slid is None:
                continue
            peak = max(liveness_profile(n_starts, slid[1]))
            if peak <= cap:
                wins.append((src, dst, peak))
    return wins


def search_slides_binary(
    binary_path: Path,
    arms: Sequence[tuple[int, Sequence[SsaIns], int, int]],
    *,
    use_cpu: bool = False,
    gpu_index: int = 0,
    verify: bool = True,
) -> list[list[tuple[int, int, int]]]:
    """Run compiled `slides_gpu` or `slides_cpu` on a batch of (n_starts, ins, spike, cap) arms."""
    with tempfile.TemporaryDirectory() as td:
        in_path = Path(td) / "arms.in"
        out_path = Path(td) / "arms.out"
        lines = [str(len(arms))]
        for n_starts, ins, spike, cap in arms:
            lines.append(f"{n_starts} {len(ins)} {spike} {cap}")
            for _, a, b in ins:
                lines.append(f"{a} {b}")
        in_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

        cmd = [str(binary_path)]
        if use_cpu:
            cmd.append("--cpu")
        else:
            cmd.extend(["--gpu", str(gpu_index)])
        if not verify:
            cmd.append("--no-verify")
        cmd.extend([str(in_path), str(out_path)])
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"slides binary failed (rc={proc.returncode}): {proc.stderr or proc.stdout}")

        wins_by_arm: list[list[tuple[int, int, int]]] = [[] for _ in arms]
        for line in out_path.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) == 5 and parts[1] == "win":
                wins_by_arm[int(parts[0])].append((int(parts[2]), int(parts[3]), int(parts[4])))
        return wins_by_arm


def allocate_registers(
    starting_values: Sequence[int],
    targets: set[int],
    value_limit: int,
    values: Sequence[int],
    instructions: Sequence[SsaIns],
    reg_cap: int = 48,
) -> list[list]:
    """Exact minimum-register allocation for a fixed SSA order with peak <= reg_cap."""
    n = len(starting_values)
    last_use: dict[int, int] = {}
    for j, (_, a, b) in enumerate(instructions, start=n):
        last_use[a] = j
        last_use[b] = j

    reg = {i: i for i in range(n) if i in last_use}
    program: list[list] = []
    for j, (op, a, b) in enumerate(instructions, start=n):
        ri, rk = reg[a], reg[b]
        for u in {a, b}:
            if last_use[u] == j:
                del reg[u]
        used = set(reg.values())
        dst = next((r for r in range(reg_cap) if r not in used), None)
        if dst is None:
            raise ValueError(f"Register cap {reg_cap} exceeded at step {j - n}")
        if j in last_use:
            reg[j] = dst
        program.append([op, ri, rk, dst])

    replay_vals, _ = walk_ssa(starting_values, program, value_limit, registers=reg_cap)
    if replay_vals != list(values) or not targets.issubset(set(replay_vals)):
        raise ValueError("Allocated program failed exact SSA value replay")
    return program


def improve_program(
    puzzle: Puzzle,
    program: Sequence[Sequence],
    *,
    binary_path: Path | None = None,
    use_cpu: bool = True,
    gpu_index: int = 0,
    max_over_cap: int = 1,
) -> list[list] | None:
    """Attempt a strict -1 op reduction via duplicate removal, single-helper rewrite, and slide."""
    st = list(puzzle.starting_values)
    targets = set(puzzle.targets)
    lim = puzzle.value_limit
    cap = puzzle.registers
    n = len(st)

    values, instructions = walk_ssa(st, program, lim, registers=cap)
    first_seen: dict[int, int] = {}
    dup_pairs: list[tuple[int, int]] = []
    for idx, val in enumerate(values):
        if val in first_seen:
            if idx >= n:
                dup_pairs.append((idx, first_seen[val]))
        else:
            first_seen[val] = idx

    for remove_idx, reuse_idx in dup_pairs:
        base_vals = values[:remove_idx] + values[remove_idx + 1 :]
        base_ins = drop_duplicate_node(instructions, n, remove_idx, reuse_idx)
        base_prof = liveness_profile(n, base_ins)
        if max(base_prof) <= cap:
            cand = allocate_registers(st, targets, lim, base_vals, base_ins, reg_cap=cap)
            vr = verify_program(puzzle, cand)
            if vr.valid and vr.length < len(program) and vr.peak_live_regs <= cap:
                return cand

        # Collect candidate graphs: base deletion + single-helper variants with localized peak spike.
        candidates: list[tuple[list[int], list[SsaIns], int]] = []
        base_over = [j for j, p in enumerate(base_prof) if p > cap]
        if len(base_over) <= max_over_cap and max(base_prof) <= cap + 1:
            candidates.append((base_vals, base_ins, base_over[0]))

        for _, _, w_vals, w_ins in iter_single_helper_variants(st, targets, lim, base_vals, base_ins):
            prof = liveness_profile(n, w_ins)
            pk = max(prof)
            if pk <= cap:
                cand = allocate_registers(st, targets, lim, w_vals, w_ins, reg_cap=cap)
                vr = verify_program(puzzle, cand)
                if vr.valid and vr.length < len(program) and vr.peak_live_regs <= cap:
                    return cand
            over = [j for j, p in enumerate(prof) if p > cap]
            if pk <= cap + 1 and len(over) <= max_over_cap:
                candidates.append((w_vals, w_ins, over[0]))

        if not candidates:
            continue

        if binary_path is not None and binary_path.exists():
            arms = [(n, c_ins, spike, cap) for _, c_ins, spike in candidates]
            wins_list = search_slides_binary(binary_path, arms, use_cpu=use_cpu, gpu_index=gpu_index)
        else:
            wins_list = [search_slides_cpu(n, c_ins, spike, cap) for _, c_ins, spike in candidates]

        for (c_vals, c_ins, _), wins in zip(candidates, wins_list):
            for src, dst, _ in wins:
                slid = apply_slide(c_vals, c_ins, n, src, dst)
                if slid is None:
                    continue
                cand = allocate_registers(st, targets, lim, slid[0], slid[1], reg_cap=cap)
                vr = verify_program(puzzle, cand)
                if vr.valid and vr.length < len(program) and vr.peak_live_regs <= cap:
                    return cand
    return None


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--puzzles", required=True)
    ap.add_argument("--init", required=True)
    ap.add_argument("--ids", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--binary", default="")
    args = ap.parse_args(argv)

    binary = Path(args.binary) if args.binary else (HERE / ("slides_cpu" if args.cpu else "slides_gpu"))
    if not binary.exists():
        binary = None

    csv.field_size_limit(1 << 24)
    puzzles = load_puzzles(args.puzzles)
    with open(args.init, newline="", encoding="utf-8") as f:
        programs = {r["id"]: json.loads(r["program"]) for r in csv.DictReader(f)}

    with open(args.out, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "program"])
        for pid in args.ids.split(","):
            if not pid:
                continue
            puz = puzzles[pid]
            prog = programs[pid]
            improved = improve_program(puz, prog, binary_path=binary, use_cpu=args.cpu, gpu_index=args.gpu)
            if improved is not None:
                vr = verify_program(puz, improved, compute_diagnostics=True)
                if not vr.valid:
                    raise RuntimeError(f"{pid}: verifier rejected improved program: {vr.error}")
                writer.writerow([pid, serialize_program(improved)])
                f.flush()
                print(json.dumps({"id": pid, "init_len": len(prog), "new_len": vr.length, "peak": vr.peak_live_regs}))
            else:
                print(json.dumps({"id": pid, "init_len": len(prog), "new_len": len(prog), "improved": False}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
