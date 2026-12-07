#!/usr/bin/env python3
"""
Exact OR-Tools CP-SAT Minimum-Register DAG Scheduler & Infeasibility Prover
for Kaggle Santa 2026 ("The Elf Calculator", 48-register machine).

Exact Machine Semantics:
  - Registers 0..R-1 (default R = 48).
  - Initial state: starting_values occupy registers 0..len(starting_values)-1;
    all other registers are undefined.
  - Instruction [op, i, j, d]: reads reg[i] and reg[j] BEFORE writing reg[d].
    - op in {'+', '-', '*', '/'}
    - i, j, d in 0..R-1; reg[i] and reg[j] must already be defined.
    - All values must be positive integers in [1, value_limit].
    - '-' requires a > b; '/' requires a % b == 0.
  - Targets are covered once their exact value appears in any register
    (including initial starting_values, even if overwritten later).

Exact Live-Register Theorem (Half-Open Interval Cumulative Equivalence):
  For any topological order pi = (u_1, ..., u_n) of a DAG with m starting values:
    RegNeed(t) = |PassThrough(t)| + max(1, |DyingAt(t)|)
               = |LiveBefore(t)| + 1[|DyingAt(t)| == 0]
  Defining half-open intervals:
    - I(v) = [pos[v], last_use[v])   for every node v with >= 1 consumer
    - I(u) = [pos[u], pos[u] + 1)    for every pure sink u (0 consumers)
  and letting C(s) = #{v : s in I(v)}, we have the exact identity:
    max(m, max_{s=0..n} C(s)) == max(m, max_{t=1..n} RegNeed(t)) == K(pi).
  This maps 1-to-1 onto OR-Tools CP-SAT's AddCumulative global constraint!
"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Set, Tuple

from ortools.sat.python import cp_model


# ============================================================================
# Core Data Structures & Exact Arithmetic / Replay Verifier
# ============================================================================

@dataclass
class PuzzleSpec:
    starting_values: List[int]
    targets: List[int]
    value_limit: int = 10**18
    num_registers: int = 48


@dataclass
class VerifyResult:
    ok: bool
    max_reg_used: int = -1
    num_instructions: int = 0
    targets_covered: int = 0
    targets_total: int = 0
    json_bytes: int = 0
    error: str = ""


@dataclass
class FixedDag:
    num_nodes: int
    values: List[int]
    is_start: List[bool]
    is_target: List[bool]
    start_node_ids: List[int]
    pred_a: List[int]
    pred_b: List[int]
    op: List[str]
    any_defined_unit: List[bool] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.any_defined_unit:
            self.any_defined_unit = [False] * self.num_nodes


@dataclass
class ValueGraph:
    values: List[int]
    is_start: List[bool]
    is_target: List[bool]
    start_node_ids: List[int]
    target_node_ids: List[int]
    recipes: List[List[Tuple[int, int, str]]]  # recipes[v] = [(a, b, op), ...]
    default_recipe: List[int]
    has_unit_zero_dep: bool = False
    unit_node: int = -1


@dataclass
class CpSatResult:
    status: str                  # "OPTIMAL", "FEASIBLE", "INFEASIBLE", "UNKNOWN", "MODEL_INVALID"
    feasible: bool = False
    proven_optimal: bool = False
    proven_infeasible: bool = False
    verified: bool = False
    peak_registers: int = -1
    lower_bound: int = 0
    num_instructions: int = 0
    elapsed_sec: float = 0.0
    program: List[List] = field(default_factory=list)
    topo_order: List[int] = field(default_factory=list)
    chosen_recipes: Optional[Dict[int, Tuple[int, int, str]]] = None
    error: str = ""


def eval_op(op: str, a: int, b: int, value_limit: int) -> Optional[int]:
    if a <= 0 or b <= 0 or a > value_limit or b > value_limit:
        return None
    if op == "+":
        v = a + b
        return v if 1 <= v <= value_limit else None
    if op == "-":
        return (a - b) if a > b else None
    if op == "*":
        v = a * b
        return v if 1 <= v <= value_limit else None
    if op == "/":
        return (a // b) if (b > 0 and a % b == 0) else None
    return None


def verify_program(
    spec: PuzzleSpec,
    program: Sequence[Sequence],
    max_registers: Optional[int] = None,
    check_competition_limits: bool = True,
) -> VerifyResult:
    R = spec.num_registers if max_registers is None else max_registers
    target_set = set(spec.targets)
    vr = VerifyResult(ok=False, num_instructions=len(program), targets_total=len(target_set))

    if R <= 0:
        vr.error = "num_registers must be positive"
        return vr
    if len(spec.starting_values) > R:
        vr.error = "starting_values exceeds num_registers"
        return vr
    if check_competition_limits and len(program) > 4096:
        vr.error = "program exceeds 4096 instructions"
        return vr
    if check_competition_limits:
        js = json.dumps(program, separators=(",", ":")).encode("utf-8")
        vr.json_bytes = len(js)
        if vr.json_bytes > 131072:
            vr.error = "program JSON exceeds 131072 UTF-8 bytes"
            return vr

    regs: List[Optional[int]] = [None] * R
    covered: Set[int] = set()
    for k, v in enumerate(spec.starting_values):
        if v <= 0 or v > spec.value_limit:
            vr.error = f"invalid starting value {v} at {k}"
            return vr
        regs[k] = int(v)
        vr.max_reg_used = max(vr.max_reg_used, k)
        if v in target_set:
            covered.add(v)

    for step, ins in enumerate(program):
        if len(ins) != 4:
            vr.error = f"malformed instruction at step {step}"
            return vr
        op, i, j, d = ins[0], int(ins[1]), int(ins[2]), int(ins[3])
        if not (0 <= i < R and 0 <= j < R and 0 <= d < R):
            vr.error = f"register out of bounds at step {step}: {ins}"
            return vr
        a, b = regs[i], regs[j]
        if a is None or b is None:
            vr.error = f"undefined register read at step {step}: {ins}"
            return vr
        out = eval_op(op, a, b, spec.value_limit)
        if out is None:
            vr.error = f"illegal arithmetic at step {step}: {a} {op} {b}"
            return vr
        regs[d] = out
        vr.max_reg_used = max(vr.max_reg_used, i, j, d)
        if out in target_set:
            covered.add(out)

    vr.targets_covered = len(covered)
    if vr.targets_covered != vr.targets_total:
        vr.error = f"uncovered targets: {vr.targets_total - vr.targets_covered}"
        return vr
    vr.ok = True
    return vr


# ============================================================================
# Program Lifting, Cross-Recipe Discovery, and Exact Register Allocation
# ============================================================================

def lift_program_to_fixed_dag(spec: PuzzleSpec, program: Sequence[Sequence]) -> FixedDag:
    R = max(spec.num_registers, 256)
    regs: List[Optional[int]] = [None] * R
    reg_node: List[int] = [-1] * R
    target_set = set(spec.targets)
    start_val_to_node: Dict[int, int] = {}

    values: List[int] = []
    is_start: List[bool] = []
    is_target: List[bool] = []
    start_node_ids: List[int] = []
    pred_a: List[int] = []
    pred_b: List[int] = []
    ops: List[str] = []
    any_unit: List[bool] = []

    for k, v in enumerate(spec.starting_values):
        v = int(v)
        if v in start_val_to_node:
            nid = start_val_to_node[v]
        else:
            nid = len(values)
            start_val_to_node[v] = nid
            values.append(v)
            is_start.append(True)
            is_target.append(v in target_set)
            pred_a.append(-1)
            pred_b.append(-1)
            ops.append("+")
            any_unit.append(False)
        start_node_ids.append(nid)
        regs[k] = v
        reg_node[k] = nid

    covered = {v for v, t in zip(values, is_target) if t}
    for step, ins in enumerate(program):
        op, i, j, d = ins[0], int(ins[1]), int(ins[2]), int(ins[3])
        if regs[i] is None or regs[j] is None:
            raise ValueError(f"undefined register at step {step}")
        out = eval_op(op, regs[i], regs[j], spec.value_limit)
        if out is None:
            raise ValueError(f"illegal op at step {step}")
        nid = len(values)
        values.append(out)
        is_start.append(False)
        mark_t = (out in target_set) and (out not in covered)
        if mark_t:
            covered.add(out)
        is_target.append(mark_t)
        pred_a.append(reg_node[i])
        pred_b.append(reg_node[j])
        ops.append(op)
        any_unit.append(False)
        regs[d] = out
        reg_node[d] = nid

    return FixedDag(
        num_nodes=len(values),
        values=values,
        is_start=is_start,
        is_target=is_target,
        start_node_ids=start_node_ids,
        pred_a=pred_a,
        pred_b=pred_b,
        op=ops,
        any_defined_unit=any_unit,
    )


def discover_recipes_inplace(spec: PuzzleSpec, vg: ValueGraph) -> None:
    N = len(vg.values)
    if N == 0:
        return
    val_to_id = {v: i for i, v in enumerate(vg.values)}
    sorted_pairs = sorted((v, i) for i, v in enumerate(vg.values))
    max_v = sorted_pairs[-1][0]
    cap_v = min(max_v, spec.value_limit)

    saved_def: Dict[int, Tuple[int, int, str]] = {}
    for v in range(N):
        dr = vg.default_recipe[v]
        if 0 <= dr < len(vg.recipes[v]):
            saved_def[v] = vg.recipes[v][dr]
        vg.recipes[v] = []

    rec_sets: List[Set[Tuple[int, int, str]]] = [set() for _ in range(N)]

    def add_rec(out_id: int, a: int, b: int, op: str) -> None:
        if out_id < 0 or vg.is_start[out_id] or out_id == a or out_id == b:
            return
        if op in ("+", "*") and a > b:
            a, b = b, a
        rec_sets[out_id].add((a, b, op))

    for i in range(N):
        x, id_x = sorted_pairs[i]
        # Self-ops
        if x + x <= cap_v:
            out = val_to_id.get(x + x, -1)
            if out >= 0:
                add_rec(out, id_x, id_x, "+")
        if x * x <= cap_v:
            out = val_to_id.get(x * x, -1)
            if out >= 0:
                add_rec(out, id_x, id_x, "*")
        if vg.unit_node >= 0 and id_x != vg.unit_node:
            add_rec(vg.unit_node, id_x, id_x, "/")

        add_ok = True
        mul_ok = True
        for j in range(i + 1, N):
            y, id_y = sorted_pairs[j]
            if add_ok:
                s = x + y
                if s <= cap_v:
                    out = val_to_id.get(s, -1)
                    if out >= 0:
                        add_rec(out, id_x, id_y, "+")
                else:
                    add_ok = False
            # Sub: y - x
            out = val_to_id.get(y - x, -1)
            if out >= 0:
                add_rec(out, id_y, id_x, "-")
            if mul_ok:
                p = x * y
                if p <= cap_v:
                    out = val_to_id.get(p, -1)
                    if out >= 0:
                        add_rec(out, id_x, id_y, "*")
                else:
                    mul_ok = False
            if x > 1 and x <= (y >> 1) and (y % x == 0):
                out = val_to_id.get(y // x, -1)
                if out >= 0:
                    add_rec(out, id_y, id_x, "/")

    for v in range(N):
        rlist = sorted(rec_sets[v])
        vg.recipes[v] = rlist
        if v in saved_def:
            a, b, op = saved_def[v]
            if op in ("+", "*") and a > b:
                a, b = b, a
            cand = (a, b, op)
            if cand in rec_sets[v]:
                vg.default_recipe[v] = rlist.index(cand)
            else:
                rlist.append(cand)
                vg.default_recipe[v] = len(rlist) - 1


def build_value_graph(
    spec: PuzzleSpec,
    value_set: Sequence[int],
    discover_all_recipes: bool = True,
) -> ValueGraph:
    id_map: Dict[int, int] = {}
    values: List[int] = []
    is_start: List[bool] = []
    is_target: List[bool] = []
    start_node_ids: List[int] = []

    def get_or_add(val: int, st: bool) -> int:
        val = int(val)
        if val <= 0 or val > spec.value_limit:
            return -1
        if val in id_map:
            nid = id_map[val]
            if st:
                is_start[nid] = True
            return nid
        nid = len(values)
        id_map[val] = nid
        values.append(val)
        is_start.append(st)
        is_target.append(False)
        return nid

    for sv in spec.starting_values:
        start_node_ids.append(get_or_add(sv, True))
    for v in value_set:
        get_or_add(v, False)

    target_node_ids: List[int] = []
    seen_t: Set[int] = set()
    for tv in spec.targets:
        if int(tv) in id_map:
            nid = id_map[int(tv)]
            is_target[nid] = True
            if nid not in seen_t:
                seen_t.add(nid)
                target_node_ids.append(nid)

    unit_node = id_map.get(1, -1)
    has_unit_zero_dep = (
        unit_node >= 0 and (not is_start[unit_node]) and len(spec.starting_values) > 0
    )

    vg = ValueGraph(
        values=values,
        is_start=is_start,
        is_target=is_target,
        start_node_ids=start_node_ids,
        target_node_ids=target_node_ids,
        recipes=[[] for _ in values],
        default_recipe=[-1] * len(values),
        has_unit_zero_dep=has_unit_zero_dep,
        unit_node=unit_node,
    )
    if discover_all_recipes:
        discover_recipes_inplace(spec, vg)
        _compute_acyclic_default_recipes(vg)
    return vg


def lift_program_to_value_graph(
    spec: PuzzleSpec,
    program: Sequence[Sequence],
    discover_all_recipes: bool = True,
) -> ValueGraph:
    R = max(spec.num_registers, 256)
    regs: List[Optional[int]] = [None] * R
    reg_node: List[int] = [-1] * R
    id_map: Dict[int, int] = {}
    values: List[int] = []
    is_start: List[bool] = []
    is_target: List[bool] = []
    start_node_ids: List[int] = []
    recipes: List[List[Tuple[int, int, str]]] = []
    default_recipe: List[int] = []

    def get_or_add(val: int, st: bool) -> int:
        val = int(val)
        if val in id_map:
            nid = id_map[val]
            if st:
                is_start[nid] = True
            return nid
        nid = len(values)
        id_map[val] = nid
        values.append(val)
        is_start.append(st)
        is_target.append(False)
        recipes.append([])
        default_recipe.append(-1)
        return nid

    for k, v in enumerate(spec.starting_values):
        nid = get_or_add(v, True)
        start_node_ids.append(nid)
        regs[k] = int(v)
        reg_node[k] = nid

    for step, ins in enumerate(program):
        op, i, j, d = ins[0], int(ins[1]), int(ins[2]), int(ins[3])
        if regs[i] is None or regs[j] is None:
            raise ValueError(f"undefined register at step {step}")
        out = eval_op(op, regs[i], regs[j], spec.value_limit)
        if out is None:
            raise ValueError(f"illegal op at step {step}")
        a_id, b_id = reg_node[i], reg_node[j]
        if out not in id_map:
            out_id = get_or_add(out, False)
            ra, rb = (min(a_id, b_id), max(a_id, b_id)) if op in ("+", "*") else (a_id, b_id)
            if out_id != ra and out_id != rb:
                recipes[out_id].append((ra, rb, op))
                default_recipe[out_id] = 0
        else:
            out_id = id_map[out]
        regs[d] = out
        reg_node[d] = out_id

    target_node_ids: List[int] = []
    seen_t: Set[int] = set()
    for tv in spec.targets:
        if int(tv) in id_map:
            nid = id_map[int(tv)]
            is_target[nid] = True
            if nid not in seen_t:
                seen_t.add(nid)
                target_node_ids.append(nid)

    unit_node = id_map.get(1, -1)
    has_unit_zero_dep = (
        unit_node >= 0 and (not is_start[unit_node]) and len(spec.starting_values) > 0
    )

    vg = ValueGraph(
        values=values,
        is_start=is_start,
        is_target=is_target,
        start_node_ids=start_node_ids,
        target_node_ids=target_node_ids,
        recipes=recipes,
        default_recipe=default_recipe,
        has_unit_zero_dep=has_unit_zero_dep,
        unit_node=unit_node,
    )
    if discover_all_recipes:
        discover_recipes_inplace(spec, vg)
    return vg


def _compute_acyclic_default_recipes(vg: ValueGraph) -> bool:
    N = len(vg.values)
    known = [False] * N
    q: deque[int] = deque()
    for v in range(N):
        if vg.is_start[v]:
            known[v] = True
            vg.default_recipe[v] = -1
            q.append(v)
    if vg.has_unit_zero_dep and vg.unit_node >= 0 and not known[vg.unit_node]:
        known[vg.unit_node] = True
        vg.default_recipe[vg.unit_node] = -2
        q.append(vg.unit_node)

    occ: List[List[Tuple[int, int]]] = [[] for _ in range(N)]
    for v in range(N):
        if vg.is_start[v]:
            continue
        for ridx, (a, b, _op) in enumerate(vg.recipes[v]):
            occ[a].append((v, ridx))
            if b != a:
                occ[b].append((v, ridx))

    while q:
        u = q.popleft()
        for v, ridx in occ[u]:
            if known[v]:
                continue
            a, b, _op = vg.recipes[v][ridx]
            if known[a] and known[b]:
                known[v] = True
                vg.default_recipe[v] = ridx
                q.append(v)

    return all(known[t] for t in vg.target_node_ids)


def compute_schedule_peak(dag: FixedDag, order: Sequence[int]) -> int:
    N = dag.num_nodes
    rem = [0] * N
    for u in order:
        if not dag.any_defined_unit[u]:
            a, b = dag.pred_a[u], dag.pred_b[u]
            if a >= 0:
                rem[a] += 1
            if b >= 0 and b != a:
                rem[b] += 1
    live = sum(1 for u in range(N) if dag.is_start[u] and rem[u] > 0)
    peak = max(len(dag.start_node_ids), live)
    for u in order:
        kills = 0
        if not dag.any_defined_unit[u]:
            a, b = dag.pred_a[u], dag.pred_b[u]
            if a >= 0:
                rem[a] -= 1
                if rem[a] == 0:
                    kills += 1
            if b >= 0 and b != a:
                rem[b] -= 1
                if rem[b] == 0:
                    kills += 1
        rn = live + (1 if kills == 0 else 0)
        if rn > peak:
            peak = rn
        live = live - kills + (1 if rem[u] > 0 else 0)
    return peak


def allocate_registers(
    spec: PuzzleSpec,
    dag: FixedDag,
    order: Sequence[int],
    target_registers: int = 48,
    verify: bool = True,
    check_competition_limits: bool = True,
) -> Tuple[int, List[List], bool, str]:
    N = dag.num_nodes
    m = len(dag.start_node_ids)
    rem = [0] * N
    for u in order:
        if not dag.any_defined_unit[u]:
            a, b = dag.pred_a[u], dag.pred_b[u]
            rem[a] += 1
            if b != a:
                rem[b] += 1

    reg_of = [-1] * N
    busy: List[bool] = [False] * max(target_registers, m + 32)
    live = 0
    for k, snode in enumerate(dag.start_node_ids):
        if reg_of[snode] < 0 and rem[snode] > 0:
            reg_of[snode] = k
            busy[k] = True
            live += 1

    peak = max(m, live)
    program: List[List] = []

    for u in order:
        kills = 0
        freed1 = freed2 = -1
        if dag.any_defined_unit[u]:
            ri, rj = 0, 0
        else:
            a, b = dag.pred_a[u], dag.pred_b[u]
            ri, rj = reg_of[a], reg_of[b]
            if ri < 0 or rj < 0:
                return -1, [], False, "topological order violated during register allocation"
            rem[a] -= 1
            if rem[a] == 0:
                busy[ri] = False
                freed1 = ri
                kills += 1
            if b != a:
                rem[b] -= 1
                if rem[b] == 0:
                    busy[rj] = False
                    freed2 = rj
                    kills += 1

        rn = live + (1 if kills == 0 else 0)
        if rn > peak:
            peak = rn

        if freed1 >= 0 and not busy[freed1]:
            d = freed1
        elif freed2 >= 0 and not busy[freed2]:
            d = freed2
        else:
            d = -1
            for r, bflag in enumerate(busy):
                if not bflag:
                    d = r
                    break
            if d < 0:
                d = len(busy)
                busy.extend([False] * 32)

        program.append([dag.op[u], ri, rj, d])
        if rem[u] > 0:
            reg_of[u] = d
            busy[d] = True
            live = live - kills + 1
        else:
            live = live - kills

    if not verify:
        return peak, program, True, ""
    v_regs = target_registers if peak <= target_registers else peak
    vr = verify_program(
        spec,
        program,
        max_registers=v_regs,
        check_competition_limits=(peak <= target_registers and check_competition_limits),
    )
    return peak, program, vr.ok, vr.error


# ============================================================================
# Fast Python Dominance-Cascade Warm-Starter (gives tight UB + CP-SAT Hints)
# ============================================================================

def _active_closure_fixed_dag(dag: FixedDag, prune_dead: bool) -> List[bool]:
    N = dag.num_nodes
    if not prune_dead:
        return [True] * N
    active = [False] * N
    st: List[int] = []
    for u in range(N):
        if dag.is_target[u]:
            active[u] = True
            st.append(u)
    while st:
        u = st.pop()
        if dag.is_start[u] or dag.any_defined_unit[u]:
            continue
        for p in (dag.pred_a[u], dag.pred_b[u]):
            if p >= 0 and not active[p]:
                active[p] = True
                st.append(p)
    for u in range(N):
        if dag.is_start[u]:
            active[u] = True
    return active


def _greedy_warm_start_fixed(dag: FixedDag, active: List[bool]) -> Tuple[List[int], int]:
    N = dag.num_nodes
    children: List[List[int]] = [[] for _ in range(N)]
    in_deg = [0] * N
    out_deg = [0] * N
    for u in range(N):
        if not active[u] or dag.is_start[u] or dag.any_defined_unit[u]:
            continue
        a, b = dag.pred_a[u], dag.pred_b[u]
        children[a].append(u)
        out_deg[a] += 1
        in_deg[u] += 1
        if b != a:
            children[b].append(u)
            out_deg[b] += 1
            in_deg[u] += 1

    rem_deps = in_deg[:]
    rem_uses = out_deg[:]
    ready: List[int] = []
    live = 0
    for u in range(N):
        if not active[u]:
            continue
        if dag.is_start[u]:
            if rem_uses[u] > 0:
                live += 1
        else:
            if dag.any_defined_unit[u]:
                ready.append(u)
            else:
                a, b = dag.pred_a[u], dag.pred_b[u]
                if dag.is_start[a]:
                    rem_deps[u] -= 1
                if b != a and dag.is_start[b]:
                    rem_deps[u] -= 1
                if rem_deps[u] == 0:
                    ready.append(u)

    peak = max(len(dag.start_node_ids), live)
    order: List[int] = []

    def kills_of(u: int) -> int:
        if dag.any_defined_unit[u]:
            return 0
        k = 0
        a, b = dag.pred_a[u], dag.pred_b[u]
        if rem_uses[a] == 1:
            k += 1
        if b != a and rem_uses[b] == 1:
            k += 1
        return k

    while ready:
        # Dominance cascade priority first, else min-rem-uses / min-outdeg
        best_i = 0
        best_key = (-10**9, 0.0)
        for idx, u in enumerate(ready):
            k = kills_of(u)
            is_sink = out_deg[u] == 0
            if k == 2 and is_sink:
                tier = 5
            elif k == 1 and is_sink:
                tier = 4
            elif k == 2 and not is_sink:
                tier = 3
            elif k == 0 and is_sink and live + 1 <= peak:
                tier = 2
            elif k == 1 and not is_sink:
                tier = 1
            else:
                tier = 0
            if dag.any_defined_unit[u]:
                tie = -0.3 * out_deg[u]
            else:
                a, b = dag.pred_a[u], dag.pred_b[u]
                tie = (1.0 / max(1, rem_uses[a])) + (
                    (1.0 / max(1, rem_uses[b])) if b != a else 0.0
                ) - 0.35 * out_deg[u]
            key = (tier, tie)
            if key > best_key:
                best_key = key
                best_i = idx

        u = ready.pop(best_i)
        order.append(u)
        k = 0
        if not dag.any_defined_unit[u]:
            a, b = dag.pred_a[u], dag.pred_b[u]
            rem_uses[a] -= 1
            if rem_uses[a] == 0:
                k += 1
            if b != a:
                rem_uses[b] -= 1
                if rem_uses[b] == 0:
                    k += 1
        rn = live + (1 if k == 0 else 0)
        if rn > peak:
            peak = rn
        live = live - k + (1 if rem_uses[u] > 0 else 0)
        for c in children[u]:
            rem_deps[c] -= 1
            if rem_deps[c] == 0:
                ready.append(c)

    return order, peak


# ============================================================================
# Exact CP-SAT Model 1: Fixed-DAG Scheduler & Infeasibility Prover
# ============================================================================

def solve_fixed_dag_cpsat(
    spec: PuzzleSpec,
    dag: FixedDag,
    *,
    check_k: Optional[int] = None,          # If set (e.g. 48): exact feasibility check / prover for peak <= check_k
    target_registers: int = 48,
    prune_dead: bool = True,
    warm_start_order: Optional[Sequence[int]] = None,
    time_limit_sec: float = 30.0,
    num_workers: int = 4,
    verify: bool = True,
    check_competition_limits: bool = True,
) -> CpSatResult:
    """
    Exact OR-Tools CP-SAT solver for a FixedDag.
    - When `check_k` is given: uses CONSTANT capacity `AddCumulative(..., check_k)`
      (fastest mode to find a <= check_k schedule OR prove INFEASIBLE!).
    - When `check_k` is None: minimizes exact peak live registers `K*`.
    """
    t0 = time.perf_counter()
    active = _active_closure_fixed_dag(dag, prune_dead)
    U = [u for u in range(dag.num_nodes) if active[u] and not dag.is_start[u]]
    S_all = [u for u in range(dag.num_nodes) if active[u] and dag.is_start[u]]
    n = len(U)
    m = len(dag.start_node_ids)

    if n == 0:
        peak, prog, ok, err = allocate_registers(
            spec, dag, [], target_registers, verify, check_competition_limits
        )
        feas = ok and (peak <= (check_k if check_k is not None else target_registers))
        return CpSatResult(
            status="OPTIMAL" if feas or check_k is None else "INFEASIBLE",
            feasible=feas,
            proven_optimal=(check_k is None),
            proven_infeasible=(check_k is not None and not feas),
            verified=ok,
            peak_registers=peak,
            lower_bound=peak,
            num_instructions=0,
            elapsed_sec=time.perf_counter() - t0,
            program=prog,
            topo_order=[],
            error=err,
        )

    if check_k is not None and m > check_k:
        return CpSatResult(
            status="INFEASIBLE",
            feasible=False,
            proven_infeasible=True,
            lower_bound=m,
            elapsed_sec=time.perf_counter() - t0,
        )

    # Build adjacency on active nodes
    children: Dict[int, List[int]] = {u: [] for u in range(dag.num_nodes) if active[u]}
    preds_u: Dict[int, List[int]] = {u: [] for u in U}
    u_set = set(U)
    for u in U:
        if dag.any_defined_unit[u]:
            continue
        a, b = dag.pred_a[u], dag.pred_b[u]
        children[a].append(u)
        if a in u_set:
            preds_u[u].append(a)
        if b != a:
            children[b].append(u)
            if b in u_set:
                preds_u[u].append(b)

    # Exact transitive ancestor / descendant counts in U -> tight [asap, alap] bounds!
    anc_count: Dict[int, int] = {}
    desc_count: Dict[int, int] = {}
    for u in U:
        # BFS backwards in U
        seen: Set[int] = set()
        stk = list(preds_u[u])
        while stk:
            x = stk.pop()
            if x not in seen:
                seen.add(x)
                stk.extend(preds_u[x])
        anc_count[u] = len(seen)
        # BFS forwards in U
        seen_d: Set[int] = set()
        stk = list(children[u])
        while stk:
            x = stk.pop()
            if x not in seen_d:
                seen_d.add(x)
                stk.extend(children[x])
        desc_count[u] = len(seen_d)

    # Compute warm start (pick best of provided warm_start_order and greedy cascade)
    ws_order, ws_peak = _greedy_warm_start_fixed(dag, active)
    if warm_start_order is not None:
        # Filter warm_start_order to active non-start nodes (preserving order)
        u_set_ws = set(U)
        cand_ws = [u for u in warm_start_order if u in u_set_ws]
        if len(cand_ws) == n:
            cand_pk = compute_schedule_peak(dag, cand_ws)
            if cand_pk < ws_peak:
                ws_order, ws_peak = cand_ws, cand_pk

    # If checking feasibility for check_k and warm start ALREADY satisfies <= check_k, return immediately!
    if check_k is not None and ws_peak <= check_k:
        peak, prog, ok, err = allocate_registers(
            spec, dag, ws_order, check_k, verify, check_competition_limits
        )
        if ok and peak <= check_k:
            return CpSatResult(
                status="FEASIBLE",
                feasible=True,
                verified=True,
                peak_registers=peak,
                lower_bound=m,
                num_instructions=len(prog),
                elapsed_sec=time.perf_counter() - t0,
                program=prog,
                topo_order=ws_order,
            )

    model = cp_model.CpModel()
    pos: Dict[int, cp_model.IntVar] = {}
    for u in U:
        lo = 1 + anc_count[u]
        hi = n - desc_count[u]
        pos[u] = model.NewIntVar(lo, hi, f"pos_{u}")

    model.AddAllDifferent([pos[u] for u in U])

    # Precedence constraints
    for u in U:
        for p in preds_u[u]:
            model.Add(pos[p] + 1 <= pos[u])

    # Exact half-open intervals [start, end)
    intervals: List[cp_model.IntervalVar] = []
    demands: List[int] = []
    end_vars: Dict[int, cp_model.IntVar] = {}

    for s in S_all:
        ch = children[s]
        if not ch:
            continue
        if len(ch) == 1:
            e = pos[ch[0]]
        else:
            e = model.NewIntVar(1, n, f"end_s{s}")
            model.AddMaxEquality(e, [pos[c] for c in ch])
        end_vars[s] = e
        intervals.append(model.NewIntervalVar(0, e, e, f"I_s{s}"))
        demands.append(1)

    for u in U:
        ch = children[u]
        if not ch:
            # Pure sink: exact interval [pos[u], pos[u] + 1)
            intervals.append(model.NewFixedSizeIntervalVar(pos[u], 1, f"I_u{u}"))
            demands.append(1)
        else:
            if len(ch) == 1:
                e = pos[ch[0]]
            else:
                e = model.NewIntVar(2, n, f"end_u{u}")
                model.AddMaxEquality(e, [pos[c] for c in ch])
            end_vars[u] = e
            dur = model.NewIntVar(1, n, f"dur_u{u}")
            model.Add(dur == e - pos[u])
            intervals.append(model.NewIntervalVar(pos[u], dur, e, f"I_u{u}"))
            demands.append(1)

    if check_k is not None:
        model.AddCumulative(intervals, demands, check_k)
        k_var = None
    else:
        lb = max(m, 1)
        k_var = model.NewIntVar(lb, ws_peak, "peak_regs")
        model.AddCumulative(intervals, demands, k_var)
        model.Minimize(k_var)
        # Warm start hints
        for step_idx, u in enumerate(ws_order, start=1):
            model.AddHint(pos[u], step_idx)
        model.AddHint(k_var, ws_peak)

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = float(time_limit_sec)
    solver.parameters.num_search_workers = max(1, min(4, int(num_workers)))

    raw_status = solver.Solve(model)
    elapsed = time.perf_counter() - t0
    status_name = solver.StatusName(raw_status)

    if raw_status == cp_model.INFEASIBLE:
        return CpSatResult(
            status="INFEASIBLE",
            feasible=False,
            proven_infeasible=True,
            lower_bound=(check_k + 1) if check_k is not None else m,
            elapsed_sec=elapsed,
        )

    if raw_status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        order = sorted(U, key=lambda u: solver.Value(pos[u]))
        eval_target = check_k if check_k is not None else target_registers
        peak, prog, ok, err = allocate_registers(
            spec, dag, order, eval_target, verify, check_competition_limits
        )
        if k_var is not None:
            lb_out = int(round(solver.BestObjectiveBound()))
        else:
            lb_out = m
        return CpSatResult(
            status=status_name,
            feasible=(ok and peak <= eval_target),
            proven_optimal=(raw_status == cp_model.OPTIMAL and k_var is not None),
            proven_infeasible=False,
            verified=ok,
            peak_registers=peak,
            lower_bound=lb_out,
            num_instructions=len(prog),
            elapsed_sec=elapsed,
            program=prog,
            topo_order=order,
            error=err,
        )

    return CpSatResult(
        status=status_name,
        feasible=False,
        lower_bound=int(round(solver.BestObjectiveBound())) if k_var is not None else m,
        elapsed_sec=elapsed,
        error=f"CP-SAT stopped with status {status_name}",
    )


# ============================================================================
# Exact CP-SAT Model 2: Multi-Recipe ValueGraph Exact Scheduler & Prover
# ============================================================================

def solve_value_graph_cpsat(
    spec: PuzzleSpec,
    vg: ValueGraph,
    *,
    check_k: Optional[int] = None,
    target_registers: int = 48,
    allow_pruning: bool = True,
    minimize_instructions: bool = False,
    time_limit_sec: float = 60.0,
    num_workers: int = 4,
    verify: bool = True,
    check_competition_limits: bool = True,
) -> CpSatResult:
    """
    Exact OR-Tools CP-SAT joint recipe-selection + topological live-interval scheduler!
    Simultaneously picks:
      - active[v] (for non-targets when allow_pruning=True),
      - one legal recipe sel[v, r] per active non-start node v (including zero-dep 1=reg[0]/reg[0]),
      - strict topological step order pos[v] in 1..n (guarantees acyclicity!),
      - exact half-open live intervals [pos[v], end[v]) inside AddCumulative(..., K)!
    """
    t0 = time.perf_counter()
    N = len(vg.values)
    m = len(vg.start_node_ids)

    # Check all targets present
    val_set = set(vg.values)
    for tv in spec.targets:
        if int(tv) not in val_set:
            return CpSatResult(
                status="INFEASIBLE",
                proven_infeasible=True,
                error=f"target {tv} missing from value set",
                elapsed_sec=time.perf_counter() - t0,
            )

    U = [v for v in range(N) if not vg.is_start[v]]
    S_all = [v for v in range(N) if vg.is_start[v]]
    n = len(U)

    if n == 0:
        fd = FixedDag(
            num_nodes=N,
            values=vg.values,
            is_start=vg.is_start,
            is_target=vg.is_target,
            start_node_ids=vg.start_node_ids,
            pred_a=[-1] * N,
            pred_b=[-1] * N,
            op=["+"] * N,
            any_defined_unit=[False] * N,
        )
        peak, prog, ok, err = allocate_registers(
            spec, fd, [], target_registers, verify, check_competition_limits
        )
        feas = ok and peak <= (check_k if check_k is not None else target_registers)
        return CpSatResult(
            status="OPTIMAL" if feas or check_k is None else "INFEASIBLE",
            feasible=feas,
            proven_optimal=(check_k is None),
            proven_infeasible=(check_k is not None and not feas),
            verified=ok,
            peak_registers=peak,
            lower_bound=peak,
            num_instructions=0,
            elapsed_sec=time.perf_counter() - t0,
            program=prog,
            topo_order=[],
            error=err,
        )

    if check_k is not None and m > check_k:
        return CpSatResult(
            status="INFEASIBLE",
            proven_infeasible=True,
            lower_bound=m,
            elapsed_sec=time.perf_counter() - t0,
        )

    model = cp_model.CpModel()

    # Active flags
    active: Dict[int, cp_model.IntVar] = {}
    for v in U:
        if vg.is_target[v] or not allow_pruning:
            active[v] = model.NewConstant(1)
        else:
            active[v] = model.NewBoolVar(f"act_{v}")

    # Topological positions pos[v] in 1..n (AllDifferent)
    pos: Dict[int, cp_model.IntVar] = {v: model.NewIntVar(1, n, f"pos_{v}") for v in U}
    model.AddAllDifferent([pos[v] for v in U])

    # End times for live intervals
    end: Dict[int, cp_model.IntVar] = {}
    for s in S_all:
        end[s] = model.NewIntVar(0, n, f"end_s{s}")
    for v in U:
        end[v] = model.NewIntVar(2, n + 1, f"end_u{v}")
        model.Add(end[v] >= pos[v] + 1)

    # Recipe selection variables
    # For each v in U: list of (bool_var, recipe_or_None_for_unit_zero)
    sel_vars: Dict[int, List[Tuple[cp_model.IntVar, Optional[Tuple[int, int, str]]]]] = {}
    start_users: Dict[int, List[cp_model.IntVar]] = {s: [] for s in S_all}

    for v in U:
        opts_v: List[Tuple[cp_model.IntVar, Optional[Tuple[int, int, str]]]] = []
        for ridx, (a, b, op) in enumerate(vg.recipes[v]):
            sv = model.NewBoolVar(f"sel_{v}_{ridx}")
            opts_v.append((sv, (a, b, op)))
            # Operand activation, precedence (acyclicity), and live-end constraints
            if not vg.is_start[a]:
                model.AddImplication(sv, active[a])
                model.Add(pos[a] + 1 <= pos[v]).OnlyEnforceIf(sv)
            else:
                start_users[a].append(sv)
            model.Add(end[a] >= pos[v]).OnlyEnforceIf(sv)

            if b != a:
                if not vg.is_start[b]:
                    model.AddImplication(sv, active[b])
                    model.Add(pos[b] + 1 <= pos[v]).OnlyEnforceIf(sv)
                else:
                    start_users[b].append(sv)
                model.Add(end[b] >= pos[v]).OnlyEnforceIf(sv)

        if vg.has_unit_zero_dep and v == vg.unit_node:
            sv_unit = model.NewBoolVar(f"sel_{v}_unit0")
            opts_v.append((sv_unit, None))

        sel_vars[v] = opts_v
        if not opts_v:
            model.Add(active[v] == 0)
        else:
            model.Add(sum(sv for sv, _ in opts_v) == active[v])

    # Build half-open optional intervals for AddCumulative
    intervals: List[cp_model.IntervalVar] = []
    demands: List[int] = []

    for s in S_all:
        if not start_users[s]:
            continue
        used_s = model.NewBoolVar(f"used_s{s}")
        for sv in start_users[s]:
            model.AddImplication(sv, used_s)
        dur_s = model.NewIntVar(1, n, f"dur_s{s}")
        model.Add(end[s] == dur_s).OnlyEnforceIf(used_s)
        intervals.append(model.NewOptionalIntervalVar(0, dur_s, end[s], used_s, f"I_s{s}"))
        demands.append(1)

    for v in U:
        dur_v = model.NewIntVar(1, n, f"dur_u{v}")
        model.Add(dur_v == end[v] - pos[v])
        if vg.is_target[v] or not allow_pruning:
            intervals.append(model.NewIntervalVar(pos[v], dur_v, end[v], f"I_u{v}"))
        else:
            intervals.append(model.NewOptionalIntervalVar(pos[v], dur_v, end[v], active[v], f"I_u{v}"))
        demands.append(1)

    if check_k is not None:
        model.AddCumulative(intervals, demands, check_k)
        k_var = None
        if minimize_instructions and allow_pruning:
            model.Minimize(sum(active[v] for v in U))
    else:
        k_var = model.NewIntVar(max(m, 1), max(m, N), "peak_regs")
        model.AddCumulative(intervals, demands, k_var)
        if minimize_instructions and allow_pruning:
            model.Minimize(k_var * (n + 1) + sum(active[v] for v in U))
        else:
            model.Minimize(k_var)

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = float(time_limit_sec)
    solver.parameters.num_search_workers = max(1, min(4, int(num_workers)))

    raw_status = solver.Solve(model)
    elapsed = time.perf_counter() - t0
    status_name = solver.StatusName(raw_status)

    if raw_status == cp_model.INFEASIBLE:
        return CpSatResult(
            status="INFEASIBLE",
            feasible=False,
            proven_infeasible=True,
            lower_bound=(check_k + 1) if check_k is not None else m,
            elapsed_sec=elapsed,
        )

    if raw_status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        # Reconstruct chosen FixedDag and topological order of active nodes
        pred_a = [-1] * N
        pred_b = [-1] * N
        ops = ["+"] * N
        any_unit = [False] * N
        chosen_rec: Dict[int, Tuple[int, int, str]] = {}
        active_u: List[int] = []

        for v in U:
            if solver.Value(active[v]) == 0:
                continue
            active_u.append(v)
            for sv, rec in sel_vars[v]:
                if solver.Value(sv) == 1:
                    if rec is None:
                        any_unit[v] = True
                        ops[v] = "/"
                        chosen_rec[v] = (-1, -1, "unit0")
                    else:
                        a, b, op = rec
                        pred_a[v] = a
                        pred_b[v] = b
                        ops[v] = op
                        chosen_rec[v] = rec
                    break

        order = sorted(active_u, key=lambda u: solver.Value(pos[u]))
        fd = FixedDag(
            num_nodes=N,
            values=vg.values,
            is_start=vg.is_start,
            is_target=vg.is_target,
            start_node_ids=vg.start_node_ids,
            pred_a=pred_a,
            pred_b=pred_b,
            op=ops,
            any_defined_unit=any_unit,
        )
        eval_target = check_k if check_k is not None else target_registers
        peak, prog, ok, err = allocate_registers(
            spec, fd, order, eval_target, verify, check_competition_limits
        )
        if k_var is not None:
            if minimize_instructions and allow_pruning:
                lb_out = int(solver.BestObjectiveBound()) // (n + 1)
            else:
                lb_out = int(round(solver.BestObjectiveBound()))
        else:
            lb_out = m
        return CpSatResult(
            status=status_name,
            feasible=(ok and peak <= eval_target),
            proven_optimal=(raw_status == cp_model.OPTIMAL and k_var is not None),
            proven_infeasible=False,
            verified=ok,
            peak_registers=peak,
            lower_bound=lb_out,
            num_instructions=len(prog),
            elapsed_sec=elapsed,
            program=prog,
            topo_order=order,
            chosen_recipes=chosen_rec,
            error=err,
        )

    return CpSatResult(
        status=status_name,
        feasible=False,
        lower_bound=m,
        elapsed_sec=elapsed,
        error=f"CP-SAT stopped with status {status_name}",
    )


# ============================================================================
# Convenience Entry Points
# ============================================================================

def schedule_value_set_cpsat(
    spec: PuzzleSpec,
    value_set: Sequence[int],
    *,
    check_k: Optional[int] = None,
    allow_pruning: bool = True,
    minimize_instructions: bool = False,
    time_limit_sec: float = 60.0,
    num_workers: int = 4,
) -> CpSatResult:
    vg = build_value_graph(spec, value_set, discover_all_recipes=True)
    return solve_value_graph_cpsat(
        spec,
        vg,
        check_k=check_k,
        target_registers=spec.num_registers,
        allow_pruning=allow_pruning,
        minimize_instructions=minimize_instructions,
        time_limit_sec=time_limit_sec,
        num_workers=num_workers,
    )


def compact_program_cpsat(
    spec: PuzzleSpec,
    program: Sequence[Sequence],
    *,
    allow_cross_recipes: bool = True,
    check_k: Optional[int] = None,
    time_limit_sec: float = 60.0,
    num_workers: int = 4,
) -> CpSatResult:
    if allow_cross_recipes:
        vg = lift_program_to_value_graph(spec, program, discover_all_recipes=True)
        return solve_value_graph_cpsat(
            spec,
            vg,
            check_k=check_k,
            target_registers=spec.num_registers,
            allow_pruning=True,
            time_limit_sec=time_limit_sec,
            num_workers=num_workers,
        )
    dag = lift_program_to_fixed_dag(spec, program)
    orig_order = [u for u in range(dag.num_nodes) if not dag.is_start[u]]
    return solve_fixed_dag_cpsat(
        spec,
        dag,
        check_k=check_k,
        target_registers=spec.num_registers,
        prune_dead=True,
        warm_start_order=orig_order,
        time_limit_sec=time_limit_sec,
        num_workers=num_workers,
    )


# ============================================================================
# Built-in Self-Test Suite (Exactness vs Brute-Force DP + 48-Reg Infeasibility Proofs)
# ============================================================================

def _exact_dp_small(dag: FixedDag) -> int:
    active = _active_closure_fixed_dag(dag, True)
    U = [u for u in range(dag.num_nodes) if active[u] and not dag.is_start[u]]
    n = len(U)
    idx_of = {u: i for i, u in enumerate(U)}
    out_deg = [0] * dag.num_nodes
    pred_mask = [0] * n
    for i, u in enumerate(U):
        if not dag.any_defined_unit[u]:
            a, b = dag.pred_a[u], dag.pred_b[u]
            out_deg[a] += 1
            if a in idx_of:
                pred_mask[i] |= (1 << idx_of[a])
            if b != a:
                out_deg[b] += 1
                if b in idx_of:
                    pred_mask[i] |= (1 << idx_of[b])
    init_live = sum(1 for u in range(dag.num_nodes) if active[u] and dag.is_start[u] and out_deg[u] > 0)
    FULL = 1 << n
    dp = [10**9] * FULL
    dp[0] = max(len(dag.start_node_ids), init_live)
    for mask in range(FULL - 1):
        if dp[mask] >= 10**8:
            continue
        rem = out_deg[:]
        for i in range(n):
            if (mask >> i) & 1:
                u = U[i]
                if not dag.any_defined_unit[u]:
                    a, b = dag.pred_a[u], dag.pred_b[u]
                    rem[a] -= 1
                    if b != a:
                        rem[b] -= 1
        live = 0
        for u in range(dag.num_nodes):
            if not active[u]:
                continue
            done = dag.is_start[u] or (u in idx_of and ((mask >> idx_of[u]) & 1))
            if done and rem[u] > 0:
                live += 1
        for i in range(n):
            if (mask >> i) & 1:
                continue
            if (pred_mask[i] & mask) != pred_mask[i]:
                continue
            u = U[i]
            k = 0
            if not dag.any_defined_unit[u]:
                a, b = dag.pred_a[u], dag.pred_b[u]
                if rem[a] == 1:
                    k += 1
                if b != a and rem[b] == 1:
                    k += 1
            np = max(dp[mask], live + (1 if k == 0 else 0))
            nm = mask | (1 << i)
            if np < dp[nm]:
                dp[nm] = np
    return dp[FULL - 1]


def run_self_tests() -> bool:
    import random

    print("=== CP-SAT Scheduler Self-Test Suite ===")
    rng = random.Random(12345)

    # 1. Exactness vs 2^n Subset DP on 40 random DAGs (both minimize AND K*-1 INFEASIBLE proof!)
    mismatches = 0
    infeas_proofs = 0
    for tc in range(40):
        m = rng.randint(2, 3)
        n = rng.randint(7, 10)
        starts = [2 + i * 3 + rng.randint(0, 4) for i in range(m)]
        values = list(starts)
        is_start = [True] * m
        is_target = [False] * m
        pred_a = [-1] * m
        pred_b = [-1] * m
        ops = ["+"] * m
        for _ in range(n):
            a = rng.randrange(len(values))
            b = rng.randrange(len(values))
            if values[a] > values[b] and rng.random() < 0.25:
                op = "-"
                v = values[a] - values[b]
            else:
                op = "+"
                v = values[a] + values[b]
            values.append(v)
            is_start.append(False)
            is_target.append(False)
            pred_a.append(a)
            pred_b.append(b)
            ops.append(op)
        outd = [0] * len(values)
        for u in range(m, len(values)):
            outd[pred_a[u]] += 1
            if pred_b[u] != pred_a[u]:
                outd[pred_b[u]] += 1
        targets = []
        for u in range(m, len(values)):
            if outd[u] == 0:
                is_target[u] = True
                targets.append(values[u])
        if not targets:
            is_target[-1] = True
            targets.append(values[-1])

        spec = PuzzleSpec(starts, targets, 10**18, 48)
        dag = FixedDag(len(values), values, is_start, is_target, list(range(m)), pred_a, pred_b, ops)
        k_dp = _exact_dp_small(dag)

        res_min = solve_fixed_dag_cpsat(spec, dag, check_k=None, time_limit_sec=10.0, num_workers=2)
        if not (res_min.proven_optimal and res_min.verified and res_min.peak_registers == k_dp):
            print(f"  [FAIL] tc={tc}: DP={k_dp}, CPSAT={res_min}")
            mismatches += 1
        # Also prove K* - 1 is INFEASIBLE!
        if k_dp > m:
            res_inf = solve_fixed_dag_cpsat(spec, dag, check_k=k_dp - 1, time_limit_sec=10.0, num_workers=2)
            if not res_inf.proven_infeasible:
                print(f"  [FAIL] tc={tc}: expected INFEASIBLE at {k_dp - 1}, got {res_inf.status}")
                mismatches += 1
            else:
                infeas_proofs += 1

    print(f"  [1] Random DAG exactness vs 2^n DP: {40 - mismatches}/40 exact, {infeas_proofs} INFEASIBLE proofs verified")
    assert mismatches == 0

    # 2. Tight 48-reg exact overwrite-on-last-use test (Case A: 48 live + pure target kills=0 vs reordered)
    starts48 = [100 + i for i in range(48)]
    values = list(starts48)
    is_start = [True] * 48
    is_target = [False] * 48
    pred_a = [-1] * 48
    pred_b = [-1] * 48
    ops = ["+"] * 48
    targets = []
    # Pure target t_mid = s_0 + s_1 + 24 pairs s_{2k} * s_{2k+1}
    values.append(values[0] + values[1])
    is_start.append(False); is_target.append(True); pred_a.append(0); pred_b.append(1); ops.append("+")
    targets.append(values[-1])
    for k in range(24):
        values.append(values[2 * k] * values[2 * k + 1])
        is_start.append(False); is_target.append(True); pred_a.append(2 * k); pred_b.append(2 * k + 1); ops.append("*")
        targets.append(values[-1])
    spec48 = PuzzleSpec(starts48, targets, 10**18, 48)
    dag48 = FixedDag(len(values), values, is_start, is_target, list(range(48)), pred_a, pred_b, ops)
    res48 = solve_fixed_dag_cpsat(spec48, dag48, check_k=48, time_limit_sec=10.0, num_workers=2)
    print(f"  [2] Overwrite-on-last-use 48-reg boundary: status={res48.status}, peak={res48.peak_registers}, verified={res48.verified} ({res48.elapsed_sec*1000:.1f} ms)")
    assert res48.feasible and res48.verified and res48.peak_registers == 48

    # 3. Exact Multi-Recipe Rescue + Fixed-DAG INFEASIBILITY Proof!
    # Smaller 12-reg version (fast exact proof in < 1s) AND 48-reg version!
    # Build C=10 core values (10007 * 2^k) + e1=c0+c1, e2=c2+c3 -> gate_in -> d1, d2, gate_out -> fin_k = gate_out + c_k
    # Original late targets t1 = gate_out + e1 (= fin_0 + c_1), t2 = gate_out + e2 (= fin_2 + c_3)!
    # Fixed DAG needs 10 core + 2 early + gate_in + d1 = 14 regs (INFEASIBLE at K=12!),
    # Multi-recipe CP-SAT discovers fin_0 + c_1 and fin_2 + c_3 and proves K <= 12 FEASIBLE!
    def build_cross_recipe_trap(C: int, target_K: int) -> Tuple[PuzzleSpec, FixedDag]:
        vals = [10007]
        st = [True]; tg = [False]; pa = [-1]; pb = [-1]; op_l = ["+"]
        core = [0]
        for k in range(1, C):
            vals.append(vals[core[k - 1]] * 2)
            st.append(False); tg.append(False); pa.append(core[k - 1]); pb.append(core[k - 1]); op_l.append("+")
            core.append(len(vals) - 1)
        def add_n(a, b, is_t):
            vals.append(vals[a] + vals[b])
            st.append(False); tg.append(is_t); pa.append(a); pb.append(b); op_l.append("+")
            return len(vals) - 1
        e1 = add_n(core[0], core[1], True)
        e2 = add_n(core[2], core[3], True)
        e3 = add_n(core[4], core[5], True)
        g = add_n(core[6], e1, False)
        g = add_n(g, e2, False)
        g = add_n(g, e3, False)
        for k in range(C):
            if k == 6:
                continue
            g = add_n(g, core[k], False)
        d1 = add_n(g, core[7], False)
        d2 = add_n(g, core[8], False)
        gout = add_n(d1, d2, False)
        for k in range(C):
            add_n(gout, core[k], True)
        add_n(gout, e1, True)
        add_n(gout, e2, True)
        add_n(gout, e3, True)
        tvals = [vals[i] for i in range(len(vals)) if tg[i]]
        return (
            PuzzleSpec([10007], tvals, 10**18, target_K),
            FixedDag(len(vals), vals, st, tg, [0], pa, pb, op_l),
        )

    sp12, dag12 = build_cross_recipe_trap(10, 12)
    r_fixed_inf = solve_fixed_dag_cpsat(sp12, dag12, check_k=12, time_limit_sec=15.0, num_workers=4)
    vg12 = build_value_graph(sp12, dag12.values, discover_all_recipes=True)
    r_multi_ok = solve_value_graph_cpsat(sp12, vg12, check_k=12, target_registers=12, time_limit_sec=15.0, num_workers=4)
    print(f"  [3] Cross-Recipe Trap (K=12): Fixed-DAG status={r_fixed_inf.status} ({r_fixed_inf.elapsed_sec*1000:.1f} ms) "
          f"-> Multi-Recipe status={r_multi_ok.status}, peak={r_multi_ok.peak_registers}, verified={r_multi_ok.verified} ({r_multi_ok.elapsed_sec*1000:.1f} ms)")
    assert r_fixed_inf.proven_infeasible, f"Expected fixed DAG INFEASIBLE at 12, got {r_fixed_inf}"
    assert r_multi_ok.feasible and r_multi_ok.verified and r_multi_ok.peak_registers <= 12

    # 4. Exact 48-reg Infeasibility Proof on our 49-reg Test 3e DAG (0 extra cost -> PROVEN INFEASIBLE at 48!)
    vals = [7, 13]
    st = [True, True]; tg = [False, False]; pa = [-1, -1]; pb = [-1, -1]; op_l = ["+", "+"]
    def add_op(a, b, op, is_t):
        v = eval_op(op, vals[a], vals[b], 10**18)
        assert v is not None
        vals.append(v); st.append(False); tg.append(is_t); pa.append(a); pb.append(b); op_l.append(op)
        return len(vals) - 1
    u_one = add_op(0, 0, "/", False)
    uc0 = add_op(1, u_one, "+", False)
    uc1 = add_op(0, uc0, "+", False)
    uc = [uc0, uc1]
    for k in range(2, 47):
        uc.append(add_op(uc[k - 1], uc[k - 2], "+", False))
    g = add_op(uc[46], uc[45], "+", False)
    for k in range(47):
        add_op(g, uc[k], "+", True)
    add_op(g, u_one, "+", True)
    sp49 = PuzzleSpec([7, 13], [vals[i] for i in range(len(vals)) if tg[i]], 10**18, 48)
    dag49 = FixedDag(len(vals), vals, st, tg, [0, 1], pa, pb, op_l)
    r_inf48 = solve_fixed_dag_cpsat(sp49, dag49, check_k=48, time_limit_sec=15.0, num_workers=4)
    r_ok49 = solve_fixed_dag_cpsat(sp49, dag49, check_k=49, time_limit_sec=15.0, num_workers=4)
    print(f"  [4] 49-Reg Fixed-DAG Wall: K=48 status={r_inf48.status} ({r_inf48.elapsed_sec*1000:.1f} ms), "
          f"K=49 status={r_ok49.status}, peak={r_ok49.peak_registers}, verified={r_ok49.verified} ({r_ok49.elapsed_sec*1000:.1f} ms)")
    assert r_inf48.proven_infeasible, f"Expected PROVEN INFEASIBLE at 48, got {r_inf48}"
    assert r_ok49.feasible and r_ok49.verified and r_ok49.peak_registers == 49

    print("=== ALL CP-SAT SELF-TESTS PASSED! ===")
    return True


def main() -> None:
    ap = argparse.ArgumentParser(description="Exact OR-Tools CP-SAT Minimum-Register DAG Scheduler")
    ap.add_argument("--self-test", action="store_true", help="Run built-in exactness and prover self-tests")
    ap.add_argument("--input-json", type=str, default="", help="Input JSON puzzle file (with program or values)")
    ap.add_argument("--mode", choices=["fixed", "multi"], default="multi", help="Fixed-DAG or Multi-Recipe CP-SAT")
    ap.add_argument("--check-k", type=int, default=None, help="Exact feasibility check / prover for <= K registers")
    ap.add_argument("--target-regs", type=int, default=48, help="Target register count (default 48)")
    ap.add_argument("--minimize-instr", action="store_true", help="Also minimize instruction count (multi mode)")
    ap.add_argument("--time-limit", type=float, default=30.0, help="CP-SAT time limit in seconds")
    ap.add_argument("--workers", type=int, default=4, help="CP-SAT search workers (capped at 4)")
    ap.add_argument("--output-json", type=str, default="", help="Optional output JSON path")
    args = ap.parse_args()

    if args.self_test:
        run_self_tests()
        return

    if not args.input_json:
        ap.print_help()
        return

    with open(args.input_json, "r", encoding="utf-8") as f:
        data = json.load(f)

    spec = PuzzleSpec(
        starting_values=[int(x) for x in data["starting_values"]],
        targets=[int(x) for x in data["targets"]],
        value_limit=int(data.get("value_limit", 10**18)),
        num_registers=int(data.get("registers", args.target_regs)),
    )

    if "program" in data:
        res = compact_program_cpsat(
            spec,
            data["program"],
            allow_cross_recipes=(args.mode == "multi"),
            check_k=args.check_k,
            time_limit_sec=args.time_limit,
            num_workers=args.workers,
        )
    elif "values" in data:
        res = schedule_value_set_cpsat(
            spec,
            [int(x) for x in data["values"]],
            check_k=args.check_k,
            minimize_instructions=args.minimize_instr,
            time_limit_sec=args.time_limit,
            num_workers=args.workers,
        )
    else:
        raise ValueError("Input JSON must contain 'program' or 'values'")

    out = {
        "status": res.status,
        "feasible": res.feasible,
        "proven_optimal": res.proven_optimal,
        "proven_infeasible": res.proven_infeasible,
        "verified": res.verified,
        "peak_registers": res.peak_registers,
        "lower_bound": res.lower_bound,
        "num_instructions": res.num_instructions,
        "elapsed_sec": round(res.elapsed_sec, 4),
        "error": res.error,
        "program": res.program,
    }
    js = json.dumps(out, indent=2)
    if args.output_json:
        with open(args.output_json, "w", encoding="utf-8") as f:
            f.write(js + "\n")
    else:
        print(js)


if __name__ == "__main__":
    main()
