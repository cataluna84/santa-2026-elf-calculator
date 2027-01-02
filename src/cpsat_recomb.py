#!/usr/bin/env python3
r"""Exact OR-Tools CP-SAT Multi-Lineage & Bridge-Node DAG Recombiner for Santa 2026.

Given 2+ valid clean-room programs P_1, ..., P_k for a puzzle:
  1. Verifies each input lineage with src.verifier.verify_program and pools all
     produced values V_pool = S U (U_m V_m) (+ 1 via s0/s0 if |S| >= 1).
  2. Discovers all legal cross-lineage recipes (a op b = v) inside V_pool in
     exact arbitrary-precision arithmetic.
  3. Optionally (--bridges) discovers verified 1-step bridge values w not in
     V_pool that are producible in 1 op from V_pool AND unlock >= 2 new recipes
     into V_pool, injecting the highest-leverage bridges before recipe discovery.
  4. Solves an exact acyclic OR-Tools CP-SAT model minimizing |V_chosen \ S|
     subject to target coverage, operand activation, and strict topological rank
     acyclicity, warm-started from the shortest input lineage.
  5. Schedules V_chosen into <= 48 registers via cpp/scheduler/reg_sched_cli
     (Fast -> Thorough -> bounded recomputation) with optional exact fallback
     to src.scheduler_cpsat.solve_value_graph_cpsat, plus outer no-good cuts if
     the minimum-size subset exceeds 48 registers.
  6. Double-verifies the final program with src.verifier.verify_program and
     strictly guarantees monotonic non-regression against all input lineages.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import tempfile
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from ortools.sat.python import cp_model

from src.verifier import Puzzle, VerifyResult, load_puzzles, serialize_program, verify_program

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SCHED_CLI = REPO_ROOT / "cpp" / "scheduler" / "reg_sched_cli"

# Canonical recipe: (a_id, b_id, op) where op in {'+', '-', '*', '/', 'UNIT1'}
# For 'UNIT1', a_id = b_id = -1 (computes 1 = reg[0] / reg[0] with zero dependencies).
Recipe = Tuple[int, int, str]


@dataclass
class LineageInfo:
    source: str
    program: List[List[Any]]
    length: int
    peak_live_regs: int
    values: Set[int]
    # Exact executed recipe per produced value: val -> (a_val, b_val, op)
    recipes: Dict[int, Tuple[int, int, str]]
    # First topological rank (1..len) per produced non-start value
    ranks: Dict[int, int]


@dataclass
class RecombResult:
    puzzle_id: str
    valid: bool
    num_lineages: int
    best_input_len: int
    best_input_source: str
    output_len: int
    delta: int
    peak_live_regs: int
    pool_size: int
    bridges_added: int
    bridges_used: int
    recipes_total: int
    cpsat_status: str
    cpsat_non_start_lb: int
    cpsat_non_start_obj: int
    scheduler_used: str
    nogood_rounds: int
    elapsed_sec: float
    program: List[List[Any]] = field(default_factory=list)
    error: str = ""

    def to_summary_dict(self) -> Dict[str, Any]:
        return {
            "id": self.puzzle_id,
            "valid": self.valid,
            "num_lineages": self.num_lineages,
            "best_input_len": self.best_input_len,
            "best_input_source": self.best_input_source,
            "output_len": self.output_len,
            "delta": self.delta,
            "peak_live_regs": self.peak_live_regs,
            "pool_size": self.pool_size,
            "bridges_added": self.bridges_added,
            "bridges_used": self.bridges_used,
            "recipes_total": self.recipes_total,
            "cpsat_status": self.cpsat_status,
            "cpsat_non_start_lb": self.cpsat_non_start_lb,
            "cpsat_non_start_obj": self.cpsat_non_start_obj,
            "scheduler_used": self.scheduler_used,
            "nogood_rounds": self.nogood_rounds,
            "elapsed_sec": round(self.elapsed_sec, 4),
            "error": self.error,
        }


# ============================================================================
# 1. Exact Lineage Extraction & Verification
# ============================================================================

def extract_program_lineage(
    puzzle: Puzzle,
    program: Sequence[Sequence[Any]],
    source: str = "input",
) -> Optional[LineageInfo]:
    """Verify a program and extract its exact value set, recipes, and ranks."""
    vr: VerifyResult = verify_program(puzzle, program)
    if not vr.valid:
        return None

    starts = set(puzzle.starting_values)
    regs: List[Optional[int]] = [None] * puzzle.registers
    for idx, sv in enumerate(puzzle.starting_values):
        regs[idx] = sv

    values: Set[int] = set(starts)
    recipes: Dict[int, Tuple[int, int, str]] = {}
    ranks: Dict[int, int] = {sv: 0 for sv in starts}

    for step_idx, inst in enumerate(program, start=1):
        op, i, j, d = inst[0], int(inst[1]), int(inst[2]), int(inst[3])
        a = regs[i]
        b = regs[j]
        assert a is not None and b is not None
        if op == "+":
            v = a + b
        elif op == "-":
            v = a - b
        elif op == "*":
            v = a * b
        elif op == "/":
            v = a // b
        else:
            return None
        regs[d] = v
        if v not in values:
            values.add(v)
            ranks[v] = step_idx
            if op == "/" and a == b and v == 1:
                recipes[v] = (0, 0, "UNIT1")
            elif op in ("+", "*") and a > b:
                recipes[v] = (b, a, op)
            else:
                recipes[v] = (a, b, op)

    clean_prog = [[str(inst[0]), int(inst[1]), int(inst[2]), int(inst[3])] for inst in program]
    return LineageInfo(
        source=source,
        program=clean_prog,
        length=vr.length,
        peak_live_regs=vr.peak_live_regs,
        values=values,
        recipes=recipes,
        ranks=ranks,
    )


# ============================================================================
# 2. Exact All-Pairs Cross-Recipe Discovery & 1-Step Bridge Node Harvesting
# ============================================================================

def discover_bridge_nodes(
    puzzle: Puzzle,
    pool_values: Sequence[int],
    val_lineage_freq: Dict[int, int],
    *,
    val_hub_fanout: Optional[Dict[int, int]] = None,
    max_bridges: int = 48,
    max_focus: int = 130,
    max_anchors: int = 160,
    max_prod_nodes: int = 230,
) -> List[int]:
    """Find top 1-step bridge values w not in V_pool producible in 1 op from V_pool
    that unlock >= 2 new recipes (or bridge a high-fanout structural hub directly to a target!).
    """
    if max_bridges <= 0 or len(pool_values) < 2:
        return []

    limit = puzzle.value_limit
    pool_set = set(pool_values)
    starts = set(puzzle.starting_values)
    targets = set(puzzle.targets)
    hub_fanout = val_hub_fanout or {}

    # High-fanout structural hubs (e.g. from struct_solver_v2) MUST stay in anchors & prod_set!
    hub_nodes = sorted(
        [v for v in pool_values if hub_fanout.get(v, 0) >= 2 and v not in starts],
        key=lambda v: (-hub_fanout.get(v, 0), -v.bit_length()),
    )[:40]
    hub_set = set(hub_nodes)

    # Focus nodes F: targets first, then high-fanout hubs, then lineage-exclusive / larger nodes
    non_target_pool = [v for v in pool_values if v not in targets and v not in starts]
    non_target_pool.sort(key=lambda v: (0 if v in hub_set else 1, val_lineage_freq.get(v, 1), -v))
    focus = list(targets & pool_set)
    if len(focus) < max_focus:
        focus.extend(non_target_pool[: max_focus - len(focus)])

    # Anchor nodes C: starts + high-fanout structural hubs + highest-frequency / smallest nodes
    ranked_pool = sorted(
        pool_values,
        key=lambda v: (
            0 if v in starts else (1 if v in hub_set else 2),
            -hub_fanout.get(v, 0) if v in hub_set else 0,
            -val_lineage_freq.get(v, 1),
            v,
        ),
    )
    anchors = ranked_pool[:max_anchors]
    anchor_small = sorted(anchors)

    # Phase A: Reverse demand map -> w -> set of distinct pool nodes v unlocked by w
    demand_nodes: Dict[int, Set[int]] = defaultdict(set)
    demand_targets: Dict[int, Set[int]] = defaultdict(set)

    for v in focus:
        is_t = v in targets
        for c in anchor_small:
            if c == v:
                continue
            # v = w + c  =>  w = v - c
            if v > c:
                w = v - c
                if w not in pool_set:
                    demand_nodes[w].add(v)
                    if is_t:
                        demand_targets[w].add(v)
            else:
                # v = c - w  =>  w = c - v
                w = c - v
                if w not in pool_set:
                    demand_nodes[w].add(v)
                    if is_t:
                        demand_targets[w].add(v)
            # v = w - c  =>  w = v + c
            w = v + c
            if w <= limit and w not in pool_set:
                demand_nodes[w].add(v)
                if is_t:
                    demand_targets[w].add(v)
            # v = w * c  =>  w = v // c
            if c > 1 and v % c == 0:
                w = v // c
                if w not in pool_set:
                    demand_nodes[w].add(v)
                    if is_t:
                        demand_targets[w].add(v)
            # v = w / c  =>  w = v * c
            if c > 1:
                w = v * c
                if w <= limit and w not in pool_set:
                    demand_nodes[w].add(v)
                    if is_t:
                        demand_targets[w].add(v)

    # Filter to w unlocking >= 2 distinct nodes in V_pool
    demand_pool: Set[int] = {w for w, s in demand_nodes.items() if len(s) >= 2}
    if not demand_pool:
        return []

    # Phase B: Forward 1-step producibility filter from top U_prod nodes
    prod_set: List[int] = sorted(
        set(ranked_pool[:max_prod_nodes]) | (targets & pool_set) | starts
    )
    if len(prod_set) > max_prod_nodes + 32:
        prod_set = prod_set[: max_prod_nodes + 32]

    max_demand = max(demand_pool)
    cap_mul = min(limit, max_demand)
    verified_bridges: Set[int] = set()

    n_p = len(prod_set)
    for i in range(n_p):
        a = prod_set[i]
        # Addition & Subtraction
        for j in range(i, n_p):
            b = prod_set[j]
            s = a + b
            if s <= max_demand and s in demand_pool:
                verified_bridges.add(s)
            if b > a:
                diff = b - a
                if diff in demand_pool:
                    verified_bridges.add(diff)
        # Multiplication & exact Division (sorted -> early break!)
        for j in range(i, n_p):
            b = prod_set[j]
            p = a * b
            if p > cap_mul:
                break
            if p in demand_pool:
                verified_bridges.add(p)
        if a >= 2:
            for j in range(i + 1, n_p):
                b = prod_set[j]
                if b % a == 0:
                    q = b // a
                    if q in demand_pool:
                        verified_bridges.add(q)

    # Phase C: Cross-lineage structural hub-multiple bridges: w = q * H where H is a hub,
    # q in pool, and T = w +- r with r in pool (or w = H +- d with d in pool and T = q * w)!
    for H in hub_nodes:
        if H < 32:
            continue
        for t in targets:
            if t * 2 < H or t not in pool_set:
                continue
            q = (t + H // 2) // H
            if q >= 2 and q in pool_set:
                w = q * H
                if w <= limit and w not in pool_set:
                    r = abs(t - w)
                    if r == 0 or r in pool_set:
                        verified_bridges.add(w)
                        demand_nodes[w].add(t)
                        demand_targets[w].add(t)

    if not verified_bridges:
        return []

    # Rank bridges by target unlocks + total node unlocks (prefer smaller ties)
    ranked_bridges = sorted(
        verified_bridges,
        key=lambda w: (
            len(demand_targets.get(w, ())),
            len(demand_nodes[w]),
            -w.bit_length(),
        ),
        reverse=True,
    )
    return ranked_bridges[:max_bridges]


def discover_cross_recipes(
    puzzle: Puzzle,
    all_values: Sequence[int],
    original_recipes_by_val: Dict[int, Set[Tuple[int, int, str]]],
    bridge_set: Set[int],
    val_lineage_freq: Dict[int, int],
    *,
    max_recipes_per_node: int = 44,
) -> Tuple[List[int], Dict[int, int], List[List[Recipe]]]:
    """Discover all legal recipes (a op b = v) across all_values.

    Returns:
      values: sorted unique list of values (index = node_id)
      val_to_id: dict value -> node_id
      recipes: recipes[v_id] = deduplicated list of (a_id, b_id, op)
    """
    limit = puzzle.value_limit
    starts = set(puzzle.starting_values)
    values = sorted(set(v for v in all_values if 1 <= v <= limit))
    val_to_id = {v: idx for idx, v in enumerate(values)}
    N = len(values)

    is_start = [v in starts for v in values]
    rec_sets: List[Set[Recipe]] = [set() for _ in range(N)]

    # Zero-dependency 1 = reg[0] / reg[0] when 1 is non-start and |S| >= 1
    if 1 in val_to_id and not is_start[val_to_id[1]] and len(puzzle.starting_values) >= 1:
        rec_sets[val_to_id[1]].add((-1, -1, "UNIT1"))

    # Always preserve every original lineage recipe first
    protected: List[Set[Recipe]] = [set() for _ in range(N)]
    for v, rset in original_recipes_by_val.items():
        vid = val_to_id.get(v)
        if vid is None or is_start[vid]:
            continue
        for av, bv, op in rset:
            if op == "UNIT1":
                r = (-1, -1, "UNIT1")
                rec_sets[vid].add(r)
                protected[vid].add(r)
            else:
                aid = val_to_id.get(av)
                bid = val_to_id.get(bv)
                if aid is None or bid is None or aid == vid or bid == vid:
                    continue
                if op in ("+", "*") and aid > bid:
                    aid, bid = bid, aid
                r = (aid, bid, op)
                rec_sets[vid].add(r)
                protected[vid].add(r)

    max_v = values[-1] if values else 0
    cap_v = min(max_v, limit)

    # Single-pass O(N^2) exact discovery for (+, -) and (*, /) simultaneously!
    for i in range(N):
        a = values[i]
        # Additive + subtractive triples: a + b = s <=> s - a = b <=> s - b = a
        for j in range(i, N):
            b = values[j]
            s = a + b
            if s > cap_v:
                break
            sid = val_to_id.get(s)
            if sid is not None:
                if not is_start[sid] and sid != i and sid != j:
                    rec_sets[sid].add((i, j, "+"))
                if not is_start[j] and j != sid and j != i:
                    rec_sets[j].add((sid, i, "-"))
                if i != j and not is_start[i] and i != sid and i != j:
                    rec_sets[i].add((sid, j, "-"))

        # Multiplicative + divisive triples: a * b = p <=> p / a = b <=> p / b = a
        if a >= 2:
            for j in range(i, N):
                b = values[j]
                p = a * b
                if p > cap_v:
                    break
                pid = val_to_id.get(p)
                if pid is not None:
                    if not is_start[pid] and pid != i and pid != j:
                        rec_sets[pid].add((i, j, "*"))
                    if not is_start[j] and j != pid and j != i:
                        rec_sets[j].add((pid, i, "/"))
                    if i != j and not is_start[i] and i != pid and i != j:
                        rec_sets[i].add((pid, j, "/"))

    # Prune extreme per-node fan-in (mainly tiny integers like 2, 3, 4, 6)
    # while ALWAYS preserving ALL original lineage recipes + ALL bridge recipes!
    recipes: List[List[Recipe]] = [[] for _ in range(N)]
    is_bridge = [v in bridge_set for v in values]

    for vid in range(N):
        if is_start[vid]:
            continue
        rlist = list(rec_sets[vid])
        if len(rlist) <= max_recipes_per_node:
            recipes[vid] = sorted(rlist)
            continue

        must_keep: List[Recipe] = []
        optional: List[Recipe] = []
        prot_v = protected[vid]
        for r in rlist:
            aid, bid, op = r
            if (
                r in prot_v
                or op == "UNIT1"
                or (aid >= 0 and is_bridge[aid])
                or (bid >= 0 and is_bridge[bid])
            ):
                must_keep.append(r)
            else:
                optional.append(r)

        def _rec_prio(r: Recipe) -> Tuple[int, int, int]:
            aid, bid, _ = r
            fa = val_lineage_freq.get(values[aid], 0) + (5 if is_start[aid] else 0)
            fb = val_lineage_freq.get(values[bid], 0) + (5 if is_start[bid] else 0)
            return (-(fa + fb), max(values[aid], values[bid]), min(values[aid], values[bid]))

        optional.sort(key=_rec_prio)
        rem_slots = max(12, max_recipes_per_node - len(must_keep))
        combined = must_keep + optional[:rem_slots]
        recipes[vid] = sorted(set(combined))

    return values, val_to_id, recipes


# ============================================================================
# 3. Exact Acyclic OR-Tools CP-SAT Recombination Model
# ============================================================================

def _reachable_from_starts(
    values: Sequence[int],
    starts: Set[int],
    recipes: Sequence[Sequence[Recipe]],
) -> List[bool]:
    N = len(values)
    reach = [values[i] in starts for i in range(N)]
    for i in range(N):
        if not reach[i]:
            for aid, bid, op in recipes[i]:
                if op == "UNIT1":
                    reach[i] = True
                    break
    changed = True
    while changed:
        changed = False
        for i in range(N):
            if reach[i]:
                continue
            for aid, bid, op in recipes[i]:
                if op == "UNIT1" or (reach[aid] and reach[bid]):
                    reach[i] = True
                    changed = True
                    break
    return reach


def solve_recomb_cpsat(
    puzzle: Puzzle,
    values: Sequence[int],
    val_to_id: Dict[int, int],
    recipes: Sequence[Sequence[Recipe]],
    best_lineage: LineageInfo,
    *,
    nogood_subsets: Sequence[Sequence[int]] = (),
    time_limit_sec: float = 4.0,
    num_workers: int = 2,
) -> Tuple[str, Optional[List[int]], int, int]:
    """Solve exact acyclic minimum-|V| recombination via OR-Tools CP-SAT.

    Returns:
      (status_str, chosen_values_or_None, best_obj_non_start, best_lb_non_start)
    """
    starts = set(puzzle.starting_values)
    targets = set(puzzle.targets)
    N = len(values)

    reach = _reachable_from_starts(values, starts, recipes)
    is_start = [v in starts for v in values]
    is_target = [v in targets for v in values]

    for t in targets:
        tid = val_to_id.get(t)
        if tid is None or not reach[tid]:
            return "INFEASIBLE", None, best_lineage.length, 0

    # Upper bound on non-start nodes = unique non-start values of best_lineage
    best_non_start_vals = best_lineage.values - starts
    ub_non_start = min(best_lineage.length, len(best_non_start_vals))
    if ub_non_start == 0:
        return "OPTIMAL", sorted(starts), 0, 0

    model = cp_model.CpModel()

    # Decision variables x[v] for reachable nodes
    x_vars: Dict[int, Any] = {}
    rank_vars: Dict[int, Any] = {}
    non_start_ids: List[int] = []

    for v in range(N):
        if not reach[v]:
            continue
        if is_start[v]:
            x_vars[v] = model.NewConstant(1)
            rank_vars[v] = model.NewConstant(0)
        elif is_target[v]:
            x_vars[v] = model.NewConstant(1)
            rank_vars[v] = model.NewIntVar(1, ub_non_start, f"rk_{v}")
            non_start_ids.append(v)
        else:
            x_vars[v] = model.NewBoolVar(f"x_{v}")
            rank_vars[v] = model.NewIntVar(1, ub_non_start, f"rk_{v}")
            non_start_ids.append(v)

    y_vars: Dict[Tuple[int, int], Any] = {}
    # Filter recipes to reachable operands and link x, y, rank (dedup by operand set, zero-dep shortcut)
    compact_recs: Dict[int, List[Tuple[int, Tuple[int, ...]]]] = {}
    for v in non_start_ids:
        v_ys: List[Any] = []
        v_crecs: List[Tuple[int, Tuple[int, ...]]] = []
        seen_deps: Set[Tuple[int, ...]] = set()
        has_zero = False
        for k, (aid, bid, op) in enumerate(recipes[v]):
            if op == "UNIT1":
                has_zero = True
                break
            if not reach[aid] or not reach[bid]:
                continue
            deps = tuple(sorted({u for u in (aid, bid) if not is_start[u]}))
            if not deps:
                has_zero = True
                break
            if deps not in seen_deps:
                seen_deps.add(deps)
                v_crecs.append((k, deps))

        if has_zero:
            # Zero-dep node: rank = 1 whenever selected, no extra y variables needed!
            model.Add(rank_vars[v] == 1)
            compact_recs[v] = []
            continue

        for k, deps in v_crecs:
            y = model.NewBoolVar(f"y_{v}_{k}")
            y_vars[(v, k)] = y
            v_ys.append(y)
            for u in deps:
                model.Add(y <= x_vars[u])
                model.Add(rank_vars[v] >= rank_vars[u] + 1).OnlyEnforceIf(y)

        compact_recs[v] = v_crecs
        if not v_ys:
            if is_target[v]:
                return "INFEASIBLE", None, ub_non_start, 0
            model.Add(x_vars[v] == 0)
        else:
            model.Add(sum(v_ys) == x_vars[v])

    # Objective: exact count of selected non-start nodes (strict upper bound <= ub_non_start)
    obj_expr = sum(x_vars[v] for v in non_start_ids)
    model.Add(obj_expr <= ub_non_start)
    model.Minimize(obj_expr)

    # No-good cuts excluding subsets that exceeded 48 registers
    for bad_subset in nogood_subsets:
        bad_non_start = [
            val_to_id[val]
            for val in bad_subset
            if val in val_to_id and not is_start[val_to_id[val]] and val_to_id[val] in x_vars
        ]
        if bad_non_start:
            model.Add(sum(x_vars[vid] for vid in bad_non_start) <= len(bad_non_start) - 1)

    # Complete warm-start hint on EVERY variable from best_lineage
    best_excluded = False
    best_ns_set = best_non_start_vals
    for bad_subset in nogood_subsets:
        bad_ns = set(bad_subset) - starts
        if bad_ns and bad_ns.issubset(best_ns_set):
            best_excluded = True
            break

    if not best_excluded:
        ordered_best = sorted(best_non_start_vals, key=lambda val: best_lineage.ranks.get(val, 10**9))
        dense_rank = {val: idx for idx, val in enumerate(ordered_best, start=1)}

        for v in non_start_ids:
            val = values[v]
            in_best = val in best_non_start_vals
            if not is_target[v]:
                model.AddHint(x_vars[v], 1 if in_best else 0)
            v_crecs = compact_recs[v]
            if not v_crecs:
                continue
            if in_best:
                model.AddHint(rank_vars[v], min(ub_non_start, dense_rank[val]))
                rec_val = best_lineage.recipes.get(val)
                matched_k = -1
                if rec_val is not None:
                    av, bv, op = rec_val
                    if op == "UNIT1":
                        target_deps: Tuple[int, ...] = ()
                    else:
                        aid = val_to_id.get(av, -1)
                        bid = val_to_id.get(bv, -1)
                        target_deps = tuple(sorted({u for u in (aid, bid) if u >= 0 and not is_start[u]}))
                    for k, deps in v_crecs:
                        if deps == target_deps:
                            matched_k = k
                            break
                for k, _ in v_crecs:
                    model.AddHint(y_vars[(v, k)], 1 if k == matched_k else 0)
            else:
                model.AddHint(rank_vars[v], 1)
                for k, _ in v_crecs:
                    model.AddHint(y_vars[(v, k)], 0)

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = max(0.1, float(time_limit_sec))
    solver.parameters.num_search_workers = max(1, min(6, int(num_workers)))
    solver.parameters.random_seed = 42

    status = solver.Solve(model)
    status_name = solver.StatusName(status)

    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        lb = int(round(solver.BestObjectiveBound())) if status != cp_model.MODEL_INVALID else 0
        return status_name, None, ub_non_start, lb

    chosen_vals: List[int] = []
    for v in range(N):
        if v in x_vars and solver.Value(x_vars[v]) == 1:
            chosen_vals.append(values[v])
    obj_val = int(round(solver.ObjectiveValue()))
    lb_val = int(round(solver.BestObjectiveBound()))
    return status_name, sorted(chosen_vals), obj_val, lb_val

# ============================================================================
# 4. Register Scheduling (reg_sched_cli + scheduler_cpsat Fallback)
# ============================================================================

def _run_reg_sched_cli(
    puzzle: Puzzle,
    chosen_values: Sequence[int],
    *,
    mode: str = "fast",
    recomp: int = 0,
    time_ms: Optional[float] = None,
    sched_cli: Path = DEFAULT_SCHED_CLI,
) -> Optional[Dict[str, Any]]:
    """Invoke cpp/scheduler/reg_sched_cli on a value set via temp JSON."""
    if not sched_cli.exists():
        return None
    # reg_sched_cli uses uint64_t
    if puzzle.value_limit >= (1 << 64) or any(v >= (1 << 64) for v in chosen_values):
        return None

    payload = {
        "starting_values": list(puzzle.starting_values),
        "targets": list(puzzle.targets),
        "value_limit": puzzle.value_limit,
        "registers": puzzle.registers,
        "values": list(chosen_values),
    }

    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False, encoding="utf-8") as tf:
        json.dump(payload, tf, separators=(",", ":"))
        in_path = tf.name

    try:
        cmd = [
            str(sched_cli),
            "--input-json",
            in_path,
            "--mode",
            mode,
            "--target-regs",
            str(puzzle.registers),
            "--recomp",
            str(recomp),
            "--minimize-instr",
            "--early-stop",
        ]
        if time_ms is not None:
            cmd.extend(["--time-ms", str(int(time_ms))])
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=max(10.0, (time_ms or 500.0) / 1000.0 + 10.0),
        )
        if not proc.stdout.strip():
            return None
        return json.loads(proc.stdout)
    except (subprocess.SubprocessError, json.JSONDecodeError, OSError):
        return None
    finally:
        try:
            os.unlink(in_path)
        except OSError:
            pass


def schedule_value_set_verified(
    puzzle: Puzzle,
    chosen_values: Sequence[int],
    max_acceptable_len: int,
    *,
    sched_cli: Path = DEFAULT_SCHED_CLI,
    use_cpsat_sched_fallback: bool = True,
    cpsat_sched_time_sec: float = 4.0,
    num_workers: int = 2,
) -> Tuple[Optional[List[List[Any]]], Optional[VerifyResult], str]:
    """Schedule chosen_values into <= puzzle.registers and verify strictly."""
    # Stage 1: reg_sched_cli Fast (0 recomp)
    res = _run_reg_sched_cli(puzzle, chosen_values, mode="fast", recomp=0, time_ms=60, sched_cli=sched_cli)
    if res and res.get("feasible") and res.get("verified"):
        prog = res.get("program", [])
        if len(prog) <= max_acceptable_len:
            vr = verify_program(puzzle, prog)
            if vr.valid and vr.length <= max_acceptable_len:
                return prog, vr, "reg_sched_fast"

    # Stage 2: reg_sched_cli Thorough (0 recomp)
    res = _run_reg_sched_cli(puzzle, chosen_values, mode="thorough", recomp=0, time_ms=260, sched_cli=sched_cli)
    if res and res.get("feasible") and res.get("verified"):
        prog = res.get("program", [])
        if len(prog) <= max_acceptable_len:
            vr = verify_program(puzzle, prog)
            if vr.valid and vr.length <= max_acceptable_len:
                return prog, vr, "reg_sched_thorough"

    # Stage 3: reg_sched_cli Thorough with bounded recomputation (only if still <= max_acceptable_len!)
    max_recomp_allowed = max(0, min(2, max_acceptable_len - (len(set(chosen_values) - set(puzzle.starting_values)))))
    if max_recomp_allowed > 0:
        res = _run_reg_sched_cli(
            puzzle, chosen_values, mode="thorough", recomp=max_recomp_allowed, time_ms=320, sched_cli=sched_cli
        )
        if res and res.get("feasible") and res.get("verified"):
            prog = res.get("program", [])
            if len(prog) <= max_acceptable_len:
                vr = verify_program(puzzle, prog)
                if vr.valid and vr.length <= max_acceptable_len:
                    return prog, vr, f"reg_sched_recomp{res.get('num_recomputations', max_recomp_allowed)}"

    # Stage 4: Exact CP-SAT scheduler fallback (src/scheduler_cpsat.py) for compact value sets
    if use_cpsat_sched_fallback and len(chosen_values) <= 220:
        try:
            from src.scheduler_cpsat import PuzzleSpec, build_value_graph, solve_value_graph_cpsat

            spec = PuzzleSpec(
                starting_values=list(puzzle.starting_values),
                targets=list(puzzle.targets),
                value_limit=puzzle.value_limit,
                num_registers=puzzle.registers,
            )
            vg = build_value_graph(spec, list(chosen_values), discover_all_recipes=True)
            c_res = solve_value_graph_cpsat(
                spec,
                vg,
                check_k=puzzle.registers,
                target_registers=puzzle.registers,
                allow_pruning=True,
                minimize_instructions=True,
                time_limit_sec=cpsat_sched_time_sec,
                num_workers=max(1, min(2, num_workers)),
                verify=True,
            )
            if c_res.feasible and c_res.verified and len(c_res.program) <= max_acceptable_len:
                vr = verify_program(puzzle, c_res.program)
                if vr.valid and vr.length <= max_acceptable_len:
                    return c_res.program, vr, "scheduler_cpsat"
        except Exception:
            pass

    return None, None, "failed"


# ============================================================================
# 5. End-to-End Multi-Lineage + Bridge Recombination Entry Point
# ============================================================================

def recombine_puzzle(
    puzzle: Puzzle,
    candidate_programs: Sequence[Tuple[str, Sequence[Sequence[Any]]]],
    *,
    use_bridges: bool = False,
    max_bridges: int = 48,
    max_lineages: int = 6,
    time_limit_sec: float = 4.0,
    num_workers: int = 2,
    max_nogood_rounds: int = 2,
    sched_cli: Path = DEFAULT_SCHED_CLI,
    use_cpsat_sched_fallback: bool = True,
) -> RecombResult:
    """Recombine 2+ valid programs for `puzzle` via exact CP-SAT + 48-reg scheduling."""
    t0 = time.perf_counter()

    # Deduplicate and verify all input lineages
    lineages: List[LineageInfo] = []
    seen_val_sigs: Set[Tuple[int, frozenset[int]]] = set()
    for src_name, prog in candidate_programs:
        info = extract_program_lineage(puzzle, prog, source=src_name)
        if info is None:
            continue
        sig = (info.length, frozenset(info.values))
        if sig not in seen_val_sigs:
            seen_val_sigs.add(sig)
            lineages.append(info)

    if not lineages:
        return RecombResult(
            puzzle_id=puzzle.id,
            valid=False,
            num_lineages=0,
            best_input_len=0,
            best_input_source="",
            output_len=0,
            delta=0,
            peak_live_regs=0,
            pool_size=0,
            bridges_added=0,
            bridges_used=0,
            recipes_total=0,
            cpsat_status="NO_VALID_INPUT",
            cpsat_non_start_lb=0,
            cpsat_non_start_obj=0,
            scheduler_used="none",
            nogood_rounds=0,
            elapsed_sec=time.perf_counter() - t0,
            error="No valid input programs provided",
        )

    lineages.sort(key=lambda li: (li.length, li.peak_live_regs))
    best_in = lineages[0]

    # Single lineage without bridges: still allow exact cross-recipe self-pruning!
    starts = set(puzzle.starting_values)
    pool_values_set: Set[int] = set(starts)
    if len(puzzle.starting_values) >= 1:
        pool_values_set.add(1)
    val_lineage_freq: Dict[int, int] = defaultdict(int)
    orig_recipes_by_val: Dict[int, Set[Tuple[int, int, str]]] = defaultdict(set)

    # Select up to max_lineages via quality-weighted Max-Min Jaccard diversity!
    # Always keeps best_in first, then greedily adds genuinely distinct DAGs
    # while penalizing wildly bloated lineages so the CP-SAT pool stays sharp.
    cap_lin = max(2, int(max_lineages))
    pooled_lineages: List[LineageInfo] = [best_in]
    if len(lineages) <= cap_lin:
        pooled_lineages = list(lineages)
    else:
        ns_sets: List[Set[int]] = [li.values - starts for li in lineages]
        chosen_indices: List[int] = [0]
        remaining: Set[int] = set(range(1, len(lineages)))
        seen_prefixes: Set[str] = {best_in.source.split(":")[0]}
        base_len = max(1, best_in.length)

        def _jacc_dist(a: Set[int], b: Set[int]) -> float:
            u = len(a | b)
            return 1.0 - (len(a & b) / u) if u else 0.0

        min_dist: Dict[int, float] = {
            idx: _jacc_dist(ns_sets[idx], ns_sets[0]) for idx in remaining
        }

        while len(chosen_indices) < cap_lin and remaining:
            best_idx = -1
            best_score = -1.0
            for idx in remaining:
                d = min_dist[idx]
                rel_excess = max(0.0, (lineages[idx].length - base_len) / base_len)
                # Slight bonus for unseen solver lineage prefix
                pref = lineages[idx].source.split(":")[0]
                pref_bonus = 1.05 if pref not in seen_prefixes else 1.0
                score = pref_bonus * d / (1.0 + 1.5 * rel_excess)
                if score > best_score or (
                    score == best_score and best_idx >= 0 and lineages[idx].length < lineages[best_idx].length
                ):
                    best_score = score
                    best_idx = idx
            if best_idx < 0:
                break
            chosen_indices.append(best_idx)
            remaining.remove(best_idx)
            seen_prefixes.add(lineages[best_idx].source.split(":")[0])
            new_set = ns_sets[best_idx]
            for idx in remaining:
                d_new = _jacc_dist(ns_sets[idx], new_set)
                if d_new < min_dist[idx]:
                    min_dist[idx] = d_new

        pooled_lineages = [lineages[idx] for idx in chosen_indices]

    val_hub_fanout: Dict[int, int] = defaultdict(int)
    for li in pooled_lineages:
        for v in li.values:
            pool_values_set.add(v)
            val_lineage_freq[v] += 1
        lin_use: Dict[int, int] = defaultdict(int)
        for v, rec in li.recipes.items():
            orig_recipes_by_val[v].add(rec)
            av, bv, op = rec
            if op != "UNIT1":
                lin_use[av] += 1
                if bv != av:
                    lin_use[bv] += 1
        for u, cnt in lin_use.items():
            if cnt > val_hub_fanout[u]:
                val_hub_fanout[u] = cnt

    pool_values = sorted(pool_values_set)

    # Optional 1-step bridge-node augmentation (hub-aware!)
    bridges: List[int] = []
    if use_bridges:
        bridges = discover_bridge_nodes(
            puzzle,
            pool_values,
            val_lineage_freq,
            val_hub_fanout=val_hub_fanout,
            max_bridges=max_bridges,
        )
    bridge_set = set(bridges)
    all_values = sorted(pool_values_set | bridge_set)

    # Discover all legal cross-recipes across V_pool U W_bridges (adaptive fan-in cap for fast presolve)
    adaptive_rec_cap = 44 if len(all_values) <= 450 else 24
    values, val_to_id, recipes = discover_cross_recipes(
        puzzle,
        all_values,
        orig_recipes_by_val,
        bridge_set,
        val_lineage_freq,
        max_recipes_per_node=adaptive_rec_cap,
    )
    recipes_total = sum(len(r) for r in recipes)

    # Outer CP-SAT + 48-reg scheduling loop with no-good cuts
    nogood_subsets: List[List[int]] = []
    best_prog = best_in.program
    best_len = best_in.length
    best_peak = best_in.peak_live_regs
    best_sched = "input_unchanged"
    best_bridges_used = 0
    last_status = "SKIPPED"
    last_obj = len(best_in.values - starts)
    last_lb = 0
    rounds_run = 0

    for rd in range(max_nogood_rounds + 1):
        rem_time = time_limit_sec - (time.perf_counter() - t0)
        if rd > 0 and rem_time < 0.25:
            break
        rounds_run = rd + 1
        rd_budget = max(0.35, min(time_limit_sec, rem_time if rd > 0 else time_limit_sec * 0.85))

        status_str, chosen_vals, obj_val, lb_val = solve_recomb_cpsat(
            puzzle,
            values,
            val_to_id,
            recipes,
            best_in,
            nogood_subsets=nogood_subsets,
            time_limit_sec=rd_budget,
            num_workers=num_workers,
        )
        last_status = status_str
        last_obj = obj_val
        last_lb = lb_val

        if chosen_vals is None:
            break

        # Schedule if CP-SAT strictly improved, OR found a distinct equal-length crossed DAG
        is_strict = obj_val < best_len
        is_distinct_equal = (obj_val == best_len) and (set(chosen_vals) != best_in.values)
        if not is_strict and not is_distinct_equal:
            break

        max_acc = (best_len - 1) if is_strict else best_len
        prog, vr, sched_name = schedule_value_set_verified(
            puzzle,
            chosen_vals,
            max_acceptable_len=max_acc,
            sched_cli=sched_cli,
            use_cpsat_sched_fallback=use_cpsat_sched_fallback,
            cpsat_sched_time_sec=min(3.0, max(0.5, time_limit_sec * 0.5)),
            num_workers=num_workers,
        )
        if prog is not None and vr is not None and vr.valid and (
            (is_strict and vr.length < best_len)
            or (is_distinct_equal and vr.length <= best_len)
        ):
            best_prog = prog
            best_len = vr.length
            best_peak = vr.peak_live_regs
            best_sched = sched_name if is_strict else f"{sched_name}_equal_distinct"
            best_bridges_used = len(set(chosen_vals) & bridge_set)
            break

        if not is_strict:
            break

        # Chosen subset exceeded 48 registers -> add no-good cut and try next-best subset!
        nogood_subsets.append(chosen_vals)

    return RecombResult(
        puzzle_id=puzzle.id,
        valid=True,
        num_lineages=len(lineages),
        best_input_len=best_in.length,
        best_input_source=best_in.source,
        output_len=best_len,
        delta=best_len - best_in.length,
        peak_live_regs=best_peak,
        pool_size=len(pool_values),
        bridges_added=len(bridges),
        bridges_used=best_bridges_used,
        recipes_total=recipes_total,
        cpsat_status=last_status,
        cpsat_non_start_lb=last_lb,
        cpsat_non_start_obj=last_obj,
        scheduler_used=best_sched,
        nogood_rounds=rounds_run,
        elapsed_sec=time.perf_counter() - t0,
        program=best_prog,
    )


# ============================================================================
# 6. Multi-Format Source Loader (CSV submissions & JSONL top_k files)
# ============================================================================

def load_candidate_sources(
    source_paths: Sequence[str],
    allowed_ids: Optional[Set[str]] = None,
) -> Dict[str, List[Tuple[str, List[List[Any]]]]]:
    """Load candidate programs from CSV (`id,program`) and/or JSONL (`top_k.jsonl`) files."""
    by_id: Dict[str, List[Tuple[str, List[List[Any]]]]] = defaultdict(list)

    for raw_p in source_paths:
        p = Path(raw_p)
        if not p.exists():
            raise FileNotFoundError(f"Source file not found: {p}")
        tag = p.stem

        if p.suffix.lower() == ".jsonl":
            with open(p, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    row = json.loads(line)
                    pid = row["id"]
                    if allowed_ids is not None and pid not in allowed_ids:
                        continue
                    if "candidates" in row and isinstance(row["candidates"], list):
                        for idx, cand in enumerate(row["candidates"]):
                            prog = cand.get("program")
                            if prog is not None:
                                strat = cand.get("strategy", f"cand{idx}")
                                by_id[pid].append((f"{tag}:{strat}", prog))
                    elif "program" in row:
                        strat = row.get("strategy", tag)
                        by_id[pid].append((f"{tag}:{strat}", row["program"]))
        elif p.suffix.lower() == ".csv":
            with open(p, "r", newline="", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                if not reader.fieldnames or "id" not in reader.fieldnames:
                    raise ValueError(f"Invalid submission CSV (missing id): {p}")
                prog_col = "program" if "program" in reader.fieldnames else reader.fieldnames[1]
                for row in reader:
                    pid = row["id"]
                    if allowed_ids is not None and pid not in allowed_ids:
                        continue
                    by_id[pid].append((tag, json.loads(row[prog_col])))
        else:
            raise ValueError(f"Unsupported source file extension: {p}")

    return by_id


def load_id_filter(ids_path: Optional[str]) -> Optional[List[str]]:
    if not ids_path:
        return None
    if "," in ids_path:
        items = [x.strip() for x in ids_path.split(",") if x.strip()]
        if items:
            return items
    p = Path(ids_path)
    if not p.exists():
        # Support comma-separated puzzle IDs directly (e.g. scored_0923,scored_0182)
        items = [x.strip() for x in ids_path.split(",") if x.strip()]
        if items:
            return items
        raise FileNotFoundError(f"--ids path not found: {ids_path}")
    with open(p, "r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, list):
        return [str(x["id"]) if isinstance(x, dict) else str(x) for x in data]
    if isinstance(data, dict) and "puzzles" in data:
        return [str(x["id"]) for x in data["puzzles"]]
    raise ValueError(f"Unsupported --ids JSON structure in {ids_path}")


# ============================================================================
# 7. Built-in Self-Tests (Proving Strict Multi-Lineage & Bridge Improvements)
# ============================================================================

def run_self_tests() -> None:
    print("=== Running src/cpsat_recomb.py Self-Tests ===")

    # Test 1: Strict multi-lineage recombination improvement over BOTH input lineages!
    # Starting values: [2, 3]
    # Targets: [100, 101, 200, 300]
    # Lineage A computes 100 cheaply via (2+3)=5, 5*2=10, 10*10=100, 100+100=200, 200+100=300,
    #   but computes 101 expensively via 2+2=4, 4*4=16, 16*3=48, 48+48=96, 96+5=101 (10 ops!)
    # Lineage B computes 101 cheaply via 3/3=1, 3*3=9, 9+1=10, 10*10=100, 100+1=101,
    #   but computes 200 and 300 expensively via repeated doubling from 25 (10 ops!)
    # Optimal recombination pools `1 = 3/3` from B with `5, 10, 100, 200, 300` from A -> ONLY 6 OPS!
    puz1 = Puzzle(
        id="selftest_multilin",
        starting_values=(2, 3),
        targets=(100, 101, 200, 300),
        value_limit=10000,
        registers=48,
    )
    prog_a = [
        ["+", 0, 1, 2],    # r2 = 5
        ["*", 2, 0, 3],    # r3 = 10
        ["*", 3, 3, 4],    # r4 = 100 (T)
        ["+", 4, 4, 5],    # r5 = 200 (T)
        ["+", 5, 4, 6],    # r6 = 300 (T)
        ["+", 0, 0, 7],    # r7 = 4
        ["*", 7, 7, 8],    # r8 = 16
        ["*", 8, 1, 9],    # r9 = 48
        ["+", 9, 9, 10],   # r10 = 96
        ["+", 10, 2, 11],  # r11 = 101 (T)
    ]
    prog_b = [
        ["/", 1, 1, 2],    # r2 = 1
        ["*", 1, 1, 3],    # r3 = 9
        ["+", 3, 2, 4],    # r4 = 10
        ["*", 4, 4, 5],    # r5 = 100 (T)
        ["+", 5, 2, 6],    # r6 = 101 (T)
        ["+", 3, 4, 7],    # r7 = 19
        ["+", 7, 1, 8],    # r8 = 22
        ["+", 8, 1, 9],    # r9 = 25
        ["*", 9, 4, 10],   # r10 = 250
        ["-", 10, 9, 11],  # r11 = 225
        ["-", 11, 9, 12],  # r12 = 200 (T)
        ["+", 10, 9, 13],  # r13 = 275
        ["+", 13, 9, 14],  # r14 = 300 (T)
    ]
    assert verify_program(puz1, prog_a).valid and len(prog_a) == 10
    assert verify_program(puz1, prog_b).valid and len(prog_b) == 13

    res1 = recombine_puzzle(
        puz1,
        [("lineage_A", prog_a), ("lineage_B", prog_b)],
        use_bridges=False,
        time_limit_sec=5.0,
        num_workers=1,
    )
    vr1 = verify_program(puz1, res1.program)
    assert vr1.valid, f"Test 1 invalid output: {vr1.error}"
    assert res1.output_len < min(len(prog_a), len(prog_b)), (
        f"Test 1 expected strict improvement < 10, got {res1.output_len}"
    )
    assert res1.output_len == 7, f"Test 1 expected exact optimal 7 ops, got {res1.output_len}"
    print(
        f"[PASS] Test 1 (Multi-Lineage Exact Recomb): A={len(prog_a)}, B={len(prog_b)} "
        f"-> recomb={res1.output_len} ops (delta={res1.delta}, peak={res1.peak_live_regs}, "
        f"status={res1.cpsat_status}, sched={res1.scheduler_used})"
    )

    # Test 2: Strict 1-step Bridge-Node discovery improvement over BOTH input lineages AND bridge-free recomb!
    # Starting values: [1, 7, 100]
    # Targets: [108, 114, 214, 10700]
    # Note: w = 100 + 7 = 107 is NOT in either lineage!
    #   Lineage A builds 108 = 100 + 8 (8=7+1), 114 = 100 + 14 (14=7+7), 214 = 114 + 100,
    #     and 10700 = 100*100 + 700 (700 = 100*7) -> 6 ops (values: 8, 108, 14, 114, 214, 10000, 700, 10700 -> 8 ops!)
    #   Lineage B builds 108 = 100+7+1 via 101+7 (101=100+1), 114 = 108+6 (6=7-1), 214 = 200+14 (200=100+100, 14=7+7),
    #     and 10700 = 10800 - 100 (10800 = 108*100) -> 8 ops!
    #   WITHOUT bridge w=107: neither 107 nor 100+7 exists in V_pool -> best without bridge is 6 ops!
    #   WITH bridge w=107 = 100 + 7 (1 op from starts!):
    #     108 = 107 + 1 (1 op)
    #     114 = 107 + 7 (1 op)
    #     214 = 107 + 107 (1 op)
    #     10700 = 107 * 100 (1 op)
    #     TOTAL = ONLY 5 OPS!! Strictly beats BOTH lineages (8, 8) AND bridge-free recomb (6)!!
    puz2 = Puzzle(
        id="selftest_bridge",
        starting_values=(1, 7, 100),
        targets=(108, 114, 214, 10700),
        value_limit=100000,
        registers=48,
    )
    prog2_a = [
        ["+", 0, 1, 3],    # r3 = 8
        ["+", 2, 3, 4],    # r4 = 108 (T)
        ["+", 1, 1, 5],    # r5 = 14
        ["+", 2, 5, 6],    # r6 = 114 (T)
        ["+", 6, 2, 7],    # r7 = 214 (T)
        ["*", 2, 2, 8],    # r8 = 10000
        ["*", 2, 1, 9],    # r9 = 700
        ["+", 8, 9, 10],   # r10 = 10700 (T)
    ]
    prog2_b = [
        ["+", 2, 0, 3],    # r3 = 101
        ["+", 3, 1, 4],    # r4 = 108 (T)
        ["-", 1, 0, 5],    # r5 = 6
        ["+", 4, 5, 6],    # r6 = 114 (T)
        ["+", 2, 2, 7],    # r7 = 200
        ["+", 1, 1, 8],    # r8 = 14
        ["+", 7, 8, 9],    # r9 = 214 (T)
        ["*", 4, 2, 10],   # r10 = 10800
        ["-", 10, 2, 11],  # r11 = 10700 (T)
    ]
    assert verify_program(puz2, prog2_a).valid and len(prog2_a) == 8
    assert verify_program(puz2, prog2_b).valid and len(prog2_b) == 9

    res2_nob = recombine_puzzle(
        puz2,
        [("A", prog2_a), ("B", prog2_b)],
        use_bridges=False,
        time_limit_sec=5.0,
        num_workers=1,
    )
    res2_br = recombine_puzzle(
        puz2,
        [("A", prog2_a), ("B", prog2_b)],
        use_bridges=True,
        max_bridges=20,
        time_limit_sec=5.0,
        num_workers=1,
    )
    vr2_br = verify_program(puz2, res2_br.program)
    assert vr2_br.valid, f"Test 2 bridge output invalid: {vr2_br.error}"
    assert res2_br.output_len == 5, f"Test 2 expected exact optimal 5 ops with bridge 107, got {res2_br.output_len}"
    assert res2_br.output_len < res2_nob.output_len, (
        f"Test 2 bridge ({res2_br.output_len}) did not strictly beat no-bridge ({res2_nob.output_len})"
    )
    assert res2_br.bridges_used >= 1, "Test 2 expected >= 1 bridge node used!"
    print(
        f"[PASS] Test 2 (Bridge-Node Discovery): A={len(prog2_a)}, B={len(prog2_b)}, "
        f"no-bridge={res2_nob.output_len} -> with-bridge={res2_br.output_len} ops "
        f"(bridges_added={res2_br.bridges_added}, bridges_used={res2_br.bridges_used}, "
        f"status={res2_br.cpsat_status})"
    )

    # Test 3: Acyclicity guard test (mutual 2-cycle values must NEVER produce a cyclic schedule)
    # Starting values: [2, 10], Targets: [17, 19]
    # Lineage A builds 17 via 10+2=12, 12+2=14, 14+2=16, 2/2=1, 16+1=17, 17+2=19 (6 ops)
    # Notice cross-recipes: 17 = 19 - 2 AND 19 = 17 + 2 (a 2-cycle!).
    # CP-SAT rank constraints MUST prevent choosing both 17=19-2 and 19=17+2!
    puz3 = Puzzle(
        id="selftest_acyclic",
        starting_values=(2, 10),
        targets=(17, 19),
        value_limit=1000,
        registers=48,
    )
    prog3_a = [
        ["+", 1, 0, 2],  # 12
        ["+", 2, 0, 3],  # 14
        ["+", 3, 0, 4],  # 16
        ["/", 0, 0, 5],  # 1
        ["+", 4, 5, 6],  # 17 (T)
        ["+", 6, 0, 7],  # 19 (T)
    ]
    prog3_b = [
        ["+", 1, 1, 2],  # 20
        ["/", 0, 0, 3],  # 1
        ["-", 2, 3, 4],  # 19 (T)
        ["-", 4, 0, 5],  # 17 (T)
    ]
    res3 = recombine_puzzle(
        puz3,
        [("A", prog3_a), ("B", prog3_b)],
        use_bridges=True,
        time_limit_sec=5.0,
        num_workers=1,
    )
    vr3 = verify_program(puz3, res3.program)
    assert vr3.valid and res3.output_len == 4, f"Test 3 failed: valid={vr3.valid}, len={res3.output_len}"
    print(f"[PASS] Test 3 (Acyclicity Guard): verified acyclic optimal {res3.output_len} ops")
    print("=== All src/cpsat_recomb.py Self-Tests PASSED ===")


# ============================================================================
# 8. CLI Driver
# ============================================================================

def _recomb_worker_unpack(arg_tuple: Tuple[Any, ...]) -> RecombResult:
    puz, cands, use_bridges, max_bridges, max_lineages, time_limit, workers, sched_cli_str, use_fb = arg_tuple
    return recombine_puzzle(
        puz,
        cands,
        use_bridges=use_bridges,
        max_bridges=max_bridges,
        max_lineages=max_lineages,
        time_limit_sec=time_limit,
        num_workers=workers,
        sched_cli=Path(sched_cli_str),
        use_cpsat_sched_fallback=use_fb,
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Exact OR-Tools CP-SAT Multi-Lineage & Bridge-Node Recombiner for Santa 2026"
    )
    parser.add_argument("--self-test", action="store_true", help="Run built-in exact self-tests and exit")
    parser.add_argument(
        "--puzzles",
        type=str,
        default="",
        help="Comma-separated puzzle CSV path(s), e.g. data/practice_puzzles.csv,data/puzzles.csv",
    )
    parser.add_argument(
        "--sources",
        type=str,
        default="",
        help="Comma-separated candidate CSV and/or top_k JSONL source files",
    )
    parser.add_argument("--ids", type=str, default="", help="Optional JSON file restricting puzzle IDs")
    parser.add_argument("--out-csv", type=str, default="", help="Output submission CSV path (id,program)")
    parser.add_argument("--out-report", type=str, default="", help="Optional JSON report path")
    parser.add_argument(
        "--checkpoint-jsonl",
        type=str,
        default="",
        help="Optional per-puzzle JSONL checkpoint path for incremental save/resume",
    )
    parser.add_argument("--bridges", action="store_true", help="Enable 1-step bridge-node augmentation")
    parser.add_argument("--max-bridges", type=int, default=48, help="Max bridge nodes injected per puzzle")
    parser.add_argument("--max-lineages", type=int, default=6, help="Max diverse lineages pooled per puzzle")
    parser.add_argument("--time-limit", type=float, default=4.0, help="CP-SAT time limit (sec) per puzzle")
    parser.add_argument("--workers", type=int, default=2, help="CP-SAT worker threads per puzzle (capped <= 3)")
    parser.add_argument("--jobs", type=int, default=1, help="Parallel puzzle worker processes")
    parser.add_argument(
        "--sched-cli",
        type=str,
        default=str(DEFAULT_SCHED_CLI),
        help="Path to cpp/scheduler/reg_sched_cli",
    )
    parser.add_argument(
        "--no-cpsat-sched",
        action="store_true",
        help="Disable src/scheduler_cpsat.py fallback scheduler",
    )
    parser.add_argument("--verbose", action="store_true", help="Print per-puzzle recombination diagnostics")

    args = parser.parse_args(argv)

    if args.self_test:
        run_self_tests()
        return 0

    if not args.puzzles or not args.sources:
        parser.error("--puzzles and --sources are required unless --self-test is given")

    puzzles: Dict[str, Puzzle] = {}
    for p_path in [x.strip() for x in args.puzzles.split(",") if x.strip()]:
        puzzles.update(load_puzzles(p_path))

    id_order = load_id_filter(args.ids) if args.ids else list(puzzles.keys())
    id_set = set(id_order)
    sources = [x.strip() for x in args.sources.split(",") if x.strip()]
    cand_map = load_candidate_sources(sources, allowed_ids=id_set)

    sched_cli = Path(args.sched_cli)
    workers = max(1, min(6, args.workers))
    jobs = max(1, min(6, args.jobs))

    t_start = time.perf_counter()
    results: List[RecombResult] = []
    out_rows: List[Tuple[str, str]] = []

    tot_in = 0
    tot_out = 0
    improved_cnt = 0
    bridges_used_puzzles = 0

    for pid in id_order:
        if pid not in puzzles:
            raise KeyError(f"Puzzle ID {pid} not found in loaded puzzle CSVs")

    ckpt_path = Path(args.checkpoint_jsonl) if args.checkpoint_jsonl else None
    results_by_id: Dict[str, RecombResult] = {}

    if ckpt_path and ckpt_path.exists():
        with open(ckpt_path, "r", encoding="utf-8") as cf:
            for line in cf:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                pid_c = rec["id"]
                if pid_c not in id_set:
                    continue
                results_by_id[pid_c] = RecombResult(
                    puzzle_id=pid_c,
                    valid=bool(rec["valid"]),
                    num_lineages=int(rec["num_lineages"]),
                    best_input_len=int(rec["best_input_len"]),
                    best_input_source=str(rec["best_input_source"]),
                    output_len=int(rec["output_len"]),
                    delta=int(rec["delta"]),
                    peak_live_regs=int(rec["peak_live_regs"]),
                    pool_size=int(rec["pool_size"]),
                    bridges_added=int(rec["bridges_added"]),
                    bridges_used=int(rec["bridges_used"]),
                    recipes_total=int(rec["recipes_total"]),
                    cpsat_status=str(rec["cpsat_status"]),
                    cpsat_non_start_lb=int(rec["cpsat_non_start_lb"]),
                    cpsat_non_start_obj=int(rec["cpsat_non_start_obj"]),
                    scheduler_used=str(rec["scheduler_used"]),
                    nogood_rounds=int(rec["nogood_rounds"]),
                    elapsed_sec=float(rec["elapsed_sec"]),
                    program=rec["program"],
                    error=str(rec.get("error", "")),
                )

    def _save_ckpt(res: RecombResult) -> None:
        if not ckpt_path:
            return
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        row = res.to_summary_dict()
        row["program"] = res.program
        with open(ckpt_path, "a", encoding="utf-8") as cf:
            cf.write(json.dumps(row, separators=(",", ":")) + "\n")
            cf.flush()

    def _fallback_best_input(pid: str, reason: str) -> RecombResult:
        puz = puzzles[pid]
        cands = cand_map.get(pid, [])
        best_li: Optional[LineageInfo] = None
        for src_name, prog in cands:
            info = extract_program_lineage(puz, prog, source=src_name)
            if info is not None and (best_li is None or info.length < best_li.length):
                best_li = info
        if best_li is None:
            raise RuntimeError(f"No valid fallback lineage for {pid}: {reason}")
        return RecombResult(
            puzzle_id=pid,
            valid=True,
            num_lineages=len(cands),
            best_input_len=best_li.length,
            best_input_source=best_li.source,
            output_len=best_li.length,
            delta=0,
            peak_live_regs=best_li.peak_live_regs,
            pool_size=len(best_li.values),
            bridges_added=0,
            bridges_used=0,
            recipes_total=0,
            cpsat_status=f"FALLBACK_{reason}",
            cpsat_non_start_lb=0,
            cpsat_non_start_obj=best_li.length,
            scheduler_used="input_unchanged",
            nogood_rounds=0,
            elapsed_sec=0.0,
            program=best_li.program,
        )

    pending_ids = [pid for pid in id_order if pid not in results_by_id]

    if jobs > 1 and len(pending_ids) > 1:
        import multiprocessing
        from concurrent.futures import ProcessPoolExecutor, as_completed
        from concurrent.futures.process import BrokenProcessPool

        mp_ctx = multiprocessing.get_context("spawn")

        def _make_task(pid: str, n_workers: int) -> Tuple[Any, ...]:
            return (
                puzzles[pid],
                cand_map.get(pid, []),
                args.bridges,
                args.max_bridges,
                args.max_lineages,
                args.time_limit,
                n_workers,
                str(sched_cli),
                not args.no_cpsat_sched,
            )

        # Process in spawned mini-batches so any rare C++ worker abort loses at most 1 puzzle
        chunk_sz = max(jobs * 8, 16)
        idx_cursor = 0
        while idx_cursor < len(pending_ids):
            chunk = [pid for pid in pending_ids[idx_cursor : idx_cursor + chunk_sz] if pid not in results_by_id]
            idx_cursor += chunk_sz
            if not chunk:
                continue
            try:
                pool_kw = {"max_tasks_per_child": 16} if sys.version_info >= (3, 11) else {}
                with ProcessPoolExecutor(max_workers=jobs, mp_context=mp_ctx, **pool_kw) as ex:
                    fut_to_pid = {ex.submit(_recomb_worker_unpack, _make_task(pid, workers)): pid for pid in chunk}
                    for fut in as_completed(fut_to_pid):
                        pid_done = fut_to_pid[fut]
                        res = fut.result()
                        results_by_id[pid_done] = res
                        _save_ckpt(res)
            except BrokenProcessPool:
                # Isolate remaining puzzles in this chunk one-by-one with workers=1 in fresh spawned process
                for pid_rem in chunk:
                    if pid_rem in results_by_id:
                        continue
                    try:
                        with ProcessPoolExecutor(max_workers=1, mp_context=mp_ctx) as ex1:
                            res = ex1.submit(_recomb_worker_unpack, _make_task(pid_rem, 1)).result()
                    except Exception:
                        res = _fallback_best_input(pid_rem, "WORKER_CRASH")
                    results_by_id[pid_rem] = res
                    _save_ckpt(res)
    else:
        for pid in pending_ids:
            puz = puzzles[pid]
            cands = cand_map.get(pid, [])
            res = recombine_puzzle(
                puz,
                cands,
                use_bridges=args.bridges,
                max_bridges=args.max_bridges,
                max_lineages=args.max_lineages,
                time_limit_sec=args.time_limit,
                num_workers=workers,
                sched_cli=sched_cli,
                use_cpsat_sched_fallback=not args.no_cpsat_sched,
            )
            results_by_id[pid] = res
            _save_ckpt(res)

    results = [results_by_id[pid] for pid in id_order]

    for pid, res in zip(id_order, results):
        if not res.valid:
            raise RuntimeError(f"Recombination produced invalid result on {pid}: {res.error}")
        tot_in += res.best_input_len
        tot_out += res.output_len
        if res.delta < 0:
            improved_cnt += 1
        if res.bridges_used > 0:
            bridges_used_puzzles += 1
        out_rows.append((pid, serialize_program(res.program)))

        if args.verbose or res.delta < 0:
            print(
                f"[{pid:14s}] lin={res.num_lineages} in={res.best_input_len:4d} ({res.best_input_source}) "
                f"-> out={res.output_len:4d} (delta={res.delta:+4d}) pk={res.peak_live_regs:2d} "
                f"pool={res.pool_size:3d} br={res.bridges_used}/{res.bridges_added} "
                f"st={res.cpsat_status} sched={res.scheduler_used} t={res.elapsed_sec:.2f}s"
            )

    wall = time.perf_counter() - t_start
    total_targets = sum(len(puzzles[pid].targets) for pid in id_order)

    if args.out_csv:
        out_p = Path(args.out_csv)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        with open(out_p, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["id", "program"])
            w.writerows(out_rows)

    summary = {
        "puzzles": len(results),
        "valid": sum(1 for r in results if r.valid),
        "total_targets": total_targets,
        "best_input_total_ops": tot_in,
        "recomb_total_ops": tot_out,
        "total_delta": tot_out - tot_in,
        "ops_per_target": round(tot_out / max(1, total_targets), 6),
        "improved_puzzles": improved_cnt,
        "bridges_enabled": args.bridges,
        "puzzles_using_bridges": bridges_used_puzzles,
        "wall_sec": round(wall, 3),
        "per_puzzle": [r.to_summary_dict() for r in results],
    }

    if args.out_report:
        rep_p = Path(args.out_report)
        rep_p.parent.mkdir(parents=True, exist_ok=True)
        with open(rep_p, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

    print(
        f"\n=== CP-SAT Recombiner Summary ===\n"
        f"Puzzles: {summary['valid']}/{summary['puzzles']} VALID | "
        f"Best-Input Union: {tot_in:,} ops -> Recombined: {tot_out:,} ops "
        f"(delta={tot_out - tot_in:+,} ops, {summary['ops_per_target']:.4f} ops/T)\n"
        f"Improved: {improved_cnt}/{summary['puzzles']} puzzles | "
        f"Bridges used on: {bridges_used_puzzles} puzzles | Wall: {wall:.2f}s"
    )
    try:
        from src.wandb_logger import is_wandb_enabled, _start_run

        if is_wandb_enabled():
            run = _start_run(
                name=f"cpsat-recomb-{Path(args.out_csv).stem}" if getattr(args, "out_csv", None) else "cpsat-recomb",
                job_type="cpsat-recomb",
                group="cpsat-recomb",
                tags=["cpsat", "recomb"],
                config={"puzzles": summary["puzzles"], "bridges": bool(args.bridges)},
            )
            if run is not None:
                metrics = {
                    "recomb/puzzles": summary["puzzles"],
                    "recomb/valid": summary["valid"],
                    "recomb/best_input_union_ops": tot_in,
                    "recomb/recombined_ops": tot_out,
                    "recomb/delta": tot_out - tot_in,
                    "recomb/ops_per_target": summary["ops_per_target"],
                    "recomb/improved_puzzles": improved_cnt,
                    "recomb/puzzles_using_bridges": bridges_used_puzzles,
                    "recomb/wall_sec": summary["wall_sec"],
                }
                run.log(metrics)
                for k, v in metrics.items():
                    run.summary[k] = v
                run.finish()
    except Exception:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
