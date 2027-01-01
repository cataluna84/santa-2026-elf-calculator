"""Register-pressure-aware DAG scheduler, allocator, rematerializer, and recombiner.

Converts relaxed virtual-register programs (e.g. 49..58 virtual registers from
GPU-BasisBeam's diverse archive) or merged value-DAGs into strictly legal
<=48-register Santa 2026 programs [op, i, j, d], preserving exact competition
semantics:
  - Starting values occupy registers 0..len(starting_values)-1.
  - Read-before-write: d may equal i or j when that source dies at step t.
  - Transient target coverage: once a target value is written to any register,
    it is covered forever and its register can be immediately reused if no
    later instruction reads it.
"""

from __future__ import annotations

import random
import time
from dataclasses import dataclass
from typing import Sequence



@dataclass(frozen=True)
class DagNode:
    """Single value-level SSA node (either a starting value or binary op)."""
    nid: int
    value: int
    op: str | None = None
    src_a: int = -1
    src_b: int = -1
    start_reg: int = -1  # >= 0 iff initial starting_values slot


@dataclass
class ScheduleResult:
    feasible: bool
    program: list[list]
    peak_live: int
    length: int
    remat_added: int = 0
    error: str | None = None


def _eval_op(op: str, a: int, b: int, value_limit: int) -> int:
    if op == "+":
        v = a + b
    elif op == "-":
        if a <= b:
            raise ValueError(f"Illegal subtraction {a} - {b}")
        v = a - b
    elif op == "*":
        v = a * b
    elif op == "/":
        if b <= 0 or a % b != 0:
            raise ValueError(f"Illegal division {a} / {b}")
        v = a // b
    else:
        raise ValueError(f"Unknown op {op!r}")
    if v < 1 or v > value_limit:
        raise ValueError(f"Value {v} out of [1, {value_limit}]")
    return v


def program_to_dag(
    starting_values: Sequence[int],
    targets: Sequence[int],
    program: Sequence[Sequence],
    value_limit: int,
    max_vregs: int = 128,
    allow_cse: bool = True,
) -> tuple[list[DagNode], set[int]]:
    """Replay a virtual-register program (<= max_vregs) into a dead-code-pruned SSA DAG.

    Returns (nodes, required_target_nids). Starting values occupy node ids 0..S-1.
    CSE merges duplicate produced values to their earliest node id.
    """
    target_set = set(targets)
    nodes: list[DagNode] = []
    val_to_nid: dict[int, int] = {}
    reg_to_nid: list[int | None] = [None] * max(max_vregs, len(starting_values))

    for idx, sv in enumerate(starting_values):
        nid = len(nodes)
        nodes.append(DagNode(nid=nid, value=int(sv), start_reg=idx))
        if int(sv) not in val_to_nid:
            val_to_nid[int(sv)] = nid
        reg_to_nid[idx] = nid

    for step, inst in enumerate(program):
        op, i, j, d = inst[0], int(inst[1]), int(inst[2]), int(inst[3])
        if max(i, j, d) >= len(reg_to_nid):
            reg_to_nid.extend([None] * (max(i, j, d) + 1 - len(reg_to_nid)))
        na = reg_to_nid[i]
        nb = reg_to_nid[j]
        if na is None or nb is None:
            raise ValueError(f"Step {step}: undefined virtual register ({i}, {j})")
        val = _eval_op(op, nodes[na].value, nodes[nb].value, value_limit)
        if allow_cse and val in val_to_nid:
            reg_to_nid[d] = val_to_nid[val]
        else:
            nid = len(nodes)
            nodes.append(DagNode(nid=nid, value=val, op=op, src_a=na, src_b=nb))
            if val not in val_to_nid:
                val_to_nid[val] = nid
            reg_to_nid[d] = nid

    missing = target_set - set(val_to_nid.keys())
    if missing:
        raise ValueError(f"Program missed {len(missing)} targets (e.g. {sorted(missing)[:3]})")

    # Backward reachability from all target nodes + all starting values
    keep: set[int] = set(range(len(starting_values)))
    stack = [val_to_nid[t] for t in target_set]
    while stack:
        cur = stack.pop()
        if cur in keep:
            continue
        keep.add(cur)
        nd = nodes[cur]
        if nd.op is not None:
            stack.append(nd.src_a)
            stack.append(nd.src_b)

    # Compact node ids preserving topological order (starts stay 0..S-1)
    ordered_old = sorted(keep)
    old_to_new = {old: idx for idx, old in enumerate(ordered_old)}
    compact: list[DagNode] = []
    for old in ordered_old:
        nd = nodes[old]
        if nd.op is None:
            compact.append(DagNode(nid=old_to_new[old], value=nd.value, start_reg=nd.start_reg))
        else:
            compact.append(
                DagNode(
                    nid=old_to_new[old],
                    value=nd.value,
                    op=nd.op,
                    src_a=old_to_new[nd.src_a],
                    src_b=old_to_new[nd.src_b],
                )
            )
    target_nids = {old_to_new[val_to_nid[t]] for t in target_set}
    return compact, target_nids


def _build_children(nodes: Sequence[DagNode]) -> tuple[list[list[int]], list[int]]:
    n = len(nodes)
    children: list[list[int]] = [[] for _ in range(n)]
    out_deg = [0] * n
    for nd in nodes:
        if nd.op is not None:
            children[nd.src_a].append(nd.nid)
            out_deg[nd.src_a] += 1
            if nd.src_b != nd.src_a:
                children[nd.src_b].append(nd.nid)
                out_deg[nd.src_b] += 1
    return children, out_deg


def _compute_order_peak_and_allocate(
    nodes: Sequence[DagNode],
    order: Sequence[int],
    n_starts: int,
    reg_cap: int,
) -> tuple[int, list[list] | None]:
    """Exact read-before-write allocation for a topological op order.

    Returns (peak_live_regs, program_or_None_if_peak_exceeds_reg_cap).
    """
    n = len(nodes)
    last_use = [-1] * n
    for pos, nid in enumerate(order):
        nd = nodes[nid]
        if pos > last_use[nd.src_a]:
            last_use[nd.src_a] = pos
        if pos > last_use[nd.src_b]:
            last_use[nd.src_b] = pos

    # Only starting values that are actually read occupy live slots; others can be overwritten immediately.
    live_nids: set[int] = {s for s in range(n_starts) if last_use[s] >= 0}
    peak_live = len(live_nids)

    nid_to_reg: dict[int, int] = {s: s for s in range(n_starts)}
    reg_owner: list[int | None] = [None] * reg_cap
    for s in range(n_starts):
        if s < reg_cap:
            reg_owner[s] = s if last_use[s] >= 0 else None

    program: list[list] = []
    alloc_ok = peak_live <= reg_cap

    for pos, nid in enumerate(order):
        nd = nodes[nid]
        ra = nid_to_reg.get(nd.src_a, -1)
        rb = nid_to_reg.get(nd.src_b, -1)

        # Sources dying at this exact step can be overwritten by d (read-before-write)
        dying_a = last_use[nd.src_a] == pos
        dying_b = last_use[nd.src_b] == pos

        # Exact live width during step pos:
        # Before write: |live_nids| (includes src_a, src_b)
        # After releasing dying sources and adding nid (if nid has any consumer, or transient write):
        surviving = len(live_nids) - (1 if dying_a else 0) - (1 if (dying_b and nd.src_b != nd.src_a) else 0)
        write_width = surviving + 1
        step_peak = max(len(live_nids), write_width)
        if step_peak > peak_live:
            peak_live = step_peak

        # Update abstract liveness
        if dying_a:
            live_nids.discard(nd.src_a)
        if dying_b:
            live_nids.discard(nd.src_b)
        if last_use[nid] > pos:
            live_nids.add(nid)

        if not alloc_ok:
            continue
        if step_peak > reg_cap:
            alloc_ok = False
            continue

        # Release dying source registers before picking destination d (self-overwrite legal)
        freed_regs: list[int] = []
        if dying_a and ra >= 0:
            reg_owner[ra] = None
            freed_regs.append(ra)
        if dying_b and nd.src_b != nd.src_a and rb >= 0:
            reg_owner[rb] = None
            freed_regs.append(rb)

        dst_reg = -1
        if freed_regs:
            dst_reg = freed_regs[0]
        else:
            for r in range(reg_cap):
                if reg_owner[r] is None:
                    dst_reg = r
                    break

        if dst_reg < 0:
            alloc_ok = False
            continue

        program.append([nd.op, ra, rb, dst_reg])
        nid_to_reg[nid] = dst_reg
        # Transient targets with no future consumers do NOT hold dst_reg after this step
        if last_use[nid] > pos:
            reg_owner[dst_reg] = nid
        else:
            reg_owner[dst_reg] = None

    return peak_live, (program if alloc_ok else None)


def _greedy_topo_order(
    nodes: Sequence[DagNode],
    target_nids: set[int],
    n_starts: int,
    strategy: str,
    rng: random.Random | None = None,
) -> list[int]:
    """Generate one register-pressure-minimizing topological order of op nodes."""
    n = len(nodes)
    children, rem_uses = _build_children(nodes)
    in_deg = [0] * n
    ready: list[int] = []

    for nd in nodes:
        if nd.op is not None:
            deps = 1 if nd.src_a == nd.src_b else 2
            # Starting values are already available at t=0
            if nd.src_a < n_starts:
                deps -= 1
            if nd.src_b != nd.src_a and nd.src_b < n_starts:
                deps -= 1
            in_deg[nd.nid] = deps
            if deps == 0:
                ready.append(nd.nid)

    # Bottom-up subtree height / Sethi-Ullman register demand estimate
    su = [1] * n
    for nd in nodes:
        if nd.op is not None:
            sa, sb = su[nd.src_a], su[nd.src_b]
            su[nd.nid] = (sa + 1) if sa == sb else max(sa, sb)

    order: list[int] = []
    # Track remaining consumer count per node to detect exact deaths
    rem = list(rem_uses)

    while ready:
        best_idx = 0
        best_key: tuple = (-10**9,)
        for idx, nid in enumerate(ready):
            nd = nodes[nid]
            kills = 0
            if rem[nd.src_a] == 1:
                kills += 1
            if nd.src_b != nd.src_a and rem[nd.src_b] == 1:
                kills += 1
            is_leaf_sink = 1 if rem[nid] == 0 else 0
            is_target = 1 if nid in target_nids else 0
            # Net change in live set: + (0 if sink else 1) - kills
            delta_live = (0 if is_leaf_sink else 1) - kills
            jitter = rng.random() * 0.75 if rng is not None else 0.0

            if strategy == "min_delta":
                key = (-delta_live, is_leaf_sink, kills, -su[nid], jitter)
            elif strategy == "target_drain":
                key = (is_leaf_sink, -delta_live, is_target, kills, jitter)
            elif strategy == "sethi_ullman":
                key = (-delta_live, su[nid], is_leaf_sink, kills, jitter)
            else:
                key = (-delta_live + jitter, is_leaf_sink, kills, -rem[nid])

            if key > best_key:
                best_key = key
                best_idx = idx

        chosen = ready.pop(best_idx)
        order.append(chosen)
        nd = nodes[chosen]
        rem[nd.src_a] -= 1
        if nd.src_b != nd.src_a:
            rem[nd.src_b] -= 1

        for ch in children[chosen]:
            in_deg[ch] -= 1
            if in_deg[ch] == 0:
                ready.append(ch)

    return order


def _try_rematerialize_once(
    nodes: list[DagNode],
    order: list[int],
    n_starts: int,
) -> list[DagNode] | None:
    """Split the live range of one cheap recomputable node crossing the peak window.

    A node u is cheap-recomputable if u.op is not None and both its inputs (u.src_a, u.src_b)
    are starting values (< n_starts) or already live at the late consumer position.
    Duplicating u just before its latest consumer shortens u's live range across the peak
    at the cost of +1 instruction.
    """
    n = len(nodes)
    pos_of = {nid: p for p, nid in enumerate(order)}
    uses_of: dict[int, list[int]] = {i: [] for i in range(n)}
    for p, nid in enumerate(order):
        nd = nodes[nid]
        uses_of[nd.src_a].append(p)
        if nd.src_b != nd.src_a:
            uses_of[nd.src_b].append(p)

    # Locate the peak-live step
    live: set[int] = {s for s in range(n_starts) if uses_of[s]}
    peak_val = len(live)
    peak_pos = -1
    peak_live_set: set[int] = set(live)

    for p, nid in enumerate(order):
        nd = nodes[nid]
        if len(live) > peak_val:
            peak_val = len(live)
            peak_pos = p
            peak_live_set = set(live)
        if uses_of[nd.src_a] and uses_of[nd.src_a][-1] == p:
            live.discard(nd.src_a)
        if uses_of[nd.src_b] and uses_of[nd.src_b][-1] == p:
            live.discard(nd.src_b)
        if uses_of[nid] and uses_of[nid][-1] > p:
            live.add(nid)
            if len(live) > peak_val:
                peak_val = len(live)
                peak_pos = p
                peak_live_set = set(live)

    if peak_pos < 0:
        return None

    # Find a non-start node live across peak_pos whose inputs are starting values
    # and whose uses split cleanly into early (<= peak_pos) and late (> peak_pos),
    # or whose single/all uses are late (> peak_pos) while defined early (< peak_pos).
    best_cand: tuple[int, int, list[int]] | None = None
    for u in peak_live_set:
        if u < n_starts:
            continue
        nd = nodes[u]
        if nd.op is None:
            continue
        # Split uses strictly across peak_pos: early (<= peak_pos) stay on u so u dies
        # at or before peak_pos, while late (> peak_pos) move to a fresh clone computed later.
        early_uses = [p for p in uses_of[u] if p <= peak_pos]
        late_uses = [p for p in uses_of[u] if p > peak_pos]
        if not early_uses or not late_uses:
            continue
        # Allow remat if both parents are starts OR both parents stay live past the last late use
        a_avail = (nd.src_a < n_starts) or (uses_of[nd.src_a] and uses_of[nd.src_a][-1] >= late_uses[-1])
        b_avail = (nd.src_b < n_starts) or (uses_of[nd.src_b] and uses_of[nd.src_b][-1] >= late_uses[-1])
        if a_avail and b_avail:
            span = late_uses[0] - early_uses[-1]
            score = span - 10 * len(late_uses) + (20 if (nd.src_a < n_starts and nd.src_b < n_starts) else 5)
            if best_cand is None or score > best_cand[0]:
                best_cand = (score, u, late_uses)

    if best_cand is None:
        return None

    _, u, late_uses = best_cand
    new_nodes = list(nodes)
    u_nd = nodes[u]
    clone_id = len(new_nodes)
    new_nodes.append(
        DagNode(nid=clone_id, value=u_nd.value, op=u_nd.op, src_a=u_nd.src_a, src_b=u_nd.src_b)
    )
    late_set = {order[p] for p in late_uses}
    for idx, nd in enumerate(new_nodes):
        if nd.nid in late_set and nd.op is not None:
            na = clone_id if nd.src_a == u else nd.src_a
            nb = clone_id if nd.src_b == u else nd.src_b
            new_nodes[idx] = DagNode(nid=nd.nid, value=nd.value, op=nd.op, src_a=na, src_b=nb)
    return new_nodes


def schedule_dag_to_cap(
    nodes: list[DagNode],
    target_nids: set[int],
    n_starts: int,
    reg_cap: int = 48,
    *,
    n_restarts: int = 24,
    max_remat: int = 12,
    seed: int = 42,
) -> ScheduleResult:
    """Schedule & allocate a value DAG into <= reg_cap registers (with bounded remat)."""
    rng = random.Random(seed)
    cur_nodes = list(nodes)
    remat_added = 0

    for remat_round in range(max_remat + 1):
        best_peak = 10**9
        best_order: list[int] | None = None
        best_prog: list[list] | None = None

        # Always evaluate the original topological order when acyclic-by-id so rescheduling
        # never degrades peak_live below an already-feasible input program.
        if all((nd.op is None) or (nd.src_a < nd.nid and nd.src_b < nd.nid) for nd in cur_nodes):
            orig_order = [nd.nid for nd in cur_nodes if nd.op is not None]
            pk, prog = _compute_order_peak_and_allocate(cur_nodes, orig_order, n_starts, reg_cap)
            if pk < best_peak or (pk == best_peak and prog is not None and best_prog is None):
                best_peak = pk
                best_order = orig_order
                best_prog = prog

        strategies = ["min_delta", "target_drain", "sethi_ullman"]
        for s in strategies:
            order = _greedy_topo_order(cur_nodes, target_nids, n_starts, s, rng=None)
            pk, prog = _compute_order_peak_and_allocate(cur_nodes, order, n_starts, reg_cap)
            if pk < best_peak or (pk == best_peak and prog is not None and best_prog is None):
                best_peak = pk
                best_order = order
                best_prog = prog

        for _ in range(n_restarts):
            s = strategies[rng.randrange(len(strategies))]
            order = _greedy_topo_order(cur_nodes, target_nids, n_starts, s, rng=rng)
            pk, prog = _compute_order_peak_and_allocate(cur_nodes, order, n_starts, reg_cap)
            if pk < best_peak or (pk == best_peak and prog is not None and best_prog is None):
                best_peak = pk
                best_order = order
                best_prog = prog

        if best_prog is not None:
            return ScheduleResult(
                feasible=True,
                program=best_prog,
                peak_live=best_peak,
                length=len(best_prog),
                remat_added=remat_added,
            )

        if remat_round == max_remat or best_order is None:
            return ScheduleResult(
                feasible=False,
                program=[],
                peak_live=best_peak,
                length=len(cur_nodes) - n_starts,
                remat_added=remat_added,
                error=f"Peak live {best_peak} > reg_cap {reg_cap} after {remat_added} remats",
            )

        remat_nodes = _try_rematerialize_once(cur_nodes, best_order, n_starts)
        if remat_nodes is None:
            return ScheduleResult(
                feasible=False,
                program=[],
                peak_live=best_peak,
                length=len(cur_nodes) - n_starts,
                remat_added=remat_added,
                error=f"No rematerializable node found at peak_live {best_peak} > {reg_cap}",
            )
        cur_nodes = remat_nodes
        remat_added += 1

    return ScheduleResult(False, [], 999, 0, remat_added, "Unreachable")


def reschedule_program(
    starting_values: Sequence[int],
    targets: Sequence[int],
    program: Sequence[Sequence],
    value_limit: int,
    reg_cap: int = 48,
    *,
    max_vregs: int = 64,
    n_restarts: int = 24,
    max_remat: int = 12,
    seed: int = 42,
) -> ScheduleResult:
    """End-to-end conversion from a virtual-register program (<= max_vregs) to <= reg_cap."""
    nodes, target_nids = program_to_dag(
        starting_values, targets, program, value_limit, max_vregs=max_vregs, allow_cse=True
    )
    res = schedule_dag_to_cap(
        nodes, target_nids, len(starting_values), reg_cap=reg_cap,
        n_restarts=n_restarts, max_remat=max_remat, seed=seed,
    )
    if res.feasible:
        return res
    # Fallback without global CSE so intentionally localized per-target values stay short-lived!
    nodes2, target_nids2 = program_to_dag(
        starting_values, targets, program, value_limit, max_vregs=max_vregs, allow_cse=False
    )
    return schedule_dag_to_cap(
        nodes2, target_nids2, len(starting_values), reg_cap=reg_cap,
        n_restarts=n_restarts, max_remat=max_remat, seed=seed + 17,
    )


def recombine_programs(
    starting_values: Sequence[int],
    targets: Sequence[int],
    programs: Sequence[Sequence[Sequence]],
    value_limit: int,
    reg_cap: int = 48,
    *,
    max_vregs: int = 64,
    seed: int = 42,
    deadline: float | None = None,
) -> ScheduleResult:
    """Cross-recipe DAG recombination across multiple diverse archive programs.

    Extracts each program's per-value recipe, selects a greedy shared-ancestry
    cover of all targets from the combined recipe pool, and schedules to <= reg_cap.
    """
    start_set = set(int(v) for v in starting_values)
    target_set = set(int(v) for v in targets)

    # Collect per-value candidate recipes (op, val_a, val_b) from all archive programs
    recipes: dict[int, list[tuple[str, int, int]]] = {}
    for prog in programs:
        try:
            nodes, _ = program_to_dag(
                starting_values, targets, prog, value_limit, max_vregs=max_vregs
            )
        except ValueError:
            continue
        for nd in nodes:
            if nd.op is None:
                continue
            rec = (nd.op, nodes[nd.src_a].value, nodes[nd.src_b].value)
            lst = recipes.setdefault(nd.value, [])
            if rec not in lst:
                lst.append(rec)

    # Compute shortest single-value chain cost (acyclic relaxation)
    cost_est: dict[int, int] = {v: 0 for v in start_set}
    best_rec: dict[int, tuple[str, int, int]] = {}
    for _ in range(64):
        changed = False
        for val, rlist in recipes.items():
            if val in start_set:
                continue
            cur_c = cost_est.get(val, 10**9)
            for op, va, vb in rlist:
                if va not in cost_est or vb not in cost_est:
                    continue
                cand_c = 1 + cost_est[va] + (0 if va == vb else cost_est[vb])
                if cand_c < cur_c:
                    cur_c = cand_c
                    cost_est[val] = cur_c
                    best_rec[val] = (op, va, vb)
                    changed = True
        if not changed:
            break

    # Greedy shared-set selection: pick cheapest marginal-cost target chain one by one.
    # Memoize per fixed selected_vals whenever a subproblem's result did not depend on
    # blocking an outer ancestor in `visiting`, preventing exponential re-expansion on
    # shared-ancestor DAGs (such as Fibonacci addition chains).
    selected_vals: set[int] = set(start_set)
    chosen_recipe: dict[int, tuple[str, int, int]] = {}
    max_expansions = max(4096, len(recipes) * 32)

    remaining = sorted(target_set - selected_vals)
    while remaining:
        if deadline is not None and time.perf_counter() > deadline:
            return ScheduleResult(False, [], 999, 0, 0, "Recombination deadline exceeded")
        memo: dict[int, list[tuple[int, str, int, int]] | None] = {}
        expansions = 0
        budget_hit = False

        def _marginal_chain(
            val: int, visiting: set[int]
        ) -> tuple[list[tuple[int, str, int, int]] | None, set[int]]:
            nonlocal expansions, budget_hit
            if val in selected_vals:
                return [], set()
            if val in memo:
                return memo[val], set()
            if val in visiting:
                return None, {val}
            if val not in recipes:
                memo[val] = None
                return None, set()
            expansions += 1
            if expansions > max_expansions or (deadline is not None and time.perf_counter() > deadline):
                budget_hit = True
                return None, {val}
            visiting.add(val)
            best_chain: list[tuple[int, str, int, int]] | None = None
            blocked_by: set[int] = set()
            for op, va, vb in recipes[val]:
                ca, ba = _marginal_chain(va, visiting)
                blocked_by.update(ba)
                if budget_hit:
                    break
                if ca is None:
                    continue
                if va == vb:
                    cb: list[tuple[int, str, int, int]] | None = []
                else:
                    cb, bb = _marginal_chain(vb, visiting)
                    blocked_by.update(bb)
                    if budget_hit:
                        break
                    if cb is None:
                        continue
                # Deduplicate steps in chain
                merged: list[tuple[int, str, int, int]] = []
                seen: set[int] = set(selected_vals)
                for item in ca + cb + [(val, op, va, vb)]:
                    if item[0] not in seen:
                        seen.add(item[0])
                        merged.append(item)
                if best_chain is None or len(merged) < len(best_chain):
                    best_chain = merged
            visiting.remove(val)
            outer_blocks = blocked_by - {val}
            if not budget_hit and not outer_blocks:
                memo[val] = best_chain
            return best_chain, outer_blocks

        best_t = None
        best_ch = None
        for t in remaining:
            ch, _ = _marginal_chain(t, set())
            if budget_hit:
                break
            if ch is not None and (best_ch is None or len(ch) < len(best_ch)):
                best_ch = ch
                best_t = t
        if budget_hit:
            return ScheduleResult(False, [], 999, 0, 0, "Recombination expansion budget exceeded")
        if best_ch is None or best_t is None:
            return ScheduleResult(False, [], 999, 0, 0, "Recombination failed to cover all targets")
        for val, op, va, vb in best_ch:
            selected_vals.add(val)
            chosen_recipe[val] = (op, va, vb)
        remaining = [t for t in remaining if t not in selected_vals]

    # Build clean SSA DAG in topological order
    nodes: list[DagNode] = []
    val_to_nid: dict[int, int] = {}
    for idx, sv in enumerate(starting_values):
        nid = len(nodes)
        nodes.append(DagNode(nid=nid, value=int(sv), start_reg=idx))
        if int(sv) not in val_to_nid:
            val_to_nid[int(sv)] = nid

    pending = set(chosen_recipe.keys()) - set(val_to_nid.keys())
    while pending:
        progressed = False
        for val in sorted(pending):
            op, va, vb = chosen_recipe[val]
            if va in val_to_nid and vb in val_to_nid:
                nid = len(nodes)
                nodes.append(
                    DagNode(nid=nid, value=val, op=op, src_a=val_to_nid[va], src_b=val_to_nid[vb])
                )
                val_to_nid[val] = nid
                pending.remove(val)
                progressed = True
        if not progressed:
            return ScheduleResult(False, [], 999, 0, 0, "Cycle in recombined recipe DAG")

    target_nids = {val_to_nid[t] for t in target_set}
    return schedule_dag_to_cap(
        nodes, target_nids, len(starting_values), reg_cap=reg_cap, seed=seed
    )
