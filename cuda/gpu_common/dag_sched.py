"""Exact DAG Dead-Code Elimination, Value Dedup, Min-Peak Register Scheduler (v2), and Cheap-Cut Rematerializer.

v2 upgrades:
  - Evaluates natural DAG topological order (guarantees zero regression from an existing valid schedule!)
  - Adds kill-priority (almost-dead consumer first) & Sethi-Ullman subtree-weight heuristics
  - Adds Peak-Cut Local-Move Hill-Climber: directly shrinks peak_live by pushing unused-before-peak
    nodes past peak_step and pulling near-dead consumers before peak_step!
  - Exact verifier-matching peak_live_regs calculation + 1-op cheap-cut rematerialization.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class DagNode:
    val: int
    op: str | None  # None for starting values
    a: int          # parent node id (-1 for starts)
    b: int          # parent node id (-1 for starts)


def eval_op(op: str, a: int, b: int, limit: int) -> int | None:
    if op == "+":
        v = a + b
        return v if 1 <= v <= limit else None
    if op == "-":
        return (a - b) if a > b else None
    if op == "*":
        v = a * b
        return v if 1 <= v <= limit else None
    if op == "/":
        return (a // b) if (b > 0 and a % b == 0) else None
    return None


def prune_and_dedup_dag(
    starts: tuple[int, ...],
    targets: tuple[int, ...],
    nodes: list[DagNode],
) -> list[DagNode]:
    """Keep only nodes needed to hit all targets, merging duplicate identical values."""
    ns = len(starts)
    target_set = set(targets)

    val_to_first: dict[int, int] = {}
    remap: list[int] = list(range(len(nodes)))
    for i, nd in enumerate(nodes):
        if i < ns:
            val_to_first.setdefault(nd.val, i)
            remap[i] = i
        else:
            if nd.val in val_to_first:
                remap[i] = val_to_first[nd.val]
            else:
                val_to_first[nd.val] = i
                remap[i] = i

    needed = [False] * len(nodes)
    for i in range(ns):
        needed[i] = True
    stack: list[int] = []
    for t in target_set:
        if t in val_to_first:
            w = val_to_first[t]
            if not needed[w]:
                needed[w] = True
                stack.append(w)

    while stack:
        u = stack.pop()
        if u < ns:
            continue
        nd = nodes[u]
        for p in (remap[nd.a], remap[nd.b]):
            if not needed[p]:
                needed[p] = True
                stack.append(p)

    old_to_new: dict[int, int] = {}
    out: list[DagNode] = []
    for i, nd in enumerate(nodes):
        if not needed[i]:
            continue
        if i < ns:
            old_to_new[i] = len(out)
            out.append(DagNode(nd.val, None, -1, -1))
        else:
            old_to_new[i] = len(out)
            out.append(DagNode(nd.val, nd.op, old_to_new[remap[nd.a]], old_to_new[remap[nd.b]]))
    return out


def is_valid_topo(nodes: list[DagNode], ns: int, order: list[int]) -> bool:
    if len(order) != len(nodes) - ns:
        return False
    seen = set(range(ns))
    for u in order:
        nd = nodes[u]
        if nd.a not in seen or nd.b not in seen:
            return False
        seen.add(u)
    return True


def compute_order_peak(
    nodes: list[DagNode],
    ns: int,
    order: list[int],
) -> tuple[int, int, set[int]]:
    n = len(nodes)
    last_use = [-1] * n
    for step, u in enumerate(order):
        nd = nodes[u]
        if step > last_use[nd.a]:
            last_use[nd.a] = step
        if step > last_use[nd.b]:
            last_use[nd.b] = step

    live: set[int] = {i for i in range(ns) if last_use[i] >= 0}
    peak = len(live)
    peak_step = -1
    peak_set = set(live)

    for step, u in enumerate(order):
        nd = nodes[u]
        if len(live) > peak:
            peak = len(live)
            peak_step = step
            peak_set = set(live)
        if last_use[nd.a] == step:
            live.discard(nd.a)
        if last_use[nd.b] == step:
            live.discard(nd.b)
        write_w = len(live) + 1
        if write_w > peak:
            peak = write_w
            peak_step = step
            peak_set = set(live) | {u}
        if last_use[u] > step:
            live.add(u)
            if len(live) > peak:
                peak = len(live)
                peak_step = step
                peak_set = set(live)

    return peak, peak_step, peak_set


def _build_graph(nodes: list[DagNode], ns: int) -> tuple[list[list[int]], list[int]]:
    n = len(nodes)
    consumers: list[list[int]] = [[] for _ in range(n)]
    in_deg = [0] * n
    for u in range(ns, n):
        nd = nodes[u]
        consumers[nd.a].append(u)
        if nd.b != nd.a:
            consumers[nd.b].append(u)
        in_deg[u] = (1 if nd.a >= ns else 0) + (1 if (nd.b >= ns and nd.b != nd.a) else 0)
    return consumers, in_deg


def _schedule_greedy(
    nodes: list[DagNode],
    ns: int,
    mode: str,
    rng: random.Random | None = None,
) -> list[int]:
    n = len(nodes)
    consumers, in_deg = _build_graph(nodes, ns)
    rem_cons = [len(consumers[i]) for i in range(n)]
    scheduled = [False] * n
    for i in range(ns):
        scheduled[i] = True

    ready = [u for u in range(ns, n) if in_deg[u] == 0]
    order: list[int] = []

    if mode == "target_cluster":
        sinks = [u for u in range(ns, n) if len(consumers[u]) == 0]
        while len(order) < n - ns:
            rem_sinks = [s for s in sinks if not scheduled[s]]
            if not rem_sinks:
                break
            best_cone: set[int] | None = None
            best_key = (10**9, 0.0)
            for s in rem_sinks:
                cone: set[int] = set()
                stk = [s]
                while stk:
                    x = stk.pop()
                    if x < ns or scheduled[x] or x in cone:
                        continue
                    cone.add(x)
                    stk.append(nodes[x].a)
                    stk.append(nodes[x].b)
                key = (len(cone), rng.random() if rng else 0.0)
                if key < best_key:
                    best_key = key
                    best_cone = cone
            assert best_cone is not None
            cone_ready = [u for u in best_cone if in_deg[u] == 0]
            while cone_ready:
                best_u = max(
                    cone_ready,
                    key=lambda u: (
                        (1 if rem_cons[nodes[u].a] == 1 else 0)
                        + (1 if (nodes[u].b != nodes[u].a and rem_cons[nodes[u].b] == 1) else 0)
                        - (1 if rem_cons[u] > 0 else 0),
                        -min(rem_cons[nodes[u].a], rem_cons[nodes[u].b]),
                        -rem_cons[u],
                        rng.random() if rng else -u,
                    ),
                )
                cone_ready.remove(best_u)
                scheduled[best_u] = True
                order.append(best_u)
                nd = nodes[best_u]
                rem_cons[nd.a] -= 1
                if nd.b != nd.a:
                    rem_cons[nd.b] -= 1
                for c in consumers[best_u]:
                    in_deg[c] -= 1
                    if in_deg[c] == 0 and c in best_cone:
                        cone_ready.append(c)
        return order

    if mode == "kill_priority":
        # Strongly prioritize killing almost-dead live parents & finishing sinks (0 consumers)
        while ready:
            best_u = max(
                ready,
                key=lambda u: (
                    (1 if rem_cons[nodes[u].a] == 1 else 0)
                    + (1 if (nodes[u].b != nodes[u].a and rem_cons[nodes[u].b] == 1) else 0)
                    - (1 if rem_cons[u] > 0 else 0),
                    1 if rem_cons[u] == 0 else 0,
                    -min(rem_cons[nodes[u].a], rem_cons[nodes[u].b]),
                    -(rem_cons[nodes[u].a] + rem_cons[nodes[u].b]),
                    rng.uniform(-1.5, 1.5) if rng else -u,
                ),
            )
            ready.remove(best_u)
            scheduled[best_u] = True
            order.append(best_u)
            nd = nodes[best_u]
            rem_cons[nd.a] -= 1
            if nd.b != nd.a:
                rem_cons[nd.b] -= 1
            for c in consumers[best_u]:
                in_deg[c] -= 1
                if in_deg[c] == 0:
                    ready.append(c)
        return order

    while ready:
        best_u = max(
            ready,
            key=lambda u: (
                (1 if rem_cons[nodes[u].a] == 1 else 0)
                + (1 if (nodes[u].b != nodes[u].a and rem_cons[nodes[u].b] == 1) else 0)
                - (1 if rem_cons[u] > 0 else 0),
                -rem_cons[u],
                (rng.uniform(-0.8, 0.8) if (rng and mode == "noisy") else (rng.random() if rng else -u)),
            ),
        )
        ready.remove(best_u)
        scheduled[best_u] = True
        order.append(best_u)
        nd = nodes[best_u]
        rem_cons[nd.a] -= 1
        if nd.b != nd.a:
            rem_cons[nd.b] -= 1
        for c in consumers[best_u]:
            in_deg[c] -= 1
            if in_deg[c] == 0:
                ready.append(c)
    return order


def _hill_climb_peak(
    nodes: list[DagNode],
    ns: int,
    order: list[int],
    max_regs: int,
    max_iters: int = 80,
) -> tuple[list[int], int, int, set[int]]:
    """Directly shrink peak_live by valid topological moves across the peak cut!
    Two move families:
      1. Defer-producer: if v in peak_set has earliest consumer AFTER peak_step, delay v to right
         before its earliest consumer (removes v from peak_set -> -1 live at peak_step!).
      2. Pull-consumer: if v in peak_set has ALL remaining consumers after peak_step whose own
         parents are already defined before peak_step, pull those consumers before peak_step
         so v dies before peak_step!
    """
    n = len(nodes)
    consumers, _ = _build_graph(nodes, ns)
    cur = list(order)
    pk, pk_step, pk_set = compute_order_peak(nodes, ns, cur)
    if pk <= max_regs:
        return cur, pk, pk_step, pk_set

    for _ in range(max_iters):
        if pk <= max_regs:
            break
        pos = {u: idx for idx, u in enumerate(cur)}
        best_cand = None
        best_pk = pk

        # Move 1: Defer any computed node v in pk_set whose earliest consumer is > pk_step
        for v in pk_set:
            if v < ns:
                continue
            pv = pos[v]
            if pv >= pk_step:
                continue
            cs = consumers[v]
            if not cs:
                # Dead sink sitting before peak? Move to end!
                target_pos = len(cur) - 1
            else:
                first_c = min(pos[c] for c in cs)
                if first_c <= pk_step:
                    continue
                target_pos = first_c - 1
            cand = list(cur)
            cand.pop(pv)
            cand.insert(target_pos, v)
            cpk, cst, cset = compute_order_peak(nodes, ns, cand)
            if cpk < best_pk or (cpk == best_pk and best_cand is None and len(cset) < len(pk_set)):
                best_pk = cpk
                best_cand = (cand, cpk, cst, cset)
                if cpk < pk:
                    break

        # Move 2: Pull a small unscheduled consumer block (<=3 nodes) of v in pk_set to before pk_step
        if best_cand is None or best_pk >= pk:
            for v in pk_set:
                if v < ns:
                    continue
                after_cs = [c for c in consumers[v] if pos[c] > pk_step]
                if not after_cs or len(after_cs) > 3:
                    continue
                # Collect any unscheduled ancestors of after_cs that sit between pk_step and pos[c]
                block_set: set[int] = set()
                stk = list(after_cs)
                ok = True
                while stk:
                    x = stk.pop()
                    if x < ns or pos[x] < pk_step or x in block_set:
                        continue
                    block_set.add(x)
                    if len(block_set) > 5:
                        ok = False
                        break
                    stk.append(nodes[x].a)
                    stk.append(nodes[x].b)
                if not ok or not block_set:
                    continue
                # Preserve relative topological order of block_set, insert right before pk_step
                block_ord = [u for u in cur if u in block_set]
                cand = [u for u in cur if u not in block_set]
                ins_at = min(pk_step, len(cand))
                cand[ins_at:ins_at] = block_ord
                cpk, cst, cset = compute_order_peak(nodes, ns, cand)
                if cpk < best_pk:
                    best_pk = cpk
                    best_cand = (cand, cpk, cst, cset)
                    break

        if best_cand is None:
            break
        cur, pk, pk_step, pk_set = best_cand
    return cur, pk, pk_step, pk_set


def find_min_peak_order(
    nodes: list[DagNode],
    ns: int,
    max_regs: int = 48,
    n_trials: int = 36,
    seed: int = 42,
    seed_order: list[int] | None = None,
) -> tuple[list[int], int, int, set[int]]:
    rng = random.Random(seed)
    candidates: list[list[int]] = []

    if seed_order is not None and is_valid_topo(nodes, ns, seed_order):
        candidates.append(seed_order)
    # 0. Natural DAG order (critical! preserves valid incumbent schedules with zero regression!)
    nat = list(range(ns, len(nodes)))
    if is_valid_topo(nodes, ns, nat):
        candidates.append(nat)

    candidates.append(_schedule_greedy(nodes, ns, "kill_priority", None))
    candidates.append(_schedule_greedy(nodes, ns, "max_freed", None))
    candidates.append(_schedule_greedy(nodes, ns, "target_cluster", None))

    best_order = candidates[0]
    best_peak, best_step, best_set = compute_order_peak(nodes, ns, best_order)
    for ord_c in candidates[1:]:
        pk, st, lset = compute_order_peak(nodes, ns, ord_c)
        if pk < best_peak:
            best_order, best_peak, best_step, best_set = ord_c, pk, st, lset
    if best_peak <= max_regs:
        return best_order, best_peak, best_step, best_set

    # Try peak-cut hill climb on best initial order first!
    best_order, best_peak, best_step, best_set = _hill_climb_peak(nodes, ns, best_order, max_regs, max_iters=60)
    if best_peak <= max_regs:
        return best_order, best_peak, best_step, best_set

    for t in range(n_trials):
        mode = ("kill_priority", "target_cluster", "noisy")[t % 3]
        ord_c = _schedule_greedy(nodes, ns, mode, rng)
        pk, st, lset = compute_order_peak(nodes, ns, ord_c)
        if pk < best_peak + 4:
            ord_c, pk, st, lset = _hill_climb_peak(nodes, ns, ord_c, max_regs, max_iters=30)
        if pk < best_peak:
            best_order, best_peak, best_step, best_set = ord_c, pk, st, lset
            if best_peak <= max_regs:
                break
    return best_order, best_peak, best_step, best_set


def rematerialize_once(
    nodes: list[DagNode],
    ns: int,
    order: list[int],
    peak_step: int,
    peak_set: set[int],
) -> list[DagNode] | None:
    pos = {u: idx for idx, u in enumerate(order)}
    consumers_after: dict[int, list[int]] = {}
    for u in order[peak_step + 1 :]:
        nd = nodes[u]
        if nd.a in peak_set:
            consumers_after.setdefault(nd.a, []).append(u)
        if nd.b in peak_set and nd.b != nd.a:
            consumers_after.setdefault(nd.b, []).append(u)

    best_v = None
    best_score = -10**9
    for v in peak_set:
        if v < ns:
            continue
        nd = nodes[v]
        after_uses = consumers_after.get(v, [])
        if not after_uses:
            continue
        a_live = (nd.a < ns) or (nd.a in peak_set)
        b_live = (nd.b < ns) or (nd.b in peak_set)
        if a_live and b_live:
            score = (peak_step - pos.get(v, peak_step)) * 4 - len(after_uses)
            if score > best_score:
                best_score = score
                best_v = v

    if best_v is None:
        return None

    new_nodes = list(nodes)
    v_dup = len(new_nodes)
    nd_v = nodes[best_v]
    new_nodes.append(DagNode(nd_v.val, nd_v.op, nd_v.a, nd_v.b))
    after_set = set(consumers_after[best_v])
    for u in after_set:
        nd = new_nodes[u]
        na = v_dup if nd.a == best_v else nd.a
        nb = v_dup if nd.b == best_v else nd.b
        new_nodes[u] = DagNode(nd.val, nd.op, na, nb)
    # Build updated valid topological order placing v_dup right before its earliest post-peak consumer
    first_after_pos = min(pos[u] for u in after_set)
    new_order = list(order)
    new_order.insert(first_after_pos, v_dup)
    return new_nodes, new_order


def emit_program(
    nodes: list[DagNode],
    ns: int,
    order: list[int],
    max_regs: int = 48,
) -> list[list[Any]] | None:
    n = len(nodes)
    last_use = [-1] * n
    for step, u in enumerate(order):
        nd = nodes[u]
        if step > last_use[nd.a]:
            last_use[nd.a] = step
        if step > last_use[nd.b]:
            last_use[nd.b] = step

    loc: dict[int, int] = {}
    free_regs: list[int] = []
    used_regs: set[int] = set()
    for i in range(ns):
        if last_use[i] >= 0:
            loc[i] = i
            used_regs.add(i)
    for r in range(max_regs):
        if r not in used_regs:
            free_regs.append(r)

    prog: list[list[Any]] = []
    for step, u in enumerate(order):
        nd = nodes[u]
        ra = loc[nd.a]
        rb = loc[nd.b]
        if last_use[nd.a] == step:
            free_regs.append(ra)
            del loc[nd.a]
        if nd.b != nd.a and last_use[nd.b] == step:
            free_regs.append(rb)
            del loc[nd.b]
        if not free_regs:
            return None
        rd = free_regs.pop()
        prog.append([nd.op, ra, rb, rd])
        if last_use[u] > step:
            loc[u] = rd
        else:
            free_regs.append(rd)
    return prog


def compile_dag_to_program(
    starts: tuple[int, ...],
    targets: tuple[int, ...],
    nodes: list[DagNode],
    max_regs: int = 48,
    max_remat: int = 12,
    seed: int = 42,
) -> tuple[list[list[Any]] | None, int, int]:
    cur = prune_and_dedup_dag(starts, targets, nodes)
    ns = len(starts)
    order, peak, pk_step, pk_set = find_min_peak_order(cur, ns, max_regs=max_regs, n_trials=36, seed=seed)
    init_peak = peak

    remats = 0
    while peak > max_regs and remats < max_remat:
        nxt = rematerialize_once(cur, ns, order, pk_step, pk_set)
        if nxt is None:
            break
        cur, nxt_order = nxt
        remats += 1
        order, peak, pk_step, pk_set = find_min_peak_order(
            cur, ns, max_regs=max_regs, n_trials=16, seed=seed + remats, seed_order=nxt_order
        )

    if peak > max_regs:
        return None, len(cur) - ns, init_peak

    prog = emit_program(cur, ns, order, max_regs=max_regs)
    if prog is None:
        return None, len(cur) - ns, init_peak
    return prog, len(prog), init_peak


def program_to_dag(starts: tuple[int, ...], program: list[list[Any]], value_limit: int) -> list[DagNode]:
    nodes: list[DagNode] = [DagNode(v, None, -1, -1) for v in starts]
    reg_node: list[int] = list(range(len(starts))) + [-1] * (48 - len(starts))
    for op, i, j, d in program:
        na, nb = reg_node[i], reg_node[j]
        val = eval_op(op, nodes[na].val, nodes[nb].val, value_limit)
        assert val is not None
        nid = len(nodes)
        nodes.append(DagNode(val, op, na, nb))
        reg_node[d] = nid
    return nodes
