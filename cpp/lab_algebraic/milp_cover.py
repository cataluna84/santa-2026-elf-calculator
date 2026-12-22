#!/usr/bin/env python3
"""Exact Acyclic Shared-DAG Steiner-Hypergraph MILP Solver (HiGHS via scipy.optimize.milp).

Eliminates inverse-recipe cycle soup (a=v-b vs v=a+b) upfront via strict topological
rank orientation + exact MTZ continuous order variables on target-to-target chains,
with Generalized Subtour Elimination fallback cuts if any residual cycle appears.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import deque

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csc_matrix


def load_hypergraph(path: str):
    with open(path, "r", encoding="utf-8") as f:
        header = f.readline().split()
        n = int(header[0])
        m = int(header[1])
        ub_ops = int(header[2]) if len(header) >= 3 else -1
        num_priority = int(header[3]) if len(header) >= 4 else 0
        values = [0] * n
        is_start = [False] * n
        is_target = [False] * n
        for i in range(n):
            parts = f.readline().split()
            values[i] = int(parts[0])
            is_start[i] = parts[1] == "1"
            is_target[i] = parts[2] == "1"
        recipes = []
        for _ in range(m):
            parts = f.readline().split()
            recipes.append((int(parts[0]), int(parts[1]), int(parts[2]), parts[3]))
    return values, is_start, is_target, recipes, ub_ops, num_priority


def compute_node_ranks(
    n: int,
    values: list[int],
    is_start: list[bool],
    recipes: list[tuple[int, int, int, str]],
    num_priority: int,
) -> tuple[list[float], set[int]]:
    """Compute a strictly valid topological arrival rank for every reachable node.

    - Starts have rank 0.
    - If num_priority > 0 (Warm mode: nodes 0..num_priority-1 are starts + head DAG in exact
      execution order), every priority node i gets exact rank 100.0 * i so 100% of head
      recipes are strictly forward!
    - All other nodes get min-depth relaxed rank: rank[v] = min(rank[v], 1.0 + max(rank[a], rank[b])).
    """
    INF = 1e18
    rank = [INF] * n
    for i in range(n):
        if is_start[i]:
            rank[i] = 0.0

    # First compute pure min-depth layers from starts to know exact reachability
    layer = [10**9] * n
    for i in range(n):
        if is_start[i]:
            layer[i] = 0
    changed = True
    iters = 0
    while changed and iters < n + 5:
        changed = False
        iters += 1
        for v, a, b, _ in recipes:
            la, lb = layer[a], layer[b]
            if la < 10**9 and lb < 10**9:
                nl = 1 + (la if la >= lb else lb)
                if nl < layer[v]:
                    layer[v] = nl
                    changed = True

    reach = {i for i in range(n) if layer[i] < 10**9}

    if num_priority > 0:
        # Preserve exact execution order of priority (head) nodes!
        for i in range(min(num_priority, n)):
            if i in reach:
                rank[i] = 0.0 if is_start[i] else (100.0 * float(i))
        # Relax non-priority nodes from priority + starts
        changed = True
        iters = 0
        while changed and iters < n + 5:
            changed = False
            iters += 1
            for v, a, b, _ in recipes:
                if v < num_priority or v not in reach:
                    continue
                ra, rb = rank[a], rank[b]
                if ra < INF and rb < INF:
                    nr = (ra if ra >= rb else rb) + 1.0
                    if nr < rank[v]:
                        rank[v] = nr
                        changed = True
        # Tie-break uniquely using small deterministic value/index offset
        for i in reach:
            if not is_start[i]:
                rank[i] += 1e-6 * float(i)
    else:
        # Cold mode: strict (layer, value, id) total order!
        # Wait: sorting ties within same layer by numeric value keeps increasing chains (a+b, a*b) forward!
        val_order = sorted(range(n), key=lambda i: (values[i], i))
        vpos = [0] * n
        for pos, idx in enumerate(val_order):
            vpos[idx] = pos
        for i in reach:
            if is_start[i]:
                rank[i] = 0.0
            else:
                rank[i] = 100000.0 * float(layer[i]) + float(vpos[i])

    return rank, reach


def forward_reachable_in_subset(
    n: int,
    is_start: list[bool],
    recipes: list[tuple[int, int, int, str]],
    chosen: set[int],
) -> set[int]:
    reach = {i for i in range(n) if is_start[i]}
    by_op: dict[int, list[int]] = {}
    need_rem: dict[int, int] = {}
    q = deque(reach)
    for r_idx, (v, a, b, _) in enumerate(recipes):
        if v not in chosen or v in reach:
            continue
        if (a not in chosen and not is_start[a]) or (b not in chosen and not is_start[b]):
            continue
        need = 0
        if a not in reach:
            need += 1
            by_op.setdefault(a, []).append(r_idx)
        if b != a and b not in reach:
            need += 1
            by_op.setdefault(b, []).append(r_idx)
        if need == 0:
            reach.add(v)
            q.append(v)
        else:
            need_rem[r_idx] = need
    while q:
        u = q.popleft()
        for r_idx in by_op.get(u, ()):
            if r_idx not in need_rem:
                continue
            need_rem[r_idx] -= 1
            if need_rem[r_idx] == 0:
                v = recipes[r_idx][0]
                if v not in reach:
                    reach.add(v)
                    q.append(v)
    return reach


def solve_milp_dag(
    values: list[int],
    is_start: list[bool],
    is_target: list[bool],
    recipes: list[tuple[int, int, int, str]],
    time_limit: float = 30.0,
    max_rounds: int = 8,
    ub_ops: int = -1,
    num_priority: int = 0,
) -> dict:
    t0 = time.perf_counter()
    n = len(values)
    rank, reach_all = compute_node_ranks(n, values, is_start, recipes, num_priority)

    missing_targets = [i for i in range(n) if is_target[i] and i not in reach_all]
    if missing_targets:
        return {
            "ok": False,
            "status": f"infeasible_missing_{len(missing_targets)}_targets",
            "proven_optimal": False,
            "num_ops": -1,
            "lower_bound": -1.0,
            "rounds": 0,
            "elapsed_sec": round(time.perf_counter() - t0, 3),
            "values": [],
        }

    # Orient recipes strictly forward by rank for ALL non-target nodes (eliminates 100% of inverse-recipe cycles!).
    # For targets: allow ALL forward recipes (rank[a] < rank[v] and rank[b] < rank[v]) PLUS
    # bidirectional target-to-target chaining (T_j op x -> T_i where x is non-target with rank[x] < rank[T_i]
    # or x is start, and T_i is a "pure leaf target" not feeding any lower-rank non-target!).
    nontarget_uses_target: set[int] = set()
    for v, a, b, _ in recipes:
        if v not in reach_all or a not in reach_all or b not in reach_all:
            continue
        if is_start[v] or is_target[v]:
            continue
        if rank[a] < rank[v] and rank[b] < rank[v]:
            if is_target[a]:
                nontarget_uses_target.add(a)
            if is_target[b]:
                nontarget_uses_target.add(b)

    seen_r = set()
    filt_recipes: list[tuple[int, int, int, str]] = []
    # Track which recipes are backward target-to-target (need MTZ order constraints!)
    t2t_recipes: list[tuple[int, int, int]] = []  # (r_idx, src_target, dst_target)

    for v, a, b, op in recipes:
        if v not in reach_all or a not in reach_all or b not in reach_all:
            continue
        if is_start[v] or v == a or v == b:
            continue
        aa, bb = (a, b) if a <= b else (b, a)
        key = (v, aa, bb)
        if key in seen_r:
            continue

        is_fwd = (rank[aa] < rank[v]) and (rank[bb] < rank[v])
        if is_fwd:
            seen_r.add(key)
            r_idx = len(filt_recipes)
            filt_recipes.append((v, aa, bb, op))
            if is_target[v]:
                if is_target[aa]:
                    t2t_recipes.append((r_idx, aa, v))
                if bb != aa and is_target[bb]:
                    t2t_recipes.append((r_idx, bb, v))
        elif is_target[v] and (v not in nontarget_uses_target):
            # Allow target v to use another target T_j (even if rank[T_j] > rank[v]!)
            # provided any non-target operand has finite rank (never depends on v since v not in nontarget_uses_target!)
            a_ok = is_target[aa] or (not is_target[aa])
            b_ok = is_target[bb] or (not is_target[bb])
            # Only add if at least one operand is a target, OR both operands are non-targets (since v doesn't feed any non-target, v can NEVER close a cycle with non-targets!)
            if a_ok and b_ok:
                seen_r.add(key)
                r_idx = len(filt_recipes)
                filt_recipes.append((v, aa, bb, op))
                if is_target[aa]:
                    t2t_recipes.append((r_idx, aa, v))
                if bb != aa and is_target[bb]:
                    t2t_recipes.append((r_idx, bb, v))

    # Map non-start reachable nodes to x variables 0..nv-1
    non_start_nodes = [i for i in range(n) if (not is_start[i]) and (i in reach_all)]
    node_to_x = {u: idx for idx, u in enumerate(non_start_nodes)}
    nv = len(non_start_nodes)
    nr = len(filt_recipes)

    # Continuous MTZ topological order variables ONLY for target nodes (tiny: K <= 31!)
    target_nodes = [i for i in range(n) if is_target[i] and (not is_start[i]) and (i in reach_all)]
    target_to_t = {u: idx for idx, u in enumerate(target_nodes)}
    nt = len(target_nodes)
    nvars = nv + nr + nt

    c = np.zeros(nvars, dtype=np.float64)
    c[:nv] = 1.0
    integrality = np.ones(nvars, dtype=np.int8)
    integrality[nv + nr :] = 0  # continuous MTZ variables!
    lb = np.zeros(nvars, dtype=np.float64)
    ub = np.ones(nvars, dtype=np.float64)
    for u, idx in node_to_x.items():
        if is_target[u]:
            lb[idx] = 1.0
    for ti in range(nt):
        lb[nv + nr + ti] = 0.0
        ub[nv + nr + ti] = float(max(1, nt))

    rows: list[int] = []
    cols: list[int] = []
    data: list[float] = []
    c_lb: list[float] = []
    c_ub: list[float] = []
    rcnt = 0

    in_recipes: list[list[int]] = [[] for _ in range(nv)]
    for r_idx, (v, a, b, _) in enumerate(filt_recipes):
        in_recipes[node_to_x[v]].append(r_idx)

    # (1) sum_{r -> v} y_r - x_v == 0
    for v_idx in range(nv):
        rows.append(rcnt); cols.append(v_idx); data.append(-1.0)
        for r_idx in in_recipes[v_idx]:
            rows.append(rcnt); cols.append(nv + r_idx); data.append(1.0)
        c_lb.append(0.0); c_ub.append(0.0)
        rcnt += 1

    # (2) Strengthened dominance: common operand u across all recipes of v => x_v <= x_u
    for v_idx in range(nv):
        rlist = in_recipes[v_idx]
        if not rlist:
            ub[v_idx] = 0.0
            continue
        common = {filt_recipes[rlist[0]][1], filt_recipes[rlist[0]][2]}
        for r_idx in rlist[1:]:
            common &= {filt_recipes[r_idx][1], filt_recipes[r_idx][2]}
            if not common:
                break
        for u in common:
            if u in node_to_x:
                rows.append(rcnt); cols.append(v_idx); data.append(1.0)
                rows.append(rcnt); cols.append(node_to_x[u]); data.append(-1.0)
                c_lb.append(-np.inf); c_ub.append(0.0)
                rcnt += 1

    # (3) Recipe operand dependencies: y_r <= x_a, y_r <= x_b
    for r_idx, (v, a, b, _) in enumerate(filt_recipes):
        if a in node_to_x:
            rows.append(rcnt); cols.append(nv + r_idx); data.append(1.0)
            rows.append(rcnt); cols.append(node_to_x[a]); data.append(-1.0)
            c_lb.append(-np.inf); c_ub.append(0.0)
            rcnt += 1
        if b != a and b in node_to_x:
            rows.append(rcnt); cols.append(nv + r_idx); data.append(1.0)
            rows.append(rcnt); cols.append(node_to_x[b]); data.append(-1.0)
            c_lb.append(-np.inf); c_ub.append(0.0)
            rcnt += 1

    # (4) Exact MTZ constraints on target-to-target recipes:
    # t_dst - t_src >= 1 - M*(1 - y_r)  <=>  t_src - t_dst + M*y_r <= M - 1
    M_big = float(nt + 1)
    for r_idx, src_t, dst_t in t2t_recipes:
        if src_t in target_to_t and dst_t in target_to_t and src_t != dst_t:
            rows.append(rcnt); cols.append(nv + nr + target_to_t[src_t]); data.append(1.0)
            rows.append(rcnt); cols.append(nv + nr + target_to_t[dst_t]); data.append(-1.0)
            rows.append(rcnt); cols.append(nv + r_idx); data.append(M_big)
            c_lb.append(-np.inf); c_ub.append(M_big - 1.0)
            rcnt += 1

    # (5) Optional upper bound on total ops
    if ub_ops > 0:
        for v_idx in range(nv):
            rows.append(rcnt); cols.append(v_idx); data.append(1.0)
        c_lb.append(-np.inf); c_ub.append(float(ub_ops))
        rcnt += 1

    best_acyclic_vals: list[int] = []
    best_acyclic_ops = 10**9
    last_lb = 0.0
    proven_opt = False
    status_str = "no_solution"
    rounds = 0

    for rd in range(1, max_rounds + 1):
        rounds = rd
        rem_time = time_limit - (time.perf_counter() - t0)
        if rem_time <= 0.5:
            status_str = "time_limit"
            break

        A = csc_matrix((data, (rows, cols)), shape=(rcnt, nvars))
        res = milp(
            c=c,
            integrality=integrality,
            bounds=Bounds(lb, ub),
            constraints=LinearConstraint(A, c_lb, c_ub),
            options={
                "disp": False,
                "time_limit": max(1.0, rem_time),
                "mip_rel_gap": 0.0,
                "presolve": True,
            },
        )

        if hasattr(res, "mip_dual_bound") and res.mip_dual_bound is not None:
            last_lb = max(last_lb, float(res.mip_dual_bound))

        if res.x is None:
            status_str = f"milp_status_{res.status}_{res.message}"
            break

        chosen_non_start = {non_start_nodes[i] for i in range(nv) if res.x[i] > 0.5}
        chosen_all = chosen_non_start | {i for i in range(n) if is_start[i]}
        reach = forward_reachable_in_subset(n, is_start, filt_recipes, chosen_all)
        unreach = chosen_non_start - reach

        if not unreach:
            ops = len(chosen_non_start)
            if ops < best_acyclic_ops:
                best_acyclic_ops = ops
                best_acyclic_vals = [values[i] for i in sorted(chosen_all)]
            if res.status == 0:
                proven_opt = True
                status_str = "optimal"
            else:
                status_str = f"feasible_status_{res.status}"
            break

        # Safety fallback subtour cut (should rarely/never trigger thanks to strict rank + MTZ!)
        entering = [
            r_idx
            for r_idx, (v, a, b, _) in enumerate(filt_recipes)
            if (v in unreach) and (a not in unreach) and (b not in unreach)
        ]
        reps = [u for u in sorted(unreach) if is_target[u]][:4] or sorted(unreach)[:3]
        for w in reps:
            rows.append(rcnt); cols.append(node_to_x[w]); data.append(-1.0)
            for r_idx in entering:
                rows.append(rcnt); cols.append(nv + r_idx); data.append(1.0)
            c_lb.append(0.0); c_ub.append(np.inf)
            rcnt += 1
        status_str = f"cutting_cycle_size_{len(unreach)}"

    ok = best_acyclic_ops < 10**9
    return {
        "ok": ok,
        "status": status_str,
        "proven_optimal": proven_opt,
        "num_ops": best_acyclic_ops if ok else -1,
        "lower_bound": round(last_lb, 3),
        "rounds": rounds,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "num_nodes_in_graph": n,
        "num_recipes_in_graph": nr,
        "values": best_acyclic_vals,
    }


def self_test() -> None:
    # Test 1: Cyclic trap rejected in 1 round by rank orientation!
    values = [2, 10, 17, 19, 5, 15]
    is_start = [True, True, False, False, False, False]
    is_target = [False, False, True, False, False, False]
    recipes = [
        (2, 3, 0, "-"),  # 17 = 19 - 2 (cyclic trap!)
        (3, 2, 0, "+"),  # 19 = 17 + 2 (cyclic trap!)
        (4, 1, 0, "/"),  # 5 = 10 / 2
        (5, 4, 1, "+"),  # 15 = 5 + 10
        (2, 5, 0, "+"),  # 17 = 15 + 2
    ]
    res = solve_milp_dag(values, is_start, is_target, recipes, time_limit=10.0)
    assert res["ok"] and res["proven_optimal"] and res["num_ops"] == 3 and res["rounds"] == 1, f"T1 failed: {res}"

    # Test 2: Decreasing target-to-target chain (T_big=20 -> T_small=18 via 20-2=18) allowed by MTZ!
    values2 = [2, 10, 18, 20]
    is_start2 = [True, True, False, False]
    is_target2 = [False, False, True, True]
    recipes2 = [
        (3, 1, 0, "*"),  # 20 = 10 * 2 (op 1)
        (2, 3, 0, "-"),  # 18 = 20 - 2 (op 2, decreasing T->T!)
        (3, 2, 0, "+"),  # 20 = 18 + 2 (inverse T->T cycle trap!)
    ]
    res2 = solve_milp_dag(values2, is_start2, is_target2, recipes2, time_limit=10.0)
    assert res2["ok"] and res2["proven_optimal"] and res2["num_ops"] == 2 and res2["rounds"] == 1, f"T2 failed: {res2}"
    print(f"[milp_cover v2 self_test PASS] T1: ops={res['num_ops']} rd={res['rounds']} | T2(T->T): ops={res2['num_ops']} rd={res2['rounds']}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="in_path", default="")
    ap.add_argument("--out", dest="out_path", default="")
    ap.add_argument("--time-limit", type=float, default=30.0)
    ap.add_argument("--max-rounds", type=int, default=8)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        self_test()
        return 0

    values, is_start, is_target, recipes, ub_ops, num_priority = load_hypergraph(args.in_path)
    res = solve_milp_dag(
        values,
        is_start,
        is_target,
        recipes,
        time_limit=args.time_limit,
        max_rounds=args.max_rounds,
        ub_ops=ub_ops,
        num_priority=num_priority,
    )
    with open(args.out_path, "w", encoding="utf-8") as f:
        json.dump(res, f)
    return 0


if __name__ == "__main__":
    sys.exit(main())
