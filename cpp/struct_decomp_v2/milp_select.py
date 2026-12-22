#!/usr/bin/env python3
"""Stage 2: Global Steiner / Hub-Hypergraph Selection via Exact MILP (scipy.optimize.milp / HiGHS).

Given Stage 1 hypergraphs JSON from `sd2_extract`:
  - Formulates a pure-binary, LP-tight Directed Steiner Hypergraph MILP (ZERO Big-M MTZ!)
    jointly pricing:
      * selected derivation hyperedges y_e (direct arithmetic ops),
      * selected shared small constants u_c (shared addition/multiplier chain pool),
      * exact 2-cycle elimination inequalities up front (sum_{u->v} y + sum_{v->u} y <= 1),
      * exact Directed Steiner Arborescence lazy cuts for any cycle of length >= 3
        (sum_{dst in S, P cap S = empty} y_e >= x_w  and  sum_{e in E_sel(S)} y_e <= |S| - 1),
        retained globally across all diverse basins!
  - Prunes every selected basin backward from targets so ZERO dead hubs or unused constants
    ever reach Stage 3.
  - Generates up to 5 diverse cold basins per puzzle via iterative no-good cuts on core hubs
    (plus rational-chain, smooth/monomial structural tilts, and alt-root hub exclusion).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import time
from collections import defaultdict, deque
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csc_matrix


def tarjan_scc(nodes_sub: List[int], adj: Dict[int, List[int]]) -> List[List[int]]:
    """Compute strongly connected components on a subset of nodes (iterative Tarjan)."""
    index_counter = 0
    indices: Dict[int, int] = {}
    lowlink: Dict[int, int] = {}
    on_stack: Set[int] = set()
    stack: List[int] = []
    sccs: List[List[int]] = []

    for start in nodes_sub:
        if start in indices:
            continue
        call_stack: List[Tuple[int, int]] = [(start, 0)]
        indices[start] = lowlink[start] = index_counter
        index_counter += 1
        stack.append(start)
        on_stack.add(start)

        while call_stack:
            v, ni = call_stack[-1]
            nbrs = adj.get(v, ())
            if ni < len(nbrs):
                call_stack[-1] = (v, ni + 1)
                w = nbrs[ni]
                if w not in indices:
                    indices[w] = lowlink[w] = index_counter
                    index_counter += 1
                    stack.append(w)
                    on_stack.add(w)
                    call_stack.append((w, 0))
                elif w in on_stack:
                    if indices[w] < lowlink[v]:
                        lowlink[v] = indices[w]
            else:
                call_stack.pop()
                if call_stack:
                    parent = call_stack[-1][0]
                    if lowlink[v] < lowlink[parent]:
                        lowlink[parent] = lowlink[v]
                if lowlink[v] == indices[v]:
                    comp: List[int] = []
                    while True:
                        w = stack.pop()
                        on_stack.remove(w)
                        comp.append(w)
                        if w == v:
                            break
                    sccs.append(comp)
    return sccs


def prune_to_target_reachable(
    starts_set: Set[int],
    targets: List[int],
    sel_edge_indices: List[int],
    edges: List[List[Any]],
) -> Tuple[List[int], Dict[int, int]]:
    """Backward BFS from targets over selected edges to remove any unreachable/dead components."""
    edge_idx_by_dst: Dict[int, int] = {}
    for ei in sel_edge_indices:
        dst = int(edges[ei][1])
        edge_idx_by_dst[dst] = ei

    visited: Set[int] = set()
    q = deque(targets)
    for t in targets:
        visited.add(t)

    while q:
        v = q.popleft()
        ei = edge_idx_by_dst.get(v)
        if ei is None:
            continue
        e = edges[ei]
        for p in (int(e[3]), int(e[4])):
            if p >= 0 and p not in starts_set and p not in visited:
                visited.add(p)
                q.append(p)

    pruned_indices = [edge_idx_by_dst[v] for v in visited if v in edge_idx_by_dst]
    pruned_map = {int(edges[ei][1]): ei for ei in pruned_indices}
    return pruned_indices, pruned_map


def check_acyclic_and_find_unrooted_sccs(
    starts_set: Set[int],
    pruned_map: Dict[int, int],
    edges: List[List[Any]],
) -> Tuple[bool, List[int], List[Set[int]]]:
    """Check acyclicity via Kahn topological sort; if cyclic, return source unrooted SCCs."""
    active_dsts = set(pruned_map.keys())
    indeg: Dict[int, int] = {v: 0 for v in active_dsts}
    children: Dict[int, List[int]] = defaultdict(list)

    for dst, ei in pruned_map.items():
        e = edges[ei]
        parents: Set[int] = set()
        if int(e[3]) >= 0:
            parents.add(int(e[3]))
        if int(e[4]) >= 0:
            parents.add(int(e[4]))
        for p in parents:
            if p in starts_set:
                continue
            if p not in active_dsts:
                # Missing parent shouldn't happen in feasible MILP
                indeg[dst] += 1
                continue
            children[p].append(dst)
            indeg[dst] += 1

    q = deque(sorted(v for v, d in indeg.items() if d == 0))
    order: List[int] = []
    while q:
        u = q.popleft()
        order.append(u)
        for w in children.get(u, ()):
            indeg[w] -= 1
            if indeg[w] == 0:
                q.append(w)

    if len(order) == len(active_dsts):
        return True, [pruned_map[v] for v in order], []

    # Unrooted nodes: every node that failed to become topologically rooted from starts
    rooted_set = set(order)
    unrooted = [v for v in active_dsts if v not in rooted_set]
    unrooted_set = set(unrooted)

    # Directed dependency graph on unrooted nodes: p -> dst
    u_adj: Dict[int, List[int]] = defaultdict(list)
    u_parents: Dict[int, Set[int]] = defaultdict(set)
    for dst in unrooted:
        e = edges[pruned_map[dst]]
        for p in (int(e[3]), int(e[4])):
            if p >= 0 and p in unrooted_set:
                u_adj[p].append(dst)
                u_parents[dst].add(p)

    sccs = tarjan_scc(unrooted, u_adj)
    # Find source SCCs (non-trivial cycles with NO incoming parent edge from another unrooted SCC)
    cut_sets: List[Set[int]] = []
    for comp in sccs:
        if len(comp) < 2:
            continue
        cset = set(comp)
        has_ext_unrooted_parent = False
        for v in cset:
            for p in u_parents.get(v, ()):
                if p not in cset:
                    has_ext_unrooted_parent = True
                    break
            if has_ext_unrooted_parent:
                break
        if not has_ext_unrooted_parent:
            cut_sets.append(cset)

    # Fallback: if all non-trivial SCCs had external unrooted parents (rare), add all non-trivial SCCs
    if not cut_sets:
        for comp in sccs:
            if len(comp) >= 2:
                cut_sets.append(set(comp))
    if not cut_sets and unrooted_set:
        cut_sets.append(unrooted_set)

    return False, [], cut_sets


def solve_puzzle_milp(
    pz_dict: Dict[str, Any],
    num_basins: int = 5,
    time_limit_per_basin: float = 3.5,
    mip_rel_gap: float = 0.005,
) -> Dict[str, Any]:
    """Solve exact pure-binary Directed Steiner Hypergraph MILP with lazy cycle cuts."""
    t_all = time.perf_counter()
    pid: str = pz_dict["id"]
    nodes: List[List[int]] = pz_dict["nodes"]       # [id, val, role]
    consts: List[List[Any]] = pz_dict["consts"]     # [c_val, w_c]
    edges: List[List[Any]] = pz_dict["edges"]       # [id, dst, kind, p0, p1, ca, cb, sb, rem, ops, [cs]]

    nV = len(nodes)
    nE = len(edges)
    nC = len(consts)

    const_idx = {int(c[0]): idx for idx, c in enumerate(consts)}
    starts = [n[0] for n in nodes if n[2] == 0]
    starts_set = set(starts)
    targets = [n[0] for n in nodes if n[2] == 1]
    targets_set = set(targets)
    hubs = [n[0] for n in nodes if n[2] >= 2]
    node_val = [int(n[1]) for n in nodes]
    node_role = [int(n[2]) for n in nodes]

    edges_by_dst: Dict[int, List[int]] = defaultdict(list)
    edges_by_dst_parent: Dict[Tuple[int, int], List[int]] = defaultdict(list)
    edges_by_dst_const: Dict[Tuple[int, int], List[int]] = defaultdict(list)
    edge_parents: List[Tuple[int, ...]] = []

    for ei, e in enumerate(edges):
        dst = int(e[1])
        edges_by_dst[dst].append(ei)
        p0, p1 = int(e[3]), int(e[4])
        ps: List[int] = []
        if p0 >= 0:
            ps.append(p0)
            edges_by_dst_parent[(dst, p0)].append(ei)
        if p1 >= 0 and p1 != p0:
            ps.append(p1)
            edges_by_dst_parent[(dst, p1)].append(ei)
        edge_parents.append(tuple(ps))
        for cv in e[10]:
            ci = const_idx.get(int(cv))
            if ci is not None:
                edges_by_dst_const[(dst, ci)].append(ei)

    # Variable layout (100% pure binary, ZERO Big-M MTZ variables!):
    #   [0 .. nV-1]             : x_v  (binary; fixed 1 for starts & targets)
    #   [nV .. nV+nE-1]         : y_e  (binary)
    #   [nV+nE .. nV+nE+nC-1]   : u_c  (binary)
    off_x = 0
    off_y = nV
    off_u = nV + nE
    n_vars = nV + nE + nC

    integrality = np.ones(n_vars, dtype=np.int8)
    lb_v = np.zeros(n_vars, dtype=np.float64)
    ub_v = np.ones(n_vars, dtype=np.float64)
    for v in starts:
        lb_v[off_x + v] = 1.0
        ub_v[off_x + v] = 1.0
    for v in targets:
        lb_v[off_x + v] = 1.0
        ub_v[off_x + v] = 1.0

    # Base objective vector
    base_c = np.zeros(n_vars, dtype=np.float64)
    for v in hubs:
        base_c[off_x + v] = 0.02  # mild hub tie-breaker
    for ei, e in enumerate(edges):
        base_c[off_y + ei] = float(e[9])
    for ci, c_item in enumerate(consts):
        base_c[off_u + ci] = float(c_item[1])

    # Build base sparse constraints (all coefficients in {-1, +1}!)
    rows: List[int] = []
    cols: List[int] = []
    vals: List[float] = []
    c_lb: List[float] = []
    c_ub: List[float] = []
    row_idx = 0

    # (1) Single derivation per active non-start node: sum_{dst(e)=v} y_e - x_v == 0
    for v in range(nV):
        if node_role[v] == 0:
            continue
        for ei in edges_by_dst.get(v, ()):
            rows.append(row_idx)
            cols.append(off_y + ei)
            vals.append(1.0)
        rows.append(row_idx)
        cols.append(off_x + v)
        vals.append(-1.0)
        c_lb.append(0.0)
        c_ub.append(0.0)
        row_idx += 1

    # (2) Tightened parent activation: sum_{dst(e)=v, p in P(e)} y_e - x_p <= 0
    for (dst, p), elist in edges_by_dst_parent.items():
        if node_role[p] == 0:
            continue
        for ei in elist:
            rows.append(row_idx)
            cols.append(off_y + ei)
            vals.append(1.0)
        rows.append(row_idx)
        cols.append(off_x + p)
        vals.append(-1.0)
        c_lb.append(-np.inf)
        c_ub.append(0.0)
        row_idx += 1

    # (3) Tightened constant activation: sum_{dst(e)=v, c in K(e)} y_e - u_c <= 0
    for (dst, ci), elist in edges_by_dst_const.items():
        for ei in elist:
            rows.append(row_idx)
            cols.append(off_y + ei)
            vals.append(1.0)
        rows.append(row_idx)
        cols.append(off_u + ci)
        vals.append(-1.0)
        c_lb.append(-np.inf)
        c_ub.append(0.0)
        row_idx += 1

    # (4) Exact 2-cycle elimination inequalities up front (zero Big-M!):
    #     For any bidirectional pair u <-> v: sum_{u->v} y_e + sum_{v->u} y_e <= 1
    n_two_cycle_rows = 0
    seen_pairs: Set[Tuple[int, int]] = set()
    for (dst, p), elist_fwd in edges_by_dst_parent.items():
        if dst == p or node_role[p] == 0 or node_role[dst] == 0:
            continue
        pair = (min(dst, p), max(dst, p))
        if pair in seen_pairs:
            continue
        elist_rev = edges_by_dst_parent.get((p, dst))
        if elist_rev:
            seen_pairs.add(pair)
            for ei in elist_fwd:
                rows.append(row_idx)
                cols.append(off_y + ei)
                vals.append(1.0)
            for ei in elist_rev:
                rows.append(row_idx)
                cols.append(off_y + ei)
                vals.append(1.0)
            c_lb.append(-np.inf)
            c_ub.append(1.0)
            row_idx += 1
            n_two_cycle_rows += 1

    # Globally valid Directed Steiner Arborescence cycle cuts accumulated lazily across all basins
    global_cycle_cuts: List[Tuple[List[int], List[float], float]] = []
    seen_cut_sets: Set[frozenset] = set()
    # Basin-specific diversity no-good cuts
    nogood_cuts: List[Tuple[List[int], List[float], float]] = []

    basins: List[Dict[str, Any]] = []
    seen_signatures: Set[Tuple[int, ...]] = set()
    basin0_top_hub: int | None = None
    total_lazy_rounds = 0

    for b_idx in range(num_basins):
        t_b0 = time.perf_counter()
        c_vec = base_c.copy()
        lb_cur = lb_v.copy()
        ub_cur = ub_v.copy()

        tag = f"milp_b{b_idx}"
        if b_idx == 2:
            tag = "milp_b2_rat"
            for ei, e in enumerate(edges):
                if int(e[2]) in (2, 3):  # ExactDivPre / ExactDivPost
                    c_vec[off_y + ei] *= 0.85
        elif b_idx == 3:
            tag = "milp_b3_mon"
            for ei, e in enumerate(edges):
                if int(e[2]) in (4, 6):  # Product / SmoothProd
                    c_vec[off_y + ei] *= 0.85
        elif b_idx == 4:
            tag = "milp_b4_altroot"
            if basin0_top_hub is not None:
                ub_cur[off_x + basin0_top_hub] = 0.0

        # Lazy cycle-elimination loop for this basin
        accepted_order: List[int] | None = None
        accepted_status = -1
        lazy_rounds_here = 0
        max_lazy_rounds = 18

        for lround in range(max_lazy_rounds):
            elapsed_b = time.perf_counter() - t_b0
            rem_tl = max(0.35, float(time_limit_per_basin) - elapsed_b)
            if lround > 0 and elapsed_b >= float(time_limit_per_basin) + 0.5:
                break

            r_all = list(rows)
            c_all = list(cols)
            v_all = list(vals)
            lb_all = list(c_lb)
            ub_all = list(c_ub)
            cur_r = row_idx

            for c_cols, c_vals, rhs in global_cycle_cuts:
                for col_i, val_i in zip(c_cols, c_vals):
                    r_all.append(cur_r)
                    c_all.append(col_i)
                    v_all.append(val_i)
                lb_all.append(-np.inf)
                ub_all.append(rhs)
                cur_r += 1

            for c_cols, c_vals, rhs in nogood_cuts:
                for col_i, val_i in zip(c_cols, c_vals):
                    r_all.append(cur_r)
                    c_all.append(col_i)
                    v_all.append(val_i)
                lb_all.append(-np.inf)
                ub_all.append(rhs)
                cur_r += 1

            A = csc_matrix((v_all, (r_all, c_all)), shape=(cur_r, n_vars))
            lc = LinearConstraint(
                A,
                np.array(lb_all, dtype=np.float64),
                np.array(ub_all, dtype=np.float64),
            )

            res = milp(
                c=c_vec,
                integrality=integrality,
                bounds=Bounds(lb_cur, ub_cur),
                constraints=lc,
                options={
                    "time_limit": rem_tl,
                    "mip_rel_gap": float(mip_rel_gap),
                    "disp": False,
                },
            )
            lazy_rounds_here += 1
            total_lazy_rounds += 1

            if res.x is None:
                break

            x_sol = res.x
            sel_edge_indices = [ei for ei in range(nE) if x_sol[off_y + ei] > 0.5]
            _, pruned_map = prune_to_target_reachable(starts_set, targets, sel_edge_indices, edges)
            ok_acyc, ordered_eis, cut_sets = check_acyclic_and_find_unrooted_sccs(
                starts_set, pruned_map, edges
            )

            if ok_acyc:
                accepted_order = ordered_eis
                accepted_status = int(res.status)
                break

            # Add exact Directed Steiner Arborescence cuts for every unrooted source SCC S!
            added_any_cut = False
            for S in cut_sets:
                fS = frozenset(S)
                # (a) Facet-defining Steiner arborescence cut:
                #     x_w - sum_{e: dst(e) in S, P(e) cap S == empty} y_e <= 0
                if fS not in seen_cut_sets:
                    seen_cut_sets.add(fS)
                    entering_eis: List[int] = []
                    for v in S:
                        for ei in edges_by_dst.get(v, ()):
                            ps = edge_parents[ei]
                            if not any(p in S for p in ps):
                                entering_eis.append(ei)
                    # Prioritize targets in S, then up to 4 vertices in S
                    reps = sorted(S, key=lambda v: (0 if v in targets_set else 1, v))[:4]
                    for w in reps:
                        cc = [off_x + w] + [off_y + ei for ei in entering_eis]
                        cv = [1.0] + [-1.0] * len(entering_eis)
                        global_cycle_cuts.append((cc, cv, 0.0))
                        added_any_cut = True

                # (b) Also add exact selected-edge cycle break: sum_{v in S} y_{pruned_map[v]} <= |S| - 1
                cyc_eis = [pruned_map[v] for v in S if v in pruned_map]
                if cyc_eis:
                    global_cycle_cuts.append((
                        [off_y + ei for ei in cyc_eis],
                        [1.0] * len(cyc_eis),
                        float(len(cyc_eis) - 1),
                    ))
                    added_any_cut = True

            if not added_any_cut:
                break

        solve_sec = round(time.perf_counter() - t_b0, 3)

        if accepted_order is None:
            # No acyclic solution found for this basin; stop adding further cuts
            if b_idx == 0:
                break
            continue

        ordered_edges = [edges[ei] for ei in accepted_order]
        sig = tuple(sorted(int(e[0]) for e in ordered_edges))

        # Compute EXACT active hubs & constants ONLY from pruned target-reachable ordered_edges!
        sel_hubs_set: Set[int] = set()
        sel_consts_set: Set[int] = set()
        n_fb_targets = 0
        true_obj = 0.0
        for e in ordered_edges:
            dst = int(e[1])
            if node_role[dst] >= 2:
                sel_hubs_set.add(dst)
                true_obj += 0.02
            elif node_role[dst] == 1 and int(e[2]) == 0:
                n_fb_targets += 1
            true_obj += float(e[9])
            for cv in e[10]:
                c_int = int(cv)
                if c_int in const_idx:
                    sel_consts_set.add(c_int)
        for c_int in sel_consts_set:
            true_obj += float(consts[const_idx[c_int]][1])

        sel_hubs = sorted(sel_hubs_set)
        sel_consts = sorted(sel_consts_set)

        # Compute hub fanout for diversity no-good cuts
        hub_fanout: Dict[int, int] = defaultdict(int)
        for e in ordered_edges:
            if int(e[3]) >= 0 and node_role[int(e[3])] >= 2:
                hub_fanout[int(e[3])] += 1
            if int(e[4]) >= 0 and int(e[4]) != int(e[3]) and node_role[int(e[4])] >= 2:
                hub_fanout[int(e[4])] += 1

        ranked_hubs = sorted(
            sel_hubs,
            key=lambda h: (-hub_fanout.get(h, 0), -node_val[h].bit_length(), h),
        )
        if b_idx == 0 and ranked_hubs:
            basin0_top_hub = ranked_hubs[0]

        if sig not in seen_signatures:
            seen_signatures.add(sig)
            basins.append({
                "basin_idx": b_idx,
                "tag": tag,
                "status": accepted_status,
                "lazy_rounds": lazy_rounds_here,
                "solve_sec": solve_sec,
                "milp_obj": round(true_obj, 3),
                "n_hubs": len(sel_hubs),
                "n_consts": len(sel_consts),
                "n_fb_targets": n_fb_targets,
                "hub_vals": [node_val[h] for h in ranked_hubs[:10]],
                "consts": sel_consts,
                "ordered_edges": ordered_edges,
            })

        # Add diversity no-good cut on top core hubs (or top non-fallback target edges)
        core_hubs = ranked_hubs[: min(6, len(ranked_hubs))]
        if len(core_hubs) >= 2:
            drop_k = max(1, math.ceil(0.35 * len(core_hubs)))
            nogood_cuts.append((
                [off_x + h for h in core_hubs],
                [1.0] * len(core_hubs),
                float(len(core_hubs) - drop_k),
            ))
        else:
            tgt_nonfb = [
                ei for ei in accepted_order
                if node_role[int(edges[ei][1])] == 1 and int(edges[ei][2]) != 0
            ]
            if len(tgt_nonfb) >= 2:
                pick = tgt_nonfb[: min(8, len(tgt_nonfb))]
                drop_k = max(1, math.ceil(0.30 * len(pick)))
                nogood_cuts.append((
                    [off_y + ei for ei in pick],
                    [1.0] * len(pick),
                    float(len(pick) - drop_k),
                ))
            else:
                break

    wall = round(time.perf_counter() - t_all, 3)
    return {
        "id": pid,
        "n_vars": n_vars,
        "n_base_rows": row_idx,
        "n_two_cycle_rows": n_two_cycle_rows,
        "n_lazy_cuts": len(global_cycle_cuts),
        "total_lazy_rounds": total_lazy_rounds,
        "wall_sec": wall,
        "stats": pz_dict.get("stats", {}),
        "basins": basins,
        "node_vals": node_val,
    }


def write_basins_txt(results: List[Dict[str, Any]], out_path: Path) -> None:
    """Write line-oriented basins text file consumed by C++ Stage 3 (`sd2_compile`)."""
    lines: List[str] = []
    for r in results:
        pid = r["id"]
        nvals = r["node_vals"]
        basins = r["basins"]
        lines.append(f"PUZZLE {pid} {len(basins)}")
        for b in basins:
            consts = b["consts"]
            oedges = b["ordered_edges"]
            lines.append(
                f"BASIN {b['tag']} {b['milp_obj']:.3f} {len(consts)} {len(oedges)}"
            )
            if consts:
                lines.append("CONSTS " + " ".join(str(c) for c in consts))
            else:
                lines.append("CONSTS")
            for e in oedges:
                dst_val = nvals[int(e[1])]
                kind = int(e[2])
                p0_val = nvals[int(e[3])] if int(e[3]) >= 0 else 0
                p1_val = nvals[int(e[4])] if int(e[4]) >= 0 else 0
                ca = int(e[5])
                cb = int(e[6])
                sb = int(e[7])
                rem = int(e[8])
                lines.append(
                    f"EDGE {dst_val} {kind} {p0_val} {p1_val} {ca} {cb} {sb} {rem}"
                )
        lines.append("END_PUZZLE")
    out_path.write_text("\n".join(lines) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage 2 Exact MILP Steiner Hub Selector (HiGHS)")
    ap.add_argument("--hypergraphs", "--in-json", dest="in_json", required=True, help="Stage 1 hypergraphs JSON from sd2_extract")
    ap.add_argument("--out-basins", required=True, help="Output basins.txt for Stage 3 sd2_compile")
    ap.add_argument("--out-summary", required=True, help="Output JSON diagnostics summary")
    ap.add_argument("--num-basins", "--basins", dest="basins", type=int, default=5, help="Diverse basins per puzzle (default 5)")
    ap.add_argument("--time-limit", type=float, default=3.5, help="Seconds per basin MILP (default 3.5)")
    ap.add_argument("--mip-rel-gap", "--mip-gap", dest="mip_gap", type=float, default=0.01, help="MIP relative gap tolerance")
    ap.add_argument("--threads", "--workers", dest="workers", type=int, default=4, help="Parallel worker processes")
    args = ap.parse_args()

    t0 = time.perf_counter()
    data = json.loads(Path(args.in_json).read_text())
    puzzles = data["puzzles"]

    results: List[Dict[str, Any]] = []
    if args.workers <= 1 or len(puzzles) <= 1:
        for pz in puzzles:
            results.append(solve_puzzle_milp(pz, args.basins, args.time_limit, args.mip_gap))
    else:
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = [
                ex.submit(solve_puzzle_milp, pz, args.basins, args.time_limit, args.mip_gap)
                for pz in puzzles
            ]
            for fut in futs:
                results.append(fut.result())

    write_basins_txt(results, Path(args.out_basins))

    summary_puzzles = []
    for r in results:
        b_summ = []
        for b in r["basins"]:
            b_summ.append({
                "basin_idx": b["basin_idx"],
                "tag": b["tag"],
                "status": b["status"],
                "lazy_rounds": b["lazy_rounds"],
                "solve_sec": b["solve_sec"],
                "milp_obj": b["milp_obj"],
                "n_hubs": b["n_hubs"],
                "n_consts": b["n_consts"],
                "n_fb_targets": b["n_fb_targets"],
                "hub_vals": b["hub_vals"],
            })
        summary_puzzles.append({
            "id": r["id"],
            "n_vars": r["n_vars"],
            "n_base_rows": r["n_base_rows"],
            "n_two_cycle_rows": r["n_two_cycle_rows"],
            "n_lazy_cuts": r["n_lazy_cuts"],
            "total_lazy_rounds": r["total_lazy_rounds"],
            "wall_sec": r["wall_sec"],
            "stats": r["stats"],
            "basins": b_summ,
        })
        b0_obj = b_summ[0]["milp_obj"] if b_summ else -1.0
        b0_st = b_summ[0]["status"] if b_summ else -1
        b0_hubs = b_summ[0]["n_hubs"] if b_summ else 0
        b0_csts = b_summ[0]["n_consts"] if b_summ else 0
        b0_fb = b_summ[0]["n_fb_targets"] if b_summ else -1
        print(
            f"[MILP] {r['id']} basins={len(b_summ)} st={b0_st} obj={b0_obj:.1f} "
            f"hubs={b0_hubs} csts={b0_csts} fb={b0_fb} lazy={r['total_lazy_rounds']} "
            f"cuts={r['n_lazy_cuts']} vars={r['n_vars']} wall={r['wall_sec']:.2f}s",
            flush=True,
        )

    total_wall = round(time.perf_counter() - t0, 3)
    Path(args.out_summary).write_text(json.dumps({
        "total_wall_sec": total_wall,
        "num_puzzles": len(results),
        "num_basins_requested": args.basins,
        "time_limit_per_basin": args.time_limit,
        "puzzles": summary_puzzles,
    }, indent=2))
    print(f"[MILP DONE] puzzles={len(results)} total_wall={total_wall:.2f}s", flush=True)


if __name__ == "__main__":
    main()
