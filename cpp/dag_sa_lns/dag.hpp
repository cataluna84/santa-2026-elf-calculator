#pragma once

// Full SSA Value-DAG representation with:
//   - Program lifting (handling duplicate values & start registers cleanly)
//   - Exact dead-code elimination (with optional TTL pinning for speculative M3 nodes)
//   - Exact O(N) target reachability masks (reach_mask, reach_count)
//   - Shared-hub descendant extraction (M1) and k-target cluster ruin (M2)
//   - Fast incremental insertion of ValueStep chains

#include "types.hpp"

#include <algorithm>
#include <cstdint>
#include <queue>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace dag_sa {

struct DagNode {
    uint64_t val = 0ULL;
    Op op = Op::Add;
    int pa = -1;          // parent node index (-1 for start)
    int pb = -1;          // parent node index (-1 for start)
    bool is_start = false;
    bool is_target = false;
    int target_idx = -1;  // [0..num_targets-1] if is_target
    int start_reg = -1;   // initial register index for start nodes
    int pin_ttl = 0;      // > 0 protects a speculative M3 node from DCE for pin_ttl SA steps
    bool speculative_origin = false;  // true if introduced by M3 (for uphill-cascade attribution)
};

struct DagState {
    int num_starts = 0;                // nodes [0..num_starts-1] are unique starting values
    std::vector<DagNode> nodes;        // guaranteed in valid topological order!
    std::vector<TargetMask> reach;     // exact target reachability bitmask per node
    std::vector<int> reach_count;      // popcount(reach[u])
    std::vector<int> out_deg;          // number of computed children using node u
    std::vector<int> depth;            // longest path from starts
    std::vector<int> target_node;      // target_idx -> node id (-1 if uncovered)

    int num_ops() const noexcept {
        return static_cast<int>(nodes.size()) - num_starts;
    }

    int num_nodes() const noexcept {
        return static_cast<int>(nodes.size());
    }

    void init_starts_only(const PuzzleData& pz) {
        nodes.clear();
        std::unordered_map<uint64_t, int> seen;
        for (int r = 0; r < static_cast<int>(pz.starting_values.size()); ++r) {
            const uint64_t v = pz.starting_values[static_cast<std::size_t>(r)];
            if (seen.count(v)) continue;
            const int id = static_cast<int>(nodes.size());
            seen[v] = id;
            DagNode nd;
            nd.val = v;
            nd.is_start = true;
            nd.start_reg = r;
            nd.target_idx = pz.target_index(v);
            nd.is_target = (nd.target_idx >= 0);
            nodes.push_back(nd);
        }
        num_starts = static_cast<int>(nodes.size());
        recompute_metadata(pz);
    }

    // Recompute reach_mask, reach_count, out_deg, depth, target_node in O(N).
    // Precondition: nodes[0..N-1] are in topological order (pa < u, pb < u for all u >= num_starts).
    void recompute_metadata(const PuzzleData& pz) {
        const int N = static_cast<int>(nodes.size());
        reach.assign(static_cast<std::size_t>(N), TargetMask{});
        reach_count.assign(static_cast<std::size_t>(N), 0);
        out_deg.assign(static_cast<std::size_t>(N), 0);
        depth.assign(static_cast<std::size_t>(N), 0);
        target_node.assign(static_cast<std::size_t>(pz.num_targets()), -1);

        for (int u = 0; u < N; ++u) {
            auto& nd = nodes[static_cast<std::size_t>(u)];
            nd.target_idx = pz.target_index(nd.val);
            nd.is_target = (nd.target_idx >= 0);
            if (nd.is_target) {
                target_node[static_cast<std::size_t>(nd.target_idx)] = u;
                reach[static_cast<std::size_t>(u)].set(nd.target_idx);
            }
            if (!nd.is_start) {
                const int a = nd.pa;
                const int b = nd.pb;
                int da = (a >= 0) ? depth[static_cast<std::size_t>(a)] : 0;
                int db = (b >= 0) ? depth[static_cast<std::size_t>(b)] : 0;
                depth[static_cast<std::size_t>(u)] = 1 + std::max(da, db);
                if (a >= 0) ++out_deg[static_cast<std::size_t>(a)];
                if (b >= 0 && b != a) ++out_deg[static_cast<std::size_t>(b)];
            }
        }

        for (int u = N - 1; u >= 0; --u) {
            const auto& nd = nodes[static_cast<std::size_t>(u)];
            reach_count[static_cast<std::size_t>(u)] = reach[static_cast<std::size_t>(u)].popcount();
            if (!nd.is_start) {
                const TargetMask rm = reach[static_cast<std::size_t>(u)];
                if (nd.pa >= 0) reach[static_cast<std::size_t>(nd.pa)] |= rm;
                if (nd.pb >= 0 && nd.pb != nd.pa) reach[static_cast<std::size_t>(nd.pb)] |= rm;
            }
        }
    }

    bool all_targets_covered(const PuzzleData& pz) const noexcept {
        if (static_cast<int>(target_node.size()) != pz.num_targets()) return false;
        for (int nid : target_node) {
            if (nid < 0) return false;
        }
        return true;
    }

    // Check full structural + arithmetic invariants (used in tests and debug checks).
    bool check_invariants(const PuzzleData& pz, std::string* err = nullptr) const {
        const int N = static_cast<int>(nodes.size());
        if (N < num_starts) {
            if (err) *err = "N < num_starts";
            return false;
        }
        std::unordered_map<uint64_t, int> seen;
        for (int u = 0; u < N; ++u) {
            const auto& nd = nodes[static_cast<std::size_t>(u)];
            if (nd.val == 0ULL || nd.val > pz.value_limit) {
                if (err) *err = "node value out of range";
                return false;
            }
            if (seen.count(nd.val)) {
                if (err) *err = "duplicate value in SSA DAG";
                return false;
            }
            seen[nd.val] = u;
            if (u < num_starts) {
                if (!nd.is_start || nd.pa != -1 || nd.pb != -1) {
                    if (err) *err = "malformed start node";
                    return false;
                }
            } else {
                if (nd.is_start || nd.pa < 0 || nd.pa >= u || nd.pb < 0 || nd.pb >= u) {
                    if (err) *err = "non-topological or invalid parent index";
                    return false;
                }
                uint64_t out = 0ULL;
                if (!eval_op(nd.op,
                             nodes[static_cast<std::size_t>(nd.pa)].val,
                             nodes[static_cast<std::size_t>(nd.pb)].val,
                             pz.value_limit, out) ||
                    out != nd.val) {
                    if (err) *err = "arithmetic mismatch on node";
                    return false;
                }
            }
        }
        return true;
    }

    // Lift a verified program into a deduplicated, topologically-ordered SSA DagState.
    static bool from_program(
        const PuzzleData& pz,
        const std::vector<santa2026::Instruction>& prog,
        DagState& out_dag,
        std::string* err = nullptr) {
        out_dag.init_starts_only(pz);

        std::unordered_map<uint64_t, int> val_to_node;
        for (int u = 0; u < out_dag.num_starts; ++u) {
            val_to_node[out_dag.nodes[static_cast<std::size_t>(u)].val] = u;
        }

        std::vector<int> reg_node(static_cast<std::size_t>(pz.num_registers), -1);
        for (int r = 0; r < static_cast<int>(pz.starting_values.size()); ++r) {
            reg_node[static_cast<std::size_t>(r)] = val_to_node[pz.starting_values[static_cast<std::size_t>(r)]];
        }

        for (std::size_t step = 0; step < prog.size(); ++step) {
            const auto& ins = prog[step];
            if (ins.i < 0 || ins.i >= pz.num_registers ||
                ins.j < 0 || ins.j >= pz.num_registers ||
                ins.d < 0 || ins.d >= pz.num_registers) {
                if (err) *err = "register out of range during lift";
                return false;
            }
            const int na = reg_node[static_cast<std::size_t>(ins.i)];
            const int nb = reg_node[static_cast<std::size_t>(ins.j)];
            if (na < 0 || nb < 0) {
                if (err) *err = "undefined register during lift";
                return false;
            }
            const Op op = char_to_op(ins.op);
            uint64_t v = 0ULL;
            if (!eval_op(op,
                         out_dag.nodes[static_cast<std::size_t>(na)].val,
                         out_dag.nodes[static_cast<std::size_t>(nb)].val,
                         pz.value_limit, v)) {
                if (err) *err = "illegal arithmetic during lift";
                return false;
            }
            auto it = val_to_node.find(v);
            if (it != val_to_node.end()) {
                // Value already exists in SSA DAG (e.g., rematerialized in original program)
                reg_node[static_cast<std::size_t>(ins.d)] = it->second;
            } else {
                const int nid = static_cast<int>(out_dag.nodes.size());
                DagNode nd;
                nd.val = v;
                nd.op = op;
                nd.pa = na;
                nd.pb = nb;
                nd.is_start = false;
                out_dag.nodes.push_back(nd);
                val_to_node[v] = nid;
                reg_node[static_cast<std::size_t>(ins.d)] = nid;
            }
        }

        out_dag.recompute_metadata(pz);
        out_dag.prune_dead(pz, false);
        if (!out_dag.all_targets_covered(pz)) {
            if (err) *err = "not all targets covered after lift";
            return false;
        }
        return true;
    }

    // Exact dead-code elimination.
    // If respect_pins == true, any node with pin_ttl > 0 (and its transitive ancestors) is kept.
    int prune_dead(const PuzzleData& pz, bool respect_pins = true) {
        const int N = static_cast<int>(nodes.size());
        std::vector<uint8_t> keep(static_cast<std::size_t>(N), 0);
        for (int u = 0; u < num_starts; ++u) keep[static_cast<std::size_t>(u)] = 1;
        for (int u = N - 1; u >= num_starts; --u) {
            const auto& nd = nodes[static_cast<std::size_t>(u)];
            if (nd.is_target || (respect_pins && nd.pin_ttl > 0)) {
                keep[static_cast<std::size_t>(u)] = 1;
            }
            if (keep[static_cast<std::size_t>(u)]) {
                if (nd.pa >= 0) keep[static_cast<std::size_t>(nd.pa)] = 1;
                if (nd.pb >= 0) keep[static_cast<std::size_t>(nd.pb)] = 1;
            }
        }

        int removed = 0;
        std::vector<int> remap(static_cast<std::size_t>(N), -1);
        std::vector<DagNode> next_nodes;
        next_nodes.reserve(static_cast<std::size_t>(N));
        for (int u = 0; u < N; ++u) {
            if (!keep[static_cast<std::size_t>(u)]) {
                ++removed;
                continue;
            }
            const int nu = static_cast<int>(next_nodes.size());
            remap[static_cast<std::size_t>(u)] = nu;
            DagNode nd = nodes[static_cast<std::size_t>(u)];
            if (!nd.is_start) {
                nd.pa = remap[static_cast<std::size_t>(nd.pa)];
                nd.pb = remap[static_cast<std::size_t>(nd.pb)];
            }
            next_nodes.push_back(nd);
        }
        if (removed > 0) {
            nodes = std::move(next_nodes);
        }
        recompute_metadata(pz);
        return removed;
    }

    // Tick down pin_ttl on all speculative nodes (called once per accepted SA step).
    void decay_pins() noexcept {
        for (int u = num_starts; u < static_cast<int>(nodes.size()); ++u) {
            if (nodes[static_cast<std::size_t>(u)].pin_ttl > 0) {
                --nodes[static_cast<std::size_t>(u)].pin_ttl;
            }
        }
    }

    // Remove a subset of nodes marked by `remove_flag` (must be closed under forward descendants
    // so no kept node depends on a removed node), then optionally prune dead non-start nodes
    // that don't support any remaining kept target.
    DagState extract_kept_subgraph(
        const PuzzleData& pz,
        const std::vector<uint8_t>& remove_flag,
        bool prune_dead_for_remaining_targets) const {
        const int N = static_cast<int>(nodes.size());
        std::vector<uint8_t> keep(static_cast<std::size_t>(N), 1);
        for (int u = num_starts; u < N; ++u) {
            if (remove_flag[static_cast<std::size_t>(u)]) {
                keep[static_cast<std::size_t>(u)] = 0;
            } else {
                const auto& nd = nodes[static_cast<std::size_t>(u)];
                if (!keep[static_cast<std::size_t>(nd.pa)] || !keep[static_cast<std::size_t>(nd.pb)]) {
                    keep[static_cast<std::size_t>(u)] = 0;
                }
            }
        }

        DagState out;
        out.num_starts = num_starts;
        std::vector<int> remap(static_cast<std::size_t>(N), -1);
        out.nodes.reserve(static_cast<std::size_t>(N));
        for (int u = 0; u < N; ++u) {
            if (!keep[static_cast<std::size_t>(u)]) continue;
            const int nu = static_cast<int>(out.nodes.size());
            remap[static_cast<std::size_t>(u)] = nu;
            DagNode nd = nodes[static_cast<std::size_t>(u)];
            if (!nd.is_start) {
                nd.pa = remap[static_cast<std::size_t>(nd.pa)];
                nd.pb = remap[static_cast<std::size_t>(nd.pb)];
            }
            out.nodes.push_back(nd);
        }
        out.recompute_metadata(pz);
        if (prune_dead_for_remaining_targets) {
            out.prune_dead(pz, true);
        }
        return out;
    }

    // Forward descendants of node `hub` (including `hub`).
    std::vector<uint8_t> get_descendants_mask(int hub) const {
        const int N = static_cast<int>(nodes.size());
        std::vector<uint8_t> desc(static_cast<std::size_t>(N), 0);
        if (hub < num_starts || hub >= N) return desc;
        desc[static_cast<std::size_t>(hub)] = 1;
        for (int u = hub + 1; u < N; ++u) {
            const auto& nd = nodes[static_cast<std::size_t>(u)];
            if (desc[static_cast<std::size_t>(nd.pa)] || desc[static_cast<std::size_t>(nd.pb)]) {
                desc[static_cast<std::size_t>(u)] = 1;
            }
        }
        return desc;
    }

    // Cluster ruin: remove all computed nodes whose reach_mask is a subset of `cluster_mask`
    // (and reach_mask is non-empty, or dead unless pinned).
    // Guaranteed closed under forward descendants because reach_mask[child] <= reach_mask[parent]!
    DagState ruin_cluster(const PuzzleData& pz, const TargetMask& cluster_mask) const {
        const int N = static_cast<int>(nodes.size());
        std::vector<uint8_t> rem(static_cast<std::size_t>(N), 0);
        for (int u = num_starts; u < N; ++u) {
            const TargetMask rm = reach[static_cast<std::size_t>(u)];
            if (!rm.empty() && rm.is_subset_of(cluster_mask)) {
                rem[static_cast<std::size_t>(u)] = 1;
            }
        }
        return extract_kept_subgraph(pz, rem, false);
    }

    // Append a sequence of ValueSteps (each step's operands must already exist in DAG or earlier in steps).
    // Silently skips values already present in DAG. Returns count of newly added nodes (or -1 on error).
    int append_steps(
        const PuzzleData& pz,
        const std::vector<ValueStep>& steps,
        int pin_ttl_for_new = 0,
        bool mark_speculative = false) {
        std::unordered_map<uint64_t, int> v2n;
        v2n.reserve(nodes.size() * 2 + steps.size() * 2 + 16);
        for (int u = 0; u < static_cast<int>(nodes.size()); ++u) {
            v2n[nodes[static_cast<std::size_t>(u)].val] = u;
        }
        int added = 0;
        for (const auto& st : steps) {
            if (v2n.count(st.val)) continue;
            int ia = -1, ib = -1;
            Op op = st.op;
            if (st.is_unit_div) {
                if (num_starts <= 0) return -1;
                ia = 0;
                ib = 0;
                op = Op::Div;
            } else {
                auto ita = v2n.find(st.a);
                auto itb = v2n.find(st.b);
                if (ita == v2n.end() || itb == v2n.end()) return -1;
                ia = ita->second;
                ib = itb->second;
            }
            uint64_t chk = 0ULL;
            if (!eval_op(op,
                         nodes[static_cast<std::size_t>(ia)].val,
                         nodes[static_cast<std::size_t>(ib)].val,
                         pz.value_limit, chk) ||
                chk != st.val) {
                return -1;
            }
            const int nid = static_cast<int>(nodes.size());
            DagNode nd;
            nd.val = st.val;
            nd.op = op;
            nd.pa = ia;
            nd.pb = ib;
            nd.is_start = false;
            nd.pin_ttl = pin_ttl_for_new;
            nd.speculative_origin = mark_speculative;
            nodes.push_back(nd);
            v2n[st.val] = nid;
            ++added;
        }
        recompute_metadata(pz);
        return added;
    }

    // Count how many computed nodes have reach_count >= 2 (shared internal nodes).
    int count_shared_ops() const noexcept {
        int c = 0;
        for (int u = num_starts; u < static_cast<int>(nodes.size()); ++u) {
            if (reach_count[static_cast<std::size_t>(u)] >= 2) ++c;
        }
        return c;
    }

    // Count active speculative nodes currently used by >= 1 target!
    int count_adopted_speculative() const noexcept {
        int c = 0;
        for (int u = num_starts; u < static_cast<int>(nodes.size()); ++u) {
            if (nodes[static_cast<std::size_t>(u)].speculative_origin &&
                reach_count[static_cast<std::size_t>(u)] >= 1) {
                ++c;
            }
        }
        return c;
    }

    // Reorder computed nodes [num_starts..N-1] according to a valid topological order.
    // Preserves low-peak schedules across successive SA moves!
    bool reorder_by_topo(const PuzzleData& pz, const std::vector<int>& topo_order) {
        const int N = num_nodes();
        const int M = num_ops();
        if (static_cast<int>(topo_order.size()) != M) return false;
        std::vector<int> old_to_new(static_cast<std::size_t>(N), -1);
        std::vector<DagNode> next_nodes;
        next_nodes.reserve(static_cast<std::size_t>(N));
        for (int s = 0; s < num_starts; ++s) {
            old_to_new[static_cast<std::size_t>(s)] = s;
            next_nodes.push_back(nodes[static_cast<std::size_t>(s)]);
        }
        for (int idx = 0; idx < M; ++idx) {
            const int old_u = topo_order[static_cast<std::size_t>(idx)];
            if (old_u < num_starts || old_u >= N || old_to_new[static_cast<std::size_t>(old_u)] != -1) {
                return false;
            }
            const int new_u = num_starts + idx;
            old_to_new[static_cast<std::size_t>(old_u)] = new_u;
            DagNode nd = nodes[static_cast<std::size_t>(old_u)];
            const int na = old_to_new[static_cast<std::size_t>(nd.pa)];
            const int nb = old_to_new[static_cast<std::size_t>(nd.pb)];
            if (na < 0 || nb < 0 || na >= new_u || nb >= new_u) return false;
            nd.pa = na;
            nd.pb = nb;
            next_nodes.push_back(nd);
        }
        nodes = std::move(next_nodes);
        recompute_metadata(pz);
        return true;
    }

    // Fast exact redundant-node elimination: checks non-target computed nodes u with out_deg <= 3.
    // If every direct child c of u has an alternative 1-op recipe from nodes strictly before c
    // (excluding u), rewire those children and prune u (and any now-dead ancestors) for free!
    int try_eliminate_redundant_nodes(const PuzzleData& pz) {
        int total_saved = 0;
        for (int pass = 0; pass < 3; ++pass) {
            bool changed = false;
            const int N = num_nodes();
            std::vector<std::vector<int>> children(static_cast<std::size_t>(N));
            for (int u = num_starts; u < N; ++u) {
                const auto& nd = nodes[static_cast<std::size_t>(u)];
                children[static_cast<std::size_t>(nd.pa)].push_back(u);
                if (nd.pb != nd.pa) children[static_cast<std::size_t>(nd.pb)].push_back(u);
            }
            std::unordered_map<uint64_t, int> v2n;
            v2n.reserve(static_cast<std::size_t>(N) * 2 + 16);
            for (int u = 0; u < N; ++u) v2n[nodes[static_cast<std::size_t>(u)].val] = u;

            for (int u = num_starts; u < N; ++u) {
                if (nodes[static_cast<std::size_t>(u)].is_target) continue;
                if (nodes[static_cast<std::size_t>(u)].pin_ttl > 0) continue;
                const auto& ch = children[static_cast<std::size_t>(u)];
                if (ch.empty() || ch.size() > 3) continue;

                struct Rewire { int c; Op op; int a; int b; };
                std::vector<Rewire> rw;
                rw.reserve(ch.size());
                bool all_ok = true;

                for (int c : ch) {
                    const uint64_t cv = nodes[static_cast<std::size_t>(c)].val;
                    bool found = false;
                    for (int a = 0; a < c && !found; ++a) {
                        if (a == u) continue;
                        const uint64_t av = nodes[static_cast<std::size_t>(a)].val;
                        auto check_other = [&](uint64_t bv, Op op, bool swap_ab) -> bool {
                            if (bv == 0ULL || bv > pz.value_limit) return false;
                            auto it = v2n.find(bv);
                            if (it == v2n.end()) return false;
                            const int b = it->second;
                            if (b >= c || b == u) return false;
                            const int ia = swap_ab ? b : a;
                            const int ib = swap_ab ? a : b;
                            uint64_t chk = 0ULL;
                            if (eval_op(op, nodes[static_cast<std::size_t>(ia)].val,
                                        nodes[static_cast<std::size_t>(ib)].val, pz.value_limit, chk) &&
                                chk == cv) {
                                rw.push_back(Rewire{c, op, ia, ib});
                                return true;
                            }
                            return false;
                        };
                        if (cv > av && check_other(cv - av, Op::Add, false)) { found = true; break; }
                        if (cv <= pz.value_limit - av && check_other(cv + av, Op::Sub, true)) { found = true; break; }
                        if (av > cv && check_other(av - cv, Op::Sub, false)) { found = true; break; }
                        if (av >= 2ULL && (cv % av) == 0ULL && check_other(cv / av, Op::Mul, false)) { found = true; break; }
                        if (av >= 2ULL && static_cast<u128>(cv) * av <= pz.value_limit &&
                            check_other(cv * av, Op::Div, true)) { found = true; break; }
                    }
                    if (!found) {
                        all_ok = false;
                        break;
                    }
                }

                if (all_ok) {
                    for (const auto& r : rw) {
                        nodes[static_cast<std::size_t>(r.c)].op = r.op;
                        nodes[static_cast<std::size_t>(r.c)].pa = r.a;
                        nodes[static_cast<std::size_t>(r.c)].pb = r.b;
                    }
                    const int before = num_ops();
                    prune_dead(pz, true);
                    total_saved += (before - num_ops());
                    changed = true;
                    break;
                }
            }
            if (!changed) break;
        }
        return total_saved;
    }

    // Extract unique values for reg_sched::schedule_value_set.
    std::vector<uint64_t> all_values() const {
        std::vector<uint64_t> vals;
        vals.reserve(nodes.size());
        for (const auto& nd : nodes) vals.push_back(nd.val);
        return vals;
    }
};

}  // namespace dag_sa
