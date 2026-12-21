#pragma once

#include "types.hpp"

#include <algorithm>
#include <cstdint>
#include <queue>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace mps {

struct CrossRecipe {
    int a = -1;
    int b = -1;
    Op op = Op::Add;
};

struct ValueDag {
    int num_starts = 0;
    int num_ops = 0;
    int num_nodes = 0;  // num_starts + num_ops
    uint64_t value_limit = 0;
    int num_registers = 48;

    std::vector<uint64_t> val;
    std::vector<uint8_t> is_start;
    std::vector<uint8_t> is_target;
    std::vector<uint8_t> is_unit_zero_dep;  // non-start node with val==1 when num_starts>0

    // Primary recipe for computed node u in [num_starts, num_nodes)
    // For start nodes or unit_zero_dep nodes, p1 == p2 == -1.
    std::vector<int> p1;
    std::vector<int> p2;
    std::vector<Op> op;

    // Adjacency: unique children per node, unique parents per node (0, 1, or 2 elements).
    std::vector<std::vector<int>> children;
    std::vector<std::array<int, 2>> uparents;
    std::vector<uint8_t> num_uparents;

    // Alternative recipes within exact same node set V (populated optionally for Stage C).
    std::vector<std::vector<CrossRecipe>> cross_recipes;

    void rebuild_adjacency() {
        num_nodes = num_starts + num_ops;
        children.assign(static_cast<size_t>(num_nodes), {});
        uparents.assign(static_cast<size_t>(num_nodes), {-1, -1});
        num_uparents.assign(static_cast<size_t>(num_nodes), 0);

        for (int u = num_starts; u < num_nodes; ++u) {
            if (is_unit_zero_dep[static_cast<size_t>(u)]) {
                p1[static_cast<size_t>(u)] = -1;
                p2[static_cast<size_t>(u)] = -1;
                continue;
            }
            const int a = p1[static_cast<size_t>(u)];
            const int b = p2[static_cast<size_t>(u)];
            if (a >= 0) {
                uparents[static_cast<size_t>(u)][0] = a;
                num_uparents[static_cast<size_t>(u)] = 1;
                children[static_cast<size_t>(a)].push_back(u);
                if (b >= 0 && b != a) {
                    uparents[static_cast<size_t>(u)][1] = b;
                    num_uparents[static_cast<size_t>(u)] = 2;
                    children[static_cast<size_t>(b)].push_back(u);
                }
            }
        }
    }

    // Discover valid non-trivial cross-recipes (a op b == val[u]) strictly within V.
    void build_cross_recipes(int max_per_node = 48) {
        cross_recipes.assign(static_cast<size_t>(num_nodes), {});
        std::unordered_map<uint64_t, std::vector<int>> val_to_nodes;
        val_to_nodes.reserve(static_cast<size_t>(num_nodes) * 2);
        for (int v = 0; v < num_nodes; ++v) {
            val_to_nodes[val[static_cast<size_t>(v)]].push_back(v);
        }

        // Canonical unique node per value (prefer start node, else earliest node)
        std::vector<int> unique_nodes;
        unique_nodes.reserve(val_to_nodes.size());
        for (int v = 0; v < num_nodes; ++v) {
            auto& vec = val_to_nodes[val[static_cast<size_t>(v)]];
            if (vec[0] == v) unique_nodes.push_back(v);
        }

        auto add_rec = [&](int u, int a, int b, Op o) {
            if (a == u || b == u) return;
            if (val[static_cast<size_t>(a)] == val[static_cast<size_t>(u)] ||
                val[static_cast<size_t>(b)] == val[static_cast<size_t>(u)]) {
                return;  // exclude trivial x*1, x/1, or duplicate-val self-loop
            }
            auto& lst = cross_recipes[static_cast<size_t>(u)];
            if (static_cast<int>(lst.size()) >= max_per_node) return;
            for (const auto& r : lst) {
                if (r.op == o && r.a == a && r.b == b) return;
            }
            lst.push_back(CrossRecipe{a, b, o});
        };

        const size_t U = unique_nodes.size();
        for (size_t i = 0; i < U; ++i) {
            const int a = unique_nodes[i];
            const uint64_t va = val[static_cast<size_t>(a)];
            for (size_t j = i; j < U; ++j) {
                const int b = unique_nodes[j];
                const uint64_t vb = val[static_cast<size_t>(b)];
                uint64_t res = 0;

                // a + b
                if (eval_op(Op::Add, va, vb, value_limit, res)) {
                    auto it = val_to_nodes.find(res);
                    if (it != val_to_nodes.end()) {
                        for (int u : it->second) {
                            if (u >= num_starts && !is_unit_zero_dep[static_cast<size_t>(u)]) {
                                add_rec(u, a, b, Op::Add);
                            }
                        }
                    }
                }
                // a * b
                if (va > 1 && vb > 1 && eval_op(Op::Mul, va, vb, value_limit, res)) {
                    auto it = val_to_nodes.find(res);
                    if (it != val_to_nodes.end()) {
                        for (int u : it->second) {
                            if (u >= num_starts && !is_unit_zero_dep[static_cast<size_t>(u)]) {
                                add_rec(u, a, b, Op::Mul);
                            }
                        }
                    }
                }
                // |a - b|
                if (va != vb) {
                    const int hi = (va > vb) ? a : b;
                    const int lo = (va > vb) ? b : a;
                    const uint64_t vhi = (va > vb) ? va : vb;
                    const uint64_t vlo = (va > vb) ? vb : va;
                    if (eval_op(Op::Sub, vhi, vlo, value_limit, res)) {
                        auto it = val_to_nodes.find(res);
                        if (it != val_to_nodes.end()) {
                            for (int u : it->second) {
                                if (u >= num_starts && !is_unit_zero_dep[static_cast<size_t>(u)]) {
                                    add_rec(u, hi, lo, Op::Sub);
                                }
                            }
                        }
                    }
                    // max / min
                    if (vlo > 1 && (vhi % vlo) == 0 && eval_op(Op::Div, vhi, vlo, value_limit, res)) {
                        auto it = val_to_nodes.find(res);
                        if (it != val_to_nodes.end()) {
                            for (int u : it->second) {
                                if (u >= num_starts && !is_unit_zero_dep[static_cast<size_t>(u)]) {
                                    add_rec(u, hi, lo, Op::Div);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
};

struct ExtractedDag {
    ValueDag dag;
    std::vector<int> init_ord;  // topological order of computed nodes [num_starts..num_nodes-1]
    int duplicates_merged = 0;
    int dead_nodes_pruned = 0;
};

// Extract canonical Value-DAG from a verified program.
// When deduplicate == true, identical values are merged to their earliest definition
// (which preserves acyclicity because every reference only points to earlier nodes!).
// Dead non-target nodes are always pruned via reverse reachability from non-start targets.
inline ExtractedDag extract_value_dag(const Puzzle& puzzle, const Program& prog, bool deduplicate) {
    ExtractedDag out;
    const int n_starts = static_cast<int>(puzzle.starting_values.size());
    std::unordered_set<uint64_t> target_set(puzzle.targets.begin(), puzzle.targets.end());

    struct RawNode {
        uint64_t val = 0;
        bool is_start = false;
        bool is_target = false;
        bool is_unit = false;
        int p1 = -1;
        int p2 = -1;
        Op op = Op::Add;
    };

    std::vector<RawNode> raw;
    raw.reserve(static_cast<size_t>(n_starts) + prog.size());
    std::vector<int> reg_node(static_cast<size_t>(puzzle.registers), -1);
    std::unordered_map<uint64_t, int> first_node_of_val;
    first_node_of_val.reserve(prog.size() * 2 + 16);

    for (int k = 0; k < n_starts; ++k) {
        uint64_t v = puzzle.starting_values[static_cast<size_t>(k)];
        RawNode rn;
        rn.val = v;
        rn.is_start = true;
        rn.is_target = (target_set.count(v) > 0);
        raw.push_back(rn);
        auto it = first_node_of_val.find(v);
        if (it == first_node_of_val.end()) {
            first_node_of_val[v] = k;
            reg_node[static_cast<size_t>(k)] = k;
        } else {
            // Canonicalize duplicate starting register to first start node holding same value.
            reg_node[static_cast<size_t>(k)] = it->second;
        }
    }

    int dups_merged = 0;
    for (const auto& ins : prog) {
        int a = reg_node[static_cast<size_t>(ins.i)];
        int b = reg_node[static_cast<size_t>(ins.j)];
        if (a < 0 || b < 0) {
            throw std::runtime_error("Undefined register during DAG extraction");
        }
        uint64_t v = 0;
        if (!eval_op(ins.op, raw[static_cast<size_t>(a)].val, raw[static_cast<size_t>(b)].val,
                     puzzle.value_limit, v)) {
            throw std::runtime_error("Arithmetic failure during DAG extraction");
        }
        if (deduplicate) {
            auto it = first_node_of_val.find(v);
            if (it != first_node_of_val.end()) {
                reg_node[static_cast<size_t>(ins.d)] = it->second;
                ++dups_merged;
                continue;
            }
        }
        int id = static_cast<int>(raw.size());
        RawNode rn;
        rn.val = v;
        rn.is_start = false;
        rn.is_target = (target_set.count(v) > 0);
        rn.is_unit = (v == 1 && n_starts > 0 && !first_node_of_val.count(1));
        if (rn.is_unit) {
            rn.p1 = -1;
            rn.p2 = -1;
            rn.op = Op::Div;
        } else {
            rn.p1 = a;
            rn.p2 = b;
            rn.op = ins.op;
        }
        raw.push_back(rn);
        if (!first_node_of_val.count(v)) first_node_of_val[v] = id;
        reg_node[static_cast<size_t>(ins.d)] = id;
    }

    // Dead-code elimination: mark one witness node for every uncovered target, then reverse BFS.
    const int n_raw = static_cast<int>(raw.size());
    std::vector<uint8_t> needed(static_cast<size_t>(n_raw), 0);
    std::unordered_set<uint64_t> covered_targets;
    for (int k = 0; k < n_starts; ++k) {
        needed[static_cast<size_t>(k)] = 1;  // always preserve start slots 0..n_starts-1
        if (raw[static_cast<size_t>(k)].is_target) covered_targets.insert(raw[static_cast<size_t>(k)].val);
    }

    std::queue<int> q;
    for (int u = n_starts; u < n_raw; ++u) {
        if (raw[static_cast<size_t>(u)].is_target && !covered_targets.count(raw[static_cast<size_t>(u)].val)) {
            covered_targets.insert(raw[static_cast<size_t>(u)].val);
            needed[static_cast<size_t>(u)] = 1;
            q.push(u);
        }
    }
    while (!q.empty()) {
        int u = q.front();
        q.pop();
        int a = raw[static_cast<size_t>(u)].p1;
        int b = raw[static_cast<size_t>(u)].p2;
        if (a >= n_starts && !needed[static_cast<size_t>(a)]) {
            needed[static_cast<size_t>(a)] = 1;
            q.push(a);
        }
        if (b >= n_starts && !needed[static_cast<size_t>(b)]) {
            needed[static_cast<size_t>(b)] = 1;
            q.push(b);
        }
    }

    int dead_pruned = 0;
    std::vector<int> old_to_new(static_cast<size_t>(n_raw), -1);
    for (int k = 0; k < n_starts; ++k) old_to_new[static_cast<size_t>(k)] = k;
    int next_id = n_starts;
    for (int u = n_starts; u < n_raw; ++u) {
        if (needed[static_cast<size_t>(u)]) {
            old_to_new[static_cast<size_t>(u)] = next_id++;
        } else {
            ++dead_pruned;
        }
    }

    ValueDag dag;
    dag.num_starts = n_starts;
    dag.num_ops = next_id - n_starts;
    dag.num_nodes = next_id;
    dag.value_limit = puzzle.value_limit;
    dag.num_registers = puzzle.registers;
    dag.val.resize(static_cast<size_t>(next_id));
    dag.is_start.assign(static_cast<size_t>(next_id), 0);
    dag.is_target.assign(static_cast<size_t>(next_id), 0);
    dag.is_unit_zero_dep.assign(static_cast<size_t>(next_id), 0);
    dag.p1.assign(static_cast<size_t>(next_id), -1);
    dag.p2.assign(static_cast<size_t>(next_id), -1);
    dag.op.assign(static_cast<size_t>(next_id), Op::Add);

    for (int u = 0; u < n_raw; ++u) {
        int nu = old_to_new[static_cast<size_t>(u)];
        if (nu < 0) continue;
        const auto& rn = raw[static_cast<size_t>(u)];
        dag.val[static_cast<size_t>(nu)] = rn.val;
        dag.is_start[static_cast<size_t>(nu)] = rn.is_start ? 1 : 0;
        dag.is_target[static_cast<size_t>(nu)] = rn.is_target ? 1 : 0;
        dag.is_unit_zero_dep[static_cast<size_t>(nu)] = rn.is_unit ? 1 : 0;
        if (!rn.is_start && !rn.is_unit) {
            dag.p1[static_cast<size_t>(nu)] = old_to_new[static_cast<size_t>(rn.p1)];
            dag.p2[static_cast<size_t>(nu)] = old_to_new[static_cast<size_t>(rn.p2)];
            dag.op[static_cast<size_t>(nu)] = rn.op;
        } else if (rn.is_unit) {
            dag.op[static_cast<size_t>(nu)] = Op::Div;
        }
    }
    dag.rebuild_adjacency();

    out.init_ord.resize(static_cast<size_t>(dag.num_ops));
    for (int t = 0; t < dag.num_ops; ++t) out.init_ord[static_cast<size_t>(t)] = n_starts + t;
    out.dag = std::move(dag);
    out.duplicates_merged = dups_merged;
    out.dead_nodes_pruned = dead_pruned;
    return out;
}

// Prune dead non-target nodes from an existing ValueDag (e.g., after cross-recipe rewiring)
// while preserving the relative order of surviving nodes in `ord`.
inline bool prune_dead_nodes_in_place(ValueDag& dag, std::vector<int>& ord) {
    const int V = dag.num_nodes;
    const int S = dag.num_starts;
    std::vector<uint8_t> needed(static_cast<size_t>(V), 0);
    std::unordered_set<uint64_t> covered;
    for (int k = 0; k < S; ++k) {
        needed[static_cast<size_t>(k)] = 1;
        if (dag.is_target[static_cast<size_t>(k)]) covered.insert(dag.val[static_cast<size_t>(k)]);
    }
    std::queue<int> q;
    for (int u : ord) {
        if (dag.is_target[static_cast<size_t>(u)] && !covered.count(dag.val[static_cast<size_t>(u)])) {
            covered.insert(dag.val[static_cast<size_t>(u)]);
            needed[static_cast<size_t>(u)] = 1;
            q.push(u);
        }
    }
    while (!q.empty()) {
        int u = q.front();
        q.pop();
        for (int k = 0; k < dag.num_uparents[static_cast<size_t>(u)]; ++k) {
            int p = dag.uparents[static_cast<size_t>(u)][static_cast<size_t>(k)];
            if (p >= S && !needed[static_cast<size_t>(p)]) {
                needed[static_cast<size_t>(p)] = 1;
                q.push(p);
            }
        }
    }

    int kept_ops = 0;
    for (int u = S; u < V; ++u) kept_ops += needed[static_cast<size_t>(u)];
    if (kept_ops == dag.num_ops) return false;

    std::vector<int> old_to_new(static_cast<size_t>(V), -1);
    for (int k = 0; k < S; ++k) old_to_new[static_cast<size_t>(k)] = k;
    int next_id = S;
    for (int u = S; u < V; ++u) {
        if (needed[static_cast<size_t>(u)]) old_to_new[static_cast<size_t>(u)] = next_id++;
    }

    ValueDag nd;
    nd.num_starts = S;
    nd.num_ops = kept_ops;
    nd.num_nodes = next_id;
    nd.value_limit = dag.value_limit;
    nd.num_registers = dag.num_registers;
    nd.val.resize(static_cast<size_t>(next_id));
    nd.is_start.assign(static_cast<size_t>(next_id), 0);
    nd.is_target.assign(static_cast<size_t>(next_id), 0);
    nd.is_unit_zero_dep.assign(static_cast<size_t>(next_id), 0);
    nd.p1.assign(static_cast<size_t>(next_id), -1);
    nd.p2.assign(static_cast<size_t>(next_id), -1);
    nd.op.assign(static_cast<size_t>(next_id), Op::Add);

    for (int u = 0; u < V; ++u) {
        int nu = old_to_new[static_cast<size_t>(u)];
        if (nu < 0) continue;
        nd.val[static_cast<size_t>(nu)] = dag.val[static_cast<size_t>(u)];
        nd.is_start[static_cast<size_t>(nu)] = dag.is_start[static_cast<size_t>(u)];
        nd.is_target[static_cast<size_t>(nu)] = dag.is_target[static_cast<size_t>(u)];
        nd.is_unit_zero_dep[static_cast<size_t>(nu)] = dag.is_unit_zero_dep[static_cast<size_t>(u)];
        nd.op[static_cast<size_t>(nu)] = dag.op[static_cast<size_t>(u)];
        if (dag.p1[static_cast<size_t>(u)] >= 0) nd.p1[static_cast<size_t>(nu)] = old_to_new[static_cast<size_t>(dag.p1[static_cast<size_t>(u)])];
        if (dag.p2[static_cast<size_t>(u)] >= 0) nd.p2[static_cast<size_t>(nu)] = old_to_new[static_cast<size_t>(dag.p2[static_cast<size_t>(u)])];
    }
    nd.rebuild_adjacency();

    std::vector<int> new_ord;
    new_ord.reserve(static_cast<size_t>(kept_ops));
    for (int u : ord) {
        int nu = old_to_new[static_cast<size_t>(u)];
        if (nu >= 0) new_ord.push_back(nu);
    }
    dag = std::move(nd);
    ord = std::move(new_ord);
    return true;
}

// Exact greedy forward register allocation for a valid topological order `ord`.
// Guaranteed to succeed whenever max_t step_live(t) <= dag.num_registers, and produces
// a program whose backward liveness peak matches max_t step_live(t) identically.
inline bool allocate_registers(const ValueDag& dag, const std::vector<int>& ord, Program& out_prog) {
    const int N = dag.num_ops;
    const int V = dag.num_nodes;
    const int R = dag.num_registers;
    out_prog.clear();
    out_prog.reserve(static_cast<size_t>(N));

    if (static_cast<int>(ord.size()) != N) return false;

    std::vector<int> pos(static_cast<size_t>(V), -1);
    for (int t = 0; t < N; ++t) {
        int u = ord[static_cast<size_t>(t)];
        if (u < dag.num_starts || u >= V || pos[static_cast<size_t>(u)] != -1) return false;
        pos[static_cast<size_t>(u)] = t;
    }

    // Verify topological legality & compute exact last_use
    std::vector<int> last_use(static_cast<size_t>(V), -1);
    for (int t = 0; t < N; ++t) {
        int u = ord[static_cast<size_t>(t)];
        for (int k = 0; k < dag.num_uparents[static_cast<size_t>(u)]; ++k) {
            int p = dag.uparents[static_cast<size_t>(u)][static_cast<size_t>(k)];
            if (p >= dag.num_starts && pos[static_cast<size_t>(p)] >= t) return false;
            if (t > last_use[static_cast<size_t>(p)]) last_use[static_cast<size_t>(p)] = t;
        }
    }

    std::vector<int> node_reg(static_cast<size_t>(V), -1);
    std::vector<uint8_t> reg_busy(static_cast<size_t>(R), 0);

    for (int k = 0; k < dag.num_starts; ++k) {
        if (last_use[static_cast<size_t>(k)] >= 0) {
            node_reg[static_cast<size_t>(k)] = k;
            reg_busy[static_cast<size_t>(k)] = 1;
        }
    }

    int prev_written_reg = 0;  // reg 0 is always defined (starting_values[0])

    for (int t = 0; t < N; ++t) {
        int u = ord[static_cast<size_t>(t)];
        int r1 = -1;
        int r2 = -1;
        Op ins_op = dag.op[static_cast<size_t>(u)];
        int freed1 = -1;
        int freed2 = -1;

        if (dag.is_unit_zero_dep[static_cast<size_t>(u)]) {
            ins_op = Op::Div;
            // Pick a register ALREADY live across step t (zero extra liveness!), or prev_written_reg if span==0.
            int pick = -1;
            for (int r = 0; r < R; ++r) {
                if (reg_busy[static_cast<size_t>(r)]) {
                    pick = r;
                    break;
                }
            }
            if (pick < 0) pick = (t == 0) ? 0 : prev_written_reg;
            r1 = pick;
            r2 = pick;
        } else {
            int a = dag.p1[static_cast<size_t>(u)];
            int b = dag.p2[static_cast<size_t>(u)];
            r1 = node_reg[static_cast<size_t>(a)];
            r2 = node_reg[static_cast<size_t>(b)];
            if (r1 < 0 || r2 < 0) return false;
            if (last_use[static_cast<size_t>(a)] == t) {
                reg_busy[static_cast<size_t>(r1)] = 0;
                node_reg[static_cast<size_t>(a)] = -1;
                freed1 = r1;
            }
            if (b != a && last_use[static_cast<size_t>(b)] == t) {
                reg_busy[static_cast<size_t>(r2)] = 0;
                node_reg[static_cast<size_t>(b)] = -1;
                freed2 = r2;
            }
        }

        // Choose destination register d: prefer a just-freed source register, else lowest free register.
        int d = -1;
        if (freed1 >= 0 && !reg_busy[static_cast<size_t>(freed1)]) {
            d = freed1;
        } else if (freed2 >= 0 && !reg_busy[static_cast<size_t>(freed2)]) {
            d = freed2;
        } else {
            for (int r = 0; r < R; ++r) {
                if (!reg_busy[static_cast<size_t>(r)]) {
                    d = r;
                    break;
                }
            }
        }
        if (d < 0) return false;  // peak > R

        out_prog.push_back(Instr{ins_op, r1, r2, d});
        prev_written_reg = d;

        if (last_use[static_cast<size_t>(u)] > t) {
            node_reg[static_cast<size_t>(u)] = d;
            reg_busy[static_cast<size_t>(d)] = 1;
        }
    }
    return true;
}

}  // namespace mps
