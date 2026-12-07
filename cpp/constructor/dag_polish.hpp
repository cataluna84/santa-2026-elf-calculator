#pragma once

#include "types.hpp"
#include "verifier.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <queue>
#include <vector>

namespace elf {

struct DagNode {
    uint64_t val = 0;
    uint8_t op = 0;
    int lhs = -1; // -1 for starting_values
    int rhs = -1;
    bool is_start = false;
    bool is_target = false;
    bool alive = true;
};

// Allocate <= p.registers registers for a valid topological DAG (nodes 0..K-1 are starts).
inline bool allocate_dag_to_program(const Puzzle& p, const std::vector<DagNode>& nodes,
                                    const std::vector<int>& order, Program& out_prog) {
    const int n = static_cast<int>(nodes.size());
    const int k_start = static_cast<int>(p.starting_values.size());
    const int num_regs = p.registers;

    // Map each node id to its position in `order` (-1 for starts, >= 0 for computed)
    std::vector<int> pos(n, -1);
    int sched_len = static_cast<int>(order.size());
    for (int s = 0; s < sched_len; ++s) {
        pos[order[s]] = s;
    }

    // Compute last use step for every node
    std::vector<int> last_use(n, -1);
    for (int s = 0; s < sched_len; ++s) {
        int u = order[s];
        int a = nodes[u].lhs;
        int b = nodes[u].rhs;
        if (a < 0 || b < 0) return false;
        if (pos[a] >= s || pos[b] >= s) return false; // violates topological order
        if (s > last_use[a]) last_use[a] = s;
        if (s > last_use[b]) last_use[b] = s;
    }

    std::vector<int> reg_of(n, -1);
    std::array<bool, MAX_REGS> reg_free{};
    reg_free.fill(true);

    for (int i = 0; i < k_start; ++i) {
        reg_of[i] = i;
        if (last_use[i] >= 0) {
            reg_free[i] = false;
        } else {
            // Starting value never read by any instruction; its register is free immediately!
            reg_free[i] = true;
        }
    }

    Program prog;
    prog.reserve(sched_len);

    for (int s = 0; s < sched_len; ++s) {
        int u = order[s];
        int a = nodes[u].lhs;
        int b = nodes[u].rhs;
        int ra = reg_of[a];
        int rb = reg_of[b];
        if (ra < 0 || rb < 0) return false;

        bool a_dies = (last_use[a] == s);
        bool b_dies = (last_use[b] == s);
        bool u_used_later = (last_use[u] > s);

        // Choose destination register d:
        // Instruction reads ra, rb before writing d, so dying ra or rb can be reused as d!
        int rd = -1;
        if (a_dies) {
            rd = ra;
        } else if (b_dies) {
            rd = rb;
        } else {
            for (int r = 0; r < num_regs; ++r) {
                if (reg_free[r]) {
                    rd = r;
                    break;
                }
            }
        }
        if (rd < 0) return false;

        prog.push_back(Instr{nodes[u].op, static_cast<uint8_t>(ra),
                             static_cast<uint8_t>(rb), static_cast<uint8_t>(rd)});

        // Free any dying operands (if not overwritten by rd)
        if (a_dies) {
            reg_of[a] = -1;
            if (ra != rd) reg_free[ra] = true;
        }
        if (b_dies && b != a) {
            reg_of[b] = -1;
            if (rb != rd) reg_free[rb] = true;
        }

        if (u_used_later) {
            reg_of[u] = rd;
            reg_free[rd] = false;
        } else {
            reg_of[u] = -1;
            reg_free[rd] = true;
        }
    }

    out_prog = std::move(prog);
    return true;
}

// Compute a min-live-register topological schedule for the alive computed nodes.
inline std::vector<int> min_live_toposort(const std::vector<DagNode>& nodes, int k_start) {
    const int n = static_cast<int>(nodes.size());
    std::vector<std::vector<int>> adj(n);
    std::vector<int> in_deg(n, 0);
    std::vector<int> rem_uses(n, 0);

    for (int u = k_start; u < n; ++u) {
        if (!nodes[u].alive) continue;
        int a = nodes[u].lhs;
        int b = nodes[u].rhs;
        adj[a].push_back(u);
        rem_uses[a]++;
        if (a >= k_start) in_deg[u]++;
        if (b != a) {
            adj[b].push_back(u);
            rem_uses[b]++;
            if (b >= k_start) in_deg[u]++;
        }
    }

    std::vector<int> ready;
    ready.reserve(n);
    for (int u = k_start; u < n; ++u) {
        if (nodes[u].alive && in_deg[u] == 0) ready.push_back(u);
    }

    std::vector<int> order;
    order.reserve(n);
    while (!ready.empty()) {
        int best_idx = 0;
        int best_score = 1e9;
        for (int idx = 0; idx < static_cast<int>(ready.size()); ++idx) {
            int u = ready[idx];
            int a = nodes[u].lhs;
            int b = nodes[u].rhs;
            int freed = 0;
            if (rem_uses[a] == 1) freed++;
            if (b != a && rem_uses[b] == 1) freed++;
            int added = (rem_uses[u] > 0) ? 1 : 0;
            int delta = added - freed;
            // Lower delta is better; tie-break by fewer remaining uses on parents, then original index
            int sc = delta * 100000 + (rem_uses[a] + rem_uses[b]) * 100 + (u % 100);
            if (sc < best_score) {
                best_score = sc;
                best_idx = idx;
            }
        }
        int u = ready[best_idx];
        ready[best_idx] = ready.back();
        ready.pop_back();
        order.push_back(u);

        int a = nodes[u].lhs;
        int b = nodes[u].rhs;
        rem_uses[a]--;
        if (b != a) rem_uses[b]--;
        for (int v : adj[u]) {
            if (--in_deg[v] == 0) ready.push_back(v);
        }
    }
    return order;
}

inline bool try_allocate_dag(const Puzzle& p, const std::vector<DagNode>& nodes, Program& out_prog) {
    const int n = static_cast<int>(nodes.size());
    const int k_start = static_cast<int>(p.starting_values.size());

    // Ordering 0: original topological order
    std::vector<int> orig_order;
    orig_order.reserve(n);
    for (int u = k_start; u < n; ++u) {
        if (nodes[u].alive) orig_order.push_back(u);
    }
    if (allocate_dag_to_program(p, nodes, orig_order, out_prog)) {
        return true;
    }

    // Ordering 1: min-live-register topological order
    auto ml_order = min_live_toposort(nodes, k_start);
    if (ml_order.size() == orig_order.size() && allocate_dag_to_program(p, nodes, ml_order, out_prog)) {
        return true;
    }

    return false;
}

// Lift a verified program into a clean Value-DAG (with instruction-level backward DCE already applied).
inline std::vector<DagNode> lift_program_to_dag(const Puzzle& p, const Program& prog) {
    const int k_start = static_cast<int>(p.starting_values.size());
    const int L = static_cast<int>(prog.size());

    FlatHashMap<uint8_t> target_set(p.targets.size() * 2 + 8);
    for (uint64_t t : p.targets) target_set.insert_if_absent(t, 1);

    std::vector<DagNode> nodes;
    nodes.reserve(k_start + L);
    std::array<int, MAX_REGS> reg_node{};
    reg_node.fill(-1);

    FlatHashMap<uint8_t> target_already_covered(p.targets.size() * 2 + 8);

    for (int i = 0; i < k_start; ++i) {
        DagNode nd;
        nd.val = p.starting_values[i];
        nd.is_start = true;
        nd.is_target = target_set.contains(nd.val);
        nd.alive = true;
        if (nd.is_target) target_already_covered.insert_if_absent(nd.val, 1);
        nodes.push_back(nd);
        reg_node[i] = i;
    }

    // Track first node producing each target (that wasn't already covered)
    std::vector<int> chosen_target_nodes;
    chosen_target_nodes.reserve(p.targets.size());

    for (int s = 0; s < L; ++s) {
        const Instr& ins = prog[s];
        int a = reg_node[ins.i];
        int b = reg_node[ins.j];
        uint64_t val = 0;
        apply_op(ins.op, nodes[a].val, nodes[b].val, p.value_limit, val);

        int id = static_cast<int>(nodes.size());
        DagNode nd;
        nd.val = val;
        nd.op = ins.op;
        nd.lhs = a;
        nd.rhs = b;
        nd.is_start = false;
        nd.is_target = false;
        nd.alive = false;
        if (target_set.contains(val) && !target_already_covered.contains(val)) {
            target_already_covered.insert_if_absent(val, 1);
            nd.is_target = true;
            chosen_target_nodes.push_back(id);
        }
        nodes.push_back(nd);
        reg_node[ins.d] = id;
    }

    // Backward DCE from chosen target nodes
    std::vector<int> stack = chosen_target_nodes;
    while (!stack.empty()) {
        int u = stack.back();
        stack.pop_back();
        if (nodes[u].alive) continue;
        nodes[u].alive = true;
        if (!nodes[u].is_start) {
            if (!nodes[nodes[u].lhs].alive) stack.push_back(nodes[u].lhs);
            if (!nodes[nodes[u].rhs].alive) stack.push_back(nodes[u].rhs);
        }
    }

    return nodes;
}

// Re-run backward DCE on a DAG in place (keeping all start nodes and alive target nodes).
inline void dag_dce_inplace(std::vector<DagNode>& nodes, int k_start) {
    const int n = static_cast<int>(nodes.size());
    std::vector<uint8_t> needed(n, 0);
    std::vector<int> stack;
    for (int i = 0; i < k_start; ++i) needed[i] = 1;
    for (int u = k_start; u < n; ++u) {
        if (nodes[u].alive && nodes[u].is_target) {
            needed[u] = 1;
            stack.push_back(u);
        }
    }
    while (!stack.empty()) {
        int u = stack.back();
        stack.pop_back();
        if (nodes[u].is_start) continue;
        int a = nodes[u].lhs;
        int b = nodes[u].rhs;
        if (!needed[a]) { needed[a] = 1; stack.push_back(a); }
        if (!needed[b]) { needed[b] = 1; stack.push_back(b); }
    }
    for (int u = k_start; u < n; ++u) {
        nodes[u].alive = (needed[u] != 0);
    }
}

// Find a valid 1-step derivation (op, a, b) of `target_val` using nodes in `avail_nodes` (and `val_to_node`).
inline bool find_1step_derivation(uint64_t target_val, uint64_t limit,
                                  const std::vector<int>& avail_nodes,
                                  const std::vector<DagNode>& nodes,
                                  const FlatHashMap<int>& val_to_node,
                                  uint8_t& out_op, int& out_a, int& out_b) {
    for (int a : avail_nodes) {
        uint64_t va = nodes[a].val;
        // 1. a + b = target_val  => b = target_val - va
        if (target_val > va) {
            if (const int* pb = val_to_node.find(target_val - va)) {
                out_op = OP_ADD; out_a = a; out_b = *pb;
                return true;
            }
        }
        // 2. b - a = target_val  => b = target_val + va
        if (static_cast<__uint128_t>(target_val) + va <= limit) {
            if (const int* pb = val_to_node.find(target_val + va)) {
                out_op = OP_SUB; out_a = *pb; out_b = a;
                return true;
            }
        }
        // 3. a - b = target_val  => b = va - target_val
        if (va > target_val) {
            if (const int* pb = val_to_node.find(va - target_val)) {
                out_op = OP_SUB; out_a = a; out_b = *pb;
                return true;
            }
        }
        // 4. a * b = target_val
        if (va > 0 && (target_val % va) == 0) {
            if (const int* pb = val_to_node.find(target_val / va)) {
                out_op = OP_MUL; out_a = a; out_b = *pb;
                return true;
            }
        }
        // 5. b / a = target_val  => b = target_val * va
        if (static_cast<__uint128_t>(target_val) * va <= limit) {
            if (const int* pb = val_to_node.find(target_val * va)) {
                out_op = OP_DIV; out_a = *pb; out_b = a;
                return true;
            }
        }
        // 6. a / b = target_val  => b = va / target_val
        if (target_val > 0 && (va % target_val) == 0) {
            if (const int* pb = val_to_node.find(va / target_val)) {
                out_op = OP_DIV; out_a = a; out_b = *pb;
                return true;
            }
        }
    }
    return false;
}

// Clean-room DAG Polish: DCE + duplicate collapse + helper bypass + exclusive-cone shortcutting.
// Always returns a strictly verified program with length <= input length.
inline Program polish_program_dag(const Puzzle& p, const Program& input_prog, bool deep_polish = true) {
    if (input_prog.empty()) return input_prog;
    Program best = input_prog;

    const int k_start = static_cast<int>(p.starting_values.size());
    std::vector<DagNode> nodes = lift_program_to_dag(p, input_prog);

    auto count_alive = [&](const std::vector<DagNode>& nds) -> size_t {
        size_t c = 0;
        for (size_t u = k_start; u < nds.size(); ++u) {
            if (nds[u].alive) ++c;
        }
        return c;
    };

    auto commit_if_better = [&](const std::vector<DagNode>& cand_nodes) -> bool {
        if (count_alive(cand_nodes) >= best.size()) return false;
        Program cand_prog;
        if (!try_allocate_dag(p, cand_nodes, cand_prog)) return false;
        if (cand_prog.size() >= best.size()) return false;
        if (!verify_program(p, cand_prog).ok) return false;
        best = std::move(cand_prog);
        return true;
    };

    // Pass 0: immediate DCE commit
    commit_if_better(nodes);

    // Pass 1: duplicate-value collapse
    {
        auto trial = nodes;
        FlatHashMap<int> first_of(trial.size() * 2 + 8);
        bool changed = false;
        for (int u = 0; u < static_cast<int>(trial.size()); ++u) {
            if (!trial[u].alive) continue;
            if (u >= k_start) {
                // Remap parents first
                if (const int* fa = first_of.find(trial[trial[u].lhs].val)) trial[u].lhs = *fa;
                if (const int* fb = first_of.find(trial[trial[u].rhs].val)) trial[u].rhs = *fb;
            }
            if (const int* prev = first_of.find(trial[u].val)) {
                if (u >= k_start) {
                    if (trial[u].is_target) {
                        trial[*prev].is_target = true;
                        trial[u].is_target = false;
                    }
                    trial[u].alive = false;
                    changed = true;
                }
            } else {
                first_of.insert_or_assign(trial[u].val, u);
            }
        }
        if (changed) {
            dag_dce_inplace(trial, k_start);
            if (commit_if_better(trial)) {
                nodes = std::move(trial);
            }
        }
    }

    if (!deep_polish) return best;

    // Pass 2: Iterative helper bypass (eliminate non-target helper nodes if all consumers have alt 1-step derivations)
    for (int round = 0; round < 3; ++round) {
        bool any_improved = false;
        const int n = static_cast<int>(nodes.size());

        // Build consumer lists
        std::vector<std::vector<int>> consumers(n);
        for (int u = k_start; u < n; ++u) {
            if (!nodes[u].alive) continue;
            consumers[nodes[u].lhs].push_back(u);
            if (nodes[u].rhs != nodes[u].lhs) consumers[nodes[u].rhs].push_back(u);
        }

        // Try eliminating helpers with fewest consumers first (up to 6 consumers)
        std::vector<int> helpers;
        for (int h = k_start; h < n; ++h) {
            if (nodes[h].alive && !nodes[h].is_target && consumers[h].size() <= 6) {
                helpers.push_back(h);
            }
        }
        std::sort(helpers.begin(), helpers.end(), [&](int a, int b) {
            if (consumers[a].size() != consumers[b].size()) return consumers[a].size() < consumers[b].size();
            return a > b;
        });

        for (int h : helpers) {
            if (!nodes[h].alive || nodes[h].is_target) continue;

            // Recompute current active consumers of h
            std::vector<int> h_cons;
            for (int u = h + 1; u < n; ++u) {
                if (!nodes[u].alive) continue;
                if (nodes[u].lhs == h || nodes[u].rhs == h) h_cons.push_back(u);
            }

            if (h_cons.empty()) {
                auto trial = nodes;
                trial[h].alive = false;
                dag_dce_inplace(trial, k_start);
                if (commit_if_better(trial)) {
                    nodes = std::move(trial);
                    any_improved = true;
                }
                continue;
            }

            // Try to re-derive every consumer without h
            struct Rewire { int u; uint8_t op; int a; int b; };
            std::vector<Rewire> rewires;
            rewires.reserve(h_cons.size());
            bool all_ok = true;

            for (int c : h_cons) {
                // Collect active nodes strictly before c, excluding h
                std::vector<int> avail;
                avail.reserve(c);
                FlatHashMap<int> v2n(c * 2 + 16);
                for (int x = 0; x < c; ++x) {
                    if (x == h || !nodes[x].alive) continue;
                    avail.push_back(x);
                    v2n.insert_if_absent(nodes[x].val, x);
                }
                uint8_t nop = 0;
                int na = -1, nb = -1;
                if (find_1step_derivation(nodes[c].val, p.value_limit, avail, nodes, v2n, nop, na, nb)) {
                    rewires.push_back(Rewire{c, nop, na, nb});
                } else {
                    all_ok = false;
                    break;
                }
            }

            if (all_ok) {
                auto trial = nodes;
                for (const auto& rw : rewires) {
                    trial[rw.u].op = rw.op;
                    trial[rw.u].lhs = rw.a;
                    trial[rw.u].rhs = rw.b;
                }
                trial[h].alive = false;
                dag_dce_inplace(trial, k_start);
                if (commit_if_better(trial)) {
                    nodes = std::move(trial);
                    any_improved = true;
                }
            }
        }
        if (!any_improved) break;
    }

    // Pass 3: Exclusive-cone shortcutting (if a node's exclusive cone costs >= 2 ops, try 1-op or 2-op shortcut!)
    {
        const int n = static_cast<int>(nodes.size());
        // Compute out-degrees
        std::vector<int> out_deg(n, 0);
        for (int u = k_start; u < n; ++u) {
            if (!nodes[u].alive) continue;
            out_deg[nodes[u].lhs]++;
            if (nodes[u].rhs != nodes[u].lhs) out_deg[nodes[u].rhs]++;
        }

        // Check nodes from back to front (targets & hubs)
        for (int v = n - 1; v >= k_start; --v) {
            if (!nodes[v].alive) continue;

            // Compute exclusive cone of v (strictly non-start, non-target ancestors only feeding v)
            std::vector<int> tmp_deg = out_deg;
            std::vector<uint8_t> in_cone(n, 0);
            std::vector<int> q;
            auto dec_parent = [&](int p_id) {
                if (p_id < k_start || !nodes[p_id].alive || nodes[p_id].is_target) return;
                if (--tmp_deg[p_id] == 0 && !in_cone[p_id]) {
                    in_cone[p_id] = 1;
                    q.push_back(p_id);
                }
            };
            dec_parent(nodes[v].lhs);
            if (nodes[v].rhs != nodes[v].lhs) dec_parent(nodes[v].rhs);
            size_t head = 0;
            while (head < q.size()) {
                int x = q[head++];
                dec_parent(nodes[x].lhs);
                if (nodes[x].rhs != nodes[x].lhs) dec_parent(nodes[x].rhs);
            }
            int cone_sz = static_cast<int>(q.size());
            if (cone_sz < 1) continue; // current cost to make v is cone_sz + 1 >= 2

            // Available earlier nodes strictly before v and NOT in exclusive cone
            std::vector<int> avail;
            avail.reserve(v);
            FlatHashMap<int> v2n(v * 2 + 16);
            for (int x = 0; x < v; ++x) {
                if (!nodes[x].alive || in_cone[x]) continue;
                avail.push_back(x);
                v2n.insert_if_absent(nodes[x].val, x);
            }

            // Try 1-op shortcut (saves >= cone_sz >= 1)
            uint8_t nop = 0;
            int na = -1, nb = -1;
            if (find_1step_derivation(nodes[v].val, p.value_limit, avail, nodes, v2n, nop, na, nb)) {
                auto trial = nodes;
                trial[v].op = nop;
                trial[v].lhs = na;
                trial[v].rhs = nb;
                dag_dce_inplace(trial, k_start);
                if (commit_if_better(trial)) {
                    nodes = std::move(trial);
                    // Recompute out_deg
                    std::fill(out_deg.begin(), out_deg.end(), 0);
                    for (int u = k_start; u < n; ++u) {
                        if (!nodes[u].alive) continue;
                        out_deg[nodes[u].lhs]++;
                        if (nodes[u].rhs != nodes[u].lhs) out_deg[nodes[u].rhs]++;
                    }
                    continue;
                }
            }

            // If cone_sz >= 2 (current cost >= 3), try 2-op shortcut: v = (a op1 b) op2 c
            if (cone_sz >= 2 && avail.size() <= 140) {
                // Build P1 of avail? Wait: invert 1 step from nodes[v].val using c in avail,
                // then check if intermediate w is 1-step from avail!
                // Even faster: build P1 hash map of avail only if avail.size() <= 90,
                // or invert 1 step from v (at most 6*|avail| <= 840 candidates) and test!
                // Actually building P1 of <= 70 nodes is ~70*70*2 = 9800 ops (~50 us), super fast!
                // Limit to last 64 alive nodes before v (most likely relevant) if avail > 64.
                std::vector<int> sub_avail = avail;
                if (sub_avail.size() > 64) {
                    // Keep first k_start + last (64 - k_start)
                    std::vector<int> trimmed;
                    trimmed.reserve(64);
                    for (int x : avail) {
                        if (x < k_start || static_cast<int>(trimmed.size()) < 24) trimmed.push_back(x);
                    }
                    for (int idx = static_cast<int>(avail.size()) - 1; idx >= 0 && trimmed.size() < 64; --idx) {
                        if (std::find(trimmed.begin(), trimmed.end(), avail[idx]) == trimmed.end()) {
                            trimmed.push_back(avail[idx]);
                        }
                    }
                    sub_avail = std::move(trimmed);
                }
                struct P1Mini { uint8_t op; int a; int b; };
                FlatHashMap<P1Mini> p1map(sub_avail.size() * sub_avail.size() * 2 + 64);
                const size_t sa = sub_avail.size();
                for (size_t i = 0; i < sa; ++i) {
                    int ia = sub_avail[i];
                    uint64_t va = nodes[ia].val;
                    for (size_t j = i; j < sa; ++j) {
                        int ib = sub_avail[j];
                        uint64_t vb = nodes[ib].val;
                        uint64_t r = 0;
                        if (apply_op(OP_ADD, va, vb, p.value_limit, r))
                            p1map.insert_if_absent(r, P1Mini{OP_ADD, ia, ib});
                        if (apply_op(OP_MUL, va, vb, p.value_limit, r))
                            p1map.insert_if_absent(r, P1Mini{OP_MUL, ia, ib});
                        if (va > vb)
                            p1map.insert_if_absent(va - vb, P1Mini{OP_SUB, ia, ib});
                        else if (vb > va)
                            p1map.insert_if_absent(vb - va, P1Mini{OP_SUB, ib, ia});
                        if (vb > 0 && va % vb == 0)
                            p1map.insert_if_absent(va / vb, P1Mini{OP_DIV, ia, ib});
                        if (va > 0 && vb % va == 0)
                            p1map.insert_if_absent(vb / va, P1Mini{OP_DIV, ib, ia});
                    }
                }

                uint64_t tv = nodes[v].val;
                bool found2 = false;
                P1Mini step1{};
                uint64_t mid_val = 0;
                uint8_t op2 = 0;
                int c_node = -1;
                bool mid_is_lhs = true;

                auto check_mid = [&](uint64_t w, uint8_t o2, int cn, bool ml) -> bool {
                    if (w == 0 || w > p.value_limit) return false;
                    if (const P1Mini* pm = p1map.find(w)) {
                        step1 = *pm; mid_val = w; op2 = o2; c_node = cn; mid_is_lhs = ml;
                        return true;
                    }
                    return false;
                };

                for (int cn : avail) {
                    uint64_t vc = nodes[cn].val;
                    if (tv > vc && check_mid(tv - vc, OP_ADD, cn, true)) { found2 = true; break; }
                    if (static_cast<__uint128_t>(tv) + vc <= p.value_limit &&
                        check_mid(tv + vc, OP_SUB, cn, true)) { found2 = true; break; }
                    if (vc > tv && check_mid(vc - tv, OP_SUB, cn, false)) { found2 = true; break; }
                    if (vc > 0 && tv % vc == 0 && check_mid(tv / vc, OP_MUL, cn, true)) { found2 = true; break; }
                    if (static_cast<__uint128_t>(tv) * vc <= p.value_limit &&
                        check_mid(tv * vc, OP_DIV, cn, true)) { found2 = true; break; }
                    if (tv > 0 && vc % tv == 0 && check_mid(vc / tv, OP_DIV, cn, false)) { found2 = true; break; }
                }

                if (found2) {
                    // Reuse one of the dying exclusive-cone slots right before v (or insert at earliest cone slot)
                    // All cone nodes are < v, and step1.a, step1.b, c_node are all < v!
                    // Simply pick the largest node index `slot` in `q` (wait: ensure slot > max(step1.a, step1.b))
                    // Actually easier: insert a new node in a rebuilt topological vector!
                    std::vector<DagNode> trial;
                    trial.reserve(nodes.size() + 1);
                    std::vector<int> old2new(nodes.size(), -1);
                    int mid_id = -1;
                    for (int x = 0; x < n; ++x) {
                        if (x == v) {
                            // Emit mid_node right before v
                            mid_id = static_cast<int>(trial.size());
                            DagNode mnd;
                            mnd.val = mid_val;
                            mnd.op = step1.op;
                            mnd.lhs = old2new[step1.a];
                            mnd.rhs = old2new[step1.b];
                            mnd.is_start = false;
                            mnd.is_target = false;
                            mnd.alive = true;
                            trial.push_back(mnd);

                            old2new[v] = static_cast<int>(trial.size());
                            DagNode vnd = nodes[v];
                            vnd.op = op2;
                            vnd.lhs = mid_is_lhs ? mid_id : old2new[c_node];
                            vnd.rhs = mid_is_lhs ? old2new[c_node] : mid_id;
                            trial.push_back(vnd);
                        } else {
                            old2new[x] = static_cast<int>(trial.size());
                            DagNode xnd = nodes[x];
                            if (!xnd.is_start && xnd.alive) {
                                xnd.lhs = old2new[xnd.lhs];
                                xnd.rhs = old2new[xnd.rhs];
                            }
                            trial.push_back(xnd);
                        }
                    }
                    dag_dce_inplace(trial, k_start);
                    if (commit_if_better(trial)) {
                        // Also refresh nodes and restart pass3? Safe to just break and keep improved best, or update!
                        nodes = std::move(trial);
                        break;
                    }
                }
            }
        }
    }

    return best;
}

} // namespace elf
