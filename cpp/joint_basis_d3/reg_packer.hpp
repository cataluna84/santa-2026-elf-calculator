#pragma once

// Clean-room Exact 48-Register DAG Compactor, Minimum-Peak Topological Scheduler,
// Smooth-Phi Cone Rematerializer, Phase C1 Clone Re-Merger, and Strict Verifier Gate
// for JointBasis-D3-Exact (Santa 2026 - The Elf Calculator).

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <queue>
#include <random>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "exact_d3_table.hpp"
#include "reg_sched.hpp"
#include "verifier.hpp"

namespace joint_basis_d3 {

struct DagNode {
    uint64_t val = 0ULL;
    int pred_a = -1;
    int pred_b = -1;
    Op op = OP_ADD;
    bool is_start = false;
};

struct SsaDag {
    int n_starts = 0;
    std::vector<DagNode> nodes;

    int num_ops() const noexcept {
        return std::max(0, static_cast<int>(nodes.size()) - n_starts);
    }
};

struct DagLiveness {
    std::vector<int> birth;    // -1 for starts, step index 0..n_ops-1 for op nodes
    std::vector<int> death;    // last consumer step index (or birth if never read)
    std::vector<int> live_at;  // live register width at each op step t = 0..n_ops-1
    int peak = 0;
    int64_t phi = 0;           // smooth excess-pressure potential: sum_t max(0, live_at[t] - R)^2
};

struct PackReport {
    bool ok = false;
    int peak_before = 0;
    int peak_after = 0;
    int ops_before = 0;
    int ops_after = 0;
    int remat_ops_added = 0;
    int c1_ops_saved = 0;
    std::string stage_won = "none";
};

inline reg_sched::PuzzleSpec to_sched_spec(const santa2026::Puzzle& puzzle) {
    reg_sched::PuzzleSpec spec{};
    spec.starting_values.reserve(puzzle.starting_values.size());
    for (int64_t v : puzzle.starting_values) spec.starting_values.push_back(static_cast<uint64_t>(v));
    spec.targets.reserve(puzzle.targets.size());
    for (int64_t t : puzzle.targets) spec.targets.push_back(static_cast<uint64_t>(t));
    spec.value_limit = static_cast<uint64_t>(puzzle.value_limit);
    spec.num_registers = puzzle.registers;
    return spec;
}

inline std::vector<santa2026::Instruction> from_sched_prog(const std::vector<reg_sched::Instruction>& in) {
    std::vector<santa2026::Instruction> out;
    out.reserve(in.size());
    for (const auto& ins : in) {
        out.push_back(santa2026::Instruction{
            reg_sched::op_to_char(ins.op),
            static_cast<int>(ins.i),
            static_cast<int>(ins.j),
            static_cast<int>(ins.d)});
    }
    return out;
}

inline reg_sched::FixedDag dag_to_fixed_dag(const santa2026::Puzzle& puzzle, const SsaDag& dag) {
    reg_sched::FixedDag fd{};
    const int N = static_cast<int>(dag.nodes.size());
    fd.num_nodes = N;
    fd.values.resize(static_cast<std::size_t>(N));
    fd.is_start.assign(static_cast<std::size_t>(N), false);
    fd.is_target.assign(static_cast<std::size_t>(N), false);
    fd.pred_a.assign(static_cast<std::size_t>(N), -1);
    fd.pred_b.assign(static_cast<std::size_t>(N), -1);
    fd.op.assign(static_cast<std::size_t>(N), reg_sched::Op::Add);
    fd.any_defined_unit.assign(static_cast<std::size_t>(N), false);

    std::unordered_set<uint64_t> tset;
    for (int64_t t : puzzle.targets) tset.insert(static_cast<uint64_t>(t));

    fd.start_node_ids.resize(static_cast<std::size_t>(dag.n_starts));
    for (int u = 0; u < N; ++u) {
        const auto& nd = dag.nodes[static_cast<std::size_t>(u)];
        fd.values[static_cast<std::size_t>(u)] = nd.val;
        fd.is_start[static_cast<std::size_t>(u)] = nd.is_start;
        fd.is_target[static_cast<std::size_t>(u)] = (tset.count(nd.val) != 0U);
        if (nd.is_start) {
            if (u < dag.n_starts) fd.start_node_ids[static_cast<std::size_t>(u)] = u;
        } else {
            fd.pred_a[static_cast<std::size_t>(u)] = nd.pred_a;
            fd.pred_b[static_cast<std::size_t>(u)] = nd.pred_b;
            fd.op[static_cast<std::size_t>(u)] = static_cast<reg_sched::Op>(static_cast<uint8_t>(nd.op));
            if (nd.val == 1ULL && nd.op == OP_DIV && nd.pred_a == nd.pred_b) {
                fd.any_defined_unit[static_cast<std::size_t>(u)] = true;
                fd.pred_a[static_cast<std::size_t>(u)] = -1;
                fd.pred_b[static_cast<std::size_t>(u)] = -1;
            }
        }
    }
    return fd;
}

// Replay a verified register program into an exact clone-preserving SSA DAG.
inline bool lift_program_to_dag(
    const santa2026::Puzzle& puzzle,
    const std::vector<santa2026::Instruction>& prog,
    SsaDag& out_dag) {
    out_dag = SsaDag{};
    const int R = puzzle.registers;
    const uint64_t L = static_cast<uint64_t>(puzzle.value_limit);
    out_dag.n_starts = static_cast<int>(puzzle.starting_values.size());
    out_dag.nodes.reserve(puzzle.starting_values.size() + prog.size());

    std::vector<int> reg_node(static_cast<std::size_t>(R), -1);
    std::vector<uint64_t> reg_val(static_cast<std::size_t>(R), 0ULL);

    for (int i = 0; i < out_dag.n_starts; ++i) {
        const uint64_t v = static_cast<uint64_t>(puzzle.starting_values[static_cast<std::size_t>(i)]);
        if (v < 1ULL || v > L) return false;
        out_dag.nodes.push_back(DagNode{v, -1, -1, OP_ADD, true});
        reg_node[static_cast<std::size_t>(i)] = i;
        reg_val[static_cast<std::size_t>(i)] = v;
    }

    for (const auto& ins : prog) {
        if (ins.i < 0 || ins.i >= R || ins.j < 0 || ins.j >= R || ins.d < 0 || ins.d >= R) return false;
        const int na = reg_node[static_cast<std::size_t>(ins.i)];
        const int nb = reg_node[static_cast<std::size_t>(ins.j)];
        if (na < 0 || nb < 0) return false;
        Op op = OP_ADD;
        if (!char_to_op(ins.op, op)) return false;
        uint64_t out = 0ULL;
        if (!eval_op(op, reg_val[static_cast<std::size_t>(ins.i)], reg_val[static_cast<std::size_t>(ins.j)], L, out)) {
            return false;
        }
        const int new_id = static_cast<int>(out_dag.nodes.size());
        out_dag.nodes.push_back(DagNode{out, na, nb, op, false});
        reg_node[static_cast<std::size_t>(ins.d)] = new_id;
        reg_val[static_cast<std::size_t>(ins.d)] = out;
    }
    return true;
}

// Backward dead-code elimination preserving all starts and target coverage.
inline SsaDag run_dce(const santa2026::Puzzle& puzzle, const SsaDag& dag) {
    const int N = static_cast<int>(dag.nodes.size());
    const int S = dag.n_starts;
    std::unordered_set<uint64_t> needed_targets;
    for (int64_t t : puzzle.targets) needed_targets.insert(static_cast<uint64_t>(t));

    // Mark starts that already satisfy targets
    for (int u = 0; u < S && u < N; ++u) {
        needed_targets.erase(dag.nodes[static_cast<std::size_t>(u)].val);
    }

    std::vector<uint8_t> keep(static_cast<std::size_t>(N), 0U);
    for (int u = 0; u < S && u < N; ++u) keep[static_cast<std::size_t>(u)] = 1U;

    // For each unsatisfied target, keep its earliest producing node
    std::unordered_set<uint64_t> covered;
    for (int u = S; u < N; ++u) {
        const uint64_t v = dag.nodes[static_cast<std::size_t>(u)].val;
        if (needed_targets.count(v) != 0U && covered.count(v) == 0U) {
            keep[static_cast<std::size_t>(u)] = 1U;
            covered.insert(v);
        }
    }

    for (int u = N - 1; u >= S; --u) {
        if (keep[static_cast<std::size_t>(u)] == 0U) continue;
        const int pa = dag.nodes[static_cast<std::size_t>(u)].pred_a;
        const int pb = dag.nodes[static_cast<std::size_t>(u)].pred_b;
        if (pa >= 0 && pa < N) keep[static_cast<std::size_t>(pa)] = 1U;
        if (pb >= 0 && pb < N) keep[static_cast<std::size_t>(pb)] = 1U;
    }

    SsaDag out{};
    out.n_starts = S;
    std::vector<int> remap(static_cast<std::size_t>(N), -1);
    out.nodes.reserve(static_cast<std::size_t>(N));
    for (int u = 0; u < N; ++u) {
        if (keep[static_cast<std::size_t>(u)] == 0U) continue;
        DagNode nd = dag.nodes[static_cast<std::size_t>(u)];
        if (!nd.is_start) {
            nd.pred_a = remap[static_cast<std::size_t>(nd.pred_a)];
            nd.pred_b = remap[static_cast<std::size_t>(nd.pred_b)];
        }
        remap[static_cast<std::size_t>(u)] = static_cast<int>(out.nodes.size());
        out.nodes.push_back(nd);
    }
    return out;
}

// Common subexpression elimination (val -> earliest node) followed by DCE.
inline SsaDag run_cse(const santa2026::Puzzle& puzzle, const SsaDag& dag) {
    const int N = static_cast<int>(dag.nodes.size());
    const int S = dag.n_starts;
    SsaDag dedup{};
    dedup.n_starts = S;
    dedup.nodes.reserve(static_cast<std::size_t>(N));

    std::unordered_map<uint64_t, int> val_to_id;
    val_to_id.reserve(static_cast<std::size_t>(N) * 2U + 16U);
    std::vector<int> remap(static_cast<std::size_t>(N), -1);

    for (int u = 0; u < N; ++u) {
        const DagNode& nd = dag.nodes[static_cast<std::size_t>(u)];
        if (nd.is_start) {
            const int nid = static_cast<int>(dedup.nodes.size());
            dedup.nodes.push_back(nd);
            remap[static_cast<std::size_t>(u)] = nid;
            if (val_to_id.find(nd.val) == val_to_id.end()) {
                val_to_id[nd.val] = nid;
            }
        } else {
            auto it = val_to_id.find(nd.val);
            if (it != val_to_id.end()) {
                remap[static_cast<std::size_t>(u)] = it->second;
            } else {
                DagNode c = nd;
                c.pred_a = remap[static_cast<std::size_t>(nd.pred_a)];
                c.pred_b = remap[static_cast<std::size_t>(nd.pred_b)];
                const int nid = static_cast<int>(dedup.nodes.size());
                dedup.nodes.push_back(c);
                remap[static_cast<std::size_t>(u)] = nid;
                val_to_id[nd.val] = nid;
            }
        }
    }
    return run_dce(puzzle, dedup);
}

// Reorder a DAG according to a valid topological permutation of op node IDs [S .. N-1].
inline bool reorder_dag_by_topo(
    const SsaDag& dag,
    const std::vector<int>& op_order,
    SsaDag& out) {
    const int N = static_cast<int>(dag.nodes.size());
    const int S = dag.n_starts;
    if (static_cast<int>(op_order.size()) != N - S) return false;

    std::vector<int> remap(static_cast<std::size_t>(N), -1);
    out = SsaDag{};
    out.n_starts = S;
    out.nodes.reserve(static_cast<std::size_t>(N));
    for (int u = 0; u < S; ++u) {
        remap[static_cast<std::size_t>(u)] = u;
        out.nodes.push_back(dag.nodes[static_cast<std::size_t>(u)]);
    }
    for (int old_u : op_order) {
        if (old_u < S || old_u >= N || remap[static_cast<std::size_t>(old_u)] >= 0) return false;
        DagNode nd = dag.nodes[static_cast<std::size_t>(old_u)];
        if (nd.pred_a < 0 || nd.pred_b < 0) return false;
        const int na = remap[static_cast<std::size_t>(nd.pred_a)];
        const int nb = remap[static_cast<std::size_t>(nd.pred_b)];
        if (na < 0 || nb < 0) return false;
        nd.pred_a = na;
        nd.pred_b = nb;
        remap[static_cast<std::size_t>(old_u)] = static_cast<int>(out.nodes.size());
        out.nodes.push_back(nd);
    }
    return static_cast<int>(out.nodes.size()) == N;
}

// Compute exact DAG liveness and smooth excess-pressure potential Phi = sum_t max(0, live(t) - R)^2.
inline DagLiveness compute_dag_liveness(const SsaDag& dag, int R) {
    DagLiveness dl{};
    const int N = static_cast<int>(dag.nodes.size());
    const int S = dag.n_starts;
    const int n_ops = std::max(0, N - S);
    dl.birth.assign(static_cast<std::size_t>(N), -1);
    dl.death.assign(static_cast<std::size_t>(N), -1);
    dl.live_at.assign(static_cast<std::size_t>(n_ops), 0);
    if (n_ops == 0) return dl;

    for (int u = S; u < N; ++u) {
        dl.birth[static_cast<std::size_t>(u)] = u - S;
        dl.death[static_cast<std::size_t>(u)] = u - S;
    }
    for (int t = 0; t < n_ops; ++t) {
        const DagNode& nd = dag.nodes[static_cast<std::size_t>(S + t)];
        if (nd.pred_a >= 0) dl.death[static_cast<std::size_t>(nd.pred_a)] = t;
        if (nd.pred_b >= 0) dl.death[static_cast<std::size_t>(nd.pred_b)] = t;
    }

    // Track exact live count matching verifier.hpp semantics (operands read before write;
    // dying operand register can be reused by output d).
    int live_cnt = 0;
    for (int u = 0; u < S; ++u) {
        if (dl.death[static_cast<std::size_t>(u)] >= 0) ++live_cnt;
    }

    for (int t = 0; t < n_ops; ++t) {
        const int u = S + t;
        const DagNode& nd = dag.nodes[static_cast<std::size_t>(u)];
        const int before_w = live_cnt;

        int dying = 0;
        if (nd.pred_a >= 0 && dl.death[static_cast<std::size_t>(nd.pred_a)] == t) ++dying;
        if (nd.pred_b >= 0 && nd.pred_b != nd.pred_a && dl.death[static_cast<std::size_t>(nd.pred_b)] == t) ++dying;

        const int write_w = live_cnt - dying + 1;
        const int step_w = std::max(before_w, write_w);
        dl.live_at[static_cast<std::size_t>(t)] = step_w;
        if (step_w > dl.peak) dl.peak = step_w;
        if (step_w > R) {
            const int64_t ex = static_cast<int64_t>(step_w - R);
            dl.phi += ex * ex;
        }

        // Update live_cnt after step t
        live_cnt -= dying;
        if (dl.death[static_cast<std::size_t>(u)] > t) {
            ++live_cnt;
        }
    }
    return dl;
}

// Fast O(N) exact linear-scan register allocator on the DAG's topological order.
inline bool try_allocate_dag_direct(
    const santa2026::Puzzle& puzzle,
    const SsaDag& dag,
    std::vector<santa2026::Instruction>& out_prog,
    santa2026::VerifyResult& out_vr) {
    const int N = static_cast<int>(dag.nodes.size());
    const int S = dag.n_starts;
    const int n_ops = std::max(0, N - S);
    const int R = puzzle.registers;

    std::vector<int> last_use(static_cast<std::size_t>(N), -1);
    for (int t = 0; t < n_ops; ++t) {
        const DagNode& nd = dag.nodes[static_cast<std::size_t>(S + t)];
        if (nd.pred_a >= 0) last_use[static_cast<std::size_t>(nd.pred_a)] = t;
        if (nd.pred_b >= 0) last_use[static_cast<std::size_t>(nd.pred_b)] = t;
    }

    std::vector<int> node_reg(static_cast<std::size_t>(N), -1);
    std::vector<uint8_t> reg_busy(static_cast<std::size_t>(R), 0U);
    for (int u = 0; u < S; ++u) {
        if (u >= R) return false;
        node_reg[static_cast<std::size_t>(u)] = u;
        if (last_use[static_cast<std::size_t>(u)] >= 0) {
            reg_busy[static_cast<std::size_t>(u)] = 1U;
        }
    }

    std::vector<santa2026::Instruction> prog;
    prog.reserve(static_cast<std::size_t>(n_ops));

    for (int t = 0; t < n_ops; ++t) {
        const int u = S + t;
        const DagNode& nd = dag.nodes[static_cast<std::size_t>(u)];
        const int ra = node_reg[static_cast<std::size_t>(nd.pred_a)];
        const int rb = node_reg[static_cast<std::size_t>(nd.pred_b)];
        if (ra < 0 || rb < 0) return false;

        // Free operands dying at step t BEFORE choosing destination register d
        if (last_use[static_cast<std::size_t>(nd.pred_a)] == t) {
            reg_busy[static_cast<std::size_t>(ra)] = 0U;
        }
        if (last_use[static_cast<std::size_t>(nd.pred_b)] == t) {
            reg_busy[static_cast<std::size_t>(rb)] = 0U;
        }

        int rd = -1;
        // Prefer reusing a dying operand register to keep distinct registers tight
        if (reg_busy[static_cast<std::size_t>(ra)] == 0U) rd = ra;
        else if (reg_busy[static_cast<std::size_t>(rb)] == 0U) rd = rb;
        else {
            for (int r = 0; r < R; ++r) {
                if (reg_busy[static_cast<std::size_t>(r)] == 0U) {
                    rd = r;
                    break;
                }
            }
        }
        if (rd < 0) return false;

        prog.push_back(santa2026::Instruction{op_to_char(nd.op), ra, rb, rd});
        node_reg[static_cast<std::size_t>(u)] = rd;
        if (last_use[static_cast<std::size_t>(u)] > t) {
            reg_busy[static_cast<std::size_t>(rd)] = 1U;
        }
    }

    auto vr = santa2026::verify_program(puzzle, prog, true);
    if (!vr.valid || vr.peak_live_regs > R) return false;
    out_prog = std::move(prog);
    out_vr = std::move(vr);
    return true;
}

// Minimum-peak topological scheduler (priority queue minimizing live register delta,
// breaking ties by Sethi-Ullman / bottom-up urgency + randomized restarts).
inline std::vector<int> min_peak_topo_schedule(
    const SsaDag& dag,
    int R,
    uint64_t seed,
    int num_restarts,
    int& out_best_peak) {
    const int N = static_cast<int>(dag.nodes.size());
    const int S = dag.n_starts;
    const int n_ops = std::max(0, N - S);
    out_best_peak = 0;
    if (n_ops == 0) return {};

    std::vector<std::vector<int>> consumers(static_cast<std::size_t>(N));
    std::vector<int> init_indeg(static_cast<std::size_t>(N), 0);
    for (int u = S; u < N; ++u) {
        const DagNode& nd = dag.nodes[static_cast<std::size_t>(u)];
        if (nd.pred_a >= 0) {
            consumers[static_cast<std::size_t>(nd.pred_a)].push_back(u);
            if (nd.pred_a >= S) ++init_indeg[static_cast<std::size_t>(u)];
        }
        if (nd.pred_b >= 0 && nd.pred_b != nd.pred_a) {
            consumers[static_cast<std::size_t>(nd.pred_b)].push_back(u);
            if (nd.pred_b >= S) ++init_indeg[static_cast<std::size_t>(u)];
        }
    }

    // Bottom-up height (critical path distance to leaves) for urgency tie-breaking
    std::vector<int> height(static_cast<std::size_t>(N), 0);
    for (int u = N - 1; u >= 0; --u) {
        int h = 0;
        for (int c : consumers[static_cast<std::size_t>(u)]) {
            h = std::max(h, height[static_cast<std::size_t>(c)] + 1);
        }
        height[static_cast<std::size_t>(u)] = h;
    }

    std::vector<int> best_order;
    int best_peak = std::numeric_limits<int>::max();
    int64_t best_phi = std::numeric_limits<int64_t>::max();
    std::mt19937_64 rng(seed);

    for (int rep = 0; rep < std::max(1, num_restarts); ++rep) {
        std::vector<int> indeg = init_indeg;
        std::vector<int> rem_cons(static_cast<std::size_t>(N), 0);
        for (int u = 0; u < N; ++u) rem_cons[static_cast<std::size_t>(u)] = static_cast<int>(consumers[static_cast<std::size_t>(u)].size());

        std::vector<int> ready;
        ready.reserve(static_cast<std::size_t>(n_ops));
        for (int u = S; u < N; ++u) {
            if (indeg[static_cast<std::size_t>(u)] == 0) ready.push_back(u);
        }

        std::vector<int> order;
        order.reserve(static_cast<std::size_t>(n_ops));
        const bool use_noise = (rep > 0);
        const bool prefer_deep = (rep % 2 == 0);

        while (!ready.empty()) {
            std::size_t best_idx = 0U;
            double best_score = 1e18;

            for (std::size_t idx = 0; idx < ready.size(); ++idx) {
                const int u = ready[idx];
                const DagNode& nd = dag.nodes[static_cast<std::size_t>(u)];
                int frees = 0;
                if (nd.pred_a >= 0 && rem_cons[static_cast<std::size_t>(nd.pred_a)] == 1) ++frees;
                if (nd.pred_b >= 0 && nd.pred_b != nd.pred_a && rem_cons[static_cast<std::size_t>(nd.pred_b)] == 1) ++frees;
                const int allocs = (rem_cons[static_cast<std::size_t>(u)] > 0) ? 1 : 0;
                const int delta = allocs - frees;  // -2..+1 (lower is better!)

                // Secondary: nodes whose operands have few remaining consumers finish live ranges sooner.
                int min_op_rem = 1000;
                if (nd.pred_a >= 0) min_op_rem = std::min(min_op_rem, rem_cons[static_cast<std::size_t>(nd.pred_a)]);
                if (nd.pred_b >= 0) min_op_rem = std::min(min_op_rem, rem_cons[static_cast<std::size_t>(nd.pred_b)]);

                double sc = static_cast<double>(delta) * 100.0
                          + static_cast<double>(min_op_rem) * 3.0
                          + (prefer_deep ? -0.5 : 0.5) * static_cast<double>(height[static_cast<std::size_t>(u)]);
                if (use_noise) {
                    sc += static_cast<double>(rng() & 255ULL) * 0.04;
                }
                if (sc < best_score) {
                    best_score = sc;
                    best_idx = idx;
                }
            }

            const int chosen = ready[best_idx];
            ready[best_idx] = ready.back();
            ready.pop_back();
            order.push_back(chosen);

            const DagNode& nd = dag.nodes[static_cast<std::size_t>(chosen)];
            if (nd.pred_a >= 0) --rem_cons[static_cast<std::size_t>(nd.pred_a)];
            if (nd.pred_b >= 0 && nd.pred_b != nd.pred_a) --rem_cons[static_cast<std::size_t>(nd.pred_b)];

            for (int c : consumers[static_cast<std::size_t>(chosen)]) {
                --indeg[static_cast<std::size_t>(c)];
                if (indeg[static_cast<std::size_t>(c)] == 0) ready.push_back(c);
            }
        }

        if (static_cast<int>(order.size()) == n_ops) {
            SsaDag reord{};
            if (reorder_dag_by_topo(dag, order, reord)) {
                DagLiveness dl = compute_dag_liveness(reord, R);
                if (dl.peak < best_peak || (dl.peak == best_peak && dl.phi < best_phi)) {
                    best_peak = dl.peak;
                    best_phi = dl.phi;
                    best_order = std::move(order);
                    if (best_peak <= R) break;
                }
            }
        }
    }

    out_best_peak = (best_peak == std::numeric_limits<int>::max()) ? 0 : best_peak;
    return best_order;
}

// Phase C1 Clone Re-Merger: merges redundant rematerialized clones u2 -> u1 whenever
// the merged DAG still packs into <= R registers and passes exact verify_program!
inline int run_phase_c1_clone_remerge(
    const santa2026::Puzzle& puzzle,
    std::vector<santa2026::Instruction>& prog,
    santa2026::VerifyResult& vr,
    uint64_t& seed,
    double time_limit_sec = 0.35) {
    if (!vr.valid || time_limit_sec <= 0.0) return 0;
    const auto t0 = std::chrono::steady_clock::now();
    auto elapsed = [&]() -> double {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    };

    SsaDag cur_dag{};
    if (!lift_program_to_dag(puzzle, prog, cur_dag)) return 0;
    cur_dag = run_dce(puzzle, cur_dag);

    const int init_len = vr.length;
    const int R = puzzle.registers;
    const reg_sched::PuzzleSpec spec = to_sched_spec(puzzle);

    while (elapsed() < time_limit_sec) {
        const int N = static_cast<int>(cur_dag.nodes.size());
        const int S = cur_dag.n_starts;
        std::unordered_map<uint64_t, std::vector<int>> val_occ;
        val_occ.reserve(static_cast<std::size_t>(N) * 2U + 16U);
        for (int u = 0; u < N; ++u) {
            val_occ[cur_dag.nodes[static_cast<std::size_t>(u)].val].push_back(u);
        }

        struct MergeCand {
            int u2;
            int u1;
            int span;
        };
        std::vector<MergeCand> cands;
        for (const auto& kv : val_occ) {
            const auto& occ = kv.second;
            if (occ.size() < 2U) continue;
            for (std::size_t i = 1U; i < occ.size(); ++i) {
                const int u2 = occ[i];
                if (u2 < S || cur_dag.nodes[static_cast<std::size_t>(u2)].is_start) continue;
                cands.push_back(MergeCand{u2, occ[i - 1U], u2 - occ[i - 1U]});
                if (i >= 2U) cands.push_back(MergeCand{u2, occ[0], u2 - occ[0]});
            }
        }
        if (cands.empty()) break;

        std::sort(cands.begin(), cands.end(), [](const MergeCand& a, const MergeCand& b) {
            return a.span < b.span;
        });

        bool improved = false;
        const std::size_t max_tries = std::min<std::size_t>(cands.size(), 24U);
        for (std::size_t ci = 0; ci < max_tries && elapsed() < time_limit_sec; ++ci) {
            const int u2 = cands[ci].u2;
            const int u1 = cands[ci].u1;
            SsaDag cand = cur_dag;
            for (int u = S; u < N; ++u) {
                if (cand.nodes[static_cast<std::size_t>(u)].pred_a == u2) {
                    cand.nodes[static_cast<std::size_t>(u)].pred_a = u1;
                }
                if (cand.nodes[static_cast<std::size_t>(u)].pred_b == u2) {
                    cand.nodes[static_cast<std::size_t>(u)].pred_b = u1;
                }
            }
            cand = run_dce(puzzle, cand);
            if (cand.num_ops() >= vr.length) continue;

            std::vector<santa2026::Instruction> cprog;
            santa2026::VerifyResult cvr{};
            bool packed = try_allocate_dag_direct(puzzle, cand, cprog, cvr);
            if (!packed) {
                int mpk = 0;
                auto ord = min_peak_topo_schedule(cand, R, ++seed, 4, mpk);
                SsaDag reord{};
                if (mpk <= R && reorder_dag_by_topo(cand, ord, reord)) {
                    packed = try_allocate_dag_direct(puzzle, reord, cprog, cvr);
                }
            }
            if (!packed) {
                reg_sched::FixedDag fd = dag_to_fixed_dag(puzzle, cand);
                reg_sched::ScheduleOptions opts{};
                opts.mode = reg_sched::Mode::Fast;
                opts.target_registers = R;
                opts.early_stop_at_target = true;
                opts.allow_cross_recipes = false;
                opts.prune_dead_nodes = true;
                opts.minimize_peak_strictly = true;
                opts.max_recomputations = 0;
                opts.time_budget_ms = 25.0;
                opts.seed = ++seed;
                opts.verify = true;
                auto sr = reg_sched::schedule_fixed_dag(spec, fd, opts);
                if (sr.feasible && sr.verified) {
                    auto p2 = from_sched_prog(sr.program);
                    auto v2 = santa2026::verify_program(puzzle, p2, true);
                    if (v2.valid && v2.peak_live_regs <= R) {
                        cprog = std::move(p2);
                        cvr = std::move(v2);
                        packed = true;
                    }
                }
            }

            if (packed && cvr.valid && cvr.peak_live_regs <= R && cvr.length < vr.length) {
                prog = std::move(cprog);
                vr = std::move(cvr);
                if (!lift_program_to_dag(puzzle, prog, cur_dag)) return init_len - vr.length;
                cur_dag = run_dce(puzzle, cur_dag);
                improved = true;
                break;
            }
        }
        if (!improved) break;
    }
    return std::max(0, init_len - vr.length);
}

namespace packer_detail {

struct RematAction {
    int target_u = -1;     // long-lived node to rematerialize at t_late
    int t_late = -1;       // op step index where late consumers begin
    int cost_ops = 1;      // 1 or 2 extra ops
    int span_cov = 0;      // number of excess-pressure steps relieved
    Op op1 = OP_ADD;
    int a1 = -1;
    int b1 = -1;
    uint64_t v1 = 0ULL;
    Op op2 = OP_ADD;
    int a2 = -1;           // -2 means newly created node from op1
    int b2 = -1;           // -2 means newly created node from op1
    uint64_t v2 = 0ULL;
};

// Apply a 1-op or 2-op rematerialization of target_u right before step t_late,
// rewiring all consumers of target_u at step >= t_late to the fresh clone!
inline bool apply_remat_action(
    const santa2026::Puzzle& puzzle,
    const SsaDag& dag,
    const RematAction& act,
    SsaDag& out_dag) {
    const int N = static_cast<int>(dag.nodes.size());
    const int S = dag.n_starts;
    const int insert_pos = S + act.t_late;
    if (act.target_u < 0 || act.target_u >= N || insert_pos < S || insert_pos >= N) return false;

    SsaDag built{};
    built.n_starts = S;
    built.nodes.reserve(static_cast<std::size_t>(N + act.cost_ops));
    std::vector<int> remap(static_cast<std::size_t>(N), -1);

    for (int u = 0; u < insert_pos; ++u) {
        DagNode nd = dag.nodes[static_cast<std::size_t>(u)];
        if (!nd.is_start) {
            nd.pred_a = remap[static_cast<std::size_t>(nd.pred_a)];
            nd.pred_b = remap[static_cast<std::size_t>(nd.pred_b)];
        }
        remap[static_cast<std::size_t>(u)] = static_cast<int>(built.nodes.size());
        built.nodes.push_back(nd);
    }

    int new_u = -1;
    if (act.cost_ops == 1) {
        if (act.a2 < 0 || act.b2 < 0 || act.a2 >= insert_pos || act.b2 >= insert_pos) return false;
        const int ra = remap[static_cast<std::size_t>(act.a2)];
        const int rb = remap[static_cast<std::size_t>(act.b2)];
        if (ra < 0 || rb < 0) return false;
        uint64_t chk = 0ULL;
        if (!eval_op(act.op2, built.nodes[static_cast<std::size_t>(ra)].val,
                     built.nodes[static_cast<std::size_t>(rb)].val,
                     static_cast<uint64_t>(puzzle.value_limit), chk) ||
            chk != act.v2) {
            return false;
        }
        new_u = static_cast<int>(built.nodes.size());
        built.nodes.push_back(DagNode{act.v2, ra, rb, act.op2, false});
    } else {
        if (act.a1 < 0 || act.b1 < 0 || act.a1 >= insert_pos || act.b1 >= insert_pos) return false;
        const int ra1 = remap[static_cast<std::size_t>(act.a1)];
        const int rb1 = remap[static_cast<std::size_t>(act.b1)];
        if (ra1 < 0 || rb1 < 0) return false;
        uint64_t chk1 = 0ULL;
        if (!eval_op(act.op1, built.nodes[static_cast<std::size_t>(ra1)].val,
                     built.nodes[static_cast<std::size_t>(rb1)].val,
                     static_cast<uint64_t>(puzzle.value_limit), chk1) ||
            chk1 != act.v1) {
            return false;
        }
        const int mid_u = static_cast<int>(built.nodes.size());
        built.nodes.push_back(DagNode{act.v1, ra1, rb1, act.op1, false});

        const int ra2 = (act.a2 == -2) ? mid_u : remap[static_cast<std::size_t>(act.a2)];
        const int rb2 = (act.b2 == -2) ? mid_u : remap[static_cast<std::size_t>(act.b2)];
        if (ra2 < 0 || rb2 < 0) return false;
        uint64_t chk2 = 0ULL;
        if (!eval_op(act.op2, built.nodes[static_cast<std::size_t>(ra2)].val,
                     built.nodes[static_cast<std::size_t>(rb2)].val,
                     static_cast<uint64_t>(puzzle.value_limit), chk2) ||
            chk2 != act.v2) {
            return false;
        }
        new_u = static_cast<int>(built.nodes.size());
        built.nodes.push_back(DagNode{act.v2, ra2, rb2, act.op2, false});
    }

    for (int u = insert_pos; u < N; ++u) {
        DagNode nd = dag.nodes[static_cast<std::size_t>(u)];
        if (!nd.is_start) {
            nd.pred_a = (nd.pred_a == act.target_u) ? new_u : remap[static_cast<std::size_t>(nd.pred_a)];
            nd.pred_b = (nd.pred_b == act.target_u) ? new_u : remap[static_cast<std::size_t>(nd.pred_b)];
        }
        remap[static_cast<std::size_t>(u)] = static_cast<int>(built.nodes.size());
        built.nodes.push_back(nd);
    }

    out_dag = run_dce(puzzle, built);
    return true;
}

}  // namespace packer_detail

// Full 48-Register Packer:
//   Stage 0: Direct linear-scan allocation
//   Stage 1: Min-peak topological scheduler + reg_sched Fast/Thorough + ValueSet cross-recipes (0 extra ops)
//   Stage 2: reg_sched built-in recomputation
//   Stage 3: Smooth-Phi (Phi = sum_t max(0, live(t) - R)^2) Cone Rematerializer
//   Stage 4: Phase C1 Clone Re-Merger + strict santa2026::verify_program gate
inline bool pack_dag_to_registers(
    const santa2026::Puzzle& puzzle,
    const SsaDag& dag_in,
    uint64_t seed,
    int max_remat_ops,
    std::vector<santa2026::Instruction>& out_prog,
    santa2026::VerifyResult& out_vr,
    PackReport& out_rep,
    double time_budget_ms = 600.0,
    bool fast_mode = false) {
    out_rep = PackReport{};
    SsaDag clean = run_dce(puzzle, dag_in);
    const int base_ops = clean.num_ops();
    const int R = puzzle.registers;
    const uint64_t L = static_cast<uint64_t>(puzzle.value_limit);
    out_rep.ops_before = base_ops;

    const auto t0 = std::chrono::steady_clock::now();
    auto elapsed_ms = [&]() -> double {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    };

    // Stage 0: Fast direct allocation on current topological order
    if (try_allocate_dag_direct(puzzle, clean, out_prog, out_vr)) {
        out_rep.ok = true;
        out_rep.peak_before = out_vr.peak_live_regs;
        out_rep.peak_after = out_vr.peak_live_regs;
        out_rep.ops_after = out_vr.length;
        out_rep.stage_won = "stage0_direct";
        return true;
    }

    uint64_t lseed = seed + 17ULL;
    const reg_sched::PuzzleSpec spec = to_sched_spec(puzzle);

    auto finalize_ok = [&](std::vector<santa2026::Instruction>&& p,
                           santa2026::VerifyResult&& v,
                           const char* label) -> bool {
        if (!v.valid || v.peak_live_regs > R) return false;
        out_prog = std::move(p);
        out_vr = std::move(v);
        out_rep.ok = true;
        out_rep.stage_won = label;
        out_rep.remat_ops_added = std::max(0, out_vr.length - base_ops);
        if (out_rep.remat_ops_added > 0) {
            const double c1_sec = fast_mode ? 0.12 : 0.45;
            out_rep.c1_ops_saved = run_phase_c1_clone_remerge(puzzle, out_prog, out_vr, lseed, c1_sec);
            out_rep.remat_ops_added = std::max(0, out_vr.length - base_ops);
        }
        out_rep.peak_after = out_vr.peak_live_regs;
        out_rep.ops_after = out_vr.length;
        return true;
    };

    // Stage 1A: Custom min-peak topological scheduler
    int mpk = 0;
    std::vector<int> best_ord = min_peak_topo_schedule(clean, R, ++lseed, fast_mode ? 4 : 8, mpk);
    out_rep.peak_before = mpk;
    if (!best_ord.empty()) {
        SsaDag reord{};
        if (reorder_dag_by_topo(clean, best_ord, reord)) {
            std::vector<santa2026::Instruction> p;
            santa2026::VerifyResult v{};
            if (try_allocate_dag_direct(puzzle, reord, p, v)) {
                return finalize_ok(std::move(p), std::move(v), "stage1_min_peak");
            }
            clean = std::move(reord);
        }
    }

    // Stage 1B: reg_sched Fast & Thorough FixedDag + ValueSet cross-recipes (0 extra ops)
    reg_sched::FixedDag fd0 = dag_to_fixed_dag(puzzle, clean);
    reg_sched::ScheduleOptions opts{};
    opts.mode = reg_sched::Mode::Fast;
    opts.target_registers = R;
    opts.early_stop_at_target = true;
    opts.allow_cross_recipes = false;
    opts.prune_dead_nodes = true;
    opts.minimize_peak_strictly = true;
    opts.max_recomputations = 0;
    opts.time_budget_ms = fast_mode ? 25.0 : 50.0;
    opts.seed = ++lseed;
    opts.verify = true;
    opts.check_competition_limits = true;

    auto try_accept_sr = [&](const reg_sched::ScheduleResult& sr, const char* label) -> bool {
        if (!sr.feasible || !sr.verified) return false;
        auto p = from_sched_prog(sr.program);
        auto v = santa2026::verify_program(puzzle, p, true);
        return finalize_ok(std::move(p), std::move(v), label);
    };

    auto sr0 = reg_sched::schedule_fixed_dag(spec, fd0, opts);
    if (sr0.peak_registers > 0 && (out_rep.peak_before <= 0 || sr0.peak_registers < out_rep.peak_before)) {
        out_rep.peak_before = sr0.peak_registers;
    }
    if (try_accept_sr(sr0, "stage1_sched_fast")) return true;

    if (!fast_mode && elapsed_ms() < time_budget_ms * 0.45) {
        opts.mode = reg_sched::Mode::Thorough;
        opts.time_budget_ms = std::min(160.0, time_budget_ms * 0.25);
        opts.seed = ++lseed;
        auto srt = reg_sched::schedule_fixed_dag(spec, fd0, opts);
        if (srt.peak_registers > 0 && srt.peak_registers < out_rep.peak_before) {
            out_rep.peak_before = srt.peak_registers;
            sr0 = srt;
        }
        if (try_accept_sr(srt, "stage1_sched_thorough")) return true;

        // Try ValueSet cross-recipes (can drop peak with 0 extra ops!)
        std::vector<uint64_t> vset;
        vset.reserve(clean.nodes.size());
        for (const auto& nd : clean.nodes) vset.push_back(nd.val);
        std::sort(vset.begin(), vset.end());
        vset.erase(std::unique(vset.begin(), vset.end()), vset.end());
        opts.allow_cross_recipes = true;
        opts.time_budget_ms = std::min(160.0, time_budget_ms * 0.25);
        opts.seed = ++lseed;
        auto srv = reg_sched::schedule_value_set(spec, vset, opts);
        if (try_accept_sr(srv, "stage1_valueset")) return true;
    }

    if (max_remat_ops <= 0) return false;

    // Stage 2: reg_sched built-in recomputation repair
    if (!fast_mode && elapsed_ms() < time_budget_ms * 0.65) {
        opts.mode = reg_sched::Mode::Thorough;
        opts.allow_cross_recipes = false;
        opts.max_recomputations = std::min(max_remat_ops, 16);
        opts.time_budget_ms = std::min(220.0, time_budget_ms * 0.30);
        opts.seed = ++lseed;
        auto srr = reg_sched::schedule_fixed_dag(spec, fd0, opts);
        if (try_accept_sr(srr, "stage2_sched_remat")) return true;
    }

    // Stage 3: Smooth-Phi Excess-Pressure Potential Cone Rematerializer
    SsaDag work = clean;
    if (sr0.topo_order.size() == static_cast<std::size_t>(work.num_ops())) {
        SsaDag reord{};
        if (reorder_dag_by_topo(work, sr0.topo_order, reord)) work = std::move(reord);
    }

    DagLiveness cur_dl = compute_dag_liveness(work, R);
    int cur_peak = cur_dl.peak;
    int64_t cur_phi = cur_dl.phi;
    int lateral_streak = 0;

    const int max_iters = std::min(max_remat_ops, 40);
    for (int iter = 0; iter < max_iters && cur_peak > R && elapsed_ms() < time_budget_ms; ++iter) {
        const int added = work.num_ops() - base_ops;
        if (added >= max_remat_ops) break;

        const int N = static_cast<int>(work.nodes.size());
        const int S = work.n_starts;
        const int n_ops = N - S;
        if (n_ops <= 2) break;

        std::vector<int> excess_steps;
        int t_peak_first = -1;
        int t_peak_last = -1;
        for (int t = 0; t < n_ops; ++t) {
            if (cur_dl.live_at[static_cast<std::size_t>(t)] > R) excess_steps.push_back(t);
            if (cur_dl.live_at[static_cast<std::size_t>(t)] == cur_peak) {
                if (t_peak_first < 0) t_peak_first = t;
                t_peak_last = t;
            }
        }
        if (excess_steps.empty() || t_peak_first < 0) break;
        const int t_mid = (t_peak_first + t_peak_last) / 2;

        std::vector<std::vector<int>> cons_steps(static_cast<std::size_t>(N));
        for (int u = S; u < N; ++u) {
            const int step = u - S;
            const int pa = work.nodes[static_cast<std::size_t>(u)].pred_a;
            const int pb = work.nodes[static_cast<std::size_t>(u)].pred_b;
            if (pa >= 0) cons_steps[static_cast<std::size_t>(pa)].push_back(step);
            if (pb >= 0 && pb != pa) cons_steps[static_cast<std::size_t>(pb)].push_back(step);
        }

        std::vector<packer_detail::RematAction> cands;
        for (int u = 0; u < N; ++u) {
            if (cur_dl.birth[static_cast<std::size_t>(u)] >= t_peak_last ||
                cur_dl.death[static_cast<std::size_t>(u)] <= t_peak_first) {
                continue;
            }
            int cov = 0;
            for (int ts : excess_steps) {
                if (cur_dl.birth[static_cast<std::size_t>(u)] < ts && ts < cur_dl.death[static_cast<std::size_t>(u)]) {
                    ++cov;
                }
            }
            if (cov == 0) continue;

            // Find first late consumer after the peak hotspot
            int t_late = -1;
            int early_c = 0;
            for (int cs : cons_steps[static_cast<std::size_t>(u)]) {
                if (cs <= t_mid) ++early_c;
                else if (t_late < 0) t_late = cs;
            }
            if (t_late < 0 || early_c == 0) continue;

            // Build map of live values at t_late
            std::unordered_map<uint64_t, int> live_val;
            std::vector<int> live_nodes;
            for (int w = 0; w < S + t_late; ++w) {
                if (w == u) continue;
                if (cur_dl.birth[static_cast<std::size_t>(w)] < t_late &&
                    cur_dl.death[static_cast<std::size_t>(w)] >= t_late) {
                    live_val[work.nodes[static_cast<std::size_t>(w)].val] = w;
                    live_nodes.push_back(w);
                }
            }
            if (live_nodes.empty()) continue;

            const uint64_t val_u = work.nodes[static_cast<std::size_t>(u)].val;
            bool found_for_u = false;

            // 0. Unit remat (val == 1 -> r / r)
            if (val_u == 1ULL) {
                const int lw = live_nodes[0];
                cands.push_back(packer_detail::RematAction{
                    u, t_late, 1, cov, OP_ADD, -1, -1, 0ULL, OP_DIV, lw, lw, 1ULL});
                found_for_u = true;
            }

            // 1. Original 1-op recipe if both parent values are live at t_late
            if (!found_for_u && !work.nodes[static_cast<std::size_t>(u)].is_start) {
                const int pa = work.nodes[static_cast<std::size_t>(u)].pred_a;
                const int pb = work.nodes[static_cast<std::size_t>(u)].pred_b;
                auto ita = live_val.find(work.nodes[static_cast<std::size_t>(pa)].val);
                auto itb = live_val.find(work.nodes[static_cast<std::size_t>(pb)].val);
                if (ita != live_val.end() && itb != live_val.end()) {
                    cands.push_back(packer_detail::RematAction{
                        u, t_late, 1, cov, OP_ADD, -1, -1, 0ULL,
                        work.nodes[static_cast<std::size_t>(u)].op, ita->second, itb->second, val_u});
                    found_for_u = true;
                }
            }

            // 2. Any live pair (wx, wy) producing val_u in 1 op
            if (!found_for_u) {
                const std::size_t ML = std::min<std::size_t>(live_nodes.size(), 48U);
                for (std::size_t i = 0; i < ML && !found_for_u; ++i) {
                    const int wx = live_nodes[i];
                    const uint64_t vx = work.nodes[static_cast<std::size_t>(wx)].val;
                    for (std::size_t j = i; j < ML; ++j) {
                        const int wy = live_nodes[j];
                        const uint64_t vy = work.nodes[static_cast<std::size_t>(wy)].val;
                        uint64_t out = 0ULL;
                        if (eval_op(OP_ADD, vx, vy, L, out) && out == val_u) {
                            cands.push_back(packer_detail::RematAction{u, t_late, 1, cov, OP_ADD, -1, -1, 0ULL, OP_ADD, wx, wy, val_u});
                            found_for_u = true; break;
                        }
                        if (eval_op(OP_MUL, vx, vy, L, out) && out == val_u) {
                            cands.push_back(packer_detail::RematAction{u, t_late, 1, cov, OP_ADD, -1, -1, 0ULL, OP_MUL, wx, wy, val_u});
                            found_for_u = true; break;
                        }
                        if (vx > vy && vx - vy == val_u) {
                            cands.push_back(packer_detail::RematAction{u, t_late, 1, cov, OP_ADD, -1, -1, 0ULL, OP_SUB, wx, wy, val_u});
                            found_for_u = true; break;
                        }
                        if (vy > vx && vy - vx == val_u) {
                            cands.push_back(packer_detail::RematAction{u, t_late, 1, cov, OP_ADD, -1, -1, 0ULL, OP_SUB, wy, wx, val_u});
                            found_for_u = true; break;
                        }
                        if (eval_op(OP_DIV, vx, vy, L, out) && out == val_u) {
                            cands.push_back(packer_detail::RematAction{u, t_late, 1, cov, OP_ADD, -1, -1, 0ULL, OP_DIV, wx, wy, val_u});
                            found_for_u = true; break;
                        }
                        if (eval_op(OP_DIV, vy, vx, L, out) && out == val_u) {
                            cands.push_back(packer_detail::RematAction{u, t_late, 1, cov, OP_ADD, -1, -1, 0ULL, OP_DIV, wy, wx, val_u});
                            found_for_u = true; break;
                        }
                    }
                }
            }

            // 3. Depth-2 cone remat (one parent live + other parent's operands live at t_late)
            if (!found_for_u && !work.nodes[static_cast<std::size_t>(u)].is_start && (added + 2) <= max_remat_ops) {
                const int pa = work.nodes[static_cast<std::size_t>(u)].pred_a;
                const int pb = work.nodes[static_cast<std::size_t>(u)].pred_b;
                auto ita = live_val.find(work.nodes[static_cast<std::size_t>(pa)].val);
                auto itb = live_val.find(work.nodes[static_cast<std::size_t>(pb)].val);
                if (ita != live_val.end() && !work.nodes[static_cast<std::size_t>(pb)].is_start) {
                    const int pba = work.nodes[static_cast<std::size_t>(pb)].pred_a;
                    const int pbb = work.nodes[static_cast<std::size_t>(pb)].pred_b;
                    auto itba = live_val.find(work.nodes[static_cast<std::size_t>(pba)].val);
                    auto itbb = live_val.find(work.nodes[static_cast<std::size_t>(pbb)].val);
                    if (itba != live_val.end() && itbb != live_val.end()) {
                        cands.push_back(packer_detail::RematAction{
                            u, t_late, 2, cov,
                            work.nodes[static_cast<std::size_t>(pb)].op, itba->second, itbb->second,
                            work.nodes[static_cast<std::size_t>(pb)].val,
                            work.nodes[static_cast<std::size_t>(u)].op, ita->second, -2, val_u});
                    }
                } else if (itb != live_val.end() && !work.nodes[static_cast<std::size_t>(pa)].is_start) {
                    const int paa = work.nodes[static_cast<std::size_t>(pa)].pred_a;
                    const int pab = work.nodes[static_cast<std::size_t>(pa)].pred_b;
                    auto itaa = live_val.find(work.nodes[static_cast<std::size_t>(paa)].val);
                    auto itab = live_val.find(work.nodes[static_cast<std::size_t>(pab)].val);
                    if (itaa != live_val.end() && itab != live_val.end()) {
                        cands.push_back(packer_detail::RematAction{
                            u, t_late, 2, cov,
                            work.nodes[static_cast<std::size_t>(pa)].op, itaa->second, itab->second,
                            work.nodes[static_cast<std::size_t>(pa)].val,
                            work.nodes[static_cast<std::size_t>(u)].op, -2, itb->second, val_u});
                    }
                }
            }
        }

        if (cands.empty()) break;
        std::sort(cands.begin(), cands.end(), [](const packer_detail::RematAction& a, const packer_detail::RematAction& b) {
            if (a.cost_ops != b.cost_ops) return a.cost_ops < b.cost_ops;
            return a.span_cov > b.span_cov;
        });

        int best_pk = cur_peak;
        int64_t best_phi = cur_phi;
        SsaDag best_dag{};
        bool accepted = false;

        const std::size_t max_eval = std::min<std::size_t>(cands.size(), fast_mode ? 6U : 12U);
        for (std::size_t ci = 0; ci < max_eval && elapsed_ms() < time_budget_ms; ++ci) {
            SsaDag cand{};
            if (!packer_detail::apply_remat_action(puzzle, work, cands[ci], cand)) continue;

            // Immediate direct allocation check
            std::vector<santa2026::Instruction> p;
            santa2026::VerifyResult v{};
            if (try_allocate_dag_direct(puzzle, cand, p, v)) {
                return finalize_ok(std::move(p), std::move(v), "stage3_smooth_phi");
            }

            // Re-schedule with fast min-peak scheduler
            int cpk = 0;
            auto ord = min_peak_topo_schedule(cand, R, ++lseed, 3, cpk);
            if (!ord.empty()) {
                SsaDag reord{};
                if (reorder_dag_by_topo(cand, ord, reord)) {
                    if (cpk <= R && try_allocate_dag_direct(puzzle, reord, p, v)) {
                        return finalize_ok(std::move(p), std::move(v), "stage3_smooth_phi");
                    }
                    cand = std::move(reord);
                }
            }

            DagLiveness cdl = compute_dag_liveness(cand, R);
            const bool strictly_better = (cdl.peak < best_pk) || (cdl.peak == best_pk && cdl.phi < best_phi);
            if (strictly_better) {
                best_pk = cdl.peak;
                best_phi = cdl.phi;
                best_dag = std::move(cand);
                accepted = true;
            }
        }

        if (!accepted) {
            ++lateral_streak;
            if (lateral_streak >= 3) break;
            continue;
        }
        lateral_streak = (best_pk < cur_peak) ? 0 : (lateral_streak + 1);
        work = std::move(best_dag);
        cur_dl = compute_dag_liveness(work, R);
        cur_peak = cur_dl.peak;
        cur_phi = cur_dl.phi;

        if (cur_peak <= R + 3 && elapsed_ms() < time_budget_ms) {
            reg_sched::FixedDag wfd = dag_to_fixed_dag(puzzle, work);
            reg_sched::ScheduleOptions wopts = opts;
            wopts.mode = reg_sched::Mode::Fast;
            wopts.allow_cross_recipes = false;
            wopts.max_recomputations = std::min(6, std::max(0, max_remat_ops - (work.num_ops() - base_ops)));
            wopts.time_budget_ms = 45.0;
            wopts.seed = ++lseed;
            auto wsr = reg_sched::schedule_fixed_dag(spec, wfd, wopts);
            if (try_accept_sr(wsr, "stage3_smooth_phi_snap")) return true;
        }
    }

    return false;
}

}  // namespace joint_basis_d3
