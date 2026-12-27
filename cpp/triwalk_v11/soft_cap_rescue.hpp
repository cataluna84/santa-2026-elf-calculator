#pragma once

// Triwalk v9 — Move 19: Soft-Reg-Cap (peak <= 52) Relaxation +
// Min-Live Priority/Beam Topological Re-Scheduler & Cheap-Node (cost <= 2) Rematerializer.
//
// Rescues high-gain (-1..-3 op) DAG rewrites rejected solely because their default schedule
// transiently hits peak_live in 49..52 on pk46-48 puzzles.
// Gated so it ONLY triggers when delta_ops <= -1 and 49 <= peak_live <= 52 (near-zero overhead
// on rejected/neutral moves). Every rescued program is strictly verified via reg_sched::verify_program!
//
// 100% clean-room C++20, zero external dependencies.

#include "value_set.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cstdint>
#include <limits>
#include <unordered_map>
#include <utility>
#include <vector>

namespace triwalk {

struct Move19RescueResult {
    reg_sched::ScheduleResult sched;
    int rescued_by = 0;  // 0 = not rescued, 1 = Min-Live Re-Scheduler, 2 = Cheap-Node Rematerializer
    int best_peak_seen = 999;
};

namespace move19_detail {

struct DagMeta {
    int N = 0;
    int num_non_start = 0;
    std::vector<std::vector<int>> children;
    std::vector<int> base_in_deg;
    std::vector<int> base_rem_uses;
    std::vector<int> su_weight;
    std::vector<int> depth;
    std::vector<int> height;
    int start_live_init = 0;

    void build(const reg_sched::FixedDag& dag) {
        N = dag.num_nodes;
        num_non_start = 0;
        children.assign(static_cast<std::size_t>(N), {});
        base_in_deg.assign(static_cast<std::size_t>(N), 0);
        base_rem_uses.assign(static_cast<std::size_t>(N), 0);
        su_weight.assign(static_cast<std::size_t>(N), 1);
        depth.assign(static_cast<std::size_t>(N), 0);
        height.assign(static_cast<std::size_t>(N), 0);

        for (int u = 0; u < N; ++u) {
            if (dag.is_start[static_cast<std::size_t>(u)]) continue;
            ++num_non_start;
            if (dag.any_defined_unit[static_cast<std::size_t>(u)]) continue;
            const int a = dag.pred_a[static_cast<std::size_t>(u)];
            const int b = dag.pred_b[static_cast<std::size_t>(u)];
            if (a >= 0) {
                children[static_cast<std::size_t>(a)].push_back(u);
                ++base_rem_uses[static_cast<std::size_t>(a)];
                if (!dag.is_start[static_cast<std::size_t>(a)]) {
                    ++base_in_deg[static_cast<std::size_t>(u)];
                }
            }
            if (b >= 0 && b != a) {
                children[static_cast<std::size_t>(b)].push_back(u);
                ++base_rem_uses[static_cast<std::size_t>(b)];
                if (!dag.is_start[static_cast<std::size_t>(b)]) {
                    ++base_in_deg[static_cast<std::size_t>(u)];
                }
            }
        }

        start_live_init = 0;
        for (int u = 0; u < N; ++u) {
            if (dag.is_start[static_cast<std::size_t>(u)] &&
                base_rem_uses[static_cast<std::size_t>(u)] > 0) {
                ++start_live_init;
            }
        }

        // Topological pass for depth & Sethi-Ullman subtree weights
        std::vector<int> rem = base_in_deg;
        std::vector<int> topo;
        topo.reserve(static_cast<std::size_t>(num_non_start));
        for (int u = 0; u < N; ++u) {
            if (!dag.is_start[static_cast<std::size_t>(u)] && rem[static_cast<std::size_t>(u)] == 0) {
                topo.push_back(u);
            }
        }
        for (std::size_t idx = 0; idx < topo.size(); ++idx) {
            const int u = topo[idx];
            const int a = dag.pred_a[static_cast<std::size_t>(u)];
            const int b = dag.pred_b[static_cast<std::size_t>(u)];
            int da = (a >= 0) ? depth[static_cast<std::size_t>(a)] : 0;
            int db = (b >= 0) ? depth[static_cast<std::size_t>(b)] : 0;
            depth[static_cast<std::size_t>(u)] = 1 + std::max(da, db);

            if (dag.any_defined_unit[static_cast<std::size_t>(u)]) {
                su_weight[static_cast<std::size_t>(u)] = 1;
            } else {
                const int sa = (a >= 0) ? su_weight[static_cast<std::size_t>(a)] : 1;
                const int sb = (b >= 0 && b != a) ? su_weight[static_cast<std::size_t>(b)] : 0;
                if (b >= 0 && b != a) {
                    su_weight[static_cast<std::size_t>(u)] = (sa == sb) ? (sa + 1) : std::max(sa, sb);
                } else {
                    su_weight[static_cast<std::size_t>(u)] = sa;
                }
            }
            for (int c : children[static_cast<std::size_t>(u)]) {
                if (--rem[static_cast<std::size_t>(c)] == 0) {
                    topo.push_back(c);
                }
            }
        }
        for (int i = static_cast<int>(topo.size()) - 1; i >= 0; --i) {
            const int u = topo[static_cast<std::size_t>(i)];
            int h = 0;
            for (int c : children[static_cast<std::size_t>(u)]) {
                h = std::max(h, 1 + height[static_cast<std::size_t>(c)]);
            }
            height[static_cast<std::size_t>(u)] = h;
        }
    }
};

// Build a FixedDag directly from a valid (possibly 49..52+ register) instruction program.
inline bool build_fixed_dag_from_program(
    const PuzzleContext& ctx,
    const std::vector<reg_sched::Instruction>& prog,
    reg_sched::FixedDag& dag,
    std::vector<int>& init_order) {
    dag = reg_sched::FixedDag{};
    init_order.clear();
    if (prog.empty()) return false;

    int max_reg = std::max(ctx.num_registers, static_cast<int>(ctx.spec.starting_values.size()));
    for (const auto& ins : prog) {
        max_reg = std::max(max_reg, static_cast<int>(ins.i) + 1);
        max_reg = std::max(max_reg, static_cast<int>(ins.j) + 1);
        max_reg = std::max(max_reg, static_cast<int>(ins.d) + 1);
    }
    if (max_reg > 128) return false;

    std::vector<uint64_t> regs(static_cast<std::size_t>(max_reg), 0ULL);
    std::vector<int> reg_node(static_cast<std::size_t>(max_reg), -1);
    std::unordered_map<uint64_t, int> start_val_node;

    const std::size_t n_starts = ctx.spec.starting_values.size();
    dag.start_node_ids.assign(n_starts, -1);
    for (std::size_t s = 0; s < n_starts; ++s) {
        const uint64_t sv = ctx.spec.starting_values[s];
        regs[s] = sv;
        auto it = start_val_node.find(sv);
        if (it != start_val_node.end()) {
            dag.start_node_ids[s] = it->second;
            reg_node[s] = it->second;
            continue;
        }
        const int id = dag.num_nodes++;
        dag.values.push_back(sv);
        dag.is_start.push_back(true);
        dag.is_target.push_back(ctx.is_target(sv));
        dag.pred_a.push_back(-1);
        dag.pred_b.push_back(-1);
        dag.op.push_back(reg_sched::Op::Add);
        dag.any_defined_unit.push_back(false);
        dag.start_node_ids[s] = id;
        reg_node[s] = id;
        start_val_node[sv] = id;
    }

    std::unordered_map<uint64_t, bool> target_marked;
    for (uint64_t sv : ctx.spec.starting_values) {
        if (ctx.is_target(sv)) target_marked[sv] = true;
    }

    init_order.reserve(prog.size());
    for (const auto& ins : prog) {
        const int ni = reg_node[static_cast<std::size_t>(ins.i)];
        const int nj = reg_node[static_cast<std::size_t>(ins.j)];
        if (ni < 0 || nj < 0) return false;
        const uint64_t va = regs[static_cast<std::size_t>(ins.i)];
        const uint64_t vb = regs[static_cast<std::size_t>(ins.j)];
        uint64_t ov = 0ULL;
        if (!reg_sched::eval_op(ins.op, va, vb, ctx.value_limit, ov)) return false;

        const bool is_unit_zero_dep = (ins.op == reg_sched::Op::Div && ins.i == ins.j && ov == 1ULL);
        const int id = dag.num_nodes++;
        dag.values.push_back(ov);
        dag.is_start.push_back(false);
        bool mark_t = false;
        if (ctx.is_target(ov) && !target_marked[ov]) {
            mark_t = true;
            target_marked[ov] = true;
        }
        dag.is_target.push_back(mark_t);
        dag.pred_a.push_back(is_unit_zero_dep ? -1 : ni);
        dag.pred_b.push_back(is_unit_zero_dep ? -1 : nj);
        dag.op.push_back(ins.op);
        dag.any_defined_unit.push_back(is_unit_zero_dep);

        regs[static_cast<std::size_t>(ins.d)] = ov;
        reg_node[static_cast<std::size_t>(ins.d)] = id;
        init_order.push_back(id);
    }

    return target_marked.size() == ctx.unique_targets.size();
}

// Build a FixedDag from a value set V via forward closure (used if base_prog is empty or has recomps).
inline bool build_fixed_dag_from_values(
    const PuzzleContext& ctx,
    const std::vector<uint64_t>& V,
    ClosureScratch& sc,
    reg_sched::FixedDag& dag,
    std::vector<int>& init_order) {
    ClosureDag cd;
    if (!run_forward_closure(ctx, V, ctx.unique_targets, cd, sc, false)) return false;

    dag = reg_sched::FixedDag{};
    init_order.clear();

    const int n_cd = static_cast<int>(cd.vals.size());
    std::vector<int> cd_to_fd(static_cast<std::size_t>(n_cd), -1);
    std::unordered_map<uint64_t, int> val_to_fd;

    const std::size_t n_starts = ctx.spec.starting_values.size();
    dag.start_node_ids.assign(n_starts, -1);
    for (std::size_t s = 0; s < n_starts; ++s) {
        const uint64_t sv = ctx.spec.starting_values[s];
        auto it = val_to_fd.find(sv);
        if (it != val_to_fd.end()) {
            dag.start_node_ids[s] = it->second;
            continue;
        }
        const int id = dag.num_nodes++;
        dag.values.push_back(sv);
        dag.is_start.push_back(true);
        dag.is_target.push_back(ctx.is_target(sv));
        dag.pred_a.push_back(-1);
        dag.pred_b.push_back(-1);
        dag.op.push_back(reg_sched::Op::Add);
        dag.any_defined_unit.push_back(false);
        dag.start_node_ids[s] = id;
        val_to_fd[sv] = id;
    }

    for (int i = 0; i < n_cd; ++i) {
        if (cd.is_start[static_cast<std::size_t>(i)]) {
            auto it = val_to_fd.find(cd.vals[static_cast<std::size_t>(i)]);
            if (it != val_to_fd.end()) cd_to_fd[static_cast<std::size_t>(i)] = it->second;
        }
    }

    init_order.reserve(cd.topo_order.size());
    for (int u : cd.topo_order) {
        if (cd.is_start[static_cast<std::size_t>(u)]) continue;
        const uint64_t uv = cd.vals[static_cast<std::size_t>(u)];
        const int pa = cd.pred_a[static_cast<std::size_t>(u)];
        const int pb = cd.pred_b[static_cast<std::size_t>(u)];
        const bool is_unit = (cd.is_unit_op[static_cast<std::size_t>(u)] != 0) ||
                             (uv == 1ULL && ctx.has_starts && pa == pb && cd.op[static_cast<std::size_t>(u)] == reg_sched::Op::Div);
        const int fa = (pa >= 0) ? cd_to_fd[static_cast<std::size_t>(pa)] : -1;
        const int fb = (pb >= 0) ? cd_to_fd[static_cast<std::size_t>(pb)] : -1;
        if (!is_unit && (fa < 0 || fb < 0)) return false;

        const int id = dag.num_nodes++;
        dag.values.push_back(uv);
        dag.is_start.push_back(false);
        dag.is_target.push_back(cd.is_target[static_cast<std::size_t>(u)] != 0);
        dag.pred_a.push_back(is_unit ? -1 : fa);
        dag.pred_b.push_back(is_unit ? -1 : fb);
        dag.op.push_back(cd.op[static_cast<std::size_t>(u)]);
        dag.any_defined_unit.push_back(is_unit);
        cd_to_fd[static_cast<std::size_t>(u)] = id;
        init_order.push_back(id);
    }
    return true;
}

// Exact peak live register simulation for a topological order on FixedDag.
// Returns 999 if `order` violates any dependency or is incomplete.
inline int simulate_topo_peak(
    const reg_sched::FixedDag& dag,
    const DagMeta& meta,
    const std::vector<int>& order,
    std::vector<int>* out_step_live = nullptr) noexcept {
    if (static_cast<int>(order.size()) != meta.num_non_start) return 999;

    std::vector<uint8_t> done(static_cast<std::size_t>(meta.N), 0);
    for (int u = 0; u < meta.N; ++u) {
        if (dag.is_start[static_cast<std::size_t>(u)]) done[static_cast<std::size_t>(u)] = 1;
    }
    std::vector<int> rem = meta.base_rem_uses;
    int live = meta.start_live_init;
    int peak = live;
    if (out_step_live != nullptr) out_step_live->assign(order.size(), 0);

    for (std::size_t t = 0; t < order.size(); ++t) {
        const int u = order[t];
        if (u < 0 || u >= meta.N || done[static_cast<std::size_t>(u)]) return 999;
        int kills = 0;
        if (!dag.any_defined_unit[static_cast<std::size_t>(u)]) {
            const int a = dag.pred_a[static_cast<std::size_t>(u)];
            const int b = dag.pred_b[static_cast<std::size_t>(u)];
            if (a < 0 || b < 0 || !done[static_cast<std::size_t>(a)] || !done[static_cast<std::size_t>(b)]) {
                return 999;
            }
            if (rem[static_cast<std::size_t>(a)] == 1) ++kills;
            if (b != a && rem[static_cast<std::size_t>(b)] == 1) ++kills;
            --rem[static_cast<std::size_t>(a)];
            if (b != a) --rem[static_cast<std::size_t>(b)];
        }
        const int step_peak = (kills >= 1) ? live : (live + 1);
        if (step_peak > peak) peak = step_peak;
        if (out_step_live != nullptr) (*out_step_live)[t] = step_peak;

        const int born = (rem[static_cast<std::size_t>(u)] > 0) ? 1 : 0;
        live = live - kills + born;
        if (live > peak) peak = live;
        done[static_cast<std::size_t>(u)] = 1;
    }
    return peak;
}

// Allocate physical registers 0..(target_regs-1) along a verified topological order and
// strictly validate with reg_sched::verify_program!
inline reg_sched::ScheduleResult allocate_and_verify_order(
    const PuzzleContext& ctx,
    const reg_sched::FixedDag& dag,
    const DagMeta& meta,
    const std::vector<int>& order) {
    reg_sched::ScheduleResult sr;
    const int max_regs = ctx.num_registers;
    if (max_regs > 64 || static_cast<int>(order.size()) != meta.num_non_start) return sr;

    const uint64_t all_mask = (max_regs == 64) ? ~0ULL : ((1ULL << static_cast<unsigned>(max_regs)) - 1ULL);
    std::vector<int> reg_of(static_cast<std::size_t>(meta.N), -1);
    std::vector<int> rem = meta.base_rem_uses;
    uint64_t live_mask = 0ULL;

    for (std::size_t s = 0; s < dag.start_node_ids.size(); ++s) {
        const int sid = dag.start_node_ids[s];
        if (sid >= 0 && reg_of[static_cast<std::size_t>(sid)] < 0 &&
            rem[static_cast<std::size_t>(sid)] > 0) {
            reg_of[static_cast<std::size_t>(sid)] = static_cast<int>(s);
            live_mask |= (1ULL << static_cast<unsigned>(s));
        }
    }

    int peak = std::popcount(live_mask);
    std::vector<reg_sched::Instruction> prog;
    prog.reserve(order.size());

    for (int u : order) {
        if (dag.any_defined_unit[static_cast<std::size_t>(u)]) {
            const uint64_t avail = all_mask & ~live_mask;
            if (avail == 0ULL) return sr;
            const int dst = std::countr_zero(avail);
            const int r0 = (live_mask != 0ULL) ? std::countr_zero(live_mask) : 0;
            prog.push_back(reg_sched::Instruction{
                reg_sched::Op::Div,
                static_cast<uint8_t>(r0),
                static_cast<uint8_t>(r0),
                static_cast<uint8_t>(dst)});
            const int write_w = std::popcount(live_mask | (1ULL << static_cast<unsigned>(dst)));
            if (write_w > peak) peak = write_w;
            if (rem[static_cast<std::size_t>(u)] > 0) {
                reg_of[static_cast<std::size_t>(u)] = dst;
                live_mask |= (1ULL << static_cast<unsigned>(dst));
            }
            continue;
        }

        const int a = dag.pred_a[static_cast<std::size_t>(u)];
        const int b = dag.pred_b[static_cast<std::size_t>(u)];
        const int ra = (a >= 0) ? reg_of[static_cast<std::size_t>(a)] : -1;
        const int rb = (b >= 0) ? reg_of[static_cast<std::size_t>(b)] : -1;
        if (ra < 0 || rb < 0) return sr;

        const bool a_dies = (rem[static_cast<std::size_t>(a)] == 1);
        const bool b_dies = (b != a) && (rem[static_cast<std::size_t>(b)] == 1);
        --rem[static_cast<std::size_t>(a)];
        if (b != a) --rem[static_cast<std::size_t>(b)];

        int dst = -1;
        if (a_dies) {
            dst = ra;
            live_mask &= ~(1ULL << static_cast<unsigned>(ra));
            reg_of[static_cast<std::size_t>(a)] = -1;
        }
        if (b_dies) {
            if (dst < 0) dst = rb;
            live_mask &= ~(1ULL << static_cast<unsigned>(rb));
            reg_of[static_cast<std::size_t>(b)] = -1;
        }
        if (dst < 0) {
            const uint64_t avail = all_mask & ~live_mask;
            if (avail == 0ULL) return sr;
            dst = std::countr_zero(avail);
        }

        prog.push_back(reg_sched::Instruction{
            dag.op[static_cast<std::size_t>(u)],
            static_cast<uint8_t>(ra),
            static_cast<uint8_t>(rb),
            static_cast<uint8_t>(dst)});

        const int write_w = std::popcount(live_mask | (1ULL << static_cast<unsigned>(dst)));
        if (write_w > peak) peak = write_w;
        if (rem[static_cast<std::size_t>(u)] > 0) {
            reg_of[static_cast<std::size_t>(u)] = dst;
            live_mask |= (1ULL << static_cast<unsigned>(dst));
        }
        const int cl = std::popcount(live_mask);
        if (cl > peak) peak = cl;
    }

    reg_sched::VerifyResult vr = reg_sched::verify_program(ctx.spec, prog);
    if (vr.ok && vr.max_reg_used < max_regs) {
        sr.feasible = true;
        sr.valid_program = true;
        sr.verified = true;
        sr.peak_registers = std::min(max_regs, std::max(peak, vr.max_reg_used + 1));
        sr.num_instructions = static_cast<int>(prog.size());
        sr.program = std::move(prog);
        sr.topo_order = order;
    }
    return sr;
}

// Run one priority topological schedule under heuristic mode `hmode` (0..4) with optional RNG jitter.
inline int run_priority_topo(
    const reg_sched::FixedDag& dag,
    const DagMeta& meta,
    int hmode,
    FastRng* rng,
    std::vector<int>& out_order) {
    out_order.clear();
    out_order.reserve(static_cast<std::size_t>(meta.num_non_start));

    std::vector<int> in_deg = meta.base_in_deg;
    std::vector<int> rem = meta.base_rem_uses;
    std::vector<int> ready;
    ready.reserve(static_cast<std::size_t>(meta.N));
    for (int u = 0; u < meta.N; ++u) {
        if (!dag.is_start[static_cast<std::size_t>(u)] && in_deg[static_cast<std::size_t>(u)] == 0) {
            ready.push_back(u);
        }
    }

    // For hmode == 3 (sink-clustered Sethi-Ullman), precompute ancestor bitset/tag per sink lazily
    std::vector<int> target_priority;
    if (hmode == 3) {
        target_priority.assign(static_cast<std::size_t>(meta.N), 100000);
        std::vector<int> sinks;
        for (int u = 0; u < meta.N; ++u) {
            if (!dag.is_start[static_cast<std::size_t>(u)] && meta.children[static_cast<std::size_t>(u)].empty()) {
                sinks.push_back(u);
            }
        }
        std::sort(sinks.begin(), sinks.end(), [&](int a, int b) {
            if (meta.su_weight[static_cast<std::size_t>(a)] != meta.su_weight[static_cast<std::size_t>(b)]) {
                return meta.su_weight[static_cast<std::size_t>(a)] < meta.su_weight[static_cast<std::size_t>(b)];
            }
            return meta.depth[static_cast<std::size_t>(a)] < meta.depth[static_cast<std::size_t>(b)];
        });
        std::vector<int> stack;
        for (int si = 0; si < static_cast<int>(sinks.size()); ++si) {
            stack.clear();
            stack.push_back(sinks[static_cast<std::size_t>(si)]);
            while (!stack.empty()) {
                const int cur = stack.back();
                stack.pop_back();
                if (target_priority[static_cast<std::size_t>(cur)] <= si) continue;
                target_priority[static_cast<std::size_t>(cur)] = si;
                const int a = dag.pred_a[static_cast<std::size_t>(cur)];
                const int b = dag.pred_b[static_cast<std::size_t>(cur)];
                if (a >= 0 && !dag.is_start[static_cast<std::size_t>(a)]) stack.push_back(a);
                if (b >= 0 && b != a && !dag.is_start[static_cast<std::size_t>(b)]) stack.push_back(b);
            }
        }
    }

    int live = meta.start_live_init;
    int peak = live;

    while (!ready.empty()) {
        std::size_t best_idx = 0;
        int64_t best_score = std::numeric_limits<int64_t>::min();

        for (std::size_t idx = 0; idx < ready.size(); ++idx) {
            const int u = ready[idx];
            int kills = 0;
            int parent_rem_sum = 0;
            int min_parent_rem = 1000;
            if (!dag.any_defined_unit[static_cast<std::size_t>(u)]) {
                const int a = dag.pred_a[static_cast<std::size_t>(u)];
                const int b = dag.pred_b[static_cast<std::size_t>(u)];
                const int ra = rem[static_cast<std::size_t>(a)];
                if (ra == 1) ++kills;
                parent_rem_sum += (ra - 1);
                min_parent_rem = std::min(min_parent_rem, ra);
                if (b != a) {
                    const int rb = rem[static_cast<std::size_t>(b)];
                    if (rb == 1) ++kills;
                    parent_rem_sum += (rb - 1);
                    min_parent_rem = std::min(min_parent_rem, rb);
                }
            } else {
                min_parent_rem = 0;
            }
            const int born = (rem[static_cast<std::size_t>(u)] > 0) ? 1 : 0;
            const int net_drop = kills - born;
            const int step_inc = (kills >= 1) ? 0 : 1;
            const int su = meta.su_weight[static_cast<std::size_t>(u)];
            const int h = meta.height[static_cast<std::size_t>(u)];
            const int d = meta.depth[static_cast<std::size_t>(u)];
            const int outd = static_cast<int>(meta.children[static_cast<std::size_t>(u)].size());

            int64_t sc = 0;
            if (hmode == 0) {
                // Min-Delta-Live: prefer strict net register drop, zero step_inc, earliest parent kill
                sc = static_cast<int64_t>(net_drop) * 100000LL
                     - static_cast<int64_t>(step_inc) * 60000LL
                     + static_cast<int64_t>(kills) * 20000LL
                     - static_cast<int64_t>(min_parent_rem) * 400LL
                     - static_cast<int64_t>(parent_rem_sum) * 80LL
                     + static_cast<int64_t>(su) * 25LL;
            } else if (hmode == 1) {
                // Sethi-Ullman Heavy-First with immediate free-kill priority
                sc = static_cast<int64_t>(kills >= 1 ? 1 : 0) * 120000LL
                     + static_cast<int64_t>(net_drop) * 40000LL
                     + static_cast<int64_t>(su) * 1500LL
                     - static_cast<int64_t>(born) * 8000LL
                     - static_cast<int64_t>(h) * 30LL;
            } else if (hmode == 2) {
                // Earliest-Last-Use-Kill / Parent-Drain
                sc = static_cast<int64_t>(kills) * 90000LL
                     - static_cast<int64_t>(born) * 50000LL
                     - static_cast<int64_t>(parent_rem_sum) * 1200LL
                     - static_cast<int64_t>(outd) * 300LL
                     + static_cast<int64_t>(d) * 40LL;
            } else if (hmode == 3) {
                // Sink-Clustered Sethi-Ullman
                const int tp = target_priority[static_cast<std::size_t>(u)];
                sc = static_cast<int64_t>(net_drop > 0 ? 1 : 0) * 150000LL
                     + static_cast<int64_t>(kills >= 1 ? 1 : 0) * 80000LL
                     - static_cast<int64_t>(tp) * 3000LL
                     + static_cast<int64_t>(su) * 200LL
                     - static_cast<int64_t>(born) * 4000LL;
            } else if (hmode == 4) {
                // Deep-First / Anti-Frontier
                sc = static_cast<int64_t>(net_drop) * 85000LL
                     + static_cast<int64_t>(kills) * 35000LL
                     + static_cast<int64_t>(d) * 900LL
                     - static_cast<int64_t>(outd) * 450LL
                     - static_cast<int64_t>(parent_rem_sum) * 150LL;
            } else {
                // Active-Cone Finish-First: strongly prefer consuming already-live non-start
                // parents over opening a fresh cone from starting values!
                int non_start_pars = 0;
                if (!dag.any_defined_unit[static_cast<std::size_t>(u)]) {
                    const int a = dag.pred_a[static_cast<std::size_t>(u)];
                    const int b = dag.pred_b[static_cast<std::size_t>(u)];
                    if (a >= 0 && !dag.is_start[static_cast<std::size_t>(a)]) ++non_start_pars;
                    if (b >= 0 && b != a && !dag.is_start[static_cast<std::size_t>(b)]) ++non_start_pars;
                }
                sc = static_cast<int64_t>(net_drop) * 110000LL
                     - static_cast<int64_t>(step_inc) * 70000LL
                     + static_cast<int64_t>(non_start_pars) * 28000LL
                     + static_cast<int64_t>(kills) * 18000LL
                     - static_cast<int64_t>(outd) * 600LL
                     + static_cast<int64_t>(d) * 350LL;
            }

            if (rng != nullptr) {
                sc += static_cast<int64_t>(rng->next_int(1400)) - 700LL;
            }

            if (sc > best_score) {
                best_score = sc;
                best_idx = idx;
            }
        }

        const int u = ready[best_idx];
        ready[best_idx] = ready.back();
        ready.pop_back();
        out_order.push_back(u);

        int kills = 0;
        if (!dag.any_defined_unit[static_cast<std::size_t>(u)]) {
            const int a = dag.pred_a[static_cast<std::size_t>(u)];
            const int b = dag.pred_b[static_cast<std::size_t>(u)];
            if (rem[static_cast<std::size_t>(a)] == 1) ++kills;
            if (b != a && rem[static_cast<std::size_t>(b)] == 1) ++kills;
            --rem[static_cast<std::size_t>(a)];
            if (b != a) --rem[static_cast<std::size_t>(b)];
        }
        const int step_peak = (kills >= 1) ? live : (live + 1);
        if (step_peak > peak) peak = step_peak;
        const int born = (rem[static_cast<std::size_t>(u)] > 0) ? 1 : 0;
        live = live - kills + born;
        if (live > peak) peak = live;

        for (int c : meta.children[static_cast<std::size_t>(u)]) {
            if (--in_deg[static_cast<std::size_t>(c)] == 0) {
                ready.push_back(c);
            }
        }
    }
    return (static_cast<int>(out_order.size()) == meta.num_non_start) ? peak : 999;
}

// Fast Beam Topological Re-Scheduler (width W, branch B): keeps lowest-(peak, cur_live) states.
inline int run_beam_topo(
    const reg_sched::FixedDag& dag,
    const DagMeta& meta,
    int target_regs,
    int beam_width,
    double cap_ms,
    std::vector<int>& out_order) {
    using Clock = std::chrono::steady_clock;
    const auto t0 = Clock::now();
    if (meta.num_non_start <= 0) return meta.start_live_init;

    struct BeamState {
        std::vector<int> order;
        std::vector<int> in_deg;
        std::vector<int> rem;
        std::vector<int> ready;
        int live = 0;
        int peak = 0;
        uint64_t hash = 0ULL;
        int tie_score = 0;
    };

    BeamState init;
    init.order.reserve(static_cast<std::size_t>(meta.num_non_start));
    init.in_deg = meta.base_in_deg;
    init.rem = meta.base_rem_uses;
    init.live = meta.start_live_init;
    init.peak = meta.start_live_init;
    for (int u = 0; u < meta.N; ++u) {
        if (!dag.is_start[static_cast<std::size_t>(u)] && init.in_deg[static_cast<std::size_t>(u)] == 0) {
            init.ready.push_back(u);
        }
    }

    std::vector<BeamState> beam;
    beam.push_back(std::move(init));
    std::vector<BeamState> next_beam;
    next_beam.reserve(static_cast<std::size_t>(beam_width) * 4);

    struct CandPick {
        std::size_t ridx = 0;
        int step_peak = 999;
        int next_live = 999;
        int parent_rem = 0;
        int su = 0;
    };
    std::vector<CandPick> picks;
    picks.reserve(64);

    for (int step = 0; step < meta.num_non_start; ++step) {
        if ((step & 15) == 15) {
            const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
            if (ms >= cap_ms) return 999;
        }
        next_beam.clear();

        for (const auto& st : beam) {
            if (st.ready.empty()) continue;
            picks.clear();
            for (std::size_t idx = 0; idx < st.ready.size(); ++idx) {
                const int u = st.ready[idx];
                int kills = 0;
                int prem = 0;
                if (!dag.any_defined_unit[static_cast<std::size_t>(u)]) {
                    const int a = dag.pred_a[static_cast<std::size_t>(u)];
                    const int b = dag.pred_b[static_cast<std::size_t>(u)];
                    if (st.rem[static_cast<std::size_t>(a)] == 1) ++kills;
                    prem += st.rem[static_cast<std::size_t>(a)] - 1;
                    if (b != a) {
                        if (st.rem[static_cast<std::size_t>(b)] == 1) ++kills;
                        prem += st.rem[static_cast<std::size_t>(b)] - 1;
                    }
                }
                const int sp = (kills >= 1) ? st.live : (st.live + 1);
                const int born = (st.rem[static_cast<std::size_t>(u)] > 0) ? 1 : 0;
                const int nl = st.live - kills + born;
                picks.push_back(CandPick{idx, sp, nl, prem, meta.su_weight[static_cast<std::size_t>(u)]});
            }

            std::sort(picks.begin(), picks.end(), [](const CandPick& a, const CandPick& b) {
                if (a.step_peak != b.step_peak) return a.step_peak < b.step_peak;
                if (a.next_live != b.next_live) return a.next_live < b.next_live;
                if (a.parent_rem != b.parent_rem) return a.parent_rem < b.parent_rem;
                return a.su > b.su;
            });

            // Always expand top-1; expand up to 3 when near peak or choices are close
            const int max_b = (st.live >= target_regs - 4) ? 3 : 2;
            const int n_exp = std::min<int>(max_b, static_cast<int>(picks.size()));
            for (int e = 0; e < n_exp; ++e) {
                const auto& pk = picks[static_cast<std::size_t>(e)];
                const int u = st.ready[pk.ridx];
                BeamState ns = st;
                ns.order.push_back(u);
                ns.ready[pk.ridx] = ns.ready.back();
                ns.ready.pop_back();
                if (!dag.any_defined_unit[static_cast<std::size_t>(u)]) {
                    const int a = dag.pred_a[static_cast<std::size_t>(u)];
                    const int b = dag.pred_b[static_cast<std::size_t>(u)];
                    --ns.rem[static_cast<std::size_t>(a)];
                    if (b != a) --ns.rem[static_cast<std::size_t>(b)];
                }
                ns.live = pk.next_live;
                ns.peak = std::max(st.peak, std::max(pk.step_peak, pk.next_live));
                ns.hash ^= splitmix64(static_cast<uint64_t>(u) * 0x9e3779b97f4a7c15ULL + 0x517cc1b727220a95ULL);
                ns.tie_score = pk.parent_rem;
                for (int c : meta.children[static_cast<std::size_t>(u)]) {
                    if (--ns.in_deg[static_cast<std::size_t>(c)] == 0) {
                        ns.ready.push_back(c);
                    }
                }
                next_beam.push_back(std::move(ns));
            }
        }

        if (next_beam.empty()) return 999;

        std::sort(next_beam.begin(), next_beam.end(), [](const BeamState& a, const BeamState& b) {
            if (a.peak != b.peak) return a.peak < b.peak;
            if (a.live != b.live) return a.live < b.live;
            if (a.tie_score != b.tie_score) return a.tie_score < b.tie_score;
            return a.hash < b.hash;
        });

        beam.clear();
        for (auto& ns : next_beam) {
            bool dup = false;
            for (const auto& kept : beam) {
                if (kept.hash == ns.hash && kept.live == ns.live) {
                    dup = true;
                    break;
                }
            }
            if (!dup) {
                beam.push_back(std::move(ns));
                if (static_cast<int>(beam.size()) >= beam_width) break;
            }
        }
    }

    if (beam.empty()) return 999;
    out_order = std::move(beam[0].order);
    return beam[0].peak;
}

// Local peak-window topological shift repair:
// Delays nodes born before peak_lo whose earliest use is after peak_hi, or promotes nodes
// that kill a peak-spanning value before peak_lo.
inline int polish_order_peak_window(
    const reg_sched::FixedDag& dag,
    const DagMeta& meta,
    int target_regs,
    std::vector<int>& order,
    int cur_peak) {
    const int M = static_cast<int>(order.size());
    if (M < 4 || cur_peak <= target_regs) return cur_peak;

    std::vector<int> step_live;
    std::vector<int> pos_of(static_cast<std::size_t>(meta.N), -1);

    for (int round = 0; round < 12 && cur_peak > target_regs; ++round) {
        const int pk = simulate_topo_peak(dag, meta, order, &step_live);
        if (pk < cur_peak) cur_peak = pk;
        if (cur_peak <= target_regs) break;

        int peak_lo = M;
        int peak_hi = -1;
        for (int t = 0; t < M; ++t) {
            if (step_live[static_cast<std::size_t>(t)] == cur_peak) {
                if (t < peak_lo) peak_lo = t;
                if (t > peak_hi) peak_hi = t;
            }
        }
        if (peak_lo > peak_hi) break;

        std::fill(pos_of.begin(), pos_of.end(), -1);
        for (int t = 0; t < M; ++t) pos_of[static_cast<std::size_t>(order[static_cast<std::size_t>(t)])] = t;

        bool improved = false;
        // Try delaying any node defined before peak_lo whose earliest consumer is strictly after peak_lo
        for (int t = peak_lo - 1; t >= 0 && !improved; --t) {
            const int u = order[static_cast<std::size_t>(t)];
            int min_child_pos = M;
            for (int c : meta.children[static_cast<std::size_t>(u)]) {
                const int cp = pos_of[static_cast<std::size_t>(c)];
                if (cp >= 0 && cp < min_child_pos) min_child_pos = cp;
            }
            if (min_child_pos <= peak_lo) continue;
            const int dst_pos = std::min(min_child_pos - 1, std::min(M - 1, peak_hi + 1));
            if (dst_pos <= t) continue;

            std::vector<int> trial = order;
            trial.erase(trial.begin() + t);
            trial.insert(trial.begin() + dst_pos, u);
            const int tpk = simulate_topo_peak(dag, meta, trial);
            if (tpk < cur_peak) {
                order = std::move(trial);
                cur_peak = tpk;
                improved = true;
            }
        }
        // Try promoting any node defined after peak_hi whose latest parent is before peak_lo
        for (int t = peak_hi + 1; t < M && !improved; ++t) {
            const int u = order[static_cast<std::size_t>(t)];
            const int a = dag.pred_a[static_cast<std::size_t>(u)];
            const int b = dag.pred_b[static_cast<std::size_t>(u)];
            int max_par_pos = -1;
            if (a >= 0 && !dag.is_start[static_cast<std::size_t>(a)]) {
                max_par_pos = std::max(max_par_pos, pos_of[static_cast<std::size_t>(a)]);
            }
            if (b >= 0 && !dag.is_start[static_cast<std::size_t>(b)]) {
                max_par_pos = std::max(max_par_pos, pos_of[static_cast<std::size_t>(b)]);
            }
            if (max_par_pos >= peak_lo) continue;
            const int dst_pos = std::max(0, max_par_pos + 1);
            if (dst_pos >= t) continue;

            std::vector<int> trial = order;
            trial.erase(trial.begin() + t);
            trial.insert(trial.begin() + dst_pos, u);
            const int tpk = simulate_topo_peak(dag, meta, trial);
            if (tpk < cur_peak) {
                order = std::move(trial);
                cur_peak = tpk;
                improved = true;
            }
        }
        if (!improved) break;
    }
    return cur_peak;
}

// Run Stage A (Multi-Heuristic Priority + Beam + Randomized Tie-Breaks + Peak-Window Polish)
// on a FixedDag. Updates best_order/best_peak; returns verified ScheduleResult if peak <= target_regs.
inline reg_sched::ScheduleResult run_stage_a_rescheduler(
    const PuzzleContext& ctx,
    const reg_sched::FixedDag& dag,
    const DagMeta& meta,
    const std::vector<int>& init_order,
    uint64_t seed,
    double cap_ms,
    std::vector<int>& best_order,
    int& best_peak) {
    using Clock = std::chrono::steady_clock;
    const auto t0 = Clock::now();
    const int target_regs = ctx.num_registers;

    best_order = init_order;
    best_peak = init_order.empty() ? 999 : simulate_topo_peak(dag, meta, init_order);

    auto try_finish = [&](const std::vector<int>& ord, int pk) -> reg_sched::ScheduleResult {
        if (pk < best_peak) {
            best_peak = pk;
            best_order = ord;
        }
        if (pk <= target_regs) {
            auto sr = allocate_and_verify_order(ctx, dag, meta, ord);
            if (sr.feasible && sr.verified) return sr;
        }
        return reg_sched::ScheduleResult{};
    };

    if (best_peak <= target_regs) {
        auto sr = allocate_and_verify_order(ctx, dag, meta, best_order);
        if (sr.feasible && sr.verified) return sr;
    }

    std::vector<int> ord;
    // 1. Six deterministic priority heuristics (fast, O(N * ready))
    for (int hm = 0; hm < 6; ++hm) {
        const int pk = run_priority_topo(dag, meta, hm, nullptr, ord);
        auto sr = try_finish(ord, pk);
        if (sr.feasible) return sr;
    }

    // 2. Peak-window local polish on best deterministic order
    if (!best_order.empty() && best_peak <= target_regs + 4) {
        std::vector<int> pol = best_order;
        const int ppk = polish_order_peak_window(dag, meta, target_regs, pol, best_peak);
        auto sr = try_finish(pol, ppk);
        if (sr.feasible) return sr;
    }

    // 3. Fast randomized tie-break trials across all 6 heuristics BEFORE beam (never starved!)
    FastRng rng(seed ^ 0x9e3779b97f4a7c15ULL);
    for (int tr = 0; tr < 18; ++tr) {
        if ((tr & 3) == 3) {
            const double used_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
            if (used_ms >= cap_ms * 0.65) break;
        }
        const int hm = tr % 6;
        const int pk = run_priority_topo(dag, meta, hm, &rng, ord);
        auto sr = try_finish(ord, pk);
        if (sr.feasible) return sr;
    }

    // 4. Compact Beam topological search (width 6) in remaining Stage A budget
    {
        const double used_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        if (used_ms < cap_ms * 0.90) {
            const double beam_cap = std::min(3.0, cap_ms - used_ms);
            const int bpk = run_beam_topo(dag, meta, target_regs, 6, beam_cap, ord);
            auto sr = try_finish(ord, bpk);
            if (sr.feasible) return sr;
        }
    }

    // 5. Final peak-window polish on best overall order
    if (!best_order.empty() && best_peak > target_regs && best_peak <= target_regs + 4) {
        std::vector<int> pol = best_order;
        const int ppk = polish_order_peak_window(dag, meta, target_regs, pol, best_peak);
        auto sr = try_finish(pol, ppk);
        if (sr.feasible) return sr;
    }

    return reg_sched::ScheduleResult{};
}

struct RematCand {
    int node = -1;
    int first_post_pos = -1;
    int cost = 1;  // 1 or 2 ops
    int span = 0;
    // Cost-1 recipe (if use_alt_recipe, uses alt_a, alt_b, alt_op; else original recipe or unit)
    bool use_alt_recipe = false;
    bool unit_zero_dep = false;
    int alt_a = -1;
    int alt_b = -1;
    reg_sched::Op alt_op = reg_sched::Op::Add;
    // Cost-2 helper node to also duplicate (if cost == 2)
    int helper_node = -1;
    bool helper_is_a = false;
};

// Apply a 1-op or 2-op rematerialization (or pair of 1-op rematerializations) to `dag`,
// test direct insertion and Stage A re-scheduling, and return a strictly verified ScheduleResult.
inline reg_sched::ScheduleResult try_apply_remat_subset(
    const PuzzleContext& ctx,
    const reg_sched::FixedDag& base_dag,
    const std::vector<int>& base_order,
    const std::vector<RematCand>& chosen,
    int max_allowed_ops,
    uint64_t seed) {
    reg_sched::FixedDag mdag = base_dag;
    const int M = static_cast<int>(base_order.size());

    // Track (insert_before_base_t, new_node_id) to build a valid direct topological order
    std::vector<std::pair<int, int>> inserts;
    inserts.reserve(chosen.size() * 2);

    for (const auto& rc : chosen) {
        const int u = rc.node;
        const int split_pos = rc.first_post_pos;
        int clone_a = base_dag.pred_a[static_cast<std::size_t>(u)];
        int clone_b = base_dag.pred_b[static_cast<std::size_t>(u)];
        reg_sched::Op clone_op = base_dag.op[static_cast<std::size_t>(u)];
        bool clone_unit = rc.unit_zero_dep;

        if (rc.cost == 1 && rc.use_alt_recipe) {
            clone_a = rc.alt_a;
            clone_b = rc.alt_b;
            clone_op = rc.alt_op;
            clone_unit = false;
        } else if (rc.cost == 2 && rc.helper_node >= 0) {
            const int h = rc.helper_node;
            const int h_clone = mdag.num_nodes++;
            mdag.values.push_back(base_dag.values[static_cast<std::size_t>(h)]);
            mdag.is_start.push_back(false);
            mdag.is_target.push_back(false);
            mdag.pred_a.push_back(base_dag.pred_a[static_cast<std::size_t>(h)]);
            mdag.pred_b.push_back(base_dag.pred_b[static_cast<std::size_t>(h)]);
            mdag.op.push_back(base_dag.op[static_cast<std::size_t>(h)]);
            mdag.any_defined_unit.push_back(base_dag.any_defined_unit[static_cast<std::size_t>(h)]);
            inserts.push_back({split_pos, h_clone});
            if (rc.helper_is_a) clone_a = h_clone;
            else clone_b = h_clone;
        }

        const int u_clone = mdag.num_nodes++;
        mdag.values.push_back(base_dag.values[static_cast<std::size_t>(u)]);
        mdag.is_start.push_back(false);
        mdag.is_target.push_back(false);  // original u already produces the target value
        mdag.pred_a.push_back(clone_unit ? -1 : clone_a);
        mdag.pred_b.push_back(clone_unit ? -1 : clone_b);
        mdag.op.push_back(clone_op);
        mdag.any_defined_unit.push_back(clone_unit);
        inserts.push_back({split_pos, u_clone});

        // Rewire all base consumers of u at or after split_pos to read u_clone
        for (int t = split_pos; t < M; ++t) {
            const int c = base_order[static_cast<std::size_t>(t)];
            if (mdag.any_defined_unit[static_cast<std::size_t>(c)]) continue;
            if (mdag.pred_a[static_cast<std::size_t>(c)] == u) {
                mdag.pred_a[static_cast<std::size_t>(c)] = u_clone;
            }
            if (mdag.pred_b[static_cast<std::size_t>(c)] == u) {
                mdag.pred_b[static_cast<std::size_t>(c)] = u_clone;
            }
        }
    }

    DagMeta mmeta;
    mmeta.build(mdag);
    if (mmeta.num_non_start > max_allowed_ops) return reg_sched::ScheduleResult{};

    // Build direct inserted order first
    std::vector<int> dir_order;
    dir_order.reserve(static_cast<std::size_t>(mmeta.num_non_start));
    for (int t = 0; t < M; ++t) {
        for (const auto& ins : inserts) {
            if (ins.first == t) dir_order.push_back(ins.second);
        }
        dir_order.push_back(base_order[static_cast<std::size_t>(t)]);
    }

    const int dpk = simulate_topo_peak(mdag, mmeta, dir_order);
    if (dpk <= ctx.num_registers) {
        auto sr = allocate_and_verify_order(ctx, mdag, mmeta, dir_order);
        if (sr.feasible && sr.verified && sr.num_instructions <= max_allowed_ops) {
            sr.num_recomputations = mmeta.num_non_start - M;
            return sr;
        }
    }

    // Re-schedule modified DAG with fast priority heuristics + local polish!
    std::vector<int> ord;
    int best_pk = dpk;
    std::vector<int> best_ord = (dpk < 999) ? dir_order : std::vector<int>{};
    for (int hm = 0; hm < 5; ++hm) {
        const int pk = run_priority_topo(mdag, mmeta, hm, nullptr, ord);
        if (pk < best_pk) {
            best_pk = pk;
            best_ord = ord;
        }
        if (pk <= ctx.num_registers) {
            auto sr = allocate_and_verify_order(ctx, mdag, mmeta, ord);
            if (sr.feasible && sr.verified && sr.num_instructions <= max_allowed_ops) {
                sr.num_recomputations = mmeta.num_non_start - M;
                return sr;
            }
        }
    }
    if (!best_ord.empty() && best_pk <= ctx.num_registers + 2) {
        const int ppk = polish_order_peak_window(mdag, mmeta, ctx.num_registers, best_ord, best_pk);
        if (ppk <= ctx.num_registers) {
            auto sr = allocate_and_verify_order(ctx, mdag, mmeta, best_ord);
            if (sr.feasible && sr.verified && sr.num_instructions <= max_allowed_ops) {
                sr.num_recomputations = mmeta.num_non_start - M;
                return sr;
            }
        }
    }
    FastRng rng(seed ^ 0x13579bdf2468ace0ULL);
    for (int tr = 0; tr < 6; ++tr) {
        const int pk = run_priority_topo(mdag, mmeta, tr % 5, &rng, ord);
        if (pk <= ctx.num_registers) {
            auto sr = allocate_and_verify_order(ctx, mdag, mmeta, ord);
            if (sr.feasible && sr.verified && sr.num_instructions <= max_allowed_ops) {
                sr.num_recomputations = mmeta.num_non_start - M;
                return sr;
            }
        }
    }
    return reg_sched::ScheduleResult{};
}

}  // namespace move19_detail

// ============================================================================
// Move 19 Public Entrypoint:
// Soft-Reg-Cap (49..52) Relaxation + Min-Live Re-Scheduler & Cheap-Node (<=2) Rematerializer
// ============================================================================

inline Move19RescueResult try_move19_soft_cap_rescue(
    const PuzzleContext& ctx,
    const std::vector<uint64_t>& V,
    const std::vector<reg_sched::Instruction>* base_prog,
    int ref_len,       // strictly beat this length (i.e. return only if num_instructions < ref_len)
    int soft_cap_hi,   // default 52
    uint64_t seed,
    ClosureScratch& sc,
    double time_cap_ms = 14.0) {
    Move19RescueResult out;
    const int raw_len = non_start_count(ctx, V);
    const int savings = ref_len - raw_len;
    if (savings < 1 || ctx.num_registers > 64) return out;

    using Clock = std::chrono::steady_clock;
    const auto t_start = Clock::now();
    auto rem_ms = [&]() noexcept -> double {
        return time_cap_ms - std::chrono::duration<double, std::milli>(Clock::now() - t_start).count();
    };

    // Build FixedDag (prefer exact base_prog if its length == raw_len, else closure DAG of V)
    reg_sched::FixedDag dag;
    std::vector<int> init_order;
    bool built = false;
    if (base_prog != nullptr && !base_prog->empty() &&
        static_cast<int>(base_prog->size()) <= raw_len) {
        built = move19_detail::build_fixed_dag_from_program(ctx, *base_prog, dag, init_order);
    }
    if (!built) {
        built = move19_detail::build_fixed_dag_from_values(ctx, V, sc, dag, init_order);
    }
    if (!built || dag.num_nodes <= 0) return out;

    move19_detail::DagMeta meta;
    meta.build(dag);
    if (meta.num_non_start >= ref_len) return out;

    // ------------------------------------------------------------------------
    // Stage A: Fast Min-Live Priority / Beam Topological Re-Scheduler (0 extra ops!)
    // ------------------------------------------------------------------------
    std::vector<int> best_order;
    int best_peak = 999;
    const double stage_a_cap = (savings >= 2) ? (time_cap_ms * 0.45) : (time_cap_ms * 0.65);
    {
        auto sr = move19_detail::run_stage_a_rescheduler(
            ctx, dag, meta, init_order, seed, std::min(9.0, stage_a_cap),
            best_order, best_peak);
        out.best_peak_seen = best_peak;
        if (sr.feasible && sr.verified && sr.num_instructions < ref_len) {
            out.sched = std::move(sr);
            out.rescued_by = 1;
            return out;
        }
    }

    // If base_prog was used and V also has a different forward-closure DAG (cross-recipes!), try it too!
    const double reserve_for_b = (savings >= 2) ? (time_cap_ms * 0.35) : 1.0;
    if (base_prog != nullptr && !base_prog->empty() && rem_ms() > reserve_for_b + 1.5) {
        reg_sched::FixedDag cdag;
        std::vector<int> cinit;
        if (move19_detail::build_fixed_dag_from_values(ctx, V, sc, cdag, cinit)) {
            move19_detail::DagMeta cmeta;
            cmeta.build(cdag);
            if (cmeta.num_non_start < ref_len) {
                std::vector<int> cord;
                int cpk = 999;
                auto sr = move19_detail::run_stage_a_rescheduler(
                    ctx, cdag, cmeta, cinit, seed ^ 0x5a5a5a5aULL,
                    std::min(4.5, (rem_ms() - reserve_for_b) * 0.8), cord, cpk);
                if (cpk < out.best_peak_seen) out.best_peak_seen = cpk;
                if (sr.feasible && sr.verified && sr.num_instructions < ref_len) {
                    out.sched = std::move(sr);
                    out.rescued_by = 1;
                    return out;
                }
                if (cpk < best_peak) {
                    dag = std::move(cdag);
                    meta = std::move(cmeta);
                    best_order = std::move(cord);
                    best_peak = cpk;
                }
            }
        }
    }

    // ------------------------------------------------------------------------
    // Stage B: Cheap-Node (cost <= 2) Rematerializer
    // Triggers ONLY if still peak in (target_regs+1)..min(soft_cap_hi, target_regs+3)
    // AND actual DAG savings >= 2 (so +1..+2 ops still delivers net <= -1 op!).
    // ------------------------------------------------------------------------
    const int cur_savings = ref_len - meta.num_non_start;
    const int remat_peak_hi = std::min(soft_cap_hi, ctx.num_registers + 3);
    if (cur_savings < 2 || best_peak <= ctx.num_registers || best_peak > remat_peak_hi ||
        best_order.empty() || rem_ms() <= 0.2) {
        return out;
    }

    const int M = static_cast<int>(best_order.size());
    std::vector<int> step_live;
    const int check_pk = move19_detail::simulate_topo_peak(dag, meta, best_order, &step_live);
    if (check_pk != best_peak) return out;

    // Peak window: every step where live > target_regs
    int peak_lo = M;
    int peak_hi = -1;
    for (int t = 0; t < M; ++t) {
        if (step_live[static_cast<std::size_t>(t)] > ctx.num_registers) {
            if (t < peak_lo) peak_lo = t;
            if (t > peak_hi) peak_hi = t;
        }
    }
    if (peak_lo > peak_hi) return out;

    // Compute def_pos, last_use, pre_uses, mid_uses, first_post_use for every node
    std::vector<int> def_pos(static_cast<std::size_t>(meta.N), -1);
    std::vector<int> last_use(static_cast<std::size_t>(meta.N), -1);
    std::vector<int> pre_uses(static_cast<std::size_t>(meta.N), 0);
    std::vector<int> mid_uses(static_cast<std::size_t>(meta.N), 0);
    std::vector<int> first_post_use(static_cast<std::size_t>(meta.N), -1);

    for (int t = 0; t < M; ++t) {
        const int u = best_order[static_cast<std::size_t>(t)];
        def_pos[static_cast<std::size_t>(u)] = t;
    }
    for (int t = 0; t < M; ++t) {
        const int u = best_order[static_cast<std::size_t>(t)];
        if (dag.any_defined_unit[static_cast<std::size_t>(u)]) continue;
        auto touch = [&](int p) {
            if (p < 0) return;
            if (t > last_use[static_cast<std::size_t>(p)]) last_use[static_cast<std::size_t>(p)] = t;
            if (t < peak_lo) ++pre_uses[static_cast<std::size_t>(p)];
            else if (t <= peak_hi) ++mid_uses[static_cast<std::size_t>(p)];
            else if (first_post_use[static_cast<std::size_t>(p)] < 0) {
                first_post_use[static_cast<std::size_t>(p)] = t;
            }
        };
        const int a = dag.pred_a[static_cast<std::size_t>(u)];
        const int b = dag.pred_b[static_cast<std::size_t>(u)];
        touch(a);
        if (b != a) touch(b);
    }

    auto is_live_at = [&](int p, int pos) noexcept -> bool {
        if (p < 0) return false;
        const int dp = def_pos[static_cast<std::size_t>(p)];
        const int lu = last_use[static_cast<std::size_t>(p)];
        return dp < pos && lu >= pos;
    };

    std::vector<move19_detail::RematCand> cands1;
    std::vector<move19_detail::RematCand> cands2;
    std::vector<int> live_at_pos;
    live_at_pos.reserve(64);

    for (int u = 0; u < meta.N; ++u) {
        if (dag.is_start[static_cast<std::size_t>(u)]) continue;
        const int dp = def_pos[static_cast<std::size_t>(u)];
        const int fpu = first_post_use[static_cast<std::size_t>(u)];
        if (dp < 0 || dp >= peak_lo) continue;
        if (mid_uses[static_cast<std::size_t>(u)] > 0) continue;
        if (fpu <= peak_hi) continue;
        if (pre_uses[static_cast<std::size_t>(u)] == 0) continue;

        const int span = fpu - dp;
        if (dag.any_defined_unit[static_cast<std::size_t>(u)]) {
            move19_detail::RematCand rc;
            rc.node = u;
            rc.first_post_pos = fpu;
            rc.cost = 1;
            rc.span = span;
            rc.unit_zero_dep = true;
            cands1.push_back(rc);
            continue;
        }

        const int a = dag.pred_a[static_cast<std::size_t>(u)];
        const int b = dag.pred_b[static_cast<std::size_t>(u)];
        const bool a_live = is_live_at(a, fpu);
        const bool b_live = is_live_at(b, fpu);
        if (a_live && b_live) {
            move19_detail::RematCand rc;
            rc.node = u;
            rc.first_post_pos = fpu;
            rc.cost = 1;
            rc.span = span;
            cands1.push_back(rc);
            continue;
        }

        // Check if value[u] has an alternate 1-op recipe from values ALREADY live at fpu!
        bool found_alt = false;
        const uint64_t uv = dag.values[static_cast<std::size_t>(u)];
        if (uv == 1ULL && ctx.has_starts) {
            move19_detail::RematCand rc;
            rc.node = u;
            rc.first_post_pos = fpu;
            rc.cost = 1;
            rc.span = span;
            rc.unit_zero_dep = true;
            cands1.push_back(rc);
            found_alt = true;
        } else {
            live_at_pos.clear();
            for (int p = 0; p < meta.N; ++p) {
                if (p != u && is_live_at(p, fpu)) live_at_pos.push_back(p);
            }
            for (std::size_t i = 0; i < live_at_pos.size() && !found_alt; ++i) {
                const int pa = live_at_pos[i];
                const uint64_t va = dag.values[static_cast<std::size_t>(pa)];
                for (std::size_t j = i; j < live_at_pos.size() && !found_alt; ++j) {
                    const int pb = live_at_pos[j];
                    const uint64_t vb = dag.values[static_cast<std::size_t>(pb)];
                    uint64_t ov = 0ULL;
                    if (reg_sched::eval_op(reg_sched::Op::Add, va, vb, ctx.value_limit, ov) && ov == uv) {
                        cands1.push_back(move19_detail::RematCand{u, fpu, 1, span, true, false, pa, pb, reg_sched::Op::Add, -1, false});
                        found_alt = true;
                    } else if (reg_sched::eval_op(reg_sched::Op::Mul, va, vb, ctx.value_limit, ov) && ov == uv) {
                        cands1.push_back(move19_detail::RematCand{u, fpu, 1, span, true, false, pa, pb, reg_sched::Op::Mul, -1, false});
                        found_alt = true;
                    } else if (va > vb && va - vb == uv) {
                        cands1.push_back(move19_detail::RematCand{u, fpu, 1, span, true, false, pa, pb, reg_sched::Op::Sub, -1, false});
                        found_alt = true;
                    } else if (vb > va && vb - va == uv) {
                        cands1.push_back(move19_detail::RematCand{u, fpu, 1, span, true, false, pb, pa, reg_sched::Op::Sub, -1, false});
                        found_alt = true;
                    } else if (vb >= 2ULL && va % vb == 0ULL && va / vb == uv) {
                        cands1.push_back(move19_detail::RematCand{u, fpu, 1, span, true, false, pa, pb, reg_sched::Op::Div, -1, false});
                        found_alt = true;
                    } else if (va >= 2ULL && vb % va == 0ULL && vb / va == uv) {
                        cands1.push_back(move19_detail::RematCand{u, fpu, 1, span, true, false, pb, pa, reg_sched::Op::Div, -1, false});
                        found_alt = true;
                    }
                }
            }
        }
        if (found_alt) continue;

        // Cost-2 cheap sub-cone rematerialization (only when cur_savings >= 3)
        if (cur_savings >= 3) {
            auto check_helper = [&](int h, bool h_is_a) -> bool {
                if (h < 0 || dag.is_start[static_cast<std::size_t>(h)]) return false;
                if (dag.any_defined_unit[static_cast<std::size_t>(h)]) {
                    cands2.push_back(move19_detail::RematCand{u, fpu, 2, span, false, false, -1, -1, reg_sched::Op::Add, h, h_is_a});
                    return true;
                }
                const int ha = dag.pred_a[static_cast<std::size_t>(h)];
                const int hb = dag.pred_b[static_cast<std::size_t>(h)];
                if (is_live_at(ha, fpu) && is_live_at(hb, fpu)) {
                    cands2.push_back(move19_detail::RematCand{u, fpu, 2, span, false, false, -1, -1, reg_sched::Op::Add, h, h_is_a});
                    return true;
                }
                return false;
            };
            if (b_live && !a_live) check_helper(a, true);
            else if (a_live && !b_live) check_helper(b, false);
        }
    }

    auto by_span = [](const move19_detail::RematCand& x, const move19_detail::RematCand& y) {
        if (x.span != y.span) return x.span > y.span;
        return x.node < y.node;
    };
    std::sort(cands1.begin(), cands1.end(), by_span);
    std::sort(cands2.begin(), cands2.end(), by_span);

    const int max_allowed = ref_len - 1;  // strictly < ref_len!

    // Try single 1-op rematerialization (top-6)
    const std::size_t lim1 = std::min<std::size_t>(cands1.size(), 6);
    for (std::size_t i = 0; i < lim1 && rem_ms() > 0.5; ++i) {
        auto sr = move19_detail::try_apply_remat_subset(
            ctx, dag, best_order, {cands1[i]}, max_allowed, seed + i * 17ULL);
        if (sr.feasible && sr.verified && sr.num_instructions <= max_allowed) {
            out.sched = std::move(sr);
            out.rescued_by = 2;
            out.best_peak_seen = out.sched.peak_registers;
            return out;
        }
    }

    // Try pair of 1-op rematerializations (+2 ops, net <= -1 op when cur_savings >= 3)
    if (cur_savings >= 3 && cands1.size() >= 2 && rem_ms() > 0.5) {
        const std::size_t plim = std::min<std::size_t>(cands1.size(), 4);
        for (std::size_t i = 0; i < plim && rem_ms() > 0.5; ++i) {
            for (std::size_t j = i + 1; j < plim && rem_ms() > 0.5; ++j) {
                auto sr = move19_detail::try_apply_remat_subset(
                    ctx, dag, best_order, {cands1[i], cands1[j]}, max_allowed, seed + (i * 31ULL + j));
                if (sr.feasible && sr.verified && sr.num_instructions <= max_allowed) {
                    out.sched = std::move(sr);
                    out.rescued_by = 2;
                    out.best_peak_seen = out.sched.peak_registers;
                    return out;
                }
            }
        }
    }

    // Try single 2-op cheap sub-cone rematerialization (+2 ops, net <= -1 op when cur_savings >= 3)
    if (cur_savings >= 3 && !cands2.empty() && rem_ms() > 0.5) {
        const std::size_t lim2 = std::min<std::size_t>(cands2.size(), 4);
        for (std::size_t i = 0; i < lim2 && rem_ms() > 0.5; ++i) {
            auto sr = move19_detail::try_apply_remat_subset(
                ctx, dag, best_order, {cands2[i]}, max_allowed, seed + 100ULL + i * 29ULL);
            if (sr.feasible && sr.verified && sr.num_instructions <= max_allowed) {
                out.sched = std::move(sr);
                out.rescued_by = 2;
                out.best_peak_seen = out.sched.peak_registers;
                return out;
            }
        }
    }

    return out;
}

}  // namespace triwalk
