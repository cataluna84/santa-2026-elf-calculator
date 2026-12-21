#pragma once

// Triwalk v5 — Move 11: Multi-Parent Exact Sub-DAG Memetic Crossover
//
// Combines diverse parent programs (e.g. store head + struct_v5_cold + mixed_v5_warm +
// internal multi-scale cold seed) via exact per-target backward cone extraction and three
// complementary reachability-preserving crossover operators:
//   11A: Scale-split crossover (log-gap & quantile low/high target splits, generalizing warm_recombine_v5)
//   11B: Exclusive-cone grafting & cluster/random 25%-75% target subset crossover (0-cost cone reuse!)
//   11C: Reachability-preserving biased union-prune (V_A U V_B) & greedy cone set-cover
//
// All offspring are verified reachable via exact Horn-SAT forward closure + monotonicity quench.

#include "value_set.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace triwalk {

struct TracedParent {
    bool valid = false;
    int raw_len = 0;
    uint64_t zhash = 0ULL;
    std::vector<uint64_t> vals;                       // sorted unique values (including starts)
    StampedU64Set val_set;
    std::vector<std::vector<uint64_t>> target_cones;  // indexed by ctx.missing_targets[i]
    std::vector<int> target_excl_costs;               // exclusive ops per missing target
    std::vector<std::vector<int>> target_clusters;    // groups of missing_target indices sharing high-depth helpers
};

struct MemeticOffspring {
    std::vector<uint64_t> values;  // canonical sorted quenched value set
    int raw_len = 0;
    uint64_t zhash = 0ULL;
    int kind = 0;  // 1=scale-split, 2=excl-graft, 3=subset/cluster, 4=union-prune, 5=set-cover
};

struct MemeticCrossOptions {
    int num_subset_trials = 6;
    int max_returned = 8;
    int max_len_slack = 16;  // keep offspring within min_parent_len + slack
    int max_parents = 12;    // v10: expanded elite parent pool cap (4 -> 12)
    int max_elite_pairs = 18;
    double time_cap_ms = 0.0;  // optional wall-clock cap per crossover round (0 = unlimited)
    bool enable_union_prune = true;
    bool enable_set_cover = true;
};

namespace memetic_detail {

// Biased monotonicity-accelerated exact quencher: tests removing helpers NOT in `prefer_set`
// first so we retain only cross-parent helpers that strictly pay for themselves!
inline bool quench_prefer_keep(
    const PuzzleContext& ctx,
    std::vector<uint64_t>& value_set,
    const StampedU64Set* prefer_set,
    ClosureScratch& sc,
    int max_passes = 48) {
    ClosureDag dag;
    if (!run_forward_closure(ctx, value_set, ctx.unique_targets, dag, sc, true)) {
        return false;
    }
    value_set = extract_active_values(dag, sc);

    StampedU64Set essential;
    essential.init(value_set.size() + 16);

    for (int pass = 0; pass < max_passes; ++pass) {
        if (!run_forward_closure(ctx, value_set, ctx.unique_targets, dag, sc, false)) {
            return false;
        }
        build_dag_children(dag);

        std::vector<int> helpers;
        helpers.reserve(dag.vals.size());
        for (int i = 0; i < static_cast<int>(dag.vals.size()); ++i) {
            if (!dag.is_start[static_cast<std::size_t>(i)] &&
                !dag.is_target[static_cast<std::size_t>(i)] &&
                !essential.contains(dag.vals[static_cast<std::size_t>(i)])) {
                helpers.push_back(i);
            }
        }
        if (helpers.empty()) break;

        std::sort(helpers.begin(), helpers.end(), [&](int a, int b) {
            const bool pa = (prefer_set != nullptr) && prefer_set->contains(dag.vals[static_cast<std::size_t>(a)]);
            const bool pb = (prefer_set != nullptr) && prefer_set->contains(dag.vals[static_cast<std::size_t>(b)]);
            if (pa != pb) return !pa;  // test removing non-preferred helpers FIRST!
            const int ca = dag.consumer_count[static_cast<std::size_t>(a)];
            const int cb = dag.consumer_count[static_cast<std::size_t>(b)];
            if (ca != cb) return ca < cb;
            const int da = dag.depth[static_cast<std::size_t>(a)];
            const int db = dag.depth[static_cast<std::size_t>(b)];
            if (da != db) return da > db;
            return dag.vals[static_cast<std::size_t>(a)] > dag.vals[static_cast<std::size_t>(b)];
        });

        bool removed_any = false;
        for (int h : helpers) {
            const uint64_t hv = dag.vals[static_cast<std::size_t>(h)];
            if (can_remove_helper_exact(ctx, dag, h, sc)) {
                ClosureDag next_dag;
                if (run_forward_closure(ctx, dag.vals, ctx.unique_targets, next_dag, sc, true, hv)) {
                    value_set = extract_active_values(next_dag, sc);
                    removed_any = true;
                    break;
                }
            }
            essential.insert(hv);
        }
        if (!removed_any) break;
    }

    std::sort(value_set.begin(), value_set.end());
    value_set.erase(std::unique(value_set.begin(), value_set.end()), value_set.end());
    return true;
}

// Compute per-target cones, exclusive costs, and shared-ancestor target clusters from an acyclic DAG
inline void populate_cones_from_dag(
    const PuzzleContext& ctx,
    const std::vector<uint64_t>& node_vals,
    const std::vector<int>& pred_a,
    const std::vector<int>& pred_b,
    const std::vector<uint8_t>& is_start,
    const std::vector<uint8_t>& is_target,
    const std::vector<int>& topo_order,
    const std::vector<std::vector<int>>& children,
    const std::unordered_map<uint64_t, int>& val_to_node,
    TracedParent& out) {
    const int N = static_cast<int>(node_vals.size());
    const std::size_t nT = ctx.missing_targets.size();
    out.target_cones.assign(nT, {});
    out.target_excl_costs.assign(nT, 1);

    std::vector<uint8_t> vis(static_cast<std::size_t>(N), 0);
    std::vector<int> stack;
    stack.reserve(static_cast<std::size_t>(N));

    // Track which targets depend on each non-start internal node (for cluster crossover!)
    std::vector<std::vector<int>> node_targets(static_cast<std::size_t>(N));

    for (std::size_t ti = 0; ti < nT; ++ti) {
        const uint64_t tv = ctx.missing_targets[ti];
        auto it = val_to_node.find(tv);
        if (it == val_to_node.end()) {
            out.valid = false;
            return;
        }
        const int tid = it->second;

        // 1. Backward DFS for exact target cone
        std::fill(vis.begin(), vis.end(), 0);
        stack.clear();
        vis[static_cast<std::size_t>(tid)] = 1;
        stack.push_back(tid);
        std::vector<uint64_t> cone;
        cone.reserve(24);
        while (!stack.empty()) {
            const int u = stack.back();
            stack.pop_back();
            cone.push_back(node_vals[static_cast<std::size_t>(u)]);
            if (!is_start[static_cast<std::size_t>(u)] && !is_target[static_cast<std::size_t>(u)]) {
                node_targets[static_cast<std::size_t>(u)].push_back(static_cast<int>(ti));
            }
            const int a = pred_a[static_cast<std::size_t>(u)];
            const int b = pred_b[static_cast<std::size_t>(u)];
            if (a >= 0 && !vis[static_cast<std::size_t>(a)]) {
                vis[static_cast<std::size_t>(a)] = 1;
                stack.push_back(a);
            }
            if (b >= 0 && !vis[static_cast<std::size_t>(b)]) {
                vis[static_cast<std::size_t>(b)] = 1;
                stack.push_back(b);
            }
        }
        std::sort(cone.begin(), cone.end());
        cone.erase(std::unique(cone.begin(), cone.end()), cone.end());
        out.target_cones[ti] = std::move(cone);

        // 2. Reverse-topo exclusive cone size
        std::fill(vis.begin(), vis.end(), 0);
        vis[static_cast<std::size_t>(tid)] = 1;
        int excl = 1;
        for (int k = static_cast<int>(topo_order.size()) - 1; k >= 0; --k) {
            const int u = topo_order[static_cast<std::size_t>(k)];
            if (u == tid || is_start[static_cast<std::size_t>(u)] || is_target[static_cast<std::size_t>(u)]) continue;
            const auto& ch = children[static_cast<std::size_t>(u)];
            if (ch.empty()) continue;
            bool all_in = true;
            for (int c : ch) {
                if (!vis[static_cast<std::size_t>(c)]) { all_in = false; break; }
            }
            if (all_in) {
                vis[static_cast<std::size_t>(u)] = 1;
                ++excl;
            }
        }
        out.target_excl_costs[ti] = excl;
    }

    // Build shared-ancestor target clusters (grouping targets that share an internal node used by 2..nT/2 targets)
    std::vector<int> uf(nT);
    std::iota(uf.begin(), uf.end(), 0);
    auto find_uf = [&](int x) {
        while (uf[static_cast<std::size_t>(x)] != x) {
            uf[static_cast<std::size_t>(x)] = uf[static_cast<std::size_t>(uf[static_cast<std::size_t>(x)])];
            x = uf[static_cast<std::size_t>(x)];
        }
        return x;
    };
    const int max_grp = std::max(2, static_cast<int>(nT) / 2);
    for (int u = 0; u < N; ++u) {
        const auto& nt = node_targets[static_cast<std::size_t>(u)];
        if (nt.size() >= 2 && static_cast<int>(nt.size()) <= max_grp) {
            const int r0 = find_uf(nt[0]);
            for (std::size_t k = 1; k < nt.size(); ++k) {
                uf[static_cast<std::size_t>(find_uf(nt[k]))] = r0;
            }
        }
    }
    std::unordered_map<int, std::vector<int>> groups;
    for (std::size_t ti = 0; ti < nT; ++ti) {
        groups[find_uf(static_cast<int>(ti))].push_back(static_cast<int>(ti));
    }
    out.target_clusters.clear();
    for (auto& [root, vec] : groups) {
        (void)root;
        out.target_clusters.push_back(std::move(vec));
    }
    std::sort(out.target_clusters.begin(), out.target_clusters.end(),
              [](const auto& a, const auto& b) { return a.size() > b.size(); });

    // Canonical unique value set
    out.vals = node_vals;
    std::sort(out.vals.begin(), out.vals.end());
    out.vals.erase(std::unique(out.vals.begin(), out.vals.end()), out.vals.end());
    out.val_set.init(out.vals.size() + 16);
    for (uint64_t v : out.vals) out.val_set.insert(v);
    out.raw_len = non_start_count(ctx, out.vals);
    out.zhash = compute_zobrist(out.vals);
    out.valid = true;
}

}  // namespace memetic_detail

// Trace an exact parent program into its per-target backward cones & clusters
inline TracedParent trace_parent_program(
    const PuzzleContext& ctx,
    const std::vector<reg_sched::Instruction>& prog) {
    TracedParent out;
    const int num_regs = ctx.num_registers;
    const int m_starts = static_cast<int>(ctx.spec.starting_values.size());
    if (m_starts > num_regs) return out;

    std::vector<uint64_t> reg_val(static_cast<std::size_t>(num_regs), 0ULL);
    std::vector<int> reg_node(static_cast<std::size_t>(num_regs), -1);

    std::vector<uint64_t> node_vals;
    std::vector<int> pred_a, pred_b;
    std::vector<uint8_t> is_start, is_target;
    std::vector<int> topo_order;
    std::unordered_map<uint64_t, int> val_to_node;
    node_vals.reserve(prog.size() + static_cast<std::size_t>(m_starts) + 8);
    val_to_node.reserve(prog.size() * 2 + 16);

    for (int i = 0; i < m_starts; ++i) {
        const uint64_t sv = ctx.spec.starting_values[static_cast<std::size_t>(i)];
        reg_val[static_cast<std::size_t>(i)] = sv;
        auto it = val_to_node.find(sv);
        if (it != val_to_node.end()) {
            reg_node[static_cast<std::size_t>(i)] = it->second;
            continue;
        }
        const int id = static_cast<int>(node_vals.size());
        node_vals.push_back(sv);
        pred_a.push_back(-1);
        pred_b.push_back(-1);
        is_start.push_back(1);
        is_target.push_back(ctx.is_target(sv) ? 1 : 0);
        topo_order.push_back(id);
        val_to_node[sv] = id;
        reg_node[static_cast<std::size_t>(i)] = id;
    }

    for (const auto& ins : prog) {
        if (ins.i >= num_regs || ins.j >= num_regs || ins.d >= num_regs) return out;
        const int na = reg_node[static_cast<std::size_t>(ins.i)];
        const int nb = reg_node[static_cast<std::size_t>(ins.j)];
        if (na < 0 || nb < 0) return out;
        uint64_t v = 0ULL;
        if (!reg_sched::eval_op(ins.op, reg_val[static_cast<std::size_t>(ins.i)],
                                reg_val[static_cast<std::size_t>(ins.j)], ctx.value_limit, v)) {
            return out;
        }
        reg_val[static_cast<std::size_t>(ins.d)] = v;
        auto it = val_to_node.find(v);
        if (it != val_to_node.end()) {
            reg_node[static_cast<std::size_t>(ins.d)] = it->second;
        } else {
            const int id = static_cast<int>(node_vals.size());
            node_vals.push_back(v);
            pred_a.push_back(na);
            pred_b.push_back(nb);
            is_start.push_back(ctx.is_start(v) ? 1 : 0);
            is_target.push_back(ctx.is_target(v) ? 1 : 0);
            topo_order.push_back(id);
            val_to_node[v] = id;
            reg_node[static_cast<std::size_t>(ins.d)] = id;
        }
    }

    const int N = static_cast<int>(node_vals.size());
    std::vector<std::vector<int>> children(static_cast<std::size_t>(N));
    for (int u = 0; u < N; ++u) {
        const int a = pred_a[static_cast<std::size_t>(u)];
        const int b = pred_b[static_cast<std::size_t>(u)];
        if (a >= 0) children[static_cast<std::size_t>(a)].push_back(u);
        if (b >= 0 && b != a) children[static_cast<std::size_t>(b)].push_back(u);
    }

    memetic_detail::populate_cones_from_dag(
        ctx, node_vals, pred_a, pred_b, is_start, is_target, topo_order, children, val_to_node, out);
    return out;
}

// Trace a parent directly from a value set V via exact Horn-SAT forward closure
inline TracedParent trace_parent_values(
    const PuzzleContext& ctx,
    const std::vector<uint64_t>& V,
    ClosureScratch& sc) {
    TracedParent out;
    ClosureDag dag;
    if (!run_forward_closure(ctx, V, ctx.unique_targets, dag, sc, false)) {
        return out;
    }
    build_dag_children(dag);
    std::unordered_map<uint64_t, int> val_to_node;
    val_to_node.reserve(dag.vals.size() * 2 + 8);
    for (int i = 0; i < static_cast<int>(dag.vals.size()); ++i) {
        if (dag.reached[static_cast<std::size_t>(i)]) {
            val_to_node[dag.vals[static_cast<std::size_t>(i)]] = i;
        }
    }
    memetic_detail::populate_cones_from_dag(
        ctx, dag.vals, dag.pred_a, dag.pred_b, dag.is_start, dag.is_target,
        dag.topo_order, dag.children, val_to_node, out);
    return out;
}

// ============================================================================
// Multi-Parent Exact Sub-DAG Memetic Crossover Generator
// ============================================================================

inline std::vector<MemeticOffspring> generate_memetic_offspring(
    const PuzzleContext& ctx,
    const std::vector<TracedParent>& parents,
    const MemeticCrossOptions& opts,
    ClosureScratch& sc,
    FastRng& rng) {
    std::vector<MemeticOffspring> out;
    if (parents.size() < 2 || ctx.missing_targets.size() < 2) return out;

    const std::size_t nT = ctx.missing_targets.size();
    int min_parent_len = std::numeric_limits<int>::max();
    std::unordered_set<uint64_t> seen_hashes;
    for (const auto& p : parents) {
        if (!p.valid) continue;
        if (p.raw_len < min_parent_len) min_parent_len = p.raw_len;
        seen_hashes.insert(p.zhash);
    }
    const int len_cap = min_parent_len + opts.max_len_slack;

    std::vector<MemeticOffspring> pool;
    pool.reserve(64);

    auto submit_candidate = [&](std::vector<uint64_t> raw_V, int kind, bool full_quench) {
        std::sort(raw_V.begin(), raw_V.end());
        raw_V.erase(std::unique(raw_V.begin(), raw_V.end()), raw_V.end());
        bool ok = false;
        if (full_quench || raw_V.size() <= 180) {
            ok = quench_value_set(ctx, raw_V, sc, nullptr, false);
        } else {
            ok = fast_quench_value_set(ctx, raw_V, sc, 36);
            if (ok && non_start_count(ctx, raw_V) <= min_parent_len + 2) {
                ok = quench_value_set(ctx, raw_V, sc, nullptr, false);
            }
        }
        if (!ok) return;
        const int rlen = non_start_count(ctx, raw_V);
        if (rlen > len_cap) return;
        const uint64_t zh = compute_zobrist(raw_V);
        if (!seen_hashes.insert(zh).second) return;
        pool.push_back(MemeticOffspring{std::move(raw_V), rlen, zh, kind});
    };

    // Assemble Cone_A(mask[i]==0) U Cone_B(mask[i]==1)
    auto build_subset_cross = [&](const TracedParent& A, const TracedParent& B,
                                  const std::vector<uint8_t>& take_B) -> std::vector<uint64_t> {
        std::vector<uint64_t> U;
        U.reserve(A.vals.size() + 32);
        for (uint64_t sv : ctx.unique_starts) U.push_back(sv);
        for (std::size_t i = 0; i < nT; ++i) {
            const auto& cone = take_B[i] ? B.target_cones[i] : A.target_cones[i];
            U.insert(U.end(), cone.begin(), cone.end());
        }
        return U;
    };

    // Precompute ascending target value order & top log-gap scale breakpoints
    std::vector<std::size_t> t_ord(nT);
    std::iota(t_ord.begin(), t_ord.end(), 0);
    std::sort(t_ord.begin(), t_ord.end(), [&](std::size_t a, std::size_t b) {
        return ctx.missing_targets[a] < ctx.missing_targets[b];
    });
    std::vector<std::size_t> scale_cuts;
    {
        std::vector<std::pair<double, std::size_t>> gaps;
        for (std::size_t k = 0; k + 1 < nT; ++k) {
            const double l0 = std::log2(static_cast<double>(ctx.missing_targets[t_ord[k]]) + 1.0);
            const double l1 = std::log2(static_cast<double>(ctx.missing_targets[t_ord[k + 1]]) + 1.0);
            gaps.push_back({l1 - l0, k + 1});
        }
        std::sort(gaps.begin(), gaps.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
        for (std::size_t i = 0; i < std::min<std::size_t>(3, gaps.size()); ++i) {
            if (gaps[i].first >= 0.35) scale_cuts.push_back(gaps[i].second);
        }
        if (nT >= 4) {
            scale_cuts.push_back(nT / 4);
            scale_cuts.push_back(nT / 2);
            scale_cuts.push_back((3 * nT) / 4);
        } else {
            scale_cuts.push_back(nT / 2);
        }
        std::sort(scale_cuts.begin(), scale_cuts.end());
        scale_cuts.erase(std::unique(scale_cuts.begin(), scale_cuts.end()), scale_cuts.end());
    }

    using Clock = std::chrono::steady_clock;
    const auto t_start = Clock::now();
    auto timed_out = [&]() noexcept -> bool {
        if (opts.time_cap_ms <= 0.0) return false;
        return std::chrono::duration<double, std::milli>(Clock::now() - t_start).count() >= opts.time_cap_ms;
    };

    // v10: Expanded cross-generation elite parent pairing (up to max_parents=12, max_elite_pairs=18)
    const std::size_t n_par = std::min<std::size_t>(
        parents.size(), static_cast<std::size_t>(std::max(2, opts.max_parents)));
    const std::size_t max_pairs = static_cast<std::size_t>(std::max(1, opts.max_elite_pairs));
    std::vector<std::pair<std::size_t, std::size_t>> pairs;
    pairs.reserve(max_pairs);
    for (std::size_t j = 1; j < n_par && pairs.size() < max_pairs; ++j) {
        if (parents[0].valid && parents[j].valid && parents[0].zhash != parents[j].zhash) {
            pairs.emplace_back(0, j);
        }
    }
    const std::size_t elite_cross_lim = std::min<std::size_t>(n_par, 6);
    for (std::size_t i = 1; i < elite_cross_lim && pairs.size() < max_pairs; ++i) {
        if (!parents[i].valid) continue;
        for (std::size_t j = i + 1; j < elite_cross_lim && pairs.size() < max_pairs; ++j) {
            if (parents[j].valid && parents[i].zhash != parents[j].zhash) {
                pairs.emplace_back(i, j);
            }
        }
    }

    for (std::size_t pair_idx = 0; pair_idx < pairs.size(); ++pair_idx) {
        if (pair_idx > 0 && timed_out()) break;
        const auto& [ia, ib] = pairs[pair_idx];
        const auto& A = parents[ia];
        const auto& B = parents[ib];

        // --- 11A: Scale-Split Crossover (low-scale from A + high-scale from B, and vice versa) ---
        for (std::size_t cut : scale_cuts) {
            if (cut == 0 || cut >= nT) continue;
            std::vector<uint8_t> mask1(nT, 0), mask2(nT, 1);
            for (std::size_t k = cut; k < nT; ++k) {
                mask1[t_ord[k]] = 1;
                mask2[t_ord[k]] = 0;
            }
            submit_candidate(build_subset_cross(A, B, mask1), 1, false);
            submit_candidate(build_subset_cross(A, B, mask2), 1, false);
        }

        // --- 11B-1: Exclusive-Cone Grafting (0-cost reuse of existing values in recipient!) ---
        auto run_excl_graft = [&](const TracedParent& base, const TracedParent& donor) {
            std::vector<std::pair<int, std::size_t>> gains;
            gains.reserve(nT);
            for (std::size_t i = 0; i < nT; ++i) {
                int new_nodes = 0;
                for (uint64_t v : donor.target_cones[i]) {
                    if (!base.val_set.contains(v)) ++new_nodes;
                }
                const int gain = base.target_excl_costs[i] - new_nodes;
                if (gain >= 0) gains.push_back({gain, i});
            }
            if (gains.empty()) return;
            std::sort(gains.begin(), gains.end(), [](const auto& a, const auto& b) { return a.first > b.first; });

            // Graft all strictly positive-gain targets at once
            {
                std::vector<uint8_t> mask(nT, 0);
                int cnt = 0;
                for (const auto& g : gains) {
                    if (g.first > 0) { mask[g.second] = 1; ++cnt; }
                }
                if (cnt > 0 && cnt < static_cast<int>(nT)) {
                    submit_candidate(build_subset_cross(base, donor, mask), 2, true);
                }
            }
            // Graft top-k (k = 1, 3, 6) best-gain targets
            const int ks[3] = {1, 3, 6};
            for (int k : ks) {
                if (k >= static_cast<int>(nT)) continue;
                const int take = std::min<int>(k, static_cast<int>(gains.size()));
                if (take <= 0) continue;
                std::vector<uint8_t> mask(nT, 0);
                for (int j = 0; j < take; ++j) mask[gains[static_cast<std::size_t>(j)].second] = 1;
                submit_candidate(build_subset_cross(base, donor, mask), 2, false);
            }
        };
        run_excl_graft(A, B);
        run_excl_graft(B, A);

        // --- 11B-2: Cluster-Aligned & Random 25%-75% Target Subset Crossover ---
        const int n_trials_here = (pair_idx < 4) ? opts.num_subset_trials : std::min(opts.num_subset_trials, 6);
        for (int trial = 0; trial < n_trials_here; ++trial) {
            if (trial > 0 && timed_out()) break;
            std::vector<uint8_t> mask(nT, 0);
            const double frac = 0.25 + 0.50 * rng.next_double();
            int picked = 0;
            if ((trial & 1) == 0 && A.target_clusters.size() >= 2) {
                // Cluster-aligned: keep whole shared-ancestor clusters together
                std::vector<std::size_t> c_ord(A.target_clusters.size());
                std::iota(c_ord.begin(), c_ord.end(), 0);
                for (std::size_t i = c_ord.size() - 1; i > 0; --i) {
                    std::swap(c_ord[i], c_ord[static_cast<std::size_t>(rng.next_int(static_cast<int>(i + 1)))]);
                }
                const int goal = std::max(1, static_cast<int>(std::round(frac * static_cast<double>(nT))));
                for (std::size_t ci : c_ord) {
                    if (picked >= goal) break;
                    for (int tidx : A.target_clusters[ci]) {
                        mask[static_cast<std::size_t>(tidx)] = 1;
                        ++picked;
                    }
                }
            } else {
                for (std::size_t i = 0; i < nT; ++i) {
                    if (rng.next_double() < frac) {
                        mask[i] = 1;
                        ++picked;
                    }
                }
            }
            if (picked > 0 && picked < static_cast<int>(nT)) {
                submit_candidate(build_subset_cross(A, B, mask), 3, false);
            }
        }

        // --- 11C-1: Reachability-Preserving Bidirectional Biased Union-Prune (A->B and B->A) ---
        if (opts.enable_union_prune && (pair_idx < 8 || (ia == 0 && ib < 6)) && !timed_out()) {
            std::vector<uint64_t> U = A.vals;
            U.insert(U.end(), B.vals.begin(), B.vals.end());
            std::sort(U.begin(), U.end());
            U.erase(std::unique(U.begin(), U.end()), U.end());

            // Run full bidirectional union-prune when union size is reasonable (<= 680 values)
            if (U.size() <= 680) {
                // Variant 1: prefer keeping A's backbone (test removing B-only helpers first)
                {
                    std::vector<uint64_t> u1 = U;
                    if (memetic_detail::quench_prefer_keep(ctx, u1, &A.val_set, sc, 48)) {
                        const int rlen = non_start_count(ctx, u1);
                        const uint64_t zh = compute_zobrist(u1);
                        if (rlen <= len_cap && seen_hashes.insert(zh).second) {
                            pool.push_back(MemeticOffspring{std::move(u1), rlen, zh, 4});
                        }
                    }
                }
                // Variant 2: prefer keeping B's backbone (test removing A-only helpers first)
                {
                    std::vector<uint64_t> u2 = U;
                    if (memetic_detail::quench_prefer_keep(ctx, u2, &B.val_set, sc, 48)) {
                        const int rlen = non_start_count(ctx, u2);
                        const uint64_t zh = compute_zobrist(u2);
                        if (rlen <= len_cap && seen_hashes.insert(zh).second) {
                            pool.push_back(MemeticOffspring{std::move(u2), rlen, zh, 4});
                        }
                    }
                }
            }
        }

        // --- 11C-2: Greedy Cone Set-Cover over {Cone_A, Cone_B} ---
        if (opts.enable_set_cover) {
            for (int bias = 0; bias < 2; ++bias) {
                StampedU64Set covered_vals;
                covered_vals.init(A.vals.size() + B.vals.size() + 32);
                std::vector<uint64_t> S_cov;
                S_cov.reserve(A.vals.size() + 32);
                for (uint64_t sv : ctx.unique_starts) {
                    if (covered_vals.insert(sv)) S_cov.push_back(sv);
                }

                std::vector<uint8_t> done_t(nT, 0);
                for (std::size_t step = 0; step < nT; ++step) {
                    int best_cost = std::numeric_limits<int>::max();
                    int best_ti = -1;
                    int best_par = 0;
                    for (std::size_t i = 0; i < nT; ++i) {
                        if (done_t[i]) continue;
                        int ca = 0, cb = 0;
                        for (uint64_t v : A.target_cones[i]) if (!covered_vals.contains(v)) ++ca;
                        for (uint64_t v : B.target_cones[i]) if (!covered_vals.contains(v)) ++cb;
                        const int c_pick = (bias == 0) ? ((ca <= cb) ? ca : cb) : ((cb <= ca) ? cb : ca);
                        const int p_pick = (bias == 0) ? ((ca <= cb) ? 0 : 1) : ((cb <= ca) ? 1 : 0);
                        if (c_pick < best_cost) {
                            best_cost = c_pick;
                            best_ti = static_cast<int>(i);
                            best_par = p_pick;
                        }
                    }
                    if (best_ti < 0) break;
                    done_t[static_cast<std::size_t>(best_ti)] = 1;
                    const auto& cone = (best_par == 0) ? A.target_cones[static_cast<std::size_t>(best_ti)]
                                                       : B.target_cones[static_cast<std::size_t>(best_ti)];
                    for (uint64_t v : cone) {
                        if (covered_vals.insert(v)) S_cov.push_back(v);
                    }
                }
                submit_candidate(std::move(S_cov), 5, true);
            }
        }
    }

    if (pool.empty()) return out;

    // Sort by shortest length first, then select top diverse offspring
    std::sort(pool.begin(), pool.end(), [](const MemeticOffspring& a, const MemeticOffspring& b) {
        if (a.raw_len != b.raw_len) return a.raw_len < b.raw_len;
        return a.kind < b.kind;
    });

    out.reserve(static_cast<std::size_t>(opts.max_returned));
    for (auto& cand : pool) {
        if (static_cast<int>(out.size()) >= opts.max_returned) break;
        // Always take the shortest offspring; for subsequent ones prefer diversity (sym_diff >= 2)
        bool too_close = false;
        if (!out.empty() && cand.raw_len >= out[0].raw_len) {
            for (const auto& prev : out) {
                // Fast sorted symmetric difference
                std::size_t i = 0, j = 0;
                int diff = 0;
                while (i < cand.values.size() && j < prev.values.size()) {
                    if (cand.values[i] < prev.values[j]) { ++diff; ++i; }
                    else if (prev.values[j] < cand.values[i]) { ++diff; ++j; }
                    else { ++i; ++j; }
                }
                diff += static_cast<int>((cand.values.size() - i) + (prev.values.size() - j));
                if (diff < 2) { too_close = true; break; }
            }
        }
        if (!too_close) out.push_back(std::move(cand));
    }

    return out;
}

// Maintain a bounded, deduplicated, length+diversity-ordered global elite parent archive (cap = 12)
inline bool add_to_elite_archive(
    std::vector<TracedParent>& archive,
    TracedParent tp,
    std::size_t max_cap = 12) {
    if (!tp.valid || max_cap == 0) return false;
    for (const auto& existing : archive) {
        if (existing.zhash == tp.zhash) return false;
    }

    auto sym_diff_size = [](const std::vector<uint64_t>& a, const std::vector<uint64_t>& b) -> int {
        std::size_t i = 0, j = 0;
        int diff = 0;
        while (i < a.size() && j < b.size()) {
            if (a[i] < b[j]) { ++diff; ++i; }
            else if (b[j] < a[i]) { ++diff; ++j; }
            else { ++i; ++j; }
        }
        diff += static_cast<int>((a.size() - i) + (b.size() - j));
        return diff;
    };

    if (archive.size() < max_cap) {
        archive.push_back(std::move(tp));
        std::sort(archive.begin(), archive.end(), [](const TracedParent& a, const TracedParent& b) {
            if (a.raw_len != b.raw_len) return a.raw_len < b.raw_len;
            return a.zhash < b.zhash;
        });
        return true;
    }

    // Archive full: always keep archive[0] (global best), and replace worst redundant/longer entry
    std::size_t worst_idx = archive.size() - 1;
    if (tp.raw_len < archive[worst_idx].raw_len) {
        archive[worst_idx] = std::move(tp);
    } else if (tp.raw_len == archive[worst_idx].raw_len && !archive.empty()) {
        const int new_div = sym_diff_size(tp.vals, archive[0].vals);
        const int old_div = sym_diff_size(archive[worst_idx].vals, archive[0].vals);
        if (new_div > old_div + 2) {
            archive[worst_idx] = std::move(tp);
        } else {
            return false;
        }
    } else {
        return false;
    }

    std::sort(archive.begin(), archive.end(), [](const TracedParent& a, const TracedParent& b) {
        if (a.raw_len != b.raw_len) return a.raw_len < b.raw_len;
        return a.zhash < b.zhash;
    });
    return true;
}

}  // namespace triwalk
