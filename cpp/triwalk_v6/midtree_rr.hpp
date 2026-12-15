#pragma once

// Triwalk v6 — Move 16: Multi-Node Mid-Tree Dominator Sub-DAG Rip-and-Rewire.
//
// Picks a connected 1..4 node internal mid-tree core R = {h_1..h_m} (fanout >= 2 hub
// or connected internal chain), computes its immediate downstream consumer frontier
// F (2..6 nodes) and exact exclusive upstream cone E(R U F), rips E(R U F), and
// jointly re-synthesizes F from the guaranteed-acyclic prefix V_prefix = V \ (E U desc(F))
// using:
//   Path A: Direct D1/D2/Mitm3Table sequential overlay (2 orderings, tabu on old R!),
//   Path B: Shared-hub Algebraic / 2D-3D LLL injection via illl_detail::harvest_cluster_hubs,
//   Path C: Perturbed-hub shift (h_1' = h_1 +- d or nearest D1(V_prefix)) for mid-tree jumps!
//
// 100% clean-room C++20, strict ceiling & acyclicity guarantees.

#include "internal_lll_hub.hpp"
#include "mitm3_local.hpp"
#include "value_set.hpp"

#include <algorithm>
#include <cstdint>
#include <utility>
#include <vector>

namespace triwalk {

struct MidtreeRrMove {
    std::vector<uint64_t> cand_V;
    int core_size = 0;
    int frontier_size = 0;
    int freed_ops = 0;
    int added_ops = 0;
    int path_kind = 0;  // 1=direct_mitm3, 2=lll_hub, 3=shifted_hub
    int net_saving() const noexcept { return freed_ops - added_ops; }
};

inline std::vector<MidtreeRrMove> find_midtree_rr_moves(
    const PuzzleContext& ctx,
    const ClosureDag& dag,
    Mitm3Table& mt,
    FastRng& rng,
    bool allow_neutral = true,
    int num_trials = 3,
    int max_returned = 4) {
    std::vector<MidtreeRrMove> moves;
    const int N = static_cast<int>(dag.vals.size());
    if (N < 10) return moves;

    midtree_detail::DagReachInfo ri;
    ri.build(dag);

    // Candidate internal mid-tree hubs (non-start, non-target, fanout >= 2, value >= 8)
    std::vector<int> internal_hubs;
    internal_hubs.reserve(static_cast<std::size_t>(N));
    for (int u = 0; u < N; ++u) {
        if (!dag.reached[static_cast<std::size_t>(u)]) continue;
        if (dag.is_start[static_cast<std::size_t>(u)] || dag.is_target[static_cast<std::size_t>(u)]) continue;
        if (dag.consumer_count[static_cast<std::size_t>(u)] >= 2 &&
            dag.consumer_count[static_cast<std::size_t>(u)] <= 8 &&
            dag.vals[static_cast<std::size_t>(u)] >= 8ULL) {
            internal_hubs.push_back(u);
        }
    }
    if (internal_hubs.empty()) return moves;

    std::vector<uint8_t> in_R(static_cast<std::size_t>(N), 0);
    std::vector<uint8_t> in_F(static_cast<std::size_t>(N), 0);
    std::vector<uint8_t> in_E;
    std::vector<uint64_t> prefix;
    std::vector<Mitm3Candidate> cands;
    std::vector<uint64_t> synth_added;
    StampedU64Map core_tabu;

    // Rank internal hubs by exclusive upstream cone size so trials focus on high-leverage mid-tree hubs!
    std::vector<int> hub_excl(static_cast<std::size_t>(N), 1);
    for (int h : internal_hubs) {
        hub_excl[static_cast<std::size_t>(h)] = midtree_detail::compute_exclusive_cone_mask(dag, {h}, in_E);
    }
    std::sort(internal_hubs.begin(), internal_hubs.end(), [&](int a, int b) {
        const int sa = hub_excl[static_cast<std::size_t>(a)] * 2 + dag.consumer_count[static_cast<std::size_t>(a)];
        const int sb = hub_excl[static_cast<std::size_t>(b)] * 2 + dag.consumer_count[static_cast<std::size_t>(b)];
        if (sa != sb) return sa > sb;
        return dag.vals[static_cast<std::size_t>(a)] > dag.vals[static_cast<std::size_t>(b)];
    });

    for (int tr = 0; tr < num_trials; ++tr) {
        // 1. Pick lead internal hub h0 (top-ranked on trial 0, biased toward top hubs thereafter)
        const int top_h = std::min<int>(static_cast<int>(internal_hubs.size()), (tr == 0) ? 1 : 12);
        const int h0 = internal_hubs[static_cast<std::size_t>(rng.next_int(top_h))];
        std::fill(in_R.begin(), in_R.end(), 0);
        std::vector<int> R = {h0};
        in_R[static_cast<std::size_t>(h0)] = 1;

        const int target_r_size = (tr == 0) ? 1 : (1 + rng.next_int(3));  // 1..3 connected internal nodes
        for (int step = 1; step < target_r_size; ++step) {
            int next_node = -1;
            // Try adding an internal child or parent of current R that keeps frontier compact (<= 6)
            std::vector<int> adj;
            for (int r : R) {
                for (int ch : dag.children[static_cast<std::size_t>(r)]) {
                    if (!in_R[static_cast<std::size_t>(ch)] &&
                        !dag.is_start[static_cast<std::size_t>(ch)] &&
                        !dag.is_target[static_cast<std::size_t>(ch)] &&
                        dag.consumer_count[static_cast<std::size_t>(ch)] >= 1 &&
                        dag.consumer_count[static_cast<std::size_t>(ch)] <= 4) {
                        adj.push_back(ch);
                    }
                }
                const int pa = dag.pred_a[static_cast<std::size_t>(r)];
                const int pb = dag.pred_b[static_cast<std::size_t>(r)];
                for (int p : {pa, pb}) {
                    if (p >= 0 && !in_R[static_cast<std::size_t>(p)] &&
                        !dag.is_start[static_cast<std::size_t>(p)] &&
                        !dag.is_target[static_cast<std::size_t>(p)] &&
                        dag.consumer_count[static_cast<std::size_t>(p)] <= 4) {
                        adj.push_back(p);
                    }
                }
            }
            if (adj.empty()) break;
            next_node = adj[static_cast<std::size_t>(rng.next_int(static_cast<int>(adj.size())))];
            in_R[static_cast<std::size_t>(next_node)] = 1;
            R.push_back(next_node);
        }

        // 2. Compute immediate downstream consumer frontier F = {f not in R : parent(f) intersects R}
        std::fill(in_F.begin(), in_F.end(), 0);
        std::vector<int> F;
        for (int r : R) {
            for (int ch : dag.children[static_cast<std::size_t>(r)]) {
                if (!in_R[static_cast<std::size_t>(ch)] && !in_F[static_cast<std::size_t>(ch)]) {
                    in_F[static_cast<std::size_t>(ch)] = 1;
                    F.push_back(ch);
                }
            }
        }
        if (F.size() < 2 || F.size() > 6) continue;

        // Sort F in topological order
        std::sort(F.begin(), F.end(), [&](int a, int b) {
            return ri.topo_pos[static_cast<std::size_t>(a)] < ri.topo_pos[static_cast<std::size_t>(b)];
        });

        // 3. Compute exact ripped set in_E = E(R U F) and guaranteed-acyclic V_prefix = V \ (in_E U desc(F))
        std::vector<int> seeds = R;
        seeds.insert(seeds.end(), F.begin(), F.end());
        const int freed = midtree_detail::compute_exclusive_cone_mask(dag, seeds, in_E);
        if (freed < static_cast<int>(F.size()) + 2) continue;

        midtree_detail::extract_safe_prefix(dag, ri, in_E, F, prefix);
        if (prefix.size() < 2) continue;

        std::vector<uint64_t> F_vals;
        F_vals.reserve(F.size());
        for (int f : F) F_vals.push_back(dag.vals[static_cast<std::size_t>(f)]);

        // Tabu strictly bans only the ripped hub/chain R (1..3 nodes) to force a genuinely new mid-tree hub
        // while still allowing cheap upstream helpers from E \ R to be reused!
        core_tabu.init(static_cast<std::size_t>(R.size()) + 8);
        for (int r : R) {
            core_tabu.insert_or_assign(dag.vals[static_cast<std::size_t>(r)], 1ULL);
        }

        mt.build(ctx, prefix, F_vals, Mitm3Table::kDefaultMaxV, Mitm3Table::kDefaultMaxD1);

        const int max_allowed = allow_neutral ? freed : (freed - 1);
        int best_cost = max_allowed + 1;
        std::vector<uint64_t> best_added;
        int best_kind = 0;

        auto consider_solution = [&](const std::vector<uint64_t>& sol, int kind) {
            const int c = static_cast<int>(sol.size());
            if (c > 0 && c <= max_allowed && c < best_cost) {
                best_cost = c;
                best_added = sol;
                best_kind = kind;
            }
        };

        // --------------------------------------------------------------------
        // Path A: Direct sequential synthesis of F from V_prefix (strict tabu on R!)
        // --------------------------------------------------------------------
        {
            const std::vector<uint64_t> empty_hub;
            if (illl_detail::synthesize_cluster_with_hub(
                    mt, F_vals, empty_hub, std::min(best_cost - 1, max_allowed),
                    &core_tabu, true, synth_added)) {
                consider_solution(synth_added, 1);
            }
        }

        // --------------------------------------------------------------------
        // Path B: Shared-Hub Algebraic & 2D/3D LLL Injection for Frontier F (banning old R!)
        // --------------------------------------------------------------------
        if (best_cost >= freed) {
            auto hubs = illl_detail::harvest_cluster_hubs(F_vals, mt, &core_tabu, 8);
            for (const auto& rh : hubs) {
                const int max_h = std::min(3, best_cost - 1 - static_cast<int>(F.size()));
                if (max_h < 1) break;
                if (!mt.solve_target(rh.val, max_h, &core_tabu, true, cands, 1) || cands.empty()) {
                    continue;
                }
                if (illl_detail::synthesize_cluster_with_hub(
                        mt, F_vals, cands[0].added, std::min(best_cost - 1, max_allowed),
                        &core_tabu, true, synth_added)) {
                    consider_solution(synth_added, 2);
                    if (best_cost < freed) break;
                }
            }
        }

        // --------------------------------------------------------------------
        // Path C: Perturbed Mid-Tree Hub Shift (h0' = h0 +- small_v or nearest D1!)
        // Catches TASK-53's exact pattern: shifting an internal hub slightly while re-wiring F!
        // --------------------------------------------------------------------
        if (best_cost >= freed) {
            const uint64_t h0_val = dag.vals[static_cast<std::size_t>(h0)];
            const uint64_t L = ctx.value_limit;
            std::vector<uint64_t> pert_hubs;
            pert_hubs.reserve(10);

            // Nearest D1(V_prefix) values around h0_val
            if (!mt.D1_vals.empty()) {
                auto it = std::lower_bound(mt.D1_vals.begin(), mt.D1_vals.end(), h0_val);
                const int pos = static_cast<int>(it - mt.D1_vals.begin());
                const int nd = static_cast<int>(mt.D1_vals.size());
                for (int d = -2; d <= 2; ++d) {
                    const int idx = pos + d;
                    if (idx >= 0 && idx < nd) {
                        const uint64_t hv = mt.D1_vals[static_cast<std::size_t>(idx)];
                        if (hv >= 4ULL && !core_tabu.contains(hv)) pert_hubs.push_back(hv);
                    }
                }
            }
            // Small-shift h0 +- v for smallest 3 V_all values (only if synthesizable in <= 2 ops)
            for (std::size_t si = 0; si < std::min<std::size_t>(3, mt.V_all.size()); ++si) {
                const uint64_t sv = mt.V_all[si];
                if (h0_val > sv + 3ULL && !core_tabu.contains(h0_val - sv) && !mt.in_V(h0_val - sv)) {
                    pert_hubs.push_back(h0_val - sv);
                }
                if (h0_val <= L - sv && !core_tabu.contains(h0_val + sv) && !mt.in_V(h0_val + sv)) {
                    pert_hubs.push_back(h0_val + sv);
                }
            }

            for (uint64_t ph : pert_hubs) {
                const int max_h = std::min(2, best_cost - 1 - static_cast<int>(F.size()));
                if (max_h < 1) break;
                if (!mt.solve_target(ph, max_h, &core_tabu, true, cands, 1) || cands.empty()) {
                    continue;
                }
                if (illl_detail::synthesize_cluster_with_hub(
                        mt, F_vals, cands[0].added, std::min(best_cost - 1, max_allowed),
                        &core_tabu, true, synth_added)) {
                    consider_solution(synth_added, 3);
                    if (best_cost < freed) break;
                }
            }
        }

        if (!best_added.empty() && best_cost <= max_allowed) {
            std::vector<uint64_t> cand_V;
            cand_V.reserve(static_cast<std::size_t>(N - freed + best_cost + 4));
            for (int i = 0; i < N; ++i) {
                if (!dag.reached[static_cast<std::size_t>(i)]) continue;
                if (in_E[static_cast<std::size_t>(i)]) continue;
                cand_V.push_back(dag.vals[static_cast<std::size_t>(i)]);
            }
            cand_V.insert(cand_V.end(), best_added.begin(), best_added.end());
            moves.push_back(MidtreeRrMove{
                std::move(cand_V), static_cast<int>(R.size()), static_cast<int>(F.size()),
                freed, best_cost, best_kind});
        }
    }

    std::sort(moves.begin(), moves.end(), [](const MidtreeRrMove& a, const MidtreeRrMove& b) {
        if (a.net_saving() != b.net_saving()) return a.net_saving() > b.net_saving();
        return a.freed_ops > b.freed_ops;
    });
    if (static_cast<int>(moves.size()) > max_returned) {
        moves.resize(static_cast<std::size_t>(max_returned));
    }
    return moves;
}

}  // namespace triwalk
