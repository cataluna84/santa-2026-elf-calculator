#pragma once

// Four Global Move Operators for Non-Monotone Whole-DAG SA + Multi-Target Cone LNS:
//   M1: Shared-Hub Swap (reach = 2..14+)
//   M2: k-Target Cluster Ruin-and-Recreate (k = 2..6) with Hcub-style joint bridge selection
//   M3: Speculative High-Leverage Node Insertion / Perturbation (uphill-capable + TTL pin)
//   M4: Multi-Order Target-Chain & Exact-Div Re-Splicing (q*T_i +- r, T_i +- Delta, (T*b)/b)
// Plus fast opportunistic cascade re-wiring when high-leverage nodes enter the DAG.

#include "dag.hpp"
#include "scheduler.hpp"
#include "synth.hpp"
#include "types.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <unordered_set>
#include <utility>
#include <vector>

namespace dag_sa {

enum class MoveKind : int {
    M1_HubSwap = 0,
    M2_ClusterRR = 1,
    M3_SpecInsert = 2,
    M4_ChainDiv = 3,
    Count = 4
};

struct MoveWorkspace {
    Pool pool;
    std::vector<ValueStep> tmp_steps;
};

// ============================================================================
// Fast Opportunistic Cascade Re-Wirer (< 0.2 ms)
// Checks if any target with exclusive cone >= 2 can immediately drop ops
// by re-wiring through one of `new_vals` (e.g., after M3 or M1/M2).
// ============================================================================

inline int opportunistic_cascade_rewire(
    const PuzzleData& pz,
    DagState& dag,
    const std::vector<uint64_t>& new_vals) {
    if (new_vals.empty()) return 0;
    const int nT = pz.num_targets();
    int total_saved = 0;

    // Try up to 2 cascade sweeps
    for (int sweep = 0; sweep < 2; ++sweep) {
        bool any_change = false;
        const int N = dag.num_nodes();

        // Count exclusive nodes per target in O(N)
        std::vector<int> excl_cnt(static_cast<std::size_t>(nT), 0);
        for (int u = dag.num_starts; u < N; ++u) {
            if (dag.reach_count[static_cast<std::size_t>(u)] == 1) {
                const TargetMask& rm = dag.reach[static_cast<std::size_t>(u)];
                int tid = -1;
                if (rm.lo != 0ULL) tid = std::countr_zero(rm.lo);
                else if (rm.hi != 0ULL) tid = 64 + std::countr_zero(rm.hi);
                if (tid >= 0 && tid < nT) ++excl_cnt[static_cast<std::size_t>(tid)];
            }
        }

        // Build lookup of non-exclusive node values (and their reach masks)
        std::unordered_map<uint64_t, int> val_to_node;
        val_to_node.reserve(static_cast<std::size_t>(N) * 2 + 16);
        for (int u = 0; u < N; ++u) {
            val_to_node[dag.nodes[static_cast<std::size_t>(u)].val] = u;
        }

        for (int tid = 0; tid < nT; ++tid) {
            const int ec = excl_cnt[static_cast<std::size_t>(tid)];
            if (ec < 2) continue;

            const uint64_t T = pz.unique_targets[static_cast<std::size_t>(tid)];
            TargetMask single_mask;
            single_mask.set(tid);

            auto is_safe_node = [&](int u) -> bool {
                if (u < dag.num_starts) return true;
                const TargetMask& rm = dag.reach[static_cast<std::size_t>(u)];
                return !(rm.is_subset_of(single_mask) && !rm.empty());
            };
            auto safe_val = [&](uint64_t v) -> bool {
                auto it = val_to_node.find(v);
                return it != val_to_node.end() && is_safe_node(it->second);
            };

            std::vector<ValueStep> best_steps;
            int best_cost = ec;

            for (uint64_t x : new_vals) {
                if (!safe_val(x) || x == T) continue;

                // 1-op check: T = x op v (for safe v)
                if (best_cost > 1) {
                    if (T > x && safe_val(T - x)) {
                        best_cost = 1;
                        best_steps = {ValueStep{T, Op::Add, x, T - x, false}};
                    } else if (T <= pz.value_limit - x && safe_val(T + x)) {
                        best_cost = 1;
                        best_steps = {ValueStep{T, Op::Sub, T + x, x, false}};
                    } else if (x > T && safe_val(x - T)) {
                        best_cost = 1;
                        best_steps = {ValueStep{T, Op::Sub, x, x - T, false}};
                    } else if (x >= 2ULL && (T % x) == 0ULL && safe_val(T / x)) {
                        best_cost = 1;
                        best_steps = {ValueStep{T, Op::Mul, x, T / x, false}};
                    } else if (x >= 2ULL && static_cast<u128>(T) * x <= pz.value_limit && safe_val(T * x)) {
                        best_cost = 1;
                        best_steps = {ValueStep{T, Op::Div, T * x, x, false}};
                    } else if (T >= 2ULL && x > T && (x % T) == 0ULL && safe_val(x / T)) {
                        best_cost = 1;
                        best_steps = {ValueStep{T, Op::Div, x, x / T, false}};
                    }
                }

                // 2-op check: T = q*x +- r (with safe q, r)
                if (best_cost > 2 && x >= 2ULL && x < T) {
                    const uint64_t q0 = T / x;
                    const uint64_t r0 = T - q0 * x;
                    if (r0 > 0ULL && safe_val(q0) && safe_val(r0)) {
                        const uint64_t p0 = q0 * x;
                        best_cost = 2;
                        best_steps = {
                            ValueStep{p0, Op::Mul, q0, x, false},
                            ValueStep{T, Op::Add, p0, r0, false}
                        };
                    } else {
                        const uint64_t q1 = q0 + 1ULL;
                        const uint64_t r1 = x - r0;
                        if (r0 > 0ULL && static_cast<u128>(q1) * x <= pz.value_limit &&
                            safe_val(q1) && safe_val(r1)) {
                            const uint64_t p1 = q1 * x;
                            best_cost = 2;
                            best_steps = {
                                ValueStep{p1, Op::Mul, q1, x, false},
                                ValueStep{T, Op::Sub, p1, r1, false}
                            };
                        }
                    }
                }
            }

            if (best_cost < ec && !best_steps.empty()) {
                DagState next = dag.ruin_cluster(pz, single_mask);
                if (next.append_steps(pz, best_steps, 0, false) >= 0) {
                    next.prune_dead(pz, true);
                    if (next.all_targets_covered(pz) && next.num_ops() < dag.num_ops()) {
                        total_saved += (dag.num_ops() - next.num_ops());
                        dag = std::move(next);
                        any_change = true;
                        break;  // refresh metadata cleanly on next sweep
                    }
                }
            }
        }
        if (!any_change) break;
    }
    return total_saved;
}

// ============================================================================
// Helper: Rebuild a set of uncovered targets U incrementally onto `base_dag`
// ============================================================================

inline bool rebuild_targets_incremental(
    const PuzzleData& pz,
    const DagState& base_dag,
    const std::vector<uint64_t>& U_order,
    Pool& pool,
    DagState& out_dag,
    int max_extra_ops_cap = 256) {
    out_dag = base_dag;
    int added_total = 0;
    for (uint64_t t : U_order) {
        if (pool.contains(t)) continue;
        auto steps = pool.synth_target(t, std::min(32, max_extra_ops_cap - added_total + 8), 0);
        if (steps.empty()) steps = pool.synth_binary_fallback(t);
        const int added = out_dag.append_steps(pz, steps, 0, false);
        if (added < 0) return false;
        added_total += added;
        for (const auto& s : steps) pool.add_value(s.val);
        if (added_total > max_extra_ops_cap) return false;
    }
    out_dag.prune_dead(pz, true);
    if (!out_dag.all_targets_covered(pz)) return false;

    // Fast closing backward pass: earlier targets in U_order can now exploit intermediates
    // created by later targets in U_order!
    if (U_order.size() >= 2 && U_order.size() <= 6) {
        for (std::size_t i = 0; i + 1 < U_order.size(); ++i) {
            const uint64_t t = U_order[i];
            const int tid = pz.target_index(t);
            if (tid < 0) continue;
            TargetMask sm;
            sm.set(tid);
            int excl_cnt = 0;
            for (int u = out_dag.num_starts; u < out_dag.num_nodes(); ++u) {
                const auto& rm = out_dag.reach[static_cast<std::size_t>(u)];
                if (!rm.empty() && rm.is_subset_of(sm)) ++excl_cnt;
            }
            if (excl_cnt < 2) continue;
            DagState sub = out_dag.ruin_cluster(pz, sm);
            if (sub.target_node[static_cast<std::size_t>(tid)] >= 0) continue;
            pool.build_from_dag(pz, sub);
            auto new_steps = pool.synth_target(t, excl_cnt - 1, 0);
            if (!new_steps.empty() && static_cast<int>(new_steps.size()) < excl_cnt) {
                if (sub.append_steps(pz, new_steps, 0, false) >= 0) {
                    sub.prune_dead(pz, true);
                    if (sub.all_targets_covered(pz) && sub.num_ops() < out_dag.num_ops()) {
                        out_dag = std::move(sub);
                    }
                }
            }
        }
    }
    return out_dag.all_targets_covered(pz);
}

// ============================================================================
// Move M1: Shared-Hub Swap (reach = 2..14+)
// ============================================================================

inline bool propose_m1_shared_hub_swap(
    const PuzzleData& pz,
    const DagState& cur,
    const LiveEval& /*cur_eval*/,
    double temperature,
    FastRng& rng,
    MoveWorkspace& ws,
    DagState& cand_out) {
    const int N = cur.num_nodes();
    const int max_reach = (rng.next_int(100) < 85) ? 12 : 20;

    std::vector<int> hubs;
    hubs.reserve(static_cast<std::size_t>(N));
    for (int u = cur.num_starts; u < N; ++u) {
        const int rc = cur.reach_count[static_cast<std::size_t>(u)];
        if (rc >= 2 && rc <= max_reach) {
            hubs.push_back(u);
        }
    }
    if (hubs.empty()) {
        // Fallback: any shared node with reach >= 2
        for (int u = cur.num_starts; u < N; ++u) {
            if (cur.reach_count[static_cast<std::size_t>(u)] >= 2) hubs.push_back(u);
        }
        if (hubs.empty()) return false;
    }

    // Weighted selection: prefer moderate reach (2..6) and deeper/mid-DAG hubs
    int hub = hubs[static_cast<std::size_t>(rng.next_int(static_cast<int>(hubs.size())))];
    if (hubs.size() >= 4 && rng.next_int(100) < 70) {
        int best_h = hub;
        int best_w = -1;
        for (int k = 0; k < 4; ++k) {
            const int h = hubs[static_cast<std::size_t>(rng.next_int(static_cast<int>(hubs.size())))];
            const int rc = cur.reach_count[static_cast<std::size_t>(h)];
            const int w = (rc <= 6 ? 10 : 4) + cur.depth[static_cast<std::size_t>(h)];
            if (w > best_w) {
                best_w = w;
                best_h = h;
            }
        }
        hub = best_h;
    }

    const uint64_t old_hub_val = cur.nodes[static_cast<std::size_t>(hub)].val;
    const auto desc = cur.get_descendants_mask(hub);
    DagState kept = cur.extract_kept_subgraph(pz, desc, true);

    std::vector<uint64_t> U;
    for (int tid = 0; tid < pz.num_targets(); ++tid) {
        if (kept.target_node[static_cast<std::size_t>(tid)] < 0) {
            U.push_back(pz.unique_targets[static_cast<std::size_t>(tid)]);
        }
    }
    if (U.size() < 2) return false;

    ws.pool.build_from_dag(pz, kept);

    std::vector<int> base_costs(U.size(), 6);
    for (std::size_t i = 0; i < U.size(); ++i) {
        if (ws.pool.in_d1(U[i])) base_costs[i] = 1;
        else {
            ws.tmp_steps.clear();
            if (ws.pool.synth_cost2(U[i], ws.tmp_steps)) base_costs[i] = 2;
            else base_costs[i] = std::min(8, ws.pool.quick_cost_est(U[i]));
        }
    }

    auto bridges = find_joint_bridges(ws.pool, U, base_costs, old_hub_val, 6, true);

    // Also add up to 2 perturbed D1 candidates near old_hub_val or isqrt(U[0]) for diversity
    if (bridges.size() < 3 && ws.pool.sorted_vals.size() >= 4) {
        const std::size_t nV = ws.pool.sorted_vals.size();
        for (int tries = 0; tries < 8 && bridges.size() < 4; ++tries) {
            const uint64_t a = ws.pool.sorted_vals[static_cast<std::size_t>(rng.next_int(static_cast<int>(nV)))];
            const uint64_t b = ws.pool.sorted_vals[static_cast<std::size_t>(rng.next_int(static_cast<int>(nV)))];
            const Op op = static_cast<Op>(rng.next_int(3));  // +, -, *
            uint64_t h = 0ULL;
            if (!eval_op(op, a, b, pz.value_limit, h)) continue;
            if (h == old_hub_val || ws.pool.contains(h)) continue;
            BridgeCandidate bc;
            bc.val = h;
            bc.add_cost = 1;
            bc.steps = {ValueStep{h, op, a, b, false}};
            bridges.push_back(std::move(bc));
        }
    }

    if (bridges.empty()) return false;

    const int eval_cands = std::min<int>(3, static_cast<int>(bridges.size()));
    std::vector<DagState> trials;
    trials.reserve(static_cast<std::size_t>(eval_cands));

    const int op_slack = (cur.num_ops() - kept.num_ops()) + 10;

    for (int ci = 0; ci < eval_cands; ++ci) {
        if (ci > 0) ws.pool.build_from_dag(pz, kept);
        DagState seeded = kept;
        if (seeded.append_steps(pz, bridges[static_cast<std::size_t>(ci)].steps, 0, false) < 0) continue;
        for (const auto& st : bridges[static_cast<std::size_t>(ci)].steps) {
            ws.pool.add_value(st.val);
        }

        // Order U by (est_cost with new hub, value)
        std::vector<std::pair<int, uint64_t>> ord;
        ord.reserve(U.size());
        for (uint64_t t : U) {
            ord.emplace_back(ws.pool.quick_cost_est(t), t);
        }
        std::sort(ord.begin(), ord.end());
        std::vector<uint64_t> U_ord;
        U_ord.reserve(U.size());
        for (const auto& kv : ord) U_ord.push_back(kv.second);

        DagState trial;
        if (rebuild_targets_incremental(pz, seeded, U_ord, ws.pool, trial, op_slack)) {
            trials.push_back(std::move(trial));
        }
    }

    if (trials.empty()) return false;
    std::sort(trials.begin(), trials.end(), [](const DagState& a, const DagState& b) {
        return a.num_ops() < b.num_ops();
    });

    // Under warm SA temperature, occasionally pick the 2nd-best hub for structural exploration
    int pick = 0;
    if (trials.size() >= 2 && temperature > 0.35 &&
        trials[1].num_ops() <= trials[0].num_ops() + 2 && rng.next_int(5) == 0) {
        pick = 1;
    }
    cand_out = std::move(trials[static_cast<std::size_t>(pick)]);
    return true;
}

// ============================================================================
// Move M2: k-Target Cluster Ruin-and-Recreate (k = 2..6) + Hcub Joint Bridges
// ============================================================================

inline bool propose_m2_cluster_ruin_recreate(
    const PuzzleData& pz,
    const DagState& cur,
    const LiveEval& cur_eval,
    double temperature,
    FastRng& rng,
    MoveWorkspace& ws,
    DagState& cand_out) {
    const int nT = pz.num_targets();
    if (nT < 2) return false;

    // Select cluster size k in [2..6]
    static constexpr std::array<int, 10> k_weights{2, 2, 3, 3, 3, 4, 4, 5, 5, 6};
    const int k = std::min(nT, k_weights[static_cast<std::size_t>(rng.next_int(10))]);

    std::vector<int> cluster;
    cluster.reserve(static_cast<std::size_t>(k));
    const int strat = rng.next_int(100);

    if (strat < 35) {
        // S1: Shared-ancestor overlap
        const int t0 = rng.next_int(nT);
        cluster.push_back(t0);
        std::vector<std::pair<int, int>> ov;
        ov.reserve(static_cast<std::size_t>(nT));
        for (int t = 0; t < nT; ++t) {
            if (t == t0) continue;
            int shared = 0;
            for (int u = cur.num_starts; u < cur.num_nodes(); ++u) {
                const auto& rm = cur.reach[static_cast<std::size_t>(u)];
                if (rm.test(t0) && rm.test(t)) ++shared;
            }
            ov.emplace_back(shared * 8 + rng.next_int(7), t);
        }
        std::sort(ov.begin(), ov.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
        for (int i = 0; i < k - 1 && i < static_cast<int>(ov.size()); ++i) {
            cluster.push_back(ov[static_cast<std::size_t>(i)].second);
        }
    } else if (strat < 60) {
        // S2: High fractional attributed cost
        std::vector<std::pair<double, int>> cost_rank(static_cast<std::size_t>(nT));
        for (int t = 0; t < nT; ++t) cost_rank[static_cast<std::size_t>(t)] = {0.0, t};
        for (int u = cur.num_starts; u < cur.num_nodes(); ++u) {
            const int rc = cur.reach_count[static_cast<std::size_t>(u)];
            if (rc <= 0) continue;
            const double share = 1.0 / static_cast<double>(rc);
            const auto& rm = cur.reach[static_cast<std::size_t>(u)];
            for (int t = 0; t < nT; ++t) {
                if (rm.test(t)) cost_rank[static_cast<std::size_t>(t)].first += share;
            }
        }
        for (auto& kv : cost_rank) kv.first += rng.next_double() * 2.5;
        std::sort(cost_rank.begin(), cost_rank.end(),
                  [](const auto& a, const auto& b) { return a.first > b.first; });
        for (int i = 0; i < k; ++i) cluster.push_back(cost_rank[static_cast<std::size_t>(i)].second);
    } else if (strat < 85) {
        // S3: Nearby magnitudes / bit-bands (pz.unique_targets is already sorted ascending!)
        const int start = rng.next_int(std::max(1, nT - k + 1));
        for (int i = 0; i < k; ++i) cluster.push_back(start + i);
    } else {
        // S4: Peak-live bottleneck targets
        std::vector<std::pair<int, int>> pk_hits(static_cast<std::size_t>(nT));
        for (int t = 0; t < nT; ++t) pk_hits[static_cast<std::size_t>(t)] = {rng.next_int(3), t};
        if (!cur_eval.topo_order.empty() && cur_eval.peak_hi >= cur_eval.peak_lo) {
            const int M = static_cast<int>(cur_eval.topo_order.size());
            const int lo = std::max(0, cur_eval.peak_lo - 4);
            const int hi = std::min(M - 1, cur_eval.peak_hi + 4);
            for (int pos = lo; pos <= hi; ++pos) {
                const int u = cur_eval.topo_order[static_cast<std::size_t>(pos)];
                if (u >= cur.num_starts && u < cur.num_nodes()) {
                    const auto& rm = cur.reach[static_cast<std::size_t>(u)];
                    const int w = (cur.reach_count[static_cast<std::size_t>(u)] <= 4) ? 4 : 1;
                    for (int t = 0; t < nT; ++t) {
                        if (rm.test(t)) pk_hits[static_cast<std::size_t>(t)].first += w;
                    }
                }
            }
        }
        std::sort(pk_hits.begin(), pk_hits.end(),
                  [](const auto& a, const auto& b) { return a.first > b.first; });
        for (int i = 0; i < k; ++i) cluster.push_back(pk_hits[static_cast<std::size_t>(i)].second);
    }

    TargetMask cmask;
    for (int t : cluster) cmask.set(t);

    DagState kept = cur.ruin_cluster(pz, cmask);
    std::vector<uint64_t> U;
    U.reserve(static_cast<std::size_t>(k));
    for (int t : cluster) {
        if (kept.target_node[static_cast<std::size_t>(t)] < 0) {
            U.push_back(pz.unique_targets[static_cast<std::size_t>(t)]);
        }
    }
    if (U.empty()) return false;

    ws.pool.build_from_dag(pz, kept);

    // Phase 1: Hcub-style iterative joint bridge selection (up to 3 bridges)
    DagState bridged = kept;
    for (int round = 0; round < 3 && U.size() >= 2; ++round) {
        std::vector<int> base_costs(U.size(), 6);
        for (std::size_t i = 0; i < U.size(); ++i) {
            if (ws.pool.contains(U[i])) base_costs[i] = 0;
            else if (ws.pool.in_d1(U[i])) base_costs[i] = 1;
            else {
                ws.tmp_steps.clear();
                if (ws.pool.synth_cost2(U[i], ws.tmp_steps)) base_costs[i] = 2;
                else base_costs[i] = std::min(8, ws.pool.quick_cost_est(U[i]));
            }
        }

        auto bridges = find_joint_bridges(ws.pool, U, base_costs, 0ULL, 2, round < 2);
        if (bridges.empty()) break;
        const auto& b0 = bridges[0];
        const bool take = (b0.net_gain > 0) ||
                          (b0.net_gain == 0 && b0.hits >= 2 && temperature > 0.25 && rng.next_int(3) == 0);
        if (!take) break;
        if (bridged.append_steps(pz, b0.steps, 0, false) < 0) break;
        for (const auto& st : b0.steps) ws.pool.add_value(st.val);
    }

    const int freed = cur.num_ops() - kept.num_ops();
    const int op_cap = freed + 12;

    // Phase 2: Try 2 orderings of U (Order 0: ascending cost/value; Order 1: randomized)
    std::vector<uint64_t> ord0 = U;
    std::sort(ord0.begin(), ord0.end(), [&](uint64_t a, uint64_t b) {
        const int ca = ws.pool.quick_cost_est(a);
        const int cb = ws.pool.quick_cost_est(b);
        return (ca != cb) ? (ca < cb) : (a < b);
    });

    DagState best_trial;
    bool have_best = rebuild_targets_incremental(pz, bridged, ord0, ws.pool, best_trial, op_cap);

    if (U.size() >= 2 && (!have_best || best_trial.num_ops() >= cur.num_ops())) {
        std::vector<uint64_t> ord1 = U;
        for (std::size_t i = ord1.size(); i > 1; --i) {
            const std::size_t j = static_cast<std::size_t>(rng.next_int(static_cast<int>(i)));
            std::swap(ord1[i - 1], ord1[j]);
        }
        if (ord1 != ord0) {
            ws.pool.build_from_dag(pz, bridged);
            DagState trial1;
            if (rebuild_targets_incremental(pz, bridged, ord1, ws.pool, trial1, op_cap)) {
                if (!have_best || trial1.num_ops() < best_trial.num_ops()) {
                    best_trial = std::move(trial1);
                    have_best = true;
                }
            }
        }
    }

    if (!have_best) return false;
    cand_out = std::move(best_trial);
    return true;
}

// ============================================================================
// Move M3: Speculative High-Leverage Node Insertion / Perturbation
// Inserts 1-op or 2-op high-leverage anchor u with pin_ttl so SA can accept
// +1..+2 uphill and cascade -2..-4 ops on subsequent moves!
// ============================================================================

inline bool propose_m3_speculative_insert(
    const PuzzleData& pz,
    const DagState& cur,
    const LiveEval& /*cur_eval*/,
    double /*temperature*/,
    FastRng& rng,
    MoveWorkspace& ws,
    DagState& cand_out) {
    // Cap concurrent active pinned speculative nodes to keep DAG clean
    int active_pins = 0;
    for (int u = cur.num_starts; u < cur.num_nodes(); ++u) {
        if (cur.nodes[static_cast<std::size_t>(u)].pin_ttl > 0 &&
            cur.reach_count[static_cast<std::size_t>(u)] == 0) {
            ++active_pins;
        }
    }
    if (active_pins >= 3) return false;

    ws.pool.build_from_dag(pz, cur);
    const std::size_t nV = ws.pool.sorted_vals.size();
    const int nT = pz.num_targets();
    if (nV < 2 || nT < 2) return false;

    std::vector<ValueStep> best_insert;
    const int gen = rng.next_int(100);

    if (gen < 35) {
        // G1: Under-represented mid-range bit-band anchor
        const int lo_b = std::max(4, pz.max_target_bits / 4);
        const int hi_b = std::max(lo_b + 1, (pz.max_target_bits * 3) / 4);
        std::array<int, 65> hist{};
        for (uint64_t v : ws.pool.sorted_vals) {
            const int bl = bit_len(v);
            if (bl >= 0 && bl <= 64) ++hist[static_cast<std::size_t>(bl)];
        }
        int target_band = lo_b;
        int min_cnt = 1000000;
        for (int b = lo_b; b <= hi_b; ++b) {
            const int score = hist[static_cast<std::size_t>(b)] * 4 + rng.next_int(5);
            if (score < min_cnt) {
                min_cnt = score;
                target_band = b;
            }
        }

        // Sample 24 D1 candidates landing near target_band and score leverage across 8 random targets
        std::array<uint64_t, 8> t_samp{};
        const int ns = std::min(8, nT);
        for (int i = 0; i < ns; ++i) {
            t_samp[static_cast<std::size_t>(i)] =
                pz.unique_targets[static_cast<std::size_t>(rng.next_int(nT))];
        }

        int best_lev = -1;
        ValueStep best_st{};
        bool found = false;
        for (int tries = 0; tries < 40; ++tries) {
            const uint64_t a = ws.pool.sorted_vals[static_cast<std::size_t>(rng.next_int(static_cast<int>(nV)))];
            const uint64_t b = ws.pool.sorted_vals[static_cast<std::size_t>(rng.next_int(static_cast<int>(nV)))];
            const Op op = (rng.next_int(100) < 55) ? Op::Mul : ((rng.next_int(2) == 0) ? Op::Add : Op::Sub);
            uint64_t u = 0ULL;
            if (!eval_op(op, a, b, pz.value_limit, u)) continue;
            if (ws.pool.contains(u)) continue;
            const int bl = bit_len(u);
            if (std::abs(bl - target_band) > 5) continue;

            int lev = 0;
            for (int i = 0; i < ns; ++i) {
                const int c = ws.pool.est_cost_with_bridge(t_samp[static_cast<std::size_t>(i)], u, 5);
                lev += (5 - c);
            }
            if (!found || lev > best_lev) {
                best_lev = lev;
                best_st = ValueStep{u, op, a, b, false};
                found = true;
            }
        }
        if (found) best_insert = {best_st};
    } else if (gen < 65) {
        // G2: Exact quotient / remainder / divisor of an expensive target
        const int tid = rng.next_int(nT);
        const uint64_t T = pz.unique_targets[static_cast<std::size_t>(tid)];
        for (int tries = 0; tries < 24 && best_insert.empty(); ++tries) {
            const uint64_t v = ws.pool.sorted_vals[static_cast<std::size_t>(rng.next_int(static_cast<int>(nV)))];
            if (v < 2ULL || v >= T) continue;
            const uint64_t q = T / v;
            const uint64_t r = T % v;
            const std::array<uint64_t, 3> cands{q, q + 1ULL, r};
            for (uint64_t c : cands) {
                if (c < 2ULL || c > pz.value_limit || ws.pool.contains(c)) continue;
                ws.tmp_steps.clear();
                if (ws.pool.synth_cost1(c, ws.tmp_steps)) {
                    best_insert = ws.tmp_steps;
                    break;
                }
            }
        }
    } else if (gen < 85) {
        // G3: Target-pair bridge (|T_i - T_j|, T_i + T_j, gcd, (T_i+T_j)/2)
        for (int tries = 0; tries < 16 && best_insert.empty(); ++tries) {
            uint64_t a = pz.unique_targets[static_cast<std::size_t>(rng.next_int(nT))];
            uint64_t b = pz.unique_targets[static_cast<std::size_t>(rng.next_int(nT))];
            if (a == b) continue;
            if (a < b) std::swap(a, b);
            const std::array<uint64_t, 4> cands{
                a - b,
                (a <= pz.value_limit - b) ? (a + b) : 0ULL,
                gcd_u64(a, b),
                ((a + b) % 2ULL == 0ULL) ? ((a + b) / 2ULL) : 0ULL
            };
            for (uint64_t c : cands) {
                if (c < 2ULL || c > pz.value_limit || ws.pool.contains(c)) continue;
                ws.tmp_steps.clear();
                if (ws.pool.synth_cost1(c, ws.tmp_steps) || ws.pool.synth_cost2(c, ws.tmp_steps)) {
                    best_insert = ws.tmp_steps;
                    break;
                }
            }
        }
    } else {
        // G4: Multi-target Hcub bridge over 6 random targets
        std::vector<uint64_t> subU;
        const int m = std::min(6, nT);
        for (int i = 0; i < m; ++i) {
            subU.push_back(pz.unique_targets[static_cast<std::size_t>(rng.next_int(nT))]);
        }
        std::sort(subU.begin(), subU.end());
        subU.erase(std::unique(subU.begin(), subU.end()), subU.end());
        std::vector<int> bc(subU.size(), 5);
        auto bridges = find_joint_bridges(ws.pool, subU, bc, 0ULL, 2, true);
        if (!bridges.empty()) {
            best_insert = bridges[0].steps;
        }
    }

    if (best_insert.empty()) return false;

    cand_out = cur;
    const int added = cand_out.append_steps(pz, best_insert, /*pin_ttl=*/14, /*mark_spec=*/true);
    if (added <= 0) return false;

    std::vector<uint64_t> new_vals;
    new_vals.reserve(best_insert.size());
    for (const auto& s : best_insert) new_vals.push_back(s.val);

    // Opportunistically cash in immediate cascades (if any); otherwise keeps +1..+2 uphill move!
    opportunistic_cascade_rewire(pz, cand_out, new_vals);
    return cand_out.all_targets_covered(pz);
}

// ============================================================================
// Move M4: Multi-Order Target-Chain & Exact-Div Re-Splicing
//   4A: T_j = q*T_i +- r, T_j = T_i +- Delta, T_j = (T_i +- r)/q
//   4B: Exact-division scaling T_j = (T_j * b) / b (when T_j * b <= value_limit)
//   4C: Pairwise target-order flip (T_i <-> T_j)
// ============================================================================

inline bool propose_m4_target_chain_exact_div(
    const PuzzleData& pz,
    const DagState& cur,
    const LiveEval& /*cur_eval*/,
    double temperature,
    FastRng& rng,
    MoveWorkspace& ws,
    DagState& cand_out) {
    const int nT = pz.num_targets();
    if (nT < 2) return false;

    const int submode = rng.next_int(100);

    // 4D (20%): Direct Exact-D2 / Full-Range Bilinear 1-Target Cone Collapse
    if (submode >= 80) {
        const int tj = rng.next_int(nT);
        const uint64_t Tj = pz.unique_targets[static_cast<std::size_t>(tj)];
        TargetMask mask_j;
        mask_j.set(tj);
        DagState kept = cur.ruin_cluster(pz, mask_j);
        if (kept.target_node[static_cast<std::size_t>(tj)] < 0) {
            const int old_excl = cur.num_ops() - kept.num_ops();
            if (old_excl >= 2) {
                ws.pool.build_from_dag(pz, kept);
                const int cap = old_excl + (temperature > 0.30 ? 1 : 0);
                auto steps = ws.pool.synth_target(Tj, cap, 0);
                if (!steps.empty() && static_cast<int>(steps.size()) <= cap) {
                    DagState trial = kept;
                    if (trial.append_steps(pz, steps, 0, false) >= 0) {
                        trial.prune_dead(pz, true);
                        if (trial.all_targets_covered(pz)) {
                            cand_out = std::move(trial);
                            return true;
                        }
                    }
                }
            }
        }
        return false;
    }

    if (submode < 60) {
        // Pick target t_j biased toward non-zero exclusive cost
        int tj = rng.next_int(nT);
        for (int tries = 0; tries < 4; ++tries) {
            const int c = rng.next_int(nT);
            TargetMask cm;
            cm.set(c);
            int ec = 0;
            for (int u = cur.num_starts; u < cur.num_nodes(); ++u) {
                if (cur.reach[static_cast<std::size_t>(u)] == cm) ++ec;
            }
            if (ec >= 2) {
                tj = c;
                break;
            }
        }

        const uint64_t Tj = pz.unique_targets[static_cast<std::size_t>(tj)];
        TargetMask mask_j;
        mask_j.set(tj);
        DagState kept = cur.ruin_cluster(pz, mask_j);
        if (kept.target_node[static_cast<std::size_t>(tj)] >= 0) {
            // Tj is used as an intermediate by another target -> fall through to 4C pair swap!
        } else {
            ws.pool.build_from_dag(pz, kept);
            const int old_excl = cur.num_ops() - kept.num_ops();
            std::vector<ValueStep> best_steps;
            int best_cost = old_excl + (temperature > 0.25 ? 2 : 0);

            if (submode < 32) {
                // 4A: Affine Target-Chain through every surviving target T_i in kept!
                for (int ti = 0; ti < nT; ++ti) {
                    if (ti == tj || kept.target_node[static_cast<std::size_t>(ti)] < 0) continue;
                    const uint64_t Ti = pz.unique_targets[static_cast<std::size_t>(ti)];

                    // (1) T_j = T_i +- Delta
                    const uint64_t delta = (Tj > Ti) ? (Tj - Ti) : (Ti - Tj);
                    if (delta > 0ULL) {
                        bool found_delta = false;
                        if (ws.pool.contains(delta) && 1 <= best_cost) {
                            best_cost = 1;
                            best_steps = {ValueStep{Tj, (Tj > Ti) ? Op::Add : Op::Sub, Ti, delta, false}};
                            found_delta = true;
                        }
                        if (!found_delta && 2 <= best_cost) {
                            ws.tmp_steps.clear();
                            if (ws.pool.synth_cost1(delta, ws.tmp_steps)) {
                                ws.tmp_steps.push_back(ValueStep{Tj, (Tj > Ti) ? Op::Add : Op::Sub, Ti, delta, false});
                                best_cost = 2;
                                best_steps = ws.tmp_steps;
                                found_delta = true;
                            }
                        }
                        if (!found_delta && 3 <= best_cost) {
                            ws.tmp_steps.clear();
                            if (ws.pool.synth_cost2(delta, ws.tmp_steps)) {
                                ws.tmp_steps.push_back(ValueStep{Tj, (Tj > Ti) ? Op::Add : Op::Sub, Ti, delta, false});
                                best_cost = 3;
                                best_steps = ws.tmp_steps;
                            }
                        }
                    }

                    // (2) T_j = q * T_i +- r (when T_j > T_i)
                    if (Tj > Ti && Ti >= 2ULL && best_cost >= 2) {
                        const uint64_t q0 = Tj / Ti;
                        const uint64_t r0 = Tj - q0 * Ti;
                        for (int sign = 0; sign < 2; ++sign) {
                            const uint64_t q = (sign == 0) ? q0 : (q0 + 1ULL);
                            const uint64_t r = (sign == 0) ? r0 : (Ti - r0);
                            if (q < 2ULL || (sign == 1 && r0 == 0ULL)) continue;
                            if (static_cast<u128>(q) * Ti > pz.value_limit) continue;
                            const uint64_t P = q * Ti;

                            std::vector<ValueStep> qs;
                            if (!ws.pool.contains(q)) {
                                if (!ws.pool.synth_cost1(q, qs)) continue;
                            }
                            if (r == 0ULL) {
                                const int c = static_cast<int>(qs.size()) + 1;
                                if (c <= best_cost) {
                                    best_cost = c;
                                    best_steps = qs;
                                    best_steps.push_back(ValueStep{Tj, Op::Mul, q, Ti, false});
                                }
                                continue;
                            }
                            std::vector<ValueStep> rs;
                            if (!ws.pool.contains(r)) {
                                if (!ws.pool.synth_cost1(r, rs)) continue;
                            }
                            const int c = static_cast<int>(qs.size() + rs.size()) + (ws.pool.contains(P) ? 1 : 2);
                            if (c <= best_cost) {
                                best_cost = c;
                                best_steps = qs;
                                for (const auto& s : rs) best_steps.push_back(s);
                                if (!ws.pool.contains(P)) best_steps.push_back(ValueStep{P, Op::Mul, q, Ti, false});
                                best_steps.push_back(ValueStep{Tj, (sign == 0) ? Op::Add : Op::Sub, P, r, false});
                            }
                        }
                    }

                    // (3) Reverse exact-div target chain: T_j = (T_i +- r) / q
                    if (Ti > Tj && best_cost >= 2) {
                        const uint64_t q0 = Ti / Tj;
                        for (uint64_t q = std::max<uint64_t>(2ULL, (q0 > 1ULL ? q0 - 1ULL : 2ULL));
                             q <= q0 + 1ULL; ++q) {
                            if (static_cast<u128>(q) * Tj > pz.value_limit) continue;
                            const uint64_t X = q * Tj;
                            const uint64_t diff = (Ti > X) ? (Ti - X) : (X - Ti);
                            std::vector<ValueStep> qs;
                            if (!ws.pool.contains(q) && !ws.pool.synth_cost1(q, qs)) continue;
                            if (diff == 0ULL) {
                                const int c = static_cast<int>(qs.size()) + 1;
                                if (c <= best_cost) {
                                    best_cost = c;
                                    best_steps = qs;
                                    best_steps.push_back(ValueStep{Tj, Op::Div, Ti, q, false});
                                }
                            } else {
                                std::vector<ValueStep> ds;
                                if (!ws.pool.contains(diff) && !ws.pool.synth_cost1(diff, ds)) continue;
                                const int c = static_cast<int>(qs.size() + ds.size()) + 2;
                                if (c <= best_cost) {
                                    best_cost = c;
                                    best_steps = qs;
                                    for (const auto& s : ds) best_steps.push_back(s);
                                    best_steps.push_back(ValueStep{X, (X > Ti) ? Op::Add : Op::Sub, Ti, diff, false});
                                    best_steps.push_back(ValueStep{Tj, Op::Div, X, q, false});
                                }
                            }
                        }
                    }
                }
            } else {
                // 4B: Exact-Division Scaling T_j = (T_j * b) / b (when T_j * b <= value_limit)
                int checked = 0;
                for (uint64_t b : ws.pool.sorted_vals) {
                    if (b < 2ULL) continue;
                    if (static_cast<u128>(Tj) * b > pz.value_limit) break;
                    if (++checked > 64) break;
                    const uint64_t X = Tj * b;
                    ws.tmp_steps.clear();
                    if (ws.pool.contains(X)) {
                        if (1 <= best_cost) {
                            best_cost = 1;
                            best_steps = {ValueStep{Tj, Op::Div, X, b, false}};
                        }
                    } else if (2 <= best_cost && ws.pool.synth_cost1(X, ws.tmp_steps)) {
                        ws.tmp_steps.push_back(ValueStep{Tj, Op::Div, X, b, false});
                        best_cost = 2;
                        best_steps = ws.tmp_steps;
                    } else if (3 <= best_cost && ws.pool.synth_cost2(X, ws.tmp_steps)) {
                        ws.tmp_steps.push_back(ValueStep{Tj, Op::Div, X, b, false});
                        best_cost = 3;
                        best_steps = ws.tmp_steps;
                    } else if (4 <= best_cost && ws.pool.synth_cost3(X, ws.tmp_steps, false)) {
                        ws.tmp_steps.push_back(ValueStep{Tj, Op::Div, X, b, false});
                        best_cost = 4;
                        best_steps = ws.tmp_steps;
                    }
                }

                // Also test small D1(kept) multipliers b in [2..64]
                if (best_cost >= 3) {
                    for (uint64_t b = 2ULL; b <= 64ULL; ++b) {
                        if (static_cast<u128>(Tj) * b > pz.value_limit) break;
                        if (ws.pool.contains(b)) continue;
                        std::vector<ValueStep> bs;
                        if (!ws.pool.synth_cost1(b, bs)) continue;
                        const uint64_t X = Tj * b;
                        ws.tmp_steps.clear();
                        if (ws.pool.synth_cost1(X, ws.tmp_steps)) {
                            if (3 <= best_cost) {
                                best_cost = 3;
                                best_steps = bs;
                                for (const auto& s : ws.tmp_steps) best_steps.push_back(s);
                                best_steps.push_back(ValueStep{Tj, Op::Div, X, b, false});
                            }
                        } else if (4 <= best_cost && ws.pool.synth_cost2(X, ws.tmp_steps)) {
                            best_cost = 4;
                            best_steps = bs;
                            for (const auto& s : ws.tmp_steps) best_steps.push_back(s);
                            best_steps.push_back(ValueStep{Tj, Op::Div, X, b, false});
                        }
                    }
                }
            }

            if (!best_steps.empty()) {
                DagState trial = kept;
                if (trial.append_steps(pz, best_steps, 0, false) >= 0) {
                    trial.prune_dead(pz, true);
                    if (trial.all_targets_covered(pz)) {
                        cand_out = std::move(trial);
                        return true;
                    }
                }
            }
            return false;
        }
    }

    // 4C: Pairwise Target-Order Re-Splicing (T_i <-> T_j)
    int ti = rng.next_int(nT);
    int tj = (ti + 1 < nT && rng.next_int(100) < 60) ? (ti + 1) : rng.next_int(nT);
    if (ti == tj) tj = (ti + 1) % nT;

    TargetMask pmask;
    pmask.set(ti);
    pmask.set(tj);
    DagState kept = cur.ruin_cluster(pz, pmask);

    std::vector<uint64_t> U;
    if (kept.target_node[static_cast<std::size_t>(ti)] < 0) U.push_back(pz.unique_targets[static_cast<std::size_t>(ti)]);
    if (kept.target_node[static_cast<std::size_t>(tj)] < 0) U.push_back(pz.unique_targets[static_cast<std::size_t>(tj)]);
    if (U.size() < 2) return false;

    const int op_cap = (cur.num_ops() - kept.num_ops()) + 8;

    // Order A: U[0] then U[1]
    ws.pool.build_from_dag(pz, kept);
    DagState trA;
    const bool okA = rebuild_targets_incremental(pz, kept, {U[0], U[1]}, ws.pool, trA, op_cap);

    // Order B: U[1] then U[0]
    ws.pool.build_from_dag(pz, kept);
    DagState trB;
    const bool okB = rebuild_targets_incremental(pz, kept, {U[1], U[0]}, ws.pool, trB, op_cap);

    if (!okA && !okB) return false;
    if (okA && !okB) { cand_out = std::move(trA); return true; }
    if (!okA && okB) { cand_out = std::move(trB); return true; }
    cand_out = (trB.num_ops() < trA.num_ops() ||
                (trB.num_ops() == trA.num_ops() && rng.next_int(2) == 0))
                   ? std::move(trB)
                   : std::move(trA);
    return true;
}

}  // namespace dag_sa
