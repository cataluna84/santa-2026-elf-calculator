#pragma once

// Triwalk v10 — Move 20: Joint 2-Helper Pair-Collapse (2 -> 0 and 2 -> 1)
//
// Single-node quenching (1 -> 0) cannot unwind coupled pairs of weakly-shared helpers
// (h1, h2) with reference count rc = 2..4. Move 20 selects up to 300 co-occurring,
// shared-parent, or shared-target helper pairs (h1, h2), computes V_minus = V \ {h1, h2},
// runs exact Horn-SAT forward closure to identify the broken consumer set B (|B| <= 6),
// and tests if 0 or 1 single bridge value w in D1(V_reach) restores full target
// reachability (net -2 or -1 ops!).
//
// 100% clean-room C++20, zero external dependencies, strict ceiling & acyclicity safety.

#include "exact_d2_bilin.hpp"
#include "value_set.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cstdint>
#include <unordered_set>
#include <utility>
#include <vector>

namespace triwalk {

struct PairCollapseMove {
    std::vector<uint64_t> cand_V;
    uint64_t h1 = 0ULL;
    uint64_t h2 = 0ULL;
    uint64_t bridge_w = 0ULL;  // 0 for 2->0, >0 for 2->1
    int net_saving = 0;        // 2 for 2->0, 1 for 2->1 (before extra quench)
    int broken_size = 0;
};

struct PairCollapseTelemetry {
    uint64_t pairs_tested = 0;
    uint64_t hits_2to0 = 0;
    uint64_t hits_2to1 = 0;
};

struct PairCollapseOptions {
    int max_pairs = 300;
    int max_broken = 6;
    int max_returned = 4;
    double time_cap_ms = 45.0;
};

namespace pair_collapse_detail {

// Exact 1-op check: is `q` formable from `reach_vals` (using precomputed FastDiv64 in `reach_fdiv`)?
inline bool is_in_d1_exact(
    const PuzzleContext& ctx,
    uint64_t q,
    const std::vector<uint64_t>& reach_vals,
    const std::vector<FastDiv64>& reach_fdiv,
    const StampedU64Set& reach_set) noexcept {
    const uint64_t L = ctx.value_limit;
    if (q == 0ULL || q > L) return false;
    if (q == 1ULL && ctx.has_starts) return true;

    const std::size_t M = reach_vals.size();
    for (std::size_t i = 0; i < M; ++i) {
        const uint64_t x = reach_vals[i];
        if (x + x == q) return true;
        if (static_cast<u128>(x) * static_cast<u128>(x) == static_cast<u128>(q)) return true;
        if (x < q && reach_set.contains(q - x)) return true;
        if (q <= L - x && reach_set.contains(q + x)) return true;
        if (x > q && reach_set.contains(x - q)) return true;
        if (x >= 2ULL && x <= (q >> 1)) {
            uint64_t d = 0ULL;
            if (reach_fdiv[i].divides(q, d) && reach_set.contains(d)) return true;
        }
        if (x >= 2ULL && static_cast<u128>(q) * static_cast<u128>(x) <= static_cast<u128>(L)) {
            if (reach_set.contains(q * x)) return true;
        }
        if (q >= 2ULL && q <= (x >> 1) && (x % q) == 0ULL) {
            if (reach_set.contains(x / q)) return true;
        }
    }
    return false;
}

// Check if `q` is 1-op formable using at least one operand equal to `w` and the other in `reach_set U {w}`
inline bool is_formed_with_w(
    uint64_t q,
    uint64_t w,
    uint64_t L,
    const FastDiv64& fdw,
    const StampedU64Set& reach_set) noexcept {
    if (q == 0ULL || q > L || w == 0ULL || w > L) return false;
    if (w + w == q) return true;
    if (static_cast<u128>(w) * static_cast<u128>(w) == static_cast<u128>(q)) return true;
    if (w < q && reach_set.contains(q - w)) return true;
    if (q <= L - w && reach_set.contains(q + w)) return true;
    if (w > q && reach_set.contains(w - q)) return true;
    if (w >= 2ULL && w <= (q >> 1)) {
        uint64_t d = 0ULL;
        if (fdw.divides(q, d) && reach_set.contains(d)) return true;
    }
    if (w >= 2ULL && static_cast<u128>(q) * static_cast<u128>(w) <= static_cast<u128>(L)) {
        if (reach_set.contains(q * w)) return true;
    }
    if (q >= 2ULL && q <= (w >> 1) && (w % q) == 0ULL) {
        if (reach_set.contains(w / q)) return true;
    }
    return false;
}

}  // namespace pair_collapse_detail

inline std::vector<PairCollapseMove> find_pair_collapse_moves(
    const PuzzleContext& ctx,
    const ClosureDag& dag,
    ExactD2Index& ed2_full,
    ClosureScratch& sc,
    FastRng& rng,
    const PairCollapseOptions& opts = {},
    PairCollapseTelemetry* telem = nullptr) {
    std::vector<PairCollapseMove> moves;
    const int N = static_cast<int>(dag.vals.size());
    if (N < 6 || opts.max_pairs <= 0 || opts.max_returned <= 0) return moves;

    using Clock = std::chrono::steady_clock;
    const auto t_start = Clock::now();
    const double cap_ms = std::max(1.0, opts.time_cap_ms);
    auto timed_out = [&]() noexcept -> bool {
        return std::chrono::duration<double, std::milli>(Clock::now() - t_start).count() >= cap_ms;
    };

    // 1. Collect active nodes & map each helper to its reachable target bitmask (up to 128 targets)
    std::vector<int> helpers;
    helpers.reserve(static_cast<std::size_t>(N));
    std::vector<uint8_t> is_eligible(static_cast<std::size_t>(N), 0);

    for (int u = 0; u < N; ++u) {
        if (!dag.reached[static_cast<std::size_t>(u)]) continue;
        if (dag.is_start[static_cast<std::size_t>(u)] || dag.is_target[static_cast<std::size_t>(u)]) continue;
        const int rc = dag.consumer_count[static_cast<std::size_t>(u)];
        if (rc >= 1 && rc <= 4) {
            helpers.push_back(u);
            is_eligible[static_cast<std::size_t>(u)] = 1;
        }
    }
    if (helpers.size() < 2) return moves;

    // Reverse-topo target-dependency bitmasks for shared-target pair discovery
    std::vector<std::array<uint64_t, 2>> tgt_mask(static_cast<std::size_t>(N), {0ULL, 0ULL});
    int t_bit = 0;
    for (int u = 0; u < N; ++u) {
        if (dag.reached[static_cast<std::size_t>(u)] && dag.is_target[static_cast<std::size_t>(u)]) {
            const int b = t_bit & 127;
            tgt_mask[static_cast<std::size_t>(u)][static_cast<std::size_t>(b >> 6)] |= (1ULL << (b & 63));
            ++t_bit;
        }
    }
    for (int k = static_cast<int>(dag.topo_order.size()) - 1; k >= 0; --k) {
        const int u = dag.topo_order[static_cast<std::size_t>(k)];
        const auto m = tgt_mask[static_cast<std::size_t>(u)];
        if ((m[0] | m[1]) == 0ULL) continue;
        const int pa = dag.pred_a[static_cast<std::size_t>(u)];
        const int pb = dag.pred_b[static_cast<std::size_t>(u)];
        if (pa >= 0) {
            tgt_mask[static_cast<std::size_t>(pa)][0] |= m[0];
            tgt_mask[static_cast<std::size_t>(pa)][1] |= m[1];
        }
        if (pb >= 0 && pb != pa) {
            tgt_mask[static_cast<std::size_t>(pb)][0] |= m[0];
            tgt_mask[static_cast<std::size_t>(pb)][1] |= m[1];
        }
    }

    // 2. Generate candidate helper pairs (co-occurring, shared-parent, shared-target)
    struct CandPair {
        int u = -1;
        int v = -1;
        double score = 0.0;
    };
    std::vector<CandPair> cand_pairs;
    cand_pairs.reserve(512);
    std::unordered_set<uint64_t> seen_pairs;
    seen_pairs.reserve(1024);

    auto add_pair = [&](int a, int b, double bonus) {
        if (a < 0 || b < 0 || a == b) return;
        if (!is_eligible[static_cast<std::size_t>(a)] || !is_eligible[static_cast<std::size_t>(b)]) return;
        if (a > b) std::swap(a, b);
        const uint64_t key = (static_cast<uint64_t>(a) << 32) | static_cast<uint64_t>(b);
        if (!seen_pairs.insert(key).second) return;

        const int rca = dag.consumer_count[static_cast<std::size_t>(a)];
        const int rcb = dag.consumer_count[static_cast<std::size_t>(b)];
        const auto& ma = tgt_mask[static_cast<std::size_t>(a)];
        const auto& mb = tgt_mask[static_cast<std::size_t>(b)];
        const int shared_t = std::popcount(ma[0] & mb[0]) + std::popcount(ma[1] & mb[1]);
        const int union_t = std::popcount(ma[0] | mb[0]) + std::popcount(ma[1] | mb[1]);
        // Prioritize coupled weakly-shared pairs (rc = 2..4) with compact affected cone
        double sc_p = bonus + static_cast<double>(shared_t) * 2.4 - static_cast<double>(union_t) * 0.35;
        if (rca >= 2 && rca <= 4 && rcb >= 2 && rcb <= 4) sc_p += 3.0;
        else if (rca >= 2 || rcb >= 2) sc_p += 1.2;
        sc_p -= 0.25 * static_cast<double>(std::abs(dag.depth[static_cast<std::size_t>(a)] -
                                                    dag.depth[static_cast<std::size_t>(b)]));
        sc_p += rng.next_double() * 1.4;
        cand_pairs.push_back(CandPair{a, b, sc_p});
    };

    // (a) Direct parent-child and co-occurring consumer edges
    for (int u = 0; u < N; ++u) {
        if (!dag.reached[static_cast<std::size_t>(u)]) continue;
        const int pa = dag.pred_a[static_cast<std::size_t>(u)];
        const int pb = dag.pred_b[static_cast<std::size_t>(u)];
        if (pa >= 0 && pb >= 0 && pa != pb) {
            add_pair(pa, pb, 5.5);  // co-inputs to the same instruction!
        }
        if (is_eligible[static_cast<std::size_t>(u)]) {
            if (pa >= 0) add_pair(u, pa, 4.5);
            if (pb >= 0) add_pair(u, pb, 4.5);
        }
    }

    // (b) Shared-parent pairs (siblings in the DAG, including shared starting-value parents!)
    for (int p = 0; p < N; ++p) {
        if (!dag.reached[static_cast<std::size_t>(p)]) continue;
        const auto& ch = dag.children[static_cast<std::size_t>(p)];
        const int lim = std::min<int>(static_cast<int>(ch.size()), dag.is_start[static_cast<std::size_t>(p)] ? 16 : 12);
        const double p_bonus = dag.is_start[static_cast<std::size_t>(p)] ? 2.6 : 3.4;
        for (int i = 0; i < lim; ++i) {
            const int a = ch[static_cast<std::size_t>(i)];
            if (!is_eligible[static_cast<std::size_t>(a)]) continue;
            for (int j = i + 1; j < lim; ++j) {
                add_pair(a, ch[static_cast<std::size_t>(j)], p_bonus);
            }
        }
    }

    // (c) Weakly-shared helper pairs (rc = 2..4): shared-target AND disjoint-target cross-tree pairs
    {
        std::vector<int> shared_h;
        shared_h.reserve(helpers.size());
        for (int u : helpers) {
            if (dag.consumer_count[static_cast<std::size_t>(u)] >= 2) shared_h.push_back(u);
        }
        const int nh = static_cast<int>(shared_h.size());
        const bool allow_disjoint = (nh <= 48);
        for (int i = 0; i < nh; ++i) {
            const int a = shared_h[static_cast<std::size_t>(i)];
            const auto& ma = tgt_mask[static_cast<std::size_t>(a)];
            for (int j = i + 1; j < nh; ++j) {
                const int b = shared_h[static_cast<std::size_t>(j)];
                const auto& mb = tgt_mask[static_cast<std::size_t>(b)];
                if (((ma[0] & mb[0]) | (ma[1] & mb[1])) != 0ULL) {
                    add_pair(a, b, 2.2);
                } else if (allow_disjoint) {
                    add_pair(a, b, 1.0);
                }
            }
        }
    }

    if (cand_pairs.empty()) return moves;

    std::sort(cand_pairs.begin(), cand_pairs.end(), [](const CandPair& a, const CandPair& b) {
        return a.score > b.score;
    });
    const int n_try = std::min<int>(opts.max_pairs, static_cast<int>(cand_pairs.size()));

    // 3. Build ONE full D1(V) index on active values in `dag` (~1.2 ms) for 10ns bridge prefiltering!
    std::vector<uint64_t> active_V;
    active_V.reserve(static_cast<std::size_t>(N));
    for (int u = 0; u < N; ++u) {
        if (dag.reached[static_cast<std::size_t>(u)]) {
            active_V.push_back(dag.vals[static_cast<std::size_t>(u)]);
        }
    }
    ed2_full.build(ctx, active_V, 0ULL, 0ULL, 0, 0ULL, 0ULL);

    // Precompute FastDiv64 for every node in `dag` once
    std::vector<FastDiv64> dag_fdiv(static_cast<std::size_t>(N));
    for (int u = 0; u < N; ++u) {
        dag_fdiv[static_cast<std::size_t>(u)] = FastDiv64::make(dag.vals[static_cast<std::size_t>(u)]);
    }

    // Reusable per-pair scratch buffers
    std::vector<uint8_t> affected(static_cast<std::size_t>(N), 0);
    std::vector<int> dfs_stack;
    dfs_stack.reserve(static_cast<std::size_t>(N));
    std::vector<uint64_t> reach_vals;
    reach_vals.reserve(static_cast<std::size_t>(N));
    std::vector<FastDiv64> reach_fdiv;
    reach_fdiv.reserve(static_cast<std::size_t>(N));
    StampedU64Set reach_set;
    std::vector<int> unreached;
    unreached.reserve(32);
    std::vector<uint64_t> bridge_cands;
    bridge_cands.reserve(256);
    StampedU64Map w_cov;
    StampedU64Set sim_set;
    std::vector<uint64_t> sim_vals;
    sim_vals.reserve(16);
    std::vector<FastDiv64> sim_fdiv;
    sim_fdiv.reserve(16);
    std::unordered_set<uint64_t> emitted_hashes;

    const uint64_t L = ctx.value_limit;

    for (int pi = 0; pi < n_try; ++pi) {
        if ((pi & 7) == 7 && timed_out()) break;
        if (static_cast<int>(moves.size()) >= opts.max_returned) break;

        const int h1 = cand_pairs[static_cast<std::size_t>(pi)].u;
        const int h2 = cand_pairs[static_cast<std::size_t>(pi)].v;
        const uint64_t hv1 = dag.vals[static_cast<std::size_t>(h1)];
        const uint64_t hv2 = dag.vals[static_cast<std::size_t>(h2)];
        if (telem != nullptr) ++telem->pairs_tested;

        // 3a. Mark descendants of {h1, h2} via forward BFS/DFS
        std::fill(affected.begin(), affected.end(), 0);
        dfs_stack.clear();
        affected[static_cast<std::size_t>(h1)] = 1;
        affected[static_cast<std::size_t>(h2)] = 1;
        dfs_stack.push_back(h1);
        dfs_stack.push_back(h2);
        while (!dfs_stack.empty()) {
            const int u = dfs_stack.back();
            dfs_stack.pop_back();
            for (int c : dag.children[static_cast<std::size_t>(u)]) {
                if (!affected[static_cast<std::size_t>(c)]) {
                    affected[static_cast<std::size_t>(c)] = 1;
                    dfs_stack.push_back(c);
                }
            }
        }

        // 3b. Partition active nodes into guaranteed-reachable prefix `reach_vals` vs `unreached`
        reach_vals.clear();
        reach_fdiv.clear();
        reach_set.init(static_cast<std::size_t>(N) + 16);
        unreached.clear();
        for (int u = 0; u < N; ++u) {
            if (!dag.reached[static_cast<std::size_t>(u)]) continue;
            if (u == h1 || u == h2) continue;
            const uint64_t v = dag.vals[static_cast<std::size_t>(u)];
            if (!affected[static_cast<std::size_t>(u)] || dag.is_start[static_cast<std::size_t>(u)]) {
                if (reach_set.insert(v)) {
                    reach_vals.push_back(v);
                    reach_fdiv.push_back(dag_fdiv[static_cast<std::size_t>(u)]);
                }
            } else {
                unreached.push_back(u);
            }
        }

        // 3c. Exact incremental Horn-SAT forward closure on V_minus = V \ {h1, h2}
        bool progress = true;
        while (progress && !unreached.empty()) {
            progress = false;
            std::size_t write_i = 0;
            for (std::size_t ri = 0; ri < unreached.size(); ++ri) {
                const int u = unreached[ri];
                const uint64_t q = dag.vals[static_cast<std::size_t>(u)];
                if (reach_set.contains(q)) {
                    progress = true;
                    continue;
                }
                if (pair_collapse_detail::is_in_d1_exact(ctx, q, reach_vals, reach_fdiv, reach_set)) {
                    reach_set.insert(q);
                    reach_vals.push_back(q);
                    reach_fdiv.push_back(dag_fdiv[static_cast<std::size_t>(u)]);
                    progress = true;
                } else {
                    unreached[write_i++] = u;
                }
            }
            unreached.resize(write_i);
        }

        // Count unreached targets
        int unreached_targets = 0;
        for (int u : unreached) {
            if (dag.is_target[static_cast<std::size_t>(u)]) ++unreached_targets;
        }

        // Case A: 2 -> 0 exact pair collapse! (All targets already reached without {h1, h2}!)
        if (unreached_targets == 0) {
            std::vector<uint64_t> cand_V = reach_vals;
            if (quench_value_set(ctx, cand_V, sc, nullptr, false)) {
                const uint64_t zh = compute_zobrist(cand_V);
                if (emitted_hashes.insert(zh).second) {
                    if (telem != nullptr) ++telem->hits_2to0;
                    moves.push_back(PairCollapseMove{std::move(cand_V), hv1, hv2, 0ULL, 2, 0});
                }
            }
            continue;
        }

        // Filter broken consumer set B: require |B| <= max_broken
        if (unreached_targets > opts.max_broken) continue;
        std::vector<int> broken_anchors;
        if (static_cast<int>(unreached.size()) <= opts.max_broken) {
            broken_anchors = unreached;
        } else {
            // Too many unreached intermediates; try bridging the unreached targets directly!
            for (int u : unreached) {
                if (dag.is_target[static_cast<std::size_t>(u)]) broken_anchors.push_back(u);
            }
        }
        const int broken_sz = static_cast<int>(broken_anchors.size());
        if (broken_sz <= 0 || broken_sz > opts.max_broken) continue;

        // Sort broken anchors by topological depth ASC so direct broken children of {h1, h2} come first
        std::sort(broken_anchors.begin(), broken_anchors.end(), [&](int a, int b) {
            return dag.depth[static_cast<std::size_t>(a)] < dag.depth[static_cast<std::size_t>(b)];
        });

        // 3d. Generate candidate 1-op bridges w in Inv1(b, V_reach) \cap D1(V) across ALL broken anchors,
        //     ranking w by how many distinct broken anchors it bridges (2+ hits tested first!)
        bridge_cands.clear();
        w_cov.init(512);
        const std::size_t M = reach_vals.size();
        for (int ai = 0; ai < broken_sz; ++ai) {
            const int bu = broken_anchors[static_cast<std::size_t>(ai)];
            const uint64_t b = dag.vals[static_cast<std::size_t>(bu)];
            const FastDiv64& fdb = dag_fdiv[static_cast<std::size_t>(bu)];
            const uint64_t a_bit = 1ULL << static_cast<unsigned>(ai & 63);
            int added_this_anchor = 0;

            auto push_w = [&](uint64_t w) {
                if (w == 0ULL || w > L || w == hv1 || w == hv2) return;
                if (reach_set.contains(w)) return;
                if (!ed2_full.in_S1_fast(w)) return;  // O(1) 10ns Bloom+S1 exact superset filter!
                uint64_t prev = 0ULL;
                if (w_cov.find(w, prev)) {
                    if ((prev & a_bit) == 0ULL) w_cov.insert_or_assign(w, prev | a_bit);
                } else if (added_this_anchor < 96 && bridge_cands.size() < 320) {
                    w_cov.insert_or_assign(w, a_bit);
                    bridge_cands.push_back(w);
                    ++added_this_anchor;
                }
            };

            // Unary inverses: w + w = b, w * w = b
            if ((b & 1ULL) == 0ULL) push_w(b >> 1);
            if (((ExactD2Index::kQuadRes64Mask >> static_cast<unsigned>(b & 63ULL)) & 1ULL) != 0ULL) {
                const uint64_t sq = isqrt_u64(b);
                if (sq >= 2ULL && static_cast<u128>(sq) * static_cast<u128>(sq) == static_cast<u128>(b)) {
                    push_w(sq);
                }
            }

            // Binary inverses against every y in V_reach
            for (std::size_t i = 0; i < M; ++i) {
                const uint64_t y = reach_vals[i];
                if (y < b) {
                    push_w(b - y);
                    if (y >= 2ULL && y <= (b >> 1)) {
                        uint64_t q = 0ULL;
                        if (reach_fdiv[i].divides(b, q)) push_w(q);
                    }
                } else if (y > b) {
                    push_w(y - b);
                    if (b >= 2ULL && b <= (y >> 1)) {
                        uint64_t q = 0ULL;
                        if (fdb.divides(y, q)) push_w(q);
                    }
                }
                if (b <= L - y) push_w(b + y);
                if (y >= 2ULL && static_cast<u128>(b) * static_cast<u128>(y) <= static_cast<u128>(L)) {
                    push_w(b * y);
                }
            }
        }

        if (bridge_cands.empty()) continue;

        // Sort bridge candidates by multi-anchor coverage DESC so shared bridges are verified first
        std::sort(bridge_cands.begin(), bridge_cands.end(), [&](uint64_t a, uint64_t b) {
            uint64_t ma = 0ULL, mb = 0ULL;
            (void)w_cov.find(a, ma);
            (void)w_cov.find(b, mb);
            const int ca = std::popcount(ma);
            const int cb = std::popcount(mb);
            if (ca != cb) return ca > cb;
            return a < b;
        });

        // 3e. Verify each candidate w: exact w in D1(V_reach) + incremental closure over `unreached`
        bool pair_solved = false;
        for (uint64_t w : bridge_cands) {
            if (timed_out()) break;
            if (!pair_collapse_detail::is_in_d1_exact(ctx, w, reach_vals, reach_fdiv, reach_set)) {
                continue;
            }

            // Fast incremental closure starting from V_reach U {w} over `unreached`
            sim_vals.clear();
            sim_fdiv.clear();
            sim_set.init(static_cast<std::size_t>(unreached.size()) + 8);
            sim_set.insert(w);
            sim_vals.push_back(w);
            sim_fdiv.push_back(FastDiv64::make(w));

            std::vector<int> rem = unreached;
            int targets_still_missing = unreached_targets;
            bool sim_prog = true;
            std::size_t wave_start = 0;
            while (sim_prog && targets_still_missing > 0 && !rem.empty()) {
                sim_prog = false;
                const std::size_t wave_end = sim_vals.size();
                std::size_t wi = 0;
                for (std::size_t ri = 0; ri < rem.size(); ++ri) {
                    const int u = rem[ri];
                    const uint64_t q = dag.vals[static_cast<std::size_t>(u)];
                    bool hit = false;
                    // Test q against newly added wave values x_new combined with V_reach U sim_set
                    for (std::size_t ni = wave_start; ni < wave_end; ++ni) {
                        const uint64_t wn = sim_vals[ni];
                        if (pair_collapse_detail::is_formed_with_w(q, wn, L, sim_fdiv[ni], reach_set) ||
                            pair_collapse_detail::is_formed_with_w(q, wn, L, sim_fdiv[ni], sim_set)) {
                            hit = true;
                            break;
                        }
                    }
                    if (hit) {
                        if (sim_set.insert(q)) {
                            sim_vals.push_back(q);
                            sim_fdiv.push_back(dag_fdiv[static_cast<std::size_t>(u)]);
                        }
                        if (dag.is_target[static_cast<std::size_t>(u)]) --targets_still_missing;
                        sim_prog = true;
                    } else {
                        rem[wi++] = u;
                    }
                }
                rem.resize(wi);
                wave_start = wave_end;
            }

            if (targets_still_missing == 0) {
                std::vector<uint64_t> cand_V = reach_vals;
                cand_V.insert(cand_V.end(), sim_vals.begin(), sim_vals.end());
                if (quench_value_set(ctx, cand_V, sc, nullptr, false)) {
                    const int orig_ops = non_start_count(ctx, active_V);
                    const int new_ops = non_start_count(ctx, cand_V);
                    if (new_ops < orig_ops) {
                        const uint64_t zh = compute_zobrist(cand_V);
                        if (emitted_hashes.insert(zh).second) {
                            if (telem != nullptr) ++telem->hits_2to1;
                            moves.push_back(PairCollapseMove{
                                std::move(cand_V), hv1, hv2, w, orig_ops - new_ops, broken_sz
                            });
                            pair_solved = true;
                            break;
                        }
                    }
                }
            }
        }
        (void)pair_solved;
    }

    std::sort(moves.begin(), moves.end(), [](const PairCollapseMove& a, const PairCollapseMove& b) {
        if (a.net_saving != b.net_saving) return a.net_saving > b.net_saving;
        return a.broken_size < b.broken_size;
    });
    if (static_cast<int>(moves.size()) > opts.max_returned) {
        moves.resize(static_cast<std::size_t>(opts.max_returned));
    }
    return moves;
}

}  // namespace triwalk
