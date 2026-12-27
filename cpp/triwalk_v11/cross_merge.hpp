#pragma once

// Triwalk v4 — Move 8: Cross-Cone Private Intermediate Merging ("Birthday-Paradox Braider")
//
// Exploits cross-target collisions among private / low-fanout intermediates (typically
// 50..220 nodes spanning 12b..55b across different target cones):
//   8A/8B: Additive/subtractive bridges |v - u| in K U S1(K) U D2(K_core), u + v in K U S1(K)
//   8C:    Small-multiple & K-multiple affine bridges v = q*u +- r and exact-division lifts
//   8D:    Birthday-paradox 4-node affine parallelograms (v1 - u1 == v2 - u2, v1 + u1 == v2 + u2)
//   8E:    2-node common-parent merging: midpoint H = (u+v)/2, shared GCD g = gcd(u, v),
//          and shared-delta dual-cone collapse!
//
// Strictly guarantees acyclicity via exact bitset descendant/exclusive-cone masks and
// strict 1 <= val <= value_limit ceiling bounds using 128-bit arithmetic.

#include "factor_collapse.hpp"
#include "value_set.hpp"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

namespace triwalk {

struct CrossMergeCandidate {
    std::vector<uint64_t> cand_V;
    int net_saving = 0;      // freed_ops - added_ops (>= 1 for strict improvement, 0 for neutral)
    int topo_span = 0;       // lower = more register-friendly
    int kind = 0;            // 1=add/sub, 2=mul/div, 3=birthday-4node, 4=midpoint/gcd/dual
};

struct CrossMergeOptions {
    bool allow_neutral = false;        // also emit net_saving == 0 diverse merges
    bool enable_birthday_4node = true; // 4-node shared-diff / shared-sum collisions
    bool enable_dual_parent = true;    // 2-node midpoint & GCD common-parent merges
    bool enable_deep_probe = false;    // optional shifted-factor probe on top dual-parent pairs
    bool enable_d2_local = true;       // compact D2_local witness hash over top small/high-fanout core
    int max_returned = 10;
    int max_s1_entries = 150000;
};

namespace cm_detail {

struct BitRow {
    std::vector<uint64_t> w;

    void reset(std::size_t n_words) {
        w.assign(n_words, 0ULL);
    }
    void set(int idx) noexcept {
        w[static_cast<std::size_t>(idx) >> 6] |= (1ULL << (static_cast<unsigned>(idx) & 63U));
    }
    bool test(int idx) const noexcept {
        return ((w[static_cast<std::size_t>(idx) >> 6] >> (static_cast<unsigned>(idx) & 63U)) & 1ULL) != 0ULL;
    }
    void or_with(const BitRow& other) noexcept {
        for (std::size_t i = 0; i < w.size(); ++i) w[i] |= other.w[i];
    }
};

struct D2CrossRec {
    uint64_t s1_val = 0ULL;
    int idx_c = -1;
};

}  // namespace cm_detail

// Reusable scratch workspace for zero-allocation-churn CrossMerge calls
struct CrossMergeScratch {
    StampedU64Map K_map;       // val -> dag_idx
    StampedU64Map S1_map;      // val -> (uint64_t(idx_a) << 16) | uint64_t(idx_b)
    StampedU64Map D2_map;      // val -> index into d2_recs
    std::vector<cm_detail::D2CrossRec> d2_recs;
    StampedU64Map diff_tbl;    // (v - u) -> (uint64_t(idx_u) << 16) | uint64_t(idx_v)
    StampedU64Map sum_tbl;     // (v + u) -> (uint64_t(idx_u) << 16) | uint64_t(idx_v)
};

// Discover cross-cone intermediate merges on `cur_V` using its exact ClosureDag.
// Returns candidates sorted by (net_saving desc, topo_span asc).
inline std::vector<CrossMergeCandidate> find_cross_merge_candidates(
    const PuzzleContext& ctx,
    const ClosureDag& dag,
    CrossMergeScratch& cm_sc,
    const CrossMergeOptions& opts,
    FullDagFactorIndex* ff_opt = nullptr,
    FastRng* rng_opt = nullptr) {
    std::vector<CrossMergeCandidate> results;
    const int N = static_cast<int>(dag.vals.size());
    if (N < 6) return results;

    const uint64_t L = ctx.value_limit;
    const std::size_t n_words = (static_cast<std::size_t>(N) + 63ULL) >> 6;

    // 1. Topological position per node
    std::vector<int> topo_pos(static_cast<std::size_t>(N), N);
    for (std::size_t ti = 0; ti < dag.topo_order.size(); ++ti) {
        topo_pos[static_cast<std::size_t>(dag.topo_order[ti])] = static_cast<int>(ti);
    }

    // 2. Exact descendant bitsets desc_bits[u] (includes u itself) in reverse topological order
    std::vector<cm_detail::BitRow> desc_bits(static_cast<std::size_t>(N));
    for (int i = 0; i < N; ++i) {
        desc_bits[static_cast<std::size_t>(i)].reset(n_words);
        desc_bits[static_cast<std::size_t>(i)].set(i);
    }
    for (int k = static_cast<int>(dag.topo_order.size()) - 1; k >= 0; --k) {
        const int u = dag.topo_order[static_cast<std::size_t>(k)];
        auto& du = desc_bits[static_cast<std::size_t>(u)];
        for (int ch : dag.children[static_cast<std::size_t>(u)]) {
            du.or_with(desc_bits[static_cast<std::size_t>(ch)]);
        }
    }

    // 3. Identify candidate victim nodes (fanout <= 2 intermediates + targets) and compute exact E(v)
    //    and forbid(v) = E(v) U desc(v) bitsets.
    std::vector<int> cone_size(static_cast<std::size_t>(N), 0);
    std::vector<cm_detail::BitRow> e_bits(static_cast<std::size_t>(N));
    std::vector<cm_detail::BitRow> forbid_bits(static_cast<std::size_t>(N));
    std::vector<int> victims;
    victims.reserve(static_cast<std::size_t>(N));

    std::vector<uint8_t> in_c(static_cast<std::size_t>(N), 0);
    for (int v = 0; v < N; ++v) {
        if (!dag.reached[static_cast<std::size_t>(v)] || dag.is_start[static_cast<std::size_t>(v)]) continue;
        const bool is_tgt = dag.is_target[static_cast<std::size_t>(v)] != 0;
        const int cc = dag.consumer_count[static_cast<std::size_t>(v)];
        if (!is_tgt && (cc < 1 || cc > 2)) continue;

        std::fill(in_c.begin(), in_c.end(), 0);
        in_c[static_cast<std::size_t>(v)] = 1;
        int csz = 1;
        for (int k = static_cast<int>(dag.topo_order.size()) - 1; k >= 0; --k) {
            const int u = dag.topo_order[static_cast<std::size_t>(k)];
            if (u == v || dag.is_start[static_cast<std::size_t>(u)] || dag.is_target[static_cast<std::size_t>(u)]) {
                continue;
            }
            const auto& ch = dag.children[static_cast<std::size_t>(u)];
            if (ch.empty()) continue;
            bool all_in = true;
            for (int c : ch) {
                if (!in_c[static_cast<std::size_t>(c)]) {
                    all_in = false;
                    break;
                }
            }
            if (all_in) {
                in_c[static_cast<std::size_t>(u)] = 1;
                ++csz;
            }
        }
        cone_size[static_cast<std::size_t>(v)] = csz;
        if (csz >= 2) {
            e_bits[static_cast<std::size_t>(v)].reset(n_words);
            for (int i = 0; i < N; ++i) {
                if (in_c[static_cast<std::size_t>(i)]) {
                    e_bits[static_cast<std::size_t>(v)].set(i);
                }
            }
            forbid_bits[static_cast<std::size_t>(v)] = e_bits[static_cast<std::size_t>(v)];
            forbid_bits[static_cast<std::size_t>(v)].or_with(desc_bits[static_cast<std::size_t>(v)]);
            victims.push_back(v);
        }
    }
    if (victims.empty()) return results;

    // 4. Index K_map (val -> dag_idx) and S1_map (val -> packed (idx_a, idx_b))
    cm_sc.K_map.init(static_cast<std::size_t>(N) + 16);
    std::vector<int> src_nodes;
    src_nodes.reserve(static_cast<std::size_t>(N));
    for (int i = 0; i < N; ++i) {
        if (!dag.reached[static_cast<std::size_t>(i)]) continue;
        cm_sc.K_map.insert_or_assign(dag.vals[static_cast<std::size_t>(i)], static_cast<uint64_t>(i));
        src_nodes.push_back(i);
    }

    // Build S1_map in topological order so earlier/more persistent recipes win!
    std::vector<int> s1_src = dag.topo_order;
    if (s1_src.size() > 340) s1_src.resize(340);
    const std::size_t est_s1 = std::min<std::size_t>(
        static_cast<std::size_t>(opts.max_s1_entries),
        s1_src.size() * s1_src.size() + 64);
    cm_sc.S1_map.init(est_s1);

    auto try_add_s1 = [&](uint64_t val, int ia, int ib) {
        if (val == 0ULL || val > L) return;
        if (cm_sc.K_map.contains(val)) return;
        if (static_cast<int>(cm_sc.S1_map.count) >= opts.max_s1_entries) return;
        const uint64_t packed = (static_cast<uint64_t>(ia) << 16) | static_cast<uint64_t>(ib);
        cm_sc.S1_map.insert_if_absent(val, packed);
    };

    const std::size_t ns1 = s1_src.size();
    for (std::size_t i = 0; i < ns1; ++i) {
        const int ia = s1_src[i];
        const uint64_t x = dag.vals[static_cast<std::size_t>(ia)];
        if (x <= L - x) try_add_s1(x + x, ia, ia);
        if (static_cast<u128>(x) * static_cast<u128>(x) <= static_cast<u128>(L)) {
            try_add_s1(x * x, ia, ia);
        }
        for (std::size_t j = 0; j < i; ++j) {
            const int ib = s1_src[j];
            const uint64_t y = dag.vals[static_cast<std::size_t>(ib)];
            if (x <= L - y) try_add_s1(x + y, ia, ib);
            if (x > y) {
                try_add_s1(x - y, ia, ib);
                if (y > 1ULL && y <= (x >> 1) &&
                    std::countr_zero(y) <= std::countr_zero(x) && (x % y) == 0ULL) {
                    try_add_s1(x / y, ia, ib);
                }
            } else if (y > x) {
                try_add_s1(y - x, ib, ia);
                if (x > 1ULL && x <= (y >> 1) &&
                    std::countr_zero(x) <= std::countr_zero(y) && (y % x) == 0ULL) {
                    try_add_s1(y / x, ib, ia);
                }
            }
            const u128 p = static_cast<u128>(x) * static_cast<u128>(y);
            if (p <= static_cast<u128>(L)) try_add_s1(static_cast<uint64_t>(p), ia, ib);
        }
    }

    // 5. Build compact D2_local cache over top 48 small & high-fanout core nodes (<= 16,384 entries)
    cm_sc.d2_recs.clear();
    cm_sc.D2_map.init(16500);
    if (opts.enable_d2_local && opts.max_s1_entries > 0) {
        std::vector<int> core_idx;
        core_idx.reserve(52);
        std::vector<uint8_t> in_core(static_cast<std::size_t>(N), 0);
        auto add_core = [&](int idx) {
            if (core_idx.size() < 48 && !in_core[static_cast<std::size_t>(idx)]) {
                in_core[static_cast<std::size_t>(idx)] = 1;
                core_idx.push_back(idx);
            }
        };
        for (int i = 0; i < N; ++i) {
            if (dag.is_start[static_cast<std::size_t>(i)]) add_core(i);
        }
        // Include smallest reached values (great additive/multiplicative constants!)
        std::vector<int> by_val;
        by_val.reserve(static_cast<std::size_t>(N));
        for (int i = 0; i < N; ++i) {
            if (dag.reached[static_cast<std::size_t>(i)] && !dag.is_start[static_cast<std::size_t>(i)]) {
                by_val.push_back(i);
            }
        }
        std::sort(by_val.begin(), by_val.end(), [&](int a, int b) {
            return dag.vals[static_cast<std::size_t>(a)] < dag.vals[static_cast<std::size_t>(b)];
        });
        for (std::size_t i = 0; i < std::min<std::size_t>(16, by_val.size()); ++i) {
            if (dag.vals[static_cast<std::size_t>(by_val[i])] <= 4096ULL) add_core(by_val[i]);
        }
        std::vector<std::pair<int, int>> ranked;
        ranked.reserve(static_cast<std::size_t>(N));
        for (int i = 0; i < N; ++i) {
            if (dag.is_start[static_cast<std::size_t>(i)] || dag.is_target[static_cast<std::size_t>(i)]) continue;
            int score = dag.consumer_count[static_cast<std::size_t>(i)] * 16 - topo_pos[static_cast<std::size_t>(i)];
            ranked.push_back({score, i});
        }
        std::sort(ranked.begin(), ranked.end(), [](const auto& a, const auto& b) {
            return a.first > b.first;
        });
        for (const auto& r : ranked) {
            if (core_idx.size() >= 48) break;
            add_core(r.second);
        }

        // Collect small S1 values formed from core_idx
        std::vector<uint64_t> core_s1;
        core_s1.reserve(1024);
        StampedU64Set cs1_seen;
        cs1_seen.init(1500);
        auto push_cs1 = [&](uint64_t val, int ia, int ib) {
            if (val == 0ULL || val > L || cm_sc.K_map.contains(val)) return;
            const uint64_t packed = (static_cast<uint64_t>(ia) << 16) | static_cast<uint64_t>(ib);
            cm_sc.S1_map.insert_if_absent(val, packed);
            if (cs1_seen.insert(val)) core_s1.push_back(val);
        };
        for (std::size_t i = 0; i < core_idx.size(); ++i) {
            const int ia = core_idx[i];
            const uint64_t x = dag.vals[static_cast<std::size_t>(ia)];
            if (x <= L - x) push_cs1(x + x, ia, ia);
            if (static_cast<u128>(x) * static_cast<u128>(x) <= static_cast<u128>(L)) push_cs1(x * x, ia, ia);
            for (std::size_t j = 0; j < i; ++j) {
                const int ib = core_idx[j];
                const uint64_t y = dag.vals[static_cast<std::size_t>(ib)];
                if (x <= L - y) push_cs1(x + y, ia, ib);
                if (x > y) push_cs1(x - y, ia, ib);
                else if (y > x) push_cs1(y - x, ib, ia);
                const u128 p = static_cast<u128>(x) * static_cast<u128>(y);
                if (p <= static_cast<u128>(L)) push_cs1(static_cast<uint64_t>(p), ia, ib);
            }
        }
        // Keep top 96 smallest + 48 largest core_s1 to build D2_map (~10k entries max)
        std::sort(core_s1.begin(), core_s1.end());
        std::vector<uint64_t> d2_seeds;
        d2_seeds.reserve(160);
        const std::size_t n_sm = std::min<std::size_t>(96, core_s1.size());
        for (std::size_t i = 0; i < n_sm; ++i) d2_seeds.push_back(core_s1[i]);
        if (core_s1.size() > n_sm) {
            const std::size_t stride = std::max<std::size_t>(1, (core_s1.size() - n_sm) / 48);
            for (std::size_t i = n_sm; i < core_s1.size() && d2_seeds.size() < 150; i += stride) {
                d2_seeds.push_back(core_s1[i]);
            }
        }

        auto try_add_d2 = [&](uint64_t val, uint64_t s1_v, int ic) {
            if (val == 0ULL || val > L) return;
            if (cm_sc.K_map.contains(val) || cm_sc.S1_map.contains(val)) return;
            if (cm_sc.d2_recs.size() >= 16384) return;
            if (cm_sc.D2_map.insert_if_absent(val, static_cast<uint64_t>(cm_sc.d2_recs.size()))) {
                cm_sc.d2_recs.push_back(cm_detail::D2CrossRec{s1_v, ic});
            }
        };
        for (uint64_t s1v : d2_seeds) {
            if (cm_sc.d2_recs.size() >= 16384) break;
            if (s1v <= L - s1v) try_add_d2(s1v + s1v, s1v, -1);
            if (static_cast<u128>(s1v) * static_cast<u128>(s1v) <= static_cast<u128>(L)) {
                try_add_d2(s1v * s1v, s1v, -1);
            }
            const int tz_s1 = std::countr_zero(s1v);
            for (int ic : core_idx) {
                if (cm_sc.d2_recs.size() >= 16384) break;
                const uint64_t y = dag.vals[static_cast<std::size_t>(ic)];
                if (s1v <= L - y) try_add_d2(s1v + y, s1v, ic);
                if (s1v > y) try_add_d2(s1v - y, s1v, ic);
                else if (y > s1v) try_add_d2(y - s1v, s1v, ic);
                const u128 p = static_cast<u128>(s1v) * static_cast<u128>(y);
                if (p <= static_cast<u128>(L)) try_add_d2(static_cast<uint64_t>(p), s1v, ic);
                if (y >= 2ULL && y <= (s1v >> 1) && std::countr_zero(y) <= tz_s1 && (s1v % y) == 0ULL) {
                    try_add_d2(s1v / y, s1v, ic);
                } else if (s1v >= 2ULL && s1v <= (y >> 1) && tz_s1 <= std::countr_zero(y) && (y % s1v) == 0ULL) {
                    try_add_d2(y / s1v, s1v, ic);
                }
            }
        }
    }

    // Helper: check if val is safe in K, S1, or D2 relative to a forbid bitset
    auto lookup_K_safe = [&](uint64_t val, const cm_detail::BitRow& fb) -> bool {
        uint64_t idx = 0;
        if (!cm_sc.K_map.find(val, idx)) return false;
        return !fb.test(static_cast<int>(idx));
    };
    auto lookup_S1_safe = [&](uint64_t val, const cm_detail::BitRow& fb) -> bool {
        uint64_t packed = 0;
        if (!cm_sc.S1_map.find(val, packed)) return false;
        const int ia = static_cast<int>(packed >> 16);
        const int ib = static_cast<int>(packed & 0xFFFFULL);
        return !fb.test(ia) && !fb.test(ib);
    };
    auto lookup_D2_safe = [&](uint64_t val, const cm_detail::BitRow& fb, uint64_t& out_s1) -> bool {
        uint64_t ridx = 0;
        if (!cm_sc.D2_map.find(val, ridx)) return false;
        const auto& rec = cm_sc.d2_recs[static_cast<std::size_t>(ridx)];
        if (rec.idx_c >= 0 && fb.test(rec.idx_c)) return false;
        if (!lookup_S1_safe(rec.s1_val, fb)) return false;
        out_s1 = rec.s1_val;
        return true;
    };

    // Candidate collector with deduplication by Zobrist hash
    std::unordered_set<uint64_t> seen_cand_hash;
    const int min_saving = opts.allow_neutral ? 0 : 1;

    auto emit_single_victim = [&](int v_idx, const std::vector<uint64_t>& added,
                                  int saving, int span, int kind) {
        if (saving < min_saving) return;
        // Build cand_V = (dag.vals \ E(v_idx)) U added
        std::vector<uint64_t> cv;
        cv.reserve(static_cast<std::size_t>(N) + added.size());
        const auto& ev = e_bits[static_cast<std::size_t>(v_idx)];
        for (int i = 0; i < N; ++i) {
            if (!ev.test(i)) cv.push_back(dag.vals[static_cast<std::size_t>(i)]);
        }
        for (uint64_t av : added) {
            if (av == 0ULL || av > L) return;
            cv.push_back(av);
        }
        std::sort(cv.begin(), cv.end());
        cv.erase(std::unique(cv.begin(), cv.end()), cv.end());
        const int exact_saving = N - static_cast<int>(cv.size());
        if (exact_saving < min_saving) return;
        const uint64_t zh = compute_zobrist(cv);
        if (!seen_cand_hash.insert(zh).second) return;
        results.push_back(CrossMergeCandidate{std::move(cv), exact_saving, span, kind});
    };

    // Sort src_nodes by value ascending for fast scans
    std::sort(src_nodes.begin(), src_nodes.end(), [&](int a, int b) {
        return dag.vals[static_cast<std::size_t>(a)] < dag.vals[static_cast<std::size_t>(b)];
    });
    std::sort(victims.begin(), victims.end(), [&](int a, int b) {
        return dag.vals[static_cast<std::size_t>(a)] < dag.vals[static_cast<std::size_t>(b)];
    });

    // =========================================================================
    // SCAN 1 (Patterns 8A, 8B, 8C): Pairwise Cross-Cone Additive, Subtractive,
    // Small-Multiple & Exact-Division Bridges (u in src_nodes -> v in victims)
    // =========================================================================
    for (int v_idx : victims) {
        const uint64_t v = dag.vals[static_cast<std::size_t>(v_idx)];
        const int c_v = cone_size[static_cast<std::size_t>(v_idx)];
        const auto& fb = forbid_bits[static_cast<std::size_t>(v_idx)];
        const int tv_pos = topo_pos[static_cast<std::size_t>(v_idx)];

        int best_v_saving = min_saving - 1;
        int best_v_span = std::numeric_limits<int>::max();
        std::vector<uint64_t> best_v_added;
        int best_v_kind = 0;

        auto consider_v = [&](const std::vector<uint64_t>& added, int span, int kind) {
            const int sav = c_v - static_cast<int>(added.size());
            if (sav < min_saving) return;
            if (sav > best_v_saving || (sav == best_v_saving && span < best_v_span)) {
                best_v_saving = sav;
                best_v_span = span;
                best_v_added = added;
                best_v_kind = kind;
            }
        };

        for (int u_idx : src_nodes) {
            if (u_idx == v_idx || fb.test(u_idx)) continue;
            const uint64_t u = dag.vals[static_cast<std::size_t>(u_idx)];
            if (u == 0ULL) continue;
            const int span = std::abs(tv_pos - topo_pos[static_cast<std::size_t>(u_idx)]);

            // --- 8A/8B: |v - u| in K U S1 U D2 ---
            const uint64_t diff = (v > u) ? (v - u) : (u - v);
            if (diff > 0ULL) {
                if (lookup_K_safe(diff, fb)) {
                    consider_v({v}, span, 1);
                } else if (c_v - 2 >= best_v_saving && lookup_S1_safe(diff, fb)) {
                    consider_v({diff, v}, span, 1);
                } else if (c_v - 3 >= best_v_saving) {
                    uint64_t s1_p = 0ULL;
                    if (lookup_D2_safe(diff, fb, s1_p)) {
                        consider_v({s1_p, diff, v}, span, 1);
                    }
                }
            }

            // --- 8A/8B: u + v in K U S1 U D2 (v = s - u) ---
            if (u <= L - v) {
                const uint64_t sum = u + v;
                if (lookup_K_safe(sum, fb)) {
                    consider_v({v}, span, 1);
                } else if (c_v - 2 >= best_v_saving && lookup_S1_safe(sum, fb)) {
                    consider_v({sum, v}, span, 1);
                } else if (c_v - 3 >= best_v_saving) {
                    uint64_t s1_p = 0ULL;
                    if (lookup_D2_safe(sum, fb, s1_p)) {
                        consider_v({s1_p, sum, v}, span, 1);
                    }
                }
            }

            // --- 8C: Multiplicative v ~= q * u +- rem (u < v, u >= 2) with D2_local ---
            if (u >= 2ULL && u < v) {
                const uint64_t q0 = v / u;
                const uint64_t qs[2] = {q0, q0 + 1ULL};
                for (int qi = 0; qi < 2; ++qi) {
                    const uint64_t q = qs[qi];
                    if (q < 2ULL) continue;
                    const u128 p128 = static_cast<u128>(q) * static_cast<u128>(u);
                    if (p128 > static_cast<u128>(L)) continue;
                    const uint64_t prod = static_cast<uint64_t>(p128);
                    const uint64_t rem = (v >= prod) ? (v - prod) : (prod - v);

                    // Determine cheapest way to realize `prod = q * u`
                    bool q_ok = false;
                    std::vector<uint64_t> q_prefix;
                    if (q == 2ULL) {
                        q_ok = true;  // u + u needs no q!
                    } else if (lookup_K_safe(q, fb)) {
                        q_ok = true;
                    } else if ((q == 3ULL || q == 4ULL) && u <= L - u) {
                        // 2*u = u + u; then 3*u = 2*u + u or 4*u = 2*u + 2*u
                        q_ok = true;
                        if (!lookup_K_safe(u + u, fb)) q_prefix.push_back(u + u);
                    } else if (lookup_S1_safe(q, fb)) {
                        q_ok = true;
                        q_prefix.push_back(q);
                    } else if (c_v >= 4) {
                        uint64_t q_s1p = 0ULL;
                        if (lookup_D2_safe(q, fb, q_s1p)) {
                            q_ok = true;
                            q_prefix.push_back(q_s1p);
                            q_prefix.push_back(q);
                        }
                    }
                    if (!q_ok) continue;

                    if (rem == 0ULL) {
                        std::vector<uint64_t> add = q_prefix;
                        add.push_back(v);
                        consider_v(add, span, 2);
                    } else if (lookup_K_safe(rem, fb)) {
                        std::vector<uint64_t> add = q_prefix;
                        add.push_back(prod);
                        add.push_back(v);
                        consider_v(add, span, 2);
                    } else if (c_v - (static_cast<int>(q_prefix.size()) + 3) >= best_v_saving &&
                               lookup_S1_safe(rem, fb)) {
                        std::vector<uint64_t> add = q_prefix;
                        add.push_back(prod);
                        add.push_back(rem);
                        add.push_back(v);
                        consider_v(add, span, 2);
                    } else if (c_v - (static_cast<int>(q_prefix.size()) + 4) >= best_v_saving) {
                        uint64_t r_s1p = 0ULL;
                        if (lookup_D2_safe(rem, fb, r_s1p)) {
                            std::vector<uint64_t> add = q_prefix;
                            add.push_back(prod);
                            add.push_back(r_s1p);
                            add.push_back(rem);
                            add.push_back(v);
                            consider_v(add, span, 2);
                        }
                    }
                }
            }
            // --- 8C-div: Exact division lift v = (u +- rem) / q (u > v, v >= 2) ---
            else if (v >= 2ULL && u > v) {
                if ((u % v) == 0ULL) {
                    const uint64_t q = u / v;
                    if (q >= 2ULL) {
                        if (lookup_K_safe(q, fb)) {
                            consider_v({v}, span, 2);
                        } else if (c_v - 2 >= best_v_saving && lookup_S1_safe(q, fb)) {
                            consider_v({q, v}, span, 2);
                        }
                    }
                } else {
                    const uint64_t q0 = u / v;
                    const uint64_t qs[2] = {q0, q0 + 1ULL};
                    for (int qi = 0; qi < 2; ++qi) {
                        const uint64_t q = qs[qi];
                        if (q < 2ULL) continue;
                        const bool q_in_k = lookup_K_safe(q, fb);
                        const bool q_in_s1 = (!q_in_k && c_v >= 4) ? lookup_S1_safe(q, fb) : false;
                        if (!q_in_k && !q_in_s1) continue;
                        const u128 p128 = static_cast<u128>(q) * static_cast<u128>(v);
                        if (p128 > static_cast<u128>(L)) continue;
                        const uint64_t prod = static_cast<uint64_t>(p128);
                        const uint64_t rem = (u >= prod) ? (u - prod) : (prod - u);
                        if (rem == 0ULL) continue;

                        if (q_in_k) {
                            if (lookup_K_safe(rem, fb)) {
                                consider_v({prod, v}, span, 2);
                            } else if (c_v - 3 >= best_v_saving && lookup_S1_safe(rem, fb)) {
                                consider_v({rem, prod, v}, span, 2);
                            }
                        } else if (q_in_s1 && lookup_K_safe(rem, fb) && c_v - 3 >= best_v_saving) {
                            consider_v({q, prod, v}, span, 2);
                        }
                    }
                }
            }
        }

        if (!best_v_added.empty() && best_v_saving >= min_saving) {
            emit_single_victim(v_idx, best_v_added, best_v_saving, best_v_span, best_v_kind);
        }
    }

    // =========================================================================
    // SCAN 2 (Pattern 8D): Birthday-Paradox 4-Node Affine Parallelograms
    //   v1 - u1 == v2 - u2   OR   v1 + u1 == v2 + u2
    // Synthesizes the shared delta/sum d in 1 op from pair 1, then derives
    // victim in pair 2 in 1 op (2 ops total!), collapsing any cone with c >= 3!
    // =========================================================================
    if (opts.enable_birthday_4node) {
        std::vector<int> b_nodes;
        b_nodes.reserve(220);
        // Always include all victims with c >= 3 first, then fill with remaining non-trivial nodes
        std::vector<uint8_t> in_b(static_cast<std::size_t>(N), 0);
        for (int vi : victims) {
            if (cone_size[static_cast<std::size_t>(vi)] >= 3 && dag.vals[static_cast<std::size_t>(vi)] >= 2ULL) {
                b_nodes.push_back(vi);
                in_b[static_cast<std::size_t>(vi)] = 1;
            }
        }
        for (int si : src_nodes) {
            if (b_nodes.size() >= 210) break;
            if (!in_b[static_cast<std::size_t>(si)] && dag.vals[static_cast<std::size_t>(si)] >= 2ULL) {
                b_nodes.push_back(si);
                in_b[static_cast<std::size_t>(si)] = 1;
            }
        }
        std::sort(b_nodes.begin(), b_nodes.end(), [&](int a, int b) {
            return dag.vals[static_cast<std::size_t>(a)] < dag.vals[static_cast<std::size_t>(b)];
        });

        const std::size_t nb = b_nodes.size();
        const std::size_t n_pairs = nb * (nb > 0 ? nb - 1 : 0) / 2;
        if (n_pairs >= 4 && n_pairs <= 26000) {
            cm_sc.diff_tbl.init(n_pairs + 64);
            cm_sc.sum_tbl.init(n_pairs + 64);

            auto try_4node_collapse = [&](int vic, int partner, int d1, int d2, uint64_t bridge_val) {
                const int cv = cone_size[static_cast<std::size_t>(vic)];
                if (cv < 3) return;
                if (vic == partner || vic == d1 || vic == d2) return;
                const auto& fb = forbid_bits[static_cast<std::size_t>(vic)];
                if (fb.test(partner) || fb.test(d1) || fb.test(d2)) return;
                const int span = std::max({
                    std::abs(topo_pos[static_cast<std::size_t>(vic)] - topo_pos[static_cast<std::size_t>(partner)]),
                    std::abs(topo_pos[static_cast<std::size_t>(vic)] - topo_pos[static_cast<std::size_t>(d1)]),
                    std::abs(topo_pos[static_cast<std::size_t>(vic)] - topo_pos[static_cast<std::size_t>(d2)])
                });
                emit_single_victim(vic, {bridge_val, dag.vals[static_cast<std::size_t>(vic)]}, cv - 2, span, 3);
            };

            for (std::size_t i = 0; i < nb; ++i) {
                const int iu = b_nodes[i];
                const uint64_t vu = dag.vals[static_cast<std::size_t>(iu)];
                for (std::size_t j = i + 1; j < nb; ++j) {
                    const int iv = b_nodes[j];
                    const uint64_t vv = dag.vals[static_cast<std::size_t>(iv)];
                    const uint64_t pack_cur = (static_cast<uint64_t>(iu) << 16) | static_cast<uint64_t>(iv);

                    // Shared difference: vv - vu
                    const uint64_t d = vv - vu;
                    uint64_t prev_p = 0ULL;
                    if (cm_sc.diff_tbl.find(d, prev_p)) {
                        const int p1 = static_cast<int>(prev_p >> 16);
                        const int p2 = static_cast<int>(prev_p & 0xFFFFULL);
                        try_4node_collapse(iv, iu, p1, p2, d);
                        try_4node_collapse(iu, iv, p1, p2, d);
                        try_4node_collapse(p2, p1, iu, iv, d);
                        try_4node_collapse(p1, p2, iu, iv, d);
                    } else {
                        cm_sc.diff_tbl.insert_if_absent(d, pack_cur);
                    }

                    // Shared sum: vu + vv <= L
                    if (vu <= L - vv) {
                        const uint64_t s = vu + vv;
                        if (cm_sc.sum_tbl.find(s, prev_p)) {
                            const int p1 = static_cast<int>(prev_p >> 16);
                            const int p2 = static_cast<int>(prev_p & 0xFFFFULL);
                            try_4node_collapse(iv, iu, p1, p2, s);
                            try_4node_collapse(iu, iv, p1, p2, s);
                            try_4node_collapse(p2, p1, iu, iv, s);
                            try_4node_collapse(p1, p2, iu, iv, s);
                        } else {
                            cm_sc.sum_tbl.insert_if_absent(s, pack_cur);
                        }
                    }
                }
            }
        }
    }

    // =========================================================================
    // SCAN 3 (Pattern 8E): 2-Node Common-Parent Merging
    //   - Midpoint H = (u + v) / 2  => u = H - delta, v = H + delta
    //   - Shared GCD g = gcd(u, v)  => u = g * a,     v = g * b
    //   - Shared-delta dual-cone collapse (with optional shifted-factor probe!)
    // =========================================================================
    if (opts.enable_dual_parent && victims.size() >= 2) {
        auto compute_dual_cone = [&](int u_idx, int v_idx,
                                     cm_detail::BitRow& out_euv,
                                     cm_detail::BitRow& out_fb) -> int {
            std::fill(in_c.begin(), in_c.end(), 0);
            in_c[static_cast<std::size_t>(u_idx)] = 1;
            in_c[static_cast<std::size_t>(v_idx)] = 1;
            int csz = 2;
            for (int k = static_cast<int>(dag.topo_order.size()) - 1; k >= 0; --k) {
                const int w = dag.topo_order[static_cast<std::size_t>(k)];
                if (w == u_idx || w == v_idx ||
                    dag.is_start[static_cast<std::size_t>(w)] ||
                    dag.is_target[static_cast<std::size_t>(w)]) continue;
                const auto& ch = dag.children[static_cast<std::size_t>(w)];
                if (ch.empty()) continue;
                bool all_in = true;
                for (int c : ch) {
                    if (!in_c[static_cast<std::size_t>(c)]) { all_in = false; break; }
                }
                if (all_in) {
                    in_c[static_cast<std::size_t>(w)] = 1;
                    ++csz;
                }
            }
            out_euv.reset(n_words);
            for (int i = 0; i < N; ++i) {
                if (in_c[static_cast<std::size_t>(i)]) out_euv.set(i);
            }
            out_fb = out_euv;
            out_fb.or_with(desc_bits[static_cast<std::size_t>(u_idx)]);
            out_fb.or_with(desc_bits[static_cast<std::size_t>(v_idx)]);
            return csz;
        };

        auto emit_dual_victim = [&](const cm_detail::BitRow& euv,
                                    const std::vector<uint64_t>& added,
                                    int saving, int span) {
            if (saving < min_saving) return;
            std::vector<uint64_t> cv;
            cv.reserve(static_cast<std::size_t>(N) + added.size());
            for (int i = 0; i < N; ++i) {
                if (!euv.test(i)) cv.push_back(dag.vals[static_cast<std::size_t>(i)]);
            }
            for (uint64_t av : added) {
                if (av == 0ULL || av > L) return;
                cv.push_back(av);
            }
            std::sort(cv.begin(), cv.end());
            cv.erase(std::unique(cv.begin(), cv.end()), cv.end());
            const int exact_saving = N - static_cast<int>(cv.size());
            if (exact_saving < min_saving) return;
            const uint64_t zh = compute_zobrist(cv);
            if (!seen_cand_hash.insert(zh).second) return;
            results.push_back(CrossMergeCandidate{std::move(cv), exact_saving, span, 4});
        };

        // Helper: find cheap derivation (cost 0..2) of x outside fb
        auto cheap_from_fb = [&](uint64_t x, const cm_detail::BitRow& fb,
                                 std::vector<uint64_t>& out_add, int max_c) -> int {
            out_add.clear();
            if (x == 0ULL || x > L || max_c < 0) return -1;
            if (lookup_K_safe(x, fb)) return 0;
            if (max_c >= 1 && lookup_S1_safe(x, fb)) {
                out_add.push_back(x);
                return 1;
            }
            if (max_c >= 2) {
                uint64_t s1p = 0ULL;
                if (lookup_D2_safe(x, fb, s1p)) {
                    out_add.push_back(s1p);
                    out_add.push_back(x);
                    return 2;
                }
            }
            return -1;
        };

        // Collect pairs: (a) nearby sorted victims (window 14) + (b) top 28 highest-cost victims all-pairs
        std::vector<std::pair<int, int>> dual_pairs;
        dual_pairs.reserve(1600);
        const std::size_t nv = victims.size();
        for (std::size_t i = 0; i < nv; ++i) {
            const std::size_t j_end = std::min(nv, i + 15);
            for (std::size_t j = i + 1; j < j_end; ++j) {
                dual_pairs.emplace_back(victims[i], victims[j]);
            }
        }
        std::vector<int> hi_vic = victims;
        std::sort(hi_vic.begin(), hi_vic.end(), [&](int a, int b) {
            return cone_size[static_cast<std::size_t>(a)] > cone_size[static_cast<std::size_t>(b)];
        });
        if (hi_vic.size() > 28) hi_vic.resize(28);
        for (std::size_t i = 0; i < hi_vic.size(); ++i) {
            for (std::size_t j = i + 1; j < hi_vic.size(); ++j) {
                int a = hi_vic[i], b = hi_vic[j];
                if (dag.vals[static_cast<std::size_t>(a)] > dag.vals[static_cast<std::size_t>(b)]) std::swap(a, b);
                dual_pairs.emplace_back(a, b);
            }
        }
        std::sort(dual_pairs.begin(), dual_pairs.end());
        dual_pairs.erase(std::unique(dual_pairs.begin(), dual_pairs.end()), dual_pairs.end());

        int deep_probes = 0;
        cm_detail::BitRow euv, fb_uv;
        std::vector<uint64_t> a1, a2, a3;

        for (const auto& pr : dual_pairs) {
            const int ui = pr.first;
            const int vi = pr.second;
            // Must be in independent cones (neither is descendant of the other)
            if (desc_bits[static_cast<std::size_t>(ui)].test(vi) ||
                desc_bits[static_cast<std::size_t>(vi)].test(ui)) continue;

            const uint64_t u = dag.vals[static_cast<std::size_t>(ui)];
            const uint64_t v = dag.vals[static_cast<std::size_t>(vi)];
            if (u >= v) continue;
            const int c_est = cone_size[static_cast<std::size_t>(ui)] + cone_size[static_cast<std::size_t>(vi)];
            if (c_est < 4) continue;
            const int span = std::abs(topo_pos[static_cast<std::size_t>(vi)] - topo_pos[static_cast<std::size_t>(ui)]);

            // --- 3a. Midpoint H = (u + v) / 2 when u and v have same parity ---
            if (((u ^ v) & 1ULL) == 0ULL) {
                const uint64_t half_d = (v - u) >> 1;
                const uint64_t H = u + half_d;
                if (half_d > 0ULL && H <= L &&
                    (cm_sc.K_map.contains(half_d) || cm_sc.S1_map.contains(half_d)) &&
                    (cm_sc.K_map.contains(H) || cm_sc.S1_map.contains(H) || cm_sc.D2_map.contains(H))) {
                    const int c_uv = compute_dual_cone(ui, vi, euv, fb_uv);
                    const int cd = cheap_from_fb(half_d, fb_uv, a1, 1);
                    if (cd >= 0) {
                        const int ch = cheap_from_fb(H, fb_uv, a2, std::min(2, c_uv - cd - 2 - min_saving));
                        if (ch >= 0) {
                            std::vector<uint64_t> added = a2;
                            added.insert(added.end(), a1.begin(), a1.end());
                            added.push_back(u);
                            added.push_back(v);
                            const int tot = static_cast<int>(added.size());
                            if (c_uv - tot >= min_saving) {
                                emit_dual_victim(euv, added, c_uv - tot, span);
                            }
                        }
                    }
                }
            }

            // --- 3b. Shared GCD g = gcd(u, v) >= 4 ---
            const uint64_t g = gcd_u64(u, v);
            if (g >= 4ULL && g < u) {
                const uint64_t a = u / g;
                const uint64_t b = v / g;
                const bool g_fast = cm_sc.K_map.contains(g) || cm_sc.S1_map.contains(g) || cm_sc.D2_map.contains(g);
                const bool a_fast = cm_sc.K_map.contains(a) || cm_sc.S1_map.contains(a);
                const bool b_fast = cm_sc.K_map.contains(b) || cm_sc.S1_map.contains(b);
                if (g_fast && a_fast && b_fast) {
                    const int c_uv = compute_dual_cone(ui, vi, euv, fb_uv);
                    const int cg = cheap_from_fb(g, fb_uv, a1, 2);
                    const int ca = cheap_from_fb(a, fb_uv, a2, 1);
                    const int cb = cheap_from_fb(b, fb_uv, a3, 1);
                    if (cg >= 0 && ca >= 0 && cb >= 0) {
                        std::vector<uint64_t> added = a1;
                        added.insert(added.end(), a2.begin(), a2.end());
                        added.insert(added.end(), a3.begin(), a3.end());
                        added.push_back(u);
                        added.push_back(v);
                        const int tot = static_cast<int>(added.size());
                        if (c_uv - tot >= min_saving) {
                            emit_dual_victim(euv, added, c_uv - tot, span);
                        }
                    }
                }
            }

            // --- 3c. Optional Deep Shifted-Factor Probe on high-cost shared-delta/midpoint pairs ---
            if (opts.enable_deep_probe && ff_opt != nullptr && rng_opt != nullptr &&
                deep_probes < 4 && c_est >= 6) {
                const uint64_t d = v - u;
                const bool d_cheap = cm_sc.K_map.contains(d) || cm_sc.S1_map.contains(d) || cm_sc.D2_map.contains(d);
                if (d_cheap) {
                    const int c_uv = compute_dual_cone(ui, vi, euv, fb_uv);
                    const int cd = cheap_from_fb(d, fb_uv, a1, 2);
                    const int u_bud = c_uv - cd - 1 - std::max(1, min_saving);
                    if (cd >= 0 && u_bud >= 2 && u_bud <= 5) {
                        ++deep_probes;
                        std::vector<uint64_t> K_safe;
                        K_safe.reserve(static_cast<std::size_t>(N));
                        for (int i = 0; i < N; ++i) {
                            if (!fb_uv.test(i)) K_safe.push_back(dag.vals[static_cast<std::size_t>(i)]);
                        }
                        ff_opt->build(ctx, K_safe, nullptr, true);
                        ShiftedFactorOptions sfo;
                        sfo.max_shifts = 20;
                        sfo.max_div_lifts = 2;
                        sfo.max_div_shifts = 4;
                        sfo.max_s1_shifts = 2;
                        sfo.enable_three_factor = true;
                        sfo.enable_two_level = false;
                        sfo.rho_r_cap = (1ULL << 13);
                        sfo.max_returned = 1;
                        auto sc_u = ff_opt->solve_shifted_factor(u, u_bud, sfo, *rng_opt, nullptr);
                        if (!sc_u.empty()) {
                            std::vector<uint64_t> added = sc_u[0].added;
                            added.insert(added.end(), a1.begin(), a1.end());
                            added.push_back(v);
                            const int sav = c_uv - static_cast<int>(added.size());
                            if (sav >= min_saving) emit_dual_victim(euv, added, sav, span);
                        }
                    }
                }
            }
        }
    }

    // Sort candidates: highest net saving first, then lowest topo_span (register-friendly!)
    std::sort(results.begin(), results.end(), [](const CrossMergeCandidate& a, const CrossMergeCandidate& b) {
        if (a.net_saving != b.net_saving) return a.net_saving > b.net_saving;
        if (a.topo_span != b.topo_span) return a.topo_span < b.topo_span;
        return a.cand_V.size() < b.cand_V.size();
    });
    if (static_cast<int>(results.size()) > opts.max_returned) {
        results.resize(static_cast<std::size_t>(opts.max_returned));
    }
    return results;
}

}  // namespace triwalk
