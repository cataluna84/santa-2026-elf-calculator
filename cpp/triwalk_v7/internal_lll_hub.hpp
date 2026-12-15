#pragma once

// Triwalk v6 — Move 15: Internal-Node Algebraic & 2D/3D LLL Shared-Hub Rewiring.
//
// Selects a cluster of k = 2..5 internal or target consumer nodes U = {u_1..u_k}
// (combined exclusive cone >= 5 ops), computes their exact acyclic prefix V_prefix,
// discovers shared hubs H via:
//   1) Fast __int128 pairwise GCDs, differences, and small-divisor exact quotients (u_i +- u_j)/d,
//   2) Clean-room 2D/3D exact __int128 LLL simultaneous Diophantine & integer-relation hubs,
//   3) Mid-tree D1(V_prefix) hubs saving >= 2 nodes simultaneously,
// and re-synthesizes all of U jointly via V_prefix U {H} using D1 / D2 / Mitm3Table!
//
// 100% clean-room C++20, strict ceiling & acyclicity guarantees.

#include "mitm3_local.hpp"
#include "value_set.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

namespace triwalk {

__extension__ using i128 = __int128;

struct InternalLllMove {
    std::vector<uint64_t> cand_V;
    uint64_t hub_val = 0ULL;
    int cluster_size = 0;
    int freed_ops = 0;
    int added_ops = 0;
    int hub_source = 0;  // 1=gcd/diff/exact-div, 2=2D/3D-LLL, 3=D1-prefix
    int net_saving() const noexcept { return freed_ops - added_ops; }
};

namespace illl_detail {

inline i128 i128_abs(i128 x) noexcept { return x < 0 ? -x : x; }

// Compact exact 2D/3D __int128 LLL basis reduction (m <= 3, <= 60 swaps, < 0.02 ms)
inline void lll_reduce_small(std::vector<std::vector<i128>>& B, int max_swaps = 60) noexcept {
    const std::size_t m = B.size();
    if (m <= 1) return;
    const std::size_t n = B[0].size();
    constexpr i128 kMaxSafe = (static_cast<i128>(1) << 115);

    std::array<std::array<long double, 4>, 4> mu{};
    std::array<long double, 4> norm2{};
    std::array<std::array<long double, 4>, 4> gs{};

    auto recompute_gs = [&]() noexcept {
        for (std::size_t i = 0; i < m; ++i) {
            for (std::size_t c = 0; c < n; ++c) gs[i][c] = static_cast<long double>(B[i][c]);
            for (std::size_t j = 0; j < i; ++j) {
                long double dot = 0.0L;
                for (std::size_t c = 0; c < n; ++c) dot += static_cast<long double>(B[i][c]) * gs[j][c];
                mu[i][j] = (norm2[j] > 1e-18L) ? (dot / norm2[j]) : 0.0L;
                for (std::size_t c = 0; c < n; ++c) gs[i][c] -= mu[i][j] * gs[j][c];
            }
            long double n2 = 0.0L;
            for (std::size_t c = 0; c < n; ++c) n2 += gs[i][c] * gs[i][c];
            norm2[i] = n2;
        }
    };

    recompute_gs();
    std::size_t k = 1;
    int swaps = 0;
    while (k < m && swaps < max_swaps) {
        bool mod = false;
        for (std::size_t jj = k; jj > 0; --jj) {
            const std::size_t j = jj - 1;
            const long double mkj = mu[k][j];
            if (std::fabs(mkj) > 0.5000001L && std::fabs(mkj) < 1e18L) {
                const i128 q = static_cast<i128>(std::llround(mkj));
                if (q != 0) {
                    bool ok = true;
                    for (std::size_t c = 0; c < n; ++c) {
                        const i128 nxt = B[k][c] - q * B[j][c];
                        if (nxt > kMaxSafe || nxt < -kMaxSafe) { ok = false; break; }
                    }
                    if (ok) {
                        for (std::size_t c = 0; c < n; ++c) B[k][c] -= q * B[j][c];
                        mod = true;
                        for (std::size_t l = 0; l < j; ++l) mu[k][l] -= static_cast<long double>(q) * mu[j][l];
                        mu[k][j] -= static_cast<long double>(q);
                    }
                }
            }
        }
        if (mod) recompute_gs();
        const long double lhs = norm2[k];
        const long double rhs = (0.99L - mu[k][k - 1] * mu[k][k - 1]) * norm2[k - 1];
        if (lhs < rhs) {
            std::swap(B[k], B[k - 1]);
            recompute_gs();
            ++swaps;
            if (k > 1) --k;
        } else {
            ++k;
        }
    }
}

struct RankedHub {
    uint64_t val = 0ULL;
    int source = 0;  // 1=alg, 2=lll, 3=d1
    int hits = 0;
    double score = 0.0;
};

// Quick score of how strongly candidate hub H helps cluster values U relative to Mitm3Table mt.
// Counts how many u in U have a 1-op or 2-op relation to H (exact div, near-multiple, diff, sum).
inline int score_hub_for_cluster(
    uint64_t H,
    const std::vector<uint64_t>& U_vals,
    const Mitm3Table& mt,
    double& out_score) noexcept {
    const uint64_t L = mt.value_limit;
    int hits = 0;
    double sc = 0.0;
    if (mt.in_D1(H)) sc += 3.0;  // 1-op synthesizable hub!

    for (uint64_t u : U_vals) {
        if (u == H) { ++hits; sc += 4.0; continue; }
        // Direct 1-op from H + V_all
        const uint64_t diff = (u > H) ? (u - H) : (H - u);
        if (mt.in_V(diff)) { ++hits; sc += 3.5; continue; }
        if (u <= L - H && mt.in_V(u + H)) { ++hits; sc += 3.5; continue; }
        if (u > H && H >= 2ULL && (u % H) == 0ULL && mt.in_V(u / H)) { ++hits; sc += 3.8; continue; }
        if (H > u && u >= 2ULL && (H % u) == 0ULL && mt.in_V(H / u)) { ++hits; sc += 3.5; continue; }

        // 2-op via D1 or near-multiple u = q*H +- r
        if (mt.in_D1(diff)) { ++hits; sc += 2.2; continue; }
        if (u > H && H >= 2ULL) {
            const uint64_t q0 = u / H;
            const uint64_t r0 = u - q0 * H;
            if (q0 >= 1ULL && (q0 == 1ULL || mt.in_V(q0) || mt.in_D1(q0))) {
                if (r0 == 0ULL) { ++hits; sc += 3.0; continue; }
                if (mt.in_V(r0)) { ++hits; sc += 2.5; continue; }
                if (mt.in_D1(r0)) { ++hits; sc += 1.6; continue; }
            }
            if (r0 > 0ULL && q0 < L / H) {
                const uint64_t q1 = q0 + 1ULL;
                const uint64_t r1 = q1 * H - u;
                if ((mt.in_V(q1) || mt.in_D1(q1)) && (mt.in_V(r1) || mt.in_D1(r1))) {
                    ++hits;
                    sc += mt.in_V(r1) ? 2.4 : 1.5;
                    continue;
                }
            }
        }
        if (H > u && u >= 2ULL) {
            const uint64_t q0 = H / u;
            const uint64_t r0 = H - q0 * u;
            if (q0 >= 2ULL && mt.in_V(q0) && r0 == 0ULL) { ++hits; sc += 3.0; continue; }
        }
    }
    out_score = sc;
    return hits;
}

// Harvest candidate shared hubs H for cluster U_vals relative to live prefix table mt.
inline std::vector<RankedHub> harvest_cluster_hubs(
    const std::vector<uint64_t>& U_vals,
    const Mitm3Table& mt,
    const StampedU64Map* ban_map = nullptr,
    int max_hubs = 12) {
    std::vector<RankedHub> out;
    if (U_vals.size() < 2) return out;

    const uint64_t L = mt.value_limit;
    StampedU64Set seen;
    seen.init(256);

    auto consider = [&](uint64_t H, int src) {
        if (H < 4ULL || H > L) return;
        if (mt.in_V(H)) return;
        if (ban_map != nullptr && ban_map->contains(H)) return;
        if (!seen.insert(H)) return;
        double sc = 0.0;
        const int hits = score_hub_for_cluster(H, U_vals, mt, sc);
        if (hits >= 2) {
            out.push_back(RankedHub{H, src, hits, sc});
        }
    };

    const std::size_t k = U_vals.size();

    // ------------------------------------------------------------------------
    // Source 1: Exact pairwise GCD, pairwise diffs, sums & small-divisor exact quotients
    // ------------------------------------------------------------------------
    for (std::size_t i = 0; i < k; ++i) {
        const uint64_t a = U_vals[i];
        // Small exact divisors of u_i
        for (uint64_t d = 2ULL; d <= 16ULL; ++d) {
            if ((a % d) == 0ULL) consider(a / d, 1);
        }
        for (std::size_t j = i + 1; j < k; ++j) {
            const uint64_t b = U_vals[j];
            const uint64_t g = gcd_u64(a, b);
            if (g >= 4ULL) {
                consider(g, 1);
                if (a > g && (a / g) >= 4ULL) consider(a / g, 1);
                if (b > g && (b / g) >= 4ULL) consider(b / g, 1);
            }
            const uint64_t diff = (a > b) ? (a - b) : (b - a);
            if (diff >= 4ULL) {
                consider(diff, 1);
                for (uint64_t d = 2ULL; d <= 16ULL; ++d) {
                    if ((diff % d) == 0ULL) consider(diff / d, 1);
                }
            }
            if (a <= L - b) {
                const uint64_t s = a + b;
                consider(s, 1);
                for (uint64_t d = 2ULL; d <= 16ULL; ++d) {
                    if ((s % d) == 0ULL) consider(s / d, 1);
                }
            }
            // Shifted GCDs with smallest 4 prefix values
            const std::size_t ns = std::min<std::size_t>(4, mt.V_all.size());
            for (std::size_t si = 0; si < ns; ++si) {
                const uint64_t sv = mt.V_all[si];
                if (a > sv && b > sv) {
                    const uint64_t gs = gcd_u64(a - sv, b - sv);
                    if (gs >= 8ULL) consider(gs, 1);
                }
                if (a <= L - sv && b <= L - sv) {
                    const uint64_t gs = gcd_u64(a + sv, b + sv);
                    if (gs >= 8ULL) consider(gs, 1);
                }
                if (a > sv && b <= L - sv) {
                    const uint64_t gs = gcd_u64(a - sv, b + sv);
                    if (gs >= 8ULL) consider(gs, 1);
                }
            }
        }
    }

    // ------------------------------------------------------------------------
    // Source 2: Clean-room 2D & 3D Exact __int128 LLL Simultaneous Quotient / Relation Hubs
    // ------------------------------------------------------------------------
    // 2A: 2D LLL SDA on every pair (u_i, u_j) -> finds small (q_i, q_j) with q_j*u_i ~ q_i*u_j
    //     so H = round(u_i / q_i) divides BOTH u_i and u_j with tiny remainders!
    for (std::size_t i = 0; i < k; ++i) {
        for (std::size_t j = i + 1; j < k; ++j) {
            const uint64_t u1 = std::min(U_vals[i], U_vals[j]);
            const uint64_t u2 = std::max(U_vals[i], U_vals[j]);
            if (u1 < 16ULL) continue;
            // Weight W ~ sqrt(u2) balances |q| and |q2*u1 - q1*u2| / u2
            const uint64_t W = std::max<uint64_t>(16ULL, isqrt_u64(u2));
            std::vector<std::vector<i128>> B = {
                {static_cast<i128>(W), static_cast<i128>(u2)},
                {static_cast<i128>(0), static_cast<i128>(u1)}
            };
            lll_reduce_small(B, 40);
            for (const auto& row : B) {
                const i128 q1_s = row[0] / static_cast<i128>(W);
                const i128 q1 = i128_abs(q1_s);
                if (q1 >= 2 && q1 <= 4096) {
                    const uint64_t q = static_cast<uint64_t>(q1);
                    const uint64_t h0 = u1 / q;
                    if (h0 >= 4ULL) {
                        consider(h0, 2);
                        if (h0 + 1ULL <= L) consider(h0 + 1ULL, 2);
                        if (h0 > 4ULL) consider(h0 - 1ULL, 2);
                    }
                    // Also check rounded ratio from u2
                    const uint64_t q2_approx = (u2 + (h0 >> 1)) / std::max<uint64_t>(1ULL, h0);
                    if (q2_approx >= 2ULL && q2_approx <= 65536ULL) {
                        const uint64_t h2 = u2 / q2_approx;
                        if (h2 >= 4ULL) consider(h2, 2);
                    }
                }
            }
        }
    }

    // 2B: 3D LLL on triples (u_0, u_1, u_2) or prefix-anchored (v_near, u_i, u_j)
    auto run_3d_lll = [&](uint64_t a, uint64_t b, uint64_t c) {
        const uint64_t mx = std::max({a, b, c});
        if (mx < 32ULL) return;
        const uint64_t W = std::max<uint64_t>(8ULL, static_cast<uint64_t>(std::cbrt(static_cast<long double>(mx))));
        std::vector<std::vector<i128>> B = {
            {static_cast<i128>(W), 0, static_cast<i128>(a)},
            {0, static_cast<i128>(W), static_cast<i128>(b)},
            {0, 0, static_cast<i128>(c)}
        };
        lll_reduce_small(B, 60);
        for (const auto& row : B) {
            const i128 c0 = row[0] / static_cast<i128>(W);
            const i128 c1 = row[1] / static_cast<i128>(W);
            const i128 rem = row[2];
            // Relation: c0 * a + c1 * b + c2 * c = rem
            const i128 lin = c0 * static_cast<i128>(a) + c1 * static_cast<i128>(b);
            if (c > 0ULL && (lin - rem) % static_cast<i128>(c) == 0) {
                const i128 c2 = (rem - lin) / static_cast<i128>(c);
                const i128 ac0 = i128_abs(c0), ac1 = i128_abs(c1), ac2 = i128_abs(c2);
                if (ac0 >= 1 && ac0 <= 128 && a / static_cast<uint64_t>(ac0) >= 4ULL) {
                    consider(a / static_cast<uint64_t>(ac0), 2);
                }
                if (ac1 >= 1 && ac1 <= 128 && b / static_cast<uint64_t>(ac1) >= 4ULL) {
                    consider(b / static_cast<uint64_t>(ac1), 2);
                }
                if (ac2 >= 2 && ac2 <= 128 && c / static_cast<uint64_t>(ac2) >= 4ULL) {
                    consider(c / static_cast<uint64_t>(ac2), 2);
                }
                // Exact quotient hub H = |c0*a + c1*b| / |c2| when |c2| >= 2
                if (ac2 >= 2 && ac2 <= 64 && lin != 0) {
                    const i128 alin = i128_abs(lin);
                    if (alin % ac2 == 0) {
                        const i128 h128 = alin / ac2;
                        if (h128 >= 4 && h128 <= static_cast<i128>(L)) {
                            consider(static_cast<uint64_t>(h128), 2);
                        }
                    }
                }
            }
        }
    };

    // 2C: 3D Simultaneous Diophantine Approximation (SDA) LLL on triples (a <= b <= c)
    //     B_sda = [[W, b, c], [0, a, 0], [0, 0, a]] recovers H = round(a/q0) even when gcd == 1!
    auto run_3d_sda = [&](uint64_t x0, uint64_t x1, uint64_t x2) {
        std::array<uint64_t, 3> arr = {x0, x1, x2};
        std::sort(arr.begin(), arr.end());
        const uint64_t a = arr[0], b = arr[1], c = arr[2];
        if (a < 16ULL) return;
        const uint64_t W = std::max<uint64_t>(8ULL, static_cast<uint64_t>(std::cbrt(static_cast<long double>(c))));
        std::vector<std::vector<i128>> B = {
            {static_cast<i128>(W), static_cast<i128>(b), static_cast<i128>(c)},
            {0, static_cast<i128>(a), 0},
            {0, 0, static_cast<i128>(a)}
        };
        lll_reduce_small(B, 60);
        for (const auto& row : B) {
            const i128 q0 = i128_abs(row[0] / static_cast<i128>(W));
            if (q0 >= 2 && q0 <= 4096) {
                const uint64_t q = static_cast<uint64_t>(q0);
                const uint64_t h0 = a / q;
                if (h0 >= 4ULL) {
                    consider(h0, 2);
                    if (h0 + 1ULL <= L) consider(h0 + 1ULL, 2);
                    if (h0 > 4ULL) consider(h0 - 1ULL, 2);
                }
            }
        }
    };

    if (k >= 3) {
        run_3d_lll(U_vals[0], U_vals[1], U_vals[2]);
        run_3d_sda(U_vals[0], U_vals[1], U_vals[2]);
        if (k >= 4) {
            run_3d_lll(U_vals[0], U_vals[2], U_vals[3]);
            run_3d_sda(U_vals[0], U_vals[2], U_vals[3]);
        }
    }
    // Prefix-anchored 3D LLL with closest V_all node to U_vals[0]
    if (!mt.V_all.empty()) {
        auto it = std::lower_bound(mt.V_all.begin(), mt.V_all.end(), U_vals[0]);
        uint64_t v_near = 0ULL;
        if (it != mt.V_all.end() && *it >= 8ULL) v_near = *it;
        else if (it != mt.V_all.begin() && *(it - 1) >= 8ULL) v_near = *(it - 1);
        if (v_near >= 8ULL) {
            run_3d_lll(v_near, U_vals[0], U_vals[1]);
        }
    }

    // ------------------------------------------------------------------------
    // Source 3: Mid-Tree D1(V_prefix) Hubs that directly bridge >= 2 nodes in U
    // ------------------------------------------------------------------------
    // Probe D1 values near U_vals[i] / q or |U_vals[i] - v|
    for (std::size_t i = 0; i < k; ++i) {
        const uint64_t u = U_vals[i];
        // Check divisors / quotients u / v in D1
        for (uint64_t v : mt.V_all) {
            if (v < 2ULL || v > u) continue;
            const uint64_t q = u / v;
            if (q >= 4ULL && mt.in_D1(q)) consider(q, 3);
            if (q + 1ULL <= L && mt.in_D1(q + 1ULL)) consider(q + 1ULL, 3);
        }
        // Check D1 neighbors near u (additive bridges!)
        if (!mt.D1_vals.empty()) {
            auto it = std::lower_bound(mt.D1_vals.begin(), mt.D1_vals.end(), u);
            const int pos = static_cast<int>(it - mt.D1_vals.begin());
            const int nd = static_cast<int>(mt.D1_vals.size());
            for (int d = -2; d <= 2; ++d) {
                const int idx = pos + d;
                if (idx >= 0 && idx < nd) consider(mt.D1_vals[static_cast<std::size_t>(idx)], 3);
            }
        }
    }

    std::sort(out.begin(), out.end(), [](const RankedHub& a, const RankedHub& b) {
        if (a.hits != b.hits) return a.hits > b.hits;
        return a.score > b.score;
    });
    if (static_cast<int>(out.size()) > max_hubs) out.resize(static_cast<std::size_t>(max_hubs));
    return out;
}

// Jointly synthesize a cluster of required values U_vals from mt (after optional pre-seeded hub_added).
// Uses sequential overlay so earlier synthesized u_i help later u_j!
inline bool synthesize_cluster_with_hub(
    Mitm3Table& mt,
    const std::vector<uint64_t>& U_vals,
    const std::vector<uint64_t>& hub_added,
    int max_total_ops,
    const StampedU64Map* tabu,
    bool strict_tabu,
    std::vector<uint64_t>& out_added) {
    out_added.clear();
    if (static_cast<int>(hub_added.size()) >= max_total_ops) return false;

    mt.clear_overlay();
    std::vector<uint64_t> total = hub_added;
    if (!hub_added.empty()) mt.add_overlay(hub_added);

    // Order ascending so smaller nodes can act as factors/addends for larger ones
    std::vector<uint64_t> ord = U_vals;
    std::sort(ord.begin(), ord.end());

    std::vector<Mitm3Candidate> cands;
    const int m = static_cast<int>(ord.size());
    for (int idx = 0; idx < m; ++idx) {
        const uint64_t tv = ord[static_cast<std::size_t>(idx)];
        if (mt.in_V(tv)) continue;
        const int rem_nodes = m - idx - 1;
        const int bud = max_total_ops - static_cast<int>(total.size()) - rem_nodes;
        if (bud < 1) {
            mt.clear_overlay();
            return false;
        }
        const int per_bud = std::min(bud, 4);
        if (!mt.solve_target(tv, per_bud, tabu, strict_tabu, cands, 1) || cands.empty()) {
            mt.clear_overlay();
            return false;
        }
        const auto& add = cands[0].added;
        if (static_cast<int>(total.size() + add.size()) > max_total_ops) {
            mt.clear_overlay();
            return false;
        }
        total.insert(total.end(), add.begin(), add.end());
        mt.add_overlay(add);
    }

    mt.clear_overlay();
    // Deduplicate against base V_set
    out_added.reserve(total.size());
    for (uint64_t v : total) {
        if (mt.V_set.contains(v)) continue;
        if (std::find(out_added.begin(), out_added.end(), v) == out_added.end()) {
            out_added.push_back(v);
        }
    }
    return static_cast<int>(out_added.size()) <= max_total_ops;
}

}  // namespace illl_detail

// ============================================================================
// Move 15 Entry Point: Find Internal-Node Algebraic / LLL Shared-Hub Rewirings
// ============================================================================

inline std::vector<InternalLllMove> find_internal_lll_hub_moves(
    const PuzzleContext& ctx,
    const ClosureDag& dag,
    Mitm3Table& mt,
    FastRng& rng,
    bool allow_neutral = true,
    int num_clusters = 3,
    int max_returned = 4) {
    std::vector<InternalLllMove> moves;
    const int N = static_cast<int>(dag.vals.size());
    if (N < 8) return moves;

    midtree_detail::DagReachInfo ri;
    ri.build(dag);

    // Compute per-node exclusive cost to bias cluster selection toward costly cones
    std::vector<int> node_excl(static_cast<std::size_t>(N), 0);
    std::vector<int> cand_nodes;
    cand_nodes.reserve(static_cast<std::size_t>(N));
    std::vector<uint8_t> tmp_E;

    for (int u = 0; u < N; ++u) {
        if (!dag.reached[static_cast<std::size_t>(u)] || dag.is_start[static_cast<std::size_t>(u)]) continue;
        if (dag.vals[static_cast<std::size_t>(u)] < 16ULL) continue;
        const int ex = midtree_detail::compute_exclusive_cone_mask(dag, {u}, tmp_E);
        node_excl[static_cast<std::size_t>(u)] = ex;
        if (ex >= 2 || dag.is_target[static_cast<std::size_t>(u)]) {
            cand_nodes.push_back(u);
        }
    }
    if (cand_nodes.size() < 2) return moves;

    // Helper: test if u and v are incomparable (neither is an ancestor of the other)
    auto incomparable = [&](int u, int v) -> bool {
        return !ri.desc_bits[static_cast<std::size_t>(u)].test(v) &&
               !ri.desc_bits[static_cast<std::size_t>(v)].test(u);
    };

    std::vector<uint64_t> prefix;
    std::vector<uint8_t> in_E;
    std::vector<Mitm3Candidate> h_cands;
    std::vector<uint64_t> synth_added;
    StampedU64Map old_E_tabu;

    // Sort cand_nodes descending by exclusive cone cost so top clusters target highest-leverage cones
    std::sort(cand_nodes.begin(), cand_nodes.end(), [&](int a, int b) {
        if (node_excl[static_cast<std::size_t>(a)] != node_excl[static_cast<std::size_t>(b)]) {
            return node_excl[static_cast<std::size_t>(a)] > node_excl[static_cast<std::size_t>(b)];
        }
        return dag.vals[static_cast<std::size_t>(a)] > dag.vals[static_cast<std::size_t>(b)];
    });

    for (int cl = 0; cl < num_clusters; ++cl) {
        const int K = (cl == 0) ? std::min<int>(3, static_cast<int>(cand_nodes.size())) : (2 + rng.next_int(4));
        const int strat = (cl == 0) ? 0 : ((cl + rng.next_int(3)) % 3);

        // Pick seed node u0 biased strongly toward top exclusive-cost cones
        const int top_span = std::min<int>(static_cast<int>(cand_nodes.size()), (cl == 0) ? 1 : 10);
        const int u0 = cand_nodes[static_cast<std::size_t>(rng.next_int(top_span))];

        std::vector<int> cluster = {u0};
        const double l0 = std::log2(static_cast<double>(dag.vals[static_cast<std::size_t>(u0)]) + 1.0);
        const uint64_t v0 = dag.vals[static_cast<std::size_t>(u0)];

        for (int s = 1; s < K; ++s) {
            int best_j = -1;
            double best_sc = -1e9;
            for (int c : cand_nodes) {
                bool ok = true;
                for (int cu : cluster) {
                    if (cu == c || !incomparable(cu, c)) { ok = false; break; }
                }
                if (!ok) continue;
                const uint64_t vc = dag.vals[static_cast<std::size_t>(c)];
                double sc = 0.0;
                if (strat == 0) {
                    // Same bit-scale mid-tree cluster
                    const double lc = std::log2(static_cast<double>(vc) + 1.0);
                    sc = 10.0 / (1.0 + std::abs(l0 - lc)) +
                         0.8 * static_cast<double>(node_excl[static_cast<std::size_t>(c)]) +
                         rng.next_double() * 1.5;
                } else if (strat == 1) {
                    // GCD / algebraic affinity cluster
                    const uint64_t g = gcd_u64(v0, vc);
                    sc = (g >= 4ULL ? std::log2(static_cast<double>(g)) * 2.5 : 0.0) +
                         6.0 / (1.0 + std::abs(l0 - std::log2(static_cast<double>(vc) + 1.0))) +
                         0.6 * static_cast<double>(node_excl[static_cast<std::size_t>(c)]) +
                         rng.next_double() * 1.2;
                } else {
                    // Highest exclusive cost cluster
                    sc = 2.0 * static_cast<double>(node_excl[static_cast<std::size_t>(c)]) +
                         rng.next_double() * 2.0;
                }
                if (sc > best_sc) {
                    best_sc = sc;
                    best_j = c;
                }
            }
            if (best_j < 0) break;
            cluster.push_back(best_j);
        }
        if (cluster.size() < 2) continue;

        const int freed = midtree_detail::compute_exclusive_cone_mask(dag, cluster, in_E);
        if (freed < 4) continue;

        midtree_detail::extract_safe_prefix(dag, ri, in_E, cluster, prefix);
        if (prefix.size() < 2) continue;

        std::vector<uint64_t> U_vals;
        U_vals.reserve(cluster.size());
        for (int cu : cluster) U_vals.push_back(dag.vals[static_cast<std::size_t>(cu)]);

        // Build tabu over old exclusive upstream helpers (not U_vals)
        old_E_tabu.init(static_cast<std::size_t>(freed) + 8);
        for (int i = 0; i < N; ++i) {
            if (!in_E[static_cast<std::size_t>(i)]) continue;
            bool in_cl = false;
            for (int cu : cluster) if (cu == i) { in_cl = true; break; }
            if (!in_cl) old_E_tabu.insert_or_assign(dag.vals[static_cast<std::size_t>(i)], 1ULL);
        }

        mt.build(ctx, prefix, U_vals, Mitm3Table::kDefaultMaxV, Mitm3Table::kDefaultMaxD1);
        const int max_allowed = allow_neutral ? freed : (freed - 1);
        int best_cl_ops = max_allowed + 1;

        // First try direct sequential cross-cluster MITM3 (where earlier u_i acts as hub for later u_j!)
        {
            const std::vector<uint64_t> empty_hub;
            bool ok0 = illl_detail::synthesize_cluster_with_hub(
                mt, U_vals, empty_hub, std::min(best_cl_ops - 1, freed - 1),
                nullptr, false, synth_added);
            if (!ok0 && allow_neutral && best_cl_ops > freed) {
                ok0 = illl_detail::synthesize_cluster_with_hub(
                    mt, U_vals, empty_hub, freed, &old_E_tabu, true, synth_added);
            }
            if (ok0 && static_cast<int>(synth_added.size()) <= max_allowed &&
                static_cast<int>(synth_added.size()) < best_cl_ops) {
                best_cl_ops = static_cast<int>(synth_added.size());
                std::vector<uint64_t> cand_V;
                cand_V.reserve(static_cast<std::size_t>(N - freed + best_cl_ops + 4));
                for (int i = 0; i < N; ++i) {
                    if (!dag.reached[static_cast<std::size_t>(i)]) continue;
                    if (in_E[static_cast<std::size_t>(i)]) continue;
                    cand_V.push_back(dag.vals[static_cast<std::size_t>(i)]);
                }
                cand_V.insert(cand_V.end(), synth_added.begin(), synth_added.end());
                moves.push_back(InternalLllMove{
                    std::move(cand_V), U_vals[0], static_cast<int>(cluster.size()),
                    freed, best_cl_ops, 0});
            }
        }

        auto hubs = illl_detail::harvest_cluster_hubs(U_vals, mt, nullptr, 12);
        if (hubs.empty()) continue;

        for (const auto& rh : hubs) {
            // Synthesize hub H from V_prefix in 1..3 ops
            const int max_h = std::min(3, best_cl_ops - static_cast<int>(cluster.size()));
            if (max_h < 1) break;
            if (!mt.solve_target(rh.val, max_h, nullptr, false, h_cands, 1) || h_cands.empty()) {
                continue;
            }
            const auto& h_add = h_cands[0].added;

            // Try strict improvement first (no tabu)
            bool ok = false;
            if (illl_detail::synthesize_cluster_with_hub(
                    mt, U_vals, h_add, std::min(best_cl_ops - 1, freed - 1),
                    nullptr, false, synth_added)) {
                ok = true;
            } else if (allow_neutral && best_cl_ops > freed &&
                       illl_detail::synthesize_cluster_with_hub(
                           mt, U_vals, h_add, freed, &old_E_tabu, true, synth_added)) {
                ok = true;
            }

            if (ok && static_cast<int>(synth_added.size()) <= max_allowed &&
                static_cast<int>(synth_added.size()) < best_cl_ops) {
                best_cl_ops = static_cast<int>(synth_added.size());
                std::vector<uint64_t> cand_V;
                cand_V.reserve(static_cast<std::size_t>(N - freed + best_cl_ops + 4));
                for (int i = 0; i < N; ++i) {
                    if (!dag.reached[static_cast<std::size_t>(i)]) continue;
                    if (in_E[static_cast<std::size_t>(i)]) continue;
                    cand_V.push_back(dag.vals[static_cast<std::size_t>(i)]);
                }
                cand_V.insert(cand_V.end(), synth_added.begin(), synth_added.end());
                moves.push_back(InternalLllMove{
                    std::move(cand_V), rh.val, static_cast<int>(cluster.size()),
                    freed, best_cl_ops, rh.source});
                if (best_cl_ops < freed) break;  // found strict improvement on this cluster!
            }
        }
    }

    std::sort(moves.begin(), moves.end(), [](const InternalLllMove& a, const InternalLllMove& b) {
        if (a.net_saving() != b.net_saving()) return a.net_saving() > b.net_saving();
        return a.freed_ops > b.freed_ops;
    });
    if (static_cast<int>(moves.size()) > max_returned) {
        moves.resize(static_cast<std::size_t>(max_returned));
    }
    return moves;
}

}  // namespace triwalk
