#pragma once

// Triwalk v5 — Move 10: Brand-New Shared-Hub / Common-Factor Insertion
//
// Proposes non-existent intermediate hubs H (not currently in K) that simultaneously
// compress 2..6 live target cones:
//   10A: Exact & shifted small-offset pairwise GCDs: gcd(v_i, v_j) and gcd(v_i +- c1, v_j +- c2) (|c| <= 12)
//   10B: Pairwise continued-fraction shared divisors: H ~= v_i / q_i ~= v_j / q_j (q <= 64, |r| <= 1024)
//   10C: High-frequency cross-cone D1/B1 intersections, S1/D2_local shared divisors, and isqrt(v_i) hubs
//   10D: Pairwise differences & midpoints hitting S1(K) / D2_local(K) or repeated across pairs
//
// Strictly guards all arithmetic with __uint128_t and 1 <= val <= value_limit.

#include "factor_collapse.hpp"
#include "rebuilder.hpp"
#include "value_set.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace triwalk {

struct HubProposal {
    uint64_t hub = 0ULL;
    std::vector<uint64_t> affected_targets;  // 2..6 targets compressed by hub
    double score = 0.0;
    int source_kind = 0;  // 1=GCD/shifted-GCD, 2=CF, 3=B1/D1/S1/isqrt, 4=diff/mid
};

struct HubInsertOptions {
    int max_targets_per_hub = 6;
    int max_hubs_to_try = 6;
    int max_hub_build_cost = 4;
    bool allow_neutral = false;
    bool enable_shifted_factor = true;
    bool enable_d2_local = true;
    int max_returned = 4;
};

struct HubInsertCandidate {
    std::vector<uint64_t> cand_V;
    uint64_t hub = 0ULL;
    int net_saving = 0;
    int targets_compressed = 0;
    int source_kind = 0;
};

namespace hub_detail {

inline uint64_t abs_diff_u64(uint64_t a, uint64_t b) noexcept {
    return (a >= b) ? (a - b) : (b - a);
}

// Compute residual |t - round(t / H) * H| and nearest quotient q >= 1 (strictly 128-bit safe)
inline bool near_multiple_of(
    uint64_t t,
    uint64_t H,
    uint64_t max_q,
    uint64_t max_rem,
    uint64_t value_limit,
    uint64_t& out_q,
    uint64_t& out_rem) noexcept {
    if (H < 2ULL || t < H) return false;
    const uint64_t q0 = t / H;
    uint64_t best_q = 0ULL;
    uint64_t best_r = std::numeric_limits<uint64_t>::max();
    if (q0 >= 1ULL && q0 <= max_q) {
        const uint64_t r0 = t - q0 * H;
        best_q = q0;
        best_r = r0;
    }
    const uint64_t q1 = q0 + 1ULL;
    if (q1 >= 1ULL && q1 <= max_q && static_cast<u128>(q1) * static_cast<u128>(H) <= static_cast<u128>(value_limit)) {
        const uint64_t p1 = q1 * H;
        const uint64_t r1 = p1 - t;
        if (r1 < best_r) {
            best_q = q1;
            best_r = r1;
        }
    }
    if (best_q >= 1ULL && best_r <= max_rem) {
        out_q = best_q;
        out_rem = best_r;
        return true;
    }
    return false;
}

// Synthesize a single target `tv` directly from `H` using current `pi` (with overlay containing H!)
inline bool try_direct_from_hub(
    const PoolIndex& pi,
    uint64_t H,
    uint64_t tv,
    int max_ops,
    std::vector<uint64_t>& out_add) {
    out_add.clear();
    if (max_ops <= 0 || H == 0ULL || tv == 0ULL) return false;
    const uint64_t L = pi.value_limit;
    if (pi.in_K(tv)) return true;
    if (pi.in_S1(tv)) {
        out_add = {tv};
        return true;
    }

    int best_c = max_ops + 1;
    std::vector<uint64_t> best_v;

    auto consider = [&](std::initializer_list<uint64_t> vals) {
        std::vector<uint64_t> tmp;
        tmp.reserve(vals.size());
        for (uint64_t v : vals) {
            if (v == 0ULL || v > L) return;
            if (pi.in_K(v)) continue;
            if (std::find(tmp.begin(), tmp.end(), v) == tmp.end()) tmp.push_back(v);
        }
        const int c = static_cast<int>(tmp.size());
        if (c > 0 && c < best_c) {
            best_c = c;
            best_v = std::move(tmp);
        }
    };

    // 1. Additive / subtractive shift from H: tv = H +- d or d - H
    {
        const uint64_t d = abs_diff_u64(tv, H);
        if (d > 0ULL) {
            if (pi.in_K(d)) consider({tv});
            else if (best_c > 2 && pi.in_S1(d)) consider({d, tv});
            else if (best_c > 3) {
                uint64_t u = 0ULL;
                if (pi.in_D2_local(d, u)) consider({u, d, tv});
            }
        }
        if (H <= L - tv) {
            const uint64_t s = H + tv;
            if (pi.in_K(s)) consider({tv});
            else if (best_c > 2 && pi.in_S1(s)) consider({s, tv});
        }
    }

    // 2. Square form: tv = H * H +- r
    if (H >= 2ULL && static_cast<u128>(H) * static_cast<u128>(H) <= static_cast<u128>(L)) {
        const uint64_t sq = H * H;
        if (sq == tv) {
            consider({tv});
        } else {
            const uint64_t r = abs_diff_u64(tv, sq);
            if (pi.in_K(r)) {
                consider({sq, tv});
            } else if (best_c > 3 && pi.in_S1(r)) {
                consider({sq, r, tv});
            } else if (best_c > 4) {
                uint64_t u = 0ULL;
                if (pi.in_D2_local(r, u)) consider({sq, u, r, tv});
            }
        }
    }

    // 3. Linear multiple form: tv = q * H +- r (q in {q0, q0 + 1})
    if (H >= 2ULL && tv >= H) {
        const uint64_t q0 = tv / H;
        const uint64_t qs[2] = {q0, q0 + 1ULL};
        for (int qi = 0; qi < 2; ++qi) {
            const uint64_t q = qs[qi];
            if (q < 2ULL) continue;
            const u128 p128 = static_cast<u128>(q) * static_cast<u128>(H);
            if (p128 > static_cast<u128>(L)) continue;
            const uint64_t prod = static_cast<uint64_t>(p128);
            const uint64_t rem = abs_diff_u64(tv, prod);

            // Realize q
            std::vector<uint64_t> q_add;
            bool q_ok = false;
            if (q == 2ULL) {
                q_ok = true;
            } else if (pi.in_K(q)) {
                q_ok = true;
            } else if ((q == 3ULL || q == 4ULL) && H <= L - H) {
                q_ok = true;
                if (!pi.in_K(H + H)) q_add.push_back(H + H);
            } else if (pi.in_S1(q)) {
                q_ok = true;
                q_add.push_back(q);
            } else if (best_c >= 4) {
                uint64_t qu = 0ULL;
                if (pi.in_D2_local(q, qu)) {
                    q_ok = true;
                    q_add.push_back(qu);
                    q_add.push_back(q);
                }
            }
            if (!q_ok) continue;

            if (rem == 0ULL) {
                if (q_add.empty()) consider({tv});
                else if (q_add.size() == 1) consider({q_add[0], tv});
                else consider({q_add[0], q_add[1], tv});
            } else if (pi.in_K(rem)) {
                if (q_add.empty()) consider({prod, tv});
                else if (q_add.size() == 1) consider({q_add[0], prod, tv});
                else consider({q_add[0], q_add[1], prod, tv});
            } else if (pi.in_S1(rem)) {
                if (q_add.empty()) consider({prod, rem, tv});
                else if (q_add.size() == 1) consider({q_add[0], prod, rem, tv});
                else if (best_c > 5) consider({q_add[0], q_add[1], prod, rem, tv});
            } else if (best_c > static_cast<int>(q_add.size()) + 4) {
                uint64_t ru = 0ULL;
                if (pi.in_D2_local(rem, ru)) {
                    if (q_add.empty()) consider({prod, ru, rem, tv});
                    else if (q_add.size() == 1) consider({q_add[0], prod, ru, rem, tv});
                }
            }
        }
    }

    // 4. Exact-division form: tv = (H +- rem) / q (when H > tv)
    if (tv >= 2ULL && H > tv) {
        const uint64_t q0 = H / tv;
        const uint64_t qs[2] = {q0, q0 + 1ULL};
        for (int qi = 0; qi < 2; ++qi) {
            const uint64_t q = qs[qi];
            if (q < 2ULL) continue;
            const u128 p128 = static_cast<u128>(q) * static_cast<u128>(tv);
            if (p128 > static_cast<u128>(L)) continue;
            const uint64_t prod = static_cast<uint64_t>(p128);
            const uint64_t rem = abs_diff_u64(H, prod);
            const bool q_in_k = pi.in_K(q);
            const bool q_in_s1 = (!q_in_k) && pi.in_S1(q);
            if (!q_in_k && !q_in_s1) continue;
            if (rem == 0ULL) {
                if (q_in_k) consider({tv});
                else consider({q, tv});
            } else if (pi.in_K(rem)) {
                if (q_in_k) consider({prod, tv});
                else consider({q, prod, tv});
            } else if (q_in_k && pi.in_S1(rem)) {
                consider({rem, prod, tv});
            }
        }
    }

    if (best_c <= max_ops) {
        out_add = std::move(best_v);
        return true;
    }
    return false;
}

}  // namespace hub_detail

// ============================================================================
// Harvest Brand-New Shared Hubs H (H not in K) for a Target Set
// Works both on a full DAG (with optional private intermediate -> owning target
// mapping) and on a localized destroyed target subset D (for Move 13 R&R!).
// ============================================================================

inline std::vector<HubProposal> harvest_brand_new_hubs(
    const PuzzleContext& ctx,
    const PoolIndex& pi,
    const std::vector<uint64_t>& candidate_targets,
    const std::vector<int>& target_excl_costs,
    const std::vector<std::pair<uint64_t, int>>* extra_priv_items = nullptr,  // (val, owner_tidx in candidate_targets)
    int max_targets_per_hub = 6,
    int max_proposals = 12,
    const StampedU64Map* ban_hubs = nullptr) {
    std::vector<HubProposal> out;
    const std::size_t nT = candidate_targets.size();
    if (nT < 2) return out;
    const uint64_t L = ctx.value_limit;

    // Active items = candidate targets with excl >= 2 (or all if small subset) + optional private intermediates
    struct ActiveItem {
        uint64_t val = 0ULL;
        int owner_tidx = -1;
        int cost = 1;
        bool is_target = true;
    };
    std::vector<ActiveItem> items;
    items.reserve(nT + 20);
    for (std::size_t i = 0; i < nT; ++i) {
        const int c = (i < target_excl_costs.size()) ? target_excl_costs[i] : 2;
        if (c >= 2 || nT <= 6) {
            items.push_back(ActiveItem{candidate_targets[i], static_cast<int>(i), c, true});
        }
    }
    if (items.size() < 2) return out;

    if (extra_priv_items != nullptr) {
        for (const auto& pr : *extra_priv_items) {
            if (pr.first >= 16ULL && pr.second >= 0 && pr.second < static_cast<int>(nT)) {
                items.push_back(ActiveItem{pr.first, pr.second, 3, false});
            }
        }
    }

    // Sort items by cost desc (keeping targets first for top-k pair loops)
    std::vector<std::size_t> by_cost(items.size());
    std::iota(by_cost.begin(), by_cost.end(), 0);
    std::sort(by_cost.begin(), by_cost.end(), [&](std::size_t a, std::size_t b) {
        if (items[a].is_target != items[b].is_target) return items[a].is_target > items[b].is_target;
        if (items[a].cost != items[b].cost) return items[a].cost > items[b].cost;
        return items[a].val > items[b].val;
    });

    struct HubAccum {
        double score = 0.0;
        int source_kind = 0;
        uint64_t mask_lo = 0ULL;  // bitmask over candidate_targets (first 64)
        std::vector<int> extra_tidx;
        void add_tidx(int tidx) {
            if (tidx < 0) return;
            if (tidx < 64) {
                mask_lo |= (1ULL << static_cast<unsigned>(tidx));
            } else if (std::find(extra_tidx.begin(), extra_tidx.end(), tidx) == extra_tidx.end()) {
                extra_tidx.push_back(tidx);
            }
        }
        int count_targets() const noexcept {
            return std::popcount(mask_lo) + static_cast<int>(extra_tidx.size());
        }
    };

    std::unordered_map<uint64_t, HubAccum> hub_map;
    hub_map.reserve(512);

    auto record_hub = [&](uint64_t h, int t1, int t2, double sc, int kind) {
        if (h < 4ULL || h > L || pi.in_K(h)) return;
        if (ban_hubs != nullptr && ban_hubs->contains(h)) return;
        auto& acc = hub_map[h];
        const bool is_new = (acc.score == 0.0);
        if (is_new) {
            acc.source_kind = kind;
            uint64_t u2 = 0ULL;
            if (pi.in_S1(h)) acc.score += 14.0;
            else if (pi.in_D2_local(h, u2)) acc.score += 7.5;
        }
        acc.score += sc;
        if (t1 >= 0) acc.add_tidx(t1);
        if (t2 >= 0) acc.add_tidx(t2);
    };

    // Small K offsets in [1..12] for fast 1-op shifted GCDs
    std::vector<int> fast_offsets;
    fast_offsets.push_back(0);
    for (int d = 1; d <= 3; ++d) {
        fast_offsets.push_back(d);
        fast_offsets.push_back(-d);
    }
    for (uint64_t kv : pi.K_small) {
        if (kv >= 4ULL && kv <= 12ULL) {
            fast_offsets.push_back(static_cast<int>(kv));
            fast_offsets.push_back(-static_cast<int>(kv));
        }
    }

    // ------------------------------------------------------------------------
    // Source 10A: Exact & Shifted Small-Offset Pairwise GCDs (|c1|, |c2| <= 12)
    // ------------------------------------------------------------------------
    const std::size_t n_pair_items = std::min<std::size_t>(items.size(), 36);
    for (std::size_t ii = 0; ii < n_pair_items; ++ii) {
        const auto& A = items[by_cost[ii]];
        for (std::size_t jj = ii + 1; jj < n_pair_items; ++jj) {
            const auto& B = items[by_cost[jj]];
            if (A.owner_tidx == B.owner_tidx) continue;
            uint64_t a = A.val, b = B.val;
            if (a == b) continue;
            if (a < b) std::swap(a, b);

            // Exact GCD
            const uint64_t g = gcd_u64(a, b);
            if (g >= 4ULL && g < b) {
                const double lg = std::log2(static_cast<double>(g));
                if (g >= 16ULL || pi.in_S1(g)) {
                    record_hub(g, A.owner_tidx, B.owner_tidx, 8.0 + 0.55 * lg, 1);
                }
                if (g >= 32ULL && (g & 1ULL) == 0ULL) {
                    record_hub(g >> 1, A.owner_tidx, B.owner_tidx, 4.5 + 0.35 * lg, 1);
                }
                if (g >= 48ULL && (g % 3ULL) == 0ULL) {
                    record_hub(g / 3ULL, A.owner_tidx, B.owner_tidx, 4.0 + 0.30 * lg, 1);
                }
            }

            // Shifted small-offset GCDs: gcd(a + c1, b + c2)
            // Tier 1: all pairs with fast_offsets ({0, +-1..3, +-K_small<=12})
            // Tier 2: top 8 highest-cost items scan full {-12..12} x {-12..12}!
            const bool full_shift = (ii < 8 && jj < 8);
            if (full_shift) {
                for (int c1 = -12; c1 <= 12; ++c1) {
                    if (c1 < 0 && a <= static_cast<uint64_t>(-c1)) continue;
                    const uint64_t a2 = static_cast<uint64_t>(static_cast<int64_t>(a) + c1);
                    if (a2 == 0ULL || a2 > L) continue;
                    for (int c2 = -12; c2 <= 12; ++c2) {
                        if (c1 == 0 && c2 == 0) continue;
                        if (c2 < 0 && b <= static_cast<uint64_t>(-c2)) continue;
                        const uint64_t b2 = static_cast<uint64_t>(static_cast<int64_t>(b) + c2);
                        if (b2 == 0ULL || b2 > L) continue;
                        const uint64_t gs = gcd_u64(a2, b2);
                        if (gs >= 32ULL && gs < std::min(a2, b2)) {
                            const double pen = 0.25 * (std::abs(c1) + std::abs(c2));
                            const double bonus_k = ((c1 == 0 || pi.in_K(static_cast<uint64_t>(std::abs(c1)))) &&
                                                    (c2 == 0 || pi.in_K(static_cast<uint64_t>(std::abs(c2)))))
                                                       ? 3.0
                                                       : 0.0;
                            record_hub(gs, A.owner_tidx, B.owner_tidx,
                                       std::max(1.5, 5.5 + 0.45 * std::log2(static_cast<double>(gs)) + bonus_k - pen), 1);
                        }
                    }
                }
            } else if (ii < 22 && jj < 22) {
                for (int c1 : fast_offsets) {
                    if (c1 < 0 && a <= static_cast<uint64_t>(-c1)) continue;
                    const uint64_t a2 = static_cast<uint64_t>(static_cast<int64_t>(a) + c1);
                    if (a2 == 0ULL || a2 > L) continue;
                    for (int c2 : fast_offsets) {
                        if (c1 == 0 && c2 == 0) continue;
                        if (c2 < 0 && b <= static_cast<uint64_t>(-c2)) continue;
                        const uint64_t b2 = static_cast<uint64_t>(static_cast<int64_t>(b) + c2);
                        if (b2 == 0ULL || b2 > L) continue;
                        const uint64_t gs = gcd_u64(a2, b2);
                        if (gs >= 32ULL && gs < std::min(a2, b2)) {
                            record_hub(gs, A.owner_tidx, B.owner_tidx,
                                       5.5 + 0.40 * std::log2(static_cast<double>(gs)), 1);
                        }
                    }
                }
            }
        }
    }

    // ------------------------------------------------------------------------
    // Source 10B: Pairwise Continued-Fraction Shared Divisors
    //   H ~= v_i / q_i ~= v_j / q_j with 1 <= q_i, q_j <= 64, |r| <= 1024
    // ------------------------------------------------------------------------
    const std::size_t n_cf = std::min<std::size_t>(items.size(), 24);
    for (std::size_t ii = 0; ii < n_cf; ++ii) {
        const auto& A = items[by_cost[ii]];
        for (std::size_t jj = ii + 1; jj < n_cf; ++jj) {
            const auto& B = items[by_cost[jj]];
            if (A.owner_tidx == B.owner_tidx) continue;
            uint64_t a = A.val, b = B.val;
            if (a == b || a < 64ULL || b < 64ULL) continue;
            if (a < b) std::swap(a, b);
            if (a / b > 64ULL) continue;  // ratio too large for small q_i, q_j <= 64

            uint64_t num = a, den = b;
            uint64_t p0 = 0, p1 = 1, q0 = 1, q1 = 0;
            for (int step = 0; step < 12 && den > 0ULL; ++step) {
                const uint64_t quo = num / den;
                const uint64_t rem = num % den;
                const u128 p2 = static_cast<u128>(quo) * p1 + p0;
                const u128 q2 = static_cast<u128>(quo) * q1 + q0;
                if (q2 > 64ULL || p2 > 64ULL) break;
                p0 = p1; p1 = static_cast<uint64_t>(p2);
                q0 = q1; q1 = static_cast<uint64_t>(q2);
                num = den; den = rem;
                if (p1 >= 1ULL && q1 >= 1ULL && (p1 > 1ULL || q1 > 1ULL)) {
                    const uint64_t H_est = (b + (q1 >> 1)) / q1;
                    if (H_est >= 16ULL && H_est <= L) {
                        const u128 pa = static_cast<u128>(p1) * static_cast<u128>(H_est);
                        const u128 pb = static_cast<u128>(q1) * static_cast<u128>(H_est);
                        if (pa <= static_cast<u128>(L) && pb <= static_cast<u128>(L)) {
                            const uint64_t ra = hub_detail::abs_diff_u64(a, static_cast<uint64_t>(pa));
                            const uint64_t rb = hub_detail::abs_diff_u64(b, static_cast<uint64_t>(pb));
                            if (ra <= 1024ULL && rb <= 1024ULL) {
                                double sc = 10.0 + 0.45 * std::log2(static_cast<double>(H_est));
                                if (ra == 0ULL || pi.in_K(ra)) sc += 3.5;
                                if (rb == 0ULL || pi.in_K(rb)) sc += 3.5;
                                record_hub(H_est, A.owner_tidx, B.owner_tidx, sc, 2);
                            }
                        }
                    }
                }
            }
        }
    }

    // ------------------------------------------------------------------------
    // Source 10C: Cross-Cone B1/D1 Intersections, S1/D2_local Shared Divisors,
    // and isqrt(v_i) Atom Hubs
    // ------------------------------------------------------------------------
    {
        std::unordered_map<uint64_t, std::vector<int>> b1_owners;
        b1_owners.reserve(nT * 64);
        for (std::size_t i = 0; i < nT; ++i) {
            const int c = (i < target_excl_costs.size()) ? target_excl_costs[i] : 2;
            if (c < 2 && nT > 6) continue;
            auto b1 = collect_b1_backward(pi, candidate_targets[i]);
            for (uint64_t g : b1) {
                if (g < 4ULL || g > L || pi.in_K(g)) continue;
                auto& vec = b1_owners[g];
                if (vec.empty() || vec.back() != static_cast<int>(i)) {
                    vec.push_back(static_cast<int>(i));
                }
            }
        }
        for (const auto& [h, owners] : b1_owners) {
            if (owners.size() >= 2) {
                for (std::size_t k = 1; k < owners.size(); ++k) {
                    record_hub(h, owners[0], owners[k], 14.0, 3);
                }
            }
        }

        // Near-square roots isqrt(T_i): bilinear/quadratic shared atoms (e.g. T1 = A^2 + r1, T2 = A*B + r2)
        for (std::size_t i = 0; i < nT; ++i) {
            const uint64_t ti = candidate_targets[i];
            if (ti < 256ULL) continue;
            const uint64_t sq0 = isqrt_u64(ti);
            const uint64_t sqs[2] = {sq0, sq0 + 1ULL};
            for (int si = 0; si < 2; ++si) {
                const uint64_t H = sqs[si];
                if (H < 16ULL || H > L || pi.in_K(H)) continue;
                const u128 sq128 = static_cast<u128>(H) * static_cast<u128>(H);
                if (sq128 > static_cast<u128>(L)) continue;
                const uint64_t r_sq = hub_detail::abs_diff_u64(ti, static_cast<uint64_t>(sq128));
                if (r_sq > 4096ULL && !pi.in_K(r_sq) && !pi.in_S1(r_sq)) continue;

                // Check if H also near-divides any other target T_j
                for (std::size_t j = 0; j < nT; ++j) {
                    if (j == i) continue;
                    uint64_t qj = 0ULL, rj = 0ULL;
                    if (hub_detail::near_multiple_of(candidate_targets[j], H, 2000000ULL, 2048ULL, L, qj, rj)) {
                        double sc = 9.0 + 0.4 * std::log2(static_cast<double>(H));
                        if (r_sq == 0ULL || pi.in_K(r_sq)) sc += 3.0;
                        if (rj == 0ULL || pi.in_K(rj)) sc += 3.0;
                        record_hub(H, static_cast<int>(i), static_cast<int>(j), sc, 3);
                    }
                }
            }
        }

        // S1(K) & D2_local(K) shared divisors: H = round(T_i / q) in S1 U D2_local
        std::unordered_map<uint64_t, std::vector<int>> div_owners;
        div_owners.reserve(256);
        for (std::size_t i = 0; i < nT; ++i) {
            const uint64_t ti = candidate_targets[i];
            if (ti < 64ULL) continue;
            for (uint64_t q = 2ULL; q <= 32ULL; ++q) {
                const uint64_t h = (ti + (q >> 1)) / q;
                if (h < 8ULL || h > L || pi.in_K(h)) continue;
                const u128 p128 = static_cast<u128>(q) * static_cast<u128>(h);
                if (p128 > static_cast<u128>(L)) continue;
                const uint64_t rem = hub_detail::abs_diff_u64(ti, static_cast<uint64_t>(p128));
                if (rem > 1024ULL && !pi.in_K(rem)) continue;
                uint64_t u2 = 0ULL;
                if (pi.in_S1(h) || pi.in_D2_local(h, u2)) {
                    auto& vec = div_owners[h];
                    if (vec.empty() || vec.back() != static_cast<int>(i)) vec.push_back(static_cast<int>(i));
                }
            }
        }
        for (const auto& [h, owners] : div_owners) {
            if (owners.size() >= 2) {
                for (std::size_t k = 1; k < owners.size(); ++k) {
                    record_hub(h, owners[0], owners[k], 11.0, 3);
                }
            }
        }
    }

    // ------------------------------------------------------------------------
    // Source 10D: Pairwise Differences & Midpoints hitting S1 / D2_local
    // ------------------------------------------------------------------------
    {
        const std::size_t n_dm = std::min<std::size_t>(nT, 28);
        for (std::size_t i = 0; i < n_dm; ++i) {
            for (std::size_t j = i + 1; j < n_dm; ++j) {
                uint64_t a = candidate_targets[i], b = candidate_targets[j];
                if (a < b) std::swap(a, b);
                const uint64_t d = a - b;
                uint64_t u2 = 0ULL;
                if (d >= 4ULL && (pi.in_S1(d) || pi.in_D2_local(d, u2))) {
                    record_hub(d, static_cast<int>(i), static_cast<int>(j), 7.0, 4);
                }
                if (((a ^ b) & 1ULL) == 0ULL && a <= L - b) {
                    const uint64_t mid = (a + b) >> 1;
                    if (mid >= 8ULL && (pi.in_S1(mid) || pi.in_D2_local(mid, u2))) {
                        record_hub(mid, static_cast<int>(i), static_cast<int>(j), 7.5, 4);
                    }
                }
            }
        }
    }

    if (hub_map.empty()) return out;

    // Expand coverage of top hubs across all candidate_targets (spots 3..6-target simultaneous compression!)
    std::vector<std::pair<double, uint64_t>> pre_rank;
    pre_rank.reserve(hub_map.size());
    for (const auto& [h, acc] : hub_map) {
        if (acc.count_targets() >= 2) {
            pre_rank.push_back({acc.score + 4.0 * static_cast<double>(acc.count_targets()), h});
        }
    }
    std::sort(pre_rank.begin(), pre_rank.end(), [](const auto& a, const auto& b) {
        return a.first > b.first;
    });
    if (pre_rank.size() > 36) pre_rank.resize(36);

    for (const auto& pr : pre_rank) {
        const uint64_t h = pr.second;
        auto& acc = hub_map[h];
        // Scan all candidate_targets to see if additional targets are near-multiples or 1-op from h
        std::vector<std::pair<double, int>> cov_scored;
        cov_scored.reserve(nT);
        for (std::size_t i = 0; i < nT; ++i) {
            const uint64_t ti = candidate_targets[i];
            const int c = (i < target_excl_costs.size()) ? target_excl_costs[i] : 2;
            const bool already = (i < 64)
                                     ? (((acc.mask_lo >> i) & 1ULL) != 0ULL)
                                     : (std::find(acc.extra_tidx.begin(), acc.extra_tidx.end(),
                                                  static_cast<int>(i)) != acc.extra_tidx.end());
            double t_aff = already ? (10.0 + static_cast<double>(c) * 2.0) : 0.0;
            uint64_t q = 0ULL, rem = 0ULL;
            if (hub_detail::near_multiple_of(ti, h, 64ULL, 1024ULL, L, q, rem)) {
                t_aff = std::max(t_aff, 12.0 + static_cast<double>(c) * 2.2 -
                                            (rem == 0ULL ? 0.0 : (pi.in_K(rem) ? 0.5 : 3.0)));
            } else if (ti > h && (ti % h) == 0ULL) {
                t_aff = std::max(t_aff, 14.0 + static_cast<double>(c) * 2.5);
            } else {
                const uint64_t diff = hub_detail::abs_diff_u64(ti, h);
                if (diff > 0ULL && (pi.in_K(diff) || pi.in_S1(diff))) {
                    t_aff = std::max(t_aff, 13.0 + static_cast<double>(c) * 2.0);
                }
            }
            if (t_aff > 0.0) cov_scored.push_back({t_aff, static_cast<int>(i)});
        }
        if (cov_scored.size() < 2) continue;

        std::sort(cov_scored.begin(), cov_scored.end(), [](const auto& a, const auto& b) {
            return a.first > b.first;
        });
        const int take = std::min<int>(static_cast<int>(cov_scored.size()), max_targets_per_hub);
        HubProposal hp;
        hp.hub = h;
        hp.source_kind = acc.source_kind;
        hp.score = acc.score;
        hp.affected_targets.reserve(static_cast<std::size_t>(take));
        int total_excl = 0;
        for (int k = 0; k < take; ++k) {
            const int tidx = cov_scored[static_cast<std::size_t>(k)].second;
            hp.affected_targets.push_back(candidate_targets[static_cast<std::size_t>(tidx)]);
            total_excl += (static_cast<std::size_t>(tidx) < target_excl_costs.size())
                              ? target_excl_costs[static_cast<std::size_t>(tidx)]
                              : 2;
        }
        hp.score += 3.5 * static_cast<double>(take) + 1.2 * static_cast<double>(total_excl);
        out.push_back(std::move(hp));
    }

    std::sort(out.begin(), out.end(), [](const HubProposal& a, const HubProposal& b) {
        return a.score > b.score;
    });
    if (static_cast<int>(out.size()) > max_proposals) {
        out.resize(static_cast<std::size_t>(max_proposals));
    }
    return out;
}

// ============================================================================
// Move 10 Main Entry Point: Discover & Synthesize Brand-New Shared-Hub Moves
// ============================================================================

inline std::vector<HubInsertCandidate> find_hub_insert_candidates(
    const PuzzleContext& ctx,
    const std::vector<uint64_t>& cur_V,
    const std::vector<int>& target_excl_costs,
    const HubInsertOptions& opts,
    ClosureScratch& sc,
    PoolIndex& pi_work,
    FullDagFactorIndex& ff_work,
    FastRng& rng) {
    std::vector<HubInsertCandidate> results;
    if (ctx.missing_targets.size() < 2) return results;

    ClosureDag cur_dag;
    if (!run_forward_closure(ctx, cur_V, ctx.unique_targets, cur_dag, sc, false)) {
        return results;
    }
    build_dag_children(cur_dag);

    // Collect high-cost private intermediates (fanout == 1) and map each to its owning missing_target
    std::unordered_map<uint64_t, int> tgt_to_midx;
    tgt_to_midx.reserve(ctx.missing_targets.size() * 2 + 8);
    for (std::size_t i = 0; i < ctx.missing_targets.size(); ++i) {
        tgt_to_midx[ctx.missing_targets[i]] = static_cast<int>(i);
    }

    const int N = static_cast<int>(cur_dag.vals.size());
    std::vector<int> owner_tidx(static_cast<std::size_t>(N), -2);  // -2=none, -1=shared, >=0=unique target
    for (int k = static_cast<int>(cur_dag.topo_order.size()) - 1; k >= 0; --k) {
        const int u = cur_dag.topo_order[static_cast<std::size_t>(k)];
        if (cur_dag.is_start[static_cast<std::size_t>(u)]) continue;
        if (cur_dag.is_target[static_cast<std::size_t>(u)]) {
            auto it = tgt_to_midx.find(cur_dag.vals[static_cast<std::size_t>(u)]);
            owner_tidx[static_cast<std::size_t>(u)] = (it != tgt_to_midx.end()) ? it->second : -1;
            continue;
        }
        int own = -2;
        for (int ch : cur_dag.children[static_cast<std::size_t>(u)]) {
            const int co = owner_tidx[static_cast<std::size_t>(ch)];
            if (co == -2) continue;
            if (co == -1) { own = -1; break; }
            if (own == -2) own = co;
            else if (own != co) { own = -1; break; }
        }
        owner_tidx[static_cast<std::size_t>(u)] = own;
    }

    std::vector<std::pair<uint64_t, int>> extra_priv;
    extra_priv.reserve(24);
    for (int u = 0; u < N; ++u) {
        if (cur_dag.is_start[static_cast<std::size_t>(u)] || cur_dag.is_target[static_cast<std::size_t>(u)]) continue;
        if (cur_dag.consumer_count[static_cast<std::size_t>(u)] == 1 &&
            owner_tidx[static_cast<std::size_t>(u)] >= 0 &&
            cur_dag.vals[static_cast<std::size_t>(u)] >= 64ULL) {
            extra_priv.push_back({cur_dag.vals[static_cast<std::size_t>(u)], owner_tidx[static_cast<std::size_t>(u)]});
        }
    }
    if (extra_priv.size() > 16) {
        std::sort(extra_priv.begin(), extra_priv.end(), [](const auto& a, const auto& b) {
            return a.first > b.first;
        });
        extra_priv.resize(16);
    }

    // Build PoolIndex + D2_local on current DAG for hub harvesting
    std::vector<uint64_t> core_vals;
    core_vals.reserve(56);
    {
        std::vector<std::pair<int, uint64_t>> ranked;
        for (int u = 0; u < N; ++u) {
            if (!cur_dag.is_start[static_cast<std::size_t>(u)] &&
                !cur_dag.is_target[static_cast<std::size_t>(u)]) {
                ranked.push_back({cur_dag.consumer_count[static_cast<std::size_t>(u)],
                                  cur_dag.vals[static_cast<std::size_t>(u)]});
            }
        }
        std::sort(ranked.begin(), ranked.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
        for (const auto& r : ranked) {
            if (core_vals.size() >= 48) break;
            core_vals.push_back(r.second);
        }
    }

    pi_work.build(ctx, cur_V, ctx.missing_targets);
    if (opts.enable_d2_local) pi_work.ensure_d2_local(&core_vals, 16384);

    auto proposals = harvest_brand_new_hubs(
        ctx, pi_work, ctx.missing_targets, target_excl_costs,
        extra_priv.empty() ? nullptr : &extra_priv,
        opts.max_targets_per_hub, std::max(opts.max_hubs_to_try * 2, 10), nullptr);
    if (proposals.empty()) return results;

    const int min_saving = opts.allow_neutral ? 0 : 1;
    const uint64_t L = ctx.value_limit;
    std::unordered_set<uint64_t> seen_cand;

    int tried = 0;
    for (const auto& prop : proposals) {
        if (tried >= opts.max_hubs_to_try) break;
        const uint64_t H = prop.hub;
        if (H < 4ULL || H > L) continue;

        DestroyResult dr = destroy_cone(
            ctx, cur_V, prop.affected_targets, {},
            static_cast<int>(prop.affected_targets.size()) + 1, sc);
        if (!dr.ok || dr.destroyed_targets.size() < 2) continue;
        if (dr.freed_ops < static_cast<int>(dr.destroyed_targets.size()) + 2) continue;

        ++tried;
        pi_work.build(ctx, dr.surviving_pool, dr.destroyed_targets);
        if (pi_work.in_K(H)) continue;  // already present in surviving pool
        if (opts.enable_d2_local) pi_work.ensure_d2_local(&core_vals, 16384);
        if (opts.enable_shifted_factor) {
            ff_work.build(ctx, dr.surviving_pool, &core_vals, true);
        }

        // Step 1: Synthesize brand-new hub H from surviving_pool
        const int max_h_cost = std::min(
            opts.max_hub_build_cost,
            dr.freed_ops - static_cast<int>(dr.destroyed_targets.size()) - min_saving);
        if (max_h_cost < 1) continue;

        std::vector<uint64_t> h_add;
        if (pi_work.in_S1(H)) {
            h_add = {H};
        } else if (max_h_cost >= 2) {
            uint64_t u2 = 0ULL;
            if (pi_work.in_D2_local(H, u2)) {
                h_add = {u2, H};
            } else if (check_cost2_fast(pi_work, H, nullptr, false, u2)) {
                h_add = {u2, H};
            }
        }
        if (h_add.empty() && max_h_cost >= 3) {
            RebuildOptions hro;
            hro.max_cost = max_h_cost;
            hro.strict_tabu = false;
            hro.enable_layer3b = true;
            hro.full_layer3b = (max_h_cost == 3);
            hro.enable_layer4 = (max_h_cost >= 4);
            hro.enable_d2_mitm = false;
            hro.enable_d2_local = opts.enable_d2_local;
            hro.enable_beam = false;
            hro.max_returned = 1;
            auto hc = rebuild_single_target(pi_work, H, hro, nullptr, rng);
            if (!hc.empty()) h_add = std::move(hc[0].added);
        }
        if (h_add.empty() && opts.enable_shifted_factor && max_h_cost >= 3) {
            ShiftedFactorOptions sfo;
            sfo.max_shifts = 12;
            sfo.max_div_lifts = 2;
            sfo.max_div_shifts = 4;
            sfo.max_s1_shifts = 2;
            sfo.enable_three_factor = true;
            sfo.enable_two_level = false;
            sfo.rho_r_cap = (1ULL << 12);
            sfo.max_returned = 1;
            auto scands = ff_work.solve_shifted_factor(H, max_h_cost, sfo, rng, nullptr);
            if (!scands.empty()) h_add = std::move(scands[0].added);
        }
        if (h_add.empty()) continue;

        // Step 2: Rebuild all destroyed targets over K U h_add (try 2 orderings: smallest-first & smallest-residual-to-H)
        const int max_total = dr.freed_ops - min_saving;
        if (static_cast<int>(h_add.size()) + static_cast<int>(dr.destroyed_targets.size()) > max_total) continue;

        std::vector<std::vector<uint64_t>> ords;
        {
            std::vector<uint64_t> ord_res = dr.destroyed_targets;
            std::sort(ord_res.begin(), ord_res.end(), [&](uint64_t a, uint64_t b) {
                uint64_t qa = 0, ra = L, qb = 0, rb = L;
                hub_detail::near_multiple_of(a, H, 1000000ULL, L, L, qa, ra);
                hub_detail::near_multiple_of(b, H, 1000000ULL, L, L, qb, rb);
                if (ra != rb) return ra < rb;
                return a < b;
            });
            ords.push_back(std::move(ord_res));

            std::vector<uint64_t> ord_asc = dr.destroyed_targets;
            std::sort(ord_asc.begin(), ord_asc.end());
            if (ord_asc != ords[0]) ords.push_back(std::move(ord_asc));
        }

        int best_cost = max_total + 1;
        std::vector<uint64_t> best_added;

        for (const auto& ord : ords) {
            pi_work.clear_overlay();
            pi_work.add_overlay_values(h_add);
            if (opts.enable_shifted_factor) {
                ff_work.clear_overlay();
                ff_work.add_overlay_values(h_add);
            }

            std::vector<uint64_t> total_added = h_add;
            bool ok = true;
            for (std::size_t ti = 0; ti < ord.size(); ++ti) {
                const uint64_t tv = ord[ti];
                if (pi_work.in_K(tv)) continue;
                const int rem_t = static_cast<int>(ord.size() - ti - 1);
                const int bud = best_cost - 1 - static_cast<int>(total_added.size()) - rem_t;
                if (bud < 1) { ok = false; break; }

                std::vector<uint64_t> best_s;
                // 2a. Fast H-assisted direct synthesis
                std::vector<uint64_t> hdir;
                if (hub_detail::try_direct_from_hub(pi_work, H, tv, std::min(bud, 5), hdir)) {
                    best_s = std::move(hdir);
                }

                // 2b. Rebuilder over K U overlay (with D2_local!)
                const int rb_bud = best_s.empty()
                                       ? std::min(bud, 8)
                                       : std::min(bud, static_cast<int>(best_s.size()) - 1);
                if (rb_bud >= 1) {
                    RebuildOptions ro;
                    ro.max_cost = rb_bud;
                    ro.strict_tabu = false;
                    ro.enable_layer3b = (rb_bud >= 3);
                    ro.full_layer3b = (rb_bud == 3);
                    ro.enable_layer4 = (rb_bud >= 4);
                    ro.enable_d2_mitm = (rb_bud >= 4 && cur_V.size() < 220);
                    ro.enable_d2_local = opts.enable_d2_local;
                    ro.enable_beam = false;
                    ro.max_returned = 1;
                    auto rc = rebuild_single_target(pi_work, tv, ro, nullptr, rng);
                    if (!rc.empty() && (best_s.empty() || rc[0].added.size() < best_s.size())) {
                        best_s = std::move(rc[0].added);
                    }
                }

                // 2c. Shifted Pollard-Rho over K U overlay
                if (opts.enable_shifted_factor) {
                    const int sf_bud = best_s.empty()
                                           ? std::min(bud, 8)
                                           : std::min(bud, static_cast<int>(best_s.size()) - 1);
                    if (sf_bud >= 2) {
                        ShiftedFactorOptions sfo;
                        sfo.max_shifts = 12;
                        sfo.max_div_lifts = 2;
                        sfo.max_div_shifts = 4;
                        sfo.max_s1_shifts = 2;
                        sfo.enable_three_factor = true;
                        sfo.enable_two_level = false;
                        sfo.rho_r_cap = (1ULL << 12);
                        sfo.max_returned = 1;
                        auto scands = ff_work.solve_shifted_factor(tv, sf_bud, sfo, rng, nullptr);
                        if (!scands.empty() && (best_s.empty() || scands[0].added.size() < best_s.size())) {
                            best_s = std::move(scands[0].added);
                        }
                    }
                }

                if (best_s.empty()) { ok = false; break; }
                pi_work.add_overlay_values(best_s);
                if (opts.enable_shifted_factor) ff_work.add_overlay_values(best_s);
                total_added.insert(total_added.end(), best_s.begin(), best_s.end());
            }

            pi_work.clear_overlay();
            if (opts.enable_shifted_factor) ff_work.clear_overlay();

            if (ok) {
                // Deduplicate against surviving pool
                std::vector<uint64_t> clean;
                clean.reserve(total_added.size());
                for (uint64_t v : total_added) {
                    if (v == 0ULL || v > L) { ok = false; break; }
                    if (pi_work.K_set.contains(v)) continue;
                    if (std::find(clean.begin(), clean.end(), v) == clean.end()) clean.push_back(v);
                }
                if (ok && static_cast<int>(clean.size()) < best_cost) {
                    best_cost = static_cast<int>(clean.size());
                    best_added = std::move(clean);
                }
            }
        }

        if (!best_added.empty() && best_cost <= max_total) {
            std::vector<uint64_t> cand_V = dr.surviving_pool;
            cand_V.insert(cand_V.end(), best_added.begin(), best_added.end());
            std::sort(cand_V.begin(), cand_V.end());
            cand_V.erase(std::unique(cand_V.begin(), cand_V.end()), cand_V.end());
            const int sav = static_cast<int>(cur_V.size()) - static_cast<int>(cand_V.size());
            if (sav >= min_saving) {
                const uint64_t zh = compute_zobrist(cand_V);
                if (seen_cand.insert(zh).second) {
                    results.push_back(HubInsertCandidate{
                        std::move(cand_V), H, sav,
                        static_cast<int>(dr.destroyed_targets.size()),
                        prop.source_kind});
                }
            }
        }
    }

    std::sort(results.begin(), results.end(), [](const HubInsertCandidate& a, const HubInsertCandidate& b) {
        if (a.net_saving != b.net_saving) return a.net_saving > b.net_saving;
        return a.targets_compressed > b.targets_compressed;
    });
    if (static_cast<int>(results.size()) > opts.max_returned) {
        results.resize(static_cast<std::size_t>(opts.max_returned));
    }
    return results;
}

}  // namespace triwalk
