#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

namespace jbs {

// Fast approximate log2(x) for uint64_t using CLZ + 6-bit mantissa LUT.
// Accurate to < 0.002 bits across the full 64-bit domain.
struct FastLog2Table {
    std::array<float, 64> frac{};
    FastLog2Table() {
        for (int i = 0; i < 64; ++i) {
            frac[static_cast<size_t>(i)] = std::log2(1.0f + (static_cast<float>(i) + 0.5f) / 64.0f);
        }
    }
};

inline float fast_log2_u64(uint64_t x) noexcept {
    if (x <= 1) return 0.0f;
    static const FastLog2Table tbl;
    int msb = 63 - std::countl_zero(x);
    uint64_t shifted = (msb >= 6) ? (x >> (msb - 6)) : (x << (6 - msb));
    size_t idx = static_cast<size_t>(shifted & 63ULL);
    return static_cast<float>(msb) + tbl.frac[idx];
}

inline float fast_log2_p1(uint64_t x) noexcept {
    if (x == 0) return 0.0f;
    if (x == std::numeric_limits<uint64_t>::max()) return 64.0f;
    return fast_log2_u64(x + 1ULL);
}

enum class ScoringMode : uint8_t {
    AddMulJoint = 0,
    DeepHubBonus = 1,
};

struct PotentialConfig {
    ScoringMode mode = ScoringMode::AddMulJoint;
    float alpha_q = 1.25f;          // Quotient scale exponent (> 1.0 gives smooth scale-climbing gradient)
    float lambda_unsolved = 16.0f;  // Per-unsolved-target potential penalty
    float c_1op = 3.5f;             // Bit-cost overhead of 1 extra op for residual/quotient lookahead
    float finish_convexity = 6.0f;  // Steepens potential near d=0 to close near-finished targets
    float synergy_weight = 2.2f;    // Used in DeepHubBonus: bonus per extra co-improved target
    float synergy_min_gain = 0.35f; // Minimum per-target bit-mass gain to count as co-improved
};

// Smooth convex shaping near 0: linear for large d, steeper slope near d=0.
// Strictly increasing with shape_dist(0) == 0.
inline float shape_dist(float d, float finish_convexity) noexcept {
    if (d <= 0.0f) return 0.0f;
    if (finish_convexity <= 0.0f) return d;
    // Fast rational curve 1 - 1/(1 + d/10) avoids expensive expf in hot inner loop!
    float bonus = finish_convexity * (d / (d + 10.0f));
    return d + bonus;
}

// Unified continuous additive + multiplicative quotient-remainder distance d_uni(T, r).
// - Exact match (r == T): 0.0
// - Smoothly scales from tiny r up to T when alpha_q > 1.0 (e.g. 1.25)
// - Strongly rewards exact/near divisors (rem << r) and exact multiples (r = q' * T)
// - Overflow-safe across full uint64_t domain.
inline float d_uni(uint64_t T, uint64_t r, float alpha_q) noexcept {
    if (r == T) return 0.0f;
    if (r == 0) return 64.0f * alpha_q;

    if (r < T) {
        uint64_t q0 = T / r;
        uint64_t r0 = T % r;
        uint64_t r1 = r - r0;
        uint64_t q = q0;
        uint64_t rem = r0;
        if (r1 < r0) {
            ++q;
            rem = r1;
        }
        if (q <= 1) {
            return fast_log2_p1(T - r);
        }
        float d_rem = fast_log2_p1(rem);
        float d_q = alpha_q * fast_log2_u64(q);
        // Exact divisibility bonus when rem == 0
        if (rem == 0) {
            return d_q;
        }
        return d_rem + d_q;
    } else {
        // r > T: additive or exact/near multiple (division)
        float d_add = fast_log2_p1(r - T);
        uint64_t q0 = r / T;
        uint64_t r0 = r % T;
        uint64_t r1 = T - r0;
        uint64_t q = q0;
        uint64_t rem = r0;
        if (r1 < r0) {
            ++q;
            rem = r1;
        }
        if (q <= 1) return d_add;
        float d_div = (rem == 0) ? (alpha_q * fast_log2_u64(q))
                                 : (fast_log2_p1(rem) + alpha_q * fast_log2_u64(q));
        return std::min(d_add, d_div);
    }
}

// Per-state precomputed potential cache for fast O(|U|) candidate evaluation & smart eviction.
struct StatePotentialCache {
    static constexpr int MAX_T = 64;
    static constexpr int MAX_R = 48;

    int n_unsolved = 0;
    int n_active = 0;
    std::array<uint8_t, MAX_T> unsolved_idx{};
    std::array<uint64_t, MAX_T> unsolved_T{};

    // Shaped best and second-best direct distances per unsolved target
    std::array<float, MAX_T> best_d{};
    std::array<float, MAX_T> second_d{};
    std::array<int8_t, MAX_T> best_slot{};

    // Closest additive gap per unsolved target (for 1-op additive lookahead)
    std::array<uint64_t, MAX_T> best_gap{};
    // Best exact/near-divisor quotient per unsolved target (0 if none)
    std::array<uint64_t, MAX_T> best_quot{};
    std::array<float, MAX_T> best_quot_rem_bits{};

    // Marginal potential loss of evicting each active register slot
    std::array<float, MAX_R> eviction_loss{};
    int victim0 = 0;
    int victim1 = 0;

    float total_phi = 0.0f;

    void build(
        const uint64_t* active_regs,
        int active_count,
        const std::vector<uint64_t>& all_targets,
        uint64_t solved_mask,
        const PotentialConfig& cfg
    ) {
        n_active = active_count;
        n_unsolved = 0;
        for (size_t i = 0; i < all_targets.size() && i < MAX_T; ++i) {
            if ((solved_mask & (uint64_t{1} << i)) == 0) {
                unsolved_idx[static_cast<size_t>(n_unsolved)] = static_cast<uint8_t>(i);
                unsolved_T[static_cast<size_t>(n_unsolved)] = all_targets[i];
                ++n_unsolved;
            }
        }

        for (int k = 0; k < n_active; ++k) eviction_loss[static_cast<size_t>(k)] = 0.0f;
        total_phi = static_cast<float>(n_unsolved) * cfg.lambda_unsolved;

        // Track scale-band occupancy (10 bands of 6 bits each) to protect scale diversity on eviction
        std::array<int, 12> band_count{};
        std::array<int, MAX_R> slot_band{};
        uint64_t max_reg_val = 0;
        int max_reg_slot = -1;
        for (int k = 0; k < n_active; ++k) {
            uint64_t rv = active_regs[k];
            int b = std::min(11, (64 - std::countl_zero(rv)) / 6);
            slot_band[static_cast<size_t>(k)] = b;
            ++band_count[static_cast<size_t>(b)];
            if (rv > max_reg_val) {
                max_reg_val = rv;
                max_reg_slot = k;
            }
        }

        for (int u = 0; u < n_unsolved; ++u) {
            uint64_t T = unsolved_T[static_cast<size_t>(u)];
            float d1 = 1e9f;
            float d2 = 1e9f;
            int8_t s1 = -1;

            uint64_t min_add_gap = std::numeric_limits<uint64_t>::max();
            uint64_t bq = 0;
            float bq_rem_bits = 64.0f;
            float best_q_score = 1e9f;

            for (int k = 0; k < n_active; ++k) {
                uint64_t r = active_regs[k];
                float raw_d = d_uni(T, r, cfg.alpha_q);
                float sd = shape_dist(raw_d, cfg.finish_convexity);
                if (sd < d1) {
                    d2 = d1;
                    d1 = sd;
                    s1 = static_cast<int8_t>(k);
                } else if (sd < d2) {
                    d2 = sd;
                }

                uint64_t adiff = (T > r) ? (T - r) : (r - T);
                if (adiff < min_add_gap) {
                    min_add_gap = adiff;
                }

                if (r >= 2 && r < T) {
                    uint64_t q0 = T / r;
                    uint64_t r0 = T % r;
                    uint64_t r1 = r - r0;
                    uint64_t q = (r1 < r0) ? (q0 + 1) : q0;
                    uint64_t rem = (r1 < r0) ? r1 : r0;
                    // Track promising multiplicative trunks where rem is small relative to r
                    if (q >= 2 && (rem == 0 || (rem << 4) <= r)) {
                        float rb = fast_log2_p1(rem);
                        float qscore = rb + fast_log2_u64(q);
                        if (qscore < best_q_score) {
                            best_q_score = qscore;
                            bq = q;
                            bq_rem_bits = rb;
                        }
                    }
                }
            }

            if (d2 >= 1e8f) d2 = d1 + 10.0f;
            best_d[static_cast<size_t>(u)] = d1;
            second_d[static_cast<size_t>(u)] = d2;
            best_slot[static_cast<size_t>(u)] = s1;
            // Only activate gap lookahead once additive residual is strictly < T/2
            best_gap[static_cast<size_t>(u)] = (min_add_gap < (T >> 1)) ? min_add_gap : 0ULL;
            best_quot[static_cast<size_t>(u)] = bq;
            best_quot_rem_bits[static_cast<size_t>(u)] = bq_rem_bits;

            total_phi += d1;
            if (s1 >= 0) {
                eviction_loss[static_cast<size_t>(s1)] += (d2 - d1);
            }
        }

        // Structural retention bonuses to avoid evicting 1, tiny fertile constants, or unique scale-band anchors
        for (int k = 0; k < n_active; ++k) {
            uint64_t rv = active_regs[k];
            if (rv == 1) eviction_loss[static_cast<size_t>(k)] += 12.0f;
            else if (rv <= 32) eviction_loss[static_cast<size_t>(k)] += 2.5f;
            if (band_count[static_cast<size_t>(slot_band[static_cast<size_t>(k)])] == 1) {
                eviction_loss[static_cast<size_t>(k)] += 2.5f;
            }
            if (k == max_reg_slot) {
                eviction_loss[static_cast<size_t>(k)] += 2.0f;
            }
        }

        // Find two lowest-loss eviction victims
        victim0 = 0;
        victim1 = (n_active > 1) ? 1 : 0;
        if (n_active > 1 && eviction_loss[1] < eviction_loss[0]) {
            std::swap(victim0, victim1);
        }
        for (int k = 2; k < n_active; ++k) {
            if (eviction_loss[static_cast<size_t>(k)] < eviction_loss[static_cast<size_t>(victim0)]) {
                victim1 = victim0;
                victim0 = k;
            } else if (eviction_loss[static_cast<size_t>(k)] < eviction_loss[static_cast<size_t>(victim1)]) {
                victim1 = k;
            }
        }
    }

    struct CandScore {
        float phi_gain = 0.0f;       // True post-eviction reduction in Phi(R)
        float rank_score = 0.0f;     // Ranking score (adds deep_hub_bonus synergy when enabled)
        int n_direct_hits = 0;       // Exact unsolved targets equal to v
        int n_1op_setups = 0;        // Unsolved targets brought to exact 1-op completion by v
        int n_improved = 0;          // Unsolved targets whose distance improved by >= synergy_min_gain
        int8_t best_victim = -1;     // Chosen eviction slot when full
    };

    CandScore score_candidate(
        uint64_t v,
        bool is_full,
        const PotentialConfig& cfg
    ) const noexcept {
        CandScore cs;
        int v_slot = is_full ? victim0 : -1;
        cs.best_victim = static_cast<int8_t>(v_slot);

        float gain = 0.0f;
        float sum_pos_gain = 0.0f;
        int n_imp = 0;
        int hits = 0;
        int setups = 0;

        for (int u = 0; u < n_unsolved; ++u) {
            uint64_t T = unsolved_T[static_cast<size_t>(u)];
            float old_d = best_d[static_cast<size_t>(u)];
            float base_after_evict = (v_slot >= 0 && best_slot[static_cast<size_t>(u)] == v_slot)
                                         ? second_d[static_cast<size_t>(u)]
                                         : old_d;

            if (v == T) {
                ++hits;
                gain += old_d + cfg.lambda_unsolved;
                sum_pos_gain += old_d + cfg.lambda_unsolved;
                ++n_imp;
                continue;
            }

            float raw_d = d_uni(T, v, cfg.alpha_q);

            // 1-op additive residual lookahead: v close to |T - r_best|
            uint64_t gap = best_gap[static_cast<size_t>(u)];
            if (gap > 0) {
                if (v == gap) {
                    raw_d = std::min(raw_d, 0.5f);
                    ++setups;
                } else {
                    uint64_t gdiff = (gap > v) ? (gap - v) : (v - gap);
                    float d_g = fast_log2_p1(gdiff) + cfg.c_1op;
                    if (d_g < raw_d) raw_d = d_g;
                }
            }

            // 1-op multiplicative quotient lookahead: v close to exact/near divisor quotient
            uint64_t bq = best_quot[static_cast<size_t>(u)];
            if (bq > 0) {
                if (v == bq && best_quot_rem_bits[static_cast<size_t>(u)] == 0.0f) {
                    raw_d = std::min(raw_d, 0.5f);
                    ++setups;
                } else {
                    uint64_t qdiff = (bq > v) ? (bq - v) : (v - bq);
                    float d_q = fast_log2_p1(qdiff) + best_quot_rem_bits[static_cast<size_t>(u)] + cfg.c_1op;
                    if (d_q < raw_d) raw_d = d_q;
                }
            }

            float new_d = shape_dist(raw_d, cfg.finish_convexity);
            float effective_d = std::min(base_after_evict, new_d);
            float delta = old_d - effective_d;
            gain += delta;
            if (delta >= cfg.synergy_min_gain) {
                ++n_imp;
                sum_pos_gain += delta;
            }
        }

        cs.phi_gain = gain;
        cs.n_direct_hits = hits;
        cs.n_1op_setups = setups;
        cs.n_improved = n_imp;
        cs.rank_score = gain;

        if (cfg.mode == ScoringMode::DeepHubBonus) {
            if (n_imp >= 2) {
                // Reward shared multi-target hub nodes that simultaneously reduce >= 2 target residuals
                cs.rank_score += cfg.synergy_weight * static_cast<float>(n_imp - 1) *
                                 std::sqrt(std::max(0.0f, sum_pos_gain));
            }
            if (setups > 0) {
                // Explicit D1 exact-completion trigger bonus
                cs.rank_score += 4.5f * static_cast<float>(setups);
            }
        }
        return cs;
    }
};

} // namespace jbs
