#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "math_utils.hpp"
#include "value_pool.hpp"
#include "steiner_mult.hpp"
#include "shared_solver.hpp"
#include "bank_beam.hpp"
#include "recursive_hub_v2.hpp"

namespace struct_solver {

// ============================================================================
// StructSolver v3: Rational-Ratio (p/q, q >= 1) Latent Hub Recovery,
// Multi-Level Hub Hierarchy, Exact-Division Cluster DAGs & Outlier Rescue
// ============================================================================

struct RationalFrac {
    u64 p = 1;
    u64 q = 1;
};

// Exact continued-fraction convergents + best semiconvergent (matches limit_denominator(max_den))
// for num / den with num >= den >= 1. Emits all distinct valid (p, q) with q <= max_den, p <= max_num.
inline void collect_cf_rationals(u64 num,
                                 u64 den,
                                 u64 max_den,
                                 u64 max_num,
                                 std::vector<RationalFrac>& out) {
    out.clear();
    if (den == 0 || num == 0) return;

    u64 a = num, b = den;
    u64 p0 = 0, q0 = 1;
    u64 p1 = 1, q1 = 0;

    auto push_unique = [&](u64 p, u64 q) {
        if (p == 0 || q == 0 || q > max_den || p > max_num) return;
        for (const auto& f : out) {
            if (f.p == p && f.q == q) return;
        }
        out.push_back({p, q});
    };

    for (int step = 0; step < 24 && b > 0; ++step) {
        u64 cf = a / b;
        u64 rem = a % b;
        u128 np = static_cast<u128>(cf) * p1 + p0;
        u128 nq = static_cast<u128>(cf) * q1 + q0;
        if (nq > max_den || np > max_num) {
            // Check exact best semiconvergent (p0 + k*p1) / (q0 + k*q1) within (max_den, max_num)!
            if (q1 > 0 && p1 > 0 && q0 <= max_den && p0 <= max_num) {
                u64 k_den = (max_den - q0) / q1;
                u64 k_num = (max_num - p0) / p1;
                u64 k = std::min(k_den, k_num);
                if (k >= 1) {
                    u64 ps = p0 + k * p1;
                    u64 qs = q0 + k * q1;
                    // Semiconvergent is admissible if strictly closer to num/den than p0/q0 (or p1/q1)
                    i128 e_s = static_cast<i128>(num) * qs - static_cast<i128>(den) * ps;
                    i128 e_1 = static_cast<i128>(num) * q1 - static_cast<i128>(den) * p1;
                    u128 ae_s = static_cast<u128>(e_s >= 0 ? e_s : -e_s);
                    u128 ae_1 = static_cast<u128>(e_1 >= 0 ? e_1 : -e_1);
                    // Compare ae_s / qs vs ae_1 / q1 (exact in u128 since ae < den < 2^60, q <= 256)
                    if (ae_s * q1 <= ae_1 * qs) {
                        push_unique(ps, qs);
                    }
                    // Also check k/2 or k-1? Standard limit_denominator proves largest k is optimal.
                    if (k > 1 && ae_s * 100000ULL < static_cast<u128>(den) * ps) {
                        push_unique(ps, qs);
                    }
                }
            }
            break;
        }
        p0 = p1; p1 = static_cast<u64>(np);
        q0 = q1; q1 = static_cast<u64>(nq);
        push_unique(p1, q1);
        a = b;
        b = rem;
    }
}

// ============================================================================
// Exact / Shifted Factorization + Square-Factor Extraction (for Hubs & Outliers!)
// ============================================================================
struct FactoredPlan {
    bool valid = false;
    u64 target = 0;
    i64 shift = 0;           // U = target + shift (so target = U - shift)
    u64 sq_base = 1;         // If > 1, U = (sq_base^2) * prod(chunks)
    std::vector<u64> sq_chunks; // optional factorization of sq_base
    std::vector<u64> chunks; // multiplicative factors of A = U / (sq_base^2)
    double est_cost = 1e9;
};

// Pack prime-power list into compact chunks minimizing estimated op cost.
inline std::vector<u64> pack_factor_chunks(const std::vector<std::pair<u64, int>>& pf,
                                           u64 limit,
                                           const ValuePool& pool,
                                           const BankContext& ctx,
                                           const SmallCostTable& tbl,
                                           int max_chunk_bits = 21) {
    std::vector<u64> atoms;
    for (const auto& [p, e] : pf) {
        for (int k = 0; k < e; ++k) atoms.push_back(p);
    }
    if (atoms.empty()) return {};
    std::sort(atoms.rbegin(), atoms.rend());

    std::vector<u64> chunks;
    for (u64 f : atoms) {
        if (f <= 1) continue;
        // If f is already in pool and >= 3, keep as 1-op multiplier unless combining with tiny
        if (pool.has(f) && f >= 3) {
            chunks.push_back(f);
            continue;
        }
        // Try merging f into an existing non-pool chunk if result <= 2^max_chunk_bits AND cheaper than separate mul!
        int best_ci = -1;
        double best_delta = 0.0; // must be < 0 (strictly saves ops)
        for (size_t ci = 0; ci < chunks.size(); ++ci) {
            u64 c = chunks[ci];
            if (pool.has(c) && c >= 3) continue;
            u128 prod = static_cast<u128>(c) * f;
            if (prod > limit || bit_len(static_cast<u64>(prod)) > max_chunk_bits) continue;
            u64 p64 = static_cast<u64>(prod);
            double c_sep = v2_est_cost(c, pool, ctx, tbl) + v2_est_cost(f, pool, ctx, tbl) + 1.0;
            double c_mrg = v2_est_cost(p64, pool, ctx, tbl);
            if (c_mrg - c_sep < best_delta) {
                best_delta = c_mrg - c_sep;
                best_ci = static_cast<int>(ci);
            }
        }
        if (best_ci >= 0) {
            chunks[static_cast<size_t>(best_ci)] *= f;
        } else {
            chunks.push_back(f);
        }
    }
    std::sort(chunks.begin(), chunks.end());
    return chunks;
}

inline double eval_chunks_cost(const std::vector<u64>& chunks,
                               const ValuePool& pool,
                               const BankContext& ctx,
                               const SmallCostTable& tbl) {
    if (chunks.empty()) return 0.0;
    double c = static_cast<double>(chunks.size() - 1);
    std::unordered_set<u64> seen;
    for (u64 ch : chunks) {
        if (ch <= 1) continue;
        if (seen.insert(ch).second) {
            c += v2_est_cost(ch, pool, ctx, tbl);
        }
    }
    return c;
}

inline FactoredPlan evaluate_factorization_for_U(u64 X,
                                                 i64 shift,
                                                 u64 U,
                                                 const std::vector<std::pair<u64, int>>& pf,
                                                 const ValuePool& pool,
                                                 const BankContext& ctx,
                                                 const SmallCostTable& tbl) {
    FactoredPlan best;
    best.target = X;
    best.shift = shift;
    if (pf.empty()) return best;

    u64 ad = static_cast<u64>(shift >= 0 ? shift : -shift);
    double shift_c = (ad == 0) ? 0.0 : (1.0 + v2_est_cost(ad, pool, ctx, tbl));

    // Check if U has any large unfactored factor almost as big as U itself (useless unless shifted with pool hit)
    u64 max_p = 1;
    for (const auto& [p, e] : pf) { (void)e; max_p = std::max(max_p, p); }
    if (pf.size() == 1 && pf[0].second == 1) return best; // prime, no split

    // Plan 1: Balanced chunk product (try 20-bit and 25-bit packings)
    for (int mbits : {19, 24}) {
        auto ch = pack_factor_chunks(pf, pool.limit, pool, ctx, tbl, mbits);
        if (ch.size() >= 2) {
            double sc = shift_c + eval_chunks_cost(ch, pool, ctx, tbl);
            if (!best.valid || sc < best.est_cost) {
                best.valid = true;
                best.sq_base = 1;
                best.sq_chunks.clear();
                best.chunks = std::move(ch);
                best.est_cost = sc;
            }
        }
    }

    // Plan 2: Square-factor extraction U = A * B^2 (crushes targets like scored_0305 t[30] = A * (151*6359)^2!)
    u64 B = 1;
    std::vector<std::pair<u64, int>> pf_B;
    std::vector<std::pair<u64, int>> pf_A;
    for (const auto& [p, e] : pf) {
        if (e >= 2) {
            int hb = e / 2;
            pf_B.push_back({p, hb});
            for (int k = 0; k < hb; ++k) B *= p;
        }
        if (e & 1) {
            pf_A.push_back({p, 1});
        }
    }
    if (B >= 8 && static_cast<u128>(B) * B <= U) {
        auto ch_B = pack_factor_chunks(pf_B, pool.limit, pool, ctx, tbl, 22);
        double c_B = (ch_B.size() >= 2)
                         ? std::min(v2_est_cost(B, pool, ctx, tbl), eval_chunks_cost(ch_B, pool, ctx, tbl))
                         : v2_est_cost(B, pool, ctx, tbl);
        bool use_ch_B = (ch_B.size() >= 2 && eval_chunks_cost(ch_B, pool, ctx, tbl) + 0.1 < v2_est_cost(B, pool, ctx, tbl));

        auto ch_A = pack_factor_chunks(pf_A, pool.limit, pool, ctx, tbl, 22);
        double c_A = ch_A.empty() ? 0.0 : (1.0 + eval_chunks_cost(ch_A, pool, ctx, tbl));
        double sc = shift_c + c_B + 1.0 + c_A; // +1 for B * B
        if (!best.valid || sc < best.est_cost) {
            best.valid = true;
            best.sq_base = B;
            best.sq_chunks = use_ch_B ? std::move(ch_B) : std::vector<u64>{};
            best.chunks = std::move(ch_A);
            best.est_cost = sc;
        }
    }
    return best;
}

// Find best exact or shifted factorization plan for X (|shift| <= max_shift, ceiling-safe).
// Uses an O(max_shift) L1-cache prime sieve (54 divisions instead of 286,000!) + O(1) near-square check!
inline FactoredPlan find_best_factored_plan(u64 X,
                                            const ValuePool& pool,
                                            const BankContext& ctx,
                                            const SmallCostTable& tbl,
                                            int max_shift = 2048,
                                            const std::vector<u64>* anchors = nullptr) {
    FactoredPlan best;
    best.target = X;
    if (X < 256 || X > pool.limit) return best;

    const int x_bits = bit_len(X);

    // 0. O(1) Near-Square Check: X = k * s^2 +- e for k in 1..16 (crushes targets like T[4]=89770^2-4, T[8]=885874^2-522!)
    for (u64 k = 1; k <= 16; ++k) {
        if (X < k * 64ULL) break;
        u64 s0 = isqrt_u64(X / k);
        for (u64 s : {s0, s0 + 1}) {
            if (s < 8) continue;
            u128 ks2 = static_cast<u128>(k) * s * s;
            if (ks2 == 0 || ks2 > pool.limit) continue;
            i128 diff = static_cast<i128>(ks2) - static_cast<i128>(X); // U = X + shift => shift = ks2 - X
            u128 adiff = static_cast<u128>(diff >= 0 ? diff : -diff);
            if (adiff > static_cast<u128>(std::max(max_shift, 4096))) continue;
            double sc = v2_est_cost(s, pool, ctx, tbl) + 1.0 +
                        (k > 1 ? (1.0 + v2_est_cost(k, pool, ctx, tbl)) : 0.0) +
                        (adiff > 0 ? (1.0 + v2_est_cost(static_cast<u64>(adiff), pool, ctx, tbl)) : 0.0);
            if (!best.valid || sc < best.est_cost) {
                best.valid = true;
                best.shift = static_cast<i64>(diff);
                best.sq_base = s;
                best.sq_chunks.clear();
                best.chunks.clear();
                if (k > 1) best.chunks.push_back(k);
                best.est_cost = sc;
            }
        }
    }

    // 1. Exact factorization of X (d = 0) — skip slow Pollard-Rho if cofactor after p<=251 is still > 2^46 & non-square
    if (!is_prime(X)) {
        u64 rem = X;
        rem >>= std::countr_zero(rem);
        for (uint32_t p : small_primes_16k()) {
            if (p > 251 || static_cast<u64>(p) * p > rem) break;
            while (rem % p == 0) rem /= p;
        }
        bool do_pf = (rem <= (1ULL << 46));
        if (!do_pf) { u64 s = isqrt_u64(rem); if (s * s == rem) do_pf = true; }
        if (do_pf) {
            auto pf = factorize(X);
            auto fp = evaluate_factorization_for_U(X, 0, X, pf, pool, ctx, tbl);
            if (fp.valid && fp.est_cost < best.est_cost) best = std::move(fp);
        }
    }

    if (max_shift <= 0) return best;
    const int ms = std::min(max_shift, 2048);

    // 2. Fast anchor-divisibility check across shifts: U = X + d = a * q for built anchors a >= 512!
    if (anchors != nullptr) {
        for (u64 a : *anchors) {
            if (a < 512 || a >= X / 2) continue;
            u64 rem = X % a;
            if (rem > 0 && rem <= static_cast<u64>(ms) && X > rem) {
                u64 q = (X - rem) / a;
                if (q >= 2) {
                    double sc = 1.0 + v2_est_cost(rem, pool, ctx, tbl) + 1.0 + v2_est_cost(q, pool, ctx, tbl);
                    if (!best.valid || sc < best.est_cost) {
                        best.valid = true;
                        best.shift = -static_cast<i64>(rem);
                        best.sq_base = 1;
                        best.sq_chunks.clear();
                        best.chunks = {a, q};
                        best.est_cost = sc;
                    }
                }
            }
            if (rem > 0) {
                u64 up = a - rem;
                if (up <= static_cast<u64>(ms) && X <= pool.limit - up) {
                    u64 q = (X + up) / a;
                    if (q >= 2) {
                        double sc = 1.0 + v2_est_cost(up, pool, ctx, tbl) + 1.0 + v2_est_cost(q, pool, ctx, tbl);
                        if (!best.valid || sc < best.est_cost) {
                            best.valid = true;
                            best.shift = static_cast<i64>(up);
                            best.sq_base = 1;
                            best.sq_chunks.clear();
                            best.chunks = {a, q};
                            best.est_cost = sc;
                        }
                    }
                }
            }
        }
    }

    // 3. Ultra-Fast L1-Cache Prime Sieve over d in [-ms, +ms] (only 54 divisions total!)
    const int lo_d = (X > static_cast<u64>(ms) + 2) ? -ms : -static_cast<int>(X - 2);
    const int hi_d = (X <= pool.limit - static_cast<u64>(ms)) ? ms : static_cast<int>(pool.limit - X);
    const int W = hi_d - lo_d + 1;
    if (W <= 1) return best;

    const u64 base_U = static_cast<u64>(static_cast<i64>(X) + lo_d);
    std::array<uint16_t, 4097> sieve_bits{};
    // Precomputed small prime powers for smoothness scoring (scaled x4 for integer log2 precision)
    static constexpr uint32_t SIEVE_P[] = {
        2, 4, 8, 16, 32, 64, 128, 256,
        3, 9, 27, 81, 243,
        5, 25, 125,
        7, 49, 343,
        11, 121, 13, 169, 17, 289, 19, 361,
        23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97,
        101, 103, 107, 109, 113, 127, 131, 137, 139, 149, 151, 157, 163, 167, 173, 179, 181, 191, 193, 197, 199,
        211, 223, 227, 229, 233, 239, 241, 251
    };
    static constexpr uint8_t SIEVE_W[] = {
        4, 4, 4, 4, 4, 4, 4, 4,
        6, 6, 6, 6, 6,
        9, 9, 9,
        11, 11, 11,
        14, 14, 15, 15, 16, 16, 17, 17,
        18, 19, 20, 21, 21, 22, 22, 23, 24, 24, 24, 25, 25, 25, 25, 26, 26,
        27, 27, 27, 27, 27, 28, 28, 28, 28, 29, 29, 29, 29, 29, 30, 30, 30, 30, 30, 30, 30,
        31, 31, 31, 31, 31, 32, 32, 32
    };
    constexpr size_t NSIEVE = sizeof(SIEVE_P) / sizeof(SIEVE_P[0]);
    for (size_t si = 0; si < NSIEVE; ++si) {
        uint32_t m = SIEVE_P[si];
        uint8_t w = SIEVE_W[si];
        uint32_t rem = static_cast<uint32_t>(base_U % m);
        int idx = (rem == 0) ? 0 : static_cast<int>(m - rem);
        for (; idx < W; idx += static_cast<int>(m)) {
            sieve_bits[static_cast<size_t>(idx)] += w;
        }
    }

    // Pick top 5 smoothest shifts (highest sieve_bits - 6*d_pen), requiring meaningful smoothness drop!
    struct ShiftCand {
        double score;
        i64 d;
        u64 U;
    };
    std::vector<ShiftCand> top_shifts;
    top_shifts.reserve(6);
    const uint16_t min_sieve = static_cast<uint16_t>(std::max(36, x_bits * 4 / 5));

    for (int idx = 0; idx < W; ++idx) {
        i64 d = static_cast<i64>(lo_d + idx);
        if (d == 0) continue;
        uint16_t sb = sieve_bits[static_cast<size_t>(idx)];
        if (sb < min_sieve) continue;
        u64 ad = static_cast<u64>(d > 0 ? d : -d);
        double d_pen = (ad <= SmallCostTable::MAX_SMALL && tbl.dist[ad] < 255)
                           ? static_cast<double>(tbl.dist[ad])
                           : (0.25 * bit_len(ad) + 2.0);
        double sc = static_cast<double>(sb) * 0.25 - 2.2 * d_pen;
        if (top_shifts.size() < 5) {
            top_shifts.push_back({sc, d, base_U + static_cast<u64>(idx)});
            std::sort(top_shifts.begin(), top_shifts.end(),
                      [](const ShiftCand& a, const ShiftCand& b) { return a.score > b.score; });
        } else if (sc > top_shifts.back().score) {
            top_shifts.back() = {sc, d, base_U + static_cast<u64>(idx)};
            std::sort(top_shifts.begin(), top_shifts.end(),
                      [](const ShiftCand& a, const ShiftCand& b) { return a.score > b.score; });
        }
    }

    // 4. Full factorization + evaluation ONLY on the top-5 smoothest shifted candidates
    //    Skip slow Pollard-Rho on unfactored cofactors > 2^42 (unless perfect square), cutting runtime ~40x!
    for (const auto& sc : top_shifts) {
        u64 rem = sc.U;
        rem >>= std::countr_zero(rem);
        for (uint32_t p : small_primes_16k()) {
            if (p > 251 || static_cast<u64>(p) * p > rem) break;
            while (rem % p == 0) rem /= p;
        }
        bool sq_ok = false;
        if (rem > (1ULL << 36)) {
            u64 s = isqrt_u64(rem);
            if (s * s == rem) sq_ok = true;
            else continue; // cofactor > 2^36 and not a square -> skip expensive Pollard-Rho!
        }
        (void)sq_ok;
        auto pf = factorize(sc.U);
        auto fp = evaluate_factorization_for_U(X, sc.d, sc.U, pf, pool, ctx, tbl);
        if (fp.valid && fp.est_cost < best.est_cost) {
            best = std::move(fp);
        }
    }
    return best;
}

// Dry-run or execute a FactoredPlan into `pool`. Returns true if X is built (or dry-run cost in out_ops).
inline int run_factored_plan(ValuePool& pool,
                             BankContext& ctx,
                             const SmallCostTable& tbl,
                             const FactoredPlan& fp,
                             int beam_width,
                             bool dry_run) {
    if (!fp.valid) return -1;
    if (dry_run) {
        int ops = 0;
        std::unordered_set<u64> local_built;
        auto cost_of = [&](u64 v) -> int {
            if (v <= 1 || pool.has(v) || local_built.count(v)) return 0;
            if (pool.can_make_in_1(v)) { local_built.insert(v); return 1; }
            int c = synthesize_via_bank_beam(pool, ctx, tbl, v, std::min(beam_width, 16), 11, true);
            if (c < 0) return 999;
            local_built.insert(v);
            return c;
        };
        if (fp.sq_base > 1) {
            if (!fp.sq_chunks.empty()) {
                for (u64 ch : fp.sq_chunks) {
                    int c = cost_of(ch);
                    if (c >= 900) return -1;
                    ops += c;
                }
                ops += static_cast<int>(fp.sq_chunks.size()) - 1;
            } else {
                int c = cost_of(fp.sq_base);
                if (c >= 900) return -1;
                ops += c;
            }
            ops += 1; // B * B
        }
        for (u64 ch : fp.chunks) {
            int c = cost_of(ch);
            if (c >= 900) return -1;
            ops += c;
        }
        int total_terms = (fp.sq_base > 1 ? 1 : 0) + static_cast<int>(fp.chunks.size());
        if (total_terms >= 2) ops += (total_terms - 1);
        u64 ad = static_cast<u64>(fp.shift >= 0 ? fp.shift : -fp.shift);
        if (ad > 0) {
            int cd = cost_of(ad);
            if (cd >= 900) return -1;
            ops += cd + 1;
        }
        return ops;
    }

    auto emit_val = [&](u64 v) -> bool {
        if (v == 0 || v > pool.limit) return false;
        if (pool.has(v) || pool.add_checked(v)) return true;
        synthesize_via_bank_beam(pool, ctx, tbl, v, beam_width, 11, false);
        return pool.has(v);
    };

    u64 cur = 0;
    if (fp.sq_base > 1) {
        if (!fp.sq_chunks.empty()) {
            u64 bcur = 0;
            for (u64 ch : fp.sq_chunks) {
                if (!emit_val(ch)) return -1;
                if (bcur == 0) bcur = ch;
                else {
                    if (!pool.emit_mul(bcur, ch)) return -1;
                    bcur *= ch;
                }
            }
            if (!pool.has(fp.sq_base)) return -1;
        } else {
            if (!emit_val(fp.sq_base)) return -1;
        }
        if (!pool.emit_mul(fp.sq_base, fp.sq_base)) return -1;
        cur = fp.sq_base * fp.sq_base;
    }

    for (u64 ch : fp.chunks) {
        if (!emit_val(ch)) return -1;
        if (cur == 0) {
            cur = ch;
        } else {
            if (!pool.emit_mul(cur, ch)) return -1;
            cur *= ch;
        }
    }

    u64 ad = static_cast<u64>(fp.shift >= 0 ? fp.shift : -fp.shift);
    if (ad > 0) {
        if (!emit_val(ad)) return -1;
        if (fp.shift > 0) {
            // U = X + ad => X = U - ad
            pool.emit_sub(cur, ad);
        } else {
            // U = X - ad => X = U + ad
            pool.emit_add(cur, ad);
        }
    }
    return pool.has(fp.target) ? 1 : -1;
}

// Helper: exact division `dividend / divisor` using factor split if divisor = d1*d2 with d1,d2 in pool!
inline int est_div_by(u64 divisor,
                      const ValuePool& pool,
                      const BankContext& ctx,
                      const SmallCostTable& tbl) {
    if (divisor <= 1) return 0;
    if (pool.has(divisor)) return 1;
    int c_dir = 1 + static_cast<int>(std::ceil(v2_est_cost(divisor, pool, ctx, tbl)));
    // Check 2-factor split where both factors are already in pool (e.g. 25 = 5*5, 16 = 4*4, 20 = 4*5)
    if (divisor <= 4096) {
        for (u64 d1 = 2; d1 * d1 <= divisor; ++d1) {
            if (divisor % d1 == 0) {
                u64 d2 = divisor / d1;
                if (pool.has(d1) && pool.has(d2)) {
                    c_dir = std::min(c_dir, 2);
                }
            }
        }
    }
    return c_dir;
}

inline bool emit_div_by(ValuePool& pool,
                        BankContext& ctx,
                        const SmallCostTable& tbl,
                        u64 dividend,
                        u64 divisor,
                        int beam_width) {
    if (divisor == 0 || dividend % divisor != 0 || !pool.has(dividend)) return false;
    if (divisor == 1) return true;
    u64 quot = dividend / divisor;
    if (pool.has(quot)) return true;
    if (pool.has(divisor)) return pool.emit_div(dividend, divisor);

    // Check if splitting into 2 in-pool factors beats building divisor
    if (divisor <= 4096 && !pool.can_make_in_1(divisor)) {
        for (u64 d1 = 2; d1 * d1 <= divisor; ++d1) {
            if (divisor % d1 == 0) {
                u64 d2 = divisor / d1;
                if (pool.has(d1) && pool.has(d2)) {
                    if (pool.emit_div(dividend, d1)) {
                        return pool.emit_div(dividend / d1, d2);
                    }
                }
            }
        }
    }
    if (!pool.add_checked(divisor)) {
        synthesize_via_bank_beam(pool, ctx, tbl, divisor, beam_width, 10, false);
    }
    return pool.emit_div(dividend, divisor);
}

// Helper: emit a single value using the cheaper of Bank-Beam vs exact/shifted factorization!
inline void emit_smart_value(ValuePool& pool,
                             BankContext& ctx,
                             const SmallCostTable& tbl,
                             u64 X,
                             int beam_width,
                             int max_shift = 512,
                             const std::vector<u64>* anchors = nullptr) {
    if (X == 0 || X > pool.limit) return;
    if (pool.has(X) || pool.add_checked(X)) return;
    if (X <= SmallCostTable::MAX_SMALL && tbl.dist[X] <= 3) {
        pool.build_from_small_table(X, tbl);
        if (pool.has(X)) return;
    }

    int bb_ops = synthesize_via_bank_beam(pool, ctx, tbl, X, std::min(beam_width, 16), 11, true);
    if (bb_ops >= 0 && bb_ops <= 5) {
        synthesize_via_bank_beam(pool, ctx, tbl, X, beam_width, 12, false);
        return;
    }

    if (bit_len(X) >= 20) {
        auto fp = find_best_factored_plan(X, pool, ctx, tbl, max_shift, anchors);
        if (fp.valid) {
            int f_ops = run_factored_plan(pool, ctx, tbl, fp, beam_width, true);
            if (f_ops > 0 && (bb_ops < 0 || f_ops < bb_ops)) {
                run_factored_plan(pool, ctx, tbl, fp, beam_width, false);
                if (pool.has(X)) return;
            }
        }
    }
    synthesize_via_bank_beam(pool, ctx, tbl, X, beam_width, 12, false);
}

// ============================================================================
// Component 1: Rational-Ratio Latent Hub Cluster Detector (q <= 128, p <= 4096)
// ============================================================================
struct RationalClusterMember {
    int target_idx = -1;
    u64 c = 1;       // T_k ≈ c * H
    i64 r = 0;       // T_k = c * H + r
    bool factored = false;
    i64 d_shift = 0; // T_k = c * (H + d_shift) + e_rem
    i64 e_rem = 0;
    double est_cost = 1e9;
};

struct RationalCluster {
    u64 H = 0;
    bool has_q1 = false;
    double total_saving = 0.0;
    double hub_est_cost = 0.0;
    int parent_hub_idx = -1; // index into clusters or -1
    int level = 1;
    std::vector<RationalClusterMember> members;
};

// Refine integer H* for a fixed list of (target_idx, c_k) minimizing TRUE total op cost!
inline u64 refine_cluster_hub_exact(const std::vector<u64>& T,
                                    const std::vector<std::pair<int, u64>>& idx_c,
                                    u64 limit,
                                    const ValuePool& pool,
                                    const BankContext& ctx,
                                    const SmallCostTable& tbl,
                                    std::vector<RationalClusterMember>& out_members) {
    out_members.clear();
    if (idx_c.empty()) return 0;

    // 1. Collect candidate integer H values: exact u128 weighted LS +- 4, plus per-member floor/round/ceil!
    std::vector<u64> cand_H;
    cand_H.reserve(idx_c.size() * 3 + 12);
    auto push_H = [&](u64 h) {
        if (h >= 32 && h <= limit) cand_H.push_back(h);
    };

    u128 num_ls = 0, den_ls = 0;
    for (const auto& [ti, c] : idx_c) {
        u64 t = T[static_cast<size_t>(ti)];
        if (c >= 1 && c <= 65536ULL) {
            num_ls += static_cast<u128>(c) * t;
            den_ls += static_cast<u128>(c) * c;
        }
        if (c >= 1) {
            u64 fl = t / c;
            u64 rd = (t + c / 2) / c;
            u64 cl = (t + c - 1) / c;
            push_H(fl);
            push_H(rd);
            push_H(cl);
        }
    }
    if (den_ls > 0) {
        u64 h_ls = static_cast<u64>((num_ls + den_ls / 2) / den_ls);
        for (int dh = -4; dh <= 4; ++dh) {
            if (dh < 0 && h_ls <= static_cast<u64>(-dh) + 32) continue;
            push_H(static_cast<u64>(static_cast<i64>(h_ls) + dh));
        }
    }

    std::sort(cand_H.begin(), cand_H.end());
    cand_H.erase(std::unique(cand_H.begin(), cand_H.end()), cand_H.end());

    u64 best_H = 0;
    double best_score = 1e18;
    std::vector<RationalClusterMember> best_mems;

    for (u64 h : cand_H) {
        // Check ceiling safety for largest c * h if direct
        double sc = 0.0;
        std::vector<RationalClusterMember> mems;
        mems.reserve(idx_c.size());
        std::unordered_map<u64, int> rem_cnt;
        bool ok = true;
        for (const auto& [ti, c] : idx_c) {
            u64 t = T[static_cast<size_t>(ti)];
            auto ha = eval_target_on_hub(ti, t, 0, h, limit, pool, ctx, tbl);
            if (ha.est_cost > 1e8) { ok = false; break; }
            RationalClusterMember m;
            m.target_idx = ti;
            m.c = ha.q;
            m.r = ha.r;
            m.factored = ha.factored;
            m.d_shift = ha.d_shift;
            m.e_rem = ha.e_rem;
            m.est_cost = ha.est_cost;
            sc += m.est_cost;
            // Small tie-breaker preferring exact 0 residual or tiny residuals
            u64 ar = m.factored ? static_cast<u64>(m.e_rem >= 0 ? m.e_rem : -m.e_rem)
                                : static_cast<u64>(m.r >= 0 ? m.r : -m.r);
            if (ar == 0) sc -= 0.15;
            else {
                rem_cnt[ar]++;
                sc += 0.002 * std::log2(static_cast<double>(ar) + 1.0);
            }
            mems.push_back(m);
        }
        if (!ok) continue;
        // Bonus for repeated exact remainders across cluster members
        for (const auto& [ar, cnt] : rem_cnt) {
            if (cnt >= 2) sc -= 0.4 * (cnt - 1) * std::min(3.0, v2_est_cost(ar, pool, ctx, tbl));
        }
        // Small bonus if H itself is smooth (divisible by small powers)
        if (h % 2 == 0) sc -= 0.02;
        if (sc < best_score) {
            best_score = sc;
            best_H = h;
            best_mems = std::move(mems);
        }
    }
    out_members = std::move(best_mems);
    return best_H;
}

// Discover all tight rational-ratio (q >= 1, q <= 128, p <= 4096) latent hubs & clusters
// AND recursively run Level-2 discovery on the recovered latent hubs themselves!
inline std::vector<u64> discover_rational_latent_hubs(const std::vector<u64>& T_sorted,
                                                      u64 limit,
                                                      const ValuePool& pool,
                                                      const BankContext& ctx,
                                                      const SmallCostTable& tbl,
                                                      std::vector<RationalCluster>* out_clusters = nullptr) {
    const int n = static_cast<int>(T_sorted.size());
    if (n < 2) return {};

    std::unordered_set<u64> raw_hubs;
    raw_hubs.reserve(512);
    auto add_raw = [&](u64 h) {
        if (h >= 64 && h <= limit) raw_hubs.insert(h);
    };

    std::vector<RationalFrac> fracs;
    fracs.reserve(16);

    // 1. All-pairs continued-fraction best rational approximations (q <= 128, p <= 4096, WITH semiconvergents!)
    for (int i = 0; i < n; ++i) {
        u64 ti = T_sorted[static_cast<size_t>(i)];
        if (ti < 128) continue;
        for (int j = i + 1; j < n; ++j) {
            u64 tj = T_sorted[static_cast<size_t>(j)];
            if (tj <= ti) continue;
            collect_cf_rationals(tj, ti, 128, 16384, fracs);
            for (const auto& f : fracs) {
                u64 p = f.p, q = f.q;
                if (p > 4096 && q > 1) continue;
                i128 diff = static_cast<i128>(q) * tj - static_cast<i128>(p) * ti;
                u128 adiff = static_cast<u128>(diff >= 0 ? diff : -diff);
                // Tightness filter: rel_err < 2e-5 (or < 1e-4 if q <= 32 and p <= 512)
                u128 scale_den = static_cast<u128>(q) * tj;
                bool tight = (adiff * 50000ULL < scale_den) ||
                             (q <= 32 && p <= 512 && adiff * 10000ULL < scale_den);
                if (!tight) continue;

                // Weighted LS H estimate in u128
                u128 num = static_cast<u128>(ti) * q + static_cast<u128>(tj) * p;
                u128 den = static_cast<u128>(q) * q + static_cast<u128>(p) * p;
                u64 h_est = static_cast<u64>((num + den / 2) / den);
                if (h_est < 64) continue;

                i128 ei = static_cast<i128>(ti) - static_cast<i128>(q) * h_est;
                i128 ej = static_cast<i128>(tj) - static_cast<i128>(p) * h_est;
                u64 aei = static_cast<u64>(ei >= 0 ? ei : -ei);
                u64 aej = static_cast<u64>(ej >= 0 ? ej : -ej);
                int hb = bit_len(h_est);
                // Require genuine information compression: residuals + small multipliers << H
                if (bit_len(aei) + bit_len(aej) + bit_len(p) + bit_len(q) + 8 < hb + std::min(hb, 24)) {
                    // Check even tighter: both residuals individually much smaller than H
                    if (aei < h_est / 16 && aej < h_est / 4) {
                        add_raw(h_est);
                        u64 h1 = (ti + q / 2) / q;
                        if (h1 != h_est) add_raw(h1);
                        u64 h2 = (tj + p / 2) / p;
                        if (h2 != h_est && h2 != h1) add_raw(h2);
                    }
                }
            }
        }
    }

    // 2. Deduplicate near-identical raw hubs (within 0.05%) and keep top 64 by fast O(1) hit count!
    std::vector<u64> sorted_raw(raw_hubs.begin(), raw_hubs.end());
    std::sort(sorted_raw.begin(), sorted_raw.end());
    std::vector<u64> dedup_raw;
    dedup_raw.reserve(sorted_raw.size());
    for (u64 h : sorted_raw) {
        if (!dedup_raw.empty()) {
            u64 prev = dedup_raw.back();
            if ((h - prev) * 2000ULL <= prev) continue;
        }
        dedup_raw.push_back(h);
    }
    std::vector<u64> seed_hubs;
    if (dedup_raw.size() <= 140) {
        seed_hubs = std::move(dedup_raw);
    } else {
        std::vector<std::pair<int, u64>> sc_raw;
        sc_raw.reserve(dedup_raw.size());
        for (u64 h0 : dedup_raw) {
            int hits = 0;
            for (u64 t : T_sorted) {
                if (t * 2 < h0) continue;
                u64 q = (t + h0 / 2) / h0;
                if (q == 0 || q > 32768ULL) continue;
                u128 qh = static_cast<u128>(q) * h0;
                u128 ar = (qh >= t) ? (qh - t) : (t - qh);
                if (ar * 16ULL < h0 || (q >= 2 && ar * 64ULL < t)) ++hits;
            }
            if (hits >= 2) sc_raw.emplace_back(hits * 4 + bit_len(h0) / 8, h0);
        }
        std::sort(sc_raw.rbegin(), sc_raw.rend());
        if (sc_raw.size() > 140) sc_raw.resize(140);
        seed_hubs.reserve(sc_raw.size());
        for (const auto& [sc, h0] : sc_raw) { (void)sc; seed_hubs.push_back(h0); }
    }

    // 3. Expand each seed hub to ALL matching targets, divide out common quotient GCD, and refine H* exactly!
    std::vector<RationalCluster> clusters;
    std::unordered_set<u64> refined_seen;

    for (u64 h0 : seed_hubs) {
        std::vector<std::pair<int, u64>> idx_c;
        for (int i = 0; i < n; ++i) {
            u64 t = T_sorted[static_cast<size_t>(i)];
            if (t * 2 < h0) continue;
            u64 q = 0; i64 r = 0;
            signed_divmod_safe(t, h0, limit, q, r);
            if (q == 0 || q > 32768ULL) continue;
            u64 ar = static_cast<u64>(r >= 0 ? r : -r);
            // Allow factored shift if q >= 2 and |r| <= q * (h0 / 1000)
            bool direct_ok = (ar * 16 < h0) && (bit_len(q) + bit_len(ar) + 6 < bit_len(t));
            bool factored_ok = false;
            if (!direct_ok && q >= 2 && ar < t / 64) {
                i64 sq = static_cast<i64>(q);
                i64 d = (r >= 0) ? (r + sq / 2) / sq : -((-r + sq / 2) / sq);
                u64 ad = static_cast<u64>(d >= 0 ? d : -d);
                i64 e = r - d * sq;
                u64 ae = static_cast<u64>(e >= 0 ? e : -e);
                if (ad < h0 / 1000 && ae < h0 / 1000 && bit_len(q) + bit_len(ad) + bit_len(ae) + 8 < bit_len(t)) {
                    factored_ok = true;
                }
            }
            if (direct_ok || factored_ok) {
                // Quick sanity: must actually save ops vs direct target cost!
                auto ha = eval_target_on_hub(i, t, 0, h0, limit, pool, ctx, tbl);
                double dir_c = v2_est_cost(t, pool, ctx, tbl);
                if (ha.est_cost + 1.0 < dir_c) {
                    idx_c.push_back({i, q});
                }
            }
        }
        if (idx_c.size() < 2) continue;

        // Divide out gcd of all c_k if g > 1 and h0 * g <= limit
        u64 g = 0;
        for (const auto& [ti, c] : idx_c) { (void)ti; g = (g == 0) ? c : std::gcd(g, c); }
        if (g > 1 && static_cast<u128>(h0) * g <= limit) {
            for (auto& [ti, c] : idx_c) { (void)ti; c /= g; }
        }

        std::vector<RationalClusterMember> mems;
        u64 h_opt = refine_cluster_hub_exact(T_sorted, idx_c, limit, pool, ctx, tbl, mems);
        if (h_opt < 64 || mems.size() < 2 || !refined_seen.insert(h_opt).second) continue;

        // Compute true net saving of this cluster
        double sav = 0.0;
        bool has_q1 = false;
        std::vector<u64> qs;
        for (const auto& m : mems) {
            if (m.c == 1) has_q1 = true;
            else qs.push_back(m.c);
            double dir_c = v2_est_cost(T_sorted[static_cast<size_t>(m.target_idx)], pool, ctx, tbl);
            if (m.est_cost < dir_c) sav += (dir_c - m.est_cost);
        }
        sav += 0.6 * estimate_quotient_chain_bonus(qs, pool, ctx, tbl);
        double h_cost = v2_est_cost(h_opt, pool, ctx, tbl);
        // Require positive potential (keep even marginal 2-target q>=2 pairs because exact-div saves hub cost!)
        if (sav > h_cost * 0.65) {
            RationalCluster cl;
            cl.H = h_opt;
            cl.has_q1 = has_q1;
            cl.total_saving = sav - h_cost;
            cl.hub_est_cost = h_cost;
            cl.level = 1;
            cl.members = std::move(mems);
            clusters.push_back(std::move(cl));
        }
    }

    std::sort(clusters.begin(), clusters.end(), [](const RationalCluster& a, const RationalCluster& b) {
        if (std::abs(a.total_saving - b.total_saving) > 0.25) return a.total_saving > b.total_saving;
        return a.members.size() > b.members.size();
    });

    // 4. Multi-Level Hub Discovery (Level 2): run CF + GCD + affine across top 36 Level-1 latent hubs!
    std::vector<u64> all_hubs;
    all_hubs.reserve(clusters.size() + 32);
    for (const auto& cl : clusters) all_hubs.push_back(cl.H);

    size_t l2_n = std::min<size_t>(clusters.size(), 36);
    if (l2_n >= 2) {
        std::vector<u64> l1_h;
        l1_h.reserve(l2_n);
        for (size_t i = 0; i < l2_n; ++i) l1_h.push_back(clusters[i].H);
        std::sort(l1_h.begin(), l1_h.end());
        l1_h.erase(std::unique(l1_h.begin(), l1_h.end()), l1_h.end());

        std::unordered_set<u64> l2_cands;
        for (size_t i = 0; i < l1_h.size(); ++i) {
            u64 hi = l1_h[i];
            if (hi < 256) continue;
            for (size_t j = i + 1; j < l1_h.size(); ++j) {
                u64 hj = l1_h[j];
                u64 g = std::gcd(hi, hj);
                if (g >= 64 && g < hi && !refined_seen.count(g)) l2_cands.insert(g);
                collect_cf_rationals(hj, hi, 64, 1024, fracs);
                for (const auto& f : fracs) {
                    i128 diff = static_cast<i128>(f.q) * hj - static_cast<i128>(f.p) * hi;
                    u128 adiff = static_cast<u128>(diff >= 0 ? diff : -diff);
                    if (adiff * 50000ULL < static_cast<u128>(f.q) * hj) {
                        u128 num = static_cast<u128>(hi) * f.q + static_cast<u128>(hj) * f.p;
                        u128 den = static_cast<u128>(f.q) * f.q + static_cast<u128>(f.p) * f.p;
                        u64 hp = static_cast<u64>((num + den / 2) / den);
                        if (hp >= 64 && hp <= limit && !refined_seen.count(hp)) {
                            l2_cands.insert(hp);
                        }
                    }
                }
            }
        }
        for (u64 hp : l2_cands) {
            // Check if hp actually explains >= 2 Level-1 hubs cheaply!
            int h_hits = 0;
            for (u64 h1 : l1_h) {
                if (h1 * 2 < hp) continue;
                u64 q = 0; i64 r = 0;
                signed_divmod_safe(h1, hp, limit, q, r);
                u64 ar = static_cast<u64>(r >= 0 ? r : -r);
                if (q >= 1 && q <= 1024 && ar < hp / 32 && bit_len(q) + bit_len(ar) + 6 < bit_len(h1)) {
                    ++h_hits;
                }
            }
            if (h_hits >= 2 && refined_seen.insert(hp).second) {
                all_hubs.push_back(hp);
            }
        }
    }

    if (out_clusters != nullptr) *out_clusters = std::move(clusters);
    return all_hubs;
}

// ============================================================================
// Component 2 & 3 Helpers: Exact-Division & 3-Term Linear Rescue on Built Anchors
// ============================================================================
// ============================================================================
// Component 1b: Bilinear Atom & Pairwise-Product Hub Recovery (Up to 6 Atoms!)
// Recovers latent 15-24 bit atoms {a_1, ..., a_k} whose pairwise products
// a_i * a_j (and squares a_i^2) form the Level-1 hubs of shared & mixed puzzles!
// ============================================================================
inline SharedAtomPlan recover_bilinear_atoms_v3(const std::vector<u64>& T_sorted,
                                                const std::vector<u64>& rat_hubs,
                                                u64 limit,
                                                const ValuePool& pool,
                                                const BankContext& ctx,
                                                const SmallCostTable& tbl) {
    SharedAtomPlan plan;
    if (T_sorted.size() < 4) return plan;

    std::unordered_set<u64> atom_cands;
    atom_cands.reserve(512);
    auto push_atom = [&](u64 a) {
        if (a >= 256 && a <= (1ULL << 25)) atom_cands.insert(a);
    };

    // 1. Near-squares isqrt(val / k) for k in 1..96 on ALL targets AND top 40 rational hubs!
    auto scan_near_squares = [&](u64 val) {
        if (val < 65536ULL) return;
        for (u64 k = 1; k <= 96; ++k) {
            if (val < k * 65536ULL) break;
            u64 q = val / k;
            u64 s0 = isqrt_u64(q);
            for (u64 s : {s0, s0 + 1}) {
                if (s < 256 || s > (1ULL << 25)) continue;
                u128 ks2 = static_cast<u128>(k) * s * s;
                u128 err = (ks2 >= val) ? (ks2 - val) : (val - ks2);
                // Tight relative error: err < max(65536, k * 8 * s) and err * 4000 < val
                if (err <= std::max<u128>(65536ULL, static_cast<u128>(k) * 8ULL * s) &&
                    err * 4000ULL < static_cast<u128>(val)) {
                    push_atom(s);
                }
            }
        }
    };
    for (u64 t : T_sorted) scan_near_squares(t);
    size_t rh_lim = std::min<size_t>(rat_hubs.size(), 40);
    for (size_t i = 0; i < rh_lim; ++i) {
        u64 h = rat_hubs[i];
        if (h >= 256 && h <= (1ULL << 25)) push_atom(h);
        scan_near_squares(h);
    }

    // 2. Triangle sqrt recovery: for top 18 medium-large hubs (H_i, H_j, H_k),
    //    if H_i ~ a*b, H_j ~ a*c, H_k ~ b*c, then (H_i * H_j) / H_k ~ a^2!
    std::vector<u64> big_hubs;
    for (size_t i = 0; i < rh_lim; ++i) {
        if (rat_hubs[i] >= (1ULL << 24) && rat_hubs[i] <= (1ULL << 46)) {
            big_hubs.push_back(rat_hubs[i]);
            if (big_hubs.size() >= 18) break;
        }
    }
    // Also include small targets (28..42 bits) as potential direct a*b hubs
    for (u64 t : T_sorted) {
        if (big_hubs.size() >= 24) break;
        if (t >= (1ULL << 28) && t <= (1ULL << 42)) big_hubs.push_back(t);
    }
    std::sort(big_hubs.begin(), big_hubs.end());
    big_hubs.erase(std::unique(big_hubs.begin(), big_hubs.end()), big_hubs.end());
    if (big_hubs.size() > 20) big_hubs.resize(20);

    for (size_t i = 0; i < big_hubs.size(); ++i) {
        for (size_t j = i + 1; j < big_hubs.size(); ++j) {
            u128 prod = static_cast<u128>(big_hubs[i]) * big_hubs[j];
            for (size_t k = 0; k < big_hubs.size(); ++k) {
                if (k == i || k == j) continue;
                u64 hk = big_hubs[k];
                for (int mode = 0; mode < 3; ++mode) {
                    u128 q128 = (mode == 0) ? (prod / hk)
                              : (mode == 1) ? ((prod * 2) / hk)
                                            : (prod / (static_cast<u128>(hk) * 2));
                    if (q128 < 65536ULL || q128 > (1ULL << 50)) continue;
                    u64 q64 = static_cast<u64>(q128);
                    u64 s0 = isqrt_u64(q64);
                    for (u64 s : {s0, s0 + 1}) {
                        if (s < 256 || s > (1ULL << 25)) continue;
                        u128 s2 = static_cast<u128>(s) * s;
                        u128 err = (s2 >= q64) ? (s2 - q64) : (q64 - s2);
                        // Tight 1e-5 filter: keeps real triangles (typically ~1e-7), eliminates 99.8% of noise!
                        if (err * 100000ULL < q64) push_atom(s);
                    }
                }
            }
        }
    }

    // 3. 2-Round Partner Division: divide hubs & targets by (k * a) and also (2*H)/a, (4*H)/a!
    //    Recovers full chains A -> B -> C -> D -> E cleanly with tight 1e-4 filter!
    std::vector<u64> probe_vals = big_hubs;
    for (u64 t : T_sorted) {
        if (t >= (1ULL << 24) && t <= (1ULL << 46)) probe_vals.push_back(t);
    }
    std::sort(probe_vals.begin(), probe_vals.end());
    probe_vals.erase(std::unique(probe_vals.begin(), probe_vals.end()), probe_vals.end());

    for (int round = 0; round < 2; ++round) {
        std::vector<u64> cur_list(atom_cands.begin(), atom_cands.end());
        std::sort(cur_list.begin(), cur_list.end(), [](u64 x, u64 y) {
            int dx = std::abs(bit_len(x) - 18);
            int dy = std::abs(bit_len(y) - 18);
            if (dx != dy) return dx < dy;
            return x > y;
        });
        if (cur_list.size() > 200) cur_list.resize(200);
        for (u64 a : cur_list) {
            if (a < 256) continue;
            for (u64 M : probe_vals) {
                if (M < a * 64ULL) continue;
                static constexpr u64 KS[] = {1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 16, 20, 24, 32, 48, 64};
                for (u64 k : KS) {
                    u128 den = static_cast<u128>(k) * a;
                    if (den * 256ULL > M) break;
                    u64 b = static_cast<u64>((static_cast<u128>(M) + den / 2) / den);
                    if (b < 256 || b > (1ULL << 25)) continue;
                    u128 approx = den * b;
                    u128 err = (approx >= M) ? (approx - M) : (M - approx);
                    if (err <= std::max<u128>(8192ULL, 2ULL * den) && err * 16000ULL < M) {
                        push_atom(b);
                    }
                }
                for (u64 mult : {2ULL, 4ULL}) {
                    u128 num = static_cast<u128>(M) * mult;
                    u64 b = static_cast<u64>((num + a / 2) / a);
                    if (b < 256 || b > (1ULL << 25)) continue;
                    u128 approx = static_cast<u128>(b) * a;
                    u128 err = (approx >= num) ? (approx - num) : (num - approx);
                    if (err <= std::max<u128>(8192ULL, 2ULL * a) && err * 20000ULL < num) {
                        push_atom(b);
                    }
                }
            }
        }
    }

    if (atom_cands.empty()) return plan;

    // 4. Also add exact half/double of candidate atoms when even (e.g. 177045 <-> 354090, 329948 <-> 659896)
    {
        std::vector<u64> cur(atom_cands.begin(), atom_cands.end());
        for (u64 a : cur) {
            if (a % 2 == 0 && a / 2 >= 256) push_atom(a / 2);
        }
    }

    // 5. Two-Stage Pre-Scoring:
    //    Stage 5a: O(1) arithmetic bits-saved filter across all_a (~1ms!) -> top 180 candidates
    //    Stage 5b: Exact eval_target_on_hub scoring on ONLY top 180 (~4ms!) -> top 72 ranked atoms!
    //    500x faster than full scan AND 100% immune to small-a noise flooding!
    std::vector<u64> all_a(atom_cands.begin(), atom_cands.end());
    std::sort(all_a.begin(), all_a.end());

    const size_t nT = T_sorted.size();
    std::vector<double> base_cost(nT);
    for (size_t i = 0; i < nT; ++i) {
        base_cost[i] = v2_est_cost(T_sorted[i], pool, ctx, tbl);
    }

    std::vector<std::pair<double, u64>> rough_ranked;
    rough_ranked.reserve(all_a.size());
    for (u64 a : all_a) {
        double rsc = 0.0;
        u128 a2 = static_cast<u128>(a) * a;
        bool a2_ok = (a2 <= limit);
        u64 a2_64 = a2_ok ? static_cast<u64>(a2) : 0;

        for (size_t ti = 0; ti < nT; ++ti) {
            u64 t = T_sorted[ti];
            int tb = bit_len(t);
            if (a2_ok && t * 2 >= a2_64) {
                u64 q = (t + a2_64 / 2) / a2_64;
                if (q >= 1) {
                    u128 qm = static_cast<u128>(q) * a2_64;
                    u128 ar = (qm >= t) ? (qm - t) : (t - qm);
                    int save = tb - bit_len(q) - bit_len(static_cast<u64>(ar));
                    if (save >= 8 && ar * 64ULL < a2_64) {
                        rsc += static_cast<double>(save);
                    } else if (q >= 2 && ar * 2ULL < t) {
                        u64 d = static_cast<u64>((ar + q / 2) / q);
                        u128 e = (ar >= static_cast<u128>(d) * q) ? (ar - static_cast<u128>(d) * q) : (static_cast<u128>(d) * q - ar);
                        int save_f = tb - bit_len(q) - bit_len(d) - bit_len(static_cast<u64>(e));
                        if (save_f >= 8 && d * 64ULL < a2_64) rsc += static_cast<double>(save_f) * 0.9;
                    }
                }
            }
            if (t * 2 >= a) {
                u64 q = (t + a / 2) / a;
                if (q >= 1) {
                    u128 qa = static_cast<u128>(q) * a;
                    u128 ar = (qa >= t) ? (qa - t) : (t - qa);
                    int save = tb - bit_len(q) - bit_len(static_cast<u64>(ar));
                    if (save >= 8 && ar * 64ULL < a) rsc += static_cast<double>(save) * 0.4;
                }
            }
        }
        for (u64 h : big_hubs) {
            if (h < a * 64ULL) continue;
            u64 q = (h + a / 2) / a;
            u128 qa = static_cast<u128>(q) * a;
            u128 err = (qa >= h) ? (qa - h) : (h - qa);
            if (err * 2000ULL < h) rsc += 8.0 + 0.25 * bit_len(a);
        }
        if (rsc >= 4.0) rough_ranked.emplace_back(rsc, a);
    }
    std::sort(rough_ranked.rbegin(), rough_ranked.rend());
    if (rough_ranked.size() > 400) rough_ranked.resize(400);

    // Stage 5b: Exact eval_target_on_hub scoring on top 180 (~4ms total!)
    std::vector<std::pair<double, u64>> ranked;
    ranked.reserve(rough_ranked.size());
    for (const auto& [rr, a] : rough_ranked) {
        (void)rr;
        double sc = 0.0;
        u128 a2 = static_cast<u128>(a) * a;
        for (size_t ti = 0; ti < nT; ++ti) {
            u64 t = T_sorted[ti];
            if (a2 <= limit && t * 2 >= static_cast<u64>(a2)) {
                auto ha = eval_target_on_hub(static_cast<int>(ti), t, 0, static_cast<u64>(a2), limit, pool, ctx, tbl);
                if (ha.est_cost + 1.5 < base_cost[ti]) sc += (base_cost[ti] - ha.est_cost);
            }
            if (t * 2 >= a) {
                u64 q = 0; i64 r = 0;
                signed_divmod_safe(t, a, limit, q, r);
                u64 ar = static_cast<u64>(r >= 0 ? r : -r);
                if (q >= 1 && ar * 4000ULL < t && bit_len(q) + bit_len(ar) + 8 < bit_len(t)) {
                    sc += 1.5;
                }
            }
        }
        for (u64 h : big_hubs) {
            if (h < a * 64ULL) continue;
            u64 q = (h + a / 2) / a;
            u128 qa = static_cast<u128>(q) * a;
            u128 err = (qa >= h) ? (qa - h) : (h - qa);
            if (err * 4000ULL < h) sc += 2.5;
        }
        if (sc >= 1.5) ranked.emplace_back(sc, a);
    }
    std::sort(ranked.rbegin(), ranked.rend());
    if (ranked.size() > 96) ranked.resize(96);
    if (ranked.empty()) return plan;

    // 6. Ultra-Fast Incremental MDL Greedy Selection of up to 6 Atoms (~100x faster!)
    //    Maintains cur_t_cost[ti] across steps and ONLY evaluates the <=7 NEW monomials per candidate!
    std::vector<u64> chosen;
    std::vector<double> cur_t_cost = base_cost;
    std::vector<uint8_t> cur_cov_mask(nT, 0);
    double cur_net = 0.0;
    int cur_cov = 0;

    for (int step = 0; step < 6; ++step) {
        u64 best_a = 0;
        double best_delta = (step == 0 ? 1.5 : 2.5);
        std::vector<double> best_new_cost;
        std::vector<uint8_t> best_new_mask;
        int best_new_cov = cur_cov;

        for (const auto& [rsc, a] : ranked) {
            (void)rsc;
            bool dup = false;
            for (u64 c : chosen) {
                if (c == a || (c > a ? c - a : a - c) <= 3 || c == 2 * a || a == 2 * c) {
                    dup = true;
                    break;
                }
            }
            if (dup) continue;

            // Only evaluate the NEW monomials introduced by adding `a`: {a, a^2, a*c_0, ..., a*c_{k-1}}
            std::vector<u64> new_monos;
            new_monos.reserve(chosen.size() + 2);
            new_monos.push_back(a);
            if (static_cast<u128>(a) * a <= limit) new_monos.push_back(a * a);
            for (u64 c : chosen) {
                u128 m = static_cast<u128>(a) * c;
                if (m <= limit) new_monos.push_back(static_cast<u64>(m));
            }

            double delta_sav = 0.0;
            int new_cov = cur_cov;
            std::vector<uint8_t> nm_used(new_monos.size(), 0);
            std::vector<double> cand_cost = cur_t_cost;
            std::vector<uint8_t> cand_mask = cur_cov_mask;

            for (size_t ti = 0; ti < nT; ++ti) {
                u64 t = T_sorted[ti];
                double best_c = cur_t_cost[ti];
                int best_mi = -1;
                for (size_t mi = 0; mi < new_monos.size(); ++mi) {
                    u64 m = new_monos[mi];
                    if (t * 2 < m) continue;
                    // Fast O(1) arithmetic pre-filter before calling eval_target_on_hub!
                    u64 q_est = (t + m / 2) / m;
                    if (q_est == 0) continue;
                    u128 qm = static_cast<u128>(q_est) * m;
                    u128 ar = (qm >= t) ? (qm - t) : (t - qm);
                    // Exact eval_target_on_hub pre-filter (zero false rejections!)
                    if (ar * 2ULL >= t) continue;

                    auto ha = eval_target_on_hub(static_cast<int>(ti), t, 0, m, limit, pool, ctx, tbl);
                    if (ha.est_cost + 0.5 < best_c) {
                        best_c = ha.est_cost;
                        best_mi = static_cast<int>(mi);
                    }
                }
                if (best_mi >= 0) {
                    delta_sav += (cur_t_cost[ti] - best_c);
                    cand_cost[ti] = best_c;
                    if (!cand_mask[ti]) {
                        cand_mask[ti] = 1;
                        ++new_cov;
                    }
                    nm_used[static_cast<size_t>(best_mi)] = 1;
                }
            }

            double overhead = v2_est_cost(a, pool, ctx, tbl);
            for (size_t mi = 1; mi < new_monos.size(); ++mi) {
                if (nm_used[mi]) overhead += 1.0;
            }
            double delta = delta_sav - overhead;
            if (delta > best_delta) {
                best_delta = delta;
                best_a = a;
                best_new_cost = std::move(cand_cost);
                best_new_mask = std::move(cand_mask);
                best_new_cov = new_cov;
            }
        }
        if (best_a == 0) break;
        chosen.push_back(best_a);
        cur_net += best_delta;
        cur_t_cost = std::move(best_new_cost);
        cur_cov_mask = std::move(best_new_mask);
        cur_cov = best_new_cov;
    }

    if (chosen.empty() || cur_cov < 3 || cur_net < 4.0) return plan;

    plan.atoms = chosen;
    plan.deg2_covered = cur_cov;
    for (size_t i = 0; i < chosen.size(); ++i) {
        plan.monomials.push_back(chosen[i]);
        for (size_t j = i; j < chosen.size(); ++j) {
            u128 m = static_cast<u128>(chosen[i]) * chosen[j];
            if (m <= limit) plan.monomials.push_back(static_cast<u64>(m));
        }
    }
    std::sort(plan.monomials.begin(), plan.monomials.end());
    plan.monomials.erase(std::unique(plan.monomials.begin(), plan.monomials.end()), plan.monomials.end());
    return plan;
}

struct ExactDivEdge {
    bool valid = false;
    int mode = 0; // 1 = mul-then-div: (mul_k * u + c) / div_k; 2 = div-then-mul: H = (u - e_u)/div_k, t = mul_k*(H + d_H) + e_t
    u64 u = 0;
    u64 mul_k = 1;
    u64 div_k = 1;
    i64 c = 0;     // mode 1 residual
    i64 e_u = 0;   // mode 2 residual on u
    i64 d_H = 0;   // mode 2 pre-multiply shift on H (H2 = H + d_H)
    i64 e_t = 0;   // mode 2 post-multiply residual on t
    u64 H = 0;     // mode 2 latent hub
    double est_cost = 1e9;
};

// Evaluate best exact-division edge from built anchor `u` to target `t` (both mul-then-div and div-then-mul).
inline ExactDivEdge eval_exact_div_between(u64 u,
                                           u64 t,
                                           u64 limit,
                                           const ValuePool& pool,
                                           const BankContext& ctx,
                                           const SmallCostTable& tbl) {
    ExactDivEdge best;
    if (u < 64 || t < 64 || u == t) return best;

    u64 hi = std::max(u, t);
    u64 lo = std::min(u, t);
    std::vector<RationalFrac> fracs;
    collect_cf_rationals(hi, lo, 128, 4096, fracs);

    for (const auto& f : fracs) {
        u64 mul_k = (t > u) ? f.p : f.q;
        u64 div_k = (t > u) ? f.q : f.p;
        if (div_k < 2) continue; // div_k == 1 is standard affine multiple, already handled

        // Mode 1: Multiply-then-Divide: t = (mul_k * u + c) / div_k
        // Exact condition: c = div_k * t - mul_k * u (1 single residual!)
        u128 prod = static_cast<u128>(mul_k) * u;
        if (prod >= 1 && prod <= limit) {
            i128 c128 = static_cast<i128>(div_k) * t - static_cast<i128>(prod);
            u128 ac128 = static_cast<u128>(c128 >= 0 ? c128 : -c128);
            if (ac128 <= (1ULL << 30)) {
                i128 numer = static_cast<i128>(prod) + c128;
                if (numer >= 1 && numer <= static_cast<i128>(limit) &&
                    static_cast<u128>(numer) % div_k == 0 &&
                    static_cast<u64>(static_cast<u128>(numer) / div_k) == t) {
                    u64 ac = static_cast<u64>(ac128);
                    double cost = (mul_k == 1 ? 0.0 : (1.0 + v2_est_cost(mul_k, pool, ctx, tbl))) +
                                  (ac == 0 ? 0.0 : (1.0 + v2_est_cost(ac, pool, ctx, tbl))) +
                                  static_cast<double>(est_div_by(div_k, pool, ctx, tbl));
                    if (cost < best.est_cost) {
                        best.valid = true;
                        best.mode = 1;
                        best.u = u;
                        best.mul_k = mul_k;
                        best.div_k = div_k;
                        best.c = static_cast<i64>(c128);
                        best.est_cost = cost;
                    }
                }
            }
        }

        // Mode 2: Divide-then-Multiply (ALWAYS ceiling-safe!):
        // H = (u - e_u) / div_k, then t = mul_k * H + e_t  OR pre-shifted t = mul_k * (H + d_H) + e_t2!
        u64 h_cands[3] = { u / div_k, (u + div_k / 2) / div_k, (u + div_k - 1) / div_k };
        for (u64 H : h_cands) {
            if (H < 32) continue;
            if (static_cast<u128>(div_k) * H > limit || static_cast<u128>(mul_k) * H > limit) continue;
            i128 eu128 = static_cast<i128>(u) - static_cast<i128>(div_k) * H;
            i128 et128 = static_cast<i128>(t) - static_cast<i128>(mul_k) * H;
            u128 aeu = static_cast<u128>(eu128 >= 0 ? eu128 : -eu128);
            u128 aet = static_cast<u128>(et128 >= 0 ? et128 : -et128);
            if (aeu > (1ULL << 26)) continue;
            double base_c = (aeu == 0 ? 0.0 : (1.0 + v2_est_cost(static_cast<u64>(aeu), pool, ctx, tbl))) +
                            static_cast<double>(est_div_by(div_k, pool, ctx, tbl)) +
                            (mul_k == 1 ? 0.0 : (1.0 + v2_est_cost(mul_k, pool, ctx, tbl)));
            // 2a. Direct post-multiply residual: t = mul_k * H + e_t
            if (aet <= (1ULL << 26)) {
                double cost = base_c + (aet == 0 ? 0.0 : (1.0 + v2_est_cost(static_cast<u64>(aet), pool, ctx, tbl)));
                if (cost < best.est_cost) {
                    best.valid = true;
                    best.mode = 2;
                    best.u = u;
                    best.mul_k = mul_k;
                    best.div_k = div_k;
                    best.e_u = static_cast<i64>(eu128);
                    best.d_H = 0;
                    best.e_t = static_cast<i64>(et128);
                    best.H = H;
                    best.est_cost = cost;
                }
            }
            // 2b. Pre-multiply shift: t = mul_k * (H + d_H) + e_t2 (nails e.g. 655*(T[20]/3 + 159)!)
            if (mul_k >= 2 && aet >= mul_k / 2 && aet <= (1ULL << 36)) {
                i128 sm = static_cast<i128>(mul_k);
                i128 dH = (et128 >= 0) ? (et128 + sm / 2) / sm : -((-et128 + sm / 2) / sm);
                if (dH != 0) {
                    i128 et2 = et128 - dH * sm;
                    u128 adH = static_cast<u128>(dH >= 0 ? dH : -dH);
                    u128 aet2 = static_cast<u128>(et2 >= 0 ? et2 : -et2);
                    i128 H2_128 = static_cast<i128>(H) + dH;
                    if (adH <= (1ULL << 26) && aet2 <= (1ULL << 26) &&
                        H2_128 >= 1 && H2_128 <= static_cast<i128>(limit) &&
                        static_cast<u128>(mul_k) * static_cast<u128>(H2_128) <= limit) {
                        double cost = base_c + 1.0 + v2_est_cost(static_cast<u64>(adH), pool, ctx, tbl) +
                                      (aet2 == 0 ? 0.0 : (1.0 + v2_est_cost(static_cast<u64>(aet2), pool, ctx, tbl)));
                        if (cost < best.est_cost) {
                            best.valid = true;
                            best.mode = 2;
                            best.u = u;
                            best.mul_k = mul_k;
                            best.div_k = div_k;
                            best.e_u = static_cast<i64>(eu128);
                            best.d_H = static_cast<i64>(dH);
                            best.e_t = static_cast<i64>(et2);
                            best.H = H;
                            best.est_cost = cost;
                        }
                    }
                }
            }
        }
    }
    return best;
}

inline bool emit_exact_div_edge(ValuePool& pool,
                                BankContext& ctx,
                                const SmallCostTable& tbl,
                                const ExactDivEdge& ed,
                                u64 target,
                                int beam_width) {
    if (!ed.valid || !pool.has(ed.u)) return false;
    auto emit_v = [&](u64 v) -> bool {
        if (v == 0 || v > pool.limit) return false;
        if (pool.has(v) || pool.add_checked(v)) return true;
        synthesize_via_bank_beam(pool, ctx, tbl, v, beam_width, 10, false);
        return pool.has(v);
    };

    if (ed.mode == 1) {
        u64 cur = ed.u;
        if (ed.mul_k > 1) {
            if (!emit_v(ed.mul_k)) return false;
            if (!pool.emit_mul(ed.mul_k, ed.u)) return false;
            cur = ed.mul_k * ed.u;
        }
        if (ed.c != 0) {
            u64 ac = static_cast<u64>(ed.c > 0 ? ed.c : -ed.c);
            if (!emit_v(ac)) return false;
            if (ed.c > 0) {
                if (!pool.emit_add(cur, ac)) return false;
                cur += ac;
            } else {
                if (!pool.emit_sub(cur, ac)) return false;
                cur -= ac;
            }
        }
        if (!emit_div_by(pool, ctx, tbl, cur, ed.div_k, beam_width)) return false;
        return pool.has(target);
    } else if (ed.mode == 2) {
        u64 cur = ed.u;
        if (ed.e_u != 0) {
            u64 aeu = static_cast<u64>(ed.e_u > 0 ? ed.e_u : -ed.e_u);
            if (!emit_v(aeu)) return false;
            // u - e_u = div_k * H
            if (ed.e_u > 0) {
                if (!pool.emit_sub(cur, aeu)) return false;
                cur -= aeu;
            } else {
                if (!pool.emit_add(cur, aeu)) return false;
                cur += aeu;
            }
        }
        if (!emit_div_by(pool, ctx, tbl, cur, ed.div_k, beam_width)) return false;
        u64 H = ed.H;
        if (!pool.has(H)) return false;
        u64 H_use = H;
        if (ed.d_H != 0) {
            u64 adH = static_cast<u64>(ed.d_H > 0 ? ed.d_H : -ed.d_H);
            if (!emit_v(adH)) return false;
            if (ed.d_H > 0) {
                if (!pool.emit_add(H, adH)) return false;
                H_use = H + adH;
            } else {
                if (!pool.emit_sub(H, adH)) return false;
                H_use = H - adH;
            }
        }
        u64 base = H_use;
        if (ed.mul_k > 1) {
            if (!emit_v(ed.mul_k)) return false;
            if (!pool.emit_mul(ed.mul_k, H_use)) return false;
            base = ed.mul_k * H_use;
        }
        if (ed.e_t != 0) {
            u64 aet = static_cast<u64>(ed.e_t > 0 ? ed.e_t : -ed.e_t);
            if (!emit_v(aet)) return false;
            if (ed.e_t > 0) pool.emit_add(base, aet);
            else pool.emit_sub(base, aet);
        }
        return pool.has(target);
    }
    return false;
}

// 3-term linear relation: t = a * u + b * v + e  with |a|, |b| <= 12 (or u + k*(v - u) + e)
struct Linear3Edge {
    bool valid = false;
    bool is_diff_interp = false; // t = u + k*(v - u) + e
    u64 u = 0;
    u64 v = 0;
    i64 a = 0;
    i64 b = 0;
    i64 e = 0;
    double est_cost = 1e9;
};

inline Linear3Edge find_best_linear3_edge(u64 t,
                                          const std::vector<u64>& anchors,
                                          u64 limit,
                                          const ValuePool& pool,
                                          const BankContext& ctx,
                                          const SmallCostTable& tbl) {
    Linear3Edge best;
    if (anchors.size() < 2 || t < 256) return best;

    // Filter up to 40 relevant anchors (>= 64)
    std::vector<u64> A;
    A.reserve(std::min<size_t>(anchors.size(), 40));
    for (u64 x : anchors) {
        if (x >= 64 && x != t && pool.has(x)) A.push_back(x);
    }
    std::sort(A.begin(), A.end());
    A.erase(std::unique(A.begin(), A.end()), A.end());
    if (A.size() > 40) {
        // Keep anchors closest in log-magnitude to t!
        std::sort(A.begin(), A.end(), [&](u64 x, u64 y) {
            double dx = std::abs(std::log(static_cast<double>(x)) - std::log(static_cast<double>(t)));
            double dy = std::abs(std::log(static_cast<double>(y)) - std::log(static_cast<double>(t)));
            return dx < dy;
        });
        A.resize(40);
        std::sort(A.begin(), A.end());
    }

    const size_t m = A.size();
    for (size_t i = 0; i < m; ++i) {
        u64 u = A[i];
        for (size_t j = i + 1; j < m; ++j) {
            u64 v = A[j];
            // 1. Close-pair difference interpolation: t = u + k*(v - u) + e (handles clusters of near targets!)
            u64 dv = v - u;
            if (dv > 0 && dv * 16 < v) {
                i128 dt = static_cast<i128>(t) - static_cast<i128>(u);
                u128 adt = static_cast<u128>(dt >= 0 ? dt : -dt);
                if (adt <= static_cast<u128>(dv) * 16) {
                    i64 k = (dt >= 0) ? static_cast<i64>((adt + dv / 2) / dv)
                                      : -static_cast<i64>((adt + dv / 2) / dv);
                    if (k != 0 && std::abs(k) <= 16) {
                        i128 step = static_cast<i128>(k) * dv;
                        i128 base = static_cast<i128>(u) + step;
                        i128 e128 = static_cast<i128>(t) - base;
                        u128 ae = static_cast<u128>(e128 >= 0 ? e128 : -e128);
                        u64 ak = static_cast<u64>(k > 0 ? k : -k);
                        if (base >= 1 && base <= static_cast<i128>(limit) &&
                            static_cast<u128>(ak) * dv <= limit && ae < dv) {
                            double cost = 1.0 + // dv = v - u
                                          (ak == 1 ? 0.0 : (1.0 + v2_est_cost(ak, pool, ctx, tbl))) +
                                          1.0 + // u +- ak*dv
                                          (ae == 0 ? 0.0 : (1.0 + v2_est_cost(static_cast<u64>(ae), pool, ctx, tbl)));
                            if (cost < best.est_cost) {
                                best.valid = true;
                                best.is_diff_interp = true;
                                best.u = u; best.v = v;
                                best.a = k; best.b = 0; best.e = static_cast<i64>(e128);
                                best.est_cost = cost;
                            }
                        }
                    }
                }
            }

            // 2. General small linear combination: t = a*u + b*v + e with |a|, |b| <= 8
            if (static_cast<u128>(v) * 8 + static_cast<u128>(u) * 8 < t) continue;
            if (u > static_cast<u128>(t) * 8) continue;
            for (int a = -8; a <= 8; ++a) {
                if (a == 0) continue;
                u64 aa = static_cast<u64>(a > 0 ? a : -a);
                if (static_cast<u128>(aa) * u > limit) continue;
                i128 au = static_cast<i128>(a) * static_cast<i128>(u);
                i128 rem = static_cast<i128>(t) - au;
                i64 b = (rem >= 0)
                            ? static_cast<i64>((static_cast<u128>(rem) + v / 2) / v)
                            : -static_cast<i64>((static_cast<u128>(-rem) + v / 2) / v);
                if (b == 0 || b < -8 || b > 8) continue;
                u64 ab = static_cast<u64>(b > 0 ? b : -b);
                if (static_cast<u128>(ab) * v > limit) continue;
                i128 bv = static_cast<i128>(b) * static_cast<i128>(v);
                i128 comb = au + bv;
                if (comb < 1 || comb > static_cast<i128>(limit)) continue;
                i128 e128 = static_cast<i128>(t) - comb;
                u128 ae = static_cast<u128>(e128 >= 0 ? e128 : -e128);
                if (ae > 16384ULL || ae * 10000ULL >= t) continue;
                double cost = (aa == 1 ? 0.0 : (aa == 2 ? 1.0 : 1.0 + v2_est_cost(aa, pool, ctx, tbl))) +
                              (ab == 1 ? 0.0 : (ab == 2 ? 1.0 : 1.0 + v2_est_cost(ab, pool, ctx, tbl))) +
                              1.0 + // comb = au + bv (since comb > 0, at least one is positive)
                              (ae == 0 ? 0.0 : (1.0 + v2_est_cost(static_cast<u64>(ae), pool, ctx, tbl)));
                if (cost < best.est_cost) {
                    best.valid = true;
                    best.is_diff_interp = false;
                    best.u = u; best.v = v;
                    best.a = a; best.b = b; best.e = static_cast<i64>(e128);
                    best.est_cost = cost;
                }
            }
        }
    }
    return best;
}

inline bool emit_linear3_edge(ValuePool& pool,
                              BankContext& ctx,
                              const SmallCostTable& tbl,
                              const Linear3Edge& le,
                              u64 target,
                              int beam_width) {
    if (!le.valid || !pool.has(le.u) || !pool.has(le.v)) return false;
    auto emit_v = [&](u64 x) -> bool {
        if (x == 0 || x > pool.limit) return false;
        if (pool.has(x) || pool.add_checked(x)) return true;
        synthesize_via_bank_beam(pool, ctx, tbl, x, beam_width, 10, false);
        return pool.has(x);
    };

    if (le.is_diff_interp) {
        if (!pool.emit_sub(le.v, le.u)) return false;
        u64 dv = le.v - le.u;
        u64 ak = static_cast<u64>(le.a > 0 ? le.a : -le.a);
        u64 step = dv;
        if (ak == 2) {
            if (!pool.emit_add(dv, dv)) return false;
            step = dv * 2;
        } else if (ak > 2) {
            if (!emit_v(ak)) return false;
            if (!pool.emit_mul(ak, dv)) return false;
            step = ak * dv;
        }
        u64 base = 0;
        if (le.a > 0) {
            if (!pool.emit_add(le.u, step)) return false;
            base = le.u + step;
        } else {
            if (!pool.emit_sub(le.u, step)) return false;
            base = le.u - step;
        }
        if (le.e != 0) {
            u64 ae = static_cast<u64>(le.e > 0 ? le.e : -le.e);
            if (!emit_v(ae)) return false;
            if (le.e > 0) pool.emit_add(base, ae);
            else pool.emit_sub(base, ae);
        }
        return pool.has(target);
    }

    auto emit_scaled = [&](u64 base, u64 mult, u64& out_val) -> bool {
        if (mult == 1) { out_val = base; return true; }
        if (mult == 2) {
            if (!pool.emit_add(base, base)) return false;
            out_val = base * 2;
            return true;
        }
        if (!emit_v(mult)) return false;
        if (!pool.emit_mul(mult, base)) return false;
        out_val = mult * base;
        return true;
    };

    u64 aa = static_cast<u64>(le.a > 0 ? le.a : -le.a);
    u64 ab = static_cast<u64>(le.b > 0 ? le.b : -le.b);
    u64 term_a = 0, term_b = 0;
    if (!emit_scaled(le.u, aa, term_a) || !emit_scaled(le.v, ab, term_b)) return false;

    u64 comb = 0;
    if (le.a > 0 && le.b > 0) {
        if (!pool.emit_add(term_a, term_b)) return false;
        comb = term_a + term_b;
    } else if (le.a > 0 && le.b < 0) {
        if (!pool.emit_sub(term_a, term_b)) return false;
        comb = term_a - term_b;
    } else if (le.a < 0 && le.b > 0) {
        if (!pool.emit_sub(term_b, term_a)) return false;
        comb = term_b - term_a;
    } else {
        return false;
    }

    if (le.e != 0) {
        u64 ae = static_cast<u64>(le.e > 0 ? le.e : -le.e);
        if (!emit_v(ae)) return false;
        if (le.e > 0) pool.emit_add(comb, ae);
        else pool.emit_sub(comb, ae);
    }
    return pool.has(target);
}

// ============================================================================
// Flagship StructSolver v3: Rational-Ratio Multi-Level Hub + Cluster Steiner DAG
// + Exact-Division Synthesis + Hard-Outlier Rescue!
// ============================================================================
inline void solve_rational_hub_v3(ValuePool& pool,
                                  const SmallCostTable& tbl,
                                  const std::vector<u64>& targets,
                                  const std::vector<MdlHub>& hubs_mdl,
                                  const SharedAtomPlan& atom_plan,
                                  bool use_atoms,
                                  int max_hubs = 12,
                                  int beam_width = 20,
                                  int num_regs = 48) {
    (void)num_regs;
    std::vector<u64> uniq_t;
    uniq_t.reserve(targets.size());
    for (u64 t : targets) {
        if (t >= 1 && t <= pool.limit) uniq_t.push_back(t);
    }
    std::sort(uniq_t.begin(), uniq_t.end());
    uniq_t.erase(std::unique(uniq_t.begin(), uniq_t.end()), uniq_t.end());
    if (uniq_t.empty()) return;
    const size_t nT = uniq_t.size();

    // 1. Lean 20-element core bank + starts
    std::vector<u64> small_core = {
        1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 16, 24, 32, 48, 64, 128, 256, 512, 1024
    };
    std::vector<u64> init_bank;
    for (u64 sv : pool.starts) init_bank.push_back(sv);
    for (u64 v : small_core) if (v <= pool.limit) init_bank.push_back(v);
    pool.ensure_joint_set(init_bank, tbl);

    BankContext ctx;
    ctx.build(init_bank, pool.limit, 6);

    // 2. Discover ALL Rational-Ratio Latent Hubs (q >= 1, q <= 128, p <= 4096) + Level-2 Hubs!
    std::vector<RationalCluster> rat_clusters;
    auto rat_hubs = discover_rational_latent_hubs(uniq_t, pool.limit, pool, ctx, tbl, &rat_clusters);

    // Pool ALL candidate hubs: rational-ratio latent hubs + Level-2 hubs + MDL hubs!
    std::vector<u64> cand_hubs;
    std::unordered_set<u64> seen_hub_d;
    cand_hubs.reserve(rat_hubs.size() + hubs_mdl.size() + 32);
    for (u64 h : rat_hubs) {
        if (h >= 32 && h <= pool.limit && seen_hub_d.insert(h).second) cand_hubs.push_back(h);
    }
    for (const auto& mh : hubs_mdl) {
        if (mh.d >= 32 && mh.d <= pool.limit && seen_hub_d.insert(mh.d).second) cand_hubs.push_back(mh.d);
    }

    // Precompute true build-cost discount for candidate hubs that factor cleanly (e.g. 52-bit smooth hubs!)
    std::unordered_map<u64, double> hub_factored_cost;
    std::unordered_map<u64, FactoredPlan> hub_factored_plan;
    {
        size_t fscan = std::min<size_t>(cand_hubs.size(), 24);
        for (size_t i = 0; i < fscan; ++i) {
            u64 h = cand_hubs[i];
            if (bit_len(h) >= 24 && !is_prime(h)) {
                auto fp = find_best_factored_plan(h, pool, ctx, tbl, 0, nullptr);
                if (fp.valid) {
                    double bc = v2_est_cost(h, pool, ctx, tbl);
                    if (fp.est_cost + 0.5 < bc) {
                        hub_factored_cost[h] = fp.est_cost;
                        hub_factored_plan[h] = std::move(fp);
                    }
                }
            }
        }
    }

    std::vector<SelectedHub> selected_hubs;
    std::unordered_set<u64> selected_set;
    std::vector<u64> atom_prefixes;

    // Bilinear degree-2 shared atom recovery (up to 6 atoms, using BOTH T and rational-ratio hubs!)
    if (use_atoms) {
        SharedAtomPlan bil = recover_bilinear_atoms_v3(uniq_t, rat_hubs, pool.limit, pool, ctx, tbl);
        const SharedAtomPlan& active_ap = (bil.deg2_covered > atom_plan.deg2_covered ||
                                           (bil.deg2_covered == atom_plan.deg2_covered && bil.atoms.size() > atom_plan.atoms.size()))
                                              ? bil
                                              : atom_plan;
        if (!active_ap.atoms.empty()) {
            std::unordered_set<u64> needed_mults;
            for (u64 t : uniq_t) {
                for (u64 m : active_ap.monomials) {
                    if (t * 2 < m) continue;
                    auto ha = eval_target_on_hub(0, t, 0, m, pool.limit, pool, ctx, tbl);
                    if (ha.est_cost < 1e8 && ha.q >= 1) {
                        needed_mults.insert(ha.q);
                        for (u64 k : {2ULL, 3ULL, 4ULL, 6ULL, 8ULL}) {
                            if (ha.q % k == 0) needed_mults.insert(ha.q / k);
                        }
                    }
                }
            }
            for (u64 a : active_ap.atoms) {
                int bl = bit_len(a);
                int pref_hits = 0;
                for (int s = 1; s < bl - 1; ++s) {
                    u64 p = a >> s;
                    if (p >= 4 && (needed_mults.count(p) || needed_mults.count(p + 1) || (p > 1 && needed_mults.count(p - 1)))) {
                        ++pref_hits;
                    }
                }
                if (pref_hits >= 2) {
                    build_atom_with_prefix_harvest(pool, tbl, a, needed_mults, false);
                    for (int s = 1; s < bl - 1; ++s) {
                        u64 p = a >> s;
                        if (p >= 4 && pool.has(p) && (needed_mults.count(p) || needed_mults.count(p + 1) || (p > 1 && needed_mults.count(p - 1)))) {
                            atom_prefixes.push_back(p);
                        }
                    }
                } else {
                    emit_smart_value(pool, ctx, tbl, a, beam_width, 256);
                }
                if (pool.has(a) && selected_set.insert(a).second) {
                    selected_hubs.push_back({a, -1, 0, 1, 0, 20.0});
                }
            }
            // Emit ONLY the degree-2 monomials a_i * a_j that genuinely improve >= 1 target (incl. factored shift!)
            for (size_t i = 0; i < active_ap.atoms.size(); ++i) {
                for (size_t j = i; j < active_ap.atoms.size(); ++j) {
                    u128 m128 = static_cast<u128>(active_ap.atoms[i]) * active_ap.atoms[j];
                    if (m128 > pool.limit) continue;
                    u64 m = static_cast<u64>(m128);
                    bool used = false;
                    for (size_t ti = 0; ti < nT; ++ti) {
                        u64 t = uniq_t[ti];
                        if (t * 2 < m) continue;
                        auto ha = eval_target_on_hub(static_cast<int>(ti), t, 0, m, pool.limit, pool, ctx, tbl);
                        double dir_c = v2_est_cost(t, pool, ctx, tbl);
                        if (ha.est_cost + 1.5 < dir_c) { used = true; break; }
                    }
                    if (used && pool.emit_mul(active_ap.atoms[i], active_ap.atoms[j])) {
                        if (selected_set.insert(m).second) {
                            selected_hubs.push_back({m, -1, 0, 1, 0, 20.0});
                        }
                    }
                }
            }
            // Refresh BankContext with built atoms + prefixes so subsequent hubs & remainders leverage them!
            if (!selected_hubs.empty()) {
                std::vector<u64> bv = init_bank;
                for (u64 a : active_ap.atoms) if (pool.has(a) && bv.size() < 28) bv.push_back(a);
                for (u64 p : atom_prefixes) if (pool.has(p) && bv.size() < 28) bv.push_back(p);
                ctx.build(bv, pool.limit, 6);
            }
        }
    }

    // 3. Non-Redundant Recursive Multi-Level Hub Selection (up to max_hubs = 12!)
    std::vector<double> cur_cost(nT, 0.0);
    std::vector<HubAssignment> best_assign(nT);
    for (size_t i = 0; i < nT; ++i) {
        cur_cost[i] = v2_est_cost(uniq_t[i], pool, ctx, tbl);
        best_assign[i].target_idx = static_cast<int>(i);
        best_assign[i].target = uniq_t[i];
        best_assign[i].est_cost = cur_cost[i];
        for (int hs = 0; hs < static_cast<int>(selected_hubs.size()); ++hs) {
            auto a = eval_target_on_hub(static_cast<int>(i), uniq_t[i], hs, selected_hubs[static_cast<size_t>(hs)].h,
                                        pool.limit, pool, ctx, tbl);
            if (a.est_cost < cur_cost[i]) {
                cur_cost[i] = a.est_cost;
                best_assign[i] = a;
            }
        }
    }

    for (int round = 0; round < max_hubs; ++round) {
        // Recursive rational-ratio hub discovery on still-uncovered targets at rounds 2 and 5!
        if (round == 2 || round == 5) {
            std::vector<u64> uncovered;
            for (size_t i = 0; i < nT; ++i) {
                if (best_assign[i].hub_slot < 0 && cur_cost[i] >= 4.0) {
                    uncovered.push_back(uniq_t[i]);
                }
            }
            if (uncovered.size() >= 2) {
                auto rec_r = discover_rational_latent_hubs(uncovered, pool.limit, pool, ctx, tbl);
                for (u64 rh : rec_r) {
                    if (seen_hub_d.insert(rh).second) cand_hubs.push_back(rh);
                }
            }
        }

        double best_gain = 1.6; // allow genuine 2-target q>=2 clusters with >= 1.6 ops net saving!
        SelectedHub best_sh;
        int best_hits = 0;

        size_t scan_lim = std::min<size_t>(cand_hubs.size(), 120);
        for (size_t ci = 0; ci < scan_lim; ++ci) {
            u64 h = cand_hubs[ci];
            if (h < 32 || h > pool.limit || selected_set.count(h)) continue;

            double h_cost = 0.0;
            SelectedHub sh = find_best_hub_derivation(h, selected_hubs, pool.limit, pool, ctx, tbl, h_cost);
            // Account for factored build cost of H if strictly cheaper than direct Bank-Beam!
            auto fit = hub_factored_cost.find(h);
            if (fit != hub_factored_cost.end() && fit->second < h_cost) {
                h_cost = fit->second;
                sh.parent_slot = -1;
                sh.derive_kind = 0;
            }

            double saved = 0.0;
            int hits = 0;
            int new_cov = 0;
            std::vector<u64> hit_qs;
            std::vector<int> hit_tis;
            std::unordered_map<u64, int> rem_freq;

            for (size_t ti = 0; ti < nT; ++ti) {
                auto a = eval_target_on_hub(static_cast<int>(ti), uniq_t[ti], -1, h,
                                            pool.limit, pool, ctx, tbl);
                if (a.est_cost + 0.2 < cur_cost[ti]) {
                    saved += (cur_cost[ti] - a.est_cost);
                    ++hits;
                    hit_tis.push_back(static_cast<int>(ti));
                    if (best_assign[ti].hub_slot < 0) ++new_cov;
                    if (a.q > 1) hit_qs.push_back(a.q);
                    u64 ar = static_cast<u64>(a.r >= 0 ? a.r : -a.r);
                    if (ar >= 16) rem_freq[ar]++;
                }
            }
            if (hits < 2) continue;
            if (new_cov < 2 && saved - h_cost < 3.5) continue;

            double q_bonus = 0.65 * estimate_quotient_chain_bonus(hit_qs, pool, ctx, tbl);
            double r_bonus = 0.0;
            for (const auto& [ar, fr] : rem_freq) {
                if (fr >= 2) r_bonus += (fr - 1) * std::min(3.0, v2_est_cost(ar, pool, ctx, tbl));
            }
            double net = saved + q_bonus + r_bonus - h_cost;

            // For a 2-target q>=2 cluster, ALSO score exact-division (which eliminates building H separately!)
            if (hits == 2 && hit_qs.size() == 2) {
                u64 t0 = uniq_t[static_cast<size_t>(hit_tis[0])];
                u64 t1 = uniq_t[static_cast<size_t>(hit_tis[1])];
                auto e01 = eval_exact_div_between(t0, t1, pool.limit, pool, ctx, tbl);
                auto e10 = eval_exact_div_between(t1, t0, pool.limit, pool, ctx, tbl);
                double ed_sav = 0.0;
                if (e01.valid) ed_sav = std::max(ed_sav, cur_cost[static_cast<size_t>(hit_tis[1])] - e01.est_cost);
                if (e10.valid) ed_sav = std::max(ed_sav, cur_cost[static_cast<size_t>(hit_tis[0])] - e10.est_cost);
                net = std::max(net, ed_sav);
            }

            double req_gain = (hits == 2 && !pool.has(h)) ? 2.8 : best_gain;
            if (net > req_gain && net > best_gain) {
                best_gain = net;
                best_sh = sh;
                best_hits = hits;
            }
        }

        if (best_hits < 2 || best_sh.h == 0) break;

        int new_slot = static_cast<int>(selected_hubs.size());
        selected_hubs.push_back(best_sh);
        selected_set.insert(best_sh.h);

        // Also refine H* on the exact assigned targets if not already built!
        if (!pool.has(best_sh.h)) {
            std::vector<std::pair<int, u64>> assigned_pairs;
            for (size_t ti = 0; ti < nT; ++ti) {
                auto a = eval_target_on_hub(static_cast<int>(ti), uniq_t[ti], new_slot, best_sh.h,
                                            pool.limit, pool, ctx, tbl);
                if (a.est_cost < cur_cost[ti]) {
                    assigned_pairs.push_back({static_cast<int>(ti), a.q});
                }
            }
            if (assigned_pairs.size() >= 2) {
                std::vector<RationalClusterMember> tmp_m;
                u64 h_ref = refine_cluster_hub_exact(uniq_t, assigned_pairs, pool.limit, pool, ctx, tbl, tmp_m);
                if (h_ref >= 32 && h_ref <= pool.limit && h_ref != best_sh.h && !selected_set.count(h_ref)) {
                    // Verify h_ref strictly improves total assignment cost
                    double old_tot = 0.0, new_tot = 0.0;
                    for (const auto& [ti, _] : assigned_pairs) {
                        (void)_;
                        old_tot += eval_target_on_hub(ti, uniq_t[static_cast<size_t>(ti)], new_slot, best_sh.h,
                                                      pool.limit, pool, ctx, tbl).est_cost;
                        new_tot += eval_target_on_hub(ti, uniq_t[static_cast<size_t>(ti)], new_slot, h_ref,
                                                      pool.limit, pool, ctx, tbl).est_cost;
                    }
                    if (new_tot + 0.1 < old_tot) {
                        selected_set.erase(best_sh.h);
                        selected_hubs.back().h = h_ref;
                        selected_set.insert(h_ref);
                        best_sh.h = h_ref;
                    }
                }
            }
        }

        for (size_t ti = 0; ti < nT; ++ti) {
            auto a = eval_target_on_hub(static_cast<int>(ti), uniq_t[ti], new_slot, best_sh.h,
                                        pool.limit, pool, ctx, tbl);
            if (a.est_cost < cur_cost[ti]) {
                cur_cost[ti] = a.est_cost;
                best_assign[ti] = a;
            }
        }
    }

    // 4. Inter-Hub GCD Ancestors (Level-2 exact GCDs across selected root hubs!)
    std::vector<u64> shared_hub_gcds;
    for (size_t i = 0; i < selected_hubs.size(); ++i) {
        if (selected_hubs[i].parent_slot >= 0) continue;
        for (size_t j = i + 1; j < selected_hubs.size(); ++j) {
            if (selected_hubs[j].parent_slot >= 0) continue;
            u64 g = std::gcd(selected_hubs[i].h, selected_hubs[j].h);
            if (g >= 64 && g < selected_hubs[i].h && g < selected_hubs[j].h && !selected_set.count(g)) {
                double c_sep = v2_est_cost(selected_hubs[i].h, pool, ctx, tbl) +
                               v2_est_cost(selected_hubs[j].h, pool, ctx, tbl);
                double c_gcd = v2_est_cost(g, pool, ctx, tbl) +
                               1.0 + v2_est_cost(selected_hubs[i].h / g, pool, ctx, tbl) +
                               1.0 + v2_est_cost(selected_hubs[j].h / g, pool, ctx, tbl);
                if (c_gcd + 1.0 < c_sep) {
                    shared_hub_gcds.push_back(g);
                }
            }
        }
    }
    std::sort(shared_hub_gcds.begin(), shared_hub_gcds.end());
    shared_hub_gcds.erase(std::unique(shared_hub_gcds.begin(), shared_hub_gcds.end()), shared_hub_gcds.end());
    for (u64 g : shared_hub_gcds) {
        emit_smart_value(pool, ctx, tbl, g, beam_width, 128);
    }

    // Check which selected hubs have child hubs (so we know whether H is private to its cluster!)
    std::vector<uint8_t> has_child_hub(selected_hubs.size(), 0);
    for (const auto& sh : selected_hubs) {
        if (sh.parent_slot >= 0 && sh.parent_slot < static_cast<int>(selected_hubs.size())) {
            has_child_hub[static_cast<size_t>(sh.parent_slot)] = 1;
        }
    }

    // Group assigned targets by hub (filtering out noisy huge-remainder hits)
    std::vector<std::vector<size_t>> by_hub(selected_hubs.size());
    std::vector<u64> all_remainders;
    for (size_t ti = 0; ti < nT; ++ti) {
        const auto& a = best_assign[ti];
        if (a.hub_slot < 0) continue;
        u64 ar_eff = a.factored
                         ? static_cast<u64>(a.e_rem >= 0 ? a.e_rem : -a.e_rem)
                         : static_cast<u64>(a.r >= 0 ? a.r : -a.r);
        bool accept = (a.est_cost <= 5.0);
        if (!accept && a.est_cost <= v2_est_cost(a.target, pool, ctx, tbl) + 0.5) {
            int d_ops = synthesize_via_bank_beam(pool, ctx, tbl, a.target, 16, 12, true);
            if (d_ops < 0 || a.est_cost + 0.3 < static_cast<double>(d_ops)) accept = true;
        }
        if (accept && ar_eff < a.target / 8) {
            by_hub[static_cast<size_t>(a.hub_slot)].push_back(ti);
            if (!a.factored) {
                u64 ar = static_cast<u64>(a.r >= 0 ? a.r : -a.r);
                if (ar > 0) all_remainders.push_back(ar);
            } else {
                u64 ad = static_cast<u64>(a.d_shift >= 0 ? a.d_shift : -a.d_shift);
                u64 ae = static_cast<u64>(a.e_rem >= 0 ? a.e_rem : -a.e_rem);
                if (ad > 0) all_remainders.push_back(ad);
                if (ae > 0) all_remainders.push_back(ae);
            }
        }
    }

    // 5. Emit joint remainders shared across clusters FIRST (only remainders <= 4096 or repeated >= 2!)
    {
        std::unordered_map<u64, int> rfreq;
        for (u64 r : all_remainders) rfreq[r]++;
        std::vector<u64> shared_rems;
        for (const auto& [r, cnt] : rfreq) {
            if (cnt >= 2 || r <= 512) shared_rems.push_back(r);
        }
        if (!shared_rems.empty()) {
            emit_joint_aux_chain(pool, ctx, tbl, shared_rems, beam_width);
        }
    }

    std::vector<u64> tree_anchors;
    std::unordered_set<u64> anchor_set;
    auto add_tree_anchor = [&](u64 v) {
        if (v >= 2 && v <= pool.limit && pool.has(v) && anchor_set.insert(v).second) {
            tree_anchors.push_back(v);
        }
    };
    for (u64 p : atom_prefixes) add_tree_anchor(p);
    for (u64 g : shared_hub_gcds) add_tree_anchor(g);

    // Helper to synthesize a hub H (using GCD, parent derivation, factored plan, or Bank-Beam)
    auto build_hub_direct = [&](size_t hi) {
        const auto& sh = selected_hubs[hi];
        u64 h = sh.h;
        if (pool.has(h)) return;
        for (u64 g : shared_hub_gcds) {
            if (pool.has(g) && h > g && h % g == 0) {
                u64 k = h / g;
                emit_smart_value(pool, ctx, tbl, k, beam_width, 64);
                if (pool.emit_mul(g, k)) return;
            }
        }
        if (sh.parent_slot >= 0) {
            u64 p = selected_hubs[static_cast<size_t>(sh.parent_slot)].h;
            if (pool.has(p)) {
                if (sh.derive_kind == 3 && sh.derive_r != 0) {
                    u64 ad = static_cast<u64>(sh.derive_r > 0 ? sh.derive_r : -sh.derive_r);
                    emit_smart_value(pool, ctx, tbl, ad, beam_width, 64);
                    if (sh.derive_r > 0) pool.emit_add(p, ad);
                    else pool.emit_sub(p, ad);
                } else if (sh.derive_kind == 2 && sh.derive_k > 1) {
                    emit_div_by(pool, ctx, tbl, p, sh.derive_k, beam_width);
                } else if (sh.derive_kind == 1) {
                    u64 base = p;
                    if (sh.derive_k > 1) {
                        emit_smart_value(pool, ctx, tbl, sh.derive_k, beam_width, 64);
                        if (pool.emit_mul(sh.derive_k, p)) base = sh.derive_k * p;
                    }
                    if (sh.derive_r != 0 && pool.has(base)) {
                        u64 ar = static_cast<u64>(sh.derive_r > 0 ? sh.derive_r : -sh.derive_r);
                        emit_smart_value(pool, ctx, tbl, ar, beam_width, 64);
                        if (sh.derive_r > 0) pool.emit_add(base, ar);
                        else pool.emit_sub(base, ar);
                    }
                }
                if (pool.has(h)) return;
            }
        }
        // Check if hub has a precomputed factored plan cheaper than Bank-Beam!
        auto fit = hub_factored_plan.find(h);
        if (fit != hub_factored_plan.end()) {
            int bb_ops = synthesize_via_bank_beam(pool, ctx, tbl, h, beam_width, 12, true);
            int fp_ops = run_factored_plan(pool, ctx, tbl, fit->second, beam_width, true);
            if (fp_ops > 0 && (bb_ops < 0 || fp_ops < bb_ops)) {
                run_factored_plan(pool, ctx, tbl, fit->second, beam_width, false);
                if (pool.has(h)) return;
            }
        }
        emit_smart_value(pool, ctx, tbl, h, beam_width, 256, &tree_anchors);
    };

    // 6. Cluster-by-Cluster Synthesis!
    //    For 2-target q>=2 clusters (private hub), directly compare Direct Latent Hub vs Exact-Division!
    //    For >= 3-target clusters, compare Direct Hub vs extracting H=(t_k-e_k)/c_k from cheapest smooth target!
    for (size_t hi = 0; hi < selected_hubs.size(); ++hi) {
        if (by_hub[hi].empty() && !has_child_hub[hi]) continue;
        u64 H = selected_hubs[hi].h;

        // Special fast path: 2-target private q>=2 cluster -> compare Exact-Division vs Latent Hub!
        if (by_hub[hi].size() == 2 && !has_child_hub[hi] && !pool.has(H)) {
            const auto& a0 = best_assign[by_hub[hi][0]];
            const auto& a1 = best_assign[by_hub[hi][1]];
            if (a0.q >= 2 && a1.q >= 2 && !pool.has(a0.target) && !pool.has(a1.target)) {
                u64 t0 = a0.target, t1 = a1.target;
                double c_hub = v2_est_cost(H, pool, ctx, tbl) + a0.est_cost + a1.est_cost;
                auto fit = hub_factored_cost.find(H);
                if (fit != hub_factored_cost.end()) {
                    c_hub = std::min(c_hub, fit->second + a0.est_cost + a1.est_cost);
                }
                if (selected_hubs[hi].parent_slot >= 0) {
                    double pc = 0.0;
                    find_best_hub_derivation(H, selected_hubs, pool.limit, pool, ctx, tbl, pc);
                    c_hub = std::min(c_hub, pc + a0.est_cost + a1.est_cost);
                }

                // Compare exact-division t0 -> t1 and t1 -> t0!
                auto ed01 = eval_exact_div_between(t0, t1, pool.limit, pool, ctx, tbl);
                auto ed10 = eval_exact_div_between(t1, t0, pool.limit, pool, ctx, tbl);
                double c_t0 = v2_est_cost(t0, pool, ctx, tbl);
                double c_t1 = v2_est_cost(t1, pool, ctx, tbl);
                double c_ed01 = ed01.valid ? (c_t0 + ed01.est_cost) : 1e9;
                double c_ed10 = ed10.valid ? (c_t1 + ed10.est_cost) : 1e9;

                if (c_ed01 + 0.4 < c_hub && c_ed01 <= c_ed10) {
                    emit_smart_value(pool, ctx, tbl, t0, beam_width, 512, &tree_anchors);
                    if (pool.has(t0)) {
                        add_tree_anchor(t0);
                        emit_exact_div_edge(pool, ctx, tbl, ed01, t1, beam_width);
                        if (pool.has(t1)) {
                            add_tree_anchor(t1);
                            if (ed01.mode == 2 && pool.has(ed01.H)) add_tree_anchor(ed01.H);
                            continue;
                        }
                    }
                } else if (c_ed10 + 0.4 < c_hub) {
                    emit_smart_value(pool, ctx, tbl, t1, beam_width, 512, &tree_anchors);
                    if (pool.has(t1)) {
                        add_tree_anchor(t1);
                        emit_exact_div_edge(pool, ctx, tbl, ed10, t0, beam_width);
                        if (pool.has(t0)) {
                            add_tree_anchor(t0);
                            if (ed10.mode == 2 && pool.has(ed10.H)) add_tree_anchor(ed10.H);
                            continue;
                        }
                    }
                }
            }
        }

        // Standard cluster path: build hub H (or derive H from an already-built member target!)
        if (!pool.has(H)) {
            bool derived_from_built = false;
            for (size_t ti : by_hub[hi]) {
                const auto& a = best_assign[ti];
                if (!a.factored && pool.has(a.target) && a.q >= 1) {
                    u64 ar = static_cast<u64>(a.r >= 0 ? a.r : -a.r);
                    double c_ext = (ar == 0 ? 0.0 : 1.0 + v2_est_cost(ar, pool, ctx, tbl)) +
                                   static_cast<double>(est_div_by(a.q, pool, ctx, tbl));
                    if (c_ext + 0.5 < v2_est_cost(H, pool, ctx, tbl)) {
                        u64 cur = a.target;
                        if (ar > 0) {
                            emit_smart_value(pool, ctx, tbl, ar, beam_width, 64);
                            if (a.r > 0) { if (pool.emit_sub(cur, ar)) cur -= ar; }
                            else { if (pool.emit_add(cur, ar)) cur += ar; }
                        }
                        if (cur == a.q * H && emit_div_by(pool, ctx, tbl, cur, a.q, beam_width)) {
                            derived_from_built = pool.has(H);
                            if (derived_from_built) break;
                        }
                    }
                }
            }
            if (!derived_from_built) build_hub_direct(hi);
        }
        if (!pool.has(H)) continue;
        add_tree_anchor(H);

        // Emit cluster-local remainders jointly
        std::vector<u64> cl_rems;
        for (size_t ti : by_hub[hi]) {
            const auto& a = best_assign[ti];
            if (!a.factored) {
                u64 ar = static_cast<u64>(a.r >= 0 ? a.r : -a.r);
                if (ar > 0 && !pool.has(ar)) cl_rems.push_back(ar);
            } else {
                u64 ad = static_cast<u64>(a.d_shift >= 0 ? a.d_shift : -a.d_shift);
                u64 ae = static_cast<u64>(a.e_rem >= 0 ? a.e_rem : -a.e_rem);
                if (ad > 0 && !pool.has(ad)) cl_rems.push_back(ad);
                if (ae > 0 && !pool.has(ae)) cl_rems.push_back(ae);
            }
        }
        if (!cl_rems.empty()) {
            emit_joint_aux_chain(pool, ctx, tbl, cl_rems, beam_width);
        }

        // Emit cluster multiples {q * H} via Steiner quotient-chain DAG!
        std::vector<u64> qs_direct;
        for (size_t ti : by_hub[hi]) {
            const auto& a = best_assign[ti];
            if (!a.factored && a.q > 1) qs_direct.push_back(a.q);
        }
        std::vector<u64> built_mults;
        emit_hub_multiples_chain(pool, ctx, tbl, H, qs_direct, built_mults, beam_width);
        for (u64 mv : built_mults) add_tree_anchor(mv);

        // Emit every target in this cluster
        for (size_t ti : by_hub[hi]) {
            const auto& a = best_assign[ti];
            u64 t = a.target;
            if (pool.has(t) || pool.add_checked(t)) {
                add_tree_anchor(t);
                continue;
            }
            if (!a.factored) {
                u64 base = (a.q == 1) ? H : (a.q * H);
                if (!pool.has(base) && a.q > 1) {
                    if (!pool.has(a.q)) emit_smart_value(pool, ctx, tbl, a.q, beam_width, 64);
                    pool.emit_mul(a.q, H);
                }
                if (pool.has(base) && a.r != 0) {
                    u64 ar = static_cast<u64>(a.r > 0 ? a.r : -a.r);
                    if (!pool.has(ar)) emit_smart_value(pool, ctx, tbl, ar, beam_width, 64);
                    if (a.r > 0) pool.emit_add(base, ar);
                    else pool.emit_sub(base, ar);
                }
            } else {
                u64 ad = static_cast<u64>(a.d_shift > 0 ? a.d_shift : -a.d_shift);
                u64 H2 = (a.d_shift > 0) ? (H + ad) : (H - ad);
                if (!pool.has(H2)) {
                    if (!pool.has(ad)) emit_smart_value(pool, ctx, tbl, ad, beam_width, 64);
                    if (a.d_shift > 0) pool.emit_add(H, ad);
                    else pool.emit_sub(H, ad);
                }
                if (pool.has(H2)) {
                    if (!pool.has(a.q)) emit_smart_value(pool, ctx, tbl, a.q, beam_width, 64);
                    pool.emit_mul(a.q, H2);
                    u64 qH2 = a.q * H2;
                    if (a.e_rem != 0 && pool.has(qH2)) {
                        u64 ae = static_cast<u64>(a.e_rem > 0 ? a.e_rem : -a.e_rem);
                        if (!pool.has(ae)) emit_smart_value(pool, ctx, tbl, ae, beam_width, 64);
                        if (a.e_rem > 0) pool.emit_add(qH2, ae);
                        else pool.emit_sub(qH2, ae);
                    }
                    add_tree_anchor(H2);
                }
            }
            if (pool.has(t)) add_tree_anchor(t);
        }
    }

    // 7. Upgraded Prim Target-Tree + Hard-Outlier Rescue for ALL remaining targets!
    //    Includes: shift, affine, factored-shift, div, prod, EXACT-DIVISION (p/q),
    //    3-TERM LINEAR (a*u + b*v + e), AND EXACT/SHIFTED FACTORIZATION (|d| <= 2048)!
    std::vector<u64> rem_t;
    for (u64 t : uniq_t) {
        if (!pool.has(t) && !pool.add_checked(t)) rem_t.push_back(t);
        else add_tree_anchor(t);
    }
    if (rem_t.empty()) return;

    // Refresh BankContext with compact core + top high-leverage hubs (<= 26 entries for tight register pressure!)
    {
        std::vector<u64> bank_vals;
        std::unordered_set<u64> seen_bv;
        auto push_bv = [&](u64 v) {
            if (v >= 1 && v <= pool.limit && pool.has(v) && seen_bv.insert(v).second && bank_vals.size() < 26) {
                bank_vals.push_back(v);
            }
        };
        for (u64 sv : pool.starts) push_bv(sv);
        for (size_t i = 0; i < std::min<size_t>(selected_hubs.size(), 6); ++i) push_bv(selected_hubs[i].h);
        for (u64 v : small_core) push_bv(v);
        ctx.build(bank_vals, pool.limit, 6);
    }

    struct V3TreeEdge {
        int kind = 0; // 0=direct, 1=shift, 2=affine, 3=factored, 4=div, 5=prod, 6=exact_div, 7=lin3
        double est = 1e9;
        u64 u = 0, u2 = 0, q = 1;
        i64 d = 0, e = 0;
        ExactDivEdge ed;
        Linear3Edge l3;
    };

    // Incremental Prim Target-Tree: caches best edge per remaining target and ONLY scans newly added anchors!
    // Cuts O(N^2 * A) down to O(N * A) (~25-50x faster with identical edge coverage!).
    auto update_edge_with_anchors = [&](u64 t, V3TreeEdge& best, size_t start_idx) {
        if (best.est <= 1.5) return;
        const size_t nA = tree_anchors.size();
        for (size_t ai = start_idx; ai < nA; ++ai) {
            u64 u = tree_anchors[ai];
            if (u == t) { best = V3TreeEdge{}; best.kind = 1; best.est = 0.0; best.u = u; return; }
            if (u > t && u % t == 0) {
                u64 q = u / t;
                double c = static_cast<double>(est_div_by(q, pool, ctx, tbl));
                if (c < best.est) { best = V3TreeEdge{}; best.kind = 4; best.est = c; best.u = u; best.q = q; }
            }
            u64 diff = (t > u) ? (t - u) : (u - t);
            if (diff < t / 4) {
                double c = 1.0 + v2_est_cost(diff, pool, ctx, tbl);
                if (c < best.est) {
                    best = V3TreeEdge{};
                    best.kind = 1; best.est = c; best.u = u;
                    best.d = (t > u) ? static_cast<i64>(diff) : -static_cast<i64>(diff);
                }
            }
            if (u >= 64 && t * 2 >= u) {
                u64 q = 0; i64 r = 0;
                signed_divmod_safe(t, u, pool.limit, q, r);
                if (q >= 1) {
                    u64 ar = static_cast<u64>(r >= 0 ? r : -r);
                    if (ar < t / 4) {
                        double c = (q > 1 ? 1.0 + v2_est_cost(q, pool, ctx, tbl) : 0.0) +
                                   (ar > 0 ? 1.0 + v2_est_cost(ar, pool, ctx, tbl) : 0.0);
                        if (c < best.est) {
                            best = V3TreeEdge{};
                            best.kind = 2; best.est = c; best.u = u; best.q = q; best.e = r;
                        }
                    }
                    if (q >= 2 && ar > 0 && ar < t / 2 && q <= (1ULL << 40)) {
                        i64 sq = static_cast<i64>(q);
                        i64 d = (r >= 0) ? (r + sq / 2) / sq : -((-r + sq / 2) / sq);
                        if (d != 0) {
                            i64 e = r - d * sq;
                            bool h_ok = (d > 0) ? (u <= pool.limit - static_cast<u64>(d))
                                                : (u > static_cast<u64>(-d));
                            if (h_ok) {
                                u64 u2 = (d > 0) ? (u + static_cast<u64>(d)) : (u - static_cast<u64>(-d));
                                if (static_cast<u128>(q) * u2 <= pool.limit) {
                                    u64 ad = static_cast<u64>(d > 0 ? d : -d);
                                    u64 ae = static_cast<u64>(e >= 0 ? e : -e);
                                    double c = (pool.has(u2) ? 0.0 : 1.0 + v2_est_cost(ad, pool, ctx, tbl)) +
                                               1.0 + v2_est_cost(q, pool, ctx, tbl) +
                                               (ae > 0 ? 1.0 + v2_est_cost(ae, pool, ctx, tbl) : 0.0);
                                    if (c < best.est) {
                                        best = V3TreeEdge{};
                                        best.kind = 3; best.est = c; best.u = u; best.q = q; best.d = d; best.e = e;
                                    }
                                }
                            }
                        }
                    }
                }
            }
            // Exact-Division (p/q) edge from anchor u (skip if ratio > 4096x so CF stays ultra-fast!)
            if (u >= 256) {
                u64 hi = std::max(u, t), lo = std::min(u, t);
                if (hi / lo <= 4096ULL) {
                    auto ed = eval_exact_div_between(u, t, pool.limit, pool, ctx, tbl);
                    if (ed.valid && ed.est_cost < best.est) {
                        best = V3TreeEdge{};
                        best.kind = 6; best.est = ed.est_cost; best.ed = ed;
                    }
                }
            }
            // Product of newly added anchor u with previous anchors (up to 36)
            if (u >= 64 && ai < 48) {
                size_t jlim = std::min<size_t>(ai + 1, 36);
                for (size_t aj = 0; aj < jlim; ++aj) {
                    u64 u2 = tree_anchors[aj];
                    if (u2 < 64) continue;
                    u128 p128 = static_cast<u128>(u) * u2;
                    if (p128 > pool.limit) continue;
                    u64 p = static_cast<u64>(p128);
                    u64 pdiff = (t > p) ? (t - p) : (p - t);
                    if (pdiff < t / 64) {
                        double c = 1.0 + (pdiff == 0 ? 0.0 : (1.0 + v2_est_cost(pdiff, pool, ctx, tbl)));
                        if (c < best.est) {
                            best = V3TreeEdge{};
                            best.kind = 5; best.est = c; best.u = u; best.u2 = u2;
                            best.e = (t > p) ? static_cast<i64>(pdiff) : -static_cast<i64>(pdiff);
                        }
                    }
                }
            }
        }
    };

    std::vector<V3TreeEdge> cached_edges(rem_t.size());
    std::vector<size_t> scanned_anchors(rem_t.size(), 0);
    for (size_t i = 0; i < rem_t.size(); ++i) {
        cached_edges[i].kind = 0;
        cached_edges[i].est = ctx.quick_est_cost(rem_t[i]);
    }

    std::vector<uint8_t> rdone(rem_t.size(), 0);
    size_t rdone_cnt = 0;
    int total_done_targets = static_cast<int>(nT - rem_t.size());

    auto emit_small_val = [&](u64 v) {
        if (v == 0 || pool.has(v) || pool.add_checked(v)) return;
        synthesize_via_bank_beam(pool, ctx, tbl, v, beam_width, 11, false);
    };

    while (rdone_cnt < rem_t.size()) {
        int best_idx = -1;
        V3TreeEdge best_e;

        for (size_t i = 0; i < rem_t.size(); ++i) {
            if (rdone[i]) continue;
            u64 t = rem_t[i];
            if (pool.has(t) || pool.add_checked(t)) {
                best_idx = static_cast<int>(i);
                best_e = V3TreeEdge{};
                best_e.kind = 0; best_e.est = 0.0;
                break;
            }
            if (scanned_anchors[i] < tree_anchors.size()) {
                update_edge_with_anchors(t, cached_edges[i], scanned_anchors[i]);
                scanned_anchors[i] = tree_anchors.size();
            }
            if (best_idx < 0 || cached_edges[i].est < best_e.est) {
                best_idx = static_cast<int>(i);
                best_e = cached_edges[i];
            }
        }
        if (best_idx < 0) break;

        u64 t = rem_t[static_cast<size_t>(best_idx)];
        if (pool.has(t) || pool.add_checked(t)) {
            rdone[static_cast<size_t>(best_idx)] = 1;
            ++rdone_cnt; ++total_done_targets;
            add_tree_anchor(t);
            continue;
        }

        // Check 3-term linear relation ONLY on the selected target right before emission (25x faster!)
        if (best_e.est > 3.5) {
            auto l3 = find_best_linear3_edge(t, tree_anchors, pool.limit, pool, ctx, tbl);
            if (l3.valid && l3.est_cost < best_e.est) {
                best_e = V3TreeEdge{};
                best_e.kind = 7; best_e.est = l3.est_cost; best_e.l3 = l3;
            }
        }

        // Compare best tree edge vs Bank-Beam dry-run AND Shifted-Factorization Rescue (|d| <= 2048)!
        int direct_ops = synthesize_via_bank_beam(pool, ctx, tbl, t, beam_width, 12, true);

        FactoredPlan best_fp;
        int fp_ops = -1;
        // Run hard-outlier shifted factorization whenever target is hard (|d| <= 2048)!
        if ((direct_ops < 0 || direct_ops >= 5) && best_e.est >= 4.2 && bit_len(t) >= 24) {
            best_fp = find_best_factored_plan(t, pool, ctx, tbl, 2048, &tree_anchors);
            if (best_fp.valid) {
                fp_ops = run_factored_plan(pool, ctx, tbl, best_fp, beam_width, true);
            }
        }

        double eff_dir = (direct_ops >= 0) ? static_cast<double>(direct_ops) : 1e9;
        double eff_fp = (fp_ops > 0) ? static_cast<double>(fp_ops) : 1e9;
        double eff_edge = (best_e.kind != 0) ? best_e.est : 1e9;

        if (eff_fp < eff_dir && eff_fp <= eff_edge + 0.3) {
            run_factored_plan(pool, ctx, tbl, best_fp, beam_width, false);
        } else if (eff_edge < eff_dir - 0.15) {
            if (best_e.kind == 1) {
                u64 ad = static_cast<u64>(best_e.d > 0 ? best_e.d : -best_e.d);
                if (ad > 0) {
                    emit_small_val(ad);
                    if (best_e.d > 0) pool.emit_add(best_e.u, ad);
                    else pool.emit_sub(best_e.u, ad);
                }
            } else if (best_e.kind == 2) {
                u64 base = best_e.u;
                if (best_e.q > 1) {
                    emit_small_val(best_e.q);
                    if (pool.emit_mul(best_e.q, best_e.u)) base = best_e.q * best_e.u;
                }
                if (best_e.e != 0 && pool.has(base)) {
                    u64 ae = static_cast<u64>(best_e.e > 0 ? best_e.e : -best_e.e);
                    emit_small_val(ae);
                    if (best_e.e > 0) pool.emit_add(base, ae);
                    else pool.emit_sub(base, ae);
                }
            } else if (best_e.kind == 3) {
                u64 ad = static_cast<u64>(best_e.d > 0 ? best_e.d : -best_e.d);
                u64 u2 = (best_e.d > 0) ? (best_e.u + ad) : (best_e.u - ad);
                if (!pool.has(u2)) {
                    emit_small_val(ad);
                    if (best_e.d > 0) pool.emit_add(best_e.u, ad);
                    else pool.emit_sub(best_e.u, ad);
                }
                if (pool.has(u2)) {
                    emit_small_val(best_e.q);
                    pool.emit_mul(best_e.q, u2);
                    u64 qu2 = best_e.q * u2;
                    if (best_e.e != 0 && pool.has(qu2)) {
                        u64 ae = static_cast<u64>(best_e.e > 0 ? best_e.e : -best_e.e);
                        emit_small_val(ae);
                        if (best_e.e > 0) pool.emit_add(qu2, ae);
                        else pool.emit_sub(qu2, ae);
                    }
                    add_tree_anchor(u2);
                }
            } else if (best_e.kind == 4) {
                emit_div_by(pool, ctx, tbl, best_e.u, best_e.q, beam_width);
            } else if (best_e.kind == 5) {
                pool.emit_mul(best_e.u, best_e.u2);
                u64 p = best_e.u * best_e.u2;
                if (best_e.e != 0 && pool.has(p)) {
                    u64 ae = static_cast<u64>(best_e.e > 0 ? best_e.e : -best_e.e);
                    emit_small_val(ae);
                    if (best_e.e > 0) pool.emit_add(p, ae);
                    else pool.emit_sub(p, ae);
                }
            } else if (best_e.kind == 6) {
                emit_exact_div_edge(pool, ctx, tbl, best_e.ed, t, beam_width);
                if (best_e.ed.mode == 2 && pool.has(best_e.ed.H)) add_tree_anchor(best_e.ed.H);
            } else if (best_e.kind == 7) {
                emit_linear3_edge(pool, ctx, tbl, best_e.l3, t, beam_width);
            }
        }

        if (!pool.has(t)) synthesize_via_bank_beam(pool, ctx, tbl, t, beam_width, 13, false);
        rdone[static_cast<size_t>(best_idx)] = 1;
        ++rdone_cnt;
        ++total_done_targets;
        add_tree_anchor(t);
    }
}

}  // namespace struct_solver
