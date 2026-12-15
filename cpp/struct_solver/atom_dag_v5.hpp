#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "math_utils.hpp"
#include "value_pool.hpp"
#include "steiner_mult.hpp"
#include "bank_beam.hpp"
#include "rational_hub_v3.hpp"
#include "offset_compress_v4.hpp"
#include "multi_hub_v4.hpp"

namespace struct_solver {

// ============================================================================
// StructSolver v5 — Component 1: Multi-Scale Atom-DAG Solver
//   - Multi-scale 8-28 bit atoms A in [64 .. 1e8] with scale-adaptive scoring
//     (fixes bilinear_v4's [1000, 2.5e6] and bits >= 3.8 blind spots!)
//   - Near-square & near-cube discovery, all-pairs CF, shifted Pollard-Rho
//     cofactor sharing, hub factorization, and 3-pass quotient propagation
//   - Binary/NAF prefix harvesting (a >> s, (a >> s) +- 1)
//   - Degree-1, Degree-2 (a_i*a_j), AND Degree-3 (a_i*a_j*a_k) monomials
//   - Unbounded smooth/factored multiplier estimation & emission
//   - Recursive Layer-3+ target-to-target, rational-ratio, and V_a*V_b reuse
// ============================================================================

struct AtomCandV5 {
    u64 val = 0;
    double score = 0.0;
    int hits = 0;
    int quad_hits = 0;
};

struct AtomScoreV5 {
    double score = 0.0;
    int hits = 0;
    int quad_hits = 0;
};

// Fast smooth/factored multiplier cost estimate (works for arbitrarily large smooth q!).
inline double est_mult_cost_v5(u64 q,
                               const ValuePool& pool,
                               const DagOffsetBank& bank,
                               const BankContext& ctx,
                               const SmallCostTable& tbl) {
    if (q <= 1) return 0.0;
    if (pool.has(q)) return 0.0;
    double c_base = std::min(est_offset_cost_v4(q, bank, tbl, 2),
                             v2_est_cost(q, pool, ctx, tbl));
    if (q <= 4096ULL || c_base <= 3.5) return c_base;

    // Quick trial division by primes <= 109 + check if cofactor is cheap/in-pool
    static constexpr u64 kFastP[] = {
        2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47,
        53, 59, 61, 67, 71, 73, 79, 83, 89, 97, 101, 103, 107, 109
    };
    u64 rem = q;
    int smooth_ops = 0;
    int distinct_big = 0;
    for (u64 p : kFastP) {
        if (p * p > rem) break;
        if (rem % p == 0) {
            int e = 0;
            while (rem % p == 0) { rem /= p; ++e; }
            // Powers of p via repeated squaring / small table
            smooth_ops += (e == 1) ? 1 : (1 + bit_len(static_cast<u64>(e)));
            if (p > 19 && !pool.has(p)) ++distinct_big;
        }
    }
    if (smooth_ops > 0) {
        double c_rem = 0.0;
        if (rem > 1) {
            if (pool.has(rem)) c_rem = 1.0;
            else if (rem <= 4096ULL) c_rem = 1.0 + est_offset_cost_v4(rem, bank, tbl, 2);
            else c_rem = 1.0 + std::min(est_offset_cost_v4(rem, bank, tbl, 2),
                                        0.42 * bit_len(rem) + 1.5);
        }
        double c_fac = static_cast<double>(smooth_ops) * 0.72 +
                       static_cast<double>(distinct_big) * 0.9 + c_rem;
        if (c_fac < c_base) return c_fac;
    }
    return c_base;
}

// Emit an arbitrary multiplier q (preferring DagOffsetBank, smooth/factored decomposition, or Bank-Beam).
inline bool emit_mult_smart_v5(ValuePool& pool,
                               DagOffsetBank& bank,
                               BankContext& ctx,
                               const SmallCostTable& tbl,
                               u64 q,
                               int beam_width = 18) {
    if (q == 0 || q > pool.limit) return false;
    if (pool.has(q)) return true;

    // 0/1/2-op DagOffsetBank hit
    auto pl = plan_offset_v4(q, bank, 2);
    if (pl.cost <= 2) {
        if (emit_offset_plan_v4(pool, bank, pl)) return true;
    }

    if (q <= 4096ULL) {
        return emit_offset_smart_v4(pool, bank, ctx, tbl, q, beam_width);
    }

    // Check if q = p * r where p is already in pool (e.g. an atom or prefix!)
    {
        u64 best_p = 0;
        double best_c = 1e9;
        for (u64 v : pool.vals) {
            if (v < 8ULL || v >= q) continue;
            if (q % v == 0) {
                u64 r = q / v;
                double c = 1.0 + est_mult_cost_v5(r, pool, bank, ctx, tbl);
                if (c < best_c) { best_c = c; best_p = v; }
            }
        }
        if (best_p > 0 && best_c + 0.5 < v2_est_cost(q, pool, ctx, tbl)) {
            u64 r = q / best_p;
            if (emit_mult_smart_v5(pool, bank, ctx, tbl, r, beam_width)) {
                if (pool.emit_mul(best_p, r)) {
                    bank.promote(q);
                    return true;
                }
            }
        }
    }

    // Check smooth / semi-smooth factorization of q
    {
        std::vector<std::pair<u64, int>> pf;
        u64 cof = trial_factor_bounded(q, 2048, pf);
        if (!pf.empty() && (cof == 1 || cof < q / 16ULL)) {
            // Group into balanced small/medium chunks <= 65536 when possible to minimize ops!
            std::vector<u64> factors;
            for (const auto& [p, e] : pf) {
                // Build p^e cleanly
                u64 pe = 1;
                int rem_e = e;
                while (rem_e > 0) {
                    if (pe * p <= 4096ULL) {
                        pe *= p;
                        --rem_e;
                    } else {
                        if (pe > 1) factors.push_back(pe);
                        pe = p;
                        --rem_e;
                    }
                }
                if (pe > 1) factors.push_back(pe);
            }
            if (cof > 1) {
                if (cof <= 10000000000ULL && !is_prime(cof)) {
                    std::vector<u64> cf;
                    factor_rec(cof, cf, 3000);
                    for (u64 f : cf) factors.push_back(f);
                } else {
                    factors.push_back(cof);
                }
            }
            // Greedily merge pairs of small factors whose product <= 4096 and cheap in bank/tbl
            std::sort(factors.begin(), factors.end());
            bool merged = true;
            while (merged && factors.size() >= 2) {
                merged = false;
                for (size_t i = 0; i + 1 < factors.size(); ++i) {
                    u128 prod = static_cast<u128>(factors[i]) * factors[i + 1];
                    if (prod <= 1024ULL) {
                        u64 p64 = static_cast<u64>(prod);
                        if (pool.has(p64) || tbl.dist[p64] <= 2) {
                            factors[i] = p64;
                            factors.erase(factors.begin() + static_cast<ptrdiff_t>(i + 1));
                            merged = true;
                            break;
                        }
                    }
                }
            }
            // Estimate factored cost vs direct Bank-Beam cost
            double fcost = static_cast<double>(factors.size() > 0 ? factors.size() - 1 : 0);
            for (u64 f : factors) {
                if (!pool.has(f)) fcost += est_offset_cost_v4(f, bank, tbl, 2);
            }
            double direct_c = v2_est_cost(q, pool, ctx, tbl);
            if (factors.size() >= 2 && fcost + 0.5 < direct_c) {
                // Emit factors (deduplicated) and fold product
                u64 acc = 1;
                std::sort(factors.rbegin(), factors.rend());
                bool ok = true;
                for (u64 f : factors) {
                    if (!pool.has(f)) {
                        if (!emit_offset_smart_v4(pool, bank, ctx, tbl, f, beam_width)) {
                            ok = false;
                            break;
                        }
                    }
                    if (acc == 1) {
                        acc = f;
                    } else {
                        if (!pool.emit_mul(acc, f)) {
                            ok = false;
                            break;
                        }
                        acc *= f;
                        bank.promote(acc);
                    }
                }
                if (ok && pool.has(q)) return true;
            }
        }
    }

    return emit_offset_smart_v4(pool, bank, ctx, tbl, q, beam_width);
}

// Statistically calibrated MDL atom scorer for Layer-1 base atoms A in [64 .. 4e6] (8-22 bits).
// Prevents noisy high-residual 20b candidates and 26b composite products from crowding out
// true 11-21 bit multiplicative basis atoms!
inline AtomScoreV5 score_atom_v5(u64 A,
                                 const std::vector<u64>& T_sorted,
                                 const std::vector<u64>* hubs_opt = nullptr) {
    AtomScoreV5 res;
    if (A < 64ULL || A > 4000000ULL) return res;
    const double dA = static_cast<double>(A);
    const u64 max_r = (A < 4096ULL)
                          ? std::min<u64>(512ULL, A / 4ULL)
                          : (A >= 100000ULL
                                 ? std::min<u64>(45000ULL, A / 12ULL)
                                 : std::min<u64>(24000ULL, std::max<u64>(2048ULL, A / 16ULL)));
    double score = 0.0;
    int hits = 0;
    int quad_hits = 0;

    static constexpr u64 kQuadQ[] = {1, 2, 3, 4, 5, 6, 8, 9, 10, 12, 16, 18, 24, 25, 32, 36, 48, 64, 100, 121, 144};
    const u128 A2 = static_cast<u128>(A) * A;

    for (u64 t : T_sorted) {
        if (t < A * 4ULL) continue;
        // 1. Direct near-square hit t ~ q * A^2 (extremely high SNR even if |r| ~ 1000!)
        if (A2 >= 65536ULL && static_cast<u128>(t) * 2 >= A2 && static_cast<u128>(t) <= A2 * 256ULL) {
            u64 qsq = static_cast<u64>((static_cast<u128>(t) + A2 / 2) / A2);
            if (qsq >= 1 && qsq <= 144) {
                bool nice_q = false;
                for (u64 kq : kQuadQ) {
                    if (kq == qsq) { nice_q = true; break; }
                }
                if (nice_q) {
                    u128 p2 = A2 * qsq;
                    u128 diff = (static_cast<u128>(t) >= p2) ? (static_cast<u128>(t) - p2)
                                                             : (p2 - static_cast<u128>(t));
                    if (diff <= 4096ULL && diff * 32ULL < A2) {
                        ++quad_hits;
                        ++hits;
                        double qbits = std::log2(static_cast<double>(A2) / (2.0 * static_cast<double>(diff) + 1.0));
                        score += std::min(12.0, std::max(4.5, qbits - 6.0));
                        continue;
                    }
                }
            }
        }

        // 2. Linear divisibility hit t = q * A + r with tight, statistically significant residual!
        u64 q = (t + A / 2ULL) / A;
        u64 prod = q * A;
        u64 r = (t >= prod) ? (t - prod) : (prod - t);
        if (r > max_r) continue;
        double bits = std::log2(dA / (2.0 * static_cast<double>(r) + 1.0));
        // Null-corrected threshold: smaller atoms with tiny r <= 1024 get slightly relaxed gate (3.0b);
        // larger atoms require >= 4.0b (or r <= 2048 & bits >= 3.2b) so random 20b numbers score 0!
        double min_bits = (A <= 20000ULL && r <= 1024ULL) ? 3.0
                        : (r <= 2048ULL ? 3.5 : 4.6);
        bool accept = (r == 0 && q >= 2) || (bits >= min_bits);
        if (accept) {
            ++hits;
            double cap_bits = std::min(bits, 13.0);
            double w = std::max(0.5, cap_bits - (min_bits - 0.6));
            if (r == 0) w += 2.0;
            else if (r <= 64ULL) w += 1.0;
            else if (r <= 512ULL) w += 0.4;
            score += w;
        }
    }

    // Hubs are a small capped tiebreaker only, so redundant hubs derived from one atom
    // cannot drown out real target-covering atoms!
    double hub_bonus = 0.0;
    int hub_hits = 0;
    if (hubs_opt && hits >= 2) {
        for (u64 h : *hubs_opt) {
            if (h < A * 4ULL) continue;
            u64 q = (h + A / 2ULL) / A;
            u64 prod = q * A;
            u64 r = (h >= prod) ? (h - prod) : (prod - h);
            if (r > max_r) continue;
            double bits = std::log2(dA / (2.0 * static_cast<double>(r) + 1.0));
            if (r == 0 || bits >= 4.5) {
                ++hub_hits;
                hub_bonus += (r == 0 ? 1.5 : 0.8);
            }
        }
        hub_bonus = std::min(hub_bonus, 4.5);
    }

    if (hits < 3 && quad_hits == 0) return res;
    if (hits < 2) return res;
    double size_pen = (A < 256ULL) ? (3.5 + 0.15 * std::log2(dA)) : (0.18 * std::log2(dA));
    res.score = score + hub_bonus - size_pen;
    res.hits = hits;
    res.quad_hits = quad_hits;
    return res;
}

inline void collect_cf_atoms_v5(u64 a,
                                u64 b,
                                std::unordered_set<u64>& cands,
                                u64 max_pq = 2000000ULL) {
    if (a < 4096ULL || b < 4096ULL) return;
    if (a > b) std::swap(a, b);
    u64 p0 = 0, p1 = 1;
    u64 q0 = 1, q1 = 0;
    u64 x = b, y = a;
    static constexpr u64 kDivs[] = {2, 3, 4, 5, 6, 8, 9, 10, 12, 16};
    auto add_cand = [&](u64 v) {
        if (v >= 64ULL && v <= 4000000ULL) cands.insert(v);
    };
    while (y > 0) {
        u64 k = x / y;
        u128 p2_128 = static_cast<u128>(k) * p1 + p0;
        u128 q2_128 = static_cast<u128>(k) * q1 + q0;
        if (p2_128 > max_pq || q2_128 > max_pq) break;
        u64 p = static_cast<u64>(p2_128);
        u64 q = static_cast<u64>(q2_128);
        if (q >= 2ULL && p >= 2ULL) {
            u64 A = (a + q / 2ULL) / q;
            if (A >= 64ULL) {
                u128 aq = static_cast<u128>(A) * q;
                u128 ap = static_cast<u128>(A) * p;
                u64 r1 = (static_cast<u128>(a) >= aq)
                             ? static_cast<u64>(static_cast<u128>(a) - aq)
                             : static_cast<u64>(aq - static_cast<u128>(a));
                u64 r2 = (static_cast<u128>(b) >= ap)
                             ? static_cast<u64>(static_cast<u128>(b) - ap)
                             : static_cast<u64>(ap - static_cast<u128>(b));
                u64 cap_r = std::min<u64>(50000ULL, std::max<u64>(2048ULL, A / 5ULL));
                if (r1 <= cap_r && r2 <= cap_r && r1 * 5ULL < A && r2 * 5ULL < A) {
                    add_cand(A);
                    if (q >= 64ULL) add_cand(q);
                    if (p >= 64ULL) add_cand(p);
                    for (u64 d : kDivs) {
                        if (A % d == 0) add_cand(A / d);
                        if (q >= 64ULL && q % d == 0) add_cand(q / d);
                        if (p >= 64ULL && p % d == 0) add_cand(p / d);
                    }
                }
            }
        }
        p0 = p1; p1 = p;
        q0 = q1; q1 = q;
        u64 rem = x - k * y;
        x = y;
        y = rem;
    }
}

// Multi-scale atom discovery combining near-squares/cubes, CF convergents, shifted Pollard-Rho
// cofactor sharing, hub factorization, and 3-pass cofactor/quotient propagation!
inline std::vector<AtomCandV5> discover_atoms_v5(const std::vector<u64>& targets,
                                                 const std::vector<MdlHub>& extra_hubs,
                                                 const std::vector<u64>& v4_hubs = {},
                                                 int max_atoms = 14) {
    std::vector<u64> T = targets;
    std::sort(T.begin(), T.end());
    T.erase(std::unique(T.begin(), T.end()), T.end());
    const size_t n = T.size();
    if (n < 3) return {};

    std::unordered_set<u64> cands;
    cands.reserve(8192);
    auto add_cand = [&](u64 v) {
        if (v >= 64ULL && v <= 4000000ULL) cands.insert(v);
    };

    // 1. Near-squares isqrt(v / q) & near-cubes icbrt(v / q) for smooth q
    static constexpr u64 kSqQ[] = {
        1, 2, 3, 4, 5, 6, 8, 9, 10, 12, 15, 16, 18, 20, 24, 25,
        27, 32, 36, 40, 48, 50, 64, 72, 81, 100, 121, 125, 144
    };
    static constexpr u64 kCbQ[] = {1, 2, 3, 4, 5, 6, 8, 9, 10, 12, 16};
    static constexpr u64 kSmallDivs[] = {2, 3, 4, 5, 6, 8};

    auto add_root_cands = [&](u64 v) {
        if (v < 4096ULL) return;
        for (u64 q : kSqQ) {
            if (v < q * 4096ULL) break;
            u64 base = v / q;
            u64 s = isqrt_u64(base);
            for (u64 sc = (s > 1 ? s - 1 : s); sc <= s + 1ULL; ++sc) {
                if (sc < 64ULL || sc > 100000000ULL) continue;
                u128 prod = static_cast<u128>(q) * sc * sc;
                u128 diff = (static_cast<u128>(v) >= prod) ? (static_cast<u128>(v) - prod)
                                                           : (prod - static_cast<u128>(v));
                if (diff <= std::max<u64>(4096ULL, sc / 2ULL) && diff * 4ULL < sc * 3ULL) {
                    add_cand(sc);
                    for (u64 d : kSmallDivs) {
                        if (sc % d == 0) add_cand(sc / d);
                    }
                }
            }
        }
        for (u64 q : kCbQ) {
            if (v < q * 262144ULL) break;
            u64 base = v / q;
            u64 c = icbrt_u64(base);
            for (u64 cc = c; cc <= c + 1ULL; ++cc) {
                if (cc < 64ULL || cc > 2000000ULL) continue;
                u128 prod = static_cast<u128>(q) * cc * cc * cc;
                u128 diff = (static_cast<u128>(v) >= prod) ? (static_cast<u128>(v) - prod)
                                                           : (prod - static_cast<u128>(v));
                if (diff <= std::max<u64>(4096ULL, cc * 4ULL)) {
                    add_cand(cc);
                    for (u64 d : kSmallDivs) {
                        if (cc % d == 0) add_cand(cc / d);
                    }
                }
            }
        }
    };
    for (u64 t : T) add_root_cands(t);

    // 2. All-pairs CF convergents + exact GCDs on targets
    const size_t step_n = std::min<size_t>(n, 42);
    for (size_t i = 0; i < step_n; ++i) {
        for (size_t j = i + 1; j < step_n; ++j) {
            collect_cf_atoms_v5(T[i], T[j], cands, 2000000ULL);
            u64 g = std::gcd(T[i], T[j]);
            if (g >= 64ULL) {
                add_cand(g);
                for (u64 d : kSmallDivs) {
                    if (g % d == 0) add_cand(g / d);
                }
            }
        }
    }

    // 3. Shifted Pollard-Rho Cofactor Sharing across targets (fast bounded scan!)
    {
        std::unordered_map<u64, int> cof_freq;
        cof_freq.reserve(4096);
        const size_t scan_n = std::min<size_t>(n, 36);
        std::vector<std::pair<u64, int>> pf;
        for (size_t i = 0; i < scan_n; ++i) {
            u64 t = T[i];
            std::unordered_set<u64> t_seen;
            auto record_facs = [&](u64 val, u64 p_lim, u64 rho_lim) {
                u64 cof = trial_factor_bounded(val, p_lim, pf);
                for (const auto& [p, e] : pf) {
                    (void)e;
                    if (p >= 64ULL) t_seen.insert(p);
                }
                if (cof >= 64ULL && cof <= 100000000ULL) {
                    t_seen.insert(cof);
                }
                if (cof > p_lim && cof <= rho_lim && !is_prime(cof)) {
                    std::vector<u64> rf;
                    factor_rec(cof, rf, 2500);
                    for (u64 f : rf) {
                        if (f >= 64ULL && f <= 100000000ULL) t_seen.insert(f);
                    }
                    // Also pairwise products of medium prime factors (e.g. 89 * 293 = 26077!)
                    if (rf.size() >= 2 && rf.size() <= 6) {
                        for (size_t a = 0; a < rf.size(); ++a) {
                            for (size_t b = a + 1; b < rf.size(); ++b) {
                                u128 p2 = static_cast<u128>(rf[a]) * rf[b];
                                if (p2 >= 64ULL && p2 <= 100000000ULL) {
                                    t_seen.insert(static_cast<u64>(p2));
                                }
                            }
                        }
                    }
                }
                // Also medium prime-pair products from pf (e.g. 89 * 293 = 26077, 7 * 107 * 8 = 5992)
                if (pf.size() >= 2 && pf.size() <= 10) {
                    for (size_t a = 0; a < pf.size(); ++a) {
                        if (pf[a].first < 7) continue;
                        for (size_t b = a + 1; b < pf.size(); ++b) {
                            u128 p2 = static_cast<u128>(pf[a].first) * pf[b].first;
                            if (p2 >= 64ULL && p2 <= 100000000ULL) {
                                t_seen.insert(static_cast<u64>(p2));
                            }
                        }
                    }
                }
            };
            // Exact t with wider trial & Pollard-Rho
            record_facs(t, 8192ULL, 1000000000000ULL);
            // Small shifts s in [-12 .. +12]
            for (int s = -12; s <= 12; ++s) {
                if (s == 0) continue;
                if (s < 0 && t <= static_cast<u64>(-s) + 64ULL) continue;
                u64 u = (s > 0) ? (t + static_cast<u64>(s)) : (t - static_cast<u64>(-s));
                record_facs(u, 1024ULL, 1000000000ULL);
            }
            for (u64 f : t_seen) cof_freq[f]++;
        }
        for (const auto& [f, cnt] : cof_freq) {
            if (cnt >= 2) {
                add_cand(f);
                if (f <= 25000000ULL) {
                    add_cand(f * 2ULL);
                    add_cand(f * 4ULL);
                }
            }
        }
    }

    // 4. Hub-factorization & hub-pair CF
    std::vector<u64> all_hubs;
    {
        std::unordered_set<u64> seen_h;
        for (u64 h : v4_hubs) {
            if (h >= 10000ULL && seen_h.insert(h).second) all_hubs.push_back(h);
        }
        for (size_t hi = 0; hi < std::min<size_t>(extra_hubs.size(), 18); ++hi) {
            u64 h = extra_hubs[hi].d;
            if (h >= 10000ULL && seen_h.insert(h).second) all_hubs.push_back(h);
        }
        if (all_hubs.size() > 24) all_hubs.resize(24);

        std::vector<std::pair<u64, int>> pf;
        for (u64 h : all_hubs) {
            add_root_cands(h);
            add_cand(h);
            for (int s = -4; s <= 4; ++s) {
                if (s < 0 && h <= static_cast<u64>(-s) + 64ULL) continue;
                u64 u = (s >= 0) ? (h + static_cast<u64>(s)) : (h - static_cast<u64>(-s));
                u64 cof = trial_factor_bounded(u, 4096ULL, pf);
                for (const auto& [p, e] : pf) {
                    (void)e;
                    if (p >= 64ULL) add_cand(p);
                }
                if (cof >= 64ULL && cof <= 100000000ULL) add_cand(cof);
                if (cof > 4096ULL && cof <= 100000000000ULL && !is_prime(cof)) {
                    std::vector<u64> rf;
                    factor_rec(cof, rf, 2500);
                    for (u64 f : rf) add_cand(f);
                }
            }
        }
        for (size_t i = 0; i < all_hubs.size(); ++i) {
            for (size_t j = i + 1; j < all_hubs.size(); ++j) {
                collect_cf_atoms_v5(all_hubs[i], all_hubs[j], cands, 2000000ULL);
                u64 g = std::gcd(all_hubs[i], all_hubs[j]);
                if (g >= 64ULL) add_cand(g);
            }
        }
    }

    // 5. 3-Pass Scoring + Primitive Reduction + Quotient & Factor Propagation!
    std::vector<AtomCandV5> chosen;
    static constexpr u64 kPrimDivs[] = {2, 3, 4, 5, 6, 8, 9, 10, 12, 16};
    static constexpr u64 kPropDivs[] = {2, 3, 4, 5, 6, 8, 9, 10, 12, 16, 18, 20, 24, 32};

    for (int pass = 0; pass < 3; ++pass) {
        std::vector<AtomCandV5> scored;
        scored.reserve(cands.size());
        const std::vector<u64>* hptr = all_hubs.empty() ? nullptr : &all_hubs;
        for (u64 A : cands) {
            auto sr = score_atom_v5(A, T, hptr);
            if (sr.score > 3.0) {
                scored.push_back({A, sr.score, sr.hits, sr.quad_hits});
            }
        }
        // Pair-product boost on top 48 candidates: if A_i * A_j hits targets cleanly, boost both!
        std::sort(scored.begin(), scored.end(), [](const AtomCandV5& x, const AtomCandV5& y) {
            if (x.score != y.score) return x.score > y.score;
            return x.val < y.val;
        });
        const size_t top_pair_n = std::min<size_t>(scored.size(), 44);
        if (top_pair_n >= 2) {
            std::vector<double> pboost(top_pair_n, 0.0);
            for (size_t i = 0; i < top_pair_n; ++i) {
                for (size_t j = i; j < top_pair_n; ++j) {
                    u128 P128 = static_cast<u128>(scored[i].val) * scored[j].val;
                    if (P128 < 4096ULL || P128 > static_cast<u128>(T.back()) * 2ULL) continue;
                    u64 P = static_cast<u64>(P128);
                    int phits = 0;
                    for (u64 t : T) {
                        if (t * 2ULL < P) continue;
                        u64 q = (t + P / 2ULL) / P;
                        if (q == 0 || q > 256ULL) continue;
                        u128 qp = static_cast<u128>(q) * P;
                        u128 diff = (static_cast<u128>(t) >= qp) ? (static_cast<u128>(t) - qp)
                                                                 : (qp - static_cast<u128>(t));
                        if (diff <= 2048ULL && diff * 64ULL < P) {
                            ++phits;
                        }
                    }
                    if (phits > 0) {
                        double b = 3.0 * static_cast<double>(phits);
                        pboost[i] += b;
                        if (j != i) pboost[j] += b;
                    }
                }
            }
            for (size_t i = 0; i < top_pair_n; ++i) {
                scored[i].score += pboost[i];
            }
            std::sort(scored.begin(), scored.end(), [](const AtomCandV5& x, const AtomCandV5& y) {
                if (x.score != y.score) return x.score > y.score;
                return x.val < y.val;
            });
        }

        // Reduce top candidates to primitive atoms and deduplicate rational multiples (gcd check)
        std::vector<AtomCandV5> pool_cands;
        pool_cands.reserve(std::min<size_t>(scored.size(), 96));
        for (const auto& item : scored) {
            u64 best_a = item.val;
            double best_s = item.score;
            int best_h = item.hits;
            int best_q = item.quad_hits;
            for (u64 d : kPrimDivs) {
                if (item.val % d != 0) continue;
                u64 ad = item.val / d;
                if (ad < 64ULL) continue;
                auto sr = score_atom_v5(ad, T, hptr);
                // Only reduce if ad doesn't lose quad_hits and matches/beats target hits cleanly
                if (sr.quad_hits >= best_q &&
                    (sr.hits > best_h || (sr.hits == best_h && sr.score >= 0.90 * best_s))) {
                    best_a = ad;
                    best_s = std::max(sr.score, best_s * 0.94);
                    best_h = sr.hits;
                    best_q = sr.quad_hits;
                }
            }
            bool dup = false;
            for (const auto& ex : pool_cands) {
                u64 g = std::gcd(best_a, ex.val);
                if (g >= 64ULL && (best_a / g <= 6ULL) && (ex.val / g <= 6ULL)) {
                    dup = true;
                    break;
                }
                if ((best_a % ex.val == 0 && best_a / ex.val <= 32ULL) ||
                    (ex.val % best_a == 0 && ex.val / best_a <= 32ULL)) {
                    dup = true;
                    break;
                }
            }
            if (dup) continue;
            pool_cands.push_back({best_a, best_s, best_h, best_q});
            if (pool_cands.size() >= 64) break;
        }

        // Greedy degree-2 diversity selection: each target needs up to 2 atoms (for a_i * a_j);
        // down-weight targets already covered >= 2 times (or >= 1 quadratic square hit).
        const size_t nT = T.size();
        const size_t nP = pool_cands.size();
        std::vector<std::vector<uint8_t>> hit_w(nP, std::vector<uint8_t>(nT, 0));
        for (size_t ci = 0; ci < nP; ++ci) {
            u64 A = pool_cands[ci].val;
            const u64 max_r = (A < 4096ULL)
                                  ? std::min<u64>(512ULL, A / 4ULL)
                                  : std::min<u64>(24000ULL, std::max<u64>(2048ULL, A / 16ULL));
            const u128 A2 = static_cast<u128>(A) * A;
            for (size_t ti = 0; ti < nT; ++ti) {
                u64 t = T[ti];
                if (t < A * 4ULL) continue;
                if (A2 >= 65536ULL && static_cast<u128>(t) * 2 >= A2 && static_cast<u128>(t) <= A2 * 256ULL) {
                    u64 qsq = static_cast<u64>((static_cast<u128>(t) + A2 / 2) / A2);
                    if (qsq >= 1 && qsq <= 144) {
                        u128 p2 = A2 * qsq;
                        u128 diff = (static_cast<u128>(t) >= p2) ? (static_cast<u128>(t) - p2)
                                                                 : (p2 - static_cast<u128>(t));
                        if (diff <= 4096ULL && diff * 32ULL < A2) {
                            hit_w[ci][ti] = 2; // square hit covers both degree-2 slots!
                            continue;
                        }
                    }
                }
                u64 q = (t + A / 2ULL) / A;
                u64 prod = q * A;
                u64 r = (t >= prod) ? (t - prod) : (prod - t);
                if (r <= max_r) {
                    double bits = std::log2(static_cast<double>(A) / (2.0 * static_cast<double>(r) + 1.0));
                    double min_bits = (A <= 20000ULL && r <= 1024ULL) ? 3.0
                                    : (r <= 2048ULL ? 3.5 : 4.6);
                    if ((r == 0 && q >= 2) || bits >= min_bits) {
                        hit_w[ci][ti] = 1;
                    }
                }
            }
        }

        chosen.clear();
        std::vector<int> cov(nT, 0);
        std::vector<uint8_t> used_p(nP, 0);
        for (int pick = 0; pick < max_atoms && pick < static_cast<int>(nP); ++pick) {
            int best_ci = -1;
            double best_gain = -1e18;
            for (size_t ci = 0; ci < nP; ++ci) {
                if (used_p[ci]) continue;
                double base = pool_cands[ci].score;
                int fresh_hits = 0;
                int total_hits = 0;
                for (size_t ti = 0; ti < nT; ++ti) {
                    if (hit_w[ci][ti] > 0) {
                        ++total_hits;
                        if (cov[ti] < 2) ++fresh_hits;
                    }
                }
                double frac = (total_hits > 0)
                                  ? (0.25 + 0.75 * static_cast<double>(fresh_hits) / static_cast<double>(total_hits))
                                  : 0.25;
                // Synergy bonus if candidate forms a clean pair-product with an already chosen atom
                double syn = 0.0;
                for (const auto& ex : chosen) {
                    u128 P128 = static_cast<u128>(pool_cands[ci].val) * ex.val;
                    if (P128 < 4096ULL || P128 > static_cast<u128>(T.back()) * 2ULL) continue;
                    u64 P = static_cast<u64>(P128);
                    for (size_t ti = 0; ti < nT; ++ti) {
                        u64 t = T[ti];
                        if (t * 2ULL < P) continue;
                        u64 q = (t + P / 2ULL) / P;
                        if (q == 0 || q > 256ULL) continue;
                        u128 qp = static_cast<u128>(q) * P;
                        u128 diff = (static_cast<u128>(t) >= qp) ? (static_cast<u128>(t) - qp)
                                                                 : (qp - static_cast<u128>(t));
                        if (diff <= 2048ULL && diff * 64ULL < P) {
                            syn += (cov[ti] < 2) ? 5.0 : 1.5;
                        }
                    }
                }
                double gain = base * frac + syn;
                if (gain > best_gain) {
                    best_gain = gain;
                    best_ci = static_cast<int>(ci);
                }
            }
            if (best_ci < 0 || best_gain < 3.0) break;
            used_p[static_cast<size_t>(best_ci)] = 1;
            chosen.push_back(pool_cands[static_cast<size_t>(best_ci)]);
            for (size_t ti = 0; ti < nT; ++ti) {
                cov[ti] += hit_w[static_cast<size_t>(best_ci)][ti];
            }
        }

        if (pass < 2) {
            auto propagate_from = [&](u64 A, u64 v) {
                if (v < A * 32ULL) return;
                u64 q = (v + A / 2ULL) / A;
                u64 prod = q * A;
                u64 r = (v >= prod) ? (v - prod) : (prod - v);
                u64 cap_r = std::min<u64>(50000ULL, std::max<u64>(2048ULL, A / 4ULL));
                if (r <= cap_r && r * 5ULL < A) {
                    add_cand(q);
                    for (u64 d : kPropDivs) {
                        if (q % d == 0) add_cand(q / d);
                    }
                    // Also check if q itself splits into another atom * small smooth factor,
                    // OR if q is a near-square / near-multiple of A (degree-3: v ~ q2 * A^2)!
                    if (q > 4096ULL && q <= 100000000000ULL) {
                        u64 sr_q = isqrt_u64(q);
                        if (sr_q >= 64ULL && sr_q <= 4000000ULL) {
                            u128 sq2 = static_cast<u128>(sr_q) * sr_q;
                            u128 dsq = (q >= sq2) ? (q - sq2) : (sq2 - q);
                            if (dsq <= std::max<u64>(2048ULL, sr_q / 2ULL)) {
                                add_cand(sr_q);
                                for (u64 d : kSmallDivs) if (sr_q % d == 0) add_cand(sr_q / d);
                            }
                        }
                        if (q >= A * 4ULL) {
                            u64 q2 = (q + A / 2ULL) / A;
                            u64 r2 = (q >= q2 * A) ? (q - q2 * A) : (q2 * A - q);
                            if (r2 <= std::max<u64>(256ULL, A / 8ULL)) {
                                add_cand(q2);
                                for (u64 d : kPropDivs) if (q2 % d == 0) add_cand(q2 / d);
                            }
                        }
                    }
                    if (q > 100000ULL && q <= 100000000000ULL) {
                        std::vector<std::pair<u64, int>> pf;
                        u64 cof = trial_factor_bounded(q, 256ULL, pf);
                        add_cand(cof);
                        for (u64 d : kSmallDivs) {
                            if (cof % d == 0) add_cand(cof / d);
                        }
                    }
                }
            };
            for (const auto& ex : chosen) {
                for (u64 t : T) propagate_from(ex.val, t);
                for (u64 h : all_hubs) propagate_from(ex.val, h);
            }
        }
    }

    return chosen;
}

// Harvest binary/NAF prefixes (a >> s, (a >> s) +- 1) from active atoms
inline std::vector<u64> harvest_atom_prefixes_v5(const std::vector<u64>& active_atom_vals,
                                                 u64 limit) {
    std::unordered_map<u64, int> freq;
    for (u64 a : active_atom_vals) {
        std::unordered_set<u64> seen;
        u64 x = a;
        int steps = 0;
        while (x >= 32ULL && steps < 20) {
            x >>= 1;
            ++steps;
            if (x >= 16ULL && x <= limit) {
                seen.insert(x);
                if (x > 16ULL) seen.insert(x - 1ULL);
                if (x + 1ULL <= limit) seen.insert(x + 1ULL);
            }
        }
        for (u64 p : seen) freq[p]++;
    }
    std::vector<std::pair<int, u64>> ranked;
    for (const auto& [p, c] : freq) {
        if (c >= 2 || p >= 64ULL) ranked.emplace_back(c, p);
    }
    std::sort(ranked.begin(), ranked.end(), [](const auto& x, const auto& y) {
        if (x.first != y.first) return x.first > y.first;
        return x.second > y.second;
    });
    std::vector<u64> out;
    out.reserve(std::min<size_t>(ranked.size(), 32));
    for (const auto& [c, p] : ranked) {
        (void)c;
        out.push_back(p);
        if (out.size() >= 32) break;
    }
    return out;
}

struct AtomMonomialPlanV5 {
    int target_idx = -1;
    u64 target = 0;
    int ai = -1;
    int aj = -1;
    int ak = -1;             // >= 0 for degree-3 monomial a_i * a_j * a_k!
    u64 base_prod = 0;       // a_i, a_i*a_j, or a_i*a_j*a_k
    u64 q = 1;
    i64 r = 0;
    bool use_pre = false;
    i64 d_pre = 0;
    i64 d_post = 0;
    bool use_atom_shift = false;
    i64 d_atom = 0;
    double est_cost = 1e9;
};

inline bool solve_atom_dag_v5(ValuePool& pool,
                              const SmallCostTable& tbl,
                              const std::vector<u64>& targets,
                              const std::vector<MdlHub>& hubs_mdl,
                              const SharedAtomPlan& atoms_v3,
                              int max_atoms = 12,
                              int bank_cap = 20,
                              int max_regs = 48,
                              bool use_v4_hubs = false) {
    if (targets.size() < 3) return false;
    std::vector<u64> T;
    T.reserve(targets.size());
    for (u64 t : targets) {
        if (t >= 1 && t <= pool.limit && !pool.has(t)) T.push_back(t);
    }
    std::sort(T.begin(), T.end());
    T.erase(std::unique(T.begin(), T.end()), T.end());
    const size_t nT = T.size();
    if (nT < 3) return false;
    const u64 limit = pool.limit;

    BankContext init_ctx;
    init_ctx.build(pool.vals, limit, 5);
    DagOffsetBank bank;
    bank.build_from_pool(pool, limit);

    std::vector<u64> v4_hubs;
    if (use_v4_hubs) {
        v4_hubs = discover_multi_hubs_v4(T, limit, pool, bank, init_ctx, tbl, nullptr);
    }
    auto atoms = discover_atoms_v5(T, hubs_mdl, v4_hubs, max_atoms);
    if (atoms.empty() || (atoms.size() == 1 && atoms[0].score < 12.0) || atoms[0].score < 6.0) {
        return false;
    }

    std::vector<double> indep(nT, 18.0);
    for (size_t i = 0; i < nT; ++i) {
        indep[i] = v2_est_cost(T[i], pool, init_ctx, tbl);
    }

    const size_t nA = atoms.size();
    std::vector<bool> active_atom(nA, true);
    std::vector<double> atom_build_cost(nA, 6.0);
    for (size_t i = 0; i < nA; ++i) {
        atom_build_cost[i] = pool.has(atoms[i].val)
                                 ? 0.0
                                 : std::min(7.5, v2_est_cost(atoms[i].val, pool, init_ctx, tbl));
    }

    auto est_small_cost = [&](u64 v) -> double {
        if (v == 0) return 0.0;
        return std::min(est_offset_cost_v4(v, bank, tbl, 2), v2_est_cost(v, pool, init_ctx, tbl));
    };

    auto eval_target_on_monomial = [&](int ti, u64 t, int ai, int aj, int ak, u64 P) -> AtomMonomialPlanV5 {
        AtomMonomialPlanV5 best;
        best.target_idx = ti;
        best.target = t;
        best.ai = ai;
        best.aj = aj;
        best.ak = ak;
        best.base_prod = P;
        best.est_cost = 1e9;
        if (P < 64ULL || t * 2ULL < P) return best;

        u64 q = 0;
        i64 r = 0;
        signed_divmod_safe(t, P, limit, q, r);
        if (q == 0) return best;

        u64 ar = static_cast<u64>(r >= 0 ? r : -r);
        if (ar >= t / 3ULL) return best;

        // Unbounded smooth/factored multiplier cost!
        double qc = (q == 1) ? 0.0 : (1.0 + est_mult_cost_v5(q, pool, bank, init_ctx, tbl));
        if (qc >= indep[ti]) return best;

        // (1) Direct: T = q * P + r
        {
            double rc = (ar == 0) ? 0.0 : (1.0 + est_small_cost(ar));
            double c = qc + rc;
            best.q = q;
            best.r = r;
            best.use_pre = false;
            best.use_atom_shift = false;
            best.est_cost = c;
        }

        // (2) Pre-mul shift on P: T = q * (P + d_pre) + d_post
        if (q >= 2 && q <= 1048576ULL && ar >= 8) {
            i64 sq = static_cast<i64>(q);
            i64 d0 = (r >= 0) ? (r + sq / 2) / sq : -((-r + sq / 2) / sq);
            for (i64 dd = d0 - 1; dd <= d0 + 1; ++dd) {
                if (dd == 0) continue;
                bool p_ok = (dd > 0) ? (P <= limit - static_cast<u64>(dd))
                                     : (P > static_cast<u64>(-dd));
                if (!p_ok) continue;
                u64 P2 = (dd > 0) ? (P + static_cast<u64>(dd)) : (P - static_cast<u64>(-dd));
                if (static_cast<u128>(q) * P2 > limit) continue;
                i64 e = r - dd * sq;
                u64 ad = static_cast<u64>(dd > 0 ? dd : -dd);
                u64 ae = static_cast<u64>(e >= 0 ? e : -e);
                if (ad >= P / 4ULL) continue;
                double cf = (1.0 + est_small_cost(ad)) + qc +
                            (ae == 0 ? 0.0 : (1.0 + est_small_cost(ae)));
                if (cf + 0.15 < best.est_cost) {
                    best.q = q;
                    best.r = r;
                    best.use_pre = true;
                    best.use_atom_shift = false;
                    best.d_pre = dd;
                    best.d_post = e;
                    best.est_cost = cf;
                }
            }
        }

        // (3) Atom-factor shift when q == 1 and degree 2: T = (a_i + d_atom) * a_j + d_post
        if (q == 1 && aj >= 0 && ak < 0 && ar >= 16) {
            u64 a_i = atoms[ai].val;
            u64 a_j = atoms[aj].val;
            i64 sa = static_cast<i64>(a_j);
            i64 d0 = (r >= 0) ? (r + sa / 2) / sa : -((-r + sa / 2) / sa);
            if (d0 != 0 && std::abs(d0) < static_cast<i64>(a_i / 4ULL)) {
                bool ok = (d0 > 0) ? (a_i <= limit - static_cast<u64>(d0))
                                   : (a_i > static_cast<u64>(-d0));
                if (ok) {
                    u64 ai2 = (d0 > 0) ? (a_i + static_cast<u64>(d0)) : (a_i - static_cast<u64>(-d0));
                    if (static_cast<u128>(ai2) * a_j <= limit) {
                        i64 e = r - d0 * sa;
                        u64 ad = static_cast<u64>(d0 > 0 ? d0 : -d0);
                        u64 ae = static_cast<u64>(e >= 0 ? e : -e);
                        double cf = (1.0 + est_small_cost(ad)) + 1.0 +
                                    (ae == 0 ? 0.0 : (1.0 + est_small_cost(ae)));
                        if (cf + 0.15 < best.est_cost) {
                            best.q = 1;
                            best.r = r;
                            best.use_pre = false;
                            best.use_atom_shift = true;
                            best.d_atom = d0;
                            best.d_post = e;
                            best.est_cost = cf;
                        }
                    }
                }
            }
        }

        return best;
    };

    std::vector<AtomMonomialPlanV5> best_plan(nT);

    // Iteratively assign targets over degree-1, degree-2, AND degree-3 monomials and prune weak atoms!
    for (int iter = 0; iter < 8; ++iter) {
        struct Mono { int ai, aj, ak; u64 P; };
        std::vector<Mono> monos;
        std::vector<int> act_list;
        for (size_t i = 0; i < nA; ++i) {
            if (active_atom[i]) act_list.push_back(static_cast<int>(i));
        }
        for (size_t ii = 0; ii < act_list.size(); ++ii) {
            int i = act_list[ii];
            u64 ai = atoms[i].val;
            monos.push_back({i, -1, -1, ai});
            for (size_t jj = ii; jj < act_list.size(); ++jj) {
                int j = act_list[jj];
                u128 p2 = static_cast<u128>(ai) * atoms[j].val;
                if (p2 > limit) continue;
                monos.push_back({i, j, -1, static_cast<u64>(p2)});
                // Degree-3 monomials a_i * a_j * a_k (top 8 active atoms -> <= 120 triples!)
                if (ii < 8 && jj < 8) {
                    for (size_t kk = jj; kk < std::min<size_t>(act_list.size(), 8); ++kk) {
                        int k = act_list[kk];
                        u128 p3 = p2 * atoms[k].val;
                        if (p3 <= limit && p3 <= static_cast<u128>(T.back()) * 2ULL) {
                            monos.push_back({i, j, k, static_cast<u64>(p3)});
                        }
                    }
                }
            }
        }

        for (size_t ti = 0; ti < nT; ++ti) {
            AtomMonomialPlanV5 bp;
            bp.target_idx = static_cast<int>(ti);
            bp.target = T[ti];
            bp.est_cost = indep[ti];
            for (const auto& m : monos) {
                auto pl = eval_target_on_monomial(static_cast<int>(ti), T[ti], m.ai, m.aj, m.ak, m.P);
                double prod_amort = 0.0;
                if (m.ak >= 0) prod_amort = 1.0;
                else if (m.aj >= 0 && !pl.use_atom_shift) prod_amort = 0.45;
                double adj = pl.est_cost + prod_amort;
                // Must beat indep[ti] by >= 0.8 to adopt a monomial, and strictly beat current best monomial!
                if (adj + 0.8 < indep[ti] && adj + 1e-6 < bp.est_cost) {
                    bp = pl;
                    bp.est_cost = adj;
                }
            }
            best_plan[ti] = bp;
        }

        std::vector<double> atom_gain(nA, 0.0);
        std::vector<int> atom_uses(nA, 0);
        for (size_t ti = 0; ti < nT; ++ti) {
            const auto& bp = best_plan[ti];
            if (bp.ai < 0) continue;
            double sav = indep[ti] - bp.est_cost;
            if (sav <= 0.0) continue;
            int idxs[3] = {bp.ai, bp.aj, bp.ak};
            int uniq[3] = {-1, -1, -1};
            int nu = 0;
            for (int x : idxs) {
                if (x < 0) continue;
                bool dup = false;
                for (int u = 0; u < nu; ++u) if (uniq[u] == x) dup = true;
                if (!dup) uniq[nu++] = x;
            }
            double share = (nu == 1) ? 1.0 : ((nu == 2) ? 0.58 : 0.42);
            for (int u = 0; u < nu; ++u) {
                atom_gain[uniq[u]] += share * sav;
                atom_uses[uniq[u]] += 1;
            }
        }

        int worst = -1;
        double worst_net = 0.0;
        for (size_t i = 0; i < nA; ++i) {
            if (!active_atom[i]) continue;
            double net = atom_gain[i] - atom_build_cost[i];
            if (atom_uses[i] < 2 || net < -0.25) {
                if (worst < 0 || net < worst_net) {
                    worst = static_cast<int>(i);
                    worst_net = net;
                }
            }
        }
        if (worst < 0) break;
        active_atom[worst] = false;
    }

    int covered_cnt = 0;
    double total_sav = 0.0;
    for (size_t ti = 0; ti < nT; ++ti) {
        if (best_plan[ti].ai >= 0) {
            ++covered_cnt;
            total_sav += std::max(0.0, indep[ti] - best_plan[ti].est_cost);
        }
    }
    double total_atom_cost = 0.0;
    std::vector<int> used_atoms;
    for (size_t i = 0; i < nA; ++i) {
        if (active_atom[i]) {
            used_atoms.push_back(static_cast<int>(i));
            total_atom_cost += atom_build_cost[i];
        }
    }
    if (covered_cnt < 3 || used_atoms.empty() || total_sav <= total_atom_cost + 1.5) {
        return false;
    }

    std::sort(used_atoms.begin(), used_atoms.end(), [&](int a, int b) {
        return atoms[a].val < atoms[b].val;
    });

    // Collect shared small multipliers + binary/NAF prefixes of active atoms!
    std::vector<u64> active_vals;
    active_vals.reserve(used_atoms.size());
    for (int idx : used_atoms) active_vals.push_back(atoms[idx].val);
    auto harvested_prefixes = harvest_atom_prefixes_v5(active_vals, limit);

    std::vector<u64> pooled_mults;
    for (size_t ti = 0; ti < nT; ++ti) {
        if (best_plan[ti].ai >= 0 && best_plan[ti].q > 1 && best_plan[ti].q <= 65536ULL) {
            pooled_mults.push_back(best_plan[ti].q);
        }
    }
    for (u64 a : atoms_v3.atoms) {
        if (a >= 2 && a <= 65536ULL) pooled_mults.push_back(a);
    }

    BankContext ctx;
    ctx.build(pool.vals, limit, 5);
    if (!pooled_mults.empty()) {
        build_pooled_multiplier_chain_v4(pool, bank, ctx, tbl, pooled_mults, 28);
        bank.build_from_pool(pool, limit);
        ctx.build(pool.vals, limit, 5);
    }

    auto promote_all = [&](size_t prev_sz) {
        for (size_t k = prev_sz; k < pool.vals.size(); ++k) {
            bank.promote(pool.vals[k]);
        }
        if (pool.vals.size() > prev_sz + 3) {
            ctx.build(pool.vals, limit, 5);
        }
    };

    // Step 1: Emit active atoms jointly (reusing already-emitted atoms & binary/NAF prefixes!)
    std::vector<u64> emitted_atoms;
    for (int idx : used_atoms) {
        u64 a = atoms[idx].val;
        size_t prev_sz = pool.vals.size();
        if (!pool.has(a)) {
            bool built_rel = false;
            // Check relation to already-emitted atoms OR pool intermediates >= 32: a = m * b +- d
            u64 best_b = 0, best_m = 1;
            i64 best_d = 0;
            double best_c = std::min(4.0, v2_est_cost(a, pool, ctx, tbl) - 0.5);
            for (u64 b : pool.vals) {
                if (b < 32ULL || b >= a * 2ULL) continue;
                u64 m = 0;
                i64 d = 0;
                signed_divmod_safe(a, b, limit, m, d);
                if (m >= 1 && m <= 64ULL) {
                    u64 ad = static_cast<u64>(d >= 0 ? d : -d);
                    if (ad < a / 4ULL) {
                        double c = (m == 1 ? 0.0 : (1.0 + est_offset_cost_v4(m, bank, tbl, 2))) +
                                   (ad == 0 ? 0.0 : (1.0 + est_offset_cost_v4(ad, bank, tbl, 2)));
                        if (c < best_c) {
                            best_c = c; best_b = b; best_m = m; best_d = d;
                        }
                    }
                }
            }
            if (best_b > 0) {
                u64 cur = best_b;
                if (best_m > 1) {
                    emit_offset_smart_v4(pool, bank, ctx, tbl, best_m, 18);
                    if (pool.emit_mul(best_m, best_b)) cur = best_m * best_b;
                }
                if (best_d != 0 && pool.has(cur)) {
                    u64 ad = static_cast<u64>(best_d > 0 ? best_d : -best_d);
                    emit_offset_smart_v4(pool, bank, ctx, tbl, ad, 18);
                    if (best_d > 0) pool.emit_add(cur, ad);
                    else pool.emit_sub(cur, ad);
                }
                built_rel = pool.has(a);
            }
            if (!built_rel) {
                emit_mult_smart_v5(pool, bank, ctx, tbl, a, 24);
            }
            if (!pool.has(a)) {
                pool.ensure_value(a, tbl);
            }
        }
        if (pool.has(a)) emitted_atoms.push_back(a);
        promote_all(prev_sz);
    }

    // Harvest actual intermediates from pool (including binary/NAF prefixes already constructed!)
    (void)harvested_prefixes;

    // Step 2: Emit all needed Degree-2 and Degree-3 monomials (1 op each!)
    for (size_t ti = 0; ti < nT; ++ti) {
        const auto& bp = best_plan[ti];
        if (bp.ai < 0 || bp.aj < 0 || bp.use_atom_shift) continue;
        u64 a_i = atoms[bp.ai].val;
        u64 a_j = atoms[bp.aj].val;
        u64 p2 = a_i * a_j;
        if (pool.has(a_i) && pool.has(a_j) && !pool.has(p2)) {
            size_t prev_sz = pool.vals.size();
            pool.emit_mul(a_i, a_j);
            promote_all(prev_sz);
        }
        if (bp.ak >= 0) {
            u64 a_k = atoms[bp.ak].val;
            if (pool.has(p2) && pool.has(a_k) && !pool.has(bp.base_prod)) {
                size_t prev_sz = pool.vals.size();
                pool.emit_mul(p2, a_k);
                promote_all(prev_sz);
            }
        }
    }

    // Helper: try emitting target t from any already-emitted large value V via:
    //   (a) q * V + r, (b) q * (V + d_pre) + d_post, (c) p * ((V + d_pre)/q) + d_post (q <= 32)
    auto try_emit_from_pool_vals = [&](u64 t, double cost_cap) -> bool {
        if (pool.has(t)) return true;
        // Fast 0/1/2-op DagOffsetBank hit
        auto pl_fast = plan_offset_v4(t, bank, 2);
        if (pl_fast.cost <= 2) {
            if (emit_offset_plan_v4(pool, bank, pl_fast)) return true;
        }

        double best_c = cost_cap;
        int best_mode = 0; // 1=direct, 2=premul, 3=rational, 4=pair_prod
        u64 best_V = 0, best_V2 = 0, best_q = 1, best_p = 1;
        i64 best_dpre = 0, best_dpost = 0;

        for (u64 V : pool.vals) {
            if (V < 256ULL) continue;
            // (a) Direct & Pre-mul: t ~ q * V + r
            if (t * 2ULL >= V) {
                u64 q = 0;
                i64 r = 0;
                signed_divmod_safe(t, V, limit, q, r);
                if (q >= 1) {
                    u64 ar = static_cast<u64>(r >= 0 ? r : -r);
                    if (ar < t / 4ULL) {
                        double qc = (q == 1) ? 0.0 : (1.0 + est_mult_cost_v5(q, pool, bank, ctx, tbl));
                        if (qc < best_c) {
                            double rc = (ar == 0) ? 0.0 : (1.0 + est_small_cost(ar));
                            if (qc + rc < best_c) {
                                best_c = qc + rc;
                                best_mode = 1;
                                best_V = V;
                                best_q = q;
                                best_dpost = r;
                            }
                            // Pre-mul shift: t = q * (V + d_pre) + d_post
                            if (q >= 2 && q <= 1048576ULL && ar >= 4) {
                                i64 sq = static_cast<i64>(q);
                                i64 d0 = (r >= 0) ? (r + sq / 2) / sq : -((-r + sq / 2) / sq);
                                for (i64 dd = d0 - 1; dd <= d0 + 1; ++dd) {
                                    if (dd == 0) continue;
                                    bool ok = (dd > 0) ? (V <= limit - static_cast<u64>(dd))
                                                       : (V > static_cast<u64>(-dd));
                                    if (!ok) continue;
                                    u64 V2 = (dd > 0) ? (V + static_cast<u64>(dd)) : (V - static_cast<u64>(-dd));
                                    if (static_cast<u128>(q) * V2 > limit) continue;
                                    i64 e = r - dd * sq;
                                    u64 ad = static_cast<u64>(dd > 0 ? dd : -dd);
                                    u64 ae = static_cast<u64>(e >= 0 ? e : -e);
                                    if (ad >= V / 4ULL) continue;
                                    double cf = (1.0 + est_small_cost(ad)) + qc +
                                                (ae == 0 ? 0.0 : (1.0 + est_small_cost(ae)));
                                    if (cf < best_c) {
                                        best_c = cf;
                                        best_mode = 2;
                                        best_V = V;
                                        best_q = q;
                                        best_dpre = dd;
                                        best_dpost = e;
                                    }
                                }
                            }
                        }
                    }
                }
            }
            // (c) Exact rational ratio: t = p * ((V + d_pre) / q) + d_post for small q in [2..16]
            if (V >= 1024ULL && t * 16ULL >= V && t <= V * 4096ULL) {
                for (u64 q = 2; q <= 16; ++q) {
                    u64 rem = V % q;
                    i64 dpre = 0;
                    if (rem != 0) {
                        if (rem <= q - rem) dpre = -static_cast<i64>(rem);
                        else dpre = static_cast<i64>(q - rem);
                    }
                    if (dpre < 0 && V <= static_cast<u64>(-dpre)) continue;
                    if (dpre > 0 && V > limit - static_cast<u64>(dpre)) continue;
                    u64 Vadj = (dpre >= 0) ? (V + static_cast<u64>(dpre)) : (V - static_cast<u64>(-dpre));
                    u64 U = Vadj / q;
                    if (U < 64ULL) continue;
                    u64 p = 0;
                    i64 e = 0;
                    signed_divmod_safe(t, U, limit, p, e);
                    if (p < 1 || p > 4096ULL || std::gcd(p, q) > 1) continue;
                    u64 ae = static_cast<u64>(e >= 0 ? e : -e);
                    if (ae > 2048ULL || ae >= U / 4ULL) continue;
                    double c = (dpre == 0 ? 0.0 : (1.0 + est_small_cost(static_cast<u64>(dpre > 0 ? dpre : -dpre)))) +
                               (1.0 + est_small_cost(q)) +
                               (p == 1 ? 0.0 : (1.0 + est_small_cost(p))) +
                               (ae == 0 ? 0.0 : (1.0 + est_small_cost(ae)));
                    if (c < best_c) {
                        best_c = c;
                        best_mode = 3;
                        best_V = V;
                        best_p = p;
                        best_q = q;
                        best_dpre = dpre;
                        best_dpost = e;
                    }
                }
            }
        }

        // (d) Pair product of two large pool values: t = V_a * V_b + r
        if (t >= 1000000ULL) {
            std::vector<u64> big_v;
            big_v.reserve(64);
            for (u64 V : pool.vals) {
                if (V >= 256ULL && V <= t / 64ULL) big_v.push_back(V);
            }
            if (big_v.size() > 80) {
                std::sort(big_v.rbegin(), big_v.rend());
                big_v.resize(80);
            }
            for (size_t i = 0; i < big_v.size(); ++i) {
                u64 va = big_v[i];
                for (size_t j = i; j < big_v.size(); ++j) {
                    u64 vb = big_v[j];
                    u128 p128 = static_cast<u128>(va) * vb;
                    if (p128 > limit) continue;
                    u64 prod = static_cast<u64>(p128);
                    u64 diff = (t >= prod) ? (t - prod) : (prod - t);
                    if (diff <= 4096ULL && diff < prod / 16ULL) {
                        double c = 1.0 + (diff == 0 ? 0.0 : (1.0 + est_small_cost(diff)));
                        if (c < best_c) {
                            best_c = c;
                            best_mode = 4;
                            best_V = va;
                            best_V2 = vb;
                            best_dpost = (t >= prod) ? static_cast<i64>(diff) : -static_cast<i64>(diff);
                        }
                    }
                }
            }
        }

        if (best_mode == 0) return false;
        if (best_mode == 1) {
            u64 cur = best_V;
            if (best_q > 1) {
                emit_mult_smart_v5(pool, bank, ctx, tbl, best_q, 18);
                if (!pool.emit_mul(best_q, best_V)) return false;
                cur = best_q * best_V;
            }
            if (best_dpost != 0) {
                u64 ar = static_cast<u64>(best_dpost > 0 ? best_dpost : -best_dpost);
                emit_offset_smart_v4(pool, bank, ctx, tbl, ar, 18);
                if (best_dpost > 0) pool.emit_add(cur, ar);
                else pool.emit_sub(cur, ar);
            }
        } else if (best_mode == 2) {
            u64 ad = static_cast<u64>(best_dpre > 0 ? best_dpre : -best_dpre);
            u64 V2 = (best_dpre > 0) ? (best_V + ad) : (best_V - ad);
            if (!pool.has(V2)) {
                emit_offset_smart_v4(pool, bank, ctx, tbl, ad, 18);
                if (best_dpre > 0) pool.emit_add(best_V, ad);
                else pool.emit_sub(best_V, ad);
            }
            u64 cur = V2;
            if (best_q > 1) {
                emit_mult_smart_v5(pool, bank, ctx, tbl, best_q, 18);
                if (!pool.emit_mul(best_q, V2)) return false;
                cur = best_q * V2;
            }
            if (best_dpost != 0) {
                u64 ae = static_cast<u64>(best_dpost > 0 ? best_dpost : -best_dpost);
                emit_offset_smart_v4(pool, bank, ctx, tbl, ae, 18);
                if (best_dpost > 0) pool.emit_add(cur, ae);
                else pool.emit_sub(cur, ae);
            }
        } else if (best_mode == 3) {
            u64 cur = best_V;
            if (best_dpre != 0) {
                u64 ad = static_cast<u64>(best_dpre > 0 ? best_dpre : -best_dpre);
                emit_offset_smart_v4(pool, bank, ctx, tbl, ad, 18);
                if (best_dpre > 0) { if (pool.emit_add(cur, ad)) cur += ad; }
                else { if (pool.emit_sub(cur, ad)) cur -= ad; }
            }
            emit_offset_smart_v4(pool, bank, ctx, tbl, best_q, 18);
            if (!pool.emit_div(cur, best_q)) return false;
            cur /= best_q;
            if (best_p > 1) {
                emit_offset_smart_v4(pool, bank, ctx, tbl, best_p, 18);
                if (!pool.emit_mul(cur, best_p)) return false;
                cur *= best_p;
            }
            if (best_dpost != 0) {
                u64 ae = static_cast<u64>(best_dpost > 0 ? best_dpost : -best_dpost);
                emit_offset_smart_v4(pool, bank, ctx, tbl, ae, 18);
                if (best_dpost > 0) pool.emit_add(cur, ae);
                else pool.emit_sub(cur, ae);
            }
        } else if (best_mode == 4) {
            if (!pool.emit_mul(best_V, best_V2)) return false;
            u64 cur = best_V * best_V2;
            if (best_dpost != 0) {
                u64 ae = static_cast<u64>(best_dpost > 0 ? best_dpost : -best_dpost);
                emit_offset_smart_v4(pool, bank, ctx, tbl, ae, 18);
                if (best_dpost > 0) pool.emit_add(cur, ae);
                else pool.emit_sub(cur, ae);
            }
        }
        return pool.has(t);
    };

    // Step 3: Emit covered targets in ascending order (live pool shortcut OR monomial plan!)
    std::vector<u64> uncovered;
    for (size_t ti = 0; ti < nT; ++ti) {
        u64 t = T[ti];
        const auto& bp = best_plan[ti];
        if (pool.has(t)) continue;
        if (bp.ai < 0) {
            uncovered.push_back(t);
            continue;
        }
        size_t prev_sz = pool.vals.size();

        // Check if live pool already beats or matches bp (catches sibling T_j = 242*(T_i - 6)!)
        try_emit_from_pool_vals(t, bp.est_cost + 0.35);

        if (!pool.has(t)) {
            if (bp.use_atom_shift && bp.aj >= 0) {
                u64 a_i = atoms[bp.ai].val;
                u64 a_j = atoms[bp.aj].val;
                u64 ad = static_cast<u64>(bp.d_atom > 0 ? bp.d_atom : -bp.d_atom);
                emit_offset_smart_v4(pool, bank, ctx, tbl, ad, 18);
                u64 ai2 = (bp.d_atom > 0) ? (a_i + ad) : (a_i - ad);
                if (bp.d_atom > 0) pool.emit_add(a_i, ad);
                else pool.emit_sub(a_i, ad);
                if (pool.emit_mul(ai2, a_j)) {
                    u64 prod = ai2 * a_j;
                    if (bp.d_post != 0) {
                        u64 ae = static_cast<u64>(bp.d_post > 0 ? bp.d_post : -bp.d_post);
                        emit_offset_smart_v4(pool, bank, ctx, tbl, ae, 18);
                        if (bp.d_post > 0) pool.emit_add(prod, ae);
                        else pool.emit_sub(prod, ae);
                    }
                }
            } else {
                u64 P = bp.base_prod;
                if (pool.has(P)) {
                    if (bp.use_pre) {
                        u64 ad = static_cast<u64>(bp.d_pre > 0 ? bp.d_pre : -bp.d_pre);
                        u64 P2 = (bp.d_pre > 0) ? (P + ad) : (P - ad);
                        if (!pool.has(P2)) {
                            emit_offset_smart_v4(pool, bank, ctx, tbl, ad, 18);
                            if (bp.d_pre > 0) pool.emit_add(P, ad);
                            else pool.emit_sub(P, ad);
                        }
                        u64 cur = P2;
                        if (bp.q > 1) {
                            emit_mult_smart_v5(pool, bank, ctx, tbl, bp.q, 18);
                            if (pool.emit_mul(bp.q, P2)) cur = bp.q * P2;
                        }
                        if (bp.d_post != 0 && pool.has(cur)) {
                            u64 ae = static_cast<u64>(bp.d_post > 0 ? bp.d_post : -bp.d_post);
                            emit_offset_smart_v4(pool, bank, ctx, tbl, ae, 18);
                            if (bp.d_post > 0) pool.emit_add(cur, ae);
                            else pool.emit_sub(cur, ae);
                        }
                    } else {
                        u64 cur = P;
                        if (bp.q > 1) {
                            emit_mult_smart_v5(pool, bank, ctx, tbl, bp.q, 18);
                            if (pool.emit_mul(bp.q, P)) cur = bp.q * P;
                        }
                        if (bp.r != 0 && pool.has(cur)) {
                            u64 ar = static_cast<u64>(bp.r > 0 ? bp.r : -bp.r);
                            emit_offset_smart_v4(pool, bank, ctx, tbl, ar, 18);
                            if (bp.r > 0) pool.emit_add(cur, ar);
                            else pool.emit_sub(cur, ar);
                        }
                    }
                }
            }
        }
        if (!pool.has(t)) uncovered.push_back(t);
        promote_all(prev_sz);
    }

    // Step 4: Recursive Layer-3+ pool pass on uncovered targets (ascending!)
    std::vector<u64> still_uncov;
    for (u64 t : uncovered) {
        if (pool.has(t)) continue;
        size_t prev_sz = pool.vals.size();
        double cap = v2_est_cost(t, pool, ctx, tbl) - 1.25;
        if (try_emit_from_pool_vals(t, cap)) {
            promote_all(prev_sz);
        }
        if (!pool.has(t)) still_uncov.push_back(t);
    }

    // Step 5: Delegate any remaining targets to multi_hub_v4 (reusing everything in pool!)
    if (!still_uncov.empty()) {
        auto rem_hubs = discover_mdl_hubs(still_uncov, limit, 8.0, 20);
        auto rem_atoms = recover_shared_atoms(still_uncov, rem_hubs, limit);
        solve_multi_hub_v4(pool, tbl, still_uncov, rem_hubs, rem_atoms, false, 8, bank_cap, max_regs);
    }

    for (u64 t : targets) {
        if (!pool.has(t)) return false;
    }
    return true;
}

}  // namespace struct_solver
