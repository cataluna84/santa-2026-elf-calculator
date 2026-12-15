#pragma once

// Clean-room C++20 Module B: Exact-Verified LLL Lattice Basis Reduction,
// Exact Division-Assisted Target Relations (d*T_k = a*T_i +/- b*T_j, 3-target linear),
// Low-Rank Hidden-Generator Basis Recovery (H_1..H_r), and Minimum-Cost Target
// Dependency DAG (Chu-Liu/Edmonds Arborescence + Beam Hyper-DAG Ordering).

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "common.hpp"

namespace struct_v6 {

// ============================================================================
// 1. Clean-Room Exact-Integer LLL Lattice Basis Reduction
// ============================================================================

inline void compute_gram_schmidt(const std::vector<std::vector<i128>>& B,
                                 std::vector<std::vector<long double>>& mu,
                                 std::vector<long double>& norm2) {
    const size_t m = B.size();
    const size_t n = m > 0 ? B[0].size() : 0;
    std::vector<std::vector<long double>> Bstar(m, std::vector<long double>(n, 0.0L));
    mu.assign(m, std::vector<long double>(m, 0.0L));
    norm2.assign(m, 0.0L);

    for (size_t i = 0; i < m; ++i) {
        for (size_t c = 0; c < n; ++c) {
            Bstar[i][c] = static_cast<long double>(B[i][c]);
        }
        for (size_t j = 0; j < i; ++j) {
            if (norm2[j] <= 1e-30L) {
                mu[i][j] = 0.0L;
                continue;
            }
            long double dot = 0.0L;
            for (size_t c = 0; c < n; ++c) {
                dot += static_cast<long double>(B[i][c]) * Bstar[j][c];
            }
            mu[i][j] = dot / norm2[j];
            for (size_t c = 0; c < n; ++c) {
                Bstar[i][c] -= mu[i][j] * Bstar[j][c];
            }
        }
        long double s = 0.0L;
        for (size_t c = 0; c < n; ++c) s += Bstar[i][c] * Bstar[i][c];
        norm2[i] = s;
    }
}

// Safely perform B[k] -= q * B[j] in i128, returning false if overflow would occur.
inline bool lll_sub_row_safe(std::vector<i128>& row_k, const std::vector<i128>& row_j, i128 q) noexcept {
    if (q == 0) return true;
    static constexpr i128 kMaxSafe = (static_cast<i128>(1) << 118);
    const size_t n = row_k.size();
    for (size_t c = 0; c < n; ++c) {
        i128 aj = row_j[c] < 0 ? -row_j[c] : row_j[c];
        i128 aq = q < 0 ? -q : q;
        if (aj > 0 && aq > kMaxSafe / aj) return false;
        i128 prod = q * row_j[c];
        i128 nxt = row_k[c] - prod;
        if (nxt > kMaxSafe || nxt < -kMaxSafe) return false;
    }
    for (size_t c = 0; c < n; ++c) {
        row_k[c] -= q * row_j[c];
    }
    return true;
}

inline void lll_reduce(std::vector<std::vector<i128>>& B,
                       long double delta = 0.99L,
                       int max_swaps = 400) {
    const size_t m = B.size();
    if (m <= 1) return;

    std::vector<std::vector<long double>> mu;
    std::vector<long double> norm2;
    compute_gram_schmidt(B, mu, norm2);

    size_t k = 1;
    int swaps = 0;
    while (k < m && swaps < max_swaps) {
        // Size reduction of row k against j = k-1 .. 0
        bool modified = false;
        for (size_t jj = k; jj > 0; --jj) {
            size_t j = jj - 1;
            long double m_kj = mu[k][j];
            if (std::fabs(m_kj) > 0.5000001L && std::fabs(m_kj) < 1e18L) {
                i128 q = static_cast<i128>(std::llround(m_kj));
                if (q != 0 && lll_sub_row_safe(B[k], B[j], q)) {
                    modified = true;
                    for (size_t l = 0; l < j; ++l) {
                        mu[k][l] -= static_cast<long double>(q) * mu[j][l];
                    }
                    mu[k][j] -= static_cast<long double>(q);
                }
            }
        }
        if (modified) {
            compute_gram_schmidt(B, mu, norm2);
        }
        // Lovasz condition
        long double lhs = norm2[k];
        long double rhs = (delta - mu[k][k - 1] * mu[k][k - 1]) * norm2[k - 1];
        if (lhs < rhs) {
            std::swap(B[k], B[k - 1]);
            compute_gram_schmidt(B, mu, norm2);
            ++swaps;
            if (k > 1) --k;
        } else {
            ++k;
        }
    }
}

// ============================================================================
// 2. Target Hyper-DAG Representation & Ceiling-Safe Relation Verifier/Emitter
// ============================================================================

enum class HyperEdgeKind : uint8_t {
    Direct = 0,
    UnaryAffine,   // T_dst = q * (T_s0 + d_pre) + r
    UnaryRatDiv,   // T_dst = p * ((T_s0 + d_pre) / q) + r
    UnaryGcd,      // T_dst = T_s0 +/- g * k
    BinaryLLL,     // d * T_dst = a * T_s0 + b * T_s1 + r   (exact div by d!)
    BinaryProd,    // T_dst = q * T_s0 * T_s1 + r
    TernaryLLL,    // d * T_dst = a * T_s0 + b * T_s1 + c * T_s2 + r
};

struct TargetHyperEdge {
    int dst = -1;
    std::array<int, 3> srcs{{-1, -1, -1}};
    int n_srcs = 0;
    HyperEdgeKind kind = HyperEdgeKind::Direct;

    // Exact integer parameters (meaning depends on kind)
    i64 a = 0;   // q / p / g / coeff_0
    i64 b = 0;   // d_pre / q / k / coeff_1
    i64 c = 0;   // coeff_2
    i64 d = 1;   // exact divisor >= 1
    i64 r = 0;   // additive residual

    double cost = 1e9;
};

// Verify that a BinaryLLL edge `d * T_dst = a * T_0 + b * T_1 + r` can be evaluated
// legally with every intermediate in [1, limit], and compute its exact estimated op cost.
inline bool check_binary_lll_feasible(u64 T0, u64 T1, u64 Tdst,
                                      i64 a, i64 b, i64 d, i64 r,
                                      u64 limit,
                                      const SmallCostTable& tbl,
                                      const ValuePool& pool,
                                      double& cost_out) {
    if (d <= 0 || a == 0 || b == 0) return false;
    i128 lhs = static_cast<i128>(d) * static_cast<i128>(Tdst);
    i128 rhs = static_cast<i128>(a) * static_cast<i128>(T0) +
               static_cast<i128>(b) * static_cast<i128>(T1) +
               static_cast<i128>(r);
    if (lhs != rhs) return false;
    if (lhs <= 0 || lhs > static_cast<i128>(limit)) return false;

    u64 aa = static_cast<u64>(a > 0 ? a : -a);
    u64 ab = static_cast<u64>(b > 0 ? b : -b);
    u64 ad = static_cast<u64>(d);
    u64 ar = static_cast<u64>(r >= 0 ? r : -r);

    // Check individual scaled terms fit <= limit
    u64 term0 = 0, term1 = 0;
    if (!safe_mul(T0, aa, limit, term0)) return false;
    if (!safe_mul(T1, ab, limit, term1)) return false;

    // Check combination order keeps intermediate in [1, limit]:
    // Case 1: a > 0, b > 0 -> sum = term0 + term1 <= limit (or add r first if r < 0)
    // Case 2: opposite signs -> diff = |term0 - term1| > 0 (since lhs > 0, positive side > negative side after r)
    bool order_ok = false;
    if (a > 0 && b > 0) {
        u128 s = static_cast<u128>(term0) + static_cast<u128>(term1);
        if (s <= static_cast<u128>(limit)) order_ok = true;
        else if (r < 0 && term0 > ar && (static_cast<u128>(term0 - ar) + term1) <= static_cast<u128>(limit)) {
            order_ok = true;
        }
    } else if (a > 0 && b < 0) {
        if (term0 > term1) order_ok = true;
        else if (r > 0 && (static_cast<u128>(term0) + ar) <= static_cast<u128>(limit) &&
                 (term0 + ar) > term1) {
            order_ok = true;
        }
    } else if (a < 0 && b > 0) {
        if (term1 > term0) order_ok = true;
        else if (r > 0 && (static_cast<u128>(term1) + ar) <= static_cast<u128>(limit) &&
                 (term1 + ar) > term0) {
            order_ok = true;
        }
    }
    if (!order_ok) return false;

    auto coeff_cost = [&](u64 k) -> double {
        if (k <= 1ULL) return 0.0;
        if (pool.has(k)) return 1.0;
        if (k == 2ULL) return 1.0;
        if (k == 3ULL || k == 4ULL) return 2.0;
        return 1.0 + 0.75 * static_cast<double>(tbl.est_cost(k));
    };

    double c = coeff_cost(aa) + coeff_cost(ab) + 1.0; // combine term0 +/- term1
    if (ar > 0ULL) c += 1.0 + (pool.has(ar) ? 0.0 : 0.8 * static_cast<double>(tbl.est_cost(ar)));
    if (ad > 1ULL) c += 1.0 + (pool.has(ad) ? 0.0 : 0.75 * static_cast<double>(tbl.est_cost(ad)));
    cost_out = c;
    return true;
}

inline bool emit_binary_lll_edge(ValuePool& pool,
                                 const SmallCostTable& tbl,
                                 u64 T0, u64 T1, u64 Tdst,
                                 i64 a, i64 b, i64 d, i64 r) {
    if (!pool.has(T0) || !pool.has(T1)) return false;
    u64 aa = static_cast<u64>(a > 0 ? a : -a);
    u64 ab = static_cast<u64>(b > 0 ? b : -b);
    u64 ad = static_cast<u64>(d);
    u64 ar = static_cast<u64>(r >= 0 ? r : -r);

    if (!pool.emit_scaled(T0, aa, tbl) || !pool.emit_scaled(T1, ab, tbl)) return false;
    u64 term0 = T0 * aa;
    u64 term1 = T1 * ab;
    u64 num = 0;

    if (a > 0 && b > 0) {
        u64 s = 0;
        if (safe_add(term0, term1, pool.limit, s)) {
            if (!pool.emit_add(term0, term1)) return false;
            num = s;
            if (r > 0) {
                if (!pool.ensure_value(ar, tbl) || !pool.emit_add(num, ar)) return false;
                num += ar;
            } else if (r < 0) {
                if (!pool.ensure_value(ar, tbl) || !pool.emit_sub(num, ar)) return false;
                num -= ar;
            }
        } else if (r < 0 && term0 > ar) {
            if (!pool.ensure_value(ar, tbl) || !pool.emit_sub(term0, ar)) return false;
            u64 t0r = term0 - ar;
            if (!pool.emit_add(t0r, term1)) return false;
            num = t0r + term1;
        } else {
            return false;
        }
    } else if (a > 0 && b < 0) {
        if (term0 > term1) {
            if (!pool.emit_sub(term0, term1)) return false;
            num = term0 - term1;
            if (r > 0) {
                if (!pool.ensure_value(ar, tbl) || !pool.emit_add(num, ar)) return false;
                num += ar;
            } else if (r < 0) {
                if (!pool.ensure_value(ar, tbl) || !pool.emit_sub(num, ar)) return false;
                num -= ar;
            }
        } else if (r > 0) {
            if (!pool.ensure_value(ar, tbl) || !pool.emit_add(term0, ar)) return false;
            u64 t0r = term0 + ar;
            if (!pool.emit_sub(t0r, term1)) return false;
            num = t0r - term1;
        } else {
            return false;
        }
    } else if (a < 0 && b > 0) {
        if (term1 > term0) {
            if (!pool.emit_sub(term1, term0)) return false;
            num = term1 - term0;
            if (r > 0) {
                if (!pool.ensure_value(ar, tbl) || !pool.emit_add(num, ar)) return false;
                num += ar;
            } else if (r < 0) {
                if (!pool.ensure_value(ar, tbl) || !pool.emit_sub(num, ar)) return false;
                num -= ar;
            }
        } else if (r > 0) {
            if (!pool.ensure_value(ar, tbl) || !pool.emit_add(term1, ar)) return false;
            u64 t1r = term1 + ar;
            if (!pool.emit_sub(t1r, term0)) return false;
            num = t1r - term0;
        } else {
            return false;
        }
    } else {
        return false;
    }

    if (ad > 1ULL) {
        if (!pool.ensure_value(ad, tbl) || !pool.emit_div(num, ad)) return false;
    }
    return pool.has(Tdst);
}

// Check & emit TernaryLLL edge `d * T_dst = a * T0 + b * T1 + c * T2 + r`
inline bool check_ternary_lll_feasible(u64 T0, u64 T1, u64 T2, u64 Tdst,
                                       i64 a, i64 b, i64 c, i64 d, i64 r,
                                       u64 limit,
                                       const SmallCostTable& tbl,
                                       const ValuePool& pool,
                                       double& cost_out) {
    if (d <= 0 || a == 0 || b == 0 || c == 0) return false;
    i128 lhs = static_cast<i128>(d) * static_cast<i128>(Tdst);
    i128 rhs = static_cast<i128>(a) * static_cast<i128>(T0) +
               static_cast<i128>(b) * static_cast<i128>(T1) +
               static_cast<i128>(c) * static_cast<i128>(T2) +
               static_cast<i128>(r);
    if (lhs != rhs || lhs <= 0 || lhs > static_cast<i128>(limit)) return false;

    u64 aa = static_cast<u64>(a > 0 ? a : -a);
    u64 ab = static_cast<u64>(b > 0 ? b : -b);
    u64 ac = static_cast<u64>(c > 0 ? c : -c);
    u64 ad = static_cast<u64>(d);
    u64 ar = static_cast<u64>(r >= 0 ? r : -r);

    u64 t0 = 0, t1 = 0, t2 = 0;
    if (!safe_mul(T0, aa, limit, t0) ||
        !safe_mul(T1, ab, limit, t1) ||
        !safe_mul(T2, ac, limit, t2)) {
        return false;
    }

    // Check if there is a legal positive-intermediate accumulation order (sum positive terms first,
    // or interleave +/- so every partial sum lies in [1, limit]).
    std::array<i128, 3> signed_terms{
        a > 0 ? static_cast<i128>(t0) : -static_cast<i128>(t0),
        b > 0 ? static_cast<i128>(t1) : -static_cast<i128>(t1),
        c > 0 ? static_cast<i128>(t2) : -static_cast<i128>(t2)
    };
    std::array<int, 3> perm{0, 1, 2};
    bool ok_order = false;
    do {
        i128 v0 = signed_terms[static_cast<size_t>(perm[0])];
        if (v0 <= 0 || v0 > static_cast<i128>(limit)) continue;
        i128 v1 = v0 + signed_terms[static_cast<size_t>(perm[1])];
        if (v1 <= 0 || v1 > static_cast<i128>(limit)) continue;
        i128 v2 = v1 + signed_terms[static_cast<size_t>(perm[2])];
        if (v2 <= 0 || v2 > static_cast<i128>(limit)) continue;
        ok_order = true;
        break;
    } while (std::next_permutation(perm.begin(), perm.end()));
    if (!ok_order) return false;

    auto coeff_cost = [&](u64 k) -> double {
        if (k <= 1ULL) return 0.0;
        if (pool.has(k) || k == 2ULL) return 1.0;
        if (k <= 4ULL) return 2.0;
        return 1.0 + 0.75 * static_cast<double>(tbl.est_cost(k));
    };

    double cost = coeff_cost(aa) + coeff_cost(ab) + coeff_cost(ac) + 2.0;
    if (ar > 0ULL) cost += 1.0 + (pool.has(ar) ? 0.0 : 0.8 * static_cast<double>(tbl.est_cost(ar)));
    if (ad > 1ULL) cost += 1.0 + (pool.has(ad) ? 0.0 : 0.75 * static_cast<double>(tbl.est_cost(ad)));
    cost_out = cost;
    return true;
}

inline bool emit_ternary_lll_edge(ValuePool& pool,
                                  const SmallCostTable& tbl,
                                  u64 T0, u64 T1, u64 T2, u64 Tdst,
                                  i64 a, i64 b, i64 c, i64 d, i64 r) {
    if (!pool.has(T0) || !pool.has(T1) || !pool.has(T2)) return false;
    u64 aa = static_cast<u64>(a > 0 ? a : -a);
    u64 ab = static_cast<u64>(b > 0 ? b : -b);
    u64 ac = static_cast<u64>(c > 0 ? c : -c);
    u64 ad = static_cast<u64>(d);
    u64 ar = static_cast<u64>(r >= 0 ? r : -r);

    if (!pool.emit_scaled(T0, aa, tbl) ||
        !pool.emit_scaled(T1, ab, tbl) ||
        !pool.emit_scaled(T2, ac, tbl)) {
        return false;
    }
    std::array<u64, 3> mags{T0 * aa, T1 * ab, T2 * ac};
    std::array<int, 3> signs{a > 0 ? 1 : -1, b > 0 ? 1 : -1, c > 0 ? 1 : -1};
    std::array<int, 3> perm{0, 1, 2};
    bool found = false;
    do {
        int p0 = perm[0], p1 = perm[1], p2 = perm[2];
        if (signs[static_cast<size_t>(p0)] < 0) continue;
        i128 v0 = static_cast<i128>(mags[static_cast<size_t>(p0)]);
        i128 v1 = v0 + signs[static_cast<size_t>(p1)] * static_cast<i128>(mags[static_cast<size_t>(p1)]);
        if (v1 <= 0 || v1 > static_cast<i128>(pool.limit)) continue;
        i128 v2 = v1 + signs[static_cast<size_t>(p2)] * static_cast<i128>(mags[static_cast<size_t>(p2)]);
        if (v2 <= 0 || v2 > static_cast<i128>(pool.limit)) continue;
        found = true;
        break;
    } while (std::next_permutation(perm.begin(), perm.end()));
    if (!found) return false;

    u64 cur = mags[static_cast<size_t>(perm[0])];
    for (int step = 1; step < 3; ++step) {
        int idx = perm[static_cast<size_t>(step)];
        if (signs[static_cast<size_t>(idx)] > 0) {
            if (!pool.emit_add(cur, mags[static_cast<size_t>(idx)])) return false;
            cur += mags[static_cast<size_t>(idx)];
        } else {
            if (!pool.emit_sub(cur, mags[static_cast<size_t>(idx)])) return false;
            cur -= mags[static_cast<size_t>(idx)];
        }
    }
    if (r > 0) {
        if (!pool.ensure_value(ar, tbl) || !pool.emit_add(cur, ar)) return false;
        cur += ar;
    } else if (r < 0) {
        if (!pool.ensure_value(ar, tbl) || !pool.emit_sub(cur, ar)) return false;
        cur -= ar;
    }
    if (ad > 1ULL) {
        if (!pool.ensure_value(ad, tbl) || !pool.emit_div(cur, ad)) return false;
    }
    return pool.has(Tdst);
}

// ============================================================================
// 3. Discover All Legal Unary, Binary LLL (with Exact Div!), and Ternary LLL Edges
// ============================================================================

inline std::vector<TargetHyperEdge> discover_target_hyperedges_lll(
    const std::vector<u64>& targets,
    u64 limit,
    const SmallCostTable& tbl,
    const ValuePool& pool,
    int max_coeff = 64,
    double budget_ms = 250.0) {
    auto t0 = std::chrono::steady_clock::now();
    auto elapsed_ms = [&]() -> double {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    };

    const int nT = static_cast<int>(targets.size());
    std::vector<TargetHyperEdge> edges;
    edges.reserve(static_cast<size_t>(nT * 16));

    // Direct root edges (fallback cost)
    for (int i = 0; i < nT; ++i) {
        TargetHyperEdge e;
        e.dst = i;
        e.n_srcs = 0;
        e.kind = HyperEdgeKind::Direct;
        e.cost = pool.has(targets[static_cast<size_t>(i)])
                     ? 0.0
                     : (1.5 + 0.72 * static_cast<double>(bit_len(targets[static_cast<size_t>(i)])));
        edges.push_back(e);
    }

    // 3a. Unary affine, rational-div, and GCD shortcut edges (T_i -> T_j)
    for (int i = 0; i < nT; ++i) {
        u64 Ti = targets[static_cast<size_t>(i)];
        for (int j = 0; j < nT; ++j) {
            if (i == j) continue;
            u64 Tj = targets[static_cast<size_t>(j)];

            // Direct affine: Tj = q * Ti + r (for Tj >= Ti or q = 1)
            if (Ti >= 4ULL) {
                u64 q = 0;
                i64 r = 0;
                signed_divmod_safe(Tj, Ti, limit, q, r);
                if (q >= 1ULL && q <= 65536ULL) {
                    u64 ar = static_cast<u64>(r >= 0 ? r : -r);
                    if (ar <= 65536ULL || ar * 16ULL < Tj) {
                        double c = (q == 1ULL ? 0.0 : (1.0 + (pool.has(q) ? 0.0 : static_cast<double>(tbl.est_cost(q))))) +
                                   (ar == 0ULL ? 0.0 : (1.0 + (pool.has(ar) ? 0.0 : static_cast<double>(tbl.est_cost(ar)))));
                        if (c < 0.65 * static_cast<double>(bit_len(Tj))) {
                            TargetHyperEdge e;
                            e.dst = j;
                            e.srcs[0] = i;
                            e.n_srcs = 1;
                            e.kind = HyperEdgeKind::UnaryAffine;
                            e.a = static_cast<i64>(q);
                            e.b = 0;
                            e.r = r;
                            e.cost = c;
                            edges.push_back(e);
                        }
                    }
                }
            }

            // Rational / exact-div unary: Tj = p * ((Ti + d_pre) / q) + r  (q in [2..48])
            if (Ti >= 16ULL) {
                for (u64 q = 2ULL; q <= 48ULL; ++q) {
                    if (Ti < q * 4ULL) break;
                    u64 rem_q = Ti % q;
                    i64 d_pre = (rem_q == 0ULL) ? 0
                                : ((rem_q <= q / 2ULL) ? -static_cast<i64>(rem_q)
                                                       : static_cast<i64>(q - rem_q));
                    if (d_pre > 0 && static_cast<u128>(Ti) + static_cast<u64>(d_pre) > static_cast<u128>(limit)) {
                        d_pre = -static_cast<i64>(rem_q);
                    }
                    if (d_pre < 0 && Ti <= static_cast<u64>(-d_pre)) continue;
                    u64 Ti_adj = (d_pre >= 0) ? (Ti + static_cast<u64>(d_pre)) : (Ti - static_cast<u64>(-d_pre));
                    u64 base_h = Ti_adj / q;
                    if (base_h < 4ULL) continue;
                    u64 p = 0;
                    i64 r = 0;
                    signed_divmod_safe(Tj, base_h, limit, p, r);
                    if (p == 0ULL || p > 256ULL) continue;
                    if (p > 1ULL && std::gcd(p, q) > 1ULL) continue;
                    u64 ar = static_cast<u64>(r >= 0 ? r : -r);
                    if (ar > 4096ULL && ar * 64ULL >= Tj) continue;
                    u64 adp = static_cast<u64>(d_pre >= 0 ? d_pre : -d_pre);
                    double c = (adp == 0ULL ? 0.0 : (1.0 + (pool.has(adp) ? 0.0 : 0.7 * tbl.est_cost(adp)))) +
                               1.0 + (pool.has(q) ? 0.0 : 0.7 * tbl.est_cost(q)) +
                               (p == 1ULL ? 0.0 : (1.0 + (pool.has(p) ? 0.0 : 0.7 * tbl.est_cost(p)))) +
                               (ar == 0ULL ? 0.0 : (1.0 + (pool.has(ar) ? 0.0 : 0.8 * tbl.est_cost(ar))));
                    if (c < 0.60 * static_cast<double>(bit_len(Tj))) {
                        TargetHyperEdge e;
                        e.dst = j;
                        e.srcs[0] = i;
                        e.n_srcs = 1;
                        e.kind = HyperEdgeKind::UnaryRatDiv;
                        e.a = static_cast<i64>(p);
                        e.b = d_pre;
                        e.d = static_cast<i64>(q);
                        e.r = r;
                        e.cost = c;
                        edges.push_back(e);
                    }
                }
            }

            // Unary GCD shortcut: Tj = Ti +/- g * k
            u64 g = std::gcd(Ti, Tj);
            if (g >= 8ULL) {
                u64 diff = uabs_diff(Ti, Tj);
                u64 k = diff / g;
                if (k >= 1ULL && k <= 4096ULL) {
                    double c = (pool.has(g) ? 0.0 : static_cast<double>(tbl.est_cost(g))) +
                               (k == 1ULL ? 1.0 : (2.0 + (pool.has(k) ? 0.0 : static_cast<double>(tbl.est_cost(k)))));
                    if (c < 0.65 * static_cast<double>(bit_len(Tj))) {
                        TargetHyperEdge e;
                        e.dst = j;
                        e.srcs[0] = i;
                        e.n_srcs = 1;
                        e.kind = HyperEdgeKind::UnaryGcd;
                        e.a = static_cast<i64>(g);
                        e.b = static_cast<i64>(k);
                        e.r = (Tj > Ti) ? 1 : -1;
                        e.cost = c;
                        edges.push_back(e);
                    }
                }
            }
        }
    }

    // 3b. Exact Fast MITM Hash for ALL 2-target exact division relations: d*T_k = a*T_i +/- b*T_j (|a|,|b|,d <= 16)
    {
        std::unordered_map<u64, std::vector<std::pair<int, int>>> dT_map;
        dT_map.reserve(static_cast<size_t>(nT * 18));
        for (int k = 0; k < nT; ++k) {
            u64 Tk = targets[static_cast<size_t>(k)];
            for (int d = 1; d <= 16; ++d) {
                u64 prod = 0;
                if (!safe_mul(Tk, static_cast<u64>(d), limit, prod)) break;
                dT_map[prod].emplace_back(k, d);
            }
        }
        for (int i = 0; i < nT; ++i) {
            u64 Ti = targets[static_cast<size_t>(i)];
            for (int j = i + 1; j < nT; ++j) {
                u64 Tj = targets[static_cast<size_t>(j)];
                for (int a = 1; a <= 12; ++a) {
                    u64 aTi = 0;
                    if (!safe_mul(Ti, static_cast<u64>(a), limit, aTi)) break;
                    for (int b = 1; b <= 12; ++b) {
                        if (std::gcd(a, b) > 1) continue;
                        u64 bTj = 0;
                        if (!safe_mul(Tj, static_cast<u64>(b), limit, bTj)) break;
                        // Try aTi + bTj and |aTi - bTj|
                        u64 cand_vals[2];
                        i64 sa[2], sb[2];
                        int nc = 0;
                        u64 sum = 0;
                        if (safe_add(aTi, bTj, limit, sum)) {
                            cand_vals[nc] = sum; sa[nc] = a; sb[nc] = b; ++nc;
                        }
                        if (aTi > bTj) {
                            cand_vals[nc] = aTi - bTj; sa[nc] = a; sb[nc] = -b; ++nc;
                        } else if (bTj > aTi) {
                            cand_vals[nc] = bTj - aTi; sa[nc] = -a; sb[nc] = b; ++nc;
                        }
                        for (int m = 0; m < nc; ++m) {
                            auto it = dT_map.find(cand_vals[m]);
                            if (it == dT_map.end()) continue;
                            for (const auto& [k, d] : it->second) {
                                if (k == i || k == j) continue;
                                double cost = 0.0;
                                if (check_binary_lll_feasible(Ti, Tj, targets[static_cast<size_t>(k)],
                                                              sa[m], sb[m], d, 0, limit, tbl, pool, cost)) {
                                    TargetHyperEdge e;
                                    e.dst = k;
                                    e.srcs[0] = i;
                                    e.srcs[1] = j;
                                    e.n_srcs = 2;
                                    e.kind = HyperEdgeKind::BinaryLLL;
                                    e.a = sa[m];
                                    e.b = sb[m];
                                    e.d = d;
                                    e.r = 0;
                                    e.cost = cost;
                                    edges.push_back(e);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // 3c. Binary Product Hyperedges: T_k = q * T_i * T_j + r
    for (int i = 0; i < nT; ++i) {
        u64 Ti = targets[static_cast<size_t>(i)];
        if (Ti < 4ULL) continue;
        for (int j = i; j < nT; ++j) {
            u64 Tj = targets[static_cast<size_t>(j)];
            u64 prod = 0;
            if (!safe_mul(Ti, Tj, limit, prod)) continue;
            for (int k = 0; k < nT; ++k) {
                if (k == i || k == j) continue;
                u64 Tk = targets[static_cast<size_t>(k)];
                u64 q = 0;
                i64 r = 0;
                signed_divmod_safe(Tk, prod, limit, q, r);
                if (q < 1ULL || q > 256ULL) continue;
                u64 ar = static_cast<u64>(r >= 0 ? r : -r);
                if (ar > 4096ULL && ar * 64ULL >= Tk) continue;
                double c = 1.0 +
                           (q == 1ULL ? 0.0 : (1.0 + (pool.has(q) ? 0.0 : 0.75 * tbl.est_cost(q)))) +
                           (ar == 0ULL ? 0.0 : (1.0 + (pool.has(ar) ? 0.0 : 0.8 * tbl.est_cost(ar))));
                if (c < 0.65 * static_cast<double>(bit_len(Tk))) {
                    TargetHyperEdge e;
                    e.dst = k;
                    e.srcs[0] = i;
                    e.srcs[1] = j;
                    e.n_srcs = (i == j) ? 1 : 2;
                    e.kind = HyperEdgeKind::BinaryProd;
                    e.a = static_cast<i64>(q);
                    e.r = r;
                    e.cost = c;
                    edges.push_back(e);
                }
            }
        }
    }

    // 3d. LLL 3-target & 4-target Integer Relation Discovery (catches |a|,|b|,d <= 64 AND small residuals r!)
    std::vector<int> sorted_idx(static_cast<size_t>(nT));
    std::iota(sorted_idx.begin(), sorted_idx.end(), 0);
    std::sort(sorted_idx.begin(), sorted_idx.end(), [&](int x, int y) {
        return targets[static_cast<size_t>(x)] < targets[static_cast<size_t>(y)];
    });

    auto harvest_lll_tuple = [&](const std::vector<int>& idxs) {
        const size_t k = idxs.size();
        if (k < 3 || k > 4) return;
        // Choose scaling weight W based on target magnitudes so residuals <= 4096 stay competitive
        u64 max_v = 0;
        for (int idx : idxs) max_v = std::max(max_v, targets[static_cast<size_t>(idx)]);
        if (max_v < 16ULL) return;
        // W = 1 gives [T_i, Wc, 0, ...]: balance residual weight vs coeff weight!
        // Put [T_i, c_scale, 0, ...] with c_scale = max(1, 2^(bit_len/4)) or exact [W*T_i, 1, 0, ...]
        // Use two scales: exact relation (W = 1 << 20) and near-exact relation (c_scale = 256)
        for (int mode = 0; mode < 2; ++mode) {
            std::vector<std::vector<i128>> B(k, std::vector<i128>(k + 1, 0));
            i128 W = (mode == 0) ? (static_cast<i128>(1) << 20) : static_cast<i128>(1);
            i128 Cw = (mode == 0) ? static_cast<i128>(1) : static_cast<i128>(64);
            for (size_t r = 0; r < k; ++r) {
                B[r][0] = W * static_cast<i128>(targets[static_cast<size_t>(idxs[r])]);
                B[r][r + 1] = Cw;
            }
            lll_reduce(B, 0.99L, 200);

            for (size_t row = 0; row < k; ++row) {
                // Extract exact integer coefficients c_0..c_{k-1}
                std::array<i64, 4> coeffs{};
                int nnz = 0;
                bool ok_c = true;
                for (size_t j = 0; j < k; ++j) {
                    if (B[row][j + 1] % Cw != 0) { ok_c = false; break; }
                    i128 cj = B[row][j + 1] / Cw;
                    if (cj > max_coeff || cj < -max_coeff) { ok_c = false; break; }
                    coeffs[j] = static_cast<i64>(cj);
                    if (coeffs[j] != 0) ++nnz;
                }
                if (!ok_c || nnz < 3) continue;

                // Recompute exact i128 residual: sum_j coeffs[j] * T[idxs[j]] = res
                i128 res = 0;
                for (size_t j = 0; j < k; ++j) {
                    res += static_cast<i128>(coeffs[j]) *
                           static_cast<i128>(targets[static_cast<size_t>(idxs[j])]);
                }
                i128 ares = (res >= 0) ? res : -res;
                if (ares > 4096) continue;
                i64 res64 = static_cast<i64>(res);

                // Reduce by gcd of coeffs & res if > 1
                i64 g = 0;
                for (size_t j = 0; j < k; ++j) g = std::gcd(g, std::abs(coeffs[j]));
                if (res64 != 0) g = std::gcd(g, std::abs(res64));
                if (g > 1) {
                    for (size_t j = 0; j < k; ++j) coeffs[j] /= g;
                    res64 /= g;
                }

                // Every nonzero coordinate p can be solved as destination:
                // |coeffs[p]| * T_p = sum_{j!=p} (-sgn(coeffs[p])*coeffs[j]) * T_j + sgn(coeffs[p]) * res64
                for (size_t p = 0; p < k; ++p) {
                    if (coeffs[p] == 0) continue;
                    i64 d = std::abs(coeffs[p]);
                    if (d > max_coeff) continue;
                    i64 sgn = (coeffs[p] > 0) ? 1 : -1;
                    // d * T_p = sum_{j!=p} (-sgn * coeffs[j]) * T_j + (sgn * res64)
                    std::vector<int> s_idx;
                    std::vector<i64> s_coef;
                    for (size_t j = 0; j < k; ++j) {
                        if (j == p || coeffs[j] == 0) continue;
                        s_idx.push_back(idxs[j]);
                        s_coef.push_back(-sgn * coeffs[j]);
                    }
                    i64 r_rhs = sgn * res64;
                    int dst_i = idxs[p];
                    u64 Tdst = targets[static_cast<size_t>(dst_i)];

                    if (s_idx.size() == 2) {
                        double cost = 0.0;
                        if (check_binary_lll_feasible(targets[static_cast<size_t>(s_idx[0])],
                                                      targets[static_cast<size_t>(s_idx[1])],
                                                      Tdst, s_coef[0], s_coef[1], d, r_rhs,
                                                      limit, tbl, pool, cost)) {
                            if (cost < 0.72 * static_cast<double>(bit_len(Tdst))) {
                                TargetHyperEdge e;
                                e.dst = dst_i;
                                e.srcs[0] = s_idx[0];
                                e.srcs[1] = s_idx[1];
                                e.n_srcs = 2;
                                e.kind = HyperEdgeKind::BinaryLLL;
                                e.a = s_coef[0];
                                e.b = s_coef[1];
                                e.d = d;
                                e.r = r_rhs;
                                e.cost = cost;
                                edges.push_back(e);
                            }
                        }
                    } else if (s_idx.size() == 3 && d <= 16 &&
                               std::abs(s_coef[0]) <= 16 && std::abs(s_coef[1]) <= 16 && std::abs(s_coef[2]) <= 16 &&
                               std::abs(r_rhs) <= 512) {
                        double cost = 0.0;
                        if (check_ternary_lll_feasible(targets[static_cast<size_t>(s_idx[0])],
                                                       targets[static_cast<size_t>(s_idx[1])],
                                                       targets[static_cast<size_t>(s_idx[2])],
                                                       Tdst, s_coef[0], s_coef[1], s_coef[2], d, r_rhs,
                                                       limit, tbl, pool, cost)) {
                            if (cost < 0.72 * static_cast<double>(bit_len(Tdst))) {
                                TargetHyperEdge e;
                                e.dst = dst_i;
                                e.srcs[0] = s_idx[0];
                                e.srcs[1] = s_idx[1];
                                e.srcs[2] = s_idx[2];
                                e.n_srcs = 3;
                                e.kind = HyperEdgeKind::TernaryLLL;
                                e.a = s_coef[0];
                                e.b = s_coef[1];
                                e.c = s_coef[2];
                                e.d = d;
                                e.r = r_rhs;
                                e.cost = cost;
                                edges.push_back(e);
                            }
                        }
                    }
                }
            }
        }
    };

    // Sliding & strided 3-target and 4-target windows on sorted targets
    if (nT >= 3) {
        for (int i = 0; i + 2 < nT && elapsed_ms() < budget_ms * 0.45; ++i) {
            harvest_lll_tuple({sorted_idx[static_cast<size_t>(i)],
                               sorted_idx[static_cast<size_t>(i + 1)],
                               sorted_idx[static_cast<size_t>(i + 2)]});
            if (i + 3 < nT) {
                harvest_lll_tuple({sorted_idx[static_cast<size_t>(i)],
                                   sorted_idx[static_cast<size_t>(i + 1)],
                                   sorted_idx[static_cast<size_t>(i + 2)],
                                   sorted_idx[static_cast<size_t>(i + 3)]});
                harvest_lll_tuple({sorted_idx[static_cast<size_t>(i)],
                                   sorted_idx[static_cast<size_t>(i + 2)],
                                   sorted_idx[static_cast<size_t>(i + 3)]});
            }
            if (i + 4 < nT) {
                harvest_lll_tuple({sorted_idx[static_cast<size_t>(i)],
                                   sorted_idx[static_cast<size_t>(i + 1)],
                                   sorted_idx[static_cast<size_t>(i + 3)],
                                   sorted_idx[static_cast<size_t>(i + 4)]});
            }
        }
        // Also test all triples when nT <= 24, or anchor-seeded triples across scales when nT <= 36
        const int lim3 = std::min(nT, 22);
        for (int i = 0; i < lim3 && elapsed_ms() < budget_ms * 0.85; ++i) {
            for (int j = i + 1; j < lim3 && elapsed_ms() < budget_ms * 0.85; ++j) {
                // Pick up to 4 most promising k > j (nearest log-scale + multiples)
                int tested = 0;
                for (int k = j + 1; k < nT && tested < 6; ++k) {
                    if (nT <= 18 || (k - j <= 3) || ((i + j + k) % 3 == 0)) {
                        harvest_lll_tuple({sorted_idx[static_cast<size_t>(i)],
                                           sorted_idx[static_cast<size_t>(j)],
                                           sorted_idx[static_cast<size_t>(k)]});
                        ++tested;
                    }
                }
            }
        }
    }

    return edges;
}

// ============================================================================
// 4. Chu-Liu / Edmonds Exact Minimum-Cost Spanning Arborescence (1-Parent DAG)
// ============================================================================

struct DirEdge {
    int u = 0;
    int v = 0;
    double w = 0.0;
    int orig_edge_idx = -1;
};

// Returns topological order of nodes 0..N-1 (rooted at root = N) and chosen orig_edge_idx per node.
inline std::pair<std::vector<int>, std::vector<int>> solve_edmonds_arborescence(
    int n_targets,
    const std::vector<TargetHyperEdge>& edges) {
    const int V = n_targets + 1;
    const int root = n_targets;

    // Keep cheapest unary/root edge per (u, v)
    std::vector<DirEdge> dir_edges;
    {
        std::unordered_map<u64, DirEdge> best_uv;
        for (int ei = 0; ei < static_cast<int>(edges.size()); ++ei) {
            const auto& e = edges[static_cast<size_t>(ei)];
            if (e.n_srcs > 1) continue;
            int u = (e.n_srcs == 0) ? root : e.srcs[0];
            int v = e.dst;
            if (u == v) continue;
            u64 key = (static_cast<u64>(u) << 32) | static_cast<u64>(v);
            auto it = best_uv.find(key);
            if (it == best_uv.end() || e.cost < it->second.w) {
                best_uv[key] = DirEdge{u, v, e.cost, ei};
            }
        }
        dir_edges.reserve(best_uv.size());
        for (const auto& [k, de] : best_uv) {
            (void)k;
            dir_edges.push_back(de);
        }
    }

    // Standard Chu-Liu / Edmonds recursive contraction tracking original edges!

    // Simple, bug-free iterative Chu-Liu/Edmonds that reconstructs exact parent edge per vertex:
    // Because V <= 40, we can run clean recursive contraction!
    auto rec_edmonds = [&](auto&& self, int nV, int rt, const std::vector<DirEdge>& cur_edges)
        -> std::vector<int> {
        // Pick minimum incoming edge for every v != rt
        std::vector<double> min_in(static_cast<size_t>(nV), 1e30);
        std::vector<int> pre(static_cast<size_t>(nV), -1);
        std::vector<int> pre_eidx(static_cast<size_t>(nV), -1);
        for (int i = 0; i < static_cast<int>(cur_edges.size()); ++i) {
            const auto& e = cur_edges[static_cast<size_t>(i)];
            if (e.u != e.v && e.v != rt && e.w < min_in[static_cast<size_t>(e.v)]) {
                min_in[static_cast<size_t>(e.v)] = e.w;
                pre[static_cast<size_t>(e.v)] = e.u;
                pre_eidx[static_cast<size_t>(e.v)] = i;
            }
        }

        // Detect cycles
        std::vector<int> id(static_cast<size_t>(nV), -1);
        std::vector<int> vis(static_cast<size_t>(nV), -1);
        int cnt_node = 0;
        for (int i = 0; i < nV; ++i) {
            if (i == rt) continue;
            int v = i;
            while (vis[static_cast<size_t>(v)] != i && id[static_cast<size_t>(v)] == -1 && v != rt) {
                vis[static_cast<size_t>(v)] = i;
                v = pre[static_cast<size_t>(v)];
                if (v < 0) break;
            }
            if (v >= 0 && v != rt && id[static_cast<size_t>(v)] == -1) {
                for (int u = pre[static_cast<size_t>(v)]; u != v; u = pre[static_cast<size_t>(u)]) {
                    id[static_cast<size_t>(u)] = cnt_node;
                }
                id[static_cast<size_t>(v)] = cnt_node++;
            }
        }

        // No cycle -> return chosen original edge indices directly!
        if (cnt_node == 0) {
            std::vector<int> out;
            out.reserve(static_cast<size_t>(nV));
            for (int v = 0; v < nV; ++v) {
                if (v != rt && pre_eidx[static_cast<size_t>(v)] >= 0) {
                    out.push_back(cur_edges[static_cast<size_t>(pre_eidx[static_cast<size_t>(v)])].orig_edge_idx);
                }
            }
            return out;
        }

        for (int i = 0; i < nV; ++i) {
            if (id[static_cast<size_t>(i)] == -1) id[static_cast<size_t>(i)] = cnt_node++;
        }

        // Build contracted edge list, keeping mapping back to cur_edges index!
        std::vector<DirEdge> next_edges;
        next_edges.reserve(cur_edges.size());
        for (int i = 0; i < static_cast<int>(cur_edges.size()); ++i) {
            const auto& e = cur_edges[static_cast<size_t>(i)];
            int nu = id[static_cast<size_t>(e.u)];
            int nv = id[static_cast<size_t>(e.v)];
            if (nu == nv) continue;
            double nw = e.w - min_in[static_cast<size_t>(e.v)];
            next_edges.push_back(DirEdge{nu, nv, nw, i});
        }

        // Recurse on contracted graph
        std::vector<int> chosen_in_next = self(self, cnt_node, id[static_cast<size_t>(rt)], next_edges);

        // Expand cycles: for each contracted vertex, the edge entering it replaces the cycle edge entering its exact target v!
        std::vector<int> chosen_for_v(static_cast<size_t>(nV), -1);
        for (int v = 0; v < nV; ++v) {
            if (v != rt) chosen_for_v[static_cast<size_t>(v)] = pre_eidx[static_cast<size_t>(v)];
        }
        for (int cur_idx : chosen_in_next) {
            const auto& ce = cur_edges[static_cast<size_t>(cur_idx)];
            chosen_for_v[static_cast<size_t>(ce.v)] = cur_idx;
        }

        std::vector<int> out;
        out.reserve(static_cast<size_t>(nV));
        for (int v = 0; v < nV; ++v) {
            if (v != rt && chosen_for_v[static_cast<size_t>(v)] >= 0) {
                out.push_back(cur_edges[static_cast<size_t>(chosen_for_v[static_cast<size_t>(v)])].orig_edge_idx);
            }
        }
        return out;
    };

    std::vector<int> chosen_orig = rec_edmonds(rec_edmonds, V, root, dir_edges);

    // Build adjacency from chosen edges and topologically sort from root
    std::vector<int> edge_for_target(static_cast<size_t>(n_targets), -1);
    std::vector<std::vector<int>> children(static_cast<size_t>(V));
    for (int ei : chosen_orig) {
        const auto& e = edges[static_cast<size_t>(ei)];
        edge_for_target[static_cast<size_t>(e.dst)] = ei;
        int p = (e.n_srcs == 0) ? root : e.srcs[0];
        children[static_cast<size_t>(p)].push_back(e.dst);
    }

    std::vector<int> topo;
    topo.reserve(static_cast<size_t>(n_targets));
    std::vector<int> q;
    q.push_back(root);
    std::vector<uint8_t> vis(static_cast<size_t>(V), 0);
    vis[static_cast<size_t>(root)] = 1;
    for (size_t head = 0; head < q.size(); ++head) {
        int u = q[head];
        for (int v : children[static_cast<size_t>(u)]) {
            if (!vis[static_cast<size_t>(v)]) {
                vis[static_cast<size_t>(v)] = 1;
                topo.push_back(v);
                q.push_back(v);
            }
        }
    }
    for (int i = 0; i < n_targets; ++i) {
        if (!vis[static_cast<size_t>(i)]) topo.push_back(i);
    }
    return {topo, edge_for_target};
}

// ============================================================================
// 5. Beam Search Acyclic Hyper-DAG Ordering (Unlocks 2- & 3-Parent LLL Hyperedges!)
// ============================================================================

inline std::pair<double, std::vector<std::pair<int, int>>> solve_beam_hyperdag(
    int n_targets,
    const std::vector<TargetHyperEdge>& edges,
    int beam_width = 16) {
    // Group edges by destination target
    std::vector<std::vector<int>> edges_by_dst(static_cast<size_t>(n_targets));
    std::vector<double> direct_cost(static_cast<size_t>(n_targets), 1e9);
    std::vector<double> unlock_potential(static_cast<size_t>(n_targets), 0.0);

    for (int ei = 0; ei < static_cast<int>(edges.size()); ++ei) {
        const auto& e = edges[static_cast<size_t>(ei)];
        edges_by_dst[static_cast<size_t>(e.dst)].push_back(ei);
        if (e.n_srcs == 0 && e.cost < direct_cost[static_cast<size_t>(e.dst)]) {
            direct_cost[static_cast<size_t>(e.dst)] = e.cost;
        }
    }
    // Precompute how much each target u helps unlock cheaper hyperedges for other targets!
    for (const auto& e : edges) {
        double sav = direct_cost[static_cast<size_t>(e.dst)] - e.cost;
        if (sav > 0.5) {
            for (int s = 0; s < e.n_srcs; ++s) {
                int src = e.srcs[static_cast<size_t>(s)];
                if (src >= 0 && src < n_targets) {
                    unlock_potential[static_cast<size_t>(src)] +=
                        sav / static_cast<double>(e.n_srcs);
                }
            }
        }
    }

    struct DagState {
        u64 mask = 0ULL; // supports up to 64 targets cleanly!
        double cost = 0.0;
        double score = 0.0;
        std::vector<std::pair<int, int>> plan; // (target_idx, chosen_edge_idx)
    };

    auto best_ready_edge = [&](int dst, u64 mask) -> std::pair<int, double> {
        int best_ei = -1;
        double best_c = 1e18;
        for (int ei : edges_by_dst[static_cast<size_t>(dst)]) {
            const auto& e = edges[static_cast<size_t>(ei)];
            bool ok = true;
            for (int s = 0; s < e.n_srcs; ++s) {
                int src = e.srcs[static_cast<size_t>(s)];
                if (src >= 0 && ((mask >> src) & 1ULL) == 0ULL) {
                    ok = false;
                    break;
                }
            }
            if (ok && e.cost < best_c) {
                best_c = e.cost;
                best_ei = ei;
            }
        }
        return {best_ei, best_c};
    };

    // Also compute optimistic lower bound for remaining targets (assuming any edge could unlock)
    std::vector<double> min_possible(static_cast<size_t>(n_targets), 1e9);
    for (int i = 0; i < n_targets; ++i) {
        for (int ei : edges_by_dst[static_cast<size_t>(i)]) {
            min_possible[static_cast<size_t>(i)] =
                std::min(min_possible[static_cast<size_t>(i)], edges[static_cast<size_t>(ei)].cost);
        }
    }

    std::vector<DagState> beam(1);
    beam[0].plan.reserve(static_cast<size_t>(n_targets));

    for (int step = 0; step < n_targets; ++step) {
        std::vector<DagState> next_beam;
        next_beam.reserve(static_cast<size_t>(beam.size() * 6));
        std::unordered_map<u64, size_t> seen_mask;

        for (const auto& st : beam) {
            // Rank remaining targets by (ready_cost - 0.18 * unlock_potential)
            struct Pick {
                int dst;
                int ei;
                double c;
                double prio;
            };
            std::vector<Pick> picks;
            picks.reserve(static_cast<size_t>(n_targets - step));
            for (int dst = 0; dst < n_targets; ++dst) {
                if ((st.mask >> dst) & 1ULL) continue;
                auto [ei, c] = best_ready_edge(dst, st.mask);
                if (ei < 0) continue;
                double prio = c - 0.20 * std::min(unlock_potential[static_cast<size_t>(dst)], 20.0);
                picks.push_back(Pick{dst, ei, c, prio});
            }
            if (picks.empty()) continue;
            const size_t branch = (beam_width <= 8) ? 3 : 4;
            if (picks.size() > branch) {
                std::partial_sort(picks.begin(), picks.begin() + static_cast<ptrdiff_t>(branch), picks.end(),
                                  [](const Pick& x, const Pick& y) { return x.prio < y.prio; });
                picks.resize(branch);
            }

            for (const auto& pk : picks) {
                u64 nmask = st.mask | (1ULL << pk.dst);
                double ncost = st.cost + pk.c;
                auto it = seen_mask.find(nmask);
                if (it != seen_mask.end()) {
                    if (ncost >= next_beam[it->second].cost) continue;
                }
                double rem_lb = 0.0;
                for (int r = 0; r < n_targets; ++r) {
                    if (((nmask >> r) & 1ULL) == 0ULL) rem_lb += min_possible[static_cast<size_t>(r)];
                }
                DagState nst;
                nst.mask = nmask;
                nst.cost = ncost;
                nst.score = ncost + rem_lb;
                nst.plan = st.plan;
                nst.plan.emplace_back(pk.dst, pk.ei);
                if (it != seen_mask.end()) {
                    next_beam[it->second] = std::move(nst);
                } else {
                    seen_mask[nmask] = next_beam.size();
                    next_beam.push_back(std::move(nst));
                }
            }
        }

        if (next_beam.size() > static_cast<size_t>(beam_width)) {
            std::partial_sort(next_beam.begin(),
                              next_beam.begin() + static_cast<ptrdiff_t>(beam_width),
                              next_beam.end(),
                              [](const DagState& a, const DagState& b) {
                                  if (a.score != b.score) return a.score < b.score;
                                  if (a.cost != b.cost) return a.cost < b.cost;
                                  return a.mask < b.mask;
                              });
            next_beam.resize(static_cast<size_t>(beam_width));
        }
        beam = std::move(next_beam);
        if (beam.empty()) break;
    }

    if (beam.empty()) return {1e18, {}};
    auto best_it = std::min_element(beam.begin(), beam.end(),
                                    [](const DagState& a, const DagState& b) { return a.cost < b.cost; });
    return {best_it->cost, best_it->plan};
}

// Emit a single TargetHyperEdge into ValuePool (with safe fallback to ensure_value).
inline bool emit_target_hyperedge(ValuePool& pool,
                                  const SmallCostTable& tbl,
                                  const std::vector<u64>& targets,
                                  const TargetHyperEdge& e) {
    u64 Tdst = targets[static_cast<size_t>(e.dst)];
    if (pool.has(Tdst)) return true;
    if (pool.try_build_in_2(Tdst)) return true;

    if (e.kind == HyperEdgeKind::UnaryAffine) {
        u64 T0 = targets[static_cast<size_t>(e.srcs[0])];
        u64 q = static_cast<u64>(e.a);
        if (pool.has(T0) && pool.emit_scaled(T0, q, tbl)) {
            u64 mid = T0 * q;
            if (e.r == 0) return pool.has(Tdst);
            u64 ar = static_cast<u64>(e.r > 0 ? e.r : -e.r);
            if (pool.ensure_value(ar, tbl)) {
                if (e.r > 0) pool.emit_add(mid, ar);
                else pool.emit_sub(mid, ar);
            }
        }
    } else if (e.kind == HyperEdgeKind::UnaryRatDiv) {
        u64 T0 = targets[static_cast<size_t>(e.srcs[0])];
        u64 p = static_cast<u64>(e.a);
        i64 d_pre = e.b;
        u64 q = static_cast<u64>(e.d);
        if (pool.has(T0)) {
            u64 adj = T0;
            bool ok = true;
            if (d_pre != 0) {
                u64 adp = static_cast<u64>(d_pre > 0 ? d_pre : -d_pre);
                ok = pool.ensure_value(adp, tbl) &&
                     (d_pre > 0 ? pool.emit_add(T0, adp) : pool.emit_sub(T0, adp));
                adj = d_pre > 0 ? (T0 + adp) : (T0 - adp);
            }
            if (ok && pool.ensure_value(q, tbl) && pool.emit_div(adj, q)) {
                u64 h = adj / q;
                if (pool.emit_scaled(h, p, tbl)) {
                    u64 mid = h * p;
                    if (e.r == 0) return pool.has(Tdst);
                    u64 ar = static_cast<u64>(e.r > 0 ? e.r : -e.r);
                    if (pool.ensure_value(ar, tbl)) {
                        if (e.r > 0) pool.emit_add(mid, ar);
                        else pool.emit_sub(mid, ar);
                    }
                }
            }
        }
    } else if (e.kind == HyperEdgeKind::UnaryGcd) {
        u64 T0 = targets[static_cast<size_t>(e.srcs[0])];
        u64 g = static_cast<u64>(e.a);
        u64 k = static_cast<u64>(e.b);
        if (pool.has(T0) && pool.ensure_value(g, tbl) && pool.emit_scaled(g, k, tbl)) {
            u64 delta = g * k;
            if (e.r > 0) pool.emit_add(T0, delta);
            else pool.emit_sub(T0, delta);
        }
    } else if (e.kind == HyperEdgeKind::BinaryLLL) {
        u64 T0 = targets[static_cast<size_t>(e.srcs[0])];
        u64 T1 = targets[static_cast<size_t>(e.srcs[1])];
        emit_binary_lll_edge(pool, tbl, T0, T1, Tdst, e.a, e.b, e.d, e.r);
    } else if (e.kind == HyperEdgeKind::BinaryProd) {
        u64 T0 = targets[static_cast<size_t>(e.srcs[0])];
        u64 T1 = (e.n_srcs >= 2) ? targets[static_cast<size_t>(e.srcs[1])] : T0;
        u64 q = static_cast<u64>(e.a);
        if (pool.has(T0) && pool.has(T1) && pool.emit_mul(T0, T1)) {
            u64 prod = T0 * T1;
            if (pool.emit_scaled(prod, q, tbl)) {
                u64 mid = prod * q;
                if (e.r != 0) {
                    u64 ar = static_cast<u64>(e.r > 0 ? e.r : -e.r);
                    if (pool.ensure_value(ar, tbl)) {
                        if (e.r > 0) pool.emit_add(mid, ar);
                        else pool.emit_sub(mid, ar);
                    }
                }
            }
        }
    } else if (e.kind == HyperEdgeKind::TernaryLLL) {
        u64 T0 = targets[static_cast<size_t>(e.srcs[0])];
        u64 T1 = targets[static_cast<size_t>(e.srcs[1])];
        u64 T2 = targets[static_cast<size_t>(e.srcs[2])];
        emit_ternary_lll_edge(pool, tbl, T0, T1, T2, Tdst, e.a, e.b, e.c, e.d, e.r);
    }

    if (!pool.has(Tdst)) {
        pool.ensure_value(Tdst, tbl);
    }
    return pool.has(Tdst);
}

// ============================================================================
// 6. Low-Rank Hidden-Generator Basis Recovery (H_1..H_r, rank 2..4) via LLL
// ============================================================================

struct HiddenGenResult {
    bool found = false;
    std::vector<u64> generators;
    int explained_targets = 0;
    double est_savings = 0.0;
};

// Discover rank-r (r = 2..3) hidden generators H_1..H_r via pairwise CF/GCD/square-root
// candidates + LLL CVP projection, then synthesize simultaneous linear combinations!
inline HiddenGenResult solve_hidden_generators_lll(ValuePool& pool,
                                                   const SmallCostTable& tbl,
                                                   const std::vector<u64>& targets,
                                                   const std::vector<u64>& candidate_hubs,
                                                   int max_rank = 3,
                                                   double budget_ms = 200.0) {
    HiddenGenResult res;
    if (targets.size() < 4 || candidate_hubs.size() < 2) return res;
    auto t0 = std::chrono::steady_clock::now();
    auto elapsed_ms = [&]() -> double {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    };

    const u64 limit = pool.limit;
    const size_t nH = std::min<size_t>(candidate_hubs.size(), 14);
    const size_t nT = targets.size();

    // Score a candidate generator tuple G = {H_0, ..., H_{r-1}} using exact 2D/3D LLL CVP per target!
    struct TargetCombo {
        bool covered = false;
        std::array<i64, 3> c{};
        i64 r = 0;
        double savings = 0.0;
    };

    auto eval_basis = [&](const std::vector<u64>& G, std::vector<TargetCombo>& out_combos) -> double {
        const size_t r = G.size();
        out_combos.assign(nT, TargetCombo{});
        double total_sav = 0.0;
        // Build cost of generators
        double gen_cost = 0.0;
        for (u64 h : G) gen_cost += pool.has(h) ? 0.0 : (1.5 + 0.55 * static_cast<double>(bit_len(h)));

        for (size_t ti = 0; ti < nT; ++ti) {
            u64 T = targets[ti];
            if (pool.has(T)) continue;
            double dir_c = 1.5 + 0.72 * static_cast<double>(bit_len(T));

            // Use (r+1)x(r+2) LLL lattice to find small coeffs c_0..c_{r-1} with T = sum c_j H_j + rem
            std::vector<std::vector<i128>> B(r + 1, std::vector<i128>(r + 2, 0));
            constexpr i128 Cw = 64;
            constexpr i128 Tw = 4096; // force coefficient of T to be +-1!
            for (size_t j = 0; j < r; ++j) {
                B[j][0] = static_cast<i128>(G[j]);
                B[j][j + 1] = Cw;
            }
            B[r][0] = static_cast<i128>(T);
            B[r][r + 1] = Tw;
            lll_reduce(B, 0.99L, 120);

            double best_c = dir_c;
            TargetCombo best_tc;
            for (size_t row = 0; row <= r; ++row) {
                if (B[row][r + 1] != Tw && B[row][r + 1] != -Tw) continue;
                i64 sgn = (B[row][r + 1] > 0) ? 1 : -1;
                // sgn * T + sum c_j H_j = res  =>  T = sum (-sgn * c_j) H_j + sgn * res
                std::array<i64, 3> cc{};
                bool ok = true;
                int nnz = 0;
                for (size_t j = 0; j < r; ++j) {
                    if (B[row][j + 1] % Cw != 0) { ok = false; break; }
                    i128 cj = -(static_cast<i128>(sgn) * (B[row][j + 1] / Cw));
                    if (cj > 32 || cj < -32) { ok = false; break; }
                    cc[j] = static_cast<i64>(cj);
                    if (cc[j] != 0) ++nnz;
                }
                if (!ok || nnz == 0) continue;
                i128 approx = 0;
                for (size_t j = 0; j < r; ++j) approx += static_cast<i128>(cc[j]) * static_cast<i128>(G[j]);
                i128 rem128 = static_cast<i128>(T) - approx;
                i128 arem = rem128 >= 0 ? rem128 : -rem128;
                if (arem > 65536) continue;
                i64 rem = static_cast<i64>(rem128);

                double c_est = 0.0;
                bool feas = true;
                if (nnz == 1) {
                    size_t j0 = (cc[0] != 0) ? 0 : ((cc[1] != 0) ? 1 : 2);
                    if (cc[j0] <= 0) { feas = false; }
                    else {
                        u64 prod = 0;
                        if (!safe_mul(G[j0], static_cast<u64>(cc[j0]), limit, prod)) feas = false;
                        else c_est = (cc[j0] == 1 ? 0.0 : (1.0 + 0.7 * tbl.est_cost(static_cast<u64>(cc[j0])))) +
                                     (rem == 0 ? 0.0 : (1.0 + 0.8 * tbl.est_cost(static_cast<u64>(arem))));
                    }
                } else if (nnz == 2) {
                    size_t j0 = 0, j1 = 1;
                    if (cc[0] == 0) { j0 = 1; j1 = 2; }
                    else if (cc[1] == 0) { j0 = 0; j1 = 2; }
                    feas = check_binary_lll_feasible(G[j0], G[j1], T, cc[j0], cc[j1], 1, rem,
                                                     limit, tbl, pool, c_est);
                } else if (nnz == 3 && r == 3) {
                    feas = check_ternary_lll_feasible(G[0], G[1], G[2], T, cc[0], cc[1], cc[2], 1, rem,
                                                      limit, tbl, pool, c_est);
                } else {
                    feas = false;
                }
                if (feas && c_est + 1.5 < best_c) {
                    best_c = c_est;
                    best_tc.covered = true;
                    best_tc.c = cc;
                    best_tc.r = rem;
                    best_tc.savings = dir_c - c_est;
                }
            }
            if (best_tc.covered) {
                out_combos[ti] = best_tc;
                total_sav += best_tc.savings;
            }
        }
        return total_sav - gen_cost;
    };

    double best_net = 3.0;
    std::vector<u64> best_G;
    std::vector<TargetCombo> best_combos;
    std::vector<TargetCombo> tmp_combos;

    // Test rank-2 pairs from top candidate hubs
    for (size_t i = 0; i < nH && elapsed_ms() < budget_ms * 0.65; ++i) {
        for (size_t j = i + 1; j < nH && elapsed_ms() < budget_ms * 0.65; ++j) {
            // Skip near-multiples
            u64 hi = candidate_hubs[i], hj = candidate_hubs[j];
            if (hi > hj) std::swap(hi, hj);
            if (hj % hi == 0ULL && hj / hi <= 16ULL) continue;
            std::vector<u64> G{hi, hj};
            double net = eval_basis(G, tmp_combos);
            if (net > best_net) {
                best_net = net;
                best_G = G;
                best_combos = tmp_combos;
            }
        }
    }

    // Try greedy extension to rank-3 (if max_rank >= 3 and we found a strong rank-2 basis!)
    if (max_rank >= 3 && best_G.size() == 2 && elapsed_ms() < budget_ms * 0.90) {
        for (size_t k = 0; k < nH && elapsed_ms() < budget_ms * 0.90; ++k) {
            u64 hk = candidate_hubs[k];
            if (hk == best_G[0] || hk == best_G[1]) continue;
            std::vector<u64> G3{best_G[0], best_G[1], hk};
            double net = eval_basis(G3, tmp_combos);
            if (net > best_net + 2.0) {
                best_net = net;
                best_G = G3;
                best_combos = tmp_combos;
            }
        }
    }

    if (best_G.empty()) return res;

    // Emit chosen generators (preserve index order matching best_combos[ti].c!)
    for (u64 h : best_G) pool.ensure_value(h, tbl);

    // Emit all covered targets, sharing scaled generator multiples c*H_j automatically via ValuePool!
    int explained = 0;
    for (size_t ti = 0; ti < nT; ++ti) {
        if (!best_combos[ti].covered || pool.has(targets[ti])) continue;
        const auto& tc = best_combos[ti];
        u64 T = targets[ti];
        int nnz = (tc.c[0] != 0) + (tc.c[1] != 0) + (tc.c[2] != 0);
        bool ok = false;
        if (nnz == 1) {
            size_t j0 = (tc.c[0] != 0) ? 0 : ((tc.c[1] != 0) ? 1 : 2);
            u64 k = static_cast<u64>(tc.c[j0]);
            if (pool.emit_scaled(best_G[j0], k, tbl)) {
                u64 mid = best_G[j0] * k;
                if (tc.r == 0) ok = pool.has(T);
                else {
                    u64 ar = static_cast<u64>(tc.r > 0 ? tc.r : -tc.r);
                    if (pool.ensure_value(ar, tbl)) {
                        ok = (tc.r > 0) ? pool.emit_add(mid, ar) : pool.emit_sub(mid, ar);
                    }
                }
            }
        } else if (nnz == 2) {
            size_t j0 = 0, j1 = 1;
            if (tc.c[0] == 0) { j0 = 1; j1 = 2; }
            else if (tc.c[1] == 0) { j0 = 0; j1 = 2; }
            ok = emit_binary_lll_edge(pool, tbl, best_G[j0], best_G[j1], T,
                                      tc.c[j0], tc.c[j1], 1, tc.r);
        } else if (nnz == 3 && best_G.size() == 3) {
            ok = emit_ternary_lll_edge(pool, tbl, best_G[0], best_G[1], best_G[2], T,
                                       tc.c[0], tc.c[1], tc.c[2], 1, tc.r);
        }
        if (ok && pool.has(T)) ++explained;
    }

    res.found = (explained >= 2);
    res.generators = std::move(best_G);
    res.explained_targets = explained;
    res.est_savings = best_net;
    return res;
}

// ============================================================================
// 7. Full Module B Entry Point: LLL Relations + Arborescence/Beam Hyper-DAG
// ============================================================================

struct LllDagResult {
    bool ok = false;
    int binary_lll_used = 0;
    int ternary_lll_used = 0;
    int exact_div_edges_used = 0;
    int unary_edges_used = 0;
    bool used_beam_hyperdag = false;
};

inline LllDagResult solve_lll_target_dag(ValuePool& pool,
                                         const SmallCostTable& tbl,
                                         const std::vector<u64>& targets,
                                         int max_coeff = 64,
                                         int beam_width = 16,
                                         double budget_ms = 350.0) {
    LllDagResult res;
    const int nT = static_cast<int>(targets.size());
    if (nT == 0) { res.ok = true; return res; }

    auto edges = discover_target_hyperedges_lll(targets, pool.limit, tbl, pool, max_coeff, budget_ms * 0.65);

    // 1) Exact Chu-Liu / Edmonds Arborescence (1-parent optimal tree)
    auto [edm_topo, edm_eidx] = solve_edmonds_arborescence(nT, edges);
    double edm_cost = 0.0;
    for (int dst : edm_topo) {
        int ei = edm_eidx[static_cast<size_t>(dst)];
        if (ei >= 0) edm_cost += edges[static_cast<size_t>(ei)].cost;
    }

    // 2) Beam Search Acyclic Hyper-DAG (unlocks 2-parent and 3-parent LLL hyperedges!)
    double beam_cost = 1e18;
    std::vector<std::pair<int, int>> beam_plan;
    if (nT <= 64) {
        auto bp = solve_beam_hyperdag(nT, edges, beam_width);
        beam_cost = bp.first;
        beam_plan = std::move(bp.second);
    }

    std::vector<std::pair<int, int>> chosen_plan;
    if (!beam_plan.empty() && static_cast<int>(beam_plan.size()) == nT && beam_cost <= edm_cost + 1e-6) {
        chosen_plan = std::move(beam_plan);
        res.used_beam_hyperdag = true;
    } else {
        for (int dst : edm_topo) {
            chosen_plan.emplace_back(dst, edm_eidx[static_cast<size_t>(dst)]);
        }
        res.used_beam_hyperdag = false;
    }

    for (const auto& [dst, ei] : chosen_plan) {
        u64 Tdst = targets[static_cast<size_t>(dst)];
        if (pool.has(Tdst)) continue;
        if (ei >= 0) {
            const auto& e = edges[static_cast<size_t>(ei)];
            emit_target_hyperedge(pool, tbl, targets, e);
            if (e.kind == HyperEdgeKind::BinaryLLL) {
                res.binary_lll_used++;
                if (e.d > 1) res.exact_div_edges_used++;
            } else if (e.kind == HyperEdgeKind::TernaryLLL) {
                res.ternary_lll_used++;
                if (e.d > 1) res.exact_div_edges_used++;
            } else if (e.kind == HyperEdgeKind::UnaryRatDiv) {
                res.unary_edges_used++;
                res.exact_div_edges_used++;
            } else if (e.n_srcs >= 1) {
                res.unary_edges_used++;
            }
        } else {
            pool.ensure_value(Tdst, tbl);
        }
    }

    res.ok = true;
    for (u64 T : targets) {
        if (!pool.has(T)) { res.ok = false; break; }
    }
    return res;
}

// ============================================================================
// 8. Free-Pool-Anchored LLL Hyper-DAG (Anchors from cone_keep at 0-op cost!)
// ============================================================================
// Negative source indices `-(anchor_idx + 1)` denote FREE already-built values
// in `anchors` (always ready in Beam Hyper-DAG and root-sourced in Edmonds!).

inline std::vector<TargetHyperEdge> discover_anchored_hyperedges_lll(
    const std::vector<u64>& anchors,
    const std::vector<u64>& targets,
    u64 limit,
    const SmallCostTable& tbl,
    const ValuePool& pool,
    int max_coeff = 48,
    double budget_ms = 220.0) {
    auto t0 = std::chrono::steady_clock::now();
    auto elapsed_ms = [&]() -> double {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    };

    // Start with all target-to-target edges from Module B
    auto edges = discover_target_hyperedges_lll(targets, limit, tbl, pool, max_coeff, budget_ms * 0.45);
    const int nT = static_cast<int>(targets.size());
    const int nA = static_cast<int>(anchors.size());
    if (nT == 0 || nA == 0) return edges;

    auto anchor_code = [](int ai) noexcept -> int { return -(ai + 1); };

    // 1. Unary edges from FREE anchors -> targets (Affine, Exact-Div, GCD, Direct)
    for (int ai = 0; ai < nA && elapsed_ms() < budget_ms * 0.65; ++ai) {
        u64 U = anchors[static_cast<size_t>(ai)];
        if (U < 4ULL) continue;
        for (int j = 0; j < nT; ++j) {
            u64 Tj = targets[static_cast<size_t>(j)];
            if (U == Tj) continue;

            // Unary Affine: Tj = q * U + r
            u64 q = 0;
            i64 r = 0;
            signed_divmod_safe(Tj, U, limit, q, r);
            if (q >= 1ULL && q <= 65536ULL) {
                u64 ar = static_cast<u64>(r >= 0 ? r : -r);
                if (ar <= 65536ULL || ar * 16ULL < Tj) {
                    double c = (q == 1ULL ? 0.0 : (1.0 + (pool.has(q) ? 0.0 : static_cast<double>(tbl.est_cost(q))))) +
                               (ar == 0ULL ? 0.0 : (1.0 + (pool.has(ar) ? 0.0 : static_cast<double>(tbl.est_cost(ar)))));
                    if (c < 0.72 * static_cast<double>(bit_len(Tj))) {
                        TargetHyperEdge e;
                        e.dst = j;
                        e.srcs[0] = anchor_code(ai);
                        e.n_srcs = 1;
                        e.kind = HyperEdgeKind::UnaryAffine;
                        e.a = static_cast<i64>(q);
                        e.r = r;
                        e.cost = c;
                        edges.push_back(e);
                    }
                }
            }

            // Unary Exact-Div: Tj = p * ((U + d_pre) / q) + r  (q in 2..36)
            if (U >= 16ULL) {
                for (u64 dq = 2ULL; dq <= 36ULL; ++dq) {
                    if (U < dq * 4ULL) break;
                    u64 rem_q = U % dq;
                    i64 d_pre = (rem_q == 0ULL) ? 0
                                : ((rem_q <= dq / 2ULL) ? -static_cast<i64>(rem_q)
                                                        : static_cast<i64>(dq - rem_q));
                    if (d_pre > 0 && static_cast<u128>(U) + static_cast<u64>(d_pre) > static_cast<u128>(limit)) {
                        d_pre = -static_cast<i64>(rem_q);
                    }
                    if (d_pre < 0 && U <= static_cast<u64>(-d_pre)) continue;
                    u64 U_adj = (d_pre >= 0) ? (U + static_cast<u64>(d_pre)) : (U - static_cast<u64>(-d_pre));
                    u64 base_h = U_adj / dq;
                    if (base_h < 4ULL) continue;
                    u64 p = 0;
                    i64 r2 = 0;
                    signed_divmod_safe(Tj, base_h, limit, p, r2);
                    if (p == 0ULL || p > 128ULL) continue;
                    if (p > 1ULL && std::gcd(p, dq) > 1ULL) continue;
                    u64 ar2 = static_cast<u64>(r2 >= 0 ? r2 : -r2);
                    if (ar2 > 4096ULL && ar2 * 64ULL >= Tj) continue;
                    u64 adp = static_cast<u64>(d_pre >= 0 ? d_pre : -d_pre);
                    double c = (adp == 0ULL ? 0.0 : (1.0 + (pool.has(adp) ? 0.0 : 0.7 * tbl.est_cost(adp)))) +
                               1.0 + (pool.has(dq) ? 0.0 : 0.7 * tbl.est_cost(dq)) +
                               (p == 1ULL ? 0.0 : (1.0 + (pool.has(p) ? 0.0 : 0.7 * tbl.est_cost(p)))) +
                               (ar2 == 0ULL ? 0.0 : (1.0 + (pool.has(ar2) ? 0.0 : 0.8 * tbl.est_cost(ar2))));
                    if (c < 0.65 * static_cast<double>(bit_len(Tj))) {
                        TargetHyperEdge e;
                        e.dst = j;
                        e.srcs[0] = anchor_code(ai);
                        e.n_srcs = 1;
                        e.kind = HyperEdgeKind::UnaryRatDiv;
                        e.a = static_cast<i64>(p);
                        e.b = d_pre;
                        e.d = static_cast<i64>(dq);
                        e.r = r2;
                        e.cost = c;
                        edges.push_back(e);
                    }
                }
            }

            // Unary GCD shortcut from anchor
            u64 g = std::gcd(U, Tj);
            if (g >= 8ULL) {
                u64 diff = uabs_diff(U, Tj);
                u64 k = diff / g;
                if (k >= 1ULL && k <= 4096ULL) {
                    double c = (pool.has(g) ? 0.0 : static_cast<double>(tbl.est_cost(g))) +
                               (k == 1ULL ? 1.0 : (2.0 + (pool.has(k) ? 0.0 : static_cast<double>(tbl.est_cost(k)))));
                    if (c < 0.65 * static_cast<double>(bit_len(Tj))) {
                        TargetHyperEdge e;
                        e.dst = j;
                        e.srcs[0] = anchor_code(ai);
                        e.n_srcs = 1;
                        e.kind = HyperEdgeKind::UnaryGcd;
                        e.a = static_cast<i64>(g);
                        e.b = static_cast<i64>(k);
                        e.r = (Tj > U) ? 1 : -1;
                        e.cost = c;
                        edges.push_back(e);
                    }
                }
            }
        }
    }

    // 2. Binary Product Hyperedges using FREE anchors: Tj = q * U * V + r (U, V in anchors, or U in anchors & V in targets)
    const int prod_a_lim = std::min(nA, 32);
    for (int ai = 0; ai < prod_a_lim && elapsed_ms() < budget_ms * 0.78; ++ai) {
        u64 U = anchors[static_cast<size_t>(ai)];
        if (U < 4ULL) continue;
        for (int aj = ai; aj < prod_a_lim; ++aj) {
            u64 V = anchors[static_cast<size_t>(aj)];
            u64 prod = 0;
            if (!safe_mul(U, V, limit, prod)) continue;
            for (int k = 0; k < nT; ++k) {
                u64 Tk = targets[static_cast<size_t>(k)];
                u64 q = 0;
                i64 r = 0;
                signed_divmod_safe(Tk, prod, limit, q, r);
                if (q < 1ULL || q > 256ULL) continue;
                u64 ar = static_cast<u64>(r >= 0 ? r : -r);
                if (ar > 4096ULL && ar * 64ULL >= Tk) continue;
                double c = 1.0 +
                           (q == 1ULL ? 0.0 : (1.0 + (pool.has(q) ? 0.0 : 0.75 * tbl.est_cost(q)))) +
                           (ar == 0ULL ? 0.0 : (1.0 + (pool.has(ar) ? 0.0 : 0.8 * tbl.est_cost(ar))));
                if (c < 0.70 * static_cast<double>(bit_len(Tk))) {
                    TargetHyperEdge e;
                    e.dst = k;
                    e.srcs[0] = anchor_code(ai);
                    e.srcs[1] = anchor_code(aj);
                    e.n_srcs = (ai == aj) ? 1 : 2;
                    e.kind = HyperEdgeKind::BinaryProd;
                    e.a = static_cast<i64>(q);
                    e.r = r;
                    e.cost = c;
                    edges.push_back(e);
                }
            }
        }
    }

    // 3. Binary LLL Exact-Div Relations against top log-nearby FREE anchors for each target:
    //    d * T_dst = a * U_0 +/- b * U_1 + r  (both U_0, U_1 free anchors OR U_0 free anchor & U_1 another target!)
    for (int ti = 0; ti < nT && elapsed_ms() < budget_ms; ++ti) {
        u64 T = targets[static_cast<size_t>(ti)];
        double logT = std::log2(static_cast<double>(std::max<u64>(2ULL, T)));
        // Pick up to 10 closest free anchors by log-distance
        std::vector<int> near_a(static_cast<size_t>(nA));
        std::iota(near_a.begin(), near_a.end(), 0);
        std::vector<double> adist(static_cast<size_t>(nA), 0.0);
        for (int ai = 0; ai < nA; ++ai) {
            adist[static_cast<size_t>(ai)] =
                std::abs(std::log2(static_cast<double>(std::max<u64>(2ULL, anchors[static_cast<size_t>(ai)]))) - logT);
        }
        const int take_a = std::min(nA, 10);
        std::partial_sort(near_a.begin(), near_a.begin() + take_a, near_a.end(), [&](int x, int y) {
            if (adist[static_cast<size_t>(x)] != adist[static_cast<size_t>(y)]) {
                return adist[static_cast<size_t>(x)] < adist[static_cast<size_t>(y)];
            }
            return x < y;
        });

        auto test_lll_pair = [&](int src0, u64 v0, int src1, u64 v1) {
            if (v0 < 16ULL || v1 < 16ULL || v0 == v1 || v0 == T || v1 == T) return;
            std::vector<std::vector<i128>> B(3, std::vector<i128>(4, 0));
            constexpr i128 W = static_cast<i128>(1) << 18;
            B[0] = {W * static_cast<i128>(v0), 1, 0, 0};
            B[1] = {W * static_cast<i128>(v1), 0, 1, 0};
            B[2] = {W * static_cast<i128>(T),  0, 0, 1};
            lll_reduce(B, 0.99L, 100);
            for (size_t row = 0; row < 3; ++row) {
                i128 c0 = B[row][1], c1 = B[row][2], c2 = B[row][3];
                if (c2 == 0 || c0 == 0 || c1 == 0) continue;
                i128 ac0 = c0 >= 0 ? c0 : -c0;
                i128 ac1 = c1 >= 0 ? c1 : -c1;
                i128 ac2 = c2 >= 0 ? c2 : -c2;
                if (ac0 > 32 || ac1 > 32 || ac2 > 32) continue;
                i128 res = c0 * static_cast<i128>(v0) +
                           c1 * static_cast<i128>(v1) +
                           c2 * static_cast<i128>(T);
                i128 ares = res >= 0 ? res : -res;
                if (ares > 4096) continue;
                i64 sgn = (c2 > 0) ? 1 : -1;
                i64 d = static_cast<i64>(ac2);
                i64 a = -sgn * static_cast<i64>(c0);
                i64 b = -sgn * static_cast<i64>(c1);
                i64 r = sgn * static_cast<i64>(res);
                double cost = 0.0;
                if (check_binary_lll_feasible(v0, v1, T, a, b, d, r, limit, tbl, pool, cost)) {
                    if (cost < 0.72 * static_cast<double>(bit_len(T))) {
                        TargetHyperEdge e;
                        e.dst = ti;
                        e.srcs[0] = src0;
                        e.srcs[1] = src1;
                        e.n_srcs = 2;
                        e.kind = HyperEdgeKind::BinaryLLL;
                        e.a = a;
                        e.b = b;
                        e.d = d;
                        e.r = r;
                        e.cost = cost;
                        edges.push_back(e);
                    }
                }
            }
        };

        // Anchor + Anchor pairs
        for (int p = 0; p < take_a && elapsed_ms() < budget_ms; ++p) {
            int ai = near_a[static_cast<size_t>(p)];
            for (int q = p + 1; q < std::min(take_a, p + 5); ++q) {
                int aj = near_a[static_cast<size_t>(q)];
                test_lll_pair(anchor_code(ai), anchors[static_cast<size_t>(ai)],
                              anchor_code(aj), anchors[static_cast<size_t>(aj)]);
            }
            // Anchor + another Target pairs (couples cone_keep directly with D(h)!)
            if (p < 4) {
                for (int tj = 0; tj < nT; ++tj) {
                    if (tj == ti) continue;
                    test_lll_pair(anchor_code(ai), anchors[static_cast<size_t>(ai)],
                                  tj, targets[static_cast<size_t>(tj)]);
                }
            }
        }
    }

    return edges;
}

inline LllDagResult solve_lll_target_dag_with_anchors(ValuePool& pool,
                                                      const SmallCostTable& tbl,
                                                      const std::vector<u64>& targets,
                                                      const std::vector<u64>& free_anchors,
                                                      int max_coeff = 48,
                                                      int beam_width = 16,
                                                      double budget_ms = 260.0) {
    if (free_anchors.empty()) {
        return solve_lll_target_dag(pool, tbl, targets, max_coeff, beam_width, budget_ms);
    }
    LllDagResult res;
    const int nT = static_cast<int>(targets.size());
    if (nT == 0) { res.ok = true; return res; }

    auto edges = discover_anchored_hyperedges_lll(free_anchors, targets, pool.limit, tbl, pool,
                                                  max_coeff, budget_ms * 0.72);

    // Beam Hyper-DAG handles negative source indices (anchors are always ready!) cleanly!
    auto [beam_cost, beam_plan] =
        (nT <= 64) ? solve_beam_hyperdag(nT, edges, beam_width)
                   : std::pair<double, std::vector<std::pair<int, int>>>{1e18, {}};
    (void)beam_cost;

    auto resolve_src = [&](int s) -> u64 {
        if (s < 0) return free_anchors[static_cast<size_t>(-s - 1)];
        return targets[static_cast<size_t>(s)];
    };

    std::vector<uint8_t> done(static_cast<size_t>(nT), 0);
    for (const auto& [dst, ei] : beam_plan) {
        u64 Tdst = targets[static_cast<size_t>(dst)];
        if (pool.has(Tdst)) { done[static_cast<size_t>(dst)] = 1; continue; }
        if (ei >= 0) {
            const auto& e = edges[static_cast<size_t>(ei)];
            bool has_anchor_src = false;
            for (int s = 0; s < e.n_srcs; ++s) {
                if (e.srcs[static_cast<size_t>(s)] < 0) has_anchor_src = true;
            }
            if (!has_anchor_src) {
                emit_target_hyperedge(pool, tbl, targets, e);
            } else {
                // Emit using resolved anchor/target values
                if (!pool.try_build_in_2(Tdst)) {
                    if (e.kind == HyperEdgeKind::UnaryAffine) {
                        u64 U = resolve_src(e.srcs[0]);
                        u64 q = static_cast<u64>(e.a);
                        if (pool.has(U) && pool.emit_scaled(U, q, tbl)) {
                            u64 mid = U * q;
                            if (e.r != 0) {
                                u64 ar = static_cast<u64>(e.r > 0 ? e.r : -e.r);
                                if (pool.ensure_value(ar, tbl)) {
                                    if (e.r > 0) pool.emit_add(mid, ar);
                                    else pool.emit_sub(mid, ar);
                                }
                            }
                        }
                    } else if (e.kind == HyperEdgeKind::UnaryRatDiv) {
                        u64 U = resolve_src(e.srcs[0]);
                        u64 p = static_cast<u64>(e.a);
                        i64 d_pre = e.b;
                        u64 q = static_cast<u64>(e.d);
                        if (pool.has(U)) {
                            u64 adj = U;
                            bool ok = true;
                            if (d_pre != 0) {
                                u64 adp = static_cast<u64>(d_pre > 0 ? d_pre : -d_pre);
                                ok = pool.ensure_value(adp, tbl) &&
                                     (d_pre > 0 ? pool.emit_add(U, adp) : pool.emit_sub(U, adp));
                                adj = d_pre > 0 ? (U + adp) : (U - adp);
                            }
                            if (ok && pool.ensure_value(q, tbl) && pool.emit_div(adj, q)) {
                                u64 h = adj / q;
                                if (pool.emit_scaled(h, p, tbl)) {
                                    u64 mid = h * p;
                                    if (e.r != 0) {
                                        u64 ar = static_cast<u64>(e.r > 0 ? e.r : -e.r);
                                        if (pool.ensure_value(ar, tbl)) {
                                            if (e.r > 0) pool.emit_add(mid, ar);
                                            else pool.emit_sub(mid, ar);
                                        }
                                    }
                                }
                            }
                        }
                    } else if (e.kind == HyperEdgeKind::UnaryGcd) {
                        u64 U = resolve_src(e.srcs[0]);
                        u64 g = static_cast<u64>(e.a);
                        u64 k = static_cast<u64>(e.b);
                        if (pool.has(U) && pool.ensure_value(g, tbl) && pool.emit_scaled(g, k, tbl)) {
                            u64 delta = g * k;
                            if (e.r > 0) pool.emit_add(U, delta);
                            else pool.emit_sub(U, delta);
                        }
                    } else if (e.kind == HyperEdgeKind::BinaryLLL) {
                        u64 U0 = resolve_src(e.srcs[0]);
                        u64 U1 = resolve_src(e.srcs[1]);
                        emit_binary_lll_edge(pool, tbl, U0, U1, Tdst, e.a, e.b, e.d, e.r);
                    } else if (e.kind == HyperEdgeKind::BinaryProd) {
                        u64 U0 = resolve_src(e.srcs[0]);
                        u64 U1 = (e.n_srcs >= 2) ? resolve_src(e.srcs[1]) : U0;
                        u64 q = static_cast<u64>(e.a);
                        if (pool.has(U0) && pool.has(U1) && pool.emit_mul(U0, U1)) {
                            u64 prod = U0 * U1;
                            if (pool.emit_scaled(prod, q, tbl)) {
                                u64 mid = prod * q;
                                if (e.r != 0) {
                                    u64 ar = static_cast<u64>(e.r > 0 ? e.r : -e.r);
                                    if (pool.ensure_value(ar, tbl)) {
                                        if (e.r > 0) pool.emit_add(mid, ar);
                                        else pool.emit_sub(mid, ar);
                                    }
                                }
                            }
                        }
                    }
                    if (!pool.has(Tdst)) pool.ensure_value(Tdst, tbl);
                }
            }
            if (e.kind == HyperEdgeKind::BinaryLLL) {
                res.binary_lll_used++;
                if (e.d > 1) res.exact_div_edges_used++;
            } else if (e.kind == HyperEdgeKind::UnaryRatDiv) {
                res.unary_edges_used++;
                res.exact_div_edges_used++;
            } else if (e.n_srcs >= 1) {
                res.unary_edges_used++;
            }
        } else {
            pool.ensure_value(Tdst, tbl);
        }
        done[static_cast<size_t>(dst)] = pool.has(Tdst) ? 1 : 0;
    }

    for (int i = 0; i < nT; ++i) {
        if (!pool.has(targets[static_cast<size_t>(i)])) {
            pool.ensure_value(targets[static_cast<size_t>(i)], tbl);
        }
    }
    res.used_beam_hyperdag = true;
    res.ok = true;
    for (u64 T : targets) {
        if (!pool.has(T)) { res.ok = false; break; }
    }
    return res;
}

}  // namespace struct_v6
