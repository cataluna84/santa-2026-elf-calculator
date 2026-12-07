#pragma once

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <unordered_set>
#include <vector>

#include "gpu_d2_oracle.cuh"

namespace d2_engine {

namespace nt {

__extension__ using u128 = unsigned __int128;

inline uint64_t mul_mod64(uint64_t a, uint64_t b, uint64_t m) {
    return static_cast<uint64_t>((static_cast<u128>(a) * static_cast<u128>(b)) % m);
}

inline uint64_t pow_mod64(uint64_t a, uint64_t e, uint64_t m) {
    uint64_t r = 1ULL;
    a %= m;
    while (e > 0ULL) {
        if (e & 1ULL) r = mul_mod64(r, a, m);
        a = mul_mod64(a, a, m);
        e >>= 1;
    }
    return r;
}

inline bool is_prime64(uint64_t n) {
    if (n < 2ULL) return false;
    static constexpr uint64_t kSmallPrimes[] = {2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37};
    for (uint64_t p : kSmallPrimes) {
        if (n == p) return true;
        if ((n % p) == 0ULL) return false;
    }
    if (n < 1681ULL) return true;  // 41 * 41
    uint64_t d = n - 1ULL;
    int s = 0;
    while ((d & 1ULL) == 0ULL) {
        d >>= 1;
        ++s;
    }
    // Deterministic Miller-Rabin bases for all 64-bit unsigned integers
    static constexpr uint64_t kBases[] = {
        2ULL, 325ULL, 9375ULL, 28178ULL, 450775ULL, 9780504ULL, 1795265022ULL};
    for (uint64_t a : kBases) {
        if (a % n == 0ULL) continue;
        uint64_t x = pow_mod64(a, d, n);
        if (x == 1ULL || x == n - 1ULL) continue;
        bool composite = true;
        for (int r = 1; r < s; ++r) {
            x = mul_mod64(x, x, n);
            if (x == n - 1ULL) {
                composite = false;
                break;
            }
        }
        if (composite) return false;
    }
    return true;
}

inline uint64_t brent_rho(uint64_t n, int max_iters) {
    if ((n & 1ULL) == 0ULL) return 2ULL;
    if ((n % 3ULL) == 0ULL) return 3ULL;
    uint64_t c = 1ULL;
    int total_steps = 0;
    for (int attempt = 0; attempt < 6 && total_steps < max_iters; ++attempt) {
        uint64_t y = (2ULL + static_cast<uint64_t>(attempt) * 7ULL) % n;
        if (y == 0ULL) y = 2ULL;
        constexpr uint64_t m = 64ULL;
        uint64_t g = 1ULL;
        uint64_t r = 1ULL;
        uint64_t q = 1ULL;
        uint64_t x = y, ys = y;
        auto f = [n, c](uint64_t v) {
            uint64_t t = mul_mod64(v, v, n) + c;
            return (t >= n) ? (t - n) : t;
        };

        while (g == 1ULL && total_steps < max_iters) {
            x = y;
            for (uint64_t i = 0; i < r; ++i) y = f(y);
            uint64_t k = 0ULL;
            while (k < r && g == 1ULL && total_steps < max_iters) {
                ys = y;
                uint64_t lim = std::min(m, r - k);
                for (uint64_t i = 0; i < lim; ++i) {
                    y = f(y);
                    uint64_t diff = (x > y) ? (x - y) : (y - x);
                    q = mul_mod64(q, diff, n);
                }
                g = std::gcd(q, n);
                k += m;
                total_steps += static_cast<int>(lim);
            }
            r <<= 1;
        }
        if (g == n) {
            int guard = 0;
            do {
                ys = f(ys);
                uint64_t diff = (x > ys) ? (x - ys) : (ys - x);
                g = std::gcd(diff, n);
                ++total_steps;
            } while (g == 1ULL && total_steps < max_iters && ++guard < 256);
        }
        if (g > 1ULL && g < n) return g;
        c += 2ULL;
    }
    return 0ULL;  // budget exceeded
}

inline void factor_recursive(uint64_t n, int rho_budget, std::vector<uint64_t>& primes, int depth = 0) {
    if (n <= 1ULL) return;
    if (depth >= 24 || is_prime64(n)) {
        primes.push_back(n);
        return;
    }
    uint64_t d = brent_rho(n, rho_budget);
    if (d == 0ULL || d == n) {
        // Unfactored composite cofactor: keep it so partial divisor combos still work!
        primes.push_back(n);
        return;
    }
    factor_recursive(d, rho_budget, primes, depth + 1);
    factor_recursive(n / d, rho_budget, primes, depth + 1);
}

inline void factor_bounded(
    uint64_t n,
    int rho_budget,
    std::vector<std::pair<uint64_t, int>>& prime_powers) {
    prime_powers.clear();
    if (n <= 1ULL) return;

    // Fast trial division by first 100 primes (up to 541)
    static constexpr uint32_t kTrialPrimes[] = {
        2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71,
        73, 79, 83, 89, 97, 101, 103, 107, 109, 113, 127, 131, 137, 139, 149, 151,
        157, 163, 167, 173, 179, 181, 191, 193, 197, 199, 211, 223, 227, 229, 233,
        239, 241, 251, 257, 263, 269, 271, 277, 281, 283, 293, 307, 311, 313, 317,
        331, 337, 347, 349, 353, 359, 367, 373, 379, 383, 389, 397, 401, 409, 419,
        421, 431, 433, 439, 443, 449, 457, 461, 463, 467, 479, 487, 491, 499, 503,
        509, 521, 523, 541
    };
    for (uint32_t p : kTrialPrimes) {
        if (static_cast<uint64_t>(p) * p > n) break;
        if ((n % p) == 0ULL) {
            int e = 0;
            while ((n % p) == 0ULL) {
                n /= p;
                ++e;
            }
            prime_powers.push_back({p, e});
        }
    }
    if (n <= 1ULL) return;
    if (n < 547ULL * 547ULL) {
        prime_powers.push_back({n, 1});
        return;
    }

    std::vector<uint64_t> rest;
    rest.reserve(16);
    factor_recursive(n, rho_budget, rest, 0);
    std::sort(rest.begin(), rest.end());
    for (size_t i = 0; i < rest.size(); ) {
        size_t j = i + 1;
        while (j < rest.size() && rest[j] == rest[i]) ++j;
        prime_powers.push_back({rest[i], static_cast<int>(j - i)});
        i = j;
    }
}

// Collect BALANCED divisor pairs (A, B) with 2 <= A <= B, A * B == Y.
// v6 fix: generate up to 2048 divisors and explicitly prioritize balanced pairs (largest A <= sqrt(Y))
// PLUS smallest A (which often hit K or S1 in 4-5 ops!) instead of arbitrary prime-generation order!
inline void collect_divisor_pairs_for_goal(
    uint64_t Y,
    uint32_t ref_idx,
    uint8_t goal_kind,
    int rho_budget,
    int max_pairs,
    std::vector<DivisorPairQuery>& out) {
    if (Y < 4ULL || max_pairs <= 0) return;
    std::vector<std::pair<uint64_t, int>> pp;
    factor_bounded(Y, rho_budget, pp);
    if (pp.empty()) return;
    if (pp.size() == 1 && pp[0].second == 1) return;  // prime or unfactored

    // Sort prime factors largest-first so even if capped at 2048 divisors, large/balanced factors are included!
    std::sort(pp.begin(), pp.end(), [](const auto& a, const auto& b) {
        return a.first > b.first;
    });

    const uint64_t sqY = isqrt64(Y);
    std::vector<uint64_t> divs;
    divs.reserve(512);
    divs.push_back(1ULL);
    constexpr size_t kMaxRawDivs = 2048;

    for (const auto& [p, e] : pp) {
        const size_t cur_sz = divs.size();
        uint64_t mult = 1ULL;
        for (int k = 1; k <= e; ++k) {
            if (mult > Y / p) break;
            mult *= p;
            for (size_t i = 0; i < cur_sz; ++i) {
                if (divs[i] > sqY / mult && divs[i] > Y / mult) continue;
                uint64_t cand = divs[i] * mult;
                if (cand <= sqY) {
                    if (divs.size() >= kMaxRawDivs) break;
                    divs.push_back(cand);
                }
            }
            if (divs.size() >= kMaxRawDivs) break;
        }
        if (divs.size() >= kMaxRawDivs) break;
    }

    // Collect unique divisors a in [2, sqrt(Y)]
    std::sort(divs.begin(), divs.end());
    divs.erase(std::unique(divs.begin(), divs.end()), divs.end());
    size_t start_i = 0;
    while (start_i < divs.size() && divs[start_i] <= 1ULL) ++start_i;
    const size_t n_valid = divs.size() - start_i;
    if (n_valid == 0) return;

    if (static_cast<int>(n_valid) <= max_pairs) {
        for (size_t i = start_i; i < divs.size(); ++i) {
            uint64_t a = divs[i];
            uint64_t b = Y / a;
            if (a > b) continue;
            out.push_back(DivisorPairQuery{a, b, Y, ref_idx, goal_kind, {0, 0, 0}});
        }
        return;
    }

    // Keep top 75% most BALANCED pairs (largest a <= sqrt(Y), closest to sqrt(Y))
    // + top 25% SMALLEST-a pairs (most likely to hit K / S1 directly for 4-5 op builds!)
    const int bal_quota = std::max(1, (max_pairs * 3) / 4);
    const int small_quota = max_pairs - bal_quota;
    for (int i = 0; i < small_quota && start_i + static_cast<size_t>(i) < divs.size(); ++i) {
        uint64_t a = divs[start_i + static_cast<size_t>(i)];
        uint64_t b = Y / a;
        if (a <= b) out.push_back(DivisorPairQuery{a, b, Y, ref_idx, goal_kind, {0, 0, 0}});
    }
    const size_t bal_start = std::max(start_i + static_cast<size_t>(small_quota),
                                      divs.size() - static_cast<size_t>(bal_quota));
    for (size_t i = bal_start; i < divs.size(); ++i) {
        uint64_t a = divs[i];
        uint64_t b = Y / a;
        if (a <= b) out.push_back(DivisorPairQuery{a, b, Y, ref_idx, goal_kind, {0, 0, 0}});
    }
}

// v6 GPU Shifted Pollard-Rho Probe query builder:
// Factors:
//   1. Exact X = A * B (5-op D2*D2, 4-op S1*D2, 3-op K*D2)
//   2. d * X = A * B <= value_limit for small d in K (ceiling-safe exact div)
//   3. |X +- k| = A * B for ALL k in K (prioritizing k closest to X -> tiny |X-k|! and small k!)
//   4. When max_ops >= 7 and S1 is provided: |X +- s| = A * B for closest s in S1 around X
//      (40-48b differences factor in microseconds!) + small s in S1!
// Bounded strictly by `time_budget_ms` so it fits completely inside GPU build_d2 overlap!
inline std::vector<DivisorPairQuery> build_shifted_factor_queries(
    uint64_t X,
    const std::vector<uint64_t>& K_sorted,
    const std::vector<S1Entry>* S1_sorted,
    uint64_t value_limit,
    int max_ops,
    double time_budget_ms = 6.0,
    size_t max_total_queries = 96000) {
    using Clock = std::chrono::steady_clock;
    const auto t0 = Clock::now();
    auto elapsed_ms = [&]() -> double {
        return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    };

    std::vector<DivisorPairQuery> out;
    out.reserve(std::min<size_t>(max_total_queries, 16384));
    if (X < 4ULL) return out;

    // 1. Exact X = A * B (generous rho budget for single target!)
    collect_divisor_pairs_for_goal(X, 0U, GOAL_DIRECT, /*rho_budget=*/40000, /*max_pairs=*/512, out);
    if (max_ops < 6 || K_sorted.empty()) return out;

    const int nK = static_cast<int>(K_sorted.size());
    const uint64_t X_mul_lim = value_limit / X;
    constexpr int kShiftRho = 3500;
    constexpr int kShiftPairs = 96;

    // 2. Exact multiples d * X <= L for small d in K (high-ROI on ceil < 0.9 puzzles!)
    for (int j = 0; j < nK && j < 64; ++j) {
        uint64_t k = K_sorted[j];
        if (k < 2ULL) continue;
        if (k > X_mul_lim) break;
        if (out.size() >= max_total_queries || elapsed_ms() >= time_budget_ms) return out;
        collect_divisor_pairs_for_goal(X * k, static_cast<uint32_t>(j), GOAL_X_MUL_K,
                                       kShiftRho, kShiftPairs, out);
    }

    // 3. Shifted |X +- k| = A * B for ALL k in K, ordered so k closest to X (smallest |X-k|!)
    //    and smallest k go first!
    std::vector<int> k_order(nK);
    std::iota(k_order.begin(), k_order.end(), 0);
    std::sort(k_order.begin(), k_order.end(), [&](int a, int b) {
        uint64_t ka = K_sorted[a];
        uint64_t kb = K_sorted[b];
        uint64_t da = (X > ka) ? (X - ka) : (ka - X);
        uint64_t db = (X > kb) ? (X - kb) : (kb - X);
        // Prioritize very close neighbors (|X-k| < X/4), otherwise ascending k
        bool near_a = (da < (X >> 2));
        bool near_b = (db < (X >> 2));
        if (near_a != near_b) return near_a;
        if (near_a) return da < db;
        return ka < kb;
    });

    for (int j : k_order) {
        if (out.size() >= max_total_queries || elapsed_ms() >= time_budget_ms) break;
        uint64_t k = K_sorted[j];
        if (X > k) {
            collect_divisor_pairs_for_goal(X - k, static_cast<uint32_t>(j), GOAL_X_SUB_K,
                                           kShiftRho, kShiftPairs, out);
        } else if (k > X) {
            collect_divisor_pairs_for_goal(k - X, static_cast<uint32_t>(j), GOAL_K_SUB_X,
                                           kShiftRho, kShiftPairs, out);
        }
        if (out.size() >= max_total_queries || elapsed_ms() >= time_budget_ms) break;
        if (X <= value_limit - k) {
            collect_divisor_pairs_for_goal(X + k, static_cast<uint32_t>(j), GOAL_X_ADD_K,
                                           kShiftRho, kShiftPairs, out);
        }
    }

    // 4. When max_ops >= 7 and S1 is available: factor tightest |X - s| around X
    //    (tiny 30-48 bit shifts factor in microseconds and hit 20M GPU D2 at huge rates for 5-7 op wins!)
    if (max_ops >= 7 && S1_sorted != nullptr && !S1_sorted->empty() &&
        out.size() < max_total_queries && elapsed_ms() < time_budget_ms) {
        const auto& S1 = *S1_sorted;
        const int nS1 = static_cast<int>(S1.size());
        auto it = std::lower_bound(S1.begin(), S1.end(), X,
                                   [](const S1Entry& e, uint64_t val) { return e.val < val; });
        const int pos = static_cast<int>(it - S1.begin());
        const int rad = 256;
        const int lo = std::max(0, pos - rad);
        const int hi = std::min(nS1 - 1, pos + rad);

        std::vector<std::pair<uint64_t, int>> s_near;
        s_near.reserve(static_cast<size_t>(hi - lo + 1));
        for (int idx = lo; idx <= hi; ++idx) {
            uint64_t s = S1[idx].val;
            if (s == X) continue;
            uint64_t d = (X > s) ? (X - s) : (s - X);
            s_near.push_back({d, idx});
        }
        std::sort(s_near.begin(), s_near.end());

        constexpr int kS1Rho = 3500;
        constexpr int kS1Pairs = 96;
        for (const auto& [d, idx] : s_near) {
            if (out.size() >= max_total_queries || elapsed_ms() >= time_budget_ms) break;
            uint64_t s = S1[idx].val;
            uint8_t gk = (X > s) ? GOAL_X_SUB_S1 : GOAL_S1_SUB_X;
            collect_divisor_pairs_for_goal(d, static_cast<uint32_t>(idx), gk,
                                           kS1Rho, kS1Pairs, out);
        }

        // Also try smallest 128 S1 values (|X +- s| when small s shifts X into a smooth integer!)
        const int small_lim = std::min(nS1, 128);
        for (int idx = 0; idx < small_lim; ++idx) {
            if (out.size() >= max_total_queries || elapsed_ms() >= time_budget_ms) break;
            uint64_t s = S1[idx].val;
            if (X > s) {
                collect_divisor_pairs_for_goal(X - s, static_cast<uint32_t>(idx), GOAL_X_SUB_S1,
                                               kS1Rho, 48, out);
            }
            if (out.size() >= max_total_queries || elapsed_ms() >= time_budget_ms) break;
            if (X <= value_limit - s) {
                collect_divisor_pairs_for_goal(X + s, static_cast<uint32_t>(idx), GOAL_X_ADD_S1,
                                               kS1Rho, 48, out);
            }
        }
    }

    return out;
}

// Backward-compatible wrapper used by existing callers / unit tests
inline std::vector<DivisorPairQuery> build_divisor_queries(
    uint64_t X,
    const std::vector<uint64_t>& K_sorted,
    uint64_t value_limit,
    int max_ops) {
    return build_shifted_factor_queries(X, K_sorted, nullptr, value_limit, max_ops, 4.0, 65536);
}

}  // namespace nt
}  // namespace d2_engine
