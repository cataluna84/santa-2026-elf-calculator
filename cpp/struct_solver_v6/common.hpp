#pragma once

// Clean-room C++20 core utilities, exact 64/128-bit arithmetic, factorization,
// SmallCostTable, ValuePool, ExecutedDag, multi-order pruning, and reg_sched/verifier bridge
// for StructSolver v6.

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <numeric>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "../include/verifier.hpp"
#include "../scheduler/reg_sched.hpp"

namespace struct_v6 {

using u64 = uint64_t;
using i64 = int64_t;
__extension__ using u128 = unsigned __int128;
__extension__ using i128 = __int128;

// ============================================================================
// Exact Arithmetic, Primality & Bounded Pollard-Rho Factorization
// ============================================================================

inline int bit_len(u64 x) noexcept {
    return x == 0 ? 0 : (64 - std::countl_zero(x));
}

inline u64 uabs_diff(u64 a, u64 b) noexcept {
    return a >= b ? (a - b) : (b - a);
}

inline u64 i128_abs_u64(i128 x) noexcept {
    if (x < 0) return static_cast<u64>(-x);
    return static_cast<u64>(x);
}

inline bool safe_add(u64 a, u64 b, u64 limit, u64& out) noexcept {
    u128 s = static_cast<u128>(a) + static_cast<u128>(b);
    if (s == 0 || s > static_cast<u128>(limit)) return false;
    out = static_cast<u64>(s);
    return true;
}

inline bool safe_sub(u64 a, u64 b, u64 limit, u64& out) noexcept {
    if (a <= b) return false;
    u64 d = a - b;
    if (d == 0 || d > limit) return false;
    out = d;
    return true;
}

inline bool safe_mul(u64 a, u64 b, u64 limit, u64& out) noexcept {
    u128 p = static_cast<u128>(a) * static_cast<u128>(b);
    if (p == 0 || p > static_cast<u128>(limit)) return false;
    out = static_cast<u64>(p);
    return true;
}

inline bool safe_div(u64 a, u64 b, u64 limit, u64& out) noexcept {
    if (b == 0 || (a % b) != 0) return false;
    u64 q = a / b;
    if (q == 0 || q > limit) return false;
    out = q;
    return true;
}

inline bool safe_lcm(u64 a, u64 b, u64 limit, u64& out) noexcept {
    if (a == 0 || b == 0) return false;
    u64 g = std::gcd(a, b);
    return safe_mul(a / g, b, limit, out);
}

// Ceiling-safe signed division: T = q * d + r with q * d <= limit (for q >= 1).
inline void signed_divmod_safe(u64 T, u64 d, u64 limit, u64& q_out, i64& r_out) noexcept {
    if (d == 0) {
        q_out = 0;
        r_out = static_cast<i64>(T);
        return;
    }
    u64 q = T / d;
    u64 rem = T - q * d;
    if (rem > d / 2ULL) {
        u128 prod = static_cast<u128>(q + 1ULL) * static_cast<u128>(d);
        if (prod <= static_cast<u128>(limit)) {
            q_out = q + 1ULL;
            r_out = -static_cast<i64>(d - rem);
            return;
        }
    }
    q_out = q;
    r_out = static_cast<i64>(rem);
}

inline u64 isqrt_u64(u64 n) noexcept {
    if (n == 0) return 0;
    u64 x = static_cast<u64>(std::sqrt(static_cast<long double>(n)));
    while ((x + 1ULL) <= n / (x + 1ULL)) ++x;
    while (x > n / x) --x;
    return x;
}

inline u64 icbrt_u64(u64 n) noexcept {
    if (n == 0) return 0;
    u64 x = static_cast<u64>(std::cbrt(static_cast<long double>(n)));
    auto cube_le = [&](u64 v) noexcept -> bool {
        return static_cast<u128>(v) * v * v <= static_cast<u128>(n);
    };
    while (cube_le(x + 1ULL)) ++x;
    while (x > 0 && !cube_le(x)) --x;
    return x;
}

inline u64 mul_mod(u64 a, u64 b, u64 m) noexcept {
    return static_cast<u64>((static_cast<u128>(a) * static_cast<u128>(b)) % m);
}

inline u64 pow_mod(u64 a, u64 e, u64 m) noexcept {
    u64 r = 1ULL % m;
    a %= m;
    while (e > 0) {
        if (e & 1ULL) r = mul_mod(r, a, m);
        a = mul_mod(a, a, m);
        e >>= 1ULL;
    }
    return r;
}

// Deterministic 64-bit Miller-Rabin (exact for all u64 < 2^64).
inline bool is_prime(u64 n) noexcept {
    if (n < 2ULL) return false;
    static constexpr u64 kSmallPrimes[] = {2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37};
    for (u64 p : kSmallPrimes) {
        if (n == p) return true;
        if (n % p == 0ULL) return false;
    }
    u64 d = n - 1ULL;
    int s = 0;
    while ((d & 1ULL) == 0ULL) {
        d >>= 1ULL;
        ++s;
    }
    static constexpr u64 kWitnesses[] = {
        2ULL, 325ULL, 9375ULL, 28178ULL, 450775ULL, 9780504ULL, 1795265022ULL
    };
    for (u64 a : kWitnesses) {
        if (a % n == 0ULL) continue;
        u64 x = pow_mod(a, d, n);
        if (x == 1ULL || x == n - 1ULL) continue;
        bool composite = true;
        for (int r = 1; r < s; ++r) {
            x = mul_mod(x, x, n);
            if (x == n - 1ULL) {
                composite = false;
                break;
            }
        }
        if (composite) return false;
    }
    return true;
}

inline const std::vector<uint32_t>& small_primes_65k() {
    static const std::vector<uint32_t> primes = []() {
        constexpr int N = 65536;
        std::vector<uint8_t> comp(static_cast<size_t>(N + 1), 0);
        std::vector<uint32_t> out;
        out.reserve(6600);
        for (int i = 2; i <= N; ++i) {
            if (!comp[static_cast<size_t>(i)]) {
                out.push_back(static_cast<uint32_t>(i));
                if (i <= N / i) {
                    for (int j = i * i; j <= N; j += i) {
                        comp[static_cast<size_t>(j)] = 1;
                    }
                }
            }
        }
        return out;
    }();
    return primes;
}

// Bounded Brent's Pollard-Rho (fast, deterministic seeds, bounded work).
inline u64 pollard_rho(u64 n, u64 max_steps = 10000) noexcept {
    if ((n & 1ULL) == 0ULL) return 2ULL;
    if (n % 3ULL == 0ULL) return 3ULL;
    u64 steps = 0;
    for (u64 c = 1; c <= 14 && steps < max_steps; ++c) {
        auto f = [&](u64 x) noexcept -> u64 {
            return (mul_mod(x, x, n) + c) % n;
        };
        u64 y = 2ULL + c, r = 1ULL, q = 1ULL, g = 1ULL, x = y, ys = y;
        constexpr u64 m = 128ULL;
        while (g == 1ULL && steps < max_steps) {
            x = y;
            for (u64 i = 0; i < r; ++i) y = f(y);
            steps += r;
            u64 k = 0;
            while (k < r && g == 1ULL && steps < max_steps) {
                ys = y;
                u64 lim = std::min(m, r - k);
                for (u64 i = 0; i < lim; ++i) {
                    y = f(y);
                    u64 diff = x > y ? (x - y) : (y - x);
                    q = mul_mod(q, diff, n);
                }
                steps += lim;
                g = std::gcd(q, n);
                k += m;
            }
            r <<= 1ULL;
        }
        if (g == n) {
            do {
                ys = f(ys);
                u64 diff = x > ys ? (x - ys) : (ys - x);
                g = std::gcd(diff, n);
                ++steps;
            } while (g == 1ULL && steps < max_steps);
        }
        if (g > 1ULL && g < n) return g;
    }
    return 0ULL;
}

inline void factor_rec(u64 n, std::vector<u64>& out, u64 max_steps = 10000) {
    if (n <= 1ULL) return;
    if (is_prime(n)) {
        out.push_back(n);
        return;
    }
    u64 d = pollard_rho(n, max_steps);
    if (d == 0ULL || d == n) {
        out.push_back(n);
        return;
    }
    factor_rec(d, out, max_steps);
    factor_rec(n / d, out, max_steps);
}

// Fast trial division by primes <= p_max, returning remaining cofactor.
inline u64 trial_factor_bounded(u64 n, u64 p_max, std::vector<std::pair<u64, int>>& out) {
    out.clear();
    if (n <= 1ULL) return n;
    const auto& primes = small_primes_65k();
    for (uint32_t p : primes) {
        if (p > p_max || static_cast<u64>(p) * static_cast<u64>(p) > n) break;
        if (n % p == 0ULL) {
            int e = 0;
            while (n % p == 0ULL) {
                n /= p;
                ++e;
            }
            out.emplace_back(static_cast<u64>(p), e);
        }
    }
    if (n > 1ULL && n <= p_max) {
        out.emplace_back(n, 1);
        return 1ULL;
    }
    return n;
}

// Full exact prime-power factorization (trial up to 1024 + bounded Pollard-Rho).
inline std::vector<std::pair<u64, int>> factorize_full(u64 n, u64 rho_steps = 10000) {
    std::vector<std::pair<u64, int>> res;
    if (n <= 1ULL) return res;
    u64 rem = trial_factor_bounded(n, 1024ULL, res);
    if (rem > 1ULL) {
        std::vector<u64> bigs;
        factor_rec(rem, bigs, rho_steps);
        std::sort(bigs.begin(), bigs.end());
        for (u64 f : bigs) {
            if (!res.empty() && res.back().first == f) {
                res.back().second++;
            } else {
                res.emplace_back(f, 1);
            }
        }
    }
    return res;
}

inline double log2_choose(int n, int k) noexcept {
    if (k <= 0 || k >= n) return 0.0;
    return (std::lgamma(n + 1.0) - std::lgamma(k + 1.0) - std::lgamma(n - k + 1.0)) / std::log(2.0);
}

// ============================================================================
// Precomputed Small-Integer Cost & Chain Table [1..4096]
// ============================================================================

struct SmallCostTable {
    static constexpr int MAX_SMALL = 4096;
    std::array<uint8_t, MAX_SMALL + 1> dist{};
    std::array<uint16_t, MAX_SMALL + 1> pa{};
    std::array<uint16_t, MAX_SMALL + 1> pb{};
    std::array<char, MAX_SMALL + 1> pop{};
    u64 limit = 0;
    bool built = false;

    void build(const std::vector<u64>& starts, u64 value_limit) {
        limit = value_limit;
        dist.fill(255);
        pa.fill(0);
        pb.fill(0);
        pop.fill(0);
        int cap = static_cast<int>(std::min<u64>(MAX_SMALL, value_limit));

        auto push_init = [&](int v, uint8_t d, uint16_t a, uint16_t b, char op) {
            if (v < 1 || v > cap) return;
            if (dist[static_cast<size_t>(v)] > d) {
                dist[static_cast<size_t>(v)] = d;
                pa[static_cast<size_t>(v)] = a;
                pb[static_cast<size_t>(v)] = b;
                pop[static_cast<size_t>(v)] = op;
            }
        };

        for (u64 sv : starts) {
            if (sv >= 1ULL && sv <= static_cast<u64>(cap)) {
                push_init(static_cast<int>(sv), 0, 0, 0, 'S');
            }
        }
        if (!starts.empty() && cap >= 1 && dist[1] > 1) {
            push_init(1, 1, 0, 0, '1');
        }
        for (size_t i = 0; i < starts.size(); ++i) {
            for (size_t j = 0; j < starts.size(); ++j) {
                u64 a = starts[i], b = starts[j];
                if (a > b && a - b <= static_cast<u64>(cap)) {
                    push_init(static_cast<int>(a - b), 1, static_cast<uint16_t>(i), static_cast<uint16_t>(j), 'D');
                }
                if (b > 0 && a % b == 0ULL && a / b <= static_cast<u64>(cap)) {
                    push_init(static_cast<int>(a / b), 1, static_cast<uint16_t>(i), static_cast<uint16_t>(j), 'Q');
                }
            }
        }

        std::vector<int> known;
        known.reserve(static_cast<size_t>(cap + 1));
        for (int v = 1; v <= cap; ++v) {
            if (dist[static_cast<size_t>(v)] <= 1) known.push_back(v);
        }

        auto try_add = [&](int res, int d_new, int a, int b, char op, std::vector<int>& next_layer) {
            if (res < 1 || res > cap) return;
            if (dist[static_cast<size_t>(res)] > d_new) {
                dist[static_cast<size_t>(res)] = static_cast<uint8_t>(d_new);
                pa[static_cast<size_t>(res)] = static_cast<uint16_t>(a);
                pb[static_cast<size_t>(res)] = static_cast<uint16_t>(b);
                pop[static_cast<size_t>(res)] = op;
                next_layer.push_back(res);
            }
        };

        for (int round = 0; round < 5; ++round) {
            std::sort(known.begin(), known.end(), [&](int x, int y) {
                uint8_t dx = dist[static_cast<size_t>(x)];
                uint8_t dy = dist[static_cast<size_t>(y)];
                if (dx != dy) return dx < dy;
                return x < y;
            });
            size_t lim_a = std::min<size_t>(known.size(), 220);
            std::vector<int> next_layer;
            for (size_t i = 0; i < lim_a; ++i) {
                int a = known[i];
                int da = dist[static_cast<size_t>(a)];
                if (da > 4) break;
                for (size_t j = i; j < lim_a; ++j) {
                    int b = known[j];
                    int db = dist[static_cast<size_t>(b)];
                    int d_new = std::max(da, db) + 1;
                    if (d_new > 6) continue;
                    int sum = a + b;
                    if (sum <= cap) try_add(sum, d_new, a, b, '+', next_layer);
                    if (b > a) try_add(b - a, d_new, b, a, '-', next_layer);
                    else if (a > b) try_add(a - b, d_new, a, b, '-', next_layer);
                    if (static_cast<u64>(a) * static_cast<u64>(b) <= static_cast<u64>(cap)) {
                        try_add(a * b, d_new, a, b, '*', next_layer);
                    }
                    if (b >= a && a > 0 && b % a == 0) try_add(b / a, d_new, b, a, '/', next_layer);
                    else if (a > b && b > 0 && a % b == 0) try_add(a / b, d_new, a, b, '/', next_layer);
                }
            }
            if (next_layer.empty()) break;
            for (int v : next_layer) known.push_back(v);
        }
        built = true;
    }

    int est_cost(u64 v) const noexcept {
        if (v == 0ULL) return 0;
        if (v <= static_cast<u64>(MAX_SMALL) && dist[static_cast<size_t>(v)] < 255) {
            return static_cast<int>(dist[static_cast<size_t>(v)]);
        }
        int bl = bit_len(v);
        return std::max(2, bl + std::popcount(v) / 2 - 2);
    }
};

// ============================================================================
// Provenance-Checked ValuePool
// ============================================================================

struct ValuePool {
    std::vector<u64> starts;
    u64 limit = 0;
    std::vector<u64> vals;
    std::unordered_set<u64> vset;

    ValuePool() = default;
    ValuePool(const std::vector<u64>& starting_values, u64 value_limit)
        : starts(starting_values), limit(value_limit) {
        vals.reserve(512);
        vset.reserve(1024);
        for (u64 sv : starts) {
            if (sv >= 1ULL && sv <= limit && vset.insert(sv).second) {
                vals.push_back(sv);
            }
        }
    }

    bool has(u64 v) const noexcept {
        return vset.find(v) != vset.end();
    }

    size_t unique_starts_count() const noexcept {
        std::unordered_set<u64> s(starts.begin(), starts.end());
        return s.size();
    }

    size_t non_start_count() const noexcept {
        size_t us = unique_starts_count();
        return vals.size() >= us ? (vals.size() - us) : 0;
    }

    void add_trusted_seed(u64 v) {
        if (v >= 1ULL && v <= limit && vset.insert(v).second) {
            vals.push_back(v);
        }
    }

    bool ensure_one() {
        if (has(1ULL)) return true;
        if (starts.empty() || limit < 1ULL) return false;
        vset.insert(1ULL);
        vals.push_back(1ULL);
        return true;
    }

    bool emit_add(u64 a, u64 b) {
        u64 r = 0;
        if (!has(a) || !has(b) || !safe_add(a, b, limit, r)) return false;
        if (vset.insert(r).second) vals.push_back(r);
        return true;
    }

    bool emit_sub(u64 a, u64 b) {
        u64 r = 0;
        if (!has(a) || !has(b) || !safe_sub(a, b, limit, r)) return false;
        if (vset.insert(r).second) vals.push_back(r);
        return true;
    }

    bool emit_mul(u64 a, u64 b) {
        u64 r = 0;
        if (!has(a) || !has(b) || !safe_mul(a, b, limit, r)) return false;
        if (vset.insert(r).second) vals.push_back(r);
        return true;
    }

    bool emit_div(u64 a, u64 b) {
        u64 r = 0;
        if (!has(a) || !has(b) || !safe_div(a, b, limit, r)) return false;
        if (vset.insert(r).second) vals.push_back(r);
        return true;
    }

    bool try_build_in_1(u64 v) {
        if (v == 0ULL || v > limit) return false;
        if (has(v)) return true;
        if (v == 1ULL) return ensure_one();
        for (u64 a : vals) {
            if (a < v && has(v - a)) {
                vset.insert(v);
                vals.push_back(v);
                return true;
            }
            if (a > v && has(a - v)) {
                vset.insert(v);
                vals.push_back(v);
                return true;
            }
            if (v % a == 0ULL && has(v / a)) {
                vset.insert(v);
                vals.push_back(v);
                return true;
            }
            u128 prod = static_cast<u128>(v) * static_cast<u128>(a);
            if (prod <= static_cast<u128>(limit) && has(static_cast<u64>(prod))) {
                vset.insert(v);
                vals.push_back(v);
                return true;
            }
        }
        return false;
    }

    // Try building v in at most 2 ops using current pool values (add/sub/mul/exact-div).
    bool try_build_in_2(u64 v) {
        if (try_build_in_1(v)) return true;
        if (v == 0ULL || v > limit) return false;
        const size_t n = std::min<size_t>(vals.size(), 160);
        // Check v = a*b +- c, v = (a +- c)*b, v = (a*b)/c, etc.
        for (size_t i = 0; i < n; ++i) {
            u64 a = vals[i];
            // Try a * b + c = v  =>  c = v - a*b
            for (size_t j = i; j < n; ++j) {
                u64 b = vals[j];
                u64 prod = 0;
                if (safe_mul(a, b, limit, prod)) {
                    if (prod < v && has(v - prod)) {
                        emit_mul(a, b);
                        return emit_add(prod, v - prod);
                    }
                    if (prod > v && has(prod - v)) {
                        emit_mul(a, b);
                        return emit_sub(prod, prod - v);
                    }
                    if (prod % v == 0ULL && has(prod / v)) {
                        emit_mul(a, b);
                        return emit_div(prod, prod / v);
                    }
                }
                u64 sum = 0;
                if (safe_add(a, b, limit, sum)) {
                    if (v % sum == 0ULL && has(v / sum)) {
                        emit_add(a, b);
                        return emit_mul(sum, v / sum);
                    }
                    if (sum > v && sum % v == 0ULL && has(sum / v)) {
                        emit_add(a, b);
                        return emit_div(sum, sum / v);
                    }
                    if (sum < v && has(v - sum)) {
                        emit_add(a, b);
                        return emit_add(sum, v - sum);
                    }
                    if (sum > v && has(sum - v)) {
                        emit_add(a, b);
                        return emit_sub(sum, sum - v);
                    }
                }
                u64 diff = (a > b) ? (a - b) : (b - a);
                if (diff > 0ULL && diff <= limit) {
                    if (v % diff == 0ULL && has(v / diff)) {
                        if (a > b) emit_sub(a, b); else emit_sub(b, a);
                        return emit_mul(diff, v / diff);
                    }
                    if (diff > v && diff % v == 0ULL && has(diff / v)) {
                        if (a > b) emit_sub(a, b); else emit_sub(b, a);
                        return emit_div(diff, diff / v);
                    }
                }
            }
        }
        return false;
    }

    // Emit small value from SmallCostTable recursively.
    bool ensure_small(u64 v, const SmallCostTable& tbl, int depth = 0) {
        if (v == 0ULL || v > limit) return false;
        if (has(v)) return true;
        if (try_build_in_1(v)) return true;
        if (depth > 14) return ensure_binary_chain(v);
        if (v <= static_cast<u64>(SmallCostTable::MAX_SMALL) && tbl.dist[static_cast<size_t>(v)] < 255) {
            char op = tbl.pop[static_cast<size_t>(v)];
            u64 a = tbl.pa[static_cast<size_t>(v)];
            u64 b = tbl.pb[static_cast<size_t>(v)];
            if (op == 'S') return has(v);
            if (op == '1') return ensure_one();
            if (op == 'D') return emit_sub(starts[static_cast<size_t>(a)], starts[static_cast<size_t>(b)]);
            if (op == 'Q') return emit_div(starts[static_cast<size_t>(a)], starts[static_cast<size_t>(b)]);
            if (ensure_small(a, tbl, depth + 1) && ensure_small(b, tbl, depth + 1)) {
                if (op == '+') return emit_add(a, b);
                if (op == '-') return emit_sub(a, b);
                if (op == '*') return emit_mul(a, b);
                if (op == '/') return emit_div(a, b);
            }
        }
        return ensure_binary_chain(v);
    }

    // Ceiling-safe binary double-and-add fallback (always succeeds for any 1 <= v <= limit).
    bool ensure_binary_chain(u64 v) {
        if (v == 0ULL || v > limit) return false;
        if (has(v)) return true;
        if (try_build_in_1(v)) return true;
        if (!ensure_one()) return false;
        if (v == 1ULL) return true;
        int bl = bit_len(v);
        u64 cur = 1ULL;
        for (int b = bl - 2; b >= 0; --b) {
            if (!emit_add(cur, cur)) return false;
            cur <<= 1ULL;
            if ((v >> b) & 1ULL) {
                if (!emit_add(cur, 1ULL)) return false;
                cur += 1ULL;
            }
        }
        return has(v);
    }

    // Smart general value builder: 1-op -> 2-op -> SmallCostTable -> smooth factor -> binary/NAF chain.
    bool ensure_value(u64 v, const SmallCostTable& tbl, int depth = 0) {
        if (v == 0ULL || v > limit) return false;
        if (has(v)) return true;
        if (try_build_in_1(v)) return true;
        if (depth <= 1 && try_build_in_2(v)) return true;
        if (v <= static_cast<u64>(SmallCostTable::MAX_SMALL) && tbl.dist[static_cast<size_t>(v)] < 255) {
            if (ensure_small(v, tbl)) return true;
        }
        if (depth < 4 && v > 16ULL) {
            // Check if v is close to a multiple/quotient of an existing pool value!
            u64 best_base = 0;
            u64 best_q = 0;
            i64 best_r = 0;
            int best_score = bit_len(v) + std::popcount(v) / 2;
            const size_t n = std::min<size_t>(vals.size(), 200);
            for (size_t i = 0; i < n; ++i) {
                u64 base = vals[i];
                if (base < 4ULL || base >= v) continue;
                u64 q = 0;
                i64 r = 0;
                signed_divmod_safe(v, base, limit, q, r);
                if (q == 0ULL) continue;
                u64 ar = static_cast<u64>(r >= 0 ? r : -r);
                int sc = (q == 1ULL ? 0 : (1 + (has(q) ? 0 : tbl.est_cost(q)))) +
                         (ar == 0ULL ? 0 : (1 + (has(ar) ? 0 : tbl.est_cost(ar))));
                if (sc < best_score) {
                    best_score = sc;
                    best_base = base;
                    best_q = q;
                    best_r = r;
                }
            }
            if (best_base > 0ULL && best_score + 1 < bit_len(v)) {
                u64 mid = best_base;
                bool ok = true;
                if (best_q > 1ULL) {
                    ok = ensure_value(best_q, tbl, depth + 1) && emit_mul(best_base, best_q);
                    mid = best_base * best_q;
                }
                if (ok) {
                    if (best_r == 0) return has(v);
                    u64 ar = static_cast<u64>(best_r > 0 ? best_r : -best_r);
                    if (ensure_value(ar, tbl, depth + 1)) {
                        if (best_r > 0) emit_add(mid, ar);
                        else emit_sub(mid, ar);
                        if (has(v)) return true;
                    }
                }
            }
            // Try balanced factorization if v has a non-trivial small factor
            std::vector<std::pair<u64, int>> pf;
            u64 cof = trial_factor_bounded(v, 512ULL, pf);
            if (!pf.empty() && (cof == 1ULL || cof < v / 4ULL)) {
                u64 p1 = 1ULL, p2 = 1ULL;
                // Greedy balanced split
                std::vector<u64> facs;
                for (const auto& [p, e] : pf) {
                    for (int k = 0; k < e; ++k) facs.push_back(p);
                }
                if (cof > 1ULL) facs.push_back(cof);
                std::sort(facs.begin(), facs.end(), std::greater<u64>());
                for (u64 f : facs) {
                    if (p1 <= p2) p1 *= f;
                    else p2 *= f;
                }
                if (p1 > 1ULL && p2 > 1ULL && p1 < v && p2 < v) {
                    if (ensure_value(p1, tbl, depth + 1) && ensure_value(p2, tbl, depth + 1)) {
                        emit_mul(p1, p2);
                        if (has(v)) return true;
                    }
                }
            }
        }
        return ensure_binary_chain(v);
    }

    // Build small positive integer multiplier k * base using addition/subtraction chain or direct mul.
    bool emit_scaled(u64 base, u64 k, const SmallCostTable& tbl) {
        if (k == 0ULL || !has(base)) return false;
        if (k == 1ULL) return true;
        u64 prod = 0;
        if (!safe_mul(base, k, limit, prod)) return false;
        if (has(prod)) return true;
        if (try_build_in_1(prod)) return true;
        if (has(k)) return emit_mul(base, k);
        // For tiny k <= 6 where k isn't in pool, repeated add/double may be cheaper than building k + mul
        if (k == 2ULL) return emit_add(base, base);
        if (k == 3ULL) {
            u64 b2 = 0;
            if (safe_add(base, base, limit, b2)) {
                emit_add(base, base);
                return emit_add(b2, base);
            }
        }
        if (k == 4ULL) {
            u64 b2 = 0;
            if (safe_add(base, base, limit, b2)) {
                emit_add(base, base);
                return emit_add(b2, b2);
            }
        }
        if (ensure_value(k, tbl)) return emit_mul(base, k);
        return false;
    }
};

// ============================================================================
// Exact Reachability-Preserving Multi-Order Value-Set Pruner
// ============================================================================

inline reg_sched::PuzzleSpec to_sched_spec(const santa2026::Puzzle& p) {
    reg_sched::PuzzleSpec spec;
    spec.starting_values.reserve(p.starting_values.size());
    for (int64_t v : p.starting_values) spec.starting_values.push_back(static_cast<u64>(v));
    spec.targets.reserve(p.targets.size());
    for (int64_t v : p.targets) spec.targets.push_back(static_cast<u64>(v));
    spec.value_limit = static_cast<u64>(p.value_limit);
    spec.num_registers = p.registers;
    return spec;
}

inline size_t count_non_start(const std::vector<u64>& vals, const std::vector<u64>& starts) {
    std::unordered_set<u64> sset(starts.begin(), starts.end());
    size_t cnt = 0;
    for (u64 v : vals) {
        if (!sset.count(v)) ++cnt;
    }
    return cnt;
}

inline std::vector<u64> prune_value_set_ordered(const reg_sched::PuzzleSpec& spec,
                                                const std::vector<u64>& raw_vals,
                                                const std::unordered_set<u64>& drop_first,
                                                bool largest_first = true) {
    reg_sched::ValueGraph vg = reg_sched::build_value_graph(spec, raw_vals, true);
    const int N = static_cast<int>(vg.values.size());
    if (N == 0) return {};

    std::vector<uint8_t> alive(static_cast<size_t>(N), 1);

    auto all_targets_reachable = [&]() -> bool {
        std::vector<uint8_t> reach(static_cast<size_t>(N), 0);
        int rem_targets = 0;
        for (int tid : vg.target_node_ids) {
            if (!alive[static_cast<size_t>(tid)]) return false;
            ++rem_targets;
        }
        auto mark = [&](int u) {
            if (reach[static_cast<size_t>(u)]) return;
            reach[static_cast<size_t>(u)] = 1;
            if (vg.is_target[static_cast<size_t>(u)]) --rem_targets;
        };
        for (int u = 0; u < N; ++u) {
            if (alive[static_cast<size_t>(u)] && vg.is_start[static_cast<size_t>(u)]) mark(u);
        }
        if (vg.has_unit_zero_dep && vg.unit_node >= 0 && alive[static_cast<size_t>(vg.unit_node)]) {
            mark(vg.unit_node);
        }
        if (rem_targets <= 0) return true;
        bool changed = true;
        while (changed && rem_targets > 0) {
            changed = false;
            for (int u = 0; u < N; ++u) {
                if (!alive[static_cast<size_t>(u)] || reach[static_cast<size_t>(u)]) continue;
                for (const auto& r : vg.recipes[static_cast<size_t>(u)]) {
                    if (reach[static_cast<size_t>(r.a)] && reach[static_cast<size_t>(r.b)]) {
                        mark(u);
                        changed = true;
                        break;
                    }
                }
            }
        }
        return rem_targets <= 0;
    };

    if (!all_targets_reachable()) return raw_vals;

    std::vector<int> use_cnt(static_cast<size_t>(N), 0);
    for (int u = 0; u < N; ++u) {
        for (const auto& r : vg.recipes[static_cast<size_t>(u)]) {
            use_cnt[static_cast<size_t>(r.a)]++;
            use_cnt[static_cast<size_t>(r.b)]++;
        }
    }

    std::vector<int> order;
    order.reserve(static_cast<size_t>(N));
    for (int u = 0; u < N; ++u) {
        if (!vg.is_start[static_cast<size_t>(u)] && !vg.is_target[static_cast<size_t>(u)]) {
            order.push_back(u);
        }
    }
    std::sort(order.begin(), order.end(), [&](int x, int y) {
        bool dx = drop_first.count(vg.values[static_cast<size_t>(x)]) != 0;
        bool dy = drop_first.count(vg.values[static_cast<size_t>(y)]) != 0;
        if (dx != dy) return dx > dy;
        if (use_cnt[static_cast<size_t>(x)] != use_cnt[static_cast<size_t>(y)]) {
            return use_cnt[static_cast<size_t>(x)] < use_cnt[static_cast<size_t>(y)];
        }
        if (largest_first) return vg.values[static_cast<size_t>(x)] > vg.values[static_cast<size_t>(y)];
        return vg.values[static_cast<size_t>(x)] < vg.values[static_cast<size_t>(y)];
    });

    for (int u : order) {
        alive[static_cast<size_t>(u)] = 0;
        if (!all_targets_reachable()) {
            alive[static_cast<size_t>(u)] = 1;
        }
    }

    std::vector<u64> out;
    out.reserve(static_cast<size_t>(N));
    for (int u = 0; u < N; ++u) {
        if (alive[static_cast<size_t>(u)]) out.push_back(vg.values[static_cast<size_t>(u)]);
    }
    return out;
}

inline std::vector<u64> prune_value_set(const reg_sched::PuzzleSpec& spec,
                                        const std::vector<u64>& raw_vals) {
    static const std::unordered_set<u64> empty_set;
    return prune_value_set_ordered(spec, raw_vals, empty_set, true);
}

// ============================================================================
// ExecutedDag Tracing (from a Verified santa2026 Program)
// ============================================================================

struct ExecutedDag {
    std::vector<u64> vals;
    std::vector<uint8_t> is_start;
    std::vector<int> pa;
    std::vector<int> pb;
    std::vector<char> op;
    std::vector<int> use_cnt;
    std::unordered_map<u64, int> val_to_first_node;
    std::vector<int> step_node;
};

inline ExecutedDag trace_program_dag(const santa2026::Puzzle& puzzle,
                                     const std::vector<santa2026::Instruction>& prog) {
    ExecutedDag d;
    const int nS = static_cast<int>(puzzle.starting_values.size());
    const int nP = static_cast<int>(prog.size());
    d.vals.reserve(static_cast<size_t>(nS + nP));
    d.is_start.reserve(static_cast<size_t>(nS + nP));
    d.pa.reserve(static_cast<size_t>(nS + nP));
    d.pb.reserve(static_cast<size_t>(nS + nP));
    d.op.reserve(static_cast<size_t>(nS + nP));
    d.use_cnt.assign(static_cast<size_t>(nS + nP), 0);
    d.step_node.resize(static_cast<size_t>(nP), -1);

    std::vector<int> reg_node(static_cast<size_t>(puzzle.registers), -1);
    std::vector<u64> reg_val(static_cast<size_t>(puzzle.registers), 0ULL);

    for (int k = 0; k < nS; ++k) {
        u64 v = static_cast<u64>(puzzle.starting_values[static_cast<size_t>(k)]);
        int nid = static_cast<int>(d.vals.size());
        d.vals.push_back(v);
        d.is_start.push_back(1);
        d.pa.push_back(-1);
        d.pb.push_back(-1);
        d.op.push_back('S');
        reg_node[static_cast<size_t>(k)] = nid;
        reg_val[static_cast<size_t>(k)] = v;
        if (!d.val_to_first_node.count(v)) d.val_to_first_node[v] = nid;
    }

    for (int s = 0; s < nP; ++s) {
        const auto& ins = prog[static_cast<size_t>(s)];
        int na = reg_node[static_cast<size_t>(ins.i)];
        int nb = reg_node[static_cast<size_t>(ins.j)];
        u64 a = reg_val[static_cast<size_t>(ins.i)];
        u64 b = reg_val[static_cast<size_t>(ins.j)];
        u64 v = 0ULL;
        if (ins.op == '+') v = a + b;
        else if (ins.op == '-') v = a - b;
        else if (ins.op == '*') v = a * b;
        else v = (b > 0ULL ? a / b : 0ULL);

        int nid = static_cast<int>(d.vals.size());
        d.vals.push_back(v);
        d.is_start.push_back(0);
        d.pa.push_back(na);
        d.pb.push_back(nb);
        d.op.push_back(ins.op);
        if (na >= 0) d.use_cnt[static_cast<size_t>(na)]++;
        if (nb >= 0) d.use_cnt[static_cast<size_t>(nb)]++;
        reg_node[static_cast<size_t>(ins.d)] = nid;
        reg_val[static_cast<size_t>(ins.d)] = v;
        d.step_node[static_cast<size_t>(s)] = nid;
        if (!d.val_to_first_node.count(v)) d.val_to_first_node[v] = nid;
    }
    return d;
}

// ============================================================================
// Bridge to reg_sched.hpp + Exact Double-Verification via verifier.hpp
// ============================================================================

struct CompiledProgram {
    bool valid = false;
    int ops = 1000000000;
    int peak_regs = 999;
    std::vector<santa2026::Instruction> program;
    std::vector<u64> value_set;
    std::string strategy;
    std::string module;  // "vac_div", "lll_lattice", "euclidean_hub", "warm_graft", "hybrid", "warm_init"
    std::string error;
};

inline std::vector<santa2026::Instruction> convert_program(
    const std::vector<reg_sched::Instruction>& in) {
    std::vector<santa2026::Instruction> out;
    out.reserve(in.size());
    for (const auto& inst : in) {
        out.push_back(santa2026::Instruction{
            reg_sched::op_to_char(inst.op),
            static_cast<int>(inst.i),
            static_cast<int>(inst.j),
            static_cast<int>(inst.d)
        });
    }
    return out;
}

inline CompiledProgram compile_and_verify(const santa2026::Puzzle& puzzle,
                                          const std::vector<u64>& raw_vals,
                                          const std::string& strategy_name,
                                          const std::string& module_name,
                                          double thorough_budget_ms = 120.0,
                                          u64 seed = 1,
                                          bool do_prune = true) {
    CompiledProgram out;
    out.strategy = strategy_name;
    out.module = module_name;
    reg_sched::PuzzleSpec spec = to_sched_spec(puzzle);

    std::vector<u64> vals = do_prune ? prune_value_set(spec, raw_vals) : raw_vals;

    // First try Fast targeting <= 44 headroom (when registers == 48), falling back to full cap.
    reg_sched::ScheduleOptions opts;
    opts.mode = reg_sched::Mode::Fast;
    opts.target_registers = std::min(spec.num_registers, 44);
    opts.early_stop_at_target = true;
    opts.allow_cross_recipes = (vals.size() <= 900);
    opts.prune_dead_nodes = true;
    opts.minimize_peak_strictly = false;
    opts.max_recomputations = 0;
    opts.seed = seed;
    opts.verify = true;
    opts.check_competition_limits = true;

    reg_sched::ScheduleResult sr = reg_sched::schedule_value_set(spec, vals, opts);

    if (!sr.feasible) {
        opts.target_registers = spec.num_registers;
        sr = reg_sched::schedule_value_set(spec, vals, opts);
    }
    if (!sr.feasible) {
        opts.mode = reg_sched::Mode::Thorough;
        opts.target_registers = spec.num_registers;
        opts.minimize_peak_strictly = true;
        opts.early_stop_at_target = true;
        opts.time_budget_ms = thorough_budget_ms;
        opts.allow_cross_recipes = (vals.size() <= 900);
        opts.max_recomputations = 0;
        sr = reg_sched::schedule_value_set(spec, vals, opts);
    }
    if (!sr.feasible && sr.peak_registers <= spec.num_registers + 6) {
        for (int rc : {2, 6}) {
            if (sr.feasible) break;
            opts.max_recomputations = rc;
            opts.time_budget_ms = std::max(thorough_budget_ms, 200.0);
            sr = reg_sched::schedule_value_set(spec, vals, opts);
        }
    }

    if (!sr.feasible || !sr.verified) {
        out.error = sr.error.empty()
                        ? ("Schedule peak " + std::to_string(sr.peak_registers) + " > " +
                           std::to_string(spec.num_registers))
                        : sr.error;
        return out;
    }

    auto prog = convert_program(sr.program);
    auto vr = santa2026::verify_program(puzzle, prog, true);
    if (!vr.valid) {
        out.error = "verifier.hpp rejected: " + vr.error;
        return out;
    }

    out.valid = true;
    out.ops = vr.length;
    out.peak_regs = vr.peak_live_regs;
    out.program = std::move(prog);
    out.value_set = std::move(vals);
    return out;
}

}  // namespace struct_v6
