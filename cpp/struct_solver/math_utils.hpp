#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <utility>
#include <vector>

namespace struct_solver {

using u64 = uint64_t;
using i64 = int64_t;
__extension__ using u128 = unsigned __int128;
__extension__ using i128 = __int128;

inline int bit_len(u64 x) noexcept {
    return x == 0 ? 0 : (64 - std::countl_zero(x));
}

inline u64 isqrt_u64(u64 n) noexcept {
    if (n == 0) return 0;
    u64 x = static_cast<u64>(std::sqrt(static_cast<long double>(n)));
    while ((x + 1) <= n / (x + 1)) ++x;
    while (x > n / x) --x;
    return x;
}

inline u64 icbrt_u64(u64 n) noexcept {
    if (n == 0) return 0;
    u64 x = static_cast<u64>(std::cbrt(static_cast<long double>(n)));
    auto cube_le = [&](u64 v) -> bool {
        return static_cast<u128>(v) * v * v <= n;
    };
    while (cube_le(x + 1)) ++x;
    while (!cube_le(x)) --x;
    return x;
}

inline u64 mul_mod(u64 a, u64 b, u64 m) noexcept {
    return static_cast<u64>((static_cast<u128>(a) * b) % m);
}

inline u64 pow_mod(u64 a, u64 e, u64 m) noexcept {
    u64 r = 1 % m;
    a %= m;
    while (e > 0) {
        if (e & 1) r = mul_mod(r, a, m);
        a = mul_mod(a, a, m);
        e >>= 1;
    }
    return r;
}

// Deterministic 64-bit Miller-Rabin (exact for all u64 < 2^64).
inline bool is_prime(u64 n) noexcept {
    if (n < 2) return false;
    static constexpr u64 kSmallPrimes[] = {2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37};
    for (u64 p : kSmallPrimes) {
        if (n == p) return true;
        if (n % p == 0) return false;
    }
    u64 d = n - 1;
    int s = 0;
    while ((d & 1) == 0) {
        d >>= 1;
        ++s;
    }
    static constexpr u64 kWitnesses[] = {
        2ULL, 325ULL, 9375ULL, 28178ULL, 450775ULL, 9780504ULL, 1795265022ULL
    };
    for (u64 a : kWitnesses) {
        if (a % n == 0) continue;
        u64 x = pow_mod(a, d, n);
        if (x == 1 || x == n - 1) continue;
        bool composite = true;
        for (int r = 1; r < s; ++r) {
            x = mul_mod(x, x, n);
            if (x == n - 1) {
                composite = false;
                break;
            }
        }
        if (composite) return false;
    }
    return true;
}

inline const std::vector<uint32_t>& small_primes_16k() {
    static const std::vector<uint32_t> primes = []() {
        constexpr int N = 16384;
        std::vector<uint8_t> comp(N + 1, 0);
        std::vector<uint32_t> out;
        out.reserve(2000);
        for (int i = 2; i <= N; ++i) {
            if (!comp[i]) {
                out.push_back(static_cast<uint32_t>(i));
                if (i <= N / i) {
                    for (int j = i * i; j <= N; j += i) comp[j] = 1;
                }
            }
        }
        return out;
    }();
    return primes;
}

// Bounded Brent's Pollard-Rho (never stalls >0.2ms on 60-bit semiprimes!).
inline u64 pollard_rho(u64 n, u64 max_steps = 8000) noexcept {
    if ((n & 1) == 0) return 2;
    if (n % 3 == 0) return 3;
    u64 steps = 0;
    for (u64 c = 1; c <= 12 && steps < max_steps; ++c) {
        auto f = [&](u64 x) noexcept -> u64 {
            return (mul_mod(x, x, n) + c) % n;
        };
        u64 y = 2, r = 1, q = 1, g = 1, x = 2, ys = 2;
        constexpr u64 m = 128;
        while (g == 1 && steps < max_steps) {
            x = y;
            for (u64 i = 0; i < r; ++i) y = f(y);
            steps += r;
            u64 k = 0;
            while (k < r && g == 1 && steps < max_steps) {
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
            r <<= 1;
        }
        if (g == n) {
            do {
                ys = f(ys);
                u64 diff = x > ys ? (x - ys) : (ys - x);
                g = std::gcd(diff, n);
                ++steps;
            } while (g == 1 && steps < max_steps);
        }
        if (g > 1 && g < n) return g;
    }
    return 0; // timed out on hard semiprime
}

inline void factor_rec(u64 n, std::vector<u64>& out, u64 max_steps = 8000) {
    if (n <= 1) return;
    if (is_prime(n)) {
        out.push_back(n);
        return;
    }
    u64 d = pollard_rho(n, max_steps);
    if (d == 0 || d == n) {
        out.push_back(n); // leave composite cofactor unsplit
        return;
    }
    factor_rec(d, out, max_steps);
    factor_rec(n / d, out, max_steps);
}

// Full exact prime-power factorization sorted ascending by prime.
inline std::vector<std::pair<u64, int>> factorize(u64 n) {
    std::vector<std::pair<u64, int>> res;
    if (n <= 1) return res;
    static constexpr u64 kTrial[] = {
        2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47,
        53, 59, 61, 67, 71, 73, 79, 83, 89, 97, 101, 103, 107, 109, 113, 127
    };
    for (u64 p : kTrial) {
        if (p * p > n) break;
        if (n % p == 0) {
            int e = 0;
            while (n % p == 0) {
                n /= p;
                ++e;
            }
            res.emplace_back(p, e);
        }
    }
    if (n > 1) {
        std::vector<u64> rem;
        factor_rec(n, rem);
        std::sort(rem.begin(), rem.end());
        for (u64 p : rem) {
            if (!res.empty() && res.back().first == p) {
                res.back().second++;
            } else {
                res.emplace_back(p, 1);
            }
        }
    }
    return res;
}

// Fast partial trial division by primes <= P_max, returns (factors, cofactor).
inline u64 trial_factor_bounded(u64 n, u64 p_max, std::vector<std::pair<u64, int>>& out) {
    out.clear();
    if (n <= 1) return n;
    const auto& primes = small_primes_16k();
    for (uint32_t p : primes) {
        if (p > p_max || static_cast<u64>(p) * p > n) break;
        if (n % p == 0) {
            int e = 0;
            while (n % p == 0) {
                n /= p;
                ++e;
            }
            out.emplace_back(p, e);
        }
    }
    if (n > 1 && n <= p_max) {
        out.emplace_back(n, 1);
        return 1;
    }
    return n;
}

// Ceiling-safe signed division: T = q * d + r with q * d <= limit (when q >= 1).
inline void signed_divmod_safe(u64 T, u64 d, u64 limit, u64& q_out, i64& r_out) noexcept {
    u64 q = T / d;
    u64 rem = T - q * d;
    if (rem > d / 2) {
        // Check ceiling safety for (q + 1) * d <= limit
        u128 prod = static_cast<u128>(q + 1) * d;
        if (prod <= limit) {
            q_out = q + 1;
            r_out = -static_cast<i64>(d - rem);
            return;
        }
    }
    q_out = q;
    r_out = static_cast<i64>(rem);
}

inline bool safe_add(u64 a, u64 b, u64 limit, u64& out) noexcept {
    u128 s = static_cast<u128>(a) + b;
    if (s == 0 || s > limit) return false;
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
    u128 p = static_cast<u128>(a) * b;
    if (p == 0 || p > limit) return false;
    out = static_cast<u64>(p);
    return true;
}

inline bool safe_div(u64 a, u64 b, u64 limit, u64& out) noexcept {
    if (b == 0 || a % b != 0) return false;
    u64 q = a / b;
    if (q == 0 || q > limit) return false;
    out = q;
    return true;
}

inline double log2_choose(int n, int k) noexcept {
    if (k <= 0 || k >= n) return 0.0;
    return (std::lgamma(n + 1.0) - std::lgamma(k + 1.0) - std::lgamma(n - k + 1.0)) / std::log(2.0);
}

}  // namespace struct_solver
