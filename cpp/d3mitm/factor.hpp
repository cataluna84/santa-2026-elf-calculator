#pragma once

// Clean-room deterministic 64-bit Miller-Rabin + Brent Pollard-Rho factorization and divisor enumeration.

#include <algorithm>
#include <array>
#include <cstdint>
#include <numeric>
#include <vector>

namespace d3mitm {

using u128 = unsigned __int128;

namespace factor_detail {

inline uint64_t mul_mod(uint64_t a, uint64_t b, uint64_t m) noexcept {
    return static_cast<uint64_t>((static_cast<u128>(a) * b) % m);
}

inline uint64_t pow_mod(uint64_t base, uint64_t exp, uint64_t mod) noexcept {
    uint64_t res = 1;
    base %= mod;
    while (exp > 0) {
        if (exp & 1ULL) res = mul_mod(res, base, mod);
        base = mul_mod(base, base, mod);
        exp >>= 1;
    }
    return res;
}

inline bool is_prime_u64(uint64_t n) noexcept {
    if (n < 2) return false;
    static constexpr std::array<uint64_t, 12> kSmall = {2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37};
    for (uint64_t p : kSmall) {
        if (n == p) return true;
        if (n % p == 0) return false;
    }
    if (n < 1681ULL) return true;  // 41*41

    uint64_t d = n - 1;
    int s = 0;
    while ((d & 1ULL) == 0) {
        d >>= 1;
        ++s;
    }
    // Deterministic bases for all n < 2^64 (Sinclair 2011)
    static constexpr std::array<uint64_t, 7> kBases = {
        2ULL, 325ULL, 9375ULL, 28178ULL, 450775ULL, 9780504ULL, 1795265022ULL};
    for (uint64_t a : kBases) {
        if (a % n == 0) continue;
        uint64_t x = pow_mod(a, d, n);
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

// Brent's Pollard-Rho with batched GCD (fast on 60-bit composites).
inline uint64_t pollard_rho_brent(uint64_t n) noexcept {
    if ((n & 1ULL) == 0) return 2;
    if (n % 3 == 0) return 3;

    auto f = [&](uint64_t x, uint64_t c) noexcept {
        uint64_t y = mul_mod(x, x, n);
        y += c;
        if (y >= n) y -= n;
        return y;
    };

    for (uint64_t c = 1; c < 64; ++c) {
        uint64_t y = 2;
        uint64_t r = 1;
        uint64_t q = 1;
        uint64_t g = 1;
        uint64_t x = 2;
        uint64_t ys = 2;
        constexpr uint64_t m = 64;

        while (g == 1) {
            x = y;
            for (uint64_t i = 0; i < r; ++i) y = f(y, c);
            uint64_t k = 0;
            while (k < r && g == 1) {
                ys = y;
                uint64_t lim = std::min(m, r - k);
                for (uint64_t i = 0; i < lim; ++i) {
                    y = f(y, c);
                    uint64_t diff = (x > y) ? (x - y) : (y - x);
                    q = mul_mod(q, diff, n);
                }
                g = std::gcd(q, n);
                k += m;
            }
            r <<= 1;
            if (r > (1ULL << 18)) break;  // Safety cap for rare slow rho cycles
        }
        if (g == n) {
            do {
                ys = f(ys, c);
                uint64_t diff = (x > ys) ? (x - ys) : (ys - x);
                g = std::gcd(diff, n);
            } while (g == 1);
        }
        if (g > 1 && g < n) return g;
    }
    return n;  // Fallback (should not happen on 60-bit numbers)
}

inline void factor_rec(uint64_t n, std::vector<uint64_t>& primes) {
    if (n <= 1) return;
    if (is_prime_u64(n)) {
        primes.push_back(n);
        return;
    }
    uint64_t d = pollard_rho_brent(n);
    if (d == n) {
        primes.push_back(n);
        return;
    }
    factor_rec(d, primes);
    factor_rec(n / d, primes);
}

}  // namespace factor_detail

// Return sorted prime factors (with multiplicity) of n.
inline std::vector<uint64_t> factorize_u64(uint64_t n) {
    std::vector<uint64_t> primes;
    if (n <= 1) return primes;
    // Fast trial division by small primes first
    static constexpr std::array<uint64_t, 25> kPrimes = {
        2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97};
    for (uint64_t p : kPrimes) {
        while (n % p == 0) {
            primes.push_back(p);
            n /= p;
        }
    }
    if (n > 1) {
        factor_detail::factor_rec(n, primes);
    }
    std::sort(primes.begin(), primes.end());
    return primes;
}

// Enumerate proper divisor pairs (A, B) with A * B == n, 2 <= A <= B,
// capped at `max_divs` divisors so ultra-smooth numbers stay O(1).
// Returns divisors A <= sqrt(n) sorted by closeness to sqrt(n) (most balanced first!).
inline std::vector<uint64_t> balanced_divisors(uint64_t n, std::size_t max_divs = 256) {
    std::vector<uint64_t> out;
    if (n < 4) return out;
    auto primes = factorize_u64(n);
    if (primes.size() <= 1) return out;  // prime!

    // Group (prime, exponent)
    std::vector<std::pair<uint64_t, int>> pe;
    for (uint64_t p : primes) {
        if (!pe.empty() && pe.back().first == p) ++pe.back().second;
        else pe.emplace_back(p, 1);
    }

    std::vector<uint64_t> divs = {1ULL};
    for (const auto& [p, e] : pe) {
        std::size_t cur_sz = divs.size();
        uint64_t pk = 1;
        for (int k = 1; k <= e; ++k) {
            pk *= p;
            for (std::size_t i = 0; i < cur_sz; ++i) {
                if (divs.size() >= max_divs * 2) break;
                divs.push_back(divs[i] * pk);
            }
            if (divs.size() >= max_divs * 2) break;
        }
    }

    for (uint64_t d : divs) {
        if (d >= 2 && static_cast<u128>(d) * d <= n) {
            out.push_back(d);
        }
    }
    // Sort descending so most balanced divisors (closest to sqrt(n)) come FIRST!
    std::sort(out.begin(), out.end(), std::greater<uint64_t>());
    if (out.size() > max_divs) out.resize(max_divs);
    return out;
}

}  // namespace d3mitm
