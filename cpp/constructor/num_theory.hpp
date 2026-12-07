#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <numeric>
#include <utility>
#include <vector>

namespace elf {

inline uint64_t mul_mod(uint64_t a, uint64_t b, uint64_t mod) noexcept {
    return static_cast<uint64_t>((static_cast<__uint128_t>(a) * b) % mod);
}

inline uint64_t pow_mod(uint64_t base, uint64_t exp, uint64_t mod) noexcept {
    uint64_t res = 1 % mod;
    base %= mod;
    while (exp > 0) {
        if (exp & 1ULL) res = mul_mod(res, base, mod);
        base = mul_mod(base, base, mod);
        exp >>= 1;
    }
    return res;
}

// Exact deterministic Miller-Rabin for all 64-bit unsigned integers.
inline bool is_prime_u64(uint64_t n) noexcept {
    if (n < 2) return false;
    static constexpr uint64_t kSmallPrimes[12] = {2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37};
    for (uint64_t p : kSmallPrimes) {
        if (n == p) return true;
        if ((n % p) == 0) return false;
    }
    if (n < 41ULL * 41ULL) return true;

    uint64_t d = n - 1;
    int s = 0;
    while ((d & 1ULL) == 0) {
        d >>= 1;
        ++s;
    }

    static constexpr uint64_t kBases[7] = {
        2ULL, 325ULL, 9375ULL, 28178ULL, 450775ULL, 9780504ULL, 1795265022ULL
    };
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

// Batched-GCD Brent's Pollard-Rho for 64-bit composite `n`.
// Returns a non-trivial factor of `n`, or `n` if `max_batches` is exhausted.
inline uint64_t pollard_brent(uint64_t n, int max_batches = 0) noexcept {
    if ((n & 1ULL) == 0) return 2;
    if ((n % 3) == 0) return 3;
    if ((n % 5) == 0) return 5;

    static constexpr int kBatch = 64;
    for (uint64_t c = 1; c < 64; ++c) {
        uint64_t y = 2 + c;
        uint64_t r = 1;
        uint64_t q = 1;
        uint64_t g = 1;
        uint64_t ys = y;
        uint64_t x = y;
        int batches = 0;

        auto f = [&](uint64_t v) noexcept -> uint64_t {
            uint64_t sq = mul_mod(v, v, n);
            uint64_t res = sq + c;
            return (res >= n) ? (res - n) : res;
        };

        while (g == 1) {
            x = y;
            for (uint64_t i = 0; i < r; ++i) y = f(y);
            uint64_t k = 0;
            while (k < r && g == 1) {
                ys = y;
                uint64_t lim = std::min<uint64_t>(kBatch, r - k);
                for (uint64_t i = 0; i < lim; ++i) {
                    y = f(y);
                    uint64_t diff = (x > y) ? (x - y) : (y - x);
                    q = mul_mod(q, diff, n);
                }
                g = std::gcd(q, n);
                k += lim;
                if (max_batches > 0 && ++batches >= max_batches) {
                    if (g > 1 && g < n) return g;
                    return n;
                }
            }
            r <<= 1;
        }
        if (g == n) {
            g = 1;
            while (g == 1) {
                ys = f(ys);
                uint64_t diff = (x > ys) ? (x - ys) : (ys - x);
                g = std::gcd(diff, n);
            }
        }
        if (g > 1 && g < n) return g;
        if (max_batches > 0) return n;
    }
    return n;
}

struct PrimePow {
    uint64_t p;
    uint8_t e;
};

// Factorizes `n` into sorted prime powers (or leaves unfactored cofactor if `max_batches > 0` aborts).
// Returns true iff factorization is 100% complete into primes.
inline bool factorize_u64(uint64_t n, std::vector<PrimePow>& out_pf, int max_batches = 0) {
    out_pf.clear();
    if (n <= 1) return true;

    // Fast trial division by primes up to 101
    static constexpr uint16_t kPrimes[26] = {
        2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41,
        43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97, 101
    };
    for (uint16_t p : kPrimes) {
        if (static_cast<uint64_t>(p) * p > n) break;
        if ((n % p) == 0) {
            uint8_t e = 0;
            while ((n % p) == 0) {
                n /= p;
                ++e;
            }
            out_pf.push_back(PrimePow{p, e});
        }
    }
    if (n == 1) return true;
    if (n < 103ULL * 103ULL) {
        out_pf.push_back(PrimePow{n, 1});
        return true;
    }

    // Iterative stack factorization for remaining factors > 101
    uint64_t stack[64];
    int top = 0;
    stack[top++] = n;

    uint64_t big_primes[64];
    int bp_cnt = 0;
    bool complete = true;

    while (top > 0) {
        uint64_t m = stack[--top];
        if (m <= 1) continue;
        if (is_prime_u64(m)) {
            big_primes[bp_cnt++] = m;
            continue;
        }
        uint64_t d = pollard_brent(m, max_batches);
        if (d == 1 || d == m) {
            // Aborted due to budget; record composite cofactor so caller can still use smaller factors
            big_primes[bp_cnt++] = m;
            complete = false;
            continue;
        }
        stack[top++] = d;
        stack[top++] = m / d;
    }

    std::sort(big_primes, big_primes + bp_cnt);
    for (int i = 0; i < bp_cnt;) {
        int j = i + 1;
        while (j < bp_cnt && big_primes[j] == big_primes[i]) ++j;
        out_pf.push_back(PrimePow{big_primes[i], static_cast<uint8_t>(j - i)});
        i = j;
    }
    return complete;
}

// Enumerate all divisors of `pf` up to `max_divs` (sorted ascending).
// If the total divisor count exceeds `max_divs`, caps cleanly without overflow.
inline void enumerate_divisors(const std::vector<PrimePow>& pf, std::vector<uint64_t>& out_divs,
                               size_t max_divs = 512) {
    out_divs.clear();
    out_divs.push_back(1);

    // Check total count first; if too large, fold largest primes first so we keep large-factor splits
    uint64_t total = 1;
    for (const auto& pe : pf) {
        if (total > max_divs) break;
        total *= static_cast<uint64_t>(pe.e + 1);
    }

    if (total <= max_divs) {
        for (const auto& pe : pf) {
            size_t cur_sz = out_divs.size();
            uint64_t pw = 1;
            for (uint8_t k = 1; k <= pe.e; ++k) {
                pw *= pe.p;
                for (size_t i = 0; i < cur_sz; ++i) {
                    out_divs.push_back(out_divs[i] * pw);
                }
            }
        }
    } else {
        // Prioritize larger primes first, then powers of small primes up to `max_divs`
        for (int idx = static_cast<int>(pf.size()) - 1; idx >= 0; --idx) {
            const auto& pe = pf[idx];
            size_t cur_sz = out_divs.size();
            uint64_t pw = 1;
            for (uint8_t k = 1; k <= pe.e; ++k) {
                pw *= pe.p;
                for (size_t i = 0; i < cur_sz && out_divs.size() < max_divs; ++i) {
                    out_divs.push_back(out_divs[i] * pw);
                }
                if (out_divs.size() >= max_divs) break;
            }
            if (out_divs.size() >= max_divs) break;
        }
        // Always include the full product `M` itself if truncated!
        uint64_t full_m = 1;
        for (const auto& pe : pf) {
            for (uint8_t k = 0; k < pe.e; ++k) full_m *= pe.p;
        }
        out_divs.push_back(full_m);
    }

    std::sort(out_divs.begin(), out_divs.end());
    out_divs.erase(std::unique(out_divs.begin(), out_divs.end()), out_divs.end());
}

} // namespace elf
