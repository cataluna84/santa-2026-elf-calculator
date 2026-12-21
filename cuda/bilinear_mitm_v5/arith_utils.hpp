#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <utility>
#include <vector>

namespace bilinear_mitm {

enum OpCode : uint8_t {
    OP_ADD = 0,
    OP_SUB = 1,
    OP_MUL = 2,
    OP_DIV = 3
};

// Directions for D2 = D1 op K (plus self-ops 2*d1 and d1^2)
enum D2OpDir : uint8_t {
    D2_U_ADD_K = 0,  // u + k
    D2_U_SUB_K = 1,  // u - k
    D2_K_SUB_U = 2,  // k - u
    D2_U_MUL_K = 3,  // u * k
    D2_U_DIV_K = 4,  // u / k (exact)
    D2_K_DIV_U = 5,  // k / u (exact)
    D2_U_DBL   = 6,  // u + u
    D2_U_SQ    = 7   // u * u
};

// Exact unsigned 64-bit divisibility via 2-adic modular inverse (no hardware div).
// For d = 2^tz * odd (d >= 1): x is divisible by d iff
//   (x & mask_tz) == 0 && (q = (x >> tz) * inv) <= max_q.
struct FastDiv64 {
    uint64_t d;
    uint64_t inv;
    uint64_t max_q;
    uint64_t mask_tz;
    uint64_t mul_lim;  // floor(value_limit / d)
    uint32_t tz;
    uint32_t pad;

#ifdef __CUDACC__
    __host__ __device__
#endif
    inline bool try_div(uint64_t x, uint64_t& q) const {
        if ((x & mask_tz) != 0ULL) return false;
        q = (x >> tz) * inv;
        return q <= max_q;
    }
};

#ifdef __CUDACC__
__host__ __device__
#endif
inline uint64_t modinv64_odd(uint64_t odd) {
    uint64_t x = 1ULL;
    for (int i = 0; i < 6; ++i) {
        x *= (2ULL - odd * x);
    }
    return x;
}

#ifdef __CUDACC__
__host__ __device__
#endif
inline FastDiv64 make_fast_div64(uint64_t d, uint64_t value_limit) {
    FastDiv64 fd{};
    fd.d = d;
    uint32_t tz = 0;
    uint64_t tmp = d;
    while (tmp > 0ULL && (tmp & 1ULL) == 0ULL && tz < 63U) {
        tmp >>= 1;
        ++tz;
    }
    fd.tz = tz;
    fd.mask_tz = (tz == 0U) ? 0ULL : ((1ULL << tz) - 1ULL);
    fd.inv = (tmp > 0ULL) ? modinv64_odd(tmp) : 0ULL;
    fd.max_q = (tmp > 0ULL) ? ((~0ULL) / tmp) : 0ULL;
    fd.mul_lim = (d > 0ULL) ? (value_limit / d) : 0ULL;
    fd.pad = 0U;
    return fd;
}

#ifdef __CUDACC__
__host__ __device__
#endif
inline uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

// 64-bit safe 128-bit Blocked Bloom hash (v4: arbitrary bloom_blocks via exact Lemire 128-bit mulhi,
// supporting exact 8-10 GiB VRAM allocation without power-of-2 truncation, and k=8 independent bits
// (4 in lo, 4 in hi) for < 1e-12 FPR at 150M-250M D3 inserts!).
#ifdef __CUDACC__
__host__ __device__
#endif
inline void bloom_hash128_u64(
    uint64_t v,
    uint64_t bloom_blocks,
    uint64_t& block_idx,
    uint64_t& mask_lo,
    uint64_t& mask_hi) {
    uint64_t h1 = splitmix64(v ^ 0x243f6a8885a308d3ULL);
    uint64_t h2 = splitmix64(h1 ^ 0x13198a2e03707344ULL);
    if (bloom_blocks == 0ULL) {
        block_idx = 0ULL;
    } else {
#ifdef __CUDA_ARCH__
        block_idx = __umul64hi(h1, bloom_blocks);
#else
        __extension__ unsigned __int128 prod =
            static_cast<unsigned __int128>(h1) * static_cast<unsigned __int128>(bloom_blocks);
        block_idx = static_cast<uint64_t>(prod >> 64);
#endif
    }
    uint32_t b0 = static_cast<uint32_t>(h2 & 63U);
    uint32_t b1 = static_cast<uint32_t>((h2 >> 6) & 63U);
    uint32_t b2 = static_cast<uint32_t>((h2 >> 12) & 63U);
    uint32_t b3 = static_cast<uint32_t>((h2 >> 18) & 63U);
    uint32_t b4 = static_cast<uint32_t>((h2 >> 24) & 63U);
    uint32_t b5 = static_cast<uint32_t>((h2 >> 30) & 63U);
    uint32_t b6 = static_cast<uint32_t>((h2 >> 36) & 63U);
    uint32_t b7 = static_cast<uint32_t>((h2 >> 42) & 63U);
    mask_lo = (1ULL << b0) | (1ULL << b1) | (1ULL << b2) | (1ULL << b3);
    mask_hi = (1ULL << b4) | (1ULL << b5) | (1ULL << b6) | (1ULL << b7);
}

#ifdef __CUDACC__
__host__ __device__
#endif
inline bool mul_le_limit(uint64_t a, uint64_t b, uint64_t limit, uint64_t& out) {
    if (a == 0ULL || b == 0ULL) return false;
#ifdef __CUDA_ARCH__
    if (__umul64hi(a, b) != 0ULL) return false;
    uint64_t p = a * b;
    if (p == 0ULL || p > limit) return false;
    out = p;
    return true;
#else
    __extension__ unsigned __int128 p =
        static_cast<unsigned __int128>(a) * static_cast<unsigned __int128>(b);
    if (p == 0 || p > limit) return false;
    out = static_cast<uint64_t>(p);
    return true;
#endif
}

#ifdef __CUDACC__
__host__ __device__
#endif
inline uint64_t isqrt64(uint64_t n) {
    if (n <= 1ULL) return n;
    uint64_t x = static_cast<uint64_t>(sqrt(static_cast<double>(n)));
    if (x == 0ULL) x = 1ULL;
    while (x > 0ULL && x > n / x) --x;
    while ((x + 1ULL) <= n / (x + 1ULL)) ++x;
    return x;
}

#ifdef __CUDACC__
__host__ __device__
#endif
inline bool eval_op_u64(OpCode op, uint64_t a, uint64_t b, uint64_t limit, uint64_t& out) {
    if (a == 0ULL || b == 0ULL || a > limit || b > limit) return false;
    switch (op) {
        case OP_ADD: {
            if (a > limit - b) return false;
            out = a + b;
            return out >= 1ULL && out <= limit;
        }
        case OP_SUB: {
            if (a <= b) return false;
            out = a - b;
            return out <= limit;
        }
        case OP_MUL:
            return mul_le_limit(a, b, limit, out);
        case OP_DIV: {
            if ((a % b) != 0ULL) return false;
            out = a / b;
            return out >= 1ULL && out <= limit;
        }
    }
    return false;
}

inline int bit_length_u64(uint64_t x) {
    if (x == 0ULL) return 0;
    return 64 - __builtin_clzll(x);
}

inline char op_char(OpCode op) {
    switch (op) {
        case OP_ADD: return '+';
        case OP_SUB: return '-';
        case OP_MUL: return '*';
        case OP_DIV: return '/';
    }
    return '+';
}

// ============================================================================
// Fast Zero-Allocation-Per-Rebuild Open-Addressed Hash Table (uint64 -> uint32)
// Keys must be >= 1 (0 marks empty slot).
// ============================================================================
class FlatU64Map {
public:
    void reset(size_t expected_entries) {
        size_t need = std::max<size_t>(64, expected_entries * 2 + 16);
        size_t cap = 64;
        while (cap < need) cap <<= 1;
        if (keys_.size() != cap) {
            keys_.assign(cap, 0ULL);
            vals_.assign(cap, 0U);
            mask_ = cap - 1;
        } else {
            std::fill(keys_.begin(), keys_.end(), 0ULL);
        }
        size_ = 0;
    }

    inline void insert(uint64_t k, uint32_t v) {
        if (k == 0ULL) return;
        size_t slot = static_cast<size_t>(splitmix64(k)) & mask_;
        while (true) {
            uint64_t cur = keys_[slot];
            if (cur == 0ULL) {
                keys_[slot] = k;
                vals_[slot] = v;
                ++size_;
                return;
            }
            if (cur == k) {
                vals_[slot] = v;
                return;
            }
            slot = (slot + 1) & mask_;
        }
    }

    inline bool find(uint64_t k, uint32_t& out_v) const {
        if (k == 0ULL || keys_.empty()) return false;
        size_t slot = static_cast<size_t>(splitmix64(k)) & mask_;
        while (true) {
            uint64_t cur = keys_[slot];
            if (cur == k) {
                out_v = vals_[slot];
                return true;
            }
            if (cur == 0ULL) return false;
            slot = (slot + 1) & mask_;
        }
    }

    inline bool contains(uint64_t k) const {
        uint32_t dummy = 0U;
        return find(k, dummy);
    }

    inline size_t size() const { return size_; }

private:
    std::vector<uint64_t> keys_;
    std::vector<uint32_t> vals_;
    size_t mask_ = 0;
    size_t size_ = 0;
};

// ============================================================================
// Clean-Room 64-Bit Number Theory: GCD, Deterministic Miller-Rabin,
// Brent's Pollard-Rho, Bounded Factorization, Balanced Divisor Pairs,
// and Continued-Fraction Convergents
// ============================================================================

inline uint64_t gcd_u64(uint64_t a, uint64_t b) {
    while (b != 0ULL) {
        uint64_t t = a % b;
        a = b;
        b = t;
    }
    return a;
}

inline uint64_t mulmod_u64(uint64_t a, uint64_t b, uint64_t m) {
    __extension__ unsigned __int128 prod =
        static_cast<unsigned __int128>(a) * static_cast<unsigned __int128>(b);
    return static_cast<uint64_t>(prod % m);
}

inline uint64_t powmod_u64(uint64_t base, uint64_t exp, uint64_t m) {
    uint64_t res = 1ULL % m;
    base %= m;
    while (exp > 0ULL) {
        if (exp & 1ULL) res = mulmod_u64(res, base, m);
        base = mulmod_u64(base, base, m);
        exp >>= 1;
    }
    return res;
}

// 100% deterministic Miller-Rabin primality test for all uint64_t < 2^64.
inline bool is_prime_u64(uint64_t n) {
    if (n < 2ULL) return false;
    static constexpr uint64_t kSmallPrimes[] = {2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37};
    for (uint64_t p : kSmallPrimes) {
        if (n == p) return true;
        if ((n % p) == 0ULL) return false;
    }
    uint64_t d = n - 1ULL;
    int s = 0;
    while ((d & 1ULL) == 0ULL) {
        d >>= 1;
        ++s;
    }
    static constexpr uint64_t kBases[] = {
        2ULL, 325ULL, 9375ULL, 28178ULL, 450775ULL, 9780504ULL, 1795265022ULL
    };
    for (uint64_t a : kBases) {
        if (a % n == 0ULL) continue;
        uint64_t x = powmod_u64(a, d, n);
        if (x == 1ULL || x == n - 1ULL) continue;
        bool composite = true;
        for (int r = 1; r < s; ++r) {
            x = mulmod_u64(x, x, n);
            if (x == n - 1ULL) {
                composite = false;
                break;
            }
        }
        if (composite) return false;
    }
    return true;
}

// Brent's Pollard-Rho with batched GCD (strictly bounded iteration count -> never stalls).
// Returns a non-trivial factor d (1 < d < n) or 0 if step cap exceeded.
inline uint64_t pollard_rho_brent_u64(uint64_t n, int max_steps = 4096) {
    if ((n & 1ULL) == 0ULL) return 2ULL;
    if ((n % 3ULL) == 0ULL) return 3ULL;

    int steps_used = 0;
    for (uint64_t c = 1ULL; c <= 13ULL && steps_used < max_steps; ++c) {
        uint64_t y = 2ULL + (c * 17ULL) % (n - 2ULL);
        uint64_t r = 1ULL;
        uint64_t q = 1ULL;
        uint64_t g = 1ULL;
        uint64_t x = y;
        uint64_t ys = y;
        constexpr uint64_t kBatch = 64ULL;

        auto f = [&](uint64_t v) -> uint64_t {
            uint64_t sq = mulmod_u64(v, v, n);
            return (sq + c >= n) ? (sq + c - n) : (sq + c);
        };

        while (g == 1ULL && steps_used < max_steps) {
            x = y;
            for (uint64_t i = 0; i < r && steps_used < max_steps; ++i) {
                y = f(y);
                ++steps_used;
            }
            uint64_t k = 0ULL;
            while (k < r && g == 1ULL && steps_used < max_steps) {
                ys = y;
                uint64_t lim = std::min(kBatch, r - k);
                for (uint64_t i = 0; i < lim; ++i) {
                    y = f(y);
                    uint64_t diff = (x > y) ? (x - y) : (y - x);
                    q = mulmod_u64(q, diff, n);
                    ++steps_used;
                }
                g = gcd_u64(q, n);
                k += lim;
            }
            r <<= 1;
        }
        if (g == n) {
            do {
                ys = f(ys);
                uint64_t diff = (x > ys) ? (x - ys) : (ys - x);
                g = gcd_u64(diff, n);
                ++steps_used;
            } while (g == 1ULL && steps_used < max_steps);
        }
        if (g > 1ULL && g < n) return g;
    }
    return 0ULL;
}

// Bounded factorization of n into (factor, multiplicity) pairs.
// Any remaining unfactored composite > 1 (if rho step budget exhausted) is kept as a factor
// so partial factorizations still yield valid exact divisor pairs (a * b == n)!
inline void factor_u64_bounded(
    uint64_t n,
    std::vector<std::pair<uint64_t, int>>& out_factors,
    int max_rho_steps = 4096) {
    out_factors.clear();
    if (n <= 1ULL) return;

    static constexpr uint32_t kTrialPrimes[] = {
        2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71,
        73, 79, 83, 89, 97, 101, 103, 107, 109, 113, 127, 131, 137, 139, 149, 151,
        157, 163, 167, 173, 179, 181, 191, 193, 197, 199, 211, 223, 227, 229, 233,
        239, 241, 251, 257, 263, 269, 271, 277, 281, 283, 293, 307, 311, 313, 317,
        331, 337, 347, 349, 353, 359, 367, 373, 379, 383, 389, 397, 401, 409, 419,
        421, 431, 433, 439, 443, 449, 457, 461, 463, 467, 479, 487, 491, 499, 503,
        509, 521, 523, 541, 547, 557, 563, 569, 571, 577, 587, 593, 599, 601, 607,
        613, 617, 619, 631, 641, 643, 647, 653, 659, 661, 673, 677, 683, 691, 701,
        709, 719, 727, 733, 739, 743, 751, 757, 761, 769, 773, 787, 797, 809, 811,
        821, 823, 827, 829, 839, 853, 857, 859, 863, 877, 881, 883, 887, 907, 911,
        919, 929, 937, 941, 947, 953, 967, 971, 977, 983, 991, 997
    };

    std::vector<uint64_t> raw;
    for (uint32_t p : kTrialPrimes) {
        if (static_cast<uint64_t>(p) * static_cast<uint64_t>(p) > n) break;
        while ((n % p) == 0ULL) {
            raw.push_back(p);
            n /= p;
        }
    }

    if (n > 1ULL) {
        std::vector<uint64_t> stk{n};
        int budget = max_rho_steps;
        while (!stk.empty()) {
            uint64_t cur = stk.back();
            stk.pop_back();
            if (cur <= 1ULL) continue;
            if (cur < 1000000ULL || is_prime_u64(cur) || budget <= 0) {
                raw.push_back(cur);
                continue;
            }
            int slice = std::min(budget, 2048);
            uint64_t d = pollard_rho_brent_u64(cur, slice);
            budget -= slice / 2;
            if (d == 0ULL || d == cur) {
                raw.push_back(cur);
            } else {
                stk.push_back(d);
                stk.push_back(cur / d);
            }
        }
    }

    std::sort(raw.begin(), raw.end());
    for (uint64_t f : raw) {
        if (out_factors.empty() || out_factors.back().first != f) {
            out_factors.push_back({f, 1});
        } else {
            ++out_factors.back().second;
        }
    }
}

// Enumerate up to `max_pairs` balanced divisor pairs (a, b) with 2 <= a <= b and a * b == n,
// sorted by closest to sqrt(n) first!
inline void enumerate_balanced_divisor_pairs(
    uint64_t n,
    const std::vector<std::pair<uint64_t, int>>& factors,
    std::vector<std::pair<uint64_t, uint64_t>>& out_pairs,
    int max_pairs = 128) {
    out_pairs.clear();
    if (n < 4ULL || factors.empty()) return;

    const uint64_t sq = isqrt64(n);
    std::vector<uint64_t> divs{1ULL};
    divs.reserve(512);

    for (const auto& fm : factors) {
        uint64_t p = fm.first;
        int e = fm.second;
        size_t cur_sz = divs.size();
        uint64_t pk = 1ULL;
        for (int k = 1; k <= e; ++k) {
            if (pk > sq / p) break;
            pk *= p;
            for (size_t i = 0; i < cur_sz; ++i) {
                uint64_t d = divs[i];
                if (d <= sq / pk) {
                    divs.push_back(d * pk);
                    if (divs.size() >= 4096) break;
                }
            }
            if (divs.size() >= 4096) break;
        }
        if (divs.size() >= 4096) break;
    }

    // Keep divisors a >= 2 (up to sq), sorted descending (closest to sqrt(n) first!)
    std::sort(divs.begin(), divs.end(), std::greater<uint64_t>());
    divs.erase(std::unique(divs.begin(), divs.end()), divs.end());

    out_pairs.reserve(static_cast<size_t>(std::min<int>(max_pairs, static_cast<int>(divs.size()))));
    for (uint64_t a : divs) {
        if (a < 2ULL) continue;
        uint64_t b = n / a;
        if (b < 2ULL || a * b != n) continue;
        out_pairs.push_back({a, b});
        if (static_cast<int>(out_pairs.size()) >= max_pairs) break;
    }
}

struct CfConvergent {
    uint64_t p;  // numerator
    uint64_t q;  // denominator
};

// Exact continued-fraction convergents p/q of a/b (a >= b >= 1) with q <= max_q.
inline void cf_convergents_u64(
    uint64_t a,
    uint64_t b,
    uint64_t max_q,
    std::vector<CfConvergent>& out) {
    out.clear();
    if (a == 0ULL || b == 0ULL || max_q == 0ULL) return;
    uint64_t p_prev2 = 0ULL, p_prev1 = 1ULL;
    uint64_t q_prev2 = 1ULL, q_prev1 = 0ULL;
    uint64_t x = a, y = b;
    for (int step = 0; step < 64 && y > 0ULL; ++step) {
        uint64_t quot = x / y;
        uint64_t rem = x % y;
        __extension__ unsigned __int128 pn =
            static_cast<unsigned __int128>(quot) * p_prev1 + p_prev2;
        __extension__ unsigned __int128 qn =
            static_cast<unsigned __int128>(quot) * q_prev1 + q_prev2;
        if (qn > max_q || pn > (~0ULL)) break;
        uint64_t p_cur = static_cast<uint64_t>(pn);
        uint64_t q_cur = static_cast<uint64_t>(qn);
        if (p_cur >= 1ULL && q_cur >= 1ULL) {
            out.push_back(CfConvergent{p_cur, q_cur});
        }
        p_prev2 = p_prev1;
        p_prev1 = p_cur;
        q_prev2 = q_prev1;
        q_prev1 = q_cur;
        x = y;
        y = rem;
    }
}

}  // namespace bilinear_mitm
