#pragma once

#include <cmath>
#include <cstdint>

namespace d2_engine {

enum OpCode : uint8_t {
    OP_ADD = 0,
    OP_SUB = 1,
    OP_MUL = 2,
    OP_DIV = 3
};

// Directions for D2 = S1 op K (plus self-ops 2*s, s^2)
enum D2OpDir : uint8_t {
    D2_S_ADD_K = 0,
    D2_S_SUB_K = 1,
    D2_K_SUB_S = 2,
    D2_S_MUL_K = 3,
    D2_S_DIV_K = 4,
    D2_K_DIV_S = 5,
    D2_S_DBL   = 6,  // s + s
    D2_S_SQ    = 7   // s * s
};

// Exact unsigned 64-bit divisibility test without hardware division.
// For d = 2^tz * odd (d >= 1), x is divisible by d iff:
//   (x & mask_tz) == 0  and  q = (x >> tz) * inv <= max_q
// When true, q == x / d exactly.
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
    while ((tmp & 1ULL) == 0ULL && tz < 63) {
        tmp >>= 1;
        ++tz;
    }
    fd.tz = tz;
    fd.mask_tz = (tz == 0) ? 0ULL : ((1ULL << tz) - 1ULL);
    fd.inv = modinv64_odd(tmp);
    fd.max_q = (~0ULL) / tmp;
    fd.mul_lim = (d > 0) ? (value_limit / d) : 0ULL;
    fd.pad = 0;
    return fd;
}

#ifdef __CUDACC__
__host__ __device__
#endif
inline uint64_t sm64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

#ifdef __CUDACC__
__host__ __device__
#endif
inline bool mul_le_limit(uint64_t a, uint64_t b, uint64_t limit, uint64_t& out) {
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
    // Initial estimate via double sqrt, then exact Newton/adjust
    uint64_t x = static_cast<uint64_t>(sqrt(static_cast<double>(n)));
    if (x == 0ULL) x = 1ULL;
    // Correct any FP rounding error (at most +/- 2 for 60-bit integers)
    while (x > 0 && x > n / x) --x;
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

}  // namespace d2_engine
