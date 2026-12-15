#pragma once

#include <cmath>
#include <cstdint>

namespace gpu_synth {

enum OpCode : uint8_t {
    OP_ADD = 0,
    OP_SUB = 1,
    OP_MUL = 2,
    OP_DIV = 3
};

inline char op_char(uint8_t op) {
    switch (op) {
        case OP_ADD: return '+';
        case OP_SUB: return '-';
        case OP_MUL: return '*';
        case OP_DIV: return '/';
        default: return '?';
    }
}

// Fast exact unsigned 64-bit divisibility test via 2-adic modular inverse.
struct FastDiv64 {
    uint64_t d;
    uint64_t inv;
    uint64_t max_q;
    uint64_t mask_tz;
    uint64_t mul_lim;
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

// 64-bit safe 128-bit Blocked Bloom hash:
//   block_idx in [0, block_mask] (up to 64 GiB with 16-byte blocks)
//   6 bits total: 3 bits in lo 64-bit word, 3 bits in hi 64-bit word.
#ifdef __CUDACC__
__host__ __device__
#endif
inline void bloom_hash128(
    uint64_t v,
    uint64_t block_mask,
    uint64_t& block_idx,
    uint64_t& mask_lo,
    uint64_t& mask_hi) {
    uint64_t h1 = splitmix64(v ^ 0x243f6a8885a308d3ULL);
    uint64_t h2 = splitmix64(h1 ^ 0x13198a2e03707344ULL);
    block_idx = h1 & block_mask;
    uint32_t b0 = static_cast<uint32_t>((h1 >> 32) & 63U);
    uint32_t b1 = static_cast<uint32_t>((h1 >> 38) & 63U);
    uint32_t b2 = static_cast<uint32_t>((h1 >> 44) & 63U);
    uint32_t b3 = static_cast<uint32_t>(h2 & 63U);
    uint32_t b4 = static_cast<uint32_t>((h2 >> 6) & 63U);
    uint32_t b5 = static_cast<uint32_t>((h2 >> 12) & 63U);
    mask_lo = (1ULL << b0) | (1ULL << b1) | (1ULL << b2);
    mask_hi = (1ULL << b3) | (1ULL << b4) | (1ULL << b5);
}

// 64-bit single-word Blocked Bloom hash (1 atomicOr on build, 1 64-bit load on query):
//   block_idx in [0, block_mask] (8-byte words; 1 GiB = 134M words, FP ~ 6e-9 at 40M items)
//   5 bits set in the 64-bit word.
#ifdef __CUDACC__
__host__ __device__
#endif
inline void bloom_hash64(
    uint64_t v,
    uint64_t block_mask,
    uint64_t& block_idx,
    uint64_t& mask64) {
    uint64_t h1 = splitmix64(v ^ 0x243f6a8885a308d3ULL);
    uint64_t h2 = splitmix64(h1 ^ 0x13198a2e03707344ULL);
    block_idx = h1 & block_mask;
    uint32_t b0 = static_cast<uint32_t>((h1 >> 34) & 63U);
    uint32_t b1 = static_cast<uint32_t>((h1 >> 40) & 63U);
    uint32_t b2 = static_cast<uint32_t>((h1 >> 46) & 63U);
    uint32_t b3 = static_cast<uint32_t>((h2 >> 10) & 63U);
    uint32_t b4 = static_cast<uint32_t>((h2 >> 22) & 63U);
    mask64 = (1ULL << b0) | (1ULL << b1) | (1ULL << b2) | (1ULL << b3) | (1ULL << b4);
}

#ifdef __CUDACC__
__host__ __device__
#endif
inline bool add_le_limit(uint64_t a, uint64_t b, uint64_t limit, uint64_t& out) {
    if (a > limit || b > limit - a) return false;
    uint64_t s = a + b;
    if (s == 0ULL) return false;
    out = s;
    return true;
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
inline bool apply_op_exact(uint64_t a, uint64_t b, uint8_t op, uint64_t limit, uint64_t& out) {
    if (a == 0ULL || b == 0ULL || a > limit || b > limit) return false;
    switch (op) {
        case OP_ADD:
            return add_le_limit(a, b, limit, out);
        case OP_SUB:
            if (a <= b) return false;
            out = a - b;
            return out <= limit;
        case OP_MUL:
            return mul_le_limit(a, b, limit, out);
        case OP_DIV:
            if (a < b || (a % b) != 0ULL) return false;
            out = a / b;
            return out >= 1ULL && out <= limit;
        default:
            return false;
    }
}

#ifdef __CUDACC__
__host__ __device__
#endif
inline uint64_t isqrt64(uint64_t n) {
    if (n <= 1ULL) return n;
    uint64_t x = static_cast<uint64_t>(sqrt(static_cast<double>(n)));
    if (x == 0ULL) x = 1ULL;
    while (x > n / x) --x;
    while ((x + 1ULL) <= n / (x + 1ULL)) ++x;
    return x;
}

inline int bit_width64(uint64_t x) {
    int b = 0;
    while (x > 0ULL) {
        x >>= 1;
        ++b;
    }
    return b;
}

}  // namespace gpu_synth
