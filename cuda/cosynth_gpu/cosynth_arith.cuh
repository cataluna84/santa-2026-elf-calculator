#pragma once

#include <cmath>
#include <cstdint>

namespace cosynth {

enum OpCode : uint8_t {
    OP_ADD = 0,
    OP_SUB = 1,
    OP_MUL = 2,
    OP_DIV = 3
};

// D2 = D1 op B (plus self-ops 2*u and u*u)
enum D2Dir : uint8_t {
    D2_U_ADD_B = 0,  // u + b
    D2_U_SUB_B = 1,  // u - b  (u > b)
    D2_B_SUB_U = 2,  // b - u  (b > u)
    D2_U_MUL_B = 3,  // u * b  (u >= 2, b >= 2)
    D2_U_DIV_B = 4,  // u / b  (exact, b >= 2, u > b)
    D2_B_DIV_U = 5,  // b / u  (exact, u >= 2, b > u)
    D2_U_DBL   = 6,  // u + u
    D2_U_SQ    = 7   // u * u  (u >= 2)
};

#ifdef __CUDACC__
#define COSYNTH_HD __host__ __device__
#else
#define COSYNTH_HD
#endif

COSYNTH_HD inline bool add_le_limit(uint64_t a, uint64_t b, uint64_t limit, uint64_t& out) {
    if (a > limit || b > limit - a) return false;
    uint64_t s = a + b;
    if (s == 0ULL) return false;
    out = s;
    return true;
}

COSYNTH_HD inline bool sub_pos(uint64_t a, uint64_t b, uint64_t& out) {
    if (a <= b) return false;
    out = a - b;
    return true;
}

COSYNTH_HD inline bool mul_le_limit(uint64_t a, uint64_t b, uint64_t limit, uint64_t& out) {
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
    if (p == 0 || p > static_cast<unsigned __int128>(limit)) return false;
    out = static_cast<uint64_t>(p);
    return true;
#endif
}

COSYNTH_HD inline bool exact_div_pos(uint64_t a, uint64_t b, uint64_t& out) {
    if (b == 0ULL || a == 0ULL) return false;
    if (a % b != 0ULL) return false;
    uint64_t q = a / b;
    if (q == 0ULL) return false;
    out = q;
    return true;
}

COSYNTH_HD inline uint64_t isqrt64(uint64_t n) {
    if (n <= 1ULL) return n;
    uint64_t x = static_cast<uint64_t>(sqrt(static_cast<double>(n)));
    if (x == 0ULL) x = 1ULL;
    while (x > n / x) --x;
    while ((x + 1ULL) <= n / (x + 1ULL)) ++x;
    return x;
}

COSYNTH_HD inline int bit_length64(uint64_t x) {
    if (x == 0ULL) return 0;
#ifdef __CUDA_ARCH__
    return 64 - __clzll(static_cast<long long>(x));
#else
    return 64 - __builtin_clzll(x);
#endif
}

// 2-adic exact unsigned 64-bit divisibility test without hardware division.
struct FastDiv64 {
    uint64_t d;
    uint64_t inv;
    uint64_t max_q;
    uint64_t mask_tz;
    uint64_t mul_lim;
    uint32_t tz;
    uint32_t pad;

    COSYNTH_HD inline bool try_div(uint64_t x, uint64_t& q) const {
        if ((x & mask_tz) != 0ULL) return false;
        q = (x >> tz) * inv;
        return q <= max_q;
    }
};

COSYNTH_HD inline uint64_t modinv64_odd(uint64_t odd) {
    uint64_t x = 1ULL;
    for (int i = 0; i < 6; ++i) {
        x *= (2ULL - odd * x);
    }
    return x;
}

COSYNTH_HD inline FastDiv64 make_fast_div64(uint64_t d, uint64_t value_limit) {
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

COSYNTH_HD inline uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

COSYNTH_HD inline uint64_t umul64hi_portable(uint64_t a, uint64_t b) {
#ifdef __CUDA_ARCH__
    return __umul64hi(a, b);
#else
    __extension__ unsigned __int128 p =
        static_cast<unsigned __int128>(a) * static_cast<unsigned __int128>(b);
    return static_cast<uint64_t>(p >> 64);
#endif
}

// 256-bit (32-byte L2 cache-sector aligned) Blocked Bloom Filter hash:
//   - Supports ANY arbitrary num_blocks (e.g., exact 10 GiB = 335,544,320 blocks)
//     in 1 instruction via Lemire fast range reduction: umul64hi(h0, num_blocks).
//   - Sets k = 8 bits inside a single 32-byte block (2 bits per 64-bit word m0..m3).
//   - At 10 GiB (85.9B bits) and 150M D3 entries: lambda = 0.447 items/block, FPR < 1e-10!
COSYNTH_HD inline void bloom256_hash(
    uint64_t v,
    uint64_t num_blocks,
    uint64_t& block_idx,
    uint64_t& m0,
    uint64_t& m1,
    uint64_t& m2,
    uint64_t& m3) {
    uint64_t h0 = splitmix64(v ^ 0x243f6a8885a308d3ULL);
    uint64_t h1 = splitmix64(h0 ^ 0x13198a2e03707344ULL);
    uint64_t h2 = splitmix64(h1 ^ 0xa4093822299f31d0ULL);
    block_idx = umul64hi_portable(h0, num_blocks);
    uint32_t b0 = static_cast<uint32_t>(h1 & 63U);
    uint32_t b1 = static_cast<uint32_t>((h1 >> 6) & 63U);
    uint32_t b2 = static_cast<uint32_t>((h1 >> 12) & 63U);
    uint32_t b3 = static_cast<uint32_t>((h1 >> 18) & 63U);
    uint32_t b4 = static_cast<uint32_t>(h2 & 63U);
    uint32_t b5 = static_cast<uint32_t>((h2 >> 6) & 63U);
    uint32_t b6 = static_cast<uint32_t>((h2 >> 12) & 63U);
    uint32_t b7 = static_cast<uint32_t>((h2 >> 18) & 63U);
    m0 = (1ULL << b0) | (1ULL << b1);
    m1 = (1ULL << b2) | (1ULL << b3);
    m2 = (1ULL << b4) | (1ULL << b5);
    m3 = (1ULL << b6) | (1ULL << b7);
}

// 32-byte aligned Bloom block struct
struct alignas(32) BloomBlock256 {
    uint64_t w[4];
};

// Exact open-addressing GPU hash table slot for B U D1 U D2 (cost in {0,1,2})
// Packed meta: bits[0..1] = cost (0=B, 1=D1, 2=D2), bits[2..31] = index in B / D1 / D2.
struct Le2Slot {
    uint64_t key;   // 0 means empty (all valid puzzle values are >= 1)
    uint32_t meta;
    uint32_t pad;
};

COSYNTH_HD inline uint32_t pack_le2_meta(uint8_t cost, uint32_t idx) {
    return (static_cast<uint32_t>(cost & 3U)) | (idx << 2);
}

COSYNTH_HD inline uint8_t unpack_le2_cost(uint32_t meta) {
    return static_cast<uint8_t>(meta & 3U);
}

COSYNTH_HD inline uint32_t unpack_le2_idx(uint32_t meta) {
    return meta >> 2;
}

}  // namespace cosynth
