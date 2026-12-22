#include "gpu_hcub.cuh"

#include <cuda_runtime.h>
#include <thrust/device_ptr.h>
#include <thrust/sort.h>
#include <thrust/unique.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <unordered_set>

namespace hcub_slp {

namespace {

#define CUDA_CHECK(call)                                                                 \
    do {                                                                                 \
        cudaError_t err__ = (call);                                                      \
        if (err__ != cudaSuccess) {                                                      \
            throw std::runtime_error(std::string("CUDA error at ") + __FILE__ + ":" +    \
                                     std::to_string(__LINE__) + ": " +                   \
                                     cudaGetErrorString(err__));                         \
        }                                                                                \
    } while (0)

static constexpr uint32_t kMaxP = 512U;
static constexpr uint32_t kPhtCap = 2048U;         // power of 2
static constexpr uint32_t kPhtMask = kPhtCap - 1U;
static constexpr uint32_t kD1HtCap = 1U << 20;     // 1,048,576 slots (16 MiB)
static constexpr uint32_t kD1HtMask = kD1HtCap - 1U;
static constexpr uint32_t kMaxD1 = 262144U;
static constexpr uint64_t kD2BloomBlocks = 16ULL * 1024ULL * 1024ULL;  // 256 MiB
static constexpr uint32_t kMaxD2Mat = 262144U;
static constexpr uint32_t kD2BucketCap = 4096U;    // 64 * 4096 = 262,144
static constexpr uint64_t kD3BloomBlocks = 12ULL * 1024ULL * 1024ULL;  // 192 MiB
static constexpr uint32_t kMaxTargetHits = 16384U;
static constexpr uint32_t kMaxBridgeTuples = 2097152U;
static constexpr uint32_t kMaxBridgeOut = 8192U;
static constexpr uint32_t kMaxFwdOut = 4096U;

struct BloomBlock {
    uint64_t lo;
    uint64_t hi;
};

// Pattern hit emitted from GPU target scan (32 bytes)
enum HitKind : uint8_t {
    HIT_D3_CHAIN = 1,
    HIT_D3_TREE = 2,
    HIT_D2_OP_D1 = 3,
    HIT_PP_PEEL_D2 = 4,
    HIT_D1_MUL_D1 = 5,
    HIT_D2_MUL_P = 6,
    HIT_D2_PM_D2 = 7,
    HIT_EXACT_DIV_D2 = 8,
    HIT_P_PEEL_D3 = 9
};

struct RawTargetHit {
    uint64_t aux_val;
    uint32_t idx1;
    uint32_t idx2;
    uint8_t target_idx;
    uint8_t kind;
    uint8_t submode;
    uint8_t est_cost;
    uint32_t pad;
};

enum LegKind : uint8_t {
    LEG_1_V_ADD_P = 0,
    LEG_1_V_SUB_P = 1,
    LEG_1_P_SUB_V = 2,
    LEG_1_V_MUL_P = 3,
    LEG_1_V_DIV_P = 4,
    LEG_2_V_MUL_P2_ADD_P1 = 5,
    LEG_2_V_MUL_P2_SUB_P1 = 6,
    LEG_2_P1_SUB_V_MUL_P2 = 7,
    LEG_2_V_SUB_P1_DIV_P2 = 8,
    LEG_2_V_ADD_P1_DIV_P2 = 9,
    LEG_2_V_MUL_M_PM_R = 10,
    LEG_2_V_OP_D1 = 11
};

struct BridgeTuple {
    uint64_t v;
    uint32_t arg1;
    uint16_t arg2;
    uint8_t target_idx;
    uint8_t kind_cost;  // high 4 bits = leg_kind (0..15), low 4 bits = leg_cost (1..15)
};

struct FwdScoreRec {
    uint32_t d1_idx;
    uint16_t hcub_gain;
    uint8_t targets_helped;
    uint8_t pad;
    uint8_t new_dists[8];
};

struct D1ValCmp {
    __host__ __device__ bool operator()(const D1Rec& a, const D1Rec& b) const {
        return a.val < b.val;
    }
};

struct D2ValCmp {
    __host__ __device__ bool operator()(const D2Rec& a, const D2Rec& b) const {
        return a.val < b.val;
    }
};

struct BridgeTupleCmp {
    __host__ __device__ bool operator()(const BridgeTuple& a, const BridgeTuple& b) const {
        if (a.v != b.v) return a.v < b.v;
        if (a.target_idx != b.target_idx) return a.target_idx < b.target_idx;
        return (a.kind_cost & 0x0FU) < (b.kind_cost & 0x0FU);
    }
};

// ---------------- Device Hash & Bloom Helpers ----------------

__device__ __forceinline__ int dev_bit_len64(uint64_t x) {
    return x == 0ULL ? 0 : (64 - __clzll(static_cast<long long>(x)));
}

__device__ __forceinline__ bool pht_contains(
    const uint64_t* __restrict__ pht_keys,
    uint64_t val,
    uint32_t* out_idx = nullptr) {
    uint32_t slot = static_cast<uint32_t>(splitmix64(val)) & kPhtMask;
    for (uint32_t probe = 0; probe < 32U; ++probe) {
        uint64_t k = pht_keys[slot];
        if (k == 0ULL) return false;
        if (k == val) {
            if (out_idx) *out_idx = slot;
            return true;
        }
        slot = (slot + 1U) & kPhtMask;
    }
    return false;
}

__device__ __forceinline__ bool pht_lookup_idx(
    const uint64_t* __restrict__ pht_keys,
    const uint16_t* __restrict__ pht_idx,
    uint64_t val,
    uint16_t& out_p_idx) {
    uint32_t slot = 0U;
    if (!pht_contains(pht_keys, val, &slot)) return false;
    out_p_idx = pht_idx[slot];
    return true;
}

__device__ __forceinline__ bool d1ht_insert(
    uint64_t* __restrict__ keys,
    uint64_t val) {
    uint32_t slot = static_cast<uint32_t>(splitmix64(val)) & kD1HtMask;
    for (uint32_t probe = 0; probe < 64U; ++probe) {
        uint64_t cur = keys[slot];
        if (cur == val) return false;
        if (cur == 0ULL) {
            unsigned long long prev = atomicCAS(
                reinterpret_cast<unsigned long long*>(&keys[slot]),
                0ULL,
                static_cast<unsigned long long>(val));
            if (prev == 0ULL) return true;
            if (static_cast<uint64_t>(prev) == val) return false;
        }
        slot = (slot + 1U) & kD1HtMask;
    }
    return false;
}

__device__ __forceinline__ void d1ht_insert_with_idx(
    uint64_t* __restrict__ keys,
    uint32_t* __restrict__ vals,
    uint64_t key,
    uint32_t d1_idx) {
    uint32_t slot = static_cast<uint32_t>(splitmix64(key)) & kD1HtMask;
    for (uint32_t probe = 0; probe < 64U; ++probe) {
        unsigned long long prev = atomicCAS(
            reinterpret_cast<unsigned long long*>(&keys[slot]),
            0ULL,
            static_cast<unsigned long long>(key));
        if (prev == 0ULL || static_cast<uint64_t>(prev) == key) {
            vals[slot] = d1_idx;
            return;
        }
        slot = (slot + 1U) & kD1HtMask;
    }
}

__device__ __forceinline__ bool d1ht_lookup(
    const uint64_t* __restrict__ keys,
    const uint32_t* __restrict__ vals,
    uint64_t key,
    uint32_t& out_idx) {
    uint32_t slot = static_cast<uint32_t>(splitmix64(key)) & kD1HtMask;
    for (uint32_t probe = 0; probe < 64U; ++probe) {
        uint64_t k = keys[slot];
        if (k == 0ULL) return false;
        if (k == key) {
            out_idx = vals[slot];
            return true;
        }
        slot = (slot + 1U) & kD1HtMask;
    }
    return false;
}

__device__ __forceinline__ void bloom_insert(
    BloomBlock* __restrict__ bloom,
    uint64_t num_blocks,
    uint64_t val) {
    uint64_t bidx, mlo, mhi;
    bloom_hash128(val, num_blocks, bidx, mlo, mhi);
    atomicOr(reinterpret_cast<unsigned long long*>(&bloom[bidx].lo), static_cast<unsigned long long>(mlo));
    atomicOr(reinterpret_cast<unsigned long long*>(&bloom[bidx].hi), static_cast<unsigned long long>(mhi));
}

__device__ __forceinline__ bool bloom_test(
    const BloomBlock* __restrict__ bloom,
    uint64_t num_blocks,
    uint64_t val) {
    uint64_t bidx, mlo, mhi;
    bloom_hash128(val, num_blocks, bidx, mlo, mhi);
    const BloomBlock blk = bloom[bidx];
    return ((blk.lo & mlo) == mlo) && ((blk.hi & mhi) == mhi);
}

__device__ __forceinline__ int lower_bound_u64(const uint64_t* arr, int n, uint64_t key) {
    int lo = 0, hi = n;
    while (lo < hi) {
        int mid = lo + ((hi - lo) >> 1);
        if (arr[mid] < key) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}

__device__ __forceinline__ int lower_bound_d1(const D1Rec* arr, int n, uint64_t key) {
    int lo = 0, hi = n;
    while (lo < hi) {
        int mid = lo + ((hi - lo) >> 1);
        if (arr[mid].val < key) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}

// ---------------- CUDA Kernels ----------------

__global__ void build_pht_kernel(
    const uint64_t* __restrict__ P,
    int n_p,
    uint64_t* __restrict__ pht_keys,
    uint16_t* __restrict__ pht_idx) {
    int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= n_p) return;
    uint64_t v = P[i];
    uint32_t slot = static_cast<uint32_t>(splitmix64(v)) & kPhtMask;
    for (uint32_t probe = 0; probe < 32U; ++probe) {
        unsigned long long prev = atomicCAS(
            reinterpret_cast<unsigned long long*>(&pht_keys[slot]),
            0ULL,
            static_cast<unsigned long long>(v));
        if (prev == 0ULL || static_cast<uint64_t>(prev) == v) {
            pht_idx[slot] = static_cast<uint16_t>(i);
            return;
        }
        slot = (slot + 1U) & kPhtMask;
    }
}

__global__ void build_d1_kernel(
    const uint64_t* __restrict__ P,
    const FastDiv64* __restrict__ fdiv,
    int n_p,
    uint64_t limit,
    const uint64_t* __restrict__ pht_keys,
    uint64_t* __restrict__ d1ht_keys,
    D1Rec* __restrict__ d1_arr,
    uint32_t* __restrict__ d1_count) {
    int tid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    int total_pairs = n_p * (n_p + 1) / 2;
    if (tid >= total_pairs) return;

    // Map linear pair index to (i <= j)
    int i = static_cast<int>((sqrt(8.0 * static_cast<double>(tid) + 1.0) - 1.0) * 0.5);
    while ((i + 1) * (i + 2) / 2 <= tid) ++i;
    while (i * (i + 1) / 2 > tid) --i;
    int j = tid - i * (i + 1) / 2;
    // Wait: above gives j <= i, swap so a_idx <= b_idx with P sorted ascending => P[a_idx] <= P[b_idx]
    int ia = j;
    int ib = i;
    uint64_t a = P[ia];
    uint64_t b = P[ib];  // b >= a

    auto emit = [&](uint64_t v, uint16_t p1, uint16_t p2, uint8_t op) {
        if (v == 0ULL || v > limit) return;
        if (pht_contains(pht_keys, v)) return;
        if (d1ht_insert(d1ht_keys, v)) {
            uint32_t pos = atomicAdd(d1_count, 1U);
            if (pos < kMaxD1) {
                D1Rec rec{};
                rec.val = v;
                rec.ia = p1;
                rec.ib = p2;
                rec.op = op;
                d1_arr[pos] = rec;
            }
        }
    };

    // Addition: a + b
    if (a <= limit - b) emit(a + b, static_cast<uint16_t>(ia), static_cast<uint16_t>(ib), OP_ADD);
    // Subtraction: b - a (if b > a)
    if (b > a) emit(b - a, static_cast<uint16_t>(ib), static_cast<uint16_t>(ia), OP_SUB);
    // Multiplication: a * b
    uint64_t prod = 0;
    if (mul_le_limit(a, b, limit, prod)) {
        emit(prod, static_cast<uint16_t>(ia), static_cast<uint16_t>(ib), OP_MUL);
    }
    // Division: b / a (exact, includes b==a -> 1 if 1 not in P)
    uint64_t q = 0;
    if (fdiv[ia].try_div(b, q) && q >= 1ULL && q <= limit) {
        emit(q, static_cast<uint16_t>(ib), static_cast<uint16_t>(ia), OP_DIV);
    }
}

__global__ void reindex_d1ht_kernel(
    const D1Rec* __restrict__ d1_sorted,
    uint32_t n_d1,
    uint64_t* __restrict__ d1ht_keys,
    uint32_t* __restrict__ d1ht_vals) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_d1) return;
    d1ht_insert_with_idx(d1ht_keys, d1ht_vals, d1_sorted[idx].val, idx);
}

__global__ void build_d2_kernel(
    const D1Rec* __restrict__ d1_arr,
    uint32_t n_d1,
    const uint64_t* __restrict__ P,
    const FastDiv64* __restrict__ fdiv,
    int n_p,
    uint64_t limit,
    BloomBlock* __restrict__ d2_bloom,
    D2Rec* __restrict__ d2_mat,
    uint32_t* __restrict__ d2_mat_count,
    uint32_t* __restrict__ d2_bucket_counts) {
    uint32_t d1_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (d1_idx >= n_d1) return;

    const uint64_t u = d1_arr[d1_idx].val;
    // Stratified stride for materializing into d2_mat across all bit widths
    const bool allow_mat = true;

    auto record_val = [&](uint64_t v, uint16_t p_idx, uint8_t mode) {
        if (v == 0ULL || v > limit) return;
        bloom_insert(d2_bloom, kD2BloomBlocks, v);
        if (allow_mat) {
            int b = dev_bit_len64(v);
            if (b >= 1 && b <= 64) {
                if (d2_bucket_counts[b - 1] < kD2BucketCap) {
                    uint32_t bc = atomicAdd(&d2_bucket_counts[b - 1], 1U);
                    if (bc < kD2BucketCap) {
                        uint32_t pos = atomicAdd(d2_mat_count, 1U);
                        if (pos < kMaxD2Mat) {
                            D2Rec rec{};
                            rec.val = v;
                            rec.d1_idx = d1_idx;
                            rec.p_idx = p_idx;
                            rec.mode = mode;
                            d2_mat[pos] = rec;
                        }
                    }
                }
            }
        }
    };

    // Self-ops: u + u, u * u
    if (u <= limit - u) record_val(u + u, 0xFFFFU, 6U);
    uint64_t sq = 0;
    if (mul_le_limit(u, u, limit, sq)) record_val(sq, 0xFFFFU, 7U);

    for (int pi = 0; pi < n_p; ++pi) {
        uint64_t p = P[pi];
        uint16_t p16 = static_cast<uint16_t>(pi);
        if (u <= limit - p) record_val(u + p, p16, 0U);
        if (u > p) record_val(u - p, p16, 1U);
        else if (p > u) record_val(p - u, p16, 2U);

        uint64_t prod = 0;
        if (mul_le_limit(u, p, limit, prod)) record_val(prod, p16, 3U);

        uint64_t q = 0;
        if (fdiv[pi].try_div(u, q) && q >= 1ULL && q <= limit) {
            record_val(q, p16, 4U);
        }
        if (p >= u && u > 0ULL && (p % u) == 0ULL) {
            record_val(p / u, p16, 5U);
        }
    }
}

__global__ void build_d3_bloom_kernel(
    const D2Rec* __restrict__ d2_mat,
    uint32_t n_d2_mat,
    uint32_t stride,
    const uint64_t* __restrict__ P,
    const FastDiv64* __restrict__ fdiv,
    int n_p,
    uint64_t limit,
    BloomBlock* __restrict__ d3_bloom) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t idx = tid * stride;
    if (idx >= n_d2_mat) return;
    const uint64_t u = d2_mat[idx].val;

    for (int pi = 0; pi < n_p; ++pi) {
        uint64_t p = P[pi];
        if (u <= limit - p) bloom_insert(d3_bloom, kD3BloomBlocks, u + p);
        if (u > p) bloom_insert(d3_bloom, kD3BloomBlocks, u - p);
        else if (p > u) bloom_insert(d3_bloom, kD3BloomBlocks, p - u);
        uint64_t prod = 0;
        if (mul_le_limit(u, p, limit, prod)) bloom_insert(d3_bloom, kD3BloomBlocks, prod);
        uint64_t q = 0;
        if (fdiv[pi].try_div(u, q) && q >= 1ULL && q <= limit) {
            bloom_insert(d3_bloom, kD3BloomBlocks, q);
        }
    }
}

__global__ void probe_bloom_kernel(
    const BloomBlock* __restrict__ bloom,
    uint64_t num_blocks,
    const uint64_t* __restrict__ queries,
    uint32_t n_q,
    uint8_t* __restrict__ out_hits) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_q) return;
    out_hits[i] = bloom_test(bloom, num_blocks, queries[i]) ? 1U : 0U;
}

__device__ __forceinline__ void emit_hit(
    RawTargetHit* __restrict__ hits,
    uint32_t* __restrict__ hit_count,
    uint64_t aux_val,
    uint32_t idx1,
    uint32_t idx2,
    uint8_t target_idx,
    uint8_t kind,
    uint8_t submode,
    uint8_t est_cost) {
    uint32_t pos = atomicAdd(hit_count, 1U);
    if (pos < kMaxTargetHits) {
        RawTargetHit h{};
        h.aux_val = aux_val;
        h.idx1 = idx1;
        h.idx2 = idx2;
        h.target_idx = target_idx;
        h.kind = kind;
        h.submode = submode;
        h.est_cost = est_cost;
        hits[pos] = h;
    }
}

// Kernel A: P-peel into D2_bloom (3-op) & D3_bloom (4-op) + P x P 2-op peel into D2_bloom (4-op)
__global__ void scan_p_and_pp_kernel(
    const uint64_t* __restrict__ targets,
    int n_t,
    int max_ops,
    const uint64_t* __restrict__ P,
    const FastDiv64* __restrict__ fdiv,
    int n_p,
    uint64_t limit,
    const BloomBlock* __restrict__ d2_bloom,
    const BloomBlock* __restrict__ d3_bloom,
    RawTargetHit* __restrict__ hits,
    uint32_t* __restrict__ hit_count) {
    int tid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    int total = n_p * n_p;
    if (tid >= total) return;
    int p1i = tid / n_p;
    int p2i = tid % n_p;
    uint64_t p1 = P[p1i];
    uint64_t p2 = P[p2i];
    const FastDiv64 fd2 = fdiv[p2i];

    // 1-op P-peel (only when p1i == 0)
    if (p1i == 0 && max_ops >= 3) {
        for (int ti = 0; ti < n_t; ++ti) {
            uint64_t T = targets[ti];
            auto chk = [&](uint64_t x, uint8_t sm) {
                if (x == 0ULL || x > limit) return;
                if (bloom_test(d2_bloom, kD2BloomBlocks, x)) {
                    emit_hit(hits, hit_count, x, static_cast<uint32_t>(p2i), 0U,
                             static_cast<uint8_t>(ti), HIT_D3_CHAIN, sm, 3U);
                } else if (max_ops >= 4 && bloom_test(d3_bloom, kD3BloomBlocks, x)) {
                    emit_hit(hits, hit_count, x, static_cast<uint32_t>(p2i), 0U,
                             static_cast<uint8_t>(ti), HIT_P_PEEL_D3, sm, 4U);
                }
            };
            if (T > p2) chk(T - p2, 0U);                 // T = X + p2
            if (T <= limit - p2) chk(T + p2, 1U);        // T = X - p2
            if (p2 > T) chk(p2 - T, 2U);                 // T = p2 - X
            uint64_t q = 0;
            if (fd2.try_div(T, q) && q >= 1ULL) chk(q, 3U);  // T = X * p2
            uint64_t m = 0;
            if (mul_le_limit(T, p2, limit, m)) chk(m, 4U);   // T = X / p2 (exact div!)
        }
    }

    if (max_ops < 4) return;

    // 2-op P x P peel -> D2_bloom (4-op)
    for (int ti = 0; ti < n_t; ++ti) {
        uint64_t T = targets[ti];
        uint64_t q = 0;
        // T = X * p2 + p1 => X = (T - p1) / p2
        if (T > p1 && fd2.try_div(T - p1, q) && q >= 1ULL && q <= limit) {
            if (bloom_test(d2_bloom, kD2BloomBlocks, q)) {
                emit_hit(hits, hit_count, q, static_cast<uint32_t>(p1i), static_cast<uint32_t>(p2i),
                         static_cast<uint8_t>(ti), HIT_PP_PEEL_D2, 0U, 4U);
            }
        }
        // T = X * p2 - p1 => X = (T + p1) / p2
        if (T <= limit - p1 && fd2.try_div(T + p1, q) && q >= 1ULL && q <= limit) {
            if (bloom_test(d2_bloom, kD2BloomBlocks, q)) {
                emit_hit(hits, hit_count, q, static_cast<uint32_t>(p1i), static_cast<uint32_t>(p2i),
                         static_cast<uint8_t>(ti), HIT_PP_PEEL_D2, 1U, 4U);
            }
        }
        // T = p1 - X * p2 => X = (p1 - T) / p2
        if (p1 > T && fd2.try_div(p1 - T, q) && q >= 1ULL && q <= limit) {
            if (bloom_test(d2_bloom, kD2BloomBlocks, q)) {
                emit_hit(hits, hit_count, q, static_cast<uint32_t>(p1i), static_cast<uint32_t>(p2i),
                         static_cast<uint8_t>(ti), HIT_PP_PEEL_D2, 2U, 4U);
            }
        }
        // Exact division: T = (X - p1) / p2 => X = T * p2 + p1
        uint64_t tp2 = 0;
        if (mul_le_limit(T, p2, limit, tp2)) {
            if (tp2 <= limit - p1 && bloom_test(d2_bloom, kD2BloomBlocks, tp2 + p1)) {
                emit_hit(hits, hit_count, tp2 + p1, static_cast<uint32_t>(p1i), static_cast<uint32_t>(p2i),
                         static_cast<uint8_t>(ti), HIT_PP_PEEL_D2, 3U, 4U);
            }
            if (tp2 > p1 && bloom_test(d2_bloom, kD2BloomBlocks, tp2 - p1)) {
                emit_hit(hits, hit_count, tp2 - p1, static_cast<uint32_t>(p1i), static_cast<uint32_t>(p2i),
                         static_cast<uint8_t>(ti), HIT_PP_PEEL_D2, 4U, 4U);
            }
        }
        // T = (X +- p1) * p2 => X = (T / p2) -+ p1
        if (fd2.try_div(T, q) && q >= 1ULL) {
            if (q <= limit - p1 && bloom_test(d2_bloom, kD2BloomBlocks, q + p1)) {
                emit_hit(hits, hit_count, q + p1, static_cast<uint32_t>(p1i), static_cast<uint32_t>(p2i),
                         static_cast<uint8_t>(ti), HIT_PP_PEEL_D2, 5U, 4U);
            }
            if (q > p1 && bloom_test(d2_bloom, kD2BloomBlocks, q - p1)) {
                emit_hit(hits, hit_count, q - p1, static_cast<uint32_t>(p1i), static_cast<uint32_t>(p2i),
                         static_cast<uint8_t>(ti), HIT_PP_PEEL_D2, 6U, 4U);
            }
        }
    }
}

// Kernel B: D1 op D1 (3-op), D2 op D1 (4-op), and D1 * D1 +- {0, P, D1, D2_bloom} (3..6-op)
__global__ void scan_d1_patterns_kernel(
    const uint64_t* __restrict__ targets,
    int n_t,
    int max_ops,
    const D1Rec* __restrict__ d1_sorted,
    uint32_t n_d1,
    uint64_t limit,
    const uint64_t* __restrict__ pht_keys,
    const uint64_t* __restrict__ d1ht_keys,
    const uint32_t* __restrict__ d1ht_vals,
    const BloomBlock* __restrict__ d2_bloom,
    RawTargetHit* __restrict__ hits,
    uint32_t* __restrict__ hit_count) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_d1) return;
    const uint64_t u = d1_sorted[i].val;

    for (int ti = 0; ti < n_t; ++ti) {
        const uint64_t T = targets[ti];
        uint32_t other = 0;

        // 1) D3_tree (D1 op D1) & D2 op D1
        if (T > u) {
            uint64_t x = T - u;
            if (x >= u && d1ht_lookup(d1ht_keys, d1ht_vals, x, other)) {
                emit_hit(hits, hit_count, x, i, other, static_cast<uint8_t>(ti), HIT_D3_TREE, 0U, 3U);
            } else if (max_ops >= 4 && bloom_test(d2_bloom, kD2BloomBlocks, x)) {
                emit_hit(hits, hit_count, x, i, 0U, static_cast<uint8_t>(ti), HIT_D2_OP_D1, 0U, 4U);
            }
        }
        if (T <= limit - u) {
            uint64_t x = T + u;
            if (d1ht_lookup(d1ht_keys, d1ht_vals, x, other)) {
                emit_hit(hits, hit_count, x, i, other, static_cast<uint8_t>(ti), HIT_D3_TREE, 1U, 3U);
            } else if (max_ops >= 4 && bloom_test(d2_bloom, kD2BloomBlocks, x)) {
                emit_hit(hits, hit_count, x, i, 0U, static_cast<uint8_t>(ti), HIT_D2_OP_D1, 1U, 4U);
            }
        }
        if (u > T) {
            uint64_t x = u - T;
            if (max_ops >= 4 && bloom_test(d2_bloom, kD2BloomBlocks, x)) {
                emit_hit(hits, hit_count, x, i, 0U, static_cast<uint8_t>(ti), HIT_D2_OP_D1, 2U, 4U);
            }
        }
        if (u >= 2ULL && (T % u) == 0ULL) {
            uint64_t q = T / u;
            if (q >= u && d1ht_lookup(d1ht_keys, d1ht_vals, q, other)) {
                emit_hit(hits, hit_count, q, i, other, static_cast<uint8_t>(ti), HIT_D3_TREE, 3U, 3U);
            } else if (max_ops >= 4 && bloom_test(d2_bloom, kD2BloomBlocks, q)) {
                emit_hit(hits, hit_count, q, i, 0U, static_cast<uint8_t>(ti), HIT_D2_OP_D1, 3U, 4U);
            }
        }
        uint64_t tu = 0;
        if (u >= 2ULL && mul_le_limit(T, u, limit, tu)) {
            if (d1ht_lookup(d1ht_keys, d1ht_vals, tu, other)) {
                emit_hit(hits, hit_count, tu, i, other, static_cast<uint8_t>(ti), HIT_D3_TREE, 4U, 3U);
            } else if (max_ops >= 4 && bloom_test(d2_bloom, kD2BloomBlocks, tu)) {
                emit_hit(hits, hit_count, tu, i, 0U, static_cast<uint8_t>(ti), HIT_D2_OP_D1, 4U, 4U);
            }
        }

        // 2) Range-targeted non-bilinear (a op b)*(c op d) +- {P, D1, D2}
        if (max_ops >= 4 && u >= 2ULL && u <= T) {
            uint64_t q = T / u;
            if (q >= u) {  // symmetry break: d1_sorted[j].val >= u
                int pos = lower_bound_d1(d1_sorted, static_cast<int>(n_d1), q);
                int lo = pos - 3;
                if (lo < static_cast<int>(i)) lo = static_cast<int>(i);
                int hi = pos + 3;
                if (hi >= static_cast<int>(n_d1)) hi = static_cast<int>(n_d1) - 1;
                for (int j = lo; j <= hi; ++j) {
                    uint64_t v = d1_sorted[j].val;
                    uint64_t prod = 0;
                    if (!mul_le_limit(u, v, limit, prod)) continue;
                    if (prod == T) continue;  // covered by HIT_D3_TREE
                    uint64_t r = (T > prod) ? (T - prod) : (prod - T);
                    uint8_t sign = (T > prod) ? 0U : 1U;
                    if (pht_contains(pht_keys, r)) {
                        emit_hit(hits, hit_count, r, i, static_cast<uint32_t>(j),
                                 static_cast<uint8_t>(ti), HIT_D1_MUL_D1, sign, 4U);
                    } else if (max_ops >= 5 && d1ht_lookup(d1ht_keys, d1ht_vals, r, other)) {
                        emit_hit(hits, hit_count, r, i, static_cast<uint32_t>(j),
                                 static_cast<uint8_t>(ti), HIT_D1_MUL_D1, static_cast<uint8_t>(sign | 2U), 5U);
                    } else if (max_ops >= 6 && bloom_test(d2_bloom, kD2BloomBlocks, r)) {
                        emit_hit(hits, hit_count, r, i, static_cast<uint32_t>(j),
                                 static_cast<uint8_t>(ti), HIT_D1_MUL_D1, static_cast<uint8_t>(sign | 4U), 6U);
                    }
                }
            }
        }
    }
}

// Kernel C: D2_mat +- D2_bloom (5-op), D2_mat * P +- {0, P, D1, D2_bloom} (3..6-op),
// and exact division (D2_mat +- {P, D1}) / P (4..5-op)
__global__ void scan_d2_mat_patterns_kernel(
    const uint64_t* __restrict__ targets,
    int n_t,
    int max_ops,
    const D2Rec* __restrict__ d2_mat,
    uint32_t n_d2,
    const uint64_t* __restrict__ P,
    int n_p,
    uint64_t limit,
    const uint64_t* __restrict__ pht_keys,
    const uint64_t* __restrict__ d1ht_keys,
    const uint32_t* __restrict__ d1ht_vals,
    const BloomBlock* __restrict__ d2_bloom,
    RawTargetHit* __restrict__ hits,
    uint32_t* __restrict__ hit_count) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_d2) return;
    const uint64_t u = d2_mat[idx].val;

    for (int ti = 0; ti < n_t; ++ti) {
        const uint64_t T = targets[ti];

        // 1) D2 +- D2 (5-op)
        if (max_ops >= 5) {
            if (T > u && (T - u) >= u && bloom_test(d2_bloom, kD2BloomBlocks, T - u)) {
                emit_hit(hits, hit_count, T - u, idx, 0U, static_cast<uint8_t>(ti), HIT_D2_PM_D2, 0U, 5U);
            }
            if (T <= limit - u && bloom_test(d2_bloom, kD2BloomBlocks, T + u)) {
                emit_hit(hits, hit_count, T + u, idx, 0U, static_cast<uint8_t>(ti), HIT_D2_PM_D2, 1U, 5U);
            }
            if (u > T && bloom_test(d2_bloom, kD2BloomBlocks, u - T)) {
                emit_hit(hits, hit_count, u - T, idx, 0U, static_cast<uint8_t>(ti), HIT_D2_PM_D2, 2U, 5U);
            }
        }

        // 2) Range-targeted D2_mat * P +- {0, P, D1, D2_bloom} (3..6-op)
        if (max_ops >= 4 && u >= 2ULL && u <= T) {
            uint64_t q = T / u;
            int pos = lower_bound_u64(P, n_p, q);
            int lo = (pos > 0) ? (pos - 1) : 0;
            int hi = (pos < n_p) ? pos : (n_p - 1);
            for (int pi = lo; pi <= hi; ++pi) {
                uint64_t prod = 0;
                if (!mul_le_limit(u, P[pi], limit, prod)) continue;
                if (prod == T) continue;
                uint64_t r = (T > prod) ? (T - prod) : (prod - T);
                uint8_t sign = (T > prod) ? 0U : 1U;
                uint32_t d1_other = 0;
                if (pht_contains(pht_keys, r)) {
                    emit_hit(hits, hit_count, r, idx, static_cast<uint32_t>(pi),
                             static_cast<uint8_t>(ti), HIT_D2_MUL_P, sign, 4U);
                } else if (max_ops >= 5 && d1ht_lookup(d1ht_keys, d1ht_vals, r, d1_other)) {
                    emit_hit(hits, hit_count, r, idx, static_cast<uint32_t>(pi),
                             static_cast<uint8_t>(ti), HIT_D2_MUL_P, static_cast<uint8_t>(sign | 2U), 5U);
                } else if (max_ops >= 6 && bloom_test(d2_bloom, kD2BloomBlocks, r)) {
                    emit_hit(hits, hit_count, r, idx, static_cast<uint32_t>(pi),
                             static_cast<uint8_t>(ti), HIT_D2_MUL_P, static_cast<uint8_t>(sign | 4U), 6U);
                }
            }
        }

        // 3) Exact division (D2_mat +- {P, D1}) / P_small (4..5-op)
        if (max_ops >= 5) {
            int p_lim = (n_p < 20) ? n_p : 20;
            for (int pi = 0; pi < p_lim; ++pi) {
                uint64_t p = P[pi];
                if (p < 2ULL) continue;
                uint64_t tp = 0;
                if (!mul_le_limit(T, p, limit, tp)) break;  // P is sorted ascending
                if (u == tp) continue;
                uint64_t r = (u > tp) ? (u - tp) : (tp - u);
                uint8_t sign = (u > tp) ? 1U : 0U;  // 0: (u + r)/p = T, 1: (u - r)/p = T
                uint32_t d1_other = 0;
                if (pht_contains(pht_keys, r)) {
                    emit_hit(hits, hit_count, r, idx, static_cast<uint32_t>(pi),
                             static_cast<uint8_t>(ti), HIT_EXACT_DIV_D2, sign, 4U);
                } else if (d1ht_lookup(d1ht_keys, d1ht_vals, r, d1_other)) {
                    emit_hit(hits, hit_count, r, idx, static_cast<uint32_t>(pi),
                             static_cast<uint8_t>(ti), HIT_EXACT_DIV_D2, static_cast<uint8_t>(sign | 2U), 5U);
                }
            }
        }
    }
}

// ---------------- Backward Cone Intersection Kernels ----------------

__device__ __forceinline__ bool is_cheaply_reachable(
    uint64_t v,
    const uint64_t* __restrict__ pht_keys,
    const uint64_t* __restrict__ d1ht_keys,
    const uint32_t* __restrict__ d1ht_vals,
    const BloomBlock* __restrict__ d2_bloom,
    const BloomBlock* __restrict__ d3_bloom) {
    if (v == 0ULL) return false;
    if (pht_contains(pht_keys, v)) return false;  // already in P, not a new bridge
    uint32_t dummy = 0;
    if (d1ht_lookup(d1ht_keys, d1ht_vals, v, dummy)) return true;
    if (bloom_test(d2_bloom, kD2BloomBlocks, v)) return true;
    if (bloom_test(d3_bloom, kD3BloomBlocks, v)) return true;
    return false;
}

__device__ __forceinline__ void emit_bridge_tuple(
    BridgeTuple* __restrict__ out,
    uint32_t* __restrict__ count,
    uint64_t v,
    uint32_t arg1,
    uint16_t arg2,
    uint8_t target_idx,
    uint8_t leg_kind,
    uint8_t leg_cost) {
    uint32_t pos = atomicAdd(count, 1U);
    if (pos < kMaxBridgeTuples) {
        BridgeTuple t{};
        t.v = v;
        t.arg1 = arg1;
        t.arg2 = arg2;
        t.target_idx = target_idx;
        t.kind_cost = static_cast<uint8_t>((leg_kind << 4) | (leg_cost & 0x0FU));
        out[pos] = t;
    }
}

// Backward Gen 1 (1-op P peel) + Gen 2 (2-op exact P x P peel)
__global__ void backward_gen_pp_kernel(
    const uint64_t* __restrict__ targets,
    int n_t,
    const uint64_t* __restrict__ P,
    const FastDiv64* __restrict__ fdiv,
    int n_p,
    uint64_t limit,
    const uint64_t* __restrict__ pht_keys,
    const uint64_t* __restrict__ d1ht_keys,
    const uint32_t* __restrict__ d1ht_vals,
    const BloomBlock* __restrict__ d2_bloom,
    const BloomBlock* __restrict__ d3_bloom,
    BridgeTuple* __restrict__ out,
    uint32_t* __restrict__ out_count) {
    int tid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    int total = n_p * n_p;
    if (tid >= total) return;
    int p1i = tid / n_p;
    int p2i = tid % n_p;
    uint64_t p1 = P[p1i];
    uint64_t p2 = P[p2i];
    const FastDiv64 fd2 = fdiv[p2i];

    // Gen 1: 1-op P-peels
    if (p1i == 0) {
        for (int ti = 0; ti < n_t; ++ti) {
            uint64_t T = targets[ti];
            auto chk1 = [&](uint64_t v, uint8_t kind) {
                if (v >= 1ULL && v <= limit &&
                    is_cheaply_reachable(v, pht_keys, d1ht_keys, d1ht_vals, d2_bloom, d3_bloom)) {
                    emit_bridge_tuple(out, out_count, v, static_cast<uint32_t>(p2i), 0U,
                                      static_cast<uint8_t>(ti), kind, 1U);
                }
            };
            if (T > p2) chk1(T - p2, LEG_1_V_ADD_P);
            if (T <= limit - p2) chk1(T + p2, LEG_1_V_SUB_P);
            if (p2 > T) chk1(p2 - T, LEG_1_P_SUB_V);
            uint64_t q = 0;
            if (fd2.try_div(T, q)) chk1(q, LEG_1_V_MUL_P);
            uint64_t m = 0;
            if (mul_le_limit(T, p2, limit, m)) chk1(m, LEG_1_V_DIV_P);
        }
    }

    // Gen 2: 2-op exact P x P peels
    for (int ti = 0; ti < n_t; ++ti) {
        uint64_t T = targets[ti];
        uint64_t q = 0;
        if (T > p1 && fd2.try_div(T - p1, q) && q >= 1ULL && q <= limit) {
            if (is_cheaply_reachable(q, pht_keys, d1ht_keys, d1ht_vals, d2_bloom, d3_bloom)) {
                emit_bridge_tuple(out, out_count, q, static_cast<uint32_t>(p1i), static_cast<uint16_t>(p2i),
                                  static_cast<uint8_t>(ti), LEG_2_V_MUL_P2_ADD_P1, 2U);
            }
        }
        if (T <= limit - p1 && fd2.try_div(T + p1, q) && q >= 1ULL && q <= limit) {
            if (is_cheaply_reachable(q, pht_keys, d1ht_keys, d1ht_vals, d2_bloom, d3_bloom)) {
                emit_bridge_tuple(out, out_count, q, static_cast<uint32_t>(p1i), static_cast<uint16_t>(p2i),
                                  static_cast<uint8_t>(ti), LEG_2_V_MUL_P2_SUB_P1, 2U);
            }
        }
        if (p1 > T && fd2.try_div(p1 - T, q) && q >= 1ULL && q <= limit) {
            if (is_cheaply_reachable(q, pht_keys, d1ht_keys, d1ht_vals, d2_bloom, d3_bloom)) {
                emit_bridge_tuple(out, out_count, q, static_cast<uint32_t>(p1i), static_cast<uint16_t>(p2i),
                                  static_cast<uint8_t>(ti), LEG_2_P1_SUB_V_MUL_P2, 2U);
            }
        }
        uint64_t tp2 = 0;
        if (p2 >= 2ULL && mul_le_limit(T, p2, limit, tp2)) {
            if (tp2 <= limit - p1 &&
                is_cheaply_reachable(tp2 + p1, pht_keys, d1ht_keys, d1ht_vals, d2_bloom, d3_bloom)) {
                emit_bridge_tuple(out, out_count, tp2 + p1, static_cast<uint32_t>(p1i), static_cast<uint16_t>(p2i),
                                  static_cast<uint8_t>(ti), LEG_2_V_SUB_P1_DIV_P2, 2U);
            }
            if (tp2 > p1 &&
                is_cheaply_reachable(tp2 - p1, pht_keys, d1ht_keys, d1ht_vals, d2_bloom, d3_bloom)) {
                emit_bridge_tuple(out, out_count, tp2 - p1, static_cast<uint32_t>(p1i), static_cast<uint16_t>(p2i),
                                  static_cast<uint8_t>(ti), LEG_2_V_ADD_P1_DIV_P2, 2U);
            }
        }
    }
}

// Backward Gen 3: D1 peel + Quotient-Hub collisions q = round(T_i / m) for m in P U D1
__global__ void backward_gen_d1_quot_kernel(
    const uint64_t* __restrict__ targets,
    int n_t,
    const uint64_t* __restrict__ P,
    int n_p,
    const D1Rec* __restrict__ d1_sorted,
    uint32_t n_d1,
    uint32_t d1_stride,
    uint64_t limit,
    const uint64_t* __restrict__ pht_keys,
    const uint64_t* __restrict__ d1ht_keys,
    const uint32_t* __restrict__ d1ht_vals,
    const BloomBlock* __restrict__ d2_bloom,
    const BloomBlock* __restrict__ d3_bloom,
    BridgeTuple* __restrict__ out,
    uint32_t* __restrict__ out_count) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t n_d1_sub = (n_d1 + d1_stride - 1U) / d1_stride;
    uint32_t total = static_cast<uint32_t>(n_p) + n_d1_sub;
    if (tid >= total) return;

    bool is_p = (tid < static_cast<uint32_t>(n_p));
    uint64_t m = 0;
    uint32_t arg1 = 0xFFFFFFFFU;
    uint16_t arg2 = 0U;
    uint8_t m_cost = 0U;

    if (is_p) {
        m = P[tid];
        arg1 = 0xFFFFFFFFU;
        arg2 = static_cast<uint16_t>(tid);
        m_cost = 0U;
    } else {
        uint32_t d1_idx = (tid - static_cast<uint32_t>(n_p)) * d1_stride;
        if (d1_idx >= n_d1) return;
        m = d1_sorted[d1_idx].val;
        arg1 = d1_idx;
        arg2 = 0U;
        m_cost = 1U;
    }
    if (m < 2ULL) return;

    for (int ti = 0; ti < n_t; ++ti) {
        uint64_t T = targets[ti];

        // A) D1 additive/subtractive/div peels (only for D1 entries)
        if (!is_p) {
            auto chk_d1op = [&](uint64_t v, uint16_t subop) {
                if (v >= 1ULL && v <= limit &&
                    is_cheaply_reachable(v, pht_keys, d1ht_keys, d1ht_vals, d2_bloom, d3_bloom)) {
                    emit_bridge_tuple(out, out_count, v, arg1, subop,
                                      static_cast<uint8_t>(ti), LEG_2_V_OP_D1, 2U);
                }
            };
            if (T > m) chk_d1op(T - m, 0U);
            if (T <= limit - m) chk_d1op(T + m, 1U);
            if (m > T) chk_d1op(m - T, 2U);
            if ((T % m) == 0ULL) chk_d1op(T / m, 3U);
            uint64_t tm = 0;
            if (mul_le_limit(T, m, limit, tm)) chk_d1op(tm, 4U);
        }

        // B) Quotient-hub q0 = T/m and q0+1: emit when q is cheaply reachable AND r in {0, P, D1, D2_bloom}
        if (m <= T) {
            uint64_t q0 = T / m;
            for (int dq = 0; dq <= 1; ++dq) {
                uint64_t q = q0 + static_cast<uint64_t>(dq);
                if (q < 2ULL) continue;
                uint64_t prod = 0;
                if (!mul_le_limit(q, m, limit, prod)) continue;
                if (!is_cheaply_reachable(q, pht_keys, d1ht_keys, d1ht_vals, d2_bloom, d3_bloom)) continue;

                uint64_t r = (T >= prod) ? (T - prod) : (prod - T);
                uint8_t r_cost = 99U;
                uint32_t dummy = 0;
                if (r == 0ULL) {
                    r_cost = 0U;
                } else if (pht_contains(pht_keys, r)) {
                    r_cost = 1U;  // +1 op for +- r
                } else if (d1ht_lookup(d1ht_keys, d1ht_vals, r, dummy)) {
                    r_cost = 2U;  // 1 op for r + 1 op for +- r
                } else if (bloom_test(d2_bloom, kD2BloomBlocks, r)) {
                    r_cost = 3U;  // 2 ops for r + 1 op for +- r
                }
                if (r_cost <= 3U) {
                    uint8_t leg_cost = static_cast<uint8_t>(1U + m_cost + r_cost);
                    if (leg_cost <= 5U) {
                        emit_bridge_tuple(out, out_count, q, arg1, arg2,
                                          static_cast<uint8_t>(ti), LEG_2_V_MUL_M_PM_R, leg_cost);
                    }
                }
            }
        }
    }
}

// Extract sorted runs where the same bridge v hits >= 2 distinct targets in C_rem
__global__ void extract_multi_target_bridges_kernel(
    const BridgeTuple* __restrict__ sorted_tuples,
    uint32_t n_tuples,
    BridgeTuple* __restrict__ out_runs,
    uint32_t* __restrict__ out_count) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_tuples) return;

    // Only the start of each distinct v-run processes the run
    uint64_t v = sorted_tuples[i].v;
    if (i > 0U && sorted_tuples[i - 1U].v == v) return;

    uint32_t end = i + 1U;
    uint32_t tmask = (1U << sorted_tuples[i].target_idx);
    while (end < n_tuples && sorted_tuples[end].v == v && (end - i) < 64U) {
        tmask |= (1U << sorted_tuples[end].target_idx);
        ++end;
    }
    if (__popc(tmask) < 2) return;

    // Keep best (minimum leg_cost) tuple per distinct target_idx in this run
    uint32_t best_idx[8];
    uint8_t best_cost[8];
    for (int t = 0; t < 8; ++t) {
        best_idx[t] = 0xFFFFFFFFU;
        best_cost[t] = 255U;
    }
    for (uint32_t k = i; k < end; ++k) {
        uint8_t ti = sorted_tuples[k].target_idx;
        uint8_t lc = sorted_tuples[k].kind_cost & 0x0FU;
        if (ti < 8U && lc < best_cost[ti]) {
            best_cost[ti] = lc;
            best_idx[ti] = k;
        }
    }
    uint32_t n_keep = static_cast<uint32_t>(__popc(tmask));
    uint32_t base = atomicAdd(out_count, n_keep);
    if (base + n_keep > kMaxBridgeOut) return;
    uint32_t w = base;
    for (int t = 0; t < 8; ++t) {
        if (best_idx[t] != 0xFFFFFFFFU) {
            out_runs[w++] = sorted_tuples[best_idx[t]];
        }
    }
}

// ---------------- Forward Hcub Scoring Kernel ----------------

__global__ void score_d1_hcub_kernel(
    const uint64_t* __restrict__ targets,
    const uint8_t* __restrict__ cur_dists,
    int n_t,
    const uint64_t* __restrict__ P,
    int n_p,
    const D1Rec* __restrict__ d1_sorted,
    uint32_t n_d1,
    uint64_t limit,
    const uint64_t* __restrict__ pht_keys,
    const uint64_t* __restrict__ d1ht_keys,
    const uint32_t* __restrict__ d1ht_vals,
    const BloomBlock* __restrict__ d2_bloom,
    FwdScoreRec* __restrict__ out_recs,
    uint32_t* __restrict__ out_count) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_d1) return;
    const uint64_t v = d1_sorted[i].val;

    uint16_t gain = 0U;
    uint8_t helped = 0U;
    uint8_t nd[8];

    for (int ti = 0; ti < n_t; ++ti) {
        const uint64_t T = targets[ti];
        uint8_t cd = cur_dists[ti];
        uint8_t best = cd;

        if (v == T) {
            best = 0U;
        } else {
            uint32_t dummy = 0;
            // Check 1-op from {v} U P
            auto test_r = [&](uint64_t x, uint8_t base_c) {
                if (x == 0ULL || x > limit) return;
                if (base_c < best && pht_contains(pht_keys, x)) {
                    best = base_c;
                } else if (static_cast<uint8_t>(base_c + 1U) < best &&
                           d1ht_lookup(d1ht_keys, d1ht_vals, x, dummy)) {
                    best = static_cast<uint8_t>(base_c + 1U);
                } else if (static_cast<uint8_t>(base_c + 2U) < best &&
                           bloom_test(d2_bloom, kD2BloomBlocks, x)) {
                    best = static_cast<uint8_t>(base_c + 2U);
                }
            };

            if (T > v) test_r(T - v, 1U);
            if (T <= limit - v) test_r(T + v, 1U);
            if (v > T) test_r(v - T, 1U);
            if (v >= 2ULL && (T % v) == 0ULL) test_r(T / v, 1U);
            uint64_t tv = 0;
            if (v >= 2ULL && mul_le_limit(T, v, limit, tv)) test_r(tv, 1U);

            // Check v * p +- r (binary search P around T / v)
            if (best > 2U && v >= 2ULL && v <= T) {
                uint64_t q = T / v;
                int pos = lower_bound_u64(P, n_p, q);
                int lo = (pos > 0) ? (pos - 1) : 0;
                int hi = (pos < n_p) ? pos : (n_p - 1);
                for (int pi = lo; pi <= hi; ++pi) {
                    uint64_t prod = 0;
                    if (!mul_le_limit(v, P[pi], limit, prod)) continue;
                    if (prod == T) {
                        if (1U < best) best = 1U;
                    } else {
                        uint64_t r = (T > prod) ? (T - prod) : (prod - T);
                        test_r(r, 2U);
                    }
                }
            }

            // Check v * d1' +- r (binary search D1 around T / v, +-2 neighbors)
            if (best > 3U && v >= 2ULL && v <= T) {
                uint64_t q = T / v;
                int pos = lower_bound_d1(d1_sorted, static_cast<int>(n_d1), q);
                int lo = (pos >= 2) ? (pos - 2) : 0;
                int hi = (pos + 2 < static_cast<int>(n_d1)) ? (pos + 2) : (static_cast<int>(n_d1) - 1);
                for (int j = lo; j <= hi; ++j) {
                    uint64_t prod = 0;
                    if (!mul_le_limit(v, d1_sorted[j].val, limit, prod)) continue;
                    if (prod == T) {
                        if (2U < best) best = 2U;
                    } else {
                        uint64_t r = (T > prod) ? (T - prod) : (prod - T);
                        if (3U < best && pht_contains(pht_keys, r)) best = 3U;
                        else if (4U < best && d1ht_lookup(d1ht_keys, d1ht_vals, r, dummy)) best = 4U;
                    }
                }
            }
        }

        nd[ti] = best;
        if (best < cd) {
            gain += static_cast<uint16_t>(cd - best);
            ++helped;
        }
    }
    for (int ti = n_t; ti < 8; ++ti) nd[ti] = 0U;

    // Emit any candidate helping >= 2 targets OR gaining >= 2 total ops
    if (helped >= 2U || gain >= 2U) {
        uint32_t pos = atomicAdd(out_count, 1U);
        if (pos < kMaxFwdOut) {
            FwdScoreRec rec{};
            rec.d1_idx = i;
            rec.hcub_gain = gain;
            rec.targets_helped = helped;
            for (int t = 0; t < 8; ++t) rec.new_dists[t] = nd[t];
            out_recs[pos] = rec;
        }
    }
}


// ---------------- 4-Layer GPU Backward Peel Beam Kernels ----------------

static constexpr uint32_t kMaxPeelLayer = 4096U;
static constexpr uint32_t kMaxPeelCand  = 524288U;
static constexpr uint32_t kMaxPeelHits  = 16384U;

enum PeelOpCode : uint8_t {
    PEEL_SUB_P         = 0,  // Y = X - p        => X = Y + p          (+1)
    PEEL_ADD_P         = 1,  // Y = X + p        => X = Y - p          (+1)
    PEEL_RSUB_P        = 2,  // Y = p - X        => X = p - Y          (+1)
    PEEL_DIV_P         = 3,  // Y = X / p        => X = Y * p          (+1)
    PEEL_MUL_P         = 4,  // Y = X * p        => X = Y / p          (+1)
    PEEL_HORNER_SUB    = 5,  // q = X/p, r=P     => X = q*p + r        (+2)
    PEEL_HORNER_ADD    = 6,  // q = X/p+1, r=P   => X = q*p - r        (+2)
    PEEL_HORNER_D1_SUB = 7,  // q = X/p, r=D1    => X = q*p + d1       (+3)
    PEEL_HORNER_D1_ADD = 8,  // q = X/p+1, r=D1  => X = q*p - d1       (+3)
    PEEL_EXACT_DIV_ADD = 9,  // Y = X*p + p2     => X = (Y - p2) / p   (+2)
    PEEL_EXACT_DIV_SUB = 10, // Y = X*p - p2     => X = (Y + p2) / p   (+2)
    PEEL_D1_SUB        = 11, // Y = X - d1       => X = Y + d1         (+2)
    PEEL_D1_ADD        = 12, // Y = X + d1       => X = Y - d1         (+2)
    PEEL_D1_RSUB       = 13, // Y = d1 - X       => X = d1 - Y         (+2)
    PEEL_D1_DIV        = 14, // Y = X / d1       => X = Y * d1         (+2)
    PEEL_D1_HORNER_SUB = 15, // q = X/d1, r=P    => X = q*d1 + r       (+3)
    PEEL_D1_HORNER_ADD = 16  // q = X/d1+1, r=P  => X = q*d1 - r       (+3)
};

struct PeelNode {
    uint64_t val;
    uint32_t parent_idx;
    uint32_t aux_idx;
    uint16_t p_idx;
    uint8_t op_code;
    uint8_t cost;
};

struct PeelHit {
    uint64_t val;
    uint32_t parent_idx;
    uint32_t aux_idx;
    uint16_t p_idx;
    uint8_t op_code;
    uint8_t peel_cost;
    uint8_t hit_depth;  // 0:P, 1:D1, 2:D2_bloom
    uint8_t layer;
    uint16_t pad;
};

struct PeelValCostCmp {
    __host__ __device__ bool operator()(const PeelNode& a, const PeelNode& b) const {
        if (a.val != b.val) return a.val < b.val;
        return a.cost < b.cost;
    }
};

struct PeelValEq {
    __host__ __device__ bool operator()(const PeelNode& a, const PeelNode& b) const {
        return a.val == b.val;
    }
};

struct PeelScoreCmp {
    __host__ __device__ bool operator()(const PeelNode& a, const PeelNode& b) const {
#ifdef __CUDA_ARCH__
        int ba = (a.val == 0ULL) ? 0 : (64 - __clzll(static_cast<long long>(a.val)));
        int bb = (b.val == 0ULL) ? 0 : (64 - __clzll(static_cast<long long>(b.val)));
#else
        int ba = (a.val == 0ULL) ? 0 : (64 - __builtin_clzll(a.val));
        int bb = (b.val == 0ULL) ? 0 : (64 - __builtin_clzll(b.val));
#endif
        int sa = static_cast<int>(a.cost) * 11 + ba;
        int sb = static_cast<int>(b.cost) * 11 + bb;
        if (sa != sb) return sa < sb;
        return a.val < b.val;
    }
};

__device__ __forceinline__ void emit_peel_state(
    uint64_t Y,
    uint32_t parent_idx,
    uint16_t p_idx,
    uint32_t aux_idx,
    uint8_t op_code,
    uint8_t nc,
    uint8_t layer,
    int max_ops,
    bool push_cand,
    const uint64_t* __restrict__ pht_keys,
    const uint64_t* __restrict__ d1ht_keys,
    const uint32_t* __restrict__ d1ht_vals,
    const BloomBlock* __restrict__ d2_bloom,
    PeelNode* __restrict__ cand_out,
    uint32_t* __restrict__ cand_count,
    PeelHit* __restrict__ hits_out,
    uint32_t* __restrict__ hit_count) {
    if (Y == 0ULL) return;
    if (pht_contains(pht_keys, Y)) {
        if (static_cast<int>(nc) <= max_ops) {
            uint32_t pos = atomicAdd(hit_count, 1U);
            if (pos < kMaxPeelHits) {
                hits_out[pos] = PeelHit{Y, parent_idx, aux_idx, p_idx, op_code, nc, 0U, layer, 0U};
            }
        }
        return;  // already in P, no need to peel further
    }
    uint32_t d1_idx = 0;
    if (static_cast<int>(nc) + 1 <= max_ops && d1ht_lookup(d1ht_keys, d1ht_vals, Y, d1_idx)) {
        uint32_t pos = atomicAdd(hit_count, 1U);
        if (pos < kMaxPeelHits) {
            hits_out[pos] = PeelHit{Y, parent_idx, aux_idx, p_idx, op_code, nc, 1U, layer, 0U};
        }
    } else if (static_cast<int>(nc) + 2 <= max_ops && bloom_test(d2_bloom, kD2BloomBlocks, Y)) {
        uint32_t pos = atomicAdd(hit_count, 1U);
        if (pos < kMaxPeelHits) {
            hits_out[pos] = PeelHit{Y, parent_idx, aux_idx, p_idx, op_code, nc, 2U, layer, 0U};
        }
    }
    if (push_cand) {
        uint32_t pos = atomicAdd(cand_count, 1U);
        if (pos < kMaxPeelCand) {
            cand_out[pos] = PeelNode{Y, parent_idx, aux_idx, p_idx, op_code, nc};
        }
    }
}

__global__ void peel_expand_p_kernel(
    const PeelNode* __restrict__ in_nodes,
    int n_in,
    const uint64_t* __restrict__ P,
    const FastDiv64* __restrict__ fdiv,
    int n_p,
    uint64_t limit,
    uint8_t layer,
    int max_ops,
    int max_peel_cost,
    bool emit_next_layer,
    const uint64_t* __restrict__ pht_keys,
    const uint16_t* __restrict__ pht_idx,
    const uint64_t* __restrict__ d1ht_keys,
    const uint32_t* __restrict__ d1ht_vals,
    const BloomBlock* __restrict__ d2_bloom,
    PeelNode* __restrict__ cand_out,
    uint32_t* __restrict__ cand_count,
    PeelHit* __restrict__ hits_out,
    uint32_t* __restrict__ hit_count) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t total = static_cast<uint32_t>(n_in) * static_cast<uint32_t>(n_p);
    if (tid >= total) return;

    uint32_t si = tid / static_cast<uint32_t>(n_p);
    int pi = static_cast<int>(tid % static_cast<uint32_t>(n_p));
    uint64_t X = in_nodes[si].val;
    uint8_t c = in_nodes[si].cost;
    uint64_t p = P[pi];
    uint16_t p16 = static_cast<uint16_t>(pi);
    const FastDiv64 fd = fdiv[pi];

    bool allow_grow = emit_next_layer && (layer == 0U || (layer == 1U && static_cast<int>(c) <= 2));
    bool allow_shrink = emit_next_layer;

    // Cost +1 peels
    if (static_cast<int>(c) + 1 <= max_peel_cost) {
        uint8_t nc1 = static_cast<uint8_t>(c + 1U);
        bool push1_s = allow_shrink && (static_cast<int>(nc1) < max_peel_cost);
        bool push1_g = allow_grow && (static_cast<int>(nc1) < max_peel_cost);

        if (X > p) {
            emit_peel_state(X - p, si, p16, 0U, PEEL_SUB_P, nc1, layer, max_ops,
                            push1_s && (X - p < X), pht_keys, d1ht_keys, d1ht_vals, d2_bloom,
                            cand_out, cand_count, hits_out, hit_count);
        }
        if (X <= limit - p) {
            emit_peel_state(X + p, si, p16, 0U, PEEL_ADD_P, nc1, layer, max_ops,
                            push1_g, pht_keys, d1ht_keys, d1ht_vals, d2_bloom,
                            cand_out, cand_count, hits_out, hit_count);
        }
        if (p > X) {
            emit_peel_state(p - X, si, p16, 0U, PEEL_RSUB_P, nc1, layer, max_ops,
                            push1_s && (p - X < X), pht_keys, d1ht_keys, d1ht_vals, d2_bloom,
                            cand_out, cand_count, hits_out, hit_count);
        }
        if (p >= 2ULL && X >= p) {
            uint64_t q = 0;
            if (fd.try_div(X, q) && q > 0ULL) {
                emit_peel_state(q, si, p16, 0U, PEEL_DIV_P, nc1, layer, max_ops,
                                push1_s, pht_keys, d1ht_keys, d1ht_vals, d2_bloom,
                                cand_out, cand_count, hits_out, hit_count);
            }
        }
        if (p >= 2ULL) {
            uint64_t xp = 0;
            if (mul_le_limit(X, p, limit, xp)) {
                emit_peel_state(xp, si, p16, 0U, PEEL_MUL_P, nc1, layer, max_ops,
                                push1_g && (pi < 24), pht_keys, d1ht_keys, d1ht_vals, d2_bloom,
                                cand_out, cand_count, hits_out, hit_count);
            }
        }
    }

    // Cost +2/+3 Horner Quotient-Remainder peels (shrinking!)
    if (p >= 2ULL && X > p && static_cast<int>(c) + 2 <= max_peel_cost) {
        uint64_t q = X / p;
        uint64_t r = X - q * p;
        uint8_t nc2 = static_cast<uint8_t>(c + 2U);
        uint8_t nc3 = static_cast<uint8_t>(c + 3U);
        bool push2 = allow_shrink && (static_cast<int>(nc2) < max_peel_cost);
        bool push3 = allow_shrink && (static_cast<int>(nc3) < max_peel_cost);

        if (r > 0ULL && q > 0ULL) {
            uint16_t r_idx = 0;
            uint32_t d1_idx = 0;
            if (pht_lookup_idx(pht_keys, pht_idx, r, r_idx)) {
                emit_peel_state(q, si, p16, static_cast<uint32_t>(r_idx), PEEL_HORNER_SUB, nc2, layer, max_ops,
                                push2, pht_keys, d1ht_keys, d1ht_vals, d2_bloom,
                                cand_out, cand_count, hits_out, hit_count);
            } else if (static_cast<int>(nc3) <= max_peel_cost && d1ht_lookup(d1ht_keys, d1ht_vals, r, d1_idx)) {
                emit_peel_state(q, si, p16, d1_idx, PEEL_HORNER_D1_SUB, nc3, layer, max_ops,
                                push3, pht_keys, d1ht_keys, d1ht_vals, d2_bloom,
                                cand_out, cand_count, hits_out, hit_count);
            }

            uint64_t r2 = p - r;
            uint64_t q2 = q + 1ULL;
            uint64_t prod2 = 0;
            if (mul_le_limit(q2, p, limit, prod2)) {
                if (pht_lookup_idx(pht_keys, pht_idx, r2, r_idx)) {
                    emit_peel_state(q2, si, p16, static_cast<uint32_t>(r_idx), PEEL_HORNER_ADD, nc2, layer, max_ops,
                                    push2, pht_keys, d1ht_keys, d1ht_vals, d2_bloom,
                                    cand_out, cand_count, hits_out, hit_count);
                } else if (static_cast<int>(nc3) <= max_peel_cost && d1ht_lookup(d1ht_keys, d1ht_vals, r2, d1_idx)) {
                    emit_peel_state(q2, si, p16, d1_idx, PEEL_HORNER_D1_ADD, nc3, layer, max_ops,
                                    push3, pht_keys, d1ht_keys, d1ht_vals, d2_bloom,
                                    cand_out, cand_count, hits_out, hit_count);
                }
            }
        }
    }

    // Exact-division inverse peel for small p (Y = X * p +- p2 => X = (Y -+ p2) / p)
    if (p >= 2ULL && pi < 16 && layer <= 1U && static_cast<int>(c) + 2 <= max_peel_cost) {
        uint64_t xp = 0;
        if (mul_le_limit(X, p, limit, xp)) {
            uint8_t nc2 = static_cast<uint8_t>(c + 2U);
            bool push2 = allow_grow && (static_cast<int>(nc2) < max_peel_cost);
            int p2_lim = (n_p < 16) ? n_p : 16;
            for (int p2i = 0; p2i < p2_lim; ++p2i) {
                uint64_t p2 = P[p2i];
                if (xp <= limit - p2) {
                    emit_peel_state(xp + p2, si, p16, static_cast<uint32_t>(p2i), PEEL_EXACT_DIV_ADD, nc2, layer,
                                    max_ops, push2, pht_keys, d1ht_keys, d1ht_vals, d2_bloom,
                                    cand_out, cand_count, hits_out, hit_count);
                }
                if (xp > p2) {
                    emit_peel_state(xp - p2, si, p16, static_cast<uint32_t>(p2i), PEEL_EXACT_DIV_SUB, nc2, layer,
                                    max_ops, push2, pht_keys, d1ht_keys, d1ht_vals, d2_bloom,
                                    cand_out, cand_count, hits_out, hit_count);
                }
            }
        }
    }
}

// Layer-0 D1-peel kernel: peels T against ALL D1(P) (exact +-/, plus D1-Horner q=T/d1, r in P)
__global__ void peel_layer0_d1_kernel(
    uint64_t T,
    const D1Rec* __restrict__ D1,
    uint32_t n_d1,
    uint64_t limit,
    int max_ops,
    int max_peel_cost,
    bool emit_next_layer,
    const uint64_t* __restrict__ pht_keys,
    const uint16_t* __restrict__ pht_idx,
    const uint64_t* __restrict__ d1ht_keys,
    const uint32_t* __restrict__ d1ht_vals,
    const BloomBlock* __restrict__ d2_bloom,
    PeelNode* __restrict__ cand_out,
    uint32_t* __restrict__ cand_count,
    PeelHit* __restrict__ hits_out,
    uint32_t* __restrict__ hit_count) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_d1) return;
    uint64_t u = D1[idx].val;
    if (u == 0ULL) return;

    // 2-op peels (compute d1 + 1 op)
    if (2 <= max_peel_cost) {
        bool push2 = emit_next_layer && (2 < max_peel_cost);
        if (T > u) {
            emit_peel_state(T - u, 0U, 0U, idx, PEEL_D1_SUB, 2U, 0U, max_ops,
                            push2 && (T - u < (T >> 1)), pht_keys, d1ht_keys, d1ht_vals, d2_bloom,
                            cand_out, cand_count, hits_out, hit_count);
        }
        if (T <= limit - u) {
            emit_peel_state(T + u, 0U, 0U, idx, PEEL_D1_ADD, 2U, 0U, max_ops,
                            false, pht_keys, d1ht_keys, d1ht_vals, d2_bloom,
                            cand_out, cand_count, hits_out, hit_count);
        }
        if (u > T) {
            emit_peel_state(u - T, 0U, 0U, idx, PEEL_D1_RSUB, 2U, 0U, max_ops,
                            push2 && (u - T < (T >> 1)), pht_keys, d1ht_keys, d1ht_vals, d2_bloom,
                            cand_out, cand_count, hits_out, hit_count);
        }
        if (u >= 2ULL && T >= u && (T % u) == 0ULL) {
            emit_peel_state(T / u, 0U, 0U, idx, PEEL_D1_DIV, 2U, 0U, max_ops,
                            push2, pht_keys, d1ht_keys, d1ht_vals, d2_bloom,
                            cand_out, cand_count, hits_out, hit_count);
        }
    }

    // 3-op D1-Horner peel: q = T / d1, r = T % d1 in P => T = q * d1 +- r!
    if (u >= 2ULL && T > u && 3 <= max_peel_cost) {
        uint64_t q = T / u;
        uint64_t r = T - q * u;
        bool push3 = emit_next_layer && (3 < max_peel_cost);
        if (r > 0ULL && q > 0ULL) {
            uint16_t r_idx = 0;
            if (pht_lookup_idx(pht_keys, pht_idx, r, r_idx)) {
                emit_peel_state(q, 0U, r_idx, idx, PEEL_D1_HORNER_SUB, 3U, 0U, max_ops,
                                push3, pht_keys, d1ht_keys, d1ht_vals, d2_bloom,
                                cand_out, cand_count, hits_out, hit_count);
            }
            uint64_t r2 = u - r;
            uint64_t q2 = q + 1ULL;
            uint64_t prod2 = 0;
            if (mul_le_limit(q2, u, limit, prod2) && pht_lookup_idx(pht_keys, pht_idx, r2, r_idx)) {
                emit_peel_state(q2, 0U, r_idx, idx, PEEL_D1_HORNER_ADD, 3U, 0U, max_ops,
                                push3, pht_keys, d1ht_keys, d1ht_vals, d2_bloom,
                                cand_out, cand_count, hits_out, hit_count);
            }
        }
    }
}
}  // namespace

// ---------------- Engine Implementation ----------------

struct GpuHcubEngine::Impl {
    uint64_t* d_P = nullptr;
    FastDiv64* d_fdiv = nullptr;
    uint64_t* d_pht_keys = nullptr;
    uint16_t* d_pht_idx = nullptr;

    uint64_t* d_d1ht_keys = nullptr;
    uint32_t* d_d1ht_vals = nullptr;
    D1Rec* d_d1_arr = nullptr;
    uint32_t* d_d1_count = nullptr;

    BloomBlock* d_d2_bloom = nullptr;
    D2Rec* d_d2_mat = nullptr;
    uint32_t* d_d2_mat_count = nullptr;
    uint32_t* d_d2_buckets = nullptr;

    BloomBlock* d_d3_bloom = nullptr;

    uint64_t* d_targets = nullptr;
    uint8_t* d_cur_dists = nullptr;
    RawTargetHit* d_hits = nullptr;
    uint32_t* d_hit_count = nullptr;

    BridgeTuple* d_bridge_buf = nullptr;
    uint32_t* d_bridge_count = nullptr;
    BridgeTuple* d_bridge_out = nullptr;
    uint32_t* d_bridge_out_count = nullptr;

    FwdScoreRec* d_fwd_out = nullptr;
    uint32_t* d_fwd_count = nullptr;

    uint64_t* d_probe_q = nullptr;
    uint8_t* d_probe_out = nullptr;
    size_t probe_cap = 0;

    PeelNode* d_peel_in = nullptr;
    PeelNode* d_peel_cand = nullptr;
    uint32_t* d_peel_cand_count = nullptr;
    PeelHit* d_peel_hits = nullptr;
    uint32_t* d_peel_hit_count = nullptr;

    uint32_t cur_n_d1 = 0;
    uint32_t cur_n_d2_mat = 0;
};

GpuHcubEngine::GpuHcubEngine(int gpu_id) : impl_(std::make_unique<Impl>()), gpu_id_(gpu_id) {
    CUDA_CHECK(cudaSetDevice(gpu_id_));
    CUDA_CHECK(cudaMalloc(&impl_->d_P, kMaxP * sizeof(uint64_t)));
    CUDA_CHECK(cudaMalloc(&impl_->d_fdiv, kMaxP * sizeof(FastDiv64)));
    CUDA_CHECK(cudaMalloc(&impl_->d_pht_keys, kPhtCap * sizeof(uint64_t)));
    CUDA_CHECK(cudaMalloc(&impl_->d_pht_idx, kPhtCap * sizeof(uint16_t)));

    CUDA_CHECK(cudaMalloc(&impl_->d_d1ht_keys, kD1HtCap * sizeof(uint64_t)));
    CUDA_CHECK(cudaMalloc(&impl_->d_d1ht_vals, kD1HtCap * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&impl_->d_d1_arr, kMaxD1 * sizeof(D1Rec)));
    CUDA_CHECK(cudaMalloc(&impl_->d_d1_count, sizeof(uint32_t)));

    CUDA_CHECK(cudaMalloc(&impl_->d_d2_bloom, kD2BloomBlocks * sizeof(BloomBlock)));
    CUDA_CHECK(cudaMalloc(&impl_->d_d2_mat, kMaxD2Mat * sizeof(D2Rec)));
    CUDA_CHECK(cudaMalloc(&impl_->d_d2_mat_count, sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&impl_->d_d2_buckets, 64U * sizeof(uint32_t)));

    CUDA_CHECK(cudaMalloc(&impl_->d_d3_bloom, kD3BloomBlocks * sizeof(BloomBlock)));

    CUDA_CHECK(cudaMalloc(&impl_->d_targets, 16U * sizeof(uint64_t)));
    CUDA_CHECK(cudaMalloc(&impl_->d_cur_dists, 16U * sizeof(uint8_t)));
    CUDA_CHECK(cudaMalloc(&impl_->d_hits, kMaxTargetHits * sizeof(RawTargetHit)));
    CUDA_CHECK(cudaMalloc(&impl_->d_hit_count, sizeof(uint32_t)));

    CUDA_CHECK(cudaMalloc(&impl_->d_bridge_buf, kMaxBridgeTuples * sizeof(BridgeTuple)));
    CUDA_CHECK(cudaMalloc(&impl_->d_bridge_count, sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&impl_->d_bridge_out, kMaxBridgeOut * sizeof(BridgeTuple)));
    CUDA_CHECK(cudaMalloc(&impl_->d_bridge_out_count, sizeof(uint32_t)));

    CUDA_CHECK(cudaMalloc(&impl_->d_fwd_out, kMaxFwdOut * sizeof(FwdScoreRec)));
    CUDA_CHECK(cudaMalloc(&impl_->d_fwd_count, sizeof(uint32_t)));

    CUDA_CHECK(cudaMalloc(&impl_->d_peel_in, kMaxPeelLayer * sizeof(PeelNode)));
    CUDA_CHECK(cudaMalloc(&impl_->d_peel_cand, kMaxPeelCand * sizeof(PeelNode)));
    CUDA_CHECK(cudaMalloc(&impl_->d_peel_cand_count, sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&impl_->d_peel_hits, kMaxPeelHits * sizeof(PeelHit)));
    CUDA_CHECK(cudaMalloc(&impl_->d_peel_hit_count, sizeof(uint32_t)));
}

GpuHcubEngine::~GpuHcubEngine() {
    if (!impl_) return;
    cudaSetDevice(gpu_id_);
    if (impl_->d_P) cudaFree(impl_->d_P);
    if (impl_->d_fdiv) cudaFree(impl_->d_fdiv);
    if (impl_->d_pht_keys) cudaFree(impl_->d_pht_keys);
    if (impl_->d_pht_idx) cudaFree(impl_->d_pht_idx);
    if (impl_->d_d1ht_keys) cudaFree(impl_->d_d1ht_keys);
    if (impl_->d_d1ht_vals) cudaFree(impl_->d_d1ht_vals);
    if (impl_->d_d1_arr) cudaFree(impl_->d_d1_arr);
    if (impl_->d_d1_count) cudaFree(impl_->d_d1_count);
    if (impl_->d_d2_bloom) cudaFree(impl_->d_d2_bloom);
    if (impl_->d_d2_mat) cudaFree(impl_->d_d2_mat);
    if (impl_->d_d2_mat_count) cudaFree(impl_->d_d2_mat_count);
    if (impl_->d_d2_buckets) cudaFree(impl_->d_d2_buckets);
    if (impl_->d_d3_bloom) cudaFree(impl_->d_d3_bloom);
    if (impl_->d_targets) cudaFree(impl_->d_targets);
    if (impl_->d_cur_dists) cudaFree(impl_->d_cur_dists);
    if (impl_->d_hits) cudaFree(impl_->d_hits);
    if (impl_->d_hit_count) cudaFree(impl_->d_hit_count);
    if (impl_->d_bridge_buf) cudaFree(impl_->d_bridge_buf);
    if (impl_->d_bridge_count) cudaFree(impl_->d_bridge_count);
    if (impl_->d_bridge_out) cudaFree(impl_->d_bridge_out);
    if (impl_->d_bridge_out_count) cudaFree(impl_->d_bridge_out_count);
    if (impl_->d_fwd_out) cudaFree(impl_->d_fwd_out);
    if (impl_->d_fwd_count) cudaFree(impl_->d_fwd_count);
    if (impl_->d_probe_q) cudaFree(impl_->d_probe_q);
    if (impl_->d_probe_out) cudaFree(impl_->d_probe_out);
    if (impl_->d_peel_in) cudaFree(impl_->d_peel_in);
    if (impl_->d_peel_cand) cudaFree(impl_->d_peel_cand);
    if (impl_->d_peel_cand_count) cudaFree(impl_->d_peel_cand_count);
    if (impl_->d_peel_hits) cudaFree(impl_->d_peel_hits);
    if (impl_->d_peel_hit_count) cudaFree(impl_->d_peel_hit_count);
}

GpuTableStats GpuHcubEngine::build_tables(const std::vector<uint64_t>& pool_vals, uint64_t value_limit) {
    auto t0 = std::chrono::steady_clock::now();
    CUDA_CHECK(cudaSetDevice(gpu_id_));
    value_limit_ = value_limit;

    h_P_ = pool_vals;
    std::sort(h_P_.begin(), h_P_.end());
    h_P_.erase(std::unique(h_P_.begin(), h_P_.end()), h_P_.end());
    if (h_P_.size() > kMaxP) h_P_.resize(kMaxP);

    const int n_p = static_cast<int>(h_P_.size());
    h_P_set_.clear();
    h_P_set_.reserve(h_P_.size() * 2 + 16);
    h_P_fdiv_.resize(h_P_.size());
    for (int i = 0; i < n_p; ++i) {
        h_P_set_.insert(h_P_[i]);
        h_P_fdiv_[i] = make_fast_div64(h_P_[i], value_limit_);
    }

    CUDA_CHECK(cudaMemcpy(impl_->d_P, h_P_.data(), h_P_.size() * sizeof(uint64_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(impl_->d_fdiv, h_P_fdiv_.data(), h_P_fdiv_.size() * sizeof(FastDiv64), cudaMemcpyHostToDevice));

    CUDA_CHECK(cudaMemset(impl_->d_pht_keys, 0, kPhtCap * sizeof(uint64_t)));
    CUDA_CHECK(cudaMemset(impl_->d_d1ht_keys, 0, kD1HtCap * sizeof(uint64_t)));
    CUDA_CHECK(cudaMemset(impl_->d_d1_count, 0, sizeof(uint32_t)));
    CUDA_CHECK(cudaMemset(impl_->d_d2_bloom, 0, kD2BloomBlocks * sizeof(BloomBlock)));
    CUDA_CHECK(cudaMemset(impl_->d_d2_mat_count, 0, sizeof(uint32_t)));
    CUDA_CHECK(cudaMemset(impl_->d_d2_buckets, 0, 64U * sizeof(uint32_t)));
    CUDA_CHECK(cudaMemset(impl_->d_d3_bloom, 0, kD3BloomBlocks * sizeof(BloomBlock)));

    if (n_p > 0) {
        build_pht_kernel<<<(n_p + 127) / 128, 128>>>(impl_->d_P, n_p, impl_->d_pht_keys, impl_->d_pht_idx);
        int total_pairs = n_p * (n_p + 1) / 2;
        build_d1_kernel<<<(total_pairs + 255) / 256, 256>>>(
            impl_->d_P, impl_->d_fdiv, n_p, value_limit_,
            impl_->d_pht_keys, impl_->d_d1ht_keys, impl_->d_d1_arr, impl_->d_d1_count);
    }

    uint32_t n_d1_raw = 0;
    CUDA_CHECK(cudaMemcpy(&n_d1_raw, impl_->d_d1_count, sizeof(uint32_t), cudaMemcpyDeviceToHost));
    uint32_t n_d1 = std::min(n_d1_raw, kMaxD1);
    impl_->cur_n_d1 = n_d1;

    if (n_d1 > 0U) {
        thrust::device_ptr<D1Rec> dp_d1(impl_->d_d1_arr);
        thrust::sort(dp_d1, dp_d1 + n_d1, D1ValCmp{});

        // Reindex D1 hash table with sorted indices
        CUDA_CHECK(cudaMemset(impl_->d_d1ht_keys, 0, kD1HtCap * sizeof(uint64_t)));
        reindex_d1ht_kernel<<<(n_d1 + 255U) / 256U, 256U>>>(
            impl_->d_d1_arr, n_d1, impl_->d_d1ht_keys, impl_->d_d1ht_vals);

        // Build Full D2 Blocked Bloom + Stratified D2_mat
        build_d2_kernel<<<(n_d1 + 255U) / 256U, 256U>>>(
            impl_->d_d1_arr, n_d1, impl_->d_P, impl_->d_fdiv, n_p, value_limit_,
            impl_->d_d2_bloom, impl_->d_d2_mat, impl_->d_d2_mat_count, impl_->d_d2_buckets);
    }

    uint32_t n_d2_raw = 0;
    CUDA_CHECK(cudaMemcpy(&n_d2_raw, impl_->d_d2_mat_count, sizeof(uint32_t), cudaMemcpyDeviceToHost));
    uint32_t n_d2 = std::min(n_d2_raw, kMaxD2Mat);
    impl_->cur_n_d2_mat = n_d2;

    if (n_d2 > 0U) {
        thrust::device_ptr<D2Rec> dp_d2(impl_->d_d2_mat);
        thrust::sort(dp_d2, dp_d2 + n_d2, D2ValCmp{});

        // Build compact D3 Blocked Bloom (~35M ops max, < 6 ms on T4)
        uint32_t target_d2_rows = (n_p > 0) ? std::max(1U, 30000000U / static_cast<uint32_t>(n_p * 5)) : n_d2;
        uint32_t d3_stride = (n_d2 > target_d2_rows) ? ((n_d2 + target_d2_rows - 1U) / target_d2_rows) : 1U;
        uint32_t d3_threads = (n_d2 + d3_stride - 1U) / d3_stride;
        build_d3_bloom_kernel<<<(d3_threads + 255U) / 256U, 256U>>>(
            impl_->d_d2_mat, n_d2, d3_stride, impl_->d_P, impl_->d_fdiv, n_p, value_limit_,
            impl_->d_d3_bloom);
    }

    // Copy D1 and D2_mat to host for exact CPU witness recovery
    h_D1_.resize(n_d1);
    if (n_d1 > 0U) {
        CUDA_CHECK(cudaMemcpy(h_D1_.data(), impl_->d_d1_arr, n_d1 * sizeof(D1Rec), cudaMemcpyDeviceToHost));
    }
    h_D1_map_.clear();
    h_D1_map_.reserve(n_d1 * 2U + 16U);
    for (uint32_t i = 0; i < n_d1; ++i) {
        h_D1_map_[h_D1_[i].val] = i;
    }

    h_D2_mat_.resize(n_d2);
    if (n_d2 > 0U) {
        CUDA_CHECK(cudaMemcpy(h_D2_mat_.data(), impl_->d_d2_mat, n_d2 * sizeof(D2Rec), cudaMemcpyDeviceToHost));
    }
    h_D2_mat_map_.clear();
    h_D2_mat_map_.reserve(n_d2 * 2U + 16U);
    for (uint32_t i = 0; i < n_d2; ++i) {
        auto it = h_D2_mat_map_.find(h_D2_mat_[i].val);
        if (it == h_D2_mat_map_.end()) h_D2_mat_map_[h_D2_mat_[i].val] = i;
    }

    CUDA_CHECK(cudaDeviceSynchronize());
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return GpuTableStats{h_P_.size(), h_D1_.size(), h_D2_mat_.size(), ms};
}

void GpuHcubEngine::probe_d2_bloom(const std::vector<uint64_t>& queries, std::vector<uint8_t>& out_hits) {
    out_hits.assign(queries.size(), 0U);
    if (queries.empty()) return;
    CUDA_CHECK(cudaSetDevice(gpu_id_));
    if (queries.size() > impl_->probe_cap) {
        if (impl_->d_probe_q) cudaFree(impl_->d_probe_q);
        if (impl_->d_probe_out) cudaFree(impl_->d_probe_out);
        impl_->probe_cap = queries.size() * 2U;
        CUDA_CHECK(cudaMalloc(&impl_->d_probe_q, impl_->probe_cap * sizeof(uint64_t)));
        CUDA_CHECK(cudaMalloc(&impl_->d_probe_out, impl_->probe_cap * sizeof(uint8_t)));
    }
    CUDA_CHECK(cudaMemcpy(impl_->d_probe_q, queries.data(), queries.size() * sizeof(uint64_t), cudaMemcpyHostToDevice));
    uint32_t n = static_cast<uint32_t>(queries.size());
    probe_bloom_kernel<<<(n + 255U) / 256U, 256U>>>(
        impl_->d_d2_bloom, kD2BloomBlocks, impl_->d_probe_q, n, impl_->d_probe_out);
    CUDA_CHECK(cudaMemcpy(out_hits.data(), impl_->d_probe_out, queries.size() * sizeof(uint8_t), cudaMemcpyDeviceToHost));
}

void GpuHcubEngine::probe_d3_bloom(const std::vector<uint64_t>& queries, std::vector<uint8_t>& out_hits) {
    out_hits.assign(queries.size(), 0U);
    if (queries.empty()) return;
    CUDA_CHECK(cudaSetDevice(gpu_id_));
    if (queries.size() > impl_->probe_cap) {
        if (impl_->d_probe_q) cudaFree(impl_->d_probe_q);
        if (impl_->d_probe_out) cudaFree(impl_->d_probe_out);
        impl_->probe_cap = queries.size() * 2U;
        CUDA_CHECK(cudaMalloc(&impl_->d_probe_q, impl_->probe_cap * sizeof(uint64_t)));
        CUDA_CHECK(cudaMalloc(&impl_->d_probe_out, impl_->probe_cap * sizeof(uint8_t)));
    }
    CUDA_CHECK(cudaMemcpy(impl_->d_probe_q, queries.data(), queries.size() * sizeof(uint64_t), cudaMemcpyHostToDevice));
    uint32_t n = static_cast<uint32_t>(queries.size());
    probe_bloom_kernel<<<(n + 255U) / 256U, 256U>>>(
        impl_->d_d3_bloom, kD3BloomBlocks, impl_->d_probe_q, n, impl_->d_probe_out);
    CUDA_CHECK(cudaMemcpy(out_hits.data(), impl_->d_probe_out, queries.size() * sizeof(uint8_t), cudaMemcpyDeviceToHost));
}

// ---------------- Exact CPU Witness Resolvers ----------------

bool GpuHcubEngine::in_pool(uint64_t val) const {
    return h_P_set_.count(val) > 0;
}

void GpuHcubEngine::append_d1_step(uint32_t d1_idx, std::vector<StepOp>& steps) const {
    const D1Rec& r = h_D1_[d1_idx];
    steps.push_back(StepOp{static_cast<Op>(r.op), h_P_[r.ia], h_P_[r.ib], r.val});
}

void GpuHcubEngine::append_d2_rec_steps(const D2Rec& rec, std::vector<StepOp>& steps) const {
    append_d1_step(rec.d1_idx, steps);
    uint64_t u = h_D1_[rec.d1_idx].val;
    if (rec.mode == 6U) {
        steps.push_back(StepOp{OP_ADD, u, u, rec.val});
    } else if (rec.mode == 7U) {
        steps.push_back(StepOp{OP_MUL, u, u, rec.val});
    } else {
        uint64_t p = h_P_[rec.p_idx];
        switch (rec.mode) {
            case 0U: steps.push_back(StepOp{OP_ADD, u, p, rec.val}); break;
            case 1U: steps.push_back(StepOp{OP_SUB, u, p, rec.val}); break;
            case 2U: steps.push_back(StepOp{OP_SUB, p, u, rec.val}); break;
            case 3U: steps.push_back(StepOp{OP_MUL, u, p, rec.val}); break;
            case 4U: steps.push_back(StepOp{OP_DIV, u, p, rec.val}); break;
            case 5U: steps.push_back(StepOp{OP_DIV, p, u, rec.val}); break;
            default: break;
        }
    }
}

bool GpuHcubEngine::resolve_d1(uint64_t val, std::vector<StepOp>& steps) const {
    auto it = h_D1_map_.find(val);
    if (it == h_D1_map_.end()) return false;
    append_d1_step(it->second, steps);
    return true;
}

bool GpuHcubEngine::resolve_d2(uint64_t val, std::vector<StepOp>& steps) const {
    if (in_pool(val)) return true;
    if (resolve_d1(val, steps)) return true;
    auto itm = h_D2_mat_map_.find(val);
    if (itm != h_D2_mat_map_.end()) {
        append_d2_rec_steps(h_D2_mat_[itm->second], steps);
        return true;
    }
    // 100% exact P-peel into h_D1_map_
    const size_t n_p = h_P_.size();
    for (size_t i = 0; i < n_p; ++i) {
        uint64_t p = h_P_[i];
        if (val > p) {
            auto it = h_D1_map_.find(val - p);
            if (it != h_D1_map_.end()) {
                append_d1_step(it->second, steps);
                steps.push_back(StepOp{OP_ADD, val - p, p, val});
                return true;
            }
        }
        if (val <= value_limit_ - p) {
            auto it = h_D1_map_.find(val + p);
            if (it != h_D1_map_.end()) {
                append_d1_step(it->second, steps);
                steps.push_back(StepOp{OP_SUB, val + p, p, val});
                return true;
            }
        }
        if (p > val) {
            auto it = h_D1_map_.find(p - val);
            if (it != h_D1_map_.end()) {
                append_d1_step(it->second, steps);
                steps.push_back(StepOp{OP_SUB, p, p - val, val});
                return true;
            }
        }
        uint64_t q = 0;
        if (h_P_fdiv_[i].try_div(val, q) && q >= 1ULL) {
            auto it = h_D1_map_.find(q);
            if (it != h_D1_map_.end()) {
                append_d1_step(it->second, steps);
                steps.push_back(StepOp{OP_MUL, q, p, val});
                return true;
            }
        }
        uint64_t m = 0;
        if (mul_le_limit(val, p, value_limit_, m)) {
            auto it = h_D1_map_.find(m);
            if (it != h_D1_map_.end()) {
                append_d1_step(it->second, steps);
                steps.push_back(StepOp{OP_DIV, m, p, val});
                return true;
            }
        }
        if (p >= val && val > 0ULL && (p % val) == 0ULL) {
            auto it = h_D1_map_.find(p / val);
            if (it != h_D1_map_.end()) {
                append_d1_step(it->second, steps);
                steps.push_back(StepOp{OP_DIV, p, p / val, val});
                return true;
            }
        }
    }
    // Self-ops: u + u, u * u
    if ((val & 1ULL) == 0ULL) {
        auto it = h_D1_map_.find(val >> 1);
        if (it != h_D1_map_.end()) {
            append_d1_step(it->second, steps);
            steps.push_back(StepOp{OP_ADD, val >> 1, val >> 1, val});
            return true;
        }
    }
    uint64_t rt = static_cast<uint64_t>(std::sqrt(static_cast<long double>(val)));
    while (rt > 0ULL && rt * rt > val) --rt;
    while ((rt + 1ULL) <= val / (rt + 1ULL)) ++rt;
    if (rt > 0ULL && rt * rt == val) {
        auto it = h_D1_map_.find(rt);
        if (it != h_D1_map_.end()) {
            append_d1_step(it->second, steps);
            steps.push_back(StepOp{OP_MUL, rt, rt, val});
            return true;
        }
    }
    return false;
}

bool GpuHcubEngine::resolve_d3(uint64_t val, std::vector<StepOp>& steps) const {
    if (resolve_d2(val, steps)) return true;
    const size_t n_p = h_P_.size();
    for (size_t i = 0; i < n_p; ++i) {
        uint64_t p = h_P_[i];
        if (val > p) {
            auto it = h_D2_mat_map_.find(val - p);
            if (it != h_D2_mat_map_.end()) {
                append_d2_rec_steps(h_D2_mat_[it->second], steps);
                steps.push_back(StepOp{OP_ADD, val - p, p, val});
                return true;
            }
        }
        if (val <= value_limit_ - p) {
            auto it = h_D2_mat_map_.find(val + p);
            if (it != h_D2_mat_map_.end()) {
                append_d2_rec_steps(h_D2_mat_[it->second], steps);
                steps.push_back(StepOp{OP_SUB, val + p, p, val});
                return true;
            }
        }
        if (p > val) {
            auto it = h_D2_mat_map_.find(p - val);
            if (it != h_D2_mat_map_.end()) {
                append_d2_rec_steps(h_D2_mat_[it->second], steps);
                steps.push_back(StepOp{OP_SUB, p, p - val, val});
                return true;
            }
        }
        uint64_t q = 0;
        if (h_P_fdiv_[i].try_div(val, q) && q >= 1ULL) {
            auto it = h_D2_mat_map_.find(q);
            if (it != h_D2_mat_map_.end()) {
                append_d2_rec_steps(h_D2_mat_[it->second], steps);
                steps.push_back(StepOp{OP_MUL, q, p, val});
                return true;
            }
        }
        uint64_t m = 0;
        if (mul_le_limit(val, p, value_limit_, m)) {
            auto it = h_D2_mat_map_.find(m);
            if (it != h_D2_mat_map_.end()) {
                append_d2_rec_steps(h_D2_mat_[it->second], steps);
                steps.push_back(StepOp{OP_DIV, m, p, val});
                return true;
            }
        }
    }
    return false;
}

bool GpuHcubEngine::resolve_up_to_3(uint64_t val, std::vector<StepOp>& steps, int& out_cost) const {
    if (in_pool(val)) {
        out_cost = 0;
        return true;
    }
    size_t mark = steps.size();
    if (resolve_d1(val, steps)) {
        out_cost = 1;
        return true;
    }
    steps.resize(mark);
    if (resolve_d2(val, steps)) {
        out_cost = 2;
        return true;
    }
    steps.resize(mark);
    if (resolve_d3(val, steps)) {
        out_cost = 3;
        return true;
    }
    steps.resize(mark);
    return false;
}

// ---------------- Multi-Pattern Target Scan ----------------

void GpuHcubEngine::scan_targets(
    const std::vector<uint64_t>& targets,
    int max_ops_per_target,
    std::vector<std::vector<TargetChain>>& out_per_target) {
    const int n_t = std::min(static_cast<int>(targets.size()), 8);
    out_per_target.assign(static_cast<size_t>(n_t), {});
    if (n_t == 0) return;

    auto try_add_chain = [&](int ti, uint64_t T, const std::vector<StepOp>& raw_steps, uint8_t pat) {
        int net = 0;
        if (!verify_steps_from_pool(raw_steps, h_P_, value_limit_, net)) return;
        if (net > max_ops_per_target) return;
        bool has_T = in_pool(T);
        for (const auto& s : raw_steps) if (s.out == T) { has_T = true; break; }
        if (!has_T) return;
        auto& vec = out_per_target[static_cast<size_t>(ti)];
        // Deduplicate by final step & net_ops
        for (const auto& ex : vec) {
            if (ex.net_ops == net && ex.steps.size() == raw_steps.size() &&
                !ex.steps.empty() && !raw_steps.empty() &&
                ex.steps.back().a == raw_steps.back().a &&
                ex.steps.back().b == raw_steps.back().b &&
                ex.steps.back().op == raw_steps.back().op) {
                return;
            }
        }
        TargetChain tc;
        tc.target_idx = ti;
        tc.target_val = T;
        tc.steps = raw_steps;
        tc.net_ops = net;
        tc.pattern = pat;
        vec.push_back(std::move(tc));
    };

    // Fast CPU 0..2 op exact hits first
    for (int ti = 0; ti < n_t; ++ti) {
        uint64_t T = targets[ti];
        if (in_pool(T)) {
            try_add_chain(ti, T, {}, 0U);
            continue;
        }
        std::vector<StepOp> st;
        if (max_ops_per_target >= 1 && resolve_d1(T, st)) {
            try_add_chain(ti, T, st, 0U);
        }
        st.clear();
        if (max_ops_per_target >= 2 && resolve_d2(T, st)) {
            try_add_chain(ti, T, st, 1U);
        }
    }

    if (max_ops_per_target < 3 || h_P_.empty()) {
        for (auto& vec : out_per_target) {
            std::sort(vec.begin(), vec.end(), [](const TargetChain& a, const TargetChain& b) {
                return a.net_ops < b.net_ops;
            });
            if (vec.size() > 16U) vec.resize(16U);
        }
        return;
    }

    // Launch GPU multi-pattern scan kernels
    CUDA_CHECK(cudaSetDevice(gpu_id_));
    CUDA_CHECK(cudaMemcpy(impl_->d_targets, targets.data(), static_cast<size_t>(n_t) * sizeof(uint64_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(impl_->d_hit_count, 0, sizeof(uint32_t)));

    const int n_p = static_cast<int>(h_P_.size());
    const uint32_t n_d1 = impl_->cur_n_d1;
    const uint32_t n_d2 = impl_->cur_n_d2_mat;

    int pp_total = n_p * n_p;
    if (pp_total > 0) {
        scan_p_and_pp_kernel<<<(pp_total + 255) / 256, 256>>>(
            impl_->d_targets, n_t, max_ops_per_target,
            impl_->d_P, impl_->d_fdiv, n_p, value_limit_,
            impl_->d_d2_bloom, impl_->d_d3_bloom,
            impl_->d_hits, impl_->d_hit_count);
    }
    if (n_d1 > 0U) {
        scan_d1_patterns_kernel<<<(n_d1 + 255U) / 256U, 256U>>>(
            impl_->d_targets, n_t, max_ops_per_target,
            impl_->d_d1_arr, n_d1, value_limit_,
            impl_->d_pht_keys, impl_->d_d1ht_keys, impl_->d_d1ht_vals,
            impl_->d_d2_bloom, impl_->d_hits, impl_->d_hit_count);
    }
    if (n_d2 > 0U && max_ops_per_target >= 4) {
        scan_d2_mat_patterns_kernel<<<(n_d2 + 255U) / 256U, 256U>>>(
            impl_->d_targets, n_t, max_ops_per_target,
            impl_->d_d2_mat, n_d2, impl_->d_P, n_p, value_limit_,
            impl_->d_pht_keys, impl_->d_d1ht_keys, impl_->d_d1ht_vals,
            impl_->d_d2_bloom, impl_->d_hits, impl_->d_hit_count);
    }

    uint32_t n_hits_raw = 0;
    CUDA_CHECK(cudaMemcpy(&n_hits_raw, impl_->d_hit_count, sizeof(uint32_t), cudaMemcpyDeviceToHost));
    uint32_t n_hits = std::min(n_hits_raw, kMaxTargetHits);

    std::vector<RawTargetHit> h_hits(n_hits);
    if (n_hits > 0U) {
        CUDA_CHECK(cudaMemcpy(h_hits.data(), impl_->d_hits, n_hits * sizeof(RawTargetHit), cudaMemcpyDeviceToHost));
    }

    // Sort hits by (target_idx, est_cost) so cheapest hits verify first
    std::sort(h_hits.begin(), h_hits.end(), [](const RawTargetHit& a, const RawTargetHit& b) {
        if (a.target_idx != b.target_idx) return a.target_idx < b.target_idx;
        return a.est_cost < b.est_cost;
    });

    std::array<int, 8> verified_per_t{};
    std::array<int, 8> best_ops_per_t{};
    best_ops_per_t.fill(max_ops_per_target + 1);
    for (int ti = 0; ti < n_t; ++ti) {
        for (const auto& c : out_per_target[static_cast<size_t>(ti)]) {
            if (c.net_ops < best_ops_per_t[ti]) best_ops_per_t[ti] = c.net_ops;
        }
    }

    std::vector<StepOp> steps;
    steps.reserve(12);

    for (const auto& h : h_hits) {
        int ti = h.target_idx;
        if (ti < 0 || ti >= n_t) continue;
        if (verified_per_t[ti] >= 24 && h.est_cost > best_ops_per_t[ti] + 1) continue;
        if (h.est_cost > best_ops_per_t[ti] + 2) continue;

        uint64_t T = targets[ti];
        steps.clear();
        bool ok = false;
        uint8_t pat = 2U;

        if (h.kind == HIT_D3_CHAIN) {
            pat = 2U;
            if (resolve_d2(h.aux_val, steps)) {
                uint64_t p = h_P_[h.idx1];
                uint64_t x = h.aux_val;
                switch (h.submode) {
                    case 0U: steps.push_back(StepOp{OP_ADD, x, p, T}); ok = true; break;
                    case 1U: steps.push_back(StepOp{OP_SUB, x, p, T}); ok = true; break;
                    case 2U: steps.push_back(StepOp{OP_SUB, p, x, T}); ok = true; break;
                    case 3U: steps.push_back(StepOp{OP_MUL, x, p, T}); ok = true; break;
                    case 4U: steps.push_back(StepOp{OP_DIV, x, p, T}); ok = true; break;
                    default: break;
                }
            }
        } else if (h.kind == HIT_P_PEEL_D3) {
            pat = 2U;
            if (resolve_d3(h.aux_val, steps)) {
                uint64_t p = h_P_[h.idx1];
                uint64_t x = h.aux_val;
                switch (h.submode) {
                    case 0U: steps.push_back(StepOp{OP_ADD, x, p, T}); ok = true; break;
                    case 1U: steps.push_back(StepOp{OP_SUB, x, p, T}); ok = true; break;
                    case 2U: steps.push_back(StepOp{OP_SUB, p, x, T}); ok = true; break;
                    case 3U: steps.push_back(StepOp{OP_MUL, x, p, T}); ok = true; break;
                    case 4U: steps.push_back(StepOp{OP_DIV, x, p, T}); ok = true; break;
                    default: break;
                }
            }
        } else if (h.kind == HIT_D3_TREE) {
            pat = 3U;
            append_d1_step(h.idx1, steps);
            append_d1_step(h.idx2, steps);
            uint64_t u = h_D1_[h.idx1].val;
            uint64_t x = h_D1_[h.idx2].val;
            switch (h.submode) {
                case 0U: steps.push_back(StepOp{OP_ADD, u, x, T}); ok = true; break;
                case 1U: steps.push_back(StepOp{OP_SUB, x, u, T}); ok = true; break;
                case 3U: steps.push_back(StepOp{OP_MUL, u, x, T}); ok = true; break;
                case 4U: steps.push_back(StepOp{OP_DIV, x, u, T}); ok = true; break;
                default: break;
            }
        } else if (h.kind == HIT_D2_OP_D1) {
            pat = 4U;
            if (resolve_d2(h.aux_val, steps)) {
                append_d1_step(h.idx1, steps);
                uint64_t u = h_D1_[h.idx1].val;
                uint64_t x = h.aux_val;
                switch (h.submode) {
                    case 0U: steps.push_back(StepOp{OP_ADD, x, u, T}); ok = true; break;
                    case 1U: steps.push_back(StepOp{OP_SUB, x, u, T}); ok = true; break;
                    case 2U: steps.push_back(StepOp{OP_SUB, u, x, T}); ok = true; break;
                    case 3U: steps.push_back(StepOp{OP_MUL, x, u, T}); ok = true; break;
                    case 4U: steps.push_back(StepOp{OP_DIV, x, u, T}); ok = true; break;
                    default: break;
                }
            }
        } else if (h.kind == HIT_PP_PEEL_D2) {
            pat = (h.submode == 3U || h.submode == 4U) ? 9U : 5U;
            if (resolve_d2(h.aux_val, steps)) {
                uint64_t p1 = h_P_[h.idx1];
                uint64_t p2 = h_P_[h.idx2];
                uint64_t x = h.aux_val;
                uint64_t mid = 0;
                switch (h.submode) {
                    case 0U:
                        if (eval_op(OP_MUL, x, p2, value_limit_, mid)) {
                            steps.push_back(StepOp{OP_MUL, x, p2, mid});
                            steps.push_back(StepOp{OP_ADD, mid, p1, T});
                            ok = true;
                        }
                        break;
                    case 1U:
                        if (eval_op(OP_MUL, x, p2, value_limit_, mid)) {
                            steps.push_back(StepOp{OP_MUL, x, p2, mid});
                            steps.push_back(StepOp{OP_SUB, mid, p1, T});
                            ok = true;
                        }
                        break;
                    case 2U:
                        if (eval_op(OP_MUL, x, p2, value_limit_, mid)) {
                            steps.push_back(StepOp{OP_MUL, x, p2, mid});
                            steps.push_back(StepOp{OP_SUB, p1, mid, T});
                            ok = true;
                        }
                        break;
                    case 3U:
                        if (eval_op(OP_SUB, x, p1, value_limit_, mid)) {
                            steps.push_back(StepOp{OP_SUB, x, p1, mid});
                            steps.push_back(StepOp{OP_DIV, mid, p2, T});
                            ok = true;
                        }
                        break;
                    case 4U:
                        if (eval_op(OP_ADD, x, p1, value_limit_, mid)) {
                            steps.push_back(StepOp{OP_ADD, x, p1, mid});
                            steps.push_back(StepOp{OP_DIV, mid, p2, T});
                            ok = true;
                        }
                        break;
                    case 5U:
                        if (eval_op(OP_SUB, x, p1, value_limit_, mid)) {
                            steps.push_back(StepOp{OP_SUB, x, p1, mid});
                            steps.push_back(StepOp{OP_MUL, mid, p2, T});
                            ok = true;
                        }
                        break;
                    case 6U:
                        if (eval_op(OP_ADD, x, p1, value_limit_, mid)) {
                            steps.push_back(StepOp{OP_ADD, x, p1, mid});
                            steps.push_back(StepOp{OP_MUL, mid, p2, T});
                            ok = true;
                        }
                        break;
                    default: break;
                }
            }
        } else if (h.kind == HIT_D1_MUL_D1) {
            pat = 6U;
            uint64_t u = h_D1_[h.idx1].val;
            uint64_t v = h_D1_[h.idx2].val;
            uint64_t prod = 0;
            if (mul_le_limit(u, v, value_limit_, prod)) {
                append_d1_step(h.idx1, steps);
                append_d1_step(h.idx2, steps);
                steps.push_back(StepOp{OP_MUL, u, v, prod});
                uint64_t r = h.aux_val;
                if (resolve_d2(r, steps)) {
                    if (T > prod) steps.push_back(StepOp{OP_ADD, prod, r, T});
                    else steps.push_back(StepOp{OP_SUB, prod, r, T});
                    ok = true;
                }
            }
        } else if (h.kind == HIT_D2_MUL_P) {
            pat = 7U;
            const D2Rec& d2 = h_D2_mat_[h.idx1];
            uint64_t p = h_P_[h.idx2];
            uint64_t prod = 0;
            if (mul_le_limit(d2.val, p, value_limit_, prod)) {
                append_d2_rec_steps(d2, steps);
                steps.push_back(StepOp{OP_MUL, d2.val, p, prod});
                uint64_t r = h.aux_val;
                if (resolve_d2(r, steps)) {
                    if (T > prod) steps.push_back(StepOp{OP_ADD, prod, r, T});
                    else steps.push_back(StepOp{OP_SUB, prod, r, T});
                    ok = true;
                }
            }
        } else if (h.kind == HIT_D2_PM_D2) {
            pat = 8U;
            const D2Rec& d2 = h_D2_mat_[h.idx1];
            if (resolve_d2(h.aux_val, steps)) {
                append_d2_rec_steps(d2, steps);
                if (h.submode == 0U) steps.push_back(StepOp{OP_ADD, d2.val, h.aux_val, T});
                else if (h.submode == 1U) steps.push_back(StepOp{OP_SUB, h.aux_val, d2.val, T});
                else steps.push_back(StepOp{OP_SUB, d2.val, h.aux_val, T});
                ok = true;
            }
        } else if (h.kind == HIT_EXACT_DIV_D2) {
            pat = 9U;
            const D2Rec& d2 = h_D2_mat_[h.idx1];
            uint64_t p = h_P_[h.idx2];
            uint64_t r = h.aux_val;
            if (resolve_d2(r, steps)) {
                append_d2_rec_steps(d2, steps);
                uint64_t num = 0;
                bool is_sub = (h.submode & 1U) != 0U;
                Op op1 = is_sub ? OP_SUB : OP_ADD;
                if (eval_op(op1, d2.val, r, value_limit_, num)) {
                    steps.push_back(StepOp{op1, d2.val, r, num});
                    steps.push_back(StepOp{OP_DIV, num, p, T});
                    ok = true;
                }
            }
        }

        if (ok) {
            size_t before = out_per_target[static_cast<size_t>(ti)].size();
            try_add_chain(ti, T, steps, pat);
            if (out_per_target[static_cast<size_t>(ti)].size() > before) {
                ++verified_per_t[ti];
                int nops = out_per_target[static_cast<size_t>(ti)].back().net_ops;
                if (nops < best_ops_per_t[ti]) best_ops_per_t[ti] = nops;
            }
        }
    }

    for (auto& vec : out_per_target) {
        std::sort(vec.begin(), vec.end(), [](const TargetChain& a, const TargetChain& b) {
            if (a.net_ops != b.net_ops) return a.net_ops < b.net_ops;
            return a.pattern < b.pattern;
        });
        if (vec.size() > 16U) vec.resize(16U);
    }
}

// ---------------- Backward Cone Intersection ----------------

void GpuHcubEngine::find_backward_bridges(
    const std::vector<uint64_t>& targets,
    const std::vector<int>& cur_dists,
    std::vector<MultiBridgeProposal>& out_bridges) {
    out_bridges.clear();
    const int n_t = std::min(static_cast<int>(targets.size()), 8);
    if (n_t < 2 || h_P_.empty()) return;

    CUDA_CHECK(cudaSetDevice(gpu_id_));
    CUDA_CHECK(cudaMemcpy(impl_->d_targets, targets.data(), static_cast<size_t>(n_t) * sizeof(uint64_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(impl_->d_bridge_count, 0, sizeof(uint32_t)));
    CUDA_CHECK(cudaMemset(impl_->d_bridge_out_count, 0, sizeof(uint32_t)));

    const int n_p = static_cast<int>(h_P_.size());
    const uint32_t n_d1 = impl_->cur_n_d1;

    int pp_total = n_p * n_p;
    backward_gen_pp_kernel<<<(pp_total + 255) / 256, 256>>>(
        impl_->d_targets, n_t, impl_->d_P, impl_->d_fdiv, n_p, value_limit_,
        impl_->d_pht_keys, impl_->d_d1ht_keys, impl_->d_d1ht_vals,
        impl_->d_d2_bloom, impl_->d_d3_bloom,
        impl_->d_bridge_buf, impl_->d_bridge_count);

    // Subsample D1 to <= 8192 stratified values for D1-peel + quotient-hub collisions
    uint32_t d1_stride = (n_d1 > 8192U) ? ((n_d1 + 8191U) / 8192U) : 1U;
    uint32_t n_d1_sub = (n_d1 > 0U) ? ((n_d1 + d1_stride - 1U) / d1_stride) : 0U;
    uint32_t q_total = static_cast<uint32_t>(n_p) + n_d1_sub;
    if (q_total > 0U) {
        backward_gen_d1_quot_kernel<<<(q_total + 255U) / 256U, 256U>>>(
            impl_->d_targets, n_t, impl_->d_P, n_p, impl_->d_d1_arr, n_d1, d1_stride, value_limit_,
            impl_->d_pht_keys, impl_->d_d1ht_keys, impl_->d_d1ht_vals,
            impl_->d_d2_bloom, impl_->d_d3_bloom,
            impl_->d_bridge_buf, impl_->d_bridge_count);
    }

    uint32_t n_tuples_raw = 0;
    CUDA_CHECK(cudaMemcpy(&n_tuples_raw, impl_->d_bridge_count, sizeof(uint32_t), cudaMemcpyDeviceToHost));
    uint32_t n_tuples = std::min(n_tuples_raw, kMaxBridgeTuples);
    if (n_tuples < 2U) return;

    thrust::device_ptr<BridgeTuple> dp_bt(impl_->d_bridge_buf);
    thrust::sort(dp_bt, dp_bt + n_tuples, BridgeTupleCmp{});

    extract_multi_target_bridges_kernel<<<(n_tuples + 255U) / 256U, 256U>>>(
        impl_->d_bridge_buf, n_tuples, impl_->d_bridge_out, impl_->d_bridge_out_count);

    uint32_t n_out_raw = 0;
    CUDA_CHECK(cudaMemcpy(&n_out_raw, impl_->d_bridge_out_count, sizeof(uint32_t), cudaMemcpyDeviceToHost));
    uint32_t n_out = std::min(n_out_raw, kMaxBridgeOut);
    if (n_out < 2U) return;

    std::vector<BridgeTuple> h_out(n_out);
    CUDA_CHECK(cudaMemcpy(h_out.data(), impl_->d_bridge_out, n_out * sizeof(BridgeTuple), cudaMemcpyDeviceToHost));

    // Group by bridge value v
    std::unordered_map<uint64_t, std::vector<BridgeTuple>> groups;
    for (const auto& t : h_out) groups[t.v].push_back(t);

    // Pre-build extended pool check helper
    for (auto& kv : groups) {
        uint64_t v = kv.first;
        auto& tuples = kv.second;
        if (tuples.size() < 2U) continue;

        // Verify bridge v is truly reachable in <= 3 ops from P
        std::vector<StepOp> b_steps;
        int b_cost = 0;
        if (!resolve_up_to_3(v, b_steps, b_cost)) continue;
        if (b_cost <= 0) continue;

        // Reconstruct exact verified legs from P U {v}
        std::vector<uint64_t> pv_pool = h_P_;
        pv_pool.push_back(v);
        std::sort(pv_pool.begin(), pv_pool.end());
        pv_pool.erase(std::unique(pv_pool.begin(), pv_pool.end()), pv_pool.end());

        std::vector<BridgeLeg> verified_legs;
        std::array<uint8_t, 8> seen_t{};

        for (const auto& bt : tuples) {
            int ti = bt.target_idx;
            if (ti < 0 || ti >= n_t || seen_t[ti]) continue;
            uint64_t T = targets[ti];
            uint8_t kind = bt.kind_cost >> 4;
            std::vector<StepOp> lsteps;
            bool lok = false;

            switch (kind) {
                case LEG_1_V_ADD_P:
                    lsteps.push_back(StepOp{OP_ADD, v, h_P_[bt.arg1], T});
                    lok = true;
                    break;
                case LEG_1_V_SUB_P:
                    lsteps.push_back(StepOp{OP_SUB, v, h_P_[bt.arg1], T});
                    lok = true;
                    break;
                case LEG_1_P_SUB_V:
                    lsteps.push_back(StepOp{OP_SUB, h_P_[bt.arg1], v, T});
                    lok = true;
                    break;
                case LEG_1_V_MUL_P:
                    lsteps.push_back(StepOp{OP_MUL, v, h_P_[bt.arg1], T});
                    lok = true;
                    break;
                case LEG_1_V_DIV_P:
                    lsteps.push_back(StepOp{OP_DIV, v, h_P_[bt.arg1], T});
                    lok = true;
                    break;
                case LEG_2_V_MUL_P2_ADD_P1: {
                    uint64_t mid = 0;
                    if (mul_le_limit(v, h_P_[bt.arg2], value_limit_, mid)) {
                        lsteps.push_back(StepOp{OP_MUL, v, h_P_[bt.arg2], mid});
                        lsteps.push_back(StepOp{OP_ADD, mid, h_P_[bt.arg1], T});
                        lok = true;
                    }
                    break;
                }
                case LEG_2_V_MUL_P2_SUB_P1: {
                    uint64_t mid = 0;
                    if (mul_le_limit(v, h_P_[bt.arg2], value_limit_, mid)) {
                        lsteps.push_back(StepOp{OP_MUL, v, h_P_[bt.arg2], mid});
                        lsteps.push_back(StepOp{OP_SUB, mid, h_P_[bt.arg1], T});
                        lok = true;
                    }
                    break;
                }
                case LEG_2_P1_SUB_V_MUL_P2: {
                    uint64_t mid = 0;
                    if (mul_le_limit(v, h_P_[bt.arg2], value_limit_, mid)) {
                        lsteps.push_back(StepOp{OP_MUL, v, h_P_[bt.arg2], mid});
                        lsteps.push_back(StepOp{OP_SUB, h_P_[bt.arg1], mid, T});
                        lok = true;
                    }
                    break;
                }
                case LEG_2_V_SUB_P1_DIV_P2: {
                    uint64_t mid = 0;
                    if (eval_op(OP_SUB, v, h_P_[bt.arg1], value_limit_, mid)) {
                        lsteps.push_back(StepOp{OP_SUB, v, h_P_[bt.arg1], mid});
                        lsteps.push_back(StepOp{OP_DIV, mid, h_P_[bt.arg2], T});
                        lok = true;
                    }
                    break;
                }
                case LEG_2_V_ADD_P1_DIV_P2: {
                    uint64_t mid = 0;
                    if (eval_op(OP_ADD, v, h_P_[bt.arg1], value_limit_, mid)) {
                        lsteps.push_back(StepOp{OP_ADD, v, h_P_[bt.arg1], mid});
                        lsteps.push_back(StepOp{OP_DIV, mid, h_P_[bt.arg2], T});
                        lok = true;
                    }
                    break;
                }
                case LEG_2_V_OP_D1: {
                    if (bt.arg1 < h_D1_.size()) {
                        append_d1_step(bt.arg1, lsteps);
                        uint64_t u = h_D1_[bt.arg1].val;
                        switch (bt.arg2) {
                            case 0U: lsteps.push_back(StepOp{OP_ADD, v, u, T}); lok = true; break;
                            case 1U: lsteps.push_back(StepOp{OP_SUB, v, u, T}); lok = true; break;
                            case 2U: lsteps.push_back(StepOp{OP_SUB, u, v, T}); lok = true; break;
                            case 3U: lsteps.push_back(StepOp{OP_MUL, v, u, T}); lok = true; break;
                            case 4U: lsteps.push_back(StepOp{OP_DIV, v, u, T}); lok = true; break;
                            default: break;
                        }
                    }
                    break;
                }
                case LEG_2_V_MUL_M_PM_R: {
                    uint64_t m = 0;
                    if (bt.arg1 == 0xFFFFFFFFU) {
                        m = h_P_[bt.arg2];
                    } else if (bt.arg1 < h_D1_.size()) {
                        append_d1_step(bt.arg1, lsteps);
                        m = h_D1_[bt.arg1].val;
                    } else {
                        break;
                    }
                    uint64_t prod = 0;
                    if (!mul_le_limit(v, m, value_limit_, prod)) break;
                    lsteps.push_back(StepOp{OP_MUL, v, m, prod});
                    if (prod == T) {
                        lok = true;
                    } else {
                        uint64_t r = (T > prod) ? (T - prod) : (prod - T);
                        if (resolve_d2(r, lsteps)) {
                            if (T > prod) lsteps.push_back(StepOp{OP_ADD, prod, r, T});
                            else lsteps.push_back(StepOp{OP_SUB, prod, r, T});
                            lok = true;
                        }
                    }
                    break;
                }
                default: break;
            }

            if (!lok) continue;
            int net_leg = 0;
            if (!verify_steps_from_pool(lsteps, pv_pool, value_limit_, net_leg)) continue;
            if (lsteps.empty() || lsteps.back().out != T) continue;

            // Only include leg if it actually beats or matches current distance for target ti
            int cd = (ti < static_cast<int>(cur_dists.size())) ? cur_dists[ti] : 6;
            if (net_leg < cd) {
                seen_t[ti] = 1U;
                BridgeLeg bl;
                bl.target_idx = ti;
                bl.target_val = T;
                bl.leg_ops = net_leg;
                bl.leg_steps = std::move(lsteps);
                verified_legs.push_back(std::move(bl));
            }
        }

        if (verified_legs.size() >= 2U) {
            int gain = -b_cost;
            for (const auto& bl : verified_legs) {
                int cd = (bl.target_idx < static_cast<int>(cur_dists.size())) ? cur_dists[bl.target_idx] : 6;
                gain += (cd - bl.leg_ops);
            }
            if (gain >= 0) {
                MultiBridgeProposal mbp;
                mbp.bridge_val = v;
                mbp.bridge_ops = b_cost;
                mbp.bridge_steps = std::move(b_steps);
                mbp.legs = std::move(verified_legs);
                mbp.total_gain = gain;
                mbp.from_backward = true;
                out_bridges.push_back(std::move(mbp));
            }
        }
    }

    std::sort(out_bridges.begin(), out_bridges.end(),
              [](const MultiBridgeProposal& a, const MultiBridgeProposal& b) {
                  if (a.total_gain != b.total_gain) return a.total_gain > b.total_gain;
                  if (a.legs.size() != b.legs.size()) return a.legs.size() > b.legs.size();
                  return a.bridge_ops < b.bridge_ops;
              });
    if (out_bridges.size() > 64U) out_bridges.resize(64U);
}

// ---------------- Forward Hcub Scoring ----------------

void GpuHcubEngine::score_d1_hcub(
    const std::vector<uint64_t>& targets,
    const std::vector<int>& cur_dists,
    std::vector<ForwardBridgeProposal>& out_proposals) {
    out_proposals.clear();
    const int n_t = std::min(static_cast<int>(targets.size()), 8);
    const uint32_t n_d1 = impl_->cur_n_d1;
    if (n_t == 0 || n_d1 == 0U || h_P_.empty()) return;

    uint8_t h_cd[8] = {6, 6, 6, 6, 6, 6, 6, 6};
    for (int i = 0; i < n_t; ++i) {
        int d = (i < static_cast<int>(cur_dists.size())) ? cur_dists[i] : 6;
        h_cd[i] = static_cast<uint8_t>(std::max(0, std::min(d, 15)));
    }

    CUDA_CHECK(cudaSetDevice(gpu_id_));
    CUDA_CHECK(cudaMemcpy(impl_->d_targets, targets.data(), static_cast<size_t>(n_t) * sizeof(uint64_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(impl_->d_cur_dists, h_cd, 8U * sizeof(uint8_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(impl_->d_fwd_count, 0, sizeof(uint32_t)));

    score_d1_hcub_kernel<<<(n_d1 + 255U) / 256U, 256U>>>(
        impl_->d_targets, impl_->d_cur_dists, n_t,
        impl_->d_P, static_cast<int>(h_P_.size()),
        impl_->d_d1_arr, n_d1, value_limit_,
        impl_->d_pht_keys, impl_->d_d1ht_keys, impl_->d_d1ht_vals,
        impl_->d_d2_bloom, impl_->d_fwd_out, impl_->d_fwd_count);

    uint32_t n_raw = 0;
    CUDA_CHECK(cudaMemcpy(&n_raw, impl_->d_fwd_count, sizeof(uint32_t), cudaMemcpyDeviceToHost));
    uint32_t n_out = std::min(n_raw, kMaxFwdOut);
    if (n_out == 0U) return;

    std::vector<FwdScoreRec> h_recs(n_out);
    CUDA_CHECK(cudaMemcpy(h_recs.data(), impl_->d_fwd_out, n_out * sizeof(FwdScoreRec), cudaMemcpyDeviceToHost));

    std::sort(h_recs.begin(), h_recs.end(), [](const FwdScoreRec& a, const FwdScoreRec& b) {
        int sa = (a.targets_helped >= 2U ? 1000 : 0) + static_cast<int>(a.hcub_gain) * 100 + static_cast<int>(a.targets_helped) * 10;
        int sb = (b.targets_helped >= 2U ? 1000 : 0) + static_cast<int>(b.hcub_gain) * 100 + static_cast<int>(b.targets_helped) * 10;
        if (sa != sb) return sa > sb;
        return a.d1_idx < b.d1_idx;
    });

    size_t keep = std::min<size_t>(h_recs.size(), 32U);
    out_proposals.reserve(keep);
    for (size_t i = 0; i < keep; ++i) {
        const auto& r = h_recs[i];
        const D1Rec& d1 = h_D1_[r.d1_idx];
        ForwardBridgeProposal fp;
        fp.bridge_val = d1.val;
        fp.d1_idx = r.d1_idx;
        fp.step = StepOp{static_cast<Op>(d1.op), h_P_[d1.ia], h_P_[d1.ib], d1.val};
        fp.hcub_gain = static_cast<int>(r.hcub_gain);
        fp.targets_helped = static_cast<int>(r.targets_helped);
        for (int t = 0; t < 8; ++t) fp.new_dists[t] = r.new_dists[t];
        out_proposals.push_back(fp);
    }
}

// ---------------- 4-Layer GPU Backward Peel Beam + Peel-Cone Bridges ----------------

namespace {

bool append_peel_forward_step(
    uint8_t op_code,
    uint64_t Y,
    uint64_t X,
    uint16_t p_idx,
    uint32_t aux_idx,
    const std::vector<uint64_t>& h_P,
    const std::vector<D1Rec>& h_D1,
    uint64_t value_limit,
    std::vector<StepOp>& steps) {
    auto emit_d1 = [&](uint32_t di) -> bool {
        if (di >= h_D1.size()) return false;
        const D1Rec& r = h_D1[di];
        steps.push_back(StepOp{static_cast<Op>(r.op), h_P[r.ia], h_P[r.ib], r.val});
        return true;
    };
    switch (op_code) {
        case PEEL_SUB_P:
            if (p_idx >= h_P.size()) return false;
            steps.push_back(StepOp{OP_ADD, Y, h_P[p_idx], X});
            return true;
        case PEEL_ADD_P:
            if (p_idx >= h_P.size()) return false;
            steps.push_back(StepOp{OP_SUB, Y, h_P[p_idx], X});
            return true;
        case PEEL_RSUB_P:
            if (p_idx >= h_P.size()) return false;
            steps.push_back(StepOp{OP_SUB, h_P[p_idx], Y, X});
            return true;
        case PEEL_DIV_P:
            if (p_idx >= h_P.size()) return false;
            steps.push_back(StepOp{OP_MUL, Y, h_P[p_idx], X});
            return true;
        case PEEL_MUL_P:
            if (p_idx >= h_P.size()) return false;
            steps.push_back(StepOp{OP_DIV, Y, h_P[p_idx], X});
            return true;
        case PEEL_HORNER_SUB:
        case PEEL_HORNER_ADD: {
            if (p_idx >= h_P.size() || aux_idx >= h_P.size()) return false;
            uint64_t p = h_P[p_idx];
            uint64_t r = h_P[aux_idx];
            uint64_t mid = 0;
            if (!mul_le_limit(Y, p, value_limit, mid)) return false;
            steps.push_back(StepOp{OP_MUL, Y, p, mid});
            steps.push_back(StepOp{(op_code == PEEL_HORNER_SUB) ? OP_ADD : OP_SUB, mid, r, X});
            return true;
        }
        case PEEL_HORNER_D1_SUB:
        case PEEL_HORNER_D1_ADD: {
            if (p_idx >= h_P.size() || aux_idx >= h_D1.size()) return false;
            if (!emit_d1(aux_idx)) return false;
            uint64_t p = h_P[p_idx];
            uint64_t r = h_D1[aux_idx].val;
            uint64_t mid = 0;
            if (!mul_le_limit(Y, p, value_limit, mid)) return false;
            steps.push_back(StepOp{OP_MUL, Y, p, mid});
            steps.push_back(StepOp{(op_code == PEEL_HORNER_D1_SUB) ? OP_ADD : OP_SUB, mid, r, X});
            return true;
        }
        case PEEL_EXACT_DIV_ADD:
        case PEEL_EXACT_DIV_SUB: {
            if (p_idx >= h_P.size() || aux_idx >= h_P.size()) return false;
            uint64_t p = h_P[p_idx];
            uint64_t p2 = h_P[aux_idx];
            uint64_t mid = 0;
            Op op1 = (op_code == PEEL_EXACT_DIV_ADD) ? OP_SUB : OP_ADD;
            if (!eval_op(op1, Y, p2, value_limit, mid)) return false;
            steps.push_back(StepOp{op1, Y, p2, mid});
            steps.push_back(StepOp{OP_DIV, mid, p, X});
            return true;
        }
        case PEEL_D1_SUB:
            if (!emit_d1(aux_idx)) return false;
            steps.push_back(StepOp{OP_ADD, Y, h_D1[aux_idx].val, X});
            return true;
        case PEEL_D1_ADD:
            if (!emit_d1(aux_idx)) return false;
            steps.push_back(StepOp{OP_SUB, Y, h_D1[aux_idx].val, X});
            return true;
        case PEEL_D1_RSUB:
            if (!emit_d1(aux_idx)) return false;
            steps.push_back(StepOp{OP_SUB, h_D1[aux_idx].val, Y, X});
            return true;
        case PEEL_D1_DIV:
            if (!emit_d1(aux_idx)) return false;
            steps.push_back(StepOp{OP_MUL, Y, h_D1[aux_idx].val, X});
            return true;
        case PEEL_D1_HORNER_SUB:
        case PEEL_D1_HORNER_ADD: {
            if (p_idx >= h_P.size() || aux_idx >= h_D1.size()) return false;
            if (!emit_d1(aux_idx)) return false;
            uint64_t u = h_D1[aux_idx].val;
            uint64_t r = h_P[p_idx];
            uint64_t mid = 0;
            if (!mul_le_limit(Y, u, value_limit, mid)) return false;
            steps.push_back(StepOp{OP_MUL, Y, u, mid});
            steps.push_back(StepOp{(op_code == PEEL_D1_HORNER_SUB) ? OP_ADD : OP_SUB, mid, r, X});
            return true;
        }
        default:
            return false;
    }
}

}  // namespace

void GpuHcubEngine::run_backward_peel_beam(
    uint64_t target,
    int target_idx,
    int max_ops,
    int beam_width,
    std::vector<TargetChain>& out_chains,
    std::vector<PeelConeNode>* out_cone,
    int max_cone_export) {
    out_chains.clear();
    if (h_P_.empty() || max_ops <= 0) return;

    if (in_pool(target)) {
        out_chains.push_back(TargetChain{target_idx, target, {}, 0, 0U});
        return;
    }

    const int W = std::max(64, std::min(beam_width, static_cast<int>(kMaxPeelLayer)));
    const int n_p = static_cast<int>(h_P_.size());
    const uint32_t n_d1 = impl_->cur_n_d1;
    const int num_layers = (max_ops >= 7) ? 4 : ((max_ops >= 5) ? 3 : 2);
    const int max_peel_cost = std::max(1, max_ops);

    std::vector<std::vector<PeelNode>> h_layers(static_cast<size_t>(num_layers));
    h_layers[0].push_back(PeelNode{target, 0U, 0U, 0U, 0U, 0U});

    CUDA_CHECK(cudaSetDevice(gpu_id_));
    CUDA_CHECK(cudaMemset(impl_->d_peel_hit_count, 0, sizeof(uint32_t)));

    for (int L = 0; L < num_layers; ++L) {
        const auto& cur = h_layers[static_cast<size_t>(L)];
        if (cur.empty()) break;
        const int n_in = static_cast<int>(cur.size());
        const bool emit_next = (L + 1 < num_layers);

        CUDA_CHECK(cudaMemcpy(impl_->d_peel_in, cur.data(),
                              static_cast<size_t>(n_in) * sizeof(PeelNode), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(impl_->d_peel_cand_count, 0, sizeof(uint32_t)));

        uint32_t total = static_cast<uint32_t>(n_in) * static_cast<uint32_t>(n_p);
        peel_expand_p_kernel<<<(total + 255U) / 256U, 256U>>>(
            impl_->d_peel_in, n_in, impl_->d_P, impl_->d_fdiv, n_p, value_limit_,
            static_cast<uint8_t>(L), max_ops, max_peel_cost, emit_next,
            impl_->d_pht_keys, impl_->d_pht_idx, impl_->d_d1ht_keys, impl_->d_d1ht_vals,
            impl_->d_d2_bloom, impl_->d_peel_cand, impl_->d_peel_cand_count,
            impl_->d_peel_hits, impl_->d_peel_hit_count);

        if (L == 0 && n_d1 > 0U) {
            peel_layer0_d1_kernel<<<(n_d1 + 255U) / 256U, 256U>>>(
                target, impl_->d_d1_arr, n_d1, value_limit_, max_ops, max_peel_cost, emit_next,
                impl_->d_pht_keys, impl_->d_pht_idx, impl_->d_d1ht_keys, impl_->d_d1ht_vals,
                impl_->d_d2_bloom, impl_->d_peel_cand, impl_->d_peel_cand_count,
                impl_->d_peel_hits, impl_->d_peel_hit_count);
        }

        if (!emit_next) break;

        uint32_t n_cand_raw = 0;
        CUDA_CHECK(cudaMemcpy(&n_cand_raw, impl_->d_peel_cand_count, sizeof(uint32_t), cudaMemcpyDeviceToHost));
        uint32_t n_cand = std::min(n_cand_raw, kMaxPeelCand);
        if (n_cand == 0U) break;

        thrust::device_ptr<PeelNode> dp_cand(impl_->d_peel_cand);
        thrust::sort(dp_cand, dp_cand + n_cand, PeelValCostCmp{});
        auto uniq_end = thrust::unique(dp_cand, dp_cand + n_cand, PeelValEq{});
        uint32_t n_uniq = static_cast<uint32_t>(uniq_end - dp_cand);
        thrust::sort(dp_cand, dp_cand + n_uniq, PeelScoreCmp{});

        uint32_t keep = std::min<uint32_t>(n_uniq, static_cast<uint32_t>(W));
        h_layers[static_cast<size_t>(L + 1)].resize(keep);
        CUDA_CHECK(cudaMemcpy(h_layers[static_cast<size_t>(L + 1)].data(),
                              impl_->d_peel_cand, keep * sizeof(PeelNode), cudaMemcpyDeviceToHost));
    }

    // Reconstruct forward peel steps from any node in h_layers[layer][idx] back to target
    auto reconstruct_peel_suffix = [&](int start_layer, uint32_t start_idx,
                                       uint64_t leaf_val, uint8_t leaf_op,
                                       uint16_t leaf_p, uint32_t leaf_aux,
                                       bool has_leaf_edge,
                                       std::vector<StepOp>& steps) -> bool {
        // Walk from leaf up to layer 0 (target)
        if (has_leaf_edge) {
            uint64_t parent_val = h_layers[static_cast<size_t>(start_layer)][start_idx].val;
            if (!append_peel_forward_step(leaf_op, leaf_val, parent_val, leaf_p, leaf_aux,
                                          h_P_, h_D1_, value_limit_, steps)) {
                return false;
            }
        }
        int cur_L = start_layer;
        uint32_t cur_i = start_idx;
        while (cur_L > 0) {
            const PeelNode& nd = h_layers[static_cast<size_t>(cur_L)][cur_i];
            const PeelNode& par = h_layers[static_cast<size_t>(cur_L - 1)][nd.parent_idx];
            if (!append_peel_forward_step(nd.op_code, nd.val, par.val, nd.p_idx, nd.aux_idx,
                                          h_P_, h_D1_, value_limit_, steps)) {
                return false;
            }
            cur_i = nd.parent_idx;
            --cur_L;
        }
        return true;
    };

    // Collect & verify hits
    uint32_t n_hits_raw = 0;
    CUDA_CHECK(cudaMemcpy(&n_hits_raw, impl_->d_peel_hit_count, sizeof(uint32_t), cudaMemcpyDeviceToHost));
    uint32_t n_hits = std::min(n_hits_raw, kMaxPeelHits);
    if (n_hits > 0U) {
        std::vector<PeelHit> h_hits(n_hits);
        CUDA_CHECK(cudaMemcpy(h_hits.data(), impl_->d_peel_hits, n_hits * sizeof(PeelHit), cudaMemcpyDeviceToHost));
        std::sort(h_hits.begin(), h_hits.end(), [](const PeelHit& a, const PeelHit& b) {
            int ta = static_cast<int>(a.peel_cost) + static_cast<int>(a.hit_depth);
            int tb = static_cast<int>(b.peel_cost) + static_cast<int>(b.hit_depth);
            if (ta != tb) return ta < tb;
            return a.hit_depth < b.hit_depth;
        });

        int best_found = max_ops + 1;
        int checked = 0;
        for (const auto& h : h_hits) {
            int est = static_cast<int>(h.peel_cost) + static_cast<int>(h.hit_depth);
            if (est > max_ops || est > best_found + 1) break;
            if (++checked > 256 && !out_chains.empty()) break;

            std::vector<StepOp> steps;
            steps.reserve(10);
            bool base_ok = false;
            if (h.hit_depth == 0U) {
                base_ok = in_pool(h.val);
            } else if (h.hit_depth == 1U) {
                base_ok = resolve_d1(h.val, steps);
            } else {
                base_ok = resolve_d2(h.val, steps);
            }
            if (!base_ok) continue;

            if (!reconstruct_peel_suffix(static_cast<int>(h.layer), h.parent_idx,
                                         h.val, h.op_code, h.p_idx, h.aux_idx, true, steps)) {
                continue;
            }
            int net = 0;
            if (!verify_steps_from_pool(steps, h_P_set_, value_limit_, net)) continue;
            if (steps.empty() || steps.back().out != target) continue;
            if (net > max_ops) continue;

            // Dedup identical step sequences
            bool dup = false;
            for (const auto& ex : out_chains) {
                if (ex.net_ops == net && ex.steps.size() == steps.size()) {
                    bool same = true;
                    for (size_t k = 0; k < steps.size(); ++k) {
                        if (ex.steps[k].out != steps[k].out) { same = false; break; }
                    }
                    if (same) { dup = true; break; }
                }
            }
            if (!dup) {
                out_chains.push_back(TargetChain{target_idx, target, std::move(steps), net, 10U});
                if (net < best_found) best_found = net;
                if (out_chains.size() >= 12U) break;
            }
        }
        std::sort(out_chains.begin(), out_chains.end(), [](const TargetChain& a, const TargetChain& b) {
            return a.net_ops < b.net_ops;
        });
    }

    // Optionally export top peel-cone nodes (Layers 0..num_layers-1) for multi-target intersection!
    if (out_cone != nullptr && max_cone_export > 0) {
        int exported = 0;
        if (target > 1ULL && !in_pool(target)) {
            out_cone->push_back(PeelConeNode{target, target_idx, 0, {}});
            ++exported;
        }
        for (int L = 1; L < num_layers && exported < max_cone_export; ++L) {
            const auto& vec = h_layers[static_cast<size_t>(L)];
            int per_layer_cap = (L == 1) ? (max_cone_export / 2) : (max_cone_export / 3);
            int taken = 0;
            for (uint32_t i = 0; i < vec.size() && taken < per_layer_cap && exported < max_cone_export; ++i) {
                const auto& nd = vec[i];
                if (nd.val <= 1ULL || in_pool(nd.val)) continue;
                std::vector<StepOp> fsteps;
                fsteps.reserve(8);
                if (!reconstruct_peel_suffix(L, i, 0ULL, 0U, 0U, 0U, false, fsteps)) continue;
                // Quick exactness check from P U {nd.val}
                out_cone->push_back(PeelConeNode{nd.val, target_idx, static_cast<int>(nd.cost), std::move(fsteps)});
                ++taken;
                ++exported;
            }
        }
    }
}

void GpuHcubEngine::find_peel_cone_bridges(
    const std::vector<uint64_t>& targets,
    const std::vector<int>& cur_dists,
    const std::vector<PeelConeNode>& all_cone_nodes,
    std::vector<MultiBridgeProposal>& out_bridges) {
    out_bridges.clear();
    if (all_cone_nodes.size() < 2U || targets.size() < 2U) return;

    // Sort indices by peel-node value
    std::vector<uint32_t> order(all_cone_nodes.size());
    for (size_t i = 0; i < order.size(); ++i) order[i] = static_cast<uint32_t>(i);
    std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
        if (all_cone_nodes[a].val != all_cone_nodes[b].val)
            return all_cone_nodes[a].val < all_cone_nodes[b].val;
        if (all_cone_nodes[a].target_idx != all_cone_nodes[b].target_idx)
            return all_cone_nodes[a].target_idx < all_cone_nodes[b].target_idx;
        return all_cone_nodes[a].peel_cost < all_cone_nodes[b].peel_cost;
    });

    struct CandidateHub {
        uint64_t hub_val;
        int est_gain;
        std::vector<std::pair<uint32_t, int>> members;  // (cone_idx, extra_link_ops: 0 exact, 1 +p, 2 +d1)
    };
    std::vector<CandidateHub> hubs;
    std::unordered_set<uint64_t> seen_hubs;

    const size_t N = order.size();
    for (size_t i = 0; i < N; ++i) {
        const auto& base = all_cone_nodes[order[i]];
        if (seen_hubs.count(base.val)) continue;

        uint8_t used_t[8] = {0};
        used_t[base.target_idx] = 1U;
        std::vector<std::pair<uint32_t, int>> mem;
        mem.push_back({order[i], 0});

        // Scan forward window up to 24 sorted neighbors for exact OR near collisions (diff in P or D1!)
        size_t j_end = std::min(N, i + 25U);
        for (size_t j = i + 1U; j < j_end; ++j) {
            const auto& nb = all_cone_nodes[order[j]];
            if (nb.target_idx < 0 || nb.target_idx >= 8 || used_t[nb.target_idx]) continue;
            uint64_t diff = nb.val - base.val;
            if (diff == 0ULL) {
                used_t[nb.target_idx] = 1U;
                mem.push_back({order[j], 0});
            } else if (in_pool(diff)) {
                used_t[nb.target_idx] = 1U;
                mem.push_back({order[j], 1});
            } else if (h_D1_map_.count(diff) > 0U) {
                used_t[nb.target_idx] = 1U;
                mem.push_back({order[j], 2});
            }
        }

        if (mem.size() >= 2U) {
            seen_hubs.insert(base.val);
            int sum_save = 0;
            for (const auto& [ci, ex] : mem) {
                const auto& nd = all_cone_nodes[ci];
                int cd = (nd.target_idx < static_cast<int>(cur_dists.size())) ? cur_dists[nd.target_idx] : 6;
                sum_save += std::max(0, cd - (nd.peel_cost + ex));
            }
            int bits = (base.val == 0ULL) ? 0 : (64 - __builtin_clzll(base.val));
            int est_b = std::max(1, bits / 11);
            int est_gain = sum_save - est_b;
            if (sum_save >= 2 && est_gain >= -1) {
                hubs.push_back(CandidateHub{base.val, est_gain, std::move(mem)});
            }
        }
    }

    if (hubs.empty()) return;
    std::sort(hubs.begin(), hubs.end(), [](const CandidateHub& a, const CandidateHub& b) {
        if (a.est_gain != b.est_gain) return a.est_gain > b.est_gain;
        if (a.members.size() != b.members.size()) return a.members.size() > b.members.size();
        return a.hub_val < b.hub_val;
    });

    // Synthesize top 12 shared hubs (first try resolve_up_to_3, else fast GPU peel beam up to 5 ops!)
    const size_t max_try = std::min<size_t>(hubs.size(), 12U);
    for (size_t hi = 0; hi < max_try; ++hi) {
        const auto& hub = hubs[hi];
        std::vector<StepOp> b_steps;
        int b_cost = 0;
        bool b_ok = resolve_up_to_3(hub.hub_val, b_steps, b_cost);
        if (!b_ok) {
            std::vector<TargetChain> hub_chains;
            run_backward_peel_beam(hub.hub_val, -1, 5, 1024, hub_chains, nullptr, 0);
            if (!hub_chains.empty()) {
                b_steps = std::move(hub_chains[0].steps);
                b_cost = hub_chains[0].net_ops;
                b_ok = true;
            }
        }
        if (!b_ok || b_cost <= 0) continue;

        int ver_b = 0;
        if (!verify_steps_from_pool(b_steps, h_P_set_, value_limit_, ver_b)) continue;
        b_cost = ver_b;

        std::unordered_set<uint64_t> pv_pool = h_P_set_;
        for (const auto& s : b_steps) pv_pool.insert(s.out);
        pv_pool.insert(hub.hub_val);

        std::vector<BridgeLeg> v_legs;
        for (const auto& [ci, ex] : hub.members) {
            const auto& nd = all_cone_nodes[ci];
            std::vector<StepOp> lsteps;
            if (ex == 1) {
                uint64_t diff = nd.val - hub.hub_val;
                lsteps.push_back(StepOp{OP_ADD, hub.hub_val, diff, nd.val});
            } else if (ex == 2) {
                uint64_t diff = nd.val - hub.hub_val;
                if (!resolve_d1(diff, lsteps)) continue;
                lsteps.push_back(StepOp{OP_ADD, hub.hub_val, diff, nd.val});
            }
            for (const auto& s : nd.forward_steps) lsteps.push_back(s);

            int net_leg = 0;
            if (!verify_steps_from_pool(lsteps, pv_pool, value_limit_, net_leg)) continue;
            uint64_t T = targets[static_cast<size_t>(nd.target_idx)];
            if (lsteps.empty()) {
                if (!pv_pool.count(T)) continue;
            } else if (lsteps.back().out != T) {
                continue;
            }

            int cd = (nd.target_idx < static_cast<int>(cur_dists.size())) ? cur_dists[nd.target_idx] : 7;
            if (net_leg < cd) {
                v_legs.push_back(BridgeLeg{nd.target_idx, T, net_leg, std::move(lsteps)});
            }
        }

        if (v_legs.size() >= 2U) {
            int gain = -b_cost;
            for (const auto& bl : v_legs) {
                int cd = (bl.target_idx < static_cast<int>(cur_dists.size())) ? cur_dists[bl.target_idx] : 7;
                gain += (cd - bl.leg_ops);
            }
            if (gain >= 0) {
                out_bridges.push_back(MultiBridgeProposal{
                    hub.hub_val, b_cost, std::move(b_steps), std::move(v_legs), gain, true});
            }
        }
    }

    std::sort(out_bridges.begin(), out_bridges.end(),
              [](const MultiBridgeProposal& a, const MultiBridgeProposal& b) {
                  if (a.total_gain != b.total_gain) return a.total_gain > b.total_gain;
                  return a.legs.size() > b.legs.size();
              });
    if (out_bridges.size() > 32U) out_bridges.resize(32U);
}

}  // namespace hcub_slp
