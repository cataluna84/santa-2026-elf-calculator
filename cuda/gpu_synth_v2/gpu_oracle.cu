#include "gpu_oracle.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>

namespace gpu_synth_v2 {

namespace {

inline constexpr uint32_t kHtBits = 22U;
inline constexpr uint32_t kHtSize = 1U << kHtBits;  // 4,194,304 slots (~48 MiB)
inline constexpr uint32_t kHtMask = kHtSize - 1U;
inline constexpr uint32_t kMetaNone = 0xFFFFFFFFU;

struct RawHit {
    uint64_t val_q;
    uint64_t val_m;
    uint64_t val_r;
    uint8_t kind;
    uint8_t op;
    uint8_t total_cost;
    uint8_t probe_src;
    uint32_t m_meta;
    uint32_t r_meta;
    uint32_t q_meta;
    uint32_t extra;  // s_idx in c_B for scaled/shifted residue or quotient peels
};

#define CUDA_CHECK(call)                                                           \
    do {                                                                           \
        cudaError_t err__ = (call);                                                \
        if (err__ != cudaSuccess) {                                                \
            throw std::runtime_error(std::string("CUDA error at ") + __FILE__ +    \
                                     ":" + std::to_string(__LINE__) + ": " +       \
                                     cudaGetErrorString(err__));                   \
        }                                                                          \
    } while (0)

__constant__ uint64_t c_B[kMaxBank];
__constant__ FastDiv64 c_B_fdiv[kMaxBank];
__constant__ uint64_t c_targets[kMaxTargets];
__constant__ uint64_t c_div_lo[kMaxTargets];
__constant__ uint64_t c_div_hi[kMaxTargets];
__constant__ int c_n_b;
__constant__ int c_n_t;
__constant__ int c_enable_bilin_peel;
__constant__ uint64_t c_limit;
__constant__ uint64_t c_bloom_num_blocks;
__constant__ uint64_t c_sample_lo;
__constant__ uint64_t c_band_lo;
__constant__ uint64_t c_band_hi;

__device__ inline uint32_t ht_hash(uint64_t v) {
    return static_cast<uint32_t>(splitmix64(v)) & kHtMask;
}

__device__ inline bool ht_insert_key(uint64_t* ht_keys, uint64_t val, uint32_t& out_slot) {
    uint32_t slot = ht_hash(val);
    for (uint32_t probe = 0; probe < 128U; ++probe) {
        uint64_t old = atomicCAS(
            reinterpret_cast<unsigned long long*>(&ht_keys[slot]),
            0ULL,
            static_cast<unsigned long long>(val));
        if (old == 0ULL) {
            out_slot = slot;
            return true;
        }
        if (old == val) {
            return false;
        }
        slot = (slot + 1U) & kHtMask;
    }
    return false;
}

__device__ inline uint32_t ht_lookup(
    const uint64_t* __restrict__ ht_keys,
    const uint32_t* __restrict__ ht_meta,
    uint64_t val) {
    if (val == 0ULL) return kMetaNone;
    uint32_t slot = ht_hash(val);
    for (uint32_t probe = 0; probe < 128U; ++probe) {
        uint64_t k = ht_keys[slot];
        if (k == val) return ht_meta[slot];
        if (k == 0ULL) return kMetaNone;
        slot = (slot + 1U) & kHtMask;
    }
    return kMetaNone;
}

__device__ inline uint32_t meta_depth(uint32_t m) {
    return m >> 24;
}

__device__ inline uint32_t meta_index(uint32_t m) {
    return m & 0x00FFFFFFU;
}

__device__ inline void bloom_insert(uint64_t* bloom, uint64_t val) {
    uint64_t bidx, mlo, mhi;
    bloom_hash128_range(val, c_bloom_num_blocks, bidx, mlo, mhi);
    unsigned long long* ptr = reinterpret_cast<unsigned long long*>(bloom + (bidx << 1));
    atomicOr(&ptr[0], static_cast<unsigned long long>(mlo));
    atomicOr(&ptr[1], static_cast<unsigned long long>(mhi));
}

__device__ inline bool bloom_query(const uint64_t* __restrict__ bloom, uint64_t val) {
    uint64_t bidx, mlo, mhi;
    bloom_hash128_range(val, c_bloom_num_blocks, bidx, mlo, mhi);
    const uint64_t off = bidx << 1;
    uint64_t w0 = bloom[off];
    if ((w0 & mlo) != mlo) return false;
    uint64_t w1 = bloom[off + 1ULL];
    return (w1 & mhi) == mhi;
}

__device__ inline bool query_any_depth(
    const uint64_t* __restrict__ ht_keys,
    const uint32_t* __restrict__ ht_meta,
    const uint64_t* __restrict__ bloom,
    uint64_t val,
    uint32_t& out_meta,
    uint8_t& out_cost) {
    uint32_t m = ht_lookup(ht_keys, ht_meta, val);
    if (m != kMetaNone) {
        out_meta = m;
        out_cost = static_cast<uint8_t>(meta_depth(m));
        return true;
    }
    if (bloom_query(bloom, val)) {
        out_meta = kMetaNone;
        out_cost = 3U;
        return true;
    }
    return false;
}

__device__ inline int cost_to_bucket(uint8_t cost) {
    return (cost < static_cast<uint8_t>(kNumCostBuckets - 1))
        ? static_cast<int>(cost)
        : (kNumCostBuckets - 1);
}

__device__ inline void record_hit(
    RawHit* raw_hits,
    uint32_t* bucket_counts,
    uint32_t* best_costs,
    int t,
    const RawHit& h) {
    uint32_t cur_best = best_costs[t];
    if (static_cast<uint32_t>(h.total_cost) > cur_best + 1U) return;
    // Only tighten best_costs[t] from 100%-exact HT hits (zero Bloom FP pruning risk).
    bool is_exact = (h.q_meta != kMetaNone) &&
                    (h.kind == HIT_DIRECT || h.r_meta != kMetaNone);
    if (is_exact && static_cast<uint32_t>(h.total_cost) < cur_best) {
        atomicMin(&best_costs[t], static_cast<uint32_t>(h.total_cost));
    }
    int bkt = cost_to_bucket(h.total_cost);
    int bkt_id = t * kNumCostBuckets + bkt;
    if (bucket_counts[bkt_id] >= static_cast<uint32_t>(kSlotsPerBucket)) return;
    uint32_t idx = atomicAdd(&bucket_counts[bkt_id], 1U);
    if (idx < static_cast<uint32_t>(kSlotsPerBucket)) {
        raw_hits[t * kMaxHitsPerTarget + bkt * kSlotsPerBucket + idx] = h;
    }
}

__device__ inline bool has_enough_cheap_hits(
    const uint32_t* __restrict__ bucket_counts,
    int t,
    int max_bkt,
    uint32_t need) {
    uint32_t s = 0;
    const int base = t * kNumCostBuckets;
    for (int b = 0; b <= max_bkt; ++b) {
        s += bucket_counts[base + b];
        if (s >= need) return true;
    }
    return false;
}

// ----------------------------------------------------------------------------
// Build Kernels: B -> D1 -> D2 (+ scale-matched divisor list) -> D3_Bloom
// ----------------------------------------------------------------------------

__global__ void k_insert_b(uint64_t* ht_keys, uint32_t* ht_meta) {
    int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= c_n_b) return;
    uint64_t v = c_B[i];
    if (v == 0ULL || v > c_limit) return;
    uint32_t slot = 0;
    if (ht_insert_key(ht_keys, v, slot)) {
        ht_meta[slot] = static_cast<uint32_t>(i);
    }
}

__device__ inline void try_add_d1(
    uint64_t* ht_keys,
    uint32_t* ht_meta,
    uint64_t* d1_vals,
    uint32_t* d1_recs,
    uint32_t* d1_count,
    uint64_t val,
    uint32_t rec) {
    if (val == 0ULL || val > c_limit) return;
    uint32_t slot = 0;
    if (ht_insert_key(ht_keys, val, slot)) {
        uint32_t idx = atomicAdd(d1_count, 1U);
        if (idx < static_cast<uint32_t>(kMaxD1)) {
            d1_vals[idx] = val;
            d1_recs[idx] = rec;
            ht_meta[slot] = (1U << 24) | idx;
        }
    }
}

__global__ void k_build_d1(
    uint64_t* ht_keys,
    uint32_t* ht_meta,
    uint64_t* d1_vals,
    uint32_t* d1_recs,
    uint32_t* d1_count) {
    const int n = c_n_b;
    const int tid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int total = n * n;
    if (tid >= total) return;
    const int i = tid / n;
    const int j = tid % n;
    if (j < i) return;

    const uint64_t a = c_B[i];
    const uint64_t b = c_B[j];
    const uint64_t L = c_limit;
    uint64_t out = 0;

    if (add_le_limit(a, b, L, out)) {
        try_add_d1(ht_keys, ht_meta, d1_vals, d1_recs, d1_count, out,
                   (static_cast<uint32_t>(OP_ADD) << 16) | (static_cast<uint32_t>(i) << 8) | static_cast<uint32_t>(j));
    }
    if (mul_le_limit(a, b, L, out)) {
        try_add_d1(ht_keys, ht_meta, d1_vals, d1_recs, d1_count, out,
                   (static_cast<uint32_t>(OP_MUL) << 16) | (static_cast<uint32_t>(i) << 8) | static_cast<uint32_t>(j));
    }
    if (i == j) {
        if (a > 0ULL) {
            try_add_d1(ht_keys, ht_meta, d1_vals, d1_recs, d1_count, 1ULL,
                       (static_cast<uint32_t>(OP_DIV) << 16) | (static_cast<uint32_t>(i) << 8) | static_cast<uint32_t>(j));
        }
        return;
    }
    if (a > b) {
        try_add_d1(ht_keys, ht_meta, d1_vals, d1_recs, d1_count, a - b,
                   (static_cast<uint32_t>(OP_SUB) << 16) | (static_cast<uint32_t>(i) << 8) | static_cast<uint32_t>(j));
        if (c_B_fdiv[j].try_div(a, out) && out >= 1ULL && out <= L) {
            try_add_d1(ht_keys, ht_meta, d1_vals, d1_recs, d1_count, out,
                       (static_cast<uint32_t>(OP_DIV) << 16) | (static_cast<uint32_t>(i) << 8) | static_cast<uint32_t>(j));
        }
    } else if (b > a) {
        try_add_d1(ht_keys, ht_meta, d1_vals, d1_recs, d1_count, b - a,
                   (static_cast<uint32_t>(OP_SUB) << 16) | (static_cast<uint32_t>(j) << 8) | static_cast<uint32_t>(i));
        if (c_B_fdiv[i].try_div(b, out) && out >= 1ULL && out <= L) {
            try_add_d1(ht_keys, ht_meta, d1_vals, d1_recs, d1_count, out,
                       (static_cast<uint32_t>(OP_DIV) << 16) | (static_cast<uint32_t>(j) << 8) | static_cast<uint32_t>(i));
        }
    }
}

__device__ inline void try_add_d2(
    uint64_t* ht_keys,
    uint32_t* ht_meta,
    uint64_t* d2_vals,
    uint32_t* d2_recs,
    uint32_t* d2_count,
    uint64_t* div_d2_vals,
    uint32_t* div_d2_meta,
    uint32_t* div_d2_count,
    uint32_t max_d2,
    uint64_t val,
    uint32_t rec) {
    if (val == 0ULL || val > c_limit) return;
    if (*d2_count >= max_d2) return;
    uint32_t slot = 0;
    if (ht_insert_key(ht_keys, val, slot)) {
        uint32_t idx = atomicAdd(d2_count, 1U);
        if (idx < max_d2) {
            d2_vals[idx] = val;
            d2_recs[idx] = rec;
            uint32_t meta = (2U << 24) | idx;
            ht_meta[slot] = meta;
            if (val >= c_band_lo && val <= c_band_hi && val >= 2ULL &&
                *div_d2_count < static_cast<uint32_t>(kMaxDivD2)) {
                uint32_t didx = atomicAdd(div_d2_count, 1U);
                if (didx < static_cast<uint32_t>(kMaxDivD2)) {
                    div_d2_vals[didx] = val;
                    div_d2_meta[didx] = meta;
                }
            }
        }
    }
}

__global__ void k_build_d2(
    const uint64_t* __restrict__ d1_vals,
    uint32_t n_d1,
    uint32_t max_d2,
    uint64_t* ht_keys,
    uint32_t* ht_meta,
    uint64_t* d2_vals,
    uint32_t* d2_recs,
    uint32_t* d2_count,
    uint64_t* div_d2_vals,
    uint32_t* div_d2_meta,
    uint32_t* div_d2_count) {
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t nb = static_cast<uint32_t>(c_n_b);
    const uint32_t total = n_d1 * nb;
    if (tid >= total) return;

    const uint32_t u_idx = tid / nb;
    const uint32_t b_idx = tid % nb;
    const uint64_t u = d1_vals[u_idx];
    const uint64_t k = c_B[b_idx];
    const uint64_t L = c_limit;
    uint64_t out = 0;

    if (add_le_limit(u, k, L, out)) {
        try_add_d2(ht_keys, ht_meta, d2_vals, d2_recs, d2_count,
                   div_d2_vals, div_d2_meta, div_d2_count, max_d2, out,
                   (0U << 24) | (b_idx << 16) | u_idx);
    }
    if (u > k) {
        try_add_d2(ht_keys, ht_meta, d2_vals, d2_recs, d2_count,
                   div_d2_vals, div_d2_meta, div_d2_count, max_d2, u - k,
                   (1U << 24) | (b_idx << 16) | u_idx);
    } else if (k > u) {
        try_add_d2(ht_keys, ht_meta, d2_vals, d2_recs, d2_count,
                   div_d2_vals, div_d2_meta, div_d2_count, max_d2, k - u,
                   (2U << 24) | (b_idx << 16) | u_idx);
    }
    if (mul_le_limit(u, k, L, out)) {
        try_add_d2(ht_keys, ht_meta, d2_vals, d2_recs, d2_count,
                   div_d2_vals, div_d2_meta, div_d2_count, max_d2, out,
                   (3U << 24) | (b_idx << 16) | u_idx);
    }
    if (c_B_fdiv[b_idx].try_div(u, out) && out >= 1ULL && out <= L) {
        try_add_d2(ht_keys, ht_meta, d2_vals, d2_recs, d2_count,
                   div_d2_vals, div_d2_meta, div_d2_count, max_d2, out,
                   (4U << 24) | (b_idx << 16) | u_idx);
    }
    if (u <= k && (k % u) == 0ULL) {
        out = k / u;
        if (out >= 1ULL && out <= L) {
            try_add_d2(ht_keys, ht_meta, d2_vals, d2_recs, d2_count,
                       div_d2_vals, div_d2_meta, div_d2_count, max_d2, out,
                       (5U << 24) | (b_idx << 16) | u_idx);
        }
    }
    if (b_idx == 0U) {
        if (add_le_limit(u, u, L, out)) {
            try_add_d2(ht_keys, ht_meta, d2_vals, d2_recs, d2_count,
                       div_d2_vals, div_d2_meta, div_d2_count, max_d2, out,
                       (6U << 24) | u_idx);
        }
        if (mul_le_limit(u, u, L, out)) {
            try_add_d2(ht_keys, ht_meta, d2_vals, d2_recs, d2_count,
                       div_d2_vals, div_d2_meta, div_d2_count, max_d2, out,
                       (7U << 24) | u_idx);
        }
    }
}

__global__ void k_bloom_d3_tree(
    const uint64_t* __restrict__ d1_vals,
    uint32_t n_d1,
    uint64_t* bloom,
    uint64_t* d3_sample_vals,
    uint32_t* d3_sample_count,
    uint32_t sample_stride,
    uint64_t tid_offset,
    uint64_t chunk_len) {
    const uint64_t local_tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (local_tid >= chunk_len) return;
    const uint64_t tid = tid_offset + local_tid;
    const uint64_t n = static_cast<uint64_t>(n_d1);
    const uint64_t total = (n * (n + 1ULL)) >> 1;
    if (tid >= total) return;

    double disc = sqrt(8.0 * static_cast<double>(tid) + 1.0);
    uint64_t j = static_cast<uint64_t>((disc - 1.0) * 0.5);
    while (((j + 1ULL) * (j + 2ULL)) >> 1 <= tid) ++j;
    while ((j * (j + 1ULL)) >> 1 > tid) --j;
    uint64_t i = tid - ((j * (j + 1ULL)) >> 1);
    if (j >= n) return;

    const uint64_t a = d1_vals[i];
    const uint64_t b = d1_vals[j];
    const uint64_t L = c_limit;
    uint64_t out = 0;

    const bool do_sample = (sample_stride > 0U) && ((tid % sample_stride) == 0ULL);

    if (add_le_limit(a, b, L, out)) {
        bloom_insert(bloom, out);
        if (do_sample && out >= c_sample_lo && *d3_sample_count < static_cast<uint32_t>(kMaxD3Sample)) {
            uint32_t sidx = atomicAdd(d3_sample_count, 1U);
            if (sidx < static_cast<uint32_t>(kMaxD3Sample)) d3_sample_vals[sidx] = out;
        }
    }
    if (mul_le_limit(a, b, L, out)) {
        bloom_insert(bloom, out);
        if (do_sample && out >= c_sample_lo && *d3_sample_count < static_cast<uint32_t>(kMaxD3Sample)) {
            uint32_t sidx = atomicAdd(d3_sample_count, 1U);
            if (sidx < static_cast<uint32_t>(kMaxD3Sample)) d3_sample_vals[sidx] = out;
        }
    }
    if (a > b) {
        bloom_insert(bloom, a - b);
        if ((a % b) == 0ULL) bloom_insert(bloom, a / b);
    } else if (b > a) {
        bloom_insert(bloom, b - a);
        if ((b % a) == 0ULL) bloom_insert(bloom, b / a);
    }
}

__global__ void k_bloom_d3_chain(
    const uint64_t* __restrict__ d2_vals,
    uint32_t n_d2,
    uint64_t* bloom,
    uint64_t tid_offset,
    uint64_t chunk_len) {
    const uint64_t local_tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (local_tid >= chunk_len) return;
    const uint64_t tid = tid_offset + local_tid;
    const uint64_t nb = static_cast<uint64_t>(c_n_b);
    const uint64_t total = static_cast<uint64_t>(n_d2) * nb;
    if (tid >= total) return;

    const uint32_t u_idx = static_cast<uint32_t>(tid / nb);
    const uint32_t b_idx = static_cast<uint32_t>(tid % nb);
    const uint64_t u = d2_vals[u_idx];
    const uint64_t k = c_B[b_idx];
    const uint64_t L = c_limit;
    uint64_t out = 0;

    if (add_le_limit(u, k, L, out)) bloom_insert(bloom, out);
    if (u > k) bloom_insert(bloom, u - k);
    else if (k > u) bloom_insert(bloom, k - u);
    if (mul_le_limit(u, k, L, out)) bloom_insert(bloom, out);
    if (c_B_fdiv[b_idx].try_div(u, out) && out >= 1ULL && out <= L) bloom_insert(bloom, out);
    if (u <= k && (k % u) == 0ULL) {
        out = k / u;
        if (out >= 1ULL && out <= L) bloom_insert(bloom, out);
    }
    if (b_idx == 0U) {
        if (add_le_limit(u, u, L, out)) bloom_insert(bloom, out);
        if (mul_le_limit(u, u, L, out)) bloom_insert(bloom, out);
    }
}

// ----------------------------------------------------------------------------
// Probe Kernels: P0, P1, Bilinear Quotient-Residue (B/D1 + D2), Wide P2, P3a/b/c
// ----------------------------------------------------------------------------

__global__ void k_probe_p0(
    const uint64_t* __restrict__ ht_keys,
    const uint32_t* __restrict__ ht_meta,
    const uint64_t* __restrict__ bloom,
    const uint64_t* __restrict__ d1_vals,
    uint32_t n_d1,
    RawHit* raw_hits,
    uint32_t* bucket_counts,
    uint32_t* best_costs) {
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t n_u = static_cast<uint32_t>(c_n_b) + n_d1;
    const uint64_t L = c_limit;

    if (tid < static_cast<uint32_t>(c_n_t)) {
        const int t = static_cast<int>(tid);
        const uint64_t T = c_targets[t];
        uint32_t qm = kMetaNone;
        uint8_t qc = 0;
        if (query_any_depth(ht_keys, ht_meta, bloom, T, qm, qc)) {
            RawHit h{};
            h.val_q = T;
            h.kind = HIT_DIRECT;
            h.total_cost = qc;
            h.probe_src = SRC_P0;
            h.m_meta = kMetaNone;
            h.r_meta = kMetaNone;
            h.q_meta = qm;
            h.extra = 0U;
            record_hit(raw_hits, bucket_counts, best_costs, t, h);
        }
    }

    if (tid >= n_u) return;

    const bool is_b = (tid < static_cast<uint32_t>(c_n_b));
    const uint64_t u = is_b ? c_B[tid] : d1_vals[tid - static_cast<uint32_t>(c_n_b)];
    const uint32_t u_meta = is_b ? tid : ((1U << 24) | (tid - static_cast<uint32_t>(c_n_b)));
    const uint8_t u_cost = is_b ? 0U : 1U;

    for (int t = 0; t < c_n_t; ++t) {
        if (best_costs[t] <= static_cast<uint32_t>(u_cost)) continue;
        const uint64_t T = c_targets[t];
        uint32_t qm = kMetaNone;
        uint8_t qc = 0;
        uint64_t q = 0;

        if (T > u) {
            q = T - u;
            if (query_any_depth(ht_keys, ht_meta, bloom, q, qm, qc)) {
                RawHit h{q, 0ULL, u, HIT_Q_OP_U, OP_ADD, static_cast<uint8_t>(qc + u_cost + 1U),
                         SRC_P0, kMetaNone, u_meta, qm, 0U};
                record_hit(raw_hits, bucket_counts, best_costs, t, h);
            }
        }
        if (add_le_limit(T, u, L, q)) {
            if (query_any_depth(ht_keys, ht_meta, bloom, q, qm, qc)) {
                RawHit h{q, 0ULL, u, HIT_Q_OP_U, OP_SUB, static_cast<uint8_t>(qc + u_cost + 1U),
                         SRC_P0, kMetaNone, u_meta, qm, 0U};
                record_hit(raw_hits, bucket_counts, best_costs, t, h);
            }
        }
        if (u > T) {
            q = u - T;
            if (query_any_depth(ht_keys, ht_meta, bloom, q, qm, qc)) {
                RawHit h{q, 0ULL, u, HIT_U_OP_Q, OP_SUB, static_cast<uint8_t>(qc + u_cost + 1U),
                         SRC_P0, kMetaNone, u_meta, qm, 0U};
                record_hit(raw_hits, bucket_counts, best_costs, t, h);
            }
        }
        if (u > 1ULL && (T % u) == 0ULL) {
            q = T / u;
            if (q >= 1ULL && query_any_depth(ht_keys, ht_meta, bloom, q, qm, qc)) {
                RawHit h{q, 0ULL, u, HIT_Q_OP_U, OP_MUL, static_cast<uint8_t>(qc + u_cost + 1U),
                         SRC_P0, kMetaNone, u_meta, qm, 0U};
                record_hit(raw_hits, bucket_counts, best_costs, t, h);
            }
        }
        if (u > 1ULL && mul_le_limit(T, u, L, q)) {
            if (query_any_depth(ht_keys, ht_meta, bloom, q, qm, qc)) {
                RawHit h{q, 0ULL, u, HIT_Q_OP_U, OP_DIV, static_cast<uint8_t>(qc + u_cost + 1U),
                         SRC_P0, kMetaNone, u_meta, qm, 0U};
                record_hit(raw_hits, bucket_counts, best_costs, t, h);
            }
        }
    }
}

__global__ void k_probe_p1(
    const uint64_t* __restrict__ ht_keys,
    const uint32_t* __restrict__ ht_meta,
    const uint64_t* __restrict__ bloom,
    const uint64_t* __restrict__ d2_vals,
    uint32_t n_d2,
    uint32_t tid_offset,
    uint32_t chunk_len,
    RawHit* raw_hits,
    uint32_t* bucket_counts,
    uint32_t* best_costs) {
    const uint32_t local_tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (local_tid >= chunk_len) return;
    const uint32_t tid = tid_offset + local_tid;
    if (tid >= n_d2) return;

    const uint64_t u = d2_vals[tid];
    const uint32_t u_meta = (2U << 24) | tid;
    const uint64_t L = c_limit;

    for (int t = 0; t < c_n_t; ++t) {
        if (best_costs[t] <= 3U) continue;
        const uint64_t T = c_targets[t];
        uint32_t qm = kMetaNone;
        uint8_t qc = 0;
        uint64_t q = 0;

        if (T > u) {
            q = T - u;
            if (query_any_depth(ht_keys, ht_meta, bloom, q, qm, qc)) {
                uint8_t tot = static_cast<uint8_t>(qc + 3U);
                if (tot <= best_costs[t] + 1U) {
                    RawHit h{q, 0ULL, u, HIT_Q_OP_U, OP_ADD, tot, SRC_P1, kMetaNone, u_meta, qm, 0U};
                    record_hit(raw_hits, bucket_counts, best_costs, t, h);
                }
            }
        }
        if (add_le_limit(T, u, L, q)) {
            if (query_any_depth(ht_keys, ht_meta, bloom, q, qm, qc)) {
                uint8_t tot = static_cast<uint8_t>(qc + 3U);
                if (tot <= best_costs[t] + 1U) {
                    RawHit h{q, 0ULL, u, HIT_Q_OP_U, OP_SUB, tot, SRC_P1, kMetaNone, u_meta, qm, 0U};
                    record_hit(raw_hits, bucket_counts, best_costs, t, h);
                }
            }
        }
        if (u > T) {
            q = u - T;
            if (query_any_depth(ht_keys, ht_meta, bloom, q, qm, qc)) {
                uint8_t tot = static_cast<uint8_t>(qc + 3U);
                if (tot <= best_costs[t] + 1U) {
                    RawHit h{q, 0ULL, u, HIT_U_OP_Q, OP_SUB, tot, SRC_P1, kMetaNone, u_meta, qm, 0U};
                    record_hit(raw_hits, bucket_counts, best_costs, t, h);
                }
            }
        }
        if (u > 1ULL && (T % u) == 0ULL) {
            q = T / u;
            if (q >= 1ULL && query_any_depth(ht_keys, ht_meta, bloom, q, qm, qc)) {
                uint8_t tot = static_cast<uint8_t>(qc + 3U);
                if (tot <= best_costs[t] + 1U) {
                    RawHit h{q, 0ULL, u, HIT_Q_OP_U, OP_MUL, tot, SRC_P1, kMetaNone, u_meta, qm, 0U};
                    record_hit(raw_hits, bucket_counts, best_costs, t, h);
                }
            }
        }
        if (u > 1ULL && mul_le_limit(T, u, L, q)) {
            if (query_any_depth(ht_keys, ht_meta, bloom, q, qm, qc)) {
                uint8_t tot = static_cast<uint8_t>(qc + 3U);
                if (tot <= best_costs[t] + 1U) {
                    RawHit h{q, 0ULL, u, HIT_Q_OP_U, OP_DIV, tot, SRC_P1, kMetaNone, u_meta, qm, 0U};
                    record_hit(raw_hits, bucket_counts, best_costs, t, h);
                }
            }
        }
    }
}

// Dual-probe (q, r) for T = M * q +/- r, with optional 1-step B-peel on r or q
// (reaches D4 residues/quotients for only +1 op whenever the partner hits exact HT!).
__device__ inline void bilin_check_pair(
    const uint64_t* __restrict__ ht_keys,
    const uint32_t* __restrict__ ht_meta,
    const uint64_t* __restrict__ bloom,
    RawHit* raw_hits,
    uint32_t* bucket_counts,
    uint32_t* best_costs,
    int t,
    uint64_t M,
    uint32_t m_meta,
    uint8_t m_cost,
    uint64_t q,
    uint64_t r,
    bool is_plus,
    uint8_t src,
    bool allow_peel) {
    if (q == 0ULL || r == 0ULL) return;
    if (static_cast<uint32_t>(m_cost) + 2U > best_costs[t] + 1U) return;

    const uint8_t direct_kind = is_plus ? HIT_MQ_PLUS_R : HIT_MQ_MINUS_R;
    uint32_t qm = kMetaNone;
    uint8_t qc = 0;
    bool q_hit = query_any_depth(ht_keys, ht_meta, bloom, q, qm, qc);

    if (q_hit) {
        uint32_t base_cost = static_cast<uint32_t>(m_cost) + static_cast<uint32_t>(qc) + 2U;
        if (base_cost <= best_costs[t] + 1U) {
            uint32_t rm = ht_lookup(ht_keys, ht_meta, r);
            if (rm != kMetaNone) {
                uint8_t rc = static_cast<uint8_t>(meta_depth(rm));
                uint8_t tot = static_cast<uint8_t>(base_cost + rc);
                if (tot <= best_costs[t] + 1U) {
                    RawHit h{q, M, r, direct_kind, 0U, tot, src, m_meta, rm, qm, 0U};
                    record_hit(raw_hits, bucket_counts, best_costs, t, h);
                }
                return;
            }
            if (base_cost + 3U <= best_costs[t] + 1U && bloom_query(bloom, r)) {
                uint8_t tot = static_cast<uint8_t>(base_cost + 3U);
                RawHit h{q, M, r, direct_kind, 0U, tot, src, m_meta, kMetaNone, qm, 0U};
                record_hit(raw_hits, bucket_counts, best_costs, t, h);
                return;
            }

            // Scaled/shifted residue peel (r = s*r' or r = r' +/- s):
            // - For x in B (m_cost==0): allow even when q is in D3 (qc==3 -> total <= 9 ops, D3 x D4!)
            // - For x in D1 (m_cost==1): allow when q hit exact HT (qc<=2 -> total <= 9 ops!)
            if (allow_peel && c_enable_bilin_peel &&
                base_cost + 1U <= best_costs[t] + 1U &&
                (m_cost == 0U || (qm != kMetaNone && (m_cost + qc) <= 3U))) {
                const uint64_t L = c_limit;
                const uint32_t nb = static_cast<uint32_t>(c_n_b);
                int peeled = 0;
                for (uint32_t j = 0; j < nb && peeled < 2; ++j) {
                    const uint64_t s = c_B[j];
                    uint64_t rp = 0;
                    uint32_t rpm = kMetaNone;
                    uint8_t rpc = 0;

                    if (s >= 2ULL && c_B_fdiv[j].try_div(r, rp) && rp >= 1ULL) {
                        if (query_any_depth(ht_keys, ht_meta, bloom, rp, rpm, rpc)) {
                            uint8_t tot = static_cast<uint8_t>(base_cost + 1U + rpc);
                            if (tot <= best_costs[t] + 1U) {
                                RawHit h{q, M, rp, is_plus ? HIT_MQ_PLUS_SR : HIT_MQ_MINUS_SR,
                                         0U, tot, src, m_meta, rpm, qm, j};
                                record_hit(raw_hits, bucket_counts, best_costs, t, h);
                                ++peeled;
                            }
                        }
                    }
                    if (peeled < 2 && r > s) {
                        rp = r - s;
                        if (query_any_depth(ht_keys, ht_meta, bloom, rp, rpm, rpc)) {
                            uint8_t tot = static_cast<uint8_t>(base_cost + 1U + rpc);
                            if (tot <= best_costs[t] + 1U) {
                                RawHit h{q, M, rp, is_plus ? HIT_MQ_PLUS_R_PLUS_S : HIT_MQ_MINUS_R_PLUS_S,
                                         0U, tot, src, m_meta, rpm, qm, j};
                                record_hit(raw_hits, bucket_counts, best_costs, t, h);
                                ++peeled;
                            }
                        }
                    }
                    if (peeled < 2 && add_le_limit(r, s, L, rp)) {
                        if (query_any_depth(ht_keys, ht_meta, bloom, rp, rpm, rpc)) {
                            uint8_t tot = static_cast<uint8_t>(base_cost + 1U + rpc);
                            if (tot <= best_costs[t] + 1U) {
                                RawHit h{q, M, rp, is_plus ? HIT_MQ_PLUS_R_MINUS_S : HIT_MQ_MINUS_R_MINUS_S,
                                         0U, tot, src, m_meta, rpm, qm, j};
                                record_hit(raw_hits, bucket_counts, best_costs, t, h);
                                ++peeled;
                            }
                        }
                    }
                }
            }
        }
        return;
    }

    // Symmetric quotient peel: if q missed, check r (including D3 when m_cost==0!) and peel q = s*q' or q' +/- s!
    if (allow_peel && c_enable_bilin_peel && m_cost <= 1U) {
        uint32_t rm = kMetaNone;
        uint8_t rc = 0;
        bool r_ok = false;
        if (m_cost == 0U) {
            r_ok = query_any_depth(ht_keys, ht_meta, bloom, r, rm, rc);
        } else {
            rm = ht_lookup(ht_keys, ht_meta, r);
            if (rm != kMetaNone) {
                rc = static_cast<uint8_t>(meta_depth(rm));
                r_ok = true;
            }
        }
        if (r_ok) {
            uint32_t base_cost = static_cast<uint32_t>(m_cost) + static_cast<uint32_t>(rc) + 3U;
            if ((m_cost == 0U || (m_cost + rc) <= 3U) && base_cost <= best_costs[t] + 1U) {
                const uint64_t L = c_limit;
                const uint32_t nb = static_cast<uint32_t>(c_n_b);
                int peeled = 0;
                for (uint32_t j = 0; j < nb && peeled < 2; ++j) {
                    const uint64_t s = c_B[j];
                    uint64_t qp = 0;
                    uint32_t qpm = kMetaNone;
                    uint8_t qpc = 0;

                    if (s >= 2ULL && c_B_fdiv[j].try_div(q, qp) && qp >= 1ULL) {
                        if (query_any_depth(ht_keys, ht_meta, bloom, qp, qpm, qpc)) {
                            uint8_t tot = static_cast<uint8_t>(base_cost + qpc);
                            if (tot <= best_costs[t] + 1U) {
                                RawHit h{qp, M, r, is_plus ? HIT_M_SQ_PLUS_R : HIT_M_SQ_MINUS_R,
                                         0U, tot, src, m_meta, rm, qpm, j};
                                record_hit(raw_hits, bucket_counts, best_costs, t, h);
                                ++peeled;
                            }
                        }
                    }
                    if (peeled < 2 && q > s) {
                        qp = q - s;
                        if (query_any_depth(ht_keys, ht_meta, bloom, qp, qpm, qpc)) {
                            uint8_t tot = static_cast<uint8_t>(base_cost + qpc);
                            if (tot <= best_costs[t] + 1U) {
                                RawHit h{qp, M, r, is_plus ? HIT_M_QPS_PLUS_R : HIT_M_QPS_MINUS_R,
                                         0U, tot, src, m_meta, rm, qpm, j};
                                record_hit(raw_hits, bucket_counts, best_costs, t, h);
                                ++peeled;
                            }
                        }
                    }
                    if (peeled < 2 && add_le_limit(q, s, L, qp)) {
                        if (query_any_depth(ht_keys, ht_meta, bloom, qp, qpm, qpc)) {
                            uint8_t tot = static_cast<uint8_t>(base_cost + qpc);
                            if (tot <= best_costs[t] + 1U) {
                                RawHit h{qp, M, r, is_plus ? HIT_M_QMS_PLUS_R : HIT_M_QMS_MINUS_R,
                                         0U, tot, src, m_meta, rm, qpm, j};
                                record_hit(raw_hits, bucket_counts, best_costs, t, h);
                                ++peeled;
                            }
                        }
                    }
                }
            }
        }
    }
}

// Massively parallel (b_idx, dk, t) Bilinear Quotient-Residue Oracle for x in B (cost 0).
// Launches nb * 25 * n_t (~67k) independent threads across all SMs (<2ms on RTX 2070!),
// unlocking D3 x D4 B-peels on both r and q at cost <= 9!
__global__ void k_probe_bilinear_res_b(
    const uint64_t* __restrict__ ht_keys,
    const uint32_t* __restrict__ ht_meta,
    const uint64_t* __restrict__ bloom,
    uint32_t tid_offset,
    uint32_t chunk_len,
    RawHit* raw_hits,
    uint32_t* bucket_counts,
    uint32_t* best_costs) {
    constexpr int kRad = 12;
    constexpr uint32_t kSpan = static_cast<uint32_t>(2 * kRad + 1);
    const uint32_t local_tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (local_tid >= chunk_len) return;
    const uint32_t tid = tid_offset + local_tid;
    const uint32_t nb = static_cast<uint32_t>(c_n_b);
    const uint32_t nt = static_cast<uint32_t>(c_n_t);
    const uint32_t total = nb * kSpan * nt;
    if (tid >= total) return;

    const int t = static_cast<int>(tid % nt);
    const uint32_t tmp = tid / nt;
    const int dk = static_cast<int>(tmp % kSpan) - kRad;
    const uint32_t b_idx = tmp / kSpan;

    if (best_costs[t] <= 2U) return;
    const uint64_t x = c_B[b_idx];
    if (x <= 1ULL) return;
    const uint64_t T = c_targets[t];
    if (x >= T) return;
    const uint64_t L = c_limit;

    const uint64_t q0 = T / x;
    if (dk < 0 && q0 <= static_cast<uint64_t>(-dk)) return;
    const uint64_t qk = (dk >= 0) ? (q0 + static_cast<uint64_t>(dk))
                                  : (q0 - static_cast<uint64_t>(-dk));
    if (qk == 0ULL) return;

    uint64_t prod = 0;
    if (!mul_le_limit(qk, x, L, prod)) return;

    const bool do_peel = (dk >= -6 && dk <= 6) || !has_enough_cheap_hits(bucket_counts, t, 8, 6U);
    if (prod == T) {
        uint32_t qm = kMetaNone;
        uint8_t qc = 0;
        if (query_any_depth(ht_keys, ht_meta, bloom, qk, qm, qc)) {
            uint8_t tot = static_cast<uint8_t>(qc + 1U);
            if (tot <= best_costs[t] + 1U) {
                RawHit h{qk, 0ULL, x, HIT_Q_OP_U, OP_MUL, tot, SRC_BILIN_RES, kMetaNone, b_idx, qm, 0U};
                record_hit(raw_hits, bucket_counts, best_costs, t, h);
            }
        }
    } else if (prod < T) {
        bilin_check_pair(ht_keys, ht_meta, bloom, raw_hits, bucket_counts, best_costs,
                         t, x, b_idx, 0U, qk, T - prod, true, SRC_BILIN_RES, do_peel);
    } else {
        bilin_check_pair(ht_keys, ht_meta, bloom, raw_hits, bucket_counts, best_costs,
                         t, x, b_idx, 0U, qk, prod - T, false, SRC_BILIN_RES, do_peel);
    }
}

// Massively parallel (d1_idx, t) Scale-Matched Bilinear Quotient-Residue Oracle for all x in D1 (cost 1).
// Spreads n_d1 * n_t (~110k) threads across all SMs (5x faster than 7-block serial loop!).
__global__ void k_probe_bilinear_res_bd1(
    const uint64_t* __restrict__ ht_keys,
    const uint32_t* __restrict__ ht_meta,
    const uint64_t* __restrict__ bloom,
    const uint64_t* __restrict__ d1_vals,
    uint32_t n_d1,
    uint32_t tid_offset,
    uint32_t chunk_len,
    RawHit* raw_hits,
    uint32_t* bucket_counts,
    uint32_t* best_costs) {
    const uint32_t local_tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (local_tid >= chunk_len) return;
    const uint32_t tid = tid_offset + local_tid;
    const uint32_t nt = static_cast<uint32_t>(c_n_t);
    const uint32_t total = n_d1 * nt;
    if (tid >= total) return;

    const int t = static_cast<int>(tid % nt);
    const uint32_t d1_idx = tid / nt;

    if (best_costs[t] <= 2U) return;
    const uint64_t x = d1_vals[d1_idx];
    if (x <= 1ULL) return;
    const uint64_t T = c_targets[t];
    if (x >= T) return;

    const uint32_t x_meta = (1U << 24) | d1_idx;
    const uint8_t x_cost = 1U;
    const uint64_t L = c_limit;

    const uint64_t q = T / x;
    const uint64_t r = T - q * x;
    const bool do_peel = !has_enough_cheap_hits(bucket_counts, t, 7, 6U);

    if (r == 0ULL) {
        uint32_t qm = kMetaNone;
        uint8_t qc = 0;
        if (q >= 1ULL && query_any_depth(ht_keys, ht_meta, bloom, q, qm, qc)) {
            uint8_t tot = static_cast<uint8_t>(x_cost + qc + 1U);
            if (tot <= best_costs[t] + 1U) {
                RawHit h{q, 0ULL, x, HIT_Q_OP_U, OP_MUL, tot, SRC_BILIN_RES, kMetaNone, x_meta, qm, 0U};
                record_hit(raw_hits, bucket_counts, best_costs, t, h);
            }
        }
    } else {
        // Floor pair (q, r): q * x <= T <= L ALWAYS!
        bilin_check_pair(ht_keys, ht_meta, bloom, raw_hits, bucket_counts, best_costs,
                         t, x, x_meta, x_cost, q, r, true, SRC_BILIN_RES, do_peel);

        // Ceiling pair (q + 1, x - r): guarded by (q + 1) * x <= L!
        uint64_t prod1 = 0;
        if (mul_le_limit(q + 1ULL, x, L, prod1) && prod1 > T) {
            bilin_check_pair(ht_keys, ht_meta, bloom, raw_hits, bucket_counts, best_costs,
                             t, x, x_meta, x_cost, q + 1ULL, prod1 - T, false, SRC_BILIN_RES, do_peel);
        }
    }

    // Nearby shifts dk = -1, +2, -2 (direct dual-probe)
    if (best_costs[t] >= 5U && !has_enough_cheap_hits(bucket_counts, t, 7, 8U)) {
        if (q >= 2ULL) {
            uint64_t rm1 = 0;
            if (add_le_limit(r, x, L, rm1)) {
                bilin_check_pair(ht_keys, ht_meta, bloom, raw_hits, bucket_counts, best_costs,
                                 t, x, x_meta, x_cost, q - 1ULL, rm1, true, SRC_BILIN_RES, false);
            }
        }
        uint64_t prod2 = 0;
        if (mul_le_limit(q + 2ULL, x, L, prod2) && prod2 > T) {
            bilin_check_pair(ht_keys, ht_meta, bloom, raw_hits, bucket_counts, best_costs,
                             t, x, x_meta, x_cost, q + 2ULL, prod2 - T, false, SRC_BILIN_RES, false);
        }
        if (best_costs[t] >= 8U && q >= 3ULL) {
            uint64_t prodm2 = 0;
            if (mul_le_limit(q - 2ULL, x, L, prodm2) && prodm2 < T) {
                bilin_check_pair(ht_keys, ht_meta, bloom, raw_hits, bucket_counts, best_costs,
                                 t, x, x_meta, x_cost, q - 2ULL, T - prodm2, true, SRC_BILIN_RES, false);
            }
        }
    }
}

// Scale-Matched Bilinear Quotient-Residue Oracle for x in D2 ∩ [band_lo, band_hi].
// Fast per-target scale gating [c_div_lo[t], c_div_hi[t]] keeps both q and r near sqrt(T)!
__global__ void k_probe_bilinear_res_d2(
    const uint64_t* __restrict__ ht_keys,
    const uint32_t* __restrict__ ht_meta,
    const uint64_t* __restrict__ bloom,
    const uint64_t* __restrict__ div_d2_vals,
    const uint32_t* __restrict__ div_d2_meta,
    uint32_t n_div_d2,
    uint32_t tid_offset,
    uint32_t chunk_len,
    RawHit* raw_hits,
    uint32_t* bucket_counts,
    uint32_t* best_costs) {
    const uint32_t local_tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (local_tid >= chunk_len) return;
    const uint32_t tid = tid_offset + local_tid;
    if (tid >= n_div_d2) return;

    const uint64_t x = div_d2_vals[tid];
    const uint32_t x_meta = div_d2_meta[tid];
    const uint64_t L = c_limit;

    for (int t = 0; t < c_n_t; ++t) {
        if (x < c_div_lo[t] || x > c_div_hi[t]) continue;
        if (best_costs[t] <= 4U) continue;
        if (has_enough_cheap_hits(bucket_counts, t, 6, 8U)) continue;

        const uint64_t T = c_targets[t];
        if (x >= T) continue;

        const uint64_t q = T / x;
        const uint64_t r = T - q * x;

        if (r == 0ULL) {
            uint32_t qm = kMetaNone;
            uint8_t qc = 0;
            if (q >= 1ULL && query_any_depth(ht_keys, ht_meta, bloom, q, qm, qc)) {
                uint8_t tot = static_cast<uint8_t>(2U + qc + 1U);
                if (tot <= best_costs[t] + 1U) {
                    RawHit h{q, 0ULL, x, HIT_Q_OP_U, OP_MUL, tot, SRC_BILIN_RES, kMetaNone, x_meta, qm, 0U};
                    record_hit(raw_hits, bucket_counts, best_costs, t, h);
                }
            }
            continue;
        }

        // Floor pair (q, r): always <= T <= L!
        bilin_check_pair(ht_keys, ht_meta, bloom, raw_hits, bucket_counts, best_costs,
                         t, x, x_meta, 2U, q, r, true, SRC_BILIN_RES, false);

        // Ceiling pair (q + 1, x - r): guarded by (q + 1) * x <= L!
        uint64_t prod1 = 0;
        if (mul_le_limit(q + 1ULL, x, L, prod1) && prod1 > T) {
            bilin_check_pair(ht_keys, ht_meta, bloom, raw_hits, bucket_counts, best_costs,
                             t, x, x_meta, 2U, q + 1ULL, prod1 - T, false, SRC_BILIN_RES, false);
        }

        // Extra shifts dk = -1, +2, -2 when target still needs cheaper/more hits
        if (best_costs[t] >= 9U && !has_enough_cheap_hits(bucket_counts, t, 8, 6U)) {
            if (q >= 2ULL) {
                uint64_t rm1 = 0;
                if (add_le_limit(r, x, L, rm1)) {
                    bilin_check_pair(ht_keys, ht_meta, bloom, raw_hits, bucket_counts, best_costs,
                                     t, x, x_meta, 2U, q - 1ULL, rm1, true, SRC_BILIN_RES, false);
                }
            }
            uint64_t prod2 = 0;
            if (mul_le_limit(q + 2ULL, x, L, prod2) && prod2 > T) {
                bilin_check_pair(ht_keys, ht_meta, bloom, raw_hits, bucket_counts, best_costs,
                                 t, x, x_meta, 2U, q + 2ULL, prod2 - T, false, SRC_BILIN_RES, false);
            }
            if (best_costs[t] >= 8U && q >= 3ULL) {
                uint64_t prodm2 = 0;
                if (mul_le_limit(q - 2ULL, x, L, prodm2) && prodm2 < T) {
                    bilin_check_pair(ht_keys, ht_meta, bloom, raw_hits, bucket_counts, best_costs,
                                     t, x, x_meta, 2U, q - 2ULL, T - prodm2, true, SRC_BILIN_RES, false);
                }
            }
        }
    }
}

// Wide-range D2 fallback sweep for asymmetric (tiny r, D3 q) and (tiny q, D3 r) hits outside [c_div_lo, c_div_hi].
// Skips targets that already have >= 6 cheap hits (cost <= 7), guaranteeing 0 fallbacks with minimal overhead!
__global__ void k_probe_p2_d2_wide(
    const uint64_t* __restrict__ ht_keys,
    const uint32_t* __restrict__ ht_meta,
    const uint64_t* __restrict__ bloom,
    const uint64_t* __restrict__ d2_vals,
    uint32_t n_d2,
    uint32_t tid_offset,
    uint32_t chunk_len,
    RawHit* raw_hits,
    uint32_t* bucket_counts,
    uint32_t* best_costs) {
    const uint32_t local_tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (local_tid >= chunk_len) return;
    const uint32_t tid = tid_offset + local_tid;
    if (tid >= n_d2) return;

    const uint64_t x = d2_vals[tid];
    if (x <= 1ULL) return;
    const uint32_t x_meta = (2U << 24) | tid;
    const uint64_t L = c_limit;

    for (int t = 0; t < c_n_t; ++t) {
        if (x >= c_div_lo[t] && x <= c_div_hi[t]) continue;
        if (best_costs[t] <= 7U) continue;
        if (has_enough_cheap_hits(bucket_counts, t, 8, 4U)) continue;

        const uint64_t T = c_targets[t];
        if (x >= T) continue;

        const uint64_t q = T / x;
        const uint64_t r = T - q * x;
        if (r == 0ULL) continue;

        bilin_check_pair(ht_keys, ht_meta, bloom, raw_hits, bucket_counts, best_costs,
                         t, x, x_meta, 2U, q, r, true, SRC_P2_WIDE, false);

        uint64_t prod1 = 0;
        if (mul_le_limit(q + 1ULL, x, L, prod1) && prod1 > T) {
            bilin_check_pair(ht_keys, ht_meta, bloom, raw_hits, bucket_counts, best_costs,
                             t, x, x_meta, 2U, q + 1ULL, prod1 - T, false, SRC_P2_WIDE, false);
        }
        if (best_costs[t] >= 8U) {
            if (q >= 2ULL) {
                uint64_t rm1 = 0;
                if (add_le_limit(r, x, L, rm1)) {
                    bilin_check_pair(ht_keys, ht_meta, bloom, raw_hits, bucket_counts, best_costs,
                                     t, x, x_meta, 2U, q - 1ULL, rm1, true, SRC_P2_WIDE, false);
                }
            }
            uint64_t prod2 = 0;
            if (mul_le_limit(q + 2ULL, x, L, prod2) && prod2 > T) {
                bilin_check_pair(ht_keys, ht_meta, bloom, raw_hits, bucket_counts, best_costs,
                                 t, x, x_meta, 2U, q + 2ULL, prod2 - T, false, SRC_P2_WIDE, false);
            }
        }
    }
}

// Wide-shift P2 for M in B (skipping [-1..+2] already handled by bilinear_res_bd1).
__global__ void k_probe_p2_b_wide(
    const uint64_t* __restrict__ ht_keys,
    const uint32_t* __restrict__ ht_meta,
    const uint64_t* __restrict__ bloom,
    uint32_t tid_offset,
    uint32_t chunk_len,
    RawHit* raw_hits,
    uint32_t* bucket_counts,
    uint32_t* best_costs) {
    constexpr int kRadius = 384;
    constexpr int kSpan = 2 * kRadius + 1;
    const uint32_t local_tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (local_tid >= chunk_len) return;
    const uint32_t tid = tid_offset + local_tid;
    const uint32_t nb = static_cast<uint32_t>(c_n_b);
    if (tid >= nb * static_cast<uint32_t>(kSpan)) return;

    const uint32_t b_idx = tid / static_cast<uint32_t>(kSpan);
    const int dk = static_cast<int>(tid % static_cast<uint32_t>(kSpan)) - kRadius;
    if (dk >= -12 && dk <= 12) return;
    const uint64_t M = c_B[b_idx];
    if (M <= 1ULL) return;
    if (M < 64ULL && (dk < -64 || dk > 64)) return;
    const uint64_t L = c_limit;

    for (int t = 0; t < c_n_t; ++t) {
        if (best_costs[t] <= 4U) continue;
        if ((dk < -192 || dk > 192) && has_enough_cheap_hits(bucket_counts, t, 6, 4U)) continue;
        const uint64_t T = c_targets[t];
        if (M >= T) continue;

        const uint64_t q0 = T / M;
        if (dk < 0 && q0 <= static_cast<uint64_t>(-dk)) continue;
        const uint64_t q = (dk >= 0) ? (q0 + static_cast<uint64_t>(dk))
                                     : (q0 - static_cast<uint64_t>(-dk));
        if (q == 0ULL) continue;
        uint64_t prod = 0;
        if (!mul_le_limit(M, q, L, prod)) continue;
        if (prod == T) continue;
        if (prod < T) {
            bilin_check_pair(ht_keys, ht_meta, bloom, raw_hits, bucket_counts, best_costs,
                             t, M, b_idx, 0U, q, T - prod, true, SRC_P2_WIDE, false);
        } else {
            bilin_check_pair(ht_keys, ht_meta, bloom, raw_hits, bucket_counts, best_costs,
                             t, M, b_idx, 0U, q, prod - T, false, SRC_P2_WIDE, false);
        }
    }
}

// Wide-shift P2 for M in D1 (dk in {-6..-2, +3..+6}, skipping [-1..+2]).
__global__ void k_probe_p2_d1_wide(
    const uint64_t* __restrict__ ht_keys,
    const uint32_t* __restrict__ ht_meta,
    const uint64_t* __restrict__ bloom,
    const uint64_t* __restrict__ d1_vals,
    uint32_t n_d1,
    uint32_t tid_offset,
    uint32_t chunk_len,
    RawHit* raw_hits,
    uint32_t* bucket_counts,
    uint32_t* best_costs) {
    constexpr int kOffsets[8] = {-6, -5, -4, -3, 3, 4, 5, 6};
    constexpr uint32_t kNumOff = 8U;
    const uint32_t local_tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (local_tid >= chunk_len) return;
    const uint32_t tid = tid_offset + local_tid;
    if (tid >= n_d1 * kNumOff) return;

    const uint32_t d1_idx = tid / kNumOff;
    const int dk = kOffsets[tid % kNumOff];
    const uint64_t M = d1_vals[d1_idx];
    if (M <= 1ULL) return;
    const uint32_t m_meta = (1U << 24) | d1_idx;
    const uint64_t L = c_limit;

    for (int t = 0; t < c_n_t; ++t) {
        if (best_costs[t] <= 4U) continue;
        if (has_enough_cheap_hits(bucket_counts, t, 6, 8U)) continue;
        const uint64_t T = c_targets[t];
        if (M >= T) continue;

        const uint64_t q0 = T / M;
        if (dk < 0 && q0 <= static_cast<uint64_t>(-dk)) continue;
        const uint64_t q = (dk >= 0) ? (q0 + static_cast<uint64_t>(dk))
                                     : (q0 - static_cast<uint64_t>(-dk));
        if (q == 0ULL) continue;
        uint64_t prod = 0;
        if (!mul_le_limit(M, q, L, prod)) continue;
        if (prod == T) continue;
        if (prod < T) {
            bilin_check_pair(ht_keys, ht_meta, bloom, raw_hits, bucket_counts, best_costs,
                             t, M, m_meta, 1U, q, T - prod, true, SRC_P2_WIDE, false);
        } else {
            bilin_check_pair(ht_keys, ht_meta, bloom, raw_hits, bucket_counts, best_costs,
                             t, M, m_meta, 1U, q, prod - T, false, SRC_P2_WIDE, false);
        }
    }
}

__global__ void k_probe_p3a(
    const uint64_t* __restrict__ ht_keys,
    const uint32_t* __restrict__ ht_meta,
    const uint64_t* __restrict__ bloom,
    const uint64_t* __restrict__ d1_vals,
    uint32_t n_d1,
    const uint64_t* __restrict__ d2_vals,
    uint32_t n_d2,
    uint32_t tid_offset,
    uint32_t chunk_len,
    RawHit* raw_hits,
    uint32_t* bucket_counts,
    uint32_t* best_costs) {
    const uint32_t local_tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (local_tid >= chunk_len) return;
    const uint32_t tid = tid_offset + local_tid;
    const uint32_t nb = static_cast<uint32_t>(c_n_b);
    const uint32_t total = nb + n_d1 + n_d2;
    if (tid >= total) return;

    uint64_t R = 0;
    uint32_t r_meta = 0;
    uint8_t r_cost = 0;
    if (tid < nb) {
        R = c_B[tid];
        r_meta = tid;
        r_cost = 0U;
    } else if (tid < nb + n_d1) {
        uint32_t idx = tid - nb;
        R = d1_vals[idx];
        r_meta = (1U << 24) | idx;
        r_cost = 1U;
    } else {
        uint32_t idx = tid - nb - n_d1;
        R = d2_vals[idx];
        r_meta = (2U << 24) | idx;
        r_cost = 2U;
    }
    const uint64_t L = c_limit;
    const uint64_t min_m = (r_cost >= 2U) ? 11ULL : 2ULL;

    for (int t = 0; t < c_n_t; ++t) {
        if (r_cost >= 2U && (best_costs[t] <= 6U || has_enough_cheap_hits(bucket_counts, t, 7, 4U))) continue;
        if (r_cost == 1U && best_costs[t] <= 4U) continue;
        const uint64_t T = c_targets[t];

        for (uint32_t j = 0; j < nb; ++j) {
            const uint64_t m = c_B[j];
            if (m < min_m) continue;
            uint64_t q = 0;

            if (T > R && c_B_fdiv[j].try_div(T - R, q) && q >= 1ULL) {
                uint32_t qm = kMetaNone;
                uint8_t qc = 0;
                if (query_any_depth(ht_keys, ht_meta, bloom, q, qm, qc)) {
                    uint8_t tot = static_cast<uint8_t>(r_cost + qc + 2U);
                    if (tot <= best_costs[t] + 1U) {
                        RawHit h{q, m, R, HIT_MQ_PLUS_R, 0U, tot, SRC_P3A, j, r_meta, qm, 0U};
                        record_hit(raw_hits, bucket_counts, best_costs, t, h);
                    }
                }
            }
            uint64_t sum = 0;
            if (add_le_limit(T, R, L, sum) && c_B_fdiv[j].try_div(sum, q) && q >= 1ULL) {
                uint32_t qm = kMetaNone;
                uint8_t qc = 0;
                if (query_any_depth(ht_keys, ht_meta, bloom, q, qm, qc)) {
                    uint8_t tot = static_cast<uint8_t>(r_cost + qc + 2U);
                    if (tot <= best_costs[t] + 1U) {
                        RawHit h{q, m, R, HIT_MQ_MINUS_R, 0U, tot, SRC_P3A, j, r_meta, qm, 0U};
                        record_hit(raw_hits, bucket_counts, best_costs, t, h);
                    }
                }
            }
        }
    }
}

__global__ void k_probe_p3b(
    const uint64_t* __restrict__ ht_keys,
    const uint32_t* __restrict__ ht_meta,
    const uint64_t* __restrict__ bloom,
    const uint64_t* __restrict__ d1_vals,
    uint32_t n_d1,
    const uint64_t* __restrict__ d2_vals,
    uint32_t n_d2,
    uint32_t tid_offset,
    uint32_t chunk_len,
    RawHit* raw_hits,
    uint32_t* bucket_counts,
    uint32_t* best_costs) {
    const uint32_t local_tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (local_tid >= chunk_len) return;
    const uint32_t tid = tid_offset + local_tid;
    const uint32_t nb = static_cast<uint32_t>(c_n_b);
    const uint32_t total = nb + n_d1 + n_d2;
    if (tid >= total) return;

    uint64_t R = 0;
    uint32_t r_meta = 0;
    uint8_t r_cost = 0;
    if (tid < nb) {
        R = c_B[tid];
        r_meta = tid;
        r_cost = 0U;
    } else if (tid < nb + n_d1) {
        uint32_t idx = tid - nb;
        R = d1_vals[idx];
        r_meta = (1U << 24) | idx;
        r_cost = 1U;
    } else {
        uint32_t idx = tid - nb - n_d1;
        R = d2_vals[idx];
        r_meta = (2U << 24) | idx;
        r_cost = 2U;
    }
    const uint64_t L = c_limit;

    for (int t = 0; t < c_n_t; ++t) {
        if (r_cost >= 2U && (best_costs[t] <= 6U || has_enough_cheap_hits(bucket_counts, t, 7, 4U))) continue;
        const uint64_t T = c_targets[t];
        int checked_m = 0;

        for (uint32_t j = 0; j < nb; ++j) {
            const uint64_t m = c_B[j];
            if (m <= 1ULL) continue;
            uint64_t X = 0;
            if (!mul_le_limit(m, T, L, X)) continue;
            if (r_cost >= 2U && checked_m >= 2) break;
            ++checked_m;

            uint32_t qm = kMetaNone;
            uint8_t qc = 0;
            uint64_t q = 0;

            if (X > R) {
                q = X - R;
                if (query_any_depth(ht_keys, ht_meta, bloom, q, qm, qc)) {
                    uint8_t tot = static_cast<uint8_t>(r_cost + qc + 2U);
                    if (tot <= best_costs[t] + 1U) {
                        RawHit h{q, m, R, HIT_Q_PLUS_R_DIV_M, 0U, tot, SRC_P3B, j, r_meta, qm, 0U};
                        record_hit(raw_hits, bucket_counts, best_costs, t, h);
                    }
                }
            }
            if (add_le_limit(X, R, L, q)) {
                if (query_any_depth(ht_keys, ht_meta, bloom, q, qm, qc)) {
                    uint8_t tot = static_cast<uint8_t>(r_cost + qc + 2U);
                    if (tot <= best_costs[t] + 1U) {
                        RawHit h{q, m, R, HIT_Q_MINUS_R_DIV_M, 0U, tot, SRC_P3B, j, r_meta, qm, 0U};
                        record_hit(raw_hits, bucket_counts, best_costs, t, h);
                    }
                }
            }
            if (R > X) {
                q = R - X;
                if (query_any_depth(ht_keys, ht_meta, bloom, q, qm, qc)) {
                    uint8_t tot = static_cast<uint8_t>(r_cost + qc + 2U);
                    if (tot <= best_costs[t] + 1U) {
                        RawHit h{q, m, R, HIT_R_MINUS_Q_DIV_M, 0U, tot, SRC_P3B, j, r_meta, qm, 0U};
                        record_hit(raw_hits, bucket_counts, best_costs, t, h);
                    }
                }
            }
        }
    }
}

__global__ void k_probe_p3c(
    const uint64_t* __restrict__ ht_keys,
    const uint32_t* __restrict__ ht_meta,
    const uint64_t* __restrict__ bloom,
    const uint64_t* __restrict__ d3_sample_vals,
    uint32_t n_sample,
    uint32_t tid_offset,
    uint32_t chunk_len,
    RawHit* raw_hits,
    uint32_t* bucket_counts,
    uint32_t* best_costs) {
    const uint32_t local_tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (local_tid >= chunk_len) return;
    const uint32_t tid = tid_offset + local_tid;
    if (tid >= n_sample) return;

    const uint64_t u = d3_sample_vals[tid];
    const uint64_t L = c_limit;

    for (int t = 0; t < c_n_t; ++t) {
        if (best_costs[t] <= 5U) continue;
        if (has_enough_cheap_hits(bucket_counts, t, 6, 6U)) continue;
        const uint64_t T = c_targets[t];
        uint32_t qm = kMetaNone;
        uint8_t qc = 0;
        uint64_t q = 0;

        if (T > u) {
            q = T - u;
            if (query_any_depth(ht_keys, ht_meta, bloom, q, qm, qc)) {
                uint8_t tot = static_cast<uint8_t>(qc + 4U);
                if (tot <= best_costs[t] + 1U) {
                    RawHit h{q, 0ULL, u, HIT_Q_OP_U, OP_ADD, tot, SRC_P3C, kMetaNone, kMetaNone, qm, 0U};
                    record_hit(raw_hits, bucket_counts, best_costs, t, h);
                }
            }
        }
        if (add_le_limit(T, u, L, q)) {
            if (query_any_depth(ht_keys, ht_meta, bloom, q, qm, qc)) {
                uint8_t tot = static_cast<uint8_t>(qc + 4U);
                if (tot <= best_costs[t] + 1U) {
                    RawHit h{q, 0ULL, u, HIT_Q_OP_U, OP_SUB, tot, SRC_P3C, kMetaNone, kMetaNone, qm, 0U};
                    record_hit(raw_hits, bucket_counts, best_costs, t, h);
                }
            }
        }
        if (u > T) {
            q = u - T;
            if (query_any_depth(ht_keys, ht_meta, bloom, q, qm, qc)) {
                uint8_t tot = static_cast<uint8_t>(qc + 4U);
                if (tot <= best_costs[t] + 1U) {
                    RawHit h{q, 0ULL, u, HIT_U_OP_Q, OP_SUB, tot, SRC_P3C, kMetaNone, kMetaNone, qm, 0U};
                    record_hit(raw_hits, bucket_counts, best_costs, t, h);
                }
            }
        }
    }
}

// ----------------------------------------------------------------------------
// Stage 2: Exact GPU D3 Witness Reconstruction & Step Unpacking (0 FP leakage!)
// ----------------------------------------------------------------------------

__device__ inline bool push_step_unique(
    OpStep* steps,
    uint8_t& n_ops,
    uint64_t a,
    uint64_t b,
    uint8_t op,
    uint64_t res) {
    for (int i = 0; i < c_n_b; ++i) {
        if (c_B[i] == res) return true;
    }
    for (uint8_t i = 0; i < n_ops; ++i) {
        if (steps[i].res == res) return true;
    }
    uint64_t check = 0;
    if (!apply_op_exact(a, b, op, c_limit, check) || check != res) return false;
    if (n_ops >= static_cast<uint8_t>(kMaxStepsPerHit)) return false;
    steps[n_ops].a = a;
    steps[n_ops].b = b;
    steps[n_ops].res = res;
    steps[n_ops].op = op;
    ++n_ops;
    return true;
}

__device__ inline bool unpack_d1(
    uint32_t d1_idx,
    const uint64_t* __restrict__ d1_vals,
    const uint32_t* __restrict__ d1_recs,
    OpStep* steps,
    uint8_t& n_ops) {
    uint32_t rec = d1_recs[d1_idx];
    uint8_t op = static_cast<uint8_t>((rec >> 16) & 3U);
    uint32_t ia = (rec >> 8) & 0xFFU;
    uint32_t ib = rec & 0xFFU;
    return push_step_unique(steps, n_ops, c_B[ia], c_B[ib], op, d1_vals[d1_idx]);
}

__device__ inline bool unpack_d2(
    uint32_t d2_idx,
    const uint64_t* __restrict__ d1_vals,
    const uint32_t* __restrict__ d1_recs,
    const uint64_t* __restrict__ d2_vals,
    const uint32_t* __restrict__ d2_recs,
    OpStep* steps,
    uint8_t& n_ops) {
    uint32_t rec = d2_recs[d2_idx];
    uint32_t dir = (rec >> 24) & 0xFU;
    uint32_t b_idx = (rec >> 16) & 0xFFU;
    uint32_t u_idx = rec & 0xFFFFU;
    if (!unpack_d1(u_idx, d1_vals, d1_recs, steps, n_ops)) return false;
    uint64_t u = d1_vals[u_idx];
    uint64_t k = c_B[b_idx];
    uint64_t v = d2_vals[d2_idx];
    switch (dir) {
        case 0U: return push_step_unique(steps, n_ops, u, k, OP_ADD, v);
        case 1U: return push_step_unique(steps, n_ops, u, k, OP_SUB, v);
        case 2U: return push_step_unique(steps, n_ops, k, u, OP_SUB, v);
        case 3U: return push_step_unique(steps, n_ops, u, k, OP_MUL, v);
        case 4U: return push_step_unique(steps, n_ops, u, k, OP_DIV, v);
        case 5U: return push_step_unique(steps, n_ops, k, u, OP_DIV, v);
        case 6U: return push_step_unique(steps, n_ops, u, u, OP_ADD, v);
        case 7U: return push_step_unique(steps, n_ops, u, u, OP_MUL, v);
        default: return false;
    }
}

__device__ inline bool unpack_known_meta(
    uint32_t meta,
    const uint64_t* __restrict__ d1_vals,
    const uint32_t* __restrict__ d1_recs,
    const uint64_t* __restrict__ d2_vals,
    const uint32_t* __restrict__ d2_recs,
    OpStep* steps,
    uint8_t& n_ops) {
    uint32_t depth = meta_depth(meta);
    uint32_t idx = meta_index(meta);
    if (depth == 0U) return true;
    if (depth == 1U) return unpack_d1(idx, d1_vals, d1_recs, steps, n_ops);
    if (depth == 2U) return unpack_d2(idx, d1_vals, d1_recs, d2_vals, d2_recs, steps, n_ops);
    return false;
}

struct D3Witness {
    int found;
    uint32_t meta_a;
    uint32_t meta_b;
    uint8_t op;
    uint8_t swap;
};

__device__ void block_find_witness(
    uint64_t val,
    const uint64_t* __restrict__ ht_keys,
    const uint32_t* __restrict__ ht_meta,
    const uint64_t* __restrict__ d1_vals,
    uint32_t n_d1,
    D3Witness* sw) {
    if (threadIdx.x == 0) {
        sw->found = 0;
        uint32_t m = ht_lookup(ht_keys, ht_meta, val);
        if (m != kMetaNone) {
            sw->found = 3;
            sw->meta_a = m;
        }
    }
    __syncthreads();
    if (sw->found != 0) return;

    const uint64_t L = c_limit;
    const uint32_t nb = static_cast<uint32_t>(c_n_b);

    if (threadIdx.x < nb) {
        const uint32_t j = threadIdx.x;
        const uint64_t k = c_B[j];
        uint64_t u = 0;
        auto try_chain = [&](uint64_t cand_u, uint8_t op, uint8_t swp) {
            if (sw->found != 0 || cand_u == 0ULL || cand_u > L) return;
            uint32_t um = ht_lookup(ht_keys, ht_meta, cand_u);
            if (um != kMetaNone) {
                uint64_t a = (swp == 1U) ? k : cand_u;
                uint64_t b = (swp == 1U) ? cand_u : ((swp == 2U) ? cand_u : k);
                uint64_t chk = 0;
                if (apply_op_exact(a, b, op, L, chk) && chk == val) {
                    if (atomicCAS(&sw->found, 0, 1) == 0) {
                        sw->meta_a = um;
                        sw->meta_b = j;
                        sw->op = op;
                        sw->swap = swp;
                    }
                }
            }
        };

        if (val > k) try_chain(val - k, OP_ADD, 0U);
        if (add_le_limit(val, k, L, u)) try_chain(u, OP_SUB, 0U);
        if (k > val) try_chain(k - val, OP_SUB, 1U);
        if (c_B_fdiv[j].try_div(val, u) && u >= 1ULL) try_chain(u, OP_MUL, 0U);
        if (mul_le_limit(val, k, L, u)) try_chain(u, OP_DIV, 0U);
        if (k >= val && (k % val) == 0ULL) try_chain(k / val, OP_DIV, 1U);
        if (j == 0U) {
            if ((val & 1ULL) == 0ULL) try_chain(val >> 1, OP_ADD, 2U);
            uint64_t r = isqrt64(val);
            if (r >= 1ULL && r * r == val) try_chain(r, OP_MUL, 2U);
        }
    }
    __syncthreads();
    if (sw->found != 0) return;

    for (uint32_t i = threadIdx.x; i < n_d1; i += blockDim.x) {
        if (sw->found != 0) break;
        const uint64_t a = d1_vals[i];
        uint64_t b = 0;
        auto try_tree = [&](uint64_t cand_b, uint8_t op, uint8_t swp) {
            if (sw->found != 0 || cand_b == 0ULL || cand_b > L) return;
            uint32_t bm = ht_lookup(ht_keys, ht_meta, cand_b);
            if (bm != kMetaNone && meta_depth(bm) <= 1U) {
                uint64_t lhs = (swp == 1U) ? cand_b : a;
                uint64_t rhs = (swp == 1U) ? a : cand_b;
                uint64_t chk = 0;
                if (apply_op_exact(lhs, rhs, op, L, chk) && chk == val) {
                    if (atomicCAS(&sw->found, 0, 2) == 0) {
                        sw->meta_a = (1U << 24) | i;
                        sw->meta_b = bm;
                        sw->op = op;
                        sw->swap = swp;
                    }
                }
            }
        };

        if (val > a) try_tree(val - a, OP_ADD, 0U);
        if (a > val) try_tree(a - val, OP_SUB, 0U);
        if (add_le_limit(val, a, L, b)) try_tree(b, OP_SUB, 1U);
        if ((val % a) == 0ULL) try_tree(val / a, OP_MUL, 0U);
        if (a >= val && (a % val) == 0ULL) try_tree(a / val, OP_DIV, 0U);
        if (mul_le_limit(val, a, L, b)) try_tree(b, OP_DIV, 1U);
    }
    __syncthreads();
}

__device__ inline uint64_t meta_value(
    uint32_t meta,
    const uint64_t* __restrict__ d1_vals,
    const uint64_t* __restrict__ d2_vals) {
    uint32_t d = meta_depth(meta);
    uint32_t idx = meta_index(meta);
    if (d == 0U) return c_B[idx];
    if (d == 1U) return d1_vals[idx];
    return d2_vals[idx];
}

__device__ inline bool unpack_d3_witness(
    const D3Witness& w,
    uint64_t val,
    const uint64_t* __restrict__ d1_vals,
    const uint32_t* __restrict__ d1_recs,
    const uint64_t* __restrict__ d2_vals,
    const uint32_t* __restrict__ d2_recs,
    OpStep* steps,
    uint8_t& n_ops) {
    if (w.found == 3) {
        return unpack_known_meta(w.meta_a, d1_vals, d1_recs, d2_vals, d2_recs, steps, n_ops);
    }
    if (w.found == 1) {
        if (!unpack_known_meta(w.meta_a, d1_vals, d1_recs, d2_vals, d2_recs, steps, n_ops)) return false;
        uint64_t u = meta_value(w.meta_a, d1_vals, d2_vals);
        uint64_t k = c_B[w.meta_b];
        uint64_t a = (w.swap == 1U) ? k : u;
        uint64_t b = (w.swap == 1U) ? u : ((w.swap == 2U) ? u : k);
        return push_step_unique(steps, n_ops, a, b, w.op, val);
    }
    if (w.found == 2) {
        if (!unpack_known_meta(w.meta_a, d1_vals, d1_recs, d2_vals, d2_recs, steps, n_ops)) return false;
        if (!unpack_known_meta(w.meta_b, d1_vals, d1_recs, d2_vals, d2_recs, steps, n_ops)) return false;
        uint64_t va = meta_value(w.meta_a, d1_vals, d2_vals);
        uint64_t vb = meta_value(w.meta_b, d1_vals, d2_vals);
        uint64_t a = (w.swap == 1U) ? vb : va;
        uint64_t b = (w.swap == 1U) ? va : vb;
        return push_step_unique(steps, n_ops, a, b, w.op, val);
    }
    return false;
}

__global__ void k_resolve_hits(
    const RawHit* __restrict__ raw_hits,
    const uint32_t* __restrict__ bucket_counts,
    const uint32_t* __restrict__ best_costs,
    const uint64_t* __restrict__ ht_keys,
    const uint32_t* __restrict__ ht_meta,
    const uint64_t* __restrict__ d1_vals,
    const uint32_t* __restrict__ d1_recs,
    uint32_t n_d1,
    const uint64_t* __restrict__ d2_vals,
    const uint32_t* __restrict__ d2_recs,
    uint32_t gid_offset,
    uint32_t chunk_blocks,
    ResolvedHit* out_hits) {
    if (blockIdx.x >= chunk_blocks) return;
    const uint32_t gid = gid_offset + blockIdx.x;
    const uint32_t t = gid / static_cast<uint32_t>(kMaxHitsPerTarget);
    const uint32_t local = gid % static_cast<uint32_t>(kMaxHitsPerTarget);
    const uint32_t bkt = local / static_cast<uint32_t>(kSlotsPerBucket);
    const uint32_t slot = local % static_cast<uint32_t>(kSlotsPerBucket);
    if (t >= static_cast<uint32_t>(c_n_t)) return;

    __shared__ RawHit sh;
    __shared__ D3Witness sw_q;
    __shared__ D3Witness sw_r;
    __shared__ int active;

    if (threadIdx.x == 0) {
        uint32_t cnt = bucket_counts[t * static_cast<uint32_t>(kNumCostBuckets) + bkt];
        if (cnt > static_cast<uint32_t>(kSlotsPerBucket)) cnt = static_cast<uint32_t>(kSlotsPerBucket);
        if (slot < cnt && bkt <= best_costs[t] + 1U) {
            sh = raw_hits[gid];
            active = (static_cast<uint32_t>(sh.total_cost) <= best_costs[t] + 1U) ? 1 : 0;
        } else {
            active = 0;
        }
        if (!active) out_hits[gid].status = 0U;
    }
    __syncthreads();
    if (!active) return;

    if (sh.q_meta != kMetaNone) {
        if (threadIdx.x == 0) {
            sw_q.found = 3;
            sw_q.meta_a = sh.q_meta;
        }
        __syncthreads();
    } else {
        block_find_witness(sh.val_q, ht_keys, ht_meta, d1_vals, n_d1, &sw_q);
    }

    const bool need_r = (sh.kind != HIT_DIRECT);
    if (need_r) {
        if (sh.r_meta != kMetaNone) {
            if (threadIdx.x == 0) {
                sw_r.found = 3;
                sw_r.meta_a = sh.r_meta;
            }
            __syncthreads();
        } else {
            block_find_witness(sh.val_r, ht_keys, ht_meta, d1_vals, n_d1, &sw_r);
        }
    }

    if (threadIdx.x != 0) return;

    ResolvedHit rh{};
    rh.target_idx = static_cast<uint16_t>(t);
    rh.status = 2U;
    rh.n_ops = 0U;
    rh.hit_kind = sh.kind;
    rh.probe_src = sh.probe_src;

    if (sw_q.found == 0 || (need_r && sw_r.found == 0)) {
        out_hits[gid] = rh;
        return;
    }

    bool ok = true;
    const uint64_t T = c_targets[t];
    const uint64_t L = c_limit;

    if (sh.kind >= HIT_MQ_PLUS_R) {
        if (sh.m_meta == kMetaNone) ok = false;
        else ok = ok && unpack_known_meta(sh.m_meta, d1_vals, d1_recs, d2_vals, d2_recs, rh.steps, rh.n_ops);
    }
    ok = ok && unpack_d3_witness(sw_q, sh.val_q, d1_vals, d1_recs, d2_vals, d2_recs, rh.steps, rh.n_ops);
    if (need_r) {
        ok = ok && unpack_d3_witness(sw_r, sh.val_r, d1_vals, d1_recs, d2_vals, d2_recs, rh.steps, rh.n_ops);
    }

    if (ok) {
        uint64_t m1 = 0, m2 = 0;
        const uint64_t S = (sh.extra < static_cast<uint32_t>(c_n_b)) ? c_B[sh.extra] : 0ULL;
        switch (sh.kind) {
            case HIT_DIRECT:
                ok = (sh.val_q == T);
                break;
            case HIT_Q_OP_U:
                ok = push_step_unique(rh.steps, rh.n_ops, sh.val_q, sh.val_r, sh.op, T);
                break;
            case HIT_U_OP_Q:
                ok = push_step_unique(rh.steps, rh.n_ops, sh.val_r, sh.val_q, sh.op, T);
                break;
            case HIT_MQ_PLUS_R:
                ok = mul_le_limit(sh.val_m, sh.val_q, L, m1) &&
                     push_step_unique(rh.steps, rh.n_ops, sh.val_m, sh.val_q, OP_MUL, m1) &&
                     push_step_unique(rh.steps, rh.n_ops, m1, sh.val_r, OP_ADD, T);
                break;
            case HIT_MQ_MINUS_R:
                ok = mul_le_limit(sh.val_m, sh.val_q, L, m1) &&
                     push_step_unique(rh.steps, rh.n_ops, sh.val_m, sh.val_q, OP_MUL, m1) &&
                     push_step_unique(rh.steps, rh.n_ops, m1, sh.val_r, OP_SUB, T);
                break;
            case HIT_Q_PLUS_R_DIV_M:
                ok = add_le_limit(sh.val_q, sh.val_r, L, m1) &&
                     push_step_unique(rh.steps, rh.n_ops, sh.val_q, sh.val_r, OP_ADD, m1) &&
                     push_step_unique(rh.steps, rh.n_ops, m1, sh.val_m, OP_DIV, T);
                break;
            case HIT_Q_MINUS_R_DIV_M:
                ok = (sh.val_q > sh.val_r) &&
                     push_step_unique(rh.steps, rh.n_ops, sh.val_q, sh.val_r, OP_SUB, sh.val_q - sh.val_r) &&
                     push_step_unique(rh.steps, rh.n_ops, sh.val_q - sh.val_r, sh.val_m, OP_DIV, T);
                break;
            case HIT_R_MINUS_Q_DIV_M:
                ok = (sh.val_r > sh.val_q) &&
                     push_step_unique(rh.steps, rh.n_ops, sh.val_r, sh.val_q, OP_SUB, sh.val_r - sh.val_q) &&
                     push_step_unique(rh.steps, rh.n_ops, sh.val_r - sh.val_q, sh.val_m, OP_DIV, T);
                break;
            // Scaled/shifted residue peels:
            case HIT_MQ_PLUS_SR:
                ok = (S > 0ULL) &&
                     mul_le_limit(sh.val_m, sh.val_q, L, m1) &&
                     mul_le_limit(S, sh.val_r, L, m2) &&
                     push_step_unique(rh.steps, rh.n_ops, sh.val_m, sh.val_q, OP_MUL, m1) &&
                     push_step_unique(rh.steps, rh.n_ops, S, sh.val_r, OP_MUL, m2) &&
                     push_step_unique(rh.steps, rh.n_ops, m1, m2, OP_ADD, T);
                break;
            case HIT_MQ_MINUS_SR:
                ok = (S > 0ULL) &&
                     mul_le_limit(sh.val_m, sh.val_q, L, m1) &&
                     mul_le_limit(S, sh.val_r, L, m2) &&
                     push_step_unique(rh.steps, rh.n_ops, sh.val_m, sh.val_q, OP_MUL, m1) &&
                     push_step_unique(rh.steps, rh.n_ops, S, sh.val_r, OP_MUL, m2) &&
                     push_step_unique(rh.steps, rh.n_ops, m1, m2, OP_SUB, T);
                break;
            case HIT_MQ_PLUS_R_PLUS_S:
                ok = (S > 0ULL) &&
                     mul_le_limit(sh.val_m, sh.val_q, L, m1) &&
                     add_le_limit(sh.val_r, S, L, m2) &&
                     push_step_unique(rh.steps, rh.n_ops, sh.val_m, sh.val_q, OP_MUL, m1) &&
                     push_step_unique(rh.steps, rh.n_ops, sh.val_r, S, OP_ADD, m2) &&
                     push_step_unique(rh.steps, rh.n_ops, m1, m2, OP_ADD, T);
                break;
            case HIT_MQ_PLUS_R_MINUS_S:
                ok = (S > 0ULL) && (sh.val_r > S) &&
                     mul_le_limit(sh.val_m, sh.val_q, L, m1) &&
                     push_step_unique(rh.steps, rh.n_ops, sh.val_m, sh.val_q, OP_MUL, m1) &&
                     push_step_unique(rh.steps, rh.n_ops, sh.val_r, S, OP_SUB, sh.val_r - S) &&
                     push_step_unique(rh.steps, rh.n_ops, m1, sh.val_r - S, OP_ADD, T);
                break;
            case HIT_MQ_MINUS_R_PLUS_S:
                ok = (S > 0ULL) &&
                     mul_le_limit(sh.val_m, sh.val_q, L, m1) &&
                     add_le_limit(sh.val_r, S, L, m2) &&
                     push_step_unique(rh.steps, rh.n_ops, sh.val_m, sh.val_q, OP_MUL, m1) &&
                     push_step_unique(rh.steps, rh.n_ops, sh.val_r, S, OP_ADD, m2) &&
                     push_step_unique(rh.steps, rh.n_ops, m1, m2, OP_SUB, T);
                break;
            case HIT_MQ_MINUS_R_MINUS_S:
                ok = (S > 0ULL) && (sh.val_r > S) &&
                     mul_le_limit(sh.val_m, sh.val_q, L, m1) &&
                     push_step_unique(rh.steps, rh.n_ops, sh.val_m, sh.val_q, OP_MUL, m1) &&
                     push_step_unique(rh.steps, rh.n_ops, sh.val_r, S, OP_SUB, sh.val_r - S) &&
                     push_step_unique(rh.steps, rh.n_ops, m1, sh.val_r - S, OP_SUB, T);
                break;
            // Symmetric quotient peels:
            case HIT_M_SQ_PLUS_R:
                ok = (S > 0ULL) &&
                     mul_le_limit(S, sh.val_q, L, m1) &&
                     mul_le_limit(sh.val_m, m1, L, m2) &&
                     push_step_unique(rh.steps, rh.n_ops, S, sh.val_q, OP_MUL, m1) &&
                     push_step_unique(rh.steps, rh.n_ops, sh.val_m, m1, OP_MUL, m2) &&
                     push_step_unique(rh.steps, rh.n_ops, m2, sh.val_r, OP_ADD, T);
                break;
            case HIT_M_SQ_MINUS_R:
                ok = (S > 0ULL) &&
                     mul_le_limit(S, sh.val_q, L, m1) &&
                     mul_le_limit(sh.val_m, m1, L, m2) &&
                     push_step_unique(rh.steps, rh.n_ops, S, sh.val_q, OP_MUL, m1) &&
                     push_step_unique(rh.steps, rh.n_ops, sh.val_m, m1, OP_MUL, m2) &&
                     push_step_unique(rh.steps, rh.n_ops, m2, sh.val_r, OP_SUB, T);
                break;
            case HIT_M_QPS_PLUS_R:
                ok = (S > 0ULL) &&
                     add_le_limit(sh.val_q, S, L, m1) &&
                     mul_le_limit(sh.val_m, m1, L, m2) &&
                     push_step_unique(rh.steps, rh.n_ops, sh.val_q, S, OP_ADD, m1) &&
                     push_step_unique(rh.steps, rh.n_ops, sh.val_m, m1, OP_MUL, m2) &&
                     push_step_unique(rh.steps, rh.n_ops, m2, sh.val_r, OP_ADD, T);
                break;
            case HIT_M_QMS_PLUS_R:
                ok = (S > 0ULL) && (sh.val_q > S) &&
                     mul_le_limit(sh.val_m, sh.val_q - S, L, m2) &&
                     push_step_unique(rh.steps, rh.n_ops, sh.val_q, S, OP_SUB, sh.val_q - S) &&
                     push_step_unique(rh.steps, rh.n_ops, sh.val_m, sh.val_q - S, OP_MUL, m2) &&
                     push_step_unique(rh.steps, rh.n_ops, m2, sh.val_r, OP_ADD, T);
                break;
            case HIT_M_QPS_MINUS_R:
                ok = (S > 0ULL) &&
                     add_le_limit(sh.val_q, S, L, m1) &&
                     mul_le_limit(sh.val_m, m1, L, m2) &&
                     push_step_unique(rh.steps, rh.n_ops, sh.val_q, S, OP_ADD, m1) &&
                     push_step_unique(rh.steps, rh.n_ops, sh.val_m, m1, OP_MUL, m2) &&
                     push_step_unique(rh.steps, rh.n_ops, m2, sh.val_r, OP_SUB, T);
                break;
            case HIT_M_QMS_MINUS_R:
                ok = (S > 0ULL) && (sh.val_q > S) &&
                     mul_le_limit(sh.val_m, sh.val_q - S, L, m2) &&
                     push_step_unique(rh.steps, rh.n_ops, sh.val_q, S, OP_SUB, sh.val_q - S) &&
                     push_step_unique(rh.steps, rh.n_ops, sh.val_m, sh.val_q - S, OP_MUL, m2) &&
                     push_step_unique(rh.steps, rh.n_ops, m2, sh.val_r, OP_SUB, T);
                break;
            default:
                ok = false;
                break;
        }
    }

    rh.status = ok ? 1U : 2U;
    out_hits[gid] = rh;
}

}  // namespace

struct GpuOracle::Impl {
    uint64_t* d_bloom = nullptr;
    size_t bloom_bytes = 0;
    uint64_t bloom_num_blocks = 0;

    uint64_t* d_ht_keys = nullptr;
    uint32_t* d_ht_meta = nullptr;

    uint64_t* d_d1_vals = nullptr;
    uint32_t* d_d1_recs = nullptr;
    uint64_t* d_d2_vals = nullptr;
    uint32_t* d_d2_recs = nullptr;
    uint64_t* d_div_d2_vals = nullptr;
    uint32_t* d_div_d2_meta = nullptr;
    uint64_t* d_d3_sample_vals = nullptr;

    uint32_t* d_counts = nullptr;  // [0]=d1, [1]=d2, [2]=d3_sample, [3]=div_d2
    RawHit* d_raw_hits = nullptr;
    uint32_t* d_bucket_counts = nullptr;
    uint32_t* d_best_costs = nullptr;
    ResolvedHit* d_resolved = nullptr;

    std::vector<ResolvedHit> h_resolved;
    std::vector<uint32_t> h_bucket_counts;
    std::vector<uint32_t> h_best_costs;
};

GpuOracle::GpuOracle(const OracleConfig& cfg) : cfg_(cfg) {
    int dev_count = 0;
    CUDA_CHECK(cudaGetDeviceCount(&dev_count));
    if (dev_count <= 0) throw std::runtime_error("No CUDA devices found");
    int dev = (cfg.gpu_id >= 0 && cfg.gpu_id < dev_count) ? cfg.gpu_id : 0;
    CUDA_CHECK(cudaSetDevice(dev));

    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    device_name_ = prop.name;

    size_t free_b = 0, total_b = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));

    int req_mb = std::max(64, cfg.bloom_mb);
    size_t safe_mb = (free_b > (512ULL << 20)) ? ((free_b - (512ULL << 20)) >> 20) : 64ULL;
    int mb = static_cast<int>(std::min<size_t>(static_cast<size_t>(req_mb), safe_mb));
    mb = std::max(64, (mb / 64) * 64);
    actual_bloom_mb_ = mb;

    impl_ = new Impl();
    impl_->bloom_bytes = static_cast<size_t>(mb) << 20;
    impl_->bloom_num_blocks = static_cast<uint64_t>(impl_->bloom_bytes) / 16ULL;

    CUDA_CHECK(cudaMalloc(&impl_->d_bloom, impl_->bloom_bytes));
    CUDA_CHECK(cudaMalloc(&impl_->d_ht_keys, static_cast<size_t>(kHtSize) * sizeof(uint64_t)));
    CUDA_CHECK(cudaMalloc(&impl_->d_ht_meta, static_cast<size_t>(kHtSize) * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&impl_->d_d1_vals, static_cast<size_t>(kMaxD1) * sizeof(uint64_t)));
    CUDA_CHECK(cudaMalloc(&impl_->d_d1_recs, static_cast<size_t>(kMaxD1) * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&impl_->d_d2_vals, static_cast<size_t>(kMaxD2Hard) * sizeof(uint64_t)));
    CUDA_CHECK(cudaMalloc(&impl_->d_d2_recs, static_cast<size_t>(kMaxD2Hard) * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&impl_->d_div_d2_vals, static_cast<size_t>(kMaxDivD2) * sizeof(uint64_t)));
    CUDA_CHECK(cudaMalloc(&impl_->d_div_d2_meta, static_cast<size_t>(kMaxDivD2) * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&impl_->d_d3_sample_vals, static_cast<size_t>(kMaxD3Sample) * sizeof(uint64_t)));
    CUDA_CHECK(cudaMalloc(&impl_->d_counts, 4 * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&impl_->d_raw_hits, static_cast<size_t>(kMaxTargets * kMaxHitsPerTarget) * sizeof(RawHit)));
    CUDA_CHECK(cudaMalloc(&impl_->d_bucket_counts, static_cast<size_t>(kMaxTargets * kNumCostBuckets) * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&impl_->d_best_costs, static_cast<size_t>(kMaxTargets) * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&impl_->d_resolved, static_cast<size_t>(kMaxTargets * kMaxHitsPerTarget) * sizeof(ResolvedHit)));

    impl_->h_resolved.resize(static_cast<size_t>(kMaxTargets * kMaxHitsPerTarget));
    impl_->h_bucket_counts.resize(static_cast<size_t>(kMaxTargets * kNumCostBuckets));
    impl_->h_best_costs.resize(static_cast<size_t>(kMaxTargets));
}

GpuOracle::~GpuOracle() {
    if (!impl_) return;
    cudaFree(impl_->d_bloom);
    cudaFree(impl_->d_ht_keys);
    cudaFree(impl_->d_ht_meta);
    cudaFree(impl_->d_d1_vals);
    cudaFree(impl_->d_d1_recs);
    cudaFree(impl_->d_d2_vals);
    cudaFree(impl_->d_d2_recs);
    cudaFree(impl_->d_div_d2_vals);
    cudaFree(impl_->d_div_d2_meta);
    cudaFree(impl_->d_d3_sample_vals);
    cudaFree(impl_->d_counts);
    cudaFree(impl_->d_raw_hits);
    cudaFree(impl_->d_bucket_counts);
    cudaFree(impl_->d_best_costs);
    cudaFree(impl_->d_resolved);
    delete impl_;
    impl_ = nullptr;
}

BankEvalOutput GpuOracle::evaluate_bank(
    const std::vector<uint64_t>& bank_vals,
    const std::vector<uint64_t>& targets,
    uint64_t value_limit) {
    using Clock = std::chrono::steady_clock;
    auto t0 = Clock::now();

    const int n_b = std::min(static_cast<int>(bank_vals.size()), kMaxBank);
    const int n_t = std::min(static_cast<int>(targets.size()), kMaxTargets);
    BankEvalOutput out;
    out.hits_by_target.resize(static_cast<size_t>(n_t));
    out.stats.n_b = static_cast<uint32_t>(n_b);
    if (n_b == 0 || n_t == 0) return out;

    FastDiv64 h_fdiv[kMaxBank]{};
    for (int i = 0; i < n_b; ++i) {
        h_fdiv[i] = make_fast_div64(bank_vals[static_cast<size_t>(i)], value_limit);
    }

    uint64_t h_div_lo[kMaxTargets]{};
    uint64_t h_div_hi[kMaxTargets]{};
    uint64_t band_lo = ~0ULL;
    uint64_t band_hi = 2ULL;
    uint64_t min_t = targets[0];

    for (int i = 0; i < n_t; ++i) {
        uint64_t T = targets[static_cast<size_t>(i)];
        if (T < min_t) min_t = T;
        uint64_t s = isqrt64(T);
        int tb = bit_width64(T);
        uint64_t lo = (tb <= 36) ? 2ULL : std::max<uint64_t>(2ULL, s >> (tb >= 54 ? 9 : 10));
        uint64_t hi = (s < (1ULL << 53)) ? (s << 9) : T;
        if (T > 1ULL && hi >= T) hi = T - 1ULL;
        if (hi < lo) hi = lo;
        h_div_lo[i] = lo;
        h_div_hi[i] = hi;
        if (lo < band_lo) band_lo = lo;
        if (hi > band_hi) band_hi = hi;
    }
    if (band_lo > band_hi) {
        band_lo = 2ULL;
        band_hi = value_limit;
    }
    uint64_t sample_lo = std::max<uint64_t>(1ULL, min_t / 8ULL);
    int enable_peel = cfg_.enable_bilin_peel ? 1 : 0;

    CUDA_CHECK(cudaMemcpyToSymbol(c_B, bank_vals.data(), static_cast<size_t>(n_b) * sizeof(uint64_t)));
    CUDA_CHECK(cudaMemcpyToSymbol(c_B_fdiv, h_fdiv, static_cast<size_t>(n_b) * sizeof(FastDiv64)));
    CUDA_CHECK(cudaMemcpyToSymbol(c_targets, targets.data(), static_cast<size_t>(n_t) * sizeof(uint64_t)));
    CUDA_CHECK(cudaMemcpyToSymbol(c_div_lo, h_div_lo, static_cast<size_t>(n_t) * sizeof(uint64_t)));
    CUDA_CHECK(cudaMemcpyToSymbol(c_div_hi, h_div_hi, static_cast<size_t>(n_t) * sizeof(uint64_t)));
    CUDA_CHECK(cudaMemcpyToSymbol(c_n_b, &n_b, sizeof(int)));
    CUDA_CHECK(cudaMemcpyToSymbol(c_n_t, &n_t, sizeof(int)));
    CUDA_CHECK(cudaMemcpyToSymbol(c_enable_bilin_peel, &enable_peel, sizeof(int)));
    CUDA_CHECK(cudaMemcpyToSymbol(c_limit, &value_limit, sizeof(uint64_t)));
    CUDA_CHECK(cudaMemcpyToSymbol(c_bloom_num_blocks, &impl_->bloom_num_blocks, sizeof(uint64_t)));
    CUDA_CHECK(cudaMemcpyToSymbol(c_sample_lo, &sample_lo, sizeof(uint64_t)));
    CUDA_CHECK(cudaMemcpyToSymbol(c_band_lo, &band_lo, sizeof(uint64_t)));
    CUDA_CHECK(cudaMemcpyToSymbol(c_band_hi, &band_hi, sizeof(uint64_t)));

    CUDA_CHECK(cudaMemset(impl_->d_bloom, 0, impl_->bloom_bytes));
    CUDA_CHECK(cudaMemset(impl_->d_ht_keys, 0, static_cast<size_t>(kHtSize) * sizeof(uint64_t)));
    CUDA_CHECK(cudaMemset(impl_->d_ht_meta, 0xFF, static_cast<size_t>(kHtSize) * sizeof(uint32_t)));
    CUDA_CHECK(cudaMemset(impl_->d_counts, 0, 4 * sizeof(uint32_t)));
    CUDA_CHECK(cudaMemset(impl_->d_bucket_counts, 0, static_cast<size_t>(n_t * kNumCostBuckets) * sizeof(uint32_t)));
    uint32_t init_best[kMaxTargets];
    for (int i = 0; i < n_t; ++i) init_best[i] = 12U;
    CUDA_CHECK(cudaMemcpy(impl_->d_best_costs, init_best, static_cast<size_t>(n_t) * sizeof(uint32_t),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaDeviceSynchronize());
    auto t1 = Clock::now();

    k_insert_b<<<1, 64>>>(impl_->d_ht_keys, impl_->d_ht_meta);
    {
        uint32_t total = static_cast<uint32_t>(n_b * n_b);
        uint32_t blocks = (total + 255U) / 256U;
        k_build_d1<<<blocks, 256>>>(impl_->d_ht_keys, impl_->d_ht_meta,
                                    impl_->d_d1_vals, impl_->d_d1_recs, &impl_->d_counts[0]);
    }
    uint32_t h_counts[4]{0, 0, 0, 0};
    CUDA_CHECK(cudaMemcpy(&h_counts[0], &impl_->d_counts[0], sizeof(uint32_t), cudaMemcpyDeviceToHost));
    uint32_t n_d1 = std::min(h_counts[0], static_cast<uint32_t>(kMaxD1));

    const uint32_t max_d2 = static_cast<uint32_t>(std::min(cfg_.max_d2, kMaxD2Hard));
    if (n_d1 > 0U) {
        uint32_t total = n_d1 * static_cast<uint32_t>(n_b);
        uint32_t blocks = (total + 255U) / 256U;
        k_build_d2<<<blocks, 256>>>(impl_->d_d1_vals, n_d1, max_d2,
                                    impl_->d_ht_keys, impl_->d_ht_meta,
                                    impl_->d_d2_vals, impl_->d_d2_recs, &impl_->d_counts[1],
                                    impl_->d_div_d2_vals, impl_->d_div_d2_meta, &impl_->d_counts[3]);
    }
    CUDA_CHECK(cudaMemcpy(h_counts, impl_->d_counts, 4 * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    uint32_t n_d2 = std::min(h_counts[1], max_d2);
    uint32_t n_div_d2 = std::min(h_counts[3], static_cast<uint32_t>(kMaxDivD2));

    // Watchdog-safe chunked launches so display-shared GPUs stay well under ~200ms per launch.
    constexpr uint64_t kBloomChunk = 4194304ULL;
    constexpr uint32_t kProbeChunk = 65536U;
    constexpr uint32_t kProbeHeavyChunk = 32768U;
    constexpr uint32_t kWideChunk = 16384U;
    constexpr uint32_t kResolveChunk = 4096U;

    if (n_d1 > 0U) {
        uint64_t total_pairs = (static_cast<uint64_t>(n_d1) * (static_cast<uint64_t>(n_d1) + 1ULL)) >> 1;
        uint32_t stride = cfg_.enable_p3c
            ? static_cast<uint32_t>(std::max<uint64_t>(1ULL, total_pairs / static_cast<uint64_t>(kMaxD3Sample)))
            : 0U;
        for (uint64_t off = 0ULL; off < total_pairs; off += kBloomChunk) {
            uint64_t len = std::min(kBloomChunk, total_pairs - off);
            uint32_t blocks = static_cast<uint32_t>((len + 255ULL) / 256ULL);
            k_bloom_d3_tree<<<blocks, 256>>>(impl_->d_d1_vals, n_d1, impl_->d_bloom,
                                             impl_->d_d3_sample_vals, &impl_->d_counts[2], stride,
                                             off, len);
            CUDA_CHECK(cudaDeviceSynchronize());
        }
    }
    if (n_d2 > 0U) {
        uint64_t total_pairs = static_cast<uint64_t>(n_d2) * static_cast<uint64_t>(n_b);
        for (uint64_t off = 0ULL; off < total_pairs; off += kBloomChunk) {
            uint64_t len = std::min(kBloomChunk, total_pairs - off);
            uint32_t blocks = static_cast<uint32_t>((len + 255ULL) / 256ULL);
            k_bloom_d3_chain<<<blocks, 256>>>(impl_->d_d2_vals, n_d2, impl_->d_bloom, off, len);
            CUDA_CHECK(cudaDeviceSynchronize());
        }
    }
    CUDA_CHECK(cudaMemcpy(&h_counts[2], &impl_->d_counts[2], sizeof(uint32_t), cudaMemcpyDeviceToHost));
    uint32_t n_d3_sample = std::min(h_counts[2], static_cast<uint32_t>(kMaxD3Sample));
    CUDA_CHECK(cudaDeviceSynchronize());
    auto t2 = Clock::now();

    // Stage 1: P0 + P1
    {
        uint32_t total = std::max<uint32_t>(static_cast<uint32_t>(n_t), static_cast<uint32_t>(n_b) + n_d1);
        uint32_t blocks = (total + 255U) / 256U;
        k_probe_p0<<<blocks, 256>>>(impl_->d_ht_keys, impl_->d_ht_meta, impl_->d_bloom,
                                    impl_->d_d1_vals, n_d1,
                                    impl_->d_raw_hits, impl_->d_bucket_counts, impl_->d_best_costs);
        CUDA_CHECK(cudaDeviceSynchronize());
    }
    if (n_d2 > 0U) {
        for (uint32_t off = 0U; off < n_d2; off += kProbeChunk) {
            uint32_t len = std::min(kProbeChunk, n_d2 - off);
            k_probe_p1<<<(len + 255U) / 256U, 256>>>(
                impl_->d_ht_keys, impl_->d_ht_meta, impl_->d_bloom,
                impl_->d_d2_vals, n_d2, off, len,
                impl_->d_raw_hits, impl_->d_bucket_counts, impl_->d_best_costs);
            CUDA_CHECK(cudaDeviceSynchronize());
        }
    }

    // Stage 2: Scale-Matched Bilinear Quotient-Residue Oracle
    //   2a. Massively parallel (b_idx, dk in [-12..+12], t) for x in B with D3xD4 B-peel!
    //   2b. Exhaustive x in D1 with exact+ceiling+B-peel
    //   2c. Scale-matched D2 in [c_div_lo[t], c_div_hi[t]]
    //   2d. Out-of-band D2 fallback sweep ONLY if targets still lack cheap hits (<=8)
    {
        uint32_t b_total = static_cast<uint32_t>(n_b) * 25U * static_cast<uint32_t>(n_t);
        for (uint32_t off = 0U; off < b_total; off += kProbeHeavyChunk) {
            uint32_t len = std::min(kProbeHeavyChunk, b_total - off);
            k_probe_bilinear_res_b<<<(len + 255U) / 256U, 256>>>(
                impl_->d_ht_keys, impl_->d_ht_meta, impl_->d_bloom, off, len,
                impl_->d_raw_hits, impl_->d_bucket_counts, impl_->d_best_costs);
            CUDA_CHECK(cudaDeviceSynchronize());
        }
    }
    if (n_d1 > 0U) {
        uint32_t d1_total = n_d1 * static_cast<uint32_t>(n_t);
        for (uint32_t off = 0U; off < d1_total; off += kProbeHeavyChunk) {
            uint32_t len = std::min(kProbeHeavyChunk, d1_total - off);
            k_probe_bilinear_res_bd1<<<(len + 255U) / 256U, 256>>>(
                impl_->d_ht_keys, impl_->d_ht_meta, impl_->d_bloom,
                impl_->d_d1_vals, n_d1, off, len,
                impl_->d_raw_hits, impl_->d_bucket_counts, impl_->d_best_costs);
            CUDA_CHECK(cudaDeviceSynchronize());
        }
    }
    if (n_div_d2 > 0U) {
        for (uint32_t off = 0U; off < n_div_d2; off += kProbeHeavyChunk) {
            uint32_t len = std::min(kProbeHeavyChunk, n_div_d2 - off);
            k_probe_bilinear_res_d2<<<(len + 255U) / 256U, 256>>>(
                impl_->d_ht_keys, impl_->d_ht_meta, impl_->d_bloom,
                impl_->d_div_d2_vals, impl_->d_div_d2_meta, n_div_d2, off, len,
                impl_->d_raw_hits, impl_->d_bucket_counts, impl_->d_best_costs);
            CUDA_CHECK(cudaDeviceSynchronize());
        }
    }
    if (n_d2 > 0U) {
        // Check if any target still needs out-of-band D2 sweep (best_cost >= 9 or < 4 hits at <= 8)!
        uint32_t h_best_mid[kMaxTargets];
        CUDA_CHECK(cudaMemcpy(h_best_mid, impl_->d_best_costs,
                              static_cast<size_t>(n_t) * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        bool need_wide_d2 = false;
        for (int i = 0; i < n_t; ++i) {
            if (h_best_mid[i] >= 9U) { need_wide_d2 = true; break; }
        }
        if (need_wide_d2) {
            for (uint32_t off = 0U; off < n_d2; off += kProbeChunk) {
                uint32_t len = std::min(kProbeChunk, n_d2 - off);
                k_probe_p2_d2_wide<<<(len + 255U) / 256U, 256>>>(
                    impl_->d_ht_keys, impl_->d_ht_meta, impl_->d_bloom,
                    impl_->d_d2_vals, n_d2, off, len,
                    impl_->d_raw_hits, impl_->d_bucket_counts, impl_->d_best_costs);
                CUDA_CHECK(cudaDeviceSynchronize());
            }
        }
    }

    // Stage 3: Wide-shift B/D1 bilinear + P3a/P3b/P3c (preserves <=55b strength)
    {
        uint32_t b_wide_total = static_cast<uint32_t>(n_b) * 769U;
        for (uint32_t off = 0U; off < b_wide_total; off += kWideChunk) {
            uint32_t len = std::min(kWideChunk, b_wide_total - off);
            k_probe_p2_b_wide<<<(len + 255U) / 256U, 256>>>(
                impl_->d_ht_keys, impl_->d_ht_meta, impl_->d_bloom, off, len,
                impl_->d_raw_hits, impl_->d_bucket_counts, impl_->d_best_costs);
            CUDA_CHECK(cudaDeviceSynchronize());
        }
    }
    if (n_d1 > 0U) {
        uint32_t d1_wide_total = n_d1 * 8U;
        for (uint32_t off = 0U; off < d1_wide_total; off += kWideChunk) {
            uint32_t len = std::min(kWideChunk, d1_wide_total - off);
            k_probe_p2_d1_wide<<<(len + 255U) / 256U, 256>>>(
                impl_->d_ht_keys, impl_->d_ht_meta, impl_->d_bloom,
                impl_->d_d1_vals, n_d1, off, len,
                impl_->d_raw_hits, impl_->d_bucket_counts, impl_->d_best_costs);
            CUDA_CHECK(cudaDeviceSynchronize());
        }
    }
    {
        // Only run P3a/b/c if any target is <= 52 bits OR still has best_cost >= 10!
        uint32_t h_best_p3[kMaxTargets];
        CUDA_CHECK(cudaMemcpy(h_best_p3, impl_->d_best_costs,
                              static_cast<size_t>(n_t) * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        bool run_p3 = false;
        for (int i = 0; i < n_t; ++i) {
            if (targets[static_cast<size_t>(i)] < (1ULL << 53) || h_best_p3[i] >= 10U) {
                run_p3 = true;
                break;
            }
        }
        uint32_t total = static_cast<uint32_t>(n_b) + n_d1 + n_d2;
        if (run_p3 && cfg_.enable_p3a) {
            for (uint32_t off = 0U; off < total; off += kProbeHeavyChunk) {
                uint32_t len = std::min(kProbeHeavyChunk, total - off);
                k_probe_p3a<<<(len + 255U) / 256U, 256>>>(
                    impl_->d_ht_keys, impl_->d_ht_meta, impl_->d_bloom,
                    impl_->d_d1_vals, n_d1, impl_->d_d2_vals, n_d2, off, len,
                    impl_->d_raw_hits, impl_->d_bucket_counts, impl_->d_best_costs);
                CUDA_CHECK(cudaDeviceSynchronize());
            }
        }
        if (run_p3 && cfg_.enable_p3b) {
            for (uint32_t off = 0U; off < total; off += kProbeHeavyChunk) {
                uint32_t len = std::min(kProbeHeavyChunk, total - off);
                k_probe_p3b<<<(len + 255U) / 256U, 256>>>(
                    impl_->d_ht_keys, impl_->d_ht_meta, impl_->d_bloom,
                    impl_->d_d1_vals, n_d1, impl_->d_d2_vals, n_d2, off, len,
                    impl_->d_raw_hits, impl_->d_bucket_counts, impl_->d_best_costs);
                CUDA_CHECK(cudaDeviceSynchronize());
            }
        }
    }
    if (cfg_.enable_p3c && n_d3_sample > 0U && min_t < (1ULL << 53)) {
        for (uint32_t off = 0U; off < n_d3_sample; off += kProbeHeavyChunk) {
            uint32_t len = std::min(kProbeHeavyChunk, n_d3_sample - off);
            k_probe_p3c<<<(len + 255U) / 256U, 256>>>(
                impl_->d_ht_keys, impl_->d_ht_meta, impl_->d_bloom,
                impl_->d_d3_sample_vals, n_d3_sample, off, len,
                impl_->d_raw_hits, impl_->d_bucket_counts, impl_->d_best_costs);
            CUDA_CHECK(cudaDeviceSynchronize());
        }
    }
    auto t3 = Clock::now();

    // Stage 4: Exact GPU D3 witness resolution (chunked)
    {
        uint32_t total_slots = static_cast<uint32_t>(n_t * kMaxHitsPerTarget);
        for (uint32_t off = 0U; off < total_slots; off += kResolveChunk) {
            uint32_t len = std::min(kResolveChunk, total_slots - off);
            k_resolve_hits<<<len, 256>>>(
                impl_->d_raw_hits, impl_->d_bucket_counts, impl_->d_best_costs,
                impl_->d_ht_keys, impl_->d_ht_meta,
                impl_->d_d1_vals, impl_->d_d1_recs, n_d1,
                impl_->d_d2_vals, impl_->d_d2_recs,
                off, len, impl_->d_resolved);
            CUDA_CHECK(cudaDeviceSynchronize());
        }
    }
    CUDA_CHECK(cudaMemcpy(impl_->h_bucket_counts.data(), impl_->d_bucket_counts,
                          static_cast<size_t>(n_t * kNumCostBuckets) * sizeof(uint32_t),
                          cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(impl_->h_best_costs.data(), impl_->d_best_costs,
                          static_cast<size_t>(n_t) * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(impl_->h_resolved.data(), impl_->d_resolved,
                          static_cast<size_t>(n_t * kMaxHitsPerTarget) * sizeof(ResolvedHit),
                          cudaMemcpyDeviceToHost));

    out.d1_vals.resize(n_d1);
    out.d1_recs.resize(n_d1);
    if (n_d1 > 0U) {
        CUDA_CHECK(cudaMemcpy(out.d1_vals.data(), impl_->d_d1_vals,
                              static_cast<size_t>(n_d1) * sizeof(uint64_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(out.d1_recs.data(), impl_->d_d1_recs,
                              static_cast<size_t>(n_d1) * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    }
    auto t4 = Clock::now();

    uint32_t raw_tot = 0, val_tot = 0, bilin_tot = 0, fp_tot = 0;
    for (int t = 0; t < n_t; ++t) {
        auto& dst = out.hits_by_target[static_cast<size_t>(t)];
        uint32_t bc = impl_->h_best_costs[static_cast<size_t>(t)];
        for (int bkt = 0; bkt < kNumCostBuckets; ++bkt) {
            if (static_cast<uint32_t>(bkt) > bc + 1U) continue;
            uint32_t cnt = std::min(
                impl_->h_bucket_counts[static_cast<size_t>(t * kNumCostBuckets + bkt)],
                static_cast<uint32_t>(kSlotsPerBucket));
            raw_tot += cnt;
            for (uint32_t k = 0; k < cnt; ++k) {
                const ResolvedHit& rh = impl_->h_resolved[static_cast<size_t>(
                    t * kMaxHitsPerTarget + bkt * kSlotsPerBucket + k)];
                if (rh.status == 1U) {
                    dst.push_back(rh);
                    ++val_tot;
                    if (rh.probe_src == SRC_BILIN_RES) ++bilin_tot;
                } else if (rh.status == 2U) {
                    ++fp_tot;
                }
            }
        }
    }

    auto ms = [](Clock::time_point a, Clock::time_point b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
    };
    out.stats.n_d1 = n_d1;
    out.stats.n_d2 = n_d2;
    out.stats.n_div_d2 = n_div_d2;
    out.stats.n_d3_sample = n_d3_sample;
    out.stats.raw_hits_total = raw_tot;
    out.stats.valid_hits_total = val_tot;
    out.stats.bilin_res_hits = bilin_tot;
    out.stats.fp_rejected = fp_tot;
    out.stats.ms_clear = ms(t0, t1);
    out.stats.ms_build = ms(t1, t2);
    out.stats.ms_probe = ms(t2, t3);
    out.stats.ms_resolve = ms(t3, t4);
    out.stats.ms_total = ms(t0, t4);

    return out;
}

}  // namespace gpu_synth_v2
