#include "rolling_oracle.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>

namespace rolling_synth_v4 {

namespace {

inline constexpr uint32_t kHtBits = 21U;
inline constexpr uint32_t kHtSize = 1U << kHtBits;  // 2,097,152 slots (24 MiB)
inline constexpr uint32_t kHtMask = kHtSize - 1U;
inline constexpr uint32_t kMetaNone = 0xFFFFFFFFU;

struct RawHit {
    uint64_t val_q;
    uint64_t val_m;
    uint64_t val_r;
    uint64_t u_rec;  // Exact packed D3 recipe for HIT_Q_OP_U_D3REC / HIT_U_OP_Q_D3REC / HIT_D4_OP_D3 / HIT_D3_OP_D4
    uint8_t kind;
    uint8_t op;
    uint8_t total_cost;
    uint8_t probe_src;
    uint32_t m_meta;
    uint32_t r_meta;
    uint32_t q_meta;
    uint32_t extra;  // s_idx in c_P for P-peels, or (p_idx | (op_d4<<6) | (swap_d4<<8)) for D4 hits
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

__constant__ uint64_t c_P[kMaxPool];
__constant__ FastDiv64 c_P_fdiv[kMaxPool];
__constant__ uint64_t c_queries[kMaxQueries];
__constant__ uint8_t c_q_base_cost[kMaxQueries];
__constant__ uint64_t c_div_lo[kMaxQueries];
__constant__ uint64_t c_div_hi[kMaxQueries];
__constant__ int c_n_p;
__constant__ int c_n_q;
__constant__ int c_n_small_p;
__constant__ int c_small_p_idx[kMaxPool];
__constant__ int c_enable_p5_peel;
__constant__ uint64_t c_limit;
__constant__ uint64_t c_bloom_num_blocks;
__constant__ uint64_t c_band_lo;
__constant__ uint64_t c_band_hi;
__constant__ uint64_t c_d3_buf_hi_lo;
__constant__ uint64_t c_d3_buf_mid_lo;

// Active compacted query table for fast v4 Streaming D3 & D4 probes
__constant__ int c_n_act_q;
__constant__ int c_act_q_idx[kMaxActiveStreamQ];
__constant__ uint64_t c_act_T[kMaxActiveStreamQ];
__constant__ uint64_t c_act_sqrt_lo[kMaxActiveStreamQ];
__constant__ uint64_t c_act_sqrt_hi[kMaxActiveStreamQ];
__constant__ uint64_t c_act_min_T;
__constant__ uint64_t c_act_min_sqrt_lo;
__constant__ uint64_t c_act_max_sqrt_hi;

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

__device__ inline uint32_t meta_depth(uint32_t m) { return m >> 24; }
__device__ inline uint32_t meta_index(uint32_t m) { return m & 0x00FFFFFFU; }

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
    uint32_t* global_best_exact,
    int q,
    const RawHit& h) {
    const uint32_t cur_best = best_costs[q];
    const uint32_t slack = (cur_best >= 7U) ? 2U : 1U;
    if (static_cast<uint32_t>(h.total_cost) > cur_best + slack) return;
    // Tighten best_costs ONLY on 100%-exact HT hits (zero Bloom FP pruning risk).
    const bool is_exact = (h.q_meta != kMetaNone) &&
                          (h.kind == HIT_DIRECT || h.kind >= HIT_Q_OP_U_D3REC || h.r_meta != kMetaNone);
    if (is_exact) {
        if (static_cast<uint32_t>(h.total_cost) < cur_best) {
            atomicMin(&best_costs[q], static_cast<uint32_t>(h.total_cost));
        }
        const uint32_t eff = static_cast<uint32_t>(h.total_cost) +
                             static_cast<uint32_t>(c_q_base_cost[q]);
        if (eff < *global_best_exact) {
            atomicMin(global_best_exact, eff);
        }
    }
    const int bkt = cost_to_bucket(h.total_cost);
    const int bkt_id = q * kNumCostBuckets + bkt;
    if (bucket_counts[bkt_id] >= static_cast<uint32_t>(kSlotsPerBucket)) return;
    const uint32_t idx = atomicAdd(&bucket_counts[bkt_id], 1U);
    if (idx < static_cast<uint32_t>(kSlotsPerBucket)) {
        raw_hits[q * kMaxHitsPerQuery + bkt * kSlotsPerBucket + idx] = h;
    }
}

// Exact 64-bit packed D3 parent recipe:
//   bit 0:      is_tree (1 = D1[idx_a] op D1[idx_b], 0 = D2[idx_a] op P[idx_b])
//   bits 1..2:  op (OP_ADD/SUB/MUL/DIV)
//   bit 3:      swap (0 => lhs=A, rhs=B; 1 => lhs=B, rhs=A)
//   bits 4..24: idx_a (21 bits, up to 2M)
//   bits 25..45: idx_b (21 bits, up to 2M)
__device__ inline uint64_t pack_d3_rec(
    uint32_t is_tree,
    uint8_t op,
    uint32_t swap,
    uint32_t idx_a,
    uint32_t idx_b) {
    return (static_cast<uint64_t>(is_tree) & 1ULL) |
           ((static_cast<uint64_t>(op) & 3ULL) << 1) |
           ((static_cast<uint64_t>(swap) & 1ULL) << 3) |
           ((static_cast<uint64_t>(idx_a) & 0x1FFFFFULL) << 4) |
           ((static_cast<uint64_t>(idx_b) & 0x1FFFFFULL) << 25);
}

__device__ inline void maybe_buffer_d3(
    uint64_t val,
    uint64_t rec,
    uint64_t* d3_buf_vals,
    uint64_t* d3_buf_recs,
    uint32_t* d3_buf_count,
    uint32_t quota_cap,
    bool mid_eligible) {
    if (val < c_d3_buf_mid_lo || val > c_limit) return;
    if (*d3_buf_count >= quota_cap) return;
    if (val >= c_d3_buf_hi_lo || mid_eligible) {
        uint32_t sidx = atomicAdd(d3_buf_count, 1U);
        if (sidx < quota_cap) {
            d3_buf_vals[sidx] = val;
            d3_buf_recs[sidx] = rec;
        }
    }
}

// ----------------------------------------------------------------------------
// Build Kernels: P -> D1 -> D2 (+ band_d2) -> D3_Bloom + 4M High-Scale D3 Buffer
// ----------------------------------------------------------------------------

__global__ void k_insert_p(uint64_t* ht_keys, uint32_t* ht_meta) {
    int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= c_n_p) return;
    uint64_t v = c_P[i];
    if (v == 0ULL || v > c_limit) return;
    uint32_t slot = 0;
    if (ht_insert_key(ht_keys, v, slot)) {
        ht_meta[slot] = static_cast<uint32_t>(i);  // depth 0
    }
}

__device__ inline uint32_t pack_d1_rec(uint8_t op, uint32_t pa, uint32_t pb) {
    return (static_cast<uint32_t>(op) & 3U) | ((pa & 63U) << 2) | ((pb & 63U) << 8);
}

// p_idx == 63 denotes self-operation (d1 + d1 or d1 * d1)
__device__ inline uint32_t pack_d2_rec(uint8_t op, uint32_t swap, uint32_t p_idx, uint32_t d1_idx) {
    return (static_cast<uint32_t>(op) & 3U) |
           ((swap & 1U) << 2) |
           ((p_idx & 63U) << 3) |
           ((d1_idx & 0x7FFFFFU) << 9);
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
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t total = static_cast<uint32_t>(c_n_p * c_n_p);
    if (tid >= total) return;
    const uint32_t i = tid / static_cast<uint32_t>(c_n_p);
    const uint32_t j = tid % static_cast<uint32_t>(c_n_p);
    if (i > j) return;

    const uint64_t a = c_P[i];
    const uint64_t b = c_P[j];
    const uint64_t L = c_limit;
    uint64_t out = 0;

    if (add_le_limit(a, b, L, out)) {
        try_add_d1(ht_keys, ht_meta, d1_vals, d1_recs, d1_count, out, pack_d1_rec(OP_ADD, i, j));
    }
    if (a > b) {
        try_add_d1(ht_keys, ht_meta, d1_vals, d1_recs, d1_count, a - b, pack_d1_rec(OP_SUB, i, j));
    } else if (b > a) {
        try_add_d1(ht_keys, ht_meta, d1_vals, d1_recs, d1_count, b - a, pack_d1_rec(OP_SUB, j, i));
    }
    if (mul_le_limit(a, b, L, out)) {
        try_add_d1(ht_keys, ht_meta, d1_vals, d1_recs, d1_count, out, pack_d1_rec(OP_MUL, i, j));
    }
    if (i == j) {
        try_add_d1(ht_keys, ht_meta, d1_vals, d1_recs, d1_count, 1ULL, pack_d1_rec(OP_DIV, i, i));
    } else {
        if (a >= b && c_P_fdiv[j].try_div(a, out)) {
            try_add_d1(ht_keys, ht_meta, d1_vals, d1_recs, d1_count, out, pack_d1_rec(OP_DIV, i, j));
        }
        if (b >= a && c_P_fdiv[i].try_div(b, out)) {
            try_add_d1(ht_keys, ht_meta, d1_vals, d1_recs, d1_count, out, pack_d1_rec(OP_DIV, j, i));
        }
    }
}

__device__ inline void try_add_d2(
    uint64_t* ht_keys,
    uint32_t* ht_meta,
    uint64_t* d2_vals,
    uint32_t* d2_recs,
    uint32_t* d2_count,
    uint32_t max_d2,
    uint64_t* band_d2_vals,
    uint32_t* band_d2_meta,
    uint32_t* band_d2_count,
    uint64_t val,
    uint32_t rec) {
    if (val == 0ULL || val > c_limit) return;
    if (*d2_count >= max_d2) return;
    uint32_t slot = 0;
    if (ht_insert_key(ht_keys, val, slot)) {
        uint32_t idx = atomicAdd(d2_count, 1U);
        if (idx < max_d2) {
            const uint32_t meta = (2U << 24) | idx;
            d2_vals[idx] = val;
            d2_recs[idx] = rec;
            ht_meta[slot] = meta;
            if (val >= c_band_lo && val <= c_band_hi && val >= 2ULL) {
                uint32_t bidx = atomicAdd(band_d2_count, 1U);
                if (bidx < static_cast<uint32_t>(kMaxBandD2)) {
                    band_d2_vals[bidx] = val;
                    band_d2_meta[bidx] = meta;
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
    uint64_t* band_d2_vals,
    uint32_t* band_d2_meta,
    uint32_t* band_d2_count) {
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t total = n_d1 * static_cast<uint32_t>(c_n_p);
    if (tid >= total) return;
    if (*d2_count >= max_d2) return;

    const uint32_t d1_idx = tid / static_cast<uint32_t>(c_n_p);
    const uint32_t p_idx = tid % static_cast<uint32_t>(c_n_p);
    const uint64_t a = d1_vals[d1_idx];
    const uint64_t b = c_P[p_idx];
    const uint64_t L = c_limit;
    uint64_t out = 0;

    if (add_le_limit(a, b, L, out)) {
        try_add_d2(ht_keys, ht_meta, d2_vals, d2_recs, d2_count, max_d2,
                   band_d2_vals, band_d2_meta, band_d2_count,
                   out, pack_d2_rec(OP_ADD, 0U, p_idx, d1_idx));
    }
    if (a > b) {
        try_add_d2(ht_keys, ht_meta, d2_vals, d2_recs, d2_count, max_d2,
                   band_d2_vals, band_d2_meta, band_d2_count,
                   a - b, pack_d2_rec(OP_SUB, 0U, p_idx, d1_idx));
    } else if (b > a) {
        try_add_d2(ht_keys, ht_meta, d2_vals, d2_recs, d2_count, max_d2,
                   band_d2_vals, band_d2_meta, band_d2_count,
                   b - a, pack_d2_rec(OP_SUB, 1U, p_idx, d1_idx));
    }
    if (a <= c_P_fdiv[p_idx].mul_lim) {
        out = a * b;
        if (out >= 1ULL && out <= L) {
            try_add_d2(ht_keys, ht_meta, d2_vals, d2_recs, d2_count, max_d2,
                       band_d2_vals, band_d2_meta, band_d2_count,
                       out, pack_d2_rec(OP_MUL, 0U, p_idx, d1_idx));
        }
    }
    if (a >= b && c_P_fdiv[p_idx].try_div(a, out)) {
        try_add_d2(ht_keys, ht_meta, d2_vals, d2_recs, d2_count, max_d2,
                   band_d2_vals, band_d2_meta, band_d2_count,
                   out, pack_d2_rec(OP_DIV, 0U, p_idx, d1_idx));
    }
    if (b >= a && (b % a) == 0ULL) {
        out = b / a;
        if (out >= 1ULL && out <= L) {
            try_add_d2(ht_keys, ht_meta, d2_vals, d2_recs, d2_count, max_d2,
                       band_d2_vals, band_d2_meta, band_d2_count,
                       out, pack_d2_rec(OP_DIV, 1U, p_idx, d1_idx));
        }
    }
    if (p_idx == 0U) {
        if (add_le_limit(a, a, L, out)) {
            try_add_d2(ht_keys, ht_meta, d2_vals, d2_recs, d2_count, max_d2,
                       band_d2_vals, band_d2_meta, band_d2_count,
                       out, pack_d2_rec(OP_ADD, 0U, 63U, d1_idx));
        }
        if (mul_le_limit(a, a, L, out)) {
            try_add_d2(ht_keys, ht_meta, d2_vals, d2_recs, d2_count, max_d2,
                       band_d2_vals, band_d2_meta, band_d2_count,
                       out, pack_d2_rec(OP_MUL, 0U, 63U, d1_idx));
        }
    }
}

__global__ void k_bloom_d3_tree(
    const uint64_t* __restrict__ d1_vals,
    uint32_t n_d1,
    uint64_t* bloom,
    uint64_t* d3_buf_vals,
    uint64_t* d3_buf_recs,
    uint32_t* d3_buf_count,
    uint32_t quota_cap,
    uint32_t mid_stride,
    uint64_t pair_offset,
    uint64_t chunk_len) {
    const uint64_t local = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (local >= chunk_len) return;
    const uint64_t p = pair_offset + local;

    uint64_t j = static_cast<uint64_t>((sqrt(8.0 * static_cast<double>(p) + 1.0) - 1.0) * 0.5);
    while (((j + 1ULL) * (j + 2ULL) >> 1) <= p) ++j;
    while ((j * (j + 1ULL) >> 1) > p) --j;
    const uint64_t i = p - ((j * (j + 1ULL)) >> 1);
    if (j >= n_d1) return;

    const uint32_t ui = static_cast<uint32_t>(i);
    const uint32_t uj = static_cast<uint32_t>(j);
    const uint64_t a = d1_vals[ui];
    const uint64_t b = d1_vals[uj];
    const uint64_t L = c_limit;
    const bool mid_ok = (mid_stride <= 1U) || ((p % static_cast<uint64_t>(mid_stride)) == 0ULL);
    uint64_t out = 0;

    if (add_le_limit(a, b, L, out)) {
        bloom_insert(bloom, out);
        maybe_buffer_d3(out, pack_d3_rec(1U, OP_ADD, 0U, ui, uj),
                        d3_buf_vals, d3_buf_recs, d3_buf_count, quota_cap, mid_ok);
    }
    if (a > b) {
        bloom_insert(bloom, a - b);
        maybe_buffer_d3(a - b, pack_d3_rec(1U, OP_SUB, 0U, ui, uj),
                        d3_buf_vals, d3_buf_recs, d3_buf_count, quota_cap, mid_ok);
    } else if (b > a) {
        bloom_insert(bloom, b - a);
        maybe_buffer_d3(b - a, pack_d3_rec(1U, OP_SUB, 1U, ui, uj),
                        d3_buf_vals, d3_buf_recs, d3_buf_count, quota_cap, mid_ok);
    }
    if (mul_le_limit(a, b, L, out)) {
        bloom_insert(bloom, out);
        maybe_buffer_d3(out, pack_d3_rec(1U, OP_MUL, 0U, ui, uj),
                        d3_buf_vals, d3_buf_recs, d3_buf_count, quota_cap, mid_ok);
    }
    if (ui != uj) {
        if (a >= (b << 1) && (((a & 1ULL) == 0ULL) || ((b & 1ULL) != 0ULL)) && (a % b) == 0ULL) {
            out = a / b;
            bloom_insert(bloom, out);
            maybe_buffer_d3(out, pack_d3_rec(1U, OP_DIV, 0U, ui, uj),
                            d3_buf_vals, d3_buf_recs, d3_buf_count, quota_cap, mid_ok);
        } else if (b >= (a << 1) && (((b & 1ULL) == 0ULL) || ((a & 1ULL) != 0ULL)) && (b % a) == 0ULL) {
            out = b / a;
            bloom_insert(bloom, out);
            maybe_buffer_d3(out, pack_d3_rec(1U, OP_DIV, 1U, ui, uj),
                            d3_buf_vals, d3_buf_recs, d3_buf_count, quota_cap, mid_ok);
        }
    }
}

__global__ void k_bloom_d3_chain(
    const uint64_t* __restrict__ d2_vals,
    uint32_t n_d2,
    uint64_t* bloom,
    uint64_t* d3_buf_vals,
    uint64_t* d3_buf_recs,
    uint32_t* d3_buf_count,
    uint32_t quota_cap,
    uint32_t mid_stride,
    uint64_t pair_offset,
    uint64_t chunk_len) {
    const uint64_t local = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (local >= chunk_len) return;
    const uint64_t idx = pair_offset + local;
    const uint32_t d2_idx = static_cast<uint32_t>(idx / static_cast<uint64_t>(c_n_p));
    const uint32_t p_idx = static_cast<uint32_t>(idx % static_cast<uint64_t>(c_n_p));
    if (d2_idx >= n_d2) return;

    const uint64_t a = d2_vals[d2_idx];
    const uint64_t b = c_P[p_idx];
    const uint64_t L = c_limit;
    const bool mid_ok = (mid_stride <= 1U) || ((idx % static_cast<uint64_t>(mid_stride)) == 0ULL);
    uint64_t out = 0;

    if (add_le_limit(a, b, L, out)) {
        bloom_insert(bloom, out);
        maybe_buffer_d3(out, pack_d3_rec(0U, OP_ADD, 0U, d2_idx, p_idx),
                        d3_buf_vals, d3_buf_recs, d3_buf_count, quota_cap, mid_ok);
    }
    if (a > b) {
        bloom_insert(bloom, a - b);
        maybe_buffer_d3(a - b, pack_d3_rec(0U, OP_SUB, 0U, d2_idx, p_idx),
                        d3_buf_vals, d3_buf_recs, d3_buf_count, quota_cap, mid_ok);
    } else if (b > a) {
        bloom_insert(bloom, b - a);
        maybe_buffer_d3(b - a, pack_d3_rec(0U, OP_SUB, 1U, d2_idx, p_idx),
                        d3_buf_vals, d3_buf_recs, d3_buf_count, quota_cap, mid_ok);
    }
    if (a <= c_P_fdiv[p_idx].mul_lim) {
        out = a * b;
        if (out >= 1ULL && out <= L) {
            bloom_insert(bloom, out);
            maybe_buffer_d3(out, pack_d3_rec(0U, OP_MUL, 0U, d2_idx, p_idx),
                            d3_buf_vals, d3_buf_recs, d3_buf_count, quota_cap, mid_ok);
        }
    }
    if (a >= b && c_P_fdiv[p_idx].try_div(a, out)) {
        bloom_insert(bloom, out);
        maybe_buffer_d3(out, pack_d3_rec(0U, OP_DIV, 0U, d2_idx, p_idx),
                        d3_buf_vals, d3_buf_recs, d3_buf_count, quota_cap, mid_ok);
    }
    if (b >= (a << 1) && (((b & 1ULL) == 0ULL) || ((a & 1ULL) != 0ULL)) && (b % a) == 0ULL) {
        out = b / a;
        bloom_insert(bloom, out);
        maybe_buffer_d3(out, pack_d3_rec(0U, OP_DIV, 1U, d2_idx, p_idx),
                        d3_buf_vals, d3_buf_recs, d3_buf_count, quota_cap, mid_ok);
    }
}

// ----------------------------------------------------------------------------
// Probe Kernels: P0..P5 + v4 Hyper-MITM Streaming D3 (7-op) & Streaming D4 (8-op)
// ----------------------------------------------------------------------------

// P0/P1/P2/P3 direct query lookup (0..3 ops)
__global__ void k_probe_direct(
    const uint64_t* __restrict__ ht_keys,
    const uint32_t* __restrict__ ht_meta,
    const uint64_t* __restrict__ bloom,
    RawHit* raw_hits,
    uint32_t* bucket_counts,
    uint32_t* best_costs,
    uint32_t* global_best_exact) {
    int q = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (q >= c_n_q) return;
    uint64_t T = c_queries[q];
    uint32_t qm = kMetaNone;
    uint8_t qc = 0;
    if (query_any_depth(ht_keys, ht_meta, bloom, T, qm, qc)) {
        RawHit h{};
        h.val_q = T;
        h.kind = HIT_DIRECT;
        h.total_cost = qc;
        h.probe_src = (qc == 0U) ? SRC_P0 : ((qc == 1U) ? SRC_P1 : ((qc == 2U) ? SRC_P2 : SRC_P3));
        h.m_meta = kMetaNone;
        h.r_meta = kMetaNone;
        h.q_meta = qm;
        record_hit(raw_hits, bucket_counts, best_costs, global_best_exact, q, h);
    }
}

// P4a+P4b: Direct T = w op u / u op w for u in P U D1, w in P U D1 U D2 U D3 (2..5 ops)
__global__ void k_probe_p4_pd1(
    const uint64_t* __restrict__ ht_keys,
    const uint32_t* __restrict__ ht_meta,
    const uint64_t* __restrict__ bloom,
    const uint64_t* __restrict__ d1_vals,
    uint32_t n_d1,
    RawHit* raw_hits,
    uint32_t* bucket_counts,
    uint32_t* best_costs,
    uint32_t* global_best_exact) {
    const uint32_t n_u = static_cast<uint32_t>(c_n_p) + n_d1;
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t total = n_u * static_cast<uint32_t>(c_n_q);
    if (tid >= total) return;

    const int q = static_cast<int>(tid % static_cast<uint32_t>(c_n_q));
    const uint32_t uid = tid / static_cast<uint32_t>(c_n_q);
    const uint64_t T = c_queries[q];
    const uint64_t L = c_limit;

    uint64_t u = 0;
    uint32_t u_meta = kMetaNone;
    uint8_t u_cost = 0;
    if (uid < static_cast<uint32_t>(c_n_p)) {
        u = c_P[uid];
        u_meta = uid;
        u_cost = 0U;
    } else {
        uint32_t di = uid - static_cast<uint32_t>(c_n_p);
        u = d1_vals[di];
        u_meta = (1U << 24) | di;
        u_cost = 1U;
    }

    if (static_cast<uint32_t>(u_cost + 1U) > best_costs[q] + 1U) return;

    auto try_w = [&](uint64_t w, uint8_t op, uint8_t kind) {
        if (w == 0ULL || w > L) return;
        uint32_t wm = kMetaNone;
        uint8_t wc = 0;
        if (query_any_depth(ht_keys, ht_meta, bloom, w, wm, wc)) {
            uint8_t tc = static_cast<uint8_t>(wc + u_cost + 1U);
            if (static_cast<uint32_t>(tc) <= best_costs[q] + 1U) {
                RawHit h{};
                h.val_q = w; h.val_r = u;
                h.kind = kind; h.op = op;
                h.total_cost = tc; h.probe_src = SRC_P4_DIRECT;
                h.m_meta = kMetaNone; h.r_meta = u_meta; h.q_meta = wm;
                record_hit(raw_hits, bucket_counts, best_costs, global_best_exact, q, h);
            }
        }
    };

    uint64_t tmp = 0;
    if (T > u) try_w(T - u, OP_ADD, HIT_Q_OP_U);
    if (add_le_limit(T, u, L, tmp)) try_w(tmp, OP_SUB, HIT_Q_OP_U);
    if (u > T) try_w(u - T, OP_SUB, HIT_U_OP_Q);
    if (uid < static_cast<uint32_t>(c_n_p)) {
        if (c_P_fdiv[uid].try_div(T, tmp)) try_w(tmp, OP_MUL, HIT_Q_OP_U);
        if (T <= c_P_fdiv[uid].mul_lim && T * u <= L) try_w(T * u, OP_DIV, HIT_Q_OP_U);
    } else {
        if (T >= u && (T % u) == 0ULL) try_w(T / u, OP_MUL, HIT_Q_OP_U);
        if (mul_le_limit(T, u, L, tmp)) try_w(tmp, OP_DIV, HIT_Q_OP_U);
    }
    if (u >= T && (u % T) == 0ULL) try_w(u / T, OP_DIV, HIT_U_OP_Q);
}

// P3a + P3b on r in P U D1
__global__ void k_probe_p3ab_pd1(
    const uint64_t* __restrict__ ht_keys,
    const uint32_t* __restrict__ ht_meta,
    const uint64_t* __restrict__ bloom,
    const uint64_t* __restrict__ d1_vals,
    uint32_t n_d1,
    RawHit* raw_hits,
    uint32_t* bucket_counts,
    uint32_t* best_costs,
    uint32_t* global_best_exact) {
    const uint32_t n_r = static_cast<uint32_t>(c_n_p) + n_d1;
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t total = n_r * static_cast<uint32_t>(c_n_q);
    if (tid >= total) return;

    const int q = static_cast<int>(tid % static_cast<uint32_t>(c_n_q));
    const uint32_t rid = tid / static_cast<uint32_t>(c_n_q);
    const uint32_t qbest = best_costs[q];
    if (qbest <= 3U) return;

    const uint64_t T = c_queries[q];
    const uint64_t L = c_limit;
    uint64_t r = 0;
    uint32_t r_meta = kMetaNone;
    uint8_t r_cost = 0;
    if (rid < static_cast<uint32_t>(c_n_p)) {
        r = c_P[rid];
        r_meta = rid;
        r_cost = 0U;
    } else {
        uint32_t di = rid - static_cast<uint32_t>(c_n_p);
        r = d1_vals[di];
        r_meta = (1U << 24) | di;
        r_cost = 1U;
    }

    for (int mi = 0; mi < c_n_p; ++mi) {
        const uint64_t m = c_P[mi];
        if (m <= 1ULL) continue;
        uint64_t qv = 0, tmp = 0;
        uint32_t qm = kMetaNone;
        uint8_t qc = 0;

        if (T > r && c_P_fdiv[mi].try_div(T - r, qv) && qv >= 1ULL) {
            if (query_any_depth(ht_keys, ht_meta, bloom, qv, qm, qc)) {
                uint8_t tc = static_cast<uint8_t>(qc + r_cost + 2U);
                if (static_cast<uint32_t>(tc) <= best_costs[q] + 1U) {
                    RawHit h{};
                    h.val_q = qv; h.val_m = m; h.val_r = r;
                    h.kind = HIT_MQ_PLUS_R; h.total_cost = tc;
                    h.probe_src = SRC_P5_BILIN_P;
                    h.m_meta = static_cast<uint32_t>(mi); h.q_meta = qm; h.r_meta = r_meta;
                    record_hit(raw_hits, bucket_counts, best_costs, global_best_exact, q, h);
                }
            }
        }
        if (add_le_limit(T, r, L, tmp) && c_P_fdiv[mi].try_div(tmp, qv) && qv >= 1ULL) {
            if (query_any_depth(ht_keys, ht_meta, bloom, qv, qm, qc)) {
                uint8_t tc = static_cast<uint8_t>(qc + r_cost + 2U);
                if (static_cast<uint32_t>(tc) <= best_costs[q] + 1U) {
                    RawHit h{};
                    h.val_q = qv; h.val_m = m; h.val_r = r;
                    h.kind = HIT_MQ_MINUS_R; h.total_cost = tc;
                    h.probe_src = SRC_P5_BILIN_P;
                    h.m_meta = static_cast<uint32_t>(mi); h.q_meta = qm; h.r_meta = r_meta;
                    record_hit(raw_hits, bucket_counts, best_costs, global_best_exact, q, h);
                }
            }
        }
        if (T <= c_P_fdiv[mi].mul_lim) {
            const uint64_t mt = T * m;
            if (mt > r && query_any_depth(ht_keys, ht_meta, bloom, mt - r, qm, qc)) {
                uint8_t tc = static_cast<uint8_t>(qc + r_cost + 2U);
                if (static_cast<uint32_t>(tc) <= best_costs[q] + 1U) {
                    RawHit h{};
                    h.val_q = mt - r; h.val_m = m; h.val_r = r;
                    h.kind = HIT_Q_PLUS_R_DIV_M; h.total_cost = tc;
                    h.probe_src = SRC_P5_BILIN_P;
                    h.m_meta = static_cast<uint32_t>(mi); h.q_meta = qm; h.r_meta = r_meta;
                    record_hit(raw_hits, bucket_counts, best_costs, global_best_exact, q, h);
                }
            }
            if (add_le_limit(mt, r, L, tmp) && query_any_depth(ht_keys, ht_meta, bloom, tmp, qm, qc)) {
                uint8_t tc = static_cast<uint8_t>(qc + r_cost + 2U);
                if (static_cast<uint32_t>(tc) <= best_costs[q] + 1U) {
                    RawHit h{};
                    h.val_q = tmp; h.val_m = m; h.val_r = r;
                    h.kind = HIT_Q_MINUS_R_DIV_M; h.total_cost = tc;
                    h.probe_src = SRC_P5_BILIN_P;
                    h.m_meta = static_cast<uint32_t>(mi); h.q_meta = qm; h.r_meta = r_meta;
                    record_hit(raw_hits, bucket_counts, best_costs, global_best_exact, q, h);
                }
            }
        }
    }
}

// P4c + P3a_d2: Direct T = d2 op d2/d3 (5..6 ops) and P3a_d2 (6..7 ops)
__global__ void k_probe_p4_and_p3a_d2(
    const uint64_t* __restrict__ ht_keys,
    const uint32_t* __restrict__ ht_meta,
    const uint64_t* __restrict__ bloom,
    const uint64_t* __restrict__ d2_vals,
    uint32_t d2_offset,
    uint32_t chunk_len,
    uint32_t allow_bloom,
    RawHit* raw_hits,
    uint32_t* bucket_counts,
    uint32_t* best_costs,
    uint32_t* global_best_exact) {
    const uint32_t local = blockIdx.x * blockDim.x + threadIdx.x;
    if (local >= chunk_len) return;
    const uint32_t d2_idx = d2_offset + local;
    const uint64_t u = d2_vals[d2_idx];
    const uint32_t u_meta = (2U << 24) | d2_idx;
    const uint64_t L = c_limit;
    const uint32_t gbest = *global_best_exact;

    for (int q = 0; q < c_n_q; ++q) {
        const uint32_t qbest = best_costs[q];
        const uint32_t qbase = static_cast<uint32_t>(c_q_base_cost[q]);
        if (qbest <= 4U) continue;
        if (5U + qbase > gbest + 1U) continue;

        const uint64_t T = c_queries[q];
        const bool use_bloom = (allow_bloom != 0U) && (qbest >= 5U) && (6U + qbase <= gbest + 1U) &&
                               (T <= (1ULL << 48) || u >= (T >> 10));

        auto try_w = [&](uint64_t w, uint8_t op, uint8_t kind) {
            if (w == 0ULL || w > L) return;
            uint32_t wm = ht_lookup(ht_keys, ht_meta, w);
            uint8_t wc = 0;
            if (wm != kMetaNone) {
                wc = static_cast<uint8_t>(meta_depth(wm));
            } else if (use_bloom && bloom_query(bloom, w)) {
                wc = 3U;
            } else {
                return;
            }
            uint8_t tc = static_cast<uint8_t>(wc + 3U);
            if (static_cast<uint32_t>(tc) <= best_costs[q] + 1U) {
                RawHit h{};
                h.val_q = w; h.val_r = u;
                h.kind = kind; h.op = op;
                h.total_cost = tc; h.probe_src = SRC_P4_DIRECT;
                h.m_meta = kMetaNone; h.r_meta = u_meta; h.q_meta = wm;
                record_hit(raw_hits, bucket_counts, best_costs, global_best_exact, q, h);
            }
        };

        uint64_t tmp = 0;
        if (T > u) try_w(T - u, OP_ADD, HIT_Q_OP_U);
        if (add_le_limit(T, u, L, tmp)) try_w(tmp, OP_SUB, HIT_Q_OP_U);
        if (u > T) try_w(u - T, OP_SUB, HIT_U_OP_Q);
        if (T >= u && (T % u) == 0ULL) try_w(T / u, OP_MUL, HIT_Q_OP_U);
        if (mul_le_limit(T, u, L, tmp)) try_w(tmp, OP_DIV, HIT_Q_OP_U);

        if (qbest >= 6U && 6U + qbase <= gbest + 1U && c_n_small_p > 0 &&
            (T <= (1ULL << 48) || u >= (T >> 16))) {
            for (int si = 0; si < c_n_small_p; ++si) {
                const int mi = c_small_p_idx[si];
                const uint64_t m = c_P[mi];
                uint64_t qv = 0;
                uint32_t qm = kMetaNone;
                uint8_t qc = 0;
                if (T > u && c_P_fdiv[mi].try_div(T - u, qv) && qv >= 1ULL) {
                    if (query_any_depth(ht_keys, ht_meta, bloom, qv, qm, qc)) {
                        uint8_t tc = static_cast<uint8_t>(qc + 4U);
                        if (static_cast<uint32_t>(tc) <= best_costs[q] + 1U) {
                            RawHit h{};
                            h.val_q = qv; h.val_m = m; h.val_r = u;
                            h.kind = HIT_MQ_PLUS_R; h.total_cost = tc;
                            h.probe_src = SRC_P5_BILIN_P;
                            h.m_meta = static_cast<uint32_t>(mi); h.q_meta = qm; h.r_meta = u_meta;
                            record_hit(raw_hits, bucket_counts, best_costs, global_best_exact, q, h);
                        }
                    }
                }
                if (add_le_limit(T, u, L, tmp) && c_P_fdiv[mi].try_div(tmp, qv) && qv >= 1ULL) {
                    if (query_any_depth(ht_keys, ht_meta, bloom, qv, qm, qc)) {
                        uint8_t tc = static_cast<uint8_t>(qc + 4U);
                        if (static_cast<uint32_t>(tc) <= best_costs[q] + 1U) {
                            RawHit h{};
                            h.val_q = qv; h.val_m = m; h.val_r = u;
                            h.kind = HIT_MQ_MINUS_R; h.total_cost = tc;
                            h.probe_src = SRC_P5_BILIN_P;
                            h.m_meta = static_cast<uint32_t>(mi); h.q_meta = qm; h.r_meta = u_meta;
                            record_hit(raw_hits, bucket_counts, best_costs, global_best_exact, q, h);
                        }
                    }
                }
            }
        }
    }
}

// Helper: try 1-step P-peel on residue rv
__device__ inline void try_p_peel_r(
    const uint64_t* __restrict__ ht_keys,
    const uint32_t* __restrict__ ht_meta,
    const uint64_t* __restrict__ bloom,
    int q,
    uint64_t x,
    uint32_t x_meta,
    uint8_t x_cost,
    uint64_t qv,
    uint32_t qm,
    uint8_t qc,
    uint64_t rv,
    bool is_plus,
    uint8_t probe_src,
    RawHit* raw_hits,
    uint32_t* bucket_counts,
    uint32_t* best_costs,
    uint32_t* global_best_exact) {
    const uint64_t L = c_limit;
    if (static_cast<uint32_t>(x_cost + qc + 3U) > best_costs[q] + 1U) return;

    for (int si = 0; si < c_n_p; ++si) {
        const uint64_t S = c_P[si];
        if (S <= 1ULL) continue;
        uint64_t r2 = 0;

        if (c_P_fdiv[si].try_div(rv, r2) && r2 >= 1ULL) {
            uint32_t rm = kMetaNone;
            uint8_t rc = 0;
            if (query_any_depth(ht_keys, ht_meta, bloom, r2, rm, rc)) {
                uint8_t tc = static_cast<uint8_t>(x_cost + qc + rc + 3U);
                if (static_cast<uint32_t>(tc) <= best_costs[q] + 1U) {
                    RawHit h{};
                    h.val_q = qv; h.val_m = x; h.val_r = r2;
                    h.kind = is_plus ? HIT_MQ_PLUS_SR : HIT_MQ_MINUS_SR;
                    h.total_cost = tc; h.probe_src = probe_src;
                    h.m_meta = x_meta; h.q_meta = qm; h.r_meta = rm;
                    h.extra = static_cast<uint32_t>(si);
                    record_hit(raw_hits, bucket_counts, best_costs, global_best_exact, q, h);
                }
            }
        }
        if (rv > S) {
            r2 = rv - S;
            uint32_t rm = kMetaNone;
            uint8_t rc = 0;
            if (query_any_depth(ht_keys, ht_meta, bloom, r2, rm, rc)) {
                uint8_t tc = static_cast<uint8_t>(x_cost + qc + rc + 3U);
                if (static_cast<uint32_t>(tc) <= best_costs[q] + 1U) {
                    RawHit h{};
                    h.val_q = qv; h.val_m = x; h.val_r = r2;
                    h.kind = is_plus ? HIT_MQ_PLUS_R_PLUS_S : HIT_MQ_MINUS_R_PLUS_S;
                    h.total_cost = tc; h.probe_src = probe_src;
                    h.m_meta = x_meta; h.q_meta = qm; h.r_meta = rm;
                    h.extra = static_cast<uint32_t>(si);
                    record_hit(raw_hits, bucket_counts, best_costs, global_best_exact, q, h);
                }
            }
        }
        if (add_le_limit(rv, S, L, r2)) {
            uint32_t rm = kMetaNone;
            uint8_t rc = 0;
            if (query_any_depth(ht_keys, ht_meta, bloom, r2, rm, rc)) {
                uint8_t tc = static_cast<uint8_t>(x_cost + qc + rc + 3U);
                if (static_cast<uint32_t>(tc) <= best_costs[q] + 1U) {
                    RawHit h{};
                    h.val_q = qv; h.val_m = x; h.val_r = r2;
                    h.kind = is_plus ? HIT_MQ_PLUS_R_MINUS_S : HIT_MQ_MINUS_R_MINUS_S;
                    h.total_cost = tc; h.probe_src = probe_src;
                    h.m_meta = x_meta; h.q_meta = qm; h.r_meta = rm;
                    h.extra = static_cast<uint32_t>(si);
                    record_hit(raw_hits, bucket_counts, best_costs, global_best_exact, q, h);
                }
            }
        }
    }
}

// Helper: try 1-step P-peel on quotient qv
__device__ inline void try_p_peel_q(
    const uint64_t* __restrict__ ht_keys,
    const uint32_t* __restrict__ ht_meta,
    const uint64_t* __restrict__ bloom,
    int q,
    uint64_t x,
    uint32_t x_meta,
    uint8_t x_cost,
    uint64_t qv,
    uint64_t rv,
    uint32_t rm,
    uint8_t rc,
    bool is_plus,
    uint8_t probe_src,
    RawHit* raw_hits,
    uint32_t* bucket_counts,
    uint32_t* best_costs,
    uint32_t* global_best_exact) {
    const uint64_t L = c_limit;
    if (static_cast<uint32_t>(x_cost + rc + 3U) > best_costs[q] + 1U) return;

    for (int si = 0; si < c_n_p; ++si) {
        const uint64_t S = c_P[si];
        if (S <= 1ULL) continue;
        uint64_t q2 = 0;

        if (c_P_fdiv[si].try_div(qv, q2) && q2 >= 1ULL) {
            uint32_t qm = kMetaNone;
            uint8_t qc = 0;
            if (query_any_depth(ht_keys, ht_meta, bloom, q2, qm, qc)) {
                uint8_t tc = static_cast<uint8_t>(x_cost + qc + rc + 3U);
                if (static_cast<uint32_t>(tc) <= best_costs[q] + 1U) {
                    RawHit h{};
                    h.val_q = q2; h.val_m = x; h.val_r = rv;
                    h.kind = is_plus ? HIT_M_SQ_PLUS_R : HIT_M_SQ_MINUS_R;
                    h.total_cost = tc; h.probe_src = probe_src;
                    h.m_meta = x_meta; h.q_meta = qm; h.r_meta = rm;
                    h.extra = static_cast<uint32_t>(si);
                    record_hit(raw_hits, bucket_counts, best_costs, global_best_exact, q, h);
                }
            }
        }
        if (qv > S) {
            q2 = qv - S;
            uint32_t qm = kMetaNone;
            uint8_t qc = 0;
            if (query_any_depth(ht_keys, ht_meta, bloom, q2, qm, qc)) {
                uint8_t tc = static_cast<uint8_t>(x_cost + qc + rc + 3U);
                if (static_cast<uint32_t>(tc) <= best_costs[q] + 1U) {
                    RawHit h{};
                    h.val_q = q2; h.val_m = x; h.val_r = rv;
                    h.kind = is_plus ? HIT_M_QPS_PLUS_R : HIT_M_QPS_MINUS_R;
                    h.total_cost = tc; h.probe_src = probe_src;
                    h.m_meta = x_meta; h.q_meta = qm; h.r_meta = rm;
                    h.extra = static_cast<uint32_t>(si);
                    record_hit(raw_hits, bucket_counts, best_costs, global_best_exact, q, h);
                }
            }
        }
        if (add_le_limit(qv, S, L, q2)) {
            uint32_t qm = kMetaNone;
            uint8_t qc = 0;
            if (query_any_depth(ht_keys, ht_meta, bloom, q2, qm, qc)) {
                uint8_t tc = static_cast<uint8_t>(x_cost + qc + rc + 3U);
                if (static_cast<uint32_t>(tc) <= best_costs[q] + 1U) {
                    RawHit h{};
                    h.val_q = q2; h.val_m = x; h.val_r = rv;
                    h.kind = is_plus ? HIT_M_QMS_PLUS_R : HIT_M_QMS_MINUS_R;
                    h.total_cost = tc; h.probe_src = probe_src;
                    h.m_meta = x_meta; h.q_meta = qm; h.r_meta = rm;
                    h.extra = static_cast<uint32_t>(si);
                    record_hit(raw_hits, bucket_counts, best_costs, global_best_exact, q, h);
                }
            }
        }
    }
}

// P5a Wide: Bilinear Quotient-Residue T = q*x +/- r for x in P, dk in [-256..+256]
__global__ void k_probe_p5_p_wide(
    const uint64_t* __restrict__ ht_keys,
    const uint32_t* __restrict__ ht_meta,
    const uint64_t* __restrict__ bloom,
    uint32_t p_offset,
    uint32_t p_chunk,
    RawHit* raw_hits,
    uint32_t* bucket_counts,
    uint32_t* best_costs,
    uint32_t* global_best_exact) {
    constexpr int kHalfShift = 256;
    constexpr int kNumShifts = 2 * kHalfShift + 1;  // 513
    const uint32_t local = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t total = p_chunk * static_cast<uint32_t>(kNumShifts * c_n_q);
    if (local >= total) return;

    const int q = static_cast<int>(local % static_cast<uint32_t>(c_n_q));
    const uint32_t rem = local / static_cast<uint32_t>(c_n_q);
    const int dk = static_cast<int>(rem % static_cast<uint32_t>(kNumShifts)) - kHalfShift;
    const uint32_t p_idx = p_offset + (rem / static_cast<uint32_t>(kNumShifts));

    const uint64_t x = c_P[p_idx];
    if (x <= 1ULL) return;
    const uint64_t T = c_queries[q];
    const uint64_t L = c_limit;
    if (best_costs[q] <= 2U) return;

    const uint64_t q0 = T / x;
    if (dk < 0 && q0 <= static_cast<uint64_t>(-dk)) return;
    const uint64_t qv = (dk >= 0) ? (q0 + static_cast<uint64_t>(dk))
                                  : (q0 - static_cast<uint64_t>(-dk));
    uint64_t prod = 0;
    if (qv == 0ULL || !mul_le_limit(qv, x, L, prod)) return;

    if (prod == T) {
        uint32_t qm = kMetaNone;
        uint8_t qc = 0;
        if (query_any_depth(ht_keys, ht_meta, bloom, qv, qm, qc)) {
            uint8_t tc = static_cast<uint8_t>(qc + 1U);
            if (static_cast<uint32_t>(tc) <= best_costs[q] + 1U) {
                RawHit h{};
                h.val_q = qv; h.val_r = x;
                h.kind = HIT_Q_OP_U; h.op = OP_MUL;
                h.total_cost = tc; h.probe_src = SRC_P5_BILIN_P;
                h.m_meta = kMetaNone; h.r_meta = p_idx; h.q_meta = qm;
                record_hit(raw_hits, bucket_counts, best_costs, global_best_exact, q, h);
            }
        }
        return;
    }

    const bool is_plus = (T > prod);
    const uint64_t rv = is_plus ? (T - prod) : (prod - T);

    uint32_t qm = kMetaNone, rm = kMetaNone;
    uint8_t qc = 0, rc = 0;
    const bool q_hit = query_any_depth(ht_keys, ht_meta, bloom, qv, qm, qc);
    if (!q_hit && (dk < -3 || dk > 3)) return;
    const bool r_hit = query_any_depth(ht_keys, ht_meta, bloom, rv, rm, rc);

    if (q_hit && r_hit) {
        uint8_t tc = static_cast<uint8_t>(qc + rc + 2U);
        if (static_cast<uint32_t>(tc) <= best_costs[q] + 1U) {
            RawHit h{};
            h.val_q = qv; h.val_m = x; h.val_r = rv;
            h.kind = is_plus ? HIT_MQ_PLUS_R : HIT_MQ_MINUS_R;
            h.total_cost = tc; h.probe_src = SRC_P5_BILIN_P;
            h.m_meta = p_idx; h.q_meta = qm; h.r_meta = rm;
            record_hit(raw_hits, bucket_counts, best_costs, global_best_exact, q, h);
        }
    } else if (c_enable_p5_peel != 0 && dk >= -3 && dk <= 3) {
        if (q_hit && qm != kMetaNone) {
            try_p_peel_r(ht_keys, ht_meta, bloom, q, x, p_idx, 0U, qv, qm, qc, rv, is_plus,
                         SRC_P5_BILIN_P, raw_hits, bucket_counts, best_costs, global_best_exact);
        } else if (r_hit && rm != kMetaNone) {
            try_p_peel_q(ht_keys, ht_meta, bloom, q, x, p_idx, 0U, qv, rv, rm, rc, is_plus,
                         SRC_P5_BILIN_P, raw_hits, bucket_counts, best_costs, global_best_exact);
        }
    }
}

// P5b: Scale-Matched Bilinear Quotient-Residue T = q*x +/- r for x in D1 (dk in [-6..+6])
__global__ void k_probe_p5_d1(
    const uint64_t* __restrict__ ht_keys,
    const uint32_t* __restrict__ ht_meta,
    const uint64_t* __restrict__ bloom,
    const uint64_t* __restrict__ d1_vals,
    uint32_t d1_offset,
    uint32_t chunk_len,
    RawHit* raw_hits,
    uint32_t* bucket_counts,
    uint32_t* best_costs,
    uint32_t* global_best_exact) {
    const uint32_t local = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t total = chunk_len * static_cast<uint32_t>(c_n_q);
    if (local >= total) return;

    const int q = static_cast<int>(local % static_cast<uint32_t>(c_n_q));
    const uint32_t d1_idx = d1_offset + (local / static_cast<uint32_t>(c_n_q));

    const uint64_t x = d1_vals[d1_idx];
    if (x <= 1ULL) return;
    const uint64_t T = c_queries[q];
    if (x >= T) return;
    const uint64_t L = c_limit;
    if (best_costs[q] <= 3U) return;

    const uint32_t x_meta = (1U << 24) | d1_idx;
    const uint64_t q0 = T / x;

    for (int dk = -6; dk <= 6; ++dk) {
        if (dk < 0 && q0 <= static_cast<uint64_t>(-dk)) continue;
        const uint64_t qv = (dk >= 0) ? (q0 + static_cast<uint64_t>(dk))
                                      : (q0 - static_cast<uint64_t>(-dk));
        uint64_t prod = 0;
        if (qv == 0ULL || !mul_le_limit(qv, x, L, prod)) continue;

        if (prod == T) {
            uint32_t qm = kMetaNone;
            uint8_t qc = 0;
            if (query_any_depth(ht_keys, ht_meta, bloom, qv, qm, qc)) {
                uint8_t tc = static_cast<uint8_t>(1U + qc + 1U);
                if (static_cast<uint32_t>(tc) <= best_costs[q] + 1U) {
                    RawHit h{};
                    h.val_q = qv; h.val_r = x;
                    h.kind = HIT_Q_OP_U; h.op = OP_MUL;
                    h.total_cost = tc; h.probe_src = SRC_P5_BILIN_D1;
                    h.m_meta = kMetaNone; h.r_meta = x_meta; h.q_meta = qm;
                    record_hit(raw_hits, bucket_counts, best_costs, global_best_exact, q, h);
                }
            }
            continue;
        }

        const bool is_plus = (T > prod);
        const uint64_t rv = is_plus ? (T - prod) : (prod - T);

        uint32_t qm = kMetaNone, rm = kMetaNone;
        uint8_t qc = 0, rc = 0;
        const bool q_hit = query_any_depth(ht_keys, ht_meta, bloom, qv, qm, qc);
        if (!q_hit && (dk != 0 && dk != 1)) continue;
        const bool r_hit = query_any_depth(ht_keys, ht_meta, bloom, rv, rm, rc);

        if (q_hit && r_hit) {
            uint8_t tc = static_cast<uint8_t>(1U + qc + rc + 2U);
            if (static_cast<uint32_t>(tc) <= best_costs[q] + 1U) {
                RawHit h{};
                h.val_q = qv; h.val_m = x; h.val_r = rv;
                h.kind = is_plus ? HIT_MQ_PLUS_R : HIT_MQ_MINUS_R;
                h.total_cost = tc; h.probe_src = SRC_P5_BILIN_D1;
                h.m_meta = x_meta; h.q_meta = qm; h.r_meta = rm;
                record_hit(raw_hits, bucket_counts, best_costs, global_best_exact, q, h);
            }
        } else if (c_enable_p5_peel != 0 && best_costs[q] >= 7U && (dk == 0 || dk == 1)) {
            if (q_hit && qm != kMetaNone) {
                try_p_peel_r(ht_keys, ht_meta, bloom, q, x, x_meta, 1U, qv, qm, qc, rv, is_plus,
                             SRC_P5_BILIN_D1, raw_hits, bucket_counts, best_costs, global_best_exact);
            } else if (r_hit && rm != kMetaNone) {
                try_p_peel_q(ht_keys, ht_meta, bloom, q, x, x_meta, 1U, qv, rv, rm, rc, is_plus,
                             SRC_P5_BILIN_D1, raw_hits, bucket_counts, best_costs, global_best_exact);
            }
        }
    }
}

// ----------------------------------------------------------------------------
// v4 Upgrade 2: Full Streaming 7-op D3 +/- D3 & Exact D3 * D3 (ALL Bit Bands!)
// ----------------------------------------------------------------------------

__device__ inline void probe_stream_d3_val(
    uint64_t u,
    uint64_t u_rec,
    const uint64_t* __restrict__ bloom,
    RawHit* raw_hits,
    uint32_t* bucket_counts,
    uint32_t* best_costs,
    uint32_t* global_best_exact,
    unsigned long long* stream_hit_mask) {
    const bool in_add_sub = (u >= (c_act_min_T >> 1));
    const bool in_mul = (u >= c_act_min_sqrt_lo && u <= c_act_max_sqrt_hi);
    if (!in_add_sub && !in_mul) return;

    const uint64_t L = c_limit;
    const int n_act = c_n_act_q;

    for (int a = 0; a < n_act; ++a) {
        const int q = c_act_q_idx[a];
        if (best_costs[q] <= 6U) continue;
        if (bucket_counts[q * kNumCostBuckets + 7] >= static_cast<uint32_t>(kSlotsPerBucket)) continue;

        const uint64_t T = c_act_T[a];

        if (in_add_sub) {
            if (u < T && u >= (T >> 1)) {
                const uint64_t w = T - u;
                if (bloom_query(bloom, w)) {
                    RawHit h{};
                    h.val_q = w; h.val_r = u; h.u_rec = u_rec;
                    h.kind = HIT_Q_OP_U_D3REC; h.op = OP_ADD;
                    h.total_cost = 7U; h.probe_src = SRC_P4_STREAM_D3;
                    h.m_meta = kMetaNone; h.r_meta = kMetaNone; h.q_meta = kMetaNone;
                    record_hit(raw_hits, bucket_counts, best_costs, global_best_exact, q, h);
                    atomicOr(stream_hit_mask, 1ULL << a);
                }
            } else if (u > T) {
                const uint64_t w = u - T;
                if (bloom_query(bloom, w)) {
                    RawHit h{};
                    h.val_q = w; h.val_r = u; h.u_rec = u_rec;
                    h.kind = HIT_U_OP_Q_D3REC; h.op = OP_SUB;
                    h.total_cost = 7U; h.probe_src = SRC_P4_STREAM_D3;
                    h.m_meta = kMetaNone; h.r_meta = kMetaNone; h.q_meta = kMetaNone;
                    record_hit(raw_hits, bucket_counts, best_costs, global_best_exact, q, h);
                    atomicOr(stream_hit_mask, 1ULL << a);
                }
            }
            if (u <= L - T && u >= (T >> 1)) {
                const uint64_t w = T + u;
                if (bloom_query(bloom, w)) {
                    RawHit h{};
                    h.val_q = w; h.val_r = u; h.u_rec = u_rec;
                    h.kind = HIT_Q_OP_U_D3REC; h.op = OP_SUB;
                    h.total_cost = 7U; h.probe_src = SRC_P4_STREAM_D3;
                    h.m_meta = kMetaNone; h.r_meta = kMetaNone; h.q_meta = kMetaNone;
                    record_hit(raw_hits, bucket_counts, best_costs, global_best_exact, q, h);
                    atomicOr(stream_hit_mask, 1ULL << a);
                }
            }
        }

        if (in_mul && u >= c_act_sqrt_lo[a] && u <= c_act_sqrt_hi[a] && (T % u) == 0ULL) {
            const uint64_t w = T / u;
            if (w >= 1ULL && w <= L && bloom_query(bloom, w)) {
                RawHit h{};
                h.val_q = w; h.val_r = u; h.u_rec = u_rec;
                h.kind = HIT_Q_OP_U_D3REC; h.op = OP_MUL;
                h.total_cost = 7U; h.probe_src = SRC_P4_STREAM_D3;
                h.m_meta = kMetaNone; h.r_meta = kMetaNone; h.q_meta = kMetaNone;
                record_hit(raw_hits, bucket_counts, best_costs, global_best_exact, q, h);
                atomicOr(stream_hit_mask, 1ULL << a);
            }
        }
    }
}

__global__ void k_stream_d3_tree_probe(
    const uint64_t* __restrict__ d1_vals,
    uint32_t n_d1,
    const uint64_t* __restrict__ bloom,
    uint64_t pair_offset,
    uint64_t chunk_len,
    RawHit* raw_hits,
    uint32_t* bucket_counts,
    uint32_t* best_costs,
    uint32_t* global_best_exact,
    unsigned long long* stream_hit_mask) {
    const uint64_t local = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (local >= chunk_len) return;
    const uint64_t p = pair_offset + local;

    uint64_t j = static_cast<uint64_t>((sqrt(8.0 * static_cast<double>(p) + 1.0) - 1.0) * 0.5);
    while (((j + 1ULL) * (j + 2ULL) >> 1) <= p) ++j;
    while ((j * (j + 1ULL) >> 1) > p) --j;
    const uint64_t i = p - ((j * (j + 1ULL)) >> 1);
    if (j >= n_d1) return;

    const uint32_t ui = static_cast<uint32_t>(i);
    const uint32_t uj = static_cast<uint32_t>(j);
    const uint64_t a = d1_vals[ui];
    const uint64_t b = d1_vals[uj];
    const uint64_t L = c_limit;
    uint64_t out = 0;

    if (add_le_limit(a, b, L, out)) {
        probe_stream_d3_val(out, pack_d3_rec(1U, OP_ADD, 0U, ui, uj),
                            bloom, raw_hits, bucket_counts, best_costs, global_best_exact, stream_hit_mask);
    }
    if (a > b) {
        probe_stream_d3_val(a - b, pack_d3_rec(1U, OP_SUB, 0U, ui, uj),
                            bloom, raw_hits, bucket_counts, best_costs, global_best_exact, stream_hit_mask);
    } else if (b > a) {
        probe_stream_d3_val(b - a, pack_d3_rec(1U, OP_SUB, 1U, ui, uj),
                            bloom, raw_hits, bucket_counts, best_costs, global_best_exact, stream_hit_mask);
    }
    if (mul_le_limit(a, b, L, out)) {
        probe_stream_d3_val(out, pack_d3_rec(1U, OP_MUL, 0U, ui, uj),
                            bloom, raw_hits, bucket_counts, best_costs, global_best_exact, stream_hit_mask);
    }
}

__global__ void k_stream_d3_chain_probe(
    const uint64_t* __restrict__ d2_vals,
    uint32_t n_d2,
    const uint64_t* __restrict__ bloom,
    uint64_t pair_offset,
    uint64_t chunk_len,
    RawHit* raw_hits,
    uint32_t* bucket_counts,
    uint32_t* best_costs,
    uint32_t* global_best_exact,
    unsigned long long* stream_hit_mask) {
    const uint64_t local = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (local >= chunk_len) return;
    const uint64_t idx = pair_offset + local;
    const uint32_t d2_idx = static_cast<uint32_t>(idx / static_cast<uint64_t>(c_n_p));
    const uint32_t p_idx = static_cast<uint32_t>(idx % static_cast<uint64_t>(c_n_p));
    if (d2_idx >= n_d2) return;

    const uint64_t a = d2_vals[d2_idx];
    const uint64_t b = c_P[p_idx];
    const uint64_t L = c_limit;
    uint64_t out = 0;

    if (add_le_limit(a, b, L, out)) {
        probe_stream_d3_val(out, pack_d3_rec(0U, OP_ADD, 0U, d2_idx, p_idx),
                            bloom, raw_hits, bucket_counts, best_costs, global_best_exact, stream_hit_mask);
    }
    if (a > b) {
        probe_stream_d3_val(a - b, pack_d3_rec(0U, OP_SUB, 0U, d2_idx, p_idx),
                            bloom, raw_hits, bucket_counts, best_costs, global_best_exact, stream_hit_mask);
    } else if (b > a) {
        probe_stream_d3_val(b - a, pack_d3_rec(0U, OP_SUB, 1U, d2_idx, p_idx),
                            bloom, raw_hits, bucket_counts, best_costs, global_best_exact, stream_hit_mask);
    }
    if (a <= c_P_fdiv[p_idx].mul_lim) {
        out = a * b;
        if (out >= 1ULL && out <= L) {
            probe_stream_d3_val(out, pack_d3_rec(0U, OP_MUL, 0U, d2_idx, p_idx),
                                bloom, raw_hits, bucket_counts, best_costs, global_best_exact, stream_hit_mask);
        }
    }
    if (a >= b && c_P_fdiv[p_idx].try_div(a, out)) {
        probe_stream_d3_val(out, pack_d3_rec(0U, OP_DIV, 0U, d2_idx, p_idx),
                            bloom, raw_hits, bucket_counts, best_costs, global_best_exact, stream_hit_mask);
    }
}

// ----------------------------------------------------------------------------
// v4 Upgrade 3: Streaming 8-op D4 +/- D3 (4M D3_buf op P vs 6 GiB D3_bloom!)
// ----------------------------------------------------------------------------

__global__ void k_stream_d4_probe(
    const uint64_t* __restrict__ d3_buf_vals,
    const uint64_t* __restrict__ d3_buf_recs,
    const uint64_t* __restrict__ bloom,
    uint32_t buf_offset,
    uint32_t chunk_len,
    RawHit* raw_hits,
    uint32_t* bucket_counts,
    uint32_t* best_costs,
    uint32_t* global_best_exact,
    unsigned long long* stream_hit_mask) {
    const uint32_t local = blockIdx.x * blockDim.x + threadIdx.x;
    if (local >= chunk_len) return;
    const uint32_t idx = buf_offset + local;
    const uint64_t u = d3_buf_vals[idx];
    const uint64_t u_rec = d3_buf_recs[idx];
    const uint64_t L = c_limit;
    const uint64_t min_x_global = (c_act_min_T >> 2);
    const int n_act = c_n_act_q;

    auto probe_x = [&](uint64_t X, uint32_t p_idx, uint8_t op_d4, uint32_t swap_d4) {
        if (X < min_x_global || X > L) return;
        const uint32_t extra = (p_idx & 63U) |
                               ((static_cast<uint32_t>(op_d4) & 3U) << 6) |
                               ((swap_d4 & 1U) << 8);
        for (int a = 0; a < n_act; ++a) {
            const int q = c_act_q_idx[a];
            if (best_costs[q] <= 7U) continue;
            if (bucket_counts[q * kNumCostBuckets + 8] >= static_cast<uint32_t>(kSlotsPerBucket)) continue;
            const uint64_t T = c_act_T[a];
            if (X < (T >> 2)) continue;

            if (T > X) {
                const uint64_t Y = T - X;
                if (bloom_query(bloom, Y)) {
                    RawHit h{};
                    h.val_q = Y; h.val_m = u; h.val_r = X; h.u_rec = u_rec;
                    h.kind = HIT_D4_OP_D3; h.op = OP_ADD;
                    h.total_cost = 8U; h.probe_src = SRC_P4_STREAM_D4;
                    h.m_meta = kMetaNone; h.r_meta = kMetaNone; h.q_meta = kMetaNone;
                    h.extra = extra;
                    record_hit(raw_hits, bucket_counts, best_costs, global_best_exact, q, h);
                    atomicOr(stream_hit_mask, 1ULL << a);
                }
            } else if (X > T) {
                const uint64_t Y = X - T;
                if (bloom_query(bloom, Y)) {
                    RawHit h{};
                    h.val_q = Y; h.val_m = u; h.val_r = X; h.u_rec = u_rec;
                    h.kind = HIT_D4_OP_D3; h.op = OP_SUB;
                    h.total_cost = 8U; h.probe_src = SRC_P4_STREAM_D4;
                    h.m_meta = kMetaNone; h.r_meta = kMetaNone; h.q_meta = kMetaNone;
                    h.extra = extra;
                    record_hit(raw_hits, bucket_counts, best_costs, global_best_exact, q, h);
                    atomicOr(stream_hit_mask, 1ULL << a);
                }
            }
            if (X <= L - T) {
                const uint64_t Y = T + X;
                if (bloom_query(bloom, Y)) {
                    RawHit h{};
                    h.val_q = Y; h.val_m = u; h.val_r = X; h.u_rec = u_rec;
                    h.kind = HIT_D3_OP_D4; h.op = OP_SUB;
                    h.total_cost = 8U; h.probe_src = SRC_P4_STREAM_D4;
                    h.m_meta = kMetaNone; h.r_meta = kMetaNone; h.q_meta = kMetaNone;
                    h.extra = extra;
                    record_hit(raw_hits, bucket_counts, best_costs, global_best_exact, q, h);
                    atomicOr(stream_hit_mask, 1ULL << a);
                }
            }
        }
    };

    for (uint32_t p_idx = 0U; p_idx < static_cast<uint32_t>(c_n_p); ++p_idx) {
        const uint64_t p = c_P[p_idx];
        uint64_t X = 0;
        if (add_le_limit(u, p, L, X)) {
            probe_x(X, p_idx, OP_ADD, 0U);
        }
        if (u > p) {
            probe_x(u - p, p_idx, OP_SUB, 0U);
        } else if (p > u) {
            probe_x(p - u, p_idx, OP_SUB, 1U);
        }
        if (u <= c_P_fdiv[p_idx].mul_lim) {
            X = u * p;
            if (X >= 1ULL && X <= L) {
                probe_x(X, p_idx, OP_MUL, 0U);
            }
        }
        if (u >= p && c_P_fdiv[p_idx].try_div(u, X)) {
            probe_x(X, p_idx, OP_DIV, 0U);
        }
    }
}

// P5c: Scale-Matched Bilinear Quotient-Residue T = q*x +/- r for x in band_d2
__global__ void k_probe_p5_d2_band(
    const uint64_t* __restrict__ ht_keys,
    const uint32_t* __restrict__ ht_meta,
    const uint64_t* __restrict__ bloom,
    const uint64_t* __restrict__ band_d2_vals,
    const uint32_t* __restrict__ band_d2_meta,
    uint32_t band_offset,
    uint32_t chunk_len,
    uint32_t allow_both_d3,
    RawHit* raw_hits,
    uint32_t* bucket_counts,
    uint32_t* best_costs,
    uint32_t* global_best_exact) {
    const uint32_t local = blockIdx.x * blockDim.x + threadIdx.x;
    if (local >= chunk_len) return;
    const uint32_t bidx = band_offset + local;
    const uint64_t x = band_d2_vals[bidx];
    if (x <= 1ULL) return;
    const uint32_t x_meta = band_d2_meta[bidx];
    const uint64_t L = c_limit;
    const uint32_t gbest = *global_best_exact;

    for (int q = 0; q < c_n_q; ++q) {
        const uint32_t qbest = best_costs[q];
        const uint32_t qbase = static_cast<uint32_t>(c_q_base_cost[q]);
        if (qbest <= 5U) continue;
        if (6U + qbase > gbest + 1U) continue;
        if (x < c_div_lo[q] || x > c_div_hi[q]) continue;

        const uint64_t T = c_queries[q];
        if (x >= T) continue;

        const uint64_t q0 = T / x;
        const uint64_t r0 = T - q0 * x;

        if (r0 == 0ULL) {
            uint32_t qm = kMetaNone;
            uint8_t qc = 0;
            if (query_any_depth(ht_keys, ht_meta, bloom, q0, qm, qc)) {
                uint8_t tc = static_cast<uint8_t>(2U + qc + 1U);
                if (static_cast<uint32_t>(tc) <= best_costs[q] + 1U) {
                    RawHit h{};
                    h.val_q = q0; h.val_r = x;
                    h.kind = HIT_Q_OP_U; h.op = OP_MUL;
                    h.total_cost = tc; h.probe_src = SRC_P5_BILIN_D2;
                    h.m_meta = kMetaNone; h.r_meta = x_meta; h.q_meta = qm;
                    record_hit(raw_hits, bucket_counts, best_costs, global_best_exact, q, h);
                }
            }
            continue;
        }

        const bool want_d3_d3 = (allow_both_d3 != 0U) && (qbest >= 8U) && (10U + qbase <= gbest + 2U);

        auto check_pair = [&](uint64_t qv, uint64_t rv, uint8_t kind) {
            uint32_t qm = ht_lookup(ht_keys, ht_meta, qv);
            uint32_t rm = ht_lookup(ht_keys, ht_meta, rv);
            if (qm == kMetaNone && rm == kMetaNone && !want_d3_d3) return;
            uint8_t qc = 0, rc = 0;
            if (qm != kMetaNone) {
                qc = static_cast<uint8_t>(meta_depth(qm));
            } else {
                if (!bloom_query(bloom, qv)) return;
                qc = 3U;
            }
            if (rm != kMetaNone) {
                rc = static_cast<uint8_t>(meta_depth(rm));
            } else {
                if (!bloom_query(bloom, rv)) return;
                rc = 3U;
            }
            uint8_t tc = static_cast<uint8_t>(2U + qc + rc + 2U);
            if (static_cast<uint32_t>(tc) <= best_costs[q] + 2U) {
                RawHit h{};
                h.val_q = qv; h.val_m = x; h.val_r = rv;
                h.kind = kind; h.total_cost = tc; h.probe_src = SRC_P5_BILIN_D2;
                h.m_meta = x_meta; h.q_meta = qm; h.r_meta = rm;
                record_hit(raw_hits, bucket_counts, best_costs, global_best_exact, q, h);
            }
        };

        check_pair(q0, r0, HIT_MQ_PLUS_R);

        uint64_t prod1 = 0;
        if (mul_le_limit(q0 + 1ULL, x, L, prod1)) {
            check_pair(q0 + 1ULL, x - r0, HIT_MQ_MINUS_R);
        }

        if (qbest >= 8U || allow_both_d3 >= 2U) {
            uint64_t tmp_r = 0;
            if (q0 >= 2ULL && add_le_limit(r0, x, L, tmp_r)) {
                check_pair(q0 - 1ULL, tmp_r, HIT_MQ_PLUS_R);
            }
            uint64_t prod2 = 0;
            if (mul_le_limit(q0 + 2ULL, x, L, prod2) && prod2 > T) {
                check_pair(q0 + 2ULL, prod2 - T, HIT_MQ_MINUS_R);
            }
            if (q0 >= 3ULL) {
                uint64_t prodm2 = 0;
                if (mul_le_limit(q0 - 2ULL, x, L, prodm2) && prodm2 < T) {
                    check_pair(q0 - 2ULL, T - prodm2, HIT_MQ_PLUS_R);
                }
            }
            if (allow_both_d3 >= 2U) {
                for (int dk = 3; dk <= 32; ++dk) {
                    uint64_t p_hi = 0;
                    if (mul_le_limit(q0 + static_cast<uint64_t>(dk), x, L, p_hi) && p_hi > T) {
                        check_pair(q0 + static_cast<uint64_t>(dk), p_hi - T, HIT_MQ_MINUS_R);
                    }
                    if (q0 > static_cast<uint64_t>(dk)) {
                        uint64_t p_lo = 0;
                        if (mul_le_limit(q0 - static_cast<uint64_t>(dk), x, L, p_lo) && p_lo < T) {
                            check_pair(q0 - static_cast<uint64_t>(dk), T - p_lo, HIT_MQ_PLUS_R);
                        }
                    }
                }
            }
        }
    }
}

// ----------------------------------------------------------------------------
// Exact GPU Witness Resolution (1 block = 256 threads per active RawHit)
// ----------------------------------------------------------------------------

struct D3Witness {
    int found;       // 0=none, 1=D3_chain (D2 op P), 2=D3_tree (D1 op D1), 3=exact HT
    uint32_t meta_a;
    uint32_t meta_b;
    uint8_t op;
    uint8_t swap;
};

__device__ inline bool push_step_unique(
    OpStep* steps,
    uint8_t& n_ops,
    uint64_t a,
    uint64_t b,
    uint8_t op,
    uint64_t res) {
    for (int i = 0; i < c_n_p; ++i) {
        if (c_P[i] == res) return true;
    }
    for (uint8_t i = 0; i < n_ops; ++i) {
        if (steps[i].res == res) return true;
    }
    uint64_t chk = 0;
    if (!apply_op_exact(a, b, op, c_limit, chk) || chk != res) return false;
    if (n_ops >= static_cast<uint8_t>(kMaxStepsPerHit)) return false;
    OpStep st{};
    st.a = a; st.b = b; st.res = res; st.op = op;
    steps[n_ops++] = st;
    return true;
}

__device__ inline bool unpack_known_meta(
    uint32_t meta,
    const uint64_t* __restrict__ d1_vals,
    const uint32_t* __restrict__ d1_recs,
    const uint64_t* __restrict__ d2_vals,
    const uint32_t* __restrict__ d2_recs,
    OpStep* steps,
    uint8_t& n_ops) {
    if (meta == kMetaNone) return false;
    const uint32_t depth = meta_depth(meta);
    const uint32_t idx = meta_index(meta);
    if (depth == 0U) {
        return idx < static_cast<uint32_t>(c_n_p);
    }
    if (depth == 1U) {
        const uint32_t rec = d1_recs[idx];
        const uint8_t op = static_cast<uint8_t>(rec & 3U);
        const uint32_t pa = (rec >> 2) & 63U;
        const uint32_t pb = (rec >> 8) & 63U;
        return push_step_unique(steps, n_ops, c_P[pa], c_P[pb], op, d1_vals[idx]);
    }
    if (depth == 2U) {
        const uint32_t rec = d2_recs[idx];
        const uint8_t op = static_cast<uint8_t>(rec & 3U);
        const uint32_t sw = (rec >> 2) & 1U;
        const uint32_t p_idx = (rec >> 3) & 63U;
        const uint32_t d1_idx = (rec >> 9) & 0x7FFFFFU;
        const uint32_t r1 = d1_recs[d1_idx];
        const uint8_t op1 = static_cast<uint8_t>(r1 & 3U);
        const uint32_t pa1 = (r1 >> 2) & 63U;
        const uint32_t pb1 = (r1 >> 8) & 63U;
        if (!push_step_unique(steps, n_ops, c_P[pa1], c_P[pb1], op1, d1_vals[d1_idx])) return false;
        if (p_idx == 63U) {
            return push_step_unique(steps, n_ops, d1_vals[d1_idx], d1_vals[d1_idx], op, d2_vals[idx]);
        }
        const uint64_t lhs = (sw == 0U) ? d1_vals[d1_idx] : c_P[p_idx];
        const uint64_t rhs = (sw == 0U) ? c_P[p_idx] : d1_vals[d1_idx];
        return push_step_unique(steps, n_ops, lhs, rhs, op, d2_vals[idx]);
    }
    return false;
}

__device__ inline bool unpack_d3_rec(
    uint64_t rec,
    uint64_t expected_val,
    const uint64_t* __restrict__ d1_vals,
    const uint32_t* __restrict__ d1_recs,
    const uint64_t* __restrict__ d2_vals,
    const uint32_t* __restrict__ d2_recs,
    OpStep* steps,
    uint8_t& n_ops) {
    const uint32_t is_tree = static_cast<uint32_t>(rec & 1ULL);
    const uint8_t op = static_cast<uint8_t>((rec >> 1) & 3ULL);
    const uint32_t sw = static_cast<uint32_t>((rec >> 3) & 1ULL);
    const uint32_t idx_a = static_cast<uint32_t>((rec >> 4) & 0x1FFFFFULL);
    const uint32_t idx_b = static_cast<uint32_t>((rec >> 25) & 0x1FFFFFULL);

    if (is_tree != 0U) {
        if (!unpack_known_meta((1U << 24) | idx_a, d1_vals, d1_recs, d2_vals, d2_recs, steps, n_ops)) return false;
        if (!unpack_known_meta((1U << 24) | idx_b, d1_vals, d1_recs, d2_vals, d2_recs, steps, n_ops)) return false;
        const uint64_t va = d1_vals[idx_a];
        const uint64_t vb = d1_vals[idx_b];
        const uint64_t lhs = (sw == 1U) ? vb : va;
        const uint64_t rhs = (sw == 1U) ? va : vb;
        return push_step_unique(steps, n_ops, lhs, rhs, op, expected_val);
    } else {
        if (idx_b >= static_cast<uint32_t>(c_n_p)) return false;
        if (!unpack_known_meta((2U << 24) | idx_a, d1_vals, d1_recs, d2_vals, d2_recs, steps, n_ops)) return false;
        const uint64_t va = d2_vals[idx_a];
        const uint64_t vb = c_P[idx_b];
        const uint64_t lhs = (sw == 1U) ? vb : va;
        const uint64_t rhs = (sw == 1U) ? va : vb;
        return push_step_unique(steps, n_ops, lhs, rhs, op, expected_val);
    }
}

__device__ inline uint64_t meta_value(
    uint32_t meta,
    const uint64_t* __restrict__ d1_vals,
    const uint64_t* __restrict__ d2_vals) {
    const uint32_t d = meta_depth(meta);
    const uint32_t idx = meta_index(meta);
    if (d == 0U) return c_P[idx];
    if (d == 1U) return d1_vals[idx];
    return d2_vals[idx];
}

__device__ inline void block_find_witness(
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

    // Step 1: Check D3_chain (D2 op P), |P| <= 48 threads
    if (static_cast<int>(threadIdx.x) < c_n_p) {
        const uint32_t p_idx = threadIdx.x;
        const uint64_t k = c_P[p_idx];
        auto try_chain = [&](uint64_t u, uint8_t op, uint8_t swp) {
            if (sw->found != 0 || u == 0ULL || u > L) return;
            uint32_t um = ht_lookup(ht_keys, ht_meta, u);
            if (um != kMetaNone) {
                uint64_t lhs = (swp == 1U) ? k : u;
                uint64_t rhs = (swp == 1U) ? u : k;
                uint64_t chk = 0;
                if (apply_op_exact(lhs, rhs, op, L, chk) && chk == val) {
                    if (atomicCAS(&sw->found, 0, 1) == 0) {
                        sw->meta_a = um; sw->meta_b = p_idx;
                        sw->op = op; sw->swap = swp;
                    }
                }
            }
        };

        uint64_t tmp = 0;
        if (val > k) try_chain(val - k, OP_ADD, 0U);
        if (add_le_limit(val, k, L, tmp)) try_chain(tmp, OP_SUB, 0U);
        if (k > val) try_chain(k - val, OP_SUB, 1U);
        if (c_P_fdiv[p_idx].try_div(val, tmp)) try_chain(tmp, OP_MUL, 0U);
        if (val <= c_P_fdiv[p_idx].mul_lim && val * k <= L) try_chain(val * k, OP_DIV, 0U);
        if (k >= val && (k % val) == 0ULL) try_chain(k / val, OP_DIV, 1U);
    }
    __syncthreads();
    if (sw->found != 0) return;

    // Step 2: Check D3_tree (D1 op D1)
    for (uint32_t i = threadIdx.x; i < n_d1; i += blockDim.x) {
        if (sw->found != 0) break;
        const uint64_t a = d1_vals[i];
        auto try_tree = [&](uint64_t b, uint8_t op, uint8_t swp) {
            if (sw->found != 0 || b == 0ULL || b > L) return;
            uint32_t bm = ht_lookup(ht_keys, ht_meta, b);
            if (bm != kMetaNone && meta_depth(bm) <= 1U) {
                uint64_t lhs = (swp == 1U) ? b : a;
                uint64_t rhs = (swp == 1U) ? a : b;
                uint64_t chk = 0;
                if (apply_op_exact(lhs, rhs, op, L, chk) && chk == val) {
                    if (atomicCAS(&sw->found, 0, 2) == 0) {
                        sw->meta_a = (1U << 24) | i; sw->meta_b = bm;
                        sw->op = op; sw->swap = swp;
                    }
                }
            }
        };

        uint64_t b = 0;
        if (val > a) try_tree(val - a, OP_ADD, 0U);
        if (a > val) try_tree(a - val, OP_SUB, 0U);
        if (add_le_limit(val, a, L, b)) try_tree(b, OP_SUB, 1U);
        if (val >= a && (val % a) == 0ULL) try_tree(val / a, OP_MUL, 0U);
        if (a >= val && (a % val) == 0ULL) try_tree(a / val, OP_DIV, 0U);
        if (mul_le_limit(val, a, L, b)) try_tree(b, OP_DIV, 1U);
    }
    __syncthreads();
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
        uint64_t k = c_P[w.meta_b];
        uint64_t lhs = (w.swap == 1U) ? k : u;
        uint64_t rhs = (w.swap == 1U) ? u : k;
        return push_step_unique(steps, n_ops, lhs, rhs, w.op, val);
    }
    if (w.found == 2) {
        if (!unpack_known_meta(w.meta_a, d1_vals, d1_recs, d2_vals, d2_recs, steps, n_ops)) return false;
        if (!unpack_known_meta(w.meta_b, d1_vals, d1_recs, d2_vals, d2_recs, steps, n_ops)) return false;
        uint64_t va = meta_value(w.meta_a, d1_vals, d2_vals);
        uint64_t vb = meta_value(w.meta_b, d1_vals, d2_vals);
        uint64_t lhs = (w.swap == 1U) ? vb : va;
        uint64_t rhs = (w.swap == 1U) ? va : vb;
        return push_step_unique(steps, n_ops, lhs, rhs, w.op, val);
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
    const uint32_t q = gid / static_cast<uint32_t>(kMaxHitsPerQuery);
    const uint32_t local = gid % static_cast<uint32_t>(kMaxHitsPerQuery);
    const uint32_t bkt = local / static_cast<uint32_t>(kSlotsPerBucket);
    const uint32_t slot = local % static_cast<uint32_t>(kSlotsPerBucket);
    if (q >= static_cast<uint32_t>(c_n_q)) return;

    __shared__ RawHit sh;
    __shared__ D3Witness sw_q;
    __shared__ D3Witness sw_r;
    __shared__ int active;

    if (threadIdx.x == 0) {
        uint32_t cnt = bucket_counts[q * static_cast<uint32_t>(kNumCostBuckets) + bkt];
        if (cnt > static_cast<uint32_t>(kSlotsPerBucket)) cnt = static_cast<uint32_t>(kSlotsPerBucket);
        const uint32_t slack = (best_costs[q] >= 7U) ? 2U : 1U;
        if (slot < cnt && bkt <= best_costs[q] + slack) {
            sh = raw_hits[gid];
            active = (static_cast<uint32_t>(sh.total_cost) <= best_costs[q] + slack) ? 1 : 0;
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

    const bool need_r = (sh.kind != HIT_DIRECT) && (sh.kind < HIT_Q_OP_U_D3REC);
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
    rh.query_idx = static_cast<uint16_t>(q);
    rh.status = 2U;
    rh.n_ops = 0U;
    rh.hit_kind = sh.kind;
    rh.probe_src = sh.probe_src;

    if (sw_q.found == 0 || (need_r && sw_r.found == 0)) {
        out_hits[gid] = rh;
        return;
    }

    bool ok = true;
    const uint64_t T = c_queries[q];
    const uint64_t L = c_limit;

    if (sh.kind >= HIT_MQ_PLUS_R && sh.kind <= HIT_M_QMS_MINUS_R) {
        if (sh.m_meta == kMetaNone) ok = false;
        else ok = ok && unpack_known_meta(sh.m_meta, d1_vals, d1_recs, d2_vals, d2_recs, rh.steps, rh.n_ops);
    }
    if (ok) {
        ok = unpack_d3_witness(sw_q, sh.val_q, d1_vals, d1_recs, d2_vals, d2_recs, rh.steps, rh.n_ops);
    }
    if (ok && need_r) {
        ok = unpack_d3_witness(sw_r, sh.val_r, d1_vals, d1_recs, d2_vals, d2_recs, rh.steps, rh.n_ops);
    }

    if (ok) {
        uint64_t m1 = 0, m2 = 0;
        const uint64_t S = (sh.kind >= HIT_MQ_PLUS_SR && sh.kind <= HIT_M_QMS_MINUS_R &&
                            sh.extra < static_cast<uint32_t>(c_n_p))
            ? c_P[sh.extra] : 0ULL;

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
            case HIT_Q_OP_U_D3REC:
                ok = unpack_d3_rec(sh.u_rec, sh.val_r, d1_vals, d1_recs, d2_vals, d2_recs, rh.steps, rh.n_ops) &&
                     push_step_unique(rh.steps, rh.n_ops, sh.val_q, sh.val_r, sh.op, T);
                break;
            case HIT_U_OP_Q_D3REC:
                ok = unpack_d3_rec(sh.u_rec, sh.val_r, d1_vals, d1_recs, d2_vals, d2_recs, rh.steps, rh.n_ops) &&
                     push_step_unique(rh.steps, rh.n_ops, sh.val_r, sh.val_q, sh.op, T);
                break;
            case HIT_D4_OP_D3:
            case HIT_D3_OP_D4: {
                const uint32_t p_idx = sh.extra & 63U;
                const uint8_t op_d4 = static_cast<uint8_t>((sh.extra >> 6) & 3U);
                const uint32_t sw_d4 = (sh.extra >> 8) & 1U;
                ok = (p_idx < static_cast<uint32_t>(c_n_p)) &&
                     unpack_d3_rec(sh.u_rec, sh.val_m, d1_vals, d1_recs, d2_vals, d2_recs, rh.steps, rh.n_ops);
                if (ok) {
                    const uint64_t lhs_d4 = (sw_d4 == 1U) ? c_P[p_idx] : sh.val_m;
                    const uint64_t rhs_d4 = (sw_d4 == 1U) ? sh.val_m : c_P[p_idx];
                    ok = push_step_unique(rh.steps, rh.n_ops, lhs_d4, rhs_d4, op_d4, sh.val_r);
                }
                if (ok) {
                    if (sh.kind == HIT_D4_OP_D3) {
                        ok = push_step_unique(rh.steps, rh.n_ops, sh.val_r, sh.val_q, sh.op, T);
                    } else {
                        ok = push_step_unique(rh.steps, rh.n_ops, sh.val_q, sh.val_r, sh.op, T);
                    }
                }
                break;
            }
            default:
                ok = false;
                break;
        }
    }

    rh.status = ok ? 1U : 2U;
    out_hits[gid] = rh;
}

}  // namespace

struct RollingGpuOracle::Impl {
    uint64_t* d_bloom = nullptr;
    size_t bloom_bytes = 0;
    uint64_t bloom_num_blocks = 0;

    uint64_t* d_ht_keys = nullptr;
    uint32_t* d_ht_meta = nullptr;

    uint64_t* d_d1_vals = nullptr;
    uint32_t* d_d1_recs = nullptr;
    uint64_t* d_d2_vals = nullptr;
    uint32_t* d_d2_recs = nullptr;
    uint64_t* d_band_d2_vals = nullptr;
    uint32_t* d_band_d2_meta = nullptr;
    uint64_t* d_d3_buf_vals = nullptr;
    uint64_t* d_d3_buf_recs = nullptr;

    uint32_t* d_counts = nullptr;  // [0]=d1, [1]=d2, [2]=band_d2, [3]=global_best_exact, [4]=d3_buf
    unsigned long long* d_stream_mask = nullptr;
    RawHit* d_raw_hits = nullptr;
    uint32_t* d_bucket_counts = nullptr;
    uint32_t* d_best_costs = nullptr;
    ResolvedHit* d_resolved = nullptr;

    std::vector<ResolvedHit> h_resolved;
};

RollingGpuOracle::RollingGpuOracle(const OracleConfig& cfg) : cfg_(cfg) {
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
    // Auto-fallback to 4096 MiB if total GPU VRAM < 12 GiB
    if (total_b < (12ULL << 30) && req_mb > 4096) {
        req_mb = 4096;
    }
    // Keep >= 1 GiB headroom for HT, D1/D2/D3_buf (~120 MiB), and CUDA runtime
    size_t safe_mb = (free_b > (1024ULL << 20)) ? ((free_b - (1024ULL << 20)) >> 20) : 64ULL;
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
    CUDA_CHECK(cudaMalloc(&impl_->d_band_d2_vals, static_cast<size_t>(kMaxBandD2) * sizeof(uint64_t)));
    CUDA_CHECK(cudaMalloc(&impl_->d_band_d2_meta, static_cast<size_t>(kMaxBandD2) * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&impl_->d_d3_buf_vals, static_cast<size_t>(kMaxD3Buf) * sizeof(uint64_t)));
    CUDA_CHECK(cudaMalloc(&impl_->d_d3_buf_recs, static_cast<size_t>(kMaxD3Buf) * sizeof(uint64_t)));
    CUDA_CHECK(cudaMalloc(&impl_->d_counts, 5 * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&impl_->d_stream_mask, sizeof(unsigned long long)));
    CUDA_CHECK(cudaMalloc(&impl_->d_raw_hits, static_cast<size_t>(kMaxQueries * kMaxHitsPerQuery) * sizeof(RawHit)));
    CUDA_CHECK(cudaMalloc(&impl_->d_bucket_counts, static_cast<size_t>(kMaxQueries * kNumCostBuckets) * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&impl_->d_best_costs, static_cast<size_t>(kMaxQueries) * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&impl_->d_resolved, static_cast<size_t>(kMaxQueries * kMaxHitsPerQuery) * sizeof(ResolvedHit)));

    impl_->h_resolved.resize(static_cast<size_t>(kMaxQueries * kMaxHitsPerQuery));
}

RollingGpuOracle::~RollingGpuOracle() {
    if (!impl_) return;
    cudaFree(impl_->d_bloom);
    cudaFree(impl_->d_ht_keys);
    cudaFree(impl_->d_ht_meta);
    cudaFree(impl_->d_d1_vals);
    cudaFree(impl_->d_d1_recs);
    cudaFree(impl_->d_d2_vals);
    cudaFree(impl_->d_d2_recs);
    cudaFree(impl_->d_band_d2_vals);
    cudaFree(impl_->d_band_d2_meta);
    cudaFree(impl_->d_d3_buf_vals);
    cudaFree(impl_->d_d3_buf_recs);
    cudaFree(impl_->d_counts);
    cudaFree(impl_->d_stream_mask);
    cudaFree(impl_->d_raw_hits);
    cudaFree(impl_->d_bucket_counts);
    cudaFree(impl_->d_best_costs);
    cudaFree(impl_->d_resolved);
    delete impl_;
    impl_ = nullptr;
}

PoolEvalOutput RollingGpuOracle::evaluate_pool(
    const std::vector<uint64_t>& pool_vals,
    const std::vector<uint64_t>& queries,
    const std::vector<uint8_t>& query_base_costs,
    uint64_t value_limit,
    bool deep_rescue) {
    using Clock = std::chrono::steady_clock;
    auto ms_diff = [](Clock::time_point a, Clock::time_point b) -> double {
        return std::chrono::duration<double, std::milli>(b - a).count();
    };
    auto t0 = Clock::now();

    const int n_p = std::min(static_cast<int>(pool_vals.size()), kMaxPool);
    const int n_q = std::min(static_cast<int>(queries.size()), kMaxQueries);
    PoolEvalOutput out;
    out.hits_by_query.resize(static_cast<size_t>(n_q));
    out.stats.n_p = static_cast<uint32_t>(n_p);
    if (n_p == 0 || n_q == 0) return out;

    FastDiv64 h_fdiv[kMaxPool]{};
    int h_small_p_idx[kMaxPool]{};
    int n_small_p = 0;
    for (int i = 0; i < n_p; ++i) {
        uint64_t pv = pool_vals[static_cast<size_t>(i)];
        h_fdiv[i] = make_fast_div64(pv, value_limit);
        if (pv >= 2ULL && pv <= 4096ULL) {
            h_small_p_idx[n_small_p++] = i;
        }
    }

    uint8_t h_base_cost[kMaxQueries]{};
    uint64_t h_div_lo[kMaxQueries]{};
    uint64_t h_div_hi[kMaxQueries]{};
    uint64_t band_lo = ~0ULL;
    uint64_t band_hi = 2ULL;
    uint64_t max_raw_q = 1ULL;

    for (int i = 0; i < n_q; ++i) {
        h_base_cost[i] = (i < static_cast<int>(query_base_costs.size()))
            ? query_base_costs[static_cast<size_t>(i)] : 0U;
        uint64_t T = queries[static_cast<size_t>(i)];
        if (h_base_cost[i] == 0U && T > max_raw_q) max_raw_q = T;
        uint64_t s = isqrt64(T);
        int tb = bit_width64(T);
        uint64_t lo = deep_rescue ? 2ULL : ((tb <= 34) ? 2ULL : std::max<uint64_t>(2ULL, s >> (tb >= 54 ? 9 : 10)));
        uint64_t hi = deep_rescue ? T : ((s < (1ULL << 53)) ? (s << 9) : T);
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
    // 4M D3 buffer thresholds:
    //   hi_lo  (>= max_raw_q >> 4): kept with stride 1 (rarest near-target D3 values for D4 = D3 +/- P)
    //   mid_lo (>= max_raw_q >> 20): strided across full D3 table (for D4 = D3 * P reaching target band)
    uint64_t d3_buf_hi_lo = std::max<uint64_t>(1ULL, max_raw_q >> 4);
    uint64_t d3_buf_mid_lo = std::max<uint64_t>(1ULL, max_raw_q >> 20);
    int enable_peel = cfg_.enable_p5_peel ? 1 : 0;

    CUDA_CHECK(cudaMemcpyToSymbol(c_P, pool_vals.data(), static_cast<size_t>(n_p) * sizeof(uint64_t)));
    CUDA_CHECK(cudaMemcpyToSymbol(c_P_fdiv, h_fdiv, static_cast<size_t>(n_p) * sizeof(FastDiv64)));
    CUDA_CHECK(cudaMemcpyToSymbol(c_queries, queries.data(), static_cast<size_t>(n_q) * sizeof(uint64_t)));
    CUDA_CHECK(cudaMemcpyToSymbol(c_q_base_cost, h_base_cost, static_cast<size_t>(n_q) * sizeof(uint8_t)));
    CUDA_CHECK(cudaMemcpyToSymbol(c_div_lo, h_div_lo, static_cast<size_t>(n_q) * sizeof(uint64_t)));
    CUDA_CHECK(cudaMemcpyToSymbol(c_div_hi, h_div_hi, static_cast<size_t>(n_q) * sizeof(uint64_t)));
    CUDA_CHECK(cudaMemcpyToSymbol(c_n_p, &n_p, sizeof(int)));
    CUDA_CHECK(cudaMemcpyToSymbol(c_n_q, &n_q, sizeof(int)));
    CUDA_CHECK(cudaMemcpyToSymbol(c_n_small_p, &n_small_p, sizeof(int)));
    if (n_small_p > 0) {
        CUDA_CHECK(cudaMemcpyToSymbol(c_small_p_idx, h_small_p_idx, static_cast<size_t>(n_small_p) * sizeof(int)));
    }
    CUDA_CHECK(cudaMemcpyToSymbol(c_enable_p5_peel, &enable_peel, sizeof(int)));
    CUDA_CHECK(cudaMemcpyToSymbol(c_limit, &value_limit, sizeof(uint64_t)));
    CUDA_CHECK(cudaMemcpyToSymbol(c_bloom_num_blocks, &impl_->bloom_num_blocks, sizeof(uint64_t)));
    CUDA_CHECK(cudaMemcpyToSymbol(c_band_lo, &band_lo, sizeof(uint64_t)));
    CUDA_CHECK(cudaMemcpyToSymbol(c_band_hi, &band_hi, sizeof(uint64_t)));
    CUDA_CHECK(cudaMemcpyToSymbol(c_d3_buf_hi_lo, &d3_buf_hi_lo, sizeof(uint64_t)));
    CUDA_CHECK(cudaMemcpyToSymbol(c_d3_buf_mid_lo, &d3_buf_mid_lo, sizeof(uint64_t)));

    // Clear HT, counts, hit buckets (~24 MiB -> ~0.3 ms)
    CUDA_CHECK(cudaMemset(impl_->d_ht_keys, 0, static_cast<size_t>(kHtSize) * sizeof(uint64_t)));
    CUDA_CHECK(cudaMemset(impl_->d_ht_meta, 0xFF, static_cast<size_t>(kHtSize) * sizeof(uint32_t)));
    uint32_t init_counts[5] = {0U, 0U, 0U, 12U, 0U};
    CUDA_CHECK(cudaMemcpy(impl_->d_counts, init_counts, 5 * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(impl_->d_bucket_counts, 0, static_cast<size_t>(n_q * kNumCostBuckets) * sizeof(uint32_t)));
    uint32_t init_best[kMaxQueries];
    for (int i = 0; i < n_q; ++i) init_best[i] = 12U;
    CUDA_CHECK(cudaMemcpy(impl_->d_best_costs, init_best, static_cast<size_t>(n_q) * sizeof(uint32_t),
                          cudaMemcpyHostToDevice));

    // Build P -> D1 -> D2 (+ band_d2) BEFORE sizing & clearing active Bloom slice
    k_insert_p<<<1, 64>>>(impl_->d_ht_keys, impl_->d_ht_meta);
    {
        uint32_t total = static_cast<uint32_t>(n_p * n_p);
        uint32_t blocks = (total + 255U) / 256U;
        k_build_d1<<<blocks, 256>>>(impl_->d_ht_keys, impl_->d_ht_meta,
                                    impl_->d_d1_vals, impl_->d_d1_recs, &impl_->d_counts[0]);
    }
    uint32_t h_counts[5] = {0U, 0U, 0U, 12U, 0U};
    CUDA_CHECK(cudaMemcpy(&h_counts[0], &impl_->d_counts[0], sizeof(uint32_t), cudaMemcpyDeviceToHost));
    uint32_t n_d1 = std::min(h_counts[0], static_cast<uint32_t>(kMaxD1));

    const uint32_t max_d2 = static_cast<uint32_t>(std::min(cfg_.max_d2, kMaxD2Hard));
    if (n_d1 > 0U) {
        uint32_t total = n_d1 * static_cast<uint32_t>(n_p);
        uint32_t blocks = (total + 255U) / 256U;
        k_build_d2<<<blocks, 256>>>(impl_->d_d1_vals, n_d1, max_d2,
                                    impl_->d_ht_keys, impl_->d_ht_meta,
                                    impl_->d_d2_vals, impl_->d_d2_recs, &impl_->d_counts[1],
                                    impl_->d_band_d2_vals, impl_->d_band_d2_meta, &impl_->d_counts[2]);
    }
    CUDA_CHECK(cudaMemcpy(h_counts, impl_->d_counts, 5 * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    uint32_t n_d2 = std::min(h_counts[1], max_d2);
    uint32_t n_band_d2 = std::min(h_counts[2], static_cast<uint32_t>(kMaxBandD2));

    // v4 Upgrade 1: Full 6 GiB (6144 MiB) Adaptive Bloom Sizing (9x-600x lower FP rate!)
    uint64_t est_d3 = ((static_cast<uint64_t>(n_d1) * (static_cast<uint64_t>(n_d1) + 1ULL)) >> 1) * 3ULL;
    if (cfg_.enable_d3_chain) est_d3 += static_cast<uint64_t>(n_d2) * static_cast<uint64_t>(n_p) * 3ULL;
    size_t want_mb = 256ULL;
    if (est_d3 > 55000000ULL) want_mb = 6144ULL;
    else if (est_d3 > 28000000ULL) want_mb = 4096ULL;
    else if (est_d3 > 14000000ULL) want_mb = 2048ULL;
    else if (est_d3 > 6000000ULL) want_mb = 1024ULL;
    else if (est_d3 > 2500000ULL) want_mb = 512ULL;
    size_t active_bytes = std::min(impl_->bloom_bytes, want_mb << 20);
    if (active_bytes < (64ULL << 20)) active_bytes = impl_->bloom_bytes;
    uint64_t active_blocks = static_cast<uint64_t>(active_bytes) / 16ULL;
    CUDA_CHECK(cudaMemcpyToSymbol(c_bloom_num_blocks, &active_blocks, sizeof(uint64_t)));
    CUDA_CHECK(cudaMemset(impl_->d_bloom, 0, active_bytes));
    CUDA_CHECK(cudaDeviceSynchronize());
    auto t1 = Clock::now();

    // Watchdog-safe chunked D3 Bloom build + 4M High-Scale D3 Buffer recording
    constexpr uint64_t kBloomChunk = 4194304ULL;
    constexpr uint32_t kProbeD2Chunk = 65536U;
    constexpr uint32_t kProbeD1Chunk = 1024U;
    constexpr uint32_t kProbeBandChunk = 32768U;
    constexpr uint32_t kStreamD4Chunk = 131072U;
    constexpr uint32_t kResolveChunk = 4096U;

    if (n_d1 > 0U) {
        uint64_t total_pairs = (static_cast<uint64_t>(n_d1) * (static_cast<uint64_t>(n_d1) + 1ULL)) >> 1;
        uint32_t mid_stride = static_cast<uint32_t>(std::max<uint64_t>(1ULL, total_pairs / 1048576ULL));
        for (uint64_t off = 0ULL; off < total_pairs; off += kBloomChunk) {
            uint64_t len = std::min(kBloomChunk, total_pairs - off);
            uint32_t blocks = static_cast<uint32_t>((len + 255ULL) / 256ULL);
            k_bloom_d3_tree<<<blocks, 256>>>(impl_->d_d1_vals, n_d1, impl_->d_bloom,
                                             impl_->d_d3_buf_vals, impl_->d_d3_buf_recs,
                                             &impl_->d_counts[4], kMaxD3BufTree, mid_stride,
                                             off, len);
            CUDA_CHECK(cudaDeviceSynchronize());
        }
        // Clamp d_counts[4] cleanly to kMaxD3BufTree so D3_chain appends with zero gaps
        CUDA_CHECK(cudaMemcpy(&h_counts[4], &impl_->d_counts[4], sizeof(uint32_t), cudaMemcpyDeviceToHost));
        if (h_counts[4] > kMaxD3BufTree) {
            h_counts[4] = kMaxD3BufTree;
            CUDA_CHECK(cudaMemcpy(&impl_->d_counts[4], &h_counts[4], sizeof(uint32_t), cudaMemcpyHostToDevice));
        }
    }
    if (cfg_.enable_d3_chain && n_d2 > 0U) {
        uint64_t total_pairs = static_cast<uint64_t>(n_d2) * static_cast<uint64_t>(n_p);
        uint32_t mid_stride = static_cast<uint32_t>(std::max<uint64_t>(1ULL, total_pairs / 2097152ULL));
        for (uint64_t off = 0ULL; off < total_pairs; off += kBloomChunk) {
            uint64_t len = std::min(kBloomChunk, total_pairs - off);
            uint32_t blocks = static_cast<uint32_t>((len + 255ULL) / 256ULL);
            k_bloom_d3_chain<<<blocks, 256>>>(impl_->d_d2_vals, n_d2, impl_->d_bloom,
                                              impl_->d_d3_buf_vals, impl_->d_d3_buf_recs,
                                              &impl_->d_counts[4], kMaxD3Buf, mid_stride,
                                              off, len);
            CUDA_CHECK(cudaDeviceSynchronize());
        }
    }
    CUDA_CHECK(cudaMemcpy(&h_counts[4], &impl_->d_counts[4], sizeof(uint32_t), cudaMemcpyDeviceToHost));
    uint32_t n_d3_buf = std::min(h_counts[4], kMaxD3Buf);
    auto t2 = Clock::now();

    // Probe Stage 1: Direct P0..P3 + P4a/P4b + P3ab (P U D1) + P5a Wide
    {
        uint32_t blocks = (static_cast<uint32_t>(n_q) + 63U) / 64U;
        k_probe_direct<<<blocks, 64>>>(impl_->d_ht_keys, impl_->d_ht_meta, impl_->d_bloom,
                                       impl_->d_raw_hits, impl_->d_bucket_counts,
                                       impl_->d_best_costs, &impl_->d_counts[3]);
    }
    {
        uint32_t total = (static_cast<uint32_t>(n_p) + n_d1) * static_cast<uint32_t>(n_q);
        uint32_t blocks = (total + 255U) / 256U;
        k_probe_p4_pd1<<<blocks, 256>>>(impl_->d_ht_keys, impl_->d_ht_meta, impl_->d_bloom,
                                        impl_->d_d1_vals, n_d1,
                                        impl_->d_raw_hits, impl_->d_bucket_counts,
                                        impl_->d_best_costs, &impl_->d_counts[3]);
        k_probe_p3ab_pd1<<<blocks, 256>>>(impl_->d_ht_keys, impl_->d_ht_meta, impl_->d_bloom,
                                          impl_->d_d1_vals, n_d1,
                                          impl_->d_raw_hits, impl_->d_bucket_counts,
                                          impl_->d_best_costs, &impl_->d_counts[3]);
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    for (uint32_t poff = 0U; poff < static_cast<uint32_t>(n_p); poff += 12U) {
        uint32_t plen = std::min<uint32_t>(12U, static_cast<uint32_t>(n_p) - poff);
        uint32_t total = plen * 513U * static_cast<uint32_t>(n_q);
        uint32_t blocks = (total + 255U) / 256U;
        k_probe_p5_p_wide<<<blocks, 256>>>(impl_->d_ht_keys, impl_->d_ht_meta, impl_->d_bloom,
                                           poff, plen,
                                           impl_->d_raw_hits, impl_->d_bucket_counts,
                                           impl_->d_best_costs, &impl_->d_counts[3]);
        CUDA_CHECK(cudaDeviceSynchronize());
    }

    uint32_t gbest = 12U;
    CUDA_CHECK(cudaMemcpy(&gbest, &impl_->d_counts[3], sizeof(uint32_t), cudaMemcpyDeviceToHost));

    // Probe Stage 2: P5b (Bilinear x in D1)
    if (gbest >= 3U && n_d1 > 0U) {
        for (uint32_t off = 0U; off < n_d1; off += kProbeD1Chunk) {
            uint32_t len = std::min(kProbeD1Chunk, n_d1 - off);
            uint32_t total = len * static_cast<uint32_t>(n_q);
            uint32_t blocks = (total + 255U) / 256U;
            k_probe_p5_d1<<<blocks, 256>>>(impl_->d_ht_keys, impl_->d_ht_meta, impl_->d_bloom,
                                           impl_->d_d1_vals, off, len,
                                           impl_->d_raw_hits, impl_->d_bucket_counts,
                                           impl_->d_best_costs, &impl_->d_counts[3]);
            CUDA_CHECK(cudaDeviceSynchronize());
        }
        CUDA_CHECK(cudaMemcpy(&gbest, &impl_->d_counts[3], sizeof(uint32_t), cudaMemcpyDeviceToHost));
    }

    // Probe Stage 3: P4c (d2 op d2/d3) + P3a_d2 (m*q +/- d2)
    if (gbest >= 4U && n_d2 > 0U) {
        const uint32_t allow_bloom = (gbest >= 5U) ? 1U : 0U;
        for (uint32_t off = 0U; off < n_d2; off += kProbeD2Chunk) {
            uint32_t len = std::min(kProbeD2Chunk, n_d2 - off);
            uint32_t blocks = (len + 255U) / 256U;
            k_probe_p4_and_p3a_d2<<<blocks, 256>>>(impl_->d_ht_keys, impl_->d_ht_meta, impl_->d_bloom,
                                                   impl_->d_d2_vals, off, len, allow_bloom,
                                                   impl_->d_raw_hits, impl_->d_bucket_counts,
                                                   impl_->d_best_costs, &impl_->d_counts[3]);
            CUDA_CHECK(cudaDeviceSynchronize());
        }
        CUDA_CHECK(cudaMemcpy(&gbest, &impl_->d_counts[3], sizeof(uint32_t), cudaMemcpyDeviceToHost));
    }

    // Helper: upload compacted active query set for streaming D3 / D4 stages
    uint32_t h_best_costs[kMaxQueries]{};
    auto upload_active_queries = [&](uint32_t min_need_cost, int max_act) -> int {
        CUDA_CHECK(cudaMemcpy(h_best_costs, impl_->d_best_costs,
                              static_cast<size_t>(n_q) * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        int act_idx[kMaxActiveStreamQ]{};
        uint64_t act_T[kMaxActiveStreamQ]{};
        uint64_t act_slo[kMaxActiveStreamQ]{};
        uint64_t act_shi[kMaxActiveStreamQ]{};
        int n_act = 0;
        uint64_t min_T = ~0ULL;
        uint64_t min_slo = ~0ULL;
        uint64_t max_shi = 0ULL;

        // Pass 0: raw targets (base_cost == 0), Pass 1: delta queries (base_cost > 0)
        for (int pass = 0; pass < 2 && n_act < max_act; ++pass) {
            for (int q = 0; q < n_q && n_act < max_act; ++q) {
                const bool is_raw = (h_base_cost[q] == 0U);
                if ((pass == 0) != is_raw) continue;
                if (h_best_costs[q] < min_need_cost) continue;
                if (min_need_cost + static_cast<uint32_t>(h_base_cost[q]) > gbest + 1U) continue;
                uint64_t T = queries[static_cast<size_t>(q)];
                uint64_t s = isqrt64(T);
                uint64_t slo = std::max<uint64_t>(2ULL, s >> 4);
                uint64_t shi = (s < (1ULL << 59)) ? (s << 4) : value_limit;
                if (T > 1ULL && shi >= T) shi = T - 1ULL;
                if (shi < slo) shi = slo;
                act_idx[n_act] = q;
                act_T[n_act] = T;
                act_slo[n_act] = slo;
                act_shi[n_act] = shi;
                if (T < min_T) min_T = T;
                if (slo < min_slo) min_slo = slo;
                if (shi > max_shi) max_shi = shi;
                ++n_act;
            }
        }
        if (n_act > 0) {
            CUDA_CHECK(cudaMemcpyToSymbol(c_n_act_q, &n_act, sizeof(int)));
            CUDA_CHECK(cudaMemcpyToSymbol(c_act_q_idx, act_idx, static_cast<size_t>(n_act) * sizeof(int)));
            CUDA_CHECK(cudaMemcpyToSymbol(c_act_T, act_T, static_cast<size_t>(n_act) * sizeof(uint64_t)));
            CUDA_CHECK(cudaMemcpyToSymbol(c_act_sqrt_lo, act_slo, static_cast<size_t>(n_act) * sizeof(uint64_t)));
            CUDA_CHECK(cudaMemcpyToSymbol(c_act_sqrt_hi, act_shi, static_cast<size_t>(n_act) * sizeof(uint64_t)));
            CUDA_CHECK(cudaMemcpyToSymbol(c_act_min_T, &min_T, sizeof(uint64_t)));
            CUDA_CHECK(cudaMemcpyToSymbol(c_act_min_sqrt_lo, &min_slo, sizeof(uint64_t)));
            CUDA_CHECK(cudaMemcpyToSymbol(c_act_max_sqrt_hi, &max_shi, sizeof(uint64_t)));
        }
        return n_act;
    };

    // Probe Stage 4 (v4 Upgrade 2): Full Streaming 7-op D3 +/- D3 & exact D3 * D3 (ALL bit bands!)
    auto t_sd3_start = Clock::now();
    int stream_d3_targets_hit = 0;
    if (cfg_.enable_stream_d3 && gbest >= 6U && (n_d1 > 0U || n_d2 > 0U)) {
        const int n_act = upload_active_queries(7U, kMaxActiveStreamQ);
        if (n_act > 0) {
            unsigned long long h_mask = 0ULL;
            CUDA_CHECK(cudaMemcpy(impl_->d_stream_mask, &h_mask, sizeof(unsigned long long), cudaMemcpyHostToDevice));
            const double cap_ms = deep_rescue ? (cfg_.stream_d3_cap_ms * 2.5) : cfg_.stream_d3_cap_ms;
            const int target_early_stop = std::min(n_act, 3);

            // 4a. Stream D3_tree (D1 op D1)
            if (n_d1 > 0U) {
                const uint64_t total_pairs = (static_cast<uint64_t>(n_d1) * (static_cast<uint64_t>(n_d1) + 1ULL)) >> 1;
                for (uint64_t off = 0ULL; off < total_pairs; off += kBloomChunk) {
                    uint64_t len = std::min(kBloomChunk, total_pairs - off);
                    uint32_t blocks = static_cast<uint32_t>((len + 255ULL) / 256ULL);
                    k_stream_d3_tree_probe<<<blocks, 256>>>(
                        impl_->d_d1_vals, n_d1, impl_->d_bloom, off, len,
                        impl_->d_raw_hits, impl_->d_bucket_counts,
                        impl_->d_best_costs, &impl_->d_counts[3], impl_->d_stream_mask);
                    CUDA_CHECK(cudaDeviceSynchronize());
                    CUDA_CHECK(cudaMemcpy(&h_mask, impl_->d_stream_mask, sizeof(unsigned long long), cudaMemcpyDeviceToHost));
                    stream_d3_targets_hit = __builtin_popcountll(h_mask);
                    if (stream_d3_targets_hit >= target_early_stop ||
                        ms_diff(t_sd3_start, Clock::now()) >= cap_ms) {
                        break;
                    }
                }
            }
            // 4b. Stream D3_chain (D2 op P), capped at 32M pairs or early-exit on >= 3 targets hit
            if (cfg_.enable_d3_chain && n_d2 > 0U &&
                stream_d3_targets_hit < target_early_stop &&
                ms_diff(t_sd3_start, Clock::now()) < cap_ms) {
                const uint64_t total_pairs = std::min<uint64_t>(
                    static_cast<uint64_t>(n_d2) * static_cast<uint64_t>(n_p),
                    deep_rescue ? 67108864ULL : 33554432ULL);
                for (uint64_t off = 0ULL; off < total_pairs; off += kBloomChunk) {
                    uint64_t len = std::min(kBloomChunk, total_pairs - off);
                    uint32_t blocks = static_cast<uint32_t>((len + 255ULL) / 256ULL);
                    k_stream_d3_chain_probe<<<blocks, 256>>>(
                        impl_->d_d2_vals, n_d2, impl_->d_bloom, off, len,
                        impl_->d_raw_hits, impl_->d_bucket_counts,
                        impl_->d_best_costs, &impl_->d_counts[3], impl_->d_stream_mask);
                    CUDA_CHECK(cudaDeviceSynchronize());
                    CUDA_CHECK(cudaMemcpy(&h_mask, impl_->d_stream_mask, sizeof(unsigned long long), cudaMemcpyDeviceToHost));
                    stream_d3_targets_hit = __builtin_popcountll(h_mask);
                    if (stream_d3_targets_hit >= target_early_stop ||
                        ms_diff(t_sd3_start, Clock::now()) >= cap_ms) {
                        break;
                    }
                }
            }
        }
    }
    auto t_sd3_end = Clock::now();

    // Probe Stage 5 (v4 Upgrade 3): Streaming 8-op D4 +/- D3 (when gbest >= 8 and < 2 targets hit at 7-op!)
    auto t_sd4_start = Clock::now();
    int stream_d4_targets_hit = 0;
    if (cfg_.enable_stream_d4 && gbest >= 8U && n_d3_buf > 0U &&
        (stream_d3_targets_hit < 2 || deep_rescue)) {
        const int n_act = upload_active_queries(8U, std::min(kMaxActiveStreamQ, 24));
        if (n_act > 0) {
            unsigned long long h_mask = 0ULL;
            CUDA_CHECK(cudaMemcpy(impl_->d_stream_mask, &h_mask, sizeof(unsigned long long), cudaMemcpyHostToDevice));
            const double cap_ms = deep_rescue ? (cfg_.stream_d4_cap_ms * 2.5) : cfg_.stream_d4_cap_ms;
            const int target_early_stop = std::min(n_act, 2);

            for (uint32_t off = 0U; off < n_d3_buf; off += kStreamD4Chunk) {
                uint32_t len = std::min(kStreamD4Chunk, n_d3_buf - off);
                uint32_t blocks = (len + 255U) / 256U;
                k_stream_d4_probe<<<blocks, 256>>>(
                    impl_->d_d3_buf_vals, impl_->d_d3_buf_recs, impl_->d_bloom,
                    off, len,
                    impl_->d_raw_hits, impl_->d_bucket_counts,
                    impl_->d_best_costs, &impl_->d_counts[3], impl_->d_stream_mask);
                CUDA_CHECK(cudaDeviceSynchronize());
                CUDA_CHECK(cudaMemcpy(&h_mask, impl_->d_stream_mask, sizeof(unsigned long long), cudaMemcpyDeviceToHost));
                stream_d4_targets_hit = __builtin_popcountll(h_mask);
                if (stream_d4_targets_hit >= target_early_stop ||
                    ms_diff(t_sd4_start, Clock::now()) >= cap_ms) {
                    break;
                }
            }
        }
    }
    auto t_sd4_end = Clock::now();

    // Probe Stage 6: P5c (Bilinear x in band_d2 = 6..10 ops)
    // Skip expensive 10-op D3+D3 pairs if Streaming D3 or D4 already found <=8-op hits!
    if (gbest >= 5U && n_band_d2 > 0U && (stream_d3_targets_hit < 3 || deep_rescue)) {
        const uint32_t allow_both_d3 = deep_rescue
            ? 2U
            : ((gbest >= 8U && stream_d3_targets_hit == 0 && stream_d4_targets_hit == 0) ? 1U : 0U);
        for (uint32_t off = 0U; off < n_band_d2; off += kProbeBandChunk) {
            uint32_t len = std::min(kProbeBandChunk, n_band_d2 - off);
            uint32_t blocks = (len + 255U) / 256U;
            k_probe_p5_d2_band<<<blocks, 256>>>(impl_->d_ht_keys, impl_->d_ht_meta, impl_->d_bloom,
                                                impl_->d_band_d2_vals, impl_->d_band_d2_meta,
                                                off, len, allow_both_d3,
                                                impl_->d_raw_hits, impl_->d_bucket_counts,
                                                impl_->d_best_costs, &impl_->d_counts[3]);
            CUDA_CHECK(cudaDeviceSynchronize());
        }
    }
    auto t3 = Clock::now();

    // Stage 7: Exact GPU Witness Resolution (0 Bloom FP leakage!)
    const uint32_t total_hit_slots = static_cast<uint32_t>(n_q * kMaxHitsPerQuery);
    for (uint32_t off = 0U; off < total_hit_slots; off += kResolveChunk) {
        uint32_t len = std::min(kResolveChunk, total_hit_slots - off);
        k_resolve_hits<<<len, 256>>>(impl_->d_raw_hits, impl_->d_bucket_counts, impl_->d_best_costs,
                                     impl_->d_ht_keys, impl_->d_ht_meta,
                                     impl_->d_d1_vals, impl_->d_d1_recs, n_d1,
                                     impl_->d_d2_vals, impl_->d_d2_recs,
                                     off, len, impl_->d_resolved);
        CUDA_CHECK(cudaDeviceSynchronize());
    }

    CUDA_CHECK(cudaMemcpy(impl_->h_resolved.data(), impl_->d_resolved,
                          static_cast<size_t>(total_hit_slots) * sizeof(ResolvedHit),
                          cudaMemcpyDeviceToHost));
    auto t4 = Clock::now();

    uint32_t raw_total = 0, valid_total = 0, fp_rej = 0;
    uint32_t sd3_val = 0, sd3_fp = 0, sd4_val = 0, sd4_fp = 0;
    for (uint32_t gid = 0U; gid < total_hit_slots; ++gid) {
        const ResolvedHit& rh = impl_->h_resolved[gid];
        if (rh.status == 0U) continue;
        ++raw_total;
        if (rh.status == 1U && rh.query_idx < static_cast<uint16_t>(n_q)) {
            ++valid_total;
            if (rh.probe_src == SRC_P4_STREAM_D3) ++sd3_val;
            else if (rh.probe_src == SRC_P4_STREAM_D4) ++sd4_val;
            out.hits_by_query[rh.query_idx].push_back(rh);
        } else {
            ++fp_rej;
            if (rh.probe_src == SRC_P4_STREAM_D3) ++sd3_fp;
            else if (rh.probe_src == SRC_P4_STREAM_D4) ++sd4_fp;
        }
    }

    for (auto& vec : out.hits_by_query) {
        std::sort(vec.begin(), vec.end(), [](const ResolvedHit& a, const ResolvedHit& b) {
            if (a.n_ops != b.n_ops) return a.n_ops < b.n_ops;
            return a.probe_src < b.probe_src;
        });
    }

    out.stats.n_d1 = n_d1;
    out.stats.n_d2 = n_d2;
    out.stats.n_band_d2 = n_band_d2;
    out.stats.n_d3_buf = n_d3_buf;
    out.stats.raw_hits_total = raw_total;
    out.stats.valid_hits_total = valid_total;
    out.stats.fp_rejected = fp_rej;
    out.stats.stream_d3_valid = sd3_val;
    out.stats.stream_d3_fp = sd3_fp;
    out.stats.stream_d4_valid = sd4_val;
    out.stats.stream_d4_fp = sd4_fp;
    out.stats.ms_clear = ms_diff(t0, t1);
    out.stats.ms_build = ms_diff(t1, t2);
    out.stats.ms_stream_d3 = ms_diff(t_sd3_start, t_sd3_end);
    out.stats.ms_stream_d4 = ms_diff(t_sd4_start, t_sd4_end);
    out.stats.ms_probe = ms_diff(t2, t3);
    out.stats.ms_resolve = ms_diff(t3, t4);
    out.stats.ms_total = ms_diff(t0, t4);

    return out;
}

}  // namespace rolling_synth_v4
