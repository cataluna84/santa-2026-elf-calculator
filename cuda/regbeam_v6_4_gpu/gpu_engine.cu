#include "gpu_engine.cuh"

#include <cuda_runtime.h>
#include <cub/cub.cuh>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <unordered_set>
#include <omp.h>

namespace regbeam_v5 {

namespace {

inline void cuda_check(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        throw std::runtime_error(
            std::string("CUDA error in ") + what + ": " + cudaGetErrorString(err));
    }
}

constexpr int kMaxK = 1024;
constexpr int kMaxD1 = 262144;
constexpr int kMaxD2Mat = 650000;
constexpr int kMaxD1Mod = 96;
constexpr int kMaxBeamW = 131072;
constexpr int kMaxCostLayers = 12;
constexpr uint32_t kMaxStageCand = 20000000U;
constexpr uint32_t kMaxBeamHits = 16384U;
constexpr uint32_t kMaxStreamHits = 8192U;
constexpr uint32_t kKHtSize = 2048U;       // power of 2, > 2 * kMaxK
constexpr uint32_t kD1HtSize = 1048576U;   // power of 2, > 4 * kMaxD1
constexpr uint32_t kMaxShiftTargets = 96U;

enum StepType : uint8_t {
    ST_ROOT = 0,
    ST_DIV_K = 1,
    ST_MUL_K = 2,
    ST_SUB_K = 3,
    ST_RSUB_K = 4,
    ST_ADD_K = 5,
    ST_HALF_SQRT = 6,
    ST_PEEL_SUB_K = 7,
    ST_PEEL_ADD_K = 8,
    ST_PEEL_RSUB_K = 9,
    ST_DIV_D1 = 10,
    ST_MUL_D1 = 11,
    ST_PEEL_SUB_D1 = 12,
    ST_PEEL_ADD_D1 = 13,
    ST_PEEL_RSUB_D1 = 14,
    ST_PEEL_D1_DIV = 15
};

__host__ __device__ inline int step_delta(uint8_t st) {
    if (st == ST_ROOT) return 0;
    if (st <= ST_HALF_SQRT) return 1;
    if (st <= ST_MUL_D1) return 2;
    return 3;
}

__host__ __device__ inline uint64_t pack_meta(
    uint32_t parent_idx,
    uint8_t st,
    uint32_t a,
    uint32_t b_or_d1,
    uint8_t sub_mode = 0) {
    return (static_cast<uint64_t>(parent_idx) & 0x3FFFFULL)
         | ((static_cast<uint64_t>(st) & 0xFULL) << 18)
         | ((static_cast<uint64_t>(a) & 0x3FFULL) << 22)
         | ((static_cast<uint64_t>(b_or_d1) & 0x3FFFFULL) << 32)
         | ((static_cast<uint64_t>(sub_mode) & 0x3ULL) << 50);
}

__host__ __device__ inline void unpack_meta(
    uint64_t meta,
    uint32_t& parent_idx,
    uint8_t& st,
    uint32_t& a,
    uint32_t& b_or_d1,
    uint8_t& sub_mode) {
    parent_idx = static_cast<uint32_t>(meta & 0x3FFFFULL);
    st = static_cast<uint8_t>((meta >> 18) & 0xFULL);
    a = static_cast<uint32_t>((meta >> 22) & 0x3FFULL);
    b_or_d1 = static_cast<uint32_t>((meta >> 32) & 0x3FFFFULL);
    sub_mode = static_cast<uint8_t>((meta >> 50) & 0x3ULL);
}

struct KModEntry {
    uint64_t rem;
    uint32_t r_idx;
    uint32_t pad;
};

struct BeamHitRec {
    uint64_t val;
    uint64_t meta;
    uint16_t cost;
    uint8_t hit_kind;  // 0:K, 1:D1, 2:D2_bloom, 3:D3_bloom
    uint8_t pad;
    uint32_t d1_idx;   // valid when hit_kind == 1
};

struct ShiftTarget {
    uint64_t T_prime;
    uint64_t k_val;
    uint32_t d1_idx;   // valid when kind == 6 (T*d1, fwd /d1)
    uint16_t k_idx;
    uint8_t kind;      // 0:none(T), 1:T/k (fwd *k), 2:T*k (fwd /k), 3:T-k (fwd +k), 4:T+k (fwd -k), 5:k-T (fwd k-x), 6:T*d1 (fwd /d1)
    uint8_t extra_ops;
};

struct StreamHitRec {
    uint64_t u;
    uint64_t v;
    uint16_t k_idx;      // 0xFFFF for D2 +- D2, else multiplier k in D2*k +- D2
    uint16_t shift_idx;
    uint8_t mode;        // 0: u+v=T', 1: u-v=T', 2: v-u=T' (or with p=u*k: 0:p+v=T', 1:p-v=T', 2:v-p=T')
    uint8_t v_kind;      // 0:K, 1:D1, 2:Bloom
    uint16_t pad;
};

// ---------------- Device Helpers ----------------

__device__ inline void bloom_insert_dev(uint64_t* bloom, uint64_t num_blocks, uint64_t v) {
    uint64_t blk, mlo, mhi;
    bloom_hash128(v, num_blocks, blk, mlo, mhi);
    auto* ptr = reinterpret_cast<unsigned long long*>(bloom + (blk << 1));
    atomicOr(ptr, static_cast<unsigned long long>(mlo));
    atomicOr(ptr + 1, static_cast<unsigned long long>(mhi));
}

__device__ inline bool bloom_test_dev(const uint64_t* bloom, uint64_t num_blocks, uint64_t v) {
    uint64_t blk, mlo, mhi;
    bloom_hash128(v, num_blocks, blk, mlo, mhi);
    const uint64_t lo = bloom[(blk << 1)];
    if ((lo & mlo) != mlo) return false;
    const uint64_t hi = bloom[(blk << 1) + 1ULL];
    return (hi & mhi) == mhi;
}

__device__ inline bool ht_contains_k(const uint64_t* k_ht, uint64_t v) {
    uint32_t slot = static_cast<uint32_t>(splitmix64(v)) & (kKHtSize - 1U);
    while (true) {
        uint64_t k = k_ht[slot];
        if (k == 0ULL) return false;
        if (k == v) return true;
        slot = (slot + 1U) & (kKHtSize - 1U);
    }
}

__device__ inline int32_t ht_find_d1(const uint64_t* d1_ht_keys, const uint32_t* d1_ht_vals, uint64_t v) {
    uint32_t slot = static_cast<uint32_t>(splitmix64(v)) & (kD1HtSize - 1U);
    while (true) {
        uint64_t k = d1_ht_keys[slot];
        if (k == 0ULL) return -1;
        if (k == v) return static_cast<int32_t>(d1_ht_vals[slot]);
        slot = (slot + 1U) & (kD1HtSize - 1U);
    }
}

__device__ inline void probe_and_record_beam_hit(
    uint64_t val,
    uint64_t meta,
    uint16_t cost,
    int max_ops,
    bool d3_active,
    const uint64_t* k_ht,
    const uint64_t* d1_ht_keys,
    const uint32_t* d1_ht_vals,
    const uint64_t* bloom,
    uint64_t bloom_blocks,
    BeamHitRec* hits,
    uint32_t* hit_count) {
    if (val == 0ULL) return;
    if (static_cast<int>(cost) <= max_ops && ht_contains_k(k_ht, val)) {
        uint32_t pos = atomicAdd(hit_count, 1U);
        if (pos < kMaxBeamHits) {
            hits[pos] = BeamHitRec{val, meta, cost, 0U, 0U, 0U};
        }
        return;
    }
    if (static_cast<int>(cost) + 1 <= max_ops) {
        int32_t d1i = ht_find_d1(d1_ht_keys, d1_ht_vals, val);
        if (d1i >= 0) {
            uint32_t pos = atomicAdd(hit_count, 1U);
            if (pos < kMaxBeamHits) {
                hits[pos] = BeamHitRec{val, meta, cost, 1U, 0U, static_cast<uint32_t>(d1i)};
            }
            return;
        }
    }
    // D3 Bloom also contains D2, so allow probing at cost + 2 <= max_ops (exact CPU resolver enforces net <= max_ops)
    if (static_cast<int>(cost) + 2 <= max_ops && bloom_test_dev(bloom, bloom_blocks, val)) {
        uint32_t pos = atomicAdd(hit_count, 1U);
        if (pos < kMaxBeamHits) {
            hits[pos] = BeamHitRec{val, meta, cost, static_cast<uint8_t>(d3_active ? 3U : 2U), 0U, 0U};
        }
    }
}

__device__ inline void emit_or_probe_cand(
    uint64_t val,
    uint64_t meta,
    bool stream_only,
    uint16_t dest_c,
    int max_ops,
    bool d3_active,
    uint64_t* stage_val,
    uint64_t* stage_meta,
    uint32_t* stage_count,
    const uint64_t* k_ht,
    const uint64_t* d1_ht_keys,
    const uint32_t* d1_ht_vals,
    const uint64_t* bloom,
    uint64_t bloom_blocks,
    BeamHitRec* hits,
    uint32_t* hit_count) {
    if (val == 0ULL) return;
    if (stream_only) {
        probe_and_record_beam_hit(
            val, meta, dest_c, max_ops, d3_active,
            k_ht, d1_ht_keys, d1_ht_vals, bloom, bloom_blocks, hits, hit_count);
    } else {
        uint32_t pos = atomicAdd(stage_count, 1U);
        if (pos < kMaxStageCand) {
            stage_val[pos] = val;
            stage_meta[pos] = meta;
        }
    }
}

// ---------------- Module 1 Kernels ----------------

__global__ void k_build_d2_bloom(
    const uint64_t* __restrict__ d1_vals,
    int n_d1,
    const uint64_t* __restrict__ k_vals,
    const FastDiv64* __restrict__ k_fd,
    int n_k,
    uint64_t limit,
    uint64_t* __restrict__ bloom,
    uint64_t bloom_blocks) {
    uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    uint64_t total = static_cast<uint64_t>(n_d1) * static_cast<uint64_t>(n_k);
    if (tid >= total) return;

    int u_idx = static_cast<int>(tid / static_cast<uint64_t>(n_k));
    int k_idx = static_cast<int>(tid - static_cast<uint64_t>(u_idx) * static_cast<uint64_t>(n_k));
    uint64_t u = d1_vals[u_idx];
    uint64_t k = k_vals[k_idx];

    if (u <= limit - k) bloom_insert_dev(bloom, bloom_blocks, u + k);
    if (u > k) bloom_insert_dev(bloom, bloom_blocks, u - k);
    else if (k > u) bloom_insert_dev(bloom, bloom_blocks, k - u);

    uint64_t prod = 0ULL;
    if (mul_le_limit(u, k, limit, prod)) bloom_insert_dev(bloom, bloom_blocks, prod);

    uint64_t q = 0ULL;
    if (k_fd[k_idx].try_div(u, q) && q >= 1ULL && q <= limit) {
        bloom_insert_dev(bloom, bloom_blocks, q);
    }
    if (u <= k && (k % u) == 0ULL) {
        uint64_t q2 = k / u;
        if (q2 >= 1ULL && q2 <= limit) bloom_insert_dev(bloom, bloom_blocks, q2);
    }

    if (k_idx == 0) {
        if (u <= limit - u) bloom_insert_dev(bloom, bloom_blocks, u + u);
        uint64_t sq = 0ULL;
        if (mul_le_limit(u, u, limit, sq)) bloom_insert_dev(bloom, bloom_blocks, sq);
    }
}

__global__ void k_build_d3_bloom_d2k(
    const D2ParentRec* __restrict__ d2_recs,
    int n_d2,
    const uint64_t* __restrict__ d1_vals,
    const uint64_t* __restrict__ k_vals,
    const FastDiv64* __restrict__ k_fd,
    int n_k,
    uint64_t limit,
    uint64_t* __restrict__ bloom,
    uint64_t bloom_blocks) {
    uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    uint64_t total = static_cast<uint64_t>(n_d2) * static_cast<uint64_t>(n_k);
    if (tid >= total) return;

    int d2_idx = static_cast<int>(tid / static_cast<uint64_t>(n_k));
    int k_idx = static_cast<int>(tid - static_cast<uint64_t>(d2_idx) * static_cast<uint64_t>(n_k));
    uint64_t u = d2_recs[d2_idx].val;
    uint64_t k = k_vals[k_idx];

    if (u <= limit - k) bloom_insert_dev(bloom, bloom_blocks, u + k);
    if (u > k) bloom_insert_dev(bloom, bloom_blocks, u - k);
    else if (k > u) bloom_insert_dev(bloom, bloom_blocks, k - u);

    uint64_t prod = 0ULL;
    if (mul_le_limit(u, k, limit, prod)) bloom_insert_dev(bloom, bloom_blocks, prod);

    uint64_t q = 0ULL;
    if (k_fd[k_idx].try_div(u, q) && q >= 1ULL && q <= limit) {
        bloom_insert_dev(bloom, bloom_blocks, q);
    }
    if (u <= k && (k % u) == 0ULL) {
        uint64_t q2 = k / u;
        if (q2 >= 1ULL && q2 <= limit) bloom_insert_dev(bloom, bloom_blocks, q2);
    }

    if (k_idx == 0) {
        // Also insert u itself (so D2 values are inside D3 Bloom!), 2*u, u^2, and u op parent_d1!
        bloom_insert_dev(bloom, bloom_blocks, u);
        if (u <= limit - u) bloom_insert_dev(bloom, bloom_blocks, u + u);
        uint64_t sq = 0ULL;
        if (mul_le_limit(u, u, limit, sq)) bloom_insert_dev(bloom, bloom_blocks, sq);

        uint64_t p = d1_vals[d2_recs[d2_idx].d1_idx];
        if (u <= limit - p) bloom_insert_dev(bloom, bloom_blocks, u + p);
        if (u > p) bloom_insert_dev(bloom, bloom_blocks, u - p);
        else if (p > u) bloom_insert_dev(bloom, bloom_blocks, p - u);
        uint64_t up = 0ULL;
        if (mul_le_limit(u, p, limit, up)) bloom_insert_dev(bloom, bloom_blocks, up);
        if ((u % p) == 0ULL) bloom_insert_dev(bloom, bloom_blocks, u / p);
        if ((p % u) == 0ULL) bloom_insert_dev(bloom, bloom_blocks, p / u);
    }
}

__global__ void k_build_d3_bloom_d1d1(
    const uint64_t* __restrict__ d1_vals,
    const FastDiv64* __restrict__ d1_fd,
    int n_d1,
    uint64_t limit,
    uint64_t* __restrict__ bloom,
    uint64_t bloom_blocks) {
    uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    uint64_t total_pairs = static_cast<uint64_t>(n_d1) * static_cast<uint64_t>(n_d1 + 1) / 2ULL;
    if (tid >= total_pairs) return;

    // Triangular index decoding for 0 <= i <= j < n_d1
    double disc = sqrt(8.0 * static_cast<double>(tid) + 1.0);
    int j = static_cast<int>((disc - 1.0) * 0.5);
    while (static_cast<uint64_t>(j + 1) * static_cast<uint64_t>(j + 2) / 2ULL <= tid) ++j;
    while (static_cast<uint64_t>(j) * static_cast<uint64_t>(j + 1) / 2ULL > tid) --j;
    int i = static_cast<int>(tid - static_cast<uint64_t>(j) * static_cast<uint64_t>(j + 1) / 2ULL);

    uint64_t a = d1_vals[i];
    uint64_t b = d1_vals[j];  // a <= b
    if (a <= limit - b) bloom_insert_dev(bloom, bloom_blocks, a + b);
    if (b > a) bloom_insert_dev(bloom, bloom_blocks, b - a);
    uint64_t prod = 0ULL;
    if (mul_le_limit(a, b, limit, prod)) bloom_insert_dev(bloom, bloom_blocks, prod);
    uint64_t q = 0ULL;
    if (d1_fd[i].try_div(b, q) && q >= 1ULL && q <= limit) {
        bloom_insert_dev(bloom, bloom_blocks, q);
    }
}

__global__ void k_fill_d1_mod_keys(
    const uint64_t* __restrict__ d1_vals,
    int n_d1,
    const uint64_t* __restrict__ mod_vals,
    int n_mod,
    uint64_t* __restrict__ keys_out,
    uint32_t* __restrict__ vals_out) {
    uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    uint64_t total = static_cast<uint64_t>(n_mod) * static_cast<uint64_t>(n_d1);
    if (tid >= total) return;
    int seg = static_cast<int>(tid / static_cast<uint64_t>(n_d1));
    int d1_i = static_cast<int>(tid - static_cast<uint64_t>(seg) * static_cast<uint64_t>(n_d1));
    uint64_t rem = d1_vals[d1_i] % mod_vals[seg];
    keys_out[tid] = (static_cast<uint64_t>(seg) << 48) | rem;
    vals_out[tid] = static_cast<uint32_t>(d1_i);
}

__global__ void k_probe_bloom_batch(
    const uint64_t* __restrict__ queries,
    int n,
    const uint64_t* __restrict__ bloom,
    uint64_t bloom_blocks,
    uint8_t* __restrict__ out) {
    int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= n) return;
    out[i] = bloom_test_dev(bloom, bloom_blocks, queries[i]) ? 1U : 0U;
}

// ---------------- Module 2 Kernels (Backward Peel Beam) ----------------

__global__ void k_probe_beam_layer(
    const uint64_t* __restrict__ beam_val,
    const uint64_t* __restrict__ beam_meta,
    int n_states,
    uint16_t cost,
    int max_ops,
    bool d3_active,
    const uint64_t* __restrict__ k_ht,
    const uint64_t* __restrict__ d1_ht_keys,
    const uint32_t* __restrict__ d1_ht_vals,
    const uint64_t* __restrict__ bloom,
    uint64_t bloom_blocks,
    BeamHitRec* __restrict__ hits,
    uint32_t* __restrict__ hit_count) {
    int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= n_states) return;
    probe_and_record_beam_hit(
        beam_val[i], beam_meta[i], cost, max_ops, d3_active,
        k_ht, d1_ht_keys, d1_ht_vals, bloom, bloom_blocks, hits, hit_count);
}

// +1 op backward expansion: X/m, X*m, X-k, k-X, X+k (if c==0 or stream_only), X/2, isqrt(X)
__global__ void k_expand_plus1(
    const uint64_t* __restrict__ src_val,
    int n_src,
    int src_c,
    const uint64_t* __restrict__ k_vals,
    const FastDiv64* __restrict__ k_fd,
    int n_k,
    uint64_t limit,
    bool enable_exact_div,
    bool stream_only,
    uint16_t dest_c,
    int max_ops,
    bool d3_active,
    uint64_t* __restrict__ stage_val,
    uint64_t* __restrict__ stage_meta,
    uint32_t* __restrict__ stage_count,
    const uint64_t* __restrict__ k_ht,
    const uint64_t* __restrict__ d1_ht_keys,
    const uint32_t* __restrict__ d1_ht_vals,
    const uint64_t* __restrict__ bloom,
    uint64_t bloom_blocks,
    BeamHitRec* __restrict__ hits,
    uint32_t* __restrict__ hit_count) {
    uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    uint64_t total = static_cast<uint64_t>(n_src) * static_cast<uint64_t>(n_k);
    if (tid >= total) return;

    int s_idx = static_cast<int>(tid / static_cast<uint64_t>(n_k));
    int k_idx = static_cast<int>(tid - static_cast<uint64_t>(s_idx) * static_cast<uint64_t>(n_k));
    uint64_t X = src_val[s_idx];
    uint64_t k = k_vals[k_idx];

    if (k >= 2ULL) {
        uint64_t q = 0ULL;
        if (k_fd[k_idx].try_div(X, q) && q >= 1ULL) {
            emit_or_probe_cand(
                q, pack_meta(static_cast<uint32_t>(s_idx), ST_DIV_K, static_cast<uint32_t>(k_idx), 0U),
                stream_only, dest_c, max_ops, d3_active,
                stage_val, stage_meta, stage_count,
                k_ht, d1_ht_keys, d1_ht_vals, bloom, bloom_blocks, hits, hit_count);
        }
        if (enable_exact_div && X <= k_fd[k_idx].mul_lim) {
            uint64_t p = X * k;
            if (p <= limit) {
                emit_or_probe_cand(
                    p, pack_meta(static_cast<uint32_t>(s_idx), ST_MUL_K, static_cast<uint32_t>(k_idx), 0U),
                    stream_only, dest_c, max_ops, d3_active,
                    stage_val, stage_meta, stage_count,
                    k_ht, d1_ht_keys, d1_ht_vals, bloom, bloom_blocks, hits, hit_count);
            }
        }
    }

    // X - k (shrinks X)
    if (X > k) {
        uint64_t y = X - k;
        // For intermediate layers with huge fan-out, keep all X-k if src_c<=1 or stream_only, else prefer meaningful drop or small y
        if (stream_only || src_c <= 1 || y < X) {
            emit_or_probe_cand(
                y, pack_meta(static_cast<uint32_t>(s_idx), ST_SUB_K, static_cast<uint32_t>(k_idx), 0U),
                stream_only, dest_c, max_ops, d3_active,
                stage_val, stage_meta, stage_count,
                k_ht, d1_ht_keys, d1_ht_vals, bloom, bloom_blocks, hits, hit_count);
        }
    } else if (k > X && (stream_only || src_c <= 1 || (k - X) < X)) {
        emit_or_probe_cand(
            k - X, pack_meta(static_cast<uint32_t>(s_idx), ST_RSUB_K, static_cast<uint32_t>(k_idx), 0U),
            stream_only, dest_c, max_ops, d3_active,
            stage_val, stage_meta, stage_count,
            k_ht, d1_ht_keys, d1_ht_vals, bloom, bloom_blocks, hits, hit_count);
    }

    // X + k (always for stream_only or src_c == 0, unlocking forward Y - k)
    if ((stream_only || src_c == 0) && X <= limit - k) {
        emit_or_probe_cand(
            X + k, pack_meta(static_cast<uint32_t>(s_idx), ST_ADD_K, static_cast<uint32_t>(k_idx), 0U),
            stream_only, dest_c, max_ops, d3_active,
            stage_val, stage_meta, stage_count,
            k_ht, d1_ht_keys, d1_ht_vals, bloom, bloom_blocks, hits, hit_count);
    }

    // Self-ops: X/2 (forward Y+Y) and isqrt(X) (forward Y*Y)
    if (k_idx == 0) {
        if ((X & 1ULL) == 0ULL && X >= 2ULL) {
            emit_or_probe_cand(
                X >> 1, pack_meta(static_cast<uint32_t>(s_idx), ST_HALF_SQRT, 0U, 0U),
                stream_only, dest_c, max_ops, d3_active,
                stage_val, stage_meta, stage_count,
                k_ht, d1_ht_keys, d1_ht_vals, bloom, bloom_blocks, hits, hit_count);
        }
        uint64_t r = isqrt64(X);
        if (r >= 2ULL && r * r == X) {
            emit_or_probe_cand(
                r, pack_meta(static_cast<uint32_t>(s_idx), ST_HALF_SQRT, 1U, 0U),
                stream_only, dest_c, max_ops, d3_active,
                stage_val, stage_meta, stage_count,
                k_ht, d1_ht_keys, d1_ht_vals, bloom, bloom_blocks, hits, hit_count);
        }
    }
}

// +2 op backward expansion A: exact (X +- r) / m and (r - X) / m via CSR residue table mod_table_K
__global__ void k_expand_plus2_peel_k(
    const uint64_t* __restrict__ src_val,
    int n_src,
    const uint64_t* __restrict__ k_vals,
    int n_k,
    const KModEntry* __restrict__ mod_table,
    uint64_t limit,
    bool stream_only,
    uint16_t dest_c,
    int max_ops,
    bool d3_active,
    uint64_t* __restrict__ stage_val,
    uint64_t* __restrict__ stage_meta,
    uint32_t* __restrict__ stage_count,
    const uint64_t* __restrict__ k_ht,
    const uint64_t* __restrict__ d1_ht_keys,
    const uint32_t* __restrict__ d1_ht_vals,
    const uint64_t* __restrict__ bloom,
    uint64_t bloom_blocks,
    BeamHitRec* __restrict__ hits,
    uint32_t* __restrict__ hit_count) {
    uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    uint64_t total = static_cast<uint64_t>(n_src) * static_cast<uint64_t>(n_k);
    if (tid >= total) return;

    int s_idx = static_cast<int>(tid / static_cast<uint64_t>(n_k));
    int m_idx = static_cast<int>(tid - static_cast<uint64_t>(s_idx) * static_cast<uint64_t>(n_k));
    uint64_t m = k_vals[m_idx];
    if (m < 2ULL) return;
    uint64_t X = src_val[s_idx];

    const KModEntry* row = mod_table + static_cast<size_t>(m_idx) * static_cast<size_t>(n_k);
    uint64_t rem = X % m;

    // 1) (X - r) / m: need r % m == rem
    {
        int lo = 0, hi = n_k;
        while (lo < hi) {
            int mid = (lo + hi) >> 1;
            if (row[mid].rem < rem) lo = mid + 1;
            else hi = mid;
        }
        int emitted = 0;
        const int cap = (m < 16ULL && !stream_only) ? 16 : 64;
        for (int p = lo; p < n_k && row[p].rem == rem && emitted < cap; ++p) {
            uint32_t r_idx = row[p].r_idx;
            uint64_t r = k_vals[r_idx];
            if (X > r) {
                uint64_t y = (X - r) / m;
                if (y >= 1ULL) {
                    emit_or_probe_cand(
                        y, pack_meta(static_cast<uint32_t>(s_idx), ST_PEEL_SUB_K, static_cast<uint32_t>(m_idx), r_idx),
                        stream_only, dest_c, max_ops, d3_active,
                        stage_val, stage_meta, stage_count,
                        k_ht, d1_ht_keys, d1_ht_vals, bloom, bloom_blocks, hits, hit_count);
                    ++emitted;
                }
            }
        }
    }

    // 2) (X + r) / m and (r - X) / m: need r % m == neg_rem
    {
        uint64_t neg_rem = (rem == 0ULL) ? 0ULL : (m - rem);
        int lo = 0, hi = n_k;
        while (lo < hi) {
            int mid = (lo + hi) >> 1;
            if (row[mid].rem < neg_rem) lo = mid + 1;
            else hi = mid;
        }
        int emitted = 0;
        const int cap = (m < 16ULL && !stream_only) ? 16 : 64;
        for (int p = lo; p < n_k && row[p].rem == neg_rem && emitted < cap; ++p) {
            uint32_t r_idx = row[p].r_idx;
            uint64_t r = k_vals[r_idx];
            if (X <= limit - r) {
                uint64_t y = (X + r) / m;
                if (y >= 1ULL) {
                    emit_or_probe_cand(
                        y, pack_meta(static_cast<uint32_t>(s_idx), ST_PEEL_ADD_K, static_cast<uint32_t>(m_idx), r_idx),
                        stream_only, dest_c, max_ops, d3_active,
                        stage_val, stage_meta, stage_count,
                        k_ht, d1_ht_keys, d1_ht_vals, bloom, bloom_blocks, hits, hit_count);
                    ++emitted;
                }
            }
            if (r > X) {
                uint64_t y = (r - X) / m;
                if (y >= 1ULL) {
                    emit_or_probe_cand(
                        y, pack_meta(static_cast<uint32_t>(s_idx), ST_PEEL_RSUB_K, static_cast<uint32_t>(m_idx), r_idx),
                        stream_only, dest_c, max_ops, d3_active,
                        stage_val, stage_meta, stage_count,
                        k_ht, d1_ht_keys, d1_ht_vals, bloom, bloom_blocks, hits, hit_count);
                    ++emitted;
                }
            }
        }
    }
}

// +2 op backward expansion B: exact X / d1 (and X * d1 <= L when src_c == 0)
__global__ void k_expand_plus2_div_d1(
    const uint64_t* __restrict__ src_val,
    int n_src,
    int src_c,
    const uint32_t* __restrict__ d1_subset,  // nullptr => use all 0..n_sub-1
    int n_sub,
    const FastDiv64* __restrict__ d1_fd,
    uint64_t limit,
    bool enable_exact_div,
    bool enable_large_div_d1_interm,
    bool stream_only,
    uint16_t dest_c,
    int max_ops,
    bool d3_active,
    uint64_t* __restrict__ stage_val,
    uint64_t* __restrict__ stage_meta,
    uint32_t* __restrict__ stage_count,
    const uint64_t* __restrict__ k_ht,
    const uint64_t* __restrict__ d1_ht_keys,
    const uint32_t* __restrict__ d1_ht_vals,
    const uint64_t* __restrict__ bloom,
    uint64_t bloom_blocks,
    BeamHitRec* __restrict__ hits,
    uint32_t* __restrict__ hit_count) {
    uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    uint64_t total = static_cast<uint64_t>(n_src) * static_cast<uint64_t>(n_sub);
    if (tid >= total) return;

    int s_idx = static_cast<int>(tid / static_cast<uint64_t>(n_sub));
    int sub_i = static_cast<int>(tid - static_cast<uint64_t>(s_idx) * static_cast<uint64_t>(n_sub));
    uint32_t d1_idx = d1_subset ? d1_subset[sub_i] : static_cast<uint32_t>(sub_i);
    FastDiv64 fd = d1_fd[d1_idx];
    if (fd.d < 2ULL) return;
    uint64_t X = src_val[s_idx];

    uint64_t q = 0ULL;
    if (fd.try_div(X, q) && q >= 1ULL) {
        emit_or_probe_cand(
            q, pack_meta(static_cast<uint32_t>(s_idx), ST_DIV_D1, 0U, d1_idx),
            stream_only, dest_c, max_ops, d3_active,
            stage_val, stage_meta, stage_count,
            k_ht, d1_ht_keys, d1_ht_vals, bloom, bloom_blocks, hits, hit_count);
    }
    bool allow_mul_d1 = enable_exact_div && X <= fd.mul_lim &&
                        (src_c == 0 || (enable_large_div_d1_interm && src_c <= 2 && fd.d > 10ULL));
    if (allow_mul_d1) {
        uint64_t p = X * fd.d;
        if (p <= limit) {
            emit_or_probe_cand(
                p, pack_meta(static_cast<uint32_t>(s_idx), ST_MUL_D1, 0U, d1_idx),
                stream_only, dest_c, max_ops, d3_active,
                stage_val, stage_meta, stage_count,
                k_ht, d1_ht_keys, d1_ht_vals, bloom, bloom_blocks, hits, hit_count);
        }
    }
}

// +3 op backward expansion A: (X +- d1) / m and (d1 - X) / m via GPU sorted D1 residue table
__global__ void k_expand_plus3_peel_d1_mod_k(
    const uint64_t* __restrict__ src_val,
    int n_src,
    const uint64_t* __restrict__ d1_vals,
    int n_d1,
    const uint64_t* __restrict__ mod_vals,
    const uint16_t* __restrict__ mod_k_idx,
    int n_mod,
    const uint64_t* __restrict__ d1_mod_keys,
    const uint32_t* __restrict__ d1_mod_d1idx,
    uint64_t limit,
    bool stream_only,
    uint16_t dest_c,
    int max_ops,
    bool d3_active,
    uint64_t* __restrict__ stage_val,
    uint64_t* __restrict__ stage_meta,
    uint32_t* __restrict__ stage_count,
    const uint64_t* __restrict__ k_ht,
    const uint64_t* __restrict__ d1_ht_keys,
    const uint32_t* __restrict__ d1_ht_vals,
    const uint64_t* __restrict__ bloom,
    uint64_t bloom_blocks,
    BeamHitRec* __restrict__ hits,
    uint32_t* __restrict__ hit_count) {
    uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    uint64_t total = static_cast<uint64_t>(n_src) * static_cast<uint64_t>(n_mod);
    if (tid >= total) return;

    int s_idx = static_cast<int>(tid / static_cast<uint64_t>(n_mod));
    int seg = static_cast<int>(tid - static_cast<uint64_t>(s_idx) * static_cast<uint64_t>(n_mod));
    uint64_t m = mod_vals[seg];
    uint32_t m_k_idx = mod_k_idx[seg];
    uint64_t X = src_val[s_idx];

    const size_t base = static_cast<size_t>(seg) * static_cast<size_t>(n_d1);
    const uint64_t seg_hi = static_cast<uint64_t>(seg) << 48;
    const uint64_t rem = X % m;
    const int cap = stream_only ? 24 : 12;

    // 1) (X - d1) / m: d1 % m == rem
    {
        uint64_t target_key = seg_hi | rem;
        int lo = 0, hi = n_d1;
        while (lo < hi) {
            int mid = (lo + hi) >> 1;
            if (d1_mod_keys[base + mid] < target_key) lo = mid + 1;
            else hi = mid;
        }
        int emitted = 0;
        for (int p = lo; p < n_d1 && d1_mod_keys[base + p] == target_key && emitted < cap; ++p) {
            uint32_t d1i = d1_mod_d1idx[base + p];
            uint64_t d1 = d1_vals[d1i];
            if (X > d1) {
                uint64_t y = (X - d1) / m;
                if (y >= 1ULL) {
                    emit_or_probe_cand(
                        y, pack_meta(static_cast<uint32_t>(s_idx), ST_PEEL_SUB_D1, m_k_idx, d1i),
                        stream_only, dest_c, max_ops, d3_active,
                        stage_val, stage_meta, stage_count,
                        k_ht, d1_ht_keys, d1_ht_vals, bloom, bloom_blocks, hits, hit_count);
                    ++emitted;
                }
            }
        }
    }

    // 2) (X + d1) / m and (d1 - X) / m: d1 % m == neg_rem
    {
        uint64_t neg_rem = (rem == 0ULL) ? 0ULL : (m - rem);
        uint64_t target_key = seg_hi | neg_rem;
        int lo = 0, hi = n_d1;
        while (lo < hi) {
            int mid = (lo + hi) >> 1;
            if (d1_mod_keys[base + mid] < target_key) lo = mid + 1;
            else hi = mid;
        }
        int emitted = 0;
        for (int p = lo; p < n_d1 && d1_mod_keys[base + p] == target_key && emitted < cap; ++p) {
            uint32_t d1i = d1_mod_d1idx[base + p];
            uint64_t d1 = d1_vals[d1i];
            if (X <= limit - d1) {
                uint64_t y = (X + d1) / m;
                if (y >= 1ULL) {
                    emit_or_probe_cand(
                        y, pack_meta(static_cast<uint32_t>(s_idx), ST_PEEL_ADD_D1, m_k_idx, d1i),
                        stream_only, dest_c, max_ops, d3_active,
                        stage_val, stage_meta, stage_count,
                        k_ht, d1_ht_keys, d1_ht_vals, bloom, bloom_blocks, hits, hit_count);
                    ++emitted;
                }
            }
            if (d1 > X) {
                uint64_t y = (d1 - X) / m;
                if (y >= 1ULL) {
                    emit_or_probe_cand(
                        y, pack_meta(static_cast<uint32_t>(s_idx), ST_PEEL_RSUB_D1, m_k_idx, d1i),
                        stream_only, dest_c, max_ops, d3_active,
                        stage_val, stage_meta, stage_count,
                        k_ht, d1_ht_keys, d1_ht_vals, bloom, bloom_blocks, hits, hit_count);
                    ++emitted;
                }
            }
        }
    }
}

// +3 op backward expansion B (for src_c == 0, and top states of src_c == 1):
// Exact (X +- r) / d1 and (r - X) / d1 across 100% of ALL D1(K) and ALL r in K!
__global__ void k_expand_plus3_peel_k_div_d1(
    const uint64_t* __restrict__ src_val,
    int n_src,
    const uint64_t* __restrict__ k_vals,
    int n_k,
    const FastDiv64* __restrict__ d1_fd,
    int n_d1,
    uint64_t limit,
    bool stream_only,
    uint16_t dest_c,
    int max_ops,
    bool d3_active,
    uint64_t* __restrict__ stage_val,
    uint64_t* __restrict__ stage_meta,
    uint32_t* __restrict__ stage_count,
    const uint64_t* __restrict__ k_ht,
    const uint64_t* __restrict__ d1_ht_keys,
    const uint32_t* __restrict__ d1_ht_vals,
    const uint64_t* __restrict__ bloom,
    uint64_t bloom_blocks,
    BeamHitRec* __restrict__ hits,
    uint32_t* __restrict__ hit_count) {
    // 1 thread per (s_idx, d1_idx); loops over r in K (k_vals cached in L1!)
    uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    uint64_t total = static_cast<uint64_t>(n_src) * static_cast<uint64_t>(n_d1);
    if (tid >= total) return;

    int s_idx = static_cast<int>(tid / static_cast<uint64_t>(n_d1));
    uint32_t d1_idx = static_cast<uint32_t>(tid - static_cast<uint64_t>(s_idx) * static_cast<uint64_t>(n_d1));
    FastDiv64 fd = d1_fd[d1_idx];
    if (fd.d < 2ULL) return;
    uint64_t X = src_val[s_idx];

    for (int r_idx = 0; r_idx < n_k; ++r_idx) {
        uint64_t r = k_vals[r_idx];
        uint64_t q = 0ULL;
        if (X > r) {
            if (fd.try_div(X - r, q) && q >= 1ULL) {
                emit_or_probe_cand(
                    q, pack_meta(static_cast<uint32_t>(s_idx), ST_PEEL_D1_DIV, static_cast<uint32_t>(r_idx), d1_idx, 0U),
                    stream_only, dest_c, max_ops, d3_active,
                    stage_val, stage_meta, stage_count,
                    k_ht, d1_ht_keys, d1_ht_vals, bloom, bloom_blocks, hits, hit_count);
            }
        } else if (r > X) {
            if (fd.try_div(r - X, q) && q >= 1ULL) {
                emit_or_probe_cand(
                    q, pack_meta(static_cast<uint32_t>(s_idx), ST_PEEL_D1_DIV, static_cast<uint32_t>(r_idx), d1_idx, 2U),
                    stream_only, dest_c, max_ops, d3_active,
                    stage_val, stage_meta, stage_count,
                    k_ht, d1_ht_keys, d1_ht_vals, bloom, bloom_blocks, hits, hit_count);
            }
        }
        if (X <= limit - r) {
            if (fd.try_div(X + r, q) && q >= 1ULL) {
                emit_or_probe_cand(
                    q, pack_meta(static_cast<uint32_t>(s_idx), ST_PEEL_D1_DIV, static_cast<uint32_t>(r_idx), d1_idx, 1U),
                    stream_only, dest_c, max_ops, d3_active,
                    stage_val, stage_meta, stage_count,
                    k_ht, d1_ht_keys, d1_ht_vals, bloom, bloom_blocks, hits, hit_count);
            }
        }
    }
}

// Mark unique elements in sorted array
__global__ void k_mark_unique(const uint64_t* __restrict__ vals, int n, uint8_t* __restrict__ flags) {
    int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= n) return;
    flags[i] = (i == 0 || vals[i] != vals[i - 1]) ? 1U : 0U;
}

// Find bit-band boundaries in sorted unique array: band b contains values with bit_len == b (b in 0..64)
__global__ void k_find_bit_bands(const uint64_t* __restrict__ uvals, int n, int* __restrict__ band_start) {
    int b = static_cast<int>(threadIdx.x);
    if (b > 64) return;
    if (b == 0) { band_start[0] = 0; return; }
    if (b == 64) { band_start[64] = n; return; }
    uint64_t thr = 1ULL << (b - 1);
    int lo = 0, hi = n;
    while (lo < hi) {
        int mid = (lo + hi) >> 1;
        if (uvals[mid] < thr) lo = mid + 1;
        else hi = mid;
    }
    band_start[b] = lo;
}

// Copy stratified indices into final beam layer
__global__ void k_gather_beam(
    const uint64_t* __restrict__ uvals,
    const uint64_t* __restrict__ umeta,
    const int* __restrict__ sel_indices,
    int n_sel,
    uint64_t* __restrict__ out_val,
    uint64_t* __restrict__ out_meta) {
    int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= n_sel) return;
    int idx = sel_indices[i];
    out_val[i] = uvals[idx];
    out_meta[i] = umeta[idx];
}

// ---------------- Module 3 Kernels (100% Full-D2 Streaming MITM) ----------------

__device__ inline void probe_stream_pair(
    uint64_t u,
    uint64_t p,  // p == u for D2+-D2, p == u*k for D2*k+-D2
    uint16_t k_idx,
    const ShiftTarget* shifts,
    int n_shifts,
    uint64_t limit,
    const uint64_t* k_ht,
    const uint64_t* d1_ht_keys,
    const uint32_t* d1_ht_vals,
    const uint64_t* bloom,
    uint64_t bloom_blocks,
    StreamHitRec* hits,
    uint32_t* hit_count) {
    for (int s = 0; s < n_shifts; ++s) {
        uint64_t T = shifts[s].T_prime;
        // Mode 0: p + v = T -> v = T - p
        if (p < T) {
            uint64_t v = T - p;
            if (bloom_test_dev(bloom, bloom_blocks, v)) {
                uint32_t pos = atomicAdd(hit_count, 1U);
                if (pos < kMaxStreamHits) {
                    hits[pos] = StreamHitRec{u, v, k_idx, static_cast<uint16_t>(s), 0U, 2U, 0U};
                }
            } else if (k_idx != 0xFFFFU && (ht_contains_k(k_ht, v) || ht_find_d1(d1_ht_keys, d1_ht_vals, v) >= 0)) {
                uint32_t pos = atomicAdd(hit_count, 1U);
                if (pos < kMaxStreamHits) {
                    hits[pos] = StreamHitRec{u, v, k_idx, static_cast<uint16_t>(s), 0U, 1U, 0U};
                }
            }
        } else if (p > T) {
            // Mode 1: p - v = T -> v = p - T
            uint64_t v = p - T;
            if (bloom_test_dev(bloom, bloom_blocks, v)) {
                uint32_t pos = atomicAdd(hit_count, 1U);
                if (pos < kMaxStreamHits) {
                    hits[pos] = StreamHitRec{u, v, k_idx, static_cast<uint16_t>(s), 1U, 2U, 0U};
                }
            } else if (k_idx != 0xFFFFU && (ht_contains_k(k_ht, v) || ht_find_d1(d1_ht_keys, d1_ht_vals, v) >= 0)) {
                uint32_t pos = atomicAdd(hit_count, 1U);
                if (pos < kMaxStreamHits) {
                    hits[pos] = StreamHitRec{u, v, k_idx, static_cast<uint16_t>(s), 1U, 1U, 0U};
                }
            }
        }
        // Mode 2: v - p = T -> v = p + T
        if (p <= limit - T) {
            uint64_t v = p + T;
            if (bloom_test_dev(bloom, bloom_blocks, v)) {
                uint32_t pos = atomicAdd(hit_count, 1U);
                if (pos < kMaxStreamHits) {
                    hits[pos] = StreamHitRec{u, v, k_idx, static_cast<uint16_t>(s), 2U, 2U, 0U};
                }
            } else if (k_idx != 0xFFFFU && (ht_contains_k(k_ht, v) || ht_find_d1(d1_ht_keys, d1_ht_vals, v) >= 0)) {
                uint32_t pos = atomicAdd(hit_count, 1U);
                if (pos < kMaxStreamHits) {
                    hits[pos] = StreamHitRec{u, v, k_idx, static_cast<uint16_t>(s), 2U, 1U, 0U};
                }
            }
        }
    }
}

// 100% Full-D2(K) Streaming D2 +- D2 (and shifted 6-op variants)
__global__ void k_stream_d2_addsub(
    const uint64_t* __restrict__ d1_vals,
    int n_d1,
    const uint64_t* __restrict__ k_vals,
    const FastDiv64* __restrict__ k_fd,
    int n_k,
    const ShiftTarget* __restrict__ shifts,
    int n_shifts,
    uint64_t limit,
    const uint64_t* __restrict__ k_ht,
    const uint64_t* __restrict__ d1_ht_keys,
    const uint32_t* __restrict__ d1_ht_vals,
    const uint64_t* __restrict__ bloom,
    uint64_t bloom_blocks,
    StreamHitRec* __restrict__ hits,
    uint32_t* __restrict__ hit_count) {
    uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    uint64_t total = static_cast<uint64_t>(n_d1) * static_cast<uint64_t>(n_k);
    if (tid >= total) return;

    int u_idx = static_cast<int>(tid / static_cast<uint64_t>(n_k));
    int k_idx = static_cast<int>(tid - static_cast<uint64_t>(u_idx) * static_cast<uint64_t>(n_k));
    uint64_t d1 = d1_vals[u_idx];
    uint64_t k = k_vals[k_idx];

    if (d1 <= limit - k) {
        uint64_t u = d1 + k;
        probe_stream_pair(u, u, 0xFFFFU, shifts, n_shifts, limit,
                          k_ht, d1_ht_keys, d1_ht_vals, bloom, bloom_blocks, hits, hit_count);
    }
    if (d1 > k) {
        uint64_t u = d1 - k;
        probe_stream_pair(u, u, 0xFFFFU, shifts, n_shifts, limit,
                          k_ht, d1_ht_keys, d1_ht_vals, bloom, bloom_blocks, hits, hit_count);
    } else if (k > d1) {
        uint64_t u = k - d1;
        probe_stream_pair(u, u, 0xFFFFU, shifts, n_shifts, limit,
                          k_ht, d1_ht_keys, d1_ht_vals, bloom, bloom_blocks, hits, hit_count);
    }
    uint64_t prod = 0ULL;
    if (mul_le_limit(d1, k, limit, prod)) {
        probe_stream_pair(prod, prod, 0xFFFFU, shifts, n_shifts, limit,
                          k_ht, d1_ht_keys, d1_ht_vals, bloom, bloom_blocks, hits, hit_count);
    }
    uint64_t q = 0ULL;
    if (k_fd[k_idx].try_div(d1, q) && q >= 1ULL && q <= limit) {
        probe_stream_pair(q, q, 0xFFFFU, shifts, n_shifts, limit,
                          k_ht, d1_ht_keys, d1_ht_vals, bloom, bloom_blocks, hits, hit_count);
    }
    if (d1 <= k && (k % d1) == 0ULL) {
        uint64_t q2 = k / d1;
        if (q2 >= 1ULL && q2 <= limit) {
            probe_stream_pair(q2, q2, 0xFFFFU, shifts, n_shifts, limit,
                              k_ht, d1_ht_keys, d1_ht_vals, bloom, bloom_blocks, hits, hit_count);
        }
    }
    if (k_idx == 0) {
        if (d1 <= limit - d1) {
            uint64_t u = d1 + d1;
            probe_stream_pair(u, u, 0xFFFFU, shifts, n_shifts, limit,
                              k_ht, d1_ht_keys, d1_ht_vals, bloom, bloom_blocks, hits, hit_count);
        }
        uint64_t sq = 0ULL;
        if (mul_le_limit(d1, d1, limit, sq)) {
            probe_stream_pair(sq, sq, 0xFFFFU, shifts, n_shifts, limit,
                              k_ht, d1_ht_keys, d1_ht_vals, bloom, bloom_blocks, hits, hit_count);
        }
    }
}

__device__ inline int lower_bound_u64(const uint64_t* arr, int n, uint64_t target) {
    int lo = 0, hi = n;
    while (lo < hi) {
        int mid = (lo + hi) >> 1;
        if (arr[mid] < target) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}

// 5-op (D2*K +- D1), 6-op (D2*K +- D2), and 7-op shifted Range-Targeted T' = (u * k) +- v
__global__ void k_stream_d2_mulk_targeted(
    const uint64_t* __restrict__ d1_vals,
    int n_d1,
    const uint64_t* __restrict__ k_vals,
    const FastDiv64* __restrict__ k_fd,
    int n_k,
    const ShiftTarget* __restrict__ shifts,
    int n_shifts,
    int radius,
    bool probe_d2_bloom,
    uint64_t limit,
    const uint64_t* __restrict__ k_ht,
    const uint64_t* __restrict__ d1_ht_keys,
    const uint32_t* __restrict__ d1_ht_vals,
    const uint64_t* __restrict__ bloom,
    uint64_t bloom_blocks,
    StreamHitRec* __restrict__ hits,
    uint32_t* __restrict__ hit_count) {
    uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    uint64_t total = static_cast<uint64_t>(n_k) * static_cast<uint64_t>(n_k);
    if (tid >= total || n_d1 <= 0) return;

    int k_idx = static_cast<int>(tid / static_cast<uint64_t>(n_k));
    int k2_idx = static_cast<int>(tid - static_cast<uint64_t>(k_idx) * static_cast<uint64_t>(n_k));
    uint64_t k = k_vals[k_idx];
    if (k < 2ULL) return;
    uint64_t k2 = k_vals[k2_idx];
    uint64_t u_max = k_fd[k_idx].mul_lim;
    if (u_max == 0ULL) return;

    auto test_u = [&](uint64_t u, int s_idx) {
        if (u == 0ULL || u > u_max) return;
        uint64_t p = u * k;
        if (p == 0ULL || p > limit) return;
        ShiftTarget st = shifts[s_idx];
        uint64_t T = st.T_prime;
        if (p < T) {
            uint64_t v = T - p;
            if (ht_contains_k(k_ht, v) || ht_find_d1(d1_ht_keys, d1_ht_vals, v) >= 0) {
                uint32_t pos = atomicAdd(hit_count, 1U);
                if (pos < kMaxStreamHits) {
                    hits[pos] = StreamHitRec{u, v, static_cast<uint16_t>(k_idx), static_cast<uint16_t>(s_idx), 0U, 1U, 0U};
                }
            } else if (probe_d2_bloom && bloom_test_dev(bloom, bloom_blocks, v)) {
                uint32_t pos = atomicAdd(hit_count, 1U);
                if (pos < kMaxStreamHits) {
                    hits[pos] = StreamHitRec{u, v, static_cast<uint16_t>(k_idx), static_cast<uint16_t>(s_idx), 0U, 2U, 0U};
                }
            }
        } else if (p > T) {
            uint64_t v = p - T;
            if (ht_contains_k(k_ht, v) || ht_find_d1(d1_ht_keys, d1_ht_vals, v) >= 0) {
                uint32_t pos = atomicAdd(hit_count, 1U);
                if (pos < kMaxStreamHits) {
                    hits[pos] = StreamHitRec{u, v, static_cast<uint16_t>(k_idx), static_cast<uint16_t>(s_idx), 1U, 1U, 0U};
                }
            } else if (probe_d2_bloom && bloom_test_dev(bloom, bloom_blocks, v)) {
                uint32_t pos = atomicAdd(hit_count, 1U);
                if (pos < kMaxStreamHits) {
                    hits[pos] = StreamHitRec{u, v, static_cast<uint16_t>(k_idx), static_cast<uint16_t>(s_idx), 1U, 2U, 0U};
                }
            }
        }
        if (p <= limit - T) {
            uint64_t v = p + T;
            if (ht_contains_k(k_ht, v) || ht_find_d1(d1_ht_keys, d1_ht_vals, v) >= 0) {
                uint32_t pos = atomicAdd(hit_count, 1U);
                if (pos < kMaxStreamHits) {
                    hits[pos] = StreamHitRec{u, v, static_cast<uint16_t>(k_idx), static_cast<uint16_t>(s_idx), 2U, 1U, 0U};
                }
            } else if (probe_d2_bloom && bloom_test_dev(bloom, bloom_blocks, v)) {
                uint32_t pos = atomicAdd(hit_count, 1U);
                if (pos < kMaxStreamHits) {
                    hits[pos] = StreamHitRec{u, v, static_cast<uint16_t>(k_idx), static_cast<uint16_t>(s_idx), 2U, 2U, 0U};
                }
            }
        }
    };

    for (int s = 0; s < n_shifts; ++s) {
        uint64_t T = shifts[s].T_prime;
        uint64_t u_c = T / k;
        if (u_c == 0ULL) continue;

        // 1) u = d1 * k2
        if (k2 >= 2ULL) {
            uint64_t d1_t = u_c / k2;
            int pos = lower_bound_u64(d1_vals, n_d1, d1_t);
            int lo = max(0, pos - radius);
            int hi = min(n_d1 - 1, pos + radius);
            for (int i = lo; i <= hi; ++i) {
                uint64_t u = 0ULL;
                if (mul_le_limit(d1_vals[i], k2, u_max, u)) test_u(u, s);
            }
        }
        // 2) u = d1 + k2
        if (u_c > k2) {
            uint64_t d1_t = u_c - k2;
            int pos = lower_bound_u64(d1_vals, n_d1, d1_t);
            int lo = max(0, pos - radius);
            int hi = min(n_d1 - 1, pos + radius);
            for (int i = lo; i <= hi; ++i) {
                if (d1_vals[i] <= u_max - k2) test_u(d1_vals[i] + k2, s);
            }
        }
        // 3) u = d1 - k2
        if (u_c <= limit - k2) {
            uint64_t d1_t = u_c + k2;
            int pos = lower_bound_u64(d1_vals, n_d1, d1_t);
            int lo = max(0, pos - radius);
            int hi = min(n_d1 - 1, pos + radius);
            for (int i = lo; i <= hi; ++i) {
                if (d1_vals[i] > k2) test_u(d1_vals[i] - k2, s);
            }
        }
        // 4) u = k2 - d1
        if (k2 > u_c) {
            uint64_t d1_t = k2 - u_c;
            int pos = lower_bound_u64(d1_vals, n_d1, d1_t);
            int lo = max(0, pos - radius);
            int hi = min(n_d1 - 1, pos + radius);
            for (int i = lo; i <= hi; ++i) {
                if (k2 > d1_vals[i]) test_u(k2 - d1_vals[i], s);
            }
        }
        // 5) u = d1 / k2 (exact)
        if (k2 >= 2ULL && u_c <= k_fd[k2_idx].mul_lim) {
            uint64_t d1_t = u_c * k2;
            int pos = lower_bound_u64(d1_vals, n_d1, d1_t);
            int lo = max(0, pos - radius);
            int hi = min(n_d1 - 1, pos + radius);
            for (int i = lo; i <= hi; ++i) {
                uint64_t u = 0ULL;
                if (k_fd[k2_idx].try_div(d1_vals[i], u)) test_u(u, s);
            }
        }
        // Self-ops: 2*d1 and d1^2
        if (k2_idx == 0) {
            int pos2 = lower_bound_u64(d1_vals, n_d1, u_c >> 1);
            int lo2 = max(0, pos2 - radius);
            int hi2 = min(n_d1 - 1, pos2 + radius);
            for (int i = lo2; i <= hi2; ++i) {
                if (d1_vals[i] <= (u_max >> 1)) test_u(d1_vals[i] << 1, s);
            }
            uint64_t rt = isqrt64(u_c);
            int posq = lower_bound_u64(d1_vals, n_d1, rt);
            int loq = max(0, posq - radius);
            int hiq = min(n_d1 - 1, posq + radius);
            for (int i = loq; i <= hiq; ++i) {
                uint64_t u = 0ULL;
                if (mul_le_limit(d1_vals[i], d1_vals[i], u_max, u)) test_u(u, s);
            }
        }
    }
}


// ---------------- Batched Multi-Target D2 +- D3 & D2*K +- D3 Kernels ----------------

struct BatchD2D3Hit {
    uint64_t v;
    uint32_t u_idx;
    uint16_t t_idx;
    uint16_t k_idx;   // 0xFFFF for D2 +- D3
    uint8_t kind;     // 0:u+v=T, 1:u-v=T, 2:v-u=T, 3:u*k+v=T, 4:u*k-v=T, 5:(u+v)/k=T, 6:(u-v)/k=T, 7:(v-u)/k=T
    uint8_t pad[3];
};

constexpr uint32_t kMaxBatchTargets = 48U;
constexpr uint32_t kMaxBatchD2D3Hits = 8192U;
constexpr uint32_t kMaxBatchHitsPerTarget = 64U;

__device__ inline bool in_k_d1_or_bloom(
    uint64_t v,
    const uint64_t* k_ht,
    const uint64_t* d1_ht_keys,
    const uint32_t* d1_ht_vals,
    const uint64_t* bloom,
    uint64_t num_blocks) {
    if (v == 0ULL) return false;
    if (ht_contains_k(k_ht, v)) return true;
    if (ht_find_d1(d1_ht_keys, d1_ht_vals, v) >= 0) return true;
    return bloom_test_dev(bloom, num_blocks, v);
}

__device__ inline int lower_bound_d2mat(const D2ParentRec* arr, int n, uint64_t key) {
    int lo = 0, hi = n;
    while (lo < hi) {
        int mid = (lo + hi) >> 1;
        if (arr[mid].val < key) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}

__device__ inline void record_batch_d2d3_hit(
    uint64_t v,
    uint32_t u_idx,
    uint16_t t_idx,
    uint16_t k_idx,
    uint8_t kind,
    uint32_t* per_t_counts,
    BatchD2D3Hit* hits,
    uint32_t* total_count) {
    if (per_t_counts[t_idx] >= kMaxBatchHitsPerTarget) return;
    uint32_t tc = atomicAdd(&per_t_counts[t_idx], 1U);
    if (tc >= kMaxBatchHitsPerTarget) return;
    uint32_t pos = atomicAdd(total_count, 1U);
    if (pos < kMaxBatchD2D3Hits) {
        hits[pos] = BatchD2D3Hit{v, u_idx, t_idx, k_idx, kind, {0, 0, 0}};
    }
}

__global__ void k_batch_d2mat_vs_d3(
    const D2ParentRec* __restrict__ d2_mat,
    int n_d2,
    const uint64_t* __restrict__ targets,
    int n_t,
    uint64_t limit,
    const uint64_t* __restrict__ k_ht,
    const uint64_t* __restrict__ d1_ht_keys,
    const uint32_t* __restrict__ d1_ht_vals,
    const uint64_t* __restrict__ bloom,
    uint64_t num_blocks,
    uint32_t* __restrict__ per_t_counts,
    BatchD2D3Hit* __restrict__ hits,
    uint32_t* __restrict__ total_count) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= static_cast<uint32_t>(n_d2)) return;
    uint64_t u = d2_mat[tid].val;

    for (int ti = 0; ti < n_t; ++ti) {
        if (per_t_counts[ti] >= kMaxBatchHitsPerTarget) continue;
        uint64_t T = targets[ti];
        if (T > u) {
            uint64_t v = T - u;
            if (in_k_d1_or_bloom(v, k_ht, d1_ht_keys, d1_ht_vals, bloom, num_blocks)) {
                record_batch_d2d3_hit(v, tid, static_cast<uint16_t>(ti), 0xFFFFU, 0U, per_t_counts, hits, total_count);
            }
        } else if (u > T) {
            uint64_t v = u - T;
            if (in_k_d1_or_bloom(v, k_ht, d1_ht_keys, d1_ht_vals, bloom, num_blocks)) {
                record_batch_d2d3_hit(v, tid, static_cast<uint16_t>(ti), 0xFFFFU, 1U, per_t_counts, hits, total_count);
            }
        }
        if (T <= limit - u) {
            uint64_t v = T + u;
            if (in_k_d1_or_bloom(v, k_ht, d1_ht_keys, d1_ht_vals, bloom, num_blocks)) {
                record_batch_d2d3_hit(v, tid, static_cast<uint16_t>(ti), 0xFFFFU, 2U, per_t_counts, hits, total_count);
            }
        }
    }
}

__global__ void k_batch_d2mat_mulk_vs_d3(
    const D2ParentRec* __restrict__ d2_mat,
    int n_d2,
    const uint64_t* __restrict__ k_vals,
    int n_k,
    const uint64_t* __restrict__ targets,
    int n_t,
    int radius,
    uint64_t limit,
    const uint64_t* __restrict__ k_ht,
    const uint64_t* __restrict__ d1_ht_keys,
    const uint32_t* __restrict__ d1_ht_vals,
    const uint64_t* __restrict__ bloom,
    uint64_t num_blocks,
    uint32_t* __restrict__ per_t_counts,
    BatchD2D3Hit* __restrict__ hits,
    uint32_t* __restrict__ total_count) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t tot = static_cast<uint32_t>(n_t) * static_cast<uint32_t>(n_k);
    if (tid >= tot) return;
    int ti = static_cast<int>(tid / static_cast<uint32_t>(n_k));
    int ki = static_cast<int>(tid % static_cast<uint32_t>(n_k));
    if (per_t_counts[ti] >= kMaxBatchHitsPerTarget) return;

    uint64_t T = targets[ti];
    uint64_t k = k_vals[ki];
    if (k < 2ULL) return;

    // Mode A: u * k +- v = T (<= 7 ops)
    uint64_t u_c = T / k;
    int pos = lower_bound_d2mat(d2_mat, n_d2, u_c);
    int lo = max(0, pos - radius);
    int hi = min(n_d2 - 1, pos + radius);
    for (int idx = lo; idx <= hi; ++idx) {
        if (per_t_counts[ti] >= kMaxBatchHitsPerTarget) break;
        uint64_t u = d2_mat[idx].val;
        uint64_t p = 0ULL;
        if (!mul_le_limit(u, k, limit, p)) continue;
        if (T > p) {
            uint64_t v = T - p;
            if (in_k_d1_or_bloom(v, k_ht, d1_ht_keys, d1_ht_vals, bloom, num_blocks)) {
                record_batch_d2d3_hit(v, static_cast<uint32_t>(idx), static_cast<uint16_t>(ti), static_cast<uint16_t>(ki), 3U, per_t_counts, hits, total_count);
            }
        } else if (p > T) {
            uint64_t v = p - T;
            if (in_k_d1_or_bloom(v, k_ht, d1_ht_keys, d1_ht_vals, bloom, num_blocks)) {
                record_batch_d2d3_hit(v, static_cast<uint32_t>(idx), static_cast<uint16_t>(ti), static_cast<uint16_t>(ki), 4U, per_t_counts, hits, total_count);
            }
        }
    }

    // Mode B: (u +- v) / k = T <=> u +- v = T * k (<= 7 ops exact division)
    uint64_t Tk = 0ULL;
    if (mul_le_limit(T, k, limit, Tk) && per_t_counts[ti] < kMaxBatchHitsPerTarget) {
        int pos2 = lower_bound_d2mat(d2_mat, n_d2, Tk);
        int lo2 = max(0, pos2 - radius);
        int hi2 = min(n_d2 - 1, pos2 + radius);
        for (int idx = lo2; idx <= hi2; ++idx) {
            if (per_t_counts[ti] >= kMaxBatchHitsPerTarget) break;
            uint64_t u = d2_mat[idx].val;
            if (Tk > u) {
                uint64_t v = Tk - u;
                if (in_k_d1_or_bloom(v, k_ht, d1_ht_keys, d1_ht_vals, bloom, num_blocks)) {
                    record_batch_d2d3_hit(v, static_cast<uint32_t>(idx), static_cast<uint16_t>(ti), static_cast<uint16_t>(ki), 5U, per_t_counts, hits, total_count);
                }
            } else if (u > Tk) {
                uint64_t v = u - Tk;
                if (in_k_d1_or_bloom(v, k_ht, d1_ht_keys, d1_ht_vals, bloom, num_blocks)) {
                    record_batch_d2d3_hit(v, static_cast<uint32_t>(idx), static_cast<uint16_t>(ti), static_cast<uint16_t>(ki), 6U, per_t_counts, hits, total_count);
                }
            }
            if (Tk <= limit - u) {
                uint64_t v = Tk + u;
                if (in_k_d1_or_bloom(v, k_ht, d1_ht_keys, d1_ht_vals, bloom, num_blocks)) {
                    record_batch_d2d3_hit(v, static_cast<uint32_t>(idx), static_cast<uint16_t>(ti), static_cast<uint16_t>(ki), 7U, per_t_counts, hits, total_count);
                }
            }
        }
    }
}

// ---------------- v5 Unified Bloom Helper & QR Product MITM Kernels (T = u * q +- r) ----------------

constexpr uint32_t kMaxQRHits = 8192U;
constexpr uint32_t kMaxQRHitsPerTarget = 256U;

struct QRHitRec {
    uint64_t u;
    uint64_t q;
    uint64_t r;        // 0 if exact multiple T' = u * q
    uint16_t t_idx;    // shift index (single-target) or target index (batch)
    uint8_t sign;      // 0: T' = u * q + r (or u * q if r==0), 1: T' = u * q - r
    uint8_t u_cost;    // 0: K, 1: D1, 2: D2
    uint8_t q_tier;    // 0: K, 1: D1, 2: D2/D3_bloom
    uint8_t r_tier;    // 0: K or r==0, 1: D1, 2: D2/D3_bloom
    uint8_t is_over;   // v6.4: 1 only for genuine overshoot probes (u > T, q0-1, q0+2, d in {-2,+3})
    uint8_t pad;
};

__global__ void k_insert_u64_bloom(
    const uint64_t* __restrict__ vals,
    int n,
    uint64_t* __restrict__ bloom,
    uint64_t bloom_blocks) {
    int tid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (tid >= n) return;
    uint64_t v = vals[tid];
    if (v > 0ULL) bloom_insert_dev(bloom, bloom_blocks, v);
}

__device__ inline void try_record_qr_hit(
    uint64_t u,
    uint64_t q,
    uint64_t r,
    uint16_t t_idx,
    uint8_t sign,
    uint8_t u_cost,
    uint8_t extra_ops,
    uint8_t is_over,
    int max_ops,
    const uint64_t* k_ht,
    const uint64_t* d1_ht_keys,
    const uint32_t* d1_ht_vals,
    uint32_t* per_t_counts,
    QRHitRec* hits,
    uint32_t* hit_count) {
    uint8_t q_tier = ht_contains_k(k_ht, q) ? 0U
                   : (ht_find_d1(d1_ht_keys, d1_ht_vals, q) >= 0 ? 1U : 2U);
    uint8_t r_tier = (r == 0ULL || ht_contains_k(k_ht, r)) ? 0U
                   : (ht_find_d1(d1_ht_keys, d1_ht_vals, r) >= 0 ? 1U : 2U);

    int q_eff = (q == u) ? 0 : static_cast<int>(q_tier);
    int r_eff = (r == 0ULL || r == u || r == q) ? 0 : static_cast<int>(r_tier);
    int op_mul_add = (r == 0ULL) ? 1 : 2;
    int est_ops = static_cast<int>(u_cost) + q_eff + r_eff + op_mul_add + static_cast<int>(extra_ops);

    // Shared D1 parents across (u, q, r) can save at most 2 ops.
    if (est_ops > max_ops + 2) return;
    // Reserve upper half of hit buffer exclusively for unshared <= max_ops hits.
    if (est_ops > max_ops && *hit_count >= (kMaxQRHits / 2U)) return;

    if (per_t_counts != nullptr) {
        if (per_t_counts[t_idx] >= kMaxQRHitsPerTarget) return;
        uint32_t tc = atomicAdd(&per_t_counts[t_idx], 1U);
        if (tc >= kMaxQRHitsPerTarget) return;
    }
    uint32_t pos = atomicAdd(hit_count, 1U);
    if (pos < kMaxQRHits) {
        hits[pos] = QRHitRec{u, q, r, t_idx, sign, u_cost, q_tier, r_tier, is_over, 0U};
    }
}

// Kernel 1 (v5 -> v6.4): k_stream_qr_d1 — u in K U D1(K), checking q around q0 = T/u
// with v6.4 Overshoot-QR (q*u +- r up to value_limit, wider d in [-2..+3] and u > T overshoot q=2)
// via short-circuited double-Bloom probe (K U D1 U D2/D3 are all inserted in bloom!).
__global__ void k_stream_qr_d1(
    const uint64_t* __restrict__ k_vals,
    int n_k,
    const uint64_t* __restrict__ d1_vals,
    int n_d1,
    const ShiftTarget* __restrict__ targets,
    int n_targets,
    uint64_t limit,
    int max_ops,
    bool enable_overshoot_qr,
    const uint64_t* __restrict__ k_ht,
    const uint64_t* __restrict__ d1_ht_keys,
    const uint32_t* __restrict__ d1_ht_vals,
    const uint64_t* __restrict__ bloom,
    uint64_t bloom_blocks,
    uint32_t* __restrict__ per_t_counts,
    QRHitRec* __restrict__ hits,
    uint32_t* __restrict__ hit_count) {
    int tid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    int total = n_k + n_d1;
    if (tid >= total) return;

    uint64_t u = (tid < n_k) ? k_vals[tid] : d1_vals[tid - n_k];
    uint8_t u_cost = (tid < n_k) ? 0U : 1U;
    if (u < 2ULL) return;

    const int d_lo = enable_overshoot_qr ? -2 : -1;
    const int d_hi = enable_overshoot_qr ? 3 : 2;

    for (int s = 0; s < n_targets; ++s) {
        uint64_t T = targets[s].T_prime;
        if (per_t_counts != nullptr && per_t_counts[s] >= kMaxQRHitsPerTarget) continue;
        uint8_t extra_ops = targets[s].extra_ops;

        if (u > T) {
            if (!enable_overshoot_qr) continue;
            // v6.4 Overshoot-QR when u > T: check T = 2*u - r (2*u <= limit)
            uint64_t p2 = 0ULL;
            if (mul_le_limit(u, 2ULL, limit, p2) && p2 > T) {
                uint64_t r2 = p2 - T;
                if (bloom_test_dev(bloom, bloom_blocks, 2ULL) && bloom_test_dev(bloom, bloom_blocks, r2)) {
                    try_record_qr_hit(
                        u, 2ULL, r2, static_cast<uint16_t>(s), 1U, u_cost, extra_ops, 1U, max_ops,
                        k_ht, d1_ht_keys, d1_ht_vals, per_t_counts, hits, hit_count);
                }
            }
            continue;
        }

        uint64_t q0 = T / u;

        for (int d = d_lo; d <= d_hi; ++d) {
            if (d < 0 && q0 < static_cast<uint64_t>(-d + 2)) continue;
            if (d == 0 && q0 < 2ULL) continue;
            uint64_t q = (d < 0) ? (q0 - static_cast<uint64_t>(-d)) : (q0 + static_cast<uint64_t>(d));
            if (q < 2ULL) continue;

            uint64_t p = 0ULL;
            if (!mul_le_limit(u, q, limit, p)) continue;

            uint64_t r = (p <= T) ? (T - p) : (p - T);
            uint8_t sign = (p <= T) ? 0U : 1U;
            uint8_t is_over_d = (d <= -2 || d >= 3) ? 1U : 0U;

            // Short-circuit on q first (single Bloom probe covers K U D1 U D2/D3!)
            if (!bloom_test_dev(bloom, bloom_blocks, q)) continue;
            if (r > 0ULL && !bloom_test_dev(bloom, bloom_blocks, r)) continue;

            try_record_qr_hit(
                u, q, r, static_cast<uint16_t>(s), sign, u_cost, extra_ops, is_over_d, max_ops,
                k_ht, d1_ht_keys, d1_ht_vals, per_t_counts, hits, hit_count);
        }
    }
}

__device__ inline void probe_qr_u_d2(
    uint64_t u,
    const uint64_t* targets,
    int n_t,
    uint64_t limit,
    int max_ops,
    bool enable_overshoot_qr,
    const uint64_t* k_ht,
    const uint64_t* d1_ht_keys,
    const uint32_t* d1_ht_vals,
    const uint64_t* bloom,
    uint64_t bloom_blocks,
    uint32_t* per_t_counts,
    QRHitRec* hits,
    uint32_t* hit_count) {
    if (u < 2ULL) return;
    for (int ti = 0; ti < n_t; ++ti) {
        uint64_t T = targets[ti];
        if (u > T) continue;
        if (per_t_counts != nullptr && per_t_counts[ti] >= kMaxQRHitsPerTarget) continue;

        uint64_t q0 = T / u;
        uint64_t r0 = T - u * q0;
        if (q0 >= 2ULL && bloom_test_dev(bloom, bloom_blocks, q0)) {
            if (r0 == 0ULL || bloom_test_dev(bloom, bloom_blocks, r0)) {
                try_record_qr_hit(
                    u, q0, r0, static_cast<uint16_t>(ti), 0U, 2U, 0U, 0U, max_ops,
                    k_ht, d1_ht_keys, d1_ht_vals, per_t_counts, hits, hit_count);
            }
        }
        uint64_t q1 = q0 + 1ULL;
        uint64_t p1 = 0ULL;
        if (mul_le_limit(u, q1, limit, p1)) {
            uint64_t r1 = p1 - T;
            if (bloom_test_dev(bloom, bloom_blocks, q1)) {
                if (bloom_test_dev(bloom, bloom_blocks, r1)) {
                    try_record_qr_hit(
                        u, q1, r1, static_cast<uint16_t>(ti), 1U, 2U, 0U, 0U, max_ops,
                        k_ht, d1_ht_keys, d1_ht_vals, per_t_counts, hits, hit_count);
                }
            }
        }
        if (enable_overshoot_qr) {
            if (q0 >= 3ULL) {
                uint64_t qm1 = q0 - 1ULL;
                uint64_t rm1 = T - u * qm1;
                if (bloom_test_dev(bloom, bloom_blocks, qm1) && bloom_test_dev(bloom, bloom_blocks, rm1)) {
                    try_record_qr_hit(
                        u, qm1, rm1, static_cast<uint16_t>(ti), 0U, 2U, 0U, 1U, max_ops,
                        k_ht, d1_ht_keys, d1_ht_vals, per_t_counts, hits, hit_count);
                }
            }
            uint64_t q2 = q0 + 2ULL;
            uint64_t p2 = 0ULL;
            if (mul_le_limit(u, q2, limit, p2) && p2 > T) {
                uint64_t r2 = p2 - T;
                if (bloom_test_dev(bloom, bloom_blocks, q2) && bloom_test_dev(bloom, bloom_blocks, r2)) {
                    try_record_qr_hit(
                        u, q2, r2, static_cast<uint16_t>(ti), 1U, 2U, 0U, 1U, max_ops,
                        k_ht, d1_ht_keys, d1_ht_vals, per_t_counts, hits, hit_count);
                }
            }
        }
    }
}

// Kernel 2a (v5 -> v6.4): k_stream_qr_d2 — Full on-the-fly D2(K) generator (n_d1 * n_k)
__global__ void k_stream_qr_d2(
    const uint64_t* __restrict__ d1_vals,
    int n_d1,
    const uint64_t* __restrict__ k_vals,
    const FastDiv64* __restrict__ k_fd,
    int n_k,
    const uint64_t* __restrict__ targets,
    int n_t,
    uint64_t max_T,
    uint64_t limit,
    int max_ops,
    bool enable_overshoot_qr,
    const uint64_t* __restrict__ k_ht,
    const uint64_t* __restrict__ d1_ht_keys,
    const uint32_t* __restrict__ d1_ht_vals,
    const uint64_t* __restrict__ bloom,
    uint64_t bloom_blocks,
    uint32_t* __restrict__ per_t_counts,
    QRHitRec* __restrict__ hits,
    uint32_t* __restrict__ hit_count) {
    uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    uint64_t total = static_cast<uint64_t>(n_d1) * static_cast<uint64_t>(n_k);
    if (tid >= total) return;

    int u_idx = static_cast<int>(tid / static_cast<uint64_t>(n_k));
    int k_idx = static_cast<int>(tid - static_cast<uint64_t>(u_idx) * static_cast<uint64_t>(n_k));
    uint64_t d1 = d1_vals[u_idx];
    uint64_t k = k_vals[k_idx];

    if (d1 < max_T && k <= max_T - d1) {
        probe_qr_u_d2(d1 + k, targets, n_t, limit, max_ops, enable_overshoot_qr,
                      k_ht, d1_ht_keys, d1_ht_vals, bloom, bloom_blocks,
                      per_t_counts, hits, hit_count);
    }
    if (d1 > k) {
        uint64_t u = d1 - k;
        if (u >= 2ULL && u <= max_T) {
            probe_qr_u_d2(u, targets, n_t, limit, max_ops, enable_overshoot_qr,
                          k_ht, d1_ht_keys, d1_ht_vals, bloom, bloom_blocks,
                          per_t_counts, hits, hit_count);
        }
    } else if (k > d1) {
        uint64_t u = k - d1;
        if (u >= 2ULL && u <= max_T) {
            probe_qr_u_d2(u, targets, n_t, limit, max_ops, enable_overshoot_qr,
                          k_ht, d1_ht_keys, d1_ht_vals, bloom, bloom_blocks,
                          per_t_counts, hits, hit_count);
        }
    }
    uint64_t prod = 0ULL;
    if (mul_le_limit(d1, k, max_T, prod) && prod >= 2ULL) {
        probe_qr_u_d2(prod, targets, n_t, limit, max_ops, enable_overshoot_qr,
                      k_ht, d1_ht_keys, d1_ht_vals, bloom, bloom_blocks,
                      per_t_counts, hits, hit_count);
    }
    uint64_t q = 0ULL;
    if (k_fd[k_idx].try_div(d1, q) && q >= 2ULL && q <= max_T) {
        probe_qr_u_d2(q, targets, n_t, limit, max_ops, enable_overshoot_qr,
                      k_ht, d1_ht_keys, d1_ht_vals, bloom, bloom_blocks,
                      per_t_counts, hits, hit_count);
    }
    if (d1 <= k && (k % d1) == 0ULL) {
        uint64_t q2 = k / d1;
        if (q2 >= 2ULL && q2 <= max_T) {
            probe_qr_u_d2(q2, targets, n_t, limit, max_ops, enable_overshoot_qr,
                          k_ht, d1_ht_keys, d1_ht_vals, bloom, bloom_blocks,
                          per_t_counts, hits, hit_count);
        }
    }
    if (k_idx == 0) {
        if (d1 <= (max_T >> 1)) {
            probe_qr_u_d2(d1 + d1, targets, n_t, limit, max_ops, enable_overshoot_qr,
                          k_ht, d1_ht_keys, d1_ht_vals, bloom, bloom_blocks,
                          per_t_counts, hits, hit_count);
        }
        uint64_t sq = 0ULL;
        if (mul_le_limit(d1, d1, max_T, sq) && sq >= 2ULL) {
            probe_qr_u_d2(sq, targets, n_t, limit, max_ops, enable_overshoot_qr,
                          k_ht, d1_ht_keys, d1_ht_vals, bloom, bloom_blocks,
                          per_t_counts, hits, hit_count);
        }
    }
}

// Kernel 2b (v5 -> v6.4): k_stream_qr_d2_mat — Exact materialized D2(K) sweep when D3 Bloom is active (|K| <= 56)
__global__ void k_stream_qr_d2_mat(
    const D2ParentRec* __restrict__ d2_mat,
    int n_d2,
    const uint64_t* __restrict__ targets,
    int n_t,
    uint64_t max_T,
    uint64_t limit,
    int max_ops,
    bool enable_overshoot_qr,
    const uint64_t* __restrict__ k_ht,
    const uint64_t* __restrict__ d1_ht_keys,
    const uint32_t* __restrict__ d1_ht_vals,
    const uint64_t* __restrict__ bloom,
    uint64_t bloom_blocks,
    uint32_t* __restrict__ per_t_counts,
    QRHitRec* __restrict__ hits,
    uint32_t* __restrict__ hit_count) {
    int tid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (tid >= n_d2) return;
    uint64_t u = d2_mat[tid].val;
    if (u >= 2ULL && u <= max_T) {
        probe_qr_u_d2(u, targets, n_t, limit, max_ops, enable_overshoot_qr,
                      k_ht, d1_ht_keys, d1_ht_vals, bloom, bloom_blocks,
                      per_t_counts, hits, hit_count);
    }
}
}  // namespace

// ---------------- Impl Definition ----------------

struct GpuRegBeamEngine::Impl {
    // Module 1 VRAM
    uint64_t* d_bloom = nullptr;
    size_t bloom_bytes = 0;

    uint64_t* d_k_vals = nullptr;
    FastDiv64* d_k_fd = nullptr;
    uint64_t* d_k_ht = nullptr;
    KModEntry* d_k_mod_table = nullptr;

    uint64_t* d_d1_vals = nullptr;
    FastDiv64* d_d1_fd = nullptr;
    uint64_t* d_d1_ht_keys = nullptr;
    uint32_t* d_d1_ht_vals = nullptr;
    uint32_t* d_d1_subset = nullptr;

    D2ParentRec* d_d2_mat = nullptr;

    // Op 6 D1 residue table (top kMaxD1Mod moduli)
    uint64_t* d_mod_vals = nullptr;
    uint16_t* d_mod_k_idx = nullptr;
    uint64_t* d_d1_mod_keys = nullptr;
    uint32_t* d_d1_mod_d1idx = nullptr;
    int n_d1_mod = 0;
    size_t d1_mod_cap = 0;

    // Module 2 Beam VRAM
    uint64_t* d_beam_val[kMaxCostLayers]{};
    uint64_t* d_beam_meta[kMaxCostLayers]{};
    int beam_len[kMaxCostLayers]{};

    uint64_t* d_stage_val = nullptr;
    uint64_t* d_stage_meta = nullptr;
    uint64_t* d_sort_val = nullptr;
    uint64_t* d_sort_meta = nullptr;
    uint8_t* d_uniq_flags = nullptr;
    int* d_num_uniq = nullptr;
    int* d_band_start = nullptr;
    int* d_sel_idx = nullptr;
    uint32_t* d_stage_count = nullptr;

    void* d_cub_temp = nullptr;
    size_t cub_temp_bytes = 0;

    BeamHitRec* d_beam_hits = nullptr;
    uint32_t* d_beam_hit_count = nullptr;

    // Module 3 Stream VRAM
    ShiftTarget* d_shifts = nullptr;
    StreamHitRec* d_stream_hits = nullptr;
    uint32_t* d_stream_hit_count = nullptr;

    // Module 3a Batch D2-D3 Stream VRAM
    uint64_t* d_batch_targets = nullptr;
    uint32_t* d_batch_per_t = nullptr;
    BatchD2D3Hit* d_batch_hits = nullptr;
    uint32_t* d_batch_hit_count = nullptr;

    // Module 3c (v5) QR Product MITM VRAM
    ShiftTarget* d_qr_shifts = nullptr;
    uint64_t* d_qr_targets = nullptr;
    uint32_t* d_qr_per_t = nullptr;
    QRHitRec* d_qr_hits = nullptr;
    uint32_t* d_qr_hit_count = nullptr;

    // Host staging for stratified selection & trace-back
    std::vector<uint32_t> h_d1_subset;
    std::vector<uint64_t> h_beam_val[kMaxCostLayers];
    std::vector<uint64_t> h_beam_meta[kMaxCostLayers];
    bool h_beam_synced[kMaxCostLayers]{};

    void ensure_cub_temp(size_t need) {
        if (need <= cub_temp_bytes) return;
        if (d_cub_temp) cudaFree(d_cub_temp);
        size_t alloc = need + (16ULL << 20);
        cuda_check(cudaMalloc(&d_cub_temp, alloc), "cudaMalloc(d_cub_temp)");
        cub_temp_bytes = alloc;
    }
};

GpuRegBeamEngine::GpuRegBeamEngine(int gpu_id, int bloom_mb)
    : impl_(std::make_unique<Impl>()), gpu_id_(gpu_id), bloom_mb_(bloom_mb) {
    cuda_check(cudaSetDevice(gpu_id_), "cudaSetDevice");

    // 1) Allocate Blocked Bloom Filter (128-bit blocks = 16 bytes each)
    size_t bytes = static_cast<size_t>(std::max(64, bloom_mb_)) * 1024ULL * 1024ULL;
    bytes = (bytes / 16ULL) * 16ULL;
    impl_->bloom_bytes = bytes;
    bloom_blocks_ = bytes / 16ULL;
    cuda_check(cudaMalloc(&impl_->d_bloom, bytes), "cudaMalloc(d_bloom)");

    // 2) Allocate K & D1 buffers
    cuda_check(cudaMalloc(&impl_->d_k_vals, kMaxK * sizeof(uint64_t)), "d_k_vals");
    cuda_check(cudaMalloc(&impl_->d_k_fd, kMaxK * sizeof(FastDiv64)), "d_k_fd");
    cuda_check(cudaMalloc(&impl_->d_k_ht, kKHtSize * sizeof(uint64_t)), "d_k_ht");
    cuda_check(cudaMalloc(&impl_->d_k_mod_table, static_cast<size_t>(kMaxK) * kMaxK * sizeof(KModEntry)), "d_k_mod_table");

    cuda_check(cudaMalloc(&impl_->d_d1_vals, kMaxD1 * sizeof(uint64_t)), "d_d1_vals");
    cuda_check(cudaMalloc(&impl_->d_d1_fd, kMaxD1 * sizeof(FastDiv64)), "d_d1_fd");
    cuda_check(cudaMalloc(&impl_->d_d1_ht_keys, kD1HtSize * sizeof(uint64_t)), "d_d1_ht_keys");
    cuda_check(cudaMalloc(&impl_->d_d1_ht_vals, kD1HtSize * sizeof(uint32_t)), "d_d1_ht_vals");
    cuda_check(cudaMalloc(&impl_->d_d1_subset, kMaxD1 * sizeof(uint32_t)), "d_d1_subset");

    cuda_check(cudaMalloc(&impl_->d_d2_mat, kMaxD2Mat * sizeof(D2ParentRec)), "d_d2_mat");

    cuda_check(cudaMalloc(&impl_->d_mod_vals, kMaxD1Mod * sizeof(uint64_t)), "d_mod_vals");
    cuda_check(cudaMalloc(&impl_->d_mod_k_idx, kMaxD1Mod * sizeof(uint16_t)), "d_mod_k_idx");
    impl_->d1_mod_cap = static_cast<size_t>(kMaxD1Mod) * static_cast<size_t>(kMaxD1);
    cuda_check(cudaMalloc(&impl_->d_d1_mod_keys, impl_->d1_mod_cap * sizeof(uint64_t)), "d_d1_mod_keys");
    cuda_check(cudaMalloc(&impl_->d_d1_mod_d1idx, impl_->d1_mod_cap * sizeof(uint32_t)), "d_d1_mod_d1idx");

    // 3) Allocate Module 2 Beam buffers
    for (int c = 0; c < kMaxCostLayers; ++c) {
        cuda_check(cudaMalloc(&impl_->d_beam_val[c], kMaxBeamW * sizeof(uint64_t)), "d_beam_val");
        cuda_check(cudaMalloc(&impl_->d_beam_meta[c], kMaxBeamW * sizeof(uint64_t)), "d_beam_meta");
    }
    cuda_check(cudaMalloc(&impl_->d_stage_val, kMaxStageCand * sizeof(uint64_t)), "d_stage_val");
    cuda_check(cudaMalloc(&impl_->d_stage_meta, kMaxStageCand * sizeof(uint64_t)), "d_stage_meta");
    cuda_check(cudaMalloc(&impl_->d_sort_val, kMaxStageCand * sizeof(uint64_t)), "d_sort_val");
    cuda_check(cudaMalloc(&impl_->d_sort_meta, kMaxStageCand * sizeof(uint64_t)), "d_sort_meta");
    cuda_check(cudaMalloc(&impl_->d_uniq_flags, kMaxStageCand * sizeof(uint8_t)), "d_uniq_flags");
    cuda_check(cudaMalloc(&impl_->d_num_uniq, sizeof(int)), "d_num_uniq");
    cuda_check(cudaMalloc(&impl_->d_band_start, 65 * sizeof(int)), "d_band_start");
    cuda_check(cudaMalloc(&impl_->d_sel_idx, kMaxBeamW * sizeof(int)), "d_sel_idx");
    cuda_check(cudaMalloc(&impl_->d_stage_count, sizeof(uint32_t)), "d_stage_count");

    cuda_check(cudaMalloc(&impl_->d_beam_hits, kMaxBeamHits * sizeof(BeamHitRec)), "d_beam_hits");
    cuda_check(cudaMalloc(&impl_->d_beam_hit_count, sizeof(uint32_t)), "d_beam_hit_count");

    // 4) Allocate Module 3 Stream buffers
    cuda_check(cudaMalloc(&impl_->d_shifts, kMaxShiftTargets * sizeof(ShiftTarget)), "d_shifts");
    cuda_check(cudaMalloc(&impl_->d_stream_hits, kMaxStreamHits * sizeof(StreamHitRec)), "d_stream_hits");
    cuda_check(cudaMalloc(&impl_->d_stream_hit_count, sizeof(uint32_t)), "d_stream_hit_count");
    cuda_check(cudaMalloc(&impl_->d_batch_targets, kMaxBatchTargets * sizeof(uint64_t)), "d_batch_targets");
    cuda_check(cudaMalloc(&impl_->d_batch_per_t, kMaxBatchTargets * sizeof(uint32_t)), "d_batch_per_t");
    cuda_check(cudaMalloc(&impl_->d_batch_hits, kMaxBatchD2D3Hits * sizeof(BatchD2D3Hit)), "d_batch_hits");
    cuda_check(cudaMalloc(&impl_->d_batch_hit_count, sizeof(uint32_t)), "d_batch_hit_count");

    cuda_check(cudaMalloc(&impl_->d_qr_shifts, kMaxShiftTargets * sizeof(ShiftTarget)), "d_qr_shifts");
    cuda_check(cudaMalloc(&impl_->d_qr_targets, kMaxBatchTargets * sizeof(uint64_t)), "d_qr_targets");
    cuda_check(cudaMalloc(&impl_->d_qr_per_t, std::max(kMaxBatchTargets, kMaxShiftTargets) * sizeof(uint32_t)), "d_qr_per_t");
    cuda_check(cudaMalloc(&impl_->d_qr_hits, kMaxQRHits * sizeof(QRHitRec)), "d_qr_hits");
    cuda_check(cudaMalloc(&impl_->d_qr_hit_count, sizeof(uint32_t)), "d_qr_hit_count");

    // Pre-size CUB temp buffer for max sort size
    size_t need1 = 0, need2 = 0, need3 = 0;
    cub::DeviceRadixSort::SortPairs(
        nullptr, need1,
        impl_->d_stage_val, impl_->d_sort_val,
        impl_->d_stage_meta, impl_->d_sort_meta,
        static_cast<int>(kMaxStageCand));
    cub::DeviceSelect::Flagged(
        nullptr, need2,
        impl_->d_sort_val, impl_->d_uniq_flags, impl_->d_stage_val, impl_->d_num_uniq,
        static_cast<int>(kMaxStageCand));
    cub::DeviceRadixSort::SortPairs(
        nullptr, need3,
        impl_->d_stage_val, impl_->d_d1_mod_keys,
        reinterpret_cast<uint32_t*>(impl_->d_stage_meta), impl_->d_d1_mod_d1idx,
        static_cast<int>(std::min<size_t>(impl_->d1_mod_cap, kMaxStageCand)),
        0, 54);
    impl_->ensure_cub_temp(std::max({need1, need2, need3, size_t{64ULL << 20}}));
}

GpuRegBeamEngine::~GpuRegBeamEngine() {
    if (!impl_) return;
    cudaSetDevice(gpu_id_);
    auto freep = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    freep(impl_->d_bloom);
    freep(impl_->d_k_vals);
    freep(impl_->d_k_fd);
    freep(impl_->d_k_ht);
    freep(impl_->d_k_mod_table);
    freep(impl_->d_d1_vals);
    freep(impl_->d_d1_fd);
    freep(impl_->d_d1_ht_keys);
    freep(impl_->d_d1_ht_vals);
    freep(impl_->d_d1_subset);
    freep(impl_->d_d2_mat);
    freep(impl_->d_mod_vals);
    freep(impl_->d_mod_k_idx);
    freep(impl_->d_d1_mod_keys);
    freep(impl_->d_d1_mod_d1idx);
    for (int c = 0; c < kMaxCostLayers; ++c) {
        freep(impl_->d_beam_val[c]);
        freep(impl_->d_beam_meta[c]);
    }
    freep(impl_->d_stage_val);
    freep(impl_->d_stage_meta);
    freep(impl_->d_sort_val);
    freep(impl_->d_sort_meta);
    freep(impl_->d_uniq_flags);
    freep(impl_->d_num_uniq);
    freep(impl_->d_band_start);
    freep(impl_->d_sel_idx);
    freep(impl_->d_stage_count);
    freep(impl_->d_cub_temp);
    freep(impl_->d_beam_hits);
    freep(impl_->d_beam_hit_count);
    freep(impl_->d_shifts);
    freep(impl_->d_stream_hits);
    freep(impl_->d_stream_hit_count);
    freep(impl_->d_batch_targets);
    freep(impl_->d_batch_per_t);
    freep(impl_->d_batch_hits);
    freep(impl_->d_batch_hit_count);
    freep(impl_->d_qr_shifts);
    freep(impl_->d_qr_targets);
    freep(impl_->d_qr_per_t);
    freep(impl_->d_qr_hits);
    freep(impl_->d_qr_hit_count);
}

// ---------------- Module 1 Implementation ----------------

void GpuRegBeamEngine::build_index(
    const std::vector<uint64_t>& K_in,
    uint64_t value_limit,
    bool allow_d3_auto) {
    auto t0 = std::chrono::steady_clock::now();
    cuda_check(cudaSetDevice(gpu_id_), "cudaSetDevice");
    value_limit_ = value_limit;

    // 1) Deduplicate & sort K
    h_K_.clear();
    h_K_.reserve(K_in.size());
    for (uint64_t v : K_in) {
        if (v >= 1ULL && v <= value_limit) h_K_.push_back(v);
    }
    std::sort(h_K_.begin(), h_K_.end());
    h_K_.erase(std::unique(h_K_.begin(), h_K_.end()), h_K_.end());
    if (static_cast<int>(h_K_.size()) > kMaxK) {
        h_K_.resize(kMaxK);
    }
    const int n_k = static_cast<int>(h_K_.size());
    if (n_k == 0) throw std::runtime_error("build_index: empty K");

    // 2) Build exact D1(K) \ K on CPU (sorted unique + exact meta)
    struct RawD1 { uint64_t val; D1Meta meta; };
    std::vector<RawD1> raw_d1;
    raw_d1.reserve(static_cast<size_t>(n_k) * static_cast<size_t>(n_k) * 2 + 16);

    auto in_K = [&](uint64_t v) {
        return std::binary_search(h_K_.begin(), h_K_.end(), v);
    };

    // Always include 1 via K[0] / K[0] if 1 not in K
    if (!in_K(1ULL)) {
        raw_d1.push_back(RawD1{1ULL, D1Meta{0, 0, static_cast<uint8_t>(OP_DIV), {0, 0, 0}}});
    }

    std::vector<FastDiv64> h_k_fd(static_cast<size_t>(n_k));
    for (int i = 0; i < n_k; ++i) h_k_fd[i] = make_fast_div64(h_K_[i], value_limit);

    for (int i = 0; i < n_k; ++i) {
        uint64_t a = h_K_[i];
        for (int j = i; j < n_k; ++j) {
            uint64_t b = h_K_[j];  // a <= b
            if (a <= value_limit - b) {
                uint64_t v = a + b;
                if (!in_K(v)) raw_d1.push_back(RawD1{v, D1Meta{static_cast<uint16_t>(i), static_cast<uint16_t>(j), OP_ADD, {0, 0, 0}}});
            }
            if (b > a) {
                uint64_t v = b - a;
                if (!in_K(v)) raw_d1.push_back(RawD1{v, D1Meta{static_cast<uint16_t>(j), static_cast<uint16_t>(i), OP_SUB, {0, 0, 0}}});
            }
            uint64_t prod = 0ULL;
            if (mul_le_limit(a, b, value_limit, prod) && !in_K(prod)) {
                raw_d1.push_back(RawD1{prod, D1Meta{static_cast<uint16_t>(i), static_cast<uint16_t>(j), OP_MUL, {0, 0, 0}}});
            }
            if (j > i) {
                uint64_t q = 0ULL;
                if (h_k_fd[i].try_div(b, q) && q >= 1ULL && q <= value_limit && !in_K(q)) {
                    raw_d1.push_back(RawD1{q, D1Meta{static_cast<uint16_t>(j), static_cast<uint16_t>(i), OP_DIV, {0, 0, 0}}});
                }
            }
        }
    }

    std::sort(raw_d1.begin(), raw_d1.end(), [](const RawD1& x, const RawD1& y) {
        return x.val < y.val;
    });

    h_D1_.clear();
    h_D1_meta_.clear();
    h_D1_.reserve(std::min<size_t>(raw_d1.size(), kMaxD1));
    h_D1_meta_.reserve(std::min<size_t>(raw_d1.size(), kMaxD1));
    for (size_t i = 0; i < raw_d1.size(); ++i) {
        if (i == 0 || raw_d1[i].val != raw_d1[i - 1].val) {
            if (static_cast<int>(h_D1_.size()) < kMaxD1) {
                h_D1_.push_back(raw_d1[i].val);
                h_D1_meta_.push_back(raw_d1[i].meta);
            }
        }
    }
    const int n_d1 = static_cast<int>(h_D1_.size());

    h_D1_map_.reset_for_count(static_cast<size_t>(n_d1));
    for (int i = 0; i < n_d1; ++i) h_D1_map_.insert_unique(h_D1_[i], static_cast<uint32_t>(i));

    // Build CPU open-addressed hash tables for K and D1 and upload
    std::vector<uint64_t> h_k_ht(kKHtSize, 0ULL);
    for (int i = 0; i < n_k; ++i) {
        uint64_t v = h_K_[i];
        uint32_t slot = static_cast<uint32_t>(splitmix64(v)) & (kKHtSize - 1U);
        while (h_k_ht[slot] != 0ULL) slot = (slot + 1U) & (kKHtSize - 1U);
        h_k_ht[slot] = v;
    }

    std::vector<uint64_t> h_d1_ht_keys(kD1HtSize, 0ULL);
    std::vector<uint32_t> h_d1_ht_vals(kD1HtSize, 0U);
    for (int i = 0; i < n_d1; ++i) {
        uint64_t v = h_D1_[i];
        uint32_t slot = static_cast<uint32_t>(splitmix64(v)) & (kD1HtSize - 1U);
        while (h_d1_ht_keys[slot] != 0ULL) slot = (slot + 1U) & (kD1HtSize - 1U);
        h_d1_ht_keys[slot] = v;
        h_d1_ht_vals[slot] = static_cast<uint32_t>(i);
    }

    std::vector<FastDiv64> h_d1_fd(static_cast<size_t>(n_d1));
    for (int i = 0; i < n_d1; ++i) h_d1_fd[i] = make_fast_div64(h_D1_[i], value_limit);

    // Build K residue table mod_table_K[m_idx * n_k + p] sorted by (r % m)
    std::vector<KModEntry> h_mod_k(static_cast<size_t>(n_k) * static_cast<size_t>(n_k));
    for (int m_i = 0; m_i < n_k; ++m_i) {
        uint64_t m = h_K_[m_i];
        KModEntry* row = h_mod_k.data() + static_cast<size_t>(m_i) * static_cast<size_t>(n_k);
        if (m < 2ULL) {
            for (int r_i = 0; r_i < n_k; ++r_i) row[r_i] = KModEntry{0ULL, static_cast<uint32_t>(r_i), 0U};
            continue;
        }
        for (int r_i = 0; r_i < n_k; ++r_i) {
            row[r_i] = KModEntry{h_K_[r_i] % m, static_cast<uint32_t>(r_i), 0U};
        }
        std::sort(row, row + n_k, [](const KModEntry& a, const KModEntry& b) {
            if (a.rem != b.rem) return a.rem < b.rem;
            return a.r_idx < b.r_idx;
        });
    }

    // Build stratified D1 divisor subset (<= 8192) for c >= 2 Op 5
    impl_->h_d1_subset.clear();
    if (n_d1 <= 8192) {
        impl_->h_d1_subset.resize(static_cast<size_t>(n_d1));
        for (int i = 0; i < n_d1; ++i) impl_->h_d1_subset[i] = static_cast<uint32_t>(i);
    } else {
        // Half largest D1 (best bit-peel!), half evenly strided across all D1
        std::vector<uint8_t> picked(static_cast<size_t>(n_d1), 0U);
        int top_take = 4096;
        for (int i = n_d1 - top_take; i < n_d1; ++i) {
            picked[i] = 1U;
            impl_->h_d1_subset.push_back(static_cast<uint32_t>(i));
        }
        int rem_take = 4096;
        int pool = n_d1 - top_take;
        for (int s = 0; s < rem_take; ++s) {
            int idx = static_cast<int>((static_cast<uint64_t>(s) * static_cast<uint64_t>(pool)) / static_cast<uint64_t>(rem_take));
            if (!picked[idx]) {
                picked[idx] = 1U;
                impl_->h_d1_subset.push_back(static_cast<uint32_t>(idx));
            }
        }
    }

    // Select top <= kMaxD1Mod moduli m in K with 256 <= m < 2^48 for Op 6 ((X +- d1)/m)
    std::vector<uint64_t> h_mod_vals;
    std::vector<uint16_t> h_mod_k_idx;
    {
        std::vector<int> elig;
        for (int i = 0; i < n_k; ++i) {
            if (h_K_[i] >= 256ULL && h_K_[i] < (1ULL << 48)) elig.push_back(i);
        }
        if (static_cast<int>(elig.size()) <= kMaxD1Mod) {
            for (int ki : elig) {
                h_mod_vals.push_back(h_K_[ki]);
                h_mod_k_idx.push_back(static_cast<uint16_t>(ki));
            }
        } else {
            // Prefer 15..36 bit moduli (sweet spot for D1 mod m collisions + huge bit drop) + strided coverage
            std::vector<int> sweet, other;
            for (int ki : elig) {
                int bl = bit_len(h_K_[ki]);
                if (bl >= 14 && bl <= 36) sweet.push_back(ki);
                else other.push_back(ki);
            }
            auto take_strided = [&](const std::vector<int>& src, int quota) {
                if (src.empty() || quota <= 0) return;
                if (static_cast<int>(src.size()) <= quota) {
                    for (int ki : src) {
                        h_mod_vals.push_back(h_K_[ki]);
                        h_mod_k_idx.push_back(static_cast<uint16_t>(ki));
                    }
                } else {
                    for (int s = 0; s < quota; ++s) {
                        int idx = static_cast<int>((static_cast<uint64_t>(s) * src.size()) / static_cast<uint64_t>(quota));
                        int ki = src[idx];
                        h_mod_vals.push_back(h_K_[ki]);
                        h_mod_k_idx.push_back(static_cast<uint16_t>(ki));
                    }
                }
            };
            int q_sweet = std::min<int>(static_cast<int>(sweet.size()), kMaxD1Mod - 12);
            take_strided(sweet, q_sweet);
            take_strided(other, kMaxD1Mod - static_cast<int>(h_mod_vals.size()));
        }
    }
    // Cap n_d1_mod so n_d1_mod * n_d1 <= kMaxStageCand (fits in single CUB sort)
    if (n_d1 > 0) {
        int max_m_fit = static_cast<int>(kMaxStageCand / static_cast<uint32_t>(n_d1));
        if (static_cast<int>(h_mod_vals.size()) > max_m_fit) {
            h_mod_vals.resize(static_cast<size_t>(max_m_fit));
            h_mod_k_idx.resize(static_cast<size_t>(max_m_fit));
        }
    }
    impl_->n_d1_mod = static_cast<int>(h_mod_vals.size());

    // Upload K, D1, hash tables, residue tables to GPU
    cuda_check(cudaMemcpy(impl_->d_k_vals, h_K_.data(), static_cast<size_t>(n_k) * sizeof(uint64_t), cudaMemcpyHostToDevice), "H2D k_vals");
    cuda_check(cudaMemcpy(impl_->d_k_fd, h_k_fd.data(), static_cast<size_t>(n_k) * sizeof(FastDiv64), cudaMemcpyHostToDevice), "H2D k_fd");
    cuda_check(cudaMemcpy(impl_->d_k_ht, h_k_ht.data(), kKHtSize * sizeof(uint64_t), cudaMemcpyHostToDevice), "H2D k_ht");
    cuda_check(cudaMemcpy(impl_->d_k_mod_table, h_mod_k.data(), h_mod_k.size() * sizeof(KModEntry), cudaMemcpyHostToDevice), "H2D k_mod_table");

    if (n_d1 > 0) {
        cuda_check(cudaMemcpy(impl_->d_d1_vals, h_D1_.data(), static_cast<size_t>(n_d1) * sizeof(uint64_t), cudaMemcpyHostToDevice), "H2D d1_vals");
        cuda_check(cudaMemcpy(impl_->d_d1_fd, h_d1_fd.data(), static_cast<size_t>(n_d1) * sizeof(FastDiv64), cudaMemcpyHostToDevice), "H2D d1_fd");
        cuda_check(cudaMemcpy(impl_->d_d1_subset, impl_->h_d1_subset.data(), impl_->h_d1_subset.size() * sizeof(uint32_t), cudaMemcpyHostToDevice), "H2D d1_subset");
    }
    cuda_check(cudaMemcpy(impl_->d_d1_ht_keys, h_d1_ht_keys.data(), kD1HtSize * sizeof(uint64_t), cudaMemcpyHostToDevice), "H2D d1_ht_keys");
    cuda_check(cudaMemcpy(impl_->d_d1_ht_vals, h_d1_ht_vals.data(), kD1HtSize * sizeof(uint32_t), cudaMemcpyHostToDevice), "H2D d1_ht_vals");

    // Build GPU D1 residue table (Op 6) via single 54-bit CUB radix sort
    if (impl_->n_d1_mod > 0 && n_d1 > 0) {
        cuda_check(cudaMemcpy(impl_->d_mod_vals, h_mod_vals.data(), static_cast<size_t>(impl_->n_d1_mod) * sizeof(uint64_t), cudaMemcpyHostToDevice), "H2D mod_vals");
        cuda_check(cudaMemcpy(impl_->d_mod_k_idx, h_mod_k_idx.data(), static_cast<size_t>(impl_->n_d1_mod) * sizeof(uint16_t), cudaMemcpyHostToDevice), "H2D mod_k_idx");

        uint64_t tot = static_cast<uint64_t>(impl_->n_d1_mod) * static_cast<uint64_t>(n_d1);
        int blk = 256;
        int grd = static_cast<int>((tot + blk - 1) / blk);
        uint32_t* tmp_vals_in = reinterpret_cast<uint32_t*>(impl_->d_stage_meta);
        k_fill_d1_mod_keys<<<grd, blk>>>(
            impl_->d_d1_vals, n_d1, impl_->d_mod_vals, impl_->n_d1_mod,
            impl_->d_stage_val, tmp_vals_in);
        size_t need = 0;
        cub::DeviceRadixSort::SortPairs(
            nullptr, need,
            impl_->d_stage_val, impl_->d_d1_mod_keys,
            tmp_vals_in, impl_->d_d1_mod_d1idx,
            static_cast<int>(tot), 0, 54);
        impl_->ensure_cub_temp(need);
        cuda_check(cub::DeviceRadixSort::SortPairs(
            impl_->d_cub_temp, need,
            impl_->d_stage_val, impl_->d_d1_mod_keys,
            tmp_vals_in, impl_->d_d1_mod_d1idx,
            static_cast<int>(tot), 0, 54), "CUB SortPairs(d1_mod)");
    }

    // Clear 128-bit Blocked Bloom Filter
    cuda_check(cudaMemset(impl_->d_bloom, 0, impl_->bloom_bytes), "cudaMemset(d_bloom)");

    // Decide Full D3 Bloom (when |K| <= 56) vs Full D2 Bloom
    h_D2_mat_.clear();
    h_D2_map_.clear();
    d3_active_ = false;

    if (allow_d3_auto && n_k <= 56 && n_d1 > 0) {
        // Materialize exact D2(K) \ (K U D1) on CPU (<= 650k items for |K|<=56)
        std::vector<D2ParentRec> raw_d2;
        raw_d2.reserve(std::min<size_t>(static_cast<size_t>(n_d1) * static_cast<size_t>(n_k) * 3 + 16, 3000000));
        auto known = [&](uint64_t v) {
            return in_K(v) || h_D1_map_.contains(v);
        };
        for (int u_i = 0; u_i < n_d1; ++u_i) {
            uint64_t u = h_D1_[u_i];
            if (u <= value_limit - u && !known(u + u)) {
                raw_d2.push_back(D2ParentRec{u + u, static_cast<uint32_t>(u_i), 0xFFFFU, 6U, 0U});
            }
            uint64_t sq = 0ULL;
            if (mul_le_limit(u, u, value_limit, sq) && !known(sq)) {
                raw_d2.push_back(D2ParentRec{sq, static_cast<uint32_t>(u_i), 0xFFFFU, 7U, 0U});
            }
            for (int k_i = 0; k_i < n_k; ++k_i) {
                uint64_t k = h_K_[k_i];
                if (u <= value_limit - k && !known(u + k)) {
                    raw_d2.push_back(D2ParentRec{u + k, static_cast<uint32_t>(u_i), static_cast<uint16_t>(k_i), 0U, 0U});
                }
                if (u > k && !known(u - k)) {
                    raw_d2.push_back(D2ParentRec{u - k, static_cast<uint32_t>(u_i), static_cast<uint16_t>(k_i), 1U, 0U});
                } else if (k > u && !known(k - u)) {
                    raw_d2.push_back(D2ParentRec{k - u, static_cast<uint32_t>(u_i), static_cast<uint16_t>(k_i), 2U, 0U});
                }
                uint64_t p = 0ULL;
                if (mul_le_limit(u, k, value_limit, p) && !known(p)) {
                    raw_d2.push_back(D2ParentRec{p, static_cast<uint32_t>(u_i), static_cast<uint16_t>(k_i), 3U, 0U});
                }
                uint64_t q = 0ULL;
                if (h_k_fd[k_i].try_div(u, q) && q >= 1ULL && q <= value_limit && !known(q)) {
                    raw_d2.push_back(D2ParentRec{q, static_cast<uint32_t>(u_i), static_cast<uint16_t>(k_i), 4U, 0U});
                }
                if (u <= k && (k % u) == 0ULL) {
                    uint64_t q2 = k / u;
                    if (q2 >= 1ULL && q2 <= value_limit && !known(q2)) {
                        raw_d2.push_back(D2ParentRec{q2, static_cast<uint32_t>(u_i), static_cast<uint16_t>(k_i), 5U, 0U});
                    }
                }
            }
        }
        std::sort(raw_d2.begin(), raw_d2.end(), [](const D2ParentRec& a, const D2ParentRec& b) {
            return a.val < b.val;
        });
        h_D2_mat_.reserve(std::min<size_t>(raw_d2.size(), kMaxD2Mat));
        for (size_t i = 0; i < raw_d2.size(); ++i) {
            if (i == 0 || raw_d2[i].val != raw_d2[i - 1].val) {
                if (static_cast<int>(h_D2_mat_.size()) < kMaxD2Mat) {
                    h_D2_mat_.push_back(raw_d2[i]);
                }
            }
        }
        if (static_cast<int>(h_D2_mat_.size()) < kMaxD2Mat && !h_D2_mat_.empty()) {
            d3_active_ = true;
            h_D2_map_.reset_for_count(h_D2_mat_.size());
            for (size_t i = 0; i < h_D2_mat_.size(); ++i) {
                h_D2_map_.insert_unique(h_D2_mat_[i].val, static_cast<uint32_t>(i));
            }
            const int n_d2 = static_cast<int>(h_D2_mat_.size());
            cuda_check(cudaMemcpy(impl_->d_d2_mat, h_D2_mat_.data(), static_cast<size_t>(n_d2) * sizeof(D2ParentRec), cudaMemcpyHostToDevice), "H2D d2_mat");

            int blk = 256;
            uint64_t tot1 = static_cast<uint64_t>(n_d2) * static_cast<uint64_t>(n_k);
            int grd1 = static_cast<int>((tot1 + blk - 1) / blk);
            k_build_d3_bloom_d2k<<<grd1, blk>>>(
                impl_->d_d2_mat, n_d2, impl_->d_d1_vals, impl_->d_k_vals, impl_->d_k_fd,
                n_k, value_limit, impl_->d_bloom, bloom_blocks_);

            uint64_t tot2 = static_cast<uint64_t>(n_d1) * static_cast<uint64_t>(n_d1 + 1) / 2ULL;
            int grd2 = static_cast<int>((tot2 + blk - 1) / blk);
            k_build_d3_bloom_d1d1<<<grd2, blk>>>(
                impl_->d_d1_vals, impl_->d_d1_fd, n_d1, value_limit, impl_->d_bloom, bloom_blocks_);
        }
    }

    if (!d3_active_ && n_d1 > 0) {
        int blk = 256;
        uint64_t tot = static_cast<uint64_t>(n_d1) * static_cast<uint64_t>(n_k);
        int grd = static_cast<int>((tot + blk - 1) / blk);
        k_build_d2_bloom<<<grd, blk>>>(
            impl_->d_d1_vals, n_d1, impl_->d_k_vals, impl_->d_k_fd,
            n_k, value_limit, impl_->d_bloom, bloom_blocks_);
    }

    // v5: Also insert K and D1 into d_bloom (<0.1ms) so a SINGLE bloom_test_dev()
    // serves as a unified K U D1 U D2/D3 membership oracle (2x DRAM bandwidth speedup for QR-MITM!).
    {
        int blk = 256;
        if (n_k > 0) {
            int grd_k = (n_k + blk - 1) / blk;
            k_insert_u64_bloom<<<grd_k, blk>>>(impl_->d_k_vals, n_k, impl_->d_bloom, bloom_blocks_);
        }
        if (n_d1 > 0) {
            int grd_d1 = (n_d1 + blk - 1) / blk;
            k_insert_u64_bloom<<<grd_d1, blk>>>(impl_->d_d1_vals, n_d1, impl_->d_bloom, bloom_blocks_);
        }
    }

    cuda_check(cudaDeviceSynchronize(), "build_index sync");
    auto t1 = std::chrono::steady_clock::now();
    stats_.bloom_build_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
    ++stats_.bloom_builds;
}

void GpuRegBeamEngine::probe_bloom_batch(
    const std::vector<uint64_t>& queries,
    std::vector<uint8_t>& out_hits) {
    cuda_check(cudaSetDevice(gpu_id_), "cudaSetDevice");
    int n = static_cast<int>(queries.size());
    out_hits.assign(static_cast<size_t>(n), 0U);
    if (n == 0) return;

    uint64_t* dq = nullptr;
    uint8_t* dout = nullptr;
    cuda_check(cudaMalloc(&dq, static_cast<size_t>(n) * sizeof(uint64_t)), "probe dq");
    cuda_check(cudaMalloc(&dout, static_cast<size_t>(n) * sizeof(uint8_t)), "probe dout");
    cuda_check(cudaMemcpy(dq, queries.data(), static_cast<size_t>(n) * sizeof(uint64_t), cudaMemcpyHostToDevice), "H2D dq");

    int blk = 256;
    int grd = (n + blk - 1) / blk;
    k_probe_bloom_batch<<<grd, blk>>>(dq, n, impl_->d_bloom, bloom_blocks_, dout);
    cuda_check(cudaDeviceSynchronize(), "probe sync");
    cuda_check(cudaMemcpy(out_hits.data(), dout, static_cast<size_t>(n) * sizeof(uint8_t), cudaMemcpyDeviceToHost), "D2H dout");
    cudaFree(dq);
    cudaFree(dout);
}

// ---------------- Exact CPU Witness Resolvers ----------------

void GpuRegBeamEngine::append_d1_steps(uint32_t d1_idx, std::vector<StepOp>& steps) const {
    const D1Meta& m = h_D1_meta_[d1_idx];
    steps.push_back(StepOp{
        static_cast<Op>(m.op), h_K_[m.ia], h_K_[m.ib], h_D1_[d1_idx]});
}

void GpuRegBeamEngine::append_d2_mat_steps(uint32_t d2_idx, std::vector<StepOp>& steps) const {
    const D2ParentRec& r = h_D2_mat_[d2_idx];
    append_d1_steps(r.d1_idx, steps);
    uint64_t u = h_D1_[r.d1_idx];
    if (r.mode == 6U) {
        steps.push_back(StepOp{OP_ADD, u, u, r.val});
    } else if (r.mode == 7U) {
        steps.push_back(StepOp{OP_MUL, u, u, r.val});
    } else {
        uint64_t k = h_K_[r.k_idx];
        switch (r.mode) {
            case 0U: steps.push_back(StepOp{OP_ADD, u, k, r.val}); break;
            case 1U: steps.push_back(StepOp{OP_SUB, u, k, r.val}); break;
            case 2U: steps.push_back(StepOp{OP_SUB, k, u, r.val}); break;
            case 3U: steps.push_back(StepOp{OP_MUL, u, k, r.val}); break;
            case 4U: steps.push_back(StepOp{OP_DIV, u, k, r.val}); break;
            case 5U: steps.push_back(StepOp{OP_DIV, k, u, r.val}); break;
            default: break;
        }
    }
}

bool GpuRegBeamEngine::resolve_d1(uint64_t val, std::vector<StepOp>& steps) const {
    if (std::binary_search(h_K_.begin(), h_K_.end(), val)) return true;
    uint32_t idx = 0U;
    if (!h_D1_map_.find(val, idx)) return false;
    append_d1_steps(idx, steps);
    return true;
}

bool GpuRegBeamEngine::resolve_d2(uint64_t val, std::vector<StepOp>& steps) const {
    if (val == 0ULL || val > value_limit_) return false;
    if (resolve_d1(val, steps)) return true;

    // Fast O(1) lookup when D2 is already materialized (|K| <= 56)
    if (d3_active_) {
        uint32_t d2_idx = 0U;
        if (h_D2_map_.find(val, d2_idx)) {
            append_d2_mat_steps(d2_idx, steps);
            return true;
        }
        return false;
    }

    uint32_t idx = 0U;
    if ((val & 1ULL) == 0ULL && h_D1_map_.find(val >> 1, idx)) {
        append_d1_steps(idx, steps);
        steps.push_back(StepOp{OP_ADD, val >> 1, val >> 1, val});
        return true;
    }
    uint64_t rt = isqrt64(val);
    if (rt >= 1ULL && rt * rt == val && h_D1_map_.find(rt, idx)) {
        append_d1_steps(idx, steps);
        steps.push_back(StepOp{OP_MUL, rt, rt, val});
        return true;
    }

    for (uint64_t k : h_K_) {
        if (val > k) {
            if (h_D1_map_.find(val - k, idx)) {
                append_d1_steps(idx, steps);
                steps.push_back(StepOp{OP_ADD, val - k, k, val});
                return true;
            }
        } else if (k > val) {
            if (h_D1_map_.find(k - val, idx)) {
                append_d1_steps(idx, steps);
                steps.push_back(StepOp{OP_SUB, k, k - val, val});
                return true;
            }
        }
        if (val <= value_limit_ - k && h_D1_map_.find(val + k, idx)) {
            append_d1_steps(idx, steps);
            steps.push_back(StepOp{OP_SUB, val + k, k, val});
            return true;
        }
        if ((val % k) == 0ULL && h_D1_map_.find(val / k, idx)) {
            append_d1_steps(idx, steps);
            steps.push_back(StepOp{OP_MUL, val / k, k, val});
            return true;
        }
        uint64_t prod = 0ULL;
        if (mul_le_limit(val, k, value_limit_, prod) && h_D1_map_.find(prod, idx)) {
            append_d1_steps(idx, steps);
            steps.push_back(StepOp{OP_DIV, prod, k, val});
            return true;
        }
        if (val <= k && (k % val) == 0ULL && h_D1_map_.find(k / val, idx)) {
            append_d1_steps(idx, steps);
            steps.push_back(StepOp{OP_DIV, k, k / val, val});
            return true;
        }
    }
    return false;
}

bool GpuRegBeamEngine::resolve_d3(uint64_t val, std::vector<StepOp>& steps) const {
    if (val == 0ULL || val > value_limit_) return false;
    if (resolve_d2(val, steps)) return true;
    if (!d3_active_) return false;

    uint32_t idx = 0U;
    // 1) Self-ops on D2: 2*u, u^2
    if ((val & 1ULL) == 0ULL && h_D2_map_.find(val >> 1, idx)) {
        append_d2_mat_steps(idx, steps);
        steps.push_back(StepOp{OP_ADD, val >> 1, val >> 1, val});
        return true;
    }
    uint64_t rt = isqrt64(val);
    if (rt >= 1ULL && rt * rt == val && h_D2_map_.find(rt, idx)) {
        append_d2_mat_steps(idx, steps);
        steps.push_back(StepOp{OP_MUL, rt, rt, val});
        return true;
    }

    // 2) D2 op K
    for (uint64_t k : h_K_) {
        if (val > k) {
            if (h_D2_map_.find(val - k, idx)) {
                append_d2_mat_steps(idx, steps);
                steps.push_back(StepOp{OP_ADD, val - k, k, val});
                return true;
            }
        } else if (k > val) {
            if (h_D2_map_.find(k - val, idx)) {
                append_d2_mat_steps(idx, steps);
                steps.push_back(StepOp{OP_SUB, k, k - val, val});
                return true;
            }
        }
        if (val <= value_limit_ - k && h_D2_map_.find(val + k, idx)) {
            append_d2_mat_steps(idx, steps);
            steps.push_back(StepOp{OP_SUB, val + k, k, val});
            return true;
        }
        if ((val % k) == 0ULL && h_D2_map_.find(val / k, idx)) {
            append_d2_mat_steps(idx, steps);
            steps.push_back(StepOp{OP_MUL, val / k, k, val});
            return true;
        }
        uint64_t prod = 0ULL;
        if (mul_le_limit(val, k, value_limit_, prod) && h_D2_map_.find(prod, idx)) {
            append_d2_mat_steps(idx, steps);
            steps.push_back(StepOp{OP_DIV, prod, k, val});
            return true;
        }
        if (val <= k && (k % val) == 0ULL && h_D2_map_.find(k / val, idx)) {
            append_d2_mat_steps(idx, steps);
            steps.push_back(StepOp{OP_DIV, k, k / val, val});
            return true;
        }
    }

    // 3) D1 op D1
    for (size_t i = 0; i < h_D1_.size(); ++i) {
        uint64_t a = h_D1_[i];
        if (val > a) {
            if (h_D1_map_.find(val - a, idx)) {
                append_d1_steps(static_cast<uint32_t>(i), steps);
                if (idx != static_cast<uint32_t>(i)) append_d1_steps(idx, steps);
                steps.push_back(StepOp{OP_ADD, a, val - a, val});
                return true;
            }
        } else if (a > val) {
            if (h_D1_map_.find(a - val, idx)) {
                append_d1_steps(static_cast<uint32_t>(i), steps);
                if (idx != static_cast<uint32_t>(i)) append_d1_steps(idx, steps);
                steps.push_back(StepOp{OP_SUB, a, a - val, val});
                return true;
            }
        }
        if ((val % a) == 0ULL && h_D1_map_.find(val / a, idx)) {
            append_d1_steps(static_cast<uint32_t>(i), steps);
            if (idx != static_cast<uint32_t>(i)) append_d1_steps(idx, steps);
            steps.push_back(StepOp{OP_MUL, a, val / a, val});
            return true;
        }
        uint64_t prod = 0ULL;
        if (mul_le_limit(val, a, value_limit_, prod) && h_D1_map_.find(prod, idx)) {
            append_d1_steps(static_cast<uint32_t>(i), steps);
            if (idx != static_cast<uint32_t>(i)) append_d1_steps(idx, steps);
            steps.push_back(StepOp{OP_DIV, prod, a, val});
            return true;
        }
    }

    // 4) D2 op parent_D1 fallback scan
    for (size_t i = 0; i < h_D2_mat_.size(); ++i) {
        uint64_t u = h_D2_mat_[i].val;
        uint64_t p = h_D1_[h_D2_mat_[i].d1_idx];
        if (u <= value_limit_ - p && u + p == val) {
            append_d2_mat_steps(static_cast<uint32_t>(i), steps);
            steps.push_back(StepOp{OP_ADD, u, p, val});
            return true;
        }
        if (u > p && u - p == val) {
            append_d2_mat_steps(static_cast<uint32_t>(i), steps);
            steps.push_back(StepOp{OP_SUB, u, p, val});
            return true;
        }
        if (p > u && p - u == val) {
            append_d2_mat_steps(static_cast<uint32_t>(i), steps);
            steps.push_back(StepOp{OP_SUB, p, u, val});
            return true;
        }
        uint64_t prod = 0ULL;
        if (mul_le_limit(u, p, value_limit_, prod) && prod == val) {
            append_d2_mat_steps(static_cast<uint32_t>(i), steps);
            steps.push_back(StepOp{OP_MUL, u, p, val});
            return true;
        }
        if ((u % p) == 0ULL && u / p == val) {
            append_d2_mat_steps(static_cast<uint32_t>(i), steps);
            steps.push_back(StepOp{OP_DIV, u, p, val});
            return true;
        }
        if ((p % u) == 0ULL && p / u == val) {
            append_d2_mat_steps(static_cast<uint32_t>(i), steps);
            steps.push_back(StepOp{OP_DIV, p, u, val});
            return true;
        }
    }
    return false;
}

// ---------------- Module 2 Implementation (Backward Peel Beam) ----------------

void GpuRegBeamEngine::run_backward_beam(
    uint64_t target,
    int max_ops,
    const BeamConfig& cfg,
    std::vector<CandidateChain>& out_chains) {
    auto t0 = std::chrono::steady_clock::now();
    ++stats_.beam_calls;
    if (max_ops < 0 || target == 0ULL || target > value_limit_) return;

    cuda_check(cudaSetDevice(gpu_id_), "cudaSetDevice");

    const int n_k = static_cast<int>(h_K_.size());
    const int n_d1 = static_cast<int>(h_D1_.size());
    const int W = std::clamp(cfg.beam_width, 1024, kMaxBeamW);
    const int W_exp = std::clamp(cfg.expand_width, 1024, W);
    const int base_depth = d3_active_ ? 3 : 2;
    const int final_c = std::min(kMaxCostLayers - 1, std::max(0, max_ops - base_depth));

    // Quick CPU check for cost 0 (K) or 1 (D1)
    if (std::binary_search(h_K_.begin(), h_K_.end(), target)) {
        CandidateChain ch;
        ch.target = target;
        ch.net_ops = 0;
        ch.source = MOD_BEAM_K_D1;
        out_chains.push_back(std::move(ch));
        return;
    }
    if (max_ops >= 1) {
        std::vector<StepOp> st;
        if (resolve_d1(target, st)) {
            CandidateChain ch;
            ch.target = target;
            ch.steps = std::move(st);
            ch.net_ops = 1;
            ch.source = MOD_BEAM_K_D1;
            out_chains.push_back(std::move(ch));
            return;
        }
    }
    if (max_ops < 2) return;

    for (int c = 0; c < kMaxCostLayers; ++c) {
        impl_->beam_len[c] = 0;
        impl_->h_beam_synced[c] = false;
    }

    // Initialize beam[0] = {(target, ROOT)}
    uint64_t root_val = target;
    uint64_t root_meta = pack_meta(0U, ST_ROOT, 0U, 0U);
    cuda_check(cudaMemcpy(impl_->d_beam_val[0], &root_val, sizeof(uint64_t), cudaMemcpyHostToDevice), "H2D root val");
    cuda_check(cudaMemcpy(impl_->d_beam_meta[0], &root_meta, sizeof(uint64_t), cudaMemcpyHostToDevice), "H2D root meta");
    impl_->beam_len[0] = 1;
    impl_->h_beam_val[0] = {root_val};
    impl_->h_beam_meta[0] = {root_meta};
    impl_->h_beam_synced[0] = true;

    cuda_check(cudaMemset(impl_->d_beam_hit_count, 0, sizeof(uint32_t)), "zero beam hits");

    // Probe layer 0 directly
    k_probe_beam_layer<<<1, 32>>>(
        impl_->d_beam_val[0], impl_->d_beam_meta[0], 1, 0U, max_ops, d3_active_,
        impl_->d_k_ht, impl_->d_d1_ht_keys, impl_->d_d1_ht_vals,
        impl_->d_bloom, bloom_blocks_, impl_->d_beam_hits, impl_->d_beam_hit_count);

    // Helper: lazy-sync host copy of beam layer c for trace-back
    auto ensure_host_layer = [&](int c) {
        if (impl_->h_beam_synced[c]) return;
        int len = impl_->beam_len[c];
        impl_->h_beam_val[c].resize(static_cast<size_t>(len));
        impl_->h_beam_meta[c].resize(static_cast<size_t>(len));
        if (len > 0) {
            cuda_check(cudaMemcpy(impl_->h_beam_val[c].data(), impl_->d_beam_val[c],
                                  static_cast<size_t>(len) * sizeof(uint64_t), cudaMemcpyDeviceToHost), "D2H beam_val");
            cuda_check(cudaMemcpy(impl_->h_beam_meta[c].data(), impl_->d_beam_meta[c],
                                  static_cast<size_t>(len) * sizeof(uint64_t), cudaMemcpyDeviceToHost), "D2H beam_meta");
        }
        impl_->h_beam_synced[c] = true;
    };

    // Helper: reconstruct & verify all newly accumulated GPU beam hits
    int best_verified_ops = max_ops + 1;
    const int strict_cap = (cfg.strict_cap_ops >= 0) ? cfg.strict_cap_ops : max_ops;
    int strict_added = 0;
    int eq_added = 0;
    std::unordered_set<uint64_t> seen_chain_hashes;
    uint32_t processed_hits = 0;

    auto harvest_hits = [&]() {
        cuda_check(cudaDeviceSynchronize(), "beam harvest sync");
        uint32_t raw_n = 0;
        cuda_check(cudaMemcpy(&raw_n, impl_->d_beam_hit_count, sizeof(uint32_t), cudaMemcpyDeviceToHost), "D2H hit_count");
        uint32_t capped = std::min(raw_n, kMaxBeamHits);
        if (capped <= processed_hits) return;

        uint32_t delta_n = capped - processed_hits;
        stats_.beam_raw_hits += delta_n;
        std::vector<BeamHitRec> h_hits(delta_n);
        cuda_check(cudaMemcpy(h_hits.data(), impl_->d_beam_hits + processed_hits,
                              static_cast<size_t>(delta_n) * sizeof(BeamHitRec), cudaMemcpyDeviceToHost), "D2H beam_hits");
        processed_hits = capped;

        // Sort hits by estimated total cost ascending so shortest wins are reconstructed first
        std::sort(h_hits.begin(), h_hits.end(), [](const BeamHitRec& a, const BeamHitRec& b) {
            int ca = static_cast<int>(a.cost) + static_cast<int>(a.hit_kind);
            int cb = static_cast<int>(b.cost) + static_cast<int>(b.hit_kind);
            if (ca != cb) return ca < cb;
            return a.val < b.val;
        });

        for (const auto& hr : h_hits) {
            if (strict_added >= cfg.max_chains_out) break;
            int est_cost = static_cast<int>(hr.cost) + static_cast<int>(hr.hit_kind);
            if (est_cost > strict_cap && eq_added >= 16) continue;

            // 1) Resolve leaf witness on CPU (exact, 0% FP)
            std::vector<StepOp> steps;
            bool ok = false;
            if (hr.hit_kind == 0U) {
                ok = std::binary_search(h_K_.begin(), h_K_.end(), hr.val);
            } else if (hr.hit_kind == 1U) {
                ok = resolve_d1(hr.val, steps);
            } else if (hr.hit_kind == 2U) {
                ok = resolve_d2(hr.val, steps);
            } else if (hr.hit_kind == 3U) {
                ok = resolve_d3(hr.val, steps);
            }
            if (!ok) continue;

            // 2) Walk backward from (hr.cost, hr.val, hr.meta) to layer 0
            struct BwLink { uint64_t child_val; uint64_t parent_val; uint64_t meta; };
            std::vector<BwLink> bw;
            int cur_c = static_cast<int>(hr.cost);
            uint64_t cur_v = hr.val;
            uint64_t cur_m = hr.meta;
            bool trace_ok = true;

            while (cur_c > 0) {
                uint32_t pidx = 0, a = 0, b_d1 = 0;
                uint8_t st = 0, sub = 0;
                unpack_meta(cur_m, pidx, st, a, b_d1, sub);
                int d = step_delta(st);
                int pc = cur_c - d;
                if (d <= 0 || pc < 0 || pc >= kMaxCostLayers) { trace_ok = false; break; }
                ensure_host_layer(pc);
                if (static_cast<int>(pidx) >= impl_->beam_len[pc]) { trace_ok = false; break; }
                uint64_t pv = impl_->h_beam_val[pc][pidx];
                uint64_t pm = impl_->h_beam_meta[pc][pidx];
                bw.push_back(BwLink{cur_v, pv, cur_m});
                cur_c = pc;
                cur_v = pv;
                cur_m = pm;
            }
            if (!trace_ok || cur_v != target) continue;

            // 3) Emit forward ops from leaf -> target
            bool uses_div = false;
            bool fwd_ok = true;
            for (const auto& lk : bw) {
                uint32_t pidx = 0, a = 0, b_d1 = 0;
                uint8_t st = 0, sub = 0;
                unpack_meta(lk.meta, pidx, st, a, b_d1, sub);
                uint64_t Y = lk.child_val;
                uint64_t X = lk.parent_val;
                switch (st) {
                    case ST_DIV_K:
                        steps.push_back(StepOp{OP_MUL, Y, h_K_[a], X});
                        break;
                    case ST_MUL_K:
                        steps.push_back(StepOp{OP_DIV, Y, h_K_[a], X});
                        uses_div = true;
                        break;
                    case ST_SUB_K:
                        steps.push_back(StepOp{OP_ADD, Y, h_K_[a], X});
                        break;
                    case ST_RSUB_K:
                        steps.push_back(StepOp{OP_SUB, h_K_[a], Y, X});
                        break;
                    case ST_ADD_K:
                        steps.push_back(StepOp{OP_SUB, Y, h_K_[a], X});
                        break;
                    case ST_HALF_SQRT:
                        if (a == 0U) steps.push_back(StepOp{OP_ADD, Y, Y, X});
                        else steps.push_back(StepOp{OP_MUL, Y, Y, X});
                        break;
                    case ST_PEEL_SUB_K: {
                        uint64_t t = 0ULL;
                        if (!mul_le_limit(Y, h_K_[a], value_limit_, t)) { fwd_ok = false; break; }
                        steps.push_back(StepOp{OP_MUL, Y, h_K_[a], t});
                        steps.push_back(StepOp{OP_ADD, t, h_K_[b_d1], X});
                        break;
                    }
                    case ST_PEEL_ADD_K: {
                        uint64_t t = 0ULL;
                        if (!mul_le_limit(Y, h_K_[a], value_limit_, t)) { fwd_ok = false; break; }
                        steps.push_back(StepOp{OP_MUL, Y, h_K_[a], t});
                        steps.push_back(StepOp{OP_SUB, t, h_K_[b_d1], X});
                        break;
                    }
                    case ST_PEEL_RSUB_K: {
                        uint64_t t = 0ULL;
                        if (!mul_le_limit(Y, h_K_[a], value_limit_, t)) { fwd_ok = false; break; }
                        steps.push_back(StepOp{OP_MUL, Y, h_K_[a], t});
                        steps.push_back(StepOp{OP_SUB, h_K_[b_d1], t, X});
                        break;
                    }
                    case ST_DIV_D1:
                        append_d1_steps(b_d1, steps);
                        steps.push_back(StepOp{OP_MUL, Y, h_D1_[b_d1], X});
                        break;
                    case ST_MUL_D1:
                        append_d1_steps(b_d1, steps);
                        steps.push_back(StepOp{OP_DIV, Y, h_D1_[b_d1], X});
                        uses_div = true;
                        break;
                    case ST_PEEL_SUB_D1: {
                        uint64_t t = 0ULL;
                        if (!mul_le_limit(Y, h_K_[a], value_limit_, t)) { fwd_ok = false; break; }
                        append_d1_steps(b_d1, steps);
                        steps.push_back(StepOp{OP_MUL, Y, h_K_[a], t});
                        steps.push_back(StepOp{OP_ADD, t, h_D1_[b_d1], X});
                        break;
                    }
                    case ST_PEEL_ADD_D1: {
                        uint64_t t = 0ULL;
                        if (!mul_le_limit(Y, h_K_[a], value_limit_, t)) { fwd_ok = false; break; }
                        append_d1_steps(b_d1, steps);
                        steps.push_back(StepOp{OP_MUL, Y, h_K_[a], t});
                        steps.push_back(StepOp{OP_SUB, t, h_D1_[b_d1], X});
                        break;
                    }
                    case ST_PEEL_RSUB_D1: {
                        uint64_t t = 0ULL;
                        if (!mul_le_limit(Y, h_K_[a], value_limit_, t)) { fwd_ok = false; break; }
                        append_d1_steps(b_d1, steps);
                        steps.push_back(StepOp{OP_MUL, Y, h_K_[a], t});
                        steps.push_back(StepOp{OP_SUB, h_D1_[b_d1], t, X});
                        break;
                    }
                    case ST_PEEL_D1_DIV: {
                        uint64_t t = 0ULL;
                        if (!mul_le_limit(Y, h_D1_[b_d1], value_limit_, t)) { fwd_ok = false; break; }
                        append_d1_steps(b_d1, steps);
                        steps.push_back(StepOp{OP_MUL, Y, h_D1_[b_d1], t});
                        if (sub == 0U) steps.push_back(StepOp{OP_ADD, t, h_K_[a], X});
                        else if (sub == 1U) steps.push_back(StepOp{OP_SUB, t, h_K_[a], X});
                        else steps.push_back(StepOp{OP_SUB, h_K_[a], t, X});
                        break;
                    }
                    default:
                        fwd_ok = false;
                        break;
                }
                if (!fwd_ok) break;
            }
            if (!fwd_ok) continue;

            CandidateChain ch;
            ch.target = target;
            ch.steps = std::move(steps);
            ch.uses_exact_div = uses_div;
            if (uses_div) ch.source = MOD_BEAM_EXACT_DIV;
            else if (hr.hit_kind <= 1U) ch.source = MOD_BEAM_K_D1;
            else if (hr.hit_kind == 2U) ch.source = MOD_BEAM_D2;
            else ch.source = MOD_BEAM_D3;

            int net = 0;
            if (!verify_chain_against_K(ch, h_K_, value_limit_, net)) continue;
            if (net > max_ops) continue;
            ch.net_ops = net;

            // Deduplicate chains by output-value sequence hash
            uint64_t h = 0x123456789abcdef0ULL;
            for (const auto& s : ch.steps) h = splitmix64(h ^ s.out ^ (static_cast<uint64_t>(s.op) << 60));
            if (!seen_chain_hashes.insert(h).second) continue;

            if (net <= strict_cap) {
                if (strict_added >= cfg.max_chains_out) continue;
                ++strict_added;
            } else {
                if (eq_added >= 16) continue;
                ++eq_added;
            }
            ch.uses_large_div_d10 = chain_has_large_div_d10(ch);
            if (ch.uses_large_div_d10) ++stats_.beam_largediv_d10_hits;
            ++stats_.beam_verified_hits;
            if (net < best_verified_ops) best_verified_ops = net;
            out_chains.push_back(std::move(ch));
        }
    };

    harvest_hits();
    if (cfg.stop_on_strict_win && best_verified_ops <= max_ops) {
        auto t1 = std::chrono::steady_clock::now();
        stats_.beam_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
        return;
    }

    // Pull-by-dest_c expansion for dest_c = 1 .. final_c
    int eff_max_ops = max_ops;
    const int blk = 256;
    for (int dest_c = 1; dest_c <= std::min(final_c, eff_max_ops - base_depth); ++dest_c) {
        const bool stream_only = (dest_c == eff_max_ops - base_depth);
        if (!stream_only) {
            cuda_check(cudaMemset(impl_->d_stage_count, 0, sizeof(uint32_t)), "zero stage_count");
        }

        // 1) +1 ops from src_c = dest_c - 1
        {
            int src_c = dest_c - 1;
            int n_src = std::min(impl_->beam_len[src_c], stream_only ? W : W_exp);
            if (n_src > 0) {
                uint64_t tot = static_cast<uint64_t>(n_src) * static_cast<uint64_t>(n_k);
                int grd = static_cast<int>((tot + blk - 1) / blk);
                k_expand_plus1<<<grd, blk>>>(
                    impl_->d_beam_val[src_c], n_src, src_c,
                    impl_->d_k_vals, impl_->d_k_fd, n_k, value_limit_,
                    cfg.enable_exact_div, stream_only, static_cast<uint16_t>(dest_c), eff_max_ops, d3_active_,
                    impl_->d_stage_val, impl_->d_stage_meta, impl_->d_stage_count,
                    impl_->d_k_ht, impl_->d_d1_ht_keys, impl_->d_d1_ht_vals,
                    impl_->d_bloom, bloom_blocks_, impl_->d_beam_hits, impl_->d_beam_hit_count);
            }
        }

        // 2) +2 ops from src_c = dest_c - 2
        if (dest_c >= 2) {
            int src_c = dest_c - 2;
            int n_src = std::min(impl_->beam_len[src_c], stream_only ? W : W_exp);
            if (n_src > 0) {
                // 2a) (X +- r) / m via CSR residue table
                uint64_t tot = static_cast<uint64_t>(n_src) * static_cast<uint64_t>(n_k);
                int grd = static_cast<int>((tot + blk - 1) / blk);
                k_expand_plus2_peel_k<<<grd, blk>>>(
                    impl_->d_beam_val[src_c], n_src, impl_->d_k_vals, n_k,
                    impl_->d_k_mod_table, value_limit_,
                    stream_only, static_cast<uint16_t>(dest_c), eff_max_ops, d3_active_,
                    impl_->d_stage_val, impl_->d_stage_meta, impl_->d_stage_count,
                    impl_->d_k_ht, impl_->d_d1_ht_keys, impl_->d_d1_ht_vals,
                    impl_->d_bloom, bloom_blocks_, impl_->d_beam_hits, impl_->d_beam_hit_count);

                // 2b) X / d1 (100% of D1 for src_c <= 1, stratified subset for src_c >= 2)
                if (n_d1 > 0) {
                    const bool full_d1 = (src_c <= 1 && n_src <= 1024);
                    int n_sub = full_d1 ? n_d1 : std::min<int>(static_cast<int>(impl_->h_d1_subset.size()), cfg.d1_div_subset);
                    int n_src_d1 = std::min(n_src, full_d1 ? 1024 : 16384);
                    uint64_t tot_d1 = static_cast<uint64_t>(n_src_d1) * static_cast<uint64_t>(n_sub);
                    if (tot_d1 > 0ULL) {
                        int grd_d1 = static_cast<int>((tot_d1 + blk - 1) / blk);
                        k_expand_plus2_div_d1<<<grd_d1, blk>>>(
                            impl_->d_beam_val[src_c], n_src_d1, src_c,
                            full_d1 ? nullptr : impl_->d_d1_subset, n_sub,
                            impl_->d_d1_fd, value_limit_,
                            cfg.enable_exact_div, cfg.enable_large_div_d1_interm, stream_only, static_cast<uint16_t>(dest_c), eff_max_ops, d3_active_,
                            impl_->d_stage_val, impl_->d_stage_meta, impl_->d_stage_count,
                            impl_->d_k_ht, impl_->d_d1_ht_keys, impl_->d_d1_ht_vals,
                            impl_->d_bloom, bloom_blocks_, impl_->d_beam_hits, impl_->d_beam_hit_count);
                    }
                }
            }
        }

        // 3) +3 ops from src_c = dest_c - 3
        if (dest_c >= 3 && cfg.enable_d1_peel && n_d1 > 0) {
            int src_c = dest_c - 3;
            int n_src = std::min(impl_->beam_len[src_c], stream_only ? W_exp : std::min(W_exp, 16384));
            if (n_src > 0 && impl_->n_d1_mod > 0) {
                uint64_t tot = static_cast<uint64_t>(n_src) * static_cast<uint64_t>(impl_->n_d1_mod);
                int grd = static_cast<int>((tot + blk - 1) / blk);
                k_expand_plus3_peel_d1_mod_k<<<grd, blk>>>(
                    impl_->d_beam_val[src_c], n_src, impl_->d_d1_vals, n_d1,
                    impl_->d_mod_vals, impl_->d_mod_k_idx, impl_->n_d1_mod,
                    impl_->d_d1_mod_keys, impl_->d_d1_mod_d1idx, value_limit_,
                    stream_only, static_cast<uint16_t>(dest_c), eff_max_ops, d3_active_,
                    impl_->d_stage_val, impl_->d_stage_meta, impl_->d_stage_count,
                    impl_->d_k_ht, impl_->d_d1_ht_keys, impl_->d_d1_ht_vals,
                    impl_->d_bloom, bloom_blocks_, impl_->d_beam_hits, impl_->d_beam_hit_count);
            }
            // Also exact (X +- r) / d1 across 100% of ALL D1(K) for src_c == 0 (and top 32 of src_c == 1)
            if (src_c <= 1 && impl_->beam_len[src_c] > 0) {
                int n_src_r = std::min(impl_->beam_len[src_c], src_c == 0 ? 1 : 32);
                uint64_t tot = static_cast<uint64_t>(n_src_r) * static_cast<uint64_t>(n_d1);
                int grd = static_cast<int>((tot + blk - 1) / blk);
                k_expand_plus3_peel_k_div_d1<<<grd, blk>>>(
                    impl_->d_beam_val[src_c], n_src_r, impl_->d_k_vals, n_k,
                    impl_->d_d1_fd, n_d1, value_limit_,
                    stream_only, static_cast<uint16_t>(dest_c), eff_max_ops, d3_active_,
                    impl_->d_stage_val, impl_->d_stage_meta, impl_->d_stage_count,
                    impl_->d_k_ht, impl_->d_d1_ht_keys, impl_->d_d1_ht_vals,
                    impl_->d_bloom, bloom_blocks_, impl_->d_beam_hits, impl_->d_beam_hit_count);
            }
        }

        if (stream_only) {
            harvest_hits();
            break;
        }

        // Materialize intermediate layer dest_c: sort -> deduplicate -> stratified bit-band select -> probe
        uint32_t raw_cnt = 0;
        cuda_check(cudaMemcpy(&raw_cnt, impl_->d_stage_count, sizeof(uint32_t), cudaMemcpyDeviceToHost), "D2H stage_count");
        int n_cand = static_cast<int>(std::min(raw_cnt, kMaxStageCand));
        if (n_cand == 0) {
            impl_->beam_len[dest_c] = 0;
            continue;
        }

        // CUB Radix Sort by val ascending
        size_t need = 0;
        cub::DeviceRadixSort::SortPairs(
            nullptr, need,
            impl_->d_stage_val, impl_->d_sort_val,
            impl_->d_stage_meta, impl_->d_sort_meta, n_cand);
        impl_->ensure_cub_temp(need);
        cuda_check(cub::DeviceRadixSort::SortPairs(
            impl_->d_cub_temp, need,
            impl_->d_stage_val, impl_->d_sort_val,
            impl_->d_stage_meta, impl_->d_sort_meta, n_cand), "CUB SortPairs(beam)");

        // Deduplicate adjacent equal values
        int grd_u = (n_cand + blk - 1) / blk;
        k_mark_unique<<<grd_u, blk>>>(impl_->d_sort_val, n_cand, impl_->d_uniq_flags);

        size_t need_sel1 = 0, need_sel2 = 0;
        cub::DeviceSelect::Flagged(
            nullptr, need_sel1, impl_->d_sort_val, impl_->d_uniq_flags,
            impl_->d_stage_val, impl_->d_num_uniq, n_cand);
        cub::DeviceSelect::Flagged(
            nullptr, need_sel2, impl_->d_sort_meta, impl_->d_uniq_flags,
            impl_->d_stage_meta, impl_->d_num_uniq, n_cand);
        impl_->ensure_cub_temp(std::max(need_sel1, need_sel2));
        cuda_check(cub::DeviceSelect::Flagged(
            impl_->d_cub_temp, need_sel1, impl_->d_sort_val, impl_->d_uniq_flags,
            impl_->d_stage_val, impl_->d_num_uniq, n_cand), "CUB Select(val)");
        cuda_check(cub::DeviceSelect::Flagged(
            impl_->d_cub_temp, need_sel2, impl_->d_sort_meta, impl_->d_uniq_flags,
            impl_->d_stage_meta, impl_->d_num_uniq, n_cand), "CUB Select(meta)");

        int n_uniq = 0;
        cuda_check(cudaMemcpy(&n_uniq, impl_->d_num_uniq, sizeof(int), cudaMemcpyDeviceToHost), "D2H n_uniq");

        int n_keep = 0;
        if (n_uniq <= W) {
            n_keep = n_uniq;
            if (n_keep > 0) {
                cuda_check(cudaMemcpy(impl_->d_beam_val[dest_c], impl_->d_stage_val,
                                      static_cast<size_t>(n_keep) * sizeof(uint64_t), cudaMemcpyDeviceToDevice), "D2D beam val");
                cuda_check(cudaMemcpy(impl_->d_beam_meta[dest_c], impl_->d_stage_meta,
                                      static_cast<size_t>(n_keep) * sizeof(uint64_t), cudaMemcpyDeviceToDevice), "D2D beam meta");
            }
        } else {
            // Stratified bit-band selection: smallest W/2 globally + remaining W/2 across higher bit bands!
            k_find_bit_bands<<<1, 65>>>(impl_->d_stage_val, n_uniq, impl_->d_band_start);
            int h_bands[65];
            cuda_check(cudaMemcpy(h_bands, impl_->d_band_start, 65 * sizeof(int), cudaMemcpyDeviceToHost), "D2H bands");

            std::vector<int> sel;
            sel.reserve(static_cast<size_t>(W));
            int small_take = W / 2;
            for (int i = 0; i < small_take; ++i) sel.push_back(i);

            // Identify non-empty bands beyond index small_take
            struct BandSpan { int lo; int hi; };
            std::vector<BandSpan> rem_bands;
            for (int b = 1; b <= 63; ++b) {
                int lo = std::max(h_bands[b], small_take);
                int hi = h_bands[b + 1];
                if (hi > lo) rem_bands.push_back(BandSpan{lo, hi});
            }
            int budget = W - small_take;
            // Water-filling allocation across non-empty higher bit-bands
            std::vector<int> alloc(rem_bands.size(), 0);
            int remaining_bands = static_cast<int>(rem_bands.size());
            while (budget > 0 && remaining_bands > 0) {
                int share = std::max(1, budget / remaining_bands);
                int newly_exhausted = 0;
                for (size_t bi = 0; bi < rem_bands.size() && budget > 0; ++bi) {
                    int avail = (rem_bands[bi].hi - rem_bands[bi].lo) - alloc[bi];
                    if (avail <= 0) continue;
                    int take = std::min({avail, share, budget});
                    alloc[bi] += take;
                    budget -= take;
                    if (take == avail) ++newly_exhausted;
                }
                remaining_bands -= newly_exhausted;
                if (newly_exhausted == 0 && budget < remaining_bands) {
                    // Distribute leftover 1 each
                    for (size_t bi = 0; bi < rem_bands.size() && budget > 0; ++bi) {
                        int avail = (rem_bands[bi].hi - rem_bands[bi].lo) - alloc[bi];
                        if (avail > 0) { ++alloc[bi]; --budget; }
                    }
                    break;
                }
            }
            for (size_t bi = 0; bi < rem_bands.size(); ++bi) {
                int take = alloc[bi];
                if (take <= 0) continue;
                int lo = rem_bands[bi].lo;
                int len = rem_bands[bi].hi - lo;
                if (take >= len) {
                    for (int i = lo; i < rem_bands[bi].hi; ++i) sel.push_back(i);
                } else {
                    // Take smallest half + evenly strided half within this bit band
                    int half = take / 2;
                    for (int i = 0; i < half; ++i) sel.push_back(lo + i);
                    int rest = take - half;
                    int pool_lo = lo + half;
                    int pool_len = len - half;
                    for (int s = 0; s < rest; ++s) {
                        int off = static_cast<int>((static_cast<uint64_t>(s) * static_cast<uint64_t>(pool_len)) / static_cast<uint64_t>(rest));
                        sel.push_back(pool_lo + off);
                    }
                }
            }
            n_keep = static_cast<int>(sel.size());
            cuda_check(cudaMemcpy(impl_->d_sel_idx, sel.data(), static_cast<size_t>(n_keep) * sizeof(int), cudaMemcpyHostToDevice), "H2D sel_idx");
            int grd_g = (n_keep + blk - 1) / blk;
            k_gather_beam<<<grd_g, blk>>>(
                impl_->d_stage_val, impl_->d_stage_meta, impl_->d_sel_idx, n_keep,
                impl_->d_beam_val[dest_c], impl_->d_beam_meta[dest_c]);
        }

        impl_->beam_len[dest_c] = n_keep;
        impl_->h_beam_synced[dest_c] = false;

        // Probe ALL kept states in beam[dest_c]
        if (n_keep > 0) {
            int grd_p = (n_keep + blk - 1) / blk;
            k_probe_beam_layer<<<grd_p, blk>>>(
                impl_->d_beam_val[dest_c], impl_->d_beam_meta[dest_c], n_keep,
                static_cast<uint16_t>(dest_c), eff_max_ops, d3_active_,
                impl_->d_k_ht, impl_->d_d1_ht_keys, impl_->d_d1_ht_vals,
                impl_->d_bloom, bloom_blocks_, impl_->d_beam_hits, impl_->d_beam_hit_count);
            harvest_hits();
            if (cfg.stop_on_strict_win && best_verified_ops <= max_ops) break;
            if (best_verified_ops <= strict_cap && best_verified_ops < eff_max_ops && strict_added >= 8) {
                eff_max_ops = best_verified_ops;
            }
        }
    }

    auto t1 = std::chrono::steady_clock::now();
    stats_.beam_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
}

// ---------------- Module 3 Implementation (100% Full-D2 Streaming MITM) ----------------

void GpuRegBeamEngine::run_full_d2_stream(
    uint64_t target,
    int max_ops,
    const StreamConfig& cfg,
    std::vector<CandidateChain>& out_chains) {
    if (max_ops < 3 || h_D1_.empty() || target == 0ULL || target > value_limit_) return;
    auto t0 = std::chrono::steady_clock::now();
    ++stats_.stream_calls;
    cuda_check(cudaSetDevice(gpu_id_), "cudaSetDevice");

    const int n_k = static_cast<int>(h_K_.size());
    const int n_d1 = static_cast<int>(h_D1_.size());
    const int blk = 256;

    // Build shifted targets list: index 0 is always raw T (0 extra ops)
    const int max_sh = std::min<int>(cfg.max_shift_targets, static_cast<int>(kMaxShiftTargets));
    std::vector<ShiftTarget> h_shifts;
    h_shifts.push_back(ShiftTarget{target, 0ULL, 0U, 0U, 0U, 0U});

    if (max_ops >= 6 && (cfg.enable_d2_shift || cfg.enable_7op_mulk)) {
        // 1) Exact divisors T / k (forward *k), capped at 4 slots
        int div_added = 0;
        for (int i = n_k - 1; i >= 0 && div_added < 4 && static_cast<int>(h_shifts.size()) < max_sh; --i) {
            uint64_t k = h_K_[i];
            if (k >= 2ULL && (target % k) == 0ULL) {
                h_shifts.push_back(ShiftTarget{target / k, k, 0U, static_cast<uint16_t>(i), 1U, 1U});
                ++div_added;
            }
        }
        // 2a) Small exact-division lifts T * k <= value_limit for 2 <= k <= 10 (up to 5 slots)
        int small_mul_added = 0;
        for (int i = 0; i < n_k && small_mul_added < 5 && static_cast<int>(h_shifts.size()) < max_sh; ++i) {
            uint64_t k = h_K_[i];
            if (k < 2ULL || k > 10ULL) continue;
            uint64_t prod = 0ULL;
            if (mul_le_limit(target, k, value_limit_, prod)) {
                h_shifts.push_back(ShiftTarget{prod, k, 0U, static_cast<uint16_t>(i), 2U, 1U});
                ++small_mul_added;
            }
        }
        // 2b) v4 Upgrade 1: Dedicated LargeDiv d > 10 exact-division lifts from K (strided across all bit scales)
        if (cfg.enable_large_div_d10 && cfg.max_large_div_k > 0) {
            std::vector<int> large_k_idx;
            for (int i = 0; i < n_k; ++i) {
                uint64_t k = h_K_[i];
                uint64_t prod = 0ULL;
                if (k > 10ULL && mul_le_limit(target, k, value_limit_, prod)) {
                    large_k_idx.push_back(i);
                }
            }
            int quota = std::min<int>(cfg.max_large_div_k, max_sh - static_cast<int>(h_shifts.size()));
            if (quota > 0 && !large_k_idx.empty()) {
                int m = static_cast<int>(large_k_idx.size());
                if (m <= quota) {
                    for (int ki : large_k_idx) {
                        uint64_t k = h_K_[ki];
                        h_shifts.push_back(ShiftTarget{target * k, k, 0U, static_cast<uint16_t>(ki), 2U, 1U});
                    }
                } else {
                    // Half contiguous smallest k > 10 (dense medium divisors), half strided across large scales!
                    int first_half = std::min(m, std::max(1, quota / 2));
                    for (int s = 0; s < first_half; ++s) {
                        int ki = large_k_idx[s];
                        uint64_t k = h_K_[ki];
                        h_shifts.push_back(ShiftTarget{target * k, k, 0U, static_cast<uint16_t>(ki), 2U, 1U});
                    }
                    int rem_q = quota - first_half;
                    int rem_m = m - first_half;
                    for (int s = 0; s < rem_q && rem_m > 0; ++s) {
                        int off = (rem_q == 1)
                                ? (rem_m - 1)
                                : static_cast<int>((static_cast<uint64_t>(s) * static_cast<uint64_t>(rem_m - 1)) /
                                                   static_cast<uint64_t>(rem_q - 1));
                        int ki = large_k_idx[first_half + off];
                        uint64_t k = h_K_[ki];
                        h_shifts.push_back(ShiftTarget{target * k, k, 0U, static_cast<uint16_t>(ki), 2U, 1U});
                    }
                }
            }
        }
        // 2c) v4 Upgrade 1: Dedicated LargeDiv d > 10 exact-division lifts from D1(K) (extra_ops=2: build d1 + /d1)
        if (cfg.enable_large_div_d10 && cfg.max_large_div_d1 > 0 && max_ops >= 7 && n_d1 > 0) {
            uint64_t max_d = value_limit_ / target;
            if (max_d > 10ULL) {
                auto it_lo = std::upper_bound(h_D1_.begin(), h_D1_.end(), 10ULL);
                auto it_hi = std::upper_bound(h_D1_.begin(), h_D1_.end(), max_d);
                int lo = static_cast<int>(it_lo - h_D1_.begin());
                int hi = static_cast<int>(it_hi - h_D1_.begin());
                int m = hi - lo;
                int quota = std::min<int>(cfg.max_large_div_d1, max_sh - static_cast<int>(h_shifts.size()));
                if (quota > 0 && m > 0) {
                    if (m <= quota) {
                        for (int idx = lo; idx < hi; ++idx) {
                            uint64_t d = h_D1_[idx];
                            h_shifts.push_back(ShiftTarget{target * d, d, static_cast<uint32_t>(idx), 0U, 6U, 2U});
                        }
                    } else {
                        for (int s = 0; s < quota; ++s) {
                            int idx = lo + static_cast<int>((static_cast<uint64_t>(s) * static_cast<uint64_t>(m - 1)) /
                                                            static_cast<uint64_t>(std::max(1, quota - 1)));
                            uint64_t d = h_D1_[idx];
                            h_shifts.push_back(ShiftTarget{target * d, d, static_cast<uint32_t>(idx), 0U, 6U, 2U});
                        }
                    }
                }
            }
        }
        // 3) Nearest/largest T - k, k - T, T + k filling remaining slots
        std::vector<std::pair<uint64_t, int>> near_k;
        for (int i = 0; i < n_k; ++i) {
            uint64_t diff = (target > h_K_[i]) ? (target - h_K_[i]) : (h_K_[i] - target);
            if (diff >= 1ULL) near_k.push_back({diff, i});
        }
        std::sort(near_k.begin(), near_k.end());
        for (const auto& pr : near_k) {
            if (static_cast<int>(h_shifts.size()) >= max_sh) break;
            int ki = pr.second;
            uint64_t k = h_K_[ki];
            if (target > k) {
                h_shifts.push_back(ShiftTarget{target - k, k, 0U, static_cast<uint16_t>(ki), 3U, 1U});
            } else if (k > target) {
                h_shifts.push_back(ShiftTarget{k - target, k, 0U, static_cast<uint16_t>(ki), 5U, 1U});
            }
            if (static_cast<int>(h_shifts.size()) < max_sh && target <= value_limit_ - k) {
                h_shifts.push_back(ShiftTarget{target + k, k, 0U, static_cast<uint16_t>(ki), 4U, 1U});
            }
        }
    }

    if (h_shifts.size() > kMaxShiftTargets) h_shifts.resize(kMaxShiftTargets);
    cuda_check(cudaMemcpy(impl_->d_shifts, h_shifts.data(), h_shifts.size() * sizeof(ShiftTarget), cudaMemcpyHostToDevice), "H2D shifts");

    std::unordered_set<uint64_t> seen_hashes;
    const int strict_cap = (cfg.strict_cap_ops >= 0) ? cfg.strict_cap_ops : max_ops;
    int strict_added = 0;
    int eq_added = 0;
    auto harvest_stream_hits = [&]() {
        cuda_check(cudaDeviceSynchronize(), "stream harvest sync");
        uint32_t raw_n = 0;
        cuda_check(cudaMemcpy(&raw_n, impl_->d_stream_hit_count, sizeof(uint32_t), cudaMemcpyDeviceToHost), "D2H stream_hit_count");
        uint32_t capped = std::min(raw_n, kMaxStreamHits);
        if (capped == 0) return;
        stats_.stream_raw_hits += capped;
        std::vector<StreamHitRec> hits(capped);
        cuda_check(cudaMemcpy(hits.data(), impl_->d_stream_hits, static_cast<size_t>(capped) * sizeof(StreamHitRec), cudaMemcpyDeviceToHost), "D2H stream_hits");

        // Prioritize shorter v_kind (K/D1 before D2 Bloom) and unshifted T before shifted
        std::sort(hits.begin(), hits.end(), [](const StreamHitRec& a, const StreamHitRec& b) {
            int ca = static_cast<int>(a.v_kind) + (a.shift_idx > 0 ? 1 : 0);
            int cb = static_cast<int>(b.v_kind) + (b.shift_idx > 0 ? 1 : 0);
            return ca < cb;
        });

        for (const auto& hr : hits) {
            if (strict_added >= cfg.max_chains_out) break;
            if (hr.shift_idx >= h_shifts.size()) continue;
            const ShiftTarget& st = h_shifts[hr.shift_idx];

            std::vector<StepOp> steps;
            if (!resolve_d2(hr.u, steps)) continue;
            if (!resolve_d2(hr.v, steps)) continue;

            uint64_t p = hr.u;
            bool is_mulk = (hr.k_idx != 0xFFFFU);
            if (is_mulk) {
                uint64_t k = h_K_[hr.k_idx];
                if (!mul_le_limit(hr.u, k, value_limit_, p)) continue;
                steps.push_back(StepOp{OP_MUL, hr.u, k, p});
            }

            if (hr.mode == 0U) {
                steps.push_back(StepOp{OP_ADD, p, hr.v, st.T_prime});
            } else if (hr.mode == 1U) {
                steps.push_back(StepOp{OP_SUB, p, hr.v, st.T_prime});
            } else {
                steps.push_back(StepOp{OP_SUB, hr.v, p, st.T_prime});
            }

            bool uses_div = false;
            if (st.kind == 1U) {
                steps.push_back(StepOp{OP_MUL, st.T_prime, st.k_val, target});
            } else if (st.kind == 2U) {
                steps.push_back(StepOp{OP_DIV, st.T_prime, st.k_val, target});
                uses_div = true;
            } else if (st.kind == 3U) {
                steps.push_back(StepOp{OP_ADD, st.T_prime, st.k_val, target});
            } else if (st.kind == 4U) {
                steps.push_back(StepOp{OP_SUB, st.T_prime, st.k_val, target});
            } else if (st.kind == 5U) {
                steps.push_back(StepOp{OP_SUB, st.k_val, st.T_prime, target});
            } else if (st.kind == 6U) {
                append_d1_steps(st.d1_idx, steps);
                steps.push_back(StepOp{OP_DIV, st.T_prime, st.k_val, target});
                uses_div = true;
            }

            CandidateChain ch;
            ch.target = target;
            ch.steps = std::move(steps);
            ch.uses_exact_div = uses_div;
            if (uses_div) ch.source = MOD_STREAM_D2_EXACT_DIV;
            else if (is_mulk) ch.source = MOD_STREAM_D2_MULK;
            else if (st.kind == 0U) ch.source = MOD_STREAM_D2_ADDSUB;
            else ch.source = MOD_STREAM_D2_SHIFT;

            int net = 0;
            if (!verify_chain_against_K(ch, h_K_, value_limit_, net)) continue;
            if (net > max_ops) continue;
            ch.net_ops = net;

            uint64_t h = 0xabcdef0123456789ULL;
            for (const auto& s : ch.steps) h = splitmix64(h ^ s.out ^ (static_cast<uint64_t>(s.op) << 60));
            if (!seen_hashes.insert(h).second) continue;

            if (net <= strict_cap) {
                if (strict_added >= cfg.max_chains_out) continue;
                ++strict_added;
            } else {
                if (eq_added >= 12) continue;
                ++eq_added;
            }
            ch.uses_large_div_d10 = chain_has_large_div_d10(ch);
            if (ch.uses_large_div_d10) ++stats_.stream_largediv_d10_hits;
            ++stats_.stream_verified_hits;
            out_chains.push_back(std::move(ch));
        }
    };

    // Pass 3a + 3b: 100% Full-D2(K) Streaming D2 +- D2 (and 6-op shifted variants)
    if (!d3_active_ && max_ops >= 4 && cfg.enable_d2_addsub) {
        int n_sh = (max_ops >= 6 && cfg.enable_d2_shift) ? static_cast<int>(h_shifts.size()) : 1;
        cuda_check(cudaMemset(impl_->d_stream_hit_count, 0, sizeof(uint32_t)), "zero stream hits 3ab");
        uint64_t tot = static_cast<uint64_t>(n_d1) * static_cast<uint64_t>(n_k);
        int grd = static_cast<int>((tot + blk - 1) / blk);
        k_stream_d2_addsub<<<grd, blk>>>(
            impl_->d_d1_vals, n_d1, impl_->d_k_vals, impl_->d_k_fd, n_k,
            impl_->d_shifts, n_sh, value_limit_,
            impl_->d_k_ht, impl_->d_d1_ht_keys, impl_->d_d1_ht_vals,
            impl_->d_bloom, bloom_blocks_, impl_->d_stream_hits, impl_->d_stream_hit_count);
        harvest_stream_hits();
    }

    // Pass 3c + 3d: Range-Targeted D2 * K +- D1 (5 ops) and D2 * K +- D2 (6 ops, + 7-op shifted)
    if (!d3_active_ && max_ops >= 5 && cfg.enable_d2_mulk && strict_added < cfg.max_chains_out) {
        bool probe_d2 = (max_ops >= 6);
        int n_sh = (max_ops >= 7 && cfg.enable_7op_mulk)
                 ? std::min<int>(static_cast<int>(h_shifts.size()), 18)
                 : 1;
        cuda_check(cudaMemset(impl_->d_stream_hit_count, 0, sizeof(uint32_t)), "zero stream hits 3cd");
        uint64_t tot = static_cast<uint64_t>(n_k) * static_cast<uint64_t>(n_k);
        int grd = static_cast<int>((tot + blk - 1) / blk);
        k_stream_d2_mulk_targeted<<<grd, blk>>>(
            impl_->d_d1_vals, n_d1, impl_->d_k_vals, impl_->d_k_fd, n_k,
            impl_->d_shifts, n_sh, cfg.range_radius, probe_d2, value_limit_,
            impl_->d_k_ht, impl_->d_d1_ht_keys, impl_->d_d1_ht_vals,
            impl_->d_bloom, bloom_blocks_, impl_->d_stream_hits, impl_->d_stream_hit_count);
        harvest_stream_hits();
    }

    // Pass 3e + 3f (v5): Quotient-Remainder Product MITM (T = u * q +- r, u in K U D1 U D2)
    if ((cfg.enable_qr_d1 || cfg.enable_qr_d2) && max_ops >= 3) {
        QRConfig qrcfg;
        qrcfg.max_chains_out = std::max(8, cfg.max_chains_out);
        qrcfg.strict_cap_ops = cfg.strict_cap_ops;
        qrcfg.max_shift_targets = std::min(cfg.max_shift_targets, 24);
        qrcfg.enable_qr_d1 = cfg.enable_qr_d1;
        qrcfg.enable_qr_d2 = cfg.enable_qr_d2 && (max_ops >= 4);
        qrcfg.enable_d1_shifts = cfg.enable_qr_d1_shifts && (max_ops >= 4);
        qrcfg.enable_overshoot_qr = cfg.enable_overshoot_qr;
        qrcfg.enable_anchor_shift = cfg.enable_anchor_shift;
        run_qr_stream_single(target, max_ops, qrcfg, out_chains);
    }

    auto t1 = std::chrono::steady_clock::now();
    stats_.stream_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
}


// ---------------- Module 3a Implementation (Batched D2 +- D3 & D2*K +- D3) ----------------

void GpuRegBeamEngine::run_batch_d2_d3_stream(
    const std::vector<uint64_t>& targets,
    int max_ops,
    int range_radius,
    int max_chains_per_target,
    std::vector<std::vector<CandidateChain>>& out_per_target) {
    out_per_target.assign(targets.size(), {});
    if (!d3_active_ || h_D2_mat_.empty() || targets.empty() || max_ops < 4) return;

    auto t0 = std::chrono::steady_clock::now();
    ++stats_.batch_d2d3_calls;
    cuda_check(cudaSetDevice(gpu_id_), "cudaSetDevice");

    const int n_t = std::min<int>(static_cast<int>(targets.size()), static_cast<int>(kMaxBatchTargets));
    const int n_d2 = static_cast<int>(h_D2_mat_.size());
    const int n_k = static_cast<int>(h_K_.size());
    const int blk = 256;

    cuda_check(cudaMemcpy(impl_->d_batch_targets, targets.data(), static_cast<size_t>(n_t) * sizeof(uint64_t), cudaMemcpyHostToDevice), "H2D batch_targets");

    std::vector<std::unordered_set<uint64_t>> seen_hashes(static_cast<size_t>(n_t));

    auto harvest_batch = [&]() {
        cuda_check(cudaDeviceSynchronize(), "batch d2d3 sync");
        uint32_t raw_n = 0;
        cuda_check(cudaMemcpy(&raw_n, impl_->d_batch_hit_count, sizeof(uint32_t), cudaMemcpyDeviceToHost), "D2H batch_hit_count");
        uint32_t capped = std::min(raw_n, kMaxBatchD2D3Hits);
        if (capped == 0) return;
        stats_.batch_d2d3_raw_hits += capped;
        std::vector<BatchD2D3Hit> hits(capped);
        cuda_check(cudaMemcpy(hits.data(), impl_->d_batch_hits, static_cast<size_t>(capped) * sizeof(BatchD2D3Hit), cudaMemcpyDeviceToHost), "D2H batch_hits");

        for (const auto& hr : hits) {
            if (hr.t_idx >= static_cast<uint16_t>(n_t)) continue;
            auto& bucket = out_per_target[hr.t_idx];
            if (static_cast<int>(bucket.size()) >= max_chains_per_target) continue;
            if (hr.u_idx >= static_cast<uint32_t>(n_d2)) continue;

            uint64_t T = targets[hr.t_idx];
            uint64_t u = h_D2_mat_[hr.u_idx].val;
            std::vector<StepOp> steps;
            append_d2_mat_steps(hr.u_idx, steps);
            if (!resolve_d3(hr.v, steps)) continue;

            bool uses_div = false;
            SourceModule src = MOD_BATCH_D2_D3_ADDSUB;
            if (hr.kind == 0U) {
                steps.push_back(StepOp{OP_ADD, u, hr.v, T});
            } else if (hr.kind == 1U) {
                steps.push_back(StepOp{OP_SUB, u, hr.v, T});
            } else if (hr.kind == 2U) {
                steps.push_back(StepOp{OP_SUB, hr.v, u, T});
            } else if (hr.kind == 3U || hr.kind == 4U) {
                if (hr.k_idx >= static_cast<uint16_t>(n_k)) continue;
                uint64_t k = h_K_[hr.k_idx];
                uint64_t p = 0ULL;
                if (!mul_le_limit(u, k, value_limit_, p)) continue;
                steps.push_back(StepOp{OP_MUL, u, k, p});
                if (hr.kind == 3U) steps.push_back(StepOp{OP_ADD, p, hr.v, T});
                else steps.push_back(StepOp{OP_SUB, p, hr.v, T});
                src = MOD_BATCH_D2_D3_MULK;
            } else {
                if (hr.k_idx >= static_cast<uint16_t>(n_k)) continue;
                uint64_t k = h_K_[hr.k_idx];
                uint64_t Tk = 0ULL;
                if (!mul_le_limit(T, k, value_limit_, Tk)) continue;
                if (hr.kind == 5U) steps.push_back(StepOp{OP_ADD, u, hr.v, Tk});
                else if (hr.kind == 6U) steps.push_back(StepOp{OP_SUB, u, hr.v, Tk});
                else steps.push_back(StepOp{OP_SUB, hr.v, u, Tk});
                steps.push_back(StepOp{OP_DIV, Tk, k, T});
                uses_div = true;
                src = MOD_BATCH_D2_D3_EXACT_DIV;
            }

            CandidateChain ch;
            ch.target = T;
            ch.steps = std::move(steps);
            ch.uses_exact_div = uses_div;
            ch.source = src;

            int net = 0;
            if (!verify_chain_against_K(ch, h_K_, value_limit_, net)) continue;
            if (net > max_ops) continue;
            ch.net_ops = net;

            uint64_t h = 0xfeedfacecafebeefULL;
            for (const auto& s : ch.steps) h = splitmix64(h ^ s.out ^ (static_cast<uint64_t>(s.op) << 60));
            if (!seen_hashes[hr.t_idx].insert(h).second) continue;

            ch.uses_large_div_d10 = chain_has_large_div_d10(ch);
            if (ch.uses_large_div_d10) ++stats_.batch_largediv_d10_hits;
            ++stats_.batch_d2d3_verified_hits;
            bucket.push_back(std::move(ch));
        }
    };

    // Pass 1: Full D2 +- D3 across all targets simultaneously (<= 6 ops)
    if (max_ops >= 4) {
        cuda_check(cudaMemset(impl_->d_batch_per_t, 0, static_cast<size_t>(n_t) * sizeof(uint32_t)), "zero per_t 1");
        cuda_check(cudaMemset(impl_->d_batch_hit_count, 0, sizeof(uint32_t)), "zero batch hits 1");
        int grd = (n_d2 + blk - 1) / blk;
        k_batch_d2mat_vs_d3<<<grd, blk>>>(
            impl_->d_d2_mat, n_d2, impl_->d_batch_targets, n_t, value_limit_,
            impl_->d_k_ht, impl_->d_d1_ht_keys, impl_->d_d1_ht_vals,
            impl_->d_bloom, bloom_blocks_, impl_->d_batch_per_t,
            impl_->d_batch_hits, impl_->d_batch_hit_count);
        harvest_batch();
    }

    // Pass 2: Range-targeted D2 * K +- D3 & (D2 +- D3)/K across all targets (<= 7 ops)
    if (max_ops >= 5 && range_radius > 0) {
        cuda_check(cudaMemset(impl_->d_batch_per_t, 0, static_cast<size_t>(n_t) * sizeof(uint32_t)), "zero per_t 2");
        cuda_check(cudaMemset(impl_->d_batch_hit_count, 0, sizeof(uint32_t)), "zero batch hits 2");
        uint32_t tot = static_cast<uint32_t>(n_t) * static_cast<uint32_t>(n_k);
        int grd = static_cast<int>((tot + blk - 1) / blk);
        k_batch_d2mat_mulk_vs_d3<<<grd, blk>>>(
            impl_->d_d2_mat, n_d2, impl_->d_k_vals, n_k, impl_->d_batch_targets, n_t,
            range_radius, value_limit_,
            impl_->d_k_ht, impl_->d_d1_ht_keys, impl_->d_d1_ht_vals,
            impl_->d_bloom, bloom_blocks_,
            impl_->d_batch_per_t, impl_->d_batch_hits, impl_->d_batch_hit_count);
        harvest_batch();
    }

    for (auto& bucket : out_per_target) {
        std::sort(bucket.begin(), bucket.end(), [](const CandidateChain& a, const CandidateChain& b) {
            return a.net_ops < b.net_ops;
        });
    }

    auto t1 = std::chrono::steady_clock::now();
    stats_.batch_d2d3_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
}

// ---------------- Module 3c Implementation (v5 QR Product MITM: T = u * q +- r) ----------------

namespace {

inline bool reconstruct_qr_hit_host(
    const GpuRegBeamEngine& eng,
    const std::vector<uint64_t>& h_K,
    uint64_t value_limit,
    bool d3_active,
    const QRHitRec& hr,
    uint64_t orig_target,
    const ShiftTarget* sh,
    int max_ops,
    CandidateChain& out_ch) {
    auto in_K = [&](uint64_t v) {
        return std::binary_search(h_K.begin(), h_K.end(), v);
    };

    std::vector<StepOp> steps;
    std::vector<uint64_t> built;
    steps.reserve(10);
    built.reserve(10);

    auto in_built = [&](uint64_t v) {
        for (uint64_t x : built) if (x == v) return true;
        return false;
    };
    auto add_step_dedup = [&](const StepOp& st) {
        if (in_K(st.out) || in_built(st.out)) return;
        steps.push_back(st);
        built.push_back(st.out);
    };

    auto resolve_smart = [&](uint64_t val) -> bool {
        if (val == 0ULL || val > value_limit) return false;
        if (in_K(val) || in_built(val)) return true;

        // 1) Try 1-op D1(K) first
        std::vector<StepOp> tmp;
        if (eng.resolve_d1(val, tmp)) {
            for (const auto& s : tmp) add_step_dedup(s);
            return true;
        }

        // 2) Try 1-op shared-parent / operand reuse using already-built intermediates!
        for (size_t bi = 0; bi < built.size(); ++bi) {
            uint64_t x = built[bi];
            if (x <= value_limit - x && x + x == val) {
                add_step_dedup(StepOp{OP_ADD, x, x, val});
                return true;
            }
            uint64_t sq = 0ULL;
            if (mul_le_limit(x, x, value_limit, sq) && sq == val) {
                add_step_dedup(StepOp{OP_MUL, x, x, val});
                return true;
            }
            for (size_t bj = bi + 1; bj < built.size(); ++bj) {
                uint64_t y = built[bj];
                if (x <= value_limit - y && x + y == val) {
                    add_step_dedup(StepOp{OP_ADD, x, y, val});
                    return true;
                }
                if (x > y && x - y == val) {
                    add_step_dedup(StepOp{OP_SUB, x, y, val});
                    return true;
                }
                if (y > x && y - x == val) {
                    add_step_dedup(StepOp{OP_SUB, y, x, val});
                    return true;
                }
                uint64_t pr = 0ULL;
                if (mul_le_limit(x, y, value_limit, pr) && pr == val) {
                    add_step_dedup(StepOp{OP_MUL, x, y, val});
                    return true;
                }
                if ((x % y) == 0ULL && x / y == val) {
                    add_step_dedup(StepOp{OP_DIV, x, y, val});
                    return true;
                }
                if ((y % x) == 0ULL && y / x == val) {
                    add_step_dedup(StepOp{OP_DIV, y, x, val});
                    return true;
                }
            }
            for (uint64_t k : h_K) {
                if (x <= value_limit - k && x + k == val) {
                    add_step_dedup(StepOp{OP_ADD, x, k, val});
                    return true;
                }
                if (x > k && x - k == val) {
                    add_step_dedup(StepOp{OP_SUB, x, k, val});
                    return true;
                }
                if (k > x && k - x == val) {
                    add_step_dedup(StepOp{OP_SUB, k, x, val});
                    return true;
                }
                uint64_t pr = 0ULL;
                if (mul_le_limit(x, k, value_limit, pr) && pr == val) {
                    add_step_dedup(StepOp{OP_MUL, x, k, val});
                    return true;
                }
                if ((x % k) == 0ULL && x / k == val) {
                    add_step_dedup(StepOp{OP_DIV, x, k, val});
                    return true;
                }
                if ((k % x) == 0ULL && k / x == val) {
                    add_step_dedup(StepOp{OP_DIV, k, x, val});
                    return true;
                }
            }
        }

        // 3) Full exact D2 (or D3 when d3_active) witness resolution
        tmp.clear();
        bool ok = d3_active ? eng.resolve_d3(val, tmp) : eng.resolve_d2(val, tmp);
        if (!ok) return false;
        for (const auto& s : tmp) add_step_dedup(s);
        return true;
    };

    // Resolve operands in ascending tier order (K, D1 before D2/D3) so shared D1 parents
    // enter `built` first and are automatically reused by higher-tier operands!
    struct Opnd { uint64_t val; uint8_t tier; };
    Opnd opnds[3];
    int n_op = 0;
    opnds[n_op++] = Opnd{hr.u, hr.u_cost};
    opnds[n_op++] = Opnd{hr.q, hr.q_tier};
    if (hr.r > 0ULL) opnds[n_op++] = Opnd{hr.r, hr.r_tier};
    for (int i = 0; i < n_op; ++i) {
        for (int j = i + 1; j < n_op; ++j) {
            if (opnds[j].tier < opnds[i].tier) std::swap(opnds[i], opnds[j]);
        }
    }
    for (int i = 0; i < n_op; ++i) {
        if (!resolve_smart(opnds[i].val)) return false;
    }

    // Emit p = u * q
    uint64_t p = 0ULL;
    if (!mul_le_limit(hr.u, hr.q, value_limit, p)) return false;
    add_step_dedup(StepOp{OP_MUL, hr.u, hr.q, p});

    // Emit T' = p +- r (if r > 0)
    uint64_t T_prime = (sh != nullptr) ? sh->T_prime : orig_target;
    if (hr.r == 0ULL) {
        if (p != T_prime) return false;
    } else if (hr.sign == 0U) {
        if (p > value_limit - hr.r || p + hr.r != T_prime) return false;
        add_step_dedup(StepOp{OP_ADD, p, hr.r, T_prime});
    } else {
        if (p <= hr.r || p - hr.r != T_prime) return false;
        add_step_dedup(StepOp{OP_SUB, p, hr.r, T_prime});
    }

    // Emit optional un-shift step T' -> orig_target
    bool uses_div = false;
    if (sh != nullptr && sh->kind != 0U) {
        if (sh->kind == 1U) {
            add_step_dedup(StepOp{OP_MUL, T_prime, sh->k_val, orig_target});
        } else if (sh->kind == 2U) {
            add_step_dedup(StepOp{OP_DIV, T_prime, sh->k_val, orig_target});
            uses_div = true;
        } else if (sh->kind == 3U) {
            add_step_dedup(StepOp{OP_ADD, T_prime, sh->k_val, orig_target});
        } else if (sh->kind == 4U) {
            add_step_dedup(StepOp{OP_SUB, T_prime, sh->k_val, orig_target});
        } else if (sh->kind == 5U) {
            add_step_dedup(StepOp{OP_SUB, sh->k_val, T_prime, orig_target});
        } else if (sh->kind == 6U) {
            std::vector<StepOp> d1s;
            eng.append_d1_steps_public(sh->d1_idx, d1s);
            for (const auto& s : d1s) add_step_dedup(s);
            add_step_dedup(StepOp{OP_DIV, T_prime, sh->k_val, orig_target});
            uses_div = true;
        } else if (sh->kind == 7U) {
            // v6.4 anchor shift: T' = T - H (T > H), un-shift ADD H.
            add_step_dedup(StepOp{OP_ADD, T_prime, sh->k_val, orig_target});
        } else if (sh->kind == 8U) {
            // v6.4 anchor shift: T' = T + H <= L, un-shift SUB H.
            add_step_dedup(StepOp{OP_SUB, T_prime, sh->k_val, orig_target});
        } else if (sh->kind == 9U) {
            // v6.4 anchor shift: T' = H - T (H > T), un-shift SUB T'.
            add_step_dedup(StepOp{OP_SUB, sh->k_val, T_prime, orig_target});
        }
    }

    CandidateChain ch;
    ch.target = orig_target;
    ch.steps = std::move(steps);
    ch.uses_exact_div = uses_div;
    ch.is_qr = true;
    ch.qr_u_tier = std::min<uint8_t>(hr.u_cost, 2U);
    ch.qr_q_tier = std::min<uint8_t>(hr.q_tier, 2U);
    ch.qr_r_tier = std::min<uint8_t>(hr.r_tier, 2U);
    ch.is_overshoot_qr = (hr.is_over != 0U);
    ch.is_factor_down = (sh != nullptr && (sh->kind == 2U || sh->kind == 6U));
    ch.is_anchor_shift = (sh != nullptr && (sh->kind >= 7U && sh->kind <= 9U));
    if (ch.is_factor_down) ch.source = MOD_FACTOR_DOWN;
    else if (ch.is_anchor_shift) ch.source = MOD_ANCHOR_SHIFT;
    else if (ch.is_overshoot_qr) ch.source = MOD_OVERSHOOT_QR;
    else ch.source = (hr.u_cost <= 1U) ? MOD_STREAM_QR_D1 : MOD_STREAM_QR_D2;

    int net = 0;
    if (!verify_chain_against_K(ch, h_K, value_limit, net)) return false;
    if (net > max_ops) return false;
    ch.net_ops = net;
    ch.uses_large_div_d10 = chain_has_large_div_d10(ch);
    out_ch = std::move(ch);
    return true;
}

inline int qr_hit_est_ops(const QRHitRec& hr) {
    int q_eff = (hr.q == hr.u) ? 0 : static_cast<int>(hr.q_tier);
    int r_eff = (hr.r == 0ULL || hr.r == hr.u || hr.r == hr.q) ? 0 : static_cast<int>(hr.r_tier);
    int op_ma = (hr.r == 0ULL) ? 1 : 2;
    return static_cast<int>(hr.u_cost) + q_eff + r_eff + op_ma + (hr.t_idx > 0 ? 1 : 0);
}

}  // namespace

void GpuRegBeamEngine::run_qr_stream_single(
    uint64_t target,
    int max_ops,
    const QRConfig& cfg,
    std::vector<CandidateChain>& out_chains) {
    if (max_ops < 3 || target == 0ULL || target > value_limit_ || h_K_.empty()) return;
    cuda_check(cudaSetDevice(gpu_id_), "cudaSetDevice");

    const int n_k = static_cast<int>(h_K_.size());
    const int n_d1 = static_cast<int>(h_D1_.size());
    const int blk = 256;
    const int strict_cap = (cfg.strict_cap_ops >= 0) ? cfg.strict_cap_ops : max_ops;

    std::unordered_set<uint64_t> seen_hashes;
    int strict_added = 0;
    int eq_added = 0;

    auto harvest_qr = [&](bool is_d2, const std::vector<ShiftTarget>* sh_vec) {
        cuda_check(cudaDeviceSynchronize(), "qr single sync");
        uint32_t raw_n = 0U;
        cuda_check(cudaMemcpy(&raw_n, impl_->d_qr_hit_count, sizeof(uint32_t), cudaMemcpyDeviceToHost), "D2H qr_hit_count");
        uint32_t capped = std::min(raw_n, kMaxQRHits);
        if (is_d2) stats_.qr_d2_hits += capped;
        else stats_.qr_d1_hits += capped;
        if (capped == 0U) return;

        std::vector<QRHitRec> hits(capped);
        cuda_check(cudaMemcpy(hits.data(), impl_->d_qr_hits, static_cast<size_t>(capped) * sizeof(QRHitRec), cudaMemcpyDeviceToHost), "D2H qr_hits");

        std::sort(hits.begin(), hits.end(), [](const QRHitRec& a, const QRHitRec& b) {
            int ca = qr_hit_est_ops(a);
            int cb = qr_hit_est_ops(b);
            if (ca != cb) return ca < cb;
            return a.u < b.u;
        });

        for (const auto& hr : hits) {
            if (strict_added >= cfg.max_chains_out) break;
            const ShiftTarget* sh = nullptr;
            if (sh_vec != nullptr) {
                if (hr.t_idx >= sh_vec->size()) continue;
                sh = &((*sh_vec)[hr.t_idx]);
            }
            CandidateChain ch;
            if (!reconstruct_qr_hit_host(*this, h_K_, value_limit_, d3_active_, hr, target, sh, max_ops, ch)) {
                continue;
            }
            uint64_t h = 0x9182736455aabbccULL;
            for (const auto& s : ch.steps) h = splitmix64(h ^ s.out ^ (static_cast<uint64_t>(s.op) << 60));
            if (!seen_hashes.insert(h).second) continue;

            if (ch.net_ops <= strict_cap) {
                if (strict_added >= cfg.max_chains_out) continue;
                ++strict_added;
            } else {
                if (eq_added >= 12) continue;
                ++eq_added;
            }
            ++stats_.qr_verified_chains;
            if (ch.is_overshoot_qr) { ++stats_.overshoot_qr_hits; ++stats_.overshoot_qr_chains; }
            if (ch.is_factor_down) { ++stats_.factor_down_hits; ++stats_.factor_down_chains; }
            if (ch.is_anchor_shift) { ++stats_.anchor_shift_hits; ++stats_.anchor_shift_chains; }
            int cb = std::clamp(ch.net_ops, 0, 9);
            ++stats_.qr_by_cost[cb];
            int tb = static_cast<int>(ch.qr_u_tier) * 9 + static_cast<int>(ch.qr_q_tier) * 3 + static_cast<int>(ch.qr_r_tier);
            if (tb >= 0 && tb < 27) ++stats_.qr_by_tier[tb];
            out_chains.push_back(std::move(ch));
        }
    };

    // Pass QR-1: k_stream_qr_d1 (u in K U D1, with optional shifted T' = T +- k, T*k, T/k + v6.4 Factor-Down & Anchor Shifts)
    if (cfg.enable_qr_d1 && (n_k + n_d1) > 0) {
        auto t0 = std::chrono::steady_clock::now();
        ++stats_.qr_d1_calls;

        std::vector<ShiftTarget> h_sh;
        h_sh.push_back(ShiftTarget{target, 0ULL, 0U, 0U, 0U, 0U});
        int max_sh = std::min<int>(cfg.max_shift_targets, static_cast<int>(kMaxShiftTargets));
        if (cfg.enable_d1_shifts && max_ops >= 4 && max_sh > 1) {
            // Exact divisions T / k (up to 3)
            int d_cnt = 0;
            for (int i = n_k - 1; i >= 0 && d_cnt < 3 && static_cast<int>(h_sh.size()) < max_sh; --i) {
                uint64_t k = h_K_[i];
                if (k >= 2ULL && (target % k) == 0ULL) {
                    h_sh.push_back(ShiftTarget{target / k, k, 0U, static_cast<uint16_t>(i), 1U, 1U});
                    ++d_cnt;
                }
            }
            // Exact Factor-Down lifts T * d <= L for d in K (v6.4: up to 8 when overshoot-qr enabled)
            int m_cap = cfg.enable_overshoot_qr ? 8 : 4;
            int m_cnt = 0;
            for (int i = 0; i < n_k && m_cnt < m_cap && static_cast<int>(h_sh.size()) < max_sh; ++i) {
                uint64_t k = h_K_[i];
                uint64_t prod = 0ULL;
                if (k >= 2ULL && mul_le_limit(target, k, value_limit_, prod)) {
                    h_sh.push_back(ShiftTarget{prod, k, 0U, static_cast<uint16_t>(i), 2U, 1U});
                    ++m_cnt;
                }
            }
            // v6.4 Exact Small-Divisor Factor-Down lifts T * d <= L for small d in D1(K) ([2..64])
            if (cfg.enable_overshoot_qr && max_ops >= 5) {
                int d1_fd_cnt = 0;
                for (int i = 0; i < n_d1 && d1_fd_cnt < 6 && static_cast<int>(h_sh.size()) < max_sh; ++i) {
                    uint64_t d = h_D1_[i];
                    if (d < 2ULL) continue;
                    if (d > 64ULL) break;  // h_D1_ is sorted ascending
                    uint64_t prod = 0ULL;
                    if (mul_le_limit(target, d, value_limit_, prod)) {
                        h_sh.push_back(ShiftTarget{prod, d, static_cast<uint32_t>(i), 0U, 6U, 2U});
                        ++d1_fd_cnt;
                    }
                }
            }
            // Nearest / High-Anchor T +- k filling remaining shift slots
            std::vector<std::pair<uint64_t, int>> near_k;
            near_k.reserve(static_cast<size_t>(n_k));
            for (int i = 0; i < n_k; ++i) {
                uint64_t diff = (target > h_K_[i]) ? (target - h_K_[i]) : (h_K_[i] - target);
                if (diff >= 1ULL) near_k.push_back({diff, i});
            }
            std::sort(near_k.begin(), near_k.end());
            for (const auto& pr : near_k) {
                if (static_cast<int>(h_sh.size()) >= max_sh) break;
                int ki = pr.second;
                uint64_t k = h_K_[ki];
                if (target > k) {
                    h_sh.push_back(ShiftTarget{target - k, k, 0U, static_cast<uint16_t>(ki), 3U, 1U});
                } else if (k > target) {
                    h_sh.push_back(ShiftTarget{k - target, k, 0U, static_cast<uint16_t>(ki), 5U, 1U});
                }
                if (static_cast<int>(h_sh.size()) < max_sh && target <= value_limit_ - k) {
                    h_sh.push_back(ShiftTarget{target + k, k, 0U, static_cast<uint16_t>(ki), 4U, 1U});
                }
            }
        }
        cuda_check(cudaMemcpy(impl_->d_qr_shifts, h_sh.data(), h_sh.size() * sizeof(ShiftTarget), cudaMemcpyHostToDevice), "H2D qr_shifts");
        cuda_check(cudaMemset(impl_->d_qr_hit_count, 0, sizeof(uint32_t)), "zero qr hits d1");

        int tot = n_k + n_d1;
        int grd = (tot + blk - 1) / blk;
        k_stream_qr_d1<<<grd, blk>>>(
            impl_->d_k_vals, n_k, impl_->d_d1_vals, n_d1,
            impl_->d_qr_shifts, static_cast<int>(h_sh.size()), value_limit_, max_ops, cfg.enable_overshoot_qr,
            impl_->d_k_ht, impl_->d_d1_ht_keys, impl_->d_d1_ht_vals,
            impl_->d_bloom, bloom_blocks_, nullptr, impl_->d_qr_hits, impl_->d_qr_hit_count);
        harvest_qr(false, &h_sh);

        auto t1 = std::chrono::steady_clock::now();
        stats_.qr_d1_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
    }

    // Pass QR-2: k_stream_qr_d2 (u in D2(K))
    if (cfg.enable_qr_d2 && max_ops >= 4 && n_d1 > 0 && strict_added < cfg.max_chains_out) {
        auto t0 = std::chrono::steady_clock::now();
        ++stats_.qr_d2_calls;

        cuda_check(cudaMemcpy(impl_->d_qr_targets, &target, sizeof(uint64_t), cudaMemcpyHostToDevice), "H2D qr_target");
        cuda_check(cudaMemset(impl_->d_qr_hit_count, 0, sizeof(uint32_t)), "zero qr hits d2");

        if (d3_active_ && !h_D2_mat_.empty()) {
            int n_d2 = static_cast<int>(h_D2_mat_.size());
            int grd = (n_d2 + blk - 1) / blk;
            k_stream_qr_d2_mat<<<grd, blk>>>(
                impl_->d_d2_mat, n_d2, impl_->d_qr_targets, 1, target, value_limit_, max_ops, cfg.enable_overshoot_qr,
                impl_->d_k_ht, impl_->d_d1_ht_keys, impl_->d_d1_ht_vals,
                impl_->d_bloom, bloom_blocks_, nullptr, impl_->d_qr_hits, impl_->d_qr_hit_count);
        } else {
            uint64_t tot = static_cast<uint64_t>(n_d1) * static_cast<uint64_t>(n_k);
            int grd = static_cast<int>((tot + blk - 1) / blk);
            k_stream_qr_d2<<<grd, blk>>>(
                impl_->d_d1_vals, n_d1, impl_->d_k_vals, impl_->d_k_fd, n_k,
                impl_->d_qr_targets, 1, target, value_limit_, max_ops, cfg.enable_overshoot_qr,
                impl_->d_k_ht, impl_->d_d1_ht_keys, impl_->d_d1_ht_vals,
                impl_->d_bloom, bloom_blocks_, nullptr, impl_->d_qr_hits, impl_->d_qr_hit_count);
        }
        harvest_qr(true, nullptr);

        auto t1 = std::chrono::steady_clock::now();
        stats_.qr_d2_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
    }
}

void GpuRegBeamEngine::run_batch_qr_stream(
    const std::vector<uint64_t>& targets,
    int max_ops,
    const QRConfig& cfg,
    std::vector<std::vector<CandidateChain>>& out_per_target) {
    out_per_target.assign(targets.size(), {});
    if (targets.empty() || max_ops < 3 || h_K_.empty()) return;
    cuda_check(cudaSetDevice(gpu_id_), "cudaSetDevice");

    const int n_t = std::min<int>(static_cast<int>(targets.size()), static_cast<int>(kMaxBatchTargets));
    const int n_k = static_cast<int>(h_K_.size());
    const int n_d1 = static_cast<int>(h_D1_.size());
    const int blk = 256;

    std::vector<std::unordered_set<uint64_t>> seen_hashes(static_cast<size_t>(n_t));

    auto harvest_batch_qr = [&](bool is_d2,
                                const std::vector<ShiftTarget>* sh_vec,
                                const std::vector<int>* orig_t_map) {
        cuda_check(cudaDeviceSynchronize(), "qr batch sync");
        uint32_t raw_n = 0U;
        cuda_check(cudaMemcpy(&raw_n, impl_->d_qr_hit_count, sizeof(uint32_t), cudaMemcpyDeviceToHost), "D2H qr_batch_count");
        uint32_t capped = std::min(raw_n, kMaxQRHits);
        if (is_d2) stats_.qr_d2_hits += capped;
        else stats_.qr_d1_hits += capped;
        if (capped == 0U) return;

        std::vector<QRHitRec> hits(capped);
        cuda_check(cudaMemcpy(hits.data(), impl_->d_qr_hits, static_cast<size_t>(capped) * sizeof(QRHitRec), cudaMemcpyDeviceToHost), "D2H qr_batch_hits");

        std::sort(hits.begin(), hits.end(), [&](const QRHitRec& a, const QRHitRec& b) {
            int qa = (a.q == a.u ? 0 : static_cast<int>(a.q_tier));
            int ra = (a.r == 0ULL || a.r == a.u || a.r == a.q ? 0 : static_cast<int>(a.r_tier));
            int exa = (sh_vec != nullptr && a.t_idx < sh_vec->size()) ? static_cast<int>((*sh_vec)[a.t_idx].extra_ops) : 0;
            int ca = static_cast<int>(a.u_cost) + qa + ra + (a.r == 0ULL ? 1 : 2) + exa;
            int qb = (b.q == b.u ? 0 : static_cast<int>(b.q_tier));
            int rb = (b.r == 0ULL || b.r == b.u || b.r == b.q ? 0 : static_cast<int>(b.r_tier));
            int exb = (sh_vec != nullptr && b.t_idx < sh_vec->size()) ? static_cast<int>((*sh_vec)[b.t_idx].extra_ops) : 0;
            int cb = static_cast<int>(b.u_cost) + qb + rb + (b.r == 0ULL ? 1 : 2) + exb;
            if (ca != cb) return ca < cb;
            return a.t_idx < b.t_idx;
        });

        for (const auto& hr : hits) {
            int tid = -1;
            const ShiftTarget* sh = nullptr;
            if (sh_vec != nullptr && orig_t_map != nullptr) {
                if (hr.t_idx >= sh_vec->size() || hr.t_idx >= orig_t_map->size()) continue;
                sh = &((*sh_vec)[hr.t_idx]);
                tid = (*orig_t_map)[hr.t_idx];
            } else {
                if (hr.t_idx >= static_cast<uint16_t>(n_t)) continue;
                tid = static_cast<int>(hr.t_idx);
            }
            if (tid < 0 || tid >= n_t) continue;

            auto& bucket = out_per_target[tid];
            if (static_cast<int>(bucket.size()) >= cfg.max_chains_out) continue;

            uint64_t T = targets[tid];
            CandidateChain ch;
            if (!reconstruct_qr_hit_host(*this, h_K_, value_limit_, d3_active_, hr, T, sh, max_ops, ch)) {
                continue;
            }
            uint64_t h = 0x55aa33cc77ee1199ULL;
            for (const auto& s : ch.steps) h = splitmix64(h ^ s.out ^ (static_cast<uint64_t>(s.op) << 60));
            if (!seen_hashes[tid].insert(h).second) continue;

            ++stats_.qr_verified_chains;
            if (ch.is_overshoot_qr) { ++stats_.overshoot_qr_hits; ++stats_.overshoot_qr_chains; }
            if (ch.is_factor_down) { ++stats_.factor_down_hits; ++stats_.factor_down_chains; }
            if (ch.is_anchor_shift) { ++stats_.anchor_shift_hits; ++stats_.anchor_shift_chains; }
            int cb = std::clamp(ch.net_ops, 0, 9);
            ++stats_.qr_by_cost[cb];
            int tb = static_cast<int>(ch.qr_u_tier) * 9 + static_cast<int>(ch.qr_q_tier) * 3 + static_cast<int>(ch.qr_r_tier);
            if (tb >= 0 && tb < 27) ++stats_.qr_by_tier[tb];
            bucket.push_back(std::move(ch));
        }
    };

    // Pass 1: k_stream_qr_d1 across ALL n_t targets + v6.4 Small-Divisor Factor-Down lifts simultaneously (< 3 ms!)
    if (cfg.enable_qr_d1 && (n_k + n_d1) > 0) {
        auto t0 = std::chrono::steady_clock::now();
        ++stats_.qr_d1_calls;

        std::vector<ShiftTarget> h_sh;
        std::vector<int> orig_t_map;
        h_sh.reserve(kMaxShiftTargets);
        orig_t_map.reserve(kMaxShiftTargets);

        for (int i = 0; i < n_t; ++i) {
            h_sh.push_back(ShiftTarget{targets[i], 0ULL, 0U, 0U, 0U, 0U});
            orig_t_map.push_back(i);
        }

        // v6.4 Factor-Down Lift: append T' = T * d <= value_limit for small d in K (and small d in D1 [2..64])
        if (cfg.enable_overshoot_qr && max_ops >= 4) {
            int max_fd_t = std::min(n_t, 12);
            for (int i = 0; i < max_fd_t && h_sh.size() < kMaxShiftTargets; ++i) {
                uint64_t T = targets[i];
                int k_added = 0;
                for (int ki = 0; ki < n_k && k_added < 3 && h_sh.size() < kMaxShiftTargets; ++ki) {
                    uint64_t d = h_K_[ki];
                    if (d < 2ULL) continue;
                    uint64_t prod = 0ULL;
                    if (mul_le_limit(T, d, value_limit_, prod)) {
                        h_sh.push_back(ShiftTarget{prod, d, 0U, static_cast<uint16_t>(ki), 2U, 1U});
                        orig_t_map.push_back(i);
                        ++k_added;
                    }
                }
                if (max_ops >= 5 && i < 8) {
                    int d1_added = 0;
                    for (int di = 0; di < n_d1 && d1_added < 2 && h_sh.size() < kMaxShiftTargets; ++di) {
                        uint64_t d = h_D1_[di];
                        if (d < 2ULL) continue;
                        if (d > 64ULL) break;
                        uint64_t prod = 0ULL;
                        if (mul_le_limit(T, d, value_limit_, prod)) {
                            h_sh.push_back(ShiftTarget{prod, d, static_cast<uint32_t>(di), 0U, 6U, 2U});
                            orig_t_map.push_back(i);
                            ++d1_added;
                        }
                    }
                }
            }
        }

        cuda_check(cudaMemcpy(impl_->d_qr_shifts, h_sh.data(), h_sh.size() * sizeof(ShiftTarget), cudaMemcpyHostToDevice), "H2D qr_batch_sh");
        cuda_check(cudaMemset(impl_->d_qr_per_t, 0, h_sh.size() * sizeof(uint32_t)), "zero qr per_t 1");
        cuda_check(cudaMemset(impl_->d_qr_hit_count, 0, sizeof(uint32_t)), "zero qr batch hits 1");

        int tot = n_k + n_d1;
        int grd = (tot + blk - 1) / blk;
        k_stream_qr_d1<<<grd, blk>>>(
            impl_->d_k_vals, n_k, impl_->d_d1_vals, n_d1,
            impl_->d_qr_shifts, static_cast<int>(h_sh.size()), value_limit_, max_ops, cfg.enable_overshoot_qr,
            impl_->d_k_ht, impl_->d_d1_ht_keys, impl_->d_d1_ht_vals,
            impl_->d_bloom, bloom_blocks_, impl_->d_qr_per_t, impl_->d_qr_hits, impl_->d_qr_hit_count);
        harvest_batch_qr(false, &h_sh, &orig_t_map);

        auto t1 = std::chrono::steady_clock::now();
        stats_.qr_d1_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
    }

    // Pass 2: k_stream_qr_d2 across prioritized batch of remaining targets
    if (cfg.enable_qr_d2 && max_ops >= 4 && n_d1 > 0) {
        auto t0 = std::chrono::steady_clock::now();
        ++stats_.qr_d2_calls;

        int n_t_d2 = n_t;
        if (!d3_active_ && cfg.max_d2_work > 0ULL) {
            uint64_t grid_work = static_cast<uint64_t>(n_d1) * static_cast<uint64_t>(n_k);
            if (grid_work > 0ULL && grid_work * static_cast<uint64_t>(n_t_d2) > cfg.max_d2_work) {
                n_t_d2 = std::max<int>(1, static_cast<int>(cfg.max_d2_work / grid_work));
            }
        }
        uint64_t max_T = 0ULL;
        for (int i = 0; i < n_t_d2; ++i) max_T = std::max(max_T, targets[i]);

        cuda_check(cudaMemcpy(impl_->d_qr_targets, targets.data(), static_cast<size_t>(n_t_d2) * sizeof(uint64_t), cudaMemcpyHostToDevice), "H2D qr_batch_t");
        cuda_check(cudaMemset(impl_->d_qr_per_t, 0, static_cast<size_t>(n_t_d2) * sizeof(uint32_t)), "zero qr per_t 2");
        cuda_check(cudaMemset(impl_->d_qr_hit_count, 0, sizeof(uint32_t)), "zero qr batch hits 2");

        if (d3_active_ && !h_D2_mat_.empty()) {
            int n_d2 = static_cast<int>(h_D2_mat_.size());
            int grd = (n_d2 + blk - 1) / blk;
            k_stream_qr_d2_mat<<<grd, blk>>>(
                impl_->d_d2_mat, n_d2, impl_->d_qr_targets, n_t_d2, max_T, value_limit_, max_ops, cfg.enable_overshoot_qr,
                impl_->d_k_ht, impl_->d_d1_ht_keys, impl_->d_d1_ht_vals,
                impl_->d_bloom, bloom_blocks_, impl_->d_qr_per_t, impl_->d_qr_hits, impl_->d_qr_hit_count);
        } else {
            uint64_t tot = static_cast<uint64_t>(n_d1) * static_cast<uint64_t>(n_k);
            int grd = static_cast<int>((tot + blk - 1) / blk);
            k_stream_qr_d2<<<grd, blk>>>(
                impl_->d_d1_vals, n_d1, impl_->d_k_vals, impl_->d_k_fd, n_k,
                impl_->d_qr_targets, n_t_d2, max_T, value_limit_, max_ops, cfg.enable_overshoot_qr,
                impl_->d_k_ht, impl_->d_d1_ht_keys, impl_->d_d1_ht_vals,
                impl_->d_bloom, bloom_blocks_, impl_->d_qr_per_t, impl_->d_qr_hits, impl_->d_qr_hit_count);
        }
        harvest_batch_qr(true, nullptr, nullptr);

        auto t1 = std::chrono::steady_clock::now();
        stats_.qr_d2_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
    }

    for (auto& bucket : out_per_target) {
        std::sort(bucket.begin(), bucket.end(), [](const CandidateChain& a, const CandidateChain& b) {
            return a.net_ops < b.net_ops;
        });
    }
}

void GpuRegBeamEngine::run_anchor_shift_qr_batch(
    const std::vector<uint64_t>& targets,
    int max_ops,
    const QRConfig& cfg,
    std::vector<std::vector<CandidateChain>>& out_per_target) {
    out_per_target.assign(targets.size(), {});
    if (!cfg.enable_anchor_shift || targets.empty() || max_ops < 3 || h_K_.empty()) return;
    cuda_check(cudaSetDevice(gpu_id_), "cudaSetDevice");

    const int n_t = std::min<int>(static_cast<int>(targets.size()), 12);
    const int n_k = static_cast<int>(h_K_.size());
    const int n_d1 = static_cast<int>(h_D1_.size());
    if (n_k + n_d1 == 0) return;

    int max_t_bits = 0;
    for (int i = 0; i < n_t; ++i) max_t_bits = std::max(max_t_bits, bit_len(targets[i]));
    const int high_bit_thresh = std::max(10, max_t_bits - 12);

    // Collect top high-bit registers H in K_high (sorted descending from h_K_)
    std::vector<int> k_high_indices;
    k_high_indices.reserve(16U);
    for (int ki = n_k - 1; ki >= 0 && k_high_indices.size() < 16U; --ki) {
        if (bit_len(h_K_[ki]) >= high_bit_thresh) {
            k_high_indices.push_back(ki);
        }
    }
    if (k_high_indices.empty()) {
        for (int ki = n_k - 1; ki >= 0 && k_high_indices.size() < 8U; --ki) {
            if (h_K_[ki] >= 2ULL) k_high_indices.push_back(ki);
        }
    }
    if (k_high_indices.empty()) return;

    struct AnchorShiftCand {
        ShiftTarget sh;
        int orig_t;
        int res_bits;
    };
    std::vector<AnchorShiftCand> cands;
    cands.reserve(static_cast<size_t>(n_t) * k_high_indices.size() * 2U);
    std::unordered_set<uint64_t> seen_tp;

    for (int ti = 0; ti < n_t; ++ti) {
        uint64_t T = targets[ti];
        for (int ki : k_high_indices) {
            uint64_t H = h_K_[ki];
            if (H == 0ULL || H == T) continue;
            if (T > H) {
                uint64_t tp = T - H;
                uint64_t key = splitmix64(tp) ^ (static_cast<uint64_t>(ti) * 0x9e3779b97f4a7c15ULL);
                if (tp >= 2ULL && seen_tp.insert(key).second) {
                    cands.push_back(AnchorShiftCand{
                        ShiftTarget{tp, H, 0U, static_cast<uint16_t>(ki), 7U, 1U}, ti, bit_len(tp)});
                }
            } else {
                uint64_t tp = H - T;
                uint64_t key = splitmix64(tp) ^ (static_cast<uint64_t>(ti) * 0x9e3779b97f4a7c15ULL);
                if (tp >= 2ULL && seen_tp.insert(key).second) {
                    cands.push_back(AnchorShiftCand{
                        ShiftTarget{tp, H, 0U, static_cast<uint16_t>(ki), 9U, 1U}, ti, bit_len(tp)});
                }
            }
            if (T <= value_limit_ - H) {
                uint64_t tp = T + H;
                uint64_t key = splitmix64(tp) ^ (static_cast<uint64_t>(ti) * 0x9e3779b97f4a7c15ULL);
                if (tp >= 2ULL && seen_tp.insert(key).second) {
                    cands.push_back(AnchorShiftCand{
                        ShiftTarget{tp, H, 0U, static_cast<uint16_t>(ki), 8U, 1U}, ti, bit_len(tp)});
                }
            }
        }
    }
    if (cands.empty()) return;

    std::sort(cands.begin(), cands.end(), [](const AnchorShiftCand& a, const AnchorShiftCand& b) {
        if (a.res_bits != b.res_bits) return a.res_bits < b.res_bits;
        if (a.orig_t != b.orig_t) return a.orig_t < b.orig_t;
        return a.sh.T_prime < b.sh.T_prime;
    });
    if (cands.size() > kMaxShiftTargets) cands.resize(kMaxShiftTargets);

    std::vector<ShiftTarget> h_sh;
    std::vector<int> orig_t_map;
    h_sh.reserve(cands.size());
    orig_t_map.reserve(cands.size());
    for (const auto& c : cands) {
        h_sh.push_back(c.sh);
        orig_t_map.push_back(c.orig_t);
    }

    auto t0 = std::chrono::steady_clock::now();
    ++stats_.qr_d1_calls;

    const int blk = 256;
    cuda_check(cudaMemcpy(impl_->d_qr_shifts, h_sh.data(), h_sh.size() * sizeof(ShiftTarget), cudaMemcpyHostToDevice), "H2D anchor_shifts");
    cuda_check(cudaMemset(impl_->d_qr_per_t, 0, h_sh.size() * sizeof(uint32_t)), "zero anchor per_t");
    cuda_check(cudaMemset(impl_->d_qr_hit_count, 0, sizeof(uint32_t)), "zero anchor hits");

    int tot = n_k + n_d1;
    int grd = (tot + blk - 1) / blk;
    k_stream_qr_d1<<<grd, blk>>>(
        impl_->d_k_vals, n_k, impl_->d_d1_vals, n_d1,
        impl_->d_qr_shifts, static_cast<int>(h_sh.size()), value_limit_, max_ops, cfg.enable_overshoot_qr,
        impl_->d_k_ht, impl_->d_d1_ht_keys, impl_->d_d1_ht_vals,
        impl_->d_bloom, bloom_blocks_, impl_->d_qr_per_t, impl_->d_qr_hits, impl_->d_qr_hit_count);

    cuda_check(cudaDeviceSynchronize(), "anchor shift sync");
    uint32_t raw_n = 0U;
    cuda_check(cudaMemcpy(&raw_n, impl_->d_qr_hit_count, sizeof(uint32_t), cudaMemcpyDeviceToHost), "D2H anchor_count");
    uint32_t capped = std::min(raw_n, kMaxQRHits);
    stats_.qr_d1_hits += capped;
    if (capped > 0U) {
        std::vector<QRHitRec> hits(capped);
        cuda_check(cudaMemcpy(hits.data(), impl_->d_qr_hits, static_cast<size_t>(capped) * sizeof(QRHitRec), cudaMemcpyDeviceToHost), "D2H anchor_hits");

        std::sort(hits.begin(), hits.end(), [](const QRHitRec& a, const QRHitRec& b) {
            int ca = qr_hit_est_ops(a);
            int cb = qr_hit_est_ops(b);
            if (ca != cb) return ca < cb;
            return a.t_idx < b.t_idx;
        });

        std::vector<std::unordered_set<uint64_t>> seen_hashes(static_cast<size_t>(n_t));
        for (const auto& hr : hits) {
            if (hr.t_idx >= h_sh.size()) continue;
            int tid = orig_t_map[hr.t_idx];
            auto& bucket = out_per_target[tid];
            if (static_cast<int>(bucket.size()) >= cfg.max_chains_out) continue;

            CandidateChain ch;
            if (!reconstruct_qr_hit_host(*this, h_K_, value_limit_, d3_active_, hr, targets[tid], &h_sh[hr.t_idx], max_ops, ch)) {
                continue;
            }
            uint64_t h = 0x77119933cc55aaeeULL;
            for (const auto& s : ch.steps) h = splitmix64(h ^ s.out ^ (static_cast<uint64_t>(s.op) << 60));
            if (!seen_hashes[tid].insert(h).second) continue;

            ch.is_anchor_shift = true;
            ch.source = MOD_ANCHOR_SHIFT;
            ++stats_.qr_verified_chains;
            ++stats_.anchor_shift_hits;
            ++stats_.anchor_shift_chains;
            if (ch.is_overshoot_qr) { ++stats_.overshoot_qr_hits; ++stats_.overshoot_qr_chains; }
            int cb = std::clamp(ch.net_ops, 0, 9);
            ++stats_.qr_by_cost[cb];
            int tb = static_cast<int>(ch.qr_u_tier) * 9 + static_cast<int>(ch.qr_q_tier) * 3 + static_cast<int>(ch.qr_r_tier);
            if (tb >= 0 && tb < 27) ++stats_.qr_by_tier[tb];
            bucket.push_back(std::move(ch));
        }
    }

    auto t1 = std::chrono::steady_clock::now();
    stats_.qr_d1_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();

    for (auto& bucket : out_per_target) {
        std::sort(bucket.begin(), bucket.end(), [](const CandidateChain& a, const CandidateChain& b) {
            return a.net_ops < b.net_ops;
        });
    }
}
}  // namespace regbeam_v5
