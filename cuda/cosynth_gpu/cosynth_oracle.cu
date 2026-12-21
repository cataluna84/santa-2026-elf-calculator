#include "cosynth_oracle.cuh"

#include <cub/cub.cuh>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <limits>
#include <unordered_set>

namespace cosynth {

namespace {

static_assert(sizeof(unsigned long long) == sizeof(uint64_t), "64-bit ULL required");

#define CUDA_CHECK(call)                                                               \
    do {                                                                               \
        cudaError_t err__ = (call);                                                    \
        if (err__ != cudaSuccess) {                                                    \
            std::fprintf(stderr, "[cosynth CUDA error] %s:%d: %s\n",                   \
                         __FILE__, __LINE__, cudaGetErrorString(err__));               \
            return false;                                                              \
        }                                                                              \
    } while (0)

#define CUDA_CHECK_VOID(call)                                                          \
    do {                                                                               \
        cudaError_t err__ = (call);                                                    \
        if (err__ != cudaSuccess) {                                                    \
            std::fprintf(stderr, "[cosynth CUDA error] %s:%d: %s\n",                   \
                         __FILE__, __LINE__, cudaGetErrorString(err__));               \
            return;                                                                    \
        }                                                                              \
    } while (0)

struct QueryTarget {
    uint64_t val;
    uint16_t target_idx;
    uint8_t div_b_idx;   // 255 = direct T; 0..47 = T * B[div_b_idx]
    uint8_t pad;
};

struct T7BCandidateQ {
    uint64_t q_val;
    uint64_t u1_val;
    uint64_t u2_val;
    uint16_t target_idx;
    uint8_t div_b_idx;
    uint8_t sign;        // 0 = T = q*u1 + u2, 1 = T = q*u1 - u2
    uint8_t u1_cost;
    uint8_t u2_cost;
    uint16_t pad;
};

// ---------------- Device Blocked Bloom Helpers (256-bit / 32-byte blocks) ----------------

__device__ __forceinline__ void bloom256_insert(
    BloomBlock256* __restrict__ blocks,
    uint64_t num_blocks,
    uint64_t v) {
    uint64_t bidx, m0, m1, m2, m3;
    bloom256_hash(v, num_blocks, bidx, m0, m1, m2, m3);
    unsigned long long* w = reinterpret_cast<unsigned long long*>(blocks[bidx].w);
    atomicOr(w + 0, static_cast<unsigned long long>(m0));
    atomicOr(w + 1, static_cast<unsigned long long>(m1));
    atomicOr(w + 2, static_cast<unsigned long long>(m2));
    atomicOr(w + 3, static_cast<unsigned long long>(m3));
}

__device__ __forceinline__ bool bloom256_contains(
    const BloomBlock256* __restrict__ blocks,
    uint64_t num_blocks,
    uint64_t v) {
    uint64_t bidx, m0, m1, m2, m3;
    bloom256_hash(v, num_blocks, bidx, m0, m1, m2, m3);
    const BloomBlock256& blk = blocks[bidx];
    return ((blk.w[0] & m0) == m0) &&
           ((blk.w[1] & m1) == m1) &&
           ((blk.w[2] & m2) == m2) &&
           ((blk.w[3] & m3) == m3);
}

// ---------------- Device Exact Open-Addressing Hash Table (HT_le2) ----------------

__device__ __forceinline__ bool ht_le2_lookup(
    const Le2Slot* __restrict__ ht,
    uint32_t mask,
    uint64_t key,
    uint32_t& out_meta) {
    if (key == 0ULL) return false;
    uint32_t slot = static_cast<uint32_t>(splitmix64(key)) & mask;
    for (uint32_t step = 0; step < 64U; ++step) {
        uint64_t k = ht[slot].key;
        if (k == key) {
            uint32_t m = ht[slot].meta;
            if (m == 0xFFFFFFFFU) return false;
            out_meta = m;
            return true;
        }
        if (k == 0ULL) return false;
        slot = (slot + 1U) & mask;
    }
    return false;
}

__device__ __forceinline__ bool ht_le2_insert_unique(
    Le2Slot* __restrict__ ht,
    uint32_t mask,
    uint64_t key,
    uint32_t& out_slot) {
    if (key == 0ULL) return false;
    uint32_t slot = static_cast<uint32_t>(splitmix64(key)) & mask;
    for (uint32_t step = 0; step < 64U; ++step) {
        unsigned long long* key_ptr = reinterpret_cast<unsigned long long*>(&ht[slot].key);
        unsigned long long old = atomicCAS(key_ptr, 0ULL, static_cast<unsigned long long>(key));
        if (old == 0ULL) {
            out_slot = slot;
            return true;
        }
        if (static_cast<uint64_t>(old) == key) {
            return false;
        }
        slot = (slot + 1U) & mask;
    }
    return false;
}

// ---------------- Kernels: HT_le2, D2, and 10 GiB D3 Blocked Bloom ----------------

__global__ void kernel_insert_b_d1(
    const uint64_t* __restrict__ d_bank,
    int n_bank,
    const D1Entry* __restrict__ d_d1,
    uint32_t n_d1,
    Le2Slot* __restrict__ ht,
    uint32_t ht_mask,
    BloomBlock256* __restrict__ bloom_d2,
    uint64_t num_blocks_d2) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < static_cast<uint32_t>(n_bank)) {
        uint64_t v = d_bank[tid];
        uint32_t slot = 0;
        if (ht_le2_insert_unique(ht, ht_mask, v, slot)) {
            ht[slot].meta = pack_le2_meta(0U, tid);
        }
        bloom256_insert(bloom_d2, num_blocks_d2, v);
    } else {
        uint32_t idx = tid - static_cast<uint32_t>(n_bank);
        if (idx < n_d1) {
            uint64_t v = d_d1[idx].val;
            uint32_t slot = 0;
            if (ht_le2_insert_unique(ht, ht_mask, v, slot)) {
                ht[slot].meta = pack_le2_meta(1U, idx);
            }
            bloom256_insert(bloom_d2, num_blocks_d2, v);
        }
    }
}

__device__ __forceinline__ void emit_d2_candidate(
    uint64_t v,
    uint32_t u_idx,
    uint8_t b_idx,
    uint8_t dir,
    Le2Slot* __restrict__ ht,
    uint32_t ht_mask,
    D2Entry* __restrict__ d_d2,
    uint32_t max_d2,
    uint32_t* __restrict__ d_d2_count,
    BloomBlock256* __restrict__ bloom_d2,
    uint64_t num_blocks_d2) {
    uint32_t slot = 0;
    if (!ht_le2_insert_unique(ht, ht_mask, v, slot)) return;
    uint32_t pos = atomicAdd(d_d2_count, 1U);
    if (pos < max_d2) {
        D2Entry e{};
        e.val = v;
        e.u_idx = u_idx;
        e.b_idx = b_idx;
        e.dir = dir;
        e.pad = 0U;
        d_d2[pos] = e;
        ht[slot].meta = pack_le2_meta(2U, pos);
        bloom256_insert(bloom_d2, num_blocks_d2, v);
    } else {
        ht[slot].meta = 0xFFFFFFFFU;
    }
}

__global__ void kernel_build_d2(
    const uint64_t* __restrict__ d_bank,
    int n_bank,
    const D1Entry* __restrict__ d_d1,
    uint32_t n_d1,
    uint64_t value_limit,
    Le2Slot* __restrict__ ht,
    uint32_t ht_mask,
    D2Entry* __restrict__ d_d2,
    uint32_t max_d2,
    uint32_t* __restrict__ d_d2_count,
    BloomBlock256* __restrict__ bloom_d2,
    uint64_t num_blocks_d2) {
    __shared__ uint64_t s_bank[kMaxBank];
    if (threadIdx.x < static_cast<unsigned>(n_bank)) {
        s_bank[threadIdx.x] = d_bank[threadIdx.x];
    }
    __syncthreads();

    uint32_t u_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (u_idx >= n_d1) return;
    uint64_t u = d_d1[u_idx].val;
    uint64_t out = 0ULL;

    // Self ops: 2*u and u*u
    if (add_le_limit(u, u, value_limit, out)) {
        emit_d2_candidate(out, u_idx, 0U, D2_U_DBL, ht, ht_mask, d_d2, max_d2, d_d2_count, bloom_d2, num_blocks_d2);
    }
    if (u >= 2ULL && mul_le_limit(u, u, value_limit, out)) {
        emit_d2_candidate(out, u_idx, 0U, D2_U_SQ, ht, ht_mask, d_d2, max_d2, d_d2_count, bloom_d2, num_blocks_d2);
    }

    // D1 op B
    for (int bi = 0; bi < n_bank; ++bi) {
        uint64_t b = s_bank[bi];
        if (add_le_limit(u, b, value_limit, out)) {
            emit_d2_candidate(out, u_idx, static_cast<uint8_t>(bi), D2_U_ADD_B, ht, ht_mask, d_d2, max_d2, d_d2_count, bloom_d2, num_blocks_d2);
        }
        if (u > b) {
            emit_d2_candidate(u - b, u_idx, static_cast<uint8_t>(bi), D2_U_SUB_B, ht, ht_mask, d_d2, max_d2, d_d2_count, bloom_d2, num_blocks_d2);
        } else if (b > u) {
            emit_d2_candidate(b - u, u_idx, static_cast<uint8_t>(bi), D2_B_SUB_U, ht, ht_mask, d_d2, max_d2, d_d2_count, bloom_d2, num_blocks_d2);
        }
        if (u >= 2ULL && b >= 2ULL && mul_le_limit(u, b, value_limit, out)) {
            emit_d2_candidate(out, u_idx, static_cast<uint8_t>(bi), D2_U_MUL_B, ht, ht_mask, d_d2, max_d2, d_d2_count, bloom_d2, num_blocks_d2);
        }
        if (b >= 2ULL && u > b && (u % b) == 0ULL) {
            emit_d2_candidate(u / b, u_idx, static_cast<uint8_t>(bi), D2_U_DIV_B, ht, ht_mask, d_d2, max_d2, d_d2_count, bloom_d2, num_blocks_d2);
        }
        if (u >= 2ULL && b > u && (b % u) == 0ULL) {
            emit_d2_candidate(b / u, u_idx, static_cast<uint8_t>(bi), D2_B_DIV_U, ht, ht_mask, d_d2, max_d2, d_d2_count, bloom_d2, num_blocks_d2);
        }
    }
}

__global__ void kernel_fill_d3_bloom_le2(
    const uint64_t* __restrict__ d_bank,
    int n_bank,
    const D1Entry* __restrict__ d_d1,
    uint32_t n_d1,
    const D2Entry* __restrict__ d_d2,
    uint32_t n_d2,
    BloomBlock256* __restrict__ bloom_d3,
    uint64_t num_blocks_d3) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t tot = static_cast<uint32_t>(n_bank) + n_d1 + n_d2;
    if (tid >= tot) return;
    uint64_t v = 0ULL;
    if (tid < static_cast<uint32_t>(n_bank)) {
        v = d_bank[tid];
    } else if (tid < static_cast<uint32_t>(n_bank) + n_d1) {
        v = d_d1[tid - static_cast<uint32_t>(n_bank)].val;
    } else {
        v = d_d2[tid - static_cast<uint32_t>(n_bank) - n_d1].val;
    }
    bloom256_insert(bloom_d3, num_blocks_d3, v);
}

__global__ void kernel_fill_d3_bloom(
    const uint64_t* __restrict__ d_bank,
    int n_bank,
    const D2Entry* __restrict__ d_d2,
    uint32_t n_d2,
    uint64_t value_limit,
    BloomBlock256* __restrict__ bloom_d3,
    uint64_t num_blocks_d3,
    unsigned long long* __restrict__ d_insert_count) {
    __shared__ uint64_t s_bank[kMaxBank];
    if (threadIdx.x < static_cast<unsigned>(n_bank)) {
        s_bank[threadIdx.x] = d_bank[threadIdx.x];
    }
    __syncthreads();

    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_d2) return;
    uint64_t w = d_d2[idx].val;
    uint64_t out = 0ULL;
    uint32_t local_cnt = 0U;

    if (add_le_limit(w, w, value_limit, out)) {
        bloom256_insert(bloom_d3, num_blocks_d3, out);
        ++local_cnt;
    }
    if (w >= 2ULL && mul_le_limit(w, w, value_limit, out)) {
        bloom256_insert(bloom_d3, num_blocks_d3, out);
        ++local_cnt;
    }

    for (int bi = 0; bi < n_bank; ++bi) {
        uint64_t b = s_bank[bi];
        if (add_le_limit(w, b, value_limit, out)) {
            bloom256_insert(bloom_d3, num_blocks_d3, out);
            ++local_cnt;
        }
        if (w > b) {
            bloom256_insert(bloom_d3, num_blocks_d3, w - b);
            ++local_cnt;
        } else if (b > w) {
            bloom256_insert(bloom_d3, num_blocks_d3, b - w);
            ++local_cnt;
        }
        if (w >= 2ULL && b >= 2ULL && mul_le_limit(w, b, value_limit, out)) {
            bloom256_insert(bloom_d3, num_blocks_d3, out);
            ++local_cnt;
        }
        if (b >= 2ULL && w > b && (w % b) == 0ULL) {
            bloom256_insert(bloom_d3, num_blocks_d3, w / b);
            ++local_cnt;
        }
        if (w >= 2ULL && b > w && (b % w) == 0ULL) {
            bloom256_insert(bloom_d3, num_blocks_d3, b / w);
            ++local_cnt;
        }
    }

    // Warp-aggregated counter update to avoid global atomic contention
    for (int off = 16; off > 0; off >>= 1) {
        local_cnt += __shfl_down_sync(0xFFFFFFFFU, local_cnt, off);
    }
    if ((threadIdx.x & 31U) == 0U && local_cnt > 0U) {
        atomicAdd(d_insert_count, static_cast<unsigned long long>(local_cnt));
    }
}

__global__ void kernel_measure_bloom_fpr(
    const BloomBlock256* __restrict__ bloom,
    uint64_t num_blocks,
    uint32_t n_probes,
    uint64_t seed,
    uint32_t* __restrict__ d_hits) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_probes) return;
    // Generate pseudo-random 60-bit odd probe values unlikely to collide with real D3
    uint64_t v = (splitmix64(seed + static_cast<uint64_t>(tid) * 0x9e3779b97f4a7c15ULL) & ((1ULL << 60) - 1ULL)) | (1ULL << 59) | 1ULL;
    if (bloom256_contains(bloom, num_blocks, v)) {
        atomicAdd(d_hits, 1U);
    }
}

// ---------------- Phase 1 Ultra-Fast Bank Evaluator (D2 Bloom + HT_le2, <10ms) ----------------

__global__ void kernel_eval_bank_fast_d2(
    const QueryTarget* __restrict__ d_queries,
    int n_queries,
    const D2Entry* __restrict__ d_d2,
    uint32_t n_d2,
    uint32_t d2_stride,
    const Le2Slot* __restrict__ ht,
    uint32_t ht_mask,
    const BloomBlock256* __restrict__ bloom_d2,
    uint64_t num_blocks_d2,
    uint64_t value_limit,
    uint32_t* __restrict__ d_best_cost) {
    int qidx = static_cast<int>(blockIdx.y);
    if (qidx >= n_queries) return;
    QueryTarget qt = d_queries[qidx];
    uint64_t T = qt.val;
    uint32_t tidx = qt.target_idx;
    uint32_t div_extra = (qt.div_b_idx == 255U) ? 0U : 1U;

    // Thread 0 checks direct HT_le2 membership
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        uint32_t meta = 0;
        if (ht_le2_lookup(ht, ht_mask, T, meta)) {
            uint32_t c = static_cast<uint32_t>(unpack_le2_cost(meta)) + div_extra;
            atomicMin(&d_best_cost[tidx], c);
        }
    }

    uint32_t gtid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t d2_i = gtid * d2_stride;
    if (d2_i >= n_d2) return;
    uint64_t m = d_d2[d2_i].val;
    if (m < 2ULL || m >= T) return;

    uint32_t cur_best = d_best_cost[tidx];
    if (cur_best <= 3U + div_extra) return;

    uint64_t q = T / m;
    uint64_t r = T - q * m;
    uint32_t meta = 0;

    if (r == 0ULL) {
        if (ht_le2_lookup(ht, ht_mask, q, meta)) {
            uint32_t c = static_cast<uint32_t>(unpack_le2_cost(meta)) + 2U + 1U + div_extra;
            atomicMin(&d_best_cost[tidx], c);
        }
        return;
    }

    // Check T = q * m + r
    if (bloom256_contains(bloom_d2, num_blocks_d2, r)) {
        if (ht_le2_lookup(ht, ht_mask, r, meta)) {
            uint32_t rc = unpack_le2_cost(meta);
            if (bloom256_contains(bloom_d2, num_blocks_d2, q)) {
                uint32_t qm = 0;
                if (ht_le2_lookup(ht, ht_mask, q, qm)) {
                    uint32_t qc = unpack_le2_cost(qm);
                    uint32_t c = qc + 2U + rc + 2U + div_extra;
                    atomicMin(&d_best_cost[tidx], c);
                }
            }
        }
    }

    // Check T = (q+1) * m - (m - r)
    uint64_t r2 = m - r;
    uint64_t q1 = q + 1ULL;
    uint64_t prod = 0ULL;
    if (mul_le_limit(q1, m, value_limit, prod) && bloom256_contains(bloom_d2, num_blocks_d2, r2)) {
        if (ht_le2_lookup(ht, ht_mask, r2, meta)) {
            uint32_t rc = unpack_le2_cost(meta);
            if (bloom256_contains(bloom_d2, num_blocks_d2, q1)) {
                uint32_t qm = 0;
                if (ht_le2_lookup(ht, ht_mask, q1, qm)) {
                    uint32_t qc = unpack_le2_cost(qm);
                    uint32_t c = qc + 2U + rc + 2U + div_extra;
                    atomicMin(&d_best_cost[tidx], c);
                }
            }
        }
    }
}

// ---------------- High-Density Single-Target Template Kernels ----------------

__device__ __forceinline__ void record_single_hit(
    SingleHit* __restrict__ d_hits,
    uint32_t max_hits,
    uint32_t* __restrict__ d_hit_count,
    uint32_t* __restrict__ d_per_target_cnt,
    const SingleHit& h) {
    uint32_t bucket = (h.est_cost <= 7U) ? 0U : 1U;
    uint32_t cap = (bucket == 0U) ? 48U : 24U;
    uint32_t tc = atomicAdd(&d_per_target_cnt[static_cast<uint32_t>(h.target_idx) * 2U + bucket], 1U);
    if (tc >= cap) return;
    uint32_t pos = atomicAdd(d_hit_count, 1U);
    if (pos < max_hits) {
        d_hits[pos] = h;
    }
}

// Sweeps M in D2 (and optionally B U D1) against QueryTargets (direct + Exact-Div T*b):
//   T6:  q(le2) * m(le2) +- r(le1/le2)
//   T7A: q(D3)  * m(le2) +- r(le1/le2)  AND  q(le2) * m(le2) +- r(D3)
__global__ void kernel_probe_t6_t7a(
    const QueryTarget* __restrict__ d_queries,
    int n_queries,
    const D2Entry* __restrict__ d_d2,
    uint32_t n_d2,
    const Le2Slot* __restrict__ ht,
    uint32_t ht_mask,
    const BloomBlock256* __restrict__ bloom_d3,
    uint64_t num_blocks_d3,
    uint64_t value_limit,
    SingleHit* __restrict__ d_hits,
    uint32_t max_hits,
    uint32_t* __restrict__ d_hit_count,
    uint32_t* __restrict__ d_per_target_cnt) {
    int qidx = static_cast<int>(blockIdx.y);
    if (qidx >= n_queries) return;
    QueryTarget qt = d_queries[qidx];
    uint64_t T = qt.val;
    uint32_t div_extra = (qt.div_b_idx == 255U) ? 0U : 1U;

    uint32_t d2_i = blockIdx.x * blockDim.x + threadIdx.x;
    if (d2_i >= n_d2) return;
    uint64_t m = d_d2[d2_i].val;
    if (m < 2ULL || m >= T) return;

    uint64_t q = T / m;
    uint64_t r = T - q * m;

    // Exact product T = q * m
    if (r == 0ULL) {
        uint32_t qm = 0;
        if (ht_le2_lookup(ht, ht_mask, q, qm)) {
            SingleHit h{};
            h.q_val = q; h.m_val = m; h.r_val = 0ULL; h.aux_val = 0ULL;
            h.target_idx = qt.target_idx; h.tpl = TPL_T6_D2xD2_PM_D1;
            h.sign = 0U; h.aux_sign = 0U; h.div_b_idx = qt.div_b_idx;
            h.est_cost = static_cast<uint8_t>(unpack_le2_cost(qm) + 2U + 1U + div_extra);
            record_single_hit(d_hits, max_hits, d_hit_count, d_per_target_cnt, h);
        } else if (bloom256_contains(bloom_d3, num_blocks_d3, q)) {
            SingleHit h{};
            h.q_val = q; h.m_val = m; h.r_val = 0ULL; h.aux_val = 0ULL;
            h.target_idx = qt.target_idx; h.tpl = TPL_T7A_D3xD2_PM_D1;
            h.sign = 0U; h.aux_sign = 0U; h.div_b_idx = qt.div_b_idx;
            h.est_cost = static_cast<uint8_t>(3U + 2U + 1U + div_extra);
            record_single_hit(d_hits, max_hits, d_hit_count, d_per_target_cnt, h);
        }
        return;
    }

    // Check both signs: sign=0 (q*m + r) and sign=1 ((q+1)*m - (m-r))
    for (int s = 0; s < 2; ++s) {
        uint64_t qq = (s == 0) ? q : (q + 1ULL);
        uint64_t rr = (s == 0) ? r : (m - r);
        if (qq < 2ULL || rr == 0ULL) continue;
        if (s == 1) {
            uint64_t prod = 0ULL;
            if (!mul_le_limit(qq, m, value_limit, prod)) continue;
        }

        uint32_t rm = 0;
        bool r_in_le2 = ht_le2_lookup(ht, ht_mask, rr, rm);
        if (r_in_le2) {
            uint32_t rc = unpack_le2_cost(rm);
            uint32_t qm = 0;
            if (ht_le2_lookup(ht, ht_mask, qq, qm)) {
                uint32_t qc = unpack_le2_cost(qm);
                SingleHit h{};
                h.q_val = qq; h.m_val = m; h.r_val = rr; h.aux_val = 0ULL;
                h.target_idx = qt.target_idx;
                h.tpl = TPL_T6_D2xD2_PM_D1;
                h.sign = static_cast<uint8_t>(s);
                h.aux_sign = 0U;
                h.div_b_idx = qt.div_b_idx;
                h.est_cost = static_cast<uint8_t>(qc + 2U + rc + 2U + div_extra);
                record_single_hit(d_hits, max_hits, d_hit_count, d_per_target_cnt, h);
            } else if (bloom256_contains(bloom_d3, num_blocks_d3, qq)) {
                SingleHit h{};
                h.q_val = qq; h.m_val = m; h.r_val = rr; h.aux_val = 0ULL;
                h.target_idx = qt.target_idx;
                h.tpl = (rc <= 1U) ? TPL_T7A_D3xD2_PM_D1 : TPL_T7A_D3xD2_PM_D2;
                h.sign = static_cast<uint8_t>(s);
                h.aux_sign = 0U;
                h.div_b_idx = qt.div_b_idx;
                h.est_cost = static_cast<uint8_t>(3U + 2U + rc + 2U + div_extra);
                record_single_hit(d_hits, max_hits, d_hit_count, d_per_target_cnt, h);
            }
        } else {
            uint32_t qm = 0;
            if (ht_le2_lookup(ht, ht_mask, qq, qm)) {
                if (bloom256_contains(bloom_d3, num_blocks_d3, rr)) {
                    uint32_t qc = unpack_le2_cost(qm);
                    SingleHit h{};
                    h.q_val = qq; h.m_val = m; h.r_val = rr; h.aux_val = 0ULL;
                    h.target_idx = qt.target_idx;
                    h.tpl = TPL_T7A_D2xD2_PM_D3;
                    h.sign = static_cast<uint8_t>(s);
                    h.aux_sign = 0U;
                    h.div_b_idx = qt.div_b_idx;
                    h.est_cost = static_cast<uint8_t>(qc + 2U + 3U + 2U + div_extra);
                    record_single_hit(d_hits, max_hits, d_hit_count, d_per_target_cnt, h);
                }
            }
        }
    }
}

// FastDiv64 kernel over (u1 in B U D1) x (u2 in B U D1):
//   - Direct hits: T = q(le3) * u1(le1) +- u2(le1)  [<= 6 ops, covers u2 > u1 too!]
//   - Queues surviving exact-div quotients Q = (T +- u2) / u1 for T7B (D2+-D2)*D1+-D1!
__global__ void kernel_probe_t7b_fastdiv(
    const QueryTarget* __restrict__ d_queries,
    int n_queries,
    const FastDiv64* __restrict__ d_fd_le1,
    const uint8_t* __restrict__ d_le1_cost,
    uint32_t n_le1,
    const Le2Slot* __restrict__ ht,
    uint32_t ht_mask,
    const BloomBlock256* __restrict__ bloom_d3,
    uint64_t num_blocks_d3,
    uint64_t value_limit,
    SingleHit* __restrict__ d_hits,
    uint32_t max_hits,
    uint32_t* __restrict__ d_hit_count,
    uint32_t* __restrict__ d_per_target_cnt,
    T7BCandidateQ* __restrict__ d_cand_q,
    uint32_t max_cand_q,
    uint32_t* __restrict__ d_cand_q_count,
    uint32_t* __restrict__ d_cand_per_target,
    bool collect_for_factor) {
    int qidx = static_cast<int>(blockIdx.y);
    if (qidx >= n_queries) return;
    QueryTarget qt = d_queries[qidx];
    uint64_t T = qt.val;
    uint32_t div_extra = (qt.div_b_idx == 255U) ? 0U : 1U;

    uint32_t u1_i = blockIdx.x * blockDim.x + threadIdx.x;
    if (u1_i >= n_le1) return;
    FastDiv64 fd = d_fd_le1[u1_i];
    if (fd.d < 2ULL || fd.d >= T) return;
    uint8_t c1 = d_le1_cost[u1_i];

    // Check exact divisibility T = q * u1 first
    uint64_t q = 0ULL;
    if (fd.try_div(T, q) && q >= 2ULL) {
        uint32_t qm = 0;
        if (ht_le2_lookup(ht, ht_mask, q, qm)) {
            SingleHit h{};
            h.q_val = q; h.m_val = fd.d; h.r_val = 0ULL; h.aux_val = 0ULL;
            h.target_idx = qt.target_idx; h.tpl = TPL_T7B_D3xD1_PM_D1;
            h.sign = 0U; h.aux_sign = 0U; h.div_b_idx = qt.div_b_idx;
            h.est_cost = static_cast<uint8_t>(unpack_le2_cost(qm) + c1 + 1U + div_extra);
            record_single_hit(d_hits, max_hits, d_hit_count, d_per_target_cnt, h);
        } else if (bloom256_contains(bloom_d3, num_blocks_d3, q)) {
            SingleHit h{};
            h.q_val = q; h.m_val = fd.d; h.r_val = 0ULL; h.aux_val = 0ULL;
            h.target_idx = qt.target_idx; h.tpl = TPL_T7B_D3xD1_PM_D1;
            h.sign = 0U; h.aux_sign = 0U; h.div_b_idx = qt.div_b_idx;
            h.est_cost = static_cast<uint8_t>(3U + c1 + 1U + div_extra);
            record_single_hit(d_hits, max_hits, d_hit_count, d_per_target_cnt, h);
        }
    }

    // Check T = q * u1 +- u2 for u2 in B U D1 (bounded at 2048 u2 for blazing latency)
    uint32_t u2_lim = (n_le1 < 2048U) ? n_le1 : 2048U;
    int u1_queued = 0;
    for (uint32_t u2_i = 0U; u2_i < u2_lim; ++u2_i) {
        uint64_t u2 = d_fd_le1[u2_i].d;
        uint8_t c2 = d_le1_cost[u2_i];

        // sign=0: T = q*u1 + u2 => u1 | (T - u2)
        if (T > u2 && fd.try_div(T - u2, q) && q >= 2ULL) {
            uint32_t qm = 0;
            if (ht_le2_lookup(ht, ht_mask, q, qm)) {
                SingleHit h{};
                h.q_val = q; h.m_val = fd.d; h.r_val = u2; h.aux_val = 0ULL;
                h.target_idx = qt.target_idx; h.tpl = TPL_T7B_D3xD1_PM_D1;
                h.sign = 0U; h.aux_sign = 0U; h.div_b_idx = qt.div_b_idx;
                h.est_cost = static_cast<uint8_t>(unpack_le2_cost(qm) + c1 + c2 + 2U + div_extra);
                record_single_hit(d_hits, max_hits, d_hit_count, d_per_target_cnt, h);
            } else if (bloom256_contains(bloom_d3, num_blocks_d3, q)) {
                SingleHit h{};
                h.q_val = q; h.m_val = fd.d; h.r_val = u2; h.aux_val = 0ULL;
                h.target_idx = qt.target_idx; h.tpl = TPL_T7B_D3xD1_PM_D1;
                h.sign = 0U; h.aux_sign = 0U; h.div_b_idx = qt.div_b_idx;
                h.est_cost = static_cast<uint8_t>(3U + c1 + c2 + 2U + div_extra);
                record_single_hit(d_hits, max_hits, d_hit_count, d_per_target_cnt, h);
            } else if (collect_for_factor && qt.div_b_idx == 255U && fd.d >= 16ULL && q <= (1ULL << 38) && u1_queued < 8) {
                ++u1_queued;
                uint32_t tc = atomicAdd(&d_cand_per_target[qt.target_idx], 1U);
                if (tc < 256U) {
                    uint32_t pos = atomicAdd(d_cand_q_count, 1U);
                    if (pos < max_cand_q) {
                        T7BCandidateQ cq{};
                        cq.q_val = q; cq.u1_val = fd.d; cq.u2_val = u2;
                        cq.target_idx = qt.target_idx; cq.div_b_idx = qt.div_b_idx;
                        cq.sign = 0U; cq.u1_cost = c1; cq.u2_cost = c2; cq.pad = 0U;
                        d_cand_q[pos] = cq;
                    }
                }
            }
        }

        // sign=1: T = q*u1 - u2 => u1 | (T + u2)
        uint64_t sum = 0ULL;
        if (add_le_limit(T, u2, value_limit, sum) && fd.try_div(sum, q) && q >= 2ULL) {
            uint32_t qm = 0;
            if (ht_le2_lookup(ht, ht_mask, q, qm)) {
                SingleHit h{};
                h.q_val = q; h.m_val = fd.d; h.r_val = u2; h.aux_val = 0ULL;
                h.target_idx = qt.target_idx; h.tpl = TPL_T7B_D3xD1_PM_D1;
                h.sign = 1U; h.aux_sign = 0U; h.div_b_idx = qt.div_b_idx;
                h.est_cost = static_cast<uint8_t>(unpack_le2_cost(qm) + c1 + c2 + 2U + div_extra);
                record_single_hit(d_hits, max_hits, d_hit_count, d_per_target_cnt, h);
            } else if (bloom256_contains(bloom_d3, num_blocks_d3, q)) {
                SingleHit h{};
                h.q_val = q; h.m_val = fd.d; h.r_val = u2; h.aux_val = 0ULL;
                h.target_idx = qt.target_idx; h.tpl = TPL_T7B_D3xD1_PM_D1;
                h.sign = 1U; h.aux_sign = 0U; h.div_b_idx = qt.div_b_idx;
                h.est_cost = static_cast<uint8_t>(3U + c1 + c2 + 2U + div_extra);
                record_single_hit(d_hits, max_hits, d_hit_count, d_per_target_cnt, h);
            } else if (collect_for_factor && qt.div_b_idx == 255U && fd.d >= 16ULL && q <= (1ULL << 38) && u1_queued < 8) {
                ++u1_queued;
                uint32_t tc = atomicAdd(&d_cand_per_target[qt.target_idx], 1U);
                if (tc < 256U) {
                    uint32_t pos = atomicAdd(d_cand_q_count, 1U);
                    if (pos < max_cand_q) {
                        T7BCandidateQ cq{};
                        cq.q_val = q; cq.u1_val = fd.d; cq.u2_val = u2;
                        cq.target_idx = qt.target_idx; cq.div_b_idx = qt.div_b_idx;
                        cq.sign = 1U; cq.u1_cost = c1; cq.u2_cost = c2; cq.pad = 0U;
                        d_cand_q[pos] = cq;
                    }
                }
            }
        }
    }
}

// Template T7B: (D2 +- D2) * D1 +- D1 (7 ops, 7.81 bits/op!)
__global__ void kernel_probe_t7b_factor_bilin(
    const T7BCandidateQ* __restrict__ d_cand_q,
    uint32_t n_cand_q,
    const D2Entry* __restrict__ d_d2,
    uint32_t n_d2,
    uint32_t d2_stride,
    const Le2Slot* __restrict__ ht,
    uint32_t ht_mask,
    uint64_t value_limit,
    SingleHit* __restrict__ d_hits,
    uint32_t max_hits,
    uint32_t* __restrict__ d_hit_count,
    uint32_t* __restrict__ d_per_target_cnt) {
    uint32_t cidx = blockIdx.y;
    if (cidx >= n_cand_q) return;
    T7BCandidateQ cq = d_cand_q[cidx];
    uint64_t Q = cq.q_val;

    uint32_t d2_i = (blockIdx.x * blockDim.x + threadIdx.x) * d2_stride;
    if (d2_i >= n_d2) return;
    uint64_t w1 = d_d2[d2_i].val;
    uint32_t meta = 0;

    // Q = w1 + w2 => w2 = Q - w1
    if (Q > w1) {
        uint64_t w2 = Q - w1;
        if (ht_le2_lookup(ht, ht_mask, w2, meta)) {
            SingleHit h{};
            h.q_val = w1; h.m_val = cq.u1_val; h.r_val = cq.u2_val; h.aux_val = w2;
            h.target_idx = cq.target_idx; h.tpl = TPL_T7B_FACTOR_BILIN;
            h.sign = cq.sign; h.aux_sign = 0U; h.div_b_idx = cq.div_b_idx;
            h.est_cost = static_cast<uint8_t>(2U + unpack_le2_cost(meta) + 1U + cq.u1_cost + cq.u2_cost + 2U);
            record_single_hit(d_hits, max_hits, d_hit_count, d_per_target_cnt, h);
        }
    }
    // Q = w1 - w2 => w2 = w1 - Q
    if (w1 > Q) {
        uint64_t w2 = w1 - Q;
        if (ht_le2_lookup(ht, ht_mask, w2, meta)) {
            SingleHit h{};
            h.q_val = w1; h.m_val = cq.u1_val; h.r_val = cq.u2_val; h.aux_val = w2;
            h.target_idx = cq.target_idx; h.tpl = TPL_T7B_FACTOR_BILIN;
            h.sign = cq.sign; h.aux_sign = 1U; h.div_b_idx = cq.div_b_idx;
            h.est_cost = static_cast<uint8_t>(2U + unpack_le2_cost(meta) + 1U + cq.u1_cost + cq.u2_cost + 2U);
            record_single_hit(d_hits, max_hits, d_hit_count, d_per_target_cnt, h);
        }
    }
    // Q = w2 - w1 => w2 = Q + w1
    uint64_t sum = 0ULL;
    if (add_le_limit(Q, w1, value_limit, sum)) {
        if (ht_le2_lookup(ht, ht_mask, sum, meta)) {
            SingleHit h{};
            h.q_val = w1; h.m_val = cq.u1_val; h.r_val = cq.u2_val; h.aux_val = sum;
            h.target_idx = cq.target_idx; h.tpl = TPL_T7B_FACTOR_BILIN;
            h.sign = cq.sign; h.aux_sign = 2U; h.div_b_idx = cq.div_b_idx;
            h.est_cost = static_cast<uint8_t>(2U + unpack_le2_cost(meta) + 1U + cq.u1_cost + cq.u2_cost + 2U);
            record_single_hit(d_hits, max_hits, d_hit_count, d_per_target_cnt, h);
        }
    }
}

// Template T8: Bounded Streaming D3 * D3 +- B (8 ops) and D3 * D3 +- D1 (9 ops)
__global__ void kernel_probe_t8_d3xd3(
    const uint64_t* __restrict__ d_targets,
    int n_targets,
    const uint64_t* __restrict__ d_bank,
    int n_bank,
    const D2Entry* __restrict__ d_d2,
    uint32_t n_d2,
    uint32_t d2_stride,
    const Le2Slot* __restrict__ ht,
    uint32_t ht_mask,
    const BloomBlock256* __restrict__ bloom_d3,
    uint64_t num_blocks_d3,
    uint64_t value_limit,
    SingleHit* __restrict__ d_hits,
    uint32_t max_hits,
    uint32_t* __restrict__ d_hit_count,
    uint32_t* __restrict__ d_per_target_cnt) {
    __shared__ uint64_t s_bank[kMaxBank];
    if (threadIdx.x < static_cast<unsigned>(n_bank)) {
        s_bank[threadIdx.x] = d_bank[threadIdx.x];
    }
    __syncthreads();

    uint32_t gtid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t n_stream_d2 = (n_d2 + d2_stride - 1U) / d2_stride;
    uint32_t total_pairs = n_stream_d2 * static_cast<uint32_t>(n_bank);
    if (gtid >= total_pairs) return;

    uint32_t d2_i = (gtid / static_cast<uint32_t>(n_bank)) * d2_stride;
    int bi = static_cast<int>(gtid % static_cast<uint32_t>(n_bank));
    if (d2_i >= n_d2) return;

    uint64_t w = d_d2[d2_i].val;
    uint64_t b = s_bank[bi];

    // Generate up to 3 scale-diverse D3 values per (w, b): w+b, |w-b|, w*b
    uint64_t cands[3];
    int n_cands = 0;
    uint64_t out = 0ULL;
    if (add_le_limit(w, b, value_limit, out)) cands[n_cands++] = out;
    if (w > b) cands[n_cands++] = w - b;
    else if (b > w) cands[n_cands++] = b - w;
    if (w >= 2ULL && b >= 2ULL && mul_le_limit(w, b, value_limit, out)) cands[n_cands++] = out;

    for (int ci = 0; ci < n_cands; ++ci) {
        uint64_t q1 = cands[ci];
        if (q1 < (1ULL << 16)) continue;
        for (int ti = 0; ti < n_targets; ++ti) {
            uint64_t T = d_targets[ti];
            if (q1 >= T) continue;
            uint64_t q2 = T / q1;
            uint64_t r = T - q2 * q1;
            if (q2 < 2ULL) continue;

            // Check sign=0: T = q1 * q2 + r
            if (r > 0ULL) {
                uint32_t rm = 0;
                if (ht_le2_lookup(ht, ht_mask, r, rm)) {
                    uint32_t rc = unpack_le2_cost(rm);
                    if (rc <= 1U && bloom256_contains(bloom_d3, num_blocks_d3, q2)) {
                        SingleHit h{};
                        h.q_val = q1; h.m_val = q2; h.r_val = r; h.aux_val = 0ULL;
                        h.target_idx = static_cast<uint16_t>(ti);
                        h.tpl = (rc == 0U) ? TPL_T8_D3xD3_PM_B : TPL_T8_D3xD3_PM_D1;
                        h.sign = 0U; h.aux_sign = 0U; h.div_b_idx = 255U;
                        h.est_cost = static_cast<uint8_t>(3U + 3U + rc + 2U);
                        record_single_hit(d_hits, max_hits, d_hit_count, d_per_target_cnt, h);
                    }
                }
            }
            // Check sign=1: T = q1 * (q2 + 1) - (q1 - r)
            uint64_t r2 = q1 - r;
            uint64_t q2p = q2 + 1ULL;
            uint64_t prod = 0ULL;
            if (r > 0ULL && r2 > 0ULL && mul_le_limit(q1, q2p, value_limit, prod)) {
                uint32_t rm = 0;
                if (ht_le2_lookup(ht, ht_mask, r2, rm)) {
                    uint32_t rc = unpack_le2_cost(rm);
                    if (rc <= 1U && bloom256_contains(bloom_d3, num_blocks_d3, q2p)) {
                        SingleHit h{};
                        h.q_val = q1; h.m_val = q2p; h.r_val = r2; h.aux_val = 0ULL;
                        h.target_idx = static_cast<uint16_t>(ti);
                        h.tpl = (rc == 0U) ? TPL_T8_D3xD3_PM_B : TPL_T8_D3xD3_PM_D1;
                        h.sign = 1U; h.aux_sign = 0U; h.div_b_idx = 255U;
                        h.est_cost = static_cast<uint8_t>(3U + 3U + rc + 2U);
                        record_single_hit(d_hits, max_hits, d_hit_count, d_per_target_cnt, h);
                    }
                }
            }
        }
    }
}

// ---------------- GPU Multi-Target Backward Hub Collision Kernels ----------------

__global__ void kernel_emit_backward_hubs_d2(
    const QueryTarget* __restrict__ d_queries,
    int n_queries,
    const D2Entry* __restrict__ d_d2,
    uint32_t n_d2,
    uint32_t d2_stride,
    const Le2Slot* __restrict__ ht,
    uint32_t ht_mask,
    const BloomBlock256* __restrict__ bloom_d3,
    uint64_t num_blocks_d3,
    uint64_t value_limit,
    uint64_t* __restrict__ d_keys_out,
    uint64_t* __restrict__ d_vals_out,
    uint32_t max_tuples,
    uint32_t* __restrict__ d_tuple_count) {
    int qidx = static_cast<int>(blockIdx.y);
    if (qidx >= n_queries) return;
    QueryTarget qt = d_queries[qidx];
    uint64_t T = qt.val;
    uint32_t div_b = (qt.div_b_idx == 255U) ? 63U : static_cast<uint32_t>(qt.div_b_idx);

    uint32_t d2_i = (blockIdx.x * blockDim.x + threadIdx.x) * d2_stride;
    if (d2_i >= n_d2) return;
    uint64_t m = d_d2[d2_i].val;

    // Bit-band filter: keep h = T / m in a rich collision band [>= 16, <= 2^38]
    if (m < 64ULL || m >= (T >> 4)) return;
    uint64_t q = T / m;
    if (q < 16ULL || q > (1ULL << 38)) return;
    uint64_t r = T - q * m;

    // sign=0: T = q * m + r
    if (r > 0ULL && bloom256_contains(bloom_d3, num_blocks_d3, r)) {
        uint32_t rm = 0;
        uint32_t r_tier = ht_le2_lookup(ht, ht_mask, r, rm) ? unpack_le2_cost(rm) : 3U;
        uint32_t pos = atomicAdd(d_tuple_count, 1U);
        if (pos < max_tuples) {
            d_keys_out[pos] = q;
            d_vals_out[pos] = pack_hub_val(qt.target_idx, 0U, div_b, r_tier, 2U, d2_i);
        }
    }

    // sign=1: T = (q + 1) * m - (m - r)
    uint64_t r2 = m - r;
    uint64_t q1 = q + 1ULL;
    uint64_t prod = 0ULL;
    if (r > 0ULL && r2 > 0ULL && mul_le_limit(q1, m, value_limit, prod) &&
        bloom256_contains(bloom_d3, num_blocks_d3, r2)) {
        uint32_t rm = 0;
        uint32_t r_tier = ht_le2_lookup(ht, ht_mask, r2, rm) ? unpack_le2_cost(rm) : 3U;
        uint32_t pos = atomicAdd(d_tuple_count, 1U);
        if (pos < max_tuples) {
            d_keys_out[pos] = q1;
            d_vals_out[pos] = pack_hub_val(qt.target_idx, 1U, div_b, r_tier, 2U, d2_i);
        }
    }
}

// Also emit backward hubs using M in B U D1 (m_tier in {0,1} — super cheap multipliers!)
__global__ void kernel_emit_backward_hubs_le1(
    const QueryTarget* __restrict__ d_queries,
    int n_queries,
    const uint64_t* __restrict__ d_bank,
    int n_bank,
    const D1Entry* __restrict__ d_d1,
    uint32_t n_d1,
    const Le2Slot* __restrict__ ht,
    uint32_t ht_mask,
    const BloomBlock256* __restrict__ bloom_d3,
    uint64_t num_blocks_d3,
    uint64_t value_limit,
    uint64_t* __restrict__ d_keys_out,
    uint64_t* __restrict__ d_vals_out,
    uint32_t max_tuples,
    uint32_t* __restrict__ d_tuple_count) {
    int qidx = static_cast<int>(blockIdx.y);
    if (qidx >= n_queries) return;
    QueryTarget qt = d_queries[qidx];
    uint64_t T = qt.val;
    uint32_t div_b = (qt.div_b_idx == 255U) ? 63U : static_cast<uint32_t>(qt.div_b_idx);

    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t tot = static_cast<uint32_t>(n_bank) + n_d1;
    if (idx >= tot) return;
    uint32_t m_tier = (idx < static_cast<uint32_t>(n_bank)) ? 0U : 1U;
    uint32_t m_idx = (m_tier == 0U) ? idx : (idx - static_cast<uint32_t>(n_bank));
    uint64_t m = (m_tier == 0U) ? d_bank[m_idx] : d_d1[m_idx].val;

    if (m < 16ULL || m >= (T >> 4)) return;
    uint64_t q = T / m;
    if (q < 16ULL || q > (1ULL << 42)) return;
    uint64_t r = T - q * m;

    if (r > 0ULL && bloom256_contains(bloom_d3, num_blocks_d3, r)) {
        uint32_t rm = 0;
        uint32_t r_tier = ht_le2_lookup(ht, ht_mask, r, rm) ? unpack_le2_cost(rm) : 3U;
        uint32_t pos = atomicAdd(d_tuple_count, 1U);
        if (pos < max_tuples) {
            d_keys_out[pos] = q;
            d_vals_out[pos] = pack_hub_val(qt.target_idx, 0U, div_b, r_tier, m_tier, m_idx);
        }
    }
    uint64_t r2 = m - r;
    uint64_t q1 = q + 1ULL;
    uint64_t prod = 0ULL;
    if (r > 0ULL && r2 > 0ULL && mul_le_limit(q1, m, value_limit, prod) &&
        bloom256_contains(bloom_d3, num_blocks_d3, r2)) {
        uint32_t rm = 0;
        uint32_t r_tier = ht_le2_lookup(ht, ht_mask, r2, rm) ? unpack_le2_cost(rm) : 3U;
        uint32_t pos = atomicAdd(d_tuple_count, 1U);
        if (pos < max_tuples) {
            d_keys_out[pos] = q1;
            d_vals_out[pos] = pack_hub_val(qt.target_idx, 1U, div_b, r_tier, m_tier, m_idx);
        }
    }
}

// Extract exact k >= 2 multi-target collisions from sorted (h, packed_val) arrays.
__global__ void kernel_extract_exact_hub_collisions(
    const uint64_t* __restrict__ d_keys,
    const uint64_t* __restrict__ d_vals,
    uint32_t n_tuples,
    const Le2Slot* __restrict__ ht,
    uint32_t ht_mask,
    const BloomBlock256* __restrict__ bloom_d3,
    uint64_t num_blocks_d3,
    HubCollisionGroup* __restrict__ d_groups,
    uint32_t max_groups,
    uint32_t* __restrict__ d_group_count) {
    uint32_t p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= n_tuples) return;
    uint64_t h = d_keys[p];
    if (p > 0U && d_keys[p - 1U] == h) return;  // only run-start thread processes this h

    // Fast skip singleton runs
    if (p + 1U >= n_tuples || d_keys[p + 1U] != h) return;

    uint64_t tmask = 0ULL;
    HubEdge best_edges[8];
    uint8_t best_edge_score[8];
    uint8_t edge_tidx[8];
    int n_edges = 0;

    uint32_t q = p;
    while (q < n_tuples && d_keys[q] == h) {
        uint32_t ti, sgn, divb, rtier, mtier, midx;
        unpack_hub_val(d_vals[q], ti, sgn, divb, rtier, mtier, midx);
        if (ti < 64U) {
            uint8_t score = static_cast<uint8_t>(mtier + rtier + (divb == 63U ? 0U : 1U));
            if ((tmask & (1ULL << ti)) == 0ULL) {
                tmask |= (1ULL << ti);
                if (n_edges < 8) {
                    HubEdge e{};
                    e.h_val = h;
                    e.target_idx = ti;
                    e.m_idx = midx;
                    e.m_tier = static_cast<uint8_t>(mtier);
                    e.r_tier = static_cast<uint8_t>(rtier);
                    e.sign = static_cast<uint8_t>(sgn);
                    e.div_b_idx = static_cast<uint8_t>(divb);
                    best_edges[n_edges] = e;
                    best_edge_score[n_edges] = score;
                    edge_tidx[n_edges] = static_cast<uint8_t>(ti);
                    ++n_edges;
                }
            } else {
                // Keep cheaper edge for the same target
                for (int ei = 0; ei < n_edges; ++ei) {
                    if (edge_tidx[ei] == static_cast<uint8_t>(ti) && score < best_edge_score[ei]) {
                        best_edges[ei].m_idx = midx;
                        best_edges[ei].m_tier = static_cast<uint8_t>(mtier);
                        best_edges[ei].r_tier = static_cast<uint8_t>(rtier);
                        best_edges[ei].sign = static_cast<uint8_t>(sgn);
                        best_edges[ei].div_b_idx = static_cast<uint8_t>(divb);
                        best_edge_score[ei] = score;
                        break;
                    }
                }
            }
        }
        ++q;
    }

    int distinct_t = __popcll(static_cast<unsigned long long>(tmask));
    if (distinct_t < 2) return;

    // Classify h synthesizability on GPU
    uint32_t hm = 0;
    uint8_t h_tier = 4U;
    if (ht_le2_lookup(ht, ht_mask, h, hm)) {
        h_tier = unpack_le2_cost(hm);
    } else if (bloom256_contains(bloom_d3, num_blocks_d3, h)) {
        h_tier = 3U;
    }

    // Prioritize synthesizable hubs (h_tier <= 3) or high-multiplicity hubs (k >= 3)
    if (h_tier == 4U && distinct_t < 3 && h > (1ULL << 34)) return;

    uint32_t gpos = atomicAdd(d_group_count, 1U);
    if (gpos < max_groups) {
        HubCollisionGroup grp{};
        grp.h_val = h;
        grp.shift_d = 0ULL;
        grp.h_tier = h_tier;
        grp.num_targets = static_cast<uint8_t>(distinct_t);
        grp.num_edges = static_cast<uint8_t>(n_edges);
        grp.shift_cost = 0U;
        for (int ei = 0; ei < n_edges; ++ei) grp.edges[ei] = best_edges[ei];
        d_groups[gpos] = grp;
    }
}

// Extract 1-op shifted collisions: h1 in le3(B), h2 = h1 + d with d in B (exact binary search) or D1 (local window).
__global__ void kernel_extract_shifted_hub_collisions(
    const uint64_t* __restrict__ d_keys,
    const uint64_t* __restrict__ d_vals,
    uint32_t n_tuples,
    const uint64_t* __restrict__ d_bank,
    int n_bank,
    uint64_t value_limit,
    const Le2Slot* __restrict__ ht,
    uint32_t ht_mask,
    const BloomBlock256* __restrict__ bloom_d3,
    uint64_t num_blocks_d3,
    HubCollisionGroup* __restrict__ d_groups,
    uint32_t max_groups,
    uint32_t* __restrict__ d_group_count) {
    __shared__ uint64_t s_bank[kMaxBank];
    if (threadIdx.x < static_cast<unsigned>(n_bank)) {
        s_bank[threadIdx.x] = d_bank[threadIdx.x];
    }
    __syncthreads();

    uint32_t p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= n_tuples) return;
    uint64_t h1 = d_keys[p];
    if (p > 0U && d_keys[p - 1U] == h1) return;

    // Require h1 to be synthesizable in <= 3 ops so (h1, h2=h1+d) is guaranteed cheap!
    uint32_t hm = 0;
    uint8_t h1_tier = 4U;
    if (ht_le2_lookup(ht, ht_mask, h1, hm)) {
        h1_tier = unpack_le2_cost(hm);
    } else if (bloom256_contains(bloom_d3, num_blocks_d3, h1)) {
        h1_tier = 3U;
    } else {
        return;
    }

    uint32_t ti1, sgn1, divb1, rtier1, mtier1, midx1;
    unpack_hub_val(d_vals[p], ti1, sgn1, divb1, rtier1, mtier1, midx1);

    int emitted = 0;
    // 1. Exact binary search for every bank shift h2 = h1 + b (cost 0 shift, 100% recall!)
    for (int bi = 0; bi < n_bank && emitted < 4; ++bi) {
        uint64_t b = s_bank[bi];
        uint64_t target_h2 = 0ULL;
        if (!add_le_limit(h1, b, value_limit, target_h2)) continue;
        // Lower-bound binary search in d_keys[p+1 .. n_tuples)
        uint32_t lo = p + 1U;
        uint32_t hi = n_tuples;
        while (lo < hi) {
            uint32_t mid = lo + ((hi - lo) >> 1);
            if (d_keys[mid] < target_h2) lo = mid + 1U;
            else hi = mid;
        }
        if (lo < n_tuples && d_keys[lo] == target_h2) {
            // Find first edge at target_h2 with a distinct target_idx
            uint32_t q = lo;
            while (q < n_tuples && d_keys[q] == target_h2) {
                uint32_t ti2, sgn2, divb2, rtier2, mtier2, midx2;
                unpack_hub_val(d_vals[q], ti2, sgn2, divb2, rtier2, mtier2, midx2);
                if (ti2 != ti1) {
                    uint32_t gpos = atomicAdd(d_group_count, 1U);
                    if (gpos < max_groups) {
                        HubCollisionGroup grp{};
                        grp.h_val = h1;
                        grp.shift_d = b;
                        grp.h_tier = h1_tier;
                        grp.num_targets = 2U;
                        grp.num_edges = 2U;
                        grp.shift_cost = 0U;
                        grp.edges[0] = HubEdge{h1, ti1, midx1, static_cast<uint8_t>(mtier1), static_cast<uint8_t>(rtier1), static_cast<uint8_t>(sgn1), static_cast<uint8_t>(divb1)};
                        grp.edges[1] = HubEdge{target_h2, ti2, midx2, static_cast<uint8_t>(mtier2), static_cast<uint8_t>(rtier2), static_cast<uint8_t>(sgn2), static_cast<uint8_t>(divb2)};
                        d_groups[gpos] = grp;
                    }
                    ++emitted;
                    break;
                }
                ++q;
            }
        }
    }

    // 2. Local window scan for D1 shifts (cost 1 shift)
    uint32_t lim = (p + 96U < n_tuples) ? (p + 96U) : n_tuples;
    for (uint32_t q = p + 1U; q < lim && emitted < 6; ++q) {
        uint64_t h2 = d_keys[q];
        if (h2 == h1) continue;
        uint64_t diff = h2 - h1;
        uint32_t dm = 0;
        if (!ht_le2_lookup(ht, ht_mask, diff, dm)) continue;
        uint8_t dc = unpack_le2_cost(dm);
        if (dc != 1U) continue;  // dc == 0 (bank) already handled exactly above

        uint32_t ti2, sgn2, divb2, rtier2, mtier2, midx2;
        unpack_hub_val(d_vals[q], ti2, sgn2, divb2, rtier2, mtier2, midx2);
        if (ti2 == ti1) continue;

        uint32_t gpos = atomicAdd(d_group_count, 1U);
        if (gpos < max_groups) {
            HubCollisionGroup grp{};
            grp.h_val = h1;
            grp.shift_d = diff;
            grp.h_tier = h1_tier;
            grp.num_targets = 2U;
            grp.num_edges = 2U;
            grp.shift_cost = dc;
            grp.edges[0] = HubEdge{h1, ti1, midx1, static_cast<uint8_t>(mtier1), static_cast<uint8_t>(rtier1), static_cast<uint8_t>(sgn1), static_cast<uint8_t>(divb1)};
            grp.edges[1] = HubEdge{h2, ti2, midx2, static_cast<uint8_t>(mtier2), static_cast<uint8_t>(rtier2), static_cast<uint8_t>(sgn2), static_cast<uint8_t>(divb2)};
            d_groups[gpos] = grp;
        }
        ++emitted;
    }
}

}  // namespace

// ---------------- CosynthOracle::Impl & Host Lifecycle ----------------

struct CosynthOracle::Impl {
    BloomBlock256* d_bloom_d3 = nullptr;
    uint64_t num_blocks_d3 = 0;
    size_t bloom_d3_bytes = 0;

    BloomBlock256* d_bloom_d2 = nullptr;
    uint64_t num_blocks_d2 = 0;
    size_t bloom_d2_bytes = 0;

    Le2Slot* d_ht_le2 = nullptr;
    uint64_t* d_bank = nullptr;
    D1Entry* d_d1 = nullptr;
    D2Entry* d_d2 = nullptr;
    uint32_t* d_d2_count = nullptr;
    unsigned long long* d_d3_inserts = nullptr;

    QueryTarget* d_queries = nullptr;
    size_t queries_cap = 1024;
    uint64_t* d_targets_raw = nullptr;
    uint32_t* d_best_cost = nullptr;

    FastDiv64* d_fd_le1 = nullptr;
    uint8_t* d_le1_cost = nullptr;

    SingleHit* d_hits = nullptr;
    uint32_t max_hits = 32768;
    uint32_t* d_hit_count = nullptr;
    uint32_t* d_per_target_cnt = nullptr;

    T7BCandidateQ* d_cand_q = nullptr;
    uint32_t max_cand_q = 16384;
    uint32_t* d_cand_q_count = nullptr;
    uint32_t* d_cand_per_target = nullptr;

    // Hub collision ping-pong buffers + CUB temp storage
    uint64_t* d_hub_keys_in = nullptr;
    uint64_t* d_hub_keys_out = nullptr;
    uint64_t* d_hub_vals_in = nullptr;
    uint64_t* d_hub_vals_out = nullptr;
    uint32_t* d_hub_tuple_count = nullptr;
    void* d_cub_temp = nullptr;
    size_t cub_temp_bytes = 0;

    HubCollisionGroup* d_groups = nullptr;
    uint32_t max_groups = 16384;
    uint32_t* d_group_count = nullptr;

    uint32_t* d_fpr_hits = nullptr;
};

CosynthOracle::CosynthOracle() = default;

CosynthOracle::~CosynthOracle() {
    shutdown();
}

size_t CosynthOracle::free_vram_bytes() const {
    if (!initialized_) return 0;
    size_t free_b = 0, total_b = 0;
    cudaSetDevice(gpu_id_);
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) return 0;
    return free_b;
}

bool CosynthOracle::init(int gpu_id, size_t bloom_d3_mb, size_t bloom_d2_mb) {
    shutdown();
    gpu_id_ = gpu_id;

    int dev_cnt = 0;
    CUDA_CHECK(cudaGetDeviceCount(&dev_cnt));
    if (gpu_id_ < 0 || gpu_id_ >= dev_cnt) {
        std::fprintf(stderr, "[cosynth] Invalid GPU id %d (count=%d)\n", gpu_id_, dev_cnt);
        return false;
    }
    CUDA_CHECK(cudaSetDevice(gpu_id_));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, gpu_id_));
    device_name_ = prop.name;

    impl_ = new Impl();

    // Auto-cap D3 Bloom to leave >= 2.6 GiB free VRAM for workspace + CUB
    size_t free_b = 0, total_b = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
    size_t reserve_b = 2600ULL * 1024ULL * 1024ULL;
    size_t req_d3_bytes = bloom_d3_mb * 1024ULL * 1024ULL;
    if (free_b > reserve_b && req_d3_bytes > free_b - reserve_b) {
        req_d3_bytes = ((free_b - reserve_b) / (64ULL * 1024ULL * 1024ULL)) * (64ULL * 1024ULL * 1024ULL);
    }
    if (req_d3_bytes < 64ULL * 1024ULL * 1024ULL) req_d3_bytes = 64ULL * 1024ULL * 1024ULL;

    impl_->bloom_d3_bytes = (req_d3_bytes / sizeof(BloomBlock256)) * sizeof(BloomBlock256);
    impl_->num_blocks_d3 = impl_->bloom_d3_bytes / sizeof(BloomBlock256);

    impl_->bloom_d2_bytes = ((bloom_d2_mb * 1024ULL * 1024ULL) / sizeof(BloomBlock256)) * sizeof(BloomBlock256);
    impl_->num_blocks_d2 = impl_->bloom_d2_bytes / sizeof(BloomBlock256);

    CUDA_CHECK(cudaMalloc(&impl_->d_bloom_d3, impl_->bloom_d3_bytes));
    CUDA_CHECK(cudaMalloc(&impl_->d_bloom_d2, impl_->bloom_d2_bytes));
    CUDA_CHECK(cudaMalloc(&impl_->d_ht_le2, static_cast<size_t>(kLe2HtCap) * sizeof(Le2Slot)));
    CUDA_CHECK(cudaMalloc(&impl_->d_bank, kMaxBank * sizeof(uint64_t)));
    CUDA_CHECK(cudaMalloc(&impl_->d_d1, kMaxD1 * sizeof(D1Entry)));
    CUDA_CHECK(cudaMalloc(&impl_->d_d2, static_cast<size_t>(kMaxD2) * sizeof(D2Entry)));
    CUDA_CHECK(cudaMalloc(&impl_->d_d2_count, sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&impl_->d_d3_inserts, sizeof(unsigned long long)));

    CUDA_CHECK(cudaMalloc(&impl_->d_queries, impl_->queries_cap * sizeof(QueryTarget)));
    CUDA_CHECK(cudaMalloc(&impl_->d_targets_raw, kMaxTargets * sizeof(uint64_t)));
    CUDA_CHECK(cudaMalloc(&impl_->d_best_cost, kMaxTargets * sizeof(uint32_t)));

    CUDA_CHECK(cudaMalloc(&impl_->d_fd_le1, (kMaxBank + kMaxD1) * sizeof(FastDiv64)));
    CUDA_CHECK(cudaMalloc(&impl_->d_le1_cost, (kMaxBank + kMaxD1) * sizeof(uint8_t)));

    CUDA_CHECK(cudaMalloc(&impl_->d_hits, impl_->max_hits * sizeof(SingleHit)));
    CUDA_CHECK(cudaMalloc(&impl_->d_hit_count, sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&impl_->d_per_target_cnt, kMaxTargets * 2U * sizeof(uint32_t)));

    CUDA_CHECK(cudaMalloc(&impl_->d_cand_q, impl_->max_cand_q * sizeof(T7BCandidateQ)));
    CUDA_CHECK(cudaMalloc(&impl_->d_cand_q_count, sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&impl_->d_cand_per_target, kMaxTargets * sizeof(uint32_t)));

    CUDA_CHECK(cudaMalloc(&impl_->d_hub_keys_in, static_cast<size_t>(kMaxHubTuples) * sizeof(uint64_t)));
    CUDA_CHECK(cudaMalloc(&impl_->d_hub_keys_out, static_cast<size_t>(kMaxHubTuples) * sizeof(uint64_t)));
    CUDA_CHECK(cudaMalloc(&impl_->d_hub_vals_in, static_cast<size_t>(kMaxHubTuples) * sizeof(uint64_t)));
    CUDA_CHECK(cudaMalloc(&impl_->d_hub_vals_out, static_cast<size_t>(kMaxHubTuples) * sizeof(uint64_t)));
    CUDA_CHECK(cudaMalloc(&impl_->d_hub_tuple_count, sizeof(uint32_t)));

    // Query CUB DeviceRadixSort temp storage for max tuples once
    size_t req_temp = 0;
    CUDA_CHECK(cub::DeviceRadixSort::SortPairs(
        nullptr, req_temp,
        impl_->d_hub_keys_in, impl_->d_hub_keys_out,
        impl_->d_hub_vals_in, impl_->d_hub_vals_out,
        static_cast<int>(kMaxHubTuples)));
    impl_->cub_temp_bytes = req_temp;
    CUDA_CHECK(cudaMalloc(&impl_->d_cub_temp, impl_->cub_temp_bytes));

    CUDA_CHECK(cudaMalloc(&impl_->d_groups, impl_->max_groups * sizeof(HubCollisionGroup)));
    CUDA_CHECK(cudaMalloc(&impl_->d_group_count, sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&impl_->d_fpr_hits, sizeof(uint32_t)));

    stats_.bloom_d3_bytes = impl_->bloom_d3_bytes;
    stats_.bloom_d2_bytes = impl_->bloom_d2_bytes;
    initialized_ = true;
    return true;
}

void CosynthOracle::shutdown() {
    if (!impl_) return;
    cudaSetDevice(gpu_id_);
    cudaFree(impl_->d_bloom_d3);
    cudaFree(impl_->d_bloom_d2);
    cudaFree(impl_->d_ht_le2);
    cudaFree(impl_->d_bank);
    cudaFree(impl_->d_d1);
    cudaFree(impl_->d_d2);
    cudaFree(impl_->d_d2_count);
    cudaFree(impl_->d_d3_inserts);
    cudaFree(impl_->d_queries);
    cudaFree(impl_->d_targets_raw);
    cudaFree(impl_->d_best_cost);
    cudaFree(impl_->d_fd_le1);
    cudaFree(impl_->d_le1_cost);
    cudaFree(impl_->d_hits);
    cudaFree(impl_->d_hit_count);
    cudaFree(impl_->d_per_target_cnt);
    cudaFree(impl_->d_cand_q);
    cudaFree(impl_->d_cand_q_count);
    cudaFree(impl_->d_cand_per_target);
    cudaFree(impl_->d_hub_keys_in);
    cudaFree(impl_->d_hub_keys_out);
    cudaFree(impl_->d_hub_vals_in);
    cudaFree(impl_->d_hub_vals_out);
    cudaFree(impl_->d_hub_tuple_count);
    cudaFree(impl_->d_cub_temp);
    cudaFree(impl_->d_groups);
    cudaFree(impl_->d_group_count);
    cudaFree(impl_->d_fpr_hits);
    delete impl_;
    impl_ = nullptr;
    initialized_ = false;
}

bool CosynthOracle::set_bank(
    const std::vector<uint64_t>& bank_vals,
    uint64_t value_limit,
    bool build_d3) {
    if (!initialized_ || bank_vals.empty() || bank_vals.size() > static_cast<size_t>(kMaxBank)) {
        return false;
    }
    CUDA_CHECK(cudaSetDevice(gpu_id_));
    value_limit_ = value_limit;
    h_bank_ = bank_vals;
    int K = static_cast<int>(h_bank_.size());

    // Build exact D1(B) on host (< 0.05 ms for K <= 48)
    h_d1_.clear();
    h_d1_.reserve(4096);
    std::unordered_set<uint64_t> seen;
    seen.reserve(8192);
    for (uint64_t b : h_bank_) seen.insert(b);

    auto try_add_d1 = [&](uint64_t v, uint8_t op, int i, int j) {
        if (v == 0ULL || v > value_limit_) return;
        if (h_d1_.size() >= static_cast<size_t>(kMaxD1)) return;
        if (seen.insert(v).second) {
            D1Entry e{};
            e.val = v;
            e.op = op;
            e.i = static_cast<uint8_t>(i);
            e.j = static_cast<uint8_t>(j);
            e.pad = 0U;
            h_d1_.push_back(e);
        }
    };

    for (int i = 0; i < K; ++i) {
        uint64_t a = h_bank_[i];
        uint64_t out = 0ULL;
        if (add_le_limit(a, a, value_limit_, out)) try_add_d1(out, OP_ADD, i, i);
        if (a >= 2ULL && mul_le_limit(a, a, value_limit_, out)) try_add_d1(out, OP_MUL, i, i);
        if (a >= 2ULL) try_add_d1(1ULL, OP_DIV, i, i);
        for (int j = i + 1; j < K; ++j) {
            uint64_t b = h_bank_[j];
            if (add_le_limit(a, b, value_limit_, out)) try_add_d1(out, OP_ADD, i, j);
            if (a > b) try_add_d1(a - b, OP_SUB, i, j);
            else if (b > a) try_add_d1(b - a, OP_SUB, j, i);
            if (a >= 2ULL && b >= 2ULL && mul_le_limit(a, b, value_limit_, out)) try_add_d1(out, OP_MUL, i, j);
            if (b >= 2ULL && a > b && (a % b) == 0ULL) try_add_d1(a / b, OP_DIV, i, j);
            if (a >= 2ULL && b > a && (b % a) == 0ULL) try_add_d1(b / a, OP_DIV, j, i);
        }
    }

    uint32_t n_d1 = static_cast<uint32_t>(h_d1_.size());
    CUDA_CHECK(cudaMemcpy(impl_->d_bank, h_bank_.data(), static_cast<size_t>(K) * sizeof(uint64_t), cudaMemcpyHostToDevice));
    if (n_d1 > 0U) {
        CUDA_CHECK(cudaMemcpy(impl_->d_d1, h_d1_.data(), static_cast<size_t>(n_d1) * sizeof(D1Entry), cudaMemcpyHostToDevice));
    }

    // Clear HT_le2, D2 Bloom, and D2 count
    CUDA_CHECK(cudaMemset(impl_->d_ht_le2, 0, static_cast<size_t>(kLe2HtCap) * sizeof(Le2Slot)));
    CUDA_CHECK(cudaMemset(impl_->d_bloom_d2, 0, impl_->bloom_d2_bytes));
    CUDA_CHECK(cudaMemset(impl_->d_d2_count, 0, sizeof(uint32_t)));

    uint32_t ht_mask = kLe2HtCap - 1U;
    uint32_t tot_le1 = static_cast<uint32_t>(K) + n_d1;
    uint32_t blk = 256U;
    kernel_insert_b_d1<<<(tot_le1 + blk - 1U) / blk, blk>>>(
        impl_->d_bank, K, impl_->d_d1, n_d1,
        impl_->d_ht_le2, ht_mask,
        impl_->d_bloom_d2, impl_->num_blocks_d2);
    CUDA_CHECK(cudaGetLastError());

    if (n_d1 > 0U) {
        kernel_build_d2<<<(n_d1 + blk - 1U) / blk, blk>>>(
            impl_->d_bank, K, impl_->d_d1, n_d1, value_limit_,
            impl_->d_ht_le2, ht_mask,
            impl_->d_d2, kMaxD2, impl_->d_d2_count,
            impl_->d_bloom_d2, impl_->num_blocks_d2);
        CUDA_CHECK(cudaGetLastError());
    }

    uint32_t n_d2 = 0U;
    CUDA_CHECK(cudaMemcpy(&n_d2, impl_->d_d2_count, sizeof(uint32_t), cudaMemcpyDeviceToHost));
    if (n_d2 > kMaxD2) n_d2 = kMaxD2;

    // Copy D2 back to host only when building D3 (Phase 1 fast bank eval doesn't need host D2!)
    stats_.num_d1 = n_d1;
    stats_.num_d2 = n_d2;
    h_d2_.clear();
    if (build_d3) {
        h_d2_.resize(n_d2);
        if (n_d2 > 0U) {
            CUDA_CHECK(cudaMemcpy(h_d2_.data(), impl_->d_d2, static_cast<size_t>(n_d2) * sizeof(D2Entry), cudaMemcpyDeviceToHost));
        }
        return build_d3_bloom();
    }
    return true;
}

bool CosynthOracle::build_d3_bloom() {
    if (!initialized_) return false;
    CUDA_CHECK(cudaSetDevice(gpu_id_));
    auto t0 = std::chrono::steady_clock::now();

    int K = static_cast<int>(h_bank_.size());
    uint32_t n_d1 = stats_.num_d1;
    uint32_t n_d2 = stats_.num_d2;

    // Ensure host D2 is populated if set_bank was called with build_d3=false
    if (h_d2_.size() != n_d2 && n_d2 > 0U) {
        h_d2_.resize(n_d2);
        CUDA_CHECK(cudaMemcpy(h_d2_.data(), impl_->d_d2, static_cast<size_t>(n_d2) * sizeof(D2Entry), cudaMemcpyDeviceToHost));
    }

    CUDA_CHECK(cudaMemset(impl_->d_bloom_d3, 0, impl_->bloom_d3_bytes));
    CUDA_CHECK(cudaMemset(impl_->d_d3_inserts, 0, sizeof(unsigned long long)));

    uint32_t blk = 256U;
    uint32_t tot_le2 = static_cast<uint32_t>(K) + n_d1 + n_d2;
    if (tot_le2 > 0U) {
        kernel_fill_d3_bloom_le2<<<(tot_le2 + blk - 1U) / blk, blk>>>(
            impl_->d_bank, K, impl_->d_d1, n_d1, impl_->d_d2, n_d2,
            impl_->d_bloom_d3, impl_->num_blocks_d3);
        CUDA_CHECK(cudaGetLastError());
    }
    if (n_d2 > 0U) {
        kernel_fill_d3_bloom<<<(n_d2 + blk - 1U) / blk, blk>>>(
            impl_->d_bank, K, impl_->d_d2, n_d2, value_limit_,
            impl_->d_bloom_d3, impl_->num_blocks_d3, impl_->d_d3_inserts);
        CUDA_CHECK(cudaGetLastError());
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    unsigned long long ins = 0ULL;
    CUDA_CHECK(cudaMemcpy(&ins, impl_->d_d3_inserts, sizeof(unsigned long long), cudaMemcpyDeviceToHost));
    stats_.d3_inserts = static_cast<uint64_t>(ins) + tot_le2;
    auto t1 = std::chrono::steady_clock::now();
    stats_.last_d3_build_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return true;
}

double CosynthOracle::measure_d3_bloom_fpr(uint32_t n_probes, uint64_t seed) const {
    if (!initialized_ || n_probes == 0U) return 1.0;
    cudaSetDevice(gpu_id_);
    cudaMemset(impl_->d_fpr_hits, 0, sizeof(uint32_t));
    uint32_t blk = 256U;
    kernel_measure_bloom_fpr<<<(n_probes + blk - 1U) / blk, blk>>>(
        impl_->d_bloom_d3, impl_->num_blocks_d3, n_probes, seed, impl_->d_fpr_hits);
    cudaDeviceSynchronize();
    uint32_t hits = 0U;
    cudaMemcpy(&hits, impl_->d_fpr_hits, sizeof(uint32_t), cudaMemcpyDeviceToHost);
    return static_cast<double>(hits) / static_cast<double>(n_probes);
}

static std::vector<QueryTarget> build_query_targets(
    const std::vector<uint64_t>& targets,
    const std::vector<uint64_t>& bank,
    uint64_t value_limit,
    bool include_exact_div,
    int max_div_b,
    size_t max_total) {
    std::vector<QueryTarget> qs;
    qs.reserve(targets.size() * 4);
    for (size_t i = 0; i < targets.size() && i < static_cast<size_t>(kMaxTargets); ++i) {
        qs.push_back(QueryTarget{targets[i], static_cast<uint16_t>(i), 255U, 0U});
    }
    if (!include_exact_div || max_div_b <= 0) return qs;

    // Sort bank indices by ascending value so small b >= 2 maximize T * b <= value_limit!
    std::vector<int> b_order;
    b_order.reserve(bank.size());
    for (int bi = 0; bi < static_cast<int>(bank.size()); ++bi) {
        if (bank[bi] >= 2ULL) b_order.push_back(bi);
    }
    std::sort(b_order.begin(), b_order.end(), [&](int a, int b) { return bank[a] < bank[b]; });
    if (static_cast<int>(b_order.size()) > max_div_b) b_order.resize(static_cast<size_t>(max_div_b));

    for (size_t i = 0; i < targets.size() && i < static_cast<size_t>(kMaxTargets); ++i) {
        for (int bi : b_order) {
            if (qs.size() >= max_total) break;
            uint64_t prod = 0ULL;
            if (mul_le_limit(targets[i], bank[bi], value_limit, prod)) {
                qs.push_back(QueryTarget{prod, static_cast<uint16_t>(i), static_cast<uint8_t>(bi), 0U});
            }
        }
    }
    return qs;
}

FastBankEvalResult CosynthOracle::eval_bank_fast(
    const std::vector<uint64_t>& targets,
    bool include_exact_div) {
    FastBankEvalResult res;
    res.target_cost.assign(targets.size(), 10U);
    if (!initialized_ || targets.empty()) return res;
    cudaSetDevice(gpu_id_);
    auto t0 = std::chrono::steady_clock::now();

    auto qs = build_query_targets(targets, h_bank_, value_limit_, include_exact_div, 6, impl_->queries_cap);
    std::vector<uint32_t> init_costs(targets.size(), 10U);
    cudaMemcpy(impl_->d_queries, qs.data(), qs.size() * sizeof(QueryTarget), cudaMemcpyHostToDevice);
    cudaMemcpy(impl_->d_best_cost, init_costs.data(), targets.size() * sizeof(uint32_t), cudaMemcpyHostToDevice);

    uint32_t n_d2 = stats_.num_d2;
    if (n_d2 > 0U && !qs.empty()) {
        // Stride so fast Phase 1 eval probes <= 65k D2 multipliers (< 6 ms!)
        uint32_t stride = (n_d2 > 65536U) ? ((n_d2 + 65535U) / 65536U) : 1U;
        uint32_t eff_n = (n_d2 + stride - 1U) / stride;
        dim3 block(256U, 1U, 1U);
        dim3 grid((eff_n + 255U) / 256U, static_cast<unsigned>(qs.size()), 1U);
        kernel_eval_bank_fast_d2<<<grid, block>>>(
            impl_->d_queries, static_cast<int>(qs.size()),
            impl_->d_d2, n_d2, stride,
            impl_->d_ht_le2, kLe2HtCap - 1U,
            impl_->d_bloom_d2, impl_->num_blocks_d2,
            value_limit_, impl_->d_best_cost);
    }
    cudaDeviceSynchronize();

    std::vector<uint32_t> host_costs(targets.size(), 10U);
    cudaMemcpy(host_costs.data(), impl_->d_best_cost, targets.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost);
    for (size_t i = 0; i < targets.size(); ++i) {
        res.target_cost[i] = static_cast<uint8_t>(std::min<uint32_t>(host_costs[i], 10U));
    }
    auto t1 = std::chrono::steady_clock::now();
    res.elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    stats_.last_fast_eval_ms = res.elapsed_ms;
    return res;
}

std::vector<SingleHit> CosynthOracle::probe_single_templates(
    const std::vector<uint64_t>& targets,
    bool include_exact_div,
    bool include_t7b_factor,
    bool include_t8_d3xd3,
    int max_div_b) {
    std::vector<SingleHit> out;
    if (!initialized_ || targets.empty()) return out;
    cudaSetDevice(gpu_id_);
    auto t0 = std::chrono::steady_clock::now();

    auto qs = build_query_targets(targets, h_bank_, value_limit_, include_exact_div, max_div_b, impl_->queries_cap);
    cudaMemcpy(impl_->d_queries, qs.data(), qs.size() * sizeof(QueryTarget), cudaMemcpyHostToDevice);
    cudaMemset(impl_->d_hit_count, 0, sizeof(uint32_t));
    cudaMemset(impl_->d_per_target_cnt, 0, kMaxTargets * 2U * sizeof(uint32_t));

    uint32_t ht_mask = kLe2HtCap - 1U;
    uint32_t n_d2 = stats_.num_d2;

    // 1. T6 & T7A: D2 multiplier sweep over direct + Exact-Div queries
    if (n_d2 > 0U && !qs.empty()) {
        dim3 block(256U, 1U, 1U);
        dim3 grid((n_d2 + 255U) / 256U, static_cast<unsigned>(qs.size()), 1U);
        kernel_probe_t6_t7a<<<grid, block>>>(
            impl_->d_queries, static_cast<int>(qs.size()),
            impl_->d_d2, n_d2,
            impl_->d_ht_le2, ht_mask,
            impl_->d_bloom_d3, impl_->num_blocks_d3,
            value_limit_,
            impl_->d_hits, impl_->max_hits, impl_->d_hit_count, impl_->d_per_target_cnt);
    }

    // 2. T7B FastDiv64 over B U D1 (finds D3*D1+-D1 AND queues Q for (D2+-D2)*D1+-D1!)
    {
        std::vector<FastDiv64> h_fd;
        std::vector<uint8_t> h_cost;
        h_fd.reserve(h_bank_.size() + h_d1_.size());
        h_cost.reserve(h_bank_.size() + h_d1_.size());
        for (uint64_t b : h_bank_) {
            h_fd.push_back(make_fast_div64(b, value_limit_));
            h_cost.push_back(0U);
        }
        for (const auto& e : h_d1_) {
            h_fd.push_back(make_fast_div64(e.val, value_limit_));
            h_cost.push_back(1U);
        }
        uint32_t n_le1 = static_cast<uint32_t>(h_fd.size());
        cudaMemcpy(impl_->d_fd_le1, h_fd.data(), n_le1 * sizeof(FastDiv64), cudaMemcpyHostToDevice);
        cudaMemcpy(impl_->d_le1_cost, h_cost.data(), n_le1 * sizeof(uint8_t), cudaMemcpyHostToDevice);
        cudaMemset(impl_->d_per_target_cnt, 0, kMaxTargets * 2U * sizeof(uint32_t));
        cudaMemset(impl_->d_cand_q_count, 0, sizeof(uint32_t));
        cudaMemset(impl_->d_cand_per_target, 0, kMaxTargets * sizeof(uint32_t));

        int t7b_q = static_cast<int>(std::min<size_t>(qs.size(), 192U));
        if (n_le1 > 0U && t7b_q > 0) {
            dim3 block(256U, 1U, 1U);
            dim3 grid((n_le1 + 255U) / 256U, static_cast<unsigned>(t7b_q), 1U);
            kernel_probe_t7b_fastdiv<<<grid, block>>>(
                impl_->d_queries, t7b_q,
                impl_->d_fd_le1, impl_->d_le1_cost, n_le1,
                impl_->d_ht_le2, ht_mask,
                impl_->d_bloom_d3, impl_->num_blocks_d3,
                value_limit_,
                impl_->d_hits, impl_->max_hits, impl_->d_hit_count, impl_->d_per_target_cnt,
                impl_->d_cand_q, impl_->max_cand_q, impl_->d_cand_q_count, impl_->d_cand_per_target,
                include_t7b_factor);
        }

        if (include_t7b_factor && n_d2 > 0U) {
            uint32_t n_cq = 0U;
            cudaMemcpy(&n_cq, impl_->d_cand_q_count, sizeof(uint32_t), cudaMemcpyDeviceToHost);
            if (n_cq > impl_->max_cand_q) n_cq = impl_->max_cand_q;
            if (n_cq > 1536U) n_cq = 1536U;  // keep T7B factor kernel < 10 ms at high D2 density
            if (n_cq > 0U) {
                cudaMemset(impl_->d_per_target_cnt, 0, kMaxTargets * 2U * sizeof(uint32_t));
                uint32_t d2_stride = (n_d2 > 65536U) ? ((n_d2 + 65535U) / 65536U) : 1U;
                uint32_t eff_d2 = (n_d2 + d2_stride - 1U) / d2_stride;
                dim3 block(256U, 1U, 1U);
                dim3 grid((eff_d2 + 255U) / 256U, n_cq, 1U);
                kernel_probe_t7b_factor_bilin<<<grid, block>>>(
                    impl_->d_cand_q, n_cq,
                    impl_->d_d2, n_d2, d2_stride,
                    impl_->d_ht_le2, ht_mask,
                    value_limit_,
                    impl_->d_hits, impl_->max_hits, impl_->d_hit_count, impl_->d_per_target_cnt);
            }
        }
    }

    // 3. T8: Bounded streaming D3 * D3 +- B/D1 (< 15 ms!)
    if (include_t8_d3xd3 && n_d2 > 0U && !targets.empty()) {
        cudaMemset(impl_->d_per_target_cnt, 0, kMaxTargets * 2U * sizeof(uint32_t));
        int nt = static_cast<int>(std::min<size_t>(targets.size(), static_cast<size_t>(kMaxTargets)));
        cudaMemcpy(impl_->d_targets_raw, targets.data(), static_cast<size_t>(nt) * sizeof(uint64_t), cudaMemcpyHostToDevice);
        int K = static_cast<int>(h_bank_.size());
        // Target ~350k (w, b) pairs -> ~1M D3 values streamed
        uint32_t target_d2 = std::max<uint32_t>(1U, 350000U / static_cast<uint32_t>(std::max(1, K)));
        uint32_t stride = (n_d2 > target_d2) ? ((n_d2 + target_d2 - 1U) / target_d2) : 1U;
        uint32_t n_stream_d2 = (n_d2 + stride - 1U) / stride;
        uint32_t tot_pairs = n_stream_d2 * static_cast<uint32_t>(K);
        uint32_t blk = 256U;
        kernel_probe_t8_d3xd3<<<(tot_pairs + blk - 1U) / blk, blk>>>(
            impl_->d_targets_raw, nt,
            impl_->d_bank, K,
            impl_->d_d2, n_d2, stride,
            impl_->d_ht_le2, ht_mask,
            impl_->d_bloom_d3, impl_->num_blocks_d3,
            value_limit_,
            impl_->d_hits, impl_->max_hits, impl_->d_hit_count, impl_->d_per_target_cnt);
    }

    cudaDeviceSynchronize();
    uint32_t n_hits = 0U;
    cudaMemcpy(&n_hits, impl_->d_hit_count, sizeof(uint32_t), cudaMemcpyDeviceToHost);
    if (n_hits > impl_->max_hits) n_hits = impl_->max_hits;
    if (n_hits > 0U) {
        out.resize(n_hits);
        cudaMemcpy(out.data(), impl_->d_hits, static_cast<size_t>(n_hits) * sizeof(SingleHit), cudaMemcpyDeviceToHost);
    }
    auto t1 = std::chrono::steady_clock::now();
    stats_.last_single_probe_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return out;
}

std::vector<HubCollisionGroup> CosynthOracle::find_backward_hub_collisions(
    const std::vector<uint64_t>& targets,
    bool include_exact_div,
    bool include_shifted,
    int max_div_b,
    uint32_t max_groups_out) {
    std::vector<HubCollisionGroup> out;
    if (!initialized_ || targets.size() < 2U) return out;
    cudaSetDevice(gpu_id_);
    auto t0 = std::chrono::steady_clock::now();

    auto qs = build_query_targets(targets, h_bank_, value_limit_, include_exact_div, max_div_b, 256U);
    cudaMemcpy(impl_->d_queries, qs.data(), qs.size() * sizeof(QueryTarget), cudaMemcpyHostToDevice);
    cudaMemset(impl_->d_hub_tuple_count, 0, sizeof(uint32_t));

    uint32_t ht_mask = kLe2HtCap - 1U;
    uint32_t n_d2 = stats_.num_d2;
    int K = static_cast<int>(h_bank_.size());
    uint32_t n_d1 = stats_.num_d1;

    // 1. Emit backward hubs from M in B U D1
    {
        uint32_t tot_le1 = static_cast<uint32_t>(K) + n_d1;
        if (tot_le1 > 0U && !qs.empty()) {
            dim3 block(256U, 1U, 1U);
            dim3 grid((tot_le1 + 255U) / 256U, static_cast<unsigned>(qs.size()), 1U);
            kernel_emit_backward_hubs_le1<<<grid, block>>>(
                impl_->d_queries, static_cast<int>(qs.size()),
                impl_->d_bank, K, impl_->d_d1, n_d1,
                impl_->d_ht_le2, ht_mask,
                impl_->d_bloom_d3, impl_->num_blocks_d3,
                value_limit_,
                impl_->d_hub_keys_in, impl_->d_hub_vals_in,
                kMaxHubTuples, impl_->d_hub_tuple_count);
        }
    }

    // 2. Emit backward hubs from M in D2 (bounded to <= 200k multipliers per query so latency stays < 15 ms!)
    if (n_d2 > 0U && !qs.empty()) {
        uint32_t max_m = (qs.size() > 48U) ? 120000U : 220000U;
        uint32_t stride = (n_d2 > max_m) ? ((n_d2 + max_m - 1U) / max_m) : 1U;
        uint32_t eff_n = (n_d2 + stride - 1U) / stride;
        dim3 block(256U, 1U, 1U);
        dim3 grid((eff_n + 255U) / 256U, static_cast<unsigned>(qs.size()), 1U);
        kernel_emit_backward_hubs_d2<<<grid, block>>>(
            impl_->d_queries, static_cast<int>(qs.size()),
            impl_->d_d2, n_d2, stride,
            impl_->d_ht_le2, ht_mask,
            impl_->d_bloom_d3, impl_->num_blocks_d3,
            value_limit_,
            impl_->d_hub_keys_in, impl_->d_hub_vals_in,
            kMaxHubTuples, impl_->d_hub_tuple_count);
    }
    cudaDeviceSynchronize();

    uint32_t n_tuples = 0U;
    cudaMemcpy(&n_tuples, impl_->d_hub_tuple_count, sizeof(uint32_t), cudaMemcpyDeviceToHost);
    if (n_tuples > kMaxHubTuples) n_tuples = kMaxHubTuples;
    stats_.last_hub_tuples = n_tuples;

    auto t1 = std::chrono::steady_clock::now();
    stats_.last_hub_probe_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    if (n_tuples < 2U) {
        stats_.last_hub_sort_ms = 0.0;
        stats_.last_exact_groups = 0U;
        stats_.last_shifted_groups = 0U;
        return out;
    }

    // 3. GPU Radix Sort by uint64_t h via cub::DeviceRadixSort::SortPairs (< 4 ms!)
    auto ts0 = std::chrono::steady_clock::now();
    size_t temp_b = impl_->cub_temp_bytes;
    cub::DeviceRadixSort::SortPairs(
        impl_->d_cub_temp, temp_b,
        impl_->d_hub_keys_in, impl_->d_hub_keys_out,
        impl_->d_hub_vals_in, impl_->d_hub_vals_out,
        static_cast<int>(n_tuples));

    uint32_t cap_groups = std::min(max_groups_out, impl_->max_groups);
    cudaMemset(impl_->d_group_count, 0, sizeof(uint32_t));

    uint32_t blk = 256U;
    kernel_extract_exact_hub_collisions<<<(n_tuples + blk - 1U) / blk, blk>>>(
        impl_->d_hub_keys_out, impl_->d_hub_vals_out, n_tuples,
        impl_->d_ht_le2, ht_mask,
        impl_->d_bloom_d3, impl_->num_blocks_d3,
        impl_->d_groups, cap_groups, impl_->d_group_count);
    cudaDeviceSynchronize();

    uint32_t n_exact = 0U;
    cudaMemcpy(&n_exact, impl_->d_group_count, sizeof(uint32_t), cudaMemcpyDeviceToHost);
    if (n_exact > cap_groups) n_exact = cap_groups;
    stats_.last_exact_groups = n_exact;

    uint32_t n_total = n_exact;
    if (include_shifted && n_exact < cap_groups) {
        kernel_extract_shifted_hub_collisions<<<(n_tuples + blk - 1U) / blk, blk>>>(
            impl_->d_hub_keys_out, impl_->d_hub_vals_out, n_tuples,
            impl_->d_bank, K, value_limit_,
            impl_->d_ht_le2, ht_mask,
            impl_->d_bloom_d3, impl_->num_blocks_d3,
            impl_->d_groups, cap_groups, impl_->d_group_count);
        cudaDeviceSynchronize();
        cudaMemcpy(&n_total, impl_->d_group_count, sizeof(uint32_t), cudaMemcpyDeviceToHost);
        if (n_total > cap_groups) n_total = cap_groups;
    }
    stats_.last_shifted_groups = (n_total > n_exact) ? (n_total - n_exact) : 0U;

    auto ts1 = std::chrono::steady_clock::now();
    stats_.last_hub_sort_ms = std::chrono::duration<double, std::milli>(ts1 - ts0).count();

    if (n_total > 0U) {
        out.resize(n_total);
        cudaMemcpy(out.data(), impl_->d_groups, static_cast<size_t>(n_total) * sizeof(HubCollisionGroup), cudaMemcpyDeviceToHost);
    }
    return out;
}

}  // namespace cosynth
