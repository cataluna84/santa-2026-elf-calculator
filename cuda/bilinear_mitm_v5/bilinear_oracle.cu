#include "bilinear_oracle.cuh"

#include <cuda_runtime.h>
#include <cub/cub.cuh>
#include <thrust/device_ptr.h>
#include <thrust/scan.h>
#include <thrust/sort.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <thread>
#include <unordered_set>

namespace bilinear_mitm {

namespace {

using Clock = std::chrono::steady_clock;

inline double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

inline void cuda_check(cudaError_t err, const char* where) {
    if (err != cudaSuccess) {
        throw std::runtime_error(
            std::string("CUDA error at ") + where + ": " + cudaGetErrorString(err));
    }
}

inline size_t next_pow2_sz(size_t n) {
    size_t p = 1;
    while (p < n) p <<= 1;
    return p;
}

inline constexpr uint32_t kMaxRawD2 = 3500000U;
inline constexpr int kMaxConjChildren = 512;
inline constexpr int kMaxD2Segs = 2048;

struct D2RangeSegment {
    uint32_t ki;
    uint32_t u_lo;
    uint32_t u_cnt;
    uint32_t op_dir;
    uint64_t prefix_start;
};

// ============================================================================
// Device Helpers: 128-bit Blocked Bloom Filter & Open-Addressed le2 Hash Table
// ============================================================================

__device__ __forceinline__ void bloom_hash128(
    uint64_t v,
    uint64_t block_mask,
    uint64_t& block_idx,
    uint64_t& mask_lo,
    uint64_t& mask_hi) {
    bloom_hash128_u64(v, block_mask, block_idx, mask_lo, mask_hi);
}

__device__ __forceinline__ void bloom_insert(
    ulonglong2* __restrict__ bloom,
    uint64_t block_mask,
    uint64_t v) {
    uint64_t bidx, mlo, mhi;
    bloom_hash128(v, block_mask, bidx, mlo, mhi);
    atomicOr(reinterpret_cast<unsigned long long*>(&bloom[bidx].x),
             static_cast<unsigned long long>(mlo));
    atomicOr(reinterpret_cast<unsigned long long*>(&bloom[bidx].y),
             static_cast<unsigned long long>(mhi));
}

__device__ __forceinline__ bool bloom_test(
    const ulonglong2* __restrict__ bloom,
    uint64_t block_mask,
    uint64_t v) {
    uint64_t bidx, mlo, mhi;
    bloom_hash128(v, block_mask, bidx, mlo, mhi);
    ulonglong2 blk = __ldg(&bloom[bidx]);
    return ((blk.x & mlo) == mlo) && ((blk.y & mhi) == mhi);
}

__device__ __forceinline__ int le2_ht_find(
    const uint64_t* __restrict__ ht_keys,
    const uint32_t* __restrict__ ht_idx,
    uint32_t ht_mask,
    uint64_t val) {
    if (val == 0ULL) return -1;
    uint32_t slot = static_cast<uint32_t>(splitmix64(val)) & ht_mask;
    #pragma unroll 4
    for (int step = 0; step < 32; ++step) {
        uint64_t k = __ldg(&ht_keys[slot]);
        if (k == val) return static_cast<int>(__ldg(&ht_idx[slot]));
        if (k == 0ULL) return -1;
        slot = (slot + 1U) & ht_mask;
    }
    for (int step = 32; step < 512; ++step) {
        uint64_t k = ht_keys[slot];
        if (k == val) return static_cast<int>(ht_idx[slot]);
        if (k == 0ULL) return -1;
        slot = (slot + 1U) & ht_mask;
    }
    return -1;
}

__device__ __forceinline__ int binary_search_u64(
    const uint64_t* __restrict__ vals,
    int n,
    uint64_t target) {
    int lo = 0;
    int hi = n;
    while (lo < hi) {
        int mid = lo + ((hi - lo) >> 1);
        if (__ldg(&vals[mid]) < target) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    return lo;
}

__device__ __forceinline__ void emit_raw_hit(
    RawBilinearHit* __restrict__ out_hits,
    uint32_t* __restrict__ hit_count,
    const RawBilinearHit& h) {
    uint32_t idx = atomicAdd(hit_count, 1U);
    if (idx < static_cast<uint32_t>(kMaxRawHits)) {
        out_hits[idx] = h;
    }
}

__device__ __forceinline__ void probe_and_emit(
    uint64_t r_val,
    uint64_t p_val,
    uint32_t a_meta,
    uint32_t b_meta,
    uint8_t kernel_id,
    uint8_t combine_op,
    uint8_t dir_flag,
    uint8_t outer_op,
    uint16_t k_outer_idx,
    int base_cost,
    int max_cost_budget,
    uint64_t value_limit,
    const uint64_t* __restrict__ ht_keys,
    const uint32_t* __restrict__ ht_idx,
    const uint32_t* __restrict__ le2_meta,
    uint32_t ht_mask,
    const ulonglong2* __restrict__ bloom,
    uint64_t bloom_block_mask,
    int bloom_tier,  // 0=off, 2=D2_bloom, 3=D3_bloom
    RawBilinearHit* __restrict__ out_hits,
    uint32_t* __restrict__ hit_count,
    uint16_t k_outer_idx2 = 0xFFFFU) {
    // Allow +2 slack on GPU so shared-D1 deduplication on CPU can drop cost to <= budget.
    const int gpu_limit = max_cost_budget + 2;

    if (r_val == 0ULL) {
        if (base_cost <= gpu_limit) {
            RawBilinearHit h{};
            h.r_val = 0ULL;
            h.p_val = p_val;
            h.a_meta = a_meta;
            h.b_meta = b_meta;
            h.r_meta = kMetaNone;
            h.k_outer_idx = k_outer_idx;
            h.k_outer_idx2 = k_outer_idx2;
            h.kernel_id = kernel_id;
            h.r_src = RSRC_ZERO;
            h.combine_op = combine_op;
            h.dir_flag = dir_flag;
            h.outer_op = outer_op;
            h.est_cost = static_cast<uint8_t>(base_cost < 0 ? 0 : (base_cost > 255 ? 255 : base_cost));
            emit_raw_hit(out_hits, hit_count, h);
        }
        return;
    }

    if (r_val > value_limit) return;

    int found_idx = le2_ht_find(ht_keys, ht_idx, ht_mask, r_val);
    if (found_idx >= 0) {
        uint32_t rm = __ldg(&le2_meta[found_idx]);
        int c = base_cost + static_cast<int>(meta_tier(rm)) + 1;
        if (c <= gpu_limit) {
            RawBilinearHit h{};
            h.r_val = r_val;
            h.p_val = p_val;
            h.a_meta = a_meta;
            h.b_meta = b_meta;
            h.r_meta = rm;
            h.k_outer_idx = k_outer_idx;
            h.k_outer_idx2 = k_outer_idx2;
            h.kernel_id = kernel_id;
            h.r_src = RSRC_LE2;
            h.combine_op = combine_op;
            h.dir_flag = dir_flag;
            h.outer_op = outer_op;
            h.est_cost = static_cast<uint8_t>(c < 0 ? 0 : (c > 255 ? 255 : c));
            emit_raw_hit(out_hits, hit_count, h);
        }
        return;
    }

    if (bloom_tier > 0 && (base_cost + bloom_tier + 1) <= gpu_limit) {
        if (bloom_test(bloom, bloom_block_mask, r_val)) {
            RawBilinearHit h{};
            h.r_val = r_val;
            h.p_val = p_val;
            h.a_meta = a_meta;
            h.b_meta = b_meta;
            h.r_meta = kMetaNone;
            h.k_outer_idx = k_outer_idx;
            h.k_outer_idx2 = k_outer_idx2;
            h.kernel_id = kernel_id;
            h.r_src = RSRC_BLOOM;
            h.combine_op = combine_op;
            h.dir_flag = dir_flag;
            h.outer_op = outer_op;
            h.est_cost = static_cast<uint8_t>(base_cost + bloom_tier + 1);
            emit_raw_hit(out_hits, hit_count, h);
        }
    }
}

// ============================================================================
// Build Kernels: le1/D2 Generation, Deduplication, Hash Table, Dual-Tier Bloom
// ============================================================================

__global__ void k_seed_le1_raw(
    const uint64_t* __restrict__ d_K,
    int n_k,
    const D1Entry* __restrict__ d_D1,
    int n_d1,
    uint64_t* __restrict__ raw_vals,
    uint32_t* __restrict__ raw_meta) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < n_k) {
        raw_vals[tid] = d_K[tid];
        raw_meta[tid] = pack_le2_meta(0U, 0U, static_cast<uint32_t>(tid), 0U);
    } else if (tid < n_k + n_d1) {
        int di = tid - n_k;
        raw_vals[tid] = d_D1[di].val;
        raw_meta[tid] = pack_le2_meta(1U, d_D1[di].op, 0U, static_cast<uint32_t>(di));
    }
}

__global__ void k_gen_d2_raw(
    const uint64_t* __restrict__ d_K,
    const FastDiv64* __restrict__ d_K_div,
    int n_k,
    const D1Entry* __restrict__ d_D1,
    int n_d1,
    int d1_stride,
    int k_stride,
    uint64_t value_limit,
    uint64_t* __restrict__ raw_vals,
    uint32_t* __restrict__ raw_meta,
    uint32_t* __restrict__ raw_count) {
    int m_d1 = (n_d1 + d1_stride - 1) / d1_stride;
    int m_k = (n_k + k_stride - 1) / k_stride;
    uint64_t total = static_cast<uint64_t>(m_d1) * static_cast<uint64_t>(m_k);
    uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid >= total) return;

    int di = static_cast<int>(tid / static_cast<uint64_t>(m_k)) * d1_stride;
    int ki = static_cast<int>(tid % static_cast<uint64_t>(m_k)) * k_stride;
    if (di >= n_d1 || ki >= n_k) return;

    uint64_t u = d_D1[di].val;
    uint64_t k = d_K[ki];

    uint64_t local_v[8];
    uint32_t local_m[8];
    int n_loc = 0;

    auto push_v = [&](uint64_t v, D2OpDir dir) {
        if (v >= 1ULL && v <= value_limit) {
            local_v[n_loc] = v;
            local_m[n_loc] = pack_le2_meta(
                2U, static_cast<uint32_t>(dir), static_cast<uint32_t>(ki), static_cast<uint32_t>(di));
            ++n_loc;
        }
    };

    if (u <= value_limit - k) push_v(u + k, D2_U_ADD_K);
    if (u > k) push_v(u - k, D2_U_SUB_K);
    else if (k > u) push_v(k - u, D2_K_SUB_U);

    uint64_t prod = 0ULL;
    if (k >= 2ULL && u >= 2ULL && mul_le_limit(u, k, value_limit, prod)) {
        push_v(prod, D2_U_MUL_K);
    }
    uint64_t q = 0ULL;
    if (k >= 2ULL && u >= k && d_K_div[ki].try_div(u, q) && q >= 1ULL) {
        push_v(q, D2_U_DIV_K);
    }
    if (u >= 2ULL && k >= u && (k % u) == 0ULL) {
        push_v(k / u, D2_K_DIV_U);
    }
    if (ki == 0) {
        if (u <= value_limit - u) push_v(u + u, D2_U_DBL);
        if (u >= 2ULL && mul_le_limit(u, u, value_limit, prod)) push_v(prod, D2_U_SQ);
    }

    if (n_loc > 0) {
        uint32_t base = atomicAdd(raw_count, static_cast<uint32_t>(n_loc));
        for (int i = 0; i < n_loc; ++i) {
            if (base + static_cast<uint32_t>(i) < kMaxRawD2) {
                raw_vals[base + i] = local_v[i];
                raw_meta[base + i] = local_m[i];
            }
        }
    }
}

__global__ void k_mark_unique_runs(
    const uint64_t* __restrict__ sorted_vals,
    uint32_t n,
    uint32_t* __restrict__ is_first) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    is_first[i] = (i == 0U || sorted_vals[i] != sorted_vals[i - 1U]) ? 1U : 0U;
}

__global__ void k_compact_min_tier(
    const uint64_t* __restrict__ sorted_vals,
    const uint32_t* __restrict__ sorted_meta,
    const uint32_t* __restrict__ is_first,
    const uint32_t* __restrict__ out_pos,
    uint32_t n,
    uint64_t* __restrict__ uniq_vals,
    uint32_t* __restrict__ uniq_meta) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || is_first[i] == 0U) return;
    uint64_t v = sorted_vals[i];
    uint32_t best_m = sorted_meta[i];
    uint32_t best_t = meta_tier(best_m);
    for (uint32_t j = i + 1U; j < n && sorted_vals[j] == v; ++j) {
        uint32_t m = sorted_meta[j];
        uint32_t t = meta_tier(m);
        if (t < best_t || (t == best_t && m < best_m)) {
            best_t = t;
            best_m = m;
        }
    }
    uint32_t dst = out_pos[i];
    uniq_vals[dst] = v;
    uniq_meta[dst] = best_m;
}

__global__ void k_mark_subsample(
    const uint32_t* __restrict__ uniq_meta,
    uint32_t n_uniq,
    uint32_t keep_d2_target,
    uint32_t total_d2_est,
    uint32_t* __restrict__ keep_flag) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_uniq) return;
    if (meta_tier(uniq_meta[i]) < 2U) {
        keep_flag[i] = 1U;
    } else {
        uint64_t a = static_cast<uint64_t>(i) * static_cast<uint64_t>(keep_d2_target);
        uint64_t b = static_cast<uint64_t>(i + 1U) * static_cast<uint64_t>(keep_d2_target);
        keep_flag[i] = ((a / total_d2_est) != (b / total_d2_est)) ? 1U : 0U;
    }
}

__global__ void k_scatter_kept(
    const uint64_t* __restrict__ uniq_vals,
    const uint32_t* __restrict__ uniq_meta,
    const uint32_t* __restrict__ keep_flag,
    const uint32_t* __restrict__ out_pos,
    uint32_t n_uniq,
    uint32_t max_le2,
    uint64_t* __restrict__ le2_vals,
    uint32_t* __restrict__ le2_meta) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_uniq || keep_flag[i] == 0U) return;
    uint32_t dst = out_pos[i];
    if (dst < max_le2) {
        le2_vals[dst] = uniq_vals[i];
        le2_meta[dst] = uniq_meta[i];
    }
}

__global__ void k_build_le2_ht(
    const uint64_t* __restrict__ le2_vals,
    int n_le2,
    uint64_t* __restrict__ ht_keys,
    uint32_t* __restrict__ ht_idx,
    uint32_t ht_mask) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_le2) return;
    uint64_t v = le2_vals[i];
    uint32_t slot = static_cast<uint32_t>(splitmix64(v)) & ht_mask;
    while (true) {
        unsigned long long prev = atomicCAS(
            reinterpret_cast<unsigned long long*>(&ht_keys[slot]),
            0ULL,
            static_cast<unsigned long long>(v));
        if (prev == 0ULL || prev == static_cast<unsigned long long>(v)) {
            ht_idx[slot] = static_cast<uint32_t>(i);
            return;
        }
        slot = (slot + 1U) & ht_mask;
    }
}

__global__ void k_mark_le1(
    const uint32_t* __restrict__ le2_meta,
    int n_le2,
    uint32_t* __restrict__ flags) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_le2) return;
    flags[i] = (meta_tier(le2_meta[i]) <= 1U) ? 1U : 0U;
}

__global__ void k_scatter_le1_sorted(
    const uint64_t* __restrict__ le2_vals,
    const uint32_t* __restrict__ le2_meta,
    const uint32_t* __restrict__ flags,
    const uint32_t* __restrict__ scan,
    int n_le2,
    uint64_t* __restrict__ le1_vals,
    uint32_t* __restrict__ le1_meta) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_le2 || flags[i] == 0U) return;
    uint32_t dst = scan[i];
    le1_vals[dst] = le2_vals[i];
    le1_meta[dst] = le2_meta[i];
}

// v4: Build L2-cache-resident exact hash table for le1 = K U D1 (val -> meta)
__global__ void k_build_le1_ht(
    const uint64_t* __restrict__ le1_vals,
    const uint32_t* __restrict__ le1_meta,
    int n_le1,
    uint64_t* __restrict__ ht_keys,
    uint32_t* __restrict__ ht_meta,
    uint32_t ht_mask) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_le1) return;
    uint64_t v = le1_vals[i];
    uint32_t m = le1_meta[i];
    uint32_t slot = static_cast<uint32_t>(splitmix64(v)) & ht_mask;
    while (true) {
        unsigned long long prev = atomicCAS(
            reinterpret_cast<unsigned long long*>(&ht_keys[slot]),
            0ULL,
            static_cast<unsigned long long>(v));
        if (prev == 0ULL || prev == static_cast<unsigned long long>(v)) {
            ht_meta[slot] = m;
            return;
        }
        slot = (slot + 1U) & ht_mask;
    }
}

__device__ __forceinline__ uint32_t le1_ht_find_meta(
    const uint64_t* __restrict__ ht_keys,
    const uint32_t* __restrict__ ht_meta,
    uint32_t ht_mask,
    uint64_t val) {
    if (val == 0ULL) return kMetaNone;
    uint32_t slot = static_cast<uint32_t>(splitmix64(val)) & ht_mask;
    #pragma unroll 4
    for (int step = 0; step < 24; ++step) {
        uint64_t k = __ldg(&ht_keys[slot]);
        if (k == val) return __ldg(&ht_meta[slot]);
        if (k == 0ULL) return kMetaNone;
        slot = (slot + 1U) & ht_mask;
    }
    for (int step = 24; step < 256; ++step) {
        uint64_t k = ht_keys[slot];
        if (k == val) return ht_meta[slot];
        if (k == 0ULL) return kMetaNone;
        slot = (slot + 1U) & ht_mask;
    }
    return kMetaNone;
}

// v4: Build FastDiv64 table on GPU for le2 / le1 (zero CPU-to-GPU transfer!)
__global__ void k_build_fastdiv_table(
    const uint64_t* __restrict__ vals,
    int n,
    uint64_t value_limit,
    FastDiv64* __restrict__ out_div) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    out_div[i] = make_fast_div64(vals[i], value_limit);
}

// Full-D2 Bloom builder (for |K| > 64 Warm-Start mode): inserts D1 op K into 128-bit blocked Bloom!
__global__ void k_bloom_d2_full(
    const D1Entry* __restrict__ d_D1,
    int n_d1,
    int d1_stride,
    const uint64_t* __restrict__ d_K,
    const FastDiv64* __restrict__ d_K_div,
    int n_k,
    uint64_t value_limit,
    ulonglong2* __restrict__ bloom,
    uint64_t block_mask,
    unsigned long long* __restrict__ insert_counter) {
    int m_d1 = (n_d1 + d1_stride - 1) / d1_stride;
    uint64_t total = static_cast<uint64_t>(m_d1) * static_cast<uint64_t>(n_k);
    uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    uint64_t grid_stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;

    unsigned long long local_cnt = 0ULL;
    for (uint64_t idx = tid; idx < total; idx += grid_stride) {
        int di = static_cast<int>(idx / static_cast<uint64_t>(n_k)) * d1_stride;
        int ki = static_cast<int>(idx % static_cast<uint64_t>(n_k));
        if (di >= n_d1) continue;

        uint64_t u = d_D1[di].val;
        uint64_t k = d_K[ki];

        if (u <= value_limit - k) {
            bloom_insert(bloom, block_mask, u + k);
            ++local_cnt;
        }
        if (u > k) {
            bloom_insert(bloom, block_mask, u - k);
            ++local_cnt;
        } else if (k > u) {
            bloom_insert(bloom, block_mask, k - u);
            ++local_cnt;
        }
        uint64_t p = 0ULL;
        if (k >= 2ULL && u >= 2ULL && mul_le_limit(u, k, value_limit, p)) {
            bloom_insert(bloom, block_mask, p);
            ++local_cnt;
        }
        uint64_t q = 0ULL;
        if (k >= 2ULL && u >= k && d_K_div[ki].try_div(u, q) && q >= 1ULL) {
            bloom_insert(bloom, block_mask, q);
            ++local_cnt;
        }
        if (u >= 2ULL && k > u && (k % u) == 0ULL) {
            bloom_insert(bloom, block_mask, k / u);
            ++local_cnt;
        }
        if (ki == 0) {
            if (u <= value_limit - u) {
                bloom_insert(bloom, block_mask, u + u);
                ++local_cnt;
            }
            if (u >= 2ULL && mul_le_limit(u, u, value_limit, p)) {
                bloom_insert(bloom, block_mask, p);
                ++local_cnt;
            }
        }
    }
    if (local_cnt > 0ULL) atomicAdd(insert_counter, local_cnt);
}

__global__ void k_bloom_d3_tree(
    const D1Entry* __restrict__ d_D1,
    int n_d1,
    int stride,
    uint64_t value_limit,
    ulonglong2* __restrict__ bloom,
    uint64_t block_mask,
    unsigned long long* __restrict__ insert_counter) {
    int m = (n_d1 + stride - 1) / stride;
    uint64_t total_pairs = static_cast<uint64_t>(m) * static_cast<uint64_t>(m + 1) / 2ULL;
    uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    uint64_t grid_stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;

    unsigned long long local_cnt = 0ULL;
    for (uint64_t idx = tid; idx < total_pairs; idx += grid_stride) {
        double disc = sqrt(8.0 * static_cast<double>(idx) + 1.0);
        int b = static_cast<int>((disc - 1.0) * 0.5);
        while (static_cast<uint64_t>(b + 1) * static_cast<uint64_t>(b + 2) / 2ULL <= idx) ++b;
        while (static_cast<uint64_t>(b) * static_cast<uint64_t>(b + 1) / 2ULL > idx) --b;
        int a = static_cast<int>(idx - static_cast<uint64_t>(b) * static_cast<uint64_t>(b + 1) / 2ULL);

        int ia = a * stride;
        int ib = b * stride;
        if (ia >= n_d1 || ib >= n_d1) continue;

        uint64_t u = d_D1[ia].val;
        uint64_t v = d_D1[ib].val;
        if (u > v) {
            uint64_t tmp = u;
            u = v;
            v = tmp;
        }

        if (u <= value_limit - v) {
            bloom_insert(bloom, block_mask, u + v);
            ++local_cnt;
        }
        if (v > u) {
            bloom_insert(bloom, block_mask, v - u);
            ++local_cnt;
        }
        uint64_t p = 0ULL;
        if (u >= 2ULL && mul_le_limit(u, v, value_limit, p)) {
            bloom_insert(bloom, block_mask, p);
            ++local_cnt;
        }
        if (u >= 2ULL && v > u && (v % u) == 0ULL) {
            bloom_insert(bloom, block_mask, v / u);
            ++local_cnt;
        }
    }
    if (local_cnt > 0ULL) atomicAdd(insert_counter, local_cnt);
}

__global__ void k_bloom_d3_chain(
    const uint64_t* __restrict__ le2_vals,
    const uint32_t* __restrict__ le2_meta,
    int n_le2,
    int le2_stride,
    const uint64_t* __restrict__ d_K,
    const FastDiv64* __restrict__ d_K_div,
    int n_k,
    uint64_t value_limit,
    ulonglong2* __restrict__ bloom,
    uint64_t block_mask,
    unsigned long long* __restrict__ insert_counter) {
    int m = (n_le2 + le2_stride - 1) / le2_stride;
    uint64_t total = static_cast<uint64_t>(m) * static_cast<uint64_t>(n_k);
    uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    uint64_t grid_stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;

    unsigned long long local_cnt = 0ULL;
    for (uint64_t idx = tid; idx < total; idx += grid_stride) {
        int di = static_cast<int>(idx / static_cast<uint64_t>(n_k)) * le2_stride;
        int ki = static_cast<int>(idx % static_cast<uint64_t>(n_k));
        if (di >= n_le2) continue;
        if (meta_tier(le2_meta[di]) != 2U) continue;

        uint64_t d = le2_vals[di];
        uint64_t k = d_K[ki];

        if (d <= value_limit - k) {
            bloom_insert(bloom, block_mask, d + k);
            ++local_cnt;
        }
        if (d > k) {
            bloom_insert(bloom, block_mask, d - k);
            ++local_cnt;
        } else if (k > d) {
            bloom_insert(bloom, block_mask, k - d);
            ++local_cnt;
        }
        uint64_t p = 0ULL;
        if (k >= 2ULL && d >= 2ULL && mul_le_limit(d, k, value_limit, p)) {
            bloom_insert(bloom, block_mask, p);
            ++local_cnt;
        }
        uint64_t q = 0ULL;
        if (k >= 2ULL && d >= k && d_K_div[ki].try_div(d, q) && q >= 1ULL) {
            bloom_insert(bloom, block_mask, q);
            ++local_cnt;
        }
        if (d >= 2ULL && k > d && (k % d) == 0ULL) {
            bloom_insert(bloom, block_mask, k / d);
            ++local_cnt;
        }
    }
    if (local_cnt > 0ULL) atomicAdd(insert_counter, local_cnt);
}

// ============================================================================
// Probe Kernel 0: Direct (T in le2 U Bloom, T = B +- C, T = B * k, T = B / k)
// ============================================================================

__global__ void k_probe_direct(
    uint64_t T,
    uint64_t value_limit,
    int max_cost_budget,
    const uint64_t* __restrict__ d_K,
    const FastDiv64* __restrict__ d_K_div,
    int n_k,
    const uint64_t* __restrict__ le2_vals,
    const uint32_t* __restrict__ le2_meta,
    int n_le2,
    const uint64_t* __restrict__ ht_keys,
    const uint32_t* __restrict__ ht_idx,
    uint32_t ht_mask,
    const ulonglong2* __restrict__ bloom,
    uint64_t bloom_block_mask,
    int bloom_tier,
    RawBilinearHit* __restrict__ out_hits,
    uint32_t* __restrict__ hit_count) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;

    if (tid == 0) {
        int idx = le2_ht_find(ht_keys, ht_idx, ht_mask, T);
        if (idx >= 0) {
            uint32_t rm = le2_meta[idx];
            RawBilinearHit h{};
            h.r_val = T;
            h.p_val = T;
            h.a_meta = kMetaNone;
            h.b_meta = kMetaNone;
            h.r_meta = rm;
            h.k_outer_idx = 0xFFFFU;
            h.k_outer_idx2 = 0xFFFFU;
            h.kernel_id = KERN_DIRECT;
            h.r_src = RSRC_LE2;
            h.combine_op = OP_ADD;
            h.dir_flag = 0;
            h.outer_op = OUTER_NONE;
            h.est_cost = static_cast<uint8_t>(meta_tier(rm));
            emit_raw_hit(out_hits, hit_count, h);
        } else if (bloom_tier > 0 && bloom_tier <= max_cost_budget + 2 &&
                   bloom_test(bloom, bloom_block_mask, T)) {
            RawBilinearHit h{};
            h.r_val = T;
            h.p_val = T;
            h.a_meta = kMetaNone;
            h.b_meta = kMetaNone;
            h.r_meta = kMetaNone;
            h.k_outer_idx = 0xFFFFU;
            h.k_outer_idx2 = 0xFFFFU;
            h.kernel_id = KERN_DIRECT;
            h.r_src = RSRC_BLOOM;
            h.combine_op = OP_ADD;
            h.dir_flag = 0;
            h.outer_op = OUTER_NONE;
            h.est_cost = static_cast<uint8_t>(bloom_tier);
            emit_raw_hit(out_hits, hit_count, h);
        }

        for (int ki = 0; ki < n_k; ++ki) {
            uint64_t k = d_K[ki];
            if (k < 2ULL) continue;
            uint64_t tk = 0ULL;
            if (mul_le_limit(T, k, value_limit, tk)) {
                probe_and_emit(
                    tk, T, kMetaNone, kMetaNone, KERN_DIRECT, OP_DIV, 0,
                    OUTER_DIV_K, static_cast<uint16_t>(ki), 0, max_cost_budget, value_limit,
                    ht_keys, ht_idx, le2_meta, ht_mask, bloom, bloom_block_mask, bloom_tier,
                    out_hits, hit_count);
            }
            uint64_t q = 0ULL;
            if (d_K_div[ki].try_div(T, q) && q >= 1ULL) {
                uint32_t km = pack_le2_meta(0U, 0U, static_cast<uint32_t>(ki), 0U);
                probe_and_emit(
                    q, T, km, kMetaNone, KERN_DIRECT, OP_MUL, 0,
                    OUTER_NONE, 0xFFFFU, 0, max_cost_budget, value_limit,
                    ht_keys, ht_idx, le2_meta, ht_mask, bloom, bloom_block_mask, bloom_tier,
                    out_hits, hit_count);
            }
        }
    }

    if (tid >= n_le2) return;
    uint64_t B = le2_vals[tid];
    uint32_t b_m = le2_meta[tid];
    int b_cost = static_cast<int>(meta_tier(b_m));
    if (b_cost + 1 > max_cost_budget + 2) return;

    if (B < T && B <= (T >> 1)) {
        probe_and_emit(
            T - B, B, kMetaNone, b_m, KERN_DIRECT, OP_ADD, 0,
            OUTER_NONE, 0xFFFFU, b_cost, max_cost_budget, value_limit,
            ht_keys, ht_idx, le2_meta, ht_mask, bloom, bloom_block_mask, bloom_tier,
            out_hits, hit_count);
    }
    if (B > T) {
        probe_and_emit(
            B - T, B, kMetaNone, b_m, KERN_DIRECT, OP_SUB, 0,
            OUTER_NONE, 0xFFFFU, b_cost, max_cost_budget, value_limit,
            ht_keys, ht_idx, le2_meta, ht_mask, bloom, bloom_block_mask, bloom_tier,
            out_hits, hit_count);
    }
    if (B <= value_limit - T) {
        probe_and_emit(
            T + B, B, kMetaNone, b_m, KERN_DIRECT, OP_SUB, 1,
            OUTER_NONE, 0xFFFFU, b_cost, max_cost_budget, value_limit,
            ht_keys, ht_idx, le2_meta, ht_mask, bloom, bloom_block_mask, bloom_tier,
            out_hits, hit_count);
    }
}

// ============================================================================
// Probe Kernel 1A: Fast L2-Resident le1 x le1 Bilinear-MITM (A, B in K U D1 -> 5-6 ops w/ D2_Bloom!)
// ============================================================================

__global__ void k_probe_bilinear_le1(
    uint64_t T,
    uint64_t a_max,
    uint64_t value_limit,
    int max_cost_budget,
    int knn_le1,
    const uint64_t* __restrict__ le1_vals,
    const uint32_t* __restrict__ le1_meta,
    int n_le1,
    const uint64_t* __restrict__ ht_keys,
    const uint32_t* __restrict__ ht_idx,
    const uint32_t* __restrict__ le2_meta,
    uint32_t ht_mask,
    const ulonglong2* __restrict__ bloom,
    uint64_t bloom_block_mask,
    int bloom_tier,
    RawBilinearHit* __restrict__ out_hits,
    uint32_t* __restrict__ hit_count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_le1) return;

    uint64_t A = le1_vals[i];
    if (A < 2ULL || A > T) return;
    uint32_t a_m = le1_meta[i];
    uint32_t a_tier = meta_tier(a_m);
    if (a_tier == 1U && A > a_max) return;

    uint64_t q_est = T / A;
    if (q_est < 2ULL) return;

    int pos = binary_search_u64(le1_vals, n_le1, q_est);
    int half = knn_le1 >> 1;
    int lo = pos - half;
    int hi = pos + (knn_le1 - half);
    if (lo < 0) lo = 0;
    if (hi > n_le1) hi = n_le1;

    for (int j = lo; j < hi; ++j) {
        uint64_t B = __ldg(&le1_vals[j]);
        if (B < 2ULL) continue;
        uint64_t P = 0ULL;
        if (!mul_le_limit(A, B, value_limit, P)) continue;

        uint32_t b_m = __ldg(&le1_meta[j]);
        uint32_t b_tier = meta_tier(b_m);

        int base_cost = static_cast<int>(a_tier) + static_cast<int>(b_tier) + 1;
        if (i == j) base_cost -= static_cast<int>(a_tier);

        uint64_t r = (P >= T) ? (P - T) : (T - P);
        uint8_t comb_op = (P >= T) ? OP_SUB : OP_ADD;

        probe_and_emit(
            r, P, a_m, b_m, KERN_BILINEAR, comb_op, 0,
            OUTER_NONE, 0xFFFFU, base_cost, max_cost_budget, value_limit,
            ht_keys, ht_idx, le2_meta, ht_mask, bloom, bloom_block_mask, bloom_tier,
            out_hits, hit_count);
    }
}

// ============================================================================
// Probe Kernel 1B: Full sorted_le2 Bilinear-MITM T = A * B +- C
// ============================================================================

__global__ void k_probe_bilinear(
    uint64_t T,
    uint64_t a_max_d2,
    uint64_t value_limit,
    int max_cost_budget,
    int knn_d2,
    int knn_le1,
    const uint64_t* __restrict__ le2_vals,
    const uint32_t* __restrict__ le2_meta,
    int n_le2,
    const uint64_t* __restrict__ ht_keys,
    const uint32_t* __restrict__ ht_idx,
    uint32_t ht_mask,
    const ulonglong2* __restrict__ bloom,
    uint64_t bloom_block_mask,
    int bloom_tier,
    RawBilinearHit* __restrict__ out_hits,
    uint32_t* __restrict__ hit_count,
    bool collect_small_rems,
    uint64_t small_rem_thresh,
    SmallRemRecord* __restrict__ out_small_rems,
    uint32_t* __restrict__ small_rem_count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_le2) return;

    uint64_t A = le2_vals[i];
    if (A < 2ULL || A > T) return;

    uint32_t a_m = le2_meta[i];
    uint32_t a_tier = meta_tier(a_m);
    if (a_tier == 2U && A > a_max_d2) return;

    int knn = (a_tier <= 1U) ? knn_le1 : knn_d2;
    uint64_t q_est = T / A;
    if (q_est < 2ULL) return;

    int pos = binary_search_u64(le2_vals, n_le2, q_est);
    int half = knn >> 1;
    int lo = pos - half;
    int hi = pos + (knn - half);
    if (lo < 0) lo = 0;
    if (hi > n_le2) hi = n_le2;

    uint32_t a_d1 = (a_tier >= 1U) ? meta_d1_idx(a_m) : 0xFFFFFFFFU;

    for (int j = lo; j < hi; ++j) {
        uint64_t B = __ldg(&le2_vals[j]);
        if (B < 2ULL) continue;
        uint64_t P = 0ULL;
        if (!mul_le_limit(A, B, value_limit, P)) continue;

        uint32_t b_m = __ldg(&le2_meta[j]);
        uint32_t b_tier = meta_tier(b_m);

        int base_cost = static_cast<int>(a_tier) + static_cast<int>(b_tier) + 1;
        if (i == j) {
            base_cost -= static_cast<int>(a_tier);
        } else if (a_tier >= 1U && b_tier >= 1U && meta_d1_idx(b_m) == a_d1) {
            base_cost -= 1;
        }

        uint64_t r = (P >= T) ? (P - T) : (T - P);
        uint8_t comb_op = (P >= T) ? OP_SUB : OP_ADD;

        probe_and_emit(
            r, P, a_m, b_m, KERN_BILINEAR, comb_op, 0,
            OUTER_NONE, 0xFFFFU, base_cost, max_cost_budget, value_limit,
            ht_keys, ht_idx, le2_meta, ht_mask, bloom, bloom_block_mask, bloom_tier,
            out_hits, hit_count);

        if (collect_small_rems && r > 0ULL && r <= small_rem_thresh) {
            uint32_t sr_idx = atomicAdd(small_rem_count, 1U);
            if (sr_idx < static_cast<uint32_t>(kMaxSmallRems)) {
                SmallRemRecord rec{};
                rec.r_val = r;
                rec.p_val = P;
                rec.a_meta = a_m;
                rec.b_meta = b_m;
                rec.combine_op = comb_op;
                rec.dir_flag = 0;
                rec.base_cost = static_cast<uint8_t>(base_cost + 1);
                out_small_rems[sr_idx] = rec;
            }
        }
    }
}

// ============================================================================
// Probe Kernel 2: Scaled (T' = T * k <= L) & Shifted (T' = T +- k) Bilinear
// ============================================================================

struct ScaledGoal {
    uint64_t T_scaled;
    uint64_t a_max;
    uint16_t k_idx;
    uint16_t k_idx2;
    uint8_t outer_op;
    uint8_t extra_cost;  // 1 for single outer op, 2 for exact 2-op quotient peel
    uint8_t pad[2];
};

// Direct / Additive probe on Scaled & Quotient-Peeled goals:
// Checks Tp in le2 U Bloom AND Tp = B +- C (B in le1, C in le2 U Bloom)!
__global__ void k_probe_scaled_direct_le1(
    const ScaledGoal* __restrict__ goals,
    int n_goals,
    uint64_t value_limit,
    int max_cost_budget,
    const uint64_t* __restrict__ le1_vals,
    const uint32_t* __restrict__ le1_meta,
    int n_le1,
    const uint64_t* __restrict__ ht_keys,
    const uint32_t* __restrict__ ht_idx,
    const uint32_t* __restrict__ le2_meta,
    uint32_t ht_mask,
    const ulonglong2* __restrict__ bloom,
    uint64_t bloom_block_mask,
    int bloom_tier,
    RawBilinearHit* __restrict__ out_hits,
    uint32_t* __restrict__ hit_count) {
    int g = blockIdx.y;
    if (g >= n_goals) return;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    const ScaledGoal goal = goals[g];
    const uint64_t Tp = goal.T_scaled;
    const int ec = static_cast<int>(goal.extra_cost);

    if (i == 0) {
        // Direct check: Tp in le2 U Bloom!
        int found_idx = le2_ht_find(ht_keys, ht_idx, ht_mask, Tp);
        if (found_idx >= 0) {
            uint32_t rm = __ldg(&le2_meta[found_idx]);
            int c = static_cast<int>(meta_tier(rm)) + ec;
            if (c <= max_cost_budget + 2) {
                RawBilinearHit h{};
                h.r_val = Tp;
                h.p_val = Tp;
                h.a_meta = kMetaNone;
                h.b_meta = kMetaNone;
                h.r_meta = rm;
                h.k_outer_idx = goal.k_idx;
                h.k_outer_idx2 = goal.k_idx2;
                h.kernel_id = KERN_DIRECT;
                h.r_src = RSRC_LE2;
                h.combine_op = OP_ADD;
                h.dir_flag = 0;
                h.outer_op = goal.outer_op;
                h.est_cost = static_cast<uint8_t>(c);
                emit_raw_hit(out_hits, hit_count, h);
            }
        } else if (bloom_tier > 0 && bloom_tier + ec <= max_cost_budget + 2 &&
                   bloom_test(bloom, bloom_block_mask, Tp)) {
            RawBilinearHit h{};
            h.r_val = Tp;
            h.p_val = Tp;
            h.a_meta = kMetaNone;
            h.b_meta = kMetaNone;
            h.r_meta = kMetaNone;
            h.k_outer_idx = goal.k_idx;
            h.k_outer_idx2 = goal.k_idx2;
            h.kernel_id = KERN_DIRECT;
            h.r_src = RSRC_BLOOM;
            h.combine_op = OP_ADD;
            h.dir_flag = 0;
            h.outer_op = goal.outer_op;
            h.est_cost = static_cast<uint8_t>(bloom_tier + ec);
            emit_raw_hit(out_hits, hit_count, h);
        }
    }

    if (i >= n_le1) return;
    uint64_t B = le1_vals[i];
    uint32_t b_m = le1_meta[i];
    int base_c = static_cast<int>(meta_tier(b_m)) + ec;
    if (base_c + 1 > max_cost_budget + 2) return;

    if (B < Tp && B <= (Tp >> 1)) {
        probe_and_emit(
            Tp - B, B, kMetaNone, b_m, KERN_DIRECT, OP_ADD, 0,
            goal.outer_op, goal.k_idx, base_c, max_cost_budget, value_limit,
            ht_keys, ht_idx, le2_meta, ht_mask, bloom, bloom_block_mask, bloom_tier,
            out_hits, hit_count, goal.k_idx2);
    }
    if (B > Tp) {
        probe_and_emit(
            B - Tp, B, kMetaNone, b_m, KERN_DIRECT, OP_SUB, 0,
            goal.outer_op, goal.k_idx, base_c, max_cost_budget, value_limit,
            ht_keys, ht_idx, le2_meta, ht_mask, bloom, bloom_block_mask, bloom_tier,
            out_hits, hit_count, goal.k_idx2);
    }
    if (B <= value_limit - Tp) {
        probe_and_emit(
            Tp + B, B, kMetaNone, b_m, KERN_DIRECT, OP_SUB, 1,
            goal.outer_op, goal.k_idx, base_c, max_cost_budget, value_limit,
            ht_keys, ht_idx, le2_meta, ht_mask, bloom, bloom_block_mask, bloom_tier,
            out_hits, hit_count, goal.k_idx2);
    }
}

__global__ void k_probe_scaled_le1(
    const ScaledGoal* __restrict__ goals,
    int n_goals,
    uint64_t value_limit,
    int max_cost_budget,
    int knn_le1,
    const uint64_t* __restrict__ le1_vals,
    const uint32_t* __restrict__ le1_meta,
    int n_le1,
    const uint64_t* __restrict__ ht_keys,
    const uint32_t* __restrict__ ht_idx,
    const uint32_t* __restrict__ le2_meta,
    uint32_t ht_mask,
    const ulonglong2* __restrict__ bloom,
    uint64_t bloom_block_mask,
    int bloom_tier,
    RawBilinearHit* __restrict__ out_hits,
    uint32_t* __restrict__ hit_count) {
    int g = blockIdx.y;
    if (g >= n_goals) return;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_le1) return;

    const ScaledGoal goal = goals[g];
    uint64_t Tp = goal.T_scaled;
    uint64_t A = le1_vals[i];
    if (A < 2ULL || A > Tp) return;

    uint32_t a_m = le1_meta[i];
    uint32_t a_tier = meta_tier(a_m);
    if (a_tier == 1U && A > goal.a_max) return;

    uint64_t q_est = Tp / A;
    if (q_est < 2ULL) return;

    int pos = binary_search_u64(le1_vals, n_le1, q_est);
    int half = knn_le1 >> 1;
    int lo = (pos > half) ? (pos - half) : 0;
    int hi = (pos + (knn_le1 - half) < n_le1) ? (pos + (knn_le1 - half)) : n_le1;

    for (int j = lo; j < hi; ++j) {
        uint64_t B = __ldg(&le1_vals[j]);
        if (B < 2ULL) continue;
        uint64_t P = 0ULL;
        if (!mul_le_limit(A, B, value_limit, P)) continue;

        uint32_t b_m = __ldg(&le1_meta[j]);
        uint32_t b_tier = meta_tier(b_m);
        int base_cost = static_cast<int>(a_tier) + static_cast<int>(b_tier) + 1 + static_cast<int>(goal.extra_cost);
        if (i == j) base_cost -= static_cast<int>(a_tier);

        uint64_t r = (P >= Tp) ? (P - Tp) : (Tp - P);
        uint8_t comb_op = (P >= Tp) ? OP_SUB : OP_ADD;

        probe_and_emit(
            r, P, a_m, b_m, KERN_SCALED_SHIFTED, comb_op, 0,
            goal.outer_op, goal.k_idx, base_cost, max_cost_budget, value_limit,
            ht_keys, ht_idx, le2_meta, ht_mask, bloom, bloom_block_mask, bloom_tier,
            out_hits, hit_count, goal.k_idx2);
    }
}

__global__ void k_probe_scaled_bilinear(
    const ScaledGoal* __restrict__ goals,
    int n_goals,
    uint64_t value_limit,
    int max_cost_budget,
    int knn_d2,
    int knn_le1,
    const uint64_t* __restrict__ le2_vals,
    const uint32_t* __restrict__ le2_meta,
    int n_le2,
    const uint64_t* __restrict__ ht_keys,
    const uint32_t* __restrict__ ht_idx,
    uint32_t ht_mask,
    const ulonglong2* __restrict__ bloom,
    uint64_t bloom_block_mask,
    int bloom_tier,
    RawBilinearHit* __restrict__ out_hits,
    uint32_t* __restrict__ hit_count) {
    int g = blockIdx.y;
    if (g >= n_goals) return;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_le2) return;

    const ScaledGoal goal = goals[g];
    uint64_t Tp = goal.T_scaled;
    uint64_t A = le2_vals[i];
    if (A < 2ULL || A > Tp) return;

    uint32_t a_m = le2_meta[i];
    uint32_t a_tier = meta_tier(a_m);
    if (a_tier == 2U && A > goal.a_max) return;

    int knn = (a_tier <= 1U) ? knn_le1 : knn_d2;
    uint64_t q_est = Tp / A;
    if (q_est < 2ULL) return;

    int pos = binary_search_u64(le2_vals, n_le2, q_est);
    int half = knn >> 1;
    int lo = (pos > half) ? (pos - half) : 0;
    int hi = (pos + (knn - half) < n_le2) ? (pos + (knn - half)) : n_le2;

    uint32_t a_d1 = (a_tier >= 1U) ? meta_d1_idx(a_m) : 0xFFFFFFFFU;

    for (int j = lo; j < hi; ++j) {
        uint64_t B = __ldg(&le2_vals[j]);
        if (B < 2ULL) continue;
        uint64_t P = 0ULL;
        if (!mul_le_limit(A, B, value_limit, P)) continue;

        uint32_t b_m = __ldg(&le2_meta[j]);
        uint32_t b_tier = meta_tier(b_m);

        int base_cost = static_cast<int>(a_tier) + static_cast<int>(b_tier) + 1 + static_cast<int>(goal.extra_cost);
        if (i == j) {
            base_cost -= static_cast<int>(a_tier);
        } else if (a_tier >= 1U && b_tier >= 1U && meta_d1_idx(b_m) == a_d1) {
            base_cost -= 1;
        }

        uint64_t r = (P >= Tp) ? (P - Tp) : (Tp - P);
        uint8_t comb_op = (P >= Tp) ? OP_SUB : OP_ADD;

        probe_and_emit(
            r, P, a_m, b_m, KERN_SCALED_SHIFTED, comb_op, 0,
            goal.outer_op, goal.k_idx, base_cost, max_cost_budget, value_limit,
            ht_keys, ht_idx, le2_meta, ht_mask, bloom, bloom_block_mask, bloom_tier,
            out_hits, hit_count, goal.k_idx2);
    }
}

// ============================================================================
// Probe Kernel 3: Shared-D1 Conjugate Quadratic T = (u op1 k1)*(u op2 k2) +- C
// ============================================================================

__global__ void k_probe_conjugate_u(
    uint64_t T,
    uint64_t a_max,
    uint64_t value_limit,
    int max_cost_budget,
    const uint64_t* __restrict__ d_K,
    const FastDiv64* __restrict__ d_K_div,
    int n_k,
    const D1Entry* __restrict__ d_D1,
    int n_d1,
    int d1_offset,
    int d1_stride,
    const uint64_t* __restrict__ ht_keys,
    const uint32_t* __restrict__ ht_idx,
    const uint32_t* __restrict__ le2_meta,
    uint32_t ht_mask,
    const ulonglong2* __restrict__ bloom,
    uint64_t bloom_block_mask,
    int bloom_tier,
    RawBilinearHit* __restrict__ out_hits,
    uint32_t* __restrict__ hit_count) {
    int ui = d1_offset + blockIdx.x * d1_stride;
    if (ui >= n_d1) return;

    __shared__ uint64_t sh_val[kMaxConjChildren];
    __shared__ uint32_t sh_meta[kMaxConjChildren];
    __shared__ uint32_t sh_cnt;

    int tid = threadIdx.x;
    if (tid == 0) sh_cnt = 0U;
    __syncthreads();

    uint64_t u = d_D1[ui].val;

    auto push_child = [&](uint64_t v, uint32_t m) {
        if (v < 2ULL || v > value_limit) return;
        uint32_t pos = atomicAdd(&sh_cnt, 1U);
        if (pos < static_cast<uint32_t>(kMaxConjChildren)) {
            sh_val[pos] = v;
            sh_meta[pos] = m;
        }
    };

    if (tid == 0) {
        push_child(u, pack_le2_meta(1U, d_D1[ui].op, 0U, static_cast<uint32_t>(ui)));
        if (u <= value_limit - u) {
            push_child(u + u, pack_le2_meta(2U, D2_U_DBL, 0U, static_cast<uint32_t>(ui)));
        }
        uint64_t sq = 0ULL;
        if (u >= 2ULL && mul_le_limit(u, u, value_limit, sq)) {
            push_child(sq, pack_le2_meta(2U, D2_U_SQ, 0U, static_cast<uint32_t>(ui)));
        }
    }

    int k_step = (n_k > 96) ? ((n_k + 95) / 96) : 1;
    for (int ki = tid * k_step; ki < n_k; ki += blockDim.x * k_step) {
        uint64_t k = d_K[ki];
        uint32_t ku = static_cast<uint32_t>(ki);
        uint32_t du = static_cast<uint32_t>(ui);
        if (u <= value_limit - k) push_child(u + k, pack_le2_meta(2U, D2_U_ADD_K, ku, du));
        if (u > k) push_child(u - k, pack_le2_meta(2U, D2_U_SUB_K, ku, du));
        else if (k > u) push_child(k - u, pack_le2_meta(2U, D2_K_SUB_U, ku, du));
        uint64_t prod = 0ULL;
        if (k >= 2ULL && u >= 2ULL && mul_le_limit(u, k, value_limit, prod)) {
            push_child(prod, pack_le2_meta(2U, D2_U_MUL_K, ku, du));
        }
        uint64_t q = 0ULL;
        if (k >= 2ULL && u >= k && d_K_div[ki].try_div(u, q) && q >= 2ULL) {
            push_child(q, pack_le2_meta(2U, D2_U_DIV_K, ku, du));
        }
        if (u >= 2ULL && k >= u && (k % u) == 0ULL && (k / u) >= 2ULL) {
            push_child(k / u, pack_le2_meta(2U, D2_K_DIV_U, ku, du));
        }
    }
    __syncthreads();

    uint32_t cnt = sh_cnt;
    if (cnt > static_cast<uint32_t>(kMaxConjChildren)) cnt = static_cast<uint32_t>(kMaxConjChildren);
    if (cnt < 2U) return;

    for (int i = tid; i < kMaxConjChildren; i += blockDim.x) {
        if (static_cast<uint32_t>(i) >= cnt) {
            sh_val[i] = ~0ULL;
            sh_meta[i] = kMetaNone;
        }
    }
    __syncthreads();

    for (int k_sz = 2; k_sz <= kMaxConjChildren; k_sz <<= 1) {
        for (int j_step = k_sz >> 1; j_step > 0; j_step >>= 1) {
            for (int idx = tid; idx < kMaxConjChildren; idx += blockDim.x) {
                int ixj = idx ^ j_step;
                if (ixj > idx) {
                    bool asc = ((idx & k_sz) == 0);
                    uint64_t va = sh_val[idx];
                    uint64_t vb = sh_val[ixj];
                    bool swap_it = asc ? (va > vb) : (va < vb);
                    if (swap_it) {
                        sh_val[idx] = vb;
                        sh_val[ixj] = va;
                        uint32_t ma = sh_meta[idx];
                        sh_meta[idx] = sh_meta[ixj];
                        sh_meta[ixj] = ma;
                    }
                }
            }
            __syncthreads();
        }
    }

    int n_c = static_cast<int>(cnt);
    for (int i = tid; i < n_c; i += blockDim.x) {
        uint64_t A = sh_val[i];
        if (A > a_max || A > T) continue;
        if (i > 0 && sh_val[i - 1] == A) continue;

        uint32_t a_m = sh_meta[i];
        uint32_t a_tier = meta_tier(a_m);
        uint64_t q_est = T / A;
        if (q_est < 2ULL) continue;

        int lo = 0, hi = n_c;
        while (lo < hi) {
            int mid = (lo + hi) >> 1;
            if (sh_val[mid] < q_est) lo = mid + 1;
            else hi = mid;
        }

        int j_lo = (lo > 2) ? (lo - 2) : 0;
        int j_hi = (lo + 2 < n_c) ? (lo + 2) : n_c;
        for (int j = j_lo; j < j_hi; ++j) {
            uint64_t B = sh_val[j];
            if (j > j_lo && sh_val[j - 1] == B) continue;
            uint64_t P = 0ULL;
            if (!mul_le_limit(A, B, value_limit, P)) continue;

            uint32_t b_m = sh_meta[j];
            uint32_t b_tier = meta_tier(b_m);

            int base_cost = 1 + ((a_tier == 2U) ? 1 : 0) + ((b_tier == 2U && A != B) ? 1 : 0) + 1;
            uint64_t r = (P >= T) ? (P - T) : (T - P);
            uint8_t comb_op = (P >= T) ? OP_SUB : OP_ADD;

            probe_and_emit(
                r, P, a_m, b_m, KERN_CONJUGATE_U, comb_op, 0,
                OUTER_NONE, 0xFFFFU, base_cost, max_cost_budget, value_limit,
                ht_keys, ht_idx, le2_meta, ht_mask, bloom, bloom_block_mask, bloom_tier,
                out_hits, hit_count);
        }
    }
}

// ============================================================================
// Probe Kernel 4A & 4B: Exact-Divisibility Linear/Bilinear T = Q * C +- D
// ============================================================================

__global__ void k_probe_exact_div_k(
    uint64_t T,
    uint64_t value_limit,
    int max_cost_budget,
    const uint64_t* __restrict__ d_K,
    const FastDiv64* __restrict__ d_K_div,
    int n_k,
    const uint64_t* __restrict__ d_vals,
    const uint32_t* __restrict__ d_meta,
    int n_d,
    const uint64_t* __restrict__ ht_keys,
    const uint32_t* __restrict__ ht_idx,
    const uint32_t* __restrict__ le2_meta,
    uint32_t ht_mask,
    const ulonglong2* __restrict__ bloom,
    uint64_t bloom_block_mask,
    int bloom_tier,
    RawBilinearHit* __restrict__ out_hits,
    uint32_t* __restrict__ hit_count) {
    int ki = blockIdx.y;
    if (ki >= n_k) return;
    uint64_t C = d_K[ki];
    if (C < 2ULL) return;
    int di = blockIdx.x * blockDim.x + threadIdx.x;
    if (di >= n_d) return;

    uint64_t D = d_vals[di];
    uint32_t d_m = d_meta[di];
    int base_cost = static_cast<int>(meta_tier(d_m)) + 1;
    if (base_cost + 1 > max_cost_budget + 2) return;

    uint32_t c_m = pack_le2_meta(0U, 0U, static_cast<uint32_t>(ki), 0U);
    const FastDiv64 fd = d_K_div[ki];
    uint64_t Q = 0ULL;

    if (T > D && fd.try_div(T - D, Q) && Q >= 2ULL) {
        probe_and_emit(
            Q, T - D, c_m, d_m, KERN_EXACT_DIV, OP_ADD, 0,
            OUTER_NONE, 0xFFFFU, base_cost, max_cost_budget, value_limit,
            ht_keys, ht_idx, le2_meta, ht_mask, bloom, bloom_block_mask, bloom_tier,
            out_hits, hit_count);
    }
    if (D <= value_limit - T && fd.try_div(T + D, Q) && Q >= 2ULL) {
        probe_and_emit(
            Q, T + D, c_m, d_m, KERN_EXACT_DIV, OP_SUB, 0,
            OUTER_NONE, 0xFFFFU, base_cost, max_cost_budget, value_limit,
            ht_keys, ht_idx, le2_meta, ht_mask, bloom, bloom_block_mask, bloom_tier,
            out_hits, hit_count);
    }
    if (D > T && fd.try_div(D - T, Q) && Q >= 2ULL) {
        probe_and_emit(
            Q, D - T, c_m, d_m, KERN_EXACT_DIV, OP_SUB, 1,
            OUTER_NONE, 0xFFFFU, base_cost, max_cost_budget, value_limit,
            ht_keys, ht_idx, le2_meta, ht_mask, bloom, bloom_block_mask, bloom_tier,
            out_hits, hit_count);
    }
}

__global__ void k_probe_exact_div_d1(
    uint64_t T,
    uint64_t value_limit,
    int max_cost_budget,
    const D1Entry* __restrict__ d_D1,
    const FastDiv64* __restrict__ d_D1_div,
    int n_d1_use,
    int d1_stride,
    const uint64_t* __restrict__ le1_vals,
    const uint32_t* __restrict__ le1_meta,
    int n_le1_use,
    int le1_stride,
    const uint64_t* __restrict__ ht_keys,
    const uint32_t* __restrict__ ht_idx,
    const uint32_t* __restrict__ le2_meta,
    uint32_t ht_mask,
    const ulonglong2* __restrict__ bloom,
    uint64_t bloom_block_mask,
    int bloom_tier,
    RawBilinearHit* __restrict__ out_hits,
    uint32_t* __restrict__ hit_count) {
    uint64_t total = static_cast<uint64_t>(n_d1_use) * static_cast<uint64_t>(n_le1_use);
    uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;

    for (uint64_t idx = tid; idx < total; idx += stride) {
        int ci = static_cast<int>(idx / static_cast<uint64_t>(n_le1_use)) * d1_stride;
        int dj = static_cast<int>(idx % static_cast<uint64_t>(n_le1_use)) * le1_stride;

        uint64_t C = d_D1[ci].val;
        if (C < 2ULL) continue;
        uint64_t D = le1_vals[dj];
        uint32_t d_m = le1_meta[dj];

        int base_cost = 1 + static_cast<int>(meta_tier(d_m)) + 1;
        if (base_cost + 1 > max_cost_budget + 2) continue;

        uint32_t c_m = pack_le2_meta(1U, d_D1[ci].op, 0U, static_cast<uint32_t>(ci));
        const FastDiv64 fd = d_D1_div[ci];
        uint64_t Q = 0ULL;

        if (T > D && fd.try_div(T - D, Q) && Q >= 2ULL) {
            probe_and_emit(
                Q, T - D, c_m, d_m, KERN_EXACT_DIV, OP_ADD, 0,
                OUTER_NONE, 0xFFFFU, base_cost, max_cost_budget, value_limit,
                ht_keys, ht_idx, le2_meta, ht_mask, bloom, bloom_block_mask, bloom_tier,
                out_hits, hit_count);
        }
        if (D <= value_limit - T && fd.try_div(T + D, Q) && Q >= 2ULL) {
            probe_and_emit(
                Q, T + D, c_m, d_m, KERN_EXACT_DIV, OP_SUB, 0,
                OUTER_NONE, 0xFFFFU, base_cost, max_cost_budget, value_limit,
                ht_keys, ht_idx, le2_meta, ht_mask, bloom, bloom_block_mask, bloom_tier,
                out_hits, hit_count);
        }
        if (D > T && fd.try_div(D - T, Q) && Q >= 2ULL) {
            probe_and_emit(
                Q, D - T, c_m, d_m, KERN_EXACT_DIV, OP_SUB, 1,
                OUTER_NONE, 0xFFFFU, base_cost, max_cost_budget, value_limit,
                ht_keys, ht_idx, le2_meta, ht_mask, bloom, bloom_block_mask, bloom_tier,
                out_hits, hit_count);
        }
    }
}

// ============================================================================
// Probe Kernel 5A & 5B (v2): Scale-Matched D2-Multiplier Probing T = Q * M +- R
// M in [T^0.35, T^0.65], Q in K U D1 U Full-D2, R in {0} U K U D1 U Full-D2
// ============================================================================

__device__ __forceinline__ void probe_qm_candidate(
    uint64_t T,
    uint64_t M,
    uint32_t m_meta,
    int m_tier,
    uint64_t q_val,
    uint64_t value_limit,
    int max_cost_budget,
    const uint64_t* __restrict__ ht_keys,
    const uint32_t* __restrict__ ht_idx,
    const uint32_t* __restrict__ le2_meta,
    uint32_t ht_mask,
    const ulonglong2* __restrict__ bloom,
    uint64_t bloom_block_mask,
    int bloom_tier,
    RawBilinearHit* __restrict__ out_hits,
    uint32_t* __restrict__ hit_count,
    uint8_t outer_op = OUTER_NONE,
    uint16_t k_outer_idx = 0xFFFFU,
    uint16_t k_outer_idx2 = 0xFFFFU,
    int extra_cost = 0,
    uint8_t k5_subkind = K5_SUB_NONE,
    uint32_t* d_best_est_cost = nullptr) {
    if (q_val < 2ULL || q_val > value_limit) return;
    uint64_t P = 0ULL;
    if (!mul_le_limit(q_val, M, value_limit, P)) return;

    int gpu_limit = max_cost_budget + 2;
    if (d_best_est_cost != nullptr) {
        int dyn_lim = static_cast<int>(*d_best_est_cost) + 2;
        if (dyn_lim < gpu_limit) gpu_limit = dyn_lim;
    }

    // Step 1: Test Q in le2_ht OR Bloom (rejects 99.9%+ in 1 lookup!)
    uint32_t q_meta = kMetaNone;
    int q_cost = 0;
    bool q_from_bloom = false;
    int q_idx = le2_ht_find(ht_keys, ht_idx, ht_mask, q_val);
    if (q_idx >= 0) {
        q_meta = __ldg(&le2_meta[q_idx]);
        q_cost = static_cast<int>(meta_tier(q_meta));
    } else if (bloom_tier > 0 && bloom_test(bloom, bloom_block_mask, q_val)) {
        q_cost = bloom_tier;
        q_from_bloom = true;
    } else {
        return;
    }

    int base_cost = m_tier + q_cost + 1 + extra_cost;
    if (base_cost > gpu_limit) return;

    uint64_t r = (P >= T) ? (P - T) : (T - P);
    uint8_t comb_op = (P >= T) ? OP_SUB : OP_ADD;

    if (r == 0ULL) {
        RawBilinearHit h{};
        h.r_val = 0ULL;
        h.p_val = q_val;
        h.a_meta = m_meta;
        h.b_meta = q_meta;
        h.r_meta = kMetaNone;
        h.k_outer_idx = k_outer_idx;
        h.k_outer_idx2 = k_outer_idx2;
        h.kernel_id = KERN_D2_MULT;
        h.r_src = q_from_bloom ? RSRC_BLOOM : RSRC_ZERO;
        h.combine_op = OP_MUL;
        h.dir_flag = 0;
        h.outer_op = outer_op;
        h.est_cost = static_cast<uint8_t>(base_cost > 255 ? 255 : base_cost);
        h.k5_subkind = k5_subkind;
        if (d_best_est_cost != nullptr) atomicMin(d_best_est_cost, static_cast<uint32_t>(base_cost));
        emit_raw_hit(out_hits, hit_count, h);
        return;
    }

    if (r > value_limit) return;

    // Step 2: Test R in le2_ht OR Bloom!
    int r_idx = le2_ht_find(ht_keys, ht_idx, ht_mask, r);
    if (r_idx >= 0) {
        uint32_t rm = __ldg(&le2_meta[r_idx]);
        int tot_c = base_cost + static_cast<int>(meta_tier(rm)) + 1;
        if (tot_c <= gpu_limit) {
            RawBilinearHit h{};
            h.r_val = r;
            h.p_val = q_val;
            h.a_meta = m_meta;
            h.b_meta = q_meta;
            h.r_meta = rm;
            h.k_outer_idx = k_outer_idx;
            h.k_outer_idx2 = k_outer_idx2;
            h.kernel_id = KERN_D2_MULT;
            h.r_src = q_from_bloom ? RSRC_BLOOM : RSRC_LE2;
            h.combine_op = comb_op;
            h.dir_flag = 0;
            h.outer_op = outer_op;
            h.est_cost = static_cast<uint8_t>(tot_c > 255 ? 255 : tot_c);
            h.k5_subkind = k5_subkind;
            if (d_best_est_cost != nullptr) atomicMin(d_best_est_cost, static_cast<uint32_t>(tot_c));
            emit_raw_hit(out_hits, hit_count, h);
        }
        return;
    }

    if (bloom_tier > 0 && (base_cost + bloom_tier + 1) <= gpu_limit) {
        if (bloom_test(bloom, bloom_block_mask, r)) {
            int tot_c = base_cost + bloom_tier + 1;
            RawBilinearHit h{};
            h.r_val = r;
            h.p_val = q_val;
            h.a_meta = m_meta;
            h.b_meta = q_meta;
            h.r_meta = kMetaNone;
            h.k_outer_idx = k_outer_idx;
            h.k_outer_idx2 = k_outer_idx2;
            h.kernel_id = KERN_D2_MULT;
            h.r_src = RSRC_BLOOM;
            h.combine_op = comb_op;
            h.dir_flag = 0;
            h.outer_op = outer_op;
            h.est_cost = static_cast<uint8_t>(tot_c > 255 ? 255 : tot_c);
            h.k5_subkind = k5_subkind;
            if (d_best_est_cost != nullptr) atomicMin(d_best_est_cost, static_cast<uint32_t>(tot_c));
            emit_raw_hit(out_hits, hit_count, h);
        }
    }
}

__global__ void k_probe_d2_mult_le2(
    uint64_t T,
    uint64_t value_limit,
    int max_cost_budget,
    const uint64_t* __restrict__ le2_vals,
    const uint32_t* __restrict__ le2_meta,
    int idx_lo,
    int idx_hi,
    const uint64_t* __restrict__ ht_keys,
    const uint32_t* __restrict__ ht_idx,
    uint32_t ht_mask,
    const ulonglong2* __restrict__ bloom,
    uint64_t bloom_block_mask,
    int bloom_tier,
    RawBilinearHit* __restrict__ out_hits,
    uint32_t* __restrict__ hit_count,
    uint8_t outer_op = OUTER_NONE,
    uint16_t k_outer_idx = 0xFFFFU,
    uint16_t k_outer_idx2 = 0xFFFFU,
    int extra_cost = 0,
    uint8_t k5_subkind = K5_SUB_NONE,
    uint32_t* d_best_est_cost = nullptr) {
    int i = idx_lo + blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= idx_hi) return;

    uint64_t M = le2_vals[i];
    if (M < 2ULL || M >= T) return;
    uint32_t m_meta = le2_meta[i];
    int m_tier = static_cast<int>(meta_tier(m_meta));

    uint64_t q0 = T / M;
    probe_qm_candidate(
        T, M, m_meta, m_tier, q0, value_limit, max_cost_budget,
        ht_keys, ht_idx, le2_meta, ht_mask, bloom, bloom_block_mask, bloom_tier,
        out_hits, hit_count, outer_op, k_outer_idx, k_outer_idx2, extra_cost, k5_subkind, d_best_est_cost);
    probe_qm_candidate(
        T, M, m_meta, m_tier, q0 + 1ULL, value_limit, max_cost_budget,
        ht_keys, ht_idx, le2_meta, ht_mask, bloom, bloom_block_mask, bloom_tier,
        out_hits, hit_count, outer_op, k_outer_idx, k_outer_idx2, extra_cost, k5_subkind, d_best_est_cost);
    if (q0 >= 3ULL) {
        probe_qm_candidate(
            T, M, m_meta, m_tier, q0 - 1ULL, value_limit, max_cost_budget,
            ht_keys, ht_idx, le2_meta, ht_mask, bloom, bloom_block_mask, bloom_tier,
            out_hits, hit_count, outer_op, k_outer_idx, k_outer_idx2, extra_cost, k5_subkind, d_best_est_cost);
    }
}

__device__ __forceinline__ int find_d2_segment(
    const D2RangeSegment* __restrict__ segs,
    int n_segs,
    uint64_t gidx) {
    int lo = 0;
    int hi = n_segs - 1;
    while (lo < hi) {
        int mid = (lo + hi + 1) >> 1;
        if (segs[mid].prefix_start <= gidx) lo = mid;
        else hi = mid - 1;
    }
    return lo;
}

__device__ __forceinline__ bool eval_d2_seg_val(
    uint32_t op_dir,
    uint64_t u,
    uint64_t k,
    uint64_t value_limit,
    uint64_t& out) {
    switch (static_cast<D2OpDir>(op_dir)) {
        case D2_U_ADD_K:
            if (u > value_limit - k) return false;
            out = u + k;
            return out >= 2ULL && out <= value_limit;
        case D2_U_SUB_K:
            if (u <= k) return false;
            out = u - k;
            return out >= 2ULL && out <= value_limit;
        case D2_K_SUB_U:
            if (k <= u) return false;
            out = k - u;
            return out >= 2ULL && out <= value_limit;
        case D2_U_MUL_K:
            return (u >= 2ULL && k >= 2ULL && mul_le_limit(u, k, value_limit, out));
        default:
            return false;
    }
}

__global__ void k_probe_d2_mult_stream(
    uint64_t T,
    uint64_t value_limit,
    int max_cost_budget,
    const uint64_t* __restrict__ d_K,
    const D1Entry* __restrict__ d_D1,
    const D2RangeSegment* __restrict__ segs,
    int n_segs,
    uint64_t total_avail,
    uint32_t sample_offset,
    uint32_t chunk_samples,
    uint32_t total_samples,
    const uint64_t* __restrict__ ht_keys,
    const uint32_t* __restrict__ ht_idx,
    const uint32_t* __restrict__ le2_meta,
    uint32_t ht_mask,
    const ulonglong2* __restrict__ bloom,
    uint64_t bloom_block_mask,
    int bloom_tier,
    RawBilinearHit* __restrict__ out_hits,
    uint32_t* __restrict__ hit_count,
    uint8_t outer_op = OUTER_NONE,
    uint16_t k_outer_idx = 0xFFFFU,
    uint16_t k_outer_idx2 = 0xFFFFU,
    int extra_cost = 0,
    uint8_t k5_subkind = K5_SUB_STREAM,
    uint32_t* d_best_est_cost = nullptr) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= chunk_samples || n_segs <= 0 || total_avail == 0ULL || total_samples == 0U) return;

    uint64_t sidx = static_cast<uint64_t>(sample_offset) + static_cast<uint64_t>(tid);
    if (sidx >= static_cast<uint64_t>(total_samples)) return;
    // Strict 1-to-1 when total_samples >= total_avail; strictly increasing (0 duplicates) otherwise.
    uint64_t gidx = (static_cast<uint64_t>(total_samples) >= total_avail)
        ? sidx
        : ((sidx * total_avail) / static_cast<uint64_t>(total_samples));
    if (gidx >= total_avail) return;

    int si = find_d2_segment(segs, n_segs, gidx);
    const D2RangeSegment seg = segs[si];
    uint32_t off = static_cast<uint32_t>(gidx - seg.prefix_start);
    if (off >= seg.u_cnt) return;

    uint32_t di = seg.u_lo + off;
    uint32_t ki = seg.ki;
    uint64_t u = d_D1[di].val;
    uint64_t k = d_K[ki];

    uint64_t M = 0ULL;
    if (!eval_d2_seg_val(seg.op_dir, u, k, value_limit, M)) return;
    if (M < 2ULL || M >= T) return;

    uint32_t m_meta = pack_le2_meta(2U, seg.op_dir, ki, di);
    uint64_t q0 = T / M;
    probe_qm_candidate(
        T, M, m_meta, 2, q0, value_limit, max_cost_budget,
        ht_keys, ht_idx, le2_meta, ht_mask, bloom, bloom_block_mask, bloom_tier,
        out_hits, hit_count, outer_op, k_outer_idx, k_outer_idx2, extra_cost, k5_subkind, d_best_est_cost);
    probe_qm_candidate(
        T, M, m_meta, 2, q0 + 1ULL, value_limit, max_cost_budget,
        ht_keys, ht_idx, le2_meta, ht_mask, bloom, bloom_block_mask, bloom_tier,
        out_hits, hit_count, outer_op, k_outer_idx, k_outer_idx2, extra_cost, k5_subkind, d_best_est_cost);
}

// ============================================================================
// v5 Upgrade 3 (GPU Pass C3): Full-DAG Multi-Target Backward Hub Collection
// Collects (key = q, val = packed(m_meta, target_idx, r_cost, sign, flags))
// whenever r = |T_i - q * M| hits le2_ht U Bloom; sorted via cub::DeviceRadixSort.
// ============================================================================

__device__ __forceinline__ uint64_t pack_c3_tuple_val(
    uint32_t m_meta,
    uint8_t target_idx,
    uint8_t r_cost,
    uint8_t sign,
    uint8_t flags) {
    return (static_cast<uint64_t>(m_meta) << 32) |
           (static_cast<uint64_t>(target_idx) << 24) |
           (static_cast<uint64_t>(r_cost & 0x0FU) << 20) |
           (static_cast<uint64_t>(sign & 0x01U) << 19) |
           (static_cast<uint64_t>(flags & 0x03U) << 17);
}

__device__ __forceinline__ void emit_c3_tuple(
    uint64_t q_val,
    uint64_t packed_val,
    uint32_t per_target_cap,
    uint32_t* __restrict__ d_target_cnt,
    uint32_t* __restrict__ d_total_cnt,
    uint64_t* __restrict__ out_keys,
    uint64_t* __restrict__ out_vals) {
    if (*d_target_cnt >= per_target_cap || *d_total_cnt >= kMaxC3Tuples) return;
    uint32_t tslot = atomicAdd(d_target_cnt, 1U);
    if (tslot >= per_target_cap) return;
    uint32_t gslot = atomicAdd(d_total_cnt, 1U);
    if (gslot < kMaxC3Tuples) {
        out_keys[gslot] = q_val;
        out_vals[gslot] = packed_val;
    }
}

__device__ __forceinline__ void probe_c3_m_candidate(
    uint64_t T,
    uint64_t M,
    uint32_t m_meta,
    int m_tier,
    uint8_t target_idx,
    int max_local_cost,
    uint64_t value_limit,
    const uint64_t* __restrict__ ht_keys,
    const uint32_t* __restrict__ ht_idx,
    const uint32_t* __restrict__ le2_meta,
    uint32_t ht_mask,
    const ulonglong2* __restrict__ bloom,
    uint64_t bloom_block_mask,
    int bloom_tier,
    uint32_t per_target_cap,
    uint32_t* __restrict__ d_target_cnt,
    uint32_t* __restrict__ d_total_cnt,
    uint64_t* __restrict__ out_keys,
    uint64_t* __restrict__ out_vals) {
    uint64_t q0 = T / M;
    uint64_t r0 = T - q0 * M;

    // q0: T = q0 * M + r0 (sign = 0)
    if (q0 >= 2ULL && q0 <= value_limit) {
        if (r0 == 0ULL) {
            if (m_tier + 1 <= max_local_cost) {
                emit_c3_tuple(
                    q0, pack_c3_tuple_val(m_meta, target_idx, 0U, 0U, 2U),
                    per_target_cap, d_target_cnt, d_total_cnt, out_keys, out_vals);
            }
        } else if (r0 <= value_limit) {
            int r_idx = le2_ht_find(ht_keys, ht_idx, ht_mask, r0);
            if (r_idx >= 0) {
                uint8_t rc = static_cast<uint8_t>(meta_tier(__ldg(&le2_meta[r_idx])));
                if (m_tier + static_cast<int>(rc) + 2 <= max_local_cost) {
                    emit_c3_tuple(
                        q0, pack_c3_tuple_val(m_meta, target_idx, rc, 0U, 0U),
                        per_target_cap, d_target_cnt, d_total_cnt, out_keys, out_vals);
                }
            } else if (bloom_tier > 0 && (m_tier + bloom_tier + 2) <= max_local_cost &&
                       bloom_test(bloom, bloom_block_mask, r0)) {
                emit_c3_tuple(
                    q0, pack_c3_tuple_val(m_meta, target_idx, static_cast<uint8_t>(bloom_tier), 0U, 1U),
                    per_target_cap, d_target_cnt, d_total_cnt, out_keys, out_vals);
            }
        }
    }

    // q1 = q0 + 1: T = q1 * M - r1 (sign = 1), exact check P = T + r1 <= value_limit
    if (r0 > 0ULL) {
        uint64_t r1 = M - r0;
        uint64_t q1 = q0 + 1ULL;
        if (q1 >= 2ULL && q1 <= value_limit && r1 <= value_limit - T) {
            int r_idx = le2_ht_find(ht_keys, ht_idx, ht_mask, r1);
            if (r_idx >= 0) {
                uint8_t rc = static_cast<uint8_t>(meta_tier(__ldg(&le2_meta[r_idx])));
                if (m_tier + static_cast<int>(rc) + 2 <= max_local_cost) {
                    emit_c3_tuple(
                        q1, pack_c3_tuple_val(m_meta, target_idx, rc, 1U, 0U),
                        per_target_cap, d_target_cnt, d_total_cnt, out_keys, out_vals);
                }
            } else if (bloom_tier > 0 && (m_tier + bloom_tier + 2) <= max_local_cost &&
                       bloom_test(bloom, bloom_block_mask, r1)) {
                emit_c3_tuple(
                    q1, pack_c3_tuple_val(m_meta, target_idx, static_cast<uint8_t>(bloom_tier), 1U, 1U),
                    per_target_cap, d_target_cnt, d_total_cnt, out_keys, out_vals);
            }
        }
    }
}

__global__ void k_collect_bwd_hubs_le2(
    uint64_t T,
    uint8_t target_idx,
    int max_local_cost,
    uint64_t value_limit,
    const uint64_t* __restrict__ le2_vals,
    const uint32_t* __restrict__ le2_meta,
    int idx_lo,
    int idx_hi,
    const uint64_t* __restrict__ ht_keys,
    const uint32_t* __restrict__ ht_idx,
    uint32_t ht_mask,
    const ulonglong2* __restrict__ bloom,
    uint64_t bloom_block_mask,
    int bloom_tier,
    uint32_t per_target_cap,
    uint32_t* __restrict__ d_target_cnt,
    uint32_t* __restrict__ d_total_cnt,
    uint64_t* __restrict__ out_keys,
    uint64_t* __restrict__ out_vals) {
    int i = idx_lo + blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= idx_hi) return;
    if (*d_target_cnt >= per_target_cap || *d_total_cnt >= kMaxC3Tuples) return;

    uint64_t M = le2_vals[i];
    if (M < 2ULL || M >= T) return;
    uint32_t m_meta = le2_meta[i];
    int m_tier = static_cast<int>(meta_tier(m_meta));

    probe_c3_m_candidate(
        T, M, m_meta, m_tier, target_idx, max_local_cost, value_limit,
        ht_keys, ht_idx, le2_meta, ht_mask, bloom, bloom_block_mask, bloom_tier,
        per_target_cap, d_target_cnt, d_total_cnt, out_keys, out_vals);
}

__global__ void k_collect_bwd_hubs_stream(
    uint64_t T,
    uint8_t target_idx,
    int max_local_cost,
    uint64_t value_limit,
    const uint64_t* __restrict__ d_K,
    const D1Entry* __restrict__ d_D1,
    const D2RangeSegment* __restrict__ segs,
    int n_segs,
    uint64_t total_avail,
    uint32_t n_samples,
    const uint64_t* __restrict__ ht_keys,
    const uint32_t* __restrict__ ht_idx,
    const uint32_t* __restrict__ le2_meta,
    uint32_t ht_mask,
    const ulonglong2* __restrict__ bloom,
    uint64_t bloom_block_mask,
    int bloom_tier,
    uint32_t per_target_cap,
    uint32_t* __restrict__ d_target_cnt,
    uint32_t* __restrict__ d_total_cnt,
    uint64_t* __restrict__ out_keys,
    uint64_t* __restrict__ out_vals) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_samples || n_segs <= 0 || total_avail == 0ULL) return;
    if (*d_target_cnt >= per_target_cap || *d_total_cnt >= kMaxC3Tuples) return;

    uint64_t gidx = (static_cast<uint64_t>(n_samples) >= total_avail)
        ? static_cast<uint64_t>(tid)
        : ((static_cast<uint64_t>(tid) * total_avail) / static_cast<uint64_t>(n_samples));
    if (gidx >= total_avail) return;

    int si = find_d2_segment(segs, n_segs, gidx);
    const D2RangeSegment seg = segs[si];
    uint32_t off = static_cast<uint32_t>(gidx - seg.prefix_start);
    if (off >= seg.u_cnt) return;

    uint32_t di = seg.u_lo + off;
    uint32_t ki = seg.ki;
    uint64_t u = d_D1[di].val;
    uint64_t k = d_K[ki];

    uint64_t M = 0ULL;
    if (!eval_d2_seg_val(seg.op_dir, u, k, value_limit, M)) return;
    if (M < 2ULL || M >= T) return;

    uint32_t m_meta = pack_le2_meta(2U, seg.op_dir, ki, di);
    probe_c3_m_candidate(
        T, M, m_meta, 2, target_idx, max_local_cost, value_limit,
        ht_keys, ht_idx, le2_meta, ht_mask, bloom, bloom_block_mask, bloom_tier,
        per_target_cap, d_target_cnt, d_total_cnt, out_keys, out_vals);
}

__global__ void k_extract_c3_collisions(
    const uint64_t* __restrict__ sorted_keys,
    const uint64_t* __restrict__ sorted_vals,
    uint32_t n_tuples,
    const uint64_t* __restrict__ ht_keys,
    const uint32_t* __restrict__ ht_idx,
    const uint32_t* __restrict__ le2_meta,
    uint32_t ht_mask,
    const ulonglong2* __restrict__ bloom,
    uint64_t bloom_block_mask,
    int bloom_tier,
    C3CollidedHub* __restrict__ out_hubs,
    uint32_t* __restrict__ d_hub_cnts,  // [0]=prio (k>=3 or q in le2/bloom), [1]=general (k==2)
    uint32_t* __restrict__ d_stats) {   // [0]=collided_hubs_2t, [1]=collided_hubs_3t
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_tuples) return;

    uint64_t q = sorted_keys[idx];
    if (q < 2ULL) return;
    if (idx > 0U && sorted_keys[idx - 1U] == q) return;
    if (idx + 1U >= n_tuples || sorted_keys[idx + 1U] != q) return;

    C3HubMember best_m[kMaxC3HubMembers];
    uint8_t best_lc[kMaxC3HubMembers];
    uint32_t seen_mask = 0U;
    uint8_t n_mem = 0U;
    uint8_t total_k = 0U;

    const uint32_t run_end = (idx + 256U < n_tuples) ? (idx + 256U) : n_tuples;
    for (uint32_t j = idx; j < run_end && sorted_keys[j] == q; ++j) {
        uint64_t pv = sorted_vals[j];
        uint32_t mm = static_cast<uint32_t>(pv >> 32);
        uint8_t tidx = static_cast<uint8_t>((pv >> 24) & 0xFFU);
        uint8_t rc = static_cast<uint8_t>((pv >> 20) & 0x0FU);
        uint8_t sign = static_cast<uint8_t>((pv >> 19) & 0x01U);
        uint8_t flags = static_cast<uint8_t>((pv >> 17) & 0x03U);
        if (tidx >= 32U) continue;
        uint8_t lc = static_cast<uint8_t>(meta_tier(mm) + rc + ((flags & 2U) ? 1U : 2U));

        uint32_t bit = (1U << tidx);
        if (seen_mask & bit) {
            for (uint8_t m = 0U; m < n_mem; ++m) {
                if (best_m[m].target_idx == tidx) {
                    if (lc < best_lc[m]) {
                        best_m[m] = C3HubMember{mm, tidx, rc, sign, flags};
                        best_lc[m] = lc;
                    }
                    break;
                }
            }
        } else {
            seen_mask |= bit;
            ++total_k;
            if (n_mem < static_cast<uint8_t>(kMaxC3HubMembers)) {
                best_m[n_mem] = C3HubMember{mm, tidx, rc, sign, flags};
                best_lc[n_mem] = lc;
                ++n_mem;
            } else {
                uint8_t worst_i = 0U;
                for (uint8_t m = 1U; m < n_mem; ++m) {
                    if (best_lc[m] > best_lc[worst_i]) worst_i = m;
                }
                if (lc < best_lc[worst_i]) {
                    best_m[worst_i] = C3HubMember{mm, tidx, rc, sign, flags};
                    best_lc[worst_i] = lc;
                }
            }
        }
    }

    if (total_k < 2U || n_mem < 2U) return;

    uint32_t q_meta = kMetaNone;
    uint8_t q_in_bloom = 0U;
    uint8_t q_est_cost = 4U;
    int q_idx = le2_ht_find(ht_keys, ht_idx, ht_mask, q);
    if (q_idx >= 0) {
        q_meta = __ldg(&le2_meta[q_idx]);
        uint32_t qt = meta_tier(q_meta);
        if (qt == 0U) return;  // Skip hubs already in K_bb (covered by single-target K5)
        q_est_cost = static_cast<uint8_t>(qt);
    } else if (bloom_tier > 0 && bloom_test(bloom, bloom_block_mask, q)) {
        q_in_bloom = 1U;
        q_est_cost = static_cast<uint8_t>(bloom_tier);
    }

    if (total_k == 2U) atomicAdd(&d_stats[0], 1U);
    else atomicAdd(&d_stats[1], 1U);

    const uint32_t half_cap = kMaxC3Hubs / 2U;
    bool is_prio = (total_k >= 3U) || (q_meta != kMetaNone) || (q_in_bloom != 0U);
    uint32_t slot = is_prio ? atomicAdd(&d_hub_cnts[0], 1U) : atomicAdd(&d_hub_cnts[1], 1U);
    if (slot >= half_cap) return;

    uint32_t dst = is_prio ? slot : (half_cap + slot);
    C3CollidedHub hub{};
    hub.q_val = q;
    hub.q_meta = q_meta;
    hub.q_in_bloom = q_in_bloom;
    hub.q_est_cost = q_est_cost;
    hub.n_members = n_mem;
    hub.total_k = total_k;
    for (uint8_t m = 0U; m < n_mem; ++m) hub.members[m] = best_m[m];
    out_hubs[dst] = hub;
}

// ============================================================================
// Probe Kernel 6 (v2): Shifted Pollard-Rho Balanced Divisor Pairs (Y = a * b)
// Tests BOTH a and b in le2_ht U Full-D2 Bloom simultaneously!
// ============================================================================

__global__ void k_probe_divisor_pairs(
    const DivisorPairQuery* __restrict__ queries,
    int n_queries,
    uint64_t value_limit,
    int max_cost_budget,
    const uint64_t* __restrict__ ht_keys,
    const uint32_t* __restrict__ ht_idx,
    const uint32_t* __restrict__ le2_meta,
    uint32_t ht_mask,
    const ulonglong2* __restrict__ bloom,
    uint64_t bloom_block_mask,
    int bloom_tier,
    RawBilinearHit* __restrict__ out_hits,
    uint32_t* __restrict__ hit_count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_queries) return;

    const DivisorPairQuery q = queries[i];
    if (q.a < 2ULL || q.b < 2ULL || q.a > value_limit || q.b > value_limit) return;

    const int gpu_limit = max_cost_budget + 2;

    uint32_t a_meta = kMetaNone;
    int a_cost = 0;
    bool a_bloom = false;
    int ai = le2_ht_find(ht_keys, ht_idx, ht_mask, q.a);
    if (ai >= 0) {
        a_meta = __ldg(&le2_meta[ai]);
        a_cost = static_cast<int>(meta_tier(a_meta));
    } else if (bloom_tier > 0 && bloom_test(bloom, bloom_block_mask, q.a)) {
        a_cost = bloom_tier;
        a_bloom = true;
    } else {
        return;
    }

    int base_c = a_cost + 1 + static_cast<int>(q.extra_cost);
    if (base_c > gpu_limit) return;

    uint32_t b_meta = kMetaNone;
    int b_cost = 0;
    bool b_bloom = false;
    if (q.b == q.a) {
        b_meta = a_meta;
        b_cost = 0;
        b_bloom = a_bloom;
    } else {
        int bi = le2_ht_find(ht_keys, ht_idx, ht_mask, q.b);
        if (bi >= 0) {
            b_meta = __ldg(&le2_meta[bi]);
            b_cost = static_cast<int>(meta_tier(b_meta));
        } else if (bloom_tier > 0 && bloom_test(bloom, bloom_block_mask, q.b)) {
            b_cost = bloom_tier;
            b_bloom = true;
        } else {
            return;
        }
    }

    int tot_c = base_c + b_cost;
    if (tot_c > gpu_limit) return;

    RawBilinearHit h{};
    h.r_val = q.b;
    h.p_val = q.a;
    h.a_meta = a_meta;
    h.b_meta = kMetaNone;
    h.r_meta = b_meta;
    h.k_outer_idx = q.k_idx;
    h.k_outer_idx2 = q.k_idx2;
    h.kernel_id = KERN_POLLARD_RHO;
    h.r_src = (a_bloom || b_bloom) ? RSRC_BLOOM : RSRC_LE2;
    h.combine_op = OP_MUL;
    h.dir_flag = 0;
    h.outer_op = q.outer_op;
    h.est_cost = static_cast<uint8_t>(tot_c > 255 ? 255 : tot_c);
    emit_raw_hit(out_hits, hit_count, h);
}

// ============================================================================
// Probe Kernel 7A & 7B (v2): Streaming D2 +- D2 on T & Top Scaled/Peeled Goals
// ============================================================================

__global__ void k_probe_d2_add_d2_stream(
    uint64_t T,
    uint64_t value_limit,
    int max_cost_budget,
    const uint64_t* __restrict__ d_K,
    const D1Entry* __restrict__ d_D1,
    const D2RangeSegment* __restrict__ segs,
    int n_segs,
    uint64_t total_avail,
    uint32_t n_samples,
    const uint64_t* __restrict__ ht_keys,
    const uint32_t* __restrict__ ht_idx,
    const uint32_t* __restrict__ le2_meta,
    uint32_t ht_mask,
    const ulonglong2* __restrict__ bloom,
    uint64_t bloom_block_mask,
    int bloom_tier,
    RawBilinearHit* __restrict__ out_hits,
    uint32_t* __restrict__ hit_count) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_samples || n_segs <= 0 || total_avail == 0ULL) return;
    if (2 + 1 > max_cost_budget + 2) return;

    uint64_t gidx = (static_cast<uint64_t>(tid) * total_avail) / static_cast<uint64_t>(n_samples);
    if (gidx >= total_avail) return;

    int si = find_d2_segment(segs, n_segs, gidx);
    const D2RangeSegment seg = segs[si];
    uint32_t off = static_cast<uint32_t>(gidx - seg.prefix_start);
    if (off >= seg.u_cnt) return;

    uint32_t di = seg.u_lo + off;
    uint32_t ki = seg.ki;
    uint64_t u = d_D1[di].val;
    uint64_t k = d_K[ki];

    uint64_t B = 0ULL;
    if (!eval_d2_seg_val(seg.op_dir, u, k, value_limit, B)) return;
    if (B == T) return;

    uint32_t b_m = pack_le2_meta(2U, seg.op_dir, ki, di);

    if (B < T) {
        probe_and_emit(
            T - B, B, kMetaNone, b_m, KERN_D2_ADD_D2, OP_ADD, 0,
            OUTER_NONE, 0xFFFFU, 2, max_cost_budget, value_limit,
            ht_keys, ht_idx, le2_meta, ht_mask, bloom, bloom_block_mask, bloom_tier,
            out_hits, hit_count);
    } else {
        probe_and_emit(
            B - T, B, kMetaNone, b_m, KERN_D2_ADD_D2, OP_SUB, 0,
            OUTER_NONE, 0xFFFFU, 2, max_cost_budget, value_limit,
            ht_keys, ht_idx, le2_meta, ht_mask, bloom, bloom_block_mask, bloom_tier,
            out_hits, hit_count);
    }
    if (B <= value_limit - T) {
        probe_and_emit(
            T + B, B, kMetaNone, b_m, KERN_D2_ADD_D2, OP_SUB, 1,
            OUTER_NONE, 0xFFFFU, 2, max_cost_budget, value_limit,
            ht_keys, ht_idx, le2_meta, ht_mask, bloom, bloom_block_mask, bloom_tier,
            out_hits, hit_count);
    }
}

__global__ void k_probe_scaled_d2_add_le2(
    const ScaledGoal* __restrict__ goals,
    int n_goals,
    uint64_t value_limit,
    int max_cost_budget,
    const uint64_t* __restrict__ le2_vals,
    const uint32_t* __restrict__ le2_meta,
    int n_le2,
    int le2_stride,
    const uint64_t* __restrict__ ht_keys,
    const uint32_t* __restrict__ ht_idx,
    uint32_t ht_mask,
    const ulonglong2* __restrict__ bloom,
    uint64_t bloom_block_mask,
    int bloom_tier,
    RawBilinearHit* __restrict__ out_hits,
    uint32_t* __restrict__ hit_count) {
    int g = blockIdx.y;
    if (g >= n_goals) return;
    int i = (blockIdx.x * blockDim.x + threadIdx.x) * le2_stride;
    if (i >= n_le2) return;

    const ScaledGoal goal = goals[g];
    const uint64_t Tp = goal.T_scaled;
    uint32_t b_m = le2_meta[i];
    if (meta_tier(b_m) < 2U) return;  // le1 already covered by K2A!

    int base_c = 2 + static_cast<int>(goal.extra_cost);
    if (base_c + 1 > max_cost_budget + 2) return;

    uint64_t B = le2_vals[i];
    if (B < Tp && B <= (Tp >> 1)) {
        probe_and_emit(
            Tp - B, B, kMetaNone, b_m, KERN_D2_ADD_D2, OP_ADD, 0,
            goal.outer_op, goal.k_idx, base_c, max_cost_budget, value_limit,
            ht_keys, ht_idx, le2_meta, ht_mask, bloom, bloom_block_mask, bloom_tier,
            out_hits, hit_count, goal.k_idx2);
    }
    if (B > Tp) {
        probe_and_emit(
            B - Tp, B, kMetaNone, b_m, KERN_D2_ADD_D2, OP_SUB, 0,
            goal.outer_op, goal.k_idx, base_c, max_cost_budget, value_limit,
            ht_keys, ht_idx, le2_meta, ht_mask, bloom, bloom_block_mask, bloom_tier,
            out_hits, hit_count, goal.k_idx2);
    }
    if (B <= value_limit - Tp) {
        probe_and_emit(
            Tp + B, B, kMetaNone, b_m, KERN_D2_ADD_D2, OP_SUB, 1,
            goal.outer_op, goal.k_idx, base_c, max_cost_budget, value_limit,
            ht_keys, ht_idx, le2_meta, ht_mask, bloom, bloom_block_mask, bloom_tier,
            out_hits, hit_count, goal.k_idx2);
    }
}

// ============================================================================
// Probe Kernel 8 (v4 Upgrade 2A): High-Density 7-op (D3 * D2) +- D1
//   8A: FastDiv64 exact M | |T +- R| over 96 nearest/diverse R in le1 x ALL M in le2 -> Q in le2 U D3_bloom
//   8B: L2-first le1_ht filter over ALL M in le2 (and streamed fresh D2) x q0+-2 -> Q in le2 U D3_bloom
// ============================================================================

__global__ void k_probe_k8_shifts_fastdiv(
    const K8ShiftGoal* __restrict__ shifts,
    int n_shifts,
    uint64_t value_limit,
    int max_cost_budget,
    const uint64_t* __restrict__ le2_vals,
    const uint32_t* __restrict__ le2_meta,
    const FastDiv64* __restrict__ le2_div,
    int n_le2,
    const uint64_t* __restrict__ ht_keys,
    const uint32_t* __restrict__ ht_idx,
    uint32_t ht_mask,
    const ulonglong2* __restrict__ bloom,
    uint64_t bloom_blocks,
    int bloom_tier,
    RawBilinearHit* __restrict__ out_hits,
    uint32_t* __restrict__ hit_count) {
    int si = blockIdx.y;
    if (si >= n_shifts) return;
    int mi = blockIdx.x * blockDim.x + threadIdx.x;
    if (mi >= n_le2) return;

    const K8ShiftGoal g = shifts[si];
    uint64_t M = le2_vals[mi];
    if (M < 2ULL || M >= g.T_shifted) return;

    uint64_t Q = 0ULL;
    if (!le2_div[mi].try_div(g.T_shifted, Q)) return;
    if (Q < 2ULL || Q > value_limit) return;

    uint32_t m_meta = le2_meta[mi];
    int m_tier = static_cast<int>(meta_tier(m_meta));
    int extra_r = (g.r_val == 0ULL) ? 0 : (static_cast<int>(g.r_tier) + 1);
    const int gpu_limit = max_cost_budget + 2;

    uint32_t q_meta = kMetaNone;
    int q_cost = 0;
    uint8_t r_src = RSRC_LE2;
    int q_idx = le2_ht_find(ht_keys, ht_idx, ht_mask, Q);
    if (q_idx >= 0) {
        q_meta = __ldg(&le2_meta[q_idx]);
        q_cost = static_cast<int>(meta_tier(q_meta));
        if (g.r_val == 0ULL) r_src = RSRC_ZERO;
    } else if (bloom_tier > 0 && (m_tier + bloom_tier + 1 + extra_r) <= gpu_limit &&
               bloom_test(bloom, bloom_blocks, Q)) {
        q_cost = bloom_tier;
        r_src = RSRC_BLOOM;
    } else {
        return;
    }

    int tot_c = m_tier + q_cost + 1 + extra_r;
    if (tot_c > gpu_limit) return;

    RawBilinearHit h{};
    h.r_val = g.r_val;
    h.p_val = Q;
    h.a_meta = m_meta;
    h.b_meta = q_meta;
    h.r_meta = g.r_meta;
    h.k_outer_idx = 0xFFFFU;
    h.k_outer_idx2 = 0xFFFFU;
    h.kernel_id = KERN_D3_D2_D1;
    h.r_src = r_src;
    h.combine_op = (g.r_val == 0ULL) ? OP_MUL : g.combine_op;
    h.dir_flag = g.dir_flag;
    h.outer_op = OUTER_NONE;
    h.est_cost = static_cast<uint8_t>(tot_c > 255 ? 255 : tot_c);
    emit_raw_hit(out_hits, hit_count, h);
}

__device__ __forceinline__ void probe_k8_qm_le1_first(
    uint64_t T,
    uint64_t M,
    uint32_t m_meta,
    int m_tier,
    uint64_t q_val,
    uint64_t value_limit,
    int max_cost_budget,
    const uint64_t* __restrict__ le1_ht_keys,
    const uint32_t* __restrict__ le1_ht_meta,
    uint32_t le1_ht_mask,
    const uint64_t* __restrict__ ht_keys,
    const uint32_t* __restrict__ ht_idx,
    const uint32_t* __restrict__ le2_meta,
    uint32_t ht_mask,
    const ulonglong2* __restrict__ bloom,
    uint64_t bloom_blocks,
    int bloom_tier,
    RawBilinearHit* __restrict__ out_hits,
    uint32_t* __restrict__ hit_count,
    uint8_t kernel_id = KERN_D3_D2_D1,
    uint8_t outer_op = OUTER_NONE,
    uint16_t k_outer_idx = 0xFFFFU,
    uint16_t k_outer_idx2 = 0xFFFFU,
    int extra_cost = 0) {
    if (q_val < 2ULL || q_val > value_limit) return;
    uint64_t P = 0ULL;
    if (!mul_le_limit(q_val, M, value_limit, P)) return;

    uint64_t R = (P >= T) ? (P - T) : (T - P);
    uint8_t comb_op = (P >= T) ? OP_SUB : OP_ADD;

    // L2-resident le1_ht filter FIRST (rejects 99.99% without touching 10 GiB DRAM Bloom!)
    uint32_t r_meta = kMetaNone;
    int r_extra = 0;
    if (R != 0ULL) {
        if (R > value_limit) return;
        r_meta = le1_ht_find_meta(le1_ht_keys, le1_ht_meta, le1_ht_mask, R);
        if (r_meta == kMetaNone) return;
        r_extra = static_cast<int>(meta_tier(r_meta)) + 1;
    }

    const int gpu_limit = max_cost_budget + 2;
    int base_c = m_tier + 1 + r_extra + extra_cost;
    if (base_c > gpu_limit) return;

    uint32_t q_meta = kMetaNone;
    int q_cost = 0;
    uint8_t r_src = (R == 0ULL) ? RSRC_ZERO : RSRC_LE2;
    int q_idx = le2_ht_find(ht_keys, ht_idx, ht_mask, q_val);
    if (q_idx >= 0) {
        q_meta = __ldg(&le2_meta[q_idx]);
        q_cost = static_cast<int>(meta_tier(q_meta));
    } else if (bloom_tier > 0 && (base_c + bloom_tier) <= gpu_limit &&
               bloom_test(bloom, bloom_blocks, q_val)) {
        q_cost = bloom_tier;
        r_src = RSRC_BLOOM;
    } else {
        return;
    }

    int tot_c = base_c + q_cost;
    if (tot_c > gpu_limit) return;

    RawBilinearHit h{};
    h.r_val = R;
    h.p_val = q_val;
    h.a_meta = m_meta;
    h.b_meta = q_meta;
    h.r_meta = r_meta;
    h.k_outer_idx = k_outer_idx;
    h.k_outer_idx2 = k_outer_idx2;
    h.kernel_id = kernel_id;
    h.r_src = r_src;
    h.combine_op = (R == 0ULL) ? OP_MUL : comb_op;
    h.dir_flag = 0;
    h.outer_op = outer_op;
    h.est_cost = static_cast<uint8_t>(tot_c > 255 ? 255 : tot_c);
    emit_raw_hit(out_hits, hit_count, h);
}

__global__ void k_probe_k8_qm_le2(
    uint64_t T,
    uint64_t value_limit,
    int max_cost_budget,
    const uint64_t* __restrict__ le2_vals,
    const uint32_t* __restrict__ le2_meta,
    int n_le2,
    const uint64_t* __restrict__ le1_ht_keys,
    const uint32_t* __restrict__ le1_ht_meta,
    uint32_t le1_ht_mask,
    const uint64_t* __restrict__ ht_keys,
    const uint32_t* __restrict__ ht_idx,
    uint32_t ht_mask,
    const ulonglong2* __restrict__ bloom,
    uint64_t bloom_blocks,
    int bloom_tier,
    RawBilinearHit* __restrict__ out_hits,
    uint32_t* __restrict__ hit_count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_le2) return;
    uint64_t M = le2_vals[i];
    if (M < 2ULL || M >= T) return;
    uint32_t m_meta = le2_meta[i];
    int m_tier = static_cast<int>(meta_tier(m_meta));

    uint64_t q0 = T / M;
    for (int dq = -2; dq <= 2; ++dq) {
        if (dq < 0 && q0 < static_cast<uint64_t>(2 - dq)) continue;
        uint64_t q = (dq >= 0) ? (q0 + static_cast<uint64_t>(dq))
                               : (q0 - static_cast<uint64_t>(-dq));
        probe_k8_qm_le1_first(
            T, M, m_meta, m_tier, q, value_limit, max_cost_budget,
            le1_ht_keys, le1_ht_meta, le1_ht_mask,
            ht_keys, ht_idx, le2_meta, ht_mask, bloom, bloom_blocks, bloom_tier,
            out_hits, hit_count);
    }
}

__global__ void k_probe_k8_stream_le1_first(
    uint64_t T,
    uint64_t value_limit,
    int max_cost_budget,
    const uint64_t* __restrict__ d_K,
    const D1Entry* __restrict__ d_D1,
    const D2RangeSegment* __restrict__ segs,
    int n_segs,
    uint64_t total_avail,
    uint32_t n_samples,
    const uint64_t* __restrict__ le1_ht_keys,
    const uint32_t* __restrict__ le1_ht_meta,
    uint32_t le1_ht_mask,
    const uint64_t* __restrict__ ht_keys,
    const uint32_t* __restrict__ ht_idx,
    const uint32_t* __restrict__ le2_meta,
    uint32_t ht_mask,
    const ulonglong2* __restrict__ bloom,
    uint64_t bloom_blocks,
    int bloom_tier,
    RawBilinearHit* __restrict__ out_hits,
    uint32_t* __restrict__ hit_count) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_samples || n_segs <= 0 || total_avail == 0ULL) return;
    uint64_t gidx = (static_cast<uint64_t>(tid) * total_avail) / static_cast<uint64_t>(n_samples);
    if (gidx >= total_avail) return;

    int si = find_d2_segment(segs, n_segs, gidx);
    const D2RangeSegment seg = segs[si];
    uint32_t off = static_cast<uint32_t>(gidx - seg.prefix_start);
    if (off >= seg.u_cnt) return;

    uint32_t di = seg.u_lo + off;
    uint32_t ki = seg.ki;
    uint64_t M = 0ULL;
    if (!eval_d2_seg_val(seg.op_dir, d_D1[di].val, d_K[ki], value_limit, M)) return;
    if (M < 2ULL || M >= T) return;

    uint32_t m_meta = pack_le2_meta(2U, seg.op_dir, ki, di);
    uint64_t q0 = T / M;
    probe_k8_qm_le1_first(
        T, M, m_meta, 2, q0, value_limit, max_cost_budget,
        le1_ht_keys, le1_ht_meta, le1_ht_mask,
        ht_keys, ht_idx, le2_meta, ht_mask, bloom, bloom_blocks, bloom_tier,
        out_hits, hit_count);
    probe_k8_qm_le1_first(
        T, M, m_meta, 2, q0 + 1ULL, value_limit, max_cost_budget,
        le1_ht_keys, le1_ht_meta, le1_ht_mask,
        ht_keys, ht_idx, le2_meta, ht_mask, bloom, bloom_blocks, bloom_tier,
        out_hits, hit_count);
}

// ============================================================================
// Probe Kernel 9 (v4 Upgrade 2B): High-Density 7-op (D2 +- D2) * D1 +- D1
//   9A: GPU FastDiv64 exact peel finder Q = (T +- r) / m over (m, r) in le1 x le1
//   9B: Probe Q = A +- B (A, B in le2, plus direct Q in le2 U Bloom) on top peels
// ============================================================================

inline constexpr uint32_t kMaxRawD1Peels = 4096U;

__global__ void k_find_d1_peels(
    uint64_t T,
    uint64_t value_limit,
    int max_cost_budget,
    const uint64_t* __restrict__ le1_vals,
    const uint32_t* __restrict__ le1_meta,
    const FastDiv64* __restrict__ le1_div,
    int n_m_use,
    int m_stride,
    int n_r_use,
    int r_stride,
    D1PeelGoal* __restrict__ out_peels,
    uint32_t* __restrict__ peel_cnt) {
    uint64_t total = static_cast<uint64_t>(n_m_use) * static_cast<uint64_t>(n_r_use);
    uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;

    auto emit_peel = [&](uint64_t Q, uint32_t m_meta, uint32_t r_meta, uint8_t pop, uint8_t ec) {
        if (Q < 2ULL || Q >= T || Q > value_limit) return;
        if (static_cast<int>(ec) > max_cost_budget + 1) return;
        uint32_t idx = atomicAdd(peel_cnt, 1U);
        if (idx < kMaxRawD1Peels) {
            out_peels[idx] = D1PeelGoal{Q, m_meta, r_meta, pop, ec, {0, 0}};
        }
    };

    for (uint64_t idx = tid; idx < total; idx += stride) {
        int mi = static_cast<int>(idx / static_cast<uint64_t>(n_r_use)) * m_stride;
        int rj = static_cast<int>(idx % static_cast<uint64_t>(n_r_use)) * r_stride;

        uint64_t m = le1_vals[mi];
        if (m < 3ULL || m >= T) continue;
        uint32_t m_meta = le1_meta[mi];
        int m_tier = static_cast<int>(meta_tier(m_meta));
        const FastDiv64 fd = le1_div[mi];

        if (rj == 0) {
            uint64_t q0 = 0ULL;
            if (fd.try_div(T, q0)) {
                emit_peel(q0, m_meta, kMetaNone, 0, static_cast<uint8_t>(m_tier + 1));
            }
        }

        uint64_t r = le1_vals[rj];
        if (r == T) continue;
        uint32_t r_meta = le1_meta[rj];
        int ec = m_tier + static_cast<int>(meta_tier(r_meta)) + 2;
        if (ec > max_cost_budget + 1) continue;

        uint64_t Q = 0ULL;
        if (T > r && fd.try_div(T - r, Q)) {
            emit_peel(Q, m_meta, r_meta, 1, static_cast<uint8_t>(ec));
        }
        if (r <= value_limit - T && fd.try_div(T + r, Q)) {
            emit_peel(Q, m_meta, r_meta, 2, static_cast<uint8_t>(ec));
        }
        if (r > T && fd.try_div(r - T, Q)) {
            emit_peel(Q, m_meta, r_meta, 3, static_cast<uint8_t>(ec));
        }
    }
}

__global__ void k_probe_k9_d2_add_d2(
    const D1PeelGoal* __restrict__ peels,
    int n_peels,
    uint64_t value_limit,
    int max_cost_budget,
    const uint64_t* __restrict__ le2_vals,
    const uint32_t* __restrict__ le2_meta,
    int n_le2,
    int le2_stride,
    const uint64_t* __restrict__ ht_keys,
    const uint32_t* __restrict__ ht_idx,
    uint32_t ht_mask,
    const ulonglong2* __restrict__ bloom,
    uint64_t bloom_blocks,
    int bloom_tier,
    RawBilinearHit* __restrict__ out_hits,
    uint32_t* __restrict__ hit_count) {
    int pi = blockIdx.y;
    if (pi >= n_peels) return;
    const D1PeelGoal pg = peels[pi];
    const uint64_t Q = pg.Q;
    const int ec = static_cast<int>(pg.extra_cost);
    const int gpu_limit = max_cost_budget + 2;

    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid == 0) {
        // Direct Q in le2 U Bloom -> bonus D3 * D1 +- D1 / D2 * D1 +- D1!
        probe_and_emit(
            Q, Q, kMetaNone, kMetaNone, KERN_D2_ADD_D2_D1, OP_ADD, 0,
            OUTER_D1_PEEL, static_cast<uint16_t>(pi), ec - 1, max_cost_budget, value_limit,
            ht_keys, ht_idx, le2_meta, ht_mask, bloom, bloom_blocks, bloom_tier,
            out_hits, hit_count);
    }

    int ai = tid * le2_stride;
    if (ai >= n_le2) return;
    uint64_t A = le2_vals[ai];
    uint32_t a_m = le2_meta[ai];
    int a_tier = static_cast<int>(meta_tier(a_m));
    int base_c = a_tier + 1 + ec;
    if (base_c > gpu_limit) return;

    // For tier <= 1 (A in le1), allow B in Bloom (D3) too; for A in D2, test exact le2_ht (D2 +- D2)!
    int bt_use = (a_tier <= 1) ? bloom_tier : 0;

    if (Q > A) {
        uint64_t B = Q - A;
        if (B >= A) {
            probe_and_emit(
                B, A, kMetaNone, a_m, KERN_D2_ADD_D2_D1, OP_ADD, 0,
                OUTER_D1_PEEL, static_cast<uint16_t>(pi), base_c - 1, max_cost_budget, value_limit,
                ht_keys, ht_idx, le2_meta, ht_mask, bloom, bloom_blocks, bt_use,
                out_hits, hit_count);
        }
    }
    if (A > Q) {
        probe_and_emit(
            A - Q, A, kMetaNone, a_m, KERN_D2_ADD_D2_D1, OP_SUB, 0,
            OUTER_D1_PEEL, static_cast<uint16_t>(pi), base_c - 1, max_cost_budget, value_limit,
            ht_keys, ht_idx, le2_meta, ht_mask, bloom, bloom_blocks, bt_use,
            out_hits, hit_count);
    }
    if (A <= value_limit - Q) {
        probe_and_emit(
            Q + A, A, kMetaNone, a_m, KERN_D2_ADD_D2_D1, OP_SUB, 1,
            OUTER_D1_PEEL, static_cast<uint16_t>(pi), base_c - 1, max_cost_budget, value_limit,
            ht_keys, ht_idx, le2_meta, ht_mask, bloom, bloom_blocks, bt_use,
            out_hits, hit_count);
    }
}

// ============================================================================
// Probe Kernel 10 (v4 Upgrade 3): First-Class Exact-Div Target Scaling T' = T * b
//   10A: Direct + Additive + le1 x le1 Bilinear across ALL b in K_local U D1
//   10B: Full K5 (Q*M +- R) + L2-first K8B ((D3*D2) +- D1) across top 8 T*b goals
//   10C: Full le2 x le2 Bilinear across top 4 T*b goals
// ============================================================================

__global__ void k_probe_k10_direct_le1(
    const ExactDivGoal* __restrict__ goals,
    int n_goals,
    uint64_t value_limit,
    int max_cost_budget,
    int knn_le1,
    const uint64_t* __restrict__ le1_vals,
    const uint32_t* __restrict__ le1_meta,
    int n_le1,
    const uint64_t* __restrict__ ht_keys,
    const uint32_t* __restrict__ ht_idx,
    const uint32_t* __restrict__ le2_meta,
    uint32_t ht_mask,
    const ulonglong2* __restrict__ bloom,
    uint64_t bloom_blocks,
    int bloom_tier,
    RawBilinearHit* __restrict__ out_hits,
    uint32_t* __restrict__ hit_count) {
    int gi = blockIdx.y;
    if (gi >= n_goals) return;
    const ExactDivGoal g = goals[gi];
    const uint64_t Tp = g.T_scaled;
    const int ec = static_cast<int>(g.extra_cost);
    const uint16_t g_idx = static_cast<uint16_t>(gi);

    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i == 0) {
        probe_and_emit(
            Tp, Tp, kMetaNone, kMetaNone, KERN_EXACT_DIV_SCALE, OP_ADD, 0,
            OUTER_EXACT_DIV_GOAL, g_idx, ec - 1, max_cost_budget, value_limit,
            ht_keys, ht_idx, le2_meta, ht_mask, bloom, bloom_blocks, bloom_tier,
            out_hits, hit_count, EDIV_SUB_DIRECT);
    }
    if (i >= n_le1) return;

    uint64_t A = le1_vals[i];
    uint32_t a_m = le1_meta[i];
    int a_tier = static_cast<int>(meta_tier(a_m));
    int add_base = a_tier + ec;

    // Additive T' = A +- r
    if (Tp > A) {
        probe_and_emit(
            Tp - A, A, kMetaNone, a_m, KERN_EXACT_DIV_SCALE, OP_ADD, 0,
            OUTER_EXACT_DIV_GOAL, g_idx, add_base, max_cost_budget, value_limit,
            ht_keys, ht_idx, le2_meta, ht_mask, bloom, bloom_blocks, bloom_tier,
            out_hits, hit_count, EDIV_SUB_DIRECT);
    }
    if (A > Tp) {
        probe_and_emit(
            A - Tp, A, kMetaNone, a_m, KERN_EXACT_DIV_SCALE, OP_SUB, 0,
            OUTER_EXACT_DIV_GOAL, g_idx, add_base, max_cost_budget, value_limit,
            ht_keys, ht_idx, le2_meta, ht_mask, bloom, bloom_blocks, bloom_tier,
            out_hits, hit_count, EDIV_SUB_DIRECT);
    }
    if (A <= value_limit - Tp) {
        probe_and_emit(
            Tp + A, A, kMetaNone, a_m, KERN_EXACT_DIV_SCALE, OP_SUB, 1,
            OUTER_EXACT_DIV_GOAL, g_idx, add_base, max_cost_budget, value_limit,
            ht_keys, ht_idx, le2_meta, ht_mask, bloom, bloom_blocks, bloom_tier,
            out_hits, hit_count, EDIV_SUB_DIRECT);
    }

    // Bilinear le1 x le1: T' = A * B +- r
    if (A < 2ULL || A > g.a_max) return;
    uint64_t b_est = Tp / A;
    int pos = binary_search_u64(le1_vals, n_le1, b_est);
    int half = knn_le1 >> 1;
    int lo = pos - half;
    if (lo < i) lo = i;
    int hi = lo + knn_le1;
    if (hi > n_le1) hi = n_le1;

    for (int j = lo; j < hi; ++j) {
        uint64_t B = le1_vals[j];
        uint64_t P = 0ULL;
        if (!mul_le_limit(A, B, value_limit, P)) continue;
        uint32_t b_m = le1_meta[j];
        int base_c = a_tier + static_cast<int>(meta_tier(b_m)) + 1 + ec;
        if (base_c > max_cost_budget + 2) continue;

        uint64_t r = (P >= Tp) ? (P - Tp) : (Tp - P);
        uint8_t op = (P >= Tp) ? OP_SUB : OP_ADD;
        probe_and_emit(
            r, P, a_m, b_m, KERN_EXACT_DIV_SCALE, op, 0,
            OUTER_EXACT_DIV_GOAL, g_idx, base_c, max_cost_budget, value_limit,
            ht_keys, ht_idx, le2_meta, ht_mask, bloom, bloom_blocks, bloom_tier,
            out_hits, hit_count, EDIV_SUB_BILINEAR);
    }
}

__global__ void k_probe_k10_qm(
    const ExactDivGoal* __restrict__ goals,
    int n_goals,
    uint64_t value_limit,
    int max_cost_budget,
    const uint64_t* __restrict__ le2_vals,
    const uint32_t* __restrict__ le2_meta,
    int n_le2,
    int le2_stride,
    const uint64_t* __restrict__ le1_ht_keys,
    const uint32_t* __restrict__ le1_ht_meta,
    uint32_t le1_ht_mask,
    const uint64_t* __restrict__ ht_keys,
    const uint32_t* __restrict__ ht_idx,
    uint32_t ht_mask,
    const ulonglong2* __restrict__ bloom,
    uint64_t bloom_blocks,
    int bloom_tier,
    RawBilinearHit* __restrict__ out_hits,
    uint32_t* __restrict__ hit_count) {
    int gi = blockIdx.y;
    if (gi >= n_goals) return;
    const ExactDivGoal g = goals[gi];
    const uint64_t Tp = g.T_scaled;
    const int ec = static_cast<int>(g.extra_cost);
    const uint16_t g_idx = static_cast<uint16_t>(gi);

    int i = (blockIdx.x * blockDim.x + threadIdx.x) * le2_stride;
    if (i >= n_le2) return;
    uint64_t M = le2_vals[i];
    if (M < 2ULL || M >= Tp) return;

    uint32_t m_meta = le2_meta[i];
    int m_tier = static_cast<int>(meta_tier(m_meta));
    uint64_t q0 = Tp / M;

    // L2-first (D3 * D2) +- D1 check on T' = T * b (ultra-fast!)
    probe_k8_qm_le1_first(
        Tp, M, m_meta, m_tier, q0, value_limit, max_cost_budget,
        le1_ht_keys, le1_ht_meta, le1_ht_mask,
        ht_keys, ht_idx, le2_meta, ht_mask, bloom, bloom_blocks, bloom_tier,
        out_hits, hit_count, KERN_EXACT_DIV_SCALE, OUTER_EXACT_DIV_GOAL, g_idx, EDIV_SUB_QM, ec);
    probe_k8_qm_le1_first(
        Tp, M, m_meta, m_tier, q0 + 1ULL, value_limit, max_cost_budget,
        le1_ht_keys, le1_ht_meta, le1_ht_mask,
        ht_keys, ht_idx, le2_meta, ht_mask, bloom, bloom_blocks, bloom_tier,
        out_hits, hit_count, KERN_EXACT_DIV_SCALE, OUTER_EXACT_DIV_GOAL, g_idx, EDIV_SUB_QM, ec);

    // Also test Q in le2_ht -> R in le2_ht U Bloom for balanced scale M in [sqrt(Tp)/2^10, sqrt(Tp)*2^10]
    uint64_t sq = g.a_max;
    if (M >= (sq >> 10) && M <= (sq << 10)) {
        for (int dq = 0; dq <= 1; ++dq) {
            uint64_t q = q0 + static_cast<uint64_t>(dq);
            if (q < 2ULL || q > value_limit) continue;
            uint64_t P = 0ULL;
            if (!mul_le_limit(q, M, value_limit, P)) continue;
            int q_idx = le2_ht_find(ht_keys, ht_idx, ht_mask, q);
            if (q_idx < 0) continue;
            uint32_t q_meta = __ldg(&le2_meta[q_idx]);
            int base_c = m_tier + static_cast<int>(meta_tier(q_meta)) + 1 + ec;
            if (base_c > max_cost_budget + 2) continue;

            uint64_t R = (P >= Tp) ? (P - Tp) : (Tp - P);
            uint8_t op = (P >= Tp) ? OP_SUB : OP_ADD;
            if (R == 0ULL) continue;
            int r_idx = le2_ht_find(ht_keys, ht_idx, ht_mask, R);
            if (r_idx >= 0) {
                uint32_t rm = __ldg(&le2_meta[r_idx]);
                int tot_c = base_c + static_cast<int>(meta_tier(rm)) + 1;
                if (tot_c <= max_cost_budget + 2) {
                    RawBilinearHit h{};
                    h.r_val = R; h.p_val = q; h.a_meta = m_meta; h.b_meta = q_meta; h.r_meta = rm;
                    h.k_outer_idx = g_idx; h.k_outer_idx2 = EDIV_SUB_QM;
                    h.kernel_id = KERN_EXACT_DIV_SCALE; h.r_src = RSRC_LE2;
                    h.combine_op = op; h.dir_flag = 0; h.outer_op = OUTER_EXACT_DIV_GOAL;
                    h.est_cost = static_cast<uint8_t>(tot_c > 255 ? 255 : tot_c);
                    emit_raw_hit(out_hits, hit_count, h);
                }
            } else if (bloom_tier > 0 && (base_c + bloom_tier + 1) <= max_cost_budget + 2 &&
                       bloom_test(bloom, bloom_blocks, R)) {
                int tot_c = base_c + bloom_tier + 1;
                RawBilinearHit h{};
                h.r_val = R; h.p_val = q; h.a_meta = m_meta; h.b_meta = q_meta; h.r_meta = kMetaNone;
                h.k_outer_idx = g_idx; h.k_outer_idx2 = EDIV_SUB_QM;
                h.kernel_id = KERN_EXACT_DIV_SCALE; h.r_src = RSRC_BLOOM;
                h.combine_op = op; h.dir_flag = 0; h.outer_op = OUTER_EXACT_DIV_GOAL;
                h.est_cost = static_cast<uint8_t>(tot_c > 255 ? 255 : tot_c);
                emit_raw_hit(out_hits, hit_count, h);
            }
        }
    }
}

__global__ void k_probe_k10_bilinear_le2(
    const ExactDivGoal* __restrict__ goals,
    int n_goals,
    uint64_t value_limit,
    int max_cost_budget,
    int knn_d2,
    int knn_le1,
    const uint64_t* __restrict__ le2_vals,
    const uint32_t* __restrict__ le2_meta,
    int n_le2,
    const uint64_t* __restrict__ ht_keys,
    const uint32_t* __restrict__ ht_idx,
    uint32_t ht_mask,
    const ulonglong2* __restrict__ bloom,
    uint64_t bloom_blocks,
    int bloom_tier,
    RawBilinearHit* __restrict__ out_hits,
    uint32_t* __restrict__ hit_count) {
    int gi = blockIdx.y;
    if (gi >= n_goals) return;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_le2) return;

    const ExactDivGoal g = goals[gi];
    uint64_t A = le2_vals[i];
    if (A < 2ULL || A > g.a_max) return;

    uint32_t a_m = le2_meta[i];
    int a_tier = static_cast<int>(meta_tier(a_m));
    int ec = static_cast<int>(g.extra_cost);
    if (a_tier + 1 + ec > max_cost_budget + 2) return;

    int knn = (a_tier <= 1) ? knn_le1 : knn_d2;
    uint64_t b_est = g.T_scaled / A;
    int pos = binary_search_u64(le2_vals, n_le2, b_est);
    int half = knn >> 1;
    int lo = pos - half;
    if (lo < i) lo = i;
    int hi = lo + knn;
    if (hi > n_le2) hi = n_le2;

    for (int j = lo; j < hi; ++j) {
        uint64_t B = le2_vals[j];
        uint64_t P = 0ULL;
        if (!mul_le_limit(A, B, value_limit, P)) continue;
        uint32_t b_m = le2_meta[j];
        int base_c = a_tier + static_cast<int>(meta_tier(b_m)) + 1 + ec;
        if (base_c > max_cost_budget + 2) continue;

        uint64_t r = (P >= g.T_scaled) ? (P - g.T_scaled) : (g.T_scaled - P);
        uint8_t op = (P >= g.T_scaled) ? OP_SUB : OP_ADD;
        probe_and_emit(
            r, P, a_m, b_m, KERN_EXACT_DIV_SCALE, op, 0,
            OUTER_EXACT_DIV_GOAL, static_cast<uint16_t>(gi), base_c, max_cost_budget, value_limit,
            ht_keys, ht_idx, le2_meta, ht_mask, bloom, bloom_blocks, bloom_tier,
            out_hits, hit_count, EDIV_SUB_BILINEAR);
    }
}

__global__ void k_debug_check_le2(
    uint64_t val,
    const uint64_t* __restrict__ ht_keys,
    const uint32_t* __restrict__ ht_idx,
    const uint32_t* __restrict__ le2_meta,
    uint32_t ht_mask,
    int* __restrict__ found,
    uint32_t* __restrict__ out_meta) {
    int idx = le2_ht_find(ht_keys, ht_idx, ht_mask, val);
    if (idx >= 0) {
        *found = 1;
        *out_meta = le2_meta[idx];
    } else {
        *found = 0;
        *out_meta = kMetaNone;
    }
}

__global__ void k_debug_check_bloom(
    uint64_t val,
    const ulonglong2* __restrict__ bloom,
    uint64_t block_mask,
    int* __restrict__ found) {
    *found = bloom_test(bloom, block_mask, val) ? 1 : 0;
}

}  // namespace

// ============================================================================
// CPU D1 Builder
// ============================================================================

void build_d1_cpu(
    const std::vector<uint64_t>& K_sorted,
    uint64_t value_limit,
    std::vector<D1Entry>& out_d1,
    int max_d1) {
    out_d1.clear();
    const int n_k = static_cast<int>(std::min<size_t>(K_sorted.size(), kMaxK));
    if (n_k == 0) return;

    FlatU64Map in_k;
    in_k.reset(static_cast<size_t>(n_k));
    for (int i = 0; i < n_k; ++i) in_k.insert(K_sorted[i], static_cast<uint32_t>(i));

    std::vector<D1Entry> raw;
    raw.reserve(static_cast<size_t>(n_k) * static_cast<size_t>(n_k) * 2);

    if (!in_k.contains(1ULL) && value_limit >= 1ULL) {
        raw.push_back(D1Entry{1ULL, 0, 0, OP_DIV, {0, 0, 0}});
    }

    for (int i = 0; i < n_k; ++i) {
        uint64_t a = K_sorted[i];
        if (a <= value_limit - a && !in_k.contains(a + a)) {
            raw.push_back(D1Entry{a + a, static_cast<uint16_t>(i), static_cast<uint16_t>(i), OP_ADD, {0, 0, 0}});
        }
        uint64_t sq = 0ULL;
        if (a >= 2ULL && mul_le_limit(a, a, value_limit, sq) && !in_k.contains(sq)) {
            raw.push_back(D1Entry{sq, static_cast<uint16_t>(i), static_cast<uint16_t>(i), OP_MUL, {0, 0, 0}});
        }

        for (int j = i + 1; j < n_k; ++j) {
            uint64_t b = K_sorted[j];
            if (a <= value_limit - b && !in_k.contains(a + b)) {
                raw.push_back(D1Entry{a + b, static_cast<uint16_t>(i), static_cast<uint16_t>(j), OP_ADD, {0, 0, 0}});
            }
            if (b > a && !in_k.contains(b - a)) {
                raw.push_back(D1Entry{b - a, static_cast<uint16_t>(j), static_cast<uint16_t>(i), OP_SUB, {0, 0, 0}});
            }
            uint64_t prod = 0ULL;
            if (a >= 2ULL && mul_le_limit(a, b, value_limit, prod) && !in_k.contains(prod)) {
                raw.push_back(D1Entry{prod, static_cast<uint16_t>(i), static_cast<uint16_t>(j), OP_MUL, {0, 0, 0}});
            }
            if (a >= 2ULL && (b % a) == 0ULL && !in_k.contains(b / a)) {
                raw.push_back(D1Entry{b / a, static_cast<uint16_t>(j), static_cast<uint16_t>(i), OP_DIV, {0, 0, 0}});
            }
        }
    }

    std::sort(raw.begin(), raw.end(), [](const D1Entry& x, const D1Entry& y) {
        return x.val < y.val;
    });

    out_d1.reserve(raw.size());
    for (const auto& e : raw) {
        if (out_d1.empty() || out_d1.back().val != e.val) {
            out_d1.push_back(e);
        }
    }

    if (max_d1 > 0 && static_cast<int>(out_d1.size()) > max_d1) {
        std::vector<D1Entry> sub;
        sub.reserve(static_cast<size_t>(max_d1));
        size_t n = out_d1.size();
        for (int k = 0; k < max_d1; ++k) {
            size_t idx = (static_cast<size_t>(k) * n) / static_cast<size_t>(max_d1);
            sub.push_back(out_d1[idx]);
        }
        out_d1.swap(sub);
    }
}

// ============================================================================
// GpuBilinearOracle Device Buffers & Lifecycle
// ============================================================================

struct GpuBilinearOracle::DeviceBuffers {
    uint64_t* d_K = nullptr;
    FastDiv64* d_K_div = nullptr;
    D1Entry* d_D1 = nullptr;
    FastDiv64* d_D1_div = nullptr;

    uint64_t* d_raw_vals = nullptr;
    uint32_t* d_raw_meta = nullptr;
    uint32_t* d_raw_count = nullptr;
    uint32_t* d_flags = nullptr;
    uint32_t* d_scan = nullptr;
    uint64_t* d_uniq_vals = nullptr;
    uint32_t* d_uniq_meta = nullptr;

    uint64_t* d_le2_vals = nullptr;
    uint32_t* d_le2_meta = nullptr;
    FastDiv64* d_le2_div = nullptr;
    int n_le2 = 0;

    uint64_t* d_le1_vals = nullptr;
    uint32_t* d_le1_meta = nullptr;
    FastDiv64* d_le1_div = nullptr;
    int n_le1 = 0;

    uint64_t* d_ht_keys = nullptr;
    uint32_t* d_ht_idx = nullptr;
    uint32_t ht_cap = 0;
    uint32_t ht_mask = 0;

    // v4 L2-resident exact le1 hash table (dynamically sized per bank!)
    uint64_t* d_le1_ht_keys = nullptr;
    uint32_t* d_le1_ht_meta = nullptr;
    uint32_t le1_ht_max_cap = 0;
    uint32_t le1_ht_cap = 0;
    uint32_t le1_ht_mask = 0;

    ulonglong2* d_bloom = nullptr;
    uint64_t bloom_blocks = 0;
    uint64_t bloom_block_mask = 0;  // v4: holds exact bloom_blocks for Lemire __umul64hi
    size_t bloom_bytes = 0;
    unsigned long long* d_insert_cnt = nullptr;

    ScaledGoal* d_scaled_goals = nullptr;
    int max_scaled_goals = 512;

    D2RangeSegment* d_d2_segs = nullptr;
    DivisorPairQuery* d_div_queries = nullptr;

    // v4 K8/K9/K10 buffers
    K8ShiftGoal* d_k8_shifts = nullptr;
    D1PeelGoal* d_d1_peels_raw = nullptr;
    uint32_t* d_d1_peel_cnt = nullptr;
    D1PeelGoal* d_d1_peels = nullptr;
    ExactDivGoal* d_exact_div_goals = nullptr;

    RawBilinearHit* d_hits = nullptr;
    uint32_t* d_hit_count = nullptr;
    uint32_t* d_k5_best_cost = nullptr;
    SmallRemRecord* d_small_rems = nullptr;
    uint32_t* d_small_rem_count = nullptr;

    // v5 Upgrade 3 (GPU Pass C3): cub::DeviceRadixSort multi-target backward hub collision buffers
    uint64_t* d_c3_keys_in = nullptr;
    uint64_t* d_c3_vals_in = nullptr;
    uint64_t* d_c3_keys_out = nullptr;
    uint64_t* d_c3_vals_out = nullptr;
    void* d_c3_sort_temp = nullptr;
    size_t c3_sort_temp_bytes = 0;
    uint32_t* d_c3_tuple_cnt = nullptr;
    uint32_t* d_c3_target_cnt = nullptr;
    C3CollidedHub* d_c3_hubs = nullptr;
    uint32_t* d_c3_hub_cnts = nullptr;
    uint32_t* d_c3_stats = nullptr;

    int* d_dbg_found = nullptr;
    uint32_t* d_dbg_meta = nullptr;
};

namespace {

// Build exact D2 range segments (u op k in [val_lo, val_hi]) on CPU in <0.05 ms.
void build_d2_range_segs_host(
    const std::vector<uint64_t>& h_K,
    const std::vector<D1Entry>& h_D1,
    uint64_t value_limit,
    uint64_t val_lo,
    uint64_t val_hi,
    std::vector<D2RangeSegment>& segs,
    uint64_t& total_avail) {
    segs.clear();
    total_avail = 0ULL;
    const int n_k = static_cast<int>(h_K.size());
    const int n_d1 = static_cast<int>(h_D1.size());
    if (n_d1 <= 0 || n_k <= 0 || val_lo > val_hi) return;
    segs.reserve(std::min<int>(kMaxD2Segs, n_k * 4));

    auto find_d1_range = [&](uint64_t u_min, uint64_t u_max, uint32_t& out_lo, uint32_t& out_cnt) {
        if (u_min > u_max) { out_lo = 0; out_cnt = 0; return; }
        auto it_lo = std::lower_bound(h_D1.begin(), h_D1.end(), u_min,
                                      [](const D1Entry& e, uint64_t v) { return e.val < v; });
        auto it_hi = std::upper_bound(it_lo, h_D1.end(), u_max,
                                      [](uint64_t v, const D1Entry& e) { return v < e.val; });
        out_lo = static_cast<uint32_t>(it_lo - h_D1.begin());
        out_cnt = static_cast<uint32_t>(it_hi - it_lo);
    };

    auto push_seg = [&](uint32_t ki, uint32_t op_dir, uint32_t ulo, uint32_t ucnt) {
        if (ucnt == 0U || static_cast<int>(segs.size()) >= kMaxD2Segs) return;
        segs.push_back(D2RangeSegment{ki, ulo, ucnt, op_dir, total_avail});
        total_avail += static_cast<uint64_t>(ucnt);
    };

    for (int ki = 0; ki < n_k; ++ki) {
        uint64_t k = h_K[ki];
        uint32_t ulo = 0, ucnt = 0;
        // u * k in [val_lo, val_hi]
        if (k >= 2ULL && val_hi >= 2ULL * k) {
            uint64_t umin = std::max<uint64_t>(2ULL, (val_lo + k - 1ULL) / k);
            uint64_t umax = std::min<uint64_t>(val_hi / k, value_limit / k);
            find_d1_range(umin, umax, ulo, ucnt);
            push_seg(static_cast<uint32_t>(ki), D2_U_MUL_K, ulo, ucnt);
        }
        // u + k in [val_lo, val_hi]
        if (val_hi > k && k < value_limit) {
            uint64_t umin = (val_lo > k) ? (val_lo - k) : 1ULL;
            uint64_t umax = std::min<uint64_t>(val_hi - k, value_limit - k);
            find_d1_range(umin, umax, ulo, ucnt);
            push_seg(static_cast<uint32_t>(ki), D2_U_ADD_K, ulo, ucnt);
        }
        // u - k in [val_lo, val_hi]
        if (val_lo <= value_limit - k) {
            uint64_t umin = val_lo + k;
            uint64_t umax = (val_hi <= value_limit - k) ? (val_hi + k) : value_limit;
            find_d1_range(umin, umax, ulo, ucnt);
            push_seg(static_cast<uint32_t>(ki), D2_U_SUB_K, ulo, ucnt);
        }
        // k - u in [val_lo, val_hi]
        if (k > val_lo) {
            uint64_t umin = (k > val_hi) ? (k - val_hi) : 1ULL;
            uint64_t umax = k - val_lo;
            find_d1_range(umin, umax, ulo, ucnt);
            push_seg(static_cast<uint32_t>(ki), D2_K_SUB_U, ulo, ucnt);
        }
    }
}

}  // namespace

int get_cuda_device_count() {
    int cnt = 0;
    cudaError_t err = cudaGetDeviceCount(&cnt);
    if (err != cudaSuccess) return 0;
    return cnt;
}

GpuBilinearOracle::GpuBilinearOracle(const OracleConfig& cfg) : cfg_(cfg) {
    init_device();
}

GpuBilinearOracle::~GpuBilinearOracle() {
    free_device();
}

void GpuBilinearOracle::init_device() {
    cuda_check(cudaSetDevice(cfg_.device_id), "cudaSetDevice");
    cudaDeviceProp prop{};
    cuda_check(cudaGetDeviceProperties(&prop, cfg_.device_id), "cudaGetDeviceProperties");

    size_t free_b = 0, total_b = 0;
    cuda_check(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo");

    dev_info_.device_id = cfg_.device_id;
    dev_info_.name = prop.name;
    dev_info_.sm_count = prop.multiProcessorCount;
    dev_info_.cc_major = prop.major;
    dev_info_.cc_minor = prop.minor;
    dev_info_.total_vram_mb = total_b / (1024ULL * 1024ULL);
    dev_info_.free_vram_mb = free_b / (1024ULL * 1024ULL);

    dev_ = new DeviceBuffers{};

    cuda_check(cudaMalloc(&dev_->d_K, kMaxK * sizeof(uint64_t)), "d_K");
    cuda_check(cudaMalloc(&dev_->d_K_div, kMaxK * sizeof(FastDiv64)), "d_K_div");
    cuda_check(cudaMalloc(&dev_->d_D1, kMaxD1 * sizeof(D1Entry)), "d_D1");
    cuda_check(cudaMalloc(&dev_->d_D1_div, kMaxD1 * sizeof(FastDiv64)), "d_D1_div");

    cuda_check(cudaMalloc(&dev_->d_raw_vals, kMaxRawD2 * sizeof(uint64_t)), "d_raw_vals");
    cuda_check(cudaMalloc(&dev_->d_raw_meta, kMaxRawD2 * sizeof(uint32_t)), "d_raw_meta");
    cuda_check(cudaMalloc(&dev_->d_raw_count, sizeof(uint32_t)), "d_raw_count");
    cuda_check(cudaMalloc(&dev_->d_flags, kMaxRawD2 * sizeof(uint32_t)), "d_flags");
    cuda_check(cudaMalloc(&dev_->d_scan, kMaxRawD2 * sizeof(uint32_t)), "d_scan");
    cuda_check(cudaMalloc(&dev_->d_uniq_vals, kMaxRawD2 * sizeof(uint64_t)), "d_uniq_vals");
    cuda_check(cudaMalloc(&dev_->d_uniq_meta, kMaxRawD2 * sizeof(uint32_t)), "d_uniq_meta");

    size_t max_le2 = static_cast<size_t>(std::max(16384, cfg_.max_le2));
    cuda_check(cudaMalloc(&dev_->d_le2_vals, max_le2 * sizeof(uint64_t)), "d_le2_vals");
    cuda_check(cudaMalloc(&dev_->d_le2_meta, max_le2 * sizeof(uint32_t)), "d_le2_meta");
    cuda_check(cudaMalloc(&dev_->d_le2_div, max_le2 * sizeof(FastDiv64)), "d_le2_div");

    const size_t max_le1 = static_cast<size_t>(kMaxK + kMaxD1);
    cuda_check(cudaMalloc(&dev_->d_le1_vals, max_le1 * sizeof(uint64_t)), "d_le1_vals");
    cuda_check(cudaMalloc(&dev_->d_le1_meta, max_le1 * sizeof(uint32_t)), "d_le1_meta");
    cuda_check(cudaMalloc(&dev_->d_le1_div, max_le1 * sizeof(FastDiv64)), "d_le1_div");

    dev_->ht_cap = static_cast<uint32_t>(next_pow2_sz(std::max<size_t>(4096, max_le2 * 2)));
    dev_->ht_mask = dev_->ht_cap - 1U;
    cuda_check(cudaMalloc(&dev_->d_ht_keys, dev_->ht_cap * sizeof(uint64_t)), "d_ht_keys");
    cuda_check(cudaMalloc(&dev_->d_ht_idx, dev_->ht_cap * sizeof(uint32_t)), "d_ht_idx");

    dev_->le1_ht_max_cap = static_cast<uint32_t>(next_pow2_sz(std::max<size_t>(4096, max_le1 * 2)));
    dev_->le1_ht_cap = dev_->le1_ht_max_cap;
    dev_->le1_ht_mask = dev_->le1_ht_cap - 1U;
    cuda_check(cudaMalloc(&dev_->d_le1_ht_keys, dev_->le1_ht_max_cap * sizeof(uint64_t)), "d_le1_ht_keys");
    cuda_check(cudaMalloc(&dev_->d_le1_ht_meta, dev_->le1_ht_max_cap * sizeof(uint32_t)), "d_le1_ht_meta");

    cuda_check(cudaMalloc(&dev_->d_scaled_goals, dev_->max_scaled_goals * sizeof(ScaledGoal)), "d_scaled_goals");
    cuda_check(cudaMalloc(&dev_->d_d2_segs, kMaxD2Segs * sizeof(D2RangeSegment)), "d_d2_segs");
    cuda_check(cudaMalloc(&dev_->d_div_queries, kMaxDivisorQueries * sizeof(DivisorPairQuery)), "d_div_queries");
    cuda_check(cudaMalloc(&dev_->d_k8_shifts, kMaxK8ShiftGoals * sizeof(K8ShiftGoal)), "d_k8_shifts");
    cuda_check(cudaMalloc(&dev_->d_d1_peels_raw, kMaxRawD1Peels * sizeof(D1PeelGoal)), "d_d1_peels_raw");
    cuda_check(cudaMalloc(&dev_->d_d1_peel_cnt, sizeof(uint32_t)), "d_d1_peel_cnt");
    cuda_check(cudaMalloc(&dev_->d_d1_peels, kMaxD1Peels * sizeof(D1PeelGoal)), "d_d1_peels");
    cuda_check(cudaMalloc(&dev_->d_exact_div_goals, kMaxExactDivGoals * sizeof(ExactDivGoal)), "d_exact_div_goals");
    cuda_check(cudaMalloc(&dev_->d_hits, kMaxRawHits * sizeof(RawBilinearHit)), "d_hits");
    cuda_check(cudaMalloc(&dev_->d_hit_count, sizeof(uint32_t)), "d_hit_count");
    cuda_check(cudaMalloc(&dev_->d_k5_best_cost, sizeof(uint32_t)), "d_k5_best_cost");
    cuda_check(cudaMalloc(&dev_->d_small_rems, kMaxSmallRems * sizeof(SmallRemRecord)), "d_small_rems");
    cuda_check(cudaMalloc(&dev_->d_small_rem_count, sizeof(uint32_t)), "d_small_rem_count");
    cuda_check(cudaMalloc(&dev_->d_insert_cnt, sizeof(unsigned long long)), "d_insert_cnt");
    cuda_check(cudaMalloc(&dev_->d_dbg_found, sizeof(int)), "d_dbg_found");
    cuda_check(cudaMalloc(&dev_->d_dbg_meta, sizeof(uint32_t)), "d_dbg_meta");

    // Allocate v5 Pass C3 buffers BEFORE d_bloom so bloom headroom accounts for them automatically
    cuda_check(cudaMalloc(&dev_->d_c3_keys_in, static_cast<size_t>(kMaxC3Tuples) * sizeof(uint64_t)), "d_c3_keys_in");
    cuda_check(cudaMalloc(&dev_->d_c3_vals_in, static_cast<size_t>(kMaxC3Tuples) * sizeof(uint64_t)), "d_c3_vals_in");
    cuda_check(cudaMalloc(&dev_->d_c3_keys_out, static_cast<size_t>(kMaxC3Tuples) * sizeof(uint64_t)), "d_c3_keys_out");
    cuda_check(cudaMalloc(&dev_->d_c3_vals_out, static_cast<size_t>(kMaxC3Tuples) * sizeof(uint64_t)), "d_c3_vals_out");
    dev_->c3_sort_temp_bytes = 0;
    cuda_check(
        cub::DeviceRadixSort::SortPairs(
            nullptr, dev_->c3_sort_temp_bytes,
            dev_->d_c3_keys_in, dev_->d_c3_keys_out,
            dev_->d_c3_vals_in, dev_->d_c3_vals_out,
            static_cast<int>(kMaxC3Tuples)),
        "cub c3 temp query");
    if (dev_->c3_sort_temp_bytes < 1024ULL) dev_->c3_sort_temp_bytes = 1024ULL;
    cuda_check(cudaMalloc(&dev_->d_c3_sort_temp, dev_->c3_sort_temp_bytes), "d_c3_sort_temp");
    cuda_check(cudaMalloc(&dev_->d_c3_tuple_cnt, sizeof(uint32_t)), "d_c3_tuple_cnt");
    cuda_check(cudaMalloc(&dev_->d_c3_target_cnt, sizeof(uint32_t)), "d_c3_target_cnt");
    cuda_check(cudaMalloc(&dev_->d_c3_hubs, static_cast<size_t>(kMaxC3Hubs) * sizeof(C3CollidedHub)), "d_c3_hubs");
    cuda_check(cudaMalloc(&dev_->d_c3_hub_cnts, 2U * sizeof(uint32_t)), "d_c3_hub_cnts");
    cuda_check(cudaMalloc(&dev_->d_c3_stats, 2U * sizeof(uint32_t)), "d_c3_stats");

    if (cfg_.enable_d3_bloom && cfg_.bloom_mb > 0) {
        size_t free_now = 0, total_now = 0;
        cuda_check(cudaMemGetInfo(&free_now, &total_now), "cudaMemGetInfo_bloom");
        // Keep >=1.5 GiB safe VRAM headroom for Thrust sort/scan temp allocations & CUDA context
        const size_t headroom = 1536ULL * 1024ULL * 1024ULL;
        size_t max_avail = (free_now > headroom) ? (free_now - headroom) : (64ULL * 1024ULL * 1024ULL);
        size_t req_bytes = static_cast<size_t>(cfg_.bloom_mb) * 1024ULL * 1024ULL;
        const size_t gran = 16ULL * 1024ULL * 1024ULL;  // 16 MiB granularity (no power-of-2 truncation!)
        size_t alloc_bytes = (std::min(req_bytes, max_avail) / gran) * gran;
        if (alloc_bytes < 64ULL * 1024ULL * 1024ULL) alloc_bytes = 64ULL * 1024ULL * 1024ULL;

        dev_->bloom_bytes = alloc_bytes;
        dev_->bloom_blocks = static_cast<uint64_t>(alloc_bytes) / static_cast<uint64_t>(sizeof(ulonglong2));
        dev_->bloom_block_mask = dev_->bloom_blocks;  // Exact count for Lemire __umul64hi
        cuda_check(cudaMalloc(&dev_->d_bloom, alloc_bytes), "d_bloom");
        dev_info_.alloc_bloom_mb = alloc_bytes / (1024ULL * 1024ULL);
        dev_info_.bloom_blocks = dev_->bloom_blocks;
        dev_info_.bloom_bytes = alloc_bytes;
    } else {
        dev_->d_bloom = nullptr;
        dev_->bloom_bytes = 0;
        dev_->bloom_blocks = 0;
        dev_->bloom_block_mask = 0;
        dev_info_.alloc_bloom_mb = 0;
        dev_info_.bloom_blocks = 0;
        dev_info_.bloom_bytes = 0;
    }
}

void GpuBilinearOracle::free_device() {
    if (!dev_) return;
    cudaSetDevice(cfg_.device_id);
    auto safe_free = [](auto*& ptr) {
        if (ptr) {
            cudaFree(ptr);
            ptr = nullptr;
        }
    };
    safe_free(dev_->d_K);
    safe_free(dev_->d_K_div);
    safe_free(dev_->d_D1);
    safe_free(dev_->d_D1_div);
    safe_free(dev_->d_raw_vals);
    safe_free(dev_->d_raw_meta);
    safe_free(dev_->d_raw_count);
    safe_free(dev_->d_flags);
    safe_free(dev_->d_scan);
    safe_free(dev_->d_uniq_vals);
    safe_free(dev_->d_uniq_meta);
    safe_free(dev_->d_le2_vals);
    safe_free(dev_->d_le2_meta);
    safe_free(dev_->d_le2_div);
    safe_free(dev_->d_le1_vals);
    safe_free(dev_->d_le1_meta);
    safe_free(dev_->d_le1_div);
    safe_free(dev_->d_ht_keys);
    safe_free(dev_->d_ht_idx);
    safe_free(dev_->d_le1_ht_keys);
    safe_free(dev_->d_le1_ht_meta);
    safe_free(dev_->d_bloom);
    safe_free(dev_->d_insert_cnt);
    safe_free(dev_->d_scaled_goals);
    safe_free(dev_->d_d2_segs);
    safe_free(dev_->d_div_queries);
    safe_free(dev_->d_k8_shifts);
    safe_free(dev_->d_d1_peels_raw);
    safe_free(dev_->d_d1_peel_cnt);
    safe_free(dev_->d_d1_peels);
    safe_free(dev_->d_exact_div_goals);
    safe_free(dev_->d_hits);
    safe_free(dev_->d_hit_count);
    safe_free(dev_->d_k5_best_cost);
    safe_free(dev_->d_small_rems);
    safe_free(dev_->d_small_rem_count);
    safe_free(dev_->d_c3_keys_in);
    safe_free(dev_->d_c3_vals_in);
    safe_free(dev_->d_c3_keys_out);
    safe_free(dev_->d_c3_vals_out);
    safe_free(dev_->d_c3_sort_temp);
    safe_free(dev_->d_c3_tuple_cnt);
    safe_free(dev_->d_c3_target_cnt);
    safe_free(dev_->d_c3_hubs);
    safe_free(dev_->d_c3_hub_cnts);
    safe_free(dev_->d_c3_stats);
    safe_free(dev_->d_dbg_found);
    safe_free(dev_->d_dbg_meta);
    delete dev_;
    dev_ = nullptr;
}

void GpuBilinearOracle::reset_pollard_cache() {
    pollard_cache_.clear();
    prefetched_div_queries_.clear();
}

void GpuBilinearOracle::gather_shifted_divisor_queries(
    uint64_t target,
    const std::vector<uint64_t>& K_vals,
    uint64_t value_limit,
    double time_cap_ms,
    std::vector<DivisorPairQuery>& out_queries,
    uint32_t& out_factors_run,
    std::unordered_map<uint64_t, std::vector<std::pair<uint64_t, uint64_t>>>* local_cache) {
    out_queries.clear();
    out_factors_run = 0;
    if (target < 4ULL || target > value_limit) return;

    auto t0 = Clock::now();
    const int n_k = static_cast<int>(K_vals.size());

    struct YCand {
        uint64_t y;
        uint16_t k1;
        uint16_t k2;
        uint8_t outer_op;
        uint8_t extra_cost;
        int priority;
    };
    std::vector<YCand> ys;
    ys.reserve(96);

    // 1. Direct T (priority 0)
    ys.push_back(YCand{target, 0xFFFFU, 0xFFFFU, OUTER_NONE, 0, 0});

    // 2. Smallest K shifts T +- k (includes small offsets 1, 2, 3...)
    int n_small = std::min(n_k, 16);
    for (int ki = 0; ki < n_small; ++ki) {
        uint64_t k = K_vals[ki];
        if (k == target) continue;
        if (target > k && (target - k) >= 4ULL) {
            uint64_t y = target - k;
            int pri = ((y & 1ULL) == 0ULL || (y % 3ULL) == 0ULL) ? 1 : 2;
            ys.push_back(YCand{y, static_cast<uint16_t>(ki), 0xFFFFU, OUTER_ADD_K, 1, pri});
        }
        if (k <= value_limit - target && (target + k) >= 4ULL) {
            uint64_t y = target + k;
            int pri = ((y & 1ULL) == 0ULL || (y % 3ULL) == 0ULL) ? 1 : 2;
            ys.push_back(YCand{y, static_cast<uint16_t>(ki), 0xFFFFU, OUTER_SUB_K, 1, pri});
        }
    }

    // 3. Closest K shifts |T - k| (smaller bit-width -> fast factorization!)
    if (n_k > 0) {
        auto it = std::lower_bound(K_vals.begin(), K_vals.end(), target);
        int pos = static_cast<int>(it - K_vals.begin());
        int lo = std::max(0, pos - 6);
        int hi = std::min(n_k, pos + 6);
        for (int ki = lo; ki < hi; ++ki) {
            uint64_t k = K_vals[ki];
            if (k == target) continue;
            uint64_t y = (target > k) ? (target - k) : (k - target);
            if (y < 4ULL || y > value_limit) continue;
            uint8_t oop = (target > k) ? OUTER_ADD_K : OUTER_K_SUB;
            ys.push_back(YCand{y, static_cast<uint16_t>(ki), 0xFFFFU, oop, 1, 1});
        }
    }

    // 4. Scaled T * k <= L (up to 10 smallest k >= 2)
    int added_sc = 0;
    for (int ki = 0; ki < n_k && added_sc < 10; ++ki) {
        uint64_t k = K_vals[ki];
        if (k < 2ULL) continue;
        uint64_t tk = 0ULL;
        if (mul_le_limit(target, k, value_limit, tk) && tk >= 4ULL) {
            ys.push_back(YCand{tk, static_cast<uint16_t>(ki), 0xFFFFU, OUTER_DIV_K, 1, 2});
            ++added_sc;
        }
    }

    // 5. Smooth-biased K shifts (T +- k divisible by 6 or 10) from larger K entries
    int smooth_added = 0;
    int step_k = std::max(1, n_k / 48);
    for (int ki = n_small; ki < n_k && smooth_added < 16; ki += step_k) {
        uint64_t k = K_vals[ki];
        if (k == target) continue;
        if (target > k) {
            uint64_t y = target - k;
            if (y >= 4ULL && ((y % 6ULL) == 0ULL || (y % 10ULL) == 0ULL)) {
                ys.push_back(YCand{y, static_cast<uint16_t>(ki), 0xFFFFU, OUTER_ADD_K, 1, 3});
                ++smooth_added;
            }
        }
        if (k <= value_limit - target && smooth_added < 16) {
            uint64_t y = target + k;
            if (y >= 4ULL && ((y % 6ULL) == 0ULL || (y % 10ULL) == 0ULL)) {
                ys.push_back(YCand{y, static_cast<uint16_t>(ki), 0xFFFFU, OUTER_SUB_K, 1, 3});
                ++smooth_added;
            }
        }
    }

    // 6. Top 8 smallest 2-op quotient peels Q = (T +- k1) / k2 (40-48 bit -> factors in ~15us!)
    if (n_k >= 2) {
        std::vector<YCand> peels;
        peels.reserve(64);
        int k2_step = (n_k > 160) ? 2 : 1;
        for (int i2 = 0; i2 < n_k; i2 += k2_step) {
            uint64_t k2 = K_vals[i2];
            if (k2 < 4ULL || k2 >= target) continue;
            uint64_t rem_t = target % k2;
            for (int i1 = 0; i1 < n_k; ++i1) {
                if (i1 == i2) continue;
                uint64_t k1 = K_vals[i1];
                if (k1 == target) continue;
                uint64_t r1 = k1 % k2;
                if (r1 == rem_t) {
                    if (target > k1) {
                        uint64_t q = (target - k1) / k2;
                        if (q >= 4ULL && q < target) {
                            peels.push_back(YCand{q, static_cast<uint16_t>(i1), static_cast<uint16_t>(i2),
                                                  OUTER_MUL_K2_ADD_K1, 2, 1});
                        }
                    } else if (k1 > target) {
                        uint64_t q = (k1 - target) / k2;
                        if (q >= 4ULL && q < target) {
                            peels.push_back(YCand{q, static_cast<uint16_t>(i1), static_cast<uint16_t>(i2),
                                                  OUTER_K1_SUB_MUL_K2, 2, 1});
                        }
                    }
                }
                if (((rem_t + r1) % k2) == 0ULL && k1 <= value_limit - target) {
                    uint64_t q = (target + k1) / k2;
                    if (q >= 4ULL && q < target) {
                        peels.push_back(YCand{q, static_cast<uint16_t>(i1), static_cast<uint16_t>(i2),
                                              OUTER_MUL_K2_SUB_K1, 2, 1});
                    }
                }
            }
        }
        std::sort(peels.begin(), peels.end(), [](const YCand& a, const YCand& b) {
            return a.y < b.y;
        });
        uint64_t prev_q = 0ULL;
        int added_p = 0;
        for (const auto& pc : peels) {
            if (pc.y == prev_q) continue;
            prev_q = pc.y;
            ys.push_back(pc);
            if (++added_p >= 8) break;
        }
    }

    std::sort(ys.begin(), ys.end(), [](const YCand& a, const YCand& b) {
        if (a.priority != b.priority) return a.priority < b.priority;
        return a.y < b.y;
    });

    auto& cache = local_cache ? *local_cache : pollard_cache_;
    std::unordered_set<uint64_t> seen_y;
    std::vector<std::pair<uint64_t, int>> factors;
    std::vector<std::pair<uint64_t, uint64_t>> pairs;

    for (const auto& yc : ys) {
        if (!seen_y.insert(yc.y).second) continue;
        if (static_cast<int>(out_queries.size()) >= kMaxDivisorQueries) break;

        const std::vector<std::pair<uint64_t, uint64_t>>* pair_ptr = nullptr;
        auto it = cache.find(yc.y);
        if (it != cache.end()) {
            pair_ptr = &it->second;
        } else {
            if (ms_since(t0) >= time_cap_ms) continue;
            int rho_steps = (bit_length_u64(yc.y) <= 48) ? 2048 : 3072;
            factor_u64_bounded(yc.y, factors, rho_steps);
            enumerate_balanced_divisor_pairs(yc.y, factors, pairs, 96);
            ++out_factors_run;
            if (cache.size() >= 4096) cache.clear();
            auto ins = cache.emplace(yc.y, pairs);
            pair_ptr = &ins.first->second;
        }

        if (!pair_ptr || pair_ptr->empty()) continue;
        for (const auto& pr : *pair_ptr) {
            if (static_cast<int>(out_queries.size()) >= kMaxDivisorQueries) break;
            if (pr.first > value_limit || pr.second > value_limit) continue;
            DivisorPairQuery q{};
            q.a = pr.first;
            q.b = pr.second;
            q.k_idx = yc.k1;
            q.k_idx2 = yc.k2;
            q.outer_op = yc.outer_op;
            q.extra_cost = yc.extra_cost;
            out_queries.push_back(q);
        }
    }
}

// ============================================================================
// Build Bank K -> sorted_le1, sorted_le2, exact le2_ht, and Dual-Tier Bloom
// ============================================================================

BankBuildStats GpuBilinearOracle::build_bank(
    const std::vector<uint64_t>& K_sorted_in,
    uint64_t value_limit,
    const std::vector<uint64_t>& prefetch_targets,
    uint8_t window_kind) {
    auto t_start = Clock::now();
    BankBuildStats st{};
    cuda_check(cudaSetDevice(cfg_.device_id), "build_bank cudaSetDevice");

    value_limit_ = value_limit;
    current_window_kind_ = window_kind;
    prefetched_div_queries_.clear();

    h_K_.clear();
    h_K_.reserve(std::min<size_t>(K_sorted_in.size(), kMaxK));
    for (uint64_t v : K_sorted_in) {
        if (v >= 1ULL && v <= value_limit) h_K_.push_back(v);
    }
    std::sort(h_K_.begin(), h_K_.end());
    h_K_.erase(std::unique(h_K_.begin(), h_K_.end()), h_K_.end());
    if (static_cast<int>(h_K_.size()) > kMaxK) {
        std::vector<uint64_t> sub;
        sub.reserve(kMaxK);
        size_t n = h_K_.size();
        for (int i = 0; i < kMaxK; ++i) {
            sub.push_back(h_K_[(static_cast<size_t>(i) * n) / kMaxK]);
        }
        h_K_.swap(sub);
    }

    const int n_k = static_cast<int>(h_K_.size());
    st.k_size = n_k;
    if (n_k == 0) {
        h_D1_.clear();
        h_le2_vals_.clear();
        h_le2_meta_.clear();
        h_le1_vals_.clear();
        h_le1_meta_.clear();
        dev_->n_le2 = 0;
        dev_->n_le1 = 0;
        bloom_tier_ = 0;
        return st;
    }

    // Overlap 1 CPU Shifted Pollard-Rho thread with GPU D2/Bloom build!
    // (Strictly <= 1 helper thread so total CPU threads <= 2 when --gpus 1, and disabled when --gpus >= 2.)
    std::thread pollard_thread;
    std::unordered_map<uint64_t, std::vector<DivisorPairQuery>> async_div_out;
    std::unordered_map<uint64_t, std::vector<std::pair<uint64_t, uint64_t>>> async_cache;
    if (cfg_.enable_kernel6 && cfg_.enable_async_pollard && !prefetch_targets.empty()) {
        std::vector<uint64_t> k_copy = h_K_;
        std::vector<uint64_t> t_copy;
        t_copy.reserve(std::min<size_t>(6, prefetch_targets.size()));
        for (size_t i = 0; i < prefetch_targets.size() && i < 6; ++i) {
            t_copy.push_back(prefetch_targets[i]);
        }
        // Snapshot already-cached keys needed by prefetch_targets to avoid redundant factoring
        pollard_thread = std::thread([this, k_copy = std::move(k_copy), t_copy = std::move(t_copy),
                                      value_limit, &async_div_out, &async_cache]() {
            double per_t_ms = std::max(5.0, 26.0 / static_cast<double>(std::max<size_t>(1, t_copy.size())));
            for (uint64_t tv : t_copy) {
                std::vector<DivisorPairQuery> qs;
                uint32_t frun = 0;
                this->gather_shifted_divisor_queries(tv, k_copy, value_limit, per_t_ms, qs, frun, &async_cache);
                if (!qs.empty()) async_div_out[tv] = std::move(qs);
            }
        });
    }

    // Dual-Mode selection:
    //   |K| <= 64 (Cold-Start / small banks) -> D3_tree U D3_chain Bloom (bloom_tier = 3)
    //   |K| >  64 (Warm-Start K_kept/window) -> Full-D2 Bloom (bloom_tier = 2, 100M+ cost-2 values at >=4GiB!)
    const bool large_k_mode = (n_k > 64);
    const int large_d1_target = (dev_info_.alloc_bloom_mb >= 4096)
        ? std::max(cfg_.max_d1_large_k, 120000)
        : cfg_.max_d1_large_k;
    const int d1_cap = large_k_mode
        ? std::min(large_d1_target, kMaxD1)
        : std::min(cfg_.max_d1_small_k, kMaxD1);

    // 1. CPU D1 build + FastDiv64 tables (using zero-alloc FlatU64Map!)
    auto t_d1 = Clock::now();
    build_d1_cpu(h_K_, value_limit, h_D1_, d1_cap);
    const int n_d1 = static_cast<int>(h_D1_.size());
    st.d1_size = n_d1;

    h_K_map_.reset(static_cast<size_t>(n_k));
    for (int i = 0; i < n_k; ++i) h_K_map_.insert(h_K_[i], static_cast<uint32_t>(i));

    h_D1_map_.reset(static_cast<size_t>(n_d1));
    for (int i = 0; i < n_d1; ++i) h_D1_map_.insert(h_D1_[i].val, static_cast<uint32_t>(i));

    std::vector<FastDiv64> h_K_div(n_k);
    for (int i = 0; i < n_k; ++i) h_K_div[i] = make_fast_div64(h_K_[i], value_limit);

    std::vector<FastDiv64> h_D1_div(n_d1);
    for (int i = 0; i < n_d1; ++i) h_D1_div[i] = make_fast_div64(h_D1_[i].val, value_limit);
    st.cpu_d1_ms = ms_since(t_d1);

    // 2. GPU sorted_le1 + sorted_le2 + exact le2 hash table
    auto t_d2 = Clock::now();
    cuda_check(cudaMemcpy(dev_->d_K, h_K_.data(), n_k * sizeof(uint64_t), cudaMemcpyHostToDevice), "cpy K");
    cuda_check(cudaMemcpy(dev_->d_K_div, h_K_div.data(), n_k * sizeof(FastDiv64), cudaMemcpyHostToDevice), "cpy K_div");
    if (n_d1 > 0) {
        cuda_check(cudaMemcpy(dev_->d_D1, h_D1_.data(), n_d1 * sizeof(D1Entry), cudaMemcpyHostToDevice), "cpy D1");
        cuda_check(cudaMemcpy(dev_->d_D1_div, h_D1_div.data(), n_d1 * sizeof(FastDiv64), cudaMemcpyHostToDevice), "cpy D1_div");
    }

    uint32_t init_raw_cnt = static_cast<uint32_t>(n_k + n_d1);
    cuda_check(cudaMemcpy(dev_->d_raw_count, &init_raw_cnt, sizeof(uint32_t), cudaMemcpyHostToDevice), "init raw_cnt");

    constexpr int kBlock = 256;
    k_seed_le1_raw<<<(init_raw_cnt + kBlock - 1) / kBlock, kBlock>>>(
        dev_->d_K, n_k, dev_->d_D1, n_d1, dev_->d_raw_vals, dev_->d_raw_meta);

    // Choose clean d1_stride so raw D2 staging stays <= ~2.5M across ALL scales!
    if (n_d1 > 0) {
        int d1_stride = 1;
        while (d1_stride < n_d1) {
            uint64_t m_d1 = static_cast<uint64_t>((n_d1 + d1_stride - 1) / d1_stride);
            if (m_d1 * static_cast<uint64_t>(n_k) * 4ULL <= 2400000ULL) break;
            ++d1_stride;
        }
        int m_d1 = (n_d1 + d1_stride - 1) / d1_stride;
        uint64_t d2_threads = static_cast<uint64_t>(m_d1) * static_cast<uint64_t>(n_k);
        int d2_blocks = static_cast<int>((d2_threads + kBlock - 1) / kBlock);
        k_gen_d2_raw<<<d2_blocks, kBlock>>>(
            dev_->d_K, dev_->d_K_div, n_k, dev_->d_D1, n_d1, d1_stride, 1, value_limit,
            dev_->d_raw_vals, dev_->d_raw_meta, dev_->d_raw_count);
    }

    uint32_t raw_cnt = 0;
    cuda_check(cudaMemcpy(&raw_cnt, dev_->d_raw_count, sizeof(uint32_t), cudaMemcpyDeviceToHost), "get raw_cnt");
    if (raw_cnt > kMaxRawD2) raw_cnt = kMaxRawD2;

    thrust::device_ptr<uint64_t> p_rvals(dev_->d_raw_vals);
    thrust::device_ptr<uint32_t> p_rmeta(dev_->d_raw_meta);
    thrust::sort_by_key(p_rvals, p_rvals + raw_cnt, p_rmeta);

    int r_blocks = static_cast<int>((raw_cnt + kBlock - 1) / kBlock);
    k_mark_unique_runs<<<r_blocks, kBlock>>>(dev_->d_raw_vals, raw_cnt, dev_->d_flags);

    thrust::device_ptr<uint32_t> p_flags(dev_->d_flags);
    thrust::device_ptr<uint32_t> p_scan(dev_->d_scan);
    thrust::exclusive_scan(p_flags, p_flags + raw_cnt, p_scan);

    uint32_t last_flag = 0, last_scan = 0;
    cuda_check(cudaMemcpy(&last_flag, dev_->d_flags + (raw_cnt - 1), sizeof(uint32_t), cudaMemcpyDeviceToHost), "last_flag");
    cuda_check(cudaMemcpy(&last_scan, dev_->d_scan + (raw_cnt - 1), sizeof(uint32_t), cudaMemcpyDeviceToHost), "last_scan");
    uint32_t n_uniq = last_scan + last_flag;

    k_compact_min_tier<<<r_blocks, kBlock>>>(
        dev_->d_raw_vals, dev_->d_raw_meta, dev_->d_flags, dev_->d_scan, raw_cnt,
        dev_->d_uniq_vals, dev_->d_uniq_meta);

    uint32_t n_le2 = n_uniq;
    uint32_t max_le2_u = static_cast<uint32_t>(std::max(16384, cfg_.max_le2));
    if (n_uniq <= max_le2_u) {
        cuda_check(cudaMemcpy(dev_->d_le2_vals, dev_->d_uniq_vals, n_uniq * sizeof(uint64_t), cudaMemcpyDeviceToDevice), "d2d le2_vals");
        cuda_check(cudaMemcpy(dev_->d_le2_meta, dev_->d_uniq_meta, n_uniq * sizeof(uint32_t), cudaMemcpyDeviceToDevice), "d2d le2_meta");
    } else {
        uint32_t n_le1_est = static_cast<uint32_t>(n_k + n_d1);
        uint32_t keep_d2 = (max_le2_u > n_le1_est) ? (max_le2_u - n_le1_est) : 1024U;
        uint32_t total_d2_est = (n_uniq > n_le1_est) ? (n_uniq - n_le1_est) : 1U;
        int u_blocks = static_cast<int>((n_uniq + kBlock - 1) / kBlock);
        k_mark_subsample<<<u_blocks, kBlock>>>(dev_->d_uniq_meta, n_uniq, keep_d2, total_d2_est, dev_->d_flags);
        thrust::exclusive_scan(p_flags, p_flags + n_uniq, p_scan);
        cuda_check(cudaMemcpy(&last_flag, dev_->d_flags + (n_uniq - 1), sizeof(uint32_t), cudaMemcpyDeviceToHost), "sub_flag");
        cuda_check(cudaMemcpy(&last_scan, dev_->d_scan + (n_uniq - 1), sizeof(uint32_t), cudaMemcpyDeviceToHost), "sub_scan");
        n_le2 = std::min(max_le2_u, last_scan + last_flag);
        k_scatter_kept<<<u_blocks, kBlock>>>(
            dev_->d_uniq_vals, dev_->d_uniq_meta, dev_->d_flags, dev_->d_scan,
            n_uniq, max_le2_u, dev_->d_le2_vals, dev_->d_le2_meta);
    }

    dev_->n_le2 = static_cast<int>(n_le2);
    st.le2_size = dev_->n_le2;

    // Build exact le2 hash table + sorted_le1 (K U D1 in strict ascending order!)
    cuda_check(cudaMemset(dev_->d_ht_keys, 0, dev_->ht_cap * sizeof(uint64_t)), "memset ht_keys");
    int l_blocks = static_cast<int>((n_le2 + kBlock - 1) / kBlock);
    k_build_le2_ht<<<l_blocks, kBlock>>>(dev_->d_le2_vals, dev_->n_le2, dev_->d_ht_keys, dev_->d_ht_idx, dev_->ht_mask);

    k_mark_le1<<<l_blocks, kBlock>>>(dev_->d_le2_meta, dev_->n_le2, dev_->d_flags);
    thrust::exclusive_scan(p_flags, p_flags + n_le2, p_scan);
    cuda_check(cudaMemcpy(&last_flag, dev_->d_flags + (n_le2 - 1), sizeof(uint32_t), cudaMemcpyDeviceToHost), "le1_flag");
    cuda_check(cudaMemcpy(&last_scan, dev_->d_scan + (n_le2 - 1), sizeof(uint32_t), cudaMemcpyDeviceToHost), "le1_scan");
    dev_->n_le1 = static_cast<int>(last_scan + last_flag);
    k_scatter_le1_sorted<<<l_blocks, kBlock>>>(
        dev_->d_le2_vals, dev_->d_le2_meta, dev_->d_flags, dev_->d_scan, dev_->n_le2,
        dev_->d_le1_vals, dev_->d_le1_meta);

    // Build compact L2-resident le1_ht + FastDiv64 tables for le1 & le2 on GPU (<0.1 ms)
    if (dev_->n_le1 > 0) {
        size_t req_le1_cap = next_pow2_sz(std::max<size_t>(2048, static_cast<size_t>(dev_->n_le1) * 2));
        if (req_le1_cap > dev_->le1_ht_max_cap) req_le1_cap = dev_->le1_ht_max_cap;
        dev_->le1_ht_cap = static_cast<uint32_t>(req_le1_cap);
        dev_->le1_ht_mask = dev_->le1_ht_cap - 1U;
        cuda_check(cudaMemset(dev_->d_le1_ht_keys, 0, dev_->le1_ht_cap * sizeof(uint64_t)), "memset le1_ht");
        int le1_blks = (dev_->n_le1 + kBlock - 1) / kBlock;
        k_build_le1_ht<<<le1_blks, kBlock>>>(
            dev_->d_le1_vals, dev_->d_le1_meta, dev_->n_le1,
            dev_->d_le1_ht_keys, dev_->d_le1_ht_meta, dev_->le1_ht_mask);
        k_build_fastdiv_table<<<le1_blks, kBlock>>>(
            dev_->d_le1_vals, dev_->n_le1, value_limit, dev_->d_le1_div);
    }
    if (dev_->n_le2 > 0) {
        k_build_fastdiv_table<<<l_blocks, kBlock>>>(
            dev_->d_le2_vals, dev_->n_le2, value_limit, dev_->d_le2_div);
    }

    h_le2_vals_.resize(n_le2);
    h_le2_meta_.resize(n_le2);
    cuda_check(cudaMemcpy(h_le2_vals_.data(), dev_->d_le2_vals, n_le2 * sizeof(uint64_t), cudaMemcpyDeviceToHost), "d2h le2_vals");
    cuda_check(cudaMemcpy(h_le2_meta_.data(), dev_->d_le2_meta, n_le2 * sizeof(uint32_t), cudaMemcpyDeviceToHost), "d2h le2_meta");
    h_le1_vals_.resize(dev_->n_le1);
    h_le1_meta_.resize(dev_->n_le1);
    if (dev_->n_le1 > 0) {
        cuda_check(cudaMemcpy(h_le1_vals_.data(), dev_->d_le1_vals, dev_->n_le1 * sizeof(uint64_t), cudaMemcpyDeviceToHost), "d2h le1_vals");
        cuda_check(cudaMemcpy(h_le1_meta_.data(), dev_->d_le1_meta, dev_->n_le1 * sizeof(uint32_t), cudaMemcpyDeviceToHost), "d2h le1_meta");
    }
    st.gpu_d2_sort_ms = ms_since(t_d2);

    // 3. Build 128-bit Blocked Bloom Filter (Dual-Tier, k=8 bits, Lemire exact 64-bit addressing!)
    // At 0.65 items/block with k=8 bits in 128-bit block: p=0.0398, FPR=p^8=6.3e-12 (<1e-10)
    // and 9 GiB Bloom holds ~392M inserts -> 100% un-subsampled D3_tree + D3_chain on |K_local|<=60!
    auto t_bloom = Clock::now();
    bloom_tier_ = 0;
    if (cfg_.enable_d3_bloom && dev_->d_bloom != nullptr) {
        cuda_check(cudaMemset(dev_->d_bloom, 0, dev_->bloom_bytes), "memset bloom");
        const uint64_t max_bloom_inserts = static_cast<uint64_t>(static_cast<double>(dev_->bloom_blocks) * 0.65);
        unsigned long long zero_ull = 0ULL;
        int blocks_b = std::min(4096, std::max(128, dev_info_.sm_count * 16));

        if (large_k_mode) {
            // Large-K Mode (|K| > 64): Full D2 = D1 op K Bloom (cost 2, up to 60M+ values!)
            bloom_tier_ = 2;
            cuda_check(cudaMemcpy(dev_->d_insert_cnt, &zero_ull, sizeof(unsigned long long), cudaMemcpyHostToDevice), "zero d2ins");
            if (n_d1 > 0) {
                int d1_stride = 1;
                while (d1_stride < n_d1) {
                    uint64_t m = static_cast<uint64_t>((n_d1 + d1_stride - 1) / d1_stride);
                    if (m * static_cast<uint64_t>(n_k) * 3ULL <= max_bloom_inserts) break;
                    ++d1_stride;
                }
                k_bloom_d2_full<<<blocks_b, kBlock>>>(
                    dev_->d_D1, n_d1, d1_stride, dev_->d_K, dev_->d_K_div, n_k, value_limit,
                    dev_->d_bloom, dev_->bloom_block_mask, dev_->d_insert_cnt);
                unsigned long long d2_ins = 0ULL;
                cuda_check(cudaMemcpy(&d2_ins, dev_->d_insert_cnt, sizeof(unsigned long long), cudaMemcpyDeviceToHost), "get d2ins");
                st.d2_bloom_inserted = static_cast<uint64_t>(d2_ins);
            }
        } else {
            // Small-K Mode (|K| <= 64): D3_tree (D1 op D1) U D3_chain (D2 op K) Bloom (cost 3!)
            bloom_tier_ = 3;
            const uint64_t tree_budget = cfg_.enable_d3_chain ? (max_bloom_inserts * 50ULL / 100ULL) : max_bloom_inserts;

            cuda_check(cudaMemcpy(dev_->d_insert_cnt, &zero_ull, sizeof(unsigned long long), cudaMemcpyHostToDevice), "zero ins1");
            if (n_d1 > 0) {
                int d1_stride = 1;
                while (d1_stride < n_d1) {
                    uint64_t m = static_cast<uint64_t>((n_d1 + d1_stride - 1) / d1_stride);
                    if ((m * (m + 1ULL) / 2ULL) * 3ULL <= tree_budget) break;
                    ++d1_stride;
                }
                k_bloom_d3_tree<<<blocks_b, kBlock>>>(
                    dev_->d_D1, n_d1, d1_stride, value_limit,
                    dev_->d_bloom, dev_->bloom_block_mask, dev_->d_insert_cnt);
                unsigned long long tree_ins = 0ULL;
                cuda_check(cudaMemcpy(&tree_ins, dev_->d_insert_cnt, sizeof(unsigned long long), cudaMemcpyDeviceToHost), "get tree_ins");
                st.d3_tree_inserted = static_cast<uint64_t>(tree_ins);
            }

            // Reallocate any unused D3_tree Bloom budget to D3_chain for zero-striding coverage
            const uint64_t chain_budget = (cfg_.enable_d3_chain && max_bloom_inserts > st.d3_tree_inserted)
                ? (max_bloom_inserts - st.d3_tree_inserted)
                : 0ULL;
            if (cfg_.enable_d3_chain && dev_->n_le2 > 0 && chain_budget > 0ULL) {
                cuda_check(cudaMemcpy(dev_->d_insert_cnt, &zero_ull, sizeof(unsigned long long), cudaMemcpyHostToDevice), "zero ins2");
                int le2_stride = 1;
                while (le2_stride < dev_->n_le2) {
                    uint64_t m = static_cast<uint64_t>((dev_->n_le2 + le2_stride - 1) / le2_stride);
                    if (m * static_cast<uint64_t>(n_k) * 3ULL <= chain_budget) break;
                    ++le2_stride;
                }
                k_bloom_d3_chain<<<blocks_b, kBlock>>>(
                    dev_->d_le2_vals, dev_->d_le2_meta, dev_->n_le2, le2_stride,
                    dev_->d_K, dev_->d_K_div, n_k, value_limit,
                    dev_->d_bloom, dev_->bloom_block_mask, dev_->d_insert_cnt);
                unsigned long long chain_ins = 0ULL;
                cuda_check(cudaMemcpy(&chain_ins, dev_->d_insert_cnt, sizeof(unsigned long long), cudaMemcpyDeviceToHost), "get chain_ins");
                st.d3_chain_inserted = static_cast<uint64_t>(chain_ins);
            }
        }
        cuda_check(cudaDeviceSynchronize(), "sync bloom build");
    }
    if (pollard_thread.joinable()) {
        pollard_thread.join();
        for (auto& kv : async_cache) {
            if (pollard_cache_.size() >= 4096) pollard_cache_.clear();
            pollard_cache_.emplace(kv.first, std::move(kv.second));
        }
        prefetched_div_queries_ = std::move(async_div_out);
    }

    st.bloom_tier = bloom_tier_;
    st.gpu_d3_bloom_ms = ms_since(t_bloom);
    st.total_ms = ms_since(t_start);
    return st;
}

// ============================================================================
// Exact Fast Witness Reconstruction & Shared-D1 Deduplication on CPU
// ============================================================================

bool GpuBilinearOracle::reconstruct_le2_meta(
    uint32_t meta,
    uint64_t& out_val,
    std::vector<uint64_t>& append_new_vals) const {
    if (meta == kMetaNone) return false;
    uint32_t tier = meta_tier(meta);
    uint32_t op_dir = meta_op_dir(meta);
    uint32_t ki = meta_k_idx(meta);
    uint32_t di = meta_d1_idx(meta);

    if (tier == 0U) {
        if (ki >= h_K_.size()) return false;
        out_val = h_K_[ki];
        return true;
    }
    if (tier == 1U) {
        if (di >= h_D1_.size()) return false;
        const auto& e = h_D1_[di];
        if (e.ka >= h_K_.size() || e.kb >= h_K_.size()) return false;
        uint64_t v = 0ULL;
        if (!eval_op_u64(static_cast<OpCode>(e.op), h_K_[e.ka], h_K_[e.kb], value_limit_, v)) return false;
        if (v != e.val) return false;
        append_new_vals.push_back(v);
        out_val = v;
        return true;
    }
    if (tier == 2U) {
        if (di >= h_D1_.size()) return false;
        const auto& e = h_D1_[di];
        if (e.ka >= h_K_.size() || e.kb >= h_K_.size()) return false;
        uint64_t u = 0ULL;
        if (!eval_op_u64(static_cast<OpCode>(e.op), h_K_[e.ka], h_K_[e.kb], value_limit_, u)) return false;
        if (u != e.val) return false;
        append_new_vals.push_back(u);

        uint64_t v = 0ULL;
        bool ok = false;
        switch (static_cast<D2OpDir>(op_dir)) {
            case D2_U_ADD_K: if (ki < h_K_.size()) ok = eval_op_u64(OP_ADD, u, h_K_[ki], value_limit_, v); break;
            case D2_U_SUB_K: if (ki < h_K_.size()) ok = eval_op_u64(OP_SUB, u, h_K_[ki], value_limit_, v); break;
            case D2_K_SUB_U: if (ki < h_K_.size()) ok = eval_op_u64(OP_SUB, h_K_[ki], u, value_limit_, v); break;
            case D2_U_MUL_K: if (ki < h_K_.size()) ok = eval_op_u64(OP_MUL, u, h_K_[ki], value_limit_, v); break;
            case D2_U_DIV_K: if (ki < h_K_.size()) ok = eval_op_u64(OP_DIV, u, h_K_[ki], value_limit_, v); break;
            case D2_K_DIV_U: if (ki < h_K_.size()) ok = eval_op_u64(OP_DIV, h_K_[ki], u, value_limit_, v); break;
            case D2_U_DBL:   ok = eval_op_u64(OP_ADD, u, u, value_limit_, v); break;
            case D2_U_SQ:    ok = eval_op_u64(OP_MUL, u, u, value_limit_, v); break;
            default: ok = false; break;
        }
        if (!ok) return false;
        append_new_vals.push_back(v);
        out_val = v;
        return true;
    }
    return false;
}

bool GpuBilinearOracle::verify_bloom_value_cpu(
    uint64_t R,
    const uint32_t* pref_d1,
    int n_pref,
    std::vector<uint64_t>& out_seq,
    uint8_t& out_resolved_rsrc,
    int& out_nominal_add) const {
    if (R == 0ULL || R > value_limit_) return false;

    // Fast exact lookup in sorted h_le2_vals_ first
    auto find_le2_meta = [&](uint64_t v) -> uint32_t {
        auto it = std::lower_bound(h_le2_vals_.begin(), h_le2_vals_.end(), v);
        if (it != h_le2_vals_.end() && *it == v) {
            return h_le2_meta_[static_cast<size_t>(it - h_le2_vals_.begin())];
        }
        return kMetaNone;
    };

    uint32_t direct_m = find_le2_meta(R);
    if (direct_m != kMetaNone) {
        uint64_t rv = 0ULL;
        if (!reconstruct_le2_meta(direct_m, rv, out_seq)) return false;
        out_resolved_rsrc = 1;
        out_nominal_add = static_cast<int>(meta_tier(direct_m));
        return true;
    }

    auto has_pref_d1 = [&](uint32_t d1i) -> bool {
        for (int i = 0; i < n_pref; ++i) {
            if (pref_d1[i] == d1i) return true;
        }
        return false;
    };

    if (bloom_tier_ == 2) {
        // Verify R = u op k (u in D1, k in K) or 2*u or u^2 via FlatU64Map (~3 us!)
        int best_extra = 99;
        uint64_t best_u = 0ULL;

        auto check_u = [&](uint64_t u_cand, OpCode op, uint64_t other, bool u_first) {
            uint32_t u_idx = 0U;
            if (!h_D1_map_.find(u_cand, u_idx)) return;
            uint64_t chk = 0ULL;
            if (!eval_op_u64(op, u_first ? u_cand : other, u_first ? other : u_cand, value_limit_, chk)) return;
            if (chk != R) return;
            int extra = has_pref_d1(u_idx) ? 1 : 2;
            if (extra < best_extra) {
                best_extra = extra;
                best_u = u_cand;
            }
        };

        if ((R & 1ULL) == 0ULL) check_u(R >> 1, OP_ADD, R >> 1, true);
        uint64_t sq = isqrt64(R);
        if (sq >= 2ULL && sq * sq == R) check_u(sq, OP_MUL, sq, true);

        for (size_t ki = 0; ki < h_K_.size(); ++ki) {
            uint64_t k = h_K_[ki];
            if (R > k) check_u(R - k, OP_ADD, k, true);
            if (R <= value_limit_ - k) check_u(R + k, OP_SUB, k, true);
            if (k > R) check_u(k - R, OP_SUB, k, false);
            if (k >= 2ULL && (R % k) == 0ULL) check_u(R / k, OP_MUL, k, true);
            uint64_t rk = 0ULL;
            if (k >= 2ULL && mul_le_limit(R, k, value_limit_, rk)) check_u(rk, OP_DIV, k, true);
            if (R >= 2ULL && k > R && (k % R) == 0ULL) check_u(k / R, OP_DIV, k, false);
            if (best_extra <= 1) break;
        }

        if (best_u == 0ULL) return false;
        out_resolved_rsrc = 4;  // D2_bloom
        out_nominal_add = 2;
        out_seq.push_back(best_u);
        out_seq.push_back(R);
        return true;
    }

    if (bloom_tier_ != 3) return false;

    // bloom_tier_ == 3: verify R via D3_chain (D2 op K) and D3_tree (D1 op D1)
    int best_extra = 99;
    uint8_t best_src = 0;
    std::vector<uint64_t> best_r_seq;

    for (size_t ki = 0; ki < h_K_.size(); ++ki) {
        uint64_t k = h_K_[ki];
        auto test_d2 = [&](uint64_t d2_cand, OpCode op, bool d2_first) {
            if (d2_cand == 0ULL || d2_cand > value_limit_) return;
            uint32_t dm = find_le2_meta(d2_cand);
            if (dm == kMetaNone) return;
            uint64_t chk = 0ULL;
            if (!eval_op_u64(op, d2_first ? d2_cand : k, d2_first ? k : d2_cand, value_limit_, chk)) return;
            if (chk != R) return;
            int t = static_cast<int>(meta_tier(dm));
            int extra = t + 1;
            if (t >= 1 && has_pref_d1(meta_d1_idx(dm))) --extra;
            if (extra < best_extra) {
                std::vector<uint64_t> tmp;
                uint64_t dv = 0ULL;
                if (reconstruct_le2_meta(dm, dv, tmp) && dv == d2_cand) {
                    tmp.push_back(R);
                    best_extra = extra;
                    best_src = 3;
                    best_r_seq = std::move(tmp);
                }
            }
        };

        if (R > k) test_d2(R - k, OP_ADD, true);
        if (R <= value_limit_ - k) test_d2(R + k, OP_SUB, true);
        if (k > R) test_d2(k - R, OP_SUB, false);
        if (k >= 2ULL && (R % k) == 0ULL) test_d2(R / k, OP_MUL, true);
        uint64_t rk = 0ULL;
        if (k >= 2ULL && mul_le_limit(R, k, value_limit_, rk)) test_d2(rk, OP_DIV, true);
        if (R >= 2ULL && k > R && (k % R) == 0ULL) test_d2(k / R, OP_DIV, false);
        if (best_extra <= 2) break;
    }

    auto test_u_d1 = [&](uint32_t ui) {
        if (ui >= h_D1_.size()) return;
        uint64_t u = h_D1_[ui].val;
        bool u_shared = has_pref_d1(ui);
        auto try_v = [&](uint64_t v, OpCode op, bool u_first) {
            uint32_t vi = 0U;
            if (!h_D1_map_.find(v, vi)) return;
            uint64_t chk = 0ULL;
            if (!eval_op_u64(op, u_first ? u : v, u_first ? v : u, value_limit_, chk)) return;
            if (chk != R) return;
            int extra = 3 - (u_shared ? 1 : 0) - ((vi != ui && has_pref_d1(vi)) ? 1 : 0) - ((vi == ui) ? 1 : 0);
            if (extra < best_extra) {
                best_extra = extra;
                best_src = 2;
                best_r_seq.clear();
                best_r_seq.push_back(u);
                if (vi != ui) best_r_seq.push_back(v);
                best_r_seq.push_back(R);
            }
        };
        if (R > u) try_v(R - u, OP_ADD, true);
        if (R <= value_limit_ - u) try_v(R + u, OP_SUB, false);
        if (u > R) try_v(u - R, OP_SUB, true);
        if (u >= 2ULL && (R % u) == 0ULL) try_v(R / u, OP_MUL, true);
        uint64_t ru = 0ULL;
        if (u >= 2ULL && mul_le_limit(R, u, value_limit_, ru)) try_v(ru, OP_DIV, false);
        if (R >= 2ULL && u > R && (u % R) == 0ULL) try_v(u / R, OP_DIV, true);
    };

    for (int i = 0; i < n_pref; ++i) test_u_d1(pref_d1[i]);
    if (best_extra > 2) {
        for (uint32_t ui = 0; ui < static_cast<uint32_t>(h_D1_.size()); ++ui) {
            test_u_d1(ui);
            if (best_extra <= 2) break;
            if (best_extra <= 3 && n_pref == 0) break;
        }
    }

    if (best_src == 0) return false;
    out_resolved_rsrc = best_src;
    out_nominal_add = 3;
    for (uint64_t v : best_r_seq) out_seq.push_back(v);
    return true;
}

bool GpuBilinearOracle::reconstruct_and_verify_hit(
    const RawBilinearHit& hit,
    uint64_t target,
    int max_cost_budget,
    VerifiedBilinearCandidate& out_cand,
    bool& was_bloom_fp) const {
    was_bloom_fp = false;

    uint32_t pref_d1[6] = {0xFFFFFFFFU, 0xFFFFFFFFU, 0xFFFFFFFFU, 0xFFFFFFFFU, 0xFFFFFFFFU, 0xFFFFFFFFU};
    int n_pref = 0;
    auto add_pref = [&](uint32_t d1i) {
        if (n_pref >= 6 || d1i == 0xFFFFFFFFU) return;
        for (int i = 0; i < n_pref; ++i) if (pref_d1[i] == d1i) return;
        pref_d1[n_pref++] = d1i;
    };

    uint64_t Tp = target;
    if (hit.outer_op == OUTER_D1_PEEL) {
        if (hit.k_outer_idx >= h_d1_peels_.size()) return false;
        const D1PeelGoal& pg = h_d1_peels_[hit.k_outer_idx];
        Tp = pg.Q;
        if (Tp == 0ULL || Tp > value_limit_) return false;
        if (pg.m_meta != kMetaNone && meta_tier(pg.m_meta) >= 1U) add_pref(meta_d1_idx(pg.m_meta));
        if (pg.r_meta != kMetaNone && meta_tier(pg.r_meta) >= 1U) add_pref(meta_d1_idx(pg.r_meta));
    } else if (hit.outer_op == OUTER_EXACT_DIV_GOAL) {
        if (hit.k_outer_idx >= h_exact_div_goals_.size()) return false;
        const ExactDivGoal& eg = h_exact_div_goals_[hit.k_outer_idx];
        Tp = eg.T_scaled;
        if (Tp == 0ULL || Tp > value_limit_) return false;
        if (eg.b_meta != kMetaNone && meta_tier(eg.b_meta) >= 1U) add_pref(meta_d1_idx(eg.b_meta));
    } else if (hit.outer_op != OUTER_NONE) {
        if (hit.k_outer_idx >= h_K_.size()) return false;
        uint64_t ko = h_K_[hit.k_outer_idx];
        switch (static_cast<OuterOp>(hit.outer_op)) {
            case OUTER_DIV_K: if (!mul_le_limit(target, ko, value_limit_, Tp)) return false; break;
            case OUTER_SUB_K: if (target > value_limit_ - ko) return false; Tp = target + ko; break;
            case OUTER_ADD_K: if (target <= ko) return false; Tp = target - ko; break;
            case OUTER_K_SUB: if (ko <= target) return false; Tp = ko - target; break;
            case OUTER_MUL_K2_ADD_K1: {
                if (hit.k_outer_idx2 >= h_K_.size()) return false;
                uint64_t k2 = h_K_[hit.k_outer_idx2];
                if (target <= ko || k2 < 2ULL || ((target - ko) % k2) != 0ULL) return false;
                Tp = (target - ko) / k2;
                break;
            }
            case OUTER_MUL_K2_SUB_K1: {
                if (hit.k_outer_idx2 >= h_K_.size()) return false;
                uint64_t k2 = h_K_[hit.k_outer_idx2];
                if (target > value_limit_ - ko || k2 < 2ULL || ((target + ko) % k2) != 0ULL) return false;
                Tp = (target + ko) / k2;
                break;
            }
            case OUTER_K1_SUB_MUL_K2: {
                if (hit.k_outer_idx2 >= h_K_.size()) return false;
                uint64_t k2 = h_K_[hit.k_outer_idx2];
                if (ko <= target || k2 < 2ULL || ((ko - target) % k2) != 0ULL) return false;
                Tp = (ko - target) / k2;
                break;
            }
            default: return false;
        }
        if (Tp == 0ULL || Tp > value_limit_) return false;
    }

    if (hit.a_meta != kMetaNone && meta_tier(hit.a_meta) >= 1U) add_pref(meta_d1_idx(hit.a_meta));
    if (hit.b_meta != kMetaNone && meta_tier(hit.b_meta) >= 1U) add_pref(meta_d1_idx(hit.b_meta));
    if (hit.r_meta != kMetaNone && meta_tier(hit.r_meta) >= 1U) add_pref(meta_d1_idx(hit.r_meta));

    std::vector<uint64_t> seq;
    seq.reserve(14);

    uint8_t resolved_r_src = hit.r_src;
    uint64_t r_val_checked = hit.r_val;
    int nominal_ops = 0;

    auto emit_r = [&]() -> bool {
        if (hit.r_src == RSRC_ZERO) {
            r_val_checked = 0ULL;
            return true;
        }
        if (hit.r_src == RSRC_LE2) {
            uint64_t rv = 0ULL;
            if (!reconstruct_le2_meta(hit.r_meta, rv, seq)) return false;
            if (rv != hit.r_val) return false;
            resolved_r_src = 1;
            nominal_ops += static_cast<int>(meta_tier(hit.r_meta));
            return true;
        }
        uint8_t rs = 0;
        int nom_add = 0;
        if (!verify_bloom_value_cpu(hit.r_val, pref_d1, n_pref, seq, rs, nom_add)) {
            was_bloom_fp = true;
            return false;
        }
        resolved_r_src = rs;
        nominal_ops += nom_add;
        return true;
    };

    // Normalize inner shape for KERN_EXACT_DIV_SCALE and v4 K8/K9
    uint8_t inner_shape = hit.kernel_id;
    if (hit.kernel_id == KERN_EXACT_DIV_SCALE) {
        if (hit.k_outer_idx2 == EDIV_SUB_DIRECT) inner_shape = KERN_DIRECT;
        else if (hit.k_outer_idx2 == EDIV_SUB_QM) inner_shape = KERN_D3_D2_D1;
        else inner_shape = KERN_BILINEAR;
    } else if (hit.kernel_id == KERN_D2_ADD_D2_D1) {
        inner_shape = KERN_DIRECT;
    }

    if (inner_shape == KERN_DIRECT || inner_shape == KERN_D2_ADD_D2) {
        if (hit.b_meta == kMetaNone && hit.a_meta == kMetaNone) {
            if (!emit_r()) return false;
            if (r_val_checked != Tp) return false;
        } else if (hit.b_meta == kMetaNone && hit.a_meta != kMetaNone) {
            uint64_t kv = 0ULL;
            if (!reconstruct_le2_meta(hit.a_meta, kv, seq)) return false;
            if (!emit_r()) return false;
            uint64_t chk = 0ULL;
            if (!eval_op_u64(OP_MUL, r_val_checked, kv, value_limit_, chk) || chk != Tp) return false;
            seq.push_back(Tp);
            nominal_ops += 1;
        } else {
            uint64_t B = 0ULL;
            if (!reconstruct_le2_meta(hit.b_meta, B, seq)) return false;
            nominal_ops += static_cast<int>(meta_tier(hit.b_meta));
            if (!emit_r()) return false;
            uint64_t chk = 0ULL;
            bool ok = (hit.dir_flag == 0)
                ? eval_op_u64(static_cast<OpCode>(hit.combine_op), B, r_val_checked, value_limit_, chk)
                : eval_op_u64(static_cast<OpCode>(hit.combine_op), r_val_checked, B, value_limit_, chk);
            if (!ok || chk != Tp) return false;
            seq.push_back(Tp);
            nominal_ops += 1;
        }
    } else if (inner_shape == KERN_EXACT_DIV) {
        uint64_t C = 0ULL, D = 0ULL;
        if (!reconstruct_le2_meta(hit.a_meta, C, seq)) return false;
        if (!reconstruct_le2_meta(hit.b_meta, D, seq)) return false;
        nominal_ops += static_cast<int>(meta_tier(hit.a_meta)) + static_cast<int>(meta_tier(hit.b_meta));
        if (!emit_r()) return false;
        uint64_t P = 0ULL;
        if (!eval_op_u64(OP_MUL, r_val_checked, C, value_limit_, P)) return false;
        seq.push_back(P);
        nominal_ops += 1;
        uint64_t chk = 0ULL;
        bool ok = (hit.dir_flag == 0)
            ? eval_op_u64(static_cast<OpCode>(hit.combine_op), P, D, value_limit_, chk)
            : eval_op_u64(static_cast<OpCode>(hit.combine_op), D, P, value_limit_, chk);
        if (!ok || chk != Tp) return false;
        seq.push_back(Tp);
        nominal_ops += 1;
    } else if (inner_shape == KERN_D2_MULT || inner_shape == KERN_D3_D2_D1) {
        // T = Q * M +- R: a_meta=M (exact), p_val=Q (b_meta or Bloom), r_val=R (0, r_meta, or Bloom)
        uint64_t M = 0ULL;
        if (!reconstruct_le2_meta(hit.a_meta, M, seq)) return false;
        nominal_ops += static_cast<int>(meta_tier(hit.a_meta));

        uint64_t Q = hit.p_val;
        resolved_r_src = 1;
        if (hit.b_meta != kMetaNone) {
            uint64_t q_chk = 0ULL;
            if (!reconstruct_le2_meta(hit.b_meta, q_chk, seq) || q_chk != Q) return false;
            nominal_ops += static_cast<int>(meta_tier(hit.b_meta));
        } else {
            size_t prev_sz = seq.size();
            uint8_t qs = 0;
            int nom_add = 0;
            if (!verify_bloom_value_cpu(Q, pref_d1, n_pref, seq, qs, nom_add)) {
                was_bloom_fp = true;
                return false;
            }
            resolved_r_src = qs;
            nominal_ops += nom_add;
            // Record any D1 intermediate from Q to boost shared-D1 reuse for R!
            if (seq.size() > prev_sz) {
                uint32_t d1_q = 0U;
                if (h_D1_map_.find(seq[prev_sz], d1_q)) add_pref(d1_q);
            }
        }

        uint64_t P = 0ULL;
        if (!eval_op_u64(OP_MUL, Q, M, value_limit_, P)) return false;
        seq.push_back(P);
        nominal_ops += 1;

        if (hit.r_val == 0ULL) {
            if (P != Tp) return false;
            if (hit.b_meta != kMetaNone) resolved_r_src = 0;
        } else {
            if (hit.r_meta != kMetaNone) {
                uint64_t rv = 0ULL;
                if (!reconstruct_le2_meta(hit.r_meta, rv, seq) || rv != hit.r_val) return false;
                nominal_ops += static_cast<int>(meta_tier(hit.r_meta));
            } else {
                uint8_t rs = 0;
                int nom_add = 0;
                if (!verify_bloom_value_cpu(hit.r_val, pref_d1, n_pref, seq, rs, nom_add)) {
                    was_bloom_fp = true;
                    return false;
                }
                if (rs > resolved_r_src) resolved_r_src = rs;
                nominal_ops += nom_add;
            }
            uint64_t chk = 0ULL;
            bool ok = (hit.dir_flag == 0)
                ? eval_op_u64(static_cast<OpCode>(hit.combine_op), P, hit.r_val, value_limit_, chk)
                : eval_op_u64(static_cast<OpCode>(hit.combine_op), hit.r_val, P, value_limit_, chk);
            if (!ok || chk != Tp) {
                return false;
            }
            seq.push_back(Tp);
            nominal_ops += 1;
        }
    } else if (inner_shape == KERN_POLLARD_RHO) {
        // Tp = a * b: p_val=a (a_meta or Bloom), r_val=b (r_meta or Bloom)
        uint64_t a = hit.p_val;
        uint64_t b = hit.r_val;
        resolved_r_src = 1;
        if (hit.a_meta != kMetaNone) {
            uint64_t ac = 0ULL;
            if (!reconstruct_le2_meta(hit.a_meta, ac, seq) || ac != a) return false;
            nominal_ops += static_cast<int>(meta_tier(hit.a_meta));
        } else {
            size_t prev_sz = seq.size();
            uint8_t as = 0;
            int nom_add = 0;
            if (!verify_bloom_value_cpu(a, pref_d1, n_pref, seq, as, nom_add)) {
                was_bloom_fp = true;
                return false;
            }
            resolved_r_src = as;
            nominal_ops += nom_add;
            if (seq.size() > prev_sz) {
                uint32_t d1_a = 0U;
                if (h_D1_map_.find(seq[prev_sz], d1_a)) add_pref(d1_a);
            }
        }
        if (b != a) {
            if (hit.r_meta != kMetaNone) {
                uint64_t bc = 0ULL;
                if (!reconstruct_le2_meta(hit.r_meta, bc, seq) || bc != b) return false;
                nominal_ops += static_cast<int>(meta_tier(hit.r_meta));
            } else {
                uint8_t bs = 0;
                int nom_add = 0;
                if (!verify_bloom_value_cpu(b, pref_d1, n_pref, seq, bs, nom_add)) {
                    was_bloom_fp = true;
                    return false;
                }
                if (bs > resolved_r_src) resolved_r_src = bs;
                nominal_ops += nom_add;
            }
        }
        uint64_t P = 0ULL;
        if (!eval_op_u64(OP_MUL, a, b, value_limit_, P) || P != Tp) return false;
        seq.push_back(Tp);
        nominal_ops += 1;
    } else {
        uint64_t A = 0ULL, B = 0ULL;
        if (!reconstruct_le2_meta(hit.a_meta, A, seq)) return false;
        if (!reconstruct_le2_meta(hit.b_meta, B, seq)) return false;
        nominal_ops += static_cast<int>(meta_tier(hit.a_meta)) + static_cast<int>(meta_tier(hit.b_meta));

        uint64_t P = 0ULL;
        if (!eval_op_u64(OP_MUL, A, B, value_limit_, P)) return false;
        seq.push_back(P);
        nominal_ops += 1;

        if (hit.r_src == RSRC_ZERO) {
            if (P != Tp) return false;
        } else {
            if (!emit_r()) return false;
            uint64_t chk = 0ULL;
            bool ok = (hit.dir_flag == 0)
                ? eval_op_u64(static_cast<OpCode>(hit.combine_op), P, r_val_checked, value_limit_, chk)
                : eval_op_u64(static_cast<OpCode>(hit.combine_op), r_val_checked, P, value_limit_, chk);
            if (!ok || chk != Tp) return false;
            seq.push_back(Tp);
            nominal_ops += 1;
        }
    }

    // Unified outer-op finalizer (handles single outer ops, 2-op K peels, v4 K9 D1 peels, and v4 K10 Exact-Div!)
    if (hit.outer_op == OUTER_D1_PEEL) {
        const D1PeelGoal& pg = h_d1_peels_[hit.k_outer_idx];
        uint64_t m_val = 0ULL;
        if (!reconstruct_le2_meta(pg.m_meta, m_val, seq)) return false;
        nominal_ops += static_cast<int>(meta_tier(pg.m_meta));
        uint64_t qm = 0ULL;
        if (!eval_op_u64(OP_MUL, Tp, m_val, value_limit_, qm)) return false;
        seq.push_back(qm);
        nominal_ops += 1;
        if (pg.peel_op == 0) {
            if (qm != target) return false;
        } else {
            uint64_t rv = 0ULL;
            if (!reconstruct_le2_meta(pg.r_meta, rv, seq)) return false;
            nominal_ops += static_cast<int>(meta_tier(pg.r_meta));
            uint64_t fin = 0ULL;
            bool ok = false;
            if (pg.peel_op == 1) ok = eval_op_u64(OP_ADD, qm, rv, value_limit_, fin);
            else if (pg.peel_op == 2) ok = eval_op_u64(OP_SUB, qm, rv, value_limit_, fin);
            else if (pg.peel_op == 3) ok = eval_op_u64(OP_SUB, rv, qm, value_limit_, fin);
            if (!ok || fin != target) return false;
            seq.push_back(target);
            nominal_ops += 1;
        }
    } else if (hit.outer_op == OUTER_EXACT_DIV_GOAL) {
        const ExactDivGoal& eg = h_exact_div_goals_[hit.k_outer_idx];
        uint64_t b_val = 0ULL;
        if (!reconstruct_le2_meta(eg.b_meta, b_val, seq)) return false;
        nominal_ops += static_cast<int>(meta_tier(eg.b_meta));
        uint64_t q_div = 0ULL;
        if (!eval_op_u64(OP_DIV, Tp, b_val, value_limit_, q_div)) return false;
        seq.push_back(q_div);
        nominal_ops += 1;
        if (eg.shift_op == 0) {
            if (q_div != target) return false;
        } else {
            if (eg.shift_k_idx >= h_K_.size()) return false;
            uint64_t kv = h_K_[eg.shift_k_idx];
            uint64_t fin = 0ULL;
            bool ok = (eg.shift_op == 1)
                ? eval_op_u64(OP_ADD, q_div, kv, value_limit_, fin)
                : eval_op_u64(OP_SUB, kv, q_div, value_limit_, fin);
            if (!ok || fin != target) return false;
            seq.push_back(target);
            nominal_ops += 1;
        }
    } else if (hit.outer_op != OUTER_NONE) {
        uint64_t ko = h_K_[hit.k_outer_idx];
        uint64_t fin = 0ULL;
        bool ok = false;
        switch (static_cast<OuterOp>(hit.outer_op)) {
            case OUTER_DIV_K:
                ok = eval_op_u64(OP_DIV, Tp, ko, value_limit_, fin);
                if (!ok || fin != target) return false;
                seq.push_back(target);
                nominal_ops += 1;
                break;
            case OUTER_SUB_K:
                ok = eval_op_u64(OP_SUB, Tp, ko, value_limit_, fin);
                if (!ok || fin != target) return false;
                seq.push_back(target);
                nominal_ops += 1;
                break;
            case OUTER_ADD_K:
                ok = eval_op_u64(OP_ADD, Tp, ko, value_limit_, fin);
                if (!ok || fin != target) return false;
                seq.push_back(target);
                nominal_ops += 1;
                break;
            case OUTER_K_SUB:
                ok = eval_op_u64(OP_SUB, ko, Tp, value_limit_, fin);
                if (!ok || fin != target) return false;
                seq.push_back(target);
                nominal_ops += 1;
                break;
            case OUTER_MUL_K2_ADD_K1: {
                uint64_t k2 = h_K_[hit.k_outer_idx2];
                uint64_t qk = 0ULL;
                if (!eval_op_u64(OP_MUL, Tp, k2, value_limit_, qk)) return false;
                seq.push_back(qk);
                if (!eval_op_u64(OP_ADD, qk, ko, value_limit_, fin) || fin != target) return false;
                seq.push_back(target);
                nominal_ops += 2;
                break;
            }
            case OUTER_MUL_K2_SUB_K1: {
                uint64_t k2 = h_K_[hit.k_outer_idx2];
                uint64_t qk = 0ULL;
                if (!eval_op_u64(OP_MUL, Tp, k2, value_limit_, qk)) return false;
                seq.push_back(qk);
                if (!eval_op_u64(OP_SUB, qk, ko, value_limit_, fin) || fin != target) return false;
                seq.push_back(target);
                nominal_ops += 2;
                break;
            }
            case OUTER_K1_SUB_MUL_K2: {
                uint64_t k2 = h_K_[hit.k_outer_idx2];
                uint64_t qk = 0ULL;
                if (!eval_op_u64(OP_MUL, Tp, k2, value_limit_, qk)) return false;
                seq.push_back(qk);
                if (!eval_op_u64(OP_SUB, ko, qk, value_limit_, fin) || fin != target) return false;
                seq.push_back(target);
                nominal_ops += 2;
                break;
            }
            default:
                return false;
        }
    }

    // Ultra-fast O(seq.size()) deduplication against FlatU64Map h_K_map_ + tiny local buffer!
    std::vector<uint64_t> dedup;
    dedup.reserve(seq.size());
    bool has_target = h_K_map_.contains(target);
    for (uint64_t v : seq) {
        if (v == 0ULL || v > value_limit_) return false;
        if (h_K_map_.contains(v)) continue;
        bool dup = false;
        for (uint64_t prev : dedup) {
            if (prev == v) { dup = true; break; }
        }
        if (dup) continue;
        dedup.push_back(v);
        if (v == target) has_target = true;
    }

    if (!has_target) return false;
    int net_ops = static_cast<int>(dedup.size());
    if (net_ops > max_cost_budget) return false;

    out_cand.target = target;
    out_cand.kernel_id = hit.kernel_id;
    out_cand.r_src = resolved_r_src;
    out_cand.net_ops = static_cast<uint8_t>(net_ops);
    out_cand.shared_d1_saved = static_cast<uint8_t>(std::max(0, nominal_ops - net_ops));
    out_cand.window_kind = current_window_kind_;
    out_cand.k5_subkind = hit.k5_subkind;
    out_cand.used_exact_div_scale = (hit.outer_op == OUTER_DIV_K || hit.outer_op == OUTER_EXACT_DIV_GOAL);
    out_cand.new_vals = std::move(dedup);
    return true;
}

// ============================================================================
// Query Single Target Across All 4+1 Kernels
// ============================================================================

std::vector<VerifiedBilinearCandidate> GpuBilinearOracle::query_target(
    uint64_t target,
    int max_cost_budget,
    QueryStats* out_stats,
    std::vector<SmallRemRecord>* out_small_rems,
    bool fast_hub_only) {
    auto t_start = Clock::now();
    QueryStats st{};
    std::vector<VerifiedBilinearCandidate> verified;
    if (out_small_rems) out_small_rems->clear();
    h_d1_peels_.clear();
    h_exact_div_goals_.clear();

    if (dev_->n_le2 == 0 || target == 0ULL || target > value_limit_) {
        if (out_stats) *out_stats = st;
        return verified;
    }

    cuda_check(cudaSetDevice(cfg_.device_id), "query_target cudaSetDevice");

    uint32_t zero_u = 0;
    cuda_check(cudaMemcpy(dev_->d_hit_count, &zero_u, sizeof(uint32_t), cudaMemcpyHostToDevice), "zero hit_cnt");
    cuda_check(cudaMemcpy(dev_->d_small_rem_count, &zero_u, sizeof(uint32_t), cudaMemcpyHostToDevice), "zero sr_cnt");

    const int n_k = static_cast<int>(h_K_.size());
    const int n_d1 = static_cast<int>(h_D1_.size());
    const int n_le1 = dev_->n_le1;
    const int n_le2 = dev_->n_le2;
    const int bt = bloom_tier_;
    constexpr int kBlock = 256;

    // Kernel 0: Direct / Additive / Single-op
    {
        auto t0 = Clock::now();
        int blocks = (n_le2 + kBlock - 1) / kBlock;
        k_probe_direct<<<blocks, kBlock>>>(
            target, value_limit_, max_cost_budget,
            dev_->d_K, dev_->d_K_div, n_k,
            dev_->d_le2_vals, dev_->d_le2_meta, n_le2,
            dev_->d_ht_keys, dev_->d_ht_idx, dev_->ht_mask,
            dev_->d_bloom, dev_->bloom_block_mask, bt,
            dev_->d_hits, dev_->d_hit_count);
        cuda_check(cudaDeviceSynchronize(), "k0 sync");
        st.k0_ms = ms_since(t0);
    }

    // Kernel 1: Bilinear-MITM (1A: le1 x le1 for ultra-cheap 5-6 op hits + 1B: full sorted_le2)
    if (cfg_.enable_kernel1) {
        auto t0 = Clock::now();
        uint64_t sq = isqrt64(target);
        uint64_t a_max = sq + std::max<uint64_t>(1024ULL, sq >> 4);
        if (n_le1 >= 2) {
            int b_le1 = (n_le1 + kBlock - 1) / kBlock;
            k_probe_bilinear_le1<<<b_le1, kBlock>>>(
                target, a_max, value_limit_, max_cost_budget,
                cfg_.knn_le1,
                dev_->d_le1_vals, dev_->d_le1_meta, n_le1,
                dev_->d_ht_keys, dev_->d_ht_idx, dev_->d_le2_meta, dev_->ht_mask,
                dev_->d_bloom, dev_->bloom_block_mask, bt,
                dev_->d_hits, dev_->d_hit_count);
        }
        uint64_t sr_thresh = std::max<uint64_t>(1ULL << 16, target >> 15);
        int blocks = (n_le2 + kBlock - 1) / kBlock;
        k_probe_bilinear<<<blocks, kBlock>>>(
            target, a_max, value_limit_, max_cost_budget,
            cfg_.knn_d2, cfg_.knn_le1,
            dev_->d_le2_vals, dev_->d_le2_meta, n_le2,
            dev_->d_ht_keys, dev_->d_ht_idx, dev_->ht_mask,
            dev_->d_bloom, dev_->bloom_block_mask, bt,
            dev_->d_hits, dev_->d_hit_count,
            out_small_rems != nullptr, sr_thresh,
            dev_->d_small_rems, dev_->d_small_rem_count);
        cuda_check(cudaDeviceSynchronize(), "k1 sync");
        st.k1_ms = ms_since(t0);
    }

    const uint8_t eff_k7_mode = cfg_.enable_kernel7 ? cfg_.k7_mode : static_cast<uint8_t>(K7_OFF);
    const bool run_k7_now = !fast_hub_only &&
                            ((eff_k7_mode == K7_FULL) || (eff_k7_mode == K7_FAST && n_k <= 64));

    // Saved top K2 sub-targets for v3 K5c (Quotient-peel / shifted D2-multiplier probing!)
    std::vector<ScaledGoal> k5c_goals;

    // Kernel 2: Exact 2-Op Quotient Peels Q = (T +- k1)/k2 + Nearest-K Shifts |T - k| + Scaled T*k <= L!
    if (cfg_.enable_kernel2 && max_cost_budget >= 3) {
        auto t0 = Clock::now();
        std::vector<ScaledGoal> goals;
        goals.reserve(128);

        // 2.1: Nearest-K shifts |T - k| (shrinks 60b -> 51-55b for 1 op!)
        {
            auto it = std::lower_bound(h_K_.begin(), h_K_.end(), target);
            int pos = static_cast<int>(it - h_K_.begin());
            int lo = std::max(0, pos - 8);
            int hi = std::min(n_k, pos + 8);
            std::vector<std::pair<uint64_t, ScaledGoal>> shifts;
            for (int ki = lo; ki < hi; ++ki) {
                uint64_t k = h_K_[ki];
                if (k == target) continue;
                uint64_t tp = (target > k) ? (target - k) : (k - target);
                if (tp == 0ULL || tp > value_limit_) continue;
                uint64_t sq = isqrt64(tp);
                ScaledGoal g{};
                g.T_scaled = tp;
                g.a_max = sq + std::max<uint64_t>(1024ULL, sq >> 4);
                g.k_idx = static_cast<uint16_t>(ki);
                g.k_idx2 = 0xFFFFU;
                g.outer_op = (target > k) ? OUTER_ADD_K : OUTER_K_SUB;
                g.extra_cost = 1;
                shifts.push_back({tp, g});
            }
            std::sort(shifts.begin(), shifts.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
            for (size_t s = 0; s < std::min<size_t>(16, shifts.size()); ++s) {
                goals.push_back(shifts[s].second);
            }
        }

        // 2.2: Exact 2-op Quotient Peels Q = (T +- k1) / k2 (shrinks 60b -> 40-48b for 2 ops!)
        if (max_cost_budget >= 4 && n_k >= 2) {
            std::vector<std::pair<uint64_t, ScaledGoal>> peels;
            peels.reserve(256);
            for (int i2 = 0; i2 < n_k; ++i2) {
                uint64_t k2 = h_K_[i2];
                if (k2 < 4ULL || k2 >= target) continue;
                uint64_t rem_t = target % k2;
                for (int i1 = 0; i1 < n_k; ++i1) {
                    if (i1 == i2) continue;
                    uint64_t k1 = h_K_[i1];
                    if (k1 == target) continue;
                    uint64_t r1 = k1 % k2;
                    if (r1 == rem_t) {
                        if (target > k1) {
                            uint64_t q = (target - k1) / k2;
                            if (q >= 2ULL && q < target) {
                                uint64_t sq = isqrt64(q);
                                ScaledGoal g{};
                                g.T_scaled = q;
                                g.a_max = sq + std::max<uint64_t>(1024ULL, sq >> 4);
                                g.k_idx = static_cast<uint16_t>(i1);
                                g.k_idx2 = static_cast<uint16_t>(i2);
                                g.outer_op = OUTER_MUL_K2_ADD_K1;
                                g.extra_cost = 2;
                                peels.push_back({q, g});
                            }
                        } else if (k1 > target) {
                            uint64_t q = (k1 - target) / k2;
                            if (q >= 2ULL && q < target) {
                                uint64_t sq = isqrt64(q);
                                ScaledGoal g{};
                                g.T_scaled = q;
                                g.a_max = sq + std::max<uint64_t>(1024ULL, sq >> 4);
                                g.k_idx = static_cast<uint16_t>(i1);
                                g.k_idx2 = static_cast<uint16_t>(i2);
                                g.outer_op = OUTER_K1_SUB_MUL_K2;
                                g.extra_cost = 2;
                                peels.push_back({q, g});
                            }
                        }
                    }
                    if (((rem_t + r1) % k2) == 0ULL && k1 <= value_limit_ - target) {
                        uint64_t q = (target + k1) / k2;
                        if (q >= 2ULL && q < target) {
                            uint64_t sq = isqrt64(q);
                            ScaledGoal g{};
                            g.T_scaled = q;
                            g.a_max = sq + std::max<uint64_t>(1024ULL, sq >> 4);
                            g.k_idx = static_cast<uint16_t>(i1);
                            g.k_idx2 = static_cast<uint16_t>(i2);
                            g.outer_op = OUTER_MUL_K2_SUB_K1;
                            g.extra_cost = 2;
                            peels.push_back({q, g});
                        }
                    }
                }
            }
            // Sort by smallest quotient Q (lowest bit-width -> highest Bilinear-MITM hit rate!)
            std::sort(peels.begin(), peels.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
            uint64_t last_q = 0ULL;
            int added_p = 0;
            for (const auto& pr : peels) {
                if (pr.first == last_q) continue;
                last_q = pr.first;
                goals.push_back(pr.second);
                if (++added_p >= 32) break;
            }
        }

        // 2.3: Ceiling-safe scaled multipliers T' = T * k <= L (OUTER_DIV_K)
        int added_scaled = 0;
        for (int ki = 0; ki < n_k && added_scaled < 16; ++ki) {
            uint64_t k = h_K_[ki];
            if (k < 2ULL) continue;
            uint64_t tk = 0ULL;
            if (mul_le_limit(target, k, value_limit_, tk)) {
                uint64_t sq = isqrt64(tk);
                ScaledGoal g{};
                g.T_scaled = tk;
                g.a_max = sq + std::max<uint64_t>(1024ULL, sq >> 4);
                g.k_idx = static_cast<uint16_t>(ki);
                g.k_idx2 = 0xFFFFU;
                g.outer_op = OUTER_DIV_K;
                g.extra_cost = 1;
                goals.push_back(g);
                ++added_scaled;
            }
        }

        if (!goals.empty()) {
            // Sort all goals so smallest Tp come first (best for le2 pass too!)
            int ng = static_cast<int>(std::min<size_t>(goals.size(), dev_->max_scaled_goals));
            cuda_check(cudaMemcpy(dev_->d_scaled_goals, goals.data(), ng * sizeof(ScaledGoal), cudaMemcpyHostToDevice), "cpy goals");

            // 2A: Direct & Additive on ALL goals (Q in le2 U Bloom, Q = B +- C for B in le1)
            if (n_le1 >= 1) {
                dim3 g0((n_le1 + kBlock - 1) / kBlock, ng);
                k_probe_scaled_direct_le1<<<g0, kBlock>>>(
                    dev_->d_scaled_goals, ng, value_limit_, max_cost_budget,
                    dev_->d_le1_vals, dev_->d_le1_meta, n_le1,
                    dev_->d_ht_keys, dev_->d_ht_idx, dev_->d_le2_meta, dev_->ht_mask,
                    dev_->d_bloom, dev_->bloom_block_mask, bt,
                    dev_->d_hits, dev_->d_hit_count);
            }

            // 2B: le1 x le1 Bilinear-MITM on ALL goals (ultra-fast ~1.2ms on 76 goals!)
            if (n_le1 >= 2) {
                dim3 g1((n_le1 + kBlock - 1) / kBlock, ng);
                k_probe_scaled_le1<<<g1, kBlock>>>(
                    dev_->d_scaled_goals, ng, value_limit_, max_cost_budget,
                    std::max(12, cfg_.knn_le1 / 2),
                    dev_->d_le1_vals, dev_->d_le1_meta, n_le1,
                    dev_->d_ht_keys, dev_->d_ht_idx, dev_->d_le2_meta, dev_->ht_mask,
                    dev_->d_bloom, dev_->bloom_block_mask, bt,
                    dev_->d_hits, dev_->d_hit_count);
            }

            // 2C: le2 x le2 Bilinear-MITM on top 3 smallest peels/shifts + top 2 OUTER_DIV_K scaled goals
            std::vector<ScaledGoal> sel2c;
            sel2c.reserve(8);
            std::vector<ScaledGoal> non_div, div_g;
            for (const auto& g : goals) {
                if (g.outer_op == OUTER_DIV_K) div_g.push_back(g);
                else non_div.push_back(g);
            }
            std::sort(non_div.begin(), non_div.end(), [](const ScaledGoal& a, const ScaledGoal& b) {
                return a.T_scaled < b.T_scaled;
            });
            std::sort(div_g.begin(), div_g.end(), [](const ScaledGoal& a, const ScaledGoal& b) {
                return a.T_scaled < b.T_scaled;
            });
            for (size_t s = 0; s < std::min<size_t>(3, non_div.size()); ++s) sel2c.push_back(non_div[s]);
            for (size_t s = 0; s < std::min<size_t>(2, div_g.size()); ++s) sel2c.push_back(div_g[s]);
            int ng2 = static_cast<int>(sel2c.size());
            if (ng2 > 0) {
                cuda_check(cudaMemcpy(dev_->d_scaled_goals, sel2c.data(), ng2 * sizeof(ScaledGoal), cudaMemcpyHostToDevice), "cpy goals2");
                dim3 g2((n_le2 + kBlock - 1) / kBlock, ng2);
                k_probe_scaled_bilinear<<<g2, kBlock>>>(
                    dev_->d_scaled_goals, ng2, value_limit_, max_cost_budget,
                    std::max(4, cfg_.knn_d2 / 3), std::max(8, cfg_.knn_le1 / 3),
                    dev_->d_le2_vals, dev_->d_le2_meta, n_le2,
                    dev_->d_ht_keys, dev_->d_ht_idx, dev_->ht_mask,
                    dev_->d_bloom, dev_->bloom_block_mask, bt,
                    dev_->d_hits, dev_->d_hit_count);
            }
            cuda_check(cudaDeviceSynchronize(), "k2 sync");

            // Save top 3 smallest peels/shifts + top 1 scaled goal for v3 K5c
            for (size_t s = 0; s < std::min<size_t>(3, non_div.size()); ++s) k5c_goals.push_back(non_div[s]);
            for (size_t s = 0; s < std::min<size_t>(1, div_g.size()); ++s) k5c_goals.push_back(div_g[s]);

            // Kernel 7B (v3 gated): D2 +- D2 on top peels/shifts + scaled goals
            if (run_k7_now && n_le2 > 0 && max_cost_budget >= 4) {
                auto t7b = Clock::now();
                std::vector<ScaledGoal> sel7b;
                size_t cap_non_div = (eff_k7_mode == K7_FULL) ? 6 : 2;
                size_t cap_div = (eff_k7_mode == K7_FULL) ? 2 : 1;
                sel7b.reserve(cap_non_div + cap_div);
                for (size_t s = 0; s < std::min(cap_non_div, non_div.size()); ++s) sel7b.push_back(non_div[s]);
                for (size_t s = 0; s < std::min(cap_div, div_g.size()); ++s) sel7b.push_back(div_g[s]);
                int ng7 = static_cast<int>(sel7b.size());
                if (ng7 > 0) {
                    cuda_check(cudaMemcpy(dev_->d_scaled_goals, sel7b.data(), ng7 * sizeof(ScaledGoal), cudaMemcpyHostToDevice), "cpy goals7b");
                    int le2_str = (n_le2 > 450000) ? 2 : 1;
                    int n_th = (n_le2 + le2_str - 1) / le2_str;
                    dim3 g7b((n_th + kBlock - 1) / kBlock, ng7);
                    k_probe_scaled_d2_add_le2<<<g7b, kBlock>>>(
                        dev_->d_scaled_goals, ng7, value_limit_, max_cost_budget,
                        dev_->d_le2_vals, dev_->d_le2_meta, n_le2, le2_str,
                        dev_->d_ht_keys, dev_->d_ht_idx, dev_->ht_mask,
                        dev_->d_bloom, dev_->bloom_block_mask, bt,
                        dev_->d_hits, dev_->d_hit_count);
                    cuda_check(cudaDeviceSynchronize(), "k7b sync");
                }
                st.k7_ms += ms_since(t7b);
            }
        }
        st.k2_ms = ms_since(t0) - st.k7_ms;
    }

    // Kernel 3: Shared-D1 Conjugate Quadratic T = (u op1 k1)*(u op2 k2) +- C
    if (cfg_.enable_kernel3 && n_d1 > 0 && max_cost_budget >= 3) {
        auto t0 = Clock::now();
        uint64_t sq = isqrt64(target);
        uint64_t a_max = sq + std::max<uint64_t>(1024ULL, sq >> 3);
        int d1_off = 0, d1_str = 1, n_blks = n_d1;
        if (n_d1 > 6000) {
            auto it = std::lower_bound(h_D1_.begin(), h_D1_.end(), sq,
                                       [](const D1Entry& e, uint64_t v) { return e.val < v; });
            int center = static_cast<int>(it - h_D1_.begin());
            d1_off = std::max(0, std::min(n_d1 - 6000, center - 3000));
            n_blks = 6000;
        }
        k_probe_conjugate_u<<<n_blks, 128>>>(
            target, a_max, value_limit_, max_cost_budget,
            dev_->d_K, dev_->d_K_div, n_k,
            dev_->d_D1, n_d1, d1_off, d1_str,
            dev_->d_ht_keys, dev_->d_ht_idx, dev_->d_le2_meta, dev_->ht_mask,
            dev_->d_bloom, dev_->bloom_block_mask, bt,
            dev_->d_hits, dev_->d_hit_count);
        cuda_check(cudaDeviceSynchronize(), "k3 sync");
        st.k3_ms = ms_since(t0);
    }

    // Kernel 4: Exact-Divisibility Linear/Bilinear T = Q * C +- D
    if (cfg_.enable_kernel4 && max_cost_budget >= 3) {
        auto t0 = Clock::now();
        if (n_k > 0) {
            if (bt == 2) {
                dim3 g4a((n_le1 + kBlock - 1) / kBlock, n_k);
                k_probe_exact_div_k<<<g4a, kBlock>>>(
                    target, value_limit_, max_cost_budget,
                    dev_->d_K, dev_->d_K_div, n_k,
                    dev_->d_le1_vals, dev_->d_le1_meta, n_le1,
                    dev_->d_ht_keys, dev_->d_ht_idx, dev_->d_le2_meta, dev_->ht_mask,
                    dev_->d_bloom, dev_->bloom_block_mask, bt,
                    dev_->d_hits, dev_->d_hit_count);
            } else {
                dim3 g4a((n_le2 + kBlock - 1) / kBlock, n_k);
                k_probe_exact_div_k<<<g4a, kBlock>>>(
                    target, value_limit_, max_cost_budget,
                    dev_->d_K, dev_->d_K_div, n_k,
                    dev_->d_le2_vals, dev_->d_le2_meta, n_le2,
                    dev_->d_ht_keys, dev_->d_ht_idx, dev_->d_le2_meta, dev_->ht_mask,
                    dev_->d_bloom, dev_->bloom_block_mask, bt,
                    dev_->d_hits, dev_->d_hit_count);
            }
        }
        if (n_d1 > 0 && n_le1 > 0) {
            int d1_s = std::max(1, (n_d1 + 4095) / 4096);
            int le1_s = std::max(1, (n_le1 + 4095) / 4096);
            int n_d1_u = (n_d1 + d1_s - 1) / d1_s;
            int n_le1_u = (n_le1 + le1_s - 1) / le1_s;
            int blocks = std::min(4096, std::max(128, dev_info_.sm_count * 16));
            k_probe_exact_div_d1<<<blocks, kBlock>>>(
                target, value_limit_, max_cost_budget,
                dev_->d_D1, dev_->d_D1_div, n_d1_u, d1_s,
                dev_->d_le1_vals, dev_->d_le1_meta, n_le1_u, le1_s,
                dev_->d_ht_keys, dev_->d_ht_idx, dev_->d_le2_meta, dev_->ht_mask,
                dev_->d_bloom, dev_->bloom_block_mask, bt,
                dev_->d_hits, dev_->d_hit_count);
        }
        cuda_check(cudaDeviceSynchronize(), "k4 sync");
        st.k4_ms = ms_since(t0);
    }

    auto build_d2_range_segs = [&](uint64_t val_lo, uint64_t val_hi,
                                   std::vector<D2RangeSegment>& segs,
                                   uint64_t& total_avail) {
        build_d2_range_segs_host(h_K_, h_D1_, value_limit_, val_lo, val_hi, segs, total_avail);
    };

    // Kernel 5 (v5 Dense-K5 + Exact-Div K5 Dual): Scale-Matched D2-Multiplier Probing T = Q * M +- R
    //   5A: Exact sorted_le2 scan over [T^0.30, T^0.70]
    //   5B-core: Dense-K5 (default 12M) chunked streamed fresh D2 probes in [T^0.35, T^0.65]
    //   5B-wing: Outer-wing (default 2M) probes in [T^0.28, T^0.35) U (T^0.65, T^0.72]
    //   5C: Quotient-peel / shifted K5 over top 4 smallest K2 sub-targets
    //   5D (v5 Upgrade 2): Exact-Div K5 Dual on T' = T * k (k in K, T*k <= limit, OUTER_DIV_K)
    if (!fast_hub_only && cfg_.enable_kernel5 && target >= 16ULL && max_cost_budget >= 3) {
        auto t0 = Clock::now();
        uint32_t init_best_c = static_cast<uint32_t>(std::max(1, max_cost_budget + 2));
        cuda_check(cudaMemcpy(dev_->d_k5_best_cost, &init_best_c, sizeof(uint32_t), cudaMemcpyHostToDevice),
                   "init k5 best cost");

        double td = static_cast<double>(target);
        uint64_t m_lo_core = std::max<uint64_t>(2ULL, static_cast<uint64_t>(std::pow(td, 0.35)));
        uint64_t m_hi_core = std::min<uint64_t>(target / 2ULL, static_cast<uint64_t>(std::pow(td, 0.65)) + 16ULL);
        if (m_lo_core > m_hi_core) { m_lo_core = 2ULL; m_hi_core = target / 2ULL; }

        uint64_t m_lo_le2 = std::max<uint64_t>(2ULL, static_cast<uint64_t>(std::pow(td, 0.30)));
        uint64_t m_hi_le2 = std::min<uint64_t>(target / 2ULL, static_cast<uint64_t>(std::pow(td, 0.70)) + 16ULL);
        if (m_lo_le2 > m_hi_le2) { m_lo_le2 = m_lo_core; m_hi_le2 = m_hi_core; }

        // 5A: All sorted_le2 entries in [T^0.30, T^0.70]
        auto it_lo = std::lower_bound(h_le2_vals_.begin(), h_le2_vals_.end(), m_lo_le2);
        auto it_hi = std::upper_bound(it_lo, h_le2_vals_.end(), m_hi_le2);
        int idx_lo = static_cast<int>(it_lo - h_le2_vals_.begin());
        int idx_hi = static_cast<int>(it_hi - h_le2_vals_.begin());
        if (idx_hi > idx_lo) {
            int cnt = idx_hi - idx_lo;
            int blks = (cnt + kBlock - 1) / kBlock;
            k_probe_d2_mult_le2<<<blks, kBlock>>>(
                target, value_limit_, max_cost_budget,
                dev_->d_le2_vals, dev_->d_le2_meta, idx_lo, idx_hi,
                dev_->d_ht_keys, dev_->d_ht_idx, dev_->ht_mask,
                dev_->d_bloom, dev_->bloom_block_mask, bt,
                dev_->d_hits, dev_->d_hit_count,
                OUTER_NONE, 0xFFFFU, 0xFFFFU, 0, K5_SUB_NONE, dev_->d_k5_best_cost);
        }

        // Chunked streamed K5b launcher (4M probes per chunk; guards d_hits saturation!)
        constexpr uint32_t kK5ChunkSamples = 4194304U;
        auto launch_k5_stream = [&](uint64_t probe_T, uint64_t rlo, uint64_t rhi, int max_samp,
                                    uint8_t outer_op, uint16_t k_idx, uint16_t k_idx2,
                                    int extra_cost, uint8_t subkind) {
            if (max_samp <= 0 || rlo > rhi) return;
            std::vector<D2RangeSegment> segs;
            uint64_t tot_avail = 0ULL;
            build_d2_range_segs(rlo, rhi, segs, tot_avail);
            if (segs.empty() || tot_avail == 0ULL) return;
            int n_segs = static_cast<int>(segs.size());
            uint32_t n_samp = static_cast<uint32_t>(std::min<uint64_t>(
                tot_avail, static_cast<uint64_t>(max_samp)));
            cuda_check(cudaMemcpy(dev_->d_d2_segs, segs.data(),
                                  static_cast<size_t>(n_segs) * sizeof(D2RangeSegment),
                                  cudaMemcpyHostToDevice), "cpy k5 segs");

            for (uint32_t off = 0U; off < n_samp; off += kK5ChunkSamples) {
                uint32_t chunk = std::min<uint32_t>(kK5ChunkSamples, n_samp - off);
                int blks = static_cast<int>((chunk + kBlock - 1U) / kBlock);
                k_probe_d2_mult_stream<<<blks, kBlock>>>(
                    probe_T, value_limit_, max_cost_budget,
                    dev_->d_K, dev_->d_D1, dev_->d_d2_segs, n_segs, tot_avail,
                    off, chunk, n_samp,
                    dev_->d_ht_keys, dev_->d_ht_idx, dev_->d_le2_meta, dev_->ht_mask,
                    dev_->d_bloom, dev_->bloom_block_mask, bt,
                    dev_->d_hits, dev_->d_hit_count,
                    outer_op, k_idx, k_idx2, extra_cost, subkind, dev_->d_k5_best_cost);
                cuda_check(cudaDeviceSynchronize(), "k5 stream chunk sync");
                if (off + chunk < n_samp) {
                    uint32_t cur_hits = 0U;
                    cuda_check(cudaMemcpy(&cur_hits, dev_->d_hit_count, sizeof(uint32_t), cudaMemcpyDeviceToHost),
                               "chk k5 hit_cnt");
                    if (cur_hits >= static_cast<uint32_t>(kMaxRawHits - 2048)) break;
                }
            }
        };

        // 5B-core (v5 Dense-K5): 12M streamed D2 = D1 op K in [T^0.35, T^0.65]
        if (cfg_.k5_d2_samples > 0 && n_d1 > 0 && max_cost_budget >= 4) {
            launch_k5_stream(target, m_lo_core, m_hi_core, cfg_.k5_d2_samples,
                             OUTER_NONE, 0xFFFFU, 0xFFFFU, 0, K5_SUB_STREAM);
        }

        // 5B-wing (v5 Dense-K5): 2M outer-wing coverage [T^0.28, T^0.35) and (T^0.65, T^0.72]
        if (cfg_.k5_wing_samples > 0 && n_d1 > 0 && max_cost_budget >= 4 && target >= 1024ULL) {
            int half_wing = std::max(1, cfg_.k5_wing_samples / 2);
            uint64_t w_lo = std::max<uint64_t>(2ULL, static_cast<uint64_t>(std::pow(td, 0.28)));
            if (w_lo < m_lo_core) {
                launch_k5_stream(target, w_lo, m_lo_core - 1ULL, half_wing,
                                 OUTER_NONE, 0xFFFFU, 0xFFFFU, 0, K5_SUB_STREAM);
            }
            uint64_t w_hi = std::min<uint64_t>(target / 2ULL, static_cast<uint64_t>(std::pow(td, 0.72)) + 16ULL);
            if (w_hi > m_hi_core) {
                launch_k5_stream(target, m_hi_core + 1ULL, w_hi, half_wing,
                                 OUTER_NONE, 0xFFFFU, 0xFFFFU, 0, K5_SUB_STREAM);
            }
        }

        // 5C: Quotient-peel / shifted K5 over top 4 smallest K2 sub-targets (M in sorted_le2)
        if (cfg_.enable_k5_peels && !k5c_goals.empty() && max_cost_budget >= 4) {
            for (const auto& g : k5c_goals) {
                uint64_t tp = g.T_scaled;
                if (tp < 16ULL) continue;
                double tpd = static_cast<double>(tp);
                uint64_t glo = std::max<uint64_t>(2ULL, static_cast<uint64_t>(std::pow(tpd, 0.35)));
                uint64_t ghi = std::min<uint64_t>(tp / 2ULL, static_cast<uint64_t>(std::pow(tpd, 0.65)) + 16ULL);
                if (glo > ghi) continue;
                auto git_lo = std::lower_bound(h_le2_vals_.begin(), h_le2_vals_.end(), glo);
                auto git_hi = std::upper_bound(git_lo, h_le2_vals_.end(), ghi);
                int g_ilo = static_cast<int>(git_lo - h_le2_vals_.begin());
                int g_ihi = static_cast<int>(git_hi - h_le2_vals_.begin());
                if (g_ihi > g_ilo) {
                    int cnt = g_ihi - g_ilo;
                    int blks = (cnt + kBlock - 1) / kBlock;
                    k_probe_d2_mult_le2<<<blks, kBlock>>>(
                        tp, value_limit_, max_cost_budget,
                        dev_->d_le2_vals, dev_->d_le2_meta, g_ilo, g_ihi,
                        dev_->d_ht_keys, dev_->d_ht_idx, dev_->ht_mask,
                        dev_->d_bloom, dev_->bloom_block_mask, bt,
                        dev_->d_hits, dev_->d_hit_count,
                        g.outer_op, g.k_idx, g.k_idx2, static_cast<int>(g.extra_cost),
                        K5_SUB_NONE, dev_->d_k5_best_cost);
                }
            }
        }
        cuda_check(cudaDeviceSynchronize(), "k5 sync");
        st.k5_ms = ms_since(t0);

        // 5D (v5 Upgrade 2): Exact-Div K5 Dual — probe T' = T * k (k in K, T*k <= value_limit) via K5 + OUTER_DIV_K!
        if (cfg_.enable_ediv_k5 && cfg_.ediv_k5_k > 0 && max_cost_budget >= 5 &&
            target <= value_limit_ / 2ULL && n_k > 0) {
            auto t_ed = Clock::now();
            std::vector<uint16_t> valid_kis;
            valid_kis.reserve(static_cast<size_t>(n_k));
            for (int ki = 0; ki < n_k; ++ki) {
                uint64_t kv = h_K_[ki];
                uint64_t tk = 0ULL;
                if (kv >= 2ULL && mul_le_limit(target, kv, value_limit_, tk)) {
                    valid_kis.push_back(static_cast<uint16_t>(ki));
                }
            }

            std::vector<uint16_t> picked_kis;
            const int max_ek = cfg_.ediv_k5_k;
            if (static_cast<int>(valid_kis.size()) <= max_ek) {
                picked_kis = valid_kis;
            } else {
                // Select diverse bit widths across 2..16b first (preferring odd/small k), then fill evenly
                int bucket_rep[65];
                for (int b = 0; b <= 64; ++b) bucket_rep[b] = -1;
                for (uint16_t ki : valid_kis) {
                    int bl = bit_length_u64(h_K_[ki]);
                    if (bl < 0 || bl > 64) continue;
                    if (bucket_rep[bl] < 0) {
                        bucket_rep[bl] = static_cast<int>(ki);
                    } else if ((h_K_[bucket_rep[bl]] & 1ULL) == 0ULL && (h_K_[ki] & 1ULL) != 0ULL) {
                        // Prefer odd multiplier inside the same bit-width bucket (except bl==2 keeps k=2 if first)
                        if (bl > 2) bucket_rep[bl] = static_cast<int>(ki);
                    }
                }
                std::vector<uint16_t> b2_16;
                std::vector<uint16_t> b_hi;
                for (int bl = 2; bl <= 16; ++bl) {
                    if (bucket_rep[bl] >= 0) b2_16.push_back(static_cast<uint16_t>(bucket_rep[bl]));
                }
                for (int bl = 17; bl <= 64; ++bl) {
                    if (bucket_rep[bl] >= 0) b_hi.push_back(static_cast<uint16_t>(bucket_rep[bl]));
                }
                std::unordered_set<uint16_t> used_ki;
                auto add_ki = [&](uint16_t ki) {
                    if (static_cast<int>(picked_kis.size()) >= max_ek) return;
                    if (used_ki.insert(ki).second) picked_kis.push_back(ki);
                };
                if (!valid_kis.empty()) add_ki(valid_kis[0]);  // Always include smallest valid k
                if (static_cast<int>(b2_16.size()) <= max_ek) {
                    for (uint16_t ki : b2_16) add_ki(ki);
                } else {
                    for (int s = 0; s < max_ek; ++s) {
                        size_t idx = (static_cast<size_t>(s) * b2_16.size()) / static_cast<size_t>(max_ek);
                        add_ki(b2_16[idx]);
                    }
                }
                for (uint16_t ki : b_hi) add_ki(ki);
                for (size_t s = 0; s < valid_kis.size() && static_cast<int>(picked_kis.size()) < max_ek; ++s) {
                    size_t idx = (s * valid_kis.size()) / static_cast<size_t>(max_ek);
                    if (idx < valid_kis.size()) add_ki(valid_kis[idx]);
                }
                for (uint16_t ki : valid_kis) {
                    if (static_cast<int>(picked_kis.size()) >= max_ek) break;
                    add_ki(ki);
                }
            }

            st.ediv_k5_goals = static_cast<uint32_t>(picked_kis.size());
            uint32_t cur_hits = 0U;
            if (!picked_kis.empty()) {
                cuda_check(cudaMemcpy(&cur_hits, dev_->d_hit_count, sizeof(uint32_t), cudaMemcpyDeviceToHost),
                           "ediv chk hit_cnt");
            }
            for (uint16_t ki : picked_kis) {
                if (cur_hits >= static_cast<uint32_t>(kMaxRawHits - 2048)) break;
                uint64_t tp = target * h_K_[ki];
                if (tp < 16ULL || tp > value_limit_) continue;
                double tpd = static_cast<double>(tp);

                // 5D-a: Exact sorted_le2 scan on T' = T * k
                uint64_t elo_le2 = std::max<uint64_t>(2ULL, static_cast<uint64_t>(std::pow(tpd, 0.30)));
                uint64_t ehi_le2 = std::min<uint64_t>(tp / 2ULL, static_cast<uint64_t>(std::pow(tpd, 0.70)) + 16ULL);
                if (elo_le2 <= ehi_le2) {
                    auto git_lo = std::lower_bound(h_le2_vals_.begin(), h_le2_vals_.end(), elo_le2);
                    auto git_hi = std::upper_bound(git_lo, h_le2_vals_.end(), ehi_le2);
                    int g_ilo = static_cast<int>(git_lo - h_le2_vals_.begin());
                    int g_ihi = static_cast<int>(git_hi - h_le2_vals_.begin());
                    if (g_ihi > g_ilo) {
                        int cnt = g_ihi - g_ilo;
                        int blks = (cnt + kBlock - 1) / kBlock;
                        k_probe_d2_mult_le2<<<blks, kBlock>>>(
                            tp, value_limit_, max_cost_budget,
                            dev_->d_le2_vals, dev_->d_le2_meta, g_ilo, g_ihi,
                            dev_->d_ht_keys, dev_->d_ht_idx, dev_->ht_mask,
                            dev_->d_bloom, dev_->bloom_block_mask, bt,
                            dev_->d_hits, dev_->d_hit_count,
                            OUTER_DIV_K, ki, 0xFFFFU, 1, K5_SUB_EDIV, dev_->d_k5_best_cost);
                    }
                }

                // 5D-b: Streamed fresh D2 scan on T' = T * k
                if (cfg_.ediv_k5_samples > 0 && n_d1 > 0) {
                    uint64_t elo = std::max<uint64_t>(2ULL, static_cast<uint64_t>(std::pow(tpd, 0.35)));
                    uint64_t ehi = std::min<uint64_t>(tp / 2ULL, static_cast<uint64_t>(std::pow(tpd, 0.65)) + 16ULL);
                    if (elo <= ehi) {
                        launch_k5_stream(tp, elo, ehi, cfg_.ediv_k5_samples,
                                         OUTER_DIV_K, ki, 0xFFFFU, 1, K5_SUB_EDIV);
                    }
                }
                cuda_check(cudaMemcpy(&cur_hits, dev_->d_hit_count, sizeof(uint32_t), cudaMemcpyDeviceToHost),
                           "ediv upd hit_cnt");
            }
            cuda_check(cudaDeviceSynchronize(), "ediv k5 sync");
            st.ediv_k5_ms = ms_since(t_ed);
        }
    }

    // Kernel 6 (v2): Shifted Pollard-Rho Balanced Divisor Pairs (T, T*k, T+-k, 2-op peels -> a*b)
    if (!fast_hub_only && cfg_.enable_kernel6 && target >= 4ULL && max_cost_budget >= 2) {
        auto t0 = Clock::now();
        std::vector<DivisorPairQuery> div_q;
        auto pit = prefetched_div_queries_.find(target);
        if (pit != prefetched_div_queries_.end() && !pit->second.empty()) {
            div_q = pit->second;
        } else {
            uint32_t frun = 0;
            gather_shifted_divisor_queries(
                target, h_K_, value_limit_, cfg_.pollard_time_cap_ms, div_q, frun, nullptr);
            st.pollard_factors_run = frun;
        }
        if (!div_q.empty()) {
            int nq = static_cast<int>(std::min<size_t>(div_q.size(), kMaxDivisorQueries));
            st.pollard_pairs_probed = static_cast<uint32_t>(nq);
            cuda_check(cudaMemcpy(dev_->d_div_queries, div_q.data(),
                                  static_cast<size_t>(nq) * sizeof(DivisorPairQuery),
                                  cudaMemcpyHostToDevice), "cpy div_q");
            int blks = (nq + kBlock - 1) / kBlock;
            k_probe_divisor_pairs<<<blks, kBlock>>>(
                dev_->d_div_queries, nq, value_limit_, max_cost_budget,
                dev_->d_ht_keys, dev_->d_ht_idx, dev_->d_le2_meta, dev_->ht_mask,
                dev_->d_bloom, dev_->bloom_block_mask, bt,
                dev_->d_hits, dev_->d_hit_count);
            cuda_check(cudaDeviceSynchronize(), "k6 sync");
        }
        st.k6_ms = ms_since(t0);
    }

    // Kernel 7A (v3 gated): Streaming near-T / large-scale D2 +- D2 on T!
    if (run_k7_now && cfg_.k7_d2_samples > 0 && n_d1 > 0 && max_cost_budget >= 4 && target >= 8ULL) {
        auto t0 = Clock::now();
        uint64_t b_lo = std::max<uint64_t>(2ULL, target >> 2);
        uint64_t b_hi = (target <= (value_limit_ >> 1)) ? (target << 1) : value_limit_;
        std::vector<D2RangeSegment> segs;
        uint64_t tot_avail = 0ULL;
        build_d2_range_segs(b_lo, b_hi, segs, tot_avail);
        if (!segs.empty() && tot_avail > 0ULL) {
            int n_segs = static_cast<int>(segs.size());
            int cap_k7 = (eff_k7_mode == K7_FULL) ? cfg_.k7_d2_samples : std::min(cfg_.k7_d2_samples, 131072);
            uint32_t n_samp = static_cast<uint32_t>(std::min<uint64_t>(
                tot_avail, static_cast<uint64_t>(cap_k7)));
            cuda_check(cudaMemcpy(dev_->d_d2_segs, segs.data(),
                                  static_cast<size_t>(n_segs) * sizeof(D2RangeSegment),
                                  cudaMemcpyHostToDevice), "cpy k7 segs");
            int blks = static_cast<int>((n_samp + kBlock - 1U) / kBlock);
            k_probe_d2_add_d2_stream<<<blks, kBlock>>>(
                target, value_limit_, max_cost_budget,
                dev_->d_K, dev_->d_D1, dev_->d_d2_segs, n_segs, tot_avail, n_samp,
                dev_->d_ht_keys, dev_->d_ht_idx, dev_->d_le2_meta, dev_->ht_mask,
                dev_->d_bloom, dev_->bloom_block_mask, bt,
                dev_->d_hits, dev_->d_hit_count);
            cuda_check(cudaDeviceSynchronize(), "k7a sync");
        }
        st.k7_ms += ms_since(t0);
    }

    // Kernel 8 (v4 Upgrade 2A): High-Density 7-op (D3 * D2) +- D1
    if (!fast_hub_only && cfg_.enable_kernel8 && max_cost_budget >= 4 && n_le2 > 0 && n_le1 > 0 && target >= 8ULL) {
        auto t0 = Clock::now();

        // 8A: FastDiv64 exact M | |T +- R| over diverse R in le1 x ALL M in le2 -> Q in le2 U Bloom
        const int shift_cap = std::min(kMaxK8ShiftGoals,
            (bt == 3) ? std::max(16, cfg_.k8_shift_goals) : std::min(48, std::max(16, cfg_.k8_shift_goals)));
        std::vector<K8ShiftGoal> k8_shifts;
        k8_shifts.reserve(static_cast<size_t>(shift_cap));
        std::unordered_set<uint64_t> seen_tshift;

        auto push_shift = [&](uint64_t ts, uint64_t rv, uint32_t rm, uint8_t op, uint8_t df) {
            if (static_cast<int>(k8_shifts.size()) >= shift_cap) return;
            if (ts < 4ULL || ts > value_limit_) return;
            if (!seen_tshift.insert(ts).second) return;
            uint8_t rtier = (rv == 0ULL) ? 0 : static_cast<uint8_t>(meta_tier(rm));
            k8_shifts.push_back(K8ShiftGoal{ts, rv, rm, op, df, rtier, 0});
        };

        // Direct T (r=0)
        push_shift(target, 0ULL, kMetaNone, OP_MUL, 0);

        // Nearest R around target in sorted h_le1_vals_ (shrinks |T - R|!)
        if (!h_le1_vals_.empty()) {
            auto it = std::lower_bound(h_le1_vals_.begin(), h_le1_vals_.end(), target);
            int pos = static_cast<int>(it - h_le1_vals_.begin());
            int lo = std::max(0, pos - 12);
            int hi = std::min(static_cast<int>(h_le1_vals_.size()), pos + 12);
            for (int ri = lo; ri < hi; ++ri) {
                uint64_t r = h_le1_vals_[ri];
                uint32_t rm = h_le1_meta_[ri];
                if (r == target) continue;
                if (target > r) push_shift(target - r, r, rm, OP_ADD, 0);
                else push_shift(r - target, r, rm, OP_SUB, 1);
                if (r <= value_limit_ - target) push_shift(target + r, r, rm, OP_SUB, 0);
            }
            // Smallest R in h_le1_vals_ (covers cheap K and D1 small shifts T +- r)
            int n_small_r = std::min<int>(28, static_cast<int>(h_le1_vals_.size()));
            for (int ri = 0; ri < n_small_r; ++ri) {
                uint64_t r = h_le1_vals_[ri];
                uint32_t rm = h_le1_meta_[ri];
                if (r == target) continue;
                if (target > r) push_shift(target - r, r, rm, OP_ADD, 0);
                else push_shift(r - target, r, rm, OP_SUB, 1);
                if (r <= value_limit_ - target) push_shift(target + r, r, rm, OP_SUB, 0);
            }
        }

        if (!k8_shifts.empty()) {
            int ns = static_cast<int>(k8_shifts.size());
            cuda_check(cudaMemcpy(dev_->d_k8_shifts, k8_shifts.data(),
                                  static_cast<size_t>(ns) * sizeof(K8ShiftGoal),
                                  cudaMemcpyHostToDevice), "cpy k8 shifts");
            dim3 g8a((n_le2 + kBlock - 1) / kBlock, ns);
            k_probe_k8_shifts_fastdiv<<<g8a, kBlock>>>(
                dev_->d_k8_shifts, ns, value_limit_, max_cost_budget,
                dev_->d_le2_vals, dev_->d_le2_meta, dev_->d_le2_div, n_le2,
                dev_->d_ht_keys, dev_->d_ht_idx, dev_->ht_mask,
                dev_->d_bloom, dev_->bloom_block_mask, bt,
                dev_->d_hits, dev_->d_hit_count);
        }

        // 8B: L2-resident le1_ht-first scan over ALL M in sorted_le2 with q0 +- 2 -> Q in le2 U D3_bloom
        {
            int b8b = (n_le2 + kBlock - 1) / kBlock;
            k_probe_k8_qm_le2<<<b8b, kBlock>>>(
                target, value_limit_, max_cost_budget,
                dev_->d_le2_vals, dev_->d_le2_meta, n_le2,
                dev_->d_le1_ht_keys, dev_->d_le1_ht_meta, dev_->le1_ht_mask,
                dev_->d_ht_keys, dev_->d_ht_idx, dev_->ht_mask,
                dev_->d_bloom, dev_->bloom_block_mask, bt,
                dev_->d_hits, dev_->d_hit_count);
        }

        // 8C: Streamed fresh D2 multipliers in [T^0.25, T^0.75] with L2-first le1_ht filter (ultra-fast)
        if (n_d1 > 0 && target >= 64ULL) {
            double td = static_cast<double>(target);
            uint64_t rlo = std::max<uint64_t>(2ULL, static_cast<uint64_t>(std::pow(td, 0.25)));
            uint64_t rhi = std::min<uint64_t>(target / 2ULL, static_cast<uint64_t>(std::pow(td, 0.75)) + 16ULL);
            std::vector<D2RangeSegment> segs;
            uint64_t tot_avail = 0ULL;
            build_d2_range_segs(rlo, rhi, segs, tot_avail);
            if (!segs.empty() && tot_avail > 0ULL) {
                int n_segs = static_cast<int>(segs.size());
                uint32_t n_samp = static_cast<uint32_t>(std::min<uint64_t>(tot_avail, 262144ULL));
                cuda_check(cudaMemcpy(dev_->d_d2_segs, segs.data(),
                                      static_cast<size_t>(n_segs) * sizeof(D2RangeSegment),
                                      cudaMemcpyHostToDevice), "cpy k8c segs");
                int blks = static_cast<int>((n_samp + kBlock - 1U) / kBlock);
                k_probe_k8_stream_le1_first<<<blks, kBlock>>>(
                    target, value_limit_, max_cost_budget,
                    dev_->d_K, dev_->d_D1, dev_->d_d2_segs, n_segs, tot_avail, n_samp,
                    dev_->d_le1_ht_keys, dev_->d_le1_ht_meta, dev_->le1_ht_mask,
                    dev_->d_ht_keys, dev_->d_ht_idx, dev_->d_le2_meta, dev_->ht_mask,
                    dev_->d_bloom, dev_->bloom_block_mask, bt,
                    dev_->d_hits, dev_->d_hit_count);
            }
        }
        cuda_check(cudaDeviceSynchronize(), "k8 sync");
        st.k8_ms = ms_since(t0);
    }

    // Kernel 9 (v4 Upgrade 2B): High-Density 7-op (D2 +- D2) * D1 +- D1
    if (!fast_hub_only && cfg_.enable_kernel9 && max_cost_budget >= 4 && n_le1 >= 2 && n_le2 >= 2 && target >= 8ULL) {
        auto t0 = Clock::now();
        uint32_t zero_p = 0U;
        cuda_check(cudaMemcpy(dev_->d_d1_peel_cnt, &zero_p, sizeof(uint32_t), cudaMemcpyHostToDevice), "zero peel_cnt");

        int m_str = std::max(1, (n_le1 + 4095) / 4096);
        int r_str = std::max(1, (n_le1 + 4095) / 4096);
        int n_m_u = (n_le1 + m_str - 1) / m_str;
        int n_r_u = (n_le1 + r_str - 1) / r_str;
        int p_blks = std::min(4096, std::max(128, dev_info_.sm_count * 16));
        k_find_d1_peels<<<p_blks, kBlock>>>(
            target, value_limit_, max_cost_budget,
            dev_->d_le1_vals, dev_->d_le1_meta, dev_->d_le1_div,
            n_m_u, m_str, n_r_u, r_str,
            dev_->d_d1_peels_raw, dev_->d_d1_peel_cnt);
        cuda_check(cudaDeviceSynchronize(), "k9a sync");

        uint32_t raw_peels = 0U;
        cuda_check(cudaMemcpy(&raw_peels, dev_->d_d1_peel_cnt, sizeof(uint32_t), cudaMemcpyDeviceToHost), "get peel_cnt");
        uint32_t cp_peels = std::min<uint32_t>(raw_peels, kMaxRawD1Peels);
        if (cp_peels > 0U) {
            std::vector<D1PeelGoal> raw_pg(cp_peels);
            cuda_check(cudaMemcpy(raw_pg.data(), dev_->d_d1_peels_raw,
                                  static_cast<size_t>(cp_peels) * sizeof(D1PeelGoal),
                                  cudaMemcpyDeviceToHost), "d2h peels");
            // Rank peels by lowest (extra_cost + bit_width_proxy): smallest Q with lowest op cost first!
            std::sort(raw_pg.begin(), raw_pg.end(), [](const D1PeelGoal& a, const D1PeelGoal& b) {
                if (a.Q != b.Q) return a.Q < b.Q;
                return a.extra_cost < b.extra_cost;
            });
            // Deduplicate by Q keeping cheapest extra_cost, then rank by bit-length + 3*extra_cost
            std::vector<D1PeelGoal> uniq_pg;
            uniq_pg.reserve(cp_peels);
            for (const auto& pg : raw_pg) {
                if (uniq_pg.empty() || uniq_pg.back().Q != pg.Q) {
                    uniq_pg.push_back(pg);
                }
            }
            std::sort(uniq_pg.begin(), uniq_pg.end(), [](const D1PeelGoal& a, const D1PeelGoal& b) {
                int ba = 64 - __builtin_clzll(a.Q | 1ULL);
                int bb = 64 - __builtin_clzll(b.Q | 1ULL);
                int sa = ba + static_cast<int>(a.extra_cost) * 4;
                int sb = bb + static_cast<int>(b.extra_cost) * 4;
                if (sa != sb) return sa < sb;
                return a.Q < b.Q;
            });
            int keep_p = std::min<int>({static_cast<int>(uniq_pg.size()), cfg_.k9_max_peels, kMaxD1Peels});
            h_d1_peels_.assign(uniq_pg.begin(), uniq_pg.begin() + keep_p);
            st.k9_peels_found = static_cast<uint32_t>(keep_p);

            if (keep_p > 0) {
                cuda_check(cudaMemcpy(dev_->d_d1_peels, h_d1_peels_.data(),
                                      static_cast<size_t>(keep_p) * sizeof(D1PeelGoal),
                                      cudaMemcpyHostToDevice), "cpy k9 peels");
                int le2_str = (n_le2 > 524288) ? 2 : 1;
                int n_th = (n_le2 + le2_str - 1) / le2_str;
                dim3 g9b((n_th + kBlock - 1) / kBlock, keep_p);
                k_probe_k9_d2_add_d2<<<g9b, kBlock>>>(
                    dev_->d_d1_peels, keep_p, value_limit_, max_cost_budget,
                    dev_->d_le2_vals, dev_->d_le2_meta, n_le2, le2_str,
                    dev_->d_ht_keys, dev_->d_ht_idx, dev_->ht_mask,
                    dev_->d_bloom, dev_->bloom_block_mask, bt,
                    dev_->d_hits, dev_->d_hit_count);
                cuda_check(cudaDeviceSynchronize(), "k9b sync");
            }
        }
        st.k9_ms = ms_since(t0);
    }

    // Kernel 10 (v4 Upgrade 3): First-Class Exact-Div Target Scaling T' = T * b (b in K_local U D1)
    if (!fast_hub_only && cfg_.enable_kernel10 && max_cost_budget >= 3 && n_le1 >= 1 && target >= 2ULL) {
        auto t0 = Clock::now();
        std::unordered_set<uint64_t> seen_tp;
        h_exact_div_goals_.reserve(kMaxExactDivGoals);

        auto push_ediv = [&](uint64_t tp, uint32_t b_meta, uint16_t sk, uint8_t sop, uint8_t ec) {
            if (static_cast<int>(h_exact_div_goals_.size()) >= kMaxExactDivGoals) return;
            if (tp < 4ULL || tp > value_limit_) return;
            if (static_cast<int>(ec) > max_cost_budget + 1) return;
            if (!seen_tp.insert(tp).second) return;
            uint64_t sq = isqrt64(tp);
            ExactDivGoal g{};
            g.T_scaled = tp;
            g.a_max = sq + std::max<uint64_t>(1024ULL, sq >> 4);
            g.b_meta = b_meta;
            g.shift_k_idx = sk;
            g.shift_op = sop;
            g.extra_cost = ec;
            h_exact_div_goals_.push_back(g);
        };

        // 10.1: All valid b in K_local with 2 <= b and T * b <= value_limit_
        const uint64_t max_b_direct = value_limit_ / target;
        if (max_b_direct >= 2ULL) {
            std::vector<int> valid_ki;
            for (int ki = 0; ki < n_k; ++ki) {
                if (h_K_[ki] >= 2ULL && h_K_[ki] <= max_b_direct) valid_ki.push_back(ki);
            }
            int k_cap = std::min<int>(cfg_.k10_max_k_div, static_cast<int>(valid_ki.size()));
            for (int idx = 0; idx < k_cap; ++idx) {
                int ki = valid_ki[idx];
                uint32_t bm = pack_le2_meta(0U, 0U, static_cast<uint32_t>(ki), 0U);
                push_ediv(target * h_K_[ki], bm, 0xFFFFU, 0, 1);
            }
            // 10.2: Valid b in D1 with 2 <= b and T * b <= value_limit_ (smallest & diverse scales)
            if (max_cost_budget >= 4 && !h_le1_vals_.empty() && cfg_.k10_max_d1_div > 0) {
                auto it_hi = std::upper_bound(h_le1_vals_.begin(), h_le1_vals_.end(), max_b_direct);
                int hi = static_cast<int>(it_hi - h_le1_vals_.begin());
                std::vector<int> d1_idx;
                d1_idx.reserve(static_cast<size_t>(hi));
                for (int i = 0; i < hi; ++i) {
                    if (h_le1_vals_[i] >= 2ULL && meta_tier(h_le1_meta_[i]) == 1U) {
                        d1_idx.push_back(i);
                    }
                }
                int nd1 = static_cast<int>(d1_idx.size());
                int d1_cap = std::min(cfg_.k10_max_d1_div, nd1);
                // First half: smallest D1 divisors; second half: evenly spread up to max_b_direct
                int half_d1 = std::min(d1_cap, (d1_cap + 1) / 2);
                for (int j = 0; j < half_d1; ++j) {
                    int li = d1_idx[j];
                    push_ediv(target * h_le1_vals_[li], h_le1_meta_[li], 0xFFFFU, 0, 2);
                }
                for (int j = half_d1; j < d1_cap; ++j) {
                    int pos = half_d1 + ((j - half_d1) * (nd1 - half_d1)) / std::max(1, d1_cap - half_d1);
                    int li = d1_idx[pos];
                    push_ediv(target * h_le1_vals_[li], h_le1_meta_[li], 0xFFFFU, 0, 2);
                }
            }
        }

        // 10.3: Shifted exact-div |T - k| * b <= V_max (crucial when T > V_max / 2!)
        if (max_cost_budget >= 4 && cfg_.k10_max_shift_div > 0 && n_k >= 2) {
            auto it = std::lower_bound(h_K_.begin(), h_K_.end(), target);
            int pos = static_cast<int>(it - h_K_.begin());
            int lo = std::max(0, pos - 4);
            int hi = std::min(n_k, pos + 4);
            std::vector<std::pair<uint64_t, std::pair<int, uint8_t>>> near_k;
            for (int ki = lo; ki < hi; ++ki) {
                uint64_t kv = h_K_[ki];
                if (kv == target) continue;
                uint64_t diff = (target > kv) ? (target - kv) : (kv - target);
                if (diff < 2ULL || diff > value_limit_ / 2ULL) continue;
                near_k.push_back({diff, {ki, static_cast<uint8_t>((target > kv) ? 1 : 2)}});
            }
            std::sort(near_k.begin(), near_k.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
            int added_sh = 0;
            for (size_t s = 0; s < std::min<size_t>(3, near_k.size()) && added_sh < cfg_.k10_max_shift_div; ++s) {
                uint64_t diff = near_k[s].first;
                int sk = near_k[s].second.first;
                uint8_t sop = near_k[s].second.second;
                int per_sh = 0;
                for (int bi = 0; bi < n_k && per_sh < 2 && added_sh < cfg_.k10_max_shift_div; ++bi) {
                    uint64_t bv = h_K_[bi];
                    if (bv < 2ULL) continue;
                    uint64_t tp = 0ULL;
                    if (mul_le_limit(diff, bv, value_limit_, tp)) {
                        uint32_t bm = pack_le2_meta(0U, 0U, static_cast<uint32_t>(bi), 0U);
                        size_t prev = h_exact_div_goals_.size();
                        push_ediv(tp, bm, static_cast<uint16_t>(sk), sop, 2);
                        if (h_exact_div_goals_.size() > prev) { ++per_sh; ++added_sh; }
                    }
                }
            }
        }

        int ng10 = static_cast<int>(h_exact_div_goals_.size());
        st.k10_div_goals = static_cast<uint32_t>(ng10);
        if (ng10 > 0) {
            cuda_check(cudaMemcpy(dev_->d_exact_div_goals, h_exact_div_goals_.data(),
                                  static_cast<size_t>(ng10) * sizeof(ExactDivGoal),
                                  cudaMemcpyHostToDevice), "cpy k10 goals");

            // 10A: Direct + Additive + le1 x le1 Bilinear across ALL ng10 goals
            {
                dim3 g10a((n_le1 + kBlock - 1) / kBlock, ng10);
                k_probe_k10_direct_le1<<<g10a, kBlock>>>(
                    dev_->d_exact_div_goals, ng10, value_limit_, max_cost_budget,
                    std::max(12, cfg_.knn_le1 / 2),
                    dev_->d_le1_vals, dev_->d_le1_meta, n_le1,
                    dev_->d_ht_keys, dev_->d_ht_idx, dev_->d_le2_meta, dev_->ht_mask,
                    dev_->d_bloom, dev_->bloom_block_mask, bt,
                    dev_->d_hits, dev_->d_hit_count);
            }

            // 10B: Q*M +- R (both L2-first D3*D2+-D1 and balanced le2*le2+-Bloom) on top 8 goals
            int ng10b = std::min(8, ng10);
            if (ng10b > 0 && n_le2 > 0) {
                int le2_str = (n_le2 > 524288) ? 2 : 1;
                int n_th = (n_le2 + le2_str - 1) / le2_str;
                dim3 g10b((n_th + kBlock - 1) / kBlock, ng10b);
                k_probe_k10_qm<<<g10b, kBlock>>>(
                    dev_->d_exact_div_goals, ng10b, value_limit_, max_cost_budget,
                    dev_->d_le2_vals, dev_->d_le2_meta, n_le2, le2_str,
                    dev_->d_le1_ht_keys, dev_->d_le1_ht_meta, dev_->le1_ht_mask,
                    dev_->d_ht_keys, dev_->d_ht_idx, dev_->ht_mask,
                    dev_->d_bloom, dev_->bloom_block_mask, bt,
                    dev_->d_hits, dev_->d_hit_count);
            }

            // 10C: Full le2 x le2 Bilinear on top 4 goals
            int ng10c = std::min(4, ng10);
            if (ng10c > 0 && n_le2 > 0) {
                dim3 g10c((n_le2 + kBlock - 1) / kBlock, ng10c);
                k_probe_k10_bilinear_le2<<<g10c, kBlock>>>(
                    dev_->d_exact_div_goals, ng10c, value_limit_, max_cost_budget,
                    std::max(4, cfg_.knn_d2 / 3), std::max(8, cfg_.knn_le1 / 3),
                    dev_->d_le2_vals, dev_->d_le2_meta, n_le2,
                    dev_->d_ht_keys, dev_->d_ht_idx, dev_->ht_mask,
                    dev_->d_bloom, dev_->bloom_block_mask, bt,
                    dev_->d_hits, dev_->d_hit_count);
            }
            cuda_check(cudaDeviceSynchronize(), "k10 sync");
        }
        st.k10_ms = ms_since(t0);
    }

    auto t_ver = Clock::now();
    uint32_t raw_cnt = 0;
    cuda_check(cudaMemcpy(&raw_cnt, dev_->d_hit_count, sizeof(uint32_t), cudaMemcpyDeviceToHost), "get hit_cnt");
    st.raw_hits = raw_cnt;
    uint32_t copy_cnt = std::min<uint32_t>(raw_cnt, kMaxRawHits);

    if (copy_cnt > 0) {
        std::vector<RawBilinearHit> raw_hits(copy_cnt);
        cuda_check(cudaMemcpy(raw_hits.data(), dev_->d_hits, copy_cnt * sizeof(RawBilinearHit), cudaMemcpyDeviceToHost), "d2h hits");

        std::sort(raw_hits.begin(), raw_hits.end(), [](const RawBilinearHit& a, const RawBilinearHit& b) {
            if (a.est_cost != b.est_cost) return a.est_cost < b.est_cost;
            if (a.r_src != b.r_src) return a.r_src < b.r_src;
            return a.kernel_id < b.kernel_id;
        });

        int best_found_cost = max_cost_budget;
        std::unordered_set<uint64_t> seen_fp;
        int bloom_verifies = 0;

        for (const auto& rh : raw_hits) {
            // raw_hits is sorted ascending by est_cost: stop early once cost exceeds best_found_cost + 2
            // or once we already have plenty of distinct verified hits at/below this cost!
            if (!verified.empty() && rh.est_cost > best_found_cost + 2) break;
            if (verified.size() >= 24 && rh.est_cost > best_found_cost + 1) continue;
            if (verified.size() >= 48 && rh.est_cost >= best_found_cost) break;
            if (rh.r_src == RSRC_BLOOM) {
                if (bloom_verifies >= 96 && !verified.empty() && rh.est_cost > best_found_cost) continue;
                ++st.d3_bloom_candidates;
                ++bloom_verifies;
            }

            VerifiedBilinearCandidate cand;
            bool was_fp = false;
            if (reconstruct_and_verify_hit(rh, target, max_cost_budget, cand, was_fp)) {
                std::vector<uint64_t> sv = cand.new_vals;
                std::sort(sv.begin(), sv.end());
                uint64_t fp = 0x9e3779b97f4a7c15ULL;
                for (uint64_t v : sv) fp = splitmix64(fp ^ v);

                if (seen_fp.insert(fp).second) {
                    if (cand.net_ops < best_found_cost) best_found_cost = cand.net_ops;
                    if (cand.kernel_id < kNumKernels) ++st.hits_by_kernel[cand.kernel_id];
                    if (cand.k5_subkind == K5_SUB_STREAM) ++st.k5_stream_hits;
                    else if (cand.k5_subkind == K5_SUB_EDIV) ++st.ediv_k5_hits;
                    ++st.verified_hits;
                    verified.push_back(std::move(cand));
                }
            } else if (was_fp) {
                ++st.d3_false_positives;
            }
        }

        std::sort(verified.begin(), verified.end(),
                  [](const VerifiedBilinearCandidate& a, const VerifiedBilinearCandidate& b) {
                      if (a.net_ops != b.net_ops) return a.net_ops < b.net_ops;
                      if (a.shared_d1_saved != b.shared_d1_saved) return a.shared_d1_saved > b.shared_d1_saved;
                      return a.r_src < b.r_src;
                  });
    }

    if (out_small_rems) {
        uint32_t sr_cnt = 0;
        cuda_check(cudaMemcpy(&sr_cnt, dev_->d_small_rem_count, sizeof(uint32_t), cudaMemcpyDeviceToHost), "get sr_cnt");
        uint32_t copy_sr = std::min<uint32_t>(sr_cnt, kMaxSmallRems);
        if (copy_sr > 0) {
            out_small_rems->resize(copy_sr);
            cuda_check(cudaMemcpy(out_small_rems->data(), dev_->d_small_rems, copy_sr * sizeof(SmallRemRecord), cudaMemcpyDeviceToHost), "d2h sr");
            std::sort(out_small_rems->begin(), out_small_rems->end(),
                      [](const SmallRemRecord& a, const SmallRemRecord& b) {
                          if (a.r_val != b.r_val) return a.r_val < b.r_val;
                          return a.base_cost < b.base_cost;
                      });
        }
    }

    st.cpu_verify_ms = ms_since(t_ver);
    st.total_ms = ms_since(t_start);
    if (out_stats) *out_stats = st;
    return verified;
}

bool GpuBilinearOracle::resolve_value_from_bank(
    uint64_t val,
    uint32_t known_meta,
    std::vector<uint64_t>& append_new_vals,
    uint8_t* out_rsrc) const {
    if (val == 0ULL || val > value_limit_) return false;
    if (h_K_map_.contains(val)) {
        if (out_rsrc) *out_rsrc = 0;
        return true;
    }
    if (known_meta != kMetaNone) {
        uint64_t chk = 0ULL;
        if (!reconstruct_le2_meta(known_meta, chk, append_new_vals) || chk != val) return false;
        if (out_rsrc) *out_rsrc = 1;
        return true;
    }
    uint8_t rs = 0;
    int nom = 0;
    if (!verify_bloom_value_cpu(val, nullptr, 0, append_new_vals, rs, nom)) return false;
    if (out_rsrc) *out_rsrc = rs;
    return true;
}

C3CollisionResult GpuBilinearOracle::collect_c3_bwd_hubs(
    const std::vector<uint64_t>& targets,
    const std::vector<int>& target_excl_costs,
    int samples_per_target) {
    auto t_start = Clock::now();
    C3CollisionResult res{};

    const int n_t = static_cast<int>(std::min<size_t>(targets.size(), static_cast<size_t>(kMaxC3Targets)));
    if (n_t < 2 || dev_->n_le2 == 0 || samples_per_target <= 0) {
        res.total_ms = ms_since(t_start);
        return res;
    }

    cuda_check(cudaSetDevice(cfg_.device_id), "c3 cudaSetDevice");

    uint32_t zero_u = 0U;
    uint32_t zero2[2] = {0U, 0U};
    cuda_check(cudaMemcpy(dev_->d_c3_tuple_cnt, &zero_u, sizeof(uint32_t), cudaMemcpyHostToDevice), "c3 zero cnt");
    cuda_check(cudaMemcpy(dev_->d_c3_hub_cnts, zero2, sizeof(zero2), cudaMemcpyHostToDevice), "c3 zero hcnts");
    cuda_check(cudaMemcpy(dev_->d_c3_stats, zero2, sizeof(zero2), cudaMemcpyHostToDevice), "c3 zero stats");

    const uint32_t per_target_cap = std::max<uint32_t>(4096U, kMaxC3Tuples / static_cast<uint32_t>(n_t));
    const int n_d1 = static_cast<int>(h_D1_.size());
    const int bt = bloom_tier_;
    constexpr int kBlock = 256;

    // Step 1: Collect backward (q, packed_val) tuples across all M_t candidate targets on full K_bb
    auto t_col = Clock::now();
    std::vector<D2RangeSegment> segs;
    for (int ti = 0; ti < n_t; ++ti) {
        uint64_t T = targets[ti];
        if (T < 16ULL || T > value_limit_) continue;
        int max_lc = (ti < static_cast<int>(target_excl_costs.size()) && target_excl_costs[ti] > 0)
            ? target_excl_costs[ti] : 8;
        if (max_lc < 3) continue;

        cuda_check(cudaMemcpy(dev_->d_c3_target_cnt, &zero_u, sizeof(uint32_t), cudaMemcpyHostToDevice),
                   "c3 zero tcnt");

        double td = static_cast<double>(T);
        // 1A: Exact sorted_le2 multipliers (covers tier 0/1/2 M in [T^0.30, T^0.70])
        uint64_t m_lo_le2 = std::max<uint64_t>(2ULL, static_cast<uint64_t>(std::pow(td, 0.30)));
        uint64_t m_hi_le2 = std::min<uint64_t>(T / 2ULL, static_cast<uint64_t>(std::pow(td, 0.70)) + 16ULL);
        if (m_lo_le2 <= m_hi_le2) {
            auto it_lo = std::lower_bound(h_le2_vals_.begin(), h_le2_vals_.end(), m_lo_le2);
            auto it_hi = std::upper_bound(it_lo, h_le2_vals_.end(), m_hi_le2);
            int idx_lo = static_cast<int>(it_lo - h_le2_vals_.begin());
            int idx_hi = static_cast<int>(it_hi - h_le2_vals_.begin());
            if (idx_hi > idx_lo) {
                int cnt = idx_hi - idx_lo;
                int blks = (cnt + kBlock - 1) / kBlock;
                k_collect_bwd_hubs_le2<<<blks, kBlock>>>(
                    T, static_cast<uint8_t>(ti), max_lc, value_limit_,
                    dev_->d_le2_vals, dev_->d_le2_meta, idx_lo, idx_hi,
                    dev_->d_ht_keys, dev_->d_ht_idx, dev_->ht_mask,
                    dev_->d_bloom, dev_->bloom_block_mask, bt,
                    per_target_cap, dev_->d_c3_target_cnt, dev_->d_c3_tuple_cnt,
                    dev_->d_c3_keys_in, dev_->d_c3_vals_in);
            }
        }

        // 1B: Streamed fresh D2 multipliers in [T^0.35, T^0.65]
        if (n_d1 > 0) {
            uint64_t m_lo = std::max<uint64_t>(2ULL, static_cast<uint64_t>(std::pow(td, 0.35)));
            uint64_t m_hi = std::min<uint64_t>(T / 2ULL, static_cast<uint64_t>(std::pow(td, 0.65)) + 16ULL);
            if (m_lo <= m_hi) {
                uint64_t tot_avail = 0ULL;
                build_d2_range_segs_host(h_K_, h_D1_, value_limit_, m_lo, m_hi, segs, tot_avail);
                if (!segs.empty() && tot_avail > 0ULL) {
                    int n_segs = static_cast<int>(segs.size());
                    uint32_t n_samp = static_cast<uint32_t>(std::min<uint64_t>(
                        tot_avail, static_cast<uint64_t>(samples_per_target)));
                    cuda_check(cudaMemcpy(dev_->d_d2_segs, segs.data(),
                                          static_cast<size_t>(n_segs) * sizeof(D2RangeSegment),
                                          cudaMemcpyHostToDevice), "c3 cpy segs");
                    int blks = static_cast<int>((n_samp + kBlock - 1U) / kBlock);
                    k_collect_bwd_hubs_stream<<<blks, kBlock>>>(
                        T, static_cast<uint8_t>(ti), max_lc, value_limit_,
                        dev_->d_K, dev_->d_D1, dev_->d_d2_segs, n_segs, tot_avail, n_samp,
                        dev_->d_ht_keys, dev_->d_ht_idx, dev_->d_le2_meta, dev_->ht_mask,
                        dev_->d_bloom, dev_->bloom_block_mask, bt,
                        per_target_cap, dev_->d_c3_target_cnt, dev_->d_c3_tuple_cnt,
                        dev_->d_c3_keys_in, dev_->d_c3_vals_in);
                    cuda_check(cudaDeviceSynchronize(), "c3 stream sync");
                }
            }
        }
    }
    cuda_check(cudaDeviceSynchronize(), "c3 collect sync");
    res.collect_ms = ms_since(t_col);

    uint32_t raw_tuples = 0U;
    cuda_check(cudaMemcpy(&raw_tuples, dev_->d_c3_tuple_cnt, sizeof(uint32_t), cudaMemcpyDeviceToHost),
               "c3 get tuple_cnt");
    uint32_t n_tuples = std::min<uint32_t>(raw_tuples, kMaxC3Tuples);
    res.tuples_collected = static_cast<uint64_t>(n_tuples);
    if (n_tuples < 2U) {
        res.total_ms = ms_since(t_start);
        return res;
    }

    // Step 2: GPU Radix Sort (keys=q, vals=packed) via cub::DeviceRadixSort::SortPairs!
    auto t_sort = Clock::now();
    size_t needed_tb = 0;
    cuda_check(
        cub::DeviceRadixSort::SortPairs(
            nullptr, needed_tb,
            dev_->d_c3_keys_in, dev_->d_c3_keys_out,
            dev_->d_c3_vals_in, dev_->d_c3_vals_out,
            static_cast<int>(n_tuples)),
        "cub c3 temp check");
    if (needed_tb > dev_->c3_sort_temp_bytes) {
        if (dev_->d_c3_sort_temp) cudaFree(dev_->d_c3_sort_temp);
        dev_->c3_sort_temp_bytes = needed_tb;
        cuda_check(cudaMalloc(&dev_->d_c3_sort_temp, dev_->c3_sort_temp_bytes), "c3 realloc temp");
    }
    size_t tb = dev_->c3_sort_temp_bytes;
    cuda_check(
        cub::DeviceRadixSort::SortPairs(
            dev_->d_c3_sort_temp, tb,
            dev_->d_c3_keys_in, dev_->d_c3_keys_out,
            dev_->d_c3_vals_in, dev_->d_c3_vals_out,
            static_cast<int>(n_tuples)),
        "cub c3 sort pairs");
    cuda_check(cudaDeviceSynchronize(), "c3 sort sync");
    res.sort_ms = ms_since(t_sort);

    // Step 3: Extract collided runs (k >= 2 distinct targets, q not in K_bb) on GPU
    auto t_ext = Clock::now();
    int ext_blks = static_cast<int>((n_tuples + kBlock - 1U) / kBlock);
    k_extract_c3_collisions<<<ext_blks, kBlock>>>(
        dev_->d_c3_keys_out, dev_->d_c3_vals_out, n_tuples,
        dev_->d_ht_keys, dev_->d_ht_idx, dev_->d_le2_meta, dev_->ht_mask,
        dev_->d_bloom, dev_->bloom_block_mask, bt,
        dev_->d_c3_hubs, dev_->d_c3_hub_cnts, dev_->d_c3_stats);
    cuda_check(cudaDeviceSynchronize(), "c3 extract sync");

    uint32_t h_hub_cnts[2] = {0U, 0U};
    uint32_t h_stats[2] = {0U, 0U};
    cuda_check(cudaMemcpy(h_hub_cnts, dev_->d_c3_hub_cnts, sizeof(h_hub_cnts), cudaMemcpyDeviceToHost),
               "c3 d2h hcnts");
    cuda_check(cudaMemcpy(h_stats, dev_->d_c3_stats, sizeof(h_stats), cudaMemcpyDeviceToHost),
               "c3 d2h stats");
    res.collided_hubs_2t = h_stats[0];
    res.collided_hubs_3t = h_stats[1];

    const uint32_t half_cap = kMaxC3Hubs / 2U;
    uint32_t n_prio = std::min<uint32_t>(h_hub_cnts[0], half_cap);
    uint32_t n_gen = std::min<uint32_t>(h_hub_cnts[1], half_cap);
    res.hubs.resize(static_cast<size_t>(n_prio + n_gen));
    if (n_prio > 0U) {
        cuda_check(cudaMemcpy(res.hubs.data(), dev_->d_c3_hubs,
                              static_cast<size_t>(n_prio) * sizeof(C3CollidedHub),
                              cudaMemcpyDeviceToHost), "c3 d2h prio hubs");
    }
    if (n_gen > 0U) {
        cuda_check(cudaMemcpy(res.hubs.data() + n_prio, dev_->d_c3_hubs + half_cap,
                              static_cast<size_t>(n_gen) * sizeof(C3CollidedHub),
                              cudaMemcpyDeviceToHost), "c3 d2h gen hubs");
    }

    res.extract_ms = ms_since(t_ext);
    res.total_ms = ms_since(t_start);
    return res;
}

bool GpuBilinearOracle::debug_check_le2(uint64_t val, uint32_t& out_meta) const {
    cuda_check(cudaSetDevice(cfg_.device_id), "dbg le2 setdev");
    k_debug_check_le2<<<1, 1>>>(
        val, dev_->d_ht_keys, dev_->d_ht_idx, dev_->d_le2_meta, dev_->ht_mask,
        dev_->d_dbg_found, dev_->d_dbg_meta);
    int f = 0;
    uint32_t m = kMetaNone;
    cuda_check(cudaMemcpy(&f, dev_->d_dbg_found, sizeof(int), cudaMemcpyDeviceToHost), "dbg le2 f");
    cuda_check(cudaMemcpy(&m, dev_->d_dbg_meta, sizeof(uint32_t), cudaMemcpyDeviceToHost), "dbg le2 m");
    out_meta = m;
    return f != 0;
}

bool GpuBilinearOracle::debug_check_d3_bloom(uint64_t val) const {
    if (!dev_->d_bloom) return false;
    cuda_check(cudaSetDevice(cfg_.device_id), "dbg bloom setdev");
    k_debug_check_bloom<<<1, 1>>>(val, dev_->d_bloom, dev_->bloom_block_mask, dev_->d_dbg_found);
    int f = 0;
    cuda_check(cudaMemcpy(&f, dev_->d_dbg_found, sizeof(int), cudaMemcpyDeviceToHost), "dbg bloom f");
    return f != 0;
}

}  // namespace bilinear_mitm
