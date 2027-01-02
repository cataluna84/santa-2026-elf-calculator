#include "gpu_d2_oracle.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace d2_engine {

namespace {

inline void cuda_check(cudaError_t err, const char* expr, const char* file, int line) {
    if (err != cudaSuccess) {
        char buf[512];
        std::snprintf(
            buf,
            sizeof(buf),
            "CUDA error at %s:%d (%s): %s",
            file,
            line,
            expr,
            cudaGetErrorString(err));
        throw std::runtime_error(buf);
    }
}

#define CUDA_CHECK(x) cuda_check((x), #x, __FILE__, __LINE__)

constexpr uint64_t kSeed0 = 0x243f6a8885a308d3ULL;
constexpr uint64_t kSeed1 = 0x13198a2e03707344ULL;

constexpr uint32_t kHtKSize = 2048;
constexpr uint32_t kHtKMask = kHtKSize - 1;
constexpr uint32_t kMaxRawHits = 16384;
constexpr uint32_t kMaxTailD1 = 4000000;
constexpr uint32_t kMaxSmallRems = 4096;
constexpr int kMaxGoalsConst = 512;

struct RawHit {
    uint8_t form;
    uint8_t goal_kind;
    uint8_t combine_op;
    uint8_t dir_flag;
    uint8_t need_w1;
    uint8_t need_w2;
    uint16_t pad;
    uint32_t extra_a;
    uint32_t extra_b;
    uint32_t prefer_s_idx;
    uint64_t mid_val;
    uint64_t v1_need;
    uint64_t v2_need;
    D2Witness known_w1;
};

struct TailD1Entry {
    uint64_t val;
    uint32_t s_idx;
    uint16_t k_idx;
    uint8_t op_dir;
    uint8_t pad;
};

constexpr uint32_t kMaxRawJointHits = 4096;
constexpr uint32_t kMaxVerJointHits = 512;

struct RawJointHit {
    uint8_t need_w_wit;   // 1 = must recover w in K/S1/D2 (or promote to mode 2 if allow_mode2)
    uint8_t allow_mode2;  // 1 = if w not in D2, still emit mode=2 (r1,r2 verified in K/S1/D2)
    uint8_t m1_tier;      // 0 = 1, 1 = K, 2 = S1
    uint8_t m2_tier;      // 0 = 1, 1 = K, 2 = S1
    uint8_t op1;          // OP_ADD or OP_SUB
    uint8_t op2;          // OP_ADD or OP_SUB
    uint8_t dir1;         // 0: P1 op1 r1, 1: r1 - P1
    uint8_t dir2;         // 0: P2 op2 r2, 1: r2 - P2
    uint32_t m1_idx;
    uint32_t m2_idx;
    uint64_t w_val;
    uint64_t p1_val;
    uint64_t p2_val;
    uint64_t r1_val;
    uint64_t r2_val;
    D2Witness known_w;    // populated when need_w_wit == 0 && allow_mode2 == 0
};

// ============================================================================
// Device Helpers: 2-Half 64-Bit-Word Blocked Bloom Filter + Open Hash Tables
// ============================================================================

__device__ __forceinline__ uint64_t mask4_from(uint64_t bits) {
    return (1ULL << (bits & 63U)) | (1ULL << ((bits >> 6) & 63U)) |
           (1ULL << ((bits >> 12) & 63U)) | (1ULL << ((bits >> 18) & 63U));
}

// Sector-blocked Bloom: each key sets 16 bits (4 per word) inside one 32-byte DRAM sector, so an
// insert or probe touches exactly one sector. The two halves form one contiguous block space.
__device__ __forceinline__ uint64_t bloom_hash(uint64_t val) { return sm64(val ^ kSeed0); }

__device__ __forceinline__ uint64_t bloom_block_idx(uint64_t h, uint64_t half_words) {
    return __umul64hi(h, half_words >> 1);  // (2 * half_words) / 4 blocks
}

__device__ __forceinline__ uint64_t* bloom_block_ptr(
    uint64_t* bloom0, uint64_t* bloom1, uint64_t half_words, uint64_t blk) {
    const uint64_t w = blk << 2;
    return (w < half_words) ? &bloom0[w] : &bloom1[w - half_words];
}

__device__ __forceinline__ void bloom_masks(uint64_t h, uint64_t m[4]) {
    const uint64_t h2 = sm64(h ^ kSeed1);
    m[0] = mask4_from(h);
    m[1] = mask4_from(h >> 24);
    m[2] = mask4_from(h2);
    m[3] = mask4_from(h2 >> 24);
}

__device__ __forceinline__ void bloom_or_hashed(
    uint64_t* __restrict__ bloom0, uint64_t* __restrict__ bloom1, uint64_t half_words, uint64_t h) {
    uint64_t* base = bloom_block_ptr(bloom0, bloom1, half_words, bloom_block_idx(h, half_words));
    uint64_t m[4];
    bloom_masks(h, m);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        atomicOr(reinterpret_cast<unsigned long long*>(base + i), static_cast<unsigned long long>(m[i]));
    }
}

__device__ __forceinline__ bool bloom_test(
    const uint64_t* __restrict__ bloom0,
    const uint64_t* __restrict__ bloom1,
    uint64_t half_words,
    uint64_t val) {
    if (val == 0ULL) return false;
    const uint64_t h = bloom_hash(val);
    const uint64_t* base = bloom_block_ptr(const_cast<uint64_t*>(bloom0), const_cast<uint64_t*>(bloom1),
                                           half_words, bloom_block_idx(h, half_words));
    const ulonglong2* q = reinterpret_cast<const ulonglong2*>(base);
    const ulonglong2 a = __ldg(q);
    const ulonglong2 b = __ldg(q + 1);
    uint64_t m[4];
    bloom_masks(h, m);
    return ((a.x & m[0]) == m[0]) & ((a.y & m[1]) == m[1]) & ((b.x & m[2]) == m[2]) & ((b.y & m[3]) == m[3]);
}

// Bucketed Bloom build: keys are staged per 32 KiB slice of the filter; one block per slice then
// builds the slice in shared memory and stores it with coalesced writes (no memset, no DRAM atomics).
constexpr uint32_t kBloomBucketShift = 12;  // 2^12 words = 32 KiB per bucket
constexpr uint32_t kBloomBucketWords = 1U << kBloomBucketShift;
constexpr int kBloomApplyThreads = 512;

struct BloomStage {
    uint64_t* keys;
    uint32_t* counts;
    uint32_t cap;
    uint64_t* ovf_keys;   // sized to the total key bound, so it cannot overflow
    uint32_t* ovf_count;
};

inline uint32_t stage_slots(uint64_t max_keys, uint32_t n_buckets) {
    return static_cast<uint32_t>(max_keys / n_buckets + max_keys / (4ULL * n_buckets) + 16ULL);
}

__device__ __forceinline__ void bloom_stage(const BloomStage& st, uint64_t half_words, uint64_t val) {
    const uint64_t h = bloom_hash(val);
    const uint32_t b = static_cast<uint32_t>((bloom_block_idx(h, half_words) << 2) >> kBloomBucketShift);
    const uint32_t slot = atomicAdd(&st.counts[b], 1U);
    if (slot < st.cap) st.keys[static_cast<size_t>(b) * st.cap + slot] = h;
    else st.ovf_keys[atomicAdd(st.ovf_count, 1U)] = h;
}

__global__ void __launch_bounds__(kBloomApplyThreads) bloom_apply_staged_kernel(
    BloomStage st, uint64_t* __restrict__ bloom0, uint64_t* __restrict__ bloom1, uint64_t half_words) {
    __shared__ unsigned long long sw[kBloomBucketWords];
    const uint32_t b = blockIdx.x;
    for (uint32_t i = threadIdx.x; i < kBloomBucketWords; i += blockDim.x) sw[i] = 0ULL;
    __syncthreads();
    const uint32_t n = min(st.counts[b], st.cap);
    const uint64_t* src = st.keys + static_cast<size_t>(b) * st.cap;
    const uint64_t w0 = static_cast<uint64_t>(b) << kBloomBucketShift;
    for (uint32_t i = threadIdx.x; i < n; i += blockDim.x) {
        const uint64_t h = src[i];
        const uint32_t lw = static_cast<uint32_t>((bloom_block_idx(h, half_words) << 2) - w0);
        uint64_t m[4];
        bloom_masks(h, m);
#pragma unroll
        for (int k = 0; k < 4; ++k) atomicOr(&sw[lw + k], static_cast<unsigned long long>(m[k]));
    }
    __syncthreads();
    uint64_t* dst = (w0 < half_words) ? &bloom0[w0] : &bloom1[w0 - half_words];
    for (uint32_t i = threadIdx.x; i < kBloomBucketWords; i += blockDim.x) dst[i] = sw[i];
}

__global__ void bloom_apply_overflow_kernel(
    BloomStage st, uint64_t* __restrict__ bloom0, uint64_t* __restrict__ bloom1, uint64_t half_words) {
    const uint32_t n = *st.ovf_count;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        bloom_or_hashed(bloom0, bloom1, half_words, st.ovf_keys[i]);
    }
}

__device__ __forceinline__ int32_t ht_find(
    const uint64_t* __restrict__ keys,
    const int32_t* __restrict__ vals,
    uint32_t mask,
    uint64_t target) {
    if (target == 0ULL) return -1;
    uint32_t idx = static_cast<uint32_t>(sm64(target)) & mask;
    while (true) {
        uint64_t k = __ldg(&keys[idx]);
        if (k == target) return __ldg(&vals[idx]);
        if (k == 0ULL) return -1;
        idx = (idx + 1U) & mask;
    }
}

__device__ __forceinline__ void push_raw_hit(
    RawHit* __restrict__ buf,
    uint32_t* __restrict__ counter,
    const RawHit& h) {
    uint32_t slot = atomicAdd(counter, 1U);
    if (slot < kMaxRawHits) {
        buf[slot] = h;
    }
}

__device__ __forceinline__ void push_raw_joint_hit(
    RawJointHit* __restrict__ buf,
    uint32_t* __restrict__ counter,
    const RawJointHit& h) {
    if (*counter < kMaxRawJointHits) {
        uint32_t slot = atomicAdd(counter, 1U);
        if (slot < kMaxRawJointHits) {
            buf[slot] = h;
        }
    }
}

__device__ __forceinline__ void push_small_rem_bucketed(
    const SmallRemCand& c,
    uint64_t tight_thresh,
    uint64_t wide_thresh,
    SmallRemCand* __restrict__ rem_tight,
    uint32_t* __restrict__ rem_tight_cnt,
    SmallRemCand* __restrict__ rem_wide,
    uint32_t* __restrict__ rem_wide_cnt) {
    if (c.R == 0ULL || c.R > wide_thresh) return;
    if (c.R <= tight_thresh) {
        if (*rem_tight_cnt < kMaxSmallRems) {
            uint32_t slot = atomicAdd(rem_tight_cnt, 1U);
            if (slot < kMaxSmallRems) rem_tight[slot] = c;
        }
    } else if (*rem_wide_cnt < kMaxSmallRems) {
        uint32_t slot = atomicAdd(rem_wide_cnt, 1U);
        if (slot < kMaxSmallRems) rem_wide[slot] = c;
    }
}

// Binary search first index in [lo, hi) with arr[idx] >= key
__device__ __forceinline__ int lower_bound_u64(
    const uint64_t* __restrict__ arr, int lo, int hi, uint64_t key) {
    while (lo < hi) {
        int mid = lo + ((hi - lo) >> 1);
        if (arr[mid] < key) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}

// Binary search first index in [lo, hi) with arr[idx] > key
__device__ __forceinline__ int upper_bound_u64(
    const uint64_t* __restrict__ arr, int lo, int hi, uint64_t key) {
    while (lo < hi) {
        int mid = lo + ((hi - lo) >> 1);
        if (arr[mid] <= key) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}

__device__ __forceinline__ int lower_bound_f32(
    const float* __restrict__ arr, int lo, int hi, float key) {
    while (lo < hi) {
        int mid = lo + ((hi - lo) >> 1);
        if (arr[mid] < key) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}

// ============================================================================
// Kernel 0: Build d_S1_f, d_S1_div, and d_htS1 directly on GPU (eliminates CPU loop + 25 MiB H2D!)
// ============================================================================

__global__ void build_s1_tables_kernel(
    const uint64_t* __restrict__ d_S1,
    int nS1,
    uint64_t value_limit,
    float* __restrict__ d_S1_f,
    FastDiv64* __restrict__ d_S1_div,
    uint64_t* __restrict__ d_htS1_keys,
    int32_t* __restrict__ d_htS1_vals,
    uint32_t htS1_mask) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < nS1; i += blockDim.x * gridDim.x) {
        const uint64_t s = d_S1[i];
        d_S1_f[i] = static_cast<float>(s);
        d_S1_div[i] = make_fast_div64(s, value_limit);
        uint32_t idx = static_cast<uint32_t>(sm64(s)) & htS1_mask;
        while (true) {
            unsigned long long prev = atomicCAS(
                reinterpret_cast<unsigned long long*>(&d_htS1_keys[idx]),
                0ULL,
                static_cast<unsigned long long>(s));
            if (prev == 0ULL || prev == static_cast<unsigned long long>(s)) {
                d_htS1_vals[idx] = i;
                break;
            }
            idx = (idx + 1U) & htS1_mask;
        }
    }
}

// ============================================================================
// Kernel 1: Build D2(K) Bloom Filter (includes K, S1, 2s, s^2, and S1 op K)
// ============================================================================

__global__ void build_d2_seed_ks1_kernel(
    const uint64_t* __restrict__ d_K,
    int nK,
    const uint64_t* __restrict__ d_S1,
    int nS1,
    uint64_t value_limit,
    uint64_t half_words,
    BloomStage stage) {
    const int stride = blockDim.x * gridDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < nK; i += stride) {
        bloom_stage(stage, half_words, d_K[i]);
    }
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < nS1; i += stride) {
        const uint64_t s = d_S1[i];
        bloom_stage(stage, half_words, s);
        if (s <= value_limit - s) bloom_stage(stage, half_words, s + s);
        uint64_t sq = 0;
        if (mul_le_limit(s, s, value_limit, sq)) bloom_stage(stage, half_words, sq);
    }
}

__global__ void build_d2_main_kernel(
    const uint64_t* __restrict__ d_K,
    const FastDiv64* __restrict__ d_K_div,
    int nK,
    const uint64_t* __restrict__ d_S1,
    const FastDiv64* __restrict__ d_S1_div,
    const uint32_t* __restrict__ d_S1_d2_idx,
    int nS1_d2,
    uint64_t value_limit,
    uint64_t half_words,
    BloomStage stage,
    unsigned long long* __restrict__ d_insert_count) {
    __shared__ uint64_t sK[kMaxK];

    for (int j = threadIdx.x; j < nK; j += blockDim.x) {
        sK[j] = d_K[j];
    }
    __syncthreads();

    // 1 warp per S1 element (8 warps per 256-thread block)
    const int warp_in_block = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int warps_per_block = blockDim.x >> 5;
    const int global_warp = blockIdx.x * warps_per_block + warp_in_block;
    const int total_warps = gridDim.x * warps_per_block;

    unsigned long long local_cnt = 0;

    for (int i = global_warp; i < nS1_d2; i += total_warps) {
        const uint32_t s_idx = d_S1_d2_idx[i];
        const uint64_t s = d_S1[s_idx];
        const FastDiv64 s_div = d_S1_div[s_idx];

        for (int jb = 0; jb < nK; jb += 32) {
            const int j = jb + lane;
            const bool in = j < nK;
            const uint64_t k = in ? sK[j] : 1ULL;
            const FastDiv64 kd = d_K_div[in ? j : 0];

            // 1. s + k
            const bool v_add = in && s <= value_limit - k;
            // 2. |s - k|
            const bool v_sub = in && s != k;
            // 3. s * k (using precomputed floor(L / k))
            const bool v_mul = in && s <= kd.mul_lim;
            // 4. exact division s / k or k / s (zero hardware divisions!)
            uint64_t q = 0;
            bool v_div = false;
            if (in) {
                v_div = (s >= k) ? kd.try_div(s, q) : s_div.try_div(k, q);
                v_div = v_div && q >= 1ULL && q <= value_limit;
            }
            if (v_add) bloom_stage(stage, half_words, s + k);
            if (v_sub) bloom_stage(stage, half_words, (s > k) ? (s - k) : (k - s));
            if (v_mul) bloom_stage(stage, half_words, s * k);
            if (v_div) bloom_stage(stage, half_words, q);
            local_cnt += static_cast<unsigned long long>(v_add) + v_sub + v_mul + v_div;
        }
    }

    // Warp reduce count into global counter
    for (int offset = 16; offset > 0; offset >>= 1) {
        local_cnt += __shfl_down_sync(0xffffffffu, local_cnt, offset);
    }
    if (lane == 0 && local_cnt > 0) {
        atomicAdd(d_insert_count, local_cnt);
    }
}

// ============================================================================
// Unit-test direct Bloom probe kernel
// ============================================================================

__global__ void batch_bloom_probe_kernel(
    const uint64_t* __restrict__ vals,
    int n,
    const uint64_t* __restrict__ bloom0,
    const uint64_t* __restrict__ bloom1,
    uint64_t half_words,
    uint8_t* __restrict__ out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = bloom_test(bloom0, bloom1, half_words, vals[i]) ? 1 : 0;
    }
}

// ============================================================================
// GPU Witness Verification Kernel (zero Bloom false positives!)
// ============================================================================

struct WitnessChoice {
    int score;
    D2Witness w;
};

__device__ inline bool block_recover_d2_witness(
    uint64_t v,
    uint32_t prefer_s,
    const uint64_t* __restrict__ d_K,
    const FastDiv64* __restrict__ d_K_div,
    int nK,
    const uint64_t* __restrict__ d_htK_keys,
    const int32_t* __restrict__ d_htK_vals,
    const uint64_t* __restrict__ d_htS1_keys,
    const int32_t* __restrict__ d_htS1_vals,
    uint32_t htS1_mask,
    uint64_t value_limit,
    D2Witness& out_w) {
    __shared__ int s_best_score[128];
    __shared__ uint32_t s_best_a[128];
    __shared__ uint16_t s_best_b[128];
    __shared__ uint8_t s_best_tier[128];
    __shared__ uint8_t s_best_opdir[128];
    __shared__ int s_fast_found;

    const int tid = threadIdx.x;
    if (tid == 0) {
        s_fast_found = 0;
        if (v >= 1ULL && v <= value_limit) {
            int32_t ki = ht_find(d_htK_keys, d_htK_vals, kHtKMask, v);
            if (ki >= 0) {
                s_best_score[0] = 0;
                s_best_a[0] = static_cast<uint32_t>(ki);
                s_best_b[0] = 0;
                s_best_tier[0] = 0;
                s_best_opdir[0] = 0;
                s_fast_found = 1;
            } else {
                int32_t si = ht_find(d_htS1_keys, d_htS1_vals, htS1_mask, v);
                if (si >= 0) {
                    s_best_score[0] = 1;
                    s_best_a[0] = static_cast<uint32_t>(si);
                    s_best_b[0] = 0;
                    s_best_tier[0] = 1;
                    s_best_opdir[0] = 0;
                    s_fast_found = 1;
                }
            }
        }
    }
    __syncthreads();

    if (s_fast_found) {
        if (tid == 0) {
            out_w.val = v;
            out_w.idx_a = s_best_a[0];
            out_w.idx_b = s_best_b[0];
            out_w.tier = s_best_tier[0];
            out_w.op_dir = s_best_opdir[0];
        }
        return true;
    }

    if (v == 0ULL || v > value_limit) return false;

    int best_score = 999;
    uint32_t best_a = 0;
    uint16_t best_b = 0;
    uint8_t best_opdir = 0;

    auto consider = [&](int32_t si, uint16_t ki, uint8_t op_dir) {
        if (si < 0) return;
        int sc = (static_cast<uint32_t>(si) == prefer_s) ? 2 : 3;
        if (sc < best_score) {
            best_score = sc;
            best_a = static_cast<uint32_t>(si);
            best_b = ki;
            best_opdir = op_dir;
        }
    };

    // Thread 0 checks self-ops: 2*s and s^2
    if (tid == 0) {
        if ((v & 1ULL) == 0ULL) {
            int32_t si = ht_find(d_htS1_keys, d_htS1_vals, htS1_mask, v >> 1);
            consider(si, 0, D2_S_DBL);
        }
        uint64_t r = isqrt64(v);
        if (r >= 2ULL && r * r == v) {
            int32_t si = ht_find(d_htS1_keys, d_htS1_vals, htS1_mask, r);
            consider(si, 0, D2_S_SQ);
        }
    }

    // All 128 threads scan K cooperatively
    for (int j = tid; j < nK; j += blockDim.x) {
        const uint64_t k = d_K[j];
        const FastDiv64 kd = d_K_div[j];

        // 1. v = s + k  =>  s = v - k
        if (v > k) {
            int32_t si = ht_find(d_htS1_keys, d_htS1_vals, htS1_mask, v - k);
            consider(si, static_cast<uint16_t>(j), D2_S_ADD_K);
        }
        // 2. v = s - k  =>  s = v + k <= L
        if (v <= value_limit - k) {
            int32_t si = ht_find(d_htS1_keys, d_htS1_vals, htS1_mask, v + k);
            consider(si, static_cast<uint16_t>(j), D2_S_SUB_K);
        }
        // 3. v = k - s  =>  s = k - v
        if (k > v) {
            int32_t si = ht_find(d_htS1_keys, d_htS1_vals, htS1_mask, k - v);
            consider(si, static_cast<uint16_t>(j), D2_K_SUB_S);
        }
        // 4. v = s * k  =>  s = v / k
        {
            uint64_t q = 0;
            if (kd.try_div(v, q) && q >= 1ULL) {
                int32_t si = ht_find(d_htS1_keys, d_htS1_vals, htS1_mask, q);
                consider(si, static_cast<uint16_t>(j), D2_S_MUL_K);
            }
        }
        // 5. v = s / k  =>  s = v * k <= L
        if (v <= kd.mul_lim) {
            int32_t si = ht_find(d_htS1_keys, d_htS1_vals, htS1_mask, v * k);
            consider(si, static_cast<uint16_t>(j), D2_S_DIV_K);
        }
        // 6. v = k / s  =>  s = k / v
        if (k >= v && (k % v) == 0ULL) {
            int32_t si = ht_find(d_htS1_keys, d_htS1_vals, htS1_mask, k / v);
            consider(si, static_cast<uint16_t>(j), D2_K_DIV_S);
        }
    }

    s_best_score[tid] = best_score;
    s_best_a[tid] = best_a;
    s_best_b[tid] = best_b;
    s_best_tier[tid] = 2;
    s_best_opdir[tid] = best_opdir;
    __syncthreads();

    for (int stride = 64; stride > 0; stride >>= 1) {
        if (tid < stride) {
            if (s_best_score[tid + stride] < s_best_score[tid]) {
                s_best_score[tid] = s_best_score[tid + stride];
                s_best_a[tid] = s_best_a[tid + stride];
                s_best_b[tid] = s_best_b[tid + stride];
                s_best_tier[tid] = s_best_tier[tid + stride];
                s_best_opdir[tid] = s_best_opdir[tid + stride];
            }
        }
        __syncthreads();
    }

    if (s_best_score[0] >= 999) return false;
    if (tid == 0) {
        out_w.val = v;
        out_w.idx_a = s_best_a[0];
        out_w.idx_b = s_best_b[0];
        out_w.tier = s_best_tier[0];
        out_w.op_dir = s_best_opdir[0];
    }
    return true;
}

__global__ void batch_recover_witnesses_kernel(
    const uint64_t* __restrict__ vals,
    int n,
    const uint64_t* __restrict__ d_K,
    const FastDiv64* __restrict__ d_K_div,
    int nK,
    const uint64_t* __restrict__ d_htK_keys,
    const int32_t* __restrict__ d_htK_vals,
    const uint64_t* __restrict__ d_htS1_keys,
    const int32_t* __restrict__ d_htS1_vals,
    uint32_t htS1_mask,
    uint64_t value_limit,
    D2Witness* __restrict__ out) {
    int idx = blockIdx.x;
    if (idx >= n) return;
    D2Witness w{};
    bool ok = block_recover_d2_witness(
        vals[idx],
        0xFFFFFFFFu,
        d_K, d_K_div, nK,
        d_htK_keys, d_htK_vals,
        d_htS1_keys, d_htS1_vals, htS1_mask,
        value_limit,
        w);
    if (threadIdx.x == 0) {
        if (!ok) {
            w.val = vals[idx];
            w.tier = 255;
            w.idx_a = 0;
            w.idx_b = 0;
            w.op_dir = 0;
        }
        out[idx] = w;
    }
}

__global__ void verify_raw_hits_kernel(
    const RawHit* __restrict__ raw_hits,
    uint32_t n_raw,
    const uint64_t* __restrict__ d_K,
    const FastDiv64* __restrict__ d_K_div,
    int nK,
    const uint64_t* __restrict__ d_htK_keys,
    const int32_t* __restrict__ d_htK_vals,
    const uint64_t* __restrict__ d_htS1_keys,
    const int32_t* __restrict__ d_htS1_vals,
    uint32_t htS1_mask,
    uint64_t value_limit,
    VerifiedGpuHit* __restrict__ out_verified,
    uint32_t* __restrict__ out_count) {
    const uint32_t idx = blockIdx.x;
    if (idx >= n_raw) return;

    __shared__ RawHit rh;
    __shared__ D2Witness sw1;
    __shared__ D2Witness sw2;
    if (threadIdx.x == 0) {
        rh = raw_hits[idx];
        sw1 = rh.known_w1;
        sw2.val = 0;
        sw2.idx_a = 0;
        sw2.idx_b = 0;
        sw2.tier = 255;
        sw2.op_dir = 0;
    }
    __syncthreads();

    if (rh.need_w1) {
        D2Witness w1{};
        bool ok1 = block_recover_d2_witness(
            rh.v1_need,
            rh.prefer_s_idx,
            d_K, d_K_div, nK,
            d_htK_keys, d_htK_vals,
            d_htS1_keys, d_htS1_vals, htS1_mask,
            value_limit,
            w1);
        if (!ok1) return;
        if (threadIdx.x == 0) sw1 = w1;
        __syncthreads();
    }

    if (rh.need_w2) {
        uint32_t pref = rh.prefer_s_idx;
        if (pref == 0xFFFFFFFFu && (sw1.tier == 1 || sw1.tier == 2)) {
            pref = sw1.idx_a;
        }
        D2Witness w2{};
        bool ok2 = block_recover_d2_witness(
            rh.v2_need,
            pref,
            d_K, d_K_div, nK,
            d_htK_keys, d_htK_vals,
            d_htS1_keys, d_htS1_vals, htS1_mask,
            value_limit,
            w2);
        if (!ok2) return;
        if (threadIdx.x == 0) sw2 = w2;
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        uint32_t slot = atomicAdd(out_count, 1U);
        if (slot < kMaxVerifiedHits) {
            VerifiedGpuHit vh{};
            vh.form = rh.form;
            vh.goal_kind = rh.goal_kind;
            vh.combine_op = rh.combine_op;
            vh.dir_flag = rh.dir_flag;
            vh.extra_a = rh.extra_a;
            vh.extra_b = rh.extra_b;
            vh.mid_val = rh.mid_val;
            vh.w1 = sw1;
            vh.w2 = sw2;
            out_verified[slot] = vh;
        }
    }
}

// ============================================================================
// Query Kernel 3A & 4B:
//   3A: X = d op k (plus 2*d, d^2)
//   4B: Y = d op1 k1, where Y is a 1-step inverse goal from X via k2 (plus 2*d, d^2)
// ============================================================================

__global__ void query_3a_4b_kernel(
    uint64_t X,
    const GoalSpec* __restrict__ goals,
    int n_goals,  // goals[0] is GOAL_DIRECT (Y=X) for 3A; goals[1..] are X inv k2 for 4B
    const uint64_t* __restrict__ d_K,
    const FastDiv64* __restrict__ d_K_div,
    int nK,
    uint64_t value_limit,
    const uint64_t* __restrict__ bloom0,
    const uint64_t* __restrict__ bloom1,
    uint64_t half_words,
    RawHit* __restrict__ raw_hits,
    uint32_t* __restrict__ raw_count) {
    const int g = blockIdx.x;
    if (g >= n_goals) return;

    const GoalSpec gs = goals[g];
    const uint64_t Y = gs.y_val;
    const uint8_t form = (gs.kind == GOAL_DIRECT) ? FORM_3_D2_K : FORM_4_D2_K_K;

    auto emit = [&](uint64_t d_need, uint32_t k1_idx, uint8_t op, uint8_t dir) {
        if (d_need == 0ULL || d_need > value_limit) return;
        if (bloom_test(bloom0, bloom1, half_words, d_need)) {
            RawHit rh{};
            rh.form = form;
            rh.goal_kind = gs.kind;
            rh.combine_op = op;
            rh.dir_flag = dir;
            rh.need_w1 = 1;
            rh.need_w2 = 0;
            rh.extra_a = k1_idx;
            rh.extra_b = gs.ref_idx;
            rh.prefer_s_idx = 0xFFFFFFFFu;
            rh.mid_val = Y;
            rh.v1_need = d_need;
            push_raw_hit(raw_hits, raw_count, rh);
        }
    };

    // Thread 0 checks self-ops Y = 2*d and Y = d^2
    if (threadIdx.x == 0) {
        if ((Y & 1ULL) == 0ULL) {
            emit(Y >> 1, 0xFFFFFFFEu, OP_ADD, 0);
        }
        uint64_t r = isqrt64(Y);
        if (r >= 2ULL && r * r == Y) {
            emit(r, 0xFFFFFFFFu, OP_MUL, 0);
        }
    }

    for (int j = threadIdx.x; j < nK; j += blockDim.x) {
        const uint64_t k = d_K[j];
        const FastDiv64 kd = d_K_div[j];
        // Y = d + k => d = Y - k
        if (Y > k) emit(Y - k, static_cast<uint32_t>(j), OP_ADD, 0);
        // Y = d - k => d = Y + k <= L
        if (Y <= value_limit - k) emit(Y + k, static_cast<uint32_t>(j), OP_SUB, 0);
        // Y = k - d => d = k - Y
        if (k > Y) emit(k - Y, static_cast<uint32_t>(j), OP_SUB, 1);
        // Y = d * k => d = Y / k
        {
            uint64_t q = 0;
            if (kd.try_div(Y, q) && q >= 1ULL) emit(q, static_cast<uint32_t>(j), OP_MUL, 0);
        }
        // Y = d / k => d = Y * k <= L
        if (Y <= kd.mul_lim) emit(Y * k, static_cast<uint32_t>(j), OP_DIV, 0);
        // Y = k / d => d = k / Y
        if (k >= Y && (k % Y) == 0ULL) emit(k / Y, static_cast<uint32_t>(j), OP_DIV, 1);
    }
}

// ============================================================================
// Query Kernel 3B & 4A:
//   3B: X = s1 op s2  (exact HT_S1 lookup)
//   4A: X = d op s    (Bloom_D2 probe for all s in S1)
// ============================================================================

__global__ void query_3b_4a_kernel(
    uint64_t X,
    FastDiv64 fd_X,
    uint64_t X_mul_lim,
    int max_ops,
    const uint64_t* __restrict__ d_S1,
    const FastDiv64* __restrict__ d_S1_div,
    int nS1,
    uint64_t value_limit,
    const uint64_t* __restrict__ d_htS1_keys,
    const int32_t* __restrict__ d_htS1_vals,
    uint32_t htS1_mask,
    const uint64_t* __restrict__ bloom0,
    const uint64_t* __restrict__ bloom1,
    uint64_t half_words,
    RawHit* __restrict__ raw_hits,
    uint32_t* __restrict__ raw_count) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < nS1; i += blockDim.x * gridDim.x) {
        const uint64_t s = d_S1[i];
        const FastDiv64 sd = d_S1_div[i];

        auto check_val = [&](uint64_t need, uint8_t op, uint8_t dir) {
            if (need == 0ULL || need > value_limit) return;
            // First check exact S1 (3B: 3 ops!)
            int32_t si2 = ht_find(d_htS1_keys, d_htS1_vals, htS1_mask, need);
            if (si2 >= 0) {
                // Avoid duplicate commutative pairs when op is + or *
                if ((op == OP_ADD || op == OP_MUL) && si2 < i) return;
                RawHit rh{};
                rh.form = FORM_3_S1_S1;
                rh.goal_kind = GOAL_DIRECT;
                rh.combine_op = op;
                rh.dir_flag = dir;
                rh.need_w1 = 0;
                rh.need_w2 = 0;
                rh.extra_a = static_cast<uint32_t>(i);
                rh.extra_b = static_cast<uint32_t>(si2);
                rh.mid_val = X;
                rh.known_w1.val = need;
                rh.known_w1.idx_a = static_cast<uint32_t>(si2);
                rh.known_w1.idx_b = 0;
                rh.known_w1.tier = 1;
                rh.known_w1.op_dir = 0;
                push_raw_hit(raw_hits, raw_count, rh);
                return;
            }
            // Otherwise check Bloom_D2 (4A: 4 ops!)
            if (max_ops >= 4 && bloom_test(bloom0, bloom1, half_words, need)) {
                RawHit rh{};
                rh.form = FORM_4_D2_S1;
                rh.goal_kind = GOAL_DIRECT;
                rh.combine_op = op;
                rh.dir_flag = dir;
                rh.need_w1 = 1;
                rh.need_w2 = 0;
                rh.extra_a = static_cast<uint32_t>(i);
                rh.extra_b = 0;
                rh.prefer_s_idx = static_cast<uint32_t>(i);
                rh.mid_val = X;
                rh.v1_need = need;
                push_raw_hit(raw_hits, raw_count, rh);
            }
        };

        // X = d + s => d = X - s
        if (X > s) check_val(X - s, OP_ADD, 0);
        // X = d - s => d = X + s <= L
        if (X <= value_limit - s) check_val(X + s, OP_SUB, 0);
        // X = s - d => d = s - X
        if (s > X) check_val(s - X, OP_SUB, 1);
        // X = d * s => d = X / s
        {
            uint64_t q = 0;
            if (sd.try_div(X, q) && q >= 1ULL) check_val(q, OP_MUL, 0);
        }
        // X = d / s => d = X * s <= L
        if (s <= X_mul_lim) check_val(X * s, OP_DIV, 0);
        // X = s / d => d = s / X
        if (s > X) {
            uint64_t q = 0;
            if (fd_X.try_div(s, q) && q >= 1ULL) check_val(q, OP_DIV, 1);
        }
    }
}

// ============================================================================
// Query Kernel 4C: Y = s1 op s2 for all 1-step inverse goals Y = X inv k
// ============================================================================

__global__ void query_4c_kernel(
    const GoalSpec* __restrict__ goals,
    int n_goals,
    const uint64_t* __restrict__ d_S1,
    const FastDiv64* __restrict__ d_S1_div,
    const uint32_t* __restrict__ d_S1_d2_idx,
    int nS1_d2,
    uint64_t value_limit,
    const uint64_t* __restrict__ d_htS1_keys,
    const int32_t* __restrict__ d_htS1_vals,
    uint32_t htS1_mask,
    RawHit* __restrict__ raw_hits,
    uint32_t* __restrict__ raw_count) {
    __shared__ GoalSpec sGoals[kMaxGoalsConst];
    const int ng = (n_goals < kMaxGoalsConst) ? n_goals : kMaxGoalsConst;
    for (int g = threadIdx.x; g < ng; g += blockDim.x) {
        sGoals[g] = goals[g];
    }
    __syncthreads();

    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < nS1_d2; i += blockDim.x * gridDim.x) {
        const uint32_t s_idx = d_S1_d2_idx[i];
        const uint64_t s = d_S1[s_idx];
        const FastDiv64 sd = d_S1_div[s_idx];

        for (int g = 0; g < ng; ++g) {
            const uint64_t Y = sGoals[g].y_val;

            auto check_s1 = [&](uint64_t need, uint8_t op, uint8_t dir) {
                int32_t si2 = ht_find(d_htS1_keys, d_htS1_vals, htS1_mask, need);
                if (si2 < 0) return;
                if ((op == OP_ADD || op == OP_MUL) && static_cast<uint32_t>(si2) < s_idx) return;
                RawHit rh{};
                rh.form = FORM_4_S1_S1_K;
                rh.goal_kind = sGoals[g].kind;
                rh.combine_op = op;
                rh.dir_flag = dir;
                rh.need_w1 = 0;
                rh.need_w2 = 0;
                rh.extra_a = s_idx;
                rh.extra_b = sGoals[g].ref_idx;
                rh.mid_val = Y;
                rh.known_w1.val = need;
                rh.known_w1.idx_a = static_cast<uint32_t>(si2);
                rh.known_w1.idx_b = 0;
                rh.known_w1.tier = 1;
                rh.known_w1.op_dir = 0;
                push_raw_hit(raw_hits, raw_count, rh);
            };

            if (s < Y && s >= (Y >> 1)) check_s1(Y - s, OP_ADD, 0);
            if (s > Y) check_s1(s - Y, OP_SUB, 1);  // Y = s - s2
            {
                uint64_t q = 0;
                if (sd.try_div(Y, q) && q >= s) check_s1(q, OP_MUL, 0);
            }
            if (Y <= sd.mul_lim) check_s1(Y * s, OP_DIV, 0);  // Y = s2 / s
        }
    }
}

// ============================================================================
// Query Kernel 5A: Y = d op s (for 1-step inverse goals Y = X inv k)
// Covers X = (d op s) op k (including X = (A*B +- R)/k and d*k +- s)
// ============================================================================

__global__ void query_5a_kernel(
    const GoalSpec* __restrict__ goals,
    int n_goals,
    const uint64_t* __restrict__ d_S1,
    const FastDiv64* __restrict__ d_S1_div,
    const uint32_t* __restrict__ d_S1_d2_idx,
    int nS1_d2,
    uint64_t value_limit,
    const uint64_t* __restrict__ bloom0,
    const uint64_t* __restrict__ bloom1,
    uint64_t half_words,
    RawHit* __restrict__ raw_hits,
    uint32_t* __restrict__ raw_count) {
    __shared__ GoalSpec sGoals[kMaxGoalsConst];
    const int ng = (n_goals < kMaxGoalsConst) ? n_goals : kMaxGoalsConst;
    for (int g = threadIdx.x; g < ng; g += blockDim.x) {
        sGoals[g] = goals[g];
    }
    __syncthreads();

    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < nS1_d2; i += blockDim.x * gridDim.x) {
        const uint32_t s_idx = d_S1_d2_idx[i];
        const uint64_t s = d_S1[s_idx];
        const FastDiv64 sd = d_S1_div[s_idx];

        for (int g = 0; g < ng; ++g) {
            const uint64_t Y = sGoals[g].y_val;

            auto probe_d = [&](uint64_t need, uint8_t op, uint8_t dir) {
                if (bloom_test(bloom0, bloom1, half_words, need)) {
                    RawHit rh{};
                    rh.form = FORM_5_D2_S1_K;
                    rh.goal_kind = sGoals[g].kind;
                    rh.combine_op = op;
                    rh.dir_flag = dir;
                    rh.need_w1 = 1;
                    rh.need_w2 = 0;
                    rh.extra_a = s_idx;
                    rh.extra_b = sGoals[g].ref_idx;
                    rh.prefer_s_idx = s_idx;
                    rh.mid_val = Y;
                    rh.v1_need = need;
                    push_raw_hit(raw_hits, raw_count, rh);
                }
            };

            if (Y > s) probe_d(Y - s, OP_ADD, 0);
            if (Y <= value_limit - s) probe_d(Y + s, OP_SUB, 0);
            if (s > Y) probe_d(s - Y, OP_SUB, 1);
            {
                uint64_t q = 0;
                if (sd.try_div(Y, q) && q >= 1ULL) probe_d(q, OP_MUL, 0);
            }
            if (Y <= sd.mul_lim) probe_d(Y * s, OP_DIV, 0);
        }
    }
}

// ============================================================================
// Query Kernel 5B: Core 5-op Meet-in-the-Middle (X = d1 +- d2, d1 / d2, d2 / d1)
// Streams d1 in D2(K) on the fly (0 VRAM for D2 list, 0 hardware divisions!)
// ============================================================================

__global__ void query_5b_d2_d2_kernel(
    uint64_t X,
    FastDiv64 fd_X,
    uint64_t X_mul_lim,
    const uint64_t* __restrict__ d_K,
    const FastDiv64* __restrict__ d_K_div,
    int nK,
    const uint64_t* __restrict__ d_S1,
    const FastDiv64* __restrict__ d_S1_div,
    const uint32_t* __restrict__ d_S1_d2_idx,
    int nS1_d2,
    uint64_t value_limit,
    const uint64_t* __restrict__ bloom0,
    const uint64_t* __restrict__ bloom1,
    uint64_t half_words,
    RawHit* __restrict__ raw_hits,
    uint32_t* __restrict__ raw_count) {
    __shared__ uint64_t sK[kMaxK];

    for (int j = threadIdx.x; j < nK; j += blockDim.x) {
        sK[j] = d_K[j];
    }
    __syncthreads();

    const int warp_in_block = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int warps_per_block = blockDim.x >> 5;
    const int global_warp = blockIdx.x * warps_per_block + warp_in_block;
    const int total_warps = gridDim.x * warps_per_block;

    const uint64_t half_X = X >> 1;

    auto probe_d1 = [&](uint64_t d1, uint32_t s_idx, uint16_t k_idx, uint8_t op_dir) {
        auto emit_hit = [&](uint64_t d2_need, uint8_t op, uint8_t dir) {
            RawHit rh{};
            rh.form = FORM_5_D2_D2;
            rh.goal_kind = GOAL_DIRECT;
            rh.combine_op = op;
            rh.dir_flag = dir;
            rh.need_w1 = 0;
            rh.need_w2 = 1;
            rh.extra_a = 0;
            rh.extra_b = 0;
            rh.prefer_s_idx = s_idx;
            rh.mid_val = X;
            rh.v2_need = d2_need;
            rh.known_w1.val = d1;
            rh.known_w1.idx_a = s_idx;
            rh.known_w1.idx_b = k_idx;
            rh.known_w1.tier = 2;
            rh.known_w1.op_dir = op_dir;
            push_raw_hit(raw_hits, raw_count, rh);
        };

        // X = d1 + d2 (symmetry: d1 >= X/2)
        if (d1 < X && d1 >= half_X) {
            uint64_t d2 = X - d1;
            if (bloom_test(bloom0, bloom1, half_words, d2)) {
                emit_hit(d2, OP_ADD, 0);
            }
        }
        // X = d1 - d2 (d1 > X covers all differences!)
        if (d1 > X) {
            uint64_t d2 = d1 - X;
            if (bloom_test(bloom0, bloom1, half_words, d2)) {
                emit_hit(d2, OP_SUB, 0);
            }
            // X = d1 / d2 => d2 = d1 / X (exact)
            uint64_t q = 0;
            if (fd_X.try_div(d1, q) && q >= 2ULL) {
                if (bloom_test(bloom0, bloom1, half_words, q)) {
                    emit_hit(q, OP_DIV, 0);
                }
            }
        }
        // X = d2 / d1 => d2 = X * d1 <= L (exact)
        if (d1 >= 2ULL && d1 <= X_mul_lim) {
            uint64_t d2 = X * d1;
            if (bloom_test(bloom0, bloom1, half_words, d2)) {
                emit_hit(d2, OP_DIV, 1);
            }
        }
    };

    for (int i = global_warp; i < nS1_d2; i += total_warps) {
        const uint32_t s_idx = d_S1_d2_idx[i];
        const uint64_t s = d_S1[s_idx];
        const FastDiv64 s_div = d_S1_div[s_idx];

        if (lane == 0) {
            if (s <= value_limit - s) {
                probe_d1(s + s, s_idx, 0, D2_S_DBL);
            }
            uint64_t sq = 0;
            if (mul_le_limit(s, s, value_limit, sq)) {
                probe_d1(sq, s_idx, 0, D2_S_SQ);
            }
        }

        for (int j = lane; j < nK; j += 32) {
            const uint64_t k = sK[j];
            const FastDiv64& kd = d_K_div[j];

            if (s <= value_limit - k) {
                probe_d1(s + k, s_idx, static_cast<uint16_t>(j), D2_S_ADD_K);
            }
            if (s > k) {
                probe_d1(s - k, s_idx, static_cast<uint16_t>(j), D2_S_SUB_K);
            } else if (k > s) {
                probe_d1(k - s, s_idx, static_cast<uint16_t>(j), D2_K_SUB_S);
            }
            if (s <= kd.mul_lim) {
                probe_d1(s * k, s_idx, static_cast<uint16_t>(j), D2_S_MUL_K);
            }
            if (s >= k) {
                uint64_t q = 0;
                if (kd.try_div(s, q) && q >= 1ULL) {
                    probe_d1(q, s_idx, static_cast<uint16_t>(j), D2_S_DIV_K);
                }
            } else {
                uint64_t q = 0;
                if (s_div.try_div(k, q) && q >= 1ULL) {
                    probe_d1(q, s_idx, static_cast<uint16_t>(j), D2_K_DIV_S);
                }
            }
        }
    }
}

// ============================================================================
// Query Kernel 6A: Closest S1 * S1 +- D2  (4-op, 5-op, and 6-op!)
// Directly hits 50-60 bit & near-ceiling targets!
// ============================================================================

__global__ void query_6a_s1s1_d2_kernel(
    uint64_t X,
    uint64_t sqrt_L,
    int half_window,
    const uint64_t* __restrict__ d_S1,
    int nS1,
    uint64_t value_limit,
    const uint64_t* __restrict__ bloom0,
    const uint64_t* __restrict__ bloom1,
    uint64_t half_words,
    RawHit* __restrict__ raw_hits,
    uint32_t* __restrict__ raw_count,
    bool collect_rems,
    uint64_t tight_thresh,
    uint64_t wide_thresh,
    SmallRemCand* __restrict__ rem_tight,
    uint32_t* __restrict__ rem_tight_cnt,
    SmallRemCand* __restrict__ rem_wide,
    uint32_t* __restrict__ rem_wide_cnt) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < nS1; i += blockDim.x * gridDim.x) {
        const uint64_t A = d_S1[i];
        if (A > sqrt_L) break;

        const uint64_t b_lim = value_limit / A;
        const int j_max = upper_bound_u64(d_S1, i, nS1, b_lim) - 1;
        if (j_max < i) continue;

        const uint64_t b_tgt = X / A;
        int j_mid = lower_bound_u64(d_S1, i, j_max + 1, b_tgt);
        int j_lo = j_mid - half_window;
        if (j_lo < i) j_lo = i;
        int j_hi = j_mid + half_window;
        if (j_hi > j_max) j_hi = j_max;

        for (int j = j_lo; j <= j_hi; ++j) {
            const uint64_t B = d_S1[j];
            const uint64_t P = A * B;  // guaranteed <= value_limit
            if (P == X) continue;      // already caught by 3B

            const uint64_t diff = (P > X) ? (P - X) : (X - P);
            if (collect_rems && diff <= wide_thresh && j >= j_mid - 1 && j <= j_mid + 1) {
                SmallRemCand rc{};
                rc.R = diff;
                rc.P = P;
                rc.d1_val = 0ULL;
                rc.idx_a = static_cast<uint32_t>(i);
                rc.idx_b = static_cast<uint32_t>(j);
                rc.d1_k_idx = 0;
                rc.d1_op_dir = 0;
                rc.kind = 0;
                push_small_rem_bucketed(rc, tight_thresh, wide_thresh,
                                        rem_tight, rem_tight_cnt, rem_wide, rem_wide_cnt);
            }
            if (bloom_test(bloom0, bloom1, half_words, diff)) {
                RawHit rh{};
                rh.form = FORM_6_S1_S1_D2;
                rh.goal_kind = GOAL_DIRECT;
                rh.combine_op = (P > X) ? OP_SUB : OP_ADD;
                rh.dir_flag = 0;  // P - d2 or P + d2
                rh.need_w1 = 1;
                rh.need_w2 = 0;
                rh.extra_a = static_cast<uint32_t>(i);
                rh.extra_b = static_cast<uint32_t>(j);
                rh.prefer_s_idx = static_cast<uint32_t>(i);
                rh.mid_val = P;
                rh.v1_need = diff;
                push_raw_hit(raw_hits, raw_count, rh);
            }
            // Also check X = d2 - P => d2 = X + P <= L (when P < X and headroom exists)
            if (P < X && P <= value_limit - X) {
                const uint64_t sum_v = X + P;
                if (bloom_test(bloom0, bloom1, half_words, sum_v)) {
                    RawHit rh{};
                    rh.form = FORM_6_S1_S1_D2;
                    rh.goal_kind = GOAL_DIRECT;
                    rh.combine_op = OP_SUB;
                    rh.dir_flag = 1;  // d2 - P
                    rh.need_w1 = 1;
                    rh.need_w2 = 0;
                    rh.extra_a = static_cast<uint32_t>(i);
                    rh.extra_b = static_cast<uint32_t>(j);
                    rh.prefer_s_idx = static_cast<uint32_t>(i);
                    rh.mid_val = P;
                    rh.v1_need = sum_v;
                    push_raw_hit(raw_hits, raw_count, rh);
                }
            }
        }
    }
}

// ============================================================================
// Query Kernel 6B: Scaled D2 * k +- D2 (6 ops, zero ceiling overflow!)
// ============================================================================

__global__ void query_6b_d2k_d2_kernel(
    uint64_t X,
    int half_k_neighbors,
    const uint64_t* __restrict__ d_K,
    const FastDiv64* __restrict__ d_K_div,
    int nK,
    const uint64_t* __restrict__ d_S1,
    const FastDiv64* __restrict__ d_S1_div,
    const uint32_t* __restrict__ d_S1_d2_idx,
    int nS1_d2,
    uint64_t value_limit,
    const uint64_t* __restrict__ bloom0,
    const uint64_t* __restrict__ bloom1,
    uint64_t half_words,
    RawHit* __restrict__ raw_hits,
    uint32_t* __restrict__ raw_count,
    bool collect_rems,
    uint64_t tight_thresh,
    uint64_t wide_thresh,
    SmallRemCand* __restrict__ rem_tight,
    uint32_t* __restrict__ rem_tight_cnt,
    SmallRemCand* __restrict__ rem_wide,
    uint32_t* __restrict__ rem_wide_cnt) {
    __shared__ uint64_t sK[kMaxK];
    __shared__ float sK_f[kMaxK];

    for (int j = threadIdx.x; j < nK; j += blockDim.x) {
        sK[j] = d_K[j];
        sK_f[j] = static_cast<float>(d_K[j]);
    }
    __syncthreads();

    // First k >= 2 in sorted K
    int first_k_ge2 = 0;
    while (first_k_ge2 < nK && sK[first_k_ge2] < 2ULL) ++first_k_ge2;
    if (first_k_ge2 >= nK) return;

    const uint64_t max_d1 = d_K_div[first_k_ge2].mul_lim;
    const float X_f = static_cast<float>(X);

    const int warp_in_block = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int warps_per_block = blockDim.x >> 5;
    const int global_warp = blockIdx.x * warps_per_block + warp_in_block;
    const int total_warps = gridDim.x * warps_per_block;

    auto probe_d1 = [&](uint64_t d1, uint32_t s_idx, uint16_t k_idx, uint8_t op_dir) {
        if (d1 < 2ULL || d1 > max_d1) return;
        float q_f = X_f * __frcp_rn(static_cast<float>(d1));
        int pos = lower_bound_f32(sK_f, first_k_ge2, nK, q_f);
        int lo = pos - half_k_neighbors;
        if (lo < first_k_ge2) lo = first_k_ge2;
        int hi = pos + half_k_neighbors - 1;
        if (hi >= nK) hi = nK - 1;

        for (int m = lo; m <= hi; ++m) {
            if (d1 > d_K_div[m].mul_lim) break;
            uint64_t P = d1 * sK[m];
            if (P == X) continue;
            uint64_t diff = (P > X) ? (P - X) : (X - P);
            if (diff > X) continue;
            if (collect_rems && diff <= wide_thresh) {
                SmallRemCand rc{};
                rc.R = diff;
                rc.P = P;
                rc.d1_val = d1;
                rc.idx_a = s_idx;
                rc.idx_b = static_cast<uint32_t>(m);
                rc.d1_k_idx = k_idx;
                rc.d1_op_dir = op_dir;
                rc.kind = 1;
                push_small_rem_bucketed(rc, tight_thresh, wide_thresh,
                                        rem_tight, rem_tight_cnt, rem_wide, rem_wide_cnt);
            }
            if (bloom_test(bloom0, bloom1, half_words, diff)) {
                RawHit rh{};
                rh.form = FORM_6_D2_K_D2;
                rh.goal_kind = GOAL_DIRECT;
                rh.combine_op = (P > X) ? OP_SUB : OP_ADD;
                rh.dir_flag = 0;
                rh.need_w1 = 0;
                rh.need_w2 = 1;
                rh.extra_a = static_cast<uint32_t>(m);
                rh.extra_b = 0;
                rh.prefer_s_idx = s_idx;
                rh.mid_val = P;
                rh.v2_need = diff;
                rh.known_w1.val = d1;
                rh.known_w1.idx_a = s_idx;
                rh.known_w1.idx_b = k_idx;
                rh.known_w1.tier = 2;
                rh.known_w1.op_dir = op_dir;
                push_raw_hit(raw_hits, raw_count, rh);
            }
        }
    };

    for (int i = global_warp; i < nS1_d2; i += total_warps) {
        const uint32_t s_idx = d_S1_d2_idx[i];
        const uint64_t s = d_S1[s_idx];
        const FastDiv64 s_div = d_S1_div[s_idx];

        if (lane == 0) {
            if (s <= value_limit - s) {
                probe_d1(s + s, s_idx, 0, D2_S_DBL);
            }
            uint64_t sq = 0;
            if (mul_le_limit(s, s, value_limit, sq)) {
                probe_d1(sq, s_idx, 0, D2_S_SQ);
            }
        }

        for (int j = lane; j < nK; j += 32) {
            const uint64_t k = sK[j];
            const FastDiv64& kd = d_K_div[j];

            if (s <= value_limit - k) {
                probe_d1(s + k, s_idx, static_cast<uint16_t>(j), D2_S_ADD_K);
            }
            if (s > k) {
                probe_d1(s - k, s_idx, static_cast<uint16_t>(j), D2_S_SUB_K);
            } else if (k > s) {
                probe_d1(k - s, s_idx, static_cast<uint16_t>(j), D2_K_SUB_S);
            }
            if (s <= kd.mul_lim) {
                probe_d1(s * k, s_idx, static_cast<uint16_t>(j), D2_S_MUL_K);
            }
            if (s >= k) {
                uint64_t q = 0;
                if (kd.try_div(s, q) && q >= 2ULL) {
                    probe_d1(q, s_idx, static_cast<uint16_t>(j), D2_S_DIV_K);
                }
            } else {
                uint64_t q = 0;
                if (s_div.try_div(k, q) && q >= 2ULL) {
                    probe_d1(q, s_idx, static_cast<uint16_t>(j), D2_K_DIV_S);
                }
            }
        }
    }
}

// ============================================================================
// Query Kernel 6C & D3-A:
//   Part 1: Batched near-goals scan (Y < X/2, exact X/k, S1-nudged goals)
//   Part 2: Exact tail-compaction (d1 >= min_Y/2) + big-goals scan (Y >= X/2)
// ============================================================================

__global__ void query_batched_goals_d2_kernel(
    const GoalSpec* __restrict__ goals,
    int n_goals,
    uint64_t min_half_Y,
    const uint64_t* __restrict__ d_K,
    const FastDiv64* __restrict__ d_K_div,
    int nK,
    const uint64_t* __restrict__ d_S1,
    const FastDiv64* __restrict__ d_S1_div,
    const uint32_t* __restrict__ d_S1_d2_idx,
    int nS1_d2,
    uint64_t value_limit,
    const uint64_t* __restrict__ bloom0,
    const uint64_t* __restrict__ bloom1,
    uint64_t half_words,
    RawHit* __restrict__ raw_hits,
    uint32_t* __restrict__ raw_count) {
    __shared__ uint64_t sK[kMaxK];
    __shared__ GoalSpec sGoals[64];

    const int ng = (n_goals < 64) ? n_goals : 64;
    for (int j = threadIdx.x; j < nK; j += blockDim.x) {
        sK[j] = d_K[j];
    }
    for (int g = threadIdx.x; g < ng; g += blockDim.x) {
        sGoals[g] = goals[g];
    }
    __syncthreads();

    const int warp_in_block = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int warps_per_block = blockDim.x >> 5;
    const int global_warp = blockIdx.x * warps_per_block + warp_in_block;
    const int total_warps = gridDim.x * warps_per_block;

    auto probe_d1 = [&](uint64_t d1, uint32_t s_idx, uint16_t k_idx, uint8_t op_dir) {
        if (d1 < min_half_Y) return;
        for (int g = 0; g < ng; ++g) {
            const uint64_t Y = sGoals[g].y_val;
            if (d1 < (Y >> 1)) break;  // sGoals sorted ascending by y_val!
            if (d1 < Y) {
                uint64_t d2 = Y - d1;
                if (bloom_test(bloom0, bloom1, half_words, d2)) {
                    RawHit rh{};
                    rh.form = FORM_6_GOAL_D2_D2;
                    rh.goal_kind = sGoals[g].kind;
                    rh.combine_op = OP_ADD;
                    rh.dir_flag = 0;
                    rh.need_w1 = 0;
                    rh.need_w2 = 1;
                    rh.extra_a = sGoals[g].ref_idx;
                    rh.extra_b = 0;
                    rh.prefer_s_idx = s_idx;
                    rh.mid_val = Y;
                    rh.v2_need = d2;
                    rh.known_w1.val = d1;
                    rh.known_w1.idx_a = s_idx;
                    rh.known_w1.idx_b = k_idx;
                    rh.known_w1.tier = 2;
                    rh.known_w1.op_dir = op_dir;
                    push_raw_hit(raw_hits, raw_count, rh);
                }
            } else if (d1 > Y) {
                uint64_t d2 = d1 - Y;
                if (d2 <= (Y << 1) && bloom_test(bloom0, bloom1, half_words, d2)) {
                    RawHit rh{};
                    rh.form = FORM_6_GOAL_D2_D2;
                    rh.goal_kind = sGoals[g].kind;
                    rh.combine_op = OP_SUB;
                    rh.dir_flag = 0;
                    rh.need_w1 = 0;
                    rh.need_w2 = 1;
                    rh.extra_a = sGoals[g].ref_idx;
                    rh.extra_b = 0;
                    rh.prefer_s_idx = s_idx;
                    rh.mid_val = Y;
                    rh.v2_need = d2;
                    rh.known_w1.val = d1;
                    rh.known_w1.idx_a = s_idx;
                    rh.known_w1.idx_b = k_idx;
                    rh.known_w1.tier = 2;
                    rh.known_w1.op_dir = op_dir;
                    push_raw_hit(raw_hits, raw_count, rh);
                }
            }
        }
    };

    for (int i = global_warp; i < nS1_d2; i += total_warps) {
        const uint32_t s_idx = d_S1_d2_idx[i];
        const uint64_t s = d_S1[s_idx];
        const FastDiv64 s_div = d_S1_div[s_idx];

        if (lane == 0) {
            if (s <= value_limit - s) {
                probe_d1(s + s, s_idx, 0, D2_S_DBL);
            }
            uint64_t sq = 0;
            if (mul_le_limit(s, s, value_limit, sq)) {
                probe_d1(sq, s_idx, 0, D2_S_SQ);
            }
        }

        for (int j = lane; j < nK; j += 32) {
            const uint64_t k = sK[j];
            const FastDiv64& kd = d_K_div[j];

            if (s <= value_limit - k) {
                probe_d1(s + k, s_idx, static_cast<uint16_t>(j), D2_S_ADD_K);
            }
            if (s > k) {
                probe_d1(s - k, s_idx, static_cast<uint16_t>(j), D2_S_SUB_K);
            } else if (k > s) {
                probe_d1(k - s, s_idx, static_cast<uint16_t>(j), D2_K_SUB_S);
            }
            if (s <= kd.mul_lim) {
                probe_d1(s * k, s_idx, static_cast<uint16_t>(j), D2_S_MUL_K);
            }
            if (s >= k) {
                uint64_t q = 0;
                if (kd.try_div(s, q) && q >= 1ULL) {
                    probe_d1(q, s_idx, static_cast<uint16_t>(j), D2_S_DIV_K);
                }
            } else {
                uint64_t q = 0;
                if (s_div.try_div(k, q) && q >= 1ULL) {
                    probe_d1(q, s_idx, static_cast<uint16_t>(j), D2_K_DIV_S);
                }
            }
        }
    }
}

__global__ void collect_tail_d1_kernel(
    uint64_t thresh,
    const uint64_t* __restrict__ d_K,
    const FastDiv64* __restrict__ d_K_div,
    int nK,
    const uint64_t* __restrict__ d_S1,
    const FastDiv64* __restrict__ d_S1_div,
    const uint32_t* __restrict__ d_S1_d2_idx,
    int nS1_d2,
    uint64_t value_limit,
    TailD1Entry* __restrict__ out_tail,
    uint32_t* __restrict__ out_count) {
    __shared__ uint64_t sK[kMaxK];

    for (int j = threadIdx.x; j < nK; j += blockDim.x) {
        sK[j] = d_K[j];
    }
    __syncthreads();

    const uint64_t K_max = (nK > 0) ? sK[nK - 1] : 0ULL;

    auto emit = [&](uint64_t val, uint32_t s_idx, uint16_t k_idx, uint8_t op_dir) {
        uint32_t slot = atomicAdd(out_count, 1U);
        if (slot < kMaxTailD1) {
            out_tail[slot] = TailD1Entry{val, s_idx, k_idx, op_dir, 0};
        }
    };

    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < nS1_d2; i += blockDim.x * gridDim.x) {
        const uint32_t s_idx = d_S1_d2_idx[i];
        const uint64_t s = d_S1[s_idx];
        const FastDiv64 s_div = d_S1_div[s_idx];

        // 2*s and s^2
        if (s <= value_limit - s && (s + s) >= thresh) {
            emit(s + s, s_idx, 0, D2_S_DBL);
        }
        {
            uint64_t sq = 0;
            if (mul_le_limit(s, s, value_limit, sq) && sq >= thresh) {
                emit(sq, s_idx, 0, D2_S_SQ);
            }
        }

        // 1. s + k >= thresh and s + k <= L
        if (s + K_max >= thresh) {
            uint64_t k_lo = (s >= thresh) ? 0ULL : (thresh - s);
            uint64_t k_hi = value_limit - s;
            int j0 = lower_bound_u64(sK, 0, nK, k_lo);
            int j1 = upper_bound_u64(sK, j0, nK, k_hi);
            for (int j = j0; j < j1; ++j) {
                emit(s + sK[j], s_idx, static_cast<uint16_t>(j), D2_S_ADD_K);
            }
        }

        // 2. s - k >= thresh  =>  k <= s - thresh
        if (s > thresh) {
            int j1 = upper_bound_u64(sK, 0, nK, s - thresh);
            for (int j = 0; j < j1; ++j) {
                emit(s - sK[j], s_idx, static_cast<uint16_t>(j), D2_S_SUB_K);
            }
        }

        // 3. k - s >= thresh  =>  k >= s + thresh
        if (K_max >= thresh && s <= K_max - thresh) {
            int j0 = lower_bound_u64(sK, 0, nK, s + thresh);
            for (int j = j0; j < nK; ++j) {
                emit(sK[j] - s, s_idx, static_cast<uint16_t>(j), D2_K_SUB_S);
            }
        }

        // 4. s * k in [thresh, L]  =>  k in [ceil(thresh/s), floor(L/s)]
        {
            uint64_t k_lo = (thresh + s - 1ULL) / s;
            uint64_t k_hi = s_div.mul_lim;
            if (k_lo <= k_hi && k_lo <= K_max) {
                int j0 = lower_bound_u64(sK, 0, nK, k_lo);
                int j1 = upper_bound_u64(sK, j0, nK, k_hi);
                for (int j = j0; j < j1; ++j) {
                    emit(s * sK[j], s_idx, static_cast<uint16_t>(j), D2_S_MUL_K);
                }
            }
        }

        // 5. s / k >= thresh  =>  s >= thresh and k <= s / thresh
        if (s >= thresh) {
            uint64_t k_hi = s / thresh;
            int j1 = upper_bound_u64(sK, 0, nK, k_hi);
            for (int j = 0; j < j1; ++j) {
                uint64_t q = 0;
                if (d_K_div[j].try_div(s, q) && q >= thresh) {
                    emit(q, s_idx, static_cast<uint16_t>(j), D2_S_DIV_K);
                }
            }
        }

        // 6. k / s >= thresh  =>  k >= s * thresh
        {
            uint64_t k_lo = 0;
            if (mul_le_limit(s, thresh, K_max, k_lo)) {
                int j0 = lower_bound_u64(sK, 0, nK, k_lo);
                for (int j = j0; j < nK; ++j) {
                    uint64_t q = 0;
                    if (s_div.try_div(sK[j], q) && q >= thresh) {
                        emit(q, s_idx, static_cast<uint16_t>(j), D2_K_DIV_S);
                    }
                }
            }
        }
    }
}

__global__ void query_tail_goals_kernel(
    const TailD1Entry* __restrict__ tail,
    uint32_t n_tail,
    const GoalSpec* __restrict__ goals,
    int n_goals,
    const uint64_t* __restrict__ bloom0,
    const uint64_t* __restrict__ bloom1,
    uint64_t half_words,
    RawHit* __restrict__ raw_hits,
    uint32_t* __restrict__ raw_count) {
    __shared__ GoalSpec sGoals[kMaxGoalsConst];
    const int ng = (n_goals < kMaxGoalsConst) ? n_goals : kMaxGoalsConst;
    for (int g = threadIdx.x; g < ng; g += blockDim.x) {
        sGoals[g] = goals[g];
    }
    __syncthreads();

    for (uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
         idx < n_tail;
         idx += blockDim.x * gridDim.x) {
        const TailD1Entry e = tail[idx];
        const uint64_t d1 = e.val;

        for (int g = 0; g < ng; ++g) {
            const uint64_t Y = sGoals[g].y_val;
            if (d1 < Y) {
                if (d1 >= (Y >> 1)) {
                    uint64_t d2 = Y - d1;
                    if (bloom_test(bloom0, bloom1, half_words, d2)) {
                        RawHit rh{};
                        rh.form = FORM_6_GOAL_D2_D2;
                        rh.goal_kind = sGoals[g].kind;
                        rh.combine_op = OP_ADD;
                        rh.dir_flag = 0;
                        rh.need_w1 = 0;
                        rh.need_w2 = 1;
                        rh.extra_a = sGoals[g].ref_idx;
                        rh.extra_b = 0;
                        rh.prefer_s_idx = e.s_idx;
                        rh.mid_val = Y;
                        rh.v2_need = d2;
                        rh.known_w1.val = d1;
                        rh.known_w1.idx_a = e.s_idx;
                        rh.known_w1.idx_b = e.k_idx;
                        rh.known_w1.tier = 2;
                        rh.known_w1.op_dir = e.op_dir;
                        push_raw_hit(raw_hits, raw_count, rh);
                    }
                }
            } else if (d1 > Y) {
                uint64_t d2 = d1 - Y;
                if (bloom_test(bloom0, bloom1, half_words, d2)) {
                    RawHit rh{};
                    rh.form = FORM_6_GOAL_D2_D2;
                    rh.goal_kind = sGoals[g].kind;
                    rh.combine_op = OP_SUB;
                    rh.dir_flag = 0;
                    rh.need_w1 = 0;
                    rh.need_w2 = 1;
                    rh.extra_a = sGoals[g].ref_idx;
                    rh.extra_b = 0;
                    rh.prefer_s_idx = e.s_idx;
                    rh.mid_val = Y;
                    rh.v2_need = d2;
                    rh.known_w1.val = d1;
                    rh.known_w1.idx_a = e.s_idx;
                    rh.known_w1.idx_b = e.k_idx;
                    rh.known_w1.tier = 2;
                    rh.known_w1.op_dir = e.op_dir;
                    push_raw_hit(raw_hits, raw_count, rh);
                }
            }
        }
    }
}

// ============================================================================
// Query Kernel 5C & 6D: Factored Divisor Pairs (a * b == Y)
// ============================================================================

__global__ void query_divisor_pairs_kernel(
    const DivisorPairQuery* __restrict__ queries,
    int n_queries,
    const uint64_t* __restrict__ bloom0,
    const uint64_t* __restrict__ bloom1,
    uint64_t half_words,
    RawHit* __restrict__ raw_hits,
    uint32_t* __restrict__ raw_count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_queries) return;
    const DivisorPairQuery q = queries[i];
    if (bloom_test(bloom0, bloom1, half_words, q.a) &&
        bloom_test(bloom0, bloom1, half_words, q.b)) {
        RawHit rh{};
        rh.form = (q.goal_kind == GOAL_DIRECT) ? FORM_5_D2_D2_MUL : FORM_6_GOAL_D2_MUL;
        rh.goal_kind = q.goal_kind;
        rh.combine_op = OP_MUL;
        rh.dir_flag = 0;
        rh.need_w1 = 1;
        rh.need_w2 = 1;
        rh.extra_a = q.ref_idx;
        rh.extra_b = 0;
        rh.prefer_s_idx = 0xFFFFFFFFu;
        rh.mid_val = q.y_val;
        rh.v1_need = q.a;
        rh.v2_need = q.b;
        push_raw_hit(raw_hits, raw_count, rh);
    }
}

// ============================================================================
// Query Kernel D3-B: X = (d1 * s1) +- d2  (plus ultra-tight R = |X - d1*s1| capture)
//   When max_ops == 6: probes HT_K and HT_S1 (5-op / 6-op, L2-cached!)
//   When max_ops >= 7: probes Bloom_D2 (6-op reuse or 7-op D3-lite!)
// ============================================================================

__global__ void query_d3b_d2s1_kernel(
    uint64_t X,
    int max_ops,
    const uint64_t* __restrict__ d_K,
    const FastDiv64* __restrict__ d_K_div,
    int nK,
    const uint64_t* __restrict__ d_S1,
    const float* __restrict__ d_S1_f,
    const FastDiv64* __restrict__ d_S1_div,
    int nS1,
    const uint32_t* __restrict__ d_S1_d2_idx,
    int nS1_d2,
    uint64_t value_limit,
    const uint64_t* __restrict__ d_htK_keys,
    const int32_t* __restrict__ d_htK_vals,
    const uint64_t* __restrict__ d_htS1_keys,
    const int32_t* __restrict__ d_htS1_vals,
    uint32_t htS1_mask,
    const uint64_t* __restrict__ bloom0,
    const uint64_t* __restrict__ bloom1,
    uint64_t half_words,
    RawHit* __restrict__ raw_hits,
    uint32_t* __restrict__ raw_count,
    bool collect_rems,
    uint64_t rem_tight_thresh,
    uint64_t rem_wide_thresh,
    SmallRemCand* __restrict__ rem_tight,
    uint32_t* __restrict__ rem_tight_cnt,
    SmallRemCand* __restrict__ rem_wide,
    uint32_t* __restrict__ rem_wide_cnt) {
    __shared__ uint64_t sK[kMaxK];

    for (int j = threadIdx.x; j < nK; j += blockDim.x) {
        sK[j] = d_K[j];
    }
    __syncthreads();

    if (nS1 <= 0) return;
    const uint64_t s1_min = d_S1[0];
    const uint64_t max_d1 = value_limit / ((s1_min > 1ULL) ? s1_min : 1ULL);
    const float X_f = static_cast<float>(X);

    const int warp_in_block = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int warps_per_block = blockDim.x >> 5;
    const int global_warp = blockIdx.x * warps_per_block + warp_in_block;
    const int total_warps = gridDim.x * warps_per_block;

    auto probe_d1 = [&](uint64_t d1, uint32_t s_idx, uint16_t k_idx, uint8_t op_dir) {
        if (d1 < 2ULL || d1 > max_d1 || d1 > X) return;
        float q_f = X_f * __frcp_rn(static_cast<float>(d1));
        int pos = lower_bound_f32(d_S1_f, 0, nS1, q_f);
        int lo = (pos > 0) ? (pos - 1) : 0;
        int hi = (pos < nS1) ? pos : (nS1 - 1);

        const uint64_t diff_cap = (X >> 3) + 1024ULL;
        for (int m = lo; m <= hi; ++m) {
            uint64_t s1 = d_S1[m];
            if (s1 < 2ULL) continue;
            uint64_t P = 0;
            if (!mul_le_limit(d1, s1, value_limit, P)) continue;
            if (P == X) continue;
            uint64_t diff = (P > X) ? (P - X) : (X - P);
            if (diff > diff_cap) continue;

            if (collect_rems && diff <= rem_tight_thresh) {
                SmallRemCand rc{};
                rc.R = diff;
                rc.P = P;
                rc.d1_val = d1;
                rc.idx_a = s_idx;
                rc.idx_b = static_cast<uint32_t>(m);
                rc.d1_k_idx = k_idx;
                rc.d1_op_dir = op_dir;
                rc.kind = 2;
                push_small_rem_bucketed(
                    rc, rem_tight_thresh, rem_wide_thresh,
                    rem_tight, rem_tight_cnt, rem_wide, rem_wide_cnt);
            }

            bool hit = false;
            if (max_ops >= 7) {
                hit = bloom_test(bloom0, bloom1, half_words, diff);
            } else {
                hit = (ht_find(d_htK_keys, d_htK_vals, kHtKMask, diff) >= 0) ||
                      (ht_find(d_htS1_keys, d_htS1_vals, htS1_mask, diff) >= 0);
            }
            if (hit) {
                RawHit rh{};
                rh.form = FORM_D3_D2_S1_D2;
                rh.goal_kind = GOAL_DIRECT;
                rh.combine_op = (P > X) ? OP_SUB : OP_ADD;
                rh.dir_flag = 0;
                rh.need_w1 = 0;
                rh.need_w2 = 1;
                rh.extra_a = static_cast<uint32_t>(m);
                rh.extra_b = 0;
                rh.prefer_s_idx = s_idx;
                rh.mid_val = P;
                rh.v2_need = diff;
                rh.known_w1.val = d1;
                rh.known_w1.idx_a = s_idx;
                rh.known_w1.idx_b = k_idx;
                rh.known_w1.tier = 2;
                rh.known_w1.op_dir = op_dir;
                push_raw_hit(raw_hits, raw_count, rh);
            }
        }
    };

    for (int i = global_warp; i < nS1_d2; i += total_warps) {
        const uint32_t s_idx = d_S1_d2_idx[i];
        const uint64_t s = d_S1[s_idx];
        const FastDiv64 s_div = d_S1_div[s_idx];

        if (lane == 0) {
            if (s <= value_limit - s) {
                probe_d1(s + s, s_idx, 0, D2_S_DBL);
            }
            uint64_t sq = 0;
            if (mul_le_limit(s, s, value_limit, sq)) {
                probe_d1(sq, s_idx, 0, D2_S_SQ);
            }
        }

        for (int j = lane; j < nK; j += 32) {
            const uint64_t k = sK[j];
            const FastDiv64& kd = d_K_div[j];

            if (s <= value_limit - k) {
                probe_d1(s + k, s_idx, static_cast<uint16_t>(j), D2_S_ADD_K);
            }
            if (s > k) {
                probe_d1(s - k, s_idx, static_cast<uint16_t>(j), D2_S_SUB_K);
            } else if (k > s) {
                probe_d1(k - s, s_idx, static_cast<uint16_t>(j), D2_K_SUB_S);
            }
            if (s <= kd.mul_lim) {
                probe_d1(s * k, s_idx, static_cast<uint16_t>(j), D2_S_MUL_K);
            }
            if (s >= k) {
                uint64_t q = 0;
                if (kd.try_div(s, q) && q >= 2ULL) {
                    probe_d1(q, s_idx, static_cast<uint16_t>(j), D2_S_DIV_K);
                }
            } else {
                uint64_t q = 0;
                if (s_div.try_div(k, q) && q >= 2ULL) {
                    probe_d1(q, s_idx, static_cast<uint16_t>(j), D2_K_DIV_S);
                }
            }
        }
    }
}

// ============================================================================
// v5 Kernel 1: Ceiling-Safe S1/K Quotient-Split & Direct Nudge
//   For every m in K U S1 (full S1!) with 2 <= m <= X/2:
//     q0 = X / m, r0 = X - q0*m, P0 = q0*m <= X <= value_limit   (X = P0 + r0)
//     q1 = q0 + 1, ONLY IF mul_le_limit(q1, m, value_limit, P1)  (X = P1 - r1)
//   1) Probes Bloom_D2(q) with r in {0} U K U S1 (and r in D2 if max_ops >= 7)
//   2) Collects smallest-q QuotSplitCand (r in {0} U K U S1) for 2-stage GPU solve!
// ============================================================================

constexpr uint32_t kMaxQuotCands = 4096;

__device__ __forceinline__ void push_quot_cand(
    const QuotSplitCand& c,
    uint64_t q_tight_thresh,
    uint64_t q_wide_thresh,
    QuotSplitCand* __restrict__ q_tight,
    uint32_t* __restrict__ q_tight_cnt,
    QuotSplitCand* __restrict__ q_wide,
    uint32_t* __restrict__ q_wide_cnt) {
    if (c.q < 2ULL || c.q > q_wide_thresh) return;
    bool is_tight = (c.r_tier != 1) || (c.q <= q_tight_thresh);
    if (is_tight) {
        if (*q_tight_cnt < kMaxQuotCands) {
            uint32_t slot = atomicAdd(q_tight_cnt, 1U);
            if (slot < kMaxQuotCands) q_tight[slot] = c;
        }
    } else if (*q_wide_cnt < kMaxQuotCands) {
        uint32_t slot = atomicAdd(q_wide_cnt, 1U);
        if (slot < kMaxQuotCands) q_wide[slot] = c;
    }
}

__global__ void query_s1_quot_split_kernel(
    uint64_t X,
    int max_ops,
    bool collect_quot_splits,
    uint64_t q_tight_thresh,
    uint64_t q_wide_thresh,
    uint64_t max_S1_val,
    const uint64_t* __restrict__ d_K,
    int nK,
    const uint64_t* __restrict__ d_S1,
    int nS1,
    uint64_t value_limit,
    const uint64_t* __restrict__ d_htK_keys,
    const int32_t* __restrict__ d_htK_vals,
    const uint64_t* __restrict__ d_htS1_keys,
    const int32_t* __restrict__ d_htS1_vals,
    uint32_t htS1_mask,
    const uint64_t* __restrict__ bloom0,
    const uint64_t* __restrict__ bloom1,
    uint64_t half_words,
    RawHit* __restrict__ raw_hits,
    uint32_t* __restrict__ raw_count,
    QuotSplitCand* __restrict__ q_tight,
    uint32_t* __restrict__ q_tight_cnt,
    QuotSplitCand* __restrict__ q_wide,
    uint32_t* __restrict__ q_wide_cnt) {
    const uint64_t half_X = X >> 1;
    const bool allow_d2_r = (max_ops >= 7);
    const int total_m = nK + nS1;

    auto process_qr = [&](uint64_t m, uint32_t m_idx, uint8_t m_tier,
                          uint64_t q, uint64_t P, uint64_t r, uint8_t comb_op) {
        if (q < 2ULL) return;
        // Classify r in {0} U K U S1
        uint8_t r_tier = 255;
        uint32_t r_idx = 0;
        if (r == 0ULL) {
            r_tier = 254;
        } else {
            int32_t ki = ht_find(d_htK_keys, d_htK_vals, kHtKMask, r);
            if (ki >= 0) {
                r_tier = 0;
                r_idx = static_cast<uint32_t>(ki);
            } else if (r <= max_S1_val) {
                int32_t si = ht_find(d_htS1_keys, d_htS1_vals, htS1_mask, r);
                if (si >= 0) {
                    r_tier = 1;
                    r_idx = static_cast<uint32_t>(si);
                }
            }
        }

        if (r_tier != 255) {
            // Check direct Bloom hit on q -> 4/5/6-op hit!
            if (bloom_test(bloom0, bloom1, half_words, q)) {
                RawHit rh{};
                rh.form = FORM_7_D2_QUOT_NUDGE;
                rh.goal_kind = GOAL_DIRECT;
                rh.combine_op = (r == 0ULL) ? OP_MUL : comb_op;
                rh.dir_flag = (r == 0ULL) ? 0 : ((r_tier == 0) ? 1 : 2);
                rh.need_w1 = 0;
                rh.need_w2 = 1;
                rh.extra_a = r_idx;
                rh.extra_b = 0;
                rh.prefer_s_idx = (m_tier == 1) ? m_idx : ((r_tier == 1) ? r_idx : 0xFFFFFFFFu);
                rh.mid_val = (r == 0ULL) ? X : P;
                rh.v2_need = q;
                rh.known_w1.val = m;
                rh.known_w1.idx_a = m_idx;
                rh.known_w1.idx_b = 0;
                rh.known_w1.tier = m_tier;
                rh.known_w1.op_dir = 0;
                push_raw_hit(raw_hits, raw_count, rh);
            }
            // Collect smallest-q QuotientSplitCand for 2-stage GPU solve!
            if (collect_quot_splits && q <= q_wide_thresh) {
                QuotSplitCand qc{};
                qc.q = q;
                qc.P = P;
                qc.r = r;
                qc.m_idx = m_idx;
                qc.r_idx = r_idx;
                qc.m_tier = m_tier;
                qc.r_tier = r_tier;
                qc.combine_op = comb_op;
                qc.base_ops = static_cast<uint8_t>((m_tier == 1 ? 1 : 0) + (r_tier == 1 ? 1 : 0) + 1 + (r > 0ULL ? 1 : 0));
                push_quot_cand(qc, q_tight_thresh, q_wide_thresh,
                               q_tight, q_tight_cnt, q_wide, q_wide_cnt);
            }
        } else if (allow_d2_r) {
            // r is not in K U S1: test if BOTH q and r are in D2 (6-7 op: m * d2 +- d3!)
            // Test larger (sparser) one first!
            uint64_t first = (q >= r) ? q : r;
            uint64_t second = (q >= r) ? r : q;
            if (bloom_test(bloom0, bloom1, half_words, first) &&
                bloom_test(bloom0, bloom1, half_words, second)) {
                RawHit rh{};
                rh.form = FORM_7_D2_QUOT_NUDGE;
                rh.goal_kind = GOAL_DIRECT;
                rh.combine_op = comb_op;
                rh.dir_flag = (m_tier == 0) ? 4 : 5;
                rh.need_w1 = 1;
                rh.need_w2 = 1;
                rh.extra_a = m_idx;
                rh.extra_b = 0;
                rh.prefer_s_idx = (m_tier == 1) ? m_idx : 0xFFFFFFFFu;
                rh.mid_val = P;
                rh.v1_need = q;
                rh.v2_need = r;
                push_raw_hit(raw_hits, raw_count, rh);
            }
        }
    };

    // Walk in descending order of m so larger m (smaller q!) populates buffers first!
    for (int rev = blockIdx.x * blockDim.x + threadIdx.x; rev < total_m; rev += blockDim.x * gridDim.x) {
        int idx = total_m - 1 - rev;
        uint64_t m = 0;
        uint32_t m_idx = 0;
        uint8_t m_tier = 0;
        if (idx < nK) {
            m = d_K[idx];
            m_idx = static_cast<uint32_t>(idx);
            m_tier = 0;
        } else {
            int si = idx - nK;
            m = d_S1[si];
            m_idx = static_cast<uint32_t>(si);
            m_tier = 1;
        }
        if (m < 2ULL || m > half_X) continue;

        uint64_t q0 = X / m;
        uint64_t P0 = q0 * m;
        uint64_t r0 = X - P0;
        process_qr(m, m_idx, m_tier, q0, P0, r0, OP_ADD);

        uint64_t q1 = q0 + 1ULL;
        uint64_t P1 = 0;
        if (r0 > 0ULL && mul_le_limit(q1, m, value_limit, P1)) {
            uint64_t r1 = P1 - X;
            process_qr(m, m_idx, m_tier, q1, P1, r1, OP_SUB);
        }
    }
}

// ============================================================================
// v5 Kernel 2: GPU D2-Quotient-Nudge (100% Ceiling-Safe)
//   Streams d1 in D2(K) with 2 <= d1 <= X/2:
//     q0 = floor(X / d1), r0 = X - d1*q0           -> X = d1*q0 + r0
//     q1 = q0 + 1 (ONLY IF d1*q1 <= value_limit!)  -> X = d1*q1 - r1
//   Probes d2 = q in Bloom_D2(K) where r in {0} U K U S1 (5-7 ops),
//   and when max_ops >= 8 also probes r in Bloom_D2(K) (8-op d1*d2 +- d3!).
// ============================================================================

__global__ void query_d2_quot_nudge_kernel(
    uint64_t X,
    int max_ops,
    uint64_t max_S1_val,
    const uint64_t* __restrict__ d_K,
    const FastDiv64* __restrict__ d_K_div,
    int nK,
    const uint64_t* __restrict__ d_S1,
    const FastDiv64* __restrict__ d_S1_div,
    const uint32_t* __restrict__ d_S1_d2_idx,
    int nS1_d2,
    uint64_t value_limit,
    const uint64_t* __restrict__ d_htK_keys,
    const int32_t* __restrict__ d_htK_vals,
    const uint64_t* __restrict__ d_htS1_keys,
    const int32_t* __restrict__ d_htS1_vals,
    uint32_t htS1_mask,
    const uint64_t* __restrict__ bloom0,
    const uint64_t* __restrict__ bloom1,
    uint64_t half_words,
    RawHit* __restrict__ raw_hits,
    uint32_t* __restrict__ raw_count) {
    __shared__ uint64_t sK[kMaxK];

    for (int j = threadIdx.x; j < nK; j += blockDim.x) {
        sK[j] = d_K[j];
    }
    __syncthreads();

    const uint64_t half_X = X >> 1;
    const bool allow_d2_r = (max_ops >= 8);
    // Reserve 75% of raw_hits for 5-7 op hits (r in {0} U K U S1) so 8-op hits never crowd them out!
    const uint32_t d2_r_soft_cap = kMaxRawHits >> 2;

    const int warp_in_block = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int warps_per_block = blockDim.x >> 5;
    const int global_warp = blockIdx.x * warps_per_block + warp_in_block;
    const int total_warps = gridDim.x * warps_per_block;

    auto emit_r_ks1 = [&](uint64_t d1, uint32_t s_idx, uint16_t k_idx, uint8_t op_dir,
                          uint64_t q, uint64_t P, uint64_t r, uint8_t comb_op,
                          uint8_t dflag, uint32_t r_idx) {
        RawHit rh{};
        rh.form = FORM_7_D2_QUOT_NUDGE;
        rh.goal_kind = GOAL_DIRECT;
        rh.combine_op = (dflag == 0) ? OP_MUL : comb_op;
        rh.dir_flag = dflag;
        rh.need_w1 = 0;
        rh.need_w2 = 1;
        rh.extra_a = r_idx;
        rh.extra_b = 0;
        rh.prefer_s_idx = s_idx;
        rh.mid_val = (dflag == 0) ? X : P;
        rh.v2_need = q;
        rh.known_w1.val = d1;
        rh.known_w1.idx_a = s_idx;
        rh.known_w1.idx_b = k_idx;
        rh.known_w1.tier = 2;
        rh.known_w1.op_dir = op_dir;
        push_raw_hit(raw_hits, raw_count, rh);
    };

    auto emit_r_d2 = [&](uint32_t s_idx, uint16_t k_idx, uint8_t op_dir,
                         uint64_t q, uint64_t P, uint64_t r, uint8_t comb_op) {
        if (*raw_count >= d2_r_soft_cap) return;
        RawHit rh{};
        rh.form = FORM_7_D2_QUOT_NUDGE;
        rh.goal_kind = GOAL_DIRECT;
        rh.combine_op = comb_op;
        rh.dir_flag = 3;
        rh.need_w1 = 1;
        rh.need_w2 = 1;
        rh.extra_a = s_idx;
        rh.extra_b = (static_cast<uint32_t>(k_idx) << 8) | static_cast<uint32_t>(op_dir);
        rh.prefer_s_idx = s_idx;
        rh.mid_val = P;
        rh.v1_need = q;
        rh.v2_need = r;
        push_raw_hit(raw_hits, raw_count, rh);
    };

    auto check_qr = [&](uint64_t d1, uint32_t s_idx, uint16_t k_idx, uint8_t op_dir,
                        uint64_t q, uint64_t P, uint64_t r, uint8_t comb_op) {
        if (q < 2ULL) return;
        if (r == 0ULL) {
            if (bloom_test(bloom0, bloom1, half_words, q)) {
                emit_r_ks1(d1, s_idx, k_idx, op_dir, q, X, 0ULL, OP_MUL, 0, 0U);
            }
            return;
        }
        if (q >= r) {
            // Test Bloom(q) first (larger => rarer!)
            if (!bloom_test(bloom0, bloom1, half_words, q)) return;
            int32_t ki = ht_find(d_htK_keys, d_htK_vals, kHtKMask, r);
            if (ki >= 0) {
                emit_r_ks1(d1, s_idx, k_idx, op_dir, q, P, r, comb_op, 1, static_cast<uint32_t>(ki));
                return;
            }
            if (r <= max_S1_val) {
                int32_t si = ht_find(d_htS1_keys, d_htS1_vals, htS1_mask, r);
                if (si >= 0) {
                    emit_r_ks1(d1, s_idx, k_idx, op_dir, q, P, r, comb_op, 2, static_cast<uint32_t>(si));
                    return;
                }
            }
            if (allow_d2_r && *raw_count < d2_r_soft_cap &&
                bloom_test(bloom0, bloom1, half_words, r)) {
                emit_r_d2(s_idx, k_idx, op_dir, q, P, r, comb_op);
            }
        } else {
            // r > q: check r first
            if (!allow_d2_r) {
                int32_t ki = ht_find(d_htK_keys, d_htK_vals, kHtKMask, r);
                if (ki >= 0) {
                    if (bloom_test(bloom0, bloom1, half_words, q)) {
                        emit_r_ks1(d1, s_idx, k_idx, op_dir, q, P, r, comb_op, 1, static_cast<uint32_t>(ki));
                    }
                    return;
                }
                if (r <= max_S1_val) {
                    int32_t si = ht_find(d_htS1_keys, d_htS1_vals, htS1_mask, r);
                    if (si >= 0 && bloom_test(bloom0, bloom1, half_words, q)) {
                        emit_r_ks1(d1, s_idx, k_idx, op_dir, q, P, r, comb_op, 2, static_cast<uint32_t>(si));
                    }
                }
            } else {
                if (!bloom_test(bloom0, bloom1, half_words, r)) return;
                if (!bloom_test(bloom0, bloom1, half_words, q)) return;
                int32_t ki = ht_find(d_htK_keys, d_htK_vals, kHtKMask, r);
                if (ki >= 0) {
                    emit_r_ks1(d1, s_idx, k_idx, op_dir, q, P, r, comb_op, 1, static_cast<uint32_t>(ki));
                    return;
                }
                if (r <= max_S1_val) {
                    int32_t si = ht_find(d_htS1_keys, d_htS1_vals, htS1_mask, r);
                    if (si >= 0) {
                        emit_r_ks1(d1, s_idx, k_idx, op_dir, q, P, r, comb_op, 2, static_cast<uint32_t>(si));
                        return;
                    }
                }
                emit_r_d2(s_idx, k_idx, op_dir, q, P, r, comb_op);
            }
        }
    };

    auto probe_d1 = [&](uint64_t d1, uint32_t s_idx, uint16_t k_idx, uint8_t op_dir) {
        if (d1 < 2ULL || d1 > half_X) return;
        uint64_t q0 = X / d1;
        uint64_t P0 = q0 * d1;
        uint64_t r0 = X - P0;
        check_qr(d1, s_idx, k_idx, op_dir, q0, P0, r0, OP_ADD);

        if (r0 > 0ULL) {
            uint64_t q1 = q0 + 1ULL;
            uint64_t P1 = 0;
            if (mul_le_limit(d1, q1, value_limit, P1)) {
                uint64_t r1 = P1 - X;
                check_qr(d1, s_idx, k_idx, op_dir, q1, P1, r1, OP_SUB);
            }
        }
    };

    for (int i = global_warp; i < nS1_d2; i += total_warps) {
        const uint32_t s_idx = d_S1_d2_idx[i];
        const uint64_t s = d_S1[s_idx];
        const FastDiv64 s_div = d_S1_div[s_idx];

        if (lane == 0) {
            if (s <= value_limit - s) {
                probe_d1(s + s, s_idx, 0, D2_S_DBL);
            }
            uint64_t sq = 0;
            if (mul_le_limit(s, s, value_limit, sq)) {
                probe_d1(sq, s_idx, 0, D2_S_SQ);
            }
        }

        for (int j = lane; j < nK; j += 32) {
            const uint64_t k = sK[j];
            const FastDiv64& kd = d_K_div[j];

            if (s <= value_limit - k) {
                probe_d1(s + k, s_idx, static_cast<uint16_t>(j), D2_S_ADD_K);
            }
            if (s > k) {
                probe_d1(s - k, s_idx, static_cast<uint16_t>(j), D2_S_SUB_K);
            } else if (k > s) {
                probe_d1(k - s, s_idx, static_cast<uint16_t>(j), D2_K_SUB_S);
            }
            if (s <= kd.mul_lim) {
                probe_d1(s * k, s_idx, static_cast<uint16_t>(j), D2_S_MUL_K);
            }
            if (s >= k) {
                uint64_t q = 0;
                if (kd.try_div(s, q) && q >= 2ULL) {
                    probe_d1(q, s_idx, static_cast<uint16_t>(j), D2_S_DIV_K);
                }
            } else {
                uint64_t q = 0;
                if (s_div.try_div(k, q) && q >= 2ULL) {
                    probe_d1(q, s_idx, static_cast<uint16_t>(j), D2_K_DIV_S);
                }
            }
        }
    }
}

// ============================================================================
// v5 Kernel 3: GPU 2-Target Joint Hub Oracles (100% Ceiling-Safe)
//   3A) query_joint_dirichlet_kernel: Ratio-matched multipliers m1, m2 in {1} U K U S1
//       with shared bridge w (Mode 1: w in D2; Mode 2: smaller w solved via GPU oracle!)
//   3B) query_joint_d2_hub_kernel: Exhaustive shared hub w in S1 U D2(K) closing X1, X2
//       via multipliers m1, m2 in {1} U K!
//   3C) verify_raw_joint_hits_kernel: Exact GPU witness recovery (0 false positives!)
// ============================================================================

struct DirichletMult {
    uint64_t val;
    uint32_t idx;
    uint8_t tier;   // 0 = 1, 1 = K, 2 = S1
    uint8_t pad[3];
};

__device__ __forceinline__ int lower_bound_mult(
    const DirichletMult* __restrict__ arr, int lo, int hi, uint64_t key) {
    while (lo < hi) {
        int mid = lo + ((hi - lo) >> 1);
        if (arr[mid].val < key) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}

__global__ void query_joint_dirichlet_kernel(
    uint64_t X1,
    uint64_t X2,
    double ratio_12,   // (double)X1 / (double)X2
    int half_win,
    uint64_t w_mode2_cap,
    const DirichletMult* __restrict__ d_M,
    int nM,
    uint64_t value_limit,
    const uint64_t* __restrict__ bloom0,
    const uint64_t* __restrict__ bloom1,
    uint64_t half_words,
    RawJointHit* __restrict__ raw_joint,
    uint32_t* __restrict__ raw_joint_cnt) {
    const uint32_t mode2_soft_cap = kMaxRawJointHits >> 1;

    auto test_w = [&](uint64_t w, const DirichletMult& m1, const DirichletMult& m2) {
        if (w < 2ULL || w > value_limit) return;
        uint64_t p1 = 0, p2 = 0;
        if (m1.tier == 0) {
            p1 = w;
        } else {
            if (!mul_le_limit(w, m1.val, value_limit, p1)) return;
        }
        if (m2.tier == 0) {
            p2 = w;
        } else {
            if (!mul_le_limit(w, m2.val, value_limit, p2)) return;
        }
        uint64_t r1 = (X1 >= p1) ? (X1 - p1) : (p1 - X1);
        uint64_t r2 = (X2 >= p2) ? (X2 - p2) : (p2 - X2);
        // Reject trivial huge residuals (bigger than X/4)
        if (r1 > (X1 >> 2) || r2 > (X2 >> 2)) return;

        if (r1 > 0ULL && !bloom_test(bloom0, bloom1, half_words, r1)) return;
        if (r2 > 0ULL && !bloom_test(bloom0, bloom1, half_words, r2)) return;

        bool w_in_d2 = bloom_test(bloom0, bloom1, half_words, w);
        bool can_m2 = (!w_in_d2) && (w <= w_mode2_cap) && (*raw_joint_cnt < mode2_soft_cap);
        if (!w_in_d2 && !can_m2) return;

        RawJointHit rjh{};
        rjh.need_w_wit = 1;
        rjh.allow_mode2 = (w <= w_mode2_cap) ? 1 : 0;
        rjh.m1_tier = m1.tier;
        rjh.m2_tier = m2.tier;
        rjh.op1 = (X1 >= p1) ? OP_ADD : OP_SUB;
        rjh.op2 = (X2 >= p2) ? OP_ADD : OP_SUB;
        rjh.dir1 = 0;
        rjh.dir2 = 0;
        rjh.m1_idx = m1.idx;
        rjh.m2_idx = m2.idx;
        rjh.w_val = w;
        rjh.p1_val = p1;
        rjh.p2_val = p2;
        rjh.r1_val = r1;
        rjh.r2_val = r2;
        push_raw_joint_hit(raw_joint, raw_joint_cnt, rjh);
    };

    for (int b = blockIdx.x * blockDim.x + threadIdx.x; b < nM; b += blockDim.x * gridDim.x) {
        const DirichletMult m2 = d_M[b];
        if (m2.val == 0ULL || m2.val > X2) continue;
        double est_d = static_cast<double>(m2.val) * ratio_12;
        if (est_d < 1.0 || est_d > static_cast<double>(X1)) continue;
        uint64_t m1_est = static_cast<uint64_t>(est_d + 0.5);
        int pos = lower_bound_mult(d_M, 0, nM, m1_est);
        int lo = (pos > half_win) ? (pos - half_win) : 0;
        int hi = (pos + half_win < nM) ? (pos + half_win) : (nM - 1);

        uint64_t q2 = X2 / m2.val;
        for (int a = lo; a <= hi; ++a) {
            const DirichletMult m1 = d_M[a];
            if (m1.val == 0ULL || m1.val > X1) continue;
            if (m1.tier == 0 && m2.tier == 0) continue;
            uint64_t q1 = X1 / m1.val;
            test_w(q1, m1, m2);
            if (q2 != q1) {
                test_w(q2, m1, m2);
                uint64_t qmid = (q1 >> 1) + (q2 >> 1) + ((q1 & q2) & 1ULL);
                if (qmid != q1 && qmid != q2) {
                    test_w(qmid, m1, m2);
                }
            }
            if (q1 + 1ULL != q2) {
                test_w(q1 + 1ULL, m1, m2);
            }
        }
    }
}

__global__ void query_joint_d2_hub_kernel(
    uint64_t X1,
    uint64_t X2,
    const uint64_t* __restrict__ d_K,
    const FastDiv64* __restrict__ d_K_div,
    int nK,
    const uint64_t* __restrict__ d_S1,
    const FastDiv64* __restrict__ d_S1_div,
    const uint32_t* __restrict__ d_S1_d2_idx,
    int nS1_d2,
    uint64_t value_limit,
    const uint64_t* __restrict__ bloom0,
    const uint64_t* __restrict__ bloom1,
    uint64_t half_words,
    RawJointHit* __restrict__ raw_joint,
    uint32_t* __restrict__ raw_joint_cnt) {
    __shared__ uint64_t sK[kMaxK];
    __shared__ float sK_f[kMaxK];

    for (int j = threadIdx.x; j < nK; j += blockDim.x) {
        sK[j] = d_K[j];
        sK_f[j] = static_cast<float>(d_K[j]);
    }
    __syncthreads();

    const float X1_f = static_cast<float>(X1);
    const float X2_f = static_cast<float>(X2);

    const int warp_in_block = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int warps_per_block = blockDim.x >> 5;
    const int global_warp = blockIdx.x * warps_per_block + warp_in_block;
    const int total_warps = gridDim.x * warps_per_block;

    auto find_match = [&](uint64_t X, float X_f, uint64_t w, float inv_w,
                          uint8_t& out_mtier, uint32_t& out_midx,
                          uint64_t& out_p, uint64_t& out_r,
                          uint8_t& out_op, uint8_t& out_dir) -> bool {
        // 1) Try m = 1 (direct X = w +- r or r - w) when w is close to X
        if (w <= X) {
            uint64_t r = X - w;
            if (r <= (X >> 2) && (r == 0ULL || bloom_test(bloom0, bloom1, half_words, r))) {
                out_mtier = 0; out_midx = 0; out_p = w; out_r = r; out_op = OP_ADD; out_dir = 0;
                return true;
            }
        } else {
            uint64_t r = w - X;
            if (r <= (X >> 2) && bloom_test(bloom0, bloom1, half_words, r)) {
                out_mtier = 0; out_midx = 0; out_p = w; out_r = r; out_op = OP_SUB; out_dir = 0;
                return true;
            }
        }
        // 2) Try bracketing K neighbors around X / w
        if (nK > 0 && w <= X) {
            float q_f = X_f * inv_w;
            int pos = lower_bound_f32(sK_f, 0, nK, q_f);
            int lo = (pos > 0) ? (pos - 1) : 0;
            int hi = (pos < nK) ? pos : (nK - 1);
            for (int m = lo; m <= hi; ++m) {
                uint64_t k = sK[m];
                if (k < 2ULL) continue;
                uint64_t P = 0;
                if (!mul_le_limit(w, k, value_limit, P)) continue;
                uint64_t r = (X >= P) ? (X - P) : (P - X);
                if (r > (X >> 2)) continue;
                if (r == 0ULL || bloom_test(bloom0, bloom1, half_words, r)) {
                    out_mtier = 1;
                    out_midx = static_cast<uint32_t>(m);
                    out_p = P;
                    out_r = r;
                    out_op = (X >= P) ? OP_ADD : OP_SUB;
                    out_dir = 0;
                    return true;
                }
            }
        }
        return false;
    };

    auto probe_w = [&](uint64_t w, uint32_t s_idx, uint16_t k_idx, uint8_t tier, uint8_t op_dir) {
        if (w < 2ULL) return;
        float inv_w = __frcp_rn(static_cast<float>(w));
        uint8_t mt1 = 0, op1 = 0, dir1 = 0;
        uint32_t mi1 = 0;
        uint64_t p1 = 0, r1 = 0;
        if (!find_match(X1, X1_f, w, inv_w, mt1, mi1, p1, r1, op1, dir1)) return;

        uint8_t mt2 = 0, op2 = 0, dir2 = 0;
        uint32_t mi2 = 0;
        uint64_t p2 = 0, r2 = 0;
        if (!find_match(X2, X2_f, w, inv_w, mt2, mi2, p2, r2, op2, dir2)) return;

        RawJointHit rjh{};
        rjh.need_w_wit = 0;
        rjh.allow_mode2 = 0;
        rjh.m1_tier = mt1;
        rjh.m2_tier = mt2;
        rjh.op1 = op1;
        rjh.op2 = op2;
        rjh.dir1 = dir1;
        rjh.dir2 = dir2;
        rjh.m1_idx = mi1;
        rjh.m2_idx = mi2;
        rjh.w_val = w;
        rjh.p1_val = p1;
        rjh.p2_val = p2;
        rjh.r1_val = r1;
        rjh.r2_val = r2;
        rjh.known_w.val = w;
        rjh.known_w.idx_a = s_idx;
        rjh.known_w.idx_b = k_idx;
        rjh.known_w.tier = tier;
        rjh.known_w.op_dir = op_dir;
        push_raw_joint_hit(raw_joint, raw_joint_cnt, rjh);
    };

    for (int i = global_warp; i < nS1_d2; i += total_warps) {
        const uint32_t s_idx = d_S1_d2_idx[i];
        const uint64_t s = d_S1[s_idx];
        const FastDiv64 s_div = d_S1_div[s_idx];

        if (lane == 0) {
            probe_w(s, s_idx, 0, 1, 0);
            if (s <= value_limit - s) {
                probe_w(s + s, s_idx, 0, 2, D2_S_DBL);
            }
            uint64_t sq = 0;
            if (mul_le_limit(s, s, value_limit, sq)) {
                probe_w(sq, s_idx, 0, 2, D2_S_SQ);
            }
        }

        for (int j = lane; j < nK; j += 32) {
            const uint64_t k = sK[j];
            const FastDiv64& kd = d_K_div[j];

            if (s <= value_limit - k) {
                probe_w(s + k, s_idx, static_cast<uint16_t>(j), 2, D2_S_ADD_K);
            }
            if (s > k) {
                probe_w(s - k, s_idx, static_cast<uint16_t>(j), 2, D2_S_SUB_K);
            } else if (k > s) {
                probe_w(k - s, s_idx, static_cast<uint16_t>(j), 2, D2_K_SUB_S);
            }
            if (s <= kd.mul_lim) {
                probe_w(s * k, s_idx, static_cast<uint16_t>(j), 2, D2_S_MUL_K);
            }
            if (s >= k) {
                uint64_t q = 0;
                if (kd.try_div(s, q) && q >= 2ULL) {
                    probe_w(q, s_idx, static_cast<uint16_t>(j), 2, D2_S_DIV_K);
                }
            } else {
                uint64_t q = 0;
                if (s_div.try_div(k, q) && q >= 2ULL) {
                    probe_w(q, s_idx, static_cast<uint16_t>(j), 2, D2_K_DIV_S);
                }
            }
        }
    }
}

__global__ void verify_raw_joint_hits_kernel(
    const RawJointHit* __restrict__ raw_hits,
    uint32_t n_raw,
    const uint64_t* __restrict__ d_K,
    const FastDiv64* __restrict__ d_K_div,
    int nK,
    const uint64_t* __restrict__ d_htK_keys,
    const int32_t* __restrict__ d_htK_vals,
    const uint64_t* __restrict__ d_htS1_keys,
    const int32_t* __restrict__ d_htS1_vals,
    uint32_t htS1_mask,
    uint64_t value_limit,
    JointPairHit* __restrict__ out_ver,
    uint32_t* __restrict__ out_count) {
    const uint32_t idx = blockIdx.x;
    if (idx >= n_raw) return;

    __shared__ RawJointHit rh;
    __shared__ D2Witness sw;
    __shared__ D2Witness sr1;
    __shared__ D2Witness sr2;
    __shared__ uint8_t smode;

    if (threadIdx.x == 0) {
        rh = raw_hits[idx];
        sw = rh.known_w;
        sr1.val = 0; sr1.idx_a = 0; sr1.idx_b = 0; sr1.tier = 254; sr1.op_dir = 0;
        sr2.val = 0; sr2.idx_a = 0; sr2.idx_b = 0; sr2.tier = 254; sr2.op_dir = 0;
        smode = 1;
    }
    __syncthreads();

    uint32_t pref = 0xFFFFFFFFu;
    if (rh.m1_tier == 2) pref = rh.m1_idx;
    else if (rh.m2_tier == 2) pref = rh.m2_idx;
    else if (!rh.need_w_wit && (rh.known_w.tier == 1 || rh.known_w.tier == 2)) pref = rh.known_w.idx_a;

    if (rh.r1_val > 0ULL) {
        D2Witness w1{};
        bool ok1 = block_recover_d2_witness(
            rh.r1_val, pref,
            d_K, d_K_div, nK,
            d_htK_keys, d_htK_vals,
            d_htS1_keys, d_htS1_vals, htS1_mask,
            value_limit, w1);
        if (!ok1) return;
        if (threadIdx.x == 0) sr1 = w1;
        __syncthreads();
    }

    if (rh.r2_val > 0ULL) {
        D2Witness w2{};
        bool ok2 = block_recover_d2_witness(
            rh.r2_val, pref,
            d_K, d_K_div, nK,
            d_htK_keys, d_htK_vals,
            d_htS1_keys, d_htS1_vals, htS1_mask,
            value_limit, w2);
        if (!ok2) return;
        if (threadIdx.x == 0) sr2 = w2;
        __syncthreads();
    }

    if (rh.need_w_wit) {
        D2Witness ww{};
        bool okw = block_recover_d2_witness(
            rh.w_val, pref,
            d_K, d_K_div, nK,
            d_htK_keys, d_htK_vals,
            d_htS1_keys, d_htS1_vals, htS1_mask,
            value_limit, ww);
        if (okw) {
            if (threadIdx.x == 0) {
                sw = ww;
                smode = 1;
            }
        } else if (rh.allow_mode2) {
            if (threadIdx.x == 0) {
                sw.val = rh.w_val;
                sw.idx_a = 0;
                sw.idx_b = 0;
                sw.tier = 255;
                sw.op_dir = 0;
                smode = 2;
            }
        } else {
            return;
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        uint32_t slot = atomicAdd(out_count, 1U);
        if (slot < kMaxVerJointHits) {
            JointPairHit jh{};
            jh.mode = smode;
            jh.m1_tier = rh.m1_tier;
            jh.m2_tier = rh.m2_tier;
            jh.op1 = rh.op1;
            jh.op2 = rh.op2;
            jh.dir1 = rh.dir1;
            jh.dir2 = rh.dir2;
            jh.pad = 0;
            jh.m1_idx = rh.m1_idx;
            jh.m2_idx = rh.m2_idx;
            jh.w_val = rh.w_val;
            jh.p1_val = rh.p1_val;
            jh.p2_val = rh.p2_val;
            jh.w_wit = sw;
            jh.r1_wit = sr1;
            jh.r2_wit = sr2;
            out_ver[slot] = jh;
        }
    }
}

}  // namespace

// ============================================================================
// GpuD2Oracle::Impl
// ============================================================================

struct GpuD2Oracle::Impl {
    GpuOracleConfig cfg;
    GpuDeviceInfo dev_info;
    cudaStream_t stream = nullptr;

    uint64_t half_words = 0;
    size_t half_bytes = 0;
    uint64_t* d_bloom0 = nullptr;
    uint64_t* d_bloom1 = nullptr;
    uint32_t n_buckets = 0;
    uint32_t* d_bucket_counts = nullptr;
    uint64_t* d_stage_keys = nullptr;
    uint32_t* d_ovf_count = nullptr;
    size_t stage_keys_cap = 0;

    // Pool buffers
    uint64_t* d_K = nullptr;
    FastDiv64* d_K_div = nullptr;
    uint64_t* d_S1 = nullptr;
    float* d_S1_f = nullptr;
    FastDiv64* d_S1_div = nullptr;
    uint32_t* d_S1_d2_idx = nullptr;
    int nS1_d2 = 0;

    // Hash tables
    uint64_t* d_htK_keys = nullptr;
    int32_t* d_htK_vals = nullptr;
    uint64_t* d_htS1_keys = nullptr;
    int32_t* d_htS1_vals = nullptr;
    uint32_t htS1_cap = 0;
    uint32_t htS1_mask = 0;

    // Scratch / hit buffers
    RawHit* d_raw_hits = nullptr;
    uint32_t* d_raw_count = nullptr;
    VerifiedGpuHit* d_ver_hits = nullptr;
    uint32_t* d_ver_count = nullptr;
    unsigned long long* d_insert_count = nullptr;

    GoalSpec* d_goals = nullptr;
    TailD1Entry* d_tail = nullptr;
    uint32_t* d_tail_count = nullptr;

    DivisorPairQuery* d_div_queries = nullptr;
    size_t div_queries_cap = 0;

    SmallRemCand* d_rem_tight = nullptr;
    uint32_t* d_rem_tight_cnt = nullptr;
    SmallRemCand* d_rem_wide = nullptr;
    uint32_t* d_rem_wide_cnt = nullptr;

    QuotSplitCand* d_quot_tight = nullptr;
    uint32_t* d_quot_tight_cnt = nullptr;
    QuotSplitCand* d_quot_wide = nullptr;
    uint32_t* d_quot_wide_cnt = nullptr;

    DirichletMult* d_dirichlet_M = nullptr;
    size_t dirichlet_cap = 0;
    RawJointHit* d_raw_joint = nullptr;
    uint32_t* d_raw_joint_cnt = nullptr;
    JointPairHit* d_ver_joint = nullptr;
    uint32_t* d_ver_joint_cnt = nullptr;

    // Pinned host staging buffers for zero-copy DMA H2D of S1 & S1_d2_idx
    uint64_t* p_S1 = nullptr;
    uint32_t* p_S1_d2_idx = nullptr;

    // Host mirrors for current D2 state
    std::vector<uint64_t> h_K;
    std::vector<uint64_t> h_S1;
    std::vector<uint32_t> h_S1_d2_idx;
    std::vector<FastDiv64> h_K_div;
    std::vector<uint64_t> h_htK_keys;
    std::vector<int32_t> h_htK_vals;
    uint64_t value_limit = 0;

    cudaEvent_t ev0 = nullptr;
    cudaEvent_t ev1 = nullptr;
    cudaEvent_t ev_m0 = nullptr;
    cudaEvent_t ev_m1 = nullptr;
    cudaEvent_t ev_h0 = nullptr;
    cudaEvent_t ev_h1 = nullptr;
    cudaEvent_t ev_b0 = nullptr;
    cudaEvent_t ev_b1 = nullptr;
    int pending_build_nK = 0;
    int pending_build_nS1 = 0;
    bool pending_build = false;

    explicit Impl(const GpuOracleConfig& c) : cfg(c) {
        int dev_count = 0;
        CUDA_CHECK(cudaGetDeviceCount(&dev_count));
        if (dev_count <= 0) {
            throw std::runtime_error("No CUDA devices found");
        }
        if (cfg.gpu_id < 0 || cfg.gpu_id >= dev_count) {
            throw std::runtime_error("Invalid --gpu id: " + std::to_string(cfg.gpu_id));
        }
        CUDA_CHECK(cudaSetDevice(cfg.gpu_id));

        cudaDeviceProp prop{};
        CUDA_CHECK(cudaGetDeviceProperties(&prop, cfg.gpu_id));
        size_t free_b = 0, total_b = 0;
        CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));

        dev_info.device_id = cfg.gpu_id;
        dev_info.name = prop.name;
        dev_info.sm_count = prop.multiProcessorCount;
        dev_info.cc_major = prop.major;
        dev_info.cc_minor = prop.minor;
        dev_info.total_vram_bytes = total_b;
        dev_info.free_vram_bytes = free_b;

        CUDA_CHECK(cudaStreamCreate(&stream));
        CUDA_CHECK(cudaEventCreate(&ev0));
        CUDA_CHECK(cudaEventCreate(&ev1));
        CUDA_CHECK(cudaEventCreate(&ev_m0));
        CUDA_CHECK(cudaEventCreate(&ev_m1));
        CUDA_CHECK(cudaEventCreate(&ev_h0));
        CUDA_CHECK(cudaEventCreate(&ev_h1));
        CUDA_CHECK(cudaEventCreate(&ev_b0));
        CUDA_CHECK(cudaEventCreate(&ev_b1));

        // Clamp Bloom size cleanly to leave >= 768 MiB headroom for tables/context (zero OOM on 2070 & T4!)
        // Bloom staging is preallocated from the exact per-build key bound (K, 3 per S1, 4 per D2 pair)
        // and reserved before sizing the filter; per-bucket slack adds 1/256 of the filter size.
        // On small GPUs the D2 pair budget shrinks so staging plus a 64 MiB filter fit the free VRAM.
        const uint64_t fixed_keys = static_cast<uint64_t>(kMaxK) + 3ULL * static_cast<uint64_t>(kMaxS1);
        constexpr uint64_t kStageBytesPerKey = 18;  // slots (1.25 x 8 B) + overflow list (8 B)
        const size_t head_b = 768ULL << 20, min_bloom_b = 64ULL << 20;
        const size_t avail_b = (free_b > head_b + min_bloom_b) ? (free_b - head_b - min_bloom_b) : 0;
        const uint64_t pairs_fit = (avail_b / kStageBytesPerKey > fixed_keys)
            ? (avail_b / kStageBytesPerKey - fixed_keys) / 4ULL : 0ULL;
        cfg.max_d2_pairs = std::min<uint64_t>(cfg.max_d2_pairs, pairs_fit);
        const uint64_t key_bound = 4ULL * std::max<uint64_t>(cfg.max_d2_pairs, 4096ULL * kMaxK) + fixed_keys;
        const size_t stage_b = static_cast<size_t>(key_bound + key_bound / 4ULL + key_bound) * sizeof(uint64_t);
        int bloom_mb = std::max(16, cfg.bloom_mb);
        const size_t reserve_b = head_b + stage_b;
        size_t max_safe_mb = (free_b > reserve_b + (132ULL << 20)) ? (((free_b - reserve_b) >> 20) * 256ULL / 257ULL) : 64;
        if (static_cast<size_t>(bloom_mb) > max_safe_mb) {
            bloom_mb = static_cast<int>(std::max<size_t>(64, max_safe_mb));
            cfg.bloom_mb = bloom_mb;
        }

        half_bytes = (static_cast<size_t>(bloom_mb) * 1024ULL * 1024ULL) / 2ULL;
        half_words = half_bytes / sizeof(uint64_t);
        half_bytes = half_words * sizeof(uint64_t);

        CUDA_CHECK(cudaMalloc(&d_bloom0, half_bytes));
        CUDA_CHECK(cudaMalloc(&d_bloom1, half_bytes));
        n_buckets = static_cast<uint32_t>(((half_words << 1) + (1ULL << kBloomBucketShift) - 1) >> kBloomBucketShift);
        CUDA_CHECK(cudaMalloc(&d_bucket_counts, n_buckets * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_ovf_count, sizeof(uint32_t)));
        stage_keys_cap = static_cast<size_t>(stage_slots(key_bound, n_buckets)) * n_buckets + key_bound;
        CUDA_CHECK(cudaMalloc(&d_stage_keys, stage_keys_cap * sizeof(uint64_t)));

        CUDA_CHECK(cudaMalloc(&d_K, kMaxK * sizeof(uint64_t)));
        CUDA_CHECK(cudaMalloc(&d_K_div, kMaxK * sizeof(FastDiv64)));
        CUDA_CHECK(cudaMalloc(&d_S1, kMaxS1 * sizeof(uint64_t)));
        CUDA_CHECK(cudaMalloc(&d_S1_f, kMaxS1 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_S1_div, kMaxS1 * sizeof(FastDiv64)));
        CUDA_CHECK(cudaMalloc(&d_S1_d2_idx, kMaxS1 * sizeof(uint32_t)));

        CUDA_CHECK(cudaMalloc(&d_htK_keys, kHtKSize * sizeof(uint64_t)));
        CUDA_CHECK(cudaMalloc(&d_htK_vals, kHtKSize * sizeof(int32_t)));

        htS1_cap = 1U << 20;  // 1M slots = 12 MiB (handles up to 262K S1 entries at <=25% load)
        htS1_mask = htS1_cap - 1U;
        CUDA_CHECK(cudaMalloc(&d_htS1_keys, htS1_cap * sizeof(uint64_t)));
        CUDA_CHECK(cudaMalloc(&d_htS1_vals, htS1_cap * sizeof(int32_t)));

        CUDA_CHECK(cudaMalloc(&d_raw_hits, kMaxRawHits * sizeof(RawHit)));
        CUDA_CHECK(cudaMalloc(&d_raw_count, sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_ver_hits, kMaxVerifiedHits * sizeof(VerifiedGpuHit)));
        CUDA_CHECK(cudaMalloc(&d_ver_count, sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_insert_count, sizeof(unsigned long long)));

        CUDA_CHECK(cudaMalloc(&d_goals, kMaxGoalsConst * sizeof(GoalSpec)));
        CUDA_CHECK(cudaMalloc(&d_tail, kMaxTailD1 * sizeof(TailD1Entry)));
        CUDA_CHECK(cudaMalloc(&d_tail_count, sizeof(uint32_t)));

        div_queries_cap = 131072;
        CUDA_CHECK(cudaMalloc(&d_div_queries, div_queries_cap * sizeof(DivisorPairQuery)));

        CUDA_CHECK(cudaMalloc(&d_rem_tight, kMaxSmallRems * sizeof(SmallRemCand)));
        CUDA_CHECK(cudaMalloc(&d_rem_tight_cnt, sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_rem_wide, kMaxSmallRems * sizeof(SmallRemCand)));
        CUDA_CHECK(cudaMalloc(&d_rem_wide_cnt, sizeof(uint32_t)));

        CUDA_CHECK(cudaMalloc(&d_quot_tight, kMaxQuotCands * sizeof(QuotSplitCand)));
        CUDA_CHECK(cudaMalloc(&d_quot_tight_cnt, sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_quot_wide, kMaxQuotCands * sizeof(QuotSplitCand)));
        CUDA_CHECK(cudaMalloc(&d_quot_wide_cnt, sizeof(uint32_t)));

        dirichlet_cap = static_cast<size_t>(std::max(32768, cfg.max_dirichlet_m));
        CUDA_CHECK(cudaMalloc(&d_dirichlet_M, dirichlet_cap * sizeof(DirichletMult)));
        CUDA_CHECK(cudaMalloc(&d_raw_joint, kMaxRawJointHits * sizeof(RawJointHit)));
        CUDA_CHECK(cudaMalloc(&d_raw_joint_cnt, sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_ver_joint, kMaxVerJointHits * sizeof(JointPairHit)));
        CUDA_CHECK(cudaMalloc(&d_ver_joint_cnt, sizeof(uint32_t)));

        CUDA_CHECK(cudaMallocHost(&p_S1, kMaxS1 * sizeof(uint64_t)));
        CUDA_CHECK(cudaMallocHost(&p_S1_d2_idx, kMaxS1 * sizeof(uint32_t)));
    }

    ~Impl() {
        cudaSetDevice(cfg.gpu_id);
        if (ev0) cudaEventDestroy(ev0);
        if (ev1) cudaEventDestroy(ev1);
        if (ev_m0) cudaEventDestroy(ev_m0);
        if (ev_m1) cudaEventDestroy(ev_m1);
        if (ev_h0) cudaEventDestroy(ev_h0);
        if (ev_h1) cudaEventDestroy(ev_h1);
        if (ev_b0) cudaEventDestroy(ev_b0);
        if (ev_b1) cudaEventDestroy(ev_b1);
        if (stream) cudaStreamDestroy(stream);
        if (p_S1) cudaFreeHost(p_S1);
        if (p_S1_d2_idx) cudaFreeHost(p_S1_d2_idx);
        cudaFree(d_bloom0);
        cudaFree(d_bloom1);
        cudaFree(d_bucket_counts);
        cudaFree(d_stage_keys);
        cudaFree(d_ovf_count);
        cudaFree(d_K);
        cudaFree(d_K_div);
        cudaFree(d_S1);
        cudaFree(d_S1_f);
        cudaFree(d_S1_div);
        cudaFree(d_S1_d2_idx);
        cudaFree(d_htK_keys);
        cudaFree(d_htK_vals);
        cudaFree(d_htS1_keys);
        cudaFree(d_htS1_vals);
        cudaFree(d_raw_hits);
        cudaFree(d_raw_count);
        cudaFree(d_ver_hits);
        cudaFree(d_ver_count);
        cudaFree(d_insert_count);
        cudaFree(d_goals);
        cudaFree(d_tail);
        cudaFree(d_tail_count);
        cudaFree(d_div_queries);
        cudaFree(d_rem_tight);
        cudaFree(d_rem_tight_cnt);
        cudaFree(d_rem_wide);
        cudaFree(d_rem_wide_cnt);
        cudaFree(d_quot_tight);
        cudaFree(d_quot_tight_cnt);
        cudaFree(d_quot_wide);
        cudaFree(d_quot_wide_cnt);
        cudaFree(d_dirichlet_M);
        cudaFree(d_raw_joint);
        cudaFree(d_raw_joint_cnt);
        cudaFree(d_ver_joint);
        cudaFree(d_ver_joint_cnt);
    }

    float elapsed_ms() {
        CUDA_CHECK(cudaEventSynchronize(ev1));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
        return ms;
    }

    // Flush raw hits through GPU witness verifier and append verified hits to out_hits.
    void flush_verify_hits(
        std::vector<VerifiedGpuHit>& out_hits,
        uint32_t& raw_accum,
        double& witness_ms_accum) {
        uint32_t n_raw = 0;
        CUDA_CHECK(cudaMemcpyAsync(&n_raw, d_raw_count, sizeof(uint32_t),
                                   cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        if (n_raw == 0) return;
        raw_accum += n_raw;
        uint32_t clamped_raw = (n_raw > kMaxRawHits) ? kMaxRawHits : n_raw;

        CUDA_CHECK(cudaEventRecord(ev0, stream));
        CUDA_CHECK(cudaMemsetAsync(d_ver_count, 0, sizeof(uint32_t), stream));
        verify_raw_hits_kernel<<<clamped_raw, 128, 0, stream>>>(
            d_raw_hits,
            clamped_raw,
            d_K,
            d_K_div,
            static_cast<int>(h_K.size()),
            d_htK_keys,
            d_htK_vals,
            d_htS1_keys,
            d_htS1_vals,
            htS1_mask,
            value_limit,
            d_ver_hits,
            d_ver_count);
        CUDA_CHECK(cudaMemsetAsync(d_raw_count, 0, sizeof(uint32_t), stream));
        CUDA_CHECK(cudaEventRecord(ev1, stream));

        uint32_t n_ver = 0;
        CUDA_CHECK(cudaMemcpyAsync(&n_ver, d_ver_count, sizeof(uint32_t),
                                   cudaMemcpyDeviceToHost, stream));
        witness_ms_accum += static_cast<double>(elapsed_ms());

        if (n_ver > 0) {
            uint32_t clamped_ver = (n_ver > kMaxVerifiedHits) ? kMaxVerifiedHits : n_ver;
            size_t old_sz = out_hits.size();
            out_hits.resize(old_sz + clamped_ver);
            CUDA_CHECK(cudaMemcpyAsync(
                out_hits.data() + old_sz,
                d_ver_hits,
                clamped_ver * sizeof(VerifiedGpuHit),
                cudaMemcpyDeviceToHost,
                stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
        }
    }
};

// ============================================================================
// Public GpuD2Oracle Methods
// ============================================================================

GpuD2Oracle::GpuD2Oracle(const GpuOracleConfig& cfg) : impl_(new Impl(cfg)) {}

GpuD2Oracle::~GpuD2Oracle() {
    delete impl_;
}

GpuDeviceInfo GpuD2Oracle::device_info() const {
    return impl_->dev_info;
}

const GpuOracleConfig& GpuD2Oracle::config() const {
    return impl_->cfg;
}

void GpuD2Oracle::build_d2_launch(
    const std::vector<uint64_t>& K_sorted,
    const std::vector<S1Entry>& S1_sorted,
    uint64_t value_limit) {
    CUDA_CHECK(cudaSetDevice(impl_->cfg.gpu_id));

    const int nK = std::min<int>(static_cast<int>(K_sorted.size()), kMaxK);
    const int nS1 = std::min<int>(static_cast<int>(S1_sorted.size()), kMaxS1);
    impl_->pending_build_nK = nK;
    impl_->pending_build_nS1 = nS1;
    impl_->pending_build = true;
    impl_->value_limit = value_limit;

    // 1. Start async Bloom memset immediately while host prepares hash tables
    CUDA_CHECK(cudaEventRecord(impl_->ev_m0, impl_->stream));
    CUDA_CHECK(cudaMemsetAsync(impl_->d_ovf_count, 0, sizeof(uint32_t), impl_->stream));
    CUDA_CHECK(cudaMemsetAsync(impl_->d_insert_count, 0, sizeof(unsigned long long), impl_->stream));
    CUDA_CHECK(cudaMemsetAsync(impl_->d_bucket_counts, 0, impl_->n_buckets * sizeof(uint32_t), impl_->stream));
    CUDA_CHECK(cudaEventRecord(impl_->ev_m1, impl_->stream));

    // Prepare host mirrors & open-addressed hash tables in parallel with GPU memset
    impl_->h_K.assign(K_sorted.begin(), K_sorted.begin() + nK);
    impl_->h_K_div.resize(nK);
    impl_->h_htK_keys.assign(kHtKSize, 0ULL);
    impl_->h_htK_vals.assign(kHtKSize, -1);
    for (int i = 0; i < nK; ++i) {
        uint64_t k = impl_->h_K[i];
        impl_->h_K_div[i] = make_fast_div64(k, value_limit);
        uint32_t idx = static_cast<uint32_t>(sm64(k)) & kHtKMask;
        while (impl_->h_htK_keys[idx] != 0ULL && impl_->h_htK_keys[idx] != k) {
            idx = (idx + 1U) & kHtKMask;
        }
        impl_->h_htK_keys[idx] = k;
        impl_->h_htK_vals[idx] = i;
    }

    // Choose power-of-2 HT_S1 size >= 3 * nS1 (minimum 4096, max 1M)
    uint32_t s1_cap = 4096U;
    while (s1_cap < static_cast<uint32_t>(nS1) * 3U && s1_cap < (1U << 20)) {
        s1_cap <<= 1;
    }
    impl_->htS1_cap = s1_cap;
    impl_->htS1_mask = s1_cap - 1U;

    // Clear d_htS1_keys asynchronously on GPU while host extracts S1 values into pinned staging!
    CUDA_CHECK(cudaMemsetAsync(impl_->d_htS1_keys, 0, s1_cap * sizeof(uint64_t), impl_->stream));

    impl_->h_S1.resize(nS1);
    for (int i = 0; i < nS1; ++i) {
        uint64_t s = S1_sorted[i].val;
        impl_->h_S1[i] = s;
        impl_->p_S1[i] = s;
    }

    // Select high-leverage subset S1_d2 of size <= max_d2_pairs / nK for fast D2 Bloom build,
    // while keeping FULL S1_sorted on GPU for 3B, 4A, 6A (S1*S1), HT_S1, and D3-B!
    const int max_d2_s1 = (nK > 0)
        ? std::min<int>(nS1, std::max<int>(4096, static_cast<int>(impl_->cfg.max_d2_pairs / static_cast<uint64_t>(nK))))
        : nS1;
    impl_->h_S1_d2_idx.clear();
    if (nS1 <= max_d2_s1) {
        impl_->h_S1_d2_idx.resize(nS1);
        for (int i = 0; i < nS1; ++i) impl_->h_S1_d2_idx[i] = static_cast<uint32_t>(i);
    } else {
        std::vector<uint32_t> small_idx;
        std::vector<uint32_t> muldiv_idx;
        std::vector<uint32_t> rest_idx;
        small_idx.reserve(max_d2_s1);
        muldiv_idx.reserve(nS1);
        rest_idx.reserve(nS1);
        for (int i = 0; i < nS1; ++i) {
            const auto& e = S1_sorted[i];
            if (e.val <= 1000000ULL) small_idx.push_back(static_cast<uint32_t>(i));
            else if (e.op == OP_MUL || e.op == OP_DIV) muldiv_idx.push_back(static_cast<uint32_t>(i));
            else rest_idx.push_back(static_cast<uint32_t>(i));
        }
        impl_->h_S1_d2_idx.reserve(max_d2_s1);
        auto push_strided = [&](const std::vector<uint32_t>& src, int quota) {
            if (quota <= 0 || src.empty()) return;
            if (static_cast<int>(src.size()) <= quota) {
                impl_->h_S1_d2_idx.insert(impl_->h_S1_d2_idx.end(), src.begin(), src.end());
            } else {
                double step = static_cast<double>(src.size()) / static_cast<double>(quota);
                for (int q = 0; q < quota; ++q) {
                    size_t idx = static_cast<size_t>(q * step);
                    if (idx >= src.size()) idx = src.size() - 1;
                    impl_->h_S1_d2_idx.push_back(src[idx]);
                }
            }
        };
        int small_q = std::min<int>(static_cast<int>(small_idx.size()), max_d2_s1 / 3);
        push_strided(small_idx, small_q);
        int rem1 = max_d2_s1 - static_cast<int>(impl_->h_S1_d2_idx.size());
        int mul_q = std::min<int>(static_cast<int>(muldiv_idx.size()), (rest_idx.empty() ? rem1 : (rem1 * 3) / 4));
        push_strided(muldiv_idx, mul_q);
        int rem2 = max_d2_s1 - static_cast<int>(impl_->h_S1_d2_idx.size());
        push_strided(rest_idx, rem2);
        std::sort(impl_->h_S1_d2_idx.begin(), impl_->h_S1_d2_idx.end());
        impl_->h_S1_d2_idx.erase(
            std::unique(impl_->h_S1_d2_idx.begin(), impl_->h_S1_d2_idx.end()),
            impl_->h_S1_d2_idx.end());
    }
    const int nS1_d2 = static_cast<int>(impl_->h_S1_d2_idx.size());
    impl_->nS1_d2 = nS1_d2;

    // 2. Upload minimal tables H2D (only d_S1 + d_S1_d2_idx via pinned DMA; build S1_f/S1_div/htS1 on GPU!)
    if (nS1_d2 > 0) {
        std::memcpy(impl_->p_S1_d2_idx, impl_->h_S1_d2_idx.data(), nS1_d2 * sizeof(uint32_t));
    }
    CUDA_CHECK(cudaEventRecord(impl_->ev_h0, impl_->stream));
    if (nK > 0) {
        CUDA_CHECK(cudaMemcpyAsync(impl_->d_K, impl_->h_K.data(),
                                   nK * sizeof(uint64_t), cudaMemcpyHostToDevice, impl_->stream));
        CUDA_CHECK(cudaMemcpyAsync(impl_->d_K_div, impl_->h_K_div.data(),
                                   nK * sizeof(FastDiv64), cudaMemcpyHostToDevice, impl_->stream));
    }
    if (nS1 > 0) {
        CUDA_CHECK(cudaMemcpyAsync(impl_->d_S1, impl_->p_S1,
                                   nS1 * sizeof(uint64_t), cudaMemcpyHostToDevice, impl_->stream));
    }
    if (nS1_d2 > 0) {
        CUDA_CHECK(cudaMemcpyAsync(impl_->d_S1_d2_idx, impl_->p_S1_d2_idx,
                                   nS1_d2 * sizeof(uint32_t), cudaMemcpyHostToDevice, impl_->stream));
    }
    CUDA_CHECK(cudaMemcpyAsync(impl_->d_htK_keys, impl_->h_htK_keys.data(),
                               kHtKSize * sizeof(uint64_t), cudaMemcpyHostToDevice, impl_->stream));
    CUDA_CHECK(cudaMemcpyAsync(impl_->d_htK_vals, impl_->h_htK_vals.data(),
                               kHtKSize * sizeof(int32_t), cudaMemcpyHostToDevice, impl_->stream));
    CUDA_CHECK(cudaEventRecord(impl_->ev_h1, impl_->stream));

    // 3. Build S1 hash table + FastDiv64 + D2 Bloom filter directly on GPU (async! CPU free to factor!)
    CUDA_CHECK(cudaEventRecord(impl_->ev_b0, impl_->stream));
    if (nS1 > 0) {
        int s1_tbl_blocks = std::max(1, std::min(impl_->dev_info.sm_count * 16, (nS1 + 255) / 256));
        build_s1_tables_kernel<<<s1_tbl_blocks, 256, 0, impl_->stream>>>(
            impl_->d_S1, nS1, value_limit,
            impl_->d_S1_f, impl_->d_S1_div,
            impl_->d_htS1_keys, impl_->d_htS1_vals, impl_->htS1_mask);
    }
    // Staging sized from the exact key bound (K, 3 per S1, 4 per D2 pair); per-bucket slots get
    // uniform-hash slack and the overflow list holds the full bound, so no key can be dropped.
    const uint64_t max_keys = static_cast<uint64_t>(nK) + 3ULL * static_cast<uint64_t>(nS1) +
                              4ULL * static_cast<uint64_t>(nS1_d2) * static_cast<uint64_t>(nK);
    const uint32_t cap = stage_slots(max_keys, impl_->n_buckets);
    const size_t need = static_cast<size_t>(cap) * impl_->n_buckets + max_keys;
    if (need > impl_->stage_keys_cap) {
        CUDA_CHECK(cudaStreamSynchronize(impl_->stream));
        CUDA_CHECK(cudaFree(impl_->d_stage_keys));
        CUDA_CHECK(cudaMalloc(&impl_->d_stage_keys, need * sizeof(uint64_t)));
        impl_->stage_keys_cap = need;
    }
    const BloomStage stage{impl_->d_stage_keys, impl_->d_bucket_counts, cap,
                           impl_->d_stage_keys + static_cast<size_t>(cap) * impl_->n_buckets, impl_->d_ovf_count};
    int seed_blocks = std::max(1, std::min(512, (std::max(nK, nS1) + 255) / 256));
    build_d2_seed_ks1_kernel<<<seed_blocks, 256, 0, impl_->stream>>>(
        impl_->d_K, nK, impl_->d_S1, nS1, value_limit, impl_->half_words, stage);

    if (nK > 0 && nS1_d2 > 0) {
        int main_blocks = std::max(1, std::min(impl_->dev_info.sm_count * 16, (nS1_d2 + 7) / 8));
        build_d2_main_kernel<<<main_blocks, 256, 0, impl_->stream>>>(
            impl_->d_K, impl_->d_K_div, nK,
            impl_->d_S1, impl_->d_S1_div,
            impl_->d_S1_d2_idx, nS1_d2,
            value_limit,
            impl_->half_words,
            stage,
            impl_->d_insert_count);
    }
    bloom_apply_staged_kernel<<<impl_->n_buckets, kBloomApplyThreads, 0, impl_->stream>>>(
        stage, impl_->d_bloom0, impl_->d_bloom1, impl_->half_words);
    bloom_apply_overflow_kernel<<<impl_->dev_info.sm_count * 4, 256, 0, impl_->stream>>>(
        stage, impl_->d_bloom0, impl_->d_bloom1, impl_->half_words);
    CUDA_CHECK(cudaEventRecord(impl_->ev_b1, impl_->stream));
}

GpuBuildStats GpuD2Oracle::build_d2_finish() {
    CUDA_CHECK(cudaSetDevice(impl_->cfg.gpu_id));
    GpuBuildStats st{};
    if (!impl_->pending_build) return st;
    impl_->pending_build = false;
    st.n_k = impl_->pending_build_nK;
    st.n_s1 = impl_->pending_build_nS1;

    CUDA_CHECK(cudaEventSynchronize(impl_->ev_b1));
    float m_ms = 0.0f, h_ms = 0.0f, b_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&m_ms, impl_->ev_m0, impl_->ev_m1));
    CUDA_CHECK(cudaEventElapsedTime(&h_ms, impl_->ev_h0, impl_->ev_h1));
    CUDA_CHECK(cudaEventElapsedTime(&b_ms, impl_->ev_b0, impl_->ev_b1));
    st.memset_ms = static_cast<double>(m_ms);
    st.h2d_ms = static_cast<double>(h_ms);
    st.build_kernel_ms = static_cast<double>(b_ms);

    unsigned long long cnt = 0;
    CUDA_CHECK(cudaMemcpy(&cnt, impl_->d_insert_count, sizeof(unsigned long long),
                          cudaMemcpyDeviceToHost));
    st.d2_ops_inserted = static_cast<uint64_t>(cnt) + static_cast<uint64_t>(st.n_k + st.n_s1);
    st.total_build_ms = st.memset_ms + st.h2d_ms + st.build_kernel_ms;
    return st;
}

GpuBuildStats GpuD2Oracle::build_d2(
    const std::vector<uint64_t>& K_sorted,
    const std::vector<S1Entry>& S1_sorted,
    uint64_t value_limit) {
    build_d2_launch(K_sorted, S1_sorted, value_limit);
    return build_d2_finish();
}

GpuQueryStats GpuD2Oracle::query_divisor_pairs(
    const std::vector<DivisorPairQuery>& divisor_pairs,
    std::vector<VerifiedGpuHit>& out_hits) {
    CUDA_CHECK(cudaSetDevice(impl_->cfg.gpu_id));
    out_hits.clear();
    GpuQueryStats st{};
    if (divisor_pairs.empty() || impl_->h_K.empty() || impl_->h_S1.empty()) return st;

    CUDA_CHECK(cudaMemsetAsync(impl_->d_raw_count, 0, sizeof(uint32_t), impl_->stream));
    CUDA_CHECK(cudaEventRecord(impl_->ev0, impl_->stream));
    size_t nq = divisor_pairs.size();
    if (nq > impl_->div_queries_cap) {
        cudaFree(impl_->d_div_queries);
        impl_->div_queries_cap = nq;
        CUDA_CHECK(cudaMalloc(&impl_->d_div_queries, nq * sizeof(DivisorPairQuery)));
    }
    CUDA_CHECK(cudaMemcpyAsync(
        impl_->d_div_queries,
        divisor_pairs.data(),
        nq * sizeof(DivisorPairQuery),
        cudaMemcpyHostToDevice,
        impl_->stream));
    int qblocks = static_cast<int>((nq + 255) / 256);
    query_divisor_pairs_kernel<<<qblocks, 256, 0, impl_->stream>>>(
        impl_->d_div_queries,
        static_cast<int>(nq),
        impl_->d_bloom0, impl_->d_bloom1, impl_->half_words,
        impl_->d_raw_hits, impl_->d_raw_count);
    CUDA_CHECK(cudaEventRecord(impl_->ev1, impl_->stream));
    st.q6d_ms = static_cast<double>(impl_->elapsed_ms());
    impl_->flush_verify_hits(out_hits, st.raw_bloom_hits, st.witness_ms);
    st.verified_hits = static_cast<uint32_t>(out_hits.size());
    st.total_query_ms = st.q6d_ms + st.witness_ms;
    return st;
}

std::vector<uint8_t> GpuD2Oracle::batch_bloom_probe(const std::vector<uint64_t>& vals) {
    CUDA_CHECK(cudaSetDevice(impl_->cfg.gpu_id));
    int n = static_cast<int>(vals.size());
    std::vector<uint8_t> out(n, 0);
    if (n == 0) return out;

    uint64_t* d_in = nullptr;
    uint8_t* d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_in, n * sizeof(uint64_t)));
    CUDA_CHECK(cudaMalloc(&d_out, n * sizeof(uint8_t)));
    CUDA_CHECK(cudaMemcpy(d_in, vals.data(), n * sizeof(uint64_t), cudaMemcpyHostToDevice));
    int blocks = (n + 255) / 256;
    batch_bloom_probe_kernel<<<blocks, 256, 0, impl_->stream>>>(
        d_in, n, impl_->d_bloom0, impl_->d_bloom1, impl_->half_words, d_out);
    CUDA_CHECK(cudaMemcpyAsync(out.data(), d_out, n * sizeof(uint8_t),
                               cudaMemcpyDeviceToHost, impl_->stream));
    CUDA_CHECK(cudaStreamSynchronize(impl_->stream));
    cudaFree(d_in);
    cudaFree(d_out);
    return out;
}

std::vector<D2Witness> GpuD2Oracle::batch_recover_witnesses(const std::vector<uint64_t>& vals) {
    CUDA_CHECK(cudaSetDevice(impl_->cfg.gpu_id));
    int n = static_cast<int>(vals.size());
    std::vector<D2Witness> out(n);
    if (n == 0) return out;

    uint64_t* d_in = nullptr;
    D2Witness* d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_in, n * sizeof(uint64_t)));
    CUDA_CHECK(cudaMalloc(&d_out, n * sizeof(D2Witness)));
    CUDA_CHECK(cudaMemcpy(d_in, vals.data(), n * sizeof(uint64_t), cudaMemcpyHostToDevice));

    batch_recover_witnesses_kernel<<<n, 128, 0, impl_->stream>>>(
        d_in, n,
        impl_->d_K, impl_->d_K_div, static_cast<int>(impl_->h_K.size()),
        impl_->d_htK_keys, impl_->d_htK_vals,
        impl_->d_htS1_keys, impl_->d_htS1_vals, impl_->htS1_mask,
        impl_->value_limit,
        d_out);
    CUDA_CHECK(cudaMemcpyAsync(out.data(), d_out, n * sizeof(D2Witness),
                               cudaMemcpyDeviceToHost, impl_->stream));
    CUDA_CHECK(cudaStreamSynchronize(impl_->stream));
    cudaFree(d_in);
    cudaFree(d_out);
    return out;
}

GpuQueryStats GpuD2Oracle::query_target(
    uint64_t X,
    int max_ops,
    bool want_deep_even_if_hit,
    const std::vector<DivisorPairQuery>& divisor_pairs,
    std::vector<VerifiedGpuHit>& out_hits,
    bool collect_small_rems) {
    CUDA_CHECK(cudaSetDevice(impl_->cfg.gpu_id));
    out_hits.clear();
    GpuQueryStats st{};
    const int nK = static_cast<int>(impl_->h_K.size());
    const int nS1 = static_cast<int>(impl_->h_S1.size());
    const int nS1_d2 = impl_->nS1_d2;
    const uint64_t L = impl_->value_limit;
    if (X == 0ULL || X > L || nK == 0 || nS1 == 0 || nS1_d2 == 0 || max_ops < 3) return st;

    CUDA_CHECK(cudaMemsetAsync(impl_->d_raw_count, 0, sizeof(uint32_t), impl_->stream));
    if (collect_small_rems) {
        CUDA_CHECK(cudaMemsetAsync(impl_->d_rem_tight_cnt, 0, sizeof(uint32_t), impl_->stream));
        CUDA_CHECK(cudaMemsetAsync(impl_->d_rem_wide_cnt, 0, sizeof(uint32_t), impl_->stream));
    }
    const uint64_t rem_tight_thresh = std::max<uint64_t>(X >> 24, 1ULL << 26);
    const uint64_t rem_wide_thresh = std::max<uint64_t>(X >> 17, 1ULL << 32);
    const FastDiv64 fd_X = make_fast_div64(X, L);
    const uint64_t X_mul_lim = L / X;

    // Build 1-step inverse goals Y = X inv k (used by 4B, 4C, 5A, and 6C!)
    std::vector<GoalSpec> goals_k;
    goals_k.reserve(nK * 4 + 1);
    goals_k.push_back(GoalSpec{X, 0U, GOAL_DIRECT, {0, 0, 0}});
    for (int j = 0; j < nK; ++j) {
        uint64_t k = impl_->h_K[j];
        if (X <= L - k) {
            goals_k.push_back(GoalSpec{X + k, static_cast<uint32_t>(j), GOAL_X_ADD_K, {0, 0, 0}});
        }
        if (X > k) {
            goals_k.push_back(GoalSpec{X - k, static_cast<uint32_t>(j), GOAL_X_SUB_K, {0, 0, 0}});
        } else if (k > X) {
            goals_k.push_back(GoalSpec{k - X, static_cast<uint32_t>(j), GOAL_K_SUB_X, {0, 0, 0}});
        }
        if (k >= 2ULL && k <= X_mul_lim) {
            goals_k.push_back(GoalSpec{X * k, static_cast<uint32_t>(j), GOAL_X_MUL_K, {0, 0, 0}});
        }
        if (k >= 2ULL && (X % k) == 0ULL) {
            goals_k.push_back(GoalSpec{X / k, static_cast<uint32_t>(j), GOAL_X_DIV_K, {0, 0, 0}});
        }
    }

    auto upload_goals = [&](const std::vector<GoalSpec>& gs, int limit_n) -> int {
        int cnt = std::min<int>(static_cast<int>(gs.size()), std::min(limit_n, kMaxGoalsConst));
        if (cnt > 0) {
            CUDA_CHECK(cudaMemcpyAsync(impl_->d_goals, gs.data(),
                                       cnt * sizeof(GoalSpec), cudaMemcpyHostToDevice, impl_->stream));
        }
        return cnt;
    };

    const int s1_blocks = std::max(1, std::min(impl_->dev_info.sm_count * 12, (nS1 + 255) / 256));
    const int s1_d2_blocks = std::max(1, std::min(impl_->dev_info.sm_count * 12, (nS1_d2 + 255) / 256));
    const int d2_blocks = std::max(1, std::min(impl_->dev_info.sm_count * 16, (nS1_d2 + 7) / 8));

    // ------------------------------------------------------------------
    // Tier 3 & Tier 4 (exhaustive <= 4-op trees, ~0.5-1 ms total!)
    // ------------------------------------------------------------------
    {
        CUDA_CHECK(cudaEventRecord(impl_->ev0, impl_->stream));
        int ng_34 = (max_ops >= 4) ? upload_goals(goals_k, kMaxGoalsConst) : upload_goals(goals_k, 1);
        query_3a_4b_kernel<<<ng_34, 128, 0, impl_->stream>>>(
            X, impl_->d_goals, ng_34,
            impl_->d_K, impl_->d_K_div, nK, L,
            impl_->d_bloom0, impl_->d_bloom1, impl_->half_words,
            impl_->d_raw_hits, impl_->d_raw_count);
        query_3b_4a_kernel<<<s1_blocks, 256, 0, impl_->stream>>>(
            X, fd_X, X_mul_lim, max_ops,
            impl_->d_S1, impl_->d_S1_div, nS1, L,
            impl_->d_htS1_keys, impl_->d_htS1_vals, impl_->htS1_mask,
            impl_->d_bloom0, impl_->d_bloom1, impl_->half_words,
            impl_->d_raw_hits, impl_->d_raw_count);
        CUDA_CHECK(cudaEventRecord(impl_->ev1, impl_->stream));
        st.q3_ms = static_cast<double>(impl_->elapsed_ms());

        if (max_ops >= 4 && goals_k.size() > 1) {
            CUDA_CHECK(cudaEventRecord(impl_->ev0, impl_->stream));
            std::vector<GoalSpec> goals_no_direct(goals_k.begin() + 1, goals_k.end());
            int ng_4c = upload_goals(goals_no_direct, kMaxGoalsConst);
            query_4c_kernel<<<s1_d2_blocks, 256, 0, impl_->stream>>>(
                impl_->d_goals, ng_4c,
                impl_->d_S1, impl_->d_S1_div, impl_->d_S1_d2_idx, nS1_d2, L,
                impl_->d_htS1_keys, impl_->d_htS1_vals, impl_->htS1_mask,
                impl_->d_raw_hits, impl_->d_raw_count);
            CUDA_CHECK(cudaEventRecord(impl_->ev1, impl_->stream));
            st.q4_ms = static_cast<double>(impl_->elapsed_ms());
        }

        impl_->flush_verify_hits(out_hits, st.raw_bloom_hits, st.witness_ms);

        // If we already found a <=3-op hit (or <=4-op hit when budget is 4 or early-exit desired)
        if (!want_deep_even_if_hit && !out_hits.empty()) {
            bool have_3op = false;
            for (const auto& h : out_hits) {
                if (h.form == FORM_3_D2_K || h.form == FORM_3_S1_S1) have_3op = true;
            }
            if (have_3op || max_ops <= 4) {
                st.verified_hits = static_cast<uint32_t>(out_hits.size());
                st.total_query_ms = st.q3_ms + st.q4_ms + st.witness_ms;
                return st;
            }
        }
    }

    // ------------------------------------------------------------------
    // Tier 5 (5-op: 5A (d op s) op k, 5B D2 +- / D2, 5C factored D2 * D2)
    // ------------------------------------------------------------------
    if (max_ops >= 5) {
        CUDA_CHECK(cudaEventRecord(impl_->ev0, impl_->stream));

        // 5B: Core D2 +- D2 and exact D2 / D2
        query_5b_d2_d2_kernel<<<d2_blocks, 256, 0, impl_->stream>>>(
            X, fd_X, X_mul_lim,
            impl_->d_K, impl_->d_K_div, nK,
            impl_->d_S1, impl_->d_S1_div, impl_->d_S1_d2_idx, nS1_d2, L,
            impl_->d_bloom0, impl_->d_bloom1, impl_->half_words,
            impl_->d_raw_hits, impl_->d_raw_count);

        // 5A: (d op s) op k (bounded goal count so latency stays ~1-3 ms)
        if (impl_->cfg.enable_5a && goals_k.size() > 1) {
            std::vector<GoalSpec> goals_5a(goals_k.begin() + 1, goals_k.end());
            std::sort(goals_5a.begin(), goals_5a.end(), [](const GoalSpec& a, const GoalSpec& b) {
                bool pa = (a.kind == GOAL_X_MUL_K || a.kind == GOAL_X_DIV_K);
                bool pb = (b.kind == GOAL_X_MUL_K || b.kind == GOAL_X_DIV_K);
                if (pa != pb) return pa;
                return a.y_val < b.y_val;
            });
            int max_5a_goals = std::max(24, std::min<int>(160, static_cast<int>(12000000ULL / std::max(1, nS1_d2 * 3))));
            int ng_5a = upload_goals(goals_5a, max_5a_goals);
            query_5a_kernel<<<s1_d2_blocks, 256, 0, impl_->stream>>>(
                impl_->d_goals, ng_5a,
                impl_->d_S1, impl_->d_S1_div, impl_->d_S1_d2_idx, nS1_d2, L,
                impl_->d_bloom0, impl_->d_bloom1, impl_->half_words,
                impl_->d_raw_hits, impl_->d_raw_count);
        }

        CUDA_CHECK(cudaEventRecord(impl_->ev1, impl_->stream));
        st.q5_ms = static_cast<double>(impl_->elapsed_ms());

        // 5C & 6D: GPU Shifted Pollard-Rho divisor pairs against 20M+ GPU D2 table (~0.1ms!)
        if (impl_->cfg.enable_6d && !divisor_pairs.empty()) {
            CUDA_CHECK(cudaEventRecord(impl_->ev0, impl_->stream));
            size_t nq = divisor_pairs.size();
            if (nq > impl_->div_queries_cap) {
                cudaFree(impl_->d_div_queries);
                impl_->div_queries_cap = nq;
                CUDA_CHECK(cudaMalloc(&impl_->d_div_queries, nq * sizeof(DivisorPairQuery)));
            }
            CUDA_CHECK(cudaMemcpyAsync(
                impl_->d_div_queries,
                divisor_pairs.data(),
                nq * sizeof(DivisorPairQuery),
                cudaMemcpyHostToDevice,
                impl_->stream));
            int qblocks = static_cast<int>((nq + 255) / 256);
            query_divisor_pairs_kernel<<<qblocks, 256, 0, impl_->stream>>>(
                impl_->d_div_queries,
                static_cast<int>(nq),
                impl_->d_bloom0, impl_->d_bloom1, impl_->half_words,
                impl_->d_raw_hits, impl_->d_raw_count);
            CUDA_CHECK(cudaEventRecord(impl_->ev1, impl_->stream));
            st.q6d_ms = static_cast<double>(impl_->elapsed_ms());
        }

        impl_->flush_verify_hits(out_hits, st.raw_bloom_hits, st.witness_ms);

        // Also run 6A right here on FULL S1_sorted! Catches 4/5/6-op S1*S1 +- D2 AND collects tiny remainders!
        if (impl_->cfg.enable_6a && (want_deep_even_if_hit || out_hits.empty() || max_ops >= 6)) {
            CUDA_CHECK(cudaEventRecord(impl_->ev0, impl_->stream));
            uint64_t sqrt_L = isqrt64(L);
            auto it_sq = std::upper_bound(impl_->h_S1.begin(), impl_->h_S1.end(), sqrt_L);
            int n_sqrt = std::max<int>(1, static_cast<int>(it_sq - impl_->h_S1.begin()));
            int half_w = std::max(10, std::min(impl_->cfg.s1s1_window, static_cast<int>(1200000 / n_sqrt)));
            query_6a_s1s1_d2_kernel<<<s1_blocks, 256, 0, impl_->stream>>>(
                X, sqrt_L, half_w,
                impl_->d_S1, nS1, L,
                impl_->d_bloom0, impl_->d_bloom1, impl_->half_words,
                impl_->d_raw_hits, impl_->d_raw_count,
                collect_small_rems, rem_tight_thresh, rem_wide_thresh,
                impl_->d_rem_tight, impl_->d_rem_tight_cnt,
                impl_->d_rem_wide, impl_->d_rem_wide_cnt);
            CUDA_CHECK(cudaEventRecord(impl_->ev1, impl_->stream));
            st.q6a_ms = static_cast<double>(impl_->elapsed_ms());
            impl_->flush_verify_hits(out_hits, st.raw_bloom_hits, st.witness_ms);
        }

        if (!want_deep_even_if_hit && !out_hits.empty() && max_ops <= 5) {
            st.verified_hits = static_cast<uint32_t>(out_hits.size());
            st.total_query_ms = st.q3_ms + st.q4_ms + st.q5_ms + st.q6a_ms + st.witness_ms;
            return st;
        }
    }

    // ------------------------------------------------------------------
    // Tier 6 (6-op: 6B D2*k +- D2, 6C |X+-k|=d1+-d2 & exact div X*k=d1+-d2)
    // ------------------------------------------------------------------
    if (max_ops >= 6 && (want_deep_even_if_hit || out_hits.empty())) {
        // 6B: D2 * k +- D2 (bracketing K neighbors + collects tiny remainders!)
        if (impl_->cfg.enable_6b) {
            CUDA_CHECK(cudaEventRecord(impl_->ev0, impl_->stream));
            query_6b_d2k_d2_kernel<<<d2_blocks, 256, 0, impl_->stream>>>(
                X, std::max(1, impl_->cfg.d2k_neighbors / 2),
                impl_->d_K, impl_->d_K_div, nK,
                impl_->d_S1, impl_->d_S1_div, impl_->d_S1_d2_idx, nS1_d2, L,
                impl_->d_bloom0, impl_->d_bloom1, impl_->half_words,
                impl_->d_raw_hits, impl_->d_raw_count,
                collect_small_rems, rem_tight_thresh, rem_wide_thresh,
                impl_->d_rem_tight, impl_->d_rem_tight_cnt,
                impl_->d_rem_wide, impl_->d_rem_wide_cnt);
            CUDA_CHECK(cudaEventRecord(impl_->ev1, impl_->stream));
            st.q6b_ms = static_cast<double>(impl_->elapsed_ms());
            impl_->flush_verify_hits(out_hits, st.raw_bloom_hits, st.witness_ms);
        }

        // 6C: |X +- k| = d1 +- d2, X * k = d1 +- d2 (exact div), X / k = d1 +- d2
        if (impl_->cfg.enable_6c && goals_k.size() > 1 && (want_deep_even_if_hit || out_hits.empty())) {
            CUDA_CHECK(cudaEventRecord(impl_->ev0, impl_->stream));
            std::vector<GoalSpec> goals_near;
            std::vector<GoalSpec> goals_big;
            const uint64_t half_X = X >> 1;

            for (size_t idx = 1; idx < goals_k.size(); ++idx) {
                const auto& g = goals_k[idx];
                if (g.y_val < half_X) {
                    goals_near.push_back(g);
                } else {
                    goals_big.push_back(g);
                }
            }

            // Sort near goals smallest first (easiest to hit in D2+-D2!)
            std::sort(goals_near.begin(), goals_near.end(), [](const GoalSpec& a, const GoalSpec& b) {
                return a.y_val < b.y_val;
            });
            if (static_cast<int>(goals_near.size()) > impl_->cfg.max_near_goals) {
                goals_near.resize(impl_->cfg.max_near_goals);
            }

            // 6C-Part 1: Near goals batched scan
            if (!goals_near.empty()) {
                int ng_near = upload_goals(goals_near, 64);
                uint64_t min_half = goals_near.front().y_val >> 1;
                query_batched_goals_d2_kernel<<<d2_blocks, 256, 0, impl_->stream>>>(
                    impl_->d_goals, ng_near, min_half,
                    impl_->d_K, impl_->d_K_div, nK,
                    impl_->d_S1, impl_->d_S1_div, impl_->d_S1_d2_idx, nS1_d2, L,
                    impl_->d_bloom0, impl_->d_bloom1, impl_->half_words,
                    impl_->d_raw_hits, impl_->d_raw_count);
            }

            // 6C-Part 2: Big goals exact tail-compacted scan (d1 >= min_big_Y / 2)
            if (!goals_big.empty()) {
                // Prioritize exact division (GOAL_X_MUL_K), then smallest k shifts
                std::sort(goals_big.begin(), goals_big.end(), [](const GoalSpec& a, const GoalSpec& b) {
                    bool pa = (a.kind == GOAL_X_MUL_K);
                    bool pb = (b.kind == GOAL_X_MUL_K);
                    if (pa != pb) return pa;
                    return a.y_val < b.y_val;
                });
                if (static_cast<int>(goals_big.size()) > impl_->cfg.max_big_goals) {
                    goals_big.resize(impl_->cfg.max_big_goals);
                }
                uint64_t min_big_Y = goals_big[0].y_val;
                for (const auto& g : goals_big) {
                    if (g.y_val < min_big_Y) min_big_Y = g.y_val;
                }
                uint64_t thresh = min_big_Y >> 1;

                CUDA_CHECK(cudaMemsetAsync(impl_->d_tail_count, 0, sizeof(uint32_t), impl_->stream));
                collect_tail_d1_kernel<<<s1_d2_blocks, 256, 0, impl_->stream>>>(
                    thresh,
                    impl_->d_K, impl_->d_K_div, nK,
                    impl_->d_S1, impl_->d_S1_div, impl_->d_S1_d2_idx, nS1_d2, L,
                    impl_->d_tail, impl_->d_tail_count);

                uint32_t n_tail_raw = 0;
                CUDA_CHECK(cudaMemcpyAsync(&n_tail_raw, impl_->d_tail_count, sizeof(uint32_t),
                                           cudaMemcpyDeviceToHost, impl_->stream));
                CUDA_CHECK(cudaStreamSynchronize(impl_->stream));

                uint32_t n_tail = (n_tail_raw > kMaxTailD1) ? kMaxTailD1 : n_tail_raw;
                st.tail_d1_count = n_tail;
                if (n_tail > 0) {
                    uint64_t max_g = impl_->cfg.max_6c_probes / std::max<uint64_t>(1ULL, n_tail);
                    int ng_cap = static_cast<int>(std::max<uint64_t>(8ULL, std::min<uint64_t>(max_g, kMaxGoalsConst)));
                    int ng_big = upload_goals(goals_big, ng_cap);
                    int tail_blocks = std::max(1, std::min(impl_->dev_info.sm_count * 16, static_cast<int>((n_tail + 255) / 256)));
                    query_tail_goals_kernel<<<tail_blocks, 256, 0, impl_->stream>>>(
                        impl_->d_tail, n_tail,
                        impl_->d_goals, ng_big,
                        impl_->d_bloom0, impl_->d_bloom1, impl_->half_words,
                        impl_->d_raw_hits, impl_->d_raw_count);
                }
            }

            CUDA_CHECK(cudaEventRecord(impl_->ev1, impl_->stream));
            st.q6c_ms = static_cast<double>(impl_->elapsed_ms());
            impl_->flush_verify_hits(out_hits, st.raw_bloom_hits, st.witness_ms);
        }
    }

    // ------------------------------------------------------------------
    // Tier D3-lite (6-op D2*S1 +- S1 & 7-op D2*S1 +- D2 / S1-nudged D2+-D2)
    // ------------------------------------------------------------------
    if (impl_->cfg.enable_d3_lite && max_ops >= 6 && (want_deep_even_if_hit || out_hits.empty())) {
        CUDA_CHECK(cudaEventRecord(impl_->ev0, impl_->stream));

        // D3-B: X = (d1 * s1) +- (S1 if max_ops==6, or D2 if max_ops>=7) + ultra-tight R capture
        query_d3b_d2s1_kernel<<<d2_blocks, 256, 0, impl_->stream>>>(
            X, max_ops,
            impl_->d_K, impl_->d_K_div, nK,
            impl_->d_S1, impl_->d_S1_f, impl_->d_S1_div, nS1,
            impl_->d_S1_d2_idx, nS1_d2, L,
            impl_->d_htK_keys, impl_->d_htK_vals,
            impl_->d_htS1_keys, impl_->d_htS1_vals, impl_->htS1_mask,
            impl_->d_bloom0, impl_->d_bloom1, impl_->half_words,
            impl_->d_raw_hits, impl_->d_raw_count,
            collect_small_rems && impl_->cfg.enable_d3_rems,
            rem_tight_thresh, rem_wide_thresh,
            impl_->d_rem_tight, impl_->d_rem_tight_cnt,
            impl_->d_rem_wide, impl_->d_rem_wide_cnt);

        // D3-A: S1-nudged D2 +- D2 (for closest s in S1 around X, plus exact X/s and small X*s <= L)
        if (max_ops >= 7 && impl_->cfg.max_d3a_s1_goals > 0) {
            std::vector<GoalSpec> s1_goals;
            s1_goals.reserve(impl_->cfg.max_d3a_s1_goals * 2);

            // Closest S1 values around X -> smallest |X - s|!
            auto it = std::lower_bound(impl_->h_S1.begin(), impl_->h_S1.end(), X);
            int pos = static_cast<int>(it - impl_->h_S1.begin());
            int rad = impl_->cfg.max_d3a_s1_goals;
            int lo = std::max(0, pos - rad);
            int hi = std::min(nS1 - 1, pos + rad);
            for (int idx = lo; idx <= hi; ++idx) {
                uint64_t s = impl_->h_S1[idx];
                if (s == X) continue;
                if (s < X) {
                    s1_goals.push_back(GoalSpec{X - s, static_cast<uint32_t>(idx), GOAL_X_SUB_S1, {0, 0, 0}});
                } else {
                    s1_goals.push_back(GoalSpec{s - X, static_cast<uint32_t>(idx), GOAL_S1_SUB_X, {0, 0, 0}});
                }
            }
            // Small exact multiples X * s <= L
            for (int idx = 0; idx < nS1 && idx < 8; ++idx) {
                uint64_t s = impl_->h_S1[idx];
                if (s >= 2ULL && s <= X_mul_lim) {
                    s1_goals.push_back(GoalSpec{X * s, static_cast<uint32_t>(idx), GOAL_X_MUL_S1, {0, 0, 0}});
                }
            }
            std::sort(s1_goals.begin(), s1_goals.end(), [](const GoalSpec& a, const GoalSpec& b) {
                return a.y_val < b.y_val;
            });
            if (static_cast<int>(s1_goals.size()) > impl_->cfg.max_d3a_s1_goals) {
                s1_goals.resize(impl_->cfg.max_d3a_s1_goals);
            }
            if (!s1_goals.empty()) {
                int ng_d3 = upload_goals(s1_goals, 64);
                uint64_t min_half = s1_goals.front().y_val >> 1;
                query_batched_goals_d2_kernel<<<d2_blocks, 256, 0, impl_->stream>>>(
                    impl_->d_goals, ng_d3, min_half,
                    impl_->d_K, impl_->d_K_div, nK,
                    impl_->d_S1, impl_->d_S1_div, impl_->d_S1_d2_idx, nS1_d2, L,
                    impl_->d_bloom0, impl_->d_bloom1, impl_->half_words,
                    impl_->d_raw_hits, impl_->d_raw_count);
            }
        }

        CUDA_CHECK(cudaEventRecord(impl_->ev1, impl_->stream));
        st.qd3_ms = static_cast<double>(impl_->elapsed_ms());
        impl_->flush_verify_hits(out_hits, st.raw_bloom_hits, st.witness_ms);
    }

    // ------------------------------------------------------------------
    // Tier 7 v5: Ceiling-Safe S1 Quotient-Split & GPU D2-Quotient-Nudge
    //   X = m * d2 +- r (full K U S1) and X = d1 * d2 +- r (d1,d2 in D2)
    //   plus collects tightest ceiling-safe QuotSplitCand for 2-stage solve!
    // ------------------------------------------------------------------
    if ((impl_->cfg.enable_d2_quot_nudge || impl_->cfg.enable_quot_split) &&
        max_ops >= 6 &&
        (want_deep_even_if_hit || out_hits.empty())) {
        CUDA_CHECK(cudaEventRecord(impl_->ev0, impl_->stream));
        bool do_collect_q = collect_small_rems && impl_->cfg.enable_quot_split;
        if (do_collect_q) {
            CUDA_CHECK(cudaMemsetAsync(impl_->d_quot_tight_cnt, 0, sizeof(uint32_t), impl_->stream));
            CUDA_CHECK(cudaMemsetAsync(impl_->d_quot_wide_cnt, 0, sizeof(uint32_t), impl_->stream));
        }
        const uint64_t q_tight_thresh = std::max<uint64_t>(X >> 22, 1ULL << 36);
        const uint64_t q_wide_thresh = std::max<uint64_t>(X >> 14, 1ULL << 44);
        const uint64_t max_S1_val = (nS1 > 0) ? impl_->h_S1.back() : 0ULL;

        int m_blocks = std::max(1, std::min(impl_->dev_info.sm_count * 12, (nK + nS1 + 255) / 256));
        query_s1_quot_split_kernel<<<m_blocks, 256, 0, impl_->stream>>>(
            X, max_ops, do_collect_q, q_tight_thresh, q_wide_thresh, max_S1_val,
            impl_->d_K, nK, impl_->d_S1, nS1, L,
            impl_->d_htK_keys, impl_->d_htK_vals,
            impl_->d_htS1_keys, impl_->d_htS1_vals, impl_->htS1_mask,
            impl_->d_bloom0, impl_->d_bloom1, impl_->half_words,
            impl_->d_raw_hits, impl_->d_raw_count,
            impl_->d_quot_tight, impl_->d_quot_tight_cnt,
            impl_->d_quot_wide, impl_->d_quot_wide_cnt);
        CUDA_CHECK(cudaEventRecord(impl_->ev1, impl_->stream));
        st.q_qnudge_ms += static_cast<double>(impl_->elapsed_ms());
        impl_->flush_verify_hits(out_hits, st.raw_bloom_hits, st.witness_ms);

        if (impl_->cfg.enable_d2_quot_nudge && (want_deep_even_if_hit || out_hits.empty())) {
            CUDA_CHECK(cudaEventRecord(impl_->ev0, impl_->stream));
            query_d2_quot_nudge_kernel<<<d2_blocks, 256, 0, impl_->stream>>>(
                X, max_ops, max_S1_val,
                impl_->d_K, impl_->d_K_div, nK,
                impl_->d_S1, impl_->d_S1_div, impl_->d_S1_d2_idx, nS1_d2, L,
                impl_->d_htK_keys, impl_->d_htK_vals,
                impl_->d_htS1_keys, impl_->d_htS1_vals, impl_->htS1_mask,
                impl_->d_bloom0, impl_->d_bloom1, impl_->half_words,
                impl_->d_raw_hits, impl_->d_raw_count);
            CUDA_CHECK(cudaEventRecord(impl_->ev1, impl_->stream));
            st.q_qnudge_ms += static_cast<double>(impl_->elapsed_ms());
            impl_->flush_verify_hits(out_hits, st.raw_bloom_hits, st.witness_ms);
        }
    }

    st.verified_hits = static_cast<uint32_t>(out_hits.size());
    st.total_query_ms =
        st.q3_ms + st.q4_ms + st.q5_ms + st.q6a_ms + st.q6b_ms + st.q6c_ms + st.q6d_ms +
        st.qd3_ms + st.q_qnudge_ms + st.witness_ms;
    return st;
}

GpuQueryStats GpuD2Oracle::query_d2_quot_nudge(
    uint64_t X,
    int max_ops,
    bool collect_quot_splits,
    std::vector<VerifiedGpuHit>& out_hits) {
    CUDA_CHECK(cudaSetDevice(impl_->cfg.gpu_id));
    out_hits.clear();
    GpuQueryStats st{};
    const int nK = static_cast<int>(impl_->h_K.size());
    const int nS1 = static_cast<int>(impl_->h_S1.size());
    const int nS1_d2 = impl_->nS1_d2;
    const uint64_t L = impl_->value_limit;
    if (X < 4ULL || X > L || nK == 0 || nS1 == 0 || nS1_d2 == 0) return st;

    CUDA_CHECK(cudaMemsetAsync(impl_->d_raw_count, 0, sizeof(uint32_t), impl_->stream));
    if (collect_quot_splits) {
        CUDA_CHECK(cudaMemsetAsync(impl_->d_quot_tight_cnt, 0, sizeof(uint32_t), impl_->stream));
        CUDA_CHECK(cudaMemsetAsync(impl_->d_quot_wide_cnt, 0, sizeof(uint32_t), impl_->stream));
    }
    const uint64_t q_tight_thresh = std::max<uint64_t>(X >> 22, 1ULL << 36);
    const uint64_t q_wide_thresh = std::max<uint64_t>(X >> 14, 1ULL << 44);
    const uint64_t max_S1_val = impl_->h_S1.back();

    int m_blocks = std::max(1, std::min(impl_->dev_info.sm_count * 12, (nK + nS1 + 255) / 256));
    int d2_blocks = std::max(1, std::min(impl_->dev_info.sm_count * 16, (nS1_d2 + 7) / 8));

    CUDA_CHECK(cudaEventRecord(impl_->ev0, impl_->stream));
    query_s1_quot_split_kernel<<<m_blocks, 256, 0, impl_->stream>>>(
        X, max_ops, collect_quot_splits, q_tight_thresh, q_wide_thresh, max_S1_val,
        impl_->d_K, nK, impl_->d_S1, nS1, L,
        impl_->d_htK_keys, impl_->d_htK_vals,
        impl_->d_htS1_keys, impl_->d_htS1_vals, impl_->htS1_mask,
        impl_->d_bloom0, impl_->d_bloom1, impl_->half_words,
        impl_->d_raw_hits, impl_->d_raw_count,
        impl_->d_quot_tight, impl_->d_quot_tight_cnt,
        impl_->d_quot_wide, impl_->d_quot_wide_cnt);
    CUDA_CHECK(cudaEventRecord(impl_->ev1, impl_->stream));
    st.q_qnudge_ms += static_cast<double>(impl_->elapsed_ms());
    impl_->flush_verify_hits(out_hits, st.raw_bloom_hits, st.witness_ms);

    CUDA_CHECK(cudaEventRecord(impl_->ev0, impl_->stream));
    query_d2_quot_nudge_kernel<<<d2_blocks, 256, 0, impl_->stream>>>(
        X, max_ops, max_S1_val,
        impl_->d_K, impl_->d_K_div, nK,
        impl_->d_S1, impl_->d_S1_div, impl_->d_S1_d2_idx, nS1_d2, L,
        impl_->d_htK_keys, impl_->d_htK_vals,
        impl_->d_htS1_keys, impl_->d_htS1_vals, impl_->htS1_mask,
        impl_->d_bloom0, impl_->d_bloom1, impl_->half_words,
        impl_->d_raw_hits, impl_->d_raw_count);
    CUDA_CHECK(cudaEventRecord(impl_->ev1, impl_->stream));
    st.q_qnudge_ms += static_cast<double>(impl_->elapsed_ms());
    impl_->flush_verify_hits(out_hits, st.raw_bloom_hits, st.witness_ms);

    st.verified_hits = static_cast<uint32_t>(out_hits.size());
    st.total_query_ms = st.q_qnudge_ms + st.witness_ms;
    return st;
}

void GpuD2Oracle::get_quot_splits(std::vector<QuotSplitCand>& out, int max_return) {
    CUDA_CHECK(cudaSetDevice(impl_->cfg.gpu_id));
    out.clear();
    if (max_return <= 0) return;

    uint32_t n_tight = 0, n_wide = 0;
    CUDA_CHECK(cudaMemcpyAsync(&n_tight, impl_->d_quot_tight_cnt, sizeof(uint32_t),
                               cudaMemcpyDeviceToHost, impl_->stream));
    CUDA_CHECK(cudaMemcpyAsync(&n_wide, impl_->d_quot_wide_cnt, sizeof(uint32_t),
                               cudaMemcpyDeviceToHost, impl_->stream));
    CUDA_CHECK(cudaStreamSynchronize(impl_->stream));

    uint32_t c_tight = (n_tight > kMaxQuotCands) ? kMaxQuotCands : n_tight;
    uint32_t c_wide = (n_wide > kMaxQuotCands) ? kMaxQuotCands : n_wide;

    std::vector<QuotSplitCand> raw;
    raw.reserve(c_tight + (c_tight < static_cast<uint32_t>(max_return * 4) ? c_wide : 0U));
    if (c_tight > 0) {
        raw.resize(c_tight);
        CUDA_CHECK(cudaMemcpyAsync(raw.data(), impl_->d_quot_tight,
                                   c_tight * sizeof(QuotSplitCand), cudaMemcpyDeviceToHost, impl_->stream));
    }
    if (c_tight < static_cast<uint32_t>(max_return * 4) && c_wide > 0) {
        size_t off = raw.size();
        raw.resize(off + c_wide);
        CUDA_CHECK(cudaMemcpyAsync(raw.data() + off, impl_->d_quot_wide,
                                   c_wide * sizeof(QuotSplitCand), cudaMemcpyDeviceToHost, impl_->stream));
    }
    CUDA_CHECK(cudaStreamSynchronize(impl_->stream));
    if (raw.empty()) return;

    // Score each candidate by effective difficulty: log2(q) + 5.0 * base_ops
    // so r in K (base_ops 2-3) competes fairly with slightly smaller q having r in S1 (base_ops 4)!
    auto score = [](const QuotSplitCand& c) -> double {
        double bq = (c.q > 1ULL) ? std::log2(static_cast<double>(c.q)) : 0.0;
        return bq + 4.5 * static_cast<double>(c.base_ops);
    };
    std::sort(raw.begin(), raw.end(), [&](const QuotSplitCand& a, const QuotSplitCand& b) {
        double sa = score(a);
        double sb = score(b);
        if (sa != sb) return sa < sb;
        return a.q < b.q;
    });

    out.reserve(max_return);
    std::vector<uint64_t> seen_q;
    seen_q.reserve(max_return);
    for (const auto& c : raw) {
        if (c.q < 2ULL) continue;
        bool dup = false;
        for (uint64_t sq : seen_q) {
            if (sq == c.q) { dup = true; break; }
        }
        if (dup) continue;
        seen_q.push_back(c.q);
        out.push_back(c);
        if (static_cast<int>(out.size()) >= max_return) break;
    }
}

GpuQueryStats GpuD2Oracle::query_6a_only(
    uint64_t Y,
    std::vector<VerifiedGpuHit>& out_hits) {
    CUDA_CHECK(cudaSetDevice(impl_->cfg.gpu_id));
    out_hits.clear();
    GpuQueryStats st{};
    const int nK = static_cast<int>(impl_->h_K.size());
    const int nS1 = static_cast<int>(impl_->h_S1.size());
    const uint64_t L = impl_->value_limit;
    if (Y == 0ULL || Y > L || nK == 0 || nS1 == 0) return st;

    CUDA_CHECK(cudaMemsetAsync(impl_->d_raw_count, 0, sizeof(uint32_t), impl_->stream));
    const int s1_blocks = std::max(1, std::min(impl_->dev_info.sm_count * 12, (nS1 + 255) / 256));

    CUDA_CHECK(cudaEventRecord(impl_->ev0, impl_->stream));
    uint64_t sqrt_L = isqrt64(L);
    auto it_sq = std::upper_bound(impl_->h_S1.begin(), impl_->h_S1.end(), sqrt_L);
    int n_sqrt = std::max<int>(1, static_cast<int>(it_sq - impl_->h_S1.begin()));
    int half_w = std::max(10, std::min(impl_->cfg.s1s1_window, static_cast<int>(1000000 / n_sqrt)));
    query_6a_s1s1_d2_kernel<<<s1_blocks, 256, 0, impl_->stream>>>(
        Y, sqrt_L, half_w,
        impl_->d_S1, nS1, L,
        impl_->d_bloom0, impl_->d_bloom1, impl_->half_words,
        impl_->d_raw_hits, impl_->d_raw_count,
        false, 0ULL, 0ULL,
        impl_->d_rem_tight, impl_->d_rem_tight_cnt,
        impl_->d_rem_wide, impl_->d_rem_wide_cnt);
    CUDA_CHECK(cudaEventRecord(impl_->ev1, impl_->stream));
    st.q6a_ms = static_cast<double>(impl_->elapsed_ms());
    impl_->flush_verify_hits(out_hits, st.raw_bloom_hits, st.witness_ms);

    st.verified_hits = static_cast<uint32_t>(out_hits.size());
    st.total_query_ms = st.q6a_ms + st.witness_ms;
    return st;
}

GpuQueryStats GpuD2Oracle::query_joint_pair_hubs(
    uint64_t X1,
    uint64_t X2,
    bool scan_d2_hubs,
    std::vector<JointPairHit>& out_hits) {
    CUDA_CHECK(cudaSetDevice(impl_->cfg.gpu_id));
    out_hits.clear();
    GpuQueryStats st{};
    const int nK = static_cast<int>(impl_->h_K.size());
    const int nS1 = static_cast<int>(impl_->h_S1.size());
    const int nS1_d2 = impl_->nS1_d2;
    const uint64_t L = impl_->value_limit;
    if (X1 < 2ULL || X2 < 2ULL || X1 > L || X2 > L || nK == 0 || nS1 == 0) return st;

    CUDA_CHECK(cudaMemsetAsync(impl_->d_raw_joint_cnt, 0, sizeof(uint32_t), impl_->stream));
    CUDA_CHECK(cudaMemsetAsync(impl_->d_ver_joint_cnt, 0, sizeof(uint32_t), impl_->stream));

    // 1) Build sorted multiplier list M from {1} U K U S1 (up to cfg.max_dirichlet_m, cap <= max(X1,X2)/2)
    const uint64_t m_cap = std::max(X1, X2) >> 1;
    const int max_M = std::max(256, std::min(impl_->cfg.max_dirichlet_m, static_cast<int>(impl_->dirichlet_cap)));
    std::vector<DirichletMult> h_M;
    h_M.reserve(std::min(max_M, nK + nS1 + 1));
    h_M.push_back(DirichletMult{1ULL, 0U, 0, {0, 0, 0}});
    for (int i = 0; i < nK; ++i) {
        uint64_t k = impl_->h_K[i];
        if (k >= 2ULL && k <= m_cap) {
            h_M.push_back(DirichletMult{k, static_cast<uint32_t>(i), 1, {0, 0, 0}});
        }
    }
    int rem_s1 = max_M - static_cast<int>(h_M.size());
    if (rem_s1 > 0 && nS1 > 0) {
        // Count eligible S1 <= min(m_cap, 2^32) first for best Dirichlet density!
        uint64_t s1_pref_cap = std::min<uint64_t>(m_cap, 1ULL << 34);
        auto it_end = std::upper_bound(impl_->h_S1.begin(), impl_->h_S1.end(), s1_pref_cap);
        int n_elig = static_cast<int>(it_end - impl_->h_S1.begin());
        if (n_elig <= rem_s1) {
            for (int i = 0; i < n_elig; ++i) {
                uint64_t s = impl_->h_S1[i];
                if (s >= 2ULL) h_M.push_back(DirichletMult{s, static_cast<uint32_t>(i), 2, {0, 0, 0}});
            }
        } else {
            double step = static_cast<double>(n_elig) / static_cast<double>(rem_s1);
            for (int q = 0; q < rem_s1; ++q) {
                int idx = static_cast<int>(q * step);
                if (idx >= n_elig) idx = n_elig - 1;
                uint64_t s = impl_->h_S1[idx];
                if (s >= 2ULL) h_M.push_back(DirichletMult{s, static_cast<uint32_t>(idx), 2, {0, 0, 0}});
            }
        }
    }
    std::sort(h_M.begin(), h_M.end(), [](const DirichletMult& a, const DirichletMult& b) {
        if (a.val != b.val) return a.val < b.val;
        return a.tier < b.tier;
    });
    // Deduplicate equal values, keeping lowest tier (0 < 1 < 2)!
    h_M.erase(std::unique(h_M.begin(), h_M.end(), [](const DirichletMult& a, const DirichletMult& b) {
        return a.val == b.val;
    }), h_M.end());

    const int nM = static_cast<int>(h_M.size());
    if (nM > 1) {
        CUDA_CHECK(cudaEventRecord(impl_->ev0, impl_->stream));
        CUDA_CHECK(cudaMemcpyAsync(
            impl_->d_dirichlet_M, h_M.data(),
            static_cast<size_t>(nM) * sizeof(DirichletMult),
            cudaMemcpyHostToDevice, impl_->stream));

        double ratio_12 = static_cast<double>(X1) / static_cast<double>(X2);
        uint64_t min_X = std::min(X1, X2);
        uint64_t w_mode2_cap = std::max<uint64_t>(min_X >> 6, 1ULL << 38);
        int half_win = (nM <= 8192) ? 10 : 8;
        int blocks = std::max(1, std::min(impl_->dev_info.sm_count * 12, (nM + 255) / 256));
        query_joint_dirichlet_kernel<<<blocks, 256, 0, impl_->stream>>>(
            X1, X2, ratio_12, half_win, w_mode2_cap,
            impl_->d_dirichlet_M, nM, L,
            impl_->d_bloom0, impl_->d_bloom1, impl_->half_words,
            impl_->d_raw_joint, impl_->d_raw_joint_cnt);
        CUDA_CHECK(cudaEventRecord(impl_->ev1, impl_->stream));
        st.q6b_ms += static_cast<double>(impl_->elapsed_ms());
    }

    // 2) Exhaustive shared S1 U D2(K) hub scan (Mode 1!)
    if (scan_d2_hubs && nS1_d2 > 0) {
        CUDA_CHECK(cudaEventRecord(impl_->ev0, impl_->stream));
        int d2_blocks = std::max(1, std::min(impl_->dev_info.sm_count * 16, (nS1_d2 + 7) / 8));
        query_joint_d2_hub_kernel<<<d2_blocks, 256, 0, impl_->stream>>>(
            X1, X2,
            impl_->d_K, impl_->d_K_div, nK,
            impl_->d_S1, impl_->d_S1_div, impl_->d_S1_d2_idx, nS1_d2, L,
            impl_->d_bloom0, impl_->d_bloom1, impl_->half_words,
            impl_->d_raw_joint, impl_->d_raw_joint_cnt);
        CUDA_CHECK(cudaEventRecord(impl_->ev1, impl_->stream));
        st.q6c_ms += static_cast<double>(impl_->elapsed_ms());
    }

    // 3) GPU exact witness verification (0 false positives!)
    uint32_t n_raw = 0;
    CUDA_CHECK(cudaMemcpyAsync(&n_raw, impl_->d_raw_joint_cnt, sizeof(uint32_t),
                               cudaMemcpyDeviceToHost, impl_->stream));
    CUDA_CHECK(cudaStreamSynchronize(impl_->stream));
    st.raw_bloom_hits = n_raw;

    if (n_raw > 0) {
        uint32_t clamped = (n_raw > kMaxRawJointHits) ? kMaxRawJointHits : n_raw;
        CUDA_CHECK(cudaEventRecord(impl_->ev0, impl_->stream));
        verify_raw_joint_hits_kernel<<<clamped, 128, 0, impl_->stream>>>(
            impl_->d_raw_joint, clamped,
            impl_->d_K, impl_->d_K_div, nK,
            impl_->d_htK_keys, impl_->d_htK_vals,
            impl_->d_htS1_keys, impl_->d_htS1_vals, impl_->htS1_mask,
            L, impl_->d_ver_joint, impl_->d_ver_joint_cnt);
        CUDA_CHECK(cudaEventRecord(impl_->ev1, impl_->stream));
        st.witness_ms = static_cast<double>(impl_->elapsed_ms());

        uint32_t n_ver = 0;
        CUDA_CHECK(cudaMemcpyAsync(&n_ver, impl_->d_ver_joint_cnt, sizeof(uint32_t),
                                   cudaMemcpyDeviceToHost, impl_->stream));
        CUDA_CHECK(cudaStreamSynchronize(impl_->stream));
        if (n_ver > 0) {
            uint32_t cv = (n_ver > kMaxVerJointHits) ? kMaxVerJointHits : n_ver;
            out_hits.resize(cv);
            CUDA_CHECK(cudaMemcpyAsync(
                out_hits.data(), impl_->d_ver_joint,
                cv * sizeof(JointPairHit),
                cudaMemcpyDeviceToHost, impl_->stream));
            CUDA_CHECK(cudaStreamSynchronize(impl_->stream));
        }
    }

    st.verified_hits = static_cast<uint32_t>(out_hits.size());
    st.total_query_ms = st.q6b_ms + st.q6c_ms + st.witness_ms;
    return st;
}

void GpuD2Oracle::get_small_remainders(std::vector<SmallRemCand>& out, int max_return) {
    CUDA_CHECK(cudaSetDevice(impl_->cfg.gpu_id));
    out.clear();
    if (max_return <= 0) return;

    uint32_t n_tight = 0, n_wide = 0;
    CUDA_CHECK(cudaMemcpyAsync(&n_tight, impl_->d_rem_tight_cnt, sizeof(uint32_t),
                               cudaMemcpyDeviceToHost, impl_->stream));
    CUDA_CHECK(cudaMemcpyAsync(&n_wide, impl_->d_rem_wide_cnt, sizeof(uint32_t),
                               cudaMemcpyDeviceToHost, impl_->stream));
    CUDA_CHECK(cudaStreamSynchronize(impl_->stream));

    uint32_t c_tight = (n_tight > kMaxSmallRems) ? kMaxSmallRems : n_tight;
    uint32_t c_wide = (n_wide > kMaxSmallRems) ? kMaxSmallRems : n_wide;

    std::vector<SmallRemCand> raw;
    raw.reserve(c_tight + (c_tight < static_cast<uint32_t>(max_return * 4) ? c_wide : 0U));
    if (c_tight > 0) {
        raw.resize(c_tight);
        CUDA_CHECK(cudaMemcpyAsync(raw.data(), impl_->d_rem_tight,
                                   c_tight * sizeof(SmallRemCand), cudaMemcpyDeviceToHost, impl_->stream));
    }
    if (c_tight < static_cast<uint32_t>(max_return * 4) && c_wide > 0) {
        size_t off = raw.size();
        raw.resize(off + c_wide);
        CUDA_CHECK(cudaMemcpyAsync(raw.data() + off, impl_->d_rem_wide,
                                   c_wide * sizeof(SmallRemCand), cudaMemcpyDeviceToHost, impl_->stream));
    }
    CUDA_CHECK(cudaStreamSynchronize(impl_->stream));

    if (raw.empty()) return;
    // Balance 3-op prefixes (kind 0,1) vs 4-op D2*S1 prefixes (kind 2):
    // a kind==2 remainder needs to be ~16x smaller (~4 bits) to beat a kind==0/1 remainder!
    auto rem_score = [](const SmallRemCand& c) -> double {
        double br = (c.R > 1ULL) ? std::log2(static_cast<double>(c.R)) : 0.0;
        return br + ((c.kind == 2) ? 4.5 : 0.0);
    };
    std::sort(raw.begin(), raw.end(), [&](const SmallRemCand& a, const SmallRemCand& b) {
        double sa = rem_score(a);
        double sb = rem_score(b);
        if (sa != sb) return sa < sb;
        return a.R < b.R;
    });

    out.reserve(max_return);
    uint64_t last_R = 0ULL;
    for (const auto& c : raw) {
        if (c.R == 0ULL || c.R == last_R) continue;
        last_R = c.R;
        out.push_back(c);
        if (static_cast<int>(out.size()) >= max_return) break;
    }
}

}  // namespace d2_engine
