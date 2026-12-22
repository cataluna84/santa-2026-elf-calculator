// Clean-room CUDA implementation of StampPool-GPU Phase 2 engine (v2):
//   - D0 U D1 U D2 enumeration + sorted U array
//   - 2^25-slot O(1) U3 hash table (D0 U D1 U D2 U D3_chain U D3_tree, ~5M-8M entries, 512 MB VRAM)
//   - 4-quotient window (q0-1, q0, q0+1, q0+2) so residuals hit concentrated [m, 2m] sums
//   - Direct O(1) U3 x U3 hits + NN_U (64-neighbor) / P-div semi-hit resolution
//   - Overflow-free (2M-run) multi-target quotient-hub collision harvest via thrust::sort_by_key

#include "gpu_pool.cuh"

#include <cuda_runtime.h>
#include <thrust/device_ptr.h>
#include <thrust/execution_policy.h>
#include <thrust/sort.h>
#include <thrust/unique.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>

namespace stamppool {

namespace {

inline void cuda_check(cudaError_t err, const char* where) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("CUDA error at ") + where + ": " + cudaGetErrorString(err));
    }
}

constexpr int kMaxP = 48;
constexpr int kMaxTargets = 64;
constexpr int kMaxD1Raw = 16384;
constexpr int kMaxURaw = 1600000;
constexpr int kMaxUDedup = 900000;

// 2^25 = 33,554,432 slots for U3 (D0..D3) -> 512 MB VRAM, ~20% load factor at 6.5M entries
constexpr uint32_t kHt3Bits = 25U;
constexpr uint32_t kHt3Size = (1U << kHt3Bits);
constexpr uint32_t kHt3Mask = kHt3Size - 1U;
constexpr int kMaxHt3Entries = 15000000;

constexpr int kMaxMCap = 160000;
constexpr int kMaxHubTuples = 16000000;
constexpr int kMaxSemiHits = 262144;
constexpr int kMaxDirectHits = 262144;
constexpr int kMaxHubRuns = 2097152;
constexpr int kMaxEvalHubs = 24576;

// U3 metadata packing (uint64_t):
//   bits [63:62] = tag (0=U_DIRECT, 1=D3_U_OP_P, 2=D3_TREE)
//   bits [61:59] = cost (0..3)
//   bits [58:57] = op (0..3)
//   bit  [56]    = rev (0 or 1, for D3_U_OP_P)
//   bits [55:48] = p_idx (0..47, for D3_U_OP_P)
//   bits [31:0]  = u_idx (for tag 0/1) OR (d1a_idx << 16 | d1b_idx) (for tag 2)
__device__ inline uint64_t pack_ht3_u(uint8_t cost, int32_t u_idx) {
    return (0ULL << 62)
         | (static_cast<uint64_t>(cost & 7U) << 59)
         | static_cast<uint64_t>(static_cast<uint32_t>(u_idx));
}

__device__ inline uint64_t pack_ht3_d3_chain(uint8_t op, uint8_t rev, uint8_t p_idx, int32_t u_idx) {
    return (1ULL << 62)
         | (3ULL << 59)
         | (static_cast<uint64_t>(op & 3U) << 57)
         | (static_cast<uint64_t>(rev & 1U) << 56)
         | (static_cast<uint64_t>(p_idx & 63U) << 48)
         | static_cast<uint64_t>(static_cast<uint32_t>(u_idx));
}

__device__ inline uint64_t pack_ht3_d3_tree(uint8_t op, int32_t d1a, int32_t d1b) {
    return (2ULL << 62)
         | (3ULL << 59)
         | (static_cast<uint64_t>(op & 3U) << 57)
         | (static_cast<uint64_t>(static_cast<uint32_t>(d1a) & 0xFFFFU) << 16)
         | static_cast<uint64_t>(static_cast<uint32_t>(d1b) & 0xFFFFU);
}

__device__ inline uint8_t ht3_meta_cost(uint64_t meta) {
    return static_cast<uint8_t>((meta >> 59) & 7U);
}

__device__ inline SynthRecipe decode_ht3_meta(uint64_t meta) {
    SynthRecipe r{};
    uint8_t tag = static_cast<uint8_t>((meta >> 62) & 3U);
    r.cost = static_cast<uint8_t>((meta >> 59) & 7U);
    r.op = 0;
    r.p_idx = 0;
    r.u1_idx = -1;
    r.u2_idx = -1;
    if (tag == 0U) {
        r.kind = SYNTH_U_DIRECT;
        r.u1_idx = static_cast<int32_t>(meta & 0xFFFFFFFFULL);
    } else if (tag == 1U) {
        r.kind = SYNTH_D3_U_OP_P;
        uint8_t op = static_cast<uint8_t>((meta >> 57) & 3U);
        uint8_t rev = static_cast<uint8_t>((meta >> 56) & 1U);
        r.op = rev ? static_cast<uint8_t>(op | 0x80U) : op;
        r.p_idx = static_cast<uint8_t>((meta >> 48) & 63U);
        r.u1_idx = static_cast<int32_t>(meta & 0xFFFFFFFFULL);
    } else {
        r.kind = SYNTH_D3_TREE;
        r.op = static_cast<uint8_t>((meta >> 57) & 3U);
        r.u1_idx = static_cast<int32_t>((meta >> 16) & 0xFFFFULL);
        r.u2_idx = static_cast<int32_t>(meta & 0xFFFFULL);
    }
    return r;
}

__device__ inline bool ht3_insert_dev(
    uint64_t* __restrict__ ht_keys,
    uint64_t* __restrict__ ht_meta,
    int* __restrict__ ht_count,
    uint64_t key,
    uint64_t meta) {
    if (key == 0ULL) return false;
    uint32_t slot = static_cast<uint32_t>(splitmix64(key)) & kHt3Mask;
    for (int probe = 0; probe < 96; ++probe) {
        uint64_t cur = ht_keys[slot];
        if (cur == key) return false;  // already present with <= cost
        if (cur == 0ULL) {
            unsigned long long prev = atomicCAS(
                reinterpret_cast<unsigned long long*>(&ht_keys[slot]),
                0ULL,
                static_cast<unsigned long long>(key));
            if (prev == 0ULL) {
                ht_meta[slot] = meta;
                atomicAdd(ht_count, 1);
                return true;
            }
            if (prev == static_cast<unsigned long long>(key)) return false;
        }
        slot = (slot + 1U) & kHt3Mask;
    }
    return false;
}

__device__ inline bool ht3_find_dev(
    const uint64_t* __restrict__ ht_keys,
    const uint64_t* __restrict__ ht_meta,
    uint64_t key,
    uint64_t& out_meta) {
    if (key == 0ULL) return false;
    uint32_t slot = static_cast<uint32_t>(splitmix64(key)) & kHt3Mask;
    for (int probe = 0; probe < 96; ++probe) {
        uint64_t k = ht_keys[slot];
        if (k == key) {
            out_meta = ht_meta[slot];
            return true;
        }
        if (k == 0ULL) return false;
        slot = (slot + 1U) & kHt3Mask;
    }
    return false;
}

struct SemiHit {
    int32_t target_idx;
    int32_t m_u_idx;
    uint8_t mode;         // 0=need_r (h in U3), 1=need_h (r in U3)
    uint8_t sign;         // 0=+r, 1=-r
    uint8_t pad[2];
    uint64_t known_meta;  // ht3 meta for known term
    uint64_t need_val;
    uint64_t other_val;
};

struct HubRun {
    uint32_t prio;
    uint32_t start;
    uint32_t len;
    uint16_t k;
    uint16_t pad;
    uint64_t h_val;
};

struct D1Less {
    __host__ __device__ bool operator()(const D1Entry& a, const D1Entry& b) const {
        return a.val < b.val;
    }
};

struct D1Equal {
    __host__ __device__ bool operator()(const D1Entry& a, const D1Entry& b) const {
        return a.val == b.val;
    }
};

struct ULess {
    __host__ __device__ bool operator()(const UEntry& a, const UEntry& b) const {
        if (a.val != b.val) return a.val < b.val;
        return u_meta_cost(a.meta) < u_meta_cost(b.meta);
    }
};

struct UEqual {
    __host__ __device__ bool operator()(const UEntry& a, const UEntry& b) const {
        return a.val == b.val;
    }
};

struct HubRunPrioDesc {
    __host__ __device__ bool operator()(const HubRun& a, const HubRun& b) const {
        if (a.prio != b.prio) return a.prio > b.prio;
        return a.h_val < b.h_val;
    }
};

struct DirectHitLess {
    __host__ __device__ bool operator()(const DirectHitCandidate& a, const DirectHitCandidate& b) const {
        if (a.total_cost != b.total_cost) return a.total_cost < b.total_cost;
        if (a.target_idx != b.target_idx) return a.target_idx < b.target_idx;
        return a.h_val < b.h_val;
    }
};

struct MultiHubLess {
    __host__ __device__ bool operator()(const MultiHubCandidate& a, const MultiHubCandidate& b) const {
        if (a.amort_ops != b.amort_ops) return a.amort_ops < b.amort_ops;
        if (a.num_legs != b.num_legs) return a.num_legs > b.num_legs;
        return a.h_val < b.h_val;
    }
};

__device__ inline int lower_bound_u(
    const UEntry* __restrict__ u_arr,
    int n_u,
    uint64_t x) {
    int lo = 0;
    int hi = n_u;
    while (lo < hi) {
        int mid = lo + ((hi - lo) >> 1);
        if (u_arr[mid].val < x) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}

// Fast GPU synthesis of x: checks U3 (0..3 ops O(1)), then NN_U (32 neighbors -> 4..5 ops),
// then P * U +/- U (4..6 ops).
__device__ inline SynthRecipe gpu_synth_best(
    uint64_t x,
    const uint64_t* __restrict__ d_p,
    int n_p,
    const UEntry* __restrict__ d_u,
    int n_u,
    const uint64_t* __restrict__ ht3_keys,
    const uint64_t* __restrict__ ht3_meta,
    uint64_t value_limit) {
    SynthRecipe best{};
    best.kind = SYNTH_NONE;
    best.cost = 99;
    best.u1_idx = -1;
    best.u2_idx = -1;

    if (x == 0ULL) {
        best.kind = SYNTH_ZERO;
        best.cost = 0;
        return best;
    }
    if (x > value_limit) return best;

    // 1. O(1) exact lookup in U3 = D0 U D1 U D2 U D3_chain U D3_tree
    uint64_t m3 = 0ULL;
    if (ht3_find_dev(ht3_keys, ht3_meta, x, m3)) {
        return decode_ht3_meta(m3);
    }

    // 2. Nearest-neighbor synthesis in sorted U (32 neighbors): x = u +/- delta (u in U, delta in U)
    if (n_u > 0) {
        int pos = lower_bound_u(d_u, n_u, x);
        int lo = (pos > 16) ? (pos - 16) : 0;
        int hi = (pos + 16 < n_u) ? (pos + 16) : n_u;
        for (int k = lo; k < hi; ++k) {
            uint64_t u = d_u[k].val;
            uint8_t cu = u_meta_cost(d_u[k].meta);
            if (static_cast<uint8_t>(cu + 1U) >= best.cost) continue;
            uint64_t delta = 0ULL;
            uint8_t op = OP_ADD;
            if (x > u) {
                delta = x - u;
                op = OP_ADD;
            } else if (u > x) {
                delta = u - x;
                op = OP_SUB;
            } else {
                continue;
            }
            uint64_t dm = 0ULL;
            if (ht3_find_dev(ht3_keys, ht3_meta, delta, dm)) {
                // Only use tag==0 (U_DIRECT) so SYNTH_NN_U_PM_U stays clean (u1, u2 in U)
                if (((dm >> 62) & 3ULL) == 0ULL) {
                    uint8_t c = static_cast<uint8_t>(cu + ht3_meta_cost(dm) + 1U);
                    if (c < best.cost) {
                        best.kind = SYNTH_NN_U_PM_U;
                        best.cost = c;
                        best.op = op;
                        best.p_idx = 0;
                        best.u1_idx = k;
                        best.u2_idx = static_cast<int32_t>(dm & 0xFFFFFFFFULL);
                        if (best.cost <= 4U) return best;
                    }
                }
            }
        }
    }

    // 3. P * U +/- U (useful when pool has small/quarter values)
    for (int pi = 0; pi < n_p; ++pi) {
        uint64_t p = d_p[pi];
        if (p <= 1ULL || x <= p) continue;
        uint64_t q0 = x / p;
        uint64_t rem0 = x - q0 * p;
        uint64_t qm = 0ULL;
        if (ht3_find_dev(ht3_keys, ht3_meta, q0, qm) && ((qm >> 62) & 3ULL) == 0ULL) {
            if (rem0 == 0ULL) {
                uint8_t c = static_cast<uint8_t>(ht3_meta_cost(qm) + 1U);
                if (c < best.cost) {
                    best.kind = SYNTH_D3_U_OP_P;
                    best.cost = c;
                    best.op = OP_MUL;
                    best.p_idx = static_cast<uint8_t>(pi);
                    best.u1_idx = static_cast<int32_t>(qm & 0xFFFFFFFFULL);
                    best.u2_idx = -1;
                }
            } else {
                uint64_t rm = 0ULL;
                if (ht3_find_dev(ht3_keys, ht3_meta, rem0, rm) && ((rm >> 62) & 3ULL) == 0ULL) {
                    uint8_t c = static_cast<uint8_t>(ht3_meta_cost(qm) + ht3_meta_cost(rm) + 2U);
                    if (c < best.cost) {
                        best.kind = SYNTH_P_MUL_U_PM;
                        best.cost = c;
                        best.op = OP_ADD;
                        best.p_idx = static_cast<uint8_t>(pi);
                        best.u1_idx = static_cast<int32_t>(qm & 0xFFFFFFFFULL);
                        best.u2_idx = static_cast<int32_t>(rm & 0xFFFFFFFFULL);
                    }
                }
            }
        }
        if (rem0 > 0ULL) {
            uint64_t q1 = q0 + 1ULL;
            uint64_t prod1 = 0ULL;
            if (safe_mul(q1, p, value_limit, prod1)) {
                uint64_t rem1 = prod1 - x;
                uint64_t qm1 = 0ULL;
                if (ht3_find_dev(ht3_keys, ht3_meta, q1, qm1) && ((qm1 >> 62) & 3ULL) == 0ULL) {
                    uint64_t rm1 = 0ULL;
                    if (ht3_find_dev(ht3_keys, ht3_meta, rem1, rm1) && ((rm1 >> 62) & 3ULL) == 0ULL) {
                        uint8_t c = static_cast<uint8_t>(ht3_meta_cost(qm1) + ht3_meta_cost(rm1) + 2U);
                        if (c < best.cost) {
                            best.kind = SYNTH_P_MUL_U_PM;
                            best.cost = c;
                            best.op = OP_SUB;
                            best.p_idx = static_cast<uint8_t>(pi);
                            best.u1_idx = static_cast<int32_t>(qm1 & 0xFFFFFFFFULL);
                            best.u2_idx = static_cast<int32_t>(rm1 & 0xFFFFFFFFULL);
                        }
                    }
                }
            }
        }
    }

    return best;
}

__device__ inline bool is_target_val(
    uint64_t v,
    const uint64_t* __restrict__ d_targets,
    int n_targets) {
    for (int i = 0; i < n_targets; ++i) {
        if (d_targets[i] == v) return true;
    }
    return false;
}

__device__ inline void dev_emit_d1(
    D1Entry* __restrict__ d_d1_raw,
    int* __restrict__ d_d1_count,
    int i, int j, uint8_t op, uint64_t v) {
    int pos = atomicAdd(d_d1_count, 1);
    if (pos < kMaxD1Raw) {
        D1Entry e{};
        e.val = v;
        e.a_idx = static_cast<uint16_t>(i);
        e.b_idx = static_cast<uint16_t>(j);
        e.op = op;
        d_d1_raw[pos] = e;
    }
}

__global__ void k_gen_d1(
    const uint64_t* __restrict__ d_p,
    int n_p,
    uint64_t value_limit,
    D1Entry* __restrict__ d_d1_raw,
    int* __restrict__ d_d1_count) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int total = n_p * n_p;
    if (tid >= total) return;
    int i = tid / n_p;
    int j = tid % n_p;
    uint64_t a = d_p[i];
    uint64_t b = d_p[j];

    uint64_t out = 0ULL;
    if (i <= j) {
        if (safe_add(a, b, value_limit, out)) dev_emit_d1(d_d1_raw, d_d1_count, i, j, OP_ADD, out);
        if (safe_mul(a, b, value_limit, out)) dev_emit_d1(d_d1_raw, d_d1_count, i, j, OP_MUL, out);
    }
    if (i != j) {
        if (safe_sub(a, b, value_limit, out)) dev_emit_d1(d_d1_raw, d_d1_count, i, j, OP_SUB, out);
    }
    if (safe_div(a, b, value_limit, out)) dev_emit_d1(d_d1_raw, d_d1_count, i, j, OP_DIV, out);
}

__global__ void k_emit_d0_d1_to_u(
    const uint64_t* __restrict__ d_p,
    int n_p,
    const D1Entry* __restrict__ d_d1,
    int n_d1,
    const uint64_t* __restrict__ d_targets,
    int n_targets,
    uint64_t u_max_val,
    UEntry* __restrict__ d_u_raw,
    int* __restrict__ d_u_count) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < n_p) {
        int pos = atomicAdd(d_u_count, 1);
        if (pos < kMaxURaw) {
            UEntry e{};
            e.val = d_p[tid];
            e.meta = pack_u_meta(0, 0, static_cast<uint8_t>(tid), 0, 0);
            d_u_raw[pos] = e;
        }
    } else {
        int d1_i = tid - n_p;
        if (d1_i < n_d1) {
            uint64_t v = d_d1[d1_i].val;
            if (v <= u_max_val || is_target_val(v, d_targets, n_targets)) {
                int pos = atomicAdd(d_u_count, 1);
                if (pos < kMaxURaw) {
                    UEntry e{};
                    e.val = v;
                    e.meta = pack_u_meta(1, d_d1[d1_i].op, 0, 0, static_cast<uint32_t>(d1_i));
                    d_u_raw[pos] = e;
                }
            }
        }
    }
}

__device__ inline void dev_emit_d2(
    const uint64_t* __restrict__ d_targets,
    int n_targets,
    uint64_t u_max_val,
    UEntry* __restrict__ d_u_raw,
    int* __restrict__ d_u_count,
    int d1_i, int p_i, uint64_t v, uint8_t op, uint8_t rev) {
    if (v <= u_max_val || is_target_val(v, d_targets, n_targets)) {
        int pos = atomicAdd(d_u_count, 1);
        if (pos < kMaxURaw) {
            UEntry e{};
            e.val = v;
            e.meta = pack_u_meta(2, op, static_cast<uint8_t>(p_i), rev, static_cast<uint32_t>(d1_i));
            d_u_raw[pos] = e;
        }
    }
}

__global__ void k_gen_d2_to_u(
    const uint64_t* __restrict__ d_p,
    int n_p,
    const D1Entry* __restrict__ d_d1,
    int n_d1,
    const uint64_t* __restrict__ d_targets,
    int n_targets,
    uint64_t value_limit,
    uint64_t u_max_val,
    UEntry* __restrict__ d_u_raw,
    int* __restrict__ d_u_count) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int total = n_d1 * n_p;
    if (tid >= total) return;
    int d1_i = tid / n_p;
    int p_i = tid % n_p;

    uint64_t x = d_d1[d1_i].val;
    uint64_t y = d_p[p_i];

    uint64_t out = 0ULL;
    if (safe_add(x, y, value_limit, out)) dev_emit_d2(d_targets, n_targets, u_max_val, d_u_raw, d_u_count, d1_i, p_i, out, OP_ADD, 0);
    if (safe_sub(x, y, value_limit, out)) dev_emit_d2(d_targets, n_targets, u_max_val, d_u_raw, d_u_count, d1_i, p_i, out, OP_SUB, 0);
    if (safe_sub(y, x, value_limit, out)) dev_emit_d2(d_targets, n_targets, u_max_val, d_u_raw, d_u_count, d1_i, p_i, out, OP_SUB, 1);
    if (safe_mul(x, y, value_limit, out)) dev_emit_d2(d_targets, n_targets, u_max_val, d_u_raw, d_u_count, d1_i, p_i, out, OP_MUL, 0);
    if (safe_div(x, y, value_limit, out)) dev_emit_d2(d_targets, n_targets, u_max_val, d_u_raw, d_u_count, d1_i, p_i, out, OP_DIV, 0);
    if (safe_div(y, x, value_limit, out)) dev_emit_d2(d_targets, n_targets, u_max_val, d_u_raw, d_u_count, d1_i, p_i, out, OP_DIV, 1);
}

// Kernel 4a: Insert deduplicated U (D0 U D1 U D2) into ht3 first (guarantees min cost 0/1/2!)
__global__ void k_ht3_insert_u(
    const UEntry* __restrict__ d_u,
    int n_u,
    uint64_t* __restrict__ ht3_keys,
    uint64_t* __restrict__ ht3_meta,
    int* __restrict__ ht3_count) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_u) return;
    uint64_t key = d_u[tid].val;
    uint8_t cost = u_meta_cost(d_u[tid].meta);
    ht3_insert_dev(ht3_keys, ht3_meta, ht3_count, key, pack_ht3_u(cost, tid));
}

__device__ inline bool d3_val_in_focus(uint64_t v, uint64_t d3_lo, uint64_t u_max_val) {
    return (v <= u_max_val) && (v >= d3_lo || v <= 4096ULL);
}

// Kernel 4b: Insert D3_tree = D1 op D1 concentrated in [d3_lo, u_max_val] (descending i so B/2 lands first!)
__global__ void k_ht3_insert_d3_tree(
    const D1Entry* __restrict__ d_d1,
    int n_d1,
    uint64_t d3_lo,
    uint64_t u_max_val,
    uint64_t* __restrict__ ht3_keys,
    uint64_t* __restrict__ ht3_meta,
    int* __restrict__ ht3_count) {
    uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    uint64_t total = static_cast<uint64_t>(n_d1) * static_cast<uint64_t>(n_d1);
    if (tid >= total) return;
    if (*ht3_count >= kMaxHt3Entries) return;

    int ri = static_cast<int>(tid / static_cast<uint64_t>(n_d1));
    int rj = static_cast<int>(tid % static_cast<uint64_t>(n_d1));
    // Reverse order so large B/2 D1 values fill the U3 table first instead of tiny pairs!
    int i = (n_d1 - 1) - ri;
    int j = (n_d1 - 1) - rj;
    if (i > j) return;

    uint64_t a = d_d1[i].val;
    uint64_t b = d_d1[j].val;
    uint64_t out = 0ULL;

    if (safe_add(a, b, u_max_val, out) && d3_val_in_focus(out, d3_lo, u_max_val)) {
        ht3_insert_dev(ht3_keys, ht3_meta, ht3_count, out, pack_ht3_d3_tree(OP_ADD, i, j));
    }
    if (safe_mul(a, b, u_max_val, out) && d3_val_in_focus(out, d3_lo, u_max_val)) {
        ht3_insert_dev(ht3_keys, ht3_meta, ht3_count, out, pack_ht3_d3_tree(OP_MUL, i, j));
    }
    if (i < j) {
        if (b > a) {
            uint64_t d = b - a;
            if (d3_val_in_focus(d, d3_lo, u_max_val)) {
                ht3_insert_dev(ht3_keys, ht3_meta, ht3_count, d, pack_ht3_d3_tree(OP_SUB, j, i));
            }
        } else if (a > b) {
            uint64_t d = a - b;
            if (d3_val_in_focus(d, d3_lo, u_max_val)) {
                ht3_insert_dev(ht3_keys, ht3_meta, ht3_count, d, pack_ht3_d3_tree(OP_SUB, i, j));
            }
        }
    }
    // Cheap small-divisor exact division
    if (a >= 2ULL && a <= 256ULL && safe_div(b, a, u_max_val, out) && d3_val_in_focus(out, d3_lo, u_max_val)) {
        ht3_insert_dev(ht3_keys, ht3_meta, ht3_count, out, pack_ht3_d3_tree(OP_DIV, j, i));
    }
    if (b >= 2ULL && b <= 256ULL && safe_div(a, b, u_max_val, out) && d3_val_in_focus(out, d3_lo, u_max_val)) {
        ht3_insert_dev(ht3_keys, ht3_meta, ht3_count, out, pack_ht3_d3_tree(OP_DIV, i, j));
    }
}

// Kernel 4c: Insert D3_chain = D2 op P concentrated in [d3_lo, u_max_val] (run BEFORE d3_tree!)
__global__ void k_ht3_insert_d3_chain(
    const UEntry* __restrict__ d_u,
    int n_u,
    const uint64_t* __restrict__ d_p,
    int n_p,
    uint64_t d3_lo,
    uint64_t u_max_val,
    uint64_t* __restrict__ ht3_keys,
    uint64_t* __restrict__ ht3_meta,
    int* __restrict__ ht3_count) {
    uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    uint64_t total = static_cast<uint64_t>(n_u) * static_cast<uint64_t>(n_p);
    if (tid >= total) return;
    if (*ht3_count >= kMaxHt3Entries) return;

    int rui = static_cast<int>(tid / static_cast<uint64_t>(n_p));
    int ui = (n_u - 1) - rui;
    int pi = static_cast<int>(tid % static_cast<uint64_t>(n_p));
    if (u_meta_cost(d_u[ui].meta) != 2U) return;

    uint64_t x = d_u[ui].val;
    uint64_t y = d_p[pi];
    uint64_t out = 0ULL;

    if (safe_add(x, y, u_max_val, out) && d3_val_in_focus(out, d3_lo, u_max_val)) {
        ht3_insert_dev(ht3_keys, ht3_meta, ht3_count, out, pack_ht3_d3_chain(OP_ADD, 0, static_cast<uint8_t>(pi), ui));
    }
    if (safe_sub(x, y, u_max_val, out) && d3_val_in_focus(out, d3_lo, u_max_val)) {
        ht3_insert_dev(ht3_keys, ht3_meta, ht3_count, out, pack_ht3_d3_chain(OP_SUB, 0, static_cast<uint8_t>(pi), ui));
    }
    if (safe_sub(y, x, u_max_val, out) && d3_val_in_focus(out, d3_lo, u_max_val)) {
        ht3_insert_dev(ht3_keys, ht3_meta, ht3_count, out, pack_ht3_d3_chain(OP_SUB, 1, static_cast<uint8_t>(pi), ui));
    }
    if (safe_mul(x, y, u_max_val, out) && d3_val_in_focus(out, d3_lo, u_max_val)) {
        ht3_insert_dev(ht3_keys, ht3_meta, ht3_count, out, pack_ht3_d3_chain(OP_MUL, 0, static_cast<uint8_t>(pi), ui));
    }
    if (y >= 2ULL && y <= 256ULL && safe_div(x, y, u_max_val, out) && d3_val_in_focus(out, d3_lo, u_max_val)) {
        ht3_insert_dev(ht3_keys, ht3_meta, ht3_count, out, pack_ht3_d3_chain(OP_DIV, 0, static_cast<uint8_t>(pi), ui));
    }
}

// Kernel 5: Direct 0..6 op synthesis on remaining targets themselves (incl. exact D1 * U3)
__global__ void k_check_direct_targets(
    const uint64_t* __restrict__ d_targets,
    int n_targets,
    const uint64_t* __restrict__ d_p,
    int n_p,
    const D1Entry* __restrict__ d_d1,
    int n_d1,
    const UEntry* __restrict__ d_u,
    int n_u,
    const uint64_t* __restrict__ ht3_keys,
    const uint64_t* __restrict__ ht3_meta,
    uint64_t value_limit,
    int* __restrict__ d_best_cost,
    DirectHitCandidate* __restrict__ d_direct,
    int* __restrict__ d_direct_count) {
    int t_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (t_idx >= n_targets) return;
    uint64_t T = d_targets[t_idx];

    SynthRecipe rec = gpu_synth_best(T, d_p, n_p, d_u, n_u, ht3_keys, ht3_meta, value_limit);
    if (rec.kind != SYNTH_NONE && rec.cost <= 6U) {
        atomicMin(&d_best_cost[t_idx], static_cast<int>(rec.cost));
        int pos = atomicAdd(d_direct_count, 1);
        if (pos < kMaxDirectHits) {
            DirectHitCandidate c{};
            c.target_idx = t_idx;
            c.total_cost = rec.cost;
            c.sign = 2;
            c.m_u_idx = -1;
            c.h_val = T;
            c.r_val = 0ULL;
            c.h_rec = rec;
            c.r_rec.kind = SYNTH_ZERO;
            c.r_rec.cost = 0;
            c.r_rec.u1_idx = -1;
            c.r_rec.u2_idx = -1;
            d_direct[pos] = c;
        }
    }

    // Check exact T = D1 * U3 (3..5 ops!)
    for (int i = 0; i < n_d1; ++i) {
        uint64_t m = d_d1[i].val;
        if (m > 1ULL && (T % m) == 0ULL) {
            uint64_t q = T / m;
            uint64_t qm = 0ULL, mm = 0ULL;
            if (ht3_find_dev(ht3_keys, ht3_meta, q, qm) &&
                ht3_find_dev(ht3_keys, ht3_meta, m, mm) &&
                ((mm >> 62) & 3ULL) == 0ULL) {
                int mi = static_cast<int>(mm & 0xFFFFFFFFULL);
                SynthRecipe hrec = decode_ht3_meta(qm);
                uint8_t tot = static_cast<uint8_t>(u_meta_cost(d_u[mi].meta) + hrec.cost + 1U);
                atomicMin(&d_best_cost[t_idx], static_cast<int>(tot));
                int pos = atomicAdd(d_direct_count, 1);
                if (pos < kMaxDirectHits) {
                    DirectHitCandidate c{};
                    c.target_idx = t_idx;
                    c.total_cost = tot;
                    c.sign = 0;
                    c.m_u_idx = mi;
                    c.h_val = q;
                    c.r_val = 0ULL;
                    c.h_rec = hrec;
                    c.r_rec.kind = SYNTH_ZERO;
                    c.r_rec.cost = 0;
                    c.r_rec.u1_idx = -1;
                    c.r_rec.u2_idx = -1;
                    d_direct[pos] = c;
                }
                break;
            }
        }
    }
}

// Kernel A: 4-Quotient Enumeration (q0-1, q0, q0+1, q0+2) with O(1) U3 lookup
__global__ void k_quotient_enumerate(
    const uint64_t* __restrict__ d_targets,
    int n_targets,
    const UEntry* __restrict__ d_u,
    const int32_t* __restrict__ d_m_idx,
    int n_m,
    const uint64_t* __restrict__ ht3_keys,
    const uint64_t* __restrict__ ht3_meta,
    uint64_t value_limit,
    int* __restrict__ d_best_cost,
    DirectHitCandidate* __restrict__ d_direct,
    int* __restrict__ d_direct_count,
    SemiHit* __restrict__ d_semi,
    int* __restrict__ d_semi_count,
    uint64_t* __restrict__ d_hub_keys,
    uint32_t* __restrict__ d_hub_vals,
    int* __restrict__ d_hub_count) {
    uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    uint64_t total = static_cast<uint64_t>(n_targets) * static_cast<uint64_t>(n_m);
    if (tid >= total) return;

    int t_idx = static_cast<int>(tid / static_cast<uint64_t>(n_m));
    int m_pos = static_cast<int>(tid % static_cast<uint64_t>(n_m));
    int m_u_idx = d_m_idx[m_pos];
    uint64_t m = d_u[m_u_idx].val;
    uint8_t cm = u_meta_cost(d_u[m_u_idx].meta);
    uint64_t T = d_targets[t_idx];
    if (m == 0ULL || T == 0ULL) return;

    uint64_t q0 = T / m;
    uint64_t r0 = T - q0 * m;

    uint64_t h_arr[4];
    uint64_t r_arr[4];
    uint8_t s_arr[4];
    uint8_t is_near[4];
    int n_cand = 0;

    // ci=0: T = q0 * m + r0
    if (q0 >= 1ULL) {
        h_arr[n_cand] = q0;
        r_arr[n_cand] = r0;
        s_arr[n_cand] = 0U;
        is_near[n_cand] = 1U;
        ++n_cand;
    }
    // ci=1: T = (q0 + 1) * m - (m - r0)
    if (r0 > 0ULL) {
        uint64_t q1 = q0 + 1ULL;
        uint64_t prod1 = 0ULL;
        if (safe_mul(q1, m, value_limit, prod1)) {
            h_arr[n_cand] = q1;
            r_arr[n_cand] = prod1 - T;
            s_arr[n_cand] = 1U;
            is_near[n_cand] = 1U;
            ++n_cand;
        }
    }
    // ci=2: T = (q0 - 1) * m + (r0 + m)  -- unlocks [m, 2m] concentrated D1/D2 sums!
    if (q0 >= 2ULL) {
        uint64_t rm1 = 0ULL;
        if (safe_add(r0, m, value_limit, rm1)) {
            h_arr[n_cand] = q0 - 1ULL;
            r_arr[n_cand] = rm1;
            s_arr[n_cand] = 0U;
            is_near[n_cand] = 0U;
            ++n_cand;
        }
    }
    // ci=3: T = (q0 + 2) * m - (2m - r0) -- unlocks [m, 2m] concentrated D1/D2 sums!
    if (q0 >= 1ULL) {
        uint64_t q2 = q0 + 2ULL;
        uint64_t prod2 = 0ULL;
        if (safe_mul(q2, m, value_limit, prod2) && prod2 > T) {
            h_arr[n_cand] = q2;
            r_arr[n_cand] = prod2 - T;
            s_arr[n_cand] = 1U;
            is_near[n_cand] = 0U;
            ++n_cand;
        }
    }

    for (int ci = 0; ci < n_cand; ++ci) {
        uint64_t h = h_arr[ci];
        uint64_t r = r_arr[ci];
        uint8_t sign = s_arr[ci];
        if (h == 0ULL || h > value_limit) continue;

        uint64_t hm = 0ULL, rm = 0ULL;
        bool h_in_u3 = ht3_find_dev(ht3_keys, ht3_meta, h, hm);
        bool r_in_u3 = (r == 0ULL) || ht3_find_dev(ht3_keys, ht3_meta, r, rm);

        if (h_in_u3 && r_in_u3) {
            uint8_t ch = ht3_meta_cost(hm);
            uint8_t cr = (r == 0ULL) ? 0U : ht3_meta_cost(rm);
            uint8_t tot = static_cast<uint8_t>(cm + ch + cr + ((r == 0ULL) ? 1U : 2U));
            int cur_best = d_best_cost[t_idx];
            if (static_cast<int>(tot) <= cur_best + 1) {
                if (static_cast<int>(tot) < cur_best) {
                    atomicMin(&d_best_cost[t_idx], static_cast<int>(tot));
                }
                int pos = atomicAdd(d_direct_count, 1);
                if (pos < kMaxDirectHits) {
                    DirectHitCandidate c{};
                    c.target_idx = t_idx;
                    c.total_cost = tot;
                    c.sign = sign;
                    c.m_u_idx = m_u_idx;
                    c.h_val = h;
                    c.r_val = r;
                    c.h_rec = decode_ht3_meta(hm);
                    if (r == 0ULL) {
                        c.r_rec.kind = SYNTH_ZERO;
                        c.r_rec.cost = 0;
                        c.r_rec.u1_idx = -1;
                        c.r_rec.u2_idx = -1;
                    } else {
                        c.r_rec = decode_ht3_meta(rm);
                    }
                    d_direct[pos] = c;
                }
            }
        } else if (h_in_u3) {
            uint8_t ch = ht3_meta_cost(hm);
            // Missing r costs at least 4 (since not in U3)
            if (static_cast<int>(cm + ch) + 6 <= d_best_cost[t_idx] + 1) {
                int pos = atomicAdd(d_semi_count, 1);
                if (pos < kMaxSemiHits) {
                    SemiHit s{};
                    s.target_idx = t_idx;
                    s.m_u_idx = m_u_idx;
                    s.mode = 0;
                    s.sign = sign;
                    s.known_meta = hm;
                    s.need_val = r;
                    s.other_val = h;
                    d_semi[pos] = s;
                }
            }
        } else if (r_in_u3 && r > 0ULL) {
            uint8_t cr = ht3_meta_cost(rm);
            if (static_cast<int>(cm + cr) + 6 <= d_best_cost[t_idx] + 1) {
                int pos = atomicAdd(d_semi_count, 1);
                if (pos < kMaxSemiHits) {
                    SemiHit s{};
                    s.target_idx = t_idx;
                    s.m_u_idx = m_u_idx;
                    s.mode = 1;
                    s.sign = sign;
                    s.known_meta = rm;
                    s.need_val = h;
                    s.other_val = r;
                    d_semi[pos] = s;
                }
            }
        }

        // Emit hub tuple with exact 5-bit leg_cost (cm + cr + (r==0?1:2), or 31 if r not in U3)
        // Layout: [31:26]=t_idx(6b) | [25]=sign(1b) | [24:20]=leg_cost(5b) | [19:0]=m_u_idx(20b < 1M)
        if (h >= 2ULL && (is_near[ci] || r_in_u3)) {
            uint32_t lc = 31U;
            if (r_in_u3) {
                uint32_t cr = (r == 0ULL) ? 0U : static_cast<uint32_t>(ht3_meta_cost(rm));
                lc = static_cast<uint32_t>(cm) + cr + ((r == 0ULL) ? 1U : 2U);
                if (lc > 30U) lc = 30U;
            }
            int pos = atomicAdd(d_hub_count, 1);
            if (pos < kMaxHubTuples) {
                d_hub_keys[pos] = h;
                uint32_t packed = (static_cast<uint32_t>(t_idx & 63) << 26)
                                | (static_cast<uint32_t>(sign & 1U) << 25)
                                | ((lc & 31U) << 20)
                                | (static_cast<uint32_t>(m_u_idx) & 0xFFFFFU);
                d_hub_vals[pos] = packed;
            }
        }
    }
}

// Kernel B: Resolve semi-hits via NN_U (32 neighbors) / P-div synthesis on GPU
__global__ void k_resolve_semi_hits(
    const SemiHit* __restrict__ d_semi,
    int n_semi,
    const uint64_t* __restrict__ d_p,
    int n_p,
    const UEntry* __restrict__ d_u,
    int n_u,
    const uint64_t* __restrict__ ht3_keys,
    const uint64_t* __restrict__ ht3_meta,
    uint64_t value_limit,
    int* __restrict__ d_best_cost,
    DirectHitCandidate* __restrict__ d_direct,
    int* __restrict__ d_direct_count) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_semi) return;
    SemiHit s = d_semi[tid];

    uint8_t cm = u_meta_cost(d_u[s.m_u_idx].meta);
    uint8_t ck = ht3_meta_cost(s.known_meta);
    if (static_cast<int>(cm + ck) + 6 > d_best_cost[s.target_idx] + 1) return;

    SynthRecipe rec = gpu_synth_best(
        s.need_val, d_p, n_p, d_u, n_u, ht3_keys, ht3_meta, value_limit);
    if (rec.kind == SYNTH_NONE || rec.cost > 5U) return;

    uint8_t tot = static_cast<uint8_t>(cm + ck + rec.cost + 2U);
    int cur_best = d_best_cost[s.target_idx];
    if (tot > 11U || static_cast<int>(tot) > cur_best + 1) return;
    if (static_cast<int>(tot) < cur_best) {
        atomicMin(&d_best_cost[s.target_idx], static_cast<int>(tot));
    }

    int pos = atomicAdd(d_direct_count, 1);
    if (pos < kMaxDirectHits) {
        DirectHitCandidate c{};
        c.target_idx = s.target_idx;
        c.total_cost = tot;
        c.sign = s.sign;
        c.m_u_idx = s.m_u_idx;
        if (s.mode == 0) {
            c.h_val = s.other_val;
            c.r_val = s.need_val;
            c.h_rec = decode_ht3_meta(s.known_meta);
            c.r_rec = rec;
        } else {
            c.h_val = s.need_val;
            c.r_val = s.other_val;
            c.h_rec = rec;
            c.r_rec = decode_ht3_meta(s.known_meta);
        }
        d_direct[pos] = c;
    }
}

// Kernel C1: Exact amortized-cost ranking of ALL sorted hub runs on GPU!
__global__ void k_scan_hub_runs(
    const uint64_t* __restrict__ d_hub_keys,
    const uint32_t* __restrict__ d_hub_vals,
    int n_tuples,
    const uint64_t* __restrict__ d_targets,
    const UEntry* __restrict__ d_u,
    const uint64_t* __restrict__ ht3_keys,
    const uint64_t* __restrict__ ht3_meta,
    HubRun* __restrict__ d_runs,
    int* __restrict__ d_run_count,
    int* __restrict__ d_hist) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_tuples) return;
    uint64_t h = d_hub_keys[idx];
    if (idx > 0 && d_hub_keys[idx - 1] == h) return;

    int end = idx + 1;
    while (end < n_tuples && d_hub_keys[end] == h && (end - idx) < 128) {
        ++end;
    }
    int len = end - idx;
    if (len < 2) return;

    uint64_t t_mask = 0ULL;
    // Track up to 8 cheapest distinct targets' exact leg_cost in registers!
    int8_t top_t[8];
    uint8_t top_lc[8];
    int n_top = 0;

    for (int p = idx; p < end; ++p) {
        uint32_t v = d_hub_vals[p];
        int t_idx = static_cast<int>((v >> 26) & 63U);
        uint8_t raw_lc = static_cast<uint8_t>((v >> 20) & 31U);
        // If r not in U3 (raw_lc == 31), optimistic leg cost is cm + 4 + 2 = cm + 6
        uint8_t lc = raw_lc;
        if (raw_lc == 31U) {
            int m_u_idx = static_cast<int>(v & 0xFFFFFU);
            lc = static_cast<uint8_t>(u_meta_cost(d_u[m_u_idx].meta) + 6U);
        }

        t_mask |= (1ULL << t_idx);

        int found = -1;
        for (int i = 0; i < n_top; ++i) {
            if (top_t[i] == static_cast<int8_t>(t_idx)) {
                found = i;
                break;
            }
        }
        if (found >= 0) {
            if (lc < top_lc[found]) top_lc[found] = lc;
        } else if (n_top < 8) {
            top_t[n_top] = static_cast<int8_t>(t_idx);
            top_lc[n_top] = lc;
            ++n_top;
        } else {
            int worst = 0;
            for (int i = 1; i < 8; ++i) {
                if (top_lc[i] > top_lc[worst]) worst = i;
            }
            if (lc < top_lc[worst]) {
                top_t[worst] = static_cast<int8_t>(t_idx);
                top_lc[worst] = lc;
            }
        }
    }

    int k = __popcll(t_mask);
    if (k < 2 || n_top < 2) return;

    if (k == 2) atomicAdd(&d_hist[0], 1);
    else if (k == 3) atomicAdd(&d_hist[1], 1);
    else atomicAdd(&d_hist[2], 1);

    // Sort top_lc ascending
    for (int i = 1; i < n_top; ++i) {
        uint8_t klc = top_lc[i];
        int j = i - 1;
        while (j >= 0 && top_lc[j] > klc) {
            top_lc[j + 1] = top_lc[j];
            --j;
        }
        top_lc[j + 1] = klc;
    }

    uint64_t hm = 0ULL;
    uint32_t ch = 4U;  // optimistic cost if h not in U3 (resolved via NN_U)
    uint32_t h_exact = 0U;
    if (ht3_find_dev(ht3_keys, ht3_meta, h, hm)) {
        ch = static_cast<uint32_t>(ht3_meta_cost(hm));
        h_exact = 1U;
    }

    uint32_t best_amort_q8 = 4095U;
    uint32_t best_j = 2U;
    uint32_t sum_lc = top_lc[0];
    for (int j = 2; j <= n_top; ++j) {
        sum_lc += top_lc[j - 1];
        uint32_t a_q8 = ((ch + sum_lc) * 256U) / static_cast<uint32_t>(j);
        if (a_q8 < best_amort_q8) {
            best_amort_q8 = a_q8;
            best_j = static_cast<uint32_t>(j);
        }
    }

    // Overflow protection: if buffer >50% full, drop expensive hubs (> 7.5 ops/T) so cheap hubs NEVER drop!
    if (*d_run_count > (kMaxHubRuns / 2) && best_amort_q8 > (7U * 256U + 128U)) return;
    if (*d_run_count > (kMaxHubRuns * 3 / 4) && best_amort_q8 > (6U * 256U + 128U)) return;

    // Higher prio = LOWER exact best_amort_q8! Tie-break by exact h_in_u3, higher best_j, higher k
    uint32_t inv_amort = (best_amort_q8 < 4095U) ? (4095U - best_amort_q8) : 0U;
    uint32_t prio = (inv_amort << 20)
                  | (h_exact << 19)
                  | ((best_j & 15U) << 15)
                  | (static_cast<uint32_t>((k > 31) ? 31 : k) << 10);

    int pos = atomicAdd(d_run_count, 1);
    if (pos < kMaxHubRuns) {
        HubRun hr{};
        hr.prio = prio;
        hr.start = static_cast<uint32_t>(idx);
        hr.len = static_cast<uint32_t>(len);
        hr.k = static_cast<uint16_t>(k);
        hr.h_val = h;
        d_runs[pos] = hr;
    }
    (void)d_targets;
}

// Kernel C2: Evaluate top candidate multi-target hubs with exact prefix subset selection
__global__ void k_eval_multi_hubs(
    const HubRun* __restrict__ d_runs,
    int n_eval,
    const uint32_t* __restrict__ d_hub_vals,
    const uint64_t* __restrict__ d_targets,
    const uint64_t* __restrict__ d_p,
    int n_p,
    const UEntry* __restrict__ d_u,
    int n_u,
    const uint64_t* __restrict__ ht3_keys,
    const uint64_t* __restrict__ ht3_meta,
    uint64_t value_limit,
    MultiHubCandidate* __restrict__ d_cands,
    int* __restrict__ d_cand_count) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_eval) return;

    HubRun hr = d_runs[tid];
    uint64_t h = hr.h_val;

    SynthRecipe h_rec = gpu_synth_best(h, d_p, n_p, d_u, n_u, ht3_keys, ht3_meta, value_limit);
    if (h_rec.kind == SYNTH_NONE || h_rec.cost > 5U) return;

    HubTargetLeg legs[8];
    int n_legs = 0;

    uint32_t end = hr.start + hr.len;
    for (uint32_t p = hr.start; p < end; ++p) {
        uint32_t v = d_hub_vals[p];
        int t_idx = static_cast<int>((v >> 26) & 63U);
        uint8_t sign = static_cast<uint8_t>((v >> 25) & 1U);
        int m_u_idx = static_cast<int>(v & 0xFFFFFU);

        uint64_t T = d_targets[t_idx];
        uint64_t m = d_u[m_u_idx].val;
        uint64_t prod = 0ULL;
        if (!safe_mul(h, m, value_limit, prod)) continue;
        uint64_t r = 0ULL;
        if (sign == 0U) {
            if (T < prod) continue;
            r = T - prod;
        } else {
            if (prod <= T) continue;
            r = prod - T;
        }

        SynthRecipe r_rec = gpu_synth_best(r, d_p, n_p, d_u, n_u, ht3_keys, ht3_meta, value_limit);
        if (r_rec.kind == SYNTH_NONE || r_rec.cost > 5U) continue;

        uint8_t cm = u_meta_cost(d_u[m_u_idx].meta);
        uint8_t lc = static_cast<uint8_t>(cm + r_rec.cost + ((r == 0ULL) ? 1U : 2U));

        int found = -1;
        for (int i = 0; i < n_legs; ++i) {
            if (legs[i].target_idx == t_idx) {
                found = i;
                break;
            }
        }
        if (found >= 0) {
            if (lc < legs[found].leg_cost) {
                legs[found].leg_cost = lc;
                legs[found].sign = sign;
                legs[found].m_u_idx = m_u_idx;
                legs[found].r_val = r;
                legs[found].r_rec = r_rec;
            }
        } else if (n_legs < 8) {
            legs[n_legs].target_idx = t_idx;
            legs[n_legs].leg_cost = lc;
            legs[n_legs].sign = sign;
            legs[n_legs].m_u_idx = m_u_idx;
            legs[n_legs].r_val = r;
            legs[n_legs].r_rec = r_rec;
            ++n_legs;
        } else {
            int worst = 0;
            for (int i = 1; i < 8; ++i) {
                if (legs[i].leg_cost > legs[worst].leg_cost) worst = i;
            }
            if (lc < legs[worst].leg_cost) {
                legs[worst].target_idx = t_idx;
                legs[worst].leg_cost = lc;
                legs[worst].sign = sign;
                legs[worst].m_u_idx = m_u_idx;
                legs[worst].r_val = r;
                legs[worst].r_rec = r_rec;
            }
        }
    }

    if (n_legs < 2) return;

    for (int i = 1; i < n_legs; ++i) {
        HubTargetLeg key = legs[i];
        int j = i - 1;
        while (j >= 0 && legs[j].leg_cost > key.leg_cost) {
            legs[j + 1] = legs[j];
            --j;
        }
        legs[j + 1] = key;
    }

    float best_amort = 999.0f;
    int best_j = 2;
    int sum_leg = legs[0].leg_cost;
    for (int j = 2; j <= n_legs; ++j) {
        sum_leg += legs[j - 1].leg_cost;
        float amort = static_cast<float>(h_rec.cost + sum_leg) / static_cast<float>(j);
        if (amort < best_amort - 1e-5f) {
            best_amort = amort;
            best_j = j;
        }
    }

    int pos = atomicAdd(d_cand_count, 1);
    if (pos < kMaxEvalHubs) {
        MultiHubCandidate mc{};
        mc.h_val = h;
        mc.h_rec = h_rec;
        mc.num_legs = best_j;
        mc.raw_k = static_cast<int32_t>(hr.k);
        mc.amort_ops = best_amort;
        for (int i = 0; i < best_j; ++i) {
            mc.legs[i] = legs[i];
        }
        d_cands[pos] = mc;
    }
}

}  // namespace

struct GpuPoolEngine::Impl {
    uint64_t* d_p = nullptr;
    uint64_t* d_targets = nullptr;
    D1Entry* d_d1 = nullptr;
    int* d_d1_count = nullptr;
    UEntry* d_u = nullptr;
    int* d_u_count = nullptr;
    uint64_t* d_ht3_keys = nullptr;
    uint64_t* d_ht3_meta = nullptr;
    int* d_ht3_count = nullptr;
    int32_t* d_m_idx = nullptr;
    int* d_best_cost = nullptr;
    DirectHitCandidate* d_direct = nullptr;
    int* d_direct_count = nullptr;
    SemiHit* d_semi = nullptr;
    int* d_semi_count = nullptr;
    uint64_t* d_hub_keys = nullptr;
    uint32_t* d_hub_vals = nullptr;
    int* d_hub_count = nullptr;
    HubRun* d_runs = nullptr;
    int* d_run_count = nullptr;
    int* d_hist = nullptr;
    MultiHubCandidate* d_cands = nullptr;
    int* d_cand_count = nullptr;
};

GpuPoolEngine::GpuPoolEngine(int device_id) : device_id_(device_id) {
    cuda_check(cudaSetDevice(device_id_), "cudaSetDevice");
    impl_ = new Impl();
    cuda_check(cudaMalloc(&impl_->d_p, sizeof(uint64_t) * kMaxP), "d_p");
    cuda_check(cudaMalloc(&impl_->d_targets, sizeof(uint64_t) * kMaxTargets), "d_targets");
    cuda_check(cudaMalloc(&impl_->d_d1, sizeof(D1Entry) * kMaxD1Raw), "d_d1");
    cuda_check(cudaMalloc(&impl_->d_d1_count, sizeof(int)), "d_d1_count");
    cuda_check(cudaMalloc(&impl_->d_u, sizeof(UEntry) * kMaxURaw), "d_u");
    cuda_check(cudaMalloc(&impl_->d_u_count, sizeof(int)), "d_u_count");
    cuda_check(cudaMalloc(&impl_->d_ht3_keys, sizeof(uint64_t) * kHt3Size), "d_ht3_keys");
    cuda_check(cudaMalloc(&impl_->d_ht3_meta, sizeof(uint64_t) * kHt3Size), "d_ht3_meta");
    cuda_check(cudaMalloc(&impl_->d_ht3_count, sizeof(int)), "d_ht3_count");
    cuda_check(cudaMalloc(&impl_->d_m_idx, sizeof(int32_t) * kMaxMCap), "d_m_idx");
    cuda_check(cudaMalloc(&impl_->d_best_cost, sizeof(int) * kMaxTargets), "d_best_cost");
    cuda_check(cudaMalloc(&impl_->d_direct, sizeof(DirectHitCandidate) * kMaxDirectHits), "d_direct");
    cuda_check(cudaMalloc(&impl_->d_direct_count, sizeof(int)), "d_direct_count");
    cuda_check(cudaMalloc(&impl_->d_semi, sizeof(SemiHit) * kMaxSemiHits), "d_semi");
    cuda_check(cudaMalloc(&impl_->d_semi_count, sizeof(int)), "d_semi_count");
    cuda_check(cudaMalloc(&impl_->d_hub_keys, sizeof(uint64_t) * kMaxHubTuples), "d_hub_keys");
    cuda_check(cudaMalloc(&impl_->d_hub_vals, sizeof(uint32_t) * kMaxHubTuples), "d_hub_vals");
    cuda_check(cudaMalloc(&impl_->d_hub_count, sizeof(int)), "d_hub_count");
    cuda_check(cudaMalloc(&impl_->d_runs, sizeof(HubRun) * kMaxHubRuns), "d_runs");
    cuda_check(cudaMalloc(&impl_->d_run_count, sizeof(int)), "d_run_count");
    cuda_check(cudaMalloc(&impl_->d_hist, sizeof(int) * 4), "d_hist");
    cuda_check(cudaMalloc(&impl_->d_cands, sizeof(MultiHubCandidate) * kMaxEvalHubs), "d_cands");
    cuda_check(cudaMalloc(&impl_->d_cand_count, sizeof(int)), "d_cand_count");
}

GpuPoolEngine::~GpuPoolEngine() {
    if (!impl_) return;
    cudaSetDevice(device_id_);
    cudaFree(impl_->d_p);
    cudaFree(impl_->d_targets);
    cudaFree(impl_->d_d1);
    cudaFree(impl_->d_d1_count);
    cudaFree(impl_->d_u);
    cudaFree(impl_->d_u_count);
    cudaFree(impl_->d_ht3_keys);
    cudaFree(impl_->d_ht3_meta);
    cudaFree(impl_->d_ht3_count);
    cudaFree(impl_->d_m_idx);
    cudaFree(impl_->d_best_cost);
    cudaFree(impl_->d_direct);
    cudaFree(impl_->d_direct_count);
    cudaFree(impl_->d_semi);
    cudaFree(impl_->d_semi_count);
    cudaFree(impl_->d_hub_keys);
    cudaFree(impl_->d_hub_vals);
    cudaFree(impl_->d_hub_count);
    cudaFree(impl_->d_runs);
    cudaFree(impl_->d_run_count);
    cudaFree(impl_->d_hist);
    cudaFree(impl_->d_cands);
    cudaFree(impl_->d_cand_count);
    delete impl_;
    impl_ = nullptr;
}

bool GpuPoolEngine::harvest_step(
    const std::vector<uint64_t>& pool_vals,
    const std::vector<uint64_t>& rem_targets,
    uint64_t value_limit,
    uint64_t m_lo,
    uint64_t m_hi,
    uint64_t u_max_val,
    int max_m,
    StepHarvestOutput& out) {
    cuda_check(cudaSetDevice(device_id_), "harvest cudaSetDevice");

    out = StepHarvestOutput{};
    const int n_p = std::min<int>(static_cast<int>(pool_vals.size()), kMaxP);
    const int n_t = std::min<int>(static_cast<int>(rem_targets.size()), kMaxTargets);
    if (n_p <= 0 || n_t <= 0) return false;

    cuda_check(cudaMemcpy(impl_->d_p, pool_vals.data(), sizeof(uint64_t) * n_p, cudaMemcpyHostToDevice), "copy d_p");
    cuda_check(cudaMemcpy(impl_->d_targets, rem_targets.data(), sizeof(uint64_t) * n_t, cudaMemcpyHostToDevice), "copy d_targets");

    int zero = 0;
    cuda_check(cudaMemcpy(impl_->d_d1_count, &zero, sizeof(int), cudaMemcpyHostToDevice), "zero d1_count");
    cuda_check(cudaMemcpy(impl_->d_u_count, &zero, sizeof(int), cudaMemcpyHostToDevice), "zero u_count");
    cuda_check(cudaMemcpy(impl_->d_ht3_count, &zero, sizeof(int), cudaMemcpyHostToDevice), "zero ht3_count");
    cuda_check(cudaMemcpy(impl_->d_direct_count, &zero, sizeof(int), cudaMemcpyHostToDevice), "zero direct_count");
    cuda_check(cudaMemcpy(impl_->d_semi_count, &zero, sizeof(int), cudaMemcpyHostToDevice), "zero semi_count");
    cuda_check(cudaMemcpy(impl_->d_hub_count, &zero, sizeof(int), cudaMemcpyHostToDevice), "zero hub_count");
    cuda_check(cudaMemcpy(impl_->d_run_count, &zero, sizeof(int), cudaMemcpyHostToDevice), "zero run_count");
    cuda_check(cudaMemcpy(impl_->d_cand_count, &zero, sizeof(int), cudaMemcpyHostToDevice), "zero cand_count");
    cuda_check(cudaMemset(impl_->d_hist, 0, sizeof(int) * 4), "zero hist");
    std::vector<int> init_bc(static_cast<std::size_t>(n_t), 12);
    cuda_check(cudaMemcpy(impl_->d_best_cost, init_bc.data(), sizeof(int) * n_t, cudaMemcpyHostToDevice), "init best_cost");

    // 1. Build & dedup D1(P)
    {
        int total = n_p * n_p;
        int blk = 256;
        int grd = (total + blk - 1) / blk;
        k_gen_d1<<<grd, blk>>>(impl_->d_p, n_p, value_limit, impl_->d_d1, impl_->d_d1_count);
        cuda_check(cudaGetLastError(), "k_gen_d1");
    }
    int n_d1_raw = 0;
    cuda_check(cudaMemcpy(&n_d1_raw, impl_->d_d1_count, sizeof(int), cudaMemcpyDeviceToHost), "get d1_count");
    if (n_d1_raw > kMaxD1Raw) n_d1_raw = kMaxD1Raw;

    int n_d1 = 0;
    if (n_d1_raw > 0) {
        auto d1_ptr = thrust::device_pointer_cast(impl_->d_d1);
        thrust::sort(thrust::device, d1_ptr, d1_ptr + n_d1_raw, D1Less{});
        auto end_it = thrust::unique(thrust::device, d1_ptr, d1_ptr + n_d1_raw, D1Equal{});
        n_d1 = static_cast<int>(end_it - d1_ptr);
    }
    out.stats.n_d1_total = n_d1;

    // 2. Build & dedup U = D0 U D1 U D2
    {
        int total01 = n_p + n_d1;
        int blk = 256;
        int grd = (total01 + blk - 1) / blk;
        k_emit_d0_d1_to_u<<<grd, blk>>>(
            impl_->d_p, n_p, impl_->d_d1, n_d1, impl_->d_targets, n_t,
            u_max_val, impl_->d_u, impl_->d_u_count);
        cuda_check(cudaGetLastError(), "k_emit_d0_d1_to_u");
    }
    if (n_d1 > 0) {
        int total2 = n_d1 * n_p;
        int blk = 256;
        int grd = (total2 + blk - 1) / blk;
        k_gen_d2_to_u<<<grd, blk>>>(
            impl_->d_p, n_p, impl_->d_d1, n_d1, impl_->d_targets, n_t,
            value_limit, u_max_val, impl_->d_u, impl_->d_u_count);
        cuda_check(cudaGetLastError(), "k_gen_d2_to_u");
    }

    int n_u_raw = 0;
    cuda_check(cudaMemcpy(&n_u_raw, impl_->d_u_count, sizeof(int), cudaMemcpyDeviceToHost), "get u_count");
    if (n_u_raw > kMaxURaw) n_u_raw = kMaxURaw;

    int n_u = 0;
    if (n_u_raw > 0) {
        auto u_ptr = thrust::device_pointer_cast(impl_->d_u);
        thrust::sort(thrust::device, u_ptr, u_ptr + n_u_raw, ULess{});
        auto end_it = thrust::unique(thrust::device, u_ptr, u_ptr + n_u_raw, UEqual{});
        n_u = static_cast<int>(end_it - u_ptr);
        if (n_u > kMaxUDedup) n_u = kMaxUDedup;
    }
    out.stats.n_u_total = n_u;

    // 3. Build 2^25-slot U3 hash table concentrated on [d3_lo, u_max_val]:
    //    U (D0..D2) -> D3_chain (D2 op P, descending) -> D3_tree (D1 op D1, descending)
    const uint64_t d3_lo = (m_lo >> 4);
    cuda_check(cudaMemset(impl_->d_ht3_keys, 0, sizeof(uint64_t) * kHt3Size), "zero ht3_keys");
    if (n_u > 0) {
        int blk = 256;
        int grd = (n_u + blk - 1) / blk;
        k_ht3_insert_u<<<grd, blk>>>(impl_->d_u, n_u, impl_->d_ht3_keys, impl_->d_ht3_meta, impl_->d_ht3_count);
        cuda_check(cudaGetLastError(), "k_ht3_insert_u");
    }
    if (n_u > 0) {
        uint64_t total = static_cast<uint64_t>(n_u) * static_cast<uint64_t>(n_p);
        int blk = 256;
        int grd = static_cast<int>((total + blk - 1ULL) / blk);
        k_ht3_insert_d3_chain<<<grd, blk>>>(
            impl_->d_u, n_u, impl_->d_p, n_p, d3_lo, u_max_val,
            impl_->d_ht3_keys, impl_->d_ht3_meta, impl_->d_ht3_count);
        cuda_check(cudaGetLastError(), "k_ht3_insert_d3_chain");
    }
    if (n_d1 > 0) {
        uint64_t total = static_cast<uint64_t>(n_d1) * static_cast<uint64_t>(n_d1);
        int blk = 256;
        int grd = static_cast<int>((total + blk - 1ULL) / blk);
        k_ht3_insert_d3_tree<<<grd, blk>>>(
            impl_->d_d1, n_d1, d3_lo, u_max_val,
            impl_->d_ht3_keys, impl_->d_ht3_meta, impl_->d_ht3_count);
        cuda_check(cudaGetLastError(), "k_ht3_insert_d3_tree");
    }
    int n_u3 = 0;
    cuda_check(cudaMemcpy(&n_u3, impl_->d_ht3_count, sizeof(int), cudaMemcpyDeviceToHost), "get ht3_count");
    out.stats.n_u3_total = n_u3;

    // Copy D1 and U to host for recipe materialization & M selection
    out.host_d1.resize(static_cast<std::size_t>(n_d1));
    if (n_d1 > 0) {
        cuda_check(cudaMemcpy(out.host_d1.data(), impl_->d_d1, sizeof(D1Entry) * n_d1, cudaMemcpyDeviceToHost), "copy d1 host");
    }
    out.host_u.resize(static_cast<std::size_t>(n_u));
    if (n_u > 0) {
        cuda_check(cudaMemcpy(out.host_u.data(), impl_->d_u, sizeof(UEntry) * n_u, cudaMemcpyDeviceToHost), "copy u host");
    }

    int d1_half_cnt = 0;
    for (int i = 0; i < n_d1; ++i) {
        if (out.host_d1[static_cast<std::size_t>(i)].val >= m_lo &&
            out.host_d1[static_cast<std::size_t>(i)].val <= m_hi) {
            ++d1_half_cnt;
        }
    }
    out.stats.n_d1_half = d1_half_cnt;

    auto it_lo = std::lower_bound(
        out.host_u.begin(), out.host_u.end(), m_lo,
        [](const UEntry& e, uint64_t v) { return e.val < v; });
    auto it_hi = std::upper_bound(
        out.host_u.begin(), out.host_u.end(), m_hi,
        [](uint64_t v, const UEntry& e) { return v < e.val; });

    int lo_idx = static_cast<int>(it_lo - out.host_u.begin());
    int hi_idx = static_cast<int>(it_hi - out.host_u.begin());
    int eff_max_m = std::min(max_m, kMaxMCap);
    int tuple_m_cap = (kMaxHubTuples - 1024) / std::max(1, 3 * n_t);
    if (eff_max_m > tuple_m_cap) eff_max_m = tuple_m_cap;

    // Always include wide-band cheap multipliers (cost <= 1: P and D1 in [m_lo>>2, m_hi<<2])
    // plus full D2 density inside [m_lo, m_hi]!
    const uint64_t wide_lo = std::max<uint64_t>(2ULL, m_lo >> 2);
    const uint64_t wide_hi = (m_hi <= (value_limit >> 2)) ? (m_hi << 2) : value_limit;
    auto it_wlo = std::lower_bound(
        out.host_u.begin(), out.host_u.end(), wide_lo,
        [](const UEntry& e, uint64_t v) { return e.val < v; });
    auto it_whi = std::upper_bound(
        out.host_u.begin(), out.host_u.end(), wide_hi,
        [](uint64_t v, const UEntry& e) { return v < e.val; });
    int wlo_idx = static_cast<int>(it_wlo - out.host_u.begin());
    int whi_idx = static_cast<int>(it_whi - out.host_u.begin());

    std::vector<int32_t> m_indices;
    m_indices.reserve(static_cast<std::size_t>(std::min(eff_max_m, std::max(0, whi_idx - wlo_idx))));
    std::vector<int32_t> d2_cand;
    d2_cand.reserve(static_cast<std::size_t>(std::max(0, hi_idx - lo_idx)));
    for (int i = wlo_idx; i < whi_idx; ++i) {
        if (out.host_u[static_cast<std::size_t>(i)].val < 2ULL) continue;
        if (u_meta_cost(out.host_u[static_cast<std::size_t>(i)].meta) <= 1U) {
            m_indices.push_back(i);
        } else if (i >= lo_idx && i < hi_idx) {
            d2_cand.push_back(i);
        }
    }
    int rem_slots = eff_max_m - static_cast<int>(m_indices.size());
    if (rem_slots > 0 && !d2_cand.empty()) {
        if (static_cast<int>(d2_cand.size()) <= rem_slots) {
            m_indices.insert(m_indices.end(), d2_cand.begin(), d2_cand.end());
        } else {
            double stride = static_cast<double>(d2_cand.size()) / static_cast<double>(rem_slots);
            for (int k = 0; k < rem_slots; ++k) {
                int idx_pick = static_cast<int>(k * stride);
                if (idx_pick >= static_cast<int>(d2_cand.size())) idx_pick = static_cast<int>(d2_cand.size()) - 1;
                m_indices.push_back(d2_cand[static_cast<std::size_t>(idx_pick)]);
            }
        }
    }
    int n_m = static_cast<int>(m_indices.size());
    out.stats.n_m_half = n_m;

    // 4. Direct target hits
    {
        int blk = 64;
        int grd = (n_t + blk - 1) / blk;
        k_check_direct_targets<<<grd, blk>>>(
            impl_->d_targets, n_t, impl_->d_p, n_p, impl_->d_d1, n_d1,
            impl_->d_u, n_u, impl_->d_ht3_keys, impl_->d_ht3_meta, value_limit,
            impl_->d_best_cost, impl_->d_direct, impl_->d_direct_count);
        cuda_check(cudaGetLastError(), "k_check_direct_targets");
    }

    // 5. 4-Quotient enumeration with O(1) U3 lookup
    if (n_m > 0) {
        cuda_check(cudaMemcpy(impl_->d_m_idx, m_indices.data(), sizeof(int32_t) * n_m, cudaMemcpyHostToDevice), "copy m_idx");
        uint64_t total = static_cast<uint64_t>(n_t) * static_cast<uint64_t>(n_m);
        int blk = 256;
        int grd = static_cast<int>((total + blk - 1ULL) / blk);
        k_quotient_enumerate<<<grd, blk>>>(
            impl_->d_targets, n_t, impl_->d_u, impl_->d_m_idx, n_m,
            impl_->d_ht3_keys, impl_->d_ht3_meta, value_limit,
            impl_->d_best_cost, impl_->d_direct, impl_->d_direct_count,
            impl_->d_semi, impl_->d_semi_count,
            impl_->d_hub_keys, impl_->d_hub_vals, impl_->d_hub_count);
        cuda_check(cudaGetLastError(), "k_quotient_enumerate");
    }

    // 6. Resolve semi-hits via NN_U / P-div
    int n_semi = 0;
    cuda_check(cudaMemcpy(&n_semi, impl_->d_semi_count, sizeof(int), cudaMemcpyDeviceToHost), "get semi_count");
    if (n_semi > kMaxSemiHits) n_semi = kMaxSemiHits;
    out.stats.n_semi_hits = n_semi;
    if (n_semi > 0) {
        int blk = 256;
        int grd = (n_semi + blk - 1) / blk;
        k_resolve_semi_hits<<<grd, blk>>>(
            impl_->d_semi, n_semi, impl_->d_p, n_p, impl_->d_u, n_u,
            impl_->d_ht3_keys, impl_->d_ht3_meta, value_limit,
            impl_->d_best_cost, impl_->d_direct, impl_->d_direct_count);
        cuda_check(cudaGetLastError(), "k_resolve_semi_hits");
    }

    // 7. Sort hub tuples and harvest multi-target hubs (overflow-free 2M-run scan)
    int n_hub = 0;
    cuda_check(cudaMemcpy(&n_hub, impl_->d_hub_count, sizeof(int), cudaMemcpyDeviceToHost), "get hub_count");
    if (n_hub > kMaxHubTuples) n_hub = kMaxHubTuples;
    out.stats.n_hub_tuples = n_hub;

    if (n_hub >= 2 && n_t >= 2) {
        auto k_ptr = thrust::device_pointer_cast(impl_->d_hub_keys);
        auto v_ptr = thrust::device_pointer_cast(impl_->d_hub_vals);
        thrust::sort_by_key(thrust::device, k_ptr, k_ptr + n_hub, v_ptr);

        int blk = 256;
        int grd = (n_hub + blk - 1) / blk;
        k_scan_hub_runs<<<grd, blk>>>(
            impl_->d_hub_keys, impl_->d_hub_vals, n_hub,
            impl_->d_targets, impl_->d_u, impl_->d_ht3_keys, impl_->d_ht3_meta,
            impl_->d_runs, impl_->d_run_count, impl_->d_hist);
        cuda_check(cudaGetLastError(), "k_scan_hub_runs");

        int hist[4] = {0, 0, 0, 0};
        cuda_check(cudaMemcpy(hist, impl_->d_hist, sizeof(int) * 4, cudaMemcpyDeviceToHost), "get hist");
        out.stats.hist_2t = hist[0];
        out.stats.hist_3t = hist[1];
        out.stats.hist_4t_plus = hist[2];

        int n_runs = 0;
        cuda_check(cudaMemcpy(&n_runs, impl_->d_run_count, sizeof(int), cudaMemcpyDeviceToHost), "get run_count");
        if (n_runs > kMaxHubRuns) n_runs = kMaxHubRuns;

        if (n_runs > 0) {
            auto r_ptr = thrust::device_pointer_cast(impl_->d_runs);
            thrust::sort(thrust::device, r_ptr, r_ptr + n_runs, HubRunPrioDesc{});
            int n_eval = std::min(n_runs, kMaxEvalHubs);

            int grd2 = (n_eval + blk - 1) / blk;
            k_eval_multi_hubs<<<grd2, blk>>>(
                impl_->d_runs, n_eval, impl_->d_hub_vals, impl_->d_targets,
                impl_->d_p, n_p, impl_->d_u, n_u, impl_->d_ht3_keys, impl_->d_ht3_meta,
                value_limit, impl_->d_cands, impl_->d_cand_count);
            cuda_check(cudaGetLastError(), "k_eval_multi_hubs");
        }
    }

    // 8. Collect top direct hits
    int n_direct = 0;
    cuda_check(cudaMemcpy(&n_direct, impl_->d_direct_count, sizeof(int), cudaMemcpyDeviceToHost), "get direct_count");
    if (n_direct > kMaxDirectHits) n_direct = kMaxDirectHits;
    if (n_direct > 0) {
        auto d_ptr = thrust::device_pointer_cast(impl_->d_direct);
        thrust::sort(thrust::device, d_ptr, d_ptr + n_direct, DirectHitLess{});
        int keep = std::min(n_direct, 256);
        out.direct_hits.resize(static_cast<std::size_t>(keep));
        cuda_check(cudaMemcpy(out.direct_hits.data(), impl_->d_direct,
                              sizeof(DirectHitCandidate) * keep, cudaMemcpyDeviceToHost), "copy direct_hits");
    }

    // 9. Collect top multi-target hubs
    int n_cands = 0;
    cuda_check(cudaMemcpy(&n_cands, impl_->d_cand_count, sizeof(int), cudaMemcpyDeviceToHost), "get cand_count");
    if (n_cands > kMaxEvalHubs) n_cands = kMaxEvalHubs;
    if (n_cands > 0) {
        auto c_ptr = thrust::device_pointer_cast(impl_->d_cands);
        thrust::sort(thrust::device, c_ptr, c_ptr + n_cands, MultiHubLess{});
        int keep = std::min(n_cands, 128);
        out.multi_hubs.resize(static_cast<std::size_t>(keep));
        cuda_check(cudaMemcpy(out.multi_hubs.data(), impl_->d_cands,
                              sizeof(MultiHubCandidate) * keep, cudaMemcpyDeviceToHost), "copy multi_hubs");
    }

    return true;
}

}  // namespace stamppool
