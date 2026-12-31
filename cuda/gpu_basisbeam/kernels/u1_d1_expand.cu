// u1_d1_expand.cu -- RTX 2070 sm_75 NVRTC Unit 1 (2 entries, <=7.5 KiB)
// Entry 1: k_d1_expand -- expands live virtual set K (|K| <= 58) into exact bounded D1(K).
// Entry 2: k_ht_batch_lookup -- batch exact lookup of query values in the 2^23 VRAM D2 hash table.

typedef unsigned long long u64;
typedef unsigned int u32;

#define HT_BITS 23U
#define HT_SIZE (1U << HT_BITS)
#define HT_MASK (HT_SIZE - 1U)
#define MAX_PROBE 16U

static __device__ __forceinline__ u32 hash64_slot(u64 x) {
    x ^= x >> 30; x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27; x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return (u32)(x & (u64)HT_MASK);
}

static __device__ __forceinline__ u64 pack_meta(u32 cost, u32 op, u32 a, u32 b, u32 kind) {
    return ((u64)(cost & 3U)) |
           (((u64)(op & 3U)) << 2) |
           (((u64)(a & 0xFFFFFU)) << 4) |
           (((u64)(b & 0xFFFFFU)) << 24) |
           (((u64)(kind & 7U)) << 44);
}

static __device__ __forceinline__ void emit_d1(
    u64 val, u32 op, u32 ia, u32 ib, u32 max_d1,
    u64* d1_vals, u64* d1_meta, u32* d1_count
) {
    u32 idx = atomicAdd(d1_count, 1U);
    if (idx < max_d1) {
        d1_vals[idx] = val;
        d1_meta[idx] = pack_meta(1U, op, ia, ib, 1U);
    }
}

extern "C" __global__ void k_d1_expand(
    const u64* __restrict__ K,
    u32 K_len,
    u64 value_limit,
    u32 max_d1,
    u64* __restrict__ d1_vals,
    u64* __restrict__ d1_meta,
    u32* __restrict__ d1_count
) {
    u32 tid = blockIdx.x * blockDim.x + threadIdx.x;
    u32 total_pairs = (K_len * (K_len + 1U)) >> 1;
    if (tid >= total_pairs) return;

    u32 i = 0U, rem = tid;
    while (rem >= (K_len - i)) {
        rem -= (K_len - i);
        i++;
    }
    u32 j = i + rem;

    u64 a = K[i], b = K[j];
    if (a == 0ULL || b == 0ULL || a > value_limit || b > value_limit) return;

    if (b <= value_limit - a) {
        emit_d1(a + b, 0U, i, j, max_d1, d1_vals, d1_meta, d1_count);
    }
    if (a > b) {
        emit_d1(a - b, 1U, i, j, max_d1, d1_vals, d1_meta, d1_count);
    } else if (b > a) {
        emit_d1(b - a, 1U, j, i, max_d1, d1_vals, d1_meta, d1_count);
    }
    if (a > 1ULL && b > 1ULL && b <= (value_limit / a)) {
        emit_d1(a * b, 2U, i, j, max_d1, d1_vals, d1_meta, d1_count);
    }
    if (i == j) {
        if (i == 0U && a > 1ULL) {
            emit_d1(1ULL, 3U, 0U, 0U, max_d1, d1_vals, d1_meta, d1_count);
        }
    } else {
        if (b > 1ULL && a >= b && (a % b) == 0ULL) {
            emit_d1(a / b, 3U, i, j, max_d1, d1_vals, d1_meta, d1_count);
        }
        if (a > 1ULL && b >= a && (b % a) == 0ULL) {
            emit_d1(b / a, 3U, j, i, max_d1, d1_vals, d1_meta, d1_count);
        }
    }
}

// Batch lookup: for each q in queries[0..n_q), writes exact ht_meta if found, else 0xFFFFFFFFFFFFFFFFULL.
extern "C" __global__ void k_ht_batch_lookup(
    const u64* __restrict__ queries,
    u32 n_q,
    const u64* __restrict__ ht_key,
    const u64* __restrict__ ht_meta,
    u64* __restrict__ out_meta
) {
    u32 tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_q) return;
    u64 val = queries[tid];
    if (val == 0ULL) {
        out_meta[tid] = 0xFFFFFFFFFFFFFFFFULL;
        return;
    }
    u32 slot = hash64_slot(val);
    for (u32 p = 0U; p < MAX_PROBE; p++) {
        u32 idx = (slot + p) & HT_MASK;
        u64 k = ht_key[idx];
        if (k == val) {
            out_meta[tid] = ht_meta[idx];
            return;
        }
        if (k == 0ULL) break;
    }
    out_meta[tid] = 0xFFFFFFFFFFFFFFFFULL;
}
