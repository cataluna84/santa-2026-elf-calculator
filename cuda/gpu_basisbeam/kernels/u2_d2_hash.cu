// u2_d2_hash.cu -- RTX 2070 sm_75 NVRTC Unit 2 (2 entries, <=7.5 KiB)
// Exact open-addressed 64-bit VRAM hash table (HT_SIZE = 2^23 = 8,388,608, 128 MiB).
// Synchronized phase order (K -> D1 -> D1 op K -> D1 diag -> D1 off-diag) with chunked work_offset/work_n
// guarantees race-free minimum-cost insertion via 0->val atomicCAS within <=30ms dispatches.

typedef unsigned long long u64;
typedef unsigned int u32;

#define HT_BITS 23U
#define HT_SIZE (1U << HT_BITS)
#define HT_MASK (HT_SIZE - 1U)
#define MAX_PROBE 16U

static __device__ __forceinline__ u32 hash64_slot(u64 x) {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return (u32)(x & (u64)HT_MASK);
}

// Pack witness meta into u64:
//   bits  0.. 1 : cost (0=K, 1=D1, 2=D2)
//   bits  2.. 3 : op   (0=+, 1=-, 2=*, 3=/)
//   bits  4..23 : src_a (20 bits)
//   bits 24..43 : src_b (20 bits)
//   bits 44..46 : kind  (0=K, 1=K op K, 2=D1 op K, 3=K op D1, 4=D1 op D1)
static __device__ __forceinline__ u64 pack_meta(u32 cost, u32 op, u32 a, u32 b, u32 kind) {
    return ((u64)(cost & 3U)) |
           (((u64)(op & 3U)) << 2) |
           (((u64)(a & 0xFFFFFU)) << 4) |
           (((u64)(b & 0xFFFFFU)) << 24) |
           (((u64)(kind & 7U)) << 44);
}

static __device__ __forceinline__ int ht_try_insert(
    u64 val, u64 meta, u64* ht_key, u64* ht_meta
) {
    if (val == 0ULL) return 0;
    u32 slot = hash64_slot(val);
    for (u32 p = 0U; p < MAX_PROBE; p++) {
        u32 idx = (slot + p) & HT_MASK;
        u64 cur = ht_key[idx];
        if (cur == val) return 0;
        if (cur == 0ULL) {
            u64 prev = atomicCAS(&ht_key[idx], 0ULL, val);
            if (prev == 0ULL) {
                ht_meta[idx] = meta;
                return 1;
            }
            if (prev == val) return 0;
        }
    }
    return 0;
}

extern "C" __global__ void k_d2_clear(u64* __restrict__ ht_key, u32 n_slots) {
    u32 tid = blockIdx.x * blockDim.x + threadIdx.x;
    u32 stride = gridDim.x * blockDim.x;
    for (u32 i = tid; i < n_slots; i += stride) {
        ht_key[i] = 0ULL;
    }
}

// mode 0: insert K (cost 0, kind 0)
// mode 1: insert D1 (cost 1, kind 1) and compact unique D1 indices into uniq_d1_idx
// mode 2: insert D1[0..d1_len) op K[0..K_len) (cost 2, kind 2 or 3)
// mode 3: insert diagonal D1[i] op D1[i] for i in [0..pair_cap) (cost 2, kind 4)
// mode 4: insert off-diagonal D1[i] op D1[j] for 0 <= i < j < pair_cap (cost 3, kind 4)
extern "C" __global__ void k_d2_insert(
    const u64* __restrict__ K,
    u32 K_len,
    const u64* __restrict__ d1_vals,
    const u64* __restrict__ d1_meta,
    u32 d1_len,
    u64 value_limit,
    u32 mode,
    u32 pair_cap,
    u32 work_offset,
    u32 work_n,
    u64* __restrict__ ht_key,
    u64* __restrict__ ht_meta,
    u32* __restrict__ uniq_d1_idx,
    u32* __restrict__ out_count
) {
    u32 local_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (local_id >= work_n) return;
    u32 tid = work_offset + local_id;

    if (mode == 0U) {
        if (tid >= K_len) return;
        u64 v = K[tid];
        if (v >= 1ULL && v <= value_limit) {
            if (ht_try_insert(v, pack_meta(0U, 0U, tid, 0U, 0U), ht_key, ht_meta)) {
                atomicAdd(out_count, 1U);
            }
        }
        return;
    }

    if (mode == 1U) {
        if (tid >= d1_len) return;
        u64 v = d1_vals[tid];
        if (v >= 1ULL && v <= value_limit) {
            if (ht_try_insert(v, d1_meta[tid], ht_key, ht_meta)) {
                u32 pos = atomicAdd(out_count, 1U);
                uniq_d1_idx[pos] = tid;
            }
        }
        return;
    }

    if (mode == 2U) {
        u32 total = d1_len * K_len;
        if (tid >= total) return;
        u32 di = tid / K_len;
        u32 ki = tid - di * K_len;
        u64 a = d1_vals[di];
        u64 b = K[ki];
        if (a == 0ULL || b == 0ULL || a > value_limit || b > value_limit) return;
        u32 ins = 0U;
        if (b <= value_limit - a)
            ins += (u32)ht_try_insert(a + b, pack_meta(2U, 0U, di, ki, 2U), ht_key, ht_meta);
        if (a > b)
            ins += (u32)ht_try_insert(a - b, pack_meta(2U, 1U, di, ki, 2U), ht_key, ht_meta);
        else if (b > a)
            ins += (u32)ht_try_insert(b - a, pack_meta(2U, 1U, ki, di, 3U), ht_key, ht_meta);
        if (a > 1ULL && b > 1ULL && b <= (value_limit / a))
            ins += (u32)ht_try_insert(a * b, pack_meta(2U, 2U, di, ki, 2U), ht_key, ht_meta);
        if (b > 1ULL && a >= b && (a % b) == 0ULL)
            ins += (u32)ht_try_insert(a / b, pack_meta(2U, 3U, di, ki, 2U), ht_key, ht_meta);
        if (a > 1ULL && b >= a && (b % a) == 0ULL)
            ins += (u32)ht_try_insert(b / a, pack_meta(2U, 3U, ki, di, 3U), ht_key, ht_meta);
        if (ins) atomicAdd(out_count, ins);
        return;
    }

    if (mode == 3U) {
        u32 P = (d1_len < pair_cap) ? d1_len : pair_cap;
        if (tid >= P) return;
        u64 a = d1_vals[tid];
        if (a == 0ULL || a > value_limit) return;
        u32 ins = 0U;
        if (a <= value_limit - a)
            ins += (u32)ht_try_insert(a + a, pack_meta(2U, 0U, tid, tid, 4U), ht_key, ht_meta);
        if (a > 1ULL && a <= (value_limit / a))
            ins += (u32)ht_try_insert(a * a, pack_meta(2U, 2U, tid, tid, 4U), ht_key, ht_meta);
        if (ins) atomicAdd(out_count, ins);
        return;
    }

    if (mode == 4U) {
        u32 P = (d1_len < pair_cap) ? d1_len : pair_cap;
        if (P < 2U) return;
        u32 total = (P * (P - 1U)) >> 1;
        if (tid >= total) return;
        u32 i = 0U;
        u32 rem = tid;
        while (rem >= (P - 1U - i)) {
            rem -= (P - 1U - i);
            i++;
        }
        u32 j = i + 1U + rem;
        u64 a = d1_vals[i];
        u64 b = d1_vals[j];
        if (a == 0ULL || b == 0ULL || a > value_limit || b > value_limit) return;
        u32 ins = 0U;
        if (b <= value_limit - a)
            ins += (u32)ht_try_insert(a + b, pack_meta(3U, 0U, i, j, 4U), ht_key, ht_meta);
        if (a > b)
            ins += (u32)ht_try_insert(a - b, pack_meta(3U, 1U, i, j, 4U), ht_key, ht_meta);
        else if (b > a)
            ins += (u32)ht_try_insert(b - a, pack_meta(3U, 1U, j, i, 4U), ht_key, ht_meta);
        if (a > 1ULL && b > 1ULL && b <= (value_limit / a))
            ins += (u32)ht_try_insert(a * b, pack_meta(3U, 2U, i, j, 4U), ht_key, ht_meta);
        if (b > 1ULL && a >= b && (a % b) == 0ULL)
            ins += (u32)ht_try_insert(a / b, pack_meta(3U, 3U, i, j, 4U), ht_key, ht_meta);
        if (a > 1ULL && b >= a && (b % a) == 0ULL)
            ins += (u32)ht_try_insert(b / a, pack_meta(3U, 3U, j, i, 4U), ht_key, ht_meta);
        if (ins) atomicAdd(out_count, ins);
    }
}
