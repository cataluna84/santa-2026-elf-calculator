// u3_mt_probe.cu -- RTX 2070 sm_75 NVRTC Unit 3 (2 entries, <=7.5 KiB)
// Warp-per-candidate multi-target probe: D1/D2, QR, Overshoot-QR, Bilinear Shifts,
// and Small-Divisor Lift (T*d <= VL, d in {2,3,4,5,6,8,9,10,12,16}).

typedef unsigned long long u64;
typedef unsigned int u32;
typedef unsigned char u8;

#define HT_BITS 23U
#define HT_SIZE (1U << HT_BITS)
#define HT_MASK (HT_SIZE - 1U)
#define MAX_PROBE 16U
#define COST_INF 7U

static __device__ __forceinline__ u32 hash64_slot(u64 x) {
    x ^= x >> 30; x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27; x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return (u32)(x & (u64)HT_MASK);
}

static __device__ __forceinline__ u32 ht_cost(
    u64 val, const u64* __restrict__ hk, const u64* __restrict__ hm
) {
    if (val == 0ULL) return 9U;
    u32 s = hash64_slot(val);
    for (u32 p = 0U; p < MAX_PROBE; p++) {
        u32 idx = (s + p) & HT_MASK;
        u64 k = hk[idx];
        if (k == val) return (u32)(hm[idx] & 3ULL);
        if (k == 0ULL) return 9U;
    }
    return 9U;
}

static __device__ __forceinline__ u32 probe_1op(
    u64 T, u64 v, u64 VL, const u64* __restrict__ hk, const u64* __restrict__ hm
) {
    if (v == T) return 0U;
    u32 best = COST_INF, c;
    c = 1U + ht_cost((T > v) ? (T - v) : (v - T), hk, hm);
    if (c < best) best = c;
    if (T <= VL - v) {
        c = 1U + ht_cost(T + v, hk, hm);
        if (c < best) best = c;
    }
    if (v > 1ULL && (T % v) == 0ULL) {
        c = 1U + ht_cost(T / v, hk, hm);
        if (c < best) best = c;
    }
    if (T > 1ULL && (v % T) == 0ULL) {
        c = 1U + ht_cost(v / T, hk, hm);
        if (c < best) best = c;
    }
    if (v > 1ULL && T <= (VL / v)) {
        c = 1U + ht_cost(T * v, hk, hm);
        if (c < best) best = c;
    }
    return best;
}

static __device__ __forceinline__ u32 probe_qr(
    u64 T, u64 v, u64 VL, const u64* __restrict__ hk, const u64* __restrict__ hm
) {
    u32 best = COST_INF;
    if (v < 2ULL) return best;
    u64 q = T / v, r = T % v;
    if (q >= 2ULL && r >= 1ULL) {
        u32 cq = ht_cost(q, hk, hm);
        if (cq <= 2U) {
            u32 c = 2U + cq + ht_cost(r, hk, hm);
            if (c < best) best = c;
        }
    }
    if (r >= 1ULL) {
        u64 q2 = q + 1ULL, r2 = v - r;
        if (q2 >= 2ULL && q2 <= (VL / v)) {
            u32 cq2 = ht_cost(q2, hk, hm);
            if (cq2 <= 2U) {
                u32 c = 2U + cq2 + ht_cost(r2, hk, hm);
                if (c < best) best = c;
            }
        }
    }
    return best;
}

extern "C" __global__ void k_mt_probe(
    const u64* __restrict__ cand_vals, const u64* __restrict__ cand_meta,
    u32 tile_offset, u32 tile_n,
    const u64* __restrict__ targets, const u8* __restrict__ old_costs,
    u32 n_targets, u32 covered_mask, u64 VL,
    const u64* __restrict__ hi_anchors, u32 n_hi,
    u32 flags, u32 div_bonus, u64 seed,
    const u64* __restrict__ hk, const u64* __restrict__ hm,
    int* __restrict__ out_scores, u8* __restrict__ out_new_costs,
    u32* __restrict__ out_direct_hits
) {
    u32 cl = blockIdx.x, lane = threadIdx.x;
    if (cl >= tile_n || lane >= 32U) return;
    u32 ci = tile_offset + cl;
    u64 v = cand_vals[ci];
    // Skip values already present in K (cost 0 in hash table) so top-K never fills with duplicates
    if (ht_cost(v, hk, hm) == 0U) {
        if (lane == 0U) { out_scores[ci] = -1000000000; out_direct_hits[ci] = 0U; }
        if (lane < n_targets) out_new_costs[ci * 32U + lane] = old_costs[lane];
        return;
    }
    u32 op = (u32)((cand_meta[ci] >> 2) & 3ULL);

    u32 new_c = COST_INF, old_c = COST_INF, hit_bit = 0U;
    int lsc = 0;

    if (lane < n_targets) {
        old_c = (u32)old_costs[lane];
        if ((covered_mask >> lane) & 1U) {
            new_c = 0U;
        } else {
            u64 T = targets[lane];
            u32 best = probe_1op(T, v, VL, hk, hm);
            if (best == 0U) hit_bit = 1U;
            if (best > 2U) {
                u32 cqr = probe_qr(T, v, VL, hk, hm);
                if (cqr < best) best = cqr;
            }
            if (best > 2U && n_hi > 0U) {
                for (u32 hi = 0U; hi < n_hi; hi++) {
                    u64 H = hi_anchors[hi];
                    if (H == 0ULL || H == T) continue;
                    u32 cs = 1U + probe_1op((T > H) ? (T - H) : (H - T), v, VL, hk, hm);
                    if (cs < best) best = cs;
                    if (T <= VL - H) {
                        u32 cs2 = 1U + probe_1op(T + H, v, VL, hk, hm);
                        if (cs2 < best) best = cs2;
                    }
                }
            }
            if ((flags & 2U) && best > 2U) {
                const u32 LIFTS[10] = {2U, 3U, 4U, 5U, 6U, 8U, 9U, 10U, 12U, 16U};
                for (u32 li = 0U; li < 10U; li++) {
                    u64 d = (u64)LIFTS[li];
                    if (T > VL / d) continue;
                    u32 cd = ht_cost(d, hk, hm);
                    if (cd > 2U) continue;
                    u64 L = T * d;
                    u32 cl1 = 1U + cd + probe_1op(L, v, VL, hk, hm);
                    if (cl1 < best) best = cl1;
                    if (cl1 > 3U) {
                        u32 clq = 1U + cd + probe_qr(L, v, VL, hk, hm);
                        if (clq < best) best = clq;
                    }
                }
            }
            new_c = (best < COST_INF) ? best : COST_INF;
            u32 gain = (old_c > new_c) ? (old_c - new_c) : 0U;
            if (new_c == 0U) lsc = 2000;
            else if (new_c == 1U) lsc = (int)(gain * 40U) + 1200;
            else if (new_c == 2U) lsc = (int)(gain * 30U) + 600;
            else if (new_c < COST_INF) lsc = (int)(gain * 25U) + 200;
            else if (v >= 2ULL && v < T) {
                u64 q = T / v, r = T % v;
                u64 rm = (r < (v - r)) ? r : (v - r);
                int qb = 64 - __clzll(q | 1ULL);
                int rb = 64 - __clzll(rm | 1ULL);
                int tb = 64 - __clzll(T | 1ULL);
                int red = tb - ((qb > rb) ? qb : rb);
                if (red > 0) lsc = red;
                if (v >= 1024ULL && (rm << 8) < v) lsc += 18;
            }
        }
        out_new_costs[ci * 32U + lane] = (u8)((new_c < old_c) ? new_c : old_c);
    }

    int agg = lsc;
    u32 hits = hit_bit;
    for (int off = 16; off > 0; off >>= 1) {
        int o = __shfl_down_sync(0xFFFFFFFFU, agg, off);
        u32 oh = __shfl_down_sync(0xFFFFFFFFU, hits, off);
        if (flags & 1U) agg += o;
        else if (o > agg) agg = o;
        hits += oh;
    }
    if (lane == 0U) {
        if (op == 3U && v > 1ULL) agg += (int)div_bonus;
        u64 h = (v ^ seed) * 0x9e3779b97f4a7c15ULL;
        out_scores[ci] = (agg << 4) + (int)((h >> 60) & 0xFU);
        out_direct_hits[ci] = hits;
    }
}

extern "C" __global__ void k_score_reduce(
    const int* __restrict__ scores, u32 n_cand, u32 K_out,
    int* __restrict__ top_scores, u32* __restrict__ top_indices
) {
    if (blockIdx.x != 0U || threadIdx.x != 0U) return;
    u32 lim = (K_out <= 64U) ? K_out : 64U;
    for (u32 k = 0U; k < lim; k++) {
        top_scores[k] = -2147483647;
        top_indices[k] = 0xFFFFFFFFU;
    }
    for (u32 i = 0U; i < n_cand; i++) {
        int sc = scores[i];
        if (sc <= top_scores[lim - 1U]) continue;
        u32 pos = lim - 1U;
        while (pos > 0U && sc > top_scores[pos - 1U]) {
            top_scores[pos] = top_scores[pos - 1U];
            top_indices[pos] = top_indices[pos - 1U];
            pos--;
        }
        top_scores[pos] = sc;
        top_indices[pos] = i;
    }
}
