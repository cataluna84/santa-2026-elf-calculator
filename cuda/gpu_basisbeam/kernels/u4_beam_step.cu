// u4_beam_step.cu -- RTX 2070 sm_75 NVRTC Unit 4 (2 entries, <=7.5 KiB)
// GPU-native beam candidate selection (with deterministic temperature jitter & Zobrist
// deduplication) and register-exact/relaxed state transition committing [op, i, j, d].

typedef unsigned long long u64;
typedef unsigned int u32;
typedef unsigned char u8;

#define MAX_VREGS 64U
#define MAX_OPS   512U

static __device__ __forceinline__ u64 splitmix64(u64 x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

// Kernel 1: apply deterministic jitter + soft-register pressure penalty, write ranked keys
extern "C" __global__ void k_beam_score_jitter(
    const int* __restrict__ raw_scores,
    const u64* __restrict__ cand_vals,
    u32 n_cand,
    u32 cur_live_len,
    u32 soft_reg_cap,
    u32 reg_penalty_q4,
    u32 jitter_amp,
    u64 seed,
    int* __restrict__ adj_scores,
    u64* __restrict__ cand_zobrist
) {
    u32 tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_cand) return;
    int sc = raw_scores[tid];
    u64 v = cand_vals[tid];
    if (cur_live_len >= soft_reg_cap) {
        u32 over = (cur_live_len + 1U) - soft_reg_cap;
        sc -= (int)(over * reg_penalty_q4);
    }
    u64 h = splitmix64(v ^ seed ^ ((u64)tid << 32));
    if (jitter_amp > 0U) {
        int j = (int)(h % (u64)(2U * jitter_amp + 1U)) - (int)jitter_amp;
        sc += j;
    }
    adj_scores[tid] = sc;
    cand_zobrist[tid] = h;
}

// Kernel 2: commit chosen (src_state -> dst_state) transition completely in VRAM.
// Each block handles one output beam slot b in [0, n_commit).
// Enforces virtual register cap V_max (48 for hard-feasible, 58 for relaxed archive)
// by overwriting slot d = evict_slot when K_len == V_max (preserving read-before-write).
extern "C" __global__ void k_beam_commit(
    const u64* __restrict__ in_K,          // [B_in * MAX_VREGS]
    const u32* __restrict__ in_K_len,      // [B_in]
    const u32* __restrict__ in_prog,       // [B_in * MAX_OPS] packed (op,i,j,d)
    const u32* __restrict__ in_prog_len,   // [B_in]
    const u32* __restrict__ in_cov_mask,   // [B_in]
    const u8*  __restrict__ in_costs,      // [B_in * 32]
    const u32* __restrict__ sel_src_state, // [n_commit]
    const u64* __restrict__ sel_val,       // [n_commit]
    const u64* __restrict__ sel_meta,      // [n_commit]
    const u32* __restrict__ sel_evict_reg, // [n_commit] (unused if K_len < V_max)
    const u8*  __restrict__ sel_new_costs, // [n_commit * 32]
    const u64* __restrict__ targets,       // [n_targets]
    u32 n_targets,
    u32 V_max,
    u32 n_commit,
    u64* __restrict__ out_K,               // [n_commit * MAX_VREGS]
    u32* __restrict__ out_K_len,           // [n_commit]
    u32* __restrict__ out_prog,            // [n_commit * MAX_OPS]
    u32* __restrict__ out_prog_len,        // [n_commit]
    u32* __restrict__ out_cov_mask,        // [n_commit]
    u8*  __restrict__ out_costs            // [n_commit * 32]
) {
    u32 b = blockIdx.x;
    u32 t = threadIdx.x;
    if (b >= n_commit) return;

    u32 src = sel_src_state[b];
    u32 klen = in_K_len[src];
    u32 plen = in_prog_len[src];
    u64 val  = sel_val[b];
    u64 meta = sel_meta[b];
    u32 op = (u32)((meta >> 2) & 3ULL);
    u32 ia = (u32)((meta >> 4) & 0xFFFFFU);
    u32 ib = (u32)((meta >> 24) & 0xFFFFFU);

    u32 dst_reg = (klen < V_max) ? klen : sel_evict_reg[b];
    u32 new_klen = (klen < V_max) ? (klen + 1U) : klen;

    for (u32 i = t; i < MAX_VREGS; i += blockDim.x) {
        u64 kv = (i < klen) ? in_K[src * MAX_VREGS + i] : 0ULL;
        if (i == dst_reg) kv = val;
        out_K[b * MAX_VREGS + i] = kv;
    }

    for (u32 i = t; i < plen; i += blockDim.x) {
        out_prog[b * MAX_OPS + i] = in_prog[src * MAX_OPS + i];
    }

    if (t < 32U) {
        u8 nc = (t < n_targets) ? sel_new_costs[b * 32U + t] : (u8)7U;
        if (t < n_targets && targets[t] == val) nc = (u8)0U;
        out_costs[b * 32U + t] = nc;
    }

    if (t == 0U) {
        if (plen < MAX_OPS) {
            u32 packed = (op & 0xFFU) | ((ia & 0xFFU) << 8) | ((ib & 0xFFU) << 16) | ((dst_reg & 0xFFU) << 24);
            out_prog[b * MAX_OPS + plen] = packed;
            out_prog_len[b] = plen + 1U;
        } else {
            out_prog_len[b] = plen;
        }
        out_K_len[b] = new_klen;
        u32 mask = in_cov_mask[src];
        for (u32 m = 0U; m < n_targets; m++) {
            if (targets[m] == val) mask |= (1U << m);
        }
        out_cov_mask[b] = mask;
    }
}
