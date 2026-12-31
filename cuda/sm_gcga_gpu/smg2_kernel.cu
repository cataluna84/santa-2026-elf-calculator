// SM-GCGA: grand-canonical value-set annealing in Turing shared memory.
// One 128-thread block = one replica (< 12 KB dynamic shared => 4 replicas/SM).
// Slots are always compact and topologically ordered (operands < slot), and slot
// order is the instruction order, so register pressure is exact at every step.
// The committed state lives in `states` (DRAM); a move edits the shared copy and
// a rejection simply reloads it. Layout is mirrored in engine.py.

typedef unsigned char u8;
typedef unsigned short u16;
typedef unsigned int u32;
typedef unsigned long long u64;
typedef long long i64;

constexpr int NV = 256;      // slots; index 255 is the empty hash marker
constexpr int NMAX = 250;
constexpr int HT = 1024;
constexpr int T = 128;
constexpr int NTABU = 16;
constexpr int MAXU = 8;      // max users re-derived by one eliminate/replace
constexpr int NPAR = 8, NOUT = 24;
constexpr int OP_ADD = 0, OP_SUB = 1, OP_MUL = 2, OP_DIV = 3;
constexpr u32 NOKEY = 0xFFFFFFFFu;

constexpr int H_LIM = 0, H_RNG = 8, H_TABU = 16, H_N = 144, H_S = 148, H_OPS = 152,
              H_PEAK = 156, H_TPOS = 160, H_BOPS = 164, H_BPEAK = 168;
constexpr int O_VAL = 192;
constexpr int O_RA = O_VAL + NV * 8;
constexpr int O_RB = O_RA + NV;
constexpr int O_OPT = O_RB + NV;       // op | tgt << 2
constexpr int PERSIST = O_OPT + NV;    // 3008
constexpr int O_REFC = PERSIST;        // u8 committed refcounts (saturated)
constexpr int O_KILL = O_REFC + NV;    // u8
constexpr int O_NEW = O_KILL + NV;     // u8 new index
constexpr int O_HASH = O_NEW + NV;     // u8 x HT
constexpr int O_SC = O_HASH + HT;      // u32 x NV
constexpr int O_DBK = O_SC + NV * 4;   // u32 x NV
constexpr int O_TV = O_DBK + NV * 4;   // i64 x NV repack scratch / candidate pool
constexpr int O_TR = O_TV + NV * 8;    // u8 x 3NV
constexpr int O_USR = O_TR + NV * 3;   // u8 x 16
constexpr int O_WS = O_USR + 16;       // int x 8
constexpr int O_FL = O_WS + 32;
constexpr int F_MV = 0, F_V = 1, F_FAIL = 2, F_KEY = 3, F_CNT = 4, F_KILLS = 5, F_ANY = 6, F_PK = 7,
              F_TAKE = 8, F_HDIRTY = 9, F_P = 10, F_Q = 11, F_STOP = 12, F_SNAP = 13, F_S0 = 14,
              F_HASW = 15, F_R = 16, F_MINU = 17, F_WI = 18, F_WJ = 19, F_WO = 20, F_NMV = 24;
constexpr int SHBYTES = O_FL + 26 * 4;

__device__ __forceinline__ u8* shm() { extern __shared__ __align__(16) u8 sm[]; return sm; }
#define SI(o) (*(volatile int*)(shm() + (o)))
#define SI64(o) (*(volatile i64*)(shm() + (o)))
#define SU64(o) (*(volatile u64*)(shm() + (o)))
#define FL(x) (((volatile int*)(shm() + O_FL))[x])
#define FLP(x) ((u32*)(shm() + O_FL) + (x))
#define VAL ((i64*)(shm() + O_VAL))
#define RA ((u8*)(shm() + O_RA))
#define RB ((u8*)(shm() + O_RB))
#define OPT ((u8*)(shm() + O_OPT))
#define REFC ((u8*)(shm() + O_REFC))
#define KILL ((u8*)(shm() + O_KILL))
#define NEWI ((u8*)(shm() + O_NEW))
#define HASH ((u8*)(shm() + O_HASH))
#define SC ((u32*)(shm() + O_SC))
#define DBK ((u32*)(shm() + O_DBK))
#define TV ((i64*)(shm() + O_TV))
#define TR ((u8*)(shm() + O_TR))
#define USR ((u8*)(shm() + O_USR))
#define WS ((int*)(shm() + O_WS))
#define SYNC __syncthreads()
#define imin(a, b) ((a) < (b) ? (a) : (b))
#define imax(a, b) ((a) > (b) ? (a) : (b))

__device__ __forceinline__ u64 mix64(u64 x) {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}
struct Rng {
    u64 s;
    __device__ __forceinline__ u32 next() { s += 0x9E3779B97F4A7C15ull; u64 z = (s ^ (s >> 30)) * 0xBF58476D1CE4E5B9ull; z = (z ^ (z >> 27)) * 0x94D049BB133111EBull; return (u32)(z >> 32); }
    __device__ __forceinline__ int below(int n) { return (int)(((u64)next() * (u32)n) >> 32); }
    __device__ __forceinline__ float unit() { return (float)(next() >> 8) * (1.0f / 16777216.0f); }
};
__device__ __forceinline__ u32 hpos(i64 v) {
    return ((u32)v * 0x9E3779B1u ^ (u32)(v >> 32) * 0x85EBCA77u) * 0xC2B2AE3Du >> 22;
}
__device__ __forceinline__ int h_find(i64 v) {
    u32 h = hpos(v);
    for (int k = 0; k < HT; ++k) {
        int i = HASH[h];
        if (i == 255) return -1;
        if (VAL[i] == v) return i;
        h = (h + 1) & (HT - 1);
    }
    return -1;
}
__device__ void hash_rebuild(int n) {
    const int t = threadIdx.x;
    for (int i = t; i < HT / 4; i += T) ((u32*)HASH)[i] = 0xFFFFFFFFu;
    SYNC;
    for (int v = t; v < n; v += T) {
        u32 h = hpos(VAL[v]);
        for (;;) {
            u32* w = (u32*)HASH + (h >> 2);
            u32 sh = (h & 3) * 8, cur = *(volatile u32*)w;
            if (((cur >> sh) & 255u) != 255u) { h = (h + 1) & (HT - 1); continue; }
            if (atomicCAS(w, cur, (cur & ~(255u << sh)) | ((u32)v << sh)) == cur) break;
        }
    }
    SYNC;
}
__device__ __forceinline__ int apply_ok(int op, i64 a, i64 b, i64 lim, i64* out) {
    i64 r;
    if (op == OP_ADD) { if (a > lim - b) return 0; r = a + b; }
    else if (op == OP_SUB) { if (a <= b) return 0; r = a - b; }
    else if (op == OP_MUL) { if (__umul64hi((u64)a, (u64)b)) return 0; u64 p = (u64)a * (u64)b; if (p > (u64)lim) return 0; r = (i64)p; }
    else { if ((u64)a % (u64)b) return 0; r = (i64)((u64)a / (u64)b); }
    *out = r;
    return 1;
}
// Recipe with operand value a for target g: returns the partner value or 0.
__device__ __forceinline__ i64 partner(int pat, i64 a, i64 g, i64 lim) {
    switch (pat) {
        case 0: return a < g ? g - a : 0;                       // a + u
        case 1: return a > g ? a - g : 0;                       // a - u
        case 2: return g <= lim - a ? g + a : 0;                // u - a
        case 3: return (a > 1 && a <= g && (u64)g % (u64)a == 0) ? (i64)((u64)g / (u64)a) : 0;  // a * u
        case 4: return (g > 1 && g <= a && (u64)a % (u64)g == 0) ? (i64)((u64)a / (u64)g) : 0;  // a / u
        default: { if (a <= 1 || __umul64hi((u64)a, (u64)g)) return 0; u64 p = (u64)a * (u64)g; return p <= (u64)lim ? (i64)p : 0; }  // u / a
    }
}
__device__ __forceinline__ u32 mkrec(int pat, int i, int x) {   // a | b<<8 | op<<16
    static constexpr int ops[6] = {OP_ADD, OP_SUB, OP_SUB, OP_MUL, OP_DIV, OP_DIV};
    int swap = (pat == 2 || pat == 5), op = pat == 0 ? OP_ADD : pat < 3 ? OP_SUB : pat == 3 ? OP_MUL : OP_DIV;
    (void)ops;
    int a = swap ? x : i, b = swap ? i : x;
    if ((op == OP_ADD || op == OP_MUL) && a > b) { int q = a; a = b; b = q; }
    return (u32)a | ((u32)b << 8) | ((u32)op << 16);
}
__device__ __forceinline__ u32 currec(int u) {
    int a = RA[u], b = RB[u], op = OPT[u] & 3;
    if ((op == OP_ADD || op == OP_MUL) && a > b) { int q = a; a = b; b = q; }
    return (u32)a | ((u32)b << 8) | ((u32)op << 16);
}
__device__ __forceinline__ int is_tabu(i64 w) {
    for (int k = 0; k < NTABU; ++k) if (SI64(H_TABU + 8 * k) == w) return 1;
    return 0;
}

// Uniformly random alternative recipe for slot u over slots < u, never reading
// slot `ban`. Entry/exit synchronized; result in FL(F_R) (-1 = none).
__device__ void find_alt(int u, int ban, i64 lim, Rng& r) {
    const int t = threadIdx.x;
    if (t == 0) { FL(F_KEY) = (int)NOKEY; FL(F_R) = -1; }
    SYNC;
    i64 g = VAL[u];
    u32 cur = currec(u), best = NOKEY;
    for (int i = t; i < u; i += T) {
        if (i == ban) continue;
        i64 a = VAL[i];
        for (int pat = 0; pat < 6; ++pat) {
            i64 q = partner(pat, a, g, lim);
            if (q <= 0) continue;
            int x = h_find(q);
            if (x < 0 || x >= u || x == ban) continue;
            if (mkrec(pat, i, x) == cur) continue;
            u32 key = (r.next() & 0xFFFFF800u) | ((u32)i << 3) | (u32)pat;
            if (key < best) best = key;
        }
    }
    if (best != NOKEY) atomicMin(FLP(F_KEY), best);
    SYNC;
    if (t == 0) {
        u32 k = (u32)FL(F_KEY);
        if (k != NOKEY) {
            int pat = k & 7, i = (k >> 3) & 255;
            int x = h_find(partner(pat, VAL[i], g, lim));
            FL(F_R) = (int)mkrec(pat, i, x);
        }
    }
    SYNC;
}
__device__ __forceinline__ void set_rec(int u, u32 rec) {
    RA[u] = (u8)(rec & 255); RB[u] = (u8)((rec >> 8) & 255);
    OPT[u] = (u8)((OPT[u] & 4) | ((rec >> 16) & 3));
}

// Refcounts, cascade removal of values orphaned by this move, exact verifier
// peak. Uses KILL. Results: FL(F_KILLS) (total killed), FL(F_PK), SC = refcounts.
__device__ void evaluate(int n, int s) {
    const int t = threadIdx.x;
    for (int v = t; v < NV; v += T) SC[v] = 0;
    if (t == 0) FL(F_KILLS) = 0;
    SYNC;
    int pre = 0;
    for (int k = s + t; k < n; k += T) {
        if (KILL[k]) { ++pre; continue; }
        atomicAdd(&SC[RA[k]], 1u); atomicAdd(&SC[RB[k]], 1u);
    }
    if (pre) atomicAdd(FLP(F_KILLS), (u32)pre);
    for (;;) {
        SYNC;
        if (t == 0) FL(F_ANY) = 0;
        SYNC;
        int c = 0;
        for (int k = s + t; k < n; k += T)
            if (!KILL[k] && !(OPT[k] & 4) && REFC[k] && *(volatile u32*)&SC[k] == 0u) {
                KILL[k] = 1; ++c;
                atomicSub(&SC[RA[k]], 1u); atomicSub(&SC[RB[k]], 1u);
            }
        if (c) { atomicAdd(FLP(F_KILLS), (u32)c); atomicOr(FLP(F_ANY), 1u); }
        SYNC;
        if (!FL(F_ANY)) break;
    }
    // DBK temporarily holds last use, TV's u32 view the death buckets.
    u32* D = (u32*)TV;
    for (int v = t; v < NV; v += T) { DBK[v] = 0; D[v] = 0; }
    if (t == 0) FL(F_S0) = 0;
    SYNC;
    for (int k = s + t; k < n; k += T)
        if (!KILL[k]) { atomicMax(&DBK[RA[k]], (u32)k); atomicMax(&DBK[RB[k]], (u32)k); }
    SYNC;
    int c0 = 0;
    for (int v = t; v < n; v += T) {
        u32 last = DBK[v];
        if (last) { atomicAdd(&D[last], 1u); if (v < s) ++c0; }
    }
    if (c0) atomicAdd(FLP(F_S0), (u32)c0);
    SYNC;
    int M = (n - s + T - 1) / T, lo = s + t * M, hi = imin(n, lo + M);
    int net = 0, m = -9999;
    for (int k = lo; k < hi; ++k) {
        if (KILL[k]) continue;
        net += 1 - (int)D[k];              // operands die before the result is written
        if (net > m) m = net;
        if (DBK[k] == 0) --net;            // unread result still needs a register once
    }
    for (int off = 1; off < 32; off <<= 1) {
        int nl = __shfl_up_sync(0xFFFFFFFFu, net, off), ml = __shfl_up_sync(0xFFFFFFFFu, m, off);
        if ((t & 31) >= off) { m = imax(ml, nl + m); net += nl; }
    }
    if ((t & 31) == 31) { WS[2 * (t >> 5)] = net; WS[2 * (t >> 5) + 1] = m; }
    SYNC;
    if (t == 0) {
        int acc = FL(F_S0), pk = acc;
        for (int w = 0; w < T / 32; ++w) { pk = imax(pk, acc + WS[2 * w + 1]); acc += WS[2 * w]; }
        FL(F_PK) = pk;
    }
    SYNC;
}

// Move slots to NEWI[] (255 = dropped); n2 = resulting slot count. SC follows.
__device__ void repack(int n) {
    const int t = threadIdx.x;
    for (int v = t; v < n; v += T) {
        int d = NEWI[v];
        if (d == 255) continue;
        TV[d] = VAL[v]; TR[d] = NEWI[RA[v]]; TR[NV + d] = NEWI[RB[v]]; TR[2 * NV + d] = OPT[v]; DBK[d] = SC[v];
    }
    SYNC;
    for (int v = t; v < NV; v += T) { VAL[v] = TV[v]; RA[v] = TR[v]; RB[v] = TR[NV + v]; OPT[v] = TR[2 * NV + v]; SC[v] = DBK[v]; }
    SYNC;
}
// NEWI from KILL via an alive bitmap; new count in FL(F_CNT).
__device__ void index_alive(int n) {
    const int t = threadIdx.x;
    u32* bm = (u32*)WS;
    if (t < 8) bm[t] = 0;
    SYNC;
    for (int v = t; v < n; v += T) if (!KILL[v]) atomicOr(&bm[v >> 5], 1u << (v & 31));
    SYNC;
    for (int v = t; v < n; v += T) {
        int c = __popc(bm[v >> 5] & ((1u << (v & 31)) - 1u));
        for (int w = 0; w < (v >> 5); ++w) c += __popc(bm[w]);
        NEWI[v] = KILL[v] ? 255 : (u8)c;
    }
    if (t == 0) { int c = 0; for (int w = 0; w < 8; ++w) c += __popc(bm[w]); FL(F_CNT) = c; }
    SYNC;
}
__device__ __forceinline__ void load_state(const u8* g) {
    for (int o = threadIdx.x * 8; o < PERSIST; o += T * 8) *(u64*)(shm() + o) = *(const u64*)(g + o);
}
__device__ __forceinline__ void store_state(u8* g) {
    for (int o = threadIdx.x * 8; o < PERSIST; o += T * 8) *(u64*)(g + o) = *(const u64*)(shm() + o);
}

constexpr int M_DEATH = 0, M_ELIM = 1, M_SWITCH = 2, M_BIRTH = 3, M_ORDER = 4, M_REPL = 5, NMOVE = 6;

// params[NPAR]: temp_milli, peak_limit, lambda_milli, tabu_on, snapshot_peak, movemask, replace_samples, informed_birth_pct
extern "C" __global__ void smg2_anneal(u8* states, u8* bests, const int* params, int* outp,
                                       int steps, u64 slice_seed) {
    const int t = threadIdx.x;
    u8* g = states + (size_t)blockIdx.x * PERSIST;
    u8* gb = bests + (size_t)blockIdx.x * PERSIST;
    const int* P = params + blockIdx.x * NPAR;
    const float temp = (float)imax(10, P[0]) * 1e-3f, lam = (float)P[2] * 1e-3f;
    const int plim = P[1], tabu_on = P[3], gate = P[4], mask = P[5], nsamp = P[6];
    load_state(g);
    SYNC;
    const int s = SI(H_S);
    const i64 lim = SI64(H_LIM);
    int n = SI(H_N), ops = SI(H_OPS), peak = SI(H_PEAK), bops = SI(H_BOPS), bpeak = SI(H_BPEAK);
    Rng r; r.s = mix64(SU64(H_RNG) ^ mix64(slice_seed * 1000003ull + blockIdx.x) ^ ((u64)(t + 1) << 40));
    int tried[NMOVE], took[NMOVE];
    if (t == 0) for (int k = 0; k < NMOVE; ++k) tried[k] = took[k] = 0;
    for (int v = t; v < NV; v += T) KILL[v] = REFC[v] = 0;
    SYNC;
    hash_rebuild(n);
    evaluate(n, s);
    for (int v = t; v < NV; v += T) REFC[v] = (u8)imin(255u, SC[v]);
    if (t == 0) { peak = FL(F_PK); SI(H_PEAK) = peak; }
    SYNC;
    peak = SI(H_PEAK);
    store_state(g);

    for (int step = 0; step < steps; ++step) {
        if (t == 0) {
            int mv, q = r.below(100);
            mv = q < 8 ? M_DEATH : q < 38 ? M_ELIM : q < 63 ? M_SWITCH : q < 75 ? M_BIRTH : q < 85 ? M_ORDER : M_REPL;
            if (peak > plim && r.below(4) == 0) mv = M_ORDER;
            for (int k = 0; k < 64 && !((mask >> mv) & 1); ++k) mv = r.below(NMOVE);
            int v = s + r.below(n - s), bad = 0;
            if (mv == M_DEATH) {
                for (int k = 0; k < 24 && (REFC[v] || (OPT[v] & 4)); ++k) v = s + r.below(n - s);
                bad = REFC[v] || (OPT[v] & 4);
            } else if (mv == M_ELIM || mv == M_REPL) {
                for (int k = 0; k < 8 && (!REFC[v] || REFC[v] > MAXU || (OPT[v] & 4)); ++k) v = s + r.below(n - s);
                bad = !REFC[v] || REFC[v] > MAXU || (OPT[v] & 4);
            } else if (mv == M_BIRTH) bad = n >= NMAX;
            FL(F_MV) = mv; FL(F_V) = v; FL(F_FAIL) = bad; FL(F_HDIRTY) = 0; FL(F_CNT) = 0; FL(F_HASW) = 0; FL(F_SNAP) = 0;
            ++tried[mv];
        }
        SYNC;
        const int mv = FL(F_MV), v = FL(F_V);
        if (FL(F_FAIL)) { SYNC; continue; }
        int n1 = n;

        if (mv == M_DEATH) {
            if (t == 0) KILL[v] = 1;
        } else if (mv == M_SWITCH) {
            find_alt(v, -1, lim, r);
            if (t == 0) { if (FL(F_R) < 0) FL(F_FAIL) = 1; else set_rec(v, (u32)FL(F_R)); }
        } else if (mv == M_ELIM || mv == M_REPL) {
            for (int k = v + 1 + t; k < n; k += T)
                if (RA[k] == v || RB[k] == v) { u32 p = atomicAdd(FLP(F_CNT), 1u); if (p < MAXU) USR[p] = (u8)k; }
            SYNC;
            const int nu = FL(F_CNT);
            int hasw = 0;
            if (nu > MAXU) { if (t == 0) FL(F_FAIL) = 1; SYNC; }
            int first = 0;
            if (mv == M_REPL && nu <= MAXU) {
                // Overwrite slot v with a sampled new value w that re-derives one user.
                if (t == 0) { FL(F_KEY) = (int)NOKEY; FL(F_Q) = r.below(nu); }
                SYNC;
                const int u = USR[FL(F_Q)];
                const i64 gu = VAL[u];
                u32 best = NOKEY, bi = 0, brec = 0;
                for (int k = 0; k < nsamp; ++k) {
                    u32 z = r.next();
                    int i = (int)((z & 0xFFFFu) * (u32)v >> 16), j = (int)((z >> 16) * (u32)v >> 16);
                    int op = (int)(r.next() >> 30);
                    i64 w;
                    if (!apply_ok(op, VAL[i], VAL[j], lim, &w) || w == VAL[v]) continue;
                    for (int pat = 0; pat < 6; ++pat) {
                        i64 q = partner(pat, w, gu, lim);
                        if (q <= 0) continue;
                        int x = h_find(q);
                        if (x < 0 || x >= u || x == v) continue;
                        if (h_find(w) >= 0) break;
                        if (tabu_on && is_tabu(w)) break;
                        u32 key = (r.next() & 0xFFFFFF80u) | (u32)t;
                        if (key < best) { best = key; bi = (u32)i | ((u32)j << 8) | ((u32)op << 16); brec = mkrec(pat, v, x); }
                    }
                }
                if (best != NOKEY) atomicMin(FLP(F_KEY), best);
                SYNC;
                if (best != NOKEY && (u32)FL(F_KEY) == best) { FL(F_WI) = (int)bi; FL(F_WJ) = (int)brec; }
                SYNC;
                if (t == 0) {
                    if ((u32)FL(F_KEY) == NOKEY) FL(F_FAIL) = 1;
                    else {
                        u32 b = (u32)FL(F_WI);
                        i64 w = 0;
                        apply_ok((b >> 16) & 3, VAL[b & 255], VAL[(b >> 8) & 255], lim, &w);
                        VAL[v] = w; set_rec(v, b);
                        set_rec(u, (u32)FL(F_WJ));
                        int q = FL(F_Q); USR[q] = USR[0]; USR[0] = (u8)u;
                        FL(F_HASW) = 1; FL(F_HDIRTY) = 1;
                    }
                }
                SYNC;
                hasw = FL(F_HASW); first = 1;
            }
            for (int c = first; c < nu && !FL(F_FAIL); ++c) {
                const int u = USR[c];
                find_alt(u, hasw ? -1 : v, lim, r);
                if (t == 0) { if (FL(F_R) < 0) FL(F_FAIL) = 1; else set_rec(u, (u32)FL(F_R)); }
                SYNC;
            }
            if (t == 0 && !hasw && !FL(F_FAIL)) KILL[v] = 1;
        } else if (mv == M_BIRTH) {
            // Each thread scores one random new value by how many existing values it re-derives.
            if (t == 0) { FL(F_KEY) = (int)NOKEY; FL(F_Q) = r.below(100) < P[7]; }
            SYNC;
            int i = r.below(n), j = r.below(n), op = (int)(r.next() >> 30), hits = 0, kmin = n;
            i64 w = 0;
            u32 key = NOKEY;
            if (apply_ok(op, VAL[i], VAL[j], lim, &w) && h_find(w) < 0 && !(tabu_on && is_tabu(w))) {
                int lo = imax(i, j) + 1;
                if (FL(F_Q))
                    for (int k = imax(lo, s); k < n; ++k) {
                        i64 gk = VAL[k];
                        for (int pat = 0; pat < 6; ++pat) {
                            i64 q = partner(pat, w, gk, lim);
                            if (q <= 0) continue;
                            int x = h_find(q);
                            if (x >= 0 && x < k) { ++hits; if (k < kmin) kmin = k; break; }
                        }
                    }
                key = ((u32)(31 - imin(31, hits)) << 27) | (r.next() >> 12 << 7) | (u32)t;
                atomicMin(FLP(F_KEY), key);
            }
            SYNC;
            if (key != NOKEY && (u32)FL(F_KEY) == key) {
                int lo = imax(imax(i, j) + 1, s), hi = hits ? kmin : n;
                FL(F_P) = lo + r.below(hi - lo + 1);
                FL(F_WI) = i; FL(F_WJ) = j; FL(F_WO) = op; FL(F_HASW) = hits + 1;
            }
            SYNC;
            if ((u32)FL(F_KEY) == NOKEY) { if (t == 0) FL(F_FAIL) = 1; SYNC; }
            else {
                const int p = FL(F_P);
                for (int k = t; k < n; k += T) NEWI[k] = (u8)(k < p ? k : k + 1);
                SYNC;
                repack(n);
                for (int k = n - 1 - t; k >= p; k -= T) DBK[k] = REFC[k];
                SYNC;
                for (int k = n - 1 - t; k >= p; k -= T) REFC[k + 1] = (u8)DBK[k];
                SYNC;
                if (t == 0) {
                    int a = NEWI[FL(F_WI)], b = NEWI[FL(F_WJ)];
                    i64 wv = 0; apply_ok(FL(F_WO), VAL[a], VAL[b], lim, &wv);
                    VAL[p] = wv; RA[p] = (u8)a; RB[p] = (u8)b; OPT[p] = (u8)FL(F_WO); REFC[p] = 0;
                    FL(F_HDIRTY) = 1;
                }
                SYNC;
                n1 = n + 1;
                hash_rebuild(n1);
                if (FL(F_HASW) > 1) {     // let the new value serve what it can
                    i64 wv = VAL[p];
                    for (int k = p + 1 + t; k < n1; k += T)
                        for (int pat = 0; pat < 6; ++pat) {
                            i64 q = partner(pat, wv, VAL[k], lim);
                            if (q <= 0) continue;
                            int x = h_find(q);
                            if (x >= 0 && x < k) { set_rec(k, mkrec(pat, p, x)); break; }
                        }
                }
            }
        } else {
            // Shift slot v to a random legal position (register-pressure move).
            if (t == 0) FL(F_MINU) = n;
            SYNC;
            for (int k = v + 1 + t; k < n; k += T) if (RA[k] == v || RB[k] == v) { atomicMin((int*)FLP(F_MINU), k); break; }
            SYNC;
            if (t == 0) {
                int lo = imax(s, imax(RA[v], RB[v]) + 1), hi = FL(F_MINU) - 1, q = lo + r.below(hi - lo + 1);
                if (r.below(2)) q = r.below(2) ? hi : lo;
                FL(F_Q) = q; if (q == v) FL(F_FAIL) = 1; else FL(F_HDIRTY) = 1;
            }
            SYNC;
            if (!FL(F_FAIL)) {
                const int q = FL(F_Q);
                for (int k = t; k < n; k += T)
                    NEWI[k] = (u8)(k == v ? q : (v < q && k > v && k <= q) ? k - 1 : (q < v && k >= q && k < v) ? k + 1 : k);
                SYNC;
                for (int k = t; k < n; k += T) SC[k] = REFC[k];
                SYNC;
                repack(n);
                for (int k = t; k < n; k += T) REFC[k] = (u8)SC[k];
            }
        }
        SYNC;

        int take = 0;
        if (!FL(F_FAIL)) {
            evaluate(n1, s);
            if (t == 0) {
                int o2 = n1 - s - FL(F_KILLS), pk = FL(F_PK);
                float d = (float)(o2 - ops) + lam * (float)(imax(0, pk - plim) - imax(0, peak - plim));
                FL(F_TAKE) = (d <= 0.0f || r.unit() < __expf(-d / temp)) ? 1 : 0;
                if (FL(F_TAKE)) {
                    ++took[mv];
                    if ((mv == M_ELIM || mv == M_REPL || mv == M_DEATH) && tabu_on) {
                        i64 old = *(const i64*)(g + O_VAL + 8 * v);
                        int tp = SI(H_TPOS); SI64(H_TABU + 8 * tp) = old; SI(H_TPOS) = (tp + 1) % NTABU;
                    }
                    SI(H_OPS) = o2; SI(H_PEAK) = pk;
                    if (pk <= gate && (o2 < bops || (o2 == bops && pk < bpeak))) { SI(H_BOPS) = o2; SI(H_BPEAK) = pk; FL(F_SNAP) = 1; }
                }
            }
            SYNC;
            take = FL(F_TAKE);
        }
        if (take) {
            if (FL(F_KILLS)) {
                index_alive(n1);
                repack(n1);
                n1 = FL(F_CNT);
                if (t == 0) FL(F_HDIRTY) = 1;
                SYNC;
            }
            if (t == 0) SI(H_N) = n1;
            for (int k = t; k < NV; k += T) { REFC[k] = k < n1 ? (u8)imin(255u, SC[k]) : 0; KILL[k] = 0; }
            SYNC;
            n = n1; ops = SI(H_OPS); peak = SI(H_PEAK); bops = SI(H_BOPS); bpeak = SI(H_BPEAK);
            if (FL(F_HDIRTY)) hash_rebuild(n);
            store_state(g);
            if (FL(F_SNAP)) store_state(gb);
        } else {
            load_state(g);
            for (int k = t; k < NV; k += T) { KILL[k] = 0; SC[k] = 0; }
            SYNC;
            if (FL(F_HDIRTY)) {
                hash_rebuild(n);
                for (int k = s + t; k < n; k += T) { atomicAdd(&SC[RA[k]], 1u); atomicAdd(&SC[RB[k]], 1u); }
                SYNC;
                for (int k = t; k < NV; k += T) REFC[k] = (u8)imin(255u, SC[k]);
            }
        }
        SYNC;
    }
    if (t == 0) {
        SU64(H_RNG) = r.s;
        *(u64*)(g + H_RNG) = r.s;
        int* o = outp + blockIdx.x * NOUT;
        o[0] = ops; o[1] = peak; o[2] = bops; o[3] = bpeak; o[4] = n; o[5] = steps;
        for (int k = 0; k < NMOVE; ++k) { o[6 + k] = tried[k]; o[12 + k] = took[k]; }
    }
}
