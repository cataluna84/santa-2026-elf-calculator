using U32 = unsigned int; using U64 = unsigned long long; using I32 = int;
#define MAX_PROBE 24

struct Hit { U64 v; U32 i; U32 j; U32 code; U32 t; };

__device__ inline U64 mix64(U64 x) {
    x ^= x >> 30; x *= 0xbf58476d1ce4e5b9ULL; x ^= x >> 27; x *= 0x94d049bb133111ebULL; return x ^ (x >> 31);
}
__device__ inline void ht_insert(U32 *ht, U32 mask, U64 v) {
    U64 h = mix64(v); U32 s = (U32)h & mask, tag = (U32)(h >> 32) | 1U;
    for (I32 p = 0; p < MAX_PROBE; ++p) {
        U32 c = ht[s];
        if (c == tag) return;
        if (c == 0U) { c = atomicCAS(ht + s, 0U, tag); if (c == 0U || c == tag) return; }
        s = (s + 1U) & mask;
    }
}
__device__ inline bool ht_has(const U32 *ht, U32 mask, U64 v) {
    U64 h = mix64(v); U32 s = (U32)h & mask, tag = (U32)(h >> 32) | 1U;
    for (I32 p = 0; p < MAX_PROBE; ++p) {
        U32 c = ht[s];
        if (c == tag) return true;
        if (c == 0U) return false;
        s = (s + 1U) & mask;
    }
    return false;
}
// Forward op k on (a,b); 0 means invalid.
__device__ inline U64 fwd(U32 k, U64 a, U64 b, U64 lim) {
    switch (k) {
        case 0: return (b <= lim && a <= lim - b) ? a + b : 0ULL;
        case 1: return a > b ? a - b : 0ULL;
        case 2: return b > a ? b - a : 0ULL;
        case 3: return a <= lim / b ? a * b : 0ULL;
        case 4: return (b > 1ULL && a >= b && a % b == 0ULL) ? a / b : 0ULL;
        default: return (a > 1ULL && b > a && b % a == 0ULL) ? b / a : 0ULL;
    }
}
// v such that u is one op away from (v,y): u=v+y, v-y, y-v, v*y, v/y, y/v.
__device__ inline U64 inv(U32 k, U64 u, U64 y, U64 lim) {
    switch (k) {
        case 0: return u > y ? u - y : 0ULL;
        case 1: return (y <= lim && u <= lim - y) ? u + y : 0ULL;
        case 2: return y > u ? y - u : 0ULL;
        case 3: return (y > 1ULL && u > y && u % y == 0ULL) ? u / y : 0ULL;
        case 4: return (y > 1ULL && u <= lim / y) ? u * y : 0ULL;
        default: return (u > 1ULL && y > u && y % u == 0ULL) ? y / u : 0ULL;
    }
}
__device__ inline void emit(Hit *hits, U32 *cnt, U32 cap, U64 v, U32 i, U32 j, U32 code, U32 t) {
    U32 p = atomicAdd(cnt, 1U);
    if (p < cap) { hits[p].v = v; hits[p].i = i; hits[p].j = j; hits[p].code = code; hits[p].t = t; }
}

extern "C" __global__ void k_insert_list(const U64 *x, U32 n, U32 *ht, U32 mask) {
    U32 id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id < n) ht_insert(ht, mask, x[id]);
}
extern "C" __global__ void k_insert_pairs(const U64 *x, const U64 *y, U32 ny, U64 lim, U64 start, U64 count, U32 *ht, U32 mask) {
    U64 id = (U64)blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= count) return;
    id += start;
    U64 a = x[id / ny], b = y[id % ny];
    for (U32 k = 0; k < 6; ++k) { U64 v = fwd(k, a, b, lim); if (v) ht_insert(ht, mask, v); }
}
// Backward: u one op from (v, y) with v in the table. ny==0 => probe u itself.
extern "C" __global__ void k_back(const U64 *u, const U64 *y, U32 ny, U64 lim, U64 start, U64 count,
                                  const U32 *ht, U32 mask, Hit *hits, U32 *cnt, U32 cap) {
    U64 id = (U64)blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= count) return;
    id += start;
    if (ny == 0U) { if (ht_has(ht, mask, u[id])) emit(hits, cnt, cap, u[id], (U32)id, 0U, 6U, 0U); return; }
    U32 i = (U32)(id / ny), j = (U32)(id % ny);
    U64 a = u[i], b = y[j];
    for (U32 k = 0; k < 6; ++k) {
        U64 v = inv(k, a, b, lim);
        if (v && ht_has(ht, mask, v)) emit(hits, cnt, cap, v, i, j, k, 0U);
    }
}
// Bidirectional D2 x D2: x = fwd(d1, s), target = x op v with v in the table.
extern "C" __global__ void k_d2d2(const U64 *d1, const U64 *s, U32 ns, U64 lim, U64 start, U64 count,
                                  const U64 *tg, U32 nt, const U32 *ht, U32 mask, Hit *hits, U32 *cnt, U32 cap) {
    U64 id = (U64)blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= count) return;
    id += start;
    U32 i = (U32)(id / ns), j = (U32)(id % ns);
    U64 a = d1[i], b = s[j];
    for (U32 f = 0; f < 6; ++f) {
        U64 x = fwd(f, a, b, lim);
        if (x < 2ULL) continue;
        for (U32 t = 0; t < nt; ++t)
            for (U32 k = 0; k < 6; ++k) {
                U64 v = inv(k, tg[t], x, lim);
                if (v && ht_has(ht, mask, v)) emit(hits, cnt, cap, v, i, j, k | (f << 4), t);
            }
    }
}
