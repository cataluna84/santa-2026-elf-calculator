// AVX-512 helpers: linear value hash, exact vector division, compact exact pair table, flat incidence lists.
#pragma once
#include "common.h"
#include <immintrin.h>
#include <x86intrin.h>
#ifdef PROF
#include <x86intrin.h>
static thread_local u64 pfT[32], pfN[32]; static const char* pfNm[32] = {};
struct PF { int k; u64 t; PF(int k, const char* n) : k(k) { pfNm[k] = n; t = __rdtsc(); } ~PF() { pfT[k] += __rdtsc() - t; pfN[k]++; } };
#define PFS(k, n) PF pf_##k(k, n)
#else
#define PFS(k, n)
#endif
typedef uint16_t u16; typedef uint8_t u8;
#if defined(__AVX512F__) && defined(__AVX512DQ__) && defined(__AVX512BW__) && defined(__AVX512VL__) && !defined(FORCE_AVX2)
#define HAVE512 1
typedef __m512i Z; typedef __m512d ZD; typedef __mmask8 M8;
#else
#define HAVE512 0
#include "avx2.h"
#endif

static const u64 HC = 0x9E3779B97F4A7C15ULL;      // linear hash h(v) = v * HC mod 2^64: h(a+b) = h(a) + h(b), h(a*b) = h(a) * b
static const int HB = 11, VHSZ = 1 << HB;         // value hash of the state (at most MV values)
static const int MV = 512;                        // max values in a set (slots fit one 512-bit vector)
static inline Z zset(u64 v) { return _mm512_set1_epi64((ll)v); }
static inline M8 tailMask(int left) { return left >= 8 ? (M8)255 : (M8)((1u << left) - 1); }

// exact quotient where D divides N, all < 2^60, D >= 1, iD = 1.0 / D. Returns mask of lanes with D | N.
static inline M8 zdivExact(M8 k, Z N, ZD Nd, Z D, ZD iD, Z& q) {
    Z q0 = _mm512_cvttpd_epi64(_mm512_mul_pd(Nd, iD));
    Z r = _mm512_sub_epi64(N, _mm512_mullo_epi64(q0, D));                       // small multiple of D (rounding error of q0)
    q = _mm512_add_epi64(q0, _mm512_cvtpd_epi64(_mm512_mul_pd(_mm512_cvtepi64_pd(r), iD)));
    return _mm512_mask_cmpeq_epi64_mask(k, _mm512_mullo_epi64(q, D), N);
}
template <class F> static inline void eachBit(unsigned m, F f) { while (m) { f(__builtin_ctz(m)); m &= m - 1; } }

// cheap necessary test for D | N from q = N / D in double (relative error < 2^-51): reject if q is clearly not an integer
static inline M8 zmaybeInt(M8 k, ZD q) {
    ZD r = _mm512_abs_pd(_mm512_sub_pd(q, _mm512_roundscale_pd(q, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC)));
    return _mm512_mask_cmp_pd_mask(k, r, _mm512_mul_pd(q, _mm512_set1_pd(0x1.0p-50)), _CMP_LE_OQ);
}
// Filter for a set of values: 2 bits per key inside one 32-bit word, addressed by |h(v)|, so h(v) and h(-v) = -h(v) are the same key:
// |x +- a +- b| is tested from h(x) +- h(a) +- h(b) without looking at signs. 2^fw words.
#if HAVE512
static inline __m512i hi16(Z H1, Z H2) {
    static const __m512i hi = _mm512_setr_epi32(1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31);
    return _mm512_permutex2var_epi32(_mm512_abs_epi64(H1), hi, _mm512_abs_epi64(H2));
}
static inline unsigned flt16(const u32* f, int fw, Z H1, Z H2) {      // bit l: lane l of H1, bit 8 + l: lane l of H2
    __m512i a = hi16(H1, H2), w = _mm512_i32gather_epi32(_mm512_srl_epi32(a, _mm_cvtsi32_si128(31 - fw)), f, 4);
    __m512i r = _mm512_and_si512(_mm512_rorv_epi32(w, _mm512_srl_epi32(a, _mm_cvtsi32_si128(26 - fw))), _mm512_rorv_epi32(w, _mm512_srl_epi32(a, _mm_cvtsi32_si128(21 - fw))));
    return _mm512_test_epi32_mask(r, _mm512_set1_epi32(1));
}
static inline unsigned flt8(const u32* f, int fw, Z H) {
    __m256i a = _mm512_cvtepi64_epi32(_mm512_srli_epi64(_mm512_abs_epi64(H), 32)), w = _mm256_i32gather_epi32((const int*)f, _mm256_srl_epi32(a, _mm_cvtsi32_si128(31 - fw)), 4);
    __m256i r = _mm256_and_si256(_mm256_rorv_epi32(w, _mm256_srl_epi32(a, _mm_cvtsi32_si128(26 - fw))), _mm256_rorv_epi32(w, _mm256_srl_epi32(a, _mm_cvtsi32_si128(21 - fw))));
    return _mm256_test_epi32_mask(r, _mm256_set1_epi32(1));
}
#endif
static inline u32 fltWord(u64 h, int fw, u32& bits) { ll g = (ll)h; u32 a = (u32)((u64)(g < 0 ? -g : g) >> 32); bits = 1u << (a >> (26 - fw) & 31) | 1u << (a >> (21 - fw) & 31); return a >> (31 - fw); }
static inline bool flt1(const u32* f, int fw, u64 h) { u32 b, w = fltWord(h, fw, b); return (f[w] & b) == b; }
#if HAVE512
static inline void fltSet16(u32* f, int fw, Z H1, Z H2, int n) {
    __m512i a = hi16(H1, H2), o = _mm512_set1_epi32(1); alignas(64) u32 ix[16], bt[16];
    _mm512_store_si512(ix, _mm512_srl_epi32(a, _mm_cvtsi32_si128(31 - fw)));
    _mm512_store_si512(bt, _mm512_or_si512(_mm512_rolv_epi32(o, _mm512_srl_epi32(a, _mm_cvtsi32_si128(26 - fw))), _mm512_rolv_epi32(o, _mm512_srl_epi32(a, _mm_cvtsi32_si128(21 - fw)))));
    if (n == 16) {
        #pragma GCC unroll 16
        for (int l = 0; l < 16; l++) f[ix[l]] |= bt[l];
    } else for (int l = 0; l < n; l++) f[ix[l]] |= bt[l];
}
#endif

// Multiset of pair results. 2^b lines of 8 entries; entry = (low 53 bits of a bijective hash) << 11 | count. The line index holds the
// top b >= 12 bits, so keys are exact. Keys whose line is full go to the neighbour line (index ^ 1; the entry still has the lowest index
// bit), then to a small overflow list. Invariant: a key is outside its own line only while that line is full.
struct PairTable {
    static const u64 CM = 2047;
    int b = 0; u64* tab = nullptr; vector<u32> pos; size_t live = 0;
    vector<u64> cand; vector<u32> candE;                // results with count >= 2, entry index of each
    struct Ov { u64 h, v; u32 cnt, pos; }; vector<Ov> ov;
    bool tooSmall = false;
    ~PairTable() { if (tab) _mm_free(tab); }
    static inline u64 hash(u64 v) { u64 h = v * 0x7fb5d329728ea185ULL; h ^= h >> 32; return h * 0x81dadef4bc2dd44dULL; }
    static inline Z zhash(Z v) { Z h = _mm512_mullo_epi64(v, zset(0x7fb5d329728ea185ULL)); h = _mm512_xor_si512(h, _mm512_srli_epi64(h, 32)); return _mm512_mullo_epi64(h, zset(0x81dadef4bc2dd44dULL)); }
    size_t bytes() const { return (size_t)64 << b; }
    void init(int nb) {
        nb = max(nb, 12); if (nb != b || !tab) { if (tab) _mm_free(tab); b = nb; tab = (u64*)_mm_malloc(bytes(), 4096); pos.assign((size_t)8 << b, 0); }
        memset(tab, 0, bytes()); cand.clear(); candE.clear(); ov.clear(); live = 0; tooSmall = false;
    }
    inline void setPos(u32 e, u32 p) { if (e >> 31) ov[e & 0x7fffffff].pos = p; else pos[e] = p; }
    __attribute__((noinline)) void candAdd(u64 v, u32 e) { setPos(e, (u32)cand.size()); cand.push_back(v); candE.push_back(e); }
    __attribute__((noinline)) void candDel(u32 p) { u32 l = (u32)cand.size() - 1; if (p != l) { cand[p] = cand[l]; candE[p] = candE[l]; setPos(candE[l], p); } cand.pop_back(); candE.pop_back(); }
    static inline unsigned match(Z ln, u64 T) { return _mm512_testn_epi64_mask(_mm512_xor_si512(ln, zset(T)), zset(~CM)); }
    static inline unsigned empties(Z ln) { return _mm512_testn_epi64_mask(ln, ln); }
    // ---- slow paths
    __attribute__((noinline)) void incOv(u64 h, u64 v) {      // own line full, key not there
        u64 pi = h >> (64 - b) ^ 1; u64* p = tab + pi * 8; Z ln = _mm512_load_si512(p); unsigned m = match(ln, h << 11), e = empties(ln);
        if (m) { unsigned i = __builtin_ctz(m); if ((++p[i] & CM) == 2) candAdd(v, (u32)(pi * 8 + i)); return; }
        for (u32 i = 0; i < ov.size(); i++) if (ov[i].h == h) { if (++ov[i].cnt == 2) candAdd(v, i | 0x80000000u); return; }
        live++; if (e) { p[__builtin_ctz(e)] = h << 11 | 1; return; }
        ov.push_back({h, v, 1, 0}); if (ov.size() > 200) tooSmall = true;
    }
    void ovErase(u32 i) { u32 l = (u32)ov.size() - 1; if (i != l) { ov[i] = ov[l]; if (ov[i].cnt >= 2) candE[ov[i].pos] = i | 0x80000000u; } ov.pop_back(); }
    __attribute__((noinline)) void decOv(u64 h) {
        u64 pi = h >> (64 - b) ^ 1; u64* p = tab + pi * 8; Z ln = _mm512_load_si512(p); unsigned m = match(ln, h << 11);
        if (m) { unsigned i = __builtin_ctz(m); u32 e = (u32)(pi * 8 + i); u64 c = --p[i] & CM; if (c == 1) candDel(pos[e]); else if (!c) { p[i] = 0; live--; if (!empties(ln)) refill(e); } return; }
        for (u32 i = 0; i < ov.size(); i++) if (ov[i].h == h) { ov[i].cnt--; if (ov[i].cnt == 1) candDel(ov[i].pos); else if (!ov[i].cnt) { ovErase(i); live--; } return; }
        fprintf(stderr, "pair table: missing key\n"); abort();
    }
    __attribute__((noinline)) void refill(u32 e) {      // entry e of a full line became free: bring a key of this line back
        u64 pi = e >> 3; u64* q = tab + (pi ^ 1) * 8; const int sb = 64 - b + 11;
        for (int i = 0; i < 8; i++) if (q[i] && (q[i] >> sb & 1) == (pi & 1)) {
            tab[e] = q[i]; u32 f = (u32)((pi ^ 1) * 8 + i); if ((q[i] & CM) >= 2) { pos[e] = pos[f]; candE[pos[e]] = e; }
            q[i] = 0; bool full = true; for (int j = 0; j < 8; j++) full &= j == i || q[j]; if (full && !ov.empty()) refillOv(f); return; }
        if (!ov.empty()) refillOv(e);
    }
    void refillOv(u32 e) {      // free entry in a line that was full: overflow keys of this line, else of the neighbour if that one is full
        u64 pi = e >> 3;
        for (int own = 1; own >= 0; own--) for (u32 i = 0; i < ov.size(); i++) if (ov[i].h >> (64 - b) == (own ? pi : pi ^ 1)) {
            tab[e] = ov[i].h << 11 | ov[i].cnt; if (ov[i].cnt >= 2) { pos[e] = ov[i].pos; candE[ov[i].pos] = e; } ovErase(i); return; }
    }
    // ---- fast paths. Most results of a new value are new keys (and leave with it), so these branches predict well
    __attribute__((noinline)) void incAll(const u64* H, const u64* V, int n) {
        const int sh = 64 - b; u64* const t = tab; size_t nl = 0;
        for (int k = 0; k < n; k++) {
            const u64 h = H[k], pi = h >> sh, T = h << 11; u64* p = t + pi * 8; Z ln = _mm512_load_si512(p);
            unsigned m = match(ln, T), e = empties(ln);
            if (__builtin_expect(m != 0, 0)) { unsigned i = __builtin_ctz(m); u64 x = p[i] + 1; p[i] = x; if ((x & CM) == 2) candAdd(V[k], (u32)(pi * 8 + i)); }
            else if (__builtin_expect(e != 0, 1)) { p[__builtin_ctz(e)] = T | 1; nl++; }
            else incOv(h, V[k]);
        }
        live += nl;
    }
    __attribute__((noinline)) void decAll(const u64* H, int n) {
        const int sh = 64 - b; u64* const t = tab; size_t nl = 0;
        for (int k = 0; k < n; k++) {
            const u64 h = H[k], pi = h >> sh; u64* p = t + pi * 8; Z ln = _mm512_load_si512(p); unsigned m = match(ln, h << 11);
            if (__builtin_expect(!m, 0)) { decOv(h); continue; }
            unsigned i = __builtin_ctz(m), e = empties(ln); u64 x = p[i] - 1, c = x & CM;
            if (__builtin_expect(!c, 1)) { p[i] = 0; nl++; if (__builtin_expect(!e, 0)) refill((u32)(pi * 8 + i)); continue; }
            p[i] = x; if (c == 1) candDel(pos[pi * 8 + i]);
        }
        live -= nl;
    }
    inline u32 count(u64 v) const {
        u64 h = hash(v); const u64* p = tab + (h >> (64 - b)) * 8; Z ln = _mm512_load_si512(p); unsigned m = match(ln, h << 11);
        if (m) return (u32)(p[__builtin_ctz(m)] & CM);
        if (__builtin_expect(empties(ln) != 0, 1)) return 0;
        p = tab + (h >> (64 - b) ^ 1) * 8; m = match(_mm512_load_si512(p), h << 11); if (m) return (u32)(p[__builtin_ctz(m)] & CM);
        for (auto& o : ov) if (o.h == h) return o.cnt;
        return 0;
    }
};

// incidence entry of a value x in triple t: p, q = the other two members. fl 0: any two members give the third; fl 1: x = p o p (p == q);
// fl & 2: c = x o x with c = fl >> 2; x is not derivable through t, so p = q = DZ, a dummy slot (row 0, always lost).
// Lists are padded with 3 dummy entries, so loops may run in blocks of 4.
static const int DZ = MV;
struct IE { u16 p, q, t, fl; inline operator int() const { return t; } };
struct IncList {
    IE* d = nullptr; int n = 0, cap = 0;
    ~IncList() { if (d) _mm_free(d); }
    static inline IE pad() { return {(u16)DZ, (u16)DZ, 0xffff, 0}; }
    inline IE* begin() const { return d; } inline IE* end() const { return d + n; }
    inline size_t size() const { return (size_t)n; } inline bool empty() const { return n == 0; }
    inline IE& operator[](int i) const { return d[i]; } inline IE& back() const { return d[n - 1]; } inline void pop_back() { d[--n] = pad(); }
    inline void push_back(IE e) { if (n + 4 > cap) grow(); d[n++] = e; }
    void grow() { int nc = cap ? cap * 2 : 64; IE* e = (IE*)_mm_malloc(nc * sizeof(IE), 64); if (n) memcpy(e, d, n * sizeof(IE)); for (int i = n; i < nc; i++) e[i] = pad(); if (d) _mm_free(d); d = e; cap = nc; }
};
