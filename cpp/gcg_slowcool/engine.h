// Value-set engine: state = set V of values; a+b=c and a*b=c inside V are triples (any two members give the third).
// V is valid iff closure of starts (+1 if present) under triples covers V. cost = |V \ starts|.
// exact removable set for all values at once (bit matrix), lazy + compact pair table, AVX-512 lookups.
#pragma once
#include "simd.h"

static const int MT = 1 << 16;       // max triples

struct Engine {
    const Puzzle& P; u64 L; Rng rng;
    // values. al/av/ah/ai: slots, values, linear hashes and 1.0/value of the members, sorted by value
    u64 val[MV]; bool alive[MV], isS[MV], isT[MV]; int al[MV + 8], nal = 0; static const int VW = 10; alignas(64) u32 vf[1 << VW];   // vf: filter of V
    alignas(64) u64 av[MV + 8], ah[MV + 8]; alignas(64) double ai[MV + 8];
    vector<int> freeS; int one = -1; vector<int> seeds; int nStart = 0;
    alignas(64) u64 hk[VHSZ]; int16_t hv[VHSZ];
    // triples
    u16 ta[MT], tb[MT], tc[MT], tpa[MT], tpb[MT], tpc[MT]; uint8_t tm[MT];
    vector<int> freeT; int nTri = 0;
    IncList inc[MV]; int sup[MV + 1]; int nd[MV + 1] = {};   // nd = number of triples that derive the value
    // scratch
    bool lost[MV + 1], gone[MV + 1], vis[MV + 1]; int que[MV + 1];
    int L1[MV], nL1 = 0, Q1[MV], Dl[MV]; bool pop[MV + 1]; vector<pair<int, int>> ns; bool freeMark[MV + 1];
    vector<int> zeroed; bool recZeroed = true;
    double posv[MV];

    Engine(const Puzzle& p, u64 seed) : P(p), L(p.L), rng(seed) {
        memset(hk, 0, sizeof hk); memset(alive, 0, sizeof alive); memset(isS, 0, sizeof isS); memset(isT, 0, sizeof isT);
        memset(lost, 0, sizeof lost); memset(gone, 0, sizeof gone); memset(freeMark, 0, sizeof freeMark); memset(remM, 0, sizeof remM); memset(vf, 0, sizeof vf); memset(nb, 255, sizeof nb); for (int i = 0; i < MV; i++) nb[i][i >> 6] &= ~(1ULL << (i & 63));
        lost[DZ] = true; sup[DZ] = -1; memset(Rb[DZ], 0, 64);
        for (int i = MV - 1; i >= 0; i--) freeS.push_back(i);
        for (int i = MT - 1; i >= 0; i--) freeT.push_back(i);
        rel.reserve(4096); ns.reserve(MV); for (u64** q : {&dpa, &dpb, &dpq}) *q = (u64*)_mm_malloc((DPM + 8) * 8, 64);
    }
    ~Engine() { _mm_free(dpa); _mm_free(dpb); _mm_free(dpq); }
    Engine(const Engine&) = delete;
    void* operator new(size_t n) { return _mm_malloc(n, 64); }
    void operator delete(void* p) { _mm_free(p); }
    // ---------------- hash value -> slot
    inline int look(u64 v) const { size_t i = (v * HC) >> (64 - HB); while (hk[i]) { if (hk[i] == v) return hv[i]; i = (i + 1) & (VHSZ - 1); } return -1; }
    void hput(u64 v, int s) { size_t i = (v * HC) >> (64 - HB); while (hk[i]) i = (i + 1) & (VHSZ - 1); hk[i] = v; hv[i] = (int16_t)s; }
    void hdel(u64 v) {
        size_t i = (v * HC) >> (64 - HB); while (hk[i] != v) i = (i + 1) & (VHSZ - 1);
        size_t j = i;
        for (;;) {
            j = (j + 1) & (VHSZ - 1); if (!hk[j]) break;
            size_t k = (hk[j] * HC) >> (64 - HB);
            if (((j - k) & (VHSZ - 1)) >= ((j - i) & (VHSZ - 1))) { hk[i] = hk[j]; hv[i] = hv[j]; i = j; }
        }
        hk[i] = 0;
    }
    inline bool fre(int x) const { return isS[x] || x == one; }
    inline bool removable(int u) const { return !isS[u] && !isT[u]; }
    int cost() const { return nal - nStart; }
    // ---------------- triples
    void addTri(int a, int b, int c, int m) {
        int t = freeT.back(); freeT.pop_back(); nTri++;
        ta[t] = (u16)a; tb[t] = (u16)b; tc[t] = (u16)c; tm[t] = (uint8_t)m; u16 T = (u16)t, A = (u16)a, B = (u16)b, C = (u16)c;
        tpa[t] = (u16)inc[a].size(); tpc[t] = (u16)inc[c].size(); nd[c]++;
        if (b != a) { inc[a].push_back({B, C, T, 0}); tpb[t] = (u16)inc[b].size(); inc[b].push_back({A, C, T, 0}); inc[c].push_back({A, B, T, 0}); nd[a]++; nd[b]++; }
        else { inc[a].push_back({(u16)DZ, (u16)DZ, T, (u16)(C << 2 | 2)}); inc[c].push_back({A, A, T, 1}); }
    }
    inline void unlinkAt(int x, int p) {
        IE e = inc[x].back(); inc[x].pop_back(); if (p == (int)inc[x].size()) return; int l = e.t;
        inc[x][p] = e; if (ta[l] == x) tpa[l] = (u16)p; else if (tb[l] == x) tpb[l] = (u16)p; else tpc[l] = (u16)p;
    }
    void delTri(int t) {
        int a = ta[t], b = tb[t], c = tc[t];
        unlinkAt(a, tpa[t]); if (b != a) unlinkAt(b, tpb[t]); unlinkAt(c, tpc[t]);
        nd[c]--; if (b != a) { nd[a]--; nd[b]--; }
        freeT.push_back(t); nTri--;
    }
    inline bool derivesOK(const IE& e) const { return !lost[e.p] && !lost[e.q]; }   // owner derivable from members that are not lost?
    inline bool derives(int t, int x) const { return ta[t] != tb[t] || tc[t] == x; }
    // relations of a value w (not in V) with V; slot -1 stands for w
    struct Rel { int a, b, c, m; };
    vector<Rel> rel;
    void enumerate(u64 w) { PFS(0, "enumerate");
        rel.clear(); int z;
        const u64 Lw = L / w; const Z HW = zset(w * HC), W = zset(w); const ZD Wd = _mm512_set1_pd((double)w);
        for (int i = 0; i < nal; i += 8) {
            M8 k = tailMask(nal - i); Z y = _mm512_load_si512(av + i), hy = _mm512_load_si512(ah + i);
            unsigned sd = flt16(vf, VW, _mm512_add_epi64(hy, HW), _mm512_sub_epi64(HW, hy)), mS = sd & k, mD = sd >> 8 & k, mP = 0, mQ = 0;
            if (w > 1) {
                if (av[i] <= Lw) mP = k & flt8(vf, VW, _mm512_mullo_epi64(hy, W));
                if (av[i] * 2 <= w) { ZD iy = _mm512_load_pd(ai + i); mQ = zmaybeInt(k, _mm512_mul_pd(Wd, iy)); if (mQ) { Z q; mQ = zdivExact((M8)mQ, W, Wd, y, iy, q); } }
            }
            unsigned a = mS | mD | mP | mQ; if (a) eachBit(a, [&](int l) { int s = al[i + l]; u64 v = av[i + l];
                if ((mS >> l & 1) && (z = look(v + w)) >= 0) rel.push_back({-1, s, z, 0});
                if ((mD >> l & 1) && w > v && w - v >= v && (z = look(w - v)) >= 0) rel.push_back({s, z, -1, 0});
                if ((mP >> l & 1) && v > 1 && v <= Lw && (z = look(v * w)) >= 0) rel.push_back({-1, s, z, 1});
                if ((mQ >> l & 1) && v > 1 && v < w) { u64 q = w / v; if (q >= v && (z = look(q)) >= 0) rel.push_back({s, z, -1, 1}); } });
        }
        if (w <= L - w && (z = look(w + w)) >= 0) rel.push_back({-1, -1, z, 0});
        if (w > 1 && w <= Lw && (z = look(w * w)) >= 0) rel.push_back({-1, -1, z, 1});
    }
    bool relDerives(const Rel& r) const { return !(r.a == -1 && r.b == -1) || r.c == -1; }  // w derivable via r?
    alignas(64) u64 remM[8];   // slots that may be removed (not a start, not a target, not the free value 1)
    inline void setRemM(int s) { u64 b = 1ULL << (s & 63); if (alive[s] && removable(s) && s != one) remM[s >> 6] |= b; else remM[s >> 6] &= ~b; }
    int addLight(u64 w) { PFS(9, "addLight");   // uses rel[] from enumerate(w)
        int s = freeS.back(); freeS.pop_back(); val[s] = w; alive[s] = true;
        { int j = (int)(lower_bound(av, av + nal, w) - av), c = nal - j; memmove(av + j + 1, av + j, c * 8); memmove(ah + j + 1, ah + j, c * 8); memmove(ai + j + 1, ai + j, c * 8); memmove(al + j + 1, al + j, c * 4);
          al[j] = s; av[j] = w; ah[j] = w * HC; ai[j] = 1.0 / (double)w; nal++; u32 b, f = fltWord(w * HC, VW, b); vf[f] |= b; }
        hput(w, s); if (!inc[s].d) inc[s].grow(); sup[s] = -1; isS[s] = false; isT[s] = false;
        if (w == 1) one = s;
        setRemM(s);
        for (auto& r : rel) addTri(r.a < 0 ? s : r.a, r.b < 0 ? s : r.b, r.c < 0 ? s : r.c, r.m);
        return s;
    }
    void delLight(int s) { PFS(10, "delLight");
        while (!inc[s].empty()) delTri(inc[s].back().t);
        hdel(val[s]);
        { int j = (int)(lower_bound(av, av + nal, val[s]) - av), c = nal - j - 1; memmove(av + j, av + j + 1, c * 8); memmove(ah + j, ah + j + 1, c * 8); memmove(ai + j, ai + j + 1, c * 8); memmove(al + j, al + j + 1, c * 4); nal--;
          u32 b, f = fltWord(val[s] * HC, VW, b), w = 0; for (int i = 0; i < nal; i++) { u32 b2, f2 = fltWord(ah[i], VW, b2); w |= f2 == f ? b2 : 0; } vf[f] = w; }
        alive[s] = false; freeS.push_back(s); if (s == one) one = -1; setRemM(s);
    }
    // ---------------- pair table. It describes its own member list pv[0..np); adds and removals of V are queued and applied by syncPairs()
    // (a value that is added and removed again before the next look at the candidates costs nothing)
    double ptLoad = getenv("GC_PTL") ? atof(getenv("GC_PTL")) : 2.4;      // wanted mean number of keys per line of 8
    PairTable pt; bool ptDiff = true; vector<u64> pendAdd, pendDel; int np = 0;
    alignas(64) u64 pv[MV + 8]; alignas(64) double pi[MV + 8]; alignas(64) u64 gb[4 * MV + 64], gh[4 * MV + 64];
    static const int DPM = 1 << 15; u64 *dpa, *dpb, *dpq; int ndp = 0;     // pairs of pv with b = a * q, a > 1, q > 1
    void dpDel(u64 w) {
        int m = 0; const Z W = zset(w);
        for (int i = 0; i < ndp; i += 8) { Z a = _mm512_load_si512(dpa + i), b = _mm512_load_si512(dpb + i), q = _mm512_load_si512(dpq + i); M8 k = _mm512_mask_cmpneq_epi64_mask(_mm512_mask_cmpneq_epi64_mask(tailMask(ndp - i), a, W), b, W);
            _mm512_storeu_si512(dpa + m, _mm512_maskz_compress_epi64(k, a)); _mm512_storeu_si512(dpb + m, _mm512_maskz_compress_epi64(k, b)); _mm512_storeu_si512(dpq + m, _mm512_maskz_compress_epi64(k, q)); m += __builtin_popcount(k); }
        ndp = m;
    }
    int genPairs(u64 w, bool add) {   // all pair results of w with pv[0..np) into gb
        int n = 0; const u64 Lw = L / w; const Z W = zset(w), O = zset(1), LZ = zset(L); const ZD iW = _mm512_set1_pd(1.0 / (double)w), Wd = _mm512_set1_pd((double)w);
        auto put = [&](M8 m, Z v) { _mm512_storeu_si512(gb + n, _mm512_maskz_compress_epi64(m, v)); n += __builtin_popcount(m); };
        for (int i = 0; i < np; i += 8) {
            M8 k = tailMask(np - i); Z y = _mm512_load_si512(pv + i); ZD iy = _mm512_load_pd(pi + i);
            Z s = _mm512_add_epi64(y, W); put(_mm512_mask_cmple_epi64_mask(k, s, LZ), s);
            M8 ne = _mm512_mask_cmpneq_epi64_mask(k, y, W), lt = _mm512_cmplt_epi64_mask(y, W); put(ne, _mm512_abs_epi64(_mm512_sub_epi64(y, W)));
            if (w > 1) { M8 kp = _mm512_mask_cmple_epi64_mask(_mm512_mask_cmpgt_epi64_mask(k, y, O), y, zset(Lw)); if (kp) put(kp, _mm512_mullo_epi64(y, W)); }
            ZD t = _mm512_mask_mul_pd(_mm512_mul_pd(_mm512_cvtepi64_pd(y), iW), lt, Wd, iy);     // larger / smaller
            M8 kq = zmaybeInt(ne, t); if (kq) {
                Z N = _mm512_mask_mov_epi64(y, lt, W), D = _mm512_mask_mov_epi64(W, lt, y), q; ZD iD = _mm512_mask_mov_pd(iW, lt, iy);
                kq = zdivExact(_mm512_mask_cmpgt_epi64_mask(kq, D, O), N, _mm512_cvtepi64_pd(N), D, iD, q); if (kq) { put(kq, q); if (add) { alignas(64) u64 q8[8]; _mm512_store_si512(q8, q); eachBit(kq, [&](int l) { u64 v = pv[i + l]; if (ndp < DPM - 16) { dpa[ndp] = min(v, w); dpb[ndp] = max(v, w); dpq[ndp++] = q8[l]; } }); } } }
        }
        for (int i = 0; i < n; i += 8) _mm512_store_si512(gh + i, PairTable::zhash(_mm512_load_si512(gb + i)));
        if (pfe) { const int sh = 64 - pt.b; for (int i = 0; i < n; i++) _mm_prefetch((const char*)(pt.tab + (gh[i] >> sh) * 8), _MM_HINT_T0); }
        return n;
    }
    bool pfe = getenv("GC_PF") != nullptr;
    void pairAdd(u64 w) { PFS(1, "pairAdd"); pv[np] = w; pi[np] = 1.0 / (double)w; np++; int n = genPairs(w, true); pt.incAll(gh, gb, n); }
    void pairDel(u64 w) { PFS(2, "pairDel"); int n = genPairs(w, false); dpDel(w); pt.decAll(gh, n); int j = 0; while (pv[j] != w) j++; np--; pv[j] = pv[np]; pi[j] = pi[np]; }
    void rebuildPairs() { PFS(3, "rebuildPairs");
        int b = 12; while ((double)(1 << b) * ptLoad < (double)nal * nal * 1.1 && b < 18) b++;
        for (;; b++) { pt.init(b); np = 0; ndp = 0; for (int i = 0; i < nal && !pt.tooSmall; i++) pairAdd(av[i]); if (b >= 20 || (!pt.tooSmall && (double)pt.live <= 1.2 * ptLoad * (double)(1 << b))) break; }
        pendAdd.clear(); pendDel.clear(); ptDiff = false;
    }
    void syncPairs() { PFS(19, "syncPairs");
        if (!ptDiff && pendAdd.empty() && pendDel.empty()) return;
        if (ptDiff) {   // after a load: compare the member lists
            pendAdd.clear(); pendDel.clear(); bool in[MV]; memset(in, 0, sizeof in);
            for (int i = 0; i < np; i++) { int s = look(pv[i]); if (s < 0) pendDel.push_back(pv[i]); else in[s] = true; }
            for (int i = 0; i < nal; i++) if (!in[al[i]]) pendAdd.push_back(av[i]);
            ptDiff = false; if (!pt.tab || (int)(pendAdd.size() + pendDel.size()) * 2 > nal) { rebuildPairs(); return; }
        }
        for (u64 v : pendDel) pairDel(v);
        for (u64 v : pendAdd) pairAdd(v);
        pendAdd.clear(); pendDel.clear();
        if (pt.tooSmall || (double)pt.live > 1.4 * ptLoad * (double)(1 << pt.b)) rebuildPairs();
    }
    static inline bool cancel(vector<u64>& q, u64 w) { for (size_t i = 0; i < q.size(); i++) if (q[i] == w) { q[i] = q.back(); q.pop_back(); return true; } return false; }
    bool canAdd() const { return nal < MV - 8 && nTri + 4 * nal + 64 < MT; }
    int addFull(u64 w) {   // add w (must be derivable; rel[] from enumerate(w)); sets sup randomly among deriving triples
        int s = addLight(w); int nd = 0;
        if (s != one) for (const IE& e : inc[s]) if (!(e.fl & 2) && rng(++nd) == 0) sup[s] = e.t;   // 1 = k / k needs no triple
        if (!ptDiff && !cancel(pendDel, w)) pendAdd.push_back(w);
        return s;
    }
    void delFull(int s) { if (!ptDiff && !cancel(pendAdd, val[s])) pendDel.push_back(val[s]); delLight(s); }
    // ---------------- exact removable set. Row Rb[v] = set of slots u such that v is derivable without u (least fixpoint over the triples).
    // u can be removed iff u is in Rb[v] for all v != u.
    static const int SD = 10, GM = 64;
    alignas(64) u64 Rb[MV + 1][8]; bool Rok = false; int depth = 0;
    struct Grp { int n; u16 g[GM]; } grp[SD]; alignas(64) u64 Sn[SD][MV][8];   // Sn[d] = matrix before the values grp[d] were added
    alignas(64) u64 Mset[8]; int nM = 0; ll stFull = 0, stRest = 0, stSweep = 0;
    static inline Z bitZ(int v) { return _mm512_maskz_set1_epi64((M8)(1u << (v >> 6)), (ll)(1ULL << (v & 63))); }
    alignas(64) u64 nb[MV][8];           // nb[v] = all bits but v
    inline Z nbit(int v) const { return _mm512_load_si512(nb[v]); }
    inline Z row(int v) const { return _mm512_load_si512(Rb[v]); }
    inline bool rbit(int v, int u) const { return Rb[v][u >> 6] >> (u & 63) & 1; }   // v derivable without u?
    u16 wl[MV + 1]; bool inq[MV] = {};
    inline void relax(int y, Z g, int& qt) {
        Z o = row(y), nw = _mm512_ternarylogic_epi64(o, g, nbit(y), 0x08);      // ~o & g & nb
        _mm512_store_si512(Rb[y], _mm512_or_si512(o, nw));       // branch-free: changes are unpredictable
        bool c = _mm512_test_epi64_mask(nw, nw) != 0; wl[qt & (MV - 1)] = (u16)y; qt += c & !inq[y]; inq[y] |= c;
    }
    inline Z pull(int v) const {      // OR over the triples deriving v of (row p & row q)
        Z a = _mm512_setzero_si512(); const IE* e = inc[v].d; const int n = inc[v].n;
        for (int i = 0; i < n; i += 4) { a = _mm512_ternarylogic_epi64(a, row(e[i].p), row(e[i].q), 0xF8); a = _mm512_ternarylogic_epi64(a, row(e[i + 1].p), row(e[i + 1].q), 0xF8);
            a = _mm512_ternarylogic_epi64(a, row(e[i + 2].p), row(e[i + 2].q), 0xF8); a = _mm512_ternarylogic_epi64(a, row(e[i + 3].p), row(e[i + 3].q), 0xF8); }
        return a;
    }
    // add g[] to V: rows are valid for V without g[]. save: copy the old rows to *save; from: take the old rows from *from
    void rAddGroup(const u16* g, int m, u64 (*save)[8] = nullptr, u64 (*from)[8] = nullptr) {
        Z bits = _mm512_setzero_si512(); for (int i = 0; i < m; i++) bits = _mm512_or_si512(bits, bitZ(g[i]));
        if (from) for (int i = 0; i < nal; i++) { int v = al[i]; _mm512_store_si512(Rb[v], _mm512_or_si512(_mm512_load_si512(from[v]), bits)); }
        else if (save) for (int i = 0; i < nal; i++) { int v = al[i]; Z r = row(v); _mm512_store_si512(save[v], r); _mm512_store_si512(Rb[v], _mm512_or_si512(r, bits)); }
        else for (int i = 0; i < nal; i++) { int v = al[i]; _mm512_store_si512(Rb[v], _mm512_or_si512(row(v), bits)); }
        for (int i = 0; i < m; i++) _mm512_store_si512(Rb[g[i]], g[i] == one ? _mm512_andnot_si512(bitZ(one), zset(~0ULL)) : _mm512_setzero_si512());
        int qh = 0, qt = 0;
        for (int i = 0; i < m; i++) { if (g[i] == one) { inq[one] = true; wl[qt++] = (u16)one; } else relax(g[i], pull(g[i]), qt); }
        while (qh < qt) {
            int v = wl[qh++ & (MV - 1)]; inq[v] = false;
            for (const IE& e : inc[v]) { Z r = row(v);
                if (e.fl == 0) { relax(e.p, _mm512_and_si512(r, row(e.q)), qt); relax(e.q, _mm512_and_si512(r, row(e.p)), qt); }
                else if (e.fl & 2) relax(e.fl >> 2, r, qt); }
        }
    }
    u16 rs[MV]; int nrk = 0;      // slots in the order of their last change in the previous full pass; new slots come last
    void rFull() { PFS(5, "rFull");
        stFull++; const Z all = zset(~0ULL); u8 seen[MV]; memset(seen, 0, sizeof seen); u16 o1[MV]; int n = 0;
        for (int i = 0; i < nal; i++) _mm512_store_si512(Rb[al[i]], _mm512_setzero_si512());
        for (int s : seeds) { _mm512_store_si512(Rb[s], all); seen[s] = 1; }
        if (one >= 0 && !isS[one]) { _mm512_store_si512(Rb[one], nbit(one)); seen[one] = 1; }
        for (int i = 0; i < nrk; i++) { int v = rs[i]; if (alive[v] && !seen[v]) { seen[v] = 1; o1[n++] = (u16)v; } }
        for (int i = 0; i < nal; i++) if (!seen[al[i]]) o1[n++] = (u16)al[i];
        // Gauss-Seidel sweeps from below until nothing changes
        u8 lc[MV]; memset(lc, 0, sizeof lc); int sw = 1;
        for (;; sw++) { stSweep++; Z any = _mm512_setzero_si512();
            for (int i = 0; i < n; i++) { int v = o1[i]; Z o = row(v), a = _mm512_ternarylogic_epi64(o, pull(v), nbit(v), 0xF8), d = _mm512_xor_si512(a, o); _mm512_store_si512(Rb[v], a); any = _mm512_or_si512(any, d);
                lc[v] = _mm512_test_epi64_mask(d, d) ? (u8)min(sw, 7) : lc[v]; }
            if (!_mm512_test_epi64_mask(any, any)) break; }
        nrk = 0; for (int k = 0; k <= 7 && nrk < n; k++) for (int i = 0; i < n; i++) { rs[nrk] = o1[i]; nrk += lc[o1[i]] == k; }
        Rok = true; depth = 0;
    }
    void calcM() { PFS(8, "calcM");
        // every row has a 0 at its own bit (starts and the free 1 aside): u is removable iff that is the only 0 in column u
        Z z1 = _mm512_setzero_si512(), z2 = z1; for (int i = 0; i < nal; i++) { Z r = row(al[i]); z2 = _mm512_ternarylogic_epi64(z2, z1, r, 0xF4); z1 = _mm512_ternarylogic_epi64(z1, z1, r, 0xF5); }   // z2 |= z1 & ~r; z1 |= ~r
        Z m = _mm512_andnot_si512(z2, _mm512_load_si512(remM));
        _mm512_store_si512(Mset, m); nM = 0; for (u64 w : Mset) nM += __builtin_popcountll(w);      // (no VPOPCNTDQ: the code runs on any AVX-512 F/DQ/BW/VL machine)
    }
    inline void ensureR() { if (!Rok) { rFull(); calcM(); } }
    inline void touchR() { Rok = false; depth = 0; }      // any change of V that is not reported by rAdded / rRemoved
    void rAdded(int s) { PFS(6, "rAdded");   // s was just added to V (matrix valid before)
        if (!Rok) return; u16 g = (u16)s;
        if (depth < SD) { grp[depth].n = 1; grp[depth].g[0] = g; rAddGroup(&g, 1, Sn[depth]); depth++; }
        else if (grp[depth - 1].n < GM) { grp[depth - 1].g[grp[depth - 1].n++] = g; rAddGroup(&g, 1); } else { touchR(); return; }
        calcM();
    }
    void rRemoved(int u) { PFS(7, "rRemoved");   // u was just removed from V (slot number u)
        if (!Rok) return;
        for (int d = depth; d-- > 0;) { Grp& G = grp[d]; int j = 0; while (j < G.n && G.g[j] != u) j++; if (j == G.n) continue;
            G.g[j] = G.g[--G.n]; for (int k = d + 1; k < depth; k++) for (int i = 0; i < grp[k].n; i++) { if (G.n == GM) { touchR(); return; } G.g[G.n++] = grp[k].g[i]; }
            depth = d; if (G.n) { depth = d + 1; rAddGroup(G.g, G.n, nullptr, Sn[d]); }
            else for (int i = 0; i < nal; i++) { int v = al[i]; _mm512_store_si512(Rb[v], _mm512_load_si512(Sn[d][v])); }
            calcM(); stRest++; return; }
        touchR();
    }
    inline int pickM() {   // uniform removable value
        int r = (int)rng(nM); for (int w = 0;; w++) { int c = __builtin_popcountll(Mset[w]); if (r < c) return w * 64 + (int)__builtin_ctzll(_pdep_u64(1ULL << r, Mset[w])); r -= c; }
    }
    // would p be removable if x were a free value? (matrix valid; exact)
    bool removableIfFree(int p, int x) {
        int n = 0; int* D = Dl; const int w = p >> 6; const u64 b = 1ULL << (p & 63);
        for (int i = 0; i < nal; i++) { int v = al[i]; if (!(Rb[v][w] & b) && v != p) D[n++] = v; }
        if (!n) return true;
        if (rbit(x, p)) return false;            // x does not depend on p: freeing x changes nothing
        for (int i = 0; i < n; i++) lost[D[i]] = true;
        lost[p] = true; lost[x] = false; int left = n - 1, qt = 0; que[qt++] = x;
        for (int qh = 0; qh < qt && left; qh++) { int v = que[qh];
            for (const IE& e : inc[v]) { int th;
                if (e.fl == 0) { if (lost[e.p] == lost[e.q]) continue; th = lost[e.p] ? e.p : e.q; } else if ((e.fl & 2) && lost[e.fl >> 2]) th = e.fl >> 2; else continue;
                if (th == p) continue; lost[th] = false; left--; que[qt++] = th; } }
        for (int i = 0; i < n; i++) lost[D[i]] = false; lost[p] = false;
        return left == 0;
    }
    // ---------------- load / closure
    bool closureOrder(bool setSup) {
        if (setSup) for (int i = 0; i < nal; i++) sup[al[i]] = -1;
        memset(vis, 0, sizeof vis); int qt = 0;
        for (int s : seeds) { vis[s] = true; que[qt++] = s; }
        if (one >= 0 && !vis[one]) { vis[one] = true; que[qt++] = one; }
        memset(pop, 0, sizeof pop);
        for (int qh = 0; qh < qt; qh++) {
            int v = que[qh]; pop[v] = true;       // a triple fires when its second member leaves the queue (same order as a counting closure)
            for (const IE& e : inc[v]) {
                int th; if (e.fl == 0) { if (pop[e.p]) th = e.q; else if (pop[e.q]) th = e.p; else continue; } else if (e.fl & 2) th = e.fl >> 2; else continue;
                if (!vis[th]) { vis[th] = true; if (setSup) sup[th] = e.t; que[qt++] = th; }
            }
        }
        return qt == nal;
    }
    bool buildSupport() { return closureOrder(true); }
    bool closureFull() { return closureOrder(false); }   // debug: closure covers V?
    bool loadSet(const vector<u64>& S) {
        while (nal) delLight(al[nal - 1]);
        touchR(); ptDiff = true;
        seeds.clear(); nStart = 0; one = -1;
        for (u64 v : P.start) if (look(v) < 0) { enumerate(v); int s = addLight(v); isS[s] = true; setRemM(s); seeds.push_back(s); nStart++; }
        int ix = 0;
        for (u64 v : S) if (v >= 1 && v <= L && look(v) < 0 && canAdd()) { enumerate(v); int s = addLight(v); posv[s] = ix++; }
        for (int s : seeds) posv[s] = -1;
        for (u64 t : P.targets) { int s = look(t); if (s >= 0) { isT[s] = true; setRemM(s); } }
        zeroed.clear(); memset(lost, 0, sizeof lost); memset(gone, 0, sizeof gone); lost[DZ] = true;
        bool ok = buildSupport();
        for (u64 t : P.targets) if (look(t) < 0) ok = false;
        return ok;
    }
    vector<u64> curSet() const { vector<u64> r; for (int i = 0; i < nal; i++) if (!isS[al[i]]) r.push_back(av[i]); return r; }
    vector<u64> curSetOrdered() const {   // by posv
        vector<pair<double, u64>> v; for (int i = 0; i < nal; i++) if (!isS[al[i]]) v.push_back({posv[al[i]], av[i]});
        sort(v.begin(), v.end()); vector<u64> r; for (auto& p : v) r.push_back(p.second); return r;
    }
    // ---------------- removal test on the support DAG
    // exact quick rejection: a value supported through u that has no other deriving triple cannot be re-derived
    inline bool blocked(int u) const {
        auto f = [&](int y, int t) { return sup[y] == t && nd[y] == 1 && !fre(y) && !lost[y] && !freeMark[y]; };
        for (const IE& e : inc[u]) if (f(e.p, e.t) || f(e.q, e.t) || ((e.fl & 2) && f(e.fl >> 2, e.t))) return true;
        return false;
    }
    bool tryRemove(int u) { PFS(4, "tryRemove");
        ns.clear(); if (blocked(u)) return false;
        nL1 = 0; L1[nL1++] = u; lost[u] = true;
        for (int h = 0; h < nL1; h++) for (const IE& e : inc[L1[h]]) {
            if (sup[e.p] == e.t && !lost[e.p] && !freeMark[e.p]) { lost[e.p] = true; L1[nL1++] = e.p; }
            if (sup[e.q] == e.t && !lost[e.q] && !freeMark[e.q]) { lost[e.q] = true; L1[nL1++] = e.q; }
            if (e.fl & 2) { int y = e.fl >> 2; if (sup[y] == e.t && !lost[y] && !freeMark[y]) { lost[y] = true; L1[nL1++] = y; } }
        }
        size_t need = (size_t)nL1 - 1; int q1 = 0;
        for (int i = 1; i < nL1 && ns.size() < need; i++) {
            int x = L1[i]; if (!lost[x]) continue;
            for (const IE& e : inc[x]) if (derivesOK(e)) { lost[x] = false; ns.push_back({x, e.t}); Q1[q1++] = x; break; }
            while (q1) {
                int v = Q1[--q1];
                for (const IE& e : inc[v]) {   // members of a triple of v that became derivable through it
                    if (e.fl == 0) {
                        if (lost[e.p] == lost[e.q]) continue; int y = lost[e.p] ? e.p : e.q; if (y == u || gone[y]) continue;
                        lost[y] = false; ns.push_back({y, e.t}); Q1[q1++] = y;
                    } else if (e.fl & 2) { int y = e.fl >> 2; if (lost[y] && y != u && !gone[y]) { lost[y] = false; ns.push_back({y, e.t}); Q1[q1++] = y; } }
                }
            }
        }
        bool ok = ns.size() == need;
        for (int i = 0; i < nL1; i++) lost[L1[i]] = false;
        return ok;
    }
    void commitRemove(int u) {   // after a successful tryRemove(u). The caller reports the change to the matrix (rRemoved / touchR)
        auto touch = [&](int t) { if (t < 0 || !recZeroed) return; zeroed.push_back(ta[t]); zeroed.push_back(tb[t]); zeroed.push_back(tc[t]); };
        for (auto& pr : ns) { touch(sup[pr.first]); sup[pr.first] = pr.second; }
        touch(sup[u]); delFull(u);
    }
    int pruneZeroed(int keep) {
        int removed = 0;
        while (!zeroed.empty()) {
            int j = (int)rng(zeroed.size()); int u = zeroed[j]; zeroed[j] = zeroed.back(); zeroed.pop_back();
            if (u == keep || !alive[u] || !removable(u)) continue;
            if (tryRemove(u)) { commitRemove(u); removed++; touchR(); }
        }
        return removed;
    }
    int pruneAll(int keep) {
        int removed = 0; bool ch = true;
        while (ch) {
            ch = false; vector<int> o;
            for (int i = 0; i < nal; i++) if (removable(al[i]) && al[i] != keep) o.push_back(al[i]);
            for (size_t i = o.size(); i > 1; i--) swap(o[i - 1], o[rng(i)]);
            for (int u : o) if (alive[u] && tryRemove(u)) { commitRemove(u); removed++; ch = true; }
        }
        touchR(); zeroed.clear(); return removed;
    }
    // =====================================================================================
    // Scheduler: value set -> program with <= 48 registers.
    // state: order of non-start values + one derivation per value. SA moves: relocate a value in its window,
    // switch derivation. cost = 16*overflow + near(46).
    struct Der { int p, q; char op; };
    struct Sched {
        int N = 0, k = 0;              // local ids: 0..k-1 starts (register order), k..N-1 others
        vector<u64> v; vector<vector<Der>> opts; vector<int> slotOf;
        vector<int> seq, ch, idx, lastU, die; vector<vector<int>> users;
    } sc;
    int R = 48;
    void schedBuild() {
        auto& S = sc; S.v.clear(); S.opts.clear(); S.slotOf.clear();
        vector<int> loc(MV, -1);
        for (size_t i = 0; i < P.start.size(); i++) { int s = look(P.start[i]); if (s >= 0 && loc[s] < 0) { loc[s] = (int)S.v.size(); S.v.push_back(val[s]); S.slotOf.push_back(s); } }
        S.k = (int)S.v.size();
        for (int i = 0; i < nal; i++) { int s = al[i]; if (loc[s] < 0) { loc[s] = (int)S.v.size(); S.v.push_back(val[s]); S.slotOf.push_back(s); } }
        S.N = (int)S.v.size(); S.opts.assign(S.N, {});
        for (int i = S.k; i < S.N; i++) {
            int x = S.slotOf[i];
            if (x == one) { for (int j = 0; j < S.N; j++) if (j != i) S.opts[i].push_back({j, j, '/'}); continue; }
            for (int t : inc[x]) {
                int a = ta[t], b = tb[t], c = tc[t];
                if (a == b) { if (c == x) S.opts[i].push_back({loc[a], loc[a], tm[t] ? '*' : '+'}); }
                else if (c == x) S.opts[i].push_back({loc[a], loc[b], tm[t] ? '*' : '+'});
                else { int o = (a == x) ? b : a; S.opts[i].push_back({loc[c], loc[o], tm[t] ? '/' : '-'}); }
            }
        }
    }
    bool schedInit() {   // guided closure order; random derivation among ready ones
        auto& S = sc; int N = S.N, k = S.k;
        S.seq.clear(); S.ch.assign(N, -1);
        vector<char> done(N, 0); for (int i = 0; i < k; i++) done[i] = 1;
        // readiness by brute force with priority = posv + noise
        vector<double> pri(N);
        for (int i = k; i < N; i++) pri[i] = posv[S.slotOf[i]] + rng.u() * 3.0;
        vector<int> cnt(N, 0);
        // simple O(N^2 * deg) loop, fine for N <= 600
        int remaining = N - k;
        while (remaining > 0) {
            int best = -1; double bp = 1e18;
            for (int i = k; i < N; i++) if (!done[i] && pri[i] < bp) {
                bool ok = false; for (auto& d : S.opts[i]) if (done[d.p] && done[d.q]) { ok = true; break; }
                if (ok) { bp = pri[i]; best = i; }
            }
            if (best < 0) return false;
            int nd = 0; for (int j = 0; j < (int)S.opts[best].size(); j++) { auto& d = S.opts[best][j]; if (done[d.p] && done[d.q] && rng(++nd) == 0) S.ch[best] = j; }
            done[best] = 1; S.seq.push_back(best); remaining--;
        }
        return true;
    }
    // keep derivations, reorder by greedy list scheduling (free the most operands; avoid creating live values)
    void schedGreedyReorder(double noise) {
        auto& S = sc; int N = S.N, k = S.k; int n = (int)S.seq.size();
        vector<int> remUses(N, 0), indeg(N, 0); vector<vector<int>> users(N);
        for (int x : S.seq) { auto& d = S.opts[x][S.ch[x]];
            remUses[d.p]++; users[d.p].push_back(x); if (d.q != d.p) { remUses[d.q]++; users[d.q].push_back(x); }
            indeg[x] = (d.p >= k ? 1 : 0) + (d.q != d.p && d.q >= k ? 1 : 0); }
        vector<int> ready; for (int x : S.seq) if (indeg[x] == 0) ready.push_back(x);
        vector<int> out; out.reserve(n);
        while (!ready.empty()) {
            int bi = 0; double bs = -1e18;
            for (int i = 0; i < (int)ready.size(); i++) {
                int x = ready[i]; auto& d = S.opts[x][S.ch[x]];
                int freed = (remUses[d.p] == 1 ? 1 : 0) + (d.q != d.p && remUses[d.q] == 1 ? 1 : 0);
                double sc2 = freed - (users[x].empty() ? 0 : 1) - 1e-4 * posv[S.slotOf[x]] + noise * rng.u();
                if (sc2 > bs) { bs = sc2; bi = i; }
            }
            int x = ready[bi]; ready[bi] = ready.back(); ready.pop_back(); out.push_back(x);
            auto& d = S.opts[x][S.ch[x]]; remUses[d.p]--; if (d.q != d.p) remUses[d.q]--;
            for (int u : users[x]) if (--indeg[u] == 0) ready.push_back(u);
        }
        if ((int)out.size() == n) S.seq = out;
    }
    // evaluates the schedule; returns 16*overflow + near
    int schedCost(int& ov) {
        auto& S = sc; int n = (int)S.seq.size();
        S.lastU.assign(S.N, -1);
        for (int i = 0; i < n; i++) { auto& d = S.opts[S.seq[i]][S.ch[S.seq[i]]]; S.lastU[d.p] = i; S.lastU[d.q] = i; }
        S.die.assign(n + 1, 0);
        int cur = 0; ov = 0; int nearc = 0;
        for (int i = 0; i < S.k; i++) if (S.lastU[i] >= 0) { cur++; S.die[S.lastU[i]]++; }
        for (int i = 0; i < n; i++) {
            int x = S.seq[i]; int need = cur - S.die[i] + 1;
            if (need > R) ov += need - R;
            if (need > R - 2) nearc += need - (R - 2);
            cur -= S.die[i]; if (S.lastU[x] > i) { cur++; S.die[S.lastU[x]]++; }
        }
        return ov * 16 + nearc;
    }
    bool schedAnneal(int iters, double T0) {
        auto& S = sc; int n = (int)S.seq.size(); int ov; int cur = schedCost(ov); if (ov == 0) return true;
        S.idx.assign(S.N, -1); for (int i = 0; i < n; i++) S.idx[S.seq[i]] = i;
        S.users.assign(S.N, {});
        for (int x : S.seq) { auto& d = S.opts[x][S.ch[x]]; S.users[d.p].push_back(x); if (d.q != d.p) S.users[d.q].push_back(x); }
        auto rmUser = [&](int p, int x) { auto& v = S.users[p]; for (size_t i = 0; i < v.size(); i++) if (v[i] == x) { v[i] = v.back(); v.pop_back(); return; } };
        for (int it = 0; it < iters; it++) {
            double T = T0 * (1.0 - (double)it / iters) + 0.05;
            int i = (int)rng(n), x = S.seq[i];
            if (rng(6) == 0) {   // switch derivation
                auto& O = S.opts[x]; if (O.size() < 2) continue;
                int j = (int)rng(O.size()); if (j == S.ch[x]) continue;
                auto& d = O[j]; if (S.idx[d.p] >= i || S.idx[d.q] >= i) continue;
                int oj = S.ch[x]; S.ch[x] = j; int ov2; int c2 = schedCost(ov2);
                if (c2 <= cur || rng.u() < exp((cur - c2) / T)) {
                    cur = c2; auto& od = O[oj]; rmUser(od.p, x); if (od.q != od.p) rmUser(od.q, x);
                    S.users[d.p].push_back(x); if (d.q != d.p) S.users[d.q].push_back(x);
                    if (ov2 == 0) return true;
                } else S.ch[x] = oj;
                continue;
            }
            auto& d = S.opts[x][S.ch[x]];
            int lo = max(S.idx[d.p], S.idx[d.q]) + 1, hi = n - 1;
            for (int u : S.users[x]) hi = min(hi, S.idx[u] - 1);
            if (hi <= lo) continue;
            int j = lo + (int)rng(hi - lo + 1); if (j == i) continue;
            auto mv = [&](int f, int t) { if (f < t) rotate(S.seq.begin() + f, S.seq.begin() + f + 1, S.seq.begin() + t + 1); else rotate(S.seq.begin() + t, S.seq.begin() + f, S.seq.begin() + f + 1); };
            mv(i, j); int ov2; int c2 = schedCost(ov2);
            if (c2 <= cur || rng.u() < exp((cur - c2) / T)) { cur = c2; for (int q = min(i, j); q <= max(i, j); q++) S.idx[S.seq[q]] = q; if (ov2 == 0) return true; }
            else mv(j, i);
        }
        return false;
    }
    bool schedEmit(vector<Ins>& out) {
        auto& S = sc; int n = (int)S.seq.size();
        S.lastU.assign(S.N, -1);
        for (int i = 0; i < n; i++) { auto& d = S.opts[S.seq[i]][S.ch[S.seq[i]]]; S.lastU[d.p] = i; S.lastU[d.q] = i; }
        vector<int> reg(S.N, -1), occ(48, -1);
        for (size_t r = 0; r < P.start.size(); r++) { int s = look(P.start[r]); if (s < 0) continue;
            for (int i = 0; i < S.k; i++) if (S.slotOf[i] == s && reg[i] < 0 && S.lastU[i] >= 0) { reg[i] = (int)r; occ[r] = i; } }
        out.clear();
        for (int i = 0; i < n; i++) {
            int x = S.seq[i]; auto& d = S.opts[x][S.ch[x]]; int r1 = reg[d.p], r2 = reg[d.q];
            if (r1 < 0 || r2 < 0) return false;
            if (S.lastU[d.p] == i) occ[r1] = -1;
            if (S.lastU[d.q] == i) occ[r2] = -1;
            int dd = -1; for (int r = 0; r < R; r++) if (occ[r] < 0) { dd = r; break; }
            if (dd < 0) return false;
            out.push_back({d.op, r1, r2, dd}); reg[x] = dd; if (S.lastU[x] > i) occ[dd] = x;
        }
        return validateProg(P, out) == (int)out.size();
    }
    double schedTime = 0; ll stSched = 0, stSchedFail = 0;
    bool schedule(vector<Ins>& out, int tries, int iters) {
        double t0 = nowSec(); stSched++;
        schedBuild(); bool ok = false;
        for (int i = 0; i < tries && !ok; i++) {
            if (!schedInit()) break;
            if (i % 2 == 1) schedGreedyReorder(i > 2 ? 0.6 : 0.0);
            if (schedAnneal(iters, 1.5) && schedEmit(out)) ok = true;
        }
        if (ok) { for (int i = 0; i < (int)sc.seq.size(); i++) posv[sc.slotOf[sc.seq[i]]] = i; }
        if (!ok) stSchedFail++;
        schedTime += nowSec() - t0;
        return ok;
    }
};
