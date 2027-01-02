// Annealing walk over value sets: swap moves, shallow CPU rebuilds, deep (GPU) rebuilds, scheduling.
#pragma once
#include "engine.h"

struct Hit { uint32_t kind, info; u64 a, b, c; };   // shared with the GPU oracle
enum HitKind { HK_SPLIT2 = 1, HK_SPLIT1 = 2, HK_NEARK = 3, HK_NEARALL = 4, HK_HORNER2 = 5, HK_HORNER3 = 6, HK_NEARK1 = 7, HK_HORNER1 = 8, HK_SPLITK2 = 9, HK_SPLITK1 = 10 };

struct DeepQuery {   // input to the GPU oracle
    u64 X = 0, L = 0; int lim = 0; vector<u64> Xs; vector<int> Ybase; vector<u64> extra1, extra2;   // lookup-only table entries (cost 1 / 2)
    vector<u64> K;            // sorted
    vector<u64> S1;           // S1 \ K (sorted)
    vector<unsigned char> KC, SC;   // per-entry costs (0/1 for K, 1/2 for S1); empty = defaults
    vector<u64> Y; vector<int> Yextra;   // split targets (Y[0] = X, extra 0; shifted targets extra 1)
    bool horner3 = false, shifts = false, split2 = true, horner3full = true;
    bool useProd = false; vector<u64> SP;   // S1 x S1 product table (cost 3)
    bool split2Sub = false;                 // split2 only over S1 entries of cost 2 (derived from borrowed / kept values)
};
struct GpuIface { virtual void query(const DeepQuery& q, vector<Hit>& hits, double& gpuMs) = 0; virtual ~GpuIface() {} };

struct Walker : Engine {
    // parameters
    double rbFrac = 0.6, big = 0.3, pu0 = 0.02, pu1 = 0.0005, rbUpP = 0.25; int cap = 3, capSwap = 8, cycles = 4;
    int deepRmCap = 10; int deepSlackP = 4; // 1/deepSlackP chance of +1 slack
    double pPlateauDeep = 1.0;
    bool verbose = false;
    // state
    bool gcMode = false; double gcUp = 0;   // gcUp = exp(-beta): chance to accept +1
    int fMin = getenv("GW_FMIN") ? atoi(getenv("GW_FMIN")) : 3; int gBest = 0; int best = 0; vector<Ins> bestProg; vector<u64> bestSet; int startLen = 0;
    double pUpCur = 0;
    // stats
    ll stProp = 0, stSwap = 0, stUp = 0, stRb = 0, stRbHit = 0, stRbAcc = 0, stDown = 0, stDeep = 0, stDeepHits = 0, stDeepAcc = 0, stDeepGain = 0, stDeepPlat = 0;
    ll stUnsched = 0; double gpuMsTot = 0, deepCpuTime = 0;
    vector<vector<u64>> unschedSets;
    int lastFailCost = INT_MAX; ll movesSinceFail = 0;
    GpuIface* gpu = nullptr;
    mutex* gpuMtx = nullptr;

    Walker(const Puzzle& p, u64 seed) : Engine(p, seed) {}
    U64Set pban; bool hasPban = false;   // permanently banned values
    inline bool isPB(u64 v) const { return hasPban && pban.has(v); }

    // ---------------- improvement handling
    void onState() {
        if (gcMode) return;
        int c = cost();
        if (c >= best) return;
        if (c >= gBest && gBest > 0 || gBest == 0) { best = c; bestSet = curSetOrdered(); stDown++; return; }   // only a local best: no register check needed yet
        if (c >= lastFailCost && movesSinceFail < 300) return;
        vector<Ins> out;
        bool ok = schedule(out, 3, 60000);
        if (!ok) ok = schedule(out, 6, 250000);
        if (ok && (int)out.size() < best) {
            best = (int)out.size(); bestProg = out; bestSet = curSetOrdered(); stDown++; lastFailCost = INT_MAX;
            if (verbose) fprintf(stderr, "  %s new best %d\n", P.id.c_str(), best);
        } else if (!ok) {
            stUnsched++; lastFailCost = c; movesSinceFail = 0;
            if (unschedSets.size() < 20) unschedSets.push_back(curSetOrdered());
        }
    }
    // ---------------- rebuild context
    struct RB {
        vector<int> xs; vector<u64> Xs; u64 X = 0; vector<int> Rm; vector<u64> K, K0; U64Set kset, rmset, k0set, borrow; bool withBorrow = false; vector<u64> S1; vector<unsigned char> KC, SC; vector<u64> bits, SP; bool prodOn = false; bool withRm = false; vector<int> supOrig;
    } rb;
    static const int BB = 21;
    inline bool bit(u64 v) const { u64 h = v * HC >> (64 - BB); return rb.bits[h >> 6] >> (h & 63) & 1; }
    inline void setbit(u64 v) { u64 h = v * HC >> (64 - BB); rb.bits[h >> 6] |= 1ULL << (h & 63); }
    vector<pair<int, int>> undoSup;
    // values that become removable if all xs were free; sets gone[] for them (caller must call releaseRm)
    int computeRmMulti(const vector<int>& xs, int capRm) { PFS(12, "computeRm");
        rb.xs = xs; rb.Xs.clear(); for (int x : xs) rb.Xs.push_back(val[x]); rb.X = rb.Xs[0];
        rb.Rm.clear(); undoSup.clear(); rb.supOrig.assign(sup, sup + MV);
        vector<int> qu; for (int x : xs) freeMark[x] = true;
        auto pushT = [&](int t) { if (t < 0) return; int m3[3] = {ta[t], tb[t], tc[t]}; for (int y : m3) if (!freeMark[y]) qu.push_back(y); };
        for (int x : xs) pushT(sup[x]);
        while (!qu.empty() && (int)rb.Rm.size() < capRm) {
            int j = (int)rng(qu.size()), r = qu[j]; qu[j] = qu.back(); qu.pop_back();
            if (gone[r] || !removable(r) || freeMark[r]) continue;
            if (tryRemove(r)) {
                for (auto& pr : ns) { undoSup.push_back({pr.first, sup[pr.first]}); pushT(sup[pr.first]); sup[pr.first] = pr.second; }
                pushT(sup[r]); gone[r] = lost[r] = true; rb.Rm.push_back(r);
            }
        }
        return (int)rb.Rm.size();
    }
    // exact test for |Rm(x)| >= 1: one of the support parents of x becomes removable when x is free
    bool anyRm(int x) { PFS(11, "anyRm");
        ensureR(); int t = sup[x]; if (t < 0) return false;
        int a = ta[t], b = tb[t], c = tc[t], p = a == x ? b : a, q = c == x ? b : c;
        return (removable(p) && removableIfFree(p, x)) || (q != p && removable(q) && removableIfFree(q, x));
    }
    int computeRm(int x, int capRm) { return computeRmMulti({x}, capRm); }
    void releaseRm() {
        for (size_t i = undoSup.size(); i-- > 0;) sup[undoSup[i].first] = undoSup[i].second;
        undoSup.clear();
        for (int r : rb.Rm) gone[r] = lost[r] = false;
        for (int x : rb.xs) freeMark[x] = false;
    }
    // closure of the seeds without the freed xs and gone values: que[0..qt), vis[]. Requires gone[] / freeMark[] set.
    int closureK() { PFS(14, "closureK");
        memset(vis, 0, sizeof vis); int qt = 0;
        for (int s : seeds) { vis[s] = true; que[qt++] = s; }
        if (one >= 0 && !vis[one] && !gone[one] && !freeMark[one]) { vis[one] = true; que[qt++] = one; }
        for (int qh = 0; qh < qt; qh++) { int v = que[qh];
            const IE* e = inc[v].d; const int n = inc[v].n;
            for (int i = 0; i < n; i += 2) for (int k = 0; k < 2; k++) {     // branch-free: one member known, one not -> append the other
                const IE& d = e[i + k]; const bool a = vis[d.p], b = vis[d.q]; const int th = a ? d.q : d.p; const bool c = (a ^ b) & !freeMark[th] & !gone[th];
                que[qt] = th; vis[th] |= c; qt += c;
                if (__builtin_expect(d.fl & 2, 0)) { int y = d.fl >> 2; if (!vis[y] && !freeMark[y] && !gone[y]) { vis[y] = true; que[qt++] = y; } } } }
        return qt;
    }
    void computeK(bool withS1, bool includeRm = false) {
        int qt = closureK();
        vector<u64> Kl; for (int i = 0; i < qt; i++) Kl.push_back(val[que[i]]);
        sort(Kl.begin(), Kl.end()); rb.K0 = Kl; rb.k0set.init(12); for (u64 v : Kl) rb.k0set.insert(v);
        rb.rmset.init(10); rb.withRm = includeRm;
        if (includeRm) for (int r : rb.Rm) { rb.rmset.insert(val[r]); Kl.push_back(val[r]); }
        buildKS(Kl, withS1);
    }
    // K list (+costs: 1 for kept old-cone values) and S1 = K o K \ K, sorted, with costs (1 + operand costs, <= 2)
    vector<u64> g1, g2, gt; vector<u64> pA, pB;
    static void radixSort(vector<u64>& a, vector<u64>& t, u64 maxv) {
        size_t n = a.size(); if (n < 2) return; t.resize(n); int bits = 64 - __builtin_clzll(maxv | 1);
        for (int s = 0; s < bits; s += 11) { u32 c[2049] = {}; for (u64 v : a) c[(v >> s & 2047) + 1]++; bool one = false; for (int i = 1; i <= 2048; i++) { one |= c[i] == n; c[i] += c[i - 1]; } if (one) continue;
            for (u64 v : a) t[c[v >> s & 2047]++] = v; a.swap(t); }
    }
    // all results a o b, a in A, b in B (sorted lists; tri: A == B, unordered pairs) appended to out
    void genAll(const vector<u64>& A, const vector<u64>& B, bool tri, vector<u64>& out) {
        size_t n = B.size(), o = 0; out.resize(4 * A.size() * n + 64); vector<u64> bb(B); bb.resize(n + 8, 1); vector<double> bd(n + 8), bi(n + 8); for (size_t i = 0; i < n + 8; i++) { bd[i] = (double)bb[i]; bi[i] = 1.0 / bd[i]; }
        const u64* b = bb.data(); const Z O = zset(1), LZ = zset(L); auto put = [&](M8 m, Z v) { _mm512_storeu_si512(out.data() + o, _mm512_maskz_compress_epi64(m, v)); o += __builtin_popcount(m); };
        for (size_t i = 0; i < A.size(); i++) {
            const u64 a = A[i], La = L / a; const Z W = zset(a); const ZD ia = _mm512_set1_pd(1.0 / (double)a), ad = _mm512_set1_pd((double)a);
            for (size_t j = tri ? i : 0; j < n; j += 8) {
                M8 k = tailMask((int)min<size_t>(8, n - j)); Z y = _mm512_loadu_si512(b + j); Z s = _mm512_add_epi64(y, W); put(_mm512_mask_cmple_epi64_mask(k, s, LZ), s);
                M8 ne = _mm512_mask_cmpneq_epi64_mask(k, y, W), lt = _mm512_cmplt_epi64_mask(y, W); put(ne, _mm512_abs_epi64(_mm512_sub_epi64(y, W)));
                if (a > 1 && b[j] <= La) { M8 p = _mm512_mask_cmpgt_epi64_mask(_mm512_mask_cmple_epi64_mask(k, y, zset(La)), y, O); put(p, _mm512_mullo_epi64(y, W)); }
                M8 q0 = zmaybeInt(ne, _mm512_mask_mul_pd(_mm512_mul_pd(_mm512_loadu_pd(&bd[j]), ia), lt, ad, _mm512_loadu_pd(&bi[j])));
                if (q0) { Z N = _mm512_mask_mov_epi64(y, lt, W), D = _mm512_mask_mov_epi64(W, lt, y), q; q0 = zdivExact(_mm512_mask_cmpgt_epi64_mask(q0, D, O), N, _mm512_cvtepi64_pd(N), D, _mm512_mask_mov_pd(ia, lt, _mm512_loadu_pd(&bi[j])), q); put(q0, q); }
            }
        }
        out.resize(o);
    }
    void buildKS(vector<u64> Kl, bool withS1) {
        sort(Kl.begin(), Kl.end()); Kl.erase(unique(Kl.begin(), Kl.end()), Kl.end());
        if (Kl.size() > 1024) Kl.resize(1024);
        rb.K = Kl; rb.KC.assign(Kl.size(), 0);
        for (size_t i = 0; i < Kl.size(); i++) if (isKeptK(Kl[i])) rb.KC[i] = 1;
        rb.kset.init(12); for (u64 v : rb.K) rb.kset.insert(v);
        if (!withS1) return;
        pA.clear(); pB.clear(); for (size_t i = 0; i < Kl.size(); i++) (rb.KC[i] ? pB : pA).push_back(Kl[i]);
        genAll(pA, pA, true, g1); if (!rb.kset.has(1)) g1.push_back(1);      // 1 = k/k costs one value
        radixSort(g1, gt, L); g1.erase(unique(g1.begin(), g1.end()), g1.end());
        g2.clear(); if (!pB.empty()) { genAll(pB, pA, false, g2); radixSort(g2, gt, L); g2.erase(unique(g2.begin(), g2.end()), g2.end()); }
        rb.S1.clear(); rb.SC.clear(); rb.S1.reserve(g1.size() + g2.size()); rb.SC.reserve(g1.size() + g2.size()); rb.bits.assign((1ULL << BB) >> 6, 0);
        size_t i = 0, j = 0, k = 0;
        while (i < g1.size() || j < g2.size()) {
            u64 v; unsigned char c = 1; if (j >= g2.size() || (i < g1.size() && g1[i] <= g2[j])) { v = g1[i++]; if (j < g2.size() && g2[j] == v) j++; } else { v = g2[j++]; c = 2; }
            while (k < rb.K.size() && rb.K[k] < v) k++;
            if (k < rb.K.size() && rb.K[k] == v) continue;
            rb.S1.push_back(v); rb.SC.push_back(c); setbit(v);
        }
        for (u64 v : rb.K) setbit(v);
        rb.SP.clear(); if (needSP) for (size_t q = 0; q < rb.S1.size() && rb.SP.size() < (size_t)spCap; q++) if (rb.SC[q] == 1 && rb.S1[q] >= 2) rb.SP.push_back(rb.S1[q]);
    }
    inline int s1cost(u64 v) const { if (!bit(v)) return 0; auto it = lower_bound(rb.S1.begin(), rb.S1.end(), v); return it != rb.S1.end() && *it == v ? rb.SC[it - rb.S1.begin()] : 0; }      // 0 = not in S1
    struct KState { vector<u64> K, K0, S1, bits, SP; vector<unsigned char> KC, SC; U64Set kset; };      // what buildKS computes, to put it back without recomputing
    void swapK(KState& s) { swap(s.K, rb.K); swap(s.K0, rb.K0); swap(s.S1, rb.S1); swap(s.bits, rb.bits); swap(s.SP, rb.SP); swap(s.KC, rb.KC); swap(s.SC, rb.SC); swap(s.kset, rb.kset); }
    bool needSP = true;   // product list is only used by the joint stage and with prodP > 0
    void setKList(const vector<u64>& Kl, const vector<u64>* K0 = nullptr) { if (K0) rb.K0 = *K0; buildKS(Kl, true); }
    inline bool inK(u64 v) const { return rb.kset.has(v); }
    inline bool inS1(u64 v) const { return s1cost(v) != 0; }
    // cheapest chain deriving v from K (cost <= 2): returns false if none; appends new values (excluding K) in order
    inline bool isKeptK(u64 v) const { return (rb.withRm && rb.rmset.has(v)) || (rb.withBorrow && rb.borrow.has(v)); }
    inline void keepOp(u64 v, vector<u64>& out) {
        if (rb.withRm && rb.rmset.has(v)) needRm(v, out);
        else if (rb.withBorrow && rb.borrow.has(v) && find(out.begin(), out.end(), v) == out.end()) out.push_back(v);
    }
    void needRm(u64 v, vector<u64>& out, int depth = 0) {   // keep an existing non-K0 value v (and its non-K0 ancestors)
        if (rb.k0set.has(v) || find(out.begin(), out.end(), v) != out.end() || depth > 60) return;
        int s = look(v); int st = (s >= 0 && !rb.supOrig.empty()) ? rb.supOrig[s] : (s >= 0 ? sup[s] : -1);
        if (s >= 0 && st >= 0) { int t = st; int m3[3] = {ta[t], tb[t], tc[t]};
            for (int y : m3) if (y != s && alive[y]) needRm(val[y], out, depth + 1); }
        out.push_back(v);
    }
    // cheapest chain deriving v from K (old cone values in K are listed as kept, with their cone ancestors)
    bool need(u64 v, vector<u64>& out) {
        if (v == 0 || v > L) return false;
        if (inK(v)) { keepOp(v, out); return true; }
        if (inS1(v)) {
            bool pure = s1cost(v) == 1;
            for (int pass = 0; pass < 2; pass++) {
                for (size_t i = 0; i < rb.K.size(); i++) {
                    if (pass == 0 && rb.KC[i]) continue;
                    u64 k = rb.K[i]; bool f = false; u64 ww = 0;
                    invOps(v, k, L, [&](u64 w, int) { if (!f && w != v && inK(w) && (pass == 1 || !isKeptK(w))) { f = true; ww = w; } });
                    if (f) { keepOp(k, out); keepOp(ww, out); out.push_back(v); return true; }
                }
                if (pure && pass == 0) { out.push_back(v); return true; }   // should not happen
            }
            out.push_back(v); return true;
        }
        for (size_t i = 0; i < rb.K.size(); i++) {
            if (rb.KC[i]) continue;
            u64 k = rb.K[i]; bool found = false; u64 ww = 0;
            invOps(v, k, L, [&](u64 w, int) { if (!found && w != v && s1cost(w) == 1) { found = true; ww = w; } });
            if (found) { need(ww, out); out.push_back(v); return true; }
        }
        if (rb.prodOn) for (u64 a : rb.SP) {   // S1 x S1 product (cost 3)
            if ((u128)a * a > v) break;
            if (v % a) continue;
            u64 b = v / a;
            if (s1cost(b) == 1) { out.push_back(a); if (b != a) out.push_back(b); out.push_back(v); return true; }
        }
        return false;
    }
    // u = w o a for some K value a: list a if it is a kept old-cone value (prefer non-cone operands)
    void linkOp(u64 u, u64 w, vector<u64>& out) {
        if (!rb.withRm && !rb.withBorrow) return;
        u64 cand[6]; int nc = 0;
        if (u > w) cand[nc++] = u - w; else if (w > u) cand[nc++] = w - u;
        if (u <= L - w) cand[nc++] = u + w;
        if (w > 1 && u % w == 0) cand[nc++] = u / w;
        if (u > 1 && w % u == 0) cand[nc++] = w / u;
        if (w > 1 && u <= L / w) cand[nc++] = u * w;
        u64 rmc = 0;
        for (int i = 0; i < nc; i++) if (inK(cand[i])) { if (!isKeptK(cand[i])) return; if (!rmc) rmc = cand[i]; }
        if (rmc) keepOp(rmc, out);
    }
    // plan = ordered new values; X re-derived from K + plan. Returns #values not currently in V (cost), -1 if invalid.
    int planCost(vector<u64>& plan, const vector<u64>* xsOnly = nullptr) {
        const vector<u64>& XX = xsOnly ? *xsOnly : rb.Xs;
        vector<u64> clean; int c = 0;
        for (u64 v : plan) {
            if ((inK(v) && !(rb.withRm && rb.rmset.has(v))) || find(XX.begin(), XX.end(), v) != XX.end()) continue;
            if (find(clean.begin(), clean.end(), v) != clean.end()) continue;
            clean.push_back(v);
            int s = look(v); if (s < 0) c++;
        }
        plan.swap(clean);
        return c;
    }
    // ---------------- shallow CPU rebuild (<= 2 new values), vectorized. K = kv[0..nk) sorted; S1 = (K o K) \ K is represented by a
    // two-bit filter (superset) and verified with the pair table (V o V, a superset of K o K) and an exact scan of K.
    alignas(64) u64 kv[MV + 8], kh[MV + 8]; alignas(64) double ki[MV + 8], kd[MV + 8]; int nk = 0; bool inKs[MV];
    u32* sf = nullptr; int fw = 15;       // filter of S1: 2^fw words
    ll stHeavy = 0, stHits = 0, stFP = 0, stOffer = 0;
    ~Walker() { if (sf) _mm_free(sf); }
    void loadK() {   // from vis[] of closureK()
        nk = 0; for (int i = 0; i < nal; i++) { int s = al[i]; inKs[s] = vis[s]; kpos[s] = nk; kv[nk] = av[i]; kh[nk] = ah[i]; ki[nk] = ai[i]; kd[nk] = (double)av[i]; nk += vis[s]; }
        for (int i = nk; i < nk + 8; i++) { kv[i] = kh[i] = 0; ki[i] = kd[i] = 1; }
    }
    // filter of K o K + {1}; also collects the w1 in K o K with w1 < sqrt(X), w1 | X (dvX) and w2 / X for the w2 in K o K with X | w2 (mlX)
    vector<u64> dvX, mlX, quo;       // quo: quotients b / a of K values
    void genS1(u64 X) { PFS(13, "genS1");
        if (!sf) sf = (u32*)_mm_malloc(4ULL << 16, 4096);
        fw = nk < 70 ? 14 : nk < 170 ? 15 : 16; memset(sf, 0, 4ULL << fw); dvX.clear(); mlX.clear();
        const u64 rt = (u64)sqrt((double)X) + 2, LX = L / X; const ZD Xd = _mm512_set1_pd((double)X); const Z O = zset(1), Xz = zset(X);
        auto divs = [&](M8 m, Z w) { ZD wd = _mm512_cvtepi64_pd(w); m = zmaybeInt(_mm512_mask_cmpgt_epi64_mask(m, w, O), _mm512_div_pd(Xd, wd)); if (!m) return;
            Z q; m = zdivExact(m, Xz, Xd, w, _mm512_div_pd(_mm512_set1_pd(1.0), wd), q); alignas(64) u64 t[8]; _mm512_store_si512(t, w); eachBit(m, [&](int l) { dvX.push_back(t[l]); }); };
        const u64 X2 = 2 * X; const ZD iX = _mm512_set1_pd(1.0 / (double)X); const bool ml = LX > 1 && X > 1;
        auto muls = [&](M8 m, Z w) { ZD wd = _mm512_cvtepi64_pd(w); m = zmaybeInt(_mm512_mask_cmpge_epi64_mask(m, w, zset(X2)), _mm512_mul_pd(wd, iX)); if (!m) return;
            Z q; m = zdivExact(m, w, wd, Xz, iX, q); alignas(64) u64 t[8]; _mm512_store_si512(t, q); eachBit(m, [&](int l) { if (t[l] <= LX) mlX.push_back(t[l]); }); };
        int jp = nk;
        for (int i = 0; i < nk; i++) {
            const u64 a = kv[i]; const Z A = zset(a), HA = zset(kh[i]);
#ifdef PROF
            u64 tp0 = __rdtsc();
#endif
            for (int j = i; j < nk; j += 8) { Z h = _mm512_loadu_si512(kh + j); fltSet16(sf, fw, _mm512_add_epi64(h, HA), _mm512_sub_epi64(h, HA), 16); }     // a + b, |a - b| (padding lanes add keys of a: harmless)
#ifdef PROF
            u64 tp1 = __rdtsc();
#endif
            for (int j = i; j < nk && kv[j] < rt + a; j += 8) { M8 t = tailMask(nk - j); Z y = _mm512_loadu_si512(kv + j); divs(t, _mm512_sub_epi64(y, A)); if (kv[j] + a < rt) divs(t, _mm512_add_epi64(y, A)); }
            if (ml) for (int j = nk - 1; j >= i && kv[j] + a >= X2; j -= 8) { int j0 = max(i, j - 7); M8 t = tailMask(j - j0 + 1); Z y = _mm512_loadu_si512(kv + j0); muls(t, _mm512_add_epi64(y, A)); if (kv[j] >= X2 + a) muls(t, _mm512_sub_epi64(y, A)); }
#ifdef PROF
            { u64 tp2 = __rdtsc(); pfNm[25] = "g:sets"; pfNm[26] = "g:divs"; pfT[25] += tp1 - tp0; pfT[26] += tp2 - tp1; pfN[25]++; pfN[26]++; }
#endif
            if (a < 2) continue;
            PFS(27, "g:mul+quo");
            const u64 La = L / a; while (jp > 0 && kv[jp - 1] > La) jp--;
            for (int j = i; j < jp; j += 16) fltSet16(sf, fw, _mm512_mullo_epi64(_mm512_loadu_si512(kh + j), A), _mm512_mullo_epi64(_mm512_loadu_si512(kh + min(j + 8, nk)), A), min(16, jp - j));
            for (int j = i; j < jp && a < rt && kv[j] < rt; j += 8) divs(tailMask(jp - j), _mm512_mullo_epi64(_mm512_loadu_si512(kv + j), A));
            if (ml) for (int j = jp - 1; j >= i && kv[j] * a >= X2; j -= 8) { int j0 = max(i, j - 7); muls(tailMask(j - j0 + 1), _mm512_mullo_epi64(_mm512_loadu_si512(kv + j0), A)); }
        }
        quo.clear(); for (int i = 0; i < ndp; i++) if (inKv(dpa[i]) && inKv(dpb[i])) { u64 q = dpq[i]; quo.push_back(q); u32 b, f = fltWord(q * HC, fw, b); sf[f] |= b; if (q < rt && X % q == 0) dvX.push_back(q); if (q >= 2 * X && q % X == 0) mlX.push_back(q / X); }
        u32 b, f = fltWord(HC, fw, b); sf[f] |= b;       // 1 = k / k
    }
    bool derK(u64 v) const {   // v = a o b with a, b in K? (exact; v > 1)
        const Z V = zset(v), HV = zset(v * HC); const ZD Vd = _mm512_set1_pd((double)v); const u64 Lv = L / v;
        for (int i = 0; i < nk; i += 8) {
            M8 k = tailMask(nk - i); Z y = _mm512_load_si512(kv + i), hy = _mm512_load_si512(kh + i);
            unsigned sd = flt16(vf, VW, _mm512_add_epi64(hy, HV), _mm512_sub_epi64(HV, hy)), mS = sd & k, mD = sd >> 8 & k, mP = 0, mQ = 0;
            if (kv[i] <= Lv) mP = k & flt8(vf, VW, _mm512_mullo_epi64(hy, V));
            if (kv[i] * 2 <= v) { ZD iy = _mm512_load_pd(ki + i); mQ = zmaybeInt(k, _mm512_mul_pd(Vd, iy)); if (mQ) { Z q; mQ = zdivExact((M8)mQ, V, Vd, y, iy, q); } }
            for (unsigned a = mS | mD | mP | mQ; a; a &= a - 1) { int l = __builtin_ctz(a); u64 w = kv[i + l];
                if ((mS >> l & 1) && inKv(w + v)) return true;
                if ((mD >> l & 1) && w != v && inKv(w < v ? v - w : w - v)) return true;
                if ((mP >> l & 1) && w > 1 && w <= Lv && inKv(w * v)) return true;
                if ((mQ >> l & 1) && w > 1 && w < v && inKv(v / w)) return true; }
        }
        return false;
    }
    // additive representations v = +-a +-b over K: f(index of a, sign of a, index of b, sign of b), each unordered pair once
    template <class F> void reps(u64 v, F f) const {
        const Z HV = zset(v * HC);
        for (int i = 0; i < nk; i += 8) { Z hy = _mm512_load_si512(kh + i); unsigned t = tailMask(nk - i), m = flt16(vf, VW, _mm512_add_epi64(hy, HV), _mm512_sub_epi64(HV, hy)) & (t | t << 8);
            for (; m; m &= m - 1) { int l = __builtin_ctz(m), j = i + (l & 7); u64 y = kv[j]; if (l < 8) { int k = kix(y + v); if (k >= 0) f(k, true, j, false); } else if (v > y && v - y >= y) { int k = kix(v - y); if (k >= 0) f(j, true, k, true); } } }
    }
    int kpos[MV]; inline int kix(u64 v) const { int s = look(v); return s >= 0 && inKs[s] ? kpos[s] : -1; }     // index of v in kv or -1
    inline bool inKv(u64 v) const { int s = look(v); return s >= 0 && inKs[s]; }
    bool inS1v(u64 v) {      // v in S1 = (K o K + {1}) \ K ? for a v that passed the filter
        if (v == 1) return !inKv(1);
        if (v == 0 || v > L || !pt.count(v)) { stFP++; return false; }
        return !inKv(v) && derK(v);
    }
    inline bool inS1x(u64 v) { return flt1(sf, fw, v * HC) && inS1v(v); }
    struct PH { u64 w1, w2a, w2b; }; vector<PH> ph, p2; vector<u32> hs;     // ph: w1 in S1 (to verify), X = k o w2; p2: X = w1 o w2a, kind w2b
    static const size_t PHCAP = 60000;
    // divisor candidates by class of the dividend: class = min(v2, 3) + 4 * (3 | dividend); a class lists the k > 1 with v2(k) <= v2, 3 | k only if 3 | dividend
    alignas(64) double ci[8][MV + 8]; alignas(64) u64 cv[8][MV + 8]; int cn[8];
    static inline int v2c(u64 v) { return min(__builtin_ctzll(v | 8), 3); }
    static inline bool div3(u64 v) { return v * 0xAAAAAAAAAAAAAAABULL <= 0x5555555555555555ULL; }
    void buildClasses() {
        memset(cn, 0, sizeof cn);
        for (int i = 0; i < nk; i++) { u64 k = kv[i]; if (k < 2) continue; int t = v2c(k); for (int c = div3(k) ? 4 : 0; c < 8; c += 4) for (int u = t; u < 4; u++) { int n = cn[c + u]++; cv[c + u][n] = k; ci[c + u][n] = ki[i]; } }
    }
    void probeW2mul(u64 w2, double wd) {     // w1 = w2 / k, k / w2, w2 * k
        const u64 Lw = L / w2; const Z W = zset(w2); const ZD Wd = _mm512_set1_pd(wd);
        { const int c = v2c(w2) + (div3(w2) ? 4 : 0), n = cn[c]; const u64* kc = cv[c]; const double* ic = ci[c];
          for (int i = 0; i < n && kc[i] * 2 <= w2; i += 8) {
            M8 m = zmaybeInt(tailMask(n - i), _mm512_mul_pd(Wd, _mm512_load_pd(ic + i))); if (!m) continue;
            Z q; m = zdivExact(m, W, Wd, _mm512_load_si512(kc + i), _mm512_load_pd(ic + i), q);
            eachBit(m, [&](int l) { u64 k = kc[i + l], w1 = w2 / k; if (w1 > 1 && flt1(sf, fw, w1 * HC)) ph.push_back({w1, w2, 0}); }); } }
        if (w2 < 2) return;
        for (int i = 0; i < nk && kv[i] <= Lw; i += 8) { M8 m = tailMask(nk - i) & flt8(sf, fw, _mm512_mullo_epi64(_mm512_load_si512(kh + i), W));
            if (m) eachBit(m, [&](int l) { u64 k = kv[i + l]; if (k > 1 && k <= Lw) ph.push_back({k * w2, w2, 0}); }); }
        if (kv[nk - 1] >= 2 * w2) { const ZD iW = _mm512_set1_pd(1.0 / wd);
            for (int i = nk - 1; i >= 0 && kv[i] >= 2 * w2; i -= 8) { int j = max(0, i - 7); M8 m = zmaybeInt(tailMask(i - j + 1), _mm512_mul_pd(_mm512_loadu_pd(kd + j), iW));
                if (m) eachBit(m, [&](int l) { u64 k = kv[j + l]; if (k > w2 && k % w2 == 0 && flt1(sf, fw, k / w2 * HC)) ph.push_back({k / w2, w2, 0}); }); } }
    }
    void probeW2add(u64 w2) {     // w1 = |w2 - k|, w2 + k
        const Z HW = zset(w2 * HC);
        for (int i = 0; i < nk; i += 8) { Z hy = _mm512_load_si512(kh + i); unsigned t = tailMask(nk - i), m = flt16(sf, fw, _mm512_sub_epi64(HW, hy), _mm512_add_epi64(HW, hy)) & (t | t << 8);
            if (m) eachBit(m, [&](int l) { u64 k = kv[i + (l & 7)]; if (l >= 8) ph.push_back({w2 + k, w2, 0}); else if (k != w2) ph.push_back({k > w2 ? k - w2 : w2 - k, w2, 0}); }); }
    }
    bool rebuildMove() { PFS(15, "rebuildMove");
        stRb++;
        int x; int guard = 0; do { x = al[rng(nal)]; } while (fre(x) && ++guard < 100);
        if (fre(x) || !anyRm(x)) return false;
        bool up1 = gcMode ? rng.u() < gcUp : cost() + 1 <= best + cap && rng.u() < rbUpP;
        int f = computeRm(x, oRmCap);
        if (!(f >= 2 || (f == 1 && up1))) { releaseRm(); return false; }
        stHeavy++; syncPairs(); closureK(); loadK(); if (onHeavy) onHeavy(x, f);
        const u64 X = rb.X; const int lim = f + (up1 ? 1 : 0); int nh = 0;
        u64 bp[8]; int nbp = 0, bestC = 99, ties = 0, kind = 1, bKind = 1, bScore = 0;
        auto offer = [&](const u64* pl, int n) {
            if (nh > nhMax) return; nh++; stOffer++; if (offLog) offLog->push_back(vector<u64>(pl, pl + n));
            if (hasPban) for (int i = 0; i < n; i++) if (pban.has(pl[i])) return;
            int c = 0, kept = 0; for (int i = 0; i < n; i++) { int s = look(pl[i]); if (s < 0) c++; else if (gone[s]) kept++; }     // gone[] = Rm
            if (c > lim || (kept == n && n >= f)) return;        // too expensive, or the old way
            int net = c - (f - kept);
            int sc = 0; if (oPref && net <= bestC) for (int i = 0; i < n; i++) if (look(pl[i]) < 0) sc += min<int>((int)pt.count(pl[i]), 4) - 1;     // oPref: among equal plans take new values that already have further relations with V
            if (net < bestC || (net == bestC && sc > bScore)) { bestC = net; ties = 1; } else if (net != bestC || sc < bScore || rng(++ties)) return;
            bScore = sc;
            nbp = n; for (int i = 0; i < n; i++) bp[i] = pl[i]; bKind = kind;
        };
        // X = k o w with w in K or S1
        genS1(X);
        auto& w2m = scW; w2m.clear(); bool okM[MV], okP[MV];
        auto first = [&](u64 w) -> bool { if (w == X) return false; if (inKv(w)) { offer(nullptr, 0); return false; } if (inS1x(w)) { offer(&w, 1); return false; } return true; };
        for (int i = 0; i < nk; i++) { okM[i] = okP[i] = false; invOps(X, kv[i], L, [&](u64 w, int code) { bool r = first(w); if (code < 2) okM[i] = r; else if (code == 2) okP[i] = r; else if (r) w2m.push_back(w); }); }
        if (bestC > -f + 1) { PFS(20, "search");
            // plans {w1, w2} with w1, w2 new: X = k o w2, w2 = k' o w1 (w1 in S1), or X = w1 o w2 (both in S1).
            // Additive solutions X = +-a +-b +-c +-d (a..d in K): among 4 values two share a class (index mod 3), so only pairs inside a class are
            // probed; a hit is expanded to all six pairs of its solution. hs = signed pairs with |X +- a +- b| in K o K.
            ph.clear(); p2.clear(); hs.clear(); const Z HX = zset(X * HC);
            auto pushH = [&](int i, bool pi, int j, bool pj) { if (i > j) { swap(i, j); swap(pi, pj); } hs.push_back((u32)i | (u32)j << 10 | (u32)pi << 20 | (u32)pj << 21); };
            auto sgn = [&](int i, bool pi, int j, bool pj) { return (ll)X + (pi ? (ll)kv[i] : -(ll)kv[i]) + (pj ? (ll)kv[j] : -(ll)kv[j]); };
            auto pair2 = [&](u64 w1, u64 w2, u64 kind) { if (w1 && w2 && w1 != w2 && w1 <= L && w2 <= L && !inKv(w1) && !inKv(w2)) p2.push_back({min(w1, w2), max(w1, w2), kind}); };
            auto hitG = [&](int i, bool pi, int j, bool pj) {
                ll zz = sgn(i, pi, j, pj); u64 z = (u64)(zz < 0 ? -zz : zz); if (!z || z > L) return; if (!pt.count(z)) { stFP++; return; }
                reps(z, [&](int c, bool sc, int d, bool sd) { bool pc = sc == (zz < 0), pd = sd == (zz < 0); pushH(i, pi, j, pj); pushH(c, pc, d, pd); pushH(i, pi, c, pc); pushH(i, pi, d, pd); pushH(j, pj, c, pc); pushH(j, pj, d, pd); }); };
            { PFS(28, "addadd"); alignas(64) u64 hc[MV / 3 + 16];
              for (int cl = 0; cl < 3; cl++) {
                int m = 0; for (int i = cl; i < nk; i += 3) hc[m++] = kh[i]; for (int i = 0; i < 8; i++) hc[m + i] = 0;
                for (int i = 0; i < m && hs.size() < PHCAP; i++) {
                    const Z hm = _mm512_sub_epi64(HX, zset(hc[i])), hp = _mm512_add_epi64(HX, zset(hc[i]));
                    for (int j = i; j < m; j += 8) {
                        unsigned t = tailMask(m - j), t1 = j == i ? t & 254 : t; Z hy = _mm512_loadu_si512(hc + j);
                        unsigned m1 = flt16(sf, fw, _mm512_sub_epi64(hm, hy), _mm512_add_epi64(hp, hy)) & (t | t << 8), m2 = flt16(sf, fw, _mm512_add_epi64(hm, hy), _mm512_sub_epi64(hp, hy)) & (t1 | t1 << 8);
                        if (!(m1 | m2)) continue;
                        if (m1) eachBit(m1, [&](int l) { hitG(cl + 3 * i, l >= 8, cl + 3 * (j + (l & 7)), l >= 8); }); if (m2) eachBit(m2, [&](int l) { hitG(cl + 3 * i, l >= 8, cl + 3 * (j + (l & 7)), l < 8); });
                    }
                } } }
            // X = p o w2 with p a product or a quotient of K values (or 1)
            { PFS(23, "S1xS1"); int jp = nk;
              auto prodHit = [&](u64 p, bool plus) {
                ll zz = (ll)X + (plus ? (ll)p : -(ll)p); u64 w = (u64)(zz < 0 ? -zz : zz); if (!w || w > L) return; if (!pt.count(w)) { stFP++; return; }
                bool ok = false; reps(w, [&](int c, bool sc, int d, bool sd) { ok = true; pushH(c, sc == (zz < 0), d, sd == (zz < 0)); });
                if (ok || derK(w)) pair2(p, w, 0); };
              for (int i = 0; i < nk && p2.size() < PHCAP; i++) { const u64 a = kv[i]; if (a < 2) continue; const Z A = zset(a); const u64 La = L / a; while (jp > 0 && kv[jp - 1] > La) jp--;
                for (int j = i; j < jp; j += 8) { unsigned t = tailMask(jp - j); Z h = _mm512_mullo_epi64(_mm512_loadu_si512(kh + j), A); unsigned m = flt16(sf, fw, _mm512_add_epi64(HX, h), _mm512_sub_epi64(HX, h)) & (t | t << 8);
                    if (m) eachBit(m, [&](int l) { prodHit(kv[j + (l & 7)] * a, l < 8); }); } }
              for (u64 q : quo) { if (flt1(sf, fw, (X + q) * HC)) prodHit(q, true); if (flt1(sf, fw, (X - q) * HC)) prodHit(q, false); }
              if (!inKv(1)) { if (flt1(sf, fw, (X + 1) * HC)) prodHit(1, true); if (flt1(sf, fw, (X - 1) * HC)) prodHit(1, false); }
              for (u64 w : dvX) if (w < X / w && inS1x(X / w)) pair2(w, X / w, 1);
              for (u64 w : mlX) if (inS1x(w)) pair2(w, w * X, 2); }
            // remaining chains with a product or quotient step
            { PFS(22, "mul2a"); buildClasses();
              for (int i = 0; i < nk && ph.size() < PHCAP; i++) { if (okM[i]) { u64 w = X > kv[i] ? X - kv[i] : kv[i] - X; probeW2mul(w, (double)w); } if (okP[i]) probeW2mul(X + kv[i], (double)(X + kv[i])); }
              for (u64 w2 : w2m) { if (ph.size() >= PHCAP) break; probeW2mul(w2, (double)w2); probeW2add(w2); } }
            stHits += (ll)(ph.size() + p2.size() + hs.size());
            { PFS(21, "verify2a"); sort(hs.begin(), hs.end()); hs.erase(unique(hs.begin(), hs.end()), hs.end()); size_t n = hs.size(), off = n ? rng(n) : 0;
              for (size_t q = 0; q < n; q++) { u32 e = hs[q + off < n ? q + off : q + off - n]; int i = e & 1023, j = e >> 10 & 1023; bool pi = e >> 20 & 1, pj = e >> 21 & 1;
                  ll zz = sgn(i, pi, j, pj); u64 z = (u64)(zz < 0 ? -zz : zz), a = kv[i], b = kv[j]; if (!z || z > L || inKv(z)) continue;
                  pair2(z, pi == pj ? a + b : b - a, 0);
                  if ((pi ? okP[i] : okM[i])) { u64 w2 = pi ? X + a : X > a ? X - a : a - X, pl[2] = {z, w2}; if (w2 != z) offer(pl, 2); }
                  if (i != j && (pj ? okP[j] : okM[j])) { u64 w2 = pj ? X + b : X > b ? X - b : b - X, pl[2] = {z, w2}; if (w2 != z) offer(pl, 2); } }
              n = ph.size(); off = n ? rng(n) : 0;
              for (size_t q = 0; q < n && nh < nhMax; q++) { PH& h = ph[q + off < n ? q + off : q + off - n]; if (h.w1 == h.w2a || !inS1v(h.w1)) continue; u64 pl[2] = {h.w1, h.w2a}; offer(pl, 2); } }
            { PFS(24, "verify2b"); size_t n = p2.size();       // each unordered pair once, offered twice
              if (n > 1) { sort(p2.begin(), p2.end(), [](const PH& a, const PH& b) { return a.w1 != b.w1 ? a.w1 < b.w1 : a.w2a != b.w2a ? a.w2a < b.w2a : a.w2b < b.w2b; }); p2.erase(unique(p2.begin(), p2.end(), [](const PH& a, const PH& b) { return a.w1 == b.w1 && a.w2a == b.w2a && a.w2b == b.w2b; }), p2.end()); n = p2.size(); }
              size_t off = n ? rng(n) : 0;
              for (size_t q = 0; q < n && nh < nhMax; q++) { PH& h = p2[q + off < n ? q + off : q + off - n]; u64 pl[2] = {h.w1, h.w2a}; offer(pl, 2); offer(pl, 2); } }
        }
        if (oDeep && f >= oDeepMin && bestC > -1 && sNow <= sDeep && (oDp >= 1 || rng.u() < oDp)) { nh = 0; deepNear(X, f, lim, bestC, kind, offer); }
        vector<int> Rm = rb.Rm;
        releaseRm();
        if (bestC > (up1 ? 1 : 0)) return false;
        if (bKind >= 3 && bestC >= 0 && (bestC ? oDup : oNeu) < 1 && rng.u() >= (bestC ? oDup : oNeu)) return false;
        stRbHit++; vector<u64> bestPlan(bp, bp + nbp); dHit[bKind]++; ll c0 = cost(); bool ok = applyPlan(x, Rm, bestPlan, up1 ? 1 : 0); if (ok) { dAcc[bKind]++; dGain[bKind] += c0 - cost(); } return ok;
    }
#include "deep_inc.h"
    int oRmCap = 6, oPref = 0; vector<u64> scW; int nhMax = 600; vector<vector<u64>>* offLog = nullptr; function<void(int, int)> onHeavy;   // test hooks
    // apply: add plan values, remove Rm (where possible), prune. Cheap revert if net > allow.
    bool applyPlan(int x, const vector<int>& Rm, const vector<u64>& plan, int allow) { PFS(16, "applyPlan");
        vector<int> added; zeroed.clear(); touchR();
        double px = posv[x];
        for (u64 w : plan) {
            if (look(w) >= 0) continue;
            if (!canAdd()) break;
            enumerate(w); bool der = (w == 1); for (auto& r : rel) if (relDerives(r)) { der = true; break; }
            if (!der) continue;
            int s = addFull(w); posv[s] = px - 1e-3 * (plan.size() - added.size()) * (1 + rng.u()); added.push_back(s);
        }
        int removed = 0;
        for (int r : Rm) if (alive[r] && removable(r) && find(added.begin(), added.end(), r) == added.end() && tryRemove(r)) { commitRemove(r); removed++; }
        int net = (int)added.size() - removed;
        if (net > allow) {
            for (size_t i = added.size(); i-- > 0;) if (alive[added[i]] && tryRemove(added[i])) commitRemove(added[i]);
            zeroed.clear(); return false;
        }
        stRbAcc++; movesSinceFail++;
        pruneZeroed(-1);
        onState();
        return true;
    }
    // ---------------- deep rebuild (GPU oracle)
    int pickDeepX(int /*samples*/) {
        // scan all values: f = |Rm| (exclusive ancestors); choose among f >= 3, weight ~ f
        vector<pair<int, int>> cand; int tot = 0;
        for (int i = 0; i < nal; i++) {
            int x = al[i]; if (fre(x) || !anyRm(x)) continue;
            int f = computeRm(x, deepRmCap); releaseRm();
            if (f >= fMin) { cand.push_back({x, f}); tot += f; }
        }
        if (cand.empty()) return -1;
        int r = (int)rng(tot);
        for (auto& c : cand) { r -= c.second; if (r < 0) return c.first; }
        return cand.back().first;
    }
    // pair (x1,x2) whose joint freeing removes more than separately (a helper shared only by their cones)
    // group picking for joint rebuilds. modes: 0 = support-users of a helper, 1 = targets reached from a helper through
    // non-target intermediates, 2 = value-neighbour pair (numerically close values; a new shared helper may serve both)
    // systematic joint-pair queue: helper-reach target pairs and direct-user pairs first, then value-neighbour pairs
    vector<pair<u64, u64>> pairQ; size_t pairQi = 0; ll stPairs = 0;
    void buildPairQueue() {
        pairQ.clear(); pairQi = 0;
        set<pair<u64, u64>> seen; vector<pair<u64, u64>> A, B;
        auto addP = [&](vector<pair<u64, u64>>& V, u64 x, u64 y) { if (x == y) return; if (x > y) swap(x, y); if (seen.insert({x, y}).second) V.push_back({x, y}); };
        for (int ii = 0; ii < nal; ii++) {
            int h = al[ii]; if (fre(h) || !removable(h)) continue;
            vector<int> users, reach;
            for (int t : inc[h]) { int m3[3] = {ta[t], tb[t], tc[t]}; for (int y : m3) if (y != h && sup[y] == t && !fre(y) && find(users.begin(), users.end(), y) == users.end()) users.push_back(y); }
            vector<int> fr{h}, seenv{h};
            while (!fr.empty() && reach.size() < 8 && seenv.size() < 64) {
                int x = fr.back(); fr.pop_back();
                for (int t : inc[x]) { int m3[3] = {ta[t], tb[t], tc[t]};
                    for (int y : m3) if (y != x && sup[y] == t && !fre(y) && find(seenv.begin(), seenv.end(), y) == seenv.end()) {
                        seenv.push_back(y); if (isT[y]) reach.push_back(y); else fr.push_back(y); } }
            }
            for (size_t i = 0; i < reach.size(); i++) for (size_t j = i + 1; j < reach.size(); j++) addP(A, val[reach[i]], val[reach[j]]);
            if (users.size() <= 6) for (size_t i = 0; i < users.size(); i++) for (size_t j = i + 1; j < users.size(); j++) addP(A, val[users[i]], val[users[j]]);
        }
        vector<u64> vs; for (int i = 0; i < nal; i++) if (!fre(al[i])) vs.push_back(av[i]);
        sort(vs.begin(), vs.end());
        for (size_t i = 0; i < vs.size(); i++) for (size_t d = 1; d <= 2 && i + d < vs.size(); d++)
            if ((long double)vs[i + d] <= (long double)vs[i] * 1.3L) addP(B, vs[i], vs[i + d]);
        for (auto* V : {&A, &B}) for (size_t i = V->size(); i > 1; i--) swap((*V)[i - 1], (*V)[rng(i)]);
        pairQ = A; pairQ.insert(pairQ.end(), B.begin(), B.end());
        if (pairQ.size() > 1500) pairQ.resize(1500);
    }
    bool popPair(vector<int>& grp) {
        for (int tries = 0; tries < 40; tries++) {
            if (pairQi >= pairQ.size()) { buildPairQueue(); if (pairQ.empty()) return false; }
            auto pr = pairQ[pairQi++]; int a = look(pr.first), b = look(pr.second);
            if (a < 0 || b < 0 || fre(a) || fre(b)) continue;
            int fg = computeRmMulti({a, b}, 2 * deepRmCap); releaseRm();
            if (fg < 3) continue;
            grp = {a, b}; stPairs++; return true;
        }
        return false;
    }
    bool pickDeepGroup(vector<int>& grp) {
        if (pairQP > 0 && rng.u() < pairQP && popPair(grp)) return true;
        int mode = forceMode >= 0 ? forceMode : (int)rng(3);
        int bestS = -1, ties = 0; grp.clear();
        vector<int> byVal;
        if (mode == 2) { for (int i = 0; i < nal; i++) if (!fre(al[i])) byVal.push_back(al[i]); sort(byVal.begin(), byVal.end(), [&](int x, int y) { return val[x] < val[y]; }); if (byVal.size() < 4) return false; }
        if (mode == 1 || mode == 0) {   // enumerate all helper groups, pick uniformly
            vector<vector<int>> groups; set<vector<int>> seenG;
            for (int ii = 0; ii < nal; ii++) {
                int h = al[ii]; if (fre(h) || !removable(h)) continue;
                vector<int> users;
                if (mode == 0) {
                    for (int t : inc[h]) { int m3[3] = {ta[t], tb[t], tc[t]}; for (int y : m3) if (y != h && sup[y] == t && !fre(y) && find(users.begin(), users.end(), y) == users.end()) users.push_back(y); }
                } else {
                    vector<int> fr{h}, seenv{h};
                    while (!fr.empty() && users.size() < 6 && seenv.size() < 64) {
                        int x = fr.back(); fr.pop_back();
                        for (int t : inc[x]) { int m3[3] = {ta[t], tb[t], tc[t]};
                            for (int y : m3) if (y != x && sup[y] == t && !fre(y) && find(seenv.begin(), seenv.end(), y) == seenv.end()) {
                                seenv.push_back(y); if (isT[y]) users.push_back(y); else fr.push_back(y); } }
                    }
                }
                if (users.size() < 2) continue;
                sort(users.begin(), users.end());
                if (users.size() > 3) { for (size_t i = users.size(); i > 1; i--) swap(users[i - 1], users[rng(i)]); users.resize(rng(3) == 0 ? 3 : 2); sort(users.begin(), users.end()); }
                if (seenG.insert(users).second) groups.push_back(users);
            }
            for (int tries = 0; tries < 6 && !groups.empty(); tries++) {
                int gi = (int)rng(groups.size()); vector<int> g = groups[gi]; groups[gi] = groups.back(); groups.pop_back();
                int fg = computeRmMulti(g, 2 * deepRmCap); releaseRm();
                if (fg >= 4) { grp = g; return true; }
            }
            return false;
        }
        for (int sm = 0; sm < 16; sm++) {
            vector<int> users;
            if (mode == 2) {
                int i = (int)rng(byVal.size()); int j = i + (rng(2) ? 1 : -1) * (1 + (int)rng(3));
                if (j < 0 || j >= (int)byVal.size()) continue;
                users = {byVal[i], byVal[j]};
            } else {
                int h = al[rng(nal)]; if (fre(h) || !removable(h)) continue;
                if (mode == 0) {
                    for (int t : inc[h]) { int m3[3] = {ta[t], tb[t], tc[t]}; for (int y : m3) if (y != h && sup[y] == t && !fre(y) && find(users.begin(), users.end(), y) == users.end()) users.push_back(y); }
                } else {
                    vector<int> fr{h}, seenv{h};
                    while (!fr.empty() && users.size() < 6) {
                        int x = fr.back(); fr.pop_back();
                        for (int t : inc[x]) { int m3[3] = {ta[t], tb[t], tc[t]};
                            for (int y : m3) if (y != x && sup[y] == t && !fre(y) && find(seenv.begin(), seenv.end(), y) == seenv.end()) {
                                seenv.push_back(y); if (isT[y]) users.push_back(y); else fr.push_back(y); } }
                    }
                }
                if (users.size() < 2) continue;
                for (size_t i = users.size(); i > 1; i--) swap(users[i - 1], users[rng(i)]);
                users.resize((users.size() >= 3 && rng(3) == 0) ? 3 : 2);
            }
            int fsum = 0; for (int u : users) { fsum += computeRm(u, deepRmCap); releaseRm(); }
            int fg = computeRmMulti(users, 2 * deepRmCap); releaseRm();
            if (fg < 4) continue;
            int sc = (mode == 2) ? fg : fg - fsum;
            if (mode != 2 && sc < 1) continue;
            if (sc > bestS) { bestS = sc; grp = users; ties = 1; } else if (sc == bestS && rng(++ties) == 0) grp = users;
        }
        return !grp.empty();
    }
    // reconstruct a hit into a plan (ordered new values) for target index ti
    bool hitPlan(const Hit& h, const DeepQuery& q, vector<u64>& plan, int& ti) {
        plan.clear();
        auto finishY = [&](uint32_t yi) { u64 y = q.Y[yi]; if (y != q.Xs[ti]) { plan.push_back(y); linkOp(q.Xs[ti], y, plan); } };
        switch (h.kind) {
        case HK_SPLIT2: case HK_SPLIT1: {   // y = d1 o d2 ; a=d1 b=d2
            uint32_t yi = h.info & 255; if (yi >= q.Y.size()) return false; ti = q.Ybase[yi];
            if (!need(h.a, plan) || !need(h.b, plan)) return false;
            finishY(yi); return true; }
        case HK_NEARK: case HK_NEARK1: case HK_NEARALL: {   // y = A*B +- R ; a=A b=B c=R
            uint32_t yi = h.info & 255; if (yi >= q.Y.size()) return false; ti = q.Ybase[yi];
            if (!need(h.a, plan) || !need(h.b, plan)) return false;
            u128 pp = (u128)h.a * h.b; if (pp > L) return false;
            plan.push_back((u64)pp);
            if (h.c) { if (!need(h.c, plan)) return false; }
            finishY(yi); return true; }
        case HK_SPLITK2: case HK_SPLITK1: {   // y = d1 +- k*w ; a=d1 b=w c=k
            uint32_t yi = h.info & 255; if (yi >= q.Y.size()) return false; ti = q.Ybase[yi];
            if (!need(h.a, plan) || !need(h.b, plan) || !need(h.c, plan)) return false;
            u128 pp = (u128)h.b * h.c; if (pp > L) return false; plan.push_back((u64)pp);
            finishY(yi); return true; }
        case HK_HORNER1: ti = h.info; if (ti >= (int)q.Xs.size()) return false;
            if (!need(h.a, plan)) return false; linkOp(q.Xs[ti], h.a, plan); return true;
        case HK_HORNER2: case HK_HORNER3: {   // chain y1=a, y2=b, (y3=c); last in D2
            ti = h.info; if (ti >= (int)q.Xs.size()) return false;
            u64 last = h.kind == HK_HORNER2 ? h.b : h.c;
            if (!need(last, plan)) return false;
            if (h.kind == HK_HORNER3) { linkOp(h.b, h.c, plan); plan.push_back(h.b); }
            linkOp(h.a, h.b, plan); plan.push_back(h.a);
            linkOp(q.Xs[ti], h.a, plan);
            return true; }
        }
        return false;
    }
    // verify plan exactly: each value derivable from K + earlier plan values; all Xs derivable at the end
    bool planDerivable(const vector<u64>& plan, const vector<u64>& Xs) {
        const vector<u64>& Kb = rb.withRm ? rb.K0 : rb.K;
        vector<u64> avail(Kb.begin(), Kb.end());
        U64Set av2; av2.init(13); for (u64 v : avail) av2.insert(v);
        auto derivable = [&](u64 v) {
            if (v == 1) return true;
            for (u64 a : avail) { bool ok = false; invOps(v, a, L, [&](u64 w, int) { if (!ok && av2.has(w)) ok = true; }); if (ok) return true; }
            return false;
        };
        vector<char> xin(Xs.size(), 0);
        auto addXs = [&]() { for (size_t i = 0; i < Xs.size(); i++) if (!xin[i] && derivable(Xs[i])) { xin[i] = 1; avail.push_back(Xs[i]); av2.insert(Xs[i]); } };
        for (u64 v : plan) {
            if (!derivable(v)) { addXs(); if (!derivable(v)) { if (dbgPD && dbgPD--) { fprintf(stderr, "    PD fail v=%llu inK0=%d rm=%d inV=%d plan:", v, (int)rb.k0set.has(v), (int)rb.rmset.has(v), (int)(look(v) >= 0)); for (u64 u : plan) fprintf(stderr, " %llu%s", u, rb.rmset.has(u) ? "r" : (look(u) >= 0 ? "v" : "n"));
                    int sl = look(v); if (sl >= 0) { int st = rb.supOrig.empty() ? -1 : rb.supOrig[sl]; fprintf(stderr, " | supOrig %d", st); if (st >= 0) { int m3[3] = {ta[st], tb[st], tc[st]}; for (int y : m3) fprintf(stderr, " [%llu k0=%d rm=%d free=%d alive=%d]", val[y], (int)rb.k0set.has(val[y]), (int)rb.rmset.has(val[y]), (int)freeMark[y], (int)alive[y]); } }
                    fprintf(stderr, " | inK=%d S1cost=%d withRm=%d\n", (int)inK(v), s1cost(v), (int)rb.withRm); } return false; } }
            avail.push_back(v); av2.insert(v);
        }
        addXs(); addXs();
        for (char c : xin) if (!c) return false;
        return true;
    }
    ll stMulti = 0, stMultiAcc = 0, stMultiGain = 0; ll kCand[12] = {}, kAcc[12] = {}, kGain[12] = {};
    double tPick = 0, tKc = 0, tRec = 0, tEval = 0, tSeq = 0; ll stBusy = 0, stSeq = 0, stSeqMatch = 0; bool seqJoint = true; bool forcedDone = false; bool heavyJoint = false; int spCap = 6000; int seqRounds = getenv("GW_ROUNDS") ? atoi(getenv("GW_ROUNDS")) : 8; bool seqBoth = getenv("GW_SEQONE") == nullptr; double pairQP = getenv("GW_PAIRQ") ? atof(getenv("GW_PAIRQ")) : 0.8; int seqM = getenv("GW_SEQM") ? atoi(getenv("GW_SEQM")) : 48; int seqMplans = 300, seqNew = getenv("GW_SEQNEW") ? atoi(getenv("GW_SEQNEW")) : 700; int dbgPD = getenv("GW_DBGPD") ? 5 : 0; bool reuseRm = getenv("GW_NOREUSE") == nullptr; int minPlatNew = 2;
    int batchM = 3; int forceMode = getenv("GW_MODE") ? atoi(getenv("GW_MODE")) : -1;
    // pick up to m distinct X with f >= 3 (weight ~ f)
    vector<int> pickDeepXs(int m) {
        vector<pair<int, int>> cand; int tot = 0;
        for (int i = 0; i < nal; i++) {
            int x = al[i]; if (fre(x) || !anyRm(x)) continue;
            int f = computeRm(x, deepRmCap); releaseRm();
            if (f >= fMin) { cand.push_back({x, f}); tot += f; }
        }
        vector<int> out;
        while ((int)out.size() < m && tot > 0) {
            int r = (int)rng(tot); size_t k = 0;
            for (; k < cand.size(); k++) { r -= cand[k].second; if (r < 0) break; }
            if (k >= cand.size()) k = cand.size() - 1;
            out.push_back(cand[k].first); tot -= cand[k].second; cand[k] = cand.back(); cand.pop_back();
        }
        return out;
    }
    // returns: 1 accepted, 0 not accepted, -1 GPU busy (nothing done)
    int deepMove(bool multi) {
        if (!gpu) return 0;
        if (!gpuMtx->try_lock()) { stBusy++; return -1; }
        double t0 = nowSec();
        vector<int> xs;
        if (multi) {
            if (getenv("GW_FORCEX") && !forcedDone) { forcedDone = true; vector<u64> fv = parseList(getenv("GW_FORCEX")); for (u64 v : fv) { int sl = look(v); if (sl >= 0) xs.push_back(sl); } }
            else pickDeepGroup(xs); }
        else xs = pickDeepXs(batchM);
        if (xs.empty()) { gpuMtx->unlock(); return 0; }
        int nx = (int)xs.size();
        // individual removable sets (single mode) and joint K
        vector<vector<u64>> RmV(nx); vector<int> fs(nx, 0);
        if (!multi) for (int i = 0; i < nx; i++) { computeRm(xs[i], deepRmCap); for (int r : rb.Rm) RmV[i].push_back(val[r]); releaseRm(); }
        double tp1 = nowSec(); tPick += tp1 - t0;
        int fj = computeRmMulti(xs, multi ? 2 * deepRmCap : deepRmCap * nx);
        bool useReuse = reuseRm && multi; spCap = heavyJoint ? 8192 : 6000;
        needSP = multi || prodP > 0; computeK(true, useReuse); needSP = true;
        if (multi) { for (int r : rb.Rm) RmV[0].push_back(val[r]); fs[0] = fj; }
        else { U64Set k0; k0.init(12); for (u64 v : rb.K0) k0.insert(v);
               for (int i = 0; i < nx; i++) { vector<u64> keep; for (u64 v : RmV[i]) if (!k0.has(v)) keep.push_back(v); RmV[i] = keep; fs[i] = (int)keep.size(); } }
        int fmax = *max_element(fs.begin(), fs.end());
        tKc += nowSec() - tp1;
        int slack = gcMode ? (rng.u() < gcUp ? 1 : 0) : (cost() + 1 <= best + cap && rng(deepSlackP) == 0) ? 1 : 0;
        DeepQuery q; q.Xs = rb.Xs; q.X = rb.Xs[0]; q.L = L; q.lim = multi ? 7 : min(7, fmax + slack); q.K = rb.K; q.S1 = rb.S1; q.SC = rb.SC; q.KC = rb.KC;      // sorted by buildKS
        for (int i = 0; i < nx; i++) { q.Y.push_back(q.Xs[i]); q.Yextra.push_back(0); q.Ybase.push_back(i); }
        q.split2 = rng.u() < split2P;
        q.useProd = !multi && q.lim >= 4 && rng.u() < prodP; if (q.useProd) q.SP = rb.SP;
        rb.prodOn = q.useProd;
        q.horner3 = q.lim >= 3;
        q.horner3full = q.lim >= 4 && (q.split2 || rng.u() < h3fullP);
        q.shifts = !multi && q.lim >= 5 && q.split2;
        if (q.shifts) {   // shifted targets G = |X0 - k| for the K values nearest to X0
            auto it = lower_bound(q.K.begin(), q.K.end(), q.X);
            vector<pair<u64, u64>> nr;
            for (int d = -6; d <= 5; d++) { ll ix = (ll)(it - q.K.begin()) + d; if (ix < 0 || ix >= (ll)q.K.size()) continue; u64 k = q.K[ix]; if (k == q.X) continue;
                u64 g = k > q.X ? k - q.X : q.X - k; if (g >= 2 && !inK(g)) nr.push_back({g, k}); }
            sort(nr.begin(), nr.end()); nr.erase(unique(nr.begin(), nr.end()), nr.end());
            for (size_t i = 0; i < nr.size() && q.Y.size() < 12; i++) { q.Y.push_back(nr[i].first); q.Yextra.push_back(1); q.Ybase.push_back(0); }
        }
        vector<Hit> hits; double gms = 0;
        gpu->query(q, hits, gms);
        gpuMtx->unlock();
        gpuMsTot += gms; stDeep++; if (multi) stMulti++;
        double tr = nowSec();
        // reconstruct per-target plans, cheapest first (hits come grouped by cost bucket)
        vector<vector<pair<int, vector<u64>>>> per(nx);   // (cost*16+kind, plan)
        vector<int> zeroNew(nx, 0);
        if (getenv("GW_WATCH") && multi) { vector<u64> wv = parseList(getenv("GW_WATCH")); size_t idx = 0;
            for (auto& h : hits) { idx++; if (find(wv.begin(), wv.end(), h.a) != wv.end() || find(wv.begin(), wv.end(), h.b) != wv.end() || find(wv.begin(), wv.end(), h.c) != wv.end())
                fprintf(stderr, "    RAWW idx %zu kind %u info %u a=%llu b=%llu c=%llu\n", idx, h.kind, h.info, h.a, h.b, h.c); }
            fprintf(stderr, "    RAWW total %zu K has 356582134258860032:%d 2141076168:%d(rm %d) 29273:%d 250689427576254778:%d\n", hits.size(), (int)inK(356582134258860032ULL), (int)inK(2141076168ULL), (int)rb.rmset.has(2141076168ULL), (int)inK(29273ULL), (int)inK(250689427576254778ULL)); }
        vector<set<vector<u64>>> seen(nx);
        size_t perCap = multi ? (heavyJoint ? 2500 : 300) : 300;
        for (auto& h : hits) {
            if (nowSec() - tr > 0.3) break;
            vector<u64> plan; int ti = 0;
            if (!hitPlan(h, q, plan, ti)) continue;
            if (dbgPD && plan.size() == 1 && rb.rmset.has(plan[0])) { fprintf(stderr, "    RAW kind %u plan1 %llu a=%llu b=%llu c=%llu\n", h.kind, plan[0], h.a, h.b, h.c); }
            if (per[ti].size() >= perCap) continue;
            if (hasPban) { bool bb = false; for (u64 v : plan) if (pban.has(v)) bb = true; if (bb) continue; }
            vector<u64> own{rb.Xs[ti]};
            int c = multi ? planCost(plan) : planCost(plan, &own);
            if (c == 0) { if (zeroNew[ti] >= 20) continue; }
            vector<u64> key = plan; sort(key.begin(), key.end());
            if (!seen[ti].insert(key).second) continue;
            if (c == 0) zeroNew[ti]++;
            per[ti].push_back({c * 16 + (int)h.kind, plan});
        }
        struct Cand { int net; int ti; vector<u64> plan; int kinds; int c; };
        vector<Cand> cands;
        auto consider = [&](vector<u64> plan, int ti, int kinds) {
            vector<u64> own{rb.Xs[ti]};
            int c = multi ? planCost(plan) : planCost(plan, &own);
            const vector<u64>& Rv = RmV[multi ? 0 : ti]; int f = fs[multi ? 0 : ti];
            int kept = 0; for (u64 v : plan) for (u64 r : Rv) if (v == r) kept++;
            int net = c - (f - kept);
            if (net > slack) return;
            if (c == 0 && kept == f) return;   // old way
            if (useReuse && net >= 0 && c < minPlatNew) return;   // near no-op plateau rewrites (cone reuse) are not worth a deep move
            cands.push_back({net, ti, plan, kinds, c});
        };
        if (!multi) { for (int ti = 0; ti < nx; ti++) for (auto& pp : per[ti]) consider(pp.second, ti, 1 << (pp.first & 15)); }
        else {
            for (auto& v : per) sort(v.begin(), v.end(), [](const pair<int, vector<u64>>& a, const pair<int, vector<u64>>& b) { return a.first < b.first; });
            bool allHave = true; for (auto& v : per) if (v.empty()) allHave = false;
            if (allHave) {
                vector<size_t> lim1(nx); for (int t = 0; t < nx; t++) lim1[t] = min(per[t].size(), (size_t)(nx >= 3 ? 20 : 300));
                vector<int> idx(nx, 0); size_t combos = 0;
                for (;;) {
                    vector<u64> pl; int kinds = 0;
                    for (int t = 0; t < nx; t++) { auto& pp = per[t][idx[t]]; pl.insert(pl.end(), pp.second.begin(), pp.second.end()); kinds |= 1 << (pp.first & 15); }
                    consider(pl, 0, kinds);
                    if (++combos > 4000 || cands.size() > 3000) break;
                    int t = nx - 1; while (t >= 0 && ++idx[t] >= (int)lim1[t]) { idx[t] = 0; t--; }
                    if (t < 0) break;
                }
            }
            // sequential joint stage: later targets may reuse new helpers of the first target's plans
            vector<int> t1list;
            { vector<pair<int, int>> tc; for (int t = 0; t < nx; t++) if (!per[t].empty()) tc.push_back({per[t][0].first >> 4, t});
              sort(tc.begin(), tc.end()); for (auto& p : tc) t1list.push_back(p.second);
              if ((nx >= 3 || !seqBoth || !heavyJoint) && t1list.size() > 1) t1list.resize(1); }
            for (int t1 : t1list) if (seqJoint) {
                double ts = nowSec();
                int M = min((int)per[t1].size(), seqM);
                if (getenv("GW_WATCH")) { vector<u64> wv = parseList(getenv("GW_WATCH"));
                    for (int t = 0; t < nx; t++) for (size_t i = 0; i < per[t].size(); i++) for (u64 v : per[t][i].second) if (find(wv.begin(), wv.end(), v) != wv.end())
                        fprintf(stderr, "    WATCH target %d rank %zu cost %d kind %d has %llu (plan size %zu)\n", t, i, per[t][i].first >> 4, per[t][i].first & 15, v, per[t][i].second.size());
                    fprintf(stderr, "    WATCH per sizes %zu %zu, hits %zu\n", per[0].size(), per.size() > 1 ? per[1].size() : 0, hits.size()); }
                vector<u64> K1 = rb.K, K0save = rb.K0;
                vector<pair<double, u64>> cv;
                { U64Set k2s; k2s.init(12); for (u64 v : K1) k2s.insert(v); k2s.insert(rb.Xs[t1]);
                  double lt = 0; int no = 0; for (int t = 0; t < nx; t++) if (t != t1) { lt += log2((double)rb.Xs[t]); no++; } lt /= max(1, no);
                  U64Set cs; cs.init(16);
                  for (auto& pp : per[t1]) for (u64 v : pp.second) if (look(v) < 0 && !k2s.has(v) && cs.insert(v)) cv.push_back({fabs(log2((double)v) - lt), v});
                  sort(cv.begin(), cv.end());
                  if (getenv("GW_WATCH")) { vector<u64> wv = parseList(getenv("GW_WATCH")); for (size_t i = 0; i < cv.size(); i++) if (find(wv.begin(), wv.end(), cv[i].second) != wv.end()) fprintf(stderr, "    WATCHK2 t1=%d rank %zu of %zu v=%llu d=%.2f\n", t1, i, cv.size(), cv[i].second, cv[i].first); } }
                M = (int)per[t1].size();
                int chunk = max(1, min(heavyJoint ? 250 : 150, 1000 - (int)K1.size() - 1));
                int rounds = heavyJoint ? seqRounds : 1;
                for (int round = 0; round < rounds && (round == 0 || round * chunk < (int)cv.size()); round++) {
                vector<u64> K2 = K1; K2.push_back(rb.Xs[t1]); vector<u64> borrowed{rb.Xs[t1]};
                for (int i = round * chunk; i < (int)cv.size() && i < (round + 1) * chunk; i++) { K2.push_back(cv[i].second); borrowed.push_back(cv[i].second); }
                rb.borrow.init(12); for (u64 v : borrowed) rb.borrow.insert(v); rb.withBorrow = true;
                vector<u64> Xs1 = rb.Xs; vector<int> others; for (int t = 0; t < nx; t++) if (t != t1) others.push_back(t);
                KState ks; ks.K0 = K0save; swapK(ks); setKList(K2);
                DeepQuery q2; q2.L = L; q2.lim = 6; q2.K = rb.K; q2.S1 = rb.S1; q2.SC = rb.SC; q2.KC = rb.KC;
                for (int t : others) { q2.Xs.push_back(Xs1[t]); q2.Y.push_back(Xs1[t]); q2.Yextra.push_back(0); q2.Ybase.push_back((int)q2.Xs.size() - 1); }
                if (getenv("GW_WATCH")) { vector<u64> wv = parseList(getenv("GW_WATCH")); for (u64 w : wv) { size_t r = find(rb.SP.begin(), rb.SP.end(), w) - rb.SP.begin(); fprintf(stderr, "    WATCHSP t1=%d v=%llu inK=%d inS1=%d c2=%d SPrank=%zu/%zu SPmax=%llu\n", t1, w, (int)inK(w), (int)inS1(w), (int)(s1cost(w) == 2), r, rb.SP.size(), rb.SP.empty() ? 0ULL : rb.SP.back()); } }
                q2.X = q2.Xs[0]; q2.split2 = heavyJoint || rng.u() < split2P; q2.horner3 = true; q2.horner3full = rng.u() < h3fullP; q2.useProd = true; q2.SP = rb.SP; rb.prodOn = true; q2.split2Sub = true;
                vector<Hit> hits2; double gms2 = 0;
                { lock_guard<mutex> lk(*gpuMtx); gpu->query(q2, hits2, gms2); }
                gpuMsTot += gms2; stSeq++;
                vector<vector<pair<int, vector<u64>>>> per2(others.size()); vector<set<vector<u64>>> seen2(others.size());
                rb.Xs = q2.Xs; double tr2 = nowSec();
                for (auto& h : hits2) {
                    if (nowSec() - tr2 > 0.4) break;
                    vector<u64> plan; int ti = 0;
                    if (!hitPlan(h, q2, plan, ti)) continue;
                    if (per2[ti].size() >= (heavyJoint ? 200u : 100u)) continue;
                    if (hasPban) { bool bb = false; for (u64 v : plan) if (pban.has(v)) bb = true; if (bb) continue; }
                    vector<u64> key = plan; sort(key.begin(), key.end());
                    if (!seen2[ti].insert(key).second) continue;
                    per2[ti].push_back({(int)plan.size() * 16 + (int)h.kind, plan});
                }
                if (getenv("GW_WATCH")) { vector<u64> wv = parseList(getenv("GW_WATCH"));
                    for (size_t t = 0; t < per2.size(); t++) for (size_t i = 0; i < per2[t].size(); i++) { int hit = 0; for (u64 v : per2[t][i].second) if (find(wv.begin(), wv.end(), v) != wv.end()) hit++;
                        if (hit >= 2) { fprintf(stderr, "    WATCH2 t1=%d rank %zu kind %d hits %d plan:", t1, i, per2[t][i].first & 15, hit); for (u64 v : per2[t][i].second) fprintf(stderr, " %llu%s", v, rb.borrow.has(v) ? "b" : (rb.rmset.has(v) ? "r" : "")); fprintf(stderr, "\n"); } } }
                rb.Xs = Xs1; rb.withBorrow = false; rb.prodOn = false;
                swapK(ks);
                bool allHave2 = true; for (auto& v : per2) if (v.empty()) allHave2 = false;
                if (verbose) { fprintf(stderr, "    seq t1=%d M=%d K2=%zu hits2=%zu per2:", t1, M, K2.size(), hits2.size()); for (auto& v : per2) fprintf(stderr, " %zu", v.size()); fprintf(stderr, " per:"); for (auto& v : per) fprintf(stderr, " %zu", v.size()); fprintf(stderr, " cands %zu\n", cands.size()); }
                if (allHave2 && per2.size() == 1) {   // match each stage-2 plan with stage-1 plans that contain its borrowed values
                    unordered_set<u64> bset(borrowed.begin(), borrowed.end());
                    size_t combos = 0;
                    for (auto& q : per2[0]) {
                        vector<u64> B; for (u64 v : q.second) if (bset.count(v) && v != Xs1[t1]) B.push_back(v);
                        int matched = 0;
                        for (int i = 0; i < M && matched < 4; i++) {
                            auto& pv = per[t1][i].second; bool ok = true;
                            for (u64 b : B) if (find(pv.begin(), pv.end(), b) == pv.end()) { ok = false; break; }
                            if (!ok) continue;
                            matched++;
                            vector<u64> pl = pv; pl.push_back(Xs1[t1]); pl.insert(pl.end(), q.second.begin(), q.second.end());
                            consider(pl, 0, (1 << (per[t1][i].first & 15)) | (1 << (q.first & 15)) | (1 << 11));
                            combos++;
                        }
                    }
                    stSeqMatch += combos;
                } else if (allHave2) {
                    for (auto& v : per2) sort(v.begin(), v.end(), [](const pair<int, vector<u64>>& a, const pair<int, vector<u64>>& b) { return a.first < b.first; });
                    size_t combos = 0;
                    for (int i = 0; i < M && combos < 6000; i++) {
                        vector<int> idx2(per2.size(), 0);
                        for (;;) {
                            vector<u64> pl = per[t1][i].second; pl.push_back(Xs1[t1]); int kinds = 1 << (per[t1][i].first & 15);
                            for (size_t t = 0; t < per2.size(); t++) { auto& pp = per2[t][idx2[t]]; pl.insert(pl.end(), pp.second.begin(), pp.second.end()); kinds |= 1 << (pp.first & 15); }
                            size_t before = cands.size();
                            consider(pl, 0, kinds | (1 << 11));
                            (void)before;
                            if (++combos > 6000) break;
                            int t = (int)per2.size() - 1; while (t >= 0 && ++idx2[t] >= (int)per2[t].size()) { idx2[t] = 0; t--; }
                            if (t < 0) break;
                        }
                    }
                }
                }   // rounds
                tSeq += nowSec() - ts;
            }
        }
        // verify exactly; keep the best few
        sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) { return a.net < b.net || (a.net == b.net && a.c > b.c); });
        vector<Cand> good; set<vector<u64>> seenFull;
        for (auto& cd : cands) {
            if (good.size() >= 64) break;
            if (!good.empty() && cd.net > good[0].net + 1) break;
            vector<u64> key = cd.plan; sort(key.begin(), key.end()); key.push_back(cd.ti);
            if (!seenFull.insert(key).second) continue;
            vector<u64> need1 = multi ? rb.Xs : vector<u64>{rb.Xs[cd.ti]};
            if (!planDerivable(cd.plan, need1)) continue;
            good.push_back(cd);
            for (int k = 0; k < 12; k++) if (cd.kinds >> k & 1) kCand[k]++;
        }
        releaseRm();
        tRec += nowSec() - tr;
        stDeepHits += good.size();
        if (good.empty()) {
            if (verbose) fprintf(stderr, "   deep%s nx=%d X0=%llu (%d bits) fmax=%d lim=%d K=%zu S1=%zu hits=%zu no cands gpu=%.0fms\n", multi ? "M" : "", nx, q.X, 64 - __builtin_clzll(q.X), fmax, q.lim, q.K.size(), q.S1.size(), hits.size(), gms);
            deepCpuTime += (nowSec() - t0) - gms / 1000; return 0;
        }
        int bestNet = good[0].net;
        for (size_t i = 0; i < good.size();) { size_t j = i; while (j < good.size() && good[j].net == good[i].net && good[j].c == good[i].c) j++; for (size_t k = j; k > i + 1; k--) swap(good[k - 1], good[i + rng(k - i)]); i = j; }
        double te0 = nowSec();
        vector<u64> snap = curSetOrdered(); int c0 = cost();
        int bestCost = INT_MAX; vector<u64> bestSetCand; int bestKinds = 0;
        int evals = 0;
        for (size_t oi = 0; oi < good.size() && evals < 6; oi++) {
            auto& cd = good[oi]; evals++;
            unordered_set<u64> rmset(RmV[multi ? 0 : cd.ti].begin(), RmV[multi ? 0 : cd.ti].end());
            for (u64 v : cd.plan) rmset.erase(v);
            double px = 1e18; if (multi) { for (int x : xs) px = min(px, posv[x]); } else px = posv[xs[cd.ti]];
            vector<pair<double, u64>> ord;
            for (int i = 0; i < nal; i++) if (!isS[al[i]] && !rmset.count(av[i])) ord.push_back({posv[al[i]], av[i]});
            for (size_t i = 0; i < cd.plan.size(); i++) if (look(cd.plan[i]) < 0) ord.push_back({px - 1e-3 * (cd.plan.size() - i), cd.plan[i]});
            sort(ord.begin(), ord.end()); vector<u64> nv; for (auto& p : ord) nv.push_back(p.second);
            if (!loadSet(nv)) continue;
            if (!gcMode) pruneAll(-1);
            int cc = cost();
            if (cc < bestCost || (cc == bestCost && rng(2) == 0)) { bestCost = cc; bestSetCand = curSetOrdered(); bestKinds = cd.kinds; }
        }
        bool accept = false;
        if (verbose) fprintf(stderr, "   deep%s nx=%d X0=%llu (%d bits) fmax=%d lim=%d K=%zu S1=%zu hits=%zu cands=%zu bestNet=%d gpu=%.0fms eval best=%d c0=%d\n",
                             multi ? "M" : "", nx, q.X, 64 - __builtin_clzll(q.X), fmax, q.lim, q.K.size(), q.S1.size(), hits.size(), good.size(), bestNet, gms, bestCost, c0);
        if (bestCost < c0) { accept = true; stDeepGain++; if (multi) stMultiGain++; }
        else if (bestCost == c0 && rng.u() < pPlateauDeep) { accept = true; stDeepPlat++; }
        else if (bestCost == c0 + 1 && (gcMode ? slack : (bestCost <= best + cap && slack))) accept = true;
        if (accept) for (int k = 0; k < 12; k++) if (bestKinds >> k & 1) { kAcc[k]++; if (bestCost < c0) kGain[k]++; }
        if (accept) { loadSet(bestSetCand); stDeepAcc++; if (multi) stMultiAcc++; movesSinceFail += 50; onState(); }
        else loadSet(snap);
        deepCpuTime += (nowSec() - t0) - gms / 1000; tEval += nowSec() - te0;
        return accept ? 1 : 0;
    }
    double multiP = 0.3, split2P = 0.25, h3fullP = 0.25, prodP = getenv("GW_PRODP") ? atof(getenv("GW_PRODP")) : 0.25;
};
