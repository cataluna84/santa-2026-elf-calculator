// included inside struct Walker (near-miss search): near-miss rebuild of X with up to 5 new values, CPU only.
// X = P +- v; P (1..3 new values) comes from the nearest elements of S1, S1 o K and S1 x S1 to X; the remainder v is in K, S1 or S2.
// Every octave of v holds about the same number of solutions, so the few nearest P per operand give most of them for a tiny part of the enumeration.
// Uses the state of rebuildMove: kv[0..nk) = K, sf = filter of S1(K), gone[] = Rm.
struct Near {   // S1(K) u K sorted, bucket index on exponent + 8 mantissa bits
    static const int MB = 8; vector<u64> v; vector<u32> bs, p; vector<u16> kk;
    static inline int key(u64 x) { double d = (double)x; u64 b; memcpy(&b, &d, 8); return (int)((b >> (52 - MB)) - (1023ull << MB)); }
    void build(const u64* src, size_t n) {
        bs.assign((62 << MB) + 2, 0); kk.resize(n); v.resize(n); for (size_t i = 0; i < n; i++) { int k = key(src[i]); kk[i] = (u16)k; bs[k + 1]++; }
        for (size_t i = 1; i < bs.size(); i++) bs[i] += bs[i - 1];
        p.assign(bs.begin(), bs.end()); for (size_t i = 0; i < n; i++) v[p[kk[i]]++] = src[i];
        for (size_t b = 0; b + 1 < bs.size(); b++) { size_t lo = bs[b], hi = bs[b + 1]; if (hi - lo < 2) continue; if (hi - lo > 24) { sort(v.begin() + lo, v.begin() + hi); continue; }
            for (size_t i = lo + 1; i < hi; i++) { u64 x = v[i]; size_t j = i; while (j > lo && v[j - 1] > x) { v[j] = v[j - 1]; j--; } v[j] = x; } }
        v.erase(unique(v.begin(), v.end()), v.end()); if (v.size() < n) { fill(bs.begin(), bs.end(), 0); for (u64 x : v) bs[key(x) + 1]++; for (size_t i = 1; i < bs.size(); i++) bs[i] += bs[i - 1]; }
    }
    inline size_t lb(u64 y) const { int k = key(y); size_t i = bs[k], e = bs[k + 1]; while (i < e && v[i] < y) i++; return i; }   // first index with v >= y (y >= 1)
} nl;
int oDeep = 0, oDeepMin = 3, oM = 48, oT3 = 0, oR1 = 1; double oNeu = 1, oDup = 1, sNow = 0, sDeep = 1e9, oDp = 1;
int oNA = 16, nlAge = 1 << 30; ll dNl = 0, dEval = 0, dHit[10] = {}, dAcc[10] = {}, dGain[10] = {}; double mulP = 1; vector<u64> nlBuf; vector<double> nlKd;
void genNear() { PFS(25, "genNear");
    dNl++; nlAge = 0; const int nk = nal; const u64* kv = av; const double *ki = ai; nlKd.resize(nk + 8); double* kd = nlKd.data(); for (int i = 0; i < nk + 8; i++) kd[i] = i < nk ? (double)av[i] : 1.0;
    nlBuf.resize((size_t)nk * nk * 2 + 4 * nk + 64); u64* o = nlBuf.data(); size_t n = 0; const Z LZ = zset(L), O = zset(1);
    auto put = [&](M8 m, Z v) { _mm512_storeu_si512(o + n, _mm512_maskz_compress_epi64(m, v)); n += __builtin_popcount(m); };
    for (int i = 0; i < nk; i++) { const u64 a = kv[i]; const Z A = zset(a); const ZD iA = _mm512_set1_pd(ki[i]); const u64 La = L / a; o[n++] = a;
        for (int j = i; j < nk; j += 8) { M8 t = tailMask(nk - j); Z y = _mm512_loadu_si512(kv + j); Z s = _mm512_add_epi64(y, A); put(_mm512_mask_cmple_epi64_mask(t, s, LZ), s);
            put(_mm512_mask_cmpneq_epi64_mask(t, y, A), _mm512_sub_epi64(y, A)); if (a < 2) continue;
            M8 mp = _mm512_mask_cmple_epi64_mask(t, y, zset(La)); if (mp) put(mp, _mm512_mullo_epi64(y, A));
            ZD yd = _mm512_loadu_pd(kd + j); M8 mq = zmaybeInt(_mm512_mask_cmpgt_epi64_mask(t, y, A), _mm512_mul_pd(yd, iA)); if (mq) { Z q; mq = zdivExact(mq, y, yd, A, iA, q); mq = _mm512_mask_cmpgt_epi64_mask(mq, q, O); if (mq) put(mq, q); } } }
    nl.build(o, n);
}
u64 s2of(u64 v) {   // w in S1(K) with v = w o k for some k in K; 0 if none
    const Z HV = zset(v * HC), V = zset(v); const ZD Vd = _mm512_set1_pd((double)v); const u64 Lv = L / v; int blk = (nk + 7) / 8, o = (int)rng(blk); u64 r = 0;
    auto tst = [&](u64 w) { if (!r && w && w != v && w <= L && inS1v(w)) r = w; };
    for (int q = 0; q < blk && !r; q++) { int i = (q + o < blk ? q + o : q + o - blk) * 8; unsigned t = tailMask(nk - i); Z hy = _mm512_load_si512(kh + i);
        unsigned m = flt16(sf, fw, _mm512_sub_epi64(HV, hy), _mm512_add_epi64(HV, hy)) & (t | t << 8); if (m) eachBit(m, [&](int l) { u64 k = kv[i + (l & 7)]; tst(l >= 8 ? v + k : k > v ? k - v : v - k); });
        if (r) break;
        if (kv[i] <= Lv) { m = t & flt8(sf, fw, _mm512_mullo_epi64(hy, V)); if (m) eachBit(m, [&](int l) { u64 k = kv[i + l]; if (k > 1 && k <= Lv) tst(v * k); }); }
        if (kv[i] * 2 <= v) { M8 d = zmaybeInt((M8)t, _mm512_mul_pd(Vd, _mm512_load_pd(ki + i))); if (d) { Z z; d = zdivExact(d, V, Vd, _mm512_load_si512(kv + i), _mm512_load_pd(ki + i), z); eachBit(d, [&](int l) { u64 k = kv[i + l]; if (k > 1 && k < v && flt1(sf, fw, v / k * HC)) tst(v / k); }); } }
    }
    return r;
}
struct HY { u64 y, z, d; }; vector<HY> hy; struct HC_ { u64 v, P, y, z, d; }; vector<HC_> hc; int oH = 0;
struct NC { u64 R, P, a, b; int c; }; vector<NC> nc;
template <class OF> void finishP(const NC& z, int lim, OF& offer) {   // P = z.P from the new values a, b (0 = none): cheapest completion of X = P +- R
    u64 v = z.R, p[8]; int n = 0; if (z.a) p[n++] = z.a; if (z.b && z.b != z.a) p[n++] = z.b;
    if (v == 0) { offer(p, n); return; }
    p[n++] = z.P; if (v == z.a || v == z.b || inKv(v)) { offer(p, n); return; }
    p[n] = v; if (inS1x(v)) { offer(p, n + 1); return; }
    for (u64 o : {z.a, z.b}) if (o) { bool f = false; invOps(v, o, L, [&](u64 w, int) { if (!f && (inKv(w) || w == z.a || w == z.b)) f = true; }); if (f) { offer(p, n + 1); return; } }
    if (z.c + 2 > lim) return;
    u64 w = s2of(v); if (w) { p[n] = w; p[n + 1] = v; offer(p, n + 2); }
}
template <class OF> void deepNear(u64 X, int f, int lim, int& bestC, int& kind, OF& offer) { PFS(26, "deepNear");
    if (nlAge++ >= oNA) genNear(); dEval++; const int n = nk; const vector<u64>& S = nl.v; const size_t ns = S.size(); if (ns < 64) return;
    auto add = [&](u64 P, u64 a, u64 b, int c) { if (P == X || P == 0 || P > L) return; nc.push_back({P > X ? P - X : X - P, P, a, b, c}); };
    auto okS = [&](u64 a) { return !a || inKv(a) || inS1x(a); };       // still in S1(K) u K ? (the list may be older and covers all of V)
    auto q1 = [&](u64 a) { return flt1(sf, fw, a * HC) || inKv(a); };  // same, fast (superset)
    auto strip = [&](NC& z) { if (z.a && inKv(z.a)) z.a = 0; if (z.b && inKv(z.b)) z.b = 0; };
    auto run = [&](int M) { if ((int)nc.size() > M) { nth_element(nc.begin(), nc.begin() + M, nc.end(), [](const NC& x, const NC& y) { return x.R < y.R; }); nc.resize(M); }
        for (auto& z : nc) { if (!(z.c == 1 ? inS1x(z.P) : okS(z.a) && okS(z.b))) continue; strip(z); finishP(z, lim, offer); } nc.clear(); };
    // the list also holds results that need X itself or its private cone: step over them
    auto up = [&](size_t j, int m, auto f) { for (int s = 0; j < ns && s < 12 && m; j++, s++) if (q1(S[j])) { f(S[j]); m--; } };
    auto dn = [&](size_t j, int m, auto f) { for (int s = 0; j-- > 0 && s < 12 && m; s++) if (q1(S[j])) { f(S[j]); m--; } };
    nc.clear(); kind = 3; { size_t i = nl.lb(X); int m = 0; auto f1 = [&](u64 P) { if (P != X && !inKv(P)) { add(P, 0, 0, 1); m++; } };
        for (size_t j = i, s = 0; j < ns && s < 400 && m < 16; j++, s++) if (q1(S[j])) f1(S[j]); m = 0; for (size_t j = i, s = 0; j-- > 0 && s < 400 && m < 16; s++) if (q1(S[j])) f1(S[j]); } run(32);
    if (lim >= 2) { kind = 4; PFS(27, "deepC2");
        for (int i = 0; i < n; i++) { u64 k = kv[i]; size_t j;
            if (X > k) { j = nl.lb(X - k); auto f = [&](u64 w) { add(w + k, w, 0, 2); }; up(j, 1, f); dn(j, 1, f); }
            if (X <= L - k) { j = nl.lb(X + k); auto f = [&](u64 w) { if (w > k) add(w - k, w, 0, 2); }; up(j, 1, f); dn(j, 1, f); }
            if (k > 1 && X / k >= 2) { j = nl.lb(X / k); u64 Lk = L / k; auto f = [&](u64 w) { if (w <= Lk) add(w * k, w, 0, 2); }; up(j, 3, f); dn(j, 2, f); } }
        run(oM * 2); }
    if (lim >= 3 && bestC > 3 - f) { kind = 5; PFS(28, "deepC3"); size_t lo = nl.lb(2), e = min(nl.lb((u64)sqrtl((long double)X) + 2), ns), cnt0 = 0; if (lo >= ns) return;
        double thr = mulP * (1 << rng(4)) * oM * (double)X / (max<double>(1, (double)(e - lo)) * 2 * ns / 30.0); u64 T = thr >= 4e18 ? (u64)4e18 : (u64)thr;
        size_t j = min(nl.lb(X / S[lo] + 1), ns - 1); vector<NC> sm;
        for (size_t i = lo; i < e; i++) { u64 B = S[i], q = X / B; while (j > 0 && S[j] > q) j--;
            auto one = [&](u64 A, u64 P) { u64 R = P > X ? P - X : X - P; if (R < T) { if (q1(A) && q1(B)) nc.push_back({R, P, A, B, 3}); cnt0++; } else if (oR1 && lim >= 4 && flt1(sf, fw, R * HC)) sm.push_back({R, P, A, B, 3}); };
            if (S[j] <= q && S[j] > 1) one(S[j], S[j] * B);
            if (j + 1 < ns && S[j + 1] <= L / B) one(S[j + 1], S[j + 1] * B); }
        if (cnt0 < (size_t)oM) mulP = min(1e6, mulP * 1.1); else if (cnt0 > (size_t)oM * 8) mulP *= 0.9;
        for (auto& z : sm) if ((inKv(z.R) || inS1v(z.R)) && okS(z.a) && okS(z.b)) { strip(z); finishP(z, 4, offer); }
        for (auto& z : nc) if (z.R == 0 && okS(z.a) && okS(z.b)) { NC y = z; strip(y); finishP(y, lim, offer); }
        run(oM); }
    if (oH && bestC > 2 - f) { kind = 7; PFS(30, "deepH");   // X = y * d +- k, X = y * d (d in S1) or X = y / d with y = P +- v, P next to y in S1 u K
        hy.clear(); auto divY = [&](u64 z, bool nz) { const Z W = zset(z); const ZD Wd = _mm512_set1_pd((double)z);
            for (int i = 0; i < n && kv[i] * 2 <= z; i += 8) { M8 m = zmaybeInt(tailMask(n - i), _mm512_mul_pd(Wd, _mm512_load_pd(ki + i))); if (!m) continue; Z q; m = zdivExact(m, W, Wd, _mm512_load_si512(kv + i), _mm512_load_pd(ki + i), q);
                eachBit(m, [&](int l) { u64 k = kv[i + l]; if (k > 1 && k < z) hy.push_back({z / k, nz ? z : 0, 0}); }); } };
        divY(X, false); for (int i = 0; i < n; i++) { if (X > kv[i] + 1) divY(X - kv[i], true); if (X <= L - kv[i]) divY(X + kv[i], true); }
        for (u64 w : dvX) if (w > 1 && !inKv(w) && inS1x(w)) hy.push_back({X / w, 0, w});
        for (int i = 0; i < n && kv[i] <= L / X; i++) if (kv[i] > 1) hy.push_back({X * kv[i], 0, 0});
        hc.clear();
        for (auto& h : hy) { u64 y = h.y; if (y < 2 || y == X || inKv(y)) continue; const int c0 = 1 + (h.z != 0) + (h.d != 0); if (c0 >= lim) continue;
            auto one = [&](u64 P) { if (P == y || P == X) return; u64 v = P > y ? P - y : y - P; bool pk = inKv(P);
                if (inKv(v) || inS1x(v)) { if (!pk && !inS1x(P)) return; u64 p[5]; int m = 0; if (h.d) p[m++] = h.d; if (!pk) p[m++] = P; if (!inKv(v) && v != h.d && v != P) p[m++] = v; p[m++] = y; if (h.z) p[m++] = h.z; offer(p, m); }
                else if (c0 + !pk + 2 <= lim) hc.push_back({v, P, y, h.z, h.d}); };
            size_t j = nl.lb(y); up(j, 2, one); dn(j, 2, one); }
        if (bestC > 4 - f && !hc.empty()) { if ((int)hc.size() > oM) { nth_element(hc.begin(), hc.begin() + oM, hc.end(), [](const HC_& x, const HC_& y) { return x.v < y.v; }); hc.resize(oM); }
            for (auto& h : hc) { bool pk = inKv(h.P); if (!pk && !inS1x(h.P)) continue; u64 w = s2of(h.v); if (!w) continue; u64 p[6]; int m = 0; if (h.d) p[m++] = h.d; if (!pk) p[m++] = h.P; if (w != h.P && w != h.d) p[m++] = w; p[m++] = h.v; p[m++] = h.y; if (h.z) p[m++] = h.z; offer(p, m); } } }
    if (oT3 && lim >= 4 && bestC > 4 - f) { kind = 6; PFS(29, "deepT3");   // P = (w o k2) * k with remainder in S1
        for (int q = 0; q < oT3; q++) { u64 k = kv[rng(n)]; if (k < 2 || X / k < 4) continue; u64 y = X / k, Lk = L / k;
            auto tr = [&](u64 A, u64 w) { if (A < 2 || A > Lk || A == w) return; u64 P = A * k; if (P == X) return; u64 R = P > X ? P - X : X - P; if (inS1x(R) && okS(w)) { u64 p[4]; int m = 0; if (!inKv(w)) p[m++] = w; p[m++] = A; p[m++] = P; p[m++] = R; offer(p, m); } };
            for (int i = 0; i < n; i++) { u64 k2 = kv[i]; size_t j;
                if (y > k2) { j = nl.lb(y - k2); for (size_t e = j > 1 ? j - 2 : 0; e < min(ns, j + 2); e++) tr(S[e] + k2, S[e]); }
                if (y <= L - k2) { j = nl.lb(y + k2); for (size_t e = j > 1 ? j - 2 : 0; e < min(ns, j + 2); e++) if (S[e] > k2) tr(S[e] - k2, S[e]); } } } }
}
