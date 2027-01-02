// Stronger register scheduler . Order + derivation search for a fixed value set.
//  1) cone greedy: repeatedly finish the target whose undone cone changes the number of live values least (randomised)
//  2) local annealing with window-local (incremental) evaluation; moves: relocate one value, move a value with its private operands, switch derivation
#pragma once
#include "engine.h"
struct Sched2 {
    Engine& E; Rng& rng; int R = 48; int N = 0, k = 0, n = 0;
    vector<int> ch, pos, last, seq, c, stampv, isT; vector<vector<int>> users; int st = 0; ll iters = 0; double cur = 0; int ov = 0;
    vector<int> sv, sc, slast, touched;
    explicit Sched2(Engine& e) : E(e), rng(e.rng) {}
    static constexpr int MX = 1200;
    inline const Engine::Der& der(int x) const { return E.sc.opts[x][ch[x]]; }
    double pT0 = getenv("S2T0") ? atof(getenv("S2T0")) : 15.0, pT1 = getenv("S2T1") ? atof(getenv("S2T1")) : 0.5; int pIts = getenv("S2IT") ? atoi(getenv("S2IT")) : 200000, pPhi = getenv("S2PHI") ? atoi(getenv("S2PHI")) : 0;
    inline double phi(int live) const { if (pPhi) { int d = live + 1 - (R - pPhi); return d <= 0 ? 0 : d <= pPhi ? 0.1 * d * d / pPhi : 0.1 * pPhi + (d - pPhi) * 1.0; } int d = live + 1 - (R - 1); return d <= 0 ? 0 : d == 1 ? 0.15 : 1.0 + (d - 2) * 1.0; }   // live+1 <= R is feasible
    // ---- initial derivations: keep the support DAG of the engine where it is acyclic, else random ready order
    bool initDer(bool useSup) {
        E.schedBuild(); auto& S = E.sc; N = S.N; k = S.k; n = N - k; ch.assign(N, -1); isT.assign(N, 0); for (int i = 0; i < N; i++) isT[i] = E.isT[S.slotOf[i]];
        vector<char> done(N, 0); for (int i = 0; i < k; i++) done[i] = 1; int left = n; vector<int> todo; for (int i = k; i < N; i++) todo.push_back(i);
        while (left > 0) {   // closure in rounds; derivation = random among the ready ones (first round in which the value becomes ready)
            bool any = false; for (size_t i = todo.size(); i > 1; i--) swap(todo[i - 1], todo[rng(i)]);
            for (size_t q = 0; q < todo.size(); q++) { int x = todo[q]; auto& O = S.opts[x]; int nd = 0, pick = -1;
                for (int j = 0; j < (int)O.size(); j++) if (done[O[j].p] && done[O[j].q]) { if (rng(++nd) == 0) pick = j; }
                if (pick >= 0) { ch[x] = pick; done[x] = 1; left--; todo[q] = todo.back(); todo.pop_back(); q--; any = true; } }
            if (!any) return false;
        }
        (void)useSup; return true;
    }
    void buildUsers() { users.assign(N, {}); for (int x = k; x < N; x++) { auto& d = der(x); users[d.p].push_back(x); if (d.q != d.p) users[d.q].push_back(x); } }
    // ---- cone greedy order
    void coneGreedy(double noise) {
        buildUsers(); vector<int> rem(N, 0); vector<char> done(N, 0); for (int i = 0; i < N; i++) rem[i] = (int)users[i].size(); for (int i = 0; i < k; i++) done[i] = 1;
        vector<int> sinks; for (int x = k; x < N; x++) if (isT[x] || users[x].empty()) sinks.push_back(x);
        seq.clear(); vector<int> cone, dec(N, 0), mk(N, 0), stk; int ms = 0;
        auto collect = [&](int t) { cone.clear(); stk.clear(); ms++; stk.push_back(t); mk[t] = ms;
            while (!stk.empty()) { int x = stk.back(); stk.pop_back(); cone.push_back(x); auto& d = der(x); for (int y : {d.p, d.q}) if (!done[y] && mk[y] != ms) { mk[y] = ms; stk.push_back(y); } } };
        while (!sinks.empty()) {
            int bi = -1; double bs = 1e18;
            for (int i = 0; i < (int)sinks.size(); i++) { int t = sinks[i]; if (done[t]) { sinks[i] = sinks.back(); sinks.pop_back(); i--; continue; }
                collect(t); int net = 0; touched.clear();
                for (int x : cone) { auto& d = der(x); if (!dec[d.p]++) touched.push_back(d.p); if (d.q != d.p) if (!dec[d.q]++) touched.push_back(d.q); }
                for (int y : touched) { if (done[y]) { if (rem[y] == dec[y]) net--; } }
                for (int x : cone) if (rem[x] > dec[x]) net++;
                for (int y : touched) dec[y] = 0;
                double s = net + 0.02 * cone.size() + noise * rng.u(); if (s < bs) { bs = s; bi = i; } }
            if (bi < 0) break;
            int t = sinks[bi]; emit(t, done, rem); }
        for (int i = 0; i < n; i++) pos[seq[i]] = i;
    }
    void emit(int x, vector<char>& done, vector<int>& rem) {   // operands first (bigger undone subtree first), recursion depth <= chain length
        if (done[x]) return; auto& d = der(x); int a = d.p, b = d.q; auto sz = [&](int y) { if (done[y]) return 0; auto& e = der(y); return 1 + (!done[e.p]) + (!done[e.q]) + (e.p >= k && !done[e.p] ? 1 : 0); };
        if (sz(b) > sz(a) || (sz(a) == sz(b) && rng(2))) swap(a, b); emit(a, done, rem); emit(b, done, rem);
        done[x] = 1; seq.push_back(x); rem[a]--; if (a != b) rem[b]--; }
    // ---- evaluation
    void full() { last.assign(N, -1); for (int i = 0; i < n; i++) { auto& d = der(seq[i]); last[d.p] = i; last[d.q] = i; }
        c.assign(n + 1, 0); int a = 0; for (int i = 0; i < k; i++) if (last[i] >= 0) a++;
        cur = 0; ov = 0; for (int i = 0; i < n; i++) { int x = seq[i]; auto& d = der(x); int die = (last[d.p] == i) + (d.q != d.p && last[d.q] == i); c[i] = a - die; a = c[i] + (last[x] > i); cur += phi(c[i]); ov += max(0, c[i] + 1 - R); } }
    // recompute last[] and c[] inside [lo,hi] after the order of that window (or a derivation in it) changed; returns new phi sum, updates ov
    double window(int lo, int hi, int aBefore) {
        st++; for (int p = hi; p >= lo; p--) { auto& d = der(seq[p]); for (int o : {d.p, d.q}) if (stampv[o] != st) { stampv[o] = st; if (last[o] <= hi) last[o] = p; } }
        double s = 0; int a = aBefore; for (int p = lo; p <= hi; p++) { int x = seq[p]; auto& d = der(x); int die = (last[d.p] == p) + (d.q != d.p && last[d.q] == p); c[p] = a - die; a = c[p] + (last[x] > p); s += phi(c[p]); }
        return s; }
    inline int liveBefore(int p) const { return p == 0 ? a0 : c[p - 1] + (last[seq[p - 1]] > p - 1); }
    int a0 = 0;
    void rot(int f, int t) { if (f < t) rotate(seq.begin() + f, seq.begin() + f + 1, seq.begin() + t + 1); else rotate(seq.begin() + t, seq.begin() + f, seq.begin() + f + 1); }
    bool feasible() const { for (int i = 0; i < n; i++) if (c[i] + 1 > R) return false; return true; }
    bool anneal(ll its, double T0, double T1, double tEnd) {
        pos.assign(N, -1); for (int i = 0; i < n; i++) pos[seq[i]] = i; stampv.assign(N, 0); st = 0; buildUsers(); full(); a0 = 0; for (int i = 0; i < k; i++) if (last[i] >= 0) a0++;
        if (ov == 0) return true; double T = T0;
        for (ll it = 0; it < its; it++) {
            iters++; if ((it & 1023) == 0) { double fr = (double)it / its; T = T0 * pow(T1 / T0, fr); if (clk() > tEnd) return false; }
            int i = (int)rng(n), x = seq[i];
            if (rng(8) == 0) {   // switch derivation: affects last[] of old and new operands anywhere -> full evaluation
                auto& O = E.sc.opts[x]; if (O.size() < 2) continue; int j = (int)rng(O.size()); if (j == ch[x]) continue; auto& d = O[j]; if (pos[d.p] >= i || pos[d.q] >= i) continue;
                double c0 = cur; int oj = ch[x]; ch[x] = j; sc = c; slast = last; int a00 = a0; full(); a0 = 0; for (int q = 0; q < k; q++) if (last[q] >= 0) a0++;
                if (cur <= c0 || rng.u() < exp((c0 - cur) / T)) { auto& od = O[oj]; auto rm = [&](int p) { auto& v = users[p]; for (size_t q = 0; q < v.size(); q++) if (v[q] == x) { v[q] = v.back(); v.pop_back(); return; } }; rm(od.p); if (od.q != od.p) rm(od.q); users[d.p].push_back(x); if (d.q != d.p) users[d.q].push_back(x); if (ov == 0) return true; }
                else { ch[x] = oj; c = sc; last = slast; cur = c0; a0 = a00; }
                continue; }
            auto& d = der(x); int lo = max(pos[d.p], pos[d.q]) + 1, hi = n - 1; for (int u : users[x]) hi = min(hi, pos[u] - 1); if (hi <= lo) continue;
            int j; if (rng(3)) { int w = 1 + (int)rng(12); j = rng(2) ? i + w : i - w; if (j < lo) j = lo; if (j > hi) j = hi; } else j = lo + (int)rng(hi - lo + 1);
            if (j == i) continue; int a = min(i, j), b = max(i, j); int ab = liveBefore(a); double s0 = 0; for (int p = a; p <= b; p++) s0 += phi(c[p]);
            rot(i, j); double s1 = window(a, b, ab);
            if (s1 <= s0 || rng.u() < exp((s0 - s1) / T)) { cur += s1 - s0; for (int p = a; p <= b; p++) pos[seq[p]] = p; if (cur < 4.0 && feasible()) return true; }
            else { rot(j, i); window(a, b, ab); }
        }
        return false;
    }
    void exportOrder() { auto& S = E.sc; S.seq = seq; S.ch = ch; }
    void hintOrder(double noise) {   // order by the engine's position hints (ready list)
        auto& S = E.sc; vector<pair<double, int>> pr; vector<double> p(N, -1); for (int i = k; i < N; i++) p[i] = E.posv[S.slotOf[i]] + noise * rng.u(); vector<char> done(N, 0); for (int i = 0; i < k; i++) done[i] = 1; vector<int> o; for (int i = k; i < N; i++) o.push_back(i); sort(o.begin(), o.end(), [&](int a, int b) { return p[a] < p[b]; }); seq.clear();
        vector<int> rem(N, 0); for (int x : o) emit(x, done, rem); }
    int nTry = 0; vector<int> bSeq, bCh; double bCur = 1e18;   // best schedule seen (end of each anneal), for the repair walk
    void restoreBest() { if (bSeq.empty()) return; seq = bSeq; ch = bCh; buildUsers(); pos.assign(N, -1); for (int i = 0; i < n; i++) pos[seq[i]] = i; full(); }
    bool run(vector<Ins>& out, double secs, int maxTry = 1 << 30) {
        double t0 = clk(), tEnd = t0 + secs; nTry = 0; bCur = 1e18; bSeq.clear(); ll its = pIts;
        for (int t = 0; t < maxTry && (t == 0 || clk() < tEnd); t++) {
            nTry++; if (!initDer(true)) return false; pos.assign(N, -1);
            if (t % 4 == 1) hintOrder(t > 1 ? 3.0 : 0); else { double bc = 1e18; vector<int> bs, bch; int G = 12;
                for (int g = 0; g < G; g++) { if (g) { if (g % 3 == 0) initDer(true); } coneGreedy(g == 0 ? 0 : 0.5 + 2.0 * rng.u()); full(); if (cur < bc) { bc = cur; bs = seq; bch = ch; } if (ov == 0) break; } seq = bs; ch = bch; }
            bool ok = t == 0 ? anneal(20000, 2.0, 0.2, tEnd) : anneal(its, pT0, pT1, tEnd); if (cur < bCur) { bCur = cur; bSeq = seq; bCh = ch; } if (ok) { exportOrder(); E.R = R; if (R > 48) return true; if (E.schedEmit(out)) return true; }
            if (t && t % 3 == 0) its = min<ll>(its * 2, 3000000);
        }
        return false;
    }
};
