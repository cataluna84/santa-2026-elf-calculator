// Register repair : walk over value sets of the same cost (swap + shallow rebuild moves), each step followed by a short warm-started
// schedule anneal; energy = overflow measure of the schedule + LAM * (cost - cost0). Stops as soon as a 48-register schedule exists.
#pragma once
#include "walk.h"
#include "sched2.h"
struct Repair {
    Walker& w; Sched2 s; double tMove = 0, tSch = 0, tLoad = 0; ll steps = 0, acc = 0, prop = 0; double eBest = 1e18, e0 = 0; double LAM = 8, Thi = 3, Tlo = 0.3; int warmIts = 8000; double sT0 = 1.5, sT1 = 0.2;
    vector<pair<int, int>> der;   // slot -> operand slots of the current schedule
    explicit Repair(Walker& x) : w(x), s(x), der(MV, {-1, -1}) {}
    void remember() { auto& S = w.sc; for (int i = 0; i < s.n; i++) { int x = s.seq[i]; w.posv[S.slotOf[x]] = i; auto& d = s.der(x); der[S.slotOf[x]] = {S.slotOf[d.p], S.slotOf[d.q]}; } }
    bool warmInit() {
        w.schedBuild(); auto& S = w.sc; s.N = S.N; s.k = S.k; s.n = S.N - S.k; int N = s.N; s.ch.assign(N, -1); s.pos.assign(N, -1); s.isT.assign(N, 0); for (int i = 0; i < N; i++) s.isT[i] = w.isT[S.slotOf[i]];
        vector<int> o; for (int i = s.k; i < N; i++) o.push_back(i); sort(o.begin(), o.end(), [&](int a, int b) { return w.posv[S.slotOf[a]] < w.posv[S.slotOf[b]]; });
        vector<char> done(N, 0); for (int i = 0; i < s.k; i++) done[i] = 1; s.seq.clear();
        while (!o.empty()) { size_t k = 0; bool any = false;
            for (size_t q = 0; q < o.size(); q++) { int x = o[q]; auto& O = S.opts[x]; int pick = -1, nd = 0; bool keep = false; auto pr = der[S.slotOf[x]];
                for (int j = 0; j < (int)O.size() && !keep; j++) if (done[O[j].p] && done[O[j].q]) { if (S.slotOf[O[j].p] == pr.first && S.slotOf[O[j].q] == pr.second) { pick = j; keep = true; } else if (w.rng(++nd) == 0) pick = j; }
                if (pick >= 0) { s.ch[x] = pick; done[x] = 1; s.seq.push_back(x); any = true; } else o[k++] = x; }
            o.resize(k); if (!any) return false; }
        return true;
    }
    bool neutralSwap() {   // add one candidate value and remove another one, chosen uniformly among the values that became removable
        w.syncPairs(); if (w.pt.cand.empty() || !w.canAdd()) return false; u64 v = w.pt.cand[w.rng(w.pt.cand.size())]; if (v == 1 || v > w.L || w.look(v) >= 0) return false;
        w.enumerate(v); bool d = false; for (auto& r : w.rel) if (w.relDerives(r)) { d = true; break; } if (!d || w.rel.size() < 2) return false;
        w.ensureR(); int a = w.addFull(v); double pm = -1, um = 1e18; int t = w.sup[a];
        if (t >= 0) for (int y : {w.ta[t], w.tb[t], w.tc[t]}) if (y != a) pm = max(pm, w.posv[y]);
        for (int t2 : w.inc[a]) for (int y : {w.ta[t2], w.tb[t2], w.tc[t2]}) if (y != a && w.posv[y] > pm) um = min(um, w.posv[y]);
        w.posv[a] = um < 1e17 ? pm + (um - pm) * (0.2 + 0.6 * w.rng.u()) : pm + 0.5; w.rAdded(a);
        auto del = [&](int u) { if (!w.tryRemove(u)) { w.touchR(); return false; } w.recZeroed = false; w.commitRemove(u); w.recZeroed = true; w.rRemoved(u); return true; };
        w.ensureR(); int u = a; for (int g = 0; g < 8 && u == a && w.nM > 1; g++) u = w.pickM();
        if (u == a) { if (w.Mset[a >> 6] >> (a & 63) & 1) del(a); return false; }
        bool k = del(u); w.ensureR(); while (w.nM) { if (!del(w.pickM())) break; w.ensureR(); } return k;
    }
    bool emitIf(vector<Ins>& out) { s.exportOrder(); w.R = 48; return w.schedEmit(out); }
    // returns true and the program if a schedulable set of cost <= cost0 + allow was found
    bool run(vector<Ins>& out, double secs, double coldSecs = 1.0) {
        double t0 = clk(); if (s.run(out, coldSecs)) return true; s.restoreBest();
        int c0 = w.cost(); w.best = c0; w.gBest = 0; w.cap = 0; w.rbUpP = 0; w.pUpCur = 0; bool gm = w.gcMode; w.gcMode = false;
        remember(); double e = s.cur; e0 = eBest = e; vector<u64> snap = w.curSetOrdered(); auto dsnap = der; unordered_map<u64, double> pv; auto save = [&]() { pv.clear(); for (int i = 0; i < w.nal; i++) pv[w.av[i]] = w.posv[w.al[i]]; }; save();
        unordered_map<u64, pair<u64, u64>> dv; auto saveD = [&]() { dv.clear(); for (int i = 0; i < w.nal; i++) { int x = w.al[i]; auto d = der[x]; if (d.first >= 0 && w.alive[d.first] && w.alive[d.second]) dv[w.av[i]] = {w.val[d.first], w.val[d.second]}; } }; saveD();
        while (clk() - t0 < secs) {
            double T = Thi * pow(Tlo / Thi, (clk() - t0) / secs); steps++; int want = 1 + (int)w.rng(3), got = 0;
            double q0 = clk(); for (int g = 0; g < 4000 && got < want; g++) { prop++; if (g % 40 == 39) { ll a0 = w.stRbAcc; w.rebuildMove(); got += w.stRbAcc != a0; } else got += neutralSwap(); }
            double q1 = clk(); tMove += q1 - q0; bool ok = got > 0 && warmInit(); double e1 = 1e18;
            if (ok) { bool f = s.anneal(warmIts, sT0, sT1, 1e18); e1 = s.cur + LAM * (w.cost() - c0); if (f && emitIf(out)) { w.gcMode = gm; eBest = 0; return true; } }
            double q2 = clk(); tSch += q2 - q1;
            if (ok && (e1 <= e || w.rng.u() < exp((e - e1) / T))) { acc++; e = e1; eBest = min(eBest, e); remember(); snap = w.curSetOrdered(); save(); saveD(); }
            else { w.loadSet(snap); for (int i = 0; i < w.nal; i++) { int x = w.al[i]; auto it = pv.find(w.av[i]); if (it != pv.end()) w.posv[x] = it->second; der[x] = {-1, -1}; auto jt = dv.find(w.av[i]); if (jt != dv.end()) der[x] = {w.look(jt->second.first), w.look(jt->second.second)}; } }
            tLoad += clk() - q2;
        }
        w.gcMode = gm; return false;
    }
};
