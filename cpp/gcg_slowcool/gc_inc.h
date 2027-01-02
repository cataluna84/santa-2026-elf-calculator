// included inside struct GC (near-miss search): time plans, traces, shrinks, options
    // ---- sets the quick scheduler could not place are kept by size (raw) and repaired at the end (finish)
    double repSecs = 120; map<int, vector<vector<u64>>> raw; int rawMin = 1 << 30, repLen = 0, repTry = 0; double repT = 0, lastRaw = 0; ll nUnfit = 0;
    bool place(vector<Ins>& out, double secs, int tries) { Sched2 z(*this); return z.run(out, secs, tries); }
    void noteRaw(int c, const vector<u64>& S, int lim) {   // up to 4 sets per size, only sizes below the best valid length
        nUnfit++; rawMin = min(rawMin, c); if (c >= lim) return; auto& v = raw[c]; { auto q = S; sort(q.begin(), q.end()); for (auto o : v) { sort(o.begin(), o.end()); if (o == q) return; } } if (v.size() < 4) v.push_back(S); else v[rng(4)] = S; while (!raw.empty() && raw.rbegin()->first >= lim) raw.erase(prev(raw.end()));
        if (!ckpt.empty() && (c < lastRawC || clk() - lastRaw > 60)) { lastRaw = clk(); lastRawC = c; saveRaw(); } }
    int lastRawC = 1 << 30;
    void saveRaw() { string t = ckpt + ".raw.tmp", n = ckpt + ".raw"; FILE* f = fopen(t.c_str(), "w"); if (!f) return; for (auto& kv : raw) for (auto& S : kv.second) { fprintf(f, "%zu", S.size()); for (u64 v : S) fprintf(f, " %llu", v); fprintf(f, " END\n"); } fclose(f); remove(n.c_str()); rename(t.c_str(), n.c_str()); }
    void loadRaw() { ifstream f(ckpt + ".raw"); string l; while (getline(f, l)) { istringstream is(l); size_t n; if (!(is >> n) || n > 2000) return; vector<u64> S(n); for (auto& v : S) if (!(is >> v)) return; string e; if (!(is >> e) || e != "END") return; auto& q = raw[(int)n]; if (q.size() < 4) q.push_back(S); rawMin = min(rawMin, (int)n); } }
    // after the cooling: repair the unplaced sets, shortest first, until one fits; secs = budget for all of them
    void finish(double secs) {
        double t0 = clk(); int lim = min(best, shrBest), left = 0; for (auto& kv : raw) if (kv.first < lim) left += (int)kv.second.size();
        for (auto& kv : raw) { if (kv.first >= lim || repLen) break;
            for (auto& S : kv.second) { double rest = secs - (clk() - t0); if (rest < 0.5) return; if (!loadSet(S)) { left--; continue; } repTry++; vector<Ins> out; Repair r(*this); const int b0 = best; const auto s0 = bestSet; const int cp = cap; const double ru = rbUpP;
                bool fit = r.run(out, rest / max(1, left)); best = b0; bestSet = s0; cap = cp; rbUpP = ru;   // the repair walk uses these fields itself
                if (fit && (int)out.size() < lim && validateProg(P, out) == (int)out.size()) { repLen = (int)out.size(); best = repLen; bestProg = out; bestSet = curSetOrdered(); break; } left--; } }
        repT = clk() - t0;
    }
    // --finish: no cooling; the saved state, its shrinks and the saved sets go straight to the end step. Files are kept.
    bool finishFromCk(double& el) {
        best = cost(); bestSet = curSetOrdered(); startLen = best; el = loadCk(); if (!resumed) return false; loadShr(); loadRaw(); string keep = ckpt; ckpt.clear(); gcMode = false;
        double t0 = clk(); for (int i = 0; i < 400 && clk() - t0 < 10; i++) shrinkCopy(); ckpt = keep; endCycle(); return true; }
    void endCycle() {   // prune the spares, keep the best schedulable set
        gcMode = false; pruneAll(-1); ends.push_back(cost()); cyc++;
        int c = cost(); if (c < best) { vector<Ins> out; if (place(out, 1.0, 1 << 30)) { best = (int)out.size(); bestProg = out; bestSet = curSetOrdered(); } else { stUnsched++; noteRaw(c, curSetOrdered(), min(best, shrBest)); } }
        else if (c == best) bestSet = curSetOrdered();
    }
    // ---- time plans over one start (option plan): 1 = successive halving over seeds with reheating, 2 = cool + chain of reheats with selection
    double gHot = 1, gNow = 1; int gPriv = 1; ll nGate = 0;
    // L2: best of many greedy shrinks of a copy while s < shrS; end state and best shrink are reported separately
    double shrShare = 0, shrS = 1, shrT = 0; int shrBest = 1 << 30; vector<Ins> shrProg; vector<u64> shrSet; ll nShr = 0;
    // the best shrink is kept next to the checkpoint, so a killed run does not lose it
    void saveShr() { if (ckpt.empty()) return; string t = ckpt + ".best.tmp", n = ckpt + ".best"; FILE* f = fopen(t.c_str(), "w"); if (!f) return; fprintf(f, "%zu", shrSet.size()); for (u64 v : shrSet) fprintf(f, " %llu", v); fprintf(f, " END\n"); fclose(f); remove(n.c_str()); rename(t.c_str(), n.c_str()); }
    void loadShr() {
        ifstream f(ckpt + ".best"); size_t n; if (!(f >> n) || n > 2000) return; vector<u64> S(n); for (auto& v : S) if (!(f >> v)) return; string e; if (!(f >> e) || e != "END") return;
        if (!qz) qz = new GC(P, jobSeed * 31 + 5); vector<Ins> out; if (qz->loadSet(S) && qz->place(out, 5.0, 1 << 30)) { shrBest = (int)out.size(); shrProg = out; shrSet = S; }
    }
    void shrinkCopy() {
        double t = clk(); if (!qz) { qz = new GC(P, jobSeed * 31 + 5); } nShr++;
        if (qz->loadSet(curSetOrdered())) { qz->pruneAll(-1); int c = qz->cost(); if (c < shrBest) { vector<Ins> out; if (qz->place(out, 0.1, 3)) { shrBest = (int)out.size(); shrProg = out; shrSet = qz->curSetOrdered(); saveShr(); } else noteRaw(c, qz->curSetOrdered(), min(best, shrBest)); } }
        shrT += clk() - t;
    }
    double pRbL = 0;   // rebuild probability carried over between cooling loops (short slices of replica exchange)
    double schP = 1; int wSel = 0; int endBest = 0; int plan = 0, shN = 4; double rhS = 2, chFirst = 0.5, chLen = 0.125;
    void runPlan(double secs) {
        best = cost(); bestSet = curSetOrdered(); startLen = best; vector<u64> S0 = bestSet;
        if (plan == 1) {
            int stages = 1; for (int n = shN; n > 1; n /= 2) stages++;
            vector<pair<int, vector<u64>>> pop(shN, {startLen, S0});
            for (int st = 0, n = shN; st < stages; st++, n = max(1, n / 2)) {
                double T = secs / stages / n;
                for (int i = 0; i < n; i++) { loadSet(pop[i].second); coolLoop(clk(), T, st ? rhS : shi, slo); endCycle(); if (cost() <= pop[i].first || st == 0) pop[i] = {cost(), curSetOrdered()}; }
                stable_sort(pop.begin(), pop.begin() + n, [](auto& x, auto& y) { return x.first < y.first; });
            }
        } else if (plan == 4) {
            for (int i = 0; i < shN; i++) { loadSet(S0); coolLoop(clk(), secs / shN, shi, slo); endCycle(); }
        } else {
            coolLoop(clk(), secs * chFirst, shi, slo); endCycle(); int cc = cost(); vector<u64> C = curSetOrdered(); int k = max(1, (int)lround((1 - chFirst) / chLen));
            for (int i = 0; i < k; i++) { loadSet(C); coolLoop(clk(), secs * (1 - chFirst) / k, rhS, slo); endCycle(); if (cost() <= cc) { cc = cost(); C = curSetOrdered(); } }
        }
    }
    // plan 3: replica exchange. ptN walkers at fixed s (geometric slo..shi); slices of ptSl seconds; neighbours swap s with min(1, (s_hi/s_lo)^(N_hi - N_lo)) inverted
    int ptN = 8; double ptSl = 0.05; ll nSw = 0, nSwT = 0;
    void runPT(double secs, const Cfg& C, u64 seed) {
        double t0 = clk(); best = cost(); bestSet = curSetOrdered(); startLen = best; vector<GC*> r; vector<double> sv(ptN); vector<int> at(ptN);
        for (int i = 0; i < ptN; i++) { GC* w = new GC(P, seed * 104729 + 31 * i + 7); w->shi = shi; w->slo = slo; w->rbShare = rbShare; w->evMode = evMode; w->cap = cap; w->rbUpP = rbUpP; w->setCfg(C); w->loadSet(bestSet); w->best = best; w->startLen = best; r.push_back(w); sv[i] = slo * pow(shi / slo, (double)i / (ptN - 1)); at[i] = i; }
        int sl = 0; double lastQ = t0;
        while (clk() - t0 < secs) {
            for (int i = 0; i < ptN; i++) { if (clk() - t0 >= secs) break; r[at[i]]->coolLoop(clk(), ptSl, sv[i], sv[i]); }
            for (int i = (sl++ & 1); i + 1 < ptN; i += 2) { double d = (log(sv[i + 1]) - log(sv[i])) * (r[at[i]]->cost() - r[at[i + 1]]->cost()); nSwT++; if (d >= 0 || rng.u() < exp(d)) { swap(at[i], at[i + 1]); nSw++; } }
            if (clk() - lastQ > max(0.5, secs * 0.002)) { for (int i = 0; i < max(1, ptN / 3); i++) { GC* w = r[at[i]]; if (w->cost() > best + 3) continue; loadSet(w->curSetOrdered()); pruneAll(-1); int c = cost(); if (c < best) endCycle(); } lastQ = clk(); }
        }
        for (int i = 0; i < ptN; i++) { GC* w = r[at[i]]; loadSet(w->curSetOrdered()); endCycle(); nAdd += w->nAdd; nRem += w->nRem; nTry += w->nTry; nRb += w->nRb; delete w; }
        printf("  PT swaps %.2f\n", (double)nSw / max(1ll, nSwT));
    }
    void runGC(double secs) {
        if (plan) { runPlan(secs); return; }
        double t0 = clk(); best = cost(); bestSet = curSetOrdered(); startLen = best;
        while (clk() - t0 < secs) {
            if ((!ckpt.empty() || detAdds) && cyc > 0) break;
            double c0 = clk(); double T = min(cycT, secs - (c0 - t0)); if (T < 0.3 * cycT && cyc > 0) break;
            if (keepBest && cost() != best) loadSet(bestSet);
            if (!ckpt.empty()) { c0 -= loadCk(); T = cycT; if (resumed) { loadShr(); loadRaw(); } else { remove((ckpt + ".best").c_str()); remove((ckpt + ".raw").c_str()); } lastCk = clk(); }
            coolLoop(c0, T, shi, slo); endCycle();
        }
    }
    // ---- trace (diagnostics): quenched cost, live size, useful adds along the schedule
    GC* qz = nullptr; string trPath; double lastTr = -1; ll tAdd = 0, tUse = 0, tRm = 0, tSelf = 0; int lastAdded = -1;
    void trace(double fr, double s) {
        if (trPath.empty() || fr - lastTr < 0.02) return; lastTr = fr; if (!qz) qz = new GC(P, 12345);
        qz->loadSet(curSetOrdered()); qz->pruneAll(-1);
        static mutex tm_; lock_guard<mutex> g(tm_); FILE* f = fopen(trPath.c_str(), "a"); fprintf(f, "%s %d %.4f %.4f %d %d %zu %zu %lld %lld %lld %lld %lld %lld\n", P.id.c_str(), startLen, fr, s, cost(), qz->cost(), pt.cand.size(), (size_t)nM, nAdd - tAdd, nUse - tUse, nRem - tRm, nSelf - tSelf, nRb, (ll)jobSeed); fclose(f);
        tAdd = nAdd; tUse = nUse; tRm = nRem; tSelf = nSelf;
    }
    ll nUse = 0, nSelf = 0; u64 jobSeed = 0;
    // ---- options of one configuration (--cfg file: "name key=value ...")
    void setCfg(const Cfg& c) {
        shi = c.get("shi", shi); slo = c.get("slo", slo); rbShare = c.get("rb", rbShare); schP = c.get("pw", 1); wSel = (int)c.get("wsel", 0);
        gHot = c.get("g", 1); gPriv = (int)c.get("gpriv", 1); shrShare = c.get("shr", 0); shrS = c.get("shrs", 1);
        plan = (int)c.get("plan", 0); shN = (int)c.get("n", 4); rhS = c.get("rhs", 2); chFirst = c.get("cf", 0.5); chLen = c.get("cl", 0.125); ptN = (int)c.get("n", 8); ptSl = c.get("sl", 0.05);
        oDeep = (int)c.get("deep", 0); oDeepMin = (int)c.get("dmin", 3); oRmCap = (int)c.get("rmcap", oDeep ? 9 : 6); oM = (int)c.get("M", 48); oT3 = (int)c.get("t3", 0); oNA = (int)c.get("na", 16); oPref = (int)c.get("pref", 0); oH = (int)c.get("h", 0); oR1 = (int)c.get("r1", 1); oNeu = c.get("dneu", 1); oDup = c.get("dup", 1); sDeep = c.get("sd", 1e9); oDp = c.get("dp", 1);
    }
    void extra() {
        printf("  REP unfit %lld min %d tried %d -> %d in %.1f s\n", nUnfit, rawMin < (1 << 30) ? rawMin : 0, repTry, repLen, repT);
        if (shrShare > 0) printf("  SHR n %lld end %d shrink %d\n", nShr, endBest, shrBest);
        if (gHot < 1) printf("  GATE %lld\n", nGate);
#ifdef PROF
#endif
        if (oDeep) { printf("  RB heavy %lld deep %lld near %lld | kind hit/acc/gain", stHeavy, dEval, dNl); for (int k = 1; k < 8; k++) printf(" %d:%lld/%lld/%lld", k, dHit[k], dAcc[k], dGain[k]); printf("\n"); }
    }
