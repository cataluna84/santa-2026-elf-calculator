// Grand-canonical annealing over value sets: spares are real particles with fugacity; adds and removals obey
// (approximate) detailed balance; the mean number of spares s(t) is cooled geometrically in cycles.
// usage: gc --jobs jobs.txt --best best.csv --secs 300 --threads 12 --shi 12 --slo 0.1 --cyc 30 [--rb frac] [--keep cur|best]
#include "walk.h"
#include "repair.h"
#ifdef WITH_GPU
#include "gpu.h"
#endif
static map<string, Puzzle> loadPuzzles(const string& path) {
    ifstream f(path); string line; map<string, Puzzle> out; getline(f, line);
    while (getline(f, line)) { if (line.empty()) continue;
        size_t c1 = line.find(','); string id = line.substr(0, c1);
        size_t a1 = line.find('[', c1), b1 = line.find(']', a1), a2 = line.find('[', b1), b2 = line.find(']', a2);
        Puzzle p; p.id = id; p.start = parseList(line.substr(a1, b1 - a1 + 1)); p.targets = parseList(line.substr(a2, b2 - a2 + 1));
        size_t c3 = line.find(',', b2), c4 = line.find(',', c3 + 1); p.L = stoull(line.substr(c3 + 1, c4 - c3 - 1)); out[id] = p; }
    return out;
}
struct Job { string id; double secs; u64 seed; vector<Ins> prog; int cfg = 0; };
struct Cfg { string name = "-"; map<string, double> kv; double get(const string& k, double d) const { auto it = kv.find(k); return it == kv.end() ? d : it->second; } };
struct GC : Walker {
    double shi = 12, slo = 0.1, cycT = 30, rbShare = 0; bool keepBest = true;
    double deepEvery = 0.03; bool gcm = true; bool chk = getenv("GC_CHECK") != nullptr; ll nChk = 0, nMiss = 0; ll nDeep = 0, nAdd = 0, nRem = 0, nTry = 0, nRb = 0; int cyc = 0; vector<int> ends;
    GC(const Puzzle& p, u64 s) : Walker(p, s) {} ~GC() { delete qz; }
    // ---- event-driven removal: the matrix gives the exact set of removable values, so every removal event succeeds
    bool evMode = true; ll nBad = 0;
    void evRemove() { PFS(17, "evRemove");
        int u = pickM(); nTry++;
        if (!tryRemove(u)) { nBad++; touchR(); return; }      // cannot happen (counted in the output as miss)
        recZeroed = false; commitRemove(u); recZeroed = true; rRemoved(u); nRem++;
    }
    bool addOne() { PFS(18, "addOne");
        syncPairs(); if (pt.cand.empty() || !canAdd()) return false;
        u64 w = pt.cand[rng(pt.cand.size())]; if (wSel) { for (int q = 0; q < abs(wSel); q++) { u64 w2 = pt.cand[rng(pt.cand.size())]; bool more = pt.count(w2) > pt.count(w); if (wSel > 0 ? more : w2 > w) w = w2; } } if (w > L || look(w) >= 0) return false;
        enumerate(w); bool der = w == 1; for (auto& r : rel) if (relDerives(r)) { der = true; break; }
        if (!der || rel.size() < 2) return false;
        if (gNow < 1 && w >> 14 && !(w >> 28) && (!gPriv || rel.size() == 2) && rng.u() >= gNow) { nGate++; return false; }   // L1: 15-28 bit (single-user) helpers are rarer while hot
        int s = addFull(w);
        double pm = -1, um = 1e18; int t = sup[s];
        if (t >= 0) { int m3[3] = {ta[t], tb[t], tc[t]}; for (int y : m3) if (y != s) pm = max(pm, posv[y]); }
        for (int t2 : inc[s]) { int n3[3] = {ta[t2], tb[t2], tc[t2]}; for (int y : n3) if (y != s && posv[y] > pm) um = min(um, posv[y]); }
        posv[s] = um < 1e17 ? pm + (um - pm) * (0.2 + 0.6 * rng.u()) : pm + 0.5;
        nAdd++; rAdded(s); return true;
    }
    void remOne() {
        int u = al[rng(nal)]; if (!removable(u) || u == one) return; nTry++;
        if (tryRemove(u)) { commitRemove(u); zeroed.clear(); rRemoved(u); nRem++; }
    }
    string ckpt; double lastCk = 0; bool resumed = false;   // production: state saved every minute, so pauses and reboots lose little
    void saveCk(double el) { FILE* f = fopen((ckpt + ".tmp").c_str(), "w"); if (!f) return; auto S = curSetOrdered(); fprintf(f, "%.1f %zu", el, S.size()); for (u64 v : S) fprintf(f, " %llu", v); fprintf(f, " END\n"); fclose(f); remove(ckpt.c_str()); rename((ckpt + ".tmp").c_str(), ckpt.c_str()); }
    double loadCk() { ifstream f(ckpt); double el; size_t n; if (!(f >> el >> n) || n > 2000) return 0; vector<u64> S(n); for (auto& v : S) if (!(f >> v)) return 0; string e; if (!(f >> e) || e != "END") return 0; vector<u64> old = curSetOrdered(); if (!loadSet(S)) { loadSet(old); return 0; } resumed = true; return el; }
    // one cooling from s = hi to lo within T seconds (started at clock value c0)
    void coolLoop(double c0, double T, double hi, double lo) {
        double shrT0 = clk(), shrU0 = shrT; double s = hi; double lastDeep = c0; gcMode = gcm; bool did = false;
        // rebuild moves get rbShare of the time: each event is followed by one with probability pRb, tuned from the measured costs
        u64 tc0 = __rdtsc(); double tEv = 0, tRb = 0, pRb = pRbL > 0 ? pRbL : min(1.0, rbShare); const ll nRb0 = nRb; u64 tl = tc0;
        ll det = detAdds; ll a0 = nAdd; double rbDue = 0; ll evs = 0;
        for (ll it = 0;; it++) {
            if ((it & 31) == 0 || did) { double fr; double tn = 0;
                if (det) { fr = (double)(nAdd - a0) / det; if (fr >= 1) break; }
                else { tn = clk(); fr = (tn - c0) / T; if (fr >= 1) break; }
                did = false; s = hi * pow(lo / hi, schP == 1 ? fr : pow(fr, schP)); sNow = s; gcUp = min(0.5, s / max((size_t)50, pt.cand.size())); trace(fr, s);
                gNow = gHot >= 1 || s <= 0.5 ? 1 : s >= 1 ? gHot : gHot + (1 - gHot) * (1 - s) * 2;
                if (shrShare > 0) { if (s >= shrS) shrT0 = tn; else if (shrT - shrU0 < shrShare * (tn - shrT0)) { shrinkCopy(); tl = __rdtsc(); } }
                if (!ckpt.empty() && tn - lastCk > 60) { lastCk = tn; saveCk(tn - c0); }
                if (gpu && tn - lastDeep > deepEvery) { int r = deepMove(rng.u() < multiP); lastDeep = r < 0 ? tn - deepEvery + 0.003 : clk(); if (r >= 0) { nDeep++; did = true; tl = __rdtsc(); } }
                if (!det && rbShare > 0 && rbShare < 1 && nRb - nRb0 > 20 && tEv > 0) { double ce = tEv / max<ll>(1, evs), cr = tRb / (nRb - nRb0); pRb = min(1.0, rbShare / (1 - rbShare) * ce / cr * (tRb < rbShare / (1 - rbShare) * tEv ? 1.25 : 0.8)); } }
            if (chk && it % 997 == 5) selfCheck();
            // rates: add s per unit time, one removal per removable value and unit time
            if (evMode) { ensureR(); double tot = s + nM; if (!nM || rng.u() * tot < s) addOne(); else evRemove(); }
            else { double tot = s + nal; if (rng.u() * tot < s) addOne(); else remOne(); }
            evs++;
            if (det) { rbDue = (double)(nAdd - a0) * detRb; if (nRb < rbDue) { rebuildMove(); nRb++; } continue; }
            if (rbShare > 0 && rng.u() < pRb) { u64 t1 = __rdtsc(); tEv += (double)(t1 - tl); rebuildMove(); nRb++; tl = __rdtsc(); tRb += (double)(tl - t1); }
        }
        if (det) { double t = nowSec() - c0; printf("DET %s %.3f s, %.0f adds/s\n", P.id.c_str(), t, (nAdd - a0) / t); }
        pRbL = pRb;
    }
#include "gc_inc.h"
    ll detAdds = getenv("GC_DET") ? atoll(getenv("GC_DET")) : 0; double detRb = getenv("GC_DETRB") ? atof(getenv("GC_DETRB")) : 0.18;   // test mode: schedule by number of adds
    // GC_CHECK=1: compares the incremental structures with their definition
    bool bruteRem(int u) {   // closure of the starts over values (no triples used) covers V \ u ?
        set<u64> have(P.start.begin(), P.start.end()); bool hasOne = look(1) >= 0 && look(1) != u; if (hasOne) have.insert(1);
        for (bool ch = true; ch;) { ch = false; for (int i = 0; i < nal; i++) if (al[i] != u && !have.count(av[i])) { bool ok = false; for (u64 h : have) { invOps(av[i], h, L, [&](u64 w, int) { if (have.count(w)) ok = true; }); if (ok) break; } if (ok) { have.insert(av[i]); ch = true; } } }
        for (int i = 0; i < nal; i++) if (al[i] != u && !have.count(av[i])) return false;
        return true;
    }
    void selfCheck() {
        ensureR(); vector<int> bad; nChk++;
        if (!closureFull()) { nMiss++; fprintf(stderr, "%s CHECK: closure broken\n", P.id.c_str()); }
        for (int i = 0; i < nal; i++) { int u = al[i]; bool m = Mset[u >> 6] >> (u & 63) & 1, r = removable(u) && u != one && tryRemove(u); ns.clear(); if (m != r) { nMiss++; bool bf = bruteRem(u); fprintf(stderr, "%s CHECK: removable set differs for %llu: matrix %d tryRemove %d brute force %d\n", P.id.c_str(), val[u], (int)m, (int)r, (int)bf); } }
        syncPairs(); map<u64, int> mp; for (int i = 0; i < nal; i++) for (int j = i; j < nal; j++) fwdOps(av[i], av[j], L, [&](u64 r) { mp[r]++; });
        set<u64> c1, c2(pt.cand.begin(), pt.cand.end()); for (auto& pr : mp) { if (pr.second >= 2) c1.insert(pr.first); if ((int)pt.count(pr.first) != pr.second) { nMiss++; fprintf(stderr, "%s CHECK: count of %llu: %u %d\n", P.id.c_str(), pr.first, pt.count(pr.first), pr.second); break; } }
        if (c1 != c2 || c2.size() != pt.cand.size() || pt.live != mp.size()) { nMiss++; fprintf(stderr, "%s CHECK: candidates differ %zu %zu live %zu %zu\n", P.id.c_str(), c1.size(), pt.cand.size(), pt.live, mp.size()); }
for (int i = 0; i < nal; i++) if ((i && av[i] <= av[i - 1]) || val[al[i]] != av[i] || ah[i] != av[i] * HC || look(av[i]) != al[i] || !flt1(vf, VW, ah[i])) { nMiss++; fprintf(stderr, "CHECK: member list\n"); break; }
    }
};
int main(int argc, char** argv) {
    double repS = 120; bool fin = false;
    string cfP, trP, ckd, mod, jobPath, bestPath = "best.csv", outPath, puzPath = "puzzles.csv"; int refLen = 0; bool gcmF = true; int ev = 1; double sp2 = 0.25, mp = 0.3, secs = 300, shi = 12, slo = 0.1, cyc = 30, rb = 0; int threads = 12; bool keep = true; int maxJ = 1 << 30;
    for (int i = 1; i < argc; i++) { string a = argv[i]; auto nx = [&]() { return string(argv[++i]); };
        if (a == "--jobs") jobPath = nx(); else if (a == "--best") bestPath = nx(); else if (a == "--secs") secs = stod(nx()); else if (a == "--threads") threads = stoi(nx());
        else if (a == "--shi") shi = stod(nx()); else if (a == "--slo") slo = stod(nx()); else if (a == "--cyc") cyc = stod(nx()); else if (a == "--rb") rb = stod(nx()); else if (a == "--trace") trP = nx(); else if (a == "--cpu") gCpuClk = stoi(nx()); else if (a == "--cfg") cfP = nx(); else if (a == "--repair") repS = stod(nx()); else if (a == "--finish") fin = stoi(nx()); else if (a == "--gpu") mod = nx(); else if (a == "--split2p") sp2 = stod(nx()); else if (a == "--multip") mp = stod(nx()); else if (a == "--old") gcmF = false; else if (a == "--ckdir") ckd = nx(); else if (a == "--ev") ev = stoi(nx());
        else if (a == "--keep") keep = nx() == "best"; else if (a == "--max") maxJ = stoi(nx()); else if (a == "--puzzles") puzPath = nx(); else if (a == "--ref") refLen = stoi(nx()); else if (a == "--out") outPath = nx(); }
    auto P = loadPuzzles(puzPath); map<string, int> bl;
    { ifstream f(bestPath); string l; getline(f, l); while (getline(f, l)) { int n = 0; size_t p = 0; while ((p = l.find("[\"\"", p)) != string::npos) { n++; p += 3; } bl[l.substr(0, l.find(','))] = n; } }
    vector<Job> jobs; { ifstream f(jobPath); string tag; while (f >> tag) { if (tag != "J") break; Job j; int n; f >> j.id >> j.secs >> j.seed >> n; j.prog.resize(n); for (auto& x : j.prog) { string op; f >> op >> x.a >> x.b >> x.d; x.op = op[0]; } jobs.push_back(j); } }
    if ((int)jobs.size() > maxJ) jobs.resize(maxJ);
    vector<Cfg> cfgs; if (!cfP.empty()) { ifstream f(cfP); string l; while (getline(f, l)) { if (l.empty() || l[0] == '#') continue; stringstream ss(l); Cfg c; ss >> c.name; string t; while (ss >> t) { size_t e = t.find('='); c.kv[t.substr(0, e)] = stod(t.substr(e + 1)); } cfgs.push_back(c); }
        vector<Job> j2; for (auto& j : jobs) for (size_t c = 0; c < cfgs.size(); c++) { Job q = j; q.cfg = (int)c; j2.push_back(q); } jobs = j2; }
    else cfgs.push_back(Cfg());
    tscHz();
    GpuIface* gpuP = nullptr; mutex gm;
#ifdef WITH_GPU
    if (!mod.empty()) gpuP = new GpuOracle(mod);
#endif
    atomic<int> next(0); mutex m; double ex0 = 0, ex1 = 0; int ret = 0, beat = 0, cnt = 0; FILE* fo = outPath.empty() ? nullptr : fopen(outPath.c_str(), "a");
    auto work = [&]() {
#ifdef WITH_GPU
        if (gpuP) ((GpuOracle*)gpuP)->bindThread();
#endif
        for (;;) { int ji = next++; if (ji >= (int)jobs.size()) break; Job& J = jobs[ji]; const Puzzle& p = P[J.id];
        GC* w = new GC(p, J.seed * 7919 + 13); w->shi = shi; w->slo = slo; w->cycT = cyc * cfgs[J.cfg].get("tmul", 1); w->rbShare = rb; w->gpu = gpuP; w->gpuMtx = &gm; w->reuseRm = false; w->split2P = sp2; w->multiP = mp; w->gcm = gcmF; w->evMode = ev; w->keepBest = keep;
        const Cfg& C = cfgs[J.cfg]; w->setCfg(C); w->jobSeed = J.seed; w->trPath = trP.empty() ? trP : trP + "." + C.name;
        vector<u64> R(48, 0), S; for (size_t i = 0; i < p.start.size(); i++) R[i] = p.start[i];
        for (auto& I : J.prog) { u64 x = R[I.a], y = R[I.b]; R[I.d] = I.op == '+' ? x + y : I.op == '-' ? x - y : I.op == '*' ? x * y : x / y; S.push_back(R[I.d]); }
        if (!w->loadSet(S)) { printf("bad %s\n", J.id.c_str()); delete w; continue; }
        if (!ckd.empty()) w->ckpt = ckd + "/" + J.id + "_" + to_string(J.seed) + ".ck"; w->best = w->cost(); w->cap = 3; w->rbUpP = 0.1; w->repSecs = repS; if (fin) { double el = 0; if (!w->finishFromCk(el)) { printf("no checkpoint %s %llu\n", J.id.c_str(), J.seed); delete w; continue; } printf("  FIN %s from a state at %.0f s\n", J.id.c_str(), el); } else if (w->plan == 3) w->runPT(secs * C.get("tmul", 1), C, J.seed); else w->runGC(secs * C.get("tmul", 1));
        w->endBest = w->best; w->finish(repS); if (w->best < w->startLen && validateProg(p, w->bestProg) != w->best) { printf("INCONSISTENT %s %d\n", J.id.c_str(), w->best); w->best = w->startLen; w->bestProg.clear(); } if (w->shrBest < w->best) { w->best = w->shrBest; w->bestProg = w->shrProg; }
        vector<Ins> endProg = w->bestProg; if (endProg.empty() && !w->schedule(endProg, 6, 250000) && !w->schedule(endProg, 30, 1000000)) endProg.clear();
        lock_guard<mutex> g(m); int b = refLen ? refLen : bl[J.id]; if (b <= 0) b = 1; cnt++; ex0 += 100.0 * ((int)J.prog.size() - b) / b; ex1 += 100.0 * (w->best - b) / b; ret += w->best <= b; beat += w->best < b;
        if (!cfP.empty()) printf("CFG %s %llu ", C.name.c_str(), J.seed); printf("%s start %zu end %d best %d | cyc %d ends", J.id.c_str(), J.prog.size(), w->best, b, w->cyc); for (size_t i = 0; i < w->ends.size() && i < 14; i++) printf(" %d", w->ends[i]);
        printf(" | add %lld rem %lld try %lld rb %lld uns %lld cand %zu deep %lld acc %lld chk %lld miss %lld\n", w->nAdd, w->nRem, w->nTry, w->nRb, w->stUnsched, w->pt.cand.size(), w->nDeep, w->stDeepAcc, w->nChk, w->nMiss + w->nBad);
        if (getenv("GC_STAT")) printf("   heavy %lld rbacc %lld hits %lld fp %lld offers %lld full %lld rest %lld sweeps %lld tri %d\n", w->stHeavy, w->stRbAcc, w->stHits, w->stFP, w->stOffer, w->stFull, w->stRest, w->stSweep, w->nTri);
        if (getenv("GC_STAT") && gpuP) printf("   deep n %lld multi %lld seq %lld busy %lld acc %lld gain %lld plat %lld | s: gpu %.1f pick %.1f K %.1f rec %.1f eval %.1f seq %.1f cpu %.1f\n", w->stDeep, w->stMulti, w->stSeq, w->stBusy, w->stDeepAcc, w->stDeepGain, w->stDeepPlat, w->gpuMsTot / 1000, w->tPick, w->tKc, w->tRec, w->tEval, w->tSeq, w->deepCpuTime);
        w->extra(); fflush(stdout);
        if (fo && endProg.empty()) { auto S = w->curSetOrdered(); fprintf(fo, "V %s %d", J.id.c_str(), (int)S.size()); for (u64 v : S) fprintf(fo, " %llu", (unsigned long long)v); fprintf(fo, "\n"); fflush(fo); }
        if (fo && !endProg.empty()) { fprintf(fo, "R %s %d %d\n", J.id.c_str(), (int)J.prog.size(), (int)endProg.size()); for (auto& I : endProg) fprintf(fo, "%c %d %d %d\n", I.op, I.a, I.b, I.d); fflush(fo); }
        if (!w->ckpt.empty() && !fin) { remove(w->ckpt.c_str()); remove((w->ckpt + ".best").c_str()); remove((w->ckpt + ".raw").c_str()); }
#ifdef PROF
        { double tot = secs * 4.3e9; for (int i = 0; i < 32; i++) if (pfNm[i]) { printf("   %-12s n %10llu  avg %9.0f cyc  share %5.1f%%\n", pfNm[i], pfN[i], pfN[i] ? (double)pfT[i] / pfN[i] : 0.0, 100.0 * pfT[i] / tot); pfT[i] = pfN[i] = 0; } }
#endif
        delete w; } };
    vector<thread> th; for (int i = 0; i < threads; i++) th.emplace_back(work); for (auto& t : th) t.join();
    printf("TOTAL n %d start +%.2f%% end +%.2f%% returned %d beat %d\n", cnt, ex0 / cnt, ex1 / cnt, ret, beat);
}
