#pragma once
// Program = set of values. Relations a+b=c and a*b=c are stored per node as derivation pairs;
// a set is feasible iff forward chaining from the starts reaches every value.
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <functional>
#include <utility>
#include <vector>

namespace relwalk {
using u64 = uint64_t;
__extension__ using u128 = unsigned __int128;
constexpr int MAXN = 512;
constexpr int HB = 12;
constexpr int CB = 20;

struct Rng {
    u64 s;
    explicit Rng(u64 x) : s(x * 0x9e3779b97f4a7c15ULL + 0x1234567ULL) {}
    u64 next() { s += 0x9e3779b97f4a7c15ULL; u64 z = s; z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL; z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL; return z ^ (z >> 31); }
    int below(int n) { return static_cast<int>(((next() >> 32) * static_cast<u64>(n)) >> 32); }
    double u() { return static_cast<double>(next() >> 11) * 0x1.0p-53; }
};

struct Config {
    int window = 2;        // max temporary excess over the walker's own best
    double p_hub = 0.04;
    double p_keep = 0.05;  // keep a hub insertion that removed nothing
    double p_two = 0.10;
    int umax = 10;
    int tabu = 60;
    double kappa = 0;      // target number of surplus values; drives the plain insertion rate
    int pick = 6;          // insertion tournament size
};

struct Stats { u64 it = 0, swaps = 0, frees = 0, hubs = 0, hubwins = 0, twos = 0, kept = 0; };

class Walker {
public:
    u64 L = 0;
    int nstart = 0;
    int nn = 0;  // alive nodes including starts
    u64 val[MAXN]{};
    double inv[MAXN]{};
    bool fixed[MAXN]{};
    int16_t ord[MAXN]{}, pos[MAXN]{};
    int16_t par[MAXN][2]{};
    std::vector<std::pair<int16_t, int16_t>> der[MAXN];
    std::vector<int16_t> freeSlots;
    std::vector<uint8_t> cnt;
    u64 hkey[1 << HB]{};
    int16_t hslot[1 << HB]{};
    u64 tabuKey[1024]{};
    u64 tabuUntil[1024]{};
    Rng rng;
    Config cfg;
    Stats st;
    int best = 1 << 30;

    explicit Walker(u64 seed) : cnt(size_t{1} << CB, 0), rng(seed) {}
    int size() const { return nn - nstart; }

    // values must be listed in a derivation order, starts first
    bool init(const std::vector<u64>& starts, const std::vector<u64>& targets, const std::vector<u64>& values, u64 limit) {
        L = limit;
        for (int i = MAXN - 1; i >= 0; --i) freeSlots.push_back(static_cast<int16_t>(i));
        for (u64 v : starts) if (look(v) < 0) { const int s = addNode(v); fixed[s] = true; par[s][0] = par[s][1] = -1; append(s); }
        nstart = nn;
        for (u64 v : values) {
            if (look(v) >= 0) continue;
            if (nn >= MAXN - 8) return false;
            const int s = addNode(v);
            fixed[s] = std::find(targets.begin(), targets.end(), v) != targets.end();
            append(s);
        }
        std::memset(known, 0, sizeof known);
        for (int i = 0; i < nstart; ++i) known[ord[i]] = 1;
        for (int i = nstart; i < nn; ++i) { int16_t p, q; if (!derive(ord[i], p, q)) return false; par[ord[i]][0] = p; par[ord[i]][1] = q; known[ord[i]] = 1; }
        for (u64 t : targets) if (look(t) < 0) return false;
        best = size();
        return true;
    }

    // Independent feasibility audit from the raw values alone.
    bool audit() const {
        for (int i = nstart; i < nn; ++i) {
            const int s = ord[i];
            if (pos[s] != i) return false;
            const int p = par[s][0], q = par[s][1];
            if (p == -2) { if (val[s] != 1) return false; continue; }
            if (p < 0 || q < 0 || pos[p] >= i || pos[q] >= i) return false;
            const u64 a = std::max(val[p], val[q]), b = std::min(val[p], val[q]);
            const u64 v = val[s];
            if (!(static_cast<u128>(a) + b == v || a - b == v || static_cast<u128>(a) * b == v || (a % b == 0 && a / b == v))) return false;
        }
        return true;
    }

    void step() {
        ++st.it;
        if (nn == nstart) return;
        if (cfg.kappa > 0 && rng.u() * nn < cfg.kappa) { insertPlain(); return; }
        const double r = rng.u();
        if (r < cfg.p_hub) { hubMove(); return; }
        int16_t xs[2];
        int m = 1;
        const int x = randInner();
        if (x < 0) return;
        xs[0] = static_cast<int16_t>(x);
        if (r < cfg.p_hub + cfg.p_two) {
            int y = -1;
            // neighbour: a parent or a relation partner, so both removals touch the same cone
            if (rng.below(2) == 0) y = par[x][rng.below(2)];
            if (y < nstart || y < 0 || fixed[y] || y == x) { if (!der[x].empty()) { const auto& d = der[x][static_cast<size_t>(rng.below(static_cast<int>(der[x].size())))]; y = rng.below(2) ? d.first : d.second; } }
            if (y >= 0 && y != x && !fixed[y]) { xs[1] = static_cast<int16_t>(y); m = 2; }
        }
        closure(xs, m);
        if (nu == 0) { commitRemove(xs, m); st.frees += static_cast<u64>(m); return; }
        if (nu > cfg.umax) return;
        repair(xs, m);
    }

    // Recount every index from scratch; used by tests.
    bool consistent() const {
        std::vector<uint8_t> c2(cnt.size(), 0);
        for (int i = 0; i < nn; ++i) for (int j = i + 1; j < nn; ++j) {
            const u64 a = std::max(val[ord[i]], val[ord[j]]), b = std::min(val[ord[i]], val[ord[j]]);
            if (a <= L - b) ++c2[ch(a + b)];
            ++c2[ch(a - b)];
            if (b != 1) { if (static_cast<u128>(a) * b <= L) ++c2[ch(a * b)]; if (a % b == 0) ++c2[ch(a / b)]; }
        }
        for (int i = 0; i < nn; ++i) { const u64 a = val[ord[i]]; if (a <= L - a) ++c2[ch(a + a)]; if (a != 1 && static_cast<u128>(a) * a <= L) ++c2[ch(a * a)]; }
        if (c2 != cnt) return false;
        for (int i = 0; i < nn; ++i) for (auto& d : der[ord[i]]) if (look(val[d.first]) != d.first || look(val[d.second]) != d.second) return false;
        return true;
    }

private:
    uint8_t known[MAXN]{};
    int16_t nord[MAXN]{};
    int nk = 0;
    int16_t U[MAXN]{};
    int nu = 0;
    struct Chg { int16_t s, p, q; };
    Chg chg[MAXN]{};
    int nc = 0;

    static size_t hh(u64 v) { return static_cast<size_t>((v * 0x9e3779b97f4a7c15ULL) >> (64 - HB)); }
    static size_t ch(u64 v) { return static_cast<size_t>((v * 0xd6e8feb86659fd93ULL) >> (64 - CB)); }

public:
    int look(u64 v) const {
        size_t h = hh(v);
        while (hkey[h]) { if (hkey[h] == v) return hslot[h]; h = (h + 1) & ((1 << HB) - 1); }
        return -1;
    }

private:
    void hins(u64 v, int s) { size_t h = hh(v); while (hkey[h]) h = (h + 1) & ((1 << HB) - 1); hkey[h] = v; hslot[h] = static_cast<int16_t>(s); }
    void hdel(u64 v) {
        const size_t M = (1 << HB) - 1;
        size_t h = hh(v);
        while (hkey[h] != v) h = (h + 1) & M;
        size_t j = h;
        for (;;) {
            j = (j + 1) & M;
            if (!hkey[j]) break;
            const size_t k = hh(hkey[j]);
            if (((j - k) & M) >= ((j - h) & M)) { hkey[h] = hkey[j]; hslot[h] = hslot[j]; h = j; }
        }
        hkey[h] = 0;
    }
    // exact quotient a/b if divisible else 0; reciprocal is exact enough only below 2^50
    static u64 divx(u64 a, u64 b, double ib) {
        const double q = static_cast<double>(a) * ib;
        if (q < 1125899906842624.0) { const u64 k = static_cast<u64>(q + 0.5); return k * b == a ? k : 0; }
        return a % b == 0 ? a / b : 0;
    }
    void append(int s) { ord[nn] = static_cast<int16_t>(s); pos[s] = static_cast<int16_t>(nn); ++nn; }

    template <class F>
    void pairs(int s, F&& f) const {
        const u64 y = val[s];
        for (int i = 0; i < nn; ++i) {
            const int v = ord[i];
            if (v == s) continue;
            const u64 b = val[v];
            if (y <= L - b) f(v, y + b, 0);
            f(v, y > b ? y - b : b - y, y > b ? 1 : 4);
            if (y != 1 && b != 1) {
                if (static_cast<u128>(y) * b <= L) f(v, y * b, 2);
                if (y > b) { const u64 q = divx(y, b, inv[v]); if (q) f(v, q, 3); }
                else { const u64 q = divx(b, y, inv[s]); if (q) f(v, q, 4); }
            }
        }
        if (y <= L - y) f(s, y + y, 5);
        if (y != 1 && static_cast<u128>(y) * y <= L) f(s, y * y, 5);
    }

    int addNode(u64 y) {
        const int s = freeSlots.back();
        freeSlots.pop_back();
        val[s] = y; inv[s] = 1.0 / static_cast<double>(y); fixed[s] = false; der[s].clear();
        const auto S = static_cast<int16_t>(s);
        pairs(s, [&](int v, u64 z, int k) {
            ++cnt[ch(z)];
            if (k == 4) return;
            const int w = look(z);
            if (w < 0) return;
            const auto V = static_cast<int16_t>(v), W = static_cast<int16_t>(w);
            if (k == 5) { der[w].push_back({S, S}); return; }
            if (k == 0 || k == 2) { der[w].push_back({S, V}); der[v].push_back({S, W}); der[s].push_back({V, W}); return; }
            if (v == w) der[s].push_back({V, V});
            else if (v < w) { der[s].push_back({V, W}); der[v].push_back({S, W}); der[w].push_back({S, V}); }
        });
        hins(y, s);
        return s;
    }
    void delNode(int s) {
        const auto S = static_cast<int16_t>(s);
        // drop from the scan list first, or a second deletion would uncount the shared pair twice
        { int k = 0; for (int i = 0; i < nn; ++i) if (ord[i] != S) ord[k++] = ord[i]; nn = k; }
        auto strip = [&](int v) { auto& d = der[v]; for (size_t i = 0; i < d.size();) if (d[i].first == S || d[i].second == S) { d[i] = d.back(); d.pop_back(); } else ++i; };
        for (auto& d : der[s]) { strip(d.first); strip(d.second); }
        pairs(s, [&](int, u64 z, int k) { --cnt[ch(z)]; if (k == 5) { const int w = look(z); if (w >= 0) strip(w); } });
        der[s].clear();
        hdel(val[s]);
        freeSlots.push_back(S);
    }
    bool derive(int s, int16_t& p, int16_t& q) const {
        if (val[s] == 1) { p = q = -2; return true; }
        for (const auto& d : der[s]) if (known[d.first] && known[d.second]) { p = d.first; q = d.second; return true; }
        return false;
    }
    int randInner() {
        for (int t = 0; t < 40; ++t) { const int s = ord[nstart + rng.below(nn - nstart)]; if (!fixed[s]) return s; }
        return -1;
    }
    void closure(const int16_t* xs, int m) {
        int first = pos[xs[0]];
        for (int i = 1; i < m; ++i) first = std::min<int>(first, pos[xs[i]]);
        std::memset(known, 0, sizeof known);
        nc = 0;
        for (int i = 0; i < first; ++i) { nord[i] = ord[i]; known[ord[i]] = 1; }
        nk = first; nu = 0;
        for (int i = first; i < nn; ++i) { const int16_t s = ord[i]; if (s != xs[0] && (m < 2 || s != xs[1])) U[nu++] = s; }
        settle();
    }
    void settle() {
        bool prog = true;
        while (prog && nu) {
            prog = false;
            int k = 0;
            for (int i = 0; i < nu; ++i) {
                const int16_t s = U[i];
                int16_t p = par[s][0], q = par[s][1];
                bool ok = p == -2 || (known[p] && known[q]);
                if (!ok && derive(s, p, q)) { ok = true; chg[nc++] = {s, p, q}; }
                if (ok) { known[s] = 1; nord[nk++] = s; prog = true; }
                else U[k++] = s;
            }
            nu = k;
        }
    }
    void applyOrder() {
        nn = nk;
        for (int i = 0; i < nk; ++i) { ord[i] = nord[i]; pos[nord[i]] = static_cast<int16_t>(i); }
        for (int i = 0; i < nc; ++i) { par[chg[i].s][0] = chg[i].p; par[chg[i].s][1] = chg[i].q; }
    }
    void setTabu(u64 v) { const size_t h = ch(v) & 1023; tabuKey[h] = v; tabuUntil[h] = st.it + static_cast<u64>(rng.below(cfg.tabu + 1)); }
    bool isTabu(u64 v) const { const size_t h = ch(v) & 1023; return tabuKey[h] == v && tabuUntil[h] > st.it; }
    void commitRemove(const int16_t* xs, int m) {
        for (int i = 0; i < m; ++i) { setTabu(val[xs[i]]); delNode(xs[i]); }
        applyOrder();
        best = std::min(best, size());
    }
    // derivation of an absent value from known nodes
    bool findDer(u64 y, int16_t& p, int16_t& q) const {
        if (y == 1) { p = q = -2; return true; }
        auto ok = [&](u64 z, int r) { const int w = look(z); if (w < 0 || !known[w]) return false; p = static_cast<int16_t>(r); q = static_cast<int16_t>(w); return true; };
        const double iy = 1.0 / static_cast<double>(y);
        for (int i = 0; i < nk; ++i) {
            const int r = nord[i];
            const u64 b = val[r];
            if (y > b) {
                if (ok(y - b, r)) return true;
                if (b != 1) { const u64 z = divx(y, b, inv[r]); if (z && ok(z, r)) return true; }
            } else { const u64 z = divx(b, y, iy); if (z && z != b && ok(z, r)) return true; }
            if (y <= L - b && ok(y + b, r)) return true;
            if (b != 1 && static_cast<u128>(y) * b <= L && ok(y * b, r)) return true;
        }
        return false;
    }

    // Snapshot of closure scratch for backtracking.
    struct Snap { int nk, nu, nc; int16_t U[64]; };
    void save(Snap& s) const { s.nk = nk; s.nu = nu; s.nc = nc; std::copy(U, U + nu, s.U); }
    void restore(const Snap& s) {
        for (int i = s.nk; i < nk; ++i) known[nord[i]] = 0;
        nk = s.nk; nu = s.nu; nc = s.nc; std::copy(s.U, s.U + s.nu, U);
    }

    // Give every pending node reachable through newly known nodes a parent, by value lookup.
    void resolveFrom(int from) {
        for (int i = from; i < nk && nu; ++i) {
            const int z = nord[i];
            const u64 a = val[z];
            for (int j = 0; j < nu;) {
                const u64 u = val[U[j]];
                int r = -1;
                auto t = [&](u64 v) { if (r < 0) { const int w = look(v); if (w >= 0 && known[w]) r = w; } };
                if (u > a) { t(u - a); if (a != 1 && u % a == 0) t(u / a); }
                else { t(a - u); if (a % u == 0 && u != 1) t(a / u); }
                if (u <= L - a) t(u + a);
                if (a != 1 && u != 1 && static_cast<u128>(u) * a <= L) t(u * a);
                // u+a, a/u style lookups can return a trivial partner (u itself is unknown, so excluded)
                if (r >= 0) { known[U[j]] = 1; nord[nk++] = U[j]; chg[nc++] = {U[j], static_cast<int16_t>(z), static_cast<int16_t>(r)}; U[j] = U[--nu]; }
                else ++j;
            }
        }
    }

    // Tentative node: visible to look() but not counted until committed.
    int tentative(u64 y, int16_t p, int16_t q) {
        const int s = freeSlots.back();
        freeSlots.pop_back();
        val[s] = y; inv[s] = 1.0 / static_cast<double>(y); fixed[s] = false;
        hins(y, s);
        known[s] = 1; nord[nk++] = static_cast<int16_t>(s);
        chg[nc++] = {static_cast<int16_t>(s), p, q};
        return s;
    }
    void untentative(int s) { known[s] = 0; hdel(val[s]); freeSlots.push_back(static_cast<int16_t>(s)); }

    void cands(u64 u, int r, u64* c, int& k) const {
        const u64 b = val[r];
        k = 0;
        if (u > b) { c[k++] = u - b; if (b != 1) { const u64 z = divx(u, b, inv[r]); if (z) c[k++] = z; } }
        else { c[k++] = b - u; if (u != 1 && b % u == 0) c[k++] = b / u; }
        if (u <= L - b) c[k++] = u + b;
        if (b != 1 && u != 1 && static_cast<u128>(u) * b <= L) c[k++] = u * b;
    }

    void repair(const int16_t* xs, int m) {
        int16_t added[2];
        int na = 0;
        if ((m == 2 && repairRec(xs, m, 1, added, na)) || repairRec(xs, m, m, added, na)) finish(xs, m, added, na);
    }
    void finish(const int16_t* xs, int m, const int16_t* added, int na) {
        // tentative nodes were placed outside the relation index; re-add them properly
        u64 yv[2];
        int slot[2];
        for (int i = 0; i < na; ++i) { yv[i] = val[added[i]]; hdel(yv[i]); }
        for (int i = 0; i < m; ++i) { setTabu(val[xs[i]]); delNode(xs[i]); }
        nn = 0;
        for (int i = 0; i < nk; ++i) { bool isNew = false; for (int j = 0; j < na; ++j) isNew |= nord[i] == added[j]; if (!isNew) ord[nn++] = nord[i]; }
        for (int i = 0; i < na; ++i) {
            // addNode pops freeSlots.back(): make it return the tentative slot
            freeSlots.push_back(added[i]);
            slot[i] = addNode(yv[i]);
            ord[nn++] = static_cast<int16_t>(slot[i]);
        }
        applyOrder();
        ++st.swaps;
        if (m == 2) ++st.twos;
        best = std::min(best, size());
    }
    bool repairRec(const int16_t* xs, int m, int k, int16_t* added, int& na) {
        const int ui = (nu == 1 || rng.below(4)) ? 0 : rng.below(nu);
        const u64 u = val[U[ui]];
        const int base = nk;
        const int off = rng.below(base);
        const int stride0 = rng.below(4);
        Snap sn;
        if (nu > 60) return false;
        save(sn);
        int tries = k > 1 ? 3 : 1 << 30;
        for (int i = 0; i < base; ++i) {
            const int r = nord[(i + off) % base];
            u64 c[4];
            int nca;
            cands(u, r, c, nca);
            for (int j0 = 0; j0 < nca; ++j0) {
                const u64 y = c[(j0 + stride0) % nca];
                if (cnt[ch(y)] < 2 || y == val[xs[0]] || (m > 1 && y == val[xs[1]]) || look(y) >= 0 || isTabu(y)) continue;
                if (k == 1 && nu > 1) {
                    // cheap necessary test before the O(n) derivation search
                    const int s = tentative(y, 0, 0);
                    resolveFrom(nk - 1);
                    const bool ok = nu == 0;
                    restore(sn);
                    untentative(s);
                    if (!ok) continue;
                }
                int16_t p, q;
                if (!findDer(y, p, q)) continue;
                const int s = tentative(y, p, q);
                resolveFrom(nk - 1);
                added[na++] = static_cast<int16_t>(s);
                if (nu == 0) return true;
                if (k > 1 && repairRec(xs, m, k - 1, added, na)) return true;
                --na;
                restore(sn);
                untentative(s);
                if (--tries <= 0) return false;
            }
        }
        return false;
    }

    int insertBest(int samples, int floor) {
        u64 by = 0;
        int bc = floor, bp = 0, bq = 0;
        for (int t = 0; t < samples; ++t) {
            const int a = ord[rng.below(nn)], b = ord[rng.below(nn)];
            const u64 x = std::max(val[a], val[b]), z = std::min(val[a], val[b]);
            u64 y = 0;
            const int o = rng.below(4);
            if (o == 0) { if (x <= L - z) y = x + z; }
            else if (o == 1) y = x - z;
            else if (o == 2) { if (z != 1 && static_cast<u128>(x) * z <= L) y = x * z; }
            else if (z != 1 && x % z == 0) y = x / z;
            if (y == 0) continue;
            const int c = cnt[ch(y)];
            if (c <= bc || look(y) >= 0 || isTabu(y)) continue;
            bc = c; by = y; bp = a; bq = b;
        }
        if (!by || nn >= MAXN - 8) return -1;
        const int s = addNode(by);
        int at = std::max(pos[bp], pos[bq]) + 1;
        at = std::max(at, nstart);
        for (int i = nn; i > at; --i) { ord[i] = ord[i - 1]; pos[ord[i]] = static_cast<int16_t>(i); }
        ord[at] = static_cast<int16_t>(s); pos[s] = static_cast<int16_t>(at); ++nn;
        par[s][0] = static_cast<int16_t>(bp); par[s][1] = static_cast<int16_t>(bq);
        return s;
    }
    void insertPlain() { if (insertBest(cfg.pick, 1) >= 0) ++st.kept; }
    void hubMove() {
        if (cfg.kappa <= 0 && size() >= best + cfg.window) return;
        ++st.hubs;
        const int s = insertBest(48, 2);
        if (s < 0) return;
        int16_t list[MAXN];
        int k = 0, removed = 0;
        for (int i = nstart; i < nn; ++i) if (!fixed[ord[i]] && ord[i] != s) list[k++] = ord[i];
        for (int i = k - 1; i > 0; --i) std::swap(list[i], list[rng.below(i + 1)]);
        for (int i = 0; i < k; ++i) { closure(&list[i], 1); if (nu == 0) { commitRemove(&list[i], 1); ++removed; } }
        if (removed) { ++st.hubwins; return; }
        if (rng.u() < cfg.p_keep) { ++st.kept; return; }
        const auto S = static_cast<int16_t>(s);
        closure(&S, 1);
        if (nu == 0) commitRemove(&S, 1);
    }
};
}  // namespace relwalk
