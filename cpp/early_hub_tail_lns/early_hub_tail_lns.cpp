// Early-hub-subset partial freeze + multi-target tail rebuild LNS.
//
// For each puzzle: parse the parent into an exact value DAG, keep the ancestor cone of a
// random 40-70% subset of its early hubs, rip out everything else, and jointly rebuild all
// uncovered targets from that cone with a randomized multi-target greedy constructor
// (exact one-op table E1 + residual matching, sampled E1xE1 pairing for far targets).
// Results go through redundancy-removal polish, then a min-peak register scheduler.
// A diversity archive feeds equal/near-length rebuilds back as new parents.
//
// --arm local runs the same constructor on a <=10-node connected window instead, which is
// the matched-compute control for the "large rebuild beats local edit" hypothesis.
#include "optimizer.hpp"

#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <set>
#include <sstream>
#include <string>

using namespace mps;
using u64 = uint64_t;
using Clock = std::chrono::steady_clock;

static inline u64 mix64(u64 k) {
    k ^= k >> 33; k *= 0xff51afd7ed558ccdULL; k ^= k >> 33; k *= 0xc4ceb9fe1a85ec53ULL; k ^= k >> 33;
    return k;
}

// value -> int32 open-addressing map with O(1) generation clear.
struct VMap {
    std::vector<u64> k; std::vector<int32_t> v; std::vector<uint32_t> g;
    uint32_t gen = 1; size_t mask = 0, cnt = 0; int lg = 0;
    explicit VMap(int l = 10) { cap(l); }
    void cap(int l) { lg = l; size_t n = size_t(1) << l; k.assign(n, 0); v.assign(n, -1); g.assign(n, 0); mask = n - 1; cnt = 0; gen = 1; }
    void clear() { cnt = 0; if (++gen == 0) { std::fill(g.begin(), g.end(), 0u); gen = 1; } }
    int32_t get(u64 key) const {
        size_t h = mix64(key) & mask;
        while (g[h] == gen) { if (k[h] == key) return v[h]; h = (h + 1) & mask; }
        return -1;
    }
    bool put(u64 key, int32_t val) {
        if ((cnt + 1) * 10 > (mask + 1) * 7) grow();
        size_t h = mix64(key) & mask;
        while (g[h] == gen) { if (k[h] == key) return false; h = (h + 1) & mask; }
        g[h] = gen; k[h] = key; v[h] = val; ++cnt; return true;
    }
    void grow() {
        auto ok = std::move(k); auto ov = std::move(v); auto og = std::move(g); uint32_t ogen = gen;
        cap(lg + 1);
        for (size_t i = 0; i < ok.size(); ++i) if (og[i] == ogen) put(ok[i], ov[i]);
    }
};

struct Node { u64 v; int32_t a, b; Op op; };  // a,b = node indices (-1 for starts)
using Nodes = std::vector<Node>;               // starts first, then topologically ordered ops

static inline u64 isqrt_exact(u64 t) {
    u64 r = static_cast<u64>(std::sqrt(static_cast<long double>(t)));
    while (r > 0 && static_cast<u128>(r) * r > t) --r;
    while (static_cast<u128>(r + 1) * (r + 1) <= t) ++r;
    return (static_cast<u128>(r) * r == t) ? r : 0;
}

// All r with t = f(a, r) for a single op. form: 0 a+r, 1 r-a, 2 a-r, 3 a*r, 4 r/a, 5 a/r.
template <class F>
static inline void residuals(u64 t, u64 a, u64 lim, F&& f) {
    if (t > a) f(t - a, 0);
    if (a <= lim - t) f(t + a, 1);
    if (a > t) f(a - t, 2);
    if (a > 1 && t % a == 0) f(t / a, 3);
    if (a > 1 && t <= lim / a) f(t * a, 4);
    if (t > 1 && a % t == 0) f(a / t, 5);
}
static inline void form_recipe(int form, int ia, int ir, int& x, int& y, Op& op) {
    switch (form) {
        case 0: x = ia; y = ir; op = Op::Add; break;
        case 1: x = ir; y = ia; op = Op::Sub; break;
        case 2: x = ia; y = ir; op = Op::Sub; break;
        case 3: x = ia; y = ir; op = Op::Mul; break;
        case 4: x = ir; y = ia; op = Op::Div; break;
        default: x = ia; y = ir; op = Op::Div; break;
    }
}

struct E1Rec { u64 v; int32_t a, b; Op op; };

struct Builder {
    u64 lim = 0;
    Nodes nodes;
    VMap pool{10};
    VMap e1map{16};
    std::vector<E1Rec> e1;
    void reset() { nodes.clear(); pool.clear(); e1map.clear(); e1.clear(); }
    inline void ins(u64 r, int a, int b, Op o) {
        if (r == 0 || r > lim || pool.get(r) >= 0) return;
        if (e1map.put(r, static_cast<int32_t>(e1.size()))) e1.push_back({r, a, b, o});
    }
    void pair(int i, int j) {
        u64 x = nodes[i].v, y = nodes[j].v;
        if (x <= lim - y) ins(x + y, i, j, Op::Add);
        if (x > 1 && y > 1 && x <= lim / y) ins(x * y, i, j, Op::Mul);
        if (x > y) ins(x - y, i, j, Op::Sub);
        if (y > x) ins(y - x, j, i, Op::Sub);
        if (y > 1 && x % y == 0 && x != y) ins(x / y, i, j, Op::Div);
        if (x > 1 && y % x == 0 && x != y) ins(y / x, j, i, Op::Div);
        if (x == y && i == j) ins(1, i, i, Op::Div);
    }
    int add(u64 v, int a, int b, Op o) {
        int ex = pool.get(v);
        if (ex >= 0) return ex;
        int id = static_cast<int>(nodes.size());
        nodes.push_back({v, a, b, o});
        pool.put(v, id);
        for (int p = 0; p <= id; ++p) pair(id, p);
        return id;
    }
};

// Reference program used for hint bonuses and the guaranteed-completion fallback.
struct ParentRef {
    const Nodes* n = nullptr;
    VMap idx{10};
    void set(const Nodes& nodes) {
        n = &nodes; idx.clear();
        for (int i = 0; i < static_cast<int>(nodes.size()); ++i) idx.put(nodes[i].v, i);
    }
};

struct ChainStep { u64 r; int cost; int prev; uint8_t form; u64 p, m; };
enum : uint8_t { F_ROOT = 0, F_ADD, F_SUBR, F_MUL, F_MULADD, F_MULSUB };
struct Params {
    double w2 = 0.35, whint = 0.3, noise = 0.15, pgeo = 0.6;
    int topk = 3, far_sample = 2500;
    int W = 10, D = 9, nf = 6; double alpha = 0.15, ppen = 0.5, pfar = 0.5;
};

struct Ctx {
    const Puzzle* pz = nullptr;
    u64 lim = 0;
    VMap tset{10};
    Rng rng;
    // scratch
    VMap cand{12};
    struct C { u64 v; double s; int last; };
    std::vector<C> cv;
    std::vector<uint32_t> mark; uint32_t mstamp = 1;
    std::vector<ChainStep> chain_scratch;
    long long chain_used = 0, parent_used = 0;
};

// Materialize value v (and its missing ancestors) using the reference parent's recipes.
static bool materialize(Builder& B, const ParentRef& pr, u64 v, int depth = 0) {
    if (B.pool.get(v) >= 0) return true;
    if (depth > 4096) return false;
    int pi = pr.idx.get(v);
    if (pi < 0) return false;
    const Node& pn = (*pr.n)[pi];
    if (pn.a < 0) {  // unit node produced as x/x
        if (v != 1) return false;
        B.add(1, 0, 0, Op::Div);
        return true;
    }
    u64 va = (*pr.n)[pn.a].v, vb = (*pr.n)[pn.b].v;
    if (!materialize(B, pr, va, depth + 1) || !materialize(B, pr, vb, depth + 1)) return false;
    B.add(v, B.pool.get(va), B.pool.get(vb), pn.op);
    return true;
}

static int missing_count(const Builder& B, const ParentRef& pr, u64 v, std::vector<uint32_t>& mark, uint32_t st) {
    int pi = pr.idx.get(v);
    if (B.pool.get(v) >= 0) return 0;
    if (pi < 0) return 1 << 20;
    if (mark[pi] == st) return 0;
    mark[pi] = st;
    const Node& pn = (*pr.n)[pi];
    if (pn.a < 0) return 1;
    return 1 + missing_count(B, pr, (*pr.n)[pn.a].v, mark, st) + missing_count(B, pr, (*pr.n)[pn.b].v, mark, st);
}

// Backward Horner-style residual beam for one far target:
//   r = r'+p | p-r' | r'*p | r'*p+m | r'*p-m   (p in pool; m in pool or E1)
// ending when r' is in the pool (cost c) or in E1 (cost c+1).

struct ChainPlan { int cost = 1 << 30; std::vector<ChainStep> path; };  // path[0] = terminal ... back = target

static bool chain_search(const Builder& B, const std::vector<u64>& ps, u64 lim, u64 t, int W, int D, double alpha,
                         int cost_cap, ChainPlan& out, std::vector<ChainStep>& all) {
    all.clear();
    all.push_back({t, 0, -1, F_ROOT, 0, 0});
    std::vector<int> beam{0};
    int best = cost_cap, best_s = -1;
    auto mcost = [&](u64 m) { return B.pool.get(m) >= 0 ? 0 : (B.e1map.get(m) >= 0 ? 1 : -1); };
    std::vector<std::pair<double, int>> nxt;
    VMap seen(10);
    for (int depth = 0; depth < D && !beam.empty(); ++depth) {
        nxt.clear();
        seen.clear();
        for (int s : beam) {
            const u64 r = all[s].r;
            const int c0 = all[s].cost;
            auto push = [&](u64 r2, int dc, uint8_t form, u64 p, u64 m) {
                if (r2 == 0 || r2 > lim) return;
                const int c = c0 + dc;
                if (c >= best) return;
                if (B.pool.get(r2) >= 0) {
                    all.push_back({r2, c, s, form, p, m}); best = c; best_s = static_cast<int>(all.size()) - 1; return;
                }
                if (B.e1map.get(r2) >= 0) {
                    if (c + 1 < best) { all.push_back({r2, c + 1, s, form, p, m}); best = c + 1; best_s = static_cast<int>(all.size()) - 1; }
                    return;
                }
                if (c + 2 >= best) return;  // any unfinished residual costs at least 2 more
                if (!seen.put(r2, 1)) return;
                all.push_back({r2, c, s, form, p, m});
                const double bits = 64 - __builtin_clzll(r2);
                nxt.push_back({c + alpha * bits, static_cast<int>(all.size()) - 1});
            };
            // additive: nearest pool values below / above r
            auto it = std::lower_bound(ps.begin(), ps.end(), r);
            for (int k = 1; k <= 2; ++k) if (it - ps.begin() >= k) { u64 p = *(it - k); if (p < r) push(r - p, 1, F_ADD, p, 0); }
            for (int k = 0; k < 2; ++k) if (it + k < ps.end()) { u64 p = *(it + k); if (p > r) push(p - r, 1, F_SUBR, p, 0); }
            for (u64 p : ps) {
                if (p < 2 || p >= r) continue;
                const u64 q = r / p, m0 = r - q * p;
                if (m0 == 0) { push(q, 1, F_MUL, p, 0); continue; }
                int mc = mcost(m0);
                if (mc >= 0 && q >= 1) push(q, 2 + mc, F_MULADD, p, m0);
                const u64 m1 = p - m0;
                mc = mcost(m1);
                if (mc >= 0 && q + 1 <= lim / p && (q + 1) * p <= lim) push(q + 1, 2 + mc, F_MULSUB, p, m1);
            }
        }
        if (nxt.empty()) break;
        const int keep = std::min<int>(W, static_cast<int>(nxt.size()));
        std::partial_sort(nxt.begin(), nxt.begin() + keep, nxt.end());
        beam.clear();
        for (int i = 0; i < keep; ++i) beam.push_back(nxt[i].second);
    }
    if (best_s < 0) return false;
    out.cost = best;
    out.path.clear();
    for (int s = best_s; s >= 0; s = all[s].prev) out.path.push_back(all[s]);
    return true;
}

// Forward-materialize a chain plan; returns false on any inconsistency.
static bool chain_build(Builder& B, const ChainPlan& pl) {
    auto ensure = [&](u64 v) -> int {
        int i = B.pool.get(v);
        if (i >= 0) return i;
        int e = B.e1map.get(v);
        if (e < 0) return -1;
        E1Rec r = B.e1[e];
        return B.add(v, r.a, r.b, r.op);
    };
    // path[0] is the terminal residual, path[k] was derived from path[k+1]... reversed: path goes terminal -> root
    if (ensure(pl.path[0].r) < 0) return false;
    for (size_t k = 0; k + 1 < pl.path.size(); ++k) {
        const ChainStep& st = pl.path[k];        // r' = st.r reached from parent value pl.path[k+1].r via st.form
        const u64 rp = st.r, r = pl.path[k + 1].r;
        const int irp = ensure(rp), ip = B.pool.get(st.p);
        if (irp < 0 || ip < 0) return false;
        switch (st.form) {
            case F_ADD: B.add(r, irp, ip, Op::Add); break;
            case F_SUBR: B.add(r, ip, irp, Op::Sub); break;
            case F_MUL: B.add(r, irp, ip, Op::Mul); break;
            case F_MULADD:
            case F_MULSUB: {
                const u64 prod = rp * st.p;
                int it = B.add(prod, irp, ip, Op::Mul);
                int im = ensure(st.m);
                if (im < 0) return false;
                it = B.pool.get(prod);
                if (st.form == F_MULADD) B.add(r, it, im, Op::Add); else B.add(r, it, im, Op::Sub);
                break;
            }
            default: return false;
        }
        if (B.pool.get(r) < 0) return false;
    }
    return true;
}

// Jointly build every value in U from the current pool using at most `budget` new ops.
static bool construct(Ctx& X, Builder& B, std::vector<u64> U, int budget, const ParentRef* pr, const Params& P,
                      int& ops, long long& fallbacks) {
    ops = 0;
    const u64 lim = X.lim;
    for (size_t i = 0; i < U.size();) {
        if (B.pool.get(U[i]) >= 0) { U[i] = U.back(); U.pop_back(); } else ++i;
    }
    std::vector<int> far;
    while (true) {
        bool prog = true;
        while (prog) {
            prog = false;
            for (size_t i = 0; i < U.size();) {
                u64 t = U[i];
                if (B.pool.get(t) >= 0) { U[i] = U.back(); U.pop_back(); continue; }
                int ei = B.e1map.get(t);
                if (ei >= 0) {
                    E1Rec r = B.e1[ei];
                    B.add(t, r.a, r.b, r.op);
                    ++ops; prog = true;
                    U[i] = U.back(); U.pop_back();
                    continue;
                }
                ++i;
            }
        }
        if (U.empty()) return true;
        if (ops + static_cast<int>(U.size()) + 1 > budget) return false;

        X.cand.clear(); X.cv.clear(); far.clear();
        for (int ti = 0; ti < static_cast<int>(U.size()); ++ti) {
            const u64 t = U[ti];
            bool found = false;
            auto consider = [&](u64 r, double w, int stamp) {
                if (r == 0 || r > lim || B.pool.get(r) >= 0 || B.e1map.get(r) < 0) return false;
                int ci = X.cand.get(r);
                if (ci < 0) { ci = static_cast<int>(X.cv.size()); X.cand.put(r, ci); X.cv.push_back({r, 0.0, -1}); }
                if (X.cv[ci].last != stamp) { X.cv[ci].last = stamp; X.cv[ci].s += w; }
                return true;
            };
            for (const Node& nd : B.nodes)
                residuals(t, nd.v, lim, [&](u64 r, int) { if (consider(r, 1.0, ti)) found = true; });
            if ((t & 1) == 0 && consider(t / 2, 1.0, ti)) found = true;
            if (u64 s = isqrt_exact(t); s > 1 && consider(s, 1.0, ti)) found = true;
            if (!found) far.push_back(ti);
        }
        if (!far.empty() && P.w2 > 0 && !B.e1.empty()) {
            const int m = std::min<int>(P.far_sample, static_cast<int>(B.e1.size()));
            for (int ti : far) {
                const u64 t = U[ti];
                const int stamp = ti + 100000;
                for (int s = 0; s < m; ++s) {
                    const E1Rec& x = B.e1[m == static_cast<int>(B.e1.size()) ? s : X.rng.next_int(static_cast<int>(B.e1.size()))];
                    if (B.pool.get(x.v) >= 0) continue;
                    residuals(t, x.v, lim, [&](u64 r, int) {
                        if (r == x.v || B.pool.get(r) >= 0 || B.e1map.get(r) < 0) return;
                        for (u64 c : {x.v, r}) {
                            int ci = X.cand.get(c);
                            if (ci < 0) { ci = static_cast<int>(X.cv.size()); X.cand.put(c, ci); X.cv.push_back({c, 0.0, -1}); }
                            if (X.cv[ci].last != stamp) { X.cv[ci].last = stamp; X.cv[ci].s += P.w2; }
                        }
                    });
                }
            }
        }
        double raw_best = 0;
        for (const auto& c : X.cv) raw_best = std::max(raw_best, c.s);
        const bool use_cand = !X.cv.empty() && (raw_best >= 1.0 || (raw_best >= 2 * P.w2 - 1e-9 && X.rng.next_f64() < P.pfar));
        if (!use_cand) {
            // Far phase: cheapest of (novel residual chain, parent-chain copy + penalty) over sampled targets.
            ++fallbacks;
            std::vector<u64> ps;
            ps.reserve(B.nodes.size());
            for (const Node& nd : B.nodes) ps.push_back(nd.v);
            std::sort(ps.begin(), ps.end());
            ps.erase(std::unique(ps.begin(), ps.end()), ps.end());
            std::vector<int> order(U.size());
            for (size_t i = 0; i < U.size(); ++i) order[i] = static_cast<int>(i);
            for (int i = static_cast<int>(order.size()) - 1; i > 0; --i) std::swap(order[i], order[X.rng.next_int(i + 1)]);
            const int nf = std::min<int>(P.nf, static_cast<int>(order.size()));
            double bestc = 1e18; int bt = -1; bool bchain = false; ChainPlan bplan;
            if (pr && X.mark.size() < pr->n->size()) X.mark.assign(pr->n->size(), 0);
            ChainPlan pl;
            for (int k = 0; k < nf; ++k) {
                const int ti = order[k];
                const double nz = P.noise * X.rng.next_f64();
                if (pr) {
                    if (++X.mstamp == 0) { std::fill(X.mark.begin(), X.mark.end(), 0u); X.mstamp = 1; }
                    int c = missing_count(B, *pr, U[ti], X.mark, X.mstamp);
                    if (c < (1 << 20) && c + P.ppen + nz < bestc) { bestc = c + P.ppen + nz; bt = ti; bchain = false; }
                }
                const int cap = static_cast<int>(std::min<double>(bestc - nz + 1, 40));
                if (chain_search(B, ps, lim, U[ti], P.W, P.D, P.alpha, cap, pl, X.chain_scratch) && pl.cost + nz < bestc) {
                    bestc = pl.cost + nz; bt = ti; bchain = true; bplan = pl;
                }
            }
            if (bt < 0) return false;
            const size_t before = B.nodes.size();
            if (bchain) {
                if (!chain_build(B, bplan)) return false;
                ++X.chain_used;
            } else {
                if (!materialize(B, *pr, U[bt])) return false;
                ++X.parent_used;
            }
            ops += static_cast<int>(B.nodes.size() - before);
            continue;
        }
        for (auto& c : X.cv) {
            if (pr && pr->idx.get(c.v) >= 0) c.s += P.whint;
            c.s += P.noise * X.rng.next_f64();
        }
        const int K = std::min<int>(P.topk, static_cast<int>(X.cv.size()));
        std::partial_sort(X.cv.begin(), X.cv.begin() + K, X.cv.end(), [](const auto& a, const auto& b) { return a.s > b.s; });
        int pick = 0;
        while (pick + 1 < K && X.rng.next_f64() > P.pgeo) ++pick;
        const u64 xv = X.cv[pick].v;
        E1Rec r = B.e1[B.e1map.get(xv)];
        B.add(xv, r.a, r.b, r.op);
        ++ops;
    }
}

// Remove dead ops, then repeatedly drop a non-target op whose consumers all have another
// recipe from strictly earlier values. Returns compacted nodes.
static Nodes polish(const Ctx& X, Nodes nd, int S, Rng& rng, int& removed_total) {
    const u64 lim = X.lim;
    while (true) {
        const int V = static_cast<int>(nd.size());
        // dead prune: keep first occurrence of each target and its ancestors
        std::vector<uint8_t> need(V, 0);
        VMap seen(10);
        for (int i = 0; i < S; ++i) { need[i] = 1; if (X.tset.get(nd[i].v) >= 0) seen.put(nd[i].v, i); }
        std::vector<int> stack;
        for (int i = S; i < V; ++i)
            if (X.tset.get(nd[i].v) >= 0 && seen.put(nd[i].v, i)) { need[i] = 1; stack.push_back(i); }
        while (!stack.empty()) {
            int u = stack.back(); stack.pop_back();
            for (int p : {nd[u].a, nd[u].b}) if (p >= S && !need[p]) { need[p] = 1; stack.push_back(p); }
        }
        std::vector<int> remap(V, -1);
        Nodes c; c.reserve(V);
        for (int i = 0; i < V; ++i) if (need[i]) {
            remap[i] = static_cast<int>(c.size());
            Node n = nd[i];
            if (n.a >= 0) { n.a = remap[n.a]; n.b = remap[n.b]; }
            c.push_back(n);
        }
        nd.swap(c);
        const int N = static_cast<int>(nd.size());
        VMap vm(10);
        for (int i = 0; i < N; ++i) vm.put(nd[i].v, i);
        std::vector<std::vector<int>> ch(N);
        for (int i = S; i < N; ++i) if (nd[i].a >= 0) { ch[nd[i].a].push_back(i); if (nd[i].b != nd[i].a) ch[nd[i].b].push_back(i); }
        std::vector<int> order;
        for (int i = S; i < N; ++i) if (X.tset.get(nd[i].v) < 0) order.push_back(i);
        for (int i = static_cast<int>(order.size()) - 1; i > 0; --i) std::swap(order[i], order[rng.next_int(i + 1)]);
        bool changed = false;
        std::vector<uint8_t> dead(N, 0);
        for (int u : order) {
            if (dead[u]) continue;
            std::vector<Node> alt;
            bool ok = true;
            for (int c2 : ch[u]) {
                if (dead[c2]) continue;
                bool f = false;
                Node best{};
                const u64 cvv = nd[c2].v;
                for (int p = 0; p < c2 && !f; ++p) {
                    if (p == u || dead[p]) continue;
                    residuals(cvv, nd[p].v, lim, [&](u64 r, int form) {
                        if (f) return;
                        int q = vm.get(r);
                        if (q < 0 || q >= c2 || q == u || dead[q]) return;
                        int x, y; Op op; form_recipe(form, p, q, x, y, op);
                        best = {cvv, x, y, op}; f = true;
                    });
                }
                if (!f) { ok = false; break; }
                alt.push_back(best);
            }
            if (!ok) continue;
            size_t k = 0;
            for (int c2 : ch[u]) { if (dead[c2]) continue; nd[c2] = alt[k++]; }
            dead[u] = 1;
            ++removed_total;
            changed = true;
            // children lists are stale for nodes whose recipe changed; rebuild next pass
            break;
        }
        if (!changed) break;
        // drop u (now unreferenced) via dead prune at top of loop
        for (int i = S; i < N; ++i) if (dead[i]) { nd[i].v = 0; }
        Nodes c3; c3.reserve(N);
        std::vector<int> rm2(N, -1);
        for (int i = 0; i < N; ++i) if (!(i >= S && dead[i])) {
            rm2[i] = static_cast<int>(c3.size());
            Node n = nd[i];
            if (n.a >= 0) { n.a = rm2[n.a]; n.b = rm2[n.b]; }
            c3.push_back(n);
        }
        nd.swap(c3);
    }
    return nd;
}

static Nodes nodes_from_dag(const ValueDag& d) {
    Nodes n(d.num_nodes);
    for (int i = 0; i < d.num_nodes; ++i) {
        n[i] = {d.val[i], d.p1[i], d.p2[i], d.op[i]};
        if (!d.is_start[i] && d.is_unit_zero_dep[i]) n[i] = {1, 0, 0, Op::Div};
    }
    return n;
}

static ValueDag dag_from_nodes(const Ctx& X, const Nodes& nd, int S) {
    ValueDag d;
    const int V = static_cast<int>(nd.size());
    d.num_starts = S; d.num_ops = V - S; d.num_nodes = V;
    d.value_limit = X.lim; d.num_registers = X.pz->registers;
    d.val.resize(V); d.is_start.assign(V, 0); d.is_target.assign(V, 0); d.is_unit_zero_dep.assign(V, 0);
    d.p1.assign(V, -1); d.p2.assign(V, -1); d.op.assign(V, Op::Add);
    for (int i = 0; i < V; ++i) {
        d.val[i] = nd[i].v;
        d.is_start[i] = i < S;
        d.is_target[i] = X.tset.get(nd[i].v) >= 0;
        if (i >= S) { d.p1[i] = nd[i].a; d.p2[i] = nd[i].b; d.op[i] = nd[i].op; }
    }
    d.rebuild_adjacency();
    return d;
}

struct SchedOut { bool ok = false; int peak = 1 << 20; Program prog; };

static SchedOut schedule(const Ctx& X, const Nodes& nd, int S, uint64_t seed, double opt_sec) {
    SchedOut o;
    ValueDag d = dag_from_nodes(X, nd, S);
    std::vector<int> ord(d.num_ops);
    for (int t = 0; t < d.num_ops; ++t) ord[t] = S + t;
    auto pool = run_stage_a_portfolio(d, ord, seed, 120, 120, 24, 4);
    ValueDag bd = d;
    std::vector<int> bo = pool.empty() ? ord : pool[0].ord;
    int pk = pool.empty() ? (1 << 20) : pool[0].score.peak;
    if (pk > X.pz->registers && opt_sec > 0) {
        SolverOptions so; so.seconds_budget = opt_sec; so.threads = 1; so.seed = seed;
        so.stage_a_fwd_prio = 200; so.stage_a_rev_prio = 200; so.stage_a_dfs = 40;
        auto r = optimize_dag(d, bo, so);
        if (r.best_score.peak < pk) { bd = r.best_dag; bo = r.best_ord; pk = r.best_score.peak; }
    }
    o.peak = pk;
    if (pk > X.pz->registers) return o;
    if (!allocate_registers(bd, bo, o.prog)) return o;
    auto rep = verify_program_exact(*X.pz, o.prog);
    o.ok = rep.valid && rep.peak_live_regs <= X.pz->registers;
    o.peak = rep.peak_live_regs;
    return o;
}

static std::vector<u64> inter_set(const Ctx& X, const Nodes& nd, int S) {
    std::vector<u64> s;
    for (int i = S; i < static_cast<int>(nd.size()); ++i) if (X.tset.get(nd[i].v) < 0) s.push_back(nd[i].v);
    std::sort(s.begin(), s.end());
    return s;
}
static double jaccard(const std::vector<u64>& a, const std::vector<u64>& b) {
    size_t i = 0, j = 0, inter = 0;
    while (i < a.size() && j < b.size()) {
        if (a[i] < b[j]) ++i; else if (b[j] < a[i]) ++j; else { ++inter; ++i; ++j; }
    }
    size_t uni = a.size() + b.size() - inter;
    return uni ? static_cast<double>(inter) / uni : 1.0;
}

struct Member { Nodes nd; int len; std::vector<u64> inter; };

struct Stats {
    long long iters = 0, complete = 0, within0 = 0, within2 = 0, novel = 0, improved = 0, peak_fail = 0;
    long long fallbacks = 0, polish_removed = 0, sched_calls = 0, local_moves = 0, local_ok = 0, local_gain = 0;
    long long tail_moves = 0, tail_ok = 0, region_moves = 0;
    double sum_j0 = 0, min_j0_w2 = 1.0;
    double region_lo = 0.25, region_hi = 0.55, sum_region_rm = 0, sum_region_targets = 0;
    int best_unsched = 1 << 30, best_raw_tail = 1 << 30;
    double sum_cone = 0, sum_rebuild = 0, sum_hubs_kept_frac = 0, sum_raw_tail = 0, sum_after_burst = 0;
};

// Build the new node list from a prefix pool + rebuilt nodes + (optionally) a suffix by value.
static Nodes assemble(const Builder& B, const Nodes& src, const std::vector<int>& suffix) {
    Nodes out = B.nodes;
    if (suffix.empty()) return out;
    VMap vm(10);
    for (int i = 0; i < static_cast<int>(out.size()); ++i) vm.put(out[i].v, i);
    for (int si : suffix) {
        const Node& n = src[si];
        if (vm.get(n.v) >= 0) continue;
        int a = vm.get(src[n.a].v), b = vm.get(src[n.b].v);
        if (a < 0 || b < 0) return {};
        vm.put(n.v, static_cast<int>(out.size()));
        out.push_back({n.v, a, b, n.op});
    }
    return out;
}

static double g_anti = 0.0;  // probability a rebuild penalises parent values instead of rewarding them

static void random_params(Ctx& X, Params& P, bool local) {
    P.w2 = 0.15 + 0.5 * X.rng.next_f64();
    P.whint = local ? 0.3 * X.rng.next_f64() : 0.8 * X.rng.next_f64();
    P.noise = 0.05 + 0.5 * X.rng.next_f64();
    P.topk = 1 + X.rng.next_int(4);
    P.pgeo = 0.45 + 0.4 * X.rng.next_f64();
    P.far_sample = local ? 400 + X.rng.next_int(800) : 800 + X.rng.next_int(2400);
    P.W = 6 + X.rng.next_int(14);
    P.D = 6 + X.rng.next_int(6);
    P.nf = 3 + X.rng.next_int(8);
    P.alpha = 0.08 + 0.15 * X.rng.next_f64();
    P.ppen = local ? 0.0 : 2.0 * X.rng.next_f64();
    P.pfar = X.rng.next_f64();
    if (!local && X.rng.next_f64() < g_anti) { P.whint = -0.6 * X.rng.next_f64(); P.ppen = 1.0 + 3.0 * X.rng.next_f64(); }
}

// One destroy + joint rebuild move on `par`; returns a polished node list with length <= goal_len, or empty.
static Nodes do_move(Ctx& X, Builder& B, ParentRef& pr, const Nodes& par, int S, int mode, int goal_len,
                     const std::vector<u64>& targets, Stats& st) {
    const int N = static_cast<int>(par.size()) - S;
    const bool tail = mode >= 1;
    pr.set(par);
    Params P;
    random_params(X, P, !tail);
    std::vector<std::vector<int>> ch(par.size());
    for (int i = S; i < static_cast<int>(par.size()); ++i) if (par[i].a >= 0) {
        ch[par[i].a].push_back(i); if (par[i].b != par[i].a) ch[par[i].b].push_back(i);
    }
    B.reset();
    std::vector<int> keep_ids, suffix;
    std::vector<u64> U;
    int forced = 0;
    if (mode == 2) {
        // Private support cone of a connected cluster of targets (LCB-BP style region).
        std::vector<int> tn;
        for (int i = S; i < static_cast<int>(par.size()); ++i) if (X.tset.get(par[i].v) >= 0) tn.push_back(i);
        const int T = static_cast<int>(tn.size());
        if (T == 0) return {};
        const int Wd = (T + 63) / 64;
        std::vector<u64> db(par.size() * Wd, 0);
        for (int k = 0; k < T; ++k) db[tn[k] * Wd + k / 64] |= 1ULL << (k % 64);
        for (int i = static_cast<int>(par.size()) - 1; i >= S; --i) {
            if (par[i].a < 0) continue;
            for (int p2 : {par[i].a, par[i].b}) if (p2 >= S) for (int w = 0; w < Wd; ++w) db[p2 * Wd + w] |= db[i * Wd + w];
        }
        std::vector<int> co(T * T, 0);
        std::vector<int> bits;
        for (int i = S; i < static_cast<int>(par.size()); ++i) {
            bits.clear();
            for (int k = 0; k < T; ++k) if (db[i * Wd + k / 64] >> (k % 64) & 1) bits.push_back(k);
            for (int x : bits) for (int y : bits) co[x * T + y]++;
        }
        const double frac = st.region_lo + (st.region_hi - st.region_lo) * X.rng.next_f64();
        const int goal_rm = std::max(4, static_cast<int>(frac * N));
        std::vector<u64> open(Wd, 0);
        std::vector<uint8_t> isopen(T, 0);
        int seedt = X.rng.next_int(T);
        isopen[seedt] = 1; open[seedt / 64] |= 1ULL << (seedt % 64);
        auto priv_count = [&]() {
            int c = 0;
            for (int i = S; i < static_cast<int>(par.size()); ++i) {
                bool sub = true;
                for (int w = 0; w < Wd && sub; ++w) if (db[i * Wd + w] & ~open[w]) sub = false;
                c += sub;
            }
            return c;
        };
        int pc = priv_count();
        const double nz = 0.5 * X.rng.next_f64();
        while (pc < goal_rm) {
            int bt = -1; double bs = -1e18;
            for (int t = 0; t < T; ++t) {
                if (isopen[t]) continue;
                double sc = 0;
                for (int o = 0; o < T; ++o) if (isopen[o]) sc += co[o * T + t];
                sc = sc / std::max(1, co[t * T + t]) + nz * X.rng.next_f64() * 2.0;
                if (sc > bs) { bs = sc; bt = t; }
            }
            if (bt < 0) break;
            isopen[bt] = 1; open[bt / 64] |= 1ULL << (bt % 64);
            pc = priv_count();
        }
        int nopen = 0;
        for (int i = S; i < static_cast<int>(par.size()); ++i) {
            bool sub = true;
            for (int w = 0; w < Wd && sub; ++w) if (db[i * Wd + w] & ~open[w]) sub = false;
            if (!sub) keep_ids.push_back(i);
        }
        for (int t = 0; t < T; ++t) if (isopen[t]) { U.push_back(par[tn[t]].v); ++nopen; }
        st.sum_region_rm += pc; st.sum_region_targets += nopen; ++st.region_moves;
    } else if (tail) {
        const double frac = 0.35 + 0.15 * X.rng.next_f64();
        const int rcmin = (X.rng.next_f64() < 0.5) ? 3 : 4;
        const double kf = 0.40 + 0.30 * X.rng.next_f64();
        std::vector<int> hubs;
        for (int i = S; i < static_cast<int>(par.size()); ++i)
            if ((i - S) < frac * N && static_cast<int>(ch[i].size()) >= rcmin) hubs.push_back(i);
        std::vector<int> H;
        for (int h : hubs) if (X.rng.next_f64() < kf) H.push_back(h);
        if (H.empty() && !hubs.empty()) H.push_back(hubs[X.rng.next_int(static_cast<int>(hubs.size()))]);
        if (!hubs.empty()) st.sum_hubs_kept_frac += static_cast<double>(H.size()) / hubs.size();
        std::vector<uint8_t> in(par.size(), 0);
        std::vector<int> stk(H.begin(), H.end());
        while (!stk.empty()) {
            int u = stk.back(); stk.pop_back();
            if (u < S || in[u]) continue;
            in[u] = 1;
            if (par[u].a >= 0) { stk.push_back(par[u].a); stk.push_back(par[u].b); }
        }
        for (int i = S; i < static_cast<int>(par.size()); ++i) if (in[i]) keep_ids.push_back(i);
        U = targets;
    } else {
        const int w = 4 + X.rng.next_int(7);
        std::vector<uint8_t> inR(par.size(), 0);
        std::vector<int> Rl;
        if (N > 0) {
            int s0 = S + X.rng.next_int(N);
            std::vector<int> fr{s0}; inR[s0] = 1; Rl.push_back(s0);
            while (static_cast<int>(Rl.size()) < w && !fr.empty()) {
                int k = X.rng.next_int(static_cast<int>(fr.size()));
                int u = fr[k];
                std::vector<int> fresh;
                if (par[u].a >= S && !inR[par[u].a]) fresh.push_back(par[u].a);
                if (par[u].b >= S && !inR[par[u].b]) fresh.push_back(par[u].b);
                for (int c : ch[u]) if (!inR[c]) fresh.push_back(c);
                if (fresh.empty()) { fr[k] = fr.back(); fr.pop_back(); continue; }
                int x = fresh[X.rng.next_int(static_cast<int>(fresh.size()))];
                inR[x] = 1; Rl.push_back(x); fr.push_back(x);
            }
        }
        std::vector<uint8_t> desc(par.size(), 0);
        for (int i = S; i < static_cast<int>(par.size()); ++i)
            if (!inR[i] && par[i].a >= 0 && (inR[par[i].a] || inR[par[i].b] || desc[par[i].a] || desc[par[i].b])) desc[i] = 1;
        for (int i = S; i < static_cast<int>(par.size()); ++i) {
            if (desc[i]) suffix.push_back(i);
            else if (!inR[i]) keep_ids.push_back(i);
        }
        VMap uset(8);
        for (int r : Rl) {
            bool need = X.tset.get(par[r].v) >= 0;
            for (int c : ch[r]) if (desc[c]) need = true;
            if (need && uset.put(par[r].v, 1)) U.push_back(par[r].v);
        }
    }
    for (int i = 0; i < S; ++i) {  // starts keep register alignment even when values repeat
        B.nodes.push_back({par[i].v, -1, -1, Op::Add});
        if (B.pool.put(par[i].v, i)) for (int p = 0; p <= i; ++p) B.pair(i, p);
    }
    for (int id : keep_ids) {
        const Node& n = par[id];
        if (n.a < 0) { B.add(1, 0, 0, Op::Div); continue; }
        B.add(n.v, B.pool.get(par[n.a].v), B.pool.get(par[n.b].v), n.op);
    }
    const int cone_ops = static_cast<int>(B.nodes.size()) - S;
    if (tail && X.rng.next_f64() < 0.5 && cone_ops > 0) {
        int m = 1 + X.rng.next_int(3);
        for (int k = 0; k < m && !B.e1.empty(); ++k) {
            const E1Rec r = B.e1[X.rng.next_int(static_cast<int>(B.e1.size()))];
            if (B.pool.get(r.v) >= 0 || (r.a < S && r.b < S)) continue;
            B.add(r.v, r.a, r.b, r.op);
            ++forced;
        }
    }
    if (tail) st.sum_cone += cone_ops;
    const int budget = goal_len - (cone_ops + forced) - static_cast<int>(suffix.size());
    if (budget <= 0) return {};
    int ops = 0;
    if (!construct(X, B, U, budget, &pr, P, ops, st.fallbacks)) return {};
    Nodes cand = assemble(B, par, suffix);
    if (cand.empty()) return {};
    int rm = 0;
    cand = polish(X, cand, S, X.rng, rm);
    st.polish_removed += rm;
    if (tail) st.sum_rebuild += ops;
    if (static_cast<int>(cand.size()) - S > goal_len) return {};
    return cand;
}

struct Result { long long chain_used = 0, parent_used = 0; int init_len = 0, best_len = 0, peak = 0, init_peak = 0; Program best; Stats st; double secs = 0; double best_jacc = 1; };

struct RunOpts { double region_lo = 0.25, region_hi = 0.55; int region_over = 3; double seconds = 15; int slack = 2; double tail_over = 0.20; double burst_lo = 0.4, burst_hi = 2.0; int stag = 600; };

static Result run_puzzle(const Puzzle& pz, const Program& init, const std::string& arm, uint64_t seed, const RunOpts& O) {
    Result R;
    Ctx X; X.pz = &pz; X.lim = pz.value_limit; X.rng.reseed(seed);
    for (u64 t : pz.targets) X.tset.put(t, 1);
    const int S = static_cast<int>(pz.starting_values.size());
    auto ex = extract_value_dag(pz, init, true);
    Nodes p0 = nodes_from_dag(ex.dag);
    auto rep0 = verify_program_exact(pz, init);
    R.init_len = static_cast<int>(init.size());
    R.init_peak = rep0.peak_live_regs;
    R.best_len = R.init_len; R.best = init; R.peak = rep0.peak_live_regs;
    const auto t0 = Clock::now();
    auto elapsed = [&]() { return std::chrono::duration<double>(Clock::now() - t0).count(); };
    {
        int rm = 0; Rng r2(seed ^ 77);
        Nodes q = polish(X, p0, S, r2, rm);
        const int L = static_cast<int>(q.size()) - S;
        if (L < R.best_len) {
            auto so = schedule(X, q, S, seed, 2.0);
            ++R.st.sched_calls;
            if (so.ok) { R.best_len = L; R.best = so.prog; R.peak = so.peak; p0 = q; ++R.st.improved; }
        }
    }
    const std::vector<u64> inter0 = inter_set(X, p0, S);
    std::vector<Member> arch;
    arch.push_back({p0, static_cast<int>(p0.size()) - S, inter0});
    Builder B; B.lim = X.lim;
    ParentRef pr;
    std::vector<u64> targets(pz.targets.begin(), pz.targets.end());
    std::sort(targets.begin(), targets.end());
    targets.erase(std::unique(targets.begin(), targets.end()), targets.end());
    const int tmode = arm == "tail" ? 1 : arm == "region" ? 2 : arm == "mix" ? 3 : 0;
    const bool tail_arm = tmode != 0;
    R.st.region_lo = O.region_lo; R.st.region_hi = O.region_hi;

    auto pick_member = [&]() -> int {
        int bl = 1 << 30;
        for (auto& a : arch) bl = std::min(bl, a.len);
        std::vector<int> bm;
        for (int i = 0; i < static_cast<int>(arch.size()); ++i) if (arch[i].len == bl) bm.push_back(i);
        if (X.rng.next_f64() < 0.6) return bm[X.rng.next_int(static_cast<int>(bm.size()))];
        return X.rng.next_int(static_cast<int>(arch.size()));
    };
    auto consider = [&](const Nodes& cand) {
        const int L = static_cast<int>(cand.size()) - S;
        ++R.st.complete;
        if (L <= R.best_len) ++R.st.within0;
        if (L <= R.best_len + 2) ++R.st.within2;
        auto inter = inter_set(X, cand, S);
        const double j0 = jaccard(inter, inter0);
        if (L <= R.best_len + 2 && j0 < 0.40) ++R.st.novel;
        R.st.sum_j0 += j0;
        if (L <= R.best_len + 2) R.st.min_j0_w2 = std::min(R.st.min_j0_w2, j0);
        R.st.best_unsched = std::min(R.st.best_unsched, L);
        if (L < R.best_len) {
            auto so = schedule(X, cand, S, seed + R.st.iters, 3.0);
            ++R.st.sched_calls;
            if (so.ok) {
                R.best_len = L; R.best = so.prog; R.peak = so.peak; R.best_jacc = j0;
                ++R.st.improved;
                std::cerr << "[" << pz.id << "] " << arm << " improved -> " << L << " peak " << so.peak
                          << " jacc " << j0 << " t=" << elapsed() << "\n";
            } else {
                ++R.st.peak_fail;
            }
        }
        if (L > R.best_len + O.slack) return;
        int bl = 1 << 30;
        for (auto& a : arch) bl = std::min(bl, a.len);
        double mj = 0; int most = -1;
        for (int i = 0; i < static_cast<int>(arch.size()); ++i) {
            double j = jaccard(inter, arch[i].inter);
            if (j > mj) { mj = j; most = i; }
        }
        const double thr = (L <= bl) ? 0.90 : 0.40;
        if (mj < thr) {
            arch.push_back({cand, L, std::move(inter)});
            if (arch.size() > 12) {
                int worst = 1;
                for (int i = 1; i < static_cast<int>(arch.size()); ++i) if (arch[i].len > arch[worst].len) worst = i;
                arch.erase(arch.begin() + worst);
            }
        } else if (most >= 0 && L < arch[most].len) {
            arch[most] = {cand, L, std::move(inter)};
        }
    };
    // Local walk: accept equal-length moves (plateau drift), stop on time or stagnation.
    auto local_walk = [&](Nodes cur, double until, int stag) -> Nodes {
        int curL = static_cast<int>(cur.size()) - S, since = 0;
        while (elapsed() < until && since < stag) {
            ++R.st.local_moves;
            Nodes n = do_move(X, B, pr, cur, S, false, curL, targets, R.st);
            ++since;
            if (n.empty()) continue;
            ++R.st.local_ok;
            const int nL = static_cast<int>(n.size()) - S;
            if (nL < curL) { R.st.local_gain += curL - nL; since = 0; curL = nL; }
            cur = std::move(n);
        }
        return cur;
    };

    while (elapsed() < O.seconds) {
        ++R.st.iters;
        const Nodes par = arch[pick_member()].nd;
        if (tail_arm) {
            ++R.st.tail_moves;
            const int over = static_cast<int>(O.tail_over * R.best_len * X.rng.next_f64());
            const int mode = (tmode == 3) ? (X.rng.next_f64() < 0.7 ? 2 : 1) : tmode;
            const int ov = (mode == 2) ? X.rng.next_int(O.region_over + 1) : over;
            Nodes cand = do_move(X, B, pr, par, S, mode, R.best_len + ov, targets, R.st);
            if (cand.empty()) continue;
            ++R.st.tail_ok;
            const int raw = static_cast<int>(cand.size()) - S;
            R.st.sum_raw_tail += raw;
            R.st.best_raw_tail = std::min(R.st.best_raw_tail, raw);
            const double bt = O.burst_lo + (O.burst_hi - O.burst_lo) * X.rng.next_f64();
            cand = local_walk(std::move(cand), std::min(O.seconds, elapsed() + bt), O.stag);
            R.st.sum_after_burst += static_cast<int>(cand.size()) - S;
            consider(cand);
        } else {
            const double bt = O.burst_lo + (O.burst_hi - O.burst_lo) * X.rng.next_f64();
            Nodes cand = local_walk(par, std::min(O.seconds, elapsed() + bt), O.stag);
            consider(cand);
        }
    }
    R.secs = elapsed();
    R.chain_used = X.chain_used; R.parent_used = X.parent_used;
    return R;
}

int main(int argc, char** argv) {
    std::string puzzles, init, ids, arm = "tail", out_jsonl, out_csv;
    RunOpts O; uint64_t seed = 1;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto nx = [&]() { if (i + 1 >= argc) { std::cerr << "missing value for " << a << "\n"; std::exit(2); } return std::string(argv[++i]); };
        if (a == "--puzzles") puzzles = nx();
        else if (a == "--init") init = nx();
        else if (a == "--ids") ids = nx();
        else if (a == "--arm") arm = nx();
        else if (a == "--seconds") O.seconds = std::stod(nx());
        else if (a == "--tail-over") O.tail_over = std::stod(nx());
        else if (a == "--burst-lo") O.burst_lo = std::stod(nx());
        else if (a == "--burst-hi") O.burst_hi = std::stod(nx());
        else if (a == "--stag") O.stag = std::stoi(nx());
        else if (a == "--anti") g_anti = std::stod(nx());
        else if (a == "--region-lo") O.region_lo = std::stod(nx());
        else if (a == "--region-hi") O.region_hi = std::stod(nx());
        else if (a == "--region-over") O.region_over = std::stoi(nx());
        else if (a == "--seed") seed = std::stoull(nx());
        else if (a == "--slack") O.slack = std::stoi(nx());
        else if (a == "--out-jsonl") out_jsonl = nx();
        else if (a == "--out-csv") out_csv = nx();
        else { std::cerr << "unknown arg " << a << "\n"; return 2; }
    }
    if (arm != "tail" && arm != "local" && arm != "region" && arm != "mix") { std::cerr << "arm must be tail|local|region|mix\n"; return 2; }
    auto P = load_puzzles_csv(puzzles);
    auto I = load_programs_csv(init);
    std::vector<std::string> idl;
    { std::stringstream ss(ids); std::string x; while (std::getline(ss, x, ',')) if (!x.empty()) idl.push_back(x); }
    std::ofstream js(out_jsonl, std::ios::app);
    std::ofstream cs;
    if (!out_csv.empty()) { cs.open(out_csv); cs << "id,program\n"; }
    for (size_t k = 0; k < idl.size(); ++k) {
        const auto& id = idl[k];
        auto pit = P.find(id); auto iit = I.find(id);
        if (pit == P.end() || iit == I.end()) { std::cerr << "missing " << id << "\n"; continue; }
        auto rep = verify_program_exact(pit->second, iit->second);
        if (!rep.valid) { std::cerr << "invalid init " << id << ": " << rep.error << "\n"; continue; }
        Result R = run_puzzle(pit->second, iit->second, arm, seed + 1000003ULL * k, O);
        auto fin = verify_program_exact(pit->second, R.best);
        const bool improved = fin.valid && fin.peak_live_regs <= pit->second.registers && R.best_len < R.init_len;
        const auto& s = R.st;
        js << "{\"id\":\"" << id << "\",\"arm\":\"" << arm << "\",\"init_len\":" << R.init_len
           << ",\"init_peak\":" << R.init_peak << ",\"best_len\":" << (improved ? R.best_len : R.init_len)
           << ",\"peak\":" << (improved ? fin.peak_live_regs : R.init_peak) << ",\"improved\":" << (improved ? "true" : "false")
           << ",\"best_unsched\":" << (s.best_unsched == (1 << 30) ? -1 : s.best_unsched)
           << ",\"iters\":" << s.iters << ",\"complete\":" << s.complete << ",\"within0\":" << s.within0
           << ",\"within2\":" << s.within2 << ",\"novel\":" << s.novel << ",\"improvements\":" << s.improved
           << ",\"peak_fail\":" << s.peak_fail << ",\"fallbacks\":" << s.fallbacks << ",\"polish_removed\":" << s.polish_removed
           << ",\"avg_cone\":" << (s.iters ? s.sum_cone / s.iters : 0) << ",\"avg_rebuild\":" << (s.tail_ok ? s.sum_rebuild / s.tail_ok : 0)
           << ",\"avg_hub_keep\":" << (s.iters ? s.sum_hubs_kept_frac / s.iters : 0) << ",\"jacc\":" << R.best_jacc
           << ",\"chain_used\":" << R.chain_used << ",\"parent_used\":" << R.parent_used << ",\"tail_moves\":" << s.tail_moves << ",\"tail_ok\":" << s.tail_ok << ",\"best_raw_tail\":" << (s.best_raw_tail == (1 << 30) ? -1 : s.best_raw_tail) << ",\"avg_raw_tail\":" << (s.tail_ok ? s.sum_raw_tail / s.tail_ok : 0) << ",\"avg_after_burst\":" << (s.tail_ok ? s.sum_after_burst / s.tail_ok : 0) << ",\"avg_j0\":" << (s.complete ? s.sum_j0 / s.complete : 1) << ",\"min_j0_w2\":" << s.min_j0_w2 << ",\"region_moves\":" << s.region_moves << ",\"avg_region_rm\":" << (s.region_moves ? s.sum_region_rm / s.region_moves : 0) << ",\"avg_region_targets\":" << (s.region_moves ? s.sum_region_targets / s.region_moves : 0) << ",\"local_moves\":" << s.local_moves << ",\"local_ok\":" << s.local_ok << ",\"local_gain\":" << s.local_gain << ",\"secs\":" << R.secs << ",\"seed\":" << seed;
        if (improved) js << ",\"program\":" << serialize_program(R.best);
        js << "}\n";
        js.flush();
        if (cs.is_open()) cs << id << "," << csv_escape(serialize_program(improved ? R.best : iit->second)) << "\n";
        std::cerr << id << " " << arm << " " << R.init_len << " -> " << (improved ? R.best_len : R.init_len)
                  << " iters " << s.iters << " complete " << s.complete << " within0 " << s.within0
                  << " within2 " << s.within2 << " novel " << s.novel << " best_unsched " << s.best_unsched << "\n";
    }
    return 0;
}
