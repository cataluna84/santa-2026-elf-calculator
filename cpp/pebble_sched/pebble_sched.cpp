// Register-bounded scheduling with recomputation, by annealing over instruction sequences.
// Every derivation a(op)b=c inside the current value set is an allowed recipe; the set itself
// drifts by re-association, u=(x.z).w -> u=z.(x.w), which keeps the length.
// Sequence items may repeat a value; an operand reads the latest earlier instance.
//   pebble_sched SECONDS THREADS SEED OUTDIR JOB...
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include <omp.h>
using u64 = uint64_t;
__extension__ using u128 = unsigned __int128;
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
struct Rng {
  u64 s;
  u64 next() { s += 0x9e3779b97f4a7c15ULL; u64 z = s; z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL; z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL; return z ^ (z >> 31); }
  int below(int n) { return (int)(((next() >> 32) * (u64)n) >> 32); }
  double u() { return (double)(next() >> 11) * 0x1.0p-53; }
};
struct Ins { char op; int i, j, d; };
struct Job { int head = 0; std::string id; u64 L = 0; int R = 48; std::vector<u64> st, tg; std::vector<Ins> prog; };
struct It { int16_t v, a, b; };
constexpr int MAXM = 640;
constexpr int MAXV = 1024;

static bool readJob(const std::string& path, Job& J) {
  std::ifstream f(path);
  std::string s;
  if (!std::getline(f, J.id)) return false;
  u64 x;
  std::getline(f, s); { std::istringstream q(s); q >> J.L >> J.R; }
  std::getline(f, s); { std::istringstream q(s); while (q >> x) J.st.push_back(x); }
  std::getline(f, s); { std::istringstream q(s); while (q >> x) J.tg.push_back(x); }
  std::getline(f, s);
  std::istringstream q(s);
  std::string t;
  while (std::getline(q, t, ';')) { std::istringstream z(t); Ins i{}; if (z >> i.op >> i.i >> i.j >> i.d) J.prog.push_back(i); }
  // optional: length to beat, when the stored program needs more than R registers
  J.head = (int)J.prog.size();
  if (std::getline(f, s)) { std::istringstream z(s); int h; if (z >> h) J.head = h; }
  return !J.prog.empty();
}
static u64 ev(char op, u64 a, u64 b, u64 L) {
  u128 r = op == '+' ? (u128)a + b : op == '-' ? (a > b ? a - b : 0) : op == '*' ? (u128)a * b : (b && a % b == 0 ? a / b : 0);
  return r >= 1 && r <= L ? (u64)r : 0;
}

struct Model {
  const Job& J;
  std::vector<u64> val;
  std::vector<uint8_t> isS, isT;
  std::vector<std::vector<std::pair<int16_t, int16_t>>> rec;
  std::vector<It> init;
  int distinct = 0;
  bool ok = false;
  explicit Model(const Job& j) : J(j) {
    std::unordered_map<u64, int> id;
    auto get = [&](u64 v) { auto [it, n] = id.emplace(v, (int)val.size()); if (n) { val.push_back(v); isS.push_back(0); isT.push_back(0); } return it->second; };
    std::vector<int> reg(1024, -1);
    for (size_t i = 0; i < J.st.size(); ++i) { reg[i] = get(J.st[i]); isS[reg[i]] = 1; }
    for (auto& p : J.prog) {
      const int a = reg[p.i], b = reg[p.j];
      const u64 v = ev(p.op, val[a], val[b], J.L);
      if (!v) return;
      const int c = get(v);
      reg[p.d] = c;
      init.push_back({(int16_t)c, (int16_t)a, (int16_t)b});
    }
    for (u64 t : J.tg) { auto it = id.find(t); if (it == id.end()) return; if (!isS[it->second]) isT[it->second] = 1; }
    const int n = (int)val.size();
    rec.resize(n);
    auto add = [&](u64 v, int a, int b) { auto it = v ? id.find(v) : id.end(); if (it == id.end() || it->second == a || it->second == b) return; rec[it->second].push_back({(int16_t)a, (int16_t)b}); };
    for (int a = 0; a < n; ++a) for (int b = a; b < n; ++b) {
      const u64 x = std::max(val[a], val[b]), y = std::min(val[a], val[b]);
      add(ev('+', x, y, J.L), a, b); add(ev('-', x, y, J.L), a, b); add(ev('*', x, y, J.L), a, b); add(ev('/', x, y, J.L), a, b);
    }
    std::unordered_set<int> u; for (auto& q : init) if (!isS[q.v]) u.insert(q.v);
    distinct = (int)u.size();
    ok = true;
  }
};

struct Search {
  const Model& M;
  Rng rng;
  int R, n;
  It s[MAXM], c[MAXM], best[MAXM];
  int m = 0, bestm = 0, cm = 0;
  int16_t lv[MAXM], clv[MAXM];
  uint8_t live[MAXV]{}, seen[MAXV]{};
  std::vector<u64> val; std::vector<uint8_t> isS, isT;
  std::vector<std::vector<std::pair<int16_t, int16_t>>> rec;
  std::unordered_map<u64, int> id;
  bool fresh = false; It fy{}, fu{}; bool reorder = false; bool rotate = true; long rot = 0;
  double w[MAXV + 1];
  int cap = 0; double lenPen = 3; bool hardCap = false;
  Search(const Model& mo, u64 seed) : M(mo), rng{seed}, R(mo.J.R), n((int)mo.val.size()), val(mo.val), isS(mo.isS), isT(mo.isT), rec(mo.rec) {
    val.resize(MAXV); isS.resize(MAXV); isT.resize(MAXV); rec.resize(MAXV);
    for (int i = 0; i < n; ++i) id[val[i]] = i;
    for (int l = 0; l <= MAXV; ++l) w[l] = l <= R ? 0.02 * std::max(0, l - (R - 4)) : 0.08 + 1.0 * (l - R) + 0.15 * (l - R) * (l - R);
  }
  // Drop values no longer in the sequence and list every recipe among the rest.
  void rebuild() {
    std::vector<int> mp(n, -1);
    std::vector<uint8_t> use(n, 0);
    for (int i = 0; i < n; ++i) use[i] = isS[i] || isT[i];
    for (int t = 0; t < m; ++t) use[s[t].v] = use[s[t].a] = use[s[t].b] = 1;
    int k = 0;
    id.clear();
    for (int i = 0; i < n; ++i) if (use[i]) { mp[i] = k; val[k] = val[i]; isS[k] = isS[i]; isT[k] = isT[i]; id[val[k]] = k; ++k; }
    n = k;
    for (int t = 0; t < m; ++t) s[t] = {(int16_t)mp[s[t].v], (int16_t)mp[s[t].a], (int16_t)mp[s[t].b]};
    for (int i = 0; i < n; ++i) rec[i].clear();
    auto add = [&](u64 v, int x, int y) { if (!v) return; auto it = id.find(v); if (it == id.end() || it->second == x || it->second == y) return; rec[it->second].push_back({(int16_t)x, (int16_t)y}); };
    for (int x = 0; x < n; ++x) for (int y = x; y < n; ++y) {
      const u64 g = std::max(val[x], val[y]), h = std::min(val[x], val[y]);
      add(ev('+', g, h, M.J.L), x, y); add(ev('-', g, h, M.J.L), x, y); add(ev('*', g, h, M.J.L), x, y);
      if (h != 1 && g % h == 0) add(g / h, x, y);
    }
  }
  u64 comb(int o, u64 x, u64 y) const { if (x < y) std::swap(x, y); return ev("+-*/"[o], x, y, M.J.L); }
  bool rotateMove() {
    const int p = rng.below(cm);
    int v = c[p].a, w0 = c[p].b;
    if (rng.below(2)) std::swap(v, w0);
    if (v == w0 || isS[v] || isT[v]) return false;
    int q = -1;
    for (int t = 0; t < cm; ++t) {
      if (t != p && (c[t].a == v || c[t].b == v)) return false;
      if (c[t].v == v) { if (q >= 0) return false; q = t; }
    }
    if (q < 0 || q > p) return false;
    int x = c[q].a, z = c[q].b;
    if (rng.below(2)) std::swap(x, z);
    const u64 u = val[c[p].v];
    const int o0 = rng.below(4);
    for (int k = 0; k < 4; ++k) {
      const u64 y = comb((o0 + k) & 3, val[x], val[w0]);
      if (!y || y == val[v] || y == u) continue;
      bool ok = false;
      for (int o = 0; o < 4 && !ok; ++o) ok = comb(o, y, val[z]) == u;
      if (!ok) continue;
      auto it = id.find(y);
      int yi;
      if (it == id.end()) { if (n >= 1000) return false; yi = n; val[yi] = y; isS[yi] = isT[yi] = 0; rec[yi].clear(); ++n; fresh = true; fy = {(int16_t)yi, (int16_t)x, (int16_t)w0}; }
      else yi = it->second;
      c[p] = {c[p].v, (int16_t)z, (int16_t)yi};
      fu = c[p];
      bool have = isS[yi];
      for (int t = 0; t < p && !have; ++t) have = c[t].v == yi;
      if (have) { removeAt(q); return true; }
      const It ny{(int16_t)yi, (int16_t)x, (int16_t)w0};
      if (rng.below(2)) c[q] = ny;
      else { const int at = rng.below(2) ? p - 1 : q + rng.below(p - q); std::memmove(c + q, c + q + 1, sizeof(It) * (at - q)); c[at] = ny; }
      return true;
    }
    return false;
  }
  // cost of a sequence, or <0 when an operand is read before any definition; over = overflow units
  double eval(const It* q, int k, int16_t* L, int& over) {
    std::memset(live, 0, n);
    int cnt = 0; double cost = 0; over = 0;
    for (int t = k - 1; t >= 0; --t) {
      const It x = q[t];
      int l = cnt;
      if (live[x.v]) { live[x.v] = 0; --cnt; } else ++l;
      L[t] = (int16_t)l; cost += w[l]; if (l > R) over += l - R;
      if (!live[x.a]) { live[x.a] = 1; ++cnt; }
      if (!live[x.b]) { live[x.b] = 1; ++cnt; }
    }
    for (int v = 0; v < n; ++v) if (live[v] && !isS[v]) return -1;
    if (cnt > R) over += cnt - R;
    cost += w[cnt];
    if (k > cap) cost += lenPen * (k - cap);
    return cost;
  }
  void clean(It* q, int& k) const {  // drop items nobody reads that are not a needed target instance
    for (bool ch = true; ch;) {
      ch = false;
      std::vector<uint8_t> lf(n, 0), tdone(n, 0), keep(k, 0);
      std::vector<int> cntv(n, 0);
      for (int t = 0; t < k; ++t) ++cntv[q[t].v];
      for (int t = k - 1; t >= 0; --t) {
        if (lf[q[t].v]) keep[t] = 1;
        else if (isT[q[t].v] && cntv[q[t].v] == 1) keep[t] = 1;
        else { --cntv[q[t].v]; ch = true; continue; }
        lf[q[t].v] = 0; lf[q[t].a] = 1; lf[q[t].b] = 1;
      }
      int j = 0;
      for (int t = 0; t < k; ++t) if (keep[t]) q[j++] = q[t];
      k = j;
    }
  }
  void removeAt(int p) { std::memmove(c + p, c + p + 1, sizeof(It) * (cm - p - 1)); --cm; }
  void insertAt(int p, It x) { std::memmove(c + p + 1, c + p, sizeof(It) * (cm - p)); c[p] = x; ++cm; }
  int cntOf(int v) const { int k = 0; for (int t = 0; t < cm; ++t) k += c[t].v == v; return k; }
  bool removable(int p) const { const int v = c[p].v; for (int t = 0; t < cm; ++t) if (t != p && c[t].v == v) return true; return isS[v]; }
  int hot() {  // random overflowing time, else random time
    for (int k = 0; k < 24; ++k) { const int t = rng.below(m); if (lv[t] > R) return t; }
    return rng.below(m);
  }
  void slide(int p) {
    const It x = c[p];
    int lo = p, hi = p;
    while (lo > 0 && c[lo - 1].v != x.a && c[lo - 1].v != x.b && c[lo - 1].v != x.v) --lo;
    while (hi + 1 < cm && c[hi + 1].a != x.v && c[hi + 1].b != x.v && c[hi + 1].v != x.v) ++hi;
    if (lo == hi) return;
    int q;
    const int r = rng.below(8);
    if (r == 0) q = lo; else if (r == 1) q = hi; else if (r < 5) q = std::clamp(p + rng.below(17) - 8, lo, hi); else q = lo + rng.below(hi - lo + 1);
    if (q < p) std::memmove(c + q + 1, c + q, sizeof(It) * (p - q)); else if (q > p) std::memmove(c + p, c + p + 1, sizeof(It) * (q - p));
    c[q] = x;
  }
  bool addDup() {
    const int t = hot();
    for (int k = 0; k < 24; ++k) {
      const int p = t + 1 + rng.below(std::max(1, m - t - 1));
      if (p >= cm) return false;
      const int u = rng.below(2) ? c[p].a : c[p].b;
      if (rec[u].empty()) continue;
      bool used = false;
      for (int z = std::min(t, cm - 1); z < p && !used; ++z) used = c[z].v == u || c[z].a == u || c[z].b == u;
      if (used) continue;
      const auto& r = rec[u][rng.below((int)rec[u].size())];
      insertAt(p, {(int16_t)u, r.first, r.second});
      return true;
    }
    return false;
  }
  bool dropDup() {
    int pick = -1, k = 0;
    static thread_local int cv[MAXV], rd[MAXV];
    std::memset(cv, 0, sizeof(int) * n);
    std::memset(rd, 0, sizeof(int) * n);
    for (int t = 0; t < cm; ++t) { ++cv[c[t].v]; ++rd[c[t].a]; ++rd[c[t].b]; }
    for (int t = 0; t < cm; ++t) {
      const int v = c[t].v;
      if (!rd[v] && !isT[v]) { removeAt(t); return true; }
      if ((cv[v] > 1 || isS[v]) && rng.below(++k) == 0) pick = t;
    }
    if (pick < 0) return false;
    removeAt(pick);
    return true;
  }
  void block() {
    const int len = 2 + rng.below(rng.below(2) ? 6 : 30);
    if (len + 2 >= cm) return;
    const int p = rng.below(cm - len), q = std::clamp(p + rng.below(81) - 40, 0, cm - len);
    if (q < p) std::rotate(c + q, c + p, c + p + len); else if (q > p) std::rotate(c + p, c + p + len, c + q + len);
  }
  void cone(int p) {  // pull an item's private feeders down next to it
    std::memset(seen, 0, n);
    static thread_local It keep[MAXM], mv[MAXM];
    int nk = 0, nm = 0;
    const int lo = std::max(0, p - 10 - rng.below(120));
    std::vector<uint8_t>& usedLater = tmp; usedLater.assign(n, 0);
    seen[c[p].a] = seen[c[p].b] = 1;
    mv[nm++] = c[p];
    for (int t = p - 1; t >= lo; --t) {
      const It x = c[t];
      if (seen[x.v] && !usedLater[x.v] && nm < 40) { mv[nm++] = x; seen[x.a] = seen[x.b] = 1; }
      else { keep[nk++] = x; usedLater[x.a] = usedLater[x.b] = 1; }
    }
    if (nm < 2) return;
    int o = lo;
    if (rng.below(2)) { for (int i = nk - 1; i >= 0; --i) c[o++] = keep[i]; for (int i = nm - 1; i >= 0; --i) c[o++] = mv[i]; }
    else {  // or lift the whole cone up as early as its inputs allow
      for (int i = nm - 1; i >= 0; --i) c[o++] = mv[i];
      for (int i = nk - 1; i >= 0; --i) c[o++] = keep[i];
    }
  }
  std::vector<uint8_t> tmp;

  // Minimise overflow with at most `cap` instructions. Returns true once overflow is zero.
  bool anneal(double T0, double T1, double secs, double hard, long& its) {
    int over;
    double cur = eval(s, m, lv, over);
    const double t0 = now();
    double T = T0;
    double bc = 1e18;
    for (long it = 0;; ++it) {
      if ((it & 255) == 0) {
        const double t = now();
        if (t - t0 > secs || t > hard) { if (fresh) { fresh = false; --n; } its += it; return false; }
        T = T0 * std::pow(T1 / T0, (t - t0) / secs);
      }
      if (fresh) { fresh = false; --n; }
      if (rotate && (n > 950 || it % 60000 == 0)) rebuild();
      cm = m; std::memcpy(c, s, sizeof(It) * m);
      const int r = rng.below(100);
      if (r < 12 && rotate) { if (!rotateMove()) continue; }
      else if (r < 55 || (reorder && r < 84)) slide(rng.below(4) ? rng.below(cm) : std::clamp(hot() + rng.below(31) - 15, 0, cm - 1));
      else if (r < 70) {
        const int p = rng.below(cm);
        const auto& q = rec[c[p].v];
        if (q.size() < 2) continue;
        const auto& z = q[rng.below((int)q.size())];
        c[p].a = z.first; c[p].b = z.second;
      } else if (r < 82) { const int top = cap + !hardCap; if (cm >= top && !dropDup()) continue; if (cm >= top || !addDup()) continue; }
      else if (r < 84) { if (!dropDup()) continue; }
      else if (r < 92) block();
      else cone(rng.below(cm));
      const double nc = eval(c, cm, clv, over);
      if (nc < 0) continue;
      if (nc <= cur || rng.u() < std::exp((cur - nc) / T)) {
        if (fresh) { fresh = false; ++rot; id[val[fy.v]] = fy.v; rec[fy.v].push_back({fy.a, fy.b}); rec[fu.v].push_back({fu.a, fu.b}); }
        cur = nc; m = cm; std::memcpy(s, c, sizeof(It) * cm); std::memcpy(lv, clv, sizeof(int16_t) * cm);
        if (nc < bc) bc = nc;
        if (over == 0 && m <= cap) { its += it; return true; }
      }
    }
  }
  bool emit(std::vector<Ins>& out) const {
    std::vector<int> last(m, -1), reg(n, -1);
    std::vector<int> lastUse(n, -1);
    std::vector<uint8_t> dieA(m, 0), dieB(m, 0), dead(m, 0);
    std::vector<uint8_t> lf(n, 0);
    for (int t = m - 1; t >= 0; --t) { dead[t] = !lf[s[t].v]; lf[s[t].v] = 0; dieA[t] = !lf[s[t].a]; dieB[t] = !lf[s[t].b]; lf[s[t].a] = lf[s[t].b] = 1; }
    std::vector<uint8_t> busy(R, 0);
    for (size_t i = 0; i < M.J.st.size(); ++i) { for (int v = 0; v < n; ++v) if (val[v] == M.J.st[i]) { if (reg[v] < 0 && lf[v]) { reg[v] = (int)i; busy[i] = 1; } } }
    out.clear();
    for (int t = 0; t < m; ++t) {
      int a = s[t].a, b = s[t].b;
      if (val[a] < val[b]) std::swap(a, b);
      const u64 v = val[s[t].v];
      char op = 0;
      for (char o : {'+', '-', '*', '/'}) if (ev(o, val[a], val[b], M.J.L) == v) { op = o; break; }
      if (!op || reg[a] < 0 || reg[b] < 0) return false;
      const int ra = reg[a], rb = reg[b];
      if (dieA[t]) { busy[reg[s[t].a]] = 0; }
      if (dieB[t]) { busy[reg[s[t].b]] = 0; }
      int d = 0; while (d < R && busy[d]) ++d;
      if (d == R) return false;
      if (!dead[t]) busy[d] = 1;
      reg[s[t].v] = d;
      out.push_back({op, ra, rb, d});
    }
    return true;
  }
};
static bool check(const Job& J, const std::vector<Ins>& p) {
  std::vector<u64> r(J.R, 0);
  std::unordered_set<u64> have(J.st.begin(), J.st.end());
  for (size_t i = 0; i < J.st.size(); ++i) r[i] = J.st[i];
  for (auto& q : p) { if (!r[q.i] || !r[q.j]) return false; const u64 v = ev(q.op, r[q.i], r[q.j], J.L); if (!v) return false; r[q.d] = v; have.insert(v); }
  for (u64 t : J.tg) if (!have.count(t)) return false;
  return true;
}

int main(int argc, char** argv) {
  if (argc == 2 && std::string(argv[1]) == "--test-live-boundary") {
    Job j;
    Model model(j);
    Search x(model, 1);
    x.n = MAXV;
    std::fill(x.isS.begin(), x.isS.end(), 1);
    // Reverse scan of a speculative candidate before operand validity is established.
    for (int t = 0; t < x.n / 2; ++t) x.s[t] = {0, int16_t(2 * t), int16_t(2 * t + 1)};
    int overflow = 0;
    x.cap = x.n / 2;
    double score = x.eval(x.s, x.cap, x.lv, overflow);
    double expected = x.w[x.n];
    for (int l = 1; l < x.n; l += 2) expected += x.w[l];
    if (x.lv[0] != x.n - 1 || !std::isfinite(score) || std::abs(score - expected) > 1e-4 ||
        x.w[x.n] < 1 || x.w[x.n] <= x.w[x.n - 1] || overflow <= 0) {
      return 1;
    }
    std::printf("boundary cnt=%d l=%d score=%.3f\n", x.n, x.lv[0], score);
    return 0;
  }
  if (argc < 6) { std::fprintf(stderr, "usage: pebble_sched SECONDS THREADS SEED OUTDIR JOB...\n"); return 2; }
  const double secs = std::atof(argv[1]);
  const int threads = std::atoi(argv[2]);
  const u64 seed = std::strtoull(argv[3], nullptr, 10);
  const std::string outd = argv[4];
  std::mutex mu;
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
  for (int k = 5; k < argc; ++k) {
    Job J;
    if (!readJob(argv[k], J)) { std::fprintf(stderr, "bad job %s\n", argv[k]); continue; }
    Model M(J);
    if (!M.ok || J.prog.size() >= MAXM - 8 || J.head >= MAXM - 8 || M.val.size() > 1000) { std::fprintf(stderr, "bad model %s\n", argv[k]); continue; }
    auto S = std::make_unique<Search>(M, seed * 1000003ULL + (u64)k);
    size_t nrec = 0; for (auto& r : M.rec) nrec += r.size();
    const double t0 = now(), hard = t0 + secs;
    int have = J.head;
    const char* mode_env = std::getenv("PEBBLE_MODE");
    const std::string mode = mode_env ? std::string(mode_env) : std::string();
    S->reorder = (mode == "reorder");
    if (!mode.empty()) {
      S->rotate = (mode == "regroup");
      if (mode == "recompute") {
        for (auto& a : S->rec) a.clear();
        for (It q : M.init) S->rec[q.v].emplace_back(q.a, q.b);
      }
    } else {
      S->rotate = !std::getenv("PEBBLE_NOROT");
    }
    if (const char* e = std::getenv("PEBBLE_LENPEN")) S->lenPen = std::atof(e);
    S->m = (int)M.init.size(); std::copy(M.init.begin(), M.init.end(), S->s);
    if (!S->reorder) S->clean(S->s, S->m);
    long its = 0; int rounds = 0; double tbest = 0; double leg = secs / 6;
    int over = 0;
    int minover = 1 << 30;
    auto save = [&](const std::vector<Ins>& p) {
      have = (int)p.size(); tbest = now() - t0;
      std::ofstream f(outd + "/" + J.id + ".out");
      f << J.id << "\n"; for (auto& q : p) f << q.op << ' ' << q.i << ' ' << q.j << ' ' << q.d << ';'; f << "\n";
    };
    // Every target is a starting value; the search moves need at least one instruction.
    if (S->m == 0 && have > 0) save({});
    while (S->m > 0 && now() < hard && have > 1) {
      S->cap = S->reorder ? S->m : have - 1;
      // Hard cap while a recomputation can be dropped; otherwise carry one extra op at a price.
      S->hardCap = false;
      while (S->m > S->cap) {
        int16_t L[MAXM]; int o; bool okd = false;
        for (int q = 0; q < 400 && !okd; ++q) { S->cm = S->m; std::memcpy(S->c, S->s, sizeof(It) * S->m); if (!S->dropDup()) break; okd = S->eval(S->c, S->cm, L, o) >= 0; }
        if (!okd) break;
        S->m = S->cm; std::memcpy(S->s, S->c, sizeof(It) * S->m);
      }
      S->hardCap = S->m <= S->cap;
      ++rounds;
      const bool win = S->anneal(rounds % 2 ? 1.5 : 0.7, 0.08, std::max(1.0, std::min(leg, hard - now())), hard, its);
      S->eval(S->s, S->m, S->lv, over); minover = std::min(minover, over);
      if (!win) continue;
      if (!S->reorder) S->clean(S->s, S->m);
      std::vector<Ins> p;
      if (!S->emit(p) || !check(J, p) || (int)p.size() >= have) { std::fprintf(stderr, "%s emit/check failed m=%d\n", J.id.c_str(), S->m); break; }
      save(p);
      minover = 1 << 30;
      if (S->reorder) break;
    }
    std::lock_guard<std::mutex> g(mu);
    std::printf("{\"id\":\"%s\",\"head\":%d,\"distinct\":%d,\"best\":%d,\"recipes\":%zu,\"tbest\":%.1f,\"rounds\":%d,\"mits\":%.1f,\"minover\":%d,\"rot\":%ld,\"wall\":%.1f}\n", J.id.c_str(), J.head, M.distinct, have, nrec, tbest, rounds, its / 1e6, minover, S->rot, now() - t0);
    std::fflush(stdout);
  }
}
