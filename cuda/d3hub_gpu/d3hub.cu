// d3hub: dense exact D2 hash table + meet-in-the-middle closure (depth <= 5)
// multi-target sub-DAG LNS for Santa 2026 straight-line programs.
//
// Builds as CUDA (nvcc -arch=sm_75) or as a CPU-only reference (g++ -x c++),
// sharing every arithmetic / hashing routine through HD functions so the CPU
// build is a bit-exact reference for the GPU kernels.
#include <algorithm>
#include <array>
#include <bitset>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#ifdef __CUDACC__
#include <cuda_runtime.h>
#define HD __host__ __device__
#else
#define HD
#endif

typedef unsigned long long u64;
typedef unsigned int u32;
static const u64 NOTFOUND = ~0ULL;

// ---------------------------------------------------------------- arithmetic
HD inline u64 mix64(u64 x) {
  x ^= x >> 33; x *= 0xff51afd7ed558ccdULL;
  x ^= x >> 33; x *= 0xc4ceb9fe1a85ec53ULL;
  x ^= x >> 33; return x;
}
HD inline bool mulok(u64 a, u64 b, u64 L, u64 &r) {
#ifdef __CUDA_ARCH__
  if (__umul64hi(a, b)) return false;
#else
  if ((unsigned __int128)a * b >> 64) return false;
#endif
  r = a * b;
  return r <= L;
}
// forward code: 0 a+b, 1 a-b, 2 b-a, 3 a*b, 4 a/b, 5 b/a ; returns 0 if illegal
HD inline u64 fwd(int c, u64 a, u64 b, u64 L) {
  u64 r;
  switch (c) {
    case 0: r = a + b; return r <= L ? r : 0;
    case 1: return a > b ? a - b : 0;
    case 2: return b > a ? b - a : 0;
    case 3: return mulok(a, b, L, r) ? r : 0;
    case 4: return (b > 1 && a % b == 0) ? a / b : 0;
    case 5: return (a > 1 && b % a == 0) ? b / a : 0;
  }
  return 0;
}
// inverse form f: find w such that V == combine_f(x, w)
//  f0 V=x+w  f1 V=w-x  f2 V=x-w  f3 V=x*w  f4 V=w/x  f5 V=x/w
HD inline u64 invf(int f, u64 V, u64 x, u64 L) {
  u64 w = 0, r;
  switch (f) {
    case 0: w = V > x ? V - x : 0; break;
    case 1: w = (V + x <= L) ? V + x : 0; break;
    case 2: w = x > V ? x - V : 0; break;
    case 3: w = (x > 1 && V % x == 0) ? V / x : 0; break;
    case 4: w = (x > 1 && mulok(V, x, L, r)) ? r : 0; break;
    case 5: w = (V > 1 && x % V == 0) ? x / V : 0; break;
  }
  return w == V ? 0 : w;
}

// ---------------------------------------------------------------- hash table
// prov: level(2b) | code(4b) | i(26b) | j(32b)
HD inline u64 PROV(u64 lvl, u64 code, u64 i, u64 j) {
  return (lvl << 62) | (code << 58) | (i << 32) | j;
}
struct TableView {
  u64 *keys; u64 *prov; u64 mask; u64 *count; u64 maxcount; u64 salt;
};
HD inline u64 tlookup(const TableView &t, u64 key) {
  u64 h = mix64(key) & t.mask;
  while (true) {
    u64 k = t.keys[h];
    if (k == key) return t.prov[h];
    if (k == 0) return NOTFOUND;
    h = (h + 1) & t.mask;
  }
}
HD inline void tinsert(const TableView &t, u64 key, u64 prov) {
  if (*(volatile u64 *)t.count >= t.maxcount) return;
  u64 h = mix64(key) & t.mask;
  while (true) {
#ifdef __CUDA_ARCH__
    u64 old = atomicCAS(t.keys + h, 0ULL, key);
#elif defined(_OPENMP)
    u64 old = __sync_val_compare_and_swap(t.keys + h, 0ULL, key);
#else
    u64 old = t.keys[h];
    if (old == 0) t.keys[h] = key;
#endif
    if (old == 0) {
      t.prov[h] = prov;
#ifdef __CUDA_ARCH__
      atomicAdd(t.count, 1ULL);
#elif defined(_OPENMP)
      __sync_fetch_and_add(t.count, 1ULL);
#else
      (*t.count)++;
#endif
      return;
    }
    if (old == key) return;
    h = (h + 1) & t.mask;
  }
}
HD inline void amin(u64 *p, u64 v) {
#ifdef __CUDA_ARCH__
  atomicMin(p, v);
#else
  if (v < *p) *p = v;
#endif
}

// Witness ids (low 56 bits) are XORed with a per-step salt, so the min over (cost, id)
// returns an arbitrary equal-cost witness instead of always the first one.
static const u64 LOW56 = (1ULL << 56) - 1;
HD inline u64 enc_wit(u64 cost, u64 id, u64 salt) { return (cost << 56) | ((id ^ salt) & LOW56); }

struct Item { u64 w; u32 tgt; u32 desc; };  // desc: base(4b)<<28 | f1(3b)<<25 | a(10b)<<15 | f2(3b)<<12 | b(10b)<<2 | depth(2b)

HD inline void d2_cell(const TableView &t, const u64 *P, const u64 *Y, u64 nY, u64 idx, u64 L) {
  u64 i = idx / nY, j = idx % nY;
  u64 a = P[i], y = Y[j];
  for (int c = 0; c < 6; ++c) {
    u64 v = fwd(c, a, y, L);
    if (v) tinsert(t, v, PROV(2, c, i, j));
  }
}
HD inline void item_cell(const TableView &t, const Item *it, u64 k, u64 *best) {
  u64 pv = tlookup(t, it[k].w);
  if (pv == NOTFOUND) return;
  u64 cost = (it[k].desc >> 28) + (pv >> 62);
  amin(best + it[k].tgt, enc_wit(cost, k, t.salt));
}
HD inline void y_cell(const TableView &t, const Item *it, const u64 *Y, u64 nY, u64 idx, u64 L, u64 *best) {
  u64 k = idx / nY, j = idx % nY;
  u64 V = it[k].w, x = Y[j], base = it[k].desc >> 28;
  for (int f = 0; f < 6; ++f) {
    u64 w = invf(f, V, x, L);
    if (!w || w == x) continue;
    u64 pv = tlookup(t, w);
    if (pv == NOTFOUND) continue;
    u64 cost = base + 2 + (pv >> 62);
    amin(best + it[k].tgt, enc_wit(cost, (k << 29) | (j << 3) | (u64)f, t.salt));
  }
}

// V = x (op) w with both x and w taken from the table (covers D2 x D2, which y_cell cannot).
HD inline void z_cell(const TableView &t, const Item *it, u64 nI, u64 slot, u64 L, u64 *best) {
  u64 x = t.keys[slot];
  if (!x) return;
  u64 lx = t.prov[slot] >> 62;
  if (lx < 2) return;
  for (u64 k = 0; k < nI; ++k) {
    u64 V = it[k].w, base = it[k].desc >> 28;
    for (int f = 0; f < 6; ++f) {
      u64 w = invf(f, V, x, L);
      if (!w || w == x) continue;
      u64 pv = tlookup(t, w);
      if (pv == NOTFOUND) continue;
      amin(best + it[k].tgt, enc_wit(base + 1 + lx + (pv >> 62), (k << 33) | (slot << 3) | (u64)f, t.salt));
    }
  }
}

#ifdef __CUDACC__
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "CUDA %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); exit(3); } } while (0)
__global__ void k_insert_list(TableView t, const u64 *keys, const u64 *provs, u64 n) {
  for (u64 i = blockIdx.x * (u64)blockDim.x + threadIdx.x; i < n; i += (u64)gridDim.x * blockDim.x)
    tinsert(t, keys[i], provs[i]);
}
__global__ void k_d2(TableView t, const u64 *P, const u64 *Y, u64 nY, u64 total, u64 L) {
  for (u64 i = blockIdx.x * (u64)blockDim.x + threadIdx.x; i < total; i += (u64)gridDim.x * blockDim.x)
    d2_cell(t, P, Y, nY, i, L);
}
__global__ void k_items(TableView t, const Item *it, u64 n, u64 *best) {
  for (u64 i = blockIdx.x * (u64)blockDim.x + threadIdx.x; i < n; i += (u64)gridDim.x * blockDim.x)
    item_cell(t, it, i, best);
}
__global__ void k_y(TableView t, const Item *it, const u64 *Y, u64 nY, u64 total, u64 L, u64 *best) {
  for (u64 i = blockIdx.x * (u64)blockDim.x + threadIdx.x; i < total; i += (u64)gridDim.x * blockDim.x)
    y_cell(t, it, Y, nY, i, L, best);
}
__global__ void k_z(TableView t, const Item *it, u64 nI, u64 L, u64 *best) {
  for (u64 i = blockIdx.x * (u64)blockDim.x + threadIdx.x; i <= t.mask; i += (u64)gridDim.x * blockDim.x)
    z_cell(t, it, nI, i, L, best);
}
__global__ void k_lookup(TableView t, const u64 *keys, u64 *out, u64 n) {
  for (u64 i = blockIdx.x * (u64)blockDim.x + threadIdx.x; i < n; i += (u64)gridDim.x * blockDim.x)
    out[i] = tlookup(t, keys[i]);
}
#endif

static double now_s() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// ---------------------------------------------------------------- backend
struct Backend {
  bool gpu = false;
  int log2cap = 22;
  u64 cap = 0, maxcount = 0;
  TableView tv{};
  // host storage (cpu backend)
  std::vector<u64> hkeys, hprov;
  u64 hcount = 0;
  // device scratch
  u64 *dP = nullptr, *dY = nullptr, *dbuf = nullptr, *dbuf2 = nullptr, *dbest = nullptr;
  Item *ditems = nullptr;
  size_t capP = 0, capY = 0, capBuf = 0, capItems = 0, capBest = 0;
  // host mirrors for cpu backend
  const u64 *hP = nullptr, *hY = nullptr;
  u64 nP = 0, nY = 0, L = 0;
  double t_build = 0, t_items = 0, t_y = 0, t_z = 0;
  long saturated = 0;
  u64 last_count = 0;

  void init(bool use_gpu, int dev, int lg) {
    gpu = use_gpu; log2cap = lg; cap = 1ULL << lg; maxcount = (u64)(cap * 0.55);
#ifdef __CUDACC__
    if (gpu) {
      CK(cudaSetDevice(dev));
      CK(cudaMalloc(&tv.keys, cap * 8));
      CK(cudaMalloc(&tv.prov, cap * 8));
      CK(cudaMalloc(&tv.count, 8));
      tv.mask = cap - 1; tv.maxcount = maxcount;
      return;
    }
#else
    (void)dev;
    if (use_gpu) { fprintf(stderr, "built without CUDA; use --cpu\n"); exit(2); }
#endif
    hkeys.assign(cap, 0); hprov.assign(cap, 0);
    tv.keys = hkeys.data(); tv.prov = hprov.data(); tv.mask = cap - 1; tv.count = &hcount; tv.maxcount = maxcount;
  }
#ifdef __CUDACC__
  template <class T> void ensure_dev(T *&p, size_t &capn, size_t n) {
    if (n <= capn) return;
    if (p) CK(cudaFree(p));
    capn = std::max(n, capn * 2 + 1024);
    CK(cudaMalloc(&p, capn * sizeof(T)));
  }
  static int grid_for(u64 n) { u64 g = (n + 255) / 256; return (int)std::min<u64>(std::max<u64>(g, 1), 40 * 64); }
#endif

  // Build table: level0 = pool, level1 = D1 list, level2 = P (x) D1 all forward ops.
  void build(const std::vector<u64> &P, const std::vector<u64> &Yv, const std::vector<u64> &Yprov, u64 Lim, u64 d2_limit_pairs) {
    double t0 = now_s();
    L = Lim; nP = P.size(); nY = Yv.size();
    std::vector<u64> k0(P.size()), p0(P.size());
    for (size_t i = 0; i < P.size(); ++i) { k0[i] = P[i]; p0[i] = PROV(0, 0, i, 0); }
    u64 total = std::min<u64>((u64)nP * nY, d2_limit_pairs);
#ifdef __CUDACC__
    if (gpu) {
      CK(cudaMemset(tv.keys, 0, cap * 8));
      CK(cudaMemset(tv.count, 0, 8));
      ensure_dev(dP, capP, nP); ensure_dev(dY, capY, nY + 1);
      ensure_dev(dbuf, capBuf, std::max<size_t>(nP, nY) + 1); ensure_dev(dbuf2, capBuf2_, std::max<size_t>(nP, nY) + 1);
      CK(cudaMemcpy(dP, P.data(), nP * 8, cudaMemcpyHostToDevice));
      CK(cudaMemcpy(dbuf, k0.data(), nP * 8, cudaMemcpyHostToDevice));
      CK(cudaMemcpy(dbuf2, p0.data(), nP * 8, cudaMemcpyHostToDevice));
      k_insert_list<<<grid_for(nP), 256>>>(tv, dbuf, dbuf2, nP);
      CK(cudaGetLastError());
      if (nY) {
        CK(cudaMemcpy(dY, Yv.data(), nY * 8, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dbuf, Yv.data(), nY * 8, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dbuf2, Yprov.data(), nY * 8, cudaMemcpyHostToDevice));
        k_insert_list<<<grid_for(nY), 256>>>(tv, dbuf, dbuf2, nY);
        CK(cudaGetLastError());
        k_d2<<<grid_for(total), 256>>>(tv, dP, dY, nY, total, L);
        CK(cudaGetLastError());
      }
      CK(cudaDeviceSynchronize());
      CK(cudaMemcpy(&last_count, tv.count, 8, cudaMemcpyDeviceToHost));
      t_build += now_s() - t0;
      return;
    }
#endif
    std::fill(hkeys.begin(), hkeys.end(), 0ULL); hcount = 0;
    for (size_t i = 0; i < nP; ++i) tinsert(tv, k0[i], p0[i]);
    for (size_t i = 0; i < nY; ++i) tinsert(tv, Yv[i], Yprov[i]);
    hP = P.data(); hY = Yv.data();
#pragma omp parallel for schedule(static, 65536)
    for (u64 i = 0; i < total; ++i) d2_cell(tv, hP, hY, nY, i, L);
    last_count = hcount;
    t_build += now_s() - t0;
  }
  size_t capBuf2_ = 0;

  void probe_items(const std::vector<Item> &items, int nT, std::vector<u64> &best) {
    double t0 = now_s();
    best.assign(nT, NOTFOUND);
    if (items.empty()) return;
#ifdef __CUDACC__
    if (gpu) {
      ensure_dev(ditems, capItems, items.size()); ensure_dev(dbest, capBest, nT);
      CK(cudaMemcpy(ditems, items.data(), items.size() * sizeof(Item), cudaMemcpyHostToDevice));
      CK(cudaMemcpy(dbest, best.data(), nT * 8, cudaMemcpyHostToDevice));
      k_items<<<grid_for(items.size()), 256>>>(tv, ditems, items.size(), dbest);
      CK(cudaGetLastError());
      CK(cudaMemcpy(best.data(), dbest, nT * 8, cudaMemcpyDeviceToHost));
      t_items += now_s() - t0;
      return;
    }
#endif
#pragma omp parallel
    {
      std::vector<u64> mine(nT, NOTFOUND);
#pragma omp for schedule(static, 65536) nowait
      for (u64 k = 0; k < items.size(); ++k) item_cell(tv, items.data(), k, mine.data());
#pragma omp critical
      for (int t = 0; t < nT; ++t) best[t] = std::min(best[t], mine[t]);
    }
    t_items += now_s() - t0;
  }
  // y-items must already be uploaded by caller order: we upload here.
  void probe_y(const std::vector<Item> &items, int nT, std::vector<u64> &best) {
    double t0 = now_s();
    best.assign(nT, NOTFOUND);
    if (items.empty() || nY == 0) return;
    u64 total = (u64)items.size() * nY;
#ifdef __CUDACC__
    if (gpu) {
      ensure_dev(ditems, capItems, items.size()); ensure_dev(dbest, capBest, nT);
      CK(cudaMemcpy(ditems, items.data(), items.size() * sizeof(Item), cudaMemcpyHostToDevice));
      CK(cudaMemcpy(dbest, best.data(), nT * 8, cudaMemcpyHostToDevice));
      k_y<<<grid_for(total), 256>>>(tv, ditems, dY, nY, total, L, dbest);
      CK(cudaGetLastError());
      CK(cudaMemcpy(best.data(), dbest, nT * 8, cudaMemcpyDeviceToHost));
      t_y += now_s() - t0;
      return;
    }
#endif
#pragma omp parallel
    {
      std::vector<u64> mine(nT, NOTFOUND);
#pragma omp for schedule(static, 65536) nowait
      for (u64 i = 0; i < total; ++i) y_cell(tv, items.data(), hY, nY, i, L, mine.data());
#pragma omp critical
      for (int t = 0; t < nT; ++t) best[t] = std::min(best[t], mine[t]);
    }
    t_y += now_s() - t0;
  }
  void probe_z(const std::vector<Item> &items, int nT, std::vector<u64> &best) {
    double t0 = now_s();
    best.assign(nT, NOTFOUND);
    if (items.empty()) return;
#ifdef __CUDACC__
    if (gpu) {
      ensure_dev(ditems, capItems, items.size()); ensure_dev(dbest, capBest, nT);
      CK(cudaMemcpy(ditems, items.data(), items.size() * sizeof(Item), cudaMemcpyHostToDevice));
      CK(cudaMemcpy(dbest, best.data(), nT * 8, cudaMemcpyHostToDevice));
      k_z<<<grid_for(cap), 256>>>(tv, ditems, items.size(), L, dbest);
      CK(cudaGetLastError());
      CK(cudaMemcpy(best.data(), dbest, nT * 8, cudaMemcpyDeviceToHost));
      t_z += now_s() - t0;
      return;
    }
#endif
#pragma omp parallel
    {
      std::vector<u64> mine(nT, NOTFOUND);
#pragma omp for schedule(static, 65536) nowait
      for (u64 i = 0; i < cap; ++i) z_cell(tv, items.data(), items.size(), i, L, mine.data());
#pragma omp critical
      for (int t = 0; t < nT; ++t) best[t] = std::min(best[t], mine[t]);
    }
    t_z += now_s() - t0;
  }
  u64 key_at(u64 slot) {
    u64 k = 0;
#ifdef __CUDACC__
    if (gpu) { CK(cudaMemcpy(&k, tv.keys + slot, 8, cudaMemcpyDeviceToHost)); return k; }
#endif
    k = tv.keys[slot];
    return k;
  }
  void lookup(const std::vector<u64> &keys, std::vector<u64> &out) {
    out.assign(keys.size(), NOTFOUND);
    if (keys.empty()) return;
#ifdef __CUDACC__
    if (gpu) {
      ensure_dev(dbuf, capBuf, keys.size()); ensure_dev(dbuf2, capBuf2_, keys.size());
      CK(cudaMemcpy(dbuf, keys.data(), keys.size() * 8, cudaMemcpyHostToDevice));
      k_lookup<<<grid_for(keys.size()), 256>>>(tv, dbuf, dbuf2, keys.size());
      CK(cudaGetLastError());
      CK(cudaMemcpy(out.data(), dbuf2, keys.size() * 8, cudaMemcpyDeviceToHost));
      return;
    }
#endif
    for (size_t i = 0; i < keys.size(); ++i) out[i] = tlookup(tv, keys[i]);
  }
  u64 lookup1(u64 k) { std::vector<u64> o; lookup({k}, o); return o[0]; }
};

// ---------------------------------------------------------------- program model
struct Puzzle { std::string id; u64 L = 0; int R = 48; std::vector<u64> starts, targets; };
struct Node { u64 v; int op; int a, b; };  // op -1 start, 0 + 1 - 2 * 3 /
struct Sol { std::vector<Node> nodes; int ns = 0; int len() const { return (int)nodes.size() - ns; } };
static const char OPC[4] = {'+', '-', '*', '/'};

static u64 apply_op(int op, u64 a, u64 b, u64 L) {
  switch (op) {
    case 0: return fwd(0, a, b, L);
    case 1: return fwd(1, a, b, L);
    case 2: return fwd(3, a, b, L);
    case 3: return (b >= 1 && a % b == 0 && a / b >= 1 && a / b <= L) ? a / b : 0;
  }
  return 0;
}

// Replay instructions (op,i,j,d) exactly like src.verifier.
static bool replay(const Puzzle &pz, const std::vector<std::array<int, 4>> &prog, std::string *err = nullptr) {
  std::vector<u64> reg(pz.R, 0);
  std::vector<char> def(pz.R, 0);
  std::unordered_set<u64> tg(pz.targets.begin(), pz.targets.end()), cov;
  for (size_t i = 0; i < pz.starts.size(); ++i) { reg[i] = pz.starts[i]; def[i] = 1; if (tg.count(pz.starts[i])) cov.insert(pz.starts[i]); }
  if (prog.size() > 4096) { if (err) *err = "too long"; return false; }
  for (size_t s = 0; s < prog.size(); ++s) {
    auto [op, i, j, d] = prog[s];
    if (op < 0 || op > 3 || i < 0 || j < 0 || d < 0 || i >= pz.R || j >= pz.R || d >= pz.R || !def[i] || !def[j]) { if (err) *err = "bad operand at " + std::to_string(s); return false; }
    u64 a = reg[i], b = reg[j], v;
    if (op == 3) v = (a % b == 0) ? a / b : 0; else v = apply_op(op, a, b, pz.L);
    if (op == 2) { u64 r; v = mulok(a, b, pz.L, r) ? r : 0; }
    if (v < 1 || v > pz.L) { if (err) *err = "bad value at " + std::to_string(s); return false; }
    reg[d] = v; def[d] = 1;
    if (tg.count(v)) cov.insert(v);
  }
  if (cov.size() != tg.size()) { if (err) *err = "uncovered"; return false; }
  return true;
}

static bool sol_from_program(const Puzzle &pz, const std::vector<std::array<int, 4>> &prog, Sol &s) {
  s.nodes.clear(); s.ns = (int)pz.starts.size();
  std::unordered_map<u64, int> vm;
  std::vector<int> r2n(pz.R, -1);
  for (int i = 0; i < s.ns; ++i) {
    int idx;
    auto it = vm.find(pz.starts[i]);
    s.nodes.push_back({pz.starts[i], -1, -1, -1}); idx = i;
    if (it == vm.end()) vm[pz.starts[i]] = idx;
    r2n[i] = it == vm.end() ? idx : it->second;
  }
  for (auto &ins : prog) {
    int na = r2n[ins[1]], nb = r2n[ins[2]];
    if (na < 0 || nb < 0) return false;
    u64 v = apply_op(ins[0], s.nodes[na].v, s.nodes[nb].v, pz.L);
    if (ins[0] == 3) v = (s.nodes[nb].v && s.nodes[na].v % s.nodes[nb].v == 0) ? s.nodes[na].v / s.nodes[nb].v : 0;
    if (!v) return false;
    auto it = vm.find(v);
    if (it != vm.end()) { r2n[ins[3]] = it->second; continue; }
    s.nodes.push_back({v, ins[0], na, nb});
    vm[v] = (int)s.nodes.size() - 1;
    r2n[ins[3]] = (int)s.nodes.size() - 1;
  }
  return true;
}

// Keep starts plus every op node reachable backward from the given target values.
static Sol dce(const Sol &s, const std::vector<u64> &targets) {
  std::unordered_map<u64, int> vm;
  for (int i = (int)s.nodes.size() - 1; i >= 0; --i) vm[s.nodes[i].v] = i;  // first occurrence
  std::vector<char> need(s.nodes.size(), 0);
  std::vector<int> st;
  for (u64 t : targets) { auto it = vm.find(t); if (it != vm.end()) st.push_back(it->second); }
  while (!st.empty()) {
    int x = st.back(); st.pop_back();
    if (need[x]) continue;
    need[x] = 1;
    if (s.nodes[x].op >= 0) { st.push_back(s.nodes[x].a); st.push_back(s.nodes[x].b); }
  }
  Sol o; o.ns = s.ns;
  std::vector<int> remap(s.nodes.size(), -1);
  for (int i = 0; i < (int)s.nodes.size(); ++i) {
    if (i < s.ns || need[i]) {
      Node n = s.nodes[i];
      if (n.op >= 0) { n.a = remap[n.a]; n.b = remap[n.b]; }
      remap[i] = (int)o.nodes.size();
      o.nodes.push_back(n);
    }
  }
  return o;
}

// ---------------------------------------------------------------- scheduler
static bool alloc_order(const Sol &s, const std::vector<int> &order, int R, std::vector<std::array<int, 4>> &prog, int &peak) {
  int N = (int)s.nodes.size();
  std::vector<int> rc(N, 0), reg(N, -1);
  for (int i = s.ns; i < N; ++i) { rc[s.nodes[i].a]++; if (s.nodes[i].b != s.nodes[i].a) rc[s.nodes[i].b]++; }
  u64 busy = 0;
  for (int i = 0; i < s.ns; ++i) { reg[i] = i; if (rc[i] > 0) busy |= 1ULL << i; }
  peak = __builtin_popcountll(busy);
  prog.clear();
  const u64 full = R >= 64 ? ~0ULL : ((1ULL << R) - 1);
  for (int x : order) {
    const Node &n = s.nodes[x];
    int ra = reg[n.a], rb = reg[n.b];
    rc[n.a]--; if (n.b != n.a) rc[n.b]--;
    if (rc[n.a] == 0) busy &= ~(1ULL << ra);
    if (n.b != n.a && rc[n.b] == 0) busy &= ~(1ULL << rb);
    u64 fr = full & ~busy;
    if (!fr) return false;
    int d = __builtin_ctzll(fr);
    busy |= 1ULL << d;
    peak = std::max(peak, __builtin_popcountll(busy));
    reg[x] = d;
    prog.push_back({n.op, ra, rb, d});
    if (rc[x] == 0) busy &= ~(1ULL << d);
  }
  return true;
}

// Kahn topological order with a priority key (smaller first).
static std::vector<int> kahn(const Sol &s, const std::vector<double> &key) {
  int N = (int)s.nodes.size();
  std::vector<int> indeg(N, 0);
  std::vector<std::vector<int>> users(N);
  for (int i = s.ns; i < N; ++i) {
    const Node &n = s.nodes[i];
    int deps = 0;
    if (n.a >= s.ns) { deps++; users[n.a].push_back(i); }
    if (n.b >= s.ns && n.b != n.a) { deps++; users[n.b].push_back(i); }
    indeg[i] = deps;
  }
  typedef std::pair<double, int> P;
  std::vector<P> heap;
  for (int i = s.ns; i < N; ++i) if (!indeg[i]) heap.push_back({key[i], i});
  auto cmp = [](const P &a, const P &b) { return a > b; };
  std::make_heap(heap.begin(), heap.end(), cmp);
  std::vector<int> order;
  while (!heap.empty()) {
    std::pop_heap(heap.begin(), heap.end(), cmp);
    int x = heap.back().second; heap.pop_back();
    order.push_back(x);
    for (int u : users[x]) if (--indeg[u] == 0) { heap.push_back({key[u], u}); std::push_heap(heap.begin(), heap.end(), cmp); }
  }
  return order;
}

// Greedy pressure-aware list scheduling with randomized tie breaks.
static std::vector<int> greedy_order(const Sol &s, std::mt19937_64 &rng, double noise) {
  int N = (int)s.nodes.size();
  std::vector<int> rc(N, 0), indeg(N, 0);
  std::vector<std::vector<int>> users(N);
  for (int i = s.ns; i < N; ++i) {
    const Node &n = s.nodes[i];
    rc[n.a]++; if (n.b != n.a) rc[n.b]++;
    if (n.a >= s.ns) { indeg[i]++; users[n.a].push_back(i); }
    if (n.b >= s.ns && n.b != n.a) { indeg[i]++; users[n.b].push_back(i); }
  }
  std::vector<int> ready, order;
  for (int i = s.ns; i < N; ++i) if (!indeg[i]) ready.push_back(i);
  std::uniform_real_distribution<double> U(0, 1);
  while (!ready.empty()) {
    int bi = -1; double bs = 1e18;
    for (int k = 0; k < (int)ready.size(); ++k) {
      int x = ready[k]; const Node &n = s.nodes[x];
      int freed = (rc[n.a] == 1) + (n.b != n.a && rc[n.b] == 1);
      double sc = (rc[x] > 0 ? 1 : 0) - freed + noise * U(rng) + 1e-6 * x;
      if (sc < bs) { bs = sc; bi = k; }
    }
    int x = ready[bi]; ready[bi] = ready.back(); ready.pop_back();
    order.push_back(x);
    const Node &n = s.nodes[x];
    rc[n.a]--; if (n.b != n.a) rc[n.b]--;
    for (int u : users[x]) if (--indeg[u] == 0) ready.push_back(u);
  }
  return order;
}

static bool schedule(const Sol &s, const std::vector<double> &basekey, int R, std::mt19937_64 &rng, int restarts,
                     std::vector<std::array<int, 4>> &prog, int &peak) {
  int N = (int)s.nodes.size();
  peak = 1 << 30;
  std::vector<std::array<int, 4>> tmp; int pk;
  auto tryo = [&](const std::vector<int> &o) {
    if ((int)o.size() != N - s.ns) return;
    if (alloc_order(s, o, 64, tmp, pk) && pk < peak) { peak = pk; prog = tmp; }
  };
  // ASAP-style: keys from base positions (new nodes get operand max + eps)
  std::vector<double> k1(N), k2(N);
  for (int i = 0; i < N; ++i) {
    if (i < s.ns) { k1[i] = -1; continue; }
    if (basekey[i] >= 0) k1[i] = basekey[i];
    else k1[i] = std::max(k1[s.nodes[i].a], k1[s.nodes[i].b]) + 1e-3;
  }
  tryo(kahn(s, k1));
  // ALAP for new nodes: just before first consumer, else at end
  for (int i = N - 1; i >= 0; --i) {
    if (i < s.ns) { k2[i] = -1; continue; }
    if (basekey[i] >= 0) { k2[i] = basekey[i]; continue; }
    double m = 1e9 + i;
    for (int u = i + 1; u < N; ++u) if (s.nodes[u].a == i || s.nodes[u].b == i) m = std::min(m, k2[u] - 1e-3);
    k2[i] = m;
  }
  tryo(kahn(s, k2));
  for (int r = 0; r < restarts && peak > R; ++r) tryo(greedy_order(s, rng, r == 0 ? 0.0 : 0.3 + 0.1 * r));
  // Lowest-free-register allocation never uses an index >= peak, so peak <= R
  // means every register index in `prog` is < R.
  return peak <= R;
}

// ---------------------------------------------------------------- rebuild
struct Stats {
  long iters = 0, rebuild_ok = 0, rebuild_abort = 0, strict_wins = 0, wide_wins = 0, lateral = 0, hub_steps = 0, hub_chain_steps = 0;
  long closes_oracle[8] = {0}, closes_fallback = 0;
  long oracle_better_than_fallback = 0, oracle_tie = 0, ref_checks = 0, deep_probes = 0, deep_hits = 0, deep_exhausted = 0, ref_deep = 0, deep_y = 0, deep_z = 0;
  double t_sched = 0, t_host = 0;
  u64 max_table = 0, max_pool = 0, max_d1 = 0, max_items = 0;
};

struct Ctx {
  const Puzzle *pz; Backend *be; Backend *ref = nullptr; std::mt19937_64 rng; Stats st;
  int ydepth1 = 1; u64 d2_limit = 1ULL << 62; size_t max_items_per_target = 400000; bool hubs = true, trace = false, zprobe = true; int last_strat = 0, force_strat = -1;
  u64 deep_budget = 0, deep_chunk = 1ULL << 29; int deep_targets = 3; double deep_max_gen = 6.6, deadline = 1e300; long excess_pos = 0;
};

struct Builder {
  Ctx &C; const Sol &parent; Sol cur; std::unordered_map<u64, int> vm, pvm;
  int newops = 0;
  std::vector<u64> P, Y, Yprov;
  Builder(Ctx &c, const Sol &par) : C(c), parent(par) {
    for (int i = (int)par.nodes.size() - 1; i >= 0; --i) pvm[par.nodes[i].v] = i;
  }
  int add(int op, int a, int b) {
    u64 v = apply_op(op, cur.nodes[a].v, cur.nodes[b].v, C.pz->L);
    if (op == 3) v = (cur.nodes[a].v % cur.nodes[b].v == 0) ? cur.nodes[a].v / cur.nodes[b].v : 0;
    if (!v) { fprintf(stderr, "internal: illegal add\n"); exit(4); }
    auto it = vm.find(v);
    if (it != vm.end()) return it->second;
    cur.nodes.push_back({v, op, a, b});
    vm[v] = (int)cur.nodes.size() - 1; newops++;
    return (int)cur.nodes.size() - 1;
  }
  int combine(int f, int x, int w) {  // V = combine_f(x, w)
    switch (f) {
      case 0: return add(0, x, w);
      case 1: return add(1, w, x);
      case 2: return add(1, x, w);
      case 3: return add(2, x, w);
      case 4: return add(3, w, x);
      default: return add(3, x, w);
    }
  }
  int fwdnode(int code, int a, int b) {
    switch (code) {
      case 0: return add(0, a, b);
      case 1: return add(1, a, b);
      case 2: return add(1, b, a);
      case 3: return add(2, a, b);
      case 4: return add(3, a, b);
      default: return add(3, b, a);
    }
  }
  std::unordered_map<u64, u64> d1map;  // value -> prov for current D1
  int ensure(u64 v) {
    auto it = vm.find(v);
    if (it != vm.end()) return it->second;
    u64 pv;
    auto d1 = d1map.find(v);
    pv = d1 != d1map.end() ? d1->second : C.be->lookup1(v);
    if (pv == NOTFOUND) { fprintf(stderr, "internal: ensure miss\n"); exit(4); }
    u64 lvl = pv >> 62, code = (pv >> 58) & 15, i = (pv >> 32) & ((1ULL << 26) - 1), j = pv & 0xffffffffULL;
    if (lvl == 0) return (int)i;
    if (lvl == 1) return fwdnode((int)code, (int)i, (int)j);
    int yn = ensure(Y[j]);
    return fwdnode((int)code, (int)i, yn);
  }
  int fallback_cost(u64 v, std::unordered_set<int> &seen) {
    if (vm.count(v)) return 0;
    int p = pvm.at(v);
    if (seen.count(p)) return 0;
    seen.insert(p);
    const Node &n = parent.nodes[p];
    return 1 + fallback_cost(parent.nodes[n.a].v, seen) + fallback_cost(parent.nodes[n.b].v, seen);
  }
  int fallback(u64 v) {
    auto it = vm.find(v);
    if (it != vm.end()) return it->second;
    const Node &n = parent.nodes[pvm.at(v)];
    int a = fallback(parent.nodes[n.a].v), b = fallback(parent.nodes[n.b].v);
    return add(n.op, a, b);
  }
  void build_tables() {
    double t0 = now_s();
    P.clear();
    for (auto &n : cur.nodes) P.push_back(n.v);
    Y.clear(); Yprov.clear(); d1map.clear();
    u64 L = C.pz->L;
    for (size_t i = 0; i < P.size(); ++i)
      for (size_t j = i; j < P.size(); ++j)
        for (int c = 0; c < 6; ++c) {
          u64 v = fwd(c, P[i], P[j], L);
          if (!v || vm.count(v) || d1map.count(v)) continue;
          u64 pv = PROV(1, c, i, j);
          d1map[v] = pv; Y.push_back(v); Yprov.push_back(pv);
        }
    C.st.t_host += now_s() - t0;
    C.be->build(P, Y, Yprov, L, C.d2_limit);
    // At the load cap the GPU overshoots by its in-flight inserts, so a full table holds a
    // different subset on every run: it still gives valid witnesses but cannot be compared.
    bool full = C.be->last_count >= C.be->maxcount;
    if (full) C.be->saturated++;
    if (C.ref && full) { fprintf(stderr, "REFCHECK INVALID table saturated; raise --table-log2\n"); exit(8); }
    if (C.ref) {
      C.ref->build(P, Y, Yprov, L, C.d2_limit);
      if (C.ref->last_count != C.be->last_count) { fprintf(stderr, "REFCHECK FAIL table count gpu=%llu cpu=%llu\n", C.be->last_count, C.ref->last_count); exit(7); }
      C.st.ref_checks++;
    }
    C.st.max_table = std::max(C.st.max_table, C.be->last_count);
    C.st.max_pool = std::max<u64>(C.st.max_pool, P.size());
    C.st.max_d1 = std::max<u64>(C.st.max_d1, Y.size());
  }
};

// Expected ops of a fresh closure for a value of this size: one more op multiplies the
// reachable set by ~2^8.7 at pool ~190, calibrated at 49 bits.
static double gen_cost(u64 v) { return 5.46 + ((64 - __builtin_clzll(v)) - 49) / 8.7; }

// Search 6-op closures of T in random order until one is found or the budget is spent.
static bool deep_search(Ctx &C, const std::vector<u64> &P, u64 nY, u64 T, u64 budget, std::vector<Item> &its, int &kind, u64 &enc) {
  const u64 L = C.pz->L;
  std::vector<Item> d1, d2;
  for (size_t a = 0; a < P.size(); ++a)
    for (int f = 0; f < 6; ++f) if (u64 w = invf(f, T, P[a], L)) d1.push_back({w, 0u, (1u << 28) | ((u32)f << 25) | ((u32)a << 15) | 1u});
  std::shuffle(d1.begin(), d1.end(), C.rng);
  for (auto &i1 : d1)
    for (size_t b = 0; b < P.size(); ++b)
      for (int f = 0; f < 6; ++f) {
        u64 w = invf(f, i1.w, P[b], L);
        if (w && w != T) d2.push_back({w, 0u, (2u << 28) | (i1.desc & 0x0FFF8000u) | ((u32)f << 12) | ((u32)b << 2) | 2u});
      }
  std::shuffle(d2.begin(), d2.end(), C.rng);
  const size_t cy = std::max<size_t>(1, C.deep_chunk / std::max<u64>(nY, 1)), cz = 16;
  size_t iy = 0, iz = 0; u64 spent = 0;
  std::vector<u64> best;
  auto hit = [&] { return best[0] != NOTFOUND; };
  auto check = [&](bool z) {
    if (!C.ref) return;
    std::vector<u64> rb;
    if (z) C.ref->probe_z(its, 1, rb); else C.ref->probe_y(its, 1, rb);
    if (z ? (rb[0] >> 56) != (best[0] >> 56) : rb[0] != best[0]) { fprintf(stderr, "REFCHECK FAIL deep %s differs\n", z ? "z" : "y"); exit(7); }
    C.st.ref_checks++; C.st.ref_deep++;
  };
  while ((iy < d2.size() || (C.zprobe && iz < d1.size())) && spent < budget && now_s() < C.deadline) {
    if (iy < d2.size()) {
      its.assign(d2.begin() + iy, d2.begin() + std::min(d2.size(), iy + cy)); iy += cy;
      C.be->probe_y(its, 1, best); spent += its.size() * nY; check(false);
      if (hit()) { kind = 1; enc = best[0]; return true; }
    }
    if (C.zprobe && iz < d1.size()) {
      its.assign(d1.begin() + iz, d1.begin() + std::min(d1.size(), iz + cz)); iz += cz;
      C.be->probe_z(its, 1, best); spent += its.size() * C.be->last_count; check(true);
      if (hit()) { kind = 3; enc = best[0]; return true; }
    }
  }
  if (iy >= d2.size() && (!C.zprobe || iz >= d1.size())) C.st.deep_exhausted++;
  return false;
}

struct Witness { int kind = -1; u64 enc = NOTFOUND; int cost = 99; };

// Rebuild `parent` after destroying the given target values; returns child length or -1.
static int rebuild(Ctx &C, const Sol &parent, const std::vector<u64> &destroy, int slack, Sol &out) {
  const Puzzle &pz = *C.pz;
  std::unordered_set<u64> dset(destroy.begin(), destroy.end());
  std::vector<u64> keep;
  for (u64 t : pz.targets) if (!dset.count(t)) keep.push_back(t);
  Sol surv = dce(parent, keep);
  int freed = parent.len() - surv.len();
  int budget = freed + slack;
  Builder B(C, parent);
  const bool deep_first = C.deep_budget && (C.rng() & 1);
  B.cur = surv;
  if (C.trace) fprintf(stderr, "iter %ld strat %d freed %d open %zu slack %d pool %zu\n", C.st.iters, C.last_strat, freed, destroy.size(), slack, surv.nodes.size());
  for (int i = (int)surv.nodes.size() - 1; i >= 0; --i) B.vm[surv.nodes[i].v] = i;
  std::vector<u64> rem;
  for (u64 t : destroy) if (!B.vm.count(t)) rem.push_back(t);
  std::sort(rem.begin(), rem.end()); rem.erase(std::unique(rem.begin(), rem.end()), rem.end());
  int step = 0;
  while (!rem.empty()) {
    if (B.newops + (int)rem.size() > budget) { C.st.rebuild_abort++; return -1; }
    if (B.cur.nodes.size() >= 1023) { C.st.rebuild_abort++; return -1; }
    const u64 salt = C.rng() & LOW56;
    C.be->tv.salt = salt; if (C.ref) C.ref->tv.salt = salt;
    B.build_tables();
    double th = now_s();
    const std::vector<u64> &P = B.P;
    int nT = (int)rem.size(); u64 L = pz.L;
    std::vector<Item> items, yitems;
    items.reserve(nT * 1000);
    for (int t = 0; t < nT; ++t) {
      u64 T = rem[t];
      size_t start = items.size();
      items.push_back({T, (u32)t, 0u});
      yitems.push_back({T, (u32)t, 0u});
      size_t d1s = items.size();
      for (size_t a = 0; a < P.size(); ++a)
        for (int f = 0; f < 6; ++f) {
          u64 w = invf(f, T, P[a], L);
          if (!w) continue;
          u32 desc = (1u << 28) | ((u32)f << 25) | ((u32)a << 15) | 1u;
          items.push_back({w, (u32)t, desc});
          if (C.ydepth1 && step % C.ydepth1 == 0) yitems.push_back({w, (u32)t, desc});
        }
      size_t d1e = items.size();
      for (size_t k = d1s; k < d1e && items.size() - start < C.max_items_per_target; ++k) {
        u64 w1 = items[k].w; u32 d = items[k].desc;
        for (size_t b = 0; b < P.size(); ++b)
          for (int f = 0; f < 6; ++f) {
            u64 w = invf(f, w1, P[b], L);
            if (!w || w == T) continue;
            items.push_back({w, (u32)t, (2u << 28) | (d & 0x0FFF8000u) | ((u32)f << 12) | ((u32)b << 2) | 2u});
          }
      }
    }
    C.st.max_items = std::max<u64>(C.st.max_items, items.size());
    C.st.t_host += now_s() - th;
    std::vector<u64> bs, by, bz(nT, NOTFOUND);
    std::vector<Item> zitems;
    C.be->probe_items(items, nT, bs);
    C.be->probe_y(yitems, nT, by);
    if (C.zprobe) {
      for (int t = 0; t < nT; ++t) zitems.push_back({rem[t], (u32)t, 0u});
      C.be->probe_z(zitems, nT, bz);
    }
    if (C.ref) {
      std::vector<u64> rbs, rby;
      C.ref->probe_items(items, nT, rbs);
      C.ref->probe_y(yitems, nT, rby);
      if (C.zprobe) {  // slot numbers are insertion-order dependent, costs are not
        std::vector<u64> rbz;
        C.ref->probe_z(zitems, nT, rbz);
        for (int t = 0; t < nT; ++t)
          if ((rbz[t] >> 56) != (bz[t] >> 56)) { fprintf(stderr, "REFCHECK FAIL z costs differ\n"); exit(7); }
        C.st.ref_checks++;
      }
      if (rbs != bs || rby != by) { fprintf(stderr, "REFCHECK FAIL probe results differ\n"); exit(7); }
      C.st.ref_checks += 2;
    }
    th = now_s();
    std::vector<Witness> wit(nT);
    std::vector<int> cost(nT), fb(nT);
    for (int t = 0; t < nT; ++t) {
      std::unordered_set<int> seen;
      fb[t] = B.fallback_cost(rem[t], seen);
      Witness w; w.cost = fb[t]; w.kind = 2;
      // Equal-cost oracle closures replace the parent chain half the time: they are
      // the neutral side-steps that let the archive drift to new basins.
      bool tie_ok = (C.rng() & 1) != 0;
      auto better = [&](int c) { return c < w.cost || (tie_ok && c == w.cost && w.kind == 2); };
      if (bs[t] != NOTFOUND && better((int)(bs[t] >> 56))) { w.cost = (int)(bs[t] >> 56); w.kind = 0; w.enc = bs[t]; }
      if (by[t] != NOTFOUND && better((int)(by[t] >> 56))) { w.cost = (int)(by[t] >> 56); w.kind = 1; w.enc = by[t]; }
      if (bz[t] != NOTFOUND && better((int)(bz[t] >> 56))) { w.cost = (int)(bz[t] >> 56); w.kind = 3; w.enc = bz[t]; }
      wit[t] = w; cost[t] = w.cost;
      if (C.trace) {
        auto cs = [](u64 e) { return e == NOTFOUND ? -1 : (int)(e >> 56); };
        fprintf(stderr, "  step %d t%d bits %d fb %d item %d y %d\n", step, t, 64 - __builtin_clzll(rem[t]), fb[t], cs(bs[t]), std::max(cs(by[t]), cs(bz[t])));
      }
    }
    // ---- depth-6 closures for targets nothing at depth <= 5 can beat
    std::vector<Item> deep_items; int deep_kind = 0, deep_t = -1;
    if (C.deep_budget) {
      int mn = *std::min_element(cost.begin(), cost.end());
      if (deep_first || mn >= 6) {
        std::vector<int> ord(nT); std::iota(ord.begin(), ord.end(), 0);
        std::sort(ord.begin(), ord.end(), [&](int x, int y) { return cost[x] - gen_cost(rem[x]) > cost[y] - gen_cost(rem[y]); });
        int need = (C.rng() & 1) ? 6 : 7, tried = 0;
        C.st.t_host += now_s() - th;
        for (int t : ord) {
          if (cost[t] < need || gen_cost(rem[t]) > C.deep_max_gen || tried >= C.deep_targets) continue;
          ++tried; C.st.deep_probes++;
          u64 enc = NOTFOUND;
          if (deep_search(C, P, B.Y.size(), rem[t], nT == 1 ? C.deep_budget : C.deep_budget / 4, deep_items, deep_kind, enc)) {
            C.st.deep_hits++; (deep_kind == 3 ? C.st.deep_z : C.st.deep_y)++;
            deep_t = t; wit[t].cost = (int)(enc >> 56); wit[t].enc = enc; wit[t].kind = deep_kind; cost[t] = wit[t].cost;
            break;
          }
        }
        th = now_s();
      }
    }
    // ---- multi-target hub: a value h shared by >= 2 targets' peel sets
    bool did_hub = false;
    if (C.hubs && nT >= 2 && deep_t < 0) {
      // depth-1 peel values in a flat open-address table; every depth-1/2 peel value
      // that hits it marks a hub shared by >= 2 targets.
      size_t n1 = 0;
      for (auto &it : items) if ((it.desc & 3u) == 1) ++n1;
      size_t hc = 16; while (hc < n1 * 4) hc <<= 1;
      std::vector<u64> hkey(hc, 0); std::vector<int> hslot(hc, -1);
      std::vector<u64> hk; std::vector<std::vector<std::pair<int, int>>> hs;
      auto slot_of = [&](u64 w, bool create) -> int {
        size_t h = mix64(w) & (hc - 1);
        while (hkey[h] != 0 && hkey[h] != w) h = (h + 1) & (hc - 1);
        if (hkey[h] == w) return hslot[h];
        if (!create) return -1;
        hkey[h] = w; hslot[h] = (int)hk.size(); hk.push_back(w); hs.push_back({});
        return hslot[h];
      };
      auto add_sup = [&](int sl, int t, int d) {
        for (auto &x : hs[sl]) if (x.first == t) { x.second = std::min(x.second, d); return; }
        hs[sl].push_back({t, d});
      };
      for (auto &it : items) if ((it.desc & 3u) == 1) add_sup(slot_of(it.w, true), (int)it.tgt, 1);
      for (auto &it : items) if ((it.desc & 3u) == 2) { int sl = slot_of(it.w, false); if (sl >= 0) add_sup(sl, (int)it.tgt, 2); }
      {
        std::vector<u64> k2; std::vector<std::vector<std::pair<int, int>>> s2;
        for (size_t i = 0; i < hk.size(); ++i) if (hs[i].size() >= 2) { k2.push_back(hk[i]); s2.push_back(hs[i]); }
        hk.swap(k2); hs.swap(s2);
      }
      if (!hk.empty()) {
        // gain(G) = sum_T [d(T|V) - d(T|V+G)] - build_cost(G|V), over every open target.
        // G is a single table value (cost 1-2) or a coupled chain h = p (op) w with w in
        // the table (cost 2-3), found by probing shared hubs as pseudo-targets.
        std::vector<u64> pv;
        C.be->lookup(hk, pv);
        std::vector<int> pot(hk.size(), 0);
        for (size_t i = 0; i < hk.size(); ++i)
          for (auto &s : hs[i]) pot[i] += std::max(0, cost[s.first] - s.second);
        int bestsc = 0; size_t bi = 0; int bkind = 0; u64 benc = 0;
        for (size_t i = 0; i < hk.size(); ++i) {
          if (pv[i] == NOTFOUND) continue;
          int lvl = (int)(pv[i] >> 62);
          if (lvl == 0) continue;
          int sc = pot[i] - lvl;
          if (sc > bestsc || (sc == bestsc && sc > 0 && (C.rng() & 1))) { bestsc = sc; bi = i; bkind = 0; }
        }
        std::vector<int> ci;
        for (size_t i = 0; i < hk.size(); ++i) if (pv[i] == NOTFOUND && pot[i] >= 3) ci.push_back((int)i);
        std::sort(ci.begin(), ci.end(), [&](int x, int y) { return pot[x] > pot[y]; });
        if (ci.size() > 2048) ci.resize(2048);
        std::vector<Item> hitems;
        if (!ci.empty()) {
          for (size_t h = 0; h < ci.size(); ++h)
            for (size_t a = 0; a < P.size(); ++a)
              for (int f = 0; f < 6; ++f) {
                u64 w = invf(f, hk[ci[h]], P[a], L);
                if (w) hitems.push_back({w, (u32)h, (1u << 28) | ((u32)f << 25) | ((u32)a << 15) | 1u});
              }
          std::vector<u64> hb;
          C.be->probe_items(hitems, (int)ci.size(), hb);
          for (size_t h = 0; h < ci.size(); ++h) {
            if (hb[h] == NOTFOUND) continue;
            int sc = pot[ci[h]] - (int)(hb[h] >> 56);
            if (sc > bestsc) { bestsc = sc; bi = ci[h]; bkind = 1; benc = hb[h]; }
          }
        }
        if (bestsc >= 1) {
          if (bkind == 0) B.ensure(hk[bi]);
          else {
            const Item &it = hitems[(benc ^ salt) & LOW56];
            int f1 = (it.desc >> 25) & 7, a = (it.desc >> 15) & 1023;
            int wn = B.ensure(it.w);
            int hn = B.combine(f1, a, wn);
            if (B.cur.nodes[hn].v != hk[bi]) { fprintf(stderr, "internal: hub chain mismatch\n"); exit(4); }
            C.st.hub_chain_steps++;
          }
          C.st.hub_steps++;
          did_hub = true;
        }
      }
    }
    if (!did_hub) {
      // close the cheapest target (random tie-break)
      int bc = 1 << 30; std::vector<int> ties;
      for (int t = 0; t < nT; ++t) {
        if (cost[t] < bc) { bc = cost[t]; ties.clear(); }
        if (cost[t] == bc) ties.push_back(t);
      }
      int t = deep_t >= 0 ? deep_t : ties[C.rng() % ties.size()];
      const Witness &w = wit[t];
      const u64 id = (w.enc ^ salt) & LOW56;
      u64 T = rem[t];
      if (w.kind == 2) { B.fallback(T); C.st.closes_fallback++; }
      else {
        C.st.closes_oracle[std::min(w.cost, 7)]++;
        if (w.cost < fb[t]) C.st.oracle_better_than_fallback++; else C.st.oracle_tie++;
        if (w.kind == 0) {
          const Item &it = items[id];
          u32 d = it.desc; int depth = d & 3, f1 = (d >> 25) & 7, a = (d >> 15) & 1023, f2 = (d >> 12) & 7, b = (d >> 2) & 1023;
          if (depth == 0) B.ensure(T);
          else if (depth == 1) { int wn = B.ensure(it.w); B.combine(f1, a, wn); }
          else {
            u64 w1 = invf(f1, T, P[a], L);
            int wn = B.ensure(it.w);
            int n1 = B.combine(f2, b, wn);
            if (B.cur.nodes[n1].v != w1) { fprintf(stderr, "internal: depth2 mismatch\n"); exit(4); }
            B.combine(f1, a, n1);
          }
        } else {
          const bool z = w.kind == 3;
          u64 k = z ? id >> 33 : id >> 29;
          int f = (int)(id & 7);
          const Item &it = t == deep_t ? deep_items[k] : z ? zitems[k] : yitems[k];
          u64 V = it.w, x = z ? C.be->key_at((id >> 3) & ((1ULL << 30) - 1)) : B.Y[(id >> 3) & ((1ULL << 26) - 1)];
          int wn = B.ensure(invf(f, V, x, L));
          int yn = B.ensure(x);
          int vn = B.combine(f, yn, wn);
          if (B.cur.nodes[vn].v != V) { fprintf(stderr, "internal: y mismatch\n"); exit(4); }
          int depth = it.desc & 3, f1 = (it.desc >> 25) & 7, a = (it.desc >> 15) & 1023, f2 = (it.desc >> 12) & 7, b = (it.desc >> 2) & 1023;
          if (depth == 2) vn = B.combine(f2, b, vn);
          if (depth >= 1) B.combine(f1, a, vn);
        }
      }
      if (!B.vm.count(T)) { fprintf(stderr, "internal: target not closed\n"); exit(4); }
    }
    std::vector<u64> nr;
    for (u64 t : rem) if (!B.vm.count(t)) nr.push_back(t);
    rem.swap(nr);
    C.st.t_host += now_s() - th;
    ++step;
  }
  out = dce(B.cur, pz.targets);
  if (out.len() > parent.len() + slack) { C.st.rebuild_abort++; return -1; }
  C.st.rebuild_ok++;
  return out.len();
}

// ---------------------------------------------------------------- destroy
// Groups whose removal frees more ops than fresh closures are expected to cost. The best
// singles are visited first, in order; later calls grow noisy groups around a random seed.
static std::vector<u64> excess_group(Ctx &C, const Sol &s, const std::vector<u64> &tg, int kmin, int kmax, bool scan) {
  if (tg.empty()) return {};
  typedef std::bitset<256> M;
  const int N = (int)s.nodes.size(), nT = std::min<int>(256, (int)tg.size());
  std::unordered_map<u64, int> vm;
  for (int i = N - 1; i >= 0; --i) vm[s.nodes[i].v] = i;
  std::vector<M> mk(N);
  for (int t = 0; t < nT; ++t) mk[vm[tg[t]]].set(t);
  for (int i = N - 1; i >= s.ns; --i) { mk[s.nodes[i].a] |= mk[i]; mk[s.nodes[i].b] |= mk[i]; }
  auto freed = [&](const M &g) { int c = 0; for (int i = s.ns; i < N; ++i) c += mk[i].any() && (mk[i] & ~g).none(); return c; };
  std::vector<std::pair<double, int>> one;
  for (int t = 0; t < nT; ++t) { M g; g.set(t); one.push_back({freed(g) - gen_cost(tg[t]), t}); }
  std::sort(one.rbegin(), one.rend());
  if (scan && kmin <= 1 && C.excess_pos < nT) {
    auto [e, t] = one[C.excess_pos++];
    if (e > -1.0) return {tg[t]};
    C.excess_pos = nT;
  }
  std::exponential_distribution<double> X(0.35);
  std::normal_distribution<double> G(0, 0.7);
  int K = std::min(nT, kmin + (int)(C.rng() % (u64)(kmax - kmin + 1)));
  int cur = one[std::min<int>(nT - 1, (int)X(C.rng))].second;
  M g; g.set(cur); std::vector<u64> out{tg[cur]};
  while ((int)out.size() < K) {
    double bs = -1e9; int bt = -1; int f0 = freed(g);
    for (int t = 0; t < nT; ++t) if (!g.test(t)) {
      M h = g; h.set(t);
      double sc = freed(h) - f0 - gen_cost(tg[t]) + G(C.rng);
      if (sc > bs) { bs = sc; bt = t; }
    }
    if (bt < 0) break;
    g.set(bt); out.push_back(tg[bt]);
  }
  return out;
}

static std::vector<u64> pick_destroy(Ctx &C, const Sol &s, int kmin, int kmax) {
  const Puzzle &pz = *C.pz;
  std::unordered_set<u64> sv(pz.starts.begin(), pz.starts.end());
  std::unordered_map<u64, int> vm;
  for (int i = (int)s.nodes.size() - 1; i >= 0; --i) vm[s.nodes[i].v] = i;
  std::vector<u64> tg;
  for (u64 t : pz.targets) if (!sv.count(t) && vm.count(t)) tg.push_back(t);
  std::sort(tg.begin(), tg.end()); tg.erase(std::unique(tg.begin(), tg.end()), tg.end());
  if (tg.empty()) return {};
  int K = kmin + (int)(C.rng() % (u64)(kmax - kmin + 1));
  K = std::min<int>(K, (int)tg.size());
  std::vector<u64> out;
  int strat = C.force_strat >= 0 ? C.force_strat : (int)(C.rng() % 8);
  if (strat >= 4) {
    C.last_strat = 4;
    int lo = C.force_strat == 4 ? kmin : 1, hi = C.force_strat == 4 ? kmax : 7;
    return excess_group(C, s, tg, lo, hi, true);
  }
  C.last_strat = strat;
  if (strat == 3) {  // late suffix: keep early hubs, tear out the last K targets in program order
    std::vector<std::pair<int, u64>> pos;
    for (u64 t : tg) pos.push_back({vm[t], t});
    std::sort(pos.begin(), pos.end());
    for (int i = 0; i < K; ++i) out.push_back(pos[pos.size() - 1 - i].second);
    return out;
  }
  if (strat == 1) {  // hub cone: targets downstream of a multi-reader interior node
    int N = (int)s.nodes.size();
    std::vector<int> rc(N, 0);
    for (int i = s.ns; i < N; ++i) { rc[s.nodes[i].a]++; if (s.nodes[i].b != s.nodes[i].a) rc[s.nodes[i].b]++; }
    std::vector<int> hubs;
    for (int i = s.ns; i < N; ++i) if (rc[i] >= 3) hubs.push_back(i);
    if (!hubs.empty()) {
      int h = hubs[C.rng() % hubs.size()];
      std::vector<char> down(N, 0); down[h] = 1;
      for (int i = h + 1; i < N; ++i) if (down[s.nodes[i].a] || down[s.nodes[i].b]) down[i] = 1;
      for (u64 t : tg) if (down[vm[t]]) out.push_back(t);
      std::shuffle(out.begin(), out.end(), C.rng);
      if ((int)out.size() > K) out.resize(K);
      if (out.size() >= 2) return out;
      out.clear();
    }
  }
  if (strat == 2) {  // program window
    std::vector<std::pair<int, u64>> pos;
    for (u64 t : tg) pos.push_back({vm[t], t});
    std::sort(pos.begin(), pos.end());
    int st = (int)(C.rng() % pos.size());
    for (int i = 0; i < K; ++i) out.push_back(pos[(st + i) % pos.size()].second);
    return out;
  }
  std::shuffle(tg.begin(), tg.end(), C.rng);
  tg.resize(K);
  return tg;
}

// ---------------------------------------------------------------- I/O
// job file: line1 id ; line2 L R ; line3 starts ; line4 targets ; line5 program "op i j d;..." (op as + - * /)
static bool read_job(const std::string &path, Puzzle &pz, std::vector<std::array<int, 4>> &prog) {
  std::ifstream f(path);
  if (!f) return false;
  std::string line;
  std::getline(f, pz.id);
  std::getline(f, line); { std::istringstream ss(line); ss >> pz.L >> pz.R; }
  std::getline(f, line); { std::istringstream ss(line); u64 v; while (ss >> v) pz.starts.push_back(v); }
  std::getline(f, line); { std::istringstream ss(line); u64 v; while (ss >> v) pz.targets.push_back(v); }
  std::getline(f, line);
  std::istringstream ss(line);
  std::string tok;
  while (std::getline(ss, tok, ';')) {
    if (tok.empty()) continue;
    std::istringstream ts(tok);
    char c; int i, j, d;
    ts >> c >> i >> j >> d;
    int op = c == '+' ? 0 : c == '-' ? 1 : c == '*' ? 2 : 3;
    prog.push_back({op, i, j, d});
  }
  return true;
}
static std::string prog_str(const std::vector<std::array<int, 4>> &p) {
  std::string s;
  for (auto &x : p) { s += OPC[x[0]]; s += " " + std::to_string(x[1]) + " " + std::to_string(x[2]) + " " + std::to_string(x[3]) + ";"; }
  return s;
}

static u64 sol_hash(const Sol &s) {
  std::vector<u64> v; for (int i = s.ns; i < (int)s.nodes.size(); ++i) v.push_back(s.nodes[i].v);
  std::sort(v.begin(), v.end());
  u64 h = 1469598103934665603ULL; for (u64 x : v) h = mix64(h ^ x);
  return h;
}

int main(int argc, char **argv) {
  std::string job, out_prog, out_stats, out_wide; int wide_restarts = 2000;
  bool cpu = false; int dev = 0, lg = 28, kmin = 6, kmax = 18, pop = 16, restarts = 24; double secs = 60; u64 seed = 1;
  Ctx C; C.rng.seed(1);
  u64 d2lim = 1ULL << 62; size_t mipt = 400000; int ydepth1 = 1; bool hubs = true; int maxiters = 1 << 30; bool compare = false; int dstats = 0;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto nx = [&]() { return std::string(argv[++i]); };
    if (a == "--job") job = nx();
    else if (a == "--out") out_prog = nx();
    else if (a == "--stats") out_stats = nx();
    else if (a == "--save-wide") out_wide = nx();
    else if (a == "--wide-restarts") wide_restarts = std::stoi(nx());
    else if (a == "--cpu") cpu = true;
    else if (a == "--gpu") dev = std::stoi(nx());
    else if (a == "--table-log2") lg = std::stoi(nx());
    else if (a == "--seconds") secs = std::stod(nx());
    else if (a == "--seed") seed = std::stoull(nx());
    else if (a == "--kmin") kmin = std::stoi(nx());
    else if (a == "--kmax") kmax = std::stoi(nx());
    else if (a == "--pop") pop = std::stoi(nx());
    else if (a == "--d2-limit") d2lim = std::stoull(nx());
    else if (a == "--items-per-target") mipt = std::stoull(nx());
    else if (a == "--ydepth1-every") ydepth1 = std::stoi(nx());
    else if (a == "--no-hubs") hubs = false;
    else if (a == "--max-iters") maxiters = std::stoi(nx());
    else if (a == "--compare-cpu") compare = true;
    else if (a == "--strat") C.force_strat = std::stoi(nx());
    else if (a == "--deep-budget") C.deep_budget = (u64)std::stod(nx());
    else if (a == "--deep-chunk") C.deep_chunk = (u64)std::stod(nx());
    else if (a == "--deep-targets") C.deep_targets = std::stoi(nx());
    else if (a == "--deep-max-gen") C.deep_max_gen = std::stod(nx());
    else if (a == "--no-z") C.zprobe = false;
    else if (a == "--trace") C.trace = true;
    else if (a == "--destroy-stats") dstats = std::stoi(nx());
    else { fprintf(stderr, "unknown arg %s\n", a.c_str()); return 2; }
  }
  Puzzle pz; std::vector<std::array<int, 4>> init;
  if (!read_job(job, pz, init)) { fprintf(stderr, "cannot read job\n"); return 2; }
  std::string err;
  if (!replay(pz, init, &err)) { fprintf(stderr, "init invalid: %s\n", err.c_str()); return 2; }
  Sol s0;
  if (!sol_from_program(pz, init, s0)) { fprintf(stderr, "init parse\n"); return 2; }
  s0 = dce(s0, pz.targets);
  if (dstats) {
    C.pz = &pz; C.rng.seed(seed);
    std::map<int, std::array<double, 5>> agg;
    for (int i = 0; i < dstats; ++i) {
      std::vector<u64> d = pick_destroy(C, s0, kmin, kmax);
      std::unordered_set<u64> ds(d.begin(), d.end());
      std::vector<u64> keep;
      for (u64 t : pz.targets) if (!ds.count(t)) keep.push_back(t);
      Sol sv = dce(s0, keep);
      std::unordered_set<u64> have; for (auto &n : sv.nodes) have.insert(n.v);
      int rem = 0; for (u64 t : ds) rem += !have.count(t);
      int freed = s0.len() - sv.len();
      auto &g = agg[C.last_strat];
      g[0]++; g[1] += freed; g[2] += rem; g[3] += freed == rem; g[4] = std::max<double>(g[4], freed - rem);
    }
    for (auto &[k, g] : agg)
      printf("%s strat %d n %.0f freed %.1f open %.1f hopeless %.0f%% max_slack %.0f\n", pz.id.c_str(), k, g[0], g[1] / g[0], g[2] / g[0], 100 * g[3] / g[0], g[4]);
    return 0;
  }
  Backend be; be.init(!cpu, dev, lg);
  Backend refbe;
  if (compare) { refbe.init(false, 0, lg); C.ref = &refbe; }
  C.pz = &pz; C.be = &be; C.rng.seed(seed); C.d2_limit = d2lim; C.max_items_per_target = mipt; C.ydepth1 = ydepth1; C.hubs = hubs;
  double t0 = now_s();
  C.deadline = t0 + secs;
  int init_len = (int)init.size();
  // Repeated values are recomputations that keep the start within R registers; a child is only
  // a new shorter DAG when it beats the count of distinct values.
  const int distinct = s0.len();
  int wide_len = distinct, wide_peak = 1 << 30; long genuine = 0;
  std::vector<std::array<int, 4>> best_prog = init; int best_len = init_len, best_peak = -1, best_wide = 1 << 30;
  std::vector<Sol> arch{s0};
  std::unordered_set<u64> seen{sol_hash(s0)};
  std::vector<double> trace;
  auto save_best = [&] { if (!out_prog.empty()) { std::ofstream f(out_prog); f << pz.id << "\n" << prog_str(best_prog) << "\n"; } };
  bool has_eligible_target = false;
  {
    std::unordered_set<u64> sv(pz.starts.begin(), pz.starts.end());
    for (u64 t : pz.targets) if (!sv.count(t)) { has_eligible_target = true; break; }
  }
  if (!has_eligible_target) {
    if (init_len > 0 && replay(pz, {}, &err)) {
      best_prog.clear(); best_len = 0; best_peak = (int)pz.starts.size(); save_best();
    }
  }
  while (has_eligible_target && now_s() - t0 < secs && C.st.iters < maxiters) {
    C.st.iters++;
    int pi;
    if (C.rng() % 2 == 0) {
      int bl = 1 << 30; std::vector<int> c;
      for (int i = 0; i < (int)arch.size(); ++i) { if (arch[i].len() < bl) { bl = arch[i].len(); c.clear(); } if (arch[i].len() == bl) c.push_back(i); }
      pi = c[C.rng() % c.size()];
    } else pi = (int)(C.rng() % arch.size());
    Sol parent = arch[pi];
    int slack = (C.rng() % 10 < 3) ? 1 + (int)(C.rng() % 3) : 0;
    std::vector<u64> destroy = pick_destroy(C, parent, kmin, kmax);
    if (destroy.empty()) continue;
    Sol child;
    int len = rebuild(C, parent, destroy, slack, child);
    if (len < 0) continue;
    u64 h = sol_hash(child);
    if (len < best_len) {
      double ts = now_s();
      std::vector<double> key(child.nodes.size(), -1.0);
      std::unordered_map<u64, int> ppos;
      for (int i = 0; i < (int)parent.nodes.size(); ++i) ppos[parent.nodes[i].v] = i;
      for (int i = child.ns; i < (int)child.nodes.size(); ++i) { auto it = ppos.find(child.nodes[i].v); if (it != ppos.end()) key[i] = it->second; }
      std::vector<std::array<int, 4>> prog; int peak;
      bool ok = schedule(child, key, pz.R, C.rng, len < distinct ? wide_restarts : restarts, prog, peak);
      C.st.t_sched += now_s() - ts;
      if (ok && replay(pz, prog, &err)) {
        best_len = (int)prog.size(); best_prog = prog; best_peak = peak; C.st.strict_wins++; save_best();
        trace.push_back(now_s() - t0);
        fprintf(stderr, "[%s] win %d -> %d peak %d t=%.1fs it=%ld\n", pz.id.c_str(), init_len, best_len, peak, now_s() - t0, C.st.iters);
      } else {
        C.st.wide_wins++;
        best_wide = std::min(best_wide, len);
        if (len < distinct) genuine++;
        if (len < distinct && (len < wide_len || (len == wide_len && peak < wide_peak)) && !out_wide.empty() && peak <= 64) {
          wide_len = len; wide_peak = peak;
          // job format plus the length to beat; registers in the program may exceed R
          std::ofstream f(out_wide);
          f << pz.id << "\n" << pz.L << " " << pz.R << "\n";
          for (size_t i = 0; i < pz.starts.size(); ++i) f << (i ? " " : "") << pz.starts[i];
          f << "\n";
          for (size_t i = 0; i < pz.targets.size(); ++i) f << (i ? " " : "") << pz.targets[i];
          f << "\n" << prog_str(prog) << "\n" << init_len << "\n";
        }
        fprintf(stderr, "[%s] wide %d (peak %d > %d)\n", pz.id.c_str(), len, peak, pz.R);
      }
    }
    if (!seen.count(h)) {
      seen.insert(h);
      if (len >= parent.len()) C.st.lateral++;
      if ((int)arch.size() < pop) arch.push_back(child);
      else {
        int wi = 0;
        for (int i = 1; i < (int)arch.size(); ++i) if (arch[i].len() > arch[wi].len() || (arch[i].len() == arch[wi].len() && C.rng() % 2)) wi = i;
        if (arch[wi].len() >= len) arch[wi] = child;
      }
    }
  }
  if (!replay(pz, best_prog, &err)) { fprintf(stderr, "final invalid: %s\n", err.c_str()); return 5; }
  save_best();
  int arch_best = 1 << 30; for (auto &a : arch) arch_best = std::min(arch_best, a.len());
  char buf[4096];
  snprintf(buf, sizeof buf,
           "{\"id\":\"%s\",\"init_len\":%d,\"best_len\":%d,\"best_peak\":%d,\"best_wide_len\":%d,\"distinct\":%d,\"genuine_wide\":%ld,\"archive_best\":%d,\"archive_size\":%zu,"
           "\"iters\":%ld,\"rebuild_ok\":%ld,\"rebuild_abort\":%ld,\"strict_wins\":%ld,\"wide_wins\":%ld,\"lateral\":%ld,\"hub_steps\":%ld,\"hub_chain_steps\":%ld,\"deep_probes\":%ld,\"deep_hits\":%ld,\"deep_exhausted\":%ld,\"ref_deep\":%ld,\"deep_y\":%ld,\"deep_z\":%ld,\"saturated\":%ld,\"t_z\":%.2f,"
           "\"closes_oracle\":[%ld,%ld,%ld,%ld,%ld,%ld,%ld,%ld],\"closes_fallback\":%ld,\"oracle_better_than_fallback\":%ld,\"oracle_tie\":%ld,\"ref_checks\":%ld,"
           "\"t_build\":%.2f,\"t_items\":%.2f,\"t_y\":%.2f,\"t_host\":%.2f,\"t_sched\":%.2f,\"wall\":%.2f,"
           "\"max_table\":%llu,\"max_pool\":%llu,\"max_d1\":%llu,\"max_items\":%llu,\"table_log2\":%d,\"gpu\":%d}",
           pz.id.c_str(), init_len, best_len, best_peak, best_wide == (1 << 30) ? -1 : best_wide, distinct, genuine, arch_best, arch.size(),
           C.st.iters, C.st.rebuild_ok, C.st.rebuild_abort, C.st.strict_wins, C.st.wide_wins, C.st.lateral, C.st.hub_steps, C.st.hub_chain_steps, C.st.deep_probes, C.st.deep_hits, C.st.deep_exhausted, C.st.ref_deep, C.st.deep_y, C.st.deep_z, be.saturated, be.t_z,
           C.st.closes_oracle[0], C.st.closes_oracle[1], C.st.closes_oracle[2], C.st.closes_oracle[3], C.st.closes_oracle[4],
           C.st.closes_oracle[5], C.st.closes_oracle[6], C.st.closes_oracle[7], C.st.closes_fallback, C.st.oracle_better_than_fallback, C.st.oracle_tie, C.st.ref_checks,
           be.t_build, be.t_items, be.t_y, C.st.t_host, C.st.t_sched, now_s() - t0,
           C.st.max_table, C.st.max_pool, C.st.max_d1, C.st.max_items, lg, cpu ? 0 : 1);
  if (!out_stats.empty()) { std::ofstream f(out_stats); f << buf << "\n"; }
  printf("%s\n", buf);
  return 0;
}
