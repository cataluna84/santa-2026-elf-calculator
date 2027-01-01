// Clean-Room Grand-Canonical Value-Set Annealer + CF Latent-Base Injection
// + Exact Quotient-Remainder / MITM Multi-Step Cone Rebuild + 2-Lineage Union-Cooling
//
// First-principles C++20 engine reusing only our clean-room reg_sched.hpp
// and verifier.hpp. Zero external code or public CSV contact.

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <omp.h>
#include <sstream>
#include <string>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "reg_sched.hpp"
#include "verifier.hpp"

namespace cleanroom_gcg {

using u64 = uint64_t;
__extension__ using u128 = unsigned __int128;

inline double now_sec() {
    return std::chrono::duration<double>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

inline int bit_len(u64 x) noexcept {
    return x == 0 ? 0 : (64 - std::countl_zero(x));
}

inline u64 gcd_u64(u64 a, u64 b) noexcept {
    while (b != 0) {
        u64 t = a % b;
        a = b;
        b = t;
    }
    return a;
}

inline u64 splitmix64(u64 x) noexcept {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

struct Rng {
    u64 s;
    explicit Rng(u64 seed = 1)
        : s(seed * 0x9e3779b97f4a7c15ULL + 0x123456789abcdefULL) {}
    inline u64 next() noexcept {
        s += 0x9e3779b97f4a7c15ULL;
        u64 z = s;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    inline int below(int n) noexcept {
        return n <= 1 ? 0 : static_cast<int>(((next() >> 32) * static_cast<u64>(n)) >> 32);
    }
    inline double u() noexcept {
        return static_cast<double>(next() >> 11) * 0x1.0p-53;
    }
};

// ============================================================================
// Continued-Fraction Convergent & GCD Latent-Base Bank
// ============================================================================

struct CFSeed {
    u64 base = 0;
    u64 product = 0;
    double score = 0.0;
};

struct CFBank {
    std::vector<CFSeed> seeds;
    std::vector<u64> all_values;
    std::vector<u64> targets_sorted;

    void build(const std::vector<u64>& starts,
               const std::vector<u64>& targets,
               u64 value_limit) {
        seeds.clear();
        all_values.clear();
        targets_sorted.clear();
        std::unordered_set<u64> start_set(starts.begin(), starts.end());
        std::vector<u64> tg;
        tg.reserve(targets.size());
        for (u64 t : targets) {
            if (t >= 16 && !start_set.count(t)) tg.push_back(t);
        }
        std::sort(tg.begin(), tg.end());
        tg.erase(std::unique(tg.begin(), tg.end()), tg.end());
        targets_sorted = tg;
        const int m = static_cast<int>(tg.size());
        if (m < 2) return;

        std::unordered_map<u64, double> base_score;
        std::unordered_map<u64, u64> best_prod;
        base_score.reserve(2048);

        auto note_base = [&](u64 g, u64 prod, double sc) {
            if (g < (u64{1} << 8) || g > value_limit) return;
            if (start_set.count(g)) return;
            auto it = base_score.find(g);
            if (it == base_score.end()) {
                base_score[g] = sc;
                if (prod >= 2 && prod <= value_limit) best_prod[g] = prod;
            } else {
                it->second += sc;
                if (prod >= 2 && prod <= value_limit && !best_prod.count(g)) {
                    best_prod[g] = prod;
                }
            }
        };

        const u64 min_cf_base = u64{1} << 12;
        const u64 max_cf_base = std::min(value_limit, u64{1} << 30);
        const u64 max_q = u64{1} << 24;

        for (int i = 0; i < m; ++i) {
            const u64 tb = tg[i];
            const int bits_b = bit_len(tb);
            for (int j = i + 1; j < m; ++j) {
                const u64 ta = tg[j];
                const int bits_a = bit_len(ta);

                u64 g_exact = gcd_u64(ta, tb);
                if (g_exact >= (u64{1} << 8) && g_exact <= (u64{1} << 44)) {
                    note_base(g_exact, 0, 8.0 + 0.3 * bit_len(g_exact));
                }

                if (tb >= min_cf_base && tb <= max_cf_base) {
                    u64 q0 = ta / tb;
                    if (q0 >= 2 && q0 <= max_q) {
                        u64 p0 = q0 * tb;
                        u64 r0 = ta - p0;
                        if (bit_len(r0) + 4 < bits_a) {
                            note_base(tb, p0, 3.0);
                        }
                    }
                }

                u64 num = ta, den = tb;
                u64 p_prev = 0, p_cur = 1;
                u64 q_prev = 1, q_cur = 0;
                for (int step = 0; step < 36 && den != 0; ++step) {
                    u64 a = num / den;
                    u64 rem = num % den;
                    u128 p_next = static_cast<u128>(a) * p_cur + p_prev;
                    u128 q_next = static_cast<u128>(a) * q_cur + q_prev;
                    if (p_next > max_q || q_next > max_q) break;
                    p_prev = p_cur;
                    p_cur = static_cast<u64>(p_next);
                    q_prev = q_cur;
                    q_cur = static_cast<u64>(q_next);
                    num = den;
                    den = rem;

                    if (p_cur == 0 || q_cur == 0) continue;
                    u64 ga = ta / p_cur;
                    u64 gb = tb / q_cur;
                    u64 cands[3] = {std::min(ga, gb), ga, ga + 1};
                    for (int ci = 0; ci < 3; ++ci) {
                        u64 g = cands[ci];
                        if (g < min_cf_base || g > max_cf_base) continue;
                        if (static_cast<u128>(p_cur) * g > value_limit) continue;
                        if (static_cast<u128>(q_cur) * g > value_limit) continue;
                        u64 pa = p_cur * g;
                        u64 pb = q_cur * g;
                        u64 ra = ta >= pa ? (ta - pa) : (pa - ta);
                        u64 rb = tb >= pb ? (tb - pb) : (pb - tb);
                        int cost_bits = bit_len(g) + bit_len(p_cur) + bit_len(q_cur) +
                                        (ra ? bit_len(ra) : 0) + (rb ? bit_len(rb) : 0);
                        int saving = (bits_a + bits_b) - cost_bits;
                        if (saving >= 6) {
                            note_base(g, pa, 1.0 + 0.25 * saving);
                            break;
                        }
                    }
                }
            }
        }

        if (base_score.empty()) return;

        std::vector<std::pair<double, u64>> raw;
        raw.reserve(base_score.size());
        for (const auto& [g, sc] : base_score) raw.push_back({sc, g});
        std::sort(raw.begin(), raw.end(),
                  [](const auto& a, const auto& b) { return a.first > b.first; });
        if (raw.size() > 256) raw.resize(256);

        for (auto& [sc, g] : raw) {
            int aligned = 0;
            u64 tol = std::max<u64>(u64{1} << 10, g >> 6);
            for (u64 t : tg) {
                if (t < g) continue;
                u64 r = t % g;
                u64 dist = std::min(r, g - r);
                if (dist == 0) aligned += 3;
                else if (dist <= tol) aligned += 1;
            }
            double total_sc = sc + 4.0 * aligned;
            u64 prod = best_prod.count(g) ? best_prod[g] : 0;
            seeds.push_back({g, prod, total_sc});
        }

        std::sort(seeds.begin(), seeds.end(),
                  [](const CFSeed& a, const CFSeed& b) { return a.score > b.score; });
        if (seeds.size() > 128) seeds.resize(128);

        std::unordered_set<u64> seen;
        for (const auto& s : seeds) {
            if (seen.insert(s.base).second) all_values.push_back(s.base);
            if (s.product >= 2 && s.product <= value_limit && seen.insert(s.product).second) {
                all_values.push_back(s.product);
            }
        }
    }
};

// ============================================================================
// Grand-Canonical Acyclic Value-Set State
// ============================================================================

constexpr int MAXN = 768;
constexpr int HB = 12;          // 4096-slot value hash table
constexpr int CB = 22;          // 4M-slot pair-relation multiplicity table (4x fewer FPs!)
constexpr int TABU_SZ = 2048;
constexpr int S1B = 18;         // 262,144-slot stamped exact S1(K) hash table

struct AnnealStats {
    u64 steps = 0;
    u64 adds = 0;
    u64 hub_adds = 0;
    u64 cf_adds = 0;
    u64 removes = 0;
    u64 swaps_k1 = 0;
    u64 swaps_k2 = 0;
    u64 uphill_1to2 = 0;
    u64 qr_attempts = 0;
    u64 qr_wins = 0;
    u64 qr_neutral = 0;
    u64 qr_uphill = 0;
    u64 cone_attempts = 0;
    u64 cone_wins = 0;
    u64 ruin_rebuilds = 0;
    u64 union_wins = 0;
    u64 packs_tried = 0;
    u64 packs_ok = 0;
};

struct StampedS1 {
    static constexpr size_t SZ = size_t{1} << S1B;
    static constexpr size_t MASK = SZ - 1;
    std::vector<u64> key;
    std::vector<uint32_t> stamp;
    std::vector<int16_t> p;
    std::vector<int16_t> q;
    std::vector<u64> vals;
    uint32_t cur = 0;

    StampedS1() : key(SZ, 0), stamp(SZ, 0), p(SZ, -1), q(SZ, -1) {
        vals.reserve(90000);
    }

    inline void clear() noexcept {
        ++cur;
        if (cur == 0) {
            std::fill(stamp.begin(), stamp.end(), uint32_t{0});
            cur = 1;
        }
        vals.clear();
    }

    static inline size_t hash(u64 v) noexcept {
        return static_cast<size_t>((v * 0x9e3779b97f4a7c15ULL) >> (64 - S1B));
    }

    inline void insert(u64 v, int16_t a, int16_t b) noexcept {
        if (v == 0) return;
        size_t h = hash(v);
        for (size_t probe = 0; probe < 24; ++probe) {
            if (stamp[h] != cur) {
                stamp[h] = cur;
                key[h] = v;
                p[h] = a;
                q[h] = b;
                vals.push_back(v);
                return;
            }
            if (key[h] == v) return;
            h = (h + 1) & MASK;
        }
    }

    inline bool find(u64 v, int16_t& out_p, int16_t& out_q) const noexcept {
        if (v == 0) return false;
        size_t h = hash(v);
        for (size_t probe = 0; probe < 24; ++probe) {
            if (stamp[h] != cur) return false;
            if (key[h] == v) {
                out_p = p[h];
                out_q = q[h];
                return true;
            }
            h = (h + 1) & MASK;
        }
        return false;
    }
};

struct BridgePlan {
    int na = 0;
    u64 v[8]{};
    int16_t p[8]{};   // >=0: existing slot in K; -2: unit 1; -10-k: newly added bridge node k
    int16_t q[8]{};
};

class GCGState {
public:
    u64 L = 0;
    int nstart = 0;
    int nn = 0;
    u64 val[MAXN]{};
    double inv[MAXN]{};
    uint8_t fixed[MAXN]{};
    uint8_t is_start[MAXN]{};
    uint8_t is_target[MAXN]{};
    uint8_t origin[MAXN]{};
    u64 born_step[MAXN]{};
    int16_t ord[MAXN]{};
    int16_t pos[MAXN]{};
    int16_t par[MAXN][2]{};
    uint16_t use_cnt[MAXN]{};
    std::vector<std::pair<int16_t, int16_t>> der[MAXN];
    std::vector<int16_t> freeSlots;
    std::vector<uint16_t> cnt;
    u64 hkey[1 << HB]{};
    int16_t hslot[1 << HB]{};
    u64 tabuKey[TABU_SZ]{};
    u64 tabuUntil[TABU_SZ]{};
    Rng rng;
    AnnealStats st;
    int best_size = 1 << 30;
    int best_active = 1 << 30;
    StampedS1 s1_idx;

    explicit GCGState(u64 seed) : cnt(size_t{1} << CB, 0), rng(seed) {}

    inline int size() const noexcept { return nn - nstart; }

    static inline size_t hh(u64 v) noexcept {
        return static_cast<size_t>((v * 0x9e3779b97f4a7c15ULL) >> (64 - HB));
    }
    static inline size_t ch(u64 v) noexcept {
        return static_cast<size_t>((v * 0xd6e8feb86659fd93ULL) >> (64 - CB));
    }

    inline int look(u64 v) const noexcept {
        if (v == 0) return -1;
        size_t h = hh(v);
        constexpr size_t M = (1u << HB) - 1u;
        while (hkey[h]) {
            if (hkey[h] == v) return hslot[h];
            h = (h + 1) & M;
        }
        return -1;
    }

    void reset() {
        nn = 0;
        nstart = 0;
        std::memset(hkey, 0, sizeof(hkey));
        std::memset(hslot, 0, sizeof(hslot));
        std::memset(tabuKey, 0, sizeof(tabuKey));
        std::memset(tabuUntil, 0, sizeof(tabuUntil));
        std::memset(fixed, 0, sizeof(fixed));
        std::memset(is_start, 0, sizeof(is_start));
        std::memset(is_target, 0, sizeof(is_target));
        std::memset(origin, 0, sizeof(origin));
        std::memset(born_step, 0, sizeof(born_step));
        std::memset(use_cnt, 0, sizeof(use_cnt));
        std::fill(cnt.begin(), cnt.end(), uint16_t{0});
        for (int i = 0; i < MAXN; ++i) der[i].clear();
        freeSlots.clear();
        freeSlots.reserve(MAXN);
        for (int i = MAXN - 1; i >= 0; --i) {
            freeSlots.push_back(static_cast<int16_t>(i));
        }
        best_size = 1 << 30;
        best_active = 1 << 30;
    }

    bool init(const std::vector<u64>& starts,
              const std::vector<u64>& targets,
              const std::vector<u64>& values,
              u64 limit,
              const std::vector<uint8_t>* origins = nullptr) {
        reset();
        L = limit;
        std::unordered_set<u64> tset(targets.begin(), targets.end());

        for (u64 v : starts) {
            if (look(v) < 0) {
                if (nn >= MAXN - 16) return false;
                const int s = addNode(v, 3);
                fixed[s] = 1;
                is_start[s] = 1;
                is_target[s] = tset.count(v) ? 1 : 0;
                born_step[s] = 0;
                par[s][0] = par[s][1] = -1;
                append(s);
            }
        }
        nstart = nn;

        for (size_t idx = 0; idx < values.size(); ++idx) {
            const u64 v = values[idx];
            if (v == 0 || v > L) return false;
            const int existing = look(v);
            if (existing >= 0) {
                if (origins && idx < origins->size()) {
                    origin[existing] |= (*origins)[idx];
                }
                continue;
            }
            if (nn >= MAXN - 16) return false;
            const uint8_t orig = (origins && idx < origins->size()) ? (*origins)[idx] : 3;
            const int s = addNode(v, orig);
            is_target[s] = tset.count(v) ? 1 : 0;
            fixed[s] = is_target[s];
            born_step[s] = 0;
            append(s);
        }

        std::memset(known, 0, sizeof(known));
        for (int i = 0; i < nstart; ++i) known[ord[i]] = 1;
        for (int i = nstart; i < nn; ++i) {
            int16_t p = -1, q = -1;
            if (!derive(ord[i], p, q)) return false;
            par[ord[i]][0] = p;
            par[ord[i]][1] = q;
            known[ord[i]] = 1;
        }
        for (u64 t : targets) {
            if (look(t) < 0) return false;
        }
        recount_uses();
        best_size = size();
        best_active = compute_active_size();
        return true;
    }

    std::vector<u64> export_active_values() const {
        uint8_t act[MAXN]{};
        mark_active(act);
        std::vector<u64> out;
        out.reserve(static_cast<size_t>(size()));
        for (int i = nstart; i < nn; ++i) {
            if (act[ord[i]]) out.push_back(val[ord[i]]);
        }
        return out;
    }

    void mark_active(uint8_t* act) const {
        std::memset(act, 0, MAXN);
        for (int i = 0; i < nn; ++i) {
            const int s = ord[i];
            if (is_target[s]) act[s] = 1;
        }
        for (int i = nn - 1; i >= nstart; --i) {
            const int s = ord[i];
            if (!act[s]) continue;
            const int p = par[s][0], q = par[s][1];
            if (p >= 0) act[p] = 1;
            if (q >= 0) act[q] = 1;
        }
    }

    int compute_active_size(u64* out_hash = nullptr) const {
        uint8_t act[MAXN]{};
        mark_active(act);
        int c = 0;
        u64 h = 0x517cc1b727220a95ULL;
        for (int i = nstart; i < nn; ++i) {
            const int s = ord[i];
            if (act[s]) {
                ++c;
                h ^= splitmix64(val[s]);
            }
        }
        if (out_hash) *out_hash = h;
        return c;
    }

    bool audit() const {
        for (int i = 0; i < nn; ++i) {
            const int s = ord[i];
            if (pos[s] != i) return false;
            if (look(val[s]) != s) return false;
            if (i < nstart) {
                if (!is_start[s] || !fixed[s]) return false;
                continue;
            }
            const int p = par[s][0], q = par[s][1];
            if (p == -2) {
                if (val[s] != 1) return false;
                continue;
            }
            if (p < 0 || q < 0 || pos[p] >= i || pos[q] >= i) return false;
            const u64 a = std::max(val[p], val[q]);
            const u64 b = std::min(val[p], val[q]);
            const u64 v = val[s];
            const bool ok = (static_cast<u128>(a) + b == v) ||
                            (a > b && a - b == v) ||
                            (static_cast<u128>(a) * b == v) ||
                            (b != 0 && a % b == 0 && a / b == v);
            if (!ok) return false;
        }
        return true;
    }

    bool consistent() const {
        std::vector<uint16_t> c2(cnt.size(), 0);
        for (int i = 0; i < nn; ++i) {
            for (int j = i + 1; j < nn; ++j) {
                const u64 a = std::max(val[ord[i]], val[ord[j]]);
                const u64 b = std::min(val[ord[i]], val[ord[j]]);
                if (a <= L - b) ++c2[ch(a + b)];
                ++c2[ch(a - b)];
                if (b != 1) {
                    if (static_cast<u128>(a) * b <= L) ++c2[ch(a * b)];
                    if (a % b == 0) ++c2[ch(a / b)];
                }
            }
        }
        for (int i = 0; i < nn; ++i) {
            const u64 a = val[ord[i]];
            if (a <= L - a) ++c2[ch(a + a)];
            if (a != 1 && static_cast<u128>(a) * a <= L) ++c2[ch(a * a)];
        }
        if (c2 != cnt) return false;
        for (int i = 0; i < nn; ++i) {
            const int s = ord[i];
            for (const auto& d : der[s]) {
                if (look(val[d.first]) != d.first || look(val[d.second]) != d.second)
                    return false;
            }
        }
        return true;
    }

    // ========================================================================
    // Move 1A: Plain Bit-Stratified Spare Addition + CF Latent-Base Injection
    // Keeps added spare alive (no immediate prune!) so grand-canonical heating
    // genuinely raises surplus to ~z and builds new mid-layer hubs.
    // ========================================================================
    bool moveAddSpare(double z,
                      int local_best,
                      const CFBank* cf_bank,
                      double p_cf,
                      bool union_mode,
                      int max_spares = 28) {
        if (nn >= MAXN - 16) return false;
        const int spares = std::max(0, size() - local_best);
        if (spares >= max_spares) return false;

        if (cf_bank && !cf_bank->all_values.empty() && rng.u() < p_cf) {
            if (tryInjectCF(*cf_bank, spares < max_spares - 2)) {
                ++st.cf_adds;
                return true;
            }
        }

        const int n_pairs = union_mode ? 24 : 14;
        const int upper_lo = nstart + (nn - nstart) / 3;
        u64 best_w = 0;
        int best_a = -1, best_b = -1;
        int best_cnt = 0;
        double best_sc = -1e9;

        auto eval_cand = [&](u64 w, int a, int b, int op_kind) {
            if (w == 0 || look(w) >= 0 || isTabu(w)) return;
            const int c = static_cast<int>(cnt[ch(w)]);
            const int bl = bit_len(w);
            double sc = 10.0 * std::min(c, 3) + rng.u() * 4.5;
            if (c >= 2 && bl >= 13) sc += 14.0;
            else if (c >= 2) sc += 3.0;
            if (bl >= 15 && bl <= 32) sc += 9.0;    // L1 15..32-bit helper sweet spot!
            else if (bl > 32 && bl <= 50 && c >= 2) sc += 6.0;
            if (op_kind == 3) sc += 6.0;
            if (union_mode && (origin[a] ^ origin[b]) == 3) sc += 14.0;
            if (sc > best_sc) {
                best_sc = sc;
                best_w = w;
                best_a = a;
                best_b = b;
                best_cnt = c;
            }
        };

        for (int t = 0; t < n_pairs; ++t) {
            int a = ord[rng.below(nn)];
            int b = (t < n_pairs / 2 && upper_lo < nn)
                        ? ord[upper_lo + rng.below(nn - upper_lo)]
                        : ord[rng.below(nn)];
            if (a == b) {
                const u64 x = val[a];
                if (x <= L - x) eval_cand(x + x, a, a, 0);
                if (x != 1 && static_cast<u128>(x) * x <= L) eval_cand(x * x, a, a, 2);
                continue;
            }
            const int hi = (val[a] >= val[b]) ? a : b;
            const int lo = (hi == a) ? b : a;
            const u64 x = val[hi], y = val[lo];
            if (x <= L - y) eval_cand(x + y, hi, lo, 0);
            if (x > y) eval_cand(x - y, hi, lo, 1);
            if (y != 1) {
                if (static_cast<u128>(x) * y <= L) eval_cand(x * y, hi, lo, 2);
                if (x > y) {
                    const u64 q = divx(x, y, inv[lo]);
                    if (q) eval_cand(q, hi, lo, 3);
                }
            }
        }

        if (best_w == 0) return false;
        if (z < 0.5 && best_cnt < 2) return false;

        const uint8_t new_orig =
            union_mode ? static_cast<uint8_t>((origin[best_a] | origin[best_b]) & 3) : 3;
        const int s = insertDerivedNode(best_w, best_a, best_b, new_orig);
        if (s < 0) return false;
        ++st.adds;
        return true;
    }

    // ========================================================================
    // Move 1B: Full Hub Insertion + Cascading Global Prune
    // Inserts a high-multiplicity hub `s` and tests all non-fixed nodes in
    // random order (cascading up freed cones). Keeps `s` if >=1 node removed,
    // else keeps with hot Metropolis probability or rolls back cleanly.
    // ========================================================================
    bool moveHubInsert(double z, int local_best, bool union_mode) {
        if (nn >= MAXN - 16) return false;
        const int spares = std::max(0, size() - local_best);
        if (z <= 0.0 && spares >= 2) return false;
        if (spares >= 28) return false;

        u64 best_w = 0;
        int best_a = -1, best_b = -1;
        int best_c = 2;
        const int upper_lo = nstart + (nn - nstart) / 3;
        for (int t = 0; t < 48; ++t) {
            int a = ord[rng.below(nn)];
            int b = (t < 24 && upper_lo < nn)
                        ? ord[upper_lo + rng.below(nn - upper_lo)]
                        : ord[rng.below(nn)];
            const u64 x = std::max(val[a], val[b]);
            const u64 y = std::min(val[a], val[b]);
            u64 w = 0;
            const int o = rng.below(4);
            if (o == 0) { if (x <= L - y) w = x + y; }
            else if (o == 1) { if (x > y) w = x - y; }
            else if (o == 2) { if (y != 1 && static_cast<u128>(x) * y <= L) w = x * y; }
            else { if (y != 1 && x > y) w = divx(x, y, inv[(val[a] < val[b]) ? a : b]); }
            if (w == 0 || look(w) >= 0 || isTabu(w)) continue;
            int c = static_cast<int>(cnt[ch(w)]);
            if (union_mode && (origin[a] ^ origin[b]) == 3) c += 2;
            if (c > best_c) {
                best_c = c;
                best_w = w;
                best_a = a;
                best_b = b;
            }
        }
        if (best_w == 0) return false;

        const uint8_t new_orig =
            union_mode ? static_cast<uint8_t>((origin[best_a] | origin[best_b]) & 3) : 3;
        const int s = insertDerivedNode(best_w, best_a, best_b, new_orig);
        if (s < 0) return false;
        ++st.hub_adds;

        // Full shuffled scan over all non-fixed nodes != s (cascading!)
        int16_t list[MAXN];
        int k = 0, removed = 0;
        for (int i = nstart; i < nn; ++i) {
            if (!fixed[ord[i]] && ord[i] != s) list[k++] = ord[i];
        }
        for (int i = k - 1; i > 0; --i) std::swap(list[i], list[rng.below(i + 1)]);
        for (int i = 0; i < k; ++i) {
            const int16_t u = list[i];
            if (look(val[u]) != u) continue;
            closure(&u, 1);
            if (nu == 0) {
                commitRemove(&u, 1);
                ++removed;
                ++st.removes;
            }
        }
        if (removed > 0) return true;
        // Keep as hot spare with Metropolis probability, else roll back s
        const double p_keep = (z > 0.1) ? std::min(0.45, z / static_cast<double>(spares + 3.0)) : 0.04;
        if (rng.u() < p_keep) return true;
        const int16_t S = static_cast<int16_t>(s);
        if (look(val[S]) == S) {
            closure(&S, 1);
            if (nu == 0) commitRemove(&S, 1);
        }
        return false;
    }

    // ========================================================================
    // Move 2: Grand-Canonical Removal + 1->1 / 2->1 / 2->2 / Uphill 1->2 Swaps
    // ========================================================================
    bool moveRemoveOrSwap(double z, int local_best, double p_two = 0.14) {
        if (nn <= nstart) return false;
        const int spares = std::max(0, size() - local_best);

        int x = -1;
        const u64 grace = (z > 0.4) ? 140ULL : 0ULL;
        for (int t = 0; t < 32; ++t) {
            const int s = ord[nstart + rng.below(nn - nstart)];
            if (fixed[s]) continue;
            if (grace > 0 && spares < static_cast<int>(z) + 1 && born_step[s] + grace > st.steps && rng.below(5) != 0)
                continue;
            x = s;
            break;
        }
        if (x < 0) x = randNonFixed();
        if (x < 0) return false;

        int16_t xs[2] = {static_cast<int16_t>(x), -1};
        int m = 1;

        if (rng.u() < p_two) {
            int y = -1;
            if (rng.below(2) == 0) y = par[x][rng.below(2)];
            if (y < 0 || fixed[y] || y == x) {
                if (!der[x].empty()) {
                    const auto& d = der[x][static_cast<size_t>(rng.below(static_cast<int>(der[x].size())))];
                    y = rng.below(2) ? d.first : d.second;
                }
            }
            if (y >= 0 && y != x && !fixed[y]) {
                xs[1] = static_cast<int16_t>(y);
                m = 2;
            }
        }

        closure(xs, m);
        if (nu == 0) {
            // During active heating below target fugacity z, protect very fresh spares
            if (z > 0.6 && spares < static_cast<int>(z) && m == 1 && born_step[x] + 200ULL > st.steps) {
                if (rng.u() < 0.70) return false;
            }
            commitRemove(xs, m);
            st.removes += static_cast<u64>(m);
            return true;
        }
        if (nu > 10) return false;

        BridgePlan bp;
        if (findBridge1(xs, m, bp, false)) {
            commitPlan(xs, m, bp);
            if (m == 2) ++st.swaps_k2; else ++st.swaps_k1;
            return true;
        }
        if (m == 2 && findFastBridge2(xs, m, bp)) {
            commitPlan(xs, m, bp);
            ++st.swaps_k2;
            return true;
        }
        // Uphill 1 -> 2 swap during heating: melts frozen chain/hub nodes!
        if (m == 1 && z > 0.6 && spares < static_cast<int>(z) + 3 && nn < MAXN - 16 && nu <= 4) {
            const double p_up = std::min(0.45, 0.35 * z / static_cast<double>(spares + 1.5));
            if (rng.u() < p_up && findFastBridge2(xs, m, bp)) {
                commitPlan(xs, m, bp);
                ++st.uphill_1to2;
                return true;
            }
        }
        return false;
    }

    // Collect true exclusive MFFC of `root` (up to `max_f` non-fixed nodes, handling diamonds!)
    int collectTrueMFFC(int root, int16_t* cone, int max_f) const {
        // Gather ancestors of root up to depth 4 (excluding starts & fixed nodes)
        int16_t anc[64];
        uint8_t is_anc[MAXN]{};
        int na = 0;
        int16_t qbuf[64];
        int qh = 0, qt = 0;
        qbuf[qt++] = static_cast<int16_t>(root);
        while (qh < qt && na < 48) {
            const int u = qbuf[qh++];
            for (int pi = 0; pi < 2 && na < 48; ++pi) {
                const int p = par[u][pi];
                if (p < 0 || fixed[p] || is_anc[p]) continue;
                is_anc[p] = 1;
                anc[na++] = static_cast<int16_t>(p);
                qbuf[qt++] = static_cast<int16_t>(p);
            }
        }
        if (na == 0) return 0;

        // Count external consumers (outside cone U {root}) for each ancestor!
        uint16_t ext_use[MAXN]{};
        uint8_t in_c[MAXN]{};
        for (int i = 0; i < na; ++i) ext_use[anc[i]] = use_cnt[anc[i]];

        // Decrement for `root`
        if (par[root][0] >= 0 && is_anc[par[root][0]]) --ext_use[par[root][0]];
        if (par[root][1] >= 0 && par[root][1] != par[root][0] && is_anc[par[root][1]])
            --ext_use[par[root][1]];

        int f = 0;
        bool prog = true;
        while (prog && f < max_f) {
            prog = false;
            for (int i = 0; i < na && f < max_f; ++i) {
                const int a = anc[i];
                if (in_c[a] || ext_use[a] > 0) continue;
                in_c[a] = 1;
                cone[f++] = static_cast<int16_t>(a);
                prog = true;
                if (par[a][0] >= 0 && is_anc[par[a][0]]) --ext_use[par[a][0]];
                if (par[a][1] >= 0 && par[a][1] != par[a][0] && is_anc[par[a][1]])
                    --ext_use[par[a][1]];
            }
        }
        return f;
    }

    // ========================================================================
    // Move 3: Fast Stamped-S1 Deep Cone Rebuilder (m = 0..6, True MFFC!)
    // Handles targets AND 16..52-bit intermediate cones, strict + neutral + uphill!
    // ========================================================================
    bool moveTargetQRRebuild(int forced_root,
                             bool allow_neutral,
                             bool allow_uphill,
                             const CFBank* cf_bank = nullptr) {
        if (nn <= nstart + 2) return false;
        ++st.qr_attempts;

        int root = forced_root;
        if (root < 0) {
            // 55%: pick a target; 45%: pick any 16..52-bit non-start intermediate node!
            if (rng.below(20) < 11) {
                int tbuf[64];
                int nt = 0;
                for (int i = nstart; i < nn && nt < 64; ++i) {
                    if (is_target[ord[i]]) tbuf[nt++] = ord[i];
                }
                if (nt > 0) root = tbuf[rng.below(nt)];
            }
            if (root < 0) {
                for (int t = 0; t < 24; ++t) {
                    const int s = ord[nstart + rng.below(nn - nstart)];
                    if (bit_len(val[s]) >= 14) { root = s; break; }
                }
                if (root < 0) root = ord[nstart + rng.below(nn - nstart)];
            }
        }
        if (root < 0 || is_start[root]) return false;

        int16_t cone[8];
        const int f = collectTrueMFFC(root, cone, 7);
        if (f < 1) return false;

        closure(cone, f);
        if (nu == 0) {
            commitRemove(cone, f);
            ++st.qr_wins;
            return true;
        }
        if (nu != 1) {
            if (nu <= 5 && f >= 2) {
                BridgePlan bp;
                if (findBridge1(cone, f, bp, false)) {
                    commitPlan(cone, f, bp);
                    if (1 < f) ++st.qr_wins; else ++st.qr_neutral;
                    return true;
                }
            }
            return false;
        }

        const int max_m_strict = std::min(f - 1, 6);
        int max_m = max_m_strict;
        if (allow_neutral) max_m = std::max(max_m, std::min(f, 5));
        if (allow_uphill && nn < MAXN - 16) max_m = std::max(max_m, std::min(f + 1, 5));
        if (max_m < 1) return false;

        const u64 T = val[U[0]];
        BridgePlan best_bp;
        best_bp.na = 99;

        // Fast exact m = 1 check first (no S1Index build needed if m=1 hits!)
        {
            BridgePlan bp;
            if (findBridge1(cone, f, bp, false)) {
                best_bp = bp;
            }
        }

        // Exact Stamped-S1 MITM + Remainder/Quotient Backward Beam for m = 2..max_m!
        if (best_bp.na > 1 && max_m >= 2) {
            BridgePlan bp;
            const bool forbid_same = (allow_neutral || allow_uphill);
            if (findQRBridgeForSingle(T, cone, f, std::min(max_m, best_bp.na - 1),
                                      cf_bank, forbid_same, bp)) {
                if (bp.na < best_bp.na) best_bp = bp;
            }
        }

        if (best_bp.na <= max_m) {
            if (best_bp.na >= f) {
                int same = 0;
                for (int i = 0; i < best_bp.na; ++i) {
                    if (isInRemoved(best_bp.v[i], cone, f)) ++same;
                }
                if (same == best_bp.na) return false;
            }
            commitPlan(cone, f, best_bp);
            if (best_bp.na < f) ++st.qr_wins;
            else if (best_bp.na == f) ++st.qr_neutral;
            else ++st.qr_uphill;
            return true;
        }
        return false;
    }

    // Deterministic full sweep of targets & MFFC>=2 intermediates with Deep Cone Rebuilder
    int quenchQRPass(const CFBank* cf_bank = nullptr) {
        int wins = 0;
        std::vector<int16_t> roots;
        roots.reserve(static_cast<size_t>(nn - nstart));
        for (int i = nstart; i < nn; ++i) {
            const int s = ord[i];
            if (is_target[s] || (use_cnt[s] >= 2 && bit_len(val[s]) >= 18)) {
                roots.push_back(static_cast<int16_t>(s));
            }
        }
        for (int i = static_cast<int>(roots.size()) - 1; i > 0; --i) {
            std::swap(roots[i], roots[rng.below(i + 1)]);
        }
        for (int16_t r : roots) {
            if (look(val[r]) != r) continue;
            if (moveTargetQRRebuild(r, false, false, cf_bank)) {
                ++wins;
            }
        }
        return wins;
    }

    // Shared 2..4-consumer hub knockout + exclusive MFFC rebuild (pairHubRebuild)
    bool moveSharedHubRebuild(bool allow_neutral, bool allow_uphill, const CFBank* cf_bank = nullptr) {
        if (nn <= nstart + 2) return false;
        ++st.cone_attempts;
        int hub = -1;
        for (int t = 0; t < 32; ++t) {
            const int s = ord[nstart + rng.below(nn - nstart)];
            if (!fixed[s] && use_cnt[s] >= 2 && use_cnt[s] <= 4) { hub = s; break; }
        }
        if (hub < 0) return false;
        int16_t cone[7];
        cone[0] = static_cast<int16_t>(hub);
        int f = 1 + collectTrueMFFC(hub, cone + 1, 4);
        closure(cone, f);
        if (nu == 0) {
            commitRemove(cone, f);
            ++st.cone_wins;
            return true;
        }
        if (nu > 5) return false;
        int max_m = std::min(f - 1, 2);
        if (allow_neutral) max_m = std::max(max_m, std::min(f, 2));
        if (allow_uphill && f == 1 && nn < MAXN - 16) max_m = std::max(max_m, 2);
        if (max_m < 1) return false;

        BridgePlan bp;
        if (max_m >= 1 && findBridge1(cone, f, bp, false)) {
            commitPlan(cone, f, bp);
            if (1 < f) ++st.cone_wins;
            return true;
        }
        if (max_m >= 2 && findFastBridge2(cone, f, bp)) {
            commitPlan(cone, f, bp);
            if (2 < f) ++st.cone_wins;
            return true;
        }
        (void)cf_bank;
        return false;
    }

    // ========================================================================
    // Clean-Room Target-Subset Ruin-and-Recreate Perturbation (Basin Spawner!)
    // Strips 15-25% of target MFFC cones, injects CF / fresh 15..28-bit helpers,
    // and re-synthesizes stripped cones using randomized Stamped-S1 beam so
    // Lineage B explores a genuinely distinct topology (Jaccard < 0.55)!
    // ========================================================================
    int ruinAndRecreate(const CFBank* cf_bank, int n_targets_to_ruin = 6) {
        if (nn <= nstart + 8 || nn >= MAXN - 32) return 0;
        // Inject 3-5 fresh CF or mid-layer 15..28-bit helpers FIRST so new recipes use them!
        int injected = 0;
        for (int i = 0; i < 6 && injected < 4; ++i) {
            if (moveAddSpare(12.0, size() - 10, cf_bank, 0.45, false, 40)) {
                ++injected;
            }
        }
        // Collect all targets and shuffle
        std::vector<int16_t> tlist;
        for (int i = nstart; i < nn; ++i) {
            if (is_target[ord[i]]) tlist.push_back(ord[i]);
        }
        for (int i = static_cast<int>(tlist.size()) - 1; i > 0; --i) {
            std::swap(tlist[i], tlist[rng.below(i + 1)]);
        }
        int rewritten = 0;
        const int lim = std::min<int>(static_cast<int>(tlist.size()), n_targets_to_ruin * 2);
        for (int ti = 0; ti < lim && rewritten < n_targets_to_ruin; ++ti) {
            const int16_t r = tlist[static_cast<size_t>(ti)];
            if (look(val[r]) != r) continue;
            // Force neutral or +1 uphill cone rebuild to escape old hub dependencies!
            if (moveTargetQRRebuild(r, true, true, cf_bank)) {
                ++rewritten;
                ++st.ruin_rebuilds;
            }
        }
        // Also try knocking out 4 shared hubs via neutral/uphill pairHubRebuild
        for (int hi = 0; hi < 8; ++hi) {
            moveSharedHubRebuild(true, true, cf_bank);
        }
        return rewritten;
    }

    int fullPrune() {
        int total = 0;
        bool changed = true;
        while (changed) {
            changed = false;
            int16_t list[MAXN];
            int k = 0;
            for (int i = nstart; i < nn; ++i) {
                if (!fixed[ord[i]]) list[k++] = ord[i];
            }
            for (int i = k - 1; i > 0; --i) {
                std::swap(list[i], list[rng.below(i + 1)]);
            }
            for (int i = 0; i < k; ++i) {
                const int16_t u = list[i];
                if (look(val[u]) != u) continue;
                closure(&u, 1);
                if (nu == 0) {
                    commitRemove(&u, 1);
                    ++total;
                    ++st.removes;
                    changed = true;
                }
            }
        }
        return total;
    }

    reg_sched::FixedDag build_active_fixed_dag(const reg_sched::PuzzleSpec& spec) const {
        uint8_t act[MAXN]{};
        mark_active(act);
        for (int i = 0; i < nstart; ++i) act[ord[i]] = 1;

        reg_sched::FixedDag fd;
        int id_map[MAXN];
        std::fill(id_map, id_map + MAXN, -1);

        for (int i = 0; i < nn; ++i) {
            const int s = ord[i];
            if (!act[s]) continue;
            const u64 v = val[s];
            const int nid = fd.num_nodes++;
            id_map[s] = nid;
            fd.values.push_back(v);
            fd.is_start.push_back(i < nstart);
            fd.is_target.push_back(is_target[s] != 0);

            int a = par[s][0], b = par[s][1];
            const bool unit = (i >= nstart && a == -2);
            reg_sched::Op op = reg_sched::Op::Add;
            if (i >= nstart && !unit) {
                if (val[a] < val[b]) std::swap(a, b);
                const u64 x = val[a], y = val[b];
                if (static_cast<u128>(x) + y == v) op = reg_sched::Op::Add;
                else if (x > y && x - y == v) op = reg_sched::Op::Sub;
                else if (static_cast<u128>(x) * y == v) op = reg_sched::Op::Mul;
                else op = reg_sched::Op::Div;
            } else if (unit) {
                op = reg_sched::Op::Div;
            }
            fd.pred_a.push_back((i < nstart || unit) ? -1 : id_map[a]);
            fd.pred_b.push_back((i < nstart || unit) ? -1 : id_map[b]);
            fd.op.push_back(op);
            fd.any_defined_unit.push_back(unit);
        }

        for (u64 sv : spec.starting_values) {
            const int s = look(sv);
            fd.start_node_ids.push_back(s >= 0 ? id_map[s] : -1);
        }
        return fd;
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

    inline void hins(u64 v, int s) noexcept {
        constexpr size_t M = (1u << HB) - 1u;
        size_t h = hh(v);
        size_t guard = 0;
        while (hkey[h]) {
            if (hkey[h] == v || ++guard > (1u << HB)) {
                std::fprintf(stderr, "FATAL hins dup/full v=%llu s=%d cur=%d\n",
                             static_cast<unsigned long long>(v), s, static_cast<int>(hslot[h]));
                std::abort();
            }
            h = (h + 1) & M;
        }
        hkey[h] = v;
        hslot[h] = static_cast<int16_t>(s);
    }

    inline void hdel(u64 v) noexcept {
        constexpr size_t M = (1u << HB) - 1u;
        size_t h = hh(v);
        size_t guard = 0;
        while (hkey[h] != v) {
            if (hkey[h] == 0 || ++guard > (1u << HB)) {
                std::fprintf(stderr, "FATAL hdel missing v=%llu\n", static_cast<unsigned long long>(v));
                std::abort();
            }
            h = (h + 1) & M;
        }
        size_t j = h;
        for (;;) {
            j = (j + 1) & M;
            if (!hkey[j]) break;
            const size_t k = hh(hkey[j]);
            if (((j - k) & M) >= ((j - h) & M)) {
                hkey[h] = hkey[j];
                hslot[h] = hslot[j];
                h = j;
            }
        }
        hkey[h] = 0;
    }

    static inline u64 divx(u64 a, u64 b, double ib) noexcept {
        const double q = static_cast<double>(a) * ib;
        if (q < 1125899906842624.0) {
            const u64 k = static_cast<u64>(q + 0.5);
            return (k * b == a) ? k : 0ULL;
        }
        return (a % b == 0) ? (a / b) : 0ULL;
    }

    inline void append(int s) noexcept {
        ord[nn] = static_cast<int16_t>(s);
        pos[s] = static_cast<int16_t>(nn);
        ++nn;
    }

    inline void setTabu(u64 v, int horizon = 55) noexcept {
        const size_t h = ch(v) & (TABU_SZ - 1);
        tabuKey[h] = v;
        tabuUntil[h] = st.steps + static_cast<u64>(12 + rng.below(horizon));
    }

    inline bool isTabu(u64 v) const noexcept {
        const size_t h = ch(v) & (TABU_SZ - 1);
        return tabuKey[h] == v && tabuUntil[h] > st.steps;
    }

    inline void recount_uses() noexcept {
        for (int i = 0; i < nn; ++i) use_cnt[ord[i]] = 0;
        for (int i = nstart; i < nn; ++i) {
            const int s = ord[i];
            const int p = par[s][0], q = par[s][1];
            if (p >= 0) ++use_cnt[p];
            if (q >= 0 && q != p) ++use_cnt[q];
        }
    }

    inline int randNonFixed() noexcept {
        if (nn <= nstart) return -1;
        for (int t = 0; t < 48; ++t) {
            const int s = ord[nstart + rng.below(nn - nstart)];
            if (!fixed[s]) return s;
        }
        for (int i = nstart; i < nn; ++i) {
            if (!fixed[ord[i]]) return ord[i];
        }
        return -1;
    }

    template <class F>
    void pairs(int s, F&& f) const {
        const u64 y = val[s];
        const double iy = inv[s];
        for (int i = 0; i < nn; ++i) {
            const int v = ord[i];
            if (v == s) continue;
            const u64 b = val[v];
            if (y <= L - b) f(v, y + b, 0);
            f(v, y > b ? y - b : b - y, y > b ? 1 : 4);
            if (y != 1 && b != 1) {
                if (static_cast<u128>(y) * b <= L) f(v, y * b, 2);
                if (y > b) {
                    const u64 q = divx(y, b, inv[v]);
                    if (q) f(v, q, 3);
                } else {
                    const u64 q = divx(b, y, iy);
                    if (q) f(v, q, 4);
                }
            }
        }
        if (y <= L - y) f(s, y + y, 5);
        if (y != 1 && static_cast<u128>(y) * y <= L) f(s, y * y, 5);
    }

    int addNode(u64 y, uint8_t orig = 3) {
        const int s = freeSlots.back();
        freeSlots.pop_back();
        val[s] = y;
        inv[s] = 1.0 / static_cast<double>(y);
        fixed[s] = 0;
        is_start[s] = 0;
        is_target[s] = 0;
        origin[s] = orig;
        born_step[s] = st.steps;
        use_cnt[s] = 0;
        der[s].clear();
        const auto S = static_cast<int16_t>(s);
        pairs(s, [&](int v, u64 z, int k) {
            ++cnt[ch(z)];
            if (k == 4) return;
            const int w = look(z);
            if (w < 0) return;
            const auto V = static_cast<int16_t>(v);
            const auto W = static_cast<int16_t>(w);
            if (k == 5) {
                der[w].push_back({S, S});
                return;
            }
            if (k == 0 || k == 2) {
                der[w].push_back({S, V});
                der[v].push_back({S, W});
                der[s].push_back({V, W});
                return;
            }
            if (v == w) {
                der[s].push_back({V, V});
            } else if (v < w) {
                der[s].push_back({V, W});
                der[v].push_back({S, W});
                der[w].push_back({S, V});
            }
        });
        hins(y, s);
        return s;
    }

    void delNode(int s) {
        const auto S = static_cast<int16_t>(s);
        {
            int k = 0;
            for (int i = 0; i < nn; ++i) {
                if (ord[i] != S) ord[k++] = ord[i];
            }
            nn = k;
        }
        auto strip = [&](int v) {
            auto& d = der[v];
            for (size_t i = 0; i < d.size();) {
                if (d[i].first == S || d[i].second == S) {
                    d[i] = d.back();
                    d.pop_back();
                } else {
                    ++i;
                }
            }
        };
        for (const auto& d : der[s]) {
            strip(d.first);
            strip(d.second);
        }
        pairs(s, [&](int, u64 z, int k) {
            --cnt[ch(z)];
            if (k == 5) {
                const int w = look(z);
                if (w >= 0) strip(w);
            }
        });
        der[s].clear();
        hdel(val[s]);
        freeSlots.push_back(S);
    }

    inline bool derive(int s, int16_t& p, int16_t& q) const noexcept {
        if (val[s] == 1) {
            p = q = -2;
            return true;
        }
        for (const auto& d : der[s]) {
            if (known[d.first] && known[d.second]) {
                p = d.first;
                q = d.second;
                return true;
            }
        }
        return false;
    }

    int insertDerivedNode(u64 y, int bp, int bq, uint8_t orig) {
        if (nn >= MAXN - 8 || look(y) >= 0) return -1;
        const int s = addNode(y, orig);
        int at = (bp >= 0 && bq >= 0) ? (std::max(pos[bp], pos[bq]) + 1) : nstart;
        at = std::max(at, nstart);
        for (int i = nn; i > at; --i) {
            ord[i] = ord[i - 1];
            pos[ord[i]] = static_cast<int16_t>(i);
        }
        ord[at] = static_cast<int16_t>(s);
        pos[s] = static_cast<int16_t>(at);
        ++nn;
        par[s][0] = static_cast<int16_t>(bp);
        par[s][1] = static_cast<int16_t>(bq);
        if (bp >= 0) ++use_cnt[bp];
        if (bq >= 0 && bq != bp) ++use_cnt[bq];
        return s;
    }

    void pruneNeighborsOf(int s) {
        int16_t cands[96];
        int nc_loc = 0;
        uint8_t seen[MAXN]{};
        seen[s] = 1;
        auto push_c = [&](int u) {
            if (u >= 0 && !fixed[u] && !seen[u] && nc_loc < 96) {
                seen[u] = 1;
                cands[nc_loc++] = static_cast<int16_t>(u);
            }
        };
        for (const auto& d : der[s]) {
            push_c(d.first);
            push_c(d.second);
            if (d.first >= 0) { push_c(par[d.first][0]); push_c(par[d.first][1]); }
            if (d.second >= 0) { push_c(par[d.second][0]); push_c(par[d.second][1]); }
        }
        for (int i = nc_loc - 1; i > 0; --i) {
            std::swap(cands[i], cands[rng.below(i + 1)]);
        }
        for (int i = 0; i < nc_loc; ++i) {
            const int16_t u = cands[i];
            if (look(val[u]) != u) continue;
            closure(&u, 1);
            if (nu == 0) {
                commitRemove(&u, 1);
                ++st.removes;
            }
        }
    }

    bool tryInjectCF(const CFBank& bank, bool allow_2step) {
        const int nb = static_cast<int>(bank.all_values.size());
        if (nb == 0) return false;
        const int idx = rng.below(std::min(nb, rng.below(2) == 0 ? 24 : nb));
        const u64 g = bank.all_values[static_cast<size_t>(idx)];
        if (g == 0 || g > L || isTabu(g)) return false;

        std::memset(known, 0, sizeof(known));
        for (int i = 0; i < nn; ++i) {
            nord[i] = ord[i];
            known[ord[i]] = 1;
        }
        nk = nn;

        const int sg_exist = look(g);
        if (sg_exist >= 0 && !bank.targets_sorted.empty()) {
            const int nt = static_cast<int>(bank.targets_sorted.size());
            const int off = rng.below(nt);
            for (int ti = 0; ti < std::min(nt, 8); ++ti) {
                const u64 t = bank.targets_sorted[static_cast<size_t>((off + ti) % nt)];
                if (t <= g) continue;
                const u64 q0 = t / g;
                for (u64 q : {q0, q0 + 1}) {
                    if (q < 2 || static_cast<u128>(q) * g > L) continue;
                    const u64 prod = q * g;
                    if (look(prod) >= 0) continue;
                    const int sq = look(q);
                    if (sq >= 0) {
                        const int sp = insertDerivedNode(prod, sg_exist, sq, 3);
                        if (sp >= 0) { pruneNeighborsOf(sp); return true; }
                    } else if (allow_2step && cnt[ch(q)] > 0) {
                        int16_t pq = -1, qq = -1;
                        if (findDerInKnown(q, pq, qq)) {
                            const int sq2 = insertDerivedNode(q, pq, qq, 3);
                            if (sq2 >= 0) {
                                const int sp = insertDerivedNode(prod, sg_exist, sq2, 3);
                                if (sp >= 0) { pruneNeighborsOf(sp); return true; }
                            }
                        }
                    }
                }
            }
            return false;
        }

        int16_t p = -1, q = -1;
        if (cnt[ch(g)] > 0 && findDerInKnown(g, p, q)) {
            int s = insertDerivedNode(g, p, q, 3);
            if (s >= 0 && cnt[ch(g)] >= 2) pruneNeighborsOf(s);
            return s >= 0;
        }
        if (!allow_2step || nn >= MAXN - 16) return false;

        const double ig = 1.0 / static_cast<double>(g);
        const int off = rng.below(nn);
        const int lim = std::min(nn, 48);
        for (int i = 0; i < lim; ++i) {
            const int r = ord[(off + i) % nn];
            u64 c[4];
            int nca = 0;
            invCandsFast(g, ig, r, c, nca);
            for (int j = 0; j < nca; ++j) {
                const u64 z = c[j];
                if (z == 0 || z > L || cnt[ch(z)] == 0 || look(z) >= 0) continue;
                int16_t pz = -1, qz = -1;
                if (findDerInKnown(z, pz, qz)) {
                    int sz = insertDerivedNode(z, pz, qz, 3);
                    if (sz >= 0) {
                        int sg = insertDerivedNode(g, sz, r, 3);
                        if (sg >= 0 && cnt[ch(g)] >= 2) pruneNeighborsOf(sg);
                        return sg >= 0;
                    }
                }
            }
        }
        return false;
    }

    void closure(const int16_t* xs, int m) {
        uint8_t rm[MAXN]{};
        int first = nn;
        for (int i = 0; i < m; ++i) {
            rm[xs[i]] = 1;
            first = std::min<int>(first, pos[xs[i]]);
        }
        std::memset(known, 0, sizeof(known));
        nc = 0;
        for (int i = 0; i < first; ++i) {
            nord[i] = ord[i];
            known[ord[i]] = 1;
        }
        nk = first;
        nu = 0;
        for (int i = first; i < nn; ++i) {
            const int16_t s = ord[i];
            if (!rm[s]) U[nu++] = s;
        }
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
                bool ok = (p == -2) || (p >= 0 && q >= 0 && known[p] && known[q]);
                if (!ok && derive(s, p, q)) {
                    ok = true;
                    chg[nc++] = {s, p, q};
                }
                if (ok) {
                    known[s] = 1;
                    nord[nk++] = s;
                    prog = true;
                } else {
                    U[k++] = s;
                }
            }
            nu = k;
        }
    }

    void applyOrder() {
        nn = nk;
        for (int i = 0; i < nk; ++i) {
            ord[i] = nord[i];
            pos[nord[i]] = static_cast<int16_t>(i);
        }
        for (int i = 0; i < nc; ++i) {
            par[chg[i].s][0] = chg[i].p;
            par[chg[i].s][1] = chg[i].q;
        }
        recount_uses();
        best_size = std::min(best_size, size());
        best_active = std::min(best_active, compute_active_size());
    }

    void commitRemove(const int16_t* xs, int m) {
        for (int i = 0; i < m; ++i) {
            setTabu(val[xs[i]]);
            delNode(xs[i]);
        }
        applyOrder();
    }

    bool findDerInKnown(u64 y, int16_t& p, int16_t& q) const noexcept {
        if (y == 1) {
            p = q = -2;
            return true;
        }
        auto ok = [&](u64 z, int r) noexcept -> bool {
            const int w = look(z);
            if (w < 0 || !known[w]) return false;
            p = static_cast<int16_t>(r);
            q = static_cast<int16_t>(w);
            return true;
        };
        const double iy = 1.0 / static_cast<double>(y);
        for (int i = 0; i < nk; ++i) {
            const int r = nord[i];
            const u64 b = val[r];
            if (y > b) {
                if (ok(y - b, r)) return true;
                if (b != 1) {
                    const u64 z = divx(y, b, inv[r]);
                    if (z && ok(z, r)) return true;
                }
            } else if (b > y) {
                const u64 z = divx(b, y, iy);
                if (z && z != b && ok(z, r)) return true;
            }
            if (y <= L - b && ok(y + b, r)) return true;
            if (b != 1 && static_cast<u128>(y) * b <= L && ok(y * b, r)) return true;
        }
        return false;
    }

    inline void invCandsFast(u64 u, double iu, int r, u64* c, int& k) const noexcept {
        const u64 b = val[r];
        k = 0;
        if (u > b) {
            c[k++] = u - b;
            if (b != 1) {
                const u64 z = divx(u, b, inv[r]);
                if (z) c[k++] = z;
            }
        } else if (b > u) {
            c[k++] = b - u;
            if (u != 1) {
                const u64 z = divx(b, u, iu);
                if (z) c[k++] = z;
            }
        }
        if (u <= L - b) c[k++] = u + b;
        if (b != 1 && u != 1 && static_cast<u128>(u) * b <= L) c[k++] = u * b;
    }

    struct Snap {
        int nk, nu, nc;
        int16_t U[64];
    };

    inline void saveSnap(Snap& sn) const noexcept {
        sn.nk = nk;
        sn.nu = nu;
        sn.nc = nc;
        std::copy(U, U + nu, sn.U);
    }

    inline void restoreSnap(const Snap& sn) noexcept {
        for (int i = sn.nk; i < nk; ++i) known[nord[i]] = 0;
        nk = sn.nk;
        nu = sn.nu;
        nc = sn.nc;
        std::copy(sn.U, sn.U + sn.nu, U);
    }

    int pushTentative(u64 y, int16_t p, int16_t q) noexcept {
        const int s = freeSlots.back();
        freeSlots.pop_back();
        val[s] = y;
        inv[s] = 1.0 / static_cast<double>(y);
        fixed[s] = 0;
        is_start[s] = 0;
        is_target[s] = 0;
        origin[s] = 3;
        hins(y, s);
        known[s] = 1;
        nord[nk++] = static_cast<int16_t>(s);
        chg[nc++] = {static_cast<int16_t>(s), p, q};
        return s;
    }

    void popTentative(int s) noexcept {
        known[s] = 0;
        hdel(val[s]);
        freeSlots.push_back(static_cast<int16_t>(s));
    }

    void resolveFrom(int from) noexcept {
        for (int i = from; i < nk && nu; ++i) {
            const int z = nord[i];
            const u64 a = val[z];
            const double ia = inv[z];
            for (int j = 0; j < nu;) {
                const int uj = U[j];
                const u64 u = val[uj];
                int r = -1;
                auto chk = [&](u64 v) noexcept {
                    if (r < 0) {
                        const int w = look(v);
                        if (w >= 0 && known[w]) r = w;
                    }
                };
                if (u > a) {
                    chk(u - a);
                    if (a != 1) {
                        const u64 q = divx(u, a, ia);
                        if (q) chk(q);
                    }
                } else if (a > u) {
                    chk(a - u);
                    if (u != 1) {
                        const u64 q = divx(a, u, inv[uj]);
                        if (q) chk(q);
                    }
                }
                if (u <= L - a) chk(u + a);
                if (a != 1 && u != 1 && static_cast<u128>(u) * a <= L) chk(u * a);
                if (r >= 0) {
                    known[uj] = 1;
                    nord[nk++] = static_cast<int16_t>(uj);
                    chg[nc++] = {static_cast<int16_t>(uj), static_cast<int16_t>(z), static_cast<int16_t>(r)};
                    U[j] = U[--nu];
                } else {
                    ++j;
                }
            }
        }
    }

    inline bool isInRemoved(u64 y, const int16_t* xs, int m) const noexcept {
        for (int i = 0; i < m; ++i) {
            if (val[xs[i]] == y) return true;
        }
        return false;
    }

    bool findBridge1(const int16_t* xs, int m, BridgePlan& bp, bool has_tentative = false) {
        if (nu == 0 || nu > 60) return false;
        const int base = nk;
        Snap sn;
        saveSnap(sn);

        const int ui = (nu == 1 || rng.below(4) != 0) ? 0 : rng.below(nu);
        const int u_slot = U[ui];
        const u64 u0 = val[u_slot];
        const double iu0 = inv[u_slot];
        const int off = rng.below(base);
        const int stride0 = rng.below(4);
        // min_cnt = 1 (not 2!): a cnt==1 witness is still a valid m=1 bridge; cnt==0 is
        // provably non-derivable. Only tentative-nested calls (w1 uncounted in cnt) pass 0.
        const int min_cnt = has_tentative ? 0 : 1;
        for (int i = 0; i < base; ++i) {
            const int r = nord[(i + off) % base];
            u64 c[4];
            int nca = 0;
            invCandsFast(u0, iu0, r, c, nca);
            for (int j0 = 0; j0 < nca; ++j0) {
                const u64 y = c[(j0 + stride0) % nca];
                if (!y || (min_cnt > 0 && cnt[ch(y)] < min_cnt) || look(y) >= 0 ||
                    isInRemoved(y, xs, m) || isTabu(y))
                    continue;
                if (nu > 1) {
                    const int s = pushTentative(y, 0, 0);
                    resolveFrom(nk - 1);
                    const bool ok = (nu == 0);
                    restoreSnap(sn);
                    popTentative(s);
                    if (!ok) continue;
                }
                int16_t p = -1, q = -1;
                if (!findDerInKnown(y, p, q)) continue;
                bp.na = 1;
                bp.v[0] = y;
                bp.p[0] = p;
                bp.q[0] = q;
                return true;
            }
        }
        return false;
    }

    bool findFastBridge2(const int16_t* xs, int m, BridgePlan& bp) {
        if (nu == 0 || nu > 60) return false;
        const int base = nk;
        Snap sn;
        saveSnap(sn);

        const int u_slot = U[0];
        const u64 u0 = val[u_slot];
        const double iu0 = inv[u_slot];
        const int off = rng.below(base);
        const int stride0 = rng.below(4);

        int tries = 5;
        for (int i = 0; i < base && tries > 0; ++i) {
            const int r = nord[(i + off) % base];
            u64 c[4];
            int nca = 0;
            invCandsFast(u0, iu0, r, c, nca);
            for (int j0 = 0; j0 < nca && tries > 0; ++j0) {
                const u64 w1 = c[(j0 + stride0) % nca];
                if (!w1 || cnt[ch(w1)] < 2 || look(w1) >= 0 || isInRemoved(w1, xs, m) || isTabu(w1))
                    continue;
                int16_t p1 = -1, q1 = -1;
                if (!findDerInKnown(w1, p1, q1)) continue;
                --tries;
                const int s1 = pushTentative(w1, p1, q1);
                resolveFrom(nk - 1);
                if (nu == 0) {
                    restoreSnap(sn);
                    popTentative(s1);
                    return false;
                }
                BridgePlan bp2;
                // Pass has_tentative=true so K -> w1 -> w2 -> U chain bridges work!
                if (findBridge1(xs, m, bp2, true)) {
                    bp.na = 2;
                    bp.v[0] = w1; bp.p[0] = p1; bp.q[0] = q1;
                    bp.v[1] = bp2.v[0];
                    bp.p[1] = (bp2.p[0] == s1) ? static_cast<int16_t>(-10) : bp2.p[0];
                    bp.q[1] = (bp2.q[0] == s1) ? static_cast<int16_t>(-10) : bp2.q[0];
                    restoreSnap(sn);
                    popTentative(s1);
                    return true;
                }
                restoreSnap(sn);
                popTentative(s1);
            }
        }
        return false;
    }

    // Build exact StampedS1 hash table of S1(K) for current `nord[0..nk-1]` (~0.25 ms, 0 FPs!)
    void buildS1Index(u64 exclude_T) {
        s1_idx.clear();
        const int base = nk;
        for (int i = 0; i < base; ++i) {
            const int16_t si = nord[i];
            const u64 a = val[si];
            if (a <= L - a && a + a != exclude_T) {
                const int w = look(a + a);
                if (w < 0 || !known[w]) s1_idx.insert(a + a, si, si);
            }
            if (a != 1 && static_cast<u128>(a) * a <= L && a * a != exclude_T) {
                const int w = look(a * a);
                if (w < 0 || !known[w]) s1_idx.insert(a * a, si, si);
            }
            const double ia = inv[si];
            for (int j = i + 1; j < base; ++j) {
                const int16_t sj = nord[j];
                const u64 b = val[sj];
                const u64 hi = (a >= b) ? a : b;
                const u64 lo = (a >= b) ? b : a;
                if (hi <= L - lo) {
                    const u64 s = hi + lo;
                    if (s != exclude_T) {
                        const int w = look(s);
                        if (w < 0 || !known[w]) s1_idx.insert(s, si, sj);
                    }
                }
                if (hi > lo) {
                    const u64 d = hi - lo;
                    if (d != exclude_T) {
                        const int w = look(d);
                        if (w < 0 || !known[w]) s1_idx.insert(d, si, sj);
                    }
                }
                if (lo != 1) {
                    if (static_cast<u128>(hi) * lo <= L) {
                        const u64 pr = hi * lo;
                        if (pr != exclude_T) {
                            const int w = look(pr);
                            if (w < 0 || !known[w]) s1_idx.insert(pr, si, sj);
                        }
                    }
                    if (hi > lo) {
                        const double ilo = (a >= b) ? inv[sj] : ia;
                        const u64 q = divx(hi, lo, ilo);
                        if (q && q != exclude_T) {
                            const int w = look(q);
                            if (w < 0 || !known[w]) s1_idx.insert(q, si, sj);
                        }
                    }
                }
            }
        }
    }

    // ========================================================================
    // Fast Stamped-S1 Exact MITM + Remainder/Quotient Backward Beam (m = 1..6)
    // ========================================================================
    bool findQRBridgeForSingle(u64 T,
                               const int16_t* cone,
                               int f,
                               int max_m,
                               const CFBank* cf_bank,
                               bool forbid_same,
                               BridgePlan& best) {
        best.na = max_m + 1;
        const int base = nk;
        buildS1Index(T);

        // Classify value x using O(1) look() + O(1) StampedS1 (ZERO false positives!)
        // Returns: >=0 slot in K (0 ops); -1 in S1(K) with px,qx filled (1 op); -2 otherwise.
        auto classify_fast = [&](u64 x, int16_t& px, int16_t& qx) noexcept -> int {
            if (x == 0 || x > L || x == T) return -2;
            const int w = look(x);
            if (w >= 0 && known[w]) return w;
            if (x == 1) { px = qx = -2; return -1; }
            if (s1_idx.find(x, px, qx)) return -1;
            return -2;
        };

        auto add_safe = [&](BridgePlan& bp, u64 v, int16_t p, int16_t q) noexcept -> int16_t {
            if (v == 0 || v > L || v == T) return -999;
            const int w = look(v);
            if (w >= 0) {
                if (known[w]) return static_cast<int16_t>(w);
                if (!isInRemoved(v, cone, f)) return -999;
            }
            for (int i = 0; i < bp.na; ++i) {
                if (bp.v[i] == v) return static_cast<int16_t>(-10 - i);
            }
            if (bp.na >= 7) return -999;
            const int idx = bp.na++;
            bp.v[idx] = v;
            bp.p[idx] = p;
            bp.q[idx] = q;
            return static_cast<int16_t>(-10 - idx);
        };

        auto accept_plan = [&](const BridgePlan& bp) -> bool {
            if (bp.na < 1 || bp.na > max_m || bp.na >= best.na) return false;
            if (forbid_same && bp.na >= f) {
                int same = 0;
                for (int i = 0; i < bp.na; ++i) {
                    if (isInRemoved(bp.v[i], cone, f)) ++same;
                }
                if (same == bp.na) return false;
            }
            best = bp;
            return true;
        };

        const int off = rng.below(base);

        // ---- Pass 1: Fast m = 2 exact checks: B2(T) cap S1(K), 1-level QR, S1 +- S1 ----
        // 1A: 1-level QR: T = q*k +- r with q in K U S1 and r in {0} U K U S1
        struct BeamNode {
            u64 g;
            int cost;        // number of new values committed ABOVE g (not counting g itself!)
            int parent_idx;  // -1 for T
            int16_t k_slot;  // existing K slot used in transition
            u64 aux1;        // auxiliary new value (e.g. prod = q*k, or s1)
            int16_t aux1_p, aux1_q; // if aux1 in S1 or (-3 => aux1 = g_child * k_slot)
            u64 aux2;        // second auxiliary new value (e.g. r or q in S1)
            int16_t aux2_p, aux2_q;
            uint8_t kind;    // 0: exact g=g' op k; 1: QR_rem (subgoal=q, aux1=q*k, aux2=r);
                             // 2: QR_quo (subgoal=r, aux1=q*k, aux2=q); 3: S1_shift (subgoal=r, aux1=s1)
        };
        std::vector<BeamNode> arena;
        arena.reserve(512);
        arena.push_back({T, 0, -1, -1, 0, -1, -1, 0, -1, -1, 0});

        // Reconstruct BridgePlan bottom-up from leaf `leaf_val` (with leaf_cls >=0 in K, or -1 in S1(lp,lq))
        auto build_from_beam = [&](int node_idx, u64 leaf_v, int leaf_cls, int16_t lp, int16_t lq,
                                   BridgePlan& bp) -> bool {
            bp = BridgePlan{};
            int16_t cur_ref = (leaf_cls >= 0) ? static_cast<int16_t>(leaf_cls)
                                              : add_safe(bp, leaf_v, lp, lq);
            if (cur_ref == -999) return false;
            int idx = node_idx;
            while (idx >= 0) {
                const BeamNode& bn = arena[static_cast<size_t>(idx)];
                int16_t next_ref = -999;
                if (bn.kind == 0) {
                    // parent g = child op k_slot
                    if (bn.parent_idx >= 0) {
                        next_ref = add_safe(bp, bn.g, cur_ref, bn.k_slot);
                    } else {
                        next_ref = 0;  // reached T!
                    }
                } else if (bn.kind == 1) {
                    // QR_rem: g = prod +- r; child is q (cur_ref), prod = q * k_slot, aux2 = r (if in S1)
                    int16_t p_ref = add_safe(bp, bn.aux1, cur_ref, bn.k_slot);
                    if (p_ref == -999) return false;
                    int16_t r_ref = bn.aux2_p;
                    if (bn.aux2 != 0) {
                        r_ref = add_safe(bp, bn.aux2, bn.aux2_p, bn.aux2_q);
                        if (r_ref == -999) return false;
                    }
                    if (bn.parent_idx >= 0) {
                        next_ref = add_safe(bp, bn.g, p_ref, r_ref);
                    } else {
                        next_ref = 0;
                    }
                } else if (bn.kind == 2) {
                    // QR_quo: g = prod +- r; child is r (cur_ref), aux2 = q (if in S1, else slot in aux2_p)
                    int16_t q_ref = bn.aux2_p;
                    if (bn.aux2 != 0) {
                        q_ref = add_safe(bp, bn.aux2, bn.aux2_p, bn.aux2_q);
                        if (q_ref == -999) return false;
                    }
                    int16_t p_ref = add_safe(bp, bn.aux1, q_ref, bn.k_slot);
                    if (p_ref == -999) return false;
                    if (bn.parent_idx >= 0) {
                        next_ref = add_safe(bp, bn.g, p_ref, cur_ref);
                    } else {
                        next_ref = 0;
                    }
                } else if (bn.kind == 3) {
                    // S1_shift: g = s1 +- child; aux1 = s1 in S1(aux1_p, aux1_q)
                    int16_t s1_ref = add_safe(bp, bn.aux1, bn.aux1_p, bn.aux1_q);
                    if (s1_ref == -999) return false;
                    if (bn.parent_idx >= 0) {
                        next_ref = add_safe(bp, bn.g, s1_ref, cur_ref);
                    } else {
                        next_ref = 0;
                    }
                }
                if (next_ref == -999) return false;
                cur_ref = next_ref;
                idx = bn.parent_idx;
            }
            return bp.na >= 1;
        };

        // Check S1 +- S1 = T (cost 2!) when max_m >= 2
        if (max_m >= 2 && best.na > 2 && !s1_idx.vals.empty()) {
            const size_t ns1 = s1_idx.vals.size();
            const size_t step = std::max<size_t>(1, ns1 / 2500);
            const size_t start = static_cast<size_t>(rng.below(static_cast<int>(step)));
            for (size_t i = start; i < ns1; i += step) {
                const u64 s1 = s1_idx.vals[i];
                u64 c2[2] = {(T > s1) ? (T - s1) : (s1 - T), (T <= L - s1) ? (T + s1) : 0ULL};
                for (u64 w2 : c2) {
                    if (!w2 || w2 == s1) continue;
                    int16_t p2 = -1, q2 = -1;
                    if (s1_idx.find(w2, p2, q2)) {
                        int16_t p1 = -1, q1 = -1;
                        if (s1_idx.find(s1, p1, q1)) {
                            BridgePlan bp;
                            if (add_safe(bp, s1, p1, q1) != -999 &&
                                add_safe(bp, w2, p2, q2) != -999) {
                                if (accept_plan(bp) && best.na <= 2) return true;
                            }
                        }
                    }
                }
            }
        }

        // ---- Pass 2: Fast Backward Beam (Depth 1..max_m) using O(1) StampedS1! ----
        std::vector<int> frontier = {0};
        std::unordered_set<u64> vis;
        vis.reserve(512);
        vis.insert(T);

        // Sort S1 values lazily ONLY if we need depth >= 2 S1_shift
        bool s1_sorted_ready = false;

        const int max_depth = std::min(max_m, 5);
        for (int depth = 0; depth < max_depth && !frontier.empty(); ++depth) {
            struct CandNext {
                int score;
                BeamNode bn;
            };
            std::vector<CandNext> nxt;
            nxt.reserve(256);

            auto try_leaf_or_push = [&](int parent_idx, u64 g_parent, int new_cost,
                                        u64 subg, uint8_t kind, int16_t ks,
                                        u64 aux1, int16_t a1p, int16_t a1q,
                                        u64 aux2, int16_t a2p, int16_t a2q) {
                if (subg == 0 || subg > L || subg == T) return;
                if (new_cost >= best.na || new_cost > max_m) return;
                int16_t lp = -1, lq = -1;
                const int cls = classify_fast(subg, lp, lq);
                if (cls >= -1) {
                    const int total = new_cost + (cls == -1 ? 1 : 0);
                    if (total < best.na && total <= max_m) {
                        const int tmp_idx = static_cast<int>(arena.size());
                        arena.push_back({g_parent, new_cost, parent_idx, ks,
                                         aux1, a1p, a1q, aux2, a2p, a2q, kind});
                        BridgePlan bp;
                        if (build_from_beam(tmp_idx, subg, cls, lp, lq, bp)) {
                            accept_plan(bp);
                        }
                        arena.pop_back();
                    }
                    return;
                }
                if (depth + 1 < max_depth && new_cost + 2 < best.na && new_cost + 2 <= max_m) {
                    if (vis.count(subg)) return;
                    const int sc = new_cost * 14 + bit_len(subg) + (rng.below(3));
                    nxt.push_back({sc, {subg, new_cost, -1, ks, aux1, a1p, a1q, aux2, a2p, a2q, kind}});
                    // Store parent transition info in a 2-step chain: actually we store parent_idx in bn.parent_idx!
                    // Wait: bn.g must be g_parent during build_from_beam, and child is subg!
                    // Fix: store parent's g in `parent_idx` and child's g in `bn.g`? Even cleaner:
                    // Each BeamNode stores the transition FROM `parent_idx` (whose value is `arena[parent_idx].g`)
                    // TO this node (`bn.g = subg`)! Let's keep `build_from_beam` consistent below!
                    nxt.back().bn.parent_idx = parent_idx;
                    nxt.back().bn.g = g_parent;  // wait: we also need `subg` for next frontier!
                }
            };
            (void)try_leaf_or_push;

            // Clean, bug-free BeamEdge representation:
            // arena[idx] has `.g` = THIS node's value, `.cost` = ops committed strictly between T and this node (not counting this node).
            // Its transition fields explain how to build `arena[parent_idx].g` FROM `arena[idx].g`!
            auto reconstruct = [&](int child_parent_idx, u64 leaf_v, int leaf_cls, int16_t lp, int16_t lq,
                                   uint8_t leaf_kind, int16_t lks,
                                   u64 laux1, int16_t la1p, int16_t la1q,
                                   u64 laux2, int16_t la2p, int16_t la2q,
                                   BridgePlan& bp) -> bool {
                bp = BridgePlan{};
                int16_t cur_ref = (leaf_cls >= 0) ? static_cast<int16_t>(leaf_cls)
                                                  : add_safe(bp, leaf_v, lp, lq);
                if (cur_ref == -999) return false;

                auto apply_edge = [&](u64 parent_val, bool parent_is_T, uint8_t kind, int16_t ks,
                                      u64 aux1, int16_t a1p, int16_t a1q,
                                      u64 aux2, int16_t a2p, int16_t a2q,
                                      int16_t& out_ref) -> bool {
                    if (kind == 0) {
                        out_ref = parent_is_T ? 0 : add_safe(bp, parent_val, cur_ref, ks);
                        return out_ref != -999;
                    }
                    if (kind == 1) {
                        // parent_val = prod +- r; child is q (cur_ref); aux1 = q*k; aux2 = r (if in S1, else slot a2p)
                        int16_t p_ref = add_safe(bp, aux1, cur_ref, ks);
                        if (p_ref == -999) return false;
                        int16_t r_ref = a2p;
                        if (aux2 != 0) {
                            r_ref = add_safe(bp, aux2, a2p, a2q);
                            if (r_ref == -999) return false;
                        }
                        out_ref = parent_is_T ? 0 : add_safe(bp, parent_val, p_ref, r_ref);
                        return out_ref != -999;
                    }
                    if (kind == 2) {
                        // parent_val = prod +- r; child is r (cur_ref); aux2 = q (if in S1, else slot a2p); aux1 = q*k
                        int16_t q_ref = a2p;
                        if (aux2 != 0) {
                            q_ref = add_safe(bp, aux2, a2p, a2q);
                            if (q_ref == -999) return false;
                        }
                        int16_t p_ref = add_safe(bp, aux1, q_ref, ks);
                        if (p_ref == -999) return false;
                        out_ref = parent_is_T ? 0 : add_safe(bp, parent_val, p_ref, cur_ref);
                        return out_ref != -999;
                    }
                    if (kind == 3) {
                        // parent_val = s1 +- child; aux1 = s1 in S1(a1p, a1q)
                        int16_t s1_ref = add_safe(bp, aux1, a1p, a1q);
                        if (s1_ref == -999) return false;
                        out_ref = parent_is_T ? 0 : add_safe(bp, parent_val, s1_ref, cur_ref);
                        return out_ref != -999;
                    }
                    return false;
                };

                // Apply leaf edge to reach `arena[child_parent_idx]`
                int p_idx = child_parent_idx;
                int16_t next_ref = -999;
                if (!apply_edge(arena[static_cast<size_t>(p_idx)].g, p_idx == 0,
                                leaf_kind, lks, laux1, la1p, la1q, laux2, la2p, la2q, next_ref))
                    return false;
                cur_ref = next_ref;

                // Walk up arena to root 0 (T)
                while (p_idx > 0) {
                    const BeamNode& cn = arena[static_cast<size_t>(p_idx)];
                    const int gp_idx = cn.parent_idx;
                    if (!apply_edge(arena[static_cast<size_t>(gp_idx)].g, gp_idx == 0,
                                    cn.kind, cn.k_slot, cn.aux1, cn.aux1_p, cn.aux1_q,
                                    cn.aux2, cn.aux2_p, cn.aux2_q, next_ref))
                        return false;
                    cur_ref = next_ref;
                    p_idx = gp_idx;
                }
                return bp.na >= 1;
            };

            auto push_edge = [&](int p_idx, u64 subg, int new_cost, uint8_t kind, int16_t ks,
                                 u64 aux1, int16_t a1p, int16_t a1q,
                                 u64 aux2, int16_t a2p, int16_t a2q) {
                if (subg == 0 || subg > L || subg == T) return;
                if (new_cost >= best.na || new_cost > max_m) return;
                int16_t lp = -1, lq = -1;
                const int cls = classify_fast(subg, lp, lq);
                if (cls >= -1) {
                    const int total = new_cost + (cls == -1 ? 1 : 0);
                    if (total < best.na && total <= max_m) {
                        BridgePlan bp;
                        if (reconstruct(p_idx, subg, cls, lp, lq, kind, ks,
                                        aux1, a1p, a1q, aux2, a2p, a2q, bp)) {
                            accept_plan(bp);
                        }
                    }
                    return;
                }
                if (depth + 1 < max_depth && new_cost + 2 < best.na && new_cost + 2 <= max_m) {
                    if (vis.count(subg)) return;
                    const int sc = new_cost * 14 + bit_len(subg) + rng.below(3);
                    nxt.push_back({sc, {subg, new_cost, p_idx, ks,
                                        aux1, a1p, a1q, aux2, a2p, a2q, kind}});
                }
            };

            for (int f_idx : frontier) {
                const u64 g = arena[static_cast<size_t>(f_idx)].g;
                const int ca = arena[static_cast<size_t>(f_idx)].cost;
                const int base_c = ca + (f_idx == 0 ? 0 : 1);  // cost to create g itself if g != T
                if (base_c >= best.na || base_c > max_m) continue;
                const double ig = 1.0 / static_cast<double>(g);

                // Scan K (full at depth 0, up to 140 shuffled at depth >= 1)
                const int klim = (depth == 0) ? base : std::min(base, 140);
                for (int i = 0; i < klim; ++i) {
                    const int16_t ks = nord[(off + i) % base];
                    const u64 k = val[ks];

                    // (A) Exact 1-step inverse: g = subg op k
                    u64 c[4];
                    int nca = 0;
                    invCandsFast(g, ig, ks, c, nca);
                    for (int ci = 0; ci < nca; ++ci) {
                        push_edge(f_idx, c[ci], base_c, 0, ks, 0, -1, -1, 0, -1, -1);
                    }

                    // (B) Euclidean QR: g = q * k +- r (BOTH Remainder-Known -> q AND Quotient-Known -> r!)
                    if (k >= 2 && k < g && base_c + 1 < best.na) {
                        const u64 q0 = g / k;
                        for (int qi = 0; qi < 2; ++qi) {
                            const u64 q = q0 + static_cast<u64>(qi);
                            if (q < 2 || static_cast<u128>(q) * k > L) continue;
                            const u64 prod = q * k;
                            const u64 r = (g >= prod) ? (g - prod) : (prod - g);
                            if (r == 0) continue;  // exact div covered in (A)

                            // (B1) Remainder-Known -> subgoal q
                            int16_t rp = -1, rq = -1;
                            const int r_cls = classify_fast(r, rp, rq);
                            if (r_cls >= -1) {
                                const int nc = base_c + 1 + (r_cls == -1 ? 1 : 0);
                                if (r_cls >= 0) {
                                    push_edge(f_idx, q, nc, 1, ks, prod, -1, -1, 0, static_cast<int16_t>(r_cls), -1);
                                } else {
                                    push_edge(f_idx, q, nc, 1, ks, prod, -1, -1, r, rp, rq);
                                }
                            }

                            // (B2) Quotient-Known -> subgoal r (shrinks bit-length fast when k is large!)
                            int16_t qp = -1, qq = -1;
                            const int q_cls = classify_fast(q, qp, qq);
                            if (q_cls >= -1) {
                                const int nc = base_c + 1 + (q_cls == -1 ? 1 : 0);
                                if (q_cls >= 0) {
                                    push_edge(f_idx, r, nc, 2, ks, prod, -1, -1, 0, static_cast<int16_t>(q_cls), -1);
                                } else {
                                    push_edge(f_idx, r, nc, 2, ks, prod, -1, -1, q, qp, qq);
                                }
                            }
                        }
                    }
                }

                // (C) Closest S1 shift: g = s1 +- r (cost +1 for s1 -> subgoal r)
                if (base_c + 1 < best.na && !s1_idx.vals.empty()) {
                    if (!s1_sorted_ready) {
                        std::sort(s1_idx.vals.begin(), s1_idx.vals.end());
                        s1_sorted_ready = true;
                    }
                    auto it = std::lower_bound(s1_idx.vals.begin(), s1_idx.vals.end(), g);
                    const ptrdiff_t pos_s1 = it - s1_idx.vals.begin();
                    const ptrdiff_t lo_s1 = std::max<ptrdiff_t>(0, pos_s1 - 3);
                    const ptrdiff_t hi_s1 = std::min<ptrdiff_t>(static_cast<ptrdiff_t>(s1_idx.vals.size()), pos_s1 + 3);
                    for (ptrdiff_t si = lo_s1; si < hi_s1; ++si) {
                        const u64 s1v = s1_idx.vals[static_cast<size_t>(si)];
                        const u64 r = (g >= s1v) ? (g - s1v) : (s1v - g);
                        if (r == 0) continue;
                        int16_t sp = -1, sq = -1;
                        if (s1_idx.find(s1v, sp, sq)) {
                            push_edge(f_idx, r, base_c + 1, 3, -1, s1v, sp, sq, 0, -1, -1);
                        }
                    }
                }
            }

            if (best.na <= 2) return true;
            if (nxt.empty()) break;

            // Prune next frontier to top-36 distinct subgoals
            std::sort(nxt.begin(), nxt.end(),
                      [](const CandNext& a, const CandNext& b) { return a.score < b.score; });
            frontier.clear();
            const int beam_w = (depth == 0) ? 36 : 24;
            for (const auto& cn : nxt) {
                if (static_cast<int>(frontier.size()) >= beam_w) break;
                if (vis.insert(cn.bn.g).second) {
                    frontier.push_back(static_cast<int>(arena.size()));
                    arena.push_back(cn.bn);
                }
            }
        }

        (void)cf_bank;
        return best.na <= max_m;
    }

    void commitPlan(const int16_t* xs, int m, const BridgePlan& bp) {
        for (int i = 0; i < m; ++i) {
            setTabu(val[xs[i]]);
            delNode(xs[i]);
        }
        int16_t new_slots[8];
        for (int k = 0; k < bp.na; ++k) {
            const int s = addNode(bp.v[k], 3);
            new_slots[k] = static_cast<int16_t>(s);
            ord[nn++] = static_cast<int16_t>(s);
            int16_t p = (bp.p[k] <= -10) ? new_slots[-10 - bp.p[k]] : bp.p[k];
            int16_t q = (bp.q[k] <= -10) ? new_slots[-10 - bp.q[k]] : bp.q[k];
            known[s] = 1;
            nord[nk++] = static_cast<int16_t>(s);
            chg[nc++] = {static_cast<int16_t>(s), p, q};
            resolveFrom(nk - 1);
        }
        if (nu != 0) {
            std::fprintf(stderr, "FATAL commitPlan left nu=%d unresolved (m=%d na=%d)\n", nu, m, bp.na);
            std::abort();
        }
        applyOrder();
    }
};

// ============================================================================
// Register Scheduling & Associative Regrouping Capture
// ============================================================================

inline bool pack_and_verify(const santa2026::Puzzle& p,
                            const GCGState& st,
                            bool thorough,
                            u64 seed,
                            std::vector<santa2026::Instruction>& out_prog,
                            int& out_peak) {
    reg_sched::PuzzleSpec spec;
    for (int64_t v : p.starting_values) spec.starting_values.push_back(static_cast<u64>(v));
    for (int64_t t : p.targets) spec.targets.push_back(static_cast<u64>(t));
    spec.value_limit = static_cast<u64>(p.value_limit);
    spec.num_registers = p.registers;

    reg_sched::FixedDag fd = st.build_active_fixed_dag(spec);

    auto convert_and_check = [&](const reg_sched::ScheduleResult& sr) -> bool {
        out_peak = std::min(out_peak, sr.peak_registers);
        if (!sr.feasible || !sr.verified || sr.program.empty()) return false;
        std::vector<santa2026::Instruction> prog;
        prog.reserve(sr.program.size());
        for (const auto& ins : sr.program) {
            prog.push_back({reg_sched::op_to_char(ins.op),
                            static_cast<int>(ins.i),
                            static_cast<int>(ins.j),
                            static_cast<int>(ins.d)});
        }
        const auto vr = santa2026::verify_program(p, prog, true);
        if (!vr.valid || vr.peak_live_regs > p.registers) return false;
        out_prog = std::move(prog);
        out_peak = vr.peak_live_regs;
        return true;
    };

    out_peak = 999;

    {
        reg_sched::ScheduleOptions o;
        o.mode = reg_sched::Mode::Fast;
        o.target_registers = p.registers;
        o.early_stop_at_target = true;
        o.minimize_peak_strictly = true;
        o.max_recomputations = 0;
        o.time_budget_ms = 25.0;
        o.seed = seed;
        o.verify = true;
        const auto sr = reg_sched::schedule_fixed_dag(spec, fd, o);
        if (convert_and_check(sr)) return true;
    }

    {
        std::vector<u64> vset = st.export_active_values();
        reg_sched::ScheduleOptions o;
        o.mode = thorough ? reg_sched::Mode::Thorough : reg_sched::Mode::Fast;
        o.target_registers = p.registers;
        o.early_stop_at_target = true;
        o.allow_cross_recipes = true;
        o.prune_dead_nodes = true;
        o.minimize_peak_strictly = true;
        o.max_recomputations = 0;
        o.time_budget_ms = thorough ? 280.0 : 75.0;
        o.seed = seed ^ 0x9e3779b97f4a7c15ULL;
        o.verify = true;
        const auto sr = reg_sched::schedule_value_set(spec, vset, o);
        if (convert_and_check(sr)) return true;

        if (thorough && out_peak <= p.registers + 3) {
            std::vector<int> use(static_cast<size_t>(fd.num_nodes), 0);
            for (int n = 0; n < fd.num_nodes; ++n) {
                if (fd.pred_a[n] >= 0) ++use[fd.pred_a[n]];
                if (fd.pred_b[n] >= 0 && fd.pred_b[n] != fd.pred_a[n]) ++use[fd.pred_b[n]];
            }
            int tried_assoc = 0;
            for (int v = 0; v < fd.num_nodes && tried_assoc < 16; ++v) {
                if (fd.is_start[v] || fd.any_defined_unit[v]) continue;
                if (fd.op[v] != reg_sched::Op::Add && fd.op[v] != reg_sched::Op::Mul) continue;
                for (int side = 0; side < 2 && tried_assoc < 16; ++side) {
                    const int u = (side == 0) ? fd.pred_a[v] : fd.pred_b[v];
                    const int c = (side == 0) ? fd.pred_b[v] : fd.pred_a[v];
                    if (u < 0 || c < 0 || fd.is_start[u] || fd.is_target[u] || use[u] != 1) continue;
                    if (fd.op[u] != fd.op[v] || fd.any_defined_unit[u]) continue;
                    const int a = fd.pred_a[u], b = fd.pred_b[u];
                    if (a < 0 || b < 0) continue;
                    u64 new_u_val = 0;
                    if (!reg_sched::eval_op(fd.op[v], fd.values[a], fd.values[c], spec.value_limit, new_u_val))
                        continue;
                    if (new_u_val == fd.values[u]) continue;
                    ++tried_assoc;
                    std::vector<u64> vset2 = vset;
                    for (u64& x : vset2) {
                        if (x == fd.values[u]) { x = new_u_val; break; }
                    }
                    reg_sched::ScheduleOptions o2 = o;
                    o2.mode = reg_sched::Mode::Fast;
                    o2.time_budget_ms = 35.0;
                    o2.seed = seed + static_cast<u64>(tried_assoc) * 1337ULL;
                    const auto sr2 = reg_sched::schedule_value_set(spec, vset2, o2);
                    if (convert_and_check(sr2)) return true;
                }
            }
        }
    }

    // Multi-seed fast restarts for near-miss register walls (cheap, any mode).
    if (out_peak <= p.registers + 4) {
        std::vector<u64> vset = st.export_active_values();
        for (int k = 0; k < 2; ++k) {
            reg_sched::ScheduleOptions o;
            o.mode = reg_sched::Mode::Fast;
            o.target_registers = p.registers;
            o.early_stop_at_target = true;
            o.allow_cross_recipes = true;
            o.prune_dead_nodes = true;
            o.minimize_peak_strictly = true;
            o.max_recomputations = 0;
            o.time_budget_ms = 25.0;
            o.seed = seed * 2654435761ULL + static_cast<u64>(k) * 0x9e3779b97f4a7c15ULL + 7ULL;
            o.verify = true;
            const auto sr = reg_sched::schedule_value_set(spec, vset, o);
            if (convert_and_check(sr)) return true;
        }
    }

    // Recomputation rescue (thorough captures only): 1-2 recompute instructions
    // can drop an otherwise-unschedulable shorter DAG under the 48-register wall.
    // try_capture still accepts only strictly-shorter verified programs, so any
    // rescued program with recomps is a genuine net win.
    if (thorough) {
        std::vector<u64> vset = st.export_active_values();
        for (int rc = 1; rc <= 2; ++rc) {
            reg_sched::ScheduleOptions o;
            o.mode = reg_sched::Mode::Fast;
            o.target_registers = p.registers;
            o.early_stop_at_target = true;
            o.allow_cross_recipes = true;
            o.prune_dead_nodes = true;
            o.minimize_peak_strictly = true;
            o.max_recomputations = rc;
            o.time_budget_ms = 90.0;
            o.seed = seed * 0x9e3779b97f4a7c15ULL ^ (static_cast<u64>(rc) * 1337ULL + 99ULL);
            o.verify = true;
            const auto sr = reg_sched::schedule_value_set(spec, vset, o);
            if (convert_and_check(sr)) return true;
        }
    }
    return false;
}

// ============================================================================
// Multi-Cycle Grand-Canonical Cooling + 2-Lineage Union-Cooling Driver
// ============================================================================

struct SolveConfig {
    double seconds = 15.0;
    double z_hi_a = 10.0;
    double z_hi_b = 18.0;
    double z_lo = 0.02;
    double cycle_sec = 2.5;
    double p_hub = 0.045;
    double p_qr = 0.008;
    double p_hub_cone = 0.025;
    double p_two = 0.14;
    double p_cf_a = 0.12;
    double p_cf_b = 0.28;
    bool enable_union = true;
    u64 seed = 42;
};

struct SolveOutcome {
    int init_ops = 0;
    int best_ops = 0;
    int best_peak = 99;
    int best_dag_unsched = 0;
    double jaccard_ab = 1.0;
    double elapsed_sec = 0.0;
    AnnealStats stats;
    std::vector<santa2026::Instruction> best_program;
    bool improved = false;
};

inline double value_jaccard(const std::vector<u64>& a, const std::vector<u64>& b) {
    std::unordered_set<u64> sa(a.begin(), a.end());
    size_t inter = 0;
    std::unordered_set<u64> sb(b.begin(), b.end());
    for (u64 v : sb) if (sa.count(v)) ++inter;
    size_t uni = sa.size() + sb.size() - inter;
    return uni == 0 ? 1.0 : static_cast<double>(inter) / static_cast<double>(uni);
}

inline SolveOutcome solve_puzzle(const santa2026::Puzzle& puzzle,
                                 const std::vector<santa2026::Instruction>& init_prog,
                                 const SolveConfig& cfg) {
    const double t_start = now_sec();
    SolveOutcome out;
    const auto hv = santa2026::verify_program(puzzle, init_prog, true);
    if (!hv.valid) return out;

    out.init_ops = hv.length;
    out.best_ops = hv.length;
    out.best_peak = hv.peak_live_regs;
    out.best_dag_unsched = hv.length;
    out.best_program = init_prog;

    std::vector<u64> starts, targets, init_vals;
    std::vector<u64> regs(static_cast<size_t>(std::max(64, puzzle.registers)), 0ULL);
    for (size_t i = 0; i < puzzle.starting_values.size(); ++i) {
        regs[i] = static_cast<u64>(puzzle.starting_values[i]);
        starts.push_back(regs[i]);
    }
    for (int64_t t : puzzle.targets) targets.push_back(static_cast<u64>(t));
    for (const auto& ins : init_prog) {
        const u64 a = regs[static_cast<size_t>(ins.i)];
        const u64 b = regs[static_cast<size_t>(ins.j)];
        u64 v = 0;
        if (ins.op == '+') v = a + b;
        else if (ins.op == '-') v = a - b;
        else if (ins.op == '*') v = a * b;
        else v = a / b;
        regs[static_cast<size_t>(ins.d)] = v;
        init_vals.push_back(v);
    }

    const u64 vlim = static_cast<u64>(puzzle.value_limit);

    CFBank cf_bank;
    cf_bank.build(starts, targets, vlim);

    std::unordered_set<u64> failed_hashes;
    failed_hashes.reserve(256);

    auto try_capture = [&](GCGState& st, bool thorough) {
        u64 h = 0;
        const int act = st.compute_active_size(&h);
        if (act < out.best_dag_unsched) out.best_dag_unsched = act;
        if (act >= out.best_ops) return;
        if (!thorough && failed_hashes.count(h)) return;
        ++st.st.packs_tried;
        int pk = 99;
        std::vector<santa2026::Instruction> cand;
        if (pack_and_verify(puzzle, st, thorough, st.rng.next(), cand, pk)) {
            if (static_cast<int>(cand.size()) < out.best_ops) {
                ++st.st.packs_ok;
                out.best_ops = static_cast<int>(cand.size());
                out.best_peak = pk;
                out.best_program = std::move(cand);
                out.improved = true;
                failed_hashes.clear();
            }
        } else {
            failed_hashes.insert(h);
        }
    };

    auto run_lineage = [&](u64 seed,
                           double budget_sec,
                           double z_hi,
                           double p_cf,
                           const std::vector<u64>& start_vals,
                           const std::vector<uint8_t>* start_origins,
                           bool union_mode,
                           bool initial_ruin,
                           std::vector<u64>& out_best_vals,
                           AnnealStats& accum) {
        auto st = std::make_unique<GCGState>(seed);
        if (!st->init(starts, targets, start_vals, vlim, start_origins)) {
            out_best_vals = start_vals;
            return;
        }
        int lin_best_size = st->compute_active_size();
        out_best_vals = st->export_active_values();

        if (!union_mode) {
            if (st->quenchQRPass(&cf_bank) > 0) {
                st->fullPrune();
                try_capture(*st, false);
                int a0 = st->compute_active_size();
                if (a0 <= lin_best_size) {
                    lin_best_size = a0;
                    out_best_vals = st->export_active_values();
                }
            }
            if (initial_ruin) {
                st->ruinAndRecreate(&cf_bank, std::clamp(static_cast<int>(targets.size()) / 4, 3, 8));
            }
        }

        const double t0 = now_sec();
        const double cyc_s = std::clamp(cfg.cycle_sec, 0.4, std::max(0.4, budget_sec * 0.5));
        int last_cyc = 0;

        if (union_mode) {
            const int target_warm = std::max(out.best_ops + 10, 16);
            int guard = 0;
            while (st->size() > target_warm && guard < 12000 && (now_sec() - t0) < budget_sec * 0.35) {
                ++guard;
                ++st->st.steps;
                if (st->rng.u() < 0.96) {
                    st->moveRemoveOrSwap(0.05, out.best_ops, 0.08);
                } else {
                    st->moveTargetQRRebuild(-1, false, false, &cf_bank);
                }
                if ((guard & 63) == 0) try_capture(*st, false);
            }
        }

        while (true) {
            const double el = now_sec() - t0;
            if (el >= budget_sec) break;
            const double cyc_f = el / cyc_s;
            const int cyc_idx = static_cast<int>(cyc_f);
            const double phase = cyc_f - cyc_idx;

            if (cyc_idx != last_cyc) {
                st->fullPrune();
                st->quenchQRPass(&cf_bank);
                st->fullPrune();
                try_capture(*st, true);

                const int cur_act = st->compute_active_size();
                if (cur_act <= lin_best_size) {
                    lin_best_size = cur_act;
                    out_best_vals = st->export_active_values();
                } else if (cur_act > lin_best_size + 6 && st->rng.u() < 0.35) {
                    st->init(starts, targets, out_best_vals, vlim, nullptr);
                }
                // Kickstart next cycle with a small ruin-and-recreate perturbation on non-union cycles!
                if (!union_mode && (cyc_idx % 2 == 1)) {
                    st->ruinAndRecreate(&cf_bank, 3);
                }
                last_cyc = cyc_idx;
            }

            double z = 0.0;
            const double cyc_zhi = z_hi * ((cyc_idx % 3 == 1) ? 1.4 : (cyc_idx % 3 == 2 ? 0.75 : 1.0));
            if (phase < 0.80) {
                const double g = phase / 0.80;
                z = cyc_zhi * (1.0 - g) * (1.0 - g) + cfg.z_lo;
            } else {
                z = 0.0;
            }

            const int local_best = std::min(lin_best_size, out.best_ops);

            for (int step = 0; step < 192; ++step) {
                ++st->st.steps;
                const double r = st->rng.u();
                const int spares = std::max(0, st->size() - local_best);

                if (z > 0.0) {
                    // Equilibrium spares ~= z (rate scaled by 1/nn like relwalk's kappa/nn, boosted when spares < z)
                    const double target_rate = (spares < static_cast<int>(z))
                                                   ? (2.2 * z / std::max(30.0, static_cast<double>(st->nn)))
                                                   : (0.7 * z / std::max(40.0, static_cast<double>(st->nn)));
                    const double p_add = std::clamp(target_rate, 0.005, 0.16);
                    if (r < p_add) {
                        st->moveAddSpare(z, local_best, &cf_bank, p_cf, union_mode);
                    } else if (r < p_add + cfg.p_hub) {
                        st->moveHubInsert(z, local_best, union_mode);
                    } else if (r < p_add + cfg.p_hub + cfg.p_qr) {
                        const bool allow_up = (z > 1.0) && (spares < static_cast<int>(z) + 3);
                        st->moveTargetQRRebuild(-1, true, allow_up, &cf_bank);
                    } else if (r < p_add + cfg.p_hub + cfg.p_qr + cfg.p_hub_cone) {
                        const bool allow_up = (z > 1.0) && (spares < static_cast<int>(z) + 2);
                        st->moveSharedHubRebuild(true, allow_up, &cf_bank);
                    } else {
                        st->moveRemoveOrSwap(z, local_best, cfg.p_two);
                    }
                } else {
                    if (r < cfg.p_hub) {
                        st->moveHubInsert(0.0, local_best, union_mode);
                    } else if (r < cfg.p_hub + cfg.p_qr * 2.0) {
                        st->moveTargetQRRebuild(-1, false, false, &cf_bank);
                    } else if (r < cfg.p_hub + cfg.p_qr * 2.0 + cfg.p_hub_cone) {
                        st->moveSharedHubRebuild(false, false, &cf_bank);
                    } else {
                        st->moveRemoveOrSwap(0.0, local_best, cfg.p_two);
                    }
                }

                if ((step & 63) == 63 || st->size() < out.best_ops) {
                    const int act = st->compute_active_size();
                    if (act < lin_best_size) {
                        lin_best_size = act;
                        out_best_vals = st->export_active_values();
                    }
                    if (act < out.best_ops) {
                        try_capture(*st, false);
                    }
                }
            }
        }

        st->fullPrune();
        st->quenchQRPass(&cf_bank);
        st->fullPrune();
        try_capture(*st, true);
        if (st->compute_active_size() <= lin_best_size + 2) {
            if (st->compute_active_size() <= lin_best_size || out_best_vals == start_vals) {
                out_best_vals = st->export_active_values();
            }
        }

        accum.steps += st->st.steps;
        accum.adds += st->st.adds;
        accum.hub_adds += st->st.hub_adds;
        accum.cf_adds += st->st.cf_adds;
        accum.removes += st->st.removes;
        accum.swaps_k1 += st->st.swaps_k1;
        accum.swaps_k2 += st->st.swaps_k2;
        accum.uphill_1to2 += st->st.uphill_1to2;
        accum.qr_attempts += st->st.qr_attempts;
        accum.qr_wins += st->st.qr_wins;
        accum.qr_neutral += st->st.qr_neutral;
        accum.qr_uphill += st->st.qr_uphill;
        accum.cone_attempts += st->st.cone_attempts;
        accum.cone_wins += st->st.cone_wins;
        accum.ruin_rebuilds += st->st.ruin_rebuilds;
        accum.packs_tried += st->st.packs_tried;
        accum.packs_ok += st->st.packs_ok;
    };

    const double frac_a = cfg.enable_union ? 0.38 : 0.50;
    const double frac_b = cfg.enable_union ? 0.38 : 0.50;
    const double frac_u = cfg.enable_union ? 0.24 : 0.0;

    std::vector<u64> vals_a, vals_b;
    run_lineage(cfg.seed * 1000003ULL + 11ULL,
                cfg.seconds * frac_a,
                cfg.z_hi_a,
                cfg.p_cf_a,
                init_vals,
                nullptr,
                false,
                false,
                vals_a,
                out.stats);

    run_lineage(cfg.seed * 1000003ULL + 29ULL,
                cfg.seconds * frac_b,
                cfg.z_hi_b,
                cfg.p_cf_b,
                init_vals,
                nullptr,
                false,
                true,
                vals_b,
                out.stats);

    out.jaccard_ab = value_jaccard(vals_a, vals_b);

    if (cfg.enable_union && frac_u > 0.0) {
        const int before_union = out.best_ops;
        std::vector<u64> uvals;
        std::vector<uint8_t> uorig;
        uvals.reserve(vals_a.size() + vals_b.size());
        uorig.reserve(vals_a.size() + vals_b.size());
        std::unordered_map<u64, size_t> pos_map;
        for (u64 v : vals_a) {
            if (!pos_map.count(v)) {
                pos_map[v] = uvals.size();
                uvals.push_back(v);
                uorig.push_back(1);
            }
        }
        for (u64 v : vals_b) {
            auto it = pos_map.find(v);
            if (it != pos_map.end()) {
                uorig[it->second] = 3;
            } else {
                pos_map[v] = uvals.size();
                uvals.push_back(v);
                uorig.push_back(2);
            }
        }

        const bool distinct = (out.jaccard_ab < 0.999) &&
                              (static_cast<int>(uvals.size() + starts.size()) < MAXN - 24);
        std::vector<u64> vals_u;
        if (distinct) {
            const double half_u = cfg.seconds * frac_u * 0.5;
            run_lineage(cfg.seed * 1000003ULL + 47ULL,
                        half_u,
                        3.0,
                        cfg.p_cf_a,
                        uvals,
                        &uorig,
                        true,
                        false,
                        vals_u,
                        out.stats);
            run_lineage(cfg.seed * 1000003ULL + 73ULL,
                        half_u,
                        2.0,
                        cfg.p_cf_b,
                        uvals,
                        &uorig,
                        true,
                        false,
                        vals_u,
                        out.stats);
            if (out.best_ops < before_union) {
                out.stats.union_wins += static_cast<u64>(before_union - out.best_ops);
            }
        } else {
            run_lineage(cfg.seed * 1000003ULL + 97ULL,
                        cfg.seconds * frac_u,
                        cfg.z_hi_b * 1.3,
                        cfg.p_cf_b,
                        vals_a,
                        nullptr,
                        false,
                        true,
                        vals_u,
                        out.stats);
        }
    }

    out.elapsed_sec = now_sec() - t_start;
    return out;
}

// ============================================================================
// Standalone CSV & JSON Parsing Helpers
// ============================================================================

inline std::vector<std::string> parse_csv_row(const std::string& line) {
    std::vector<std::string> fields;
    std::string cur;
    bool in_quotes = false;
    for (size_t i = 0; i < line.size(); ++i) {
        char c = line[i];
        if (in_quotes) {
            if (c == '"') {
                if (i + 1 < line.size() && line[i + 1] == '"') {
                    cur.push_back('"');
                    ++i;
                } else {
                    in_quotes = false;
                }
            } else {
                cur.push_back(c);
            }
        } else {
            if (c == '"') {
                in_quotes = true;
            } else if (c == ',') {
                fields.push_back(std::move(cur));
                cur.clear();
            } else if (c != '\r') {
                cur.push_back(c);
            }
        }
    }
    fields.push_back(std::move(cur));
    return fields;
}

inline std::vector<int64_t> parse_int_array(const std::string& s) {
    std::vector<int64_t> out;
    size_t i = 0;
    while (i < s.size()) {
        while (i < s.size() && !std::isdigit(static_cast<unsigned char>(s[i])) && s[i] != '-') ++i;
        if (i >= s.size()) break;
        bool neg = false;
        if (s[i] == '-') { neg = true; ++i; }
        int64_t v = 0;
        while (i < s.size() && std::isdigit(static_cast<unsigned char>(s[i]))) {
            v = v * 10 + (s[i] - '0');
            ++i;
        }
        out.push_back(neg ? -v : v);
    }
    return out;
}

inline std::map<std::string, santa2026::Puzzle> load_puzzles_csv(const std::string& path) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error("Cannot open puzzles CSV: " + path);
    std::string header_line;
    std::getline(f, header_line);
    auto hdr = parse_csv_row(header_line);
    std::map<std::string, size_t> col;
    for (size_t i = 0; i < hdr.size(); ++i) col[hdr[i]] = i;

    std::map<std::string, santa2026::Puzzle> out;
    std::string line;
    while (std::getline(f, line)) {
        if (line.empty()) continue;
        auto flds = parse_csv_row(line);
        if (flds.size() < 5) continue;
        santa2026::Puzzle p;
        p.id = flds[col["id"]];
        p.starting_values = parse_int_array(flds[col["starting_values"]]);
        p.targets = parse_int_array(flds[col["targets"]]);
        p.value_limit = std::stoll(flds[col["value_limit"]]);
        p.registers = std::stoi(flds[col["registers"]]);
        out[p.id] = std::move(p);
    }
    return out;
}

inline std::map<std::string, std::string> load_programs_csv(const std::string& path) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error("Cannot open programs CSV: " + path);
    std::string line;
    std::getline(f, line);
    std::map<std::string, std::string> out;
    while (std::getline(f, line)) {
        if (line.empty()) continue;
        auto flds = parse_csv_row(line);
        if (flds.size() >= 2 && !flds[0].empty()) {
            out[flds[0]] = flds[1];
        }
    }
    return out;
}

inline std::string serialize_program_json(const std::vector<santa2026::Instruction>& prog) {
    std::string s;
    s.reserve(prog.size() * 14 + 2);
    s.push_back('[');
    for (size_t i = 0; i < prog.size(); ++i) {
        if (i > 0) s.push_back(',');
        s.push_back('[');
        s.push_back('"');
        s.push_back(prog[i].op);
        s.push_back('"');
        s.push_back(',');
        s += std::to_string(prog[i].i);
        s.push_back(',');
        s += std::to_string(prog[i].j);
        s.push_back(',');
        s += std::to_string(prog[i].d);
        s.push_back(']');
    }
    s.push_back(']');
    return s;
}

// ============================================================================
// Built-In Unit Tests & Planted Detour / QR Recovery
// ============================================================================

inline int run_self_tests() {
    std::printf("[self-test] 1. GCGState invariant & consistency fuzz (600 mutations)...\n");
    std::fflush(stdout);
    {
        std::vector<u64> starts = {3, 7, 13};
        std::vector<u64> targets = {91, 1000, 12345};
        std::vector<u64> vals = {
            1, 10, 100, 1000, 91, 12, 12000, 300, 12300, 4, 40, 12340, 5, 12345
        };
        GCGState st(12345ULL);
        if (!st.init(starts, targets, vals, 1000000000000000000ULL)) {
            std::fprintf(stderr, "FAIL: init failed\n");
            return 1;
        }
        CFBank cf;
        cf.build(starts, targets, 1000000000000000000ULL);
        for (int it = 0; it < 600; ++it) {
            ++st.st.steps;
            double z = (it % 100 < 60) ? 5.0 : 0.05;
            int mv = it % 5;
            if (mv == 0) st.moveAddSpare(z, 10, &cf, 0.2, false);
            else if (mv == 1) st.moveHubInsert(z, 10, false);
            else if (mv == 2) st.moveTargetQRRebuild(-1, true, z > 1.0, &cf);
            else if (mv == 3) st.moveSharedHubRebuild(true, z > 1.0, &cf);
            else st.moveRemoveOrSwap(z, 10, 0.2);
            if (!st.audit() || !st.consistent()) {
                std::fprintf(stderr, "FAIL: invariant broken at iter %d (mv=%d)\n", it, mv);
                return 1;
            }
        }
        st.fullPrune();
        if (!st.audit() || !st.consistent()) {
            std::fprintf(stderr, "FAIL: fullPrune broke invariant\n");
            return 1;
        }
        std::printf("  PASS (600/600 mutations consistent, pruned size=%d)\n", st.size());
    }

    std::printf("[self-test] 2. Planted 3-op detour recovery + verifier parity...\n");
    std::fflush(stdout);
    {
        santa2026::Puzzle p;
        p.id = "planted_detour";
        p.starting_values = {2, 5};
        p.targets = {10000};
        p.value_limit = 1000000000ULL;
        p.registers = 48;

        std::vector<santa2026::Instruction> bloated = {
            {'+', 1, 1, 2},
            {'+', 2, 2, 3},
            {'+', 3, 3, 4},
            {'+', 4, 2, 5},
            {'*', 5, 3, 6},
            {'*', 6, 2, 7},
        };
        SolveConfig cfg;
        cfg.seconds = 1.0;
        cfg.cycle_sec = 0.3;
        cfg.seed = 7;
        auto res = solve_puzzle(p, bloated, cfg);
        auto v1 = santa2026::verify_program(p, res.best_program, true);
        if (!v1.valid || res.best_ops > 3) {
            std::fprintf(stderr, "FAIL: did not recover 3-op detour (got %d ops)\n", res.best_ops);
            return 1;
        }
        std::printf("  PASS (planted 6 ops -> recovered %d ops, saved %d ops)\n",
                    res.best_ops, 6 - res.best_ops);
    }

    std::printf("[self-test] 3. 2-Lineage Union-Cooling Steiner recombination...\n");
    std::fflush(stdout);
    {
        std::vector<u64> starts = {3, 7};
        std::vector<u64> targets = {1000, 2401};
        std::vector<u64> va = {10, 100, 1000, 49, 98, 196, 245, 2450, 2401};
        std::vector<u64> vb = {49, 2401, 10, 20, 40, 50, 1000};
        std::vector<u64> vu = va;
        std::vector<uint8_t> uo(va.size(), 1);
        for (u64 v : vb) {
            auto it = std::find(vu.begin(), vu.end(), v);
            if (it != vu.end()) uo[static_cast<size_t>(it - vu.begin())] = 3;
            else { vu.push_back(v); uo.push_back(2); }
        }
        GCGState st(99ULL);
        if (!st.init(starts, targets, vu, 1000000000ULL, &uo)) {
            std::fprintf(stderr, "FAIL: union init failed\n");
            return 1;
        }
        st.fullPrune();
        if (!st.audit() || st.size() > 5) {
            std::fprintf(stderr, "FAIL: union prune expected <= 5, got %d\n", st.size());
            return 1;
        }
        std::printf("  PASS (V_A=9, V_B=7 -> union condensed to %d ops)\n", st.size());
    }

    std::printf("[self-test] 4. CF Latent-Base Bank recovery on synthetic shared-base targets...\n");
    std::fflush(stdout);
    {
        const u64 g = 104729ULL;
        std::vector<u64> starts = {2, 3, 5, 7};
        std::vector<u64> targets = {31 * g + 5, 47 * g - 3, 83 * g + 7, 101 * g - 2};
        CFBank cf;
        cf.build(starts, targets, 1000000000000ULL);
        bool found_g = false;
        for (const auto& s : cf.seeds) {
            if (s.base == g) { found_g = true; break; }
        }
        if (!found_g) {
            std::fprintf(stderr, "FAIL: CFBank missed planted latent base\n");
            return 1;
        }
        std::printf("  PASS (recovered planted 17-bit latent base g=%llu among %zu seeds)\n",
                    static_cast<unsigned long long>(g), cf.seeds.size());
    }

    std::printf("[self-test] 5. Planted 60-bit Quotient-Remainder MFFC collapse (5 ops -> 2 ops)...\n");
    std::fflush(stdout);
    {
        // Starts: {1000003, 999983, 17, 23} -> T = (17 + 23) * 1000003 + 999983 = 40 * 1000003 + 999983 = 41000103
        // Optimal from starts: q=17+23=40, prod=40*1000003=40000120, T=prod+999983 (3 ops total, 2 private intermediates!)
        // Planted bloated 6-op private cone (5 private intermediates):
        //   v1=17+17=34, v2=34*1000003=34000102, v3=23-17=6, v4=6*1000003=6000018, v5=v2+v4=40000120, T=v5+999983
        const u64 s0 = 1000003ULL, s1 = 999983ULL, s2 = 17ULL, s3 = 23ULL;
        const u64 T = 40ULL * s0 + s1;
        std::vector<u64> starts = {s0, s1, s2, s3};
        std::vector<u64> targets = {T};
        std::vector<u64> bloated = {34ULL, 34ULL * s0, 6ULL, 6ULL * s0, 40ULL * s0, T};
        GCGState st(777ULL);
        if (!st.init(starts, targets, bloated, 1000000000000000000ULL)) {
            std::fprintf(stderr, "FAIL: QR test init failed\n");
            return 1;
        }
        int w = st.quenchQRPass(nullptr);
        if (!st.audit() || !st.consistent() || w == 0 || st.size() > 3) {
            std::fprintf(stderr, "FAIL: QR MFFC collapse failed (w=%d, size=%d)\n", w, st.size());
            return 1;
        }
        std::printf("  PASS (planted 6 ops -> QR collapsed to %d ops in 1 pass)\n", st.size());
    }

    std::printf("[self-test] ALL 5 TESTS PASSED!\n");
    return 0;
}

}  // namespace cleanroom_gcg

int main(int argc, char** argv) {
    using namespace cleanroom_gcg;

    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--self-test") {
            return run_self_tests();
        }
    }

    std::map<std::string, std::string> args;
    for (int i = 1; i + 1 < argc; i += 2) {
        args[argv[i]] = argv[i + 1];
    }
    auto get = [&](const char* k, const char* def) -> std::string {
        auto it = args.find(k);
        return it != args.end() ? it->second : std::string(def);
    };

    for (const char* req : {"--puzzles", "--init", "--ids", "--out"}) {
        if (!args.count(req)) {
            std::fprintf(stderr,
                         "Usage: cleanroom_gcg --puzzles CSV --init CSV --ids ID,... --out CSV "
                         "[--seconds 15] [--threads 1] [--seed 42] [--cycle 2.5] "
                         "[--z-hi-a 8.0] [--z-hi-b 12.0] [--union 1] [--log JSONL] [--deadline 1e9]\n"
                         "   or: cleanroom_gcg --self-test\n");
            return 2;
        }
    }

    const auto puzzles = load_puzzles_csv(args["--puzzles"]);
    auto init_progs = load_programs_csv(args["--init"]);

    std::vector<std::string> ids;
    {
        std::istringstream ss(args["--ids"]);
        std::string tok;
        while (std::getline(ss, tok, ',')) {
            if (!tok.empty()) ids.push_back(tok);
        }
    }

    SolveConfig cfg;
    cfg.seconds = std::stod(get("--seconds", "15.0"));
    cfg.cycle_sec = std::stod(get("--cycle", "2.5"));
    cfg.z_hi_a = std::stod(get("--z-hi-a", "10.0"));
    cfg.z_hi_b = std::stod(get("--z-hi-b", "18.0"));
    cfg.z_lo = std::stod(get("--z-lo", "0.02"));
    cfg.p_hub = std::stod(get("--p-hub", "0.045"));
    cfg.p_qr = std::stod(get("--p-qr", "0.008"));
    cfg.p_hub_cone = std::stod(get("--p-hub-cone", "0.025"));
    cfg.p_two = std::stod(get("--p-two", "0.14"));
    cfg.p_cf_a = std::stod(get("--p-cf-a", "0.12"));
    cfg.p_cf_b = std::stod(get("--p-cf-b", "0.28"));
    cfg.enable_union = (get("--union", "1") != "0");
    cfg.seed = std::stoull(get("--seed", "42"));
    const int threads = std::max(1, std::stoi(get("--threads", "1")));
    const double deadline = std::stod(get("--deadline", "1e9"));
    const std::string out_path = args["--out"];
    const std::string log_path = get("--log", "");

    FILE* log_fp = log_path.empty() ? nullptr : std::fopen(log_path.c_str(), "a");
    const double t_global = now_sec();

    std::mutex mu;
    std::map<std::string, std::string> improved_csv;
    int total_init = 0, total_best = 0, total_wins = 0, done_cnt = 0;

    auto flush_csv = [&]() {
        const std::string tmp = out_path + ".tmp";
        {
            std::ofstream f(tmp);
            f << "id,program\n";
            for (const auto& [pid, prog_json] : improved_csv) {
                f << pid << ",\"";
                for (char c : prog_json) {
                    if (c == '"') f << '"';
                    f << c;
                }
                f << "\"\n";
            }
        }
        std::rename(tmp.c_str(), out_path.c_str());
    };

#pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
    for (int idx = 0; idx < static_cast<int>(ids.size()); ++idx) {
        if (now_sec() - t_global >= deadline) continue;
        const std::string& pid = ids[static_cast<size_t>(idx)];
        auto pit = puzzles.find(pid);
        if (pit == puzzles.end()) continue;

        std::string init_json;
        {
            std::lock_guard<std::mutex> g(mu);
            auto iit = init_progs.find(pid);
            if (iit == init_progs.end()) continue;
            init_json = iit->second;
        }

        std::vector<santa2026::Instruction> init_prog;
        std::string err;
        if (!santa2026::parse_program_json(init_json, init_prog, err)) {
            std::fprintf(stderr, "parse error on %s: %s\n", pid.c_str(), err.c_str());
            continue;
        }

        SolveConfig pcfg = cfg;
        pcfg.seed = cfg.seed + static_cast<u64>(idx) * 1009ULL;
        const double rem = deadline - (now_sec() - t_global);
        if (rem < 2.0) continue;
        pcfg.seconds = std::min(pcfg.seconds, rem - 1.0);

        SolveOutcome res = solve_puzzle(pit->second, init_prog, pcfg);

        std::lock_guard<std::mutex> g(mu);
        ++done_cnt;
        total_init += res.init_ops;
        total_best += res.best_ops;
        if (res.improved && res.best_ops < res.init_ops) {
            ++total_wins;
            improved_csv[pid] = serialize_program_json(res.best_program);
            flush_csv();
        }

        const int delta = res.best_ops - res.init_ops;
        std::printf("[%d/%zu] %s: %d -> %d (delta=%d, pk=%d, unsched=%d, J=%.2f, t=%.1fs, steps=%.1fk, up12=%llu, qr=%llu/%llu/%llu, hubs=%llu, cf=%llu, uwin=%llu)\n",
                    done_cnt, ids.size(), pid.c_str(),
                    res.init_ops, res.best_ops, delta, res.best_peak, res.best_dag_unsched,
                    res.jaccard_ab, res.elapsed_sec,
                    static_cast<double>(res.stats.steps) / 1e3,
                    static_cast<unsigned long long>(res.stats.uphill_1to2),
                    static_cast<unsigned long long>(res.stats.qr_wins),
                    static_cast<unsigned long long>(res.stats.qr_neutral),
                    static_cast<unsigned long long>(res.stats.qr_uphill),
                    static_cast<unsigned long long>(res.stats.hub_adds),
                    static_cast<unsigned long long>(res.stats.cf_adds),
                    static_cast<unsigned long long>(res.stats.union_wins));
        std::fflush(stdout);

        if (log_fp) {
            std::fprintf(log_fp,
                         "{\"id\":\"%s\",\"init\":%d,\"best\":%d,\"delta\":%d,\"peak\":%d,"
                         "\"unsched\":%d,\"jaccard_ab\":%.4f,\"sec\":%.2f,\"steps\":%llu,"
                         "\"adds\":%llu,\"hub_adds\":%llu,\"cf_adds\":%llu,\"removes\":%llu,"
                         "\"swaps_k1\":%llu,\"swaps_k2\":%llu,\"qr_attempts\":%llu,"
                         "\"qr_wins\":%llu,\"qr_neutral\":%llu,\"qr_uphill\":%llu,"
                         "\"cone_wins\":%llu,\"union_wins\":%llu,\"packs_tried\":%llu,\"packs_ok\":%llu}\n",
                         pid.c_str(), res.init_ops, res.best_ops, delta, res.best_peak,
                         res.best_dag_unsched, res.jaccard_ab, res.elapsed_sec,
                         static_cast<unsigned long long>(res.stats.steps),
                         static_cast<unsigned long long>(res.stats.adds),
                         static_cast<unsigned long long>(res.stats.hub_adds),
                         static_cast<unsigned long long>(res.stats.cf_adds),
                         static_cast<unsigned long long>(res.stats.removes),
                         static_cast<unsigned long long>(res.stats.swaps_k1),
                         static_cast<unsigned long long>(res.stats.swaps_k2),
                         static_cast<unsigned long long>(res.stats.qr_attempts),
                         static_cast<unsigned long long>(res.stats.qr_wins),
                         static_cast<unsigned long long>(res.stats.qr_neutral),
                         static_cast<unsigned long long>(res.stats.qr_uphill),
                         static_cast<unsigned long long>(res.stats.cone_wins),
                         static_cast<unsigned long long>(res.stats.union_wins),
                         static_cast<unsigned long long>(res.stats.packs_tried),
                         static_cast<unsigned long long>(res.stats.packs_ok));
            std::fflush(log_fp);
        }
    }

    flush_csv();
    if (log_fp) std::fclose(log_fp);

    std::printf("SUMMARY: done=%d/%zu init=%d best=%d delta=%d wins=%d wall=%.1fs\n",
                done_cnt, ids.size(), total_init, total_best, total_best - total_init,
                total_wins, now_sec() - t_global);
    return 0;
}
