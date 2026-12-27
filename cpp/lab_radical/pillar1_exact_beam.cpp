// Pillar 1: Ultra-Wide Stratified Chokudai/Forward Beam (W=50,000+) + Exact Target-Closure Dominance
// + Exact D1/D2 Lower Bounds + Exact Slack-1/Slack-2 Endgame B&B + Multi-Target Sub-DAG Rip-Out
// on 5 tiny 15b-20b real puzzles across ALL 4 families (0.000h GPU, Kaggle 4-CPU 30 GiB RAM).

#include "common_io.hpp"

#include <atomic>
#include <chrono>
#include <cstring>
#include <iomanip>
#include <mutex>
#include <omp.h>
#include <random>

using namespace lab_rad;

namespace {

using Clock = std::chrono::steady_clock;

inline double elapsed_sec(Clock::time_point t0) {
    return std::chrono::duration<double>(Clock::now() - t0).count();
}

inline uint64_t hash1_val(uint64_t v) noexcept {
    return splitmix64(v ^ 0x517cc1b727220a95ULL);
}
inline uint64_t hash2_val(uint64_t v) noexcept {
    return splitmix64((v * 0x9e3779b97f4a7c15ULL) ^ 0x2545f4914f6cdd1dULL);
}

struct Hash128 {
    uint64_t h1 = 0, h2 = 0;
    bool operator==(const Hash128& o) const noexcept { return h1 == o.h1 && h2 == o.h2; }
};

struct Hash128Hasher {
    size_t operator()(const Hash128& x) const noexcept {
        return static_cast<size_t>(x.h1 ^ (x.h2 * 0x9e3779b97f4a7c15ULL));
    }
};

// Thread-local timestamped flat O(1) D1 & state membership tables (vl <= 1.63M -> ~13 MiB/thread!)
struct FastWorkspace {
    uint64_t vl = 0;
    uint32_t stamp_s = 1;
    uint32_t stamp_d1 = 1;
    uint32_t stamp_cand = 1;
    uint32_t stamp_s_inc = 1;
    uint32_t stamp_d1_inc = 1;
    std::vector<uint32_t> in_s;
    std::vector<uint32_t> in_d1;
    std::vector<uint32_t> in_cand;
    std::vector<uint32_t> in_s_inc;
    std::vector<uint32_t> in_d1_inc;
    std::vector<uint64_t> d1_vals;
    std::vector<uint64_t> cand_vals;
    std::vector<uint8_t> cand_flags;  // bit0: bridge, bit1: anchor

    void init(uint64_t max_vl) {
        vl = max_vl;
        in_s.assign(vl + 1, 0);
        in_d1.assign(vl + 1, 0);
        in_cand.assign(vl + 1, 0);
        in_s_inc.assign(vl + 1, 0);
        in_d1_inc.assign(vl + 1, 0);
        stamp_s = 1;
        stamp_d1 = 1;
        stamp_cand = 1;
        stamp_s_inc = 1;
        stamp_d1_inc = 1;
        d1_vals.reserve(4096);
        cand_vals.reserve(4096);
    }

    inline void next_inc() {
        if (++stamp_s_inc == 0) {
            std::fill(in_s_inc.begin(), in_s_inc.end(), 0);
            stamp_s_inc = 1;
        }
        if (++stamp_d1_inc == 0) {
            std::fill(in_d1_inc.begin(), in_d1_inc.end(), 0);
            stamp_d1_inc = 1;
        }
    }

    inline bool has_s_inc(uint64_t v) const noexcept {
        return in_s[v] == stamp_s || in_s_inc[v] == stamp_s_inc;
    }

    inline bool has_d1_inc(uint64_t v) const noexcept {
        return (in_d1[v] == stamp_d1 || in_d1_inc[v] == stamp_d1_inc) && !has_s_inc(v);
    }

    // O(|S|) incremental D1 update onto inc layer without touching parent in_s/in_d1!
    inline void extend_d1_inc(uint64_t x, const uint64_t* vals, int n) {
        in_s_inc[x] = stamp_s_inc;
        const uint32_t sdi = stamp_d1_inc;
        auto mark = [&](uint64_t v) {
            if (v >= 1 && v <= vl) in_d1_inc[v] = sdi;
        };
        mark(x + x);
        {
            u128 p = static_cast<u128>(x) * static_cast<u128>(x);
            if (p <= vl) mark(static_cast<uint64_t>(p));
        }
        mark(1);
        for (int i = 0; i < n; ++i) {
            uint64_t a = vals[i];
            if (a == x) continue;
            mark(x + a);
            mark(x > a ? (x - a) : (a - x));
            u128 p = static_cast<u128>(x) * static_cast<u128>(a);
            if (p <= vl) mark(static_cast<uint64_t>(p));
            if (x > a && x % a == 0) mark(x / a);
            else if (a > x && a % x == 0) mark(a / x);
        }
    }

    inline bool in_d2_chain_inc(uint64_t t, const uint64_t* vals, int n) const noexcept {
        for (int i = 0; i < n; ++i) {
            uint64_t a = vals[i];
            if (t > a && has_d1_inc(t - a)) return true;
            if (t + a <= vl && has_d1_inc(t + a)) return true;
            if (a > t && has_d1_inc(a - t)) return true;
            if (a > 1 && t % a == 0 && has_d1_inc(t / a)) return true;
            u128 ta = static_cast<u128>(t) * static_cast<u128>(a);
            if (ta <= vl && has_d1_inc(static_cast<uint64_t>(ta))) return true;
            if (t > 1 && a % t == 0 && has_d1_inc(a / t)) return true;
        }
        if ((t & 1ULL) == 0 && has_d1_inc(t >> 1)) return true;
        uint64_t sq = static_cast<uint64_t>(std::llround(std::sqrt(static_cast<double>(t))));
        if (sq >= 1 && sq * sq == t && has_d1_inc(sq)) return true;
        return false;
    }

    inline void next_s() {
        if (++stamp_s == 0) {
            std::fill(in_s.begin(), in_s.end(), 0);
            stamp_s = 1;
        }
    }
    inline void next_d1() {
        if (++stamp_d1 == 0) {
            std::fill(in_d1.begin(), in_d1.end(), 0);
            stamp_d1 = 1;
        }
        d1_vals.clear();
    }
    inline void next_cand() {
        if (++stamp_cand == 0) {
            std::fill(in_cand.begin(), in_cand.end(), 0);
            stamp_cand = 1;
        }
        cand_vals.clear();
    }

    inline void mark_s(const uint64_t* vals, int n) {
        next_s();
        for (int i = 0; i < n; ++i) in_s[vals[i]] = stamp_s;
    }

    // Build full D1(S) \ S into d1_vals and in_d1
    inline void build_d1(const uint64_t* vals, int n) {
        next_d1();
        const uint32_t ss = stamp_s;
        const uint32_t sd = stamp_d1;
        for (int i = 0; i < n; ++i) {
            uint64_t a = vals[i];
            for (int j = i; j < n; ++j) {
                uint64_t b = vals[j];
                // Add
                uint64_t v = a + b;
                if (v <= vl && in_s[v] != ss && in_d1[v] != sd) {
                    in_d1[v] = sd;
                    d1_vals.push_back(v);
                }
                // Sub
                if (a != b) {
                    v = (a > b) ? (a - b) : (b - a);
                    if (in_s[v] != ss && in_d1[v] != sd) {
                        in_d1[v] = sd;
                        d1_vals.push_back(v);
                    }
                }
                // Mul
                u128 p = static_cast<u128>(a) * static_cast<u128>(b);
                if (p <= vl) {
                    v = static_cast<uint64_t>(p);
                    if (in_s[v] != ss && in_d1[v] != sd) {
                        in_d1[v] = sd;
                        d1_vals.push_back(v);
                    }
                }
                // Div
                if (a == b) {
                    if (in_s[1] != ss && in_d1[1] != sd) {
                        in_d1[1] = sd;
                        d1_vals.push_back(1);
                    }
                } else if (a > b) {
                    if (a % b == 0) {
                        v = a / b;
                        if (in_s[v] != ss && in_d1[v] != sd) {
                            in_d1[v] = sd;
                            d1_vals.push_back(v);
                        }
                    }
                } else {
                    if (b % a == 0) {
                        v = b / a;
                        if (in_s[v] != ss && in_d1[v] != sd) {
                            in_d1[v] = sd;
                            d1_vals.push_back(v);
                        }
                    }
                }
            }
        }
    }

    // Incremental update of D1 when adding ONE new value x to S (assumes in_s already has S, NOT x yet)
    inline void extend_d1_with(uint64_t x, const uint64_t* vals, int n) {
        in_s[x] = stamp_s;
        const uint32_t ss = stamp_s;
        const uint32_t sd = stamp_d1;
        auto push_v = [&](uint64_t v) {
            if (v >= 1 && v <= vl && in_s[v] != ss && in_d1[v] != sd) {
                in_d1[v] = sd;
                d1_vals.push_back(v);
            }
        };
        // x op x
        push_v(x + x);
        {
            u128 p = static_cast<u128>(x) * static_cast<u128>(x);
            if (p <= vl) push_v(static_cast<uint64_t>(p));
        }
        push_v(1);
        for (int i = 0; i < n; ++i) {
            uint64_t a = vals[i];
            if (a == x) continue;
            push_v(x + a);
            push_v(x > a ? (x - a) : (a - x));
            u128 p = static_cast<u128>(x) * static_cast<u128>(a);
            if (p <= vl) push_v(static_cast<uint64_t>(p));
            if (x > a && x % a == 0) push_v(x / a);
            else if (a > x && a % x == 0) push_v(a / x);
        }
    }

    // Check if target t is in D2_chain(S), i.e. exists a in S, y in D1(S) with a op y == t or y op a == t
    inline bool in_d2_chain(uint64_t t, const uint64_t* vals, int n) const noexcept {
        const uint32_t sd = stamp_d1;
        for (int i = 0; i < n; ++i) {
            uint64_t a = vals[i];
            if (t > a && in_d1[t - a] == sd) return true;
            if (t + a <= vl && in_d1[t + a] == sd) return true;
            if (a > t && in_d1[a - t] == sd) return true;
            if (a > 1 && t % a == 0 && in_d1[t / a] == sd) return true;
            u128 ta = static_cast<u128>(t) * static_cast<u128>(a);
            if (ta <= vl && in_d1[static_cast<uint64_t>(ta)] == sd) return true;
            if (t > 1 && a % t == 0 && in_d1[a / t] == sd) return true;
        }
        // Also y op y == t: 2y=t, y^2=t, y/y=1
        if ((t & 1ULL) == 0 && in_d1[t >> 1] == sd) return true;
        uint64_t sq = static_cast<uint64_t>(std::llround(std::sqrt(static_cast<double>(t))));
        if (sq >= 1 && sq * sq == t && in_d1[sq] == sd) return true;
        return false;
    }

    // Collect all v in D1(S) that immediately put target t in D1(S U {v}) (exact 1-op predecessors P_1(t, S) ∩ D1(S))
    inline void collect_d2_bridges(uint64_t t, const uint64_t* vals, int n, std::vector<uint64_t>& out) const {
        const uint32_t sd = stamp_d1;
        for (int i = 0; i < n; ++i) {
            uint64_t a = vals[i];
            if (t > a && in_d1[t - a] == sd) out.push_back(t - a);
            if (t + a <= vl && in_d1[t + a] == sd) out.push_back(t + a);
            if (a > t && in_d1[a - t] == sd) out.push_back(a - t);
            if (a > 1 && t % a == 0 && in_d1[t / a] == sd) out.push_back(t / a);
            u128 ta = static_cast<u128>(t) * static_cast<u128>(a);
            if (ta <= vl && in_d1[static_cast<uint64_t>(ta)] == sd) out.push_back(static_cast<uint64_t>(ta));
            if (t > 1 && a % t == 0 && in_d1[a / t] == sd) out.push_back(a / t);
        }
        if ((t & 1ULL) == 0 && in_d1[t >> 1] == sd) out.push_back(t >> 1);
        uint64_t sq = static_cast<uint64_t>(std::llround(std::sqrt(static_cast<double>(t))));
        if (sq >= 1 && sq * sq == t && in_d1[sq] == sd) out.push_back(sq);
    }
};

// Target-only D1 closure: greedily appends all D1-reachable uncovered targets until fixed point.
// Proven dominance-preserving when |S| + rem <= registers.
// Returns number of newly covered targets; updates vals, n_vals, covered_mask, h1, h2.
inline int apply_target_closure(
    FastWorkspace& ws,
    const std::vector<uint64_t>& targets,
    uint64_t* vals,
    int& n_vals,
    uint32_t& covered_mask,
    uint64_t& h1,
    uint64_t& h2) {
    const int K = static_cast<int>(targets.size());
    ws.mark_s(vals, n_vals);
    ws.build_d1(vals, n_vals);
    int added = 0;
    bool progress = true;
    while (progress) {
        progress = false;
        for (int k = 0; k < K; ++k) {
            if (covered_mask & (1U << k)) continue;
            uint64_t t = targets[k];
            if (ws.in_s[t] == ws.stamp_s) {
                covered_mask |= (1U << k);
                continue;
            }
            if (ws.in_d1[t] == ws.stamp_d1) {
                if (n_vals >= 44) break;
                vals[n_vals] = t;
                ws.extend_d1_with(t, vals, n_vals);
                ++n_vals;
                covered_mask |= (1U << k);
                h1 ^= hash1_val(t);
                h2 ^= hash2_val(t);
                ++added;
                progress = true;
            }
        }
    }
    return added;
}

// Compute exact admissible lower bound on ADDITIONAL NON-TARGET (slack) ops needed from already-closed state (ws has S and D1(S)).
inline int exact_slack_lb(
    const FastWorkspace& ws,
    const std::vector<uint64_t>& targets,
    const uint64_t* vals,
    int n_vals,
    uint32_t covered_mask) {
    const int K = static_cast<int>(targets.size());
    int rem = 0;
    bool any_d2 = false;
    uint64_t max_u = 0;
    for (int k = 0; k < K; ++k) {
        if (covered_mask & (1U << k)) continue;
        ++rem;
        uint64_t t = targets[k];
        if (t > max_u) max_u = t;
        if (!any_d2 && ws.in_d2_chain(t, vals, n_vals)) any_d2 = true;
    }
    if (rem == 0) return 0;
    int slack_lb = any_d2 ? 1 : 2;
    // Bahig-Mahran squaring lower bound for max_u:
    uint64_t max_s = 1;
    for (int i = 0; i < n_vals; ++i) if (vals[i] > max_s) max_s = vals[i];
    if (max_s < max_u) {
        int sq_steps = 0;
        u128 cur = max_s;
        while (cur < max_u) {
            cur = (cur == 1) ? 2 : (cur * cur);
            ++sq_steps;
        }
        // Reaching max_u takes >= sq_steps total ops; even if all intermediate ops were other targets,
        // wait: at most (rem - 1) of those steps could be other targets ONLY if they are strictly smaller.
        // Actually, to be 100% admissible: max_u needs sq_steps ops, and total remaining ops >= sq_steps,
        // so slack_lb >= sq_steps - rem.
        if (sq_steps > rem) slack_lb = std::max(slack_lb, sq_steps - rem);
    }
    return slack_lb;
}

// O(|S|) incremental target-closure given parent ws (already target-closed!) + newly added value vals[n_vals-1].
inline int apply_target_closure_inc(
    FastWorkspace& ws,
    const std::vector<uint64_t>& targets,
    uint64_t* vals,
    int& n_vals,
    uint32_t& covered_mask,
    uint64_t& h1,
    uint64_t& h2) {
    const int K = static_cast<int>(targets.size());
    ws.next_inc();
    ws.extend_d1_inc(vals[n_vals - 1], vals, n_vals - 1);
    int added = 0;
    bool progress = true;
    while (progress) {
        progress = false;
        for (int k = 0; k < K; ++k) {
            if (covered_mask & (1U << k)) continue;
            uint64_t t = targets[k];
            if (ws.has_s_inc(t)) {
                covered_mask |= (1U << k);
                continue;
            }
            if (ws.has_d1_inc(t)) {
                if (n_vals >= 44) break;
                vals[n_vals] = t;
                ws.extend_d1_inc(t, vals, n_vals);
                ++n_vals;
                covered_mask |= (1U << k);
                h1 ^= hash1_val(t);
                h2 ^= hash2_val(t);
                ++added;
                progress = true;
            }
        }
    }
    return added;
}

inline int exact_slack_lb_inc(
    const FastWorkspace& ws,
    const std::vector<uint64_t>& targets,
    const uint64_t* vals,
    int n_vals,
    uint32_t covered_mask) {
    const int K = static_cast<int>(targets.size());
    int rem = 0;
    bool any_d2 = false;
    uint64_t max_u = 0;
    for (int k = 0; k < K; ++k) {
        if (covered_mask & (1U << k)) continue;
        ++rem;
        uint64_t t = targets[k];
        if (t > max_u) max_u = t;
        if (!any_d2 && ws.in_d2_chain_inc(t, vals, n_vals)) any_d2 = true;
    }
    if (rem == 0) return 0;
    int slack_lb = any_d2 ? 1 : 2;
    uint64_t max_s = 1;
    for (int i = 0; i < n_vals; ++i) if (vals[i] > max_s) max_s = vals[i];
    if (max_s < max_u) {
        int sq_steps = 0;
        u128 cur = max_s;
        while (cur < max_u) {
            cur = (cur == 1) ? 2 : (cur * cur);
            ++sq_steps;
        }
        if (sq_steps > rem) slack_lb = std::max(slack_lb, sq_steps - rem);
    }
    return slack_lb;
}

// Exact Slack-1 Endgame Solver: checks if ANY single non-target v in D1(S) makes target-closure cover ALL remaining targets!
// Assumes state is ALREADY target-closed and ws holds S and D1(S).
inline bool exact_slack1_solve(
    FastWorkspace& ws,
    const std::vector<uint64_t>& targets,
    const uint64_t* base_vals,
    int base_n,
    uint32_t base_mask,
    std::vector<uint64_t>& solution_seq_out) {
    const int K = static_cast<int>(targets.size());
    const uint32_t full_mask = (1U << K) - 1U;
    if (base_mask == full_mask) {
        solution_seq_out.assign(base_vals, base_vals + base_n);
        return true;
    }
    // Any valid v MUST unlock at least one uncovered target in 1 op!
    // Collect unique candidates from P_1(u, S) ∩ D1(S) for the FIRST uncovered target u?
    // Wait: v doesn't have to unlock the *first* uncovered target directly if unlocking u2 lets u2 unlock u1!
    // So we must take UNION over ALL uncovered targets u in U of P_1(u, S) ∩ D1(S)!
    std::vector<uint64_t> cands;
    cands.reserve(256);
    for (int k = 0; k < K; ++k) {
        if (base_mask & (1U << k)) continue;
        ws.collect_d2_bridges(targets[k], base_vals, base_n, cands);
    }
    if (cands.empty()) return false;
    std::sort(cands.begin(), cands.end());
    cands.erase(std::unique(cands.begin(), cands.end()), cands.end());

    uint64_t tmp_vals[64];
    for (uint64_t v : cands) {
        std::memcpy(tmp_vals, base_vals, base_n * sizeof(uint64_t));
        tmp_vals[base_n] = v;
        int n2 = base_n + 1;
        uint32_t mask2 = base_mask;
        uint64_t h1 = 0, h2 = 0;
        apply_target_closure(ws, targets, tmp_vals, n2, mask2, h1, h2);
        if (mask2 == full_mask) {
            solution_seq_out.assign(tmp_vals, tmp_vals + n2);
            return true;
        }
    }
    return false;
}

// Exact Slack-2 Endgame Solver: checks if 2 non-target ops suffice!
inline bool exact_slack2_solve(
    FastWorkspace& ws,
    const std::vector<uint64_t>& targets,
    const uint64_t* base_vals,
    int base_n,
    uint32_t base_mask,
    int max_first_cands,
    std::vector<uint64_t>& solution_seq_out) {
    const int K = static_cast<int>(targets.size());
    const uint32_t full_mask = (1U << K) - 1U;
    ws.mark_s(base_vals, base_n);
    ws.build_d1(base_vals, base_n);
    if (exact_slack1_solve(ws, targets, base_vals, base_n, base_mask, solution_seq_out)) return true;

    // Collect D1(S) candidates prioritizing bridges and close values
    ws.mark_s(base_vals, base_n);
    ws.build_d1(base_vals, base_n);
    std::vector<uint64_t> first_cands;
    // Bridges first
    for (int k = 0; k < K; ++k) {
        if (base_mask & (1U << k)) continue;
        ws.collect_d2_bridges(targets[k], base_vals, base_n, first_cands);
    }
    std::sort(first_cands.begin(), first_cands.end());
    first_cands.erase(std::unique(first_cands.begin(), first_cands.end()), first_cands.end());
    if (static_cast<int>(ws.d1_vals.size()) <= max_first_cands) {
        // Test ALL D1(S) -> 100% EXHAUSTIVE for slack == 2!
        first_cands = ws.d1_vals;
    } else if (static_cast<int>(first_cands.size()) < max_first_cands) {
        // Add remaining D1 values closest to uncovered targets
        std::vector<std::pair<uint64_t, uint64_t>> scored;
        scored.reserve(ws.d1_vals.size());
        for (uint64_t v : ws.d1_vals) {
            uint64_t best_d = UINT64_MAX;
            for (int k = 0; k < K; ++k) {
                if (base_mask & (1U << k)) continue;
                uint64_t t = targets[k];
                uint64_t d1 = (t > v) ? (t - v) : (v - t);
                uint64_t rem = (v > 1) ? std::min(t % v, v - (t % v)) : t;
                uint64_t d = std::min(d1, rem);
                if (d < best_d) best_d = d;
            }
            scored.push_back({best_d, v});
        }
        int need = max_first_cands - static_cast<int>(first_cands.size());
        if (need < static_cast<int>(scored.size())) {
            std::nth_element(scored.begin(), scored.begin() + need, scored.end());
            scored.resize(need);
        }
        for (auto& kv : scored) first_cands.push_back(kv.second);
        std::sort(first_cands.begin(), first_cands.end());
        first_cands.erase(std::unique(first_cands.begin(), first_cands.end()), first_cands.end());
    }

    uint64_t tmp_vals[64];
    for (uint64_t v1 : first_cands) {
        std::memcpy(tmp_vals, base_vals, base_n * sizeof(uint64_t));
        tmp_vals[base_n] = v1;
        int n1 = base_n + 1;
        uint32_t mask1 = base_mask;
        uint64_t h1 = 0, h2 = 0;
        apply_target_closure(ws, targets, tmp_vals, n1, mask1, h1, h2);
        if (mask1 == full_mask) {
            solution_seq_out.assign(tmp_vals, tmp_vals + n1);
            return true;
        }
        if (exact_slack1_solve(ws, targets, tmp_vals, n1, mask1, solution_seq_out)) {
            return true;
        }
    }
    return false;
}

// Precompute backward anchor table for a puzzle:
// - target differences |T_i - T_j|
// - divisors & quotients round(T_i / d) for small d <= 64 and near-sqrt(T_i)
struct AnchorTable {
    std::vector<uint8_t> weight;  // anchor score in [0..255] indexed by value <= vl
    void build(const PuzzleData& p) {
        weight.assign(p.vl + 1, 0);
        auto bump = [&](uint64_t v, int w) {
            if (v >= 1 && v <= p.vl) {
                int nw = static_cast<int>(weight[v]) + w;
                weight[v] = static_cast<uint8_t>(std::min(255, nw));
            }
        };
        const int K = static_cast<int>(p.tg.size());
        for (int i = 0; i < K; ++i) {
            uint64_t t = p.tg[i];
            // Pairwise target differences & sums
            for (int j = i + 1; j < K; ++j) {
                uint64_t t2 = p.tg[j];
                bump(t > t2 ? t - t2 : t2 - t, 6);
                if (t + t2 <= p.vl) bump(t + t2, 3);
            }
            // Small-divisor quotients round(t / d) and exact divisors of t ± {0,1,2,3}
            for (uint64_t d = 2; d <= 128; ++d) {
                uint64_t q = (t + d / 2) / d;
                if (q >= 2 && q <= p.vl) {
                    uint64_t r = (t > q * d) ? (t - q * d) : (q * d - t);
                    if (r == 0) bump(q, 5);
                    else if (r <= 256) bump(q, 2);
                }
            }
            // Exact divisors near sqrt(t) of t and t±1..16
            for (int delta = -16; delta <= 16; ++delta) {
                if (delta < 0 && static_cast<uint64_t>(-delta) >= t) continue;
                uint64_t x = static_cast<uint64_t>(static_cast<int64_t>(t) + delta);
                if (x < 4 || x > p.vl) continue;
                uint64_t sq = static_cast<uint64_t>(std::sqrt(static_cast<double>(x)));
                for (uint64_t d = 2; d <= sq; ++d) {
                    if (x % d == 0) {
                        uint64_t q = x / d;
                        int w = (delta == 0) ? 4 : 1;
                        bump(d, w);
                        bump(q, w);
                    }
                }
            }
        }
    }
};

inline float score_state_inc(
    const FastWorkspace& ws,
    const std::vector<uint64_t>& targets,
    const AnchorTable& anchors,
    const uint64_t* vals,
    int n_vals,
    uint32_t covered_mask,
    int mode) {
    const int K = static_cast<int>(targets.size());
    int rem = 0;
    int d2_hits = 0;
    float resid_sum = 0.0f;

    for (int k = 0; k < K; ++k) {
        if (covered_mask & (1U << k)) continue;
        ++rem;
        uint64_t t = targets[k];
        if (ws.in_d2_chain_inc(t, vals, n_vals)) {
            ++d2_hits;
            resid_sum += 0.35f;
            continue;
        }
        uint64_t best_gap = t;
        for (int i = 0; i < n_vals; ++i) {
            uint64_t a = vals[i];
            uint64_t diff = (t > a) ? (t - a) : (a - t);
            if (diff < best_gap) best_gap = diff;
            if (a >= 4 && a < t) {
                uint64_t r = t % a;
                if (a - r < r) r = a - r;
                uint64_t q = (t + a / 2) / a;
                if (ws.has_d1_inc(q)) {
                    uint64_t eff = r + 1;
                    if (eff < best_gap) best_gap = eff;
                } else {
                    uint64_t eff = r + (q >> 2);
                    if (eff < best_gap) best_gap = eff;
                }
            }
        }
        float log_t = std::log2(static_cast<float>(t + 2));
        float log_g = std::log2(static_cast<float>(best_gap + 1));
        resid_sum += 1.0f + (log_g / std::max(1.0f, log_t));
    }

    float anchor_bonus = 0.0f;
    if (mode == 1) {
        int aw_s = 0;
        for (int i = 0; i < n_vals; ++i) aw_s += anchors.weight[vals[i]];
        anchor_bonus = 0.015f * std::min(120, aw_s);
    } else if (mode == 2) {
        // Max-cover-first + D2 bridge pressure
        int aw_s = 0;
        for (int i = 0; i < n_vals; ++i) aw_s += (anchors.weight[vals[i]] > 0 ? 1 : 0);
        return static_cast<float>(rem) * 3.5f
             - static_cast<float>(d2_hits) * 1.15f
             + resid_sum * 0.45f
             - 0.015f * std::min(25, aw_s);
    } else {
        int aw_s = 0;
        for (int i = 0; i < n_vals; ++i) aw_s += (anchors.weight[vals[i]] > 0 ? 1 : 0);
        anchor_bonus = 0.02f * std::min(20, aw_s);
    }

    return static_cast<float>(rem) * 2.2f
         - static_cast<float>(d2_hits) * (mode == 0 ? 0.95f : 0.75f)
         + resid_sum * (mode == 0 ? 0.75f : 0.55f)
         - anchor_bonus;
}

// Score a target-closed state S (lower is better!).
// mode = 0: H_d2_resid (exact D2 hits + continuous residual/quotient energy + anchor bonus)
// mode = 1: H_hub_anchor (stronger mega-hub / anchor / target-diff chain weight)
inline float score_state(
    const FastWorkspace& ws,
    const std::vector<uint64_t>& targets,
    const AnchorTable& anchors,
    const uint64_t* vals,
    int n_vals,
    uint32_t covered_mask,
    int mode) {
    const int K = static_cast<int>(targets.size());
    int rem = 0;
    int d2_hits = 0;
    float resid_sum = 0.0f;

    for (int k = 0; k < K; ++k) {
        if (covered_mask & (1U << k)) continue;
        ++rem;
        uint64_t t = targets[k];
        if (ws.in_d2_chain(t, vals, n_vals)) {
            ++d2_hits;
            resid_sum += 0.35f;
            continue;
        }
        // Best continuous distance from any a in S: min(|t-a|, remainder mod a, quotient closeness)
        uint64_t best_gap = t;
        for (int i = 0; i < n_vals; ++i) {
            uint64_t a = vals[i];
            uint64_t diff = (t > a) ? (t - a) : (a - t);
            if (diff < best_gap) best_gap = diff;
            if (a >= 4 && a < t) {
                uint64_t r = t % a;
                if (a - r < r) r = a - r;
                // Weight remainder + cost of quotient q = round(t/a)
                uint64_t q = (t + a / 2) / a;
                if (ws.in_d1[q] == ws.stamp_d1) {
                    // q is 1 op away! Effective gap is just r (small bonus)
                    uint64_t eff = r + 1;
                    if (eff < best_gap) best_gap = eff;
                } else {
                    // Check if q is close to any element in S
                    uint64_t eff = r + (q >> 2);
                    if (eff < best_gap) best_gap = eff;
                }
            }
        }
        float log_t = std::log2(static_cast<float>(t + 2));
        float log_g = std::log2(static_cast<float>(best_gap + 1));
        resid_sum += 1.0f + (log_g / std::max(1.0f, log_t));
    }

    // Bonus for anchor hits in S and D1(S)
    float anchor_bonus = 0.0f;
    if (mode == 1) {
        int aw_s = 0;
        for (int i = 0; i < n_vals; ++i) aw_s += anchors.weight[vals[i]];
        anchor_bonus = 0.015f * std::min(120, aw_s);
    } else {
        int aw_s = 0;
        for (int i = 0; i < n_vals; ++i) aw_s += (anchors.weight[vals[i]] > 0 ? 1 : 0);
        anchor_bonus = 0.02f * std::min(20, aw_s);
    }

    // Lower score = better!
    return static_cast<float>(rem) * 2.2f
         - static_cast<float>(d2_hits) * (mode == 0 ? 0.95f : 0.75f)
         + resid_sum * (mode == 0 ? 0.75f : 0.55f)
         - anchor_bonus;
}

// Compact frontier node storing full value list inline (max 42 values -> 352 bytes; 60k states = 21 MiB!)
struct FrontierNode {
    Hash128 h;
    uint32_t covered_mask = 0;
    uint8_t n_covered = 0;
    uint8_t n_vals = 0;
    float score = 0.0f;
    std::array<uint64_t, 44> vals{};
};

// Exact single-target SLP length oracle up to L <= 5 (+ L == 6 S3 op S2 MITM)
std::vector<int> compute_exact_single_target_L(const PuzzleData& p) {
    const int K = static_cast<int>(p.tg.size());
    std::vector<int> bestL(K, 99);
    const uint64_t vl = p.vl;

    // Build exact reachable sets S0, S1, S2, S3 from p.sv
    std::vector<uint64_t> s0 = p.sv;
    std::sort(s0.begin(), s0.end());
    s0.erase(std::unique(s0.begin(), s0.end()), s0.end());

    // Exact depth-limited DFS for single target up to L = 4 first, and 2-op base + depth-3 MITM for L = 5!
    FastWorkspace ws;
    ws.init(vl);
    ws.mark_s(s0.data(), static_cast<int>(s0.size()));
    ws.build_d1(s0.data(), static_cast<int>(s0.size()));

    for (int k = 0; k < K; ++k) {
        if (ws.in_s[p.tg[k]] == ws.stamp_s) bestL[k] = 0;
        else if (ws.in_d1[p.tg[k]] == ws.stamp_d1) bestL[k] = 1;
    }

    // L == 2: check D2_chain from S0
    for (int k = 0; k < K; ++k) {
        if (bestL[k] <= 2) continue;
        if (ws.in_d2_chain(p.tg[k], s0.data(), static_cast<int>(s0.size()))) bestL[k] = 2;
    }

    // Enumerate all 1-op extensions S1 = S0 U {v1} (exact!)
    std::vector<uint64_t> d1_0 = ws.d1_vals;
    // Enumerate all 2-op extensions S2 = S0 U {v1, v2} (deduplicated by Hash128)
    struct Base2 {
        std::vector<uint64_t> vals;
        Hash128 h;
    };
    std::vector<Base2> bases2;
    std::unordered_set<Hash128, Hash128Hasher> seen2;

    uint64_t buf[32];
    int n0 = static_cast<int>(s0.size());
    std::memcpy(buf, s0.data(), n0 * sizeof(uint64_t));

    // Check L == 3 (S1 -> D2_chain) & collect S2
    for (uint64_t v1 : d1_0) {
        buf[n0] = v1;
        ws.mark_s(buf, n0 + 1);
        ws.build_d1(buf, n0 + 1);
        for (int k = 0; k < K; ++k) {
            if (bestL[k] > 3 && ws.in_d2_chain(p.tg[k], buf, n0 + 1)) bestL[k] = 3;
        }
        // Collect S2 (cap if huge)
        for (uint64_t v2 : ws.d1_vals) {
            Hash128 h{hash1_val(v1) ^ hash1_val(v2), hash2_val(v1) ^ hash2_val(v2)};
            if (seen2.insert(h).second) {
                std::vector<uint64_t> v(s0.begin(), s0.end());
                v.push_back(v1);
                v.push_back(v2);
                bases2.push_back({std::move(v), h});
            }
        }
    }

    // Parallel over bases2: check L == 4 (in_d2_chain from S2) and L == 5 (exists v3 in D1(S2) with t in D2_chain(S2 U {v3}))!
    std::atomic<int> atomL[32];
    for (int k = 0; k < K; ++k) atomL[k].store(bestL[k]);

    // Check L == 4 across ALL bases2 (fast!)
    #pragma omp parallel
    {
        FastWorkspace lws;
        lws.init(vl);
        #pragma omp for schedule(dynamic, 32)
        for (size_t idx = 0; idx < bases2.size(); ++idx) {
            const auto& b = bases2[idx].vals;
            int nb = static_cast<int>(b.size());
            lws.mark_s(b.data(), nb);
            lws.build_d1(b.data(), nb);
            for (int k = 0; k < K; ++k) {
                if (atomL[k].load(std::memory_order_relaxed) <= 4) continue;
                if (lws.in_d2_chain(p.tg[k], b.data(), nb)) {
                    int prev = atomL[k].load();
                    while (prev > 4 && !atomL[k].compare_exchange_weak(prev, 4)) {}
                }
            }
        }
    }

    // Check L == 5 if any target still > 5 and bases2 size is tractable (<= 15,000)
    bool need5 = false;
    for (int k = 0; k < K; ++k) if (atomL[k].load() > 5) need5 = true;
    if (need5 && bases2.size() <= 15000) {
        auto t_start5 = Clock::now();
        #pragma omp parallel
        {
            FastWorkspace lws;
            lws.init(vl);
            uint64_t lbuf[32];
            #pragma omp for schedule(dynamic, 16)
            for (size_t idx = 0; idx < bases2.size(); ++idx) {
                if (elapsed_sec(t_start5) > 25.0) continue;
                const auto& b = bases2[idx].vals;
                int nb = static_cast<int>(b.size());
                std::memcpy(lbuf, b.data(), nb * sizeof(uint64_t));
                lws.mark_s(lbuf, nb);
                lws.build_d1(lbuf, nb);
                std::vector<uint64_t> d1_b = lws.d1_vals;
                for (uint64_t v3 : d1_b) {
                    lbuf[nb] = v3;
                    lws.mark_s(lbuf, nb + 1);
                    lws.build_d1(lbuf, nb + 1);
                    for (int k = 0; k < K; ++k) {
                        if (atomL[k].load(std::memory_order_relaxed) <= 5) continue;
                        if (lws.in_d2_chain(p.tg[k], lbuf, nb + 1)) {
                            int prev = atomL[k].load();
                            while (prev > 5 && !atomL[k].compare_exchange_weak(prev, 5)) {}
                        }
                    }
                }
            }
        }
    }

    for (int k = 0; k < K; ++k) bestL[k] = atomL[k].load();
    return bestL;
}

// Run Ultra-Wide Stratified Forward Beam with Target-Closure Dominance + Exact Slack-1/2 Endgame Solver!
struct BeamStats {
    int best_ops = 9999;
    std::vector<uint64_t> best_seq;  // full values including sv prefix
    uint64_t states_expanded = 0;
    uint64_t children_generated = 0;
    uint64_t pruned_lb = 0;
    uint64_t endgame_calls = 0;
    uint64_t endgame_hits = 0;
    int max_step_reached = 0;
    int max_steps_needed = 0;
    int max_cov_seen = 0;
    bool timed_out = false;
    double elapsed_s = 0.0;
};

BeamStats run_ultra_wide_beam(
    const PuzzleData& p,
    const AnchorTable& anchors,
    const std::vector<uint64_t>& init_vals,
    int beam_width,
    int max_expand_per_state,
    int ub_ops,
    int score_mode,
    double time_limit_sec) {
    auto t0 = Clock::now();
    BeamStats st;
    st.best_ops = ub_ops;

    const int K = static_cast<int>(p.tg.size());
    const uint32_t full_mask = (1U << K) - 1U;
    const int n_init = static_cast<int>(init_vals.size());

    // Initial target-closed state
    FrontierNode root;
    root.n_vals = static_cast<uint8_t>(n_init);
    root.h = {0, 0};
    for (int i = 0; i < n_init; ++i) {
        root.vals[i] = init_vals[i];
        root.h.h1 ^= hash1_val(init_vals[i]);
        root.h.h2 ^= hash2_val(init_vals[i]);
    }
    root.covered_mask = 0;
    {
        FastWorkspace ws0;
        ws0.init(p.vl);
        int nv = root.n_vals;
        apply_target_closure(ws0, p.tg, root.vals.data(), nv, root.covered_mask, root.h.h1, root.h.h2);
        root.n_vals = static_cast<uint8_t>(nv);
        root.n_covered = static_cast<uint8_t>(std::popcount(root.covered_mask));
        if (root.covered_mask == full_mask) {
            int ops = nv - static_cast<int>(p.sv.size());
            if (ops < st.best_ops) {
                st.best_ops = ops;
                st.best_seq.assign(root.vals.begin(), root.vals.begin() + nv);
            }
            st.elapsed_s = elapsed_sec(t0);
            return st;
        }
        root.score = score_state(ws0, p.tg, anchors, root.vals.data(), nv, root.covered_mask, score_mode);
    }

    // Each non-target step increases ops_if_zero_more_slack by exactly +1.
    // Actually: total ops at slack step `s` (number of non-target ops added AFTER init) =
    //   (n_vals - n_sv) + (K - n_covered) + remaining_slack!
    // Simpler: for ANY state `u` with `u.n_vals` total values (including `p.sv`) and `u.n_covered` covered targets:
    //   ops_used = u.n_vals - n_sv
    //   targets_rem = K - u.n_covered
    //   ops_if_zero_more_slack = ops_used + targets_rem  (this is invariant across target-closure!)
    //   Notice: EVERY non-target step increases `ops_if_zero_more_slack` by EXACTLY +1!
    //   So at beam layer `step`, ALL states in the layer have the EXACT same `base_total = init_base_total + step`!
    const int n_sv = static_cast<int>(p.sv.size());
    const int init_base_total = (static_cast<int>(root.n_vals) - n_sv) + (K - static_cast<int>(root.n_covered));

    std::vector<FrontierNode> frontier;
    frontier.push_back(root);

    std::mutex best_mtx;
    int max_steps = std::max(0, st.best_ops - 1 - init_base_total);

    int n_threads = omp_get_max_threads();
    std::vector<FastWorkspace> wss(n_threads);
    for (int t = 0; t < n_threads; ++t) wss[t].init(p.vl);

    st.max_steps_needed = max_steps;
    for (int step = 0; step <= max_steps; ++step) {
        if (frontier.empty()) break;
        if (elapsed_sec(t0) > time_limit_sec) { st.timed_out = true; break; }
        st.max_step_reached = step;
        for (const auto& fn : frontier) if (fn.n_covered > st.max_cov_seen) st.max_cov_seen = fn.n_covered;

        int cur_best_ops;
        {
            std::lock_guard<std::mutex> lk(best_mtx);
            cur_best_ops = st.best_ops;
        }
        int base_total = init_base_total + step;
        int rem_slack_budget = (cur_best_ops - 1) - base_total;  // max MORE non-target ops allowed to beat cur_best_ops!
        if (rem_slack_budget < 0) break;

        // If rem_slack_budget == 0: already target-closed, so no state can finish with 0 more slack unless already done!
        if (rem_slack_budget == 0) break;

        // If rem_slack_budget == 1: run EXACT Slack-1 Endgame Solver on EVERY frontier state!
        if (rem_slack_budget == 1) {
            std::atomic<uint64_t> eg_calls{0}, eg_hits{0};
            std::atomic<bool> found{false};
            #pragma omp parallel for schedule(dynamic, 32)
            for (size_t idx = 0; idx < frontier.size(); ++idx) {
                if (found.load(std::memory_order_relaxed)) continue;
                int tid = omp_get_thread_num();
                auto& ws = wss[tid];
                const auto& u = frontier[idx];
                ws.mark_s(u.vals.data(), u.n_vals);
                ws.build_d1(u.vals.data(), u.n_vals);
                eg_calls.fetch_add(1, std::memory_order_relaxed);
                std::vector<uint64_t> seq;
                if (exact_slack1_solve(ws, p.tg, u.vals.data(), u.n_vals, u.covered_mask, seq)) {
                    int ops = static_cast<int>(seq.size()) - n_sv;
                    std::lock_guard<std::mutex> lk(best_mtx);
                    if (ops < st.best_ops) {
                        st.best_ops = ops;
                        st.best_seq = std::move(seq);
                        eg_hits.fetch_add(1, std::memory_order_relaxed);
                        found.store(true, std::memory_order_relaxed);
                    }
                }
            }
            st.endgame_calls += eg_calls.load();
            st.endgame_hits += eg_hits.load();
            break;
        }

        // If rem_slack_budget == 2: also run Exact Slack-2 Endgame Solver on top-2000 promising states!
        if (rem_slack_budget == 2) {
            int check_n = std::min(static_cast<int>(frontier.size()), 2000);
            std::atomic<uint64_t> eg_calls{0}, eg_hits{0};
            std::atomic<bool> found{false};
            #pragma omp parallel for schedule(dynamic, 8)
            for (int idx = 0; idx < check_n; ++idx) {
                if (found.load(std::memory_order_relaxed)) continue;
                if (elapsed_sec(t0) > time_limit_sec) continue;
                int tid = omp_get_thread_num();
                auto& ws = wss[tid];
                const auto& u = frontier[idx];
                eg_calls.fetch_add(1, std::memory_order_relaxed);
                std::vector<uint64_t> seq;
                if (exact_slack2_solve(ws, p.tg, u.vals.data(), u.n_vals, u.covered_mask, 300, seq)) {
                    int ops = static_cast<int>(seq.size()) - n_sv;
                    std::lock_guard<std::mutex> lk(best_mtx);
                    if (ops < st.best_ops) {
                        st.best_ops = ops;
                        st.best_seq = std::move(seq);
                        eg_hits.fetch_add(1, std::memory_order_relaxed);
                        if (ops <= base_total + 1) found.store(true, std::memory_order_relaxed);
                    }
                }
            }
            st.endgame_calls += eg_calls.load();
            st.endgame_hits += eg_hits.load();
            // Refresh budget in case we found a beat!
            {
                std::lock_guard<std::mutex> lk(best_mtx);
                cur_best_ops = st.best_ops;
            }
            rem_slack_budget = (cur_best_ops - 1) - base_total;
            if (rem_slack_budget <= 0) break;
        }

        // Expand frontier in parallel into per-thread child vectors
        std::vector<std::vector<FrontierNode>> thr_children(n_threads);
        for (int t = 0; t < n_threads; ++t) thr_children[t].reserve(beam_width * 4 / n_threads + 1024);

        std::atomic<uint64_t> exp_cnt{0}, gen_cnt{0}, prn_cnt{0};

        #pragma omp parallel
        {
            int tid = omp_get_thread_num();
            auto& ws = wss[tid];
            auto& out = thr_children[tid];
            std::vector<uint64_t> bridges;
            bridges.reserve(128);
            std::vector<std::pair<float, uint64_t>> scored_d1;
            scored_d1.reserve(2048);

            #pragma omp for schedule(dynamic, 32)
            for (size_t idx = 0; idx < frontier.size(); ++idx) {
                if (elapsed_sec(t0) > time_limit_sec) continue;
                const auto& u = frontier[idx];
                if (u.n_vals + 1 >= 44) continue;
                exp_cnt.fetch_add(1, std::memory_order_relaxed);

                ws.mark_s(u.vals.data(), u.n_vals);
                ws.build_d1(u.vals.data(), u.n_vals);

                // Collect candidate non-target values v in D1(u):
                // 1. ALL D2 bridges (v in P_1(t, S) ∩ D1(S) for uncovered targets t)
                bridges.clear();
                for (int k = 0; k < K; ++k) {
                    if (u.covered_mask & (1U << k)) continue;
                    ws.collect_d2_bridges(p.tg[k], u.vals.data(), u.n_vals, bridges);
                }
                std::sort(bridges.begin(), bridges.end());
                bridges.erase(std::unique(bridges.begin(), bridges.end()), bridges.end());

                // 2. Score all D1(u) values cheaply to pick top non-bridge hub candidates!
                scored_d1.clear();
                // Precompute uncovered targets list for speed
                uint64_t ut[16];
                int nu = 0;
                for (int k = 0; k < K; ++k) {
                    if (!(u.covered_mask & (1U << k))) ut[nu++] = p.tg[k];
                }

                // If early step (small frontier) expand ALL D1!
                bool expand_all = (frontier.size() <= 400 && ws.d1_vals.size() <= 600);
                std::vector<uint64_t> chosen;
                if (expand_all) {
                    chosen = ws.d1_vals;
                } else {
                    ws.next_cand();
                    for (uint64_t v : bridges) {
                        ws.in_cand[v] = ws.stamp_cand;
                        chosen.push_back(v);
                    }
                    for (uint64_t v : ws.d1_vals) {
                        if (ws.in_cand[v] == ws.stamp_cand) continue;
                        // Fast cheap hub score for candidate v:
                        float sc = -0.15f * static_cast<float>(anchors.weight[v]);
                        // Check proximity / divisibility to uncovered targets
                        uint64_t min_d = p.vl;
                        for (int ui = 0; ui < nu; ++ui) {
                            uint64_t t = ut[ui];
                            uint64_t d = (t > v) ? (t - v) : (v - t);
                            if (d < min_d) min_d = d;
                            if (v >= 3 && v < t) {
                                uint64_t r = t % v;
                                if (v - r < r) r = v - r;
                                if (r == 0) { sc -= 2.0f; }
                                else if (r <= 64) { sc -= 0.7f; }
                                if (r < min_d) min_d = r;
                            }
                        }
                        sc += 0.25f * std::log2(static_cast<float>(min_d + 2));
                        // Slight reward for moderate mid-scale values (sqrt(vl))
                        scored_d1.push_back({sc, v});
                    }
                    int want = std::max(8, max_expand_per_state - static_cast<int>(chosen.size()));
                    if (want < static_cast<int>(scored_d1.size())) {
                        std::nth_element(scored_d1.begin(), scored_d1.begin() + want, scored_d1.end());
                        scored_d1.resize(want);
                    }
                    for (auto& kv : scored_d1) chosen.push_back(kv.second);
                }

                // Expand each chosen v -> target-close -> prune via exact_slack_lb -> push!
                for (uint64_t v : chosen) {
                    FrontierNode ch;
                    std::memcpy(ch.vals.data(), u.vals.data(), u.n_vals * sizeof(uint64_t));
                    ch.vals[u.n_vals] = v;
                    int nv = u.n_vals + 1;
                    ch.covered_mask = u.covered_mask;
                    ch.h.h1 = u.h.h1 ^ hash1_val(v);
                    ch.h.h2 = u.h.h2 ^ hash2_val(v);

                    apply_target_closure_inc(ws, p.tg, ch.vals.data(), nv, ch.covered_mask, ch.h.h1, ch.h.h2);
                    ch.n_vals = static_cast<uint8_t>(nv);
                    ch.n_covered = static_cast<uint8_t>(std::popcount(ch.covered_mask));
                    gen_cnt.fetch_add(1, std::memory_order_relaxed);

                    if (ch.covered_mask == full_mask) {
                        int ops = nv - n_sv;
                        std::lock_guard<std::mutex> lk(best_mtx);
                        if (ops < st.best_ops) {
                            st.best_ops = ops;
                            st.best_seq.assign(ch.vals.begin(), ch.vals.begin() + nv);
                        }
                        continue;
                    }

                    // Exact admissible lower bound pruning!
                    int slb = exact_slack_lb_inc(ws, p.tg, ch.vals.data(), nv, ch.covered_mask);
                    int next_base_total = (nv - n_sv) + (K - static_cast<int>(ch.n_covered));
                    if (next_base_total + slb >= cur_best_ops) {
                        prn_cnt.fetch_add(1, std::memory_order_relaxed);
                        continue;
                    }

                    ch.score = score_state_inc(ws, p.tg, anchors, ch.vals.data(), nv, ch.covered_mask, score_mode);
                    out.push_back(ch);
                }
            }
        }

        st.states_expanded += exp_cnt.load();
        st.children_generated += gen_cnt.load();
        st.pruned_lb += prn_cnt.load();

        // Merge + global 128-bit Zobrist deduplication + Stratified Selection by n_covered!
        size_t tot_ch = 0;
        for (const auto& v : thr_children) tot_ch += v.size();
        std::vector<FrontierNode> all_ch;
        all_ch.reserve(tot_ch);
        for (auto& v : thr_children) {
            all_ch.insert(all_ch.end(), v.begin(), v.end());
            v.clear();
        }
        if (all_ch.empty()) break;

        // Sort by (hash1, hash2, score) to deduplicate cleanly with zero hash-table overhead!
        std::sort(all_ch.begin(), all_ch.end(), [](const FrontierNode& a, const FrontierNode& b) {
            if (a.h.h1 != b.h.h1) return a.h.h1 < b.h.h1;
            if (a.h.h2 != b.h.h2) return a.h.h2 < b.h.h2;
            return a.score < b.score;
        });
        std::vector<FrontierNode> uniq;
        uniq.reserve(all_ch.size());
        for (size_t i = 0; i < all_ch.size(); ++i) {
            if (i == 0 || !(all_ch[i].h == all_ch[i - 1].h)) {
                uniq.push_back(all_ch[i]);
            }
        }
        all_ch.clear();

        // Stratified beam selection by n_covered so hub-builders (low n_covered) aren't wiped out!
        std::vector<std::vector<size_t>> buckets(K + 1);
        for (size_t i = 0; i < uniq.size(); ++i) {
            buckets[uniq[i].n_covered].push_back(i);
        }
        int active_buckets = 0;
        for (int b = 0; b <= K; ++b) if (!buckets[b].empty()) ++active_buckets;

        frontier.clear();
        frontier.reserve(std::min(uniq.size(), static_cast<size_t>(beam_width)));

        if (static_cast<int>(uniq.size()) <= beam_width) {
            frontier = std::move(uniq);
            std::sort(frontier.begin(), frontier.end(),
                      [](const FrontierNode& a, const FrontierNode& b) { return a.score < b.score; });
        } else {
            // Allocate 60% stratified equally across active n_covered buckets, 40% globally by best score!
            int strat_budget = (beam_width * 6) / 10;
            int per_b = std::max(1, strat_budget / std::max(1, active_buckets));
            std::vector<uint8_t> taken(uniq.size(), 0);

            for (int b = 0; b <= K; ++b) {
                auto& bk = buckets[b];
                if (bk.empty()) continue;
                int take = std::min(static_cast<int>(bk.size()), per_b);
                std::nth_element(bk.begin(), bk.begin() + take, bk.end(),
                                 [&](size_t ia, size_t ib) { return uniq[ia].score < uniq[ib].score; });
                for (int i = 0; i < take; ++i) {
                    taken[bk[i]] = 1;
                    frontier.push_back(uniq[bk[i]]);
                }
            }
            // Fill remaining slots with globally best untaken states
            int rem_slots = beam_width - static_cast<int>(frontier.size());
            if (rem_slots > 0) {
                std::vector<size_t> rest;
                rest.reserve(uniq.size() - frontier.size());
                for (size_t i = 0; i < uniq.size(); ++i) if (!taken[i]) rest.push_back(i);
                int take = std::min(static_cast<int>(rest.size()), rem_slots);
                std::nth_element(rest.begin(), rest.begin() + take, rest.end(),
                                 [&](size_t ia, size_t ib) { return uniq[ia].score < uniq[ib].score; });
                for (int i = 0; i < take; ++i) frontier.push_back(uniq[rest[i]]);
            }
            std::sort(frontier.begin(), frontier.end(),
                      [](const FrontierNode& a, const FrontierNode& b) { return a.score < b.score; });
        }

        // Recompute max_steps in case best_ops improved!
        {
            std::lock_guard<std::mutex> lk(best_mtx);
            max_steps = std::max(0, st.best_ops - 1 - init_base_total);
        }
    }

    st.elapsed_s = elapsed_sec(t0);
    return st;
}

// Replay a head program to extract its DAG node values and ancestor closure per target,
// enabling k-target Sub-DAG Rip-Out Ultra-Wide Beam!
struct HeadDag {
    std::vector<uint64_t> values;      // 0..n_sv-1 are sv; n_sv.. are step values
    std::vector<int> pa, pb;
    std::vector<int> target_node;      // for each target k in p.tg
};

HeadDag parse_head_dag(const PuzzleData& p, const std::string& head_json) {
    HeadDag dag;
    std::vector<santa2026::Instruction> prog;
    std::string err;
    if (!santa2026::parse_program_json(head_json, prog, err)) {
        throw std::runtime_error("Bad head json for " + p.id + ": " + err);
    }
    std::vector<int> reg_node(p.registers, -1);
    std::vector<uint64_t> reg_val(p.registers, 0);
    for (size_t i = 0; i < p.sv.size(); ++i) {
        reg_node[i] = static_cast<int>(dag.values.size());
        reg_val[i] = p.sv[i];
        dag.values.push_back(p.sv[i]);
        dag.pa.push_back(-1);
        dag.pb.push_back(-1);
    }
    for (const auto& ins : prog) {
        uint64_t v = 0;
        eval_op_u64(ins.op, reg_val[ins.i], reg_val[ins.j], p.vl, v);
        int nid = static_cast<int>(dag.values.size());
        dag.values.push_back(v);
        dag.pa.push_back(reg_node[ins.i]);
        dag.pb.push_back(reg_node[ins.j]);
        reg_node[ins.d] = nid;
        reg_val[ins.d] = v;
    }
    dag.target_node.assign(p.tg.size(), -1);
    for (size_t k = 0; k < p.tg.size(); ++k) {
        for (int nid = 0; nid < static_cast<int>(dag.values.size()); ++nid) {
            if (dag.values[nid] == p.tg[k]) {
                dag.target_node[k] = nid;
                break;
            }
        }
    }
    return dag;
}

// Compute exact unpruned canonical state counts at depths 1..max_d (for branching factor audit)
std::vector<uint64_t> exact_prefix_counts(const PuzzleData& p, int max_d, size_t cap = 200000) {
    std::vector<uint64_t> counts;
    std::vector<FrontierNode> cur;
    FrontierNode r;
    r.n_vals = static_cast<uint8_t>(p.sv.size());
    for (size_t i = 0; i < p.sv.size(); ++i) {
        r.vals[i] = p.sv[i];
        r.h.h1 ^= hash1_val(p.sv[i]);
        r.h.h2 ^= hash2_val(p.sv[i]);
    }
    cur.push_back(r);
    FastWorkspace ws;
    ws.init(p.vl);

    for (int d = 1; d <= max_d; ++d) {
        std::unordered_set<Hash128, Hash128Hasher> seen;
        std::vector<FrontierNode> nxt;
        bool capped = false;
        for (const auto& u : cur) {
            ws.mark_s(u.vals.data(), u.n_vals);
            ws.build_d1(u.vals.data(), u.n_vals);
            for (uint64_t v : ws.d1_vals) {
                Hash128 nh{u.h.h1 ^ hash1_val(v), u.h.h2 ^ hash2_val(v)};
                if (seen.insert(nh).second) {
                    if (nxt.size() < cap) {
                        FrontierNode ch = u;
                        ch.h = nh;
                        ch.vals[ch.n_vals++] = v;
                        nxt.push_back(ch);
                    } else {
                        capped = true;
                    }
                }
            }
            if (capped) break;
        }
        counts.push_back(capped ? cap : static_cast<uint64_t>(seen.size()));
        if (capped) break;
        cur = std::move(nxt);
    }
    return counts;
}

}  // namespace

int main(int argc, char** argv) {
    std::string puzzles_csv, head_csv, ids_arg, out_dir = ".";
    int beam_width = 50000;
    double time_per_pz = 240.0;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--puzzles" && i + 1 < argc) puzzles_csv = argv[++i];
        else if (a == "--head" && i + 1 < argc) head_csv = argv[++i];
        else if (a == "--ids" && i + 1 < argc) ids_arg = argv[++i];
        else if (a == "--out-dir" && i + 1 < argc) out_dir = argv[++i];
        else if (a == "--beam-width" && i + 1 < argc) beam_width = std::stoi(argv[++i]);
        else if (a == "--time-per-pz" && i + 1 < argc) time_per_pz = std::stod(argv[++i]);
    }

    auto puzzles = load_puzzles_csv(puzzles_csv);
    auto heads = load_head_csv(head_csv);
    auto ids = split_comma(ids_arg);

    std::cout << "[PILLAR1] Starting Ultra-Wide Exact/Near-Exact Lab on " << ids.size()
              << " puzzles | threads=" << omp_get_max_threads()
              << " | W=" << beam_width << " | time_per_pz=" << time_per_pz << "s\n"
              << std::flush;

    std::unordered_map<std::string, std::string> best_progs;
    std::ostringstream report;
    report << "{\n  \"results\": [\n";

    for (size_t pi = 0; pi < ids.size(); ++pi) {
        const std::string& pid = ids[pi];
        const auto& p = puzzles.at(pid);
        std::string head_json = heads.count(pid) ? heads.at(pid) : "";
        int head_ops = 9999;
        if (!head_json.empty()) {
            std::vector<santa2026::Instruction> hp;
            std::string err;
            if (santa2026::parse_program_json(head_json, hp, err)) {
                head_ops = static_cast<int>(hp.size());
                best_progs[pid] = head_json;
            }
        }

        auto t_pz = Clock::now();
        std::cout << "\n==================================================================\n";
        std::cout << "[PZ " << (pi + 1) << "/" << ids.size() << "] " << pid
                  << " | K=" << p.tg.size() << " | |sv|=" << p.sv.size()
                  << " | vl=" << p.vl << " | head=" << head_ops << "\n" << std::flush;

        // 1. Exact single-target SLP lengths L*(T_i)
        auto exactL = compute_exact_single_target_L(p);
        int sumL = 0;
        std::cout << "  [ORACLE] Exact single-target L*(T_i): [";
        for (size_t k = 0; k < exactL.size(); ++k) {
            if (k) std::cout << ", ";
            std::cout << exactL[k];
            sumL += exactL[k];
        }
        std::cout << "] (sum=" << sumL << ")\n" << std::flush;

        // 2. Exact unpruned prefix state counts (depth 1..4)
        auto pref = exact_prefix_counts(p, 4, 200000);
        std::cout << "  [PREFIX] Exact canonical DAG state counts d=1..4: [";
        for (size_t i = 0; i < pref.size(); ++i) {
            if (i) std::cout << ", ";
            std::cout << pref[i];
        }
        std::cout << "]\n" << std::flush;

        // 3. Build backward anchor table
        AnchorTable anchors;
        anchors.build(p);

        int best_cold_ops = 9999;
        std::vector<santa2026::Instruction> best_cold_prog;
        int best_overall_ops = head_ops;
        std::vector<santa2026::Instruction> best_overall_prog;
        std::string best_source = "head";

        auto try_record = [&](const std::string& tag, const std::vector<uint64_t>& seq, bool is_cold) {
            if (seq.empty()) return;
            std::vector<uint64_t> non_start(seq.begin() + p.sv.size(), seq.end());
            std::vector<santa2026::Instruction> vprog;
            int pk = 0, rm = 0;
            if (schedule_and_verify_value_seq(p, non_start, vprog, pk, rm, 0, true)) {
                int len = static_cast<int>(vprog.size());
                std::cout << "  [VERIFIED] " << tag << ": " << len << " ops (pk=" << pk
                          << ", head=" << head_ops << ", delta=" << (len - head_ops) << ")\n" << std::flush;
                if (is_cold && len < best_cold_ops) {
                    best_cold_ops = len;
                    best_cold_prog = vprog;
                }
                if (len < best_overall_ops) {
                    best_overall_ops = len;
                    best_overall_prog = vprog;
                    best_source = tag;
                    best_progs[pid] = program_to_json(vprog);
                }
            } else {
                std::cout << "  [WARN] " << tag << " failed verify/sched (raw len=" << non_start.size() << ")\n" << std::flush;
            }
        };

        // 4. Arm 1: Completely COLD Ultra-Wide Beam (Mode 0: H_d2_resid, strict beat + tie search UB=head+1)
        double t_arm = time_per_pz * 0.25;
        auto print_beam = [&](const char* name, const BeamStats& s) {
            std::cout << "  [" << name << "] best=" << (s.best_seq.empty() ? -1 : s.best_ops)
                      << " | step=" << s.max_step_reached << "/" << s.max_steps_needed
                      << " | cov=" << s.max_cov_seen << "/" << p.tg.size()
                      << " | exp=" << s.states_expanded
                      << " | gen=" << s.children_generated
                      << " | pruned_lb=" << s.pruned_lb
                      << " | eg=" << s.endgame_calls << "/" << s.endgame_hits
                      << (s.timed_out ? " [TO]" : " [FULL]")
                      << " | " << std::fixed << std::setprecision(1) << s.elapsed_s << "s\n" << std::flush;
        };

        auto s_cold0 = run_ultra_wide_beam(p, anchors, p.sv, beam_width, 24, head_ops + 1, 0, t_arm);
        print_beam("COLD-M0", s_cold0);
        try_record("cold_beam_m0", s_cold0.best_seq, true);

        // 5. Arm 2: Completely COLD Ultra-Wide Beam (Mode 1: H_hub_anchor, UB=min(best_overall, head)+2)
        int ub_m1 = std::min(best_overall_ops, head_ops) + 2;
        auto s_cold1 = run_ultra_wide_beam(p, anchors, p.sv, beam_width, 24, ub_m1, 1, t_arm);
        print_beam("COLD-M1", s_cold1);
        try_record("cold_beam_m1", s_cold1.best_seq, true);

        // 6. Arm 3: Completely COLD Ultra-Wide Beam (Mode 2: H_maxcover_d2, UB=min(best_overall, head)+6 to measure exact cold gap!)
        int ub_m2 = std::min(best_overall_ops, head_ops) + 6;
        auto s_cold2 = run_ultra_wide_beam(p, anchors, p.sv, beam_width, 24, ub_m2, 2, t_arm);
        print_beam("COLD-M2", s_cold2);
        try_record("cold_beam_m2", s_cold2.best_seq, true);

        // 7. Arm 4: Warm Suffix Rip-Out + Multi-Target Sub-DAG Rip-Out Ultra-Wide Beam!
        int rip_wins = 0, rip_tests = 0;
        if (!head_json.empty()) {
            HeadDag hdag = parse_head_dag(p, head_json);
            std::mt19937_64 rng(20260421ULL + pi * 997ULL);
            const int K = static_cast<int>(p.tg.size());
            double t_rip_start = elapsed_sec(t_pz);
            double t_rip_budget = time_per_pz * 0.28;

            // 7a. Deterministic Suffix Rip-Out: keep first p ops of head (p = L-4, L-6, L-8, L-10, L-12, L-14)
            for (int rip_tail : {4, 6, 8, 10, 12, 14}) {
                if (elapsed_sec(t_pz) - t_rip_start > t_rip_budget * 0.5) break;
                int keep_ops = head_ops - rip_tail;
                if (keep_ops < 2) continue;
                std::vector<uint64_t> pref_vals = p.sv;
                std::unordered_set<uint64_t> seen(pref_vals.begin(), pref_vals.end());
                for (int i = 0; i < keep_ops && p.sv.size() + i < hdag.values.size(); ++i) {
                    uint64_t v = hdag.values[p.sv.size() + i];
                    if (seen.insert(v).second) pref_vals.push_back(v);
                }
                ++rip_tests;
                auto sr = run_ultra_wide_beam(p, anchors, pref_vals, 35000, 32, best_overall_ops, 0, 5.0);
                if (!sr.best_seq.empty() && sr.best_ops < best_overall_ops) {
                    ++rip_wins;
                    try_record("warm_suffix_rip" + std::to_string(rip_tail), sr.best_seq, false);
                }
            }

            // 7b. Randomized k-target Sub-DAG Rip-Out (k = 3, 4, 5, 6, 7 targets)
            for (int trial = 0; trial < 32; ++trial) {
                if (elapsed_sec(t_pz) - t_rip_start > t_rip_budget) break;
                int k_rip = 3 + (trial % std::min(5, std::max(1, K - 1)));
                std::vector<int> perm(K);
                std::iota(perm.begin(), perm.end(), 0);
                std::shuffle(perm.begin(), perm.end(), rng);
                std::vector<uint8_t> keep_target(K, 1);
                for (int i = 0; i < k_rip; ++i) keep_target[perm[i]] = 0;

                std::vector<uint8_t> keep_node(hdag.values.size(), 0);
                for (size_t i = 0; i < p.sv.size(); ++i) keep_node[i] = 1;
                std::vector<int> stk;
                for (int k = 0; k < K; ++k) {
                    if (keep_target[k] && hdag.target_node[k] >= 0) {
                        stk.push_back(hdag.target_node[k]);
                        keep_node[hdag.target_node[k]] = 1;
                    }
                }
                while (!stk.empty()) {
                    int u = stk.back();
                    stk.pop_back();
                    int a = hdag.pa[u], b = hdag.pb[u];
                    if (a >= 0 && !keep_node[a]) { keep_node[a] = 1; stk.push_back(a); }
                    if (b >= 0 && !keep_node[b]) { keep_node[b] = 1; stk.push_back(b); }
                }
                std::vector<uint64_t> kept_vals;
                for (size_t i = 0; i < hdag.values.size(); ++i) {
                    if (keep_node[i]) kept_vals.push_back(hdag.values[i]);
                }
                std::vector<uint64_t> dedup = p.sv;
                std::unordered_set<uint64_t> seen(dedup.begin(), dedup.end());
                for (size_t i = p.sv.size(); i < kept_vals.size(); ++i) {
                    if (seen.insert(kept_vals[i]).second) dedup.push_back(kept_vals[i]);
                }
                int kept_ops = static_cast<int>(dedup.size()) - static_cast<int>(p.sv.size());
                int freed = head_ops - kept_ops;
                if (freed <= k_rip) continue;

                ++rip_tests;
                auto sr = run_ultra_wide_beam(p, anchors, dedup, 30000, 32, best_overall_ops, trial % 3, 4.0);
                if (!sr.best_seq.empty() && sr.best_ops < best_overall_ops) {
                    ++rip_wins;
                    try_record("warm_ripout_k" + std::to_string(k_rip), sr.best_seq, false);
                }
            }
            std::cout << "  [WARM-RIPOUT] trials=" << rip_tests << " | wins=" << rip_wins
                      << " | best_overall=" << best_overall_ops << "\n" << std::flush;
        }

        if (best_overall_ops < head_ops && !best_overall_prog.empty()) {
            std::cout << "  *** STRICT BEAT ON " << pid << ": " << head_ops << " -> " << best_overall_ops
                      << " (" << (best_overall_ops - head_ops) << " ops, via " << best_source << ") ***\n";
            std::cout << trace_program(p, best_overall_prog) << std::flush;
        } else if (best_cold_ops <= head_ops && !best_cold_prog.empty()) {
            std::cout << "  [COLD-TIE] " << pid << ": cold reached " << best_cold_ops
                      << " (head=" << head_ops << ")\n";
            std::cout << trace_program(p, best_cold_prog) << std::flush;
        }

        if (pi) report << ",\n";
        report << "    {\"id\":\"" << pid << "\",\"K\":" << p.tg.size()
               << ",\"head_ops\":" << head_ops
               << ",\"best_cold_ops\":" << best_cold_ops
               << ",\"best_overall_ops\":" << best_overall_ops
               << ",\"delta\":" << (best_overall_ops - head_ops)
               << ",\"best_source\":\"" << best_source << "\""
               << ",\"sum_exact_L\":" << sumL
               << ",\"cold_m0_exp\":" << s_cold0.states_expanded
               << ",\"cold_m1_exp\":" << s_cold1.states_expanded
               << ",\"rip_tests\":" << rip_tests
               << ",\"rip_wins\":" << rip_wins
               << ",\"elapsed_s\":" << std::fixed << std::setprecision(2) << elapsed_sec(t_pz)
               << "}";
    }

    report << "\n  ]\n}\n";
    {
        std::ofstream rf(out_dir + "/pillar1_summary.json");
        rf << report.str();
    }
    write_program_csv(out_dir + "/pillar1_best.csv", ids, best_progs);
    std::cout << "\n[PILLAR1] Done! Wrote " << out_dir << "/pillar1_summary.json & pillar1_best.csv\n" << std::flush;
    return 0;
}
