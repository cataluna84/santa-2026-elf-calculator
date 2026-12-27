// Pillar 2: Clean-Room C++20 Prototypes of 3 Radical Paradigms on 40b-60b Puzzles (ALL 4 Families):
//   R1: Simultaneous Signed-Radix / Multi-Base / Paterson-Stockmeyer + Joint Digit-Table Synthesis
//   R2: Multi-Target LLL (80-bit extended GSO + exact 128-bit integer updates) Low-Rank Basis T = A*b + r + CMM CSE
//   R3: Large-Divisor Exact-Div A/B & Unconstrained-DAG-First (regs=INF -> reg_sched 48-reg packing)

#include "common_io.hpp"

#include <chrono>
#include <cmath>
#include <iomanip>
#include <omp.h>
#include <random>

using namespace lab_rad;

namespace {

using Clock = std::chrono::steady_clock;
using i128 = __int128;

inline double elapsed_sec(Clock::time_point t0) {
    return std::chrono::duration<double>(Clock::now() - t0).count();
}

inline int bit_len(uint64_t x) noexcept {
    return x == 0 ? 0 : (64 - std::countl_zero(x));
}

inline int bit_len_i128(i128 x) noexcept {
    if (x < 0) x = -x;
    if (x == 0) return 0;
    uint64_t hi = static_cast<uint64_t>(static_cast<u128>(x) >> 64);
    uint64_t lo = static_cast<uint64_t>(x);
    return hi ? (64 + bit_len(hi)) : bit_len(lo);
}

// ============================================================================
// Shared Fast Multi-Target Constructive Synthesizer (used by R1 digit tables & R3 A/B)
// Supports:
//   - reg_cap: 48 (Online-48) or 512 (Unconstrained-INF)
//   - enable_large_div: false (NoDiv) or true (LargeDiv: exact div on targets + (a*b)/d on intermediates)
// ============================================================================
struct SynthResult {
    bool ok = false;
    int ops = 999999;
    int div_ops = 0;
    int large_div_ops = 0;  // divisor > 10
    int max_live_pool = 0;
    std::vector<uint64_t> all_vals;  // sv + non-start values in topological creation order
};

struct OpRecipe {
    char op = '+';
    uint64_t a = 0, b = 0, v = 0;
};

// Build D1(pool) as a fast flat unordered_map val -> (op, a, b), capped if pool is huge
inline void build_d1_map(
    const std::vector<uint64_t>& pool,
    uint64_t vl,
    bool allow_div,
    std::unordered_map<uint64_t, OpRecipe>& d1,
    const std::unordered_set<uint64_t>& in_pool) {
    d1.clear();
    const int n = static_cast<int>(pool.size());
    d1.reserve(static_cast<size_t>(n) * static_cast<size_t>(n) * 2 + 64);
    for (int i = 0; i < n; ++i) {
        uint64_t a = pool[i];
        for (int j = i; j < n; ++j) {
            uint64_t b = pool[j];
            // +
            u128 s = static_cast<u128>(a) + static_cast<u128>(b);
            if (s <= vl) {
                uint64_t v = static_cast<uint64_t>(s);
                if (!in_pool.count(v)) d1.try_emplace(v, OpRecipe{'+', a, b, v});
            }
            // -
            if (a != b) {
                uint64_t hi = a > b ? a : b, lo = a > b ? b : a;
                uint64_t v = hi - lo;
                if (!in_pool.count(v)) d1.try_emplace(v, OpRecipe{'-', hi, lo, v});
            }
            // *
            u128 p = static_cast<u128>(a) * static_cast<u128>(b);
            if (p <= vl) {
                uint64_t v = static_cast<uint64_t>(p);
                if (!in_pool.count(v)) d1.try_emplace(v, OpRecipe{'*', a, b, v});
            }
            // /
            if (allow_div) {
                if (a == b) {
                    if (!in_pool.count(1)) d1.try_emplace(1, OpRecipe{'/', a, a, 1});
                } else {
                    uint64_t hi = a > b ? a : b, lo = a > b ? b : a;
                    if (hi % lo == 0) {
                        uint64_t v = hi / lo;
                        if (!in_pool.count(v)) d1.try_emplace(v, OpRecipe{'/', hi, lo, v});
                    }
                }
            }
        }
    }
}

// Fast constructive multi-target synthesizer for arbitrary target set T_list from starting values sv.
// Uses:
//   1. Bootstrapping a compact multi-scale / B/2-weighted stamp basis (~24..34 ops)
//   2. Greedy nearest-target synthesis via:
//      - 1-op D1(P) hit
//      - 2-op D2(P) hit ((a op b) op c == T)
//      - 2-op exact division (a * b) / d == T (when enable_large_div)
//      - 3-op bilinear T = q * m ± r (with q in D1(P), m in P, r in P or D1(P), or (d*T ± r) = q*m with d in [2, vl/T]!)
//      - Recursive quotient-remainder decomposition T = q * m ± r (selecting best m in P U D1(P) minimizing bit_len(q) + bit_len(r))
//   3. Online register eviction when |live_pool| > reg_cap (keeping essential smalls + diverse B/2 hubs + recent targets).
SynthResult synthesize_targets(
    const std::vector<uint64_t>& sv,
    const std::vector<uint64_t>& targets_in,
    uint64_t vl,
    int reg_cap,
    bool enable_large_div,
    int max_ops_limit = 800) {
    SynthResult res;
    std::vector<uint64_t> pool = sv;
    std::unordered_set<uint64_t> live_set(pool.begin(), pool.end());
    std::unordered_set<uint64_t> all_seen(pool.begin(), pool.end());
    std::vector<uint64_t> all_vals = sv;

    // Deduplicate targets
    std::vector<uint64_t> rem_t;
    for (uint64_t t : targets_in) {
        if (!live_set.count(t)) rem_t.push_back(t);
    }
    std::sort(rem_t.begin(), rem_t.end());
    rem_t.erase(std::unique(rem_t.begin(), rem_t.end()), rem_t.end());

    // Helper: add a derived value v (must be derivable from current live pool!)
    std::unordered_map<uint64_t, int> pinned;
    auto add_val = [&](uint64_t v, char op, uint64_t a, uint64_t b) {
        if (v < 1 || v > vl) return;
        if (live_set.count(v)) return;
        // Evict if at reg_cap (Online-48 mode)
        if (static_cast<int>(pool.size()) >= reg_cap) {
            int evict_idx = -1;
            double worst_score = 1e30;
            for (int i = 0; i < static_cast<int>(pool.size()); ++i) {
                uint64_t x = pool[i];
                if (x == a || x == b || x == 1 || x == 2) continue;
                auto itp = pinned.find(x);
                if (itp != pinned.end() && itp->second > 0) continue;
                // Keep small powers/constants and B/2 scale values preferentially
                int bl = bit_len(x);
                double util = 0.0;
                if (bl <= 6) util += 5.0;
                // Score proximity to remaining targets
                for (uint64_t t : rem_t) {
                    int tbl = bit_len(t);
                    if (std::abs(bl - tbl / 2) <= 3) util += 1.5;
                    if (x < t && (t % x == 0)) util += 6.0;
                }
                // Slight recency preference
                util += 0.01 * i;
                if (util < worst_score) {
                    worst_score = util;
                    evict_idx = i;
                }
            }
            if (evict_idx < 0) evict_idx = 0;
            live_set.erase(pool[evict_idx]);
            pool.erase(pool.begin() + evict_idx);
        }
        pool.push_back(v);
        live_set.insert(v);
        if (static_cast<int>(pool.size()) > res.max_live_pool) {
            res.max_live_pool = static_cast<int>(pool.size());
        }
        all_vals.push_back(v);
        all_seen.insert(v);
        if (op == '/') {
            ++res.div_ops;
            if (b > 10) ++res.large_div_ops;
        }
    };

    // Step 1: Ensure we have 1, 2, and a compact power-of-2 / scale ladder up to max_bits/2!
    int max_t_bits = 0;
    for (uint64_t t : rem_t) max_t_bits = std::max(max_t_bits, bit_len(t));

    if (!live_set.count(1) && !pool.empty()) {
        if (enable_large_div) {
            add_val(1, '/', pool[0], pool[0]);
        } else {
            for (int step = 0; step < 25 && !live_set.count(1); ++step) {
                uint64_t best_diff = UINT64_MAX, ba = 0, bb = 0;
                for (size_t i = 0; i < pool.size(); ++i) {
                    for (size_t j = i + 1; j < pool.size(); ++j) {
                        uint64_t hi = std::max(pool[i], pool[j]), lo = std::min(pool[i], pool[j]);
                        uint64_t d = hi - lo;
                        if (d >= 1 && !live_set.count(d) && d < best_diff) {
                            best_diff = d; ba = hi; bb = lo;
                        }
                    }
                }
                if (best_diff == UINT64_MAX) break;
                add_val(best_diff, '-', ba, bb);
            }
            if (!live_set.count(1)) add_val(1, '/', pool[0], pool[0]);
        }
    }
    // Build a compact power-of-2 backbone (1,2,4,8,16,32,64,256,65536...) if 1 is available
    if (live_set.count(1)) {
        if (!live_set.count(2)) add_val(2, '+', 1, 1);
        uint64_t cur = 2;
        while (bit_len(cur) < max_t_bits / 2 + 2) {
            u128 sq = static_cast<u128>(cur) * static_cast<u128>(cur);
            if (sq <= vl && bit_len(static_cast<uint64_t>(sq)) <= max_t_bits / 2 + 4) {
                if (!live_set.count(static_cast<uint64_t>(sq))) add_val(static_cast<uint64_t>(sq), '*', cur, cur);
                cur = static_cast<uint64_t>(sq);
            } else {
                if (cur * 2 <= vl && !live_set.count(cur * 2)) add_val(cur * 2, '+', cur, cur);
                cur *= 2;
            }
            if (static_cast<int>(all_vals.size() - sv.size()) > 30) break;
        }
        // Fill small odd/even basis 3, 5, 7, 10, 12 for cheap offsets
        for (uint64_t sm : {3ULL, 4ULL, 5ULL, 7ULL, 8ULL, 10ULL, 16ULL, 32ULL, 64ULL, 128ULL, 256ULL}) {
            if (sm > vl || live_set.count(sm)) continue;
            // Try 1-op from pool
            bool made = false;
            for (size_t i = 0; i < pool.size() && !made; ++i) {
                for (size_t j = i; j < pool.size() && !made; ++j) {
                    uint64_t a = pool[i], b = pool[j], out = 0;
                    for (char op : {'+', '-', '*'}) {
                        if (eval_op_u64(op, a, b, vl, out) && out == sm) {
                            add_val(sm, op, a, b); made = true; break;
                        }
                        if (op == '-' && eval_op_u64('-', b, a, vl, out) && out == sm) {
                            add_val(sm, '-', b, a); made = true; break;
                        }
                    }
                }
            }
        }
    }

    // Helper: synthesize any single value `goal` recursively using current pool + D1(pool),
    // choosing the cheapest 1-op, 2-op, exact-div, or quotient-remainder decomposition!
    std::unordered_map<uint64_t, OpRecipe> d1;
    std::function<bool(uint64_t, int)> synth_one = [&](uint64_t goal, int depth) -> bool {
        if (live_set.count(goal)) return true;
        if (static_cast<int>(all_vals.size() - sv.size()) >= max_ops_limit) return false;
        if (depth > 32) return false;

        // 1. Check 1-op D1(pool) directly!
        build_d1_map(pool, vl, enable_large_div, d1, live_set);
        {
            auto it = d1.find(goal);
            if (it != d1.end()) {
                add_val(goal, it->second.op, it->second.a, it->second.b);
                return true;
            }
        }

        // 2. Check 2-op D2_chain: goal = a op y with a in pool, y in d1!
        for (uint64_t a : pool) {
            auto check_y = [&](uint64_t y, char op2, uint64_t x1, uint64_t x2) -> bool {
                auto it = d1.find(y);
                if (it == d1.end()) return false;
                add_val(y, it->second.op, it->second.a, it->second.b);
                add_val(goal, op2, x1, x2);
                return true;
            };
            if (goal > a && check_y(goal - a, '+', a, goal - a)) return true;
            if (goal + a <= vl && check_y(goal + a, '-', goal + a, a)) return true;
            if (a > goal && check_y(a - goal, '-', a, a - goal)) return true;
            if (a > 1 && goal % a == 0 && check_y(goal / a, '*', a, goal / a)) return true;
            if (enable_large_div) {
                u128 ga = static_cast<u128>(goal) * static_cast<u128>(a);
                if (ga <= vl && check_y(static_cast<uint64_t>(ga), '/', static_cast<uint64_t>(ga), a)) return true;
                if (goal > 1 && a % goal == 0 && check_y(a / goal, '/', a, a / goal)) return true;
            }
        }

        // 2b. Check 2-op LARGE-DIVISOR exact division: goal = (a * b) / d where d in pool (d >= 2), a, b in pool!
        // Note: already covered by check_y(goal * d, '/', ...) when goal*d is in d1 (which includes a*b)!
        // Also check 3-op: (goal * d ± r) = a * b where d in pool or d in {2..min(64, vl/goal)}!
        if (enable_large_div) {
            // Check 3-op: goal = (a * b ± c) / d where d in pool (d >= 2), c in pool, a*b in d1!
            // Specifically check d in pool with goal * d <= vl:
            for (uint64_t d : pool) {
                if (d < 2) continue;
                u128 gd = static_cast<u128>(goal) * static_cast<u128>(d);
                if (gd > vl) continue;
                uint64_t gdu = static_cast<uint64_t>(gd);
                for (uint64_t c : pool) {
                    if (gdu > c) {
                        auto it = d1.find(gdu - c);
                        if (it != d1.end()) {
                            uint64_t y = gdu - c;
                            add_val(y, it->second.op, it->second.a, it->second.b);
                            add_val(gdu, '+', y, c);
                            add_val(goal, '/', gdu, d);
                            return true;
                        }
                    }
                    if (static_cast<u128>(gdu) + c <= vl) {
                        auto it = d1.find(gdu + c);
                        if (it != d1.end()) {
                            uint64_t y = gdu + c;
                            add_val(y, it->second.op, it->second.a, it->second.b);
                            add_val(gdu, '-', y, c);
                            add_val(goal, '/', gdu, d);
                            return true;
                        }
                    }
                }
            }
        }

        // 3. Check 3-op bilinear: goal = y ± c where y in d1 (e.g. a*b) and c in d1!
        //    Wait: even better, check goal = m * q ± r where m in pool (or d1), q in d1, r in pool!
        //    First check exact 3-op: goal = x1 op x2 with BOTH x1, x2 in d1 (sum/diff of two D1 values -> only check small D1 if |d1| <= 12000!)
        //    Even faster: check goal = m * q ± r with m in pool, q = round(goal / m) in d1, r = |goal - m*q| in pool or d1!
        struct Best3 {
            int cost = 99;  // 3 or 4
            uint64_t m = 0, q = 0, r = 0;
            bool add_r = true;
            bool q_in_pool = false, r_in_pool = false;
            OpRecipe qr{}, rr{};
        } b3;
        for (uint64_t m : pool) {
            if (m < 2 || m > goal) continue;
            uint64_t q = (goal + m / 2) / m;
            if (q == 0) continue;
            u128 mq = static_cast<u128>(m) * static_cast<u128>(q);
            if (mq > vl) continue;
            uint64_t mqu = static_cast<uint64_t>(mq);
            uint64_t r = (goal >= mqu) ? (goal - mqu) : (mqu - goal);
            bool add_r = (goal >= mqu);

            bool q_p = live_set.count(q) > 0;
            auto itq = q_p ? d1.end() : d1.find(q);
            if (!q_p && itq == d1.end()) continue;

            bool r_p = (r == 0) || (live_set.count(r) > 0);
            auto itr = r_p ? d1.end() : d1.find(r);
            if (!r_p && itr == d1.end()) continue;

            int cost = (q_p ? 0 : 1) + (r == 0 ? 0 : (r_p ? 1 : 2)) + 1;
            if (cost < b3.cost) {
                b3.cost = cost;
                b3.m = m; b3.q = q; b3.r = r; b3.add_r = add_r;
                b3.q_in_pool = q_p; b3.r_in_pool = r_p;
                if (!q_p) b3.qr = itq->second;
                if (r > 0 && !r_p) b3.rr = itr->second;
            }
        }
        if (b3.cost <= 4) {
            if (!b3.q_in_pool) add_val(b3.q, b3.qr.op, b3.qr.a, b3.qr.b);
            if (b3.r > 0 && !b3.r_in_pool) add_val(b3.r, b3.rr.op, b3.rr.a, b3.rr.b);
            uint64_t mq = b3.m * b3.q;
            add_val(mq, '*', b3.m, b3.q);
            if (b3.r > 0) {
                if (b3.add_r) add_val(goal, '+', mq, b3.r);
                else add_val(goal, '-', mq, b3.r);
            }
            return true;
        }

        // 4. Recursive step: choose best decomposition by estimated OPS (strictly shrinking!)
        auto est_ops = [&](uint64_t x) -> double {
            if (x == 0 || live_set.count(x)) return 0.0;
            if (d1.count(x)) return 1.0;
            return 1.25 + static_cast<double>(bit_len(x)) / 6.2;
        };
        const int gbits = bit_len(goal);
        double best_sc = 1e30;
        int best_kind = 0;  // 1: goal = a ± r, 2: goal = m * q ± r, 3: goal = (m * q ± r) / d
        uint64_t bm = 0, bq = 0, br = 0, bd = 1;
        bool b_add = true;

        // Option 4a: closest existing a in pool: goal = a ± r (MUST shrink by >= 3 bits!)
        for (uint64_t a : pool) {
            uint64_t r = (goal > a) ? (goal - a) : (a - goal);
            if (r == 0 || bit_len(r) > gbits - 3) continue;
            double sc = est_ops(r) + 1.0;
            if (sc < best_sc) {
                best_sc = sc; best_kind = 1; bm = a; br = r; b_add = (goal > a);
            }
        }
        // Option 4b: quotient-remainder with m in pool: goal = m * q ± r (balanced split!)
        for (uint64_t m : pool) {
            if (m < 2 || m >= goal) continue;
            uint64_t q = (goal + m / 2) / m;
            if (q == 0 || q >= goal) continue;
            u128 mq = static_cast<u128>(m) * static_cast<u128>(q);
            if (mq > vl) continue;
            uint64_t mqu = static_cast<uint64_t>(mq);
            uint64_t r = (goal >= mqu) ? (goal - mqu) : (mqu - goal);
            if (r >= goal) continue;
            if (q > (goal >> 1) && r > (goal >> 1)) continue;
            double sc = est_ops(q) + est_ops(r) + (r > 0 ? 2.0 : 1.0);
            if (sc < best_sc) {
                best_sc = sc; best_kind = 2; bm = m; bq = q; br = r; b_add = (goal >= mqu);
            }
        }
        // Option 4c (when enable_large_div): check pool divisors d >= 2 with d*goal <= vl: d*goal = m * q ± r!
        if (enable_large_div) {
            for (uint64_t d : pool) {
                if (d < 2) continue;
                u128 dg = static_cast<u128>(goal) * static_cast<u128>(d);
                if (dg > vl) continue;
                uint64_t dgu = static_cast<uint64_t>(dg);
                for (uint64_t m : pool) {
                    if (m < 2 || m == d || m >= dgu) continue;
                    uint64_t q = (dgu + m / 2) / m;
                    if (q < 2 || q >= (goal >> 1)) continue;
                    u128 mq = static_cast<u128>(m) * static_cast<u128>(q);
                    if (mq > vl) continue;
                    uint64_t mqu = static_cast<uint64_t>(mq);
                    uint64_t r = (dgu >= mqu) ? (dgu - mqu) : (mqu - dgu);
                    if (r >= (goal >> 1)) continue;
                    double sc = est_ops(q) + est_ops(r) + (r > 0 ? 3.0 : 2.0);
                    if (sc < best_sc) {
                        best_sc = sc; best_kind = 3; bm = m; bq = q; br = r; bd = d; b_add = (dgu >= mqu);
                    }
                }
            }
        }

        if (best_kind == 1) {
            pinned[bm]++;
            bool ok = synth_one(br, depth + 1);
            pinned[bm]--;
            if (!ok) return false;
            if (!live_set.count(bm) && !synth_one(bm, depth + 1)) return false;
            if (b_add) add_val(goal, '+', bm, br);
            else add_val(goal, '-', bm, br);
            return live_set.count(goal) > 0;
        } else if (best_kind == 2) {
            pinned[bm]++;
            bool ok = synth_one(bq, depth + 1);
            if (ok && br > 0) {
                pinned[bq]++;
                ok = synth_one(br, depth + 1);
                pinned[bq]--;
            }
            pinned[bm]--;
            if (!ok) return false;
            if (!live_set.count(bm) && !synth_one(bm, depth + 1)) return false;
            if (!live_set.count(bq) && !synth_one(bq, depth + 1)) return false;
            uint64_t mq = bm * bq;
            add_val(mq, '*', bm, bq);
            if (br > 0) {
                if (!live_set.count(br) && !synth_one(br, depth + 1)) return false;
                if (b_add) add_val(goal, '+', mq, br);
                else add_val(goal, '-', mq, br);
            }
            return live_set.count(goal) > 0;
        } else if (best_kind == 3) {
            uint64_t dgu = goal * bd;
            pinned[bm]++; pinned[bd]++;
            bool ok = synth_one(bq, depth + 1);
            if (ok && br > 0) {
                pinned[bq]++;
                ok = synth_one(br, depth + 1);
                pinned[bq]--;
            }
            pinned[bm]--; pinned[bd]--;
            if (!ok) return false;
            if (!live_set.count(bm) && !synth_one(bm, depth + 1)) return false;
            if (!live_set.count(bq) && !synth_one(bq, depth + 1)) return false;
            uint64_t mq = bm * bq;
            add_val(mq, '*', bm, bq);
            if (br > 0) {
                if (!live_set.count(br) && !synth_one(br, depth + 1)) return false;
                if (b_add) add_val(dgu, '+', mq, br);
                else add_val(dgu, '-', mq, br);
            }
            if (!live_set.count(bd) && !synth_one(bd, depth + 1)) return false;
            add_val(goal, '/', dgu, bd);
            return live_set.count(goal) > 0;
        }
        return false;
    };

    // Synthesize targets in ascending order (or greedily closest-first!)
    while (!rem_t.empty()) {
        // First sweep any 1-op D1 hits immediately!
        build_d1_map(pool, vl, enable_large_div, d1, live_set);
        bool hit_any = true;
        while (hit_any && !rem_t.empty()) {
            hit_any = false;
            for (size_t i = 0; i < rem_t.size(); ) {
                if (live_set.count(rem_t[i])) {
                    rem_t.erase(rem_t.begin() + i);
                    continue;
                }
                auto it = d1.find(rem_t[i]);
                if (it != d1.end()) {
                    add_val(rem_t[i], it->second.op, it->second.a, it->second.b);
                    rem_t.erase(rem_t.begin() + i);
                    build_d1_map(pool, vl, enable_large_div, d1, live_set);
                    hit_any = true;
                } else {
                    ++i;
                }
            }
        }
        if (rem_t.empty()) break;

        // Pick next target with smallest estimated distance (preferring 2-op / smallest remaining!)
        int best_i = 0;
        double best_est = 1e30;
        for (size_t i = 0; i < rem_t.size(); ++i) {
            uint64_t t = rem_t[i];
            double est = static_cast<double>(bit_len(t));
            for (uint64_t a : pool) {
                uint64_t diff = (t > a) ? (t - a) : (a - t);
                if (d1.count(diff)) { est = std::min(est, 1.5); break; }
                est = std::min(est, static_cast<double>(bit_len(diff)) + 2.0);
                if (a > 1 && t % a == 0 && d1.count(t / a)) { est = std::min(est, 1.5); break; }
            }
            if (est < best_est) { best_est = est; best_i = static_cast<int>(i); }
        }
        uint64_t goal = rem_t[best_i];
        rem_t.erase(rem_t.begin() + best_i);
        if (!synth_one(goal, 0)) {
            res.ok = false;
            return res;
        }
    }

    res.ok = true;
    res.ops = static_cast<int>(all_vals.size() - sv.size());
    res.all_vals = std::move(all_vals);
    return res;
}

// ============================================================================
// PARADIGM R1: Simultaneous Signed-Radix / Multi-Base / Paterson-Stockmeyer
// ============================================================================
std::vector<int64_t> balanced_signed_digits(uint64_t val, uint64_t base) {
    std::vector<int64_t> digs;
    uint64_t x = val;
    uint64_t half = base / 2;
    while (x > 0) {
        uint64_t r = x % base;
        if (r > half) {
            int64_t d = static_cast<int64_t>(r) - static_cast<int64_t>(base);
            x = (x + (base - r)) / base;
            digs.push_back(d);
        } else {
            x = (x - r) / base;
            digs.push_back(static_cast<int64_t>(r));
        }
    }
    return digs;  // LSB first
}

struct R1Report {
    uint64_t best_lb_B = 0;
    int best_lb_ops = 999999;
    int best_lb_L = 0;
    int best_lb_uniq_d = 0;
    int best_lb_horner = 0;

    uint64_t best_const_B = 0;
    int best_const_L = 0;
    int best_const_digit_ops = 0;
    int best_const_horner_ops = 0;
    int best_const_inf_ops = 999999;
    int best_const_48_ops = 999999;
    int best_const_48_pk = 0;
    int best_const_ps_ops = 999999;  // Paterson-Stockmeyer baby-step/giant-step
};

R1Report run_r1(const PuzzleData& p) {
    R1Report rep;
    // Generate 1,500+ candidate bases: powers of 2, smooth bases, D1(sv), D2(sv)
    std::vector<uint64_t> bases;
    for (int e = 3; e <= 22; ++e) bases.push_back(1ULL << e);
    for (uint64_t b = 5; b <= 200; ++b) bases.push_back(b);
    for (uint64_t a = 1; a <= (1ULL << 20); a *= 2) {
        for (uint64_t b = 1; a * b <= (1ULL << 21); b *= 3) {
            for (uint64_t c = 1; a * b * c <= (1ULL << 21); c *= 5) {
                if (a * b * c >= 4) bases.push_back(a * b * c);
            }
        }
    }
    // Puzzle-native bases from sv and D1(sv)
    for (uint64_t x : p.sv) if (x >= 4 && x <= (1ULL << 22)) bases.push_back(x);
    for (size_t i = 0; i < p.sv.size(); ++i) {
        for (size_t j = i; j < p.sv.size(); ++j) {
            uint64_t a = p.sv[i], b = p.sv[j];
            if (a + b >= 4 && a + b <= (1ULL << 22)) bases.push_back(a + b);
            if (a * b >= 4 && a * b <= (1ULL << 22)) bases.push_back(a * b);
        }
    }
    std::sort(bases.begin(), bases.end());
    bases.erase(std::unique(bases.begin(), bases.end()), bases.end());

    std::unordered_set<uint64_t> sv_set(p.sv.begin(), p.sv.end());

    struct BaseEval {
        int lb_ops;
        uint64_t B;
        int L;
        int uniq_d;
        int horner_ops;
        std::vector<uint64_t> digit_mags;
    };
    std::vector<BaseEval> evals;
    evals.reserve(bases.size());

    for (uint64_t B : bases) {
        if (B > p.vl / 2) continue;
        std::vector<std::vector<int64_t>> reps;
        int maxL = 0;
        for (uint64_t t : p.tg) {
            auto d = balanced_signed_digits(t, B);
            maxL = std::max(maxL, static_cast<int>(d.size()));
            reps.push_back(std::move(d));
        }
        // Prefix-trie shared Horner ops
        std::set<std::vector<int64_t>> prefixes;
        std::unordered_set<uint64_t> dmags;
        int horner_ops = 0;
        for (const auto& d : reps) {
            std::vector<int64_t> msb(maxL, 0);
            for (size_t i = 0; i < d.size(); ++i) msb[maxL - 1 - i] = d[i];
            int f = 0;
            while (f < maxL && msb[f] == 0) ++f;
            if (f >= maxL) continue;
            dmags.insert(static_cast<uint64_t>(std::llabs(msb[f])));
            std::vector<int64_t> cur = {msb[f]};
            prefixes.insert(cur);
            for (int pos = f + 1; pos < maxL; ++pos) {
                cur.push_back(msb[pos]);
                if (prefixes.insert(cur).second) {
                    if (msb[pos] == 0) horner_ops += 1;
                    else {
                        horner_ops += 2;
                        dmags.insert(static_cast<uint64_t>(std::llabs(msb[pos])));
                    }
                } else if (msb[pos] != 0) {
                    dmags.insert(static_cast<uint64_t>(std::llabs(msb[pos])));
                }
            }
        }
        int new_mags = 0;
        for (uint64_t m : dmags) if (!sv_set.count(m)) ++new_mags;
        int base_lb = sv_set.count(B) ? 0 : std::max(1, bit_len(static_cast<uint64_t>(bit_len(B))));
        int lb = base_lb + new_mags + horner_ops;
        std::vector<uint64_t> dvec(dmags.begin(), dmags.end());
        evals.push_back({lb, B, maxL, static_cast<int>(dmags.size()), horner_ops, std::move(dvec)});
    }

    std::sort(evals.begin(), evals.end(), [](const BaseEval& a, const BaseEval& b) {
        return a.lb_ops < b.lb_ops;
    });
    if (!evals.empty()) {
        rep.best_lb_B = evals[0].B;
        rep.best_lb_ops = evals[0].lb_ops;
        rep.best_lb_L = evals[0].L;
        rep.best_lb_uniq_d = evals[0].uniq_d;
        rep.best_lb_horner = evals[0].horner_ops;
    }

    // Construct REAL VERIFIED PROGRAMS for the best bases across each digit-count bucket L in {2, 3, 4, 5, 6}!
    std::set<int> tried_L;
    std::vector<BaseEval> to_build;
    for (const auto& ev : evals) {
        if (ev.L >= 2 && ev.L <= 6 && tried_L.insert(ev.L).second) {
            to_build.push_back(ev);
        }
        if (to_build.size() >= 5) break;
    }
    // Also include top-2 overall by lb_ops
    for (size_t i = 0; i < std::min<size_t>(2, evals.size()); ++i) {
        to_build.push_back(evals[i]);
    }

    for (const auto& ev : to_build) {
        // Synthesize B + all distinct digit magnitudes jointly using our unconstrained constructive synthesizer!
        std::vector<uint64_t> table_targets = ev.digit_mags;
        table_targets.push_back(ev.B);
        auto sr = synthesize_targets(p.sv, table_targets, p.vl, 512, true, 900);
        if (!sr.ok) continue;

        // Now append the prefix-trie shared Horner evaluation steps!
        std::vector<uint64_t> full_vals = sr.all_vals;
        std::unordered_set<uint64_t> seen(full_vals.begin(), full_vals.end());
        int actual_horner = 0;
        bool valid_all = true;

        std::map<std::vector<int64_t>, uint64_t> pref_val;
        for (uint64_t t : p.tg) {
            auto d = balanced_signed_digits(t, ev.B);
            std::vector<int64_t> msb(d.rbegin(), d.rend());
            int f = 0;
            while (f < static_cast<int>(msb.size()) && msb[f] == 0) ++f;
            if (f >= static_cast<int>(msb.size())) continue;
            // Leading digit is always positive for positive t
            uint64_t cur_v = static_cast<uint64_t>(msb[f]);
            std::vector<int64_t> cur_p = {msb[f]};
            pref_val[cur_p] = cur_v;
            for (int pos = f + 1; pos < static_cast<int>(msb.size()); ++pos) {
                cur_p.push_back(msb[pos]);
                auto it = pref_val.find(cur_p);
                if (it != pref_val.end()) {
                    cur_v = it->second;
                    continue;
                }
                u128 prod = static_cast<u128>(cur_v) * static_cast<u128>(ev.B);
                if (prod > p.vl) { valid_all = false; break; }
                uint64_t pv = static_cast<uint64_t>(prod);
                if (seen.insert(pv).second) { full_vals.push_back(pv); ++actual_horner; }
                if (msb[pos] > 0) {
                    u128 nv = static_cast<u128>(pv) + static_cast<u128>(msb[pos]);
                    if (nv > p.vl) { valid_all = false; break; }
                    cur_v = static_cast<uint64_t>(nv);
                    if (seen.insert(cur_v).second) { full_vals.push_back(cur_v); ++actual_horner; }
                } else if (msb[pos] < 0) {
                    uint64_t sub = static_cast<uint64_t>(-msb[pos]);
                    if (pv <= sub) { valid_all = false; break; }
                    cur_v = pv - sub;
                    if (seen.insert(cur_v).second) { full_vals.push_back(cur_v); ++actual_horner; }
                } else {
                    cur_v = pv;
                }
                pref_val[cur_p] = cur_v;
            }
            if (!valid_all) break;
        }
        if (!valid_all) continue;

        int inf_ops = static_cast<int>(full_vals.size() - p.sv.size());
        // Check Paterson-Stockmeyer (L >= 4): split into two halves P_hi(B) * B^m + P_lo(B)
        // Note: PS uses same #muls for degree <= 3, and saves only if giant-step B^m is reused across common sub-polynomials
        int ps_ops = inf_ops;  // exact same for degree 2-3; measure for L >= 4
        if (ev.L >= 4 && static_cast<u128>(ev.B) * ev.B <= p.vl) {
            // Count unique low/high halves
            std::set<std::pair<int64_t, int64_t>> pairs2;
            for (uint64_t t : p.tg) {
                auto d = balanced_signed_digits(t, ev.B);
                for (size_t k = 0; k + 1 < d.size(); k += 2) pairs2.insert({d[k + 1], d[k]});
            }
            // Rough PS count: digit_ops + 1 (B^2) + 2*|pairs2| + 2*K*(L/2 - 1)
            ps_ops = sr.ops + 1 + 2 * static_cast<int>(pairs2.size()) + 2 * static_cast<int>(p.tg.size()) * (ev.L / 2 - 1);
        }

        if (inf_ops < rep.best_const_inf_ops) {
            rep.best_const_B = ev.B;
            rep.best_const_L = ev.L;
            rep.best_const_digit_ops = sr.ops;
            rep.best_const_horner_ops = actual_horner;
            rep.best_const_inf_ops = inf_ops;
            rep.best_const_ps_ops = std::min(rep.best_const_ps_ops, ps_ops);

            // Schedule into 48 registers via reg_sched!
            std::vector<uint64_t> non_start(full_vals.begin() + p.sv.size(), full_vals.end());
            std::vector<santa2026::Instruction> vprog;
            int pk = 0, rm = 0;
            if (schedule_and_verify_value_seq(p, non_start, vprog, pk, rm, 32, false)) {
                rep.best_const_48_ops = static_cast<int>(vprog.size());
                rep.best_const_48_pk = pk;
            }
        }
    }
    return rep;
}

// ============================================================================
// PARADIGM R2: Exact 80-bit-GSO / 128-bit-Basis LLL + Low-Rank Basis T = A*b + r + CMM CSE
// ============================================================================
void lll_reduce_i128(std::vector<std::vector<i128>>& B, long double delta = 0.99L, int max_swaps = 20000) {
    const int n = static_cast<int>(B.size());
    const int m = static_cast<int>(B[0].size());
    std::vector<std::vector<long double>> ortho(n, std::vector<long double>(m, 0.0L));
    std::vector<std::vector<long double>> mu(n, std::vector<long double>(n, 0.0L));
    std::vector<long double> norm2(n, 0.0L);

    auto recompute_from = [&](int start_i) {
        for (int i = start_i; i < n; ++i) {
            for (int t = 0; t < m; ++t) ortho[i][t] = static_cast<long double>(B[i][t]);
            for (int j = 0; j < i; ++j) {
                if (norm2[j] > 1e-30L) {
                    long double dot = 0.0L;
                    for (int t = 0; t < m; ++t) dot += static_cast<long double>(B[i][t]) * ortho[j][t];
                    mu[i][j] = dot / norm2[j];
                    long double mij = mu[i][j];
                    for (int t = 0; t < m; ++t) ortho[i][t] -= mij * ortho[j][t];
                } else {
                    mu[i][j] = 0.0L;
                }
            }
            long double n2 = 0.0L;
            for (int t = 0; t < m; ++t) n2 += ortho[i][t] * ortho[i][t];
            norm2[i] = n2;
        }
    };

    recompute_from(0);
    int k = 1, swaps = 0;
    while (k < n && swaps < max_swaps) {
        bool changed = false;
        for (int j = k - 1; j >= 0; --j) {
            if (std::fabs(mu[k][j]) > 0.5L) {
                i128 q = static_cast<i128>(std::round(mu[k][j]));
                if (q != 0) {
                    for (int t = 0; t < m; ++t) B[k][t] -= q * B[j][t];
                    for (int l = 0; l < j; ++l) mu[k][l] -= static_cast<long double>(q) * mu[j][l];
                    mu[k][j] -= static_cast<long double>(q);
                    changed = true;
                }
            }
        }
        if (changed) {
            // Recompute row k GSO only
            for (int t = 0; t < m; ++t) ortho[k][t] = static_cast<long double>(B[k][t]);
            for (int j = 0; j < k; ++j) {
                if (norm2[j] > 1e-30L) {
                    long double dot = 0.0L;
                    for (int t = 0; t < m; ++t) dot += static_cast<long double>(B[k][t]) * ortho[j][t];
                    mu[k][j] = dot / norm2[j];
                    long double mij = mu[k][j];
                    for (int t = 0; t < m; ++t) ortho[k][t] -= mij * ortho[j][t];
                }
            }
            long double n2 = 0.0L;
            for (int t = 0; t < m; ++t) n2 += ortho[k][t] * ortho[k][t];
            norm2[k] = n2;
        }
        if (norm2[k] >= (delta - mu[k][k - 1] * mu[k][k - 1]) * norm2[k - 1]) {
            ++k;
        } else {
            std::swap(B[k], B[k - 1]);
            ++swaps;
            recompute_from(k - 1);
            k = std::max(1, k - 1);
        }
    }
}

// Greedy CMM Pair-Elimination on signed integer matrix A (K rows x m cols):
// Each row r represents linear combination sum_j coeff[r][j] * var[j].
// Converts each entry to binary/NAF signed terms or repeated pair extraction:
// Actually we work directly on signed-count vectors (or expand |a_ij| via greedy doubling + pair CSE!):
// Returns exact number of add/sub operations to evaluate ALL K rows of A * b!
int cmm_pair_elim_ops(const std::vector<std::vector<int64_t>>& A_in) {
    // Represent each row as a map<var_id, int64_t coeff> (or multiset of signed unit terms + doubling!).
    // First expand each |c| > 1 using minimal signed-binary (NAF) or keep small integer coefficients:
    // Better: represent each row directly as signed sparse terms; allow both `u + v`, `u - v`, and `2*u`!
    const int K = static_cast<int>(A_in.size());
    const int m = static_cast<int>(A_in[0].size());
    // Expand coefficients into unit terms (+1 / -1) by first extracting powers of 2 if |c| >= 2,
    // OR even cleaner: keep exact map<int, int64_t> per row and iteratively replace the most frequent pair (u, v, sign)
    // across all rows where both u and v have nonzero coeff!
    std::vector<std::map<int, int64_t>> rows(K);
    for (int r = 0; r < K; ++r) {
        for (int j = 0; j < m; ++j) {
            if (A_in[r][j] != 0) rows[r][j] = A_in[r][j];
        }
    }
    int next_var = m;
    int shared_ops = 0;

    // Iterative greedy pair CSE (same core idea as Potkonjak/Aksoy CMM CSE!)
    for (int iter = 0; iter < 500; ++iter) {
        // Count frequency of every pair (u <= v, same_sign) across rows:
        // If u == v: needs |coeff[u]| >= 2 (representing 2*u).
        // If u < v: needs both u and v nonzero; min(|cu|, |cv|) occurrences of (u + s*v)!
        struct PairKey {
            int u, v;
            int8_t s;  // +1 for u+v, -1 for u-v
            bool operator<(const PairKey& o) const {
                if (u != o.u) return u < o.u;
                if (v != o.v) return v < o.v;
                return s < o.s;
            }
        };
        std::map<PairKey, int64_t> freq;
        for (int r = 0; r < K; ++r) {
            std::vector<std::pair<int, int64_t>> items(rows[r].begin(), rows[r].end());
            for (size_t i = 0; i < items.size(); ++i) {
                int u = items[i].first;
                int64_t cu = items[i].second;
                if (std::llabs(cu) >= 2) {
                    freq[{u, u, 1}] += std::llabs(cu) / 2;
                }
                for (size_t j = i + 1; j < items.size(); ++j) {
                    int v = items[j].first;
                    int64_t cv = items[j].second;
                    int8_t s = ((cu > 0) == (cv > 0)) ? 1 : -1;
                    freq[{u, v, s}] += std::min(std::llabs(cu), std::llabs(cv));
                }
            }
        }
        PairKey best_k{-1, -1, 1};
        int64_t best_f = 1;  // strictly > 1 to save ops!
        for (const auto& kv : freq) {
            if (kv.second > best_f) {
                best_f = kv.second;
                best_k = kv.first;
            }
        }
        if (best_k.u < 0) break;  // no pair occurs >= 2 times!

        int w = next_var++;
        ++shared_ops;
        for (int r = 0; r < K; ++r) {
            auto& mp = rows[r];
            if (best_k.u == best_k.v) {
                auto it = mp.find(best_k.u);
                if (it != mp.end() && std::llabs(it->second) >= 2) {
                    int64_t q = it->second / 2;
                    int64_t rem = it->second - 2 * q;
                    if (rem == 0) mp.erase(it);
                    else it->second = rem;
                    mp[w] += q;
                }
            } else {
                auto itu = mp.find(best_k.u);
                auto itv = mp.find(best_k.v);
                if (itu != mp.end() && itv != mp.end()) {
                    int64_t cu = itu->second, cv = itv->second;
                    int8_t s = ((cu > 0) == (cv > 0)) ? 1 : -1;
                    if (s == best_k.s) {
                        int64_t k_cnt = std::min(std::llabs(cu), std::llabs(cv));
                        int64_t sgn = (cu > 0) ? 1 : -1;
                        itu->second -= sgn * k_cnt;
                        itv->second -= sgn * best_k.s * k_cnt;
                        if (itu->second == 0) mp.erase(itu);
                        if (itv->second == 0) mp.erase(itv);
                        mp[w] += sgn * k_cnt;
                    }
                }
            }
        }
    }

    // Remaining private additions per row: sum_v |c_v| - 1 (or 0 if row already single var)
    int rem_ops = 0;
    for (int r = 0; r < K; ++r) {
        int64_t l1 = 0;
        for (const auto& kv : rows[r]) l1 += std::llabs(kv.second);
        if (l1 > 1) rem_ops += static_cast<int>(l1 - 1);
    }
    return shared_ops + rem_ops;
}

struct R2Report {
    int best_m = 0;
    int best_basis_ops = 0;
    int best_raw_A_ops = 0;
    int best_cmm_A_ops = 0;
    int best_resid_ops = 0;
    int best_total_ops = 999999;
    double best_avg_rbits = 0.0;
    double best_avg_L1 = 0.0;

    // Latent relation audit across full K targets (scale-normalized & scale-clustered!)
    int latent_exact_r0_nnz4 = 0;
    int latent_tiny_r_nnz3 = 0;
    int latent_best_nnz = 99;
    int latent_best_rbits = 99;
    double cluster_agcd_saved_bits = 0.0;
};

R2Report run_r2(const PuzzleData& p) {
    R2Report rep;
    const int K = static_cast<int>(p.tg.size());
    std::vector<uint64_t> tg = p.tg;
    std::sort(tg.begin(), tg.end());
    int max_b = bit_len(tg.back());

    // ------------------------------------------------------------------------
    // R2-A: Compact basis b in Z^m (m in {12, 16, 20, 26, 32}) + Per-Target LLL + CMM Pair-Elimination!
    // ------------------------------------------------------------------------
    for (int m : {12, 16, 20, 26, 32}) {
        // Construct m diverse near-(max_b - 4) bit basis integers in ~m + 6 ops from p.sv!
        std::vector<uint64_t> chain = p.sv;
        std::unordered_set<uint64_t> seen(chain.begin(), chain.end());
        int target_b_bits = std::max(12, max_b - 4);
        // Step 1: grow quickly to target_b_bits using squaring & products
        uint64_t cur = *std::max_element(chain.begin(), chain.end());
        while (bit_len(cur) < target_b_bits && chain.size() < 60) {
            u128 sq = static_cast<u128>(cur) * static_cast<u128>(cur);
            uint64_t nxt = 0;
            if (sq <= p.vl && bit_len(static_cast<uint64_t>(sq)) <= target_b_bits + 1) {
                nxt = static_cast<uint64_t>(sq);
            } else {
                // Multiply by largest element that keeps <= target_b_bits + 1
                uint64_t best_p = 0;
                for (uint64_t x : chain) {
                    u128 pr = static_cast<u128>(cur) * static_cast<u128>(x);
                    if (pr <= p.vl && bit_len(static_cast<uint64_t>(pr)) <= target_b_bits + 1 && pr > best_p) {
                        best_p = static_cast<uint64_t>(pr);
                    }
                }
                nxt = best_p ? best_p : (cur * 2 <= p.vl ? cur * 2 : 0);
            }
            if (nxt == 0 || !seen.insert(nxt).second) break;
            chain.push_back(nxt);
            cur = nxt;
        }
        // Step 2: generate m pseudo-random diverse basis elements around target_b_bits by combining chain elements!
        std::vector<uint64_t> basis_vals;
        std::mt19937_64 rng(42ULL + static_cast<uint64_t>(m) * 1337ULL);
        for (int tries = 0; tries < 4000 && static_cast<int>(basis_vals.size()) < m; ++tries) {
            uint64_t a = chain[rng() % chain.size()];
            uint64_t b = chain[rng() % chain.size()];
            uint64_t v = 0;
            int op_pick = tries % 3;
            if (op_pick == 0) {
                u128 s = static_cast<u128>(a) + static_cast<u128>(b);
                if (s <= p.vl) v = static_cast<uint64_t>(s);
            } else if (op_pick == 1 && a != b) {
                v = a > b ? (a - b) : (b - a);
            } else {
                u128 pr = static_cast<u128>(a) * static_cast<u128>(b);
                if (pr <= p.vl) v = static_cast<uint64_t>(pr);
            }
            if (v > 0 && bit_len(v) >= std::max(8, target_b_bits - 6) && bit_len(v) <= max_b && seen.insert(v).second) {
                chain.push_back(v);
                basis_vals.push_back(v);
            }
        }
        if (static_cast<int>(basis_vals.size()) < m) continue;
        int basis_ops = static_cast<int>(chain.size() - p.sv.size());

        // Exact Babai Nearest-Plane CVP on LLL-reduced basis lattice L_b (m rows x (m+1) cols)!
        for (i128 S_c : {i128(1), i128(8), i128(64)}) {
            std::vector<std::vector<i128>> Lb(m, std::vector<i128>(m + 1, 0));
            for (int j = 0; j < m; ++j) {
                Lb[j][0] = static_cast<i128>(basis_vals[j]);
                Lb[j][j + 1] = S_c;
            }
            lll_reduce_i128(Lb, 0.99L, 5000);

            std::vector<std::vector<long double>> ortho(m, std::vector<long double>(m + 1, 0.0L));
            std::vector<long double> norm2(m, 0.0L);
            for (int i = 0; i < m; ++i) {
                for (int t = 0; t <= m; ++t) ortho[i][t] = static_cast<long double>(Lb[i][t]);
                for (int j = 0; j < i; ++j) {
                    if (norm2[j] > 1e-30L) {
                        long double dot = 0.0L;
                        for (int t = 0; t <= m; ++t) dot += static_cast<long double>(Lb[i][t]) * ortho[j][t];
                        long double mij = dot / norm2[j];
                        for (int t = 0; t <= m; ++t) ortho[i][t] -= mij * ortho[j][t];
                    }
                }
                long double n2 = 0.0L;
                for (int t = 0; t <= m; ++t) n2 += ortho[i][t] * ortho[i][t];
                norm2[i] = n2;
            }

            std::vector<std::vector<int64_t>> A(K, std::vector<int64_t>(m, 0));
            std::vector<uint64_t> resids;
            double sum_rb = 0.0, sum_l1 = 0.0;
            int raw_A_ops = 0;
            bool valid_all = true;

            for (int ti = 0; ti < K; ++ti) {
                std::vector<i128> w(m + 1, 0);
                w[0] = static_cast<i128>(tg[ti]);
                for (int j = m - 1; j >= 0; --j) {
                    if (norm2[j] <= 1e-30L) continue;
                    long double dot = 0.0L;
                    for (int t = 0; t <= m; ++t) dot += static_cast<long double>(w[t]) * ortho[j][t];
                    i128 q = static_cast<i128>(std::round(dot / norm2[j]));
                    if (q != 0) {
                        for (int t = 0; t <= m; ++t) w[t] -= q * Lb[j][t];
                    }
                }
                i128 rem = w[0];
                i128 check = rem;
                int64_t l1 = 0;
                for (int j = 0; j < m; ++j) {
                    int64_t aj = static_cast<int64_t>(-(w[j + 1] / S_c));
                    A[ti][j] = aj;
                    l1 += std::llabs(aj);
                    check += static_cast<i128>(aj) * static_cast<i128>(basis_vals[j]);
                }
                if (check != static_cast<i128>(tg[ti])) { valid_all = false; break; }
                sum_l1 += static_cast<double>(l1);
                if (l1 > 1) raw_A_ops += static_cast<int>(l1 - 1);
                i128 abs_r = rem < 0 ? -rem : rem;
                sum_rb += static_cast<double>(bit_len_i128(abs_r));
                if (abs_r > 0 && abs_r <= static_cast<i128>(p.vl)) {
                    resids.push_back(static_cast<uint64_t>(abs_r));
                } else if (abs_r > static_cast<i128>(p.vl)) {
                    valid_all = false; break;
                }
            }
            if (!valid_all) continue;

            int cmm_ops = cmm_pair_elim_ops(A);
            int resid_synth_ops = 0;
            if (!resids.empty()) {
                auto rsr = synthesize_targets(p.sv, resids, p.vl, 512, true, 1200);
                if (!rsr.ok) continue;
                resid_synth_ops = rsr.ops + static_cast<int>(resids.size());
            }
            int tot_ops = basis_ops + cmm_ops + resid_synth_ops;
            if (tot_ops < rep.best_total_ops) {
                rep.best_m = m;
                rep.best_basis_ops = basis_ops;
                rep.best_raw_A_ops = raw_A_ops;
                rep.best_cmm_A_ops = cmm_ops;
                rep.best_resid_ops = resid_synth_ops;
                rep.best_total_ops = tot_ops;
                rep.best_avg_rbits = sum_rb / K;
                rep.best_avg_L1 = sum_l1 / K;
            }
        }
    }

    // ------------------------------------------------------------------------
    // R2-B: Latent Low-Rank Relation & Scale-Clustered AGCD Audit across ALL K targets!
    // ------------------------------------------------------------------------
    // 1. Cluster targets by bit-width (within ±4 bits) and run LLL inside each cluster + full K!
    std::vector<std::vector<uint64_t>> clusters;
    {
        std::vector<uint64_t> cur;
        for (uint64_t t : tg) {
            if (cur.empty() || bit_len(t) - bit_len(cur.front()) <= 5) {
                cur.push_back(t);
            } else {
                if (cur.size() >= 3) clusters.push_back(cur);
                cur = {t};
            }
        }
        if (cur.size() >= 3) clusters.push_back(cur);
    }

    for (const auto& cl : clusters) {
        int Kc = std::min<int>(static_cast<int>(cl.size()), 24);
        // Relation lattice with scale_c = 1024 (detects sparse relations with r <= 2^14)
        for (i128 sc : {i128(1), i128(1024), i128(1LL << 16)}) {
            std::vector<std::vector<i128>> L(Kc, std::vector<i128>(Kc + 1, 0));
            for (int i = 0; i < Kc; ++i) {
                L[i][0] = static_cast<i128>(cl[i]);
                L[i][i + 1] = sc;
            }
            lll_reduce_i128(L, 0.99L, 3000);
            for (int r = 0; r < Kc; ++r) {
                int nnz = 0;
                for (int j = 0; j < Kc; ++j) if (L[r][j + 1] != 0) ++nnz;
                if (nnz < 2) continue;
                int rb = bit_len_i128(L[r][0]);
                if (rb == 0 && nnz <= 4) ++rep.latent_exact_r0_nnz4;
                if (rb <= 16 && nnz <= 3) ++rep.latent_tiny_r_nnz3;
                if (nnz < rep.latent_best_nnz || (nnz == rep.latent_best_nnz && rb < rep.latent_best_rbits)) {
                    rep.latent_best_nnz = nnz;
                    rep.latent_best_rbits = rb;
                }
            }
        }
        // Within-cluster 1D AGCD (Simultaneous Diophantine Approximation)
        if (Kc >= 4) {
            int subn = std::min(Kc, 12);
            uint64_t Tmax = cl[subn - 1];
            i128 Wq = std::max<i128>(1, static_cast<i128>(Tmax >> 12));
            std::vector<std::vector<i128>> L(subn, std::vector<i128>(subn, 0));
            L[0][0] = Wq;
            for (int j = 0; j < subn - 1; ++j) L[0][j + 1] = static_cast<i128>(cl[j]);
            for (int j = 0; j < subn - 1; ++j) L[j + 1][j + 1] = static_cast<i128>(Tmax);
            lll_reduce_i128(L, 0.99L, 2000);
            double orig_b = 0.0;
            for (int j = 0; j < subn; ++j) orig_b += bit_len(cl[j]);
            orig_b /= subn;
            for (int r = 0; r < subn; ++r) {
                i128 q = L[r][0] / Wq;
                if (q < 0) q = -q;
                if (q < 2 || q > (1LL << 18)) continue;
                uint64_t H = static_cast<uint64_t>((static_cast<u128>(Tmax) + static_cast<u128>(q) / 2) / static_cast<u128>(q));
                if (H < 2) continue;
                double tot_b = 0.0;
                for (int j = 0; j < subn; ++j) {
                    uint64_t a = (cl[j] + H / 2) / H;
                    uint64_t ah = a * H;
                    uint64_t rem = cl[j] > ah ? cl[j] - ah : ah - cl[j];
                    tot_b += bit_len(a) + bit_len(rem);
                }
                double saved = orig_b - (tot_b / subn);
                if (saved > rep.cluster_agcd_saved_bits) rep.cluster_agcd_saved_bits = saved;
            }
        }
    }
    return rep;
}

// ============================================================================
// PARADIGM R3: Large-Divisor Exact-Div A/B & Unconstrained-DAG-First (INF -> 48)
// ============================================================================
struct R3Report {
    // R3-A: NoDiv vs LargeDiv (both at reg_cap=48 and reg_cap=512)
    int nodiv_48_ops = 999999;
    int largediv_48_ops = 999999;
    int largediv_48_divs = 0;
    int largediv_48_ldivs = 0;

    // R3-B: Online-48 vs Unconstrained-INF -> reg_sched 48-reg Packing!
    int online48_verified_ops = 999999;
    int online48_pk = 0;
    int inf_raw_ops = 999999;
    int inf_max_live_pool = 0;
    int inf_sched_raw_pk = 0;       // baseline peak of unconstrained DAG before reg_sched compaction
    int packed48_zero_remat_pk = 0; // peak after Thorough reg_sched with 0 remat
    int packed48_total_ops = 999999;
    int packed48_remat_ops = 0;
    int packed48_pk = 0;
    bool packed48_ok = false;
};

R3Report run_r3(const PuzzleData& p) {
    R3Report rep;

    // R3-A: Controlled A/B NoDiv vs LargeDiv at Online-48
    auto s_nodiv = synthesize_targets(p.sv, p.tg, p.vl, 48, false, 800);
    auto s_ldiv = synthesize_targets(p.sv, p.tg, p.vl, 48, true, 800);
    if (s_nodiv.ok) rep.nodiv_48_ops = s_nodiv.ops;
    if (s_ldiv.ok) {
        rep.largediv_48_ops = s_ldiv.ops;
        rep.largediv_48_divs = s_ldiv.div_ops;
        rep.largediv_48_ldivs = s_ldiv.large_div_ops;
        // Verify Online-48 through reg_sched + verifier
        std::vector<uint64_t> non_start(s_ldiv.all_vals.begin() + p.sv.size(), s_ldiv.all_vals.end());
        std::vector<santa2026::Instruction> vp;
        int pk = 0, rm = 0;
        if (schedule_and_verify_value_seq(p, non_start, vp, pk, rm, 16, true)) {
            rep.online48_verified_ops = static_cast<int>(vp.size());
            rep.online48_pk = pk;
        }
    }

    // R3-B: Unconstrained-INF (reg_cap = 512) -> Exact Thorough reg_sched Packing to 48!
    auto s_inf = synthesize_targets(p.sv, p.tg, p.vl, 512, true, 800);
    if (s_inf.ok) {
        rep.inf_raw_ops = s_inf.ops;
        rep.inf_max_live_pool = s_inf.max_live_pool;

        // First run reg_sched with max_recomputations = 0 to measure exact compacted peak without remat
        auto sp = to_sched_spec(p);
        reg_sched::ScheduleOptions opts0;
        opts0.mode = reg_sched::Mode::Thorough;
        opts0.target_registers = 48;
        opts0.allow_cross_recipes = true;
        opts0.prune_dead_nodes = true;
        opts0.max_recomputations = 0;
        opts0.time_budget_ms = 4000.0;
        opts0.verify = true;
        auto sr0 = reg_sched::schedule_value_set(sp, s_inf.all_vals, opts0);
        rep.inf_sched_raw_pk = sr0.baseline_peak_registers;
        rep.packed48_zero_remat_pk = sr0.peak_registers;

        if (sr0.feasible && sr0.verified) {
            auto vprog = convert_sched_prog(sr0.program);
            auto vr = santa2026::verify_program(to_verifier_puzzle(p), vprog, true);
            if (vr.valid) {
                rep.packed48_ok = true;
                rep.packed48_total_ops = static_cast<int>(vprog.size());
                rep.packed48_remat_ops = sr0.num_recomputations;
                rep.packed48_pk = vr.peak_live_regs;
            }
        } else {
            // Try with recomputation fallback enabled (up to 24 remats)
            reg_sched::ScheduleOptions opts_r = opts0;
            opts_r.max_recomputations = 24;
            auto srr = reg_sched::schedule_value_set(sp, s_inf.all_vals, opts_r);
            if (srr.feasible && srr.verified) {
                auto vprog = convert_sched_prog(srr.program);
                auto vr = santa2026::verify_program(to_verifier_puzzle(p), vprog, true);
                if (vr.valid) {
                    rep.packed48_ok = true;
                    rep.packed48_total_ops = static_cast<int>(vprog.size());
                    rep.packed48_remat_ops = srr.num_recomputations;
                    rep.packed48_pk = vr.peak_live_regs;
                }
            }
        }
    }
    return rep;
}

}  // namespace

int main(int argc, char** argv) {
    std::string puzzles_csv, head_csv, ids_arg, out_dir = ".";
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--puzzles" && i + 1 < argc) puzzles_csv = argv[++i];
        else if (a == "--head" && i + 1 < argc) head_csv = argv[++i];
        else if (a == "--ids" && i + 1 < argc) ids_arg = argv[++i];
        else if (a == "--out-dir" && i + 1 < argc) out_dir = argv[++i];
    }

    auto puzzles = load_puzzles_csv(puzzles_csv);
    auto heads = load_head_csv(head_csv);
    auto ids = split_comma(ids_arg);

    std::cout << "[PILLAR2] Running R1 / R2 / R3 Radical Paradigm Lab on " << ids.size()
              << " puzzles | threads=" << omp_get_max_threads() << "\n" << std::flush;

    std::vector<std::string> json_entries(ids.size());

    #pragma omp parallel for schedule(dynamic, 1)
    for (size_t pi = 0; pi < ids.size(); ++pi) {
        const std::string& pid = ids[pi];
        const auto& p = puzzles.at(pid);
        int head_ops = 9999;
        if (heads.count(pid)) {
            std::vector<santa2026::Instruction> hp;
            std::string err;
            if (santa2026::parse_program_json(heads.at(pid), hp, err)) head_ops = static_cast<int>(hp.size());
        }
        auto t0 = Clock::now();
        auto r1 = run_r1(p);
        double t1 = elapsed_sec(t0);
        auto r2 = run_r2(p);
        double t2 = elapsed_sec(t0) - t1;
        auto r3 = run_r3(p);
        double t3 = elapsed_sec(t0) - t1 - t2;

        std::ostringstream log;
        log << "\n=== " << pid << " (K=" << p.tg.size() << ", head=" << head_ops << ") ===\n";
        log << "  [R1 Radix/PS]  LB=" << r1.best_lb_ops << " (B=" << r1.best_lb_B << ", L=" << r1.best_lb_L
            << ", uniq_d=" << r1.best_lb_uniq_d << ", horner=" << r1.best_lb_horner << ") | "
            << "CONSTRUCTIVE: inf=" << r1.best_const_inf_ops << " (B=" << r1.best_const_B << ", L=" << r1.best_const_L
            << ", dig_ops=" << r1.best_const_digit_ops << ", horner=" << r1.best_const_horner_ops
            << ", PS=" << r1.best_const_ps_ops << "), 48-reg=" << r1.best_const_48_ops
            << " (pk=" << r1.best_const_48_pk << ") [" << std::fixed << std::setprecision(1) << t1 << "s]\n";
        log << "  [R2 LLL/CMM]   best_m=" << r2.best_m << " | tot=" << r2.best_total_ops
            << " (basis=" << r2.best_basis_ops << " + CMM_A=" << r2.best_cmm_A_ops
            << " [raw_A=" << r2.best_raw_A_ops << "] + resid=" << r2.best_resid_ops
            << ", avg_L1=" << std::setprecision(1) << r2.best_avg_L1
            << ", avg_rb=" << r2.best_avg_rbits << ") | "
            << "Latent: r0_nnz4=" << r2.latent_exact_r0_nnz4 << ", tiny_nnz3=" << r2.latent_tiny_r_nnz3
            << ", best(nnz,rb)=(" << r2.latent_best_nnz << "," << r2.latent_best_rbits << ")"
            << ", cl_AGCD_saved=" << r2.cluster_agcd_saved_bits << "b/T [" << t2 << "s]\n";
        log << "  [R3 Div & INF] NoDiv48=" << r3.nodiv_48_ops << " vs LargeDiv48=" << r3.largediv_48_ops
            << " (divs=" << r3.largediv_48_divs << ", d>10=" << r3.largediv_48_ldivs
            << ", ver48=" << r3.online48_verified_ops << " pk=" << r3.online48_pk << ") | "
            << "INF_raw=" << r3.inf_raw_ops << " (live_pool=" << r3.inf_max_live_pool
            << ", raw_pk=" << r3.inf_sched_raw_pk << ", 0remat_pk=" << r3.packed48_zero_remat_pk
            << ") -> Packed48=" << r3.packed48_total_ops << " (ok=" << r3.packed48_ok
            << ", remat=" << r3.packed48_remat_ops << ", pk=" << r3.packed48_pk << ") [" << t3 << "s]\n";

        #pragma omp critical
        {
            std::cout << log.str() << std::flush;
        }

        std::ostringstream js;
        js << "    {\"id\":\"" << pid << "\",\"head_ops\":" << head_ops
           << ",\"r1\":{\"lb_ops\":" << r1.best_lb_ops << ",\"lb_B\":" << r1.best_lb_B << ",\"lb_L\":" << r1.best_lb_L
           << ",\"const_B\":" << r1.best_const_B << ",\"const_L\":" << r1.best_const_L
           << ",\"digit_ops\":" << r1.best_const_digit_ops << ",\"horner_ops\":" << r1.best_const_horner_ops
           << ",\"inf_ops\":" << r1.best_const_inf_ops << ",\"ps_ops\":" << r1.best_const_ps_ops
           << ",\"reg48_ops\":" << r1.best_const_48_ops << ",\"reg48_pk\":" << r1.best_const_48_pk << "}"
           << ",\"r2\":{\"m\":" << r2.best_m << ",\"basis_ops\":" << r2.best_basis_ops
           << ",\"raw_A_ops\":" << r2.best_raw_A_ops << ",\"cmm_A_ops\":" << r2.best_cmm_A_ops
           << ",\"resid_ops\":" << r2.best_resid_ops << ",\"total_ops\":" << r2.best_total_ops
           << ",\"avg_L1\":" << std::fixed << std::setprecision(2) << r2.best_avg_L1
           << ",\"avg_rb\":" << r2.best_avg_rbits
           << ",\"latent_r0_nnz4\":" << r2.latent_exact_r0_nnz4
           << ",\"latent_tiny_nnz3\":" << r2.latent_tiny_r_nnz3
           << ",\"latent_best_nnz\":" << r2.latent_best_nnz
           << ",\"latent_best_rb\":" << r2.latent_best_rbits
           << ",\"cl_agcd_saved_b\":" << r2.cluster_agcd_saved_bits << "}"
           << ",\"r3\":{\"nodiv_48\":" << r3.nodiv_48_ops << ",\"largediv_48\":" << r3.largediv_48_ops
           << ",\"divs\":" << r3.largediv_48_divs << ",\"ldivs_gt10\":" << r3.largediv_48_ldivs
           << ",\"online48_ver\":" << r3.online48_verified_ops << ",\"online48_pk\":" << r3.online48_pk
           << ",\"inf_raw\":" << r3.inf_raw_ops << ",\"inf_live_pool\":" << r3.inf_max_live_pool
           << ",\"inf_raw_pk\":" << r3.inf_sched_raw_pk << ",\"inf_0remat_pk\":" << r3.packed48_zero_remat_pk
           << ",\"packed48_ok\":" << (r3.packed48_ok ? "true" : "false")
           << ",\"packed48_ops\":" << r3.packed48_total_ops
           << ",\"packed48_remat\":" << r3.packed48_remat_ops
           << ",\"packed48_pk\":" << r3.packed48_pk << "}}";
        json_entries[pi] = js.str();
    }

    std::ofstream jf(out_dir + "/pillar2_summary.json");
    jf << "{\n  \"results\": [\n";
    for (size_t i = 0; i < json_entries.size(); ++i) {
        if (i) jf << ",\n";
        jf << json_entries[i];
    }
    jf << "\n  ]\n}\n";
    std::cout << "\n[PILLAR2] Done! Wrote " << out_dir << "/pillar2_summary.json\n" << std::flush;
    return 0;
}
