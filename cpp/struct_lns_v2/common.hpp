#pragma once

// Clean-room C++20 core types, overflow-safe arithmetic, number theory,
// warm DAG anatomy, FastSynth, and dual-verified scheduler wrapper for Struct-LNS v2.

#include "../include/verifier.hpp"
#include "../scheduler/reg_sched.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <queue>
#include <random>
#include <string>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace struct_lns {

using u64 = uint64_t;
using i64 = int64_t;
__extension__ using u128 = unsigned __int128;
__extension__ using i128 = __int128;

using Clock = std::chrono::steady_clock;

inline double elapsed_sec(Clock::time_point t0) noexcept {
    return std::chrono::duration<double>(Clock::now() - t0).count();
}

// ============================================================================
// Overflow-Safe Arithmetic & Number Theory
// ============================================================================

inline bool safe_add(u64 a, u64 b, u64 limit, u64& out) noexcept {
    if (a == 0 || b == 0) return false;
    u128 s = static_cast<u128>(a) + static_cast<u128>(b);
    if (s == 0 || s > limit) return false;
    out = static_cast<u64>(s);
    return true;
}

inline bool safe_sub(u64 a, u64 b, u64 limit, u64& out) noexcept {
    if (a <= b || b == 0) return false;
    u64 d = a - b;
    if (d == 0 || d > limit) return false;
    out = d;
    return true;
}

inline bool safe_mul(u64 a, u64 b, u64 limit, u64& out) noexcept {
    if (a == 0 || b == 0) return false;
    u128 p = static_cast<u128>(a) * static_cast<u128>(b);
    if (p == 0 || p > limit) return false;
    out = static_cast<u64>(p);
    return true;
}

inline bool safe_div(u64 a, u64 b, u64 limit, u64& out) noexcept {
    if (a == 0 || b == 0 || (a % b) != 0) return false;
    u64 q = a / b;
    if (q == 0 || q > limit) return false;
    out = q;
    return true;
}

inline u64 gcd64(u64 a, u64 b) noexcept {
    while (b != 0) {
        u64 t = a % b;
        a = b;
        b = t;
    }
    return a;
}

inline u64 isqrt64(u64 n) noexcept {
    if (n == 0) return 0;
    u64 x = static_cast<u64>(std::sqrt(static_cast<long double>(n)));
    while (static_cast<u128>(x + 1) * static_cast<u128>(x + 1) <= static_cast<u128>(n)) ++x;
    while (static_cast<u128>(x) * static_cast<u128>(x) > static_cast<u128>(n)) --x;
    return x;
}

inline int bit_length64(u64 x) noexcept {
    return x == 0 ? 0 : (64 - std::countl_zero(x));
}

inline std::pair<u64, i64> signed_mod(u64 t, u64 d) noexcept {
    u64 q = t / d;
    u64 r = t % d;
    if (r * 2 > d) {
        ++q;
        return {q, -static_cast<i64>(d - r)};
    }
    return {q, static_cast<i64>(r)};
}

// Fast 64-bit deterministic Miller-Rabin + Pollard-Rho factorization
inline u64 mul_mod64(u64 a, u64 b, u64 mod) noexcept {
    return static_cast<u64>((static_cast<u128>(a) * static_cast<u128>(b)) % static_cast<u128>(mod));
}

inline u64 pow_mod64(u64 base, u64 exp, u64 mod) noexcept {
    u64 res = 1 % mod;
    base %= mod;
    while (exp > 0) {
        if (exp & 1ULL) res = mul_mod64(res, base, mod);
        base = mul_mod64(base, base, mod);
        exp >>= 1;
    }
    return res;
}

inline bool is_prime64(u64 n) noexcept {
    if (n < 2) return false;
    static constexpr u64 small_primes[] = {2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37};
    for (u64 p : small_primes) {
        if (n == p) return true;
        if (n % p == 0) return false;
    }
    u64 d = n - 1;
    int s = 0;
    while ((d & 1ULL) == 0) {
        d >>= 1;
        ++s;
    }
    static constexpr u64 bases[] = {2, 325, 9375, 28178, 450775, 9780504, 1795265022};
    for (u64 a : bases) {
        if (a % n == 0) continue;
        u64 x = pow_mod64(a, d, n);
        if (x == 1 || x == n - 1) continue;
        bool composite = true;
        for (int r = 1; r < s; ++r) {
            x = mul_mod64(x, x, n);
            if (x == n - 1) {
                composite = false;
                break;
            }
        }
        if (composite) return false;
    }
    return true;
}

inline u64 pollard_rho64(u64 n, u64 seed_c = 1) noexcept {
    if ((n & 1ULL) == 0) return 2;
    if (n % 3ULL == 0) return 3;
    for (u64 c = seed_c; c < seed_c + 16; ++c) {
        u64 x = 2, y = 2, d = 1;
        auto f = [&](u64 v) noexcept { return (mul_mod64(v, v, n) + c) % n; };
        int steps = 0;
        while (d == 1 && steps < 40000) {
            u64 prod = 1;
            u64 sx = x, sy = y;
            for (int k = 0; k < 64 && d == 1; ++k) {
                x = f(x);
                y = f(f(y));
                u64 diff = (x > y) ? (x - y) : (y - x);
                if (diff == 0) {
                    d = n;
                    break;
                }
                u64 np = mul_mod64(prod, diff, n);
                if (np == 0) break;
                prod = np;
                ++steps;
            }
            if (d == 1) d = gcd64(prod, n);
            if (d == n) {
                x = sx;
                y = sy;
                do {
                    x = f(x);
                    y = f(f(y));
                    u64 diff = (x > y) ? (x - y) : (y - x);
                    d = gcd64(diff, n);
                } while (d == 1);
            }
        }
        if (d > 1 && d < n) return d;
    }
    return n;
}

inline void factor_recursive(u64 n, std::vector<u64>& out, int depth = 0) {
    if (n <= 1) return;
    if (is_prime64(n) || depth > 24) {
        out.push_back(n);
        return;
    }
    u64 d = pollard_rho64(n, static_cast<u64>(1 + depth * 3));
    if (d == n || d == 1) {
        out.push_back(n);
        return;
    }
    factor_recursive(d, out, depth + 1);
    factor_recursive(n / d, out, depth + 1);
}

inline std::vector<std::pair<u64, int>> factorize_u64(u64 n) {
    std::vector<std::pair<u64, int>> res;
    if (n <= 1) return res;
    static constexpr u64 trial[] = {
        2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47,
        53, 59, 61, 67, 71, 73, 79, 83, 89, 97, 101, 103, 107, 109, 113, 127
    };
    for (u64 p : trial) {
        if (p * p > n) break;
        if (n % p == 0) {
            int e = 0;
            while (n % p == 0) {
                n /= p;
                ++e;
            }
            res.push_back({p, e});
        }
    }
    if (n > 1) {
        std::vector<u64> big;
        factor_recursive(n, big, 0);
        std::sort(big.begin(), big.end());
        for (u64 p : big) {
            if (!res.empty() && res.back().first == p) ++res.back().second;
            else res.push_back({p, 1});
        }
    }
    return res;
}

// Continued fraction convergents of num / den with denominator <= max_q
inline std::vector<std::pair<u64, u64>> cf_convergents(u64 num, u64 den, u64 max_q = 128) {
    std::vector<std::pair<u64, u64>> out;
    if (den == 0) return out;
    u64 p0 = 0, p1 = 1;
    u64 q0 = 1, q1 = 0;
    u64 a = num, b = den;
    while (b != 0) {
        u64 quot = a / b;
        u64 rem = a % b;
        u128 np = static_cast<u128>(quot) * p1 + p0;
        u128 nq = static_cast<u128>(quot) * q1 + q0;
        if (nq > max_q || np > 1000000ULL) break;
        p0 = p1;
        q0 = q1;
        p1 = static_cast<u64>(np);
        q1 = static_cast<u64>(nq);
        if (q1 >= 1 && p1 >= 1) out.push_back({p1, q1});
        a = b;
        b = rem;
    }
    return out;
}

// ============================================================================
// Puzzle + Hints + Dual Verification Structures
// ============================================================================

struct PuzzleRecord {
    std::string id;
    std::string family;
    reg_sched::PuzzleSpec spec;
    santa2026::Puzzle verifier_puzzle;
};

struct HubHint {
    u64 d = 0;
    double mdl = 0.0;
    std::string status;  // "exact", "near", "near_mul", "near_div", "absent"
    std::vector<int> targets;
};

struct PuzzleHints {
    std::string id;
    std::vector<u64> atoms;
    std::vector<u64> basis_primes;
    std::vector<HubHint> hubs;
};

inline std::vector<santa2026::Instruction> to_verifier_program(
    const std::vector<reg_sched::Instruction>& prog) {
    std::vector<santa2026::Instruction> out;
    out.reserve(prog.size());
    for (const auto& ins : prog) {
        out.push_back(santa2026::Instruction{
            reg_sched::op_to_char(ins.op),
            static_cast<int>(ins.i),
            static_cast<int>(ins.j),
            static_cast<int>(ins.d)
        });
    }
    return out;
}

inline std::vector<reg_sched::Instruction> to_sched_program(
    const std::vector<santa2026::Instruction>& prog) {
    std::vector<reg_sched::Instruction> out;
    out.reserve(prog.size());
    for (const auto& ins : prog) {
        reg_sched::Op op = reg_sched::Op::Add;
        reg_sched::char_to_op(ins.op, op);
        out.push_back(reg_sched::Instruction{
            op,
            static_cast<uint8_t>(ins.i),
            static_cast<uint8_t>(ins.j),
            static_cast<uint8_t>(ins.d)
        });
    }
    return out;
}

struct VerifiedSolution {
    bool valid = false;
    int ops = std::numeric_limits<int>::max();
    int peak_live = 999;
    std::vector<reg_sched::Instruction> program;
    std::string error;
};

inline VerifiedSolution dual_verify(
    const PuzzleRecord& pz,
    const std::vector<reg_sched::Instruction>& prog) {
    VerifiedSolution out;
    reg_sched::VerifyResult rv = reg_sched::verify_program(
        pz.spec, prog, pz.spec.num_registers, true);
    if (!rv.ok) {
        out.error = "reg_sched: " + rv.error;
        return out;
    }
    auto vprog = to_verifier_program(prog);
    std::string canonical = santa2026::serialize_program(vprog);
    santa2026::VerifyResult sv = santa2026::verify_program_json(
        pz.verifier_puzzle, canonical, true);
    if (!sv.valid) {
        out.error = "verifier.hpp: " + sv.error;
        return out;
    }
    if (sv.peak_live_regs > pz.spec.num_registers) {
        out.error = "peak_live exceeds num_registers";
        return out;
    }
    out.valid = true;
    out.ops = sv.length;
    out.peak_live = sv.peak_live_regs;
    out.program = prog;
    return out;
}

// ============================================================================
// Warm Program DAG Anatomy (Exact Ancestor Cones, Reach Counts, Only-C Sets)
// ============================================================================

struct DagState {
    int n_starts = 0;
    int n_nodes = 0;
    std::vector<u64> vals;
    std::vector<int> pa;
    std::vector<int> pb;
    std::vector<reg_sched::Op> op;
    std::vector<uint8_t> is_start;
    std::vector<uint8_t> is_target;
    std::unordered_map<u64, int> val_to_node;

    // Target metadata (unique sorted targets from puzzle.spec.targets)
    std::vector<u64> targets;
    std::vector<int> target_node;                // target idx -> node id
    std::vector<std::vector<uint8_t>> t_anc;     // [ti][u] = 1 iff u is ancestor of target ti
    std::vector<int> reach_count;                // number of targets reaching node u
    std::vector<int> exclusive_cost;             // number of non-start nodes unique to target ti
    std::vector<std::vector<int>> children;      // node u -> direct consumers

    bool build(const PuzzleRecord& pz, const std::vector<reg_sched::Instruction>& prog) {
        n_starts = static_cast<int>(pz.spec.starting_values.size());
        vals.clear();
        pa.clear();
        pb.clear();
        op.clear();
        is_start.clear();
        is_target.clear();
        val_to_node.clear();

        targets = pz.spec.targets;
        std::sort(targets.begin(), targets.end());
        targets.erase(std::unique(targets.begin(), targets.end()), targets.end());
        std::unordered_set<u64> tset(targets.begin(), targets.end());

        std::array<u64, 64> regs{};
        std::array<int, 64> reg_node{};
        reg_node.fill(-1);

        for (int i = 0; i < n_starts; ++i) {
            u64 v = pz.spec.starting_values[static_cast<size_t>(i)];
            int nid = static_cast<int>(vals.size());
            vals.push_back(v);
            pa.push_back(-1);
            pb.push_back(-1);
            op.push_back(reg_sched::Op::Add);
            is_start.push_back(1);
            is_target.push_back(tset.count(v) ? 1 : 0);
            if (!val_to_node.count(v)) val_to_node[v] = nid;
            regs[static_cast<size_t>(i)] = v;
            reg_node[static_cast<size_t>(i)] = nid;
        }

        for (const auto& ins : prog) {
            if (ins.i >= pz.spec.num_registers || ins.j >= pz.spec.num_registers ||
                ins.d >= pz.spec.num_registers) {
                return false;
            }
            int na = reg_node[ins.i];
            int nb = reg_node[ins.j];
            if (na < 0 || nb < 0) return false;
            u64 v = 0;
            if (!reg_sched::eval_op(ins.op, regs[ins.i], regs[ins.j], pz.spec.value_limit, v)) {
                return false;
            }
            int nid = static_cast<int>(vals.size());
            vals.push_back(v);
            pa.push_back(na);
            pb.push_back(nb);
            op.push_back(ins.op);
            is_start.push_back(0);
            is_target.push_back(tset.count(v) ? 1 : 0);
            if (!val_to_node.count(v)) val_to_node[v] = nid;
            regs[ins.d] = v;
            reg_node[ins.d] = nid;
        }

        n_nodes = static_cast<int>(vals.size());
        children.assign(static_cast<size_t>(n_nodes), {});
        for (int u = n_starts; u < n_nodes; ++u) {
            int a = pa[static_cast<size_t>(u)];
            int b = pb[static_cast<size_t>(u)];
            if (a >= 0) children[static_cast<size_t>(a)].push_back(u);
            if (b >= 0 && b != a) children[static_cast<size_t>(b)].push_back(u);
        }

        const int nT = static_cast<int>(targets.size());
        target_node.assign(static_cast<size_t>(nT), -1);
        t_anc.assign(static_cast<size_t>(nT), std::vector<uint8_t>(static_cast<size_t>(n_nodes), 0));
        reach_count.assign(static_cast<size_t>(n_nodes), 0);

        std::vector<int> stk;
        stk.reserve(static_cast<size_t>(n_nodes));
        for (int ti = 0; ti < nT; ++ti) {
            auto it = val_to_node.find(targets[static_cast<size_t>(ti)]);
            if (it == val_to_node.end()) return false;
            target_node[static_cast<size_t>(ti)] = it->second;
            stk.clear();
            stk.push_back(it->second);
            auto& anc = t_anc[static_cast<size_t>(ti)];
            while (!stk.empty()) {
                int u = stk.back();
                stk.pop_back();
                if (u < 0 || anc[static_cast<size_t>(u)]) continue;
                anc[static_cast<size_t>(u)] = 1;
                if (pa[static_cast<size_t>(u)] >= 0) stk.push_back(pa[static_cast<size_t>(u)]);
                if (pb[static_cast<size_t>(u)] >= 0) stk.push_back(pb[static_cast<size_t>(u)]);
            }
            for (int u = 0; u < n_nodes; ++u) {
                if (anc[static_cast<size_t>(u)]) ++reach_count[static_cast<size_t>(u)];
            }
        }

        exclusive_cost.assign(static_cast<size_t>(nT), 0);
        for (int ti = 0; ti < nT; ++ti) {
            int c = 0;
            const auto& anc = t_anc[static_cast<size_t>(ti)];
            for (int u = n_starts; u < n_nodes; ++u) {
                if (anc[static_cast<size_t>(u)] && reach_count[static_cast<size_t>(u)] == 1) ++c;
            }
            exclusive_cost[static_cast<size_t>(ti)] = c;
        }
        return true;
    }

    // Compute mask of non-start nodes whose ONLY reachable targets lie in `subset_targets`
    std::vector<uint8_t> only_cluster_mask(const std::vector<int>& subset_targets) const {
        const int nT = static_cast<int>(targets.size());
        std::vector<uint8_t> in_sub(static_cast<size_t>(nT), 0);
        for (int ti : subset_targets) {
            if (ti >= 0 && ti < nT) in_sub[static_cast<size_t>(ti)] = 1;
        }
        std::vector<uint8_t> used_outside(static_cast<size_t>(n_nodes), 0);
        for (int ti = 0; ti < nT; ++ti) {
            if (in_sub[static_cast<size_t>(ti)]) continue;
            const auto& anc = t_anc[static_cast<size_t>(ti)];
            for (int u = 0; u < n_nodes; ++u) {
                if (anc[static_cast<size_t>(u)]) used_outside[static_cast<size_t>(u)] = 1;
            }
        }
        std::vector<uint8_t> only_c(static_cast<size_t>(n_nodes), 0);
        for (int u = n_starts; u < n_nodes; ++u) {
            if (reach_count[static_cast<size_t>(u)] > 0 && !used_outside[static_cast<size_t>(u)]) {
                only_c[static_cast<size_t>(u)] = 1;
            }
        }
        return only_c;
    }

    int count_only_cluster(const std::vector<int>& subset_targets) const {
        auto m = only_cluster_mask(subset_targets);
        int cnt = 0;
        for (uint8_t x : m) cnt += x;
        return cnt;
    }

    // Extract deduplicated values kept when stripping `only_c` (includes all starts and all outside-used nodes)
    std::vector<u64> kept_values(const std::vector<uint8_t>& only_c) const {
        std::vector<u64> out;
        out.reserve(static_cast<size_t>(n_nodes));
        std::unordered_set<u64> seen;
        seen.reserve(static_cast<size_t>(n_nodes) * 2);
        for (int u = 0; u < n_nodes; ++u) {
            if (is_start[static_cast<size_t>(u)] ||
                (reach_count[static_cast<size_t>(u)] > 0 && !only_c[static_cast<size_t>(u)])) {
                if (seen.insert(vals[static_cast<size_t>(u)]).second) {
                    out.push_back(vals[static_cast<size_t>(u)]);
                }
            }
        }
        return out;
    }
};

// ============================================================================
// Schedule & Dual-Verify Candidate Value Set (Strict <= num_registers)
// ============================================================================

inline VerifiedSolution schedule_and_verify_values(
    const PuzzleRecord& pz,
    const std::vector<u64>& raw_vals,
    int current_best_ops,
    int current_best_peak,
    u64 seed,
    bool allow_thorough_if_better = true) {
    // Deduplicate values while ensuring all starts are present
    std::vector<u64> uniq;
    uniq.reserve(raw_vals.size() + pz.spec.starting_values.size());
    std::unordered_set<u64> seen;
    seen.reserve((raw_vals.size() + 16) * 2);
    for (u64 s : pz.spec.starting_values) {
        if (seen.insert(s).second) uniq.push_back(s);
    }
    for (u64 v : raw_vals) {
        if (v >= 1 && v <= pz.spec.value_limit && seen.insert(v).second) {
            uniq.push_back(v);
        }
    }
    // Check all targets present
    for (u64 t : pz.spec.targets) {
        if (!seen.count(t)) {
            VerifiedSolution bad;
            bad.error = "missing target in candidate value set";
            return bad;
        }
    }

    // Fast schedule attempt first
    reg_sched::ScheduleOptions fast_opts;
    fast_opts.mode = reg_sched::Mode::Fast;
    fast_opts.target_registers = pz.spec.num_registers;
    fast_opts.early_stop_at_target = true;
    fast_opts.allow_cross_recipes = true;
    fast_opts.prune_dead_nodes = true;
    fast_opts.minimize_peak_strictly = false;
    fast_opts.max_recomputations = 0;
    fast_opts.time_budget_ms = 25.0;
    fast_opts.seed = seed;
    fast_opts.verify = true;

    reg_sched::ScheduleResult sr = reg_sched::schedule_value_set(pz.spec, uniq, fast_opts);
    if (sr.feasible && sr.valid_program) {
        int cand_ops = static_cast<int>(sr.program.size());
        if (cand_ops < current_best_ops ||
            (cand_ops == current_best_ops && sr.peak_registers < current_best_peak)) {
            return dual_verify(pz, sr.program);
        }
    }

    // If Fast gave a valid program with strictly fewer ops (even if peak > 48), try Thorough compaction!
    const int est_ops = sr.valid_program ? static_cast<int>(sr.program.size())
                                         : static_cast<int>(uniq.size() - pz.spec.starting_values.size());
    if (allow_thorough_if_better && est_ops < current_best_ops && (!sr.feasible || sr.peak_registers > pz.spec.num_registers)) {
        reg_sched::ScheduleOptions th_opts;
        th_opts.mode = reg_sched::Mode::Thorough;
        th_opts.target_registers = pz.spec.num_registers;
        th_opts.early_stop_at_target = true;
        th_opts.allow_cross_recipes = true;
        th_opts.prune_dead_nodes = true;
        th_opts.minimize_peak_strictly = true;
        th_opts.max_recomputations = (est_ops + 1 < current_best_ops) ? 1 : 0;
        th_opts.time_budget_ms = 140.0;
        th_opts.seed = seed ^ 0x517cc1b727220a95ULL;
        th_opts.verify = true;

        reg_sched::ScheduleResult sr2 = reg_sched::schedule_value_set(pz.spec, uniq, th_opts);
        if (sr2.feasible && sr2.valid_program) {
            int cand_ops = static_cast<int>(sr2.program.size());
            if (cand_ops < current_best_ops ||
                (cand_ops == current_best_ops && sr2.peak_registers < current_best_peak)) {
                return dual_verify(pz, sr2.program);
            }
        }
    }

    VerifiedSolution none;
    none.error = sr.feasible ? "no improvement" : sr.error;
    return none;
}

// ============================================================================
// Fast Exact/Greedy Value Synthesizer over a Zero-Cost Base Set
// ============================================================================

struct FastSynth {
    u64 limit = 0;
    std::vector<u64> base;
    std::unordered_set<u64> base_set;
    // Compact subset of base used for O(K^2) D1 table (keeps runtime < 0.2ms!)
    std::vector<u64> d1_seeds;
    std::unordered_map<u64, std::pair<u64, u64>> d1_map;  // val -> (parent_a, parent_b) (reconstructible!)
    std::vector<u64> small_base;                          // base values <= 4096

    void init(const std::vector<u64>& base_vals, u64 value_limit, size_t max_d1_seeds = 72) {
        limit = value_limit;
        base.clear();
        base_set.clear();
        small_base.clear();
        base.reserve(base_vals.size());
        base_set.reserve(base_vals.size() * 2 + 16);
        for (u64 v : base_vals) {
            if (v >= 1 && v <= limit && base_set.insert(v).second) {
                base.push_back(v);
                if (v <= 4096) small_base.push_back(v);
            }
        }
        std::sort(base.begin(), base.end());
        std::sort(small_base.begin(), small_base.end());

        // Select diverse d1_seeds: all small values + uniformly spaced larger values
        d1_seeds.clear();
        if (base.size() <= max_d1_seeds) {
            d1_seeds = base;
        } else {
            size_t take_small = std::min(small_base.size(), max_d1_seeds * 2 / 3);
            for (size_t i = 0; i < take_small; ++i) d1_seeds.push_back(small_base[i]);
            size_t rem = max_d1_seeds - d1_seeds.size();
            size_t rest_n = base.size() - take_small;
            for (size_t k = 0; k < rem && rest_n > 0; ++k) {
                size_t idx = take_small + (k * rest_n) / rem;
                d1_seeds.push_back(base[idx]);
            }
        }

        d1_map.clear();
        d1_map.reserve(d1_seeds.size() * d1_seeds.size() * 2 + 64);
        // Unit value 1 is always 1 op via x / x if not already in base
        if (!base_set.count(1ULL) && !base.empty()) {
            d1_map[1ULL] = {base[0], base[0]};
        }
        const size_t K = d1_seeds.size();
        for (size_t i = 0; i < K; ++i) {
            u64 a = d1_seeds[i];
            for (size_t j = i; j < K; ++j) {
                u64 b = d1_seeds[j];
                u64 v = 0;
                if (safe_add(a, b, limit, v) && !base_set.count(v)) d1_map.try_emplace(v, a, b);
                if (safe_mul(a, b, limit, v) && !base_set.count(v)) d1_map.try_emplace(v, a, b);
                if (b > a && safe_sub(b, a, limit, v) && !base_set.count(v)) d1_map.try_emplace(v, b, a);
                if (b > a && safe_div(b, a, limit, v) && !base_set.count(v)) d1_map.try_emplace(v, b, a);
            }
        }
    }

    // Add a newly synthesized value to base dynamically (updates base_set + fast incremental D1 with small_base)
    void add_value(u64 v) {
        if (v < 1 || v > limit || !base_set.insert(v).second) return;
        base.push_back(v);
        if (v <= 4096) small_base.push_back(v);
        d1_map.erase(v);
        const size_t K = std::min<size_t>(d1_seeds.size(), 64);
        for (size_t i = 0; i < K; ++i) {
            u64 a = d1_seeds[i];
            u64 out = 0;
            if (safe_add(v, a, limit, out) && !base_set.count(out)) d1_map.try_emplace(out, v, a);
            if (safe_mul(v, a, limit, out) && !base_set.count(out)) d1_map.try_emplace(out, v, a);
            if (v > a && safe_sub(v, a, limit, out) && !base_set.count(out)) d1_map.try_emplace(out, v, a);
            if (a > v && safe_sub(a, v, limit, out) && !base_set.count(out)) d1_map.try_emplace(out, a, v);
            if (v > a && safe_div(v, a, limit, out) && !base_set.count(out)) d1_map.try_emplace(out, v, a);
            if (a > v && safe_div(a, v, limit, out) && !base_set.count(out)) d1_map.try_emplace(out, a, v);
        }
        if (d1_seeds.size() < 96) d1_seeds.push_back(v);
    }

    // Exact 0-, 1-, or 2-op check returning required new values (empty if 0 ops, size 1 or 2 if found)
    bool synth_le2(u64 target, std::vector<u64>& out_vals) const {
        out_vals.clear();
        if (target < 1 || target > limit) return false;
        if (base_set.count(target)) return true;

        // 1-op check: direct in d1_map OR scan full base (handles non-d1_seeds!)
        if (d1_map.count(target)) {
            out_vals.push_back(target);
            return true;
        }
        for (u64 a : base) {
            if (target > a && base_set.count(target - a)) {
                out_vals.push_back(target);
                return true;
            }
            if (a > target && base_set.count(a - target)) {
                out_vals.push_back(target);
                return true;
            }
            if (a > 1 && target % a == 0 && base_set.count(target / a)) {
                out_vals.push_back(target);
                return true;
            }
            u64 prod = 0;
            if (safe_mul(target, a, limit, prod) && base_set.count(prod)) {
                out_vals.push_back(target);
                return true;
            }
        }

        // 2-op check: target = h op b or b op h where h in d1_map, b in base
        auto check_h = [&](u64 h) -> bool {
            if (h >= 1 && h <= limit && d1_map.count(h)) {
                out_vals.push_back(h);
                out_vals.push_back(target);
                return true;
            }
            return false;
        };
        for (u64 b : base) {
            if (target > b && check_h(target - b)) return true;
            u64 s = 0;
            if (safe_add(target, b, limit, s) && check_h(s)) return true;
            if (b > target && check_h(b - target)) return true;
            if (b > 1 && target % b == 0 && check_h(target / b)) return true;
            u64 p = 0;
            if (b > 1 && safe_mul(target, b, limit, p) && check_h(p)) return true;
            if (b > target && b % target == 0 && check_h(b / target)) return true;
        }
        return false;
    }

    // General synthesizer (0..max_cost ops) returning ordered new values derivable from base.
    // Tries exact <=2, exact 3-op (factor/div/shift), and recursive addition-multiplication-division chain.
    bool synth(u64 target, std::vector<u64>& out_vals, int max_cost = 10, int depth = 0) const {
        out_vals.clear();
        if (target < 1 || target > limit || max_cost < 0) return false;
        if (base_set.count(target)) return true;
        if (max_cost == 0) return false;

        if (synth_le2(target, out_vals)) {
            return static_cast<int>(out_vals.size()) <= max_cost;
        }
        if (max_cost <= 2 || depth >= 5) return false;

        std::vector<u64> best;
        int best_cost = max_cost + 1;

        auto try_candidate = [&](const std::vector<u64>& cand) {
            if (cand.empty()) return;
            if (static_cast<int>(cand.size()) < best_cost) {
                best = cand;
                best_cost = static_cast<int>(cand.size());
            }
        };

        auto merge_paths = [&](const std::vector<u64>& p1, const std::vector<u64>& p2, u64 final_v) {
            std::vector<u64> res;
            res.reserve(p1.size() + p2.size() + 1);
            std::unordered_set<u64> seen(base_set.begin(), base_set.end());
            for (u64 v : p1) if (seen.insert(v).second) res.push_back(v);
            for (u64 v : p2) if (seen.insert(v).second) res.push_back(v);
            if (seen.insert(final_v).second) res.push_back(final_v);
            return res;
        };

        // Strategy A: Exact-1-step from a base value b (target = b*q ± r, or (target*b) via exact div, or target = near ± diff)
        // 1) Nearest existing base value v: target = v ± |target - v|
        {
            auto it = std::lower_bound(base.begin(), base.end(), target);
            std::array<u64, 2> nears{0, 0};
            int nn = 0;
            if (it != base.end()) nears[nn++] = *it;
            if (it != base.begin()) nears[nn++] = *std::prev(it);
            for (int k = 0; k < nn; ++k) {
                u64 nv = nears[static_cast<size_t>(k)];
                u64 diff = (target > nv) ? (target - nv) : (nv - target);
                if (diff > 0 && diff < target) {
                    std::vector<u64> sub;
                    if (synth_le2(diff, sub) && static_cast<int>(sub.size()) + 1 < best_cost) {
                        sub.push_back(target);
                        try_candidate(sub);
                    }
                }
            }
        }

        // 2) Exact division from a multiple in base or D1: target = M / d (d in small_base)
        for (u64 d : small_base) {
            if (d <= 1 || d > 64) continue;
            u64 mul = 0;
            if (!safe_mul(target, d, limit, mul)) continue;
            std::vector<u64> sub;
            if (synth_le2(mul, sub) && static_cast<int>(sub.size()) + 1 < best_cost) {
                sub.push_back(target);
                try_candidate(sub);
            }
        }

        // 3) Quotient + signed remainder from base values b (especially large/medium b!)
        {
            std::vector<u64> cand_bs;
            cand_bs.reserve(48);
            // Collect base values near sqrt(target) and near target/small
            u64 sq = isqrt64(target);
            auto it_sq = std::lower_bound(base.begin(), base.end(), sq);
            for (int delta = -8; delta <= 8; ++delta) {
                i64 idx = static_cast<i64>(it_sq - base.begin()) + delta;
                if (idx >= 0 && idx < static_cast<i64>(base.size())) {
                    cand_bs.push_back(base[static_cast<size_t>(idx)]);
                }
            }
            for (size_t i = 0; i < base.size() && i < 20; ++i) cand_bs.push_back(base[i]);
            if (base.size() > 20) {
                for (size_t i = base.size() - std::min<size_t>(16, base.size()); i < base.size(); ++i) {
                    cand_bs.push_back(base[i]);
                }
            }
            std::sort(cand_bs.begin(), cand_bs.end());
            cand_bs.erase(std::unique(cand_bs.begin(), cand_bs.end()), cand_bs.end());

            for (u64 b : cand_bs) {
                if (b < 2 || b >= target) continue;
                auto [q, r] = signed_mod(target, b);
                if (q == 0) continue;
                u64 qb = 0;
                if (!safe_mul(q, b, limit, qb)) continue;
                u64 ar = static_cast<u64>(r >= 0 ? r : -r);

                std::vector<u64> pq, pr;
                bool ok_q = synth_le2(q, pq);
                if (!ok_q && best_cost >= 5 && q < target && depth < 3) {
                    ok_q = synth(q, pq, std::min(4, best_cost - 3), depth + 1);
                }
                if (!ok_q) continue;
                if (ar == 0) {
                    if (static_cast<int>(pq.size()) + 1 < best_cost) {
                        pq.push_back(target);
                        try_candidate(pq);
                    }
                } else {
                    int rem_bud = best_cost - static_cast<int>(pq.size()) - 3;
                    if (rem_bud < 0) continue;
                    bool ok_r = synth_le2(ar, pr);
                    if (!ok_r && rem_bud >= 3 && ar < target && depth < 3) {
                        ok_r = synth(ar, pr, std::min(3, rem_bud), depth + 1);
                    }
                    if (ok_r) {
                        auto merged = merge_paths(pq, pr, qb);
                        if (!base_set.count(target)) merged.push_back(target);
                        if (static_cast<int>(merged.size()) < best_cost) {
                            try_candidate(merged);
                        }
                    }
                }
            }
        }

        // 4) Factor-tree split for composite targets (especially smooth/hub values!)
        if (best_cost > 3 && target >= 16) {
            auto facs = factorize_u64(target);
            if (facs.size() >= 2 || (facs.size() == 1 && facs[0].second >= 2)) {
                // Build balanced split f1 * f2 = target
                std::vector<u64> primes;
                for (auto [p, e] : facs) {
                    for (int k = 0; k < e; ++k) primes.push_back(p);
                }
                u64 f1 = 1, f2 = 1;
                for (auto it = primes.rbegin(); it != primes.rend(); ++it) {
                    if (f1 <= f2) f1 *= *it;
                    else f2 *= *it;
                }
                if (f1 > 1 && f2 > 1) {
                    std::vector<u64> p1, p2;
                    int half_bud = std::min(5, best_cost - 2);
                    if (synth(f1, p1, half_bud, depth + 1)) {
                        int rem_bud = best_cost - static_cast<int>(p1.size()) - 2;
                        if (rem_bud >= 0 && synth(f2, p2, rem_bud, depth + 1)) {
                            auto merged = merge_paths(p1, p2, target);
                            try_candidate(merged);
                        }
                    }
                }
            }
        }

        // 5) Binary addition/doubling chain fallback (guaranteed to succeed if max_cost allows)
        if (best_cost > max_cost && !base.empty()) {
            // Find largest base value <= target or power-of-2 chain from 1
            std::vector<u64> chain;
            std::unordered_set<u64> cur = base_set;
            auto emit = [&](u64 v) {
                if (cur.insert(v).second) chain.push_back(v);
            };
            if (!cur.count(1ULL)) emit(1ULL);  // base[0] / base[0]
            // Build binary bits of target from MSB
            int bits = bit_length64(target);
            u64 acc = 1ULL;
            for (int b = bits - 2; b >= 0; --b) {
                acc <<= 1;
                emit(acc);
                if ((target >> b) & 1ULL) {
                    acc += 1ULL;
                    emit(acc);
                }
            }
            if (static_cast<int>(chain.size()) <= max_cost) {
                try_candidate(chain);
            }
        }

        if (best_cost <= max_cost) {
            out_vals = std::move(best);
            return true;
        }
        return false;
    }
};

}  // namespace struct_lns
