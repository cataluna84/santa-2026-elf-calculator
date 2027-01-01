#pragma once

#include "reg_sched.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <queue>
#include <string>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace sos_drag {

using reg_sched::FixedDag;
using reg_sched::Instruction;
using reg_sched::Op;
using reg_sched::PuzzleSpec;
using reg_sched::Recipe;
using reg_sched::ScheduleResult;
using reg_sched::ValueGraph;
using reg_sched::VerifyResult;
using reg_sched::eval_op;
using reg_sched::u128;

struct Options {
    int target_registers = 48;
    int window_width = 15;             // Exact SOS-DP window width (12..15)
    int dp_max_passes = 30;            // Peak-first DP passes per round
    int dp_windows_per_pass = 32;      // Max windows evaluated per DP pass
    int alt_rounds = 4;                // Alternating Stage A <-> Stage B rounds
    int sa_iters_per_round = 12000;    // Stage A subcone-dragging SA iterations per round
    int num_init_restarts = 6;         // Diverse initial orders before Stage A+B
    bool enable_stage_c_recipes = true;
    bool enable_stage_c_regroup = true;
    int stage_c_rounds = 200;          // Regrouping + cross-recipe trials
    int max_recomputations = 0;        // Bounded recomputation fallback (ONLY if raw_len + k < incumbent_len)
    int incumbent_len = 0;             // If > 0, recomputation only allowed when new_len < incumbent_len
    bool stop_at_target = false;       // false => continue compacting below 48 toward <= 40
    double time_budget_ms = 2500.0;
    uint64_t seed = 0x9e3779b97f4a7c15ULL;
    bool verify = true;
    bool check_competition_limits = true;
};

struct CompactionResult {
    bool feasible = false;
    bool valid_program = false;
    bool verified = false;
    int orig_len = 0;
    int orig_peak = 0;
    int final_len = 0;
    int final_peak = 0;
    int stage_a_peak = 0;
    int stage_b_peak = 0;
    int stage_c_peak = 0;
    int recomps_used = 0;
    int dp_windows_solved = 0;
    int dp_improvements = 0;
    int regroup_accepted = 0;
    int recipe_swaps_accepted = 0;
    double elapsed_ms = 0.0;
    std::vector<Instruction> program;
    std::vector<int> topo_order;
    std::string error;
};

namespace detail {

using Clock = std::chrono::steady_clock;

inline double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

inline uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed = 1) : s(seed ? seed : 0x9e3779b97f4a7c15ULL) {}
    inline uint64_t next_u64() { s = splitmix64(s); return s; }
    inline int below(int n) { return n <= 1 ? 0 : static_cast<int>(next_u64() % static_cast<uint64_t>(n)); }
    inline double u01() { return (next_u64() >> 11) * (1.0 / 9007199254740992.0); }
};

// Exact backward liveness matching src/verifier.py::_compute_liveness_diagnostics
inline int compute_exact_backward_peak_live(const std::vector<Instruction>& prog) {
    const int n = static_cast<int>(prog.size());
    if (n == 0) return 0;
    std::array<uint8_t, 256> live{};
    int live_cnt = 0;
    int peak = 0;
    for (int t = n - 1; t >= 0; --t) {
        const auto& ins = prog[t];
        const bool d_live = (live[ins.d] != 0);
        const int write_width = d_live ? live_cnt : (live_cnt + 1);
        if (write_width > peak) peak = write_width;
        if (d_live) {
            live[ins.d] = 0;
            --live_cnt;
        }
        if (!live[ins.i]) { live[ins.i] = 1; ++live_cnt; }
        if (!live[ins.j]) { live[ins.j] = 1; ++live_cnt; }
        if (live_cnt > peak) peak = live_cnt;
    }
    return peak;
}

// Weight table for 16^max(0, live - base_r) using exact 128-bit integer arithmetic.
// Safe for r <= base_r + 27 and M <= 4096 (4096 * 2^108 = 2^120 < 2^128).
struct WeightTable {
    int base_r = 34;
    std::array<u128, 256> w{};

    void init(int ref_max_r) {
        base_r = (ref_max_r > 61) ? (ref_max_r - 27) : 34;
        for (int r = 0; r < 256; ++r) {
            int d = r - base_r;
            if (d <= 0) {
                w[r] = static_cast<u128>(1);
            } else if (d <= 27) {
                w[r] = static_cast<u128>(1) << (4 * d);
            } else {
                w[r] = static_cast<u128>(1) << 108;
            }
        }
    }

    inline u128 operator[](int r) const {
        return w[std::clamp(r, 0, 255)];
    }
};

struct CompactDag {
    int N = 0;
    int M = 0; // active non-start nodes
    std::vector<uint64_t> values;
    std::vector<uint8_t> is_start;
    std::vector<uint8_t> is_target;
    std::vector<uint8_t> active;
    std::vector<uint8_t> any_unit;
    std::vector<int> pred_a;
    std::vector<int> pred_b;
    std::vector<Op> op;
    std::vector<int> in_deg;
    std::vector<int> out_deg;
    std::vector<std::vector<int>> children;
    std::vector<int> su_num;
    std::vector<int> depth;
    std::vector<int> height;
    std::vector<int> start_node_ids;
};

inline CompactDag build_compact_dag(const FixedDag& dag, bool prune_dead = true) {
    CompactDag cd;
    cd.N = dag.num_nodes;
    cd.values = dag.values;
    cd.start_node_ids = dag.start_node_ids;
    cd.is_start.assign(cd.N, 0);
    cd.is_target.assign(cd.N, 0);
    cd.any_unit.assign(cd.N, 0);
    cd.pred_a = dag.pred_a;
    cd.pred_b = dag.pred_b;
    cd.op = dag.op;
    for (int i = 0; i < cd.N; ++i) {
        cd.is_start[i] = dag.is_start[i] ? 1 : 0;
        cd.is_target[i] = dag.is_target[i] ? 1 : 0;
        cd.any_unit[i] = (i < static_cast<int>(dag.any_defined_unit.size()) && dag.any_defined_unit[i]) ? 1 : 0;
    }

    cd.active.assign(cd.N, prune_dead ? 0 : 1);
    if (prune_dead) {
        std::vector<int> st;
        for (int i = 0; i < cd.N; ++i) {
            if (cd.is_target[i]) {
                cd.active[i] = 1;
                st.push_back(i);
            }
        }
        while (!st.empty()) {
            int u = st.back();
            st.pop_back();
            if (cd.is_start[u] || cd.any_unit[u]) continue;
            int a = cd.pred_a[u], b = cd.pred_b[u];
            if (a >= 0 && !cd.active[a]) { cd.active[a] = 1; st.push_back(a); }
            if (b >= 0 && !cd.active[b]) { cd.active[b] = 1; st.push_back(b); }
        }
    }
    for (int i = 0; i < cd.N; ++i) {
        if (cd.is_start[i]) cd.active[i] = 1;
    }

    cd.in_deg.assign(cd.N, 0);
    cd.out_deg.assign(cd.N, 0);
    cd.children.assign(cd.N, {});
    cd.M = 0;
    for (int u = 0; u < cd.N; ++u) {
        if (!cd.active[u] || cd.is_start[u]) continue;
        cd.M++;
        if (cd.any_unit[u]) continue;
        int a = cd.pred_a[u], b = cd.pred_b[u];
        if (a >= 0) {
            cd.children[a].push_back(u);
            cd.out_deg[a]++;
            cd.in_deg[u]++;
        }
        if (b >= 0 && b != a) {
            cd.children[b].push_back(u);
            cd.out_deg[b]++;
            cd.in_deg[u]++;
        }
    }

    // Topological metrics
    cd.su_num.assign(cd.N, 1);
    cd.depth.assign(cd.N, 0);
    cd.height.assign(cd.N, 0);
    std::vector<int> rem(cd.N, 0);
    std::vector<int> topo;
    topo.reserve(cd.N);
    for (int u = 0; u < cd.N; ++u) {
        if (!cd.active[u]) continue;
        if (cd.is_start[u] || cd.any_unit[u]) {
            topo.push_back(u);
        } else {
            rem[u] = cd.in_deg[u];
            if (rem[u] == 0) topo.push_back(u);
        }
    }
    for (size_t qi = 0; qi < topo.size(); ++qi) {
        int u = topo[qi];
        if (!cd.is_start[u] && !cd.any_unit[u]) {
            int a = cd.pred_a[u], b = cd.pred_b[u];
            if (a >= 0 && b >= 0) {
                cd.depth[u] = std::max(cd.depth[a], cd.depth[b]) + 1;
                if (a == b) cd.su_num[u] = cd.su_num[a];
                else {
                    int s1 = cd.su_num[a], s2 = cd.su_num[b];
                    cd.su_num[u] = (s1 == s2) ? (s1 + 1) : std::max(s1, s2);
                }
            }
        } else if (cd.any_unit[u]) {
            cd.depth[u] = 1;
        }
        for (int c : cd.children[u]) {
            if (--rem[c] == 0) topo.push_back(c);
        }
    }
    for (int i = static_cast<int>(topo.size()) - 1; i >= 0; --i) {
        int u = topo[i];
        int h = 0;
        for (int c : cd.children[u]) h = std::max(h, cd.height[c] + 1);
        cd.height[u] = h;
    }
    return cd;
}

inline bool is_dag_acyclic(const CompactDag& cd, std::vector<int>* out_topo = nullptr) {
    std::vector<int> rem(cd.N, 0);
    std::vector<int> q;
    q.reserve(cd.N);
    for (int u = 0; u < cd.N; ++u) {
        if (!cd.active[u]) continue;
        if (cd.is_start[u]) q.push_back(u);
        else if (cd.any_unit[u] || cd.in_deg[u] == 0) q.push_back(u);
        else rem[u] = cd.in_deg[u];
    }
    if (out_topo) {
        out_topo->clear();
        out_topo->reserve(cd.M);
    }
    int non_starts = 0;
    for (size_t qi = 0; qi < q.size(); ++qi) {
        int u = q[qi];
        if (!cd.is_start[u]) {
            non_starts++;
            if (out_topo) out_topo->push_back(u);
        }
        for (int c : cd.children[u]) {
            if (--rem[c] == 0) q.push_back(c);
        }
    }
    return non_starts == cd.M;
}

struct OrderEval {
    int peak = 0;
    u128 score = 0;
    std::vector<int> live_step; // length M: exact reg_need at step t
    std::vector<int> birth;     // length N: -1 for start, 0..M-1 for non-start, -2 inactive
    std::vector<int> death;     // length N: last step reading node (-1 unused start, birth if sink)
};

// Fast reusable workspace for O(M) exact evaluation
struct EvalScratch {
    std::vector<int> rem_uses;
    std::vector<int> live_step;
    std::vector<int> birth;
    std::vector<int> death;

    inline std::pair<int, u128> eval_fast(const CompactDag& cd,
                                          const std::vector<int>& ord,
                                          const WeightTable& wt) {
        const int M = static_cast<int>(ord.size());
        rem_uses.assign(cd.out_deg.begin(), cd.out_deg.end());
        int live = 0;
        for (int u = 0; u < cd.N; ++u) {
            if (cd.is_start[u] && rem_uses[u] > 0) ++live;
        }
        int peak = 0;
        u128 sc = 0;
        for (int t = 0; t < M; ++t) {
            const int u = ord[t];
            int kills = 0;
            if (!cd.any_unit[u]) {
                const int a = cd.pred_a[u];
                const int b = cd.pred_b[u];
                if (a >= 0 && --rem_uses[a] == 0) ++kills;
                if (b >= 0 && b != a && --rem_uses[b] == 0) ++kills;
            }
            const int rn = live + (kills == 0 ? 1 : 0);
            if (rn > peak) peak = rn;
            sc += wt[rn];
            live = live - kills + (rem_uses[u] > 0 ? 1 : 0);
        }
        return {peak, sc};
    }

    inline OrderEval eval_full(const CompactDag& cd,
                               const std::vector<int>& ord,
                               const WeightTable& wt) {
        OrderEval ev;
        const int M = static_cast<int>(ord.size());
        ev.live_step.resize(M, 0);
        ev.birth.assign(cd.N, -2);
        ev.death.assign(cd.N, -2);
        rem_uses.assign(cd.out_deg.begin(), cd.out_deg.end());

        int live = 0;
        for (int u = 0; u < cd.N; ++u) {
            if (cd.is_start[u]) {
                ev.birth[u] = -1;
                ev.death[u] = -1;
                if (rem_uses[u] > 0) ++live;
            }
        }
        int peak = 0;
        u128 sc = 0;
        for (int t = 0; t < M; ++t) {
            const int u = ord[t];
            ev.birth[u] = t;
            ev.death[u] = t;
            int kills = 0;
            if (!cd.any_unit[u]) {
                const int a = cd.pred_a[u];
                const int b = cd.pred_b[u];
                if (a >= 0) {
                    ev.death[a] = t;
                    if (--rem_uses[a] == 0) ++kills;
                }
                if (b >= 0 && b != a) {
                    ev.death[b] = t;
                    if (--rem_uses[b] == 0) ++kills;
                }
            }
            const int rn = live + (kills == 0 ? 1 : 0);
            ev.live_step[t] = rn;
            if (rn > peak) peak = rn;
            sc += wt[rn];
            live = live - kills + (rem_uses[u] > 0 ? 1 : 0);
        }
        ev.peak = peak;
        ev.score = sc;
        return ev;
    }
};

inline bool lex_better(int pk1, u128 sc1, int pk2, u128 sc2) {
    return (pk1 != pk2) ? (pk1 < pk2) : (sc1 < sc2);
}

// ============================================================================
// Exact Register Allocator (matches src/verifier.py backward liveness exactly)
// ============================================================================

inline ScheduleResult allocate_registers_exact(const PuzzleSpec& spec,
                                               const FixedDag& dag,
                                               const std::vector<int>& order,
                                               int target_registers = 48,
                                               bool verify = true,
                                               bool check_competition_limits = true) {
    ScheduleResult res;
    const int N = dag.num_nodes;
    const int m = static_cast<int>(dag.start_node_ids.size());

    std::vector<int> rem_uses(N, 0);
    for (int u : order) {
        if (u < 0 || u >= N || dag.is_start[u]) {
            res.error = "invalid node in topological order";
            return res;
        }
        bool is_unit = (u < static_cast<int>(dag.any_defined_unit.size()) && dag.any_defined_unit[u]);
        if (!is_unit) {
            int a = dag.pred_a[u], b = dag.pred_b[u];
            if (a < 0 || b < 0 || a >= N || b >= N) {
                res.error = "missing operand in FixedDag";
                return res;
            }
            rem_uses[a]++;
            if (b != a) rem_uses[b]++;
        }
    }

    std::vector<int> reg_of(N, -1);
    int alloc_cap = std::max(target_registers, m + 32);
    std::vector<uint8_t> busy(alloc_cap, 0);
    std::vector<uint8_t> defined(alloc_cap, 0);

    int live = 0;
    for (int k = 0; k < m; ++k) {
        defined[k] = 1;
        int snode = dag.start_node_ids[k];
        // Deduplicate starting_values: first register holding snode owns it; duplicates remain free!
        if (snode >= 0 && reg_of[snode] < 0 && rem_uses[snode] > 0) {
            reg_of[snode] = k;
            busy[k] = 1;
            live++;
        }
    }

    int peak = 0;
    res.program.reserve(order.size());

    for (size_t step = 0; step < order.size(); ++step) {
        int u = order[step];
        bool is_unit = (u < static_cast<int>(dag.any_defined_unit.size()) && dag.any_defined_unit[u]);

        int ri = 0, rj = 0;
        int kills = 0;
        int freed1 = -1, freed2 = -1;

        if (is_unit) {
            // Read an ALREADY-LIVE register if possible so backward liveness never extends a dead register!
            int live_r = -1;
            for (int r = 0; r < static_cast<int>(busy.size()); ++r) {
                if (busy[r]) { live_r = r; break; }
            }
            if (live_r < 0) {
                if (m == 0) {
                    res.error = "cannot synthesize unit 1 without defined register";
                    return res;
                }
                live_r = 0;
            }
            ri = live_r;
            rj = live_r;
        } else {
            int a = dag.pred_a[u], b = dag.pred_b[u];
            ri = reg_of[a];
            rj = reg_of[b];
            if (ri < 0 || rj < 0) {
                res.error = "topological order violated: operand not in register";
                return res;
            }
            if (--rem_uses[a] == 0) {
                busy[ri] = 0;
                freed1 = ri;
                kills++;
            }
            if (b != a && --rem_uses[b] == 0) {
                busy[rj] = 0;
                freed2 = rj;
                kills++;
            }
        }

        const int reg_need = live + (kills == 0 ? 1 : 0);
        if (reg_need > peak) peak = reg_need;

        int d = -1;
        if (freed1 >= 0 && !busy[freed1]) d = freed1;
        else if (freed2 >= 0 && !busy[freed2]) d = freed2;
        else {
            for (int r = 0; r < static_cast<int>(busy.size()); ++r) {
                if (!busy[r]) { d = r; break; }
            }
            if (d < 0) {
                d = static_cast<int>(busy.size());
                busy.resize(d + 32, 0);
                defined.resize(d + 32, 0);
            }
        }

        if (ri >= 256 || rj >= 256 || d >= 256) {
            res.peak_registers = peak;
            res.num_instructions = static_cast<int>(order.size());
            res.error = "peak registers exceeds 255";
            return res;
        }

        res.program.push_back({dag.op[u], static_cast<uint8_t>(ri),
                               static_cast<uint8_t>(rj), static_cast<uint8_t>(d)});
        defined[d] = 1;

        if (rem_uses[u] > 0) {
            reg_of[u] = d;
            busy[d] = 1;
            live = live - kills + 1;
        } else {
            live = live - kills;
        }
    }

    const int exact_bw_peak = compute_exact_backward_peak_live(res.program);
    const int max_reg_needed = std::max({m, peak, exact_bw_peak});
    res.peak_registers = exact_bw_peak;
    res.num_instructions = static_cast<int>(res.program.size());
    res.topo_order = order;
    res.feasible = (exact_bw_peak <= target_registers && max_reg_needed <= target_registers);
    res.valid_program = true;

    if (verify) {
        int verify_regs = res.feasible ? target_registers : std::max(target_registers, max_reg_needed);
        VerifyResult vr = reg_sched::verify_program(spec, res.program, verify_regs,
                                                    res.feasible && check_competition_limits);
        res.verified = vr.ok;
        if (!vr.ok) {
            res.valid_program = false;
            res.feasible = false;
            res.error = "verification failed: " + vr.error;
        }
    }
    return res;
}

// ============================================================================
// Diverse Initial Topological Order Generators (Dominance-Cascade Priority)
// ============================================================================

inline std::vector<int> generate_priority_order(const CompactDag& cd,
                                                int mode,
                                                Rng& rng) {
    std::vector<int> rem_deps(cd.N, 0);
    std::vector<int> rem_uses = cd.out_deg;
    std::vector<int> ready;
    ready.reserve(cd.M);
    std::vector<int> ord;
    ord.reserve(cd.M);

    int live = 0;
    for (int u = 0; u < cd.N; ++u) {
        if (!cd.active[u]) continue;
        if (cd.is_start[u]) {
            if (rem_uses[u] > 0) ++live;
        } else {
            rem_deps[u] = cd.in_deg[u];
            if (cd.any_unit[u]) {
                ready.push_back(u);
            } else {
                int a = cd.pred_a[u], b = cd.pred_b[u];
                if (a >= 0 && cd.is_start[a]) --rem_deps[u];
                if (b >= 0 && b != a && cd.is_start[b]) --rem_deps[u];
                if (rem_deps[u] == 0) ready.push_back(u);
            }
        }
    }

    int cur_peak = live;
    std::vector<double> noise(cd.N, 0.0);
    if (mode >= 3) {
        for (int u = 0; u < cd.N; ++u) noise[u] = (rng.u01() - 0.5) * (mode == 3 ? 0.8 : 2.5);
    }

    auto kills_of = [&](int u) -> int {
        if (cd.any_unit[u]) return 0;
        int k = 0;
        int a = cd.pred_a[u], b = cd.pred_b[u];
        if (a >= 0 && rem_uses[a] == 1) ++k;
        if (b >= 0 && b != a && rem_uses[b] == 1) ++k;
        return k;
    };

    while (!ready.empty()) {
        int best_idx = 0;
        double best_sc = -1e18;
        for (int i = 0; i < static_cast<int>(ready.size()); ++i) {
            const int u = ready[i];
            const int k = kills_of(u);
            const bool is_sink = (cd.out_deg[u] == 0);
            double sc = 0.0;
            // Provably strong dominance tiers
            if (k == 2 && is_sink) sc = 1e6;
            else if (k == 1 && is_sink) sc = 8e5;
            else if (k == 2) sc = 6e5;
            else if (k == 0 && is_sink && live + 1 <= cur_peak) sc = 4e5;
            else if (k == 1) sc = 2e5;

            double near_kill = 0.0;
            if (!cd.any_unit[u]) {
                int a = cd.pred_a[u], b = cd.pred_b[u];
                if (a >= 0) near_kill += 1.0 / std::max(1, rem_uses[a]);
                if (b >= 0 && b != a) near_kill += 1.0 / std::max(1, rem_uses[b]);
            }

            if (mode == 0) {
                sc += 12.0 * near_kill - 1.5 * cd.out_deg[u] + 0.6 * cd.su_num[u] - 0.1 * cd.height[u];
            } else if (mode == 1) {
                sc += 15.0 * near_kill - 2.0 * cd.out_deg[u] + 0.4 * cd.depth[u];
            } else if (mode == 2) {
                sc += 8.0 * near_kill + 2.5 * cd.su_num[u] - 0.8 * cd.out_deg[u];
            } else {
                sc += 10.0 * near_kill - 1.2 * cd.out_deg[u] + 0.5 * cd.su_num[u] + noise[u];
            }

            if (sc > best_sc) {
                best_sc = sc;
                best_idx = i;
            }
        }
        int u = ready[best_idx];
        ready[best_idx] = ready.back();
        ready.pop_back();
        ord.push_back(u);

        int kills = 0;
        if (!cd.any_unit[u]) {
            int a = cd.pred_a[u], b = cd.pred_b[u];
            if (a >= 0 && --rem_uses[a] == 0) ++kills;
            if (b >= 0 && b != a && --rem_uses[b] == 0) ++kills;
        }
        int rn = live + (kills == 0 ? 1 : 0);
        if (rn > cur_peak) cur_peak = rn;
        live = live - kills + (rem_uses[u] > 0 ? 1 : 0);

        for (int c : cd.children[u]) {
            if (--rem_deps[c] == 0) ready.push_back(c);
        }
    }
    return ord;
}

// ============================================================================
// Stage A: Subcone-Dragging Simulated Annealing
// ============================================================================

struct DragWorkspace {
    std::vector<int> pos;
    std::vector<int> cand;
    std::vector<int> mark;
    std::vector<int> sub_s;
    std::vector<int> keep_k;
    std::vector<int> hot_steps;
    std::vector<int> live_nodes;
    int mark_epoch = 1;

    void init(int N, int M) {
        pos.assign(N, -1);
        cand.resize(M);
        mark.assign(N, 0);
        sub_s.reserve(M);
        keep_k.reserve(M);
        hot_steps.reserve(M);
        live_nodes.reserve(N);
    }

    inline int next_epoch() {
        if (++mark_epoch == std::numeric_limits<int>::max() - 1) {
            std::fill(mark.begin(), mark.end(), 0);
            mark_epoch = 1;
        }
        return mark_epoch;
    }
};

// Forward drag: collect u (or seeds) + all descendants in [lo, hi], stable-partition Keep before S.
inline bool apply_forward_drag(const CompactDag& cd,
                               const std::vector<int>& ord,
                               int lo,
                               int hi,
                               int seed_u,
                               DragWorkspace& ws) {
    if (lo < 0 || hi >= static_cast<int>(ord.size()) || lo >= hi) return false;
    const int ep = ws.next_epoch();
    ws.sub_s.clear();
    ws.keep_k.clear();
    ws.mark[seed_u] = ep;
    for (int t = lo; t <= hi; ++t) {
        const int w = ord[t];
        bool in_s = (ws.mark[w] == ep);
        if (!in_s && !cd.any_unit[w]) {
            const int a = cd.pred_a[w], b = cd.pred_b[w];
            if ((a >= 0 && ws.mark[a] == ep) || (b >= 0 && ws.mark[b] == ep)) {
                in_s = true;
                ws.mark[w] = ep;
            }
        }
        if (in_s) ws.sub_s.push_back(w);
        else ws.keep_k.push_back(w);
    }
    if (ws.keep_k.empty() || ws.sub_s.empty()) return false;
    ws.cand = ord;
    int idx = lo;
    for (int w : ws.keep_k) ws.cand[idx++] = w;
    for (int w : ws.sub_s) ws.cand[idx++] = w;
    return true;
}

// Backward drag: collect seed(s) + all ancestors in [lo, hi], stable-partition S before Keep.
inline bool apply_backward_drag(const CompactDag& cd,
                                const std::vector<int>& ord,
                                int lo,
                                int hi,
                                const std::vector<int>& seeds,
                                DragWorkspace& ws) {
    if (lo < 0 || hi >= static_cast<int>(ord.size()) || lo >= hi || seeds.empty()) return false;
    const int ep = ws.next_epoch();
    ws.sub_s.clear();
    ws.keep_k.clear();
    for (int s : seeds) ws.mark[s] = ep;
    for (int t = hi; t >= lo; --t) {
        const int w = ord[t];
        if (ws.mark[w] == ep) {
            ws.sub_s.push_back(w);
            if (!cd.any_unit[w]) {
                const int a = cd.pred_a[w], b = cd.pred_b[w];
                if (a >= 0 && !cd.is_start[a] && ws.pos[a] >= lo) ws.mark[a] = ep;
                if (b >= 0 && !cd.is_start[b] && ws.pos[b] >= lo) ws.mark[b] = ep;
            }
        } else {
            ws.keep_k.push_back(w);
        }
    }
    if (ws.keep_k.empty() || ws.sub_s.empty()) return false;
    ws.cand = ord;
    int idx = lo;
    for (int i = static_cast<int>(ws.sub_s.size()) - 1; i >= 0; --i) ws.cand[idx++] = ws.sub_s[i];
    for (int i = static_cast<int>(ws.keep_k.size()) - 1; i >= 0; --i) ws.cand[idx++] = ws.keep_k[i];
    return true;
}

// Smooth monotone energy without artificial peak cliff:
// log2(sum_t 16^max(0, live[t] - base_r)) increases by ~4.0 per +1 peak register
// and ~0.3..1.0 per doubling of steps at peak, allowing SA at T0 ~ 3.5 -> T1 ~ 0.04
// to cross +1 peak barriers early and tightly minimize (peak, score) as T cools.
inline double scalar_energy(int /*peak*/, u128 score, int /*base_r*/) {
    double s_dbl = static_cast<double>(score);
    return (s_dbl > 1.0) ? std::log2(s_dbl) : 0.0;
}

inline void stage_a_subcone_drag_sa(const CompactDag& cd,
                                    std::vector<int>& ord,
                                    const WeightTable& wt,
                                    int sa_iters,
                                    bool stop_at_target,
                                    int target_regs,
                                    Clock::time_point t0,
                                    double deadline_ms,
                                    Rng& rng) {
    const int M = static_cast<int>(ord.size());
    if (M <= 2 || sa_iters <= 0) return;

    EvalScratch scratch;
    DragWorkspace ws;
    ws.init(cd.N, M);

    OrderEval cur_ev = scratch.eval_full(cd, ord, wt);
    std::vector<int> best_ord = ord;
    int best_pk = cur_ev.peak;
    u128 best_sc = cur_ev.score;

    if (stop_at_target && best_pk <= target_regs) return;

    auto rebuild_pos = [&](const std::vector<int>& o) {
        std::fill(ws.pos.begin(), ws.pos.end(), -1);
        for (int t = 0; t < M; ++t) ws.pos[o[t]] = t;
    };
    rebuild_pos(ord);

    double cur_E = scalar_energy(cur_ev.peak, cur_ev.score, wt.base_r);
    const double T0 = 1.6;
    const double T1 = 0.02;
    std::vector<int> seed_buf;
    seed_buf.reserve(8);

    for (int iter = 0; iter < sa_iters; ++iter) {
        if ((iter & 255) == 0) {
            if (ms_since(t0) > deadline_ms) break;
        }
        const double frac = static_cast<double>(iter) / std::max(1, sa_iters - 1);
        // Final 20% of iterations: pure greedy hill-climbing (T = 0)
        const double T = (frac > 0.80) ? 0.0 : (T0 * std::pow(T1 / T0, frac / 0.80));

        // Pick bottleneck step t* (peak or peak-1)
        ws.hot_steps.clear();
        const int thresh = (rng.below(100) < 75) ? cur_ev.peak : std::max(1, cur_ev.peak - 1);
        for (int t = 0; t < M; ++t) {
            if (cur_ev.live_step[t] >= thresh) ws.hot_steps.push_back(t);
        }
        const int t_star = ws.hot_steps.empty()
                               ? rng.below(M)
                               : ws.hot_steps[rng.below(static_cast<int>(ws.hot_steps.size()))];

        // Collect nodes strictly live across t_star
        ws.live_nodes.clear();
        for (int u = 0; u < cd.N; ++u) {
            if (!cd.active[u] || cd.is_start[u]) continue;
            if (cur_ev.birth[u] < t_star && cur_ev.death[u] > t_star) {
                ws.live_nodes.push_back(u);
            }
        }

        const int move_roll = rng.below(100);
        const bool long_range = (rng.below(2) == 0);
        bool ok = false;

        if (move_roll < 32 && !ws.live_nodes.empty()) {
            // Move 1: Forward producer subcone drag past t_star (local or full-program!)
            int u = ws.live_nodes[rng.below(static_cast<int>(ws.live_nodes.size()))];
            if (rng.below(3) == 0 && !cd.any_unit[u]) {
                int a = cd.pred_a[u], b = cd.pred_b[u];
                int p = (rng.below(2) == 0) ? a : b;
                if (p >= 0 && !cd.is_start[p] && ws.pos[p] >= 0) u = p;
            }
            const int lo = ws.pos[u];
            const int span = M - 1 - t_star;
            int hi = M - 1;
            if (span > 0) {
                if (long_range) {
                    hi = (rng.below(3) == 0) ? (M - 1) : (t_star + 1 + rng.below(span));
                } else {
                    hi = std::min(M - 1, t_star + 1 + rng.below(std::min(span, 48)));
                }
            }
            ok = apply_forward_drag(cd, ord, lo, hi, u, ws);
        } else if (move_roll < 66 && !ws.live_nodes.empty()) {
            // Move 2/3: Backward consumer subcone drag before t_star (local or full-program!)
            int u = ws.live_nodes[rng.below(static_cast<int>(ws.live_nodes.size()))];
            int best_c = -1;
            int latest_pos = -1;
            seed_buf.clear();
            for (int c : cd.children[u]) {
                if (ws.pos[c] > t_star) {
                    seed_buf.push_back(c);
                    if (ws.pos[c] > latest_pos) { latest_pos = ws.pos[c]; best_c = c; }
                }
            }
            if (best_c >= 0) {
                const int min_lo = std::max(0, cur_ev.birth[u] + 1);
                int lo = t_star;
                if (t_star > min_lo) {
                    if (long_range) {
                        lo = (rng.below(3) == 0) ? min_lo : (min_lo + rng.below(t_star - min_lo + 1));
                    } else {
                        int low_b = std::max(min_lo, t_star - 40);
                        lo = low_b + rng.below(t_star - low_b + 1);
                    }
                }
                if (move_roll < 50 && seed_buf.size() <= 6) {
                    if (lo < latest_pos) ok = apply_backward_drag(cd, ord, lo, latest_pos, seed_buf, ws);
                } else {
                    int c = (rng.below(2) == 0) ? best_c : seed_buf[rng.below(static_cast<int>(seed_buf.size()))];
                    seed_buf.clear();
                    seed_buf.push_back(c);
                    if (lo < ws.pos[c]) ok = apply_backward_drag(cd, ord, lo, ws.pos[c], seed_buf, ws);
                }
            }
        } else if (move_roll < 86) {
            // Move 4: Full-cone lift or push (pick any node or target/sink and drag its whole cone!)
            const int p = (rng.below(2) == 0)
                              ? std::clamp(t_star + rng.below(49) - 24, 0, M - 1)
                              : rng.below(M);
            const int u = ord[p];
            if (rng.below(2) == 0) {
                const int span = M - 1 - p;
                if (span > 0) {
                    int hi = long_range ? (p + 1 + rng.below(span)) : std::min(M - 1, p + 1 + rng.below(std::min(span, 64)));
                    ok = apply_forward_drag(cd, ord, p, hi, u, ws);
                }
            } else {
                if (p > 0) {
                    int lo = long_range ? rng.below(p) : std::max(0, p - 1 - rng.below(std::min(p, 64)));
                    seed_buf.clear();
                    seed_buf.push_back(u);
                    ok = apply_backward_drag(cd, ord, lo, p, seed_buf, ws);
                }
            }
        } else {
            // Move 5: Exact single-node slide within valid topo interval
            const int p = (rng.below(3) != 0)
                              ? std::clamp(t_star + rng.below(25) - 12, 0, M - 1)
                              : rng.below(M);
            const int u = ord[p];
            int lo = 0;
            if (!cd.any_unit[u]) {
                int a = cd.pred_a[u], b = cd.pred_b[u];
                if (a >= 0 && !cd.is_start[a]) lo = std::max(lo, ws.pos[a] + 1);
                if (b >= 0 && !cd.is_start[b]) lo = std::max(lo, ws.pos[b] + 1);
            }
            int hi = M - 1;
            for (int c : cd.children[u]) hi = std::min(hi, ws.pos[c] - 1);
            if (lo < hi) {
                int q = lo + rng.below(hi - lo + 1);
                if (q != p) {
                    ws.cand = ord;
                    if (q < p) {
                        std::memmove(ws.cand.data() + q + 1, ws.cand.data() + q, sizeof(int) * (p - q));
                    } else {
                        std::memmove(ws.cand.data() + p, ws.cand.data() + p + 1, sizeof(int) * (q - p));
                    }
                    ws.cand[q] = u;
                    ok = true;
                }
            }
        }

        if (!ok) continue;

        auto [npk, nsc] = scratch.eval_fast(cd, ws.cand, wt);
        bool accept = false;
        if (lex_better(npk, nsc, cur_ev.peak, cur_ev.score)) {
            accept = true;
        } else if (T > 0.0) {
            double nE = scalar_energy(npk, nsc, wt.base_r);
            double dE = nE - cur_E;
            if (dE <= 0.0 || rng.u01() < std::exp(-dE / T)) {
                accept = true;
            }
        }

        if (accept) {
            ord.swap(ws.cand);
            cur_ev = scratch.eval_full(cd, ord, wt);
            cur_E = scalar_energy(cur_ev.peak, cur_ev.score, wt.base_r);
            rebuild_pos(ord);
            if (lex_better(cur_ev.peak, cur_ev.score, best_pk, best_sc)) {
                best_pk = cur_ev.peak;
                best_sc = cur_ev.score;
                best_ord = ord;
                if (stop_at_target && best_pk <= target_regs) break;
            }
        }
    }

    ord = std::move(best_ord);
}

// ============================================================================
// Stage B: Peak-First Exact O(w * 2^w) Sliding-Window SOS-DP (w <= 16)
// ============================================================================

struct SosDpWorkspace {
    std::vector<int16_t> dead_all;
    std::vector<int16_t> live_after;
    std::vector<uint8_t> dp_peak;
    std::vector<u128> dp_score;
    std::vector<int8_t> parent;
    std::vector<int> win_idx;    // node id -> [0..w-1] or -1
    std::vector<int> ext_idx;    // node id -> [0..n_ext-1] or -1
    std::vector<int> suf_uses;   // node id -> number of uses strictly after window [l+w, M)

    void ensure(int N, int max_w) {
        const size_t sz = static_cast<size_t>(1) << max_w;
        if (dead_all.size() < sz) {
            dead_all.resize(sz);
            live_after.resize(sz);
            dp_peak.resize(sz);
            dp_score.resize(sz);
            parent.resize(sz);
        }
        if (static_cast<int>(win_idx.size()) < N) {
            win_idx.assign(N, -1);
            ext_idx.assign(N, -1);
            suf_uses.assign(N, 0);
        }
    }
};

// Solve one exact contiguous window W = [l, l + w) in O(w * 2^w).
// Returns true iff (window_peak, window_score) strictly improved and ord[l..l+w) was updated.
inline bool solve_exact_window_sos_dp(const CompactDag& cd,
                                      std::vector<int>& ord,
                                      int l,
                                      int w,
                                      const WeightTable& wt,
                                      SosDpWorkspace& dp,
                                      const std::vector<int>& cur_live_step) {
    const int M = static_cast<int>(ord.size());
    if (w <= 1 || l < 0 || l + w > M || w > 16) return false;

    dp.ensure(cd.N, w);
    const int S = 1 << w;
    const int full = S - 1;

    // 1. Mark window nodes
    int vnode[16];
    for (int i = 0; i < w; ++i) {
        vnode[i] = ord[l + i];
        dp.win_idx[vnode[i]] = i;
    }

    // 2. Compute exact suffix uses (uses in ord[l+w .. M-1]) and prefix live entering W
    // Fast: compute rem_uses from out_deg minus prefix uses? Even simpler: scan ord[l+w..M-1] for suf_uses
    // and scan ord[0..l-1] + starts? Wait: we only need:
    //   - L_through count: nodes outside W used in BOTH? No! Any node x NOT in W that is used in [l+w..M-1]
    //     is ALREADY defined before l+w (and since x not in W, x must be defined before l!), so x is in L_through!
    //   - L_die_in_W: nodes x NOT in W, used inside W, and NOT used in [l+w..M-1].
    //   - need_suf[i]: vnode[i] is used in [l+w..M-1].
    // Let's verify that! Can any node x not in W be used in [l+w..M-1] AND defined in [l+w..M-1]?
    // YES! So we distinguish: x is defined BEFORE l iff x is a start OR pos[x] < l!
    // Wait: we can track `defined_before_l` cleanly in O(M)! Let's compute exact `suf_uses` for nodes
    // that are starts or in ord[0..l+w-1]!
    // Actually: for t = l+w .. M-1, for operands a, b of ord[t]: if a is defined before l+w, suf_uses[a]++!
    // Let's mark `pre_or_win`: we already have `win_idx`, and we can mark `pre_flag` for starts + ord[0..l-1].
    // Even simpler: use `dp.ext_idx` temporarily or just track `suf_uses` for ALL nodes in ord[l+w..M-1] and
    // only query it on starts + ord[0..l-1] + vnode[0..w-1]!
    // Since we clean up `suf_uses` only on touched nodes, it's O(M) with zero full-N clear needed if we clear on touched,
    // or N <= 1500 so std::fill(suf_uses) is 300ns! Let's std::fill(suf_uses) — super clean and bug-proof.
    std::fill(dp.suf_uses.begin(), dp.suf_uses.end(), 0);
    for (int t = l + w; t < M; ++t) {
        const int u = ord[t];
        if (!cd.any_unit[u]) {
            const int a = cd.pred_a[u], b = cd.pred_b[u];
            if (a >= 0) dp.suf_uses[a]++;
            if (b >= 0 && b != a) dp.suf_uses[b]++;
        }
    }

    int l_through_cnt = 0;
    for (int u = 0; u < cd.N; ++u) {
        if (cd.is_start[u] && dp.suf_uses[u] > 0) ++l_through_cnt;
    }
    for (int t = 0; t < l; ++t) {
        if (dp.suf_uses[ord[t]] > 0) ++l_through_cnt;
    }

    // 3. Build internal dep_mask[i], cons_in_W[i], need_suf[i], and external L_die_in_W consumer masks
    uint16_t dep_mask[16]{};
    uint16_t cons_in_W[16]{};
    uint16_t non_sink_mask = 0;
    int ext_nodes[32];
    uint16_t cons_ext[32]{};
    int n_ext = 0;

    for (int i = 0; i < w; ++i) {
        const int u = vnode[i];
        const uint16_t bit_i = static_cast<uint16_t>(1u << i);
        if (!cd.any_unit[u]) {
            const int ops[2] = {cd.pred_a[u], cd.pred_b[u]};
            const int n_ops = (ops[1] != ops[0]) ? 2 : 1;
            for (int k = 0; k < n_ops; ++k) {
                const int p = ops[k];
                if (p < 0) continue;
                const int wi = dp.win_idx[p];
                if (wi >= 0) {
                    dep_mask[i] |= static_cast<uint16_t>(1u << wi);
                    cons_in_W[wi] |= bit_i;
                } else if (dp.suf_uses[p] == 0) {
                    // External node that dies inside W!
                    int ei = dp.ext_idx[p];
                    if (ei < 0) {
                        ei = n_ext++;
                        dp.ext_idx[p] = ei;
                        ext_nodes[ei] = p;
                        cons_ext[ei] = 0;
                    }
                    cons_ext[ei] |= bit_i;
                }
            }
        }
    }

    // 4. Populate dead_all for SOS-DP in O(w)
    std::memset(dp.dead_all.data(), 0, sizeof(int16_t) * S);
    for (int e = 0; e < n_ext; ++e) {
        dp.dead_all[cons_ext[e]]++;
    }
    for (int i = 0; i < w; ++i) {
        const bool need_s = (dp.suf_uses[vnode[i]] > 0);
        if (need_s || cons_in_W[i] != 0) {
            non_sink_mask |= static_cast<uint16_t>(1u << i);
        }
        if (!need_s && cons_in_W[i] != 0) {
            dp.dead_all[cons_in_W[i]]++;
        }
    }

    // Cleanup win_idx and ext_idx immediately
    for (int i = 0; i < w; ++i) dp.win_idx[vnode[i]] = -1;
    for (int e = 0; e < n_ext; ++e) dp.ext_idx[ext_nodes[e]] = -1;

    // 5. Forward SOS-DP: dead_all[mask] = sum_{sub subset mask} dead_all_init[sub]
    for (int bit = 0; bit < w; ++bit) {
        const int step = 1 << bit;
        for (int m = 0; m < S; m += (step << 1)) {
            int16_t* dst = dp.dead_all.data() + m + step;
            const int16_t* src = dp.dead_all.data() + m;
            for (int k = 0; k < step; ++k) {
                dst[k] = static_cast<int16_t>(dst[k] + src[k]);
            }
        }
    }

    // 6. Compute exact live_after[mask] for all masks
    const int base_live = l_through_cnt + n_ext;
    for (int m = 0; m < S; ++m) {
        dp.live_after[m] = static_cast<int16_t>(
            base_live + __builtin_popcount(static_cast<unsigned>(m & non_sink_mask)) - dp.dead_all[m]);
    }

    // Compute baseline window (orig_pk, orig_sc) from current order
    int orig_pk = 0;
    u128 orig_sc = 0;
    for (int i = 0; i < w; ++i) {
        const int r = cur_live_step[l + i];
        if (r > orig_pk) orig_pk = r;
        orig_sc += wt[r];
    }

    // 7. Forward exact DP over topologically valid subsets
    std::memset(dp.dp_peak.data(), 255, sizeof(uint8_t) * S);
    dp.dp_peak[0] = 0;
    dp.dp_score[0] = 0;
    dp.parent[0] = -1;

    for (int m = 0; m < full; ++m) {
        const uint8_t cur_pk = dp.dp_peak[m];
        if (cur_pk == 255) continue;
        // Prune: cannot beat (orig_pk, orig_sc) if cur_pk > orig_pk or (cur_pk == orig_pk && cur_sc >= orig_sc)
        const u128 cur_sc = dp.dp_score[m];
        if (cur_pk > orig_pk || (cur_pk == orig_pk && cur_sc >= orig_sc)) continue;

        const int L = dp.live_after[m];
        int rem = full ^ m;
        while (rem) {
            const int i = __builtin_ctz(static_cast<unsigned>(rem));
            rem &= rem - 1;
            if ((m & dep_mask[i]) != dep_mask[i]) continue;
            const int nm = m | (1 << i);
            const int has_c = (non_sink_mask >> i) & 1;
            const int kills = L + has_c - dp.live_after[nm];
            const int sl = L + (kills == 0 ? 1 : 0);
            const uint8_t npk = (sl > cur_pk) ? static_cast<uint8_t>(sl) : cur_pk;
            if (npk > orig_pk) continue;
            const u128 nsc = cur_sc + wt[sl];
            if (npk == orig_pk && nsc >= orig_sc) continue;

            const uint8_t old_pk = dp.dp_peak[nm];
            if (npk < old_pk || (npk == old_pk && nsc < dp.dp_score[nm])) {
                dp.dp_peak[nm] = npk;
                dp.dp_score[nm] = nsc;
                dp.parent[nm] = static_cast<int8_t>(i);
            }
        }
    }

    if (dp.dp_peak[full] == 255) return false;
    if (!lex_better(dp.dp_peak[full], dp.dp_score[full], orig_pk, orig_sc)) return false;

    // Reconstruct optimal window order
    int new_win[16];
    int m = full;
    for (int pos_i = w - 1; pos_i >= 0; --pos_i) {
        int last = dp.parent[m];
        if (last < 0) return false;
        new_win[pos_i] = vnode[last];
        m ^= (1 << last);
    }
    for (int i = 0; i < w; ++i) {
        ord[l + i] = new_win[i];
    }
    return true;
}

inline void stage_b_peak_first_sos_dp(const CompactDag& cd,
                                      std::vector<int>& ord,
                                      const WeightTable& wt,
                                      int w_in,
                                      int max_passes,
                                      int windows_per_pass,
                                      bool stop_at_target,
                                      int target_regs,
                                      Clock::time_point t0,
                                      double deadline_ms,
                                      int& out_windows_solved,
                                      int& out_improvements) {
    const int M = static_cast<int>(ord.size());
    const int w = std::min({w_in, M, 16});
    if (w <= 1) return;

    EvalScratch scratch;
    SosDpWorkspace dp;
    dp.ensure(cd.N, w);

    OrderEval ev = scratch.eval_full(cd, ord, wt);
    if (stop_at_target && ev.peak <= target_regs) return;

    const int n_pos = M - w + 1;
    std::vector<uint8_t> dirty(n_pos, 1);

    struct WinCand {
        int l;
        int max_r;
        u128 sum_w;
    };
    std::vector<WinCand> cands;
    cands.reserve(n_pos);

    for (int pass = 0; pass < max_passes; ++pass) {
        if (ms_since(t0) > deadline_ms) break;
        if (stop_at_target && ev.peak <= target_regs) break;

        cands.clear();
        for (int l = 0; l < n_pos; ++l) {
            if (!dirty[l]) continue;
            int mr = 0;
            u128 sw = 0;
            for (int i = 0; i < w; ++i) {
                int r = ev.live_step[l + i];
                if (r > mr) mr = r;
                sw += wt[r];
            }
            cands.push_back({l, mr, sw});
        }
        if (cands.empty()) break;

        // Peak-first ranking: highest max live register pressure first, tie-broken by sum of 16^(r-34)
        std::sort(cands.begin(), cands.end(), [](const WinCand& a, const WinCand& b) {
            if (a.max_r != b.max_r) return a.max_r > b.max_r;
            return a.sum_w > b.sum_w;
        });

        bool pass_improved = false;
        int solved_this_pass = 0;
        int impr_this_pass = 0;
        const int peak_at_pass_start = ev.peak;

        for (const auto& c : cands) {
            if (solved_this_pass >= windows_per_pass) break;
            if (ms_since(t0) > deadline_ms) break;
            if (!dirty[c.l]) continue;

            dirty[c.l] = 0;
            out_windows_solved++;
            solved_this_pass++;

            if (solve_exact_window_sos_dp(cd, ord, c.l, w, wt, dp, ev.live_step)) {
                out_improvements++;
                impr_this_pass++;
                pass_improved = true;
                ev = scratch.eval_full(cd, ord, wt);
                // Mark all windows overlapping [c.l, c.l + w) dirty again
                int d_lo = std::max(0, c.l - w + 1);
                int d_hi = std::min(n_pos - 1, c.l + w - 1);
                for (int dl = d_lo; dl <= d_hi; ++dl) dirty[dl] = 1;
                if (stop_at_target && ev.peak <= target_regs) break;
                // Re-rank windows immediately if global peak dropped or after 4 local improvements
                if (ev.peak < peak_at_pass_start || impr_this_pass >= 4) break;
            }
        }
        if (!pass_improved) {
            // Check if any dirty windows remain; if none, converged!
            bool any_dirty = false;
            for (int l = 0; l < n_pos; ++l) {
                if (dirty[l]) { any_dirty = true; break; }
            }
            if (!any_dirty) break;
        }
    }
}

// Combined alternating Stage A + Stage B solver on a FixedDag
struct FixedSolveOut {
    std::vector<int> ord;
    int peak = 0;
    u128 score = 0;
    int stage_a_peak = 0;
    int stage_b_peak = 0;
    int dp_windows = 0;
    int dp_impr = 0;
};

inline FixedSolveOut solve_fixed_dag_ab(const FixedDag& dag,
                                        const std::vector<int>* init_ord_opt,
                                        const Options& opts,
                                        Clock::time_point t0,
                                        double deadline_ms,
                                        Rng& rng) {
    FixedSolveOut out;
    CompactDag cd = build_compact_dag(dag, true);
    if (cd.M == 0) return out;

    // Build initial candidate orders
    std::vector<std::vector<int>> init_orders;
    if (init_ord_opt != nullptr && static_cast<int>(init_ord_opt->size()) == cd.M) {
        init_orders.push_back(*init_ord_opt);
    } else {
        std::vector<int> topo;
        if (is_dag_acyclic(cd, &topo)) init_orders.push_back(std::move(topo));
    }
    const int n_restarts = std::max(1, opts.num_init_restarts);
    for (int r = 0; r < n_restarts; ++r) {
        init_orders.push_back(generate_priority_order(cd, r, rng));
    }

    // Determine initial max peak to size WeightTable safely
    EvalScratch scratch;
    WeightTable wt;
    wt.init(58);
    int max_seen = 48;
    for (const auto& o : init_orders) {
        auto [pk, _] = scratch.eval_fast(cd, o, wt);
        if (pk > max_seen) max_seen = pk;
    }
    wt.init(max_seen);

    // Pick best initial order (and keep top-2 diverse starts if budget permits)
    int best_idx = 0;
    auto [best_pk, best_sc] = scratch.eval_fast(cd, init_orders[0], wt);
    for (int i = 1; i < static_cast<int>(init_orders.size()); ++i) {
        auto [pk, sc] = scratch.eval_fast(cd, init_orders[i], wt);
        if (lex_better(pk, sc, best_pk, best_sc)) {
            best_pk = pk;
            best_sc = sc;
            best_idx = i;
        }
    }

    std::vector<int> ord = init_orders[best_idx];
    out.stage_a_peak = best_pk;
    out.stage_b_peak = best_pk;

    const int rounds = std::max(1, opts.alt_rounds);
    for (int r = 0; r < rounds; ++r) {
        if (ms_since(t0) > deadline_ms) break;
        if (opts.stop_at_target && best_pk <= opts.target_registers) break;

        // Stage A: Subcone-Dragging SA
        double a_deadline = std::min(deadline_ms, ms_since(t0) + (deadline_ms - ms_since(t0)) * 0.45);
        stage_a_subcone_drag_sa(cd, ord, wt, opts.sa_iters_per_round,
                                opts.stop_at_target, opts.target_registers,
                                t0, a_deadline, rng);
        auto [apk, asc] = scratch.eval_fast(cd, ord, wt);
        if (r == 0 || apk < out.stage_a_peak) out.stage_a_peak = apk;
        if (lex_better(apk, asc, best_pk, best_sc)) {
            best_pk = apk;
            best_sc = asc;
        }

        if (ms_since(t0) > deadline_ms) break;
        if (opts.stop_at_target && best_pk <= opts.target_registers) break;

        // Stage B: Peak-First Exact SOS-DP Sliding Window
        int impr_before = out.dp_impr;
        stage_b_peak_first_sos_dp(cd, ord, wt, opts.window_width,
                                  opts.dp_max_passes, opts.dp_windows_per_pass,
                                  opts.stop_at_target, opts.target_registers,
                                  t0, deadline_ms, out.dp_windows, out.dp_impr);
        auto [bpk, bsc] = scratch.eval_fast(cd, ord, wt);
        if (r == 0 || bpk < out.stage_b_peak) out.stage_b_peak = bpk;
        if (lex_better(bpk, bsc, best_pk, best_sc)) {
            best_pk = bpk;
            best_sc = bsc;
        }
        // If neither Stage A nor Stage B improved after round 1, diversify with another init order if available
        if (r >= 1 && out.dp_impr == impr_before && apk == best_pk && bpk == best_pk && r + 1 < rounds) {
            if (r + 1 < static_cast<int>(init_orders.size())) {
                std::vector<int> alt_ord = init_orders[r + 1];
                double alt_dl = std::min(deadline_ms, ms_since(t0) + (deadline_ms - ms_since(t0)) * 0.5);
                stage_a_subcone_drag_sa(cd, alt_ord, wt, opts.sa_iters_per_round / 2,
                                        opts.stop_at_target, opts.target_registers,
                                        t0, alt_dl, rng);
                stage_b_peak_first_sos_dp(cd, alt_ord, wt, opts.window_width,
                                          std::min(12, opts.dp_max_passes), opts.dp_windows_per_pass,
                                          opts.stop_at_target, opts.target_registers,
                                          t0, deadline_ms, out.dp_windows, out.dp_impr);
                auto [alt_pk, alt_sc] = scratch.eval_fast(cd, alt_ord, wt);
                if (lex_better(alt_pk, alt_sc, best_pk, best_sc)) {
                    best_pk = alt_pk;
                    best_sc = alt_sc;
                    ord = std::move(alt_ord);
                    out.stage_b_peak = std::min(out.stage_b_peak, alt_pk);
                }
            }
        }
    }

    out.ord = std::move(ord);
    out.peak = best_pk;
    out.score = best_sc;
    return out;
}

// ============================================================================
// Stage C: Associative Chain Regrouping + Cross-Recipes + Bounded Recomputation
// ============================================================================

inline bool try_combine(uint64_t x, uint64_t y, uint64_t vlim, Op& out_op, uint64_t& out_val, int op_idx) {
    switch (op_idx) {
        case 0: out_op = Op::Add; return eval_op(Op::Add, x, y, vlim, out_val);
        case 1:
            out_op = Op::Sub;
            if (x > y) return eval_op(Op::Sub, x, y, vlim, out_val);
            return false;
        case 2:
            out_op = Op::Sub;
            if (y > x) return eval_op(Op::Sub, y, x, vlim, out_val);
            return false;
        case 3: out_op = Op::Mul; return eval_op(Op::Mul, x, y, vlim, out_val);
        case 4:
            out_op = Op::Div;
            if (y > 0 && x % y == 0) return eval_op(Op::Div, x, y, vlim, out_val);
            return false;
        case 5:
            out_op = Op::Div;
            if (x > 0 && y % x == 0) return eval_op(Op::Div, y, x, vlim, out_val);
            return false;
    }
    return false;
}

inline bool find_op_producing(uint64_t x, uint64_t y, uint64_t target, uint64_t vlim,
                              Op& out_op, bool& swap_xy) {
    uint64_t r = 0;
    if (eval_op(Op::Add, x, y, vlim, r) && r == target) { out_op = Op::Add; swap_xy = false; return true; }
    if (eval_op(Op::Sub, x, y, vlim, r) && r == target) { out_op = Op::Sub; swap_xy = false; return true; }
    if (eval_op(Op::Sub, y, x, vlim, r) && r == target) { out_op = Op::Sub; swap_xy = true; return true; }
    if (eval_op(Op::Mul, x, y, vlim, r) && r == target) { out_op = Op::Mul; swap_xy = false; return true; }
    if (eval_op(Op::Div, x, y, vlim, r) && r == target) { out_op = Op::Div; swap_xy = false; return true; }
    if (eval_op(Op::Div, y, x, vlim, r) && r == target) { out_op = Op::Div; swap_xy = true; return true; }
    return false;
}

// Discover all valid binary recipes within a FixedDag's current distinct values
inline std::vector<std::vector<Recipe>> discover_fixed_dag_recipes(const PuzzleSpec& spec,
                                                                   const FixedDag& dag) {
    const int N = dag.num_nodes;
    std::vector<std::vector<Recipe>> recs(N);
    reg_sched::detail::FlatU64Map val_to_node;
    val_to_node.init(static_cast<size_t>(N));
    struct VN { uint64_t v; int id; };
    std::vector<VN> sorted;
    sorted.reserve(N);
    for (int i = 0; i < N; ++i) {
        if (val_to_node.find(dag.values[i]) < 0) {
            val_to_node.insert(dag.values[i], i);
            sorted.push_back({dag.values[i], i});
        }
    }
    std::sort(sorted.begin(), sorted.end(), [](const VN& a, const VN& b) { return a.v < b.v; });
    const uint64_t cap_v = std::min(sorted.back().v, spec.value_limit);
    const int U = static_cast<int>(sorted.size());

    auto add = [&](int out_id, int a, int b, Op op) {
        if (out_id < 0 || dag.is_start[out_id] || out_id == a || out_id == b) return;
        if ((op == Op::Add || op == Op::Mul) && a > b) std::swap(a, b);
        recs[out_id].push_back({a, b, op});
    };

    for (int i = 0; i < U; ++i) {
        const uint64_t x = sorted[i].v;
        const int ix = sorted[i].id;
        if (x <= cap_v - x) {
            int o = val_to_node.find(x + x);
            if (o >= 0) add(o, ix, ix, Op::Add);
        }
        if (static_cast<u128>(x) * x <= cap_v) {
            int o = val_to_node.find(x * x);
            if (o >= 0) add(o, ix, ix, Op::Mul);
        }
        bool add_ok = true, mul_ok = true;
        for (int j = i + 1; j < U; ++j) {
            const uint64_t y = sorted[j].v;
            const int iy = sorted[j].id;
            if (add_ok) {
                if (x <= cap_v - y) {
                    int o = val_to_node.find(x + y);
                    if (o >= 0) add(o, ix, iy, Op::Add);
                } else add_ok = false;
            }
            {
                int o = val_to_node.find(y - x);
                if (o >= 0) add(o, iy, ix, Op::Sub);
            }
            if (mul_ok) {
                u128 pr = static_cast<u128>(x) * y;
                if (pr <= cap_v) {
                    int o = val_to_node.find(static_cast<uint64_t>(pr));
                    if (o >= 0) add(o, ix, iy, Op::Mul);
                } else mul_ok = false;
            }
            if (x > 1 && x <= (y >> 1) && (y % x) == 0) {
                int o = val_to_node.find(y / x);
                if (o >= 0) add(o, iy, ix, Op::Div);
            }
        }
    }
    for (int v = 0; v < N; ++v) {
        auto& rv = recs[v];
        std::sort(rv.begin(), rv.end(), [](const Recipe& a, const Recipe& b) {
            return std::tie(a.op, a.a, a.b) < std::tie(b.op, b.a, b.b);
        });
        rv.erase(std::unique(rv.begin(), rv.end()), rv.end());
    }
    return recs;
}

// Stage C1+C2: Bottleneck-targeted associative chain regrouping + cross-recipe optimization
inline void stage_c_regroup_and_recipes(const PuzzleSpec& spec,
                                        FixedDag& best_dag,
                                        std::vector<int>& best_ord,
                                        int& best_pk,
                                        u128& best_sc,
                                        const Options& opts,
                                        Clock::time_point t0,
                                        double deadline_ms,
                                        Rng& rng,
                                        int& out_regroup_acc,
                                        int& out_recipe_acc,
                                        int& out_dp_win,
                                        int& out_dp_impr) {
    if (!opts.enable_stage_c_recipes && !opts.enable_stage_c_regroup) return;
    if (opts.stop_at_target && best_pk <= opts.target_registers) return;

    WeightTable wt;
    wt.init(std::max(58, best_pk + 4));
    EvalScratch scratch;

    FixedDag cur_dag = best_dag;
    CompactDag cur_cd = build_compact_dag(cur_dag, true);
    std::vector<int> cur_ord = best_ord;
    OrderEval cur_ev = scratch.eval_full(cur_cd, cur_ord, wt);

    auto recipes = opts.enable_stage_c_recipes ? discover_fixed_dag_recipes(spec, cur_dag)
                                               : std::vector<std::vector<Recipe>>(cur_dag.num_nodes);

    // Map value -> node id for checking if regrouping hits an existing value (-1 op win!)
    std::unordered_map<uint64_t, int> val_map;
    auto rebuild_val_map = [&]() {
        val_map.clear();
        for (int u = 0; u < cur_dag.num_nodes; ++u) {
            if (cur_cd.active[u]) val_map[cur_dag.values[u]] = u;
        }
    };
    rebuild_val_map();

    const int rounds = std::max(0, opts.stage_c_rounds);
    for (int iter = 0; iter < rounds; ++iter) {
        if (ms_since(t0) > deadline_ms) break;
        if (opts.stop_at_target && best_pk <= opts.target_registers) break;

        // Pick a bottleneck step
        int b_step = 0;
        {
            std::vector<int> bsteps;
            for (int t = 0; t < static_cast<int>(cur_ev.live_step.size()); ++t) {
                if (cur_ev.live_step[t] >= cur_ev.peak - 1) bsteps.push_back(t);
            }
            if (!bsteps.empty()) b_step = bsteps[rng.below(static_cast<int>(bsteps.size()))];
            else if (!cur_ev.live_step.empty()) b_step = rng.below(static_cast<int>(cur_ev.live_step.size()));
        }

        // Collect bottleneck-relevant nodes (live across b_step or born near/after b_step)
        std::vector<int> focus;
        for (int u = 0; u < cur_cd.N; ++u) {
            if (!cur_cd.active[u] || cur_cd.is_start[u]) continue;
            if ((cur_ev.birth[u] <= b_step && cur_ev.death[u] >= b_step) ||
                std::abs(cur_ev.birth[u] - b_step) <= 24) {
                focus.push_back(u);
            }
        }
        if (focus.empty()) {
            for (int u = 0; u < cur_cd.N; ++u) {
                if (cur_cd.active[u] && !cur_cd.is_start[u]) focus.push_back(u);
            }
        }
        if (focus.empty()) break;

        bool do_regroup = opts.enable_stage_c_regroup &&
                          (!opts.enable_stage_c_recipes || rng.below(100) < 55);

        FixedDag cand_dag = cur_dag;
        bool mutated = false;
        bool is_regroup_move = false;
        bool drops_node = false;

        if (do_regroup) {
            // Try associative chain regrouping: find p: u = v op2 w where v = x op1 z is single-use non-target
            for (int tries = 0; tries < 24 && !mutated; ++tries) {
                int p = (tries < 16) ? focus[rng.below(static_cast<int>(focus.size()))]
                                     : cur_ord[rng.below(static_cast<int>(cur_ord.size()))];
                if (cur_cd.is_start[p] || cur_cd.any_unit[p]) continue;
                int v = cur_dag.pred_a[p], w0 = cur_dag.pred_b[p];
                if (rng.below(2)) std::swap(v, w0);
                if (v < 0 || w0 < 0 || v == w0 || cur_cd.is_start[v] || cur_cd.is_target[v] ||
                    cur_cd.any_unit[v] || cur_cd.out_deg[v] != 1) {
                    continue;
                }
                int x = cur_dag.pred_a[v], z = cur_dag.pred_b[v];
                if (x < 0 || z < 0) continue;
                if (rng.below(2)) std::swap(x, z);

                const uint64_t val_x = cur_dag.values[x];
                const uint64_t val_z = cur_dag.values[z];
                const uint64_t val_w = cur_dag.values[w0];
                const uint64_t val_u = cur_dag.values[p];

                const int o0 = rng.below(6);
                for (int k = 0; k < 6; ++k) {
                    Op op1 = Op::Add;
                    uint64_t val_y = 0;
                    int oi = (o0 + k) % 6;
                    if (!try_combine(val_x, val_w, spec.value_limit, op1, val_y, oi)) continue;
                    if (val_y == cur_dag.values[v] || val_y == val_u) continue;

                    Op op2 = Op::Add;
                    bool swap_yz = false;
                    if (!find_op_producing(val_y, val_z, val_u, spec.value_limit, op2, swap_yz)) continue;

                    // Determine exact ordered operands for op1 (producing val_y)
                    int y_a = x, y_b = w0;
                    if (oi == 2 || oi == 5) std::swap(y_a, y_b);

                    // Check if val_y already exists in cur_dag!
                    auto it_exist = val_map.find(val_y);
                    if (it_exist != val_map.end() && it_exist->second != p && it_exist->second != v) {
                        int yi = it_exist->second;
                        cand_dag.pred_a[p] = swap_yz ? z : yi;
                        cand_dag.pred_b[p] = swap_yz ? yi : z;
                        cand_dag.op[p] = op2;
                        drops_node = true;
                    } else {
                        // Reuse node v's slot to hold val_y = y_a op1 y_b
                        cand_dag.values[v] = val_y;
                        cand_dag.pred_a[v] = y_a;
                        cand_dag.pred_b[v] = y_b;
                        cand_dag.op[v] = op1;
                        cand_dag.pred_a[p] = swap_yz ? z : v;
                        cand_dag.pred_b[p] = swap_yz ? v : z;
                        cand_dag.op[p] = op2;
                    }
                    mutated = true;
                    is_regroup_move = true;
                    break;
                }
            }
        } else {
            // Try cross-recipe swap on a focus node
            for (int tries = 0; tries < 24 && !mutated; ++tries) {
                int u = focus[rng.below(static_cast<int>(focus.size()))];
                if (u >= static_cast<int>(recipes.size()) || recipes[u].size() < 2) continue;
                const auto& r = recipes[u][rng.below(static_cast<int>(recipes[u].size()))];
                if (r.a == cur_dag.pred_a[u] && r.b == cur_dag.pred_b[u] && r.op == cur_dag.op[u]) continue;
                cand_dag.pred_a[u] = r.a;
                cand_dag.pred_b[u] = r.b;
                cand_dag.op[u] = r.op;
                if (u < static_cast<int>(cand_dag.any_defined_unit.size())) cand_dag.any_defined_unit[u] = false;
                mutated = true;
                is_regroup_move = false;
                break;
            }
        }

        if (!mutated) continue;

        CompactDag cand_cd = build_compact_dag(cand_dag, true);
        std::vector<int> cand_ord;
        if (!is_dag_acyclic(cand_cd, &cand_ord)) continue;

        // Warm-start candidate order from cur_ord (preserving relative order of unaffected nodes!)
        // Repair topo violations via fast Kahn pass biased by cur_ord position
        {
            std::vector<int> pos_hint(cand_cd.N, cand_cd.M + 10);
            for (int t = 0; t < static_cast<int>(cur_ord.size()); ++t) {
                if (cur_ord[t] < cand_cd.N) pos_hint[cur_ord[t]] = t;
            }
            std::vector<int> rem(cand_cd.N, 0);
            using PQItem = std::pair<int, int>;
            std::priority_queue<PQItem, std::vector<PQItem>, std::greater<PQItem>> pq;
            for (int u = 0; u < cand_cd.N; ++u) {
                if (!cand_cd.active[u]) continue;
                if (cand_cd.is_start[u]) continue;
                rem[u] = cand_cd.in_deg[u];
                if (cand_cd.any_unit[u]) {
                    pq.push({pos_hint[u], u});
                } else {
                    int a = cand_cd.pred_a[u], b = cand_cd.pred_b[u];
                    if (a >= 0 && cand_cd.is_start[a]) --rem[u];
                    if (b >= 0 && b != a && cand_cd.is_start[b]) --rem[u];
                    if (rem[u] == 0) pq.push({pos_hint[u], u});
                }
            }
            cand_ord.clear();
            while (!pq.empty()) {
                int u = pq.top().second;
                pq.pop();
                cand_ord.push_back(u);
                for (int c : cand_cd.children[u]) {
                    if (--rem[c] == 0) pq.push({pos_hint[c], c});
                }
            }
            if (static_cast<int>(cand_ord.size()) != cand_cd.M) continue;
        }

        // Fast Stage A subcone-dragging evaluation of mutated DAG
        double fast_dl = std::min(deadline_ms, ms_since(t0) + 12.0);
        stage_a_subcone_drag_sa(cand_cd, cand_ord, wt, 2500,
                                opts.stop_at_target, opts.target_registers,
                                t0, fast_dl, rng);
        auto [cpk, csc] = scratch.eval_fast(cand_cd, cand_ord, wt);

        // If competitive (within +1 of best_pk, or dropped a node and <= target_registers), polish with Stage B SOS-DP!
        bool worth_dp = (cpk <= best_pk + 1) || (drops_node && cpk <= opts.target_registers + 2);
        if (worth_dp && ms_since(t0) < deadline_ms) {
            double dp_dl = std::min(deadline_ms, ms_since(t0) + 45.0);
            stage_b_peak_first_sos_dp(cand_cd, cand_ord, wt, std::min(opts.window_width, 15),
                                      8, 16, opts.stop_at_target, opts.target_registers,
                                      t0, dp_dl, out_dp_win, out_dp_impr);
            std::tie(cpk, csc) = scratch.eval_fast(cand_cd, cand_ord, wt);
        }

        // Decide acceptance:
        // Strictly shorter feasible DAG (drops_node && cpk <= target_registers) is ALWAYS a huge win!
        bool better_than_best = false;
        if (drops_node && cand_cd.M < static_cast<int>(best_ord.size()) &&
            (cpk <= opts.target_registers || cpk <= best_pk)) {
            better_than_best = true;
        } else if (cand_cd.M == static_cast<int>(best_ord.size()) &&
                   lex_better(cpk, csc, best_pk, best_sc)) {
            better_than_best = true;
        }

        // Accept sideways/improving moves on cur_dag to chain multiple regroupings!
        bool accept_cur = better_than_best ||
                          (cand_cd.M <= cur_cd.M &&
                           (lex_better(cpk, csc, cur_ev.peak, cur_ev.score) ||
                            (cpk == cur_ev.peak && rng.below(5) == 0)));

        if (accept_cur) {
            cur_dag = std::move(cand_dag);
            cur_cd = std::move(cand_cd);
            cur_ord = std::move(cand_ord);
            cur_ev = scratch.eval_full(cur_cd, cur_ord, wt);
            if (is_regroup_move) {
                out_regroup_acc++;
                rebuild_val_map();
                if (opts.enable_stage_c_recipes) {
                    recipes = discover_fixed_dag_recipes(spec, cur_dag);
                }
            } else {
                out_recipe_acc++;
            }
            if (better_than_best) {
                best_dag = cur_dag;
                best_ord = cur_ord;
                best_pk = cpk;
                best_sc = csc;
            }
        }
    }
}

// Rawat et al. (SC 2018) Deterministic Dying-First Associative Tree Rotation:
// For every maximal associative + or * chain (len >= 3, internal nodes out_deg==1, non-target)
// touching high-pressure steps (live >= peak - 1), rebuild the chain in dying-first / earliest-birth
// leaf order (verifying 1 <= val <= value_limit for every intermediate) and keep any strict
// (peak, score) improvement!
inline int stage_c_rawat_associative_rotation(const PuzzleSpec& spec,
                                              FixedDag& best_dag,
                                              std::vector<int>& best_ord,
                                              int& best_pk,
                                              u128& best_sc,
                                              const Options& opts,
                                              Clock::time_point t0,
                                              double deadline_ms,
                                              Rng& rng,
                                              int& out_dp_win,
                                              int& out_dp_impr) {
    int accepted = 0;
    WeightTable wt;
    wt.init(std::max(58, best_pk + 4));
    EvalScratch scratch;

    for (int pass = 0; pass < 4; ++pass) {
        if (ms_since(t0) > deadline_ms) break;
        if (opts.stop_at_target && best_pk <= opts.target_registers) break;

        CompactDag cd = build_compact_dag(best_dag, true);
        OrderEval ev = scratch.eval_full(cd, best_ord, wt);

        // Identify maximal associative + or * roots (a node r whose op is + or *,
        // and either r is not a single-use non-target child of a same-op parent).
        std::vector<int> roots;
        for (int r = 0; r < cd.N; ++r) {
            if (!cd.active[r] || cd.is_start[r] || cd.any_unit[r]) continue;
            Op rop = best_dag.op[r];
            if (rop != Op::Add && rop != Op::Mul) continue;
            bool is_internal = false;
            if (!cd.is_target[r] && cd.out_deg[r] == 1 && !cd.children[r].empty()) {
                int par = cd.children[r][0];
                if (!cd.any_unit[par] && best_dag.op[par] == rop) is_internal = true;
            }
            if (!is_internal) roots.push_back(r);
        }

        bool pass_improved = false;
        for (int r : roots) {
            if (ms_since(t0) > deadline_ms) break;
            Op rop = best_dag.op[r];

            // Collect all internal nodes and external leaves of this maximal associative tree
            std::vector<int> internals;
            std::vector<int> leaves;
            std::vector<int> st = {r};
            while (!st.empty()) {
                int u = st.back();
                st.pop_back();
                if (u != r) internals.push_back(u);
                int a = best_dag.pred_a[u], b = best_dag.pred_b[u];
                for (int ch : {a, b}) {
                    if (ch >= 0 && !cd.is_start[ch] && !cd.is_target[ch] && !cd.any_unit[ch] &&
                        cd.out_deg[ch] == 1 && best_dag.op[ch] == rop) {
                        st.push_back(ch);
                    } else if (ch >= 0) {
                        leaves.push_back(ch);
                    }
                }
            }
            const int L = static_cast<int>(leaves.size());
            if (L < 3 || static_cast<int>(internals.size()) != L - 2) continue;

            // Check whether this chain touches the peak region (any leaf or internal live across peak-1)
            bool touches_peak = false;
            for (int u : leaves) {
                for (int t = std::max(0, ev.birth[u]); t <= std::min(cd.M - 1, ev.death[u]); ++t) {
                    if (ev.live_step[t] >= best_pk - 1) { touches_peak = true; break; }
                }
                if (touches_peak) break;
            }
            if (!touches_peak) continue;

            // Count how many times each leaf appears inside this chain vs total out_deg
            std::unordered_map<int, int> in_chain_cnt;
            for (int lf : leaves) in_chain_cnt[lf]++;

            // Try 3 deterministic Rawat leaf orderings:
            //   0: Dying-first (all consumers in chain -> earliest birth first, then smallest value)
            //   1: Earliest-birth first (pure live-range shortening)
            //   2: Smallest-value first (minimizes intermediate magnitude for value_limit safety)
            for (int mode = 0; mode < 3; ++mode) {
                std::vector<int> s_leaves = leaves;
                std::sort(s_leaves.begin(), s_leaves.end(), [&](int x, int y) {
                    if (mode == 0) {
                        bool dx = (cd.out_deg[x] == in_chain_cnt[x]);
                        bool dy = (cd.out_deg[y] == in_chain_cnt[y]);
                        if (dx != dy) return dx > dy; // dying-in-chain leaves FIRST!
                        if (ev.birth[x] != ev.birth[y]) return ev.birth[x] < ev.birth[y];
                        return best_dag.values[x] < best_dag.values[y];
                    } else if (mode == 1) {
                        if (ev.birth[x] != ev.birth[y]) return ev.birth[x] < ev.birth[y];
                        return ev.death[x] < ev.death[y];
                    } else {
                        return best_dag.values[x] < best_dag.values[y];
                    }
                });

                // Build left-deep chain using slots internals[0..L-3] and root r, verifying value_limit!
                FixedDag cand_dag = best_dag;
                bool valid_vals = true;
                int acc_node = s_leaves[0];
                uint64_t acc_val = best_dag.values[acc_node];
                for (int k = 1; k < L; ++k) {
                    int dst = (k == L - 1) ? r : internals[k - 1];
                    int rhs = s_leaves[k];
                    uint64_t nxt_val = 0;
                    if (!eval_op(rop, acc_val, best_dag.values[rhs], spec.value_limit, nxt_val)) {
                        valid_vals = false;
                        break;
                    }
                    cand_dag.pred_a[dst] = acc_node;
                    cand_dag.pred_b[dst] = rhs;
                    cand_dag.op[dst] = rop;
                    cand_dag.values[dst] = nxt_val;
                    acc_node = dst;
                    acc_val = nxt_val;
                }
                if (!valid_vals || acc_val != best_dag.values[r]) continue;

                CompactDag cand_cd = build_compact_dag(cand_dag, true);
                std::vector<int> cand_ord;
                if (!is_dag_acyclic(cand_cd, &cand_ord)) continue;

                // Warm-start order from best_ord placing rotated internals right after their operands
                {
                    std::vector<int> pos_hint(cand_cd.N, cand_cd.M * 2 + 10);
                    for (int t = 0; t < static_cast<int>(best_ord.size()); ++t) {
                        if (best_ord[t] < cand_cd.N) pos_hint[best_ord[t]] = t * 2;
                    }
                    // Give rotated internals eager positions right after their second operand so dying leaves die immediately!
                    for (int k = 1; k < L; ++k) {
                        int dst = (k == L - 1) ? r : internals[k - 1];
                        int a = cand_dag.pred_a[dst], b = cand_dag.pred_b[dst];
                        int pa = (a >= 0 && !cand_cd.is_start[a]) ? pos_hint[a] : -2;
                        int pb = (b >= 0 && !cand_cd.is_start[b]) ? pos_hint[b] : -2;
                        pos_hint[dst] = std::max(pa, pb) + 1;
                    }
                    std::vector<int> rem(cand_cd.N, 0);
                    using PQItem = std::pair<int, int>;
                    std::priority_queue<PQItem, std::vector<PQItem>, std::greater<PQItem>> pq;
                    for (int u = 0; u < cand_cd.N; ++u) {
                        if (!cand_cd.active[u] || cand_cd.is_start[u]) continue;
                        rem[u] = cand_cd.in_deg[u];
                        if (cand_cd.any_unit[u]) pq.push({pos_hint[u], u});
                        else {
                            int a = cand_cd.pred_a[u], b = cand_cd.pred_b[u];
                            if (a >= 0 && cand_cd.is_start[a]) --rem[u];
                            if (b >= 0 && b != a && cand_cd.is_start[b]) --rem[u];
                            if (rem[u] == 0) pq.push({pos_hint[u], u});
                        }
                    }
                    cand_ord.clear();
                    while (!pq.empty()) {
                        int u = pq.top().second; pq.pop();
                        cand_ord.push_back(u);
                        for (int c : cand_cd.children[u]) if (--rem[c] == 0) pq.push({pos_hint[c], c});
                    }
                    if (static_cast<int>(cand_ord.size()) != cand_cd.M) continue;
                }

                // Quick Stage A + Stage B polish
                double dl = std::min(deadline_ms, ms_since(t0) + 25.0);
                stage_a_subcone_drag_sa(cand_cd, cand_ord, wt, 3000,
                                        opts.stop_at_target, opts.target_registers, t0, dl, rng);
                auto [cpk, csc] = scratch.eval_fast(cand_cd, cand_ord, wt);
                if (cpk <= best_pk && ms_since(t0) < deadline_ms) {
                    double dp_dl = std::min(deadline_ms, ms_since(t0) + 35.0);
                    stage_b_peak_first_sos_dp(cand_cd, cand_ord, wt, std::min(opts.window_width, 15),
                                              6, 16, opts.stop_at_target, opts.target_registers,
                                              t0, dp_dl, out_dp_win, out_dp_impr);
                    std::tie(cpk, csc) = scratch.eval_fast(cand_cd, cand_ord, wt);
                }

                if (cand_cd.M <= static_cast<int>(best_ord.size()) &&
                    (cand_cd.M < static_cast<int>(best_ord.size()) || lex_better(cpk, csc, best_pk, best_sc))) {
                    best_dag = std::move(cand_dag);
                    best_ord = std::move(cand_ord);
                    best_pk = cpk;
                    best_sc = csc;
                    accepted++;
                    pass_improved = true;
                    break;
                }
            }
            if (pass_improved) break; // refresh liveness & chains
        }
        if (!pass_improved) break;
    }
    return accepted;
}

// Stage C3: Bounded 1-node (or k-node) Recomputation Fallback
// ONLY called when best_pk > target_registers AND max_recomputations > 0
// AND raw_len + 1 < incumbent_len (if incumbent_len > 0).
inline bool stage_c_bounded_recomputation(const PuzzleSpec& spec,
                                          const FixedDag& base_dag,
                                          const std::vector<int>& base_ord,
                                          int base_pk,
                                          const Options& opts,
                                          int remaining_recomps,
                                          Clock::time_point t0,
                                          double deadline_ms,
                                          Rng& rng,
                                          FixedDag& out_dag,
                                          std::vector<int>& out_ord,
                                          int& out_pk,
                                          int& out_recomps_used,
                                          int& out_dp_win,
                                          int& out_dp_impr) {
    if (remaining_recomps <= 0 || base_pk <= opts.target_registers) return false;
    if (opts.incumbent_len > 0 && static_cast<int>(base_ord.size()) + 1 >= opts.incumbent_len) {
        return false;
    }

    CompactDag cd = build_compact_dag(base_dag, true);
    WeightTable wt;
    wt.init(std::max(58, base_pk + 4));
    EvalScratch scratch;
    OrderEval ev = scratch.eval_full(cd, base_ord, wt);

    // Find bottleneck interval
    int b_first = cd.M, b_last = -1;
    std::vector<int> bsteps;
    for (int t = 0; t < cd.M; ++t) {
        if (ev.live_step[t] > opts.target_registers) {
            bsteps.push_back(t);
            b_first = std::min(b_first, t);
            b_last = std::max(b_last, t);
        }
    }
    if (bsteps.empty()) return false;

    // Fast-path 0: Exact Briggs-Cooper-Torczon 1-Op Rematerialization across the ENTIRE peak plateau [b_first, b_last]!
    // If v = a op b is live across [b_first, b_last] with NO consumer inside [b_first, b_last], and both
    // parents a, b remain live past b_last (or v == 1 via r/r), cloning v_dup right after b_last
    // kills v before b_first with ZERO parent live-range extension across the peak plateau!
    {
        auto recipes_br = discover_fixed_dag_recipes(spec, base_dag);
        for (int v = 0; v < cd.N; ++v) {
            if (!cd.active[v]) continue;
            if (!(ev.birth[v] < b_first && ev.death[v] > b_last)) continue;
            // Check no consumer strictly inside [b_first, b_last]
            bool has_mid = false;
            int earliest_post = cd.M;
            for (int c : cd.children[v]) {
                int bc = ev.birth[c];
                if (bc >= b_first && bc <= b_last) { has_mid = true; break; }
                if (bc > b_last && bc < earliest_post) earliest_post = bc;
            }
            if (has_mid || earliest_post >= cd.M) continue;

            struct BRec { int a; int b; Op op; bool unit; int place_after; };
            std::vector<BRec> brecs;
            const uint64_t vval = base_dag.values[v];
            if (vval == 1ULL && !spec.starting_values.empty()) {
                brecs.push_back({-1, -1, Op::Div, true, earliest_post - 1});
            }
            auto check_add_rec = [&](int a, int b, Op op) {
                if (a < 0 || b < 0 || a == v || b == v) return;
                // Parents must be born before earliest_post and still alive at/after b_last!
                if (ev.birth[a] < earliest_post && ev.birth[b] < earliest_post &&
                    ev.death[a] >= b_last && ev.death[b] >= b_last) {
                    // Place v_dup right after b_last (or right before earliest_post, whichever keeps a,b alive!)
                    int safe_pos = std::min({earliest_post - 1, ev.death[a], ev.death[b]});
                    if (safe_pos > b_last) {
                        brecs.push_back({a, b, op, false, safe_pos});
                    }
                }
            };
            if (!base_dag.is_start[v] &&
                !(v < static_cast<int>(base_dag.any_defined_unit.size()) && base_dag.any_defined_unit[v])) {
                check_add_rec(base_dag.pred_a[v], base_dag.pred_b[v], base_dag.op[v]);
            }
            if (v < static_cast<int>(recipes_br.size())) {
                for (const auto& r : recipes_br[v]) check_add_rec(r.a, r.b, r.op);
            }

            for (const auto& br : brecs) {
                FixedDag mod = base_dag;
                int v_dup = mod.num_nodes++;
                mod.values.push_back(vval);
                mod.is_start.push_back(false);
                mod.is_target.push_back(false);
                mod.pred_a.push_back(br.unit ? -1 : br.a);
                mod.pred_b.push_back(br.unit ? -1 : br.b);
                mod.op.push_back(br.op);
                mod.any_defined_unit.push_back(br.unit);

                int redir = 0;
                for (int c : cd.children[v]) {
                    if (ev.birth[c] > b_last) {
                        if (!br.unit && (c == br.a || c == br.b)) continue;
                        if (mod.pred_a[c] == v) mod.pred_a[c] = v_dup;
                        if (mod.pred_b[c] == v) mod.pred_b[c] = v_dup;
                        ++redir;
                    }
                }
                if (redir == 0) continue;

                CompactDag mcd = build_compact_dag(mod, true);
                std::vector<int> mord;
                if (!is_dag_acyclic(mcd, &mord)) continue;

                // Insert v_dup directly into base_ord right after step br.place_after!
                mord.clear();
                mord.reserve(mcd.M);
                bool inserted = false;
                for (int t = 0; t < static_cast<int>(base_ord.size()); ++t) {
                    if (mcd.active[base_ord[t]]) mord.push_back(base_ord[t]);
                    if (t == br.place_after) {
                        mord.push_back(v_dup);
                        inserted = true;
                    }
                }
                if (!inserted) mord.push_back(v_dup);
                if (static_cast<int>(mord.size()) != mcd.M) continue;

                auto [wpk, _wsc] = scratch.eval_fast(mcd, mord, wt);
                if (wpk <= opts.target_registers) {
                    out_dag = std::move(mod);
                    out_ord = std::move(mord);
                    out_pk = wpk;
                    out_recomps_used = 1;
                    return true;
                }
            }
        }
    }

    // Rank pass-through nodes spanning the bottleneck
    struct CandV { int v; int cov; int late_c; };
    std::vector<CandV> cands;
    for (int v = 0; v < cd.N; ++v) {
        if (!cd.active[v]) continue;
        if (ev.birth[v] >= b_last || ev.death[v] <= b_first) continue;
        int cov = 0;
        for (int s : bsteps) if (ev.birth[v] < s && s < ev.death[v]) ++cov;
        if (cov == 0) continue;
        int late_c = 0;
        for (int c : cd.children[v]) if (ev.birth[c] > b_first) ++late_c;
        if (late_c == 0) continue;
        cands.push_back({v, cov, late_c});
    }
    std::sort(cands.begin(), cands.end(), [](const CandV& a, const CandV& b) {
        if (a.cov != b.cov) return a.cov > b.cov;
        return a.late_c < b.late_c;
    });
    if (cands.size() > 20) cands.resize(20);

    auto recipes = discover_fixed_dag_recipes(spec, base_dag);

    FixedDag best_mod = base_dag;
    std::vector<int> best_m_ord = base_ord;
    int best_m_pk = base_pk;
    bool improved = false;

    for (const auto& cv : cands) {
        if (ms_since(t0) > deadline_ms) break;
        const int v = cv.v;
        const uint64_t vval = base_dag.values[v];

        struct RRec { int a; int b; Op op; bool unit; int score; };
        std::vector<RRec> rrecs;
        if (vval == 1ULL && !spec.starting_values.empty()) {
            rrecs.push_back({-1, -1, Op::Div, true, -1000});
        }
        if (!base_dag.is_start[v] &&
            !(v < static_cast<int>(base_dag.any_defined_unit.size()) && base_dag.any_defined_unit[v])) {
            int a = base_dag.pred_a[v], b = base_dag.pred_b[v];
            int sc = (ev.death[a] <= b_last ? 50 : 0) + (ev.death[b] <= b_last ? 50 : 0);
            rrecs.push_back({a, b, base_dag.op[v], false, sc});
        }
        if (v < static_cast<int>(recipes.size())) {
            for (const auto& r : recipes[v]) {
                int sc = (ev.death[r.a] <= b_last ? 50 : 0) + (ev.death[r.b] <= b_last ? 50 : 0);
                if (ev.birth[r.a] > b_first) sc -= 15;
                if (ev.birth[r.b] > b_first) sc -= 15;
                rrecs.push_back({r.a, r.b, r.op, false, sc});
            }
        }
        std::sort(rrecs.begin(), rrecs.end(), [](const RRec& x, const RRec& y) { return x.score < y.score; });
        if (rrecs.size() > 4) rrecs.resize(4);

        for (const auto& rr : rrecs) {
            if (ms_since(t0) > deadline_ms) break;
            FixedDag mod = base_dag;
            int v_dup = mod.num_nodes++;
            mod.values.push_back(vval);
            mod.is_start.push_back(false);
            mod.is_target.push_back(false);
            mod.pred_a.push_back(rr.unit ? -1 : rr.a);
            mod.pred_b.push_back(rr.unit ? -1 : rr.b);
            mod.op.push_back(rr.op);
            mod.any_defined_unit.push_back(rr.unit);

            int redir = 0;
            for (int c : cd.children[v]) {
                if (ev.birth[c] > b_first) {
                    if (!rr.unit && (c == rr.a || c == rr.b)) continue;
                    if (mod.pred_a[c] == v) mod.pred_a[c] = v_dup;
                    if (mod.pred_b[c] == v) mod.pred_b[c] = v_dup;
                    ++redir;
                }
            }
            if (redir == 0) continue;

            CompactDag mcd = build_compact_dag(mod, true);
            std::vector<int> mord;
            if (!is_dag_acyclic(mcd, &mord)) continue;

            // Warm-start mord directly from base_ord, placing v_dup right before its earliest consumer
            // (after rr.a and rr.b if non-unit), repairing via position-hinted Kahn pass!
            {
                std::vector<int> pos_hint(mcd.N, mcd.M + 10);
                for (int t = 0; t < static_cast<int>(base_ord.size()); ++t) {
                    if (base_ord[t] < mcd.N) pos_hint[base_ord[t]] = t * 2;
                }
                int earliest_c = mcd.M * 2;
                for (int c : mcd.children[v_dup]) {
                    if (pos_hint[c] < earliest_c) earliest_c = pos_hint[c];
                }
                pos_hint[v_dup] = std::max(0, earliest_c - 1);

                std::vector<int> rem(mcd.N, 0);
                using PQItem = std::pair<int, int>;
                std::priority_queue<PQItem, std::vector<PQItem>, std::greater<PQItem>> pq;
                for (int u = 0; u < mcd.N; ++u) {
                    if (!mcd.active[u] || mcd.is_start[u]) continue;
                    rem[u] = mcd.in_deg[u];
                    if (mcd.any_unit[u]) {
                        pq.push({pos_hint[u], u});
                    } else {
                        int a = mcd.pred_a[u], b = mcd.pred_b[u];
                        if (a >= 0 && mcd.is_start[a]) --rem[u];
                        if (b >= 0 && b != a && mcd.is_start[b]) --rem[u];
                        if (rem[u] == 0) pq.push({pos_hint[u], u});
                    }
                }
                mord.clear();
                while (!pq.empty()) {
                    int u = pq.top().second;
                    pq.pop();
                    mord.push_back(u);
                    for (int c : mcd.children[u]) {
                        if (--rem[c] == 0) pq.push({pos_hint[c], c});
                    }
                }
                if (static_cast<int>(mord.size()) != mcd.M) continue;
            }

            // Instant check on warm-started order before even launching SA/DP!
            auto [wpk, wsc] = scratch.eval_fast(mcd, mord, wt);
            if (wpk <= opts.target_registers) {
                out_dag = std::move(mod);
                out_ord = std::move(mord);
                out_pk = wpk;
                out_recomps_used = 1;
                return true;
            }

            Options sub_opts = opts;
            sub_opts.alt_rounds = 2;
            sub_opts.sa_iters_per_round = 8000;
            sub_opts.dp_max_passes = 10;
            sub_opts.num_init_restarts = 2;
            sub_opts.stop_at_target = true;

            double sub_dl = std::min(deadline_ms, ms_since(t0) + 120.0);
            FixedSolveOut sub = solve_fixed_dag_ab(mod, &mord, sub_opts, t0, sub_dl, rng);
            out_dp_win += sub.dp_windows;
            out_dp_impr += sub.dp_impr;

            if (sub.peak < best_m_pk) {
                best_m_pk = sub.peak;
                best_mod = std::move(mod);
                best_m_ord = std::move(sub.ord);
                improved = true;
                if (best_m_pk <= opts.target_registers) {
                    out_dag = std::move(best_mod);
                    out_ord = std::move(best_m_ord);
                    out_pk = best_m_pk;
                    out_recomps_used = 1;
                    return true;
                }
            }
        }
    }

    if (improved && remaining_recomps > 1 && best_m_pk > opts.target_registers) {
        FixedDag r_dag;
        std::vector<int> r_ord;
        int r_pk = best_m_pk;
        int r_extra = 0;
        if (stage_c_bounded_recomputation(spec, best_mod, best_m_ord, best_m_pk, opts,
                                          remaining_recomps - 1, t0, deadline_ms, rng,
                                          r_dag, r_ord, r_pk, r_extra, out_dp_win, out_dp_impr)) {
            if (r_pk < best_m_pk) {
                out_dag = std::move(r_dag);
                out_ord = std::move(r_ord);
                out_pk = r_pk;
                out_recomps_used = 1 + r_extra;
                return true;
            }
        }
    }
    return false;
}

} // namespace detail

// ============================================================================
// Public High-Level Entry Points
// ============================================================================

inline CompactionResult compact_fixed_dag(const PuzzleSpec& spec,
                                          const FixedDag& dag,
                                          const std::vector<int>* init_ord_opt = nullptr,
                                          const Options& opts = {}) {
    auto t0 = detail::Clock::now();
    CompactionResult res;
    detail::Rng rng(opts.seed);

    detail::CompactDag cd0 = detail::build_compact_dag(dag, true);
    std::vector<int> base_ord;
    if (init_ord_opt != nullptr && static_cast<int>(init_ord_opt->size()) == cd0.M) {
        base_ord = *init_ord_opt;
    } else if (!detail::is_dag_acyclic(cd0, &base_ord)) {
        res.error = "FixedDag contains a cycle";
        res.elapsed_ms = detail::ms_since(t0);
        return res;
    }

    detail::WeightTable wt;
    wt.init(58);
    detail::EvalScratch scratch;
    auto [orig_pk, orig_sc] = scratch.eval_fast(cd0, base_ord, wt);
    res.orig_len = cd0.M;
    res.orig_peak = orig_pk;

    if (cd0.M == 0) {
        res.feasible = true;
        res.valid_program = true;
        res.verified = true;
        res.elapsed_ms = detail::ms_since(t0);
        return res;
    }

    const bool has_stage_c = opts.enable_stage_c_recipes || opts.enable_stage_c_regroup;
    const bool can_recomp = (opts.max_recomputations > 0) &&
                            (opts.incumbent_len <= 0 || cd0.M + 1 < opts.incumbent_len);
    const double ab_budget = has_stage_c ? (opts.time_budget_ms * 0.50)
                                         : (can_recomp ? opts.time_budget_ms * 0.78 : opts.time_budget_ms * 0.98);

    detail::FixedSolveOut ab = detail::solve_fixed_dag_ab(dag, &base_ord, opts, t0, ab_budget, rng);
    res.stage_a_peak = ab.stage_a_peak;
    res.stage_b_peak = ab.stage_b_peak;
    res.dp_windows_solved += ab.dp_windows;
    res.dp_improvements += ab.dp_impr;

    FixedDag best_dag = dag;
    std::vector<int> best_ord = std::move(ab.ord);
    int best_pk = ab.peak;
    u128 best_sc = ab.score;

    // Stage C0: Rawat SC18 Deterministic Dying-First Associative Tree Rotation
    if (opts.enable_stage_c_regroup && !(opts.stop_at_target && best_pk <= opts.target_registers) &&
        detail::ms_since(t0) < opts.time_budget_ms) {
        double rawat_dl = std::min(opts.time_budget_ms, detail::ms_since(t0) + opts.time_budget_ms * 0.14);
        res.regroup_accepted += detail::stage_c_rawat_associative_rotation(
            spec, best_dag, best_ord, best_pk, best_sc, opts, t0, rawat_dl, rng,
            res.dp_windows_solved, res.dp_improvements);
    }

    // Stage C1+C2: Associative chain regrouping + cross-recipes
    if (has_stage_c && !(opts.stop_at_target && best_pk <= opts.target_registers) &&
        detail::ms_since(t0) < opts.time_budget_ms) {
        double c_budget = can_recomp ? (opts.time_budget_ms * 0.76) : opts.time_budget_ms;
        detail::stage_c_regroup_and_recipes(spec, best_dag, best_ord, best_pk, best_sc,
                                            opts, t0, c_budget, rng,
                                            res.regroup_accepted, res.recipe_swaps_accepted,
                                            res.dp_windows_solved, res.dp_improvements);
    }
    res.stage_c_peak = best_pk;

    // Stage C3: Bounded recomputation fallback ONLY if still > target_registers AND strictly shorter than incumbent
    if (best_pk > opts.target_registers && can_recomp &&
        detail::ms_since(t0) < opts.time_budget_ms) {
        FixedDag r_dag;
        std::vector<int> r_ord;
        int r_pk = best_pk;
        int r_used = 0;
        if (detail::stage_c_bounded_recomputation(spec, best_dag, best_ord, best_pk,
                                                  opts, opts.max_recomputations,
                                                  t0, opts.time_budget_ms, rng,
                                                  r_dag, r_ord, r_pk, r_used,
                                                  res.dp_windows_solved, res.dp_improvements)) {
            if (r_pk <= opts.target_registers) {
                best_dag = std::move(r_dag);
                best_ord = std::move(r_ord);
                best_pk = r_pk;
                res.recomps_used = r_used;
            }
        }
    }

    ScheduleResult sr = detail::allocate_registers_exact(spec, best_dag, best_ord,
                                                         opts.target_registers,
                                                         opts.verify,
                                                         opts.check_competition_limits);
    res.feasible = sr.feasible;
    res.valid_program = sr.valid_program;
    res.verified = sr.verified;
    res.final_len = sr.num_instructions;
    res.final_peak = sr.peak_registers;
    res.program = std::move(sr.program);
    res.topo_order = std::move(sr.topo_order);
    res.error = std::move(sr.error);
    res.elapsed_ms = detail::ms_since(t0);
    return res;
}

inline CompactionResult compact_program(const PuzzleSpec& spec,
                                        const std::vector<Instruction>& program,
                                        const Options& opts = {},
                                        bool deduplicate_first = false) {
    auto t0 = detail::Clock::now();
    std::string err;
    FixedDag orig_dag = reg_sched::lift_program_to_fixed_dag(spec, program, &err);
    if (!err.empty()) {
        CompactionResult er;
        er.error = err;
        er.elapsed_ms = detail::ms_since(t0);
        return er;
    }

    std::vector<int> orig_ord;
    orig_ord.reserve(program.size());
    for (int u = 0; u < orig_dag.num_nodes; ++u) {
        if (!orig_dag.is_start[u]) orig_ord.push_back(u);
    }

    const int exact_orig_pk = detail::compute_exact_backward_peak_live(program);

    if (deduplicate_first) {
        ValueGraph vg = reg_sched::lift_program_to_value_graph(spec, program, true, &err);
        if (err.empty()) {
            std::vector<int> ridx = vg.default_recipe;
            if (reg_sched::detail::check_recipe_assignment_acyclic(vg, ridx)) {
                FixedDag dedup_dag = reg_sched::detail::value_graph_to_fixed_dag(vg, ridx);
                if (dedup_dag.num_nodes < orig_dag.num_nodes) {
                    Options d_opts = opts;
                    if (d_opts.incumbent_len <= 0) d_opts.incumbent_len = static_cast<int>(program.size());
                    CompactionResult dr = compact_fixed_dag(spec, dedup_dag, nullptr, d_opts);
                    dr.orig_len = static_cast<int>(program.size());
                    dr.orig_peak = exact_orig_pk;
                    if (dr.feasible && dr.final_len < static_cast<int>(program.size())) {
                        dr.elapsed_ms = detail::ms_since(t0);
                        return dr;
                    }
                }
            }
        }
    }

    CompactionResult cr = compact_fixed_dag(spec, orig_dag, &orig_ord, opts);
    cr.orig_len = static_cast<int>(program.size());
    cr.orig_peak = exact_orig_pk;
    cr.elapsed_ms = detail::ms_since(t0);
    return cr;
}

inline CompactionResult schedule_value_set(const PuzzleSpec& spec,
                                           const std::vector<uint64_t>& value_set,
                                           const Options& opts = {}) {
    auto t0 = detail::Clock::now();
    ValueGraph vg = reg_sched::build_value_graph(spec, value_set, true);
    // Verify all targets exist in vg
    {
        std::unordered_set<uint64_t> vs(vg.values.begin(), vg.values.end());
        for (uint64_t tv : spec.targets) {
            if (!vs.count(tv)) {
                CompactionResult er;
                er.error = "target missing from value set";
                er.elapsed_ms = detail::ms_since(t0);
                return er;
            }
        }
    }
    if (!reg_sched::detail::check_recipe_assignment_acyclic(vg, vg.default_recipe)) {
        if (!reg_sched::compute_acyclic_default_recipes(vg)) {
            CompactionResult er;
            er.error = "targets unreachable in value set";
            er.elapsed_ms = detail::ms_since(t0);
            return er;
        }
    }
    FixedDag fd = reg_sched::detail::value_graph_to_fixed_dag(vg, vg.default_recipe);
    CompactionResult cr = compact_fixed_dag(spec, fd, nullptr, opts);
    cr.elapsed_ms = detail::ms_since(t0);
    return cr;
}

} // namespace sos_drag
