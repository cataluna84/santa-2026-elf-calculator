#pragma once

#include "dag.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

namespace mps {

struct Score {
    int peak = std::numeric_limits<int>::max();
    int steps_at_peak = std::numeric_limits<int>::max();
    int64_t sum_live = std::numeric_limits<int64_t>::max();

    bool operator<(const Score& o) const {
        if (peak != o.peak) return peak < o.peak;
        if (steps_at_peak != o.steps_at_peak) return steps_at_peak < o.steps_at_peak;
        return sum_live < o.sum_live;
    }
    bool operator==(const Score& o) const {
        return peak == o.peak && steps_at_peak == o.steps_at_peak && sum_live == o.sum_live;
    }
    bool operator!=(const Score& o) const { return !(*this == o); }
};

inline double compute_smooth_energy(int peak, int c0, int c1, int c2, int64_t sum_live) {
    return 100000.0 * static_cast<double>(peak) +
           400.0 * static_cast<double>(c0) +
           28.0 * static_cast<double>(c1) +
           2.5 * static_cast<double>(c2) +
           0.01 * static_cast<double>(sum_live);
}

struct ScheduleState {
    std::vector<int> ord;        // size N: computed node IDs in execution order
    std::vector<int> pos;        // size V: -1 for starts, 0..N-1 for computed nodes
    std::vector<int> last_use;   // size V: max pos[c] over children of v, or -1
    std::vector<int> span;       // size N
    std::vector<int> dying;      // size N
    std::vector<int> step_live;  // size N
    Score score;
    int c1_near_peak = 0;  // count(step_live == peak - 1)
    int c2_near_peak = 0;  // count(step_live == peak - 2)
    double energy = 0.0;

    void evaluate(const ValueDag& dag) {
        const int N = dag.num_ops;
        const int V = dag.num_nodes;
        const int S = dag.num_starts;

        pos.assign(static_cast<size_t>(V), -1);
        for (int t = 0; t < N; ++t) {
            pos[static_cast<size_t>(ord[static_cast<size_t>(t)])] = t;
        }

        last_use.assign(static_cast<size_t>(V), -1);
        for (int t = 0; t < N; ++t) {
            const int u = ord[static_cast<size_t>(t)];
            const int np = dag.num_uparents[static_cast<size_t>(u)];
            for (int k = 0; k < np; ++k) {
                const int p = dag.uparents[static_cast<size_t>(u)][static_cast<size_t>(k)];
                if (t > last_use[static_cast<size_t>(p)]) {
                    last_use[static_cast<size_t>(p)] = t;
                }
            }
        }

        span.assign(static_cast<size_t>(N), 0);
        dying.assign(static_cast<size_t>(N), 0);
        step_live.assign(static_cast<size_t>(N), 0);

        if (N == 0) {
            score = Score{0, 0, 0};
            c1_near_peak = 0;
            c2_near_peak = 0;
            energy = 0.0;
            return;
        }

        // Difference array stored directly in `span`, then prefix-summed.
        for (int v = 0; v < V; ++v) {
            const int lu = last_use[static_cast<size_t>(v)];
            if (lu < 0) continue;
            const int dv = (v < S) ? -1 : pos[static_cast<size_t>(v)];
            if (dv + 1 < lu) {
                span[static_cast<size_t>(dv + 1)] += 1;
                span[static_cast<size_t>(lu)] -= 1;
            }
            dying[static_cast<size_t>(lu)] += 1;
        }

        int cur_sp = 0;
        int pk = 0;
        int64_t sum_lv = 0;
        for (int t = 0; t < N; ++t) {
            cur_sp += span[static_cast<size_t>(t)];
            span[static_cast<size_t>(t)] = cur_sp;
            const int d = dying[static_cast<size_t>(t)];
            const int lv = cur_sp + (d > 1 ? d : 1);
            step_live[static_cast<size_t>(t)] = lv;
            if (lv > pk) pk = lv;
            sum_lv += lv;
        }

        int c0 = 0, c1 = 0, c2 = 0;
        for (int t = 0; t < N; ++t) {
            const int lv = step_live[static_cast<size_t>(t)];
            if (lv == pk) ++c0;
            else if (lv == pk - 1) ++c1;
            else if (lv == pk - 2) ++c2;
        }
        score = Score{pk, c0, sum_lv};
        c1_near_peak = c1;
        c2_near_peak = c2;
        energy = compute_smooth_energy(pk, c0, c1, c2, sum_lv);
    }
};

inline bool is_valid_topo_order(const ValueDag& dag, const std::vector<int>& ord) {
    const int N = dag.num_ops;
    const int V = dag.num_nodes;
    const int S = dag.num_starts;
    if (static_cast<int>(ord.size()) != N) return false;
    std::vector<int> pos(static_cast<size_t>(V), -1);
    for (int t = 0; t < N; ++t) {
        int u = ord[static_cast<size_t>(t)];
        if (u < S || u >= V || pos[static_cast<size_t>(u)] != -1) return false;
        pos[static_cast<size_t>(u)] = t;
    }
    for (int t = 0; t < N; ++t) {
        int u = ord[static_cast<size_t>(t)];
        for (int k = 0; k < dag.num_uparents[static_cast<size_t>(u)]; ++k) {
            int p = dag.uparents[static_cast<size_t>(u)][static_cast<size_t>(k)];
            if (p >= S && pos[static_cast<size_t>(p)] >= t) return false;
        }
    }
    return true;
}

// Reusable scratch buffers for zero-allocation O(N) exact full-window shift sweeps.
struct ShiftScratch {
    std::vector<int> base_span;
    std::vector<int> base_dying;
    std::vector<int> cur_span;
    std::vector<int> cur_dying;
    std::vector<int> cur_live;
    std::vector<int> hist;
    std::vector<Score> slot_scores;
    std::vector<double> slot_energies;
};

struct WindowShiftResult {
    int lo = 0;
    int hi = 0;
    int best_slot = 0;
    Score best_score;
    double best_energy = std::numeric_limits<double>::infinity();
    int best_energy_slot = 0;
    Score best_energy_score;
    // Best slot strictly different from old_pos (for SA diversification), -1 if lo == hi.
    int best_alt_slot = -1;
    Score best_alt_score;
    double best_alt_energy = std::numeric_limits<double>::infinity();
};

// Exact O(N) evaluation of ALL legal insertion slots s in [lo, hi] for single node u.
// Optionally populates scratch.slot_scores and scratch.slot_energies for s in [lo, hi]
// (indexed by s - lo) when `record_all == true`.
inline WindowShiftResult evaluate_all_shifts(
    const ValueDag& dag,
    const ScheduleState& state,
    int u,
    ShiftScratch& sc,
    bool record_all = false) {
    const int N = dag.num_ops;
    const int V = dag.num_nodes;
    const int S = dag.num_starts;
    const int M = N - 1;
    const int old_pos = state.pos[static_cast<size_t>(u)];

    auto pos_prime = [old_pos, S](int v, const std::vector<int>& pos) -> int {
        if (v < S) return -1;
        int pv = pos[static_cast<size_t>(v)];
        return (pv < old_pos) ? pv : (pv - 1);
    };

    const int np = dag.num_uparents[static_cast<size_t>(u)];
    int pa[2] = {-1, -1};
    int dp_arr[2] = {-1, -1};
    int lp_arr[2] = {-1, -1};

    int lo = 0;
    for (int k = 0; k < np; ++k) {
        pa[k] = dag.uparents[static_cast<size_t>(u)][static_cast<size_t>(k)];
        dp_arr[k] = pos_prime(pa[k], state.pos);
        if (dp_arr[k] + 1 > lo) lo = dp_arr[k] + 1;
        int lp = -1;
        for (int c : dag.children[static_cast<size_t>(pa[k])]) {
            if (c == u) continue;
            int pc = pos_prime(c, state.pos);
            if (pc > lp) lp = pc;
        }
        lp_arr[k] = lp;
    }

    int hi = M;
    int lu = -1;
    for (int c : dag.children[static_cast<size_t>(u)]) {
        int pc = pos_prime(c, state.pos);
        if (pc < hi) hi = pc;
        if (pc > lu) lu = pc;
    }

    WindowShiftResult res;
    res.lo = lo;
    res.hi = hi;
    res.best_slot = old_pos;
    res.best_score = state.score;
    res.best_energy = state.energy;
    res.best_energy_slot = old_pos;
    res.best_energy_score = state.score;
    res.best_alt_slot = -1;

    if (lo == hi) {
        if (record_all) {
            sc.slot_scores.assign(1, state.score);
            sc.slot_energies.assign(1, state.energy);
        }
        return res;
    }

    sc.base_span.assign(static_cast<size_t>(M + 1), 0);
    sc.base_dying.assign(static_cast<size_t>(M), 0);

    for (int v = 0; v < V; ++v) {
        if (v == u) continue;
        if (np >= 1 && v == pa[0]) continue;
        if (np >= 2 && v == pa[1]) continue;
        int raw_lu = state.last_use[static_cast<size_t>(v)];
        if (raw_lu < 0) continue;
        int lv = (raw_lu < old_pos) ? raw_lu : (raw_lu - 1);
        int dv = (v < S) ? -1 : pos_prime(v, state.pos);
        if (dv + 1 < lv) {
            sc.base_span[static_cast<size_t>(dv + 1)] += 1;
            sc.base_span[static_cast<size_t>(lv)] -= 1;
        }
        sc.base_dying[static_cast<size_t>(lv)] += 1;
    }

    int acc = 0;
    for (int k = 0; k < M; ++k) {
        acc += sc.base_span[static_cast<size_t>(k)];
        sc.base_span[static_cast<size_t>(k)] = acc;
    }

    sc.cur_span.assign(sc.base_span.begin(), sc.base_span.begin() + M);
    sc.cur_dying.assign(sc.base_dying.begin(), sc.base_dying.begin() + M);

    // Add initial contributions at s = lo
    if (lu >= 0) {
        for (int k = lo; k < lu; ++k) sc.cur_span[static_cast<size_t>(k)] += 1;
        sc.cur_dying[static_cast<size_t>(lu)] += 1;
    }
    for (int idx = 0; idx < np; ++idx) {
        const int dp = dp_arr[idx];
        const int lp = lp_arr[idx];
        if (lp >= lo) {
            for (int k = dp + 1; k < lp; ++k) sc.cur_span[static_cast<size_t>(k)] += 1;
            sc.cur_dying[static_cast<size_t>(lp)] += 1;
        } else {
            for (int k = dp + 1; k < lo; ++k) sc.cur_span[static_cast<size_t>(k)] += 1;
        }
    }

    const int hist_sz = V + 8;
    sc.hist.assign(static_cast<size_t>(hist_sz), 0);
    sc.cur_live.resize(static_cast<size_t>(M));

    int cur_max_live = 0;
    int64_t cur_sum_live = 0;
    for (int k = 0; k < M; ++k) {
        const int d = sc.cur_dying[static_cast<size_t>(k)];
        const int lv = sc.cur_span[static_cast<size_t>(k)] + (d > 1 ? d : 1);
        sc.cur_live[static_cast<size_t>(k)] = lv;
        sc.hist[static_cast<size_t>(lv)] += 1;
        if (lv > cur_max_live) cur_max_live = lv;
        cur_sum_live += lv;
    }

    if (record_all) {
        sc.slot_scores.resize(static_cast<size_t>(hi - lo + 1));
        sc.slot_energies.resize(static_cast<size_t>(hi - lo + 1));
    }

    bool init_best = false;
    for (int s = lo; s <= hi; ++s) {
        int cnt_ge = 0;
        int cnt_lt = 0;
        for (int idx = 0; idx < np; ++idx) {
            if (lp_arr[idx] >= s) ++cnt_ge;
            else ++cnt_lt;
        }
        const int base_at_u = (s < M) ? (sc.base_span[static_cast<size_t>(s)] + sc.base_dying[static_cast<size_t>(s)]) : 0;
        const int live_u = base_at_u + cnt_ge + (cnt_lt > 1 ? cnt_lt : 1);
        const int pk = (cur_max_live > live_u) ? cur_max_live : live_u;
        const int c0 = sc.hist[static_cast<size_t>(pk)] + (live_u == pk ? 1 : 0);
        const int c1 = (pk >= 1 ? sc.hist[static_cast<size_t>(pk - 1)] : 0) + (live_u == pk - 1 ? 1 : 0);
        const int c2 = (pk >= 2 ? sc.hist[static_cast<size_t>(pk - 2)] : 0) + (live_u == pk - 2 ? 1 : 0);
        const int64_t sum_lv = cur_sum_live + live_u;

        const Score sc_s{pk, c0, sum_lv};
        const double en_s = compute_smooth_energy(pk, c0, c1, c2, sum_lv);

        if (record_all) {
            sc.slot_scores[static_cast<size_t>(s - lo)] = sc_s;
            sc.slot_energies[static_cast<size_t>(s - lo)] = en_s;
        }

        if (!init_best || sc_s < res.best_score) {
            res.best_score = sc_s;
            res.best_slot = s;
        }
        if (!init_best || en_s < res.best_energy) {
            res.best_energy = en_s;
            res.best_energy_slot = s;
            res.best_energy_score = sc_s;
        }
        init_best = true;

        if (s != old_pos && (res.best_alt_slot < 0 || en_s < res.best_alt_energy)) {
            res.best_alt_slot = s;
            res.best_alt_score = sc_s;
            res.best_alt_energy = en_s;
        }

        // Advance s -> s + 1: only index k = s changes!
        if (s < hi) {
            const int old_lv = sc.cur_live[static_cast<size_t>(s)];
            if (lu >= 0) sc.cur_span[static_cast<size_t>(s)] -= 1;
            for (int idx = 0; idx < np; ++idx) {
                if (lp_arr[idx] < s) {
                    sc.cur_span[static_cast<size_t>(s)] += 1;
                } else if (lp_arr[idx] == s) {
                    sc.cur_span[static_cast<size_t>(s)] += 1;
                    sc.cur_dying[static_cast<size_t>(s)] -= 1;
                }
            }
            const int nd = sc.cur_dying[static_cast<size_t>(s)];
            const int new_lv = sc.cur_span[static_cast<size_t>(s)] + (nd > 1 ? nd : 1);
            sc.cur_live[static_cast<size_t>(s)] = new_lv;
            sc.hist[static_cast<size_t>(old_lv)] -= 1;
            sc.hist[static_cast<size_t>(new_lv)] += 1;
            cur_sum_live += (new_lv - old_lv);
            if (new_lv > cur_max_live) {
                cur_max_live = new_lv;
            } else {
                while (cur_max_live > 0 && sc.hist[static_cast<size_t>(cur_max_live)] == 0) {
                    --cur_max_live;
                }
            }
        }
    }

    return res;
}

inline void apply_single_node_shift(std::vector<int>& ord, int old_pos, int new_pos) {
    if (old_pos == new_pos) return;
    int u = ord[static_cast<size_t>(old_pos)];
    if (new_pos < old_pos) {
        for (int t = old_pos; t > new_pos; --t) {
            ord[static_cast<size_t>(t)] = ord[static_cast<size_t>(t - 1)];
        }
    } else {
        for (int t = old_pos; t < new_pos; ++t) {
            ord[static_cast<size_t>(t)] = ord[static_cast<size_t>(t + 1)];
        }
    }
    ord[static_cast<size_t>(new_pos)] = u;
}

}  // namespace mps
