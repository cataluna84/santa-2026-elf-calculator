#pragma once

#include "dag.hpp"
#include "liveness.hpp"
#include "portfolio.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace mps {

struct MoveStats {
    uint64_t shift_tries = 0;
    uint64_t shift_accepts = 0;
    uint64_t block_tries = 0;
    uint64_t block_accepts = 0;
    uint64_t swap_tries = 0;
    uint64_t swap_accepts = 0;
    uint64_t lns_tries = 0;
    uint64_t lns_accepts = 0;
    uint64_t rewire_tries = 0;
    uint64_t rewire_accepts = 0;
    uint64_t dce_op_wins = 0;
    uint64_t ils_kicks = 0;
};

struct SolverOptions {
    double seconds_budget = 45.0;
    double pure_topo_fraction = 0.62;  // 62% pure fixed-DAG topo, 38% cross-recipe + topo
    int threads = 4;
    uint64_t seed = 10201;
    bool enable_cross_recipes = true;
    int stage_a_fwd_prio = 520;
    int stage_a_rev_prio = 520;
    int stage_a_dfs = 80;
};

struct OptimizeResult {
    ValueDag best_dag;
    std::vector<int> best_ord;
    Score best_score;

    Score init_score;
    Score stage_a_score;
    Score pure_topo_score;
    int stage_a_best_strategy = 0;

    MoveStats stats;
    double stage_a_ms = 0.0;
    double stage_b_ms = 0.0;
    double stage_c_ms = 0.0;
};

// ============================================================================
// Exact Steepest-Descent Single-Node Polish (O(N^2) per pass, ~0.15ms for N=300)
// ============================================================================
inline int steepest_descent_polish(
    const ValueDag& dag,
    ScheduleState& state,
    ShiftScratch& sc,
    int max_passes = 4) {
    const int N = dag.num_ops;
    if (N <= 1) return 0;
    int improvements = 0;
    std::vector<int> nodes(static_cast<size_t>(N));
    for (int pass = 0; pass < max_passes; ++pass) {
        bool any = false;
        // Visit nodes in order of highest local pressure first
        for (int t = 0; t < N; ++t) nodes[static_cast<size_t>(t)] = state.ord[static_cast<size_t>(t)];
        std::sort(nodes.begin(), nodes.end(), [&](int a, int b) {
            return state.step_live[static_cast<size_t>(state.pos[static_cast<size_t>(a)])] >
                   state.step_live[static_cast<size_t>(state.pos[static_cast<size_t>(b)])];
        });
        for (int u : nodes) {
            int old_p = state.pos[static_cast<size_t>(u)];
            auto res = evaluate_all_shifts(dag, state, u, sc, false);
            if (res.best_score < state.score && res.best_slot != old_p) {
                apply_single_node_shift(state.ord, old_p, res.best_slot);
                state.evaluate(dag);
                ++improvements;
                any = true;
            }
        }
        if (!any) break;
    }
    return improvements;
}

// ============================================================================
// Move 4 Helper: Boundary-Aware Exact Local LNS Window Rescheduler (Beam + Greedy)
// ============================================================================
inline bool lns_reschedule_window(
    const ValueDag& dag,
    const ScheduleState& state,
    int L,
    int R,
    int beam_width,
    int rand_trials,
    const std::vector<uint64_t>& zobrist,
    Rng& rng,
    std::vector<int>& out_window_ord) {
    const int W = R - L + 1;
    const int V = dag.num_nodes;
    const int S = dag.num_starts;
    if (W < 3) return false;

    // Map global node id -> local index [0..W-1], or -1 if outside window
    std::vector<int> local_id(static_cast<size_t>(V), -1);
    std::vector<int> w_nodes(static_cast<size_t>(W));
    for (int i = 0; i < W; ++i) {
        int u = state.ord[static_cast<size_t>(L + i)];
        w_nodes[static_cast<size_t>(i)] = u;
        local_id[static_cast<size_t>(u)] = i;
    }

    // Track all relevant values: any v in W_nodes OR any parent of a node in W_nodes.
    // We assign compact tracking IDs 0..K-1 to values that can change liveness inside [L, R].
    std::vector<int> val_slot(static_cast<size_t>(V), -1);
    std::vector<uint16_t> init_rem_w;
    std::vector<uint8_t> survives_past_R;
    int init_live = 0;

    auto ensure_val = [&](int v) -> int {
        int slot = val_slot[static_cast<size_t>(v)];
        if (slot >= 0) return slot;
        slot = static_cast<int>(init_rem_w.size());
        val_slot[static_cast<size_t>(v)] = slot;
        init_rem_w.push_back(0);
        bool past_r = (state.last_use[static_cast<size_t>(v)] > R);
        survives_past_R.push_back(past_r ? 1 : 0);
        return slot;
    };

    // Count window-internal in-degrees and per-value consumer counts inside W
    std::vector<uint8_t> init_indeg(static_cast<size_t>(W), 0);
    std::vector<std::array<int, 2>> w_par_slots(static_cast<size_t>(W), {-1, -1});
    std::vector<uint8_t> w_num_par(static_cast<size_t>(W), 0);
    std::vector<int> w_self_slot(static_cast<size_t>(W), -1);
    std::vector<std::vector<int>> w_children(static_cast<size_t>(W));

    for (int i = 0; i < W; ++i) {
        int u = w_nodes[static_cast<size_t>(i)];
        w_self_slot[static_cast<size_t>(i)] = ensure_val(u);
    }
    for (int i = 0; i < W; ++i) {
        int u = w_nodes[static_cast<size_t>(i)];
        int np = dag.num_uparents[static_cast<size_t>(u)];
        w_num_par[static_cast<size_t>(i)] = static_cast<uint8_t>(np);
        for (int k = 0; k < np; ++k) {
            int p = dag.uparents[static_cast<size_t>(u)][static_cast<size_t>(k)];
            int ps = ensure_val(p);
            w_par_slots[static_cast<size_t>(i)][static_cast<size_t>(k)] = ps;
            ++init_rem_w[static_cast<size_t>(ps)];
            int lp = local_id[static_cast<size_t>(p)];
            if (lp >= 0) {
                ++init_indeg[static_cast<size_t>(i)];
                w_children[static_cast<size_t>(lp)].push_back(i);
            }
        }
    }

    // Count exact number of values live entering step L:
    // Any value v defined before L (v < S or pos[v] < L) whose last_use >= L.
    for (int v = 0; v < V; ++v) {
        int lu = state.last_use[static_cast<size_t>(v)];
        if (lu < L) continue;
        int dv = (v < S) ? -1 : state.pos[static_cast<size_t>(v)];
        if (dv < L) ++init_live;
    }

    const int K = static_cast<int>(init_rem_w.size());
    Score best_w_score;
    bool have_best = false;
    std::vector<int> best_local_ord(static_cast<size_t>(W));

    // Evaluate original window order as baseline
    {
        std::vector<uint16_t> rem = init_rem_w;
        int cur_lv = init_live;
        int pk = 0, at_pk = 0;
        int64_t sum_lv = 0;
        for (int i = 0; i < W; ++i) {
            int dying = 0;
            for (int k = 0; k < w_num_par[static_cast<size_t>(i)]; ++k) {
                int ps = w_par_slots[static_cast<size_t>(i)][static_cast<size_t>(k)];
                if (!survives_past_R[static_cast<size_t>(ps)] && rem[static_cast<size_t>(ps)] == 1) ++dying;
            }
            int sp = cur_lv - dying;
            int sl = sp + (dying > 1 ? dying : 1);
            int ss = w_self_slot[static_cast<size_t>(i)];
            int surv = (survives_past_R[static_cast<size_t>(ss)] || rem[static_cast<size_t>(ss)] > 0) ? 1 : 0;
            cur_lv = sp + surv;
            for (int k = 0; k < w_num_par[static_cast<size_t>(i)]; ++k) {
                --rem[static_cast<size_t>(w_par_slots[static_cast<size_t>(i)][static_cast<size_t>(k)])];
            }
            if (sl > pk) { pk = sl; at_pk = 1; }
            else if (sl == pk) { ++at_pk; }
            sum_lv += sl;
            best_local_ord[static_cast<size_t>(i)] = i;
        }
        best_w_score = Score{pk, at_pk, sum_lv};
        have_best = true;
    }

    // 1) Fast randomized boundary-aware greedy trials
    std::vector<uint8_t> indeg(static_cast<size_t>(W));
    std::vector<uint16_t> rem(static_cast<size_t>(K));
    std::vector<int> ready;
    ready.reserve(static_cast<size_t>(W));
    std::vector<int> trial_ord(static_cast<size_t>(W));

    for (int tr = 0; tr < rand_trials; ++tr) {
        indeg = init_indeg;
        rem = init_rem_w;
        ready.clear();
        for (int i = 0; i < W; ++i) {
            if (indeg[static_cast<size_t>(i)] == 0) ready.push_back(i);
        }
        double w_surv = -(4.0 + 10.0 * rng.next_f64());  // strongly delay values surviving past R!
        double w_dying = 6.0 + 12.0 * rng.next_f64();    // strongly prioritize killing dying values early!
        double w_rem = -(0.5 + 3.0 * rng.next_f64());
        double w_noise = 0.5 + 2.5 * rng.next_f64();

        int cur_lv = init_live;
        int pk = 0, at_pk = 0;
        int64_t sum_lv = 0;

        for (int step = 0; step < W; ++step) {
            int bidx = 0;
            double bsc = -1e18;
            for (size_t rpos = 0; rpos < ready.size(); ++rpos) {
                int i = ready[rpos];
                int dying = 0;
                int min_r = 100;
                for (int k = 0; k < w_num_par[static_cast<size_t>(i)]; ++k) {
                    int ps = w_par_slots[static_cast<size_t>(i)][static_cast<size_t>(k)];
                    if (!survives_past_R[static_cast<size_t>(ps)]) {
                        int rv = rem[static_cast<size_t>(ps)];
                        if (rv == 1) ++dying;
                        if (rv < min_r) min_r = rv;
                    }
                }
                if (min_r == 100) min_r = 4;
                int ss = w_self_slot[static_cast<size_t>(i)];
                int past_r = survives_past_R[static_cast<size_t>(ss)] ? 1 : 0;
                int has_w_ch = (rem[static_cast<size_t>(ss)] > 0) ? 1 : 0;
                int delta = ((past_r || has_w_ch) ? 1 : 0) - dying;
                double sc = -10.0 * delta + w_dying * dying + w_surv * past_r +
                            w_rem * min_r + w_noise * rng.next_f64();
                if (sc > bsc) {
                    bsc = sc;
                    bidx = static_cast<int>(rpos);
                }
            }
            int i = ready[static_cast<size_t>(bidx)];
            ready[static_cast<size_t>(bidx)] = ready.back();
            ready.pop_back();
            trial_ord[static_cast<size_t>(step)] = i;

            int dying = 0;
            for (int k = 0; k < w_num_par[static_cast<size_t>(i)]; ++k) {
                int ps = w_par_slots[static_cast<size_t>(i)][static_cast<size_t>(k)];
                if (!survives_past_R[static_cast<size_t>(ps)] && rem[static_cast<size_t>(ps)] == 1) ++dying;
            }
            int sp = cur_lv - dying;
            int sl = sp + (dying > 1 ? dying : 1);
            int ss = w_self_slot[static_cast<size_t>(i)];
            int surv = (survives_past_R[static_cast<size_t>(ss)] || rem[static_cast<size_t>(ss)] > 0) ? 1 : 0;
            cur_lv = sp + surv;
            for (int k = 0; k < w_num_par[static_cast<size_t>(i)]; ++k) {
                --rem[static_cast<size_t>(w_par_slots[static_cast<size_t>(i)][static_cast<size_t>(k)])];
            }
            for (int ch : w_children[static_cast<size_t>(i)]) {
                if (--indeg[static_cast<size_t>(ch)] == 0) ready.push_back(ch);
            }
            if (sl > pk) { pk = sl; at_pk = 1; }
            else if (sl == pk) { ++at_pk; }
            sum_lv += sl;
        }
        Score ts{pk, at_pk, sum_lv};
        if (!have_best || ts < best_w_score) {
            best_w_score = ts;
            best_local_ord = trial_ord;
            have_best = true;
        }
    }

    // 2) Boundary-aware exact local beam search
    if (beam_width > 0) {
        struct WState {
            std::vector<int> ord;
            std::vector<uint8_t> indeg;
            std::vector<uint16_t> rem;
            std::vector<int> ready;
            int cur_lv = 0;
            int pk = 0;
            int at_pk = 0;
            int64_t sum_lv = 0;
            uint64_t zh = 0;
        };
        WState root;
        root.ord.reserve(static_cast<size_t>(W));
        root.indeg = init_indeg;
        root.rem = init_rem_w;
        root.cur_lv = init_live;
        for (int i = 0; i < W; ++i) {
            if (root.indeg[static_cast<size_t>(i)] == 0) root.ready.push_back(i);
        }
        std::vector<WState> beam;
        beam.push_back(std::move(root));

        struct WCand {
            int bidx;
            int rpos;
            int i;
            int nlv;
            int npk;
            int nat;
            int64_t nsum;
            uint64_t zh;
            double rkey;
        };
        std::vector<WCand> cands;
        std::unordered_map<uint64_t, size_t> seen;

        for (int step = 0; step < W; ++step) {
            cands.clear();
            seen.clear();
            seen.reserve(static_cast<size_t>(beam.size() * 12 + 16));
            for (int bidx = 0; bidx < static_cast<int>(beam.size()); ++bidx) {
                const auto& st = beam[static_cast<size_t>(bidx)];
                for (int rpos = 0; rpos < static_cast<int>(st.ready.size()); ++rpos) {
                    int i = st.ready[static_cast<size_t>(rpos)];
                    int dying = 0;
                    for (int k = 0; k < w_num_par[static_cast<size_t>(i)]; ++k) {
                        int ps = w_par_slots[static_cast<size_t>(i)][static_cast<size_t>(k)];
                        if (!survives_past_R[static_cast<size_t>(ps)] && st.rem[static_cast<size_t>(ps)] == 1) ++dying;
                    }
                    int sp = st.cur_lv - dying;
                    int sl = sp + (dying > 1 ? dying : 1);
                    int ss = w_self_slot[static_cast<size_t>(i)];
                    int past_r = survives_past_R[static_cast<size_t>(ss)] ? 1 : 0;
                    int surv = (past_r || st.rem[static_cast<size_t>(ss)] > 0) ? 1 : 0;
                    int nlv = sp + surv;
                    int npk = std::max(st.pk, sl);
                    int nat = (npk > st.pk) ? 1 : (st.at_pk + (sl == npk ? 1 : 0));
                    int64_t nsum = st.sum_lv + sl;
                    uint64_t zh = st.zh ^ zobrist[static_cast<size_t>(w_nodes[static_cast<size_t>(i)])];
                    double rkey = 100000.0 * npk + 300.0 * nat + 22.0 * nlv + 8.0 * past_r +
                                  0.05 * static_cast<double>(nsum) + 0.25 * rng.next_f64();

                    auto it = seen.find(zh);
                    if (it != seen.end()) {
                        if (rkey < cands[it->second].rkey) {
                            cands[it->second] = WCand{bidx, rpos, i, nlv, npk, nat, nsum, zh, rkey};
                        }
                    } else {
                        seen[zh] = cands.size();
                        cands.push_back(WCand{bidx, rpos, i, nlv, npk, nat, nsum, zh, rkey});
                    }
                }
            }
            const int keep = std::min(static_cast<int>(cands.size()), beam_width);
            if (keep < static_cast<int>(cands.size())) {
                std::nth_element(cands.begin(), cands.begin() + keep, cands.end(),
                                 [](const WCand& a, const WCand& b) { return a.rkey < b.rkey; });
                cands.resize(static_cast<size_t>(keep));
            }
            std::vector<WState> nbeam;
            nbeam.reserve(static_cast<size_t>(keep));
            for (const auto& c : cands) {
                WState ns = beam[static_cast<size_t>(c.bidx)];
                ns.ord.push_back(c.i);
                ns.ready[static_cast<size_t>(c.rpos)] = ns.ready.back();
                ns.ready.pop_back();
                for (int k = 0; k < w_num_par[static_cast<size_t>(c.i)]; ++k) {
                    --ns.rem[static_cast<size_t>(w_par_slots[static_cast<size_t>(c.i)][static_cast<size_t>(k)])];
                }
                for (int ch : w_children[static_cast<size_t>(c.i)]) {
                    if (--ns.indeg[static_cast<size_t>(ch)] == 0) ns.ready.push_back(ch);
                }
                ns.cur_lv = c.nlv;
                ns.pk = c.npk;
                ns.at_pk = c.nat;
                ns.sum_lv = c.nsum;
                ns.zh = c.zh;
                nbeam.push_back(std::move(ns));
            }
            beam = std::move(nbeam);
        }

        for (const auto& st : beam) {
            Score bs{st.pk, st.at_pk, st.sum_lv};
            if (bs < best_w_score) {
                best_w_score = bs;
                best_local_ord = st.ord;
            }
        }
    }

    out_window_ord.resize(static_cast<size_t>(W));
    bool changed = false;
    for (int i = 0; i < W; ++i) {
        if (best_local_ord[static_cast<size_t>(i)] != i) changed = true;
        out_window_ord[static_cast<size_t>(i)] = w_nodes[static_cast<size_t>(best_local_ord[static_cast<size_t>(i)])];
    }
    return changed;
}

// ============================================================================
// Helper: Pick a node biased toward the peak-live plateau (either at or spanning peak)
// ============================================================================
inline int pick_peak_biased_node(const ValueDag& dag, const ScheduleState& state, Rng& rng, std::vector<int>& peak_steps) {
    const int N = dag.num_ops;
    const int S = dag.num_starts;
    const int V = dag.num_nodes;
    const int pk = state.score.peak;

    double r = rng.next_f64();
    if (r < 0.22) {
        return S + rng.next_int(N);
    }

    peak_steps.clear();
    const int thresh = (r < 0.65) ? pk : (pk - 1);
    for (int t = 0; t < N; ++t) {
        if (state.step_live[static_cast<size_t>(t)] >= thresh) peak_steps.push_back(t);
    }
    if (peak_steps.empty()) return S + rng.next_int(N);
    int t_pk = peak_steps[static_cast<size_t>(rng.next_int(static_cast<int>(peak_steps.size())))];

    if (r < 0.55) {
        // Pick a value spanning across t_pk: either move it later (if computed) or move its last consumer earlier!
        int chosen = -1;
        int seen_cnt = 0;
        for (int v = 0; v < V; ++v) {
            int lu = state.last_use[static_cast<size_t>(v)];
            if (lu <= t_pk) continue;
            int dv = (v < S) ? -1 : state.pos[static_cast<size_t>(v)];
            if (dv < t_pk) {
                ++seen_cnt;
                if (rng.next_int(seen_cnt) == 0) chosen = v;
            }
        }
        if (chosen >= 0) {
            if (chosen >= S && (rng.next_u64() & 1ULL)) return chosen;
            return state.ord[static_cast<size_t>(state.last_use[static_cast<size_t>(chosen)])];
        }
    }

    int jitter = rng.next_int(5) - 2;
    int t = std::clamp(t_pk + jitter, 0, N - 1);
    return state.ord[static_cast<size_t>(t)];
}

// ============================================================================
// Helper: Apply a valid sub-cone block shift move (Move 2)
// ============================================================================
inline bool try_subcone_block_shift(
    const ValueDag& dag,
    ScheduleState& state,
    double temp,
    Rng& rng,
    std::vector<int>& peak_steps,
    MoveStats& mstats) {
    const int N = dag.num_ops;
    const int S = dag.num_starts;
    const int V = dag.num_nodes;
    if (N < 4) return false;
    ++mstats.block_tries;

    const int root = pick_peak_biased_node(dag, state, rng, peak_steps);
    const int max_k = std::min(10, std::max(2, N / 12));
    const int target_k = 2 + rng.next_int(max_k - 1);

    std::vector<uint8_t> in_b(static_cast<size_t>(V), 0);
    std::vector<int> block;
    block.reserve(static_cast<size_t>(target_k));

    int mode = rng.next_int(3);
    if (mode == 0) {
        // Backward private/ancestor sub-cone pull
        in_b[static_cast<size_t>(root)] = 1;
        block.push_back(root);
        for (size_t idx = 0; idx < block.size() && static_cast<int>(block.size()) < target_k; ++idx) {
            int u = block[idx];
            for (int k = 0; k < dag.num_uparents[static_cast<size_t>(u)]; ++k) {
                int p = dag.uparents[static_cast<size_t>(u)][static_cast<size_t>(k)];
                if (p >= S && !in_b[static_cast<size_t>(p)] && static_cast<int>(block.size()) < target_k) {
                    // Prefer private or low-fanout parents
                    if (dag.children[static_cast<size_t>(p)].size() <= 2 || rng.next_f64() < 0.35) {
                        in_b[static_cast<size_t>(p)] = 1;
                        block.push_back(p);
                    }
                }
            }
        }
    } else if (mode == 1) {
        // Forward descendant cluster push
        in_b[static_cast<size_t>(root)] = 1;
        block.push_back(root);
        for (size_t idx = 0; idx < block.size() && static_cast<int>(block.size()) < target_k; ++idx) {
            int u = block[idx];
            for (int c : dag.children[static_cast<size_t>(u)]) {
                if (!in_b[static_cast<size_t>(c)] && static_cast<int>(block.size()) < target_k) {
                    if (std::abs(state.pos[static_cast<size_t>(c)] - state.pos[static_cast<size_t>(u)]) <= 25 || rng.next_f64() < 0.4) {
                        in_b[static_cast<size_t>(c)] = 1;
                        block.push_back(c);
                    }
                }
            }
        }
    } else {
        // Contiguous small block around root
        int p0 = state.pos[static_cast<size_t>(root)];
        int L = std::max(0, p0 - rng.next_int(target_k));
        int R = std::min(N - 1, L + target_k - 1);
        for (int t = L; t <= R; ++t) {
            int u = state.ord[static_cast<size_t>(t)];
            in_b[static_cast<size_t>(u)] = 1;
            block.push_back(u);
        }
    }

    if (block.size() < 2) return false;

    // Sort block by current position so internal topological order is preserved
    std::sort(block.begin(), block.end(), [&](int a, int b) {
        return state.pos[static_cast<size_t>(a)] < state.pos[static_cast<size_t>(b)];
    });

    const int Bsz = static_cast<int>(block.size());
    const int M = N - Bsz;
    std::vector<int> ord_p;
    ord_p.reserve(static_cast<size_t>(M));
    std::vector<int> pos_p(static_cast<size_t>(V), -1);
    for (int t = 0; t < N; ++t) {
        int u = state.ord[static_cast<size_t>(t)];
        if (!in_b[static_cast<size_t>(u)]) {
            pos_p[static_cast<size_t>(u)] = static_cast<int>(ord_p.size());
            ord_p.push_back(u);
        }
    }

    int lo = 0;
    int hi = M;
    for (int u : block) {
        for (int k = 0; k < dag.num_uparents[static_cast<size_t>(u)]; ++k) {
            int p = dag.uparents[static_cast<size_t>(u)][static_cast<size_t>(k)];
            if (p >= S && !in_b[static_cast<size_t>(p)]) {
                lo = std::max(lo, pos_p[static_cast<size_t>(p)] + 1);
            }
        }
        for (int c : dag.children[static_cast<size_t>(u)]) {
            if (!in_b[static_cast<size_t>(c)]) {
                hi = std::min(hi, pos_p[static_cast<size_t>(c)]);
            }
        }
    }
    if (lo > hi) return false;

    // Sample candidate insertion slots in [lo, hi]
    int slots[8];
    int n_slots = 0;
    auto add_slot = [&](int s) {
        for (int i = 0; i < n_slots; ++i) if (slots[i] == s) return;
        if (n_slots < 8) slots[n_slots++] = s;
    };
    add_slot(lo);
    add_slot(hi);
    if (hi > lo) add_slot((lo + hi) / 2);
    for (int i = 0; i < 5 && hi > lo; ++i) {
        add_slot(lo + rng.next_int(hi - lo + 1));
    }

    ScheduleState best_cand;
    bool have = false;
    ScheduleState cand;
    cand.ord.resize(static_cast<size_t>(N));

    for (int si = 0; si < n_slots; ++si) {
        int s = slots[si];
        int idx = 0;
        for (int t = 0; t < s; ++t) cand.ord[static_cast<size_t>(idx++)] = ord_p[static_cast<size_t>(t)];
        for (int u : block) cand.ord[static_cast<size_t>(idx++)] = u;
        for (int t = s; t < M; ++t) cand.ord[static_cast<size_t>(idx++)] = ord_p[static_cast<size_t>(t)];
        cand.evaluate(dag);
        if (!have || cand.energy < best_cand.energy || (cand.energy == best_cand.energy && cand.score < best_cand.score)) {
            best_cand = cand;
            have = true;
        }
    }

    if (!have) return false;
    double dE = best_cand.energy - state.energy;
    if (dE <= 0.0 || (temp > 1e-6 && rng.next_f64() < std::exp(-dE / temp))) {
        if (best_cand.ord != state.ord) {
            state = std::move(best_cand);
            ++mstats.block_accepts;
            return true;
        }
    }
    return false;
}

// ============================================================================
// Helper: Apply Independent Pair Swap (Move 3)
// ============================================================================
inline bool try_pair_swap(
    const ValueDag& dag,
    ScheduleState& state,
    double temp,
    Rng& rng,
    std::vector<int>& peak_steps,
    MoveStats& mstats) {
    const int N = dag.num_ops;
    const int S = dag.num_starts;
    if (N < 2) return false;
    ++mstats.swap_tries;

    int u = pick_peak_biased_node(dag, state, rng, peak_steps);
    int p1 = state.pos[static_cast<size_t>(u)];
    int span_lim = std::min(N - 1, 1 + rng.next_int(40));
    int p2 = (rng.next_u64() & 1ULL) ? std::min(N - 1, p1 + span_lim) : std::max(0, p1 - span_lim);
    if (p1 == p2) return false;
    if (p1 > p2) std::swap(p1, p2);

    int a = state.ord[static_cast<size_t>(p1)];
    int b = state.ord[static_cast<size_t>(p2)];

    // Exact legality check for swapping a (at p1) and b (at p2 > p1)
    for (int c : dag.children[static_cast<size_t>(a)]) {
        if (state.pos[static_cast<size_t>(c)] <= p2) return false;
    }
    for (int k = 0; k < dag.num_uparents[static_cast<size_t>(b)]; ++k) {
        int par = dag.uparents[static_cast<size_t>(b)][static_cast<size_t>(k)];
        if (par >= S && state.pos[static_cast<size_t>(par)] >= p1) return false;
    }

    ScheduleState cand = state;
    std::swap(cand.ord[static_cast<size_t>(p1)], cand.ord[static_cast<size_t>(p2)]);
    cand.evaluate(dag);

    double dE = cand.energy - state.energy;
    if (dE <= 0.0 || (temp > 1e-6 && rng.next_f64() < std::exp(-dE / temp))) {
        state = std::move(cand);
        ++mstats.swap_accepts;
        return true;
    }
    return false;
}

// ============================================================================
// Helper: Apply Acyclic Cross-Recipe Rewiring (Move 5 — Stage C)
// ============================================================================
inline bool try_cross_recipe_rewire(
    ValueDag& dag,
    ScheduleState& state,
    ShiftScratch& sc,
    double temp,
    Rng& rng,
    std::vector<int>& peak_steps,
    MoveStats& mstats,
    bool& triggered_dce) {
    triggered_dce = false;
    const int N = dag.num_ops;
    const int S = dag.num_starts;
    if (N < 2) return false;
    ++mstats.rewire_tries;

    int u = pick_peak_biased_node(dag, state, rng, peak_steps);
    if (dag.is_unit_zero_dep[static_cast<size_t>(u)]) return false;
    const auto& recs = dag.cross_recipes[static_cast<size_t>(u)];
    if (recs.empty()) return false;

    const int pu = state.pos[static_cast<size_t>(u)];
    const int old_p1 = dag.p1[static_cast<size_t>(u)];
    const int old_p2 = dag.p2[static_cast<size_t>(u)];
    const Op old_op = dag.op[static_cast<size_t>(u)];

    // Collect valid acyclic alternatives at current pos[u]: pos[a] < pos[u] && pos[b] < pos[u]
    int best_ridx = -1;
    Score best_sc = state.score;
    double best_en = std::numeric_limits<double>::infinity();
    bool best_creates_dead = false;
    int best_shift_slot = pu;

    auto set_recipe = [&](int na, int nb, Op nop) {
        // Remove u from old parents' children
        for (int k = 0; k < dag.num_uparents[static_cast<size_t>(u)]; ++k) {
            int p = dag.uparents[static_cast<size_t>(u)][static_cast<size_t>(k)];
            auto& ch = dag.children[static_cast<size_t>(p)];
            for (size_t i = 0; i < ch.size(); ++i) {
                if (ch[i] == u) {
                    ch[i] = ch.back();
                    ch.pop_back();
                    break;
                }
            }
        }
        dag.p1[static_cast<size_t>(u)] = na;
        dag.p2[static_cast<size_t>(u)] = nb;
        dag.op[static_cast<size_t>(u)] = nop;
        dag.uparents[static_cast<size_t>(u)][0] = na;
        dag.children[static_cast<size_t>(na)].push_back(u);
        if (nb != na) {
            dag.uparents[static_cast<size_t>(u)][1] = nb;
            dag.num_uparents[static_cast<size_t>(u)] = 2;
            dag.children[static_cast<size_t>(nb)].push_back(u);
        } else {
            dag.uparents[static_cast<size_t>(u)][1] = -1;
            dag.num_uparents[static_cast<size_t>(u)] = 1;
        }
    };

    const int n_try = std::min(static_cast<int>(recs.size()), 12);
    const int start_off = rng.next_int(static_cast<int>(recs.size()));
    ScheduleState tmp_state;
    tmp_state.ord = state.ord;

    for (int t = 0; t < n_try; ++t) {
        int ridx = (start_off + t) % static_cast<int>(recs.size());
        const auto& r = recs[static_cast<size_t>(ridx)];
        if (r.op == old_op && r.a == old_p1 && r.b == old_p2) continue;
        int pa = (r.a < S) ? -1 : state.pos[static_cast<size_t>(r.a)];
        int pb = (r.b < S) ? -1 : state.pos[static_cast<size_t>(r.b)];
        if (pa >= pu || pb >= pu) continue;

        set_recipe(r.a, r.b, r.op);

        // Check if an old parent became dead (non-start, non-target, 0 children)
        bool creates_dead = false;
        if (old_p1 >= S && !dag.is_target[static_cast<size_t>(old_p1)] && dag.children[static_cast<size_t>(old_p1)].empty()) {
            creates_dead = true;
        }
        if (old_p2 >= S && old_p2 != old_p1 && !dag.is_target[static_cast<size_t>(old_p2)] && dag.children[static_cast<size_t>(old_p2)].empty()) {
            creates_dead = true;
        }

        tmp_state.evaluate(dag);
        auto wres = evaluate_all_shifts(dag, tmp_state, u, sc, false);
        double cand_en = wres.best_energy;
        Score cand_sc = wres.best_energy_score;
        int cand_slot = wres.best_energy_slot;

        if (creates_dead && cand_sc.peak <= dag.num_registers) {
            // Immediate strict op win!
            best_ridx = ridx;
            best_sc = cand_sc;
            best_en = cand_en;
            best_creates_dead = true;
            best_shift_slot = cand_slot;
            set_recipe(old_p1, old_p2, old_op);
            break;
        }

        if (best_ridx < 0 || cand_en < best_en || (cand_en == best_en && cand_sc < best_sc)) {
            best_ridx = ridx;
            best_sc = cand_sc;
            best_en = cand_en;
            best_shift_slot = cand_slot;
        }

        set_recipe(old_p1, old_p2, old_op);
    }

    if (best_ridx < 0) return false;

    double dE = best_en - state.energy;
    if (best_creates_dead || dE <= 0.0 || (temp > 1e-6 && rng.next_f64() < std::exp(-dE / temp))) {
        const auto& r = recs[static_cast<size_t>(best_ridx)];
        set_recipe(r.a, r.b, r.op);
        if (best_shift_slot != pu) apply_single_node_shift(state.ord, pu, best_shift_slot);
        if (best_creates_dead) {
            if (prune_dead_nodes_in_place(dag, state.ord)) {
                dag.build_cross_recipes(48);
                triggered_dce = true;
                ++mstats.dce_op_wins;
            }
        }
        state.evaluate(dag);
        ++mstats.rewire_accepts;
        return true;
    }
    return false;
}

// ============================================================================
// ILS Perturbation Kick (escaping stubborn local basins)
// ============================================================================
inline void apply_ils_kick(
    const ValueDag& dag,
    ScheduleState& state,
    const std::vector<uint64_t>& zobrist,
    Rng& rng) {
    const int N = dag.num_ops;
    if (N < 6) return;

    // 1) Randomly reschedule 2 small windows with high noise
    for (int k = 0; k < 2; ++k) {
        int W = std::min(N, 12 + rng.next_int(16));
        int L = rng.next_int(N - W + 1);
        int R = L + W - 1;
        std::vector<int> w_ord;
        if (lns_reschedule_window(dag, state, L, R, 0, 1, zobrist, rng, w_ord)) {
            for (int i = 0; i < W; ++i) state.ord[static_cast<size_t>(L + i)] = w_ord[static_cast<size_t>(i)];
            state.evaluate(dag);
        }
    }
    // 2) Perform 6-12 random legal single-node shifts
    const int S = dag.num_starts;
    const int shifts = 6 + rng.next_int(7);
    for (int i = 0; i < shifts; ++i) {
        int u = S + rng.next_int(N);
        int old_p = state.pos[static_cast<size_t>(u)];
        int lo = 0;
        for (int k = 0; k < dag.num_uparents[static_cast<size_t>(u)]; ++k) {
            int p = dag.uparents[static_cast<size_t>(u)][static_cast<size_t>(k)];
            if (p >= S) {
                int pp = state.pos[static_cast<size_t>(p)];
                int p_prime = (pp < old_p) ? pp : (pp - 1);
                lo = std::max(lo, p_prime + 1);
            }
        }
        int hi = N - 1;
        for (int c : dag.children[static_cast<size_t>(u)]) {
            int pc = state.pos[static_cast<size_t>(c)];
            int c_prime = (pc < old_p) ? pc : (pc - 1);
            hi = std::min(hi, c_prime);
        }
        if (hi > lo) {
            int np = lo + rng.next_int(hi - lo + 1);
            if (np != old_p) {
                apply_single_node_shift(state.ord, old_p, np);
                state.evaluate(dag);
            }
        }
    }
}

// ============================================================================
// Main Multi-Thread Optimizer (Stage A Portfolio -> Stage B Pure Topo -> Stage C Cross-Recipe)
// ============================================================================
inline OptimizeResult optimize_dag(
    const ValueDag& initial_dag,
    const std::vector<int>& init_ord,
    const SolverOptions& opt) {
    using Clock = std::chrono::steady_clock;
    const auto t_start = Clock::now();

    OptimizeResult out;
    out.best_dag = initial_dag;
    out.best_ord = init_ord;
    {
        ScheduleState s0;
        s0.ord = init_ord;
        s0.evaluate(initial_dag);
        out.init_score = s0.score;
        out.best_score = s0.score;
        out.stage_a_score = s0.score;
        out.pure_topo_score = s0.score;
    }

    if (initial_dag.num_ops <= 2) return out;

    // ------------------------------------------------------------------------
    // Stage A: Parallel Diverse Portfolio (4 threads partition 1,100+ starts)
    // ------------------------------------------------------------------------
    const auto t_a0 = Clock::now();
    const int n_threads = std::max(1, opt.threads);
    std::vector<std::vector<PortfolioEntry>> thread_pools(static_cast<size_t>(n_threads));

    {
        std::vector<std::thread> workers;
        workers.reserve(static_cast<size_t>(n_threads));
        for (int tid = 0; tid < n_threads; ++tid) {
            workers.emplace_back([&, tid]() {
                uint64_t tseed = opt.seed + static_cast<uint64_t>(tid + 1) * 0x9e3779b97f4a7c15ULL;
                int fwd_n = std::max(40, opt.stage_a_fwd_prio / n_threads);
                int rev_n = std::max(40, opt.stage_a_rev_prio / n_threads);
                int dfs_n = std::max(12, opt.stage_a_dfs / n_threads);
                thread_pools[static_cast<size_t>(tid)] = run_stage_a_portfolio(
                    initial_dag, init_ord, tseed, fwd_n, rev_n, dfs_n, 8);
            });
        }
        for (auto& th : workers) th.join();
    }

    std::vector<PortfolioEntry> merged_pool;
    for (auto& tp : thread_pools) {
        for (auto& e : tp) merged_pool.push_back(std::move(e));
    }
    std::sort(merged_pool.begin(), merged_pool.end(),
              [](const auto& a, const auto& b) { return a.score < b.score; });

    // Polish top 4 Stage A entries immediately with steepest descent
    {
        ShiftScratch sc;
        int pol_cnt = std::min(4, static_cast<int>(merged_pool.size()));
        for (int i = 0; i < pol_cnt; ++i) {
            ScheduleState st;
            st.ord = merged_pool[static_cast<size_t>(i)].ord;
            st.evaluate(initial_dag);
            steepest_descent_polish(initial_dag, st, sc, 4);
            merged_pool[static_cast<size_t>(i)].ord = std::move(st.ord);
            merged_pool[static_cast<size_t>(i)].score = st.score;
        }
        std::sort(merged_pool.begin(), merged_pool.end(),
                  [](const auto& a, const auto& b) { return a.score < b.score; });
    }

    out.stage_a_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_a0).count();
    if (!merged_pool.empty()) {
        out.stage_a_score = merged_pool[0].score;
        out.stage_a_best_strategy = merged_pool[0].strategy_id;
        if (merged_pool[0].score < out.best_score) {
            out.best_score = merged_pool[0].score;
            out.best_ord = merged_pool[0].ord;
        }
    }

    double elapsed_a = std::chrono::duration<double>(Clock::now() - t_start).count();
    double rem_budget = std::max(0.1, opt.seconds_budget - elapsed_a);
    double stage_b_sec = opt.enable_cross_recipes ? (rem_budget * opt.pure_topo_fraction) : rem_budget;
    double stage_c_sec = opt.enable_cross_recipes ? (rem_budget - stage_b_sec) : 0.0;

    // Precompute zobrist table for LNS
    std::vector<uint64_t> base_zobrist(static_cast<size_t>(initial_dag.num_nodes));
    {
        Rng zrng(opt.seed ^ 0xfeedfacecafebeefULL);
        for (int v = 0; v < initial_dag.num_nodes; ++v) base_zobrist[static_cast<size_t>(v)] = zrng.next_u64();
    }

    // Helper lambda to run a parallel SA/ILS/LNS phase
    auto run_parallel_phase = [&](bool allow_rewire, double phase_sec,
                                  const ValueDag& seed_dag,
                                  const std::vector<std::vector<int>>& seed_ords,
                                  ValueDag& phase_best_dag,
                                  std::vector<int>& phase_best_ord,
                                  Score& phase_best_score,
                                  MoveStats& agg_stats) {
        if (phase_sec <= 0.02) return;
        const auto phase_deadline = Clock::now() + std::chrono::duration_cast<Clock::duration>(
            std::chrono::duration<double>(phase_sec));

        std::mutex best_mtx;
        ValueDag shared_dag = seed_dag;
        std::vector<int> shared_ord = phase_best_ord;
        Score shared_score = phase_best_score;
        int shared_ops = shared_dag.num_ops;

        std::vector<MoveStats> tstats(static_cast<size_t>(n_threads));
        std::vector<std::thread> workers;
        workers.reserve(static_cast<size_t>(n_threads));

        for (int tid = 0; tid < n_threads; ++tid) {
            workers.emplace_back([&, tid]() {
                Rng rng(opt.seed + static_cast<uint64_t>(tid + 1) * 0xbf58476d1ce4e5b9ULL +
                        (allow_rewire ? 0x123456789abcdef0ULL : 0ULL));
                ValueDag dag = seed_dag;
                if (allow_rewire && dag.cross_recipes.empty()) {
                    dag.build_cross_recipes(48);
                }

                ScheduleState state;
                state.ord = seed_ords[static_cast<size_t>(tid) % seed_ords.size()];
                state.evaluate(dag);

                ScheduleState local_best = state;
                ValueDag local_best_dag = dag;

                ShiftScratch sc;
                std::vector<int> peak_steps;
                peak_steps.reserve(static_cast<size_t>(dag.num_ops));
                std::vector<uint64_t> ztab = base_zobrist;

                auto is_strictly_better = [&](int ops_a, const Score& sc_a, int ops_b, const Score& sc_b) -> bool {
                    if (ops_a != ops_b) {
                        // Prefer fewer ops ONLY when peak <= num_registers
                        bool a_ok = (sc_a.peak <= dag.num_registers);
                        bool b_ok = (sc_b.peak <= dag.num_registers);
                        if (a_ok && !b_ok) return true;
                        if (!a_ok && b_ok) return false;
                        return ops_a < ops_b;
                    }
                    return sc_a < sc_b;
                };

                auto publish_if_better = [&]() {
                    if (is_strictly_better(dag.num_ops, state.score, local_best_dag.num_ops, local_best.score)) {
                        local_best = state;
                        local_best_dag = dag;
                    }
                    std::lock_guard<std::mutex> lk(best_mtx);
                    if (is_strictly_better(dag.num_ops, state.score, shared_ops, shared_score)) {
                        shared_ops = dag.num_ops;
                        shared_score = state.score;
                        shared_ord = state.ord;
                        shared_dag = dag;
                    }
                };
                publish_if_better();

                double temp = 1600.0;
                const double temp_min = 35.0;
                const double temp_max = 2800.0;
                uint64_t iter = 0;
                uint64_t no_imp = 0;
                auto last_sync = Clock::now();

                while (true) {
                    if ((iter & 63ULL) == 0ULL && Clock::now() >= phase_deadline) break;
                    ++iter;

                    double u_move = rng.next_f64();
                    bool accepted = false;

                    if (allow_rewire && u_move < 0.14) {
                        bool dce_hit = false;
                        accepted = try_cross_recipe_rewire(
                            dag, state, sc, temp, rng, peak_steps, tstats[static_cast<size_t>(tid)], dce_hit);
                        if (dce_hit) {
                            ztab.resize(static_cast<size_t>(dag.num_nodes));
                            for (int v = 0; v < dag.num_nodes; ++v) ztab[static_cast<size_t>(v)] = rng.next_u64();
                            steepest_descent_polish(dag, state, sc, 3);
                        }
                    } else if (u_move < (allow_rewire ? 0.62 : 0.56)) {
                        // Move 1: Peak-focused O(N) exact full-window single-node shift
                        ++tstats[static_cast<size_t>(tid)].shift_tries;
                        int u = pick_peak_biased_node(dag, state, rng, peak_steps);
                        int old_p = state.pos[static_cast<size_t>(u)];
                        auto res = evaluate_all_shifts(dag, state, u, sc, false);
                        int cand_slot = -1;
                        double cand_en = state.energy;
                        if (res.best_energy < state.energy - 1e-9 && res.best_energy_slot != old_p) {
                            cand_slot = res.best_energy_slot;
                            cand_en = res.best_energy;
                        } else if (res.best_alt_slot >= 0) {
                            cand_slot = res.best_alt_slot;
                            cand_en = res.best_alt_energy;
                        }
                        if (cand_slot >= 0) {
                            double dE = cand_en - state.energy;
                            if (dE <= 0.0 || (temp > 1e-6 && rng.next_f64() < std::exp(-dE / temp))) {
                                apply_single_node_shift(state.ord, old_p, cand_slot);
                                state.evaluate(dag);
                                ++tstats[static_cast<size_t>(tid)].shift_accepts;
                                accepted = true;
                            }
                        }
                    } else if (u_move < (allow_rewire ? 0.78 : 0.75)) {
                        // Move 2: Connected sub-cone / block shift
                        accepted = try_subcone_block_shift(
                            dag, state, temp, rng, peak_steps, tstats[static_cast<size_t>(tid)]);
                    } else if (u_move < (allow_rewire ? 0.89 : 0.88)) {
                        // Move 3: Independent pair swap
                        accepted = try_pair_swap(
                            dag, state, temp, rng, peak_steps, tstats[static_cast<size_t>(tid)]);
                    } else {
                        // Move 4: Guided LNS Ruin-and-Reschedule Window covering peak plateau
                        ++tstats[static_cast<size_t>(tid)].lns_tries;
                        peak_steps.clear();
                        for (int t = 0; t < dag.num_ops; ++t) {
                            if (state.step_live[static_cast<size_t>(t)] >= state.score.peak - 1) {
                                peak_steps.push_back(t);
                            }
                        }
                        int center = peak_steps.empty()
                                         ? rng.next_int(dag.num_ops)
                                         : peak_steps[static_cast<size_t>(rng.next_int(static_cast<int>(peak_steps.size())))];
                        int W = std::min(dag.num_ops, 16 + rng.next_int(29));  // [16..44]
                        int L = std::clamp(center - rng.next_int(W), 0, dag.num_ops - W);
                        int R = L + W - 1;
                        std::vector<int> w_ord;
                        int bw = (W <= 30) ? 28 : 18;
                        if (lns_reschedule_window(dag, state, L, R, bw, 12, ztab, rng, w_ord)) {
                            ScheduleState cand = state;
                            for (int i = 0; i < W; ++i) cand.ord[static_cast<size_t>(L + i)] = w_ord[static_cast<size_t>(i)];
                            cand.evaluate(dag);
                            double dE = cand.energy - state.energy;
                            if (dE <= 0.0 || (temp > 1e-6 && rng.next_f64() < std::exp(-dE / temp))) {
                                state = std::move(cand);
                                ++tstats[static_cast<size_t>(tid)].lns_accepts;
                                accepted = true;
                            }
                        }
                    }

                    if (accepted && is_strictly_better(dag.num_ops, state.score, local_best_dag.num_ops, local_best.score)) {
                        if (state.score.peak < local_best.score.peak || dag.num_ops < local_best_dag.num_ops) {
                            steepest_descent_polish(dag, state, sc, 3);
                        }
                        publish_if_better();
                        no_imp = 0;
                    } else {
                        ++no_imp;
                    }

                    // Geometric cooling with adaptive reheating & ILS perturbation
                    temp *= 0.9992;
                    if (temp < temp_min) temp = temp_min;

                    if (no_imp >= 2200) {
                        no_imp = 0;
                        ++tstats[static_cast<size_t>(tid)].ils_kicks;
                        // Adopt shared global best 50% of the time before kicking!
                        bool adopt_global = (rng.next_f64() < 0.55);
                        if (adopt_global) {
                            std::lock_guard<std::mutex> lk(best_mtx);
                            dag = shared_dag;
                            if (allow_rewire && dag.cross_recipes.empty()) dag.build_cross_recipes(48);
                            state.ord = shared_ord;
                            state.evaluate(dag);
                            ztab.resize(static_cast<size_t>(dag.num_nodes));
                            for (int v = 0; v < dag.num_nodes; ++v) ztab[static_cast<size_t>(v)] = rng.next_u64();
                        } else {
                            dag = local_best_dag;
                            state = local_best;
                        }
                        apply_ils_kick(dag, state, ztab, rng);
                        temp = temp_max * (0.5 + 0.5 * rng.next_f64());
                    }

                    // Periodic sync with global best every 4 seconds
                    if ((iter & 255ULL) == 0ULL) {
                        auto now = Clock::now();
                        if (std::chrono::duration<double>(now - last_sync).count() >= 4.0) {
                            last_sync = now;
                            std::lock_guard<std::mutex> lk(best_mtx);
                            if (shared_score.peak + 1 < state.score.peak && rng.next_f64() < 0.6) {
                                dag = shared_dag;
                                if (allow_rewire && dag.cross_recipes.empty()) dag.build_cross_recipes(48);
                                state.ord = shared_ord;
                                state.evaluate(dag);
                                ztab.resize(static_cast<size_t>(dag.num_nodes));
                                for (int v = 0; v < dag.num_nodes; ++v) ztab[static_cast<size_t>(v)] = rng.next_u64();
                            }
                        }
                    }
                }

                // Final polish of local best before exit
                steepest_descent_polish(local_best_dag, local_best, sc, 4);
                dag = std::move(local_best_dag);
                state = std::move(local_best);
                publish_if_better();
            });
        }
        for (auto& th : workers) th.join();

        phase_best_dag = std::move(shared_dag);
        phase_best_ord = std::move(shared_ord);
        phase_best_score = shared_score;
        for (const auto& ts : tstats) {
            agg_stats.shift_tries += ts.shift_tries;
            agg_stats.shift_accepts += ts.shift_accepts;
            agg_stats.block_tries += ts.block_tries;
            agg_stats.block_accepts += ts.block_accepts;
            agg_stats.swap_tries += ts.swap_tries;
            agg_stats.swap_accepts += ts.swap_accepts;
            agg_stats.lns_tries += ts.lns_tries;
            agg_stats.lns_accepts += ts.lns_accepts;
            agg_stats.rewire_tries += ts.rewire_tries;
            agg_stats.rewire_accepts += ts.rewire_accepts;
            agg_stats.dce_op_wins += ts.dce_op_wins;
            agg_stats.ils_kicks += ts.ils_kicks;
        }
    };

    // ------------------------------------------------------------------------
    // Stage B: Pure Fixed-DAG Topological SA/ILS + Sub-cone + Pair Swap + LNS
    // ------------------------------------------------------------------------
    const auto t_b0 = Clock::now();
    std::vector<std::vector<int>> seed_ords;
    for (int i = 0; i < n_threads; ++i) {
        if (i < static_cast<int>(merged_pool.size())) {
            seed_ords.push_back(merged_pool[static_cast<size_t>(i)].ord);
        } else {
            seed_ords.push_back(out.best_ord);
        }
    }

    run_parallel_phase(false, stage_b_sec, out.best_dag, seed_ords,
                       out.best_dag, out.best_ord, out.best_score, out.stats);
    out.pure_topo_score = out.best_score;
    out.stage_b_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_b0).count();

    // ------------------------------------------------------------------------
    // Stage C: Acyclic Cross-Recipe Rewiring (Exact Same Value Set V) + Topo SA/LNS
    // ------------------------------------------------------------------------
    if (opt.enable_cross_recipes && stage_c_sec > 0.05) {
        const auto t_c0 = Clock::now();
        ValueDag c_seed_dag = out.best_dag;
        c_seed_dag.build_cross_recipes(48);
        std::vector<std::vector<int>> c_seeds(static_cast<size_t>(n_threads), out.best_ord);
        run_parallel_phase(true, stage_c_sec, c_seed_dag, c_seeds,
                           out.best_dag, out.best_ord, out.best_score, out.stats);
        out.stage_c_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_c0).count();
    }

    return out;
}

}  // namespace mps
