#pragma once

// Two-tier Min-Live Register Scheduler & Exact Interval-Graph Register Allocator:
//   - Tier 1 (~25-60 us): 4 priority topological schedulers + fast bottleneck local polish
//   - Tier 2 (on-demand rescue for new bests with peak in 49..54):
//       (a) Bottleneck-focused topological SA / local search
//       (b) reg_sched::schedule_value_set (cross-recipe discovery, 0 recomps)
//       (c) Cheap-node rematerialization rescue (only if |C| + remat < best_valid_ops)

#include "dag.hpp"
#include "io.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <numeric>
#include <vector>

namespace dag_sa {

struct LiveEval {
    int peak = 999;
    int steps_at_peak = 0;
    int peak_lo = 0;
    int peak_hi = -1;
    int64_t sum_live = 0;
    std::vector<int> topo_order;  // computed node IDs (size = num_ops)
};

// Exact O(N) liveness evaluator for a given topological ordering `ord` of computed nodes.
// Matches santa2026::verify_program's exact backward register liveness formula.
inline void evaluate_topo_order(
    const DagState& dag,
    const std::vector<int>& ord,
    LiveEval& out) {
    const int N = dag.num_nodes();
    const int S = dag.num_starts;
    const int M = static_cast<int>(ord.size());

    out.topo_order = ord;
    if (M == 0) {
        out.peak = 0;
        out.steps_at_peak = 0;
        out.peak_lo = 0;
        out.peak_hi = -1;
        out.sum_live = 0;
        return;
    }

    std::vector<int> pos(static_cast<std::size_t>(N), -1);
    for (int t = 0; t < M; ++t) {
        pos[static_cast<std::size_t>(ord[static_cast<std::size_t>(t)])] = t;
    }

    std::vector<int> last_use(static_cast<std::size_t>(N), -1);
    for (int t = 0; t < M; ++t) {
        const int u = ord[static_cast<std::size_t>(t)];
        const auto& nd = dag.nodes[static_cast<std::size_t>(u)];
        if (nd.pa >= 0 && t > last_use[static_cast<std::size_t>(nd.pa)]) {
            last_use[static_cast<std::size_t>(nd.pa)] = t;
        }
        if (nd.pb >= 0 && t > last_use[static_cast<std::size_t>(nd.pb)]) {
            last_use[static_cast<std::size_t>(nd.pb)] = t;
        }
    }

    std::vector<int> span(static_cast<std::size_t>(M), 0);
    std::vector<int> dying(static_cast<std::size_t>(M), 0);

    for (int v = 0; v < N; ++v) {
        const int lu = last_use[static_cast<std::size_t>(v)];
        if (lu < 0) continue;
        const int birth = (v < S) ? -1 : pos[static_cast<std::size_t>(v)];
        if (birth + 1 < lu) {
            span[static_cast<std::size_t>(birth + 1)] += 1;
            span[static_cast<std::size_t>(lu)] -= 1;
        }
        dying[static_cast<std::size_t>(lu)] += 1;
    }

    int cur_sp = 0;
    int pk = 0;
    int64_t sum_lv = 0;
    std::vector<int> step_lv(static_cast<std::size_t>(M), 0);
    for (int t = 0; t < M; ++t) {
        cur_sp += span[static_cast<std::size_t>(t)];
        const int d = dying[static_cast<std::size_t>(t)];
        const int lv = cur_sp + (d > 1 ? d : 1);
        step_lv[static_cast<std::size_t>(t)] = lv;
        if (lv > pk) pk = lv;
        sum_lv += lv;
    }

    int c0 = 0;
    int lo = M;
    int hi = -1;
    for (int t = 0; t < M; ++t) {
        if (step_lv[static_cast<std::size_t>(t)] == pk) {
            ++c0;
            if (t < lo) lo = t;
            if (t > hi) hi = t;
        }
    }

    out.peak = pk;
    out.steps_at_peak = c0;
    out.peak_lo = lo;
    out.peak_hi = hi;
    out.sum_live = sum_lv;
}

// Exact greedy interval-graph register allocator for a given topological order.
// Guaranteed to use <= eval.peak registers (exact for straight-line code).
inline bool emit_program_from_topo(
    const PuzzleData& pz,
    const DagState& dag,
    const std::vector<int>& ord,
    std::vector<santa2026::Instruction>& prog_out,
    int max_regs = -1) {
    const int R = (max_regs < 0) ? pz.num_registers : max_regs;
    const int N = dag.num_nodes();
    const int M = static_cast<int>(ord.size());
    if (M != dag.num_ops()) return false;

    prog_out.clear();
    prog_out.reserve(static_cast<std::size_t>(M));
    if (M == 0) return true;

    std::vector<int> last_use(static_cast<std::size_t>(N), -1);
    for (int t = 0; t < M; ++t) {
        const int u = ord[static_cast<std::size_t>(t)];
        if (u < dag.num_starts || u >= N) return false;
        const auto& nd = dag.nodes[static_cast<std::size_t>(u)];
        if (nd.pa >= 0 && t > last_use[static_cast<std::size_t>(nd.pa)]) {
            last_use[static_cast<std::size_t>(nd.pa)] = t;
        }
        if (nd.pb >= 0 && t > last_use[static_cast<std::size_t>(nd.pb)]) {
            last_use[static_cast<std::size_t>(nd.pb)] = t;
        }
    }

    std::vector<int> reg_of(static_cast<std::size_t>(N), -1);
    std::vector<uint8_t> reg_live(static_cast<std::size_t>(R), 0);

    for (int s = 0; s < dag.num_starts; ++s) {
        const int sr = dag.nodes[static_cast<std::size_t>(s)].start_reg;
        if (sr < 0 || sr >= R) return false;
        reg_of[static_cast<std::size_t>(s)] = sr;
        if (last_use[static_cast<std::size_t>(s)] >= 0) {
            reg_live[static_cast<std::size_t>(sr)] = 1;
        }
    }

    for (int t = 0; t < M; ++t) {
        const int u = ord[static_cast<std::size_t>(t)];
        const auto& nd = dag.nodes[static_cast<std::size_t>(u)];
        const int ra = reg_of[static_cast<std::size_t>(nd.pa)];
        const int rb = reg_of[static_cast<std::size_t>(nd.pb)];
        if (ra < 0 || rb < 0) return false;

        // Free any parent whose last use is THIS step (valid because i, j are read BEFORE d is written)
        int prefer_d = -1;
        if (last_use[static_cast<std::size_t>(nd.pa)] == t) {
            reg_live[static_cast<std::size_t>(ra)] = 0;
            prefer_d = ra;
        }
        if (nd.pb != nd.pa && last_use[static_cast<std::size_t>(nd.pb)] == t) {
            reg_live[static_cast<std::size_t>(rb)] = 0;
            if (prefer_d < 0) prefer_d = rb;
        }

        int rd = -1;
        if (prefer_d >= 0 && !reg_live[static_cast<std::size_t>(prefer_d)]) {
            rd = prefer_d;
        } else {
            for (int r = 0; r < R; ++r) {
                if (!reg_live[static_cast<std::size_t>(r)]) {
                    rd = r;
                    break;
                }
            }
        }
        if (rd < 0) return false;

        prog_out.push_back(santa2026::Instruction{op_to_char(nd.op), ra, rb, rd});
        if (last_use[static_cast<std::size_t>(u)] > t) {
            reg_of[static_cast<std::size_t>(u)] = rd;
            reg_live[static_cast<std::size_t>(rd)] = 1;
        } else {
            reg_of[static_cast<std::size_t>(u)] = -1;
        }
    }

    return true;
}

namespace sched_detail {

struct DagSchedMeta {
    int N = 0;
    int S = 0;
    int M = 0;
    std::vector<std::vector<int>> children;
    std::vector<int> base_in_deg;
    std::vector<int> base_rem_uses;
    std::vector<int> su_weight;
    std::vector<int> height;

    void build(const DagState& dag) {
        N = dag.num_nodes();
        S = dag.num_starts;
        M = dag.num_ops();
        children.assign(static_cast<std::size_t>(N), {});
        base_in_deg.assign(static_cast<std::size_t>(N), 0);
        base_rem_uses.assign(static_cast<std::size_t>(N), 0);
        su_weight.assign(static_cast<std::size_t>(N), 1);
        height.assign(static_cast<std::size_t>(N), 0);

        for (int u = S; u < N; ++u) {
            const auto& nd = dag.nodes[static_cast<std::size_t>(u)];
            const int a = nd.pa;
            const int b = nd.pb;
            if (a >= 0) {
                children[static_cast<std::size_t>(a)].push_back(u);
                ++base_rem_uses[static_cast<std::size_t>(a)];
                if (a >= S) ++base_in_deg[static_cast<std::size_t>(u)];
            }
            if (b >= 0 && b != a) {
                children[static_cast<std::size_t>(b)].push_back(u);
                ++base_rem_uses[static_cast<std::size_t>(b)];
                if (b >= S) ++base_in_deg[static_cast<std::size_t>(u)];
            }
        }

        // Topological pass (nodes are already in topo order!) for Sethi-Ullman weights
        for (int u = S; u < N; ++u) {
            const auto& nd = dag.nodes[static_cast<std::size_t>(u)];
            const int sa = su_weight[static_cast<std::size_t>(nd.pa)];
            const int sb = (nd.pb != nd.pa) ? su_weight[static_cast<std::size_t>(nd.pb)] : 0;
            if (nd.pb != nd.pa) {
                su_weight[static_cast<std::size_t>(u)] = (sa == sb) ? (sa + 1) : std::max(sa, sb);
            } else {
                su_weight[static_cast<std::size_t>(u)] = sa;
            }
        }

        // Reverse pass for height
        for (int u = N - 1; u >= S; --u) {
            int mh = 0;
            for (int c : children[static_cast<std::size_t>(u)]) {
                mh = std::max(mh, 1 + height[static_cast<std::size_t>(c)]);
            }
            height[static_cast<std::size_t>(u)] = mh;
        }
    }
};

// Priority list topological scheduler with heuristic mode h in {0, 1, 2, 3}.
inline void run_priority_scheduler(
    const DagState& dag,
    const DagSchedMeta& meta,
    int mode,
    FastRng& rng,
    std::vector<int>& ord_out) {
    const int N = meta.N;
    const int S = meta.S;
    const int M = meta.M;
    ord_out.clear();
    ord_out.reserve(static_cast<std::size_t>(M));
    if (M == 0) return;

    std::vector<int> rem_in = meta.base_in_deg;
    std::vector<int> rem_uses = meta.base_rem_uses;
    std::vector<int> ready;
    ready.reserve(static_cast<std::size_t>(M));
    for (int u = S; u < N; ++u) {
        if (rem_in[static_cast<std::size_t>(u)] == 0) {
            ready.push_back(u);
        }
    }

    // Small per-node noise for randomized mode 3
    std::vector<int> noise;
    if (mode == 3) {
        noise.resize(static_cast<std::size_t>(N));
        for (int u = S; u < N; ++u) noise[static_cast<std::size_t>(u)] = rng.next_int(17);
    }

    for (int step = 0; step < M; ++step) {
        int best_idx = 0;
        int best_score = std::numeric_limits<int>::min();

        for (int idx = 0; idx < static_cast<int>(ready.size()); ++idx) {
            const int u = ready[static_cast<std::size_t>(idx)];
            const auto& nd = dag.nodes[static_cast<std::size_t>(u)];
            const int a = nd.pa;
            const int b = nd.pb;

            int dying = 0;
            if (rem_uses[static_cast<std::size_t>(a)] == 1) ++dying;
            if (b != a && rem_uses[static_cast<std::size_t>(b)] == 1) ++dying;
            const int born = (meta.base_rem_uses[static_cast<std::size_t>(u)] > 0) ? 1 : 0;
            const int delta_live = born - dying;  // in [-2, +1]; smaller is better!

            int score = 0;
            const int rc = dag.reach_count[static_cast<std::size_t>(u)];
            int min_parent_rem = rem_uses[static_cast<std::size_t>(a)];
            if (b != a) min_parent_rem = std::min(min_parent_rem, rem_uses[static_cast<std::size_t>(b)]);
            if (mode == 0) {
                // Finish-Cone-First Min-Live (kill private target cones immediately!)
                score = (-delta_live) * 14000 + dying * 2500
                        + (born == 0 ? 6000 : 0)
                        - rc * 300
                        - min_parent_rem * 200
                        - meta.base_rem_uses[static_cast<std::size_t>(u)] * 80;
            } else if (mode == 1) {
                // Leaf-first + strict minimum remaining parent uses
                score = (-delta_live) * 12000
                        + (born == 0 ? 7000 : 0)
                        - min_parent_rem * 450
                        - meta.height[static_cast<std::size_t>(u)] * 120
                        - meta.base_rem_uses[static_cast<std::size_t>(u)] * 90;
            } else if (mode == 2) {
                // Minimum-height + depth-first completion + max-death
                score = (-delta_live) * 12000
                        + dying * 2500
                        + dag.depth[static_cast<std::size_t>(u)] * 150
                        - meta.height[static_cast<std::size_t>(u)] * 80
                        - rc * 150;
            } else {
                // Randomized Finish-Cone Min-Live
                score = (-delta_live) * 12000
                        + dying * 2000
                        - rc * 200
                        + noise[static_cast<std::size_t>(u)] * 180;
            }

            if (score > best_score) {
                best_score = score;
                best_idx = idx;
            }
        }

        const int u = ready[static_cast<std::size_t>(best_idx)];
        ready[static_cast<std::size_t>(best_idx)] = ready.back();
        ready.pop_back();
        ord_out.push_back(u);

        const auto& nd = dag.nodes[static_cast<std::size_t>(u)];
        --rem_uses[static_cast<std::size_t>(nd.pa)];
        if (nd.pb != nd.pa) --rem_uses[static_cast<std::size_t>(nd.pb)];

        for (int c : meta.children[static_cast<std::size_t>(u)]) {
            if (--rem_in[static_cast<std::size_t>(c)] == 0) {
                ready.push_back(c);
            }
        }
    }
}

// Bottleneck-targeted topological local search (relocates nodes across [peak_lo, peak_hi]).
inline void polish_topo_bottleneck(
    const DagState& dag,
    const DagSchedMeta& meta,
    LiveEval& best,
    int max_iters,
    int target_regs,
    bool stop_at_target,
    FastRng& rng) {
    const int N = meta.N;
    const int S = meta.S;
    const int M = meta.M;
    if (M <= 2) return;

    std::vector<int> cur = best.topo_order;
    std::vector<int> pos(static_cast<std::size_t>(N), -1);
    auto rebuild_pos = [&]() {
        std::fill(pos.begin(), pos.end(), -1);
        for (int t = 0; t < M; ++t) pos[static_cast<std::size_t>(cur[static_cast<std::size_t>(t)])] = t;
    };
    rebuild_pos();

    LiveEval cur_ev = best;
    std::vector<int> cand;
    cand.reserve(static_cast<std::size_t>(M));

    for (int it = 0; it < max_iters; ++it) {
        if (stop_at_target && best.peak <= target_regs) break;

        // Pick a node near or spanning the bottleneck window [peak_lo, peak_hi]
        int t_pick = -1;
        const int plo = cur_ev.peak_lo;
        const int phi = std::max(plo, cur_ev.peak_hi);
        if (rng.next_int(100) < 75) {
            const int lo = std::max(0, plo - 8);
            const int hi = std::min(M - 1, phi + 8);
            t_pick = lo + rng.next_int(hi - lo + 1);
        } else {
            t_pick = rng.next_int(M);
        }

        const int u = cur[static_cast<std::size_t>(t_pick)];
        const auto& nd = dag.nodes[static_cast<std::size_t>(u)];

        // Compute valid move interval [earliest, latest] preserving topological order
        int earliest = 0;
        if (nd.pa >= S) earliest = std::max(earliest, pos[static_cast<std::size_t>(nd.pa)] + 1);
        if (nd.pb >= S) earliest = std::max(earliest, pos[static_cast<std::size_t>(nd.pb)] + 1);
        int latest = M - 1;
        for (int c : meta.children[static_cast<std::size_t>(u)]) {
            latest = std::min(latest, pos[static_cast<std::size_t>(c)] - 1);
        }
        if (earliest >= latest) continue;

        int dst = t_pick;
        const int mode = rng.next_int(3);
        if (mode == 0) dst = earliest;
        else if (mode == 1) dst = latest;
        else dst = earliest + rng.next_int(latest - earliest + 1);
        if (dst == t_pick) continue;

        cand = cur;
        if (dst < t_pick) {
            for (int k = t_pick; k > dst; --k) {
                cand[static_cast<std::size_t>(k)] = cand[static_cast<std::size_t>(k - 1)];
            }
            cand[static_cast<std::size_t>(dst)] = u;
        } else {
            for (int k = t_pick; k < dst; ++k) {
                cand[static_cast<std::size_t>(k)] = cand[static_cast<std::size_t>(k + 1)];
            }
            cand[static_cast<std::size_t>(dst)] = u;
        }

        LiveEval ev;
        evaluate_topo_order(dag, cand, ev);

        bool better = (ev.peak < cur_ev.peak) ||
                      (ev.peak == cur_ev.peak && ev.steps_at_peak < cur_ev.steps_at_peak) ||
                      (ev.peak == cur_ev.peak && ev.steps_at_peak == cur_ev.steps_at_peak &&
                       ev.sum_live <= cur_ev.sum_live);
        if (better) {
            cur = std::move(cand);
            cur_ev = std::move(ev);
            rebuild_pos();
            if (cur_ev.peak < best.peak ||
                (cur_ev.peak == best.peak && cur_ev.steps_at_peak < best.steps_at_peak) ||
                (cur_ev.peak == best.peak && cur_ev.steps_at_peak == best.steps_at_peak &&
                 cur_ev.sum_live < best.sum_live)) {
                best = cur_ev;
            }
        }
    }
}

}  // namespace sched_detail

// Tier-1 Ultra-Fast Min-Live Evaluation (~25-60 us).
inline LiveEval fast_schedule(
    const DagState& dag,
    int target_regs,
    FastRng& rng,
    bool do_quick_polish = true) {
    LiveEval best;
    const int M = dag.num_ops();
    if (M == 0) {
        best.peak = 0;
        return best;
    }

    // Candidate 0a: Preserved canonical DAG order [S..N-1] (retains prior low-peak schedule!)
    {
        std::vector<int> ident(static_cast<std::size_t>(M));
        std::iota(ident.begin(), ident.end(), dag.num_starts);
        evaluate_topo_order(dag, ident, best);
    }

    // Candidate 0b: Pull-left ASAP splice on preserved order (pulls late-appended new nodes
    // right after their parents so they don't stretch early parents' live ranges across the DAG!)
    {
        std::vector<int> asap;
        asap.reserve(static_cast<std::size_t>(M));
        std::vector<int> pos_in_asap(static_cast<std::size_t>(dag.num_nodes()), -1);
        for (int u = dag.num_starts; u < dag.num_nodes(); ++u) {
            const auto& nd = dag.nodes[static_cast<std::size_t>(u)];
            int earliest = 0;
            if (nd.pa >= dag.num_starts) earliest = std::max(earliest, pos_in_asap[static_cast<std::size_t>(nd.pa)] + 1);
            if (nd.pb >= dag.num_starts) earliest = std::max(earliest, pos_in_asap[static_cast<std::size_t>(nd.pb)] + 1);
            // If node has no children (leaf target) and its parents are far earlier, pull right after parents!
            const int cur_sz = static_cast<int>(asap.size());
            int insert_at = cur_sz;
            if (dag.out_deg[static_cast<std::size_t>(u)] == 0 && earliest < cur_sz) {
                insert_at = earliest;
            }
            asap.insert(asap.begin() + insert_at, u);
            for (int k = insert_at; k < static_cast<int>(asap.size()); ++k) {
                pos_in_asap[static_cast<std::size_t>(asap[static_cast<std::size_t>(k)])] = k;
            }
        }
        LiveEval ev_asap;
        evaluate_topo_order(dag, asap, ev_asap);
        if (ev_asap.peak < best.peak ||
            (ev_asap.peak == best.peak && ev_asap.steps_at_peak < best.steps_at_peak) ||
            (ev_asap.peak == best.peak && ev_asap.steps_at_peak == best.steps_at_peak &&
             ev_asap.sum_live < best.sum_live)) {
            best = std::move(ev_asap);
        }
    }

    sched_detail::DagSchedMeta meta;
    meta.build(dag);

    std::vector<int> ord;
    LiveEval ev;
    for (int mode = 0; mode < 4; ++mode) {
        sched_detail::run_priority_scheduler(dag, meta, mode, rng, ord);
        evaluate_topo_order(dag, ord, ev);
        if (ev.peak < best.peak ||
            (ev.peak == best.peak && ev.steps_at_peak < best.steps_at_peak) ||
            (ev.peak == best.peak && ev.steps_at_peak == best.steps_at_peak &&
             ev.sum_live < best.sum_live)) {
            best = ev;
        }
    }

    // If close to or slightly over register cap, spend ~40 us polishing bottleneck!
    if (do_quick_polish && best.peak >= target_regs - 2) {
        sched_detail::polish_topo_bottleneck(dag, meta, best, 50, target_regs, false, rng);
    }
    return best;
}

// Tier-2 Thorough Rescue: attempts to pack a DagState into <= pz.num_registers
// without exceeding `max_allowed_ops` (e.g., best_valid_ops - 1 when seeking a new record,
// or best_valid_ops when seeking a tie with lower peak).
struct RescueOutcome {
    bool rescued = false;
    int rescued_by = 0;  // 1=Tier1 direct, 2=Bottleneck LS, 3=reg_sched cross-recipe, 4=remat
    VerifiedProgram verified;
};

inline RescueOutcome rescue_to_reg_cap(
    const PuzzleData& pz,
    const DagState& dag,
    const LiveEval& initial_ev,
    int max_allowed_ops,
    FastRng& rng) {
    RescueOutcome out;
    if (!dag.all_targets_covered(pz)) return out;

    const int cur_ops = dag.num_ops();
    if (cur_ops > max_allowed_ops) return out;

    // 1. Direct emit if Tier-1 already fits!
    if (initial_ev.peak <= pz.num_registers) {
        std::vector<santa2026::Instruction> prog;
        if (emit_program_from_topo(pz, dag, initial_ev.topo_order, prog, pz.num_registers)) {
            VerifiedProgram vp = dual_verify(pz, prog);
            if (vp.valid && vp.ops <= max_allowed_ops) {
                out.rescued = true;
                out.rescued_by = 1;
                out.verified = std::move(vp);
                return out;
            }
        }
    }

    // 2. Deeper bottleneck topological local search (4 restarts x 250 iters)
    sched_detail::DagSchedMeta meta;
    meta.build(dag);
    LiveEval best = initial_ev;
    std::vector<int> ord;
    LiveEval ev;
    for (int r = 0; r < 4 && best.peak > pz.num_registers; ++r) {
        sched_detail::run_priority_scheduler(dag, meta, 3, rng, ord);
        evaluate_topo_order(dag, ord, ev);
        sched_detail::polish_topo_bottleneck(dag, meta, ev, 250, pz.num_registers, true, rng);
        if (ev.peak < best.peak) best = std::move(ev);
    }
    if (best.peak <= pz.num_registers) {
        std::vector<santa2026::Instruction> prog;
        if (emit_program_from_topo(pz, dag, best.topo_order, prog, pz.num_registers)) {
            VerifiedProgram vp = dual_verify(pz, prog);
            if (vp.valid && vp.ops <= max_allowed_ops) {
                out.rescued = true;
                out.rescued_by = 2;
                out.verified = std::move(vp);
                return out;
            }
        }
    }

    // 3. reg_sched::schedule_value_set with cross-recipe discovery (0 extra ops!)
    const auto vals = dag.all_values();
    {
        reg_sched::ScheduleOptions opts;
        opts.mode = reg_sched::Mode::Fast;
        opts.target_registers = pz.num_registers;
        opts.early_stop_at_target = true;
        opts.allow_cross_recipes = true;
        opts.prune_dead_nodes = true;
        opts.max_recomputations = 0;
        opts.time_budget_ms = 25.0;
        opts.seed = rng.next_u64();
        opts.verify = true;
        reg_sched::ScheduleResult sr = reg_sched::schedule_value_set(pz.sched_spec, vals, opts);
        if (sr.feasible && sr.verified && sr.num_instructions <= max_allowed_ops) {
            auto vprog = from_rs_program(sr.program);
            VerifiedProgram vp = dual_verify(pz, vprog);
            if (vp.valid && vp.ops <= max_allowed_ops) {
                out.rescued = true;
                out.rescued_by = 3;
                out.verified = std::move(vp);
                return out;
            }
        }
    }

    // 4. Cheap-node rematerialization rescue (ONLY if cur_ops + remat <= max_allowed_ops!)
    const int remat_slack = std::min(2, max_allowed_ops - cur_ops);
    if (remat_slack >= 1 && best.peak <= pz.num_registers + 4) {
        reg_sched::ScheduleOptions opts;
        opts.mode = reg_sched::Mode::Fast;
        opts.target_registers = pz.num_registers;
        opts.early_stop_at_target = true;
        opts.allow_cross_recipes = true;
        opts.prune_dead_nodes = true;
        opts.max_recomputations = remat_slack;
        opts.time_budget_ms = 35.0;
        opts.seed = rng.next_u64();
        opts.verify = true;
        reg_sched::ScheduleResult sr = reg_sched::schedule_value_set(pz.sched_spec, vals, opts);
        if (sr.feasible && sr.verified && sr.num_instructions <= max_allowed_ops) {
            auto vprog = from_rs_program(sr.program);
            VerifiedProgram vp = dual_verify(pz, vprog);
            if (vp.valid && vp.ops <= max_allowed_ops) {
                out.rescued = true;
                out.rescued_by = 4;
                out.verified = std::move(vp);
                return out;
            }
        }
    }

    return out;
}

}  // namespace dag_sa
