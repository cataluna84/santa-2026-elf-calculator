#pragma once

// Paradigm A: Whole-Program Constructive Chokudai / Beam Search (`beam_whole_slp`).
// Cold-starts strictly from starting_values, deduplicates states by Zobrist hash of
// (sorted live values, remaining target mask), expands 1-op moves, 2-op trunk macros
// (a*b +/- c, (a+/-b)*c, (a*b+/-c)/d), and exact 1/2/3-op target-finishing chains
// under any of the 3 whole-set heuristics (H_cone, H_resid, H_hcub_cold).

#include "common.hpp"
#include "heuristics.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <set>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

namespace lab_c {

struct BeamConfig {
    HeurKind heur = HeurKind::H_RESID;
    double time_limit_sec = 30.0;
    int beam_width = 256;          // max stored states per depth
    int chokudai_c = 2;            // pops per depth per sweep
    int branch_1op = 10;           // top 1-op D1 candidates per expansion
    int max_2op_macros = 6;        // max 2-op trunk/target macros per expansion
    int max_3op_finishers = 4;     // max 3-op target finishers per expansion
    uint64_t seed = 20262601ULL;
};

struct BeamResult {
    bool valid = false;
    int best_ops = 0;
    int init_greedy_ops = 0;
    int peak_live = 0;
    std::string best_json;
    SsaDag best_dag;
    uint64_t states_expanded = 0;
    uint64_t states_pushed = 0;
    uint64_t sweeps = 0;
    uint64_t restarts = 0;
    double elapsed_s = 0.0;
    double time_to_best_s = 0.0;
};

namespace detail_beam {

struct StepRec {
    int32_t parent = -1;
    uint64_t val = 0;
    uint64_t a = 0;
    uint64_t b = 0;
    Op op = Op::Add;
};

struct BeamState {
    double h = 0.0;
    uint64_t tie = 0;
    std::vector<uint64_t> live;  // sorted unique, <= registers
    uint64_t rem = 0;
    uint64_t zhash = 0;
    int32_t step_id = -1;
    int16_t depth = 0;

    bool operator<(const BeamState& o) const noexcept {
        if (h != o.h) return h < o.h;
        if (rem != o.rem) return std::popcount(rem) < std::popcount(o.rem);
        return tie < o.tie;
    }
};

inline uint64_t compute_zhash(const std::vector<uint64_t>& live, uint64_t rem) noexcept {
    uint64_t h = splitmix64(rem ^ 0x9e3779b97f4a7c15ULL);
    for (uint64_t v : live) h ^= splitmix64(v);
    return h;
}

inline bool reconstruct_dag_from_arena(const PuzzleData& pz,
                                       const std::vector<StepRec>& arena,
                                       int32_t tail_step,
                                       const std::vector<ChainStep>* extra_steps,
                                       SsaDag& out_dag) {
    std::vector<ChainStep> seq;
    int32_t cur = tail_step;
    while (cur >= 0) {
        const auto& r = arena[static_cast<size_t>(cur)];
        seq.push_back(ChainStep{r.val, r.a, r.b, r.op});
        cur = r.parent;
    }
    std::reverse(seq.begin(), seq.end());
    if (extra_steps) {
        for (const auto& s : *extra_steps) seq.push_back(s);
    }

    std::unordered_set<uint64_t> tset(pz.targets.begin(), pz.targets.end());
    std::unordered_map<uint64_t, int> val_to_id;
    out_dag.nodes.clear();
    for (uint64_t sv : pz.starting_values) {
        if (val_to_id.find(sv) == val_to_id.end()) {
            int id = static_cast<int>(out_dag.nodes.size());
            val_to_id[sv] = id;
            out_dag.nodes.push_back(DagNode{sv, -1, -1, Op::Add, true, tset.count(sv) > 0});
        }
    }
    for (const auto& s : seq) {
        if (val_to_id.find(s.val) != val_to_id.end()) continue;
        auto ita = val_to_id.find(s.a);
        auto itb = val_to_id.find(s.b);
        if (ita == val_to_id.end() || itb == val_to_id.end()) {
            // Fallback to full value-set acyclic reconstruction
            std::vector<uint64_t> all_v = pz.starting_values;
            for (const auto& st : seq) all_v.push_back(st.val);
            return value_set_to_ssa_dag(pz, all_v, out_dag);
        }
        uint64_t chk = 0;
        if (!eval_op(s.op, s.a, s.b, pz.value_limit, chk) || chk != s.val) return false;
        int id = static_cast<int>(out_dag.nodes.size());
        val_to_id[s.val] = id;
        out_dag.nodes.push_back(DagNode{s.val, ita->second, itb->second, s.op, false, tset.count(s.val) > 0});
    }
    out_dag.prune_dead();
    return out_dag.covers_all_targets(pz);
}

}  // namespace detail_beam

inline BeamResult run_beam_whole_slp(const PuzzleHeurCtx& ctx, const BeamConfig& cfg) {
    using namespace detail_beam;
    const auto t0 = Clock::now();
    BeamResult res;
    Rng rng(cfg.seed);
    HeurScratch sc;

    // Handle trivial puzzle where all targets are already in starting_values
    if (ctx.initial_tmask == 0) {
        SsaDag empty_dag;
        for (uint64_t sv : ctx.start_sorted) {
            empty_dag.nodes.push_back(DagNode{sv, -1, -1, Op::Add, true, ctx.target_to_idx.count(sv) > 0});
        }
        auto sp = schedule_and_verify_dag(ctx.pz, empty_dag, false, cfg.seed);
        if (sp.valid) {
            res.valid = true;
            res.best_ops = sp.ops;
            res.init_greedy_ops = sp.ops;
            res.peak_live = sp.peak_live;
            res.best_json = std::move(sp.json);
            res.best_dag = std::move(empty_dag);
        }
        res.elapsed_s = elapsed_sec(t0);
        return res;
    }

    int best_ops = 1000000;

    auto try_record_dag = [&](SsaDag dag, bool do_cross_compact) {
        if (!dag.covers_all_targets(ctx.pz)) return;
        dag.prune_dead();
        if (do_cross_compact && dag.num_ops() <= best_ops + 2) {
            compact_ssa_dag_cross_recipes(ctx.pz, dag);
        }
        if (dag.num_ops() >= best_ops) return;
        auto sp = schedule_and_verify_dag(ctx.pz, dag, false, rng.next_u64());
        if (sp.valid && sp.ops < best_ops) {
            best_ops = sp.ops;
            res.valid = true;
            res.best_ops = sp.ops;
            res.peak_live = sp.peak_live;
            res.best_json = std::move(sp.json);
            res.best_dag = std::move(dag);
            res.time_to_best_s = elapsed_sec(t0);
        }
    };

    // Phase 0: Fast multi-seed cold greedy rollouts to get an immediate valid upper bound!
    {
        std::vector<ChainStep> g_steps;
        int greedy_cap = std::max(220, ctx.K * 14);
        for (int g = 0; g < 16; ++g) {
            if (elapsed_sec(t0) >= cfg.time_limit_sec * 0.15 && res.valid) break;
            double jit = (g == 0) ? 0.0 : (0.15 * static_cast<double>(g));
            int cap = res.valid ? (best_ops - 1) : greedy_cap;
            if (fast_greedy_complete(ctx, cfg.heur, ctx.start_sorted, ctx.initial_tmask,
                                     cap, sc, rng, g_steps, jit)) {
                SsaDag dag;
                std::vector<StepRec> empty_arena;
                if (reconstruct_dag_from_arena(ctx.pz, empty_arena, -1, &g_steps, dag)) {
                    try_record_dag(std::move(dag), true);
                }
            }
        }
        // Fallback across other heuristics if primary failed to find initial greedy solution
        if (!res.valid) {
            for (HeurKind alt : {HeurKind::H_RESID, HeurKind::H_HCUB_COLD, HeurKind::H_CONE}) {
                for (int g = 0; g < 8 && !res.valid; ++g) {
                    if (fast_greedy_complete(ctx, alt, ctx.start_sorted, ctx.initial_tmask,
                                             greedy_cap, sc, rng, g_steps, 0.3 * g)) {
                        SsaDag dag;
                        std::vector<StepRec> empty_arena;
                        if (reconstruct_dag_from_arena(ctx.pz, empty_arena, -1, &g_steps, dag)) {
                            try_record_dag(std::move(dag), true);
                        }
                    }
                }
            }
        }
        if (!res.valid && guaranteed_cold_fallback(ctx, g_steps)) {
            SsaDag dag;
            std::vector<StepRec> empty_arena;
            if (reconstruct_dag_from_arena(ctx.pz, empty_arena, -1, &g_steps, dag)) {
                try_record_dag(std::move(dag), true);
            }
        }
        res.init_greedy_ops = res.valid ? res.best_ops : -1;
    }

    // Phase 1: Anytime Chokudai Search (with restarts if tree empties or stagnates)
    double last_improve_t = elapsed_sec(t0);
    int restart_idx = 0;
    std::vector<RankedCand> ranked;
    std::vector<ChainStep> rollout_steps;

    while (elapsed_sec(t0) < cfg.time_limit_sec) {
        ++res.restarts;
        double jitter_amp = (restart_idx == 0) ? 0.0 : (0.25 + 0.15 * (restart_idx % 4));
        ++restart_idx;

        const int max_depth = res.valid ? best_ops : std::max(220, ctx.K * 14);
        std::vector<StepRec> arena;
        arena.reserve(65536);

        std::vector<std::multiset<BeamState>> beams(static_cast<size_t>(max_depth + 1));
        std::vector<std::unordered_set<uint64_t>> visited(static_cast<size_t>(max_depth + 1));
        std::vector<double> best_h_at_depth(static_cast<size_t>(max_depth + 1), 1e18);

        // Push state with pre-autochain Zobrist dedup (avoids rebuilding D1 for already-visited children!)
        auto push_with_autochain = [&](BeamState ns) {
            if (ns.depth >= max_depth || ns.depth + std::popcount(ns.rem) >= best_ops) return;

            if (ns.rem != 0) {
                uint64_t pre_zh = compute_zhash(ns.live, ns.rem);
                if (!visited[static_cast<size_t>(ns.depth)].insert(pre_zh).second) return;
            }

            // Auto-chain all immediate 1-op target hits!
            while (ns.rem != 0) {
                if (ns.depth + std::popcount(ns.rem) >= best_ops) return;
                sc.live_map.clear(ns.live.size() + 8);
                for (size_t i = 0; i < ns.live.size(); ++i) {
                    sc.live_map.insert_if_absent(ns.live[i], static_cast<int32_t>(i));
                }
                sc.d1.build(ns.live, ctx.vlim, &sc.live_map);

                bool chained = false;
                uint64_t m = ns.rem;
                while (m) {
                    int ti = std::countr_zero(m);
                    m &= (m - 1);
                    TargetChain ch;
                    if (find_chain_1op(ctx.pz.targets[ti], sc.d1, ch)) {
                        const auto& st0 = ch.steps[0];
                        int32_t nid = static_cast<int32_t>(arena.size());
                        arena.push_back(StepRec{ns.step_id, st0.val, st0.a, st0.b, st0.op});
                        ns.step_id = nid;
                        ns.depth = static_cast<int16_t>(ns.depth + 1);
                        ns.rem &= ~(uint64_t{1} << ti);
                        insert_live_with_cap(ns.live, st0.val, ctx.pz.registers, ctx, ns.rem);
                        chained = true;
                        break;
                    }
                }
                if (!chained) break;
            }

            if (ns.rem == 0) {
                if (ns.depth < best_ops) {
                    SsaDag dag;
                    if (reconstruct_dag_from_arena(ctx.pz, arena, ns.step_id, nullptr, dag)) {
                        int old_best = best_ops;
                        try_record_dag(std::move(dag), true);
                        if (best_ops < old_best) last_improve_t = elapsed_sec(t0);
                    }
                }
                return;
            }

            if (ns.depth >= max_depth || ns.depth + std::popcount(ns.rem) >= best_ops) return;

            ns.zhash = compute_zhash(ns.live, ns.rem);
            // If autochain advanced depth, deduplicate the post-autochain state too
            visited[static_cast<size_t>(ns.depth)].insert(ns.zhash);

            // sc.d1 is already built for ns.live from the autochain loop above!
            ns.h = eval_state_with_d1(ctx, cfg.heur, ns.live, ns.rem, sc);
            if (jitter_amp > 0.0) ns.h += (rng.next_double() - 0.5) * jitter_amp;
            ns.tie = rng.next_u64();

            auto& bm = beams[static_cast<size_t>(ns.depth)];
            if (static_cast<int>(bm.size()) < cfg.beam_width) {
                bm.insert(std::move(ns));
                ++res.states_pushed;
            } else {
                auto worst_it = std::prev(bm.end());
                if (ns.h < worst_it->h) {
                    bm.erase(worst_it);
                    bm.insert(std::move(ns));
                    ++res.states_pushed;
                }
            }
        };

        auto apply_steps_and_push = [&](const BeamState& base,
                                        const ChainStep* steps,
                                        int n_steps) {
            if (base.depth + n_steps >= max_depth || base.depth + n_steps >= best_ops) return;
            BeamState ns;
            ns.live = base.live;
            ns.rem = base.rem;
            ns.step_id = base.step_id;
            ns.depth = base.depth;
            for (int k = 0; k < n_steps; ++k) {
                const auto& st = steps[k];
                if (in_sorted(ns.live, st.val)) continue;
                if (!in_sorted(ns.live, st.a) || !in_sorted(ns.live, st.b)) return;
                uint64_t chk = 0;
                if (!eval_op(st.op, st.a, st.b, ctx.vlim, chk) || chk != st.val) return;
                int32_t nid = static_cast<int32_t>(arena.size());
                arena.push_back(StepRec{ns.step_id, st.val, st.a, st.b, st.op});
                ns.step_id = nid;
                ns.depth = static_cast<int16_t>(ns.depth + 1);
                auto it = ctx.target_to_idx.find(st.val);
                if (it != ctx.target_to_idx.end() && it->second < 64) {
                    ns.rem &= ~(uint64_t{1} << it->second);
                }
                insert_live_with_cap(ns.live, st.val, ctx.pz.registers, ctx, ns.rem);
            }
            if (ns.depth == base.depth) return;
            push_with_autochain(std::move(ns));
        };

        {
            BeamState root;
            root.live = ctx.start_sorted;
            root.rem = ctx.initial_tmask;
            root.step_id = -1;
            root.depth = 0;
            push_with_autochain(std::move(root));
        }

        // Chokudai sweep loop
        const double restart_stagnation_s = std::max(8.0, cfg.time_limit_sec * 0.30);
        uint64_t local_expansions = 0;
        while (elapsed_sec(t0) < cfg.time_limit_sec) {
            ++res.sweeps;
            bool any_expanded = false;
            const int depth_cap = std::min(max_depth, best_ops - 1);

            for (int d = 0; d < depth_cap; ++d) {
                if (elapsed_sec(t0) >= cfg.time_limit_sec) break;
                auto& bm = beams[static_cast<size_t>(d)];
                if (bm.empty()) continue;

                for (int c = 0; c < cfg.chokudai_c && !bm.empty(); ++c) {
                    if (elapsed_sec(t0) >= cfg.time_limit_sec) break;
                    auto best_it = bm.begin();
                    BeamState st = std::move(const_cast<BeamState&>(*best_it));
                    bm.erase(best_it);

                    if (st.depth + std::popcount(st.rem) >= best_ops) continue;
                    any_expanded = true;
                    ++res.states_expanded;
                    ++local_expansions;

                    // Periodic anytime greedy rollout probe from best-in-depth, near-finished, or periodic states
                    bool do_probe = false;
                    if (st.h < best_h_at_depth[static_cast<size_t>(d)] - 1e-6) {
                        best_h_at_depth[static_cast<size_t>(d)] = st.h;
                        if ((d % 2) == 0) do_probe = true;
                    } else if (std::popcount(st.rem) <= 5 && (local_expansions & 7ULL) == 0) {
                        do_probe = true;
                    } else if ((local_expansions & 31ULL) == 0 && d <= (best_ops * 2) / 3) {
                        do_probe = true;
                    }
                    const int rollout_cap = std::min(best_ops - st.depth - 1, std::max(220, ctx.K * 14) - st.depth);
                    if (do_probe && rollout_cap > 0) {
                        double pjit = (local_expansions & 1ULL) ? 0.25 : 0.0;
                        if (fast_greedy_complete(ctx, cfg.heur, st.live, st.rem,
                                                 rollout_cap, sc, rng,
                                                 rollout_steps, pjit)) {
                            SsaDag dag;
                            if (reconstruct_dag_from_arena(ctx.pz, arena, st.step_id, &rollout_steps, dag)) {
                                int old_b = best_ops;
                                try_record_dag(std::move(dag), true);
                                if (best_ops < old_b) last_improve_t = elapsed_sec(t0);
                            }
                        }
                        if (st.depth + std::popcount(st.rem) >= best_ops) continue;
                    }

                    // Build D1(st.live) once for all expansions of st!
                    sc.live_map.clear(st.live.size() + 8);
                    for (size_t i = 0; i < st.live.size(); ++i) {
                        sc.live_map.insert_if_absent(st.live[i], static_cast<int32_t>(i));
                    }
                    sc.d1.build(st.live, ctx.vlim, &sc.live_map);
                    eval_state_with_d1(ctx, cfg.heur, st.live, st.rem, sc);

                    // Save a local copy of top D1 entries because push_with_autochain reuses sc.d1!
                    rank_d1_candidates(ctx, cfg.heur, st.live, st.rem, sc,
                                       cfg.branch_1op + 4, ranked, &rng, jitter_amp);

                    std::vector<D1Entry> top_1op;
                    top_1op.reserve(ranked.size());
                    for (const auto& rc : ranked) {
                        top_1op.push_back(sc.d1.entries[static_cast<size_t>(rc.d1_idx)]);
                    }

                    std::vector<int> rem_order;
                    {
                        uint64_t m = st.rem;
                        while (m) {
                            rem_order.push_back(std::countr_zero(m));
                            m &= (m - 1);
                        }
                    }
                    const int rot = rem_order.empty() ? 0 : rng.next_int(static_cast<int>(rem_order.size()));

                    // Collect exact 2-op target-finishing chains BEFORE sc.d1 is overwritten
                    std::vector<TargetChain> c2_list;
                    if (st.depth + 2 < best_ops) {
                        for (size_t ri = 0; ri < rem_order.size(); ++ri) {
                            int ti = rem_order[(rot + ri) % rem_order.size()];
                            find_chains_2op(ctx.pz.targets[ti], st.live, sc.d1, ctx.vlim, c2_list, 2);
                            if (static_cast<int>(c2_list.size()) >= cfg.max_2op_macros) break;
                        }
                    }

                    // Collect exact 3-op target-finishing chains BEFORE sc.d1 is overwritten
                    std::vector<TargetChain> c3_list;
                    if (st.depth + 3 < best_ops) {
                        for (size_t ri = 0; ri < rem_order.size(); ++ri) {
                            int ti = rem_order[(rot + ri) % rem_order.size()];
                            find_chains_3op(ctx.pz.targets[ti], st.live, sc.d1, ctx.vlim, c3_list, 1);
                            if (static_cast<int>(c3_list.size()) >= cfg.max_3op_finishers) break;
                        }
                    }

                    // Collect exact 4-op target-finishing chains (up to 2) BEFORE sc.d1 is overwritten
                    std::vector<TargetChain4> c4_list;
                    if (st.depth + 4 < best_ops && c2_list.empty() && c3_list.size() < 2) {
                        const size_t lim4 = std::min<size_t>(rem_order.size(), 3);
                        for (size_t ri = 0; ri < lim4; ++ri) {
                            int ti = rem_order[(rot + ri) % rem_order.size()];
                            TargetChain4 ch4;
                            if (find_chain_4op(ctx.pz.targets[ti], st.live, sc.d1, ctx.vlim, ch4)) {
                                c4_list.push_back(ch4);
                                if (c4_list.size() >= 2) break;
                            }
                        }
                    }

                    // Collect 2-op non-target trunk macros (a*b +/- c, (a+/-b)*c, (a*b+/-c)/d)
                    // from the top 5 D1 entries that hit B1(T_i, L) for some target!
                    std::vector<TargetChain> trunk2_list;
                    if (st.depth + 2 < best_ops && !top_1op.empty()) {
                        // sc.b1_tmask_lo/hi is STILL populated from rank_d1_candidates above!
                        const int n_seed = std::min<int>(5, static_cast<int>(top_1op.size()));
                        for (int si = 0; si < n_seed && static_cast<int>(trunk2_list.size()) < 4; ++si) {
                            const auto& e1 = top_1op[static_cast<size_t>(si)];
                            const uint64_t v = e1.val;
                            uint64_t best_w = 0, best_s = 0;
                            Op best_op = Op::Add;
                            bool best_v_lhs = true;
                            int best_cnt = 0;

                            auto check_w = [&](uint64_t w, uint64_t s, Op op, bool v_lhs) {
                                if (w == 0 || w > ctx.vlim || in_sorted(st.live, w)) return;
                                uint64_t bm_hit = sc.lookup_b1_mask(w);
                                if (bm_hit != 0) {
                                    int cnt = std::popcount(bm_hit);
                                    if (cnt > best_cnt) {
                                        best_cnt = cnt;
                                        best_w = w;
                                        best_s = s;
                                        best_op = op;
                                        best_v_lhs = v_lhs;
                                    }
                                }
                            };

                            for (uint64_t s : st.live) {
                                if (v <= ctx.vlim - s) check_w(v + s, s, Op::Add, true);
                                if (v > s) check_w(v - s, s, Op::Sub, true);
                                if (s > v) check_w(s - v, s, Op::Sub, false);
                                if (static_cast<u128>(v) * s <= ctx.vlim) check_w(v * s, s, Op::Mul, true);
                                if (s > 1 && v >= s && (v % s) == 0) check_w(v / s, s, Op::Div, true);
                                if (v > 1 && s > v && (s % v) == 0) check_w(s / v, s, Op::Div, false);
                            }
                            if (best_cnt > 0) {
                                TargetChain ch;
                                ch.length = 2;
                                ch.steps[0] = {e1.val, e1.a, e1.b, e1.op};
                                ch.steps[1] = {best_w, best_v_lhs ? v : best_s, best_v_lhs ? best_s : v, best_op};
                                trunk2_list.push_back(ch);
                            }
                        }
                    }

                    // Now push all collected expansions!
                    // 1) Top 1-op moves
                    int n1 = std::min<int>(cfg.branch_1op, static_cast<int>(top_1op.size()));
                    for (int i = 0; i < n1; ++i) {
                        const auto& e = top_1op[static_cast<size_t>(i)];
                        ChainStep cs{e.val, e.a, e.b, e.op};
                        apply_steps_and_push(st, &cs, 1);
                    }
                    // 2) Exact 2-op target finishers
                    for (const auto& ch : c2_list) {
                        apply_steps_and_push(st, ch.steps.data(), ch.length);
                    }
                    // 3) 2-op trunk macros landing in B1 (auto-chain will finish the target at +3!)
                    for (const auto& ch : trunk2_list) {
                        apply_steps_and_push(st, ch.steps.data(), ch.length);
                    }
                    // 4) Exact 3-op & 4-op target finishers
                    for (const auto& ch : c3_list) {
                        apply_steps_and_push(st, ch.steps.data(), ch.length);
                    }
                    for (const auto& ch4 : c4_list) {
                        apply_steps_and_push(st, ch4.steps.data(), ch4.length);
                    }
                }
            }

            if (!any_expanded) break;
            if (arena.size() > 2500000) break;  // memory cap safety -> clean restart
            if (elapsed_sec(t0) - last_improve_t > restart_stagnation_s && local_expansions > 200) {
                last_improve_t = elapsed_sec(t0);
                break;
            }
        }
    }

    // Final thorough compaction & scheduling on best solution
    if (res.valid) {
        SsaDag polished = res.best_dag;
        compact_ssa_dag_cross_recipes(ctx.pz, polished);
        auto sp = schedule_and_verify_dag(ctx.pz, polished, true, cfg.seed ^ 0xabcdef123456ULL);
        if (sp.valid && (sp.ops < res.best_ops || (sp.ops == res.best_ops && sp.peak_live < res.peak_live))) {
            res.best_ops = sp.ops;
            res.peak_live = sp.peak_live;
            res.best_json = std::move(sp.json);
            res.best_dag = std::move(polished);
        }
    }

    res.elapsed_s = elapsed_sec(t0);
    return res;
}

}  // namespace lab_c
