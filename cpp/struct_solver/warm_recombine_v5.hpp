#pragma once

#include <algorithm>
#include <cstdint>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#include "math_utils.hpp"
#include "value_pool.hpp"
#include "lns_pool.hpp"
#include "offset_compress_v4.hpp"
#include "multi_hub_v4.hpp"
#include "atom_dag_v5.hpp"
#include "target_dag_v5.hpp"

namespace struct_solver {

// ============================================================================
// StructSolver v5 — Component 3: Warm-Start Mixed-Family Recombiner &
// Hybrid DAG Splicer (--init-csv)
//   1) Extracts exact backward ancestor cone Cone(Keep) from a verified warm
//      program (e.g. GPU-optimized C_dom half on mixed puzzles).
//   2) Synthesizes structured complement S_out with StructSolver v5 both
//      seeded with Cone(Keep) (0-cost reuse!) and freshly + union-spliced.
//   3) Exclusive-cost-guided warm re-synthesis (keeps cheap targets, replaces
//      expensive tail with v5 structural DAGs).
//   4) Multi-order reachability-preserving union pruning of V_warm U V_v5.
// ============================================================================

struct WarmCandidateV5 {
    std::string name;
    std::vector<u64> pruned_vals;
    size_t est_ops = 1000000;
};

// Order-controlled reachability-preserving greedy value-set pruner.
// `drop_first` values are tested for removal before other non-start/non-target values.
inline std::vector<u64> prune_value_set_ordered_v5(const reg_sched::PuzzleSpec& spec,
                                                   const std::vector<u64>& raw_vals,
                                                   const std::unordered_set<u64>& drop_first) {
    reg_sched::ValueGraph vg = reg_sched::build_value_graph(spec, raw_vals, true);
    const int N = static_cast<int>(vg.values.size());
    if (N == 0) return {};

    std::vector<uint8_t> alive(N, 1);
    auto all_targets_reachable = [&]() -> bool {
        std::vector<uint8_t> reach(N, 0);
        int rem_targets = 0;
        for (int tid : vg.target_node_ids) {
            if (!alive[tid]) return false;
            ++rem_targets;
        }
        auto mark = [&](int u) {
            if (reach[u]) return;
            reach[u] = 1;
            if (vg.is_target[u]) --rem_targets;
        };
        for (int u = 0; u < N; ++u) {
            if (alive[u] && vg.is_start[u]) mark(u);
        }
        if (vg.has_unit_zero_dep && vg.unit_node >= 0 && alive[vg.unit_node]) {
            mark(vg.unit_node);
        }
        if (rem_targets <= 0) return true;
        bool changed = true;
        while (changed && rem_targets > 0) {
            changed = false;
            for (int u = 0; u < N; ++u) {
                if (!alive[u] || reach[u]) continue;
                for (const auto& r : vg.recipes[u]) {
                    if (reach[r.a] && reach[r.b]) {
                        mark(u);
                        changed = true;
                        break;
                    }
                }
            }
        }
        return rem_targets <= 0;
    };

    if (!all_targets_reachable()) return raw_vals;

    std::vector<int> use_cnt(N, 0);
    for (int u = 0; u < N; ++u) {
        for (const auto& r : vg.recipes[u]) {
            use_cnt[r.a]++;
            use_cnt[r.b]++;
        }
    }

    std::vector<int> order;
    order.reserve(N);
    for (int u = 0; u < N; ++u) {
        if (!vg.is_start[u] && !vg.is_target[u]) order.push_back(u);
    }
    std::sort(order.begin(), order.end(), [&](int x, int y) {
        bool dx = drop_first.count(vg.values[x]) != 0;
        bool dy = drop_first.count(vg.values[y]) != 0;
        if (dx != dy) return dx > dy;
        if (use_cnt[x] != use_cnt[y]) return use_cnt[x] < use_cnt[y];
        return vg.values[x] > vg.values[y];
    });

    for (int u : order) {
        alive[u] = 0;
        if (!all_targets_reachable()) {
            alive[u] = 1;
        }
    }

    std::vector<u64> out;
    out.reserve(N);
    for (int u = 0; u < N; ++u) {
        if (alive[u]) out.push_back(vg.values[u]);
    }
    return out;
}

// Extract backward ancestor cone values of `keep_targets` from a verified ExecutedDag.
inline std::vector<u64> extract_cone_values_v5(const ExecutedDag& dag,
                                               const std::vector<u64>& keep_targets) {
    const int N = static_cast<int>(dag.vals.size());
    std::vector<uint8_t> vis(static_cast<size_t>(N), 0);
    std::vector<int> stk;
    stk.reserve(static_cast<size_t>(N));

    for (int u = 0; u < N; ++u) {
        if (dag.is_start[static_cast<size_t>(u)]) vis[static_cast<size_t>(u)] = 1;
    }
    for (u64 t : keep_targets) {
        auto it = dag.val_to_first_node.find(t);
        if (it != dag.val_to_first_node.end()) {
            stk.push_back(it->second);
        }
    }
    while (!stk.empty()) {
        int u = stk.back();
        stk.pop_back();
        if (u < 0 || u >= N || vis[static_cast<size_t>(u)]) continue;
        vis[static_cast<size_t>(u)] = 1;
        int a = dag.pa[static_cast<size_t>(u)];
        int b = dag.pb[static_cast<size_t>(u)];
        if (a >= 0 && !vis[static_cast<size_t>(a)]) stk.push_back(a);
        if (b >= 0 && !vis[static_cast<size_t>(b)]) stk.push_back(b);
    }

    std::vector<u64> out;
    std::unordered_set<u64> seen;
    out.reserve(static_cast<size_t>(N));
    for (int u = 0; u < N; ++u) {
        if (vis[static_cast<size_t>(u)]) {
            u64 v = dag.vals[static_cast<size_t>(u)];
            if (seen.insert(v).second) out.push_back(v);
        }
    }
    return out;
}

// Create a ValuePool pre-seeded with a valid topological cone `cone_vals` (all derivable from starts).
inline ValuePool make_seeded_pool_v5(const std::vector<u64>& starts,
                                     u64 limit,
                                     const std::vector<u64>& cone_vals) {
    ValuePool pool(starts, limit);
    for (u64 v : cone_vals) {
        if (v >= 1 && v <= limit && pool.vset.insert(v).second) {
            pool.vals.push_back(v);
        }
    }
    return pool;
}

// Compute exclusive cone cost of each target in `dag`.
inline std::vector<int> compute_target_exclusive_costs_v5(const ExecutedDag& dag,
                                                          const std::vector<u64>& targets) {
    const int N = static_cast<int>(dag.vals.size());
    const size_t nT = targets.size();
    std::vector<int> node_owner(static_cast<size_t>(N), -1); // -1=unseen, >=0=unique target idx, -2=shared

    std::vector<int> stk;
    stk.reserve(static_cast<size_t>(N));
    std::vector<uint8_t> vis(static_cast<size_t>(N), 0);

    for (size_t ti = 0; ti < nT; ++ti) {
        std::fill(vis.begin(), vis.end(), 0);
        auto it = dag.val_to_first_node.find(targets[ti]);
        if (it == dag.val_to_first_node.end()) continue;
        stk.clear();
        stk.push_back(it->second);
        while (!stk.empty()) {
            int u = stk.back();
            stk.pop_back();
            if (u < 0 || u >= N || vis[static_cast<size_t>(u)]) continue;
            vis[static_cast<size_t>(u)] = 1;
            if (!dag.is_start[static_cast<size_t>(u)]) {
                int& own = node_owner[static_cast<size_t>(u)];
                if (own == -1) own = static_cast<int>(ti);
                else if (own != static_cast<int>(ti)) own = -2;
            }
            int a = dag.pa[static_cast<size_t>(u)];
            int b = dag.pb[static_cast<size_t>(u)];
            if (a >= 0) stk.push_back(a);
            if (b >= 0) stk.push_back(b);
        }
    }

    std::vector<int> excl(nT, 0);
    for (int u = 0; u < N; ++u) {
        int own = node_owner[static_cast<size_t>(u)];
        if (own >= 0) excl[static_cast<size_t>(own)]++;
    }
    return excl;
}

// Helper: dominant-decade window partition (duplicated cleanly here or shared with portfolio.hpp)
inline std::pair<std::vector<u64>, std::vector<u64>> partition_dominant_decade_v5(
    const std::vector<u64>& T, double width = 1.0) {
    std::vector<u64> in_dom, out_dom;
    const size_t n = T.size();
    if (n == 0) return {in_dom, out_dom};
    std::vector<double> logs(n);
    for (size_t i = 0; i < n; ++i) {
        logs[i] = std::log10(static_cast<double>(std::max<u64>(1, T[i])));
    }
    size_t best_cnt = 0;
    double best_lo = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double lo = logs[i];
        double hi = lo + width + 1e-12;
        size_t cnt = 0;
        for (size_t j = 0; j < n; ++j) {
            if (logs[j] >= lo && logs[j] <= hi) ++cnt;
        }
        if (cnt > best_cnt) { best_cnt = cnt; best_lo = lo; }
    }
    double best_hi = best_lo + width + 1e-12;
    for (size_t j = 0; j < n; ++j) {
        if (logs[j] >= best_lo && logs[j] <= best_hi) in_dom.push_back(T[j]);
        else out_dom.push_back(T[j]);
    }
    return {std::move(in_dom), std::move(out_dom)};
}

// Generate warm-start recombined value-set candidates given a verified `init_prog` and cold candidates.
inline std::vector<WarmCandidateV5> generate_warm_recombine_candidates_v5(
    const santa2026::Puzzle& puzzle,
    const std::vector<santa2026::Instruction>& init_prog,
    const SmallCostTable& tbl,
    const std::vector<std::vector<u64>>& cold_val_sets) {
    std::vector<WarmCandidateV5> out;
    if (init_prog.empty()) return out;

    auto vr = santa2026::verify_program(puzzle, init_prog, false);
    if (!vr.valid) return out;

    reg_sched::PuzzleSpec spec = to_sched_spec(puzzle);
    std::vector<u64> starts;
    for (int64_t v : puzzle.starting_values) starts.push_back(static_cast<u64>(v));
    std::vector<u64> targets;
    for (int64_t v : puzzle.targets) targets.push_back(static_cast<u64>(v));
    std::sort(targets.begin(), targets.end());
    targets.erase(std::unique(targets.begin(), targets.end()), targets.end());
    const u64 limit = static_cast<u64>(puzzle.value_limit);

    std::unordered_set<u64> start_set(starts.begin(), starts.end());
    auto count_ops = [&](const std::vector<u64>& vals) -> size_t {
        size_t c = 0;
        for (u64 v : vals) if (!start_set.count(v)) ++c;
        return c;
    };

    ExecutedDag dag = trace_program_dag(puzzle, init_prog);
    std::vector<u64> warm_vals;
    std::unordered_set<u64> warm_set;
    warm_vals.reserve(dag.vals.size());
    for (u64 v : dag.vals) {
        if (warm_set.insert(v).second) warm_vals.push_back(v);
    }
    const size_t warm_ops = static_cast<size_t>(vr.length);

    auto try_register = [&](const std::string& name,
                            const std::vector<u64>& merged,
                            const std::unordered_set<u64>& drop_first) {
        auto pv = prune_value_set_ordered_v5(spec, merged, drop_first);
        // Verify all targets are present
        std::unordered_set<u64> pset(pv.begin(), pv.end());
        for (u64 t : targets) {
            if (!pset.count(t)) return;
        }
        size_t ops = count_ops(pv);
        if (ops <= warm_ops + 3) {
            out.push_back({name, std::move(pv), ops});
        }
    };

    // Helper: run splice on a partition (keep_t, resynth_t)
    auto run_splice_partition = [&](const std::string& tag,
                                    const std::vector<u64>& keep_t,
                                    const std::vector<u64>& resynth_t) {
        if (resynth_t.size() < 2 || keep_t.size() < 2) return;
        auto cone_keep = extract_cone_values_v5(dag, keep_t);
        std::unordered_set<u64> cone_set(cone_keep.begin(), cone_keep.end());

        auto hubs_r = discover_mdl_hubs(resynth_t, limit, 8.0, 24);
        auto atoms_r = recover_shared_atoms(resynth_t, hubs_r, limit);

        // (1) Seeded synthesis: StructSolver v5 directly inside Cone(keep_t) -> 0-cost reuse!
        auto try_seeded = [&](const std::string& sub, auto&& fn) {
            ValuePool p = make_seeded_pool_v5(starts, limit, cone_keep);
            fn(p);
            for (u64 t : targets) if (!p.has(t)) return;
            std::unordered_set<u64> empty_df;
            try_register(tag + "_" + sub, p.vals, empty_df);
        };

        try_seeded("atom5", [&](ValuePool& p) {
            if (!solve_atom_dag_v5(p, tbl, resynth_t, hubs_r, atoms_r, 10, 18, puzzle.registers, false)) {
                solve_target_dag_v5(p, tbl, resynth_t, hubs_r, 8, 18, puzzle.registers, false);
            }
        });
        try_seeded("tdag5", [&](ValuePool& p) {
            solve_target_dag_v5(p, tbl, resynth_t, hubs_r, 10, 18, puzzle.registers, false);
        });
        try_seeded("mhub4", [&](ValuePool& p) {
            solve_multi_hub_v4(p, tbl, resynth_t, hubs_r, atoms_r, false, 10, 18, puzzle.registers);
        });
        try_seeded("mhub4a", [&](ValuePool& p) {
            solve_multi_hub_v4(p, tbl, resynth_t, hubs_r, atoms_r, true, 10, 18, puzzle.registers);
        });

        // (2) Fresh synthesis of resynth_t + multi-order union splice with Cone(keep_t) AND with full warm_vals!
        std::vector<std::pair<std::string, std::vector<u64>>> fresh_pools;
        {
            ValuePool pf1(starts, limit);
            if (solve_atom_dag_v5(pf1, tbl, resynth_t, hubs_r, atoms_r, 10, 18, puzzle.registers, false)) {
                fresh_pools.emplace_back("f_atom5", std::move(pf1.vals));
            }
            ValuePool pf2(starts, limit);
            solve_target_dag_v5(pf2, tbl, resynth_t, hubs_r, 10, 18, puzzle.registers, false);
            fresh_pools.emplace_back("f_tdag5", std::move(pf2.vals));
            ValuePool pf3(starts, limit);
            solve_multi_hub_v4(pf3, tbl, resynth_t, hubs_r, atoms_r, true, 10, 18, puzzle.registers);
            fresh_pools.emplace_back("f_mhub4", std::move(pf3.vals));
        }

        // Compute nodes exclusive to warm_vals \ cone_keep (the old S_out nodes we want to try dropping first!)
        std::unordered_set<u64> warm_non_cone;
        for (u64 v : warm_vals) {
            if (!cone_set.count(v)) warm_non_cone.insert(v);
        }

        for (const auto& [fname, fvals] : fresh_pools) {
            // Splice A: Cone(keep) U fresh(resynth)
            {
                std::vector<u64> m = cone_keep;
                m.insert(m.end(), fvals.begin(), fvals.end());
                std::unordered_set<u64> empty_df;
                try_register(tag + "_" + fname + "_cone", m, empty_df);
            }
            // Splice B: full warm_vals U fresh(resynth), dropping old S_out nodes first!
            {
                std::vector<u64> m = warm_vals;
                m.insert(m.end(), fvals.begin(), fvals.end());
                try_register(tag + "_" + fname + "_full", m, warm_non_cone);
            }
        }
    };

    // Partition 1: Dominant-decade mixed partition (width = 1.0)
    auto [in_dom, out_dom] = partition_dominant_decade_v5(targets, 1.0);
    if (out_dom.size() >= 2 && in_dom.size() >= 4 &&
        static_cast<double>(in_dom.size()) <= 0.90 * static_cast<double>(targets.size())) {
        run_splice_partition("warm_dec10", in_dom, out_dom);
    }

    // Partition 2: Exclusive-cost-guided tail re-synthesis (keeps cheap targets, replaces expensive >= 4-op tail!)
    if (targets.size() >= 8) {
        auto excl = compute_target_exclusive_costs_v5(dag, targets);
        std::vector<u64> keep_e, resynth_e;
        for (size_t i = 0; i < targets.size(); ++i) {
            if (excl[i] >= 4) resynth_e.push_back(targets[i]);
            else keep_e.push_back(targets[i]);
        }
        if (resynth_e.size() >= 3 && keep_e.size() >= 4) {
            // Avoid exact duplicate of Partition 1
            if (resynth_e != out_dom) {
                run_splice_partition("warm_excl", keep_e, resynth_e);
            }
        }
    }

    // Partition 3: Full DAG Union Recombination (V_warm U V_cold) + Surgical Exclusive-Cone Grafting
    // across up to 4 diverse cold strategies (best, atom_dag_v5, target_dag_v5, multi_hub_v4)!
    std::vector<int> excl_all = compute_target_exclusive_costs_v5(dag, targets);
    std::vector<std::unordered_set<u64>> target_excl_vals(targets.size());
    {
        const int N = static_cast<int>(dag.vals.size());
        std::vector<int> node_owner(static_cast<size_t>(N), -1);
        std::vector<int> stk;
        stk.reserve(static_cast<size_t>(N));
        std::vector<uint8_t> vis(static_cast<size_t>(N), 0);
        for (size_t ti = 0; ti < targets.size(); ++ti) {
            std::fill(vis.begin(), vis.end(), 0);
            auto it = dag.val_to_first_node.find(targets[ti]);
            if (it == dag.val_to_first_node.end()) continue;
            stk.clear();
            stk.push_back(it->second);
            while (!stk.empty()) {
                int u = stk.back();
                stk.pop_back();
                if (u < 0 || u >= N || vis[static_cast<size_t>(u)]) continue;
                vis[static_cast<size_t>(u)] = 1;
                if (!dag.is_start[static_cast<size_t>(u)]) {
                    int& own = node_owner[static_cast<size_t>(u)];
                    if (own == -1) own = static_cast<int>(ti);
                    else if (own != static_cast<int>(ti)) own = -2;
                }
                int a = dag.pa[static_cast<size_t>(u)];
                int b = dag.pb[static_cast<size_t>(u)];
                if (a >= 0) stk.push_back(a);
                if (b >= 0) stk.push_back(b);
            }
        }
        for (int u = 0; u < N; ++u) {
            int own = node_owner[static_cast<size_t>(u)];
            if (own >= 0) {
                u64 v = dag.vals[static_cast<size_t>(u)];
                if (v != targets[static_cast<size_t>(own)]) {
                    target_excl_vals[static_cast<size_t>(own)].insert(v);
                }
            }
        }
    }

    std::vector<size_t> exp_targets;
    for (size_t ti = 0; ti < targets.size(); ++ti) {
        if (excl_all[ti] >= 2) exp_targets.push_back(ti);
    }
    std::sort(exp_targets.begin(), exp_targets.end(), [&](size_t a, size_t b) {
        return excl_all[a] > excl_all[b];
    });

    for (size_t ci = 0; ci < std::min<size_t>(cold_val_sets.size(), 4); ++ci) {
        const auto& cv = cold_val_sets[ci];
        if (cv.empty()) continue;
        std::unordered_set<u64> cset(cv.begin(), cv.end());
        std::vector<u64> merged = warm_vals;
        merged.insert(merged.end(), cv.begin(), cv.end());

        std::unordered_set<u64> warm_only, cold_only, empty_df;
        for (u64 v : warm_vals) if (!cset.count(v)) warm_only.insert(v);
        for (u64 v : cv) if (!warm_set.count(v)) cold_only.insert(v);

        std::string pfx = "warm_union" + std::to_string(ci);
        try_register(pfx + "_pref_v5", merged, warm_only);
        try_register(pfx + "_pref_warm", merged, cold_only);
        try_register(pfx + "_bal", merged, empty_df);

        // Surgical Exclusive-Cone Drop: drop exclusive cones of top expensive warm targets first!
        if (!exp_targets.empty()) {
            std::unordered_set<u64> drop_exp;
            for (size_t k = 0; k < std::min<size_t>(exp_targets.size(), 10); ++k) {
                for (u64 v : target_excl_vals[exp_targets[k]]) drop_exp.insert(v);
            }
            if (!drop_exp.empty()) {
                try_register(pfx + "_graft", merged, drop_exp);
            }
        }
    }

    // Multi-cold surgical graft (V_warm U top-3 diverse cold sets)
    if (cold_val_sets.size() >= 2 && !exp_targets.empty()) {
        std::vector<u64> merged_all = warm_vals;
        for (size_t ci = 0; ci < std::min<size_t>(cold_val_sets.size(), 3); ++ci) {
            merged_all.insert(merged_all.end(), cold_val_sets[ci].begin(), cold_val_sets[ci].end());
        }
        std::unordered_set<u64> drop_exp;
        for (size_t k = 0; k < std::min<size_t>(exp_targets.size(), 12); ++k) {
            for (u64 v : target_excl_vals[exp_targets[k]]) drop_exp.insert(v);
        }
        try_register("warm_multigraft_v5", merged_all, drop_exp);
    }

    std::sort(out.begin(), out.end(), [](const WarmCandidateV5& a, const WarmCandidateV5& b) {
        return a.est_ops < b.est_ops;
    });
    return out;
}

}  // namespace struct_solver
