#pragma once

// Clean-room C++20 Portfolio Engine for StructSolver v6.
// Combines Modules A (Division-Assisted VAC Beam+ILS + GCD shortcuts),
// B (Clean-Room LLL Relations + Hidden-Generator Recovery + Edmonds/Beam Hyper-DAG),
// C (Simultaneous Euclidean-Division SDA-LLL Hubs + Joint {q_u} U {|r_u|} DAG),
// and D (Exact Warm-Start Sub-DAG Grafting + Multi-Round Cluster Re-Synthesis + LNS).

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <random>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#include "common.hpp"
#include "vac_div.hpp"
#include "lll_lattice.hpp"
#include "euclidean_hub.hpp"
#include "warm_graft.hpp"

namespace struct_v6 {

struct PuzzleTelemetry {
    std::string id;
    int n_targets = 0;
    int warm_init_ops = -1;
    int warm_init_peak = -1;
    int best_ops = -1;
    int best_peak = -1;
    std::string best_strategy;
    std::string best_module;
    int cold_vac_est = -1;
    int cold_lll_est = -1;
    int cold_euc_est = -1;
    int best_cold_ops = -1;
    int vac_div_ops = 0;
    int vac_gcd_shortcuts = 0;
    int lll_bin_used = 0;
    int lll_tern_used = 0;
    int lll_div_used = 0;
    int euc_hubs_used = 0;
    int euc_qdiff_used = 0;
    int hidden_gen_explained = 0;
    double elapsed_ms = 0.0;
};

struct SolveOutput {
    CompiledProgram best;
    PuzzleTelemetry telemetry;
};

inline SolveOutput solve_puzzle_v6(
    const santa2026::Puzzle& puzzle,
    double budget_ms = 5000.0,
    u64 seed = 42,
    bool verbose = false,
    const std::vector<santa2026::Instruction>* init_prog = nullptr) {
    auto t0 = std::chrono::steady_clock::now();
    auto elapsed_ms = [&]() -> double {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    };

    SolveOutput out;
    out.telemetry.id = puzzle.id;
    out.telemetry.n_targets = static_cast<int>(puzzle.targets.size());

    std::vector<u64> starts, targets;
    starts.reserve(puzzle.starting_values.size());
    targets.reserve(puzzle.targets.size());
    for (int64_t v : puzzle.starting_values) starts.push_back(static_cast<u64>(v));
    for (int64_t v : puzzle.targets) targets.push_back(static_cast<u64>(v));
    const u64 limit = static_cast<u64>(puzzle.value_limit);
    reg_sched::PuzzleSpec spec = to_sched_spec(puzzle);

    SmallCostTable tbl;
    tbl.build(starts, limit);

    std::vector<PoolCandidate> cold_cands;
    auto register_cold = [&](const std::string& name, const std::string& mod, const ValuePool& pool) {
        for (u64 t : targets) {
            if (!pool.has(t)) return;
        }
        auto pv = prune_value_set(spec, pool.vals);
        size_t ops = count_non_start(pv, starts);
        cold_cands.push_back(PoolCandidate{name, mod, std::move(pv), ops});
        int iops = static_cast<int>(ops);
        if (mod == "vac_div" && (out.telemetry.cold_vac_est < 0 || iops < out.telemetry.cold_vac_est)) {
            out.telemetry.cold_vac_est = iops;
        } else if (mod == "lll_lattice" && (out.telemetry.cold_lll_est < 0 || iops < out.telemetry.cold_lll_est)) {
            out.telemetry.cold_lll_est = iops;
        } else if (mod == "euclidean_hub" && (out.telemetry.cold_euc_est < 0 || iops < out.telemetry.cold_euc_est)) {
            out.telemetry.cold_euc_est = iops;
        }
    };

    // ========================================================================
    // Phase 1: Cold Algebraic Engines (Modules A, B, C)
    // ========================================================================

    // Discover Euclidean / SDA-LLL hubs once and share with Module B (hidden generators) & Module C!
    std::vector<EuclideanHub> hubs_all;
    {
        ValuePool p_ref(starts, limit);
        hubs_all = discover_euclidean_hubs_v6(targets, limit, tbl, p_ref, 8.0, 28,
                                              std::min(700.0, budget_ms * 0.12));
    }
    std::vector<u64> hub_vals;
    hub_vals.reserve(hubs_all.size());
    for (const auto& eh : hubs_all) hub_vals.push_back(eh.H);

    // --- Module A: Exact Division-Assisted Signed VAC Beam+ILS + GCD Shortcuts ---
    {
        ValuePool p_vac1(starts, limit);
        auto vr = solve_vac_div(p_vac1, tbl, targets, 18, 48, 18, 40,
                                std::min(1200.0, budget_ms * 0.14), seed + 101);
        if (vr.ok) {
            out.telemetry.vac_div_ops = std::max(out.telemetry.vac_div_ops, vr.vac_div_ops);
            out.telemetry.vac_gcd_shortcuts = std::max(out.telemetry.vac_gcd_shortcuts, vr.gcd_shortcuts);
            register_cold("vac_div_std", "vac_div", p_vac1);
        }
    }
    if (elapsed_ms() < budget_ms * 0.30) {
        // Register-tight VAC (dim <= 12) + wider shift window (+-64)
        ValuePool p_vac2(starts, limit);
        auto vr = solve_vac_div(p_vac2, tbl, targets, 12, 64, 16, 36,
                                std::min(900.0, budget_ms * 0.10), seed + 202);
        if (vr.ok) {
            out.telemetry.vac_div_ops = std::max(out.telemetry.vac_div_ops, vr.vac_div_ops);
            out.telemetry.vac_gcd_shortcuts = std::max(out.telemetry.vac_gcd_shortcuts, vr.gcd_shortcuts);
            register_cold("vac_div_tight", "vac_div", p_vac2);
        }
    }

    // --- Module B: LLL Integer Relations (with Exact Div!) + Hidden Generators + Edmonds/Beam Hyper-DAG ---
    {
        ValuePool p_lll1(starts, limit);
        auto lr = solve_lll_target_dag(p_lll1, tbl, targets, 64, 18,
                                       std::min(1000.0, budget_ms * 0.12));
        if (lr.ok) {
            out.telemetry.lll_bin_used = std::max(out.telemetry.lll_bin_used, lr.binary_lll_used);
            out.telemetry.lll_tern_used = std::max(out.telemetry.lll_tern_used, lr.ternary_lll_used);
            out.telemetry.lll_div_used = std::max(out.telemetry.lll_div_used, lr.exact_div_edges_used);
            register_cold("lll_hyperdag", "lll_lattice", p_lll1);
        }
    }
    if (hub_vals.size() >= 2 && elapsed_ms() < budget_ms * 0.42) {
        ValuePool p_hgen(starts, limit);
        auto hgr = solve_hidden_generators_lll(p_hgen, tbl, targets, hub_vals, 3,
                                               std::min(700.0, budget_ms * 0.08));
        if (hgr.found) {
            out.telemetry.hidden_gen_explained = hgr.explained_targets;
            // Close uncovered targets via LLL Target DAG reusing the hidden generators!
            std::vector<u64> rem;
            for (u64 t : targets) {
                if (!p_hgen.has(t)) rem.push_back(t);
            }
            if (!rem.empty()) {
                solve_lll_target_dag(p_hgen, tbl, rem, 48, 12, std::min(500.0, budget_ms * 0.06));
            }
            register_cold("lll_hidden_gen", "lll_lattice", p_hgen);
        }
    }

    // --- Module C: Simultaneous Euclidean-Division Hubs + Joint {q_u} U {|r_u|} DAG + Quotient-Diff ---
    if (!hubs_all.empty()) {
        for (int hcap : {5, 9}) {
            if (elapsed_ms() > budget_ms * 0.52) break;
            ValuePool p_euc(starts, limit);
            auto er = solve_euclidean_hubs_v6(p_euc, tbl, targets, hubs_all, hcap,
                                              std::min(900.0, budget_ms * 0.10));
            if (er.ok) {
                out.telemetry.euc_hubs_used = std::max(out.telemetry.euc_hubs_used, er.hubs_used);
                out.telemetry.euc_qdiff_used = std::max(out.telemetry.euc_qdiff_used, er.qdiff_chains_used);
                register_cold(hcap <= 5 ? "euc_hub_tight" : "euc_hub_wide", "euclidean_hub", p_euc);
            }
        }
    }

    // --- Dominant-Decade Cold Mixed Candidate (Partition S_out vs C_dom) ---
    auto part = find_dominant_decade(targets, 1.0);
    if (part.out_dom.size() >= 2 && part.in_dom.size() >= 4 && part.frac_dom <= 0.90 &&
        elapsed_ms() < budget_ms * 0.58) {
        ValuePool p_mix(starts, limit);
        auto hubs_out = discover_euclidean_hubs_v6(part.out_dom, limit, tbl, p_mix, 7.5, 16, 200.0);
        if (!hubs_out.empty()) {
            solve_euclidean_hubs_v6(p_mix, tbl, part.out_dom, hubs_out, 5, 250.0);
        } else {
            solve_vac_div(p_mix, tbl, part.out_dom, 14, 48, 12, 20, 250.0, seed + 303);
        }
        solve_lll_target_dag(p_mix, tbl, part.in_dom, 32, 12, 300.0);
        register_cold("cold_mixed_part", "hybrid", p_mix);
    }

    // --- Phase 2: Cross-Module Pruned Hybrid Unions (VAC U LLL, VAC U Euc, LLL U Euc) ---
    std::sort(cold_cands.begin(), cold_cands.end(),
              [](const PoolCandidate& a, const PoolCandidate& b) { return a.est_ops < b.est_ops; });

    if (cold_cands.size() >= 2) {
        std::vector<PoolCandidate> hybrids;
        const size_t base_best = cold_cands[0].est_ops;
        auto try_union = [&](size_t ia, size_t ib, const std::string& uname) {
            if (ia >= cold_cands.size() || ib >= cold_cands.size() || ia == ib) return;
            std::vector<u64> m = cold_cands[ia].pruned_vals;
            m.insert(m.end(), cold_cands[ib].pruned_vals.begin(), cold_cands[ib].pruned_vals.end());
            auto pv = prune_value_set(spec, m);
            size_t ops = count_non_start(pv, starts);
            if (ops < base_best) {
                hybrids.push_back(PoolCandidate{uname, "hybrid", std::move(pv), ops});
            }
        };
        try_union(0, 1, "hybrid_top2");
        size_t i_vac = 999, i_lll = 999, i_euc = 999;
        for (size_t i = 0; i < cold_cands.size(); ++i) {
            if (i_vac == 999 && cold_cands[i].module == "vac_div") i_vac = i;
            if (i_lll == 999 && cold_cands[i].module == "lll_lattice") i_lll = i;
            if (i_euc == 999 && cold_cands[i].module == "euclidean_hub") i_euc = i;
        }
        if (i_vac < 999 && i_lll < 999) try_union(i_vac, i_lll, "hybrid_vac_lll");
        if (i_vac < 999 && i_euc < 999) try_union(i_vac, i_euc, "hybrid_vac_euc");
        if (i_lll < 999 && i_euc < 999) try_union(i_lll, i_euc, "hybrid_lll_euc");
        for (auto& hc : hybrids) cold_cands.push_back(std::move(hc));
        std::sort(cold_cands.begin(), cold_cands.end(),
                  [](const PoolCandidate& a, const PoolCandidate& b) { return a.est_ops < b.est_ops; });
    }

    // ========================================================================
    // Phase 3: Warm-Start Baseline & Module D Sub-DAG Grafting (--init-csv)
    // ========================================================================
    CompiledProgram best;
    CompiledProgram warm_base;
    std::vector<PoolCandidate> all_cands = cold_cands;

    if (init_prog != nullptr && !init_prog->empty()) {
        auto vr_init = santa2026::verify_program(puzzle, *init_prog, true);
        if (vr_init.valid) {
            warm_base.valid = true;
            warm_base.ops = vr_init.length;
            warm_base.peak_regs = vr_init.peak_live_regs;
            warm_base.program = *init_prog;
            warm_base.strategy = "warm_init";
            warm_base.module = "warm_init";
            ExecutedDag d_init = trace_program_dag(puzzle, *init_prog);
            std::unordered_set<u64> ws;
            for (u64 v : d_init.vals) {
                if (ws.insert(v).second) warm_base.value_set.push_back(v);
            }
            best = warm_base;
            out.telemetry.warm_init_ops = warm_base.ops;
            out.telemetry.warm_init_peak = warm_base.peak_regs;

            // Select up to 5 diverse cold candidates (best overall + best from each module A/B/C)
            std::vector<PoolCandidate> diverse_cold;
            std::unordered_set<size_t> picked;
            auto pick = [&](size_t idx) {
                if (idx < cold_cands.size() && picked.insert(idx).second) {
                    diverse_cold.push_back(cold_cands[idx]);
                }
            };
            pick(0);
            for (const char* m : {"vac_div", "lll_lattice", "euclidean_hub"}) {
                for (size_t i = 0; i < cold_cands.size(); ++i) {
                    if (cold_cands[i].module == m) { pick(i); break; }
                }
            }
            if (cold_cands.size() > 1) pick(1);

            double graft_budget = std::min(5500.0, std::max(1200.0, budget_ms * 0.28));
            auto wcands = generate_warm_graft_candidates(puzzle, *init_prog, tbl, diverse_cold,
                                                         graft_budget, seed + 505);
            for (auto& wc : wcands) all_cands.push_back(std::move(wc));
        }
    }

    // Deduplicate and sort candidates by est_ops
    std::sort(all_cands.begin(), all_cands.end(),
              [](const PoolCandidate& a, const PoolCandidate& b) { return a.est_ops < b.est_ops; });

    // ========================================================================
    // Phase 4: Compile & Strictly Verify Top Candidates (Preferring peak <= 44)
    // ========================================================================
    int compiled_ok = 0;
    for (size_t ci = 0; ci < all_cands.size(); ++ci) {
        if (elapsed_ms() > budget_ms * 0.78 && best.valid) break;
        if (best.valid && static_cast<int>(all_cands[ci].est_ops) > best.ops + 2 && compiled_ok >= 3) {
            break;
        }
        if (compiled_ok >= 8) break;

        double rem_ms = std::max(60.0, budget_ms * 0.80 - elapsed_ms());
        auto cp = compile_and_verify(puzzle, all_cands[ci].pruned_vals,
                                     all_cands[ci].name, all_cands[ci].module,
                                     std::min(220.0, rem_ms), seed + ci * 17ULL, false);
        if (verbose) {
            std::cerr << "  [" << puzzle.id << "] compile " << all_cands[ci].name
                      << " (" << all_cands[ci].module << ") valid=" << cp.valid
                      << " ops=" << cp.ops << " pk=" << cp.peak_regs << "\n";
        }
        if (cp.valid) {
            ++compiled_ok;
            // Track best cold compiled ops
            if (all_cands[ci].name.rfind("warm_", 0) != 0) {
                if (out.telemetry.best_cold_ops < 0 || cp.ops < out.telemetry.best_cold_ops) {
                    out.telemetry.best_cold_ops = cp.ops;
                }
            }
            if (!best.valid || cp.ops < best.ops ||
                (cp.ops == best.ops && cp.peak_regs < best.peak_regs)) {
                best = std::move(cp);
            }
        }
    }

    if (!best.valid) {
        ValuePool p_fb(starts, limit);
        for (u64 t : targets) p_fb.ensure_binary_chain(t);
        best = compile_and_verify(puzzle, p_fb.vals, "binary_fallback", "hybrid", 100.0, seed, true);
    }

    // ========================================================================
    // Phase 5: Full-Budget Hub-Cone Ruin-and-Recreate (`DropHub` / `DropPair`)
    //          + Free-Pool-Anchored LLL/Euclidean/VAC/MITM + Neutral Basin-Hopping
    // ========================================================================
    if (best.valid && targets.size() >= 4 && elapsed_ms() < budget_ms * 0.94) {
        auto hash_val_set = [](const std::vector<u64>& vs) -> u64 {
            std::vector<u64> s = vs;
            std::sort(s.begin(), s.end());
            s.erase(std::unique(s.begin(), s.end()), s.end());
            u64 h = 0x9E3779B97F4A7C15ULL;
            for (u64 v : s) {
                h ^= v + 0x9E3779B97F4A7C15ULL + (h << 6) + (h >> 2);
            }
            return h;
        };

        // First full 1/2/3-op MITM + LLL single-target LNS polish on best
        polish_compiled_v6(puzzle, tbl, best,
                           std::min(3500.0, (budget_ms - elapsed_ms()) * 0.25),
                           seed + 777);

        CompiledProgram cur = best;
        std::unordered_set<u64> seen_hashes;
        seen_hashes.insert(hash_val_set(cur.value_set));
        int hops_since_improve = 0;

        std::mt19937_64 rng(seed ^ 0xA5A5A5A55A5A5A5AULL);
        int round = 0;
        int hub_cursor = 0;
        ExecutedDag cached_dag = trace_program_dag(puzzle, cur.program);
        auto cached_clusters = find_hub_drop_and_pair_clusters(cached_dag, targets, 32);
        bool dag_dirty = false;

        while (elapsed_ms() < budget_ms * 0.94 && round < 160) {
            ++round;
            if (dag_dirty) {
                cached_dag = trace_program_dag(puzzle, cur.program);
                cached_clusters = find_hub_drop_and_pair_clusters(cached_dag, targets, 32);
                hub_cursor = 0;
                dag_dirty = false;
            }

            std::vector<u64> sub_t, cone_keep;
            std::string cl_tag;
            bool is_hub_cluster = false;

            if (!cached_clusters.empty() && (round % 4 != 0)) {
                size_t idx = static_cast<size_t>(hub_cursor % static_cast<int>(cached_clusters.size()));
                ++hub_cursor;
                const auto& cl = cached_clusters[idx];
                sub_t = cl.drop_targets;
                cone_keep = cl.cone_keep;
                cl_tag = cl.kind; // "drop_hub" or "drop_pair"
                is_hub_cluster = true;
            } else {
                auto excl = compute_target_exclusive_costs(cached_dag, targets);
                std::vector<size_t> idxs(targets.size());
                std::iota(idxs.begin(), idxs.end(), 0);
                if (round % 12 == 4) {
                    std::vector<int> jscore(targets.size(), 0);
                    for (size_t i = 0; i < targets.size(); ++i) {
                        jscore[i] = excl[i] * 4 + static_cast<int>(rng() % 5);
                    }
                    std::sort(idxs.begin(), idxs.end(), [&](size_t a, size_t b) {
                        if (jscore[a] != jscore[b]) return jscore[a] > jscore[b];
                        return a < b;
                    });
                } else if (round % 12 == 8) {
                    std::sort(idxs.begin(), idxs.end(), [&](size_t a, size_t b) {
                        if (targets[a] != targets[b]) return targets[a] < targets[b];
                        return a < b;
                    });
                    size_t win = std::min<size_t>(targets.size() - 1, 3 + (rng() % 8));
                    size_t start = rng() % (targets.size() - win + 1);
                    std::rotate(idxs.begin(), idxs.begin() + static_cast<ptrdiff_t>(start), idxs.end());
                } else {
                    std::shuffle(idxs.begin(), idxs.end(), rng);
                }
                size_t k_sub = std::min<size_t>(targets.size() - 1, 3 + (rng() % 8));
                if (k_sub < 2) break;
                std::vector<u64> keep_t;
                for (size_t i = 0; i < targets.size(); ++i) {
                    if (i < k_sub) sub_t.push_back(targets[idxs[i]]);
                    else keep_t.push_back(targets[idxs[i]]);
                }
                cone_keep = extract_cone_values(cached_dag, keep_t);
                cl_tag = "cluster";
            }

            // Pick among 4 Free-Pool-Aware re-synthesis modes:
            //   0 = Exact 1/2/3-Op MITM + Free-Pool LLL Re-Bridge
            //   1 = Free-Pool-Anchored LLL + Exact-Div Hyper-DAG
            //   2 = Free-Pool + 1-Op Bilinear Euclidean Hub
            //   3 = Free-Pool-Seeded Signed VAC (mul+div)
            int mode = (is_hub_cluster && sub_t.size() <= 3 && (round % 2 == 1))
                           ? 0
                           : (round % 4);

            ValuePool p = make_seeded_pool(starts, limit, cone_keep);
            std::string r_strat, r_mod;
            double sub_b = std::min(380.0, std::max(70.0, (budget_ms - elapsed_ms()) * 0.18));

            if (mode == 0) {
                // Shuffle order on odd visits for diverse greedy MITM sequences
                std::vector<u64> ordered_sub = sub_t;
                if (round % 2 == 0) std::reverse(ordered_sub.begin(), ordered_sub.end());
                else if (ordered_sub.size() >= 3) std::shuffle(ordered_sub.begin(), ordered_sub.end(), rng);
                resynthesize_cluster_mitm_lll(p, tbl, ordered_sub, sub_b);
                r_strat = cl_tag + "_mitm";
                r_mod = "warm_graft";
            } else if (mode == 1) {
                solve_lll_target_dag_with_anchors(p, tbl, sub_t, cone_keep, 48, 14, sub_b);
                r_strat = cl_tag + "_lll";
                r_mod = "lll_lattice";
            } else if (mode == 2) {
                auto sub_hubs = discover_euclidean_hubs_v6(sub_t, limit, tbl, p, 6.0, 14, sub_b * 0.45);
                if (!sub_hubs.empty()) {
                    solve_euclidean_hubs_v6(p, tbl, sub_t, sub_hubs, 5, sub_b * 0.55);
                    r_strat = cl_tag + "_euc";
                    r_mod = "euclidean_hub";
                } else {
                    solve_lll_target_dag_with_anchors(p, tbl, sub_t, cone_keep, 40, 12, sub_b * 0.55);
                    r_strat = cl_tag + "_lll";
                    r_mod = "lll_lattice";
                }
            } else {
                solve_vac_div(p, tbl, sub_t, 16, 48, 12, 20, sub_b, seed + static_cast<u64>(round * 131));
                r_strat = cl_tag + "_vac";
                r_mod = "vac_div";
            }

            bool cov = true;
            for (u64 t : targets) {
                if (!p.has(t)) { cov = false; break; }
            }
            if (!cov) continue;

            auto pv = prune_value_set(spec, p.vals);
            size_t est = count_non_start(pv, starts);
            if (static_cast<int>(est) <= cur.ops) {
                auto cp = compile_and_verify(puzzle, pv, r_strat, r_mod, 140.0,
                                             seed + static_cast<u64>(round * 997), false);
                if (!cp.valid) continue;

                if (cp.ops < best.ops || (cp.ops == best.ops && cp.peak_regs < best.peak_regs)) {
                    bool strict_ops_win = (cp.ops < best.ops);
                    best = cp;
                    cur = std::move(cp);
                    seen_hashes.insert(hash_val_set(cur.value_set));
                    hops_since_improve = 0;
                    dag_dirty = true;
                    if (strict_ops_win && elapsed_ms() < budget_ms * 0.92) {
                        polish_compiled_v6(puzzle, tbl, best,
                                           std::min(1500.0, (budget_ms - elapsed_ms()) * 0.25),
                                           seed + static_cast<u64>(round * 313));
                        cur = best;
                        seen_hashes.insert(hash_val_set(cur.value_set));
                    }
                } else if (cp.ops == cur.ops) {
                    u64 h = hash_val_set(cp.value_set);
                    if (seen_hashes.insert(h).second) {
                        // Neutral plateau basin hop! Test immediate 1/2/3-op polish on new algebraic basis!
                        cur = std::move(cp);
                        dag_dirty = true;
                        ++hops_since_improve;
                        if (elapsed_ms() < budget_ms * 0.92) {
                            polish_compiled_v6(puzzle, tbl, cur,
                                               std::min(450.0, (budget_ms - elapsed_ms()) * 0.12),
                                               seed + static_cast<u64>(round * 521));
                            if (cur.ops < best.ops ||
                                (cur.ops == best.ops && cur.peak_regs < best.peak_regs)) {
                                best = cur;
                                hops_since_improve = 0;
                                seen_hashes.insert(hash_val_set(cur.value_set));
                            }
                        }
                        if (hops_since_improve >= 5) {
                            cur = best;
                            hops_since_improve = 0;
                            dag_dirty = true;
                        }
                    }
                }
            }
        }
    }

    out.best = std::move(best);
    out.telemetry.best_ops = out.best.valid ? out.best.ops : -1;
    out.telemetry.best_peak = out.best.valid ? out.best.peak_regs : -1;
    out.telemetry.best_strategy = out.best.strategy;
    out.telemetry.best_module = out.best.module;
    out.telemetry.elapsed_ms = elapsed_ms();
    return out;
}

}  // namespace struct_v6
