#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#include "math_utils.hpp"
#include "value_pool.hpp"
#include "steiner_mult.hpp"
#include "shared_solver.hpp"
#include "radix_solver.hpp"
#include "bank_beam.hpp"
#include "recursive_hub_v2.hpp"
#include "rational_hub_v3.hpp"
#include "lns_pool.hpp"
#include "offset_compress_v4.hpp"
#include "multi_hub_v4.hpp"
#include "bilinear_v4.hpp"
#include "factor_tree_v4.hpp"
#include "atom_dag_v5.hpp"
#include "target_dag_v5.hpp"
#include "warm_recombine_v5.hpp"

namespace struct_solver {

struct DecadePartition {
    std::vector<u64> in_dom;
    std::vector<u64> out_dom;
    double frac_dom = 1.0;
};

inline DecadePartition find_dominant_decade_window(const std::vector<u64>& T, double width = 1.0) {
    DecadePartition res;
    const size_t n = T.size();
    if (n == 0) return res;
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
        if (cnt > best_cnt) {
            best_cnt = cnt;
            best_lo = lo;
        }
    }
    double best_hi = best_lo + width + 1e-12;
    for (size_t j = 0; j < n; ++j) {
        if (logs[j] >= best_lo && logs[j] <= best_hi) res.in_dom.push_back(T[j]);
        else res.out_dom.push_back(T[j]);
    }
    res.frac_dom = static_cast<double>(res.in_dom.size()) / static_cast<double>(n);
    return res;
}

struct PoolCandidate {
    std::string name;
    std::string bucket; // "shared", "mult", "mixed", "beam" for diverse top-K emission!
    std::vector<u64> pruned_vals;
    size_t est_ops = 1000000;
};

inline size_t count_non_start(const std::vector<u64>& vals, const std::vector<u64>& starts) {
    std::unordered_set<u64> sset(starts.begin(), starts.end());
    size_t cnt = 0;
    for (u64 v : vals) {
        if (!sset.count(v)) ++cnt;
    }
    return cnt;
}

inline std::vector<CompiledProgram> solve_puzzle_portfolio_topk(
    const santa2026::Puzzle& puzzle,
    double budget_ms = 500.0,
    u64 seed = 42,
    int top_k = 1,
    bool verbose = false,
    const std::vector<santa2026::Instruction>* init_prog = nullptr) {
    auto t0 = std::chrono::steady_clock::now();
    auto elapsed_ms = [&]() -> double {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    };

    std::vector<u64> starts;
    starts.reserve(puzzle.starting_values.size());
    for (int64_t v : puzzle.starting_values) starts.push_back(static_cast<u64>(v));

    std::vector<u64> targets;
    targets.reserve(puzzle.targets.size());
    for (int64_t v : puzzle.targets) targets.push_back(static_cast<u64>(v));
    u64 limit = static_cast<u64>(puzzle.value_limit);

    reg_sched::PuzzleSpec spec = to_sched_spec(puzzle);

    SmallCostTable tbl;
    tbl.build(starts, limit);

    std::vector<PoolCandidate> cands;
    auto register_pool = [&](const std::string& name, const std::string& bucket, const ValuePool& pool) {
        for (u64 t : targets) {
            if (!pool.has(t)) return;
        }
        auto pv = prune_value_set(spec, pool.vals);
        size_t ops = count_non_start(pv, starts);
        cands.push_back({name, bucket, std::move(pv), ops});
    };

    u64 max_t = 0;
    for (u64 t : targets) max_t = std::max(max_t, t);

    // 0. Tiny fast path
    if (limit <= 4096 || (targets.size() <= 4 && max_t <= 16384)) {
        ValuePool p_tiny(starts, limit);
        solve_tiny_bfs(p_tiny, targets, tbl);
        register_pool("tiny_bfs", "beam", p_tiny);
        if (!cands.empty()) {
            auto cp = compile_and_verify(puzzle, cands[0].pruned_vals, "tiny_bfs", 50.0, seed, false);
            if (cp.valid) return {cp};
        }
    }

    // 1. Upgraded MDL-ACD Hub Discovery (all-pairs CF + semiconvergents + exact LS refinement + LLL)
    auto hubs_full = discover_mdl_hubs(targets, limit, 10.0, 40);
    auto atoms_full = recover_shared_atoms(targets, hubs_full, limit);
    bool has_any_mdl = (!hubs_full.empty() && hubs_full[0].mdl >= 10.0);
    bool has_strong_mdl = (!hubs_full.empty() && hubs_full[0].mdl >= 12.0);

    // 2a-v5. StructSolver v5 Flagship: Multi-Scale Atom-DAG (8-28b atoms, deg-2/3 monomials,
    //        prefix harvesting, unbounded smooth q) + Recursive Target & Rational-Ratio DAG!
    if (targets.size() >= 3) {
        {
            ValuePool p_ad5(starts, limit);
            if (solve_atom_dag_v5(p_ad5, tbl, targets, hubs_full, atoms_full, 12, 20, puzzle.registers, false)) {
                register_pool("atom_dag_v5", "shared", p_ad5);
            }
        }
        if (targets.size() >= 26 && elapsed_ms() < budget_ms * 0.40) {
            ValuePool p_ad5t(starts, limit);
            if (solve_atom_dag_v5(p_ad5t, tbl, targets, hubs_full, atoms_full, 7, 14, puzzle.registers, false)) {
                register_pool("atom_dag_v5_tight", "shared", p_ad5t);
            }
        }
        if (elapsed_ms() < budget_ms * 0.72) {
            ValuePool p_ad5h(starts, limit);
            if (solve_atom_dag_v5(p_ad5h, tbl, targets, hubs_full, atoms_full, 12, 20, puzzle.registers, true)) {
                register_pool("atom_dag_v5_hubs", "shared", p_ad5h);
            }
        }
        {
            ValuePool p_td5(starts, limit);
            solve_target_dag_v5(p_td5, tbl, targets, hubs_full, 10, 20, puzzle.registers, false);
            register_pool("target_dag_v5", "mult", p_td5);
        }
        if (targets.size() >= 22 && elapsed_ms() < budget_ms * 0.78) {
            ValuePool p_td5t(starts, limit);
            solve_target_dag_v5(p_td5t, tbl, targets, hubs_full, 6, 18, puzzle.registers, true);
            register_pool("target_dag_v5_tight", "mult", p_td5t);
        }
    }

    // 2a. StructSolver v4 Flagship: Multi-Hub + Pre-Multiplication Perturbed-Hub (H + d_pre)*M + d_post +
    //     Joint Cross-Hub Pooled Multiplier-Chain Steiner + DagOffsetBank Residual Compression!
    if (targets.size() >= 4) {
        {
            ValuePool p_v4a(starts, limit);
            solve_multi_hub_v4(p_v4a, tbl, targets, hubs_full, atoms_full, true, 14, 20, puzzle.registers);
            register_pool("multi_hub_v4_atoms", "shared", p_v4a);
        }
        {
            ValuePool p_v4(starts, limit);
            solve_multi_hub_v4(p_v4, tbl, targets, hubs_full, atoms_full, false, 14, 20, puzzle.registers);
            register_pool("multi_hub_v4", "shared", p_v4);
        }
        {
            ValuePool p_bil(starts, limit);
            if (solve_bilinear_hubs_v4(p_bil, tbl, targets, hubs_full, atoms_full, 10, 20, puzzle.registers, false)) {
                register_pool("bilinear_v4", "shared", p_bil);
            }
        }
        if (elapsed_ms() < budget_ms * 0.70) {
            ValuePool p_bilh(starts, limit);
            if (solve_bilinear_hubs_v4(p_bilh, tbl, targets, hubs_full, atoms_full, 10, 20, puzzle.registers, true)) {
                register_pool("bilinear_v4_hubs", "shared", p_bilh);
            }
        }
    }

    // 2b. StructSolver v4 Smooth & Shifted-Smooth Factor-Tree Steiner Solver (p <= 16384 + Pollard-Rho + Exact-Div!)
    {
        ValuePool p_ft4(starts, limit);
        solve_factor_tree_v4(p_ft4, tbl, targets, hubs_full, 28, 20, puzzle.registers, false);
        register_pool("factor_tree_v4", "mult", p_ft4);
    }
    if (targets.size() >= 22 && elapsed_ms() < budget_ms * 0.80) {
        ValuePool p_ft4t(starts, limit);
        solve_factor_tree_v4(p_ft4t, tbl, targets, hubs_full, 16, 18, puzzle.registers, true);
        register_pool("factor_tree_v4_tight", "mult", p_ft4t);
    }

    // 2c. StructSolver v3 Flagship (ALWAYS runs -> strict monotonic <= v3 guarantee!)
    if (targets.size() >= 4) {
        {
            ValuePool p_v3a(starts, limit);
            solve_rational_hub_v3(p_v3a, tbl, targets, hubs_full, atoms_full, true, 12, 20, puzzle.registers);
            register_pool("rat_hub_v3_atoms", "shared", p_v3a);
        }
        {
            ValuePool p_v3(starts, limit);
            solve_rational_hub_v3(p_v3, tbl, targets, hubs_full, atoms_full, false, 12, 20, puzzle.registers);
            register_pool("rat_hub_v3", "shared", p_v3);
        }
    }

    // 2b. StructSolver v2 Recursive Hub (ALWAYS runs when has_any_mdl -> monotonic <= v2 guarantee!)
    if (has_any_mdl) {
        if (!atoms_full.atoms.empty()) {
            ValuePool p_rh2(starts, limit);
            solve_recursive_hub_v2(p_rh2, tbl, targets, hubs_full, atoms_full, true, 6, 20, puzzle.registers);
            register_pool("rec_hub_v2_atoms", "shared", p_rh2);
        }
        if (elapsed_ms() < budget_ms * 0.85) {
            ValuePool p_rh1(starts, limit);
            solve_recursive_hub_v2(p_rh1, tbl, targets, hubs_full, atoms_full, false, 6, 20, puzzle.registers);
            register_pool("rec_hub_v2", "shared", p_rh1);
        }
        if (has_strong_mdl && elapsed_ms() < budget_ms * 0.88) {
            ValuePool p_st1(starts, limit);
            solve_shared_target_tree(p_st1, tbl, targets, hubs_full, atoms_full, false, 20);
            register_pool("shared_tree_sparse", "shared", p_st1);
        }
    }

    // 3. StructSolver v2/v3 Shifted-Factor Steiner DAG + Prime-Power Sharing (ALWAYS runs!)
    {
        ValuePool p_ms2(starts, limit);
        solve_mult_shifted_steiner_v2(p_ms2, tbl, targets, hubs_full, 24, 20, puzzle.registers, false);
        register_pool("mult_steiner_v2", "mult", p_ms2);
    }
    if (elapsed_ms() < budget_ms * 0.80) {
        ValuePool p_ml(starts, limit);
        solve_mult_lean_beam(p_ml, tbl, targets, hubs_full, 16, 18, puzzle.registers, false);
        register_pool("mult_lean_beam", "mult", p_ml);
    }
    if (targets.size() >= 22 && elapsed_ms() < budget_ms * 0.84) {
        ValuePool p_ms2t(starts, limit);
        solve_mult_shifted_steiner_v2(p_ms2t, tbl, targets, hubs_full, 14, 18, puzzle.registers, true);
        register_pool("mult_steiner_v2_tight", "mult", p_ms2t);
    }

    // 4. Mixed-Family Dominant-Decade Partitioned Candidate v3 (NEVER starved on mixed puzzles!)
    auto part = find_dominant_decade_window(targets, 1.0);
    if (part.out_dom.size() >= 2 && part.in_dom.size() >= 4 && part.frac_dom <= 0.90) {
        auto hubs_out = discover_mdl_hubs(part.out_dom, limit, 8.5, 24);
        auto atoms_out = recover_shared_atoms(part.out_dom, hubs_out, limit);

        ValuePool best_out_pool(starts, limit);
        size_t best_out_ops = 1000000000;

        {
            ValuePool p1(starts, limit);
            solve_rational_hub_v3(p1, tbl, part.out_dom, hubs_out, atoms_out, false, 8, 16, puzzle.registers);
            size_t ops1 = p1.non_start_count();
            if (ops1 < best_out_ops) { best_out_ops = ops1; best_out_pool = std::move(p1); }
        }
        {
            ValuePool p2(starts, limit);
            solve_mult_shifted_steiner_v2(p2, tbl, part.out_dom, hubs_out, 14, 18, puzzle.registers, false);
            size_t ops2 = p2.non_start_count();
            if (ops2 < best_out_ops) { best_out_ops = ops2; best_out_pool = std::move(p2); }
        }
        {
            ValuePool p3(starts, limit);
            if (solve_atom_dag_v5(p3, tbl, part.out_dom, hubs_out, atoms_out, 10, 18, puzzle.registers, false)) {
                size_t ops3 = p3.non_start_count();
                if (ops3 < best_out_ops) { best_out_ops = ops3; best_out_pool = std::move(p3); }
            }
        }
        {
            ValuePool p4(starts, limit);
            solve_target_dag_v5(p4, tbl, part.out_dom, hubs_out, 8, 18, puzzle.registers, false);
            size_t ops4 = p4.non_start_count();
            if (ops4 < best_out_ops) { best_out_ops = ops4; best_out_pool = std::move(p4); }
        }

        std::vector<u64> out_anchors;
        for (size_t hi = 0; hi < std::min<size_t>(hubs_out.size(), 3); ++hi) {
            if (best_out_pool.has(hubs_out[hi].d)) out_anchors.push_back(hubs_out[hi].d);
        }

        std::vector<u64> rem_dom;
        for (u64 t : part.in_dom) {
            if (!best_out_pool.try_build_in_2(t)) rem_dom.push_back(t);
        }
        int locked_cnt = static_cast<int>(targets.size()) - static_cast<int>(rem_dom.size());

        {
            ValuePool pm_b = best_out_pool;
            solve_targets_bank_beam(pm_b, tbl, rem_dom, 3, 24, 4, 2, 20, out_anchors, puzzle.registers, locked_cnt, true);
            register_pool("mixed_v3_hispan", "mixed", pm_b);
        }
        if (elapsed_ms() < budget_ms * 0.88) {
            ValuePool pm_a = best_out_pool;
            solve_targets_bank_beam(pm_a, tbl, rem_dom, 2, 16, 0, 0, 20, out_anchors, puzzle.registers, locked_cnt, true);
            register_pool("mixed_v3_tight", "mixed", pm_a);
        }
    }
    // 4b. StructSolver v4 Hybrid Mixed Mode (auto-detects >= 4 structured targets inside mixed puzzles!)
    if (targets.size() >= 8 && elapsed_ms() < budget_ms * 0.88) {
        ValuePool pm4(starts, limit);
        if (solve_mixed_v4(pm4, tbl, targets, 20, puzzle.registers)) {
            register_pool("mixed_v4_core", "mixed", pm4);
        }
    }

    // 5. Register-Bounded Bank-Beam Portfolio
    {
        ValuePool p_bbhp(starts, limit);
        solve_targets_bank_beam(p_bbhp, tbl, targets, 3, 26, 6, 2, 20, {}, puzzle.registers, 0, true);
        register_pool("bank_beam_hispan_phased", "beam", p_bbhp);
    }
    {
        ValuePool p_bbt(starts, limit);
        solve_targets_bank_beam(p_bbt, tbl, targets, 2, 18, 2, 0, 20, {}, puzzle.registers, 0, false);
        register_pool("bank_beam_tight18", "beam", p_bbt);
    }
    if (targets.size() >= 22 && elapsed_ms() < budget_ms * 0.92) {
        ValuePool p_bbu(starts, limit);
        solve_targets_bank_beam(p_bbu, tbl, targets, 2, 12, 0, 0, 20, {}, puzzle.registers, 0, true);
        register_pool("bank_beam_ultra12", "beam", p_bbu);
    }
    if (elapsed_ms() < budget_ms * 0.94) {
        ValuePool p_bbh(starts, limit);
        solve_targets_bank_beam(p_bbh, tbl, targets, 3, 26, 6, 2, 22, {}, puzzle.registers, 0, false);
        register_pool("bank_beam_hispan", "beam", p_bbh);
    }
    {
        ValuePool p_bbs(starts, limit);
        solve_targets_bank_beam(p_bbs, tbl, targets, 0, 28, 6, 4, 22, {}, puzzle.registers, 0, false);
        register_pool("bank_beam_smooth", "beam", p_bbs);
    }

    // 6. Optional Exact Steiner on moderate targets (<= 10^14)
    if (max_t <= 100000000000000ULL && elapsed_ms() < budget_ms * 0.95) {
        ValuePool p_m2(starts, limit);
        solve_multiplicative_exact_steiner(p_m2, tbl, targets, 24);
        register_pool("mult_exact_steiner", "mult", p_m2);
    }

    // 7. Guaranteed <= 24-register Compact Bank-64 Horner safety net
    {
        ValuePool p_bk(starts, limit);
        solve_compact_radix_bank(p_bk, tbl, targets, 64);
        register_pool("compact_bank64", "beam", p_bk);
    }

    std::sort(cands.begin(), cands.end(), [](const PoolCandidate& a, const PoolCandidate& b) {
        return a.est_ops < b.est_ops;
    });

    // Hybrid union of top 2 candidates (and top cross-bucket pair!) pruned via exact value-set pruning (fast <5ms, always runs!)
    if (cands.size() >= 2) {
        std::vector<u64> merged = cands[0].pruned_vals;
        merged.insert(merged.end(), cands[1].pruned_vals.begin(), cands[1].pruned_vals.end());
        auto pv = prune_value_set(spec, merged);
        size_t m_ops = count_non_start(pv, starts);
        if (m_ops < cands[0].est_ops) {
            cands.insert(cands.begin(), {"hybrid_union", "hybrid", std::move(pv), m_ops});
        }
        // Also try cross-bucket unions (shared+mult, shared+mixed, shared+beam) if they exist!
        int idx_sh = -1, idx_ml = -1, idx_mx = -1, idx_bm = -1;
        for (size_t i = 0; i < cands.size(); ++i) {
            if (idx_sh < 0 && cands[i].bucket == "shared") idx_sh = static_cast<int>(i);
            if (idx_ml < 0 && cands[i].bucket == "mult") idx_ml = static_cast<int>(i);
            if (idx_mx < 0 && cands[i].bucket == "mixed") idx_mx = static_cast<int>(i);
            if (idx_bm < 0 && cands[i].bucket == "beam") idx_bm = static_cast<int>(i);
        }
        auto try_pair_union = [&](int ia, int ib, const char* uname) {
            if (ia < 0 || ib < 0 || ia == ib) return;
            std::vector<u64> m2 = cands[static_cast<size_t>(ia)].pruned_vals;
            m2.insert(m2.end(), cands[static_cast<size_t>(ib)].pruned_vals.begin(),
                      cands[static_cast<size_t>(ib)].pruned_vals.end());
            auto pv2 = prune_value_set(spec, m2);
            size_t m2_ops = count_non_start(pv2, starts);
            if (m2_ops < cands[0].est_ops) {
                cands.insert(cands.begin(), {uname, "hybrid", std::move(pv2), m2_ops});
            }
        };
        try_pair_union(idx_sh, idx_ml, "hybrid_shared_mult");
        try_pair_union(idx_sh, idx_mx, "hybrid_shared_mixed");
        try_pair_union(idx_sh, idx_bm, "hybrid_shared_beam");
        // Also try atom_dag_v5 U target_dag_v5 specifically (complementary structural engines!)
        int idx_ad5 = -1, idx_td5 = -1;
        for (size_t i = 0; i < cands.size(); ++i) {
            if (idx_ad5 < 0 && cands[i].name.rfind("atom_dag_v5", 0) == 0) idx_ad5 = static_cast<int>(i);
            if (idx_td5 < 0 && cands[i].name.rfind("target_dag_v5", 0) == 0) idx_td5 = static_cast<int>(i);
        }
        try_pair_union(idx_ad5, idx_td5, "hybrid_atom_target_v5");
    }

    // 7b. StructSolver v5 Warm-Start Mixed-Family Recombiner & Hybrid Splicer (--init-csv)
    CompiledProgram warm_baseline;
    if (init_prog != nullptr && !init_prog->empty()) {
        auto vr_init = santa2026::verify_program(puzzle, *init_prog, true);
        if (vr_init.valid) {
            warm_baseline.valid = true;
            warm_baseline.ops = vr_init.length;
            warm_baseline.peak_regs = vr_init.peak_live_regs;
            warm_baseline.program = *init_prog;
            warm_baseline.strategy = "warm_init";
            ExecutedDag d_init = trace_program_dag(puzzle, *init_prog);
            std::unordered_set<u64> wseen;
            for (u64 v : d_init.vals) {
                if (wseen.insert(v).second) warm_baseline.value_set.push_back(v);
            }

            // Collect up to 4 diverse cold candidates: best overall, best atom_dag_v5, best target_dag_v5, next best
            std::vector<std::vector<u64>> top_cold;
            std::unordered_set<size_t> picked_ci;
            auto add_ci = [&](size_t ci) {
                if (ci < cands.size() && picked_ci.insert(ci).second) {
                    top_cold.push_back(cands[ci].pruned_vals);
                }
            };
            if (!cands.empty()) add_ci(0);
            for (size_t i = 0; i < cands.size(); ++i) {
                if (cands[i].name.rfind("atom_dag_v5", 0) == 0) { add_ci(i); break; }
            }
            for (size_t i = 0; i < cands.size(); ++i) {
                if (cands[i].name.rfind("target_dag_v5", 0) == 0) { add_ci(i); break; }
            }
            for (size_t i = 1; i < cands.size() && top_cold.size() < 4; ++i) {
                add_ci(i);
            }
            auto warm_cands = generate_warm_recombine_candidates_v5(puzzle, *init_prog, tbl, top_cold);
            for (auto& wc : warm_cands) {
                cands.push_back({std::move(wc.name), "warm", std::move(wc.pruned_vals), wc.est_ops});
            }
            std::sort(cands.begin(), cands.end(), [](const PoolCandidate& a, const PoolCandidate& b) {
                return a.est_ops < b.est_ops;
            });
        }
    }

    if (verbose) {
        std::cerr << "[" << puzzle.id << "] cands=" << cands.size()
                  << " gen_ms=" << elapsed_ms() << ":\n";
        for (const auto& c : cands) {
            std::cerr << "   cand " << c.name << " [" << c.bucket << "] est_ops=" << c.est_ops
                      << " (" << (static_cast<double>(c.est_ops) / std::max<size_t>(1, targets.size())) << "/T)\n";
        }
    }

    // Compile top overall candidates AND (when top_k > 1) best candidate from each distinct bucket!
    std::vector<size_t> compile_order;
    std::vector<uint8_t> queued(cands.size(), 0);
    auto queue_idx = [&](size_t idx) {
        if (idx < cands.size() && !queued[idx]) {
            queued[idx] = 1;
            compile_order.push_back(idx);
        }
    };

    // Queue top 3 overall first
    for (size_t i = 0; i < std::min<size_t>(cands.size(), 3); ++i) queue_idx(i);
    // If top_k > 1, also guarantee compiling the best candidate from each structural bucket!
    if (top_k > 1) {
        for (const char* b : {"shared", "mult", "mixed", "beam"}) {
            for (size_t i = 0; i < cands.size(); ++i) {
                if (cands[i].bucket == b) {
                    queue_idx(i);
                    break;
                }
            }
        }
    }
    // Queue remaining as fallback in case top candidates fail 48-reg scheduling
    for (size_t i = 0; i < cands.size(); ++i) queue_idx(i);

    std::vector<CompiledProgram> compiled;
    CompiledProgram best;
    if (warm_baseline.valid) {
        best = warm_baseline;
        compiled.push_back(warm_baseline);
    }
    std::unordered_set<std::string> compiled_buckets;
    size_t ok_cnt = 0;
    const size_t target_ok = static_cast<size_t>(std::max(3, top_k + 1));

    for (size_t pos = 0; pos < compile_order.size(); ++pos) {
        size_t ci = compile_order[pos];
        if (top_k <= 1 && best.valid && static_cast<int>(cands[ci].est_ops) > best.ops + 2) break;
        if (top_k > 1 && ok_cnt >= target_ok && compiled_buckets.count(cands[ci].bucket)) continue;
        if (ok_cnt >= target_ok + 2) break;

        double rem_ms = std::max(45.0, budget_ms - elapsed_ms());
        auto cp = compile_and_verify(puzzle, cands[ci].pruned_vals, cands[ci].name,
                                     std::min(140.0, rem_ms), seed + ci, false);
        if (verbose) {
            std::cerr << "   compile " << cands[ci].name << " valid=" << cp.valid
                      << " ops=" << cp.ops << " pk=" << cp.peak_regs << " err=" << cp.error << "\n";
        }
        if (cp.valid) {
            ++ok_cnt;
            compiled_buckets.insert(cands[ci].bucket);
            if (!best.valid || cp.ops < best.ops ||
                (cp.ops == best.ops && cp.peak_regs < best.peak_regs)) {
                best = cp;
            }
            compiled.push_back(std::move(cp));
        }
    }

    if (!best.valid) {
        ValuePool p_fb(starts, limit);
        for (u64 t : targets) p_fb.ensure_binary_chain(t);
        best = compile_and_verify(puzzle, p_fb.vals, "binary_fallback", 50.0, seed, true);
        if (best.valid) compiled.push_back(best);
    }

    // 8. Iterative Exclusive-Chain Value-Pool LNS + StructSolver v4 DagOffsetBank Polish!
    if (best.valid && targets.size() >= 4) {
        double lns_budget = std::max(420.0, budget_ms - elapsed_ms());
        polish_compiled_v4(puzzle, best, std::min(140.0, lns_budget * 0.35), seed + 555, verbose);
        compress_program_lns(puzzle, best, std::min(320.0, lns_budget * 0.70), seed + 777, verbose);
        polish_compiled_v4(puzzle, best, std::min(100.0, std::max(60.0, budget_ms - elapsed_ms())), seed + 888, verbose);
        compiled.push_back(best);
        if (compiled.size() >= 2 && elapsed_ms() < budget_ms * 0.92) {
            CompiledProgram runner_up;
            for (const auto& cp : compiled) {
                if (cp.valid && cp.strategy != best.strategy) {
                    if (!runner_up.valid || cp.ops < runner_up.ops) runner_up = cp;
                }
            }
            if (runner_up.valid && runner_up.ops <= best.ops + 6) {
                double ru_b = std::min(180.0, std::max(80.0, budget_ms - elapsed_ms()));
                compress_program_lns(puzzle, runner_up, ru_b, seed + 999, false);
                if (runner_up.valid && (runner_up.ops < best.ops ||
                    (runner_up.ops == best.ops && runner_up.peak_regs < best.peak_regs))) {
                    best = runner_up;
                }
                compiled.push_back(std::move(runner_up));
            }
        }
    }

    // Deduplicate and return top_k diverse valid compiled programs (best first!)
    std::sort(compiled.begin(), compiled.end(), [](const CompiledProgram& a, const CompiledProgram& b) {
        if (a.ops != b.ops) return a.ops < b.ops;
        return a.peak_regs < b.peak_regs;
    });

    std::vector<CompiledProgram> out;
    std::unordered_set<std::string> seen_strat;
    for (auto& cp : compiled) {
        if (!cp.valid) continue;
        if (out.empty()) {
            seen_strat.insert(cp.strategy);
            out.push_back(std::move(cp));
            if (static_cast<int>(out.size()) >= top_k) break;
            continue;
        }
        if (seen_strat.count(cp.strategy)) continue;
        seen_strat.insert(cp.strategy);
        out.push_back(std::move(cp));
        if (static_cast<int>(out.size()) >= top_k) break;
    }

    if (out.empty()) out.push_back(std::move(best));
    return out;
}

inline CompiledProgram solve_puzzle_portfolio(
    const santa2026::Puzzle& puzzle,
    double budget_ms = 500.0,
    u64 seed = 42,
    bool verbose = false,
    const std::vector<santa2026::Instruction>* init_prog = nullptr) {
    auto res = solve_puzzle_portfolio_topk(puzzle, budget_ms, seed, 1, verbose, init_prog);
    return res.empty() ? CompiledProgram{} : std::move(res[0]);
}

}  // namespace struct_solver
