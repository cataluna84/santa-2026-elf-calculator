#pragma once

// Clean-room C++20 Struct-LNS v2 Orchestrator Engine:
// Iterates Module 1 (Warm High-MDL Hub/Monomial Splicer + Prefix-Lock Mixed Split),
// Module 2 (Warm-Seeded JVASC with exact `/` + Rational Ratio + Smooth-Core Compaction),
// and Module 3 (Exact/Beam Multi-Output Local Sub-DAG Window Rewriter) with strict
// monotonicity, dual exact verification, and per-module causal attribution telemetry.

#include "common.hpp"
#include "hub_splicer.hpp"
#include "jvasc_splicer.hpp"
#include "window_rewriter.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <string>

namespace struct_lns {

struct EngineConfig {
    double seconds_per_puzzle = 20.0;
    u64 seed = 42;
    bool enable_m1_hub = true;
    bool enable_m2_jvasc = true;
    bool enable_m3_window = true;
    bool verbose = false;
};

struct PuzzleRunResult {
    std::string id;
    bool valid = false;
    int init_ops = 0;
    int init_peak = 0;
    int final_ops = 0;
    int final_peak = 0;
    int delta_ops = 0;
    double elapsed_sec = 0.0;
    HubSpliceStats m1_stats;
    JvascStats m2_stats;
    WindowStats m3_stats;
    std::vector<reg_sched::Instruction> program;
    std::string error;
};

inline PuzzleRunResult solve_puzzle_struct_lns_v2(
    const PuzzleRecord& pz,
    const std::vector<reg_sched::Instruction>& init_prog,
    const PuzzleHints* hints,
    const EngineConfig& cfg) {
    auto t0 = Clock::now();
    PuzzleRunResult res;
    res.id = pz.id;

    VerifiedSolution best = dual_verify(pz, init_prog);
    if (!best.valid) {
        res.error = "Invalid initial program: " + best.error;
        res.elapsed_sec = elapsed_sec(t0);
        return res;
    }

    res.init_ops = best.ops;
    res.init_peak = best.peak_live;

    auto total_deadline = t0 + std::chrono::duration_cast<Clock::duration>(
                                   std::chrono::duration<double>(cfg.seconds_per_puzzle));

    // Allocate phase budgets cleanly across 2 outer LNS cycles so Modules 1, 2, 3 feed each other!
    const double total_s = std::max(0.5, cfg.seconds_per_puzzle);
    const double m1_frac = cfg.enable_m1_hub ? 0.36 : 0.0;
    const double m2_frac = cfg.enable_m2_jvasc ? 0.24 : 0.0;
    const double m3_frac = cfg.enable_m3_window ? 0.40 : 0.0;
    const double sum_f = std::max(1e-6, m1_frac + m2_frac + m3_frac);

    auto make_sub_deadline = [&](double frac) {
        auto d = Clock::now() + std::chrono::duration_cast<Clock::duration>(
                                    std::chrono::duration<double>(total_s * (frac / sum_f)));
        return (d < total_deadline) ? d : total_deadline;
    };

    for (int outer = 0; outer < 2; ++outer) {
        if (Clock::now() >= total_deadline) break;
        const double outer_scale = (outer == 0) ? 0.65 : 0.35;
        int ops_before_outer = best.ops;

        if (cfg.enable_m1_hub && Clock::now() < total_deadline) {
            run_hub_splicer_pass(pz, hints, best, res.m1_stats,
                                 make_sub_deadline(m1_frac * outer_scale),
                                 cfg.seed ^ (static_cast<u64>(outer) * 0x11111111ULL + 1ULL));
        }

        if (cfg.enable_m2_jvasc && Clock::now() < total_deadline) {
            run_jvasc_splicer_pass(pz, hints, best, res.m2_stats,
                                   make_sub_deadline(m2_frac * outer_scale),
                                   cfg.seed ^ (static_cast<u64>(outer) * 0x22222222ULL + 2ULL));
        }

        if (cfg.enable_m3_window && Clock::now() < total_deadline) {
            run_window_rewriter_pass(pz, best, res.m3_stats,
                                     make_sub_deadline(m3_frac * outer_scale),
                                     cfg.seed ^ (static_cast<u64>(outer) * 0x33333333ULL + 3ULL));
        }

        // If outer == 0 made no progress and time remains, let Module 3 use remaining time cleanly
        if (outer == 0 && best.ops == ops_before_outer && !cfg.enable_m3_window) break;
    }

    // Final safety dual-verification & strict monotonicity guarantee
    VerifiedSolution final_chk = dual_verify(pz, best.program);
    if (!final_chk.valid || final_chk.ops > res.init_ops) {
        best = dual_verify(pz, init_prog);
    } else {
        best = std::move(final_chk);
    }

    res.valid = best.valid;
    res.final_ops = best.ops;
    res.final_peak = best.peak_live;
    res.delta_ops = res.final_ops - res.init_ops;
    res.program = std::move(best.program);
    res.elapsed_sec = elapsed_sec(t0);
    return res;
}

}  // namespace struct_lns
