#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "cosynth_oracle.cuh"
#include "verifier.hpp"

namespace cosynth {

struct SolverConfig {
    double seconds_per_puzzle = 60.0;
    double phase1_budget_frac = 0.15;   // Phase 1 evolutionary bank co-design
    double phase2_budget_frac = 0.35;   // Phase 2 cold hub-collision peeling
    // Remaining ~0.50 goes to Phase 3 warm LNS
    int phase1_gens = 120;
    int phase2_top_banks = 3;
    int max_bank_size = 40;
    int lns_window_size = 42;
    bool run_cold = true;
    bool run_lns = true;
    bool include_exact_div = true;
    bool include_t7b_factor = true;
    bool include_t8_d3xd3 = true;
    bool include_shifted_hubs = true;
    uint64_t seed = 42ULL;
};

struct PuzzleAttribution {
    std::string id;
    int init_ops = -1;
    int init_peak = -1;
    int cold_ops = -1;
    int cold_peak = -1;
    int lns_ops = -1;
    int lns_peak = -1;
    int best_ops = -1;
    int best_peak = -1;
    std::string best_source = "none";

    // Timing breakdown (ms)
    double phase1_ms = 0.0;
    double phase2_ms = 0.0;
    double phase3_ms = 0.0;
    double total_ms = 0.0;

    // Detailed template & cluster telemetry
    int tpl_hits[8] = {0, 0, 0, 0, 0, 0, 0, 0};  // indexed by TemplateKind
    int exact_div_hits = 0;
    int cluster_k_hits[5] = {0, 0, 0, 0, 0};     // index 1=k1, 2=k2, 3=k3, 4=k4+
    int shifted_hub_hits = 0;
    int target_as_hub_hits = 0;
    int lns_accepted_moves = 0;
    int lns_k1_moves = 0;
    int lns_multi_moves = 0;
    int lns_windows_tried = 0;
    int phase1_evals = 0;
    double d3_bloom_fpr = 0.0;
};

struct SolveOutput {
    std::vector<santa2026::Instruction> cold_program;
    std::vector<santa2026::Instruction> lns_program;
    std::vector<santa2026::Instruction> best_program;
    PuzzleAttribution attr;
};

SolveOutput solve_puzzle(
    CosynthOracle& oracle,
    const santa2026::Puzzle& puzzle,
    const std::vector<santa2026::Instruction>* init_program,
    const SolverConfig& cfg);

}  // namespace cosynth
