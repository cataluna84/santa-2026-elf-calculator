#pragma once

// StampPool-GPU solver:
//   Phase 1: Compact concentrated B/2 Stamp-Basis (Kohonen-Corander |D1_half| + spread)
//   Phase 2: GPU D2-width multi-target quotient-hub harvest (h = round(T_i / m))
//   Phase 3: Dynamic pool promotion & register-lifetime-aware phased retirement (pk <= 48)

#include <cstdint>
#include <string>
#include <vector>

#include "common.hpp"
#include "gpu_pool.cuh"

namespace stamppool {

struct SolverOptions {
    double time_budget_sec = 120.0;
    uint64_t seed = 202624001ULL;
    int max_regs = 47;         // target strictly < 48 (0 pk48 violations)
    int max_m = 140000;        // max D2_half multipliers per GPU step
    int max_restarts = 1000;   // bounded by time_budget_sec
    bool verbose = true;
};

struct PuzzleSolveStats {
    std::string puzzle_id;
    bool valid = false;
    int best_ops = 0;
    int peak_live_regs = 0;
    int stamp_basis_ops = 0;
    int pruned_ops = 0;
    int d1_half_init = 0;
    int d1_half_peak = 0;
    int d2_half_init = 0;
    int d2_half_peak = 0;
    int64_t harvested_2t = 0;
    int64_t harvested_3t = 0;
    int64_t harvested_4t_plus = 0;
    int accepted_1t_direct = 0;
    int accepted_2t_hubs = 0;
    int accepted_3t_hubs = 0;
    int accepted_4t_plus_hubs = 0;
    int fallback_targets = 0;
    int restarts_completed = 0;
    int best_restart_idx = -1;
    int best_basis_half_ops = 0;
    int best_band_shift = 0;
    double first_half_ops_per_t = 0.0;
    double second_half_ops_per_t = 0.0;
    double first_half_bits_per_op = 0.0;
    double second_half_bits_per_op = 0.0;
    double total_bits_per_op = 0.0;
    double elapsed_sec = 0.0;
};

struct SolveOutput {
    std::vector<Instruction> best_program;
    PuzzleSolveStats stats;
};

SolveOutput solve_puzzle_stamppool(
    const Puzzle& puz,
    GpuPoolEngine& gpu,
    const SolverOptions& opts);

}  // namespace stamppool
