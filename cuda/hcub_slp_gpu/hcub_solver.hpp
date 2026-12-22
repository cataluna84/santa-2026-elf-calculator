#pragma once

// Clean-room Hcub-SLP Mode B Solver:
//   - Correlated multi-target cluster extraction (k = 2, 3, 4, 5, 6, 8)
//   - Whole-cluster Hcub Chokudai / Beam Search with GPU Backward Cone Intersection
//     & Forward Hcub D1 Scoring + incremental delta acceleration
//   - Register-schedule-coupled acceptance (<= 48 regs inside the loop) & pk48 relief moves

#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include "common.hpp"
#include "gpu_hcub.cuh"

namespace hcub_slp {

struct SolverConfig {
    double time_budget_sec = 180.0;
    uint64_t seed = 202625001ULL;
    int beam_width = 48;
    int max_gpu_refreshes_per_cluster = 2;
    bool enable_reg_relief = true;
    bool verbose = true;
};

struct PuzzleTelemetry {
    std::string id;
    int bits = 0;
    int num_targets = 0;
    int head_ops = 0;
    int head_peak = 0;
    int head_peak_steps = 0;
    int final_ops = 0;
    int final_peak = 0;
    int final_peak_steps = 0;
    int delta_ops = 0;
    int delta_peak = 0;

    int clusters_tried = 0;
    int rounds_completed = 0;
    std::array<int, 9> accepted_by_k{};     // indexed by k in {2,3,4,5,6,8}
    std::array<int, 9> tried_by_k{};
    int hcub_bridge_hits = 0;               // accepted moves using multi-target bridge
    int single_target_hits = 0;             // accepted moves using only single-target chains
    int op_reducing_found = 0;              // cluster solutions with cand_ops < cur_ops
    int reg_sched_accepted = 0;             // op-reducing solutions accepted at <= 48 regs
    int reg_sched_rejected = 0;             // op-reducing solutions rejected by 48-reg scheduling
    int reg_relief_accepted = 0;            // delta_ops == 0 moves lowering peak or peak_steps
    int init_compact_peak_drop = 0;         // peak drop from initial reg_sched::compact_program
    double wall_sec = 0.0;
};

struct SolveOutput {
    std::vector<Instruction> best_program;
    PuzzleTelemetry stats;
};

// Solve one puzzle starting from a verified warm head program.
SolveOutput solve_puzzle_warm(
    const Puzzle& puzzle,
    const std::vector<Instruction>& init_program,
    GpuHcubEngine& gpu,
    const SolverConfig& cfg);

}  // namespace hcub_slp
