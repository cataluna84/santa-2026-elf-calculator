#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "bilinear_oracle.cuh"
#include "verifier.hpp"

namespace bilinear_mitm {

struct SolverOptions {
    double seconds_per_puzzle = 45.0;
    uint64_t seed = 42;
    int cold_restarts = 3;
    bool enable_warm_start = true;
    bool enable_cold_start = true;
    bool enable_joint_2target = true;
    bool enable_pass_c2 = true;
    bool enable_backbone_pass = true;
    bool enable_pass_e1 = true;
    bool enable_pass_e2 = true;
    bool enable_peak_decomp = true;
    bool enable_lateral_walk = true;
    bool enable_remat_rescue = true;
    int max_lateral_without_best = 10;

    // v4 Windowed D3 defaults OFF in v5 (starts from BM v4-Lean base)
    bool enable_windowed_d3 = false;
    int d3_window_cap = 56;

    // v4 Soft-Reg-Cap (<= 54) stays ON in v5
    bool enable_soft_reg_cap = true;
    int soft_reg_cap = 54;
    int soft_beam_width = 12;

    // v5 Upgrade 3: Full-DAG GPU Pass C3 (cub::DeviceRadixSort multi-target backward hub collision)
    bool enable_pass_c3 = true;
    int c3_max_targets = 24;
    int c3_samples_per_target = 1572864;  // 1.5M streamed D2 probes per target

    bool verbose = false;
};

// BM v4-Lean preset: disable Windowed D3 and K8/K9/K10 while keeping proven K0..K7 + Soft-Reg-Cap ON.
inline void apply_lean_mode(OracleConfig& ocfg, SolverOptions& sopts) {
    sopts.enable_windowed_d3 = false;
    ocfg.enable_kernel8 = false;
    ocfg.enable_kernel9 = false;
    ocfg.enable_kernel10 = false;
}

struct PuzzleReport {
    std::string id;
    int n_targets = 0;
    int max_target_bits = 0;
    double ceiling_ratio = 0.0;

    int init_len = 0;
    int init_peak_regs = 0;
    int warm_best_len = 0;
    int cold_best_len = 0;
    int final_len = 0;
    int final_peak_regs = 0;
    bool verified_ok = false;
    std::string winning_mode = "init";

    double elapsed_sec = 0.0;
    int gpu_bank_builds = 0;
    int gpu_target_queries = 0;
    double total_build_ms = 0.0;
    double total_query_ms = 0.0;
    double total_k0_ms = 0.0;
    double total_k1_ms = 0.0;
    double total_k2_ms = 0.0;
    double total_k3_ms = 0.0;
    double total_k4_ms = 0.0;
    double total_k5_ms = 0.0;
    double total_ediv_k5_ms = 0.0;
    double total_k6_ms = 0.0;
    double total_k7_ms = 0.0;
    double total_k8_ms = 0.0;
    double total_k9_ms = 0.0;
    double total_k10_ms = 0.0;
    double total_c3_ms = 0.0;
    double total_cpu_verify_ms = 0.0;
    uint64_t total_d3_bloom_cands = 0;
    uint64_t total_d3_false_pos = 0;
    uint64_t total_verified_hits = 0;
    uint64_t total_pollard_factors = 0;
    uint64_t total_pollard_pairs = 0;
    uint64_t total_k9_peels_found = 0;
    uint64_t total_k10_div_goals = 0;

    int d3_bank_builds = 0;
    int d2_bank_builds = 0;

    int warm_strict_wins = 0;
    int warm_lateral_moves = 0;
    int warm_joint_wins = 0;
    int warm_pass_c2_wins = 0;
    int warm_e1_wins = 0;
    int warm_e1_d3_wins = 0;
    int warm_e2_wins = 0;
    int warm_e2_d3_wins = 0;
    int warm_e1_queries = 0;
    int warm_e2_queries = 0;
    int warm_peak_decomps = 0;
    int warm_remat_rescues = 0;
    int cold_restarts_run = 0;
    int cold_targets_via_rem_mitm = 0;
    int cold_targets_via_horner = 0;

    // Breakdown of accepted wins / solved targets by kernel, residual source, and net ops
    int wins_by_kernel[kNumKernels] = {0};
    int ops_saved_by_kernel[kNumKernels] = {0};
    int hits_by_kernel[kNumKernels] = {0};
    int wins_by_rsrc[kNumReportedRsrc] = {0};  // 0=exact, 1=le2, 2=D3_tree, 3=D3_chain, 4=D2_bloom
    int wins_by_ops[16] = {0};
    int shared_d1_wins = 0;

    // v4 Per-Upgrade Attribution Counters
    int windowed_d3_builds = 0;
    int windowed_d3_wins = 0;
    int windowed_d3_ops_saved = 0;
    int windowed_d3_wins_by_kind[kNumWindowKinds] = {0};
    int d3_bloom_wins = 0;
    int d3_bloom_ops_saved = 0;

    int exact_div_scale_wins = 0;
    int exact_div_scale_ops_saved = 0;

    int soft_reg_cap_attempts = 0;
    int soft_reg_cap_wins = 0;
    int soft_reg_cap_ops_saved = 0;
    int soft_reg_cap_topo_wins = 0;
    int soft_reg_cap_remat_wins = 0;
    int soft_reg_cap_regsched_wins = 0;
    int soft_reg_cap_decomps = 0;

    // v5 Per-Upgrade Attribution Counters
    uint64_t k5_stream_hits = 0;
    int k5_stream_wins = 0;
    int k5_stream_ops_saved = 0;

    uint64_t ediv_k5_goals = 0;
    uint64_t ediv_k5_hits = 0;
    int ediv_k5_wins = 0;
    int ediv_k5_ops_saved = 0;

    int c3_runs = 0;
    uint64_t c3_tuples_collected = 0;
    uint64_t c3_collided_hubs_2t = 0;
    uint64_t c3_collided_hubs_3t = 0;
    int c3_splices_attempted = 0;
    int c3_wins = 0;
    int c3_ops_saved = 0;

    std::vector<santa2026::Instruction> best_program;
};

PuzzleReport solve_puzzle_bilinear_mitm(
    const santa2026::Puzzle& puzzle,
    const std::vector<santa2026::Instruction>& warm_start_prog,
    GpuBilinearOracle& oracle,
    const SolverOptions& opts);

bool run_cold_start_restart(
    const santa2026::Puzzle& puzzle,
    GpuBilinearOracle& oracle,
    int restart_idx,
    uint64_t seed,
    double time_limit_sec,
    PuzzleReport& stats_out,
    std::vector<santa2026::Instruction>& out_prog);

}  // namespace bilinear_mitm
