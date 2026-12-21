#pragma once

// Clean-room SSA DAG representation, target-cone analysis, 1-target & 2-target splice,
// reg_sched 48-register scheduling, Warm iterative fixed-point solver, and Cold-Start probe.

#include <cstdint>
#include <map>
#include <string>
#include <vector>

#include "common.hpp"
#include "gpu_engine.cuh"
#include "verifier.hpp"

namespace beam_mitm {

struct SsaNode {
    Op op = OP_ADD;
    int pred_a = -1;  // -1 for starting value
    int pred_b = -1;
    uint64_t val = 0;
    bool is_start = false;
};

struct SsaDag {
    int n_starts = 0;
    std::vector<SsaNode> nodes;  // 0..n_starts-1 are starts, n_starts.. are ops
};

struct SolverConfig {
    double time_budget_sec = 120.0;
    int beam_width = 65536;
    int expand_width = 32768;
    int stream_range_radius = 64;
    int max_pair_attempts = 40;
    int max_rounds = 12;
    bool enable_module2 = true;
    bool enable_module3 = true;
    bool enable_pair_ripout = true;
    bool enable_peak_decompression = true;
    uint64_t seed = 20260023ULL;
};

struct ModuleAttribution {
    int wins = 0;
    int ops_saved = 0;
};

struct SolveReport {
    std::string puzzle_id;
    std::string mode;  // "warm" or "cold"
    bool valid = false;
    int init_ops = 0;
    int cold_raw_ops = 0;
    int cold_raw_peak = 0;
    int final_ops = 0;
    int init_peak = 0;
    int final_peak = 0;
    int rounds_completed = 0;
    int peak_decompress_wins = 0;
    int strict_cands_found = 0;
    int strict_sched_rejected = 0;
    double elapsed_sec = 0.0;
    EngineStats engine_stats{};
    std::map<std::string, ModuleAttribution> attribution;
    std::vector<santa2026::Instruction> best_program;
    std::string error;
};

// SSA lifting, DCE, and reg_sched wrapper
bool lift_program_to_dag(
    const santa2026::Puzzle& puzzle,
    const std::vector<santa2026::Instruction>& prog,
    SsaDag& out_dag);

SsaDag run_dce(const santa2026::Puzzle& puzzle, const SsaDag& dag);

bool schedule_and_verify_dag(
    const santa2026::Puzzle& puzzle,
    const SsaDag& dag,
    uint64_t seed,
    bool thorough_fallback,
    int max_recomp_fallback,
    std::vector<santa2026::Instruction>& out_prog,
    santa2026::VerifyResult& out_vr);

// Warm iterative fixed-point + 2-target pair rip-out solver
SolveReport solve_warm(
    const santa2026::Puzzle& puzzle,
    const std::vector<santa2026::Instruction>& init_prog,
    GpuBeamMitmEngine& engine,
    const SolverConfig& cfg);

// Clean-slate growing-DAG Cold probe (D3 Bloom while |K|<=56, then D2 Bloom) + Warm pass
SolveReport solve_cold(
    const santa2026::Puzzle& puzzle,
    GpuBeamMitmEngine& engine,
    const SolverConfig& cfg);

}  // namespace beam_mitm
