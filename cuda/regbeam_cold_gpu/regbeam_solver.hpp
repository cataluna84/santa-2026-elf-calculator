#pragma once

// Clean-room Register-Live Multi-Target GPU Cold Beam Solver + GPU Warm Compressor
// for cuda/regbeam_cold_gpu (Santa 2026 - The Elf Calculator).

#include <cstdint>
#include <map>
#include <string>
#include <vector>

#include "common.hpp"
#include "gpu_engine.cuh"
#include "live_reg_machine.hpp"
#include "verifier.hpp"

namespace regbeam_cold {

struct SsaNode {
    Op op = OP_ADD;
    int pred_a = -1;
    int pred_b = -1;
    uint64_t val = 0;
    bool is_start = false;
};

struct SsaDag {
    int n_starts = 0;
    std::vector<SsaNode> nodes;
};

struct ColdBeamConfig {
    double cold_time_sec = 140.0;
    double warm_time_sec = 60.0;
    int beam_states = 8;           // W = 6..12 parallel rollout states
    int branch_per_state = 3;      // B distinct branches expanded per state
    int reg_cap = 45;              // Hard live-register cap |R| <= 46 (leaving 2..4 scratch)
    int probe_targets = 7;         // Targets probed by backward peel beam per state expansion
    int beam_width = 32768;        // GPU backward peel beam width W
    int expand_width = 16384;      // GPU backward peel expand width W_exp
    int stream_range_radius = 128; // Range radius for batched D2*K +- D3
    double alpha_shared = 0.45;    // Multi-target marginal affinity weight
    int warm_max_rounds = 3;       // Arm 2a GPU warm rounds after cold beam
    uint64_t seed = 290001ULL;
};

struct ModuleAttribution {
    int wins = 0;
    int ops_saved = 0;
};

struct ColdSolveReport {
    std::string puzzle_id;
    bool valid = false;

    // Arm 1: Pure Cold Beam Raw (guaranteed <= 48 regs by construction, 0 reg_sched failures!)
    int arm1_ops = 0;
    int arm1_peak = 0;
    int arm1_pre_dce_ops = 0;
    double arm1_elapsed_sec = 0.0;
    int cold_passes_completed = 0;
    int cold_rollouts_evaluated = 0;
    int joint_pair_steps_used = 0;
    int batch_d2d3_steps_used = 0;
    int qsplit_fallbacks_used = 0;
    int reg_sched_failures = 0;
    EvictionTelemetry eviction{};
    std::vector<santa2026::Instruction> arm1_program;

    // Arm 2a: Post-Cold GPU Warm D2/Pair-Ripout Compression
    int arm2a_ops = 0;
    int arm2a_peak = 0;
    int warm_rounds_completed = 0;
    int warm_strict_found = 0;
    int warm_strict_rejected = 0;
    double arm2a_elapsed_sec = 0.0;
    std::map<std::string, ModuleAttribution> warm_attribution;
    std::vector<santa2026::Instruction> arm2a_program;

    EngineStats engine_stats{};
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

// Main Entry Point: Arm 1 (Register-Live Multi-Target GPU Cold Beam) + optional Arm 2a (GPU Warm)
ColdSolveReport solve_cold_regbeam(
    const santa2026::Puzzle& puzzle,
    GpuRegBeamEngine& engine,
    const ColdBeamConfig& cfg,
    bool run_gpu_warm = true);

// Standalone GPU Warm D2/Pair-Ripout pass (used for Arm 2a and unit tests)
void run_gpu_warm_polish(
    const santa2026::Puzzle& puzzle,
    const std::vector<santa2026::Instruction>& init_prog,
    GpuRegBeamEngine& engine,
    double time_budget_sec,
    int max_rounds,
    uint64_t seed,
    std::vector<santa2026::Instruction>& out_prog,
    santa2026::VerifyResult& out_vr,
    int& out_rounds,
    int& out_strict_found,
    int& out_strict_rejected,
    std::map<std::string, ModuleAttribution>& out_attr);

}  // namespace regbeam_cold
