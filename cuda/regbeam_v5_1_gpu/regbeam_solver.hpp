#pragma once

// Clean-room RegBeam-v4 GPU Cold Beam Solver + Cheap-Core Rematerializer +
// 2-Phase Batched Target Epochs + GPU Warm Compressor
// for cuda/regbeam_v5_1_gpu (Santa 2026 - The Elf Calculator).

#include <cstdint>
#include <map>
#include <string>
#include <vector>

#include "common.hpp"
#include "gpu_engine.cuh"
#include "live_reg_machine.hpp"
#include "verifier.hpp"

namespace regbeam_v5_1 {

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

struct RematReport {
    bool ok = false;
    int peak_before = 0;
    int peak_after = 0;
    int remat_ops_added = 0;
    int unit_remats = 0;
    int depth1_remats = 0;
    int depth2_remats = 0;
    int fallback_remats = 0;
};

struct ColdBeamConfig {
    double cold_time_sec = 180.0;
    double warm_time_sec = 60.0;
    int beam_states = 6;            // W parallel rollout states
    int branch_per_state = 3;       // B distinct branches expanded per state
    int reg_cap = 45;               // Emergency LiveRegMachine backstop cap
    int probe_targets = 7;          // Targets probed by backward peel beam per state expansion
    int beam_width = 32768;         // GPU backward peel beam width W
    int expand_width = 16384;       // GPU backward peel expand width W_exp
    int stream_range_radius = 128;  // Range radius for batched D2*K +- D3
    double alpha_shared = 0.45;     // Multi-target marginal affinity weight
    int warm_max_rounds = 4;        // Arm 2a GPU warm rounds after cold beam
    int soft_peak_cap = 62;         // v4: Allow partial Full-K peak up to 62, compacted via cheap-core remat!
    int max_remat_ops = 16;         // v4: Max cheap-core remat ops during compaction to <= 48
    bool enable_two_phase_epochs = true;
    bool enable_large_div_d10 = true;
    bool enable_qr_mitm = true;     // v5: Quotient-Remainder Product MITM T = u * q +- r
    uint64_t seed = 300001ULL;
};

struct ModuleAttribution {
    int wins = 0;
    int ops_saved = 0;
};

struct ColdSolveReport {
    std::string puzzle_id;
    bool valid = false;

    // Arm 1: Pure Cold Beam Raw (guaranteed <= 48 regs, 0 reg_sched failures!)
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

    // v4 Telemetry: Winning Pass, Remat, 2-Phase Epochs, LiveRegMachine fallback, LargeDiv d>10
    std::string winning_pass_kind = "none";
    bool lrm_fallback_used = false;
    int remat_attempts = 0;
    int remat_successes = 0;
    int remat_ops_used_best = 0;
    int remat_peak_before_best = 0;
    int remat_peak_after_best = 0;
    int epoch2_rollouts_valid = 0;
    int epoch2_best_ops = 0;
    int fullk_best_ops = 0;
    int arm1_total_divs = 0;
    int arm1_large_divs_d10 = 0;
    int arm1_target_large_divs_d10 = 0;

    EvictionTelemetry eviction{};
    std::vector<santa2026::Instruction> arm1_program;

    // Arm 2a: Post-Cold GPU Warm D2/Pair-Ripout + LargeDiv d>10 Compression
    int arm2a_ops = 0;
    int arm2a_peak = 0;
    int arm2a_total_divs = 0;
    int arm2a_large_divs_d10 = 0;
    int arm2a_target_large_divs_d10 = 0;
    int warm_rounds_completed = 0;
    int warm_strict_found = 0;
    int warm_strict_rejected = 0;
    double arm2a_elapsed_sec = 0.0;
    std::map<std::string, ModuleAttribution> warm_attribution;
    std::vector<santa2026::Instruction> arm2a_program;

    // v5 QR-Product-MITM selection telemetry
    int cold_qr_selected_wins = 0;
    int warm_qr_selected_wins = 0;
    uint64_t qr_selected_by_cost[10]{};
    uint64_t qr_selected_by_tier[27]{};

    // v5.1 Sliding-Window Monolithic Full-K telemetry
    int tail_live_invocations = 0;
    int tail_live_pushes_le48 = 0;
    int tail_live_pushes_le50 = 0;
    int quota_feasible_preserved = 0;

    EngineStats engine_stats{};
    std::string error;
};

struct DagBeamState {
    SsaDag dag;
    std::vector<uint64_t> K;
    std::vector<uint64_t> T_rem;
    std::vector<int> topo_order;
    int peak_live = 0;
    int ops = 0;
    double est_rem = 0.0;
    int joint_steps = 0;
    int batch_d2d3_steps = 0;
    int qsplit_steps = 0;
    int qr_steps = 0;
    uint64_t qr_by_cost[10]{};
    uint64_t qr_by_tier[27]{};
};

// v5.1 Upgrade A/B/C public helpers (also directly unit-tested)
double progressive_liveness_weight(int peak_live);

std::vector<DagBeamState> prune_beam_layer_with_quota(
    std::vector<DagBeamState>& layer,
    int W_eff,
    int R,
    double soft_pk,
    int normal_peak_gate,
    int* out_feasible_preserved = nullptr);

std::vector<uint64_t> extract_tail_live_K(
    const santa2026::Puzzle& puzzle,
    const SsaDag& dag,
    const std::vector<int>& topo_order,
    int max_k = 38);

// SSA lifting, DCE, and scheduling APIs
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

// v4 Upgrade 2A: Selective Cheap-Core Rematerialization (peak 49..66 -> <= 48)
bool remat_compact_dag_to_48(
    const santa2026::Puzzle& puzzle,
    const SsaDag& dag,
    uint64_t seed,
    int max_remat_ops,
    std::vector<santa2026::Instruction>& out_prog,
    santa2026::VerifyResult& out_vr,
    RematReport& out_remat);

// v4 Upgrade 2B: 2-Phase Batched Target Epochs (Phase 1 -> Pin Trunk -> Phase 2 -> Remap Concat)
bool run_two_phase_epoch_cold(
    const santa2026::Puzzle& puzzle,
    GpuRegBeamEngine& engine,
    const ColdBeamConfig& cfg,
    bool interleaved_split,
    double time_budget_sec,
    uint64_t seed,
    std::vector<santa2026::Instruction>& out_prog,
    santa2026::VerifyResult& out_vr,
    int& out_pre_dce_ops,
    int& out_pinned_trunk,
    int* out_qr_steps = nullptr,
    uint64_t* out_qr_by_cost = nullptr,
    uint64_t* out_qr_by_tier = nullptr);

// Main Entry Point: Arm 1 (RegBeam-v4 Cold) + optional Arm 2a (GPU Warm)
ColdSolveReport solve_cold_regbeam(
    const santa2026::Puzzle& puzzle,
    GpuRegBeamEngine& engine,
    const ColdBeamConfig& cfg,
    bool run_gpu_warm = true);

// Standalone GPU Warm D2/Pair-Ripout + LargeDiv d>10 + QR-Product-MITM pass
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
    std::map<std::string, ModuleAttribution>& out_attr,
    bool enable_qr_mitm = true,
    int* out_qr_wins = nullptr,
    uint64_t* out_qr_by_cost = nullptr,
    uint64_t* out_qr_by_tier = nullptr);

}  // namespace regbeam_v5_1
