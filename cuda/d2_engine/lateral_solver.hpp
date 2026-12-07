#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "gpu_d2_oracle.cuh"
#include "verifier.hpp"

namespace d2_engine {

struct SolverOptions {
    double seconds_per_puzzle = 5.0;
    uint64_t seed = 42;
    bool enable_lateral_walk = true;
    bool enable_cone_destroy = true;
    bool enable_shared_helper_cone = true;
    bool enable_batch_sweep = true;
    bool enable_windowed_k = true;      // v6: liveness-aware K_local & K_tail windowed pools
    bool enable_remat_rescue = true;    // v6: bounded Belady rematerialization + multi-order rescue
    bool enable_shifted_factor = true;  // v6: overlapped GPU shifted Pollard-Rho probe against D2 table
    int max_lateral_without_best = 12;  // restart curr from best after N lateral moves without new best
    int max_sched_recomp = 0;           // 0 = strict 0-recomp default (rescue still allowed when saving >= 2)
    bool verbose = false;
};

struct PuzzleSolveReport {
    std::string id;
    int n_targets = 0;
    int max_target_bits = 0;
    double ceiling_ratio = 0.0;

    int init_len = 0;
    int after_compact_len = 0;
    int final_len = 0;
    int final_peak_regs = 0;
    bool verified_ok = false;

    double elapsed_sec = 0.0;
    int gpu_d2_builds = 0;
    int gpu_target_queries = 0;
    double total_build_ms = 0.0;
    double total_query_ms = 0.0;
    double total_q3_ms = 0.0;
    double total_q4_ms = 0.0;
    double total_q5_ms = 0.0;
    double total_q6a_ms = 0.0;
    double total_q6b_ms = 0.0;
    double total_q6c_ms = 0.0;
    double total_q6d_ms = 0.0;
    double total_qd3_ms = 0.0;
    double total_qnudge_ms = 0.0;
    double total_quot_split_ms = 0.0;
    double total_joint_ms = 0.0;
    double total_rem_mitm_ms = 0.0;
    double total_witness_ms = 0.0;
    double total_cpu_s1_ms = 0.0;
    double total_factor_ms = 0.0;
    double total_quench_ms = 0.0;
    double total_sched_ms = 0.0;
    uint64_t total_d2_inserted = 0;
    uint64_t total_raw_bloom_hits = 0;
    uint64_t total_verified_hits = 0;
    uint64_t total_div_pairs_probed = 0;
    uint64_t reconstruct_failures = 0;

    int accepted_strict_moves = 0;
    int accepted_lateral_moves = 0;
    int accepted_quench_drops = 0;
    int accepted_cone_moves = 0;
    int accepted_joint_moves = 0;
    int accepted_remat_rescues = 0;
    int accepted_windowed_k_wins = 0;
    int accepted_shifted_factor_wins = 0;
    int hits_by_ops[16] = {0};
    int wins_by_ops[16] = {0};
    int hits_by_form[kMaxHitForms] = {0};
    int wins_by_form[kMaxHitForms] = {0};

    std::vector<santa2026::Instruction> best_program;
};

struct RebuildCandidate {
    uint64_t target = 0;
    uint8_t form = 0;
    uint8_t net_ops = 0;
    std::vector<uint64_t> new_vals;
};

// v6 Liveness-windowed K pools computed from exact SSA liveness of base_prog
struct LivenessPools {
    std::vector<uint64_t> K_local;  // values live or low-peak-extension near target's original step
    std::vector<uint64_t> K_tail;   // values live or born past the last high-pressure bottleneck
    int orig_step = -1;
    int last_bottleneck_step = -1;
    int peak_live_kept = 0;
};

// Compute exact SSA liveness-windowed pools K_local(target) and K_tail for register-safe GPU queries.
bool build_liveness_window_pools(
    const santa2026::Puzzle& puzzle,
    const std::vector<santa2026::Instruction>& base_prog,
    const std::vector<uint64_t>& K_sorted,
    uint64_t target_val,
    LivenessPools& out_pools);

// v6 SSA-preserving splice scheduler + bounded Belady rematerialization rescue:
// Preserves existing recomputations in base_prog, tries 5 placements (incl. orig_step & true valleys),
// and if peak > R with saving >= 2 (max_remat > 0), iteratively rematerializes 1-2 op long-lived
// bottleneck values so final program strictly fits in <= R registers with length <= max_final_len.
bool try_splice_schedule_v6(
    const santa2026::Puzzle& puzzle,
    const std::vector<santa2026::Instruction>& base_prog,
    const std::vector<uint64_t>& next_V_sorted,
    uint64_t replaced_target,
    int max_remat,
    int max_final_len,
    std::vector<santa2026::Instruction>& out_prog,
    int& out_peak,
    int& out_remats_used);

// Compute deduplicated sorted S1(K) on CPU (excluding values already in K).
// If max_s1 > 0 and |S1| > max_s1, prioritizes all products, exact quotients, small constants,
// and diverse bit-stratified sums/diffs up to max_s1.
void build_s1_cpu(
    const std::vector<uint64_t>& K_sorted,
    uint64_t value_limit,
    std::vector<S1Entry>& S1_sorted,
    int max_s1 = kMaxS1);

// Reconstruct and strictly __int128-verify a 2-target JointPairHit (Mode 1 or Mode 2 with w_vals).
bool reconstruct_joint_pair_hit(
    const JointPairHit& hit,
    uint64_t X1,
    uint64_t X2,
    const std::vector<uint64_t>& K_sorted,
    const std::vector<S1Entry>& S1_sorted,
    const std::vector<uint64_t>& mode2_w_vals,
    uint64_t value_limit,
    std::vector<uint64_t>& out_new_vals);

// Reconstruct and strictly __int128-verify a VerifiedGpuHit into a deduplicated RebuildCandidate.
bool reconstruct_gpu_hit(
    const VerifiedGpuHit& hit,
    uint64_t X,
    const std::vector<uint64_t>& K_sorted,
    const std::vector<S1Entry>& S1_sorted,
    uint64_t value_limit,
    RebuildCandidate& out);

// Main host-GPU lateral rebuild & quench solver for a single puzzle.
PuzzleSolveReport solve_puzzle_d2_lateral(
    const santa2026::Puzzle& puzzle,
    const std::vector<santa2026::Instruction>& init_program,
    GpuD2Oracle& oracle,
    const SolverOptions& opts);

}  // namespace d2_engine
