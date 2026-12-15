#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "rolling_oracle.cuh"
#include "verifier.hpp"

namespace rolling_synth_v4 {

struct EngineConfig {
    double seconds_per_puzzle = 60.0;
    int bloom_mb = 6144;
    int max_d2 = kMaxD2Default;
    int gpu_id = 0;
    uint64_t seed = 42;
    bool enable_d3_chain = true;
    bool enable_p5_peel = true;
    bool enable_delta = true;
    bool enable_compact = true;
    bool enable_stream_d3 = true;
    bool enable_stream_d4 = true;
    double stream_d3_cap_ms = 900.0;
    double stream_d4_cap_ms = 1100.0;
    double warm_fraction = 0.45;  // Time fraction for warm-prefix rollouts when init_prog is provided
    bool verbose = false;
};

struct PuzzleResult {
    std::string id;
    bool valid = false;
    int length = 0;
    int n_targets = 0;
    int target_bits = 0;
    int sum_target_bits = 0;
    double bits_per_op = 0.0;
    int peak_live_regs = 0;
    int best_p_cap = 0;
    int best_profile = 0;
    int best_boot_style = 0;
    int best_fallback_targets = 0;
    bool best_from_warm = false;
    int best_warm_prefix_len = 0;
    int init_length = 0;

    // Separate pure-cold and warm-prefix bests (apples-to-apples reporting)
    bool cold_valid = false;
    int cold_length = 0;
    int cold_peak_live_regs = 0;
    int cold_fallback_targets = 0;
    int cold_rollouts_completed = 0;
    std::array<int, kNumProbeSources> cold_src_counts{};
    std::vector<santa2026::Instruction> cold_program;

    bool warm_valid = false;
    int warm_length = 0;
    int warm_peak_live_regs = 0;
    int warm_fallback_targets = 0;
    int warm_rollouts_completed = 0;
    int warm_checkpoints_tried = 0;
    std::array<int, kNumProbeSources> warm_src_counts{};
    std::vector<santa2026::Instruction> warm_program;

    int rollouts_completed = 0;
    int rollouts_aborted = 0;
    int total_gpu_steps = 0;
    double avg_step_ms = 0.0;
    double avg_clear_ms = 0.0;
    double avg_build_ms = 0.0;
    double avg_probe_ms = 0.0;
    double avg_stream_d3_ms = 0.0;
    double avg_stream_d4_ms = 0.0;
    double avg_resolve_ms = 0.0;
    uint32_t peak_n_d1 = 0;
    uint32_t peak_n_d2 = 0;
    uint32_t peak_n_d3_buf = 0;
    uint64_t total_fp_rejected = 0;
    uint64_t total_stream_d3_valid = 0;
    uint64_t total_stream_d3_fp = 0;
    uint64_t total_stream_d4_valid = 0;
    uint64_t total_stream_d4_fp = 0;
    std::array<int, kNumProbeSources> best_src_counts{};
    double elapsed_sec = 0.0;
    std::vector<santa2026::Instruction> program;
};

class RollingSynthEngine {
public:
    explicit RollingSynthEngine(const EngineConfig& cfg);
    ~RollingSynthEngine();

    PuzzleResult solve_puzzle(
        const santa2026::Puzzle& puzzle,
        const std::vector<santa2026::Instruction>* init_prog = nullptr);

    int bloom_mb() const;
    const std::string& device_name() const;

private:
    EngineConfig cfg_;
    std::unique_ptr<RollingGpuOracle> oracle_;
};

}  // namespace rolling_synth_v4
