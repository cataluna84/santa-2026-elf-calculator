#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "rolling_oracle.cuh"
#include "verifier.hpp"

namespace rolling_synth {

struct EngineConfig {
    double seconds_per_puzzle = 30.0;
    int bloom_mb = 2048;
    int max_d2 = kMaxD2Default;
    int gpu_id = 0;
    uint64_t seed = 42;
    bool enable_d3_chain = true;
    bool enable_p5_peel = true;
    bool enable_delta = true;
    bool enable_compact = true;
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
    int rollouts_completed = 0;
    int rollouts_aborted = 0;
    int total_gpu_steps = 0;
    double avg_step_ms = 0.0;
    double avg_clear_ms = 0.0;
    double avg_build_ms = 0.0;
    double avg_probe_ms = 0.0;
    double avg_resolve_ms = 0.0;
    uint32_t peak_n_d1 = 0;
    uint32_t peak_n_d2 = 0;
    uint64_t total_fp_rejected = 0;
    std::array<int, kNumProbeSources> best_src_counts{};
    double elapsed_sec = 0.0;
    std::vector<santa2026::Instruction> program;
};

class RollingSynthEngine {
public:
    explicit RollingSynthEngine(const EngineConfig& cfg);
    ~RollingSynthEngine();

    PuzzleResult solve_puzzle(const santa2026::Puzzle& puzzle);

    int bloom_mb() const;
    const std::string& device_name() const;

private:
    EngineConfig cfg_;
    std::unique_ptr<RollingGpuOracle> oracle_;
};

}  // namespace rolling_synth
