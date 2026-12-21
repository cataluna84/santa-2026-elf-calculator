#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include "gpu_oracle.cuh"
#include "verifier.hpp"

namespace gpu_synth_v2 {

struct SynthConfig {
    double seconds_per_puzzle = 30.0;
    int bloom_mb = 2048;
    int max_d2 = kMaxD2Default;
    int min_bank = 0;   // 0 = auto
    int max_bank = 0;   // 0 = auto
    int gpu_id = 0;
    uint64_t seed = 42ULL;
    bool enable_p3a = true;
    bool enable_p3b = true;
    bool enable_p3c = true;
    bool enable_bilin_peel = true;
    bool verbose = false;
    int top_k = 1;
};

struct PuzzleResult {
    std::string id;
    bool valid = false;
    int length = 0;
    int peak_live_regs = 0;
    int n_targets = 0;
    int target_bits = 0;
    int best_bank_size = 0;
    int best_used_bank_ops = 0;
    int best_sharing_saved = 0;
    int best_fallback_targets = 0;
    int best_t2t_bilin_targets = 0;
    int best_bank_family = 0;
    int banks_evaluated = 0;
    int rollouts_completed = 0;
    double elapsed_sec = 0.0;
    double banks_per_sec = 0.0;
    double avg_gpu_ms = 0.0;
    double avg_clear_ms = 0.0;
    double avg_build_ms = 0.0;
    double avg_probe_ms = 0.0;
    double avg_resolve_ms = 0.0;
    uint32_t last_n_d1 = 0;
    uint32_t last_n_d2 = 0;
    uint32_t last_n_div_d2 = 0;
    uint64_t total_fp_rejected = 0;
    uint64_t total_bilin_raw_hits = 0;
    std::array<int, kNumProbeSources> best_src_counts{};
    std::vector<santa2026::Instruction> program;
    std::vector<std::vector<santa2026::Instruction>> elite_programs;
    std::vector<int> elite_lengths;
    std::vector<int> elite_peaks;
};

class SynthEngine {
public:
    explicit SynthEngine(const SynthConfig& cfg);
    PuzzleResult solve_puzzle(const santa2026::Puzzle& puzzle);

    int bloom_mb() const { return oracle_.bloom_mb(); }
    const std::string& device_name() const { return oracle_.device_name(); }

private:
    SynthConfig cfg_;
    GpuOracle oracle_;
};

}  // namespace gpu_synth_v2
