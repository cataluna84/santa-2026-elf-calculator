#pragma once

// Clean-room DensePool-First ("Decile-9-From-Step-40") Cold-Basis Multi-Target Solver.
// Compares:
//   Arm A: Universal multi-scale ladder P_0 (sweep B in {36, 40, 42, 43} x {LogUniform, SqrtConc})
//   Arm B: Target-adapted basis coordinate ascent + shared-hub promotion
//   Arm C: Evolving pool (live target anchors + dynamic growth 36/38 -> 43, 0 extra ops)

#include "exact_c3_table.hpp"
#include "target_synth.hpp"
#include "verifier.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace dense_pool {

struct BasisSpec {
    std::vector<int64_t> vals;       // size B: regs 0..B-1
    std::vector<Instruction> ops;    // size B - n_starts: ops[k] writes reg (n_starts + k)
    int n_starts = 0;

    int size() const noexcept { return static_cast<int>(vals.size()); }
    int preamble_ops() const noexcept { return static_cast<int>(ops.size()); }
};

struct ArmARow {
    int basis_size = 0;
    std::string profile;
    int preamble_ops = 0;
    int unpruned_total_ops = 0;
    int pruned_total_ops = 0;
    int target_ops_sum = 0;
    double mean_target_ops = 0.0;
    int peak_live_regs = 0;
    std::size_t c1_count = 0;
    std::size_t c2_count = 0;
    std::size_t c3_count = 0;
    double elapsed_sec = 0.0;
    SynthTelemetry synth_telem;
};

struct ArmResult {
    std::string arm_name;
    bool valid = false;
    int total_ops = 1000000;
    int preamble_ops = 0;
    int target_ops_sum = 0;
    double mean_target_ops = 0.0;
    int basis_size = 0;
    int peak_live_regs = 0;
    double elapsed_sec = 0.0;
    int full_evals = 0;
    int accepted_swaps = 0;
    SynthTelemetry synth_telem;
    std::vector<Instruction> program;
    BasisSpec best_basis;
};

struct SolveConfig {
    double time_budget_sec = 360.0;
    int threads = 4;
    int table_bits = 27;     // 1 << 27 = 134M slots = 1.5 GiB RAM (use 23..25 for fast tests)
    uint64_t seed = 430181ULL;
    bool verbose = true;
};

struct SolveSummary {
    std::string puzzle_id;
    int n_starts = 0;
    int n_targets = 0;
    int max_target_bits = 0;
    double value_limit_headroom = 0.0;
    double total_elapsed_sec = 0.0;

    std::vector<ArmARow> arm_a_sweep;
    ArmResult arm_a;
    ArmResult arm_b;
    ArmResult arm_c;

    std::string best_arm;
    int best_ops = 1000000;
    int best_peak_live = 0;
    std::vector<Instruction> best_program;
};

// Utility exposed for unit tests
BasisSpec build_universal_basis(const santa2026::Puzzle& pz,
                                int target_B,
                                int profile,  // 0=LogUniform, 1=SqrtConc, 2=TargetBandAware
                                uint64_t seed);

bool replace_leaf_in_basis(BasisSpec& spec,
                           int leaf_idx,
                           char op,
                           int src_a,
                           int src_b,
                           int64_t new_val);

std::vector<int> find_basis_leaves(const BasisSpec& spec);

SolveSummary solve_puzzle_cold(const santa2026::Puzzle& pz, const SolveConfig& cfg);

}  // namespace dense_pool
