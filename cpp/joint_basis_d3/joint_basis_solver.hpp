#pragma once

// Clean-room JointBasis-QR-v2 Solver Header:
//   - Upgrade 1: Puzzle-level cached ExactD3Table with O(1) is_ripped provenance validation
//   - Upgrade 2: Fast sqrt(T)-scale exact QR-MITM + Overshoot-QR-MITM + 2-stage residual QR closer
//   - Upgrade 3: 100% sqrt(T)-band MultiQR + Overshoot-MultiQR + surgical 2-6 target LNS neighborhoods
//   - Mode 1 (MacroLns): SingleHubCluster, MultiQRPairRip, WorstConePair, DecilePrefixRip + 48-Reg Packing
//   - Mode 2 (ColdBasis): Pure cold joint multi-target basis synthesis from starting_values

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "exact_d3_table.hpp"
#include "reg_packer.hpp"
#include "rev_frontier.hpp"
#include "verifier.hpp"

namespace joint_basis_d3 {

enum class SolveMode : uint8_t {
    MacroLns = 0,
    ColdBasis = 1
};

enum class MacroNeighborhood : uint8_t {
    DecilePrefixRip = 0,
    SingleHubCluster = 1,
    MultiHubCluster = 1,  // alias preserved for unit-test compatibility
    WorstConePair = 2,
    WorstConeBatch = 2,   // alias preserved for unit-test compatibility
    MultiQRPairRip = 3
};

// Fixed 128-bit target reachability mask (zero heap allocations, covers up to 128 targets).
struct TargetBits {
    uint64_t lo = 0ULL;
    uint64_t hi = 0ULL;

    inline void set(int idx) noexcept {
        if (idx < 0 || idx >= 128) return;
        if (idx < 64) lo |= (uint64_t{1} << idx);
        else hi |= (uint64_t{1} << (idx - 64));
    }

    inline bool test(int idx) const noexcept {
        if (idx < 0 || idx >= 128) return false;
        if (idx < 64) return (lo & (uint64_t{1} << idx)) != 0ULL;
        return (hi & (uint64_t{1} << (idx - 64))) != 0ULL;
    }

    inline bool empty() const noexcept { return (lo | hi) == 0ULL; }

    inline int count() const noexcept {
        return std::popcount(lo) + std::popcount(hi);
    }

    inline TargetBits operator|(const TargetBits& o) const noexcept {
        return TargetBits{lo | o.lo, hi | o.hi};
    }

    inline TargetBits& operator|=(const TargetBits& o) noexcept {
        lo |= o.lo;
        hi |= o.hi;
        return *this;
    }

    inline TargetBits operator&(const TargetBits& o) const noexcept {
        return TargetBits{lo & o.lo, hi & o.hi};
    }

    inline bool is_subset_of(const TargetBits& sup) const noexcept {
        return (lo & ~sup.lo) == 0ULL && (hi & ~sup.hi) == 0ULL;
    }

    inline bool operator==(const TargetBits& o) const noexcept {
        return lo == o.lo && hi == o.hi;
    }
};

struct DagAnatomy {
    std::vector<uint64_t> unique_targets;
    std::vector<TargetBits> reach;
    std::vector<int> out_deg;
    std::vector<int> decile;      // 0..9 for op nodes, -1 for starts
    std::vector<int> excl_ops;    // exclusive ops per target
    std::array<int, 10> ops_per_decile{};
    int total_ops = 0;
};

struct SolverConfig {
    SolveMode mode = SolveMode::MacroLns;
    double time_budget_sec = 60.0;
    int threads = 0;              // 0 => omp_get_max_threads()
    std::string ram_gb_spec = "auto";
    uint64_t explicit_ram_bytes = 0ULL;  // non-zero overrides ram_gb_spec (useful for tests)
    int beam_width = 4;
    int max_remat_ops = 48;
    int d3_pool_cap = 0;          // 0 => auto-scale by RAM budget (40..84)
    uint64_t seed = 430016ULL;
    bool verbose = false;
};

struct NeighborhoodStats {
    int attempts = 0;
    int accepts = 0;
    int ops_saved = 0;
    int peak_drops = 0;
};

struct MoveStats {
    int d3_builds = 0;
    uint64_t cached_d3_entries = 0ULL;
    double cached_d3_build_sec = 0.0;
    uint64_t d3_max_entries = 0ULL;
    uint64_t d3_table_bytes = 0ULL;
    int d3_direct_hits = 0;
    int rev_multi_bridge_hits = 0;
    int overshoot_div_hits = 0;
    int overshoot_div_ops_saved = 0;
    int multi_qr_single_hits = 0;
    int multi_qr_pair_hits = 0;
    int overshoot_multi_qr_hits = 0;
    int qr_closer_calls = 0;
    int qr_closer_total_ops = 0;
    int qr_closer_overshoot_hits = 0;
    int lns_attempts = 0;
    int candidates_reaching_packer = 0;
    int lns_accepts = 0;
    int lns_ops_saved = 0;
    int lns_peak_drops = 0;
    int packer_remat_used = 0;
    int packer_c1_saved = 0;
    NeighborhoodStats decile_prefix{};
    NeighborhoodStats multi_hub{};       // SingleHubCluster
    NeighborhoodStats multi_qr_pair{};   // MultiQRPairRip
    NeighborhoodStats worst_cone{};      // WorstConePair
};

struct SolverResult {
    bool ok = false;
    std::vector<santa2026::Instruction> program;
    santa2026::VerifyResult vr{};
    int init_ops = 0;
    int init_peak = 0;
    int best_ops = 0;
    int best_peak = 0;
    double elapsed_sec = 0.0;
    uint64_t ram_budget_bytes = 0ULL;
    MoveStats stats{};
    std::string error;
};

struct QrCloseResult {
    bool ok = false;
    int ops_added = 0;
    bool used_overshoot = false;
    int stages_used = 0;  // 0 = direct/D3, 1 = 1-stage QR-MITM, 2 = 2-stage residual QR, 3 = fallback
};

// Analyze DAG target reachability, chronological deciles, out-degree, and exclusive cones.
DagAnatomy analyze_dag(const santa2026::Puzzle& puzzle, const SsaDag& dag);

// Rip out all non-start nodes whose target reach is a subset of rip_targets_mask.
// Guarantees a valid, self-contained surviving DAG computing all targets outside rip_targets_mask.
SsaDag rip_target_subset_dag(
    const SsaDag& dag,
    const DagAnatomy& anat,
    const TargetBits& rip_targets_mask,
    int& out_ripped_ops);

// Select a surgical 2..6 target neighborhood subset S for Macro-LNS.
bool select_macro_rip_targets(
    const SsaDag& dag,
    const DagAnatomy& anat,
    MacroNeighborhood neigh,
    uint64_t seed,
    TargetBits& out_mask,
    std::vector<uint64_t>& out_targets);

// Upgrade 2: Fast sqrt(T)-scale exact QR-MITM + Overshoot-QR-MITM + 2-stage residual QR closer.
// Synthesizes T from sorted_k_avail U cached_d3 (filtered O(1) by pool_ripped), appending verified
// StepOps to out_steps and inserting newly computed values into sorted_k_avail.
// Early-aborts if T cannot be synthesized within budget_ops (unless budget_ops >= 96).
QrCloseResult close_target_qr_d3(
    uint64_t T,
    uint64_t value_limit,
    std::vector<uint64_t>& sorted_k_avail,
    const ExactD3Table& cached_d3,
    const std::vector<uint8_t>& pool_ripped,
    int budget_ops,
    std::vector<StepOp>& out_steps,
    int max_d2_divisors = 60000);

// Jointly synthesize unsatisfied target set S from anchor pool K_base (ColdBasis & standalone API).
bool synthesize_targets_jointly(
    const santa2026::Puzzle& puzzle,
    const std::vector<uint64_t>& k_base,
    const std::vector<uint64_t>& targets_to_build,
    uint64_t ram_budget_bytes,
    int d3_pool_cap,
    int beam_width,
    int threads,
    double time_limit_sec,
    uint64_t seed,
    std::vector<StepOp>& out_steps,
    MoveStats& io_stats);

// Splice newly synthesized StepOps onto a surviving DAG and apply CSE + DCE.
bool splice_steps_onto_dag(
    const santa2026::Puzzle& puzzle,
    const SsaDag& base_dag,
    const std::vector<StepOp>& steps,
    SsaDag& out_dag);

class JointBasisSolver {
public:
    explicit JointBasisSolver(const SolverConfig& cfg = SolverConfig{});

    // Solve puzzle in MacroLns mode (starting from init_prog) or ColdBasis mode.
    SolverResult solve(
        const santa2026::Puzzle& puzzle,
        const std::vector<santa2026::Instruction>& init_prog = {});

    // Run a single targeted Macro-LNS step on a specified neighborhood (exposed for unit tests).
    bool run_single_macro_step(
        const santa2026::Puzzle& puzzle,
        MacroNeighborhood neigh,
        double step_time_sec,
        uint64_t step_seed,
        std::vector<santa2026::Instruction>& io_best_prog,
        santa2026::VerifyResult& io_best_vr,
        SsaDag& io_best_dag,
        MoveStats& io_stats);

private:
    struct CachedMultiQRSeed {
        std::vector<uint64_t> target_vals;
        std::vector<StepOp> steps;
        int net_ops = 0;
        bool uses_overshoot = false;
    };

    void rebuild_puzzle_cache(
        const santa2026::Puzzle& puzzle,
        const SsaDag& best_dag,
        const DagAnatomy& anat,
        ExactD3Table& cached_d3,
        std::vector<CachedMultiQRSeed>& cached_qr_seeds,
        MoveStats& io_stats);

    bool run_cached_macro_step(
        const santa2026::Puzzle& puzzle,
        MacroNeighborhood neigh,
        double step_time_sec,
        uint64_t step_seed,
        const ExactD3Table& cached_d3,
        const std::vector<CachedMultiQRSeed>& cached_qr_seeds,
        std::vector<santa2026::Instruction>& io_best_prog,
        santa2026::VerifyResult& io_best_vr,
        SsaDag& io_best_dag,
        MoveStats& io_stats);

    SolverConfig cfg_;
    uint64_t ram_budget_bytes_ = 0ULL;
    int resolved_threads_ = 1;
    int resolved_d3_pool_cap_ = 68;
};

}  // namespace joint_basis_d3
