#pragma once

// Clean-room RegBeam-v4 GPU Cold Beam Solver + Cheap-Core Rematerializer +
// 2-Phase Batched Target Epochs + GPU Warm Compressor
// for cuda/regbeam_v5_gpu (Santa 2026 - The Elf Calculator).

#include <cstdint>
#include <map>
#include <random>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "common.hpp"
#include "gpu_engine.cuh"
#include "live_reg_machine.hpp"
#include "verifier.hpp"

namespace regbeam_v5 {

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
    // v5.2 Stage 4A (any-depth minimal-cone cut splitter) & Stage 4B (physical target-cone re-emitter)
    int stage4a_remats = 0;
    int stage4a_cone_ops = 0;
    int stage4a_max_cone_size = 0;
    bool stage4a_triggered = false;
    bool stage4a_succeeded = false;
    bool stage4b_triggered = false;
    bool stage4b_succeeded = false;
    int stage4b_remat_ops = 0;
    // v5.5 Immediate Post-Stage-4A/4B Phase C1 Clone Re-Merge telemetry
    int remat_ops_pre_c1 = 0;
    int post_s4a_c1_ops_saved = 0;
    std::string remat_stage_won = "none";
};

struct ColdBeamConfig {
    double cold_time_sec = 125.0;
    double warm_time_sec = 155.0;
    int beam_states = 6;            // W parallel rollout states
    int branch_per_state = 3;       // B distinct branches expanded per state
    int reg_cap = 45;               // Emergency LiveRegMachine backstop cap
    int probe_targets = 7;          // Targets probed by backward peel beam per state expansion
    int beam_width = 32768;         // GPU backward peel beam width W
    int expand_width = 16384;       // GPU backward peel expand width W_exp
    int stream_range_radius = 128;  // Range radius for batched D2*K +- D3
    double alpha_shared = 0.45;     // Multi-target marginal affinity weight
    int warm_max_rounds = 12;       // v5.5: 12 C1/C2/C3-first clone-preserving Arm 2a GPU warm rounds
    int soft_peak_cap = 66;         // v5.4: Soft peak ceiling for cold passes
    int max_remat_ops = 70;         // v5.4: Max remat ops for smooth-Phi Stage 4A cone splitter
    bool enable_two_phase_epochs = true;
    bool enable_large_div_d10 = true;
    bool enable_qr_mitm = true;     // v5: Quotient-Remainder Product MITM T = u * q +- r
    bool enable_overshoot_qr = true; // v6.4: Overshoot-QR (q*u +- r <= L) + Small-Divisor Factor-Down
    bool enable_anchor_shift = true; // v6.4: High-Anchor Shifted Bilinear Closer (T +- H)
    uint64_t seed = 310001ULL;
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
    int remat_ops_pre_c1_best = 0;
    int post_s4a_c1_ops_saved_best = 0;
    int post_s4a_c1_total_ops_saved = 0;
    int remat_ops_used_best = 0;
    int remat_peak_before_best = 0;
    int remat_peak_after_best = 0;
    int stage4a_triggers = 0;
    int stage4a_successes = 0;
    int stage4b_triggers = 0;
    int stage4b_successes = 0;
    std::string best_remat_stage = "none";
    int warm_neutral_peak_sheds = 0;
    int c3_peak_sheds = 0;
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
    int clone_merge_wins = 0;
    int clone_merge_ops = 0;
    int clone_resynth_wins = 0;
    int clone_resynth_ops = 0;
    // v5.6 Exact Peak-Safe K_safe(t_ins) Phase A-Safe & Phase B-Safe telemetry
    int phaseA_safe_found = 0;
    int phaseA_safe_accepted = 0;
    int phaseA_safe_ops_saved = 0;
    int phaseB_safe_found = 0;
    int phaseB_safe_accepted = 0;
    int phaseB_safe_ops_saved = 0;
    double arm2a_elapsed_sec = 0.0;
    std::map<std::string, ModuleAttribution> warm_attribution;
    std::vector<santa2026::Instruction> arm2a_program;

    // v5 QR-Product-MITM selection telemetry
    int cold_qr_selected_wins = 0;
    int warm_qr_selected_wins = 0;
    uint64_t qr_selected_by_cost[10]{};
    uint64_t qr_selected_by_tier[27]{};

    EngineStats engine_stats{};
    std::string error;
};

// v5.4 True post-remat effective-cost objective for cold beam state & transition ranking
double compute_effective_beam_cost(
    int ops,
    double est_rem,
    int peak_live,
    int R,
    double peak_excess_lambda,
    double soft_pk);

// SSA lifting, DCE, direct allocation, and scheduling APIs
bool lift_program_to_dag(
    const santa2026::Puzzle& puzzle,
    const std::vector<santa2026::Instruction>& prog,
    SsaDag& out_dag);

SsaDag run_dce(const santa2026::Puzzle& puzzle, const SsaDag& dag);

struct DagLiveness {
    std::vector<int> birth;
    std::vector<int> death;
    std::vector<int> live_at;
    std::unordered_map<uint64_t, std::pair<int, int>> val_span;
    int peak = 0;
};

DagLiveness compute_dag_liveness(const SsaDag& dag);

struct KSafeSet {
    std::vector<uint64_t> values;
    std::unordered_map<uint64_t, int> val_to_node;
    int live_count = 0;
    int safe_gap_count = 0;
};

// v5.6 Exact Peak-Safe K_safe(kept_dag, t_ins, R): nodes already live at t_ins plus earlier
// nodes whose [death, t_ins) gap has max_live <= R - 2 (preferring live, then latest birth < t_ins).
KSafeSet build_k_safe_set(
    const SsaDag& kept_dag,
    const DagLiveness& kept_live,
    int t_ins,
    int R,
    const std::vector<uint8_t>* exclude_nodes = nullptr);

// v5.6 Exact step-anchored chain splice at insert_step (with optional consumer redirection for replace_node_ids).
bool append_chain_at_step(
    const santa2026::Puzzle& puzzle,
    const SsaDag& kept_dag,
    const std::vector<const CandidateChain*>& chains,
    int insert_step,
    const std::unordered_map<uint64_t, int>& safe_val_to_node,
    SsaDag& out_dag,
    const std::vector<int>& replace_node_ids = {});

bool try_allocate_dag_direct(
    const santa2026::Puzzle& puzzle,
    const SsaDag& dag,
    std::vector<santa2026::Instruction>& out_prog,
    santa2026::VerifyResult& out_vr);

bool schedule_and_verify_dag(
    const santa2026::Puzzle& puzzle,
    const SsaDag& dag,
    uint64_t seed,
    bool thorough_fallback,
    int max_recomp_fallback,
    std::vector<santa2026::Instruction>& out_prog,
    santa2026::VerifyResult& out_vr);

// v5.4 Stage 4: Smooth Excess-Pressure Cone Rematerializer (4A) + Hard-Capped (<=+60) 2-Epoch Monolithic Cut (4B)
// warm_fast_mode=true skips Stages 1-3 and runs Stage 4A directly for budget-disciplined Arm 2a warm polish.
bool remat_compact_dag_to_48(
    const santa2026::Puzzle& puzzle,
    const SsaDag& dag,
    uint64_t seed,
    int max_remat_ops,
    std::vector<santa2026::Instruction>& out_prog,
    santa2026::VerifyResult& out_vr,
    RematReport& out_remat,
    bool allow_stage4b_fallback = true,
    double stage4a_time_ms = 15000.0,
    bool warm_fast_mode = false);

// v5.5 Fast Standalone Phase C1 Clone Re-Merge Sweep (used inside remat_compact_dag_to_48 & Arm 2a)
int run_fast_phase_c1_sweep(
    const santa2026::Puzzle& puzzle,
    std::vector<santa2026::Instruction>& out_prog,
    santa2026::VerifyResult& out_vr,
    uint64_t& sched_seed,
    double time_limit_sec,
    bool allow_thorough = false,
    bool allow_pair_merge = false,
    std::map<std::string, ModuleAttribution>* out_attr = nullptr,
    int* out_clone_merge_wins = nullptr,
    int* out_clone_merge_ops = nullptr);

// v5.5 Phase C3 Peak-Shedding Unlock (clone-preserving FixedDag Thorough + neutral 0-op clone/node reorder)
bool run_phase_c3_peak_shed(
    const santa2026::Puzzle& puzzle,
    SsaDag& cur_dag,
    std::vector<santa2026::Instruction>& out_prog,
    santa2026::VerifyResult& out_vr,
    uint64_t& sched_seed,
    double thorough_ms,
    std::map<std::string, ModuleAttribution>* out_attr = nullptr,
    int* out_c3_peak_sheds = nullptr);

// v5.5 Phase C: Clone-Elimination / Duplicate-Merge + 2-Clone Pair Merge (C1) + Live-Only Clone-Cone Resynthesis (C2)
bool run_phase_c_clone_consolidation(
    const santa2026::Puzzle& puzzle,
    GpuRegBeamEngine& engine,
    SsaDag& cur_dag,
    std::vector<santa2026::Instruction>& out_prog,
    santa2026::VerifyResult& out_vr,
    uint64_t& sched_seed,
    double time_limit_sec,
    bool enable_qr_mitm,
    std::map<std::string, ModuleAttribution>& out_attr,
    int* out_clone_merge_wins = nullptr,
    int* out_clone_merge_ops = nullptr,
    int* out_clone_resynth_wins = nullptr,
    int* out_clone_resynth_ops = nullptr,
    bool run_c1 = true,
    bool run_c2 = true);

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

// Standalone GPU Warm D2/Pair-Ripout + LargeDiv d>10 + QR-Product-MITM + Neutral pk48 Peak-Shedding pass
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
    uint64_t* out_qr_by_tier = nullptr,
    int* out_neutral_peak_sheds = nullptr,
    int* out_clone_merge_wins = nullptr,
    int* out_clone_merge_ops = nullptr,
    int* out_clone_resynth_wins = nullptr,
    int* out_clone_resynth_ops = nullptr,
    int* out_c3_peak_sheds = nullptr,
    int* out_phaseA_safe_found = nullptr,
    int* out_phaseA_safe_accepted = nullptr,
    int* out_phaseA_safe_ops_saved = nullptr,
    int* out_phaseB_safe_found = nullptr,
    int* out_phaseB_safe_accepted = nullptr,
    int* out_phaseB_safe_ops_saved = nullptr,
    bool enable_overshoot_qr = true,
    bool enable_anchor_shift = true);

// ---------------- v6 GPU-LNS-RegBeam: Multi-Target & Hub-Cluster Large-Neighborhood Ruin-and-Recreate ----------------

enum LnsNeighborhood : uint8_t {
    LNS_HUB_CLUSTER = 0,
    LNS_WORST_M = 1,
    LNS_EARLY_EPOCH = 2,
    LNS_TOPO_WINDOW = 3,
    LNS_DUAL_HUB = 4,
    LNS_MACRO_SUFFIX = 5
};

inline const char* lns_neighborhood_name(LnsNeighborhood nb) {
    switch (nb) {
        case LNS_HUB_CLUSTER: return "hub_cluster";
        case LNS_WORST_M: return "worst_m";
        case LNS_EARLY_EPOCH: return "early_epoch";
        case LNS_TOPO_WINDOW: return "topo_window";
        case LNS_DUAL_HUB: return "dual_hub";
        case LNS_MACRO_SUFFIX: return "macro_suffix";
    }
    return "unknown";
}

enum LnsMode : uint8_t {
    LNS_MODE_DEFAULT = 0,
    LNS_MODE_HUB_HEAVY = 1,
    LNS_MODE_HUB_ONLY = 2,
    LNS_MODE_DUAL_HUB = 3,
    LNS_MODE_MACRO_SUFFIX = 4,
    LNS_MODE_HYBRID = 5
};

inline const char* lns_mode_name(LnsMode mode) {
    switch (mode) {
        case LNS_MODE_DEFAULT: return "default";
        case LNS_MODE_HUB_HEAVY: return "hub_heavy";
        case LNS_MODE_HUB_ONLY: return "hub_only";
        case LNS_MODE_DUAL_HUB: return "dual_hub";
        case LNS_MODE_MACRO_SUFFIX: return "macro_suffix";
        case LNS_MODE_HYBRID: return "hybrid";
    }
    return "unknown";
}

inline bool parse_lns_mode(const std::string& s, LnsMode& out_mode) {
    if (s == "default") { out_mode = LNS_MODE_DEFAULT; return true; }
    if (s == "hub_heavy") { out_mode = LNS_MODE_HUB_HEAVY; return true; }
    if (s == "hub_only") { out_mode = LNS_MODE_HUB_ONLY; return true; }
    if (s == "dual_hub") { out_mode = LNS_MODE_DUAL_HUB; return true; }
    if (s == "macro_suffix") { out_mode = LNS_MODE_MACRO_SUFFIX; return true; }
    if (s == "hybrid") { out_mode = LNS_MODE_HYBRID; return true; }
    return false;
}

// v6.2 4-slot hub-heavy schedule: 75% hub_cluster, 25% worst_m (0 topo_window, 0 early_epoch)
inline LnsNeighborhood lns_hub_heavy_slot(int cursor) {
    static constexpr LnsNeighborhood kCycle[4] = {
        LNS_HUB_CLUSTER, LNS_HUB_CLUSTER, LNS_HUB_CLUSTER, LNS_WORST_M
    };
    return kCycle[((cursor % 4) + 4) % 4];
}

// v6.3 100% hub-only schedule: always proposes hub_cluster first (graceful fallback to worst_m only if no valid hub exists)
inline LnsNeighborhood lns_hub_only_slot(int) {
    return LNS_HUB_CLUSTER;
}

// v6.4 4-slot hybrid schedule: 50% hub_cluster, 25% dual_hub, 25% macro_suffix
inline LnsNeighborhood lns_hybrid_slot(int cursor) {
    static constexpr LnsNeighborhood kCycle[4] = {
        LNS_HUB_CLUSTER, LNS_DUAL_HUB, LNS_HUB_CLUSTER, LNS_MACRO_SUFFIX
    };
    return kCycle[((cursor % 4) + 4) % 4];
}

struct TargetBitset {
    std::vector<uint64_t> words;

    void reset(int n_bits) {
        words.assign(static_cast<size_t>((std::max(0, n_bits) + 63) / 64), 0ULL);
    }
    bool empty() const {
        for (uint64_t w : words) {
            if (w != 0ULL) return false;
        }
        return true;
    }
    void set(int bit) {
        if (bit < 0) return;
        size_t wi = static_cast<size_t>(bit >> 6);
        if (wi < words.size()) words[wi] |= (1ULL << (bit & 63));
    }
    bool test(int bit) const {
        if (bit < 0) return false;
        size_t wi = static_cast<size_t>(bit >> 6);
        return wi < words.size() && ((words[wi] >> (bit & 63)) & 1ULL) != 0ULL;
    }
    void or_with(const TargetBitset& other) {
        for (size_t i = 0; i < words.size() && i < other.words.size(); ++i) {
            words[i] |= other.words[i];
        }
    }
    int popcount() const {
        int c = 0;
        for (uint64_t w : words) c += __builtin_popcountll(w);
        return c;
    }
    bool has_outside(const TargetBitset& mask) const {
        for (size_t i = 0; i < words.size(); ++i) {
            uint64_t mw = (i < mask.words.size()) ? mask.words[i] : 0ULL;
            if ((words[i] & ~mw) != 0ULL) return true;
        }
        return false;
    }
    bool operator==(const TargetBitset& other) const {
        return words == other.words;
    }
    // Deterministic sort tie-break (stable strict-weak ordering by hash).
    bool operator>(const TargetBitset& other) const {
        return hash() > other.hash();
    }
    uint64_t hash() const {
        uint64_t h = 0x9e3779b97f4a7c15ULL ^ static_cast<uint64_t>(words.size());
        for (uint64_t w : words) h = splitmix64(h ^ w);
        return h;
    }
};

struct DagReachability {
    std::vector<uint64_t> unique_targets;  // sorted unique puzzle targets
    std::vector<int> target_node;          // earliest node id computing unique_targets[ti], or -1
    std::vector<TargetBitset> reach;       // reach[u] = targets having u as ancestor
    std::vector<double> amort_cost;        // amortized cost per target ti
};

struct LnsRuinResult {
    bool valid = false;
    SsaDag kept_dag;
    std::vector<uint64_t> K_kept;          // sorted unique values in kept_dag
    std::vector<uint64_t> R_T_missing;     // sorted unique targets NOT in K_kept
    std::vector<int> ruined_target_indices;
    int cur_ops = 0;
    int kept_ops = 0;
    int freed_ops = 0;
    int freed_shared_hubs = 0;
    // v6.4 Mode 2B Macro-Suffix DCE & Dual-Hub coupling telemetry
    int prefix_ops_before_dce = 0;
    int prefix_dce_freed = 0;
    double suffix_cut_frac = 0.0;
    int dual_hub_synergy = 0;
};

struct LnsConfig {
    double lns_time_sec = 180.0;
    double iter_budget_sec = 10.0;
    double post_win_warm_sec = 22.0;
    int post_win_warm_rounds = 4;
    int beam_states = 4;
    int beam_states_small_m = 6;
    int branch_per_state = 3;
    int probe_targets = 6;
    int beam_width = 32768;
    int expand_width = 16384;
    int stream_range_radius = 128;
    double alpha_shared = 0.45;
    int soft_peak_cap = 64;
    int max_remat_ops = 40;
    double c12_squeeze_sec = 5.0;
    int lateral_stall_period = 4;
    double lateral_max_jaccard_sim = 0.96;
    bool enable_large_div_d10 = true;
    bool enable_qr_mitm = true;
    bool enable_overshoot_qr = true;  // v6.4 Overshoot-QR & Small-Divisor Factor-Down
    bool enable_anchor_shift = true;  // v6.4 High-Anchor Shifted Bilinear Closer
    bool hub_heavy_schedule = false;
    bool lns_hub_only = false;
    LnsMode lns_mode = LNS_MODE_DEFAULT;
    uint64_t seed = 370001ULL;
};

struct LnsNeighborhoodStats {
    int attempts = 0;
    int strict_wins = 0;
    int peak_wins = 0;
    int lateral_hops = 0;
    int ops_saved = 0;
    int total_freed_ops = 0;
};

struct LnsRecreateResult {
    bool valid = false;
    std::vector<santa2026::Instruction> prog;
    santa2026::VerifyResult vr{};
    int clean_ops = 0;
    int remat_ops = 0;
    int rollouts_evaluated = 0;
    int qr_steps = 0;
    int overshoot_qr_steps = 0;
    int factor_down_steps = 0;
    int anchor_shift_steps = 0;
    double elapsed_sec = 0.0;
};

struct LnsSolveReport {
    std::string puzzle_id;
    bool valid = false;
    std::string lns_mode_used = "default";
    int init_ops = 0;
    int init_pk = 0;
    int final_ops = 0;
    int final_pk = 0;
    int delta_ops = 0;
    int lns_iters = 0;
    int lns_strict_wins = 0;
    int lns_peak_wins = 0;
    int lns_lateral_hops = 0;
    int post_warm_wins = 0;
    int post_warm_ops_saved = 0;
    double avg_freed_ops = 0.0;
    double avg_freed_hubs = 0.0;
    double jaccard_dist_vs_init = 0.0;
    double wall_sec = 0.0;
    std::map<std::string, LnsNeighborhoodStats> nb_stats;
    std::map<std::string, ModuleAttribution> post_warm_attribution;
    int lns_qr_selected_wins = 0;
    int macro_suffix_prefix_dce_total = 0;
    int macro_suffix_prefix_dce_max = 0;
    int overshoot_qr_selected_wins = 0;
    int factor_down_selected_wins = 0;
    int anchor_shift_selected_wins = 0;
    EngineStats engine_stats{};
    std::vector<santa2026::Instruction> final_program;
    std::string error;
};

DagReachability compute_dag_reachability(
    const santa2026::Puzzle& puzzle,
    const SsaDag& dag);

LnsRuinResult ruin_target_subset(
    const santa2026::Puzzle& puzzle,
    const SsaDag& cur_dag,
    const DagReachability& dr,
    const std::vector<int>& ruined_target_indices);

// v6.4 Mode 2B DCE-First Macro-Suffix Ruin: cuts at prefix_frac (e.g. 0.35 / 0.50 / 0.65),
// rips all suffix targets (10..22 on full puzzles), runs exact backward DCE on the kept prefix,
// and compacts surviving live prefix nodes.
LnsRuinResult ruin_macro_suffix_dce(
    const santa2026::Puzzle& puzzle,
    const SsaDag& cur_dag,
    const DagReachability& dr,
    double prefix_frac,
    int max_rip_targets = 22);

// v6.4 Dual-Hub Coupled LNS Ruin: selects two top coupled hubs simultaneously (8..14 targets),
// prioritizing positive cross-hub ancestor synergy, and runs exact backward DCE on the kept DAG.
LnsRuinResult ruin_dual_hub_coupled(
    const santa2026::Puzzle& puzzle,
    const SsaDag& cur_dag,
    const DagReachability& dr,
    int call_idx,
    std::unordered_set<uint64_t>& seen_ruin_keys,
    std::mt19937_64& rng,
    int max_rip_targets = 14);

// v6.4 Exact Small-Divisor Factor-Down D1/D2/D3 closer (T' = T * d <= L -> T = T' / d)
void propose_factor_down_d2_chains(
    const std::vector<uint64_t>& sorted_K,
    const std::vector<uint64_t>& T_rem,
    uint64_t L,
    int max_ops,
    GpuRegBeamEngine& engine,
    std::vector<CandidateChain>& out_chains);

// v6.4 High-Anchor Shifted Bilinear Closer (T' = |T - H| and T + H <= L for H in K_high -> D1/D2/D1*D1/QR)
void propose_high_anchor_shifted_chains(
    const std::vector<uint64_t>& sorted_K,
    const std::vector<uint64_t>& T_rem,
    uint64_t L,
    int max_ops,
    GpuRegBeamEngine& engine,
    std::vector<CandidateChain>& out_chains);

LnsRecreateResult recreate_subset_on_kept_dag(
    const santa2026::Puzzle& puzzle,
    const LnsRuinResult& ruin,
    int cur_best_ops,
    int cur_best_peak,
    GpuRegBeamEngine& engine,
    const LnsConfig& cfg,
    uint64_t iter_seed,
    uint64_t& sched_seed);

LnsSolveReport run_gpu_lns_solve(
    const santa2026::Puzzle& puzzle,
    const std::vector<santa2026::Instruction>& init_prog,
    GpuRegBeamEngine& engine,
    const LnsConfig& cfg);

}  // namespace regbeam_v5
