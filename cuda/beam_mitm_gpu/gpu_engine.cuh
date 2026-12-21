#pragma once

// Clean-room CUDA engine interface for:
//   Module 1: Exact D1(K) GPU hash table + Zero-Truncation Full D2(K) Blocked Bloom
//             (auto-upgrading to Full D3(K) Blocked Bloom when |K| <= 56)
//   Module 2: GPU-Parallel Multi-Step Backward Peel Beam (6+1 operators,
//             stratified bit-band selection, direct final-layer stream-probing)
//   Module 3: 100% Full-D2(K) Streaming MITM (D2 +- D2, shifted/exact-div,
//             and Range-Targeted D2 * K +- D2)

#include <cstdint>
#include <memory>
#include <unordered_map>
#include <vector>

#include "common.hpp"

namespace beam_mitm {

struct D1Meta {
    uint16_t ia;
    uint16_t ib;
    uint8_t op;
    uint8_t pad[3];
};

struct D2ParentRec {
    uint64_t val;
    uint32_t d1_idx;
    uint16_t k_idx;  // 0xFFFF for self-op
    uint8_t mode;    // 0:u+k, 1:u-k, 2:k-u, 3:u*k, 4:u/k, 5:k/u, 6:u+u, 7:u*u
    uint8_t pad;
};

struct BeamConfig {
    int beam_width = 65536;       // W kept states per intermediate layer
    int expand_width = 32768;     // W_exp states expanded per layer
    int d1_div_subset = 8192;     // stratified D1 divisors tested at c >= 2
    int max_chains_out = 32;      // max distinct strict verified chains returned
    int strict_cap_ops = -1;      // if >=0, equal-op chains (> strict_cap_ops) never starve strict chains
    bool enable_d1_peel = true;   // Op 6: (X +- d1) / m and (X +- r) / d1
    bool enable_exact_div = true; // Op 2: X * m <= L -> forward Y / m
    bool stop_on_strict_win = false;
};

struct StreamConfig {
    int max_shift_targets = 14;   // shifted T' for 6-op (D2 +- D2)/k, *k, +-k
    int range_radius = 64;        // +-R neighbors around binary-search index in sorted_d1
    int max_chains_out = 32;
    int strict_cap_ops = -1;
    bool enable_d2_addsub = true; // 5-op D2 +- D2
    bool enable_d2_shift = true;  // 6-op (D2 +- D2)/k, *k, +-k
    bool enable_d2_mulk = true;   // 6-op range-targeted D2 * K +- D2
    bool enable_7op_mulk = true;  // 7-op range-targeted on top shifted targets when max_ops >= 7
};

struct EngineStats {
    double bloom_build_ms = 0.0;
    double beam_ms = 0.0;
    double stream_ms = 0.0;
    uint64_t bloom_builds = 0;
    uint64_t beam_calls = 0;
    uint64_t stream_calls = 0;
    uint64_t beam_raw_hits = 0;
    uint64_t beam_verified_hits = 0;
    uint64_t stream_raw_hits = 0;
    uint64_t stream_verified_hits = 0;
};

class GpuBeamMitmEngine {
public:
    GpuBeamMitmEngine(int gpu_id, int bloom_mb = 7680);
    ~GpuBeamMitmEngine();

    GpuBeamMitmEngine(const GpuBeamMitmEngine&) = delete;
    GpuBeamMitmEngine& operator=(const GpuBeamMitmEngine&) = delete;

    // Module 1: Build exact D1(K), GPU hash tables, residue tables, and Full D2 (or D3 when |K|<=56) Bloom.
    void build_index(
        const std::vector<uint64_t>& K_in,
        uint64_t value_limit,
        bool allow_d3_auto = true);

    bool is_d3_active() const { return d3_active_; }
    size_t k_size() const { return h_K_.size(); }
    size_t d1_size() const { return h_D1_.size(); }
    size_t d2_mat_size() const { return h_D2_mat_.size(); }
    uint64_t bloom_blocks() const { return bloom_blocks_; }
    const std::vector<uint64_t>& host_K() const { return h_K_; }
    const std::vector<uint64_t>& host_D1() const { return h_D1_; }

    // Direct GPU Bloom batch probe (used in Stage 0 unit tests & fast Cold target screening).
    void probe_bloom_batch(const std::vector<uint64_t>& queries, std::vector<uint8_t>& out_hits);

    // Exact CPU witness resolvers (0% false positives guaranteed).
    bool resolve_d1(uint64_t val, std::vector<StepOp>& steps) const;
    bool resolve_d2(uint64_t val, std::vector<StepOp>& steps) const;
    bool resolve_d3(uint64_t val, std::vector<StepOp>& steps) const;

    // Module 2: GPU-Parallel Multi-Step Backward Peel Beam.
    void run_backward_beam(
        uint64_t target,
        int max_ops,
        const BeamConfig& cfg,
        std::vector<CandidateChain>& out_chains);

    // Module 3: 100% Full-D2(K) Streaming MITM.
    void run_full_d2_stream(
        uint64_t target,
        int max_ops,
        const StreamConfig& cfg,
        std::vector<CandidateChain>& out_chains);

    const EngineStats& stats() const { return stats_; }
    void reset_stats() { stats_ = EngineStats{}; }

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;

    int gpu_id_ = 0;
    int bloom_mb_ = 7680;
    uint64_t bloom_blocks_ = 0;
    uint64_t value_limit_ = 0;
    bool d3_active_ = false;

    std::vector<uint64_t> h_K_;
    std::vector<uint64_t> h_D1_;
    std::vector<D1Meta> h_D1_meta_;
    std::unordered_map<uint64_t, uint32_t> h_D1_map_;

    // Materialized exact D2 when |K| <= 56 (for Full D3 Bloom & exact D3 witness resolution)
    std::vector<D2ParentRec> h_D2_mat_;
    std::unordered_map<uint64_t, uint32_t> h_D2_map_;

    EngineStats stats_{};

    void append_d1_steps(uint32_t d1_idx, std::vector<StepOp>& steps) const;
    void append_d2_mat_steps(uint32_t d2_idx, std::vector<StepOp>& steps) const;
};

}  // namespace beam_mitm
