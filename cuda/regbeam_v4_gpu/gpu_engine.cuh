#pragma once

// Clean-room CUDA engine interface for cuda/regbeam_v4_gpu:
//   Module 1: Exact D1(K) GPU hash table + Zero-Truncation Full D2(K) Blocked Bloom
//             (auto-upgrading to Full D3(K) Blocked Bloom when |K| <= 56 with FlatU64Map)
//   Module 2: GPU-Parallel Multi-Step Backward Peel Beam (6+1 operators,
//             stratified bit-band selection, direct final-layer stream-probing,
//             v4 LargeDiv d > 10 intermediate exact-div on src_c <= 2!)
//   Module 3: Batched Multi-Target D2 +- D3 & Range-Targeted D2 * K +- D3 & (D2 +- D3)/K
//             Streaming MITM + Warm/Cold Full-D2 Streaming with v4 LargeDiv (d > 10)
//             target lifts T * d <= value_limit across BOTH K and D1(K)!

#include <cstdint>
#include <memory>
#include <vector>

#include "common.hpp"

namespace regbeam_v4 {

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
    int beam_width = 65536;
    int expand_width = 32768;
    int d1_div_subset = 8192;
    int max_chains_out = 32;
    int strict_cap_ops = -1;
    bool enable_d1_peel = true;
    bool enable_exact_div = true;
    bool enable_large_div_d1_interm = true;  // v4: allow X * d1 <= L (d1 > 10) on intermediate src_c <= 2
    bool stop_on_strict_win = false;
};

struct StreamConfig {
    int max_shift_targets = 28;      // v4: raised to fit T * d (d > 10) from K & D1(K)!
    int max_large_div_k = 16;        // v4: reserved slots for d > 10 in K with T * d <= L
    int max_large_div_d1 = 6;        // v4: reserved slots for d > 10 in D1(K) with T * d <= L
    int range_radius = 64;
    int max_chains_out = 32;
    int strict_cap_ops = -1;
    bool enable_d2_addsub = true;
    bool enable_d2_shift = true;
    bool enable_d2_mulk = true;
    bool enable_7op_mulk = true;
    bool enable_large_div_d10 = true;
};

struct EngineStats {
    double bloom_build_ms = 0.0;
    double beam_ms = 0.0;
    double stream_ms = 0.0;
    double batch_d2d3_ms = 0.0;
    uint64_t bloom_builds = 0;
    uint64_t beam_calls = 0;
    uint64_t stream_calls = 0;
    uint64_t batch_d2d3_calls = 0;
    uint64_t beam_raw_hits = 0;
    uint64_t beam_verified_hits = 0;
    uint64_t beam_largediv_d10_hits = 0;
    uint64_t stream_raw_hits = 0;
    uint64_t stream_verified_hits = 0;
    uint64_t stream_largediv_d10_hits = 0;
    uint64_t batch_d2d3_raw_hits = 0;
    uint64_t batch_d2d3_verified_hits = 0;
    uint64_t batch_largediv_d10_hits = 0;
};

class GpuRegBeamEngine {
public:
    GpuRegBeamEngine(int gpu_id, int bloom_mb = 4096);
    ~GpuRegBeamEngine();

    GpuRegBeamEngine(const GpuRegBeamEngine&) = delete;
    GpuRegBeamEngine& operator=(const GpuRegBeamEngine&) = delete;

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
    const std::vector<D2ParentRec>& host_D2_mat() const { return h_D2_mat_; }

    void probe_bloom_batch(const std::vector<uint64_t>& queries, std::vector<uint8_t>& out_hits);

    // Exact CPU witness resolvers (0% false positives guaranteed).
    bool resolve_d1(uint64_t val, std::vector<StepOp>& steps) const;
    bool resolve_d2(uint64_t val, std::vector<StepOp>& steps) const;
    bool resolve_d3(uint64_t val, std::vector<StepOp>& steps) const;
    void append_d1_steps_public(uint32_t d1_idx, std::vector<StepOp>& steps) const { append_d1_steps(d1_idx, steps); }
    void append_d2_mat_steps_public(uint32_t d2_idx, std::vector<StepOp>& steps) const { append_d2_mat_steps(d2_idx, steps); }

    // Module 2: GPU-Parallel Multi-Step Backward Peel Beam.
    void run_backward_beam(
        uint64_t target,
        int max_ops,
        const BeamConfig& cfg,
        std::vector<CandidateChain>& out_chains);

    // Module 3a (Cold |R|<=56 with D3 active): Batched Multi-Target D2 +- D3 (<=6 ops),
    // Range-Targeted D2 * K +- D3 (<=7 ops), and Exact-Div (D2 +- D3) / K (<=7 ops).
    void run_batch_d2_d3_stream(
        const std::vector<uint64_t>& targets,
        int max_ops,
        int range_radius,
        int max_chains_per_target,
        std::vector<std::vector<CandidateChain>>& out_per_target);

    // Module 3b (Warm/Cold |K|>56 with D2 active): 100% Full-D2(K) Streaming MITM + LargeDiv d>10.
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
    int bloom_mb_ = 4096;
    uint64_t bloom_blocks_ = 0;
    uint64_t value_limit_ = 0;
    bool d3_active_ = false;

    std::vector<uint64_t> h_K_;
    std::vector<uint64_t> h_D1_;
    std::vector<D1Meta> h_D1_meta_;
    FlatU64Map h_D1_map_;

    // Materialized exact D2 when |K| <= 56 (sorted by .val)
    std::vector<D2ParentRec> h_D2_mat_;
    FlatU64Map h_D2_map_;

    EngineStats stats_{};

    void append_d1_steps(uint32_t d1_idx, std::vector<StepOp>& steps) const;
    void append_d2_mat_steps(uint32_t d2_idx, std::vector<StepOp>& steps) const;
};

}  // namespace regbeam_v4
