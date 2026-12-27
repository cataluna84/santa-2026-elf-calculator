#pragma once

// Clean-room CUDA engine interface for cuda/regbeam_v5_gpu:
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

namespace regbeam_v5 {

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
    // v5: Quotient-Remainder Product MITM (T = u * q +- r)
    bool enable_qr_d1 = true;
    bool enable_qr_d2 = true;
    bool enable_qr_d1_shifts = true;
    // v6.4: Overshoot-QR + Exact Small-Divisor Factor-Down + High-Anchor Shifted Closer
    bool enable_overshoot_qr = true;
    bool enable_anchor_shift = true;
};

struct QRConfig {
    int max_chains_out = 16;
    int strict_cap_ops = -1;
    int max_shift_targets = 28;          // T' = T +- k, T*k, T/k ONLY for k_stream_qr_d1
    uint64_t max_d2_work = 48000000ULL;  // n_d1 * n_k * M cap for multi-target batch QR-D2
    bool enable_qr_d1 = true;
    bool enable_qr_d2 = true;
    bool enable_d1_shifts = true;
    bool enable_overshoot_qr = true;
    bool enable_anchor_shift = true;
};

struct EngineStats {
    double bloom_build_ms = 0.0;
    double beam_ms = 0.0;
    double stream_ms = 0.0;
    double batch_d2d3_ms = 0.0;
    double qr_d1_ms = 0.0;
    double qr_d2_ms = 0.0;
    uint64_t bloom_builds = 0;
    uint64_t beam_calls = 0;
    uint64_t stream_calls = 0;
    uint64_t batch_d2d3_calls = 0;
    uint64_t qr_d1_calls = 0;
    uint64_t qr_d2_calls = 0;
    uint64_t beam_raw_hits = 0;
    uint64_t beam_verified_hits = 0;
    uint64_t beam_largediv_d10_hits = 0;
    uint64_t stream_raw_hits = 0;
    uint64_t stream_verified_hits = 0;
    uint64_t stream_largediv_d10_hits = 0;
    uint64_t batch_d2d3_raw_hits = 0;
    uint64_t batch_d2d3_verified_hits = 0;
    uint64_t batch_largediv_d10_hits = 0;
    // v5 QR-Product-MITM telemetry
    uint64_t qr_d1_hits = 0;
    uint64_t qr_d2_hits = 0;
    uint64_t qr_verified_chains = 0;
    uint64_t qr_by_cost[10]{};   // verified QR chains by exact net_ops (0..9)
    uint64_t qr_by_tier[27]{};   // verified QR chains by (u_tier*9 + q_tier*3 + r_tier), each in {0:K,1:D1,2:D2/D3}
    // v6.4 Overshoot-QR, Exact Small-Divisor Factor-Down, and High-Anchor Shift telemetry
    uint64_t overshoot_qr_hits = 0;
    uint64_t overshoot_qr_chains = 0;
    uint64_t factor_down_hits = 0;
    uint64_t factor_down_chains = 0;
    uint64_t anchor_shift_hits = 0;
    uint64_t anchor_shift_chains = 0;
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
    const std::vector<D1Meta>& host_D1_meta() const { return h_D1_meta_; }
    const std::vector<D2ParentRec>& host_D2_mat() const { return h_D2_mat_; }
    uint64_t value_limit() const { return value_limit_; }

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

    // Module 3b (Warm/Cold |K|>56 with D2 active): 100% Full-D2(K) Streaming MITM + LargeDiv d>10 + QR-Product-MITM.
    void run_full_d2_stream(
        uint64_t target,
        int max_ops,
        const StreamConfig& cfg,
        std::vector<CandidateChain>& out_chains);

    // Module 3c (v5): Quotient-Remainder Product MITM (T = u * q +- r, u in K U D1 U D2, q,r in K U D1 U D2/D3)
    // Single-target mode (supports shifted T' = T +- k in k_stream_qr_d1)
    void run_qr_stream_single(
        uint64_t target,
        int max_ops,
        const QRConfig& cfg,
        std::vector<CandidateChain>& out_chains);

    // Multi-target batch mode (M <= 32 remaining targets; works in both D3-active and Full-D2 modes!)
    void run_batch_qr_stream(
        const std::vector<uint64_t>& targets,
        int max_ops,
        const QRConfig& cfg,
        std::vector<std::vector<CandidateChain>>& out_per_target);

    // Module 3d (v6.4): High-Anchor Shifted Bilinear QR Batch (T' = |T - H| and T + H <= L for H in K_high)
    void run_anchor_shift_qr_batch(
        const std::vector<uint64_t>& targets,
        int max_ops,
        const QRConfig& cfg,
        std::vector<std::vector<CandidateChain>>& out_per_target);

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

}  // namespace regbeam_v5
