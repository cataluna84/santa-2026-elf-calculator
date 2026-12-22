#pragma once

// Clean-room CUDA engine interface for Hcub-SLP Mode B (v2):
//   1. Fast GPU Pool Reachability Tables: exact D1(P) hash+sorted, Full D2(P) Blocked Bloom,
//      stratified D2_mat(P) exact table, and compact D3(P) Blocked Bloom (<600 MiB VRAM).
//   2. Multi-Pattern Target Emitter (D1, D2, D3_chain/tree, D2 op D1, D1*D1+-r, D2*P+-r,
//      D2+-D2, exact div) + 4-Layer GPU Backward Peel Beam (up to 8 ops, 11 peel operators:
//      Horner P/D1, exact div, +-*/).
//   3. Multi-Target Peel-Cone Exact & Near-Collision Bridge Discovery across C_rem
//      (v_i == v_j OR |v_i - v_j| in P U D1, synthesizing bridge v in 1..5 ops via GPU peel beam!)
//   4. GPU Forward Hcub Scoring of all D1(P) candidates across C_rem.

#include <cstdint>
#include <memory>
#include <unordered_map>
#include <vector>

#include "common.hpp"

namespace hcub_slp {

struct D1Rec {
    uint64_t val;
    uint16_t ia;
    uint16_t ib;
    uint8_t op;
    uint8_t pad[3];
};

struct D2Rec {
    uint64_t val;
    uint32_t d1_idx;
    uint16_t p_idx;  // 0xFFFF for self-op
    uint8_t mode;    // 0:d1+p, 1:d1-p, 2:p-d1, 3:d1*p, 4:d1/p, 5:p/d1, 6:d1+d1, 7:d1*d1
    uint8_t pad;
};

struct TargetChain {
    int target_idx = -1;
    uint64_t target_val = 0;
    std::vector<StepOp> steps;
    int net_ops = 0;
    uint8_t pattern = 0;  // 0..9 pattern scan, 10:backward_peel_beam, 11:warm_fallback
};

struct BridgeLeg {
    int target_idx = -1;
    uint64_t target_val = 0;
    int leg_ops = 0;       // exact ops to emit target once bridge v is in pool
    std::vector<StepOp> leg_steps;
};

struct MultiBridgeProposal {
    uint64_t bridge_val = 0;
    int bridge_ops = 0;    // ops to compute bridge_val from current pool P (1..5 ops!)
    std::vector<StepOp> bridge_steps;
    std::vector<BridgeLeg> legs;  // >= 2 distinct targets in C_rem
    int total_gain = 0;    // sum(cur_dist[t] - leg_ops) - bridge_ops
    bool from_backward = true;
};

struct ForwardBridgeProposal {
    uint64_t bridge_val = 0;
    uint32_t d1_idx = 0;
    StepOp step{};
    int hcub_gain = 0;
    int targets_helped = 0;
    uint8_t new_dists[8]{};
};

struct GpuTableStats {
    size_t n_pool = 0;
    size_t n_d1 = 0;
    size_t n_d2_mat = 0;
    double build_ms = 0.0;
};

// Exported peel-cone state for cross-target exact & near-collision intersection
struct PeelConeNode {
    uint64_t val = 0;
    int target_idx = -1;
    int peel_cost = 0;
    std::vector<StepOp> forward_steps;  // exact steps turning {P U {val}} -> target_val
};

class GpuHcubEngine {
public:
    explicit GpuHcubEngine(int gpu_id = 0);
    ~GpuHcubEngine();

    GpuHcubEngine(const GpuHcubEngine&) = delete;
    GpuHcubEngine& operator=(const GpuHcubEngine&) = delete;

    // Build exact D1(P), Full D2(P) Blocked Bloom, stratified D2_mat(P), and D3(P) Blocked Bloom.
    GpuTableStats build_tables(const std::vector<uint64_t>& pool_vals, uint64_t value_limit);

    // Direct GPU Bloom batch probe (unit tests & incremental delta checks).
    void probe_d2_bloom(const std::vector<uint64_t>& queries, std::vector<uint8_t>& out_hits);
    void probe_d3_bloom(const std::vector<uint64_t>& queries, std::vector<uint8_t>& out_hits);

    // Exact CPU witness resolvers against the current tables (0% false positives guaranteed).
    bool in_pool(uint64_t val) const;
    bool resolve_d1(uint64_t val, std::vector<StepOp>& steps) const;
    bool resolve_d2(uint64_t val, std::vector<StepOp>& steps) const;
    bool resolve_d3(uint64_t val, std::vector<StepOp>& steps) const;
    bool resolve_up_to_3(uint64_t val, std::vector<StepOp>& steps, int& out_cost) const;

    // Multi-pattern GPU target emitter (up to 6 ops) across C_rem.
    void scan_targets(
        const std::vector<uint64_t>& targets,
        int max_ops_per_target,
        std::vector<std::vector<TargetChain>>& out_per_target);

    // 4-Layer GPU Backward Peel Beam (up to 8 ops, Horner P/D1 + exact div + +-*/)
    // for one target; optionally exports top peel-cone nodes for multi-target intersection!
    void run_backward_peel_beam(
        uint64_t target,
        int target_idx,
        int max_ops,
        int beam_width,
        std::vector<TargetChain>& out_chains,
        std::vector<PeelConeNode>* out_cone = nullptr,
        int max_cone_export = 2048);

    // GPU Backward Cone Intersection (direct 1-2 op peels + quotient hubs) across C_rem.
    void find_backward_bridges(
        const std::vector<uint64_t>& targets,
        const std::vector<int>& cur_dists,
        std::vector<MultiBridgeProposal>& out_bridges);

    // Multi-Target Peel-Cone Exact & Near-Collision (v_j - v_i in P U D1) Bridge Finder:
    // Intersects peel cones across targets in C_rem and synthesizes shared hubs v in 1..5 ops!
    void find_peel_cone_bridges(
        const std::vector<uint64_t>& targets,
        const std::vector<int>& cur_dists,
        const std::vector<PeelConeNode>& all_cone_nodes,
        std::vector<MultiBridgeProposal>& out_bridges);

    // GPU Forward Hcub Scoring of ALL D1(P) nodes across C_rem.
    void score_d1_hcub(
        const std::vector<uint64_t>& targets,
        const std::vector<int>& cur_dists,
        std::vector<ForwardBridgeProposal>& out_proposals);

    const std::vector<uint64_t>& host_pool() const { return h_P_; }
    const std::vector<D1Rec>& host_d1() const { return h_D1_; }
    const std::unordered_map<uint64_t, uint32_t>& host_d1_map() const { return h_D1_map_; }
    uint64_t value_limit() const { return value_limit_; }
    int device_id() const { return gpu_id_; }

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;

    int gpu_id_ = 0;
    uint64_t value_limit_ = 0;

    std::vector<uint64_t> h_P_;
    std::vector<FastDiv64> h_P_fdiv_;
    std::unordered_set<uint64_t> h_P_set_;

    std::vector<D1Rec> h_D1_;
    std::unordered_map<uint64_t, uint32_t> h_D1_map_;

    std::vector<D2Rec> h_D2_mat_;
    std::unordered_map<uint64_t, uint32_t> h_D2_mat_map_;

    void append_d1_step(uint32_t d1_idx, std::vector<StepOp>& steps) const;
    void append_d2_rec_steps(const D2Rec& rec, std::vector<StepOp>& steps) const;
};

}  // namespace hcub_slp
