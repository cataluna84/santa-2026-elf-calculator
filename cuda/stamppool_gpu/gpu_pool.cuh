#pragma once

// GPU D2-width concentrated B/2 pool + O(1) U3 (D0..D3_chain..D3_tree) hash table,
// 4-quotient window (q0-1..q0+2), and overflow-free multi-target quotient-hub
// collision harvester for cuda/stamppool_gpu.

#include <cstdint>
#include <vector>

#include "common.hpp"

namespace stamppool {

// Packed D1 entry (16 bytes)
struct D1Entry {
    uint64_t val;
    uint16_t a_idx;
    uint16_t b_idx;
    uint8_t op;
    uint8_t pad[3];
};

// Packed U = D0 U D1 U D2 entry (16 bytes, aligned)
// meta layout:
//   bits [31:30] = cost (0, 1, 2)
//   bits [29:28] = op2 (for cost==2) or op1 (for cost==1)
//   bits [27:22] = p2_idx (0..63; for cost==0 this is p_idx)
//   bit  [21]    = rev2 (0: d1 op2 p2, 1: p2 op2 d1)
//   bits [20:0]  = d1_idx (index into D1 array for cost==1 or cost==2)
struct UEntry {
    uint64_t val;
    uint32_t meta;
    uint32_t pad;
};

#ifdef __CUDACC__
__host__ __device__
#endif
inline uint32_t pack_u_meta(uint8_t cost, uint8_t op2, uint8_t p2_idx, uint8_t rev2, uint32_t d1_idx) {
    return (static_cast<uint32_t>(cost & 3U) << 30)
         | (static_cast<uint32_t>(op2 & 3U) << 28)
         | (static_cast<uint32_t>(p2_idx & 63U) << 22)
         | (static_cast<uint32_t>(rev2 & 1U) << 21)
         | (d1_idx & 0x1FFFFFU);
}

#ifdef __CUDACC__
__host__ __device__
#endif
inline uint8_t u_meta_cost(uint32_t m) { return static_cast<uint8_t>((m >> 30) & 3U); }
#ifdef __CUDACC__
__host__ __device__
#endif
inline uint8_t u_meta_op2(uint32_t m) { return static_cast<uint8_t>((m >> 28) & 3U); }
#ifdef __CUDACC__
__host__ __device__
#endif
inline uint8_t u_meta_p2(uint32_t m) { return static_cast<uint8_t>((m >> 22) & 63U); }
#ifdef __CUDACC__
__host__ __device__
#endif
inline uint8_t u_meta_rev2(uint32_t m) { return static_cast<uint8_t>((m >> 21) & 1U); }
#ifdef __CUDACC__
__host__ __device__
#endif
inline uint32_t u_meta_d1(uint32_t m) { return m & 0x1FFFFFU; }

enum SynthKind : uint8_t {
    SYNTH_U_DIRECT    = 0,  // val = U[u1_idx]
    SYNTH_D3_U_OP_P   = 1,  // val = U[u1_idx] op P[p_idx]  (or reversed if op & 0x80)
    SYNTH_NN_U_PM_U   = 2,  // val = U[u1_idx] +/- U[u2_idx]
    SYNTH_P_MUL_U_PM  = 3,  // val = (U[u1_idx] * P[p_idx]) [+/- U[u2_idx]]
    SYNTH_ZERO        = 4,  // val = 0 (no residual needed)
    SYNTH_D3_TREE     = 5,  // val = D1[u1_idx] op D1[u2_idx]
    SYNTH_NONE        = 255
};

// Pure POD structs for CUDA device code compatibility
struct SynthRecipe {
    uint8_t kind;
    uint8_t cost;
    uint8_t op;      // bit 7 = reversed flag (P op U)
    uint8_t p_idx;
    int32_t u1_idx;
    int32_t u2_idx;
};

struct DirectHitCandidate {
    int32_t target_idx;   // index into remaining targets array
    uint8_t total_cost;
    uint8_t sign;         // 0: T = h*m + r, 1: T = h*m - r, 2: direct T = synth(h)
    uint8_t pad[2];
    int32_t m_u_idx;      // index into host U array (-1 for direct T = synth(h))
    uint64_t h_val;
    uint64_t r_val;
    SynthRecipe h_rec;
    SynthRecipe r_rec;
};

struct HubTargetLeg {
    int32_t target_idx;
    uint8_t leg_cost;     // cost(m) + cost(r) + (r==0 ? 1 : 2)
    uint8_t sign;
    uint8_t pad[2];
    int32_t m_u_idx;
    uint64_t r_val;
    SynthRecipe r_rec;
};

struct MultiHubCandidate {
    uint64_t h_val;
    SynthRecipe h_rec;
    int32_t num_legs;     // chosen best prefix size j* >= 2
    int32_t raw_k;        // total distinct targets in collision run
    float amort_ops;
    HubTargetLeg legs[8];
};

struct StepHarvestStats {
    int n_d1_total = 0;
    int n_d1_half = 0;
    int n_u_total = 0;
    int n_u3_total = 0;
    int n_m_half = 0;
    int n_hub_tuples = 0;
    int hist_2t = 0;
    int hist_3t = 0;
    int hist_4t_plus = 0;
    int n_semi_hits = 0;
};

struct StepHarvestOutput {
    StepHarvestStats stats;
    std::vector<D1Entry> host_d1;
    std::vector<UEntry> host_u;
    std::vector<DirectHitCandidate> direct_hits;
    std::vector<MultiHubCandidate> multi_hubs;
};

class GpuPoolEngine {
public:
    explicit GpuPoolEngine(int device_id = 0);
    ~GpuPoolEngine();

    GpuPoolEngine(const GpuPoolEngine&) = delete;
    GpuPoolEngine& operator=(const GpuPoolEngine&) = delete;

    // Runs one full GPU D2/U3 pool build + 4-quotient direct hit + multi-target hub harvest.
    bool harvest_step(
        const std::vector<uint64_t>& pool_vals,
        const std::vector<uint64_t>& rem_targets,
        uint64_t value_limit,
        uint64_t m_lo,
        uint64_t m_hi,
        uint64_t u_max_val,
        int max_m,
        StepHarvestOutput& out);

    int device_id() const { return device_id_; }

private:
    struct Impl;
    Impl* impl_ = nullptr;
    int device_id_ = 0;
};

}  // namespace stamppool
