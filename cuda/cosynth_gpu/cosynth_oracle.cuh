#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "cosynth_arith.cuh"

namespace cosynth {

static constexpr int kMaxBank = 48;
static constexpr int kMaxTargets = 64;
static constexpr int kMaxD1 = 8192;
static constexpr uint32_t kMaxD2 = 1000000U;      // 1M unique D2 entries (un-subsampled for K<=44!)
static constexpr uint32_t kLe2HtCap = 2097152U;   // 2^21 slots (32 MiB, <=50% load factor)
static constexpr uint32_t kMaxHubTuples = 6000000U; // 6M backward hub tuples (~192 MiB ping-pong)

struct D1Entry {
    uint64_t val;
    uint8_t op;
    uint8_t i;
    uint8_t j;
    uint8_t pad;
};

struct D2Entry {
    uint64_t val;
    uint32_t u_idx;  // index in D1
    uint8_t b_idx;   // index in B (unused for D2_U_DBL, D2_U_SQ)
    uint8_t dir;     // D2Dir
    uint16_t pad;
};

enum TemplateKind : uint8_t {
    TPL_T6_D2xD2_PM_D1    = 0,  // q(le2)*m(le2) +- r(le1)  [<=6 ops]
    TPL_T7A_D3xD2_PM_D1   = 1,  // q(D3)*m(le2)  +- r(le1)  [<=7 ops]
    TPL_T7A_D3xD2_PM_D2   = 2,  // q(D3)*m(le2)  +- r(le2)  [<=8..9 ops]
    TPL_T7A_D2xD2_PM_D3   = 3,  // q(le2)*m(le2) +- r(D3)   [<=8 ops]
    TPL_T7B_D3xD1_PM_D1   = 4,  // q(D3)*u1(le1) +- u2(le1) [<=6 ops, exact FastDiv64]
    TPL_T7B_FACTOR_BILIN  = 5,  // (w1(D2)+-w2(D2))*u1(le1) +- u2(le1) [<=7 ops]
    TPL_T8_D3xD3_PM_B     = 6,  // q1(D3)*q2(D3) +- b(B)    [<=8 ops]
    TPL_T8_D3xD3_PM_D1    = 7,  // q1(D3)*q2(D3) +- u(D1)   [<=9 ops]
};

struct SingleHit {
    uint64_t q_val;       // first factor (or w1 for T7B_FACTOR_BILIN)
    uint64_t m_val;       // second factor (or u1 for T7B)
    uint64_t r_val;       // additive remainder (or u2 for T7B)
    uint64_t aux_val;     // w2 for T7B_FACTOR_BILIN (0 otherwise)
    uint16_t target_idx;  // index in targets array
    uint8_t tpl;          // TemplateKind
    uint8_t sign;         // 0 = +, 1 = - (for outer +-r)
    uint8_t aux_sign;     // 0 = w1+w2, 1 = w1-w2, 2 = w2-w1 (for T7B_FACTOR_BILIN)
    uint8_t div_b_idx;    // 255 = direct T; 0..47 = Exact-Div dual T*B[div_b_idx] = expr
    uint8_t est_cost;     // upper bound on private op cost
    uint8_t pad;
};

// Packed value stored alongside uint64_t h in cub::DeviceRadixSort::SortPairs:
//   bits[0..5]   = target_idx (0..63)
//   bit [6]      = sign (0: T = h*M + r, 1: T = h*M - r)
//   bits[7..12]  = div_b_idx (63 = direct T; 0..47 = T*B[div_b_idx])
//   bits[13..14] = r_tier (0=B, 1=D1, 2=D2, 3=D3_bloom)
//   bits[15..34] = m_d2_idx (0..1M-1, index in D2 array, or 0xFFFFF if M in B/D1)
//   bits[35..36] = m_tier (0=B, 1=D1, 2=D2)
//   bits[37..56] = m_small_idx (if m_tier in {0,1})
COSYNTH_HD inline uint64_t pack_hub_val(
    uint32_t target_idx,
    uint32_t sign,
    uint32_t div_b_idx,
    uint32_t r_tier,
    uint32_t m_tier,
    uint32_t m_idx) {
    uint64_t v = 0ULL;
    v |= static_cast<uint64_t>(target_idx & 63U);
    v |= static_cast<uint64_t>(sign & 1U) << 6;
    v |= static_cast<uint64_t>(div_b_idx & 63U) << 7;
    v |= static_cast<uint64_t>(r_tier & 3U) << 13;
    v |= static_cast<uint64_t>(m_tier & 3U) << 15;
    v |= static_cast<uint64_t>(m_idx & 0xFFFFFU) << 17;
    return v;
}

COSYNTH_HD inline void unpack_hub_val(
    uint64_t v,
    uint32_t& target_idx,
    uint32_t& sign,
    uint32_t& div_b_idx,
    uint32_t& r_tier,
    uint32_t& m_tier,
    uint32_t& m_idx) {
    target_idx = static_cast<uint32_t>(v & 63U);
    sign       = static_cast<uint32_t>((v >> 6) & 1U);
    div_b_idx  = static_cast<uint32_t>((v >> 7) & 63U);
    r_tier     = static_cast<uint32_t>((v >> 13) & 3U);
    m_tier     = static_cast<uint32_t>((v >> 15) & 3U);
    m_idx      = static_cast<uint32_t>((v >> 17) & 0xFFFFFU);
}

struct HubEdge {
    uint64_t h_val;       // exact h for this edge (== group.h_val for exact, or h_val +- shift for 1-op shift)
    uint32_t target_idx;
    uint32_t m_idx;
    uint8_t m_tier;       // 0=B, 1=D1, 2=D2
    uint8_t r_tier;       // 0=B, 1=D1, 2=D2, 3=D3
    uint8_t sign;         // 0=+, 1=-
    uint8_t div_b_idx;    // 63=direct, 0..47=exact div by B[div_b_idx]
};

struct HubCollisionGroup {
    uint64_t h_val;
    uint64_t shift_d;     // 0 for exact collision; >0 for 1-op shifted collision (h2 = h1 + shift_d)
    uint8_t h_tier;       // 0=B, 1=D1, 2=D2, 3=D3_bloom, 4=unknown(needs 4-op synth)
    uint8_t num_targets;  // distinct target count >= 2
    uint8_t num_edges;    // edges copied (<= 8)
    uint8_t shift_cost;   // 0 for exact, 0=B / 1=D1 for shifted
    HubEdge edges[8];
};

struct OracleStats {
    size_t bloom_d3_bytes = 0;
    size_t bloom_d2_bytes = 0;
    uint64_t d3_inserts = 0;
    uint32_t num_d1 = 0;
    uint32_t num_d2 = 0;
    uint32_t last_hub_tuples = 0;
    uint32_t last_exact_groups = 0;
    uint32_t last_shifted_groups = 0;
    double last_d3_build_ms = 0.0;
    double last_single_probe_ms = 0.0;
    double last_hub_probe_ms = 0.0;
    double last_hub_sort_ms = 0.0;
    double last_fast_eval_ms = 0.0;
};

struct FastBankEvalResult {
    std::vector<uint8_t> target_cost;  // best fast cost found per target (0..10)
    double elapsed_ms = 0.0;
};

class CosynthOracle {
public:
    CosynthOracle();
    ~CosynthOracle();

    CosynthOracle(const CosynthOracle&) = delete;
    CosynthOracle& operator=(const CosynthOracle&) = delete;

    // Initialize CUDA device and allocate persistent buffers (bloom_d3_mb default 10240 = 10 GiB).
    bool init(int gpu_id, size_t bloom_d3_mb = 10240, size_t bloom_d2_mb = 256);
    void shutdown();

    bool is_initialized() const { return initialized_; }
    std::string device_name() const { return device_name_; }
    size_t free_vram_bytes() const;

    // Load bank B (K <= 48) and value_limit, build D1, D2, exact HT_le2, and D2 Bloom on GPU.
    // If build_d3_bloom is true, also clears and fills the 10 GiB D3 Blocked Bloom on GPU.
    bool set_bank(
        const std::vector<uint64_t>& bank_vals,
        uint64_t value_limit,
        bool build_d3_bloom);

    // Build/fill D3 Blocked Bloom for the currently loaded bank (if not built in set_bank).
    bool build_d3_bloom();

    // Measure empirical Bloom FPR on n_probes random 60-bit values (for unit tests & telemetry).
    double measure_d3_bloom_fpr(uint32_t n_probes, uint64_t seed) const;

    // Access host copies of B, D1, D2 for exact witness reconstruction.
    const std::vector<uint64_t>& bank() const { return h_bank_; }
    const std::vector<D1Entry>& d1() const { return h_d1_; }
    const std::vector<D2Entry>& d2() const { return h_d2_; }
    uint64_t value_limit() const { return value_limit_; }
    const OracleStats& stats() const { return stats_; }

    // Phase 1 Ultra-Fast Bank Evaluator (uses 256 MiB D2 Bloom + HT_le2, NO D3 clear!).
    FastBankEvalResult eval_bank_fast(
        const std::vector<uint64_t>& targets,
        bool include_exact_div = true);

    // Full D3-Bloom High-Density Single-Target Template Probes:
    //   T6: (D2*D2)+-D1, T7A: (D3*D2)+-D1/D2 & (D2*D2)+-D3, T7B: (D2+-D2)*D1+-D1 & D3*D1+-D1,
    //   T8: D3*D3+-B/D1, plus Exact-Div Dual (T*b = expr for b in B).
    std::vector<SingleHit> probe_single_templates(
        const std::vector<uint64_t>& targets,
        bool include_exact_div = true,
        bool include_t7b_factor = true,
        bool include_t8_d3xd3 = true,
        int max_div_b = 16);

    // GPU Multi-Target Backward Hub Collision Engine (cub::DeviceRadixSort::SortPairs):
    //   Emits (h = T_i / M, M in D2, r in D3_bloom), sorts on GPU, extracts exact k>=2
    //   and 1-op shifted (h2 - h1 in B U D1) multi-target hub collision groups.
    std::vector<HubCollisionGroup> find_backward_hub_collisions(
        const std::vector<uint64_t>& targets,
        bool include_exact_div = true,
        bool include_shifted = true,
        int max_div_b = 6,
        uint32_t max_groups_out = 2048);

private:
    struct Impl;
    Impl* impl_ = nullptr;
    bool initialized_ = false;
    int gpu_id_ = 0;
    std::string device_name_;
    uint64_t value_limit_ = 0;
    std::vector<uint64_t> h_bank_;
    std::vector<D1Entry> h_d1_;
    std::vector<D2Entry> h_d2_;
    OracleStats stats_;
};

}  // namespace cosynth
