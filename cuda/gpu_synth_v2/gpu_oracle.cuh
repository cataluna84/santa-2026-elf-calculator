#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "arith.hpp"

namespace gpu_synth_v2 {

inline constexpr int kMaxBank = 64;
inline constexpr int kMaxTargets = 128;
inline constexpr int kMaxD1 = 12288;
inline constexpr int kMaxD2Default = 786432;
inline constexpr int kMaxD2Hard = 1048576;
inline constexpr int kMaxDivD2 = 524288;
inline constexpr int kMaxD3Sample = 65536;

// 11 exact cost buckets: 0..9, >=10, with 20 slots per bucket for witness diversity.
inline constexpr int kNumCostBuckets = 11;
inline constexpr int kSlotsPerBucket = 20;
inline constexpr int kMaxHitsPerTarget = kNumCostBuckets * kSlotsPerBucket;  // 220
inline constexpr int kMaxStepsPerHit = 14;

enum HitKind : uint8_t {
    HIT_DIRECT             = 0,   // T = Q
    HIT_Q_OP_U             = 1,   // T = Q op U
    HIT_U_OP_Q             = 2,   // T = U op Q
    HIT_MQ_PLUS_R          = 3,   // T = M * Q + R
    HIT_MQ_MINUS_R         = 4,   // T = M * Q - R
    HIT_Q_PLUS_R_DIV_M     = 5,   // T = (Q + R) / M
    HIT_Q_MINUS_R_DIV_M    = 6,   // T = (Q - R) / M
    HIT_R_MINUS_Q_DIV_M    = 7,   // T = (R - Q) / M
    // Scaled/shifted residue peels (S in B, cost 0; R in HT or D3 Bloom):
    HIT_MQ_PLUS_SR         = 8,   // T = M * Q + (S * R)
    HIT_MQ_MINUS_SR        = 9,   // T = M * Q - (S * R)
    HIT_MQ_PLUS_R_PLUS_S   = 10,  // T = M * Q + (R + S)
    HIT_MQ_PLUS_R_MINUS_S  = 11,  // T = M * Q + (R - S)
    HIT_MQ_MINUS_R_PLUS_S  = 12,  // T = M * Q - (R + S)
    HIT_MQ_MINUS_R_MINUS_S = 13,  // T = M * Q - (R - S)
    // Symmetric scaled/shifted quotient peels (S in B, cost 0; Q in HT or D3 Bloom):
    HIT_M_SQ_PLUS_R        = 14,  // T = M * (S * Q) + R
    HIT_M_SQ_MINUS_R       = 15,  // T = M * (S * Q) - R
    HIT_M_QPS_PLUS_R       = 16,  // T = M * (Q + S) + R
    HIT_M_QMS_PLUS_R       = 17,  // T = M * (Q - S) + R
    HIT_M_QPS_MINUS_R      = 18,  // T = M * (Q + S) - R
    HIT_M_QMS_MINUS_R      = 19   // T = M * (Q - S) - R
};

enum ProbeSource : uint8_t {
    SRC_P0         = 0,  // Direct & 1-op (B, D1)
    SRC_P1         = 1,  // D2 op D3 direct
    SRC_BILIN_RES  = 2,  // Scale-matched Bilinear Quotient-Residue (q*x +/- r, r==0, scaled/shifted peel)
    SRC_P2_WIDE    = 3,  // Wide-shift B/D1 bilinear
    SRC_P3A        = 4,  // Bank-divisor shifted quotient (T +/- R) / m in D3
    SRC_P3B        = 5,  // Exact division peel (m*T +/- R) in D3
    SRC_P3C        = 6,  // Additive D3_sample +/- D3_Bloom
    SRC_T2T_ANCHOR = 7,  // Target-anchor delta (assigned in compiler)
    SRC_FALLBACK   = 8   // Guaranteed fallback (assigned in compiler)
};

inline constexpr int kNumProbeSources = 9;

struct OpStep {
    uint64_t a;
    uint64_t b;
    uint64_t res;
    uint8_t op;
    uint8_t pad[7];
};

struct ResolvedHit {
    uint16_t target_idx;
    uint8_t status;      // 0 = inactive/skipped, 1 = valid verified hit, 2 = failed witness (FP)
    uint8_t n_ops;
    uint8_t hit_kind;
    uint8_t probe_src;
    uint8_t pad[2];
    OpStep steps[kMaxStepsPerHit];
};

struct OracleConfig {
    int bloom_mb = 2048;
    int max_d2 = kMaxD2Default;
    int gpu_id = 0;
    bool enable_p3a = true;
    bool enable_p3b = true;
    bool enable_p3c = true;
    bool enable_bilin_peel = true;
};

struct BankEvalStats {
    uint32_t n_b = 0;
    uint32_t n_d1 = 0;
    uint32_t n_d2 = 0;
    uint32_t n_div_d2 = 0;
    uint32_t n_d3_sample = 0;
    uint32_t raw_hits_total = 0;
    uint32_t valid_hits_total = 0;
    uint32_t bilin_res_hits = 0;
    uint32_t fp_rejected = 0;
    double ms_clear = 0.0;
    double ms_build = 0.0;
    double ms_probe = 0.0;
    double ms_resolve = 0.0;
    double ms_total = 0.0;
};

struct BankEvalOutput {
    std::vector<std::vector<ResolvedHit>> hits_by_target;
    std::vector<uint64_t> d1_vals;
    std::vector<uint32_t> d1_recs;
    BankEvalStats stats;
};

class GpuOracle {
public:
    explicit GpuOracle(const OracleConfig& cfg);
    ~GpuOracle();

    GpuOracle(const GpuOracle&) = delete;
    GpuOracle& operator=(const GpuOracle&) = delete;

    BankEvalOutput evaluate_bank(
        const std::vector<uint64_t>& bank_vals,
        const std::vector<uint64_t>& targets,
        uint64_t value_limit);

    int bloom_mb() const { return actual_bloom_mb_; }
    const std::string& device_name() const { return device_name_; }

private:
    struct Impl;
    Impl* impl_ = nullptr;
    OracleConfig cfg_;
    int actual_bloom_mb_ = 0;
    std::string device_name_;
};

}  // namespace gpu_synth_v2
