#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "arith.hpp"

namespace rolling_synth {

inline constexpr int kMaxPool = 48;
inline constexpr int kMaxQueries = 128;
inline constexpr int kMaxD1 = 8192;
inline constexpr int kMaxD2Default = 786432;
inline constexpr int kMaxD2Hard = 917504;
inline constexpr int kMaxBandD2 = 524288;
inline constexpr int kMaxD3Sample = 65536;

// 11 exact cost buckets: 0..9 and >=10, with 8 diverse witness slots per bucket.
inline constexpr int kNumCostBuckets = 11;
inline constexpr int kSlotsPerBucket = 8;
inline constexpr int kMaxHitsPerQuery = kNumCostBuckets * kSlotsPerBucket;  // 88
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
    // 1-step P-peels inside bilinear residue (S in P, cost 0):
    HIT_MQ_PLUS_SR         = 8,   // T = M * Q + (S * R)
    HIT_MQ_MINUS_SR        = 9,   // T = M * Q - (S * R)
    HIT_MQ_PLUS_R_PLUS_S   = 10,  // T = M * Q + (R + S)
    HIT_MQ_PLUS_R_MINUS_S  = 11,  // T = M * Q + (R - S)
    HIT_MQ_MINUS_R_PLUS_S  = 12,  // T = M * Q - (R + S)
    HIT_MQ_MINUS_R_MINUS_S = 13,  // T = M * Q - (R - S)
    HIT_M_SQ_PLUS_R        = 14,  // T = M * (S * Q) + R
    HIT_M_SQ_MINUS_R       = 15,  // T = M * (S * Q) - R
    HIT_M_QPS_PLUS_R       = 16,  // T = M * (Q + S) + R
    HIT_M_QMS_PLUS_R       = 17,  // T = M * (Q - S) + R
    HIT_M_QPS_MINUS_R      = 18,  // T = M * (Q + S) - R
    HIT_M_QMS_MINUS_R      = 19   // T = M * (Q - S) - R
};

enum ProbeSource : uint8_t {
    SRC_P0          = 0,  // Direct P (0 ops)
    SRC_P1          = 1,  // Direct D1 (1 op)
    SRC_P2          = 2,  // Direct D2 (2 ops)
    SRC_P3          = 3,  // Direct D3 (3 ops)
    SRC_P4_DIRECT   = 4,  // Direct MITM: d2 op d1/d2, d3 op p/d1/d2, d3_hi +/- d3 (4..7 ops)
    SRC_P5_BILIN_P  = 5,  // Bilinear q*x +/- r, P3a (T+/-r)/m, P3b (m*T+/-r) with x,m in P (4..8 ops)
    SRC_P5_BILIN_D1 = 6,  // Bilinear q*x +/- r with x in D1 (5..9 ops)
    SRC_P5_BILIN_D2 = 7,  // Bilinear q*x +/- r with x in band D2 (6..10 ops)
    SRC_DELTA       = 8,  // Virtual target-pool delta |T_u - p_near| (assigned by engine)
    SRC_FALLBACK    = 9   // Guaranteed constructive fallback (assigned by engine)
};

inline constexpr int kNumProbeSources = 10;

struct OpStep {
    uint64_t a;
    uint64_t b;
    uint64_t res;
    uint8_t op;
    uint8_t pad[7];
};

struct ResolvedHit {
    uint16_t query_idx;
    uint8_t status;      // 0 = inactive, 1 = verified valid hit, 2 = failed witness (Bloom FP)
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
    bool enable_d3_chain = true;
    bool enable_p5_peel = true;
};

struct PoolEvalStats {
    uint32_t n_p = 0;
    uint32_t n_d1 = 0;
    uint32_t n_d2 = 0;
    uint32_t n_band_d2 = 0;
    uint32_t n_d3_sample = 0;
    uint32_t raw_hits_total = 0;
    uint32_t valid_hits_total = 0;
    uint32_t fp_rejected = 0;
    double ms_clear = 0.0;
    double ms_build = 0.0;
    double ms_probe = 0.0;
    double ms_resolve = 0.0;
    double ms_total = 0.0;
};

struct PoolEvalOutput {
    std::vector<std::vector<ResolvedHit>> hits_by_query;
    PoolEvalStats stats;
};

class RollingGpuOracle {
public:
    explicit RollingGpuOracle(const OracleConfig& cfg);
    ~RollingGpuOracle();

    RollingGpuOracle(const RollingGpuOracle&) = delete;
    RollingGpuOracle& operator=(const RollingGpuOracle&) = delete;

    PoolEvalOutput evaluate_pool(
        const std::vector<uint64_t>& pool_vals,
        const std::vector<uint64_t>& queries,
        const std::vector<uint8_t>& query_base_costs,
        uint64_t value_limit,
        bool deep_rescue = false);

    int bloom_mb() const { return actual_bloom_mb_; }
    const std::string& device_name() const { return device_name_; }

private:
    struct Impl;
    Impl* impl_ = nullptr;
    OracleConfig cfg_;
    int actual_bloom_mb_ = 0;
    std::string device_name_;
};

}  // namespace rolling_synth
