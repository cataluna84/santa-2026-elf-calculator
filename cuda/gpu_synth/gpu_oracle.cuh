#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "arith.hpp"

namespace gpu_synth {

inline constexpr int kMaxBank = 64;
inline constexpr int kMaxTargets = 128;
inline constexpr int kMaxD1 = 8192;
inline constexpr int kMaxD2Default = 650000;
inline constexpr int kMaxD2Hard = 786432;
inline constexpr int kMaxD3Sample = 65536;
// 10 exact cost buckets: 0, 1, 2, 3, 4, 5, 6, 7, 8, >=9 (zero starvation between cost levels!)
inline constexpr int kNumCostBuckets = 10;
inline constexpr int kSlotsPerBucket = 16;
inline constexpr int kMaxHitsPerTarget = kNumCostBuckets * kSlotsPerBucket;  // 160
inline constexpr int kMaxStepsPerHit = 12;

enum HitKind : uint8_t {
    HIT_DIRECT          = 0,  // T = Q
    HIT_Q_OP_U          = 1,  // T = Q op U
    HIT_U_OP_Q          = 2,  // T = U op Q
    HIT_MQ_PLUS_R       = 3,  // T = M * Q + R
    HIT_MQ_MINUS_R      = 4,  // T = M * Q - R
    HIT_Q_PLUS_R_DIV_M  = 5,  // T = (Q + R) / M
    HIT_Q_MINUS_R_DIV_M = 6,  // T = (Q - R) / M
    HIT_R_MINUS_Q_DIV_M = 7   // T = (R - Q) / M
};

enum ProbeSource : uint8_t {
    SRC_P0  = 0,  // Direct & 1-op (B, D1)
    SRC_P1  = 1,  // D2 op D3 direct
    SRC_P2  = 2,  // Bilinear M*Q +/- R (M in B u D1 u D2)
    SRC_P3A = 3,  // Bank-divisor shifted quotient (T +/- R) / m in D3
    SRC_P3B = 4,  // Exact division peel (m*T +/- R) in D3
    SRC_P3C = 5   // Additive D3_sample +/- D3_Bloom
};

struct OpStep {
    uint64_t a;
    uint64_t b;
    uint64_t res;
    uint8_t op;
    uint8_t pad[7];
};

struct ResolvedHit {
    uint16_t target_idx;
    uint8_t status;      // 0 = inactive/skipped, 1 = valid verified hit, 2 = failed witness (true FP)
    uint8_t n_ops;
    uint8_t hit_kind;
    uint8_t probe_src;
    uint8_t pad[2];
    OpStep steps[kMaxStepsPerHit];
};

struct OracleConfig {
    int bloom_mb = 4096;
    int max_d2 = kMaxD2Default;
    int gpu_id = 0;
    bool enable_p3a = true;
    bool enable_p3b = true;
    bool enable_p3c = true;
};

struct BankEvalStats {
    uint32_t n_b = 0;
    uint32_t n_d1 = 0;
    uint32_t n_d2 = 0;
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

}  // namespace gpu_synth
