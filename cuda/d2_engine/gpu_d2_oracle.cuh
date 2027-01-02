#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "fast_arith.hpp"

namespace d2_engine {

// Maximum supported pool sizes (easily covers |K| <= 512 and |S1| <= 262144)
inline constexpr int kMaxK = 512;
inline constexpr int kMaxS1 = 262144;
inline constexpr int kMaxVerifiedHits = 2048;

struct S1Entry {
    uint64_t val;
    uint16_t ka;
    uint16_t kb;
    uint8_t op;
    uint8_t pad[3];
};

// Witness for a single value in K U S1 U D2
struct D2Witness {
    uint64_t val;
    uint32_t idx_a;   // index in K (tier 0) or index in S1 (tier 1, tier 2)
    uint16_t idx_b;   // index in K (tier 2 when op_dir <= 5)
    uint8_t tier;     // 0 = K, 1 = S1, 2 = D2
    uint8_t op_dir;   // D2OpDir when tier == 2
};

// Goal type for multi-goal / shifted / exact-division queries
enum GoalKind : uint8_t {
    GOAL_DIRECT    = 0,  // Y = X                   (X = Y)
    GOAL_X_ADD_K   = 1,  // Y = X + K[idx] <= L     (X = Y - K[idx])
    GOAL_X_SUB_K   = 2,  // Y = X - K[idx] > 0      (X = Y + K[idx])
    GOAL_K_SUB_X   = 3,  // Y = K[idx] - X > 0      (X = K[idx] - Y)
    GOAL_X_MUL_K   = 4,  // Y = X * K[idx] <= L     (X = Y / K[idx])
    GOAL_X_DIV_K   = 5,  // Y = X / K[idx] (exact)  (X = Y * K[idx])
    GOAL_X_ADD_S1  = 6,  // Y = X + S1[idx] <= L    (X = Y - S1[idx])
    GOAL_X_SUB_S1  = 7,  // Y = X - S1[idx] > 0     (X = Y + S1[idx])
    GOAL_S1_SUB_X  = 8,  // Y = S1[idx] - X > 0     (X = S1[idx] - Y)
    GOAL_X_MUL_S1  = 9,  // Y = X * S1[idx] <= L    (X = Y / S1[idx])
    GOAL_X_DIV_S1  = 10  // Y = X / S1[idx] (exact) (X = Y * S1[idx])
};

// Which GPU query form produced a verified hit
enum HitForm : uint8_t {
    FORM_3_D2_K          = 1,   // X = d op k (or 2d, d^2)
    FORM_3_S1_S1         = 2,   // X = s1 op s2
    FORM_4_D2_S1         = 3,   // X = d op s
    FORM_4_D2_K_K        = 4,   // X = (d op1 k1) op2 k2
    FORM_4_S1_S1_K       = 5,   // X = (s1 op1 s2) op2 k
    FORM_5_D2_S1_K       = 6,   // X = (d op1 s) op2 k or (d op1 k) op2 s
    FORM_5_D2_D2         = 7,   // X = d1 op d2 (op in +,-,/)
    FORM_5_D2_D2_MUL     = 8,   // X = d1 * d2 (factored)
    FORM_6_S1_S1_D2      = 9,   // X = (s1 * s2) +- d2  (also 4-op/5-op if d2 in K/S1)
    FORM_6_D2_K_D2       = 10,  // X = (d1 * k) +- d2
    FORM_6_GOAL_D2_D2    = 11,  // Y = d1 +- d2 where Y derived from X via GoalKind (6C or D3-A)
    FORM_6_GOAL_D2_MUL   = 12,  // Y = d1 * d2 where Y derived from X via GoalKind (6D)
    FORM_D3_D2_S1_D2     = 13,  // X = (d1 * s1) +- d2 (6-op if d2 in S1 or reuse, else 7-op)
    FORM_7_REM_MITM      = 14,  // X = (s1*s2, d1*k, or d1*s1) +- R where R is 1-5 op GPU rebuild (7-9 op!)
    FORM_7_QUOT_SPLIT    = 15,  // X = q*m +- r (ceiling-safe quotient split) or X = (s1*s2 +- d2)/k
    FORM_JOINT_HUB       = 16,  // 2-target joint hub / shared-helper GPU cone rebuild
    FORM_7_D2_QUOT_NUDGE = 17   // X = d1*d2 +- r (d1,d2 in D2, r in {0} U K U S1 U D2, 100% ceiling-safe)
};

inline constexpr int kMaxHitForms = 20;

// Ceiling-safe Quotient-Split candidate: X = q * m +- r with q >= 2, q * m <= value_limit,
// m in K U S1, r in {0} U K U S1. Smaller q is much easier to rebuild in 3-5 ops!
struct QuotSplitCand {
    uint64_t q;          // quotient >= 2 to solve via GPU D2 oracle
    uint64_t P;          // q * m <= value_limit
    uint64_t r;          // residual |X - P| (0 if exact)
    uint32_t m_idx;      // index in K (m_tier==0) or S1 (m_tier==1)
    uint32_t r_idx;      // index in K (r_tier==0) or S1 (r_tier==1); unused if r_tier==254 (r==0)
    uint8_t m_tier;      // 0 = K, 1 = S1
    uint8_t r_tier;      // 0 = K, 1 = S1, 254 = r==0 (exact)
    uint8_t combine_op;  // OP_ADD (X = P + r) or OP_SUB (X = P - r)
    uint8_t base_ops;    // extra ops beyond q: (m in S1) + (r in S1) + 1 (mul) + (r > 0)
};

// Small remainder candidate collected for free during 6A (S1*S1), 6B (D2*K), and D3-B (D2*S1)
struct SmallRemCand {
    uint64_t R;          // |X - P| > 0
    uint64_t P;          // <= value_limit
    uint64_t d1_val;     // d1 value when kind == 1 (D2*K) or 2 (D2*S1), 0 when kind == 0 (S1*S1)
    uint32_t idx_a;      // s1_idx (kind=0) or d1's s_idx (kind=1,2)
    uint32_t idx_b;      // s2_idx (kind=0), k_mult_idx (kind=1), or s1_mult_idx (kind=2)
    uint16_t d1_k_idx;   // d1's k_idx (kind=1,2)
    uint8_t d1_op_dir;   // d1's op_dir (kind=1,2)
    uint8_t kind;        // 0 = S1*S1, 1 = D2*K, 2 = D2*S1
};

// Verified 2-target joint hub hit returned by query_joint_pair_hubs()
// Represents a shared hub w that closes BOTH X1 and X2:
//   X1 = (w * m1) op1 r1   (or r1 - w*m1 if dir1==1; if m1_tier==0, m1=1 so P1=w)
//   X2 = (w * m2) op2 r2   (or r2 - w*m2 if dir2==1; if m2_tier==0, m2=1 so P2=w)
struct JointPairHit {
    uint8_t mode;        // 1 = w verified in K/S1/D2; 2 = r1,r2 verified in K/S1/D2, w needs 3-5 op GPU solve
    uint8_t m1_tier;     // 0 = 1 (no mul), 1 = K[m1_idx], 2 = S1[m1_idx]
    uint8_t m2_tier;     // 0 = 1 (no mul), 1 = K[m2_idx], 2 = S1[m2_idx]
    uint8_t op1;         // OP_ADD or OP_SUB (unused if r1_wit.tier == 254)
    uint8_t op2;         // OP_ADD or OP_SUB (unused if r2_wit.tier == 254)
    uint8_t dir1;        // 0: P1 op1 r1, 1: r1 - P1
    uint8_t dir2;        // 0: P2 op2 r2, 1: r2 - P2
    uint8_t pad;
    uint32_t m1_idx;
    uint32_t m2_idx;
    uint64_t w_val;
    uint64_t p1_val;     // w * m1 (or w if m1_tier==0)
    uint64_t p2_val;     // w * m2 (or w if m2_tier==0)
    D2Witness w_wit;     // verified witness for w (tier=255 in mode 2)
    D2Witness r1_wit;    // verified witness for r1 (tier=254 if r1 == 0)
    D2Witness r2_wit;    // verified witness for r2 (tier=254 if r2 == 0)
};

// Verified hit returned from GPU (zero Bloom false positives!)
struct VerifiedGpuHit {
    uint8_t form;         // HitForm
    uint8_t goal_kind;    // GoalKind (for GOAL_* or outer k/s step)
    uint8_t combine_op;   // OpCode combining left and right (for D2_D2, S1_S1_D2, etc.)
    uint8_t dir_flag;     // 0: left op right, 1: right op left (for non-commutative - and /)
    uint32_t extra_a;     // extra k or s1 index (form-dependent)
    uint32_t extra_b;     // second extra k or s1 index (form-dependent)
    uint64_t mid_val;     // intermediate value (e.g., Y, s1*s2, d1*k, d1*s1)
    D2Witness w1;         // first verified witness (e.g., d1 or d)
    D2Witness w2;         // second verified witness (e.g., d2, when used; tier=255 if unused)
};

struct GoalSpec {
    uint64_t y_val;
    uint32_t ref_idx;     // index in K or S1
    uint8_t kind;         // GoalKind
    uint8_t pad[3];
};

struct DivisorPairQuery {
    uint64_t a;
    uint64_t b;
    uint64_t y_val;
    uint32_t ref_idx;
    uint8_t goal_kind;    // GoalKind
    uint8_t pad[3];
};

struct GpuOracleConfig {
    int gpu_id = 0;
    int bloom_mb = 128;          // Total Bloom filter VRAM in MiB (16 bits/key in one 32B sector; auto-clamped)
    bool enable_5a = true;       // (d op s) op k and (d op k) op s
    bool enable_6a = true;       // S1*S1 +- D2
    bool enable_6b = true;       // D2*k +- D2
    bool enable_6c = true;       // |X+-k|=d1+-d2 & exact div X*k=d1+-d2
    bool enable_6d = true;       // Factored divisor pair probes (GPU shifted Pollard-Rho!)
    bool enable_d3_lite = true;   // D3-A (S1-nudged D2+-D2) & D3-B (D2*S1 +- (S1 U D2))
    bool enable_rem_mitm = true;  // Two-stage 7-9 op small-remainder MITM for 55-60 bit targets
    bool enable_d3_rems = true;       // Collect ultra-tight remainders R = |X - d1*s1| in D3-B
    bool enable_d2_quot_nudge = true; // GPU T = d1*d2 +- r (d1,d2 in D2, r in {0} U K U S1 U D2)
    bool enable_quot_split = true;    // Ceiling-safe Quotient-Split X = q*m +- r & Exact-Div 6A
    bool enable_joint_hub = true;     // GPU 2-target Dirichlet + shared-D2 joint hub kernels
    int s1s1_window = 64;             // Max half-window around X/A in 6A (auto-scaled for large S1)
    int d2k_neighbors = 2;            // Closest K neighbors per d1 in 6B (bracketing floor/ceil)
    int max_near_goals = 20;          // Max near goals (Y < X/2) in 6C
    int max_big_goals = 256;          // Max big goals (Y >= X/2) in 6C
    int max_d3a_s1_goals = 16;        // Max S1-nudged goals in D3-A
    int max_rem_queries = 28;         // Max smallest remainders to query in Tier 7/8/9 MITM
    int max_quot_queries = 18;        // Max smallest-q Quotient-Split / Exact-Div subqueries per hard target
    int max_dirichlet_m = 32768;      // Max sorted multipliers M in GPU Dirichlet 2-target hub scan
    uint64_t max_6c_probes = 36000000ULL;   // Probe cap for 6C big-tail scan
    uint64_t max_d2_pairs = 20000000ULL;    // Adaptive cap on |S1_d2|*|K| (~55-75M D2 entries in VRAM!)
};

struct GpuBuildStats {
    int n_k = 0;
    int n_s1 = 0;
    uint64_t d2_ops_inserted = 0;
    double memset_ms = 0.0;
    double h2d_ms = 0.0;
    double build_kernel_ms = 0.0;
    double total_build_ms = 0.0;
};

struct GpuQueryStats {
    double q3_ms = 0.0;
    double q4_ms = 0.0;
    double q5_ms = 0.0;
    double q6a_ms = 0.0;
    double q6b_ms = 0.0;
    double q6c_ms = 0.0;
    double q6d_ms = 0.0;
    double qd3_ms = 0.0;
    double q_qnudge_ms = 0.0;
    double witness_ms = 0.0;
    double total_query_ms = 0.0;
    uint32_t raw_bloom_hits = 0;
    uint32_t verified_hits = 0;
    uint32_t tail_d1_count = 0;
};

struct GpuDeviceInfo {
    int device_id = 0;
    std::string name;
    int sm_count = 0;
    int cc_major = 0;
    int cc_minor = 0;
    size_t total_vram_bytes = 0;
    size_t free_vram_bytes = 0;
};

class GpuD2Oracle {
public:
    explicit GpuD2Oracle(const GpuOracleConfig& cfg);
    ~GpuD2Oracle();

    GpuD2Oracle(const GpuD2Oracle&) = delete;
    GpuD2Oracle& operator=(const GpuD2Oracle&) = delete;

    GpuDeviceInfo device_info() const;
    const GpuOracleConfig& config() const;

    // Upload K (sorted ascending) and S1 (sorted ascending, deduplicated) and build D2(K) Bloom filter.
    GpuBuildStats build_d2(
        const std::vector<uint64_t>& K_sorted,
        const std::vector<S1Entry>& S1_sorted,
        uint64_t value_limit);

    // Async 2-phase D2 build so host CPU can run shifted Pollard-Rho concurrently with GPU build_d2!
    void build_d2_launch(
        const std::vector<uint64_t>& K_sorted,
        const std::vector<S1Entry>& S1_sorted,
        uint64_t value_limit);
    GpuBuildStats build_d2_finish();

    // Direct Bloom probe + GPU witness check for unit tests / validation
    std::vector<uint8_t> batch_bloom_probe(const std::vector<uint64_t>& vals);
    std::vector<D2Witness> batch_recover_witnesses(const std::vector<uint64_t>& vals);

    // Standalone batch shifted-factor probe against the already-built GPU D2 Bloom filter.
    GpuQueryStats query_divisor_pairs(
        const std::vector<DivisorPairQuery>& divisor_pairs,
        std::vector<VerifiedGpuHit>& out_hits);

    // Run targeted GPU rebuild queries for target X with budget max_ops (3..7).
    // If stop_after_tier is true, stops launching deeper tiers once a strictly cheaper hit is verified
    // (controlled via max_ops and caller's early-exit strategy).
    // divisor_pairs: pre-factored divisor queries for 5C (GOAL_DIRECT) and 6D (GOAL_X_*_K).
    GpuQueryStats query_target(
        uint64_t X,
        int max_ops,
        bool want_deep_even_if_hit,
        const std::vector<DivisorPairQuery>& divisor_pairs,
        std::vector<VerifiedGpuHit>& out_hits,
        bool collect_small_rems = false);

    // Retrieve top-N smallest remainders R = |X - P| collected during the last query_target().
    void get_small_remainders(std::vector<SmallRemCand>& out, int max_return);

    // Run standalone ceiling-safe GPU D2-Quotient-Nudge (T = d1*d2 +- r) & S1 Quotient-Split
    // collector on the already-built D2(K) Bloom filter.
    GpuQueryStats query_d2_quot_nudge(
        uint64_t X,
        int max_ops,
        bool collect_quot_splits,
        std::vector<VerifiedGpuHit>& out_hits);

    // Retrieve top-N smallest-q ceiling-safe Quotient-Split candidates from the last query.
    void get_quot_splits(std::vector<QuotSplitCand>& out, int max_return);

    // Lightweight 6A-only query (S1*S1 +- D2 = Y) for exact-division X = Y/k and quotient splits.
    GpuQueryStats query_6a_only(
        uint64_t Y,
        std::vector<VerifiedGpuHit>& out_hits);

    // GPU 2-target joint hub oracle on the already-built D2(K) Bloom filter:
    //   1. Dirichlet pair-hub kernel (m1,m2 in K U S1 -> w = round(X1/m1) ~ round(X2/m2))
    //   2. Exhaustive shared-D2 hub kernel (w in D2(K) closing both X1 and X2 via w*m +- r)
    //   3. Exact GPU witness verification (zero false positives).
    GpuQueryStats query_joint_pair_hubs(
        uint64_t X1,
        uint64_t X2,
        bool scan_d2_hubs,
        std::vector<JointPairHit>& out_hits);

private:
    struct Impl;
    Impl* impl_;
};

}  // namespace d2_engine
