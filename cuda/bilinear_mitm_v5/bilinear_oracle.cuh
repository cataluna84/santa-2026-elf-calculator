#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "arith_utils.hpp"

namespace bilinear_mitm {

// Bank / tier caps (supports both compact |K_local|<=64 D3 windows and full Warm-Start K_kept <=384!)
inline constexpr int kMaxK = 384;
inline constexpr int kMaxD1 = 131072;
inline constexpr int kMaxRawHits = 32768;
inline constexpr int kMaxSmallRems = 256;
inline constexpr int kMaxDivisorQueries = 12288;
inline constexpr int kMaxD1Peels = 64;
inline constexpr int kMaxExactDivGoals = 80;
inline constexpr int kMaxK8ShiftGoals = 128;
inline constexpr uint32_t kMetaNone = 0xFFFFFFFFU;

// v5 Upgrade 3 (GPU Pass C3): Full-DAG Multi-Target Backward Hub Collision caps
inline constexpr int kMaxC3Targets = 24;
inline constexpr uint32_t kMaxC3Tuples = 4194304U;  // 4M (key, val) entries (64 MiB in + 64 MiB out)
inline constexpr uint32_t kMaxC3Hubs = 16384U;      // 8192 priority + 8192 general collided hubs
inline constexpr int kMaxC3HubMembers = 8;

// Exact 32-bit provenance metadata for every entry in sorted_le2 = K U D1 U D2:
//   [31:30] tier   (0 = K, 1 = D1, 2 = D2)
//   [29:27] op_dir (3 bits: D2OpDir 0..7 for tier 2; OpCode 0..3 for tier 1; 0 for tier 0)
//   [26:18] k_idx  (9 bits: 0..511, covers kMaxK = 384)
//   [17:0]  d1_idx (18 bits: 0..262143, covers kMaxD1 = 131072)
#ifdef __CUDACC__
__host__ __device__
#endif
inline uint32_t pack_le2_meta(uint32_t tier, uint32_t op_dir, uint32_t k_idx, uint32_t d1_idx) {
    return ((tier & 0x3U) << 30) |
           ((op_dir & 0x7U) << 27) |
           ((k_idx & 0x1FFU) << 18) |
           (d1_idx & 0x3FFFFU);
}

#ifdef __CUDACC__
__host__ __device__
#endif
inline uint32_t meta_tier(uint32_t m) { return (m >> 30) & 0x3U; }

#ifdef __CUDACC__
__host__ __device__
#endif
inline uint32_t meta_op_dir(uint32_t m) { return (m >> 27) & 0x7U; }

#ifdef __CUDACC__
__host__ __device__
#endif
inline uint32_t meta_k_idx(uint32_t m) { return (m >> 18) & 0x1FFU; }

#ifdef __CUDACC__
__host__ __device__
#endif
inline uint32_t meta_d1_idx(uint32_t m) { return m & 0x3FFFFU; }

struct D1Entry {
    uint64_t val;
    uint16_t ka;
    uint16_t kb;
    uint8_t op;
    uint8_t pad[3];
};

enum KernelId : uint8_t {
    KERN_DIRECT          = 0,  // K0: Direct K/D1/D2/Bloom or B +- C or B * k / B / k
    KERN_BILINEAR        = 1,  // K1: T = A * B +- C (le1 x le1 AND le2 x le2 -> 0 U le2 U Bloom)
    KERN_SCALED_SHIFTED  = 2,  // K2: T = (A * B +- C) / k, T +- k, or 2-op quotient peels
    KERN_CONJUGATE_U     = 3,  // K3: Shared-D1 conjugate T = (u op1 k1)*(u op2 k2) +- C
    KERN_EXACT_DIV       = 4,  // K4: T = Q * C +- D (C in K U D1, D in le2, Q in le2 U Bloom)
    KERN_D2_MULT         = 5,  // K5: Scale-matched D2-multiplier T = Q * M +- R (v5: Dense-K5 + Exact-Div K5 Dual)
    KERN_POLLARD_RHO     = 6,  // K6: Shifted Pollard-Rho divisor pairs
    KERN_D2_ADD_D2       = 7,  // K7: Streaming D2 +- D2
    KERN_D3_D2_D1        = 8,  // K8 (v4): High-density 7-op (D3 * D2) +- D1 (off in v5 lean default)
    KERN_D2_ADD_D2_D1    = 9,  // K9 (v4): High-density 7-op (D2 +- D2) * D1 +- D1 (off in v5 lean default)
    KERN_EXACT_DIV_SCALE = 10, // K10 (v4): Exact-Div Target Scaling T' = T * b (off in v5 lean default)
    kNumKernels          = 11
};

enum K5SubKind : uint8_t {
    K5_SUB_NONE   = 0,  // Non-K5, or K5a (sorted_le2) / K5c (K2 peel)
    K5_SUB_STREAM = 1,  // v5 Upgrade 1: Dense-K5 streamed core/wing probes on T
    K5_SUB_EDIV   = 2   // v5 Upgrade 2: Exact-Div K5 Dual on T' = T * k (OUTER_DIV_K)
};

enum OuterOp : uint8_t {
    OUTER_NONE           = 0,  // T' = T
    OUTER_DIV_K          = 1,  // T' = T * k <= L       => T = T' / k
    OUTER_SUB_K          = 2,  // T' = T + k <= L       => T = T' - k
    OUTER_ADD_K          = 3,  // T' = T - k > 0        => T = T' + k
    OUTER_K_SUB          = 4,  // T' = k - T > 0        => T = k - T'
    OUTER_MUL_K2_ADD_K1  = 5,  // Q  = (T - k1) / k2    => T = Q * k2 + k1
    OUTER_MUL_K2_SUB_K1  = 6,  // Q  = (T + k1) / k2    => T = Q * k2 - k1
    OUTER_K1_SUB_MUL_K2  = 7,  // Q  = (k1 - T) / k2    => T = k1 - Q * k2
    OUTER_D1_PEEL        = 8,  // v4 K9: Q = (T +- r) / m with m,r in K U D1
    OUTER_EXACT_DIV_GOAL = 9   // v4 K10: T' = T*b or |T-k|*b with b in K U D1
};

// Sub-shape tags stored in RawBilinearHit::k_outer_idx2 for KERN_EXACT_DIV_SCALE
enum ExactDivSubShape : uint16_t {
    EDIV_SUB_DIRECT   = 0,  // T' = r_val or B +- r_val
    EDIV_SUB_BILINEAR = 1,  // T' = A * B +- r_val
    EDIV_SUB_QM       = 2   // T' = Q * M +- R (K5 / K8 shape)
};

enum ResidualSource : uint8_t {
    RSRC_ZERO  = 0,  // Exact (r == 0)
    RSRC_LE2   = 1,  // Verified in GPU le2 exact hash table
    RSRC_BLOOM = 2   // Passed GPU 128-bit blocked Bloom (tier 2 = D2 when |K|>64, tier 3 = D3 when |K|<=64)
};

// Reported residual source in VerifiedBilinearCandidate:
//   0 = exact, 1 = le2_ht, 2 = D3_tree, 3 = D3_chain, 4 = D2_bloom
inline constexpr int kNumReportedRsrc = 5;

// Window tag for per-upgrade attribution
enum WindowKind : uint8_t {
    WIN_FULL  = 0,  // Full K_kept (|K|>64 D2 mode, or natural |K|<=64)
    WIN_CORE  = 1,  // W_core: top-reach core bank (<=60)
    WIN_LIVE  = 2,  // W_live: live-at-target-site window (<=60)
    WIN_BAND  = 3,  // W_band: bit-band-matched / recent-ancestor window (<=60)
    WIN_TAIL  = 4,  // W_tail: post-peak low-pressure tail window (<=60)
    WIN_E1E2  = 5,  // W_e1e2: internal backbone cut D3 window (<=60)
    kNumWindowKinds = 6
};

struct RawBilinearHit {
    uint64_t r_val;        // Residual C (K0-K3/K5/K7/K8/K9), Quotient Q (K4), or factor b (K6)
    uint64_t p_val;        // Product A*B (K1-K3), Q*C (K4), Q (K5/K8), factor a (K6), or B (K0/K7/K9)
    uint32_t a_meta;       // A (K1-K3/K6), C (K4), M (K5/K8), or kMetaNone (K0/K7/K9)
    uint32_t b_meta;       // B (K0-K3/K7/K9), D (K4), Q_meta (K5/K8), or kMetaNone (K6)
    uint32_t r_meta;       // Exact meta of C/Q/R/b when in le2_ht/le1_ht, else kMetaNone
    uint16_t k_outer_idx;  // Index in K, or peel/div goal index for OUTER_D1_PEEL / OUTER_EXACT_DIV_GOAL
    uint16_t k_outer_idx2; // Index in K for OUTER_MUL_K2_*, or ExactDivSubShape for KERN_EXACT_DIV_SCALE
    uint8_t kernel_id;     // KernelId
    uint8_t r_src;         // ResidualSource
    uint8_t combine_op;    // OP_ADD, OP_SUB, OP_MUL, OP_DIV
    uint8_t dir_flag;      // 0: P op r, 1: r - P
    uint8_t outer_op;      // OuterOp
    uint8_t est_cost;      // Upper-bound estimated op count
    uint8_t k5_subkind;    // K5SubKind (v5 telemetry: K5_SUB_STREAM / K5_SUB_EDIV)
    uint8_t pad_hit;
};

struct SmallRemRecord {
    uint64_t r_val;
    uint64_t p_val;
    uint32_t a_meta;
    uint32_t b_meta;
    uint8_t combine_op;
    uint8_t dir_flag;
    uint8_t base_cost;
    uint8_t pad;
};

struct DivisorPairQuery {
    uint64_t a;
    uint64_t b;
    uint16_t k_idx;
    uint16_t k_idx2;
    uint8_t outer_op;
    uint8_t extra_cost;
    uint8_t pad[2];
};

// v4 Upgrade 2B: Exact quotient peel Q = (T +- r) / m with m, r in K U D1
struct D1PeelGoal {
    uint64_t Q;           // Exact quotient
    uint32_t m_meta;      // Exact le1 meta for multiplier m (>= 2)
    uint32_t r_meta;      // Exact le1 meta for shift r, or kMetaNone if r == 0
    uint8_t peel_op;      // 0: T=Q*m, 1: T=Q*m+r, 2: T=Q*m-r, 3: T=r-Q*m
    uint8_t extra_cost;   // tier(m) + (peel_op==0 ? 1 : tier(r)+2)
    uint8_t pad[2];
};

// v4 Upgrade 3: First-class exact-division target scaling T' = T * b (or |T - k| * b) <= V_max
struct ExactDivGoal {
    uint64_t T_scaled;    // Scaled sub-target <= value_limit
    uint64_t a_max;       // isqrt(T_scaled) + margin
    uint32_t b_meta;      // Exact le1 meta for divisor b >= 2 (tier 0=K or 1=D1)
    uint16_t shift_k_idx; // 0xFFFF for direct T*b; else K index for |T - k| * b
    uint8_t shift_op;     // 0: T=T'/b, 1: T=(T'/b)+k, 2: T=k-(T'/b)
    uint8_t extra_cost;   // tier(b) + 1 + (shift_op ? 1 : 0)
};

// v4 Upgrade 2A: Shift goal T' = |T +- R| with R in K U D1 for FastDiv64 exact M | T' -> Q in D3
struct K8ShiftGoal {
    uint64_t T_shifted;   // |T +- R|
    uint64_t r_val;       // R value (0 if direct T = Q * M)
    uint32_t r_meta;      // Exact le1 meta for R (or kMetaNone if r_val == 0)
    uint8_t combine_op;   // OP_ADD (T = P + R) or OP_SUB (T = P - R or R - P)
    uint8_t dir_flag;     // 0: P op R, 1: R - P
    uint8_t r_tier;       // 0 or 1
    uint8_t pad;
};

// v5 Upgrade 3 (GPU Pass C3): Collided multi-target backward hub record
struct C3HubMember {
    uint32_t m_meta;      // Exact le2 meta for M_i (tier 0, 1, or 2)
    uint8_t target_idx;   // Index into Pass C3 candidate targets (0..M_t-1)
    uint8_t r_cost;       // 0 if R==0, 0..2 if in le2_ht, bloom_tier if in Bloom
    uint8_t sign;         // 0: T_i = q * M_i + R_i, 1: T_i = q * M_i - R_i
    uint8_t flags;        // bit 0: r_from_bloom, bit 1: r_is_zero
};

struct C3CollidedHub {
    uint64_t q_val;       // Shared collided hub value q >= 2 (not in K_bb)
    uint32_t q_meta;      // Exact le2 meta if q in le2_ht, else kMetaNone
    uint8_t q_in_bloom;   // 1 if q passed bloom_test (and not in le2_ht)
    uint8_t q_est_cost;   // 1..3 if in le2/bloom, else 4
    uint8_t n_members;    // Number of distinct targets stored in members[] (2..kMaxC3HubMembers)
    uint8_t total_k;      // Total distinct targets hit by q
    C3HubMember members[kMaxC3HubMembers];
};

struct C3CollisionResult {
    uint64_t tuples_collected = 0;
    uint32_t collided_hubs_2t = 0;
    uint32_t collided_hubs_3t = 0;
    double collect_ms = 0.0;
    double sort_ms = 0.0;
    double extract_ms = 0.0;
    double total_ms = 0.0;
    std::vector<C3CollidedHub> hubs;
};

struct VerifiedBilinearCandidate {
    uint64_t target = 0;
    uint8_t kernel_id = 0;
    uint8_t r_src = 0;             // 0=exact, 1=le2, 2=D3_tree, 3=D3_chain, 4=D2_bloom
    uint8_t net_ops = 0;           // Exact deduplicated op count = new_vals.size()
    uint8_t shared_d1_saved = 0;   // Ops saved via shared-D1 deduplication
    uint8_t window_kind = WIN_FULL;// WindowKind provenance
    uint8_t k5_subkind = K5_SUB_NONE; // v5 K5SubKind attribution
    bool used_exact_div_scale = false; // True iff OUTER_DIV_K or OUTER_EXACT_DIV_GOAL
    std::vector<uint64_t> new_vals;
};

struct OracleConfig {
    int device_id = 0;
    int bloom_mb = 8192;           // Target VRAM for 128-bit blocked Bloom (8 GiB on T4, >=1536MiB headroom!)
    int max_d1_small_k = 8192;     // Max D1 when |K| <= 64
    int max_d1_large_k = 90000;    // Max D1 when |K| > 64 (auto-scaled to 120000 when alloc_bloom_mb >= 4096)
    int max_le2 = 1048576;         // Max sorted_le2 entries (~12 MB)
    int knn_d2 = 16;               // Nearest B neighbors per A in D2
    int knn_le1 = 48;              // Nearest B neighbors per A in K U D1
    int max_k_scaled = 28;         // Max k multipliers for Kernel 2

    // v5 Upgrade 1: Dense-K5 (~24x denser streamed D2 multiplier probes on full D2)
    int k5_d2_samples = 12582912;  // 12M core [T^0.35, T^0.65] D2 multiplier probes in K5b (v4 was 524k)
    int k5_wing_samples = 2097152; // 2M outer-wing [T^0.28, T^0.35) U (T^0.65, T^0.72] K5b probes (v4 was 262k)
    bool enable_k5_peels = true;   // K5c: Quotient-peel / shifted K5 on top 4 smallest K2 sub-targets

    // v5 Upgrade 2: Exact-Div K5 Dual — probe T' = T * k (k in K, T*k <= limit) via K5 + OUTER_DIV_K
    bool enable_ediv_k5 = true;
    int ediv_k5_k = 8;             // Up to 8 diverse k in K with T*k <= value_limit
    int ediv_k5_samples = 1048576; // 1M streamed D2 multiplier probes per k

    int k7_d2_samples = 393216;    // Streamed near-T / large-scale D2 +- D2 probes in K7
    double pollard_time_cap_ms = 6.0;
    bool enable_async_pollard = true;
    bool enable_d3_bloom = true;
    bool enable_d3_chain = true;
    bool enable_kernel1 = true;
    bool enable_kernel2 = true;
    bool enable_kernel3 = true;
    bool enable_kernel4 = true;
    bool enable_kernel5 = true;
    bool enable_kernel6 = true;
    bool enable_kernel7 = true;
    uint8_t k7_mode = 1;           // 0=off, 1=fast (small-K |K|<=64 capped only), 2=full

    // v4 K8/K9/K10 default OFF in v5 (starts from BM v4-Lean defaults)
    bool enable_kernel8 = false;
    bool enable_kernel9 = false;
    bool enable_kernel10 = false;
    int k8_shift_goals = 96;
    int k9_max_peels = 32;
    int k10_max_k_div = 48;
    int k10_max_d1_div = 16;
    int k10_max_shift_div = 6;
};

enum K7Mode : uint8_t {
    K7_OFF  = 0,
    K7_FAST = 1,
    K7_FULL = 2
};

struct GpuDeviceInfo {
    int device_id = 0;
    std::string name;
    int sm_count = 0;
    int cc_major = 0;
    int cc_minor = 0;
    size_t total_vram_mb = 0;
    size_t free_vram_mb = 0;
    size_t alloc_bloom_mb = 0;
    uint64_t bloom_blocks = 0;
    size_t bloom_bytes = 0;
};

struct BankBuildStats {
    int k_size = 0;
    int d1_size = 0;
    int le2_size = 0;
    int bloom_tier = 0;           // 0=off, 2=D2_bloom (|K|>64), 3=D3_bloom (|K|<=64)
    uint64_t d3_tree_inserted = 0;
    uint64_t d3_chain_inserted = 0;
    uint64_t d2_bloom_inserted = 0;
    double cpu_d1_ms = 0.0;
    double gpu_d2_sort_ms = 0.0;
    double gpu_d3_bloom_ms = 0.0;
    double total_ms = 0.0;
};

struct QueryStats {
    double k0_ms = 0.0;
    double k1_ms = 0.0;
    double k2_ms = 0.0;
    double k3_ms = 0.0;
    double k4_ms = 0.0;
    double k5_ms = 0.0;
    double ediv_k5_ms = 0.0;
    double k6_ms = 0.0;
    double k7_ms = 0.0;
    double k8_ms = 0.0;
    double k9_ms = 0.0;
    double k10_ms = 0.0;
    double cpu_verify_ms = 0.0;
    double total_ms = 0.0;
    uint32_t raw_hits = 0;
    uint32_t d3_bloom_candidates = 0;
    uint32_t d3_false_positives = 0;
    uint32_t verified_hits = 0;
    uint32_t pollard_factors_run = 0;
    uint32_t pollard_pairs_probed = 0;
    uint32_t k9_peels_found = 0;
    uint32_t k10_div_goals = 0;
    uint32_t k5_stream_hits = 0;
    uint32_t ediv_k5_goals = 0;
    uint32_t ediv_k5_hits = 0;
    uint32_t hits_by_kernel[kNumKernels] = {0};
};

// Build deduplicated sorted D1(K) on CPU (excluding values already in K).
void build_d1_cpu(
    const std::vector<uint64_t>& K_sorted,
    uint64_t value_limit,
    std::vector<D1Entry>& out_d1,
    int max_d1 = 90000);

// Pure 64-bit Bloom indexing helper for unit testing arbitrary 8-10+ GiB addressing without 32-bit overflow.
inline void compute_bloom_address_64bit(
    uint64_t val,
    uint64_t bloom_bytes,
    uint64_t& out_block_idx,
    uint64_t& out_byte_offset,
    uint64_t& out_mask_lo,
    uint64_t& out_mask_hi) {
    uint64_t blocks = bloom_bytes / 16ULL;
    bloom_hash128_u64(val, blocks, out_block_idx, out_mask_lo, out_mask_hi);
    out_byte_offset = out_block_idx * 16ULL;
}

class GpuBilinearOracle {
public:
    explicit GpuBilinearOracle(const OracleConfig& cfg);
    ~GpuBilinearOracle();

    GpuBilinearOracle(const GpuBilinearOracle&) = delete;
    GpuBilinearOracle& operator=(const GpuBilinearOracle&) = delete;

    const GpuDeviceInfo& device_info() const { return dev_info_; }
    const OracleConfig& config() const { return cfg_; }

    void reset_pollard_cache();

    BankBuildStats build_bank(
        const std::vector<uint64_t>& K_sorted,
        uint64_t value_limit,
        const std::vector<uint64_t>& prefetch_targets = {},
        uint8_t window_kind = WIN_FULL);

    std::vector<VerifiedBilinearCandidate> query_target(
        uint64_t target,
        int max_cost_budget,
        QueryStats* out_stats = nullptr,
        std::vector<SmallRemRecord>* out_small_rems = nullptr,
        bool fast_hub_only = false);

    // v5 Upgrade 3: GPU Pass C3 multi-target backward hub collision via cub::DeviceRadixSort::SortPairs
    C3CollisionResult collect_c3_bwd_hubs(
        const std::vector<uint64_t>& targets,
        const std::vector<int>& target_excl_costs,
        int samples_per_target);

    // Resolve a value from the currently loaded bank (K, sorted_le2, or Full-D2/D3 Bloom)
    bool resolve_value_from_bank(
        uint64_t val,
        uint32_t known_meta,
        std::vector<uint64_t>& append_new_vals,
        uint8_t* out_rsrc = nullptr) const;

    bool debug_check_le2(uint64_t val, uint32_t& out_meta) const;
    bool debug_check_d3_bloom(uint64_t val) const;

    const std::vector<uint64_t>& host_K() const { return h_K_; }
    const std::vector<D1Entry>& host_D1() const { return h_D1_; }
    const std::vector<uint64_t>& host_le2_vals() const { return h_le2_vals_; }
    const std::vector<uint32_t>& host_le2_meta() const { return h_le2_meta_; }
    uint64_t current_value_limit() const { return value_limit_; }
    int current_bloom_tier() const { return bloom_tier_; }
    uint8_t current_window_kind() const { return current_window_kind_; }

    bool reconstruct_le2_meta(
        uint32_t meta,
        uint64_t& out_val,
        std::vector<uint64_t>& append_new_vals) const;

private:
    OracleConfig cfg_;
    GpuDeviceInfo dev_info_;

    uint64_t value_limit_ = 0;
    int bloom_tier_ = 0;  // 0=off, 2=D2_bloom, 3=D3_bloom
    uint8_t current_window_kind_ = WIN_FULL;
    std::vector<uint64_t> h_K_;
    std::vector<D1Entry> h_D1_;
    std::vector<uint64_t> h_le2_vals_;
    std::vector<uint32_t> h_le2_meta_;
    std::vector<uint64_t> h_le1_vals_;
    std::vector<uint32_t> h_le1_meta_;

    // Per-query host tables for K9 (D1 peels) & K10 (Exact-Div target scaling)
    std::vector<D1PeelGoal> h_d1_peels_;
    std::vector<ExactDivGoal> h_exact_div_goals_;

    FlatU64Map h_K_map_;
    FlatU64Map h_D1_map_;

    std::unordered_map<uint64_t, std::vector<std::pair<uint64_t, uint64_t>>> pollard_cache_;
    std::unordered_map<uint64_t, std::vector<DivisorPairQuery>> prefetched_div_queries_;

    struct DeviceBuffers;
    DeviceBuffers* dev_ = nullptr;

    void init_device();
    void free_device();

    void gather_shifted_divisor_queries(
        uint64_t target,
        const std::vector<uint64_t>& K_vals,
        uint64_t value_limit,
        double time_cap_ms,
        std::vector<DivisorPairQuery>& out_queries,
        uint32_t& out_factors_run,
        std::unordered_map<uint64_t, std::vector<std::pair<uint64_t, uint64_t>>>* local_cache = nullptr);

    bool verify_bloom_value_cpu(
        uint64_t R,
        const uint32_t* pref_d1,
        int n_pref,
        std::vector<uint64_t>& out_seq,
        uint8_t& out_resolved_rsrc,
        int& out_nominal_add) const;

    bool reconstruct_and_verify_hit(
        const RawBilinearHit& hit,
        uint64_t target,
        int max_cost_budget,
        VerifiedBilinearCandidate& out_cand,
        bool& was_bloom_fp) const;
};

int get_cuda_device_count();

}  // namespace bilinear_mitm
