#pragma once

// Clean-room RAM-adaptive 256-way radix-partitioned open-addressing Exact D1/D2/D3 table
// for Santa 2026 - The Elf Calculator (JointBasis-D3-Exact).

#include <algorithm>
#include <array>
#include <bit>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace joint_basis_d3 {

__extension__ using u128 = unsigned __int128;
__extension__ using i128 = __int128;

enum Op : uint8_t {
    OP_ADD = 0,
    OP_SUB = 1,
    OP_MUL = 2,
    OP_DIV = 3
};

inline constexpr char op_to_char(Op op) noexcept {
    switch (op) {
        case OP_ADD: return '+';
        case OP_SUB: return '-';
        case OP_MUL: return '*';
        case OP_DIV: return '/';
    }
    return '+';
}

inline constexpr bool char_to_op(char c, Op& out) noexcept {
    switch (c) {
        case '+': out = OP_ADD; return true;
        case '-': out = OP_SUB; return true;
        case '*': out = OP_MUL; return true;
        case '/': out = OP_DIV; return true;
        default: return false;
    }
}

inline int bit_len(uint64_t x) noexcept {
    return static_cast<int>(std::bit_width(x));
}

inline int bit_band_8(uint64_t x) noexcept {
    const int b = bit_len(x);
    if (b <= 8) return 0;
    if (b <= 16) return 1;
    if (b <= 24) return 2;
    if (b <= 32) return 3;
    if (b <= 40) return 4;
    if (b <= 48) return 5;
    if (b <= 56) return 6;
    return 7;
}

inline uint64_t splitmix64(uint64_t x) noexcept {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

inline uint64_t fib_hash64(uint64_t key) noexcept {
    key ^= (key >> 33);
    return key * 11400714819323198485ULL;
}

inline bool eval_op(Op op, uint64_t a, uint64_t b, uint64_t limit, uint64_t& out) noexcept {
    if (a == 0ULL || b == 0ULL || a > limit || b > limit) return false;
    switch (op) {
        case OP_ADD: {
            const u128 s = static_cast<u128>(a) + static_cast<u128>(b);
            if (s > static_cast<u128>(limit)) return false;
            out = static_cast<uint64_t>(s);
            return out >= 1ULL;
        }
        case OP_SUB: {
            if (a <= b) return false;
            out = a - b;
            return out >= 1ULL && out <= limit;
        }
        case OP_MUL: {
            const u128 p = static_cast<u128>(a) * static_cast<u128>(b);
            if (p == 0 || p > static_cast<u128>(limit)) return false;
            out = static_cast<uint64_t>(p);
            return true;
        }
        case OP_DIV: {
            if ((a % b) != 0ULL) return false;
            out = a / b;
            return out >= 1ULL && out <= limit;
        }
    }
    return false;
}

// 2-adic exact unsigned 64-bit divisibility test without hardware division.
struct FastDiv64 {
    uint64_t d = 1ULL;
    uint64_t inv = 1ULL;
    uint64_t max_q = ~0ULL;
    uint64_t mask_tz = 0ULL;
    uint64_t mul_lim = 0ULL;
    uint32_t tz = 0U;
    uint32_t pad = 0U;

    inline bool try_div(uint64_t x, uint64_t& q) const noexcept {
        if ((x & mask_tz) != 0ULL) return false;
        q = (x >> tz) * inv;
        return q <= max_q;
    }
};

inline uint64_t modinv64_odd(uint64_t odd) noexcept {
    uint64_t x = 1ULL;
    for (int i = 0; i < 6; ++i) {
        x *= (2ULL - odd * x);
    }
    return x;
}

inline FastDiv64 make_fast_div64(uint64_t d, uint64_t value_limit) noexcept {
    FastDiv64 fd{};
    fd.d = d;
    if (d == 0ULL) {
        fd.inv = 0ULL;
        fd.max_q = 0ULL;
        fd.mul_lim = 0ULL;
        return fd;
    }
    uint32_t tz = static_cast<uint32_t>(std::countr_zero(d));
    uint64_t odd = d >> tz;
    fd.tz = tz;
    fd.mask_tz = (tz == 0U) ? 0ULL : ((uint64_t{1} << tz) - 1ULL);
    fd.inv = modinv64_odd(odd);
    fd.max_q = (~uint64_t{0}) / odd;
    fd.mul_lim = value_limit / d;
    return fd;
}

// Straight-line value-based arithmetic step.
struct StepOp {
    Op op = OP_ADD;
    uint64_t a = 0ULL;
    uint64_t b = 0ULL;
    uint64_t out = 0ULL;
};

// RAM detection helpers (reads /proc/meminfo and cgroup v1/v2 limits).
struct HostMemoryInfo {
    uint64_t mem_available_bytes = 0ULL;
    uint64_t cgroup_avail_bytes = 0ULL;
    uint64_t effective_avail_bytes = 0ULL;
};

inline bool read_u64_file(const std::string& path, uint64_t& out) {
    std::ifstream in(path);
    if (!in) return false;
    std::string tok;
    if (!(in >> tok)) return false;
    if (tok == "max" || tok.empty() || !std::isdigit(static_cast<unsigned char>(tok[0]))) {
        return false;
    }
    try {
        out = std::stoull(tok);
        return true;
    } catch (...) {
        return false;
    }
}

inline HostMemoryInfo detect_host_memory() {
    HostMemoryInfo info{};
    {
        std::ifstream in("/proc/meminfo");
        std::string line;
        uint64_t mem_free_kb = 0ULL;
        while (std::getline(in, line)) {
            if (line.rfind("MemAvailable:", 0) == 0) {
                std::istringstream iss(line.substr(13));
                uint64_t kb = 0ULL;
                if (iss >> kb) info.mem_available_bytes = kb * 1024ULL;
            } else if (line.rfind("MemFree:", 0) == 0) {
                std::istringstream iss(line.substr(8));
                uint64_t kb = 0ULL;
                if (iss >> kb) mem_free_kb = kb;
            }
        }
        if (info.mem_available_bytes == 0ULL && mem_free_kb > 0ULL) {
            info.mem_available_bytes = mem_free_kb * 1024ULL;
        }
    }
    // Check cgroup v2 first, then cgroup v1.
    uint64_t cg_max = 0ULL;
    uint64_t cg_cur = 0ULL;
    if (read_u64_file("/sys/fs/cgroup/memory.max", cg_max) &&
        read_u64_file("/sys/fs/cgroup/memory.current", cg_cur)) {
        if (cg_max < (uint64_t{1} << 50) && cg_max > cg_cur) {
            info.cgroup_avail_bytes = cg_max - cg_cur;
        }
    } else if (read_u64_file("/sys/fs/cgroup/memory/memory.limit_in_bytes", cg_max) &&
               read_u64_file("/sys/fs/cgroup/memory/memory.usage_in_bytes", cg_cur)) {
        if (cg_max < (uint64_t{1} << 50) && cg_max > cg_cur) {
            info.cgroup_avail_bytes = cg_max - cg_cur;
        }
    }

    uint64_t eff = info.mem_available_bytes;
    if (info.cgroup_avail_bytes > 0ULL) {
        eff = (eff == 0ULL) ? info.cgroup_avail_bytes : std::min(eff, info.cgroup_avail_bytes);
    }
    if (eff == 0ULL) {
        eff = uint64_t{4} << 30;  // conservative 4 GiB fallback if /proc unavailable
    }
    info.effective_avail_bytes = eff;
    return info;
}

inline uint64_t parse_ram_budget_bytes(
    const std::string& ram_gb_spec,
    uint64_t max_auto_cap_bytes = (uint64_t{240} << 30),
    HostMemoryInfo* out_info = nullptr) {
    HostMemoryInfo info = detect_host_memory();
    if (out_info != nullptr) *out_info = info;

    constexpr uint64_t kMinBudget = uint64_t{16} << 20;  // 16 MiB floor
    const uint64_t auto_budget = std::min<uint64_t>(
        static_cast<uint64_t>(static_cast<double>(info.effective_avail_bytes) * 0.65),
        max_auto_cap_bytes);

    std::string trimmed;
    for (char c : ram_gb_spec) {
        if (!std::isspace(static_cast<unsigned char>(c))) {
            trimmed.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
        }
    }
    if (trimmed.empty() || trimmed == "auto") {
        return std::max(kMinBudget, auto_budget);
    }
    double gb = 0.0;
    try {
        gb = std::stod(trimmed);
    } catch (...) {
        return std::max(kMinBudget, auto_budget);
    }
    if (!(gb > 0.0)) {
        return std::max(kMinBudget, auto_budget);
    }
    const uint64_t req_bytes = static_cast<uint64_t>(gb * static_cast<double>(uint64_t{1} << 30));
    const uint64_t safe_cap = static_cast<uint64_t>(static_cast<double>(info.effective_avail_bytes) * 0.80);
    return std::max(kMinBudget, std::min(req_bytes, std::max(kMinBudget, safe_cap)));
}

// ============================================================================
// Compact 64-bit Unambiguous Recipe Packing for D0 / D1 / D2 / D3
// ============================================================================
// Layout of packed uint64_t recipe:
//   bits [0..1]   : depth (0 = K, 1 = D1, 2 = D2, 3 = D3)
//   bits [2..3]   : kind
//       depth 0: idx_a = K index [8..23]
//       depth 1: op [4..5], a = K index [8..23], b = K index [24..39]
//       depth 2:
//         kind 0 (D1 op K / K op D1): op [4..5], swap [6], d1_idx [8..31], k_idx [32..47]
//         kind 1 (D1 op D1 self-op):  op [4..5], d1_idx [8..31]
//       depth 3:
//         kind 0 (D2 op K / K op D2): op [4..5], swap [6], d2_idx [8..35], k_idx [36..51]
//         kind 1 (D1 op D1 distinct): op [4..5], d1_a [8..31], d1_b [32..55]
//         kind 2 (D2 op D2 self-op):  op [4..5], d2_idx [8..35]

namespace recipe_pack {

inline constexpr uint64_t make_d0(uint32_t k_idx) noexcept {
    return (static_cast<uint64_t>(k_idx & 0xFFFFU) << 8);
}

inline constexpr uint64_t make_d1(Op op, uint32_t ka, uint32_t kb) noexcept {
    return 1ULL
         | (static_cast<uint64_t>(static_cast<uint8_t>(op) & 3U) << 4)
         | (static_cast<uint64_t>(ka & 0xFFFFU) << 8)
         | (static_cast<uint64_t>(kb & 0xFFFFU) << 24);
}

inline constexpr uint64_t make_d2_k(Op op, bool swap, uint32_t d1_idx, uint32_t k_idx) noexcept {
    return 2ULL
         | (static_cast<uint64_t>(static_cast<uint8_t>(op) & 3U) << 4)
         | (static_cast<uint64_t>(swap ? 1U : 0U) << 6)
         | (static_cast<uint64_t>(d1_idx & 0xFFFFFFU) << 8)
         | (static_cast<uint64_t>(k_idx & 0xFFFFU) << 32);
}

inline constexpr uint64_t make_d2_self(Op op, uint32_t d1_idx) noexcept {
    return 2ULL
         | (uint64_t{1} << 2)
         | (static_cast<uint64_t>(static_cast<uint8_t>(op) & 3U) << 4)
         | (static_cast<uint64_t>(d1_idx & 0xFFFFFFU) << 8);
}

inline constexpr uint64_t make_d3_d2k(Op op, bool swap, uint32_t d2_idx, uint32_t k_idx) noexcept {
    return 3ULL
         | (static_cast<uint64_t>(static_cast<uint8_t>(op) & 3U) << 4)
         | (static_cast<uint64_t>(swap ? 1U : 0U) << 6)
         | (static_cast<uint64_t>(d2_idx & 0xFFFFFFFU) << 8)
         | (static_cast<uint64_t>(k_idx & 0xFFFFU) << 36);
}

inline constexpr uint64_t make_d3_d1d1(Op op, uint32_t d1_a, uint32_t d1_b) noexcept {
    return 3ULL
         | (uint64_t{1} << 2)
         | (static_cast<uint64_t>(static_cast<uint8_t>(op) & 3U) << 4)
         | (static_cast<uint64_t>(d1_a & 0xFFFFFFU) << 8)
         | (static_cast<uint64_t>(d1_b & 0xFFFFFFU) << 32);
}

inline constexpr uint64_t make_d3_d2self(Op op, uint32_t d2_idx) noexcept {
    return 3ULL
         | (uint64_t{2} << 2)
         | (static_cast<uint64_t>(static_cast<uint8_t>(op) & 3U) << 4)
         | (static_cast<uint64_t>(d2_idx & 0xFFFFFFFU) << 8);
}

inline constexpr uint8_t depth(uint64_t r) noexcept { return static_cast<uint8_t>(r & 3ULL); }
inline constexpr uint8_t kind(uint64_t r) noexcept { return static_cast<uint8_t>((r >> 2) & 3ULL); }
inline constexpr Op op(uint64_t r) noexcept { return static_cast<Op>((r >> 4) & 3ULL); }
inline constexpr bool swap_flag(uint64_t r) noexcept { return ((r >> 6) & 1ULL) != 0ULL; }

}  // namespace recipe_pack

struct D1Entry {
    uint64_t val = 0ULL;
    uint16_t ka = 0U;
    uint16_t kb = 0U;
    uint8_t op = 0U;
    uint8_t pad0 = 0U;
    uint16_t pad1 = 0U;
};

struct D2Entry {
    uint64_t val = 0ULL;
    uint32_t d1_idx = 0U;
    uint16_t k_idx = 0U;
    uint8_t op = 0U;
    uint8_t flags = 0U;  // bit 0: swap (K op D1), bit 1: self (D1 op D1)
};

struct TableSlot {
    uint64_t key = 0ULL;
    uint64_t recipe = 0ULL;
};

static_assert(sizeof(TableSlot) == 16, "TableSlot must be exactly 16 bytes");

struct ExactD3BuildStats {
    std::size_t pool_size = 0U;
    std::size_t d1_count = 0U;
    std::size_t d2_count = 0U;
    std::size_t d3_count = 0U;
    std::size_t total_entries = 0U;
    std::size_t table_capacity = 0U;
    uint64_t table_bytes = 0ULL;
    double load_factor = 0.0;
    double build_time_sec = 0.0;
    bool d3_complete = false;
    bool d3_capped = false;
};

// ============================================================================
// 256-Way Radix-Partitioned Lock-Free Open-Addressing Exact D1/D2/D3 Table
// ============================================================================
class ExactD3Table {
public:
    static constexpr std::size_t kPartitions = 256U;
    static constexpr double kMaxLoadFactor = 0.65;

    ExactD3Table() = default;

    void clear() {
        slots_.clear();
        slots_.shrink_to_fit();
        pool_.clear();
        d1_entries_.clear();
        d2_entries_.clear();
        for (auto& bv : d1_by_bitlen_) bv.clear();
        for (auto& bv : d2_by_bitlen_) bv.clear();
        part_counts_.fill(0U);
        cap_ = 0U;
        cap_bits_ = 0U;
        part_size_ = 0U;
        part_mask_ = 0U;
        max_part_fill_ = 0U;
        value_limit_ = 0ULL;
        stats_ = ExactD3BuildStats{};
    }

    // Build exact D0 + D1 + D2 + (RAM-adaptive) D3 table from pool K.
    // All arithmetic is strictly checked in [1, value_limit] with 128-bit overflow guards.
    void build(
        const std::vector<uint64_t>& raw_pool,
        uint64_t value_limit,
        uint64_t ram_budget_bytes,
        bool build_d3 = true,
        int num_threads = 0,
        std::size_t max_d2_entries = 4000000U) {
        const auto t_build0 = std::chrono::steady_clock::now();
        value_limit_ = value_limit;
        for (auto& bv : d1_by_bitlen_) bv.clear();
        for (auto& bv : d2_by_bitlen_) bv.clear();
        pool_.clear();
        pool_.reserve(raw_pool.size());
        for (uint64_t v : raw_pool) {
            if (v >= 1ULL && v <= value_limit) pool_.push_back(v);
        }
        std::sort(pool_.begin(), pool_.end());
        pool_.erase(std::unique(pool_.begin(), pool_.end()), pool_.end());
        if (pool_.size() > 65535U) {
            pool_.resize(65535U);
        }

        const int threads = resolve_threads(num_threads);
        const std::size_t K = pool_.size();

        // Pre-estimate needed capacity so we never waste RAM on tiny pools, while scaling up to ram_budget_bytes.
        const uint64_t est_d1 = (K * (K + 1U)) * 2ULL + 16ULL;
        const uint64_t est_d2 = std::min<uint64_t>(est_d1 * K * 3ULL + 64ULL, max_d2_entries);
        const uint64_t est_d3 = build_d3 ? (est_d2 * std::min<uint64_t>(K, 64ULL) * 2ULL + est_d1 * est_d1 / 2ULL) : 0ULL;
        const uint64_t desired_entries = std::max<uint64_t>(1024ULL, K + est_d1 + est_d2 + est_d3);
        const uint64_t desired_slots = static_cast<uint64_t>(static_cast<double>(desired_entries) / kMaxLoadFactor) + 512ULL;

        // Reserve space for D1/D2 metadata (~16 bytes/entry) outside flat table slots.
        const uint64_t meta_reserve = (est_d1 + std::min<uint64_t>(est_d2, max_d2_entries)) * 16ULL + (uint64_t{8} << 20);
        const uint64_t table_budget = (ram_budget_bytes > meta_reserve + (uint64_t{4} << 20))
                                          ? (ram_budget_bytes - meta_reserve)
                                          : std::max<uint64_t>(uint64_t{4} << 20, ram_budget_bytes / 2ULL);
        const uint64_t max_slots_by_ram = table_budget / sizeof(TableSlot);

        uint64_t target_slots = std::min(desired_slots, max_slots_by_ram);
        std::size_t cap = 512U;  // >= 256 partitions * 2 slots/partition
        uint32_t bits = 9U;
        while ((cap << 1U) <= target_slots && bits < 35U) {
            cap <<= 1U;
            ++bits;
        }
        allocate_table(cap, bits);

        d1_entries_.clear();
        d2_entries_.clear();
        stats_ = ExactD3BuildStats{};
        stats_.pool_size = K;
        stats_.table_capacity = cap_;
        stats_.table_bytes = static_cast<uint64_t>(cap_) * sizeof(TableSlot);

        if (K == 0U) return;

        // Precompute FastDiv64 for pool elements (exact division speedup).
        std::vector<FastDiv64> pool_fdiv(K);
        for (std::size_t i = 0; i < K; ++i) {
            pool_fdiv[i] = make_fast_div64(pool_[i], value_limit_);
        }

        // ---- Level 0: Pool K ----
        for (std::size_t i = 0; i < K; ++i) {
            insert_single_unchecked(pool_[i], recipe_pack::make_d0(static_cast<uint32_t>(i)));
        }

        // ---- Level 1: Exact D1(K) ----
        d1_entries_.reserve(static_cast<std::size_t>(std::min<uint64_t>(est_d1, 262144ULL)));
        for (std::size_t i = 0; i < K; ++i) {
            const uint64_t a = pool_[i];
            for (std::size_t j = i; j < K; ++j) {
                const uint64_t b = pool_[j];
                uint64_t out = 0ULL;
                if (eval_op(OP_ADD, a, b, value_limit_, out)) {
                    try_record_d1(out, OP_ADD, static_cast<uint16_t>(i), static_cast<uint16_t>(j));
                }
                if (eval_op(OP_MUL, a, b, value_limit_, out)) {
                    try_record_d1(out, OP_MUL, static_cast<uint16_t>(i), static_cast<uint16_t>(j));
                }
                if (b > a) {
                    out = b - a;
                    if (out >= 1ULL && out <= value_limit_) {
                        try_record_d1(out, OP_SUB, static_cast<uint16_t>(j), static_cast<uint16_t>(i));
                    }
                } else if (a > b) {
                    out = a - b;
                    if (out >= 1ULL && out <= value_limit_) {
                        try_record_d1(out, OP_SUB, static_cast<uint16_t>(i), static_cast<uint16_t>(j));
                    }
                }
                if (pool_fdiv[i].try_div(b, out) && out >= 1ULL && out <= value_limit_) {
                    try_record_d1(out, OP_DIV, static_cast<uint16_t>(j), static_cast<uint16_t>(i));
                }
                if (i != j && pool_fdiv[j].try_div(a, out) && out >= 1ULL && out <= value_limit_) {
                    try_record_d1(out, OP_DIV, static_cast<uint16_t>(i), static_cast<uint16_t>(j));
                }
            }
        }
        stats_.d1_count = d1_entries_.size();

        // ---- Level 2: Exact D2(K) (parallel radix-partitioned insertion + exact D2Entry recording) ----
        build_d2_parallel(pool_fdiv, threads, max_d2_entries);
        stats_.d2_count = d2_entries_.size();

        // Pre-index D1 and D2 entries by exact bit-length [1..64] for O(1) sqrt(T)-band divisor slicing
        for (std::size_t i = 0; i < d1_entries_.size(); ++i) {
            const int b = bit_len(d1_entries_[i].val);
            if (b >= 1 && b <= 64) {
                d1_by_bitlen_[static_cast<std::size_t>(b)].push_back(static_cast<uint32_t>(i));
            }
        }
        for (std::size_t i = 0; i < d2_entries_.size(); ++i) {
            const int b = bit_len(d2_entries_[i].val);
            if (b >= 1 && b <= 64) {
                d2_by_bitlen_[static_cast<std::size_t>(b)].push_back(static_cast<uint32_t>(i));
            }
        }

        // ---- Level 3: Exact D3(K) (streaming 256-way radix-partitioned parallel insertion) ----
        if (build_d3 && !d2_entries_.empty()) {
            build_d3_parallel(pool_fdiv, threads);
        } else {
            stats_.d3_complete = !build_d3;
        }

        std::size_t total = 0U;
        for (std::size_t p = 0; p < kPartitions; ++p) total += part_counts_[p];
        stats_.total_entries = total;
        stats_.d3_count = (total > (K + stats_.d1_count + stats_.d2_count))
                              ? (total - (K + stats_.d1_count + stats_.d2_count))
                              : 0U;
        stats_.load_factor = (cap_ > 0U) ? (static_cast<double>(total) / static_cast<double>(cap_)) : 0.0;
        stats_.build_time_sec =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - t_build0).count();
    }

    // Lock-free O(1) lookup. Returns true and fills out_recipe (minimum depth 0..3).
    inline bool find(uint64_t key, uint64_t& out_recipe) const noexcept {
        if (key == 0ULL || cap_ == 0U) return false;
        const uint64_t h = fib_hash64(key);
        const std::size_t part = static_cast<std::size_t>(h >> 56);
        const std::size_t base = part * part_size_;
        std::size_t off = static_cast<std::size_t>(h >> (64U - cap_bits_)) & part_mask_;
        while (true) {
            const TableSlot& sl = slots_[base + off];
            if (sl.key == key) {
                out_recipe = sl.recipe;
                return true;
            }
            if (sl.key == 0ULL) return false;
            off = (off + 1U) & part_mask_;
        }
    }

    inline bool contains(uint64_t key) const noexcept {
        uint64_t dummy = 0ULL;
        return find(key, dummy);
    }

    inline int depth_of(uint64_t key) const noexcept {
        uint64_t r = 0ULL;
        if (!find(key, r)) return -1;
        return static_cast<int>(recipe_pack::depth(r));
    }

    // ---- O(1) Leaf Provenance Filter for Puzzle-Level Cached ExactD3Table ----
    // When pool_ripped is empty, all pool entries are allowed (zero-overhead pass-through).
    inline bool pool_index_ripped(std::size_t k_idx, const std::vector<uint8_t>& pool_ripped) const noexcept {
        if (pool_ripped.empty()) return false;
        if (k_idx >= pool_ripped.size()) return true;
        return pool_ripped[k_idx] != 0U;
    }

    inline bool d1_allowed(uint32_t d1_idx, const std::vector<uint8_t>& pool_ripped) const noexcept {
        if (pool_ripped.empty()) return d1_idx < d1_entries_.size();
        if (d1_idx >= d1_entries_.size()) return false;
        const D1Entry& e = d1_entries_[d1_idx];
        return !pool_index_ripped(e.ka, pool_ripped) && !pool_index_ripped(e.kb, pool_ripped);
    }

    inline bool d2_allowed(uint32_t d2_idx, const std::vector<uint8_t>& pool_ripped) const noexcept {
        if (pool_ripped.empty()) return d2_idx < d2_entries_.size();
        if (d2_idx >= d2_entries_.size()) return false;
        const D2Entry& e = d2_entries_[d2_idx];
        if (!d1_allowed(e.d1_idx, pool_ripped)) return false;
        if ((e.flags & 2U) == 0U && pool_index_ripped(e.k_idx, pool_ripped)) return false;
        return true;
    }

    inline bool recipe_allowed(uint64_t r, const std::vector<uint8_t>& pool_ripped) const noexcept {
        if (pool_ripped.empty()) return true;
        const uint8_t d = recipe_pack::depth(r);
        if (d == 0U) {
            const std::size_t k0 = static_cast<std::size_t>((r >> 8) & 0xFFFFULL);
            return !pool_index_ripped(k0, pool_ripped);
        }
        if (d == 1U) {
            const std::size_t ka = static_cast<std::size_t>((r >> 8) & 0xFFFFULL);
            const std::size_t kb = static_cast<std::size_t>((r >> 24) & 0xFFFFULL);
            return !pool_index_ripped(ka, pool_ripped) && !pool_index_ripped(kb, pool_ripped);
        }
        if (d == 2U) {
            const uint8_t knd = recipe_pack::kind(r);
            const uint32_t d1_idx = static_cast<uint32_t>((r >> 8) & 0xFFFFFFULL);
            if (!d1_allowed(d1_idx, pool_ripped)) return false;
            if (knd == 0U) {
                const std::size_t ki = static_cast<std::size_t>((r >> 32) & 0xFFFFULL);
                return !pool_index_ripped(ki, pool_ripped);
            }
            return (knd == 1U);
        }
        // d == 3
        const uint8_t knd = recipe_pack::kind(r);
        if (knd == 0U) {
            const uint32_t d2_idx = static_cast<uint32_t>((r >> 8) & 0xFFFFFFFULL);
            const std::size_t ki = static_cast<std::size_t>((r >> 36) & 0xFFFFULL);
            return d2_allowed(d2_idx, pool_ripped) && !pool_index_ripped(ki, pool_ripped);
        }
        if (knd == 1U) {
            const uint32_t d1_a = static_cast<uint32_t>((r >> 8) & 0xFFFFFFULL);
            const uint32_t d1_b = static_cast<uint32_t>((r >> 32) & 0xFFFFFFULL);
            return d1_allowed(d1_a, pool_ripped) && d1_allowed(d1_b, pool_ripped);
        }
        if (knd == 2U) {
            const uint32_t d2_idx = static_cast<uint32_t>((r >> 8) & 0xFFFFFFFULL);
            return d2_allowed(d2_idx, pool_ripped);
        }
        return false;
    }

    inline bool find_allowed(
        uint64_t key,
        const std::vector<uint8_t>& pool_ripped,
        uint64_t& out_recipe) const noexcept {
        if (!find(key, out_recipe)) return false;
        return recipe_allowed(out_recipe, pool_ripped);
    }

    inline bool contains_allowed(
        uint64_t key,
        const std::vector<uint8_t>& pool_ripped) const noexcept {
        uint64_t r = 0ULL;
        return find_allowed(key, pool_ripped, r);
    }

    inline int depth_of_allowed(
        uint64_t key,
        const std::vector<uint8_t>& pool_ripped) const noexcept {
        uint64_t r = 0ULL;
        if (!find_allowed(key, pool_ripped, r)) return -1;
        return static_cast<int>(recipe_pack::depth(r));
    }

    bool reconstruct_allowed(
        uint64_t val,
        const std::vector<uint8_t>& pool_ripped,
        std::vector<StepOp>& out_steps) const {
        uint64_t r = 0ULL;
        if (!find_allowed(val, pool_ripped, r)) {
            out_steps.clear();
            return false;
        }
        return reconstruct(val, out_steps);
    }

    // Exact reconstruction of 0..3 straight-line StepOps computing val from pool_.
    // Verifies every step with eval_op and guarantees out_steps ends with val (unless depth == 0).
    bool reconstruct(uint64_t val, std::vector<StepOp>& out_steps) const {
        out_steps.clear();
        uint64_t r = 0ULL;
        if (!find(val, r)) return false;
        const uint8_t d = recipe_pack::depth(r);
        if (d == 0U) return true;

        auto emit_d1 = [&](uint32_t d1_idx) -> bool {
            if (d1_idx >= d1_entries_.size()) return false;
            const D1Entry& e = d1_entries_[d1_idx];
            if (e.ka >= pool_.size() || e.kb >= pool_.size()) return false;
            uint64_t chk = 0ULL;
            if (!eval_op(static_cast<Op>(e.op), pool_[e.ka], pool_[e.kb], value_limit_, chk) || chk != e.val) {
                return false;
            }
            out_steps.push_back(StepOp{static_cast<Op>(e.op), pool_[e.ka], pool_[e.kb], e.val});
            return true;
        };

        auto emit_d2 = [&](uint32_t d2_idx) -> bool {
            if (d2_idx >= d2_entries_.size()) return false;
            const D2Entry& e = d2_entries_[d2_idx];
            if (!emit_d1(e.d1_idx)) return false;
            const uint64_t v1 = d1_entries_[e.d1_idx].val;
            uint64_t lhs = v1;
            uint64_t rhs = v1;
            if ((e.flags & 2U) == 0U) {
                if (e.k_idx >= pool_.size()) return false;
                const uint64_t kv = pool_[e.k_idx];
                if ((e.flags & 1U) != 0U) {
                    lhs = kv;
                    rhs = v1;
                } else {
                    lhs = v1;
                    rhs = kv;
                }
            }
            uint64_t chk = 0ULL;
            if (!eval_op(static_cast<Op>(e.op), lhs, rhs, value_limit_, chk) || chk != e.val) {
                return false;
            }
            out_steps.push_back(StepOp{static_cast<Op>(e.op), lhs, rhs, e.val});
            return true;
        };

        if (d == 1U) {
            const uint32_t ka = static_cast<uint32_t>((r >> 8) & 0xFFFFULL);
            const uint32_t kb = static_cast<uint32_t>((r >> 24) & 0xFFFFULL);
            const Op op = recipe_pack::op(r);
            if (ka >= pool_.size() || kb >= pool_.size()) return false;
            uint64_t chk = 0ULL;
            if (!eval_op(op, pool_[ka], pool_[kb], value_limit_, chk) || chk != val) return false;
            out_steps.push_back(StepOp{op, pool_[ka], pool_[kb], val});
            return true;
        }

        if (d == 2U) {
            const uint8_t knd = recipe_pack::kind(r);
            const Op op = recipe_pack::op(r);
            const uint32_t d1_idx = static_cast<uint32_t>((r >> 8) & 0xFFFFFFULL);
            if (!emit_d1(d1_idx)) return false;
            const uint64_t v1 = d1_entries_[d1_idx].val;
            uint64_t lhs = v1;
            uint64_t rhs = v1;
            if (knd == 0U) {
                const uint32_t ki = static_cast<uint32_t>((r >> 32) & 0xFFFFULL);
                if (ki >= pool_.size()) return false;
                const uint64_t kv = pool_[ki];
                if (recipe_pack::swap_flag(r)) {
                    lhs = kv;
                    rhs = v1;
                } else {
                    lhs = v1;
                    rhs = kv;
                }
            }
            uint64_t chk = 0ULL;
            if (!eval_op(op, lhs, rhs, value_limit_, chk) || chk != val) return false;
            out_steps.push_back(StepOp{op, lhs, rhs, val});
            return true;
        }

        // d == 3U
        const uint8_t knd = recipe_pack::kind(r);
        const Op op = recipe_pack::op(r);
        if (knd == 0U) {
            const uint32_t d2_idx = static_cast<uint32_t>((r >> 8) & 0xFFFFFFFULL);
            const uint32_t ki = static_cast<uint32_t>((r >> 36) & 0xFFFFULL);
            if (ki >= pool_.size() || !emit_d2(d2_idx)) return false;
            const uint64_t v2 = d2_entries_[d2_idx].val;
            const uint64_t kv = pool_[ki];
            const uint64_t lhs = recipe_pack::swap_flag(r) ? kv : v2;
            const uint64_t rhs = recipe_pack::swap_flag(r) ? v2 : kv;
            uint64_t chk = 0ULL;
            if (!eval_op(op, lhs, rhs, value_limit_, chk) || chk != val) return false;
            out_steps.push_back(StepOp{op, lhs, rhs, val});
            return true;
        }
        if (knd == 1U) {
            const uint32_t d1_a = static_cast<uint32_t>((r >> 8) & 0xFFFFFFULL);
            const uint32_t d1_b = static_cast<uint32_t>((r >> 32) & 0xFFFFFFULL);
            if (!emit_d1(d1_a)) return false;
            if (d1_b != d1_a && !emit_d1(d1_b)) return false;
            const uint64_t va = d1_entries_[d1_a].val;
            const uint64_t vb = d1_entries_[d1_b].val;
            uint64_t chk = 0ULL;
            if (!eval_op(op, va, vb, value_limit_, chk) || chk != val) return false;
            out_steps.push_back(StepOp{op, va, vb, val});
            return true;
        }
        if (knd == 2U) {
            const uint32_t d2_idx = static_cast<uint32_t>((r >> 8) & 0xFFFFFFFULL);
            if (!emit_d2(d2_idx)) return false;
            const uint64_t v2 = d2_entries_[d2_idx].val;
            uint64_t chk = 0ULL;
            if (!eval_op(op, v2, v2, value_limit_, chk) || chk != val) return false;
            out_steps.push_back(StepOp{op, v2, v2, val});
            return true;
        }
        return false;
    }

    const std::vector<uint64_t>& pool() const noexcept { return pool_; }
    const std::vector<D1Entry>& d1_entries() const noexcept { return d1_entries_; }
    const std::vector<D2Entry>& d2_entries() const noexcept { return d2_entries_; }
    const std::array<std::vector<uint32_t>, 65>& d1_by_bitlen() const noexcept { return d1_by_bitlen_; }
    const std::array<std::vector<uint32_t>, 65>& d2_by_bitlen() const noexcept { return d2_by_bitlen_; }
    const ExactD3BuildStats& stats() const noexcept { return stats_; }
    uint64_t value_limit() const noexcept { return value_limit_; }
    std::size_t capacity() const noexcept { return cap_; }
    const std::array<std::size_t, kPartitions>& partition_counts() const noexcept { return part_counts_; }

private:
    static int resolve_threads(int requested) noexcept {
        if (requested > 0) return requested;
#ifdef _OPENMP
        return std::max(1, omp_get_max_threads());
#else
        return 1;
#endif
    }

    void allocate_table(std::size_t cap, uint32_t bits) {
        if (slots_.size() != cap) {
            slots_.assign(cap, TableSlot{0ULL, 0ULL});
        } else {
            std::fill(slots_.begin(), slots_.end(), TableSlot{0ULL, 0ULL});
        }
        cap_ = cap;
        cap_bits_ = bits;
        part_size_ = cap_ >> 8;
        part_mask_ = part_size_ - 1U;
        max_part_fill_ = std::max<std::size_t>(1U, static_cast<std::size_t>(static_cast<double>(part_size_) * kMaxLoadFactor));
        if (max_part_fill_ >= part_size_) max_part_fill_ = part_size_ - 1U;
        part_counts_.fill(0U);
    }

    inline bool insert_into_partition(std::size_t part, uint64_t key, uint64_t recipe, uint64_t h) noexcept {
        if (key == 0ULL || part_counts_[part] >= max_part_fill_) return false;
        const std::size_t base = part * part_size_;
        std::size_t off = static_cast<std::size_t>(h >> (64U - cap_bits_)) & part_mask_;
        while (true) {
            TableSlot& sl = slots_[base + off];
            if (sl.key == key) return false;  // keep existing (shallower) recipe
            if (sl.key == 0ULL) {
                sl.key = key;
                sl.recipe = recipe;
                ++part_counts_[part];
                return true;
            }
            off = (off + 1U) & part_mask_;
        }
    }

    inline bool insert_single_unchecked(uint64_t key, uint64_t recipe) noexcept {
        if (key == 0ULL) return false;
        const uint64_t h = fib_hash64(key);
        const std::size_t part = static_cast<std::size_t>(h >> 56);
        return insert_into_partition(part, key, recipe, h);
    }

    inline void try_record_d1(uint64_t out, Op op, uint16_t ka, uint16_t kb) {
        if (d1_entries_.size() >= 0xFFFFFFU) return;
        if (insert_single_unchecked(out, recipe_pack::make_d1(op, ka, kb))) {
            d1_entries_.push_back(D1Entry{out, ka, kb, static_cast<uint8_t>(op), 0U, 0U});
        }
    }

    void build_d2_parallel(
        const std::vector<FastDiv64>& pool_fdiv,
        int threads,
        std::size_t max_d2_entries) {
        const std::size_t K = pool_.size();
        const std::size_t N1 = d1_entries_.size();
        if (N1 == 0U || K == 0U) return;

        struct D2Cand {
            uint64_t val;
            uint64_t recipe;
            uint64_t hash;
        };

        // Process D1 entries in chunks to keep scratch RAM small and cache-hot.
        const std::size_t chunk_d1 = 512U;
        std::vector<std::array<std::vector<D2Cand>, kPartitions>> tbuf(static_cast<std::size_t>(threads));
        std::array<std::vector<D2Entry>, kPartitions> part_new_d2;

        for (std::size_t start = 0; start < N1 && d2_entries_.size() < max_d2_entries; start += chunk_d1) {
            const std::size_t end = std::min(N1, start + chunk_d1);

#ifdef _OPENMP
#pragma omp parallel num_threads(threads)
#endif
            {
                int tid = 0;
#ifdef _OPENMP
                tid = omp_get_thread_num();
#endif
                auto& my_buckets = tbuf[static_cast<std::size_t>(tid)];
                for (std::size_t p = 0; p < kPartitions; ++p) my_buckets[p].clear();

                auto push_d2 = [&](uint64_t v, uint64_t r) {
                    const uint64_t h = fib_hash64(v);
                    const std::size_t p = static_cast<std::size_t>(h >> 56);
                    my_buckets[p].push_back(D2Cand{v, r, h});
                };

#ifdef _OPENMP
#pragma omp for schedule(dynamic, 16)
#endif
                for (int idx_i = static_cast<int>(start); idx_i < static_cast<int>(end); ++idx_i) {
                    const uint32_t d1_idx = static_cast<uint32_t>(idx_i);
                    const uint64_t v1 = d1_entries_[d1_idx].val;
                    uint64_t out = 0ULL;

                    // Self-ops on D1 (2 total ops: D1 + D1, D1 * D1)
                    if (eval_op(OP_ADD, v1, v1, value_limit_, out)) {
                        push_d2(out, recipe_pack::make_d2_self(OP_ADD, d1_idx));
                    }
                    if (eval_op(OP_MUL, v1, v1, value_limit_, out)) {
                        push_d2(out, recipe_pack::make_d2_self(OP_MUL, d1_idx));
                    }

                    // D1 op K and K op D1
                    for (std::size_t ki = 0; ki < K; ++ki) {
                        const uint64_t kv = pool_[ki];
                        const uint32_t k32 = static_cast<uint32_t>(ki);
                        if (eval_op(OP_ADD, v1, kv, value_limit_, out)) {
                            push_d2(out, recipe_pack::make_d2_k(OP_ADD, false, d1_idx, k32));
                        }
                        if (v1 <= pool_fdiv[ki].mul_lim && eval_op(OP_MUL, v1, kv, value_limit_, out)) {
                            push_d2(out, recipe_pack::make_d2_k(OP_MUL, false, d1_idx, k32));
                        }
                        if (v1 > kv) {
                            out = v1 - kv;
                            if (out >= 1ULL && out <= value_limit_) {
                                push_d2(out, recipe_pack::make_d2_k(OP_SUB, false, d1_idx, k32));
                            }
                        } else if (kv > v1) {
                            out = kv - v1;
                            if (out >= 1ULL && out <= value_limit_) {
                                push_d2(out, recipe_pack::make_d2_k(OP_SUB, true, d1_idx, k32));
                            }
                        }
                        if (pool_fdiv[ki].try_div(v1, out) && out >= 1ULL && out <= value_limit_) {
                            push_d2(out, recipe_pack::make_d2_k(OP_DIV, false, d1_idx, k32));
                        }
                        if (v1 >= 2ULL && (kv % v1) == 0ULL) {
                            out = kv / v1;
                            if (out >= 1ULL && out <= value_limit_) {
                                push_d2(out, recipe_pack::make_d2_k(OP_DIV, true, d1_idx, k32));
                            }
                        }
                    }
                }

                // Partition-exclusive insertion (ZERO atomics, ZERO contention).
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 4)
#endif
                for (int p_i = 0; p_i < static_cast<int>(kPartitions); ++p_i) {
                    const std::size_t p = static_cast<std::size_t>(p_i);
                    auto& out_vec = part_new_d2[p];
                    out_vec.clear();
                    for (int t = 0; t < threads; ++t) {
                        for (const auto& c : tbuf[static_cast<std::size_t>(t)][p]) {
                            if (insert_into_partition(p, c.val, c.recipe, c.hash)) {
                                const uint8_t knd = recipe_pack::kind(c.recipe);
                                const uint32_t d1_idx = static_cast<uint32_t>((c.recipe >> 8) & 0xFFFFFFULL);
                                const uint16_t k_idx = (knd == 0U)
                                                           ? static_cast<uint16_t>((c.recipe >> 32) & 0xFFFFULL)
                                                           : uint16_t{0};
                                uint8_t fl = 0U;
                                if (knd == 1U) fl |= 2U;
                                else if (recipe_pack::swap_flag(c.recipe)) fl |= 1U;
                                out_vec.push_back(D2Entry{
                                    c.val, d1_idx, k_idx,
                                    static_cast<uint8_t>(recipe_pack::op(c.recipe)), fl});
                            }
                        }
                    }
                }
            }

            // Collect newly inserted D2 entries deterministically across partitions.
            for (std::size_t p = 0; p < kPartitions; ++p) {
                for (const auto& e : part_new_d2[p]) {
                    if (d2_entries_.size() >= max_d2_entries) break;
                    d2_entries_.push_back(e);
                }
            }
        }
    }

    void build_d3_parallel(const std::vector<FastDiv64>& pool_fdiv, int threads) {
        const std::size_t K = pool_.size();
        const std::size_t N1 = d1_entries_.size();
        const std::size_t N2 = d2_entries_.size();
        if (K == 0U || N2 == 0U) return;

        // Stratify D2 indices across 8 bit-bands and interleave round-robin so even RAM-capped
        // D3 tables preserve rich multi-scale coverage across all bit widths!
        std::array<std::vector<uint32_t>, 8> bands;
        for (std::size_t i = 0; i < N2; ++i) {
            bands[static_cast<std::size_t>(bit_band_8(d2_entries_[i].val))].push_back(static_cast<uint32_t>(i));
        }
        std::vector<uint32_t> d2_order;
        d2_order.reserve(N2);
        std::size_t max_b = 0U;
        for (std::size_t b = 0; b < 8U; ++b) max_b = std::max(max_b, bands[b].size());
        for (std::size_t pos = 0; pos < max_b; ++pos) {
            for (std::size_t b = 0; b < 8U; ++b) {
                if (pos < bands[b].size()) d2_order.push_back(bands[b][pos]);
            }
        }

        struct D3Cand {
            uint64_t val;
            uint64_t recipe;
            uint64_t hash;
        };

        std::vector<std::array<std::vector<D3Cand>, kPartitions>> tbuf(static_cast<std::size_t>(threads));
        const std::size_t max_total_fill = max_part_fill_ * kPartitions;

        auto current_fill = [&]() -> std::size_t {
            std::size_t s = 0U;
            for (std::size_t p = 0; p < kPartitions; ++p) s += part_counts_[p];
            return s;
        };

        auto saturated = [&]() -> bool {
            return current_fill() >= (max_total_fill * 98U) / 100U;
        };

        // Pass 1: D1 op D1 (high-leverage tree products/sums, compact count compared to D2 op K!)
        bool hit_cap = false;
        const std::size_t d1_chunk = 256U;
        for (std::size_t i0 = 0; i0 < N1; i0 += d1_chunk) {
            if (saturated()) {
                hit_cap = true;
                break;
            }
            const std::size_t i1 = std::min(N1, i0 + d1_chunk);

#ifdef _OPENMP
#pragma omp parallel num_threads(threads)
#endif
            {
                int tid = 0;
#ifdef _OPENMP
                tid = omp_get_thread_num();
#endif
                auto& my_buckets = tbuf[static_cast<std::size_t>(tid)];
                for (std::size_t p = 0; p < kPartitions; ++p) my_buckets[p].clear();

                auto push_d3 = [&](uint64_t v, uint64_t r) {
                    const uint64_t h = fib_hash64(v);
                    const std::size_t p = static_cast<std::size_t>(h >> 56);
                    if (part_counts_[p] < max_part_fill_) {
                        my_buckets[p].push_back(D3Cand{v, r, h});
                    }
                };

#ifdef _OPENMP
#pragma omp for schedule(dynamic, 8)
#endif
                for (int ia = static_cast<int>(i0); ia < static_cast<int>(i1); ++ia) {
                    const uint32_t a_idx = static_cast<uint32_t>(ia);
                    const uint64_t va = d1_entries_[a_idx].val;
                    for (std::size_t jb = static_cast<std::size_t>(ia) + 1U; jb < N1; ++jb) {
                        const uint32_t b_idx = static_cast<uint32_t>(jb);
                        const uint64_t vb = d1_entries_[b_idx].val;
                        uint64_t out = 0ULL;
                        if (eval_op(OP_ADD, va, vb, value_limit_, out)) {
                            push_d3(out, recipe_pack::make_d3_d1d1(OP_ADD, a_idx, b_idx));
                        }
                        if (eval_op(OP_MUL, va, vb, value_limit_, out)) {
                            push_d3(out, recipe_pack::make_d3_d1d1(OP_MUL, a_idx, b_idx));
                        }
                        if (va > vb) {
                            out = va - vb;
                            if (out >= 1ULL && out <= value_limit_) {
                                push_d3(out, recipe_pack::make_d3_d1d1(OP_SUB, a_idx, b_idx));
                            }
                        } else if (vb > va) {
                            out = vb - va;
                            if (out >= 1ULL && out <= value_limit_) {
                                push_d3(out, recipe_pack::make_d3_d1d1(OP_SUB, b_idx, a_idx));
                            }
                        }
                    }
                }

#ifdef _OPENMP
#pragma omp for schedule(dynamic, 4)
#endif
                for (int p_i = 0; p_i < static_cast<int>(kPartitions); ++p_i) {
                    const std::size_t p = static_cast<std::size_t>(p_i);
                    for (int t = 0; t < threads; ++t) {
                        if (part_counts_[p] >= max_part_fill_) break;
                        for (const auto& c : tbuf[static_cast<std::size_t>(t)][p]) {
                            if (part_counts_[p] >= max_part_fill_) break;
                            insert_into_partition(p, c.val, c.recipe, c.hash);
                        }
                    }
                }
            }
        }

        // Pass 2: Stratified D2 op K, K op D2, and D2 self-ops.
        const std::size_t d2_chunk = std::max<std::size_t>(512U, 4096U / std::max<std::size_t>(1U, K / 16U));
        for (std::size_t pos = 0; pos < N2; pos += d2_chunk) {
            if (saturated()) {
                hit_cap = true;
                break;
            }
            const std::size_t end = std::min(N2, pos + d2_chunk);

#ifdef _OPENMP
#pragma omp parallel num_threads(threads)
#endif
            {
                int tid = 0;
#ifdef _OPENMP
                tid = omp_get_thread_num();
#endif
                auto& my_buckets = tbuf[static_cast<std::size_t>(tid)];
                for (std::size_t p = 0; p < kPartitions; ++p) my_buckets[p].clear();

                auto push_d3 = [&](uint64_t v, uint64_t r) {
                    const uint64_t h = fib_hash64(v);
                    const std::size_t p = static_cast<std::size_t>(h >> 56);
                    if (part_counts_[p] < max_part_fill_) {
                        my_buckets[p].push_back(D3Cand{v, r, h});
                    }
                };

#ifdef _OPENMP
#pragma omp for schedule(dynamic, 32)
#endif
                for (int oi = static_cast<int>(pos); oi < static_cast<int>(end); ++oi) {
                    const uint32_t d2_idx = d2_order[static_cast<std::size_t>(oi)];
                    const uint64_t v2 = d2_entries_[d2_idx].val;
                    uint64_t out = 0ULL;

                    if (eval_op(OP_ADD, v2, v2, value_limit_, out)) {
                        push_d3(out, recipe_pack::make_d3_d2self(OP_ADD, d2_idx));
                    }
                    if (eval_op(OP_MUL, v2, v2, value_limit_, out)) {
                        push_d3(out, recipe_pack::make_d3_d2self(OP_MUL, d2_idx));
                    }

                    for (std::size_t ki = 0; ki < K; ++ki) {
                        const uint64_t kv = pool_[ki];
                        const uint32_t k32 = static_cast<uint32_t>(ki);
                        if (eval_op(OP_ADD, v2, kv, value_limit_, out)) {
                            push_d3(out, recipe_pack::make_d3_d2k(OP_ADD, false, d2_idx, k32));
                        }
                        if (v2 <= pool_fdiv[ki].mul_lim && eval_op(OP_MUL, v2, kv, value_limit_, out)) {
                            push_d3(out, recipe_pack::make_d3_d2k(OP_MUL, false, d2_idx, k32));
                        }
                        if (v2 > kv) {
                            out = v2 - kv;
                            if (out >= 1ULL && out <= value_limit_) {
                                push_d3(out, recipe_pack::make_d3_d2k(OP_SUB, false, d2_idx, k32));
                            }
                        } else if (kv > v2) {
                            out = kv - v2;
                            if (out >= 1ULL && out <= value_limit_) {
                                push_d3(out, recipe_pack::make_d3_d2k(OP_SUB, true, d2_idx, k32));
                            }
                        }
                        if (pool_fdiv[ki].try_div(v2, out) && out >= 1ULL && out <= value_limit_) {
                            push_d3(out, recipe_pack::make_d3_d2k(OP_DIV, false, d2_idx, k32));
                        }
                    }
                }

#ifdef _OPENMP
#pragma omp for schedule(dynamic, 4)
#endif
                for (int p_i = 0; p_i < static_cast<int>(kPartitions); ++p_i) {
                    const std::size_t p = static_cast<std::size_t>(p_i);
                    for (int t = 0; t < threads; ++t) {
                        if (part_counts_[p] >= max_part_fill_) break;
                        for (const auto& c : tbuf[static_cast<std::size_t>(t)][p]) {
                            if (part_counts_[p] >= max_part_fill_) break;
                            insert_into_partition(p, c.val, c.recipe, c.hash);
                        }
                    }
                }
            }
        }

        stats_.d3_capped = hit_cap;
        stats_.d3_complete = !hit_cap;
    }

    std::vector<TableSlot> slots_;
    std::vector<uint64_t> pool_;
    std::vector<D1Entry> d1_entries_;
    std::vector<D2Entry> d2_entries_;
    std::array<std::vector<uint32_t>, 65> d1_by_bitlen_{};
    std::array<std::vector<uint32_t>, 65> d2_by_bitlen_{};
    std::array<std::size_t, kPartitions> part_counts_{};
    std::size_t cap_ = 0U;
    uint32_t cap_bits_ = 0U;
    std::size_t part_size_ = 0U;
    std::size_t part_mask_ = 0U;
    std::size_t max_part_fill_ = 0U;
    uint64_t value_limit_ = 0ULL;
    ExactD3BuildStats stats_{};
};

}  // namespace joint_basis_d3
