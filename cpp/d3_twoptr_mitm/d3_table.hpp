#pragma once

// Clean-room C++20 Compact Sorted D1 / D2 / D3 Table Builder with Parallel 12-bit LSD Radix Sort
// for Santa 2026 - The Elf Calculator (Wave 44A D3-TwoPointer-MITM).

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace d3_twoptr {

__extension__ using u128 = unsigned __int128;

enum OpCode : uint8_t {
    OP_ADD = 0,
    OP_SUB = 1,
    OP_MUL = 2,
    OP_DIV = 3
};

inline constexpr char op_to_char(uint8_t op) noexcept {
    switch (op) {
        case OP_ADD: return '+';
        case OP_SUB: return '-';
        case OP_MUL: return '*';
        case OP_DIV: return '/';
        default: return '+';
    }
}

inline constexpr uint8_t char_to_op(char c) noexcept {
    switch (c) {
        case '+': return OP_ADD;
        case '-': return OP_SUB;
        case '*': return OP_MUL;
        case '/': return OP_DIV;
        default: return OP_ADD;
    }
}

inline constexpr int bit_len(uint64_t v) noexcept {
    return v == 0ULL ? 0 : (64 - std::countl_zero(v));
}

inline bool eval_op(uint8_t op, uint64_t a, uint64_t b, uint64_t limit, uint64_t& out) noexcept {
    switch (op) {
        case OP_ADD: {
            if (a > limit || b > limit - a) return false;
            out = a + b;
            return out >= 1ULL && out <= limit;
        }
        case OP_SUB: {
            if (a <= b) return false;
            out = a - b;
            return out >= 1ULL && out <= limit;
        }
        case OP_MUL: {
            const u128 p = static_cast<u128>(a) * static_cast<u128>(b);
            if (p < 1U || p > static_cast<u128>(limit)) return false;
            out = static_cast<uint64_t>(p);
            return true;
        }
        case OP_DIV: {
            if (b == 0ULL || (a % b) != 0ULL) return false;
            out = a / b;
            return out >= 1ULL && out <= limit;
        }
        default:
            return false;
    }
}

// Directed binary op encoding for asymmetric (x, y) pairs:
//   0: x + y
//   1: x - y  (requires x > y)
//   2: y - x  (requires y > x)
//   3: x * y
//   4: x / y  (requires x % y == 0)
//   5: y / x  (requires y % x == 0)
enum DirOp : uint8_t {
    DIR_ADD = 0,
    DIR_SUB_XY = 1,
    DIR_SUB_YX = 2,
    DIR_MUL = 3,
    DIR_DIV_XY = 4,
    DIR_DIV_YX = 5
};

struct OpStep {
    uint8_t op = OP_ADD;
    uint64_t a = 0ULL;
    uint64_t b = 0ULL;
    uint64_t out = 0ULL;
};

inline OpStep make_dir_step(uint8_t dir_op, uint64_t x, uint64_t y, uint64_t out) noexcept {
    switch (dir_op) {
        case DIR_ADD:    return OpStep{OP_ADD, x, y, out};
        case DIR_SUB_XY: return OpStep{OP_SUB, x, y, out};
        case DIR_SUB_YX: return OpStep{OP_SUB, y, x, out};
        case DIR_MUL:    return OpStep{OP_MUL, x, y, out};
        case DIR_DIV_XY: return OpStep{OP_DIV, x, y, out};
        case DIR_DIV_YX: return OpStep{OP_DIV, y, x, out};
        default:         return OpStep{OP_ADD, x, y, out};
    }
}

struct D1Entry {
    uint64_t val = 0ULL;
    uint8_t op = OP_ADD;
    uint8_t a_idx = 0;  // index into K
    uint8_t b_idx = 0;  // index into K
    uint8_t pad = 0;
};

struct D2Entry {
    uint64_t val = 0ULL;
    uint32_t d1_idx = 0;  // index into d1_vals / d1
    uint8_t k_idx = 0;    // index into K
    uint8_t dir_op = 0;   // DirOp on (d1, k)
    uint16_t pad = 0;
};

struct D3RawEntry {
    uint64_t val = 0ULL;
    uint32_t lhs = 0;   // d2_idx if is_d1d1==0, else d1_a_idx
    uint32_t meta = 0;  // bit 31: is_d1d1; bits 28..30: dir_op (0..5); bits 0..27: k_idx or d1_b_idx
};
static_assert(sizeof(D3RawEntry) == 16, "D3RawEntry must be 16 bytes");

struct D3Meta {
    uint32_t lhs = 0;
    uint32_t meta = 0;
};
static_assert(sizeof(D3Meta) == 8, "D3Meta must be 8 bytes");

inline constexpr uint32_t pack_d3_meta(bool is_d1d1, uint8_t dir_op, uint32_t rhs) noexcept {
    return (is_d1d1 ? (uint32_t{1} << 31) : 0U) |
           ((static_cast<uint32_t>(dir_op) & 7U) << 28) |
           (rhs & 0x0FFFFFFFU);
}

inline constexpr bool d3_is_d1d1(uint32_t meta) noexcept {
    return (meta >> 31) != 0U;
}

inline constexpr uint8_t d3_dir_op(uint32_t meta) noexcept {
    return static_cast<uint8_t>((meta >> 28) & 7U);
}

inline constexpr uint32_t d3_rhs(uint32_t meta) noexcept {
    return meta & 0x0FFFFFFFU;
}

// Parallel 12-bit LSD radix sort for D3RawEntry by `.val`.
inline void parallel_radix_sort_d3(
    std::vector<D3RawEntry>& data,
    std::vector<D3RawEntry>& scratch,
    uint64_t value_limit,
    int num_threads) {
    const std::size_t n = data.size();
    if (n <= 1U) return;
    if (n < 65536U) {
        std::sort(data.begin(), data.end(), [](const D3RawEntry& a, const D3RawEntry& b) {
            return a.val < b.val;
        });
        return;
    }

    constexpr int kRadixBits = 12;
    constexpr std::size_t kBuckets = std::size_t{1} << kRadixBits;  // 4096
    constexpr uint64_t kMask = kBuckets - 1U;

    const int max_bits = std::max(1, bit_len(value_limit));
    const int n_passes = (max_bits + kRadixBits - 1) / kRadixBits;

    scratch.resize(n);

    int T = std::max(1, num_threads);
#ifdef _OPENMP
    T = std::min(T, std::max(1, omp_get_max_threads()));
#else
    T = 1;
#endif
    T = std::min(T, 32);

    std::vector<std::size_t> hist(static_cast<std::size_t>(T) * kBuckets, 0U);
    std::vector<std::size_t> offsets(static_cast<std::size_t>(T) * kBuckets, 0U);

    D3RawEntry* src = data.data();
    D3RawEntry* dst = scratch.data();

    for (int pass = 0; pass < n_passes; ++pass) {
        const int shift = pass * kRadixBits;

#ifdef _OPENMP
#pragma omp parallel num_threads(T)
        {
            const int tid = omp_get_thread_num();
            const std::size_t begin = (n * static_cast<std::size_t>(tid)) / static_cast<std::size_t>(T);
            const std::size_t end = (n * static_cast<std::size_t>(tid + 1)) / static_cast<std::size_t>(T);
            std::size_t* my_hist = hist.data() + static_cast<std::size_t>(tid) * kBuckets;
            std::fill(my_hist, my_hist + kBuckets, 0U);
            for (std::size_t i = begin; i < end; ++i) {
                const std::size_t b = static_cast<std::size_t>((src[i].val >> shift) & kMask);
                ++my_hist[b];
            }
        }
#else
        {
            std::size_t* my_hist = hist.data();
            std::fill(my_hist, my_hist + kBuckets, 0U);
            for (std::size_t i = 0; i < n; ++i) {
                const std::size_t b = static_cast<std::size_t>((src[i].val >> shift) & kMask);
                ++my_hist[b];
            }
        }
#endif

        // Exclusive prefix sums across buckets, then threads within each bucket
        std::size_t running = 0;
        for (std::size_t b = 0; b < kBuckets; ++b) {
            for (int tid = 0; tid < T; ++tid) {
                const std::size_t idx = static_cast<std::size_t>(tid) * kBuckets + b;
                offsets[idx] = running;
                running += hist[idx];
            }
        }

#ifdef _OPENMP
#pragma omp parallel num_threads(T)
        {
            const int tid = omp_get_thread_num();
            const std::size_t begin = (n * static_cast<std::size_t>(tid)) / static_cast<std::size_t>(T);
            const std::size_t end = (n * static_cast<std::size_t>(tid + 1)) / static_cast<std::size_t>(T);
            std::size_t* my_off = offsets.data() + static_cast<std::size_t>(tid) * kBuckets;
            for (std::size_t i = begin; i < end; ++i) {
                const D3RawEntry e = src[i];
                const std::size_t b = static_cast<std::size_t>((e.val >> shift) & kMask);
                dst[my_off[b]++] = e;
            }
        }
#else
        {
            std::size_t* my_off = offsets.data();
            for (std::size_t i = 0; i < n; ++i) {
                const D3RawEntry e = src[i];
                const std::size_t b = static_cast<std::size_t>((e.val >> shift) & kMask);
                dst[my_off[b]++] = e;
            }
        }
#endif

        std::swap(src, dst);
    }

    if (src != data.data()) {
        data.swap(scratch);
    }
}

struct TableBuildStats {
    double d1_ms = 0.0;
    double d2_ms = 0.0;
    double d3_gen_ms = 0.0;
    double d3_sort_ms = 0.0;
    double d3_dedup_ms = 0.0;
    std::size_t n_k = 0;
    std::size_t n_d1 = 0;
    std::size_t n_d2 = 0;
    std::size_t n_d3_raw = 0;
    std::size_t n_d3 = 0;
};

class D3Table {
public:
    uint64_t limit = 0ULL;
    std::vector<uint64_t> K;  // sorted ascending unique live values

    std::vector<D1Entry> d1;
    std::vector<uint64_t> d1_vals;

    std::vector<D2Entry> d2;
    std::vector<uint64_t> d2_vals;

    // SoA layout for D3 so two-pointer scans only stream 8-byte uint64_t values
    std::vector<uint64_t> d3_vals;
    std::vector<D3Meta> d3_meta;

    // Reusable buffers to avoid repeated heap churn across steps
    std::vector<D3RawEntry> raw_d3_buf;
    std::vector<D3RawEntry> sort_scratch;

    TableBuildStats last_stats{};

    bool has_k(uint64_t v) const noexcept {
        return std::binary_search(K.begin(), K.end(), v);
    }

    int find_d1(uint64_t v) const noexcept {
        auto it = std::lower_bound(d1_vals.begin(), d1_vals.end(), v);
        if (it != d1_vals.end() && *it == v) {
            return static_cast<int>(it - d1_vals.begin());
        }
        return -1;
    }

    int find_d2(uint64_t v) const noexcept {
        auto it = std::lower_bound(d2_vals.begin(), d2_vals.end(), v);
        if (it != d2_vals.end() && *it == v) {
            return static_cast<int>(it - d2_vals.begin());
        }
        return -1;
    }

    int find_d3(uint64_t v) const noexcept {
        auto it = std::lower_bound(d3_vals.begin(), d3_vals.end(), v);
        if (it != d3_vals.end() && *it == v) {
            return static_cast<int>(it - d3_vals.begin());
        }
        return -1;
    }

    void build(
        const std::vector<uint64_t>& live_values,
        uint64_t value_limit,
        std::size_t d3_cap = 32000000U,
        int num_threads = 4,
        bool build_d3 = true) {
        using Clock = std::chrono::steady_clock;
        last_stats = TableBuildStats{};
        limit = value_limit;

        // 0. Sort and deduplicate K
        K.clear();
        K.reserve(live_values.size());
        for (uint64_t v : live_values) {
            if (v >= 1ULL && v <= limit) K.push_back(v);
        }
        std::sort(K.begin(), K.end());
        K.erase(std::unique(K.begin(), K.end()), K.end());
        const std::size_t m = K.size();
        last_stats.n_k = m;

        // 1. Build D1(K)
        const auto t0 = Clock::now();
        d1.clear();
        d1_vals.clear();
        if (m > 0U) {
            d1.reserve(m * m * 2U + 16U);
            for (std::size_t i = 0; i < m; ++i) {
                const uint64_t a = K[i];
                for (std::size_t j = i; j < m; ++j) {
                    const uint64_t b = K[j];
                    const uint8_t ia = static_cast<uint8_t>(i);
                    const uint8_t ib = static_cast<uint8_t>(j);
                    // a <= b because K is sorted ascending
                    if (a <= limit - b) {
                        d1.push_back(D1Entry{a + b, OP_ADD, ia, ib, 0});
                    }
                    if (b > a) {
                        d1.push_back(D1Entry{b - a, OP_SUB, ib, ia, 0});
                    }
                    const u128 prod = static_cast<u128>(a) * static_cast<u128>(b);
                    if (prod >= 1U && prod <= static_cast<u128>(limit)) {
                        d1.push_back(D1Entry{static_cast<uint64_t>(prod), OP_MUL, ia, ib, 0});
                    }
                    if (b % a == 0ULL) {
                        const uint64_t q = b / a;
                        if (q >= 1ULL && q <= limit) {
                            d1.push_back(D1Entry{q, OP_DIV, ib, ia, 0});
                        }
                    }
                }
            }
            std::sort(d1.begin(), d1.end(), [](const D1Entry& x, const D1Entry& y) {
                return x.val < y.val;
            });
            // Deduplicate and exclude values already in K
            std::size_t w = 0;
            uint64_t prev = 0ULL;
            for (std::size_t i = 0; i < d1.size(); ++i) {
                const uint64_t v = d1[i].val;
                if (v == prev || has_k(v)) continue;
                prev = v;
                d1[w++] = d1[i];
            }
            d1.resize(w);
            d1_vals.resize(w);
            for (std::size_t i = 0; i < w; ++i) d1_vals[i] = d1[i].val;
        }
        const auto t1 = Clock::now();
        last_stats.d1_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        last_stats.n_d1 = d1.size();

        // 2. Build D2(K) = D1 op K (sorted, deduped, excluding K and D1)
        d2.clear();
        d2_vals.clear();
        const std::size_t n1 = d1.size();
        if (n1 > 0U && m > 0U) {
            d2.reserve(n1 * m * 3U + 64U);
            for (std::size_t i = 0; i < n1; ++i) {
                const uint64_t x = d1_vals[i];
                const uint32_t d1i = static_cast<uint32_t>(i);
                for (std::size_t j = 0; j < m; ++j) {
                    const uint64_t k = K[j];
                    const uint8_t kj = static_cast<uint8_t>(j);
                    if (x <= limit - k) {
                        d2.push_back(D2Entry{x + k, d1i, kj, DIR_ADD, 0});
                    }
                    if (x > k) {
                        d2.push_back(D2Entry{x - k, d1i, kj, DIR_SUB_XY, 0});
                    } else if (k > x) {
                        d2.push_back(D2Entry{k - x, d1i, kj, DIR_SUB_YX, 0});
                    }
                    const u128 prod = static_cast<u128>(x) * static_cast<u128>(k);
                    if (prod >= 1U && prod <= static_cast<u128>(limit)) {
                        d2.push_back(D2Entry{static_cast<uint64_t>(prod), d1i, kj, DIR_MUL, 0});
                    }
                    if (k > 1ULL && (x % k) == 0ULL) {
                        d2.push_back(D2Entry{x / k, d1i, kj, DIR_DIV_XY, 0});
                    }
                    if (x > 1ULL && k >= x && (k % x) == 0ULL) {
                        d2.push_back(D2Entry{k / x, d1i, kj, DIR_DIV_YX, 0});
                    }
                }
            }
            std::sort(d2.begin(), d2.end(), [](const D2Entry& a, const D2Entry& b) {
                return a.val < b.val;
            });
            // Deduplicate and exclude values already in K or D1
            std::size_t w = 0;
            uint64_t prev = 0ULL;
            std::size_t ki = 0;
            std::size_t i1 = 0;
            for (std::size_t i = 0; i < d2.size(); ++i) {
                const uint64_t v = d2[i].val;
                if (v == prev) continue;
                while (ki < m && K[ki] < v) ++ki;
                if (ki < m && K[ki] == v) continue;
                while (i1 < n1 && d1_vals[i1] < v) ++i1;
                if (i1 < n1 && d1_vals[i1] == v) continue;
                prev = v;
                d2[w++] = d2[i];
            }
            d2.resize(w);
            d2_vals.resize(w);
            for (std::size_t i = 0; i < w; ++i) d2_vals[i] = d2[i].val;
        }
        const auto t2 = Clock::now();
        last_stats.d2_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
        last_stats.n_d2 = d2.size();

        // 3. Build D3(K) = (D1*D1, D1/D1, D2*K, D2/K, D1±D1, D2±K) capped at d3_cap
        d3_vals.clear();
        d3_meta.clear();
        if (!build_d3 || d3_cap == 0U || (d2.empty() && d1.empty())) {
            return;
        }

        const std::size_t n2 = d2.size();
        int T = std::max(1, num_threads);
#ifdef _OPENMP
        T = std::min(T, std::max(1, omp_get_max_threads()));
#else
        T = 1;
#endif

        // Thread-local buffers for parallel generation
        std::vector<std::vector<D3RawEntry>> tl_bufs(static_cast<std::size_t>(T));
        const std::size_t per_t_reserve = std::min<std::size_t>(d3_cap / static_cast<std::size_t>(T) + 65536U, 12000000U);
        for (int t = 0; t < T; ++t) {
            tl_bufs[static_cast<std::size_t>(t)].reserve(per_t_reserve);
        }

        // Priority 1: ALL D1 * D1 <= L and exact D1 / D1 (highest entropy balanced trees!)
        const std::size_t mul_div_budget_per_t = (d3_cap / 2U) / static_cast<std::size_t>(T) + 1U;
#ifdef _OPENMP
#pragma omp parallel num_threads(T)
        {
            const int tid = omp_get_thread_num();
            auto& out = tl_bufs[static_cast<std::size_t>(tid)];
#pragma omp for schedule(dynamic, 32)
            for (std::size_t i = 0; i < n1; ++i) {
                const uint64_t a = d1_vals[i];
                if (a <= 1ULL) continue;
                const uint64_t max_b = limit / a;
                for (std::size_t j = i; j < n1; ++j) {
                    const uint64_t b = d1_vals[j];
                    if (b > max_b) break;
                    out.push_back(D3RawEntry{
                        a * b,
                        static_cast<uint32_t>(i),
                        pack_d3_meta(true, DIR_MUL, static_cast<uint32_t>(j))});
                }
                // Exact D1 / D1 (b / a where b > a)
                if (out.size() < mul_div_budget_per_t) {
                    for (std::size_t j = i + 1U; j < n1; ++j) {
                        const uint64_t b = d1_vals[j];
                        if ((b % a) == 0ULL) {
                            const uint64_t q = b / a;
                            if (q > 1ULL) {
                                out.push_back(D3RawEntry{
                                    q,
                                    static_cast<uint32_t>(i),
                                    pack_d3_meta(true, DIR_DIV_YX, static_cast<uint32_t>(j))});
                            }
                        }
                    }
                }
            }
        }
#else
        {
            auto& out = tl_bufs[0];
            for (std::size_t i = 0; i < n1; ++i) {
                const uint64_t a = d1_vals[i];
                if (a <= 1ULL) continue;
                const uint64_t max_b = limit / a;
                for (std::size_t j = i; j < n1; ++j) {
                    const uint64_t b = d1_vals[j];
                    if (b > max_b) break;
                    out.push_back(D3RawEntry{
                        a * b,
                        static_cast<uint32_t>(i),
                        pack_d3_meta(true, DIR_MUL, static_cast<uint32_t>(j))});
                }
                if (out.size() < mul_div_budget_per_t) {
                    for (std::size_t j = i + 1U; j < n1; ++j) {
                        const uint64_t b = d1_vals[j];
                        if ((b % a) == 0ULL) {
                            const uint64_t q = b / a;
                            if (q > 1ULL) {
                                out.push_back(D3RawEntry{
                                    q,
                                    static_cast<uint32_t>(i),
                                    pack_d3_meta(true, DIR_DIV_YX, static_cast<uint32_t>(j))});
                            }
                        }
                    }
                }
            }
        }
#endif

        // Priority 2: ALL D2 * K <= L and exact D2 / K, K / D2
        if (n2 > 0U && m > 0U) {
#ifdef _OPENMP
#pragma omp parallel num_threads(T)
            {
                const int tid = omp_get_thread_num();
                auto& out = tl_bufs[static_cast<std::size_t>(tid)];
#pragma omp for schedule(dynamic, 1)
                for (std::size_t j = 0; j < m; ++j) {
                    const uint64_t k = K[j];
                    if (k <= 1ULL) continue;
                    const uint64_t max_x = limit / k;
                    const uint32_t meta_mul = pack_d3_meta(false, DIR_MUL, static_cast<uint32_t>(j));
                    const uint32_t meta_div_xy = pack_d3_meta(false, DIR_DIV_XY, static_cast<uint32_t>(j));
                    const uint32_t meta_div_yx = pack_d3_meta(false, DIR_DIV_YX, static_cast<uint32_t>(j));
                    for (std::size_t i = 0; i < n2; ++i) {
                        const uint64_t x = d2_vals[i];
                        if (x <= max_x) {
                            out.push_back(D3RawEntry{x * k, static_cast<uint32_t>(i), meta_mul});
                        }
                        if ((x % k) == 0ULL) {
                            const uint64_t q = x / k;
                            if (q >= 1ULL) {
                                out.push_back(D3RawEntry{q, static_cast<uint32_t>(i), meta_div_xy});
                            }
                        }
                        if (x > 1ULL && x <= k && (k % x) == 0ULL) {
                            out.push_back(D3RawEntry{k / x, static_cast<uint32_t>(i), meta_div_yx});
                        }
                    }
                }
            }
#else
            {
                auto& out = tl_bufs[0];
                for (std::size_t j = 0; j < m; ++j) {
                    const uint64_t k = K[j];
                    if (k <= 1ULL) continue;
                    const uint64_t max_x = limit / k;
                    const uint32_t meta_mul = pack_d3_meta(false, DIR_MUL, static_cast<uint32_t>(j));
                    const uint32_t meta_div_xy = pack_d3_meta(false, DIR_DIV_XY, static_cast<uint32_t>(j));
                    const uint32_t meta_div_yx = pack_d3_meta(false, DIR_DIV_YX, static_cast<uint32_t>(j));
                    for (std::size_t i = 0; i < n2; ++i) {
                        const uint64_t x = d2_vals[i];
                        if (x <= max_x) {
                            out.push_back(D3RawEntry{x * k, static_cast<uint32_t>(i), meta_mul});
                        }
                        if ((x % k) == 0ULL) {
                            const uint64_t q = x / k;
                            if (q >= 1ULL) {
                                out.push_back(D3RawEntry{q, static_cast<uint32_t>(i), meta_div_xy});
                            }
                        }
                        if (x > 1ULL && x <= k && (k % x) == 0ULL) {
                            out.push_back(D3RawEntry{k / x, static_cast<uint32_t>(i), meta_div_yx});
                        }
                    }
                }
            }
#endif
        }

        std::size_t used = 0;
        for (const auto& b : tl_bufs) used += b.size();

        // Priority 3: Top-band D1 ± D1 (capped at min(4M, 20% of remaining budget))
        if (used < d3_cap && n1 >= 2U) {
            const std::size_t rem_cap = d3_cap - used;
            const std::size_t d1_pm_cap = std::min<std::size_t>(4000000U, rem_cap / 4U + 100000U);
            // Pairs among the largest `w1` entries of D1 generate ~w1^2 values (add + sub)
            std::size_t w1 = n1;
            while (w1 > 1U && (w1 * w1) > d1_pm_cap) {
                w1 = (w1 * 7U) / 8U;
            }
            const std::size_t start1 = n1 - w1;
#ifdef _OPENMP
#pragma omp parallel num_threads(T)
            {
                const int tid = omp_get_thread_num();
                auto& out = tl_bufs[static_cast<std::size_t>(tid)];
#pragma omp for schedule(dynamic, 32)
                for (std::size_t i = start1; i < n1; ++i) {
                    const uint64_t a = d1_vals[i];
                    for (std::size_t j = i; j < n1; ++j) {
                        const uint64_t b = d1_vals[j];
                        if (a <= limit - b) {
                            out.push_back(D3RawEntry{
                                a + b,
                                static_cast<uint32_t>(i),
                                pack_d3_meta(true, DIR_ADD, static_cast<uint32_t>(j))});
                        }
                        if (b > a) {
                            out.push_back(D3RawEntry{
                                b - a,
                                static_cast<uint32_t>(i),
                                pack_d3_meta(true, DIR_SUB_YX, static_cast<uint32_t>(j))});
                        }
                    }
                }
            }
#else
            {
                auto& out = tl_bufs[0];
                for (std::size_t i = start1; i < n1; ++i) {
                    const uint64_t a = d1_vals[i];
                    for (std::size_t j = i; j < n1; ++j) {
                        const uint64_t b = d1_vals[j];
                        if (a <= limit - b) {
                            out.push_back(D3RawEntry{
                                a + b,
                                static_cast<uint32_t>(i),
                                pack_d3_meta(true, DIR_ADD, static_cast<uint32_t>(j))});
                        }
                        if (b > a) {
                            out.push_back(D3RawEntry{
                                b - a,
                                static_cast<uint32_t>(i),
                                pack_d3_meta(true, DIR_SUB_YX, static_cast<uint32_t>(j))});
                        }
                    }
                }
            }
#endif
        }

        used = 0;
        for (const auto& b : tl_bufs) used += b.size();

        // Priority 4: D2 ± K up to d3_cap.
        // If full D2 ± K exceeds remaining cap, select top 75% high-bit D2 entries + 25% uniform stride of lower D2.
        if (used < d3_cap && n2 > 0U && m > 0U) {
            const std::size_t rem_cap = d3_cap - used;
            const std::size_t max_d2_selected = rem_cap / (2U * m);
            std::vector<uint32_t> selected_d2;
            if (max_d2_selected >= n2) {
                selected_d2.resize(n2);
                for (std::size_t i = 0; i < n2; ++i) selected_d2[i] = static_cast<uint32_t>(i);
            } else if (max_d2_selected > 0U) {
                selected_d2.reserve(max_d2_selected);
                const std::size_t top_cnt = (max_d2_selected * 3U) / 4U;
                const std::size_t low_cnt = max_d2_selected - top_cnt;
                const std::size_t split = n2 - top_cnt;
                if (low_cnt > 0U && split > 0U) {
                    for (std::size_t s = 0; s < low_cnt; ++s) {
                        const std::size_t idx = (s * split) / low_cnt;
                        selected_d2.push_back(static_cast<uint32_t>(idx));
                    }
                }
                for (std::size_t i = split; i < n2; ++i) {
                    selected_d2.push_back(static_cast<uint32_t>(i));
                }
            }

            const std::size_t ns = selected_d2.size();
            if (ns > 0U) {
#ifdef _OPENMP
#pragma omp parallel num_threads(T)
                {
                    const int tid = omp_get_thread_num();
                    auto& out = tl_bufs[static_cast<std::size_t>(tid)];
#pragma omp for schedule(static)
                    for (std::size_t s = 0; s < ns; ++s) {
                        const uint32_t d2i = selected_d2[s];
                        const uint64_t x = d2_vals[d2i];
                        for (std::size_t j = 0; j < m; ++j) {
                            const uint64_t k = K[j];
                            const uint32_t ju = static_cast<uint32_t>(j);
                            if (x <= limit - k) {
                                out.push_back(D3RawEntry{x + k, d2i, pack_d3_meta(false, DIR_ADD, ju)});
                            }
                            if (x > k) {
                                out.push_back(D3RawEntry{x - k, d2i, pack_d3_meta(false, DIR_SUB_XY, ju)});
                            } else if (k > x) {
                                out.push_back(D3RawEntry{k - x, d2i, pack_d3_meta(false, DIR_SUB_YX, ju)});
                            }
                        }
                    }
                }
#else
                {
                    auto& out = tl_bufs[0];
                    for (std::size_t s = 0; s < ns; ++s) {
                        const uint32_t d2i = selected_d2[s];
                        const uint64_t x = d2_vals[d2i];
                        for (std::size_t j = 0; j < m; ++j) {
                            const uint64_t k = K[j];
                            const uint32_t ju = static_cast<uint32_t>(j);
                            if (x <= limit - k) {
                                out.push_back(D3RawEntry{x + k, d2i, pack_d3_meta(false, DIR_ADD, ju)});
                            }
                            if (x > k) {
                                out.push_back(D3RawEntry{x - k, d2i, pack_d3_meta(false, DIR_SUB_XY, ju)});
                            } else if (k > x) {
                                out.push_back(D3RawEntry{k - x, d2i, pack_d3_meta(false, DIR_SUB_YX, ju)});
                            }
                        }
                    }
                }
#endif
            }
        }

        // Flatten thread-local buffers into raw_d3_buf
        std::size_t total_raw = 0;
        std::vector<std::size_t> t_off(static_cast<std::size_t>(T), 0U);
        for (int t = 0; t < T; ++t) {
            t_off[static_cast<std::size_t>(t)] = total_raw;
            total_raw += tl_bufs[static_cast<std::size_t>(t)].size();
        }
        raw_d3_buf.resize(total_raw);
#ifdef _OPENMP
#pragma omp parallel num_threads(T)
        {
            const int tid = omp_get_thread_num();
            const auto& src_b = tl_bufs[static_cast<std::size_t>(tid)];
            if (!src_b.empty()) {
                std::copy(src_b.begin(), src_b.end(), raw_d3_buf.begin() + static_cast<std::ptrdiff_t>(t_off[static_cast<std::size_t>(tid)]));
            }
        }
#else
        if (!tl_bufs[0].empty()) {
            std::copy(tl_bufs[0].begin(), tl_bufs[0].end(), raw_d3_buf.begin());
        }
#endif
        for (auto& b : tl_bufs) {
            std::vector<D3RawEntry>().swap(b);
        }

        const auto t3 = Clock::now();
        last_stats.d3_gen_ms = std::chrono::duration<double, std::milli>(t3 - t2).count();
        last_stats.n_d3_raw = total_raw;

        // 4. Parallel 12-bit LSD radix sort
        parallel_radix_sort_d3(raw_d3_buf, sort_scratch, limit, T);
        const auto t4 = Clock::now();
        last_stats.d3_sort_ms = std::chrono::duration<double, std::milli>(t4 - t3).count();

        // 5. Deduplicate into compact SoA (d3_vals, d3_meta)
        d3_vals.clear();
        d3_meta.clear();
        if (total_raw > 0U) {
            // Count unique entries first to avoid reallocations
            std::size_t uniq = 1U;
            uint64_t prev = raw_d3_buf[0].val;
            for (std::size_t i = 1U; i < total_raw; ++i) {
                const uint64_t v = raw_d3_buf[i].val;
                if (v != prev) {
                    ++uniq;
                    prev = v;
                }
            }
            d3_vals.resize(uniq);
            d3_meta.resize(uniq);
            std::size_t w = 0U;
            prev = 0ULL;
            for (std::size_t i = 0U; i < total_raw; ++i) {
                const D3RawEntry& e = raw_d3_buf[i];
                if (e.val != prev) {
                    prev = e.val;
                    d3_vals[w] = e.val;
                    d3_meta[w] = D3Meta{e.lhs, e.meta};
                    ++w;
                }
            }
        }
        const auto t5 = Clock::now();
        last_stats.d3_dedup_ms = std::chrono::duration<double, std::milli>(t5 - t4).count();
        last_stats.n_d3 = d3_vals.size();
    }

    // Exact sub-DAG emission into `out_steps` (not yet deduplicated against K)
    void emit_d1(std::size_t idx, std::vector<OpStep>& out) const {
        const D1Entry& e = d1[idx];
        out.push_back(OpStep{e.op, K[e.a_idx], K[e.b_idx], e.val});
    }

    void emit_d2(std::size_t idx, std::vector<OpStep>& out) const {
        const D2Entry& e = d2[idx];
        emit_d1(e.d1_idx, out);
        out.push_back(make_dir_step(e.dir_op, d1_vals[e.d1_idx], K[e.k_idx], e.val));
    }

    void emit_d3(std::size_t idx, std::vector<OpStep>& out) const {
        const D3Meta m = d3_meta[idx];
        const uint64_t v = d3_vals[idx];
        if (d3_is_d1d1(m.meta)) {
            const uint32_t ia = m.lhs;
            const uint32_t ib = d3_rhs(m.meta);
            emit_d1(ia, out);
            if (ib != ia) emit_d1(ib, out);
            out.push_back(make_dir_step(d3_dir_op(m.meta), d1_vals[ia], d1_vals[ib], v));
        } else {
            const uint32_t d2i = m.lhs;
            const uint32_t ki = d3_rhs(m.meta);
            emit_d2(d2i, out);
            out.push_back(make_dir_step(d3_dir_op(m.meta), d2_vals[d2i], K[ki], v));
        }
    }
};

}  // namespace d3_twoptr
