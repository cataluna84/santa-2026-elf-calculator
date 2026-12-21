#pragma once

#include "types.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace d3wc {

// Single-cache-line (512-bit) blocked Bloom filter.
class BlockedBloom {
public:
    void init(std::size_t expected_items, std::size_t bits_per_item = 10, std::size_t min_blocks = 4096) {
        std::size_t total_bits = std::max<std::size_t>(expected_items * bits_per_item, min_blocks * 512);
        std::size_t blocks = 1;
        while (blocks * 512 < total_bits && blocks < (1ULL << 22)) {
            blocks <<= 1;
        }
        num_blocks_ = blocks;
        mask_ = blocks - 1;
        data_.assign(blocks * 8, 0ULL);
    }

    inline void add(uint64_t val) noexcept {
        uint64_t h = mix64(val);
        std::size_t blk = static_cast<std::size_t>(h & mask_) * 8;
        uint64_t h2 = mix64(h ^ 0x517cc1b727220a95ULL);
        data_[blk + ((h >> 24) & 7U)] |= (1ULL << ((h >> 27) & 63U));
        data_[blk + ((h >> 33) & 7U)] |= (1ULL << ((h >> 36) & 63U));
        data_[blk + ((h2 >> 0) & 7U)] |= (1ULL << ((h2 >> 3) & 63U));
        data_[blk + ((h2 >> 9) & 7U)] |= (1ULL << ((h2 >> 12) & 63U));
    }

    inline bool may_contain(uint64_t val) const noexcept {
        if (data_.empty()) return false;
        uint64_t h = mix64(val);
        std::size_t blk = static_cast<std::size_t>(h & mask_) * 8;
        if ((data_[blk + ((h >> 24) & 7U)] & (1ULL << ((h >> 27) & 63U))) == 0) return false;
        if ((data_[blk + ((h >> 33) & 7U)] & (1ULL << ((h >> 36) & 63U))) == 0) return false;
        uint64_t h2 = mix64(h ^ 0x517cc1b727220a95ULL);
        if ((data_[blk + ((h2 >> 0) & 7U)] & (1ULL << ((h2 >> 3) & 63U))) == 0) return false;
        if ((data_[blk + ((h2 >> 9) & 7U)] & (1ULL << ((h2 >> 12) & 63U))) == 0) return false;
        return true;
    }

private:
    std::size_t num_blocks_ = 0;
    std::size_t mask_ = 0;
    std::vector<uint64_t> data_;
};

struct TableBuildStats {
    int bank_size = 0;
    bool built_d3 = false;
    std::size_t d1_unique = 0;
    std::size_t d2_unique = 0;
    std::size_t d3_unique_exact = 0;
    std::size_t d3_kept = 0;
    double total_ms = 0.0;
};

class D3Table {
public:
    std::vector<uint64_t> bank_vals;
    std::vector<int> bank_nodes;  // corresponding SSA node id in WarmDag
    uint64_t value_limit = 0;
    uint64_t signature = 0;
    bool has_d3 = false;

    std::vector<std::pair<uint64_t, uint32_t>> bank_sorted;
    std::vector<D1Entry> d1;
    std::vector<D2Entry> d2;
    std::vector<D3Entry> d3;

    std::array<std::size_t, kNumLogBuckets + 1> d3_bucket_off{};

    BlockedBloom bloom_d2;
    BlockedBloom bloom_d3;
    TableBuildStats stats;

    static uint64_t compute_signature(const std::vector<uint64_t>& vals, bool with_d3) noexcept {
        std::vector<uint64_t> s = vals;
        std::sort(s.begin(), s.end());
        uint64_t h = with_d3 ? 0x9e3779b97f4a7c15ULL : 0x517cc1b727220a95ULL;
        for (uint64_t v : s) {
            h = mix64(h ^ v);
        }
        return h;
    }

    void build(
        const std::vector<uint64_t>& b_vals,
        const std::vector<int>& b_nodes,
        uint64_t v_limit,
        bool build_d3 = true,
        std::size_t max_d3 = 50000000,
        bool include_d1_d1 = true,
        int num_threads = 1) {
        using Clock = std::chrono::steady_clock;
        const auto t_start = Clock::now();

        bank_vals = b_vals;
        bank_nodes = b_nodes;
        value_limit = v_limit;
        has_d3 = build_d3;
        signature = compute_signature(bank_vals, build_d3);
        stats = TableBuildStats{};
        stats.bank_size = static_cast<int>(bank_vals.size());
        stats.built_d3 = build_d3;

        const std::size_t nb = bank_vals.size();
        bank_sorted.clear();
        bank_sorted.reserve(nb);
        for (std::size_t i = 0; i < nb; ++i) {
            bank_sorted.emplace_back(bank_vals[i], static_cast<uint32_t>(i));
        }
        std::sort(bank_sorted.begin(), bank_sorted.end());

        // --- Stage 1: D1 = B op B ---
        std::vector<D1Entry> d1_raw;
        d1_raw.reserve(nb * nb * 3 + 16);
        for (std::size_t i = 0; i < nb; ++i) {
            const uint64_t a = bank_vals[i];
            for (std::size_t j = i; j < nb; ++j) {
                const uint64_t b = bank_vals[j];
                uint64_t v = 0;
                if (try_apply(Op::Add, a, b, value_limit, v)) {
                    d1_raw.push_back({v, D1Entry::pack(Op::Add, static_cast<uint32_t>(i), static_cast<uint32_t>(j)), 0});
                }
                if (try_apply(Op::Mul, a, b, value_limit, v)) {
                    d1_raw.push_back({v, D1Entry::pack(Op::Mul, static_cast<uint32_t>(i), static_cast<uint32_t>(j)), 0});
                }
                if (a > b) {
                    if (try_apply(Op::Sub, a, b, value_limit, v)) {
                        d1_raw.push_back({v, D1Entry::pack(Op::Sub, static_cast<uint32_t>(i), static_cast<uint32_t>(j)), 0});
                    }
                } else if (b > a) {
                    if (try_apply(Op::Sub, b, a, value_limit, v)) {
                        d1_raw.push_back({v, D1Entry::pack(Op::Sub, static_cast<uint32_t>(j), static_cast<uint32_t>(i)), 0});
                    }
                }
                if (try_apply(Op::Div, a, b, value_limit, v)) {
                    d1_raw.push_back({v, D1Entry::pack(Op::Div, static_cast<uint32_t>(i), static_cast<uint32_t>(j)), 0});
                }
                if (i != j && try_apply(Op::Div, b, a, value_limit, v)) {
                    d1_raw.push_back({v, D1Entry::pack(Op::Div, static_cast<uint32_t>(j), static_cast<uint32_t>(i)), 0});
                }
            }
        }
        std::sort(d1_raw.begin(), d1_raw.end(), [](const D1Entry& x, const D1Entry& y) {
            return x.val < y.val || (x.val == y.val && x.recipe < y.recipe);
        });
        d1.clear();
        d1.reserve(d1_raw.size());
        for (const auto& e : d1_raw) {
            if (!d1.empty() && d1.back().val == e.val) continue;
            if (find_bank(e.val) >= 0) continue;
            d1.push_back(e);
        }
        stats.d1_unique = d1.size();

        // --- Stage 2: D2 = D1 op B ---
        const std::size_t n1 = d1.size();
        std::vector<D2Entry> d2_raw;
        d2_raw.reserve(n1 * nb * 3 + 16);
        for (std::size_t i = 0; i < n1; ++i) {
            const uint64_t a = d1[i].val;
            for (std::size_t j = 0; j < nb; ++j) {
                const uint64_t b = bank_vals[j];
                uint64_t v = 0;
                if (try_apply(Op::Add, a, b, value_limit, v)) {
                    d2_raw.push_back({v, D2Entry::pack(Op::Add, false, static_cast<uint32_t>(i), static_cast<uint32_t>(j))});
                }
                if (try_apply(Op::Mul, a, b, value_limit, v)) {
                    d2_raw.push_back({v, D2Entry::pack(Op::Mul, false, static_cast<uint32_t>(i), static_cast<uint32_t>(j))});
                }
                if (a > b) {
                    if (try_apply(Op::Sub, a, b, value_limit, v)) {
                        d2_raw.push_back({v, D2Entry::pack(Op::Sub, false, static_cast<uint32_t>(i), static_cast<uint32_t>(j))});
                    }
                } else if (b > a) {
                    if (try_apply(Op::Sub, b, a, value_limit, v)) {
                        d2_raw.push_back({v, D2Entry::pack(Op::Sub, true, static_cast<uint32_t>(i), static_cast<uint32_t>(j))});
                    }
                }
                if (try_apply(Op::Div, a, b, value_limit, v)) {
                    d2_raw.push_back({v, D2Entry::pack(Op::Div, false, static_cast<uint32_t>(i), static_cast<uint32_t>(j))});
                }
                if (try_apply(Op::Div, b, a, value_limit, v)) {
                    d2_raw.push_back({v, D2Entry::pack(Op::Div, true, static_cast<uint32_t>(i), static_cast<uint32_t>(j))});
                }
            }
        }
        std::sort(d2_raw.begin(), d2_raw.end(), [](const D2Entry& x, const D2Entry& y) {
            return x.val < y.val || (x.val == y.val && x.recipe < y.recipe);
        });
        d2.clear();
        d2.reserve(d2_raw.size());
        std::size_t p_b = 0, p_d1 = 0;
        for (const auto& e : d2_raw) {
            if (!d2.empty() && d2.back().val == e.val) continue;
            while (p_b < bank_sorted.size() && bank_sorted[p_b].first < e.val) ++p_b;
            if (p_b < bank_sorted.size() && bank_sorted[p_b].first == e.val) continue;
            while (p_d1 < d1.size() && d1[p_d1].val < e.val) ++p_d1;
            if (p_d1 < d1.size() && d1[p_d1].val == e.val) continue;
            d2.push_back(e);
        }
        d2_raw.clear();
        d2_raw.shrink_to_fit();
        stats.d2_unique = d2.size();
        bloom_d2.init(d2.size(), 12, 4096);
        for (const auto& e : d2) bloom_d2.add(e.val);

        if (!build_d3) {
            d3.clear();
            d3_bucket_off.fill(0);
            stats.total_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_start).count();
            return;
        }

        // --- Stage 3: D3 = (D2 op B) U (D1 op D1) via 1024 log-buckets ---
        int n_thr = std::max(1, num_threads);
#ifdef _OPENMP
        omp_set_num_threads(n_thr);
#else
        n_thr = 1;
#endif
        std::vector<std::vector<std::vector<D3Entry>>> tl_buckets(
            static_cast<std::size_t>(n_thr),
            std::vector<std::vector<D3Entry>>(kNumLogBuckets));

        const std::size_t n2 = d2.size();
#ifdef _OPENMP
#pragma omp parallel num_threads(n_thr)
#endif
        {
#ifdef _OPENMP
            const int tid = omp_get_thread_num();
#else
            const int tid = 0;
#endif
            auto& my_buckets = tl_buckets[static_cast<std::size_t>(tid)];
            auto push_entry = [&](uint64_t v, uint64_t rec) {
                my_buckets[static_cast<std::size_t>(log_bucket(v))].push_back({v, rec});
            };

#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
            for (std::size_t i = 0; i < n2; ++i) {
                const uint64_t a = d2[i].val;
                for (std::size_t j = 0; j < nb; ++j) {
                    const uint64_t b = bank_vals[j];
                    uint64_t v = 0;
                    if (try_apply(Op::Add, a, b, value_limit, v)) {
                        push_entry(v, D3Entry::pack_d2_b(Op::Add, false, static_cast<uint32_t>(i), static_cast<uint32_t>(j)));
                    }
                    if (try_apply(Op::Mul, a, b, value_limit, v)) {
                        push_entry(v, D3Entry::pack_d2_b(Op::Mul, false, static_cast<uint32_t>(i), static_cast<uint32_t>(j)));
                    }
                    if (a > b) {
                        if (try_apply(Op::Sub, a, b, value_limit, v)) {
                            push_entry(v, D3Entry::pack_d2_b(Op::Sub, false, static_cast<uint32_t>(i), static_cast<uint32_t>(j)));
                        }
                    } else if (b > a) {
                        if (try_apply(Op::Sub, b, a, value_limit, v)) {
                            push_entry(v, D3Entry::pack_d2_b(Op::Sub, true, static_cast<uint32_t>(i), static_cast<uint32_t>(j)));
                        }
                    }
                    if (a >= b && (a % b == 0)) {
                        v = a / b;
                        if (v >= 1 && v <= value_limit) {
                            push_entry(v, D3Entry::pack_d2_b(Op::Div, false, static_cast<uint32_t>(i), static_cast<uint32_t>(j)));
                        }
                    }
                    if (b >= a && (b % a == 0)) {
                        v = b / a;
                        if (v >= 1 && v <= value_limit) {
                            push_entry(v, D3Entry::pack_d2_b(Op::Div, true, static_cast<uint32_t>(i), static_cast<uint32_t>(j)));
                        }
                    }
                }
            }

            if (include_d1_d1) {
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 16)
#endif
                for (std::size_t i = 0; i < n1; ++i) {
                    const uint64_t a = d1[i].val;
                    for (std::size_t j = i; j < n1; ++j) {
                        const uint64_t b = d1[j].val;
                        uint64_t v = 0;
                        if (try_apply(Op::Add, a, b, value_limit, v)) {
                            push_entry(v, D3Entry::pack_d1_d1(Op::Add, static_cast<uint32_t>(i), static_cast<uint32_t>(j)));
                        }
                        if (try_apply(Op::Mul, a, b, value_limit, v)) {
                            push_entry(v, D3Entry::pack_d1_d1(Op::Mul, static_cast<uint32_t>(i), static_cast<uint32_t>(j)));
                        }
                        if (a > b) {
                            v = a - b;
                            if (v <= value_limit) {
                                push_entry(v, D3Entry::pack_d1_d1(Op::Sub, static_cast<uint32_t>(i), static_cast<uint32_t>(j)));
                            }
                        } else if (b > a) {
                            v = b - a;
                            if (v <= value_limit) {
                                push_entry(v, D3Entry::pack_d1_d1(Op::Sub, static_cast<uint32_t>(j), static_cast<uint32_t>(i)));
                            }
                        }
                        if (a >= b && (a % b == 0)) {
                            v = a / b;
                            if (v >= 1 && v <= value_limit) {
                                push_entry(v, D3Entry::pack_d1_d1(Op::Div, static_cast<uint32_t>(i), static_cast<uint32_t>(j)));
                            }
                        }
                        if (i != j && b >= a && (b % a == 0)) {
                            v = b / a;
                            if (v >= 1 && v <= value_limit) {
                                push_entry(v, D3Entry::pack_d1_d1(Op::Div, static_cast<uint32_t>(j), static_cast<uint32_t>(i)));
                            }
                        }
                    }
                }
            }
        }

        std::vector<std::vector<D3Entry>> buckets(kNumLogBuckets);
        std::array<std::size_t, kNumLogBuckets> uniq_cnt{};

#ifdef _OPENMP
#pragma omp parallel for num_threads(n_thr) schedule(dynamic, 4)
#endif
        for (int b = 0; b < kNumLogBuckets; ++b) {
            std::size_t tot = 0;
            for (int t = 0; t < n_thr; ++t) {
                tot += tl_buckets[static_cast<std::size_t>(t)][static_cast<std::size_t>(b)].size();
            }
            if (tot == 0) continue;
            auto& dst = buckets[static_cast<std::size_t>(b)];
            dst.reserve(tot);
            for (int t = 0; t < n_thr; ++t) {
                auto& src = tl_buckets[static_cast<std::size_t>(t)][static_cast<std::size_t>(b)];
                dst.insert(dst.end(), src.begin(), src.end());
                std::vector<D3Entry>().swap(src);
            }
            std::sort(dst.begin(), dst.end(), [](const D3Entry& x, const D3Entry& y) {
                if (x.val != y.val) return x.val < y.val;
                return (x.recipe & 1ULL) < (y.recipe & 1ULL) ||
                       ((x.recipe & 1ULL) == (y.recipe & 1ULL) && x.recipe < y.recipe);
            });

            const uint64_t min_v = dst.front().val;
            std::size_t ib = static_cast<std::size_t>(
                std::lower_bound(bank_sorted.begin(), bank_sorted.end(), std::make_pair(min_v, uint32_t{0})) - bank_sorted.begin());
            std::size_t i1 = static_cast<std::size_t>(
                std::lower_bound(d1.begin(), d1.end(), min_v, [](const D1Entry& e, uint64_t v) { return e.val < v; }) - d1.begin());
            std::size_t i2 = static_cast<std::size_t>(
                std::lower_bound(d2.begin(), d2.end(), min_v, [](const D2Entry& e, uint64_t v) { return e.val < v; }) - d2.begin());

            std::size_t w = 0;
            uint64_t prev_v = 0;
            for (std::size_t r = 0; r < dst.size(); ++r) {
                uint64_t v = dst[r].val;
                if (w > 0 && v == prev_v) continue;
                while (ib < bank_sorted.size() && bank_sorted[ib].first < v) ++ib;
                if (ib < bank_sorted.size() && bank_sorted[ib].first == v) {
                    prev_v = v;
                    continue;
                }
                while (i1 < d1.size() && d1[i1].val < v) ++i1;
                if (i1 < d1.size() && d1[i1].val == v) {
                    prev_v = v;
                    continue;
                }
                while (i2 < d2.size() && d2[i2].val < v) ++i2;
                if (i2 < d2.size() && d2[i2].val == v) {
                    prev_v = v;
                    continue;
                }
                dst[w++] = dst[r];
                prev_v = v;
            }
            dst.resize(w);
            uniq_cnt[static_cast<std::size_t>(b)] = w;
        }
        tl_buckets.clear();
        tl_buckets.shrink_to_fit();

        std::size_t exact_uniq = 0;
        for (std::size_t c : uniq_cnt) exact_uniq += c;
        stats.d3_unique_exact = exact_uniq;

        std::array<std::size_t, kNumLogBuckets> keep_cnt = uniq_cnt;
        if (max_d3 > 0 && exact_uniq > max_d3) {
            const double scale = static_cast<double>(max_d3) / static_cast<double>(exact_uniq);
            for (int b = 0; b < kNumLogBuckets; ++b) {
                std::size_t u = uniq_cnt[static_cast<std::size_t>(b)];
                if (u == 0) continue;
                std::size_t k = static_cast<std::size_t>(static_cast<double>(u) * scale);
                if (k == 0) k = 1;
                if (k > u) k = u;
                keep_cnt[static_cast<std::size_t>(b)] = k;
            }
        }

        d3_bucket_off[0] = 0;
        for (int b = 0; b < kNumLogBuckets; ++b) {
            d3_bucket_off[static_cast<std::size_t>(b + 1)] =
                d3_bucket_off[static_cast<std::size_t>(b)] + keep_cnt[static_cast<std::size_t>(b)];
        }
        const std::size_t total_kept = d3_bucket_off[kNumLogBuckets];
        stats.d3_kept = total_kept;

        d3.resize(total_kept);
#ifdef _OPENMP
#pragma omp parallel for num_threads(n_thr) schedule(dynamic, 8)
#endif
        for (int b = 0; b < kNumLogBuckets; ++b) {
            const std::size_t u = uniq_cnt[static_cast<std::size_t>(b)];
            const std::size_t k = keep_cnt[static_cast<std::size_t>(b)];
            if (k == 0) continue;
            const auto& src = buckets[static_cast<std::size_t>(b)];
            const std::size_t off = d3_bucket_off[static_cast<std::size_t>(b)];
            if (k == u) {
                std::copy(src.begin(), src.end(), d3.begin() + static_cast<std::ptrdiff_t>(off));
            } else {
                for (std::size_t j = 0; j < k; ++j) {
                    std::size_t src_idx = (j * u) / k;
                    d3[off + j] = src[src_idx];
                }
            }
            std::vector<D3Entry>().swap(buckets[static_cast<std::size_t>(b)]);
        }
        buckets.clear();
        buckets.shrink_to_fit();

        bloom_d3.init(d3.size(), 10, 4096);
        for (const auto& e : d3) {
            bloom_d3.add(e.val);
        }
        stats.total_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_start).count();
    }

    // --- Exact Lookups ---
    inline int find_bank(uint64_t val) const noexcept {
        auto it = std::lower_bound(
            bank_sorted.begin(), bank_sorted.end(), std::make_pair(val, uint32_t{0}));
        if (it != bank_sorted.end() && it->first == val) return static_cast<int>(it->second);
        return -1;
    }

    inline int find_d1(uint64_t val) const noexcept {
        auto it = std::lower_bound(
            d1.begin(), d1.end(), val, [](const D1Entry& e, uint64_t v) { return e.val < v; });
        if (it != d1.end() && it->val == val) return static_cast<int>(it - d1.begin());
        return -1;
    }

    inline int find_d2(uint64_t val) const noexcept {
        if (val == 0 || !bloom_d2.may_contain(val)) return -1;
        auto it = std::lower_bound(
            d2.begin(), d2.end(), val, [](const D2Entry& e, uint64_t v) { return e.val < v; });
        if (it != d2.end() && it->val == val) return static_cast<int>(it - d2.begin());
        return -1;
    }

    inline int64_t find_d3(uint64_t val) const noexcept {
        if (!has_d3 || val == 0 || d3.empty() || !bloom_d3.may_contain(val)) return -1;
        const int b = log_bucket(val);
        const std::size_t lo = d3_bucket_off[static_cast<std::size_t>(b)];
        const std::size_t hi = d3_bucket_off[static_cast<std::size_t>(b + 1)];
        if (lo == hi) return -1;
        auto it = std::lower_bound(
            d3.begin() + static_cast<std::ptrdiff_t>(lo),
            d3.begin() + static_cast<std::ptrdiff_t>(hi),
            val,
            [](const D3Entry& e, uint64_t v) { return e.val < v; });
        if (it != d3.begin() + static_cast<std::ptrdiff_t>(hi) && it->val == val) {
            return static_cast<int64_t>(it - d3.begin());
        }
        return -1;
    }

    inline std::size_t d2_lower_bound(uint64_t val) const noexcept {
        auto it = std::lower_bound(
            d2.begin(), d2.end(), val, [](const D2Entry& e, uint64_t v) { return e.val < v; });
        return static_cast<std::size_t>(it - d2.begin());
    }

    inline std::size_t d2_upper_bound(uint64_t val) const noexcept {
        auto it = std::upper_bound(
            d2.begin(), d2.end(), val, [](uint64_t v, const D2Entry& e) { return v < e.val; });
        return static_cast<std::size_t>(it - d2.begin());
    }

    inline std::size_t d3_lower_bound(uint64_t val) const noexcept {
        if (!has_d3 || d3.empty() || val == 0) return 0;
        if (val > d3.back().val) return d3.size();
        int b = log_bucket(val);
        std::size_t lo = d3_bucket_off[static_cast<std::size_t>(b)];
        std::size_t hi = d3_bucket_off[static_cast<std::size_t>(b + 1)];
        auto it = std::lower_bound(
            d3.begin() + static_cast<std::ptrdiff_t>(lo),
            d3.begin() + static_cast<std::ptrdiff_t>(hi),
            val,
            [](const D3Entry& e, uint64_t v) { return e.val < v; });
        return static_cast<std::size_t>(it - d3.begin());
    }

    inline std::size_t d3_upper_bound(uint64_t val) const noexcept {
        if (!has_d3 || d3.empty() || val == 0) return 0;
        if (val >= d3.back().val) return d3.size();
        int b = log_bucket(val);
        std::size_t lo = d3_bucket_off[static_cast<std::size_t>(b)];
        std::size_t hi = d3_bucket_off[static_cast<std::size_t>(b + 1)];
        auto it = std::upper_bound(
            d3.begin() + static_cast<std::ptrdiff_t>(lo),
            d3.begin() + static_cast<std::ptrdiff_t>(hi),
            val,
            [](uint64_t v, const D3Entry& e) { return v < e.val; });
        return static_cast<std::size_t>(it - d3.begin());
    }

    // Exact bitmask of bank indices (0..63) used by an expression.
    inline uint64_t mask_d1(uint32_t idx) const noexcept {
        const auto& e = d1[idx];
        return (1ULL << e.lhs_b()) | (1ULL << e.rhs_b());
    }

    inline uint64_t mask_d2(uint32_t idx) const noexcept {
        const auto& e = d2[idx];
        return mask_d1(e.d1_idx()) | (1ULL << e.b_idx());
    }

    inline uint64_t mask_d3(uint32_t idx) const noexcept {
        const auto& e = d3[idx];
        if (!e.is_d1_d1()) {
            return mask_d2(e.d2_idx()) | (1ULL << e.b_idx());
        }
        return mask_d1(e.lhs_d1()) | mask_d1(e.rhs_d1());
    }

    inline uint64_t mask_expr(const ExprRef& ref) const noexcept {
        switch (ref.level) {
            case ExprLevel::B:  return (1ULL << ref.idx);
            case ExprLevel::D1: return mask_d1(ref.idx);
            case ExprLevel::D2: return mask_d2(ref.idx);
            case ExprLevel::D3: return mask_d3(ref.idx);
            default:            return ~0ULL;
        }
    }
};

}  // namespace d3wc
