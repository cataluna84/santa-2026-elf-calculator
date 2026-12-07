#pragma once

// Clean-room 64-bit Recipe encoding, FlatU64Set, and Parallel Quantile-Partitioned D3 Table.

#include <omp.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <vector>

#include "bank.hpp"
#include "verifier.hpp"

namespace d3mitm {

// Operation codes for Recipe64 (3 bits)
inline constexpr uint8_t OP_ADD  = 0;  // cur + rhs
inline constexpr uint8_t OP_SUB  = 1;  // cur - rhs
inline constexpr uint8_t OP_RSUB = 2;  // rhs - cur
inline constexpr uint8_t OP_MUL  = 3;  // cur * rhs
inline constexpr uint8_t OP_DIV  = 4;  // cur / rhs
inline constexpr uint8_t OP_RDIV = 5;  // rhs / cur

// Register sentinel: refers to the current scratch register r0 itself (for r0+r0, r0*r0).
inline constexpr uint8_t REG_SELF = 63;

// Compact 64-bit encoding of any 0..3 op 1-scratch-reg chain over Bank B:
//   len=0: bank[b1]
//   len=1: bank[b1] op1 bank[b2]
//   len=2: (bank[b1] op1 bank[b2]) op2 reg(b3)
//   len=3: ((bank[b1] op1 bank[b2]) op2 reg(b3)) op3 reg(b4)
struct Recipe64 {
    uint64_t code = 0;

    static constexpr Recipe64 make_bank(uint8_t b1) noexcept {
        return Recipe64{uint64_t(0) | (uint64_t(b1) << 3)};
    }
    static constexpr Recipe64 make_d1(uint8_t b1, uint8_t op1, uint8_t b2) noexcept {
        return Recipe64{
            uint64_t(1)
            | (uint64_t(b1) << 3)
            | (uint64_t(b2) << 9)
            | (uint64_t(op1) << 27)};
    }
    static constexpr Recipe64 extend_d2(Recipe64 d1, uint8_t op2, uint8_t b3) noexcept {
        uint64_t c = (d1.code & ~uint64_t(3)) | uint64_t(2);
        c |= (uint64_t(b3) << 15) | (uint64_t(op2) << 30);
        return Recipe64{c};
    }
    static constexpr Recipe64 extend_d3(Recipe64 d2, uint8_t op3, uint8_t b4) noexcept {
        uint64_t c = (d2.code & ~uint64_t(3)) | uint64_t(3);
        c |= (uint64_t(b4) << 21) | (uint64_t(op3) << 33);
        return Recipe64{c};
    }

    constexpr uint8_t len() const noexcept { return static_cast<uint8_t>(code & 3ULL); }
    constexpr uint8_t b1() const noexcept { return static_cast<uint8_t>((code >> 3) & 63ULL); }
    constexpr uint8_t b2() const noexcept { return static_cast<uint8_t>((code >> 9) & 63ULL); }
    constexpr uint8_t b3() const noexcept { return static_cast<uint8_t>((code >> 15) & 63ULL); }
    constexpr uint8_t b4() const noexcept { return static_cast<uint8_t>((code >> 21) & 63ULL); }
    constexpr uint8_t op1() const noexcept { return static_cast<uint8_t>((code >> 27) & 7ULL); }
    constexpr uint8_t op2() const noexcept { return static_cast<uint8_t>((code >> 30) & 7ULL); }
    constexpr uint8_t op3() const noexcept { return static_cast<uint8_t>((code >> 33) & 7ULL); }
};

inline santa2026::Instruction make_step_inst(int cur_reg, uint8_t op, uint8_t rhs_code, int dst_reg) noexcept {
    int rhs = (rhs_code == REG_SELF) ? cur_reg : static_cast<int>(rhs_code);
    switch (op) {
        case OP_ADD:  return santa2026::Instruction{'+', cur_reg, rhs, dst_reg};
        case OP_SUB:  return santa2026::Instruction{'-', cur_reg, rhs, dst_reg};
        case OP_RSUB: return santa2026::Instruction{'-', rhs, cur_reg, dst_reg};
        case OP_MUL:  return santa2026::Instruction{'*', cur_reg, rhs, dst_reg};
        case OP_DIV:  return santa2026::Instruction{'/', cur_reg, rhs, dst_reg};
        case OP_RDIV: return santa2026::Instruction{'/', rhs, cur_reg, dst_reg};
        default:      return santa2026::Instruction{'+', cur_reg, rhs, dst_reg};
    }
}

// Emit instructions for Recipe64 into dst_reg (only touches dst_reg!).
// Returns the register holding the resulting value (which is b1 if len==0, else dst_reg).
inline int emit_recipe(Recipe64 r, int dst_reg, std::vector<santa2026::Instruction>& out) {
    const uint8_t l = r.len();
    if (l == 0) {
        return static_cast<int>(r.b1());
    }
    out.push_back(make_step_inst(static_cast<int>(r.b1()), r.op1(), r.b2(), dst_reg));
    if (l >= 2) {
        out.push_back(make_step_inst(dst_reg, r.op2(), r.b3(), dst_reg));
    }
    if (l >= 3) {
        out.push_back(make_step_inst(dst_reg, r.op3(), r.b4(), dst_reg));
    }
    return dst_reg;
}

// Evaluate Recipe64 against bank values and value_limit (for verification / tests).
inline bool eval_recipe(Recipe64 r, const std::vector<uint64_t>& bank, uint64_t limit, uint64_t& out_val) {
    auto apply = [&](uint64_t cur, uint8_t op, uint64_t rhs, uint64_t& res) -> bool {
        switch (op) {
            case OP_ADD:
                if (static_cast<u128>(cur) + rhs > limit) return false;
                res = cur + rhs;
                return res >= 1;
            case OP_SUB:
                if (cur <= rhs) return false;
                res = cur - rhs;
                return res >= 1 && res <= limit;
            case OP_RSUB:
                if (rhs <= cur) return false;
                res = rhs - cur;
                return res >= 1 && res <= limit;
            case OP_MUL:
                if (static_cast<u128>(cur) * rhs > limit) return false;
                res = cur * rhs;
                return res >= 1;
            case OP_DIV:
                if (rhs == 0 || cur % rhs != 0) return false;
                res = cur / rhs;
                return res >= 1 && res <= limit;
            case OP_RDIV:
                if (cur == 0 || rhs % cur != 0) return false;
                res = rhs / cur;
                return res >= 1 && res <= limit;
            default:
                return false;
        }
    };
    const uint8_t l = r.len();
    uint64_t v = bank[r.b1()];
    if (l == 0) {
        out_val = v;
        return true;
    }
    if (!apply(v, r.op1(), bank[r.b2()], v)) return false;
    if (l >= 2) {
        uint64_t rhs = (r.b3() == REG_SELF) ? v : bank[r.b3()];
        if (!apply(v, r.op2(), rhs, v)) return false;
    }
    if (l >= 3) {
        uint64_t rhs = (r.b4() == REG_SELF) ? v : bank[r.b4()];
        if (!apply(v, r.op3(), rhs, v)) return false;
    }
    out_val = v;
    return true;
}

// Fast 64-bit hash with strong avalanche
inline uint64_t hash_u64(uint64_t x) noexcept {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33;
    return x;
}

// Flat open-addressed uint64_t hash set (0 = empty sentinel; all puzzle values >= 1).
struct FlatU64Set {
    std::vector<uint64_t> table;
    uint64_t mask = 0;

    void clear() {
        std::vector<uint64_t>().swap(table);
        mask = 0;
    }

    void init_for_size(std::size_t n_items, std::size_t max_cap = (std::size_t(1) << 28)) {
        std::size_t cap = 16;
        // Target load factor <= 0.625 (cap >= 1.6 * n_items)
        const std::size_t need = (n_items * 8) / 5 + 16;
        while (cap < need && cap < max_cap) cap <<= 1;
        table.assign(cap, 0ULL);
        mask = static_cast<uint64_t>(cap - 1);
    }

    inline bool insert_serial(uint64_t key) noexcept {
        uint64_t slot = hash_u64(key) & mask;
        while (true) {
            uint64_t cur = table[slot];
            if (cur == 0ULL) {
                table[slot] = key;
                return true;
            }
            if (cur == key) return false;
            slot = (slot + 1) & mask;
        }
    }

    // Parallel lock-free insert of guaranteed-unique non-zero keys.
    void build_from_unique_parallel(const std::vector<uint64_t>& vals, int threads) {
        init_for_size(vals.size());
        if (vals.empty()) return;
        uint64_t* raw = table.data();
        const uint64_t m = mask;
        const std::size_t n = vals.size();

        #pragma omp parallel for schedule(static) num_threads(threads)
        for (std::size_t i = 0; i < n; ++i) {
            const uint64_t key = vals[i];
            uint64_t slot = hash_u64(key) & m;
            while (true) {
                std::atomic_ref<uint64_t> cell(raw[slot]);
                uint64_t cur = cell.load(std::memory_order_relaxed);
                if (cur == 0ULL) {
                    if (cell.compare_exchange_weak(cur, key, std::memory_order_relaxed)) {
                        break;
                    }
                }
                if (cur == key) break;
                slot = (slot + 1) & m;
            }
        }
    }

    inline void prefetch(uint64_t key) const noexcept {
        __builtin_prefetch(&table[hash_u64(key) & mask], 0, 1);
    }

    inline bool contains(uint64_t key) const noexcept {
        if (key == 0ULL || table.empty()) return false;
        uint64_t slot = hash_u64(key) & mask;
        while (true) {
            uint64_t cur = table[slot];
            if (cur == key) return true;
            if (cur == 0ULL) return false;
            slot = (slot + 1) & mask;
        }
    }

    std::size_t bytes() const noexcept {
        return table.size() * sizeof(uint64_t);
    }
};

struct ValRec {
    uint64_t val;
    Recipe64 rec;
};

struct D3BuildStats {
    std::size_t n_bank = 0;
    std::size_t n_d1 = 0;
    std::size_t n_d2 = 0;
    std::size_t n_d3_raw = 0;
    std::size_t n_d3 = 0;
    double t_d1_ms = 0.0;
    double t_d2_ms = 0.0;
    double t_d3_gen_ms = 0.0;
    double t_d3_sort_ms = 0.0;
    double t_d3_ht_ms = 0.0;
    double t_total_ms = 0.0;
    std::size_t ram_bytes = 0;
};

struct D3Table {
    uint64_t value_limit = 0;
    std::vector<uint64_t> bank;
    FlatU64Set bank_set;
    uint64_t bank_max = 0;

    // D1 (sorted by val)
    std::vector<uint64_t> d1_vals;
    std::vector<Recipe64> d1_recs;
    FlatU64Set d1_set;

    // D2 (sorted by val)
    std::vector<uint64_t> d2_vals;
    std::vector<Recipe64> d2_recs;
    FlatU64Set d2_set;

    // D3 (globally sorted by val)
    std::vector<uint64_t> d3_vals;
    std::vector<Recipe64> d3_recs;
    FlatU64Set d3_set;

    // Exact bit-length offsets into d3_vals: bit_offset[b]..bit_offset[b+1] have bit_len == b.
    std::array<std::size_t, 66> bit_offset{};
    std::array<std::size_t, 65> bit_count{};

    D3BuildStats stats{};

    // Lookup recipe in sorted vals array via binary search (only called on hits!).
    static bool find_recipe(
        const std::vector<uint64_t>& vals,
        const std::vector<Recipe64>& recs,
        uint64_t val,
        Recipe64& out_rec) noexcept {
        auto it = std::lower_bound(vals.begin(), vals.end(), val);
        if (it != vals.end() && *it == val) {
            out_rec = recs[static_cast<std::size_t>(it - vals.begin())];
            return true;
        }
        return false;
    }

    int find_bank(uint64_t val) const noexcept {
        for (std::size_t i = 0; i < bank.size(); ++i) {
            if (bank[i] == val) return static_cast<int>(i);
        }
        return -1;
    }

    bool find_d1(uint64_t val, Recipe64& out) const noexcept {
        if (!d1_set.contains(val)) return false;
        return find_recipe(d1_vals, d1_recs, val, out);
    }

    bool find_d2(uint64_t val, Recipe64& out) const noexcept {
        if (!d2_set.contains(val)) return false;
        return find_recipe(d2_vals, d2_recs, val, out);
    }

    bool find_d3(uint64_t val, Recipe64& out) const noexcept {
        if (!d3_set.contains(val)) return false;
        return find_recipe(d3_vals, d3_recs, val, out);
    }

    // Build D1, D2, D3 in parallel with strict RAM ceiling.
    // max_d3_raw caps total raw D3 pairs before dedup (~150M = 2.4 GB raw).
    // max_d3_unique caps final unique D3 entries (~110M -> vals+recs+ht <= 3.9 GB).
    void build(
        const std::vector<uint64_t>& bank_vals,
        uint64_t limit,
        int threads = 4,
        std::size_t max_d3_raw = 140000000ULL,
        std::size_t max_d3_unique = 105000000ULL,
        bool build_d3 = true) {
        using Clock = std::chrono::steady_clock;
        auto t0 = Clock::now();

        value_limit = limit;
        bank = bank_vals;
        const int K = static_cast<int>(bank.size());
        stats = D3BuildStats{};
        stats.n_bank = bank.size();

        bank_set.init_for_size(bank.size() + 8);
        bank_max = 0;
        for (uint64_t v : bank) {
            bank_set.insert_serial(v);
            if (v > bank_max) bank_max = v;
        }

        // --- 1. Build D1 ---
        {
            auto ts = Clock::now();
            std::vector<ValRec> raw1;
            raw1.reserve(static_cast<std::size_t>(K) * K * 3);
            for (int i = 0; i < K; ++i) {
                const uint64_t a = bank[static_cast<std::size_t>(i)];
                for (int j = i; j < K; ++j) {
                    const uint64_t b = bank[static_cast<std::size_t>(j)];
                    if (static_cast<u128>(a) + b <= limit) {
                        uint64_t v = a + b;
                        if (!bank_set.contains(v)) {
                            raw1.push_back({v, Recipe64::make_d1(uint8_t(i), OP_ADD, uint8_t(j))});
                        }
                    }
                    if (a > b) {
                        uint64_t v = a - b;
                        if (!bank_set.contains(v)) {
                            raw1.push_back({v, Recipe64::make_d1(uint8_t(i), OP_SUB, uint8_t(j))});
                        }
                    } else if (b > a) {
                        uint64_t v = b - a;
                        if (!bank_set.contains(v)) {
                            raw1.push_back({v, Recipe64::make_d1(uint8_t(j), OP_SUB, uint8_t(i))});
                        }
                    }
                    if (static_cast<u128>(a) * b <= limit) {
                        uint64_t v = a * b;
                        if (!bank_set.contains(v)) {
                            raw1.push_back({v, Recipe64::make_d1(uint8_t(i), OP_MUL, uint8_t(j))});
                        }
                    }
                    if (b > 1 && a % b == 0) {
                        uint64_t v = a / b;
                        if (!bank_set.contains(v)) {
                            raw1.push_back({v, Recipe64::make_d1(uint8_t(i), OP_DIV, uint8_t(j))});
                        }
                    }
                    if (i != j && a > 1 && b % a == 0) {
                        uint64_t v = b / a;
                        if (!bank_set.contains(v)) {
                            raw1.push_back({v, Recipe64::make_d1(uint8_t(j), OP_DIV, uint8_t(i))});
                        }
                    }
                }
            }
            std::sort(raw1.begin(), raw1.end(), [](const ValRec& x, const ValRec& y) {
                return x.val < y.val;
            });
            d1_vals.clear();
            d1_recs.clear();
            d1_vals.reserve(raw1.size());
            d1_recs.reserve(raw1.size());
            uint64_t prev = 0;
            for (const auto& vr : raw1) {
                if (vr.val != prev) {
                    d1_vals.push_back(vr.val);
                    d1_recs.push_back(vr.rec);
                    prev = vr.val;
                }
            }
            d1_set.init_for_size(d1_vals.size());
            for (uint64_t v : d1_vals) d1_set.insert_serial(v);
            stats.n_d1 = d1_vals.size();
            stats.t_d1_ms = std::chrono::duration<double, std::milli>(Clock::now() - ts).count();
        }

        // --- 2. Build D2 ---
        {
            auto ts = Clock::now();
            const std::size_t n1 = d1_vals.size();
            std::vector<std::vector<ValRec>> thread_raw(static_cast<std::size_t>(threads));
            #pragma omp parallel num_threads(threads)
            {
                const int tid = omp_get_thread_num();
                auto& local = thread_raw[static_cast<std::size_t>(tid)];
                local.reserve((n1 * static_cast<std::size_t>(K) * 4) / static_cast<std::size_t>(threads) + 1024);

                #pragma omp for schedule(static)
                for (std::size_t idx = 0; idx < n1; ++idx) {
                    const uint64_t x = d1_vals[idx];
                    const Recipe64 rx = d1_recs[idx];
                    auto push_d2 = [&](uint64_t v, uint8_t op, uint8_t breg) {
                        if (v >= 1 && v <= limit && !bank_set.contains(v) && !d1_set.contains(v)) {
                            local.push_back({v, Recipe64::extend_d2(rx, op, breg)});
                        }
                    };
                    // Self-ops: x + x, x * x
                    if (static_cast<u128>(x) + x <= limit) push_d2(x + x, OP_ADD, REG_SELF);
                    if (static_cast<u128>(x) * x <= limit) push_d2(x * x, OP_MUL, REG_SELF);

                    for (int bi = 0; bi < K; ++bi) {
                        const uint64_t b = bank[static_cast<std::size_t>(bi)];
                        const uint8_t br = static_cast<uint8_t>(bi);
                        if (static_cast<u128>(x) + b <= limit) push_d2(x + b, OP_ADD, br);
                        if (x > b) push_d2(x - b, OP_SUB, br);
                        else if (b > x) push_d2(b - x, OP_RSUB, br);
                        if (b > 1 && static_cast<u128>(x) * b <= limit) push_d2(x * b, OP_MUL, br);
                        if (b > 1 && x % b == 0) push_d2(x / b, OP_DIV, br);
                        if (x > 1 && b >= x && b % x == 0) push_d2(b / x, OP_RDIV, br);
                    }
                }
            }
            std::size_t total2 = 0;
            for (const auto& tv : thread_raw) total2 += tv.size();
            std::vector<ValRec> raw2;
            raw2.reserve(total2);
            for (auto& tv : thread_raw) {
                raw2.insert(raw2.end(), tv.begin(), tv.end());
                std::vector<ValRec>().swap(tv);
            }
            std::sort(raw2.begin(), raw2.end(), [](const ValRec& x, const ValRec& y) {
                return x.val < y.val;
            });
            d2_vals.clear();
            d2_recs.clear();
            d2_vals.reserve(raw2.size());
            d2_recs.reserve(raw2.size());
            uint64_t prev = 0;
            for (const auto& vr : raw2) {
                if (vr.val != prev) {
                    d2_vals.push_back(vr.val);
                    d2_recs.push_back(vr.rec);
                    prev = vr.val;
                }
            }
            std::vector<ValRec>().swap(raw2);
            d2_set.build_from_unique_parallel(d2_vals, threads);
            stats.n_d2 = d2_vals.size();
            stats.t_d2_ms = std::chrono::duration<double, std::milli>(Clock::now() - ts).count();
        }

        if (!build_d3 || d2_vals.empty()) {
            d3_vals.clear();
            d3_recs.clear();
            d3_set.clear();
            bit_offset.fill(0);
            bit_count.fill(0);
            stats.t_total_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
            return;
        }

        // --- 3. Build D3 (256-bucket parallel quantile-partitioned sort & dedup) ---
        constexpr int P = 256;
        const std::size_t n2 = d2_vals.size();

        // Precompute splitters from a fast uniform stride sample of D2
        std::array<uint64_t, P - 1> splitters{};
        {
            const std::size_t stride = std::max<std::size_t>(1, n2 / 1500);
            std::vector<uint64_t> sample;
            sample.reserve(250000);
            for (std::size_t idx = 0; idx < n2; idx += stride) {
                const uint64_t y = d2_vals[idx];
                for (int bi = 0; bi < K; ++bi) {
                    const uint64_t b = bank[static_cast<std::size_t>(bi)];
                    if (static_cast<u128>(y) + b <= limit) sample.push_back(y + b);
                    if (y > b) sample.push_back(y - b);
                    else if (b > y) sample.push_back(b - y);
                    if (b > 1 && static_cast<u128>(y) * b <= limit) sample.push_back(y * b);
                }
            }
            if (sample.empty()) {
                for (int i = 0; i < P - 1; ++i) splitters[static_cast<std::size_t>(i)] = uint64_t(i + 1);
            } else {
                std::sort(sample.begin(), sample.end());
                for (int i = 0; i < P - 1; ++i) {
                    std::size_t pos = ((i + 1) * sample.size()) / P;
                    if (pos >= sample.size()) pos = sample.size() - 1;
                    splitters[static_cast<std::size_t>(i)] = sample[pos];
                }
            }
        }

        auto bucket_of = [&](uint64_t v) noexcept -> int {
            int lo = 0, hi = P - 1;
            while (lo < hi) {
                int mid = (lo + hi) >> 1;
                if (v <= splitters[static_cast<std::size_t>(mid)]) hi = mid;
                else lo = mid + 1;
            }
            return lo;
        };

        // Pass 1: Parallel generation into 256 value-range buckets
        auto ts_gen = Clock::now();
        std::vector<std::vector<ValRec>> buckets(P);
        std::array<omp_lock_t, P> locks;
        for (int p = 0; p < P; ++p) {
            omp_init_lock(&locks[static_cast<std::size_t>(p)]);
            buckets[static_cast<std::size_t>(p)].reserve(std::min<std::size_t>(max_d3_raw / P + 4096, 600000));
        }

        // If expected raw size exceeds max_d3_raw, sample D2 evenly (keep full coverage across all bit scales!).
        const double est_raw = static_cast<double>(n2) * static_cast<double>(K) * 3.8;
        const std::size_t step_num = (est_raw > static_cast<double>(max_d3_raw))
                                         ? static_cast<std::size_t>(std::ceil(est_raw / static_cast<double>(max_d3_raw)))
                                         : 1;
        // More precise fractional thinning: keep idx if (idx * keep_pct) / 1000 changes, or simple mod
        const uint64_t keep_thresh = (est_raw > static_cast<double>(max_d3_raw))
                                         ? static_cast<uint64_t>((static_cast<double>(max_d3_raw) / est_raw) * 10000.0)
                                         : 10000ULL;
        (void)step_num;

        std::atomic<std::size_t> total_raw_count{0};

        #pragma omp parallel num_threads(threads)
        {
            constexpr std::size_t kBufCap = 256;
            std::vector<std::vector<ValRec>> lbuf(P);
            for (int p = 0; p < P; ++p) lbuf[static_cast<std::size_t>(p)].reserve(kBufCap);

            auto flush_one = [&](int p) {
                auto& lb = lbuf[static_cast<std::size_t>(p)];
                if (lb.empty()) return;
                omp_set_lock(&locks[static_cast<std::size_t>(p)]);
                auto& dst = buckets[static_cast<std::size_t>(p)];
                dst.insert(dst.end(), lb.begin(), lb.end());
                omp_unset_lock(&locks[static_cast<std::size_t>(p)]);
                total_raw_count.fetch_add(lb.size(), std::memory_order_relaxed);
                lb.clear();
            };

            auto emit = [&](uint64_t v, Recipe64 rec) {
                int p = bucket_of(v);
                auto& lb = lbuf[static_cast<std::size_t>(p)];
                lb.push_back({v, rec});
                if (lb.size() >= kBufCap) flush_one(p);
            };

            #pragma omp for schedule(dynamic, 512)
            for (std::size_t idx = 0; idx < n2; ++idx) {
                if (keep_thresh < 10000ULL && ((idx * 2654435761ULL) % 10000ULL) >= keep_thresh) {
                    continue;
                }
                const uint64_t y = d2_vals[idx];
                const Recipe64 ry = d2_recs[idx];

                // Self-ops: y + y, y * y
                if (static_cast<u128>(y) + y <= limit) {
                    emit(y + y, Recipe64::extend_d3(ry, OP_ADD, REG_SELF));
                }
                if (static_cast<u128>(y) * y <= limit) {
                    emit(y * y, Recipe64::extend_d3(ry, OP_MUL, REG_SELF));
                }

                for (int bi = 0; bi < K; ++bi) {
                    const uint64_t b = bank[static_cast<std::size_t>(bi)];
                    const uint8_t br = static_cast<uint8_t>(bi);
                    if (static_cast<u128>(y) + b <= limit) {
                        emit(y + b, Recipe64::extend_d3(ry, OP_ADD, br));
                    }
                    if (y > b) {
                        emit(y - b, Recipe64::extend_d3(ry, OP_SUB, br));
                    } else if (b > y) {
                        emit(b - y, Recipe64::extend_d3(ry, OP_RSUB, br));
                    }
                    if (b > 1 && static_cast<u128>(y) * b <= limit) {
                        emit(y * b, Recipe64::extend_d3(ry, OP_MUL, br));
                    }
                    // Exact divisions (only when divisor <= dividend and quick check)
                    if (b > 1 && y >= b && (y % b == 0)) {
                        emit(y / b, Recipe64::extend_d3(ry, OP_DIV, br));
                    }
                    if (y > 1 && b >= y && (b % y == 0)) {
                        emit(b / y, Recipe64::extend_d3(ry, OP_RDIV, br));
                    }
                }
            }

            for (int p = 0; p < P; ++p) flush_one(p);
        }

        for (int p = 0; p < P; ++p) omp_destroy_lock(&locks[static_cast<std::size_t>(p)]);
        stats.n_d3_raw = total_raw_count.load();
        stats.t_d3_gen_ms = std::chrono::duration<double, std::milli>(Clock::now() - ts_gen).count();

        // Pass 2: Parallel sort & deduplicate each L3-sized bucket
        auto ts_sort = Clock::now();
        std::array<std::size_t, P> b_sizes{};

        #pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
        for (int p = 0; p < P; ++p) {
            auto& bk = buckets[static_cast<std::size_t>(p)];
            if (bk.empty()) {
                b_sizes[static_cast<std::size_t>(p)] = 0;
                continue;
            }
            std::sort(bk.begin(), bk.end(), [](const ValRec& x, const ValRec& y) {
                return x.val < y.val;
            });
            std::size_t w = 0;
            uint64_t prev = 0;
            for (std::size_t r = 0; r < bk.size(); ++r) {
                if (bk[r].val != prev) {
                    prev = bk[r].val;
                    bk[w++] = bk[r];
                }
            }
            bk.resize(w);
            bk.shrink_to_fit();
            b_sizes[static_cast<std::size_t>(p)] = w;
        }

        // Cross-bucket boundary dedup (if splitters had duplicates, adjacent buckets could share boundary val)
        for (int p = 1; p < P; ++p) {
            auto& cur = buckets[static_cast<std::size_t>(p)];
            if (cur.empty()) continue;
            // Find last non-empty previous bucket
            int prev_p = p - 1;
            while (prev_p >= 0 && buckets[static_cast<std::size_t>(prev_p)].empty()) --prev_p;
            if (prev_p < 0) continue;
            const uint64_t last_val = buckets[static_cast<std::size_t>(prev_p)].back().val;
            if (cur.front().val <= last_val) {
                std::size_t skip = 0;
                while (skip < cur.size() && cur[skip].val <= last_val) ++skip;
                if (skip > 0) {
                    cur.erase(cur.begin(), cur.begin() + static_cast<std::ptrdiff_t>(skip));
                    b_sizes[static_cast<std::size_t>(p)] = cur.size();
                }
            }
        }

        std::size_t total_unique = 0;
        for (int p = 0; p < P; ++p) total_unique += b_sizes[static_cast<std::size_t>(p)];

        // Apply max_d3_unique cap uniformly across buckets if exceeded (rare)
        const bool need_thin = (total_unique > max_d3_unique);
        if (need_thin) {
            const double keep_ratio = static_cast<double>(max_d3_unique) / static_cast<double>(total_unique);
            total_unique = 0;
            for (int p = 0; p < P; ++p) {
                auto& bk = buckets[static_cast<std::size_t>(p)];
                const std::size_t target_sz = static_cast<std::size_t>(bk.size() * keep_ratio);
                if (target_sz < bk.size() && target_sz > 0) {
                    std::size_t w = 0;
                    for (std::size_t i = 0; i < target_sz; ++i) {
                        std::size_t src = (i * bk.size()) / target_sz;
                        bk[w++] = bk[src];
                    }
                    bk.resize(w);
                    bk.shrink_to_fit();
                }
                b_sizes[static_cast<std::size_t>(p)] = bk.size();
                total_unique += bk.size();
            }
        }

        // Pass 3: Compact into SoA (d3_vals, d3_recs) and free buckets immediately
        d3_vals.resize(total_unique);
        d3_recs.resize(total_unique);
        std::size_t offset = 0;
        for (int p = 0; p < P; ++p) {
            auto& bk = buckets[static_cast<std::size_t>(p)];
            for (std::size_t i = 0; i < bk.size(); ++i) {
                d3_vals[offset + i] = bk[i].val;
                d3_recs[offset + i] = bk[i].rec;
            }
            offset += bk.size();
            std::vector<ValRec>().swap(bk);
        }
        std::vector<std::vector<ValRec>>().swap(buckets);
        stats.n_d3 = d3_vals.size();
        stats.t_d3_sort_ms = std::chrono::duration<double, std::milli>(Clock::now() - ts_sort).count();

        // Pass 4: Build flat hash set in parallel
        auto ts_ht = Clock::now();
        d3_set.build_from_unique_parallel(d3_vals, threads);
        stats.t_d3_ht_ms = std::chrono::duration<double, std::milli>(Clock::now() - ts_ht).count();

        // Pass 5: Compute exact bit-length offsets in O(64 * log N)
        bit_offset.fill(0);
        bit_count.fill(0);
        for (int b = 1; b <= 64; ++b) {
            uint64_t lo_val = (b == 1) ? 1ULL : (uint64_t(1) << (b - 1));
            auto it = std::lower_bound(d3_vals.begin(), d3_vals.end(), lo_val);
            bit_offset[static_cast<std::size_t>(b)] = static_cast<std::size_t>(it - d3_vals.begin());
        }
        bit_offset[65] = d3_vals.size();
        for (int b = 1; b <= 64; ++b) {
            bit_count[static_cast<std::size_t>(b)] =
                bit_offset[static_cast<std::size_t>(b + 1)] - bit_offset[static_cast<std::size_t>(b)];
        }

        stats.ram_bytes =
            d1_vals.size() * 16 + d1_set.bytes()
            + d2_vals.size() * 16 + d2_set.bytes()
            + d3_vals.size() * 16 + d3_set.bytes();
        stats.t_total_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    }
};

}  // namespace d3mitm
