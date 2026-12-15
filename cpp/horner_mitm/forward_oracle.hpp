#pragma once

// Multi-depth Forward Oracle (F0 = P, F1 = D1(P), F2 = D2(P), F3 = D3(P))
// with a 128-bit blocked Bloom filter (1 cache-line per probe/insert, 6 hash bits/block)
// and an exact witness resolver guaranteeing 0% Bloom false-positive leakage.

#include "arith.hpp"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace horner_mitm {

struct alignas(16) BloomBlock128 {
    uint64_t lo = 0;
    uint64_t hi = 0;
};

// 128-bit cache-line-friendly blocked Bloom filter with 6 bits per key (3 in lo, 3 in hi).
class BlockedBloom128 {
public:
    BlockedBloom128() = default;

    void reset(uint32_t log2_blocks) {
        if (log2_blocks < 10) log2_blocks = 10;
        if (log2_blocks > 23) log2_blocks = 23;  // max 2^23 * 16B = 128 MiB
        std::size_t n = std::size_t{1} << log2_blocks;
        mask_ = n - 1;
        if (blocks_.size() != n) {
            blocks_.assign(n, BloomBlock128{0, 0});
        } else {
            std::fill(blocks_.begin(), blocks_.end(), BloomBlock128{0, 0});
        }
        active_ = true;
    }

    void clear_inactive() {
        active_ = false;
    }

    bool active() const noexcept { return active_; }
    std::size_t byte_size() const noexcept { return blocks_.size() * sizeof(BloomBlock128); }

    static inline void compute_masks(
        uint64_t key,
        std::size_t mask,
        std::size_t& idx,
        uint64_t& m_lo,
        uint64_t& m_hi) noexcept {
        uint64_t h1 = splitmix64(key);
        uint64_t h2 = splitmix64(h1 ^ 0x517cc1b727220a95ULL);
        idx = static_cast<std::size_t>(h1) & mask;
        // 3 bit positions in [0..63] for lo, 3 bit positions in [0..63] for hi
        m_lo = (uint64_t{1} << (h1 >> 58)) |
               (uint64_t{1} << ((h1 >> 52) & 63ULL)) |
               (uint64_t{1} << ((h1 >> 46) & 63ULL));
        m_hi = (uint64_t{1} << (h2 >> 58)) |
               (uint64_t{1} << ((h2 >> 52) & 63ULL)) |
               (uint64_t{1} << ((h2 >> 46) & 63ULL));
    }

    inline void insert(uint64_t key) noexcept {
        std::size_t idx = 0;
        uint64_t m_lo = 0, m_hi = 0;
        compute_masks(key, mask_, idx, m_lo, m_hi);
        blocks_[idx].lo |= m_lo;
        blocks_[idx].hi |= m_hi;
    }

    inline void insert_atomic(uint64_t key) noexcept {
        std::size_t idx = 0;
        uint64_t m_lo = 0, m_hi = 0;
        compute_masks(key, mask_, idx, m_lo, m_hi);
        std::atomic_ref<uint64_t>(blocks_[idx].lo).fetch_or(m_lo, std::memory_order_relaxed);
        std::atomic_ref<uint64_t>(blocks_[idx].hi).fetch_or(m_hi, std::memory_order_relaxed);
    }

    inline bool might_contain(uint64_t key) const noexcept {
        if (!active_) return false;
        std::size_t idx = 0;
        uint64_t m_lo = 0, m_hi = 0;
        compute_masks(key, mask_, idx, m_lo, m_hi);
        const BloomBlock128& b = blocks_[idx];
        return ((b.lo & m_lo) == m_lo) && ((b.hi & m_hi) == m_hi);
    }

private:
    std::vector<BloomBlock128> blocks_;
    std::size_t mask_ = 0;
    bool active_ = false;
};

struct F1Entry {
    uint64_t val = 0;
    uint16_t a_idx = 0;  // index into pool
    uint16_t b_idx = 0;  // index into pool
    Op op = Op::Add;
};

// Compact F2 parent recipe (12 bytes):
//   flags == 0: val = F1[f1_idx] op P[p_idx]
//   flags == 1: val = P[p_idx] op F1[f1_idx]   (for non-commutative '-' or '/')
//   flags == 2: val = F1[f1_idx] op F1[f1_idx] (self-double / self-square: 2 ops!)
struct F2Recipe {
    uint32_t f1_idx = 0;
    uint16_t p_idx = 0;
    uint8_t op = 0;
    uint8_t flags = 0;
};

struct OracleBuildOptions {
    bool build_f2 = true;
    bool build_f3 = true;
    uint32_t bloom_log2_blocks = 21;  // 2^21 * 16B = 32 MiB (22 -> 64 MiB)
    std::size_t f3_max_f2_inputs = 500000;  // cap D2 inputs into D2 op P bloom fill
    int f3_threads = 1;               // >1 uses OpenMP atomic fill inside build_f3
};

class ForwardOracle {
public:
    uint64_t limit = 0;
    std::vector<uint64_t> pool;          // sorted unique positive values in F0
    std::vector<FastExactDiv> pool_div;  // aligned with pool
    FlatU64Map<uint16_t> f0_map;         // val -> index in pool

    std::vector<F1Entry> f1_list;
    FlatU64Map<uint32_t> f1_map;         // val -> index in f1_list
    std::vector<uint64_t> f1_mults;      // sorted subset of F1 in [16, 2^32) for fast Horner peel

    std::vector<uint64_t> f2_vals;
    FlatU64Map<F2Recipe> f2_map;         // val -> exact F2 recipe

    BlockedBloom128 f3_bloom;
    uint64_t f3_inserts = 0;

    void build(
        const std::vector<uint64_t>& raw_pool,
        uint64_t value_limit,
        const OracleBuildOptions& opts = OracleBuildOptions{}) {
        limit = value_limit;
        pool.clear();
        pool.reserve(raw_pool.size());
        for (uint64_t v : raw_pool) {
            if (v >= 1 && v <= limit) pool.push_back(v);
        }
        std::sort(pool.begin(), pool.end());
        pool.erase(std::unique(pool.begin(), pool.end()), pool.end());

        const std::size_t np = pool.size();
        pool_div.resize(np);
        f0_map.clear();
        f0_map.reserve(np + 16);
        for (std::size_t i = 0; i < np; ++i) {
            pool_div[i] = FastExactDiv::make(pool[i]);
            f0_map.emplace_if_absent(pool[i], static_cast<uint16_t>(i));
        }

        // --------------------------------------------------------------------
        // Build F1 = D1(P)
        // --------------------------------------------------------------------
        f1_list.clear();
        f1_list.reserve(np * np * 2 + 64);
        f1_map.clear();
        f1_map.reserve(np * np * 2 + 64);

        auto try_add_f1 = [&](uint64_t v, std::size_t ia, std::size_t ib, Op op) {
            if (v == 0 || v > limit || f0_map.contains(v)) return;
            uint32_t idx = static_cast<uint32_t>(f1_list.size());
            if (f1_map.emplace_if_absent(v, idx)) {
                f1_list.push_back(F1Entry{
                    v, static_cast<uint16_t>(ia), static_cast<uint16_t>(ib), op
                });
            }
        };

        for (std::size_t i = 0; i < np; ++i) {
            uint64_t a = pool[i];
            uint64_t s = 0, p = 0;
            if (add_fits(a, a, limit, s)) try_add_f1(s, i, i, Op::Add);
            if (mul_fits(a, a, limit, p)) try_add_f1(p, i, i, Op::Mul);
            // a / a == 1
            try_add_f1(1ULL, i, i, Op::Div);

            for (std::size_t j = i + 1; j < np; ++j) {
                uint64_t b = pool[j];  // sorted: b > a
                if (add_fits(a, b, limit, s)) try_add_f1(s, i, j, Op::Add);
                try_add_f1(b - a, j, i, Op::Sub);
                if (mul_fits(a, b, limit, p)) try_add_f1(p, i, j, Op::Mul);
                uint64_t q = 0;
                if (pool_div[i].divides(b, q) && q >= 1) {
                    try_add_f1(q, j, i, Op::Div);
                }
            }
        }

        // Useful F1 multipliers for Stage 1..3 backward Horner peels
        f1_mults.clear();
        f1_mults.reserve(f1_list.size());
        for (const auto& e : f1_list) {
            if (e.val >= 16ULL && e.val < (uint64_t{1} << 32)) {
                f1_mults.push_back(e.val);
            }
        }
        std::sort(f1_mults.begin(), f1_mults.end());

        // --------------------------------------------------------------------
        // Build F2 = D2(P): (F1 op P), (P op F1), and (F1_self op F1_self)
        // --------------------------------------------------------------------
        f2_vals.clear();
        f2_map.clear();
        f3_inserts = 0;

        if (!opts.build_f2) {
            f3_bloom.clear_inactive();
            return;
        }

        const std::size_t nf1 = f1_list.size();
        const std::size_t est_f2 = std::min<std::size_t>(600000, nf1 * np * 2 + 1024);
        f2_vals.reserve(est_f2);
        f2_map.reserve(est_f2);

        auto try_add_f2 = [&](uint64_t v, uint32_t f1i, uint16_t pi, Op op, uint8_t flags) {
            if (v == 0 || v > limit || f0_map.contains(v) || f1_map.contains(v)) return;
            F2Recipe rec{f1i, pi, static_cast<uint8_t>(op), flags};
            if (f2_map.emplace_if_absent(v, rec)) {
                f2_vals.push_back(v);
            }
        };

        for (std::size_t fi = 0; fi < nf1; ++fi) {
            const uint64_t a = f1_list[fi].val;
            const uint32_t f1i = static_cast<uint32_t>(fi);

            // Self-ops: a + a and a * a (exact 2 ops!)
            uint64_t s = 0, m = 0;
            if (add_fits(a, a, limit, s)) try_add_f2(s, f1i, 0, Op::Add, 2);
            if (mul_fits(a, a, limit, m)) try_add_f2(m, f1i, 0, Op::Mul, 2);

            for (std::size_t pi = 0; pi < np; ++pi) {
                const uint64_t b = pool[pi];
                const uint16_t p16 = static_cast<uint16_t>(pi);
                if (add_fits(a, b, limit, s)) try_add_f2(s, f1i, p16, Op::Add, 0);
                if (a > b) {
                    try_add_f2(a - b, f1i, p16, Op::Sub, 0);
                } else if (b > a) {
                    try_add_f2(b - a, f1i, p16, Op::Sub, 1);
                }
                if (mul_fits(a, b, limit, m)) try_add_f2(m, f1i, p16, Op::Mul, 0);
                if (a >= b && b >= 2) {
                    uint64_t q = 0;
                    if (pool_div[pi].divides(a, q) && q >= 1) {
                        try_add_f2(q, f1i, p16, Op::Div, 0);
                    }
                } else if (b > a && a >= 2 && (b % a) == 0) {
                    try_add_f2(b / a, f1i, p16, Op::Div, 1);
                }
            }
        }

        // --------------------------------------------------------------------
        // Build F3 = D3(P) Blocked Bloom Filter (Type 3A: D1 op D1, Type 3B: D2 op P)
        // --------------------------------------------------------------------
        if (!opts.build_f3 || nf1 == 0) {
            f3_bloom.clear_inactive();
            return;
        }

        f3_bloom.reset(opts.bloom_log2_blocks);
        const std::size_t nf2 = std::min(f2_vals.size(), opts.f3_max_f2_inputs);
        const int nthreads = std::max(1, opts.f3_threads);
        const bool use_mt = (nthreads > 1);
        uint64_t ins_cnt = 0;

        auto fill_d1_d1 = [&](bool atomic_mode) {
            if (atomic_mode) {
                uint64_t local_cnt = 0;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 32) num_threads(nthreads) reduction(+:local_cnt)
#endif
                for (std::size_t i = 0; i < nf1; ++i) {
                    const uint64_t a = f1_list[i].val;
                    const uint64_t max_b_mul = limit / a;
                    for (std::size_t j = i + 1; j < nf1; ++j) {
                        const uint64_t b = f1_list[j].val;
                        uint64_t v = 0;
                        if (add_fits(a, b, limit, v)) {
                            f3_bloom.insert_atomic(v);
                            ++local_cnt;
                        }
                        if (a > b) {
                            f3_bloom.insert_atomic(a - b);
                            ++local_cnt;
                        } else if (b > a) {
                            f3_bloom.insert_atomic(b - a);
                            ++local_cnt;
                        }
                        if (b <= max_b_mul) {
                            f3_bloom.insert_atomic(a * b);
                            ++local_cnt;
                        }
                    }
                }
                ins_cnt += local_cnt;
            } else {
                for (std::size_t i = 0; i < nf1; ++i) {
                    const uint64_t a = f1_list[i].val;
                    const uint64_t max_b_mul = limit / a;
                    for (std::size_t j = i + 1; j < nf1; ++j) {
                        const uint64_t b = f1_list[j].val;
                        uint64_t v = 0;
                        if (add_fits(a, b, limit, v)) {
                            f3_bloom.insert(v);
                            ++ins_cnt;
                        }
                        if (a > b) {
                            f3_bloom.insert(a - b);
                            ++ins_cnt;
                        } else if (b > a) {
                            f3_bloom.insert(b - a);
                            ++ins_cnt;
                        }
                        if (b <= max_b_mul) {
                            f3_bloom.insert(a * b);
                            ++ins_cnt;
                        }
                    }
                }
            }
        };

        auto fill_d2_p = [&](bool atomic_mode) {
            // Precompute limit / p for fast overflow skip
            std::vector<uint64_t> max_a_mul(np);
            for (std::size_t pi = 0; pi < np; ++pi) {
                max_a_mul[pi] = limit / pool[pi];
            }

            if (atomic_mode) {
                uint64_t local_cnt = 0;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nthreads) reduction(+:local_cnt)
#endif
                for (std::size_t idx = 0; idx < nf2; ++idx) {
                    const uint64_t a = f2_vals[idx];
                    for (std::size_t pi = 0; pi < np; ++pi) {
                        const uint64_t b = pool[pi];
                        uint64_t v = 0;
                        if (add_fits(a, b, limit, v)) {
                            f3_bloom.insert_atomic(v);
                            ++local_cnt;
                        }
                        if (a > b) {
                            f3_bloom.insert_atomic(a - b);
                            ++local_cnt;
                        } else if (b > a) {
                            f3_bloom.insert_atomic(b - a);
                            ++local_cnt;
                        }
                        if (a <= max_a_mul[pi]) {
                            f3_bloom.insert_atomic(a * b);
                            ++local_cnt;
                        }
                        if (a >= b && b >= 2) {
                            uint64_t q = 0;
                            if (pool_div[pi].divides(a, q) && q >= 1) {
                                f3_bloom.insert_atomic(q);
                                ++local_cnt;
                            }
                        }
                    }
                }
                ins_cnt += local_cnt;
            } else {
                for (std::size_t idx = 0; idx < nf2; ++idx) {
                    const uint64_t a = f2_vals[idx];
                    for (std::size_t pi = 0; pi < np; ++pi) {
                        const uint64_t b = pool[pi];
                        uint64_t v = 0;
                        if (add_fits(a, b, limit, v)) {
                            f3_bloom.insert(v);
                            ++ins_cnt;
                        }
                        if (a > b) {
                            f3_bloom.insert(a - b);
                            ++ins_cnt;
                        } else if (b > a) {
                            f3_bloom.insert(b - a);
                            ++ins_cnt;
                        }
                        if (a <= max_a_mul[pi]) {
                            f3_bloom.insert(a * b);
                            ++ins_cnt;
                        }
                        if (a >= b && b >= 2) {
                            uint64_t q = 0;
                            if (pool_div[pi].divides(a, q) && q >= 1) {
                                f3_bloom.insert(q);
                                ++ins_cnt;
                            }
                        }
                    }
                }
            }
        };

        fill_d1_d1(use_mt);
        fill_d2_p(use_mt);
        f3_inserts = ins_cnt;
    }

    inline bool in_f0(uint64_t v) const noexcept { return f0_map.contains(v); }
    inline bool in_f1(uint64_t v) const noexcept { return f1_map.contains(v); }
    inline bool in_f2(uint64_t v) const noexcept { return f2_map.contains(v); }
    inline bool has_f3() const noexcept { return f3_bloom.active(); }
    inline bool f3_might_contain(uint64_t v) const noexcept { return f3_bloom.might_contain(v); }

    // Emit exact forward steps (0..2 ops) for a value in F0, F1, or F2.
    bool emit_f012(uint64_t v, std::vector<RecipeStep>& out) const {
        if (f0_map.contains(v)) return true;
        if (const uint32_t* fi = f1_map.find(v)) {
            const F1Entry& e = f1_list[*fi];
            out.push_back(RecipeStep{e.val, pool[e.a_idx], pool[e.b_idx], e.op});
            return true;
        }
        if (const F2Recipe* r = f2_map.find(v)) {
            const F1Entry& e = f1_list[r->f1_idx];
            out.push_back(RecipeStep{e.val, pool[e.a_idx], pool[e.b_idx], e.op});
            Op op = static_cast<Op>(r->op);
            if (r->flags == 2) {
                out.push_back(RecipeStep{v, e.val, e.val, op});
            } else if (r->flags == 0) {
                out.push_back(RecipeStep{v, e.val, pool[r->p_idx], op});
            } else {
                out.push_back(RecipeStep{v, pool[r->p_idx], e.val, op});
            }
            return true;
        }
        return false;
    }

    // Exact D3 witness resolver (0% Bloom FP leakage!).
    // If val is genuinely reachable in 3 ops from P (via D2 op P or D1 op D1),
    // appends exact verified steps to `out` and returns true.
    bool resolve_d3(uint64_t val, std::vector<RecipeStep>& out) const {
        if (val == 0 || val > limit) return false;
        if (f0_map.contains(val) || f1_map.contains(val) || f2_map.contains(val)) {
            return emit_f012(val, out);
        }

        const std::size_t np = pool.size();

        // 1. Check Type 3B: D2 op P and P op D2 (only O(|P|) hash lookups in F2!)
        for (std::size_t pi = 0; pi < np; ++pi) {
            const uint64_t p = pool[pi];

            // val = f2 + p  =>  f2 = val - p
            if (val > p) {
                uint64_t f2 = val - p;
                if (f2_map.contains(f2)) {
                    emit_f012(f2, out);
                    out.push_back(RecipeStep{val, f2, p, Op::Add});
                    return true;
                }
            }
            // val = f2 - p  =>  f2 = val + p
            uint64_t f2_sum = 0;
            if (add_fits(val, p, limit, f2_sum) && f2_map.contains(f2_sum)) {
                emit_f012(f2_sum, out);
                out.push_back(RecipeStep{val, f2_sum, p, Op::Sub});
                return true;
            }
            // val = p - f2  =>  f2 = p - val
            if (p > val) {
                uint64_t f2 = p - val;
                if (f2_map.contains(f2)) {
                    emit_f012(f2, out);
                    out.push_back(RecipeStep{val, p, f2, Op::Sub});
                    return true;
                }
            }
            // val = f2 * p  =>  f2 = val / p (exact)
            if (p >= 2) {
                uint64_t q = 0;
                if (pool_div[pi].divides(val, q) && q >= 1 && f2_map.contains(q)) {
                    emit_f012(q, out);
                    out.push_back(RecipeStep{val, q, p, Op::Mul});
                    return true;
                }
            }
            // val = f2 / p  =>  f2 = val * p
            uint64_t f2_prod = 0;
            if (p >= 2 && mul_fits(val, p, limit, f2_prod) && f2_map.contains(f2_prod)) {
                emit_f012(f2_prod, out);
                out.push_back(RecipeStep{val, f2_prod, p, Op::Div});
                return true;
            }
            // val = p / f2  =>  f2 = p / val
            if (p > val && (p % val) == 0) {
                uint64_t f2 = p / val;
                if (f2_map.contains(f2)) {
                    emit_f012(f2, out);
                    out.push_back(RecipeStep{val, p, f2, Op::Div});
                    return true;
                }
            }
        }

        // 2. Check Type 3A: D1 op D1 (O(|F1|) hash lookups in F1!)
        const std::size_t nf1 = f1_list.size();
        for (std::size_t i = 0; i < nf1; ++i) {
            const uint64_t a = f1_list[i].val;

            // val = a + b (check a <= val - a to avoid duplicate work)
            if (val > a) {
                uint64_t b = val - a;
                if (a <= b && f1_map.contains(b)) {
                    emit_f012(a, out);
                    if (b != a) emit_f012(b, out);
                    out.push_back(RecipeStep{val, a, b, Op::Add});
                    return true;
                }
            }
            // val = a - b  =>  b = a - val
            if (a > val) {
                uint64_t b = a - val;
                if (f1_map.contains(b)) {
                    emit_f012(a, out);
                    if (b != a) emit_f012(b, out);
                    out.push_back(RecipeStep{val, a, b, Op::Sub});
                    return true;
                }
            }
            // val = a * b (check a <= val / a)
            if (a >= 2 && a <= val / a && (val % a) == 0) {
                uint64_t b = val / a;
                if (f1_map.contains(b)) {
                    emit_f012(a, out);
                    if (b != a) emit_f012(b, out);
                    out.push_back(RecipeStep{val, a, b, Op::Mul});
                    return true;
                }
            }
            // val = b / a  =>  b = val * a
            uint64_t prod = 0;
            if (a >= 2 && mul_fits(val, a, limit, prod) && f1_map.contains(prod)) {
                emit_f012(prod, out);
                if (prod != a) emit_f012(a, out);
                out.push_back(RecipeStep{val, prod, a, Op::Div});
                return true;
            }
        }

        return false;
    }

    // Convenience: check exact minimum forward cost in {0, 1, 2, 3} (or -1 if > 3 or > max_cost).
    int resolve_forward(uint64_t val, int max_cost, std::vector<RecipeStep>& out) const {
        if (val == 0 || val > limit || max_cost < 0) return -1;
        if (f0_map.contains(val)) return 0;
        if (max_cost < 1) return -1;
        if (f1_map.contains(val)) {
            emit_f012(val, out);
            return 1;
        }
        if (max_cost < 2) return -1;
        if (f2_map.contains(val)) {
            emit_f012(val, out);
            return 2;
        }
        if (max_cost < 3 || !f3_bloom.active()) return -1;
        if (f3_bloom.might_contain(val)) {
            std::size_t mark = out.size();
            if (resolve_d3(val, out)) {
                return static_cast<int>(out.size() - mark);
            }
            out.resize(mark);
        }
        return -1;
    }
};

}  // namespace horner_mitm
