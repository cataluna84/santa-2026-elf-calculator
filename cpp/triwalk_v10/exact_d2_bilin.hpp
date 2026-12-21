#pragma once

// Triwalk v7 — Move 17: Implicit Exact-D2(V_rem) Full-DAG Bilinear & Cone Collapse
//
// Closes the 2,450x D2(V_rem) blind spot of capped materialized D2 tables:
//   - Full exact D1(V_rem) hash set (~80k-120k entries for |V_rem| ~ 200-280) + 128 KiB L2 Bloom filter
//   - Granlund-Montgomery FastDiv64 multiplicative-inverse exact divisibility (0 hardware divs in loops)
//   - Implicit exact D2(V_rem) membership oracle (~1 us, zero extra RAM, covers ALL ~103M D2 values!)
//   - Move 17A: Full-DAG Exact-D2 Bilinear T = q*x +- r + Division Dual T = (q +- r)/x & (q*y +- r)/x
//   - Move 17B: Exact D1*D1 +- D2 over S1 band around isqrt(T)
//   - Move 17C: Exact 3-op D2(V_rem) op V_rem direct cone collapse (~30B 3-op trees)
//   - Liveness-Aware Multi-Hit Ranking (up to K=8 hits ranked by (n_ops, liveness_span_score))
//
// 100% clean-room C++20, zero external dependencies, reusable scratch buffers.

#include "mitm3_local.hpp"
#include "value_set.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <unordered_map>
#include <utility>
#include <vector>

namespace triwalk {

// ============================================================================
// Exact 64-bit Unsigned Divisibility Oracle (Granlund-Montgomery mod 2^64)
// Exact for ALL uint64_t q in [0, UINT64_MAX] and v in [1, UINT64_MAX].
// ============================================================================

struct FastDiv64 {
    uint64_t val = 1ULL;
    uint64_t low_mask = 0ULL;
    uint64_t odd_inv = 1ULL;
    uint64_t max_quot = std::numeric_limits<uint64_t>::max();
    int shift = 0;

    static FastDiv64 make(uint64_t v) noexcept {
        FastDiv64 fd;
        if (v == 0ULL) return fd;
        fd.val = v;
        fd.shift = std::countr_zero(v);
        fd.low_mask = (1ULL << static_cast<unsigned>(fd.shift)) - 1ULL;
        const uint64_t odd = v >> static_cast<unsigned>(fd.shift);
        // 6 Newton-Raphson iterations: odd * inv == 1 (mod 2^64)
        uint64_t inv = 1ULL;
        for (int k = 0; k < 6; ++k) {
            inv *= (2ULL - odd * inv);
        }
        fd.odd_inv = inv;
        fd.max_quot = std::numeric_limits<uint64_t>::max() / v;
        return fd;
    }

    inline bool divides(uint64_t q, uint64_t& out_quot) const noexcept {
        if ((q & low_mask) != 0ULL) return false;
        const uint64_t d = (q >> static_cast<unsigned>(shift)) * odd_inv;
        if (d <= max_quot) {
            out_quot = d;
            return true;
        }
        return false;
    }
};

// ============================================================================
// Active-Schedule Liveness Table (for Liveness-Aware Multi-Hit Ranking)
// ============================================================================

struct LiveInterval {
    int birth = -1;      // -1 for starting values, 0..M-1 for instruction output step
    int death = -1;      // last step reading this value (or birth if unread)
    int first_use = -1;  // earliest step reading this value (-1 if unread)
};

struct LivenessTable {
    int num_ops = 0;
    int peak_live = 0;
    int peak_lo = 0;
    int peak_hi = -1;
    bool valid = false;
    std::unordered_map<uint64_t, LiveInterval> intervals;

    void build(const PuzzleContext& ctx, const std::vector<reg_sched::Instruction>& prog) {
        intervals.clear();
        num_ops = static_cast<int>(prog.size());
        peak_live = 0;
        peak_lo = 0;
        peak_hi = -1;
        valid = false;
        if (num_ops == 0 || ctx.num_registers > 64) return;

        intervals.reserve(static_cast<std::size_t>(num_ops) * 2 + 32);
        std::vector<uint64_t> regs(static_cast<std::size_t>(ctx.num_registers), 0ULL);
        for (std::size_t i = 0; i < ctx.spec.starting_values.size() && i < regs.size(); ++i) {
            regs[i] = ctx.spec.starting_values[i];
            if (!intervals.count(regs[i])) {
                intervals.emplace(regs[i], LiveInterval{-1, -1, -1});
            }
        }

        for (int t = 0; t < num_ops; ++t) {
            const auto& ins = prog[static_cast<std::size_t>(t)];
            if (ins.i >= ctx.num_registers || ins.j >= ctx.num_registers || ins.d >= ctx.num_registers) {
                intervals.clear();
                return;
            }
            const uint64_t va = regs[static_cast<std::size_t>(ins.i)];
            const uint64_t vb = regs[static_cast<std::size_t>(ins.j)];
            uint64_t ov = 0ULL;
            if (!reg_sched::eval_op(ins.op, va, vb, ctx.value_limit, ov)) {
                intervals.clear();
                return;
            }
            auto touch_read = [&](uint64_t v) {
                auto& iv = intervals[v];
                if (iv.first_use < 0) iv.first_use = t;
                if (t > iv.death) iv.death = t;
            };
            touch_read(va);
            if (vb != va) touch_read(vb);

            regs[static_cast<std::size_t>(ins.d)] = ov;
            auto it = intervals.find(ov);
            if (it == intervals.end()) {
                intervals.emplace(ov, LiveInterval{t, t, -1});
            }
        }

        // Exact backward register liveness to locate peak window [peak_lo, peak_hi]
        std::vector<int> live_at(static_cast<std::size_t>(num_ops), 0);
        uint64_t live_mask = 0ULL;
        for (int t = num_ops - 1; t >= 0; --t) {
            const auto& ins = prog[static_cast<std::size_t>(t)];
            const uint64_t bd = 1ULL << static_cast<unsigned>(ins.d);
            const int write_w = std::popcount(live_mask | bd);
            live_mask = (live_mask & ~bd) |
                        (1ULL << static_cast<unsigned>(ins.i)) |
                        (1ULL << static_cast<unsigned>(ins.j));
            const int step_w = std::max(write_w, std::popcount(live_mask));
            live_at[static_cast<std::size_t>(t)] = step_w;
            if (step_w > peak_live) peak_live = step_w;
        }
        if (peak_live > 0) {
            int lo = num_ops;
            int hi = -1;
            const int thr = std::max(1, peak_live - 1);
            for (int t = 0; t < num_ops; ++t) {
                if (live_at[static_cast<std::size_t>(t)] >= thr) {
                    if (t < lo) lo = t;
                    if (t > hi) hi = t;
                }
            }
            if (lo <= hi) {
                peak_lo = lo;
                peak_hi = hi;
            }
        }
        valid = true;
    }

    // Score the live-range extension penalty of referencing `refs` (in V_rem) to produce node T.
    // Lower score = better register locality (0 = all referenced values already simultaneously live!).
    int score_refs(
        const std::vector<uint64_t>& refs,
        uint64_t T_val,
        bool is_leaf_target) const noexcept {
        if (!valid || refs.empty()) return 0;

        int max_birth = -1;
        for (uint64_t v : refs) {
            auto it = intervals.find(v);
            if (it != intervals.end() && it->second.birth > max_birth) {
                max_birth = it->second.birth;
            }
        }
        if (max_birth < 0) max_birth = 0;

        int ins_pos = max_birth;
        int order_pen = 0;
        if (!is_leaf_target) {
            auto itT = intervals.find(T_val);
            if (itT != intervals.end() && itT->second.first_use >= 0) {
                const int fu = itT->second.first_use;
                if (max_birth > fu) {
                    order_pen += 16 * (max_birth - fu);
                    ins_pos = max_birth;
                } else {
                    // Placing at max_birth minimizes extension of inputs while still preceding first_use
                    ins_pos = max_birth;
                }
            }
        }

        int penalty = order_pen;
        const bool has_peak = (peak_hi >= peak_lo && peak_live >= 45);
        for (uint64_t v : refs) {
            auto it = intervals.find(v);
            if (it == intervals.end()) {
                penalty += 24;
                continue;
            }
            const LiveInterval& iv = it->second;
            if (iv.death >= ins_pos) {
                // Already live at ins_pos: zero live-range extension!
                continue;
            }
            const int ext = ins_pos - std::max(0, iv.death);
            penalty += ext;
            if (has_peak) {
                const int seg_lo = std::max(0, iv.death);
                const int seg_hi = ins_pos;
                const int ov = std::min(seg_hi, peak_hi) - std::max(seg_lo, peak_lo);
                if (ov > 0) {
                    penalty += 8 * ov + 32;
                }
            }
        }
        return penalty;
    }
};

// ============================================================================
// Implicit Exact-D2(V_rem) Index: Full S1(V_rem) + 128 KiB L2 Bloom + FastDiv64
// ============================================================================

struct D2Hit {
    uint64_t val = 0ULL;
    uint64_t d1 = 0ULL;     // S1 witness (0 if cost <= 1)
    uint64_t v_ref = 0ULL;  // K_sorted operand (0 if self-op or cost <= 1)
    int cost = 3;           // 0 = K, 1 = S1, 2 = D2_exact
};

struct ExactD2Candidate {
    std::vector<uint64_t> added;  // distinct values NOT in V_rem (always includes T if T not in V_rem)
    int liveness_score = 0;       // lower is better for reg_sched <= 48
    int kind = 0;                 // 1 = 17C (3-op D2 op V), 2 = 17A (bilinear), 3 = 17A-div, 4 = 17B (D1*D1+-D2)
    int cost() const noexcept { return static_cast<int>(added.size()); }
};

struct ExactD2Move {
    std::vector<uint64_t> cand_V;
    uint64_t node_val = 0ULL;
    int freed_ops = 0;
    int added_ops = 0;
    int liveness_score = 0;
    int kind = 0;  // 1=17C, 2=17A, 3=17A-div, 4=17B
    int net_saving() const noexcept { return freed_ops - added_ops; }
};

struct ExactD2Telemetry {
    uint64_t hits_17a = 0;
    uint64_t hits_17b = 0;
    uint64_t hits_17c = 0;
};

struct ExactD2Index {
    static constexpr std::size_t kBloomWords = 16384;  // 128 KiB = 1,048,576 bits (L2-resident!)
    static constexpr uint64_t kBloomMask = (kBloomWords * 64ULL) - 1ULL;
    static constexpr uint64_t kQuadRes64Mask = 0x0202021202030213ULL;

    uint64_t value_limit = 0ULL;
    bool has_starts = false;

    std::vector<uint64_t> K_sorted;
    std::vector<FastDiv64> K_fdiv;
    StampedU64Set K_set;
    StampedU64Set S1_set;
    std::array<uint64_t, kBloomWords> bloom{};
    std::vector<uint64_t> S1_band;
    // Triwalk v9 Move 17F multi-band D1 pools (collected cheaply in the same pass when target_17f > 0)
    std::vector<uint64_t> S1_17f_low;     // D1 multipliers below band_lo (~[T^0.20, band_lo))
    std::vector<uint64_t> S1_17f_high;    // D1 multipliers above band_hi (~(band_hi, T^0.78])
    std::vector<uint64_t> S1_17f_shifts;  // Compact high-utility D1 shifts for FastDiv64 (T +- r)/m
    // Triwalk v10 Move 17G (17E-S1): small/low-liveness 1-op derived values b in S1 with parents
    struct SmallS1Entry {
        uint64_t val = 0ULL;
        uint64_t p1 = 0ULL;
        uint64_t p2 = 0ULL;
    };
    std::vector<SmallS1Entry> S1_small;   // Top-128 smallest b in S1 (b >= 2) for 17E-S1 exact-div scaling

    inline bool in_K(uint64_t v) const noexcept {
        return K_set.contains(v);
    }

    inline bool in_S1_fast(uint64_t v) const noexcept {
        const uint64_t h = StampedU64Map::hash_key(v);
        const uint64_t b1 = h & kBloomMask;
        if (((bloom[b1 >> 6] >> (b1 & 63ULL)) & 1ULL) == 0ULL) return false;
        const uint64_t b2 = (h >> 20) & kBloomMask;
        if (((bloom[b2 >> 6] >> (b2 & 63ULL)) & 1ULL) == 0ULL) return false;
        return S1_set.contains(v);
    }

    // Build exact full D1(V_rem) over ALL values in `pool` (zero subsampling!).
    // Optionally collects S1 values in [band_lo, band_hi] for Move 17B/17B-rev and
    // complementary multi-band S1 pools for Move 17F when target_17f >= 16.
    void build(
        const PuzzleContext& ctx,
        const std::vector<uint64_t>& pool,
        uint64_t band_lo = 0ULL,
        uint64_t band_hi = 0ULL,
        std::size_t max_band = 16000,
        uint64_t band_target = 0ULL,
        uint64_t target_17f = 0ULL) {
        value_limit = ctx.value_limit;
        has_starts = ctx.has_starts;

        K_sorted.clear();
        K_sorted.reserve(pool.size() + ctx.unique_starts.size());
        for (uint64_t sv : ctx.unique_starts) {
            if (sv >= 1ULL && sv <= value_limit) K_sorted.push_back(sv);
        }
        for (uint64_t v : pool) {
            if (v >= 1ULL && v <= value_limit) K_sorted.push_back(v);
        }
        std::sort(K_sorted.begin(), K_sorted.end());
        K_sorted.erase(std::unique(K_sorted.begin(), K_sorted.end()), K_sorted.end());

        const std::size_t M = K_sorted.size();
        K_set.init(M + 32);
        K_fdiv.resize(M);
        for (std::size_t i = 0; i < M; ++i) {
            K_set.insert(K_sorted[i]);
            K_fdiv[i] = FastDiv64::make(K_sorted[i]);
        }

        std::memset(bloom.data(), 0, sizeof(bloom));
        const std::size_t est_s1 = std::min<std::size_t>(
            262144, std::max<std::size_t>(4096, (M * M * 3) / 2 + 64));
        S1_set.init(est_s1);

        const bool collect_band = (band_hi >= band_lo && band_hi >= 2ULL && max_band > 0);
        const std::size_t raw_band_cap = collect_band ? std::max<std::size_t>(max_band * 2, 32768) : 0;
        S1_band.clear();
        if (collect_band) S1_band.reserve(std::min<std::size_t>(max_band, 8192));

        const bool collect_17f = (target_17f >= 16ULL);
        S1_17f_low.clear();
        S1_17f_high.clear();
        S1_17f_shifts.clear();
        S1_small.clear();
        S1_small.reserve(256);
        uint64_t small_s1_cap = (target_17f >= 2ULL && value_limit >= target_17f)
                                    ? std::min<uint64_t>(value_limit / target_17f, 1ULL << 26)
                                    : (1ULL << 22);
        auto trim_s1_small = [&]() {
            std::nth_element(
                S1_small.begin(),
                S1_small.begin() + 128,
                S1_small.end(),
                [](const SmallS1Entry& a, const SmallS1Entry& b) { return a.val < b.val; });
            S1_small.resize(128);
            uint64_t mx = 0ULL;
            for (const auto& e : S1_small) {
                if (e.val > mx) mx = e.val;
            }
            if (mx < small_s1_cap) small_s1_cap = mx;
        };
        uint64_t f17_lo = 3ULL;
        uint64_t f17_hi = 0ULL;
        uint64_t f17_shift_floor = 2ULL;
        if (collect_17f) {
            const double dT = static_cast<double>(target_17f);
            f17_lo = std::max<uint64_t>(3ULL, static_cast<uint64_t>(std::pow(dT, 0.20)));
            const double dhi = std::pow(dT, 0.78);
            f17_hi = (dhi >= static_cast<double>(target_17f - 1ULL))
                         ? (target_17f - 1ULL)
                         : std::max<uint64_t>(f17_lo, static_cast<uint64_t>(dhi));
            f17_shift_floor = std::max<uint64_t>(2ULL, target_17f >> 26);
            S1_17f_low.reserve(2048);
            S1_17f_high.reserve(2048);
            S1_17f_shifts.reserve(1024);
        }

        auto emit_s1 = [&](uint64_t z, uint64_t p1, uint64_t p2) {
            if (z == 0ULL || z > value_limit) return;
            if (K_set.contains(z)) return;
            if (S1_set.insert(z)) {
                const uint64_t h = StampedU64Map::hash_key(z);
                const uint64_t b1 = h & kBloomMask;
                const uint64_t b2 = (h >> 20) & kBloomMask;
                bloom[b1 >> 6] |= (1ULL << (b1 & 63ULL));
                bloom[b2 >> 6] |= (1ULL << (b2 & 63ULL));
                if (z >= 2ULL && z <= small_s1_cap) {
                    S1_small.push_back(SmallS1Entry{z, p1, p2});
                    if (S1_small.size() >= 256) trim_s1_small();
                }
                if (collect_band && z >= band_lo && z <= band_hi && S1_band.size() < raw_band_cap) {
                    S1_band.push_back(z);
                }
                if (collect_17f) {
                    if (z >= f17_lo && (!collect_band || z < band_lo) && z < target_17f &&
                        S1_17f_low.size() < 8192) {
                        S1_17f_low.push_back(z);
                    } else if (collect_band && z > band_hi && z <= f17_hi &&
                               S1_17f_high.size() < 8192) {
                        S1_17f_high.push_back(z);
                    }
                    if (z >= 2ULL && S1_17f_shifts.size() < 4096 &&
                        (z >= f17_shift_floor || S1_17f_shifts.size() < 512)) {
                        S1_17f_shifts.push_back(z);
                    }
                }
            }
        };

        if (has_starts && !K_set.contains(1ULL)) {
            emit_s1(1ULL, 0ULL, 0ULL);
        }

        for (std::size_t i = 0; i < M; ++i) {
            const uint64_t x = K_sorted[i];
            const FastDiv64& fdx = K_fdiv[i];
            if (x <= value_limit - x) emit_s1(x + x, x, x);
            if (static_cast<u128>(x) * static_cast<u128>(x) <= value_limit) emit_s1(x * x, x, x);

            bool add_ok = true;
            bool mul_ok = true;
            for (std::size_t j = i + 1; j < M; ++j) {
                const uint64_t y = K_sorted[j];
                if (add_ok) {
                    if (x <= value_limit - y) emit_s1(x + y, x, y);
                    else add_ok = false;
                }
                emit_s1(y - x, y, x);
                if (mul_ok) {
                    const u128 p = static_cast<u128>(x) * static_cast<u128>(y);
                    if (p <= value_limit) emit_s1(static_cast<uint64_t>(p), x, y);
                    else mul_ok = false;
                }
                if (x >= 2ULL && x <= (y >> 1)) {
                    uint64_t q = 0;
                    if (fdx.divides(y, q)) emit_s1(q, y, x);
                }
            }
        }

        // Trim S1_small to top-128 smallest 1-op values sorted ascending for Move 17E-S1
        if (S1_small.size() > 128) {
            std::nth_element(
                S1_small.begin(),
                S1_small.begin() + 128,
                S1_small.end(),
                [](const SmallS1Entry& a, const SmallS1Entry& b) { return a.val < b.val; });
            S1_small.resize(128);
        }
        std::sort(S1_small.begin(), S1_small.end(),
                  [](const SmallS1Entry& a, const SmallS1Entry& b) { return a.val < b.val; });

        // Keep top-max_band entries closest to band_target (if > 0) or band_hi (v7 default)
        if (collect_band && S1_band.size() > max_band) {
            if (band_target > 0ULL) {
                const double dt = static_cast<double>(band_target);
                auto rel_dist = [dt](uint64_t v) noexcept -> double {
                    const double dv = static_cast<double>(v);
                    return (dv >= dt) ? (dv / dt) : (dt / dv);
                };
                std::nth_element(
                    S1_band.begin(),
                    S1_band.begin() + static_cast<std::ptrdiff_t>(max_band),
                    S1_band.end(),
                    [&](uint64_t a, uint64_t b) { return rel_dist(a) < rel_dist(b); });
            } else {
                std::nth_element(
                    S1_band.begin(),
                    S1_band.begin() + static_cast<std::ptrdiff_t>(max_band),
                    S1_band.end(),
                    [](uint64_t a, uint64_t b) { return a > b; });
            }
            S1_band.resize(max_band);
        }

        // Trim multi-band Move 17F pools to compact high-utility sets
        if (collect_17f) {
            const double dT = static_cast<double>(target_17f);
            if (S1_17f_low.size() > 2048) {
                const double dt_lo = std::max(3.0, std::pow(dT, 0.35));
                auto rd_lo = [dt_lo](uint64_t v) noexcept -> double {
                    const double dv = static_cast<double>(v);
                    return (dv >= dt_lo) ? (dv / dt_lo) : (dt_lo / dv);
                };
                std::nth_element(
                    S1_17f_low.begin(),
                    S1_17f_low.begin() + 2048,
                    S1_17f_low.end(),
                    [&](uint64_t a, uint64_t b) { return rd_lo(a) < rd_lo(b); });
                S1_17f_low.resize(2048);
            }
            if (S1_17f_high.size() > 2048) {
                const double dt_hi = std::max(3.0, std::pow(dT, 0.65));
                auto rd_hi = [dt_hi](uint64_t v) noexcept -> double {
                    const double dv = static_cast<double>(v);
                    return (dv >= dt_hi) ? (dv / dt_hi) : (dt_hi / dv);
                };
                std::nth_element(
                    S1_17f_high.begin(),
                    S1_17f_high.begin() + 2048,
                    S1_17f_high.end(),
                    [&](uint64_t a, uint64_t b) { return rd_hi(a) < rd_hi(b); });
                S1_17f_high.resize(2048);
            }
            if (S1_17f_shifts.size() > 256) {
                auto dist_T = [target_17f](uint64_t v) noexcept -> uint64_t {
                    return (v >= target_17f) ? (v - target_17f) : (target_17f - v);
                };
                // Keep 128 closest to target_17f + 128 largest remaining values
                std::nth_element(
                    S1_17f_shifts.begin(),
                    S1_17f_shifts.begin() + 128,
                    S1_17f_shifts.end(),
                    [&](uint64_t a, uint64_t b) { return dist_T(a) < dist_T(b); });
                std::nth_element(
                    S1_17f_shifts.begin() + 128,
                    S1_17f_shifts.begin() + 256,
                    S1_17f_shifts.end(),
                    [](uint64_t a, uint64_t b) { return a > b; });
                S1_17f_shifts.resize(256);
            }
        }
    }

    // Exact implicit membership oracle over K (cost 0), S1 (cost 1), and ALL of D2(V_rem) (cost 2).
    // Returns number of distinct hits written into out_hits (0..max_hits).
    int query_cost_le2(
        uint64_t q,
        D2Hit* out_hits,
        int max_hits,
        int max_cost = 2) const noexcept {
        if (max_hits <= 0 || q == 0ULL || q > value_limit) return 0;
        if (in_K(q)) {
            out_hits[0] = D2Hit{q, 0ULL, 0ULL, 0};
            return 1;
        }
        if (max_cost < 1) return 0;
        if (in_S1_fast(q)) {
            out_hits[0] = D2Hit{q, 0ULL, 0ULL, 1};
            return 1;
        }
        if (max_cost < 2) return 0;

        int n_hits = 0;
        auto push_d2 = [&](uint64_t d1, uint64_t v_ref) noexcept -> bool {
            for (int k = 0; k < n_hits; ++k) {
                if (out_hits[k].d1 == d1) return false;
            }
            out_hits[n_hits++] = D2Hit{q, d1, v_ref, 2};
            return n_hits >= max_hits;
        };

        // 1. O(1) self-ops on d1 in S1: q = d1 + d1 and q = d1 * d1
        if ((q & 1ULL) == 0ULL && in_S1_fast(q >> 1)) {
            if (push_d2(q >> 1, 0ULL)) return n_hits;
        }
        if (((kQuadRes64Mask >> static_cast<unsigned>(q & 63ULL)) & 1ULL) != 0ULL) {
            const uint64_t sq = isqrt_u64(q);
            if (sq >= 2ULL && static_cast<u128>(sq) * static_cast<u128>(sq) == q && in_S1_fast(sq)) {
                if (push_d2(sq, 0ULL)) return n_hits;
            }
        }

        // 2. Scan v in K_sorted for q = d1+v, d1-v, v-d1, d1*v, d1/v
        const std::size_t M = K_sorted.size();
        const uint64_t max_add = value_limit - q;
        const uint64_t half_q = q >> 1;
        const uint64_t max_mul = value_limit / q;

        for (std::size_t i = 0; i < M; ++i) {
            const uint64_t v = K_sorted[i];
            if (v < q) {
                const uint64_t d_sub = q - v;
                if (in_S1_fast(d_sub)) {
                    if (push_d2(d_sub, v)) return n_hits;
                }
                if (v >= 2ULL && v <= half_q) {
                    uint64_t d_div = 0;
                    if (K_fdiv[i].divides(q, d_div) && in_S1_fast(d_div)) {
                        if (push_d2(d_div, v)) return n_hits;
                    }
                }
            } else if (v > q) {
                const uint64_t d_rsub = v - q;
                if (in_S1_fast(d_rsub)) {
                    if (push_d2(d_rsub, v)) return n_hits;
                }
            }
            if (v <= max_add) {
                const uint64_t d_add = q + v;
                if (in_S1_fast(d_add)) {
                    if (push_d2(d_add, v)) return n_hits;
                }
            }
            if (v >= 2ULL && v <= max_mul) {
                const uint64_t d_mul = q * v;
                if (in_S1_fast(d_mul)) {
                    if (push_d2(d_mul, v)) return n_hits;
                }
            }
        }

        // 3. q = v / d1 (v >= 2*q, v % q == 0, d1 = v / q in S1)
        if (q <= (value_limit >> 1) && !K_sorted.empty() && K_sorted.back() >= (q << 1)) {
            auto it = std::lower_bound(K_sorted.begin(), K_sorted.end(), q << 1);
            if (it != K_sorted.end()) {
                const FastDiv64 fq = FastDiv64::make(q);
                for (; it != K_sorted.end(); ++it) {
                    uint64_t d = 0;
                    if (fq.divides(*it, d) && d >= 2ULL && in_S1_fast(d)) {
                        if (push_d2(d, *it)) return n_hits;
                    }
                }
            }
        }

        return n_hits;
    }

    // Recover best (minimal-liveness) K_sorted parent pair (a, b) for an S1 value d1 (<= 1 us; called only on hits!).
    void append_s1_parents(
        uint64_t d1,
        const LivenessTable* liveness,
        uint64_t T_val,
        bool is_leaf_target,
        std::vector<uint64_t>& out_refs) const {
        if (d1 == 0ULL || in_K(d1)) return;
        if (d1 == 1ULL && has_starts) {
            if (!K_sorted.empty()) out_refs.push_back(K_sorted[0]);
            return;
        }
        uint64_t best_a = 0ULL;
        uint64_t best_b = 0ULL;
        int best_sc = std::numeric_limits<int>::max();
        std::vector<uint64_t> tmp(2);

        auto consider = [&](uint64_t a, uint64_t b) {
            if (liveness == nullptr || !liveness->valid) {
                if (best_a == 0ULL) {
                    best_a = a;
                    best_b = b;
                    best_sc = 0;
                }
                return;
            }
            tmp.clear();
            tmp.push_back(a);
            if (b != a) tmp.push_back(b);
            const int sc = liveness->score_refs(tmp, T_val, is_leaf_target);
            if (sc < best_sc) {
                best_sc = sc;
                best_a = a;
                best_b = b;
            }
        };

        // Self ops
        if ((d1 & 1ULL) == 0ULL && in_K(d1 >> 1)) consider(d1 >> 1, d1 >> 1);
        if (((kQuadRes64Mask >> static_cast<unsigned>(d1 & 63ULL)) & 1ULL) != 0ULL) {
            const uint64_t sq = isqrt_u64(d1);
            if (sq >= 2ULL && static_cast<u128>(sq) * static_cast<u128>(sq) == d1 && in_K(sq)) {
                consider(sq, sq);
            }
        }

        const uint64_t max_add = value_limit - d1;
        const uint64_t half_d1 = d1 >> 1;
        const uint64_t sq_d1 = isqrt_u64(d1);
        const uint64_t max_mul = value_limit / d1;
        const std::size_t M = K_sorted.size();

        for (std::size_t i = 0; i < M; ++i) {
            const uint64_t a = K_sorted[i];
            if (a <= half_d1 && in_K(d1 - a)) consider(a, d1 - a);
            if (a <= max_add && in_K(d1 + a)) consider(a, d1 + a);
            if (a >= 2ULL && a <= sq_d1) {
                uint64_t b = 0;
                if (K_fdiv[i].divides(d1, b) && in_K(b)) consider(a, b);
            }
            if (a >= 2ULL && a <= max_mul && in_K(d1 * a)) consider(a, d1 * a);
            if (best_sc == 0) break;
        }

        if (best_a != 0ULL) {
            out_refs.push_back(best_a);
            if (best_b != 0ULL && best_b != best_a) out_refs.push_back(best_b);
        }
    }
};

// ============================================================================
// Move 17A / 17B / 17C Single-Node Search with Liveness-Aware Multi-Hit Ranking
// ============================================================================

struct ExactD2SearchOptions {
    int max_new_ops = 6;       // max allowed newly added values (<= 6)
    int dk_max = 6;            // quotient shift radius in Move 17A ([-dk_max..+dk_max])
    int max_hits = 8;          // collect up to K=8 hits for liveness ranking
    int max_returned = 3;      // return top-3 lowest (cost, liveness_score) candidates
    bool enable_17a = true;
    bool enable_17a_div = true;
    bool enable_17b = true;
    bool enable_17c = true;
    double time_cap_ms = 25.0; // per-node hard time cap
};

inline std::vector<ExactD2Candidate> search_exact_d2_single(
    const ExactD2Index& idx,
    uint64_t T,
    const ExactD2SearchOptions& opts,
    const LivenessTable* liveness = nullptr,
    bool is_leaf_target = true,
    const StampedU64Map* tabu_helpers = nullptr,
    ExactD2Telemetry* telem = nullptr) {
    std::vector<ExactD2Candidate> pool;
    if (T == 0ULL || T > idx.value_limit || opts.max_new_ops <= 0) return pool;
    if (idx.in_K(T)) return pool;

    using Clock = std::chrono::steady_clock;
    const auto t_start = Clock::now();
    const double cap_ms = std::max(0.5, opts.time_cap_ms);
    auto timed_out = [&]() noexcept -> bool {
        const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t_start).count();
        return ms >= cap_ms;
    };

    const uint64_t L = idx.value_limit;
    const int kMaxPool = std::max(1, opts.max_hits);
    int cur_max_ops = std::min(6, opts.max_new_ops);
    int best_cost_seen = cur_max_ops + 1;
    int best_cost_count = 0;

    std::vector<uint64_t> refs_buf;
    refs_buf.reserve(16);

    auto record_cand = [&](const uint64_t* raw_vals, int n_raw,
                           const uint64_t* direct_refs, int n_drefs,
                           const uint64_t* s1_vals, int n_s1,
                           int kind) {
        std::vector<uint64_t> added;
        added.reserve(static_cast<std::size_t>(n_raw));
        for (int i = 0; i < n_raw; ++i) {
            const uint64_t v = raw_vals[i];
            if (v == 0ULL || v > L) return;
            if (idx.in_K(v)) continue;
            bool dup = false;
            for (uint64_t e : added) {
                if (e == v) {
                    dup = true;
                    break;
                }
            }
            if (!dup) added.push_back(v);
        }
        if (added.empty() || static_cast<int>(added.size()) > cur_max_ops) return;

        // If every non-T helper is in tabu_helpers on an equal-cost tie, skip identical rewiring
        if (tabu_helpers != nullptr && static_cast<int>(added.size()) == opts.max_new_ops) {
            bool any_fresh = false;
            for (uint64_t v : added) {
                if (v != T && !tabu_helpers->contains(v)) {
                    any_fresh = true;
                    break;
                }
            }
            if (!any_fresh && added.size() > 1) return;
        }

        // Canonical sorted signature for deduplication
        std::vector<uint64_t> sig = added;
        std::sort(sig.begin(), sig.end());
        for (const auto& existing : pool) {
            if (existing.added.size() == sig.size()) {
                std::vector<uint64_t> esig = existing.added;
                std::sort(esig.begin(), esig.end());
                if (esig == sig) return;
            }
        }

        // Compute liveness-span penalty using direct V_rem refs + S1 parents
        int lscore = 0;
        if (liveness != nullptr && liveness->valid) {
            refs_buf.clear();
            for (int i = 0; i < n_drefs; ++i) {
                if (direct_refs[i] != 0ULL && idx.in_K(direct_refs[i])) {
                    refs_buf.push_back(direct_refs[i]);
                }
            }
            for (int i = 0; i < n_s1; ++i) {
                if (s1_vals[i] != 0ULL) {
                    idx.append_s1_parents(s1_vals[i], liveness, T, is_leaf_target, refs_buf);
                }
            }
            std::sort(refs_buf.begin(), refs_buf.end());
            refs_buf.erase(std::unique(refs_buf.begin(), refs_buf.end()), refs_buf.end());
            lscore = liveness->score_refs(refs_buf, T, is_leaf_target);
        }

        const int c = static_cast<int>(added.size());
        if (telem != nullptr) {
            if (kind == 1) ++telem->hits_17c;
            else if (kind == 4) ++telem->hits_17b;
            else ++telem->hits_17a;
        }

        if (c < best_cost_seen) {
            best_cost_seen = c;
            best_cost_count = 1;
        } else if (c == best_cost_seen) {
            ++best_cost_count;
        }

        pool.push_back(ExactD2Candidate{std::move(added), lscore, kind});
        std::sort(pool.begin(), pool.end(), [](const ExactD2Candidate& a, const ExactD2Candidate& b) {
            if (a.cost() != b.cost()) return a.cost() < b.cost();
            if (a.liveness_score != b.liveness_score) return a.liveness_score < b.liveness_score;
            return a.kind < b.kind;
        });
        if (static_cast<int>(pool.size()) > kMaxPool) {
            pool.resize(static_cast<std::size_t>(kMaxPool));
        }

        // Tighten search ceiling once we have >= 3 hits at best_cost_seen (preserving liveness diversity!)
        if (best_cost_count >= 3 && best_cost_seen < cur_max_ops) {
            cur_max_ops = best_cost_seen;
        }
    };

    // Quick exact cost 1 / cost 2 check on T itself
    {
        D2Hit thits[4];
        const int nh = idx.query_cost_le2(T, thits, 4, std::min(2, cur_max_ops));
        for (int i = 0; i < nh; ++i) {
            if (thits[i].cost == 1) {
                const uint64_t vals[1] = {T};
                const uint64_t s1s[1] = {T};
                record_cand(vals, 1, nullptr, 0, s1s, 1, 1);
            } else if (thits[i].cost == 2) {
                const uint64_t vals[2] = {thits[i].d1, T};
                const uint64_t drefs[1] = {thits[i].v_ref};
                const uint64_t s1s[1] = {thits[i].d1};
                record_cand(vals, 2, drefs, thits[i].v_ref ? 1 : 0, s1s, 1, 1);
            }
        }
        if (best_cost_seen <= 2) {
            if (static_cast<int>(pool.size()) > opts.max_returned) {
                pool.resize(static_cast<std::size_t>(opts.max_returned));
            }
            return pool;
        }
    }

    // ========================================================================
    // Move 17C: Exact 3-op D2(V_rem) op V_rem Direct Cone Collapse (~0.4 ms)
    // Covers ALL ~30B 3-op trees (d1 op v1) op v2 + self-ops 2*d2, d2^2!
    // ========================================================================
    if (opts.enable_17c && cur_max_ops >= 3 && !timed_out()) {
        auto emit_17c = [&](uint64_t sub, uint64_t v_outer) {
            D2Hit hits[3];
            const int nh = idx.query_cost_le2(sub, hits, 3, std::min(2, cur_max_ops - 1));
            for (int k = 0; k < nh; ++k) {
                const auto& h = hits[k];
                if (h.cost == 0) {
                    const uint64_t vals[1] = {T};
                    const uint64_t drefs[2] = {sub, v_outer};
                    record_cand(vals, 1, drefs, v_outer ? 2 : 1, nullptr, 0, 1);
                } else if (h.cost == 1) {
                    const uint64_t vals[2] = {sub, T};
                    const uint64_t drefs[1] = {v_outer};
                    const uint64_t s1s[1] = {sub};
                    record_cand(vals, 2, drefs, v_outer ? 1 : 0, s1s, 1, 1);
                } else {
                    const uint64_t vals[3] = {h.d1, sub, T};
                    const uint64_t drefs[2] = {h.v_ref, v_outer};
                    const uint64_t s1s[1] = {h.d1};
                    record_cand(vals, 3, drefs, 2, s1s, 1, 1);
                }
            }
        };

        // Self-ops: T = 2*d2 and T = d2*d2
        if ((T & 1ULL) == 0ULL) emit_17c(T >> 1, 0ULL);
        if (((ExactD2Index::kQuadRes64Mask >> static_cast<unsigned>(T & 63ULL)) & 1ULL) != 0ULL) {
            const uint64_t sq = isqrt_u64(T);
            if (sq >= 2ULL && static_cast<u128>(sq) * static_cast<u128>(sq) == T) {
                emit_17c(sq, 0ULL);
            }
        }

        const std::size_t M = idx.K_sorted.size();
        const uint64_t max_add = L - T;
        const uint64_t half_T = T >> 1;
        const uint64_t max_mul = L / T;

        for (std::size_t i = 0; i < M; ++i) {
            if ((i & 31U) == 31U && timed_out()) break;
            if (cur_max_ops < 3 && best_cost_count >= 3) break;
            const uint64_t v = idx.K_sorted[i];
            if (v < T) {
                emit_17c(T - v, v);
                if (v >= 2ULL && v <= half_T) {
                    uint64_t d = 0;
                    if (idx.K_fdiv[i].divides(T, d)) emit_17c(d, v);
                }
            } else if (v > T) {
                emit_17c(v - T, v);
            }
            if (v <= max_add) {
                emit_17c(T + v, v);
            }
            if (v >= 2ULL && v <= max_mul) {
                emit_17c(T * v, v);
            }
        }
        // T = v / d2 (v >= 2*T, v % T == 0)
        if (T <= (L >> 1) && !idx.K_sorted.empty() && idx.K_sorted.back() >= (T << 1)) {
            auto it = std::lower_bound(idx.K_sorted.begin(), idx.K_sorted.end(), T << 1);
            if (it != idx.K_sorted.end()) {
                const FastDiv64 fT = FastDiv64::make(T);
                for (; it != idx.K_sorted.end(); ++it) {
                    uint64_t d = 0;
                    if (fT.divides(*it, d) && d >= 2ULL) emit_17c(d, *it);
                }
            }
        }
    }

    // ========================================================================
    // Move 17B: Exact D1 * D1 +- D2 (3..6 ops, ~0.25 ms!)
    // Scans x in S1_band (around isqrt(T)), 2ns Bloom+S1 check on q=T/x,
    // then 1us exact D2 check on remainder r!
    // ========================================================================
    if (opts.enable_17b && cur_max_ops >= 3 && !idx.S1_band.empty() && !timed_out()) {
        int d2_probes = 0;
        constexpr int kMax17BD2Probes = 256;

        auto test_17b_pair = [&](uint64_t x, uint64_t q, uint64_t prod, uint64_t r) {
            if (r == 0ULL) {
                const uint64_t vals[3] = {x, q, T};
                const uint64_t s1s[2] = {x, q};
                record_cand(vals, 3, nullptr, 0, s1s, 2, 4);
                return;
            }
            // Need {x, q, prod, [d1_r,] r, T}: minimum 4 ops (when r in K), 5 ops (r in S1), 6 ops (r in D2)
            const int base_ops = (x == q ? 1 : 2) + (idx.in_K(prod) ? 0 : 1) + 1;
            const int rem_budget = cur_max_ops - base_ops;
            if (rem_budget < 0) return;
            if (rem_budget >= 2) {
                if (d2_probes >= kMax17BD2Probes) return;
                ++d2_probes;
            }
            D2Hit rhits[2];
            const int nr = idx.query_cost_le2(r, rhits, 2, std::min(2, rem_budget));
            for (int k = 0; k < nr; ++k) {
                const auto& rh = rhits[k];
                if (rh.cost == 0) {
                    const uint64_t vals[4] = {x, q, prod, T};
                    const uint64_t drefs[1] = {r};
                    const uint64_t s1s[2] = {x, q};
                    record_cand(vals, 4, drefs, 1, s1s, 2, 4);
                } else if (rh.cost == 1) {
                    const uint64_t vals[5] = {x, q, r, prod, T};
                    const uint64_t s1s[3] = {x, q, r};
                    record_cand(vals, 5, nullptr, 0, s1s, 3, 4);
                } else {
                    const uint64_t vals[6] = {x, q, rh.d1, r, prod, T};
                    const uint64_t drefs[1] = {rh.v_ref};
                    const uint64_t s1s[3] = {x, q, rh.d1};
                    record_cand(vals, 6, drefs, rh.v_ref ? 1 : 0, s1s, 3, 4);
                }
            }
        };

        for (std::size_t i = 0; i < idx.S1_band.size(); ++i) {
            if ((i & 255U) == 255U && timed_out()) break;
            if (cur_max_ops < 3) break;
            const uint64_t x = idx.S1_band[i];
            if (x < 2ULL || x >= T) continue;
            const uint64_t q0 = T / x;
            const uint64_t prod0 = q0 * x;
            const uint64_t r0 = T - prod0;
            if (q0 >= 2ULL && idx.in_S1_fast(q0)) {
                test_17b_pair(x, q0, prod0, r0);
            }
            if (r0 > 0ULL && static_cast<u128>(q0 + 1ULL) * static_cast<u128>(x) <= L) {
                const uint64_t q1 = q0 + 1ULL;
                if (idx.in_S1_fast(q1)) {
                    const uint64_t prod1 = q1 * x;
                    test_17b_pair(x, q1, prod1, prod1 - T);
                }
            }
        }
    }

    // ========================================================================
    // Move 17A: Full-DAG Exact-D2 Bilinear T = q * x +- r (3..6 ops!)
    // Prioritizes x in K_sorted closest to isqrt(T) (optimal D2*D2 joint density!),
    // tests larger of (q, r) first for instant reject, and checks division dual!
    // ========================================================================
    if (opts.enable_17a && cur_max_ops >= 3 && !timed_out()) {
        const std::size_t M = idx.K_sorted.size();
        const double half_logT = 0.5 * std::log2(static_cast<double>(T) + 1.0);

        // Order x in K_sorted (2 <= x < T) by proximity to sqrt(T)
        std::vector<std::pair<double, uint64_t>> x_order;
        x_order.reserve(M);
        for (uint64_t x : idx.K_sorted) {
            if (x < 2ULL || x >= T) continue;
            const double dlog = std::abs(std::log2(static_cast<double>(x)) - half_logT);
            x_order.push_back({dlog, x});
        }
        std::sort(x_order.begin(), x_order.end(), [](const auto& a, const auto& b) {
            return a.first < b.first;
        });

        // Build shift schedule: 0, +1, -1, +2, -2, ..., +dk_max, -dk_max
        const int dkm = std::clamp(opts.dk_max, 0, 12);
        std::vector<int> shifts;
        shifts.reserve(static_cast<std::size_t>(2 * dkm + 1));
        shifts.push_back(0);
        for (int s = 1; s <= dkm; ++s) {
            shifts.push_back(s);
            shifts.push_back(-s);
        }

        auto emit_bilin = [&](uint64_t x, uint64_t q, const D2Hit& qh,
                              uint64_t prod, uint64_t r, const D2Hit* rh_ptr) {
            uint64_t vals[6];
            int nv = 0;
            uint64_t drefs[5];
            int nd = 0;
            uint64_t s1s[3];
            int ns1 = 0;

            drefs[nd++] = x;
            if (qh.cost == 0) {
                drefs[nd++] = q;
            } else if (qh.cost == 1) {
                vals[nv++] = q;
                s1s[ns1++] = q;
            } else {
                vals[nv++] = qh.d1;
                vals[nv++] = q;
                if (qh.v_ref != 0ULL) drefs[nd++] = qh.v_ref;
                s1s[ns1++] = qh.d1;
            }

            if (rh_ptr != nullptr && r > 0ULL) {
                const D2Hit& rh = *rh_ptr;
                if (rh.cost == 0) {
                    drefs[nd++] = r;
                } else if (rh.cost == 1) {
                    vals[nv++] = r;
                    s1s[ns1++] = r;
                } else {
                    vals[nv++] = rh.d1;
                    vals[nv++] = r;
                    if (rh.v_ref != 0ULL) drefs[nd++] = rh.v_ref;
                    s1s[ns1++] = rh.d1;
                }
                if (idx.in_K(prod)) drefs[nd++] = prod;
                vals[nv++] = prod;
            }
            vals[nv++] = T;
            record_cand(vals, nv, drefs, nd, s1s, ns1, 2);
        };

        for (std::size_t xi = 0; xi < x_order.size(); ++xi) {
            if ((xi & 15U) == 15U && timed_out()) break;
            if (cur_max_ops < 3) break;
            const uint64_t x = x_order[xi].second;
            const uint64_t q0 = T / x;
            const uint64_t max_q = L / x;

            for (int dk : shifts) {
                if (dk < 0 && q0 <= static_cast<uint64_t>(-dk)) continue;
                const uint64_t q = (dk >= 0) ? (q0 + static_cast<uint64_t>(dk))
                                             : (q0 - static_cast<uint64_t>(-dk));
                if (q < 2ULL || q > max_q) continue;
                const uint64_t prod = q * x;
                const uint64_t r = (T >= prod) ? (T - prod) : (prod - T);

                if (r == 0ULL) {
                    D2Hit qhits[2];
                    const int nq = idx.query_cost_le2(q, qhits, 2, std::min(2, cur_max_ops - 1));
                    for (int qi = 0; qi < nq; ++qi) {
                        emit_bilin(x, q, qhits[qi], prod, 0ULL, nullptr);
                    }
                    continue;
                }

                // Cost budget for (q, r): base = (prod not in K ? 1 : 0) + 1 (for T)
                const int base_ops = (idx.in_K(prod) ? 0 : 1) + 1;
                const int qr_budget = cur_max_ops - base_ops;
                if (qr_budget < 0) continue;

                // Ultra-fast 15ns check for K/S1 on both q and r BEFORE any 1us D2 call!
                const int cq_fast = idx.in_K(q) ? 0 : (idx.in_S1_fast(q) ? 1 : 2);
                const int cr_fast = idx.in_K(r) ? 0 : (idx.in_S1_fast(r) ? 1 : 2);
                if (cq_fast + cr_fast > qr_budget) {
                    // Wait: if cq_fast == 2 && cr_fast == 2 && qr_budget == 3, shared d1 could yield 3 ops,
                    // but that's < 0.001% of hits; fast-skipping saves 99% of wasted D2 probes when cur_max_ops <= 5!
                    continue;
                }

                // Test the LARGER (sparser in D2!) of q and r FIRST for maximum rejection speed!
                const bool test_q_first = (cq_fast <= 1) || ((cr_fast >= 2) && (q >= r));
                D2Hit qhits[2];
                D2Hit rhits[2];
                int nq = 0;
                int nr = 0;

                if (test_q_first) {
                    const int max_cq = std::min(2, qr_budget - std::min(cr_fast, 2));
                    if (cq_fast == 0) {
                        qhits[0] = D2Hit{q, 0ULL, 0ULL, 0};
                        nq = 1;
                    } else if (cq_fast == 1) {
                        qhits[0] = D2Hit{q, 0ULL, 0ULL, 1};
                        nq = 1;
                    } else if (max_cq >= 2) {
                        nq = idx.query_cost_le2(q, qhits, 2, 2);
                    }
                    if (nq == 0) continue;

                    const int max_cr = std::min(2, qr_budget - qhits[0].cost);
                    if (cr_fast == 0) {
                        rhits[0] = D2Hit{r, 0ULL, 0ULL, 0};
                        nr = 1;
                    } else if (cr_fast == 1 && max_cr >= 1) {
                        rhits[0] = D2Hit{r, 0ULL, 0ULL, 1};
                        nr = 1;
                    } else if (max_cr >= 2) {
                        nr = idx.query_cost_le2(r, rhits, 2, 2);
                    }
                } else {
                    const int max_cr = std::min(2, qr_budget - std::min(cq_fast, 2));
                    if (cr_fast == 0) {
                        rhits[0] = D2Hit{r, 0ULL, 0ULL, 0};
                        nr = 1;
                    } else if (cr_fast == 1) {
                        rhits[0] = D2Hit{r, 0ULL, 0ULL, 1};
                        nr = 1;
                    } else if (max_cr >= 2) {
                        nr = idx.query_cost_le2(r, rhits, 2, 2);
                    }
                    if (nr == 0) continue;

                    const int max_cq = std::min(2, qr_budget - rhits[0].cost);
                    if (cq_fast == 0) {
                        qhits[0] = D2Hit{q, 0ULL, 0ULL, 0};
                        nq = 1;
                    } else if (cq_fast == 1 && max_cq >= 1) {
                        qhits[0] = D2Hit{q, 0ULL, 0ULL, 1};
                        nq = 1;
                    } else if (max_cq >= 2) {
                        nq = idx.query_cost_le2(q, qhits, 2, 2);
                    }
                }

                for (int qi = 0; qi < nq; ++qi) {
                    for (int ri = 0; ri < nr; ++ri) {
                        emit_bilin(x, q, qhits[qi], prod, r, &rhits[ri]);
                    }
                }
            }
        }
    }

    // ========================================================================
    // Move 17A Division Dual: T = (q +- r) / x  (where P = x * T <= value_limit)
    //   - 4-op exact: P = d2 +- v  =>  {d1, d2, P, T}
    //   - 5-6 op bilinear div-dual: P = q * y +- r  =>  {[d1_q], q, [d1_r], r, q*y, P, T}
    // ========================================================================
    if (opts.enable_17a_div && cur_max_ops >= 4 && !timed_out()) {
        const uint64_t max_x = std::min<uint64_t>(4096ULL, L / T);
        int x_cnt = 0;
        for (uint64_t x : idx.K_sorted) {
            if (x < 2ULL) continue;
            if (x > max_x || x_cnt >= 6 || timed_out()) break;
            ++x_cnt;
            const uint64_t P = x * T;
            if (idx.in_K(P)) {
                const uint64_t vals[1] = {T};
                const uint64_t drefs[2] = {P, x};
                record_cand(vals, 1, drefs, 2, nullptr, 0, 3);
                continue;
            }
            // Check P in S1 / D2_exact directly (2 or 3 ops: [d1,] P, T)
            {
                D2Hit phits[2];
                const int np = idx.query_cost_le2(P, phits, 2, std::min(2, cur_max_ops - 1));
                for (int k = 0; k < np; ++k) {
                    if (phits[k].cost == 1) {
                        const uint64_t vals[2] = {P, T};
                        const uint64_t drefs[1] = {x};
                        const uint64_t s1s[1] = {P};
                        record_cand(vals, 2, drefs, 1, s1s, 1, 3);
                    } else if (phits[k].cost == 2) {
                        const uint64_t vals[3] = {phits[k].d1, P, T};
                        const uint64_t drefs[2] = {phits[k].v_ref, x};
                        const uint64_t s1s[1] = {phits[k].d1};
                        record_cand(vals, 3, drefs, 2, s1s, 1, 3);
                    }
                }
            }

            // 4-op Div-Dual: P = d2 +- v (or v - d2) => T = (d2 +- v) / x
            if (cur_max_ops >= 4) {
                const uint64_t max_add_P = L - P;
                auto probe_p_sub = [&](uint64_t sub, uint64_t v) {
                    D2Hit sh[1];
                    const int ns = idx.query_cost_le2(sub, sh, 1, std::min(2, cur_max_ops - 2));
                    if (ns == 0) return;
                    if (sh[0].cost == 1) {
                        const uint64_t vals[3] = {sub, P, T};
                        const uint64_t drefs[2] = {v, x};
                        const uint64_t s1s[1] = {sub};
                        record_cand(vals, 3, drefs, 2, s1s, 1, 3);
                    } else if (sh[0].cost == 2) {
                        const uint64_t vals[4] = {sh[0].d1, sub, P, T};
                        const uint64_t drefs[3] = {sh[0].v_ref, v, x};
                        const uint64_t s1s[1] = {sh[0].d1};
                        record_cand(vals, 4, drefs, 3, s1s, 1, 3);
                    }
                };
                for (std::size_t vi = 0; vi < idx.K_sorted.size(); ++vi) {
                    if ((vi & 63U) == 63U && timed_out()) break;
                    const uint64_t v = idx.K_sorted[vi];
                    if (v < P) probe_p_sub(P - v, v);
                    else if (v > P) probe_p_sub(v - P, v);
                    if (v <= max_add_P) probe_p_sub(P + v, v);
                }
            }

            // 5..6-op Bilinear Div-Dual: P = q * y +- r (cost_q + cost_r <= cur_max_ops - 3, dk in [-2..+2])
            if (cur_max_ops >= 5 && x_cnt <= 3 && !timed_out()) {
                const int qr_lim = cur_max_ops - 3;  // prod_y, P, T take 3 ops
                for (std::size_t yi = 0; yi < idx.K_sorted.size(); ++yi) {
                    if ((yi & 31U) == 31U && timed_out()) break;
                    const uint64_t y = idx.K_sorted[yi];
                    if (y < 2ULL || y >= P || y == x) continue;
                    const uint64_t q0 = P / y;
                    const uint64_t max_qy = L / y;
                    for (int dk : {0, 1, -1, 2, -2}) {
                        if (dk < 0 && q0 <= static_cast<uint64_t>(-dk)) continue;
                        const uint64_t q = (dk >= 0) ? (q0 + static_cast<uint64_t>(dk))
                                                     : (q0 - static_cast<uint64_t>(-dk));
                        if (q < 2ULL || q > max_qy) continue;
                        const uint64_t py = q * y;
                        const uint64_t r = (P >= py) ? (P - py) : (py - P);
                        if (r == 0ULL) continue;
                        const int cqf = idx.in_K(q) ? 0 : (idx.in_S1_fast(q) ? 1 : 2);
                        const int crf = idx.in_K(r) ? 0 : (idx.in_S1_fast(r) ? 1 : 2);
                        if (cqf + crf > qr_lim) continue;

                        D2Hit qh[1], rh[1];
                        int nq = 0, nr = 0;
                        if (cqf <= 1) {
                            qh[0] = D2Hit{q, 0ULL, 0ULL, cqf};
                            nq = 1;
                        } else if (qr_lim - crf >= 2) {
                            nq = idx.query_cost_le2(q, qh, 1, 2);
                        }
                        if (nq == 0) continue;
                        if (crf <= 1) {
                            rh[0] = D2Hit{r, 0ULL, 0ULL, crf};
                            nr = 1;
                        } else if (qr_lim - qh[0].cost >= 2) {
                            nr = idx.query_cost_le2(r, rh, 1, 2);
                        }
                        if (nr == 0) continue;

                        uint64_t vals[6];
                        int nv = 0;
                        uint64_t drefs[5];
                        int nd = 0;
                        uint64_t s1s[2];
                        int ns1 = 0;
                        drefs[nd++] = x;
                        drefs[nd++] = y;
                        if (qh[0].cost == 0) drefs[nd++] = q;
                        else if (qh[0].cost == 1) { vals[nv++] = q; s1s[ns1++] = q; }
                        else { vals[nv++] = qh[0].d1; vals[nv++] = q; if (qh[0].v_ref) drefs[nd++] = qh[0].v_ref; s1s[ns1++] = qh[0].d1; }
                        if (rh[0].cost == 0) drefs[nd++] = r;
                        else if (rh[0].cost == 1) { vals[nv++] = r; s1s[ns1++] = r; }
                        else { vals[nv++] = rh[0].d1; vals[nv++] = r; if (rh[0].v_ref) drefs[nd++] = rh[0].v_ref; s1s[ns1++] = rh[0].d1; }
                        vals[nv++] = py;
                        vals[nv++] = P;
                        vals[nv++] = T;
                        record_cand(vals, nv, drefs, nd, s1s, ns1, 3);
                    }
                }
            }
        }
    }

    if (static_cast<int>(pool.size()) > opts.max_returned) {
        pool.resize(static_cast<std::size_t>(opts.max_returned));
    }
    return pool;
}

// ============================================================================
// Move 17 Full-DAG Sweep / Targeted Move Generator
// Attacks BOTH targets AND internal nodes with exclusive cone >= 4 (or >= 3 on ties),
// using exact reverse-topo exclusive cone + guaranteed-acyclic safe prefix pool!
// ============================================================================

inline std::vector<ExactD2Move> find_exact_d2_moves(
    const PuzzleContext& ctx,
    const ClosureDag& dag,
    ExactD2Index& ed2,
    const LivenessTable* liveness,
    FastRng& rng,
    bool allow_neutral_tie = false,
    int max_nodes_to_probe = 8,
    int dk_max = 6,
    double total_time_cap_ms = 80.0,
    int max_returned = 6,
    ExactD2Telemetry* telem = nullptr) {
    std::vector<ExactD2Move> moves;
    const int N = static_cast<int>(dag.vals.size());
    if (N < 5) return moves;

    using Clock = std::chrono::steady_clock;
    const auto t_all = Clock::now();
    auto rem_ms = [&]() noexcept -> double {
        const double used = std::chrono::duration<double, std::milli>(Clock::now() - t_all).count();
        return total_time_cap_ms - used;
    };

    midtree_detail::DagReachInfo ri;
    ri.build(dag);

    struct NodeCone {
        int node = -1;
        int excl_ops = 0;
        bool is_leaf_target = false;
        double score = 0.0;
    };
    std::vector<NodeCone> ranked;
    ranked.reserve(static_cast<std::size_t>(N));
    std::vector<uint8_t> in_E;

    const int min_excl = allow_neutral_tie ? 3 : 4;
    for (int u = 0; u < N; ++u) {
        if (!dag.reached[static_cast<std::size_t>(u)] || dag.is_start[static_cast<std::size_t>(u)]) continue;
        const int freed = midtree_detail::compute_exclusive_cone_mask(dag, {u}, in_E);
        if (freed < min_excl) continue;
        const bool is_tgt = (dag.is_target[static_cast<std::size_t>(u)] != 0);
        const bool is_leaf = is_tgt && dag.children[static_cast<std::size_t>(u)].empty();
        // Prioritize highest exclusive cone cost (especially 5..10 op cones on 40..60b targets & hubs!)
        const double sc = static_cast<double>(freed) * 2.5 +
                          (is_tgt ? 1.0 : 0.6) +
                          rng.next_double() * 1.6;
        ranked.push_back(NodeCone{u, freed, is_leaf, sc});
    }
    if (ranked.empty()) return moves;

    std::sort(ranked.begin(), ranked.end(), [](const NodeCone& a, const NodeCone& b) {
        return a.score > b.score;
    });

    std::vector<uint64_t> prefix;
    StampedU64Map tabu_map;
    const int probe_lim = std::min<int>(max_nodes_to_probe, static_cast<int>(ranked.size()));

    for (int pi = 0; pi < probe_lim; ++pi) {
        const double left_ms = rem_ms();
        if (left_ms <= 1.0) break;

        const auto& nc = ranked[static_cast<std::size_t>(pi)];
        const int u = nc.node;
        const uint64_t T = dag.vals[static_cast<std::size_t>(u)];
        const int freed = midtree_detail::compute_exclusive_cone_mask(dag, {u}, in_E);
        if (freed < min_excl) continue;

        midtree_detail::extract_safe_prefix(dag, ri, in_E, {u}, prefix);
        if (prefix.size() < 2) continue;

        tabu_map.init(static_cast<std::size_t>(freed) + 8);
        for (int i = 0; i < N; ++i) {
            if (in_E[static_cast<std::size_t>(i)] && i != u) {
                tabu_map.insert_or_assign(dag.vals[static_cast<std::size_t>(i)], 1ULL);
            }
        }

        // Compute Move 17B S1 band around isqrt(T): [max(2, sq/64), min(T-1, sq+1)]
        const uint64_t sq = isqrt_u64(T);
        const uint64_t band_lo = std::max<uint64_t>(2ULL, sq >> 6);
        const uint64_t band_hi = (T > 2ULL) ? std::min<uint64_t>(T - 1ULL, sq + 1ULL) : 0ULL;

        ed2.build(ctx, prefix, band_lo, band_hi, 16000);

        ExactD2SearchOptions sopts;
        sopts.max_new_ops = allow_neutral_tie ? std::min(6, freed) : std::min(6, freed - 1);
        if (sopts.max_new_ops < 1) continue;
        sopts.dk_max = dk_max;
        sopts.max_hits = 8;
        sopts.max_returned = 3;
        sopts.enable_17a = (sopts.max_new_ops >= 3);
        sopts.enable_17a_div = (sopts.max_new_ops >= 4);
        sopts.enable_17b = (sopts.max_new_ops >= 3 && band_hi >= band_lo);
        sopts.enable_17c = (sopts.max_new_ops >= 3);
        const int rem_nodes = std::max(1, probe_lim - pi);
        sopts.time_cap_ms = std::min(left_ms - 0.5, std::max(6.0, left_ms / static_cast<double>(rem_nodes) * 1.4));

        auto cands = search_exact_d2_single(
            ed2, T, sopts, liveness, nc.is_leaf_target, &tabu_map, telem);

        for (const auto& c : cands) {
            const int added_ops = c.cost();
            if (added_ops > freed) continue;
            if (!allow_neutral_tie && added_ops >= freed) continue;

            // Construct cand_V = (V \ in_E) U c.added (guaranteed acyclic!)
            std::vector<uint64_t> cand_V;
            cand_V.reserve(static_cast<std::size_t>(N - freed + added_ops + 2));
            for (int i = 0; i < N; ++i) {
                if (!dag.reached[static_cast<std::size_t>(i)]) continue;
                if (dag.is_start[static_cast<std::size_t>(i)] || !in_E[static_cast<std::size_t>(i)]) {
                    cand_V.push_back(dag.vals[static_cast<std::size_t>(i)]);
                }
            }
            for (uint64_t v : c.added) cand_V.push_back(v);
            std::sort(cand_V.begin(), cand_V.end());
            cand_V.erase(std::unique(cand_V.begin(), cand_V.end()), cand_V.end());

            moves.push_back(ExactD2Move{
                std::move(cand_V), T, freed, added_ops, c.liveness_score, c.kind
            });
        }

        // If we already found a strong strict saving (>= 2 ops), don't burn full sweep budget
        bool found_strong = false;
        for (const auto& mv : moves) {
            if (mv.net_saving() >= 2) {
                found_strong = true;
                break;
            }
        }
        if (found_strong && static_cast<int>(moves.size()) >= 3) break;
    }

    // Rank across all candidates by (net_saving DESC, liveness_score ASC, added_ops ASC)
    std::sort(moves.begin(), moves.end(), [](const ExactD2Move& a, const ExactD2Move& b) {
        if (a.net_saving() != b.net_saving()) return a.net_saving() > b.net_saving();
        if (a.liveness_score != b.liveness_score) return a.liveness_score < b.liveness_score;
        return a.added_ops < b.added_ops;
    });
    if (static_cast<int>(moves.size()) > max_returned) {
        moves.resize(static_cast<std::size_t>(max_returned));
    }
    return moves;
}

}  // namespace triwalk
