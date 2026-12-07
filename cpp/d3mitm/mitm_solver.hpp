#pragma once

// Clean-room Exact 0-9 Op D3-MITM Solver (Direct + Sequential-Target Delta + Ceiling-Safe Fallback).

#include <omp.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

#include "bank.hpp"
#include "d3_table.hpp"
#include "factor.hpp"
#include "verifier.hpp"

namespace d3mitm {

// Lemire / Granlund-Montgomery exact 64-bit unsigned divisibility & quotient test.
// For any d >= 1: n % d == 0 iff (n & tz_mask) == 0 && ((n >> tz) * inv) <= max_q;
// and when divisible, q = (n >> tz) * inv is the exact quotient n / d.
struct FastDiv {
    uint64_t d = 1;
    uint64_t inv = 1;
    uint64_t max_q = ~0ULL;
    uint64_t tz_mask = 0;
    int tz = 0;

    static FastDiv make(uint64_t divisor) noexcept {
        FastDiv fd;
        fd.d = divisor;
        if (divisor <= 1) {
            fd.inv = 1;
            fd.max_q = ~0ULL;
            fd.tz_mask = 0;
            fd.tz = 0;
            return fd;
        }
        fd.tz = std::countr_zero(divisor);
        fd.tz_mask = (uint64_t(1) << fd.tz) - 1;
        uint64_t odd = divisor >> fd.tz;
        uint64_t inv = odd;
        for (int k = 0; k < 5; ++k) {
            inv *= uint64_t(2) - odd * inv;
        }
        fd.inv = inv;
        fd.max_q = ((~0ULL) >> fd.tz) / odd;
        return fd;
    }

    inline bool divisible(uint64_t n, uint64_t& q) const noexcept {
        if ((n & tz_mask) != 0) return false;
        uint64_t cand = (n >> tz) * inv;
        if (cand <= max_q) {
            q = cand;
            return true;
        }
        return false;
    }
};

struct TargetSolution {
    uint64_t target = 0;
    int cost = 1000000;
    bool used_delta = false;
    std::string mode;  // e.g. "D3", "5A", "6A", "7A", "7B", "8A", "8D-twoptr", "9A", "9D", "FB"
    std::vector<santa2026::Instruction> ops;
};

struct SolveConfig {
    int threads = 4;
    bool allow_delta = true;
    int max_search_cost = 9;
    // Per-target probe budgets for expensive phases (8A/8C/9A/9B/9D)
    std::size_t budget_8a_probes = 600000ULL;
    std::size_t budget_8c_probes = 500000ULL;
    std::size_t budget_9d_probes = 600000ULL;
    std::size_t budget_9a_probes = 1000000ULL;
    std::size_t budget_9b_probes = 300000ULL;
    int max_d1_for_9a = 250;
    double per_target_time_cap_sec = 0.0;  // 0 = no per-target wall cap
};

namespace detail_mitm {

// Helper to emit a 1-op binary instruction using char op
inline santa2026::Instruction bin_inst(char op, int a, int b, int d) noexcept {
    return santa2026::Instruction{op, a, b, d};
}

// Emit a ceiling-safe 1-scratch-reg delta update:
//   r_prev holds T_prev. We want r_prev = T_prev + signA * valA + signB * valB = T_new.
//   A_ops / B_ops are emitted by lambdas into scratch reg `r0` (never touching r_prev).
//   Supports: (+A + B), (+A - B), (-A + B).
template <typename EmitA, typename EmitB>
inline bool emit_delta_addsub(
    uint64_t t_prev,
    uint64_t limit,
    uint64_t valA,
    bool addA,
    EmitA&& emitA,
    uint64_t valB,
    bool addB,
    EmitB&& emitB,
    int r_prev,
    int r0,
    int r1,
    std::vector<santa2026::Instruction>& out) {
    if (addA && addB) {
        // T_prev + A + B = T_new <= limit -> T_prev + A < T_new <= limit (always safe!)
        int ra = emitA(r0, out);
        out.push_back(bin_inst('+', r_prev, ra, r_prev));
        int rb = emitB(r0, out);
        out.push_back(bin_inst('+', r_prev, rb, r_prev));
        return true;
    }
    if (addA && !addB) {
        // T_prev + A - B = T_new. Prefer subtracting B first if B < T_prev (always ceiling-safe!).
        if (valB < t_prev) {
            int rb = emitB(r0, out);
            out.push_back(bin_inst('-', r_prev, rb, r_prev));
            int ra = emitA(r0, out);
            out.push_back(bin_inst('+', r_prev, ra, r_prev));
            return true;
        }
        if (static_cast<u128>(t_prev) + valA <= limit) {
            int ra = emitA(r0, out);
            out.push_back(bin_inst('+', r_prev, ra, r_prev));
            int rb = emitB(r0, out);
            out.push_back(bin_inst('-', r_prev, rb, r_prev));
            return true;
        }
        if (r1 >= 0 && valA > valB) {
            int ra = emitA(r0, out);
            int rb = emitB(r1, out);
            out.push_back(bin_inst('-', ra, rb, r0));
            out.push_back(bin_inst('+', r_prev, r0, r_prev));
            return true;
        }
        return false;
    }
    if (!addA && addB) {
        return emit_delta_addsub(t_prev, limit, valB, true, emitB, valA, false, emitA, r_prev, r0, r1, out);
    }
    return false;
}

// Software-prefetched U-scan on sorted D3 for X = u * m + v, u * m - v, or v - u * m.
// Searches within [i_lo, i_hi) with 16-entry prefetch pipeline into d3_set.
struct MulAddHit {
    bool found = false;
    uint64_t u = 0;
    uint64_t v = 0;
    int sign_mode = 0;  // 0: u*m + v, 1: u*m - v, 2: v - u*m
};

inline MulAddHit u_scan_mul_addsub(
    const D3Table& tbl,
    uint64_t X,
    uint64_t m,
    uint64_t v_cap,
    uint64_t limit,
    std::size_t max_probes,
    std::size_t& probes_used) {
    MulAddHit hit;
    const auto& vals = tbl.d3_vals;
    if (vals.empty() || m < 2) return hit;
    const uint64_t max_d3 = vals.back();
    const uint64_t eff_vcap = std::min(v_cap, max_d3);

    constexpr int PREFETCH_DIST = 16;

    // 1) X = u * m + v  (1 <= v <= min(X - 1, eff_vcap))
    // Walk i BACKWARD from i_hi - 1 so v = X - u*m starts small and sweeps dense band first!
    if (X > 1) {
        const uint64_t vmax = std::min(X - 1, eff_vcap);
        const uint64_t prod_lo = X - vmax;
        const uint64_t u_lo = static_cast<uint64_t>((static_cast<u128>(prod_lo) + m - 1) / m);
        const uint64_t u_hi = (X - 1) / m;
        if (u_lo <= u_hi && u_lo <= max_d3) {
            auto it_lo = std::lower_bound(vals.begin(), vals.end(), u_lo);
            auto it_hi = std::upper_bound(it_lo, vals.end(), u_hi);
            std::size_t lo = static_cast<std::size_t>(it_lo - vals.begin());
            std::size_t hi = static_cast<std::size_t>(it_hi - vals.begin());
            if (hi > lo) {
                std::size_t cnt = std::min(hi - lo, max_probes);
                const uint64_t* ptr = vals.data();
                for (std::size_t step = 0; step < cnt; ++step) {
                    if (step + PREFETCH_DIST < cnt) {
                        uint64_t up = ptr[hi - 1 - (step + PREFETCH_DIST)];
                        uint64_t vp = X - up * m;
                        tbl.d3_set.prefetch(vp);
                    }
                    uint64_t u = ptr[hi - 1 - step];
                    uint64_t v = X - u * m;
                    if (tbl.d3_set.contains(v)) {
                        probes_used += step + 1;
                        hit.found = true;
                        hit.u = u;
                        hit.v = v;
                        hit.sign_mode = 0;
                        return hit;
                    }
                }
                probes_used += cnt;
                if (cnt >= max_probes) return hit;
                max_probes -= cnt;
            }
        }
    }

    // 2) X = u * m - v  (1 <= v <= min(eff_vcap, limit - X))
    // Walk i FORWARD from i_lo so v = u*m - X starts small!
    if (limit > X && max_probes > 0) {
        const uint64_t vmax = std::min(eff_vcap, limit - X);
        const uint64_t u_lo = static_cast<uint64_t>((static_cast<u128>(X) + 1 + m - 1) / m);
        const uint64_t u_hi = static_cast<uint64_t>((static_cast<u128>(X) + vmax) / m);
        if (u_lo <= u_hi && u_lo <= max_d3) {
            auto it_lo = std::lower_bound(vals.begin(), vals.end(), u_lo);
            auto it_hi = std::upper_bound(it_lo, vals.end(), u_hi);
            std::size_t lo = static_cast<std::size_t>(it_lo - vals.begin());
            std::size_t hi = static_cast<std::size_t>(it_hi - vals.begin());
            if (hi > lo) {
                std::size_t cnt = std::min(hi - lo, max_probes);
                const uint64_t* ptr = vals.data();
                for (std::size_t step = 0; step < cnt; ++step) {
                    if (step + PREFETCH_DIST < cnt) {
                        uint64_t up = ptr[lo + step + PREFETCH_DIST];
                        uint64_t vp = up * m - X;
                        tbl.d3_set.prefetch(vp);
                    }
                    uint64_t u = ptr[lo + step];
                    uint64_t v = u * m - X;
                    if (tbl.d3_set.contains(v)) {
                        probes_used += step + 1;
                        hit.found = true;
                        hit.u = u;
                        hit.v = v;
                        hit.sign_mode = 1;
                        return hit;
                    }
                }
                probes_used += cnt;
                if (cnt >= max_probes) return hit;
                max_probes -= cnt;
            }
        }
    }

    // 3) X = v - u * m  (only when max_d3 > X)
    if (max_d3 > X && max_probes > 0) {
        const uint64_t vmax = std::min(max_d3, limit);
        const uint64_t u_hi = (vmax - X) / m;
        if (u_hi >= 1) {
            auto it_hi = std::upper_bound(vals.begin(), vals.end(), u_hi);
            std::size_t hi = static_cast<std::size_t>(it_hi - vals.begin());
            std::size_t cnt = std::min(hi, max_probes);
            const uint64_t* ptr = vals.data();
            for (std::size_t step = 0; step < cnt; ++step) {
                if (step + PREFETCH_DIST < cnt) {
                    uint64_t up = ptr[step + PREFETCH_DIST];
                    tbl.d3_set.prefetch(X + up * m);
                }
                uint64_t u = ptr[step];
                uint64_t v = X + u * m;
                if (tbl.d3_set.contains(v)) {
                    probes_used += step + 1;
                    hit.found = true;
                    hit.u = u;
                    hit.v = v;
                    hit.sign_mode = 2;
                    return hit;
                }
            }
            probes_used += cnt;
        }
    }

    return hit;
}

// Fast exact count of candidate u's in U-scan range for ranking multipliers m (O(log N)).
inline std::size_t count_u_candidates(
    const D3Table& tbl,
    uint64_t X,
    uint64_t m,
    uint64_t v_cap,
    uint64_t limit) noexcept {
    const auto& vals = tbl.d3_vals;
    if (vals.empty() || m < 2) return 0;
    const uint64_t max_d3 = vals.back();
    const uint64_t eff_vcap = std::min(v_cap, max_d3);
    std::size_t total = 0;
    if (X > 1) {
        const uint64_t vmax = std::min(X - 1, eff_vcap);
        const uint64_t u_lo = static_cast<uint64_t>((static_cast<u128>(X - vmax) + m - 1) / m);
        const uint64_t u_hi = (X - 1) / m;
        if (u_lo <= u_hi && u_lo <= max_d3) {
            auto it_lo = std::lower_bound(vals.begin(), vals.end(), u_lo);
            auto it_hi = std::upper_bound(it_lo, vals.end(), u_hi);
            total += static_cast<std::size_t>(it_hi - it_lo);
        }
    }
    if (limit > X) {
        const uint64_t vmax = std::min(eff_vcap, limit - X);
        const uint64_t u_lo = static_cast<uint64_t>((static_cast<u128>(X) + 1 + m - 1) / m);
        const uint64_t u_hi = static_cast<uint64_t>((static_cast<u128>(X) + vmax) / m);
        if (u_lo <= u_hi && u_lo <= max_d3) {
            auto it_lo = std::lower_bound(vals.begin(), vals.end(), u_lo);
            auto it_hi = std::upper_bound(it_lo, vals.end(), u_hi);
            total += static_cast<std::size_t>(it_hi - it_lo);
        }
    }
    return total;
}

// Sequential two-pointer scan on sorted D3 for X = u + v or X = u - v.
// 100% sequential DRAM streaming!
struct TwoPtrHit {
    bool found = false;
    uint64_t u = 0;
    uint64_t v = 0;
    bool is_sub = false;  // false: u + v == X, true: u - v == X
};

inline TwoPtrHit twoptr_d3_addsub(const D3Table& tbl, uint64_t X, uint64_t limit) noexcept {
    TwoPtrHit hit;
    const auto& vals = tbl.d3_vals;
    const std::size_t n = vals.size();
    if (n == 0) return hit;
    const uint64_t* ptr = vals.data();

    // 1) X = u + v (lo <= hi, ptr[lo] + ptr[hi] == X)
    {
        auto it_hi = std::lower_bound(vals.begin(), vals.end(), X);
        if (it_hi != vals.begin()) {
            std::size_t hi = static_cast<std::size_t>(it_hi - vals.begin()) - 1;
            uint64_t min_u = (X > ptr[hi]) ? (X - ptr[hi]) : 0ULL;
            std::size_t lo = static_cast<std::size_t>(std::lower_bound(vals.begin(), vals.begin() + static_cast<std::ptrdiff_t>(hi + 1), min_u) - vals.begin());
            while (lo <= hi) {
                u128 s = static_cast<u128>(ptr[lo]) + ptr[hi];
                if (s == X) {
                    hit.found = true;
                    hit.u = ptr[lo];
                    hit.v = ptr[hi];
                    hit.is_sub = false;
                    return hit;
                }
                if (s < X) {
                    ++lo;
                } else {
                    if (hi == 0) break;
                    --hi;
                }
            }
        }
    }

    // 2) X = u - v (u = X + v <= limit)
    if (vals.back() > X && limit > X) {
        auto it_r = std::upper_bound(vals.begin(), vals.end(), X);
        std::size_t r = static_cast<std::size_t>(it_r - vals.begin());
        std::size_t l = 0;
        while (r < n && l < n) {
            uint64_t u = ptr[r];
            if (u > limit) break;
            uint64_t want_v = u - X;
            while (l < n && ptr[l] < want_v) ++l;
            if (l < n && ptr[l] == want_v) {
                hit.found = true;
                hit.u = u;
                hit.v = want_v;
                hit.is_sub = true;
                return hit;
            }
            ++r;
        }
    }

    return hit;
}

// Backward 1-step from target X using bank B -> checks D3 (or D2).
struct BackStep1 {
    bool found = false;
    uint64_t u = 0;
    int b_reg = 0;
    char op = '+';  // forward op: X = u op b (or b op u if rev)
    bool rev = false;
};

inline BackStep1 find_back1_bank(
    const D3Table& tbl,
    const FlatU64Set& set,
    uint64_t X,
    uint64_t limit) noexcept {
    BackStep1 res;
    const int K = static_cast<int>(tbl.bank.size());
    for (int bi = 0; bi < K; ++bi) {
        const uint64_t b = tbl.bank[static_cast<std::size_t>(bi)];
        // X = u + b -> u = X - b
        if (X > b && set.contains(X - b)) {
            return {true, X - b, bi, '+', false};
        }
        // X = u - b -> u = X + b <= limit
        if (static_cast<u128>(X) + b <= limit && set.contains(X + b)) {
            return {true, X + b, bi, '-', false};
        }
        // X = b - u -> u = b - X
        if (b > X && set.contains(b - X)) {
            return {true, b - X, bi, '-', true};
        }
        // X = u * b -> u = X / b
        if (b > 1 && X % b == 0 && set.contains(X / b)) {
            return {true, X / b, bi, '*', false};
        }
        // X = u / b -> u = X * b <= limit
        if (b > 1 && static_cast<u128>(X) * b <= limit && set.contains(X * b)) {
            return {true, X * b, bi, '/', false};
        }
        // X = b / u -> u = b / X
        if (X > 1 && b >= X && b % X == 0 && set.contains(b / X)) {
            return {true, b / X, bi, '/', true};
        }
    }
    return res;
}

inline santa2026::Instruction emit_back1_op(const BackStep1& bs, int src_reg, int dst_reg) noexcept {
    if (bs.rev) return bin_inst(bs.op, bs.b_reg, src_reg, dst_reg);
    return bin_inst(bs.op, src_reg, bs.b_reg, dst_reg);
}

// Check X = u op y where u in set_u, y in vals_y (with prefetched probes!)
struct SetPairHit {
    bool found = false;
    uint64_t u = 0;
    std::size_t y_idx = 0;
    char op = '+';
    bool rev = false;  // false: u op y == X, true: y op u == X
};

inline SetPairHit find_u_op_list(
    const FlatU64Set& set_u,
    const std::vector<uint64_t>& vals_y,
    uint64_t X,
    uint64_t limit,
    bool check_muldiv = true) noexcept {
    SetPairHit hit;
    const std::size_t ny = vals_y.size();
    const uint64_t* yp = vals_y.data();
    constexpr std::size_t PF = 16;

    for (std::size_t i = 0; i < ny; ++i) {
        if (i + PF < ny) {
            uint64_t y2 = yp[i + PF];
            if (X > y2) set_u.prefetch(X - y2);
            else if (y2 > X) set_u.prefetch(y2 - X);
            if (static_cast<u128>(X) + y2 <= limit) set_u.prefetch(X + y2);
        }
        const uint64_t y = yp[i];
        // X = u + y
        if (X > y && set_u.contains(X - y)) {
            return {true, X - y, i, '+', false};
        }
        // X = u - y
        if (static_cast<u128>(X) + y <= limit && set_u.contains(X + y)) {
            return {true, X + y, i, '-', false};
        }
        // X = y - u
        if (y > X && set_u.contains(y - X)) {
            return {true, y - X, i, '-', true};
        }
        if (check_muldiv) {
            if (y > 1 && X % y == 0 && set_u.contains(X / y)) {
                return {true, X / y, i, '*', false};
            }
            if (y > 1 && static_cast<u128>(X) * y <= limit && set_u.contains(X * y)) {
                return {true, X * y, i, '/', false};
            }
            if (X > 1 && y >= X && y % X == 0 && set_u.contains(y / X)) {
                return {true, y / X, i, '/', true};
            }
        }
    }
    return hit;
}

// Fast Lemire-filtered search for X = u * b +- w (u in D3, b in B, w in D2).
struct MulBankW {
    bool found = false;
    uint64_t u = 0;
    int b_reg = 0;
    std::size_t w_idx = 0;
    int sign_mode = 0;  // 0: u*b + w, 1: u*b - w, 2: w - u*b
};

inline MulBankW find_d3_mul_bank_addsub_d2(
    const D3Table& tbl,
    const std::vector<FastDiv>& bank_fdivs,
    uint64_t X,
    uint64_t limit) noexcept {
    MulBankW res;
    const auto& wvals = tbl.d2_vals;
    const std::size_t nw = wvals.size();
    const uint64_t* wp = wvals.data();
    const int K = static_cast<int>(tbl.bank.size());

    // Sort bank indices descending by value so large b (tiny 1/b pass rate) run first!
    std::array<int, 64> order{};
    for (int i = 0; i < K; ++i) order[static_cast<std::size_t>(i)] = i;
    std::sort(order.begin(), order.begin() + K, [&](int a, int b) {
        return tbl.bank[static_cast<std::size_t>(a)] > tbl.bank[static_cast<std::size_t>(b)];
    });

    for (int oi = 0; oi < K; ++oi) {
        const int bi = order[static_cast<std::size_t>(oi)];
        const uint64_t b = tbl.bank[static_cast<std::size_t>(bi)];
        if (b < 2) continue;
        const FastDiv& fd = bank_fdivs[static_cast<std::size_t>(bi)];
        const uint64_t max_u = limit / b;

        for (std::size_t wi = 0; wi < nw; ++wi) {
            const uint64_t w = wp[wi];
            uint64_t q = 0;
            // 1) X = u*b + w -> u*b = X - w (always <= limit!)
            if (X > w && fd.divisible(X - w, q) && q <= max_u && tbl.d3_set.contains(q)) {
                return {true, q, bi, wi, 0};
            }
            // 2) X = u*b - w -> u*b = X + w <= limit
            if (static_cast<u128>(X) + w <= limit && fd.divisible(X + w, q) && q <= max_u && tbl.d3_set.contains(q)) {
                return {true, q, bi, wi, 1};
            }
            // 3) X = w - u*b -> u*b = w - X (always <= limit!)
            if (w > X && fd.divisible(w - X, q) && q <= max_u && tbl.d3_set.contains(q)) {
                return {true, q, bi, wi, 2};
            }
        }
    }
    return res;
}

// Fast Q/R & L3-filtered helpers for HalfScale D3-MITM!
// Every helper checks ceiling safety: 1 <= intermediate <= limit.

// Generic exact Q/R + small-window search:
//   X = a * m + r  (sign_mode=0)
//   X = a * m - r  (sign_mode=1, requires a*m <= limit)
//   X = r - a * m  (sign_mode=2)
// where m is enumerated from `m_vals`, a is checked in `set_a` (with sorted `a_vals` optional),
// and r is checked in `set_r` (with max `r_max`).
// To minimize DRAM misses, ALWAYS checks the smaller/L3-resident set FIRST!
struct MulQRHit {
    bool found = false;
    uint64_t a = 0;
    std::size_t m_idx = 0;
    uint64_t r = 0;
    int sign_mode = 0;  // 0: a*m + r, 1: a*m - r, 2: r - a*m
};

// Check X = a * m +- r by iterating m in m_vals, scanning a in [lo, hi] around X/m
// using sorted `a_vals`, and checking `r` in `set_r` (small L1/L3 set!).
inline MulQRHit scan_a_by_m_filter_r(
    const std::vector<uint64_t>& a_vals,
    const std::vector<uint64_t>& m_vals,
    const FlatU64Set& set_r,
    uint64_t r_max,
    uint64_t X,
    uint64_t limit,
    std::size_t max_probes) noexcept {
    MulQRHit hit;
    if (a_vals.empty() || m_vals.empty() || r_max == 0) return hit;
    const uint64_t max_a = a_vals.back();
    const uint64_t* ap = a_vals.data();
    std::size_t probes = 0;

    // Iterate m_vals from largest to smallest (larger m -> tiny a window -> fastest!)
    for (std::size_t mi = m_vals.size(); mi-- > 0 && probes < max_probes;) {
        const uint64_t m = m_vals[mi];
        if (m < 2) continue;
        // 1) X = a * m + r  (1 <= r <= min(X - 1, r_max))
        if (X > 1) {
            uint64_t rcap = std::min(X - 1, r_max);
            uint64_t a_lo = static_cast<uint64_t>((static_cast<u128>(X - rcap) + m - 1) / m);
            uint64_t a_hi = (X - 1) / m;
            if (a_lo <= a_hi && a_lo <= max_a) {
                auto it_lo = std::lower_bound(a_vals.begin(), a_vals.end(), a_lo);
                auto it_hi = std::upper_bound(it_lo, a_vals.end(), a_hi);
                std::size_t lo = static_cast<std::size_t>(it_lo - a_vals.begin());
                std::size_t hi = static_cast<std::size_t>(it_hi - a_vals.begin());
                std::size_t cnt = std::min(hi - lo, std::min<std::size_t>(max_probes - probes, 8192ULL));
                for (std::size_t s = 0; s < cnt; ++s) {
                    uint64_t a = ap[hi - 1 - s];
                    uint64_t r = X - a * m;
                    if (set_r.contains(r)) {
                        return {true, a, mi, r, 0};
                    }
                }
                probes += cnt;
                if (probes >= max_probes) break;
            }
        }
        // 2) X = a * m - r  (1 <= r <= min(r_max, limit - X))
        if (limit > X && probes < max_probes) {
            uint64_t rcap = std::min(r_max, limit - X);
            uint64_t a_lo = static_cast<uint64_t>((static_cast<u128>(X) + 1 + m - 1) / m);
            uint64_t a_hi = static_cast<uint64_t>((static_cast<u128>(X) + rcap) / m);
            if (a_lo <= a_hi && a_lo <= max_a) {
                auto it_lo = std::lower_bound(a_vals.begin(), a_vals.end(), a_lo);
                auto it_hi = std::upper_bound(it_lo, a_vals.end(), a_hi);
                std::size_t lo = static_cast<std::size_t>(it_lo - a_vals.begin());
                std::size_t hi = static_cast<std::size_t>(it_hi - a_vals.begin());
                std::size_t cnt = std::min(hi - lo, std::min<std::size_t>(max_probes - probes, 8192ULL));
                for (std::size_t s = 0; s < cnt; ++s) {
                    uint64_t a = ap[lo + s];
                    uint64_t r = a * m - X;
                    if (set_r.contains(r)) {
                        return {true, a, mi, r, 1};
                    }
                }
                probes += cnt;
            }
        }
    }
    return hit;
}

// Fast quotient-remainder check for X = a * m +- r where `set_r` is L1/L3-resident (B, D1, or D2)
// and `set_a` is huge DRAM (`d3_set`), iterating m in `m_vals` (e.g. D2 or D1)!
// Checks `set_r.contains(r)` FIRST in L1/L3 cache so >99.5% of non-hits NEVER touch DRAM!
inline MulQRHit qr_filter_r_then_a(
    const FlatU64Set& set_a,
    uint64_t a_max,
    const std::vector<uint64_t>& m_vals,
    const FlatU64Set& set_r,
    uint64_t r_max,
    uint64_t X,
    uint64_t limit,
    int max_k_steps = 4,
    bool m_sorted = true) noexcept {
    MulQRHit hit;
    if (m_vals.empty() || a_max == 0 || r_max == 0) return hit;

    // Only m such that X / m <= a_max + 2 (i.e. m >= X / (a_max + 2)) can hit!
    uint64_t m_min = std::max<uint64_t>(2ULL, X / (a_max + 2));
    std::size_t start_idx = 0;
    if (m_sorted) {
        auto it_start = std::lower_bound(m_vals.begin(), m_vals.end(), m_min);
        start_idx = static_cast<std::size_t>(it_start - m_vals.begin());
    }
    const std::size_t nm = m_vals.size();
    const uint64_t* mp = m_vals.data();

    for (std::size_t mi = start_idx; mi < nm; ++mi) {
        const uint64_t m = mp[mi];
        if (!m_sorted && m < m_min) continue;
        if (m > X && m - X > r_max) {
            if (m_sorted) break;
            else continue;
        }
        const uint64_t q = X / m;
        const uint64_t rem = X - q * m;

        // X = (q - k) * m + (rem + k * m)
        uint64_t r = rem;
        for (int k = 0; k < max_k_steps; ++k) {
            if (q < static_cast<uint64_t>(k) + 1) break;
            uint64_t a = q - static_cast<uint64_t>(k);
            if (r >= 1 && r <= r_max && a <= a_max) {
                if (set_r.contains(r) && set_a.contains(a)) {
                    return {true, a, mi, r, 0};
                }
            }
            if (r > r_max || m > r_max - r) break;
            r += m;
        }

        // X = (q + 1 + k) * m - ((k+1)*m - rem)
        uint64_t r2 = m - rem;
        for (int k = 0; k < max_k_steps; ++k) {
            uint64_t a = q + 1 + static_cast<uint64_t>(k);
            if (a > a_max) break;
            u128 prod = static_cast<u128>(a) * m;
            if (prod > limit) break;
            if (r2 >= 1 && r2 <= r_max) {
                if (set_r.contains(r2) && set_a.contains(a)) {
                    return {true, a, mi, r2, 1};
                }
            }
            if (r2 > r_max || m > r_max - r2) break;
            r2 += m;
        }
    }
    return hit;
}

// Fast L3-driven scan for 9C: X = w1 * w2 +- v (w1, w2 in D2, v in D3)!
// Iterates w1 in D2 (where w1 <= sqrt(limit) or all D2), binary-searches w2 in D2 within v_cap,
// and probes d3_set with 16-entry software prefetching!
struct W1W2VHit {
    bool found = false;
    std::size_t w1_idx = 0;
    std::size_t w2_idx = 0;
    uint64_t v = 0;
    int sign_mode = 0;  // 0: w1*w2 + v, 1: w1*w2 - v
};

inline W1W2VHit find_w1_w2_addsub_d3(
    const D3Table& tbl,
    uint64_t X,
    uint64_t v_cap,
    uint64_t limit,
    std::size_t max_probes) noexcept {
    W1W2VHit hit;
    const auto& wvals = tbl.d2_vals;
    const std::size_t nw = wvals.size();
    if (nw == 0 || tbl.d3_vals.empty()) return hit;
    const uint64_t max_w = wvals.back();
    const uint64_t max_d3 = std::min(v_cap, tbl.d3_vals.back());
    const uint64_t* wp = wvals.data();

    // Only w1 with w1 <= w2 (symmetry!) and w1 * max_w >= X - max_d3 can contribute.
    uint64_t w1_min = (X > max_d3 && max_w > 0) ? ((X - max_d3) / max_w) : 1ULL;
    auto it_start = std::lower_bound(wvals.begin(), wvals.end(), std::max<uint64_t>(2ULL, w1_min));
    std::size_t start_i = static_cast<std::size_t>(it_start - wvals.begin());

    std::size_t probes = 0;
    constexpr int PF = 16;
    std::array<uint64_t, PF> pf_v{};
    std::array<std::size_t, PF> pf_i1{};
    std::array<std::size_t, PF> pf_i2{};
    std::array<int, PF> pf_sm{};
    int pf_cnt = 0;

    auto flush_pf = [&]() -> bool {
        for (int k = 0; k < pf_cnt; ++k) {
            if (tbl.d3_set.contains(pf_v[static_cast<std::size_t>(k)])) {
                hit = {true, pf_i1[static_cast<std::size_t>(k)], pf_i2[static_cast<std::size_t>(k)],
                       pf_v[static_cast<std::size_t>(k)], pf_sm[static_cast<std::size_t>(k)]};
                return true;
            }
        }
        pf_cnt = 0;
        return false;
    };

    auto push_probe = [&](std::size_t i1, std::size_t i2, uint64_t v, int sm) -> bool {
        tbl.d3_set.prefetch(v);
        pf_v[static_cast<std::size_t>(pf_cnt)] = v;
        pf_i1[static_cast<std::size_t>(pf_cnt)] = i1;
        pf_i2[static_cast<std::size_t>(pf_cnt)] = i2;
        pf_sm[static_cast<std::size_t>(pf_cnt)] = sm;
        ++pf_cnt;
        ++probes;
        if (pf_cnt == PF) {
            return flush_pf();
        }
        return false;
    };

    // Walk w1 downward from largest to start_i (largest w1 -> tightest w2 band -> highest density!)
    for (std::size_t i1 = nw; i1-- > start_i && probes < max_probes;) {
        const uint64_t w1 = wp[i1];
        if (w1 < 2) break;
        // Enforce w2 <= w1 (so each unordered pair checked once, and w2 <= w1 means i2 <= i1)
        // Wait: if w1 * w1 < X - max_d3, no w2 <= w1 can reach X - max_d3!
        if (static_cast<u128>(w1) * w1 + max_d3 < X) break;

        // 1) X = w1 * w2 + v  (1 <= v <= min(X - 1, max_d3))
        if (X > 1) {
            uint64_t vmax = std::min(X - 1, max_d3);
            uint64_t w2_lo = static_cast<uint64_t>((static_cast<u128>(X - vmax) + w1 - 1) / w1);
            uint64_t w2_hi = std::min(w1, (X - 1) / w1);
            if (w2_lo <= w2_hi) {
                auto it_lo = std::lower_bound(wvals.begin(), wvals.begin() + static_cast<std::ptrdiff_t>(i1 + 1), w2_lo);
                auto it_hi = std::upper_bound(it_lo, wvals.begin() + static_cast<std::ptrdiff_t>(i1 + 1), w2_hi);
                std::size_t lo = static_cast<std::size_t>(it_lo - wvals.begin());
                std::size_t hi = static_cast<std::size_t>(it_hi - wvals.begin());
                for (std::size_t i2 = hi; i2-- > lo && probes < max_probes;) {
                    uint64_t v = X - w1 * wp[i2];
                    if (push_probe(i1, i2, v, 0)) return hit;
                }
            }
        }
        // 2) X = w1 * w2 - v  (1 <= v <= min(max_d3, limit - X))
        if (limit > X && probes < max_probes) {
            uint64_t vmax = std::min(max_d3, limit - X);
            uint64_t w2_lo = static_cast<uint64_t>((static_cast<u128>(X) + 1 + w1 - 1) / w1);
            uint64_t w2_hi = std::min(w1, static_cast<uint64_t>((static_cast<u128>(X) + vmax) / w1));
            if (w2_lo <= w2_hi) {
                auto it_lo = std::lower_bound(wvals.begin(), wvals.begin() + static_cast<std::ptrdiff_t>(i1 + 1), w2_lo);
                auto it_hi = std::upper_bound(it_lo, wvals.begin() + static_cast<std::ptrdiff_t>(i1 + 1), w2_hi);
                std::size_t lo = static_cast<std::size_t>(it_lo - wvals.begin());
                std::size_t hi = static_cast<std::size_t>(it_hi - wvals.begin());
                for (std::size_t i2 = lo; i2 < hi && probes < max_probes; ++i2) {
                    uint64_t v = w1 * wp[i2] - X;
                    if (push_probe(i1, i2, v, 1)) return hit;
                }
            }
        }
    }
    flush_pf();
    return hit;
}
}  // namespace detail_mitm

// Ceiling-safe 1-scratch-reg binary/Horner fallback that ALWAYS succeeds given `1` in bank (or reg0/reg0).
inline void emit_guaranteed_fallback_1scratch(
    const D3Table& tbl,
    uint64_t X,
    int dst_reg,
    std::vector<santa2026::Instruction>& out) {
    // Find register holding 1 (our bank builder always puts 1 in bank!)
    int reg_one = tbl.find_bank(1);
    if (reg_one < 0) {
        // Fallback if 1 wasn't in bank: compute X via binary using reg 0 / reg 0? Only if dst_reg != 0.
        // Wait: bank[0] / bank[0] = 1, can't overwrite bank! If X is divisible by bank[0] etc.
        // In practice our bank ALWAYS has 1 in bank.
        reg_one = 0;
    }
    if (X == 1) {
        // Should have been caught by Cost 0, but just in case:
        out.push_back(santa2026::Instruction{'/', 0, 0, dst_reg});
        return;
    }

    // Find highest bank value <= X to jump-start Horner (or start from MSB of X)
    // Standard MSB-first binary construction of X:
    // Start with the top bit prefix that matches a bank element? Even simpler:
    // Find largest k such that (X >> k) is in bank (or 1), then shift-and-add!
    int best_shift = bit_len(X) - 1;
    int start_reg = reg_one;
    for (int sh = 0; sh < bit_len(X); ++sh) {
        uint64_t pref = X >> sh;
        int br = tbl.find_bank(pref);
        if (br >= 0) {
            best_shift = sh;
            start_reg = br;
            break;
        }
    }

    if (best_shift == 0) {
        // X itself is in bank! Copy via X - 1 + 1 or handled before calling this.
        // We can emit dst_reg = start_reg + 0? No 0! Use (start_reg + reg_one) - reg_one if <= limit,
        // else (start_reg - reg_one) + reg_one.
        if (X < tbl.value_limit) {
            out.push_back(santa2026::Instruction{'+', start_reg, reg_one, dst_reg});
            out.push_back(santa2026::Instruction{'-', dst_reg, reg_one, dst_reg});
        } else {
            out.push_back(santa2026::Instruction{'-', start_reg, reg_one, dst_reg});
            out.push_back(santa2026::Instruction{'+', dst_reg, reg_one, dst_reg});
        }
        return;
    }

    // First step writes into dst_reg from start_reg
    int cur = start_reg;
    for (int sh = best_shift - 1; sh >= 0; --sh) {
        out.push_back(santa2026::Instruction{'+', cur, cur, dst_reg});
        cur = dst_reg;
        if ((X >> sh) & 1ULL) {
            out.push_back(santa2026::Instruction{'+', dst_reg, reg_one, dst_reg});
        }
    }
}

// Fast exact solver for a single target T (or residual) up to cost `max_cost`,
// optionally also considering delta from T_prev (stored in r_prev).
// Writes final result into `r_prev` (so sequential targets chain cleanly!).
// Uses scratch regs `{r_prev, r0}` (and optional `r1 >= 0` when K <= regs - 3).
struct SolverEngine {
    const D3Table& tbl;
    std::vector<FastDiv> bank_fdivs;
    uint64_t v_p98 = 0;

    explicit SolverEngine(const D3Table& table) : tbl(table) {
        bank_fdivs.reserve(tbl.bank.size());
        for (uint64_t b : tbl.bank) {
            bank_fdivs.push_back(FastDiv::make(b));
        }
        if (!tbl.d3_vals.empty()) {
            std::size_t idx = (tbl.d3_vals.size() * 98) / 100;
            if (idx >= tbl.d3_vals.size()) idx = tbl.d3_vals.size() - 1;
            v_p98 = tbl.d3_vals[idx];
        }
    }

    // Emit a 1-scratch-reg value X into `dst` (never touching any other scratch reg!) at cost <= max_cost.
    // If cost == 0 (in bank), writes nothing to `ops` and sets `out_reg = bank_reg`.
    // Otherwise writes `cost` instructions ending in `dst` and sets `out_reg = dst`.
    // Returns cost (0..4) or -1 if not found.
    int find_1reg(
        uint64_t X,
        int max_cost,
        int dst,
        int& out_reg,
        std::vector<santa2026::Instruction>& ops) const {
        if (max_cost < 0 || X < 1 || X > tbl.value_limit) return -1;
        int br = tbl.find_bank(X);
        if (br >= 0) {
            out_reg = br;
            return 0;
        }
        if (max_cost == 0) return -1;
        Recipe64 r;
        if (tbl.find_d1(X, r)) {
            emit_recipe(r, dst, ops);
            out_reg = dst;
            return 1;
        }
        if (max_cost == 1) return -1;
        if (tbl.find_d2(X, r)) {
            emit_recipe(r, dst, ops);
            out_reg = dst;
            return 2;
        }
        if (max_cost == 2) return -1;
        if (tbl.find_d3(X, r)) {
            emit_recipe(r, dst, ops);
            out_reg = dst;
            return 3;
        }
        if (max_cost == 3) return -1;
        // Cost 4 (1-scratch-reg): u op b (u in D3, b in B)
        auto b1 = detail_mitm::find_back1_bank(tbl, tbl.d3_set, X, tbl.value_limit);
        if (b1.found && tbl.find_d3(b1.u, r)) {
            emit_recipe(r, dst, ops);
            ops.push_back(detail_mitm::emit_back1_op(b1, dst, dst));
            out_reg = dst;
            return 4;
        }
        return -1;
    }

    // Fast O(1) cost lookup for values in B / D1 / D2 / D3 (returns 0..3, or 4 if >=4).
    inline int quick_cost_03(uint64_t X) const noexcept {
        if (tbl.bank_set.contains(X)) return 0;
        if (tbl.d1_set.contains(X)) return 1;
        if (tbl.d2_set.contains(X)) return 2;
        if (tbl.d3_set.contains(X)) return 3;
        return 4;
    }

    // Ultra-fast 2-scratch-reg helper for factorization sub-targets (cost 0..5):
    //   0..3: B / D1 / D2 / D3 (O(1)) + 3-D1D1 (L1)
    //   4:    4A (u3 op b, ~130 DRAM probes) + 4B (w op d1, ~2.5k L3 probes)
    //   5:    5B ONLY (u3 op d1, ~2.5k prefetched DRAM probes -- 30x faster than 5A!)
    // Leaves result in `out_reg` (bank_reg if cost 0, else s0). Never calls factor recursively!
    // Check EXACT cost `exact_cost` (3, 4, or 5) without redundantly re-checking lower costs!
    int find_2reg_sub(
        uint64_t X,
        int exact_cost,
        int s0,
        int s1,
        int& out_reg,
        const SolveConfig& cfg,
        std::vector<santa2026::Instruction>& ops) const {
        if (exact_cost < 0 || X < 1 || X > tbl.value_limit) return -1;
        if (exact_cost <= 2) return find_1reg(X, exact_cost, s0, out_reg, ops);
        if (exact_cost == 3) {
            int c03 = quick_cost_03(X);
            if (c03 <= 3) return find_1reg(X, c03, s0, out_reg, ops);
            TargetSolution sub;
            if (solve_direct_core_at_cost(X, 3, s0, s1, cfg, sub)) {
                ops.insert(ops.end(), sub.ops.begin(), sub.ops.end());
                out_reg = s0;
                return 3;
            }
            return -1;
        }
        if (exact_cost == 4) {
            TargetSolution sub;
            if (solve_direct_core_at_cost(X, 4, s0, s1, cfg, sub)) {
                ops.insert(ops.end(), sub.ops.begin(), sub.ops.end());
                out_reg = s0;
                return 4;
            }
            return -1;
        }
        if (exact_cost == 5) {
            Recipe64 rA;
            auto h = detail_mitm::find_u_op_list(tbl.d3_set, tbl.d1_vals, X, tbl.value_limit, true);
            if (h.found && tbl.find_d3(h.u, rA)) {
                emit_recipe(rA, s0, ops);
                emit_recipe(tbl.d1_recs[h.y_idx], s1, ops);
                ops.push_back(h.rev ? detail_mitm::bin_inst(h.op, s1, s0, s0)
                                    : detail_mitm::bin_inst(h.op, s0, s1, s0));
                out_reg = s0;
                return 5;
            }
        }
        return -1;
    }

    // Precomputed factorization data for one target X: exact X and shifted X +- b_i.
    struct ShiftedDivs {
        uint64_t N = 0;
        int b_reg = -1;       // -1 for exact N == X
        char shift_op = 0;    // '+' means X = N + b, '-' means X = N - b
        std::vector<uint64_t> divs;  // divisors A <= sqrt(N), descending (most balanced first)
    };

    struct TargetFactorCache {
        uint64_t X = 0;
        bool exact_ready = false;
        bool shifts_ready = false;
        ShiftedDivs exact;
        std::vector<ShiftedDivs> shifts;
    };

    void ensure_exact_factors(uint64_t X, TargetFactorCache& fc) const {
        if (fc.exact_ready && fc.X == X) return;
        fc.X = X;
        fc.exact_ready = true;
        fc.shifts_ready = false;
        fc.shifts.clear();
        fc.exact.N = X;
        fc.exact.b_reg = -1;
        fc.exact.shift_op = 0;
        fc.exact.divs = balanced_divisors(X, 96);
    }

    void ensure_shifted_factors(uint64_t X, TargetFactorCache& fc) const {
        ensure_exact_factors(X, fc);
        if (fc.shifts_ready) return;
        fc.shifts_ready = true;
        const int K = static_cast<int>(tbl.bank.size());
        const uint64_t limit = tbl.value_limit;
        fc.shifts.reserve(static_cast<std::size_t>(K) * 2);
        for (int bi = 0; bi < K; ++bi) {
            const uint64_t b = tbl.bank[static_cast<std::size_t>(bi)];
            if (X > b + 3) {
                auto d = balanced_divisors(X - b, 64);
                if (!d.empty()) {
                    fc.shifts.push_back({X - b, bi, '+', std::move(d)});
                }
            }
            if (static_cast<u128>(X) + b <= limit) {
                auto d = balanced_divisors(X + b, 64);
                if (!d.empty()) {
                    fc.shifts.push_back({X + b, bi, '-', std::move(d)});
                }
            }
        }
    }

    // Try solving N = A * B (with optional post-op +- b_reg) at exact `target_cost` into s0 using {s0, s1}.
    bool try_factor_entry_at_cost(
        const ShiftedDivs& entry,
        int target_cost,
        int s0,
        int s1,
        const SolveConfig& cfg,
        TargetSolution& sol) const {
        const int overhead = (entry.b_reg >= 0) ? 2 : 1;  // '*' (+ optional '+'/'-')
        const int budget = target_cost - overhead;
        if (budget < 1 || entry.divs.empty()) return false;

        // Pass 1: ultra-fast O(1) check where BOTH A and B are in B/D1/D2/D3 (cost <= 3 each)
        if (budget <= 6) {
            for (uint64_t A : entry.divs) {
                uint64_t B = entry.N / A;
                int cA = quick_cost_03(A);
                if (cA > 3 || cA > budget) continue;
                int cB = quick_cost_03(B);
                if (cB <= 3 && cA + cB == budget) {
                    std::vector<santa2026::Instruction> ops;
                    int rA_out = s0, rB_out = s1;
                    if (find_1reg(A, cA, s0, rA_out, ops) == cA &&
                        find_1reg(B, cB, s1, rB_out, ops) == cB) {
                        ops.push_back(detail_mitm::bin_inst('*', rA_out, rB_out, s0));
                        if (entry.b_reg >= 0) {
                            ops.push_back(detail_mitm::bin_inst(entry.shift_op, s0, entry.b_reg, s0));
                        }
                        sol.cost = target_cost;
                        sol.used_delta = false;
                        sol.mode = (entry.b_reg >= 0) ? "Fact-sh" : "Fact-ex";
                        sol.ops = std::move(ops);
                        return true;
                    }
                }
            }
        }

        // Pass 2: One factor in B/D1/D2/D3 (1-scratch into s1) and the other in 3..5 ops (2-scratch into s0)!
        if (budget >= 3 && budget <= 8) {
            const uint64_t max_sub = tbl.d3_vals.empty() ? tbl.value_limit
                                                         : std::min<u128>(tbl.value_limit, static_cast<u128>(tbl.d3_vals.back()) * std::max<uint64_t>(2ULL, tbl.bank_max));
            int checked = 0;
            for (uint64_t A : entry.divs) {
                uint64_t B = entry.N / A;
                int cA = quick_cost_03(A);
                int cB = quick_cost_03(B);
                // Case 2a: A is 0..3 (goes into s1), B needs rem = budget - cA (goes into s0 FIRST using {s0, s1}!)
                if (cA <= 3 && cB >= 4) {
                    int rem = budget - cA;
                    if (rem >= 3 && rem <= 5 && B <= max_sub && checked < 64) {
                        ++checked;
                        std::vector<santa2026::Instruction> ops;
                        int rB_out = s0, rA_out = s1;
                        if (find_2reg_sub(B, rem, s0, s1, rB_out, cfg, ops) == rem &&
                            find_1reg(A, cA, s1, rA_out, ops) == cA) {
                            ops.push_back(detail_mitm::bin_inst('*', rB_out, rA_out, s0));
                            if (entry.b_reg >= 0) {
                                ops.push_back(detail_mitm::bin_inst(entry.shift_op, s0, entry.b_reg, s0));
                            }
                            sol.cost = target_cost;
                            sol.used_delta = false;
                            sol.mode = (entry.b_reg >= 0) ? "Fact-sh4" : "Fact-ex4";
                            sol.ops = std::move(ops);
                            return true;
                        }
                    }
                }
                // Case 2b: B is 0..3 (goes into s1), A needs rem = budget - cB (goes into s0 FIRST!)
                if (cB <= 3 && cA >= 4) {
                    int rem = budget - cB;
                    if (rem >= 3 && rem <= 5 && A <= max_sub && checked < 64) {
                        ++checked;
                        std::vector<santa2026::Instruction> ops;
                        int rA_out = s0, rB_out = s1;
                        if (find_2reg_sub(A, rem, s0, s1, rA_out, cfg, ops) == rem &&
                            find_1reg(B, cB, s1, rB_out, ops) == cB) {
                            ops.push_back(detail_mitm::bin_inst('*', rA_out, rB_out, s0));
                            if (entry.b_reg >= 0) {
                                ops.push_back(detail_mitm::bin_inst(entry.shift_op, s0, entry.b_reg, s0));
                            }
                            sol.cost = target_cost;
                            sol.used_delta = false;
                            sol.mode = (entry.b_reg >= 0) ? "Fact-sh4" : "Fact-ex4";
                            sol.ops = std::move(ops);
                            return true;
                        }
                    }
                }
            }
        }

        // Pass 2.5 (budget == 7, i.e. cost 8 exact or cost 9 shifted!):
        //   (3-D1D1) * (4A 1-scratch) -- adds ~10M virtual 3-op values at B/2 for 0 bytes RAM!
        if (budget == 7 && !tbl.d1_vals.empty() && !tbl.d3_vals.empty()) {
            const uint64_t d1_max = tbl.d1_vals.back();
            const uint64_t max_3d1d1 = static_cast<uint64_t>(std::min<u128>(
                tbl.value_limit, static_cast<u128>(d1_max) * d1_max));
            const uint64_t max_4a = static_cast<uint64_t>(std::min<u128>(
                tbl.value_limit, static_cast<u128>(tbl.d3_vals.back()) * std::max<uint64_t>(2ULL, tbl.bank_max)));
            int checked = 0;
            for (uint64_t A : entry.divs) {
                if (checked >= 12) break;
                uint64_t B = entry.N / A;
                if (quick_cost_03(A) <= 3 || quick_cost_03(B) <= 3) continue;
                ++checked;
                // Try A as 4A (1-scratch, fast ~130 probes) first; only if A hits 4A, test B as 3-D1D1!
                if (A <= max_4a && B <= max_3d1d1) {
                    std::vector<santa2026::Instruction> opsA;
                    int rA_out = s1;
                    if (find_1reg(A, 4, s1, rA_out, opsA) == 4) {
                        TargetSolution subB;
                        if (solve_direct_core_at_cost(B, 3, s0, s1, cfg, subB)) {
                            std::vector<santa2026::Instruction> ops = std::move(subB.ops);
                            ops.insert(ops.end(), opsA.begin(), opsA.end());
                            ops.push_back(detail_mitm::bin_inst('*', s0, rA_out, s0));
                            if (entry.b_reg >= 0) {
                                ops.push_back(detail_mitm::bin_inst(entry.shift_op, s0, entry.b_reg, s0));
                            }
                            sol.cost = target_cost;
                            sol.used_delta = false;
                            sol.mode = (entry.b_reg >= 0) ? "Fact-sh34" : "Fact-ex34";
                            sol.ops = std::move(ops);
                            return true;
                        }
                    }
                }
                if (B <= max_4a && A <= max_3d1d1) {
                    std::vector<santa2026::Instruction> opsB;
                    int rB_out = s1;
                    if (find_1reg(B, 4, s1, rB_out, opsB) == 4) {
                        TargetSolution subA;
                        if (solve_direct_core_at_cost(A, 3, s0, s1, cfg, subA)) {
                            std::vector<santa2026::Instruction> ops = std::move(subA.ops);
                            ops.insert(ops.end(), opsB.begin(), opsB.end());
                            ops.push_back(detail_mitm::bin_inst('*', s0, rB_out, s0));
                            if (entry.b_reg >= 0) {
                                ops.push_back(detail_mitm::bin_inst(entry.shift_op, s0, entry.b_reg, s0));
                            }
                            sol.cost = target_cost;
                            sol.used_delta = false;
                            sol.mode = (entry.b_reg >= 0) ? "Fact-sh34" : "Fact-ex34";
                            sol.ops = std::move(ops);
                            return true;
                        }
                    }
                }
            }
        }

        // Pass 3 (budget == 8, e.g. cost 9 exact or cost 10 shifted): 4A (1-scratch) * 4A/4B (2-scratch)!
        if (budget == 8) {
            const uint64_t max_4a = tbl.d3_vals.empty() ? tbl.value_limit
                                                        : std::min<u128>(tbl.value_limit, static_cast<u128>(tbl.d3_vals.back()) * std::max<uint64_t>(2ULL, tbl.bank_max));
            int checked = 0;
            for (uint64_t A : entry.divs) {
                if (checked >= 16) break;
                uint64_t B = entry.N / A;
                if (A > max_4a || B > max_4a) continue;
                int cA = quick_cost_03(A);
                int cB = quick_cost_03(B);
                if (cA <= 3 || cB <= 3) continue;
                ++checked;
                // Test if A is 4A (1-scratch, fast ~130 probes); if so, test B at cost 4 (4A/4B)!
                std::vector<santa2026::Instruction> opsA, opsB;
                int rA_out = s1, rB_out = s0;
                if (find_1reg(A, 4, s1, rA_out, opsA) == 4) {
                    if (find_2reg_sub(B, 4, s0, s1, rB_out, cfg, opsB) == 4) {
                        std::vector<santa2026::Instruction> ops = std::move(opsB);
                        ops.insert(ops.end(), opsA.begin(), opsA.end());
                        ops.push_back(detail_mitm::bin_inst('*', rB_out, rA_out, s0));
                        if (entry.b_reg >= 0) {
                            ops.push_back(detail_mitm::bin_inst(entry.shift_op, s0, entry.b_reg, s0));
                        }
                        sol.cost = target_cost;
                        sol.used_delta = false;
                        sol.mode = (entry.b_reg >= 0) ? "Fact-sh44" : "Fact-ex44";
                        sol.ops = std::move(ops);
                        return true;
                    }
                }
                opsA.clear();
                opsB.clear();
                if (find_1reg(B, 4, s1, rA_out, opsA) == 4) {
                    if (find_2reg_sub(A, 4, s0, s1, rB_out, cfg, opsB) == 4) {
                        std::vector<santa2026::Instruction> ops = std::move(opsB);
                        ops.insert(ops.end(), opsA.begin(), opsA.end());
                        ops.push_back(detail_mitm::bin_inst('*', rB_out, rA_out, s0));
                        if (entry.b_reg >= 0) {
                            ops.push_back(detail_mitm::bin_inst(entry.shift_op, s0, entry.b_reg, s0));
                        }
                        sol.cost = target_cost;
                        sol.used_delta = false;
                        sol.mode = (entry.b_reg >= 0) ? "Fact-sh44" : "Fact-ex44";
                        sol.ops = std::move(ops);
                        return true;
                    }
                }
            }
        }

        // Pass 4 (3-factor exact/shifted: N = A * B * C with A, B, C in B/D1/D2/D3, cost = cA+cB+cC+2 (+1 if shift))
        const int budget3 = budget - 1;
        if (budget3 >= 3 && budget3 <= 7 && entry.divs.size() >= 2) {
            // Collect divisors A that are in B/D1/D2 (cost <= 2)
            std::array<std::pair<uint64_t, int>, 48> small_a{};
            int na = 0;
            for (uint64_t d : entry.divs) {
                int cd = quick_cost_03(d);
                if (cd <= 2 && na < 48) small_a[static_cast<std::size_t>(na++)] = {d, cd};
            }
            for (int ia = 0; ia < na; ++ia) {
                uint64_t A = small_a[static_cast<std::size_t>(ia)].first;
                int cA = small_a[static_cast<std::size_t>(ia)].second;
                uint64_t remN = entry.N / A;
                for (int ib = ia; ib < na; ++ib) {
                    uint64_t B = small_a[static_cast<std::size_t>(ib)].first;
                    if (remN % B != 0) continue;
                    int cB = small_a[static_cast<std::size_t>(ib)].second;
                    uint64_t C = remN / B;
                    if (C < 2) continue;
                    int cC = quick_cost_03(C);
                    if (cC <= 3 && cA + cB + cC == budget3) {
                        std::vector<santa2026::Instruction> ops;
                        int rA_o = s0, rB_o = s1, rC_o = s1;
                        if (find_1reg(A, cA, s0, rA_o, ops) == cA &&
                            find_1reg(B, cB, s1, rB_o, ops) == cB) {
                            ops.push_back(detail_mitm::bin_inst('*', rA_o, rB_o, s0));
                            if (find_1reg(C, cC, s1, rC_o, ops) == cC) {
                                ops.push_back(detail_mitm::bin_inst('*', s0, rC_o, s0));
                                if (entry.b_reg >= 0) {
                                    ops.push_back(detail_mitm::bin_inst(entry.shift_op, s0, entry.b_reg, s0));
                                }
                                sol.cost = target_cost;
                                sol.used_delta = false;
                                sol.mode = (entry.b_reg >= 0) ? "Fact3-sh" : "Fact3-ex";
                                sol.ops = std::move(ops);
                                return true;
                            }
                        }
                    }
                }
            }
        }

        return false;
    }

    // Fast Q/R + 4-op quotient check:
    //   cost 8: X = q(4-op) * b +- w(D2)   (check r in D2 FIRST -> L3-resident, < 0.2ms!)
    //   cost 9: X = q(4-op) * b +- v3(D3)  (check r in D3 FIRST -> < 0.5ms!)
    //   cost 10: X = q(5-op) * b +- v3(D3)
    bool solve_qb_deep_at_cost(
        uint64_t X,
        int target_cost,
        int s0,
        int s1,
        const SolveConfig& cfg,
        TargetSolution& sol) const {
        if (target_cost < 8 || target_cost > 10) return false;
        const int r_cost = (target_cost == 8) ? 2 : 3;
        const int q_cost = (target_cost == 10) ? 5 : 4;
        const auto& set_r = (r_cost == 2) ? tbl.d2_set : tbl.d3_set;
        const uint64_t r_max = (r_cost == 2)
                                   ? (tbl.d2_vals.empty() ? 0ULL : tbl.d2_vals.back())
                                   : (tbl.d3_vals.empty() ? 0ULL : tbl.d3_vals.back());
        if (r_max == 0) return false;

        const uint64_t limit = tbl.value_limit;
        const int K = static_cast<int>(tbl.bank.size());
        const int max_k = (target_cost == 8) ? 12 : 16;
        int q_checks = 0;
        const int max_q_checks = (q_cost == 4) ? 64 : 16;

        for (int bi = 0; bi < K && q_checks < max_q_checks; ++bi) {
            const uint64_t b = tbl.bank[static_cast<std::size_t>(bi)];
            if (b < 2) continue;
            const uint64_t q0 = X / b;
            const uint64_t rem = X - q0 * b;

            // X = (q0 - k) * b + (rem + k*b)
            uint64_t r = rem;
            for (int k = 0; k < max_k && q_checks < max_q_checks; ++k) {
                if (q0 < static_cast<uint64_t>(k) + 1) break;
                uint64_t q = q0 - static_cast<uint64_t>(k);
                if (r >= 1 && r <= r_max && set_r.contains(r)) {
                    ++q_checks;
                    std::vector<santa2026::Instruction> ops;
                    int rq = s0, rr = s1;
                    if (find_2reg_sub(q, q_cost, s0, s1, rq, cfg, ops) == q_cost &&
                        find_1reg(r, r_cost, s1, rr, ops) == r_cost) {
                        ops.push_back(detail_mitm::bin_inst('*', rq, bi, s0));
                        ops.push_back(detail_mitm::bin_inst('+', s0, rr, s0));
                        sol.cost = target_cost;
                        sol.used_delta = false;
                        sol.mode = (target_cost == 8) ? "8Q4" : ((target_cost == 9) ? "9Q4" : "10Q5");
                        sol.ops = std::move(ops);
                        return true;
                    }
                }
                if (r > r_max || b > r_max - r) break;
                r += b;
            }

            // X = (q0 + 1 + k) * b - ((k+1)*b - rem)
            uint64_t r2 = b - rem;
            for (int k = 0; k < max_k && q_checks < max_q_checks; ++k) {
                uint64_t q = q0 + 1 + static_cast<uint64_t>(k);
                if (static_cast<u128>(q) * b > limit) break;
                if (r2 >= 1 && r2 <= r_max && set_r.contains(r2)) {
                    ++q_checks;
                    std::vector<santa2026::Instruction> ops;
                    int rq = s0, rr = s1;
                    if (find_2reg_sub(q, q_cost, s0, s1, rq, cfg, ops) == q_cost &&
                        find_1reg(r2, r_cost, s1, rr, ops) == r_cost) {
                        ops.push_back(detail_mitm::bin_inst('*', rq, bi, s0));
                        ops.push_back(detail_mitm::bin_inst('-', s0, rr, s0));
                        sol.cost = target_cost;
                        sol.used_delta = false;
                        sol.mode = (target_cost == 8) ? "8Q4" : ((target_cost == 9) ? "9Q4" : "10Q5");
                        sol.ops = std::move(ops);
                        return true;
                    }
                }
                if (r2 > r_max || b > r_max - r2) break;
                r2 += b;
            }
        }
        return false;
    }

    // Check exact + shifted factorization at `target_cost` using cache `fc`.
    // Staged by speed across ALL entries: Pass 1 (O(1)) -> Pass 2 (rem<=4) -> Pass 2 (rem==5) -> Pass 3 (4A*4A)!
    bool try_factor_entry_stage(
        const ShiftedDivs& entry,
        int target_cost,
        int stage,  // 0: O(1) + 3-factor, 1: rem<=4, 2: rem==5, 3: 4A*4A/4B
        int s0,
        int s1,
        const SolveConfig& cfg,
        TargetSolution& sol) const {
        const int overhead = (entry.b_reg >= 0) ? 2 : 1;
        const int budget = target_cost - overhead;
        if (budget < 1 || entry.divs.empty()) return false;

        if (stage == 0) {
            // Pass 1: O(1) both in B/D1/D2/D3
            if (budget <= 6) {
                for (uint64_t A : entry.divs) {
                    uint64_t B = entry.N / A;
                    int cA = quick_cost_03(A);
                    if (cA > 3 || cA > budget) continue;
                    int cB = quick_cost_03(B);
                    if (cB <= 3 && cA + cB == budget) {
                        std::vector<santa2026::Instruction> ops;
                        int rA_out = s0, rB_out = s1;
                        if (find_1reg(A, cA, s0, rA_out, ops) == cA &&
                            find_1reg(B, cB, s1, rB_out, ops) == cB) {
                            ops.push_back(detail_mitm::bin_inst('*', rA_out, rB_out, s0));
                            if (entry.b_reg >= 0) {
                                ops.push_back(detail_mitm::bin_inst(entry.shift_op, s0, entry.b_reg, s0));
                            }
                            sol.cost = target_cost;
                            sol.used_delta = false;
                            sol.mode = (entry.b_reg >= 0) ? "Fact-sh" : "Fact-ex";
                            sol.ops = std::move(ops);
                            return true;
                        }
                    }
                }
            }
            // Pass 4: 3-factor A*B*C (O(1) hash checks)
            const int budget3 = budget - 1;
            if (budget3 >= 3 && budget3 <= 7 && entry.divs.size() >= 2) {
                std::array<std::pair<uint64_t, int>, 48> small_a{};
                int na = 0;
                for (uint64_t d : entry.divs) {
                    int cd = quick_cost_03(d);
                    if (cd <= 2 && na < 48) small_a[static_cast<std::size_t>(na++)] = {d, cd};
                }
                for (int ia = 0; ia < na; ++ia) {
                    uint64_t A = small_a[static_cast<std::size_t>(ia)].first;
                    int cA = small_a[static_cast<std::size_t>(ia)].second;
                    uint64_t remN = entry.N / A;
                    for (int ib = ia; ib < na; ++ib) {
                        uint64_t B = small_a[static_cast<std::size_t>(ib)].first;
                        if (remN % B != 0) continue;
                        int cB = small_a[static_cast<std::size_t>(ib)].second;
                        uint64_t C = remN / B;
                        if (C < 2) continue;
                        int cC = quick_cost_03(C);
                        if (cC <= 3 && cA + cB + cC == budget3) {
                            std::vector<santa2026::Instruction> ops;
                            int rA_o = s0, rB_o = s1, rC_o = s1;
                            if (find_1reg(A, cA, s0, rA_o, ops) == cA &&
                                find_1reg(B, cB, s1, rB_o, ops) == cB) {
                                ops.push_back(detail_mitm::bin_inst('*', rA_o, rB_o, s0));
                                if (find_1reg(C, cC, s1, rC_o, ops) == cC) {
                                    ops.push_back(detail_mitm::bin_inst('*', s0, rC_o, s0));
                                    if (entry.b_reg >= 0) {
                                        ops.push_back(detail_mitm::bin_inst(entry.shift_op, s0, entry.b_reg, s0));
                                    }
                                    sol.cost = target_cost;
                                    sol.used_delta = false;
                                    sol.mode = (entry.b_reg >= 0) ? "Fact3-sh" : "Fact3-ex";
                                    sol.ops = std::move(ops);
                                    return true;
                                }
                            }
                        }
                    }
                }
            }
            return false;
        }

        if (stage == 1 || stage == 2) {
            const int want_min = (stage == 1) ? 3 : 5;
            const int want_max = (stage == 1) ? 4 : 5;
            if (budget < want_min || budget > want_max + 3) return false;
            const uint64_t max_sub = tbl.d3_vals.empty() ? tbl.value_limit
                                                         : std::min<u128>(tbl.value_limit, static_cast<u128>(tbl.d3_vals.back()) * std::max<uint64_t>(2ULL, tbl.d1_vals.empty() ? tbl.bank_max : tbl.d1_vals.back()));
            const int cap = (stage == 1) ? 32 : 8;
            int checked = 0;
            for (uint64_t A : entry.divs) {
                if (checked >= cap) break;
                uint64_t B = entry.N / A;
                int cA = quick_cost_03(A);
                int cB = quick_cost_03(B);
                if (cA <= 3 && cB >= 4) {
                    int rem = budget - cA;
                    if (rem >= want_min && rem <= want_max && B <= max_sub) {
                        ++checked;
                        std::vector<santa2026::Instruction> ops;
                        int rB_out = s0, rA_out = s1;
                        if (find_2reg_sub(B, rem, s0, s1, rB_out, cfg, ops) == rem &&
                            find_1reg(A, cA, s1, rA_out, ops) == cA) {
                            ops.push_back(detail_mitm::bin_inst('*', rB_out, rA_out, s0));
                            if (entry.b_reg >= 0) {
                                ops.push_back(detail_mitm::bin_inst(entry.shift_op, s0, entry.b_reg, s0));
                            }
                            sol.cost = target_cost;
                            sol.used_delta = false;
                            sol.mode = (entry.b_reg >= 0) ? "Fact-sh4" : "Fact-ex4";
                            sol.ops = std::move(ops);
                            return true;
                        }
                    }
                }
                if (cB <= 3 && cA >= 4 && checked < cap) {
                    int rem = budget - cB;
                    if (rem >= want_min && rem <= want_max && A <= max_sub) {
                        ++checked;
                        std::vector<santa2026::Instruction> ops;
                        int rA_out = s0, rB_out = s1;
                        if (find_2reg_sub(A, rem, s0, s1, rA_out, cfg, ops) == rem &&
                            find_1reg(B, cB, s1, rB_out, ops) == cB) {
                            ops.push_back(detail_mitm::bin_inst('*', rA_out, rB_out, s0));
                            if (entry.b_reg >= 0) {
                                ops.push_back(detail_mitm::bin_inst(entry.shift_op, s0, entry.b_reg, s0));
                            }
                            sol.cost = target_cost;
                            sol.used_delta = false;
                            sol.mode = (entry.b_reg >= 0) ? "Fact-sh4" : "Fact-ex4";
                            sol.ops = std::move(ops);
                            return true;
                        }
                    }
                }
            }
            return false;
        }

        if (stage == 3 && budget == 8) {
            const uint64_t max_4a = tbl.d3_vals.empty() ? tbl.value_limit
                                                        : std::min<u128>(tbl.value_limit, static_cast<u128>(tbl.d3_vals.back()) * std::max<uint64_t>(2ULL, tbl.bank_max));
            int checked = 0;
            for (uint64_t A : entry.divs) {
                if (checked >= 8) break;
                uint64_t B = entry.N / A;
                if (A > max_4a || B > max_4a) continue;
                int cA = quick_cost_03(A);
                int cB = quick_cost_03(B);
                if (cA <= 3 || cB <= 3) continue;
                ++checked;
                std::vector<santa2026::Instruction> opsA, opsB;
                int rA_out = s1, rB_out = s0;
                if (find_1reg(A, 4, s1, rA_out, opsA) == 4) {
                    if (find_2reg_sub(B, 4, s0, s1, rB_out, cfg, opsB) == 4) {
                        std::vector<santa2026::Instruction> ops = std::move(opsB);
                        ops.insert(ops.end(), opsA.begin(), opsA.end());
                        ops.push_back(detail_mitm::bin_inst('*', rB_out, rA_out, s0));
                        if (entry.b_reg >= 0) {
                            ops.push_back(detail_mitm::bin_inst(entry.shift_op, s0, entry.b_reg, s0));
                        }
                        sol.cost = target_cost;
                        sol.used_delta = false;
                        sol.mode = (entry.b_reg >= 0) ? "Fact-sh44" : "Fact-ex44";
                        sol.ops = std::move(ops);
                        return true;
                    }
                }
                opsA.clear();
                opsB.clear();
                if (find_1reg(B, 4, s1, rA_out, opsA) == 4) {
                    if (find_2reg_sub(A, 4, s0, s1, rB_out, cfg, opsB) == 4) {
                        std::vector<santa2026::Instruction> ops = std::move(opsB);
                        ops.insert(ops.end(), opsA.begin(), opsA.end());
                        ops.push_back(detail_mitm::bin_inst('*', rB_out, rA_out, s0));
                        if (entry.b_reg >= 0) {
                            ops.push_back(detail_mitm::bin_inst(entry.shift_op, s0, entry.b_reg, s0));
                        }
                        sol.cost = target_cost;
                        sol.used_delta = false;
                        sol.mode = (entry.b_reg >= 0) ? "Fact-sh44" : "Fact-ex44";
                        sol.ops = std::move(ops);
                        return true;
                    }
                }
            }
        }
        return false;
    }

    bool solve_factor_at_cost(
        uint64_t X,
        int target_cost,
        int s0,
        int s1,
        const SolveConfig& cfg,
        TargetFactorCache& fc,
        TargetSolution& sol) const {
        if (target_cost < 5 || target_cost > 10) return false;
        ensure_exact_factors(X, fc);
        const bool use_shifts = (target_cost >= 6);
        if (use_shifts) ensure_shifted_factors(X, fc);

        // Run stages globally from cheapest to most expensive across exact + all shifts!
        for (int stage = 0; stage <= 3; ++stage) {
            if (try_factor_entry_stage(fc.exact, target_cost, stage, s0, s1, cfg, sol)) {
                return true;
            }
            if (use_shifts) {
                for (const auto& sh : fc.shifts) {
                    if (try_factor_entry_stage(sh, target_cost, stage, s0, s1, cfg, sol)) {
                        return true;
                    }
                }
            }
        }
        return false;
    }

    // Core direct solver (no factorization recursion!) at exact target_cost.
    bool solve_direct_core_at_cost(
        uint64_t X,
        int target_cost,
        int s0,
        int s1,
        const SolveConfig& cfg,
        TargetSolution& sol) const {
        const uint64_t limit = tbl.value_limit;
        Recipe64 rA, rB;

        if (target_cost == 0) {
            int br = tbl.find_bank(X);
            if (br >= 0) {
                sol.cost = 0;
                sol.used_delta = false;
                sol.mode = "B";
                sol.ops.clear();
                return true;
            }
            return false;
        }
        if (target_cost == 1) {
            if (tbl.find_d1(X, rA)) {
                sol.cost = 1;
                sol.used_delta = false;
                sol.mode = "D1";
                sol.ops.clear();
                emit_recipe(rA, s0, sol.ops);
                return true;
            }
            return false;
        }
        if (target_cost == 2) {
            if (tbl.find_d2(X, rA)) {
                sol.cost = 2;
                sol.used_delta = false;
                sol.mode = "D2";
                sol.ops.clear();
                emit_recipe(rA, s0, sol.ops);
                return true;
            }
            return false;
        }
        if (target_cost == 3) {
            if (tbl.find_d3(X, rA)) {
                sol.cost = 3;
                sol.used_delta = false;
                sol.mode = "D3";
                sol.ops.clear();
                emit_recipe(rA, s0, sol.ops);
                return true;
            }
            // Also check D1 op D1 (3 ops, 2 scratch regs)
            auto h = detail_mitm::find_u_op_list(tbl.d1_set, tbl.d1_vals, X, limit, true);
            if (h.found && tbl.find_d1(h.u, rA)) {
                sol.cost = 3;
                sol.used_delta = false;
                sol.mode = "3-D1D1";
                sol.ops.clear();
                emit_recipe(rA, s0, sol.ops);
                emit_recipe(tbl.d1_recs[h.y_idx], s1, sol.ops);
                sol.ops.push_back(h.rev ? detail_mitm::bin_inst(h.op, s1, s0, s0)
                                        : detail_mitm::bin_inst(h.op, s0, s1, s0));
                return true;
            }
            return false;
        }
        if (target_cost == 4) {
            // 4A: u op b (u in D3, b in B)
            auto b1 = detail_mitm::find_back1_bank(tbl, tbl.d3_set, X, limit);
            if (b1.found && tbl.find_d3(b1.u, rA)) {
                sol.cost = 4;
                sol.used_delta = false;
                sol.mode = "4A";
                sol.ops.clear();
                emit_recipe(rA, s0, sol.ops);
                sol.ops.push_back(detail_mitm::emit_back1_op(b1, s0, s0));
                return true;
            }
            // 4B: w op d1 (w in D2, d1 in D1)
            auto h = detail_mitm::find_u_op_list(tbl.d2_set, tbl.d1_vals, X, limit, true);
            if (h.found && tbl.find_d2(h.u, rA)) {
                sol.cost = 4;
                sol.used_delta = false;
                sol.mode = "4B";
                sol.ops.clear();
                emit_recipe(rA, s0, sol.ops);
                emit_recipe(tbl.d1_recs[h.y_idx], s1, sol.ops);
                sol.ops.push_back(h.rev ? detail_mitm::bin_inst(h.op, s1, s0, s0)
                                        : detail_mitm::bin_inst(h.op, s0, s1, s0));
                return true;
            }
            return false;
        }
        if (target_cost == 5) {
            // 5A: (u op b1) op b2  (backward 2 steps by B into D3)
            const int K = static_cast<int>(tbl.bank.size());
            for (int bi = 0; bi < K; ++bi) {
                const uint64_t b = tbl.bank[static_cast<std::size_t>(bi)];
                auto try_mid = [&](uint64_t mid, char op2, bool rev2) -> bool {
                    if (mid < 1 || mid > limit) return false;
                    auto b1 = detail_mitm::find_back1_bank(tbl, tbl.d3_set, mid, limit);
                    if (b1.found && tbl.find_d3(b1.u, rA)) {
                        sol.cost = 5;
                        sol.used_delta = false;
                        sol.mode = "5A";
                        sol.ops.clear();
                        emit_recipe(rA, s0, sol.ops);
                        sol.ops.push_back(detail_mitm::emit_back1_op(b1, s0, s0));
                        sol.ops.push_back(rev2 ? detail_mitm::bin_inst(op2, bi, s0, s0)
                                               : detail_mitm::bin_inst(op2, s0, bi, s0));
                        return true;
                    }
                    return false;
                };
                if (X > b && try_mid(X - b, '+', false)) return true;
                if (static_cast<u128>(X) + b <= limit && try_mid(X + b, '-', false)) return true;
                if (b > X && try_mid(b - X, '-', true)) return true;
                if (b > 1 && X % b == 0 && try_mid(X / b, '*', false)) return true;
                if (b > 1 && static_cast<u128>(X) * b <= limit && try_mid(X * b, '/', false)) return true;
                if (X > 1 && b >= X && b % X == 0 && try_mid(b / X, '/', true)) return true;
            }
            // 5B: u op d1 (u in D3, d1 in D1)
            {
                auto h = detail_mitm::find_u_op_list(tbl.d3_set, tbl.d1_vals, X, limit, true);
                if (h.found && tbl.find_d3(h.u, rA)) {
                    sol.cost = 5;
                    sol.used_delta = false;
                    sol.mode = "5B";
                    sol.ops.clear();
                    emit_recipe(rA, s0, sol.ops);
                    emit_recipe(tbl.d1_recs[h.y_idx], s1, sol.ops);
                    sol.ops.push_back(h.rev ? detail_mitm::bin_inst(h.op, s1, s0, s0)
                                            : detail_mitm::bin_inst(h.op, s0, s1, s0));
                    return true;
                }
            }
            // 5C: w1 op w2 (w1, w2 in D2)
            {
                auto h = detail_mitm::find_u_op_list(tbl.d2_set, tbl.d2_vals, X, limit, true);
                if (h.found && tbl.find_d2(h.u, rA)) {
                    sol.cost = 5;
                    sol.used_delta = false;
                    sol.mode = "5C";
                    sol.ops.clear();
                    emit_recipe(rA, s0, sol.ops);
                    emit_recipe(tbl.d2_recs[h.y_idx], s1, sol.ops);
                    sol.ops.push_back(h.rev ? detail_mitm::bin_inst(h.op, s1, s0, s0)
                                            : detail_mitm::bin_inst(h.op, s0, s1, s0));
                    return true;
                }
            }
            // 5E: w * d +- b (w in D2, d in D1, b in B) -- 5 ops, L3-resident!
            {
                auto h = detail_mitm::scan_a_by_m_filter_r(
                    tbl.d2_vals, tbl.d1_vals, tbl.bank_set, tbl.bank_max, X, limit, 200000ULL);
                if (h.found && tbl.find_d2(h.a, rA)) {
                    int br = tbl.find_bank(h.r);
                    if (br >= 0) {
                        sol.cost = 5;
                        sol.used_delta = false;
                        sol.mode = "5E";
                        sol.ops.clear();
                        emit_recipe(rA, s0, sol.ops);
                        emit_recipe(tbl.d1_recs[h.m_idx], s1, sol.ops);
                        sol.ops.push_back(detail_mitm::bin_inst('*', s0, s1, s0));
                        sol.ops.push_back(detail_mitm::bin_inst(h.sign_mode == 0 ? '+' : '-', s0, br, s0));
                        return true;
                    }
                }
            }
            return false;
        }
        if (target_cost == 6) {
            // 6A: u op w (u in D3, w in D2)
            {
                auto h = detail_mitm::find_u_op_list(tbl.d3_set, tbl.d2_vals, X, limit, true);
                if (h.found && tbl.find_d3(h.u, rA)) {
                    sol.cost = 6;
                    sol.used_delta = false;
                    sol.mode = "6A";
                    sol.ops.clear();
                    emit_recipe(rA, s0, sol.ops);
                    emit_recipe(tbl.d2_recs[h.y_idx], s1, sol.ops);
                    sol.ops.push_back(h.rev ? detail_mitm::bin_inst(h.op, s1, s0, s0)
                                            : detail_mitm::bin_inst(h.op, s0, s1, s0));
                    return true;
                }
            }
            // 6B: (u * b) +- d1 (fast Lemire filter over d1 in D1!)
            {
                const int K = static_cast<int>(tbl.bank.size());
                const std::size_t n1 = tbl.d1_vals.size();
                for (int bi = 0; bi < K; ++bi) {
                    const uint64_t b = tbl.bank[static_cast<std::size_t>(bi)];
                    if (b < 2) continue;
                    const FastDiv& fd = bank_fdivs[static_cast<std::size_t>(bi)];
                    const uint64_t max_u = limit / b;
                    for (std::size_t di = 0; di < n1; ++di) {
                        const uint64_t d1 = tbl.d1_vals[di];
                        uint64_t q = 0;
                        if (X > d1 && fd.divisible(X - d1, q) && q <= max_u && tbl.find_d3(q, rA)) {
                            sol.cost = 6;
                            sol.used_delta = false;
                            sol.mode = "6B";
                            sol.ops.clear();
                            emit_recipe(rA, s0, sol.ops);
                            sol.ops.push_back(detail_mitm::bin_inst('*', s0, bi, s0));
                            emit_recipe(tbl.d1_recs[di], s1, sol.ops);
                            sol.ops.push_back(detail_mitm::bin_inst('+', s0, s1, s0));
                            return true;
                        }
                        if (static_cast<u128>(X) + d1 <= limit && fd.divisible(X + d1, q) && q <= max_u && tbl.find_d3(q, rA)) {
                            sol.cost = 6;
                            sol.used_delta = false;
                            sol.mode = "6B";
                            sol.ops.clear();
                            emit_recipe(rA, s0, sol.ops);
                            sol.ops.push_back(detail_mitm::bin_inst('*', s0, bi, s0));
                            emit_recipe(tbl.d1_recs[di], s1, sol.ops);
                            sol.ops.push_back(detail_mitm::bin_inst('-', s0, s1, s0));
                            return true;
                        }
                    }
                }
            }
            // 6C: w1 * w2 +- b (w1, w2 in D2, b in B) -- 6 ops, L3-resident!
            {
                auto h = detail_mitm::qr_filter_r_then_a(
                    tbl.d2_set, tbl.d2_vals.empty() ? 0ULL : tbl.d2_vals.back(),
                    tbl.d2_vals, tbl.bank_set, tbl.bank_max, X, limit, 3);
                if (h.found && tbl.find_d2(h.a, rA)) {
                    int br = tbl.find_bank(h.r);
                    if (br >= 0) {
                        sol.cost = 6;
                        sol.used_delta = false;
                        sol.mode = "6C";
                        sol.ops.clear();
                        emit_recipe(rA, s0, sol.ops);
                        emit_recipe(tbl.d2_recs[h.m_idx], s1, sol.ops);
                        sol.ops.push_back(detail_mitm::bin_inst('*', s0, s1, s0));
                        sol.ops.push_back(detail_mitm::bin_inst(h.sign_mode == 0 ? '+' : '-', s0, br, s0));
                        return true;
                    }
                }
            }
            // 6D: w1 * d +- d2 (w1 in D2, d, d2 in D1) -- 6 ops, L1/L3-resident!
            {
                uint64_t d1_max = tbl.d1_vals.empty() ? 0ULL : tbl.d1_vals.back();
                auto h = detail_mitm::scan_a_by_m_filter_r(
                    tbl.d2_vals, tbl.d1_vals, tbl.d1_set, d1_max, X, limit, 400000ULL);
                if (h.found && tbl.find_d2(h.a, rA) && tbl.find_d1(h.r, rB)) {
                    sol.cost = 6;
                    sol.used_delta = false;
                    sol.mode = "6D";
                    sol.ops.clear();
                    emit_recipe(rA, s0, sol.ops);
                    emit_recipe(tbl.d1_recs[h.m_idx], s1, sol.ops);
                    sol.ops.push_back(detail_mitm::bin_inst('*', s0, s1, s0));
                    emit_recipe(rB, s1, sol.ops);
                    sol.ops.push_back(detail_mitm::bin_inst(h.sign_mode == 0 ? '+' : '-', s0, s1, s0));
                    return true;
                }
            }
            // 6E: u3 * d +- b (u3 in D3, d in D1, b in B) -- 6 ops, bank-filtered before DRAM!
            {
                uint64_t d3_max = tbl.d3_vals.empty() ? 0ULL : tbl.d3_vals.back();
                auto h = detail_mitm::qr_filter_r_then_a(
                    tbl.d3_set, d3_max, tbl.d1_vals, tbl.bank_set, tbl.bank_max, X, limit, 4);
                if (h.found && tbl.find_d3(h.a, rA)) {
                    int br = tbl.find_bank(h.r);
                    if (br >= 0) {
                        sol.cost = 6;
                        sol.used_delta = false;
                        sol.mode = "6E";
                        sol.ops.clear();
                        emit_recipe(rA, s0, sol.ops);
                        emit_recipe(tbl.d1_recs[h.m_idx], s1, sol.ops);
                        sol.ops.push_back(detail_mitm::bin_inst('*', s0, s1, s0));
                        sol.ops.push_back(detail_mitm::bin_inst(h.sign_mode == 0 ? '+' : '-', s0, br, s0));
                        return true;
                    }
                }
            }
            return false;
        }
        if (target_cost == 7) {
            // 7E: w1 * d +- w2 (w1, w2 in D2, d in D1) -- 7 ops, ALL L3-resident!
            {
                uint64_t d2_max = tbl.d2_vals.empty() ? 0ULL : tbl.d2_vals.back();
                auto h = detail_mitm::scan_a_by_m_filter_r(
                    tbl.d2_vals, tbl.d1_vals, tbl.d2_set, d2_max, X, limit, 1500000ULL);
                if (h.found && tbl.find_d2(h.a, rA) && tbl.find_d2(h.r, rB)) {
                    sol.cost = 7;
                    sol.used_delta = false;
                    sol.mode = "7E";
                    sol.ops.clear();
                    emit_recipe(rA, s0, sol.ops);
                    emit_recipe(tbl.d1_recs[h.m_idx], s1, sol.ops);
                    sol.ops.push_back(detail_mitm::bin_inst('*', s0, s1, s0));
                    emit_recipe(rB, s1, sol.ops);
                    sol.ops.push_back(detail_mitm::bin_inst(h.sign_mode == 0 ? '+' : '-', s0, s1, s0));
                    return true;
                }
            }
            // 7F: w1 * w2 +- d1 (w1, w2 in D2, d1 in D1) -- 7 ops, L1/L3-resident!
            {
                uint64_t d1_max = tbl.d1_vals.empty() ? 0ULL : tbl.d1_vals.back();
                uint64_t d2_max = tbl.d2_vals.empty() ? 0ULL : tbl.d2_vals.back();
                auto h = detail_mitm::qr_filter_r_then_a(
                    tbl.d2_set, d2_max, tbl.d2_vals, tbl.d1_set, d1_max, X, limit, 3);
                if (h.found && tbl.find_d2(h.a, rA) && tbl.find_d1(h.r, rB)) {
                    sol.cost = 7;
                    sol.used_delta = false;
                    sol.mode = "7F";
                    sol.ops.clear();
                    emit_recipe(rA, s0, sol.ops);
                    emit_recipe(tbl.d2_recs[h.m_idx], s1, sol.ops);
                    sol.ops.push_back(detail_mitm::bin_inst('*', s0, s1, s0));
                    emit_recipe(rB, s1, sol.ops);
                    sol.ops.push_back(detail_mitm::bin_inst(h.sign_mode == 0 ? '+' : '-', s0, s1, s0));
                    return true;
                }
            }
            // 7G: u3 * d +- d2 (u3 in D3, d, d2 in D1) -- 7 ops, L1-filtered!
            {
                uint64_t d1_max = tbl.d1_vals.empty() ? 0ULL : tbl.d1_vals.back();
                auto h = detail_mitm::scan_a_by_m_filter_r(
                    tbl.d3_vals, tbl.d1_vals, tbl.d1_set, d1_max, X, limit, 1500000ULL);
                if (h.found && tbl.find_d3(h.a, rA) && tbl.find_d1(h.r, rB)) {
                    sol.cost = 7;
                    sol.used_delta = false;
                    sol.mode = "7G";
                    sol.ops.clear();
                    emit_recipe(rA, s0, sol.ops);
                    emit_recipe(tbl.d1_recs[h.m_idx], s1, sol.ops);
                    sol.ops.push_back(detail_mitm::bin_inst('*', s0, s1, s0));
                    emit_recipe(rB, s1, sol.ops);
                    sol.ops.push_back(detail_mitm::bin_inst(h.sign_mode == 0 ? '+' : '-', s0, s1, s0));
                    return true;
                }
            }
            // 7H: u3 * w +- b (u3 in D3, w in D2, b in B) -- 7 ops, bank-filtered before DRAM!
            {
                uint64_t d3_max = tbl.d3_vals.empty() ? 0ULL : tbl.d3_vals.back();
                auto h = detail_mitm::qr_filter_r_then_a(
                    tbl.d3_set, d3_max, tbl.d2_vals, tbl.bank_set, tbl.bank_max, X, limit, 3);
                if (h.found && tbl.find_d3(h.a, rA)) {
                    int br = tbl.find_bank(h.r);
                    if (br >= 0) {
                        sol.cost = 7;
                        sol.used_delta = false;
                        sol.mode = "7H";
                        sol.ops.clear();
                        emit_recipe(rA, s0, sol.ops);
                        emit_recipe(tbl.d2_recs[h.m_idx], s1, sol.ops);
                        sol.ops.push_back(detail_mitm::bin_inst('*', s0, s1, s0));
                        sol.ops.push_back(detail_mitm::bin_inst(h.sign_mode == 0 ? '+' : '-', s0, br, s0));
                        return true;
                    }
                }
            }
            // 7A: u * b +- w (u in D3, b in B, w in D2) -- ~15ms, covers ~3.5e15!
            {
                auto h = detail_mitm::find_d3_mul_bank_addsub_d2(tbl, bank_fdivs, X, limit);
                if (h.found && tbl.find_d3(h.u, rA)) {
                    sol.cost = 7;
                    sol.used_delta = false;
                    sol.mode = "7A";
                    sol.ops.clear();
                    emit_recipe(rA, s0, sol.ops);
                    sol.ops.push_back(detail_mitm::bin_inst('*', s0, h.b_reg, s0));
                    emit_recipe(tbl.d2_recs[h.w_idx], s1, sol.ops);
                    if (h.sign_mode == 0) sol.ops.push_back(detail_mitm::bin_inst('+', s0, s1, s0));
                    else if (h.sign_mode == 1) sol.ops.push_back(detail_mitm::bin_inst('-', s0, s1, s0));
                    else sol.ops.push_back(detail_mitm::bin_inst('-', s1, s0, s0));
                    return true;
                }
            }
            // 7A2: (u +- w) / b (when b * X <= limit) and (u +- w) * b (when b | X)
            {
                const int K = static_cast<int>(tbl.bank.size());
                for (int bi = 0; bi < K; ++bi) {
                    const uint64_t b = tbl.bank[static_cast<std::size_t>(bi)];
                    if (b < 2) continue;
                    if (static_cast<u128>(X) * b <= limit) {
                        uint64_t X2 = X * b;
                        auto h = detail_mitm::find_u_op_list(tbl.d3_set, tbl.d2_vals, X2, limit, false);
                        if (h.found && tbl.find_d3(h.u, rA)) {
                            sol.cost = 7;
                            sol.used_delta = false;
                            sol.mode = "7A2-div";
                            sol.ops.clear();
                            emit_recipe(rA, s0, sol.ops);
                            emit_recipe(tbl.d2_recs[h.y_idx], s1, sol.ops);
                            sol.ops.push_back(h.rev ? detail_mitm::bin_inst(h.op, s1, s0, s0)
                                                    : detail_mitm::bin_inst(h.op, s0, s1, s0));
                            sol.ops.push_back(detail_mitm::bin_inst('/', s0, bi, s0));
                            return true;
                        }
                    }
                    if (X % b == 0) {
                        uint64_t X2 = X / b;
                        auto h = detail_mitm::find_u_op_list(tbl.d3_set, tbl.d2_vals, X2, limit, false);
                        if (h.found && tbl.find_d3(h.u, rA)) {
                            sol.cost = 7;
                            sol.used_delta = false;
                            sol.mode = "7A2-mul";
                            sol.ops.clear();
                            emit_recipe(rA, s0, sol.ops);
                            emit_recipe(tbl.d2_recs[h.y_idx], s1, sol.ops);
                            sol.ops.push_back(h.rev ? detail_mitm::bin_inst(h.op, s1, s0, s0)
                                                    : detail_mitm::bin_inst(h.op, s0, s1, s0));
                            sol.ops.push_back(detail_mitm::bin_inst('*', s0, bi, s0));
                            return true;
                        }
                    }
                }
            }
            // 7B: u +- v (u, v in D3) -- sequential two-pointer scan!
            {
                auto h = detail_mitm::twoptr_d3_addsub(tbl, X, limit);
                if (h.found && tbl.find_d3(h.u, rA) && tbl.find_d3(h.v, rB)) {
                    sol.cost = 7;
                    sol.used_delta = false;
                    sol.mode = "7B";
                    sol.ops.clear();
                    emit_recipe(rA, s0, sol.ops);
                    emit_recipe(rB, s1, sol.ops);
                    sol.ops.push_back(detail_mitm::bin_inst(h.is_sub ? '-' : '+', s0, s1, s0));
                    return true;
                }
            }
            return false;
        }
        if (target_cost == 8) {
            // 8E: w1 * w2 +- w3 (w1, w2, w3 in D2) -- 8 ops, ALL L3-resident (~2ms)!
            {
                uint64_t d2_max = tbl.d2_vals.empty() ? 0ULL : tbl.d2_vals.back();
                auto h = detail_mitm::qr_filter_r_then_a(
                    tbl.d2_set, d2_max, tbl.d2_vals, tbl.d2_set, d2_max, X, limit, 4);
                if (h.found && tbl.find_d2(h.a, rA) && tbl.find_d2(h.r, rB)) {
                    sol.cost = 8;
                    sol.used_delta = false;
                    sol.mode = "8E";
                    sol.ops.clear();
                    emit_recipe(rA, s0, sol.ops);
                    emit_recipe(tbl.d2_recs[h.m_idx], s1, sol.ops);
                    sol.ops.push_back(detail_mitm::bin_inst('*', s0, s1, s0));
                    emit_recipe(rB, s1, sol.ops);
                    sol.ops.push_back(detail_mitm::bin_inst(h.sign_mode == 0 ? '+' : '-', s0, s1, s0));
                    return true;
                }
            }
            // 8F: u3 * d +- w (u3 in D3, d in D1, w in D2) -- 8 ops, L3-filtered (~3ms)!
            {
                uint64_t d2_max = tbl.d2_vals.empty() ? 0ULL : tbl.d2_vals.back();
                auto h = detail_mitm::scan_a_by_m_filter_r(
                    tbl.d3_vals, tbl.d1_vals, tbl.d2_set, d2_max, X, limit, 3000000ULL);
                if (h.found && tbl.find_d3(h.a, rA) && tbl.find_d2(h.r, rB)) {
                    sol.cost = 8;
                    sol.used_delta = false;
                    sol.mode = "8F";
                    sol.ops.clear();
                    emit_recipe(rA, s0, sol.ops);
                    emit_recipe(tbl.d1_recs[h.m_idx], s1, sol.ops);
                    sol.ops.push_back(detail_mitm::bin_inst('*', s0, s1, s0));
                    emit_recipe(rB, s1, sol.ops);
                    sol.ops.push_back(detail_mitm::bin_inst(h.sign_mode == 0 ? '+' : '-', s0, s1, s0));
                    return true;
                }
            }
            // 8G: u3 * w +- d1 (u3 in D3, w in D2, d1 in D1) -- 8 ops, L1-filtered before DRAM (~2ms)!
            {
                uint64_t d1_max = tbl.d1_vals.empty() ? 0ULL : tbl.d1_vals.back();
                uint64_t d3_max = tbl.d3_vals.empty() ? 0ULL : tbl.d3_vals.back();
                auto h = detail_mitm::qr_filter_r_then_a(
                    tbl.d3_set, d3_max, tbl.d2_vals, tbl.d1_set, d1_max, X, limit, 3);
                if (h.found && tbl.find_d3(h.a, rA) && tbl.find_d1(h.r, rB)) {
                    sol.cost = 8;
                    sol.used_delta = false;
                    sol.mode = "8G";
                    sol.ops.clear();
                    emit_recipe(rA, s0, sol.ops);
                    emit_recipe(tbl.d2_recs[h.m_idx], s1, sol.ops);
                    sol.ops.push_back(detail_mitm::bin_inst('*', s0, s1, s0));
                    emit_recipe(rB, s1, sol.ops);
                    sol.ops.push_back(detail_mitm::bin_inst(h.sign_mode == 0 ? '+' : '-', s0, s1, s0));
                    return true;
                }
            }
            // 8A-qr: Instant Q/R check for T = u3 * b +- v3 (2 probes per bank reg!)
            if (!tbl.d3_vals.empty()) {
                uint64_t d3_max = tbl.d3_vals.back();
                auto h = detail_mitm::qr_filter_r_then_a(
                    tbl.d3_set, d3_max, tbl.bank, tbl.d3_set, d3_max, X, limit, 4, false);
                if (h.found && tbl.find_d3(h.a, rA) && tbl.find_d3(h.r, rB)) {
                    sol.cost = 8;
                    sol.used_delta = false;
                    sol.mode = "8A-qr";
                    sol.ops.clear();
                    emit_recipe(rA, s0, sol.ops);
                    sol.ops.push_back(detail_mitm::bin_inst('*', s0, static_cast<int>(h.m_idx), s0));
                    emit_recipe(rB, s1, sol.ops);
                    sol.ops.push_back(detail_mitm::bin_inst(h.sign_mode == 0 ? '+' : '-', s0, s1, s0));
                    return true;
                }
            }
            // 8A: u * b +- v (u, v in D3, b in B) -- U-scan ranked by candidate density!
            {
                struct BCand {
                    int bi;
                    std::size_t cnt;
                };
                std::vector<BCand> cands;
                cands.reserve(tbl.bank.size());
                for (int bi = 0; bi < static_cast<int>(tbl.bank.size()); ++bi) {
                    uint64_t b = tbl.bank[static_cast<std::size_t>(bi)];
                    if (b < 2) continue;
                    std::size_t c = detail_mitm::count_u_candidates(tbl, X, b, v_p98, limit);
                    if (c > 0) cands.push_back({bi, c});
                }
                // Prefer larger b (smaller cnt per hit -> faster!) that still has meaningful candidate count
                std::sort(cands.begin(), cands.end(), [&](const BCand& a, const BCand& b) {
                    return tbl.bank[static_cast<std::size_t>(a.bi)] > tbl.bank[static_cast<std::size_t>(b.bi)];
                });
                std::size_t budget = cfg.budget_8a_probes;
                const std::size_t per_b_cap = std::max<std::size_t>(250000ULL, budget / std::max<std::size_t>(1, cands.size()));
                for (const auto& c : cands) {
                    if (budget == 0) break;
                    std::size_t used = 0;
                    auto h = detail_mitm::u_scan_mul_addsub(
                        tbl, X, tbl.bank[static_cast<std::size_t>(c.bi)], v_p98, limit,
                        std::min(budget, per_b_cap), used);
                    budget = (used >= budget) ? 0 : (budget - used);
                    if (h.found && tbl.find_d3(h.u, rA) && tbl.find_d3(h.v, rB)) {
                        sol.cost = 8;
                        sol.used_delta = false;
                        sol.mode = "8A";
                        sol.ops.clear();
                        emit_recipe(rA, s0, sol.ops);
                        sol.ops.push_back(detail_mitm::bin_inst('*', s0, c.bi, s0));
                        emit_recipe(rB, s1, sol.ops);
                        if (h.sign_mode == 0) sol.ops.push_back(detail_mitm::bin_inst('+', s0, s1, s0));
                        else if (h.sign_mode == 1) sol.ops.push_back(detail_mitm::bin_inst('-', s0, s1, s0));
                        else sol.ops.push_back(detail_mitm::bin_inst('-', s1, s0, s0));
                        return true;
                    }
                }
            }
            // 8B: (u +- v) / b (when b * X <= limit) and (u +- v) * b (when b | X)
            {
                const int K = static_cast<int>(tbl.bank.size());
                int tries = 0;
                for (int bi = 0; bi < K && tries < 6; ++bi) {
                    const uint64_t b = tbl.bank[static_cast<std::size_t>(bi)];
                    if (b < 2) continue;
                    if (static_cast<u128>(X) * b <= limit) {
                        ++tries;
                        auto h = detail_mitm::twoptr_d3_addsub(tbl, X * b, limit);
                        if (h.found && tbl.find_d3(h.u, rA) && tbl.find_d3(h.v, rB)) {
                            sol.cost = 8;
                            sol.used_delta = false;
                            sol.mode = "8B-div";
                            sol.ops.clear();
                            emit_recipe(rA, s0, sol.ops);
                            emit_recipe(rB, s1, sol.ops);
                            sol.ops.push_back(detail_mitm::bin_inst(h.is_sub ? '-' : '+', s0, s1, s0));
                            sol.ops.push_back(detail_mitm::bin_inst('/', s0, bi, s0));
                            return true;
                        }
                    }
                    if (X % b == 0) {
                        ++tries;
                        auto h = detail_mitm::twoptr_d3_addsub(tbl, X / b, limit);
                        if (h.found && tbl.find_d3(h.u, rA) && tbl.find_d3(h.v, rB)) {
                            sol.cost = 8;
                            sol.used_delta = false;
                            sol.mode = "8B-mul";
                            sol.ops.clear();
                            emit_recipe(rA, s0, sol.ops);
                            emit_recipe(rB, s1, sol.ops);
                            sol.ops.push_back(detail_mitm::bin_inst(h.is_sub ? '-' : '+', s0, s1, s0));
                            sol.ops.push_back(detail_mitm::bin_inst('*', s0, bi, s0));
                            return true;
                        }
                    }
                }
            }
            return false;
        }
        if (target_cost == 9) {
            // 9E: u3 * w +- w2 (u3 in D3, w, w2 in D2) -- 9 ops, L3-filtered before DRAM (~3ms)!
            if (!tbl.d3_vals.empty() && !tbl.d2_vals.empty()) {
                uint64_t d2_max = tbl.d2_vals.back();
                uint64_t d3_max = tbl.d3_vals.back();
                auto h = detail_mitm::qr_filter_r_then_a(
                    tbl.d3_set, d3_max, tbl.d2_vals, tbl.d2_set, d2_max, X, limit, 4);
                if (h.found && tbl.find_d3(h.a, rA) && tbl.find_d2(h.r, rB)) {
                    sol.cost = 9;
                    sol.used_delta = false;
                    sol.mode = "9E";
                    sol.ops.clear();
                    emit_recipe(rA, s0, sol.ops);
                    emit_recipe(tbl.d2_recs[h.m_idx], s1, sol.ops);
                    sol.ops.push_back(detail_mitm::bin_inst('*', s0, s1, s0));
                    emit_recipe(rB, s1, sol.ops);
                    sol.ops.push_back(detail_mitm::bin_inst(h.sign_mode == 0 ? '+' : '-', s0, s1, s0));
                    return true;
                }
            }
            // 9A-qr: Instant Q/R check for T = u3 * d +- v3 (u3, v3 in D3, d in D1) (~1ms)!
            if (!tbl.d3_vals.empty() && !tbl.d1_vals.empty()) {
                uint64_t d3_max = tbl.d3_vals.back();
                auto h = detail_mitm::qr_filter_r_then_a(
                    tbl.d3_set, d3_max, tbl.d1_vals, tbl.d3_set, d3_max, X, limit, 4);
                if (h.found && tbl.find_d3(h.a, rA) && tbl.find_d3(h.r, rB)) {
                    sol.cost = 9;
                    sol.used_delta = false;
                    sol.mode = "9A-qr";
                    sol.ops.clear();
                    emit_recipe(rA, s0, sol.ops);
                    emit_recipe(tbl.d1_recs[h.m_idx], s1, sol.ops);
                    sol.ops.push_back(detail_mitm::bin_inst('*', s0, s1, s0));
                    emit_recipe(rB, s1, sol.ops);
                    sol.ops.push_back(detail_mitm::bin_inst(h.sign_mode == 0 ? '+' : '-', s0, s1, s0));
                    return true;
                }
            }
            // 9C: w1 * w2 +- v3 (w1, w2 in D2, v3 in D3) -- 9 ops, L3 range scan + prefetched D3!
            if (!tbl.d3_vals.empty() && !tbl.d2_vals.empty()) {
                auto h = detail_mitm::find_w1_w2_addsub_d3(tbl, X, v_p98, limit, 600000ULL);
                if (h.found && tbl.find_d3(h.v, rB)) {
                    sol.cost = 9;
                    sol.used_delta = false;
                    sol.mode = "9C";
                    sol.ops.clear();
                    emit_recipe(tbl.d2_recs[h.w1_idx], s0, sol.ops);
                    emit_recipe(tbl.d2_recs[h.w2_idx], s1, sol.ops);
                    sol.ops.push_back(detail_mitm::bin_inst('*', s0, s1, s0));
                    emit_recipe(rB, s1, sol.ops);
                    sol.ops.push_back(detail_mitm::bin_inst(h.sign_mode == 0 ? '+' : '-', s0, s1, s0));
                    return true;
                }
            }
            // 9A: u * d +- v (u, v in D3, d in D1) -- U-scan ranked by high-yield candidate count!
            {
                struct DCand {
                    std::size_t di;
                    std::size_t cnt;
                    double yield;
                };
                std::vector<DCand> cands;
                cands.reserve(tbl.d1_vals.size());
                for (std::size_t di = 0; di < tbl.d1_vals.size(); ++di) {
                    uint64_t d = tbl.d1_vals[di];
                    if (d < 2) continue;
                    // Quick range check before binary search: X/d must be <= max(d3)
                    if (d > X) continue;
                    uint64_t q_approx = X / d;
                    if (q_approx > tbl.d3_vals.back()) continue;
                    int qb = bit_len(q_approx);
                    // Only bother if D3 actually has density near bit_len(X/d)
                    if (qb >= 1 && qb <= 64 && tbl.bit_count[static_cast<std::size_t>(qb)] < 1000) continue;
                    std::size_t c = detail_mitm::count_u_candidates(tbl, X, d, v_p98, limit);
                    if (c == 0) continue;
                    // Expected hits ~ cnt * (N / v_p98); prefer reasonable cnt (not huge low-d scans)
                    // Score: maximize bit_count[qb] (which is proportional to E[hits]), tie-break larger d (fewer probes!)
                    double score = static_cast<double>(tbl.bit_count[static_cast<std::size_t>(qb)])
                                   * std::log2(static_cast<double>(d) + 2.0);
                    cands.push_back({di, c, score});
                }
                std::sort(cands.begin(), cands.end(), [](const DCand& a, const DCand& b) {
                    return a.yield > b.yield;
                });
                if (static_cast<int>(cands.size()) > cfg.max_d1_for_9a) {
                    cands.resize(static_cast<std::size_t>(cfg.max_d1_for_9a));
                }
                std::size_t budget = cfg.budget_9a_probes;
                const std::size_t per_d_cap = 60000ULL;
                for (const auto& c : cands) {
                    if (budget == 0) break;
                    std::size_t used = 0;
                    uint64_t d = tbl.d1_vals[c.di];
                    auto h = detail_mitm::u_scan_mul_addsub(
                        tbl, X, d, v_p98, limit,
                        std::min(budget, per_d_cap), used);
                    budget = (used >= budget) ? 0 : (budget - used);
                    if (h.found && tbl.find_d3(h.u, rA) && tbl.find_d3(h.v, rB)) {
                        sol.cost = 9;
                        sol.used_delta = false;
                        sol.mode = "9A";
                        sol.ops.clear();
                        emit_recipe(rA, s0, sol.ops);
                        emit_recipe(tbl.d1_recs[c.di], s1, sol.ops);
                        sol.ops.push_back(detail_mitm::bin_inst('*', s0, s1, s0));
                        emit_recipe(rB, s1, sol.ops);
                        if (h.sign_mode == 0) sol.ops.push_back(detail_mitm::bin_inst('+', s0, s1, s0));
                        else if (h.sign_mode == 1) sol.ops.push_back(detail_mitm::bin_inst('-', s0, s1, s0));
                        else sol.ops.push_back(detail_mitm::bin_inst('-', s1, s0, s0));
                        return true;
                    }
                }
            }
            // 9B: Exact-division lift: b2 * X = u * b1 +- v (when b2 * X <= limit)
            {
                const int K = static_cast<int>(tbl.bank.size());
                std::size_t budget = cfg.budget_9b_probes;
                for (int b2i = 0; b2i < K && budget > 0; ++b2i) {
                    const uint64_t b2 = tbl.bank[static_cast<std::size_t>(b2i)];
                    if (b2 < 2 || static_cast<u128>(X) * b2 > limit) continue;
                    const uint64_t X2 = X * b2;
                    for (int b1i = 0; b1i < K && budget > 0; ++b1i) {
                        const uint64_t b1 = tbl.bank[static_cast<std::size_t>(b1i)];
                        if (b1 < 2 || b1 == b2) continue;
                        std::size_t used = 0;
                        auto h = detail_mitm::u_scan_mul_addsub(
                            tbl, X2, b1, v_p98, limit,
                            std::min<std::size_t>(budget, 150000ULL), used);
                        budget = (used >= budget) ? 0 : (budget - used);
                        if (h.found && tbl.find_d3(h.u, rA) && tbl.find_d3(h.v, rB)) {
                            sol.cost = 9;
                            sol.used_delta = false;
                            sol.mode = "9B";
                            sol.ops.clear();
                            emit_recipe(rA, s0, sol.ops);
                            sol.ops.push_back(detail_mitm::bin_inst('*', s0, b1i, s0));
                            emit_recipe(rB, s1, sol.ops);
                            if (h.sign_mode == 0) sol.ops.push_back(detail_mitm::bin_inst('+', s0, s1, s0));
                            else if (h.sign_mode == 1) sol.ops.push_back(detail_mitm::bin_inst('-', s0, s1, s0));
                            else sol.ops.push_back(detail_mitm::bin_inst('-', s1, s0, s0));
                            sol.ops.push_back(detail_mitm::bin_inst('/', s0, b2i, s0));
                            return true;
                        }
                    }
                }
            }
            return false;
        }
        return false;
    }

    // Full direct solver at exact `target_cost`: runs fast factorization + Q4-op + core MITM!
    bool solve_direct_at_cost(
        uint64_t X,
        int target_cost,
        int s0,
        int s1,
        const SolveConfig& cfg,
        TargetFactorCache* fc,
        TargetSolution& sol) const {
        // For cost <= 6, core MITM is ultra-fast (< 1ms) so run it first, then factor (for c=5,6).
        if (target_cost <= 6) {
            if (solve_direct_core_at_cost(X, target_cost, s0, s1, cfg, sol)) return true;
            if (fc && target_cost >= 5) {
                if (solve_factor_at_cost(X, target_cost, s0, s1, cfg, *fc, sol)) return true;
            }
            return false;
        }
        // For cost >= 7, run fast factorization + Q4-op BEFORE expensive DRAM scans (7B/8A/9A/9C)!
        if (fc) {
            if (solve_factor_at_cost(X, target_cost, s0, s1, cfg, *fc, sol)) return true;
        }
        if (target_cost >= 8 && target_cost <= 9) {
            if (solve_qb_deep_at_cost(X, target_cost, s0, s1, cfg, sol)) return true;
        }
        return solve_direct_core_at_cost(X, target_cost, s0, s1, cfg, sol);
    }

    // Backwards-compatible overload without external factor cache
    bool solve_direct_at_cost(
        uint64_t X,
        int target_cost,
        int s0,
        int s1,
        const SolveConfig& cfg,
        TargetSolution& sol) const {
        return solve_direct_core_at_cost(X, target_cost, s0, s1, cfg, sol);
    }

    // Try solving T_new = T_prev + delta (where r_prev holds T_prev!) at exact `target_cost`
    // using 1-scratch-reg `r0` (and optional `r1 >= 0`). Leaves T_new in `r_prev`.
    bool solve_delta_at_cost(
        uint64_t t_prev,
        uint64_t t_new,
        int target_cost,
        int r_prev,
        int r0,
        int r1,
        const SolveConfig& cfg,
        TargetFactorCache* fc_delta,
        TargetSolution& sol) const {
        if (t_new <= t_prev) return false;
        const uint64_t D = t_new - t_prev;
        const uint64_t limit = tbl.value_limit;
        Recipe64 rA, rB;

        // When r1 >= 0 (3 scratch regs: r_prev, r0, r1), we can solve D with FULL 2-scratch-reg MITM + factor
        // at cost (target_cost - 1) into r0, then emit r_prev = r_prev + r0!
        if (r1 >= 0 && target_cost >= 5) {
            // Use light probe budget for delta sub-call when target_cost == 9 so we don't double-spend DRAM scans
            SolveConfig dcfg = cfg;
            if (target_cost == 9) {
                dcfg.budget_8a_probes = std::min<std::size_t>(cfg.budget_8a_probes, 1500000ULL);
            }
            TargetSolution dsol;
            if (solve_direct_at_cost(D, target_cost - 1, r0, r1, dcfg, fc_delta, dsol)) {
                sol.cost = target_cost;
                sol.used_delta = true;
                sol.mode = "D+" + dsol.mode;
                sol.ops = std::move(dsol.ops);
                int rd = (dsol.cost == 0) ? tbl.find_bank(D) : r0;
                sol.ops.push_back(detail_mitm::bin_inst('+', r_prev, rd, r_prev));
                return true;
            }
            // Near-doubling chain: T_new = 2 * T_prev - D2 when 2*T_prev <= limit and D2 < D / 2
            if (static_cast<u128>(t_prev) * 2 <= limit && t_new < t_prev * 2 && target_cost >= 6) {
                uint64_t D2 = t_prev * 2 - t_new;
                if (D2 >= 1 && D2 * 2 < D) {
                    TargetSolution d2sol;
                    if (solve_direct_core_at_cost(D2, target_cost - 2, r0, r1, dcfg, d2sol)) {
                        sol.cost = target_cost;
                        sol.used_delta = true;
                        sol.mode = "2P-" + d2sol.mode;
                        sol.ops.clear();
                        sol.ops.push_back(detail_mitm::bin_inst('+', r_prev, r_prev, r_prev));
                        sol.ops.insert(sol.ops.end(), d2sol.ops.begin(), d2sol.ops.end());
                        int rd2 = (d2sol.cost == 0) ? tbl.find_bank(D2) : r0;
                        sol.ops.push_back(detail_mitm::bin_inst('-', r_prev, rd2, r_prev));
                        return true;
                    }
                }
            }
            // solve_direct_at_cost(D, target_cost - 1) is a strict superset of 1-scratch 5D..9D!
            return false;
        }

        if (target_cost == 1) {
            int br = tbl.find_bank(D);
            if (br >= 0) {
                sol.cost = 1;
                sol.used_delta = true;
                sol.mode = "1D";
                sol.ops = {detail_mitm::bin_inst('+', r_prev, br, r_prev)};
                return true;
            }
            return false;
        }
        if (target_cost == 2) {
            if (tbl.find_d1(D, rA)) {
                sol.cost = 2;
                sol.used_delta = true;
                sol.mode = "2D";
                sol.ops.clear();
                emit_recipe(rA, r0, sol.ops);
                sol.ops.push_back(detail_mitm::bin_inst('+', r_prev, r0, r_prev));
                return true;
            }
            return false;
        }
        if (target_cost == 3) {
            if (tbl.find_d2(D, rA)) {
                sol.cost = 3;
                sol.used_delta = true;
                sol.mode = "3D";
                sol.ops.clear();
                emit_recipe(rA, r0, sol.ops);
                sol.ops.push_back(detail_mitm::bin_inst('+', r_prev, r0, r_prev));
                return true;
            }
            return false;
        }
        if (target_cost == 4) {
            if (tbl.find_d3(D, rA)) {
                sol.cost = 4;
                sol.used_delta = true;
                sol.mode = "4D";
                sol.ops.clear();
                emit_recipe(rA, r0, sol.ops);
                sol.ops.push_back(detail_mitm::bin_inst('+', r_prev, r0, r_prev));
                return true;
            }
            return false;
        }
        if (target_cost == 5) {
            // 5D-a: D = u op b (u in D3, b in B) -> 4 + 1 = 5 ops, 1 scratch reg
            auto b1 = detail_mitm::find_back1_bank(tbl, tbl.d3_set, D, limit);
            if (b1.found && tbl.find_d3(b1.u, rA)) {
                sol.cost = 5;
                sol.used_delta = true;
                sol.mode = "5D-a";
                sol.ops.clear();
                emit_recipe(rA, r0, sol.ops);
                sol.ops.push_back(detail_mitm::emit_back1_op(b1, r0, r0));
                sol.ops.push_back(detail_mitm::bin_inst('+', r_prev, r0, r_prev));
                return true;
            }
            // 5D-b: D = w +- d1 (w in D2, d1 in D1) -> 5 ops, 1 scratch reg via split!
            auto h = detail_mitm::find_u_op_list(tbl.d2_set, tbl.d1_vals, D, limit, false);
            if (h.found && tbl.find_d2(h.u, rA)) {
                uint64_t valA = h.u;
                uint64_t valB = tbl.d1_vals[h.y_idx];
                Recipe64 recB = tbl.d1_recs[h.y_idx];
                bool addA = !(h.op == '-' && h.rev);
                bool addB = (h.op == '+') || (h.op == '-' && h.rev);
                std::vector<santa2026::Instruction> tmp;
                bool ok = detail_mitm::emit_delta_addsub(
                    t_prev, limit,
                    valA, addA, [&](int dst, auto& o) { return emit_recipe(rA, dst, o); },
                    valB, addB, [&](int dst, auto& o) { return emit_recipe(recB, dst, o); },
                    r_prev, r0, r1, tmp);
                if (ok) {
                    sol.cost = 5;
                    sol.used_delta = true;
                    sol.mode = "5D-b";
                    sol.ops = std::move(tmp);
                    return true;
                }
            }
            return false;
        }
        if (target_cost == 6) {
            // 6D-a: D = (u op b1) op b2 (1-scratch chain, 5 + 1 = 6 ops)
            const int K = static_cast<int>(tbl.bank.size());
            for (int bi = 0; bi < K; ++bi) {
                const uint64_t b = tbl.bank[static_cast<std::size_t>(bi)];
                auto try_mid = [&](uint64_t mid, char op2, bool rev2) -> bool {
                    if (mid < 1 || mid > limit) return false;
                    auto b1 = detail_mitm::find_back1_bank(tbl, tbl.d3_set, mid, limit);
                    if (b1.found && tbl.find_d3(b1.u, rA)) {
                        sol.cost = 6;
                        sol.used_delta = true;
                        sol.mode = "6D-a";
                        sol.ops.clear();
                        emit_recipe(rA, r0, sol.ops);
                        sol.ops.push_back(detail_mitm::emit_back1_op(b1, r0, r0));
                        sol.ops.push_back(rev2 ? detail_mitm::bin_inst(op2, bi, r0, r0)
                                               : detail_mitm::bin_inst(op2, r0, bi, r0));
                        sol.ops.push_back(detail_mitm::bin_inst('+', r_prev, r0, r_prev));
                        return true;
                    }
                    return false;
                };
                if (D > b && try_mid(D - b, '+', false)) return true;
                if (static_cast<u128>(D) + b <= limit && try_mid(D + b, '-', false)) return true;
                if (b > D && try_mid(b - D, '-', true)) return true;
                if (b > 1 && D % b == 0 && try_mid(D / b, '*', false)) return true;
                if (b > 1 && static_cast<u128>(D) * b <= limit && try_mid(D * b, '/', false)) return true;
            }
            // 6D-b: D = u +- d1 (u in D3, d1 in D1)
            {
                auto h = detail_mitm::find_u_op_list(tbl.d3_set, tbl.d1_vals, D, limit, false);
                if (h.found && tbl.find_d3(h.u, rA)) {
                    uint64_t valA = h.u;
                    uint64_t valB = tbl.d1_vals[h.y_idx];
                    Recipe64 recB = tbl.d1_recs[h.y_idx];
                    bool addA = !(h.op == '-' && h.rev);
                    bool addB = (h.op == '+') || (h.op == '-' && h.rev);
                    std::vector<santa2026::Instruction> tmp;
                    if (detail_mitm::emit_delta_addsub(
                            t_prev, limit,
                            valA, addA, [&](int dst, auto& o) { return emit_recipe(rA, dst, o); },
                            valB, addB, [&](int dst, auto& o) { return emit_recipe(recB, dst, o); },
                            r_prev, r0, r1, tmp)) {
                        sol.cost = 6;
                        sol.used_delta = true;
                        sol.mode = "6D-b";
                        sol.ops = std::move(tmp);
                        return true;
                    }
                }
            }
            // 6D-c: D = w1 +- w2 (w1, w2 in D2)
            {
                auto h = detail_mitm::find_u_op_list(tbl.d2_set, tbl.d2_vals, D, limit, false);
                if (h.found && tbl.find_d2(h.u, rA)) {
                    uint64_t valA = h.u;
                    uint64_t valB = tbl.d2_vals[h.y_idx];
                    Recipe64 recB = tbl.d2_recs[h.y_idx];
                    bool addA = !(h.op == '-' && h.rev);
                    bool addB = (h.op == '+') || (h.op == '-' && h.rev);
                    std::vector<santa2026::Instruction> tmp;
                    if (detail_mitm::emit_delta_addsub(
                            t_prev, limit,
                            valA, addA, [&](int dst, auto& o) { return emit_recipe(rA, dst, o); },
                            valB, addB, [&](int dst, auto& o) { return emit_recipe(recB, dst, o); },
                            r_prev, r0, r1, tmp)) {
                        sol.cost = 6;
                        sol.used_delta = true;
                        sol.mode = "6D-c";
                        sol.ops = std::move(tmp);
                        return true;
                    }
                }
            }
            return false;
        }
        if (target_cost == 7) {
            // 7D: D = u +- w (u in D3, w in D2) -> 7 ops, 1 scratch reg!
            auto h = detail_mitm::find_u_op_list(tbl.d3_set, tbl.d2_vals, D, limit, false);
            if (h.found && tbl.find_d3(h.u, rA)) {
                uint64_t valA = h.u;
                uint64_t valB = tbl.d2_vals[h.y_idx];
                Recipe64 recB = tbl.d2_recs[h.y_idx];
                bool addA = !(h.op == '-' && h.rev);
                bool addB = (h.op == '+') || (h.op == '-' && h.rev);
                std::vector<santa2026::Instruction> tmp;
                if (detail_mitm::emit_delta_addsub(
                        t_prev, limit,
                        valA, addA, [&](int dst, auto& o) { return emit_recipe(rA, dst, o); },
                        valB, addB, [&](int dst, auto& o) { return emit_recipe(recB, dst, o); },
                        r_prev, r0, r1, tmp)) {
                    sol.cost = 7;
                    sol.used_delta = true;
                    sol.mode = "7D";
                    sol.ops = std::move(tmp);
                    return true;
                }
            }
            return false;
        }
        if (target_cost == 8) {
            // 8D-fast: D = u * b +- w (u in D3, b in B, w in D2) -> 8 ops, 1 scratch reg!
            {
                auto h = detail_mitm::find_d3_mul_bank_addsub_d2(tbl, bank_fdivs, D, limit);
                if (h.found && tbl.find_d3(h.u, rA)) {
                    uint64_t valA = h.u * tbl.bank[static_cast<std::size_t>(h.b_reg)];
                    uint64_t valB = tbl.d2_vals[h.w_idx];
                    Recipe64 recB = tbl.d2_recs[h.w_idx];
                    bool addA = (h.sign_mode != 2);
                    bool addB = (h.sign_mode != 1);
                    std::vector<santa2026::Instruction> tmp;
                    auto emitA = [&](int dst, auto& o) {
                        emit_recipe(rA, dst, o);
                        o.push_back(detail_mitm::bin_inst('*', dst, h.b_reg, dst));
                        return dst;
                    };
                    if (detail_mitm::emit_delta_addsub(
                            t_prev, limit,
                            valA, addA, emitA,
                            valB, addB, [&](int dst, auto& o) { return emit_recipe(recB, dst, o); },
                            r_prev, r0, r1, tmp)) {
                        sol.cost = 8;
                        sol.used_delta = true;
                        sol.mode = "8D-mulw";
                        sol.ops = std::move(tmp);
                        return true;
                    }
                }
            }
            // 8D-twoptr: D = u +- v (u, v in D3) -> 8 ops, 1 scratch reg, sequential scan!
            {
                auto h = detail_mitm::twoptr_d3_addsub(tbl, D, limit);
                if (h.found && tbl.find_d3(h.u, rA) && tbl.find_d3(h.v, rB)) {
                    std::vector<santa2026::Instruction> tmp;
                    bool ok = detail_mitm::emit_delta_addsub(
                        t_prev, limit,
                        h.u, true, [&](int dst, auto& o) { return emit_recipe(rA, dst, o); },
                        h.v, !h.is_sub, [&](int dst, auto& o) { return emit_recipe(rB, dst, o); },
                        r_prev, r0, r1, tmp);
                    if (ok) {
                        sol.cost = 8;
                        sol.used_delta = true;
                        sol.mode = "8D-uv";
                        sol.ops = std::move(tmp);
                        return true;
                    }
                }
            }
            return false;
        }
        if (target_cost == 9) {
            // 9D-qr: Instant Q/R check for D = u3 * b +- v3 (1 scratch reg, ~0.1ms)!
            if (!tbl.d3_vals.empty()) {
                uint64_t d3_max = tbl.d3_vals.back();
                auto h = detail_mitm::qr_filter_r_then_a(
                    tbl.d3_set, d3_max, tbl.bank, tbl.d3_set, d3_max, D, limit, 4, false);
                if (h.found && tbl.find_d3(h.a, rA) && tbl.find_d3(h.r, rB)) {
                    int bi = static_cast<int>(h.m_idx);
                    uint64_t valA = h.a * tbl.bank[h.m_idx];
                    uint64_t valB = h.r;
                    bool addB = (h.sign_mode == 0);
                    std::vector<santa2026::Instruction> tmp;
                    auto emitA = [&](int dst, auto& o) {
                        emit_recipe(rA, dst, o);
                        o.push_back(detail_mitm::bin_inst('*', dst, bi, dst));
                        return dst;
                    };
                    if (detail_mitm::emit_delta_addsub(
                            t_prev, limit,
                            valA, true, emitA,
                            valB, addB, [&](int dst, auto& o) { return emit_recipe(rB, dst, o); },
                            r_prev, r0, r1, tmp)) {
                        sol.cost = 9;
                        sol.used_delta = true;
                        sol.mode = "9D-qr";
                        sol.ops = std::move(tmp);
                        return true;
                    }
                }
            }
            // 9D: D = u * b +- v (u, v in D3, b in B) -> 9 ops, 1 scratch reg!
            struct BCand {
                int bi;
                std::size_t cnt;
            };
            std::vector<BCand> cands;
            cands.reserve(tbl.bank.size());
            for (int bi = 0; bi < static_cast<int>(tbl.bank.size()); ++bi) {
                uint64_t b = tbl.bank[static_cast<std::size_t>(bi)];
                if (b < 2) continue;
                std::size_t c = detail_mitm::count_u_candidates(tbl, D, b, v_p98, limit);
                if (c > 0) cands.push_back({bi, c});
            }
            std::sort(cands.begin(), cands.end(), [&](const BCand& a, const BCand& b) {
                return tbl.bank[static_cast<std::size_t>(a.bi)] > tbl.bank[static_cast<std::size_t>(b.bi)];
            });
            std::size_t budget = cfg.budget_9d_probes;
            const std::size_t per_b_cap = std::max<std::size_t>(300000ULL, budget / std::max<std::size_t>(1, cands.size()));
            for (const auto& c : cands) {
                if (budget == 0) break;
                std::size_t used = 0;
                uint64_t b = tbl.bank[static_cast<std::size_t>(c.bi)];
                auto h = detail_mitm::u_scan_mul_addsub(
                    tbl, D, b, v_p98, limit,
                    std::min(budget, per_b_cap), used);
                budget = (used >= budget) ? 0 : (budget - used);
                if (h.found && tbl.find_d3(h.u, rA) && tbl.find_d3(h.v, rB)) {
                    uint64_t valA = h.u * b;
                    uint64_t valB = h.v;
                    bool addA = (h.sign_mode != 2);
                    bool addB = (h.sign_mode != 1);
                    std::vector<santa2026::Instruction> tmp;
                    auto emitA = [&](int dst, auto& o) {
                        emit_recipe(rA, dst, o);
                        o.push_back(detail_mitm::bin_inst('*', dst, c.bi, dst));
                        return dst;
                    };
                    if (detail_mitm::emit_delta_addsub(
                            t_prev, limit,
                            valA, addA, emitA,
                            valB, addB, [&](int dst, auto& o) { return emit_recipe(rB, dst, o); },
                            r_prev, r0, r1, tmp)) {
                        sol.cost = 9;
                        sol.used_delta = true;
                        sol.mode = "9D";
                        sol.ops = std::move(tmp);
                        return true;
                    }
                }
            }
            return false;
        }
        return false;
    }

    // D3-Residual closeout fallback (always produces a valid ceiling-safe solution, usually 10-12 ops!).
    TargetSolution solve_fallback(
        uint64_t T,
        bool has_prev,
        uint64_t t_prev,
        int r_prev,
        int r0,
        int r1,
        const SolveConfig& cfg,
        TargetFactorCache* fc_direct,
        TargetFactorCache* fc_delta) const {
        TargetSolution best;
        best.target = T;
        const uint64_t limit = tbl.value_limit;

        // 0) Try exact cost 10 via Factorization (4A/4B * 4A +- b, 5-op * D3 +- b), Q5*b +- v3, or Delta cost 10!
        if (fc_direct) {
            TargetSolution s10;
            if (solve_factor_at_cost(T, 10, r_prev, r0, cfg, *fc_direct, s10)) {
                return s10;
            }
            if (solve_qb_deep_at_cost(T, 10, r_prev, r0, cfg, s10)) {
                return s10;
            }
        }
        if (has_prev && cfg.allow_delta && r1 >= 0 && T > t_prev) {
            uint64_t D = T - t_prev;
            TargetSolution d9;
            SolveConfig dcfg = cfg;
            dcfg.budget_9a_probes = 400000ULL;
            dcfg.budget_9b_probes = 100000ULL;
            if (solve_direct_at_cost(D, 9, r0, r1, dcfg, fc_delta, d9)) {
                best.cost = 10;
                best.used_delta = true;
                best.mode = "D10+" + d9.mode;
                best.ops = std::move(d9.ops);
                best.ops.push_back(detail_mitm::bin_inst('+', r_prev, r0, r_prev));
                return best;
            }
        }

        // 1) Try D3-residual closeout: T = u * b +- R (where R is solved in <= 7 ops using {s0=r_prev, s1=r0})!
        // Compute R first into r_prev (2 scratch regs), then u*b into r0 (1 scratch reg!), then r_prev = r0 +- r_prev!
        struct ResCand {
            uint64_t R;
            uint64_t u;
            int bi;
            int sign_mode;  // 0: u*b + R, 1: u*b - R, 2: R - u*b
        };
        std::vector<ResCand> rcands;
        rcands.reserve(tbl.bank.size() * 2 + 16);

        // Also include direct u +- R (bi = -1)
        if (!tbl.d3_vals.empty()) {
            auto it = std::lower_bound(tbl.d3_vals.begin(), tbl.d3_vals.end(), T);
            if (it != tbl.d3_vals.end() && *it > T) {
                rcands.push_back({*it - T, *it, -1, 1});
            }
            if (it != tbl.d3_vals.begin()) {
                --it;
                if (*it < T) rcands.push_back({T - *it, *it, -1, 0});
            }

            for (int bi = 0; bi < static_cast<int>(tbl.bank.size()); ++bi) {
                uint64_t b = tbl.bank[static_cast<std::size_t>(bi)];
                if (b < 2) continue;
                uint64_t q = T / b;
                auto it2 = std::lower_bound(tbl.d3_vals.begin(), tbl.d3_vals.end(), q);
                if (it2 != tbl.d3_vals.end()) {
                    u128 prod = static_cast<u128>(*it2) * b;
                    if (prod <= limit && prod > T) {
                        rcands.push_back({static_cast<uint64_t>(prod - T), *it2, bi, 1});
                    } else if (prod < T) {
                        rcands.push_back({static_cast<uint64_t>(T - prod), *it2, bi, 0});
                    }
                }
                if (it2 != tbl.d3_vals.begin()) {
                    --it2;
                    u128 prod = static_cast<u128>(*it2) * b;
                    if (prod < T) {
                        rcands.push_back({static_cast<uint64_t>(T - prod), *it2, bi, 0});
                    }
                }
            }
        }

        std::sort(rcands.begin(), rcands.end(), [](const ResCand& a, const ResCand& b) {
            return a.R < b.R;
        });
        if (rcands.size() > 8) rcands.resize(8);

        SolveConfig fast_cfg = cfg;
        fast_cfg.budget_8a_probes = 500000ULL;
        for (const auto& rc : rcands) {
            if (rc.R == 0) continue;
            Recipe64 ru;
            if (!tbl.find_d3(rc.u, ru)) continue;
            int base_ops = (rc.bi >= 0) ? 5 : 4;  // u(3) + [*b(1)] + addsub(1)
            TargetSolution rsol;
            bool solved_r = false;
            for (int c = 0; c <= 7; ++c) {
                if (base_ops + c >= best.cost) break;
                if (solve_direct_at_cost(rc.R, c, r_prev, r0, fast_cfg, rsol)) {
                    solved_r = true;
                    break;
                }
            }
            if (solved_r) {
                std::vector<santa2026::Instruction> ops;
                int reg_r = r_prev;
                if (rsol.cost == 0) {
                    reg_r = tbl.find_bank(rc.R);
                } else {
                    ops = std::move(rsol.ops);
                }
                emit_recipe(ru, r0, ops);
                if (rc.bi >= 0) {
                    ops.push_back(detail_mitm::bin_inst('*', r0, rc.bi, r0));
                }
                if (rc.sign_mode == 0) ops.push_back(detail_mitm::bin_inst('+', r0, reg_r, r_prev));
                else ops.push_back(detail_mitm::bin_inst('-', r0, reg_r, r_prev));
                if (static_cast<int>(ops.size()) < best.cost) {
                    best.cost = static_cast<int>(ops.size());
                    best.used_delta = false;
                    best.mode = "FB-res";
                    best.ops = std::move(ops);
                }
            }
        }

        // 2) Also try delta residual if has_prev and D = T - t_prev is small!
        if (has_prev && T > t_prev && best.cost > 12) {
            uint64_t D = T - t_prev;
            // Recursive 2-step greedy on D using D3: D = u1 + R2 -> (t_prev + u1) + R2
            if (!tbl.d3_vals.empty()) {
                auto it = std::upper_bound(tbl.d3_vals.begin(), tbl.d3_vals.end(), D);
                if (it != tbl.d3_vals.begin()) {
                    --it;
                    uint64_t u1 = *it;
                    uint64_t R2 = D - u1;
                    Recipe64 ru1;
                    if (R2 >= 1 && tbl.find_d3(u1, ru1)) {
                        std::vector<santa2026::Instruction> ops;
                        emit_recipe(ru1, r0, ops);
                        ops.push_back(detail_mitm::bin_inst('+', r_prev, r0, r_prev));
                        // Solve R2 into r0 using 1-scratch fallback (or direct if r1 >= 0)
                        TargetSolution r2sol;
                        bool ok2 = false;
                        if (r1 >= 0) {
                            for (int c = 0; c <= 6; ++c) {
                                if (solve_direct_at_cost(R2, c, r0, r1, fast_cfg, r2sol)) {
                                    ok2 = true;
                                    break;
                                }
                            }
                        } else {
                            // 1-scratch-reg only: B, D1, D2, or 1-scratch D3
                            Recipe64 r2rec;
                            if (tbl.find_bank(R2) >= 0) {
                                r2sol.cost = 0;
                                ok2 = true;
                            } else if (tbl.find_d1(R2, r2rec)) {
                                r2sol.cost = 1;
                                emit_recipe(r2rec, r0, r2sol.ops);
                                ok2 = true;
                            } else if (tbl.find_d2(R2, r2rec)) {
                                r2sol.cost = 2;
                                emit_recipe(r2rec, r0, r2sol.ops);
                                ok2 = true;
                            } else if (tbl.find_d3(R2, r2rec)) {
                                r2sol.cost = 3;
                                emit_recipe(r2rec, r0, r2sol.ops);
                                ok2 = true;
                            }
                        }
                        if (ok2) {
                            int rr = (r2sol.cost == 0) ? tbl.find_bank(R2) : r0;
                            ops.insert(ops.end(), r2sol.ops.begin(), r2sol.ops.end());
                            ops.push_back(detail_mitm::bin_inst('+', r_prev, rr, r_prev));
                            if (static_cast<int>(ops.size()) < best.cost) {
                                best.cost = static_cast<int>(ops.size());
                                best.used_delta = true;
                                best.mode = "FB-dres";
                                best.ops = std::move(ops);
                            }
                        }
                    }
                }
            }
        }

        // 3) Guaranteed 1-scratch-reg ceiling-safe Horner/binary fallback (always valid!)
        if (best.ops.empty()) {
            std::vector<santa2026::Instruction> ops;
            emit_guaranteed_fallback_1scratch(tbl, T, r_prev, ops);
            best.cost = static_cast<int>(ops.size());
            best.used_delta = false;
            best.mode = "FB-bin";
            best.ops = std::move(ops);
        }

        return best;
    }

    // Solve target T_k (with optional previous sorted target T_{k-1} in r_prev)
    // checking strictly increasing costs c = 0..max_search_cost!
    TargetSolution solve_target(
        uint64_t T,
        bool has_prev,
        uint64_t t_prev,
        int r_prev,
        int r0,
        int r1,
        const SolveConfig& cfg) const {
        TargetSolution sol;
        sol.target = T;
        TargetFactorCache fc_direct;
        TargetFactorCache fc_delta;

        for (int c = 0; c <= cfg.max_search_cost; ++c) {
            if (has_prev && cfg.allow_delta && c >= 1) {
                if (solve_delta_at_cost(t_prev, T, c, r_prev, r0, r1, cfg, &fc_delta, sol)) {
                    return sol;
                }
            }
            if (solve_direct_at_cost(T, c, r_prev, r0, cfg, &fc_direct, sol)) {
                return sol;
            }
        }

        return solve_fallback(T, has_prev, t_prev, r_prev, r0, r1, cfg, &fc_direct, &fc_delta);
    }
};

struct PuzzleSolveResult {
    std::string id;
    bool valid = false;
    int total_ops = 0;
    int bank_ops_raw = 0;
    int bank_ops_final = 0;
    int target_ops = 0;
    int n_targets = 0;
    int delta_hits = 0;
    std::array<int, 16> cost_hist{};  // 0..14, 15 = >=15
    D3BuildStats build_stats{};
    double solve_ms = 0.0;
    std::vector<santa2026::Instruction> program;
    std::vector<TargetSolution> per_target;
    std::string verify_error;
};

// Solve a full puzzle with a specific BankPlan & SolveConfig, compact dead bank, and verify in-process!
inline PuzzleSolveResult solve_puzzle_with_bank(
    const santa2026::Puzzle& puzzle,
    const BankPlan& bank,
    const SolveConfig& cfg,
    const D3Table* prebuilt_table = nullptr) {
    using Clock = std::chrono::steady_clock;

    D3Table owned_table;
    const D3Table* tbl_ptr = prebuilt_table;
    if (!tbl_ptr) {
        owned_table.build(bank.vals, static_cast<uint64_t>(puzzle.value_limit), cfg.threads);
        tbl_ptr = &owned_table;
    }
    const D3Table& tbl = *tbl_ptr;

    auto t_solve0 = Clock::now();

    // Sort unique targets ascending (excluding any already present in starting_values or bank!)
    std::vector<uint64_t> unique_targets;
    unique_targets.reserve(puzzle.targets.size());
    for (int64_t t : puzzle.targets) unique_targets.push_back(static_cast<uint64_t>(t));
    std::sort(unique_targets.begin(), unique_targets.end());
    unique_targets.erase(std::unique(unique_targets.begin(), unique_targets.end()), unique_targets.end());

    // Filter out targets already produced during bank build (0 ops!)
    std::vector<uint64_t> todo_targets;
    todo_targets.reserve(unique_targets.size());
    for (uint64_t t : unique_targets) {
        if (tbl.find_bank(t) < 0) todo_targets.push_back(t);
    }

    const int K = static_cast<int>(bank.vals.size());
    const int r_prev = K;
    const int r0 = K + 1;
    const int r1 = (K + 2 < puzzle.registers) ? (K + 2) : -1;

    SolverEngine engine(tbl);
    const std::size_t nt = todo_targets.size();
    std::vector<TargetSolution> sols(nt);

    // Every target k is 100% independent once sorted order is fixed! Solve in parallel!
    #pragma omp parallel for schedule(dynamic, 1) num_threads(cfg.threads)
    for (std::size_t k = 0; k < nt; ++k) {
        const bool has_prev = (k > 0);
        const uint64_t t_prev = has_prev ? todo_targets[k - 1] : 0ULL;
        sols[k] = engine.solve_target(todo_targets[k], has_prev, t_prev, r_prev, r0, r1, cfg);
    }

    // Assemble target ops in sorted order
    std::vector<santa2026::Instruction> all_target_ops;
    int delta_hits = 0;
    std::array<int, 16> hist{};
    for (const auto& s : sols) {
        all_target_ops.insert(all_target_ops.end(), s.ops.begin(), s.ops.end());
        if (s.used_delta) ++delta_hits;
        int bin = std::min(s.cost, 15);
        if (bin >= 0) ++hist[static_cast<std::size_t>(bin)];
    }

    // Compact dead bank registers
    auto final_prog = compact_dead_bank(bank, all_target_ops, puzzle.registers);
    auto vres = santa2026::verify_program(puzzle, final_prog, false);

    PuzzleSolveResult out;
    out.id = puzzle.id;
    out.valid = vres.valid;
    out.total_ops = static_cast<int>(final_prog.size());
    out.bank_ops_raw = static_cast<int>(bank.build_ops.size());
    out.target_ops = static_cast<int>(all_target_ops.size());
    out.bank_ops_final = out.total_ops - out.target_ops;
    out.n_targets = static_cast<int>(unique_targets.size());
    out.delta_hits = delta_hits;
    out.cost_hist = hist;
    out.build_stats = tbl.stats;
    out.solve_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_solve0).count();
    out.program = std::move(final_prog);
    out.per_target = std::move(sols);
    out.verify_error = vres.error;
    return out;
}

}  // namespace d3mitm
