#pragma once

#include "d3_table.hpp"
#include "types.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace d3rs {

struct TargetSolution {
    bool found = false;
    uint64_t target = 0;
    int cost = 999999;
    std::string template_name;
    std::vector<Instruction> instructions;
    int result_reg = -1;
    // Optional useful intermediate already residing in a scratch register after emission.
    uint64_t bonus_val = 0;
    int bonus_reg = -1;
};

struct SearchParams {
    std::size_t d3_b_d2_window = 30000;   // +- neighbors around T/b for (D3*B)+-D2
    std::size_t d3_b_d3_window = 20000;   // +- neighbors around T/b for (D3*B)+-D3
    std::size_t d3_d1_d2_window = 64;     // +- neighbors around T/m for (D3*D1)+-D2
    std::size_t d3_d1_d3_window = 48;     // +- neighbors around T/m for (D3*D1)+-D3
    int shift_anchors = 4;                // closest bank anchors for B+-(D3+-D2/D3)
    bool enable_factor_templates = true;
};

namespace detail {

// Emit Direct(A) -> s0 (or bank reg if A is in B).
inline TargetSolution build_direct(
    const D3Table& tbl,
    uint64_t target,
    const ExprRef& a,
    const std::vector<int>& scratch,
    const std::string& tname) {
    TargetSolution sol;
    sol.found = true;
    sol.target = target;
    sol.template_name = tname;
    if (a.level == ExprLevel::B) {
        sol.cost = 0;
        sol.result_reg = tbl.bank_regs[a.idx];
        return sol;
    }
    int r = tbl.emit_expr(a, scratch[0], scratch[1], sol.instructions);
    sol.cost = static_cast<int>(sol.instructions.size());
    sol.result_reg = r;
    return sol;
}

// Emit Binary(A op B_expr) -> s0.
inline TargetSolution build_binary(
    const D3Table& tbl,
    uint64_t target,
    const ExprRef& a,
    Op op,
    const ExprRef& b,
    const std::vector<int>& scratch,
    const std::string& tname) {
    TargetSolution sol;
    sol.found = true;
    sol.target = target;
    sol.template_name = tname;
    int rA = tbl.emit_expr(a, scratch[0], scratch[1], sol.instructions);
    int rB = tbl.emit_expr(b, scratch[1], scratch[2], sol.instructions);
    sol.instructions.push_back({op, rA, rB, scratch[0]});
    sol.cost = static_cast<int>(sol.instructions.size());
    sol.result_reg = scratch[0];
    if (rB == scratch[1] && b.val != target && b.val >= 1) {
        sol.bonus_val = b.val;
        sol.bonus_reg = scratch[1];
    }
    return sol;
}

// Emit Affine: if !r_first => (Q op1 M) op2 R; else => R op2 (Q op1 M).
inline TargetSolution build_affine(
    const D3Table& tbl,
    uint64_t target,
    const ExprRef& q,
    Op op1,
    const ExprRef& m,
    Op op2,
    const ExprRef& r,
    bool r_first,
    uint64_t p_val,
    const std::vector<int>& scratch,
    const std::string& tname) {
    TargetSolution sol;
    sol.found = true;
    sol.target = target;
    sol.template_name = tname;
    const int s0 = scratch[0];
    const int s1 = scratch[1];
    const int s2 = scratch[2];
    const int p_reg = (scratch.size() >= 4) ? scratch[3] : s0;

    int rQ = tbl.emit_expr(q, s0, s1, sol.instructions);
    int rM = tbl.emit_expr(m, s1, s2, sol.instructions);
    sol.instructions.push_back({op1, rQ, rM, p_reg});
    int rR = tbl.emit_expr(r, s1, s2, sol.instructions);
    if (!r_first) {
        sol.instructions.push_back({op2, p_reg, rR, s0});
    } else {
        sol.instructions.push_back({op2, rR, p_reg, s0});
    }
    sol.cost = static_cast<int>(sol.instructions.size());
    sol.result_reg = s0;
    if (scratch.size() >= 4 && p_val != target && p_val >= 1) {
        sol.bonus_val = p_val;
        sol.bonus_reg = scratch[3];
    } else if (rR == s1 && r.val != target && r.val >= 1) {
        sol.bonus_val = r.val;
        sol.bonus_reg = s1;
    }
    return sol;
}

// Emit ShiftBinary: anchor_first => B op_outer (X op_inner Y), else (X op_inner Y) op_outer B.
inline TargetSolution build_shift_binary(
    const D3Table& tbl,
    uint64_t target,
    uint32_t b_idx,
    Op op_outer,
    bool anchor_first,
    const ExprRef& x,
    Op op_inner,
    const ExprRef& y,
    uint64_t inner_val,
    const std::vector<int>& scratch,
    const std::string& tname) {
    TargetSolution sol;
    sol.found = true;
    sol.target = target;
    sol.template_name = tname;
    const int s0 = scratch[0];
    const int s1 = scratch[1];
    const int s2 = scratch[2];
    const int inner_reg = (scratch.size() >= 4) ? scratch[3] : s0;

    int rX = tbl.emit_expr(x, s0, s1, sol.instructions);
    int rY = tbl.emit_expr(y, s1, s2, sol.instructions);
    sol.instructions.push_back({op_inner, rX, rY, inner_reg});
    int rB = tbl.bank_regs[b_idx];
    if (anchor_first) {
        sol.instructions.push_back({op_outer, rB, inner_reg, s0});
    } else {
        sol.instructions.push_back({op_outer, inner_reg, rB, s0});
    }
    sol.cost = static_cast<int>(sol.instructions.size());
    sol.result_reg = s0;
    if (scratch.size() >= 4 && inner_val != target && inner_val >= 1) {
        sol.bonus_val = inner_val;
        sol.bonus_reg = scratch[3];
    }
    return sol;
}

// Helper: search X +- Y = V with X in D3 (sorted slice) and Y in table up to max_y_lvl.
// Note: for X + Y = V (X >= Y), X lies in [V/2, V-1]; for X - Y = V, X lies in [V+1, vl].
inline bool find_d3_addsub(
    const D3Table& tbl,
    uint64_t V,
    int max_y_lvl,
    ExprRef& out_x,
    Op& out_op,
    ExprRef& out_y) {
    if (tbl.d3.empty() || V == 0 || V > tbl.value_limit) return false;
    // Case 1: X + Y = V with X in [ceil(V/2), V-1] (at most 1 bit of dynamic range!)
    if (V >= 2) {
        uint64_t lo_v = (V + 1) / 2;
        uint64_t hi_v = V - 1;
        std::size_t i_lo = tbl.d3_lower_bound(lo_v);
        std::size_t i_hi = tbl.d3_upper_bound(hi_v);
        for (std::size_t idx = i_lo; idx < i_hi; ++idx) {
            uint64_t x = tbl.d3[idx].val;
            uint64_t y = V - x;
            ExprRef ry = tbl.find_up_to(y, max_y_lvl);
            if (ry.valid()) {
                out_x = {ExprLevel::D3, static_cast<uint32_t>(idx), x};
                out_op = Op::Add;
                out_y = ry;
                return true;
            }
        }
    }
    // Case 2: X - Y = V => X = V + Y, X in [V+1, value_limit]
    // Cap scan at 2.5M entries from V+1 upward (covers smallest-Y highest-density region).
    if (V < tbl.value_limit) {
        std::size_t i_lo = tbl.d3_lower_bound(V + 1);
        std::size_t i_hi = std::min(tbl.d3.size(), i_lo + 2500000);
        for (std::size_t idx = i_lo; idx < i_hi; ++idx) {
            uint64_t x = tbl.d3[idx].val;
            uint64_t y = x - V;
            ExprRef ry = tbl.find_up_to(y, max_y_lvl);
            if (ry.valid()) {
                out_x = {ExprLevel::D3, static_cast<uint32_t>(idx), x};
                out_op = Op::Sub;
                out_y = ry;
                return true;
            }
        }
    }
    // Case 3: Y - X = V when Y is in D2 and X in D3 (only if max_y_lvl < 3; for max_y_lvl==3 Case 2 covers it)
    if (max_y_lvl < 3 && V < tbl.value_limit) {
        for (std::size_t i = 0; i < tbl.d2.size(); ++i) {
            uint64_t y = tbl.d2[i].val;
            if (y <= V) continue;
            uint64_t x = y - V;
            int64_t ix = tbl.find_d3(x);
            if (ix >= 0) {
                out_x = {ExprLevel::D2, static_cast<uint32_t>(i), y};
                out_op = Op::Sub;
                out_y = {ExprLevel::D3, static_cast<uint32_t>(ix), x};
                return true;
            }
        }
    }
    return false;
}

// Helper: search D2 op D2 = V (Add, Sub, Mul, Div).
inline bool find_d2_d2(
    const D3Table& tbl,
    uint64_t V,
    ExprRef& out_x,
    Op& out_op,
    ExprRef& out_y) {
    if (tbl.d2.empty() || V == 0 || V > tbl.value_limit) return false;
    for (std::size_t i = 0; i < tbl.d2.size(); ++i) {
        uint64_t x = tbl.d2[i].val;
        // x + y = V
        if (x < V) {
            uint64_t y = V - x;
            int iy = tbl.find_d2(y);
            if (iy >= 0) {
                out_x = {ExprLevel::D2, static_cast<uint32_t>(i), x};
                out_op = Op::Add;
                out_y = {ExprLevel::D2, static_cast<uint32_t>(iy), y};
                return true;
            }
        }
        // x - y = V => y = x - V
        if (x > V) {
            uint64_t y = x - V;
            int iy = tbl.find_d2(y);
            if (iy >= 0) {
                out_x = {ExprLevel::D2, static_cast<uint32_t>(i), x};
                out_op = Op::Sub;
                out_y = {ExprLevel::D2, static_cast<uint32_t>(iy), y};
                return true;
            }
        }
        // x * y = V
        if (V % x == 0) {
            uint64_t y = V / x;
            int iy = tbl.find_d2(y);
            if (iy >= 0) {
                out_x = {ExprLevel::D2, static_cast<uint32_t>(i), x};
                out_op = Op::Mul;
                out_y = {ExprLevel::D2, static_cast<uint32_t>(iy), y};
                return true;
            }
        }
        // y / x = V => y = V * x
        u128 prod = static_cast<u128>(V) * static_cast<u128>(x);
        if (prod <= static_cast<u128>(tbl.value_limit)) {
            uint64_t y = static_cast<uint64_t>(prod);
            int iy = tbl.find_d2(y);
            if (iy >= 0) {
                out_x = {ExprLevel::D2, static_cast<uint32_t>(iy), y};
                out_op = Op::Div;
                out_y = {ExprLevel::D2, static_cast<uint32_t>(i), x};
                return true;
            }
        }
    }
    return false;
}

// Helper: search D3 op D2 = V (Add, Sub, Mul, Div) by scanning D2 (fast!).
inline bool find_d3_d2(
    const D3Table& tbl,
    uint64_t V,
    ExprRef& out_x,
    Op& out_op,
    ExprRef& out_y) {
    if (tbl.d2.empty() || tbl.d3.empty() || V == 0 || V > tbl.value_limit) return false;
    for (std::size_t i = 0; i < tbl.d2.size(); ++i) {
        uint64_t d2v = tbl.d2[i].val;
        ExprRef r2{ExprLevel::D2, static_cast<uint32_t>(i), d2v};
        // d3 + d2 = V
        if (d2v < V) {
            int64_t i3 = tbl.find_d3(V - d2v);
            if (i3 >= 0) {
                out_x = {ExprLevel::D3, static_cast<uint32_t>(i3), V - d2v};
                out_op = Op::Add;
                out_y = r2;
                return true;
            }
        }
        // d3 - d2 = V => d3 = V + d2
        u128 sum = static_cast<u128>(V) + static_cast<u128>(d2v);
        if (sum <= static_cast<u128>(tbl.value_limit)) {
            int64_t i3 = tbl.find_d3(static_cast<uint64_t>(sum));
            if (i3 >= 0) {
                out_x = {ExprLevel::D3, static_cast<uint32_t>(i3), static_cast<uint64_t>(sum)};
                out_op = Op::Sub;
                out_y = r2;
                return true;
            }
        }
        // d2 - d3 = V => d3 = d2 - V
        if (d2v > V) {
            int64_t i3 = tbl.find_d3(d2v - V);
            if (i3 >= 0) {
                out_x = r2;
                out_op = Op::Sub;
                out_y = {ExprLevel::D3, static_cast<uint32_t>(i3), d2v - V};
                return true;
            }
        }
        // d3 * d2 = V
        if (V % d2v == 0) {
            int64_t i3 = tbl.find_d3(V / d2v);
            if (i3 >= 0) {
                out_x = {ExprLevel::D3, static_cast<uint32_t>(i3), V / d2v};
                out_op = Op::Mul;
                out_y = r2;
                return true;
            }
        }
        // d3 / d2 = V => d3 = V * d2
        u128 prod = static_cast<u128>(V) * static_cast<u128>(d2v);
        if (prod <= static_cast<u128>(tbl.value_limit)) {
            int64_t i3 = tbl.find_d3(static_cast<uint64_t>(prod));
            if (i3 >= 0) {
                out_x = {ExprLevel::D3, static_cast<uint32_t>(i3), static_cast<uint64_t>(prod)};
                out_op = Op::Div;
                out_y = r2;
                return true;
            }
        }
        // d2 / d3 = V => d3 = d2 / V
        if (d2v >= V && (d2v % V == 0)) {
            int64_t i3 = tbl.find_d3(d2v / V);
            if (i3 >= 0) {
                out_x = r2;
                out_op = Op::Div;
                out_y = {ExprLevel::D3, static_cast<uint32_t>(i3), d2v / V};
                return true;
            }
        }
    }
    return false;
}

// Centered outward probe around idx_c in sorted d3 for (Q * M) +- R = T.
inline bool probe_d3_mul_m_window(
    const D3Table& tbl,
    uint64_t T,
    uint64_t m_val,
    int max_r_lvl,
    std::size_t half_window,
    ExprRef& out_q,
    Op& out_op2,
    ExprRef& out_r,
    bool& out_r_first,
    uint64_t& out_p) {
    if (tbl.d3.empty() || m_val == 0) return false;
    const uint64_t q_center = T / m_val;
    const std::size_t n3 = tbl.d3.size();
    const std::size_t c = tbl.d3_lower_bound(q_center);

    auto test_idx = [&](std::size_t idx) -> bool {
        uint64_t qv = tbl.d3[idx].val;
        u128 prod = static_cast<u128>(qv) * static_cast<u128>(m_val);
        if (prod == 0 || prod > static_cast<u128>(tbl.value_limit)) return false;
        uint64_t P = static_cast<uint64_t>(prod);
        if (P == T) return false;  // exact mul handled at strictly cheaper cost!
        uint64_t R = (T > P) ? (T - P) : (P - T);
        ExprRef rr = tbl.find_up_to(R, max_r_lvl);
        if (!rr.valid()) return false;
        out_q = {ExprLevel::D3, static_cast<uint32_t>(idx), qv};
        out_r = rr;
        out_p = P;
        out_r_first = false;
        out_op2 = (T > P) ? Op::Add : Op::Sub;
        return true;
    };

    for (std::size_t d = 0; d <= half_window; ++d) {
        if (c + d < n3 && test_idx(c + d)) return true;
        if (d > 0 && c >= d && test_idx(c - d)) return true;
    }
    return false;
}

// Centered outward probe around idx_c in sorted d3 for (Q / b) +- R = T.
inline bool probe_d3_div_b_window(
    const D3Table& tbl,
    uint64_t T,
    uint64_t b_val,
    int max_r_lvl,
    std::size_t half_window,
    ExprRef& out_q,
    Op& out_op2,
    ExprRef& out_r,
    bool& out_r_first,
    uint64_t& out_p) {
    if (tbl.d3.empty() || b_val <= 1) return false;
    u128 ideal = static_cast<u128>(T) * static_cast<u128>(b_val);
    uint64_t q_center = ideal > static_cast<u128>(tbl.value_limit)
        ? tbl.value_limit
        : static_cast<uint64_t>(ideal);
    const std::size_t n3 = tbl.d3.size();
    const std::size_t c = tbl.d3_lower_bound(q_center);

    auto test_idx = [&](std::size_t idx) -> bool {
        uint64_t qv = tbl.d3[idx].val;
        if (qv % b_val != 0) return false;
        uint64_t P = qv / b_val;
        if (P == 0 || P == T) return false;
        uint64_t R = (T > P) ? (T - P) : (P - T);
        ExprRef rr = tbl.find_up_to(R, max_r_lvl);
        if (!rr.valid()) return false;
        out_q = {ExprLevel::D3, static_cast<uint32_t>(idx), qv};
        out_r = rr;
        out_p = P;
        out_r_first = false;
        out_op2 = (T > P) ? Op::Add : Op::Sub;
        return true;
    };

    for (std::size_t d = 0; d <= half_window; ++d) {
        if (c + d < n3 && test_idx(c + d)) return true;
        if (d > 0 && c >= d && test_idx(c - d)) return true;
    }
    return false;
}

// Single pass over m in D2 checking T = q * m +- r for q in {T/m, T/m + 1} with exact cost == target_cost.
inline TargetSolution search_d2_quotrem_exact_cost(
    const D3Table& tbl,
    uint64_t T,
    int target_cost,
    const std::vector<int>& scratch) {
    // Cost of (Q * M) +- R where M is D2 (cost 2) is c(Q) + 2 + 1 + c(R) + 1 = c(Q) + c(R) + 4.
    // Exact mul (r == 0) has cost c(Q) + 3 (handled elsewhere).
    const int rem_budget = target_cost - 4;
    if (rem_budget < 0 || rem_budget > 6 || tbl.d2.empty()) return {};

    for (std::size_t i = 0; i < tbl.d2.size(); ++i) {
        uint64_t m = tbl.d2[i].val;
        if (m < 2 || m > T) continue;
        uint64_t q0 = T / m;
        uint64_t r0 = T % m;
        ExprRef rm{ExprLevel::D2, static_cast<uint32_t>(i), m};

        // Branch 1: q0 * m + r0 = T
        if (r0 > 0 && q0 >= 1) {
            ExprRef rq = tbl.find_up_to(q0, std::min(3, rem_budget));
            if (rq.valid()) {
                int r_max = std::min(3, rem_budget - rq.cost());
                ExprRef rr = tbl.find_up_to(r0, r_max);
                if (rr.valid() && rq.cost() + rr.cost() + 4 <= target_cost) {
                    uint64_t P = q0 * m;
                    std::string tn = "(D" + std::to_string(rq.cost()) + "*D2)+D" + std::to_string(rr.cost());
                    return build_affine(tbl, T, rq, Op::Mul, rm, Op::Add, rr, false, P, scratch, tn);
                }
            }
        }
        // Branch 2: (q0 + 1) * m - (m - r0) = T
        if (r0 > 0) {
            uint64_t q1 = q0 + 1;
            u128 P128 = static_cast<u128>(q1) * static_cast<u128>(m);
            if (P128 <= static_cast<u128>(tbl.value_limit)) {
                uint64_t r1 = m - r0;
                ExprRef rq = tbl.find_up_to(q1, std::min(3, rem_budget));
                if (rq.valid()) {
                    int r_max = std::min(3, rem_budget - rq.cost());
                    ExprRef rr = tbl.find_up_to(r1, r_max);
                    if (rr.valid() && rq.cost() + rr.cost() + 4 <= target_cost) {
                        uint64_t P = static_cast<uint64_t>(P128);
                        std::string tn = "(D" + std::to_string(rq.cost()) + "*D2)-D" + std::to_string(rr.cost());
                        return build_affine(tbl, T, rq, Op::Mul, rm, Op::Sub, rr, false, P, scratch, tn);
                    }
                }
            }
        }
    }
    return {};
}

// Factor-based search for (X * Y) +- B = T with exact cost <= target_cost (6, 7, or 8).
inline TargetSolution search_factor_shift_b(
    const D3Table& tbl,
    uint64_t T,
    int target_cost,
    const std::vector<int>& scratch) {
    // Cost of (X * Y) +- B is c(X) + c(Y) + 2.
    const int xy_budget = target_cost - 2;
    if (xy_budget < 2 || xy_budget > 6) return {};

    const std::size_t nb = tbl.bank_vals.size();
    for (std::size_t bi = 0; bi < nb; ++bi) {
        uint64_t bv = tbl.bank_vals[bi];
        ExprRef rb{ExprLevel::B, static_cast<uint32_t>(bi), bv};
        for (int sgn = 0; sgn < 2; ++sgn) {
            uint64_t P = 0;
            Op op2 = Op::Add;
            if (sgn == 0) {
                if (T <= bv) continue;
                P = T - bv;
                op2 = Op::Add;  // P + b = T
            } else {
                u128 s = static_cast<u128>(T) + static_cast<u128>(bv);
                if (s > static_cast<u128>(tbl.value_limit)) continue;
                P = static_cast<uint64_t>(s);
                op2 = Op::Sub;  // P - b = T
            }
            auto divs = factor::enumerate_divisors(P, 512);
            for (uint64_t d : divs) {
                if (d < 2 || d > P / d) continue;
                uint64_t e = P / d;
                ExprRef rx = tbl.find_up_to(d, std::min(3, xy_budget));
                if (!rx.valid()) continue;
                int y_max = std::min(3, xy_budget - rx.cost());
                ExprRef ry = tbl.find_up_to(e, y_max);
                if (ry.valid() && rx.cost() + ry.cost() + 2 <= target_cost) {
                    std::string tn = "(D" + std::to_string(rx.cost()) + "*D" + std::to_string(ry.cost()) + ")+-B";
                    return build_affine(tbl, T, rx, Op::Mul, ry, op2, rb, false, P, scratch, tn);
                }
            }
        }
    }
    return {};
}

// Get indices of the k closest bank values to T (by |T - b|).
inline std::vector<uint32_t> closest_bank_anchors(const D3Table& tbl, uint64_t T, int k) {
    std::vector<std::pair<uint64_t, uint32_t>> dists;
    dists.reserve(tbl.bank_vals.size());
    for (std::size_t i = 0; i < tbl.bank_vals.size(); ++i) {
        uint64_t b = tbl.bank_vals[i];
        if (b == T) continue;
        uint64_t diff = (T > b) ? (T - b) : (b - T);
        dists.emplace_back(diff, static_cast<uint32_t>(i));
    }
    std::sort(dists.begin(), dists.end());
    std::vector<uint32_t> out;
    for (int i = 0; i < k && i < static_cast<int>(dists.size()); ++i) {
        out.push_back(dists[static_cast<std::size_t>(i)].second);
    }
    return out;
}

}  // namespace detail

// Search for a solution to target T at EXACT cost tier `tier` (0..10).
// Assumes tiers < tier were already checked and did not hit!
inline TargetSolution search_target_at_cost(
    const D3Table& tbl,
    uint64_t T,
    int tier,
    const std::vector<int>& scratch,
    const SearchParams& params) {
    // --- Tiers 0..3: Direct lookup in B, D1, D2, D3 ---
    if (tier <= 3) {
        ExprRef ref = tbl.find_up_to(T, tier);
        if (ref.valid() && ref.cost() == tier) {
            static const char* names[4] = {"B", "D1", "D2", "D3"};
            return detail::build_direct(tbl, T, ref, scratch, names[tier]);
        }
        return {};
    }

    // --- Tier 4: D3 op B ---
    if (tier == 4) {
        for (std::size_t bi = 0; bi < tbl.bank_vals.size(); ++bi) {
            uint64_t b = tbl.bank_vals[bi];
            ExprRef rb{ExprLevel::B, static_cast<uint32_t>(bi), b};
            // d3 + b = T
            if (T > b) {
                int64_t i3 = tbl.find_d3(T - b);
                if (i3 >= 0) {
                    return detail::build_binary(tbl, T, {ExprLevel::D3, static_cast<uint32_t>(i3), T - b}, Op::Add, rb, scratch, "D3+-B");
                }
            }
            // d3 - b = T
            u128 sum = static_cast<u128>(T) + static_cast<u128>(b);
            if (sum <= static_cast<u128>(tbl.value_limit)) {
                int64_t i3 = tbl.find_d3(static_cast<uint64_t>(sum));
                if (i3 >= 0) {
                    return detail::build_binary(tbl, T, {ExprLevel::D3, static_cast<uint32_t>(i3), static_cast<uint64_t>(sum)}, Op::Sub, rb, scratch, "D3+-B");
                }
            }
            // b - d3 = T
            if (b > T) {
                int64_t i3 = tbl.find_d3(b - T);
                if (i3 >= 0) {
                    return detail::build_binary(tbl, T, rb, Op::Sub, {ExprLevel::D3, static_cast<uint32_t>(i3), b - T}, scratch, "D3+-B");
                }
            }
            // d3 * b = T
            if (T % b == 0) {
                int64_t i3 = tbl.find_d3(T / b);
                if (i3 >= 0) {
                    return detail::build_binary(tbl, T, {ExprLevel::D3, static_cast<uint32_t>(i3), T / b}, Op::Mul, rb, scratch, "D3*B");
                }
            }
            // d3 / b = T
            u128 prod = static_cast<u128>(T) * static_cast<u128>(b);
            if (prod <= static_cast<u128>(tbl.value_limit)) {
                int64_t i3 = tbl.find_d3(static_cast<uint64_t>(prod));
                if (i3 >= 0) {
                    return detail::build_binary(tbl, T, {ExprLevel::D3, static_cast<uint32_t>(i3), static_cast<uint64_t>(prod)}, Op::Div, rb, scratch, "D3/B");
                }
            }
        }
        return {};
    }

    // --- Tier 5: D3 op D1, D2 op D2 ---
    if (tier == 5) {
        // D3 op D1
        for (std::size_t i = 0; i < tbl.d1.size(); ++i) {
            uint64_t v1 = tbl.d1[i].val;
            ExprRef r1{ExprLevel::D1, static_cast<uint32_t>(i), v1};
            if (T > v1) {
                int64_t i3 = tbl.find_d3(T - v1);
                if (i3 >= 0) {
                    return detail::build_binary(tbl, T, {ExprLevel::D3, static_cast<uint32_t>(i3), T - v1}, Op::Add, r1, scratch, "D3+-D1");
                }
            }
            u128 sum = static_cast<u128>(T) + static_cast<u128>(v1);
            if (sum <= static_cast<u128>(tbl.value_limit)) {
                int64_t i3 = tbl.find_d3(static_cast<uint64_t>(sum));
                if (i3 >= 0) {
                    return detail::build_binary(tbl, T, {ExprLevel::D3, static_cast<uint32_t>(i3), static_cast<uint64_t>(sum)}, Op::Sub, r1, scratch, "D3+-D1");
                }
            }
            if (v1 > T) {
                int64_t i3 = tbl.find_d3(v1 - T);
                if (i3 >= 0) {
                    return detail::build_binary(tbl, T, r1, Op::Sub, {ExprLevel::D3, static_cast<uint32_t>(i3), v1 - T}, scratch, "D3+-D1");
                }
            }
            if (T % v1 == 0) {
                int64_t i3 = tbl.find_d3(T / v1);
                if (i3 >= 0) {
                    return detail::build_binary(tbl, T, {ExprLevel::D3, static_cast<uint32_t>(i3), T / v1}, Op::Mul, r1, scratch, "D3*D1");
                }
            }
            u128 prod = static_cast<u128>(T) * static_cast<u128>(v1);
            if (prod <= static_cast<u128>(tbl.value_limit)) {
                int64_t i3 = tbl.find_d3(static_cast<uint64_t>(prod));
                if (i3 >= 0) {
                    return detail::build_binary(tbl, T, {ExprLevel::D3, static_cast<uint32_t>(i3), static_cast<uint64_t>(prod)}, Op::Div, r1, scratch, "D3/D1");
                }
            }
        }
        // D2 op D2
        ExprRef rx, ry;
        Op op = Op::Add;
        if (detail::find_d2_d2(tbl, T, rx, op, ry)) {
            std::string tn = (op == Op::Mul) ? "D2*D2" : (op == Op::Div ? "D2/D2" : "D2+-D2");
            return detail::build_binary(tbl, T, rx, op, ry, scratch, tn);
        }
        // (D1 * D2) +- B (cost 5)
        auto s5 = detail::search_d2_quotrem_exact_cost(tbl, T, 5, scratch);
        if (s5.found) return s5;
        return {};
    }

    // --- Tier 6: D3 op D2, B +- (D2 +- D2), (D2*D2)+-B / (D1*D2)+-D1 ---
    if (tier == 6) {
        ExprRef rx, ry;
        Op op = Op::Add;
        if (detail::find_d3_d2(tbl, T, rx, op, ry)) {
            std::string tn = (op == Op::Mul) ? "D3*D2" : (op == Op::Div ? "D3/D2" : "D3+-D2");
            return detail::build_binary(tbl, T, rx, op, ry, scratch, tn);
        }
        // (D2 * D2) +- B and (D1 * D2) +- D1 via fast D2 quotrem pass
        auto s6 = detail::search_d2_quotrem_exact_cost(tbl, T, 6, scratch);
        if (s6.found) return s6;

        // B +- (D2 op D2) on closest bank anchors
        auto anchors = detail::closest_bank_anchors(tbl, T, params.shift_anchors);
        for (uint32_t bi : anchors) {
            uint64_t bv = tbl.bank_vals[bi];
            uint64_t delta = (T > bv) ? (T - bv) : (bv - T);
            if (detail::find_d2_d2(tbl, delta, rx, op, ry)) {
                Op op_outer = (T > bv) ? Op::Add : Op::Sub;
                return detail::build_shift_binary(tbl, T, bi, op_outer, true, rx, op, ry, delta, scratch, "B+-(D2opD2)");
            }
        }

        if (params.enable_factor_templates) {
            auto sf = detail::search_factor_shift_b(tbl, T, 6, scratch);
            if (sf.found) return sf;
        }
        return {};
    }

    // --- Tier 7: D3 +- D3, D3 * D3, (D3 * B) +- D2, (D3 / B) +- D2, B +- (D3 op D2), (D3*D2)+-B / (D2*D2)+-D1 ---
    if (tier == 7) {
        ExprRef rx, ry;
        Op op = Op::Add;
        // 7a. D3 +- D3 (exact full sorted-slice scan!)
        if (detail::find_d3_addsub(tbl, T, 3, rx, op, ry)) {
            return detail::build_binary(tbl, T, rx, op, ry, scratch, "D3+-D3");
        }
        // 7b. D3 * D3 (exact factorization!)
        if (params.enable_factor_templates) {
            auto divs = factor::enumerate_divisors(T, 1024);
            for (uint64_t d : divs) {
                if (d < 2 || d > T / d) continue;
                int64_t i1 = tbl.find_d3(d);
                if (i1 < 0) continue;
                int64_t i2 = tbl.find_d3(T / d);
                if (i2 >= 0) {
                    return detail::build_binary(
                        tbl, T,
                        {ExprLevel::D3, static_cast<uint32_t>(i1), d},
                        Op::Mul,
                        {ExprLevel::D3, static_cast<uint32_t>(i2), T / d},
                        scratch, "D3*D3");
                }
            }
        }
        // 7c. Fast D2 quotrem pass for cost 7: (D3*D2)+-B, (D2*D2)+-D1, (D1*D2)+-D2
        auto s7 = detail::search_d2_quotrem_exact_cost(tbl, T, 7, scratch);
        if (s7.found) return s7;

        // 7d. (D3 * B) +- D2 (sorted-window centered probe around T/b)
        for (std::size_t bi = 0; bi < tbl.bank_vals.size(); ++bi) {
            uint64_t bv = tbl.bank_vals[bi];
            if (bv <= 1) continue;
            ExprRef rq, rr;
            Op op2 = Op::Add;
            bool r_first = false;
            uint64_t P = 0;
            if (detail::probe_d3_mul_m_window(tbl, T, bv, 2, params.d3_b_d2_window, rq, op2, rr, r_first, P)) {
                ExprRef rb{ExprLevel::B, static_cast<uint32_t>(bi), bv};
                return detail::build_affine(tbl, T, rq, Op::Mul, rb, op2, rr, r_first, P, scratch, "(D3*B)+-D2");
            }
        }

        // 7e. (D3 / B) +- D2 (sorted-window centered probe around T*b)
        for (std::size_t bi = 0; bi < tbl.bank_vals.size(); ++bi) {
            uint64_t bv = tbl.bank_vals[bi];
            if (bv <= 1) continue;
            if (static_cast<u128>(T) * static_cast<u128>(bv) > static_cast<u128>(tbl.value_limit) * 2) continue;
            ExprRef rq, rr;
            Op op2 = Op::Add;
            bool r_first = false;
            uint64_t P = 0;
            if (detail::probe_d3_div_b_window(tbl, T, bv, 2, params.d3_b_d2_window, rq, op2, rr, r_first, P)) {
                ExprRef rb{ExprLevel::B, static_cast<uint32_t>(bi), bv};
                return detail::build_affine(tbl, T, rq, Op::Div, rb, op2, rr, r_first, P, scratch, "(D3/B)+-D2");
            }
        }

        // 7f. B +- (D3 op D2) on closest bank anchors (rolling target synergy!)
        auto anchors = detail::closest_bank_anchors(tbl, T, params.shift_anchors);
        for (uint32_t bi : anchors) {
            uint64_t bv = tbl.bank_vals[bi];
            uint64_t delta = (T > bv) ? (T - bv) : (bv - T);
            if (detail::find_d3_d2(tbl, delta, rx, op, ry)) {
                Op op_outer = (T > bv) ? Op::Add : Op::Sub;
                return detail::build_shift_binary(tbl, T, bi, op_outer, true, rx, op, ry, delta, scratch, "B+-(D3opD2)");
            }
        }

        // 7g. Factor-based (D3 * D2) +- B
        if (params.enable_factor_templates) {
            auto sf = detail::search_factor_shift_b(tbl, T, 7, scratch);
            if (sf.found) return sf;
        }
        return {};
    }

    // --- Tier 8: (D3 * B) +- D3, (D3 / B) +- D3, (D3 * D1) +- D2, (D3 * D2) +- D1, (D2 * D2) +- D2, B +- (D3 +- D3), (D3*D3)+-B ---
    if (tier == 8) {
        // 8a. Fast D2 quotrem pass for cost 8: (D3*D2)+-D1, (D2*D2)+-D2, (D1*D2)+-D3
        auto s8 = detail::search_d2_quotrem_exact_cost(tbl, T, 8, scratch);
        if (s8.found) return s8;

        // 8b. (D3 * B) +- D3 (sorted-window centered probe around T/b)
        for (std::size_t bi = 0; bi < tbl.bank_vals.size(); ++bi) {
            uint64_t bv = tbl.bank_vals[bi];
            if (bv <= 1) continue;
            ExprRef rq, rr;
            Op op2 = Op::Add;
            bool r_first = false;
            uint64_t P = 0;
            if (detail::probe_d3_mul_m_window(tbl, T, bv, 3, params.d3_b_d3_window, rq, op2, rr, r_first, P)) {
                ExprRef rb{ExprLevel::B, static_cast<uint32_t>(bi), bv};
                return detail::build_affine(tbl, T, rq, Op::Mul, rb, op2, rr, r_first, P, scratch, "(D3*B)+-D3");
            }
        }

        // 8c. (D3 / B) +- D3
        for (std::size_t bi = 0; bi < tbl.bank_vals.size(); ++bi) {
            uint64_t bv = tbl.bank_vals[bi];
            if (bv <= 1) continue;
            if (static_cast<u128>(T) * static_cast<u128>(bv) > static_cast<u128>(tbl.value_limit) * 2) continue;
            ExprRef rq, rr;
            Op op2 = Op::Add;
            bool r_first = false;
            uint64_t P = 0;
            if (detail::probe_d3_div_b_window(tbl, T, bv, 3, params.d3_b_d3_window, rq, op2, rr, r_first, P)) {
                ExprRef rb{ExprLevel::B, static_cast<uint32_t>(bi), bv};
                return detail::build_affine(tbl, T, rq, Op::Div, rb, op2, rr, r_first, P, scratch, "(D3/B)+-D3");
            }
        }

        // 8d. (D3 * D1) +- D2 (small centered window around T/m for all m in D1)
        for (std::size_t i = 0; i < tbl.d1.size(); ++i) {
            uint64_t mv = tbl.d1[i].val;
            if (mv <= 1 || mv > T) continue;
            ExprRef rq, rr;
            Op op2 = Op::Add;
            bool r_first = false;
            uint64_t P = 0;
            if (detail::probe_d3_mul_m_window(tbl, T, mv, 2, params.d3_d1_d2_window, rq, op2, rr, r_first, P)) {
                ExprRef rm{ExprLevel::D1, static_cast<uint32_t>(i), mv};
                return detail::build_affine(tbl, T, rq, Op::Mul, rm, op2, rr, r_first, P, scratch, "(D3*D1)+-D2");
            }
        }

        // 8e. B +- (D3 +- D3) on closest bank anchors
        auto anchors = detail::closest_bank_anchors(tbl, T, params.shift_anchors);
        for (uint32_t bi : anchors) {
            uint64_t bv = tbl.bank_vals[bi];
            uint64_t delta = (T > bv) ? (T - bv) : (bv - T);
            ExprRef rx, ry;
            Op op = Op::Add;
            if (detail::find_d3_addsub(tbl, delta, 3, rx, op, ry)) {
                Op op_outer = (T > bv) ? Op::Add : Op::Sub;
                return detail::build_shift_binary(tbl, T, bi, op_outer, true, rx, op, ry, delta, scratch, "B+-(D3+-D3)");
            }
        }

        // 8f. Factor-based (D3 * D3) +- B
        if (params.enable_factor_templates) {
            auto sf = detail::search_factor_shift_b(tbl, T, 8, scratch);
            if (sf.found) return sf;
        }
        return {};
    }

    // --- Tier 9: (D3 * D1) +- D3, (D3 * D2) +- D2, (D2 * D2) +- D3 ---
    if (tier == 9) {
        // 9a. Fast D2 quotrem pass for cost 9: (D3*D2)+-D2, (D2*D2)+-D3
        auto s9 = detail::search_d2_quotrem_exact_cost(tbl, T, 9, scratch);
        if (s9.found) return s9;

        // 9b. (D3 * D1) +- D3 (centered window around T/m for all m in D1!)
        for (std::size_t i = 0; i < tbl.d1.size(); ++i) {
            uint64_t mv = tbl.d1[i].val;
            if (mv <= 1 || mv > T) continue;
            ExprRef rq, rr;
            Op op2 = Op::Add;
            bool r_first = false;
            uint64_t P = 0;
            if (detail::probe_d3_mul_m_window(tbl, T, mv, 3, params.d3_d1_d3_window, rq, op2, rr, r_first, P)) {
                ExprRef rm{ExprLevel::D1, static_cast<uint32_t>(i), mv};
                return detail::build_affine(tbl, T, rq, Op::Mul, rm, op2, rr, r_first, P, scratch, "(D3*D1)+-D3");
            }
        }
        return {};
    }

    // --- Tier 10: (D3 * D2) +- D3 ---
    if (tier == 10) {
        auto s10 = detail::search_d2_quotrem_exact_cost(tbl, T, 10, scratch);
        if (s10.found) return s10;
        return {};
    }

    return {};
}

// Guaranteed valid Horner-D3 fallback (always succeeds when 1 and 2 are in B, or via binary fallback).
// Uses at most 3 scratch registers (scratch[0], scratch[1], scratch[2]).
inline TargetSolution solve_horner_d3_fallback(
    const D3Table& tbl,
    uint64_t T,
    const std::vector<int>& scratch) {
    struct Step {
        uint32_t b_idx = 0;
        bool is_add = true;
        ExprRef rem;
    };

    std::vector<Step> steps;
    uint64_t cur = T;
    ExprRef base;

    for (int guard = 0; guard < 128; ++guard) {
        ExprRef direct = tbl.find_up_to(cur, 3);
        if (direct.valid()) {
            base = direct;
            break;
        }
        // Choose the bank divisor b >= 2 that gives the largest bit reduction
        // with a valid remainder r in {0} U B U D1 U D2 U D3.
        int best_score = -1000000;
        bool found_step = false;
        Step best_step{};
        uint64_t best_next = cur;

        for (std::size_t bi = 0; bi < tbl.bank_vals.size(); ++bi) {
            uint64_t b = tbl.bank_vals[bi];
            if (b < 2 || b > cur) continue;
            uint64_t q0 = cur / b;
            uint64_t r0 = cur % b;
            if (q0 >= 1) {
                if (r0 == 0) {
                    int score = bit_len(b) * 100 + 40;
                    if (tbl.find_up_to(q0, 3).valid()) score += 5000;
                    if (score > best_score) {
                        best_score = score;
                        found_step = true;
                        best_step = {static_cast<uint32_t>(bi), true, {}};
                        best_next = q0;
                    }
                } else {
                    ExprRef rr = tbl.find_up_to(r0, 3);
                    if (rr.valid()) {
                        int score = bit_len(b) * 100 - rr.cost() * 35;
                        if (tbl.find_up_to(q0, 3).valid()) score += 5000 - tbl.find_up_to(q0, 3).cost() * 35;
                        if (score > best_score) {
                            best_score = score;
                            found_step = true;
                            best_step = {static_cast<uint32_t>(bi), true, rr};
                            best_next = q0;
                        }
                    }
                }
            }
            // Also try rounded-up (q0 + 1) * b - (b - r0) = cur when (q0+1)*b <= value_limit.
            if (r0 > 0) {
                uint64_t q1 = q0 + 1;
                uint64_t r1 = b - r0;
                if (q1 < cur && static_cast<u128>(q1) * static_cast<u128>(b) <= static_cast<u128>(tbl.value_limit)) {
                    ExprRef rr = tbl.find_up_to(r1, 3);
                    if (rr.valid()) {
                        int score = bit_len(b) * 100 - rr.cost() * 35;
                        if (tbl.find_up_to(q1, 3).valid()) score += 5000 - tbl.find_up_to(q1, 3).cost() * 35;
                        if (score > best_score) {
                            best_score = score;
                            found_step = true;
                            best_step = {static_cast<uint32_t>(bi), false, rr};
                            best_next = q1;
                        }
                    }
                }
            }
        }

        if (!found_step) {
            // Emergency fallback: subtract largest bank value < cur.
            uint64_t best_b = 0;
            uint32_t best_bi = 0;
            for (std::size_t bi = 0; bi < tbl.bank_vals.size(); ++bi) {
                if (tbl.bank_vals[bi] < cur && tbl.bank_vals[bi] > best_b) {
                    best_b = tbl.bank_vals[bi];
                    best_bi = static_cast<uint32_t>(bi);
                }
            }
            if (best_b == 0) break;
            // Not using mul here — emit as cur = (cur - best_b) + best_b via b=1!
            int bi1 = tbl.find_bank(1);
            if (bi1 < 0) break;
            steps.push_back({static_cast<uint32_t>(bi1), true, {ExprLevel::B, best_bi, best_b}});
            cur -= best_b;
            continue;
        }

        steps.push_back(best_step);
        cur = best_next;
    }

    TargetSolution sol;
    if (!base.valid()) return sol;
    sol.found = true;
    sol.target = T;
    sol.template_name = "horner_d3";
    const int s0 = scratch[0];
    const int s1 = scratch[1];
    const int s2 = scratch[2];

    int cur_r = tbl.emit_expr(base, s0, s1, sol.instructions);
    for (int idx = static_cast<int>(steps.size()) - 1; idx >= 0; --idx) {
        const auto& st = steps[static_cast<std::size_t>(idx)];
        int br = tbl.bank_regs[st.b_idx];
        if (tbl.bank_vals[st.b_idx] != 1) {
            sol.instructions.push_back({Op::Mul, cur_r, br, s0});
            cur_r = s0;
        }
        if (st.rem.valid()) {
            int rRem = tbl.emit_expr(st.rem, s1, s2, sol.instructions);
            sol.instructions.push_back({st.is_add ? Op::Add : Op::Sub, cur_r, rRem, s0});
            cur_r = s0;
        }
    }
    sol.cost = static_cast<int>(sol.instructions.size());
    sol.result_reg = cur_r;
    return sol;
}

}  // namespace d3rs
