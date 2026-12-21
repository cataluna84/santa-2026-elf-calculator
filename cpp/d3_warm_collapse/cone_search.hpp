#pragma once

#include "d3_table.hpp"
#include "types.hpp"
#include "warm_dag.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace d3wc {

struct ConeSearchConfig {
    std::size_t d3_b_d2_window = 25000;
    std::size_t d3_b_d3_window = 25000;
    std::size_t d3_div_b_window = 25000;
    int max_candidates = 6;
    int num_threads = 4;
};

namespace detail {

inline ReplacementDag make_direct_repl(const D3Table& tbl, TemplateKind kind, const ExprRef& a) {
    ReplacementDag r;
    r.kind = kind;
    r.raw_cost = a.cost();
    r.root_ref = r.emit_expr(tbl, a);
    return r;
}

inline ReplacementDag make_binary_repl(
    const D3Table& tbl,
    TemplateKind kind,
    const ExprRef& a,
    Op op,
    const ExprRef& b,
    uint64_t target) {
    ReplacementDag r;
    r.kind = kind;
    r.raw_cost = a.cost() + b.cost() + 1;
    int ra = r.emit_expr(tbl, a);
    int rb = r.emit_expr(tbl, b);
    r.root_ref = r.add_op(op, ra, rb, target);
    return r;
}

inline ReplacementDag make_affine_repl(
    const D3Table& tbl,
    TemplateKind kind,
    const ExprRef& q,
    Op op1,
    const ExprRef& m,
    uint64_t mid_val,
    Op op2,
    const ExprRef& rem,
    bool rem_first,
    uint64_t target) {
    ReplacementDag r;
    r.kind = kind;
    r.raw_cost = q.cost() + m.cost() + rem.cost() + 2;
    int rq = r.emit_expr(tbl, q);
    int rm = r.emit_expr(tbl, m);
    int rp = r.add_op(op1, rq, rm, mid_val);
    int rr = r.emit_expr(tbl, rem);
    r.root_ref = rem_first ? r.add_op(op2, rr, rp, target) : r.add_op(op2, rp, rr, target);
    return r;
}

}  // namespace detail

// Search ALL low-op replacements for target T = cone.root_val with cost <= max_cost
// (typically max_cost = cone.size() - 1 for strict op wins, or cone.size() when checking tie-breaks).
// forbidden_mask has bit i set if bank index i is NOT in A(u) (0 for custom per-cone tables!).
inline std::vector<ReplacementDag> search_cone_replacements(
    const WarmDag& dag,
    const ConeInfo& cone,
    const D3Table& tbl,
    int max_cost,
    uint64_t forbidden_mask,
    const ConeSearchConfig& cfg) {
    std::vector<ReplacementDag> cands;
    if (max_cost < 0) return cands;
    const uint64_t T = cone.root_val;
    const uint64_t vl = tbl.value_limit;
    const int cap = std::max(1, cfg.max_candidates);

    auto allowed_mask = [&](uint64_t m) noexcept -> bool {
        return (m & forbidden_mask) == 0ULL;
    };

    // Once we have strict-win candidates (cost < cone.size()), we stop escalating to higher cost tiers
    // once we have at least 2 distinct candidates at the cheapest hitting cost (or hit cap).
    auto push_cand = [&](ReplacementDag&& r) {
        if (static_cast<int>(cands.size()) < cap) {
            cands.push_back(std::move(r));
        }
    };
    auto have_enough_strict = [&]() noexcept -> bool {
        int strict_cnt = 0;
        for (const auto& c : cands) {
            if (static_cast<int>(c.nodes.size()) < cone.size()) ++strict_cnt;
        }
        return strict_cnt >= 3 || static_cast<int>(cands.size()) >= cap;
    };

    // ================= COST 0: val(u) already exists in A(u) =================
    for (int nid : cone.avail_nodes) {
        if (dag.vals[static_cast<std::size_t>(nid)] == T) {
            ReplacementDag r;
            r.kind = TemplateKind::A_Dedup;
            r.raw_cost = 0;
            r.root_ref = ReplacementDag::existing_ref(nid);
            push_cand(std::move(r));
            return cands;
        }
    }
    if (max_cost < 1) return cands;

    // ================= COST 1: D1 and exact A(u) op A(u) =================
    {
        int i1 = tbl.find_d1(T);
        if (i1 >= 0 && allowed_mask(tbl.mask_d1(static_cast<uint32_t>(i1)))) {
            push_cand(detail::make_direct_repl(tbl, TemplateKind::D1, {ExprLevel::D1, static_cast<uint32_t>(i1), T}));
        }
        // Also check ALL pairs in A(u) directly (|A(u)| <= 300 -> < 0.05 ms!).
        if (cands.empty()) {
            std::unordered_map<uint64_t, int> val_to_avail;
            val_to_avail.reserve(cone.avail_nodes.size() * 2 + 8);
            for (int nid : cone.avail_nodes) {
                uint64_t v = dag.vals[static_cast<std::size_t>(nid)];
                if (!val_to_avail.count(v)) val_to_avail[v] = nid;
            }
            for (int na : cone.avail_nodes) {
                if (static_cast<int>(cands.size()) >= 2) break;
                uint64_t a = dag.vals[static_cast<std::size_t>(na)];
                // a + b = T
                if (a < T) {
                    auto it = val_to_avail.find(T - a);
                    if (it != val_to_avail.end()) {
                        ReplacementDag r;
                        r.kind = TemplateKind::A_Op_A;
                        r.raw_cost = 1;
                        r.root_ref = r.add_op(Op::Add, ReplacementDag::existing_ref(na), ReplacementDag::existing_ref(it->second), T);
                        push_cand(std::move(r));
                        break;
                    }
                }
                // a - b = T => b = a - T
                if (a > T) {
                    auto it = val_to_avail.find(a - T);
                    if (it != val_to_avail.end()) {
                        ReplacementDag r;
                        r.kind = TemplateKind::A_Op_A;
                        r.raw_cost = 1;
                        r.root_ref = r.add_op(Op::Sub, ReplacementDag::existing_ref(na), ReplacementDag::existing_ref(it->second), T);
                        push_cand(std::move(r));
                        break;
                    }
                }
                // a * b = T
                if (T % a == 0) {
                    auto it = val_to_avail.find(T / a);
                    if (it != val_to_avail.end()) {
                        ReplacementDag r;
                        r.kind = TemplateKind::A_Op_A;
                        r.raw_cost = 1;
                        r.root_ref = r.add_op(Op::Mul, ReplacementDag::existing_ref(na), ReplacementDag::existing_ref(it->second), T);
                        push_cand(std::move(r));
                        break;
                    }
                }
                // a / b = T => a = T * b (check b = a / T)
                if (a >= T && a % T == 0) {
                    auto it = val_to_avail.find(a / T);
                    if (it != val_to_avail.end()) {
                        ReplacementDag r;
                        r.kind = TemplateKind::A_Op_A;
                        r.raw_cost = 1;
                        r.root_ref = r.add_op(Op::Div, ReplacementDag::existing_ref(na), ReplacementDag::existing_ref(it->second), T);
                        push_cand(std::move(r));
                        break;
                    }
                }
            }
        }
    }
    if (have_enough_strict() || max_cost < 2) return cands;

    // ================= COST 2: D2 =================
    {
        int i2 = tbl.find_d2(T);
        if (i2 >= 0 && allowed_mask(tbl.mask_d2(static_cast<uint32_t>(i2)))) {
            push_cand(detail::make_direct_repl(tbl, TemplateKind::D2, {ExprLevel::D2, static_cast<uint32_t>(i2), T}));
        }
    }
    if (have_enough_strict() || max_cost < 3) return cands;

    // ================= COST 3: D3 =================
    if (tbl.has_d3) {
        int64_t i3 = tbl.find_d3(T);
        if (i3 >= 0 && allowed_mask(tbl.mask_d3(static_cast<uint32_t>(i3)))) {
            push_cand(detail::make_direct_repl(tbl, TemplateKind::D3, {ExprLevel::D3, static_cast<uint32_t>(i3), T}));
        }
    }
    if (have_enough_strict() || max_cost < 4) return cands;

    // ================= COST 4: D3 op B, D2 op D1 =================
    {
        const std::size_t nb = tbl.bank_vals.size();
        if (tbl.has_d3) {
            for (std::size_t bi = 0; bi < nb && !have_enough_strict(); ++bi) {
                if (!allowed_mask(1ULL << bi)) continue;
                const uint64_t b = tbl.bank_vals[bi];
                const ExprRef rb{ExprLevel::B, static_cast<uint32_t>(bi), b};
                // D3 + B = T
                if (T > b) {
                    int64_t i3 = tbl.find_d3(T - b);
                    if (i3 >= 0 && allowed_mask(tbl.mask_d3(static_cast<uint32_t>(i3)))) {
                        push_cand(detail::make_binary_repl(tbl, TemplateKind::D3_AddSub_B, {ExprLevel::D3, static_cast<uint32_t>(i3), T - b}, Op::Add, rb, T));
                    }
                }
                // D3 - B = T
                if (static_cast<u128>(T) + b <= vl) {
                    int64_t i3 = tbl.find_d3(T + b);
                    if (i3 >= 0 && allowed_mask(tbl.mask_d3(static_cast<uint32_t>(i3)))) {
                        push_cand(detail::make_binary_repl(tbl, TemplateKind::D3_AddSub_B, {ExprLevel::D3, static_cast<uint32_t>(i3), T + b}, Op::Sub, rb, T));
                    }
                }
                // B - D3 = T
                if (b > T) {
                    int64_t i3 = tbl.find_d3(b - T);
                    if (i3 >= 0 && allowed_mask(tbl.mask_d3(static_cast<uint32_t>(i3)))) {
                        push_cand(detail::make_binary_repl(tbl, TemplateKind::D3_AddSub_B, rb, Op::Sub, {ExprLevel::D3, static_cast<uint32_t>(i3), b - T}, T));
                    }
                }
                // D3 * B = T
                if (T % b == 0) {
                    int64_t i3 = tbl.find_d3(T / b);
                    if (i3 >= 0 && allowed_mask(tbl.mask_d3(static_cast<uint32_t>(i3)))) {
                        push_cand(detail::make_binary_repl(tbl, TemplateKind::D3_Mul_B, {ExprLevel::D3, static_cast<uint32_t>(i3), T / b}, Op::Mul, rb, T));
                    }
                }
                // D3 / B = T
                if (static_cast<u128>(T) * b <= vl) {
                    int64_t i3 = tbl.find_d3(T * b);
                    if (i3 >= 0 && allowed_mask(tbl.mask_d3(static_cast<uint32_t>(i3)))) {
                        push_cand(detail::make_binary_repl(tbl, TemplateKind::D3_Div_B, {ExprLevel::D3, static_cast<uint32_t>(i3), T * b}, Op::Div, rb, T));
                    }
                }
                // B / D3 = T
                if (b >= T && b % T == 0) {
                    int64_t i3 = tbl.find_d3(b / T);
                    if (i3 >= 0 && allowed_mask(tbl.mask_d3(static_cast<uint32_t>(i3)))) {
                        push_cand(detail::make_binary_repl(tbl, TemplateKind::D3_Div_B, rb, Op::Div, {ExprLevel::D3, static_cast<uint32_t>(i3), b / T}, T));
                    }
                }
            }
        }
        // D2 op D1 (cost 4)
        for (std::size_t i = 0; i < tbl.d1.size() && !have_enough_strict(); ++i) {
            if (!allowed_mask(tbl.mask_d1(static_cast<uint32_t>(i)))) continue;
            const uint64_t d1v = tbl.d1[i].val;
            const ExprRef r1{ExprLevel::D1, static_cast<uint32_t>(i), d1v};
            if (T > d1v) {
                int i2 = tbl.find_d2(T - d1v);
                if (i2 >= 0 && allowed_mask(tbl.mask_d2(static_cast<uint32_t>(i2)))) {
                    push_cand(detail::make_binary_repl(tbl, TemplateKind::D2_AddSub_D1, {ExprLevel::D2, static_cast<uint32_t>(i2), T - d1v}, Op::Add, r1, T));
                }
            }
            if (static_cast<u128>(T) + d1v <= vl) {
                int i2 = tbl.find_d2(T + d1v);
                if (i2 >= 0 && allowed_mask(tbl.mask_d2(static_cast<uint32_t>(i2)))) {
                    push_cand(detail::make_binary_repl(tbl, TemplateKind::D2_AddSub_D1, {ExprLevel::D2, static_cast<uint32_t>(i2), T + d1v}, Op::Sub, r1, T));
                }
            }
            if (d1v > T) {
                int i2 = tbl.find_d2(d1v - T);
                if (i2 >= 0 && allowed_mask(tbl.mask_d2(static_cast<uint32_t>(i2)))) {
                    push_cand(detail::make_binary_repl(tbl, TemplateKind::D2_AddSub_D1, r1, Op::Sub, {ExprLevel::D2, static_cast<uint32_t>(i2), d1v - T}, T));
                }
            }
            if (T % d1v == 0) {
                int i2 = tbl.find_d2(T / d1v);
                if (i2 >= 0 && allowed_mask(tbl.mask_d2(static_cast<uint32_t>(i2)))) {
                    push_cand(detail::make_binary_repl(tbl, TemplateKind::D2_MulDiv_D1, {ExprLevel::D2, static_cast<uint32_t>(i2), T / d1v}, Op::Mul, r1, T));
                }
            }
            if (static_cast<u128>(T) * d1v <= vl) {
                int i2 = tbl.find_d2(T * d1v);
                if (i2 >= 0 && allowed_mask(tbl.mask_d2(static_cast<uint32_t>(i2)))) {
                    push_cand(detail::make_binary_repl(tbl, TemplateKind::D2_MulDiv_D1, {ExprLevel::D2, static_cast<uint32_t>(i2), T * d1v}, Op::Div, r1, T));
                }
            }
        }
    }
    if (have_enough_strict() || max_cost < 5) return cands;

    // Precompute divisors of T once for Mul templates (5..7 ops).
    std::vector<uint64_t> divs = factor::enumerate_divisors(T, 2048);

    // ================= COST 5: D2 op D2, D3 op D1, (D3 op B) +- B =================
    {
        // D3 op D1 (cost 5, super fast |D1| ~ 2K)
        if (tbl.has_d3) {
            for (std::size_t i = 0; i < tbl.d1.size() && !have_enough_strict(); ++i) {
                if (!allowed_mask(tbl.mask_d1(static_cast<uint32_t>(i)))) continue;
                const uint64_t d1v = tbl.d1[i].val;
                const ExprRef r1{ExprLevel::D1, static_cast<uint32_t>(i), d1v};
                if (T > d1v) {
                    int64_t i3 = tbl.find_d3(T - d1v);
                    if (i3 >= 0 && allowed_mask(tbl.mask_d3(static_cast<uint32_t>(i3)))) {
                        push_cand(detail::make_binary_repl(tbl, TemplateKind::D3_AddSub_D1, {ExprLevel::D3, static_cast<uint32_t>(i3), T - d1v}, Op::Add, r1, T));
                    }
                }
                if (static_cast<u128>(T) + d1v <= vl) {
                    int64_t i3 = tbl.find_d3(T + d1v);
                    if (i3 >= 0 && allowed_mask(tbl.mask_d3(static_cast<uint32_t>(i3)))) {
                        push_cand(detail::make_binary_repl(tbl, TemplateKind::D3_AddSub_D1, {ExprLevel::D3, static_cast<uint32_t>(i3), T + d1v}, Op::Sub, r1, T));
                    }
                }
                if (d1v > T) {
                    int64_t i3 = tbl.find_d3(d1v - T);
                    if (i3 >= 0 && allowed_mask(tbl.mask_d3(static_cast<uint32_t>(i3)))) {
                        push_cand(detail::make_binary_repl(tbl, TemplateKind::D3_AddSub_D1, r1, Op::Sub, {ExprLevel::D3, static_cast<uint32_t>(i3), d1v - T}, T));
                    }
                }
                if (T % d1v == 0) {
                    int64_t i3 = tbl.find_d3(T / d1v);
                    if (i3 >= 0 && allowed_mask(tbl.mask_d3(static_cast<uint32_t>(i3)))) {
                        push_cand(detail::make_binary_repl(tbl, TemplateKind::D3_MulDiv_D1, {ExprLevel::D3, static_cast<uint32_t>(i3), T / d1v}, Op::Mul, r1, T));
                    }
                }
                if (static_cast<u128>(T) * d1v <= vl) {
                    int64_t i3 = tbl.find_d3(T * d1v);
                    if (i3 >= 0 && allowed_mask(tbl.mask_d3(static_cast<uint32_t>(i3)))) {
                        push_cand(detail::make_binary_repl(tbl, TemplateKind::D3_MulDiv_D1, {ExprLevel::D3, static_cast<uint32_t>(i3), T * d1v}, Op::Div, r1, T));
                    }
                }
            }
        }

        // D2 +- D2 (exact two-pointer over sorted D2!)
        if (!tbl.d2.empty() && !have_enough_strict()) {
            const std::size_t n2 = tbl.d2.size();
            // Sum: d2[lo] + d2[hi] = T
            std::size_t hi = tbl.d2_upper_bound(T > 1 ? T - 1 : 0);
            if (hi > 0) {
                --hi;
                std::size_t lo = 0;
                while (lo <= hi && !have_enough_strict()) {
                    u128 s = static_cast<u128>(tbl.d2[lo].val) + static_cast<u128>(tbl.d2[hi].val);
                    if (s == T) {
                        if (allowed_mask(tbl.mask_d2(static_cast<uint32_t>(lo)) | tbl.mask_d2(static_cast<uint32_t>(hi)))) {
                            push_cand(detail::make_binary_repl(
                                tbl, TemplateKind::D2_AddSub_D2,
                                {ExprLevel::D2, static_cast<uint32_t>(lo), tbl.d2[lo].val},
                                Op::Add,
                                {ExprLevel::D2, static_cast<uint32_t>(hi), tbl.d2[hi].val}, T));
                        }
                        ++lo;
                        if (hi == 0) break;
                        --hi;
                    } else if (s < T) {
                        ++lo;
                    } else {
                        if (hi == 0) break;
                        --hi;
                    }
                }
            }
            // Diff: d2[j] - d2[i] = T
            std::size_t i = 0;
            std::size_t j = tbl.d2_lower_bound(T < vl ? T + 1 : vl);
            while (i < n2 && j < n2 && !have_enough_strict()) {
                u128 want = static_cast<u128>(tbl.d2[i].val) + static_cast<u128>(T);
                if (want > vl) break;
                if (tbl.d2[j].val < want) {
                    ++j;
                } else if (tbl.d2[j].val > want) {
                    ++i;
                } else {
                    if (allowed_mask(tbl.mask_d2(static_cast<uint32_t>(j)) | tbl.mask_d2(static_cast<uint32_t>(i)))) {
                        push_cand(detail::make_binary_repl(
                            tbl, TemplateKind::D2_AddSub_D2,
                            {ExprLevel::D2, static_cast<uint32_t>(j), tbl.d2[j].val},
                            Op::Sub,
                            {ExprLevel::D2, static_cast<uint32_t>(i), tbl.d2[i].val}, T));
                    }
                    ++i;
                    ++j;
                }
            }
        }

        // D2 * D2 (exact via divisors of T) & D2 / D2
        if (!have_enough_strict()) {
            for (uint64_t d : divs) {
                if (d <= 1 || d > T / d) continue;
                int ia = tbl.find_d2(d);
                if (ia < 0 || !allowed_mask(tbl.mask_d2(static_cast<uint32_t>(ia)))) continue;
                int ib = tbl.find_d2(T / d);
                if (ib >= 0 && allowed_mask(tbl.mask_d2(static_cast<uint32_t>(ib)))) {
                    push_cand(detail::make_binary_repl(
                        tbl, TemplateKind::D2_MulDiv_D2,
                        {ExprLevel::D2, static_cast<uint32_t>(ia), d},
                        Op::Mul,
                        {ExprLevel::D2, static_cast<uint32_t>(ib), T / d}, T));
                    if (have_enough_strict()) break;
                }
            }
            const uint64_t max_y = vl / T;
            for (std::size_t i = 0; i < tbl.d2.size() && !have_enough_strict(); ++i) {
                uint64_t y = tbl.d2[i].val;
                if (y > max_y) break;
                if (!allowed_mask(tbl.mask_d2(static_cast<uint32_t>(i)))) continue;
                int ix = tbl.find_d2(T * y);
                if (ix >= 0 && allowed_mask(tbl.mask_d2(static_cast<uint32_t>(ix)))) {
                    push_cand(detail::make_binary_repl(
                        tbl, TemplateKind::D2_MulDiv_D2,
                        {ExprLevel::D2, static_cast<uint32_t>(ix), T * y},
                        Op::Div,
                        {ExprLevel::D2, static_cast<uint32_t>(i), y}, T));
                }
            }
        }

        // (D3 op B) +- B (cost 5)
        if (tbl.has_d3 && !have_enough_strict()) {
            const std::size_t nb = tbl.bank_vals.size();
            for (std::size_t b2 = 0; b2 < nb && !have_enough_strict(); ++b2) {
                if (!allowed_mask(1ULL << b2)) continue;
                const uint64_t v2 = tbl.bank_vals[b2];
                const ExprRef r2{ExprLevel::B, static_cast<uint32_t>(b2), v2};

                // Cases: mid + v2 = T (mid = T - v2), mid - v2 = T (mid = T + v2), v2 - mid = T (mid = v2 - T)
                struct OuterCase { uint64_t mid; Op op2; bool r_first; };
                std::array<OuterCase, 3> ocs{};
                int n_oc = 0;
                if (T > v2) ocs[n_oc++] = {T - v2, Op::Add, false};
                if (static_cast<u128>(T) + v2 <= vl) ocs[n_oc++] = {T + v2, Op::Sub, false};
                if (v2 > T) ocs[n_oc++] = {v2 - T, Op::Sub, true};

                for (int c = 0; c < n_oc && !have_enough_strict(); ++c) {
                    const uint64_t M = ocs[static_cast<std::size_t>(c)].mid;
                    const Op op2 = ocs[static_cast<std::size_t>(c)].op2;
                    const bool rf = ocs[static_cast<std::size_t>(c)].r_first;
                    for (std::size_t b1 = 0; b1 < nb && !have_enough_strict(); ++b1) {
                        if (!allowed_mask(1ULL << b1)) continue;
                        const uint64_t v1 = tbl.bank_vals[b1];
                        const ExprRef r1{ExprLevel::B, static_cast<uint32_t>(b1), v1};
                        // D3 * v1 = M
                        if (v1 > 1 && M % v1 == 0) {
                            int64_t i3 = tbl.find_d3(M / v1);
                            if (i3 >= 0 && allowed_mask(tbl.mask_d3(static_cast<uint32_t>(i3)))) {
                                push_cand(detail::make_affine_repl(
                                    tbl, TemplateKind::D3_OpB_AddSub_B,
                                    {ExprLevel::D3, static_cast<uint32_t>(i3), M / v1}, Op::Mul, r1, M, op2, r2, rf, T));
                            }
                        }
                        // D3 / v1 = M
                        if (v1 > 1 && static_cast<u128>(M) * v1 <= vl) {
                            int64_t i3 = tbl.find_d3(M * v1);
                            if (i3 >= 0 && allowed_mask(tbl.mask_d3(static_cast<uint32_t>(i3)))) {
                                push_cand(detail::make_affine_repl(
                                    tbl, TemplateKind::D3_OpB_AddSub_B,
                                    {ExprLevel::D3, static_cast<uint32_t>(i3), M * v1}, Op::Div, r1, M, op2, r2, rf, T));
                            }
                        }
                        // D3 + v1 = M / D3 - v1 = M
                        if (M > v1) {
                            int64_t i3 = tbl.find_d3(M - v1);
                            if (i3 >= 0 && allowed_mask(tbl.mask_d3(static_cast<uint32_t>(i3)))) {
                                push_cand(detail::make_affine_repl(
                                    tbl, TemplateKind::D3_OpB_AddSub_B,
                                    {ExprLevel::D3, static_cast<uint32_t>(i3), M - v1}, Op::Add, r1, M, op2, r2, rf, T));
                            }
                        }
                        if (static_cast<u128>(M) + v1 <= vl) {
                            int64_t i3 = tbl.find_d3(M + v1);
                            if (i3 >= 0 && allowed_mask(tbl.mask_d3(static_cast<uint32_t>(i3)))) {
                                push_cand(detail::make_affine_repl(
                                    tbl, TemplateKind::D3_OpB_AddSub_B,
                                    {ExprLevel::D3, static_cast<uint32_t>(i3), M + v1}, Op::Sub, r1, M, op2, r2, rf, T));
                            }
                        }
                    }
                }
            }
        }
    }
    if (have_enough_strict() || max_cost < 6) return cands;

    // ================= COST 6: D3 op D2, (D2*B)+-D2, (D3*B)+-D1, (D3/B)+-D1 =================
    if (tbl.has_d3) {
        // D3 +- D2 (100% exact over all D2 entries!)
        const std::size_t n2 = tbl.d2.size();
        for (std::size_t i = 0; i < n2 && !have_enough_strict(); ++i) {
            if (!allowed_mask(tbl.mask_d2(static_cast<uint32_t>(i)))) continue;
            const uint64_t y = tbl.d2[i].val;
            const ExprRef ry{ExprLevel::D2, static_cast<uint32_t>(i), y};
            if (y < T) {
                int64_t i3 = tbl.find_d3(T - y);
                if (i3 >= 0 && allowed_mask(tbl.mask_d3(static_cast<uint32_t>(i3)))) {
                    push_cand(detail::make_binary_repl(tbl, TemplateKind::D3_AddSub_D2, {ExprLevel::D3, static_cast<uint32_t>(i3), T - y}, Op::Add, ry, T));
                }
            }
            if (static_cast<u128>(T) + y <= vl) {
                int64_t i3 = tbl.find_d3(T + y);
                if (i3 >= 0 && allowed_mask(tbl.mask_d3(static_cast<uint32_t>(i3)))) {
                    push_cand(detail::make_binary_repl(tbl, TemplateKind::D3_AddSub_D2, {ExprLevel::D3, static_cast<uint32_t>(i3), T + y}, Op::Sub, ry, T));
                }
            }
            if (y > T) {
                int64_t i3 = tbl.find_d3(y - T);
                if (i3 >= 0 && allowed_mask(tbl.mask_d3(static_cast<uint32_t>(i3)))) {
                    push_cand(detail::make_binary_repl(tbl, TemplateKind::D3_AddSub_D2, ry, Op::Sub, {ExprLevel::D3, static_cast<uint32_t>(i3), y - T}, T));
                }
            }
        }

        // D3 * D2 & D3 / D2
        if (!have_enough_strict()) {
            for (uint64_t d : divs) {
                if (d <= 1 || d == T) continue;
                int i2 = tbl.find_d2(d);
                if (i2 < 0 || !allowed_mask(tbl.mask_d2(static_cast<uint32_t>(i2)))) continue;
                int64_t i3 = tbl.find_d3(T / d);
                if (i3 >= 0 && allowed_mask(tbl.mask_d3(static_cast<uint32_t>(i3)))) {
                    push_cand(detail::make_binary_repl(
                        tbl, TemplateKind::D3_MulDiv_D2,
                        {ExprLevel::D3, static_cast<uint32_t>(i3), T / d},
                        Op::Mul,
                        {ExprLevel::D2, static_cast<uint32_t>(i2), d}, T));
                    if (have_enough_strict()) break;
                }
            }
            const uint64_t max_y = vl / T;
            for (std::size_t i = 0; i < n2 && !have_enough_strict(); ++i) {
                uint64_t y = tbl.d2[i].val;
                if (y > max_y) break;
                if (!allowed_mask(tbl.mask_d2(static_cast<uint32_t>(i)))) continue;
                int64_t i3 = tbl.find_d3(T * y);
                if (i3 >= 0 && allowed_mask(tbl.mask_d3(static_cast<uint32_t>(i3)))) {
                    push_cand(detail::make_binary_repl(
                        tbl, TemplateKind::D3_MulDiv_D2,
                        {ExprLevel::D3, static_cast<uint32_t>(i3), T * y},
                        Op::Div,
                        {ExprLevel::D2, static_cast<uint32_t>(i), y}, T));
                }
            }
        }

        // (D3 * B) +- D1 (cost 6)
        if (!tbl.d1.empty() && !tbl.d3.empty() && !have_enough_strict()) {
            const uint64_t max_d1 = tbl.d1.back().val;
            const std::size_t nb = tbl.bank_vals.size();
            for (std::size_t bi = 0; bi < nb && !have_enough_strict(); ++bi) {
                const uint64_t b = tbl.bank_vals[bi];
                if (b <= 1 || !allowed_mask(1ULL << bi)) continue;
                const ExprRef rb{ExprLevel::B, static_cast<uint32_t>(bi), b};
                uint64_t q_min = (T > max_d1) ? ((T - max_d1 + b - 1) / b) : 1;
                u128 p_hi = std::min<u128>(static_cast<u128>(T) + max_d1, static_cast<u128>(vl));
                uint64_t q_max = static_cast<uint64_t>(p_hi / b);
                if (q_min > q_max) continue;
                std::size_t lo = tbl.d3_lower_bound(q_min);
                std::size_t hi = tbl.d3_upper_bound(q_max);
                if (hi - lo > 40000) {
                    std::size_t mid = tbl.d3_lower_bound(T / b);
                    lo = (mid > 20000) ? (mid - 20000) : 0;
                    hi = std::min(tbl.d3.size(), mid + 20000);
                }
                for (std::size_t idx = lo; idx < hi && !have_enough_strict(); ++idx) {
                    uint64_t q = tbl.d3[idx].val;
                    u128 prod = static_cast<u128>(q) * b;
                    if (prod == 0 || prod > vl || prod == T) continue;
                    uint64_t p_v = static_cast<uint64_t>(prod);
                    uint64_t diff = (p_v > T) ? (p_v - T) : (T - p_v);
                    int i1 = tbl.find_d1(diff);
                    if (i1 >= 0 && allowed_mask(tbl.mask_d3(static_cast<uint32_t>(idx)) | tbl.mask_d1(static_cast<uint32_t>(i1)))) {
                        Op op2 = (p_v > T) ? Op::Sub : Op::Add;
                        push_cand(detail::make_affine_repl(
                            tbl, TemplateKind::D3MulB_AddSub_D1,
                            {ExprLevel::D3, static_cast<uint32_t>(idx), q}, Op::Mul, rb, p_v, op2,
                            {ExprLevel::D1, static_cast<uint32_t>(i1), diff}, false, T));
                    }
                }
            }
        }

        // (D3 / B) +- D1 (cost 6)
        if (!tbl.d1.empty() && !tbl.d3.empty() && !have_enough_strict()) {
            const std::size_t nb = tbl.bank_vals.size();
            for (std::size_t i = 0; i < tbl.d1.size() && !have_enough_strict(); ++i) {
                if (!allowed_mask(tbl.mask_d1(static_cast<uint32_t>(i)))) continue;
                const uint64_t d1v = tbl.d1[i].val;
                const ExprRef r1{ExprLevel::D1, static_cast<uint32_t>(i), d1v};
                struct OC { uint64_t mid; Op op2; bool rf; };
                std::array<OC, 3> ocs{};
                int n_oc = 0;
                if (T > d1v) ocs[n_oc++] = {T - d1v, Op::Add, false};
                if (static_cast<u128>(T) + d1v <= vl) ocs[n_oc++] = {T + d1v, Op::Sub, false};
                if (d1v > T) ocs[n_oc++] = {d1v - T, Op::Sub, true};
                for (int c = 0; c < n_oc && !have_enough_strict(); ++c) {
                    const uint64_t M = ocs[static_cast<std::size_t>(c)].mid;
                    for (std::size_t bi = 0; bi < nb && !have_enough_strict(); ++bi) {
                        const uint64_t b = tbl.bank_vals[bi];
                        if (b <= 1 || !allowed_mask(1ULL << bi)) continue;
                        if (static_cast<u128>(M) * b > vl) continue;
                        int64_t i3 = tbl.find_d3(M * b);
                        if (i3 >= 0 && allowed_mask(tbl.mask_d3(static_cast<uint32_t>(i3)))) {
                            push_cand(detail::make_affine_repl(
                                tbl, TemplateKind::D3DivB_AddSub_D1,
                                {ExprLevel::D3, static_cast<uint32_t>(i3), M * b}, Op::Div,
                                {ExprLevel::B, static_cast<uint32_t>(bi), b}, M,
                                ocs[static_cast<std::size_t>(c)].op2, r1, ocs[static_cast<std::size_t>(c)].rf, T));
                        }
                    }
                }
            }
        }
    }
    if (have_enough_strict() || max_cost < 7) return cands;

    // ================= COST 7: D3 +- D3 (EXACT TWO-POINTER!), D3 */ D3, (D3*B)+-D2, (D3/B)+-D2 =================
    if (tbl.has_d3 && !tbl.d3.empty()) {
        const std::size_t n3 = tbl.d3.size();

        // 7a. D3 + D3 = T (100% EXACT linear two-pointer MITM over sorted D3!)
        {
            std::size_t hi = tbl.d3_upper_bound(T > 1 ? T - 1 : 0);
            if (hi > 0) {
                --hi;
                std::size_t lo = 0;
                while (lo <= hi && !have_enough_strict()) {
                    u128 s = static_cast<u128>(tbl.d3[lo].val) + static_cast<u128>(tbl.d3[hi].val);
                    if (s == T) {
                        if (allowed_mask(tbl.mask_d3(static_cast<uint32_t>(lo)) | tbl.mask_d3(static_cast<uint32_t>(hi)))) {
                            push_cand(detail::make_binary_repl(
                                tbl, TemplateKind::D3_AddSub_D3,
                                {ExprLevel::D3, static_cast<uint32_t>(lo), tbl.d3[lo].val},
                                Op::Add,
                                {ExprLevel::D3, static_cast<uint32_t>(hi), tbl.d3[hi].val}, T));
                        }
                        ++lo;
                        if (hi == 0) break;
                        --hi;
                    } else if (s < T) {
                        ++lo;
                    } else {
                        if (hi == 0) break;
                        --hi;
                    }
                }
            }
        }

        // 7b. D3 - D3 = T (100% EXACT linear two-pointer MITM over sorted D3!)
        if (!have_enough_strict() && T < vl) {
            std::size_t i = 0;
            std::size_t j = tbl.d3_lower_bound(T + 1);
            while (i < n3 && j < n3 && !have_enough_strict()) {
                u128 want = static_cast<u128>(tbl.d3[i].val) + static_cast<u128>(T);
                if (want > vl) break;
                if (tbl.d3[j].val < want) {
                    ++j;
                } else if (tbl.d3[j].val > want) {
                    ++i;
                } else {
                    if (allowed_mask(tbl.mask_d3(static_cast<uint32_t>(j)) | tbl.mask_d3(static_cast<uint32_t>(i)))) {
                        push_cand(detail::make_binary_repl(
                            tbl, TemplateKind::D3_AddSub_D3,
                            {ExprLevel::D3, static_cast<uint32_t>(j), tbl.d3[j].val},
                            Op::Sub,
                            {ExprLevel::D3, static_cast<uint32_t>(i), tbl.d3[i].val}, T));
                    }
                    ++i;
                    ++j;
                }
            }
        }

        // 7c. D3 * D3 (exact via Pollard-Rho divisors) & D3 / D3
        if (!have_enough_strict()) {
            for (uint64_t d : divs) {
                if (d <= 1 || d > T / d) continue;
                int64_t ia = tbl.find_d3(d);
                if (ia < 0 || !allowed_mask(tbl.mask_d3(static_cast<uint32_t>(ia)))) continue;
                int64_t ib = tbl.find_d3(T / d);
                if (ib >= 0 && allowed_mask(tbl.mask_d3(static_cast<uint32_t>(ib)))) {
                    push_cand(detail::make_binary_repl(
                        tbl, TemplateKind::D3_MulDiv_D3,
                        {ExprLevel::D3, static_cast<uint32_t>(ia), d},
                        Op::Mul,
                        {ExprLevel::D3, static_cast<uint32_t>(ib), T / d}, T));
                    if (have_enough_strict()) break;
                }
            }
            const uint64_t max_y = vl / T;
            const std::size_t scan_lim = std::min<std::size_t>(n3, 300000);
            for (std::size_t i = 0; i < scan_lim && !have_enough_strict(); ++i) {
                uint64_t y = tbl.d3[i].val;
                if (y > max_y) break;
                if (!allowed_mask(tbl.mask_d3(static_cast<uint32_t>(i)))) continue;
                int64_t ix = tbl.find_d3(T * y);
                if (ix >= 0 && allowed_mask(tbl.mask_d3(static_cast<uint32_t>(ix)))) {
                    push_cand(detail::make_binary_repl(
                        tbl, TemplateKind::D3_MulDiv_D3,
                        {ExprLevel::D3, static_cast<uint32_t>(ix), T * y},
                        Op::Div,
                        {ExprLevel::D3, static_cast<uint32_t>(i), y}, T));
                }
            }
        }

        // 7d. (D3 * B) +- D2 (sorted-window binary search, OpenMP parallel over B!)
        if (!tbl.d2.empty() && !have_enough_strict()) {
            const uint64_t max_d2 = tbl.d2.back().val;
            const std::size_t nb = tbl.bank_vals.size();
            const int n_thr = std::max(1, cfg.num_threads);
            std::vector<std::vector<ReplacementDag>> tl_hits(static_cast<std::size_t>(n_thr));

#ifdef _OPENMP
#pragma omp parallel for num_threads(n_thr) schedule(dynamic, 1)
#endif
            for (std::size_t bi = 0; bi < nb; ++bi) {
#ifdef _OPENMP
                const int tid = omp_get_thread_num();
#else
                const int tid = 0;
#endif
                if (tl_hits[static_cast<std::size_t>(tid)].size() >= 3) continue;
                const uint64_t b = tbl.bank_vals[bi];
                if (b <= 1 || !allowed_mask(1ULL << bi)) continue;
                const ExprRef rb{ExprLevel::B, static_cast<uint32_t>(bi), b};

                uint64_t q_min = (T > max_d2) ? ((T - max_d2 + b - 1) / b) : 1;
                u128 p_hi = std::min<u128>(static_cast<u128>(T) + max_d2, static_cast<u128>(vl));
                uint64_t q_max = static_cast<uint64_t>(p_hi / b);
                if (q_min > q_max) continue;

                std::size_t lo = tbl.d3_lower_bound(q_min);
                std::size_t hi = tbl.d3_upper_bound(q_max);
                if (hi - lo > 2 * cfg.d3_b_d2_window) {
                    std::size_t mid = tbl.d3_lower_bound(T / b);
                    lo = (mid > cfg.d3_b_d2_window) ? (mid - cfg.d3_b_d2_window) : 0;
                    hi = std::min(n3, mid + cfg.d3_b_d2_window);
                }
                for (std::size_t idx = lo; idx < hi; ++idx) {
                    uint64_t q = tbl.d3[idx].val;
                    u128 prod = static_cast<u128>(q) * b;
                    if (prod == 0 || prod > vl || prod == T) continue;
                    uint64_t pv = static_cast<uint64_t>(prod);
                    uint64_t diff = (pv > T) ? (pv - T) : (T - pv);
                    int i2 = tbl.find_d2(diff);
                    if (i2 >= 0 && allowed_mask(tbl.mask_d3(static_cast<uint32_t>(idx)) | tbl.mask_d2(static_cast<uint32_t>(i2)))) {
                        Op op2 = (pv > T) ? Op::Sub : Op::Add;
                        tl_hits[static_cast<std::size_t>(tid)].push_back(detail::make_affine_repl(
                            tbl, TemplateKind::D3MulB_AddSub_D2,
                            {ExprLevel::D3, static_cast<uint32_t>(idx), q}, Op::Mul, rb, pv, op2,
                            {ExprLevel::D2, static_cast<uint32_t>(i2), diff}, false, T));
                        if (tl_hits[static_cast<std::size_t>(tid)].size() >= 3) break;
                    }
                    if (static_cast<u128>(T) + pv <= max_d2) {
                        int i2r = tbl.find_d2(T + pv);
                        if (i2r >= 0 && allowed_mask(tbl.mask_d3(static_cast<uint32_t>(idx)) | tbl.mask_d2(static_cast<uint32_t>(i2r)))) {
                            tl_hits[static_cast<std::size_t>(tid)].push_back(detail::make_affine_repl(
                                tbl, TemplateKind::D3MulB_AddSub_D2,
                                {ExprLevel::D3, static_cast<uint32_t>(idx), q}, Op::Mul, rb, pv, Op::Sub,
                                {ExprLevel::D2, static_cast<uint32_t>(i2r), T + pv}, true, T));
                            if (tl_hits[static_cast<std::size_t>(tid)].size() >= 3) break;
                        }
                    }
                }
            }
            for (auto& vec : tl_hits) {
                for (auto& r : vec) push_cand(std::move(r));
            }
        }

        // 7e. (D3 / B) +- D2 (sorted-window binary search over q around T * b!)
        if (!tbl.d2.empty() && !have_enough_strict()) {
            const uint64_t max_d2 = tbl.d2.back().val;
            const std::size_t nb = tbl.bank_vals.size();
            const int n_thr = std::max(1, cfg.num_threads);
            std::vector<std::vector<ReplacementDag>> tl_hits(static_cast<std::size_t>(n_thr));

#ifdef _OPENMP
#pragma omp parallel for num_threads(n_thr) schedule(dynamic, 1)
#endif
            for (std::size_t bi = 0; bi < nb; ++bi) {
#ifdef _OPENMP
                const int tid = omp_get_thread_num();
#else
                const int tid = 0;
#endif
                if (tl_hits[static_cast<std::size_t>(tid)].size() >= 3) continue;
                const uint64_t b = tbl.bank_vals[bi];
                if (b <= 1 || !allowed_mask(1ULL << bi)) continue;
                const ExprRef rb{ExprLevel::B, static_cast<uint32_t>(bi), b};

                u128 q_min_128 = (T > max_d2) ? (static_cast<u128>(T - max_d2) * b) : static_cast<u128>(b);
                if (q_min_128 > vl) continue;
                u128 q_max_128 = std::min<u128>(static_cast<u128>(T) + max_d2, static_cast<u128>(vl)) * b;
                uint64_t q_min = static_cast<uint64_t>(q_min_128);
                uint64_t q_max = static_cast<uint64_t>(std::min<u128>(q_max_128, vl));
                if (q_min > q_max) continue;

                std::size_t lo = tbl.d3_lower_bound(q_min);
                std::size_t hi = tbl.d3_upper_bound(q_max);
                if (hi - lo > 2 * cfg.d3_div_b_window) {
                    u128 tb = static_cast<u128>(T) * b;
                    std::size_t mid = (tb <= vl) ? tbl.d3_lower_bound(static_cast<uint64_t>(tb)) : hi;
                    lo = (mid > cfg.d3_div_b_window) ? (mid - cfg.d3_div_b_window) : 0;
                    hi = std::min(n3, mid + cfg.d3_div_b_window);
                }
                for (std::size_t idx = lo; idx < hi; ++idx) {
                    uint64_t q = tbl.d3[idx].val;
                    if (q % b != 0) continue;
                    uint64_t quot = q / b;
                    if (quot == 0 || quot == T) continue;
                    uint64_t diff = (quot > T) ? (quot - T) : (T - quot);
                    int i2 = tbl.find_d2(diff);
                    if (i2 >= 0 && allowed_mask(tbl.mask_d3(static_cast<uint32_t>(idx)) | tbl.mask_d2(static_cast<uint32_t>(i2)))) {
                        Op op2 = (quot > T) ? Op::Sub : Op::Add;
                        tl_hits[static_cast<std::size_t>(tid)].push_back(detail::make_affine_repl(
                            tbl, TemplateKind::D3DivB_AddSub_D2,
                            {ExprLevel::D3, static_cast<uint32_t>(idx), q}, Op::Div, rb, quot, op2,
                            {ExprLevel::D2, static_cast<uint32_t>(i2), diff}, false, T));
                        if (tl_hits[static_cast<std::size_t>(tid)].size() >= 3) break;
                    }
                }
            }
            for (auto& vec : tl_hits) {
                for (auto& r : vec) push_cand(std::move(r));
            }
        }
    }
    if (have_enough_strict() || max_cost < 8) return cands;

    // ================= COST 8: (D3 * B) +- D3, (D3 / B) +- D3 (sorted-window binary search!) =================
    if (tbl.has_d3 && !tbl.d3.empty()) {
        const std::size_t n3 = tbl.d3.size();
        const std::size_t nb = tbl.bank_vals.size();
        const int n_thr = std::max(1, cfg.num_threads);

        // 8a. (D3 * B) +- D3
        {
            std::vector<std::vector<ReplacementDag>> tl_hits(static_cast<std::size_t>(n_thr));
#ifdef _OPENMP
#pragma omp parallel for num_threads(n_thr) schedule(dynamic, 1)
#endif
            for (std::size_t bi = 0; bi < nb; ++bi) {
#ifdef _OPENMP
                const int tid = omp_get_thread_num();
#else
                const int tid = 0;
#endif
                if (tl_hits[static_cast<std::size_t>(tid)].size() >= 3) continue;
                const uint64_t b = tbl.bank_vals[bi];
                if (b <= 1 || !allowed_mask(1ULL << bi)) continue;
                const ExprRef rb{ExprLevel::B, static_cast<uint32_t>(bi), b};

                std::size_t mid = tbl.d3_lower_bound(T / b);
                std::size_t lo = (mid > cfg.d3_b_d3_window) ? (mid - cfg.d3_b_d3_window) : 0;
                std::size_t hi = std::min(n3, mid + cfg.d3_b_d3_window);
                for (std::size_t idx = lo; idx < hi; ++idx) {
                    uint64_t q = tbl.d3[idx].val;
                    u128 prod = static_cast<u128>(q) * b;
                    if (prod == 0 || prod > vl || prod == T) continue;
                    uint64_t pv = static_cast<uint64_t>(prod);
                    uint64_t diff = (pv > T) ? (pv - T) : (T - pv);
                    int64_t i3 = tbl.find_d3(diff);
                    if (i3 >= 0 && allowed_mask(tbl.mask_d3(static_cast<uint32_t>(idx)) | tbl.mask_d3(static_cast<uint32_t>(i3)))) {
                        Op op2 = (pv > T) ? Op::Sub : Op::Add;
                        tl_hits[static_cast<std::size_t>(tid)].push_back(detail::make_affine_repl(
                            tbl, TemplateKind::D3MulB_AddSub_D3,
                            {ExprLevel::D3, static_cast<uint32_t>(idx), q}, Op::Mul, rb, pv, op2,
                            {ExprLevel::D3, static_cast<uint32_t>(i3), diff}, false, T));
                        if (tl_hits[static_cast<std::size_t>(tid)].size() >= 3) break;
                    }
                }
            }
            for (auto& vec : tl_hits) {
                for (auto& r : vec) push_cand(std::move(r));
            }
        }

        // 8b. (D3 / B) +- D3
        if (!have_enough_strict()) {
            std::vector<std::vector<ReplacementDag>> tl_hits(static_cast<std::size_t>(n_thr));
#ifdef _OPENMP
#pragma omp parallel for num_threads(n_thr) schedule(dynamic, 1)
#endif
            for (std::size_t bi = 0; bi < nb; ++bi) {
#ifdef _OPENMP
                const int tid = omp_get_thread_num();
#else
                const int tid = 0;
#endif
                if (tl_hits[static_cast<std::size_t>(tid)].size() >= 3) continue;
                const uint64_t b = tbl.bank_vals[bi];
                if (b <= 1 || !allowed_mask(1ULL << bi)) continue;
                const ExprRef rb{ExprLevel::B, static_cast<uint32_t>(bi), b};

                u128 tb = static_cast<u128>(T) * b;
                std::size_t mid = (tb <= vl) ? tbl.d3_lower_bound(static_cast<uint64_t>(tb)) : n3;
                std::size_t lo = (mid > cfg.d3_div_b_window) ? (mid - cfg.d3_div_b_window) : 0;
                std::size_t hi = std::min(n3, mid + cfg.d3_div_b_window);
                for (std::size_t idx = lo; idx < hi; ++idx) {
                    uint64_t q = tbl.d3[idx].val;
                    if (q % b != 0) continue;
                    uint64_t quot = q / b;
                    if (quot == 0 || quot == T) continue;
                    uint64_t diff = (quot > T) ? (quot - T) : (T - quot);
                    int64_t i3 = tbl.find_d3(diff);
                    if (i3 >= 0 && allowed_mask(tbl.mask_d3(static_cast<uint32_t>(idx)) | tbl.mask_d3(static_cast<uint32_t>(i3)))) {
                        Op op2 = (quot > T) ? Op::Sub : Op::Add;
                        tl_hits[static_cast<std::size_t>(tid)].push_back(detail::make_affine_repl(
                            tbl, TemplateKind::D3DivB_AddSub_D3,
                            {ExprLevel::D3, static_cast<uint32_t>(idx), q}, Op::Div, rb, quot, op2,
                            {ExprLevel::D3, static_cast<uint32_t>(i3), diff}, false, T));
                        if (tl_hits[static_cast<std::size_t>(tid)].size() >= 3) break;
                    }
                }
            }
            for (auto& vec : tl_hits) {
                for (auto& r : vec) push_cand(std::move(r));
            }
        }
    }

    return cands;
}

}  // namespace d3wc
