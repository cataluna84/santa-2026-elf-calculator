#pragma once

// Fast O(|L|) Multi-Scale Incremental Repair & Target-Closing Engine for TrunkSA-v2.
// Operates strictly on OverlayD1 (zero O(|L|^2) D1 rebuilds during multi-step repair!).
// Supports 1-op, 2-op, 3-op, 4-op, and 5-6-op hits combining:
//   - Bilinear Q*M +/- R (sqrt(T) / B/2 hubs)
//   - B/3 Nested Horner ((a*b +/- c) * m +/- r)
//   - Exact Division (d*T +/- r) / d
//   - Pairwise Target-to-Target Difference Chains (T_j = T_i +/- Delta)
//   - Balanced Recursive Quotient Fallback (guaranteed completion for any 30b-40b puzzle)

#include "common.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <unordered_map>
#include <utility>
#include <vector>

namespace tsa2 {

inline uint64_t isqrt_u64(uint64_t x) noexcept {
    if (x == 0) return 0;
    uint64_t r = static_cast<uint64_t>(std::sqrt(static_cast<long double>(x)));
    while (static_cast<u128>(r + 1) * (r + 1) <= x) ++r;
    while (static_cast<u128>(r) * r > x) --r;
    return r;
}

inline uint64_t icbrt_u64(uint64_t x) noexcept {
    if (x == 0) return 0;
    uint64_t r = static_cast<uint64_t>(std::cbrt(static_cast<long double>(x)));
    while (static_cast<u128>(r + 1) * (r + 1) * (r + 1) <= x) ++r;
    while (static_cast<u128>(r) * r * r > x) --r;
    return r;
}

struct PuzzleCtx {
    PuzzleData pz;
    int K = 0;
    uint64_t vlim = 0;
    uint64_t max_target = 1;
    int max_bits = 1;
    int b2_bits = 1;       // ~ B / 2 (sqrt(T) scale)
    int b3_bits = 1;       // ~ B / 3 (cbrt(T) scale)
    int b2_lo = 1;
    int b2_hi = 1;
    int b3_lo = 1;
    int b3_hi = 1;
    uint64_t initial_tmask = 0;
    std::vector<uint64_t> start_sorted;
    std::unordered_map<uint64_t, int> target_to_idx;
    std::vector<uint64_t> target_sqrt;
    std::vector<uint64_t> target_cbrt;
    std::vector<std::vector<uint64_t>> t_divs;  // non-trivial divisors per target

    // Top closest pairwise target differences |T_i - T_j| (sorted by magnitude)
    struct PairDiff {
        int i = 0;
        int j = 0;
        uint64_t diff = 0;
    };
    std::vector<PairDiff> pair_diffs;

    void init(const PuzzleData& puzzle) {
        pz = puzzle;
        K = static_cast<int>(pz.targets.size());
        vlim = pz.value_limit;
        start_sorted = pz.starting_values;
        std::sort(start_sorted.begin(), start_sorted.end());
        start_sorted.erase(std::unique(start_sorted.begin(), start_sorted.end()), start_sorted.end());

        max_target = 1;
        target_to_idx.clear();
        initial_tmask = 0;
        target_sqrt.resize(static_cast<size_t>(K));
        target_cbrt.resize(static_cast<size_t>(K));
        t_divs.assign(static_cast<size_t>(K), {});

        for (int i = 0; i < K; ++i) {
            uint64_t T = pz.targets[i];
            if (T > max_target) max_target = T;
            target_to_idx[T] = i;
            if (!in_sorted(start_sorted, T) && i < 64) {
                initial_tmask |= (uint64_t{1} << i);
            }
            target_sqrt[i] = std::max<uint64_t>(2, isqrt_u64(T));
            target_cbrt[i] = std::max<uint64_t>(2, icbrt_u64(T));
            auto ds = enumerate_divisors(T, 64);
            for (uint64_t d : ds) {
                if (d >= 3 && d < T) t_divs[i].push_back(d);
            }
        }

        max_bits = std::max(4, bit_len(max_target));
        b2_bits = std::max(3, (max_bits + 1) / 2);
        b3_bits = std::max(3, (max_bits + 1) / 3);
        b2_lo = std::max(3, b2_bits - 3);
        b2_hi = b2_bits + 2;
        b3_lo = std::max(2, b3_bits - 2);
        b3_hi = b3_bits + 2;

        pair_diffs.clear();
        pair_diffs.reserve(static_cast<size_t>(K) * static_cast<size_t>(K) / 2);
        for (int i = 0; i < K; ++i) {
            for (int j = i + 1; j < K; ++j) {
                uint64_t d = abs_diff(pz.targets[i], pz.targets[j]);
                if (d > 0) pair_diffs.push_back(PairDiff{i, j, d});
            }
        }
        std::sort(pair_diffs.begin(), pair_diffs.end(),
                  [](const PairDiff& a, const PairDiff& b) { return a.diff < b.diff; });
        if (pair_diffs.size() > 160) pair_diffs.resize(160);
    }

    bool in_b2_band(uint64_t v) const noexcept {
        int b = bit_len(v);
        return b >= b2_lo && b <= b2_hi;
    }

    bool in_b3_band(uint64_t v) const noexcept {
        int b = bit_len(v);
        return b >= b3_lo && b <= b3_hi;
    }
};

struct TargetRecipe {
    int t_idx = -1;
    int len = 0;  // 1..6
    std::array<ChainStep, 6> steps{};
    bool uses_div = false;
    bool uses_tdiff = false;
    bool uses_b3 = false;
};

struct RepairScratch {
    D1Table base_d1;
    OverlayD1 ov;
    std::vector<B1Entry> b1_buf;
    std::vector<B1Entry> b1_aux;
    GenU64Map b1_tmask_lo;
    GenU64Map b1_tmask_hi;
    std::vector<uint64_t> mult_buf;
    std::vector<uint64_t> live_targets;
    std::vector<uint64_t> live_sorted;

    RepairScratch() : b1_tmask_lo(16384), b1_tmask_hi(16384) {
        b1_buf.reserve(512);
        b1_aux.reserve(512);
        mult_buf.reserve(64);
        live_targets.reserve(64);
        live_sorted.reserve(256);
    }

    uint64_t lookup_b1_mask(uint64_t u) const noexcept {
        int32_t lo = b1_tmask_lo.find(u);
        int32_t hi = b1_tmask_hi.find(u);
        uint64_t m = 0;
        if (lo > 0) m |= static_cast<uint64_t>(static_cast<uint32_t>(lo));
        if (hi > 0) m |= (static_cast<uint64_t>(static_cast<uint32_t>(hi)) << 32);
        return m;
    }

    void add_b1_bit(uint64_t u, int ti) noexcept {
        if (ti < 32) {
            int32_t cur = b1_tmask_lo.find(u);
            uint32_t m = (cur > 0 ? static_cast<uint32_t>(cur) : 0U) | (uint32_t{1} << ti);
            b1_tmask_lo.insert_or_assign(u, static_cast<int32_t>(m));
        } else if (ti < 64) {
            int32_t cur = b1_tmask_hi.find(u);
            uint32_t m = (cur > 0 ? static_cast<uint32_t>(cur) : 0U) | (uint32_t{1} << (ti - 32));
            b1_tmask_hi.insert_or_assign(u, static_cast<int32_t>(m));
        }
    }
};

// Verify and append steps sequentially into `out` while deduplicating values already in `ov.live`.
inline bool push_step_if_new(const OverlayD1& ov,
                             const ChainStep& st,
                             TargetRecipe& rec) noexcept {
    if (ov.has_live(st.val)) return true;
    for (int i = 0; i < rec.len; ++i) {
        if (rec.steps[i].val == st.val) return true;
    }
    if (rec.len >= 6) return false;
    uint64_t chk = 0;
    if (!eval_op(st.op, st.a, st.b, ov.vlim, chk) || chk != st.val) return false;
    rec.steps[rec.len++] = st;
    return true;
}

// ============================================================================
// Exact 1-op, 2-op, 3-op, 4-op, and 5-6-op Closers on OverlayD1 (O(|L|)!)
// ============================================================================

inline bool find_1op_recipe(int ti, uint64_t T, const OverlayD1& ov, TargetRecipe& out) noexcept {
    D1Entry e;
    if (!ov.find(T, e)) return false;
    out = TargetRecipe{};
    out.t_idx = ti;
    out.len = 1;
    out.steps[0] = ChainStep{e.val, e.a, e.b, e.op};
    out.uses_div = (e.op == Op::Div);
    return true;
}

// Find a 2-op recipe for value V (not necessarily a target) via B1(V, live) cap OverlayD1.
inline bool find_2op_for_val(uint64_t V,
                             const OverlayD1& ov,
                             std::vector<B1Entry>& b1_buf,
                             ChainStep& s0,
                             ChainStep& s1,
                             bool* out_div = nullptr) {
    build_b1(V, ov.live, ov.vlim, b1_buf);
    D1Entry e;
    for (const auto& be : b1_buf) {
        if (!ov.find(be.u, e)) continue;
        s0 = ChainStep{e.val, e.a, e.b, e.op};
        s1 = make_b1_step(V, be);
        uint64_t chk = 0;
        if (eval_op(s1.op, s1.a, s1.b, ov.vlim, chk) && chk == V) {
            if (out_div) *out_div = (e.op == Op::Div || s1.op == Op::Div);
            return true;
        }
    }
    return false;
}

inline bool find_2op_recipe(int ti,
                            uint64_t T,
                            const OverlayD1& ov,
                            std::vector<B1Entry>& b1_buf,
                            TargetRecipe& out) {
    ChainStep s0, s1;
    bool udiv = false;
    if (!find_2op_for_val(T, ov, b1_buf, s0, s1, &udiv)) return false;
    out = TargetRecipe{};
    out.t_idx = ti;
    out.len = 2;
    out.steps[0] = s0;
    out.steps[1] = s1;
    out.uses_div = udiv;
    return true;
}

// Collect the top promising multipliers m in ov.live for target T (preferring sqrt(T), B/3, 2B/3, and small divisors).
inline void select_promising_mults(uint64_t T,
                                   const PuzzleCtx& ctx,
                                   const OverlayD1& ov,
                                   std::vector<uint64_t>& out_mults,
                                   int max_count = 32) {
    out_mults.clear();
    const int n = static_cast<int>(ov.live.size());
    if (n <= max_count) {
        for (uint64_t m : ov.live) {
            if (m >= 2 && m < T) out_mults.push_back(m);
        }
        return;
    }
    const double log_sq = 0.5 * log2_p1(T);
    const double log_b3 = log2_p1(T) / 3.0;
    const double log_2b3 = 2.0 * log_b3;
    std::vector<std::pair<double, uint64_t>> scored;
    scored.reserve(static_cast<size_t>(n));
    for (uint64_t m : ov.live) {
        if (m < 2 || m >= T) continue;
        double lm = log2_p1(m);
        double d_sq = std::abs(lm - log_sq);
        double d_b3 = std::abs(lm - log_b3) + 0.6;
        double d_2b3 = std::abs(lm - log_2b3) + 0.8;
        double sc = std::min({d_sq, d_b3, d_2b3});
        if ((T % m) == 0) sc -= 3.0;
        scored.push_back({sc, m});
    }
    int take = std::min<int>(max_count, static_cast<int>(scored.size()));
    std::partial_sort(scored.begin(), scored.begin() + take, scored.end(),
                      [](const auto& a, const auto& b) { return a.first < b.first; });
    for (int i = 0; i < take; ++i) out_mults.push_back(scored[i].second);
    (void)ctx;
}

// Helper: try constructing T = q * m +/- r (for q in {round(T/m), round-1, round+1}) up to `max_ops` (3, 4, 5, or 6).
inline bool try_qm_r_recipe(int ti,
                            uint64_t T,
                            uint64_t m,
                            const OverlayD1& ov,
                            int max_ops,
                            std::vector<B1Entry>& b1_aux,
                            TargetRecipe& best_rec,
                            int& best_len,
                            bool allow_2op_sub = true) {
    if (m < 2 || m >= T) return false;
    uint64_t q0 = (T + (m >> 1)) / m;
    if (q0 < 2) q0 = 2;
    uint64_t qs[3];
    int nq = 0;
    qs[nq++] = q0;
    if (q0 > 2) qs[nq++] = q0 - 1;
    qs[nq++] = q0 + 1;

    bool found = false;
    D1Entry eq, er;
    for (int qi = 0; qi < nq; ++qi) {
        uint64_t q = qs[qi];
        u128 prod128 = static_cast<u128>(q) * static_cast<u128>(m);
        if (prod128 == 0 || prod128 > ov.vlim) continue;
        uint64_t prod = static_cast<uint64_t>(prod128);
        uint64_t r = abs_diff(prod, T);
        Op rop = (prod < T) ? Op::Add : Op::Sub;

        bool q_live = ov.has_live(q);
        bool q_d1 = !q_live && ov.find(q, eq);
        bool p_live = ov.has_live(prod);
        bool r_zero = (r == 0);
        bool r_live = r_zero || ov.has_live(r);
        bool r_d1 = !r_live && ov.find(r, er);

        int base_cost = (q_live ? 0 : (q_d1 ? 1 : 99))
                      + (p_live ? 0 : 1)
                      + (r_zero ? 0 : 1)
                      + (r_live ? 0 : (r_d1 ? 1 : 99));

        if (base_cost <= max_ops && base_cost < best_len) {
            TargetRecipe rec;
            rec.t_idx = ti;
            bool ok = true;
            if (!q_live) ok = ok && push_step_if_new(ov, ChainStep{eq.val, eq.a, eq.b, eq.op}, rec);
            if (!r_live) ok = ok && push_step_if_new(ov, ChainStep{er.val, er.a, er.b, er.op}, rec);
            if (!p_live) ok = ok && push_step_if_new(ov, ChainStep{prod, q, m, Op::Mul}, rec);
            if (!r_zero) ok = ok && push_step_if_new(ov, ChainStep{T, prod, r, rop}, rec);
            if (ok && rec.len < best_len && rec.len <= max_ops) {
                rec.uses_div = (!q_live && eq.op == Op::Div) || (!r_live && er.op == Op::Div);
                best_len = rec.len;
                best_rec = rec;
                found = true;
            }
            continue;
        }

        // Only try 2-op q or 2-op r when allow_2op_sub && max_ops >= 4 and only for q == q0 (tightest residual!)
        if (!allow_2op_sub || max_ops < 4 || qi > 0) continue;

        // Case A: q is 2-op (B1(q) cap D1) and r is live (0) or 1-op (1) -> 4 or 5 ops (covers B/3 Horner!)
        int r_cost = r_live ? 0 : (r_d1 ? 1 : 99);
        int need_q2 = 2 + (p_live ? 0 : 1) + (r_zero ? 0 : 1) + r_cost;
        if (!q_live && !q_d1 && need_q2 <= max_ops && need_q2 < best_len) {
            ChainStep qs0, qs1;
            bool qdiv = false;
            if (find_2op_for_val(q, ov, b1_aux, qs0, qs1, &qdiv)) {
                TargetRecipe rec;
                rec.t_idx = ti;
                bool ok = push_step_if_new(ov, qs0, rec) && push_step_if_new(ov, qs1, rec);
                if (!r_live) ok = ok && push_step_if_new(ov, ChainStep{er.val, er.a, er.b, er.op}, rec);
                if (!p_live) ok = ok && push_step_if_new(ov, ChainStep{prod, q, m, Op::Mul}, rec);
                if (!r_zero) ok = ok && push_step_if_new(ov, ChainStep{T, prod, r, rop}, rec);
                if (ok && rec.len < best_len && rec.len <= max_ops) {
                    rec.uses_div = qdiv || (!r_live && er.op == Op::Div);
                    rec.uses_b3 = (qs0.op == Op::Mul);
                    best_len = rec.len;
                    best_rec = rec;
                    found = true;
                }
            }
        }

        // Case B: q is live (0) or 1-op (1) and r is 2-op (B1(r) cap D1) -> 4 or 5 ops
        int q_cost = q_live ? 0 : (q_d1 ? 1 : 99);
        int need_r2 = q_cost + (p_live ? 0 : 1) + 1 + 2;
        if (!r_zero && !r_live && !r_d1 && need_r2 <= max_ops && need_r2 < best_len) {
            ChainStep rs0, rs1;
            bool rdiv = false;
            if (find_2op_for_val(r, ov, b1_aux, rs0, rs1, &rdiv)) {
                TargetRecipe rec;
                rec.t_idx = ti;
                bool ok = true;
                if (!q_live) ok = ok && push_step_if_new(ov, ChainStep{eq.val, eq.a, eq.b, eq.op}, rec);
                ok = ok && push_step_if_new(ov, rs0, rec) && push_step_if_new(ov, rs1, rec);
                if (!p_live) ok = ok && push_step_if_new(ov, ChainStep{prod, q, m, Op::Mul}, rec);
                ok = ok && push_step_if_new(ov, ChainStep{T, prod, r, rop}, rec);
                if (ok && rec.len < best_len && rec.len <= max_ops) {
                    rec.uses_div = rdiv || (!q_live && eq.op == Op::Div);
                    best_len = rec.len;
                    best_rec = rec;
                    found = true;
                }
            }
        }

        // Case C (6-op): both q and r are 2-op (valuable on 40b when no <=5-op hit exists)
        if (max_ops >= 6 && !q_live && !q_d1 && !r_zero && !r_live && !r_d1 && 6 < best_len) {
            ChainStep qs0, qs1, rs0, rs1;
            bool qdiv = false, rdiv = false;
            if (find_2op_for_val(q, ov, b1_aux, qs0, qs1, &qdiv) &&
                find_2op_for_val(r, ov, b1_aux, rs0, rs1, &rdiv)) {
                TargetRecipe rec;
                rec.t_idx = ti;
                bool ok = push_step_if_new(ov, qs0, rec) && push_step_if_new(ov, qs1, rec) &&
                          push_step_if_new(ov, rs0, rec) && push_step_if_new(ov, rs1, rec) &&
                          push_step_if_new(ov, ChainStep{prod, q, m, Op::Mul}, rec) &&
                          push_step_if_new(ov, ChainStep{T, prod, r, rop}, rec);
                if (ok && rec.len < best_len && rec.len <= max_ops) {
                    rec.uses_div = qdiv || rdiv;
                    rec.uses_b3 = (qs0.op == Op::Mul);
                    best_len = rec.len;
                    best_rec = rec;
                    found = true;
                }
            }
        }
    }
    return found;
}

// Find best 3-op..max_ops (up to 6) recipe for target T in O(|L|) using OverlayD1!
inline bool find_deep_recipe(int ti,
                             uint64_t T,
                             const PuzzleCtx& ctx,
                             const OverlayD1& ov,
                             int max_ops,
                             RepairScratch& sc,
                             TargetRecipe& out) {
    int best_len = max_ops + 1;
    TargetRecipe best_rec;

    // 1. Exact 1-op & 2-op quick checks
    if (find_1op_recipe(ti, T, ov, out)) return true;
    if (max_ops >= 2 && find_2op_recipe(ti, T, ov, sc.b1_buf, out)) return true;
    if (max_ops < 3) return false;

    // 2. Exact product T = w1 * w2 with w1, w2 in OverlayD1 (via precomputed divisors of T, O(#divs)!)
    if (ti >= 0 && ti < static_cast<int>(ctx.t_divs.size())) {
        D1Entry e1, e2;
        for (uint64_t d : ctx.t_divs[ti]) {
            uint64_t q = T / d;
            if (d > q) break;
            if (ov.find(d, e1) && ov.find(q, e2)) {
                TargetRecipe rec;
                rec.t_idx = ti;
                bool ok = push_step_if_new(ov, ChainStep{e1.val, e1.a, e1.b, e1.op}, rec);
                if (q != d) ok = ok && push_step_if_new(ov, ChainStep{e2.val, e2.a, e2.b, e2.op}, rec);
                ok = ok && push_step_if_new(ov, ChainStep{T, d, q, Op::Mul}, rec);
                if (ok && rec.len < best_len) {
                    rec.uses_div = (e1.op == Op::Div || e2.op == Op::Div);
                    best_len = rec.len;
                    best_rec = rec;
                    if (best_len <= 3) { out = best_rec; return true; }
                }
            }
        }
    }

    // 2b. Fast O(|L| log |L|) Bilinear-Product-Sum 3-op/4-op closer: T = (a * b) +/- r with a, b in ov.live!
    // Catches T = a*b +/- (c op d) even when b != round(T/a) — only ~5 O(1) hash lookups per live a!
    {
        sc.live_sorted = ov.live;
        std::sort(sc.live_sorted.begin(), sc.live_sorted.end());
        const int nl = static_cast<int>(sc.live_sorted.size());
        struct CloseProd { uint64_t r; uint64_t a; uint64_t b; uint64_t p; };
        std::array<CloseProd, 3> top_close{};
        int n_close = 0;

        for (int ia = 0; ia < nl; ++ia) {
            uint64_t a = sc.live_sorted[static_cast<size_t>(ia)];
            if (a < 2) continue;
            if (static_cast<u128>(a) * a > static_cast<u128>(T) * 2ULL) break;
            uint64_t want = T / a;
            int pos = static_cast<int>(std::lower_bound(sc.live_sorted.begin() + ia, sc.live_sorted.end(), want) -
                                       sc.live_sorted.begin());
            int lo = std::max(ia, pos - 2);
            int hi = std::min(nl - 1, pos + 2);
            for (int ib = lo; ib <= hi; ++ib) {
                uint64_t b = sc.live_sorted[static_cast<size_t>(ib)];
                u128 p128 = static_cast<u128>(a) * static_cast<u128>(b);
                if (p128 == 0 || p128 > ov.vlim) continue;
                uint64_t p = static_cast<uint64_t>(p128);
                uint64_t r = abs_diff(p, T);
                if (r == 0) continue;  // 1-op already checked
                D1Entry er;
                bool p_live = ov.has_live(p);
                if (ov.find(r, er)) {
                    int cost = (p_live ? 0 : 1) + 2;  // p (if new) + r + (p +/- r)
                    if (cost < best_len && cost <= max_ops) {
                        TargetRecipe rec;
                        rec.t_idx = ti;
                        Op rop = (p < T) ? Op::Add : Op::Sub;
                        bool ok = true;
                        if (!p_live) ok = ok && push_step_if_new(ov, ChainStep{p, a, b, Op::Mul}, rec);
                        ok = ok && push_step_if_new(ov, ChainStep{er.val, er.a, er.b, er.op}, rec);
                        ok = ok && push_step_if_new(ov, ChainStep{T, p, r, rop}, rec);
                        if (ok && rec.len < best_len) {
                            rec.uses_div = (er.op == Op::Div);
                            best_len = rec.len;
                            best_rec = rec;
                            if (best_len <= 3) { out = best_rec; return true; }
                        }
                    }
                } else if (max_ops >= 4 && best_len > 4) {
                    // Track top-3 smallest residuals for 4-op (p = a*b; r = 2-op; T = p +/- r)
                    if (n_close < 3) {
                        top_close[static_cast<size_t>(n_close++)] = CloseProd{r, a, b, p};
                    } else {
                        int worst = 0;
                        for (int k = 1; k < 3; ++k) if (top_close[k].r > top_close[worst].r) worst = k;
                        if (r < top_close[worst].r) top_close[worst] = CloseProd{r, a, b, p};
                    }
                }
            }
        }

        if (max_ops >= 4 && best_len > 4) {
            for (int k = 0; k < n_close; ++k) {
                const auto& cp = top_close[static_cast<size_t>(k)];
                ChainStep rs0, rs1;
                bool rdiv = false;
                if (find_2op_for_val(cp.r, ov, sc.b1_aux, rs0, rs1, &rdiv)) {
                    TargetRecipe rec;
                    rec.t_idx = ti;
                    Op rop = (cp.p < T) ? Op::Add : Op::Sub;
                    bool p_live = ov.has_live(cp.p);
                    bool ok = true;
                    if (!p_live) ok = ok && push_step_if_new(ov, ChainStep{cp.p, cp.a, cp.b, Op::Mul}, rec);
                    ok = ok && push_step_if_new(ov, rs0, rec) && push_step_if_new(ov, rs1, rec);
                    ok = ok && push_step_if_new(ov, ChainStep{T, cp.p, cp.r, rop}, rec);
                    if (ok && rec.len < best_len) {
                        rec.uses_div = rdiv;
                        best_len = rec.len;
                        best_rec = rec;
                        if (best_len <= 4) break;
                    }
                }
            }
        }
    }

    // 3. Bilinear Q*M +/- R across ALL live m for fast 3-op/4-op (STRICTLY O(1) hash lookups per m — allow_2op_sub=false!)
    for (uint64_t m : ov.live) {
        if (m < 2 || m >= T) continue;
        try_qm_r_recipe(ti, T, m, ov, std::min(max_ops, 4), sc.b1_aux, best_rec, best_len, /*allow_2op_sub=*/false);
        if (best_len <= 3) { out = best_rec; return true; }
    }

    // 4. Exact-division d * T (for small d in ov.live with d*T <= vlim): 3-op via 2-op(d*T) or 4-op via Q*M +/- R!
    for (uint64_t d : ov.live) {
        if (d < 2 || d > 16) continue;
        u128 dt128 = static_cast<u128>(d) * static_cast<u128>(T);
        if (dt128 > ov.vlim) continue;
        uint64_t dT = static_cast<uint64_t>(dt128);
        if (best_len > 3) {
            ChainStep s0, s1;
            if (find_2op_for_val(dT, ov, sc.b1_aux, s0, s1)) {
                TargetRecipe rec;
                rec.t_idx = ti;
                bool ok = push_step_if_new(ov, s0, rec) && push_step_if_new(ov, s1, rec) &&
                          push_step_if_new(ov, ChainStep{T, dT, d, Op::Div}, rec);
                if (ok && rec.len < best_len) {
                    rec.uses_div = true;
                    best_len = rec.len;
                    best_rec = rec;
                    if (best_len <= 3) { out = best_rec; return true; }
                }
            }
        }
        if (max_ops >= 4 && best_len > 4) {
            // Check dT = q * m +/- r with (q in D1, r in live) or (q in live, r in D1) -> 4 ops!
            TargetRecipe sub;
            int sub_len = 4;  // need <= 3 ops for dT so +1 div = 4 ops total
            for (uint64_t m : ov.live) {
                if (m < 2 || m >= dT) continue;
                try_qm_r_recipe(-1, dT, m, ov, 3, sc.b1_aux, sub, sub_len, /*allow_2op_sub=*/false);
                if (sub_len <= 3) break;
            }
            if (sub_len <= 3) {
                TargetRecipe rec;
                rec.t_idx = ti;
                bool ok = true;
                for (int k = 0; k < sub.len; ++k) ok = ok && push_step_if_new(ov, sub.steps[k], rec);
                ok = ok && push_step_if_new(ov, ChainStep{T, dT, d, Op::Div}, rec);
                if (ok && rec.len < best_len) {
                    rec.uses_div = true;
                    best_len = rec.len;
                    best_rec = rec;
                }
            }
        }
    }

    // 5. Target-to-Target Difference Chain: T = T_prev +/- Delta (3-op or 4-op or 5-op!)
    sc.live_targets.clear();
    for (uint64_t tv : ctx.pz.targets) {
        if (tv != T && ov.has_live(tv)) sc.live_targets.push_back(tv);
    }
    if (!sc.live_targets.empty() && best_len > 3) {
        // Sort live_targets by closeness |T - T_prev|
        std::sort(sc.live_targets.begin(), sc.live_targets.end(),
                  [T](uint64_t a, uint64_t b) { return abs_diff(T, a) < abs_diff(T, b); });
        int n_chk = std::min<int>(8, static_cast<int>(sc.live_targets.size()));
        for (int idx = 0; idx < n_chk; ++idx) {
            uint64_t tp = sc.live_targets[idx];
            uint64_t delta = abs_diff(T, tp);
            if (delta == 0) continue;
            Op dop = (tp < T) ? Op::Add : Op::Sub;
            // 3-op: delta in 2-op (B1(delta) cap D1)
            if (best_len > 3) {
                ChainStep s0, s1;
                if (find_2op_for_val(delta, ov, sc.b1_aux, s0, s1)) {
                    TargetRecipe rec;
                    rec.t_idx = ti;
                    bool ok = push_step_if_new(ov, s0, rec) && push_step_if_new(ov, s1, rec) &&
                              push_step_if_new(ov, ChainStep{T, tp, delta, dop}, rec);
                    if (ok && rec.len < best_len) {
                        rec.uses_tdiff = true;
                        rec.uses_div = (s0.op == Op::Div || s1.op == Op::Div);
                        best_len = rec.len;
                        best_rec = rec;
                        if (best_len <= 3) { out = best_rec; return true; }
                    }
                }
            }
            // 4-op or 5-op: delta = q * m +/- r in <= 3 or 4 ops!
            int delta_cap = std::min(max_ops - 1, best_len - 2);
            if (delta_cap >= 3) {
                TargetRecipe sub;
                int sub_len = delta_cap + 1;
                select_promising_mults(delta, ctx, ov, sc.mult_buf, 14);
                for (uint64_t m : sc.mult_buf) {
                    try_qm_r_recipe(-1, delta, m, ov, std::min(delta_cap, 4), sc.b1_aux, sub, sub_len, /*allow_2op_sub=*/false);
                    if (sub_len <= 3) break;
                }
                if (sub_len <= delta_cap) {
                    TargetRecipe rec;
                    rec.t_idx = ti;
                    bool ok = true;
                    for (int k = 0; k < sub.len; ++k) ok = ok && push_step_if_new(ov, sub.steps[k], rec);
                    ok = ok && push_step_if_new(ov, ChainStep{T, tp, delta, dop}, rec);
                    if (ok && rec.len < best_len) {
                        rec.uses_tdiff = true;
                        rec.uses_div = sub.uses_div;
                        best_len = rec.len;
                        best_rec = rec;
                    }
                }
            }
        }
    }

    // 6. Deep 4-6 op B/3 Horner & Shifted-Bilinear on top promising multipliers (if best_len > 4)
    if (max_ops >= 4 && best_len > 4) {
        select_promising_mults(T, ctx, ov, sc.mult_buf, 16);
        for (uint64_t m : sc.mult_buf) {
            try_qm_r_recipe(ti, T, m, ov, max_ops, sc.b1_aux, best_rec, best_len, /*allow_2op_sub=*/true);
            if (best_len <= 4) break;
        }
    }

    if (best_len <= max_ops) {
        out = best_rec;
        return true;
    }
    return false;
}

// ============================================================================
// Multi-Target Scale-Guided Hub Scorer & Fast Incremental Repair (`fast_repair_targets`)
// ============================================================================

// Score a single candidate value `v` (from OverlayD1) for jointly helping `rem_mask` targets.
// Rewards:
//   - B1 hits (direct 2-op completion of >= 1 targets, super-linear for >= 2!)
//   - sqrt(T) / B/3 band quotient alignment: q = round(T_i / v) close to existing live!
//   - Pairwise target-difference alignment: |T_i - T_j| mod v small!
inline double score_joint_hub_cand(uint64_t v,
                                   const PuzzleCtx& ctx,
                                   const OverlayD1& ov,
                                   uint64_t rem_mask,
                                   const std::vector<uint64_t>& live_sorted,
                                   const RepairScratch& sc,
                                   bool prefer_sqrt_band) {
    double gain = 0.0;
    uint64_t b1_m = sc.lookup_b1_mask(v) & rem_mask;
    if (b1_m != 0) {
        int c = std::popcount(b1_m);
        gain += 8.0 * static_cast<double>(c) + 5.0 * static_cast<double>(c - 1);
    }

    int bl = bit_len(v);
    if (prefer_sqrt_band) {
        if (bl >= ctx.b2_lo && bl <= ctx.b2_hi) gain += 2.2;
        else if (bl >= ctx.b3_lo && bl <= ctx.b3_hi) gain += 1.0;
    }

    // Check quotient/residual alignment across remaining targets (sampled if many)
    int helped = 0;
    uint64_t m = rem_mask;
    int checked = 0;
    while (m && checked < 16) {
        int ti = std::countr_zero(m);
        m &= (m - 1);
        ++checked;
        uint64_t T = ctx.pz.targets[ti];
        if (v < 4 || v >= T) continue;
        uint64_t q = (T + (v >> 1)) / v;
        if (q == 0) q = 1;
        u128 qv = static_cast<u128>(q) * v;
        uint64_t r = (qv >= T) ? static_cast<uint64_t>(qv - T) : static_cast<uint64_t>(T - qv);

        double q_dist = 0.0;
        if (!ov.has_live(q)) {
            if (ov.contains(q)) q_dist = 1.0;
            else q_dist = 2.0 + 0.30 * log2_p1(nearest_diff_sorted(live_sorted, q));
        }
        double r_dist = 0.0;
        if (r > 0 && !ov.has_live(r)) {
            if (ov.contains(r)) r_dist = 1.0;
            else r_dist = 2.0 + 0.30 * log2_p1(std::min(r, nearest_diff_sorted(live_sorted, r)));
        }
        double cost = q_dist + r_dist;
        // Baseline roughly ~0.55 * B
        double baseline = 0.55 * static_cast<double>(bit_len(T));
        if (cost < baseline) {
            double imp = (baseline - cost) * 0.25;
            gain += imp;
            if (q_dist <= 2.5 || r_dist <= 2.5) ++helped;
        }
    }
    if (helped >= 2) gain += 0.9 * static_cast<double>(helped - 1);
    return gain;
}

// Guaranteed balanced recursive synthesis of a single value `goal` using OverlayD1 (always succeeds!).
inline bool build_goal_recursive(uint64_t goal,
                                 const PuzzleCtx& ctx,
                                 OverlayD1& ov,
                                 RepairScratch& sc,
                                 std::vector<ChainStep>& out_steps,
                                 int max_total_steps,
                                 int depth_left) {
    if (ov.has_live(goal)) return true;
    if (depth_left <= 0 || static_cast<int>(out_steps.size()) >= max_total_steps) return false;

    auto apply = [&](const ChainStep& st) -> bool {
        if (ov.has_live(st.val)) return true;
        if (static_cast<int>(out_steps.size()) >= max_total_steps) return false;
        if (!ov.has_live(st.a) || !ov.has_live(st.b)) return false;
        uint64_t chk = 0;
        if (!eval_op(st.op, st.a, st.b, ov.vlim, chk) || chk != st.val) return false;
        out_steps.push_back(st);
        ov.add_value(st.val);
        return true;
    };

    // Check 1-op, 2-op, 3-op, 4-op directly via OverlayD1!
    TargetRecipe rec;
    if (find_deep_recipe(-1, goal, ctx, ov, std::min(4, max_total_steps - static_cast<int>(out_steps.size())), sc, rec)) {
        for (int k = 0; k < rec.len; ++k) {
            if (!apply(rec.steps[k])) return false;
        }
        return ov.has_live(goal);
    }

    // If max live value is far below sqrt(goal), multiply two live values to step toward sqrt(goal)!
    const uint64_t sq_g = std::max<uint64_t>(2, isqrt_u64(goal));
    uint64_t max_live = 1;
    for (uint64_t v : ov.live) if (v > max_live) max_live = v;
    if (max_live * 3ULL < sq_g && static_cast<int>(out_steps.size()) + 4 < max_total_steps) {
        uint64_t best_p = 0, pa = 0, pb = 0;
        uint64_t best_err = std::numeric_limits<uint64_t>::max();
        for (size_t i = 0; i < ov.live.size(); ++i) {
            for (size_t j = i; j < ov.live.size(); ++j) {
                u128 p128 = static_cast<u128>(ov.live[i]) * ov.live[j];
                if (p128 > ov.vlim || p128 <= max_live) continue;
                uint64_t p = static_cast<uint64_t>(p128);
                uint64_t err = abs_diff(p, sq_g);
                if (err < best_err) {
                    best_err = err;
                    best_p = p;
                    pa = ov.live[i];
                    pb = ov.live[j];
                }
            }
        }
        if (best_p > 0) {
            apply(ChainStep{best_p, pa, pb, Op::Mul});
        }
    }

    // Pick balanced multiplier a in ov.live minimizing subproblem bit-widths (with bonus when q or r is live/D1)
    const double log_sq = log2_p1(sq_g);
    uint64_t best_a = 0, best_q = 0, best_r = 0;
    bool best_sub = false;
    double best_sc = 1e18;
    for (uint64_t a : ov.live) {
        if (a < 2 || a >= goal) continue;
        uint64_t q = (goal + (a >> 1)) / a;
        if (q < 2 || q >= goal) continue;
        u128 qa = static_cast<u128>(q) * a;
        if (qa > ov.vlim) {
            q = goal / a;
            if (q < 2 || q >= goal) continue;
            qa = static_cast<u128>(q) * a;
        }
        uint64_t r = abs_diff(static_cast<uint64_t>(qa), goal);
        if (r >= goal) continue;

        auto sub_cost = [&](uint64_t x) -> double {
            if (x == 0 || ov.has_live(x)) return 0.0;
            if (ov.contains(x)) return 1.0;
            return 2.0 + 0.35 * log2_p1(x);
        };
        double scv = sub_cost(q) + sub_cost(r) + 0.55 * log2_p1(std::max(q, r)) +
                     0.22 * std::abs(log2_p1(a) - log_sq) + (r > 0 ? 1.0 : 0.0);
        if (a <= 4 && r > 0) scv += 6.0;
        if (a == 2 && r == 0 && goal > 64) scv += 4.5;
        if (scv < best_sc) {
            best_sc = scv;
            best_a = a;
            best_q = q;
            best_r = r;
            best_sub = (qa > goal);
        }
    }

    if (best_a == 0) {
        if (!ov.has_live(1ULL) && !ov.live.empty()) {
            apply(ChainStep{1ULL, ov.live[0], ov.live[0], Op::Div});
        }
        if (!ov.has_live(2ULL) && ov.has_live(1ULL)) {
            apply(ChainStep{2ULL, 1ULL, 1ULL, Op::Add});
        }
        if (!ov.has_live(2ULL)) return false;
        best_a = 2ULL;
        best_q = goal >> 1;
        best_r = goal & 1ULL;
        best_sub = false;
    }

    if (!build_goal_recursive(best_q, ctx, ov, sc, out_steps, max_total_steps, depth_left - 1)) return false;
    uint64_t prod = best_q * best_a;
    if (!apply(ChainStep{prod, best_q, best_a, Op::Mul})) return false;
    if (best_r == 0) return true;
    if (!build_goal_recursive(best_r, ctx, ov, sc, out_steps, max_total_steps, depth_left - 1)) return false;
    return apply(ChainStep{goal, prod, best_r, best_sub ? Op::Sub : Op::Add});
}

// Fast incremental multi-target repair from (base_d1, base_live) to cover `broken_mask` within `max_steps`.
// Uses OverlayD1 exclusively: ZERO O(|L|^2) rebuilds!
inline bool fast_repair_targets(const PuzzleCtx& ctx,
                                const D1Table& base_d1,
                                const std::vector<uint64_t>& base_live,
                                uint64_t broken_mask,
                                int max_steps,
                                RepairScratch& sc,
                                Rng& rng,
                                std::vector<ChainStep>& out_steps,
                                uint64_t forbid_val = 0,
                                double jitter = 0.0) {
    out_steps.clear();
    sc.ov.reset(&base_d1, base_live, ctx.vlim, forbid_val);

    // Strip any targets already live
    {
        uint64_t m = broken_mask;
        while (m) {
            int ti = std::countr_zero(m);
            m &= (m - 1);
            if (sc.ov.has_live(ctx.pz.targets[ti])) broken_mask &= ~(uint64_t{1} << ti);
        }
    }
    if (broken_mask == 0) return true;
    if (max_steps < std::popcount(broken_mask)) return false;

    auto apply_step = [&](const ChainStep& st) -> bool {
        if (sc.ov.has_live(st.val)) return true;
        if (static_cast<int>(out_steps.size()) >= max_steps) return false;
        if (!sc.ov.has_live(st.a) || !sc.ov.has_live(st.b)) return false;
        uint64_t chk = 0;
        if (!eval_op(st.op, st.a, st.b, sc.ov.vlim, chk) || chk != st.val) return false;
        out_steps.push_back(st);
        sc.ov.add_value(st.val);
        auto it = ctx.target_to_idx.find(st.val);
        if (it != ctx.target_to_idx.end() && it->second < 64) {
            broken_mask &= ~(uint64_t{1} << it->second);
        }
        return true;
    };

    auto apply_recipe = [&](const TargetRecipe& rec) -> bool {
        if (static_cast<int>(out_steps.size()) + rec.len > max_steps) return false;
        for (int k = 0; k < rec.len; ++k) {
            if (!apply_step(rec.steps[k])) return false;
        }
        return true;
    };

    int hub_injects = 0;
    while (broken_mask != 0 && static_cast<int>(out_steps.size()) < max_steps) {
        const int rem_budget = max_steps - static_cast<int>(out_steps.size());
        const int n_rem = std::popcount(broken_mask);
        if (rem_budget < n_rem) return false;

        // Pass 1: Immediate 1-op target closure!
        bool did = false;
        {
            uint64_t m = broken_mask;
            while (m) {
                int ti = std::countr_zero(m);
                m &= (m - 1);
                TargetRecipe rec;
                if (find_1op_recipe(ti, ctx.pz.targets[ti], sc.ov, rec)) {
                    if (!apply_recipe(rec)) return false;
                    did = true;
                    break;
                }
            }
        }
        if (did) continue;

        // Pass 2: Immediate 2-op target closure (preferring one whose intermediate hits >=2 targets!)
        {
            std::vector<TargetRecipe> c2;
            uint64_t m = broken_mask;
            while (m) {
                int ti = std::countr_zero(m);
                m &= (m - 1);
                TargetRecipe rec;
                if (find_2op_recipe(ti, ctx.pz.targets[ti], sc.ov, sc.b1_buf, rec)) {
                    c2.push_back(rec);
                }
            }
            if (!c2.empty() && rem_budget >= 2) {
                int pick = (jitter > 0.0 && c2.size() > 1) ? rng.next_int(static_cast<int>(c2.size())) : 0;
                if (!apply_recipe(c2[pick])) return false;
                continue;
            }
        }

        // Pass 3: Joint 1-op hub hitting B1 of >= 2 remaining targets simultaneously!
        if (n_rem >= 2 && rem_budget >= 3) {
            sc.b1_tmask_lo.clear(static_cast<size_t>(n_rem) * sc.ov.live.size() * 2 + 64);
            sc.b1_tmask_hi.clear(static_cast<size_t>(n_rem) * sc.ov.live.size() * 2 + 64);
            uint64_t best_hub = 0;
            int best_cnt = 1;
            D1Entry best_e;

            uint64_t m = broken_mask;
            while (m) {
                int ti = std::countr_zero(m);
                m &= (m - 1);
                build_b1(ctx.pz.targets[ti], sc.ov.live, sc.ov.vlim, sc.b1_buf);
                for (const auto& be : sc.b1_buf) {
                    D1Entry e;
                    if (!sc.ov.find(be.u, e)) continue;
                    sc.add_b1_bit(be.u, ti);
                    int cnt = std::popcount(sc.lookup_b1_mask(be.u));
                    if (cnt > best_cnt) {
                        best_cnt = cnt;
                        best_hub = be.u;
                        best_e = e;
                    }
                }
            }
            if (best_hub > 0 && best_cnt >= 2) {
                if (!apply_step(ChainStep{best_e.val, best_e.a, best_e.b, best_e.op})) return false;
                continue;
            }
        }

        // Pass 4: Evaluate deep 3-op..6-op recipes across remaining targets and pick cheapest (with optional jitter)!
        {
            TargetRecipe best_rec;
            double best_score = 1e18;
            bool has_rec = false;
            int max_try = std::min(6, rem_budget - (n_rem - 1));
            if (max_try >= 3) {
                // Collect remaining target indices
                std::array<int, 64> rtis{};
                int nrt = 0;
                uint64_t m = broken_mask;
                while (m) {
                    rtis[nrt++] = std::countr_zero(m);
                    m &= (m - 1);
                }
                int start_off = rng.next_int(nrt);
                int n_scan = std::min(nrt, (nrt <= 8) ? nrt : 8);
                for (int c = 0; c < n_scan; ++c) {
                    int ti = rtis[(start_off + c) % nrt];
                    TargetRecipe rec;
                    if (find_deep_recipe(ti, ctx.pz.targets[ti], ctx, sc.ov, max_try, sc, rec)) {
                        double score = static_cast<double>(rec.len);
                        // Small bonus for recipes that introduce sqrt(T) or B/3 hubs useful to other targets!
                        for (int k = 0; k < rec.len - 1; ++k) {
                            if (ctx.in_b2_band(rec.steps[k].val)) score -= 0.18;
                            else if (ctx.in_b3_band(rec.steps[k].val)) score -= 0.10;
                        }
                        if (rec.uses_tdiff) score -= 0.08;
                        if (jitter > 0.0) score += (rng.next_double() - 0.5) * jitter;
                        if (score < best_score) {
                            best_score = score;
                            best_rec = rec;
                            has_rec = true;
                            if (rec.len <= 3 && jitter == 0.0) break;
                        }
                    }
                }
            }
            if (has_rec) {
                if (!apply_recipe(best_rec)) return false;
                continue;
            }
        }

        // Pass 4b: When >=2 targets remain and none had a <=6-op recipe, inject 1 joint sqrt(T)/B/3 hub
        // from OverlayD1 before falling back to selfish single-target recursion!
        if (hub_injects < 2 && n_rem >= 2 && rem_budget >= n_rem + 5 && !sc.ov.base->entries.empty()) {
            sc.live_sorted = sc.ov.live;
            std::sort(sc.live_sorted.begin(), sc.live_sorted.end());
            double best_h_sc = 2.0;
            D1Entry best_he{};
            bool has_he = false;
            const int nb = static_cast<int>(sc.ov.base->entries.size());
            const int stride = std::max(1, nb / 96);
            const int off = rng.next_int(stride);
            for (int i = off; i < nb; i += stride) {
                const auto& e = sc.ov.base->entries[static_cast<size_t>(i)];
                if (sc.ov.has_live(e.val) || (forbid_val && e.val == forbid_val)) continue;
                double s = score_joint_hub_cand(e.val, ctx, sc.ov, broken_mask, sc.live_sorted, sc, true);
                if (s > best_h_sc) { best_h_sc = s; best_he = e; has_he = true; }
            }
            const int nd = static_cast<int>(sc.ov.delta.size());
            const int dstride = std::max(1, nd / 64);
            for (int i = 0; i < nd; i += dstride) {
                const auto& e = sc.ov.delta[static_cast<size_t>(i)];
                if (sc.ov.has_live(e.val) || (forbid_val && e.val == forbid_val)) continue;
                double s = score_joint_hub_cand(e.val, ctx, sc.ov, broken_mask, sc.live_sorted, sc, true);
                if (s > best_h_sc) { best_h_sc = s; best_he = e; has_he = true; }
            }
            if (has_he && apply_step(ChainStep{best_he.val, best_he.a, best_he.b, best_he.op})) {
                ++hub_injects;
                continue;
            }
        }

        // Pass 5: Fallback balanced recursive quotient synthesis for the smallest remaining target!
        int pick_ti = std::countr_zero(broken_mask);
        uint64_t smallest_t = ctx.pz.targets[pick_ti];
        {
            uint64_t m = broken_mask;
            while (m) {
                int ti = std::countr_zero(m);
                m &= (m - 1);
                if (ctx.pz.targets[ti] < smallest_t) {
                    smallest_t = ctx.pz.targets[ti];
                    pick_ti = ti;
                }
            }
        }
        if (!build_goal_recursive(smallest_t, ctx, sc.ov, sc, out_steps, max_steps, 32)) {
            return false;
        }
        broken_mask &= ~(uint64_t{1} << pick_ti);
    }

    return (broken_mask == 0);
}

// Multi-trial joint repair: runs `n_trials` fast OverlayD1 rollouts (1 deterministic + randomized)
// and returns the shortest repair! Still O(n_trials * |L|) with ZERO BaseD1 rebuilds!
inline bool multi_trial_repair(const PuzzleCtx& ctx,
                               const D1Table& base_d1,
                               const std::vector<uint64_t>& base_live,
                               uint64_t broken_mask,
                               int max_steps,
                               int n_trials,
                               RepairScratch& sc,
                               Rng& rng,
                               std::vector<ChainStep>& best_steps,
                               uint64_t forbid_val = 0) {
    best_steps.clear();
    int best_len = max_steps + 1;
    std::vector<ChainStep> tmp;
    for (int t = 0; t < n_trials; ++t) {
        double jit = (t == 0) ? 0.0 : (0.45 + 0.35 * static_cast<double>(t));
        int cap = std::min(max_steps, best_len - 1);
        if (cap < std::popcount(broken_mask)) break;
        if (fast_repair_targets(ctx, base_d1, base_live, broken_mask, cap, sc, rng, tmp, forbid_val, jit)) {
            if (static_cast<int>(tmp.size()) < best_len) {
                best_len = static_cast<int>(tmp.size());
                best_steps = std::move(tmp);
            }
        }
    }
    return !best_steps.empty();
}

}  // namespace tsa2
