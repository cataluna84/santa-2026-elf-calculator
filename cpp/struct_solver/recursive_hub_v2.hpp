#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "math_utils.hpp"
#include "value_pool.hpp"
#include "steiner_mult.hpp"
#include "shared_solver.hpp"
#include "bank_beam.hpp"

namespace struct_solver {

// ============================================================================
// StructSolver v2: Recursive Multi-Level MDL-ACD Hub + Quotient/Offset Chain DAG
// ============================================================================

struct HubAssignment {
    int target_idx = -1;
    u64 target = 0;
    int hub_slot = -1;   // index into selected_hubs
    u64 q = 1;
    i64 r = 0;
    bool factored = false;
    i64 d_shift = 0;     // if factored: H' = H + d_shift, T = q * H' + e_rem
    i64 e_rem = 0;
    double est_cost = 1e9;
};

struct SelectedHub {
    u64 h = 0;
    int parent_slot = -1;  // -1 if root; else derived from selected_hubs[parent_slot]
    int derive_kind = 0;   // 0=direct, 1=mul(k*P+r), 2=div(P/k), 3=shift(P+r)
    u64 derive_k = 1;
    i64 derive_r = 0;
    double mdl = 0.0;
};

// Estimate cost of building `x` given `pool`, `ctx`, `tbl`, and an optional extra known anchor set.
inline double v2_est_cost(u64 x,
                          const ValuePool& pool,
                          const BankContext& ctx,
                          const SmallCostTable& tbl,
                          const std::unordered_set<u64>* extra_known = nullptr) noexcept {
    if (x == 0) return 0.0;
    if (pool.has(x)) return 0.0;
    if (extra_known && extra_known->count(x)) return 0.0;
    double bc = ctx.quick_est_cost(x);
    if (x <= SmallCostTable::MAX_SMALL && tbl.dist[x] < 255) {
        bc = std::min(bc, static_cast<double>(tbl.dist[x]));
    }
    return bc;
}

// Evaluate best representation of a target `t` from hub `h` (both direct q*h + r and factored q*(h+d) + e).
inline HubAssignment eval_target_on_hub(int ti,
                                        u64 t,
                                        int hub_slot,
                                        u64 h,
                                        u64 limit,
                                        const ValuePool& pool,
                                        const BankContext& ctx,
                                        const SmallCostTable& tbl,
                                        const std::unordered_set<u64>* extra_known = nullptr) {
    HubAssignment best;
    best.target_idx = ti;
    best.target = t;
    best.hub_slot = hub_slot;
    best.est_cost = 1e9;

    if (h < 16 || t * 2 < h) return best;
    u64 q = 0;
    i64 r = 0;
    signed_divmod_safe(t, h, limit, q, r);
    if (q == 0) return best;

    u64 ar = static_cast<u64>(r >= 0 ? r : -r);
    if (ar < t / 3) {
        double c = (q == 1 ? 0.0 : (1.0 + v2_est_cost(q, pool, ctx, tbl, extra_known))) +
                   (ar == 0 ? 0.0 : (1.0 + v2_est_cost(ar, pool, ctx, tbl, extra_known)));
        best.q = q;
        best.r = r;
        best.factored = false;
        best.est_cost = c;
    }

    // Check factored hidden shift: T = q * (h + d) + e when q >= 2 and |r| is large
    if (q >= 2 && ar >= 64 && ar < t / 2 && q <= (1ULL << 40)) {
        i64 sq = static_cast<i64>(q);
        i64 d = (r >= 0) ? (r + sq / 2) / sq : -((-r + sq / 2) / sq);
        if (d != 0) {
            i64 e = r - d * sq;
            bool h_ok = (d > 0) ? (h <= limit - static_cast<u64>(d))
                                : (h > static_cast<u64>(-d));
            if (h_ok) {
                u64 H2 = (d > 0) ? (h + static_cast<u64>(d)) : (h - static_cast<u64>(-d));
                u128 qH2 = static_cast<u128>(q) * H2;
                if (qH2 >= 1 && qH2 <= limit) {
                    u64 ad = static_cast<u64>(d > 0 ? d : -d);
                    u64 ae = static_cast<u64>(e >= 0 ? e : -e);
                    double h2_c = (pool.has(H2) || (extra_known && extra_known->count(H2)))
                                      ? 0.0
                                      : (1.0 + v2_est_cost(ad, pool, ctx, tbl, extra_known));
                    double cf = h2_c + 1.0 + v2_est_cost(q, pool, ctx, tbl, extra_known) +
                                (ae > 0 ? 1.0 + v2_est_cost(ae, pool, ctx, tbl, extra_known) : 0.0);
                    if (cf + 0.25 < best.est_cost) {
                        best.q = q;
                        best.r = r;
                        best.factored = true;
                        best.d_shift = d;
                        best.e_rem = e;
                        best.est_cost = cf;
                    }
                }
            }
        }
    }
    return best;
}

// Estimate quotient-chain discount for a set of quotients Q = {q_1, ..., q_m} over the same hub H.
// Rewards hubs whose quotients form multiplication/addition chains like {7, 35, 56, 140, 280} or {4, 17, 68}!
inline double estimate_quotient_chain_bonus(const std::vector<u64>& qs,
                                            const ValuePool& pool,
                                            const BankContext& ctx,
                                            const SmallCostTable& tbl) {
    if (qs.size() < 2) return 0.0;
    std::vector<u64> uniq = qs;
    std::sort(uniq.begin(), uniq.end());
    uniq.erase(std::unique(uniq.begin(), uniq.end()), uniq.end());
    if (uniq.size() < 2) return 0.0;

    double bonus = 0.0;
    for (size_t i = 0; i < uniq.size(); ++i) {
        u64 qi = uniq[i];
        if (qi <= 1) continue;
        double ind_c = v2_est_cost(qi, pool, ctx, tbl);
        double best_chain_c = ind_c;
        for (size_t j = 0; j < i; ++j) {
            u64 qj = uniq[j];
            if (qj <= 1) continue;
            if (qi % qj == 0) {
                u64 k = qi / qj;
                double c = (k == 2) ? 0.0 : v2_est_cost(k, pool, ctx, tbl);
                if (c < best_chain_c) best_chain_c = c;
            }
            for (size_t l = j; l < i; ++l) {
                if (qj + uniq[l] == qi) {
                    best_chain_c = 0.0;
                    break;
                }
            }
            if (best_chain_c == 0.0) break;
        }
        if (best_chain_c < ind_c) bonus += (ind_c - best_chain_c);
    }
    return bonus;
}

// Estimate best derivation of hub `h` from an existing set of hubs `parents`.
inline SelectedHub find_best_hub_derivation(u64 h,
                                            const std::vector<SelectedHub>& parents,
                                            u64 limit,
                                            const ValuePool& pool,
                                            const BankContext& ctx,
                                            const SmallCostTable& tbl,
                                            double& out_cost) {
    SelectedHub sh;
    sh.h = h;
    out_cost = v2_est_cost(h, pool, ctx, tbl);
    if (out_cost <= 1.0) return sh;

    for (int pi = 0; pi < static_cast<int>(parents.size()); ++pi) {
        u64 p = parents[static_cast<size_t>(pi)].h;
        if (p == h) {
            sh.parent_slot = pi;
            sh.derive_kind = 3;
            sh.derive_r = 0;
            out_cost = 0.0;
            return sh;
        }
        // Shift: h = p +- d
        u64 diff = (h > p) ? (h - p) : (p - h);
        if (diff < h / 4) {
            double c = 1.0 + v2_est_cost(diff, pool, ctx, tbl);
            if (c < out_cost) {
                out_cost = c;
                sh.parent_slot = pi;
                sh.derive_kind = 3;
                sh.derive_k = 1;
                sh.derive_r = (h > p) ? static_cast<i64>(diff) : -static_cast<i64>(diff);
            }
        }
        // Exact divisor: h = p / k
        if (p > h && p % h == 0) {
            u64 k = p / h;
            double c = 1.0 + v2_est_cost(k, pool, ctx, tbl);
            if (c < out_cost) {
                out_cost = c;
                sh.parent_slot = pi;
                sh.derive_kind = 2;
                sh.derive_k = k;
                sh.derive_r = 0;
            }
        }
        // Affine multiple: h = k * p +- r
        if (p >= 16 && h * 2 >= p) {
            u64 k = 0;
            i64 r = 0;
            signed_divmod_safe(h, p, limit, k, r);
            if (k >= 1) {
                u64 ar = static_cast<u64>(r >= 0 ? r : -r);
                if (ar < h / 4) {
                    double c = (k == 1 ? 0.0 : (1.0 + v2_est_cost(k, pool, ctx, tbl))) +
                               (ar == 0 ? 0.0 : (1.0 + v2_est_cost(ar, pool, ctx, tbl)));
                    if (c < out_cost) {
                        out_cost = c;
                        sh.parent_slot = pi;
                        sh.derive_kind = 1;
                        sh.derive_k = k;
                        sh.derive_r = r;
                    }
                }
            }
        }
    }
    return sh;
}

// Emit a set of small/medium auxiliary values (remainders or multipliers) jointly via Prim chain!
// Automatically shares exact doublings (531 -> 1062), small multiples, differences, and pairwise GCDs!
inline void emit_joint_aux_chain(ValuePool& pool,
                                 BankContext& ctx,
                                 const SmallCostTable& tbl,
                                 const std::vector<u64>& raw_vals,
                                 int beam_width = 18) {
    std::vector<u64> rem;
    rem.reserve(raw_vals.size());
    for (u64 v : raw_vals) {
        if (v >= 1 && v <= pool.limit && !pool.has(v)) rem.push_back(v);
    }
    if (rem.empty()) return;
    std::sort(rem.begin(), rem.end());
    rem.erase(std::unique(rem.begin(), rem.end()), rem.end());

    // First harvest any strong pairwise GCDs >= 16 dividing >= 2 unbuilt large aux values!
    if (rem.size() >= 2) {
        std::unordered_map<u64, int> gcd_freq;
        for (size_t i = 0; i < rem.size(); ++i) {
            if (rem[i] < 64) continue;
            for (size_t j = i + 1; j < rem.size(); ++j) {
                u64 g = std::gcd(rem[i], rem[j]);
                if (g >= 16 && !pool.has(g)) gcd_freq[g]++;
            }
        }
        std::vector<std::pair<int, u64>> g_list;
        for (const auto& [g, cnt] : gcd_freq) {
            if (cnt >= 1 && g < pool.limit) g_list.emplace_back(cnt, g);
        }
        std::sort(g_list.rbegin(), g_list.rend());
        int g_added = 0;
        for (const auto& [cnt, g] : g_list) {
            (void)cnt;
            if (g_added >= 4) break;
            if (!pool.has(g)) {
                int divs = 0;
                for (u64 v : rem) if (v > g && v % g == 0) ++divs;
                if (divs >= 2) {
                    synthesize_via_bank_beam(pool, ctx, tbl, g, beam_width, 10);
                    ctx.promote_emitted_off1(g);
                    ++g_added;
                }
            }
        }
    }

    std::vector<u64> built_aux;
    for (u64 v : rem) {
        if (pool.has(v)) built_aux.push_back(v);
    }

    std::vector<uint8_t> done(rem.size(), 0);
    size_t done_cnt = 0;
    for (size_t i = 0; i < rem.size(); ++i) {
        if (pool.has(rem[i])) {
            done[i] = 1;
            ++done_cnt;
        }
    }

    auto emit_helper = [&](u64 v) {
        if (v == 0 || pool.has(v)) return;
        if (pool.add_checked(v)) {
            ctx.promote_emitted_off1(v);
            return;
        }
        synthesize_via_bank_beam(pool, ctx, tbl, v, beam_width, 11);
        ctx.promote_emitted_off1(v);
    };

    while (done_cnt < rem.size()) {
        int best_i = -1;
        double best_c = 1e9;
        int best_mode = 0; // 0=direct, 1=2*u, 2=k*u, 3=u+-d, 4=u+v, 5=u/k
        u64 best_u = 0, best_v = 0, best_k = 0;
        i64 best_d = 0;

        for (size_t i = 0; i < rem.size(); ++i) {
            if (done[i]) continue;
            u64 x = rem[i];
            if (pool.has(x)) {
                best_i = static_cast<int>(i);
                best_c = 0.0;
                best_mode = 0;
                break;
            }
            double c_dir = v2_est_cost(x, pool, ctx, tbl);
            if (c_dir < best_c) {
                best_c = c_dir;
                best_i = static_cast<int>(i);
                best_mode = 0;
            }
            for (size_t ai = 0; ai < built_aux.size(); ++ai) {
                u64 u = built_aux[ai];
                if (u == 0 || u == x) continue;
                if (u * 2 == x) {
                    if (1.0 < best_c) {
                        best_c = 1.0; best_i = static_cast<int>(i);
                        best_mode = 1; best_u = u;
                    }
                } else if (x > u && x % u == 0) {
                    u64 k = x / u;
                    double c = 1.0 + v2_est_cost(k, pool, ctx, tbl);
                    if (c < best_c) {
                        best_c = c; best_i = static_cast<int>(i);
                        best_mode = 2; best_u = u; best_k = k;
                    }
                } else if (u > x && u % x == 0) {
                    u64 k = u / x;
                    double c = 1.0 + v2_est_cost(k, pool, ctx, tbl);
                    if (c < best_c) {
                        best_c = c; best_i = static_cast<int>(i);
                        best_mode = 5; best_u = u; best_k = k;
                    }
                }
                u64 diff = (x > u) ? (x - u) : (u - x);
                if (diff < x / 4) {
                    double c = 1.0 + v2_est_cost(diff, pool, ctx, tbl);
                    if (c < best_c) {
                        best_c = c; best_i = static_cast<int>(i);
                        best_mode = 3; best_u = u;
                        best_d = (x > u) ? static_cast<i64>(diff) : -static_cast<i64>(diff);
                    }
                }
                for (size_t bi = ai + 1; bi < built_aux.size(); ++bi) {
                    u64 v = built_aux[bi];
                    if (u + v == x || (u > v ? u - v : v - u) == x) {
                        if (1.0 < best_c) {
                            best_c = 1.0; best_i = static_cast<int>(i);
                            best_mode = 4; best_u = u; best_v = v;
                        }
                    }
                }
            }
        }

        if (best_i < 0) break;
        u64 x = rem[static_cast<size_t>(best_i)];
        if (!pool.has(x) && !pool.add_checked(x)) {
            if (best_mode == 1) {
                pool.emit_add(best_u, best_u);
            } else if (best_mode == 2) {
                emit_helper(best_k);
                pool.emit_mul(best_u, best_k);
            } else if (best_mode == 3) {
                u64 ad = static_cast<u64>(best_d > 0 ? best_d : -best_d);
                emit_helper(ad);
                if (best_d > 0) pool.emit_add(best_u, ad);
                else pool.emit_sub(best_u, ad);
            } else if (best_mode == 4) {
                if (best_u + best_v == x) pool.emit_add(best_u, best_v);
                else if (best_u > best_v) pool.emit_sub(best_u, best_v);
                else pool.emit_sub(best_v, best_u);
            } else if (best_mode == 5) {
                emit_helper(best_k);
                pool.emit_div(best_u, best_k);
            } else {
                emit_helper(x);
            }
            if (!pool.has(x)) emit_helper(x);
        }
        if (pool.has(x)) {
            built_aux.push_back(x);
            ctx.promote_emitted_off1(x);
        }
        done[static_cast<size_t>(best_i)] = 1;
        ++done_cnt;
    }
}

// Emit exact Multiple-of-Hub Steiner DAG for `{q_i * H}`!
// Directly discovers chains like:
//   7H -> 35H (5*7H) -> 140H (4*35H) -> 280H (140H + 140H) and 7H -> 56H (8*7H)
//   4H, 17H -> 68H (4*17H)
//   H, 16H -> 17H (16H + H)
//   15225H, 56100H via Steiner GCD 75H (75H -> 203*(75H), 748*(75H))!
inline void emit_hub_multiples_chain(ValuePool& pool,
                                     BankContext& ctx,
                                     const SmallCostTable& tbl,
                                     u64 H,
                                     const std::vector<u64>& raw_qs,
                                     std::vector<u64>& built_multiples_out,
                                     int beam_width = 18) {
    if (!pool.has(H) || H == 0) return;

    std::vector<u64> req_qs;
    req_qs.reserve(raw_qs.size() + 4);
    for (u64 q : raw_qs) {
        if (q <= 1) continue;
        u128 qH = static_cast<u128>(q) * H;
        if (qH <= pool.limit && !pool.has(static_cast<u64>(qH))) {
            req_qs.push_back(q);
        }
    }
    if (req_qs.empty()) return;
    std::sort(req_qs.begin(), req_qs.end());
    req_qs.erase(std::unique(req_qs.begin(), req_qs.end()), req_qs.end());

    // Optional Steiner GCD intermediate quotients: if g = gcd(qa, qb) >= 3 divides >= 2 distinct
    // unbuilt quotients AND saves ops over building qa, qb independently, add g as an optional Steiner node!
    std::vector<u64> steiner_qs;
    {
        std::unordered_set<u64> qset(req_qs.begin(), req_qs.end());
        std::unordered_map<u64, int> gfreq;
        for (size_t i = 0; i < req_qs.size(); ++i) {
            for (size_t j = i + 1; j < req_qs.size(); ++j) {
                u64 g = std::gcd(req_qs[i], req_qs[j]);
                if (g >= 3 && !qset.count(g) && static_cast<u128>(g) * H <= pool.limit) {
                    gfreq[g]++;
                }
            }
        }
        std::vector<std::pair<double, u64>> scored_g;
        for (const auto& [g, _] : gfreq) {
            (void)_;
            double gain = -(1.0 + v2_est_cost(g, pool, ctx, tbl));
            int hits = 0;
            for (u64 q : req_qs) {
                if (q > g && q % g == 0) {
                    double old_c = v2_est_cost(q, pool, ctx, tbl);
                    double new_c = v2_est_cost(q / g, pool, ctx, tbl);
                    if (new_c < old_c) {
                        gain += (old_c - new_c);
                        ++hits;
                    }
                }
            }
            if (hits >= 2 && gain > 0.75) {
                scored_g.emplace_back(gain, g);
            }
        }
        std::sort(scored_g.rbegin(), scored_g.rend());
        for (size_t i = 0; i < std::min<size_t>(scored_g.size(), 3); ++i) {
            steiner_qs.push_back(scored_g[i].second);
        }
    }

    // Also include any q whose q*H is already in pool
    struct BuiltMult {
        u64 q;
        u64 val;
    };
    std::vector<BuiltMult> built;
    built.push_back({1, H});
    for (u64 q : raw_qs) {
        if (q > 1 && static_cast<u128>(q) * H <= pool.limit) {
            u64 v = q * H;
            if (pool.has(v)) built.push_back({q, v});
        }
    }

    std::vector<u64> all_qs = req_qs;
    for (u64 g : steiner_qs) all_qs.push_back(g);
    std::sort(all_qs.begin(), all_qs.end());
    all_qs.erase(std::unique(all_qs.begin(), all_qs.end()), all_qs.end());

    // Pre-build shared prime factors of LARGE quotients (> 256) jointly if >= 2 large quotients share factors!
    {
        std::vector<u64> big_qs;
        for (u64 q : all_qs) if (q > 256) big_qs.push_back(q);
        if (big_qs.size() >= 2) {
            auto ff = factorize_shared_fast(big_qs);
            std::vector<u64> shared_qf;
            for (const auto& [p, cnt] : ff.pfreq) {
                if (cnt >= 2 && p >= 5 && p <= pool.limit && !pool.has(p)) {
                    shared_qf.push_back(p);
                }
            }
            if (!shared_qf.empty()) {
                emit_joint_aux_chain(pool, ctx, tbl, shared_qf, beam_width);
            }
        }
    }

    std::vector<uint8_t> done(all_qs.size(), 0);
    size_t done_cnt = 0;
    for (size_t i = 0; i < all_qs.size(); ++i) {
        if (pool.has(all_qs[i] * H)) {
            done[i] = 1;
            ++done_cnt;
        }
    }

    auto emit_k = [&](u64 k) {
        if (k <= 1 || pool.has(k)) return;
        if (pool.add_checked(k)) {
            ctx.promote_emitted_off1(k);
            return;
        }
        synthesize_via_bank_beam(pool, ctx, tbl, k, beam_width, 11);
        ctx.promote_emitted_off1(k);
    };

    while (done_cnt < all_qs.size()) {
        int best_i = -1;
        double best_c = 1e9;
        // mode: 0=direct(q*H), 1=double(2*M_a), 2=mul(k*M_a), 3=sum(M_a+M_b), 4=diff(|M_a-M_b|), 5=div(M_a/k), 6=2*M_a+-M_b
        int best_mode = 0;
        u64 best_ma = 0, best_mb = 0, best_k = 0;
        int best_sgn = 1;

        for (size_t i = 0; i < all_qs.size(); ++i) {
            if (done[i]) continue;
            u64 q = all_qs[i];
            u64 target_v = q * H;
            if (pool.has(target_v)) {
                best_i = static_cast<int>(i);
                best_c = 0.0;
                best_mode = 0;
                break;
            }
            // Mode 0: direct q * H
            double c0 = 1.0 + v2_est_cost(q, pool, ctx, tbl);
            if (c0 < best_c) {
                best_c = c0; best_i = static_cast<int>(i);
                best_mode = 0; best_k = q;
            }

            // Check against all already-built multiples M_a = q_a * H
            for (size_t a = 0; a < built.size(); ++a) {
                u64 qa = built[a].q;
                u64 ma = built[a].val;
                if (qa == q) continue;
                // Mode 1: q = 2 * qa -> ma + ma (1 op!)
                if (q == 2 * qa) {
                    if (1.0 < best_c) {
                        best_c = 1.0; best_i = static_cast<int>(i);
                        best_mode = 1; best_ma = ma;
                    }
                } else if (q > qa && q % qa == 0) {
                    // Mode 2: q = k * qa -> k * ma
                    u64 k = q / qa;
                    double c = 1.0 + v2_est_cost(k, pool, ctx, tbl);
                    if (c < best_c) {
                        best_c = c; best_i = static_cast<int>(i);
                        best_mode = 2; best_ma = ma; best_k = k;
                    }
                } else if (qa > q && qa % q == 0) {
                    // Mode 5: q = qa / k -> ma / k
                    u64 k = qa / q;
                    double c = 1.0 + v2_est_cost(k, pool, ctx, tbl);
                    if (c < best_c) {
                        best_c = c; best_i = static_cast<int>(i);
                        best_mode = 5; best_ma = ma; best_k = k;
                    }
                }

                // Pairwise sum / diff / 2*qa +- qb
                for (size_t b = a; b < built.size(); ++b) {
                    u64 qb = built[b].q;
                    u64 mb = built[b].val;
                    if (qa + qb == q) {
                        if (1.0 < best_c) {
                            best_c = 1.0; best_i = static_cast<int>(i);
                            best_mode = 3; best_ma = ma; best_mb = mb;
                        }
                    }
                    if (qa > qb && qa - qb == q) {
                        if (1.0 < best_c) {
                            best_c = 1.0; best_i = static_cast<int>(i);
                            best_mode = 4; best_ma = ma; best_mb = mb;
                        }
                    } else if (qb > qa && qb - qa == q) {
                        if (1.0 < best_c) {
                            best_c = 1.0; best_i = static_cast<int>(i);
                            best_mode = 4; best_ma = mb; best_mb = ma;
                        }
                    }
                    // 2*qa +- qb = q (when 2*ma <= limit)
                    if (static_cast<u128>(ma) * 2 <= pool.limit) {
                        if (2 * qa + qb == q && 2.0 < best_c) {
                            best_c = 2.0; best_i = static_cast<int>(i);
                            best_mode = 6; best_ma = ma; best_mb = mb; best_sgn = +1;
                        } else if (2 * qa > qb && 2 * qa - qb == q && 2.0 < best_c) {
                            best_c = 2.0; best_i = static_cast<int>(i);
                            best_mode = 6; best_ma = ma; best_mb = mb; best_sgn = -1;
                        }
                    }
                }
            }
        }

        if (best_i < 0) break;
        u64 q = all_qs[static_cast<size_t>(best_i)];
        u64 target_v = q * H;
        if (!pool.has(target_v) && !pool.add_checked(target_v)) {
            if (best_mode == 1) {
                pool.emit_add(best_ma, best_ma);
            } else if (best_mode == 2) {
                emit_k(best_k);
                pool.emit_mul(best_k, best_ma);
            } else if (best_mode == 3) {
                pool.emit_add(best_ma, best_mb);
            } else if (best_mode == 4) {
                pool.emit_sub(best_ma, best_mb);
            } else if (best_mode == 5) {
                emit_k(best_k);
                pool.emit_div(best_ma, best_k);
            } else if (best_mode == 6) {
                pool.emit_add(best_ma, best_ma);
                u64 two_ma = best_ma * 2;
                if (best_sgn > 0) pool.emit_add(two_ma, best_mb);
                else pool.emit_sub(two_ma, best_mb);
            } else {
                emit_k(q);
                pool.emit_mul(q, H);
            }
            if (!pool.has(target_v)) {
                emit_k(q);
                pool.emit_mul(q, H);
            }
        }
        if (pool.has(target_v)) {
            built.push_back({q, target_v});
            built_multiples_out.push_back(target_v);
        }
        done[static_cast<size_t>(best_i)] = 1;
        ++done_cnt;
    }
}

// ============================================================================
// Flagship Solver #1: Recursive Multi-Level MDL-ACD Hub + Quotient/Offset DAG
// ============================================================================
inline void solve_recursive_hub_v2(ValuePool& pool,
                                   const SmallCostTable& tbl,
                                   const std::vector<u64>& targets,
                                   const std::vector<MdlHub>& hubs_initial,
                                   const SharedAtomPlan& atom_plan,
                                   bool use_atoms,
                                   int max_hubs = 5,
                                   int beam_width = 22,
                                   int num_regs = 48) {
    (void)num_regs;
    std::vector<u64> uniq_t;
    uniq_t.reserve(targets.size());
    for (u64 t : targets) {
        if (t >= 1 && t <= pool.limit) uniq_t.push_back(t);
    }
    std::sort(uniq_t.begin(), uniq_t.end());
    uniq_t.erase(std::unique(uniq_t.begin(), uniq_t.end()), uniq_t.end());
    if (uniq_t.empty()) return;

    // 1. Lean 20-element core bank + starts (matches shared_tree_sparse low overhead!)
    std::vector<u64> small_core = {
        1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 16, 24, 32, 48, 64, 128, 256, 512, 1024
    };
    std::vector<u64> init_bank;
    for (u64 sv : pool.starts) init_bank.push_back(sv);
    for (u64 v : small_core) if (v <= pool.limit) init_bank.push_back(v);
    pool.ensure_joint_set(init_bank, tbl);

    BankContext ctx;
    ctx.build(init_bank, pool.limit, 6);

    // 2. Collect candidate hubs from initial MDL discovery + optional atoms/monomials + prefixes
    std::vector<MdlHub> cand_hubs = hubs_initial;
    std::unordered_set<u64> seen_hub_d;
    for (const auto& h : cand_hubs) seen_hub_d.insert(h.d);

    std::vector<SelectedHub> selected_hubs;
    std::unordered_set<u64> selected_set;
    std::vector<u64> atom_prefixes;

    if (use_atoms && !atom_plan.atoms.empty()) {
        std::unordered_set<u64> needed_mults;
        for (u64 t : uniq_t) {
            for (u64 m : atom_plan.monomials) {
                if (t * 2 < m) continue;
                u64 q = 0; i64 r = 0;
                signed_divmod_safe(t, m, pool.limit, q, r);
                u64 ar = static_cast<u64>(r >= 0 ? r : -r);
                if (q >= 1 && bit_len(q) + bit_len(ar) + 6 < bit_len(t)) {
                    needed_mults.insert(q);
                    for (u64 k : {2ULL, 3ULL, 4ULL, 6ULL, 8ULL}) {
                        if (q % k == 0) needed_mults.insert(q / k);
                    }
                }
            }
        }
        for (u64 a : atom_plan.atoms) {
            int bl = bit_len(a);
            int pref_hits = 0;
            for (int s = 1; s < bl - 1; ++s) {
                u64 p = a >> s;
                if (p >= 4 && (needed_mults.count(p) || needed_mults.count(p + 1) || (p > 1 && needed_mults.count(p - 1)))) {
                    ++pref_hits;
                }
            }
            if (pref_hits >= 2) {
                build_atom_with_prefix_harvest(pool, tbl, a, needed_mults, false);
                for (int s = 1; s < bl - 1; ++s) {
                    u64 p = a >> s;
                    if (p >= 4 && pool.has(p) && (needed_mults.count(p) || needed_mults.count(p + 1) || (p > 1 && needed_mults.count(p - 1)))) {
                        atom_prefixes.push_back(p);
                    }
                }
            } else {
                synthesize_via_bank_beam(pool, ctx, tbl, a, beam_width, 10);
            }
            if (pool.has(a) && selected_set.insert(a).second) {
                selected_hubs.push_back({a, -1, 0, 1, 0, 20.0});
            }
        }
        for (size_t i = 0; i < atom_plan.atoms.size(); ++i) {
            for (size_t j = i; j < atom_plan.atoms.size(); ++j) {
                u128 m128 = static_cast<u128>(atom_plan.atoms[i]) * atom_plan.atoms[j];
                if (m128 > pool.limit) continue;
                u64 m = static_cast<u64>(m128);
                bool used = false;
                for (u64 t : uniq_t) {
                    if (t * 2 < m) continue;
                    u64 q = 0; i64 r = 0;
                    signed_divmod_safe(t, m, pool.limit, q, r);
                    u64 ar = static_cast<u64>(r >= 0 ? r : -r);
                    if (q >= 1 && bit_len(q) + bit_len(ar) + 8 < bit_len(t)) { used = true; break; }
                }
                if (used && pool.emit_mul(atom_plan.atoms[i], atom_plan.atoms[j])) {
                    if (selected_set.insert(m).second) {
                        selected_hubs.push_back({m, -1, 0, 1, 0, 20.0});
                    }
                }
            }
        }
    }

    // 3. Non-Redundant Recursive Multi-Level Hub Selection!
    // Track current best assignment cost per target.
    const size_t nT = uniq_t.size();
    std::vector<double> cur_cost(nT, 0.0);
    std::vector<HubAssignment> best_assign(nT);
    for (size_t i = 0; i < nT; ++i) {
        cur_cost[i] = v2_est_cost(uniq_t[i], pool, ctx, tbl);
        best_assign[i].target_idx = static_cast<int>(i);
        best_assign[i].target = uniq_t[i];
        best_assign[i].est_cost = cur_cost[i];
        for (int hs = 0; hs < static_cast<int>(selected_hubs.size()); ++hs) {
            auto a = eval_target_on_hub(static_cast<int>(i), uniq_t[i], hs, selected_hubs[static_cast<size_t>(hs)].h,
                                        pool.limit, pool, ctx, tbl);
            if (a.est_cost < cur_cost[i]) {
                cur_cost[i] = a.est_cost;
                best_assign[i] = a;
            }
        }
    }

    // Also evaluate direct target-to-target baseline so hubs must beat trivial target chaining!
    for (int round = 0; round < max_hubs; ++round) {
        // Recursive residual hub discovery after first hub is picked!
        if (round == 1) {
            std::vector<u64> uncovered;
            for (size_t i = 0; i < nT; ++i) {
                if (best_assign[i].hub_slot < 0 && cur_cost[i] >= 4.0) {
                    uncovered.push_back(uniq_t[i]);
                }
            }
            if (uncovered.size() >= 3) {
                auto rec_hubs = discover_mdl_hubs(uncovered, pool.limit, 8.0, 28);
                for (auto& rh : rec_hubs) {
                    if (seen_hub_d.insert(rh.d).second) {
                        cand_hubs.push_back(std::move(rh));
                    }
                }
            }
        }

        // Evaluate top candidate hubs by TRUE net op-cost gain (accounting for hub build cost + quotient chains!)
        double best_gain = 2.0; // strictly require >= 2.0 ops net saving!
        SelectedHub best_sh;
        int best_hits = 0;

        size_t scan_lim = std::min<size_t>(cand_hubs.size(), 90);
        for (size_t ci = 0; ci < scan_lim; ++ci) {
            u64 h = cand_hubs[ci].d;
            if (h < 32 || h > pool.limit || selected_set.count(h)) continue;

            double h_cost = 0.0;
            SelectedHub sh = find_best_hub_derivation(h, selected_hubs, pool.limit, pool, ctx, tbl, h_cost);
            sh.mdl = cand_hubs[ci].mdl;

            double saved = 0.0;
            int hits = 0;
            int new_cov = 0;
            std::vector<u64> hit_qs;
            std::unordered_map<u64, int> rem_freq;

            for (size_t ti = 0; ti < nT; ++ti) {
                auto a = eval_target_on_hub(static_cast<int>(ti), uniq_t[ti], -1, h,
                                            pool.limit, pool, ctx, tbl);
                if (a.est_cost + 0.2 < cur_cost[ti]) {
                    saved += (cur_cost[ti] - a.est_cost);
                    ++hits;
                    if (best_assign[ti].hub_slot < 0) ++new_cov;
                    if (a.q > 1) hit_qs.push_back(a.q);
                    u64 ar = static_cast<u64>(a.r >= 0 ? a.r : -a.r);
                    if (ar >= 16) rem_freq[ar]++;
                }
            }
            if (hits < 2) continue;
            // Require either >= 2 newly covered targets OR massive saving >= 4.0 ops over existing hubs
            if (new_cov < 2 && saved - h_cost < 4.0) continue;

            double q_bonus = 0.65 * estimate_quotient_chain_bonus(hit_qs, pool, ctx, tbl);
            double r_bonus = 0.0;
            for (const auto& [ar, fr] : rem_freq) {
                if (fr >= 2) r_bonus += (fr - 1) * std::min(3.0, v2_est_cost(ar, pool, ctx, tbl));
            }
            double net = saved + q_bonus + r_bonus - h_cost;
            if (net > best_gain) {
                best_gain = net;
                best_sh = sh;
                best_hits = hits;
            }
        }

        if (best_hits < 2 || best_sh.h == 0) break;

        int new_slot = static_cast<int>(selected_hubs.size());
        selected_hubs.push_back(best_sh);
        selected_set.insert(best_sh.h);

        // Update target assignments with this hub
        for (size_t ti = 0; ti < nT; ++ti) {
            auto a = eval_target_on_hub(static_cast<int>(ti), uniq_t[ti], new_slot, best_sh.h,
                                        pool.limit, pool, ctx, tbl);
            if (a.est_cost < cur_cost[ti]) {
                cur_cost[ti] = a.est_cost;
                best_assign[ti] = a;
            }
        }
    }

    // 4. Inter-Hub GCD Ancestor Check: if 2 selected root hubs share G = gcd(Ha, Hb) >= 64
    //    and building G first strictly saves ops, build G before them!
    std::vector<u64> shared_hub_gcds;
    for (size_t i = 0; i < selected_hubs.size(); ++i) {
        if (selected_hubs[i].parent_slot >= 0) continue;
        for (size_t j = i + 1; j < selected_hubs.size(); ++j) {
            if (selected_hubs[j].parent_slot >= 0) continue;
            u64 g = std::gcd(selected_hubs[i].h, selected_hubs[j].h);
            if (g >= 64 && g < selected_hubs[i].h && g < selected_hubs[j].h && !selected_set.count(g)) {
                double c_sep = v2_est_cost(selected_hubs[i].h, pool, ctx, tbl) +
                               v2_est_cost(selected_hubs[j].h, pool, ctx, tbl);
                double c_gcd = v2_est_cost(g, pool, ctx, tbl) +
                               1.0 + v2_est_cost(selected_hubs[i].h / g, pool, ctx, tbl) +
                               1.0 + v2_est_cost(selected_hubs[j].h / g, pool, ctx, tbl);
                if (c_gcd + 1.0 < c_sep) {
                    shared_hub_gcds.push_back(g);
                }
            }
        }
    }
    for (u64 g : shared_hub_gcds) {
        if (!pool.has(g)) {
            synthesize_via_bank_beam(pool, ctx, tbl, g, beam_width, 11);
        }
    }

    // 5. Build Selected Hubs in topological order!
    std::vector<u64> tree_anchors;
    std::unordered_set<u64> anchor_set;
    auto add_tree_anchor = [&](u64 v) {
        if (v >= 2 && v <= pool.limit && pool.has(v) && anchor_set.insert(v).second) {
            tree_anchors.push_back(v);
        }
    };
    for (u64 p : atom_prefixes) add_tree_anchor(p);
    for (u64 g : shared_hub_gcds) add_tree_anchor(g);

    for (size_t hi = 0; hi < selected_hubs.size(); ++hi) {
        const auto& sh = selected_hubs[hi];
        u64 h = sh.h;
        if (!pool.has(h)) {
            // Check if any pre-built GCD divides h cleanly
            bool built_via_gcd = false;
            for (u64 g : shared_hub_gcds) {
                if (pool.has(g) && h > g && h % g == 0) {
                    u64 k = h / g;
                    synthesize_via_bank_beam(pool, ctx, tbl, k, beam_width, 10);
                    if (pool.emit_mul(g, k)) {
                        built_via_gcd = true;
                        break;
                    }
                }
            }
            if (!built_via_gcd && sh.parent_slot >= 0) {
                u64 p = selected_hubs[static_cast<size_t>(sh.parent_slot)].h;
                if (pool.has(p)) {
                    if (sh.derive_kind == 3 && sh.derive_r != 0) {
                        u64 ad = static_cast<u64>(sh.derive_r > 0 ? sh.derive_r : -sh.derive_r);
                        synthesize_via_bank_beam(pool, ctx, tbl, ad, beam_width, 10);
                        if (sh.derive_r > 0) pool.emit_add(p, ad);
                        else pool.emit_sub(p, ad);
                    } else if (sh.derive_kind == 2 && sh.derive_k > 1) {
                        synthesize_via_bank_beam(pool, ctx, tbl, sh.derive_k, beam_width, 10);
                        pool.emit_div(p, sh.derive_k);
                    } else if (sh.derive_kind == 1) {
                        u64 base = p;
                        if (sh.derive_k > 1) {
                            synthesize_via_bank_beam(pool, ctx, tbl, sh.derive_k, beam_width, 10);
                            if (pool.emit_mul(sh.derive_k, p)) base = sh.derive_k * p;
                        }
                        if (sh.derive_r != 0 && pool.has(base)) {
                            u64 ar = static_cast<u64>(sh.derive_r > 0 ? sh.derive_r : -sh.derive_r);
                            synthesize_via_bank_beam(pool, ctx, tbl, ar, beam_width, 10);
                            if (sh.derive_r > 0) pool.emit_add(base, ar);
                            else pool.emit_sub(base, ar);
                        }
                    }
                }
            }
            if (!pool.has(h)) {
                // Compare binary prefix harvest vs direct bank-beam
                synthesize_via_bank_beam(pool, ctx, tbl, h, beam_width, 12);
            }
        }
        add_tree_anchor(h);
    }

    // Rebuild BankContext with lean core + top selected hubs (capped <= 28 for tight register pressure!)
    {
        std::vector<u64> bank_vals;
        std::unordered_set<u64> seen_bv;
        auto push_bv = [&](u64 v) {
            if (v >= 1 && v <= pool.limit && pool.has(v) && seen_bv.insert(v).second && bank_vals.size() < 28) {
                bank_vals.push_back(v);
            }
        };
        for (u64 sv : pool.starts) push_bv(sv);
        for (size_t i = 0; i < std::min<size_t>(tree_anchors.size(), 8); ++i) push_bv(tree_anchors[i]);
        for (u64 v : small_core) push_bv(v);
        ctx.build(bank_vals, pool.limit, 6);
    }

    // 6. Emit ONLY genuinely profitable hub-covered targets via Exact Quotient-Chain & Remainder-Chain DAG!
    //    Verify non-trivial assignments against dry-run Bank-Beam so expensive remainders NEVER regress!
    std::vector<std::vector<size_t>> by_hub(selected_hubs.size());
    std::vector<u64> all_remainders;
    for (size_t ti = 0; ti < nT; ++ti) {
        const auto& a = best_assign[ti];
        if (a.hub_slot < 0) continue;
        u64 ar_eff = a.factored
                         ? static_cast<u64>(a.e_rem >= 0 ? a.e_rem : -a.e_rem)
                         : static_cast<u64>(a.r >= 0 ? a.r : -a.r);
        // Reject noisy huge-remainder hits (e.g. |r| > 10^6 when direct Bank-Beam beats it!)
        bool accept = (a.est_cost <= 4.5);
        if (!accept && a.est_cost <= v2_est_cost(a.target, pool, ctx, tbl) + 0.5) {
            int d_ops = synthesize_via_bank_beam(pool, ctx, tbl, a.target, 16, 12, true);
            if (d_ops < 0 || a.est_cost + 0.3 < static_cast<double>(d_ops)) {
                accept = true;
            }
        }
        if (accept && ar_eff < a.target / 8) {
            by_hub[static_cast<size_t>(a.hub_slot)].push_back(ti);
            if (!a.factored) {
                u64 ar = static_cast<u64>(a.r >= 0 ? a.r : -a.r);
                if (ar > 0) all_remainders.push_back(ar);
            } else {
                u64 ad = static_cast<u64>(a.d_shift >= 0 ? a.d_shift : -a.d_shift);
                u64 ae = static_cast<u64>(a.e_rem >= 0 ? a.e_rem : -a.e_rem);
                if (ad > 0) all_remainders.push_back(ad);
                if (ae > 0) all_remainders.push_back(ae);
            }
        }
    }

    // 6a. Emit joint remainders FIRST (shares 531 -> 1062 = 2*531, shared GCDs, small shifts!)
    emit_joint_aux_chain(pool, ctx, tbl, all_remainders, beam_width);

    // 6b. For each hub, emit its quotient-chain multiples {q * H} and then its assigned targets!
    for (size_t hi = 0; hi < selected_hubs.size(); ++hi) {
        if (by_hub[hi].empty()) continue;
        u64 H = selected_hubs[hi].h;
        if (!pool.has(H)) continue;

        std::vector<u64> qs_direct;
        for (size_t ti : by_hub[hi]) {
            const auto& a = best_assign[ti];
            if (!a.factored && a.q > 1) qs_direct.push_back(a.q);
        }
        std::vector<u64> built_mults;
        emit_hub_multiples_chain(pool, ctx, tbl, H, qs_direct, built_mults, beam_width);
        for (u64 mv : built_mults) add_tree_anchor(mv);

        for (size_t ti : by_hub[hi]) {
            const auto& a = best_assign[ti];
            u64 t = a.target;
            if (pool.has(t) || pool.add_checked(t)) {
                add_tree_anchor(t);
                continue;
            }
            if (!a.factored) {
                u64 base = (a.q == 1) ? H : (a.q * H);
                if (!pool.has(base) && a.q > 1) {
                    if (!pool.has(a.q)) synthesize_via_bank_beam(pool, ctx, tbl, a.q, beam_width, 10);
                    pool.emit_mul(a.q, H);
                }
                if (pool.has(base) && a.r != 0) {
                    u64 ar = static_cast<u64>(a.r > 0 ? a.r : -a.r);
                    if (!pool.has(ar)) synthesize_via_bank_beam(pool, ctx, tbl, ar, beam_width, 10);
                    if (a.r > 0) pool.emit_add(base, ar);
                    else pool.emit_sub(base, ar);
                }
            } else {
                u64 ad = static_cast<u64>(a.d_shift > 0 ? a.d_shift : -a.d_shift);
                u64 H2 = (a.d_shift > 0) ? (H + ad) : (H - ad);
                if (!pool.has(H2)) {
                    if (!pool.has(ad)) synthesize_via_bank_beam(pool, ctx, tbl, ad, beam_width, 10);
                    if (a.d_shift > 0) pool.emit_add(H, ad);
                    else pool.emit_sub(H, ad);
                }
                if (pool.has(H2)) {
                    if (!pool.has(a.q)) synthesize_via_bank_beam(pool, ctx, tbl, a.q, beam_width, 10);
                    pool.emit_mul(a.q, H2);
                    u64 qH2 = a.q * H2;
                    if (a.e_rem != 0 && pool.has(qH2)) {
                        u64 ae = static_cast<u64>(a.e_rem > 0 ? a.e_rem : -a.e_rem);
                        if (!pool.has(ae)) synthesize_via_bank_beam(pool, ctx, tbl, ae, beam_width, 10);
                        if (a.e_rem > 0) pool.emit_add(qH2, ae);
                        else pool.emit_sub(qH2, ae);
                    }
                    add_tree_anchor(H2);
                }
            }
            if (pool.has(t)) add_tree_anchor(t);
        }
    }

    // 7. Full Prim-Style Target-Tree Synthesis over ALL remaining targets!
    //    Reuses ALL hubs, hub-multiples, AND newly emitted targets via shift/affine/factored/div/prod edges,
    //    with dry-run Bank-Beam comparison AND register-aware bank retirement when targets >= 24!
    std::vector<u64> rem_t;
    for (u64 t : uniq_t) {
        if (!pool.has(t) && !pool.add_checked(t)) rem_t.push_back(t);
        else add_tree_anchor(t);
    }
    if (rem_t.empty()) return;

    struct V2TreeEdge {
        int kind = 0; // 0=direct, 1=shift, 2=affine, 3=factored, 4=div, 5=prod(u1*u2+-e)
        double est = 1e9;
        u64 u = 0;
        u64 u2 = 0;
        u64 q = 1;
        i64 d = 0;
        i64 e = 0;
    };

    auto best_edge_for = [&](u64 t) -> V2TreeEdge {
        V2TreeEdge best;
        best.kind = 0;
        best.est = ctx.quick_est_cost(t);
        if (best.est <= 1.5) return best;

        for (u64 u : tree_anchors) {
            if (u == t) { best = V2TreeEdge{1, 0.0, u, 0, 1, 0, 0}; return best; }
            if (u > t && u % t == 0) {
                u64 q = u / t;
                double c = 1.0 + ctx.quick_est_cost(q);
                if (c < best.est) best = V2TreeEdge{4, c, u, 0, q, 0, 0};
            }
            u64 diff = (t > u) ? (t - u) : (u - t);
            if (diff < t / 4) {
                double c = 1.0 + ctx.quick_est_cost(diff);
                if (c < best.est) {
                    best = V2TreeEdge{1, c, u, 0, 1, (t > u) ? static_cast<i64>(diff) : -static_cast<i64>(diff), 0};
                }
            }
            if (u >= 64 && t * 2 >= u) {
                u64 q = 0; i64 r = 0;
                signed_divmod_safe(t, u, pool.limit, q, r);
                if (q >= 1) {
                    u64 ar = static_cast<u64>(r >= 0 ? r : -r);
                    if (ar < t / 4) {
                        double c = (q > 1 ? 1.0 + ctx.quick_est_cost(q) : 0.0) +
                                   (ar > 0 ? 1.0 + ctx.quick_est_cost(ar) : 0.0);
                        if (c < best.est) best = V2TreeEdge{2, c, u, 0, q, 0, r};
                    }
                    if (q >= 2 && ar > 0 && ar < t / 2 && q <= (1ULL << 40)) {
                        i64 sq = static_cast<i64>(q);
                        i64 d = (r >= 0) ? (r + sq / 2) / sq : -((-r + sq / 2) / sq);
                        if (d != 0) {
                            i64 e = r - d * sq;
                            bool h_ok = (d > 0) ? (u <= pool.limit - static_cast<u64>(d))
                                                : (u > static_cast<u64>(-d));
                            if (h_ok) {
                                u64 H2 = (d > 0) ? (u + static_cast<u64>(d)) : (u - static_cast<u64>(-d));
                                u128 qH2 = static_cast<u128>(q) * H2;
                                if (qH2 >= 1 && qH2 <= pool.limit) {
                                    u64 ad = static_cast<u64>(d > 0 ? d : -d);
                                    u64 ae = static_cast<u64>(e >= 0 ? e : -e);
                                    double h_c = pool.has(H2) ? 0.0 : (1.0 + ctx.quick_est_cost(ad));
                                    double c = h_c + 1.0 + ctx.quick_est_cost(q) +
                                               (ae > 0 ? 1.0 + ctx.quick_est_cost(ae) : 0.0);
                                    if (c < best.est) best = V2TreeEdge{3, c, u, H2, q, d, e};
                                }
                            }
                        }
                    }
                }
            }
        }
        // Product of two anchors: t = u1 * u2 +- r
        const size_t na = tree_anchors.size();
        for (size_t i = 0; i < na; ++i) {
            u64 u1 = tree_anchors[i];
            if (u1 < 16 || static_cast<u128>(u1) * u1 > static_cast<u128>(t) * 2) continue;
            for (size_t j = i; j < na; ++j) {
                u64 u2 = tree_anchors[j];
                u128 p128 = static_cast<u128>(u1) * u2;
                if (p128 > pool.limit) continue;
                u64 p = static_cast<u64>(p128);
                u64 diff = (t > p) ? (t - p) : (p - t);
                if (diff <= t / 32) {
                    double c = 1.0 + (diff > 0 ? 1.0 + ctx.quick_est_cost(diff) : 0.0);
                    if (c < best.est) {
                        best = V2TreeEdge{5, c, u1, u2, 1, 0, (t >= p) ? static_cast<i64>(diff) : -static_cast<i64>(diff)};
                    }
                }
            }
        }
        return best;
    };

    auto emit_small_val = [&](u64 v) {
        if (v == 0 || pool.has(v)) return;
        if (pool.add_checked(v)) { ctx.promote_emitted_off1(v); return; }
        synthesize_via_bank_beam(pool, ctx, tbl, v, 18, 11);
        ctx.promote_emitted_off1(v);
    };

    std::vector<uint8_t> rdone(rem_t.size(), 0);
    size_t rdone_cnt = 0;
    int total_done_targets = static_cast<int>(nT - rem_t.size());

    while (rdone_cnt < rem_t.size()) {

        int best_idx = -1;
        V2TreeEdge best_e;
        double best_score = 1e9;
        int smallest_idx = -1;

        for (size_t i = 0; i < rem_t.size(); ++i) {
            if (rdone[i]) continue;
            if (smallest_idx < 0) smallest_idx = static_cast<int>(i);
            V2TreeEdge e = best_edge_for(rem_t[i]);
            if (e.kind != 0) {
                double direct_est = ctx.quick_est_cost(rem_t[i]);
                if (e.est <= 5.5 || e.est + 1.2 < direct_est) {
                    if (e.est < best_score) {
                        best_score = e.est;
                        best_idx = static_cast<int>(i);
                        best_e = e;
                    }
                }
            }
        }

        if (best_idx < 0) {
            best_idx = smallest_idx;
            best_e = best_edge_for(rem_t[static_cast<size_t>(best_idx)]);
        }

        u64 t = rem_t[static_cast<size_t>(best_idx)];
        if (pool.has(t) || pool.add_checked(t)) {
            rdone[static_cast<size_t>(best_idx)] = 1;
            ++rdone_cnt;
            ++total_done_targets;
            add_tree_anchor(t);
            continue;
        }

        bool use_direct = (best_e.kind == 0);
        if (!use_direct && best_e.est >= 4.5) {
            int d_ops = synthesize_via_bank_beam(pool, ctx, tbl, t, 18, 12, true);
            if (d_ops >= 0 && static_cast<double>(d_ops) <= best_e.est) {
                use_direct = true;
            }
        }

        if (use_direct) {
            synthesize_via_bank_beam(pool, ctx, tbl, t, beam_width, 13);
        } else if (best_e.kind == 1) {
            u64 ad = static_cast<u64>(best_e.d >= 0 ? best_e.d : -best_e.d);
            emit_small_val(ad);
            if (best_e.d > 0) pool.emit_add(best_e.u, ad);
            else if (best_e.d < 0) pool.emit_sub(best_e.u, ad);
        } else if (best_e.kind == 2) {
            u64 base = best_e.u;
            if (best_e.q > 1) {
                emit_small_val(best_e.q);
                pool.emit_mul(best_e.q, best_e.u);
                base = best_e.q * best_e.u;
            }
            if (best_e.e != 0) {
                u64 ae = static_cast<u64>(best_e.e > 0 ? best_e.e : -best_e.e);
                emit_small_val(ae);
                if (best_e.e > 0) pool.emit_add(base, ae);
                else pool.emit_sub(base, ae);
            }
        } else if (best_e.kind == 3) {
            u64 H2 = best_e.u2;
            if (!pool.has(H2)) {
                u64 ad = static_cast<u64>(best_e.d > 0 ? best_e.d : -best_e.d);
                emit_small_val(ad);
                if (best_e.d > 0) pool.emit_add(best_e.u, ad);
                else pool.emit_sub(best_e.u, ad);
            }
            if (pool.has(H2) && best_e.e == 0) add_tree_anchor(H2);
            emit_small_val(best_e.q);
            pool.emit_mul(best_e.q, H2);
            u64 qH2 = best_e.q * H2;
            if (best_e.e != 0) {
                u64 ae = static_cast<u64>(best_e.e > 0 ? best_e.e : -best_e.e);
                emit_small_val(ae);
                if (best_e.e > 0) pool.emit_add(qH2, ae);
                else pool.emit_sub(qH2, ae);
            }
        } else if (best_e.kind == 4) {
            emit_small_val(best_e.q);
            pool.emit_div(best_e.u, best_e.q);
        } else if (best_e.kind == 5) {
            pool.emit_mul(best_e.u, best_e.u2);
            u64 p = best_e.u * best_e.u2;
            if (best_e.e != 0) {
                u64 ae = static_cast<u64>(best_e.e > 0 ? best_e.e : -best_e.e);
                emit_small_val(ae);
                if (best_e.e > 0) pool.emit_add(p, ae);
                else pool.emit_sub(p, ae);
            }
        }

        if (!pool.has(t)) synthesize_via_bank_beam(pool, ctx, tbl, t, beam_width, 13);
        rdone[static_cast<size_t>(best_idx)] = 1;
        ++rdone_cnt;
        ++total_done_targets;
        add_tree_anchor(t);
    }
}

// ============================================================================
// Flagship Solver #2: Shifted-Factor Steiner DAG + Prime-Power Sharing (All <= 10^18!)
// ============================================================================
// Factors T_i AND ceiling-safe shifted T_i + c (|c| <= 64) using primes <= 1021 +
// shared large primes + M1 hubs + bounded Pollard-Rho; feeds ALL shifted & unshifted
// factor bags into ONE Re-Pair Steiner hypergraph; builds large prime leaves via
// Bank-Beam instead of naive binary chains!
inline void solve_mult_shifted_steiner_v2(ValuePool& pool,
                                          const SmallCostTable& tbl,
                                          const std::vector<u64>& targets,
                                          const std::vector<MdlHub>& hubs,
                                          int max_contractions = 24,
                                          int beam_width = 22,
                                          int num_regs = 48,
                                          bool tight_mode = false) {
    std::vector<u64> missing;
    for (u64 t : targets) {
        if (t >= 1 && t <= pool.limit && !pool.has(t)) missing.push_back(t);
    }
    if (missing.empty()) return;
    std::sort(missing.begin(), missing.end());
    missing.erase(std::unique(missing.begin(), missing.end()), missing.end());
    const size_t nM = missing.size();

    // 1. Fast unshifted shared factorization (primes <= 1021 + pairwise GCDs + bounded Pollard-Rho <= 1e11)
    auto ff = factorize_shared_fast(missing);

    // Upgrade trial division up to 1021 on unfactored cofactors > 257
    const auto& primes_16k = small_primes_16k();
    for (size_t i = 0; i < nM; ++i) {
        std::vector<std::pair<u64, int>> expanded;
        for (auto& [p, e] : ff.factors[i]) {
            if (p > 257 && !is_prime(p)) {
                u64 rem = p;
                for (uint32_t sp : primes_16k) {
                    if (sp > 1021 || static_cast<u64>(sp) * sp > rem) break;
                    if (rem % sp == 0) {
                        int se = 0;
                        while (rem % sp == 0) { rem /= sp; ++se; }
                        expanded.push_back({sp, se * e});
                    }
                }
                if (rem > 1) {
                    if (rem <= 100000000000ULL) {
                        auto rf = factorize(rem);
                        for (auto& [rp, re] : rf) expanded.push_back({rp, re * e});
                    } else {
                        expanded.push_back({rem, e});
                    }
                }
            } else {
                expanded.push_back({p, e});
            }
        }
        std::sort(expanded.begin(), expanded.end());
        std::vector<std::pair<u64, int>> merged;
        for (auto& [p, e] : expanded) {
            if (!merged.empty() && merged.back().first == p) merged.back().second += e;
            else merged.push_back({p, e});
        }
        ff.factors[i] = std::move(merged);
    }

    // Recompute prime frequencies across unshifted factorizations
    std::unordered_map<u64, int> pfreq;
    for (size_t i = 0; i < nM; ++i) {
        for (auto& [p, e] : ff.factors[i]) {
            (void)e;
            pfreq[p]++;
        }
    }

    // Collect known shared large primes (> 257 with freq >= 2) and strong M1 hubs
    std::vector<u64> shared_big_primes;
    for (const auto& [p, cnt] : pfreq) {
        if (cnt >= 2 && p > 257) shared_big_primes.push_back(p);
    }
    std::sort(shared_big_primes.begin(), shared_big_primes.end());

    std::vector<u64> m1_hubs;
    for (size_t hi = 0; hi < std::min<size_t>(hubs.size(), 6); ++hi) {
        if (hubs[hi].mdl >= 14.0 && hubs[hi].d >= 64 && hubs[hi].d <= pool.limit) {
            bool dup = false;
            for (u64 prev : m1_hubs) {
                if (hubs[hi].d % prev == 0 || prev % hubs[hi].d == 0) { dup = true; break; }
            }
            if (!dup) m1_hubs.push_back(hubs[hi].d);
            if (m1_hubs.size() >= 3) break;
        }
    }

    // 2. Shifted-Factor Discovery: for each target T_i, compare shift=0 vs ceiling-safe shifts c in [-64, +64]!
    struct ShiftedChoice {
        i64 shift = 0;                // U = T + shift (so T = U - shift)
        std::vector<u64> shared_bag;  // prime/hub factors entering Steiner hypergraph
        u64 sp = 1;                   // product of shared_bag
        u64 uc = 1;                   // unshared cofactor
        double score = 1e9;
    };

    auto score_factor_split = [&](const std::vector<std::pair<u64, int>>& fac, i64 shift) -> ShiftedChoice {
        ShiftedChoice ch;
        ch.shift = shift;
        double sc = 0.0;
        u64 ac = static_cast<u64>(shift >= 0 ? shift : -shift);
        if (ac > 0) {
            sc += 1.0 + ((ac <= SmallCostTable::MAX_SMALL && tbl.dist[ac] < 255)
                             ? static_cast<double>(tbl.dist[ac]) * 0.65
                             : 2.5);
        }
        int n_shared = 0;
        for (const auto& [p, e] : fac) {
            bool is_shared = (p <= 13) || (pfreq.count(p) && pfreq.at(p) >= 2) ||
                             (std::find(m1_hubs.begin(), m1_hubs.end(), p) != m1_hubs.end());
            if (is_shared) {
                for (int k = 0; k < e; ++k) {
                    ch.shared_bag.push_back(p);
                    ch.sp *= p;
                    ++n_shared;
                }
                sc += e * (p <= 19 ? 0.50 : (p <= 67 ? 0.62 : 0.78));
            } else {
                for (int k = 0; k < e; ++k) ch.uc *= p;
            }
        }
        if (ch.uc > 1) {
            if (ch.uc <= SmallCostTable::MAX_SMALL && tbl.dist[ch.uc] < 255) {
                sc += static_cast<double>(tbl.dist[ch.uc]) + (ch.sp > 1 ? 1.0 : 0.0);
            } else {
                sc += 0.22 * bit_len(ch.uc) + 2.5 + (ch.sp > 1 ? 1.0 : 0.0);
            }
        }
        if (n_shared > 0) sc = std::max(0.0, sc - 0.35);
        ch.score = sc;
        return ch;
    };

    std::vector<ShiftedChoice> choices(nM);
    std::vector<std::pair<u64, int>> tmp_pf;
    for (size_t i = 0; i < nM; ++i) {
        u64 T = missing[i];
        choices[i] = score_factor_split(ff.factors[i], 0);

        // Only scan shifts when unshifted has a non-trivial unshared cofactor (> 32)
        if (choices[i].uc > 32) {
            constexpr int MAX_SHIFT = 64;
            for (int dc = 1; dc <= MAX_SHIFT; ++dc) {
                for (int sgn : {-1, +1}) {
                    if (sgn < 0 && T <= static_cast<u64>(dc) + 1) continue;
                    if (sgn > 0 && T > pool.limit - static_cast<u64>(dc)) continue;
                    u64 U = (sgn > 0) ? (T + static_cast<u64>(dc)) : (T - static_cast<u64>(dc));
                    // Quick check: must be divisible by >= 2 small factors or a shared big prime / M1 hub
                    u64 rem = U;
                    tmp_pf.clear();
                    for (u64 h : m1_hubs) {
                        if (rem >= h && rem % h == 0) {
                            int e = 0;
                            while (rem % h == 0) { rem /= h; ++e; }
                            tmp_pf.push_back({h, e});
                        }
                    }
                    for (u64 p : shared_big_primes) {
                        if (p > rem) break;
                        if (rem % p == 0) {
                            int e = 0;
                            while (rem % p == 0) { rem /= p; ++e; }
                            tmp_pf.push_back({p, e});
                        }
                    }
                    // Trial divide primes <= 109 (fast!)
                    for (uint32_t sp : primes_16k) {
                        if (sp > 109 || static_cast<u64>(sp) * sp > rem) break;
                        if (rem % sp == 0) {
                            int e = 0;
                            while (rem % sp == 0) { rem /= sp; ++e; }
                            tmp_pf.push_back({sp, e});
                        }
                    }
                    if (rem > 1 && rem <= 109) {
                        tmp_pf.push_back({rem, 1});
                        rem = 1;
                    }
                    // If rem dropped dramatically (<= 10^6), finish factoring it!
                    if (rem > 109 && rem <= 1000000ULL) {
                        auto rf = factorize(rem);
                        for (auto& pe : rf) tmp_pf.push_back(pe);
                        rem = 1;
                    }
                    if (rem > 1) tmp_pf.push_back({rem, 1});

                    auto cand = score_factor_split(tmp_pf, static_cast<i64>(sgn * dc));
                    if (cand.score + 0.5 < choices[i].score) {
                        choices[i] = std::move(cand);
                    }
                }
            }
        }
    }

    // 2b. Second-pass pairwise GCD across remaining large unshared cofactors (catches newly aligned shifted targets!)
    std::unordered_set<u64> new_shared;
    for (size_t i = 0; i < nM; ++i) {
        if (choices[i].uc <= 257) continue;
        for (size_t j = i + 1; j < nM; ++j) {
            if (choices[j].uc <= 257) continue;
            u64 g = std::gcd(choices[i].uc, choices[j].uc);
            if (g >= 17) {
                auto gf = factorize(g);
                for (auto& [p, e] : gf) {
                    (void)e;
                    if (p >= 17) new_shared.insert(p);
                }
            }
        }
    }
    if (!new_shared.empty()) {
        for (u64 p : new_shared) {
            for (size_t i = 0; i < nM; ++i) {
                while (choices[i].uc >= p && choices[i].uc % p == 0) {
                    choices[i].uc /= p;
                    choices[i].sp *= p;
                    choices[i].shared_bag.push_back(p);
                }
            }
        }
    }

    // 3. Build joint Re-Pair Steiner hypergraph FIRST without bloating pool with unused small constants!
    std::vector<ProductTask> tasks;
    for (size_t i = 0; i < nM; ++i) {
        if (choices[i].shared_bag.size() >= 2 && choices[i].sp <= pool.limit) {
            tasks.push_back({choices[i].sp, choices[i].shared_bag});
        }
    }

    auto plan = build_steiner_plan(tasks, pool.vals, pool.limit, max_contractions);

    // Synthesize ONLY the actually-needed Steiner leaves: small leaves (<= 4096) jointly,
    // large leaves (> 4096) via a lean BankContext over starts + small_leaves!
    std::vector<u64> small_leaves, big_leaves;
    for (u64 lv : plan.leaves) {
        if (lv <= 4096) small_leaves.push_back(lv);
        else big_leaves.push_back(lv);
    }
    pool.ensure_joint_set(small_leaves, tbl);
    if (!big_leaves.empty()) {
        std::vector<u64> core_b;
        for (u64 sv : pool.starts) core_b.push_back(sv);
        for (u64 lv : small_leaves) if (pool.has(lv)) core_b.push_back(lv);
        if (core_b.size() < 8) {
            std::vector<u64> tiny_sm = {1, 2, 3, 4, 6, 8};
            pool.ensure_joint_set(tiny_sm, tbl);
            for (u64 v : tiny_sm) if (pool.has(v)) core_b.push_back(v);
        }
        BankContext leaf_ctx;
        leaf_ctx.build(core_b, pool.limit, 4);
        emit_joint_aux_chain(pool, leaf_ctx, tbl, big_leaves, beam_width);
    }

    // Emit contractions + task products
    emit_steiner_plan(pool, tbl, tasks, plan);

    // Only build extra small core constants if >= 4 targets still need big residual cofactor synthesis!
    int big_rem_cnt = 0;
    for (size_t i = 0; i < nM; ++i) {
        if (!pool.has(missing[i]) && choices[i].uc > 64) ++big_rem_cnt;
    }
    std::vector<u64> sm;
    if (big_rem_cnt >= 4) {
        sm = {1, 2, 3, 4, 5, 6, 8, 9, 10, 12, 16, 32};
        pool.ensure_joint_set(sm, tbl);
    }

    // 4. Build final compact BankContext from starts + Steiner leaves + contractions + hubs!
    const size_t bank_cap = tight_mode ? 16 : 26;
    const size_t prom_cap = tight_mode ? 0 : 6;
    std::vector<u64> final_b;
    std::unordered_set<u64> seen_b;
    auto add_b = [&](u64 v) {
        if (v >= 1 && v <= pool.limit && pool.has(v) && seen_b.insert(v).second && final_b.size() < bank_cap) {
            final_b.push_back(v);
        }
    };
    for (u64 sv : pool.starts) add_b(sv);
    for (u64 lv : plan.leaves) add_b(lv);
    for (const auto& c : plan.contractions) add_b(c[2]);
    for (u64 v : sm) add_b(v);
    for (u64 h : m1_hubs) if (pool.has(h)) add_b(h);

    BankContext ctx;
    ctx.build(final_b, pool.limit, prom_cap);

    // 5. Emit targets in ascending / phased order (strictly <= 48 regs in tight mode!)
    const bool use_phased = (tight_mode && nM >= 18);
    const size_t anchor_cap = tight_mode ? 0 : 8;

    std::vector<size_t> ord(nM);
    std::iota(ord.begin(), ord.end(), 0);
    std::sort(ord.begin(), ord.end(), [&](size_t a, size_t b) {
        if (use_phased) {
            bool ha = (choices[a].sp > 1);
            bool hb = (choices[b].sp > 1);
            if (ha != hb) return ha > hb;
            return missing[a] > missing[b];
        }
        if (choices[a].uc != choices[b].uc) return choices[a].uc < choices[b].uc;
        return missing[a] < missing[b];
    });

    std::vector<u64> built_targets;
    int done_cnt = 0;

    for (size_t i : ord) {
        u64 T = missing[i];
        if (use_phased && done_cnt >= 18) {
            int free_after_t = num_regs - (done_cnt + 4);
            int target_live = std::max(10, std::min(16, free_after_t));
            int cur_live = static_cast<int>(ctx.bank.size() + ctx.promoted_cnt + ctx.live_anchors.size());
            if (cur_live > target_live) {
                auto sub = BankContext::select_core_subset(ctx.bank, static_cast<size_t>(target_live));
                ctx.retire_to_core(sub, 0);
            }
        }

        if (pool.has(T) || pool.add_checked(T)) {
            ++done_cnt;
            built_targets.push_back(T);
            int cur_live = static_cast<int>(ctx.bank.size() + ctx.promoted_cnt + ctx.live_anchors.size());
            if (!use_phased || done_cnt + cur_live + 7 < num_regs) ctx.add_live_anchor(T, anchor_cap);
            continue;
        }

        const auto& ch = choices[i];
        u64 ac = static_cast<u64>(ch.shift >= 0 ? ch.shift : -ch.shift);

        // Way 1: Chosen shifted/unshifted Steiner product (sp * uc - shift)
        int cost_w1 = 999;
        if (ch.sp > 1 && pool.has(ch.sp)) {
            int c_uc = 0;
            if (ch.uc > 1 && !pool.has(ch.uc)) {
                int r = synthesize_via_bank_beam(pool, ctx, tbl, ch.uc, beam_width, 11, true);
                if (r < 0) c_uc = 999;
                else c_uc = r + 1; // +1 for sp * uc
            } else if (ch.uc > 1) {
                c_uc = 1;
            }
            int c_sh = 0;
            if (ac > 0) {
                c_sh = 1 + (pool.has(ac) ? 0 : ((ac <= SmallCostTable::MAX_SMALL && tbl.dist[ac] < 255) ? tbl.dist[ac] : 3));
            }
            if (c_uc < 900) cost_w1 = c_uc + c_sh;
        }

        // Way 2: Exact target-to-target ratio T = (T_prev / v) * u (ceiling-safe!)
        int cost_w2 = 999;
        u64 ratio_prev = 0, ratio_v = 1, ratio_u = 1;
        for (u64 tp : built_targets) {
            u64 g = std::gcd(T, tp);
            if (g < 16) continue;
            u64 v = tp / g;
            u64 u = T / g;
            if (v <= 256 && u <= 256 && (v > 1 || u > 1)) {
                int cv = (v == 1) ? 0 : (1 + static_cast<int>(std::ceil(v2_est_cost(v, pool, ctx, tbl))));
                int cu = (u == 1) ? 0 : (1 + static_cast<int>(std::ceil(v2_est_cost(u, pool, ctx, tbl))));
                // (tp / v) * u is always <= max(tp, T) <= limit!
                if (cv + cu < cost_w2) {
                    cost_w2 = cv + cu;
                    ratio_prev = tp; ratio_v = v; ratio_u = u;
                }
            }
        }

        // Way 3: Direct Bank-Beam on T
        int cost_w3 = synthesize_via_bank_beam(pool, ctx, tbl, T, beam_width, 12, true);
        if (cost_w3 < 0) cost_w3 = 999;

        int min_c = std::min({cost_w1, cost_w2, cost_w3});
        if (min_c == cost_w2 && cost_w2 < 999) {
            u64 base = ratio_prev;
            if (ratio_v > 1) {
                if (!pool.has(ratio_v)) synthesize_via_bank_beam(pool, ctx, tbl, ratio_v, beam_width, 10);
                pool.emit_div(ratio_prev, ratio_v);
                base = ratio_prev / ratio_v;
            }
            if (ratio_u > 1 && pool.has(base)) {
                if (!pool.has(ratio_u)) synthesize_via_bank_beam(pool, ctx, tbl, ratio_u, beam_width, 10);
                pool.emit_mul(base, ratio_u);
            }
        } else if (min_c == cost_w1 && cost_w1 < 999) {
            u64 U = ch.sp;
            if (ch.uc > 1) {
                if (!pool.has(ch.uc)) synthesize_via_bank_beam(pool, ctx, tbl, ch.uc, beam_width, 11, false);
                if (pool.has(ch.uc)) {
                    ctx.add_live_anchor(ch.uc, anchor_cap);
                    pool.emit_mul(ch.sp, ch.uc);
                    U = ch.sp * ch.uc;
                }
            }
            if (ac > 0 && pool.has(U)) {
                if (!pool.has(ac)) pool.ensure_value(ac, tbl);
                if (ch.shift > 0) pool.emit_sub(U, ac);
                else pool.emit_add(U, ac);
            }
        } else {
            synthesize_via_bank_beam(pool, ctx, tbl, T, beam_width, 12, false);
        }

        if (!pool.has(T)) synthesize_via_bank_beam(pool, ctx, tbl, T, beam_width, 13, false);
        if (pool.has(T)) {
            ++done_cnt;
            built_targets.push_back(T);
            int cur_live = static_cast<int>(ctx.bank.size() + ctx.promoted_cnt + ctx.live_anchors.size());
            if (!use_phased || done_cnt + cur_live + 7 < num_regs) ctx.add_live_anchor(T, anchor_cap);
        }
    }
}

}  // namespace struct_solver
