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
#include "bank_beam.hpp"
#include "shared_solver.hpp"
#include "recursive_hub_v2.hpp"
#include "rational_hub_v3.hpp"
#include "offset_compress_v4.hpp"

namespace struct_solver {

// ============================================================================
// StructSolver v4 — Component 1: Multi-Hub & Pre-Multiplication Perturbed-Hub
// Recovery + Joint Cross-Hub Pooled Multiplier-Chain Steiner Synthesis
// ============================================================================

struct ChildHubPlanV4 {
    int target_idx = -1;
    u64 target = 0;
    int hub_slot = -1;
    u64 q = 1;            // primary multiplier M_i
    i64 r = 0;            // leaf residual T - q * H
    bool use_pre = false; // true => T = q * (H + d_pre) + d_post
    i64 d_pre = 0;
    i64 d_post = 0;
    double est_cost = 1e9;
};

struct MultiHubClusterV4 {
    u64 H = 0;
    double net_saving = 0.0;
    double hub_cost = 0.0;
    std::vector<ChildHubPlanV4> members;
};

// Evaluate a single target t against hub h, comparing:
//   (1) Direct form: T = q * h + r
//   (2) Pre-multiplication perturbed form: T = q * (h + d_pre) + d_post (testing d0-1, d0, d0+1!)
inline ChildHubPlanV4 eval_child_on_hub_v4(int ti,
                                           u64 t,
                                           int hub_slot,
                                           u64 h,
                                           u64 limit,
                                           const ValuePool& pool,
                                           const DagOffsetBank& bank,
                                           const BankContext& ctx,
                                           const SmallCostTable& tbl,
                                           const std::unordered_set<u64>* pooled_mults = nullptr,
                                           int bank_depth = 2) {
    ChildHubPlanV4 best;
    best.target_idx = ti;
    best.target = t;
    best.hub_slot = hub_slot;
    best.est_cost = 1e9;

    if (h < 32 || t * 2 < h) return best;

    u64 q = 0;
    i64 r = 0;
    signed_divmod_safe(t, h, limit, q, r);
    if (q == 0 || q > 1048576ULL) return best;

    auto mult_cost = [&](u64 m) -> double {
        if (m <= 1) return 0.0;
        if (bank.has_k(m)) return 0.0;
        if (pooled_mults && pooled_mults->count(m)) return 0.15; // amortized across hubs!
        if (bank.find_d1(m) != nullptr) return 1.0;
        return std::min(est_offset_cost_v4(m, bank, tbl, 1), v2_est_cost(m, pool, ctx, tbl));
    };

    auto off_cost = [&](u64 v) -> double {
        if (v == 0) return 0.0;
        double c1 = est_offset_cost_v4(v, bank, tbl, bank_depth);
        double c2 = v2_est_cost(v, pool, ctx, tbl);
        return std::min(c1, c2);
    };

    u64 ar = static_cast<u64>(r >= 0 ? r : -r);
    double qc = (q == 1) ? 0.0 : (1.0 + mult_cost(q));

    // (1) Direct form: T = q * h + r
    if (ar < t / 3) {
        double c = qc + (ar == 0 ? 0.0 : (1.0 + off_cost(ar)));
        best.q = q;
        best.r = r;
        best.use_pre = false;
        best.est_cost = c;
    }

    // (2) Pre-multiplication perturbed form: T = q * (h + d_pre) + d_post!
    // Check d0 = round(r / q) and neighbors d0 - 1, d0 + 1 (catches exact 0-post or 1-op hits!)
    if (q >= 2 && ar >= 4 && ar < t / 2) {
        i64 sq = static_cast<i64>(q);
        i64 d0 = (r >= 0) ? (r + sq / 2) / sq : -((-r + sq / 2) / sq);
        for (i64 dd = d0 - 1; dd <= d0 + 1; ++dd) {
            if (dd == 0) continue;
            bool h_ok = (dd > 0) ? (h <= limit - static_cast<u64>(dd))
                                 : (h > static_cast<u64>(-dd));
            if (!h_ok) continue;
            u64 H2 = (dd > 0) ? (h + static_cast<u64>(dd)) : (h - static_cast<u64>(-dd));
            u128 qH2 = static_cast<u128>(q) * H2;
            if (qH2 == 0 || qH2 > limit) continue;

            i64 e = r - dd * sq;
            u64 ad = static_cast<u64>(dd > 0 ? dd : -dd);
            u64 ae = static_cast<u64>(e >= 0 ? e : -e);
            if (ad >= h / 4) continue;

            double h2_c = pool.has(H2) ? 0.0 : (1.0 + off_cost(ad));
            double e_c = (ae == 0) ? 0.0 : (1.0 + off_cost(ae));
            double cf = h2_c + qc + e_c;
            if (cf + 0.15 < best.est_cost) {
                best.q = q;
                best.r = r;
                best.use_pre = true;
                best.d_pre = dd;
                best.d_post = e;
                best.est_cost = cf;
            }
        }
    }

    return best;
}

// Jointly optimize exact integer base H* for a cluster of (target_idx, q) pairs,
// explicitly accounting for BOTH direct residuals AND pre-multiplication shifts (H + d_pre)*q + d_post!
inline u64 optimize_hub_base_v4(const std::vector<u64>& T_sorted,
                                const std::vector<std::pair<int, u64>>& idx_q,
                                u64 limit,
                                const ValuePool& pool,
                                const DagOffsetBank& bank,
                                const BankContext& ctx,
                                const SmallCostTable& tbl,
                                std::vector<ChildHubPlanV4>& out_members,
                                const std::unordered_set<u64>* pooled_mults = nullptr,
                                bool fine_tune = false) {
    out_members.clear();
    if (idx_q.empty()) return 0;

    std::vector<u64> cands;
    cands.reserve(idx_q.size() * 4 + 48);
    std::unordered_set<u64> seen;
    auto push_h = [&](u64 h) {
        if (h >= 32 && h <= limit && seen.insert(h).second) cands.push_back(h);
    };

    // Collect exact rounded/floor/ceil quotients from every member
    std::vector<std::pair<u64, u64>> weighted_hs;
    weighted_hs.reserve(idx_q.size());
    u128 w_sum_num = 0, w_sum_den = 0;
    for (const auto& [ti, q] : idx_q) {
        if (q == 0) continue;
        u64 t = T_sorted[static_cast<size_t>(ti)];
        u64 hf = t / q;
        u64 hr = (t + q / 2) / q;
        u64 hc = (t + q - 1) / q;
        push_h(hr);
        if (hf != hr) push_h(hf);
        if (hc != hr) push_h(hc);
        u64 w = std::min<u64>(q, 128);
        weighted_hs.emplace_back(hr, w);
        w_sum_num += static_cast<u128>(t) * q;
        w_sum_den += static_cast<u128>(q) * q;
    }

    // Weighted median (robust to a single shifted target like T[4] = H1 + 21741 in scored_0925!)
    if (!weighted_hs.empty()) {
        std::sort(weighted_hs.begin(), weighted_hs.end());
        u64 tot_w = 0;
        for (const auto& [h, w] : weighted_hs) { (void)h; tot_w += w; }
        u64 acc_w = 0;
        u64 med_h = weighted_hs[0].first;
        for (const auto& [h, w] : weighted_hs) {
            acc_w += w;
            if (acc_w * 2 >= tot_w) { med_h = h; break; }
        }
        push_h(med_h);
        int rad = fine_tune ? 16 : 6;
        for (int d = -rad; d <= rad; ++d) {
            if (d < 0 && med_h > static_cast<u64>(-d)) push_h(med_h - static_cast<u64>(-d));
            else if (d > 0 && med_h <= limit - static_cast<u64>(d)) push_h(med_h + static_cast<u64>(d));
        }
    }
    if (w_sum_den > 0) {
        u64 h_ls = static_cast<u64>((w_sum_num + w_sum_den / 2) / w_sum_den);
        push_h(h_ls);
    }

    // In fine_tune mode (when DagOffsetBank already holds all pooled multipliers!),
    // also test shifts snapping leaf residuals r_i to 0 or to existing K values!
    if (fine_tune && !cands.empty()) {
        u64 anchor_h = cands[0];
        if (!weighted_hs.empty()) anchor_h = weighted_hs[weighted_hs.size() / 2].first;
        for (const auto& [ti, q] : idx_q) {
            u64 t = T_sorted[static_cast<size_t>(ti)];
            if (q == 1) {
                push_h(t);
                for (u64 kv : bank.k_small) {
                    if (kv < 2 || kv > 100000ULL) continue;
                    if (t > kv) {
                        u64 h1 = t - kv;
                        u64 diff = (h1 > anchor_h) ? (h1 - anchor_h) : (anchor_h - h1);
                        if (diff < anchor_h / 1000 + 50000ULL) push_h(h1);
                    }
                    if (t <= limit - kv) {
                        u64 h2 = t + kv;
                        u64 diff = (h2 > anchor_h) ? (h2 - anchor_h) : (anchor_h - h2);
                        if (diff < anchor_h / 1000 + 50000ULL) push_h(h2);
                    }
                }
            }
        }
    }

    // Score each candidate H by TRUE joint cost across all members (including shared H+d_pre bonus!)
    u64 best_h = 0;
    double best_score = 1e18;
    std::vector<ChildHubPlanV4> best_mems;
    std::unordered_set<u64> t_set(T_sorted.begin(), T_sorted.end());

    // Cap candidate scan for speed while preserving exact medians & target hits
    if (cands.size() > 96) cands.resize(96);

    for (u64 h : cands) {
        double tot = 0.0;
        std::vector<ChildHubPlanV4> cur_mems;
        cur_mems.reserve(idx_q.size());
        std::unordered_map<u64, int> pre_hub_freq;
        std::unordered_map<u64, int> rem_freq;
        int zero_hits = 0;

        for (const auto& [ti, q_hint] : idx_q) {
            (void)q_hint;
            u64 t = T_sorted[static_cast<size_t>(ti)];
            auto m = eval_child_on_hub_v4(ti, t, 0, h, limit, pool, bank, ctx, tbl,
                                          pooled_mults, fine_tune ? 2 : 1);
            if (m.est_cost > 1e8) {
                tot += 15.0;
                continue;
            }
            tot += m.est_cost;
            if (!m.use_pre) {
                if (m.r == 0) ++zero_hits;
                else {
                    u64 ar = static_cast<u64>(m.r > 0 ? m.r : -m.r);
                    if (ar >= 8) rem_freq[ar]++;
                }
            } else {
                u64 ad = static_cast<u64>(m.d_pre > 0 ? m.d_pre : -m.d_pre);
                u64 H2 = (m.d_pre > 0) ? (h + ad) : (h - ad);
                pre_hub_freq[H2]++;
                if (m.d_post == 0) ++zero_hits;
                else {
                    u64 ae = static_cast<u64>(m.d_post > 0 ? m.d_post : -m.d_post);
                    if (ae >= 8) rem_freq[ae]++;
                }
            }
            cur_mems.push_back(m);
        }

        // Discount shared pre-shifted hubs H + d_pre used by >= 2 children!
        for (const auto& [H2, cnt] : pre_hub_freq) {
            if (cnt >= 2) {
                u64 ad = (H2 > h) ? (H2 - h) : (h - H2);
                double dc = 1.0 + est_offset_cost_v4(ad, bank, tbl, 1);
                tot -= static_cast<double>(cnt - 1) * dc;
            }
        }
        // Discount shared non-trivial offsets
        for (const auto& [ar, cnt] : rem_freq) {
            if (cnt >= 2) {
                tot -= static_cast<double>(cnt - 1) * std::min(2.5, est_offset_cost_v4(ar, bank, tbl, 1));
            }
        }
        // Slight bonus if H is already in pool or equals a target or is even/smooth
        if (pool.has(h)) tot -= 4.0;
        else if (t_set.count(h)) tot -= 0.45;
        tot -= 0.12 * static_cast<double>(zero_hits);

        if (tot < best_score) {
            best_score = tot;
            best_h = h;
            best_mems = std::move(cur_mems);
        }
    }

    out_members = std::move(best_mems);
    return best_h;
}

// Discover multi-hub families (supporting high multipliers up to 524,288, rational ratios q <= 256,
// pre-multiplication perturbed hubs, pairwise GCDs, and Level-2 hub relations)!
inline std::vector<u64> discover_multi_hubs_v4(const std::vector<u64>& T_sorted,
                                               u64 limit,
                                               const ValuePool& pool,
                                               const DagOffsetBank& bank,
                                               const BankContext& ctx,
                                               const SmallCostTable& tbl,
                                               std::vector<MultiHubClusterV4>* out_clusters = nullptr) {
    const int n = static_cast<int>(T_sorted.size());
    if (n < 2) return {};

    std::unordered_set<u64> raw_hubs;
    raw_hubs.reserve(768);
    auto add_raw = [&](u64 h) {
        if (h >= 64 && h <= limit) raw_hubs.insert(h);
    };

    std::vector<RationalFrac> fracs;
    fracs.reserve(24);

    // 1. All-pairs expanded CF (q <= 256, p <= 524288) + direct large integer quotient scan + pairwise GCD!
    for (int i = 0; i < n; ++i) {
        u64 ti = T_sorted[static_cast<size_t>(i)];
        if (ti < 128) continue;
        for (int j = i + 1; j < n; ++j) {
            u64 tj = T_sorted[static_cast<size_t>(j)];
            if (tj <= ti) continue;

            // (a) Pairwise GCD
            u64 g = std::gcd(ti, tj);
            if (g >= 64 && g < ti) add_raw(g);

            // (b) Direct integer multiplier M = round(tj / ti) up to 524288 (catches 108800, 231200!)
            {
                u64 m = (tj + ti / 2) / ti;
                if (m >= 1 && m <= 524288ULL) {
                    u128 mti = static_cast<u128>(m) * ti;
                    u128 diff = (mti >= tj) ? (mti - tj) : (tj - mti);
                    // Allow pre-mul shift |d_pre| <= min(100000, ti / 500) => diff <= m * |d_pre|
                    u128 max_diff = static_cast<u128>(m) * std::min<u64>(100000ULL, std::max<u64>(64ULL, ti / 500));
                    if (diff <= max_diff && diff * 250ULL < tj) {
                        add_raw(ti);
                        u64 h2 = (tj + m / 2) / m;
                        if (h2 >= 64) add_raw(h2);
                    }
                }
            }

            // (c) Expanded CF convergents & semiconvergents (q <= 256, p <= 524288)
            collect_cf_rationals(tj, ti, 256, 524288, fracs);
            for (const auto& f : fracs) {
                u64 p = f.p, q = f.q;
                if (p > 65536 && q > 4) continue;
                i128 diff = static_cast<i128>(q) * tj - static_cast<i128>(p) * ti;
                u128 adiff = static_cast<u128>(diff >= 0 ? diff : -diff);
                u128 scale_den = static_cast<u128>(q) * tj;
                bool tight = (adiff * 25000ULL < scale_den) ||
                             (q <= 32 && p <= 2048 && adiff * 4000ULL < scale_den);
                if (!tight) continue;

                u128 num = static_cast<u128>(ti) * q + static_cast<u128>(tj) * p;
                u128 den = static_cast<u128>(q) * q + static_cast<u128>(p) * p;
                u64 h_est = static_cast<u64>((num + den / 2) / den);
                if (h_est < 64) continue;

                // Verify genuine bit compression (allowing pre-mul shift on large multipliers!)
                i128 ei = static_cast<i128>(ti) - static_cast<i128>(q) * h_est;
                i128 ej = static_cast<i128>(tj) - static_cast<i128>(p) * h_est;
                u64 aei = static_cast<u64>(ei >= 0 ? ei : -ei);
                u64 aej = static_cast<u64>(ej >= 0 ? ej : -ej);
                u64 eff_i = (q >= 2) ? (aei / q + aei % q) : aei;
                u64 eff_j = (p >= 2) ? (aej / p + aej % p) : aej;
                int hb = bit_len(h_est);
                if (bit_len(eff_i) + bit_len(eff_j) + bit_len(p) + bit_len(q) + 6 < hb + std::min(hb, 26)) {
                    if (eff_i < h_est / 8 && eff_j < h_est / 4) {
                        add_raw(h_est);
                        u64 h1 = (ti + q / 2) / q;
                        if (h1 >= 64) add_raw(h1);
                        u64 h2 = (tj + p / 2) / p;
                        if (h2 >= 64) add_raw(h2);
                    }
                }
            }
        }
    }

    // 2. Deduplicate near-identical raw hubs (within 0.08%) and keep top 180 by fast hit count
    std::vector<u64> sorted_raw(raw_hubs.begin(), raw_hubs.end());
    std::sort(sorted_raw.begin(), sorted_raw.end());
    std::vector<u64> dedup_raw;
    dedup_raw.reserve(sorted_raw.size());
    for (u64 h : sorted_raw) {
        if (!dedup_raw.empty()) {
            u64 prev = dedup_raw.back();
            if ((h - prev) * 1250ULL <= prev) continue;
        }
        dedup_raw.push_back(h);
    }

    std::vector<u64> seed_hubs;
    if (dedup_raw.size() <= 240) {
        seed_hubs = std::move(dedup_raw);
    } else {
        std::vector<std::pair<int, u64>> sc_raw;
        sc_raw.reserve(dedup_raw.size());
        for (u64 h0 : dedup_raw) {
            int hits = 0;
            for (u64 t : T_sorted) {
                if (t * 2 < h0) continue;
                u64 q = (t + h0 / 2) / h0;
                if (q == 0 || q > 524288ULL) continue;
                u128 qh = static_cast<u128>(q) * h0;
                u128 ar = (qh >= t) ? (qh - t) : (t - qh);
                // Direct or pre-mul hit!
                if (ar * 16ULL < h0 || (q >= 2 && ar < static_cast<u128>(q) * (h0 / 500 + 1))) ++hits;
            }
            if (hits >= 2) sc_raw.emplace_back(hits * 5 + bit_len(h0) / 4, h0);
        }
        std::sort(sc_raw.rbegin(), sc_raw.rend());
        if (sc_raw.size() > 240) sc_raw.resize(240);
        seed_hubs.reserve(sc_raw.size());
        for (const auto& [sc, h0] : sc_raw) { (void)sc; seed_hubs.push_back(h0); }
    }

    // 3. Expand each seed hub to ALL matching targets (with pre-mul support!), divide out common q GCD,
    //    and jointly refine H*!
    std::vector<MultiHubClusterV4> clusters;
    std::unordered_set<u64> refined_seen;

    for (u64 h0 : seed_hubs) {
        std::vector<std::pair<int, u64>> idx_q;
        for (int i = 0; i < n; ++i) {
            u64 t = T_sorted[static_cast<size_t>(i)];
            if (t * 2 < h0) continue;
            auto m = eval_child_on_hub_v4(i, t, 0, h0, limit, pool, bank, ctx, tbl, nullptr, 1);
            if (m.est_cost > 1e8 || m.q == 0 || m.q > 524288ULL) continue;
            double dir_c = v2_est_cost(t, pool, ctx, tbl);
            if (m.est_cost + 1.0 < dir_c) {
                idx_q.push_back({i, m.q});
            }
        }
        if (idx_q.size() < 2) continue;

        // Divide out gcd of all q if g > 1 and h0 * g <= limit
        u64 g = 0;
        for (const auto& [ti, q] : idx_q) { (void)ti; g = (g == 0) ? q : std::gcd(g, q); }
        if (g > 1 && static_cast<u128>(h0) * g <= limit) {
            for (auto& [ti, q] : idx_q) { (void)ti; q /= g; }
        }

        std::vector<ChildHubPlanV4> mems;
        u64 h_opt = optimize_hub_base_v4(T_sorted, idx_q, limit, pool, bank, ctx, tbl, mems, nullptr, false);
        if (h_opt < 64 || mems.size() < 2 || !refined_seen.insert(h_opt).second) continue;

        double sav = 0.0;
        std::vector<u64> qs;
        for (const auto& m : mems) {
            if (m.q > 1) qs.push_back(m.q);
            double dir_c = v2_est_cost(T_sorted[static_cast<size_t>(m.target_idx)], pool, ctx, tbl);
            if (m.est_cost < dir_c) sav += (dir_c - m.est_cost);
        }
        sav += 0.65 * estimate_quotient_chain_bonus(qs, pool, ctx, tbl);
        double h_cost = v2_est_cost(h_opt, pool, ctx, tbl);
        if (sav > h_cost * 0.60) {
            MultiHubClusterV4 cl;
            cl.H = h_opt;
            cl.net_saving = sav - h_cost;
            cl.hub_cost = h_cost;
            cl.members = std::move(mems);
            clusters.push_back(std::move(cl));
        }
    }

    std::sort(clusters.begin(), clusters.end(), [](const MultiHubClusterV4& a, const MultiHubClusterV4& b) {
        if (std::abs(a.net_saving - b.net_saving) > 0.25) return a.net_saving > b.net_saving;
        return a.members.size() > b.members.size();
    });

    std::vector<u64> all_hubs;
    all_hubs.reserve(clusters.size() + 32);
    for (const auto& cl : clusters) all_hubs.push_back(cl.H);

    // 4. Level-2 hub discovery across top 36 Level-1 hubs!
    size_t l2_n = std::min<size_t>(clusters.size(), 36);
    if (l2_n >= 2) {
        std::vector<u64> l1_h;
        l1_h.reserve(l2_n);
        for (size_t i = 0; i < l2_n; ++i) l1_h.push_back(clusters[i].H);
        std::sort(l1_h.begin(), l1_h.end());
        l1_h.erase(std::unique(l1_h.begin(), l1_h.end()), l1_h.end());

        std::unordered_set<u64> l2_cands;
        for (size_t i = 0; i < l1_h.size(); ++i) {
            u64 hi = l1_h[i];
            if (hi < 256) continue;
            for (size_t j = i + 1; j < l1_h.size(); ++j) {
                u64 hj = l1_h[j];
                u64 g = std::gcd(hi, hj);
                if (g >= 64 && g < hi && !refined_seen.count(g)) l2_cands.insert(g);
                collect_cf_rationals(hj, hi, 64, 2048, fracs);
                for (const auto& f : fracs) {
                    i128 diff = static_cast<i128>(f.q) * hj - static_cast<i128>(f.p) * hi;
                    u128 adiff = static_cast<u128>(diff >= 0 ? diff : -diff);
                    if (adiff * 25000ULL < static_cast<u128>(f.q) * hj) {
                        u128 num = static_cast<u128>(hi) * f.q + static_cast<u128>(hj) * f.p;
                        u128 den = static_cast<u128>(f.q) * f.q + static_cast<u128>(f.p) * f.p;
                        u64 hp = static_cast<u64>((num + den / 2) / den);
                        if (hp >= 64 && hp <= limit && !refined_seen.count(hp)) l2_cands.insert(hp);
                    }
                }
            }
        }
        for (u64 hp : l2_cands) {
            int hits = 0;
            for (u64 h1 : l1_h) {
                if (h1 * 2 < hp) continue;
                u64 q = 0; i64 r = 0;
                signed_divmod_safe(h1, hp, limit, q, r);
                u64 ar = static_cast<u64>(r >= 0 ? r : -r);
                if (q >= 1 && q <= 2048 && ar < hp / 24 && bit_len(q) + bit_len(ar) + 6 < bit_len(h1)) {
                    ++hits;
                }
            }
            if (hits >= 2 && refined_seen.insert(hp).second) all_hubs.push_back(hp);
        }
    }

    if (out_clusters != nullptr) *out_clusters = std::move(clusters);
    return all_hubs;
}

// ============================================================================
// Joint Pooled Cross-Hub Multiplier-Chain Steiner + Addition-Chain Synthesizer
// ============================================================================
// Takes ALL multipliers M_i across ALL selected hubs H_1..H_k (plus any
// repeated offsets matching M_i +- small) and builds ONE shared DAG for them!
inline void build_pooled_multiplier_chain_v4(ValuePool& pool,
                                             DagOffsetBank& bank,
                                             BankContext& ctx,
                                             const SmallCostTable& tbl,
                                             const std::vector<u64>& raw_mults,
                                             int beam_width = 18) {
    std::vector<u64> qs;
    qs.reserve(raw_mults.size());
    for (u64 m : raw_mults) {
        if (m > 1 && m <= pool.limit && !pool.has(m)) qs.push_back(m);
    }
    if (qs.empty()) return;
    std::sort(qs.begin(), qs.end());
    qs.erase(std::unique(qs.begin(), qs.end()), qs.end());

    // 1. Factor ALL multipliers completely and run Re-Pair Steiner contraction to find
    //    shared multiplicative building blocks (e.g. 136 -> 680 -> 1360 -> 5440 -> 10880 -> 108800, 231200)!
    std::vector<ProductTask> tasks;
    std::vector<u64> leaf_primes;
    std::unordered_map<u64, int> pfreq;
    for (u64 q : qs) {
        // Skip adding q to pure-mult Steiner if q +- 1 is ALSO in qs and smoother!
        // (e.g., 10881 = 10880 + 1 should be built by adding 1 to 10880, not factored as 3*3627!)
        bool has_smoother_neighbor = false;
        if (q > 16) {
            if (std::binary_search(qs.begin(), qs.end(), q - 1) && ((q - 1) % 8 == 0)) has_smoother_neighbor = true;
            if (std::binary_search(qs.begin(), qs.end(), q + 1) && ((q + 1) % 8 == 0)) has_smoother_neighbor = true;
        }
        if (has_smoother_neighbor) continue;

        auto pf = factorize(q);
        std::vector<u64> bag;
        u64 max_p = 0;
        for (const auto& [p, e] : pf) {
            max_p = std::max(max_p, p);
            pfreq[p]++;
            for (int k = 0; k < e; ++k) bag.push_back(p);
        }
        if (bag.size() >= 2 && max_p <= 4096) {
            tasks.push_back({q, std::move(bag)});
        }
    }

    if (!tasks.empty()) {
        // Also harvest shared pairwise GCDs across all qs (even when q has a prime > 4096, like 2545 & 5090!)
        std::unordered_map<u64, int> gfreq;
        for (size_t i = 0; i < qs.size(); ++i) {
            for (size_t j = i + 1; j < qs.size(); ++j) {
                u64 g = std::gcd(qs[i], qs[j]);
                if (g >= 5 && g < qs[j] && !pool.has(g)) gfreq[g]++;
            }
        }
        for (const auto& [g, cnt] : gfreq) {
            if (cnt >= 2) {
                auto gf = factorize(g);
                std::vector<u64> bag;
                for (const auto& [p, e] : gf) {
                    for (int k = 0; k < e; ++k) bag.push_back(p);
                }
                if (bag.size() >= 2) tasks.push_back({g, std::move(bag)});
            }
        }

        auto plan = build_steiner_plan(tasks, pool.vals, pool.limit, 24);
        // Synthesize Steiner leaves jointly via DagOffsetBank!
        emit_offsets_joint_v4(pool, bank, ctx, tbl, plan.leaves, beam_width);
        // Emit Steiner contractions in topological order
        for (const auto& c : plan.contractions) {
            if (pool.has(c[2])) { bank.promote(c[2]); continue; }
            if (!pool.has(c[0])) emit_offset_smart_v4(pool, bank, ctx, tbl, c[0], beam_width);
            if (!pool.has(c[1])) emit_offset_smart_v4(pool, bank, ctx, tbl, c[1], beam_width);
            if (pool.emit_mul(c[0], c[1])) bank.promote(c[2]);
        }
        // Emit any task products whose bags are now 1-op or 2-op from pool!
        for (size_t ti = 0; ti < tasks.size(); ++ti) {
            u64 prod = tasks[ti].prod_val;
            if (pool.has(prod)) continue;
            const auto& bag = plan.reduced_bags[ti];
            bool all_ok = !bag.empty();
            for (u64 f : bag) if (!pool.has(f)) { all_ok = false; break; }
            if (all_ok) {
                u64 acc = 1;
                for (u64 f : bag) {
                    if (acc == 1) acc = f;
                    else {
                        if (pool.emit_mul(acc, f)) {
                            acc *= f;
                            bank.promote(acc);
                        }
                    }
                }
            }
        }
    }

    // 2. Finish ALL remaining multipliers via joint DagOffsetBank + addition/subtraction/doubling chain!
    //    Catches 10881 = 10880 + 1, 5090 = 2545 + 2545, 136 = 128 + 8, 935 = 5 * 11 * 17, etc.
    emit_offsets_joint_v4(pool, bank, ctx, tbl, qs, beam_width);
}

// ============================================================================
// Main StructSolver v4 Multi-Hub + Pre-Mul Perturbed-Hub + Pooled Chain Solver
// ============================================================================
inline void solve_multi_hub_v4(ValuePool& pool,
                               const SmallCostTable& tbl,
                               const std::vector<u64>& targets,
                               const std::vector<MdlHub>& hubs_mdl,
                               const SharedAtomPlan& atom_plan,
                               bool use_atoms,
                               int max_hubs = 14,
                               int beam_width = 20,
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
    const size_t nT = uniq_t.size();

    // 1. Lean core bank (starts + small powers/primes)
    std::vector<u64> small_core = {
        1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 16, 20, 24, 32, 48, 64, 128, 256, 512, 1024
    };
    std::vector<u64> init_bank;
    for (u64 sv : pool.starts) init_bank.push_back(sv);
    for (u64 v : small_core) if (v <= pool.limit) init_bank.push_back(v);
    pool.ensure_joint_set(init_bank, tbl);

    BankContext ctx;
    ctx.build(init_bank, pool.limit, 6);
    DagOffsetBank bank;
    bank.build_from_pool(pool, pool.limit);

    // 2. Discover ALL Multi-Hub families (high-multiplier + rational + pre-mul + Level-2!)
    std::vector<MultiHubClusterV4> v4_clusters;
    auto v4_hubs = discover_multi_hubs_v4(uniq_t, pool.limit, pool, bank, ctx, tbl, &v4_clusters);

    std::vector<u64> cand_hubs;
    std::unordered_set<u64> seen_hub_d;
    cand_hubs.reserve(v4_hubs.size() + hubs_mdl.size() + 32);
    for (u64 h : v4_hubs) {
        if (h >= 32 && h <= pool.limit && seen_hub_d.insert(h).second) cand_hubs.push_back(h);
    }
    for (const auto& mh : hubs_mdl) {
        if (mh.d >= 32 && mh.d <= pool.limit && seen_hub_d.insert(mh.d).second) cand_hubs.push_back(mh.d);
    }

    // Precompute factored-hub build cost discount for composite candidate hubs
    std::unordered_map<u64, double> hub_factored_cost;
    std::unordered_map<u64, FactoredPlan> hub_factored_plan;
    {
        size_t fscan = std::min<size_t>(cand_hubs.size(), 28);
        for (size_t i = 0; i < fscan; ++i) {
            u64 h = cand_hubs[i];
            if (bit_len(h) >= 24 && !is_prime(h)) {
                auto fp = find_best_factored_plan(h, pool, ctx, tbl, 0, nullptr);
                if (fp.valid) {
                    double bc = v2_est_cost(h, pool, ctx, tbl);
                    if (fp.est_cost + 0.5 < bc) {
                        hub_factored_cost[h] = fp.est_cost;
                        hub_factored_plan[h] = std::move(fp);
                    }
                }
            }
        }
    }

    std::vector<SelectedHub> selected_hubs;
    std::unordered_set<u64> selected_set;
    std::vector<u64> atom_prefixes;

    // Optional bilinear atom seeding (for puzzles like scored_0305, scored_0477 with 16-20b latent atoms!)
    if (use_atoms) {
        SharedAtomPlan bil = recover_bilinear_atoms_v3(uniq_t, v4_hubs, pool.limit, pool, ctx, tbl);
        const SharedAtomPlan& active_ap = (bil.deg2_covered > atom_plan.deg2_covered ||
                                           (bil.deg2_covered == atom_plan.deg2_covered && bil.atoms.size() > atom_plan.atoms.size()))
                                              ? bil
                                              : atom_plan;
        if (!active_ap.atoms.empty()) {
            for (u64 a : active_ap.atoms) {
                emit_smart_value(pool, ctx, tbl, a, beam_width, 256);
                if (pool.has(a)) {
                    bank.promote(a);
                    if (selected_set.insert(a).second) selected_hubs.push_back({a, -1, 0, 1, 0, 20.0});
                }
            }
            for (size_t i = 0; i < active_ap.atoms.size(); ++i) {
                for (size_t j = i; j < active_ap.atoms.size(); ++j) {
                    u128 m128 = static_cast<u128>(active_ap.atoms[i]) * active_ap.atoms[j];
                    if (m128 > pool.limit) continue;
                    u64 m = static_cast<u64>(m128);
                    bool used = false;
                    for (size_t ti = 0; ti < nT; ++ti) {
                        u64 t = uniq_t[ti];
                        if (t * 2 < m) continue;
                        auto ch = eval_child_on_hub_v4(static_cast<int>(ti), t, 0, m, pool.limit,
                                                       pool, bank, ctx, tbl, nullptr, 1);
                        if (ch.est_cost + 1.5 < v2_est_cost(t, pool, ctx, tbl)) { used = true; break; }
                    }
                    if (used && pool.emit_mul(active_ap.atoms[i], active_ap.atoms[j])) {
                        bank.promote(m);
                        if (selected_set.insert(m).second) selected_hubs.push_back({m, -1, 0, 1, 0, 20.0});
                    }
                }
            }
        }
    }

    // 3. Greedy Multi-Hub Selection with Cross-Hub Multiplier Pooling Bonus!
    std::vector<double> cur_cost(nT, 0.0);
    std::vector<ChildHubPlanV4> best_assign(nT);
    std::unordered_set<u64> pooled_mults; // multipliers already committed by earlier hubs!

    for (size_t i = 0; i < nT; ++i) {
        cur_cost[i] = v2_est_cost(uniq_t[i], pool, ctx, tbl);
        best_assign[i].target_idx = static_cast<int>(i);
        best_assign[i].target = uniq_t[i];
        best_assign[i].est_cost = cur_cost[i];
        for (int hs = 0; hs < static_cast<int>(selected_hubs.size()); ++hs) {
            auto a = eval_child_on_hub_v4(static_cast<int>(i), uniq_t[i], hs,
                                          selected_hubs[static_cast<size_t>(hs)].h,
                                          pool.limit, pool, bank, ctx, tbl, &pooled_mults, 1);
            if (a.est_cost < cur_cost[i]) {
                cur_cost[i] = a.est_cost;
                best_assign[i] = a;
            }
        }
    }

    for (int round = 0; round < max_hubs; ++round) {
        // Recursive discovery on still-uncovered targets at rounds 2, 4, and 7:
        // insert newly discovered hubs at the FRONT so they are NEVER starved by scan_lim!
        if (round == 2 || round == 4 || round == 7) {
            std::vector<u64> uncovered;
            for (size_t i = 0; i < nT; ++i) {
                if (best_assign[i].hub_slot < 0 && cur_cost[i] >= 4.0) uncovered.push_back(uniq_t[i]);
            }
            if (uncovered.size() >= 2) {
                auto rec = discover_multi_hubs_v4(uncovered, pool.limit, pool, bank, ctx, tbl);
                std::vector<u64> fresh;
                fresh.reserve(rec.size());
                for (u64 rh : rec) {
                    if (seen_hub_d.insert(rh).second) fresh.push_back(rh);
                }
                if (!fresh.empty()) {
                    cand_hubs.insert(cand_hubs.begin(), fresh.begin(), fresh.end());
                }
            }
        }

        double best_gain = 1.5;
        SelectedHub best_sh;
        int best_hits = 0;

        size_t scan_lim = std::min<size_t>(cand_hubs.size(), 220);
        for (size_t ci = 0; ci < scan_lim; ++ci) {
            u64 h = cand_hubs[ci];
            if (h < 32 || h > pool.limit || selected_set.count(h)) continue;

            double h_cost = 0.0;
            SelectedHub sh = find_best_hub_derivation(h, selected_hubs, pool.limit, pool, ctx, tbl, h_cost);
            auto fit = hub_factored_cost.find(h);
            if (fit != hub_factored_cost.end() && fit->second < h_cost) {
                h_cost = fit->second;
                sh.parent_slot = -1;
                sh.derive_kind = 0;
            }

            double saved = 0.0;
            int hits = 0;
            int new_cov = 0;
            std::vector<u64> hit_qs;
            std::unordered_map<u64, int> pre_freq;

            for (size_t ti = 0; ti < nT; ++ti) {
                auto a = eval_child_on_hub_v4(static_cast<int>(ti), uniq_t[ti], -1, h,
                                              pool.limit, pool, bank, ctx, tbl, &pooled_mults, 1);
                if (a.est_cost + 0.2 < cur_cost[ti]) {
                    saved += (cur_cost[ti] - a.est_cost);
                    ++hits;
                    if (best_assign[ti].hub_slot < 0) ++new_cov;
                    if (a.q > 1) hit_qs.push_back(a.q);
                    if (a.use_pre) {
                        u64 ad = static_cast<u64>(a.d_pre > 0 ? a.d_pre : -a.d_pre);
                        u64 H2 = (a.d_pre > 0) ? (h + ad) : (h - ad);
                        pre_freq[H2]++;
                    }
                }
            }
            if (hits < 2) continue;
            if (new_cov < 2 && saved - h_cost < 3.2) continue;

            double q_bonus = 0.70 * estimate_quotient_chain_bonus(hit_qs, pool, ctx, tbl);
            // Cross-hub multiplier sharing bonus!
            for (u64 q : hit_qs) {
                if (pooled_mults.count(q)) q_bonus += 0.65;
            }
            // Shared pre-mul perturbed hub bonus
            double pre_bonus = 0.0;
            for (const auto& [H2, cnt] : pre_freq) {
                (void)H2;
                if (cnt >= 2) pre_bonus += static_cast<double>(cnt - 1) * 1.5;
            }
            double net = saved + q_bonus + pre_bonus - h_cost;
            double req_gain = (hits == 2 && !pool.has(h)) ? 2.4 : best_gain;
            if (net > req_gain && net > best_gain) {
                best_gain = net;
                best_sh = sh;
                best_hits = hits;
            }
        }

        if (best_hits < 2 || best_sh.h == 0) break;

        int new_slot = static_cast<int>(selected_hubs.size());
        selected_hubs.push_back(best_sh);
        selected_set.insert(best_sh.h);

        // Refine H* immediately using median + exact pre-mul cost
        if (!pool.has(best_sh.h)) {
            std::vector<std::pair<int, u64>> assigned_pairs;
            for (size_t ti = 0; ti < nT; ++ti) {
                auto a = eval_child_on_hub_v4(static_cast<int>(ti), uniq_t[ti], new_slot, best_sh.h,
                                              pool.limit, pool, bank, ctx, tbl, &pooled_mults, 1);
                if (a.est_cost < cur_cost[ti]) assigned_pairs.push_back({static_cast<int>(ti), a.q});
            }
            if (assigned_pairs.size() >= 2) {
                std::vector<ChildHubPlanV4> tmp_m;
                u64 h_ref = optimize_hub_base_v4(uniq_t, assigned_pairs, pool.limit,
                                                 pool, bank, ctx, tbl, tmp_m, &pooled_mults, false);
                if (h_ref >= 32 && h_ref <= pool.limit && h_ref != best_sh.h && !selected_set.count(h_ref)) {
                    selected_set.erase(best_sh.h);
                    selected_hubs.back().h = h_ref;
                    selected_set.insert(h_ref);
                    best_sh.h = h_ref;
                }
            }
        }

        for (size_t ti = 0; ti < nT; ++ti) {
            auto a = eval_child_on_hub_v4(static_cast<int>(ti), uniq_t[ti], new_slot, best_sh.h,
                                          pool.limit, pool, bank, ctx, tbl, &pooled_mults, 1);
            if (a.est_cost < cur_cost[ti]) {
                cur_cost[ti] = a.est_cost;
                best_assign[ti] = a;
                if (a.q > 1) pooled_mults.insert(a.q);
            }
        }
    }

    // 4. Group accepted targets by hub & collect ALL multipliers across ALL hubs!
    std::vector<std::vector<size_t>> by_hub(selected_hubs.size());
    std::vector<u64> global_mults;
    for (size_t ti = 0; ti < nT; ++ti) {
        const auto& a = best_assign[ti];
        if (a.hub_slot < 0) continue;
        u64 ar_eff = a.use_pre
                         ? static_cast<u64>(a.d_post >= 0 ? a.d_post : -a.d_post)
                         : static_cast<u64>(a.r >= 0 ? a.r : -a.r);
        bool accept = (a.est_cost <= 5.5);
        if (!accept && a.est_cost <= v2_est_cost(a.target, pool, ctx, tbl) + 0.5) {
            int d_ops = synthesize_via_bank_beam(pool, ctx, tbl, a.target, 16, 12, true);
            if (d_ops < 0 || a.est_cost + 0.3 < static_cast<double>(d_ops)) accept = true;
        }
        if (accept && ar_eff < a.target / 8) {
            by_hub[static_cast<size_t>(a.hub_slot)].push_back(ti);
            if (a.q > 1) global_mults.push_back(a.q);
        }
    }

    // 5. JOINT POOLED CROSS-HUB MULTIPLIER-CHAIN STEINER SYNTHESIS!
    //    Emit ALL shared multipliers (appearing >= 2 times across hubs OR smooth factors of big multipliers)
    //    ONCE before building individual hubs, and populate DagOffsetBank with ALL of them!
    if (!global_mults.empty()) {
        // Pool multipliers that are reused >= 2 times across hubs, OR <= 16384, OR share a large factor >= 5!
        std::unordered_map<u64, int> mfreq;
        for (u64 m : global_mults) mfreq[m]++;
        std::vector<u64> uniq_m;
        for (const auto& [m, cnt] : mfreq) { (void)cnt; uniq_m.push_back(m); }
        std::sort(uniq_m.begin(), uniq_m.end());

        std::vector<u64> to_pool;
        for (u64 m : uniq_m) {
            int cnt = mfreq[m];
            if (cnt >= 2 || m <= 16384ULL) {
                to_pool.push_back(m);
                continue;
            }
            // Also pool if m shares a non-trivial divisor >= 17 with another multiplier (e.g. 231200 & 5440)!
            bool shared_div = false;
            for (u64 o : uniq_m) {
                if (o != m && std::gcd(m, o) >= 17) { shared_div = true; break; }
            }
            if (shared_div && m <= 262144ULL) to_pool.push_back(m);
        }
        build_pooled_multiplier_chain_v4(pool, bank, ctx, tbl, to_pool, beam_width);
    }

    // 6. POST-POOL JOINT HUB SHIFT TUNING!
    //    Now that DagOffsetBank holds EVERY pooled multiplier (e.g. 170, 1360, 5440, 10880, 10881, 2545, 5090),
    //    re-optimize each hub's exact integer base H_m -> H_m + Delta so residuals snap to 0-op / 1-op hits!
    std::vector<uint8_t> has_child_hub(selected_hubs.size(), 0);
    for (const auto& sh : selected_hubs) {
        if (sh.parent_slot >= 0 && sh.parent_slot < static_cast<int>(selected_hubs.size())) {
            has_child_hub[static_cast<size_t>(sh.parent_slot)] = 1;
        }
    }

    for (size_t hi = 0; hi < selected_hubs.size(); ++hi) {
        if (by_hub[hi].size() < 2 || pool.has(selected_hubs[hi].h) || has_child_hub[hi]) continue;
        std::vector<std::pair<int, u64>> pairs;
        for (size_t ti : by_hub[hi]) pairs.push_back({static_cast<int>(ti), best_assign[ti].q});
        std::vector<ChildHubPlanV4> tuned_mems;
        u64 h_tuned = optimize_hub_base_v4(uniq_t, pairs, pool.limit,
                                           pool, bank, ctx, tbl, tuned_mems, &pooled_mults, true);
        if (h_tuned >= 64 && h_tuned <= pool.limit && h_tuned != selected_hubs[hi].h) {
            selected_hubs[hi].h = h_tuned;
            for (const auto& tm : tuned_mems) {
                if (tm.target_idx >= 0 && static_cast<size_t>(tm.target_idx) < nT) {
                    ChildHubPlanV4 cp = tm;
                    cp.hub_slot = static_cast<int>(hi);
                    best_assign[static_cast<size_t>(tm.target_idx)] = cp;
                }
            }
        } else {
            // Even if H didn't change, refresh child plans with full DagOffsetBank (bank_depth=2)!
            for (size_t ti : by_hub[hi]) {
                best_assign[ti] = eval_child_on_hub_v4(static_cast<int>(ti), uniq_t[ti],
                                                       static_cast<int>(hi), selected_hubs[hi].h,
                                                       pool.limit, pool, bank, ctx, tbl, &pooled_mults, 2);
            }
        }
    }

    // 7. Inter-Hub GCD Ancestors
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
                               2.0 + v2_est_cost(selected_hubs[i].h / g, pool, ctx, tbl) +
                               v2_est_cost(selected_hubs[j].h / g, pool, ctx, tbl);
                if (c_gcd + 1.0 < c_sep) shared_hub_gcds.push_back(g);
            }
        }
    }
    std::sort(shared_hub_gcds.begin(), shared_hub_gcds.end());
    shared_hub_gcds.erase(std::unique(shared_hub_gcds.begin(), shared_hub_gcds.end()), shared_hub_gcds.end());
    for (u64 g : shared_hub_gcds) {
        emit_smart_value(pool, ctx, tbl, g, beam_width, 128);
        if (pool.has(g)) bank.promote(g);
    }

    std::vector<u64> tree_anchors;
    std::unordered_set<u64> anchor_set;
    auto add_tree_anchor = [&](u64 v) {
        if (v >= 2 && v <= pool.limit && pool.has(v) && anchor_set.insert(v).second) {
            tree_anchors.push_back(v);
            bank.promote(v);
        }
    };
    for (u64 g : shared_hub_gcds) add_tree_anchor(g);

    // 8. Emit all shared residuals/offsets (appearing >= 2 times across ALL clusters) jointly!
    {
        std::unordered_map<u64, int> rfreq;
        for (size_t hi = 0; hi < selected_hubs.size(); ++hi) {
            for (size_t ti : by_hub[hi]) {
                const auto& a = best_assign[ti];
                if (!a.use_pre) {
                    u64 ar = static_cast<u64>(a.r >= 0 ? a.r : -a.r);
                    if (ar > 0) rfreq[ar]++;
                } else {
                    u64 ad = static_cast<u64>(a.d_pre >= 0 ? a.d_pre : -a.d_pre);
                    u64 ae = static_cast<u64>(a.d_post >= 0 ? a.d_post : -a.d_post);
                    if (ad > 0) rfreq[ad]++;
                    if (ae > 0) rfreq[ae]++;
                }
            }
        }
        std::vector<u64> shared_rems;
        for (const auto& [r, cnt] : rfreq) {
            if (cnt >= 2) shared_rems.push_back(r);
        }
        if (!shared_rems.empty()) {
            emit_offsets_joint_v4(pool, bank, ctx, tbl, shared_rems, beam_width);
        }
    }

    // Helper to synthesize hub H
    auto build_hub_v4 = [&](size_t hi) {
        const auto& sh = selected_hubs[hi];
        u64 h = sh.h;
        if (pool.has(h)) return;
        for (u64 g : shared_hub_gcds) {
            if (pool.has(g) && h > g && h % g == 0) {
                u64 k = h / g;
                emit_offset_smart_v4(pool, bank, ctx, tbl, k, beam_width);
                if (pool.emit_mul(g, k)) { bank.promote(h); return; }
            }
        }
        if (sh.parent_slot >= 0) {
            u64 p = selected_hubs[static_cast<size_t>(sh.parent_slot)].h;
            if (pool.has(p)) {
                if (sh.derive_kind == 3 && sh.derive_r != 0) {
                    u64 ad = static_cast<u64>(sh.derive_r > 0 ? sh.derive_r : -sh.derive_r);
                    emit_offset_smart_v4(pool, bank, ctx, tbl, ad, beam_width);
                    if (sh.derive_r > 0) pool.emit_add(p, ad);
                    else pool.emit_sub(p, ad);
                } else if (sh.derive_kind == 2 && sh.derive_k > 1) {
                    emit_div_by(pool, ctx, tbl, p, sh.derive_k, beam_width);
                } else if (sh.derive_kind == 1) {
                    u64 base = p;
                    if (sh.derive_k > 1) {
                        emit_offset_smart_v4(pool, bank, ctx, tbl, sh.derive_k, beam_width);
                        if (pool.emit_mul(sh.derive_k, p)) base = sh.derive_k * p;
                    }
                    if (sh.derive_r != 0 && pool.has(base)) {
                        u64 ar = static_cast<u64>(sh.derive_r > 0 ? sh.derive_r : -sh.derive_r);
                        emit_offset_smart_v4(pool, bank, ctx, tbl, ar, beam_width);
                        if (sh.derive_r > 0) pool.emit_add(base, ar);
                        else pool.emit_sub(base, ar);
                    }
                }
                if (pool.has(h)) { bank.promote(h); return; }
            }
        }
        // Compare Bank-Beam vs Near-Square (s^2 +- e) vs Shifted-Factorization on the FINAL tuned hub H!
        int bb_ops = synthesize_via_bank_beam(pool, ctx, tbl, h, beam_width, 12, true);
        int best_mode = 0; // 0=bank_beam, 1=near_sq, 2=factored
        int best_ops = (bb_ops > 0) ? bb_ops : 999;

        u64 best_sq_s = 0;
        i64 best_sq_e = 0;
        if (bit_len(h) >= 26) {
            u64 s0 = isqrt_u64(h);
            for (u64 s = (s0 > 1 ? s0 - 1 : 1); s <= s0 + 1; ++s) {
                u128 sq = static_cast<u128>(s) * s;
                if (sq == 0 || sq > pool.limit) continue;
                i128 diff = static_cast<i128>(h) - static_cast<i128>(sq);
                u64 ae = static_cast<u64>(diff >= 0 ? diff : -diff);
                int s_ops = pool.has(s) ? 0 : synthesize_via_bank_beam(pool, ctx, tbl, s, beam_width, 10, true);
                if (s_ops < 0) continue;
                int e_ops = 0;
                if (ae > 0) {
                    auto pl = plan_offset_v4(ae, bank, 3);
                    if (pl.cost <= 3) e_ops = pl.cost + 1;
                    else {
                        int eb = synthesize_via_bank_beam(pool, ctx, tbl, ae, beam_width, 10, true);
                        if (eb < 0) continue;
                        e_ops = eb + 1;
                    }
                }
                int tot_sq = s_ops + 1 + e_ops;
                if (tot_sq < best_ops) {
                    best_ops = tot_sq;
                    best_mode = 1;
                    best_sq_s = s;
                    best_sq_e = static_cast<i64>(diff);
                }
            }
        }

        FactoredPlan fp_live;
        auto fit = hub_factored_plan.find(h);
        if (fit != hub_factored_plan.end()) {
            fp_live = fit->second;
        } else if (bit_len(h) >= 24 && best_ops >= 6) {
            fp_live = find_best_factored_plan(h, pool, ctx, tbl, 128, &tree_anchors);
        }
        if (fp_live.valid) {
            int fp_ops = run_factored_plan(pool, ctx, tbl, fp_live, beam_width, true);
            if (fp_ops > 0 && fp_ops < best_ops) {
                best_ops = fp_ops;
                best_mode = 2;
            }
        }

        if (best_mode == 1 && best_sq_s > 0) {
            if (!pool.has(best_sq_s)) {
                synthesize_via_bank_beam(pool, ctx, tbl, best_sq_s, beam_width, 10, false);
                if (!pool.has(best_sq_s)) pool.ensure_value(best_sq_s, tbl);
            }
            if (pool.has(best_sq_s) && pool.emit_mul(best_sq_s, best_sq_s)) {
                bank.promote(best_sq_s);
                u64 sq = best_sq_s * best_sq_s;
                if (best_sq_e != 0) {
                    u64 ae = static_cast<u64>(best_sq_e > 0 ? best_sq_e : -best_sq_e);
                    emit_offset_smart_v4(pool, bank, ctx, tbl, ae, beam_width);
                    if (best_sq_e > 0) pool.emit_add(sq, ae);
                    else pool.emit_sub(sq, ae);
                }
                if (pool.has(h)) { bank.promote(h); return; }
            }
        } else if (best_mode == 2) {
            run_factored_plan(pool, ctx, tbl, fp_live, beam_width, false);
            if (pool.has(h)) { bank.promote(h); return; }
        }
        emit_smart_value(pool, ctx, tbl, h, beam_width, 256, &tree_anchors);
        if (pool.has(h)) bank.promote(h);
    };

    // 9. Cluster-by-Cluster Emission with Pre-Mul Perturbed Hub Sharing & DagOffsetBank Compression!
    for (size_t hi = 0; hi < selected_hubs.size(); ++hi) {
        if (by_hub[hi].empty() && !has_child_hub[hi]) continue;
        u64 H = selected_hubs[hi].h;

        // 2-target private q>=2 cluster: compare Exact-Division vs Latent Hub
        if (by_hub[hi].size() == 2 && !has_child_hub[hi] && !pool.has(H)) {
            const auto& a0 = best_assign[by_hub[hi][0]];
            const auto& a1 = best_assign[by_hub[hi][1]];
            if (a0.q >= 2 && a1.q >= 2 && !pool.has(a0.target) && !pool.has(a1.target)) {
                u64 t0 = a0.target, t1 = a1.target;
                double c_hub = v2_est_cost(H, pool, ctx, tbl) + a0.est_cost + a1.est_cost;
                auto ed01 = eval_exact_div_between(t0, t1, pool.limit, pool, ctx, tbl);
                auto ed10 = eval_exact_div_between(t1, t0, pool.limit, pool, ctx, tbl);
                double c_ed01 = ed01.valid ? (v2_est_cost(t0, pool, ctx, tbl) + ed01.est_cost) : 1e9;
                double c_ed10 = ed10.valid ? (v2_est_cost(t1, pool, ctx, tbl) + ed10.est_cost) : 1e9;
                if (c_ed01 + 0.4 < c_hub && c_ed01 <= c_ed10) {
                    emit_smart_value(pool, ctx, tbl, t0, beam_width, 512, &tree_anchors);
                    if (pool.has(t0)) {
                        add_tree_anchor(t0);
                        emit_exact_div_edge(pool, ctx, tbl, ed01, t1, beam_width);
                        if (pool.has(t1)) { add_tree_anchor(t1); continue; }
                    }
                } else if (c_ed10 + 0.4 < c_hub) {
                    emit_smart_value(pool, ctx, tbl, t1, beam_width, 512, &tree_anchors);
                    if (pool.has(t1)) {
                        add_tree_anchor(t1);
                        emit_exact_div_edge(pool, ctx, tbl, ed10, t0, beam_width);
                        if (pool.has(t0)) { add_tree_anchor(t0); continue; }
                    }
                }
            }
        }

        if (!pool.has(H)) build_hub_v4(hi);
        if (!pool.has(H)) continue;
        add_tree_anchor(H);

        // Collect ALL cluster-local offsets (d_pre, d_post, r) and compress them jointly via DagOffsetBank!
        std::vector<u64> cl_offs;
        for (size_t ti : by_hub[hi]) {
            const auto& a = best_assign[ti];
            if (!a.use_pre) {
                u64 ar = static_cast<u64>(a.r >= 0 ? a.r : -a.r);
                if (ar > 0 && !pool.has(ar)) cl_offs.push_back(ar);
            } else {
                u64 ad = static_cast<u64>(a.d_pre >= 0 ? a.d_pre : -a.d_pre);
                u64 ae = static_cast<u64>(a.d_post >= 0 ? a.d_post : -a.d_post);
                if (ad > 0 && !pool.has(ad)) cl_offs.push_back(ad);
                if (ae > 0 && !pool.has(ae)) cl_offs.push_back(ae);
            }
        }
        if (!cl_offs.empty()) {
            emit_offsets_joint_v4(pool, bank, ctx, tbl, cl_offs, beam_width);
        }

        // Emit direct multiples q * H (reusing pooled multipliers already in pool OR hub-multiple chains!)
        std::vector<u64> qs_direct;
        for (size_t ti : by_hub[hi]) {
            const auto& a = best_assign[ti];
            if (!a.use_pre && a.q > 1) qs_direct.push_back(a.q);
        }
        std::vector<u64> built_mults;
        // First emit any q * H where q is ALREADY in pool (guaranteed 1 op!) or q = 2*qa!
        std::sort(qs_direct.begin(), qs_direct.end());
        qs_direct.erase(std::unique(qs_direct.begin(), qs_direct.end()), qs_direct.end());
        std::vector<u64> rem_qs;
        for (u64 q : qs_direct) {
            u64 qH = q * H;
            if (pool.has(qH)) { built_mults.push_back(qH); continue; }
            if (pool.has(q) && pool.emit_mul(q, H)) {
                built_mults.push_back(qH);
                add_tree_anchor(qH);
            } else {
                rem_qs.push_back(q);
            }
        }
        if (!rem_qs.empty()) {
            emit_hub_multiples_chain(pool, ctx, tbl, H, rem_qs, built_mults, beam_width);
            for (u64 mv : built_mults) add_tree_anchor(mv);
        }

        // Sort cluster children by ascending multiplier q so smaller multiples/targets can seed larger ones
        // (e.g. T[27] = 20 * (T[20] - 10880), T[25] = 2 * (5440*H1) + 2, 680*H1 = (5440*H1) / 8!)
        std::vector<size_t> cl_ord = by_hub[hi];
        std::sort(cl_ord.begin(), cl_ord.end(), [&](size_t a, size_t b) {
            if (best_assign[a].q != best_assign[b].q) return best_assign[a].q < best_assign[b].q;
            return best_assign[a].target < best_assign[b].target;
        });

        std::vector<u64> cl_siblings;
        cl_siblings.push_back(H);
        for (u64 mv : built_mults) if (pool.has(mv)) cl_siblings.push_back(mv);

        for (size_t ti : cl_ord) {
            const auto& a = best_assign[ti];
            u64 t = a.target;
            if (pool.has(t) || pool.add_checked(t)) {
                add_tree_anchor(t);
                cl_siblings.push_back(t);
                continue;
            }

            // Estimate direct hub plan cost in ops right now
            int hub_plan_ops = 99;
            if (!a.use_pre) {
                u64 base = (a.q == 1) ? H : (a.q * H);
                int c_base = pool.has(base) ? 0 : (1 + (pool.has(a.q) ? 0 : 2));
                u64 ar = static_cast<u64>(a.r >= 0 ? a.r : -a.r);
                int c_rem = (ar == 0) ? 0 : (1 + static_cast<int>(std::ceil(est_offset_cost_v4(ar, bank, tbl, 2))));
                hub_plan_ops = c_base + c_rem;
            } else {
                u64 ad = static_cast<u64>(a.d_pre > 0 ? a.d_pre : -a.d_pre);
                u64 H2 = (a.d_pre > 0) ? (H + ad) : (H - ad);
                int c_h2 = pool.has(H2) ? 0 : (1 + static_cast<int>(std::ceil(est_offset_cost_v4(ad, bank, tbl, 2))));
                int c_q = 1 + (pool.has(a.q) ? 0 : 2);
                u64 ae = static_cast<u64>(a.d_post >= 0 ? a.d_post : -a.d_post);
                int c_e = (ae == 0) ? 0 : (1 + static_cast<int>(std::ceil(est_offset_cost_v4(ae, bank, tbl, 2))));
                hub_plan_ops = c_h2 + c_q + c_e;
            }

            // Check if any already-built cluster sibling u gives a STRICTLY cheaper 1-3 op path:
            //   (1) t = u +- d   (2) t = k * u +- d   (3) t = k * (u +- d_pre) +- d_post   (4) t = (u / k) +- d
            int sib_best_ops = hub_plan_ops;
            int sib_kind = 0; // 1=shift, 2=k*u+-d, 3=k*(u+-dpre)+-dpost, 4=(u/k)+-d
            u64 sib_u = 0, sib_k = 1;
            i64 sib_d1 = 0, sib_d2 = 0;

            for (u64 u : cl_siblings) {
                if (u == H || u < 64) continue;
                // (1) shift t = u +- d
                u64 diff = (t > u) ? (t - u) : (u - t);
                if (diff < u / 4) {
                    auto pl = plan_offset_v4(diff, bank, 2);
                    if (pl.cost <= 2 && pl.cost + 1 < sib_best_ops) {
                        sib_best_ops = pl.cost + 1;
                        sib_kind = 1; sib_u = u;
                        sib_d1 = (t > u) ? static_cast<i64>(diff) : -static_cast<i64>(diff);
                    }
                }
                // (2) & (3) t ≈ k * u (k >= 2 in K or D1)
                if (t > u && t <= u * 256ULL) {
                    u64 k = 0; i64 r = 0;
                    signed_divmod_safe(t, u, pool.limit, k, r);
                    if (k >= 2 && (k == 2 || bank.has_k(k))) {
                        int k_op = (k == 2 || bank.has_k(k)) ? 1 : 2;
                        u64 ar = static_cast<u64>(r >= 0 ? r : -r);
                        auto rpl = (ar == 0) ? OffsetPlan{0, 0, {}, {}, {}, {}} : plan_offset_v4(ar, bank, 2);
                        int c2 = k_op + (ar == 0 ? 0 : (rpl.cost + 1));
                        if (rpl.cost <= 2 && c2 < sib_best_ops) {
                            sib_best_ops = c2;
                            sib_kind = 2; sib_u = u; sib_k = k; sib_d2 = r;
                        }
                        // Pre-mul on sibling: t = k * (u + d_pre) + d_post!
                        i64 sk = static_cast<i64>(k);
                        i64 d0 = (r >= 0) ? (r + sk / 2) / sk : -((-r + sk / 2) / sk);
                        if (d0 != 0) {
                            i64 e = r - d0 * sk;
                            bool ok_u2 = (d0 > 0) ? (u <= pool.limit - static_cast<u64>(d0))
                                                  : (u > static_cast<u64>(-d0));
                            if (ok_u2) {
                                u64 u2 = (d0 > 0) ? (u + static_cast<u64>(d0)) : (u - static_cast<u64>(-d0));
                                if (static_cast<u128>(k) * u2 <= pool.limit) {
                                    u64 ad = static_cast<u64>(d0 > 0 ? d0 : -d0);
                                    u64 ae = static_cast<u64>(e >= 0 ? e : -e);
                                    auto dpl = plan_offset_v4(ad, bank, 1);
                                    auto epl = (ae == 0) ? OffsetPlan{0, 0, {}, {}, {}, {}} : plan_offset_v4(ae, bank, 1);
                                    if (dpl.cost <= 1 && epl.cost <= 1) {
                                        int c3 = (pool.has(u2) ? 0 : (dpl.cost + 1)) + k_op + (ae == 0 ? 0 : (epl.cost + 1));
                                        if (c3 < sib_best_ops) {
                                            sib_best_ops = c3;
                                            sib_kind = 3; sib_u = u; sib_k = k; sib_d1 = d0; sib_d2 = e;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                // (4) Exact division t = (u / k) +- d for k in K (e.g. 680*H1 = (5440*H1)/8!)
                if (u > t && u / t <= 64ULL) {
                    u64 k = (u + t / 2) / t;
                    if (k >= 2 && u % k == 0 && bank.has_k(k)) {
                        u64 base = u / k;
                        u64 dd = (t > base) ? (t - base) : (base - t);
                        auto dpl = (dd == 0) ? OffsetPlan{0, 0, {}, {}, {}, {}} : plan_offset_v4(dd, bank, 2);
                        if (dpl.cost <= 2 && 1 + (dd == 0 ? 0 : dpl.cost + 1) < sib_best_ops) {
                            sib_best_ops = 1 + (dd == 0 ? 0 : dpl.cost + 1);
                            sib_kind = 4; sib_u = u; sib_k = k;
                            sib_d2 = (t >= base) ? static_cast<i64>(dd) : -static_cast<i64>(dd);
                        }
                    }
                }
            }

            if (sib_kind == 1) {
                u64 ad = static_cast<u64>(sib_d1 > 0 ? sib_d1 : -sib_d1);
                emit_offset_smart_v4(pool, bank, ctx, tbl, ad, beam_width);
                if (sib_d1 > 0) pool.emit_add(sib_u, ad);
                else pool.emit_sub(sib_u, ad);
            } else if (sib_kind == 2) {
                u64 base = sib_u * sib_k;
                if (!pool.has(base)) {
                    if (sib_k == 2) pool.emit_add(sib_u, sib_u);
                    else {
                        emit_offset_smart_v4(pool, bank, ctx, tbl, sib_k, beam_width);
                        pool.emit_mul(sib_k, sib_u);
                    }
                }
                if (pool.has(base) && sib_d2 != 0) {
                    u64 ae = static_cast<u64>(sib_d2 > 0 ? sib_d2 : -sib_d2);
                    emit_offset_smart_v4(pool, bank, ctx, tbl, ae, beam_width);
                    if (sib_d2 > 0) pool.emit_add(base, ae);
                    else pool.emit_sub(base, ae);
                }
            } else if (sib_kind == 3) {
                u64 ad = static_cast<u64>(sib_d1 > 0 ? sib_d1 : -sib_d1);
                u64 u2 = (sib_d1 > 0) ? (sib_u + ad) : (sib_u - ad);
                if (!pool.has(u2)) {
                    emit_offset_smart_v4(pool, bank, ctx, tbl, ad, beam_width);
                    if (sib_d1 > 0) pool.emit_add(sib_u, ad);
                    else pool.emit_sub(sib_u, ad);
                }
                if (pool.has(u2)) {
                    u64 base = sib_k * u2;
                    if (!pool.has(base)) {
                        if (sib_k == 2) pool.emit_add(u2, u2);
                        else {
                            emit_offset_smart_v4(pool, bank, ctx, tbl, sib_k, beam_width);
                            pool.emit_mul(sib_k, u2);
                        }
                    }
                    if (pool.has(base) && sib_d2 != 0) {
                        u64 ae = static_cast<u64>(sib_d2 > 0 ? sib_d2 : -sib_d2);
                        emit_offset_smart_v4(pool, bank, ctx, tbl, ae, beam_width);
                        if (sib_d2 > 0) pool.emit_add(base, ae);
                        else pool.emit_sub(base, ae);
                    }
                }
            } else if (sib_kind == 4) {
                if (pool.emit_div(sib_u, sib_k)) {
                    u64 base = sib_u / sib_k;
                    if (sib_d2 != 0) {
                        u64 ae = static_cast<u64>(sib_d2 > 0 ? sib_d2 : -sib_d2);
                        emit_offset_smart_v4(pool, bank, ctx, tbl, ae, beam_width);
                        if (sib_d2 > 0) pool.emit_add(base, ae);
                        else pool.emit_sub(base, ae);
                    }
                }
            }

            if (!pool.has(t)) {
                if (!a.use_pre) {
                    u64 base = (a.q == 1) ? H : (a.q * H);
                    if (!pool.has(base) && a.q > 1) {
                        emit_offset_smart_v4(pool, bank, ctx, tbl, a.q, beam_width);
                        pool.emit_mul(a.q, H);
                    }
                    if (pool.has(base) && a.r != 0) {
                        u64 ar = static_cast<u64>(a.r > 0 ? a.r : -a.r);
                        emit_offset_smart_v4(pool, bank, ctx, tbl, ar, beam_width);
                        if (a.r > 0) pool.emit_add(base, ar);
                        else pool.emit_sub(base, ar);
                    }
                } else {
                    u64 ad = static_cast<u64>(a.d_pre > 0 ? a.d_pre : -a.d_pre);
                    u64 H2 = (a.d_pre > 0) ? (H + ad) : (H - ad);
                    if (!pool.has(H2)) {
                        if (!pool.add_checked(H2)) {
                            emit_offset_smart_v4(pool, bank, ctx, tbl, ad, beam_width);
                            if (a.d_pre > 0) pool.emit_add(H, ad);
                            else pool.emit_sub(H, ad);
                        }
                    }
                    if (pool.has(H2)) {
                        add_tree_anchor(H2);
                        cl_siblings.push_back(H2);
                        u64 qH2 = a.q * H2;
                        if (!pool.has(qH2)) {
                            emit_offset_smart_v4(pool, bank, ctx, tbl, a.q, beam_width);
                            pool.emit_mul(a.q, H2);
                        }
                        if (a.d_post != 0 && pool.has(qH2)) {
                            u64 ae = static_cast<u64>(a.d_post > 0 ? a.d_post : -a.d_post);
                            emit_offset_smart_v4(pool, bank, ctx, tbl, ae, beam_width);
                            if (a.d_post > 0) pool.emit_add(qH2, ae);
                            else pool.emit_sub(qH2, ae);
                        }
                    }
                }
            }
            if (pool.has(t)) {
                add_tree_anchor(t);
                cl_siblings.push_back(t);
            }
        }
    }

    // 10. Upgraded Prim Target-Tree + Exact-Div + Linear3 + Shifted-Factor Rescue for remaining targets!
    std::vector<u64> rem_t;
    for (u64 t : uniq_t) {
        if (!pool.has(t) && !pool.add_checked(t)) rem_t.push_back(t);
        else add_tree_anchor(t);
    }
    if (rem_t.empty()) return;

    // Refresh BankContext with lean core + top hubs + top pooled multipliers (<= 26 entries)
    {
        std::vector<u64> bank_vals;
        std::unordered_set<u64> seen_bv;
        auto push_bv = [&](u64 v) {
            if (v >= 1 && v <= pool.limit && pool.has(v) && seen_bv.insert(v).second && bank_vals.size() < 26) {
                bank_vals.push_back(v);
            }
        };
        for (u64 sv : pool.starts) push_bv(sv);
        for (size_t i = 0; i < std::min<size_t>(selected_hubs.size(), 5); ++i) push_bv(selected_hubs[i].h);
        for (u64 v : small_core) push_bv(v);
        ctx.build(bank_vals, pool.limit, 6);
    }

    // Reuse Prim target tree with DagOffsetBank residual acceleration
    struct V4RemEdge {
        int kind = 0; // 0=direct, 1=shift, 2=affine, 3=premul, 4=div, 5=prod, 6=exact_div, 7=lin3
        double est = 1e9;
        u64 u = 0, u2 = 0, q = 1;
        i64 d = 0, e = 0;
        ExactDivEdge ed;
        Linear3Edge l3;
    };

    auto update_edge = [&](u64 t, V4RemEdge& best, size_t start_ai) {
        if (best.est <= 1.5) return;
        const size_t nA = tree_anchors.size();
        for (size_t ai = start_ai; ai < nA; ++ai) {
            u64 u = tree_anchors[ai];
            if (u == t) { best = V4RemEdge{}; best.kind = 1; best.est = 0.0; best.u = u; return; }
            if (u > t && u % t == 0) {
                u64 q = u / t;
                double c = static_cast<double>(est_div_by(q, pool, ctx, tbl));
                if (c < best.est) { best = V4RemEdge{}; best.kind = 4; best.est = c; best.u = u; best.q = q; }
            }
            u64 diff = (t > u) ? (t - u) : (u - t);
            if (diff < t / 4) {
                double c = 1.0 + std::min(est_offset_cost_v4(diff, bank, tbl, 2), v2_est_cost(diff, pool, ctx, tbl));
                if (c < best.est) {
                    best = V4RemEdge{};
                    best.kind = 1; best.est = c; best.u = u;
                    best.d = (t > u) ? static_cast<i64>(diff) : -static_cast<i64>(diff);
                }
            }
            if (u >= 64 && t * 2 >= u) {
                auto ch = eval_child_on_hub_v4(0, t, 0, u, pool.limit, pool, bank, ctx, tbl, &pooled_mults, 2);
                if (ch.est_cost < best.est) {
                    best = V4RemEdge{};
                    best.est = ch.est_cost;
                    best.u = u;
                    best.q = ch.q;
                    if (!ch.use_pre) {
                        best.kind = 2; best.e = ch.r;
                    } else {
                        best.kind = 3; best.d = ch.d_pre; best.e = ch.d_post;
                    }
                }
            }
            if (u >= 256) {
                u64 hi = std::max(u, t), lo = std::min(u, t);
                if (hi / lo <= 8192ULL) {
                    auto ed = eval_exact_div_between(u, t, pool.limit, pool, ctx, tbl);
                    if (ed.valid && ed.est_cost < best.est) {
                        best = V4RemEdge{};
                        best.kind = 6; best.est = ed.est_cost; best.ed = ed;
                    }
                }
            }
            if (u >= 64 && ai < 48) {
                size_t jlim = std::min<size_t>(ai + 1, 36);
                for (size_t aj = 0; aj < jlim; ++aj) {
                    u64 u2 = tree_anchors[aj];
                    if (u2 < 64) continue;
                    u128 p128 = static_cast<u128>(u) * u2;
                    if (p128 > pool.limit) continue;
                    u64 p = static_cast<u64>(p128);
                    u64 pdiff = (t > p) ? (t - p) : (p - t);
                    if (pdiff < t / 64) {
                        double c = 1.0 + (pdiff == 0 ? 0.0 : (1.0 + est_offset_cost_v4(pdiff, bank, tbl, 2)));
                        if (c < best.est) {
                            best = V4RemEdge{};
                            best.kind = 5; best.est = c; best.u = u; best.u2 = u2;
                            best.e = (t > p) ? static_cast<i64>(pdiff) : -static_cast<i64>(pdiff);
                        }
                    }
                }
            }
        }
    };

    std::vector<V4RemEdge> cached(rem_t.size());
    std::vector<size_t> scanned(rem_t.size(), 0);
    for (size_t i = 0; i < rem_t.size(); ++i) {
        cached[i].kind = 0;
        cached[i].est = ctx.quick_est_cost(rem_t[i]);
    }
    std::vector<uint8_t> rdone(rem_t.size(), 0);
    size_t rdone_cnt = 0;

    while (rdone_cnt < rem_t.size()) {
        int best_idx = -1;
        V4RemEdge best_e;
        for (size_t i = 0; i < rem_t.size(); ++i) {
            if (rdone[i]) continue;
            u64 t = rem_t[i];
            if (pool.has(t) || pool.add_checked(t)) {
                best_idx = static_cast<int>(i);
                best_e = V4RemEdge{};
                best_e.est = 0.0;
                break;
            }
            if (scanned[i] < tree_anchors.size()) {
                update_edge(t, cached[i], scanned[i]);
                scanned[i] = tree_anchors.size();
            }
            if (best_idx < 0 || cached[i].est < best_e.est) {
                best_idx = static_cast<int>(i);
                best_e = cached[i];
            }
        }
        if (best_idx < 0) break;

        u64 t = rem_t[static_cast<size_t>(best_idx)];
        if (pool.has(t) || pool.add_checked(t)) {
            rdone[static_cast<size_t>(best_idx)] = 1;
            ++rdone_cnt;
            add_tree_anchor(t);
            continue;
        }

        if (best_e.est > 3.5) {
            auto l3 = find_best_linear3_edge(t, tree_anchors, pool.limit, pool, ctx, tbl);
            if (l3.valid && l3.est_cost < best_e.est) {
                best_e = V4RemEdge{};
                best_e.kind = 7; best_e.est = l3.est_cost; best_e.l3 = l3;
            }
        }

        int direct_ops = synthesize_via_bank_beam(pool, ctx, tbl, t, beam_width, 12, true);
        FactoredPlan best_fp;
        int fp_ops = -1;
        if ((direct_ops < 0 || direct_ops >= 5) && best_e.est >= 4.2 && bit_len(t) >= 24) {
            best_fp = find_best_factored_plan(t, pool, ctx, tbl, 2048, &tree_anchors);
            if (best_fp.valid) fp_ops = run_factored_plan(pool, ctx, tbl, best_fp, beam_width, true);
        }

        double eff_dir = (direct_ops >= 0) ? static_cast<double>(direct_ops) : 1e9;
        double eff_fp = (fp_ops > 0) ? static_cast<double>(fp_ops) : 1e9;
        double eff_edge = (best_e.kind != 0) ? best_e.est : 1e9;

        if (eff_fp < eff_dir && eff_fp <= eff_edge + 0.3) {
            run_factored_plan(pool, ctx, tbl, best_fp, beam_width, false);
        } else if (eff_edge < eff_dir - 0.15) {
            if (best_e.kind == 1) {
                u64 ad = static_cast<u64>(best_e.d > 0 ? best_e.d : -best_e.d);
                if (ad > 0) {
                    emit_offset_smart_v4(pool, bank, ctx, tbl, ad, beam_width);
                    if (best_e.d > 0) pool.emit_add(best_e.u, ad);
                    else pool.emit_sub(best_e.u, ad);
                }
            } else if (best_e.kind == 2) {
                u64 base = best_e.u;
                if (best_e.q > 1) {
                    emit_offset_smart_v4(pool, bank, ctx, tbl, best_e.q, beam_width);
                    if (pool.emit_mul(best_e.q, best_e.u)) base = best_e.q * best_e.u;
                }
                if (best_e.e != 0 && pool.has(base)) {
                    u64 ae = static_cast<u64>(best_e.e > 0 ? best_e.e : -best_e.e);
                    emit_offset_smart_v4(pool, bank, ctx, tbl, ae, beam_width);
                    if (best_e.e > 0) pool.emit_add(base, ae);
                    else pool.emit_sub(base, ae);
                }
            } else if (best_e.kind == 3) {
                u64 ad = static_cast<u64>(best_e.d > 0 ? best_e.d : -best_e.d);
                u64 u2 = (best_e.d > 0) ? (best_e.u + ad) : (best_e.u - ad);
                if (!pool.has(u2)) {
                    emit_offset_smart_v4(pool, bank, ctx, tbl, ad, beam_width);
                    if (best_e.d > 0) pool.emit_add(best_e.u, ad);
                    else pool.emit_sub(best_e.u, ad);
                }
                if (pool.has(u2)) {
                    add_tree_anchor(u2);
                    emit_offset_smart_v4(pool, bank, ctx, tbl, best_e.q, beam_width);
                    if (pool.emit_mul(best_e.q, u2)) {
                        u64 base = best_e.q * u2;
                        if (best_e.e != 0 && pool.has(base)) {
                            u64 ae = static_cast<u64>(best_e.e > 0 ? best_e.e : -best_e.e);
                            emit_offset_smart_v4(pool, bank, ctx, tbl, ae, beam_width);
                            if (best_e.e > 0) pool.emit_add(base, ae);
                            else pool.emit_sub(base, ae);
                        }
                    }
                }
            } else if (best_e.kind == 4) {
                emit_div_by(pool, ctx, tbl, best_e.u, best_e.q, beam_width);
            } else if (best_e.kind == 5) {
                if (pool.emit_mul(best_e.u, best_e.u2)) {
                    u64 prod = best_e.u * best_e.u2;
                    if (best_e.e != 0) {
                        u64 ae = static_cast<u64>(best_e.e > 0 ? best_e.e : -best_e.e);
                        emit_offset_smart_v4(pool, bank, ctx, tbl, ae, beam_width);
                        if (best_e.e > 0) pool.emit_add(prod, ae);
                        else pool.emit_sub(prod, ae);
                    }
                }
            } else if (best_e.kind == 6) {
                emit_exact_div_edge(pool, ctx, tbl, best_e.ed, t, beam_width);
                if (best_e.ed.mode == 2 && pool.has(best_e.ed.H)) add_tree_anchor(best_e.ed.H);
            } else if (best_e.kind == 7) {
                emit_linear3_edge(pool, ctx, tbl, best_e.l3, t, beam_width);
            }
        }

        if (!pool.has(t)) {
            synthesize_via_bank_beam(pool, ctx, tbl, t, beam_width, 12, false);
        }
        if (!pool.has(t)) pool.ensure_value(t, tbl);

        rdone[static_cast<size_t>(best_idx)] = 1;
        ++rdone_cnt;
        add_tree_anchor(t);
    }
}

}  // namespace struct_solver
