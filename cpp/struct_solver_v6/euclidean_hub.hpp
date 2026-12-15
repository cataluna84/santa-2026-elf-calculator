#pragma once

// Clean-room C++20 Module C: Exact Shared-Quotient / Simultaneous Euclidean-Division
// Compression (SDA-LLL + CF Convergents + Joint (H, {q_u}, {r_u}) Refinement +
// Joint {q_u} U {|r_u|} DAG Synthesis + Quotient-Difference Chaining).

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "common.hpp"
#include "lll_lattice.hpp"
#include "vac_div.hpp"

namespace struct_v6 {

struct EuclideanHub {
    u64 H = 0;
    double mdl = 0.0;
    double est_savings = 0.0;
    int hits = 0;
    std::vector<int> matched_idx;
    std::vector<u64> qs;
    std::vector<i64> rs;
};

// Score a single candidate hub H on `targets` using exact MDL bit-gain and ceiling-safe signed_divmod.
inline EuclideanHub evaluate_hub(u64 H,
                                 const std::vector<u64>& targets,
                                 u64 limit,
                                 const SmallCostTable& tbl,
                                 const ValuePool& pool) {
    EuclideanHub eh;
    eh.H = H;
    if (H < 64ULL || H > limit) return eh;

    const int nT = static_cast<int>(targets.size());
    double bit_gain_sum = 0.0;
    double op_gain_sum = 0.0;

    for (int i = 0; i < nT; ++i) {
        u64 T = targets[static_cast<size_t>(i)];
        if (T * 2ULL < H) continue;
        u64 q = 0;
        i64 r = 0;
        signed_divmod_safe(T, H, limit, q, r);
        if (q == 0ULL) continue;
        u64 ar = static_cast<u64>(r >= 0 ? r : -r);
        double logT = std::log2(static_cast<double>(T) + 1.0);
        double logQ = std::log2(static_cast<double>(q) + 1.0);
        double logR = std::log2(static_cast<double>(ar) + 1.0);
        double gain_bits = logT - (logQ + logR + 3.2);
        if (gain_bits > 2.0) {
            bit_gain_sum += gain_bits;
            double dir_ops = 1.5 + 0.72 * static_cast<double>(bit_len(T));
            double hub_ops = (q == 1ULL ? 0.0 : (1.0 + (pool.has(q) ? 0.0 : 0.75 * tbl.est_cost(q)))) +
                             (ar == 0ULL ? 0.0 : (1.0 + (pool.has(ar) ? 0.0 : 0.80 * tbl.est_cost(ar))));
            if (hub_ops < dir_ops) {
                op_gain_sum += (dir_ops - hub_ops);
            }
            eh.matched_idx.push_back(i);
            eh.qs.push_back(q);
            eh.rs.push_back(r);
        }
    }

    eh.hits = static_cast<int>(eh.matched_idx.size());
    if (eh.hits < 2) {
        eh.mdl = 0.0;
        eh.est_savings = 0.0;
        return eh;
    }

    eh.mdl = bit_gain_sum - std::log2(static_cast<double>(H) + 1.0) - log2_choose(nT, eh.hits);
    double h_build = pool.has(H) ? 0.0 : (1.5 + 0.58 * static_cast<double>(bit_len(H)));
    eh.est_savings = op_gain_sum - h_build;
    return eh;
}

// Joint least-squares + local neighborhood refinement of H for its matched (q_u, T_u) pairs.
inline EuclideanHub refine_hub_ls(const EuclideanHub& init_eh,
                                  const std::vector<u64>& targets,
                                  u64 limit,
                                  const SmallCostTable& tbl,
                                  const ValuePool& pool) {
    EuclideanHub best = init_eh;
    if (best.hits < 2) return best;

    // Least squares H* = round(sum q_u T_u / sum q_u^2)
    long double num = 0.0L;
    long double den = 0.0L;
    for (size_t k = 0; k < best.matched_idx.size(); ++k) {
        long double q = static_cast<long double>(best.qs[k]);
        long double T = static_cast<long double>(targets[static_cast<size_t>(best.matched_idx[k])]);
        num += q * T;
        den += q * q;
    }
    if (den > 0.0L) {
        long double h_est = num / den;
        if (h_est >= 64.0L && h_est <= static_cast<long double>(limit)) {
            u64 h0 = static_cast<u64>(std::llround(h_est));
            for (i64 d = -3; d <= 3; ++d) {
                if (d < 0 && h0 <= static_cast<u64>(-d) + 64ULL) continue;
                u64 hc = (d >= 0) ? (h0 + static_cast<u64>(d)) : (h0 - static_cast<u64>(-d));
                if (hc == best.H || hc < 64ULL || hc > limit) continue;
                EuclideanHub cand = evaluate_hub(hc, targets, limit, tbl, pool);
                if (cand.mdl > best.mdl + 0.05 ||
                    (std::abs(cand.mdl - best.mdl) <= 0.05 && cand.est_savings > best.est_savings)) {
                    best = std::move(cand);
                }
            }
        }
    }
    return best;
}

// Harvest candidate hidden hubs via SDA-LLL, CF convergents, exact/shifted GCDs, and square/cube roots.
inline std::vector<EuclideanHub> discover_euclidean_hubs_v6(
    const std::vector<u64>& targets,
    u64 limit,
    const SmallCostTable& tbl,
    const ValuePool& pool,
    double min_mdl = 8.5,
    int max_return = 24,
    double budget_ms = 250.0) {
    auto t0 = std::chrono::steady_clock::now();
    auto elapsed_ms = [&]() -> double {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    };

    const size_t nT = targets.size();
    if (nT < 2) return {};

    std::vector<u64> T_sorted = targets;
    std::sort(T_sorted.begin(), T_sorted.end());
    T_sorted.erase(std::unique(T_sorted.begin(), T_sorted.end()), T_sorted.end());

    std::unordered_set<u64> cand_set;
    cand_set.reserve(8192);
    auto add_cand = [&](u64 h) {
        if (h >= 64ULL && h <= limit) cand_set.insert(h);
    };

    // 0. Inject FREE already-built pool values (cone_keep!) & their 1-op bilinear products as 0/1-cost hubs!
    {
        std::vector<u64> p_large;
        p_large.reserve(pool.vals.size());
        for (u64 v : pool.vals) {
            if (v >= 64ULL && v <= limit) {
                add_cand(v);
                p_large.push_back(v);
            }
        }
        const size_t plim = std::min<size_t>(p_large.size(), 40);
        for (size_t i = 0; i < plim; ++i) {
            for (size_t j = i; j < plim; ++j) {
                u64 prod = 0;
                if (safe_mul(p_large[i], p_large[j], limit, prod)) add_cand(prod);
                u64 s = 0;
                if (safe_add(p_large[i], p_large[j], limit, s)) add_cand(s);
            }
        }
    }

    // 1. Direct targets, exact pairwise GCDs, and difference quotients
    for (size_t i = 0; i < T_sorted.size(); ++i) {
        u64 ti = T_sorted[i];
        add_cand(ti);
        for (u64 k : {1ULL, 2ULL, 3ULL, 4ULL, 6ULL, 8ULL, 9ULL}) {
            if (ti / k >= 4096ULL) {
                u64 sr = isqrt_u64(ti / k);
                add_cand(sr);
                add_cand(sr + 1ULL);
            }
            if (k <= 4ULL && ti / k >= 262144ULL) {
                u64 cr = icbrt_u64(ti / k);
                add_cand(cr);
                add_cand(cr + 1ULL);
            }
        }
        for (size_t j = i + 1; j < T_sorted.size(); ++j) {
            u64 tj = T_sorted[j];
            u64 g = std::gcd(ti, tj);
            if (g >= 64ULL) add_cand(g);
            u64 diff = tj - ti;
            if (diff >= 64ULL) {
                for (u64 m = 1ULL; m <= 12ULL; ++m) {
                    if (diff % m == 0ULL) add_cand(diff / m);
                }
            }
        }
    }

    // 2. Pairwise Continued-Fraction Convergents & Semiconvergents on T_j / T_i
    const size_t cf_lim = std::min<size_t>(T_sorted.size(), 36);
    for (size_t i = 0; i < cf_lim && elapsed_ms() < budget_ms * 0.30; ++i) {
        u64 ti = T_sorted[i];
        if (ti < 128ULL) continue;
        for (size_t j = i + 1; j < cf_lim; ++j) {
            u64 tj = T_sorted[j];
            u64 a = tj, b = ti;
            u64 p_prev = 0, p_cur = 1;
            u64 q_prev = 1, q_cur = 0;
            for (int step = 0; step < 24 && b > 0ULL; ++step) {
                u64 quot = a / b;
                u64 rem = a % b;
                // Check intermediate semiconvergent if quot > 1
                if (q_cur > 0ULL && quot > 1ULL) {
                    u64 half_q = (quot + 1ULL) / 2ULL;
                    u128 q_semi = static_cast<u128>(half_q) * q_cur + q_prev;
                    if (q_semi >= 1ULL && q_semi <= 65536ULL) {
                        u64 qs = static_cast<u64>(q_semi);
                        add_cand((ti + qs / 2ULL) / qs);
                    }
                }
                u128 p_nxt = static_cast<u128>(quot) * p_cur + p_prev;
                u128 q_nxt = static_cast<u128>(quot) * q_cur + q_prev;
                if (q_nxt > 65536ULL || p_nxt > (static_cast<u128>(1) << 62)) break;
                p_prev = p_cur; p_cur = static_cast<u64>(p_nxt);
                q_prev = q_cur; q_cur = static_cast<u64>(q_nxt);
                if (q_cur >= 1ULL && ti >= q_cur * 64ULL) {
                    add_cand((ti + q_cur / 2ULL) / q_cur);
                }
                a = b;
                b = rem;
            }
        }
    }

    // 3. Simultaneous Diophantine Approximation (SDA) via Clean-Room LLL!
    // Recovers hidden hub H even when EVERY target in the window has non-zero remainder r_u != 0!
    if (T_sorted.size() >= 3) {
        auto run_sda_window = [&](const std::vector<u64>& W_t, i128 R_scale) {
            const size_t k = W_t.size();
            if (k < 3) return;
            u64 T0 = W_t[0];
            if (T0 < 128ULL) return;
            // Lattice rows:
            //   Row 0: [ R_scale, T_1, T_2, ..., T_{k-1} ]
            //   Row j: [ 0, ..., -T_0 (at col j), ... ]
            std::vector<std::vector<i128>> B(k, std::vector<i128>(k, 0));
            B[0][0] = R_scale;
            for (size_t j = 1; j < k; ++j) {
                B[0][j] = static_cast<i128>(W_t[j]);
                B[j][j] = -static_cast<i128>(T0);
            }
            lll_reduce(B, 0.99L, 220);

            for (size_t row = 0; row < k; ++row) {
                i128 b0 = B[row][0];
                if (b0 == 0 || (b0 % R_scale) != 0) continue;
                i128 q0_signed = b0 / R_scale;
                i128 q0 = (q0_signed >= 0) ? q0_signed : -q0_signed;
                if (q0 < 1 || q0 > 262144) continue;
                u64 q0u = static_cast<u64>(q0);
                if (T0 < q0u * 64ULL) continue;
                u64 H = (T0 + q0u / 2ULL) / q0u;
                add_cand(H);
                if (H > 64ULL) add_cand(H - 1ULL);
                if (H < limit) add_cand(H + 1ULL);
                // Direct joint least-squares estimate using all k targets in the window
                if (H >= 64ULL) {
                    long double num = static_cast<long double>(q0u) * static_cast<long double>(T0);
                    long double den = static_cast<long double>(q0u) * static_cast<long double>(q0u);
                    for (size_t j = 1; j < k; ++j) {
                        u64 qj = (W_t[j] + H / 2ULL) / H;
                        if (qj >= 1ULL && qj <= 262144ULL) {
                            num += static_cast<long double>(qj) * static_cast<long double>(W_t[j]);
                            den += static_cast<long double>(qj) * static_cast<long double>(qj);
                        }
                    }
                    if (den > 0.0L) {
                        long double h_ls = num / den;
                        if (h_ls >= 64.0L && h_ls <= static_cast<long double>(limit)) {
                            u64 hls = static_cast<u64>(std::llround(h_ls));
                            add_cand(hls);
                            if (hls > 64ULL) add_cand(hls - 1ULL);
                            if (hls < limit) add_cand(hls + 1ULL);
                        }
                    }
                }
            }
        };

        for (size_t wsize : {size_t{4}, size_t{5}, size_t{6}}) {
            if (T_sorted.size() < wsize) continue;
            for (size_t start = 0; start + wsize <= T_sorted.size() && elapsed_ms() < budget_ms * 0.65; start += 2) {
                std::vector<u64> win(T_sorted.begin() + static_cast<ptrdiff_t>(start),
                                     T_sorted.begin() + static_cast<ptrdiff_t>(start + wsize));
                run_sda_window(win, static_cast<i128>(1) << 12);
                run_sda_window(win, static_cast<i128>(1) << 18);
            }
        }
        // Also run a strided window spanning across decades!
        if (T_sorted.size() >= 8 && elapsed_ms() < budget_ms * 0.72) {
            std::vector<u64> strided;
            size_t step = T_sorted.size() / 5;
            for (size_t i = 0; i < T_sorted.size() && strided.size() < 5; i += std::max<size_t>(1, step)) {
                strided.push_back(T_sorted[i]);
            }
            run_sda_window(strided, static_cast<i128>(1) << 14);
            run_sda_window(strided, static_cast<i128>(1) << 20);
        }
    }

    // 4. Score all candidates, refine top hubs via exact LS, and split top hubs to expose primitive atoms!
    std::vector<EuclideanHub> good;
    good.reserve(128);
    for (u64 h : cand_set) {
        if (elapsed_ms() > budget_ms * 0.90) break;
        EuclideanHub eh = evaluate_hub(h, targets, limit, tbl, pool);
        if (eh.mdl >= min_mdl && eh.hits >= 2) {
            good.push_back(std::move(eh));
        }
    }

    std::sort(good.begin(), good.end(), [](const EuclideanHub& a, const EuclideanHub& b) {
        if (a.mdl != b.mdl) return a.mdl > b.mdl;
        if (a.est_savings != b.est_savings) return a.est_savings > b.est_savings;
        return a.H < b.H;
    });
    if (good.size() > 48) good.resize(48);

    // Refine & split top hubs, keeping both the exact LS hub and any near-tied neighbor (+-1)
    // so downstream DAG synthesis can choose between prime H and smooth H+-1!
    std::unordered_set<u64> extra_splits;
    std::vector<EuclideanHub> refined_extras;
    for (size_t i = 0; i < good.size(); ++i) {
        EuclideanHub orig = good[i];
        EuclideanHub ref = refine_hub_ls(orig, targets, limit, tbl, pool);
        if (orig.H != ref.H && orig.mdl >= ref.mdl - 0.75) {
            refined_extras.push_back(std::move(orig));
        }
        good[i] = std::move(ref);
        u64 hi = good[i].H;
        if (i < 8) {
            if (hi > 64ULL) extra_splits.insert(hi - 1ULL);
            if (hi < limit) extra_splits.insert(hi + 1ULL);
        }
        for (u64 k : {2ULL, 3ULL, 4ULL, 5ULL, 6ULL, 8ULL}) {
            if (hi % k == 0ULL && hi / k >= 64ULL) extra_splits.insert(hi / k);
        }
        u64 sr = isqrt_u64(hi);
        if (sr >= 64ULL) { extra_splits.insert(sr); extra_splits.insert(sr + 1ULL); }
        for (size_t j = i + 1; j < std::min<size_t>(good.size(), 16); ++j) {
            u64 g = std::gcd(hi, good[j].H);
            if (g >= 64ULL) extra_splits.insert(g);
        }
    }
    for (auto& ex : refined_extras) good.push_back(std::move(ex));
    for (u64 hs : extra_splits) {
        if (!cand_set.count(hs)) {
            EuclideanHub eh = evaluate_hub(hs, targets, limit, tbl, pool);
            if (eh.mdl >= min_mdl && eh.hits >= 2) {
                good.push_back(std::move(eh));
            }
        }
    }

    // Deduplicate by H and sort by (est_savings, mdl)
    std::sort(good.begin(), good.end(), [](const EuclideanHub& a, const EuclideanHub& b) {
        if (a.est_savings != b.est_savings) return a.est_savings > b.est_savings;
        if (a.mdl != b.mdl) return a.mdl > b.mdl;
        return a.H < b.H;
    });
    std::vector<EuclideanHub> out;
    std::unordered_set<u64> seen_h;
    for (auto& eh : good) {
        if (!seen_h.insert(eh.H).second) continue;
        out.push_back(std::move(eh));
        if (static_cast<int>(out.size()) >= max_return) break;
    }
    return out;
}

// ============================================================================
// Joint Multi-Target DAG Builder for {q_u} U {|r_u|} + Quotient-Diff Chaining
// ============================================================================

// Build a batch of auxiliary integers `aux_vals` jointly into `pool`, exploiting:
//   - Existing pool values (0 ops)
//   - 1-op and 2-op relations among aux_vals (v2 = v1 +- d, v2 = k * v1, v2 = v1 / k)
//   - Signed VAC over smooth shared factors when aux_vals has >= 4 medium values!
inline void build_joint_qr_dag(ValuePool& pool,
                               const SmallCostTable& tbl,
                               const std::vector<u64>& raw_aux) {
    if (raw_aux.empty()) return;
    std::vector<u64> aux;
    aux.reserve(raw_aux.size());
    std::unordered_set<u64> seen;
    for (u64 v : raw_aux) {
        if (v >= 1ULL && v <= pool.limit && !pool.has(v) && seen.insert(v).second) {
            aux.push_back(v);
        }
    }
    if (aux.empty()) return;
    std::sort(aux.begin(), aux.end());

    // Build small values (<= 256) first via SmallCostTable so they act as shared building blocks!
    std::vector<u64> rem;
    for (u64 v : aux) {
        if (v <= 256ULL) {
            pool.ensure_value(v, tbl);
        } else {
            rem.push_back(v);
        }
    }
    if (rem.empty()) return;

    // For remaining values (> 256), iteratively pick the cheapest to build from current pool
    // (checking 1-op, 2-op, nearest-diff, exact multiple/divisor, or ensure_value)!
    std::vector<uint8_t> built(rem.size(), 0);
    for (size_t step = 0; step < rem.size(); ++step) {
        int best_i = -1;
        double best_c = 1e18;
        int best_mode = 0; // 0=1op/2op, 1=affine_from_prev, 2=div_from_prev, 3=direct
        u64 best_base = 0, best_k = 0;
        i64 best_r = 0;

        for (size_t i = 0; i < rem.size(); ++i) {
            if (built[i]) continue;
            u64 v = rem[i];
            if (pool.has(v)) { built[i] = 1; continue; }

            // Check direct pool 1-op quickly
            double dir_c = static_cast<double>(tbl.est_cost(v));
            if (dir_c < best_c) {
                best_c = dir_c;
                best_i = static_cast<int>(i);
                best_mode = 3;
            }
            // Check relation from already-built `rem` elements (quotient/remainder sharing!)
            for (size_t j = 0; j < rem.size(); ++j) {
                if (!built[j]) continue;
                u64 u = rem[j];
                if (u < 4ULL || u == v) continue;
                if (v > u) {
                    u64 q = 0;
                    i64 r = 0;
                    signed_divmod_safe(v, u, pool.limit, q, r);
                    if (q >= 1ULL && q <= 256ULL) {
                        u64 ar = static_cast<u64>(r >= 0 ? r : -r);
                        double c = (q == 1ULL ? 0.0 : (1.0 + (pool.has(q) ? 0.0 : static_cast<double>(tbl.est_cost(q))))) +
                                   (ar == 0ULL ? 0.0 : (1.0 + (pool.has(ar) ? 0.0 : static_cast<double>(tbl.est_cost(ar)))));
                        if (c < best_c) {
                            best_c = c;
                            best_i = static_cast<int>(i);
                            best_mode = 1;
                            best_base = u;
                            best_k = q;
                            best_r = r;
                        }
                    }
                } else {
                    // Exact div u / k = v
                    if (u % v == 0ULL) {
                        u64 k = u / v;
                        double c = 1.0 + (pool.has(k) ? 0.0 : static_cast<double>(tbl.est_cost(k)));
                        if (c < best_c) {
                            best_c = c;
                            best_i = static_cast<int>(i);
                            best_mode = 2;
                            best_base = u;
                            best_k = k;
                        }
                    }
                }
            }
        }
        if (best_i < 0) break;
        size_t idx = static_cast<size_t>(best_i);
        u64 v = rem[idx];
        if (!pool.try_build_in_2(v)) {
            if (best_mode == 1) {
                if (pool.emit_scaled(best_base, best_k, tbl)) {
                    u64 mid = best_base * best_k;
                    if (best_r != 0) {
                        u64 ar = static_cast<u64>(best_r > 0 ? best_r : -best_r);
                        if (pool.ensure_value(ar, tbl)) {
                            if (best_r > 0) pool.emit_add(mid, ar);
                            else pool.emit_sub(mid, ar);
                        }
                    }
                }
            } else if (best_mode == 2) {
                if (pool.ensure_value(best_k, tbl)) {
                    pool.emit_div(best_base, best_k);
                }
            }
            if (!pool.has(v)) pool.ensure_value(v, tbl);
        }
        built[idx] = 1;
    }
}

struct EuclideanSolveResult {
    bool ok = false;
    int hubs_used = 0;
    int targets_via_hubs = 0;
    int qdiff_chains_used = 0;
};

// Full Module C solver: select optimal multi-hub set, build Hub DAG, jointly optimize {q_u} U {|r_u|}
// with quotient-difference chaining, and close remaining targets via LLL Target DAG!
inline EuclideanSolveResult solve_euclidean_hubs_v6(ValuePool& pool,
                                                    const SmallCostTable& tbl,
                                                    const std::vector<u64>& targets,
                                                    const std::vector<EuclideanHub>& precomputed_hubs,
                                                    int max_hubs = 6,
                                                    double budget_ms = 350.0) {
    EuclideanSolveResult res;
    const int nT = static_cast<int>(targets.size());
    if (nT == 0) { res.ok = true; return res; }
    const u64 limit = pool.limit;

    // 1. Greedy marginal-gain hub selection (avoids register bloat by capping at max_hubs <= 8!)
    std::vector<double> cur_best_cost(static_cast<size_t>(nT), 0.0);
    std::vector<int> assigned_hub(static_cast<size_t>(nT), -1);
    std::vector<u64> assigned_q(static_cast<size_t>(nT), 0);
    std::vector<i64> assigned_r(static_cast<size_t>(nT), 0);

    for (int i = 0; i < nT; ++i) {
        cur_best_cost[static_cast<size_t>(i)] =
            pool.has(targets[static_cast<size_t>(i)])
                ? 0.0
                : (1.5 + 0.72 * static_cast<double>(bit_len(targets[static_cast<size_t>(i)])));
    }

    std::vector<u64> selected_hubs;
    std::vector<uint8_t> hub_taken(precomputed_hubs.size(), 0);

    for (int hstep = 0; hstep < max_hubs; ++hstep) {
        int best_hi = -1;
        double best_gain = 1.5; // require genuine net op savings!

        for (size_t hi = 0; hi < precomputed_hubs.size(); ++hi) {
            if (hub_taken[hi]) continue;
            u64 H = precomputed_hubs[hi].H;
            double build_c = pool.has(H) ? 0.0 : (1.5 + 0.55 * static_cast<double>(bit_len(H)));
            // Discount build_c if H is a square/product/small multiple of an already-selected hub!
            for (u64 prevH : selected_hubs) {
                if (H % prevH == 0ULL && H / prevH <= 64ULL) {
                    build_c = std::min(build_c, 1.0 + 0.6 * tbl.est_cost(H / prevH));
                } else if (prevH % H == 0ULL && prevH / H <= 64ULL) {
                    build_c = std::min(build_c, 1.0 + 0.6 * tbl.est_cost(prevH / H));
                } else if (static_cast<u128>(prevH) * prevH == static_cast<u128>(H)) {
                    build_c = std::min(build_c, 1.0);
                }
            }

            double gain = -build_c;
            for (int ti = 0; ti < nT; ++ti) {
                u64 T = targets[static_cast<size_t>(ti)];
                if (T * 2ULL < H) continue;
                u64 q = 0;
                i64 r = 0;
                signed_divmod_safe(T, H, limit, q, r);
                if (q == 0ULL) continue;
                u64 ar = static_cast<u64>(r >= 0 ? r : -r);
                double c = (q == 1ULL ? 0.0 : (1.0 + (pool.has(q) ? 0.0 : 0.72 * tbl.est_cost(q)))) +
                           (ar == 0ULL ? 0.0 : (1.0 + (pool.has(ar) ? 0.0 : 0.78 * tbl.est_cost(ar))));
                if (c < cur_best_cost[static_cast<size_t>(ti)]) {
                    gain += (cur_best_cost[static_cast<size_t>(ti)] - c);
                }
            }
            if (gain > best_gain) {
                best_gain = gain;
                best_hi = static_cast<int>(hi);
            }
        }

        if (best_hi < 0) break;
        hub_taken[static_cast<size_t>(best_hi)] = 1;
        int slot = static_cast<int>(selected_hubs.size());
        u64 H = precomputed_hubs[static_cast<size_t>(best_hi)].H;
        selected_hubs.push_back(H);

        for (int ti = 0; ti < nT; ++ti) {
            u64 T = targets[static_cast<size_t>(ti)];
            if (T * 2ULL < H) continue;
            u64 q = 0;
            i64 r = 0;
            signed_divmod_safe(T, H, limit, q, r);
            if (q == 0ULL) continue;
            u64 ar = static_cast<u64>(r >= 0 ? r : -r);
            double c = (q == 1ULL ? 0.0 : (1.0 + (pool.has(q) ? 0.0 : 0.72 * tbl.est_cost(q)))) +
                       (ar == 0ULL ? 0.0 : (1.0 + (pool.has(ar) ? 0.0 : 0.78 * tbl.est_cost(ar))));
            if (c < cur_best_cost[static_cast<size_t>(ti)]) {
                cur_best_cost[static_cast<size_t>(ti)] = c;
                assigned_hub[static_cast<size_t>(ti)] = slot;
                assigned_q[static_cast<size_t>(ti)] = q;
                assigned_r[static_cast<size_t>(ti)] = r;
            }
        }
    }

    res.hubs_used = static_cast<int>(selected_hubs.size());

    // 2. Build selected hubs using Module B's LLL Target DAG (captures H2 = H1^2, H2 = a*H1 +- b, H3 = H1*H2, exact div!)
    if (!selected_hubs.empty()) {
        std::vector<u64> sorted_hubs = selected_hubs;
        std::sort(sorted_hubs.begin(), sorted_hubs.end());
        solve_lll_target_dag(pool, tbl, sorted_hubs, 32, 8, std::min(80.0, budget_ms * 0.25));
    }

    // 3. Plan quotient-difference chaining per hub & collect ALL needed {q_u / dq_u} U {|r_u|} jointly!
    struct HubItem {
        int ti = -1;
        u64 q = 0;
        i64 r = 0;
        bool use_qdiff = false;
        u64 prev_q = 0;
        u64 dq = 0;
    };
    std::vector<std::vector<HubItem>> per_hub(selected_hubs.size());
    for (int ti = 0; ti < nT; ++ti) {
        int h = assigned_hub[static_cast<size_t>(ti)];
        if (h >= 0 && !pool.has(targets[static_cast<size_t>(ti)])) {
            per_hub[static_cast<size_t>(h)].push_back(
                HubItem{ti, assigned_q[static_cast<size_t>(ti)], assigned_r[static_cast<size_t>(ti)], false, 0, 0});
        }
    }

    std::vector<u64> joint_qr;
    joint_qr.reserve(static_cast<size_t>(nT * 2));

    for (size_t hi = 0; hi < selected_hubs.size(); ++hi) {
        auto& items = per_hub[hi];
        std::sort(items.begin(), items.end(), [](const HubItem& a, const HubItem& b) {
            return a.q < b.q;
        });
        u64 H = selected_hubs[hi];
        for (size_t k = 0; k < items.size(); ++k) {
            u64 q = items[k].q;
            if (k > 0 && q > items[k - 1].q) {
                u64 prev_q = items[k - 1].q;
                u64 dq = q - prev_q;
                // Check if quotient-difference chaining (prev_q * H + dq * H) is strictly cheaper and ceiling-safe!
                u64 dqH = 0;
                if (safe_mul(dq, H, limit, dqH)) {
                    int c_direct = (q <= 1ULL || pool.has(q)) ? 0 : tbl.est_cost(q);
                    int c_diff = (dq <= 1ULL ? 0 : (1 + (pool.has(dq) ? 0 : tbl.est_cost(dq))));
                    if (c_diff + 1 < c_direct) {
                        items[k].use_qdiff = true;
                        items[k].prev_q = prev_q;
                        items[k].dq = dq;
                    }
                }
            }
            if (items[k].use_qdiff) {
                if (items[k].dq > 1ULL) joint_qr.push_back(items[k].dq);
            } else {
                if (q > 1ULL) joint_qr.push_back(q);
            }
            if (items[k].r != 0) {
                joint_qr.push_back(static_cast<u64>(items[k].r > 0 ? items[k].r : -items[k].r));
            }
        }
    }

    // Build ALL quotients and remainders jointly in ONE shared DAG!
    build_joint_qr_dag(pool, tbl, joint_qr);

    // 4. Emit hub-assigned targets (with quotient-difference chaining!)
    for (size_t hi = 0; hi < selected_hubs.size(); ++hi) {
        u64 H = selected_hubs[hi];
        if (!pool.has(H)) continue;
        for (const auto& it : per_hub[hi]) {
            u64 T = targets[static_cast<size_t>(it.ti)];
            if (pool.has(T)) continue;
            u64 qH = 0;
            bool ok_qH = false;
            if (it.use_qdiff) {
                u64 prev_qH = it.prev_q * H;
                if (pool.has(prev_qH) && pool.emit_scaled(H, it.dq, tbl)) {
                    u64 dqH = it.dq * H;
                    if (pool.emit_add(prev_qH, dqH)) {
                        qH = prev_qH + dqH;
                        ok_qH = true;
                        res.qdiff_chains_used++;
                    }
                }
            }
            if (!ok_qH) {
                if (pool.emit_scaled(H, it.q, tbl)) {
                    qH = it.q * H;
                    ok_qH = true;
                }
            }
            if (ok_qH) {
                if (it.r == 0) {
                    if (pool.has(T)) res.targets_via_hubs++;
                } else {
                    u64 ar = static_cast<u64>(it.r > 0 ? it.r : -it.r);
                    if (pool.ensure_value(ar, tbl)) {
                        bool ok = (it.r > 0) ? pool.emit_add(qH, ar) : pool.emit_sub(qH, ar);
                        if (ok && pool.has(T)) res.targets_via_hubs++;
                    }
                }
            }
        }
    }

    // 5. Close any remaining uncovered targets using Module B's LLL Target DAG (reusing built hubs!)
    std::vector<u64> remaining;
    for (u64 T : targets) {
        if (!pool.has(T) && !pool.try_build_in_2(T)) {
            remaining.push_back(T);
        }
    }
    if (!remaining.empty()) {
        solve_lll_target_dag(pool, tbl, remaining, 48, 12, std::max(80.0, budget_ms * 0.45));
    }

    res.ok = true;
    for (u64 T : targets) {
        if (!pool.has(T)) { res.ok = false; break; }
    }
    return res;
}

}  // namespace struct_v6
