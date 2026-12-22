#pragma once

#include <omp.h>
#include "common.hpp"

namespace lab_alg {

struct FactorSplitStats {
    int hits_d1_2f = 0;
    int hits_d1_3f = 0;
    int hits_div_outer = 0;
    int hits_div_inner = 0;
    int hits_div_diff = 0;
    int hits_div_inter_factor = 0;
    int targets_covered_nodiv = 0;
    int targets_covered_div = 0;
    int shared_factors_ge2 = 0;
    double elapsed_sec = 0.0;
};

struct FactorCandidate {
    int t_idx = -1;
    int est_cost = 999; // marginal cost estimate
    bool uses_div = false;
    uint8_t template_kind = 0; // 0=d1_2f, 1=d1_3f, 2=outer_div, 3=inner_div, 4=diff_div
    std::vector<uint64_t> nodes; // all values needed (factors + intermediates + r + d)
};

// Build candidate node sets for:
//   (1) Cold d=1 only (allow_div = false, warm_vals empty)
//   (2) Cold d>=1 with exact division (allow_div = true, warm_vals empty)
//   (3) Warm Exact-Division & Factor-Tree Upgrade on head (allow_div = true, warm_vals = V_head)
inline std::vector<uint64_t> run_exp2_factorsplit_extract(const PuzzleData& pz,
                                                          const FactorEngine& fe,
                                                          bool allow_div,
                                                          const std::vector<uint64_t>& warm_vals,
                                                          FactorSplitStats& stats,
                                                          int max_out_nodes = 1100) {
    auto t0 = Clock::now();
    stats = FactorSplitStats{};
    const uint64_t vl = pz.vl;
    const int K = static_cast<int>(pz.targets.size());
    const bool is_warm = !warm_vals.empty();

    uint64_t max_t = 0;
    for (uint64_t t : pz.targets) max_t = std::max(max_t, t);
    const int max_bits = static_cast<int>(std::bit_width(max_t));
    const bool is_30b = (max_bits >= 26);

    // Factor bounds: at 20b, 2-factor <= 2^12; at 30b, 2-factor <= 2^18 and 3-factor <= 2^12.
    const uint64_t max_f2 = is_30b ? (1ULL << 18) : (1ULL << 12);
    const uint64_t max_f3 = is_30b ? (1ULL << 12) : (1ULL << 9);

    SmallLayers L0 = build_small_layers(pz, true);

    // Build cost map and parent map.
    // In warm mode, every value in warm_vals has cost 0 (already in DAG) and we also add D1(warm_vals) at cost 1!
    U64IntMap cost = L0.cost;
    std::unordered_map<uint64_t, std::pair<uint64_t, uint64_t>, SplitMix64Hash> parent = L0.parent;
    U64Set base_zero_set(pz.sv.begin(), pz.sv.end());

    std::vector<uint64_t> pool_r; // residuals r
    std::vector<uint64_t> pool_d; // divisors d >= 2

    if (is_warm) {
        for (uint64_t v : warm_vals) {
            base_zero_set.insert(v);
            cost[v] = 0;
        }
        std::vector<uint64_t> W(base_zero_set.begin(), base_zero_set.end());
        std::sort(W.begin(), W.end());
        for (uint64_t v : W) {
            pool_r.push_back(v);
            if (v >= 2 && v <= 4096) pool_d.push_back(v);
        }
        // Add D1(W) at cost 1 (for factor lookups and small residuals/divisors)
        for (size_t i = 0; i < W.size(); ++i) {
            for (size_t j = i; j < W.size(); ++j) {
                for_each_pair_op(W[i], W[j], vl, [&](uint64_t r, char) {
                    auto it = cost.find(r);
                    if (it == cost.end() || it->second > 1) {
                        cost[r] = 1;
                        parent[r] = {W[i], W[j]};
                    }
                });
            }
        }
        // Also add small D1(W) to pool_r and pool_d
        std::vector<uint64_t> small_d1w;
        for (const auto& kv : cost) {
            if (kv.second == 1 && kv.first <= 65536) small_d1w.push_back(kv.first);
        }
        std::sort(small_d1w.begin(), small_d1w.end());
        for (size_t i = 0; i < small_d1w.size() && pool_r.size() < 260; ++i) {
            pool_r.push_back(small_d1w[i]);
            if (small_d1w[i] >= 2 && small_d1w[i] <= 512 && pool_d.size() < 64) {
                pool_d.push_back(small_d1w[i]);
            }
        }
    } else {
        // Cold pool: D0 + D1 + smallest S2 values
        for (uint64_t v : L0.d0) {
            pool_r.push_back(v);
            if (v >= 2 && v <= 2048) pool_d.push_back(v);
        }
        std::vector<uint64_t> d1_sorted = L0.d1;
        std::sort(d1_sorted.begin(), d1_sorted.end());
        for (uint64_t v : d1_sorted) {
            pool_r.push_back(v);
            if (v >= 2 && v <= 1024 && pool_d.size() < 60) pool_d.push_back(v);
        }
        std::vector<uint64_t> s2_sorted = L0.s2_vals;
        std::sort(s2_sorted.begin(), s2_sorted.end());
        for (uint64_t v : s2_sorted) {
            if (pool_r.size() < 180) pool_r.push_back(v);
            if (v >= 2 && v <= 64 && pool_d.size() < 80) pool_d.push_back(v);
        }
    }

    // Deduplicate & sort pool_r and pool_d
    std::sort(pool_r.begin(), pool_r.end());
    pool_r.erase(std::unique(pool_r.begin(), pool_r.end()), pool_r.end());
    std::sort(pool_d.begin(), pool_d.end());
    pool_d.erase(std::unique(pool_d.begin(), pool_d.end()), pool_d.end());

    // Build fast 1-step-from-small helper for 30b factors:
    // Any factor f in cost has known cost 0..3.
    // What if a 15b factor f is NOT in cost, can it be made in 1 op from (S2, D0)?
    // Let's also build a small set of "cheap base" values (cost <= 1) for quick 1-step checks!
    std::vector<uint64_t> cheap_base;
    for (const auto& kv : cost) {
        if (kv.second <= 1) cheap_base.push_back(kv.first);
    }
    std::sort(cheap_base.begin(), cheap_base.end());
    if (cheap_base.size() > 140) cheap_base.resize(140);

    // Helper: lookup exact known cost of factor f (or 1-op from cost<=2 using D0/D1, or (a*b)/d exact div)
    auto lookup_factor_cost = [&](uint64_t f, std::vector<uint64_t>& extra_nodes, bool& used_inter_div) -> int {
        used_inter_div = false;
        auto it = cost.find(f);
        if (it != cost.end()) return it->second;
        // Try 1 op from cost<=2 using D0 (for 30b factors)
        for (uint64_t s : pz.sv) {
            int best_c = 99;
            uint64_t best_x = 0;
            for_each_inverse_op(f, s, vl, [&](uint64_t x, char) {
                auto it2 = cost.find(x);
                if (it2 != cost.end() && it2->second <= 2 && it2->second + 1 < best_c) {
                    best_c = it2->second + 1;
                    best_x = x;
                }
            });
            if (best_c <= 3) {
                extra_nodes.push_back(best_x);
                return best_c;
            }
        }
        // Template D3: intermediate factor division f = (a * b) / d with a, b in cheap_base, d in pool_d
        if (allow_div && f <= max_f2) {
            for (size_t di = 0; di < pool_d.size() && di < 24; ++di) {
                uint64_t d = pool_d[di];
                uint64_t prod = 0;
                if (!safe_mul(f, d, vl, prod)) break;
                auto it2 = cost.find(prod);
                if (it2 != cost.end() && it2->second <= 2) {
                    extra_nodes.push_back(prod);
                    extra_nodes.push_back(d);
                    used_inter_div = true;
                    return it2->second + 1 + (cost.count(d) ? cost.at(d) : 1);
                }
            }
        }
        return 99;
    };

    // Per-target candidate lists (computed in parallel across targets!)
    std::vector<std::vector<FactorCandidate>> per_t(static_cast<size_t>(K));
    std::vector<FactorSplitStats> per_t_stats(static_cast<size_t>(K));

    #pragma omp parallel for schedule(dynamic, 1)
    for (int ti = 0; ti < K; ++ti) {
        uint64_t T = pz.targets[static_cast<size_t>(ti)];
        auto& cands = per_t[static_cast<size_t>(ti)];
        auto& st = per_t_stats[static_cast<size_t>(ti)];
        std::vector<std::pair<uint64_t, uint64_t>> f2s;
        std::vector<std::array<uint64_t, 3>> f3s;

        auto eval_number = [&](uint64_t N,
                               uint64_t d_used,
                               uint64_t r_used,
                               uint64_t mid_q, // intermediate Q if needed (0 if none)
                               uint8_t tkind,
                               int base_ops) {
            bool uses_div = (d_used > 1);
            // 2-factor splits N = f1 * f2
            fe.enumerate_2factors(N, max_f2, f2s);
            for (const auto& [f1, f2] : f2s) {
                std::vector<uint64_t> ex1, ex2;
                bool id1 = false, id2 = false;
                int c1 = lookup_factor_cost(f1, ex1, id1);
                if (c1 > 3) continue;
                int c2 = lookup_factor_cost(f2, ex2, id2);
                if (c2 > 3) continue;
                int tot = base_ops + c1 + c2;
                if (tot > (is_30b ? 11 : 9)) continue;

                FactorCandidate fc;
                fc.t_idx = ti;
                fc.est_cost = tot;
                fc.uses_div = uses_div || id1 || id2;
                fc.template_kind = tkind;
                fc.nodes.push_back(f1);
                fc.nodes.push_back(f2);
                fc.nodes.push_back(N);
                if (mid_q > 0) fc.nodes.push_back(mid_q);
                if (r_used > 0) fc.nodes.push_back(r_used);
                if (d_used > 1) fc.nodes.push_back(d_used);
                for (uint64_t x : ex1) fc.nodes.push_back(x);
                for (uint64_t x : ex2) fc.nodes.push_back(x);
                cands.push_back(std::move(fc));

                if (id1 || id2) st.hits_div_inter_factor++;
                if (tkind == 0) st.hits_d1_2f++;
                else if (tkind == 2) st.hits_div_outer++;
                else if (tkind == 3) st.hits_div_inner++;
                else if (tkind == 4) st.hits_div_diff++;
            }

            // 3-factor splits N = f1 * f2 * f3 (crucial at 30b, also tested at 20b!)
            if (is_30b || d_used == 1) {
                fe.enumerate_3factors(N, max_f3, f3s, 32);
                for (const auto& arr : f3s) {
                    std::vector<uint64_t> ex1, ex2, ex3;
                    bool id1 = false, id2 = false, id3 = false;
                    int c1 = lookup_factor_cost(arr[0], ex1, id1);
                    if (c1 > 2) continue;
                    int c2 = lookup_factor_cost(arr[1], ex2, id2);
                    if (c2 > 2) continue;
                    int c3 = lookup_factor_cost(arr[2], ex3, id3);
                    if (c3 > 2) continue;
                    int tot = base_ops + 1 + c1 + c2 + c3; // +1 for second multiply
                    if (tot > (is_30b ? 11 : 9)) continue;

                    // Pick best 2-factor intermediate p12 = f1*f2 (or f1*f3 or f2*f3)
                    uint64_t p12 = arr[0] * arr[1];
                    if (p12 > vl) continue;
                    FactorCandidate fc;
                    fc.t_idx = ti;
                    fc.est_cost = tot;
                    fc.uses_div = uses_div || id1 || id2 || id3;
                    fc.template_kind = (d_used == 1) ? 1 : tkind;
                    fc.nodes.push_back(arr[0]);
                    fc.nodes.push_back(arr[1]);
                    fc.nodes.push_back(arr[2]);
                    fc.nodes.push_back(p12);
                    fc.nodes.push_back(N);
                    if (mid_q > 0) fc.nodes.push_back(mid_q);
                    if (r_used > 0) fc.nodes.push_back(r_used);
                    if (d_used > 1) fc.nodes.push_back(d_used);
                    for (uint64_t x : ex1) fc.nodes.push_back(x);
                    for (uint64_t x : ex2) fc.nodes.push_back(x);
                    for (uint64_t x : ex3) fc.nodes.push_back(x);
                    cands.push_back(std::move(fc));

                    if (id1 || id2 || id3) st.hits_div_inter_factor++;
                    if (d_used == 1) st.hits_d1_3f++;
                    else if (tkind == 2) st.hits_div_outer++;
                    else if (tkind == 3) st.hits_div_inner++;
                    else if (tkind == 4) st.hits_div_diff++;
                }
            }
        };

        // 1) Pure near-factorization (d = 1): T ± r = f1 * f2 (* f3)
        eval_number(T, 1, 0, 0, 0, 1);
        for (uint64_t r : pool_r) {
            int cr = cost.count(r) ? cost.at(r) : 2;
            uint64_t n_sub = 0, n_add = 0;
            if (safe_sub(T, r, vl, n_sub)) eval_number(n_sub, 1, r, 0, 0, 2 + cr);
            if (safe_add(T, r, vl, n_add)) eval_number(n_add, 1, r, 0, 0, 2 + cr);
        }

        // Cross-target differences (d = 1): |T - T_j| = f1 * f2 (* f3)
        for (int tj = 0; tj < K; ++tj) {
            if (tj == ti) continue;
            uint64_t Tj = pz.targets[static_cast<size_t>(tj)];
            uint64_t diff = (T > Tj) ? (T - Tj) : (Tj - T);
            if (diff >= 4 && diff <= vl) {
                eval_number(diff, 1, Tj, 0, 0, 2);
            }
        }

        // 2) Multiplicative Scaling + Exact Division (d > 1)
        if (allow_div) {
            // Template D1 (Outer Div): Q = d * T <= vl, N = Q ± r = f1 * f2 (* f3), T = (N ∓ r) / d
            int d_tried = 0;
            for (uint64_t d : pool_d) {
                uint64_t Q = 0;
                if (!safe_mul(d, T, vl, Q)) break; // pool_d is sorted!
                if (++d_tried > 32) break;
                int cd = (d <= 16) ? 0 : (cost.count(d) ? std::min(1, cost.at(d)) : 1);
                // r = 0: T = (f1 * f2) / d (only 2 ops!)
                eval_number(Q, d, 0, 0, 2, 2 + cd);
                // r > 0: Q = N ± r, T = Q / d (3 ops!)
                for (size_t ri = 0; ri < pool_r.size() && ri < 120; ++ri) {
                    uint64_t r = pool_r[ri];
                    int cr = cost.count(r) ? cost.at(r) : 2;
                    uint64_t n1 = 0, n2 = 0;
                    if (safe_sub(Q, r, vl, n1)) eval_number(n1, d, r, Q, 2, 3 + cd + cr);
                    if (safe_add(Q, r, vl, n2)) eval_number(n2, d, r, Q, 2, 3 + cd + cr);
                }
            }

            // Template D2 (Inner Div): M = T ± r, N = d * M <= vl, M = N / d, T = M ∓ r
            for (size_t ri = 0; ri < pool_r.size() && ri < 90; ++ri) {
                uint64_t r = pool_r[ri];
                int cr = cost.count(r) ? cost.at(r) : 2;
                uint64_t ms[2];
                int nm = 0;
                if (safe_sub(T, r, vl, ms[nm])) ++nm;
                if (safe_add(T, r, vl, ms[nm])) ++nm;
                for (int mi = 0; mi < nm; ++mi) {
                    uint64_t M = ms[mi];
                    int dt = 0;
                    for (uint64_t d : pool_d) {
                        uint64_t N = 0;
                        if (!safe_mul(d, M, vl, N)) break;
                        if (++dt > 20) break;
                        int cd = (d <= 16) ? 0 : (cost.count(d) ? std::min(1, cost.at(d)) : 1);
                        eval_number(N, d, r, M, 3, 3 + cd + cr);
                    }
                }
            }

            // Template D2-Diff: M = |T - T_j|, N = d * M <= vl (HUGE d range because M << vl!)
            for (int tj = 0; tj < K; ++tj) {
                if (tj == ti) continue;
                uint64_t Tj = pz.targets[static_cast<size_t>(tj)];
                uint64_t M = (T > Tj) ? (T - Tj) : (Tj - T);
                if (M < 2 || M > vl) continue;
                int dt = 0;
                for (uint64_t d : pool_d) {
                    uint64_t N = 0;
                    if (!safe_mul(d, M, vl, N)) break;
                    if (++dt > 30) break;
                    int cd = (d <= 16) ? 0 : (cost.count(d) ? std::min(1, cost.at(d)) : 1);
                    eval_number(N, d, Tj, M, 4, 3 + cd);
                }
            }
        }

        // Keep best candidates per target (prioritizing lowest est_cost, with diversity between div & nodiv)
        std::sort(cands.begin(), cands.end(), [](const FactorCandidate& a, const FactorCandidate& b) {
            if (a.est_cost != b.est_cost) return a.est_cost < b.est_cost;
            if (a.uses_div != b.uses_div) return a.uses_div > b.uses_div;
            return a.nodes.size() < b.nodes.size();
        });
        if (cands.size() > 300) {
            std::vector<FactorCandidate> kept;
            kept.reserve(300);
            int n_div = 0, n_nodiv = 0;
            for (auto& c : cands) {
                if (c.uses_div && n_div < 150) { kept.push_back(std::move(c)); ++n_div; }
                else if (!c.uses_div && n_nodiv < 150) { kept.push_back(std::move(c)); ++n_nodiv; }
                if (kept.size() >= 300) break;
            }
            cands = std::move(kept);
        }
    }

    // Aggregate stats & global shared-factor frequency across targets!
    std::unordered_map<uint64_t, uint32_t, SplitMix64Hash> val_tmask;
    for (int ti = 0; ti < K; ++ti) {
        stats.hits_d1_2f += per_t_stats[static_cast<size_t>(ti)].hits_d1_2f;
        stats.hits_d1_3f += per_t_stats[static_cast<size_t>(ti)].hits_d1_3f;
        stats.hits_div_outer += per_t_stats[static_cast<size_t>(ti)].hits_div_outer;
        stats.hits_div_inner += per_t_stats[static_cast<size_t>(ti)].hits_div_inner;
        stats.hits_div_diff += per_t_stats[static_cast<size_t>(ti)].hits_div_diff;
        stats.hits_div_inter_factor += per_t_stats[static_cast<size_t>(ti)].hits_div_inter_factor;
        bool has_nodiv = false, has_div = false;
        uint32_t bit = (ti < 32) ? (1U << ti) : 0U;
        for (const auto& fc : per_t[static_cast<size_t>(ti)]) {
            if (fc.uses_div) has_div = true; else has_nodiv = true;
            for (uint64_t v : fc.nodes) val_tmask[v] |= bit;
        }
        if (has_nodiv) stats.targets_covered_nodiv++;
        if (has_nodiv || has_div) stats.targets_covered_div++;
    }
    for (const auto& kv : val_tmask) {
        if (std::popcount(kv.second) >= 2 && !base_zero_set.count(kv.first)) {
            stats.shared_factors_ge2++;
        }
    }

    // Assemble output candidate value set for HiGHS MILP!
    U64Set selected;
    for (uint64_t v : pz.sv) selected.insert(v);
    for (uint64_t v : pz.targets) selected.insert(v);
    if (is_warm) {
        for (uint64_t v : warm_vals) selected.insert(v);
    } else {
        for (uint64_t v : L0.d1) selected.insert(v);
    }

    auto add_anc = [&](uint64_t v) {
        // Walk parent map back to base_zero_set (depth bounded to 6)
        std::vector<uint64_t> stk{v};
        int guard = 0;
        while (!stk.empty() && ++guard < 32) {
            uint64_t cur = stk.back();
            stk.pop_back();
            if (!selected.insert(cur).second) continue;
            if (base_zero_set.count(cur)) continue;
            auto it = parent.find(cur);
            if (it != parent.end()) {
                stk.push_back(it->second.first);
                stk.push_back(it->second.second);
            }
        }
    };

    // Re-rank each target's candidates favoring shared factors across targets!
    for (int ti = 0; ti < K; ++ti) {
        auto& cands = per_t[static_cast<size_t>(ti)];
        std::sort(cands.begin(), cands.end(), [&](const FactorCandidate& a, const FactorCandidate& b) {
            auto score_fc = [&](const FactorCandidate& fc) {
                int shared = 0;
                for (uint64_t v : fc.nodes) {
                    if (base_zero_set.count(v)) continue;
                    auto it = val_tmask.find(v);
                    if (it != val_tmask.end() && std::popcount(it->second) >= 2) shared += std::popcount(it->second);
                }
                return fc.est_cost * 10 - shared * 3;
            };
            int sa = score_fc(a), sb = score_fc(b);
            if (sa != sb) return sa < sb;
            return a.est_cost < b.est_cost;
        });

        // Take top candidates per target (ensuring both div and nodiv representation)
        int per_target_budget = std::max(8, (max_out_nodes - static_cast<int>(selected.size())) / std::max(1, K - ti));
        int before = static_cast<int>(selected.size());
        int taken_div = 0, taken_nodiv = 0;
        for (const auto& fc : cands) {
            if (static_cast<int>(selected.size()) - before >= per_target_budget) break;
            if (static_cast<int>(selected.size()) >= max_out_nodes) break;
            if (fc.uses_div && taken_div >= 12) continue;
            if (!fc.uses_div && taken_nodiv >= 12) continue;
            for (uint64_t v : fc.nodes) add_anc(v);
            if (fc.uses_div) ++taken_div; else ++taken_nodiv;
        }
    }

    // Fallback: if any target in cold mode has ZERO factor-split candidates (e.g. a 30b prime near no r),
    // add a simple greedy binary/base-reduction chain so the MILP hypergraph is ALWAYS feasible!
    for (int ti = 0; ti < K; ++ti) {
        if (!per_t[static_cast<size_t>(ti)].empty() || is_warm) continue;
        // Build a simple greedy chain from the largest pool value <= T
        uint64_t T = pz.targets[static_cast<size_t>(ti)];
        // Ensure 1 and 2 exist
        uint64_t s0 = pz.sv[0];
        uint64_t one = 1;
        selected.insert(one);
        uint64_t cur = 1;
        // Binary double-and-add fallback (<= 2*bits ops, guarantees feasibility)
        int hb = static_cast<int>(std::bit_width(T)) - 1;
        for (int b = hb - 1; b >= 0; --b) {
            uint64_t nxt = cur + cur;
            if (nxt <= vl) { selected.insert(nxt); cur = nxt; }
            if ((T >> b) & 1ULL) {
                uint64_t nxt2 = cur + one;
                if (nxt2 <= vl) { selected.insert(nxt2); cur = nxt2; }
            }
        }
        (void)s0;
    }

    stats.elapsed_sec = elapsed_sec(t0);
    std::vector<uint64_t> out(selected.begin(), selected.end());
    std::sort(out.begin(), out.end());
    return out;
}

} // namespace lab_alg
