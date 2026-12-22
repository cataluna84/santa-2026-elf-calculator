#pragma once

// Stage 1: Multi-Scale Upper-Band (B/3 + B/2 + Stage 1B 2B/3 & B-Scale Midpoint) Cold Initializer (`cold_init.hpp`).
// Zero knowledge of warm head! Builds diverse, compact, <=48-register cold starting DAGs for 30b-40b puzzles:
//   Seed 1: Compact B/3+B/2 Trunk -> Stage 1B Asymmetric 2B/3 Hubs + Pairwise/Triple B-Scale Midpoint Products
//   Seed 2: Three-Tier Scale-Guided Chokudai Beam (B/3 -> B/2 -> 2B/3 & B-Midpoint trunk -> whole-set completion)
//   Seed 3: Value-Sorted Target-Reuse & Midpoint Stepping-Stone Web Initializer

#include "common.hpp"
#include "repair_engine.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <unordered_set>
#include <utility>
#include <vector>

namespace tsa3 {

struct ColdBasin {
    SsaDag dag;
    int ops = 1000000;
    int peak_live = 0;
    std::string source;  // "seed1_stage1b", "seed2_beam", "seed3_web"
    std::string json;
};

struct ColdInitSummary {
    std::vector<ColdBasin> basins;  // sorted by ops, diverse!
    int seed1_best_ops = -1;
    int seed2_best_ops = -1;
    int seed3_best_ops = -1;
    double elapsed_s = 0.0;
};

namespace detail_cold {

inline double intermediate_jaccard(const PuzzleCtx& ctx, const SsaDag& a, const SsaDag& b) {
    std::unordered_set<uint64_t> sa, sb;
    for (const auto& nd : a.nodes) {
        if (!nd.is_start && !nd.is_target) sa.insert(nd.val);
    }
    for (const auto& nd : b.nodes) {
        if (!nd.is_start && !nd.is_target) sb.insert(nd.val);
    }
    (void)ctx;
    if (sa.empty() && sb.empty()) return 1.0;
    size_t inter = 0;
    for (uint64_t v : sa) if (sb.count(v)) ++inter;
    size_t uni = sa.size() + sb.size() - inter;
    return uni > 0 ? (static_cast<double>(inter) / static_cast<double>(uni)) : 0.0;
}

inline SsaDag make_start_dag(const PuzzleCtx& ctx) {
    SsaDag dag;
    for (uint64_t sv : ctx.start_sorted) {
        dag.nodes.push_back(DagNode{sv, -1, -1, Op::Add, true, ctx.target_to_idx.count(sv) > 0});
    }
    return dag;
}

// Compute whole-set multi-scale (B/3 + B/2 + 2B/3 + B-midpoint) energy of a trunk value set `vals_sorted`.
// Lower is better! Rewards upper-scale 2B/3 asymmetric hubs and B-scale midpoint products directly.
inline double trunk_bilinear_energy(const PuzzleCtx& ctx,
                                    const std::vector<uint64_t>& vals_sorted,
                                    const std::vector<uint64_t>& sample_targets) {
    if (vals_sorted.empty()) return 1e9;
    double total = 0.0;
    int n_b3 = 0, n_b2 = 0, n_b23 = 0, n_bhi = 0;
    for (uint64_t v : vals_sorted) {
        if (ctx.in_b3_band(v)) ++n_b3;
        if (ctx.in_b2_band(v)) ++n_b2;
        if (ctx.in_b23_band(v)) ++n_b23;
        if (ctx.in_bhi_band(v)) ++n_bhi;
    }

    for (uint64_t T : sample_targets) {
        if (in_sorted(vals_sorted, T)) continue;
        // Direct B-scale midpoint proximity (very cheap when a midpoint product sits near T!)
        double best_t = 0.80 * log2_p1(nearest_diff_sorted(vals_sorted, T));
        // Scan multipliers across ALL scales including 2B/3 asymmetric hubs!
        for (uint64_t m : vals_sorted) {
            if (m < 4 || m >= T) continue;
            uint64_t q = (T + (m >> 1)) / m;
            if (q == 0) q = 1;
            u128 qm = static_cast<u128>(q) * m;
            uint64_t r = abs_diff(static_cast<uint64_t>(qm), T);
            double dq = log2_p1(std::min(q, nearest_diff_sorted(vals_sorted, q)));
            double dr = log2_p1(std::min(r, nearest_diff_sorted(vals_sorted, r)));
            double e = 0.55 * dq + 0.45 * dr + (r > 0 ? 1.0 : 0.0);
            if (ctx.in_b23_band(m)) e -= 0.35;  // bonus for asymmetric 2B/3 factor chains!
            if (e < best_t) best_t = e;
        }
        // Check 2*T, 3*T exact-division alignment
        for (uint64_t d : {2ULL, 3ULL}) {
            if (static_cast<u128>(d) * T > ctx.vlim) break;
            uint64_t dT = d * T;
            for (uint64_t m : vals_sorted) {
                if (m < 16 || (!ctx.in_b2_band(m) && !ctx.in_b23_band(m))) continue;
                uint64_t q = (dT + (m >> 1)) / m;
                if (q == 0) continue;
                uint64_t r = abs_diff(q * m, dT);
                double dq = log2_p1(std::min(q, nearest_diff_sorted(vals_sorted, q)));
                double dr = log2_p1(std::min(r, nearest_diff_sorted(vals_sorted, r)));
                double e = 0.55 * dq + 0.45 * dr + 1.8;
                if (e < best_t) best_t = e;
            }
        }
        total += best_t;
    }

    // Balanced multi-scale bonus (caps low-bit B/3+B/2, strongly rewards 2B/3 and B-scale midpoints!)
    total -= 0.25 * std::min(n_b3, 4)
           + 0.45 * std::min(n_b2, 6)
           + 0.90 * std::min(n_b23, 6)
           + 1.05 * std::min(n_bhi, 6);
    return total;
}

// Score a single candidate value `v` to add to trunk `vals_sorted` toward target band [lo_bits, hi_bits].
// v3: LIFTED the bl > B/2 + 2 penalty! Explicitly rewards 2B/3 asymmetric hubs & B-scale midpoints!
inline double score_trunk_hub(uint64_t v,
                              const PuzzleCtx& ctx,
                              const std::vector<uint64_t>& vals_sorted,
                              const std::vector<uint64_t>& goals,
                              int lo_bits,
                              int hi_bits,
                              double diff_weight,
                              Rng& rng,
                              double jitter) {
    int bl = bit_len(v);
    double sc = 0.0;

    if (bl >= lo_bits && bl <= hi_bits) {
        sc += 6.0;
        double mid = 0.5 * static_cast<double>(lo_bits + hi_bits);
        sc -= 0.20 * std::abs(static_cast<double>(bl) - mid);
    } else if (bl < lo_bits) {
        sc += 1.2 * static_cast<double>(bl) - 0.5 * static_cast<double>(lo_bits);
    } else {
        // v3: No brutal bl > B/2+2 penalty! Mild taper only when far above current target band
        sc -= 0.25 * static_cast<double>(bl - hi_bits);
    }

    uint64_t nd = nearest_diff_sorted(vals_sorted, v);
    if (nd == 0) return -1e9;
    if (bl >= lo_bits && bl < ctx.bhi_lo && nd < (uint64_t{1} << std::max(1, lo_bits - 5))) {
        sc -= 1.0;
    }

    if (v >= 8) {
        int hits_q = 0;
        int hits_mid = 0;
        int n_g = std::min<int>(18, static_cast<int>(goals.size()));
        for (int i = 0; i < n_g; ++i) {
            uint64_t G = goals[static_cast<size_t>(i)];
            const int gb = bit_len(G);

            // (a) Direct B-scale midpoint proximity: |G - v| small!
            if (bl >= gb - 6) {
                uint64_t d = abs_diff(G, v);
                if (d == 0) {
                    sc += 10.0;
                    ++hits_mid;
                } else {
                    uint64_t d_near = std::min(d, nearest_diff_sorted(vals_sorted, d));
                    double ld = log2_p1(d_near);
                    if (ld < static_cast<double>(gb) * 0.72) {
                        sc += 0.42 * (static_cast<double>(gb) * 0.72 - ld);
                        ++hits_mid;
                    }
                }
            }

            // (b) Quotient alignment (covers B/3, B/2, and asymmetric 2B/3 * small m!)
            if (v >= G) continue;
            uint64_t q = (G + (v >> 1)) / v;
            if (q == 0) q = 1;
            u128 qv = static_cast<u128>(q) * v;
            uint64_t r = abs_diff(static_cast<uint64_t>(qv), G);
            uint64_t dq = std::min(q, nearest_diff_sorted(vals_sorted, q));
            uint64_t dr = std::min(r, nearest_diff_sorted(vals_sorted, r));

            double gain_g = 0.0;
            if (r == 0) gain_g += 5.5;
            else if (dr == 0) gain_g += 3.5;
            else gain_g += std::max(0.0, 0.22 * (static_cast<double>(bl) - log2_p1(dr)));

            if (dq == 0) gain_g += 4.8;
            else gain_g += std::max(0.0, 0.28 * (static_cast<double>(bit_len(q)) - log2_p1(dq)));

            if (ctx.in_b23_band(v) && dq <= (uint64_t{1} << std::max(2, ctx.b3_bits - 2))) {
                gain_g *= 1.30;  // reward 2B/3 hubs with cheap small multipliers!
            }
            if (gain_g > 1.2) {
                sc += gain_g;
                ++hits_q;
            }
        }
        if (hits_q >= 2) sc += 0.95 * static_cast<double>(hits_q - 1);
        if (hits_mid >= 2) sc += 2.80 * static_cast<double>(hits_mid - 1);

        if (diff_weight > 0.0 && !ctx.pair_diffs.empty()) {
            int n_d = std::min<int>(20, static_cast<int>(ctx.pair_diffs.size()));
            int d_hits = 0;
            for (int i = 0; i < n_d; ++i) {
                uint64_t D = ctx.pair_diffs[static_cast<size_t>(i)].diff;
                if (v >= D) continue;
                uint64_t q = (D + (v >> 1)) / v;
                if (q == 0) q = 1;
                uint64_t r = abs_diff(q * v, D);
                if (r == 0) {
                    sc += 2.5 * diff_weight;
                    ++d_hits;
                } else if (log2_p1(r) + 3.0 < log2_p1(v)) {
                    sc += 0.6 * diff_weight;
                    ++d_hits;
                }
            }
            if (d_hits >= 2) sc += 0.4 * diff_weight * static_cast<double>(d_hits - 1);
        }
    }

    if (jitter > 0.0) sc += (rng.next_double() - 0.5) * jitter;
    return sc;
}

inline void try_record_cold_basin(const PuzzleCtx& ctx,
                                  SsaDag cand,
                                  const std::string& src,
                                  std::vector<ColdBasin>& pool,
                                  int& src_best_ops,
                                  Rng& rng) {
    if (!cand.covers_all_targets(ctx.pz)) return;
    cand.prune_dead();
    compact_ssa_dag_cross_recipes(ctx.pz, cand);
    auto sp = schedule_and_verify_dag(ctx.pz, cand, false, rng.next_u64(), 0);
    if (!sp.valid) {
        sp = schedule_and_verify_dag(ctx.pz, cand, true, rng.next_u64(), 0);
    }
    if (!sp.valid) {
        sp = schedule_and_verify_dag(ctx.pz, cand, true, rng.next_u64(), 2);
    }
    if (!sp.valid) return;

    if (src_best_ops < 0 || sp.ops < src_best_ops) src_best_ops = sp.ops;

    for (auto& existing : pool) {
        if (intermediate_jaccard(ctx, cand, existing.dag) >= 0.72) {
            if (sp.ops < existing.ops) {
                existing.dag = std::move(cand);
                existing.ops = sp.ops;
                existing.peak_live = sp.peak_live;
                existing.source = src;
                existing.json = std::move(sp.json);
            }
            std::sort(pool.begin(), pool.end(),
                      [](const ColdBasin& a, const ColdBasin& b) { return a.ops < b.ops; });
            return;
        }
    }

    pool.push_back(ColdBasin{std::move(cand), sp.ops, sp.peak_live, src, std::move(sp.json)});
    std::sort(pool.begin(), pool.end(),
              [](const ColdBasin& a, const ColdBasin& b) { return a.ops < b.ops; });
    if (pool.size() > 6) pool.resize(6);
}

// Grow compact B/3 + B/2 seed trunk AND Stage 1B Upper-Scale (2B/3 asymmetric + B-scale midpoint) layer!
inline void grow_multiscale_trunk_v3(const PuzzleCtx& ctx,
                                     const std::vector<uint64_t>& goals,
                                     int n_small_climb,
                                     int n_b3,
                                     int n_b2,
                                     int n_b23,
                                     int n_mid,
                                     double diff_weight,
                                     double jitter,
                                     int cluster_offset,
                                     Rng& rng,
                                     SsaDag& out_trunk,
                                     std::vector<ChainStep>& out_steps) {
    out_trunk = make_start_dag(ctx);
    out_steps.clear();

    std::vector<uint64_t> live = ctx.start_sorted;
    D1Table empty_d1;
    OverlayD1 ov;
    ov.reset(&empty_d1, {}, ctx.vlim);
    for (uint64_t sv : live) ov.add_value(sv);

    auto add_step_raw = [&](uint64_t val, uint64_t a, uint64_t b, Op op) -> bool {
        if (ov.has_live(val)) return true;
        int id_a = out_trunk.find_val(a);
        int id_b = out_trunk.find_val(b);
        if (id_a < 0 || id_b < 0) return false;
        uint64_t chk = 0;
        if (!eval_op(op, a, b, ctx.vlim, chk) || chk != val) return false;
        out_trunk.nodes.push_back(DagNode{val, id_a, id_b, op, false, ctx.target_to_idx.count(val) > 0});
        out_steps.push_back(ChainStep{val, a, b, op});
        ov.add_value(val);
        auto it = std::lower_bound(live.begin(), live.end(), val);
        if (it == live.end() || *it != val) live.insert(it, val);
        return true;
    };

    auto add_step = [&](const D1Entry& e) {
        add_step_raw(e.val, e.a, e.b, e.op);
    };

    auto pick_and_add_from_band = [&](int lo_b, int hi_b, double dw) -> bool {
        if (ov.delta.empty()) return false;
        double best_sc = -1e18;
        int best_idx = -1;
        const int nd = static_cast<int>(ov.delta.size());
        const int step = std::max(1, nd / 512);
        const int off = rng.next_int(step);
        for (int i = off; i < nd; i += step) {
            const auto& e = ov.delta[static_cast<size_t>(i)];
            if (ov.has_live(e.val)) continue;
            double sc = score_trunk_hub(e.val, ctx, live, goals, lo_b, hi_b, dw, rng, jitter);
            if (sc > best_sc) {
                best_sc = sc;
                best_idx = i;
            }
        }
        if (best_idx < 0) return false;
        add_step(ov.delta[static_cast<size_t>(best_idx)]);
        return true;
    };

    // Phase 0: Compact climbing stones (capped so we don't bloat 10-14b!)
    if (static_cast<int>(live.size()) < 5 || rng.next_double() < 0.50) {
        if (!ov.has_live(1ULL) && !live.empty()) {
            add_step(D1Entry{1ULL, live[0], live[0], Op::Div});
        }
    }
    for (int k = 0; k < n_small_climb; ++k) {
        int cur_max_b = bit_len(live.back());
        int target_lo = std::min(ctx.b3_lo, std::max(4, cur_max_b + 1));
        int target_hi = std::min(ctx.b3_hi, target_lo + 4);
        if (!pick_and_add_from_band(target_lo, target_hi, diff_weight * 0.5)) break;
    }

    // Phase 1: Compact B/3 basis
    for (int k = 0; k < n_b3; ++k) {
        if (!pick_and_add_from_band(ctx.b3_lo, ctx.b3_hi, diff_weight)) break;
    }

    // Phase 2: Compact B/2 (sqrt(T)) basis
    for (int k = 0; k < n_b2; ++k) {
        if (!pick_and_add_from_band(ctx.b2_lo, ctx.b2_hi, diff_weight)) break;
    }

    // =========================================================================
    // Stage 1B-i: Explicit Asymmetric 2B/3 Hubs (19-24b on 30b; 25-30b on 40b)!
    // =========================================================================
    for (int k = 0; k < n_b23; ++k) {
        double best_sc = -1e18;
        D1Entry best_e{};
        bool has_e = false;

        // Probe exact quotient-aligned 2B/3 hubs h = round(T_i / m) for small m in live!
        for (uint64_t m : live) {
            int bm = bit_len(m);
            if (bm < std::max(2, ctx.b3_lo - 2) || bm > ctx.b3_hi + 3) continue;
            for (int ti = 0; ti < std::min(ctx.K, 20); ++ti) {
                uint64_t T = ctx.pz.targets[static_cast<size_t>(ti)];
                if (m >= T) continue;
                uint64_t h0 = (T + (m >> 1)) / m;
                for (int d = -1; d <= 1; ++d) {
                    if (d < 0 && h0 <= 2) continue;
                    uint64_t h = static_cast<uint64_t>(static_cast<int64_t>(h0) + d);
                    if (!ctx.in_b23_band(h)) continue;
                    D1Entry eh;
                    if (ov.find(h, eh)) {
                        double sc = score_trunk_hub(h, ctx, live, goals, ctx.b23_lo, ctx.b23_hi, diff_weight, rng, jitter) + 2.5;
                        if (sc > best_sc) { best_sc = sc; best_e = eh; has_e = true; }
                    }
                }
            }
        }

        // Also scan OverlayD1 entries landing directly in [b23_lo, b23_hi]
        const int nd = static_cast<int>(ov.delta.size());
        const int stride = std::max(1, nd / 512);
        const int off = rng.next_int(stride);
        for (int i = off; i < nd; i += stride) {
            const auto& e = ov.delta[static_cast<size_t>(i)];
            if (ov.has_live(e.val) || !ctx.in_b23_band(e.val)) continue;
            double sc = score_trunk_hub(e.val, ctx, live, goals, ctx.b23_lo, ctx.b23_hi, diff_weight, rng, jitter);
            if (sc > best_sc) { best_sc = sc; best_e = e; has_e = true; }
        }

        if (has_e) {
            add_step(best_e);
        } else {
            if (!pick_and_add_from_band(ctx.b23_lo, ctx.b23_hi, diff_weight)) break;
        }
    }

    // =========================================================================
    // Stage 1B-ii: Pairwise/Triple B-Scale Midpoint Products p = a * b ~= (T_lo + T_hi)/2!
    // =========================================================================
    if (n_mid > 0 && !ctx.adj_clusters.empty()) {
        std::vector<uint8_t> target_seeded(static_cast<size_t>(ctx.K), 0);
        int injected = 0;
        const int nc = static_cast<int>(ctx.adj_clusters.size());
        std::vector<MidpointCand> mcands;

        for (int step = 0; step < nc && injected < n_mid; ++step) {
            int ci = (cluster_offset + step) % nc;
            const auto& cl = ctx.adj_clusters[static_cast<size_t>(ci)];
            // Avoid double-seeding the exact same cluster pair
            bool all_used = true;
            for (int j = 0; j < cl.len; ++j) {
                if (!target_seeded[static_cast<size_t>(cl.idx[j])]) all_used = false;
            }
            if (all_used) continue;

            std::vector<uint64_t> cts;
            cts.reserve(static_cast<size_t>(cl.len));
            for (int j = 0; j < cl.len; ++j) cts.push_back(ctx.pz.targets[static_cast<size_t>(cl.idx[j])]);

            find_midpoint_products_for_cluster(cts, ov, live, mcands, 3);
            if (mcands.empty()) continue;

            int pick = (jitter > 0.4 && mcands.size() > 1) ? rng.next_int(std::min<int>(2, static_cast<int>(mcands.size()))) : 0;
            const auto& mc = mcands[static_cast<size_t>(pick)];
            bool ok = true;
            for (int s = 0; s < mc.setup_ops; ++s) {
                if (!add_step_raw(mc.setup[s].val, mc.setup[s].a, mc.setup[s].b, mc.setup[s].op)) {
                    ok = false;
                    break;
                }
            }
            if (ok) {
                for (int j = 0; j < cl.len; ++j) target_seeded[static_cast<size_t>(cl.idx[j])] = 1;
                ++injected;
            }
        }
    }
}

// Seed 1: Compact B/3+B/2 -> Stage 1B (2B/3 + B-Scale Midpoint Products) Initializer!
inline void run_seed1_stage1b_lattice(const PuzzleCtx& ctx,
                                      double time_budget_sec,
                                      RepairScratch& sc,
                                      Rng& rng,
                                      std::vector<ColdBasin>& pool,
                                      int& seed1_best_ops) {
    const auto t0 = Clock::now();
    std::vector<uint64_t> goals = ctx.pz.targets;
    const bool is_40b = (ctx.max_bits >= 35);
    const bool small_k = (ctx.K <= 13);

    struct LatCfg {
        int n_climb;
        int n_b3;
        int n_b2;
        int n_b23;
        int n_mid;
        double diff_w;
        double jit;
    };
    std::vector<LatCfg> cfgs;
    if (!is_40b) {
        if (small_k) {
            // 30b K=8..11: compact low/mid (~5-7) + 2-4 2B/3 hubs + 2-3 B-scale midpoints!
            cfgs = {
                {1, 2, 3, 2, 2, 0.8, 0.0},
                {1, 2, 4, 3, 2, 1.0, 0.4},
                {1, 3, 3, 3, 3, 0.6, 0.6},
                {2, 2, 3, 4, 2, 1.2, 0.7},
                {1, 1, 4, 2, 3, 0.5, 0.9},
                {1, 2, 2, 3, 3, 1.4, 1.0},
                {2, 2, 4, 2, 2, 0.9, 1.2},
                {1, 3, 4, 2, 1, 1.0, 1.3},
                {1, 2, 3, 4, 3, 0.7, 1.5},
                {2, 1, 4, 3, 2, 1.1, 1.6},
            };
        } else {
            // 30b K=14..18: compact low/mid (~7-10) + 3-5 2B/3 hubs + 3-5 B-scale midpoints!
            cfgs = {
                {1, 3, 5, 3, 3, 0.8, 0.0},
                {2, 3, 5, 4, 4, 1.0, 0.4},
                {1, 2, 6, 4, 4, 0.6, 0.6},
                {2, 4, 4, 5, 3, 1.2, 0.8},
                {1, 3, 4, 3, 5, 0.5, 0.9},
                {2, 2, 5, 5, 4, 1.4, 1.0},
                {1, 3, 6, 3, 3, 0.9, 1.2},
                {2, 3, 4, 4, 5, 1.0, 1.3},
                {1, 4, 5, 4, 3, 0.7, 1.5},
                {2, 2, 6, 3, 4, 1.1, 1.6},
            };
        }
    } else {
        if (small_k) {
            // 40b K=10..13: compact low/mid (~7-10) + 3-5 2B/3 hubs + 2-4 B-scale midpoints!
            cfgs = {
                {2, 3, 4, 3, 3, 0.8, 0.0},
                {2, 3, 5, 4, 3, 1.0, 0.4},
                {3, 2, 4, 4, 4, 0.6, 0.6},
                {2, 4, 4, 3, 4, 1.2, 0.8},
                {2, 2, 5, 5, 3, 0.5, 0.9},
                {3, 3, 4, 4, 3, 1.4, 1.0},
                {2, 3, 6, 3, 2, 0.9, 1.2},
                {3, 2, 5, 5, 4, 1.0, 1.3},
                {2, 3, 4, 5, 3, 0.7, 1.5},
                {2, 4, 5, 3, 3, 1.1, 1.6},
            };
        } else {
            // 40b K=29..32: compact low/mid (~9-13) + 5-8 2B/3 hubs + 5-8 B-scale midpoints!
            cfgs = {
                {3, 3, 6, 5, 6, 0.8, 0.0},
                {3, 4, 6, 6, 7, 1.0, 0.4},
                {2, 3, 7, 6, 6, 0.6, 0.6},
                {3, 4, 5, 7, 6, 1.2, 0.8},
                {2, 4, 6, 5, 8, 0.5, 0.9},
                {3, 3, 7, 7, 5, 1.4, 1.0},
                {3, 4, 6, 5, 7, 0.9, 1.2},
                {2, 3, 6, 8, 6, 1.0, 1.3},
                {3, 5, 5, 6, 6, 0.7, 1.5},
                {2, 4, 7, 6, 5, 1.1, 1.6},
            };
        }
    }

    int trials = 0;
    while (elapsed_sec(t0) < time_budget_sec && trials < 24) {
        const auto& c = cfgs[static_cast<size_t>(trials) % cfgs.size()];
        double extra_jit = (trials >= static_cast<int>(cfgs.size())) ? 1.3 : 0.0;
        int c_off = trials * 2;
        ++trials;

        SsaDag trunk;
        std::vector<ChainStep> trunk_steps;
        grow_multiscale_trunk_v3(ctx, goals, c.n_climb, c.n_b3, c.n_b2, c.n_b23, c.n_mid,
                                 c.diff_w, c.jit + extra_jit, c_off, rng, trunk, trunk_steps);

        std::vector<uint64_t> base_live = trunk.all_values();
        std::sort(base_live.begin(), base_live.end());
        base_live.erase(std::unique(base_live.begin(), base_live.end()), base_live.end());

        GenU64Map lmap(base_live.size() * 4 + 32);
        for (size_t i = 0; i < base_live.size(); ++i) lmap.insert_if_absent(base_live[i], static_cast<int32_t>(i));
        sc.base_d1.build(base_live, ctx.vlim, &lmap);

        uint64_t rem = 0;
        for (int ti = 0; ti < ctx.K && ti < 64; ++ti) {
            if (!in_sorted(base_live, ctx.pz.targets[ti])) rem |= (uint64_t{1} << ti);
        }

        int max_cap = std::max(320, ctx.K * 14);
        if (seed1_best_ops > 0) max_cap = std::min(max_cap, seed1_best_ops - trunk.num_ops() + 24);

        std::vector<ChainStep> rep_steps;
        if (multi_trial_repair(ctx, sc.base_d1, base_live, rem, std::max(ctx.K * 4, max_cap), 3, sc, rng, rep_steps)) {
            SsaDag full;
            if (append_steps_to_dag(ctx.pz, trunk, rep_steps, full)) {
                try_record_cold_basin(ctx, std::move(full), "seed1_stage1b", pool, seed1_best_ops, rng);
            }
        }
    }
}

// Seed 2: Three-Tier Scale-Guided Chokudai Beam (B/3 -> B/2 -> 2B/3 + B-Scale Midpoints)!
inline void run_seed2_twostage_beam(const PuzzleCtx& ctx,
                                    double time_budget_sec,
                                    RepairScratch& sc,
                                    Rng& rng,
                                    std::vector<ColdBasin>& pool,
                                    int& seed2_best_ops) {
    const auto t0 = Clock::now();
    const double phase_a_budget = time_budget_sec * 0.50;
    const int trunk_depth = (ctx.max_bits >= 35) ? ((ctx.K <= 13) ? 12 : 18) : ((ctx.K <= 13) ? 9 : 13);
    const int beam_w = 32;

    std::vector<uint64_t> sample_t = ctx.pz.targets;
    if (sample_t.size() > 16) {
        std::sort(sample_t.begin(), sample_t.end());
        std::vector<uint64_t> sub;
        for (int i = 0; i < 16; ++i) {
            sub.push_back(sample_t[(static_cast<size_t>(i) * (sample_t.size() - 1)) / 15]);
        }
        sample_t = std::move(sub);
    }

    struct TrunkState {
        double e = 1e18;
        std::vector<uint64_t> live_sorted;
        std::vector<ChainStep> steps;
        uint64_t zhash = 0;
    };

    auto hash_v = [](const std::vector<uint64_t>& vs) -> uint64_t {
        uint64_t h = 0x517cc1b727220a95ULL;
        for (uint64_t v : vs) h ^= splitmix64(v);
        return h;
    };

    std::vector<std::vector<TrunkState>> layers(static_cast<size_t>(trunk_depth + 1));
    TrunkState root;
    root.live_sorted = ctx.start_sorted;
    root.e = trunk_bilinear_energy(ctx, root.live_sorted, sample_t);
    root.zhash = hash_v(root.live_sorted);
    layers[0].push_back(std::move(root));

    std::unordered_set<uint64_t> seen;
    seen.reserve(4096);
    seen.insert(layers[0][0].zhash);

    for (int sweep = 0; sweep < 18 && elapsed_sec(t0) < phase_a_budget; ++sweep) {
        bool any = false;
        for (int d = 0; d < trunk_depth && elapsed_sec(t0) < phase_a_budget; ++d) {
            auto& layer = layers[static_cast<size_t>(d)];
            if (layer.empty()) continue;
            any = true;
            std::sort(layer.begin(), layer.end(),
                      [](const TrunkState& a, const TrunkState& b) { return a.e < b.e; });
            if (static_cast<int>(layer.size()) > beam_w) layer.resize(static_cast<size_t>(beam_w));

            int pops = std::min<int>(2, static_cast<int>(layer.size()));
            std::vector<TrunkState> popped;
            popped.reserve(static_cast<size_t>(pops));
            for (int p = 0; p < pops; ++p) popped.push_back(std::move(layer[static_cast<size_t>(p)]));
            layer.erase(layer.begin(), layer.begin() + pops);

            // Three-tier depth schedule: B/3 -> B/2 -> 2B/3 + B-scale midpoints!
            int lo_b = ctx.b3_lo;
            int hi_b = ctx.b3_hi;
            if (d >= (trunk_depth * 2) / 3) {
                lo_b = ctx.b23_lo;
                hi_b = ctx.bhi_hi;
            } else if (d >= trunk_depth / 4) {
                lo_b = ctx.b2_lo;
                hi_b = ctx.b23_hi;
            }

            for (const auto& st : popped) {
                GenU64Map lmap(st.live_sorted.size() * 4 + 32);
                for (size_t i = 0; i < st.live_sorted.size(); ++i) {
                    lmap.insert_if_absent(st.live_sorted[i], static_cast<int32_t>(i));
                }
                sc.base_d1.build(st.live_sorted, ctx.vlim, &lmap);
                if (sc.base_d1.entries.empty()) continue;

                struct ScoredE { double s; int idx; };
                std::vector<ScoredE> cands;
                const int ne = static_cast<int>(sc.base_d1.entries.size());
                const int stride = std::max(1, ne / 384);
                const int off = rng.next_int(stride);
                cands.reserve(400);
                for (int i = off; i < ne; i += stride) {
                    const auto& e = sc.base_d1.entries[static_cast<size_t>(i)];
                    double s = score_trunk_hub(e.val, ctx, st.live_sorted, sample_t, lo_b, hi_b, 1.0, rng, 0.35);
                    cands.push_back({s, i});
                }
                int take = std::min<int>(5, static_cast<int>(cands.size()));
                std::partial_sort(cands.begin(), cands.begin() + take, cands.end(),
                                  [](const ScoredE& a, const ScoredE& b) { return a.s > b.s; });

                for (int c = 0; c < take; ++c) {
                    const auto& e = sc.base_d1.entries[static_cast<size_t>(cands[static_cast<size_t>(c)].idx)];
                    TrunkState ns;
                    ns.live_sorted = st.live_sorted;
                    auto it = std::lower_bound(ns.live_sorted.begin(), ns.live_sorted.end(), e.val);
                    if (it != ns.live_sorted.end() && *it == e.val) continue;
                    ns.live_sorted.insert(it, e.val);
                    ns.zhash = hash_v(ns.live_sorted);
                    if (!seen.insert(ns.zhash).second) continue;
                    ns.steps = st.steps;
                    ns.steps.push_back(ChainStep{e.val, e.a, e.b, e.op});
                    ns.e = trunk_bilinear_energy(ctx, ns.live_sorted, sample_t);
                    layers[static_cast<size_t>(d + 1)].push_back(std::move(ns));
                }
            }
        }
        if (!any) break;
    }

    std::vector<TrunkState> finalists;
    for (int d = (trunk_depth * 2) / 3; d <= trunk_depth; ++d) {
        for (auto& st : layers[static_cast<size_t>(d)]) finalists.push_back(std::move(st));
    }
    if (finalists.empty()) {
        for (int d = trunk_depth / 2; d <= trunk_depth; ++d) {
            for (auto& st : layers[static_cast<size_t>(d)]) finalists.push_back(std::move(st));
        }
    }
    std::sort(finalists.begin(), finalists.end(),
              [](const TrunkState& a, const TrunkState& b) { return a.e < b.e; });

    int completed = 0;
    for (const auto& tr : finalists) {
        if (elapsed_sec(t0) >= time_budget_sec || completed >= 10) break;
        ++completed;

        SsaDag trunk_dag = make_start_dag(ctx);
        {
            std::unordered_map<uint64_t, int> v2id;
            for (int i = 0; i < static_cast<int>(trunk_dag.nodes.size()); ++i) v2id[trunk_dag.nodes[i].val] = i;
            bool ok = true;
            for (const auto& s : tr.steps) {
                if (v2id.count(s.val)) continue;
                auto ita = v2id.find(s.a), itb = v2id.find(s.b);
                if (ita == v2id.end() || itb == v2id.end()) { ok = false; break; }
                int id = static_cast<int>(trunk_dag.nodes.size());
                v2id[s.val] = id;
                trunk_dag.nodes.push_back(DagNode{s.val, ita->second, itb->second, s.op, false,
                                                  ctx.target_to_idx.count(s.val) > 0});
            }
            if (!ok) continue;
        }

        GenU64Map lmap(tr.live_sorted.size() * 4 + 32);
        for (size_t i = 0; i < tr.live_sorted.size(); ++i) lmap.insert_if_absent(tr.live_sorted[i], static_cast<int32_t>(i));
        sc.base_d1.build(tr.live_sorted, ctx.vlim, &lmap);

        uint64_t rem = 0;
        for (int ti = 0; ti < ctx.K && ti < 64; ++ti) {
            if (!in_sorted(tr.live_sorted, ctx.pz.targets[ti])) rem |= (uint64_t{1} << ti);
        }

        int max_cap = std::max(320, ctx.K * 14);
        if (seed2_best_ops > 0) max_cap = std::min(max_cap, seed2_best_ops - trunk_dag.num_ops() + 20);

        std::vector<ChainStep> rep_steps;
        if (multi_trial_repair(ctx, sc.base_d1, tr.live_sorted, rem, std::max(ctx.K * 4, max_cap), 4, sc, rng, rep_steps)) {
            SsaDag full;
            if (append_steps_to_dag(ctx.pz, trunk_dag, rep_steps, full)) {
                try_record_cold_basin(ctx, std::move(full), "seed2_beam", pool, seed2_best_ops, rng);
            }
        }
    }
}

// Seed 3: Value-Sorted Target-Reuse & Midpoint Stepping-Stone Web Initializer!
// Walks targets in sorted value order so consecutive targets (T_i, T_{i+1}) share midpoint products
// p = a*b ~= (T_i + T_{i+1})/2 and direct additive target-reuse T_{i+1} = T_i + delta!
inline void run_seed3_midpoint_web(const PuzzleCtx& ctx,
                                   double time_budget_sec,
                                   RepairScratch& sc,
                                   Rng& rng,
                                   std::vector<ColdBasin>& pool,
                                   int& seed3_best_ops) {
    const auto t0 = Clock::now();
    const int K = ctx.K;
    if (K <= 1) return;

    const bool is_40b = (ctx.max_bits >= 35);
    std::vector<uint64_t> adj_diffs;
    adj_diffs.reserve(static_cast<size_t>(K));
    for (int p = 0; p + 1 < K; ++p) {
        uint64_t d = ctx.pz.targets[ctx.sorted_target_order[static_cast<size_t>(p + 1)]]
                   - ctx.pz.targets[ctx.sorted_target_order[static_cast<size_t>(p)]];
        if (d > 0) adj_diffs.push_back(d);
    }

    for (int trial = 0; trial < 10 && elapsed_sec(t0) < time_budget_sec; ++trial) {
        int n_climb = is_40b ? (2 + (trial % 2)) : (1 + (trial % 2));
        int n_b3 = is_40b ? (2 + (trial % 3)) : (1 + (trial % 3));
        int n_b2 = is_40b ? (4 + (trial % 4)) : (3 + (trial % 3));
        int n_b23 = is_40b ? (3 + (trial % 4)) : (2 + (trial % 3));
        SsaDag trunk;
        std::vector<ChainStep> trunk_steps;
        grow_multiscale_trunk_v3(ctx, adj_diffs, n_climb, n_b3, n_b2, n_b23, 0,
                                 1.8, 0.30 * trial, trial * 3, rng, trunk, trunk_steps);

        std::vector<uint64_t> base_live = trunk.all_values();
        std::sort(base_live.begin(), base_live.end());
        base_live.erase(std::unique(base_live.begin(), base_live.end()), base_live.end());

        GenU64Map lmap(base_live.size() * 4 + 32);
        for (size_t i = 0; i < base_live.size(); ++i) lmap.insert_if_absent(base_live[i], static_cast<int32_t>(i));
        sc.base_d1.build(base_live, ctx.vlim, &lmap);

        sc.ov.reset(&sc.base_d1, base_live, ctx.vlim);
        std::vector<ChainStep> steps;
        const int max_total = std::max(320, K * 14);
        bool ok = true;

        auto apply_st = [&](const ChainStep& st) -> bool {
            if (sc.ov.has_live(st.val)) return true;
            if (static_cast<int>(steps.size()) >= max_total) return false;
            if (!sc.ov.has_live(st.a) || !sc.ov.has_live(st.b)) return false;
            uint64_t chk = 0;
            if (!eval_op(st.op, st.a, st.b, sc.ov.vlim, chk) || chk != st.val) return false;
            steps.push_back(st);
            sc.ov.add_value(st.val);
            return true;
        };

        // Alternate ascending vs descending sorted value order across trials
        std::vector<int> ord = ctx.sorted_target_order;
        if ((trial & 1) == 1) std::reverse(ord.begin(), ord.end());

        std::vector<MidpointCand> mcands;
        for (int pos = 0; pos < K && ok; ) {
            int ti = ord[static_cast<size_t>(pos)];
            uint64_t T = ctx.pz.targets[ti];
            if (sc.ov.has_live(T)) { ++pos; continue; }

            // When a close next target T2 exists and neither is live, try a shared midpoint product p = a*b!
            if (pos + 1 < K) {
                int ti2 = ord[static_cast<size_t>(pos + 1)];
                uint64_t T2 = ctx.pz.targets[ti2];
                if (!sc.ov.has_live(T2)) {
                    sc.live_sorted = sc.ov.live;
                    std::sort(sc.live_sorted.begin(), sc.live_sorted.end());
                    find_midpoint_products_for_cluster({T, T2}, sc.ov, sc.live_sorted, mcands, 2);
                    if (!mcands.empty() && mcands[0].score <= 7.5 && mcands[0].setup_ops <= 2) {
                        bool mok = true;
                        for (int s = 0; s < mcands[0].setup_ops; ++s) {
                            if (!apply_st(mcands[0].setup[s])) { mok = false; break; }
                        }
                        if (mok) {
                            TargetRecipe r1, r2;
                            if (!sc.ov.has_live(T) && find_deep_recipe(ti, T, ctx, sc.ov, 5, sc, r1)) {
                                for (int k = 0; k < r1.len; ++k) if (!apply_st(r1.steps[k])) { ok = false; break; }
                            }
                            if (ok && !sc.ov.has_live(T2) && find_deep_recipe(ti2, T2, ctx, sc.ov, 5, sc, r2)) {
                                for (int k = 0; k < r2.len; ++k) if (!apply_st(r2.steps[k])) { ok = false; break; }
                            }
                            if (ok && sc.ov.has_live(T) && sc.ov.has_live(T2)) {
                                pos += 2;
                                continue;
                            }
                        }
                    }
                }
            }

            if (sc.ov.has_live(T)) { ++pos; continue; }
            TargetRecipe rec;
            if (find_deep_recipe(ti, T, ctx, sc.ov, 6, sc, rec)) {
                for (int k = 0; k < rec.len; ++k) {
                    if (!apply_st(rec.steps[k])) { ok = false; break; }
                }
            } else {
                if (!build_goal_recursive(T, ctx, sc.ov, sc, steps, max_total, 32)) {
                    ok = false;
                }
            }
            ++pos;
        }

        if (ok) {
            SsaDag full;
            if (append_steps_to_dag(ctx.pz, trunk, steps, full)) {
                try_record_cold_basin(ctx, std::move(full), "seed3_web", pool, seed3_best_ops, rng);
            }
        }
    }
}

}  // namespace detail_cold

inline ColdInitSummary run_stage1_cold_init(const PuzzleCtx& ctx,
                                            double time_budget_sec,
                                            RepairScratch& sc,
                                            Rng& rng) {
    using namespace detail_cold;
    const auto t0 = Clock::now();
    ColdInitSummary out;

    // 45% Seed 1 (Stage 1B 2B/3 + B-Midpoint), 30% Seed 2 (3-Tier Beam), 25% Seed 3 (Sorted Midpoint Web)
    run_seed1_stage1b_lattice(ctx, time_budget_sec * 0.45, sc, rng, out.basins, out.seed1_best_ops);
    run_seed2_twostage_beam(ctx, time_budget_sec * 0.30, sc, rng, out.basins, out.seed2_best_ops);
    run_seed3_midpoint_web(ctx, time_budget_sec * 0.25, sc, rng, out.basins, out.seed3_best_ops);

    if (out.basins.empty()) {
        SsaDag base = make_start_dag(ctx);
        std::vector<uint64_t> bl = ctx.start_sorted;
        GenU64Map lmap(bl.size() * 4 + 32);
        for (size_t i = 0; i < bl.size(); ++i) lmap.insert_if_absent(bl[i], static_cast<int32_t>(i));
        sc.base_d1.build(bl, ctx.vlim, &lmap);
        std::vector<ChainStep> steps;
        if (fast_repair_targets(ctx, sc.base_d1, bl, ctx.initial_tmask, std::max(400, ctx.K * 24), sc, rng, steps)) {
            SsaDag full;
            if (append_steps_to_dag(ctx.pz, base, steps, full)) {
                int dummy = -1;
                try_record_cold_basin(ctx, std::move(full), "fallback", out.basins, dummy, rng);
            }
        }
    }

    out.elapsed_s = elapsed_sec(t0);
    return out;
}

}  // namespace tsa3
