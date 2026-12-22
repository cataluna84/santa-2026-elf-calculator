#pragma once

// Stage 1: Multi-Scale Mega-Hub & B/3 + B/2 Cold Initializer (`cold_init.hpp`).
// Zero knowledge of warm head! Builds diverse, compact, <=48-register cold starting DAGs
// specifically tailored for 30b-40b independent puzzles via 3 complementary engines:
//   Seed 1: B/3 + B/2 Hybrid + sqrt(T) Lattice + d*T+/-r + Pairwise Target-Difference Initializer
//   Seed 2: Two-Stage Scale-Guided Chokudai Beam (sqrt(T) trunk beam -> whole-set completion)
//   Seed 3: Target-Difference MST + Shared Anchor Mega-Hub Initializer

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

namespace tsa2 {

struct ColdBasin {
    SsaDag dag;
    int ops = 1000000;
    int peak_live = 0;
    std::string source;  // "seed1_hybrid", "seed2_beam", "seed3_tdiff"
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

// Compute Jaccard similarity of non-start, non-target intermediate values between two DAGs.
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

// Compute whole-set bilinear + quotient + B/3 residual energy of a trunk value set `vals`.
// Lower is better! Fast O(|vals| * min(K, 16)) evaluation.
inline double trunk_bilinear_energy(const PuzzleCtx& ctx,
                                    const std::vector<uint64_t>& vals_sorted,
                                    const std::vector<uint64_t>& sample_targets) {
    if (vals_sorted.empty()) return 1e9;
    double total = 0.0;
    int n_b2 = 0, n_b3 = 0;
    for (uint64_t v : vals_sorted) {
        if (ctx.in_b2_band(v)) ++n_b2;
        if (ctx.in_b3_band(v)) ++n_b3;
    }

    for (uint64_t T : sample_targets) {
        if (in_sorted(vals_sorted, T)) continue;
        double best_t = log2_p1(nearest_diff_sorted(vals_sorted, T));
        // Scan multipliers in vals_sorted (prioritize near sqrt(T) and cbrt(T))
        for (uint64_t m : vals_sorted) {
            if (m < 4 || m >= T) continue;
            uint64_t q = (T + (m >> 1)) / m;
            if (q == 0) q = 1;
            u128 qm = static_cast<u128>(q) * m;
            uint64_t r = abs_diff(static_cast<uint64_t>(qm), T);
            double dq = log2_p1(std::min(q, nearest_diff_sorted(vals_sorted, q)));
            double dr = log2_p1(std::min(r, nearest_diff_sorted(vals_sorted, r)));
            double e = 0.55 * dq + 0.45 * dr + (r > 0 ? 1.0 : 0.0);
            if (e < best_t) best_t = e;
        }
        // Also check 2*T, 3*T within vlim for exact-division alignment!
        for (uint64_t d : {2ULL, 3ULL}) {
            if (static_cast<u128>(d) * T > ctx.vlim) break;
            uint64_t dT = d * T;
            for (uint64_t m : vals_sorted) {
                if (m < 16 || !ctx.in_b2_band(m)) continue;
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

    // Small structural bonus for balanced B/3 + B/2 multi-scale coverage
    total -= 0.60 * std::min(n_b2, 10) + 0.30 * std::min(n_b3, 6);
    return total;
}

// Score a single candidate value `v` to add to trunk `vals_sorted` toward scale band [lo_bits, hi_bits].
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

    // Band reward: strongly pull into [lo_bits, hi_bits], or climb smoothly toward lo_bits if below!
    if (bl >= lo_bits && bl <= hi_bits) {
        sc += 6.0;
        // Prefer values near the middle of the band
        double mid = 0.5 * static_cast<double>(lo_bits + hi_bits);
        sc -= 0.25 * std::abs(static_cast<double>(bl) - mid);
    } else if (bl < lo_bits) {
        // Climbing reward: higher bits are better while climbing!
        sc += 1.2 * static_cast<double>(bl) - 0.5 * static_cast<double>(lo_bits);
    } else {
        // Penalize overshooting above hi_bits unless it directly approximates a goal
        sc -= 1.8 * static_cast<double>(bl - hi_bits);
    }

    // Diversity from existing values (avoid near-duplicates unless small stepping stones)
    uint64_t nd = nearest_diff_sorted(vals_sorted, v);
    if (nd == 0) return -1e9;
    if (bl >= lo_bits && nd < (uint64_t{1} << std::max(1, lo_bits - 5))) {
        sc -= 1.2;
    }

    // Direct multi-goal bilinear / quotient coverage!
    if (v >= 8) {
        int hits = 0;
        int n_g = std::min<int>(16, static_cast<int>(goals.size()));
        for (int i = 0; i < n_g; ++i) {
            uint64_t G = goals[i];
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

            if (dq == 0) gain_g += 4.5;
            else gain_g += std::max(0.0, 0.25 * (static_cast<double>(bit_len(q)) - log2_p1(dq)));

            if (gain_g > 1.2) {
                sc += gain_g;
                ++hits;
            }
        }
        if (hits >= 2) sc += 0.85 * static_cast<double>(hits - 1);

        // Pairwise target-difference alignment!
        if (diff_weight > 0.0 && !ctx.pair_diffs.empty()) {
            int n_d = std::min<int>(20, static_cast<int>(ctx.pair_diffs.size()));
            int d_hits = 0;
            for (int i = 0; i < n_d; ++i) {
                uint64_t D = ctx.pair_diffs[i].diff;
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

    // Check if near-duplicate of an existing basin in pool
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

// Grow a compact multi-scale B/3 + B/2 trunk from `start_sorted` using incremental D1.
inline void grow_multiscale_trunk(const PuzzleCtx& ctx,
                                  const std::vector<uint64_t>& goals,
                                  int n_small_climb,
                                  int n_b3,
                                  int n_b2,
                                  double diff_weight,
                                  double jitter,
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

    auto add_step = [&](const D1Entry& e) {
        if (ov.has_live(e.val)) return;
        int id_a = out_trunk.find_val(e.a);
        int id_b = out_trunk.find_val(e.b);
        if (id_a < 0 || id_b < 0) return;
        uint64_t chk = 0;
        if (!eval_op(e.op, e.a, e.b, ctx.vlim, chk) || chk != e.val) return;
        out_trunk.nodes.push_back(DagNode{e.val, id_a, id_b, e.op, false, ctx.target_to_idx.count(e.val) > 0});
        out_steps.push_back(ChainStep{e.val, e.a, e.b, e.op});
        ov.add_value(e.val);
        auto it = std::lower_bound(live.begin(), live.end(), e.val);
        if (it == live.end() || *it != e.val) live.insert(it, e.val);
    };

    auto pick_and_add_from_band = [&](int lo_b, int hi_b, double dw) -> bool {
        if (ov.delta.empty()) return false;
        double best_sc = -1e18;
        int best_idx = -1;
        // Sample up to 512 entries from ov.delta for O(1) speed even when |L| grows!
        const int nd = static_cast<int>(ov.delta.size());
        const int step = std::max(1, nd / 512);
        const int off = rng.next_int(step);
        for (int i = off; i < nd; i += step) {
            const auto& e = ov.delta[i];
            if (ov.has_live(e.val)) continue;
            double sc = score_trunk_hub(e.val, ctx, live, goals, lo_b, hi_b, dw, rng, jitter);
            if (sc > best_sc) {
                best_sc = sc;
                best_idx = i;
            }
        }
        if (best_idx < 0) return false;
        add_step(ov.delta[best_idx]);
        return true;
    };

    // Phase 0: Optional unit '1' + small stepping stones when n_start is small (e.g. n_start = 2..4)
    if (static_cast<int>(live.size()) < 6 || rng.next_double() < 0.55) {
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

    // Phase 1: B/3 basis ([b3_lo, b3_hi])
    for (int k = 0; k < n_b3; ++k) {
        if (!pick_and_add_from_band(ctx.b3_lo, ctx.b3_hi, diff_weight)) break;
    }

    // Phase 2: Explicit sqrt(T) (B/2) hub lattice ([b2_lo, b2_hi])
    for (int k = 0; k < n_b2; ++k) {
        if (!pick_and_add_from_band(ctx.b2_lo, ctx.b2_hi, diff_weight)) break;
    }
}

// Seed 1: Multi-start B/3 + B/2 Hybrid + sqrt(T) Lattice + d*T+/-r + Pairwise Target-Difference Initializer
inline void run_seed1_hybrid_lattice(const PuzzleCtx& ctx,
                                     double time_budget_sec,
                                     RepairScratch& sc,
                                     Rng& rng,
                                     std::vector<ColdBasin>& pool,
                                     int& seed1_best_ops) {
    const auto t0 = Clock::now();
    std::vector<uint64_t> goals = ctx.pz.targets;
    const bool is_40b = (ctx.max_bits >= 35);

    // Diverse lattice configurations covering small-B/3, balanced B/3+B/2, dense-B/2, and diff-heavy!
    struct LatCfg {
        int n_climb;
        int n_b3;
        int n_b2;
        double diff_w;
        double jit;
    };
    std::vector<LatCfg> cfgs;
    const bool small_k = (ctx.K <= 13);
    if (!is_40b) {
        if (small_k) {
            cfgs = {
                {1, 2, 4, 0.8, 0.0},
                {1, 3, 5, 1.2, 0.5},
                {2, 2, 6, 0.5, 0.7},
                {2, 3, 6, 1.5, 0.8},
                {1, 2, 7, 0.4, 1.0},
                {2, 4, 5, 1.0, 1.1},
                {1, 4, 6, 1.8, 1.2},
                {2, 3, 8, 0.6, 1.4},
                {1, 3, 8, 1.0, 1.6},
                {3, 3, 7, 0.8, 1.8},
            };
        } else {
            cfgs = {
                {2, 4,  8, 0.8, 0.0},
                {3, 5, 10, 1.2, 0.6},
                {1, 3, 12, 0.5, 0.8},
                {4, 6,  8, 1.5, 0.9},
                {2, 2, 14, 0.4, 1.0},
                {3, 7,  6, 1.0, 1.1},
                {2, 5, 11, 1.8, 1.2},
                {4, 4, 12, 0.6, 1.4},
                {1, 6, 10, 1.0, 1.6},
                {3, 4, 15, 0.8, 1.8},
            };
        }
    } else {
        if (small_k) {
            cfgs = {
                {2, 3,  6, 0.8, 0.0},
                {3, 4,  8, 1.2, 0.5},
                {2, 4,  9, 0.5, 0.7},
                {4, 4,  7, 1.5, 0.8},
                {3, 3, 10, 0.4, 1.0},
                {4, 5,  8, 1.0, 1.1},
                {3, 5,  9, 1.8, 1.2},
                {2, 5, 10, 0.6, 1.4},
                {3, 4, 11, 1.0, 1.6},
                {4, 4, 12, 0.8, 1.8},
            };
        } else {
            cfgs = {
                {4, 6, 12, 0.8, 0.0},
                {5, 7, 14, 1.2, 0.6},
                {3, 5, 16, 0.5, 0.8},
                {6, 8, 12, 1.5, 0.9},
                {4, 4, 18, 0.4, 1.0},
                {5, 8, 10, 1.0, 1.1},
                {4, 6, 16, 1.8, 1.2},
                {6, 6, 15, 0.6, 1.4},
                {3, 8, 14, 1.0, 1.6},
                {5, 5, 20, 0.8, 1.8},
            };
        }
    }

    int trials = 0;
    while (elapsed_sec(t0) < time_budget_sec && trials < 24) {
        const auto& c = cfgs[static_cast<size_t>(trials) % cfgs.size()];
        double extra_jit = (trials >= static_cast<int>(cfgs.size())) ? 1.5 : 0.0;
        ++trials;

        SsaDag trunk;
        std::vector<ChainStep> trunk_steps;
        grow_multiscale_trunk(ctx, goals, c.n_climb, c.n_b3, c.n_b2, c.diff_w, c.jit + extra_jit, rng, trunk, trunk_steps);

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
                try_record_cold_basin(ctx, std::move(full), "seed1_hybrid", pool, seed1_best_ops, rng);
            }
        }
    }
}

// Seed 2: Two-Stage Scale-Guided Chokudai Beam!
// Phase A grows diverse sqrt(T)-band trunks via Chokudai Beam; Phase B completes top diverse trunks.
inline void run_seed2_twostage_beam(const PuzzleCtx& ctx,
                                    double time_budget_sec,
                                    RepairScratch& sc,
                                    Rng& rng,
                                    std::vector<ColdBasin>& pool,
                                    int& seed2_best_ops) {
    const auto t0 = Clock::now();
    const double phase_a_budget = time_budget_sec * 0.50;
    const int trunk_depth = (ctx.max_bits >= 35) ? ((ctx.K <= 13) ? 11 : 16) : ((ctx.K <= 13) ? 8 : 12);
    const int beam_w = 32;

    std::vector<uint64_t> sample_t = ctx.pz.targets;
    if (sample_t.size() > 16) {
        // Uniform stride across sorted targets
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

    // Phase A: Chokudai sweeps up to `trunk_depth`
    for (int sweep = 0; sweep < 18 && elapsed_sec(t0) < phase_a_budget; ++sweep) {
        bool any = false;
        for (int d = 0; d < trunk_depth && elapsed_sec(t0) < phase_a_budget; ++d) {
            auto& layer = layers[static_cast<size_t>(d)];
            if (layer.empty()) continue;
            any = true;
            std::sort(layer.begin(), layer.end(),
                      [](const TrunkState& a, const TrunkState& b) { return a.e < b.e; });
            if (static_cast<int>(layer.size()) > beam_w) layer.resize(static_cast<size_t>(beam_w));

            // Pop top 2 states from depth d
            int pops = std::min<int>(2, static_cast<int>(layer.size()));
            std::vector<TrunkState> popped;
            popped.reserve(static_cast<size_t>(pops));
            for (int p = 0; p < pops; ++p) {
                popped.push_back(std::move(layer[static_cast<size_t>(p)]));
            }
            layer.erase(layer.begin(), layer.begin() + pops);

            // Target band schedules smoothly: early depths target B/3, later depths target B/2 = sqrt(T)!
            const int lo_b = (d < trunk_depth / 3) ? ctx.b3_lo : ctx.b2_lo;
            const int hi_b = (d < trunk_depth / 3) ? ctx.b3_hi : ctx.b2_hi;

            for (const auto& st : popped) {
                GenU64Map lmap(st.live_sorted.size() * 4 + 32);
                for (size_t i = 0; i < st.live_sorted.size(); ++i) {
                    lmap.insert_if_absent(st.live_sorted[i], static_cast<int32_t>(i));
                }
                sc.base_d1.build(st.live_sorted, ctx.vlim, &lmap);
                if (sc.base_d1.entries.empty()) continue;

                // Score candidates in base_d1 and keep top 5 expansions
                struct ScoredE { double s; int idx; };
                std::vector<ScoredE> cands;
                const int ne = static_cast<int>(sc.base_d1.entries.size());
                const int stride = std::max(1, ne / 384);
                const int off = rng.next_int(stride);
                cands.reserve(400);
                for (int i = off; i < ne; i += stride) {
                    const auto& e = sc.base_d1.entries[i];
                    double s = score_trunk_hub(e.val, ctx, st.live_sorted, sample_t, lo_b, hi_b, 1.0, rng, 0.35);
                    cands.push_back({s, i});
                }
                int take = std::min<int>(5, static_cast<int>(cands.size()));
                std::partial_sort(cands.begin(), cands.begin() + take, cands.end(),
                                  [](const ScoredE& a, const ScoredE& b) { return a.s > b.s; });

                for (int c = 0; c < take; ++c) {
                    const auto& e = sc.base_d1.entries[static_cast<size_t>(cands[c].idx)];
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

    // Collect top diverse trunks from depths [trunk_depth/2 .. trunk_depth]
    std::vector<TrunkState> finalists;
    for (int d = trunk_depth / 2; d <= trunk_depth; ++d) {
        for (auto& st : layers[static_cast<size_t>(d)]) finalists.push_back(std::move(st));
    }
    std::sort(finalists.begin(), finalists.end(),
              [](const TrunkState& a, const TrunkState& b) { return a.e < b.e; });

    // Phase B: Complete top diverse trunks using fast multi-trial OverlayD1 repair!
    int completed = 0;
    for (const auto& tr : finalists) {
        if (elapsed_sec(t0) >= time_budget_sec || completed >= 10) break;
        ++completed;

        SsaDag base = make_start_dag(ctx);
        SsaDag trunk_dag;
        // Build trunk DAG directly without requiring target coverage yet
        {
            trunk_dag = base;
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

// Seed 3: Target-Difference MST + Shared Mega-Hub Initializer!
// Computes MST over {0} U {T_1..T_K} by edge weight |T_i - T_j|, grows a hub basis targeting
// the MST edge differences (which are B - log2(K) bits!), then completes along MST topological order!
inline void run_seed3_tdiff_mst(const PuzzleCtx& ctx,
                                double time_budget_sec,
                                RepairScratch& sc,
                                Rng& rng,
                                std::vector<ColdBasin>& pool,
                                int& seed3_best_ops) {
    const auto t0 = Clock::now();
    const int K = ctx.K;
    if (K <= 1) return;

    // Build Prim's MST on nodes 0..K where node 0 = origin (val=0) and node i+1 = target i
    std::vector<int> parent(static_cast<size_t>(K + 1), -1);
    std::vector<uint64_t> min_w(static_cast<size_t>(K + 1), std::numeric_limits<uint64_t>::max());
    std::vector<uint8_t> in_mst(static_cast<size_t>(K + 1), 0);
    auto node_val = [&](int u) -> uint64_t { return u == 0 ? 0ULL : ctx.pz.targets[static_cast<size_t>(u - 1)]; };

    min_w[0] = 0;
    std::vector<int> mst_order;
    mst_order.reserve(static_cast<size_t>(K));
    std::vector<uint64_t> mst_diffs;
    mst_diffs.reserve(static_cast<size_t>(K));

    for (int step = 0; step <= K; ++step) {
        int u = -1;
        for (int i = 0; i <= K; ++i) {
            if (!in_mst[i] && (u < 0 || min_w[i] < min_w[u])) u = i;
        }
        if (u < 0) break;
        in_mst[u] = 1;
        if (u > 0) {
            mst_order.push_back(u - 1);
            mst_diffs.push_back(abs_diff(node_val(u), node_val(parent[u])));
        }
        uint64_t vu = node_val(u);
        for (int v = 1; v <= K; ++v) {
            if (in_mst[v]) continue;
            uint64_t d = abs_diff(vu, node_val(v));
            if (d < min_w[v]) {
                min_w[v] = d;
                parent[v] = u;
            }
        }
    }

    const bool is_40b = (ctx.max_bits >= 35);
    for (int trial = 0; trial < 8 && elapsed_sec(t0) < time_budget_sec; ++trial) {
        // Grow a trunk targeting the MST edge differences `mst_diffs`!
        int n_climb = is_40b ? (3 + (trial % 3)) : (2 + (trial % 2));
        int n_b3 = is_40b ? (5 + (trial % 4)) : (3 + (trial % 4));
        int n_b2 = is_40b ? (10 + (trial % 7)) : (7 + (trial % 6));
        SsaDag trunk;
        std::vector<ChainStep> trunk_steps;
        grow_multiscale_trunk(ctx, mst_diffs, n_climb, n_b3, n_b2, 2.0, 0.35 * trial, rng, trunk, trunk_steps);

        std::vector<uint64_t> base_live = trunk.all_values();
        std::sort(base_live.begin(), base_live.end());
        base_live.erase(std::unique(base_live.begin(), base_live.end()), base_live.end());

        GenU64Map lmap(base_live.size() * 4 + 32);
        for (size_t i = 0; i < base_live.size(); ++i) lmap.insert_if_absent(base_live[i], static_cast<int32_t>(i));
        sc.base_d1.build(base_live, ctx.vlim, &lmap);

        // Complete targets in MST order (each target can either use direct find_deep_recipe OR T_parent +/- diff!)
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

        for (int ti : mst_order) {
            uint64_t T = ctx.pz.targets[ti];
            if (sc.ov.has_live(T)) continue;
            TargetRecipe rec;
            if (find_deep_recipe(ti, T, ctx, sc.ov, 6, sc, rec)) {
                for (int k = 0; k < rec.len; ++k) {
                    if (!apply_st(rec.steps[k])) { ok = false; break; }
                }
                if (!ok) break;
            } else {
                // Try building MST edge diff if parent is a live target
                int p = parent[static_cast<size_t>(ti + 1)];
                bool used_parent = false;
                if (p > 0 && sc.ov.has_live(node_val(p))) {
                    uint64_t tp = node_val(p);
                    uint64_t delta = abs_diff(T, tp);
                    if (delta < (T >> 1)) {
                        if (build_goal_recursive(delta, ctx, sc.ov, sc, steps, max_total, 28)) {
                            Op dop = (tp < T) ? Op::Add : Op::Sub;
                            if (apply_st(ChainStep{T, tp, delta, dop})) used_parent = true;
                        }
                    }
                }
                if (!used_parent) {
                    if (!build_goal_recursive(T, ctx, sc.ov, sc, steps, max_total, 32)) {
                        ok = false;
                        break;
                    }
                }
            }
        }
        if (ok) {
            SsaDag full;
            if (append_steps_to_dag(ctx.pz, trunk, steps, full)) {
                try_record_cold_basin(ctx, std::move(full), "seed3_tdiff", pool, seed3_best_ops, rng);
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

    // Allocate Stage 1 budget across all 3 complementary cold engines:
    //   45% Seed 1 (B/3 + B/2 Hybrid Lattice + d*T+/-r + diff)
    //   35% Seed 2 (Two-Stage Scale-Guided Chokudai Beam)
    //   20% Seed 3 (Target-Difference MST + Anchor Mega-Hub)
    run_seed1_hybrid_lattice(ctx, time_budget_sec * 0.45, sc, rng, out.basins, out.seed1_best_ops);
    run_seed2_twostage_beam(ctx, time_budget_sec * 0.35, sc, rng, out.basins, out.seed2_best_ops);
    run_seed3_tdiff_mst(ctx, time_budget_sec * 0.20, sc, rng, out.basins, out.seed3_best_ops);

    // Guaranteed fallback if pool is somehow still empty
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

}  // namespace tsa2
