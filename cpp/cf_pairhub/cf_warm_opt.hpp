#pragma once

// Mode 2: Warm-Start Pair-Rip, 3D LLL Triple-Rip & Level-2 Quad-Rip
// CF-PairHub Optimizer (--init-csv).
//
// Exploits the large already-paid live prefix V_rem (|V_rem| ~ 120..290,
// |D1(V_rem)| ~ 35,000..70,000) after ripping exclusive cones of 2, 3, or 4 targets,
// combining CF convergents + V-hit semi-convergents + O(log |D1|) nearest-D1 hub
// nudging + 3D LLL triples + Level-2 meta-hub quads, strictly preserving
// value_limit and peak_live_regs <= 48.

#include "arith.hpp"
#include "cf_convergents.hpp"
#include "fast_cost_oracle.hpp"
#include "ssa_sched.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <random>
#include <tuple>
#include <vector>

namespace cf_pairhub {

struct WarmOptStats {
    int init_ops = 0;
    int init_peak = 0;
    int best_ops = 0;
    int best_peak = 0;
    int sweeps = 0;
    int pairs_tested = 0;
    int pair_wins = 0;
    int pair_ops_saved = 0;
    int triples_tested = 0;
    int triple_wins = 0;
    int triple_ops_saved = 0;
    int quads_tested = 0;
    int quad_wins = 0;
    int quad_ops_saved = 0;
    int lateral_hops = 0;
    double elapsed_sec = 0.0;
};

namespace detail {

// Dynamic bitset for fast exact cone operations (up to arbitrary DAG sizes).
struct DynBitset {
    std::vector<uint64_t> w;

    void reset(std::size_t nbits) {
        w.assign((nbits + 63) / 64, uint64_t{0});
    }
    void set(std::size_t idx) noexcept {
        w[idx >> 6] |= (uint64_t{1} << (idx & 63));
    }
    bool test(std::size_t idx) const noexcept {
        return (w[idx >> 6] & (uint64_t{1} << (idx & 63))) != 0;
    }
    void or_with(const DynBitset& o) noexcept {
        for (std::size_t i = 0; i < w.size(); ++i) w[i] |= o.w[i];
    }
    std::size_t count_diff(const DynBitset& exclude) const noexcept {
        std::size_t cnt = 0;
        for (std::size_t i = 0; i < w.size(); ++i) {
            cnt += static_cast<std::size_t>(std::popcount(w[i] & ~exclude.w[i]));
        }
        return cnt;
    }
};

struct DagCones {
    std::vector<RecipeStep> steps;         // pruned non-start steps, indices 0..M-1
    std::vector<uint64_t> unique_targets;  // non-start targets
    std::vector<int> target_step_idx;      // step index for each non-start target
    std::vector<DynBitset> node_deps;      // non-start step dependencies (including self)
    std::vector<DynBitset> target_deps;    // per non-start target
};

inline bool build_dag_cones(
    const reg_sched::PuzzleSpec& spec,
    const std::vector<RecipeStep>& raw_steps,
    DagCones& out) {
    out.steps = prune_recipe_dag(spec, raw_steps);
    const std::size_t m = out.steps.size();

    FlatU64Map<int> start_set;
    start_set.reserve(spec.starting_values.size() + 8);
    for (uint64_t s : spec.starting_values) start_set.emplace_if_absent(s, 1);

    FlatU64Map<int> val_to_step;
    val_to_step.reserve(m + 32);
    for (std::size_t i = 0; i < m; ++i) {
        val_to_step.emplace_if_absent(out.steps[i].val, static_cast<int>(i));
    }

    out.node_deps.resize(m);
    for (std::size_t i = 0; i < m; ++i) {
        out.node_deps[i].reset(m);
        out.node_deps[i].set(i);
        if (int* ia = val_to_step.find(out.steps[i].a)) {
            out.node_deps[i].or_with(out.node_deps[static_cast<std::size_t>(*ia)]);
        }
        if (int* ib = val_to_step.find(out.steps[i].b)) {
            out.node_deps[i].or_with(out.node_deps[static_cast<std::size_t>(*ib)]);
        }
    }

    out.unique_targets.clear();
    out.target_step_idx.clear();
    out.target_deps.clear();
    FlatU64Map<uint8_t> seen_t;
    seen_t.reserve(spec.targets.size() + 8);
    for (uint64_t t : spec.targets) {
        if (start_set.contains(t) || !seen_t.emplace_if_absent(t, 1)) continue;
        int* idx = val_to_step.find(t);
        if (!idx) return false;
        out.unique_targets.push_back(t);
        out.target_step_idx.push_back(*idx);
        out.target_deps.push_back(out.node_deps[static_cast<std::size_t>(*idx)]);
    }
    return true;
}

// Compute exclusive cone mask for a subset of target indices `subset`.
// Returns count of non-start nodes in the exclusive cone, and fills `keep_mask` (true = keep in V_rem).
inline int compute_exclusive_cone(
    const DagCones& cones,
    const std::vector<int>& subset,
    std::vector<uint8_t>& keep_mask) {
    const std::size_t m = cones.steps.size();
    const int nt = static_cast<int>(cones.unique_targets.size());

    DynBitset other_deps;
    other_deps.reset(m);
    for (int ti = 0; ti < nt; ++ti) {
        bool in_sub = false;
        for (int s : subset) {
            if (s == ti) {
                in_sub = true;
                break;
            }
        }
        if (!in_sub) {
            other_deps.or_with(cones.target_deps[static_cast<std::size_t>(ti)]);
        }
    }

    keep_mask.assign(m, 0);
    int excl_cnt = 0;
    for (std::size_t i = 0; i < m; ++i) {
        if (other_deps.test(i)) {
            keep_mask[i] = 1;
        } else {
            ++excl_cnt;
        }
    }
    return excl_cnt;
}

inline void build_v_rem_pool(
    const reg_sched::PuzzleSpec& spec,
    const DagCones& cones,
    const std::vector<uint8_t>& keep_mask,
    std::vector<RecipeStep>& kept_steps,
    std::vector<uint64_t>& v_rem) {
    kept_steps.clear();
    kept_steps.reserve(cones.steps.size());
    v_rem.clear();
    v_rem.reserve(spec.starting_values.size() + cones.steps.size());
    for (uint64_t s : spec.starting_values) v_rem.push_back(s);
    for (std::size_t i = 0; i < cones.steps.size(); ++i) {
        if (keep_mask[i]) {
            kept_steps.push_back(cones.steps[i]);
            v_rem.push_back(cones.steps[i].val);
        }
    }
}

// Search best CF-PairHub replacement for (T_u, T_v) against `oracle` (built on V_rem).
// Includes V-hit semi-convergents AND O(log |D1|) nearest-V / nearest-D1 hub nudging!
inline int search_best_pair_on_oracle(
    uint64_t T_u,
    uint64_t T_v,
    uint64_t limit,
    int max_q_bits,
    const FastCostOracle& oracle,
    int max_budget,
    std::vector<RecipeStep>& best_steps,
    PairHubCandidate* out_best_cand = nullptr) {
    best_steps.clear();
    if (max_budget <= 0) return kInfCost;

    auto cands = generate_cf_pair_candidates(
        T_u, T_v, limit, max_q_bits, 160, &oracle.v_small());
    if (cands.empty()) return kInfCost;

    // Augment with:
    //   (a) O(log |V|) and O(log |D1|) nearest-hub nudging + small delta H+/-{2,3}
    //   (b) Direct V_rem-anchored multiplier scan (q_u in V_rem -> cost 0!, q_v in V_rem U D1!)
    const uint64_t max_r_nudge = (max_q_bits + 2 < 62) ? (uint64_t{1} << (max_q_bits + 2)) : limit;
    std::vector<PairHubCandidate> nudged;
    nudged.reserve(160);
    std::vector<uint64_t> near_vals;
    int nudge_checked = 0;
    for (const auto& c : cands) {
        int cq = (c.q_u > 1 ? oracle.quick_cost(c.q_u) : 0) +
                 (c.q_v > 1 ? oracle.quick_cost(c.q_v) : 0);
        if (cq > 3) continue;
        if (++nudge_checked > 40) break;

        // 0-op hub candidates in V_rem near c.H
        oracle.nearest_in_v(c.H, 3, near_vals);
        for (uint64_t hv : near_vals) {
            if (hv == c.H) continue;
            PairHubCandidate nc;
            if (make_pair_candidate(T_u, T_v, c.q_u, c.q_v, hv, limit, max_r_nudge, nc)) {
                nudged.push_back(nc);
            }
        }
        // 1-op hub candidates in D1(V_rem) near c.H
        oracle.nearest_in_d1(c.H, 4, near_vals);
        for (uint64_t hd : near_vals) {
            if (hd == c.H) continue;
            PairHubCandidate nc;
            if (make_pair_candidate(T_u, T_v, c.q_u, c.q_v, hd, limit, max_r_nudge, nc)) {
                nudged.push_back(nc);
            }
        }
        // Small delta H +/- {2, 3} for cheap (q_u, q_v)
        if (cq <= 2) {
            for (int d : {-3, -2, 2, 3}) {
                if (d < 0 && c.H <= static_cast<uint64_t>(-d)) continue;
                uint64_t hh = (d < 0) ? (c.H - static_cast<uint64_t>(-d)) : (c.H + static_cast<uint64_t>(d));
                PairHubCandidate nc;
                if (make_pair_candidate(T_u, T_v, c.q_u, c.q_v, hh, limit, max_r_nudge, nc)) {
                    nudged.push_back(nc);
                }
            }
        }
    }
    // Direct V_rem-anchored multiplier scan (q_u in V_small -> 0 ops for q_u!)
    for (uint64_t qu : oracle.v_small()) {
        if (qu < 2 || qu >= T_u) continue;
        uint64_t H0 = T_u / qu;
        if (H0 < 2) continue;
        uint64_t qv0 = T_v / H0;
        for (uint64_t qv : {qv0, qv0 + 1}) {
            if (qv >= 1 && (oracle.in_v(qv) || oracle.in_d1(qv))) {
                PairHubCandidate nc;
                if (make_pair_candidate(T_u, T_v, qu, qv, H0, limit, max_r_nudge, nc)) {
                    nudged.push_back(nc);
                }
            }
        }
    }
    for (const auto& nc : nudged) cands.push_back(nc);

    // Rank ALL candidates by optimistic quick-score (never prematurely drop before exact_cost_le2!)
    struct ScoredIdx {
        int est;
        uint16_t bits;
        std::size_t idx;
    };
    std::vector<ScoredIdx> ranked;
    ranked.reserve(cands.size());
    for (std::size_t i = 0; i < cands.size(); ++i) {
        const auto& c = cands[i];
        int est = static_cast<int>(c.emit_ops) +
                  (c.q_u > 1 ? oracle.quick_cost(c.q_u) : 0) +
                  (c.q_v > 1 ? oracle.quick_cost(c.q_v) : 0) +
                  (c.r_u > 0 ? oracle.quick_cost(c.r_u) : 0) +
                  (c.r_v > 0 ? oracle.quick_cost(c.r_v) : 0) +
                  oracle.quick_cost(c.H);
        ranked.push_back(ScoredIdx{est, c.total_bits, i});
    }
    std::size_t top_n = std::min<std::size_t>(ranked.size(), 64);
    std::partial_sort(ranked.begin(), ranked.begin() + static_cast<std::ptrdiff_t>(top_n), ranked.end(),
                      [](const ScoredIdx& a, const ScoredIdx& b) {
                          if (a.est != b.est) return a.est < b.est;
                          return a.bits < b.bits;
                      });
    ranked.resize(top_n);

    int best_ops = max_budget + 1;
    std::vector<RecipeStep> cur_steps;
    for (const auto& r : ranked) {
        const auto& c = cands[r.idx];
        int budget = best_ops - 1;
        if (budget <= 0) break;
        int ops = oracle.eval_pair_candidate(T_u, T_v, c, budget, cur_steps, false);
        if (ops < best_ops) {
            best_ops = ops;
            best_steps = cur_steps;
            if (out_best_cand) *out_best_cand = c;
        }
    }

    return (best_ops <= max_budget) ? best_ops : kInfCost;
}

}  // namespace detail

inline SchedOutcome cf_warm_optimize(
    const PuzzleRecord& pz,
    const std::vector<reg_sched::Instruction>& init_prog,
    double time_budget_sec,
    uint64_t seed,
    WarmOptStats& stats) {
    using Clock = std::chrono::steady_clock;
    auto t0 = Clock::now();
    auto elapsed = [&]() -> double {
        return std::chrono::duration<double>(Clock::now() - t0).count();
    };

    stats = WarmOptStats{};

    SchedOutcome best_out;
    DualVerifyOutcome dv_init = strict_verify_program(pz, init_prog);
    if (!dv_init.valid) {
        best_out.error = "Invalid init program: " + dv_init.error;
        return best_out;
    }

    best_out.valid = true;
    best_out.length = dv_init.length;
    best_out.peak_live_regs = dv_init.peak_live_regs;
    best_out.program = init_prog;

    stats.init_ops = dv_init.length;
    stats.init_peak = dv_init.peak_live_regs;
    stats.best_ops = dv_init.length;
    stats.best_peak = dv_init.peak_live_regs;

    // Lift current working program to RecipeSteps
    std::vector<RecipeStep> cur_steps;
    if (!lift_program_to_steps(pz.spec, init_prog, cur_steps)) {
        stats.elapsed_sec = elapsed();
        return best_out;
    }
    int cur_ops = dv_init.length;
    int cur_peak = dv_init.peak_live_regs;

    // Try initial reg_sched compaction if it trims dead ops or lowers peak
    {
        SchedOutcome comp = schedule_and_verify_dag(pz, cur_steps, false, seed);
        if (comp.valid &&
            (comp.length < best_out.length ||
             (comp.length == best_out.length && comp.peak_live_regs < best_out.peak_live_regs))) {
            best_out = comp;
            cur_ops = comp.length;
            cur_peak = comp.peak_live_regs;
            lift_program_to_steps(pz.spec, comp.program, cur_steps);
            stats.best_ops = best_out.length;
            stats.best_peak = best_out.peak_live_regs;
        }
    }

    const int max_q_bits = std::clamp(pz.max_target_bits / 3 + 4, 16, 24);
    std::mt19937_64 rng(seed ^ splitmix64(pz.spec.value_limit));

    detail::DagCones cones;
    if (!detail::build_dag_cones(pz.spec, cur_steps, cones)) {
        stats.elapsed_sec = elapsed();
        return best_out;
    }
    const int nt = static_cast<int>(cones.unique_targets.size());
    if (nt < 2) {
        stats.elapsed_sec = elapsed();
        return best_out;
    }

    std::vector<uint8_t> keep_mask;
    std::vector<RecipeStep> kept_steps;
    std::vector<uint64_t> v_rem;
    FastCostOracle oracle;

    // Reserve time at the end for final thorough compaction
    const double search_limit = std::max(0.2, time_budget_sec - 0.35);

    while (elapsed() < search_limit) {
        ++stats.sweeps;
        bool improved_this_sweep = false;

        // ------------------------------------------------------------------
        // Phase 1: Pair-Rip CF-PairHub sweep over ranked pairs (u, v)
        // ------------------------------------------------------------------
        struct PairTask {
            int excl;
            int u;
            int v;
        };
        std::vector<PairTask> pair_tasks;
        pair_tasks.reserve(static_cast<std::size_t>(nt * (nt - 1) / 2));

        // Precompute union of all target deps; for each pair compute exact excl(u, v)
        std::vector<int> excl1(static_cast<std::size_t>(nt), 0);
        for (int u = 0; u < nt; ++u) {
            excl1[static_cast<std::size_t>(u)] = detail::compute_exclusive_cone(cones, {u}, keep_mask);
        }
        for (int u = 0; u < nt; ++u) {
            for (int v = u + 1; v < nt; ++v) {
                int est = excl1[static_cast<std::size_t>(u)] + excl1[static_cast<std::size_t>(v)];
                pair_tasks.push_back(PairTask{est, u, v});
            }
        }
        // Sort descending by exclusive cone size with slight noise on later sweeps
        std::sort(pair_tasks.begin(), pair_tasks.end(), [&](const PairTask& a, const PairTask& b) {
            if (a.excl != b.excl) return a.excl > b.excl;
            return (splitmix64(static_cast<uint64_t>(a.u * 64 + a.v) ^ static_cast<uint64_t>(stats.sweeps) ^ seed)) <
                   (splitmix64(static_cast<uint64_t>(b.u * 64 + b.v) ^ static_cast<uint64_t>(stats.sweeps) ^ seed));
        });

        // Remember best lateral (delta == 0) move in case sweep finds no strict improvement
        bool has_lateral = false;
        std::vector<RecipeStep> lateral_candidate_dag;
        int lateral_peak = 999;

        const std::size_t max_pairs_per_sweep = std::min<std::size_t>(pair_tasks.size(), 512);
        for (std::size_t pi = 0; pi < max_pairs_per_sweep && elapsed() < search_limit; ++pi) {
            int u = pair_tasks[pi].u;
            int v = pair_tasks[pi].v;
            int excl_uv = detail::compute_exclusive_cone(cones, {u, v}, keep_mask);
            if (excl_uv < 4) continue;

            detail::build_v_rem_pool(pz.spec, cones, keep_mask, kept_steps, v_rem);
            // Build FastCostOracle on V_rem (rich small D2 table for [1, 2^25])
            oracle.build(v_rem, pz.spec.value_limit, true, 140000);
            ++stats.pairs_tested;

            uint64_t Tu = cones.unique_targets[static_cast<std::size_t>(u)];
            uint64_t Tv = cones.unique_targets[static_cast<std::size_t>(v)];

            std::vector<RecipeStep> repl_steps;
            int new_ops = detail::search_best_pair_on_oracle(
                Tu, Tv, pz.spec.value_limit, max_q_bits, oracle, excl_uv, repl_steps);

            if (new_ops <= excl_uv) {
                std::vector<RecipeStep> cand_dag = kept_steps;
                cand_dag.insert(cand_dag.end(), repl_steps.begin(), repl_steps.end());

                if (new_ops < excl_uv) {
                    // Strict op reduction! Schedule and verify <= 48 registers!
                    SchedOutcome so = schedule_and_verify_dag(
                        pz, cand_dag, false, seed + static_cast<uint64_t>(stats.pairs_tested));
                    if (so.valid && so.length < cur_ops) {
                        int delta = cur_ops - so.length;
                        cur_ops = so.length;
                        cur_peak = so.peak_live_regs;
                        lift_program_to_steps(pz.spec, so.program, cur_steps);
                        detail::build_dag_cones(pz.spec, cur_steps, cones);
                        ++stats.pair_wins;
                        stats.pair_ops_saved += delta;
                        improved_this_sweep = true;

                        if (so.length < best_out.length ||
                            (so.length == best_out.length && so.peak_live_regs < best_out.peak_live_regs)) {
                            best_out = so;
                            stats.best_ops = best_out.length;
                            stats.best_peak = best_out.peak_live_regs;
                        }
                        break;  // Re-rank pairs immediately on updated DAG!
                    }
                } else if (!has_lateral) {
                    // Check if this equal-length CF-PairHub replacement is valid & distinct for basin hopping
                    SchedOutcome so = schedule_and_verify_dag(
                        pz, cand_dag, false, seed + static_cast<uint64_t>(stats.pairs_tested));
                    if (so.valid && so.length <= cur_ops) {
                        if (so.length < cur_ops) {
                            // Pruning uncovered a strict win!
                            int delta = cur_ops - so.length;
                            cur_ops = so.length;
                            cur_peak = so.peak_live_regs;
                            lift_program_to_steps(pz.spec, so.program, cur_steps);
                            detail::build_dag_cones(pz.spec, cur_steps, cones);
                            ++stats.pair_wins;
                            stats.pair_ops_saved += delta;
                            improved_this_sweep = true;
                            if (so.length < best_out.length ||
                                (so.length == best_out.length && so.peak_live_regs < best_out.peak_live_regs)) {
                                best_out = so;
                                stats.best_ops = best_out.length;
                                stats.best_peak = best_out.peak_live_regs;
                            }
                            break;
                        }
                        if (so.peak_live_regs < cur_peak &&
                            so.length == best_out.length &&
                            so.peak_live_regs < best_out.peak_live_regs) {
                            best_out = so;
                            stats.best_peak = best_out.peak_live_regs;
                        }
                        if (so.peak_live_regs <= lateral_peak) {
                            has_lateral = true;
                            lateral_peak = so.peak_live_regs;
                            lift_program_to_steps(pz.spec, so.program, lateral_candidate_dag);
                        }
                    }
                }
            }
        }

        if (improved_this_sweep) continue;

        // ------------------------------------------------------------------
        // Phase 2: 3D LLL Simultaneous Diophantine Triple-Rip (k = 3)
        // ------------------------------------------------------------------
        if (nt >= 3 && elapsed() < search_limit) {
            // Focus on top-12 highest-excl targets -> C(12, 3) = 220 triples, sample top 20
            std::vector<int> top_t(static_cast<std::size_t>(nt));
            for (int i = 0; i < nt; ++i) top_t[static_cast<std::size_t>(i)] = i;
            std::sort(top_t.begin(), top_t.end(), [&](int a, int b) {
                return excl1[static_cast<std::size_t>(a)] > excl1[static_cast<std::size_t>(b)];
            });
            int pool_n = std::min(nt, 12);
            std::vector<std::array<int, 3>> triples;
            for (int i = 0; i < pool_n; ++i) {
                for (int j = i + 1; j < pool_n; ++j) {
                    for (int k = j + 1; k < pool_n; ++k) {
                        triples.push_back({top_t[static_cast<std::size_t>(i)],
                                           top_t[static_cast<std::size_t>(j)],
                                           top_t[static_cast<std::size_t>(k)]});
                    }
                }
            }
            std::shuffle(triples.begin(), triples.end(), rng);
            const std::size_t max_triples = std::min<std::size_t>(triples.size(), 18);

            for (std::size_t ti = 0; ti < max_triples && elapsed() < search_limit; ++ti) {
                auto tr = triples[ti];
                int excl_3 = detail::compute_exclusive_cone(cones, {tr[0], tr[1], tr[2]}, keep_mask);
                if (excl_3 < 8) continue;

                detail::build_v_rem_pool(pz.spec, cones, keep_mask, kept_steps, v_rem);
                oracle.build(v_rem, pz.spec.value_limit, true, 120000);
                ++stats.triples_tested;

                std::array<uint64_t, 3> T3 = {
                    cones.unique_targets[static_cast<std::size_t>(tr[0])],
                    cones.unique_targets[static_cast<std::size_t>(tr[1])],
                    cones.unique_targets[static_cast<std::size_t>(tr[2])]
                };
                auto tcands = generate_lll3_triple_candidates(T3, pz.spec.value_limit, max_q_bits + 2, 32);

                int best_t_ops = excl_3;  // require strict < excl_3
                std::vector<RecipeStep> best_t_steps;
                std::vector<RecipeStep> cur_t_steps;
                for (const auto& tc : tcands) {
                    int ops = oracle.eval_triple_candidate(T3, tc, best_t_ops - 1, cur_t_steps, false);
                    if (ops < best_t_ops) {
                        best_t_ops = ops;
                        best_t_steps = cur_t_steps;
                    }
                }

                if (best_t_ops < excl_3) {
                    std::vector<RecipeStep> cand_dag = kept_steps;
                    cand_dag.insert(cand_dag.end(), best_t_steps.begin(), best_t_steps.end());
                    SchedOutcome so = schedule_and_verify_dag(
                        pz, cand_dag, false, seed + 100000ULL + static_cast<uint64_t>(stats.triples_tested));
                    if (so.valid && so.length < cur_ops) {
                        int delta = cur_ops - so.length;
                        cur_ops = so.length;
                        cur_peak = so.peak_live_regs;
                        lift_program_to_steps(pz.spec, so.program, cur_steps);
                        detail::build_dag_cones(pz.spec, cur_steps, cones);
                        ++stats.triple_wins;
                        stats.triple_ops_saved += delta;
                        improved_this_sweep = true;

                        if (so.length < best_out.length ||
                            (so.length == best_out.length && so.peak_live_regs < best_out.peak_live_regs)) {
                            best_out = so;
                            stats.best_ops = best_out.length;
                            stats.best_peak = best_out.peak_live_regs;
                        }
                        break;
                    }
                }
            }
        }

        if (improved_this_sweep) continue;

        // ------------------------------------------------------------------
        // Phase 3: Level-2 Recursive Quad-Rip (4 targets -> H1, H2 -> meta-hub G)
        // ------------------------------------------------------------------
        if (nt >= 4 && pz.max_target_bits >= 46 && elapsed() < search_limit) {
            std::vector<int> top_t(static_cast<std::size_t>(nt));
            for (int i = 0; i < nt; ++i) top_t[static_cast<std::size_t>(i)] = i;
            std::sort(top_t.begin(), top_t.end(), [&](int a, int b) {
                return excl1[static_cast<std::size_t>(a)] > excl1[static_cast<std::size_t>(b)];
            });
            int pool_n = std::min(nt, 12);
            for (int qi = 0; qi < 6 && elapsed() < search_limit; ++qi) {
                // Pick 4 distinct targets from top pool
                std::array<int, 4> qidx{};
                std::vector<int> perm(top_t.begin(), top_t.begin() + pool_n);
                std::shuffle(perm.begin(), perm.end(), rng);
                for (int k = 0; k < 4; ++k) qidx[static_cast<std::size_t>(k)] = perm[static_cast<std::size_t>(k)];

                int excl_4 = detail::compute_exclusive_cone(
                    cones, {qidx[0], qidx[1], qidx[2], qidx[3]}, keep_mask);
                if (excl_4 < 12) continue;

                detail::build_v_rem_pool(pz.spec, cones, keep_mask, kept_steps, v_rem);
                oracle.build(v_rem, pz.spec.value_limit, true, 120000);
                ++stats.quads_tested;

                uint64_t T0 = cones.unique_targets[static_cast<std::size_t>(qidx[0])];
                uint64_t T1 = cones.unique_targets[static_cast<std::size_t>(qidx[1])];
                uint64_t T2 = cones.unique_targets[static_cast<std::size_t>(qidx[2])];
                uint64_t T3 = cones.unique_targets[static_cast<std::size_t>(qidx[3])];

                // Top-6 CF candidates for pair A=(T0,T1) and pair B=(T2,T3)
                auto ca = generate_cf_pair_candidates(T0, T1, pz.spec.value_limit, max_q_bits, 16, &oracle.v_small());
                auto cb = generate_cf_pair_candidates(T2, T3, pz.spec.value_limit, max_q_bits, 16, &oracle.v_small());
                std::size_t na = std::min<std::size_t>(ca.size(), 6);
                std::size_t nb = std::min<std::size_t>(cb.size(), 6);

                int best_q_ops = excl_4;
                std::vector<RecipeStep> best_q_steps;

                for (std::size_t ia = 0; ia < na; ++ia) {
                    std::vector<RecipeStep> qr_a;
                    FlatU64Map<uint8_t> kn_a;
                    int cost_qra = oracle.eval_pair_qr_only(ca[ia], best_q_ops - 6, qr_a, kn_a, false);
                    if (cost_qra >= kInfCost) continue;

                    for (std::size_t ib = 0; ib < nb; ++ib) {
                        std::vector<RecipeStep> qr_b;
                        FlatU64Map<uint8_t> kn_b;
                        int cost_qrb = oracle.eval_pair_qr_only(cb[ib], best_q_ops - cost_qra - 2, qr_b, kn_b, false);
                        if (cost_qrb >= kInfCost) continue;

                        int hub_budget = best_q_ops - 1 - cost_qra - cost_qrb;
                        if (hub_budget < 2) continue;

                        // Synthesize (H_a, H_b) via Level-2 CF-PairHub!
                        std::vector<RecipeStep> l2_steps;
                        int l2_ops = detail::search_best_pair_on_oracle(
                            ca[ia].H, cb[ib].H, pz.spec.value_limit,
                            std::max(12, max_q_bits - 4), oracle, hub_budget, l2_steps);
                        if (l2_ops >= kInfCost) continue;

                        // Assemble combined DAG steps: l2_steps (produces Ha, Hb) + qr_a + emit(T0,T1) + qr_b + emit(T2,T3)
                        std::vector<RecipeStep> comb = l2_steps;
                        auto append_emit = [&](uint64_t Tu, uint64_t Tv, const PairHubCandidate& c,
                                               const std::vector<RecipeStep>& qr) -> bool {
                            comb.insert(comb.end(), qr.begin(), qr.end());
                            auto emit1 = [&](uint64_t T, uint64_t q, uint64_t r, bool is_add) -> bool {
                                uint64_t p = c.H;
                                if (q > 1) {
                                    if (!mul_fits(q, c.H, pz.spec.value_limit, p)) return false;
                                    comb.push_back(RecipeStep{p, q, c.H, Op::Mul});
                                }
                                if (r > 0) {
                                    uint64_t chk = 0;
                                    Op op = is_add ? Op::Add : Op::Sub;
                                    if (!eval_op(op, p, r, pz.spec.value_limit, chk) || chk != T) return false;
                                    comb.push_back(RecipeStep{T, p, r, op});
                                }
                                return true;
                            };
                            return emit1(Tu, c.q_u, c.r_u, c.add_u) && emit1(Tv, c.q_v, c.r_v, c.add_v);
                        };
                        if (!append_emit(T0, T1, ca[ia], qr_a)) continue;
                        if (!append_emit(T2, T3, cb[ib], qr_b)) continue;

                        std::vector<RecipeStep> cand_dag = kept_steps;
                        cand_dag.insert(cand_dag.end(), comb.begin(), comb.end());
                        std::vector<RecipeStep> pruned = prune_recipe_dag(pz.spec, cand_dag);
                        int new_total = static_cast<int>(pruned.size());
                        if (new_total < cur_ops) {
                            best_q_ops = new_total - static_cast<int>(kept_steps.size());
                            best_q_steps = std::move(pruned);
                        }
                    }
                }

                if (!best_q_steps.empty()) {
                    SchedOutcome so = schedule_and_verify_dag(
                        pz, best_q_steps, false, seed + 200000ULL + static_cast<uint64_t>(stats.quads_tested));
                    if (so.valid && so.length < cur_ops) {
                        int delta = cur_ops - so.length;
                        cur_ops = so.length;
                        cur_peak = so.peak_live_regs;
                        lift_program_to_steps(pz.spec, so.program, cur_steps);
                        detail::build_dag_cones(pz.spec, cur_steps, cones);
                        ++stats.quad_wins;
                        stats.quad_ops_saved += delta;
                        improved_this_sweep = true;

                        if (so.length < best_out.length ||
                            (so.length == best_out.length && so.peak_live_regs < best_out.peak_live_regs)) {
                            best_out = so;
                            stats.best_ops = best_out.length;
                            stats.best_peak = best_out.peak_live_regs;
                        }
                        break;
                    }
                }
            }
        }

        if (improved_this_sweep) continue;

        // ------------------------------------------------------------------
        // Phase 4: Lateral basin hop if no strict win this sweep
        // ------------------------------------------------------------------
        if (has_lateral && !lateral_candidate_dag.empty()) {
            cur_steps = std::move(lateral_candidate_dag);
            cur_peak = lateral_peak;
            detail::build_dag_cones(pz.spec, cur_steps, cones);
            ++stats.lateral_hops;
        } else {
            break;  // Local optimum reached with no lateral moves left
        }
    }

    // Final thorough reg_sched compaction on best program (can shave peak_live_regs or 1-2 cross-recipe ops)
    {
        std::vector<RecipeStep> bsteps;
        if (lift_program_to_steps(pz.spec, best_out.program, bsteps)) {
            SchedOutcome fin = schedule_and_verify_dag(pz, bsteps, true, seed + 999999ULL);
            if (fin.valid &&
                (fin.length < best_out.length ||
                 (fin.length == best_out.length && fin.peak_live_regs < best_out.peak_live_regs))) {
                best_out = fin;
                stats.best_ops = best_out.length;
                stats.best_peak = best_out.peak_live_regs;
            }
        }
    }

    stats.elapsed_sec = elapsed();
    return best_out;
}

}  // namespace cf_pairhub
