#pragma once

// Non-Monotone Whole-DAG Simulated Annealing + Matched Strictly-Monotone Greedy Control.
// Runs multi-replica OpenMP chains (4 parallel threads per puzzle) with:
//   - Geometric cooling + periodic reheating + adaptive temperature boost on stalls
//   - Energy E(G) = |C| + lambda_over * max(0, peak - R) + lambda_soft * max(0, peak - (R-3)) + eps * steps_at_peak
//   - Soft register-cap excursions (peak up to R + 6) + Tier-2 rescue when beating best_valid_ops
//   - Detailed per-move (M1..M4) attribution, uphill-cascade tracking, and strict __int128 verification.

#include "dag.hpp"
#include "io.hpp"
#include "moves.hpp"
#include "scheduler.hpp"
#include "synth.hpp"
#include "types.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace dag_sa {

struct SaConfig {
    bool monotone = false;          // false = Arm A (Non-Monotone SA); true = Arm B (Strictly Monotone, T=0)
    bool cold_start = false;        // true = Cold-to-Warm SA probe (starts from <=12-op minimal seed)
    double seconds = 180.0;
    int threads = 4;
    uint64_t seed = 42ULL;

    // Energy hyperparameters (Arm A)
    double lambda_over = 2.0;       // penalty per register over R=48
    double lambda_soft = 0.08;      // gentle penalty per register in [46..48]
    int max_soft_over = 8;          // allow temporary excursions up to R + 8 = 56 regs
    double t_min = 0.06;
    double t_max = 2.10;
    double reheat_period_sec = 20.0;
};

struct MoveStats {
    uint64_t proposals = 0;
    uint64_t valid_cands = 0;
    uint64_t accepted = 0;
    uint64_t accepted_uphill = 0;
    uint64_t best_improvements = 0;
    int64_t ops_saved_at_best = 0;
};

struct RunResult {
    std::string puzzle_id;
    std::string mode_name;
    int init_ops = 0;
    int init_peak = 0;
    int init_shared_ops = 0;
    int best_ops = 0;
    int best_peak = 0;
    int best_shared_ops = 0;
    double elapsed_sec = 0.0;

    uint64_t total_steps = 0;
    uint64_t total_accepted = 0;
    uint64_t total_uphill = 0;
    uint64_t uphill_cascades = 0;      // new valid records discovered after an uphill excursion!
    uint64_t soft_cap_excursions = 0;  // accepted states with peak > R
    uint64_t tier2_rescues = 0;        // new valid records rescued from peak > R via Tier-2
    uint64_t reheats = 0;
    std::array<MoveStats, 4> move_stats{};

    VerifiedProgram best_verified;
};

inline double compute_energy(
    int ops,
    const LiveEval& ev,
    int R,
    const SaConfig& cfg) noexcept {
    const int over = std::max(0, ev.peak - R);
    const int soft = std::max(0, ev.peak - (R - 3));
    return static_cast<double>(ops)
           + cfg.lambda_over * static_cast<double>(over)
           + cfg.lambda_soft * static_cast<double>(soft)
           + 0.0005 * static_cast<double>(ev.steps_at_peak);
}

inline RunResult run_dag_sa_lns(
    const PuzzleData& pz,
    const std::string& init_prog_json,
    const SaConfig& cfg) {
    using Clock = std::chrono::steady_clock;
    const auto t_start = Clock::now();

    RunResult res;
    res.puzzle_id = pz.id;
    res.mode_name = cfg.cold_start ? "cold_sa" : (cfg.monotone ? "monotone" : "sa");

    const int R = pz.num_registers;

    // 1. Establish initial DagState & verified baseline program
    DagState init_dag;
    VerifiedProgram global_best_vp;
    DagState global_best_dag;
    LiveEval global_best_ev;

    FastRng init_rng(cfg.seed ^ 0x517cc1b727220a95ULL);

    if (cfg.cold_start) {
        init_dag = build_cold_seed_dag(pz, init_rng);
        LiveEval ev = fast_schedule(init_dag, R, init_rng, true);
        RescueOutcome ro = rescue_to_reg_cap(pz, init_dag, ev, 4096, init_rng);
        if (!ro.rescued) {
            // Fallback: use reg_sched with up to 4 recomps for initial valid baseline
            reg_sched::ScheduleOptions opts;
            opts.mode = reg_sched::Mode::Thorough;
            opts.target_registers = R;
            opts.allow_cross_recipes = true;
            opts.max_recomputations = 4;
            opts.time_budget_ms = 500.0;
            opts.seed = init_rng.next_u64();
            auto sr = reg_sched::schedule_value_set(pz.sched_spec, init_dag.all_values(), opts);
            if (sr.feasible && sr.verified) {
                ro.verified = dual_verify(pz, from_rs_program(sr.program));
                ro.rescued = ro.verified.valid;
            }
        }
        if (!ev.topo_order.empty() && init_dag.reorder_by_topo(pz, ev.topo_order)) {
            std::iota(ev.topo_order.begin(), ev.topo_order.end(), init_dag.num_starts);
        }
        global_best_vp = ro.verified;
        global_best_dag = init_dag;
        global_best_ev = ev;
        res.init_ops = ro.rescued ? ro.verified.ops : init_dag.num_ops();
        res.init_peak = ro.rescued ? ro.verified.peak_live : ev.peak;
        res.init_shared_ops = init_dag.count_shared_ops();
    } else {
        std::vector<santa2026::Instruction> init_prog;
        std::string perr;
        if (!santa2026::parse_program_json(init_prog_json, init_prog, perr)) {
            res.best_verified.error = "Failed to parse init program: " + perr;
            return res;
        }
        global_best_vp = dual_verify(pz, init_prog);
        if (!global_best_vp.valid) {
            res.best_verified.error = "Init program invalid: " + global_best_vp.error;
            return res;
        }
        std::string lerr;
        if (!DagState::from_program(pz, init_prog, init_dag, &lerr)) {
            res.best_verified.error = "Failed to lift init program: " + lerr;
            return res;
        }
        global_best_dag = init_dag;
        global_best_ev = fast_schedule(init_dag, R, init_rng, true);
        res.init_ops = global_best_vp.ops;
        res.init_peak = global_best_vp.peak_live;
        res.init_shared_ops = init_dag.count_shared_ops();

        // Check if deduplicated SSA lifting already yielded a shorter <=R-reg program!
        if (init_dag.num_ops() < global_best_vp.ops) {
            RescueOutcome ro = rescue_to_reg_cap(pz, init_dag, global_best_ev, global_best_vp.ops - 1, init_rng);
            if (ro.rescued && ro.verified.ops < global_best_vp.ops) {
                global_best_vp = std::move(ro.verified);
            }
        }
    }

    std::mutex best_mtx;
    std::atomic<int> shared_best_ops{global_best_vp.valid ? global_best_vp.ops : 4096};
    std::atomic<int> shared_best_peak{global_best_vp.valid ? global_best_vp.peak_live : 999};

    const int num_threads = std::max(1, cfg.threads);
    struct ThreadCounters {
        uint64_t steps = 0;
        uint64_t accepted = 0;
        uint64_t uphill = 0;
        uint64_t uphill_cascades = 0;
        uint64_t soft_cap_excursions = 0;
        uint64_t tier2_rescues = 0;
        uint64_t reheats = 0;
        std::array<MoveStats, 4> ms{};
    };
    std::vector<ThreadCounters> tc(static_cast<std::size_t>(num_threads));

    // Per-replica temperature ladder (parallel tempering diversity across 4 threads!)
    static constexpr std::array<double, 4> kTempMult{0.45, 0.85, 1.35, 1.90};

    #pragma omp parallel num_threads(num_threads)
    {
        int tid = 0;
        #ifdef _OPENMP
        tid = omp_get_thread_num();
        #endif
        FastRng rng(splitmix64(cfg.seed + static_cast<uint64_t>(tid) * 0x9e3779b97f4a7c15ULL + 17ULL));
        MoveWorkspace ws;
        auto& cnt = tc[static_cast<std::size_t>(tid)];

        DagState cur = cfg.cold_start ? build_cold_seed_dag(pz, rng) : init_dag;
        LiveEval cur_ev = fast_schedule(cur, R, rng, true);
        double cur_E = compute_energy(cur.num_ops(), cur_ev, R, cfg);

        // Track whether this chain recently climbed uphill (or holds a speculative M3 node)
        int steps_since_uphill = 1000000;
        int steps_since_best = 0;
        double last_reheat_sec = 0.0;
        double adaptive_mult = 1.0;

        const double t_mult = kTempMult[static_cast<std::size_t>(tid % 4)];

        while (true) {
            const double elapsed = std::chrono::duration<double>(Clock::now() - t_start).count();
            if (elapsed >= cfg.seconds) break;

            // Compute current temperature (Arm B strictly T = 0)
            double T = 0.0;
            if (!cfg.monotone) {
                const double cycle_t = std::fmod(elapsed, cfg.reheat_period_sec) / cfg.reheat_period_sec;
                const double global_decay = std::max(0.25, 1.0 - 0.65 * (elapsed / std::max(1.0, cfg.seconds)));
                const double t_hi = cfg.t_max * t_mult * global_decay * adaptive_mult;
                const double t_lo = cfg.t_min * std::max(0.6, t_mult * 0.7);
                T = t_hi * std::pow(t_lo / std::max(t_lo + 1e-6, t_hi), cycle_t);

                // Periodic reheat & elite pull from global best
                if (elapsed - last_reheat_sec >= cfg.reheat_period_sec) {
                    last_reheat_sec = elapsed;
                    ++cnt.reheats;
                    if (steps_since_best > 40) {
                        adaptive_mult = std::min(2.0, adaptive_mult * 1.15);
                    } else {
                        adaptive_mult = std::max(0.85, adaptive_mult * 0.92);
                    }
                    // 50% chance to sync back to global best DAG on reheat (preserving exploration!)
                    if (rng.next_int(2) == 0) {
                        std::lock_guard<std::mutex> lk(best_mtx);
                        cur = global_best_dag;
                        cur_ev = global_best_ev;
                        cur_E = compute_energy(cur.num_ops(), cur_ev, R, cfg);
                        steps_since_uphill = 1000000;
                    }
                }
            } else {
                // Arm B periodic sync to global best so all 4 greedy chains benefit equally from elite sharing!
                if ((cnt.steps & 63ULL) == 63ULL) {
                    const int gb = shared_best_ops.load(std::memory_order_relaxed);
                    if (gb < cur.num_ops()) {
                        std::lock_guard<std::mutex> lk(best_mtx);
                        if (global_best_dag.num_ops() < cur.num_ops()) {
                            cur = global_best_dag;
                            cur_ev = global_best_ev;
                            cur_E = compute_energy(cur.num_ops(), cur_ev, R, cfg);
                        }
                    }
                }
            }

            // Pick move operator: M1 (28%), M2 (38%), M3 (14%), M4 (20%)
            const int r_mv = rng.next_int(100);
            MoveKind mk = MoveKind::M2_ClusterRR;
            if (r_mv < 28) mk = MoveKind::M1_HubSwap;
            else if (r_mv < 66) mk = MoveKind::M2_ClusterRR;
            else if (r_mv < 80) mk = MoveKind::M3_SpecInsert;
            else mk = MoveKind::M4_ChainDiv;

            const int m_idx = static_cast<int>(mk);
            ++cnt.steps;
            ++cnt.ms[static_cast<std::size_t>(m_idx)].proposals;

            DagState cand;
            bool ok = false;
            switch (mk) {
                case MoveKind::M1_HubSwap:
                    ok = propose_m1_shared_hub_swap(pz, cur, cur_ev, T, rng, ws, cand);
                    break;
                case MoveKind::M2_ClusterRR:
                    ok = propose_m2_cluster_ruin_recreate(pz, cur, cur_ev, T, rng, ws, cand);
                    break;
                case MoveKind::M3_SpecInsert:
                    ok = propose_m3_speculative_insert(pz, cur, cur_ev, T, rng, ws, cand);
                    break;
                case MoveKind::M4_ChainDiv:
                    ok = propose_m4_target_chain_exact_div(pz, cur, cur_ev, T, rng, ws, cand);
                    break;
                default:
                    break;
            }
            if (!ok || !cand.all_targets_covered(pz)) {
                ++steps_since_best;
                continue;
            }

            ++cnt.ms[static_cast<std::size_t>(m_idx)].valid_cands;

            // Fast Tier-1 peak evaluation
            const int cand_ops = cand.num_ops();
            const int cur_ops = cur.num_ops();
            const int delta_ops = cand_ops - cur_ops;

            // Quick reject huge blowups (> +6 ops) before spending scheduler time
            if (cfg.monotone && delta_ops > 0) {
                ++steps_since_best;
                continue;
            }
            if (!cfg.monotone && delta_ops > 5) {
                ++steps_since_best;
                continue;
            }

            LiveEval cand_ev = fast_schedule(cand, R, rng, true);

            // Hard peak cap check
            if (cfg.monotone) {
                if (cand_ev.peak > R) {
                    ++steps_since_best;
                    continue;
                }
            } else {
                if (cand_ev.peak > R + cfg.max_soft_over) {
                    ++steps_since_best;
                    continue;
                }
            }

            const double cand_E = compute_energy(cand_ops, cand_ev, R, cfg);
            const double dE = cand_E - cur_E;

            // Acceptance decision
            bool accept = false;
            bool is_uphill = false;
            if (cfg.monotone) {
                // Strictly monotone greedy: accept ONLY strictly lower ops, or same ops with strictly lower peak/steps!
                if (cand_ops < cur_ops) {
                    accept = true;
                } else if (cand_ops == cur_ops &&
                           (cand_ev.peak < cur_ev.peak ||
                            (cand_ev.peak == cur_ev.peak && cand_ev.steps_at_peak < cur_ev.steps_at_peak))) {
                    accept = true;
                }
            } else {
                if (dE <= 0.0) {
                    accept = true;
                    is_uphill = (delta_ops > 0);
                } else if (T > 1e-6 && delta_ops <= 4) {
                    const double prob = std::exp(-dE / T);
                    if (rng.next_double() < prob) {
                        accept = true;
                        is_uphill = true;
                    }
                }
            }

            if (accept) {
                ++cnt.accepted;
                ++cnt.ms[static_cast<std::size_t>(m_idx)].accepted;
                if (is_uphill) {
                    ++cnt.uphill;
                    ++cnt.ms[static_cast<std::size_t>(m_idx)].accepted_uphill;
                    steps_since_uphill = 0;
                } else {
                    if (steps_since_uphill < 1000000) ++steps_since_uphill;
                }
                if (cand_ev.peak > R) {
                    ++cnt.soft_cap_excursions;
                }

                // Tick down speculative pins, clean expired unused pins, and eliminate any redundant shared nodes!
                cand.decay_pins();
                bool topo_stale = false;
                if (mk != MoveKind::M3_SpecInsert) {
                    if (cand.prune_dead(pz, true) > 0) topo_stale = true;
                    if (cand.num_ops() <= cur_ops + 1) {
                        if (cand.try_eliminate_redundant_nodes(pz) > 0) topo_stale = true;
                    }
                }
                if (topo_stale) {
                    cand_ev = fast_schedule(cand, R, rng, true);
                }

                // Reorder DAG into its best low-peak topological schedule so subsequent moves inherit pk <= 48!
                if (cand.reorder_by_topo(pz, cand_ev.topo_order)) {
                    std::iota(cand_ev.topo_order.begin(), cand_ev.topo_order.end(), cand.num_starts);
                }

                cur = std::move(cand);
                cur_ev = std::move(cand_ev);
                cur_E = compute_energy(cur.num_ops(), cur_ev, R, cfg);

                // Check if this state (after full DCE without pins!) can beat global_best!
                DagState clean = cur;
                clean.prune_dead(pz, false);
                const int clean_ops = clean.num_ops();
                const int g_ops = shared_best_ops.load(std::memory_order_relaxed);
                const int g_pk = shared_best_peak.load(std::memory_order_relaxed);

                if (clean_ops < g_ops || (clean_ops == g_ops && cur_ev.peak < g_pk)) {
                    LiveEval clean_ev = (clean_ops == cur.num_ops()) ? cur_ev : fast_schedule(clean, R, rng, true);
                    const int max_allowed = (clean_ops < g_ops) ? (g_ops - 1) : g_ops;
                    RescueOutcome ro = rescue_to_reg_cap(pz, clean, clean_ev, max_allowed, rng);
                    if (ro.rescued && ro.verified.valid) {
                        std::lock_guard<std::mutex> lk(best_mtx);
                        const bool strictly_shorter =
                            !global_best_vp.valid || (ro.verified.ops < global_best_vp.ops);
                        const bool better_peak_tie =
                            global_best_vp.valid &&
                            (ro.verified.ops == global_best_vp.ops) &&
                            (ro.verified.peak_live < global_best_vp.peak_live);

                        if (strictly_shorter || better_peak_tie) {
                            const int prev_ops = global_best_vp.valid ? global_best_vp.ops : res.init_ops;
                            if (strictly_shorter) {
                                const int saved = prev_ops - ro.verified.ops;
                                ++cnt.ms[static_cast<std::size_t>(m_idx)].best_improvements;
                                cnt.ms[static_cast<std::size_t>(m_idx)].ops_saved_at_best += saved;
                                if (steps_since_uphill <= 30 || clean.count_adopted_speculative() > 0) {
                                    ++cnt.uphill_cascades;
                                }
                                if (clean_ev.peak > R && ro.rescued_by >= 2) {
                                    ++cnt.tier2_rescues;
                                }
                                steps_since_best = 0;
                            }
                            global_best_vp = std::move(ro.verified);
                            // Re-lift rescued program so global_best_dag matches exact best valid program!
                            DagState lifted;
                            if (DagState::from_program(pz, global_best_vp.program, lifted)) {
                                global_best_dag = std::move(lifted);
                                global_best_ev = fast_schedule(global_best_dag, R, rng, true);
                            } else {
                                global_best_dag = clean;
                                global_best_ev = clean_ev;
                            }
                            shared_best_ops.store(global_best_vp.ops, std::memory_order_relaxed);
                            shared_best_peak.store(global_best_vp.peak_live, std::memory_order_relaxed);
                        }
                    }
                }
            } else {
                ++steps_since_best;
            }
        }
    }

    // Aggregate telemetry across all threads
    for (int t = 0; t < num_threads; ++t) {
        const auto& c = tc[static_cast<std::size_t>(t)];
        res.total_steps += c.steps;
        res.total_accepted += c.accepted;
        res.total_uphill += c.uphill;
        res.uphill_cascades += c.uphill_cascades;
        res.soft_cap_excursions += c.soft_cap_excursions;
        res.tier2_rescues += c.tier2_rescues;
        res.reheats += c.reheats;
        for (int m = 0; m < 4; ++m) {
            res.move_stats[static_cast<std::size_t>(m)].proposals += c.ms[static_cast<std::size_t>(m)].proposals;
            res.move_stats[static_cast<std::size_t>(m)].valid_cands += c.ms[static_cast<std::size_t>(m)].valid_cands;
            res.move_stats[static_cast<std::size_t>(m)].accepted += c.ms[static_cast<std::size_t>(m)].accepted;
            res.move_stats[static_cast<std::size_t>(m)].accepted_uphill += c.ms[static_cast<std::size_t>(m)].accepted_uphill;
            res.move_stats[static_cast<std::size_t>(m)].best_improvements += c.ms[static_cast<std::size_t>(m)].best_improvements;
            res.move_stats[static_cast<std::size_t>(m)].ops_saved_at_best += c.ms[static_cast<std::size_t>(m)].ops_saved_at_best;
        }
    }

    res.elapsed_sec = std::chrono::duration<double>(Clock::now() - t_start).count();
    res.best_verified = std::move(global_best_vp);
    res.best_ops = res.best_verified.ops;
    res.best_peak = res.best_verified.peak_live;
    res.best_shared_ops = global_best_dag.count_shared_ops();
    return res;
}

}  // namespace dag_sa
