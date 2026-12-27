#pragma once

// Clean-room C++20 Wave 45B SM-Hub-LNS Engine: iterated Multi-Target Rip +
// Mode 2B DCE-First + Algebraic Anchor + Beam Re-Synthesis LNS with immediate
// strict-improvement acceptance, OpenMP-parallel across rip attempts.

#include <atomic>
#include <chrono>
#include <cstdint>
#include <random>
#include <utility>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

#include "sm_algebra.hpp"
#include "sm_arith.hpp"
#include "sm_beam.hpp"
#include "sm_dag.hpp"
#include "sm_matcher.hpp"
#include "verifier.hpp"

namespace sm_hub {

struct EngineConfig {
    double seconds = 90.0;       // LNS time budget per puzzle
    int threads = 4;             // OpenMP threads (<= 0 => auto)
    int beam_width = 48;
    int max_recipe_ops = 6;
    int attempts_per_round = 8;  // rip attempts per LNS round (rotating rip kinds)
    int k_cap = 28;              // curated |K| for exact D2(K)
    std::size_t d2_cap = 90000U;
    uint64_t seed = 42ULL;
};

struct EngineReport {
    int rip_attempts[3] = {0, 0, 0};   // by RipKind (hub_cluster, worst_cone, macro_suffix)
    int rip_completes[3] = {0, 0, 0};   // beam rebuilt all ripped targets within budget
    int rip_accepts[3] = {0, 0, 0};     // strict improvements accepted
    uint64_t anchors_discovered = 0;
    uint64_t anchor_wins = 0;           // accepted candidates that used an anchor state
    uint64_t beam_completes = 0;
    uint64_t pack_fails = 0;
    int rounds = 0;
    int improves = 0;
    double elapsed = 0.0;
};

// Runs SM-Hub-LNS on one puzzle starting from a verified Head program.
// Returns true with the best (possibly unchanged) verified program in best_out.
inline bool run_sm_hub_lns(
    const santa2026::Puzzle& puzzle,
    const std::vector<santa2026::Instruction>& head_prog,
    const EngineConfig& cfg_in,
    std::vector<santa2026::Instruction>& best_out,
    santa2026::VerifyResult& best_vr_out,
    EngineReport& rep) {
    rep = EngineReport{};

    santa2026::VerifyResult head_vr = santa2026::verify_program(puzzle, head_prog, true);
    if (!head_vr.valid) return false;
    std::vector<santa2026::Instruction> best = head_prog;
    santa2026::VerifyResult best_vr = head_vr;

    ValueDag dag;
    if (!build_value_dag(puzzle, best, dag)) return false;

    EngineConfig cfg = cfg_in;
    int nthreads = cfg.threads;
#ifdef _OPENMP
    if (nthreads <= 0) nthreads = omp_get_max_threads();
#else
    if (nthreads <= 0) nthreads = 1;
#endif
    if (nthreads < 1) nthreads = 1;

    const auto t0 = std::chrono::steady_clock::now();
    uint64_t round = 0ULL;

    while (true) {
        const double el =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (el >= cfg.seconds) break;
        ++round;

        const ValueDag dag_snap = dag;
        santa2026::VerifyResult cur_best_vr = best_vr;
        std::vector<santa2026::Instruction> cur_best = best;
        std::atomic<bool> improved(false);

        const int attempts = std::max(1, cfg.attempts_per_round);
        std::vector<int> att_kind(static_cast<std::size_t>(attempts), 0);
        std::vector<int> att_result(static_cast<std::size_t>(attempts), 0);  // 0 none, 1 complete, 2 accepted
        std::vector<int> att_anchorwin(static_cast<std::size_t>(attempts), 0);
        std::vector<uint64_t> att_anchor_disc(static_cast<std::size_t>(attempts), 0ULL);
        std::vector<int> att_packfail(static_cast<std::size_t>(attempts), 0);

#pragma omp parallel for schedule(dynamic, 1) num_threads(nthreads)
        for (int att = 0; att < attempts; ++att) {
            const double el2 =
                std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            if (el2 >= cfg.seconds) continue;

            const int ksel = att % 3;
            att_kind[static_cast<std::size_t>(att)] = ksel;
            std::mt19937_64 rng(cfg.seed + round * 1000003ULL +
                                static_cast<uint64_t>(att) * 7919ULL + 13ULL);

            RipProposal prop;
            bool ok = false;
            if (ksel == 0) {
                ok = propose_hub_cluster_rip(dag_snap, rng, prop);
            } else if (ksel == 1) {
                ok = propose_worst_cone_rip(dag_snap, rng, prop);
            } else {
                ok = propose_macro_suffix_rip(dag_snap, rng, prop);
            }
            if (!ok || prop.freed_ops < 2) continue;

            const int budget = prop.freed_ops - 1;
            const KeptDag kept = dce_rip_targets(dag_snap, prop.rip_mask);
            if (kept.ripped_targets.empty()) continue;

            ExactPoolIndex idx;
            idx.build(kept.kept_values, kept.ripped_targets, {}, dag_snap.limit,
                      static_cast<std::size_t>(cfg.k_cap), cfg.d2_cap, true);

            uint64_t anchor_disc = 0ULL;
            const std::vector<AlgebraicAnchor> anchors =
                discover_algebraic_anchors(idx, kept.ripped_targets, 5U, 3, &anchor_disc);
            att_anchor_disc[static_cast<std::size_t>(att)] = anchor_disc;

            BeamConfig bcfg{};
            bcfg.beam_width = cfg.beam_width;
            bcfg.max_recipe_ops = cfg.max_recipe_ops;
            bcfg.budget_ops = budget;
            BeamStats bstats{};
            const BeamResult br =
                run_multi_target_beam(idx, anchors, kept.ripped_targets, bcfg, rng, &bstats);
            if (!br.complete || br.ops_used > budget) continue;
            att_result[static_cast<std::size_t>(att)] = 1;

            std::vector<santa2026::Instruction> cand;
            santa2026::VerifyResult cvr;
            if (!pack_dag_with_steps(puzzle, kept, br.steps, rng(), cand, cvr)) {
                att_packfail[static_cast<std::size_t>(att)] = 1;
                continue;
            }

#pragma omp critical(sm_hub_best_update)
            {
                if (cvr.valid &&
                    (cvr.length < cur_best_vr.length ||
                     (cvr.length == cur_best_vr.length &&
                      cvr.peak_live_regs < cur_best_vr.peak_live_regs))) {
                    cur_best_vr = cvr;
                    cur_best = cand;
                    improved.store(true);
                    att_result[static_cast<std::size_t>(att)] = 2;
                    if (br.anchors_committed > 0) {
                        att_anchorwin[static_cast<std::size_t>(att)] = 1;
                    }
                }
            }
        }

        for (int att = 0; att < attempts; ++att) {
            const std::size_t u = static_cast<std::size_t>(att);
            rep.rip_attempts[att_kind[u]] += 1;
            if (att_result[u] >= 1) {
                rep.rip_completes[att_kind[u]] += 1;
                rep.beam_completes += 1ULL;
            }
            if (att_result[u] >= 2) rep.rip_accepts[att_kind[u]] += 1;
            if (att_anchorwin[u] != 0) rep.anchor_wins += 1ULL;
            if (att_packfail[u] != 0) rep.pack_fails += 1ULL;
            rep.anchors_discovered += att_anchor_disc[u];
        }
        rep.rounds += 1;

        if (improved.load()) {
            best = cur_best;
            best_vr = cur_best_vr;
            rep.improves += 1;
            ValueDag nd;
            if (!build_value_dag(puzzle, best, nd)) break;
            dag = std::move(nd);
        }
    }

    best_out = std::move(best);
    best_vr_out = best_vr;
    rep.elapsed =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return best_vr.valid;
}

}  // namespace sm_hub
