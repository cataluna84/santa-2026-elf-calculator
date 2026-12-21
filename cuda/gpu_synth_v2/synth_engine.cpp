#include "synth_engine.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>
#include <unordered_set>

#include "bank_gen.hpp"
#include "compiler.hpp"

namespace gpu_synth_v2 {

namespace {

struct EliteRollout {
    Bank init_bank;
    BankFamily family = BANK_HALF_WIDTH;
    RollingParams params;
    int length = 1000000;
    int peak_live_regs = 99;
    std::vector<int> init_bank_utility;
    std::vector<std::vector<std::tuple<uint64_t, uint64_t, uint8_t, uint64_t>>> top_shared_chains;
    std::vector<santa2026::Instruction> program;
};

double bank_jaccard(const Bank& a, const Bank& b) {
    std::unordered_set<uint64_t> sa(a.vals.begin(), a.vals.end());
    int inter = 0;
    for (uint64_t v : b.vals) {
        if (sa.count(v)) ++inter;
    }
    int uni = static_cast<int>(sa.size()) + b.size() - inter;
    return (uni > 0) ? (static_cast<double>(inter) / static_cast<double>(uni)) : 1.0;
}

bool programs_equal(
    const std::vector<santa2026::Instruction>& a,
    const std::vector<santa2026::Instruction>& b) {
    if (a.size() != b.size()) return false;
    for (size_t k = 0; k < a.size(); ++k) {
        if (a[k].op != b[k].op || a[k].i != b[k].i || a[k].j != b[k].j || a[k].d != b[k].d) {
            return false;
        }
    }
    return true;
}

bool elite_better(const EliteRollout& x, const EliteRollout& y, int peak_cap) {
    bool x_ok = (x.peak_live_regs <= peak_cap);
    bool y_ok = (y.peak_live_regs <= peak_cap);
    if (x_ok != y_ok) return x_ok;
    if (x.length != y.length) return x.length < y.length;
    return x.peak_live_regs < y.peak_live_regs;
}

void insert_elite(std::vector<EliteRollout>& elites, EliteRollout&& cand, size_t max_elites, int peak_cap) {
    for (auto& e : elites) {
        if (bank_jaccard(e.init_bank, cand.init_bank) > 0.88 &&
            e.params.batch_k == cand.params.batch_k &&
            e.params.k_live == cand.params.k_live) {
            if (elite_better(cand, e, peak_cap)) {
                e = std::move(cand);
                std::sort(elites.begin(), elites.end(),
                          [peak_cap](const EliteRollout& x, const EliteRollout& y) {
                              return elite_better(x, y, peak_cap);
                          });
            }
            return;
        }
    }
    elites.push_back(std::move(cand));
    std::sort(elites.begin(), elites.end(),
              [peak_cap](const EliteRollout& x, const EliteRollout& y) {
                  return elite_better(x, y, peak_cap);
              });
    if (elites.size() > max_elites) elites.resize(max_elites);
}

}  // namespace

SynthEngine::SynthEngine(const SynthConfig& cfg)
    : cfg_(cfg),
      oracle_(OracleConfig{
          cfg.bloom_mb,
          cfg.max_d2,
          cfg.gpu_id,
          cfg.enable_p3a,
          cfg.enable_p3b,
          cfg.enable_p3c,
          cfg.enable_bilin_peel}) {}

PuzzleResult SynthEngine::solve_puzzle(const santa2026::Puzzle& puzzle) {
    using Clock = std::chrono::steady_clock;
    auto t_start = Clock::now();

    PuzzleResult res;
    res.id = puzzle.id;

    std::vector<uint64_t> starts;
    std::unordered_set<uint64_t> start_set;
    for (int64_t s : puzzle.starting_values) {
        uint64_t u = static_cast<uint64_t>(s);
        if (!start_set.count(u)) {
            start_set.insert(u);
            starts.push_back(u);
        }
    }

    std::vector<uint64_t> targets;
    {
        std::unordered_set<uint64_t> seen;
        for (int64_t tv : puzzle.targets) {
            uint64_t u = static_cast<uint64_t>(tv);
            if (!start_set.count(u) && !seen.count(u)) {
                seen.insert(u);
                targets.push_back(u);
            }
        }
        std::sort(targets.begin(), targets.end());
    }

    res.n_targets = static_cast<int>(targets.size());
    if (targets.empty()) {
        res.valid = true;
        res.length = 0;
        res.peak_live_regs = 0;
        res.elite_programs.emplace_back();
        res.elite_lengths.push_back(0);
        res.elite_peaks.push_back(0);
        return res;
    }

    const uint64_t limit = static_cast<uint64_t>(puzzle.value_limit);
    const uint64_t max_t = targets.back();
    res.target_bits = bit_width64(max_t);

    // Compute exact sqrt(median target) and sqrt(median adjacent gap) for scale-tuned half-width banks.
    const uint64_t med_t = targets[targets.size() / 2];
    const double median_sqrt_log2 = 0.5 * std::log2(std::max<double>(4.0, static_cast<double>(med_t)));
    double gap_sqrt_log2 = std::max(4.0, median_sqrt_log2 - 2.5);
    if (targets.size() >= 2) {
        std::vector<uint64_t> gaps;
        gaps.reserve(targets.size() - 1);
        for (size_t i = 1; i < targets.size(); ++i) {
            if (targets[i] > targets[i - 1]) gaps.push_back(targets[i] - targets[i - 1]);
        }
        if (!gaps.empty()) {
            std::sort(gaps.begin(), gaps.end());
            uint64_t med_gap = gaps[gaps.size() / 2];
            gap_sqrt_log2 = 0.5 * std::log2(std::max<double>(4.0, static_cast<double>(med_gap)));
        }
    }

    const int peak_cap = (puzzle.registers >= 48) ? 44 : puzzle.registers;
    int init_min_b = 0, init_max_b = 0;
    double base_max_log2 = 30.0;
    recommend_bank_bounds(res.n_targets, static_cast<int>(starts.size()), max_t, limit,
                          puzzle.registers, init_min_b, init_max_b, base_max_log2);
    if (cfg_.min_bank > 0) {
        init_min_b = std::min(puzzle.registers - 7, std::max(static_cast<int>(starts.size()) + 1, cfg_.min_bank));
    }
    if (cfg_.max_bank > 0) {
        init_max_b = std::min(puzzle.registers - 7, std::max(init_min_b, cfg_.max_bank));
    }

    uint64_t pseed = cfg_.seed ^ 0x517cc1b727220a95ULL;
    for (char c : puzzle.id) pseed = splitmix64(pseed ^ static_cast<uint64_t>(static_cast<unsigned char>(c)));
    std::mt19937_64 rng(pseed);

    const double total_budget = std::max(0.3, cfg_.seconds_per_puzzle);
    const double polish_reserve = std::min(1.8, total_budget * 0.10);
    const double search_budget = std::max(0.2, total_budget - polish_reserve);
    const double explore_budget = search_budget * 0.24;

    std::vector<EliteRollout> elites;
    const size_t want_k = static_cast<size_t>(std::max(1, cfg_.top_k));
    const size_t kMaxElites = std::max<size_t>(8, want_k * 2);

    RollingRolloutResult best_roll;
    Bank best_init_bank;
    BankFamily best_family = BANK_HALF_WIDTH;
    int best_len = 1000000;
    int best_peak = 99;
    std::vector<santa2026::Instruction> best_prog;

    double sum_gpu_ms = 0.0, sum_clear_ms = 0.0, sum_build_ms = 0.0, sum_probe_ms = 0.0, sum_resolve_ms = 0.0;
    int total_gpu_evals = 0;

    auto elapsed_sec = [&]() {
        return std::chrono::duration<double>(Clock::now() - t_start).count();
    };

    auto sample_fresh = [&](int rollout_idx, Bank& out_bank, BankFamily& out_fam, RollingParams& out_rp) {
        BankScaleProfile prof;
        int span = std::max(1, init_max_b - init_min_b + 1);
        prof.target_size = (rollout_idx == 0)
            ? (init_min_b + (span * 2) / 3)
            : (init_min_b + static_cast<int>((static_cast<uint64_t>(rollout_idx) * 5ULL + (rng() % 3ULL)) %
                                             static_cast<uint64_t>(span)));
        prof.target_bits = res.target_bits;
        prof.median_sqrt_log2 = median_sqrt_log2;
        prof.gap_sqrt_log2 = gap_sqrt_log2;

        // Weight Half-Width + Sqrt-Anchor heavily on 45-60b puzzles; balanced on <=44b!
        uint64_t froll = (rollout_idx < 3) ? static_cast<uint64_t>(rollout_idx) : (rng() % 10ULL);
        if (rollout_idx < 3) {
            prof.family = (rollout_idx == 0) ? BANK_HALF_WIDTH
                         : (rollout_idx == 1) ? BANK_SQRT_ANCHOR
                                              : BANK_MULTI_SCALE;
        } else if (res.target_bits >= 46) {
            if (froll < 5ULL) prof.family = BANK_HALF_WIDTH;
            else if (froll < 8ULL) prof.family = BANK_SQRT_ANCHOR;
            else prof.family = BANK_MULTI_SCALE;
        } else {
            if (froll < 4ULL) prof.family = BANK_MULTI_SCALE;
            else if (froll < 8ULL) prof.family = BANK_HALF_WIDTH;
            else prof.family = BANK_SQRT_ANCHOR;
        }
        out_fam = prof.family;

        std::uniform_real_distribution<double> sm(0.84, 1.16);
        std::uniform_real_distribution<double> sf(0.20, 0.42);
        std::uniform_real_distribution<double> mf(0.28, 0.46);
        prof.max_log2_val = std::max(5.0, std::min(std::log2(static_cast<double>(limit)) * 0.58,
                                                   base_max_log2 * sm(rng)));
        prof.small_frac = sf(rng);
        prof.mid_frac = std::min(0.85 - prof.small_frac, mf(rng));
        prof.prefer_coprime = ((rollout_idx % 5) != 4);
        out_bank = generate_bank(starts, limit, prof, rng);

        // Full active bank density: k_live in [R-5, R-3] = [43..45] with 3..4 anchors -> 39..42 pure bank regs!
        // Peak <= 44 is enforced after prune_dead_instructions + reg_sched!
        out_rp.k_live = std::max(static_cast<int>(starts.size()) + 4, puzzle.registers - 5 + static_cast<int>(rng() % 3ULL));
        out_rp.max_anchors = 3 + static_cast<int>(rng() % 2ULL);  // 3..4 live target anchors
        int b_choices[5] = {2, 3, 4, 5, 3};
        out_rp.batch_k = b_choices[rollout_idx % 5];
        out_rp.refresh_per_round = 3 + static_cast<int>(rng() % 7ULL);
        out_rp.max_bank_log2 = prof.max_log2_val;
    };

    int rollout = 0;
    while (rollout == 0 || elapsed_sec() < search_budget) {
        Bank cand_bank;
        BankFamily cand_fam = BANK_HALF_WIDTH;
        RollingParams rp;
        double cur_t = elapsed_sec();

        if (rollout < 6 || cur_t < explore_budget || elites.empty()) {
            sample_fresh(rollout, cand_bank, cand_fam, rp);
        } else {
            // ~50% Evolutionary / Hill-Climbing Mutation + Crossover, ~50% Fresh Exploration!
            uint64_t roll = rng() % 100ULL;
            if (roll < 42ULL) {
                size_t i1 = rng() % elites.size();
                size_t i2 = rng() % elites.size();
                const auto& par = elites[std::min(i1, i2)];
                std::uniform_real_distribution<double> sm(0.90, 1.12);
                cand_bank = mutate_bank_v2(par.init_bank, par.init_bank_utility, par.top_shared_chains,
                                           limit, init_min_b, init_max_b, res.target_bits,
                                           base_max_log2 * sm(rng), rng);
                cand_fam = par.family;
                rp = par.params;
                if ((rng() % 3ULL) == 0ULL) {
                    rp.batch_k = std::max(1, std::min(6, rp.batch_k + static_cast<int>(rng() % 3ULL) - 1));
                }
                if ((rng() % 3ULL) == 0ULL) {
                    rp.k_live = std::max(puzzle.registers - 6, std::min(puzzle.registers - 3, rp.k_live + static_cast<int>(rng() % 3ULL) - 1));
                }
                if ((rng() % 3ULL) == 0ULL) {
                    rp.max_anchors = std::max(2, std::min(5, rp.max_anchors + static_cast<int>(rng() % 3ULL) - 1));
                }
                if ((rng() % 3ULL) == 0ULL) {
                    rp.refresh_per_round = std::max(2, std::min(12, rp.refresh_per_round + static_cast<int>(rng() % 5ULL) - 2));
                }
            } else if (roll < 55ULL && elites.size() >= 2) {
                size_t i1 = rng() % std::min<size_t>(elites.size(), 4);
                size_t i2 = rng() % elites.size();
                if (i1 == i2) i2 = (i2 + 1) % elites.size();
                cand_bank = crossover_banks(elites[i1].init_bank, elites[i2].init_bank,
                                            limit, init_min_b, init_max_b, res.target_bits,
                                            base_max_log2, rng);
                cand_fam = elites[i1].family;
                rp = elites[i1].params;
            } else {
                sample_fresh(rollout, cand_bank, cand_fam, rp);
            }
        }

        RollingRolloutResult rr = run_rolling_rollout(puzzle, cand_bank, targets, oracle_, rp, rng);
        total_gpu_evals += rr.rounds;
        sum_gpu_ms += rr.sum_gpu_ms;
        sum_clear_ms += rr.sum_clear_ms;
        sum_build_ms += rr.sum_build_ms;
        sum_probe_ms += rr.sum_probe_ms;
        sum_resolve_ms += rr.sum_resolve_ms;
        res.last_n_d1 = rr.last_n_d1;
        res.last_n_d2 = rr.last_n_d2;
        res.last_n_div_d2 = rr.last_n_div_d2;
        res.total_fp_rejected += rr.total_fp_rejected;
        res.total_bilin_raw_hits += rr.total_bilin_raw_hits;

        if (rr.valid) {
            int cur_len = rr.length;
            int cur_peak = rr.peak_live_regs;
            std::vector<santa2026::Instruction> cur_prog = rr.program;

            if (cur_len <= best_len + 4) {
                std::vector<santa2026::Instruction> comp_prog;
                int comp_peak = 99;
                if (compact_with_reg_sched(puzzle, cur_prog, /*thorough=*/false, rng(), comp_prog, comp_peak) &&
                    static_cast<int>(comp_prog.size()) < cur_len) {
                    cur_len = static_cast<int>(comp_prog.size());
                    cur_peak = comp_peak;
                    cur_prog = std::move(comp_prog);
                }
            }

            EliteRollout ee;
            ee.init_bank = cand_bank;
            ee.family = cand_fam;
            ee.params = rp;
            ee.length = cur_len;
            ee.peak_live_regs = cur_peak;
            ee.init_bank_utility = rr.init_bank_utility;
            ee.top_shared_chains = rr.top_shared_chains;
            ee.program = cur_prog;
            insert_elite(elites, std::move(ee), kMaxElites, peak_cap);

            bool better = (best_prog.empty()) ||
                          ((cur_peak <= peak_cap) != (best_peak <= peak_cap) ? (cur_peak <= peak_cap)
                           : (cur_len < best_len || (cur_len == best_len && cur_peak < best_peak)));
            if (better) {
                best_len = cur_len;
                best_peak = cur_peak;
                best_prog = std::move(cur_prog);
                best_roll = std::move(rr);
                best_init_bank = cand_bank;
                best_family = cand_fam;
                if (cfg_.verbose) {
                    std::fprintf(stderr,
                                 "[gpu_synth_v2] %s roll=%d (evals=%d) t=%.2fs BEST len=%d (%.2f/t) fam=%d B0=%d(k=%d,anc=%d,bk=%d) pk=%d share=%d bilin=%d t2t=%d(b=%d) fb=%d\n",
                                 puzzle.id.c_str(), rollout, total_gpu_evals, elapsed_sec(), best_len,
                                 static_cast<double>(best_len) / std::max(1, res.n_targets),
                                 static_cast<int>(best_family), best_init_bank.size(),
                                 rp.k_live, rp.max_anchors, rp.batch_k,
                                 best_peak, best_roll.sharing_saved_ops,
                                 best_roll.src_counts[SRC_BILIN_RES],
                                 best_roll.src_counts[SRC_T2T_ANCHOR], best_roll.t2t_bilin_targets,
                                 best_roll.fallback_targets);
                }
            }
        }
        ++rollout;
    }

    // Phase 3: Thorough reg_sched compaction (target_registers = 44) on top diverse elites!
    size_t n_pol = std::min<size_t>(elites.size(), std::max<size_t>(3, want_k));
    const double pol_deadline = total_budget + (want_k > 1 ? 1.5 : 0.5);
    for (size_t e = 0; e < n_pol; ++e) {
        if (e > 0 && elapsed_sec() >= pol_deadline) break;
        std::vector<santa2026::Instruction> comp_prog;
        int comp_peak = 99;
        if (compact_with_reg_sched(puzzle, elites[e].program, /*thorough=*/true, rng(), comp_prog, comp_peak)) {
            int clen = static_cast<int>(comp_prog.size());
            bool cur_ok = (elites[e].peak_live_regs <= peak_cap);
            bool new_ok = (comp_peak <= peak_cap);
            if ((new_ok && !cur_ok) ||
                (new_ok == cur_ok && (clen < elites[e].length ||
                                      (clen == elites[e].length && comp_peak < elites[e].peak_live_regs)))) {
                elites[e].length = clen;
                elites[e].peak_live_regs = comp_peak;
                elites[e].program = comp_prog;
            }
            if (comp_peak <= peak_cap && (clen < best_len || (clen == best_len && comp_peak < best_peak))) {
                best_len = clen;
                best_peak = comp_peak;
                best_prog = std::move(comp_prog);
            }
        }
    }

    struct VerifiedElite {
        int length = 0;
        int peak_live_regs = 0;
        std::vector<santa2026::Instruction> program;
    };
    std::vector<VerifiedElite> verified_cands;
    verified_cands.reserve(elites.size() + 1);

    auto try_add_verified = [&](const std::vector<santa2026::Instruction>& prog) {
        if (prog.empty()) return;
        auto vr = santa2026::verify_program(puzzle, prog, true);
        if (vr.valid && vr.peak_live_regs <= puzzle.registers) {
            verified_cands.push_back(VerifiedElite{vr.length, vr.peak_live_regs, prog});
        }
    };

    try_add_verified(best_prog);
    for (const auto& ee : elites) {
        try_add_verified(ee.program);
    }

    std::stable_sort(
        verified_cands.begin(), verified_cands.end(),
        [peak_cap](const VerifiedElite& x, const VerifiedElite& y) {
            bool x_ok = (x.peak_live_regs <= peak_cap);
            bool y_ok = (y.peak_live_regs <= peak_cap);
            if (x_ok != y_ok) return x_ok;
            if (x.length != y.length) return x.length < y.length;
            return x.peak_live_regs < y.peak_live_regs;
        });

    std::vector<VerifiedElite> distinct_elites;
    distinct_elites.reserve(want_k);
    for (auto& vc : verified_cands) {
        bool dup = false;
        for (const auto& kept : distinct_elites) {
            if (programs_equal(vc.program, kept.program)) {
                dup = true;
                break;
            }
        }
        if (!dup) {
            distinct_elites.push_back(std::move(vc));
            if (distinct_elites.size() >= want_k) break;
        }
    }

    if (!distinct_elites.empty()) {
        res.valid = true;
        res.length = distinct_elites[0].length;
        res.peak_live_regs = distinct_elites[0].peak_live_regs;
        res.best_bank_size = best_init_bank.size();
        res.best_used_bank_ops = best_roll.init_bank_ops;
        res.best_sharing_saved = best_roll.sharing_saved_ops;
        res.best_fallback_targets = best_roll.fallback_targets;
        res.best_t2t_bilin_targets = best_roll.t2t_bilin_targets;
        res.best_bank_family = static_cast<int>(best_family);
        res.best_src_counts = best_roll.src_counts;
        res.program = distinct_elites[0].program;
        res.elite_programs.reserve(distinct_elites.size());
        res.elite_lengths.reserve(distinct_elites.size());
        res.elite_peaks.reserve(distinct_elites.size());
        for (auto& de : distinct_elites) {
            res.elite_lengths.push_back(de.length);
            res.elite_peaks.push_back(de.peak_live_regs);
            res.elite_programs.push_back(std::move(de.program));
        }
    }

    res.banks_evaluated = total_gpu_evals;
    res.rollouts_completed = rollout;
    res.elapsed_sec = elapsed_sec();
    if (total_gpu_evals > 0) {
        res.banks_per_sec = static_cast<double>(total_gpu_evals) / std::max(1e-6, res.elapsed_sec);
        res.avg_gpu_ms = sum_gpu_ms / static_cast<double>(total_gpu_evals);
        res.avg_clear_ms = sum_clear_ms / static_cast<double>(total_gpu_evals);
        res.avg_build_ms = sum_build_ms / static_cast<double>(total_gpu_evals);
        res.avg_probe_ms = sum_probe_ms / static_cast<double>(total_gpu_evals);
        res.avg_resolve_ms = sum_resolve_ms / static_cast<double>(total_gpu_evals);
    }

    return res;
}

}  // namespace gpu_synth_v2
