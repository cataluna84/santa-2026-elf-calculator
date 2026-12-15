#include "synth_engine.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>
#include <unordered_set>

#include "bank_gen.hpp"
#include "compiler.hpp"

namespace gpu_synth {

namespace {

struct EliteRollout {
    Bank init_bank;
    RollingParams params;
    int length = 1000000;
    int peak_live_regs = 99;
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

void insert_elite(std::vector<EliteRollout>& elites, EliteRollout&& cand, size_t max_elites) {
    for (auto& e : elites) {
        if (bank_jaccard(e.init_bank, cand.init_bank) > 0.88 &&
            e.params.batch_k == cand.params.batch_k &&
            e.params.k_live == cand.params.k_live) {
            if (cand.length < e.length) {
                e = std::move(cand);
                std::sort(elites.begin(), elites.end(),
                          [](const EliteRollout& x, const EliteRollout& y) { return x.length < y.length; });
            }
            return;
        }
    }
    elites.push_back(std::move(cand));
    std::sort(elites.begin(), elites.end(),
              [](const EliteRollout& x, const EliteRollout& y) { return x.length < y.length; });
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
          cfg.enable_p3c}) {}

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
        return res;
    }

    const uint64_t limit = static_cast<uint64_t>(puzzle.value_limit);
    const uint64_t max_t = targets.back();
    res.target_bits = bit_width64(max_t);

    // Recommend initial bank size bounds (leaner than static because rolling grows active_bank to 43-44 for free!)
    int dummy_min = 0, dummy_max = 0;
    double base_max_log2 = 24.0;
    recommend_bank_bounds(res.n_targets, static_cast<int>(starts.size()), max_t, limit,
                          puzzle.registers, dummy_min, dummy_max, base_max_log2);

    int init_min_b = static_cast<int>(starts.size()) + 4;
    int init_max_b = puzzle.registers - 4;
    if (res.n_targets <= 10) {
        init_min_b = std::max(init_min_b, 10);
        init_max_b = std::min(init_max_b, 24);
    } else if (res.target_bits <= 34) {
        init_min_b = std::max(init_min_b, 14);
        init_max_b = std::min(init_max_b, 28);
    } else if (res.target_bits <= 44) {
        init_min_b = std::max(init_min_b, 14);
        init_max_b = std::min(init_max_b, 30);
    } else if (res.target_bits <= 54) {
        init_min_b = std::max(init_min_b, 18);
        init_max_b = std::min(init_max_b, 34);
    } else {
        init_min_b = std::max(init_min_b, 20);
        init_max_b = std::min(init_max_b, 38);
    }
    if (init_min_b > init_max_b) init_min_b = init_max_b;
    if (cfg_.min_bank > 0) init_min_b = std::min(puzzle.registers - 5, std::max(static_cast<int>(starts.size()) + 1, cfg_.min_bank));
    if (cfg_.max_bank > 0) init_max_b = std::min(puzzle.registers - 5, std::max(init_min_b, cfg_.max_bank));

    uint64_t pseed = cfg_.seed ^ 0x517cc1b727220a95ULL;
    for (char c : puzzle.id) pseed = splitmix64(pseed ^ static_cast<uint64_t>(static_cast<unsigned char>(c)));
    std::mt19937_64 rng(pseed);

    const double total_budget = std::max(0.3, cfg_.seconds_per_puzzle);
    const double polish_reserve = std::min(1.8, total_budget * 0.10);
    const double search_budget = std::max(0.2, total_budget - polish_reserve);
    const double explore_budget = search_budget * 0.35;

    std::vector<EliteRollout> elites;
    const size_t kMaxElites = 8;

    RollingRolloutResult best_roll;
    Bank best_init_bank;
    int best_len = 1000000;
    int best_peak = 99;
    std::vector<santa2026::Instruction> best_prog;

    double sum_gpu_ms = 0.0, sum_clear_ms = 0.0, sum_build_ms = 0.0, sum_probe_ms = 0.0, sum_resolve_ms = 0.0;
    int total_gpu_evals = 0;

    auto elapsed_sec = [&]() {
        return std::chrono::duration<double>(Clock::now() - t_start).count();
    };

    int rollout = 0;
    while (rollout == 0 || elapsed_sec() < search_budget) {
        Bank cand_bank;
        RollingParams rp;
        double cur_t = elapsed_sec();

        if (rollout < 8 || cur_t < explore_budget || elites.empty()) {
            // Phase 1: Diverse exploration across (init_bank_size, batch_k, k_live, refresh, scale)
            BankScaleProfile prof;
            int span = std::max(1, init_max_b - init_min_b + 1);
            prof.target_size = (rollout == 0)
                ? (init_min_b + (span * 2) / 3)
                : (init_min_b + static_cast<int>((static_cast<uint64_t>(rollout) * 5ULL + (rng() % 3ULL)) % static_cast<uint64_t>(span)));
            std::uniform_real_distribution<double> sm(0.72, 1.35);
            std::uniform_real_distribution<double> sf(0.22, 0.48);
            std::uniform_real_distribution<double> mf(0.25, 0.45);
            prof.max_log2_val = std::max(5.0, std::min(std::log2(static_cast<double>(limit)) * 0.65,
                                                       base_max_log2 * sm(rng)));
            prof.small_frac = sf(rng);
            prof.mid_frac = std::min(0.85 - prof.small_frac, mf(rng));
            prof.prefer_coprime = ((rollout % 5) != 4);
            cand_bank = generate_bank(starts, limit, prof, rng);

            rp.k_live = std::min(puzzle.registers - 3, 43 + static_cast<int>(rng() % 3ULL));  // 43..45
            // Mix tight rolling (2-3) and moderate batch (4-6)!
            int b_choices[5] = {2, 3, 4, 5, 2};
            rp.batch_k = b_choices[rollout % 5];
            rp.refresh_per_round = 3 + static_cast<int>(rng() % 7ULL);  // 3..9
            rp.max_bank_log2 = prof.max_log2_val;
            rp.keep_close_targets = true;
        } else {
            // Phase 2: Evolutionary mutation + crossover of elite rolling configs & initial banks!
            uint64_t roll = rng() % 100ULL;
            if (roll < 60ULL) {
                size_t i1 = rng() % elites.size();
                size_t i2 = rng() % elites.size();
                const auto& par = elites[std::min(i1, i2)];
                std::vector<int> dummy_util(static_cast<size_t>(par.init_bank.size()), 1);
                std::vector<std::vector<std::tuple<uint64_t, uint64_t, uint8_t, uint64_t>>> empty_prom;
                std::uniform_real_distribution<double> sm(0.88, 1.12);
                cand_bank = mutate_bank(par.init_bank, dummy_util, empty_prom,
                                        limit, init_min_b, init_max_b, base_max_log2 * sm(rng), rng);
                rp = par.params;
                if ((rng() % 3ULL) == 0ULL) {
                    int dk = static_cast<int>(rng() % 3ULL) - 1;
                    rp.batch_k = std::max(1, std::min(res.n_targets, rp.batch_k + dk));
                }
                if ((rng() % 3ULL) == 0ULL) {
                    rp.k_live = std::max(40, std::min(puzzle.registers - 3, rp.k_live + static_cast<int>(rng() % 3ULL) - 1));
                }
                if ((rng() % 3ULL) == 0ULL) {
                    rp.refresh_per_round = std::max(2, std::min(12, rp.refresh_per_round + static_cast<int>(rng() % 5ULL) - 2));
                }
            } else if (roll < 80ULL && elites.size() >= 2) {
                size_t i1 = rng() % std::min<size_t>(elites.size(), 4);
                size_t i2 = rng() % elites.size();
                if (i1 == i2) i2 = (i2 + 1) % elites.size();
                cand_bank = crossover_banks(elites[i1].init_bank, elites[i2].init_bank,
                                            limit, init_min_b, init_max_b, base_max_log2, rng);
                rp = elites[i1].params;
            } else {
                BankScaleProfile prof;
                int center = elites[0].init_bank.size();
                prof.target_size = std::max(init_min_b, std::min(init_max_b, center + static_cast<int>(rng() % 7ULL) - 3));
                std::uniform_real_distribution<double> sm(0.84, 1.14);
                std::uniform_real_distribution<double> sf(0.22, 0.46);
                std::uniform_real_distribution<double> mf(0.25, 0.45);
                prof.max_log2_val = std::max(5.0, base_max_log2 * sm(rng));
                prof.small_frac = sf(rng);
                prof.mid_frac = std::min(0.85 - prof.small_frac, mf(rng));
                prof.prefer_coprime = ((rng() % 4ULL) != 0ULL);
                cand_bank = generate_bank(starts, limit, prof, rng);

                rp = elites[0].params;
                rp.max_bank_log2 = prof.max_log2_val;
                if ((rng() % 2ULL) == 0ULL) rp.batch_k = 2 + static_cast<int>(rng() % 4ULL);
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
        res.total_fp_rejected += rr.total_fp_rejected;

        if (rr.valid) {
            int cur_len = rr.length;
            int cur_peak = rr.peak_live_regs;
            std::vector<santa2026::Instruction> cur_prog = rr.program;

            // Fast reg_sched cross-recipe compaction on competitive rollouts!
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
            ee.params = rp;
            ee.length = cur_len;
            ee.peak_live_regs = cur_peak;
            ee.program = cur_prog;
            insert_elite(elites, std::move(ee), kMaxElites);

            if (cur_len < best_len || (cur_len == best_len && cur_peak < best_peak)) {
                best_len = cur_len;
                best_peak = cur_peak;
                best_prog = std::move(cur_prog);
                best_roll = std::move(rr);
                best_init_bank = cand_bank;
                if (cfg_.verbose) {
                    std::fprintf(stderr,
                                 "[gpu_synth] %s rollout=%d (evals=%d) t=%.2fs NEW BEST len=%d (%.2f/t) B0=%d(k_live=%d,bk=%d,rds=%d) pk=%d share=%d fb=%d\n",
                                 puzzle.id.c_str(), rollout, total_gpu_evals, elapsed_sec(), best_len,
                                 static_cast<double>(best_len) / std::max(1, res.n_targets),
                                 best_init_bank.size(), rp.k_live, rp.batch_k, best_roll.rounds,
                                 best_peak, best_roll.sharing_saved_ops, best_roll.fallback_targets);
                }
            }
        }
        ++rollout;
    }

    // Phase 3: Thorough reg_sched cross-recipe compaction on top 3 diverse elite rollouts!
    size_t n_pol = std::min<size_t>(elites.size(), 3);
    for (size_t e = 0; e < n_pol; ++e) {
        if (e > 0 && elapsed_sec() >= total_budget + 0.5) break;
        std::vector<santa2026::Instruction> comp_prog;
        int comp_peak = 99;
        if (compact_with_reg_sched(puzzle, elites[e].program, /*thorough=*/true, rng(), comp_prog, comp_peak)) {
            int clen = static_cast<int>(comp_prog.size());
            if (clen < best_len || (clen == best_len && comp_peak < best_peak)) {
                best_len = clen;
                best_peak = comp_peak;
                best_prog = std::move(comp_prog);
            }
        }
    }

    // Mandatory strict self-verification
    if (!best_prog.empty()) {
        auto vr = santa2026::verify_program(puzzle, best_prog, true);
        if (vr.valid && vr.peak_live_regs <= puzzle.registers) {
            res.valid = true;
            res.length = vr.length;
            res.peak_live_regs = vr.peak_live_regs;
            res.best_bank_size = best_init_bank.size();
            res.best_used_bank_ops = best_roll.init_bank_ops;
            res.best_sharing_saved = best_roll.sharing_saved_ops;
            res.best_fallback_targets = best_roll.fallback_targets;
            res.best_src_counts = best_roll.src_counts;
            res.program = std::move(best_prog);
        }
    }

    res.banks_evaluated = total_gpu_evals;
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

}  // namespace gpu_synth
