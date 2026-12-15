#include "rolling_engine.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <limits>
#include <random>
#include <unordered_map>
#include <unordered_set>

#include "pool_manager.hpp"
#include "reg_sched.hpp"

namespace rolling_synth {

namespace {

struct QueryMeta {
    int target_idx = -1;
    bool is_delta = false;
    uint64_t delta_p = 0ULL;
    uint8_t delta_op = OP_ADD;
};

struct TargetCandidate {
    int target_idx = -1;
    uint64_t target_val = 0ULL;
    int marginal_ops = 999;
    uint8_t probe_src = SRC_FALLBACK;
    double bucket_bonus = 0.0;
    std::vector<OpStep> steps;
};

RolloutConfig make_rollout_config(int rollout_idx, uint64_t base_seed, int num_regs, int target_bits) {
    RolloutConfig rc;
    rc.seed = splitmix64(base_seed ^ (static_cast<uint64_t>(rollout_idx + 1) * 0x9e3779b97f4a7c15ULL));
    rc.max_peak_regs = std::max(4, num_regs - 1);  // Strictly <= 47 for 48-reg puzzles

    int b_tiny = 5, b_min = 7, b_mid = 10, b_hi = 13;
    if (target_bits >= 56) {
        b_tiny = 15; b_min = 18; b_mid = 21; b_hi = 25;
    } else if (target_bits >= 46) {
        b_tiny = 10; b_min = 12; b_mid = 15; b_hi = 19;
    } else if (target_bits >= 36) {
        b_tiny = 6; b_min = 8; b_mid = 11; b_hi = 14;
    }

    if (rollout_idx == 0) {
        rc.p_cap = 43; rc.profile_id = 1; rc.boot_style = 1; rc.boot_ops = b_min; rc.select_policy = 2;
    } else if (rollout_idx == 1) {
        rc.p_cap = 42; rc.profile_id = 0; rc.boot_style = 0; rc.boot_ops = b_tiny; rc.select_policy = 2;
    } else if (rollout_idx == 2) {
        rc.p_cap = 43; rc.profile_id = 3; rc.boot_style = 2; rc.boot_ops = b_mid; rc.select_policy = 0;
    } else if (rollout_idx == 3) {
        rc.p_cap = 44; rc.profile_id = 2; rc.boot_style = 0; rc.boot_ops = b_min; rc.select_policy = 1;
    } else if (rollout_idx == 4) {
        rc.p_cap = 43; rc.profile_id = 0; rc.boot_style = 1; rc.boot_ops = b_tiny; rc.select_policy = 1;
    } else if (rollout_idx == 5) {
        rc.p_cap = 42; rc.profile_id = 1; rc.boot_style = 2; rc.boot_ops = b_hi; rc.select_policy = 0;
    } else {
        static constexpr int kPCaps[5] = {43, 42, 44, 41, 43};
        const int kBoots[4] = {b_tiny, b_min, b_mid, b_hi};
        uint64_t h = splitmix64(rc.seed ^ 0xbf58476d1ce4e5b9ULL);
        rc.p_cap = kPCaps[h % 5ULL];
        rc.profile_id = static_cast<int>((h >> 4) % 4ULL);
        rc.boot_style = static_cast<int>((h >> 8) % 4ULL);
        rc.boot_ops = kBoots[(h >> 12) % 4ULL];
        rc.select_policy = static_cast<int>((h >> 16) % 3ULL);
    }
    return rc;
}

bool try_compact_with_reg_sched(
    const santa2026::Puzzle& puzzle,
    std::vector<santa2026::Instruction>& best_prog,
    int& best_peak,
    uint64_t seed) {
    // Extract distinct produced values from best_prog
    std::vector<uint64_t> vals;
    std::unordered_set<uint64_t> seen;
    std::vector<uint64_t> rv(static_cast<size_t>(puzzle.registers), 0ULL);
    for (size_t i = 0; i < puzzle.starting_values.size() && i < rv.size(); ++i) {
        rv[i] = static_cast<uint64_t>(puzzle.starting_values[i]);
        if (seen.insert(rv[i]).second) vals.push_back(rv[i]);
    }
    for (const auto& ins : best_prog) {
        uint64_t res = 0;
        uint8_t op = (ins.op == '+') ? OP_ADD : (ins.op == '-') ? OP_SUB : (ins.op == '*') ? OP_MUL : OP_DIV;
        if (!apply_op_exact(rv[ins.i], rv[ins.j], op, static_cast<uint64_t>(puzzle.value_limit), res)) {
            return false;
        }
        rv[ins.d] = res;
        if (seen.insert(res).second) vals.push_back(res);
    }

    reg_sched::PuzzleSpec spec;
    spec.starting_values.reserve(puzzle.starting_values.size());
    for (int64_t sv : puzzle.starting_values) spec.starting_values.push_back(static_cast<uint64_t>(sv));
    spec.targets.reserve(puzzle.targets.size());
    for (int64_t tv : puzzle.targets) spec.targets.push_back(static_cast<uint64_t>(tv));
    spec.value_limit = static_cast<uint64_t>(puzzle.value_limit);
    spec.num_registers = puzzle.registers;

    bool improved = false;
    for (int mode_pass = 0; mode_pass < 2; ++mode_pass) {
        reg_sched::ScheduleOptions opts;
        opts.mode = reg_sched::Mode::Fast;
        opts.target_registers = std::max(4, puzzle.registers - 1);
        opts.early_stop_at_target = false;
        opts.allow_cross_recipes = true;
        opts.prune_dead_nodes = true;
        opts.minimize_peak_strictly = (mode_pass == 1);
        opts.max_recomputations = 0;
        opts.time_budget_ms = 220.0;
        opts.seed = seed + static_cast<uint64_t>(mode_pass) * 1337ULL;
        opts.verify = true;

        auto sr = reg_sched::schedule_value_set(spec, vals, opts);
        if (!sr.feasible || sr.program.empty()) continue;

        std::vector<santa2026::Instruction> cand;
        cand.reserve(sr.program.size());
        for (const auto& ins : sr.program) {
            cand.push_back(santa2026::Instruction{
                reg_sched::op_to_char(ins.op),
                static_cast<int>(ins.i),
                static_cast<int>(ins.j),
                static_cast<int>(ins.d)});
        }
        auto vr = santa2026::verify_program(puzzle, cand);
        if (!vr.valid) continue;
        if (vr.length < static_cast<int>(best_prog.size()) ||
            (vr.length == static_cast<int>(best_prog.size()) && vr.peak_live_regs < best_peak)) {
            best_prog = std::move(cand);
            best_peak = vr.peak_live_regs;
            improved = true;
        }
    }
    return improved;
}

}  // namespace

RollingSynthEngine::RollingSynthEngine(const EngineConfig& cfg) : cfg_(cfg) {
    OracleConfig ocfg;
    ocfg.bloom_mb = cfg.bloom_mb;
    ocfg.max_d2 = cfg.max_d2;
    ocfg.gpu_id = cfg.gpu_id;
    ocfg.enable_d3_chain = cfg.enable_d3_chain;
    ocfg.enable_p5_peel = cfg.enable_p5_peel;
    oracle_ = std::make_unique<RollingGpuOracle>(ocfg);
}

RollingSynthEngine::~RollingSynthEngine() = default;

int RollingSynthEngine::bloom_mb() const { return oracle_->bloom_mb(); }
const std::string& RollingSynthEngine::device_name() const { return oracle_->device_name(); }

PuzzleResult RollingSynthEngine::solve_puzzle(const santa2026::Puzzle& puzzle) {
    using Clock = std::chrono::steady_clock;
    auto t_start = Clock::now();

    PuzzleResult res;
    res.id = puzzle.id;
    res.n_targets = static_cast<int>(puzzle.targets.size());
    uint64_t max_t = 1ULL;
    for (int64_t tv : puzzle.targets) {
        uint64_t u = static_cast<uint64_t>(tv);
        if (u > max_t) max_t = u;
        res.sum_target_bits += bit_width64(u);
    }
    res.target_bits = bit_width64(max_t);

    // Deduplicate puzzle targets while preserving exact values
    std::vector<uint64_t> unique_targets;
    {
        std::unordered_set<uint64_t> seen_t;
        for (int64_t tv : puzzle.targets) {
            uint64_t u = static_cast<uint64_t>(tv);
            if (seen_t.insert(u).second) unique_targets.push_back(u);
        }
    }

    int best_len = std::numeric_limits<int>::max();
    int best_peak = std::numeric_limits<int>::max();
    struct TopCand {
        int len = 0;
        int peak = 0;
        int p_cap = 0;
        int profile = 0;
        int boot_style = 0;
        int fb = 0;
        std::array<int, kNumProbeSources> src_counts{};
        std::vector<santa2026::Instruction> prog;
    };
    std::vector<TopCand> top_cands;

    double sum_step_ms = 0.0, sum_clear_ms = 0.0, sum_build_ms = 0.0, sum_probe_ms = 0.0, sum_resolve_ms = 0.0;
    int rollout_idx = 0;

    while (true) {
        double elapsed = std::chrono::duration<double>(Clock::now() - t_start).count();
        if (rollout_idx > 0 && res.valid && elapsed >= cfg_.seconds_per_puzzle) break;
        if (rollout_idx > 256) break;

        RolloutConfig rcfg = make_rollout_config(rollout_idx, cfg_.seed, puzzle.registers, res.target_bits);
        std::mt19937_64 pick_rng(splitmix64(rcfg.seed ^ 0x94d049bb133111ebULL));
        ++rollout_idx;

        PoolManager pm(puzzle, rcfg);

        // Helper to gather currently unsolved targets
        auto get_unsolved = [&]() {
            std::vector<uint64_t> uns;
            for (uint64_t tv : unique_targets) {
                if (pm.covered_vals().count(tv) == 0) uns.push_back(tv);
            }
            return uns;
        };

        auto unsolved = get_unsolved();
        if (!unsolved.empty()) {
            pm.emit_bootstrap(unsolved);
            unsolved = get_unsolved();
        }

        std::array<int, kNumProbeSources> src_counts{};
        int fallback_targets = 0;
        int step_idx = 1;
        int consec_growth = 0;
        bool aborted = false;

        while (!unsolved.empty()) {
            // Check time budget mid-rollout only if we already have a valid solution
            if (res.valid) {
                double now_sec = std::chrono::duration<double>(Clock::now() - t_start).count();
                if (now_sec >= cfg_.seconds_per_puzzle * 1.03) {
                    aborted = true;
                    break;
                }
                // Branch-and-bound early abort: every remaining unsolved target needs >= 1 op
                if (static_cast<int>(pm.program().size()) + static_cast<int>(unsolved.size()) > best_len + 6) {
                    aborted = true;
                    break;
                }
            }

            // Build query list: raw unsolved targets + closest pool virtual deltas
            auto pool_vals = pm.pool_values();
            std::vector<uint64_t> queries;
            std::vector<uint8_t> q_base_costs;
            std::vector<QueryMeta> q_metas;
            queries.reserve(std::min<size_t>(kMaxQueries, unsolved.size() * 2));
            q_base_costs.reserve(std::min<size_t>(kMaxQueries, unsolved.size() * 2));
            q_metas.reserve(std::min<size_t>(kMaxQueries, unsolved.size() * 2));

            std::unordered_map<uint64_t, int> query_dedup;

            // 1. Raw unsolved targets (up to kMaxQueries)
            for (size_t ui = 0; ui < unsolved.size() && queries.size() < static_cast<size_t>(kMaxQueries); ++ui) {
                uint64_t T = unsolved[ui];
                queries.push_back(T);
                q_base_costs.push_back(0U);
                q_metas.push_back(QueryMeta{static_cast<int>(ui), false, 0ULL, OP_ADD});
                query_dedup[T] = static_cast<int>(queries.size()) - 1;
            }

            // 2. Virtual delta queries |T_u - p_near| (1 closest when >20 remain, 2 closest when <=20 remain!)
            if (cfg_.enable_delta && !pool_vals.empty()) {
                const bool allow_second = (unsolved.size() <= 20);
                for (size_t ui = 0; ui < unsolved.size() && queries.size() < static_cast<size_t>(kMaxQueries); ++ui) {
                    uint64_t T = unsolved[ui];
                    uint64_t d1 = T, p1 = 0ULL;
                    uint64_t d2 = T, p2 = 0ULL;
                    for (uint64_t pv : pool_vals) {
                        if (pv == T) continue;
                        uint64_t d = (T > pv) ? (T - pv) : (pv - T);
                        if (d < d1) {
                            d2 = d1; p2 = p1;
                            d1 = d; p1 = pv;
                        } else if (d < d2 && pv != p1) {
                            d2 = d; p2 = pv;
                        }
                    }
                    // Keep any delta saving >= 1 bit (d < T/2); vital for 55-60b targets!
                    if (p1 > 0ULL && d1 > 0ULL && d1 < (T >> 1) &&
                        d1 <= static_cast<uint64_t>(puzzle.value_limit)) {
                        queries.push_back(d1);
                        q_base_costs.push_back(1U);
                        q_metas.push_back(QueryMeta{static_cast<int>(ui), true, p1, (T > p1) ? OP_ADD : OP_SUB});
                    }
                    if (allow_second && queries.size() < static_cast<size_t>(kMaxQueries) &&
                        p2 > 0ULL && d2 > 0ULL && d2 < (T >> 1) &&
                        d2 <= static_cast<uint64_t>(puzzle.value_limit)) {
                        queries.push_back(d2);
                        q_base_costs.push_back(1U);
                        q_metas.push_back(QueryMeta{static_cast<int>(ui), true, p2, (T > p2) ? OP_ADD : OP_SUB});
                    }
                }
            }

            // Evaluate current live pool on GPU
            auto eval_out = oracle_->evaluate_pool(
                pool_vals, queries, q_base_costs, static_cast<uint64_t>(puzzle.value_limit));

            res.total_gpu_steps++;
            sum_step_ms += eval_out.stats.ms_total;
            sum_clear_ms += eval_out.stats.ms_clear;
            sum_build_ms += eval_out.stats.ms_build;
            sum_probe_ms += eval_out.stats.ms_probe;
            sum_resolve_ms += eval_out.stats.ms_resolve;
            res.peak_n_d1 = std::max(res.peak_n_d1, eval_out.stats.n_d1);
            res.peak_n_d2 = std::max(res.peak_n_d2, eval_out.stats.n_d2);
            res.total_fp_rejected += eval_out.stats.fp_rejected;

            // Helper to extract best verified candidates + cross-target shared intermediate frequencies!
            struct CandList {
                std::vector<TargetCandidate> best_per_target;
                std::unordered_map<uint64_t, int> shared_freq;
            };
            auto collect_candidates = [&](const PoolEvalOutput& eo) -> CandList {
                CandList cl;
                cl.best_per_target.resize(unsolved.size());
                for (size_t ui = 0; ui < unsolved.size(); ++ui) {
                    cl.best_per_target[ui].target_idx = static_cast<int>(ui);
                    cl.best_per_target[ui].target_val = unsolved[ui];
                    cl.best_per_target[ui].marginal_ops = 999;
                }

                // Pass 1: count how many distinct unsolved targets reference each non-pool intermediate
                // in their cheapest hits (gives multi-target DAG sharing FOR FREE!).
                std::vector<int> min_mops(unsolved.size(), 999);
                struct DecodedCand {
                    int ui;
                    int mops;
                    uint8_t src;
                    double bbonus;
                    std::vector<OpStep> steps;
                };
                std::vector<DecodedCand> all_cands;
                all_cands.reserve(queries.size() * 4);

                for (size_t qi = 0; qi < queries.size(); ++qi) {
                    const auto& hits = eo.hits_by_query[qi];
                    if (hits.empty()) continue;
                    const auto& qm = q_metas[qi];
                    const int ui = qm.target_idx;
                    const uint64_t T = unsolved[ui];
                    const size_t lim = std::min<size_t>(hits.size(), 12);
                    for (size_t hi = 0; hi < lim; ++hi) {
                        const auto& rh = hits[hi];
                        std::vector<OpStep> steps;
                        steps.reserve(static_cast<size_t>(rh.n_ops) + (qm.is_delta ? 1 : 0));
                        for (uint8_t s = 0; s < rh.n_ops; ++s) steps.push_back(rh.steps[s]);
                        if (qm.is_delta) {
                            OpStep ds{};
                            ds.a = qm.delta_p; ds.b = queries[qi]; ds.res = T; ds.op = qm.delta_op;
                            steps.push_back(ds);
                        }
                        int mops = pm.count_marginal_ops(steps);
                        if (mops >= 999) continue;
                        if (mops < min_mops[ui]) min_mops[ui] = mops;
                        if (mops <= min_mops[ui] + 1) {
                            double bbonus = pm.score_bucket_enrichment(steps);
                            all_cands.push_back(DecodedCand{
                                ui, mops,
                                qm.is_delta ? static_cast<uint8_t>(SRC_DELTA) : rh.probe_src,
                                bbonus, std::move(steps)});
                        }
                    }
                }

                // Build per-target sets of intermediates appearing in cheapest hits
                std::vector<std::unordered_set<uint64_t>> tgt_inter(unsolved.size());
                for (const auto& dc : all_cands) {
                    if (dc.mops > min_mops[dc.ui] + 1) continue;
                    for (const auto& st : dc.steps) {
                        if (st.res != unsolved[dc.ui] && pm.find_pool_reg(st.res) < 0) {
                            tgt_inter[dc.ui].insert(st.res);
                        }
                    }
                }
                for (size_t ui = 0; ui < unsolved.size(); ++ui) {
                    for (uint64_t v : tgt_inter[ui]) {
                        cl.shared_freq[v]++;
                    }
                }

                // Pass 2: pick best candidate per target using exact marginal_ops + shared intermediate bonus!
                for (auto& dc : all_cands) {
                    double share_bonus = 0.0;
                    for (const auto& st : dc.steps) {
                        if (st.res == unsolved[dc.ui]) continue;
                        auto it = cl.shared_freq.find(st.res);
                        if (it != cl.shared_freq.end() && it->second >= 2) {
                            share_bonus += static_cast<double>(it->second - 1);
                        }
                    }
                    double combined_bonus = 1.5 * share_bonus + dc.bbonus;
                    auto& cur = cl.best_per_target[dc.ui];
                    if (dc.mops < cur.marginal_ops ||
                        (dc.mops == cur.marginal_ops && combined_bonus > cur.bucket_bonus)) {
                        cur.marginal_ops = dc.mops;
                        cur.probe_src = dc.src;
                        cur.bucket_bonus = combined_bonus;
                        cur.steps = std::move(dc.steps);
                    }
                }
                return cl;
            };

            auto cl = collect_candidates(eval_out);

            // Gather all targets that received at least one verified GPU hit
            std::vector<int> valid_uis;
            for (size_t ui = 0; ui < unsolved.size(); ++ui) {
                if (cl.best_per_target[ui].marginal_ops < 999) {
                    valid_uis.push_back(static_cast<int>(ui));
                }
            }

            // Deep rescue pass (wide band_d2 + dk in [-32..+32]) before ever falling back!
            if (valid_uis.empty() && pm.pool_size() >= std::min(30, pm.p_cap())) {
                auto rescue_out = oracle_->evaluate_pool(
                    pool_vals, queries, q_base_costs, static_cast<uint64_t>(puzzle.value_limit),
                    /*deep_rescue=*/true);
                res.total_gpu_steps++;
                sum_step_ms += rescue_out.stats.ms_total;
                sum_clear_ms += rescue_out.stats.ms_clear;
                sum_build_ms += rescue_out.stats.ms_build;
                sum_probe_ms += rescue_out.stats.ms_probe;
                sum_resolve_ms += rescue_out.stats.ms_resolve;
                res.total_fp_rejected += rescue_out.stats.fp_rejected;
                cl = collect_candidates(rescue_out);
                for (size_t ui = 0; ui < unsolved.size(); ++ui) {
                    if (cl.best_per_target[ui].marginal_ops < 999) {
                        valid_uis.push_back(static_cast<int>(ui));
                    }
                }
            }

            auto& best_per_target = cl.best_per_target;

            if (valid_uis.empty()) {
                // Early tiny-pool scale growth before invoking fallback
                if (pm.pool_size() < std::min(34, pm.p_cap()) && consec_growth < 14) {
                    if (pm.emit_scale_growth_op(unsolved, step_idx)) {
                        ++consec_growth;
                        ++step_idx;
                        unsolved = get_unsolved();
                        continue;
                    }
                }
                // Guaranteed constructive fallback on smallest remaining unsolved target
                uint64_t easiest = *std::min_element(unsolved.begin(), unsolved.end());
                if (!pm.emit_guaranteed_fallback(easiest, unsolved, step_idx)) {
                    aborted = true;
                    break;
                }
                src_counts[SRC_FALLBACK]++;
                fallback_targets++;
                consec_growth = 0;
                ++step_idx;
                unsolved = get_unsolved();
                continue;
            }

            consec_growth = 0;

            // Build hot_vals set (intermediates shared by >= 2 unsolved targets) for priority pool admission!
            std::unordered_set<uint64_t> hot_vals;
            for (const auto& kv : cl.shared_freq) {
                if (kv.second >= 2) hot_vals.insert(kv.first);
            }

            // Birthday-paradox + Multi-Target-Sharing Best-Next-Target Selection!
            auto score_cand = [&](int ui) -> double {
                const auto& c = best_per_target[ui];
                double sc = static_cast<double>(c.marginal_ops);
                if (rcfg.select_policy == 2 && pm.pool_size() < std::min(36, pm.p_cap())) {
                    sc -= 0.35 * std::min(c.bucket_bonus, 4.0);
                } else {
                    sc -= 0.18 * std::min(c.bucket_bonus, 4.0);
                }
                sc -= 0.002 * static_cast<double>(bit_width64(c.target_val));
                return sc;
            };

            std::sort(valid_uis.begin(), valid_uis.end(), [&](int a, int b) {
                return score_cand(a) < score_cand(b);
            });

            int chosen_ui = valid_uis[0];
            if (rcfg.select_policy == 1 && valid_uis.size() > 1) {
                int min_ops = best_per_target[valid_uis[0]].marginal_ops;
                std::vector<int> near;
                for (int ui : valid_uis) {
                    if (best_per_target[ui].marginal_ops <= min_ops + 1 && near.size() < 4) {
                        near.push_back(ui);
                    }
                }
                if (near.size() > 1) {
                    uint64_t r = pick_rng() % 100ULL;
                    if (r >= 60ULL) {
                        chosen_ui = near[1 + static_cast<size_t>(pick_rng() % (near.size() - 1))];
                    }
                }
            }

            const auto& chosen = best_per_target[chosen_ui];
            bool ok = pm.emit_chain(chosen.steps, chosen.target_val, unsolved, step_idx, &hot_vals);
            if (!ok) {
                // Safe fallback if emit_chain ever rejected
                if (!pm.emit_guaranteed_fallback(chosen.target_val, unsolved, step_idx)) {
                    aborted = true;
                    break;
                }
                src_counts[SRC_FALLBACK]++;
                fallback_targets++;
            } else {
                src_counts[chosen.probe_src]++;
            }

            if (cfg_.verbose && rollout_idx == 1) {
                auto bc = pm.bucket_counts();
                std::fprintf(stderr,
                             "    step=%2d |P|=%2d bk=[%d,%d,%d,%d,%d] D1=%4u D2=%6u band=%5u "
                             "chosen_ops=%2d src=%d prog=%3zu rem=%2zu\n",
                             step_idx, pm.pool_size(), bc[0], bc[1], bc[2], bc[3], bc[4],
                             eval_out.stats.n_d1, eval_out.stats.n_d2, eval_out.stats.n_band_d2,
                             chosen.marginal_ops, static_cast<int>(chosen.probe_src),
                             pm.program().size(), unsolved.size() - 1);
            }
            ++step_idx;
            unsolved = get_unsolved();
        }

        if (aborted) {
            res.rollouts_aborted++;
            continue;
        }

        // Post-rollout dead-op pruning & exact verification
        auto pruned = PoolManager::prune_dead_instructions(puzzle, pm.program());
        auto vr = santa2026::verify_program(puzzle, pruned);
        if (!vr.valid) {
            // Try unpruned just in case
            vr = santa2026::verify_program(puzzle, pm.program());
            if (!vr.valid) {
                res.rollouts_aborted++;
                continue;
            }
            pruned = pm.program();
        }

        res.rollouts_completed++;
        // Keep top-3 distinct rollouts for post-search reg_sched compaction!
        {
            TopCand tc;
            tc.len = vr.length;
            tc.peak = vr.peak_live_regs;
            tc.p_cap = rcfg.p_cap;
            tc.profile = rcfg.profile_id;
            tc.boot_style = rcfg.boot_style;
            tc.fb = fallback_targets;
            tc.src_counts = src_counts;
            tc.prog = pruned;
            top_cands.push_back(std::move(tc));
            std::sort(top_cands.begin(), top_cands.end(), [](const TopCand& a, const TopCand& b) {
                if (a.len != b.len) return a.len < b.len;
                return a.peak < b.peak;
            });
            if (top_cands.size() > 3) top_cands.resize(3);
        }
        if (vr.length < best_len || (vr.length == best_len && vr.peak_live_regs < best_peak)) {
            best_len = vr.length;
            best_peak = vr.peak_live_regs;
            res.valid = true;
            res.length = vr.length;
            res.peak_live_regs = vr.peak_live_regs;
            res.best_p_cap = rcfg.p_cap;
            res.best_profile = rcfg.profile_id;
            res.best_boot_style = rcfg.boot_style;
            res.best_fallback_targets = fallback_targets;
            res.best_src_counts = src_counts;
            res.program = std::move(pruned);

            if (cfg_.verbose) {
                double el = std::chrono::duration<double>(Clock::now() - t_start).count();
                double bpo = (res.length > 0) ? (static_cast<double>(res.sum_target_bits) / res.length) : 0.0;
                std::fprintf(stderr,
                             "  [%s] rollout=%d NEW BEST len=%d (%.2f/t, %.2f b/op) pk=%d P=%d prof=%d boot=%d fb=%d (%.1fs)\n",
                             puzzle.id.c_str(), rollout_idx, res.length,
                             static_cast<double>(res.length) / std::max(1, res.n_targets),
                             bpo, res.peak_live_regs, rcfg.p_cap, rcfg.profile_id, rcfg.boot_style,
                             fallback_targets, el);
            }
        }
    }

    // Post-search fast reg_sched compaction on ALL top-3 rollouts (cross-recipe + lower peak_live_regs)
    if (res.valid && cfg_.enable_compact) {
        for (size_t ci = 0; ci < top_cands.size(); ++ci) {
            auto cand_prog = top_cands[ci].prog;
            int cand_pk = top_cands[ci].peak;
            try_compact_with_reg_sched(puzzle, cand_prog, cand_pk, cfg_.seed + ci * 7919ULL);
            int clen = static_cast<int>(cand_prog.size());
            if (clen < res.length || (clen == res.length && cand_pk < res.peak_live_regs)) {
                res.length = clen;
                res.peak_live_regs = cand_pk;
                res.best_p_cap = top_cands[ci].p_cap;
                res.best_profile = top_cands[ci].profile;
                res.best_boot_style = top_cands[ci].boot_style;
                res.best_fallback_targets = top_cands[ci].fb;
                res.best_src_counts = top_cands[ci].src_counts;
                res.program = std::move(cand_prog);
            }
        }
    }

    if (res.valid && res.length > 0) {
        res.bits_per_op = static_cast<double>(res.sum_target_bits) / static_cast<double>(res.length);
    }
    if (res.total_gpu_steps > 0) {
        double inv = 1.0 / static_cast<double>(res.total_gpu_steps);
        res.avg_step_ms = sum_step_ms * inv;
        res.avg_clear_ms = sum_clear_ms * inv;
        res.avg_build_ms = sum_build_ms * inv;
        res.avg_probe_ms = sum_probe_ms * inv;
        res.avg_resolve_ms = sum_resolve_ms * inv;
    }
    res.elapsed_sec = std::chrono::duration<double>(Clock::now() - t_start).count();
    return res;
}

}  // namespace rolling_synth
