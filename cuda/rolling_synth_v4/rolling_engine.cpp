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

namespace rolling_synth_v4 {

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
    double share_bonus = 0.0;
    std::vector<OpStep> steps;
};

RolloutConfig make_rollout_config(int rollout_idx, uint64_t base_seed, int num_regs, int target_bits) {
    RolloutConfig rc;
    rc.seed = splitmix64(base_seed ^ (static_cast<uint64_t>(rollout_idx + 1) * 0x9e3779b97f4a7c15ULL));
    rc.max_peak_regs = std::max(4, num_regs - 1);  // Strictly <= 47 for 48-reg puzzles

    int b_tiny = 5, b_min = 7, b_mid = 10, b_hi = 13;
    if (target_bits >= 56) {
        b_tiny = 16; b_min = 19; b_mid = 22; b_hi = 26;
    } else if (target_bits >= 46) {
        b_tiny = 10; b_min = 13; b_mid = 16; b_hi = 20;
    } else if (target_bits >= 36) {
        b_tiny = 6; b_min = 8; b_mid = 11; b_hi = 14;
    }

    if (rollout_idx == 0) {
        rc.p_cap = 43;
        rc.profile_id = (target_bits >= 56) ? 3 : 1;
        rc.boot_style = 1;
        rc.boot_ops = b_min;
        rc.select_policy = 2;
    } else if (rollout_idx == 1) {
        rc.p_cap = 42;
        rc.profile_id = 0;
        rc.boot_style = 0;
        rc.boot_ops = b_tiny;
        rc.select_policy = 2;
    } else if (rollout_idx == 2) {
        rc.p_cap = 43;
        rc.profile_id = (target_bits >= 56) ? 0 : 3;
        rc.boot_style = 2;
        rc.boot_ops = b_mid;
        rc.select_policy = 0;
    } else if (rollout_idx == 3) {
        rc.p_cap = 44;
        rc.profile_id = 2;
        rc.boot_style = 0;
        rc.boot_ops = b_min;
        rc.select_policy = 1;
    } else if (rollout_idx == 4) {
        rc.p_cap = 43;
        rc.profile_id = 3;
        rc.boot_style = 1;
        rc.boot_ops = b_hi;
        rc.select_policy = 1;
    } else if (rollout_idx == 5) {
        rc.p_cap = 42;
        rc.profile_id = 1;
        rc.boot_style = 2;
        rc.boot_ops = b_mid;
        rc.select_policy = 0;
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

struct TopCand {
    int len = 0;
    int peak = 0;
    int p_cap = 0;
    int profile = 0;
    int boot_style = 0;
    int fb = 0;
    int warm_prefix_len = 0;
    std::array<int, kNumProbeSources> src_counts{};
    std::vector<santa2026::Instruction> prog;
};

void insert_top3(std::vector<TopCand>& top, TopCand tc) {
    top.push_back(std::move(tc));
    std::sort(top.begin(), top.end(), [](const TopCand& a, const TopCand& b) {
        if (a.len != b.len) return a.len < b.len;
        return a.peak < b.peak;
    });
    if (top.size() > 3) top.resize(3);
}

}  // namespace

RollingSynthEngine::RollingSynthEngine(const EngineConfig& cfg) : cfg_(cfg) {
    OracleConfig ocfg;
    ocfg.bloom_mb = cfg.bloom_mb;
    ocfg.max_d2 = cfg.max_d2;
    ocfg.gpu_id = cfg.gpu_id;
    ocfg.enable_d3_chain = cfg.enable_d3_chain;
    ocfg.enable_p5_peel = cfg.enable_p5_peel;
    ocfg.enable_stream_d3 = cfg.enable_stream_d3;
    ocfg.enable_stream_d4 = cfg.enable_stream_d4;
    ocfg.stream_d3_cap_ms = cfg.stream_d3_cap_ms;
    ocfg.stream_d4_cap_ms = cfg.stream_d4_cap_ms;
    oracle_ = std::make_unique<RollingGpuOracle>(ocfg);
}

RollingSynthEngine::~RollingSynthEngine() = default;

int RollingSynthEngine::bloom_mb() const { return oracle_->bloom_mb(); }
const std::string& RollingSynthEngine::device_name() const { return oracle_->device_name(); }

PuzzleResult RollingSynthEngine::solve_puzzle(
    const santa2026::Puzzle& puzzle,
    const std::vector<santa2026::Instruction>* init_prog) {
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

    std::vector<uint64_t> unique_targets;
    {
        std::unordered_set<uint64_t> seen_t;
        for (int64_t tv : puzzle.targets) {
            uint64_t u = static_cast<uint64_t>(tv);
            if (seen_t.insert(u).second) unique_targets.push_back(u);
        }
    }

    // Prepare warm-prefix checkpoints if an initial valid program was supplied
    std::vector<WarmCheckpoint> checkpoints;
    if (init_prog != nullptr && !init_prog->empty()) {
        auto vr_init = santa2026::verify_program(puzzle, *init_prog);
        if (vr_init.valid) {
            res.init_length = vr_init.length;
            checkpoints = PoolManager::extract_warm_checkpoints(puzzle, *init_prog, 43);
        }
    }

    double sum_step_ms = 0.0, sum_clear_ms = 0.0, sum_build_ms = 0.0;
    double sum_probe_ms = 0.0, sum_sd3_ms = 0.0, sum_sd4_ms = 0.0, sum_resolve_ms = 0.0;

    auto record_eval_stats = [&](const PoolEvalStats& st) {
        res.total_gpu_steps++;
        sum_step_ms += st.ms_total;
        sum_clear_ms += st.ms_clear;
        sum_build_ms += st.ms_build;
        sum_probe_ms += st.ms_probe;
        sum_sd3_ms += st.ms_stream_d3;
        sum_sd4_ms += st.ms_stream_d4;
        sum_resolve_ms += st.ms_resolve;
        res.peak_n_d1 = std::max(res.peak_n_d1, st.n_d1);
        res.peak_n_d2 = std::max(res.peak_n_d2, st.n_d2);
        res.peak_n_d3_buf = std::max(res.peak_n_d3_buf, st.n_d3_buf);
        res.total_fp_rejected += st.fp_rejected;
        res.total_stream_d3_valid += st.stream_d3_valid;
        res.total_stream_d3_fp += st.stream_d3_fp;
        res.total_stream_d4_valid += st.stream_d4_valid;
        res.total_stream_d4_fp += st.stream_d4_fp;
    };

    auto run_rollout = [&](
        PoolManager& pm,
        const RolloutConfig& rcfg,
        double deadline_sec,
        int bb_limit,
        bool allow_abort,
        bool log_steps,
        int& out_fb,
        std::array<int, kNumProbeSources>& out_src) -> bool {
        std::mt19937_64 pick_rng(splitmix64(rcfg.seed ^ 0x94d049bb133111ebULL));

        auto get_unsolved = [&]() {
            std::vector<uint64_t> uns;
            for (uint64_t tv : unique_targets) {
                if (pm.covered_vals().count(tv) == 0) uns.push_back(tv);
            }
            return uns;
        };

        auto unsolved = get_unsolved();
        out_src.fill(0);
        out_fb = 0;
        int step_idx = 1;
        int consec_growth = 0;

        while (!unsolved.empty()) {
            if (allow_abort) {
                double now_sec = std::chrono::duration<double>(Clock::now() - t_start).count();
                if (now_sec >= deadline_sec * 1.03) return false;
                if (bb_limit < std::numeric_limits<int>::max() &&
                    static_cast<int>(pm.program().size()) + static_cast<int>(unsolved.size()) > bb_limit) {
                    return false;
                }
            }

            auto pool_vals = pm.pool_values();
            std::vector<uint64_t> queries;
            std::vector<uint8_t> q_base_costs;
            std::vector<QueryMeta> q_metas;
            queries.reserve(std::min<size_t>(kMaxQueries, unsolved.size() * 2));
            q_base_costs.reserve(std::min<size_t>(kMaxQueries, unsolved.size() * 2));
            q_metas.reserve(std::min<size_t>(kMaxQueries, unsolved.size() * 2));

            // 1. Raw unsolved targets
            for (size_t ui = 0; ui < unsolved.size() && queries.size() < static_cast<size_t>(kMaxQueries); ++ui) {
                uint64_t T = unsolved[ui];
                queries.push_back(T);
                q_base_costs.push_back(0U);
                q_metas.push_back(QueryMeta{static_cast<int>(ui), false, 0ULL, OP_ADD});
            }

            // 2. Virtual delta queries |T_u - p_near|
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

            auto eval_out = oracle_->evaluate_pool(
                pool_vals, queries, q_base_costs, static_cast<uint64_t>(puzzle.value_limit), /*deep_rescue=*/false);
            record_eval_stats(eval_out.stats);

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

                // Pass 1: count distinct unsolved targets sharing each non-pool intermediate
                std::vector<std::unordered_set<uint64_t>> seen_by_ui(unsolved.size());
                for (const auto& dc : all_cands) {
                    if (dc.mops > min_mops[dc.ui] + 1) continue;
                    for (const auto& st : dc.steps) {
                        if (st.res == unsolved[dc.ui]) continue;
                        if (pm.find_pool_reg(st.res) >= 0) continue;
                        if (seen_by_ui[dc.ui].insert(st.res).second) {
                            cl.shared_freq[st.res]++;
                        }
                    }
                }

                // Pass 2: select best candidate per unsolved target
                for (auto& dc : all_cands) {
                    double sbonus = 0.0;
                    for (const auto& st : dc.steps) {
                        auto it = cl.shared_freq.find(st.res);
                        if (it != cl.shared_freq.end() && it->second >= 2) {
                            sbonus += static_cast<double>(std::min(it->second - 1, 4));
                        }
                    }
                    auto& cur = cl.best_per_target[dc.ui];
                    double cur_sc = static_cast<double>(cur.marginal_ops) - 0.14 * cur.share_bonus - 0.06 * cur.bucket_bonus;
                    double new_sc = static_cast<double>(dc.mops) - 0.14 * sbonus - 0.06 * dc.bbonus;
                    if (dc.mops < cur.marginal_ops || (dc.mops == cur.marginal_ops && new_sc < cur_sc)) {
                        cur.marginal_ops = dc.mops;
                        cur.probe_src = dc.src;
                        cur.bucket_bonus = dc.bbonus;
                        cur.share_bonus = sbonus;
                        cur.steps = std::move(dc.steps);
                    }
                }
                return cl;
            };

            auto cl = collect_candidates(eval_out);
            std::vector<int> valid_uis;
            for (size_t ui = 0; ui < unsolved.size(); ++ui) {
                if (cl.best_per_target[ui].marginal_ops < 999) valid_uis.push_back(static_cast<int>(ui));
            }

            // Deep rescue pass before ever invoking fallback
            if (valid_uis.empty() && pm.pool_size() >= std::min(30, pm.p_cap())) {
                auto rescue_out = oracle_->evaluate_pool(
                    pool_vals, queries, q_base_costs, static_cast<uint64_t>(puzzle.value_limit), /*deep_rescue=*/true);
                record_eval_stats(rescue_out.stats);
                cl = collect_candidates(rescue_out);
                for (size_t ui = 0; ui < unsolved.size(); ++ui) {
                    if (cl.best_per_target[ui].marginal_ops < 999) valid_uis.push_back(static_cast<int>(ui));
                }
            }

            auto& best_per_target = cl.best_per_target;

            if (valid_uis.empty()) {
                if (pm.pool_size() < std::min(34, pm.p_cap()) && consec_growth < 14) {
                    if (pm.emit_scale_growth_op(unsolved, step_idx)) {
                        ++consec_growth;
                        ++step_idx;
                        unsolved = get_unsolved();
                        continue;
                    }
                }
                uint64_t easiest = *std::min_element(unsolved.begin(), unsolved.end());
                if (!pm.emit_guaranteed_fallback(easiest, unsolved, step_idx)) {
                    return false;
                }
                out_src[SRC_FALLBACK]++;
                out_fb++;
                consec_growth = 0;
                ++step_idx;
                unsolved = get_unsolved();
                continue;
            }

            consec_growth = 0;
            std::unordered_set<uint64_t> hot_vals;
            for (const auto& kv : cl.shared_freq) {
                if (kv.second >= 2) hot_vals.insert(kv.first);
            }

            auto score_cand = [&](int ui) -> double {
                const auto& c = best_per_target[ui];
                double sc = static_cast<double>(c.marginal_ops);
                sc -= 0.14 * std::min(c.share_bonus, 6.0);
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
                if (!pm.emit_guaranteed_fallback(chosen.target_val, unsolved, step_idx)) {
                    return false;
                }
                out_src[SRC_FALLBACK]++;
                out_fb++;
            } else {
                out_src[chosen.probe_src]++;
            }

            if (log_steps) {
                auto bc = pm.bucket_counts();
                std::fprintf(stderr,
                             "    step=%2d |P|=%2d bk=[%d,%d,%d,%d,%d] D1=%4u D2=%6u D3b=%7u "
                             "chosen_ops=%2d src=%2d prog=%3zu rem=%2zu sd3=%.0fms sd4=%.0fms\n",
                             step_idx, pm.pool_size(), bc[0], bc[1], bc[2], bc[3], bc[4],
                             eval_out.stats.n_d1, eval_out.stats.n_d2, eval_out.stats.n_d3_buf,
                             chosen.marginal_ops, static_cast<int>(chosen.probe_src),
                             pm.program().size(), unsolved.size() - 1,
                             eval_out.stats.ms_stream_d3, eval_out.stats.ms_stream_d4);
            }
            ++step_idx;
            unsolved = get_unsolved();
        }
        return true;
    };

    // ------------------------------------------------------------------------
    // Phase A: Pure Cold Rollouts
    // ------------------------------------------------------------------------
    const bool have_warm = !checkpoints.empty();
    const double warm_frac = have_warm ? std::clamp(cfg_.warm_fraction, 0.10, 0.75) : 0.0;
    const double cold_deadline = cfg_.seconds_per_puzzle * (1.0 - warm_frac);

    int best_cold_len = std::numeric_limits<int>::max();
    int best_cold_peak = std::numeric_limits<int>::max();
    std::vector<TopCand> top_cold;

    int cold_idx = 0;
    while (true) {
        double elapsed = std::chrono::duration<double>(Clock::now() - t_start).count();
        if (cold_idx > 0 && res.cold_valid && elapsed >= cold_deadline) break;
        if (cold_idx >= 128) break;

        RolloutConfig rcfg = make_rollout_config(cold_idx, cfg_.seed, puzzle.registers, res.target_bits);
        ++cold_idx;

        PoolManager pm(puzzle, rcfg);
        std::vector<uint64_t> init_uns;
        for (uint64_t tv : unique_targets) {
            if (pm.covered_vals().count(tv) == 0) init_uns.push_back(tv);
        }
        if (!init_uns.empty()) pm.emit_bootstrap(init_uns);

        int fb = 0;
        std::array<int, kNumProbeSources> sc{};
        int bb = res.cold_valid ? (best_cold_len + 6) : std::numeric_limits<int>::max();
        bool done = run_rollout(pm, rcfg, cold_deadline, bb, res.cold_valid, cfg_.verbose && cold_idx == 1, fb, sc);
        if (!done) {
            res.rollouts_aborted++;
            continue;
        }

        auto pruned = PoolManager::prune_dead_instructions(puzzle, pm.program());
        auto vr = santa2026::verify_program(puzzle, pruned);
        if (!vr.valid) {
            vr = santa2026::verify_program(puzzle, pm.program());
            if (!vr.valid) {
                res.rollouts_aborted++;
                continue;
            }
            pruned = pm.program();
        }

        res.rollouts_completed++;
        res.cold_rollouts_completed++;

        TopCand tc;
        tc.len = vr.length;
        tc.peak = vr.peak_live_regs;
        tc.p_cap = rcfg.p_cap;
        tc.profile = rcfg.profile_id;
        tc.boot_style = rcfg.boot_style;
        tc.fb = fb;
        tc.warm_prefix_len = 0;
        tc.src_counts = sc;
        tc.prog = pruned;
        insert_top3(top_cold, std::move(tc));

        if (vr.length < best_cold_len || (vr.length == best_cold_len && vr.peak_live_regs < best_cold_peak)) {
            best_cold_len = vr.length;
            best_cold_peak = vr.peak_live_regs;
            res.cold_valid = true;
            res.cold_length = vr.length;
            res.cold_peak_live_regs = vr.peak_live_regs;
            res.cold_fallback_targets = fb;
            res.cold_src_counts = sc;
            res.cold_program = std::move(pruned);

            if (cfg_.verbose) {
                double el = std::chrono::duration<double>(Clock::now() - t_start).count();
                std::fprintf(stderr,
                             "  [%s] COLD#%d BEST len=%d pk=%d P=%d prof=%d fb=%d sd3=%d sd4=%d (%.1fs)\n",
                             puzzle.id.c_str(), cold_idx, res.cold_length, res.cold_peak_live_regs,
                             rcfg.p_cap, rcfg.profile_id, fb,
                             sc[SRC_P4_STREAM_D3], sc[SRC_P4_STREAM_D4], el);
            }
        }
    }

    // ------------------------------------------------------------------------
    // Phase B: Warm-Prefix Rolling Resynthesis (when --init-csv provides a valid seed)
    // ------------------------------------------------------------------------
    int best_warm_len = std::numeric_limits<int>::max();
    int best_warm_peak = std::numeric_limits<int>::max();
    std::vector<TopCand> top_warm;

    if (have_warm) {
        int warm_idx = 0;
        while (true) {
            double elapsed = std::chrono::duration<double>(Clock::now() - t_start).count();
            if (elapsed >= cfg_.seconds_per_puzzle) break;
            if (warm_idx >= 64) break;

            const auto& ckpt = checkpoints[static_cast<size_t>(warm_idx) % checkpoints.size()];
            RolloutConfig rcfg = make_rollout_config(
                warm_idx, cfg_.seed ^ 0x55aa55aa12345678ULL, puzzle.registers, res.target_bits);
            rcfg.p_cap = std::min(rcfg.p_cap, 43);
            ++warm_idx;
            res.warm_checkpoints_tried++;

            std::vector<uint64_t> ckpt_uns;
            for (uint64_t tv : unique_targets) {
                if (ckpt.covered_vals.count(tv) == 0) ckpt_uns.push_back(tv);
            }
            PoolManager pm(puzzle, rcfg, ckpt, ckpt_uns);

            int fb = 0;
            std::array<int, kNumProbeSources> sc{};
            int ref_best = std::min(best_warm_len, res.init_length > 0 ? res.init_length : best_cold_len);
            int bb = (ref_best < std::numeric_limits<int>::max()) ? (ref_best + 8) : std::numeric_limits<int>::max();
            bool done = run_rollout(pm, rcfg, cfg_.seconds_per_puzzle, bb, /*allow_abort=*/true, false, fb, sc);
            if (!done) {
                res.rollouts_aborted++;
                continue;
            }

            auto pruned = PoolManager::prune_dead_instructions(puzzle, pm.program());
            auto vr = santa2026::verify_program(puzzle, pruned);
            if (!vr.valid) {
                vr = santa2026::verify_program(puzzle, pm.program());
                if (!vr.valid) {
                    res.rollouts_aborted++;
                    continue;
                }
                pruned = pm.program();
            }

            res.rollouts_completed++;
            res.warm_rollouts_completed++;

            TopCand tc;
            tc.len = vr.length;
            tc.peak = vr.peak_live_regs;
            tc.p_cap = rcfg.p_cap;
            tc.profile = rcfg.profile_id;
            tc.boot_style = rcfg.boot_style;
            tc.fb = fb;
            tc.warm_prefix_len = ckpt.prefix_len;
            tc.src_counts = sc;
            tc.prog = pruned;
            insert_top3(top_warm, std::move(tc));

            if (vr.length < best_warm_len || (vr.length == best_warm_len && vr.peak_live_regs < best_warm_peak)) {
                best_warm_len = vr.length;
                best_warm_peak = vr.peak_live_regs;
                res.warm_valid = true;
                res.warm_length = vr.length;
                res.warm_peak_live_regs = vr.peak_live_regs;
                res.warm_fallback_targets = fb;
                res.warm_src_counts = sc;
                res.warm_program = std::move(pruned);

                if (cfg_.verbose) {
                    double el = std::chrono::duration<double>(Clock::now() - t_start).count();
                    std::fprintf(stderr,
                                 "  [%s] WARM#%d(pre=%d) BEST len=%d (init=%d) pk=%d fb=%d sd3=%d sd4=%d (%.1fs)\n",
                                 puzzle.id.c_str(), warm_idx, ckpt.prefix_len, res.warm_length,
                                 res.init_length, res.warm_peak_live_regs, fb,
                                 sc[SRC_P4_STREAM_D3], sc[SRC_P4_STREAM_D4], el);
                }
            }
        }
    }

    // ------------------------------------------------------------------------
    // Post-search fast reg_sched compaction on top-3 cold & top-3 warm candidates
    // ------------------------------------------------------------------------
    auto compact_pool = [&](
        const std::vector<TopCand>& top,
        bool& valid_flag,
        int& out_len,
        int& out_peak,
        int& out_fb,
        std::array<int, kNumProbeSources>& out_src,
        std::vector<santa2026::Instruction>& out_prog,
        int& out_pcap,
        int& out_prof,
        int& out_boot,
        int& out_prelen,
        uint64_t seed_off) {
        if (!valid_flag) return;
        for (size_t ci = 0; ci < top.size(); ++ci) {
            auto cand_prog = top[ci].prog;
            int cand_pk = top[ci].peak;
            if (cfg_.enable_compact) {
                try_compact_with_reg_sched(puzzle, cand_prog, cand_pk, cfg_.seed + seed_off + ci * 7919ULL);
            }
            int clen = static_cast<int>(cand_prog.size());
            if (clen < out_len || (clen == out_len && cand_pk < out_peak)) {
                out_len = clen;
                out_peak = cand_pk;
                out_fb = top[ci].fb;
                out_src = top[ci].src_counts;
                out_prog = std::move(cand_prog);
                out_pcap = top[ci].p_cap;
                out_prof = top[ci].profile;
                out_boot = top[ci].boot_style;
                out_prelen = top[ci].warm_prefix_len;
            }
        }
    };

    int cold_pcap = 0, cold_prof = 0, cold_boot = 0, cold_pre = 0;
    if (!top_cold.empty()) {
        cold_pcap = top_cold[0].p_cap;
        cold_prof = top_cold[0].profile;
        cold_boot = top_cold[0].boot_style;
    }
    compact_pool(top_cold, res.cold_valid, res.cold_length, res.cold_peak_live_regs,
                 res.cold_fallback_targets, res.cold_src_counts, res.cold_program,
                 cold_pcap, cold_prof, cold_boot, cold_pre, 0ULL);

    int warm_pcap = 0, warm_prof = 0, warm_boot = 0, warm_pre = 0;
    if (!top_warm.empty()) {
        warm_pcap = top_warm[0].p_cap;
        warm_prof = top_warm[0].profile;
        warm_boot = top_warm[0].boot_style;
        warm_pre = top_warm[0].warm_prefix_len;
    }
    compact_pool(top_warm, res.warm_valid, res.warm_length, res.warm_peak_live_regs,
                 res.warm_fallback_targets, res.warm_src_counts, res.warm_program,
                 warm_pcap, warm_prof, warm_boot, warm_pre, 100003ULL);

    // Pick overall best between pure-cold and warm-prefix
    if (res.cold_valid) {
        res.valid = true;
        res.length = res.cold_length;
        res.peak_live_regs = res.cold_peak_live_regs;
        res.best_p_cap = cold_pcap;
        res.best_profile = cold_prof;
        res.best_boot_style = cold_boot;
        res.best_fallback_targets = res.cold_fallback_targets;
        res.best_from_warm = false;
        res.best_warm_prefix_len = 0;
        res.best_src_counts = res.cold_src_counts;
        res.program = res.cold_program;
    }
    if (res.warm_valid &&
        (!res.valid || res.warm_length < res.length ||
         (res.warm_length == res.length && res.warm_peak_live_regs < res.peak_live_regs))) {
        res.valid = true;
        res.length = res.warm_length;
        res.peak_live_regs = res.warm_peak_live_regs;
        res.best_p_cap = warm_pcap;
        res.best_profile = warm_prof;
        res.best_boot_style = warm_boot;
        res.best_fallback_targets = res.warm_fallback_targets;
        res.best_from_warm = true;
        res.best_warm_prefix_len = warm_pre;
        res.best_src_counts = res.warm_src_counts;
        res.program = res.warm_program;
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
        res.avg_stream_d3_ms = sum_sd3_ms * inv;
        res.avg_stream_d4_ms = sum_sd4_ms * inv;
        res.avg_resolve_ms = sum_resolve_ms * inv;
    }
    res.elapsed_sec = std::chrono::duration<double>(Clock::now() - t_start).count();
    return res;
}

}  // namespace rolling_synth_v4
