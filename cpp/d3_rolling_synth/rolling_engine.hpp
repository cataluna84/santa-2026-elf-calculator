#pragma once

#include "d3_table.hpp"
#include "exact_verify.hpp"
#include "mitm_search.hpp"
#include "types.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <map>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace d3rs {

struct EngineConfig {
    int k_init = 30;
    int k_max = 44;
    std::size_t max_d3 = 50000000;
    bool include_d1_d1 = true;
    bool enable_rolling = true;
    bool inject_bonus = true;
    int rebuild_batch = 1;
    double time_limit_sec = 165.0;
    int threads = 4;
    uint64_t seed = 42;
    SearchParams search_params;
};

struct TargetSolveRecord {
    uint64_t target = 0;
    int cost = 0;
    int bank_size_at_solve = 0;
    std::size_t d3_size_at_solve = 0;
    std::string template_name;
};

struct SolveResult {
    std::string puzzle_id;
    bool valid = false;
    int total_ops = 0;
    int raw_ops_before_dce = 0;
    int bank_setup_ops = 0;
    int targets_total = 0;
    int peak_live_regs = 0;
    int dead_ops_removed = 0;
    double elapsed_sec = 0.0;
    double total_table_build_sec = 0.0;
    double total_search_sec = 0.0;
    int table_rebuilds = 0;
    std::size_t max_d1_seen = 0;
    std::size_t max_d2_seen = 0;
    std::size_t max_d3_unique_seen = 0;
    std::size_t max_d3_kept_seen = 0;
    std::map<int, int> cost_hist;          // exact op cost -> count of targets
    std::map<std::string, int> tpl_hist;   // template_name -> count of targets
    std::vector<TargetSolveRecord> records;
    std::vector<Instruction> program;
    std::string error;
};

class RollingEngine {
public:
    static std::vector<Instruction> build_multiscale_bank(
        const Puzzle& p,
        int target_k,
        uint64_t seed,
        std::vector<uint64_t>& bank_vals,
        std::vector<int>& bank_regs,
        std::vector<int>& scratch_regs,
        std::array<uint64_t, kMaxRegisters>& shadow_regs,
        std::unordered_set<uint64_t>& covered_targets) {
        const int R = p.registers;
        const int max_allowed_k = std::max(1, R - 3);
        const int goal_k = std::min(target_k, max_allowed_k);

        bank_vals.clear();
        bank_regs.clear();
        scratch_regs.clear();
        shadow_regs.fill(0);

        std::unordered_set<uint64_t> target_set(p.targets.begin(), p.targets.end());
        std::unordered_set<uint64_t> in_bank;

        for (std::size_t i = 0; i < p.starting_values.size(); ++i) {
            uint64_t v = p.starting_values[i];
            shadow_regs[i] = v;
            if (target_set.count(v)) covered_targets.insert(v);
            if (!in_bank.count(v) && static_cast<int>(bank_vals.size()) < max_allowed_k) {
                bank_vals.push_back(v);
                bank_regs.push_back(static_cast<int>(i));
                in_bank.insert(v);
            } else {
                scratch_regs.push_back(static_cast<int>(i));
            }
        }
        for (int r = static_cast<int>(p.starting_values.size()); r < R; ++r) {
            scratch_regs.push_back(r);
        }

        std::vector<Instruction> setup_ins;
        auto push_op = [&](Op op, int ri, int rj) -> bool {
            if (scratch_regs.size() <= 3) return false;
            uint64_t out = 0;
            if (!try_apply(op, shadow_regs[static_cast<std::size_t>(ri)],
                           shadow_regs[static_cast<std::size_t>(rj)], p.value_limit, out)) {
                return false;
            }
            if (in_bank.count(out)) return false;
            int dst = scratch_regs.back();
            scratch_regs.pop_back();
            setup_ins.push_back({op, ri, rj, dst});
            shadow_regs[static_cast<std::size_t>(dst)] = out;
            bank_vals.push_back(out);
            bank_regs.push_back(dst);
            in_bank.insert(out);
            if (target_set.count(out)) covered_targets.insert(out);
            return true;
        };

        // Ensure 1 is in B.
        if (!in_bank.count(1) && !bank_regs.empty() && static_cast<int>(bank_vals.size()) < goal_k) {
            push_op(Op::Div, bank_regs[0], bank_regs[0]);
        }
        // Ensure 2 is in B (when value_limit >= 2).
        if (p.value_limit >= 2 && !in_bank.count(2) && static_cast<int>(bank_vals.size()) < goal_k) {
            int r1 = -1;
            for (std::size_t i = 0; i < bank_vals.size(); ++i) {
                if (bank_vals[i] == 1) {
                    r1 = bank_regs[i];
                    break;
                }
            }
            if (r1 >= 0) push_op(Op::Add, r1, r1);
        }

        const double max_log = std::log2(static_cast<double>(std::max<uint64_t>(2, p.value_limit)));

        // Grow bank greedily to goal_k maximizing log2-scale coverage + odd/coprime richness.
        while (static_cast<int>(bank_vals.size()) < goal_k && scratch_regs.size() > 3) {
            std::vector<double> sorted_logs;
            sorted_logs.reserve(bank_vals.size() + 2);
            sorted_logs.push_back(0.0);
            int small_cnt = 0;
            for (uint64_t v : bank_vals) {
                sorted_logs.push_back(std::log2(static_cast<double>(v)));
                if (v <= 64) ++small_cnt;
            }
            sorted_logs.push_back(max_log);
            std::sort(sorted_logs.begin(), sorted_logs.end());

            // Find the single largest log2 gap.
            double gap_lo = 0.0, gap_hi = max_log, max_gap = -1.0;
            for (std::size_t k = 0; k + 1 < sorted_logs.size(); ++k) {
                double g = sorted_logs[k + 1] - sorted_logs[k];
                if (g > max_gap) {
                    max_gap = g;
                    gap_lo = sorted_logs[k];
                    gap_hi = sorted_logs[k + 1];
                }
            }
            const double gap_mid = 0.5 * (gap_lo + gap_hi);

            double best_score = -1e18;
            bool found = false;
            Op best_op = Op::Add;
            int best_ri = 0, best_rj = 0;

            auto eval_cand = [&](Op op, int ri, int rj, uint64_t a, uint64_t b) {
                uint64_t v = 0;
                if (!try_apply(op, a, b, p.value_limit, v)) return;
                if (in_bank.count(v)) return;
                double score = 0.0;
                if (target_set.count(v) && !covered_targets.count(v)) {
                    score = 1e9;
                } else {
                    double lv = std::log2(static_cast<double>(v));
                    double d_min = 1e9;
                    for (uint64_t bv : bank_vals) {
                        double d = std::abs(lv - std::log2(static_cast<double>(bv)));
                        if (d < d_min) d_min = d;
                    }
                    score = d_min * 10.0;
                    if (max_gap > 1.0 && lv > gap_lo && lv < gap_hi) {
                        double rel = 1.0 - std::abs(lv - gap_mid) / (0.5 * max_gap);
                        score += 3.5 * std::max(0.0, rel);
                    }
                    if (v & 1ULL) score += 1.5;
                    score -= 0.35 * static_cast<double>(std::countr_zero(v));
                    if (small_cnt < 7 && v >= 3 && v <= 64 && (v & 1ULL)) {
                        score += 2.2;
                    }
                    // Tiny deterministic tie-break jitter for multi-seed diversity.
                    uint64_t h = mix64(v ^ (seed * 0x9e3779b97f4a7c15ULL));
                    score += static_cast<double>(h & 0xFFFFU) * 1e-6;
                }
                if (score > best_score) {
                    best_score = score;
                    found = true;
                    best_op = op;
                    best_ri = ri;
                    best_rj = rj;
                }
            };

            const std::size_t nb = bank_vals.size();
            for (std::size_t i = 0; i < nb; ++i) {
                uint64_t a = bank_vals[i];
                int ri = bank_regs[i];
                for (std::size_t j = i; j < nb; ++j) {
                    uint64_t b = bank_vals[j];
                    int rj = bank_regs[j];
                    eval_cand(Op::Add, ri, rj, a, b);
                    eval_cand(Op::Mul, ri, rj, a, b);
                    if (a > b) eval_cand(Op::Sub, ri, rj, a, b);
                    else if (b > a) eval_cand(Op::Sub, rj, ri, b, a);
                    if (a >= b && (a % b == 0)) eval_cand(Op::Div, ri, rj, a, b);
                    if (i != j && b >= a && (b % a == 0)) eval_cand(Op::Div, rj, ri, b, a);
                }
            }

            if (!found) break;
            if (!push_op(best_op, best_ri, best_rj)) break;
        }
        return setup_ins;
    }

    static SolveResult solve(const Puzzle& p, const EngineConfig& cfg) {
        using Clock = std::chrono::steady_clock;
        const auto t_start = Clock::now();

        SolveResult res;
        res.puzzle_id = p.id;
        std::unordered_set<uint64_t> unique_targets(p.targets.begin(), p.targets.end());
        res.targets_total = static_cast<int>(unique_targets.size());

        const int R = p.registers;
        const int max_allowed_k = std::max(1, R - 3);
        const int k_max = std::min(cfg.k_max, max_allowed_k);
        const int k_init = std::min(cfg.k_init, k_max);

        std::vector<uint64_t> bank_vals;
        std::vector<int> bank_regs;
        std::vector<int> scratch_regs;
        std::array<uint64_t, kMaxRegisters> shadow_regs{};
        std::unordered_set<uint64_t> covered;

        std::vector<Instruction> prog = build_multiscale_bank(
            p, k_init, cfg.seed, bank_vals, bank_regs, scratch_regs, shadow_regs, covered);
        res.bank_setup_ops = static_cast<int>(prog.size());

        std::vector<uint64_t> unsolved;
        for (uint64_t t : unique_targets) {
            if (!covered.count(t)) unsolved.push_back(t);
        }
        std::sort(unsolved.begin(), unsolved.end());

        // Track last step each bank slot was added (for gentle LRU tie-breaking on eviction).
        std::vector<int> bank_age(bank_vals.size(), 0);
        int step_counter = 0;

        auto min_log_dist_excluding = [&](double lv, int skip_idx) -> double {
            double dmin = 1e9;
            for (std::size_t i = 0; i < bank_vals.size(); ++i) {
                if (static_cast<int>(i) == skip_idx) continue;
                double d = std::abs(lv - std::log2(static_cast<double>(bank_vals[i])));
                if (d < dmin) dmin = d;
            }
            return dmin;
        };

        auto inject_value = [&](uint64_t val, int phys_reg, bool is_target, int protected_reg) -> bool {
            if (val == 0 || val > p.value_limit) return false;
            // Ensure phys_reg is currently in scratch_regs and actually holds val.
            auto sit = std::find(scratch_regs.begin(), scratch_regs.end(), phys_reg);
            if (sit == scratch_regs.end()) return false;
            if (shadow_regs[static_cast<std::size_t>(phys_reg)] != val) return false;
            for (uint64_t bv : bank_vals) {
                if (bv == val) return false;
            }

            // Free growth slot while |B| < k_max (always leaving at least R - k_max >= 3 scratch regs).
            if (static_cast<int>(bank_vals.size()) < k_max && scratch_regs.size() > 3) {
                scratch_regs.erase(sit);
                bank_vals.push_back(val);
                bank_regs.push_back(phys_reg);
                bank_age.push_back(++step_counter);
                return true;
            }

            if (static_cast<int>(bank_vals.size()) < k_max) return false;

            // Find most crowded unprotected victim in B.
            int victim = -1;
            double best_crowd = 1e18;
            int victim_age = 1000000000;
            for (std::size_t i = 0; i < bank_vals.size(); ++i) {
                uint64_t bv = bank_vals[i];
                int br = bank_regs[i];
                if (bv == 1 || bv == 2 || br == protected_reg) continue;
                double d = min_log_dist_excluding(std::log2(static_cast<double>(bv)), static_cast<int>(i));
                // Slightly protect very small odd anchors (3, 5, 7) if needed.
                if (bv <= 7) d += 0.4;
                if (d < best_crowd - 1e-9 || (std::abs(d - best_crowd) <= 1e-9 && bank_age[i] < victim_age)) {
                    best_crowd = d;
                    victim = static_cast<int>(i);
                    victim_age = bank_age[i];
                }
            }
            if (victim < 0) return false;

            if (!is_target) {
                double new_d = min_log_dist_excluding(std::log2(static_cast<double>(val)), victim);
                if (new_d < best_crowd * 1.30) return false;
            }

            // Swap victim physical reg back into scratch_regs, put phys_reg into bank[victim].
            int old_reg = bank_regs[static_cast<std::size_t>(victim)];
            *sit = old_reg;
            bank_vals[static_cast<std::size_t>(victim)] = val;
            bank_regs[static_cast<std::size_t>(victim)] = phys_reg;
            bank_age[static_cast<std::size_t>(victim)] = ++step_counter;
            return true;
        };

        D3Table tbl;
        bool need_rebuild = true;
        int commits_since_rebuild = 0;

        while (!unsolved.empty()) {
            const double elapsed_so_far = std::chrono::duration<double>(Clock::now() - t_start).count();
            const bool low_time = (cfg.time_limit_sec > 0.0 && elapsed_so_far > cfg.time_limit_sec * 0.72);
            const bool urgent_time = (cfg.time_limit_sec > 0.0 && elapsed_so_far > cfg.time_limit_sec * 0.90);

            int cur_batch = cfg.rebuild_batch;
            if (low_time) cur_batch = std::max(cur_batch, 3);
            if (urgent_time) cur_batch = 1000;

            if (need_rebuild) {
                const auto tb0 = Clock::now();
                tbl.build(bank_vals, bank_regs, p.value_limit, cfg.max_d3, cfg.include_d1_d1, cfg.threads);
                res.total_table_build_sec += std::chrono::duration<double>(Clock::now() - tb0).count();
                res.table_rebuilds++;
                res.max_d1_seen = std::max(res.max_d1_seen, tbl.stats.d1_unique);
                res.max_d2_seen = std::max(res.max_d2_seen, tbl.stats.d2_unique);
                res.max_d3_unique_seen = std::max(res.max_d3_unique_seen, tbl.stats.d3_unique_exact);
                res.max_d3_kept_seen = std::max(res.max_d3_kept_seen, tbl.stats.d3_kept);
                need_rebuild = false;
                commits_since_rebuild = 0;
            }

            SearchParams sp = cfg.search_params;
            if (low_time) {
                sp.d3_b_d2_window = std::min<std::size_t>(sp.d3_b_d2_window, 8000);
                sp.d3_b_d3_window = std::min<std::size_t>(sp.d3_b_d3_window, 5000);
                sp.d3_d1_d2_window = std::min<std::size_t>(sp.d3_d1_d2_window, 16);
                sp.d3_d1_d3_window = std::min<std::size_t>(sp.d3_d1_d3_window, 12);
            }
            if (urgent_time) {
                sp.d3_b_d2_window = 2000;
                sp.d3_b_d3_window = 1000;
                sp.d3_d1_d2_window = 4;
                sp.d3_d1_d3_window = 4;
                sp.enable_factor_templates = false;
            }

            // Iterative cost-deepening across ALL remaining unsolved targets in parallel!
            const auto ts0 = Clock::now();
            TargetSolution chosen;
            int chosen_u_idx = -1;

            const int nu = static_cast<int>(unsolved.size());
            const int n_thr = std::max(1, std::min(cfg.threads, nu));

            for (int tier = 0; tier <= 10; ++tier) {
                std::vector<TargetSolution> tier_hits(static_cast<std::size_t>(nu));
#ifdef _OPENMP
#pragma omp parallel for num_threads(n_thr) schedule(dynamic, 1)
#endif
                for (int u = 0; u < nu; ++u) {
                    tier_hits[static_cast<std::size_t>(u)] =
                        search_target_at_cost(tbl, unsolved[static_cast<std::size_t>(u)], tier, scratch_regs, sp);
                }

                // Pick best hit at this tier (preferring lowest exact emitted op count,
                // then largest target value to seed high-scale anchors early!).
                for (int u = 0; u < nu; ++u) {
                    const auto& h = tier_hits[static_cast<std::size_t>(u)];
                    if (!h.found) continue;
                    if (!chosen.found || h.cost < chosen.cost ||
                        (h.cost == chosen.cost && h.target > chosen.target)) {
                        chosen = h;
                        chosen_u_idx = u;
                    }
                }
                if (chosen.found) break;
            }

            // Fallback: pick shortest Horner-D3 solution across unsolved targets.
            if (!chosen.found) {
                std::vector<TargetSolution> fb_hits(static_cast<std::size_t>(nu));
#ifdef _OPENMP
#pragma omp parallel for num_threads(n_thr) schedule(dynamic, 1)
#endif
                for (int u = 0; u < nu; ++u) {
                    fb_hits[static_cast<std::size_t>(u)] =
                        solve_horner_d3_fallback(tbl, unsolved[static_cast<std::size_t>(u)], scratch_regs);
                }
                for (int u = 0; u < nu; ++u) {
                    const auto& h = fb_hits[static_cast<std::size_t>(u)];
                    if (!h.found) continue;
                    if (!chosen.found || h.cost < chosen.cost) {
                        chosen = h;
                        chosen_u_idx = u;
                    }
                }
            }
            res.total_search_sec += std::chrono::duration<double>(Clock::now() - ts0).count();

            if (!chosen.found || chosen_u_idx < 0) {
                res.error = "Failed to synthesize target " + std::to_string(unsolved[0]);
                break;
            }

            // Execute and validate chosen instructions on shadow_regs!
            for (const auto& ins : chosen.instructions) {
                uint64_t out = 0;
                if (!try_apply(ins.op, shadow_regs[static_cast<std::size_t>(ins.i)],
                               shadow_regs[static_cast<std::size_t>(ins.j)], p.value_limit, out)) {
                    res.error = "Internal error: invalid emitted instruction for template " + chosen.template_name;
                    return res;
                }
                shadow_regs[static_cast<std::size_t>(ins.d)] = out;
                prog.push_back(ins);
                if (unique_targets.count(out) && !covered.count(out)) {
                    covered.insert(out);
                }
            }
            if (shadow_regs[static_cast<std::size_t>(chosen.result_reg)] != chosen.target) {
                res.error = "Internal error: result_reg mismatch for template " + chosen.template_name;
                return res;
            }
            covered.insert(chosen.target);

            res.cost_hist[chosen.cost]++;
            res.tpl_hist[chosen.template_name]++;
            res.records.push_back({
                chosen.target,
                chosen.cost,
                static_cast<int>(bank_vals.size()),
                tbl.d3.size(),
                chosen.template_name,
            });

            // Remove all newly covered targets from unsolved.
            unsolved.erase(
                std::remove_if(unsolved.begin(), unsolved.end(),
                               [&](uint64_t t) { return covered.count(t) > 0; }),
                unsolved.end());

            // Zero-Cost Rolling Bank Feedback!
            if (cfg.enable_rolling && !unsolved.empty()) {
                bool changed = false;
                if (chosen.cost > 0) {
                    if (inject_value(chosen.target, chosen.result_reg, true, chosen.bonus_reg)) {
                        changed = true;
                    }
                }
                if (cfg.inject_bonus && chosen.bonus_val > 0 && chosen.bonus_reg >= 0 &&
                    chosen.bonus_reg != chosen.result_reg) {
                    if (inject_value(chosen.bonus_val, chosen.bonus_reg, false, chosen.result_reg)) {
                        changed = true;
                    }
                }
                if (changed) {
                    ++commits_since_rebuild;
                    if (commits_since_rebuild >= cur_batch) {
                        need_rebuild = true;
                    }
                }
            }
        }

        res.raw_ops_before_dce = static_cast<int>(prog.size());
        prog = eliminate_dead_ops(p, prog);
        res.dead_ops_removed = res.raw_ops_before_dce - static_cast<int>(prog.size());

        VerifyReport vr = verify_exact(p, prog);
        res.valid = vr.valid;
        res.total_ops = vr.length;
        res.peak_live_regs = vr.peak_live_regs;
        res.program = std::move(prog);
        if (!vr.valid && res.error.empty()) {
            res.error = vr.error + " (step=" + std::to_string(vr.error_step) + ")";
        }
        res.elapsed_sec = std::chrono::duration<double>(Clock::now() - t_start).count();
        return res;
    }
};

}  // namespace d3rs
