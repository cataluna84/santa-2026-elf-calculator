#pragma once

// Clean-room C++20 Sequential D3-TwoPointer-MITM Synthesizer
// supporting Arm 1 (Cold-to-End) and Arm 2 (Macro-Suffix LNS with Mode 2A Full-State + post-DCE
// and Mode 2B DCE-First Clean Cut).

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <random>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#include "d3_table.hpp"
#include "dag_dce_packer.hpp"
#include "twoptr_matcher.hpp"
#include "verifier.hpp"

namespace d3_twoptr {

struct HitHistogram {
    int le4 = 0;
    int c5 = 0;
    int c6 = 0;
    int c7 = 0;
    int fallback_ops = 0;
    int targets_solved = 0;
    int total_steps_built = 0;
    double d3_build_ms = 0.0;
    double scan_c1_4_ms = 0.0;
    double scan_c5_ms = 0.0;
    double scan_c6_ms = 0.0;
    double scan_c7_ms = 0.0;
    std::size_t max_d2_size = 0;
    std::size_t max_d3_size = 0;
};

struct RunOutcome {
    bool valid = false;
    std::string label;
    int cut_pct = 0;
    int cut_step = 0;
    int prefix_ops_before_dce = 0;
    int prefix_ops_after_dce = 0;
    int rem_targets_at_cut = 0;
    int raw_total_ops = 0;
    int final_ops = 0;
    int final_peak_regs = 0;
    int dce_saved_ops = 0;
    double elapsed_sec = 0.0;
    HitHistogram hist{};
    std::vector<santa2026::Instruction> program;
};

struct SolverConfig {
    std::size_t d3_cap = 32000000U;
    int num_threads = 4;
    uint64_t seed = 440012ULL;
    double time_budget_sec = 420.0;
    int cold_seeds = 2;
    std::vector<int> cut_pcts = {30, 40, 50, 60, 70};
};

namespace synth_detail {

// Balanced 1-op Cold Ramp step when pool is small or max(K) is far below target scale.
inline bool pick_cold_ramp_step(
    const D3Table& tbl,
    const std::vector<uint64_t>& rem_targets,
    std::mt19937_64& rng,
    OpStep& step_out) {
    if (tbl.K.empty() || tbl.d1.empty()) return false;

    int max_t_bits = 1;
    for (uint64_t t : rem_targets) max_t_bits = std::max(max_t_bits, bit_len(t));

    // Ensure 1 is in K early (very helpful for ±1 nudges and exact scaling)
    if (!tbl.has_k(1ULL)) {
        const int i1 = tbl.find_d1(1ULL);
        if (i1 >= 0) {
            const D1Entry& e = tbl.d1[static_cast<std::size_t>(i1)];
            step_out = OpStep{e.op, tbl.K[e.a_idx], tbl.K[e.b_idx], e.val};
            return true;
        }
    }

    std::array<int, 16> bucket_cnt{};
    int max_k_bits = 0;
    for (uint64_t v : tbl.K) {
        const int bl = bit_len(v);
        max_k_bits = std::max(max_k_bits, bl);
        const int bkt = std::min(15, std::max(0, (bl - 1) / 4));
        ++bucket_cnt[static_cast<std::size_t>(bkt)];
    }

    // Score every D1 value: strongly prefer filling empty bit-buckets up to max_t_bits
    // and growing toward max_t_bits via squaring/multiplying!
    std::uniform_real_distribution<double> jitter(0.0, 0.25);
    double best_score = -1e18;
    int best_idx = -1;

    for (std::size_t i = 0U; i < tbl.d1.size(); ++i) {
        const uint64_t v = tbl.d1_vals[i];
        const int bl = bit_len(v);
        const int bkt = std::min(15, std::max(0, (bl - 1) / 4));
        double sc = 0.0;

        if (max_k_bits < max_t_bits - 4 && bl > max_k_bits) {
            sc += 6.0 + 1.5 * static_cast<double>(std::min(bl, max_t_bits) - max_k_bits);
        }
        if (bl <= max_t_bits) {
            if (bucket_cnt[static_cast<std::size_t>(bkt)] == 0) sc += 5.0;
            else sc += 1.5 / static_cast<double>(bucket_cnt[static_cast<std::size_t>(bkt)] + 1);
        }
        // Prefer odd/non-power-of-two diversity once > 4
        if (v > 4ULL && (v & 1ULL) != 0ULL) sc += 0.4;
        // Bonus if close to a remaining target
        for (uint64_t t : rem_targets) {
            const uint64_t d = (t > v) ? (t - v) : (v - t);
            if (d == 0ULL) sc += 1000.0;
            else if (bit_len(d) + 8 <= bit_len(t)) sc += 3.0;
        }
        sc += jitter(rng);
        if (sc > best_score) {
            best_score = sc;
            best_idx = static_cast<int>(i);
        }
    }

    if (best_idx < 0) return false;
    const D1Entry& e = tbl.d1[static_cast<std::size_t>(best_idx)];
    step_out = OpStep{e.op, tbl.K[e.a_idx], tbl.K[e.b_idx], e.val};
    return true;
}

// Residual Bridge Fallback:
// Finds the best (target T, anchor x in D1 U D2 U D3) minimizing residual r = |T - x| (with 1 <= r < T).
// Returns the sub-DAG steps to materialize `x`, plus `anchor_val = x`, `bridge_goal = r`, `parent_target = T`.
struct BridgeChoice {
    bool ok = false;
    uint64_t parent_target = 0ULL;
    uint64_t anchor_val = 0ULL;
    uint64_t bridge_goal = 0ULL;
    std::vector<OpStep> anchor_steps;
};

inline BridgeChoice pick_residual_bridge(
    const D3Table& tbl,
    const std::vector<uint64_t>& goals) {
    BridgeChoice best{};
    double best_key = 1e30;  // lower is better: prefer tiny residual r and cheap anchor x

    auto eval_anchor = [&](uint64_t T, uint64_t x, int tier, std::size_t idx) {
        if (x == 0ULL || x == T) return;
        const uint64_t r = (T > x) ? (T - x) : (x - T);
        if (r == 0ULL || r >= T) return;
        // Key = bit_len(r) + 1.8 * anchor_cost (so reducing r by >= 2 bits justifies 1 extra op)
        const int cost = tier;
        const double key = static_cast<double>(bit_len(r)) + 1.8 * static_cast<double>(cost);
        if (key < best_key) {
            best_key = key;
            best.ok = true;
            best.parent_target = T;
            best.anchor_val = x;
            best.bridge_goal = r;
            best.anchor_steps.clear();
            if (tier == 1) tbl.emit_d1(idx, best.anchor_steps);
            else if (tier == 2) tbl.emit_d2(idx, best.anchor_steps);
            else if (tier == 3) tbl.emit_d3(idx, best.anchor_steps);
        }
    };

    for (uint64_t T : goals) {
        // Check closest in K
        if (!tbl.K.empty()) {
            auto it = std::lower_bound(tbl.K.begin(), tbl.K.end(), T);
            if (it != tbl.K.end()) eval_anchor(T, *it, 0, 0U);
            if (it != tbl.K.begin()) eval_anchor(T, *std::prev(it), 0, 0U);
        }
        // Check closest in D1
        if (!tbl.d1_vals.empty()) {
            auto it = std::lower_bound(tbl.d1_vals.begin(), tbl.d1_vals.end(), T);
            if (it != tbl.d1_vals.end()) eval_anchor(T, *it, 1, static_cast<std::size_t>(it - tbl.d1_vals.begin()));
            if (it != tbl.d1_vals.begin()) {
                auto p = std::prev(it);
                eval_anchor(T, *p, 1, static_cast<std::size_t>(p - tbl.d1_vals.begin()));
            }
        }
        // Check closest in D2
        if (!tbl.d2_vals.empty()) {
            auto it = std::lower_bound(tbl.d2_vals.begin(), tbl.d2_vals.end(), T);
            if (it != tbl.d2_vals.end()) eval_anchor(T, *it, 2, static_cast<std::size_t>(it - tbl.d2_vals.begin()));
            if (it != tbl.d2_vals.begin()) {
                auto p = std::prev(it);
                eval_anchor(T, *p, 2, static_cast<std::size_t>(p - tbl.d2_vals.begin()));
            }
        }
        // Check closest in D3
        if (!tbl.d3_vals.empty()) {
            auto it = std::lower_bound(tbl.d3_vals.begin(), tbl.d3_vals.end(), T);
            if (it != tbl.d3_vals.end()) eval_anchor(T, *it, 3, static_cast<std::size_t>(it - tbl.d3_vals.begin()));
            if (it != tbl.d3_vals.begin()) {
                auto p = std::prev(it);
                eval_anchor(T, *p, 3, static_cast<std::size_t>(p - tbl.d3_vals.begin()));
            }
        }
    }

    return best;
}

}  // namespace synth_detail

// Core Sequential D3-TwoPointer Synthesizer from any starting state `(prefix_prog, pool, covered)`.
inline RunOutcome synthesize_sequential_d3(
    const santa2026::Puzzle& puzzle,
    const std::vector<santa2026::Instruction>& prefix_prog,
    RegPool pool,
    std::unordered_set<uint64_t> covered,
    D3Table& tbl,
    const SolverConfig& cfg,
    int eviction_profile,
    uint64_t run_seed,
    const std::string& label,
    int cut_pct,
    int cut_step,
    int prefix_ops_before_dce,
    double hard_deadline_sec) {
    using Clock = std::chrono::steady_clock;
    const auto t_start = Clock::now();

    RunOutcome out{};
    out.label = label;
    out.cut_pct = cut_pct;
    out.cut_step = cut_step;
    out.prefix_ops_before_dce = prefix_ops_before_dce;
    out.prefix_ops_after_dce = static_cast<int>(prefix_prog.size());

    std::vector<uint64_t> all_targets;
    all_targets.reserve(puzzle.targets.size());
    for (int64_t t : puzzle.targets) all_targets.push_back(static_cast<uint64_t>(t));
    std::sort(all_targets.begin(), all_targets.end());
    all_targets.erase(std::unique(all_targets.begin(), all_targets.end()), all_targets.end());

    auto build_rem = [&]() -> std::vector<uint64_t> {
        std::vector<uint64_t> rem;
        for (uint64_t t : all_targets) {
            if (covered.count(t) == 0U) rem.push_back(t);
        }
        return rem;
    };

    std::vector<uint64_t> rem = build_rem();
    out.rem_targets_at_cut = static_cast<int>(rem.size());

    std::vector<santa2026::Instruction> prog = prefix_prog;
    std::mt19937_64 rng(run_seed);

    // Optional active bridge chain: each entry {anchor_val, bridge_goal, parent_goal} means
    // once `bridge_goal` is in `pool`, `parent_goal = anchor_val ± bridge_goal` is 1 op away!
    struct BridgeLink {
        uint64_t anchor = 0ULL;
        uint64_t subgoal = 0ULL;
        uint64_t parent = 0ULL;
    };
    std::vector<BridgeLink> bridges;

    auto drain_ready_bridges = [&]() {
        bool progress = true;
        while (progress) {
            progress = false;
            for (std::size_t bi = bridges.size(); bi-- > 0U;) {
                const BridgeLink bl = bridges[bi];
                if (covered.count(bl.parent) != 0U || pool.has_val(bl.parent)) {
                    bridges.erase(bridges.begin() + static_cast<std::ptrdiff_t>(bi));
                    progress = true;
                    continue;
                }
                if (pool.has_val(bl.anchor) && pool.has_val(bl.subgoal)) {
                    uint8_t op = OP_ADD;
                    uint64_t a = bl.anchor;
                    uint64_t b = bl.subgoal;
                    if (bl.anchor + bl.subgoal == bl.parent) {
                        op = OP_ADD;
                    } else if (bl.anchor > bl.subgoal && bl.anchor - bl.subgoal == bl.parent) {
                        op = OP_SUB;
                    } else if (bl.subgoal > bl.anchor && bl.subgoal - bl.anchor == bl.parent) {
                        op = OP_SUB;
                        a = bl.subgoal;
                        b = bl.anchor;
                    } else {
                        bridges.erase(bridges.begin() + static_cast<std::ptrdiff_t>(bi));
                        continue;
                    }
                    std::unordered_set<uint64_t> prot;
                    for (const auto& other : bridges) {
                        prot.insert(other.anchor);
                        prot.insert(other.subgoal);
                    }
                    std::vector<OpStep> st{OpStep{op, a, b, bl.parent}};
                    if (pool.commit_steps(st, prot, rem, eviction_profile, rng, prog)) {
                        for (uint64_t t : rem) {
                            if (t == bl.parent) {
                                covered.insert(t);
                                ++out.hist.targets_solved;
                            }
                        }
                        bridges.erase(bridges.begin() + static_cast<std::ptrdiff_t>(bi));
                        rem = build_rem();
                        progress = true;
                    }
                }
            }
        }
    };

    const int max_iterations = 512;
    int iter = 0;

    while (!rem.empty() && iter < max_iterations && static_cast<int>(prog.size()) < santa2026::kMaxInstructions - 32) {
        ++iter;
        const double elapsed = std::chrono::duration<double>(Clock::now() - t_start).count();
        if (hard_deadline_sec > 0.0 && elapsed > hard_deadline_sec) {
            break;
        }

        drain_ready_bridges();
        if (rem.empty()) break;

        const std::vector<uint64_t> live = pool.live_values();
        int max_k_bits = 0;
        for (uint64_t v : live) max_k_bits = std::max(max_k_bits, bit_len(v));
        int max_t_bits = 0;
        for (uint64_t t : rem) max_t_bits = std::max(max_t_bits, bit_len(t));

        // Fast Cold Ramp while pool is still tiny and far below target scale (no need to build full D3 yet!)
        const bool need_cold_ramp = (live.size() < 14U) && (max_k_bits + 12 < max_t_bits);
        if (need_cold_ramp) {
            tbl.build(live, static_cast<uint64_t>(puzzle.value_limit), 0U, cfg.num_threads, false);
            // Check quick Cost <= 2 hit just in case
            CandidateHit quick = find_best_multitarget_hit(tbl, rem, cfg.num_threads, 2, nullptr);
            if (quick.valid && quick.marginal_ops <= 2) {
                std::unordered_set<uint64_t> prot;
                for (const auto& b : bridges) prot.insert(b.anchor);
                if (pool.commit_steps(quick.steps, prot, rem, eviction_profile, rng, prog)) {
                    for (const auto& st : quick.steps) {
                        for (uint64_t t : rem) {
                            if (st.out == t && covered.insert(t).second) {
                                ++out.hist.targets_solved;
                            }
                        }
                    }
                    ++out.hist.le4;
                    rem = build_rem();
                    continue;
                }
            }
            OpStep ramp{};
            if (synth_detail::pick_cold_ramp_step(tbl, rem, rng, ramp)) {
                std::unordered_set<uint64_t> prot;
                std::vector<OpStep> st{ramp};
                if (pool.commit_steps(st, prot, rem, eviction_profile, rng, prog)) {
                    ++out.hist.fallback_ops;
                    for (uint64_t t : rem) {
                        if (ramp.out == t && covered.insert(t).second) {
                            ++out.hist.targets_solved;
                        }
                    }
                    rem = build_rem();
                    continue;
                }
            }
        }

        // Build full D1 / D2 / D3 table
        tbl.build(live, static_cast<uint64_t>(puzzle.value_limit), cfg.d3_cap, cfg.num_threads, true);
        ++out.hist.total_steps_built;
        out.hist.d3_build_ms += tbl.last_stats.d1_ms + tbl.last_stats.d2_ms +
                                tbl.last_stats.d3_gen_ms + tbl.last_stats.d3_sort_ms +
                                tbl.last_stats.d3_dedup_ms;
        out.hist.max_d2_size = std::max(out.hist.max_d2_size, tbl.last_stats.n_d2);
        out.hist.max_d3_size = std::max(out.hist.max_d3_size, tbl.last_stats.n_d3);

        // Search all remaining targets (plus active bridge subgoals if any) simultaneously!
        std::vector<uint64_t> search_goals = rem;
        for (const auto& b : bridges) {
            if (!pool.has_val(b.subgoal)) search_goals.push_back(b.subgoal);
        }
        std::sort(search_goals.begin(), search_goals.end());
        search_goals.erase(std::unique(search_goals.begin(), search_goals.end()), search_goals.end());

        MatchTimings mt{};
        CandidateHit hit = find_best_multitarget_hit(tbl, search_goals, cfg.num_threads, 7, &mt);
        out.hist.scan_c1_4_ms += mt.c1_4_ms;
        out.hist.scan_c5_ms += mt.c5_ms;
        out.hist.scan_c6_ms += mt.c6_ms;
        out.hist.scan_c7_ms += mt.c7_ms;

        if (hit.valid) {
            std::unordered_set<uint64_t> prot;
            for (const auto& b : bridges) {
                prot.insert(b.anchor);
                prot.insert(b.subgoal);
            }
            if (pool.commit_steps(hit.steps, prot, rem, eviction_profile, rng, prog)) {
                if (hit.marginal_ops <= 4) ++out.hist.le4;
                else if (hit.marginal_ops == 5) ++out.hist.c5;
                else if (hit.marginal_ops == 6) ++out.hist.c6;
                else ++out.hist.c7;

                for (const auto& st : hit.steps) {
                    for (uint64_t t : rem) {
                        if (st.out == t && covered.insert(t).second) {
                            ++out.hist.targets_solved;
                        }
                    }
                }
                if (pool.has_val(hit.target)) {
                    for (uint64_t t : rem) {
                        if (t == hit.target && covered.insert(t).second) {
                            ++out.hist.targets_solved;
                        }
                    }
                }
                rem = build_rem();
                drain_ready_bridges();
                continue;
            }
        }

        // No <=7-op exact hit found: fallback!
        // If pool is still small (< 28 registers), emit a cold ramp step to enrich the pool first.
        if (live.size() < 28U) {
            OpStep ramp{};
            if (synth_detail::pick_cold_ramp_step(tbl, rem, rng, ramp)) {
                std::unordered_set<uint64_t> prot;
                for (const auto& b : bridges) prot.insert(b.anchor);
                std::vector<OpStep> st{ramp};
                if (pool.commit_steps(st, prot, rem, eviction_profile, rng, prog)) {
                    ++out.hist.fallback_ops;
                    for (uint64_t t : rem) {
                        if (ramp.out == t && covered.insert(t).second) {
                            ++out.hist.targets_solved;
                        }
                    }
                    rem = build_rem();
                    continue;
                }
            }
        }

        // Otherwise, apply Residual Bridge Fallback (mathematically guaranteed strict decrease of residual -> 100% coverage)
        // Prefer bridging an active subgoal if one exists, else the easiest remaining target.
        std::vector<uint64_t> bridge_candidates;
        if (!bridges.empty()) {
            bridge_candidates.push_back(bridges.back().subgoal);
        } else {
            bridge_candidates = rem;
        }

        auto bc = synth_detail::pick_residual_bridge(tbl, bridge_candidates);
        if (bc.ok) {
            std::unordered_set<uint64_t> prot;
            for (const auto& b : bridges) {
                prot.insert(b.anchor);
                prot.insert(b.subgoal);
            }
            const int before_len = static_cast<int>(prog.size());
            bool ok_commit = true;
            if (!bc.anchor_steps.empty()) {
                ok_commit = pool.commit_steps(bc.anchor_steps, prot, rem, eviction_profile, rng, prog);
            }
            if (ok_commit && pool.has_val(bc.anchor_val)) {
                out.hist.fallback_ops += static_cast<int>(prog.size()) - before_len;
                for (const auto& st : bc.anchor_steps) {
                    for (uint64_t t : rem) {
                        if (st.out == t && covered.insert(t).second) {
                            ++out.hist.targets_solved;
                        }
                    }
                }
                if (covered.count(bc.parent_target) == 0U && !pool.has_val(bc.parent_target)) {
                    bridges.push_back(BridgeLink{bc.anchor_val, bc.bridge_goal, bc.parent_target});
                }
                rem = build_rem();
                drain_ready_bridges();
                continue;
            }
        }

        // Ultimate safety fallback: single ramp step
        OpStep ramp{};
        if (synth_detail::pick_cold_ramp_step(tbl, rem, rng, ramp)) {
            std::unordered_set<uint64_t> prot;
            std::vector<OpStep> st{ramp};
            if (pool.commit_steps(st, prot, rem, eviction_profile, rng, prog)) {
                ++out.hist.fallback_ops;
                rem = build_rem();
                continue;
            }
        }
        break;
    }

    drain_ready_bridges();
    out.raw_total_ops = static_cast<int>(prog.size());

    // Final exact backward DCE + CSE + reg_sched compaction + strict santa2026::verify_program gate
    santa2026::VerifyResult vr{};
    int dce_saved = 0;
    std::vector<santa2026::Instruction> final_prog =
        compact_and_verify_program(puzzle, prog, run_seed ^ 0xA5A5A5A5ULL, vr, &dce_saved);

    out.valid = vr.valid && (vr.peak_live_regs <= puzzle.registers);
    out.final_ops = vr.valid ? vr.length : 999999;
    out.final_peak_regs = vr.valid ? vr.peak_live_regs : 99;
    out.dce_saved_ops = dce_saved;
    out.elapsed_sec = std::chrono::duration<double>(Clock::now() - t_start).count();
    if (out.valid) {
        out.program = std::move(final_prog);
    }
    return out;
}

// Runs Arm 1 (Cold-to-End) across `cfg.cold_seeds` diverse seeds/eviction profiles.
inline std::vector<RunOutcome> run_arm1_cold(
    const santa2026::Puzzle& puzzle,
    D3Table& tbl,
    const SolverConfig& cfg,
    double time_budget_sec) {
    using Clock = std::chrono::steady_clock;
    const auto t0 = Clock::now();
    std::vector<RunOutcome> results;

    for (int s = 0; s < cfg.cold_seeds; ++s) {
        const double spent = std::chrono::duration<double>(Clock::now() - t0).count();
        if (spent >= time_budget_sec) break;
        const double rem_time = std::max(10.0, time_budget_sec - spent);

        RegPool pool{};
        pool.init_from_puzzle(puzzle);
        std::unordered_set<uint64_t> covered;
        std::unordered_set<uint64_t> tset;
        for (int64_t t : puzzle.targets) tset.insert(static_cast<uint64_t>(t));
        for (int64_t sv : puzzle.starting_values) {
            if (tset.count(static_cast<uint64_t>(sv)) != 0U) {
                covered.insert(static_cast<uint64_t>(sv));
            }
        }

        const int profile = s % 3;
        const uint64_t rseed = cfg.seed + 1009ULL * static_cast<uint64_t>(s + 1);
        auto outcome = synthesize_sequential_d3(
            puzzle, {}, pool, covered, tbl, cfg, profile, rseed,
            "arm1_cold_s" + std::to_string(s), 0, 0, 0, rem_time);
        results.push_back(std::move(outcome));
    }
    return results;
}

// Runs Arm 2 (Macro-Suffix LNS on Head) across configured cut percentages in BOTH:
//   - Mode 2A (Full-State Cut + Post-DCE)
//   - Mode 2B (DCE-First Clean Cut — prune unused prefix ops BEFORE synthesis!)
inline std::vector<RunOutcome> run_arm2_macro_suffix(
    const santa2026::Puzzle& puzzle,
    const std::vector<santa2026::Instruction>& head_prog,
    D3Table& tbl,
    const SolverConfig& cfg,
    double time_budget_sec) {
    using Clock = std::chrono::steady_clock;
    const auto t0 = Clock::now();
    std::vector<RunOutcome> results;

    const int n_head = static_cast<int>(head_prog.size());
    if (n_head < 10) return results;

    // Deduplicate cut indices
    std::vector<std::pair<int, int>> cuts;  // (pct, cut_step)
    std::unordered_set<int> seen_steps;
    for (int pct : cfg.cut_pcts) {
        if (pct <= 5 || pct >= 95) continue;
        const int step = std::clamp((n_head * pct) / 100, 1, n_head - 1);
        if (seen_steps.insert(step).second) {
            cuts.push_back({pct, step});
        }
    }

    int run_idx = 0;
    for (const auto& [pct, cut_step] : cuts) {
        const double spent = std::chrono::duration<double>(Clock::now() - t0).count();
        if (spent >= time_budget_sec) break;

        std::vector<santa2026::Instruction> prefix(
            head_prog.begin(), head_prog.begin() + static_cast<std::ptrdiff_t>(cut_step));

        RegPool pool_full{};
        std::unordered_set<uint64_t> covered_prefix;
        if (!pool_full.replay_prefix(puzzle, prefix, covered_prefix)) {
            continue;
        }

        // Count unique unsolved targets
        std::unordered_set<uint64_t> uniq_t;
        for (int64_t t : puzzle.targets) uniq_t.insert(static_cast<uint64_t>(t));
        const int rem_cnt = static_cast<int>(uniq_t.size()) - static_cast<int>(covered_prefix.size());
        if (rem_cnt < 2) continue;

        // Mode 2A: Full-State Cut + Post-DCE
        {
            const double spent_now = std::chrono::duration<double>(Clock::now() - t0).count();
            if (spent_now < time_budget_sec) {
                const double rem_time = std::max(10.0, (time_budget_sec - spent_now) /
                                                       static_cast<double>(std::max<std::size_t>(1U, cuts.size())));
                const uint64_t rseed = cfg.seed + 7919ULL * static_cast<uint64_t>(++run_idx);
                auto res2a = synthesize_sequential_d3(
                    puzzle, prefix, pool_full, covered_prefix, tbl, cfg,
                    run_idx % 3, rseed,
                    "arm2a_full_p" + std::to_string(pct), pct, cut_step, cut_step,
                    std::min(time_budget_sec - spent_now, std::max(rem_time, 45.0)));
                results.push_back(std::move(res2a));
            }
        }

        // Mode 2B: DCE-First Clean Cut (only when >= 2 targets already covered in prefix)
        if (covered_prefix.size() >= 2U) {
            const double spent_now = std::chrono::duration<double>(Clock::now() - t0).count();
            if (spent_now < time_budget_sec) {
                std::vector<uint64_t> cov_vec(covered_prefix.begin(), covered_prefix.end());
                std::vector<santa2026::Instruction> pruned_prefix =
                    prune_dead_ops_straightline(puzzle, prefix, cov_vec);
                // Only run Mode 2B if DCE actually removed >= 2 dead prefix ops!
                if (static_cast<int>(pruned_prefix.size()) + 2 <= cut_step) {
                    RegPool pool_pruned{};
                    std::unordered_set<uint64_t> cov_chk;
                    if (pool_pruned.replay_prefix(puzzle, pruned_prefix, cov_chk) &&
                        cov_chk.size() >= covered_prefix.size()) {
                        const uint64_t rseed = cfg.seed + 7919ULL * static_cast<uint64_t>(++run_idx);
                        auto res2b = synthesize_sequential_d3(
                            puzzle, pruned_prefix, pool_pruned, cov_chk, tbl, cfg,
                            run_idx % 3, rseed,
                            "arm2b_dcefirst_p" + std::to_string(pct), pct, cut_step, cut_step,
                            std::min(time_budget_sec - spent_now, 60.0));
                        results.push_back(std::move(res2b));
                    }
                }
            }
        }
    }

    return results;
}

}  // namespace d3_twoptr
