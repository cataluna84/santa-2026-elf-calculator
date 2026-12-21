#pragma once

#include "cone_search.hpp"
#include "d3_table.hpp"
#include "exact_verify.hpp"
#include "types.hpp"
#include "warm_dag.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <map>
#include <unordered_set>
#include <vector>

namespace d3wc {

struct TemplateStats {
    int alg_hits = 0;
    int accepted_wins = 0;
    int accepted_ties = 0;
    int ops_saved = 0;
    int reg_rejects = 0;
};

struct ConeSizeStats {
    int attempted = 0;
    int alg_hits = 0;
    int accepted_wins = 0;
    int ops_saved = 0;
    int reg_rejects = 0;
};

struct ConeHistBucket {
    int all = 0;
    int target = 0;
    int hub = 0;
};

struct CollapseConfig {
    int max_bank = 44;
    int min_cone = 3;
    std::size_t max_d3 = 50000000;
    double seconds_per_puzzle = 140.0;
    int num_threads = 4;
    uint64_t seed = 10001;
    bool enable_skeleton_pass = true;
    bool enable_diverse_pass = true;
    bool enable_tie_break = true;
};

struct CollapseResult {
    std::string puzzle_id;
    bool valid = false;
    int init_ops = 0;
    int final_ops = 0;
    int delta_ops = 0;
    int init_peak_live = 0;
    int final_peak_live = 0;
    int delta_peak_live = 0;

    std::map<int, ConeHistBucket> init_cone_hist;
    int cones_attempted = 0;
    int passes_completed = 0;
    int tables_built = 0;
    int d3_tables_built = 0;
    std::size_t sum_d3_size = 0;
    std::size_t max_d3_size = 0;

    int strict_alg_hits = 0;
    int cones_with_strict_hit = 0;
    int accepted_op_wins = 0;
    int accepted_peak_ties = 0;
    int reg_rejects_total = 0;
    int reg_reject_cones = 0;

    int target_wins = 0;
    int hub_wins = 0;
    int cascade_wins = 0;
    int skeleton_wins = 0;
    int local_wins = 0;
    int diverse_wins = 0;
    std::array<int, 4> sched_tier_counts{};  // index 1, 2, 3

    std::array<TemplateStats, static_cast<std::size_t>(TemplateKind::Count)> per_template{};
    std::map<int, ConeSizeStats> per_cone_size;

    double table_build_ms = 0.0;
    double search_ms = 0.0;
    double sched_ms = 0.0;
    double total_ms = 0.0;

    std::vector<Instruction> program;
};

inline CollapseResult run_warm_collapse(
    const Puzzle& p,
    const std::vector<Instruction>& init_prog,
    const CollapseConfig& cfg) {
    using Clock = std::chrono::steady_clock;
    const auto t_start = Clock::now();

    CollapseResult res;
    res.puzzle_id = p.id;

    std::vector<Instruction> cur_prog = eliminate_dead_ops(p, init_prog);
    auto init_vr = verify_exact(p, cur_prog);
    if (!init_vr.valid) {
        // Fallback to unpruned init_prog if somehow invalid (should never happen).
        cur_prog = init_prog;
        init_vr = verify_exact(p, cur_prog);
    }
    res.init_ops = static_cast<int>(init_prog.size());
    res.init_peak_live = verify_exact(p, init_prog).peak_live_regs;
    if (!init_vr.valid) {
        res.final_ops = res.init_ops;
        res.final_peak_live = res.init_peak_live;
        res.program = cur_prog;
        res.total_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_start).count();
        return res;
    }

    int cur_ops = init_vr.length;
    int cur_peak = init_vr.peak_live_regs;
    uint64_t rng_seed = cfg.seed ^ mix64(static_cast<uint64_t>(cur_ops) + p.value_limit);

    auto elapsed_sec = [&]() -> double {
        return std::chrono::duration<double>(Clock::now() - t_start).count();
    };
    auto time_left = [&]() -> bool {
        return elapsed_sec() < cfg.seconds_per_puzzle;
    };

    // Record exact initial cone-size histogram on the initial WarmDag.
    WarmDag dag;
    dag.build(p, cur_prog);
    for (int u = dag.n_starts; u < dag.num_nodes; ++u) {
        ConeInfo ci = compute_exclusive_cone(dag, u);
        auto& hb = res.init_cone_hist[ci.size()];
        hb.all++;
        if (ci.root_is_target) hb.target++;
        else hb.hub++;
    }

    ConeSearchConfig scfg;
    scfg.num_threads = cfg.num_threads;

    D3Table cached_tbl;
    bool has_cached_tbl = false;

    auto ensure_table = [&](const BankSelection& bs, bool need_d3) -> const D3Table& {
        uint64_t sig = D3Table::compute_signature(bs.vals, need_d3);
        if (has_cached_tbl && cached_tbl.signature == sig && (!need_d3 || cached_tbl.has_d3) &&
            cached_tbl.bank_nodes == bs.nodes) {
            return cached_tbl;
        }
        const auto tb0 = Clock::now();
        cached_tbl.build(bs.vals, bs.nodes, p.value_limit, need_d3, cfg.max_d3, true, cfg.num_threads);
        res.table_build_ms += std::chrono::duration<double, std::milli>(Clock::now() - tb0).count();
        has_cached_tbl = true;
        res.tables_built++;
        if (need_d3) {
            res.d3_tables_built++;
            res.sum_d3_size += cached_tbl.d3.size();
            if (cached_tbl.d3.size() > res.max_d3_size) res.max_d3_size = cached_tbl.d3.size();
        }
        return cached_tbl;
    };

    // Evaluate search candidates on a single cone u; returns true if cur_prog was updated!
    auto evaluate_cone = [&](const ConeInfo& cone, const D3Table& tbl, uint64_t forbidden_mask,
                             int pass_idx, int bank_source) -> bool {
        const int csize = cone.size();
        res.cones_attempted++;
        auto& cstat = res.per_cone_size[csize];
        cstat.attempted++;

        bool want_tie = cfg.enable_tie_break && (csize <= 6 || cur_peak >= 46);
        int max_cost = want_tie ? std::min(csize, 8) : std::min(csize - 1, 8);
        if (max_cost < 0) return false;

        const auto ts0 = Clock::now();
        auto cands = search_cone_replacements(dag, cone, tbl, max_cost, forbidden_mask, scfg);
        res.search_ms += std::chrono::duration<double, std::milli>(Clock::now() - ts0).count();
        if (cands.empty()) return false;

        // Sort candidates by raw_cost ascending so we try cheapest strict wins first!
        std::sort(cands.begin(), cands.end(), [](const ReplacementDag& a, const ReplacementDag& b) {
            return a.nodes.size() < b.nodes.size();
        });

        bool cone_had_strict_hit = false;
        bool cone_accepted = false;

        for (const auto& cand : cands) {
            const int tk_idx = static_cast<int>(cand.kind);
            rng_seed = mix64(rng_seed + static_cast<uint64_t>(cone.root) * 131ULL + static_cast<uint64_t>(tk_idx));
            auto so = splice_and_schedule(p, cur_ops, cur_peak, dag, cone, cand, rng_seed);
            res.sched_ms += so.sched_ms;

            const bool is_strict_alg_hit = (so.spliced_ops > 0 && so.spliced_ops < cur_ops);
            if (is_strict_alg_hit) {
                cone_had_strict_hit = true;
                res.strict_alg_hits++;
                res.per_template[static_cast<std::size_t>(tk_idx)].alg_hits++;
                cstat.alg_hits++;
            }

            if (so.improved_ops) {
                const int saved = cur_ops - so.final_ops;
                cur_prog = std::move(so.program);
                cur_ops = so.final_ops;
                cur_peak = so.final_peak_live;
                dag.build(p, cur_prog);
                has_cached_tbl = false;  // DAG node indices changed!

                res.accepted_op_wins++;
                res.per_template[static_cast<std::size_t>(tk_idx)].accepted_wins++;
                res.per_template[static_cast<std::size_t>(tk_idx)].ops_saved += saved;
                cstat.accepted_wins++;
                cstat.ops_saved += saved;
                if (cone.root_is_target) res.target_wins++;
                else res.hub_wins++;
                if (pass_idx >= 2) res.cascade_wins++;
                if (bank_source == 0) res.skeleton_wins++;
                else if (bank_source == 1) res.local_wins++;
                else res.diverse_wins++;
                if (so.sched_tier >= 1 && so.sched_tier <= 3) {
                    res.sched_tier_counts[static_cast<std::size_t>(so.sched_tier)]++;
                }
                cone_accepted = true;
                break;
            }
            if (so.improved_peak_tie) {
                cur_prog = std::move(so.program);
                cur_ops = so.final_ops;
                cur_peak = so.final_peak_live;
                dag.build(p, cur_prog);
                has_cached_tbl = false;

                res.accepted_peak_ties++;
                res.per_template[static_cast<std::size_t>(tk_idx)].accepted_ties++;
                if (so.sched_tier >= 1 && so.sched_tier <= 3) {
                    res.sched_tier_counts[static_cast<std::size_t>(so.sched_tier)]++;
                }
                cone_accepted = true;
                break;
            }
            if (so.reg_rejected) {
                res.reg_rejects_total++;
                res.per_template[static_cast<std::size_t>(tk_idx)].reg_rejects++;
                cstat.reg_rejects++;
            }
        }

        if (cone_had_strict_hit) {
            res.cones_with_strict_hit++;
            if (!cone_accepted) res.reg_reject_cones++;
        }
        return cone_accepted;
    };

    // Helper: collect all cones of size >= min_c ordered largest-first (targets before hubs on ties).
    auto collect_cones = [&](int min_c) -> std::vector<ConeInfo> {
        std::vector<ConeInfo> cones;
        for (int u = dag.n_starts; u < dag.num_nodes; ++u) {
            ConeInfo ci = compute_exclusive_cone(dag, u);
            if (ci.size() >= min_c) cones.push_back(std::move(ci));
        }
        std::sort(cones.begin(), cones.end(), [](const ConeInfo& a, const ConeInfo& b) {
            if (a.size() != b.size()) return a.size() > b.size();
            if (a.root_is_target != b.root_is_target) return a.root_is_target > b.root_is_target;
            return a.root > b.root;
        });
        return cones;
    };

    // =================== MULTI-PASS CASCADE LOOP ===================
    int pass_idx = 0;
    bool tried_diverse = false;
    std::unordered_set<uint64_t> tried_local_root_sigs;
    std::unordered_set<uint64_t> tried_diverse_root_sigs;

    while (time_left()) {
        ++pass_idx;
        bool any_improved = false;

        // --- Phase A: Shared-Skeleton Global D3 Pass (1 table build -> sweeps ALL cones >= min_cone!) ---
        if (cfg.enable_skeleton_pass && time_left()) {
            for (int sk_round = 0; sk_round < 3 && time_left(); ++sk_round) {
                auto cones = collect_cones(cfg.min_cone);
                if (cones.empty()) break;
                BankSelection sk_bank = select_shared_skeleton_bank(dag, cfg.max_bank);
                if (sk_bank.vals.empty()) break;
                const bool need_d3 = (cones.front().size() >= 4);
                const D3Table& sk_tbl = ensure_table(sk_bank, need_d3);

                bool round_hit = false;
                for (const auto& cone : cones) {
                    if (!time_left()) break;
                    // Compute forbidden_mask: bank indices that lie inside C(u) U Desc(u).
                    uint64_t forb = 0ULL;
                    for (std::size_t bi = 0; bi < sk_tbl.bank_nodes.size(); ++bi) {
                        int bn = sk_tbl.bank_nodes[bi];
                        if (cone.in_cone[static_cast<std::size_t>(bn)] || cone.is_desc[static_cast<std::size_t>(bn)]) {
                            forb |= (1ULL << bi);
                        }
                    }
                    if (evaluate_cone(cone, sk_tbl, forb, pass_idx, 0)) {
                        any_improved = true;
                        round_hit = true;
                        break;  // DAG changed -> refresh cones & skeleton
                    }
                }
                if (!round_hit) break;
            }
        }

        // --- Phase B: Per-Cone Local-Live |B|<=44 Pass ---
        if (time_left()) {
            bool local_round_hit = true;
            while (local_round_hit && time_left()) {
                local_round_hit = false;
                auto cones = collect_cones(cfg.min_cone);
                for (const auto& cone : cones) {
                    if (!time_left()) break;
                    // Skip exact (root_val, cone_size, cur_ops) already scanned in local mode if DAG didn't change.
                    uint64_t rsig = mix64(cone.root_val ^ (static_cast<uint64_t>(cone.size()) << 48) ^ static_cast<uint64_t>(cur_ops));
                    if (tried_local_root_sigs.count(rsig)) continue;
                    tried_local_root_sigs.insert(rsig);

                    BankSelection bs = select_bank(dag, cone, cfg.max_bank, 0);
                    if (bs.vals.empty()) continue;
                    const bool need_d3 = (cone.size() >= 4);
                    const D3Table& tbl = ensure_table(bs, need_d3);
                    if (evaluate_cone(cone, tbl, 0ULL, pass_idx, 1)) {
                        any_improved = true;
                        local_round_hit = true;
                        tried_local_root_sigs.clear();
                        tried_diverse_root_sigs.clear();
                        tried_diverse = false;
                        break;  // restart scan on updated DAG!
                    }
                }
            }
        }

        res.passes_completed = pass_idx;
        if (any_improved) {
            continue;  // Cascade: re-run from Phase A on improved DAG!
        }

        // --- Phase C: Global-Diverse A(u) Pass (once local-live reaches fixed point!) ---
        if (cfg.enable_diverse_pass && !tried_diverse && time_left()) {
            tried_diverse = true;
            auto cones = collect_cones(std::max(4, cfg.min_cone));
            for (const auto& cone : cones) {
                if (!time_left()) break;
                uint64_t rsig = mix64(cone.root_val ^ (static_cast<uint64_t>(cone.size()) << 48) ^ static_cast<uint64_t>(cur_ops));
                if (tried_diverse_root_sigs.count(rsig)) continue;
                tried_diverse_root_sigs.insert(rsig);

                BankSelection bs = select_bank(dag, cone, cfg.max_bank, 1);
                if (bs.vals.empty()) continue;
                const D3Table& tbl = ensure_table(bs, true);
                if (evaluate_cone(cone, tbl, 0ULL, pass_idx + 1, 2)) {
                    any_improved = true;
                    tried_local_root_sigs.clear();
                    tried_diverse_root_sigs.clear();
                    tried_diverse = false;
                    break;
                }
            }
            if (any_improved) continue;
        }
        break;  // True fixed point reached!
    }

    auto final_vr = verify_exact(p, cur_prog);
    res.valid = final_vr.valid;
    res.final_ops = final_vr.length;
    res.delta_ops = res.final_ops - res.init_ops;
    res.final_peak_live = final_vr.peak_live_regs;
    res.delta_peak_live = res.final_peak_live - res.init_peak_live;
    res.program = std::move(cur_prog);
    res.total_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_start).count();
    return res;
}

}  // namespace d3wc
