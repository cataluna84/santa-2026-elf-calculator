#pragma once

// Multi-Island Value-Graph Triwalk Annealing + Cone-LNS + Joint-Hub + Soft-Register-Wall Engine.
// 100% clean-room C++20; directly integrates verifier.hpp and reg_sched.hpp.

#include "cross_merge.hpp"
#include "exact_d2_bilin.hpp"
#include "exact_d2_v10.hpp"
#include "pair_collapse.hpp"
#include "factor_collapse.hpp"
#include "hub_insert.hpp"
#include "io.hpp"
#include "internal_lll_hub.hpp"
#include "memetic_cross.hpp"
#include "midtree_rr.hpp"
#include "mitm3_local.hpp"
#include "rebuilder.hpp"
#include "seeder.hpp"
#include "soft_cap_rescue.hpp"
#include "value_set.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace triwalk {

struct EngineConfig {
    double seconds_per_puzzle = 5.0;
    uint64_t seed = 42ULL;
    int max_destroy = 3;
    bool enable_lateral = true;
    bool enable_hub_swap = true;
    bool enable_helper_drop = true;
    bool enable_d2_mitm = true;
    bool enable_splice = true;
    bool enable_soft_reg = true;
    bool enable_multi_island = true;
    bool enable_cold_island = true;
    bool enable_shifted_factor = true;
    bool enable_peak_shed = true;
    bool enable_rr2 = true;
    bool enable_cross_merge = true;
    bool enable_ils = true;
    bool enable_rrk = true;
    bool enable_hub_insert = true;
    bool enable_memetic = true;
    bool enable_d2_local = true;
    bool enable_peak48_decomp = true;
    bool enable_backbone_rrk = true;
    bool enable_mitm3 = true;
    bool enable_internal_lll = true;
    bool enable_midtree_rr = true;
    bool enable_exact_d2 = true;
    bool enable_v8_d2 = true;
    bool enable_move18 = true;
    bool enable_17d = true;
    bool enable_17e = true;
    bool enable_17f = true;
    bool enable_move19 = true;
    bool enable_gen_memetic = true;    // v10 Upgrade 1: Generational Multi-Island Memetic + Tabu-Hub Diverger
    bool enable_17g = true;            // v10 Upgrade 2: Move 17G (17E-S1 + 17F-Wide & internal rc>=2 hubs)
    bool enable_pair_collapse = true;  // v10 Upgrade 3: Move 20 Joint 2-Helper Pair-Collapse (2->0 / 2->1)
    int soft_reg_cap = 52;
    double soft_reg_lambda = 1.5;
    bool seed_only = false;
    bool cold_seed_only = false;
    int islands_per_puzzle = 1;
    bool verbose = false;
    std::string save_lineages_dir;
};

struct SolveStats {
    std::string id;
    std::string family;
    int n_targets = 0;
    int missing_lb = 0;
    int init_length = 0;
    int init_peak = 0;
    int best_length = 0;
    int best_peak = 0;
    double elapsed_sec = 0.0;
    uint64_t total_moves = 0;
    uint64_t cone_tries = 0;
    uint64_t cone_accepts = 0;
    uint64_t cone_improves = 0;
    uint64_t lateral_tries = 0;
    uint64_t lateral_accepts = 0;
    uint64_t lateral_improves = 0;
    uint64_t hub_tries = 0;
    uint64_t hub_accepts = 0;
    uint64_t hub_improves = 0;
    uint64_t hdrop_tries = 0;
    uint64_t hdrop_accepts = 0;
    uint64_t hdrop_improves = 0;
    uint64_t sfactor_tries = 0;
    uint64_t sfactor_accepts = 0;
    uint64_t sfactor_improves = 0;
    uint64_t peak_shed_tries = 0;
    uint64_t peak_shed_accepts = 0;
    uint64_t peak_shed_improves = 0;
    uint64_t peak_shed_drops = 0;
    uint64_t rr2_tries = 0;
    uint64_t rr2_accepts = 0;
    uint64_t rr2_improves = 0;
    uint64_t cross_merge_tries = 0;
    uint64_t cross_merge_accepts = 0;
    uint64_t cross_merge_improves = 0;
    uint64_t ils_kicks = 0;
    uint64_t ils_accepts = 0;
    uint64_t ils_improves = 0;
    uint64_t neutral_accepts = 0;
    uint64_t rrk_tries = 0;
    uint64_t rrk_accepts = 0;
    uint64_t rrk_improves = 0;
    uint64_t hub_insert_tries = 0;
    uint64_t hub_insert_accepts = 0;
    uint64_t hub_insert_improves = 0;
    uint64_t memetic_offspring = 0;
    uint64_t memetic_accepts = 0;
    uint64_t memetic_improves = 0;
    uint64_t peak48_decomp_accepts = 0;
    uint64_t backbone_rrk_tries = 0;
    uint64_t backbone_rrk_accepts = 0;
    uint64_t backbone_rrk_improves = 0;
    uint64_t mitm3_tries = 0;
    uint64_t mitm3_accepts = 0;
    uint64_t mitm3_improves = 0;
    uint64_t illl_tries = 0;
    uint64_t illl_accepts = 0;
    uint64_t illl_improves = 0;
    uint64_t mtrr_tries = 0;
    uint64_t mtrr_accepts = 0;
    uint64_t mtrr_improves = 0;
    uint64_t exact_d2_tries = 0;
    uint64_t exact_d2_hits_17a = 0;
    uint64_t exact_d2_hits_17b = 0;
    uint64_t exact_d2_hits_17b_rev = 0;
    uint64_t exact_d2_hits_17c = 0;
    uint64_t exact_d2_hits_17d = 0;
    uint64_t exact_d2_hits_17e = 0;
    uint64_t exact_d2_hits_17f = 0;
    uint64_t exact_d2_hits_17e_s1 = 0;
    uint64_t exact_d2_hits_17f_wide = 0;
    uint64_t exact_d2_accepts = 0;
    uint64_t exact_d2_improves = 0;
    uint64_t exact_d2_accepts_17b_rev = 0;
    uint64_t exact_d2_improves_17b_rev = 0;
    uint64_t exact_d2_accepts_17d = 0;
    uint64_t exact_d2_improves_17d = 0;
    uint64_t exact_d2_accepts_17e = 0;
    uint64_t exact_d2_improves_17e = 0;
    uint64_t exact_d2_accepts_17f = 0;
    uint64_t exact_d2_improves_17f = 0;
    uint64_t exact_d2_accepts_17e_s1 = 0;
    uint64_t exact_d2_improves_17e_s1 = 0;
    uint64_t exact_d2_saved_ops_17e_s1 = 0;
    uint64_t exact_d2_accepts_17f_wide = 0;
    uint64_t exact_d2_improves_17f_wide = 0;
    uint64_t exact_d2_saved_ops_17f_wide = 0;
    uint64_t move18_tries = 0;
    uint64_t move18_cf_pairs = 0;
    uint64_t move18_hits = 0;
    uint64_t move18_accepts = 0;
    uint64_t move18_improves = 0;
    uint64_t pair_collapse_tries = 0;
    uint64_t pair_collapse_pairs_tested = 0;
    uint64_t pair_collapse_hits_2to0 = 0;
    uint64_t pair_collapse_hits_2to1 = 0;
    uint64_t pair_collapse_accepts = 0;
    uint64_t pair_collapse_improves = 0;
    uint64_t pair_collapse_saved_ops = 0;
    uint64_t gen_memetic_rounds = 0;
    uint64_t gen_memetic_offspring = 0;
    uint64_t gen_memetic_accepts = 0;
    uint64_t gen_memetic_improves = 0;
    uint64_t gen_memetic_saved_ops = 0;
    uint64_t tabu_hub_tries = 0;
    uint64_t tabu_hub_accepts = 0;
    uint64_t tabu_hub_improves = 0;
    uint64_t tabu_hub_saved_ops = 0;
    uint64_t sweep_improves = 0;
    uint64_t soft_reg_accepts = 0;
    uint64_t splice_saves = 0;
    uint64_t thorough_rescues = 0;
    uint64_t soft_cap_rescue_tries = 0;
    uint64_t soft_cap_rescued_sched = 0;
    uint64_t soft_cap_rescued_remat = 0;
    bool used_init = false;
    bool cold_seed_won = false;
    bool memetic_won = false;
    bool gen_memetic_won = false;
    bool valid = false;
    std::string error;
};

struct LineageRecord {
    int island = 0;
    double elapsed_sec = 0.0;
    int length = 0;
    int peak = 0;
    std::vector<uint64_t> values;
};

struct SolveOutcome {
    std::vector<reg_sched::Instruction> best_program;
    std::vector<uint64_t> best_values;
    DualVerifyOutcome verify;
    SolveStats stats;
    std::vector<LineageRecord> lineages;
};

namespace detail {

using SteadyClock = std::chrono::steady_clock;

inline double elapsed_sec(SteadyClock::time_point t0) {
    return std::chrono::duration<double>(SteadyClock::now() - t0).count();
}

struct RecentHashRing {
    static constexpr std::size_t kCap = 512;
    std::array<uint64_t, kCap> buf{};
    std::size_t head = 0;
    std::size_t count = 0;

    void clear() noexcept { head = 0; count = 0; }

    bool contains(uint64_t h) const noexcept {
        for (std::size_t i = 0; i < count; ++i) {
            if (buf[i] == h) return true;
        }
        return false;
    }

    void push(uint64_t h) noexcept {
        buf[head] = h;
        head = (head + 1) % kCap;
        if (count < kCap) ++count;
    }
};

// Fast O(1) 2-generation Zobrist tabu ring (covers 2,048..4,096 most recent visited value sets!)
struct RecentTabuRing {
    static constexpr std::size_t kGenCap = 2048;
    StampedU64Set cur_gen;
    StampedU64Set prev_gen;
    bool inited = false;

    void init() {
        cur_gen.init(kGenCap + 64);
        prev_gen.init(kGenCap + 64);
        inited = true;
    }

    void clear() noexcept {
        if (inited) {
            cur_gen.clear();
            prev_gen.clear();
        }
    }

    bool contains(uint64_t h) const noexcept {
        if (!inited) return false;
        return cur_gen.contains(h) || prev_gen.contains(h);
    }

    void push(uint64_t h) {
        if (!inited) init();
        if (cur_gen.count >= kGenCap) {
            std::swap(cur_gen, prev_gen);
            cur_gen.clear();
        }
        cur_gen.insert(h);
    }
};

// Compute structural cone concentration: (max private cone cost, sum of squared private cone costs)
inline std::pair<int, int64_t> compute_cone_concentration(const std::vector<int>& costs) noexcept {
    int mx = 0;
    int64_t sum_sq = 0;
    for (int c : costs) {
        if (c > mx) mx = c;
        sum_sq += static_cast<int64_t>(c) * static_cast<int64_t>(c);
    }
    return {mx, sum_sq};
}

// Compute symmetric difference cardinality between two sorted value vectors
inline int sorted_sym_diff_count(const std::vector<uint64_t>& a, const std::vector<uint64_t>& b) noexcept {
    std::size_t i = 0, j = 0;
    int diff = 0;
    while (i < a.size() && j < b.size()) {
        if (a[i] < b[j]) { ++diff; ++i; }
        else if (b[j] < a[i]) { ++diff; ++j; }
        else { ++i; ++j; }
    }
    diff += static_cast<int>((a.size() - i) + (b.size() - j));
    return diff;
}

// Move 12 (Triwalk v5): Exact backward-liveness Peak-48 Decompression profile (< 1 us per schedule!)
struct PeakProfile {
    int peak_live = 0;
    int near_peak_steps = 0;  // steps with live_width >= num_registers - 1 (i.e. >= 47)
    int at_peak_steps = 0;    // steps with live_width >= num_registers (i.e. >= 48)
};

inline PeakProfile compute_peak_profile(
    const PuzzleContext& ctx,
    const std::vector<reg_sched::Instruction>& prog) noexcept {
    PeakProfile prof;
    const int n_ops = static_cast<int>(prog.size());
    if (n_ops == 0) return prof;
    const int near_thr = ctx.num_registers - 1;
    const int peak_thr = ctx.num_registers;

    uint64_t live_after = 0ULL;
    for (int t = n_ops - 1; t >= 0; --t) {
        const auto& ins = prog[static_cast<std::size_t>(t)];
        if (ins.i >= 64 || ins.j >= 64 || ins.d >= 64) {
            return PeakProfile{ctx.num_registers + 1, n_ops, n_ops};
        }
        const uint64_t bi = 1ULL << ins.i;
        const uint64_t bj = 1ULL << ins.j;
        const uint64_t bd = 1ULL << ins.d;
        const int write_w = std::popcount(live_after | bd);
        live_after = (live_after & ~bd) | bi | bj;
        const int before_w = std::popcount(live_after);
        const int step_w = std::max(write_w, before_w);
        if (step_w > prof.peak_live) prof.peak_live = step_w;
        if (step_w >= near_thr) ++prof.near_peak_steps;
        if (step_w >= peak_thr) ++prof.at_peak_steps;
    }
    return prof;
}

// Lexicographic (len, peak_live, near_peak_steps, at_peak_steps) comparison at peak >= num_regs - 1
inline bool is_peak_lex_better(
    int len_a,
    const PeakProfile& pa,
    int len_b,
    const PeakProfile& pb,
    int num_regs) noexcept {
    if (len_a != len_b) return len_a < len_b;
    if (pa.peak_live != pb.peak_live) return pa.peak_live < pb.peak_live;
    if (pa.peak_live >= num_regs - 1) {
        if (pa.near_peak_steps != pb.near_peak_steps) return pa.near_peak_steps < pb.near_peak_steps;
        if (pa.at_peak_steps != pb.at_peak_steps) return pa.at_peak_steps < pb.at_peak_steps;
    }
    return false;
}

// Fast order-preserving linear-scan splice scheduler (~30-80 us).
// Preserves the low-register production order of `incumbent_prog` for surviving values
// and splices newly added values across 3 placement policies (eager, just-in-time, end).
// Eliminates false peak>48 rejections on 50-60 bit register-tight DAGs.
inline reg_sched::ScheduleResult try_splice_schedule(
    const PuzzleContext& ctx,
    const std::vector<uint64_t>& cand_V,
    const std::vector<reg_sched::Instruction>& incumbent_prog,
    ClosureScratch& sc) {
    reg_sched::ScheduleResult best_out;
    if (incumbent_prog.empty() || ctx.num_registers > 64) return best_out;

    ClosureDag dag;
    if (!run_forward_closure(ctx, cand_V, ctx.unique_targets, dag, sc, false)) {
        return best_out;
    }
    build_dag_children(dag);

    const int N = static_cast<int>(dag.vals.size());
    if (N == 0) return best_out;

    // Replay incumbent_prog to record BOTH step order AND exact (op, va, vb) recipe!
    struct IncRecipe {
        int step = -1;
        reg_sched::Op op = reg_sched::Op::Add;
        uint64_t va = 0;
        uint64_t vb = 0;
    };
    std::unordered_map<uint64_t, IncRecipe> inc_rec;
    inc_rec.reserve(incumbent_prog.size() * 2 + 16);
    {
        std::vector<uint64_t> regs(static_cast<std::size_t>(ctx.num_registers), 0ULL);
        for (std::size_t i = 0; i < ctx.spec.starting_values.size(); ++i) {
            regs[i] = ctx.spec.starting_values[i];
        }
        for (std::size_t step = 0; step < incumbent_prog.size(); ++step) {
            const auto& ins = incumbent_prog[step];
            const uint64_t va = regs[ins.i];
            const uint64_t vb = regs[ins.j];
            uint64_t out_v = 0ULL;
            if (!reg_sched::eval_op(ins.op, va, vb, ctx.value_limit, out_v)) break;
            regs[ins.d] = out_v;
            if (!inc_rec.count(out_v)) {
                inc_rec.emplace(out_v, IncRecipe{static_cast<int>(step), ins.op, va, vb});
            }
        }
    }

    // Incumbent-Edge Grafting: for every surviving non-start node whose incumbent parents
    // are both present in dag and have strictly earlier incumbent step rank (starts have rank -1),
    // graft the incumbent's EXACT (op, pred_a, pred_b) edges! This preserves live ranges verbatim
    // (guaranteed 100% cycle-free among grafted nodes; verified acyclic by Kahn below).
    std::vector<int> node_inc(static_cast<std::size_t>(N), -1);
    for (int i = 0; i < N; ++i) {
        if (dag.is_start[static_cast<std::size_t>(i)]) continue;
        auto it = inc_rec.find(dag.vals[static_cast<std::size_t>(i)]);
        if (it != inc_rec.end()) node_inc[static_cast<std::size_t>(i)] = it->second.step;
    }

    auto rank_of = [&](int idx) -> int {
        if (dag.is_start[static_cast<std::size_t>(idx)]) return -1;
        return node_inc[static_cast<std::size_t>(idx)];
    };

    bool grafted_any = false;
    for (int i = 0; i < N; ++i) {
        if (dag.is_start[static_cast<std::size_t>(i)] || node_inc[static_cast<std::size_t>(i)] < 0) continue;
        auto it = inc_rec.find(dag.vals[static_cast<std::size_t>(i)]);
        if (it == inc_rec.end()) continue;
        const auto& rec = it->second;
        uint64_t ia_u64 = 0, ib_u64 = 0;
        if (sc.val_to_idx.find(rec.va, ia_u64) && sc.val_to_idx.find(rec.vb, ib_u64)) {
            int ia = static_cast<int>(ia_u64);
            int ib = static_cast<int>(ib_u64);
            int ra = rank_of(ia);
            int rb = rank_of(ib);
            if (ia != i && ib != i &&
                (dag.is_start[static_cast<std::size_t>(ia)] || (ra >= 0 && ra < rec.step)) &&
                (dag.is_start[static_cast<std::size_t>(ib)] || (rb >= 0 && rb < rec.step))) {
                dag.pred_a[static_cast<std::size_t>(i)] = ia;
                dag.pred_b[static_cast<std::size_t>(i)] = ib;
                dag.op[static_cast<std::size_t>(i)] = rec.op;
                dag.is_unit_op[static_cast<std::size_t>(i)] = 0;
                grafted_any = true;
            }
        }
    }

    // Rebuild children adjacency list after grafting edges
    if (grafted_any) {
        for (int i = 0; i < N; ++i) dag.children[static_cast<std::size_t>(i)].clear();
        for (int i = 0; i < N; ++i) {
            if (dag.is_start[static_cast<std::size_t>(i)] || dag.is_unit_op[static_cast<std::size_t>(i)]) continue;
            int pa = dag.pred_a[static_cast<std::size_t>(i)];
            int pb = dag.pred_b[static_cast<std::size_t>(i)];
            if (pa >= 0) dag.children[static_cast<std::size_t>(pa)].push_back(i);
            if (pb >= 0 && pb != pa) dag.children[static_cast<std::size_t>(pb)].push_back(i);
        }
    }

    // Identify active nodes (backward closure from targets) so dead nodes aren't scheduled
    std::vector<uint8_t> active(static_cast<std::size_t>(N), 0);
    std::vector<int> stack;
    stack.reserve(static_cast<std::size_t>(N));
    for (int i = 0; i < N; ++i) {
        if (dag.is_target[static_cast<std::size_t>(i)] && dag.reached[static_cast<std::size_t>(i)]) {
            active[static_cast<std::size_t>(i)] = 1;
            stack.push_back(i);
        }
    }
    while (!stack.empty()) {
        int u = stack.back();
        stack.pop_back();
        if (dag.is_start[static_cast<std::size_t>(u)] || dag.is_unit_op[static_cast<std::size_t>(u)]) continue;
        int pa = dag.pred_a[static_cast<std::size_t>(u)];
        int pb = dag.pred_b[static_cast<std::size_t>(u)];
        if (pa >= 0 && !active[static_cast<std::size_t>(pa)]) {
            active[static_cast<std::size_t>(pa)] = 1;
            stack.push_back(pa);
        }
        if (pb >= 0 && !active[static_cast<std::size_t>(pb)]) {
            active[static_cast<std::size_t>(pb)] = 1;
            stack.push_back(pb);
        }
    }

    // Compute earliest surviving descendant step for Policy 1 (Just-In-Time splice)
    const int M_inc = static_cast<int>(incumbent_prog.size());
    std::vector<int> jit_prio(static_cast<std::size_t>(N), M_inc * 2 + 1000);
    for (int i = 0; i < N; ++i) {
        if (active[static_cast<std::size_t>(i)] && node_inc[static_cast<std::size_t>(i)] >= 0) {
            jit_prio[static_cast<std::size_t>(i)] = node_inc[static_cast<std::size_t>(i)] * 2;
        }
    }
    for (int pass = 0; pass < 8; ++pass) {
        bool changed = false;
        for (int u = 0; u < N; ++u) {
            if (!active[static_cast<std::size_t>(u)] || dag.is_start[static_cast<std::size_t>(u)] ||
                node_inc[static_cast<std::size_t>(u)] >= 0) continue;
            int best_ch = jit_prio[static_cast<std::size_t>(u)];
            for (int c : dag.children[static_cast<std::size_t>(u)]) {
                if (active[static_cast<std::size_t>(c)]) {
                    best_ch = std::min(best_ch, jit_prio[static_cast<std::size_t>(c)] - 1);
                }
            }
            if (best_ch < jit_prio[static_cast<std::size_t>(u)]) {
                jit_prio[static_cast<std::size_t>(u)] = best_ch;
                changed = true;
            }
        }
        if (!changed) break;
    }

    auto try_policy = [&](int policy) -> reg_sched::ScheduleResult {
        reg_sched::ScheduleResult out;
        std::vector<int> indeg(static_cast<std::size_t>(N), 0);
        std::vector<int> prio(static_cast<std::size_t>(N), 0);
        int non_start_active = 0;

        std::vector<int> rem_uses(static_cast<std::size_t>(N), 0);
        for (int i = 0; i < N; ++i) {
            if (!active[static_cast<std::size_t>(i)] || dag.is_start[static_cast<std::size_t>(i)]) continue;
            ++non_start_active;
            int pa = dag.pred_a[static_cast<std::size_t>(i)];
            int pb = dag.pred_b[static_cast<std::size_t>(i)];
            int d = 0;
            if (!dag.is_unit_op[static_cast<std::size_t>(i)]) {
                if (pa >= 0) {
                    ++rem_uses[static_cast<std::size_t>(pa)];
                    if (!dag.is_start[static_cast<std::size_t>(pa)]) ++d;
                }
                if (pb >= 0 && pb != pa) {
                    ++rem_uses[static_cast<std::size_t>(pb)];
                    if (!dag.is_start[static_cast<std::size_t>(pb)]) ++d;
                }
            }
            indeg[static_cast<std::size_t>(i)] = d;

            if (policy == 0) {
                // Eager: emit newly added nodes immediately when ready; surviving in incumbent order
                prio[static_cast<std::size_t>(i)] = (node_inc[static_cast<std::size_t>(i)] >= 0)
                                                        ? (node_inc[static_cast<std::size_t>(i)] + 1000)
                                                        : i;
            } else if (policy == 1 || policy == 3) {
                // Just-In-Time (Policy 1) / Live-Pressure-Aware JIT (Policy 3)
                prio[static_cast<std::size_t>(i)] = jit_prio[static_cast<std::size_t>(i)];
            } else {
                // Late/Clustered: preserve surviving order first, emit new nodes at end
                prio[static_cast<std::size_t>(i)] = (node_inc[static_cast<std::size_t>(i)] >= 0)
                                                        ? node_inc[static_cast<std::size_t>(i)]
                                                        : (M_inc + 1000 + i);
            }
        }

        // Priority Kahn's topological sort (Policy 3 prioritizes register-freeing nodes!)
        std::vector<int> ready;
        ready.reserve(static_cast<std::size_t>(non_start_active) + 4);
        for (int i = 0; i < N; ++i) {
            if (active[static_cast<std::size_t>(i)] &&
                !dag.is_start[static_cast<std::size_t>(i)] &&
                indeg[static_cast<std::size_t>(i)] == 0) {
                ready.push_back(i);
            }
        }

        std::vector<int> ord;
        ord.reserve(static_cast<std::size_t>(non_start_active));
        std::vector<int> emit_step(static_cast<std::size_t>(N), -1000);
        int cur_ord_step = 0;
        while (!ready.empty()) {
            std::size_t best_pos = 0;
            int best_score = std::numeric_limits<int>::max();
            for (std::size_t k = 0; k < ready.size(); ++k) {
                int cand = ready[k];
                int sc_val = prio[static_cast<std::size_t>(cand)];
                if (policy == 3 || policy == 4) {
                    int delta = (rem_uses[static_cast<std::size_t>(cand)] > 0) ? 1 : 0;
                    int recent_bonus = 0;
                    if (!dag.is_unit_op[static_cast<std::size_t>(cand)]) {
                        int pa = dag.pred_a[static_cast<std::size_t>(cand)];
                        int pb = dag.pred_b[static_cast<std::size_t>(cand)];
                        if (pa >= 0 && rem_uses[static_cast<std::size_t>(pa)] == 1) --delta;
                        if (pb >= 0 && pb != pa && rem_uses[static_cast<std::size_t>(pb)] == 1) --delta;
                        if (policy == 4) {
                            if (pa >= 0 && cur_ord_step - emit_step[static_cast<std::size_t>(pa)] <= 4) recent_bonus -= 60000;
                            if (pb >= 0 && cur_ord_step - emit_step[static_cast<std::size_t>(pb)] <= 4) recent_bonus -= 60000;
                        }
                    }
                    sc_val = (delta + 2) * 100000 + recent_bonus + prio[static_cast<std::size_t>(cand)];
                }
                if (sc_val < best_score) {
                    best_score = sc_val;
                    best_pos = k;
                }
            }
            int u = ready[best_pos];
            ready[best_pos] = ready.back();
            ready.pop_back();
            emit_step[static_cast<std::size_t>(u)] = cur_ord_step++;
            ord.push_back(u);

            if (!dag.is_unit_op[static_cast<std::size_t>(u)]) {
                int pa = dag.pred_a[static_cast<std::size_t>(u)];
                int pb = dag.pred_b[static_cast<std::size_t>(u)];
                if (pa >= 0) --rem_uses[static_cast<std::size_t>(pa)];
                if (pb >= 0 && pb != pa) --rem_uses[static_cast<std::size_t>(pb)];
            }
            for (int c : dag.children[static_cast<std::size_t>(u)]) {
                if (!active[static_cast<std::size_t>(c)] || dag.is_start[static_cast<std::size_t>(c)]) continue;
                if (--indeg[static_cast<std::size_t>(c)] == 0) {
                    ready.push_back(c);
                }
            }
        }
        if (static_cast<int>(ord.size()) != non_start_active) return out;

        // Exact linear-scan 48-register allocation with in-place dead operand reuse
        // PLUS bounded Belady parent-live recomputation rescue (up to 4 spills when peak = 49..52)!
        std::vector<int> last_use(static_cast<std::size_t>(N), -1);
        std::vector<std::vector<int>> use_steps(static_cast<std::size_t>(N));
        for (int step = 0; step < non_start_active; ++step) {
            int u = ord[static_cast<std::size_t>(step)];
            if (dag.is_unit_op[static_cast<std::size_t>(u)]) continue;
            int pa = dag.pred_a[static_cast<std::size_t>(u)];
            int pb = dag.pred_b[static_cast<std::size_t>(u)];
            if (pa >= 0) {
                last_use[static_cast<std::size_t>(pa)] = step;
                use_steps[static_cast<std::size_t>(pa)].push_back(step);
            }
            if (pb >= 0 && pb != pa) {
                last_use[static_cast<std::size_t>(pb)] = step;
                use_steps[static_cast<std::size_t>(pb)].push_back(step);
            }
        }

        std::vector<int> reg_of(static_cast<std::size_t>(N), -1);
        std::vector<int> owner_of(static_cast<std::size_t>(ctx.num_registers), -1);
        uint64_t live_mask = 0ULL;
        uint64_t init_mask = 0ULL;
        const int max_regs = ctx.num_registers;
        const uint64_t all_regs_mask = (max_regs >= 64) ? ~0ULL : ((1ULL << max_regs) - 1ULL);

        for (std::size_t s = 0; s < ctx.spec.starting_values.size(); ++s) {
            init_mask |= (1ULL << s);
            uint64_t sv = ctx.spec.starting_values[s];
            uint64_t idx_u64 = 0;
            if (sc.val_to_idx.find(sv, idx_u64)) {
                int nid = static_cast<int>(idx_u64);
                if (reg_of[static_cast<std::size_t>(nid)] < 0 && last_use[static_cast<std::size_t>(nid)] >= 0) {
                    reg_of[static_cast<std::size_t>(nid)] = static_cast<int>(s);
                    owner_of[s] = nid;
                    live_mask |= (1ULL << s);
                }
            }
        }

        int peak_live = std::popcount(live_mask);
        int recomp_used = 0;
        const int max_recomp = 4;
        std::vector<reg_sched::Instruction> prog;
        prog.reserve(static_cast<std::size_t>(non_start_active) + 8);

        auto next_use_after = [&](int nid, int cur_step) -> int {
            const auto& us = use_steps[static_cast<std::size_t>(nid)];
            auto it = std::upper_bound(us.begin(), us.end(), cur_step);
            return (it == us.end()) ? -1 : *it;
        };

        // Helper: evict 1 farthest-next-use non-start node whose parents stay live through its last use!
        auto spill_one = [&](int cur_step, int forbid_a, int forbid_b) -> int {
            if (recomp_used >= max_recomp) return -1;
            int best_r = -1;
            int best_far = -1;
            for (int r = 0; r < max_regs; ++r) {
                if ((live_mask & (1ULL << r)) == 0ULL) continue;
                int nid = owner_of[static_cast<std::size_t>(r)];
                if (nid < 0 || nid == forbid_a || nid == forbid_b) continue;
                if (dag.is_start[static_cast<std::size_t>(nid)]) continue;
                // Can we recompute nid in 1 op at its next use?
                bool can_recomp = false;
                if (dag.is_unit_op[static_cast<std::size_t>(nid)]) {
                    can_recomp = true;
                } else {
                    int ppa = dag.pred_a[static_cast<std::size_t>(nid)];
                    int ppb = dag.pred_b[static_cast<std::size_t>(nid)];
                    if (ppa >= 0 && ppb >= 0 &&
                        reg_of[static_cast<std::size_t>(ppa)] >= 0 &&
                        reg_of[static_cast<std::size_t>(ppb)] >= 0 &&
                        last_use[static_cast<std::size_t>(ppa)] >= last_use[static_cast<std::size_t>(nid)] &&
                        last_use[static_cast<std::size_t>(ppb)] >= last_use[static_cast<std::size_t>(nid)]) {
                        can_recomp = true;
                    }
                }
                if (!can_recomp) continue;
                int nu = next_use_after(nid, cur_step);
                if (nu > best_far) {
                    best_far = nu;
                    best_r = r;
                }
            }
            if (best_r < 0) return -1;
            int nid = owner_of[static_cast<std::size_t>(best_r)];
            reg_of[static_cast<std::size_t>(nid)] = -1;
            owner_of[static_cast<std::size_t>(best_r)] = -1;
            live_mask &= ~(1ULL << best_r);
            return best_r;
        };

        // Helper: materialize a spilled node right before it is consumed (1 instruction!)
        auto ensure_loaded = [&](int nid, int cur_step, int forbid_other) -> bool {
            if (reg_of[static_cast<std::size_t>(nid)] >= 0) return true;
            if (recomp_used >= max_recomp || dag.is_start[static_cast<std::size_t>(nid)]) return false;
            int dst_r = -1;
            uint64_t avail = all_regs_mask & ~live_mask;
            if (avail != 0ULL) {
                dst_r = std::countr_zero(avail);
            } else {
                dst_r = spill_one(cur_step, nid, forbid_other);
            }
            if (dst_r < 0 || dst_r >= max_regs) return false;

            if (dag.is_unit_op[static_cast<std::size_t>(nid)]) {
                uint64_t any_r = (live_mask != 0ULL) ? live_mask : init_mask;
                if (any_r == 0ULL) return false;
                int r0 = std::countr_zero(any_r);
                prog.push_back(reg_sched::Instruction{
                    reg_sched::Op::Div, static_cast<uint8_t>(r0), static_cast<uint8_t>(r0), static_cast<uint8_t>(dst_r)
                });
            } else {
                int ppa = dag.pred_a[static_cast<std::size_t>(nid)];
                int ppb = dag.pred_b[static_cast<std::size_t>(nid)];
                if (ppa < 0 || ppb < 0) return false;
                int rpa = reg_of[static_cast<std::size_t>(ppa)];
                int rpb = reg_of[static_cast<std::size_t>(ppb)];
                if (rpa < 0 || rpb < 0) return false;
                prog.push_back(reg_sched::Instruction{
                    dag.op[static_cast<std::size_t>(nid)],
                    static_cast<uint8_t>(rpa), static_cast<uint8_t>(rpb), static_cast<uint8_t>(dst_r)
                });
            }
            ++recomp_used;
            init_mask |= (1ULL << dst_r);
            reg_of[static_cast<std::size_t>(nid)] = dst_r;
            owner_of[static_cast<std::size_t>(dst_r)] = nid;
            live_mask |= (1ULL << dst_r);
            int cur_live = std::popcount(live_mask);
            if (cur_live > peak_live) peak_live = cur_live;
            return true;
        };

        for (int step = 0; step < non_start_active; ++step) {
            int u = ord[static_cast<std::size_t>(step)];
            int ra = -1, rb = -1, dst = -1;
            reg_sched::Op op_u = dag.op[static_cast<std::size_t>(u)];

            if (dag.is_unit_op[static_cast<std::size_t>(u)]) {
                uint64_t any_r = (live_mask != 0ULL) ? live_mask : init_mask;
                if (any_r == 0ULL) return out;
                int r0 = std::countr_zero(any_r);
                ra = r0;
                rb = r0;
                op_u = reg_sched::Op::Div;
                uint64_t avail = all_regs_mask & ~live_mask;
                if (avail != 0ULL) {
                    dst = std::countr_zero(avail);
                } else {
                    dst = spill_one(step, -1, -1);
                    if (dst < 0) return out;
                }
            } else {
                int pa = dag.pred_a[static_cast<std::size_t>(u)];
                int pb = dag.pred_b[static_cast<std::size_t>(u)];
                if (pa < 0 || pb < 0) return out;
                if (!ensure_loaded(pa, step, pb)) return out;
                if (!ensure_loaded(pb, step, pa)) return out;
                ra = reg_of[static_cast<std::size_t>(pa)];
                rb = reg_of[static_cast<std::size_t>(pb)];
                if (ra < 0 || rb < 0) return out;

                const bool a_dies = (last_use[static_cast<std::size_t>(pa)] == step);
                const bool b_dies = (pb != pa) && (last_use[static_cast<std::size_t>(pb)] == step);
                if (a_dies) {
                    dst = ra;
                    live_mask &= ~(1ULL << ra);
                    owner_of[static_cast<std::size_t>(ra)] = -1;
                    reg_of[static_cast<std::size_t>(pa)] = -1;
                }
                if (b_dies) {
                    if (dst < 0) dst = rb;
                    live_mask &= ~(1ULL << rb);
                    owner_of[static_cast<std::size_t>(rb)] = -1;
                    reg_of[static_cast<std::size_t>(pb)] = -1;
                }
                if (dst < 0) {
                    uint64_t avail = all_regs_mask & ~live_mask;
                    if (avail != 0ULL) {
                        dst = std::countr_zero(avail);
                    } else {
                        dst = spill_one(step, pa, pb);
                        if (dst < 0) return out;
                    }
                }
            }

            prog.push_back(reg_sched::Instruction{
                op_u,
                static_cast<uint8_t>(ra),
                static_cast<uint8_t>(rb),
                static_cast<uint8_t>(dst)
            });
            init_mask |= (1ULL << dst);

            if (last_use[static_cast<std::size_t>(u)] > step) {
                reg_of[static_cast<std::size_t>(u)] = dst;
                owner_of[static_cast<std::size_t>(dst)] = u;
                live_mask |= (1ULL << dst);
            }
            int cur_live = std::popcount(live_mask);
            if (cur_live > peak_live) peak_live = cur_live;
        }

        reg_sched::VerifyResult vr = reg_sched::verify_program(ctx.spec, prog);
        if (vr.ok && vr.max_reg_used < max_regs) {
            out.feasible = true;
            out.valid_program = true;
            out.verified = true;
            out.peak_registers = std::min(max_regs, std::max(peak_live, vr.max_reg_used + 1));
            out.num_instructions = static_cast<int>(prog.size());
            out.program = std::move(prog);
        }
        return out;
    };

    const int expected_active = non_start_count(ctx, cand_V);
    for (int pol = 0; pol < 5; ++pol) {
        reg_sched::ScheduleResult cand = try_policy(pol);
        if (cand.feasible && cand.verified) {
            if (!best_out.feasible ||
                cand.num_instructions < best_out.num_instructions ||
                (cand.num_instructions == best_out.num_instructions &&
                 cand.peak_registers < best_out.peak_registers)) {
                best_out = std::move(cand);
                if (best_out.num_instructions <= expected_active &&
                    best_out.peak_registers <= ctx.num_registers - 3) {
                    break;  // 0 recomputations AND comfortable register headroom
                }
            }
        }
    }
    return best_out;
}

// Schedule a candidate value set with fast 48-reg check, Mode::Thorough BEFORE splice
// (v3 fix: eliminates v2's -14 op splice-starvation bug!), preferring strictly lower peak_live
// on equal-length ties and preserving soft-register saddle escapes!
inline reg_sched::ScheduleResult schedule_candidate(
    const PuzzleContext& ctx,
    const std::vector<uint64_t>& V,
    const std::vector<reg_sched::Instruction>* incumbent_prog,
    bool allow_splice,
    bool allow_thorough_rescue,
    int best_len,
    int cur_peak,
    bool enable_soft_reg,
    int soft_reg_cap,
    uint64_t seed,
    ClosureScratch& sc,
    uint64_t& splice_saves,
    uint64_t& thorough_rescues,
    bool enable_move19 = false,
    uint64_t* soft_cap_rescue_tries = nullptr,
    uint64_t* soft_cap_rescued_sched = nullptr,
    uint64_t* soft_cap_rescued_remat = nullptr) {
    // Step 1: Always run Mode::Fast / try_schedule_48 FIRST for clean dead-node pruning & speed.
    reg_sched::ScheduleResult res;
    if (V.size() > 240) {
        reg_sched::ScheduleOptions fopts;
        fopts.mode = reg_sched::Mode::Fast;
        fopts.target_registers = ctx.num_registers;
        fopts.early_stop_at_target = true;
        fopts.allow_cross_recipes = false;
        fopts.prune_dead_nodes = true;
        fopts.max_recomputations = 0;
        fopts.seed = seed;
        fopts.verify = true;
        res = reg_sched::schedule_value_set(ctx.spec, V, fopts);
    } else {
        res = reg_sched::try_schedule_48(ctx.spec, V, 0, seed);
    }
    if (res.feasible) {
        return res;
    }

    const int raw_len = non_start_count(ctx, V);
    const int over = res.peak_registers - ctx.num_registers;
    const int savings = best_len - raw_len;
    const int eff_soft_hi = std::max(52, soft_reg_cap);

    // Step 1b (Triwalk v9 Move 19): Fast Soft-Reg-Cap (49..52) Relaxation +
    // Min-Live Priority/Beam Topological Re-Scheduler & Cheap-Node (cost <= 2) Rematerializer.
    // Gated strictly on delta_ops <= -1 (savings >= 1) and 49 <= peak_live <= eff_soft_hi.
    reg_sched::ScheduleResult m19_remat_res;
    if (enable_move19 && res.valid_program && savings >= 1 &&
        over >= 1 && res.peak_registers <= eff_soft_hi) {
        if (soft_cap_rescue_tries != nullptr) ++(*soft_cap_rescue_tries);
        Move19RescueResult m19 = try_move19_soft_cap_rescue(
            ctx, V, &res.program, best_len, eff_soft_hi,
            seed ^ 0x1919191919191919ULL, sc, (savings >= 2) ? 16.0 : 11.0);
        if (m19.rescued_by == 1 && m19.sched.feasible && m19.sched.verified &&
            m19.sched.num_instructions < best_len) {
            if (soft_cap_rescued_sched != nullptr) ++(*soft_cap_rescued_sched);
            return m19.sched;
        }
        if (m19.rescued_by == 2 && m19.sched.feasible && m19.sched.verified &&
            m19.sched.num_instructions < best_len) {
            m19_remat_res = std::move(m19.sched);
        }
    }

    // Step 2: Run Mode::Thorough BEFORE try_splice_schedule!
    // Finds strictly lower-peak schedules (e.g., peak 44..47 vs splice's pinned peak 48).
    reg_sched::ScheduleResult tres;
    const bool worth_rescue = (over >= 1 && over <= (enable_move19 ? 4 : 3) && savings >= 1) ||
                              (over >= 4 && over <= 5 && savings >= 4) ||
                              (over >= 1 && over <= 2 && savings == 0 && cur_peak >= ctx.num_registers - 1);
    if (allow_thorough_rescue && res.valid_program && worth_rescue) {
        reg_sched::ScheduleOptions topts;
        topts.mode = reg_sched::Mode::Thorough;
        topts.target_registers = ctx.num_registers;
        topts.early_stop_at_target = (savings <= 0);
        topts.allow_cross_recipes = (V.size() <= 260);
        topts.prune_dead_nodes = true;
        topts.minimize_peak_strictly = true;
        topts.max_recomputations = (savings >= 2) ? std::min(4, savings - 1) : 0;
        topts.time_budget_ms = (savings >= 1) ? 60.0 : 24.0;
        topts.seed = seed ^ 0xa5a5a5a5ULL;
        topts.verify = true;
        tres = reg_sched::schedule_value_set(ctx.spec, V, topts);
        if (tres.feasible && tres.verified &&
            tres.num_instructions <= raw_len &&
            tres.peak_registers < ctx.num_registers) {
            ++thorough_rescues;
            return tres;
        }
    }

    // Step 3: Run order-preserving splice rescue AFTER Mode::Thorough.
    reg_sched::ScheduleResult splice_res;
    if (allow_splice && incumbent_prog != nullptr && !incumbent_prog->empty()) {
        splice_res = try_splice_schedule(ctx, V, *incumbent_prog, sc);
    }

    // Soft-register saddle protection: on non-improving lateral moves when soft-reg is active,
    // do not let a peak==48 splice rescue mask a peak=49..soft_reg_cap saddle state!
    const bool block_pinned_splice =
        enable_soft_reg && savings <= 0 &&
        splice_res.feasible && splice_res.peak_registers >= ctx.num_registers &&
        res.valid_program && res.peak_registers > ctx.num_registers &&
        res.peak_registers <= soft_reg_cap;

    const bool tres_ok = tres.feasible && tres.verified && tres.num_instructions <= best_len;
    const bool sp_ok = !block_pinned_splice && splice_res.feasible && splice_res.verified &&
                       splice_res.num_instructions <= best_len;
    const bool m19r_ok = m19_remat_res.feasible && m19_remat_res.verified &&
                         m19_remat_res.num_instructions < best_len;

    // If Move 19 remat beat both Thorough and Splice (or was the only <=48 rescue), take it!
    if (m19r_ok) {
        const bool beats_tres = !tres_ok ||
                                (m19_remat_res.num_instructions < tres.num_instructions) ||
                                (m19_remat_res.num_instructions == tres.num_instructions &&
                                 m19_remat_res.peak_registers < tres.peak_registers);
        const bool beats_sp = !sp_ok ||
                              (m19_remat_res.num_instructions < splice_res.num_instructions) ||
                              (m19_remat_res.num_instructions == splice_res.num_instructions &&
                               m19_remat_res.peak_registers < splice_res.peak_registers);
        if (beats_tres && beats_sp) {
            if (soft_cap_rescued_remat != nullptr) ++(*soft_cap_rescued_remat);
            return m19_remat_res;
        }
    }

    if (tres_ok && sp_ok) {
        bool pick_tres = (tres.num_instructions < splice_res.num_instructions) ||
                         (tres.num_instructions == splice_res.num_instructions &&
                          tres.peak_registers < splice_res.peak_registers);
        if (!pick_tres && tres.num_instructions == splice_res.num_instructions &&
            tres.peak_registers == splice_res.peak_registers) {
            if (tres.peak_registers >= ctx.num_registers - 1) {
                const PeakProfile tp = compute_peak_profile(ctx, tres.program);
                const PeakProfile sp = compute_peak_profile(ctx, splice_res.program);
                pick_tres = !is_peak_lex_better(
                    splice_res.num_instructions, sp, tres.num_instructions, tp, ctx.num_registers);
            } else {
                pick_tres = true;
            }
        }
        if (pick_tres) {
            ++thorough_rescues;
            return tres;
        }
        ++splice_saves;
        return splice_res;
    }
    if (tres_ok) {
        ++thorough_rescues;
        return tres;
    }
    if (sp_ok) {
        ++splice_saves;
        return splice_res;
    }
    if (tres.valid_program && tres.peak_registers < res.peak_registers) {
        return tres;
    }
    return res;
}

// ============================================================================
// Move 6 Helpers: Live-Range Bottleneck Analysis & 1-Op Rematerialization
// ============================================================================

struct BottleneckNode {
    uint64_t val = 0;
    int def_step = -1;
    int last_pre_peak_use = -1;
    int first_post_peak_use = -1;
    int last_use = -1;
    int post_peak_uses = 0;
    int span = 0;
    bool is_target = false;
    bool can_remat = false;
};

struct BottleneckAnalysis {
    int peak_live = 0;
    int peak_lo = 0;
    int peak_hi = 0;
    std::vector<BottleneckNode> nodes;
};

inline BottleneckAnalysis analyze_program_bottlenecks(
    const PuzzleContext& ctx,
    const std::vector<reg_sched::Instruction>& prog) {
    BottleneckAnalysis out;
    const int M = static_cast<int>(prog.size());
    if (M == 0) return out;

    struct StepRec {
        uint64_t va = 0, vb = 0, out_v = 0;
        reg_sched::Op op = reg_sched::Op::Add;
    };
    std::vector<StepRec> recs(static_cast<std::size_t>(M));
    std::unordered_map<uint64_t, int> def_step;
    std::unordered_map<uint64_t, std::vector<int>> use_steps;
    def_step.reserve(static_cast<std::size_t>(M) * 2 + 16);
    use_steps.reserve(static_cast<std::size_t>(M) * 2 + 16);

    std::vector<uint64_t> regs(static_cast<std::size_t>(ctx.num_registers), 0ULL);
    for (std::size_t i = 0; i < ctx.spec.starting_values.size(); ++i) {
        regs[i] = ctx.spec.starting_values[i];
        if (!def_step.count(regs[i])) def_step[regs[i]] = -1;
    }

    for (int t = 0; t < M; ++t) {
        const auto& ins = prog[static_cast<std::size_t>(t)];
        const uint64_t va = regs[ins.i];
        const uint64_t vb = regs[ins.j];
        uint64_t ov = 0ULL;
        if (!reg_sched::eval_op(ins.op, va, vb, ctx.value_limit, ov)) return out;
        recs[static_cast<std::size_t>(t)] = {va, vb, ov, ins.op};
        use_steps[va].push_back(t);
        if (vb != va) use_steps[vb].push_back(t);
        regs[ins.d] = ov;
        if (!def_step.count(ov)) def_step[ov] = t;
    }

    // Compute exact register-level live count at each step [0..M-1] via backward liveness pass
    // (100% consistent with verifier.hpp peak_live_regs, handles in-place reuse & recomputations!)
    std::vector<int> live_at(static_cast<std::size_t>(M), 0);
    {
        uint64_t live_reg_mask = 0ULL;
        int pk = 0;
        for (int t = M - 1; t >= 0; --t) {
            const auto& ins = prog[static_cast<std::size_t>(t)];
            live_reg_mask &= ~(1ULL << ins.d);
            live_reg_mask |= (1ULL << ins.i);
            live_reg_mask |= (1ULL << ins.j);
            const int cnt = std::popcount(live_reg_mask);
            live_at[static_cast<std::size_t>(t)] = cnt;
            if (cnt > pk) pk = cnt;
        }
        out.peak_live = pk;
    }
    const int pk = out.peak_live;
    if (pk <= 0) return out;

    int t_lo = M, t_hi = -1;
    for (int t = 0; t < M; ++t) {
        if (live_at[static_cast<std::size_t>(t)] >= pk - 1) {
            if (t < t_lo) t_lo = t;
            if (t > t_hi) t_hi = t;
        }
    }
    if (t_lo > t_hi) return out;
    out.peak_lo = t_lo;
    out.peak_hi = t_hi;

    for (const auto& [v, ds] : def_step) {
        if (ds < 0 || ctx.is_start(v)) continue;
        auto it = use_steps.find(v);
        if (it == use_steps.end() || it->second.empty()) continue;
        const auto& us = it->second;
        const int lu = us.back();
        if (!(ds < t_lo && lu > t_hi)) continue;

        int last_pre = ds;
        int first_post = -1;
        int post_cnt = 0;
        bool used_in_peak = false;
        for (int ustep : us) {
            if (ustep < t_lo) last_pre = ustep;
            else if (ustep <= t_hi) used_in_peak = true;
            else {
                if (first_post < 0) first_post = ustep;
                ++post_cnt;
            }
        }
        if (first_post < 0) continue;

        // Check if v's parents stay live through first_post (so v is 1-op rematerializable!)
        bool remat_ok = false;
        if (!used_in_peak && ds >= 0 && ds < M) {
            const auto& r = recs[static_cast<std::size_t>(ds)];
            auto ita = use_steps.find(r.va);
            auto itb = use_steps.find(r.vb);
            const int lua = (ita != use_steps.end() && !ita->second.empty()) ? ita->second.back() : -1;
            const int lub = (itb != use_steps.end() && !itb->second.empty()) ? itb->second.back() : -1;
            if ((ctx.is_start(r.va) || lua >= first_post) &&
                (ctx.is_start(r.vb) || lub >= first_post)) {
                remat_ok = true;
            }
        }

        BottleneckNode bn;
        bn.val = v;
        bn.def_step = ds;
        bn.last_pre_peak_use = last_pre;
        bn.first_post_peak_use = first_post;
        bn.last_use = lu;
        bn.post_peak_uses = post_cnt;
        bn.span = lu - ds;
        bn.is_target = ctx.is_target(v);
        bn.can_remat = remat_ok;
        out.nodes.push_back(bn);
    }

    std::sort(out.nodes.begin(), out.nodes.end(), [](const BottleneckNode& a, const BottleneckNode& b) {
        if (a.is_target != b.is_target) return !a.is_target;
        if (a.post_peak_uses != b.post_peak_uses) return a.post_peak_uses < b.post_peak_uses;
        return a.span > b.span;
    });
    return out;
}

// Attempt direct 1-op rematerialization of 1..2 bottleneck values in `prog` to shed >= 1 register
// across the peak window. Verifies exact correctness via reg_sched::verify_program!
inline reg_sched::ScheduleResult try_rematerialize_peak_shed(
    const PuzzleContext& ctx,
    const std::vector<reg_sched::Instruction>& prog,
    const BottleneckAnalysis& ba) {
    reg_sched::ScheduleResult best_out;
    const int M = static_cast<int>(prog.size());
    if (M == 0 || ctx.num_registers > 64 || ba.nodes.empty()) return best_out;

    // Replay value recipes from prog
    struct ValOp {
        reg_sched::Op op = reg_sched::Op::Add;
        uint64_t va = 0, vb = 0, out_v = 0;
    };
    std::vector<ValOp> ops(static_cast<std::size_t>(M));
    {
        std::vector<uint64_t> regs(static_cast<std::size_t>(ctx.num_registers), 0ULL);
        for (std::size_t i = 0; i < ctx.spec.starting_values.size(); ++i) regs[i] = ctx.spec.starting_values[i];
        for (int t = 0; t < M; ++t) {
            const auto& ins = prog[static_cast<std::size_t>(t)];
            uint64_t ov = 0ULL;
            if (!reg_sched::eval_op(ins.op, regs[ins.i], regs[ins.j], ctx.value_limit, ov)) return best_out;
            ops[static_cast<std::size_t>(t)] = {ins.op, regs[ins.i], regs[ins.j], ov};
            regs[ins.d] = ov;
        }
    }

    // Collect up to 4 rematerializable bottleneck nodes
    std::vector<BottleneckNode> remat_cands;
    for (const auto& bn : ba.nodes) {
        if (bn.can_remat && bn.def_step >= 0 && bn.first_post_peak_use > bn.def_step) {
            remat_cands.push_back(bn);
            if (remat_cands.size() >= 4) break;
        }
    }
    if (remat_cands.empty()) return best_out;

    // Linear-scan register allocator on a value-level instruction stream (allows repeated values!)
    auto allocate_stream = [&](const std::vector<ValOp>& stream) -> reg_sched::ScheduleResult {
        reg_sched::ScheduleResult sr;
        const int S = static_cast<int>(stream.size());
        // For each value occurrence (segment between defs), find its last use step before next def
        std::vector<std::vector<int>> def_positions;
        std::unordered_map<uint64_t, std::vector<int>> val_defs;
        val_defs.reserve(static_cast<std::size_t>(S) * 2 + 16);
        for (std::size_t i = 0; i < ctx.spec.starting_values.size(); ++i) {
            val_defs[ctx.spec.starting_values[i]].push_back(-1);
        }
        for (int t = 0; t < S; ++t) {
            val_defs[stream[static_cast<std::size_t>(t)].out_v].push_back(t);
        }

        // Map (step_t, input_slot) -> segment id (unique per def)
        std::unordered_map<uint64_t, int> cur_seg;
        int next_seg = 0;
        std::vector<int> start_seg(ctx.spec.starting_values.size(), -1);
        for (std::size_t i = 0; i < ctx.spec.starting_values.size(); ++i) {
            uint64_t sv = ctx.spec.starting_values[i];
            if (!cur_seg.count(sv)) cur_seg[sv] = next_seg++;
            start_seg[i] = cur_seg[sv];
        }
        std::vector<int> seg_a(static_cast<std::size_t>(S), -1);
        std::vector<int> seg_b(static_cast<std::size_t>(S), -1);
        std::vector<int> seg_out(static_cast<std::size_t>(S), -1);
        for (int t = 0; t < S; ++t) {
            auto ita = cur_seg.find(stream[static_cast<std::size_t>(t)].va);
            auto itb = cur_seg.find(stream[static_cast<std::size_t>(t)].vb);
            if (ita == cur_seg.end() || itb == cur_seg.end()) return sr;
            seg_a[static_cast<std::size_t>(t)] = ita->second;
            seg_b[static_cast<std::size_t>(t)] = itb->second;
            int ns = next_seg++;
            seg_out[static_cast<std::size_t>(t)] = ns;
            cur_seg[stream[static_cast<std::size_t>(t)].out_v] = ns;
        }

        std::vector<int> last_use(static_cast<std::size_t>(next_seg), -1);
        for (int t = 0; t < S; ++t) {
            last_use[static_cast<std::size_t>(seg_a[static_cast<std::size_t>(t)])] = t;
            last_use[static_cast<std::size_t>(seg_b[static_cast<std::size_t>(t)])] = t;
        }

        const int max_regs = ctx.num_registers;
        const uint64_t all_mask = (max_regs >= 64) ? ~0ULL : ((1ULL << max_regs) - 1ULL);
        std::vector<int> reg_of(static_cast<std::size_t>(next_seg), -1);
        uint64_t live_mask = 0ULL;
        for (std::size_t i = 0; i < ctx.spec.starting_values.size(); ++i) {
            int sid = start_seg[i];
            if (reg_of[static_cast<std::size_t>(sid)] < 0 && last_use[static_cast<std::size_t>(sid)] >= 0) {
                reg_of[static_cast<std::size_t>(sid)] = static_cast<int>(i);
                live_mask |= (1ULL << i);
            }
        }

        int peak = std::popcount(live_mask);
        std::vector<reg_sched::Instruction> out_prog;
        out_prog.reserve(static_cast<std::size_t>(S));
        for (int t = 0; t < S; ++t) {
            const int sa = seg_a[static_cast<std::size_t>(t)];
            const int sb = seg_b[static_cast<std::size_t>(t)];
            const int so = seg_out[static_cast<std::size_t>(t)];
            const int ra = reg_of[static_cast<std::size_t>(sa)];
            const int rb = reg_of[static_cast<std::size_t>(sb)];
            if (ra < 0 || rb < 0) return sr;

            int dst = -1;
            const bool a_dies = (last_use[static_cast<std::size_t>(sa)] == t);
            const bool b_dies = (sb != sa) && (last_use[static_cast<std::size_t>(sb)] == t);
            if (a_dies) {
                dst = ra;
                live_mask &= ~(1ULL << ra);
                reg_of[static_cast<std::size_t>(sa)] = -1;
            }
            if (b_dies) {
                if (dst < 0) dst = rb;
                live_mask &= ~(1ULL << rb);
                reg_of[static_cast<std::size_t>(sb)] = -1;
            }
            if (dst < 0) {
                uint64_t avail = all_mask & ~live_mask;
                if (avail == 0ULL) return sr;
                dst = std::countr_zero(avail);
            }
            out_prog.push_back(reg_sched::Instruction{
                stream[static_cast<std::size_t>(t)].op,
                static_cast<uint8_t>(ra), static_cast<uint8_t>(rb), static_cast<uint8_t>(dst)});
            if (last_use[static_cast<std::size_t>(so)] > t) {
                reg_of[static_cast<std::size_t>(so)] = dst;
                live_mask |= (1ULL << dst);
            }
            const int cl = std::popcount(live_mask);
            if (cl > peak) peak = cl;
        }

        reg_sched::VerifyResult vr = reg_sched::verify_program(ctx.spec, out_prog);
        if (vr.ok && vr.max_reg_used < max_regs) {
            sr.feasible = true;
            sr.valid_program = true;
            sr.verified = true;
            sr.peak_registers = std::min(max_regs, std::max(peak, vr.max_reg_used + 1));
            sr.num_instructions = static_cast<int>(out_prog.size());
            sr.program = std::move(out_prog);
        }
        return sr;
    };

    // Try rematerializing 1 node, or top 2 nodes simultaneously!
    auto try_subset = [&](const std::vector<BottleneckNode>& chosen) {
        std::vector<ValOp> stream;
        stream.reserve(static_cast<std::size_t>(M) + chosen.size());
        for (int t = 0; t < M; ++t) {
            for (const auto& bn : chosen) {
                if (t == bn.first_post_peak_use) {
                    stream.push_back(ops[static_cast<std::size_t>(bn.def_step)]);
                }
            }
            stream.push_back(ops[static_cast<std::size_t>(t)]);
        }
        reg_sched::ScheduleResult cand = allocate_stream(stream);
        if (cand.feasible && cand.verified && cand.peak_registers < ba.peak_live) {
            if (!best_out.feasible ||
                cand.peak_registers < best_out.peak_registers ||
                (cand.peak_registers == best_out.peak_registers &&
                 cand.num_instructions < best_out.num_instructions)) {
                best_out = std::move(cand);
            }
        }
    };

    for (std::size_t i = 0; i < remat_cands.size(); ++i) {
        try_subset({remat_cands[i]});
    }
    if (remat_cands.size() >= 2) {
        try_subset({remat_cands[0], remat_cands[1]});
    }
    return best_out;
}

// Extract persistent/early/high-fanout core values from a ClosureDag for low-pressure Move 5 shifts.
inline std::vector<uint64_t> extract_core_values(const ClosureDag& dag, std::size_t max_core = 56) {
    std::vector<int> topo_pos(dag.vals.size(), static_cast<int>(dag.vals.size()));
    for (std::size_t ti = 0; ti < dag.topo_order.size(); ++ti) {
        topo_pos[static_cast<std::size_t>(dag.topo_order[ti])] = static_cast<int>(ti);
    }
    std::vector<std::pair<double, uint64_t>> ranked;
    ranked.reserve(dag.vals.size());
    const double inv_n = 1.0 / static_cast<double>(std::max<std::size_t>(1, dag.vals.size()));
    for (std::size_t i = 0; i < dag.vals.size(); ++i) {
        if (dag.is_start[i]) {
            ranked.push_back({1e6, dag.vals[i]});
            continue;
        }
        const int cc = dag.consumer_count[i];
        const int tp = topo_pos[i];
        if (cc >= 2 || tp < 44) {
            const double sc_core = static_cast<double>(cc) * 10.0 +
                                   (tp < 48 ? (48.0 - static_cast<double>(tp)) : 0.0) -
                                   35.0 * (static_cast<double>(tp) * inv_n);
            ranked.push_back({sc_core, dag.vals[i]});
        }
    }
    std::sort(ranked.begin(), ranked.end(), [](const auto& a, const auto& b) {
        if (a.first != b.first) return a.first > b.first;
        return a.second < b.second;
    });
    std::vector<uint64_t> core;
    core.reserve(max_core);
    for (const auto& kv : ranked) {
        if (core.size() >= max_core) break;
        core.push_back(kv.second);
    }
    return core;
}

// Lift unique values from a scheduled program (handles any extra dead-node pruning inside reg_sched)
inline std::vector<uint64_t> values_from_program(
    const PuzzleContext& ctx,
    const std::vector<reg_sched::Instruction>& prog) {
    std::string err;
    reg_sched::ValueGraph vg = reg_sched::lift_program_to_value_graph(ctx.spec, prog, false, &err);
    std::vector<uint64_t> vals = std::move(vg.values);
    std::sort(vals.begin(), vals.end());
    vals.erase(std::unique(vals.begin(), vals.end()), vals.end());
    return vals;
}

struct IslandResult {
    std::vector<uint64_t> best_V;
    reg_sched::ScheduleResult best_sched;
    int best_len = std::numeric_limits<int>::max();
    int best_peak = 999;
    PeakProfile best_peak_prof;
    SolveStats stats;
    std::vector<LineageRecord> lineages;
};

inline IslandResult run_triwalk_island(
    const PuzzleRecord& pz,
    const PuzzleContext& ctx,
    const std::vector<uint64_t>& start_V,
    const reg_sched::ScheduleResult& start_sched,
    const EngineConfig& cfg,
    int island_id,
    double time_budget_sec,
    uint64_t island_seed,
    const std::vector<TracedParent>* extra_parents = nullptr,
    const std::vector<uint64_t>* island_tabu_hubs = nullptr) {
    auto t0 = SteadyClock::now();
    FastRng rng(island_seed);
    ClosureScratch sc;
    PoolIndex pi_work;
    FullDagFactorIndex ff_work;
    CrossMergeScratch cm_sc;
    Mitm3Table mitm3_work;
    ExactD2Index ed2_work;
    LivenessTable ed2_live;
    uint64_t last_peak_thorough_hash = 0ULL;
    uint64_t last_cm_hash = 0ULL;
    uint64_t last_cm_deep_hash = 0ULL;
    uint64_t last_hi_hash = 0ULL;
    uint64_t last_mitm3_hash = 0ULL;
    uint64_t last_illl_hash = 0ULL;
    uint64_t last_mtrr_hash = 0ULL;
    uint64_t last_ed2_hash = 0ULL;
    uint64_t last_m18_hash = 0ULL;
    uint64_t last_pc_hash = 0ULL;

    IslandResult ir;
    ir.best_V = start_V;
    ir.best_sched = start_sched;
    ir.best_len = start_sched.num_instructions;
    ir.best_peak = start_sched.peak_registers;
    ir.best_peak_prof = compute_peak_profile(ctx, start_sched.program);
    if (ir.best_peak_prof.peak_live < start_sched.peak_registers) {
        ir.best_peak_prof.peak_live = start_sched.peak_registers;
    }

    auto& st = ir.stats;
    st.id = pz.id;
    st.family = pz.family;
    st.n_targets = static_cast<int>(ctx.unique_targets.size());
    st.missing_lb = static_cast<int>(ctx.missing_targets.size());

    if (ctx.missing_targets.empty() || cfg.seed_only || time_budget_sec <= 0.0) {
        st.best_length = ir.best_len;
        st.best_peak = ir.best_peak;
        st.elapsed_sec = elapsed_sec(t0);
        return ir;
    }

    auto energy_of = [&](int len, int peak) -> double {
        double e = static_cast<double>(len);
        if (peak > ctx.num_registers) {
            e += cfg.soft_reg_lambda * static_cast<double>(peak - ctx.num_registers);
        }
        return e;
    };

    // Current SA/Triwalk state (use honest start_sched.num_instructions so recomputed --init doesn't trap SA!)
    std::vector<uint64_t> cur_V = start_V;
    std::vector<reg_sched::Instruction> cur_prog = start_sched.program;
    int cur_len = start_sched.num_instructions;
    int cur_peak = start_sched.peak_registers;
    PeakProfile cur_peak_prof = ir.best_peak_prof;
    double cur_E = energy_of(cur_len, cur_peak);
    uint64_t cur_zhash = compute_zobrist(cur_V);

    // Track shortest soft-register state visited (peak in 49..soft_reg_cap+2) for final Thorough/recomp rescue!
    std::vector<uint64_t> best_soft_V;
    int best_soft_len = std::numeric_limits<int>::max();
    int best_soft_peak = 999;
    int moves_since_thorough = 10;

    RecentHashRing recent;
    recent.push(cur_zhash);
    RecentTabuRing tabu_ring;
    if (cfg.enable_ils) {
        tabu_ring.init();
        tabu_ring.push(cur_zhash);
    }
    auto is_tabu_visited = [&](uint64_t h) noexcept -> bool {
        return cfg.enable_ils ? tabu_ring.contains(h) : recent.contains(h);
    };
    auto push_tabu_visited = [&](uint64_t h) {
        recent.push(h);
        if (cfg.enable_ils) tabu_ring.push(h);
    };

    auto record_lineage = [&](int len, int peak, const std::vector<uint64_t>& V) {
        if (!cfg.save_lineages_dir.empty()) {
            ir.lineages.push_back(LineageRecord{island_id, elapsed_sec(t0), len, peak, V});
        }
    };
    record_lineage(ir.best_len, ir.best_peak, ir.best_V);

    // Diversity perturbation on island > 0 (slightly different move priorities & temperatures)
    const double temp_hi = 0.48 + 0.12 * static_cast<double>(island_id % 3);
    const double temp_lo = 0.06;
    const int cycle_iters = 360;

    std::vector<int> target_costs = compute_target_exclusive_costs(ctx, cur_V, sc);
    std::pair<int, int64_t> cur_conc = compute_cone_concentration(target_costs);
    int moves_since_cost_refresh = 0;
    int moves_since_best = 0;
    double last_best_time = 0.0;
    double last_ils_time = 0.0;
    int ils_grace_moves = 0;

    // Evaluate a quenched candidate value set V' and apply SA/register-wall acceptance
    // Returns: 2 = new global best, 1 = accepted into cur state, 0 = rejected
    auto try_accept_candidate = [&](std::vector<uint64_t> cand_V,
                                    double temp,
                                    bool allow_lateral_here) -> int {
        // Fast bounded quench on every move (~2 ms vs 58 ms at |V|=350); full exact quench on records!
        if (cand_V.size() <= 140) {
            if (!quench_value_set(ctx, cand_V, sc, nullptr, false)) return 0;
        } else {
            if (!fast_quench_value_set(ctx, cand_V, sc, 28)) return 0;
        }

        int cand_len = non_start_count(ctx, cand_V);
        uint64_t cand_zh = compute_zobrist(cand_V);
        if (cand_zh == cur_zhash && cand_V == cur_V) return 0;

        double opt_E = static_cast<double>(cand_len);
        if (!cfg.enable_lateral) {
            if (cand_len >= cur_len) return 0;
        } else {
            if (cand_len > cur_len + 2) return 0;
            if (cand_len == cur_len && cur_peak <= ctx.num_registers && is_tabu_visited(cand_zh)) {
                return 0;
            }
            if (opt_E > cur_E + 1e-9) {
                double dE_opt = opt_E - cur_E;
                if (dE_opt > 2.5) return 0;
                if (temp <= 1e-6 || rng.next_double() >= std::exp(-dE_opt / temp)) return 0;
            }
        }

        // Run full exact quench ONLY on strict new records on large DAGs (avoids 60ms tax on lateral ties!)
        if (cand_V.size() > 140 && cand_len < ir.best_len) {
            if (quench_value_set(ctx, cand_V, sc, nullptr, false)) {
                cand_len = non_start_count(ctx, cand_V);
                cand_zh = compute_zobrist(cand_V);
            }
        }

        // Register-wall check via reg_sched (Mode::Thorough BEFORE splice, lower-peak tiebreak!)
        const bool allow_thor = (cand_V.size() <= 220) || (moves_since_thorough >= 4) || (cand_len < ir.best_len);
        const uint64_t prev_resc = st.thorough_rescues;
        const std::vector<reg_sched::Instruction>* inc_prog_ptr =
            !cur_prog.empty() ? &cur_prog : (!ir.best_sched.program.empty() ? &ir.best_sched.program : nullptr);
        reg_sched::ScheduleResult sres = schedule_candidate(
            ctx, cand_V, inc_prog_ptr, cfg.enable_splice, allow_thor, ir.best_len,
            cur_peak, cfg.enable_soft_reg, cfg.soft_reg_cap,
            rng.next_u64(), sc, st.splice_saves, st.thorough_rescues,
            cfg.enable_move19, &st.soft_cap_rescue_tries,
            &st.soft_cap_rescued_sched, &st.soft_cap_rescued_remat);
        if (allow_thor && sres.peak_registers > ctx.num_registers) {
            moves_since_thorough = 0;
        } else if (st.thorough_rescues == prev_resc) {
            ++moves_since_thorough;
        }

        if (!sres.valid_program) return 0;

        // If reg_sched pruned additional dead nodes via cross-recipes, sync cand_V!
        if (sres.num_instructions < cand_len) {
            cand_V = values_from_program(ctx, sres.program);
            cand_len = non_start_count(ctx, cand_V);
            cand_zh = compute_zobrist(cand_V);
        }

        const int peak = sres.peak_registers;
        // Remember shortest raw DAG for end-of-sweep/island Thorough rescue whenever either:
        // (a) peak > 48 (soft-register state), OR (b) splice used recomputations (num_instructions > cand_len)!
        if (cand_len < ir.best_len &&
            ((peak > ctx.num_registers && peak <= cfg.soft_reg_cap + 2) ||
             (sres.feasible && sres.num_instructions > cand_len))) {
            if (cand_len < best_soft_len || (cand_len == best_soft_len && peak < best_soft_peak)) {
                best_soft_V = cand_V;
                best_soft_len = cand_len;
                best_soft_peak = peak;
            }
        }
        if (peak > ctx.num_registers) {
            if (!cfg.enable_soft_reg || peak > cfg.soft_reg_cap) return 0;
        }

        PeakProfile cand_prof{peak, 0, 0};
        if (sres.feasible && sres.verified && peak >= ctx.num_registers - 1) {
            cand_prof = compute_peak_profile(ctx, sres.program);
            if (cand_prof.peak_live < peak) cand_prof.peak_live = peak;
        }

        double cand_E = energy_of(cand_len, peak);
        bool is_new_best = false;

        // Update best_feasible strictly on <= num_registers verified schedules (using true sres.num_instructions)!
        if (sres.feasible && sres.verified) {
            const int sched_len = sres.num_instructions;
            const bool strict_len_or_peak =
                (sched_len < ir.best_len) ||
                (sched_len == ir.best_len && peak < ir.best_peak);
            const bool peak48_lex_upgrade =
                cfg.enable_peak48_decomp &&
                sched_len == ir.best_len && peak == ir.best_peak &&
                peak >= ctx.num_registers - 1 &&
                is_peak_lex_better(sched_len, cand_prof, ir.best_len, ir.best_peak_prof, ctx.num_registers);
            if (strict_len_or_peak || peak48_lex_upgrade) {
                ir.best_V = cand_V;
                ir.best_sched = sres;
                ir.best_len = sched_len;
                ir.best_peak = peak;
                ir.best_peak_prof = cand_prof;
                if (strict_len_or_peak) {
                    is_new_best = true;
                    moves_since_best = 0;
                    last_best_time = elapsed_sec(t0);
                    record_lineage(ir.best_len, ir.best_peak, ir.best_V);
                }
            }
        }

        bool accept = false;
        bool is_neutral_accept = false;
        bool is_peak48_decomp = false;
        std::vector<int> cand_tc_cache;
        std::pair<int, int64_t> cand_conc_cache = {0, 0};

        if (cand_E < cur_E - 1e-9) {
            accept = true;
        } else if (std::abs(cand_E - cur_E) <= 1e-9 && cand_len == cur_len &&
                   peak < cur_peak && peak <= ctx.num_registers) {
            // Strictly lower register pressure on equal-length tie: always accept to escape peak48!
            accept = true;
            is_neutral_accept = true;
            if (cur_peak >= ctx.num_registers - 1) is_peak48_decomp = true;
        } else if (cfg.enable_peak48_decomp && std::abs(cand_E - cur_E) <= 1e-9 &&
                   cand_len == cur_len && peak == cur_peak &&
                   peak >= ctx.num_registers - 1 && peak <= ctx.num_registers &&
                   is_peak_lex_better(cand_len, cand_prof, cur_len, cur_peak_prof, ctx.num_registers) &&
                   (!is_tabu_visited(cand_zh) || cand_prof.at_peak_steps < cur_peak_prof.at_peak_steps)) {
            // Move 12: Peak-48 Decompression Tie-Breaking (fewer steps with live >= 47 / >= 48!)
            accept = true;
            is_neutral_accept = true;
            is_peak48_decomp = true;
        } else if (cfg.enable_lateral && allow_lateral_here && std::abs(cand_E - cur_E) <= 1e-9) {
            if (cfg.enable_ils) {
                // Triwalk v4/v5 Diversity-Gated Neutral Walk + Peak-48 plateau guard:
                // Never drift INTO peak == 48 on a neutral tie; when already at peak == 48,
                // guard against inflating at_peak/near_peak step counts!
                const bool pk48_bloat =
                    cfg.enable_peak48_decomp && cur_peak >= ctx.num_registers && peak >= ctx.num_registers &&
                    (cand_prof.at_peak_steps > cur_peak_prof.at_peak_steps + 1 ||
                     cand_prof.near_peak_steps > cur_peak_prof.near_peak_steps + 2);
                if (!pk48_bloat && !is_tabu_visited(cand_zh) && peak <= ctx.num_registers &&
                    !(peak == ctx.num_registers && cur_peak < ctx.num_registers)) {
                    cand_tc_cache = compute_target_exclusive_costs(ctx, cand_V, sc);
                    cand_conc_cache = compute_cone_concentration(cand_tc_cache);
                    const bool better_conc =
                        (cand_conc_cache.first > cur_conc.first) ||
                        (cand_conc_cache.second > cur_conc.second);
                    const int sdiff = sorted_sym_diff_count(cand_V, cur_V);
                    const bool diverse_hop =
                        (peak <= cur_peak && sdiff >= 2) ||
                        (peak <= ctx.num_registers - 2 && sdiff >= 4);
                    if (better_conc || diverse_hop) {
                        accept = true;
                        is_neutral_accept = true;
                    }
                }
            } else {
                if (!recent.contains(cand_zh)) {
                    accept = true;
                    is_neutral_accept = true;
                }
            }
        } else if (cfg.enable_lateral && cand_E > cur_E && (cand_E - cur_E) <= 2.5) {
            if (temp > 1e-6 && rng.next_double() < std::exp(-(cand_E - cur_E) / temp)) {
                accept = true;
            }
        }

        if (accept) {
            cur_V = std::move(cand_V);
            if (sres.feasible && sres.verified) cur_prog = std::move(sres.program);
            cur_len = cand_len;
            cur_peak = peak;
            cur_peak_prof = cand_prof;
            cur_E = cand_E;
            cur_zhash = cand_zh;
            push_tabu_visited(cur_zhash);
            if (!cand_tc_cache.empty()) {
                target_costs = std::move(cand_tc_cache);
                cur_conc = cand_conc_cache;
                moves_since_cost_refresh = 0;
            } else {
                ++moves_since_cost_refresh;
            }
            if (is_neutral_accept) ++st.neutral_accepts;
            if (is_peak48_decomp) ++st.peak48_decomp_accepts;
            if (peak > ctx.num_registers) ++st.soft_reg_accepts;
            return is_new_best ? 2 : 1;
        }

        return is_new_best ? 2 : 0;
    };

    // Fast deterministic/greedy global shortcut sweep over all targets with cone >= 2
    auto global_shortcut_sweep = [&]() {
        std::vector<std::size_t> order(ctx.missing_targets.size());
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
            return target_costs[a] > target_costs[b];
        });

        std::vector<uint64_t> single(1), no_ban;
        int beam_used = 0;
        const double sweep_deadline = std::min(time_budget_sec * 0.90, elapsed_sec(t0) + std::min(1.25, std::max(0.35, time_budget_sec * 0.22)));
        for (std::size_t idx : order) {
            if (elapsed_sec(t0) >= sweep_deadline) break;
            if (target_costs[idx] < 2) continue;
            single[0] = ctx.missing_targets[idx];
            DestroyResult dr = destroy_cone(ctx, cur_V, single, no_ban, 1, sc);
            if (!dr.ok || dr.freed_ops < 2 || dr.destroyed_targets.size() != 1) continue;

            pi_work.build(ctx, dr.surviving_pool, dr.destroyed_targets);
            if (cfg.enable_d2_local) pi_work.ensure_d2_local(nullptr, 16384);
            else pi_work.clear_d2_local();
            // Full implicit D2 + D2_local + Cost-3/4 runs inside rebuild_single_target directly.
            RebuildOptions ro;
            ro.max_cost = dr.freed_ops - 1;
            ro.strict_tabu = false;
            ro.enable_layer3b = (ro.max_cost >= 3);
            ro.full_layer3b = (ro.max_cost == 3);
            ro.enable_layer4 = (ro.max_cost >= 4);
            ro.enable_d2_mitm = cfg.enable_d2_mitm && (ro.max_cost >= 4);
            ro.enable_d2_local = cfg.enable_d2_local;
            ro.enable_mitm3 = cfg.enable_mitm3;
            ro.enable_beam = (ro.max_cost >= 5 && beam_used < 24);
            if (ro.enable_beam) ++beam_used;
            ro.beam_width = 14;
            ro.max_returned = 1;

            auto cands = rebuild_single_target(pi_work, dr.destroyed_targets[0], ro, nullptr, rng);
            if (!cands.empty() && cands[0].cost() < dr.freed_ops) {
                std::vector<uint64_t> cand_V = dr.surviving_pool;
                cand_V.insert(cand_V.end(), cands[0].added.begin(), cands[0].added.end());
                int acc = try_accept_candidate(std::move(cand_V), 0.0, false);
                if (acc > 0) {
                    ++st.sweep_improves;
                    ++st.total_moves;
                }
            }
        }
        // If sweep lowered raw DAG length below ir.best_len (e.g. splice added temporary recomputations),
        // immediately run one fast Thorough schedule polish (~60 ms) to cash in 0-recomp savings!
        if (cur_len < ir.best_len && elapsed_sec(t0) < time_budget_sec * 0.90) {
            std::vector<uint64_t> pV = cur_V;
            if (quench_value_set(ctx, pV, sc, nullptr, false)) {
                const int plen = non_start_count(ctx, pV);
                if (plen < ir.best_len) {
                    reg_sched::ScheduleOptions popts;
                    popts.mode = reg_sched::Mode::Thorough;
                    popts.target_registers = ctx.num_registers;
                    popts.early_stop_at_target = true;
                    popts.allow_cross_recipes = (pV.size() <= 320);
                    popts.prune_dead_nodes = true;
                    popts.minimize_peak_strictly = true;
                    popts.max_recomputations = std::min(4, std::max(0, ir.best_len - plen - 1));
                    popts.time_budget_ms = 75.0;
                    popts.seed = island_seed ^ static_cast<uint64_t>(st.total_moves + 991ULL);
                    popts.verify = true;
                    reg_sched::ScheduleResult pres = reg_sched::schedule_value_set(ctx.spec, pV, popts);
                    if (pres.feasible && pres.verified && pres.num_instructions < ir.best_len) {
                        ++st.thorough_rescues;
                        ir.best_V = values_from_program(ctx, pres.program);
                        ir.best_sched = pres;
                        ir.best_len = pres.num_instructions;
                        ir.best_peak = pres.peak_registers;
                        ir.best_peak_prof = compute_peak_profile(ctx, pres.program);
                        if (ir.best_peak_prof.peak_live < pres.peak_registers) ir.best_peak_prof.peak_live = pres.peak_registers;
                        cur_V = ir.best_V;
                        cur_prog = pres.program;
                        cur_len = non_start_count(ctx, cur_V);
                        cur_peak = pres.peak_registers;
                        cur_peak_prof = ir.best_peak_prof;
                        cur_E = energy_of(cur_len, cur_peak);
                        cur_zhash = compute_zobrist(cur_V);
                        record_lineage(ir.best_len, ir.best_peak, ir.best_V);
                    }
                }
            }
        }
        target_costs = compute_target_exclusive_costs(ctx, cur_V, sc);
        moves_since_cost_refresh = 0;
    };

    // Shared-Core D2 x D2 + Quotient-Nudge Sweep: builds D2(K_core) ONCE (~45-85 ms) over the
    // persistent/early shared kit (<= 48 values -> ZERO extra register pressure!) and shortcuts all
    // high-cost targets cleanly in ~0.45-0.95s!
    auto global_d2_bank_sweep = [&](std::size_t max_s1_expand) {
        if (!cfg.enable_d2_mitm || cur_V.size() < 90) return;
        int max_tc = 0;
        for (int c : target_costs) if (c > max_tc) max_tc = c;
        if (max_tc < 5) return;

        ClosureDag dag;
        if (!run_forward_closure(ctx, cur_V, ctx.unique_targets, dag, sc, false)) return;
        build_dag_children(dag);

        // Compute topo rank so we strongly prefer early persistent kit values (low register span!)
        std::vector<int> topo_pos(dag.vals.size(), static_cast<int>(dag.vals.size()));
        for (std::size_t ti = 0; ti < dag.topo_order.size(); ++ti) {
            topo_pos[static_cast<std::size_t>(dag.topo_order[ti])] = static_cast<int>(ti);
        }

        // Select top 48 persistent/early shared core values (starts + high-fanout early kit!)
        // Using ONLY early persistent kit values avoids creating cross-target register pressure!
        std::vector<std::pair<double, uint64_t>> ranked;
        ranked.reserve(dag.vals.size());
        const double inv_n = 1.0 / static_cast<double>(std::max<std::size_t>(1, dag.vals.size()));
        for (std::size_t i = 0; i < dag.vals.size(); ++i) {
            if (dag.is_target[i]) continue;
            if (dag.is_start[i]) {
                ranked.push_back({1e6, dag.vals[i]});
                continue;
            }
            int cc = dag.consumer_count[i];
            int tp = topo_pos[i];
            if (cc >= 2 || tp < 42) {
                double sc_core = static_cast<double>(cc) * 12.0 +
                                 (tp < 48 ? (48.0 - static_cast<double>(tp)) : 0.0) -
                                 40.0 * (static_cast<double>(tp) * inv_n);
                ranked.push_back({sc_core, dag.vals[i]});
            }
        }
        std::sort(ranked.begin(), ranked.end(), [](const auto& a, const auto& b) {
            if (a.first != b.first) return a.first > b.first;
            return a.second < b.second;
        });

        std::vector<uint64_t> K_core;
        K_core.reserve(50);
        StampedU64Set used_core;
        used_core.init(128);
        for (const auto& kv : ranked) {
            if (K_core.size() >= 48) break;
            if (used_core.insert(kv.second)) K_core.push_back(kv.second);
        }
        if (K_core.size() < 12) return;

        SharedCoreD2Index d2_idx;
        d2_idx.build(ctx, K_core, max_s1_expand);

        std::vector<std::size_t> order(ctx.missing_targets.size());
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
            return target_costs[a] > target_costs[b];
        });

        const bool deep_budget = (time_budget_sec >= 10.0);
        const double d2_cap = deep_budget ? std::min(1.6, time_budget_sec * 0.12) : 0.45;
        const double d2_deadline = std::min(time_budget_sec * 0.85, elapsed_sec(t0) + d2_cap);
        std::vector<uint64_t> single(1), no_ban, sol;
        for (std::size_t idx : order) {
            if (elapsed_sec(t0) >= d2_deadline) break;
            if (target_costs[idx] < 6) break;
            single[0] = ctx.missing_targets[idx];
            DestroyResult dr = destroy_cone(ctx, cur_V, single, no_ban, 1, sc);
            if (!dr.ok || dr.freed_ops < 6 || dr.destroyed_targets.size() != 1) continue;

            if (d2_idx.solve_target(dr.destroyed_targets[0], dr.freed_ops - 1, sol, deep_budget, true) &&
                !sol.empty() && static_cast<int>(sol.size()) < dr.freed_ops) {
                std::vector<uint64_t> cand_V = dr.surviving_pool;
                cand_V.insert(cand_V.end(), sol.begin(), sol.end());
                int acc = try_accept_candidate(std::move(cand_V), 0.0, false);
                if (acc > 0) {
                    ++st.sweep_improves;
                    ++st.total_moves;
                }
            }
        }
        target_costs = compute_target_exclusive_costs(ctx, cur_V, sc);
        moves_since_cost_refresh = 0;
    };

    // Full-DAG Shifted Pollard-Rho Cone Collapse Sweep (Triwalk v3 - Move 5 Sweep!)
    // Attacks every target with private cone >= 4 AND top internal nodes with sub-cone >= 4
    // against the FULL live DAG P U S1(P) U D2(P) (|P| up to 360, |S1| up to 140k!).
    auto global_shifted_factor_sweep = [&](bool initial_pass) {
        if (!cfg.enable_shifted_factor) return;
        int max_tc = 0;
        for (int c : target_costs) if (c > max_tc) max_tc = c;
        if (max_tc < 4) return;

        const double cap_sec = initial_pass
                                   ? std::min(time_budget_sec * 0.24, 2.5)
                                   : std::min(time_budget_sec * 0.10, 1.1);
        const double sf_deadline = std::min(time_budget_sec * 0.88, elapsed_sec(t0) + cap_sec);

        ClosureDag cur_dag;
        std::vector<uint64_t> core_vals;
        if (run_forward_closure(ctx, cur_V, ctx.unique_targets, cur_dag, sc, false)) {
            build_dag_children(cur_dag);
            core_vals = extract_core_values(cur_dag, 56);
        }

        std::vector<std::size_t> order(ctx.missing_targets.size());
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
            return target_costs[a] > target_costs[b];
        });

        std::vector<uint64_t> single(1), no_ban;
        ShiftedFactorOptions sfo;
        sfo.max_shifts = initial_pass ? 96 : 56;
        sfo.max_div_lifts = initial_pass ? 8 : 5;
        sfo.max_div_shifts = 8;
        sfo.max_s1_shifts = 4;
        sfo.enable_three_factor = true;
        sfo.enable_two_level = true;
        sfo.rho_r_cap = initial_pass ? (1ULL << 15) : (1ULL << 14);
        sfo.max_returned = 6;

        for (std::size_t idx : order) {
            if (elapsed_sec(t0) >= sf_deadline) break;
            if (target_costs[idx] < 4) break;
            single[0] = ctx.missing_targets[idx];
            DestroyResult dr = destroy_cone(ctx, cur_V, single, no_ban, 1, sc);
            if (!dr.ok || dr.freed_ops < 4 || dr.destroyed_targets.size() != 1) continue;

            ++st.sfactor_tries;
            ff_work.build(ctx, dr.surviving_pool, &core_vals, true);
            auto cands = ff_work.solve_shifted_factor(
                dr.destroyed_targets[0], dr.freed_ops - 1, sfo, rng, nullptr);
            for (const auto& cc : cands) {
                if (cc.cost() >= dr.freed_ops) break;
                std::vector<uint64_t> cand_V = dr.surviving_pool;
                cand_V.insert(cand_V.end(), cc.added.begin(), cc.added.end());
                const int before_len = cur_len;
                const int acc = try_accept_candidate(std::move(cand_V), 0.0, false);
                if (acc > 0) {
                    ++st.sfactor_accepts;
                    if (acc == 2 || cur_len < before_len) ++st.sfactor_improves;
                    ++st.sweep_improves;
                    ++st.total_moves;
                    break;
                }
            }
        }

        // Also sweep up to 8 high-cost internal nodes N (4 <= |E(N)| <= 10) if budget remains!
        if (elapsed_sec(t0) < sf_deadline && run_forward_closure(ctx, cur_V, ctx.unique_targets, cur_dag, sc, false)) {
            build_dag_children(cur_dag);
            core_vals = extract_core_values(cur_dag, 56);
            const int N = static_cast<int>(cur_dag.vals.size());
            struct IntNode { int id; int csize; };
            std::vector<IntNode> int_nodes;
            std::vector<uint8_t> in_cone(static_cast<std::size_t>(N), 0);
            for (int cid = 0; cid < N; ++cid) {
                if (cur_dag.is_start[static_cast<std::size_t>(cid)] ||
                    cur_dag.is_target[static_cast<std::size_t>(cid)]) continue;
                const int cc = cur_dag.consumer_count[static_cast<std::size_t>(cid)];
                if (cc < 1 || cc > 2) continue;
                std::fill(in_cone.begin(), in_cone.end(), 0);
                in_cone[static_cast<std::size_t>(cid)] = 1;
                int csize = 1;
                for (int k = static_cast<int>(cur_dag.topo_order.size()) - 1; k >= 0; --k) {
                    int u = cur_dag.topo_order[static_cast<std::size_t>(k)];
                    if (u == cid || cur_dag.is_start[static_cast<std::size_t>(u)] ||
                        cur_dag.is_target[static_cast<std::size_t>(u)]) continue;
                    const auto& ch = cur_dag.children[static_cast<std::size_t>(u)];
                    if (ch.empty()) continue;
                    bool all_in = true;
                    for (int ch_i : ch) {
                        if (!in_cone[static_cast<std::size_t>(ch_i)]) { all_in = false; break; }
                    }
                    if (all_in) { in_cone[static_cast<std::size_t>(u)] = 1; ++csize; }
                }
                if (csize >= 4 && csize <= 10) {
                    int_nodes.push_back({cid, csize});
                }
            }
            std::sort(int_nodes.begin(), int_nodes.end(), [](const IntNode& a, const IntNode& b) {
                return a.csize > b.csize;
            });
            int tested_int = 0;
            ShiftedFactorOptions sfo_i = sfo;
            sfo_i.max_shifts = 48;
            sfo_i.max_div_lifts = 4;
            sfo_i.max_returned = 4;
            for (const auto& in : int_nodes) {
                if (tested_int >= 8 || elapsed_sec(t0) >= sf_deadline) break;
                // Re-verify node still exists if cur_V changed
                ClosureDag dag2;
                if (!run_forward_closure(ctx, cur_V, ctx.unique_targets, dag2, sc, false)) break;
                build_dag_children(dag2);
                const uint64_t target_val = cur_dag.vals[static_cast<std::size_t>(in.id)];
                int cid = -1;
                const int N2 = static_cast<int>(dag2.vals.size());
                for (int i = 0; i < N2; ++i) {
                    if (dag2.vals[static_cast<std::size_t>(i)] == target_val &&
                        !dag2.is_start[static_cast<std::size_t>(i)] &&
                        !dag2.is_target[static_cast<std::size_t>(i)]) {
                        cid = i;
                        break;
                    }
                }
                if (cid < 0) continue;
                std::vector<uint8_t> ic2(static_cast<std::size_t>(N2), 0);
                ic2[static_cast<std::size_t>(cid)] = 1;
                int csize = 1;
                for (int k = static_cast<int>(dag2.topo_order.size()) - 1; k >= 0; --k) {
                    int u = dag2.topo_order[static_cast<std::size_t>(k)];
                    if (u == cid || dag2.is_start[static_cast<std::size_t>(u)] ||
                        dag2.is_target[static_cast<std::size_t>(u)]) continue;
                    const auto& ch = dag2.children[static_cast<std::size_t>(u)];
                    if (ch.empty()) continue;
                    bool all_in = true;
                    for (int ch_i : ch) if (!ic2[static_cast<std::size_t>(ch_i)]) { all_in = false; break; }
                    if (all_in) { ic2[static_cast<std::size_t>(u)] = 1; ++csize; }
                }
                if (csize < 4) continue;
                std::vector<uint8_t> is_desc(static_cast<std::size_t>(N2), 0);
                std::vector<int> qbuf;
                is_desc[static_cast<std::size_t>(cid)] = 1;
                qbuf.push_back(cid);
                for (std::size_t qi = 0; qi < qbuf.size(); ++qi) {
                    for (int ch_i : dag2.children[static_cast<std::size_t>(qbuf[qi])]) {
                        if (!is_desc[static_cast<std::size_t>(ch_i)]) {
                            is_desc[static_cast<std::size_t>(ch_i)] = 1;
                            qbuf.push_back(ch_i);
                        }
                    }
                }
                std::vector<uint64_t> K_sub;
                K_sub.reserve(static_cast<std::size_t>(N2));
                for (int i = 0; i < N2; ++i) {
                    if (!ic2[static_cast<std::size_t>(i)] && !is_desc[static_cast<std::size_t>(i)]) {
                        K_sub.push_back(dag2.vals[static_cast<std::size_t>(i)]);
                    }
                }
                ++tested_int;
                ++st.sfactor_tries;
                ff_work.build(ctx, K_sub, &core_vals, true);
                auto cands = ff_work.solve_shifted_factor(target_val, csize - 1, sfo_i, rng, nullptr);
                for (const auto& cc : cands) {
                    if (cc.cost() >= csize) break;
                    std::vector<uint64_t> cand_V;
                    cand_V.reserve(static_cast<std::size_t>(N2) + cc.added.size());
                    for (int i = 0; i < N2; ++i) {
                        if (!ic2[static_cast<std::size_t>(i)]) cand_V.push_back(dag2.vals[static_cast<std::size_t>(i)]);
                    }
                    cand_V.insert(cand_V.end(), cc.added.begin(), cc.added.end());
                    const int before_len = cur_len;
                    const int acc = try_accept_candidate(std::move(cand_V), 0.0, false);
                    if (acc > 0) {
                        ++st.sfactor_accepts;
                        if (acc == 2 || cur_len < before_len) ++st.sfactor_improves;
                        ++st.sweep_improves;
                        ++st.total_moves;
                        break;
                    }
                }
            }
        }

        target_costs = compute_target_exclusive_costs(ctx, cur_V, sc);
        cur_conc = compute_cone_concentration(target_costs);
        moves_since_cost_refresh = 0;
    };

    // Move 8 Sweep — Cross-Cone Private Intermediate Merging ("Birthday-Paradox Braider")
    // Cascades up to `max_rounds` strict or diversity-gated cross-cone merges across the full DAG!
    auto global_cross_merge_sweep = [&](bool allow_deep, bool allow_neutral_tie, int max_rounds) -> bool {
        if (!cfg.enable_cross_merge) return false;
        bool any_accepted = false;
        const double cm_deadline = std::min(time_budget_sec * 0.94, elapsed_sec(t0) + (allow_deep ? 0.85 : 0.35));

        for (int round = 0; round < max_rounds; ++round) {
            if (elapsed_sec(t0) >= cm_deadline) break;
            if (!allow_deep && !allow_neutral_tie && cur_zhash == last_cm_hash) break;
            if (allow_deep && allow_neutral_tie && cur_zhash == last_cm_deep_hash) break;

            ClosureDag cm_dag;
            if (!run_forward_closure(ctx, cur_V, ctx.unique_targets, cm_dag, sc, false)) break;
            build_dag_children(cm_dag);

            ++st.cross_merge_tries;
            CrossMergeOptions cmo;
            cmo.allow_neutral = allow_neutral_tie;
            cmo.enable_birthday_4node = true;
            cmo.enable_dual_parent = true;
            cmo.enable_deep_probe = allow_deep && cfg.enable_shifted_factor;
            cmo.enable_d2_local = cfg.enable_d2_local;
            cmo.max_returned = allow_deep ? 10 : 6;

            const uint64_t scanned_hash = cur_zhash;
            auto cands = find_cross_merge_candidates(ctx, cm_dag, cm_sc, cmo, &ff_work, &rng);
            if (!allow_deep && !allow_neutral_tie) last_cm_hash = scanned_hash;
            if (allow_deep && allow_neutral_tie) last_cm_deep_hash = scanned_hash;

            // Keep all strict improvements (net_saving >= 1) first; shuffle neutral ties (net_saving == 0)
            // so repeated Move 8 passes explore diverse cross-cone braids instead of repeating the same tie!
            std::size_t first_neutral = 0;
            while (first_neutral < cands.size() && cands[first_neutral].net_saving >= 1) ++first_neutral;
            if (cands.size() - first_neutral > 1) {
                for (std::size_t i = cands.size() - 1; i > first_neutral; --i) {
                    std::size_t j = first_neutral + static_cast<std::size_t>(
                        rng.next_int(static_cast<int>(i - first_neutral + 1)));
                    std::swap(cands[i], cands[j]);
                }
            }

            bool round_acc = false;
            bool accepted_neutral_this_round = false;
            for (const auto& cc : cands) {
                if (elapsed_sec(t0) >= cm_deadline) break;
                const int before_len = cur_len;
                const int acc = try_accept_candidate(cc.cand_V, 0.0, allow_neutral_tie);
                if (acc > 0) {
                    ++st.cross_merge_accepts;
                    if (acc == 2 || cur_len < before_len) {
                        ++st.cross_merge_improves;
                        ++st.sweep_improves;
                    } else {
                        accepted_neutral_this_round = true;
                    }
                    ++st.total_moves;
                    any_accepted = true;
                    round_acc = true;
                    break;
                }
            }
            if (!round_acc || accepted_neutral_this_round) break;
        }
        if (any_accepted) {
            target_costs = compute_target_exclusive_costs(ctx, cur_V, sc);
            cur_conc = compute_cone_concentration(target_costs);
            moves_since_cost_refresh = 0;
        }
        return any_accepted;
    };

    // Move 10 Sweep (Triwalk v5) — Brand-New Shared-Hub / Common-Factor Insertion
    // Proposes non-existent intermediate hubs H (exact/shifted GCDs, CF shared divisors,
    // B1/D1 intersections, isqrt hubs, S1/D2_local divisors) compressing 2..6 cones at once!
    auto global_hub_insert_sweep = [&](bool allow_neutral_tie, int max_hubs, int max_rounds) -> bool {
        if (!cfg.enable_hub_insert || ctx.missing_targets.size() < 2) return false;
        bool any_accepted = false;
        const double hi_deadline = std::min(time_budget_sec * 0.94, elapsed_sec(t0) + 0.55);

        for (int round = 0; round < max_rounds; ++round) {
            if (elapsed_sec(t0) >= hi_deadline) break;
            if (!allow_neutral_tie && cur_zhash == last_hi_hash) break;

            ++st.hub_insert_tries;
            HubInsertOptions hio;
            hio.max_targets_per_hub = 6;
            hio.max_hubs_to_try = max_hubs;
            hio.max_hub_build_cost = 4;
            hio.allow_neutral = allow_neutral_tie;
            hio.enable_shifted_factor = cfg.enable_shifted_factor;
            hio.enable_d2_local = cfg.enable_d2_local;
            hio.max_returned = 4;

            const uint64_t scanned_hash = cur_zhash;
            auto cands = find_hub_insert_candidates(
                ctx, cur_V, target_costs, hio, sc, pi_work, ff_work, rng);
            if (!allow_neutral_tie) last_hi_hash = scanned_hash;

            bool round_acc = false;
            bool accepted_neutral = false;
            for (const auto& hc : cands) {
                if (elapsed_sec(t0) >= hi_deadline) break;
                const int before_len = cur_len;
                const int acc = try_accept_candidate(hc.cand_V, 0.0, allow_neutral_tie);
                if (acc > 0) {
                    ++st.hub_insert_accepts;
                    if (acc == 2 || cur_len < before_len) {
                        ++st.hub_insert_improves;
                        ++st.sweep_improves;
                    } else {
                        accepted_neutral = true;
                    }
                    ++st.total_moves;
                    any_accepted = true;
                    round_acc = true;
                    break;
                }
            }
            if (!round_acc || accepted_neutral) break;
        }
        if (any_accepted) {
            target_costs = compute_target_exclusive_costs(ctx, cur_V, sc);
            cur_conc = compute_cone_concentration(target_costs);
            moves_since_cost_refresh = 0;
            if (cfg.enable_cross_merge && elapsed_sec(t0) < time_budget_sec * 0.93) {
                global_cross_merge_sweep(false, false, 2);
            }
        }
        return any_accepted;
    };

    // Move 14 Sweep (Triwalk v6) — Mid-Tree Off1 x Off1 Exact-Div & Bilinear Cone Rewiring
    auto global_mitm3_sweep = [&](bool allow_neutral_tie, int max_nodes) -> bool {
        if (!cfg.enable_mitm3) return false;
        const double deadline = std::min(time_budget_sec * 0.96, elapsed_sec(t0) + 0.18);
        ClosureDag mdag;
        if (!run_forward_closure(ctx, cur_V, ctx.unique_targets, mdag, sc, false)) return false;
        build_dag_children(mdag);
        ++st.mitm3_tries;
        last_mitm3_hash = cur_zhash;
        auto mvs = find_mitm3_midtree_moves(ctx, mdag, mitm3_work, rng, allow_neutral_tie, max_nodes, 4);
        bool any_acc = false;
        for (const auto& mv : mvs) {
            if (elapsed_sec(t0) >= deadline) break;
            const int before_len = cur_len;
            const int acc = try_accept_candidate(mv.cand_V, 0.0, allow_neutral_tie);
            if (acc > 0) {
                ++st.mitm3_accepts;
                if (acc == 2 || cur_len < before_len) {
                    ++st.mitm3_improves;
                    ++st.sweep_improves;
                }
                ++st.total_moves;
                any_acc = true;
                break;
            }
        }
        if (any_acc) {
            target_costs = compute_target_exclusive_costs(ctx, cur_V, sc);
            cur_conc = compute_cone_concentration(target_costs);
            moves_since_cost_refresh = 0;
        }
        return any_acc;
    };

    // Move 15 Sweep (Triwalk v6) — Internal-Node Algebraic & 2D/3D LLL Shared-Hub Rewiring
    auto global_illl_sweep = [&](bool allow_neutral_tie, int num_clusters) -> bool {
        if (!cfg.enable_internal_lll || cur_V.size() < 10) return false;
        const double deadline = std::min(time_budget_sec * 0.96, elapsed_sec(t0) + 0.22);
        ClosureDag idag;
        if (!run_forward_closure(ctx, cur_V, ctx.unique_targets, idag, sc, false)) return false;
        build_dag_children(idag);
        ++st.illl_tries;
        last_illl_hash = cur_zhash;
        auto mvs = find_internal_lll_hub_moves(ctx, idag, mitm3_work, rng, allow_neutral_tie, num_clusters, 3);
        bool any_acc = false;
        for (const auto& mv : mvs) {
            if (elapsed_sec(t0) >= deadline) break;
            const int before_len = cur_len;
            const int acc = try_accept_candidate(mv.cand_V, 0.0, allow_neutral_tie);
            if (acc > 0) {
                ++st.illl_accepts;
                if (acc == 2 || cur_len < before_len) {
                    ++st.illl_improves;
                    ++st.sweep_improves;
                }
                ++st.total_moves;
                any_acc = true;
                break;
            }
        }
        if (any_acc) {
            target_costs = compute_target_exclusive_costs(ctx, cur_V, sc);
            cur_conc = compute_cone_concentration(target_costs);
            moves_since_cost_refresh = 0;
        }
        return any_acc;
    };

    // Move 16 Sweep (Triwalk v6) — Multi-Node Mid-Tree Dominator Sub-DAG Rip-and-Rewire
    auto global_mtrr_sweep = [&](bool allow_neutral_tie, int num_trials) -> bool {
        if (!cfg.enable_midtree_rr || cur_V.size() < 12) return false;
        const double deadline = std::min(time_budget_sec * 0.96, elapsed_sec(t0) + 0.22);
        ClosureDag rdag;
        if (!run_forward_closure(ctx, cur_V, ctx.unique_targets, rdag, sc, false)) return false;
        build_dag_children(rdag);
        ++st.mtrr_tries;
        last_mtrr_hash = cur_zhash;
        auto mvs = find_midtree_rr_moves(ctx, rdag, mitm3_work, rng, allow_neutral_tie, num_trials, 3);
        bool any_acc = false;
        for (const auto& mv : mvs) {
            if (elapsed_sec(t0) >= deadline) break;
            const int before_len = cur_len;
            const int acc = try_accept_candidate(mv.cand_V, 0.0, allow_neutral_tie);
            if (acc > 0) {
                ++st.mtrr_accepts;
                if (acc == 2 || cur_len < before_len) {
                    ++st.mtrr_improves;
                    ++st.sweep_improves;
                }
                ++st.total_moves;
                any_acc = true;
                break;
            }
        }
        if (any_acc) {
            target_costs = compute_target_exclusive_costs(ctx, cur_V, sc);
            cur_conc = compute_cone_concentration(target_costs);
            moves_since_cost_refresh = 0;
        }
        return any_acc;
    };

    // Move 17 Sweep (Triwalk v8) — Implicit Exact-D2(V_rem) 17A/17B/17B-rev/17C/17D
    auto global_exact_d2_sweep = [&](bool allow_neutral_tie, int max_nodes, int dk_max, double cap_ms) -> bool {
        if (!cfg.enable_exact_d2 || cur_V.size() < 6) return false;
        const double deadline = std::min(time_budget_sec * 0.96, elapsed_sec(t0) + cap_ms * 0.001 + 0.04);
        ClosureDag edag;
        if (!run_forward_closure(ctx, cur_V, ctx.unique_targets, edag, sc, false)) return false;
        build_dag_children(edag);
        const auto& live_prog = !cur_prog.empty() ? cur_prog : ir.best_sched.program;
        ed2_live.build(ctx, live_prog);
        ++st.exact_d2_tries;
        last_ed2_hash = cur_zhash;
        ExactD2V8Telemetry telem;
        auto mvs = find_exact_d2_v8_moves(
            ctx, edag, ed2_work, ed2_live.valid ? &ed2_live : nullptr, rng,
            cfg.enable_v8_d2, allow_neutral_tie, max_nodes, dk_max, cap_ms, 5, &telem,
            cfg.enable_17d, cfg.enable_17e, cfg.enable_17f, cfg.enable_17g, island_tabu_hubs);
        st.exact_d2_hits_17a += telem.hits_17a;
        st.exact_d2_hits_17b += telem.hits_17b;
        st.exact_d2_hits_17b_rev += telem.hits_17b_rev;
        st.exact_d2_hits_17c += telem.hits_17c;
        st.exact_d2_hits_17d += telem.hits_17d;
        st.exact_d2_hits_17e += telem.hits_17e;
        st.exact_d2_hits_17f += telem.hits_17f;
        st.exact_d2_hits_17e_s1 += telem.hits_17e_s1;
        st.exact_d2_hits_17f_wide += telem.hits_17f_wide;
        bool any_acc = false;
        for (const auto& mv : mvs) {
            if (elapsed_sec(t0) >= deadline) break;
            const int before_len = cur_len;
            const int before_best = ir.best_len;
            const int acc = try_accept_candidate(mv.cand_V, 0.0, allow_neutral_tie);
            if (acc > 0) {
                ++st.exact_d2_accepts;
                if (mv.kind == 5) ++st.exact_d2_accepts_17b_rev;
                else if (mv.kind == 6) ++st.exact_d2_accepts_17d;
                else if (mv.kind == 8) ++st.exact_d2_accepts_17e;
                else if (mv.kind == 9) ++st.exact_d2_accepts_17f;
                else if (mv.kind == 10) ++st.exact_d2_accepts_17e_s1;
                else if (mv.kind == 11) ++st.exact_d2_accepts_17f_wide;
                if (acc == 2 || cur_len < before_len) {
                    const uint64_t saved = (cur_len < before_len)
                                               ? static_cast<uint64_t>(before_len - cur_len)
                                               : ((ir.best_len < before_best)
                                                      ? static_cast<uint64_t>(before_best - ir.best_len)
                                                      : 0ULL);
                    ++st.exact_d2_improves;
                    if (mv.kind == 5) ++st.exact_d2_improves_17b_rev;
                    else if (mv.kind == 6) ++st.exact_d2_improves_17d;
                    else if (mv.kind == 8) ++st.exact_d2_improves_17e;
                    else if (mv.kind == 9) ++st.exact_d2_improves_17f;
                    else if (mv.kind == 10) { ++st.exact_d2_improves_17e_s1; st.exact_d2_saved_ops_17e_s1 += saved; }
                    else if (mv.kind == 11) { ++st.exact_d2_improves_17f_wide; st.exact_d2_saved_ops_17f_wide += saved; }
                    ++st.sweep_improves;
                }
                ++st.total_moves;
                any_acc = true;
                break;
            }
        }
        if (any_acc) {
            target_costs = compute_target_exclusive_costs(ctx, cur_V, sc);
            cur_conc = compute_cone_concentration(target_costs);
            moves_since_cost_refresh = 0;
        }
        return any_acc;
    };

    // Move 18 Sweep (Triwalk v8) — 2-Target Joint Continued-Fraction / Shared-Hub Exact-D2 Rebuild
    auto global_move18_cf_d2_sweep = [&](bool allow_neutral_tie, int max_pairs, double cap_ms) -> bool {
        if (!cfg.enable_move18 || !cfg.enable_v8_d2 || !cfg.enable_exact_d2 || ctx.missing_targets.size() < 2 || cur_V.size() < 8) {
            return false;
        }
        const double deadline = std::min(time_budget_sec * 0.96, elapsed_sec(t0) + cap_ms * 0.001 + 0.04);
        ClosureDag edag;
        if (!run_forward_closure(ctx, cur_V, ctx.unique_targets, edag, sc, false)) return false;
        build_dag_children(edag);
        const auto& live_prog = !cur_prog.empty() ? cur_prog : ir.best_sched.program;
        ed2_live.build(ctx, live_prog);
        ++st.move18_tries;
        last_m18_hash = cur_zhash;
        ExactD2V8Telemetry telem;
        auto mvs = find_move18_cf_d2_moves(
            ctx, edag, ed2_work, ed2_live.valid ? &ed2_live : nullptr, rng,
            allow_neutral_tie, max_pairs, cap_ms, 4, &telem);
        st.move18_cf_pairs += telem.move18_cf_pairs;
        st.move18_hits += telem.move18_hits;
        bool any_acc = false;
        for (const auto& mv : mvs) {
            if (elapsed_sec(t0) >= deadline) break;
            const int before_len = cur_len;
            const int acc = try_accept_candidate(mv.cand_V, 0.0, allow_neutral_tie);
            if (acc > 0) {
                ++st.move18_accepts;
                if (acc == 2 || cur_len < before_len) {
                    ++st.move18_improves;
                    ++st.sweep_improves;
                }
                ++st.total_moves;
                any_acc = true;
                break;
            }
        }
        if (any_acc) {
            target_costs = compute_target_exclusive_costs(ctx, cur_V, sc);
            cur_conc = compute_cone_concentration(target_costs);
            moves_since_cost_refresh = 0;
        }
        return any_acc;
    };

    // Move 20 Sweep (Triwalk v10) — Joint 2-Helper Pair-Collapse (2 -> 0 / 2 -> 1 via Horn-SAT + D1 bridge)
    auto global_pair_collapse_sweep = [&](int max_pairs, double cap_ms) -> bool {
        if (!cfg.enable_pair_collapse || cur_V.size() < 8) return false;
        const double deadline = std::min(time_budget_sec * 0.96, elapsed_sec(t0) + cap_ms * 0.001 + 0.04);
        ClosureDag pdag;
        if (!run_forward_closure(ctx, cur_V, ctx.unique_targets, pdag, sc, false)) return false;
        build_dag_children(pdag);
        ++st.pair_collapse_tries;
        last_pc_hash = cur_zhash;
        PairCollapseOptions popts;
        popts.max_pairs = max_pairs;
        popts.max_broken = 6;
        popts.max_returned = 4;
        popts.time_cap_ms = cap_ms;
        PairCollapseTelemetry ptelem;
        auto mvs = find_pair_collapse_moves(ctx, pdag, ed2_work, sc, rng, popts, &ptelem);
        st.pair_collapse_pairs_tested += ptelem.pairs_tested;
        st.pair_collapse_hits_2to0 += ptelem.hits_2to0;
        st.pair_collapse_hits_2to1 += ptelem.hits_2to1;
        bool any_acc = false;
        for (const auto& mv : mvs) {
            if (elapsed_sec(t0) >= deadline) break;
            const int before_len = cur_len;
            const int before_best = ir.best_len;
            const int acc = try_accept_candidate(mv.cand_V, 0.0, false);
            if (acc > 0) {
                ++st.pair_collapse_accepts;
                if (acc == 2 || cur_len < before_len) {
                    const uint64_t saved = (cur_len < before_len)
                                               ? static_cast<uint64_t>(before_len - cur_len)
                                               : ((ir.best_len < before_best)
                                                      ? static_cast<uint64_t>(before_best - ir.best_len)
                                                      : 0ULL);
                    ++st.pair_collapse_improves;
                    st.pair_collapse_saved_ops += saved;
                    ++st.sweep_improves;
                }
                ++st.total_moves;
                any_acc = true;
                break;
            }
        }
        if (any_acc) {
            target_costs = compute_target_exclusive_costs(ctx, cur_V, sc);
            cur_conc = compute_cone_concentration(target_costs);
            moves_since_cost_refresh = 0;
        }
        return any_acc;
    };

    // Move 11 Mid-Run Memetic Crossover (Triwalk v5) against diverse parent pool
    uint64_t last_memetic_best_hash = 0ULL;
    auto run_memetic_pool_cross = [&]() -> bool {
        if (!cfg.enable_memetic || extra_parents == nullptr || extra_parents->empty()) return false;
        if (ctx.missing_targets.size() < 2) return false;
        const uint64_t bhash = compute_zobrist(ir.best_V);
        if (bhash == last_memetic_best_hash) return false;
        last_memetic_best_hash = bhash;

        TracedParent cur_tp = !ir.best_sched.program.empty()
                                  ? trace_parent_program(ctx, ir.best_sched.program)
                                  : trace_parent_values(ctx, ir.best_V, sc);
        if (!cur_tp.valid) return false;

        std::vector<TracedParent> parents;
        parents.reserve(1 + extra_parents->size());
        parents.push_back(std::move(cur_tp));
        for (const auto& ep : *extra_parents) {
            if (ep.valid && ep.zhash != parents[0].zhash) {
                parents.push_back(ep);
            }
        }
        if (parents.size() < 2) return false;

        MemeticCrossOptions mopts;
        mopts.max_parents = cfg.enable_gen_memetic ? 12 : 4;
        mopts.max_elite_pairs = cfg.enable_gen_memetic ? 12 : 6;
        mopts.num_subset_trials = cfg.enable_gen_memetic ? 8 : 4;
        mopts.max_returned = cfg.enable_gen_memetic ? 6 : 4;
        mopts.max_len_slack = 4;
        mopts.time_cap_ms = cfg.enable_gen_memetic ? 220.0 : 0.0;
        mopts.enable_union_prune = true;
        mopts.enable_set_cover = true;

        auto offspring = generate_memetic_offspring(ctx, parents, mopts, sc, rng);
        st.memetic_offspring += static_cast<uint64_t>(offspring.size());
        bool any_acc = false;
        for (const auto& off : offspring) {
            if (elapsed_sec(t0) >= time_budget_sec * 0.93) break;
            const int before_len = cur_len;
            const int acc = try_accept_candidate(off.values, 0.0, cfg.enable_lateral);
            if (acc > 0) {
                ++st.memetic_accepts;
                if (acc == 2 || cur_len < before_len) {
                    ++st.memetic_improves;
                    ++st.sweep_improves;
                }
                ++st.total_moves;
                any_acc = true;
                if (acc == 2) break;
            }
        }
        if (any_acc) {
            target_costs = compute_target_exclusive_costs(ctx, cur_V, sc);
            cur_conc = compute_cone_concentration(target_costs);
            moves_since_cost_refresh = 0;
        }
        return any_acc;
    };

    // Bounded ILS Basin-Hopping Kick (Triwalk v4):
    // Ruin 3..4 high-cost / peak-overlapping target cones simultaneously with helper tabu,
    // rebuild into a fresh basin (allowing bounded +2 uphill slack), run fast greedy descent
    // (CrossMerge + targeted Move 5 + shortcut), keep if competitive else strictly restore best_V!
    auto run_ils_kick = [&]() {
        if (!cfg.enable_ils || ctx.missing_targets.size() < 3) return;
        const double now = elapsed_sec(t0);
        if (time_budget_sec - now < 0.85) return;

        ++st.ils_kicks;
        last_ils_time = now;

        const std::vector<uint64_t>& base_V =
            (cur_len <= ir.best_len + 1 && !cur_V.empty() && rng.next_int(100) < 35) ? cur_V : ir.best_V;
        const auto& base_prog =
            (&base_V == &cur_V && !cur_prog.empty()) ? cur_prog : ir.best_sched.program;

        std::vector<int> base_tc = compute_target_exclusive_costs(ctx, base_V, sc);
        const int nT = static_cast<int>(ctx.missing_targets.size());
        const int K = (nT >= 4 && (ir.best_peak >= ctx.num_registers - 1 || rng.next_int(100) < 45)) ? 4 : 3;

        std::vector<uint8_t> picked(static_cast<std::size_t>(nT), 0);
        std::vector<uint64_t> seed_targets;
        seed_targets.reserve(static_cast<std::size_t>(K));

        const int pick_mode = rng.next_int(3);
        if (pick_mode == 0 && !base_prog.empty() && ir.best_peak >= ctx.num_registers - 3) {
            // Peak-overlap targets: rank targets closest to peak-live window
            BottleneckAnalysis ba = analyze_program_bottlenecks(ctx, base_prog);
            const int peak_mid = (ba.peak_lo + ba.peak_hi) / 2;
            std::unordered_map<uint64_t, int> def_pos;
            std::vector<uint64_t> regs(static_cast<std::size_t>(ctx.num_registers), 0ULL);
            for (std::size_t i = 0; i < ctx.spec.starting_values.size() && i < regs.size(); ++i) {
                regs[i] = ctx.spec.starting_values[i];
            }
            for (int step = 0; step < static_cast<int>(base_prog.size()); ++step) {
                const auto& ins = base_prog[static_cast<std::size_t>(step)];
                const uint64_t va = regs[static_cast<std::size_t>(ins.i)];
                const uint64_t vb = regs[static_cast<std::size_t>(ins.j)];
                uint64_t val = 0ULL;
                if (!reg_sched::eval_op(ins.op, va, vb, ctx.value_limit, val)) break;
                regs[static_cast<std::size_t>(ins.d)] = val;
                if (ctx.is_target(val) && !def_pos.count(val)) def_pos[val] = step;
            }
            std::vector<std::pair<double, int>> scored;
            scored.reserve(static_cast<std::size_t>(nT));
            for (int i = 0; i < nT; ++i) {
                uint64_t tv = ctx.missing_targets[static_cast<std::size_t>(i)];
                int dp = def_pos.count(tv) ? def_pos[tv] : peak_mid;
                double sc_pk = static_cast<double>(base_tc[static_cast<std::size_t>(i)]) * 3.0 -
                               0.15 * static_cast<double>(std::abs(dp - peak_mid)) +
                               1.5 * rng.next_double();
                scored.push_back({sc_pk, i});
            }
            std::sort(scored.begin(), scored.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
            for (int k = 0; k < K && k < static_cast<int>(scored.size()); ++k) {
                picked[static_cast<std::size_t>(scored[static_cast<std::size_t>(k)].second)] = 1;
                seed_targets.push_back(ctx.missing_targets[static_cast<std::size_t>(scored[static_cast<std::size_t>(k)].second)]);
            }
        } else if (pick_mode == 1) {
            // Log-value cluster around a high-cost seed
            std::vector<std::pair<int, int>> ord;
            ord.reserve(static_cast<std::size_t>(nT));
            for (int i = 0; i < nT; ++i) ord.push_back({base_tc[static_cast<std::size_t>(i)], i});
            std::sort(ord.begin(), ord.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
            const int top_n = std::min(nT, 8);
            const int s0 = ord[static_cast<std::size_t>(rng.next_int(top_n))].second;
            picked[static_cast<std::size_t>(s0)] = 1;
            const uint64_t t0v = ctx.missing_targets[static_cast<std::size_t>(s0)];
            seed_targets.push_back(t0v);
            const double l0 = std::log2(static_cast<double>(t0v) + 1.0);
            for (int k = 1; k < K; ++k) {
                int best_j = -1;
                double best_d = 1e18;
                for (int j = 0; j < nT; ++j) {
                    if (picked[static_cast<std::size_t>(j)]) continue;
                    double lj = std::log2(static_cast<double>(ctx.missing_targets[static_cast<std::size_t>(j)]) + 1.0);
                    double d = std::abs(l0 - lj) + 0.25 * rng.next_double();
                    if (d < best_d) { best_d = d; best_j = j; }
                }
                if (best_j < 0) break;
                picked[static_cast<std::size_t>(best_j)] = 1;
                seed_targets.push_back(ctx.missing_targets[static_cast<std::size_t>(best_j)]);
            }
        } else {
            // Highest private-cone cost targets (with slight stochasticity)
            std::vector<std::pair<double, int>> ord;
            ord.reserve(static_cast<std::size_t>(nT));
            for (int i = 0; i < nT; ++i) {
                ord.push_back({static_cast<double>(base_tc[static_cast<std::size_t>(i)]) + 2.0 * rng.next_double(), i});
            }
            std::sort(ord.begin(), ord.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
            for (int k = 0; k < K && k < static_cast<int>(ord.size()); ++k) {
                seed_targets.push_back(ctx.missing_targets[static_cast<std::size_t>(ord[static_cast<std::size_t>(k)].second)]);
            }
        }
        if (seed_targets.size() < 3) return;

        DestroyResult dr = destroy_cone(ctx, base_V, seed_targets, {}, K + 1, sc);
        if (!dr.ok || dr.destroyed_targets.size() < 3 || dr.freed_ops < static_cast<int>(dr.destroyed_targets.size()) + 1) {
            return;
        }

        // Strict tabu on removed private helpers forces a genuine basin escape!
        StampedU64Map tabu_map;
        tabu_map.init(dr.removed_helpers.size() + 16);
        for (uint64_t hv : dr.removed_helpers) tabu_map.insert_or_assign(hv, 1ULL);

        pi_work.build(ctx, dr.surviving_pool, dr.destroyed_targets);
        ff_work.build(ctx, dr.surviving_pool, nullptr, true);

        // Tight +1 slack first (forces near-equal-cost basin escape!); widen to +2 on fallback pass if needed
        std::vector<uint64_t> best_kick_added;
        int best_kick_cost = dr.freed_ops + 2;

        // Try 2 distinct orderings: random shuffle (tight +1) + ascending (fallback up to +2)
        std::vector<std::vector<uint64_t>> kick_orders(2, dr.destroyed_targets);
        for (int i = static_cast<int>(kick_orders[0].size()) - 1; i > 0; --i) {
            std::swap(kick_orders[0][static_cast<std::size_t>(i)],
                      kick_orders[0][static_cast<std::size_t>(rng.next_int(i + 1))]);
        }
        std::sort(kick_orders[1].begin(), kick_orders[1].end());

        for (int oi = 0; oi < 2; ++oi) {
            if (oi == 1 && !best_kick_added.empty()) break;
            if (oi == 1) best_kick_cost = dr.freed_ops + 3;
            pi_work.clear_overlay();
            ff_work.clear_overlay();
            std::vector<uint64_t> added_all;
            bool ok = true;
            const auto& ord = kick_orders[static_cast<std::size_t>(oi)];
            for (std::size_t ti = 0; ti < ord.size(); ++ti) {
                const uint64_t tv = ord[ti];
                if (ff_work.in_P(tv)) continue;
                const int rem_t = static_cast<int>(ord.size() - ti - 1);
                const int bud = best_kick_cost - 1 - static_cast<int>(added_all.size()) - rem_t;
                if (bud < 1) { ok = false; break; }

                std::vector<uint64_t> sol;
                RebuildOptions ro;
                ro.max_cost = std::min(bud, 9);
                // Enforce strict helper tabu on first 2 ruined targets to guarantee genuine basin escape!
                const bool use_strict = (oi == 0) && (ti < 2);
                ro.strict_tabu = use_strict;
                ro.enable_layer3b = (ro.max_cost >= 3);
                ro.enable_layer4 = (ro.max_cost >= 4);
                ro.enable_d2_mitm = cfg.enable_d2_mitm && (ro.max_cost >= 4 && cur_V.size() < 240);
                ro.enable_d2_local = cfg.enable_d2_local;
            ro.enable_mitm3 = cfg.enable_mitm3;
                ro.enable_beam = false;
                ro.beam_width = 8;
                ro.max_returned = 2;
                auto rc = rebuild_single_target(pi_work, tv, ro, &tabu_map, rng);
                if (!rc.empty()) sol = rc[0].added;

                if (cfg.enable_shifted_factor && bud >= 2) {
                    const int sf_bud = sol.empty() ? std::min(bud, 9) : std::min(bud, static_cast<int>(sol.size()) - 1);
                    if (sf_bud >= 2) {
                        ShiftedFactorOptions sfo;
                        sfo.max_shifts = 20;
                        sfo.max_div_lifts = 2;
                        sfo.max_div_shifts = 4;
                        sfo.max_s1_shifts = 2;
                        sfo.strict_tabu = use_strict;
                        sfo.enable_three_factor = true;
                        sfo.enable_two_level = false;
                        sfo.rho_r_cap = (1ULL << 13);
                        sfo.max_returned = 1;
                        auto scands = ff_work.solve_shifted_factor(tv, sf_bud, sfo, rng, &tabu_map);
                        if (!scands.empty() && (sol.empty() || scands[0].added.size() < sol.size())) {
                            sol = scands[0].added;
                        }
                    }
                }
                if (sol.empty() && use_strict) {
                    ro.strict_tabu = false;
                    rc = rebuild_single_target(pi_work, tv, ro, &tabu_map, rng);
                    if (!rc.empty()) sol = rc[0].added;
                }
                if (sol.empty()) { ok = false; break; }
                pi_work.add_overlay_values(sol);
                ff_work.add_overlay_values(sol);
                added_all.insert(added_all.end(), sol.begin(), sol.end());
            }
            pi_work.clear_overlay();
            ff_work.clear_overlay();
            if (ok && static_cast<int>(added_all.size()) < best_kick_cost) {
                best_kick_cost = static_cast<int>(added_all.size());
                best_kick_added = std::move(added_all);
            }
        }

        if (best_kick_added.empty()) return;

        std::vector<uint64_t> kick_V = dr.surviving_pool;
        kick_V.insert(kick_V.end(), best_kick_added.begin(), best_kick_added.end());
        if (!fast_quench_value_set(ctx, kick_V, sc, 24)) return;
        const int klen = non_start_count(ctx, kick_V);
        const uint64_t kzh = compute_zobrist(kick_V);
        if (klen > ir.best_len + 3 || kzh == cur_zhash) return;

        // Verify schedule feasibility of the kicked basin
        const std::vector<reg_sched::Instruction>* inc_p =
            !ir.best_sched.program.empty() ? &ir.best_sched.program : nullptr;
        reg_sched::ScheduleResult ksched = schedule_candidate(
            ctx, kick_V, inc_p, cfg.enable_splice, true, ir.best_len,
            ir.best_peak, cfg.enable_soft_reg, cfg.soft_reg_cap,
            rng.next_u64(), sc, st.splice_saves, st.thorough_rescues,
            cfg.enable_move19, &st.soft_cap_rescue_tries,
            &st.soft_cap_rescued_sched, &st.soft_cap_rescued_remat);
        if (!ksched.valid_program) return;
        const int kpeak = ksched.peak_registers;
        if (kpeak > ctx.num_registers && (!cfg.enable_soft_reg || kpeak > cfg.soft_reg_cap)) return;

        // Adopt kicked basin temporarily & run fast greedy descent (CrossMerge + targeted Move 5)!
        ++st.ils_accepts;
        const int best_len_before = ir.best_len;
        const int best_peak_before = ir.best_peak;

        cur_V = std::move(kick_V);
        if (ksched.feasible && ksched.verified) cur_prog = std::move(ksched.program);
        cur_len = non_start_count(ctx, cur_V);
        cur_peak = kpeak;
        cur_E = energy_of(cur_len, cur_peak);
        cur_zhash = compute_zobrist(cur_V);
        push_tabu_visited(cur_zhash);
        target_costs = compute_target_exclusive_costs(ctx, cur_V, sc);
        cur_conc = compute_cone_concentration(target_costs);
        moves_since_cost_refresh = 0;

        if (ksched.feasible && ksched.verified &&
            (ksched.num_instructions < ir.best_len ||
             (ksched.num_instructions == ir.best_len && kpeak < ir.best_peak))) {
            ir.best_V = cur_V;
            ir.best_sched = ksched;
            ir.best_len = ksched.num_instructions;
            ir.best_peak = kpeak;
            ir.best_peak_prof = compute_peak_profile(ctx, ksched.program);
            if (ir.best_peak_prof.peak_live < kpeak) ir.best_peak_prof.peak_live = kpeak;
            moves_since_best = 0;
            last_best_time = elapsed_sec(t0);
            record_lineage(ir.best_len, ir.best_peak, ir.best_V);
        }

        // Fast greedy descent on kicked basin:
        // (1) Move 8 CrossMerge cascade to braid newly constructed cones with the rest of the DAG!
        const double descent_deadline = std::min(time_budget_sec * 0.93, elapsed_sec(t0) + std::min(1.3, std::max(0.4, (time_budget_sec - elapsed_sec(t0)) * 0.22)));
        if (cfg.enable_cross_merge && elapsed_sec(t0) < descent_deadline) {
            global_cross_merge_sweep(false, false, 4);
        }
        // (2) Targeted Move 5 + Deep MITM polish on the ruined targets + top 3 highest-cost targets!
        std::vector<uint64_t> probe_targets = dr.destroyed_targets;
        {
            std::vector<std::size_t> tord(ctx.missing_targets.size());
            std::iota(tord.begin(), tord.end(), 0);
            std::sort(tord.begin(), tord.end(), [&](std::size_t a, std::size_t b) {
                return target_costs[a] > target_costs[b];
            });
            for (std::size_t i = 0; i < std::min<std::size_t>(3, tord.size()); ++i) {
                uint64_t tv = ctx.missing_targets[tord[i]];
                if (std::find(probe_targets.begin(), probe_targets.end(), tv) == probe_targets.end()) {
                    probe_targets.push_back(tv);
                }
            }
        }
        for (uint64_t tv : probe_targets) {
            if (elapsed_sec(t0) >= descent_deadline) break;
            DestroyResult d2 = destroy_cone(ctx, cur_V, {tv}, {}, 1, sc);
            if (!d2.ok || d2.destroyed_targets.size() != 1 || d2.freed_ops < 3) continue;
            pi_work.build(ctx, d2.surviving_pool, d2.destroyed_targets);
            if (cfg.enable_d2_local) pi_work.ensure_d2_local(nullptr, 16384);
            else pi_work.clear_d2_local();
            RebuildOptions ro2;
            ro2.max_cost = d2.freed_ops - 1;
            ro2.enable_layer3b = (ro2.max_cost >= 3);
            ro2.enable_layer4 = (ro2.max_cost >= 4);
            ro2.enable_d2_mitm = cfg.enable_d2_mitm && (ro2.max_cost >= 4);
            ro2.enable_d2_local = cfg.enable_d2_local;
            ro2.enable_beam = false;
            ro2.max_returned = 1;
            auto rc2 = rebuild_single_target(pi_work, tv, ro2, nullptr, rng);
            if (!rc2.empty() && rc2[0].cost() < d2.freed_ops) {
                std::vector<uint64_t> cV2 = d2.surviving_pool;
                cV2.insert(cV2.end(), rc2[0].added.begin(), rc2[0].added.end());
                try_accept_candidate(std::move(cV2), 0.0, false);
                continue;
            }
            if (cfg.enable_shifted_factor && d2.freed_ops >= 4) {
                ff_work.build(ctx, d2.surviving_pool, nullptr, true);
                ShiftedFactorOptions sfo2;
                sfo2.max_shifts = 28;
                sfo2.max_div_lifts = 3;
                sfo2.max_div_shifts = 4;
                sfo2.max_s1_shifts = 2;
                sfo2.enable_three_factor = true;
                sfo2.enable_two_level = false;
                sfo2.rho_r_cap = (1ULL << 13);
                sfo2.max_returned = 2;
                auto sc2 = ff_work.solve_shifted_factor(tv, d2.freed_ops - 1, sfo2, rng, nullptr);
                if (!sc2.empty()) {
                    std::vector<uint64_t> cV2 = d2.surviving_pool;
                    cV2.insert(cV2.end(), sc2[0].added.begin(), sc2[0].added.end());
                    try_accept_candidate(std::move(cV2), 0.0, false);
                }
            }
        }
        if (cfg.enable_exact_d2 && elapsed_sec(t0) < descent_deadline) {
            global_exact_d2_sweep(false, 5, 6, 45.0);
        }
        if (cfg.enable_move18 && cfg.enable_v8_d2 && cfg.enable_exact_d2 && elapsed_sec(t0) < descent_deadline) {
            global_move18_cf_d2_sweep(false, 2, 40.0);
        }
        if (cfg.enable_hub_insert && elapsed_sec(t0) < descent_deadline) {
            global_hub_insert_sweep(false, 4, 1);
        }
        if (cfg.enable_cross_merge && elapsed_sec(t0) < descent_deadline) {
            global_cross_merge_sweep(false, false, 2);
        }

        if (ir.best_len < best_len_before ||
            (ir.best_len == best_len_before && ir.best_peak < best_peak_before)) {
            ++st.ils_improves;
        }

        // Strict Rollback Safety: if descent didn't reach within +1 of global best, snap back immediately!
        if (cur_len > ir.best_len + 1) {
            cur_V = ir.best_V;
            cur_prog = ir.best_sched.program;
            cur_len = ir.best_len;
            cur_peak = ir.best_peak;
            cur_peak_prof = ir.best_peak_prof;
            cur_E = energy_of(cur_len, cur_peak);
            cur_zhash = compute_zobrist(cur_V);
            ils_grace_moves = 0;
        } else {
            ils_grace_moves = 60;
        }
        target_costs = compute_target_exclusive_costs(ctx, cur_V, sc);
        cur_conc = compute_cone_concentration(target_costs);
        moves_since_cost_refresh = 0;
    };

    // Initial shortcut sweep + Full-DAG Shifted Pollard-Rho sweep + Move 8 CrossMerge + Shared-Core D2 sweep!
    // Skip redundant initial sweeps on Phase 1 (soft-reg island continuing directly from Phase 0's best)
    // so Phase 1 spends 100% of its budget in the main Moves 1-9 search loop!
    if (island_id != 1) {
        global_shortcut_sweep();
        if (cfg.enable_shifted_factor && time_budget_sec >= 1.5) {
            global_shifted_factor_sweep(island_id == 0);
        }
        if (cfg.enable_cross_merge && time_budget_sec >= 0.8) {
            global_cross_merge_sweep(true, false, 6);
        }
        if (cfg.enable_hub_insert && time_budget_sec >= 1.2) {
            global_hub_insert_sweep(false, 6, 2);
        }
        if (cfg.enable_mitm3 && time_budget_sec >= 0.6) {
            global_mitm3_sweep(false, 12);
        }
        if (cfg.enable_internal_lll && time_budget_sec >= 0.8) {
            global_illl_sweep(false, 3);
        }
        if (cfg.enable_midtree_rr && time_budget_sec >= 0.8) {
            global_mtrr_sweep(false, 3);
        }
        if (cfg.enable_exact_d2 && time_budget_sec >= 0.8) {
            global_exact_d2_sweep(false, 12, 8, 220.0);
        }
        if (cfg.enable_move18 && cfg.enable_v8_d2 && cfg.enable_exact_d2 && time_budget_sec >= 1.0) {
            global_move18_cf_d2_sweep(false, 5, 160.0);
        }
        if (cfg.enable_d2_mitm && time_budget_sec >= 8.0 && island_id == 0) {
            const std::size_t s1_exp = (time_budget_sec >= 12.0) ? 2600ULL : 1800ULL;
            global_d2_bank_sweep(s1_exp);
        }
    }

    // Helper: weighted pick of a target index by exclusive cone cost
    auto pick_weighted_target = [&](const std::vector<uint8_t>& used_mask) -> int {
        int n = static_cast<int>(ctx.missing_targets.size());
        if (rng.next_int(100) < 30) {
            // Uniform pick among unused
            int tries = 0;
            while (tries++ < 16) {
                int idx = rng.next_int(n);
                if (!used_mask[static_cast<std::size_t>(idx)]) return idx;
            }
        }
        double total_w = 0.0;
        for (int i = 0; i < n; ++i) {
            if (used_mask[static_cast<std::size_t>(i)]) continue;
            double c = static_cast<double>(std::max(1, target_costs[static_cast<std::size_t>(i)]));
            total_w += c * c;
        }
        if (total_w <= 0.0) return -1;
        double r = rng.next_double() * total_w;
        double acc = 0.0;
        for (int i = 0; i < n; ++i) {
            if (used_mask[static_cast<std::size_t>(i)]) continue;
            double c = static_cast<double>(std::max(1, target_costs[static_cast<std::size_t>(i)]));
            acc += c * c;
            if (acc >= r) return i;
        }
        for (int i = 0; i < n; ++i) if (!used_mask[static_cast<std::size_t>(i)]) return i;
        return -1;
    };

    // Main Triwalk v3 Annealing + Cone-LNS + Shifted Pollard-Rho + Peak-Shedding + R&R-2 loop
    uint64_t iter = 0;
    while (elapsed_sec(t0) < time_budget_sec * 0.97) {
        ++iter;
        ++st.total_moves;
        ++moves_since_best;

        if (ils_grace_moves > 0) --ils_grace_moves;

        // Refresh exclusive cone costs periodically
        if (moves_since_cost_refresh >= 20) {
            target_costs = compute_target_exclusive_costs(ctx, cur_V, sc);
            cur_conc = compute_cone_concentration(target_costs);
            moves_since_cost_refresh = 0;
        }

        // Periodic shortcut sweep + shifted-factor sweep + Move 8 CrossMerge + ILS stall-escape kick
        if ((iter % 180ULL) == 0ULL && elapsed_sec(t0) < time_budget_sec * 0.92) {
            global_shortcut_sweep();
        }
        if (cfg.enable_shifted_factor && (iter % 260ULL) == 130ULL &&
            elapsed_sec(t0) < time_budget_sec * 0.88) {
            global_shifted_factor_sweep(false);
        }
        if (cfg.enable_cross_merge && (iter % 120ULL) == 60ULL &&
            cur_zhash != last_cm_hash && elapsed_sec(t0) < time_budget_sec * 0.92) {
            global_cross_merge_sweep(false, false, 3);
        }
        if (cfg.enable_hub_insert && (iter % 180ULL) == 90ULL &&
            cur_zhash != last_hi_hash && elapsed_sec(t0) < time_budget_sec * 0.90) {
            global_hub_insert_sweep(false, 5, 1);
        }
        if (cfg.enable_mitm3 && (iter % 140ULL) == 45ULL &&
            cur_zhash != last_mitm3_hash && elapsed_sec(t0) < time_budget_sec * 0.93) {
            global_mitm3_sweep(false, 8);
        }
        if (cfg.enable_internal_lll && (iter % 190ULL) == 105ULL &&
            cur_zhash != last_illl_hash && elapsed_sec(t0) < time_budget_sec * 0.92) {
            global_illl_sweep(false, 3);
        }
        if (cfg.enable_midtree_rr && (iter % 170ULL) == 135ULL &&
            cur_zhash != last_mtrr_hash && elapsed_sec(t0) < time_budget_sec * 0.92) {
            global_mtrr_sweep(false, 3);
        }
        if (cfg.enable_exact_d2 && (iter % 150ULL) == 75ULL &&
            cur_zhash != last_ed2_hash && elapsed_sec(t0) < time_budget_sec * 0.93) {
            global_exact_d2_sweep(false, 6, 6, 75.0);
        }
        if (cfg.enable_move18 && cfg.enable_v8_d2 && cfg.enable_exact_d2 && (iter % 160ULL) == 115ULL &&
            cur_zhash != last_m18_hash && elapsed_sec(t0) < time_budget_sec * 0.93) {
            global_move18_cf_d2_sweep(false, 3, 65.0);
        }
        if (cfg.enable_pair_collapse && (iter % 130ULL) == 85ULL &&
            cur_zhash != last_pc_hash && elapsed_sec(t0) < time_budget_sec * 0.93) {
            global_pair_collapse_sweep(300, 45.0);
        }
        if (cfg.enable_ils) {
            const double now_s = elapsed_sec(t0);
            const int stag_moves = (cur_V.size() >= 220) ? 28 : ((cur_V.size() >= 140) ? 65 : 140);
            const double stag_sec = std::max(1.4, std::min(3.8, time_budget_sec * 0.13));
            const double cool_sec = std::max(1.5, std::min(4.2, time_budget_sec * 0.14));
            if (moves_since_best >= stag_moves &&
                (now_s - last_best_time) >= stag_sec &&
                (now_s - last_ils_time) >= cool_sec &&
                (time_budget_sec - now_s) >= std::max(1.1, time_budget_sec * 0.10)) {
                if (!run_memetic_pool_cross()) {
                    run_ils_kick();
                }
            }
        }
        if ((moves_since_best >= 220 || (cfg.enable_ils && ils_grace_moves == 0 && moves_since_best >= 65)) &&
            cur_len > ir.best_len + 1) {
            // Snap back to best_V to start a fresh basin walk
            cur_V = ir.best_V;
            cur_prog = ir.best_sched.program;
            cur_len = ir.best_len;
            cur_peak = ir.best_peak;
            cur_peak_prof = ir.best_peak_prof;
            cur_E = energy_of(cur_len, cur_peak);
            cur_zhash = compute_zobrist(cur_V);
            target_costs = compute_target_exclusive_costs(ctx, cur_V, sc);
            cur_conc = compute_cone_concentration(target_costs);
            moves_since_cost_refresh = 0;
            moves_since_best = 80;
        }

        // Cyclic annealing temperature schedule
        double cyc_frac = static_cast<double>(iter % static_cast<uint64_t>(cycle_iters)) /
                          static_cast<double>(cycle_iters);
        double temp = cfg.enable_lateral
                          ? (temp_lo + 0.5 * (temp_hi - temp_lo) * (1.0 + std::cos(3.141592653589793 * cyc_frac)))
                          : 0.0;

        // Decide move type:
        //   0: Move 1 — 1..max_destroy Target Cone Destroy & Rebuild (Cone-LNS + Deep MITM)
        //   1: Move 2 — Value-Set Triwalk Lateral Basin Hopping (helper/cone + strict tabu)
        //   2: Move 3 — Joint Shared-Hub / Constant Swap
        //   3: Move 4 — Direct Helper-Drop Cascade Repair (Internal Sub-Cone + Low-Fanout Drop)
        //   4: Move 5 — Full-DAG Shifted Pollard-Rho Cone Collapse (targets & internal nodes)
        //   5: Move 6 — Peak-Shedding / Rematerialization (when peak_live >= 46)
        //   6: Move 7 — 2-Target Joint Ruin-and-Recreate (R&R-2: direct bridges + hubs + Pollard-Rho)
        int max_tc_now = 1;
        for (int tc : target_costs) if (tc > max_tc_now) max_tc_now = tc;

        int w0 = 26;
        int w1 = cfg.enable_lateral ? 16 : 0;
        int w2 = cfg.enable_hub_swap ? 10 : 0;
        int w3 = cfg.enable_helper_drop ? 10 : 0;
        int w4 = (cfg.enable_shifted_factor && max_tc_now >= 3) ? 18 : 0;
        int w5 = (cfg.enable_peak_shed && cur_peak >= ctx.num_registers - 2) ? 10 : 0;
        int w6 = (cfg.enable_rr2 && ctx.missing_targets.size() >= 2) ? 12 : 0;
        int w7 = (cfg.enable_cross_merge && (cur_zhash != last_cm_hash || cur_zhash != last_cm_deep_hash)) ? 10 : 0;
        int w8 = (cfg.enable_rrk && ctx.missing_targets.size() >= 3)
                     ? (cur_peak >= ctx.num_registers - 1 ? 8 : 6)
                     : 0;
        int w9 = (cfg.enable_hub_insert && ctx.missing_targets.size() >= 2)
                     ? ((cur_zhash != last_hi_hash) ? 9 : 3)
                     : 0;
        int w10 = (cfg.enable_backbone_rrk && ctx.missing_targets.size() >= 4)
                      ? ((pz.family == "shared" || pz.family == "multiplicative") ? 8 : 5)
                      : 0;
        int w11 = cfg.enable_mitm3 ? 12 : 0;
        int w12 = (cfg.enable_internal_lll && cur_V.size() >= 10) ? 10 : 0;
        int w13 = (cfg.enable_midtree_rr && cur_V.size() >= 12) ? 12 : 0;
        int w14 = (cfg.enable_exact_d2 && max_tc_now >= 3 && cur_V.size() >= 6) ? 14 : 0;
        int w15 = (cfg.enable_move18 && cfg.enable_v8_d2 && cfg.enable_exact_d2 && ctx.missing_targets.size() >= 2 && cur_V.size() >= 8) ? 10 : 0;
        int w16 = (cfg.enable_pair_collapse && cur_V.size() >= 8) ? ((cur_zhash != last_pc_hash) ? 8 : 2) : 0;
        int w_tot = w0 + w1 + w2 + w3 + w4 + w5 + w6 + w7 + w8 + w9 + w10 + w11 + w12 + w13 + w14 + w15 + w16;
        int roll = rng.next_int(w_tot);
        int move_type = 0;
        if (roll < w0) move_type = 0;
        else if (roll < w0 + w1) move_type = 1;
        else if (roll < w0 + w1 + w2) move_type = 2;
        else if (roll < w0 + w1 + w2 + w3) move_type = 3;
        else if (roll < w0 + w1 + w2 + w3 + w4) move_type = 4;
        else if (roll < w0 + w1 + w2 + w3 + w4 + w5) move_type = 5;
        else if (roll < w0 + w1 + w2 + w3 + w4 + w5 + w6) move_type = 6;
        else if (roll < w0 + w1 + w2 + w3 + w4 + w5 + w6 + w7) move_type = 7;
        else if (roll < w0 + w1 + w2 + w3 + w4 + w5 + w6 + w7 + w8) move_type = 8;
        else if (roll < w0 + w1 + w2 + w3 + w4 + w5 + w6 + w7 + w8 + w9) move_type = 9;
        else if (roll < w0 + w1 + w2 + w3 + w4 + w5 + w6 + w7 + w8 + w9 + w10) move_type = 10;
        else if (roll < w0 + w1 + w2 + w3 + w4 + w5 + w6 + w7 + w8 + w9 + w10 + w11) move_type = 11;
        else if (roll < w0 + w1 + w2 + w3 + w4 + w5 + w6 + w7 + w8 + w9 + w10 + w11 + w12) move_type = 12;
        else if (roll < w0 + w1 + w2 + w3 + w4 + w5 + w6 + w7 + w8 + w9 + w10 + w11 + w12 + w13) move_type = 13;
        else if (roll < w0 + w1 + w2 + w3 + w4 + w5 + w6 + w7 + w8 + w9 + w10 + w11 + w12 + w13 + w14) move_type = 14;
        else if (roll < w0 + w1 + w2 + w3 + w4 + w5 + w6 + w7 + w8 + w9 + w10 + w11 + w12 + w13 + w14 + w15) move_type = 15;
        else move_type = 16;

        // ====================================================================
        // MOVE 1: 1-to-3 Target Cone Destroy & Rebuild (Cone-LNS)
        // ====================================================================
        if (move_type == 0) {
            ++st.cone_tries;
            int nT = static_cast<int>(ctx.missing_targets.size());
            int m = 1;
            if (cfg.max_destroy >= 2 && nT >= 2) {
                int mr = rng.next_int(100);
                if (cfg.max_destroy >= 3 && nT >= 3 && mr >= 82) m = 3;
                else if (mr >= 44) m = 2;
            }

            std::vector<uint8_t> used(static_cast<std::size_t>(nT), 0);
            std::vector<uint64_t> seed_targets;
            seed_targets.reserve(static_cast<std::size_t>(m));

            int first_idx = pick_weighted_target(used);
            if (first_idx < 0) continue;
            used[static_cast<std::size_t>(first_idx)] = 1;
            uint64_t t0_val = ctx.missing_targets[static_cast<std::size_t>(first_idx)];
            seed_targets.push_back(t0_val);

            // Pick companion targets (related by log-scale, pairwise GCD, or cost)
            for (int k = 1; k < m; ++k) {
                int strat = rng.next_int(100);
                int pick = -1;
                if (strat < 42) {
                    // Closest in log-scale / magnitude
                    double best_dist = 1e18;
                    double l0 = std::log2(static_cast<double>(t0_val) + 1.0);
                    for (int j = 0; j < nT; ++j) {
                        if (used[static_cast<std::size_t>(j)]) continue;
                        double lj = std::log2(static_cast<double>(ctx.missing_targets[static_cast<std::size_t>(j)]) + 1.0);
                        double d = std::abs(l0 - lj) + 0.15 * rng.next_double();
                        if (d < best_dist) { best_dist = d; pick = j; }
                    }
                } else if (strat < 72) {
                    // Largest pairwise GCD
                    uint64_t best_g = 0;
                    for (int j = 0; j < nT; ++j) {
                        if (used[static_cast<std::size_t>(j)]) continue;
                        uint64_t g = gcd_u64(t0_val, ctx.missing_targets[static_cast<std::size_t>(j)]);
                        if (g > best_g) { best_g = g; pick = j; }
                    }
                    if (best_g < 4ULL) pick = -1;
                }
                if (pick < 0) pick = pick_weighted_target(used);
                if (pick >= 0) {
                    used[static_cast<std::size_t>(pick)] = 1;
                    seed_targets.push_back(ctx.missing_targets[static_cast<std::size_t>(pick)]);
                }
            }

            // Optionally strip 1 low-use helper adjacent to the cone (25% chance)
            std::vector<uint64_t> ban_helpers;
            if (rng.next_int(100) < 25) {
                ClosureDag dag;
                if (run_forward_closure(ctx, cur_V, ctx.unique_targets, dag, sc, false)) {
                    build_dag_children(dag);
                    std::vector<uint64_t> low_h;
                    for (int i = 0; i < static_cast<int>(dag.vals.size()); ++i) {
                        if (!dag.is_start[static_cast<std::size_t>(i)] &&
                            !dag.is_target[static_cast<std::size_t>(i)] &&
                            dag.consumer_count[static_cast<std::size_t>(i)] <= 2) {
                            low_h.push_back(dag.vals[static_cast<std::size_t>(i)]);
                        }
                    }
                    if (!low_h.empty()) {
                        ban_helpers.push_back(low_h[static_cast<std::size_t>(rng.next_int(static_cast<int>(low_h.size())))]);
                    }
                }
            }

            DestroyResult dr = destroy_cone(ctx, cur_V, seed_targets, ban_helpers,
                                            std::max(cfg.max_destroy + 1, 4), sc);
            if (!dr.ok || dr.destroyed_targets.empty()) continue;

            int slack = cfg.enable_lateral ? ((temp > 0.25 && rng.next_int(100) < 35) ? 1 : 0) : -1;
            int max_ops = dr.freed_ops + slack;
            if (max_ops < static_cast<int>(dr.destroyed_targets.size())) continue;

            StampedU64Map tabu_map;
            bool use_tabu = false;
            if (cfg.enable_lateral && !dr.removed_helpers.empty() && rng.next_int(100) < 40) {
                tabu_map.init(dr.removed_helpers.size() + 8);
                for (uint64_t hv : dr.removed_helpers) tabu_map.insert_or_assign(hv, 1ULL);
                use_tabu = true;
            }

            MultiRebuildResult mr = rebuild_multi_targets(
                ctx, dr.surviving_pool, dr.destroyed_targets, max_ops,
                use_tabu ? &tabu_map : nullptr, use_tabu, rng, pi_work,
                true, cfg.max_destroy >= 2, 22, true, cfg.enable_d2_mitm, cfg.enable_d2_local);

            if (!mr.ok && use_tabu) {
                // Retry without strict tabu if strict tabu found nothing
                mr = rebuild_multi_targets(
                    ctx, dr.surviving_pool, dr.destroyed_targets, max_ops,
                    &tabu_map, false, rng, pi_work, false, cfg.max_destroy >= 2, 22, true, cfg.enable_d2_mitm, cfg.enable_d2_local);
            }
            if (!mr.ok) continue;

            std::vector<uint64_t> cand_V = dr.surviving_pool;
            cand_V.insert(cand_V.end(), mr.added.begin(), mr.added.end());
            int before_len = cur_len;
            int acc = try_accept_candidate(std::move(cand_V), temp, true);
            if (acc > 0) {
                ++st.cone_accepts;
                if (acc == 2 || cur_len < before_len) ++st.cone_improves;
            }
        }
        // ====================================================================
        // MOVE 2: Value-Set Triwalk Lateral Basin Hopping (Tabu Helper Rewrite)
        // ====================================================================
        else if (move_type == 1) {
            ++st.lateral_tries;
            ClosureDag dag;
            if (!run_forward_closure(ctx, cur_V, ctx.unique_targets, dag, sc, false)) continue;
            build_dag_children(dag);

            std::vector<int> helpers;
            std::vector<double> weights;
            helpers.reserve(dag.vals.size());
            weights.reserve(dag.vals.size());

            for (int i = 0; i < static_cast<int>(dag.vals.size()); ++i) {
                if (dag.is_start[static_cast<std::size_t>(i)] ||
                    dag.is_target[static_cast<std::size_t>(i)]) continue;
                int cc = std::max(1, dag.consumer_count[static_cast<std::size_t>(i)]);
                double w = 1.0 / static_cast<double>(cc);
                // When near register wall, strongly prefer perturbing high-span/mid-depth helpers!
                if (cur_peak >= ctx.num_registers - 3 && cc >= 2) {
                    w += 0.6 * static_cast<double>(cc);
                }
                helpers.push_back(i);
                weights.push_back(w);
            }
            if (helpers.empty()) continue;

            DestroyResult dr;
            if (rng.next_int(100) < 72) {
                // Pick weighted helper h and strip h + its exclusive consumers
                double sum_w = 0.0;
                for (double w : weights) sum_w += w;
                double r = rng.next_double() * sum_w;
                int chosen = helpers.back();
                double acc_w = 0.0;
                for (std::size_t k = 0; k < helpers.size(); ++k) {
                    acc_w += weights[k];
                    if (acc_w >= r) { chosen = helpers[k]; break; }
                }
                uint64_t hv = dag.vals[static_cast<std::size_t>(chosen)];
                dr = destroy_cone(ctx, cur_V, {}, {hv}, std::max(cfg.max_destroy + 1, 4), sc);
            }
            if (!dr.ok || dr.destroyed_targets.empty()) {
                // Fallback: destroy 1 random target cone with tabu on its helpers
                int nT = static_cast<int>(ctx.missing_targets.size());
                uint64_t tv = ctx.missing_targets[static_cast<std::size_t>(rng.next_int(nT))];
                dr = destroy_cone(ctx, cur_V, {tv}, {}, std::max(cfg.max_destroy + 1, 4), sc);
            }
            if (!dr.ok || dr.destroyed_targets.empty()) continue;

            // Strictly forbid re-introducing removed helpers to force genuine basin hopping!
            StampedU64Map tabu_map;
            tabu_map.init(dr.removed_helpers.size() + 8);
            for (uint64_t hv : dr.removed_helpers) tabu_map.insert_or_assign(hv, 1ULL);

            int slack = (temp > 0.28 && rng.next_int(100) < 40) ? 1 : 0;
            int max_ops = dr.freed_ops + slack;

            MultiRebuildResult mr = rebuild_multi_targets(
                ctx, dr.surviving_pool, dr.destroyed_targets, max_ops,
                &tabu_map, true, rng, pi_work, true, cfg.max_destroy >= 2, 20, true, cfg.enable_d2_mitm, cfg.enable_d2_local);
            if (!mr.ok) continue;

            std::vector<uint64_t> cand_V = dr.surviving_pool;
            cand_V.insert(cand_V.end(), mr.added.begin(), mr.added.end());
            int before_len = cur_len;
            int acc = try_accept_candidate(std::move(cand_V), temp, true);
            if (acc > 0) {
                ++st.lateral_accepts;
                if (acc == 2 || cur_len < before_len) ++st.lateral_improves;
            }
        }
        // ====================================================================
        // MOVE 3: Joint Shared-Hub / Constant Swap
        // ====================================================================
        else if (move_type == 2) {
            ++st.hub_tries;
            ClosureDag dag;
            if (!run_forward_closure(ctx, cur_V, ctx.unique_targets, dag, sc, false)) continue;
            build_dag_children(dag);

            std::vector<uint64_t> shared_helpers;
            for (int i = 0; i < static_cast<int>(dag.vals.size()); ++i) {
                if (!dag.is_start[static_cast<std::size_t>(i)] &&
                    !dag.is_target[static_cast<std::size_t>(i)] &&
                    dag.consumer_count[static_cast<std::size_t>(i)] >= 2) {
                    shared_helpers.push_back(dag.vals[static_cast<std::size_t>(i)]);
                }
            }
            if (shared_helpers.empty()) continue;

            // Try up to 4 shared helpers to find one with a manageable consumer cone (<= 6 targets)
            DestroyResult dr;
            uint64_t old_hub = 0;
            for (int attempt = 0; attempt < 4; ++attempt) {
                uint64_t h = shared_helpers[static_cast<std::size_t>(rng.next_int(static_cast<int>(shared_helpers.size())))];
                DestroyResult cand_dr = destroy_cone(ctx, cur_V, {}, {h}, 6, sc);
                if (cand_dr.ok && !cand_dr.destroyed_targets.empty()) {
                    dr = std::move(cand_dr);
                    old_hub = h;
                    break;
                }
            }
            if (!dr.ok || dr.destroyed_targets.empty()) continue;

            pi_work.build(ctx, dr.surviving_pool, dr.destroyed_targets);

            // Generate candidate replacement hubs h' != old_hub
            std::vector<uint64_t> rep_hubs;
            rep_hubs.reserve(40);
            auto push_h = [&](uint64_t h) {
                if (h >= 2ULL && h <= ctx.value_limit && h != old_hub && !pi_work.in_K(h)) {
                    rep_hubs.push_back(h);
                }
            };

            // 1. Nearby integers & small shifts
            for (uint64_t d : {1ULL, 2ULL, 3ULL, 4ULL, 5ULL, 6ULL, 8ULL, 12ULL, 16ULL}) {
                if (old_hub > d) push_h(old_hub - d);
                if (old_hub <= ctx.value_limit - d) push_h(old_hub + d);
            }
            // 2. Scaled / halved / thirded variants
            if (old_hub <= ctx.value_limit / 2ULL) push_h(old_hub * 2ULL);
            if ((old_hub & 1ULL) == 0ULL) push_h(old_hub >> 1);
            if (old_hub <= ctx.value_limit / 3ULL) push_h(old_hub * 3ULL);
            if ((old_hub % 3ULL) == 0ULL) push_h(old_hub / 3ULL);
            // 3. Nearest 1-op S1(K) values around old_hub!
            uint64_t nbrs[6];
            int ns = pi_work.nearest_in_S1(old_hub, nbrs, 3);
            for (int i = 0; i < ns; ++i) push_h(nbrs[i]);
            // 4. Joint hubs (GCD / CF / B1 bridges) of the affected targets
            auto jhubs = discover_joint_hubs(pi_work, dr.destroyed_targets, 6);
            for (uint64_t jh : jhubs) push_h(jh);

            std::sort(rep_hubs.begin(), rep_hubs.end());
            rep_hubs.erase(std::unique(rep_hubs.begin(), rep_hubs.end()), rep_hubs.end());

            // Prioritize replacement hubs already in S1(K) first!
            std::stable_partition(rep_hubs.begin(), rep_hubs.end(), [&](uint64_t h) {
                return pi_work.in_S1(h);
            });

            int max_ops = dr.freed_ops + (cfg.enable_lateral ? 0 : -1);
            std::vector<uint64_t> best_cand_V;
            int best_cand_len = std::numeric_limits<int>::max();

            // Option 0: eliminate old_hub completely (rebuild affected targets over K directly)
            {
                StampedU64Map ban_old;
                ban_old.init(8);
                ban_old.insert_or_assign(old_hub, 1ULL);
                MultiRebuildResult mr0 = rebuild_multi_targets(
                    ctx, dr.surviving_pool, dr.destroyed_targets, max_ops,
                    &ban_old, true, rng, pi_work, false, false, 16);
                if (mr0.ok) {
                    std::vector<uint64_t> cv = dr.surviving_pool;
                    cv.insert(cv.end(), mr0.added.begin(), mr0.added.end());
                    if (fast_quench_value_set(ctx, cv, sc, 16)) {
                        int cl = non_start_count(ctx, cv);
                        if (cl < best_cand_len) {
                            best_cand_len = cl;
                            best_cand_V = std::move(cv);
                        }
                    }
                }
            }

            // Options 1..4: test top buildable replacement hubs h' using ZERO-COPY overlay!
            int tested = 0;
            StampedU64Map ban_old;
            ban_old.init(8);
            ban_old.insert_or_assign(old_hub, 1ULL);
            for (uint64_t h_new : rep_hubs) {
                if (tested >= 4) break;
                pi_work.clear_overlay();
                RebuildOptions hro;
                hro.max_cost = 2;
                hro.enable_layer3b = false;
                hro.enable_layer4 = false;
                hro.enable_beam = false;
                hro.max_returned = 1;
                auto hc = rebuild_single_target(pi_work, h_new, hro, nullptr, rng);
                if (hc.empty()) continue;

                ++tested;
                int rem_ops = max_ops - hc[0].cost();
                if (rem_ops < static_cast<int>(dr.destroyed_targets.size())) continue;

                // Rebuild affected targets sequentially over pi_work + overlay(hc[0].added)
                pi_work.add_overlay_values(hc[0].added);
                std::vector<uint64_t> added_all = hc[0].added;
                bool all_ok = true;
                std::vector<uint64_t> ord = dr.destroyed_targets;
                std::sort(ord.begin(), ord.end());
                for (std::size_t ti = 0; ti < ord.size(); ++ti) {
                    uint64_t dt = ord[ti];
                    if (pi_work.in_K(dt)) continue;
                    int rem_t = static_cast<int>(ord.size() - ti - 1);
                    int b_left = max_ops - static_cast<int>(added_all.size()) - rem_t;
                    if (b_left < 1) { all_ok = false; break; }
                    RebuildOptions tro;
                    tro.max_cost = std::min(b_left, 7);
                    tro.strict_tabu = true;
                    tro.enable_layer3b = (tro.max_cost >= 3);
                    tro.enable_layer4 = (tro.max_cost >= 4);
                    tro.enable_beam = (tro.max_cost >= 5 && ord.size() <= 2);
                    tro.beam_width = 10;
                    tro.max_returned = 1;
                    auto tc = rebuild_single_target(pi_work, dt, tro, &ban_old, rng);
                    if (tc.empty()) { all_ok = false; break; }
                    pi_work.add_overlay_values(tc[0].added);
                    added_all.insert(added_all.end(), tc[0].added.begin(), tc[0].added.end());
                }
                pi_work.clear_overlay();

                if (all_ok && static_cast<int>(added_all.size()) <= max_ops) {
                    std::vector<uint64_t> cv = dr.surviving_pool;
                    cv.insert(cv.end(), added_all.begin(), added_all.end());
                    if (fast_quench_value_set(ctx, cv, sc, 16)) {
                        int cl = non_start_count(ctx, cv);
                        if (cl < best_cand_len) {
                            best_cand_len = cl;
                            best_cand_V = std::move(cv);
                        }
                    }
                }
            }

            if (!best_cand_V.empty()) {
                int before_len = cur_len;
                int acc = try_accept_candidate(std::move(best_cand_V), temp, true);
                if (acc > 0) {
                    ++st.hub_accepts;
                    if (acc == 2 || cur_len < before_len) ++st.hub_improves;
                }
            }
        }
        // ====================================================================
        // MOVE 4: Direct Helper-Drop Cascade Repair
        // Sub-mode A: Internal Sub-Cone Shortcut (re-derive 20-45b intermediate c
        //             whose exclusive sub-cone has 2..6 private helpers -> exact DAG surgery!)
        // Sub-mode B: Low-Fanout Helper Drop + Consumer Repair via Deep MITM & Quotient-Nudge!
        // ====================================================================
        else if (move_type == 3) {
            ++st.hdrop_tries;
            ClosureDag dag;
            if (!run_forward_closure(ctx, cur_V, ctx.unique_targets, dag, sc, false)) continue;
            build_dag_children(dag);

            const int N = static_cast<int>(dag.vals.size());
            std::vector<int> low_helpers;
            low_helpers.reserve(static_cast<std::size_t>(N));
            for (int i = 0; i < N; ++i) {
                if (dag.is_start[static_cast<std::size_t>(i)] ||
                    dag.is_target[static_cast<std::size_t>(i)]) continue;
                int cc = dag.consumer_count[static_cast<std::size_t>(i)];
                if (cc >= 1 && cc <= 2) low_helpers.push_back(i);
            }
            if (low_helpers.empty()) continue;

            bool did_submode_a = false;
            if (rng.next_int(100) < 60) {
                // Sub-mode A: Internal Sub-Cone Shortcut!
                // Sample up to 6 low-fanout helpers to find an internal node `c` with 2 <= |E(c)| <= 6!
                int best_c = -1;
                std::vector<uint8_t> best_in_cone;
                std::vector<uint8_t> best_desc;
                int best_cone_sz = 0;

                std::vector<uint8_t> in_cone(static_cast<std::size_t>(N), 0);
                std::vector<uint8_t> is_desc(static_cast<std::size_t>(N), 0);
                std::vector<int> qbuf;
                qbuf.reserve(static_cast<std::size_t>(N));

                for (int attempt = 0; attempt < 8; ++attempt) {
                    int cid = low_helpers[static_cast<std::size_t>(rng.next_int(static_cast<int>(low_helpers.size())))];
                    // Compute exclusive ancestor sub-cone E(cid) in reverse topological order:
                    // A non-start, non-target node u is in E(cid) iff all of u's children are in E(cid).
                    std::fill(in_cone.begin(), in_cone.end(), 0);
                    in_cone[static_cast<std::size_t>(cid)] = 1;
                    int csize = 1;
                    for (int k = static_cast<int>(dag.topo_order.size()) - 1; k >= 0; --k) {
                        int u = dag.topo_order[static_cast<std::size_t>(k)];
                        if (u == cid || dag.is_start[static_cast<std::size_t>(u)] ||
                            dag.is_target[static_cast<std::size_t>(u)]) continue;
                        const auto& ch = dag.children[static_cast<std::size_t>(u)];
                        if (ch.empty()) continue;
                        bool all_in = true;
                        for (int ch_i : ch) {
                            if (!in_cone[static_cast<std::size_t>(ch_i)]) { all_in = false; break; }
                        }
                        if (all_in) {
                            in_cone[static_cast<std::size_t>(u)] = 1;
                            ++csize;
                        }
                    }
                    if (csize >= 2 && csize <= 7 && csize > best_cone_sz) {
                        // Also mark all descendants of cid (including cid) to forbid cyclic re-derivations!
                        std::fill(is_desc.begin(), is_desc.end(), 0);
                        qbuf.clear();
                        is_desc[static_cast<std::size_t>(cid)] = 1;
                        qbuf.push_back(cid);
                        for (std::size_t qi = 0; qi < qbuf.size(); ++qi) {
                            int u = qbuf[qi];
                            for (int ch_i : dag.children[static_cast<std::size_t>(u)]) {
                                if (!is_desc[static_cast<std::size_t>(ch_i)]) {
                                    is_desc[static_cast<std::size_t>(ch_i)] = 1;
                                    qbuf.push_back(ch_i);
                                }
                            }
                        }
                        best_c = cid;
                        best_cone_sz = csize;
                        best_in_cone = in_cone;
                        best_desc = is_desc;
                        if (csize >= 3 && csize <= 5) break;
                    }
                }

                if (best_c >= 0) {
                    did_submode_a = true;
                    const uint64_t c_val = dag.vals[static_cast<std::size_t>(best_c)];
                    // Acyclic rebuild pool K_sub = {dag.vals[i] : !in_cone[i] && !is_desc[i]}
                    std::vector<uint64_t> K_sub;
                    K_sub.reserve(static_cast<std::size_t>(N));
                    std::vector<uint64_t> cone_vals;
                    cone_vals.reserve(static_cast<std::size_t>(best_cone_sz));
                    for (int i = 0; i < N; ++i) {
                        if (best_in_cone[static_cast<std::size_t>(i)]) {
                            cone_vals.push_back(dag.vals[static_cast<std::size_t>(i)]);
                        } else if (!best_desc[static_cast<std::size_t>(i)]) {
                            K_sub.push_back(dag.vals[static_cast<std::size_t>(i)]);
                        }
                    }

                    // Rebuild internal intermediate `c_val` from K_sub using fast implicit Deep MITM + Quotient-Nudge!
                    pi_work.build(ctx, K_sub, {c_val});
                    if (cfg.enable_d2_local) pi_work.ensure_d2_local(nullptr, 16384);
                    else pi_work.clear_d2_local();
                    StampedU64Map tabu_map;
                    bool use_tabu = cfg.enable_lateral && (rng.next_int(100) < 45);
                    if (use_tabu) {
                        tabu_map.init(cone_vals.size() + 8);
                        for (uint64_t hv : cone_vals) {
                            if (hv != c_val) tabu_map.insert_or_assign(hv, 1ULL);
                        }
                    }

                    RebuildOptions ro;
                    ro.max_cost = cfg.enable_lateral ? best_cone_sz : (best_cone_sz - 1);
                    ro.strict_tabu = use_tabu;
                    ro.enable_layer3b = (ro.max_cost >= 3);
                    ro.full_layer3b = (ro.max_cost <= 3);
                    ro.enable_layer4 = (ro.max_cost >= 4);
                    ro.enable_d2_mitm = cfg.enable_d2_mitm && (ro.max_cost >= 4);
                    ro.enable_d2_local = cfg.enable_d2_local;
            ro.enable_mitm3 = cfg.enable_mitm3;
                    ro.enable_beam = (ro.max_cost >= 5);
                    ro.beam_width = 16;
                    ro.max_returned = 4;

                    auto cands = rebuild_single_target(pi_work, c_val, ro, use_tabu ? &tabu_map : nullptr, rng);
                    if (cands.empty() && use_tabu) {
                        ro.strict_tabu = false;
                        ro.max_cost = best_cone_sz - 1;
                        if (ro.max_cost >= 1) {
                            cands = rebuild_single_target(pi_work, c_val, ro, &tabu_map, rng);
                        }
                    }
                    if (!cands.empty()) {
                        // Splice new sub-cone into cur_V: cand_V = (cur_V \ E(c)) U cands[0].added!
                        std::vector<uint64_t> cand_V;
                        cand_V.reserve(static_cast<std::size_t>(N) + cands[0].added.size());
                        for (int i = 0; i < N; ++i) {
                            if (!best_in_cone[static_cast<std::size_t>(i)]) {
                                cand_V.push_back(dag.vals[static_cast<std::size_t>(i)]);
                            }
                        }
                        cand_V.insert(cand_V.end(), cands[0].added.begin(), cands[0].added.end());
                        int before_len = cur_len;
                        int acc = try_accept_candidate(std::move(cand_V), temp, true);
                        if (acc > 0) {
                            ++st.hdrop_accepts;
                            if (acc == 2 || cur_len < before_len) ++st.hdrop_improves;
                        }
                    }
                }
            }

            if (!did_submode_a) {
                // Sub-mode B: Direct low-fanout helper drop + consumer target repair via Deep MITM
                int chosen = low_helpers[static_cast<std::size_t>(rng.next_int(static_cast<int>(low_helpers.size())))];
                uint64_t hv = dag.vals[static_cast<std::size_t>(chosen)];
                DestroyResult dr = destroy_cone(ctx, cur_V, {}, {hv}, std::min(3, std::max(2, cfg.max_destroy)), sc);
                if (dr.ok && !dr.destroyed_targets.empty() && dr.freed_ops >= 2) {
                    StampedU64Map tabu_map;
                    tabu_map.init(dr.removed_helpers.size() + 8);
                    tabu_map.insert_or_assign(hv, 1ULL);
                    int max_ops = dr.freed_ops + (cfg.enable_lateral ? 0 : -1);
                    if (max_ops >= static_cast<int>(dr.destroyed_targets.size())) {
                        MultiRebuildResult mr = rebuild_multi_targets(
                            ctx, dr.surviving_pool, dr.destroyed_targets, max_ops,
                            &tabu_map, true, rng, pi_work, true, true, 18, true, cfg.enable_d2_mitm, cfg.enable_d2_local);
                        if (mr.ok) {
                            std::vector<uint64_t> cand_V = dr.surviving_pool;
                            cand_V.insert(cand_V.end(), mr.added.begin(), mr.added.end());
                            int before_len = cur_len;
                            int acc = try_accept_candidate(std::move(cand_V), temp, true);
                            if (acc > 0) {
                                ++st.hdrop_accepts;
                                if (acc == 2 || cur_len < before_len) ++st.hdrop_improves;
                            }
                        }
                    }
                }
            }
        }
        // ====================================================================
        // MOVE 5: Full-DAG Shifted Pollard-Rho Cone Collapse (Triwalk v3!)
        // Attacks target cones (70%) AND high-cost internal sub-cones (30%)
        // against full live DAG P U S1(P) U D2(P) (|P|<=360, |S1|<=140k).
        // ====================================================================
        else if (move_type == 4) {
            ++st.sfactor_tries;
            ClosureDag cur_dag;
            std::vector<uint64_t> core_vals;
            if (run_forward_closure(ctx, cur_V, ctx.unique_targets, cur_dag, sc, false)) {
                build_dag_children(cur_dag);
                core_vals = extract_core_values(cur_dag, 56);
            }

            const bool do_internal = (rng.next_int(100) < 30) && !cur_dag.vals.empty();
            bool tried_internal = false;

            if (do_internal) {
                const int N = static_cast<int>(cur_dag.vals.size());
                std::vector<int> low_helpers;
                low_helpers.reserve(static_cast<std::size_t>(N));
                for (int i = 0; i < N; ++i) {
                    if (cur_dag.is_start[static_cast<std::size_t>(i)] ||
                        cur_dag.is_target[static_cast<std::size_t>(i)]) continue;
                    const int cc = cur_dag.consumer_count[static_cast<std::size_t>(i)];
                    if (cc >= 1 && cc <= 2) low_helpers.push_back(i);
                }
                if (!low_helpers.empty()) {
                    int best_c = -1, best_csz = 0;
                    std::vector<uint8_t> best_ic, best_desc;
                    std::vector<uint8_t> ic(static_cast<std::size_t>(N), 0);
                    for (int att = 0; att < 10; ++att) {
                        int cid = low_helpers[static_cast<std::size_t>(
                            rng.next_int(static_cast<int>(low_helpers.size())))];
                        std::fill(ic.begin(), ic.end(), 0);
                        ic[static_cast<std::size_t>(cid)] = 1;
                        int csz = 1;
                        for (int k = static_cast<int>(cur_dag.topo_order.size()) - 1; k >= 0; --k) {
                            int u = cur_dag.topo_order[static_cast<std::size_t>(k)];
                            if (u == cid || cur_dag.is_start[static_cast<std::size_t>(u)] ||
                                cur_dag.is_target[static_cast<std::size_t>(u)]) continue;
                            const auto& ch = cur_dag.children[static_cast<std::size_t>(u)];
                            if (ch.empty()) continue;
                            bool all_in = true;
                            for (int ch_i : ch) if (!ic[static_cast<std::size_t>(ch_i)]) { all_in = false; break; }
                            if (all_in) { ic[static_cast<std::size_t>(u)] = 1; ++csz; }
                        }
                        if (csz >= 4 && csz <= 10 && csz > best_csz) {
                            std::vector<uint8_t> desc(static_cast<std::size_t>(N), 0);
                            std::vector<int> qbuf = {cid};
                            desc[static_cast<std::size_t>(cid)] = 1;
                            for (std::size_t qi = 0; qi < qbuf.size(); ++qi) {
                                for (int ch_i : cur_dag.children[static_cast<std::size_t>(qbuf[qi])]) {
                                    if (!desc[static_cast<std::size_t>(ch_i)]) {
                                        desc[static_cast<std::size_t>(ch_i)] = 1;
                                        qbuf.push_back(ch_i);
                                    }
                                }
                            }
                            best_c = cid;
                            best_csz = csz;
                            best_ic = ic;
                            best_desc = std::move(desc);
                            if (csz >= 5) break;
                        }
                    }
                    if (best_c >= 0) {
                        tried_internal = true;
                        const uint64_t c_val = cur_dag.vals[static_cast<std::size_t>(best_c)];
                        std::vector<uint64_t> K_sub;
                        K_sub.reserve(static_cast<std::size_t>(N));
                        for (int i = 0; i < N; ++i) {
                            if (!best_ic[static_cast<std::size_t>(i)] && !best_desc[static_cast<std::size_t>(i)]) {
                                K_sub.push_back(cur_dag.vals[static_cast<std::size_t>(i)]);
                            }
                        }
                        ff_work.build(ctx, K_sub, &core_vals, true);
                        ShiftedFactorOptions sfo;
                        sfo.max_shifts = 48;
                        sfo.max_div_lifts = 4;
                        sfo.max_div_shifts = 6;
                        sfo.max_s1_shifts = 4;
                        sfo.enable_three_factor = true;
                        sfo.enable_two_level = (best_csz >= 6);
                        sfo.rho_r_cap = (1ULL << 14);
                        sfo.max_returned = 5;
                        const int max_c = cfg.enable_lateral ? best_csz : (best_csz - 1);
                        auto cands = ff_work.solve_shifted_factor(c_val, max_c, sfo, rng, nullptr);
                        for (const auto& cc : cands) {
                            std::vector<uint64_t> cand_V;
                            cand_V.reserve(static_cast<std::size_t>(N) + cc.added.size());
                            for (int i = 0; i < N; ++i) {
                                if (!best_ic[static_cast<std::size_t>(i)]) {
                                    cand_V.push_back(cur_dag.vals[static_cast<std::size_t>(i)]);
                                }
                            }
                            cand_V.insert(cand_V.end(), cc.added.begin(), cc.added.end());
                            const int before_len = cur_len;
                            const int acc = try_accept_candidate(std::move(cand_V), temp, true);
                            if (acc > 0) {
                                ++st.sfactor_accepts;
                                if (acc == 2 || cur_len < before_len) ++st.sfactor_improves;
                                break;
                            }
                        }
                    }
                }
            }

            if (!tried_internal) {
                std::vector<uint8_t> used(ctx.missing_targets.size(), 0);
                const int tidx = pick_weighted_target(used);
                if (tidx >= 0) {
                    const uint64_t tv = ctx.missing_targets[static_cast<std::size_t>(tidx)];
                    DestroyResult dr = destroy_cone(ctx, cur_V, {tv}, {}, 1, sc);
                    if (dr.ok && dr.destroyed_targets.size() == 1 && dr.freed_ops >= 3) {
                        ff_work.build(ctx, dr.surviving_pool, &core_vals, true);
                        StampedU64Map tabu_map;
                        bool use_tabu = cfg.enable_lateral && !dr.removed_helpers.empty() && rng.next_int(100) < 35;
                        if (use_tabu) {
                            tabu_map.init(dr.removed_helpers.size() + 8);
                            for (uint64_t hv : dr.removed_helpers) tabu_map.insert_or_assign(hv, 1ULL);
                        }
                        ShiftedFactorOptions sfo;
                        sfo.max_shifts = (dr.freed_ops >= 7) ? 72 : 48;
                        sfo.max_div_lifts = 6;
                        sfo.max_div_shifts = 8;
                        sfo.max_s1_shifts = 4;
                        sfo.enable_three_factor = true;
                        sfo.enable_two_level = (dr.freed_ops >= 6);
                        sfo.strict_tabu = use_tabu;
                        sfo.rho_r_cap = (dr.freed_ops >= 8) ? (1ULL << 15) : (1ULL << 14);
                        sfo.max_returned = 6;

                        const int max_c = cfg.enable_lateral ? dr.freed_ops : (dr.freed_ops - 1);
                        auto cands = ff_work.solve_shifted_factor(
                            dr.destroyed_targets[0], max_c, sfo, rng, use_tabu ? &tabu_map : nullptr);
                        if (cands.empty() && use_tabu) {
                            sfo.strict_tabu = false;
                            cands = ff_work.solve_shifted_factor(
                                dr.destroyed_targets[0], dr.freed_ops - 1, sfo, rng, nullptr);
                        }
                        for (const auto& cc : cands) {
                            std::vector<uint64_t> cand_V = dr.surviving_pool;
                            cand_V.insert(cand_V.end(), cc.added.begin(), cc.added.end());
                            const int before_len = cur_len;
                            const int acc = try_accept_candidate(std::move(cand_V), temp, true);
                            if (acc > 0) {
                                ++st.sfactor_accepts;
                                if (acc == 2 || cur_len < before_len) ++st.sfactor_improves;
                                break;
                            }
                        }
                    }
                }
            }
        }
        // ====================================================================
        // MOVE 6: Register-Pressure Relief / Peak-Shedding (when peak_live >= 46)
        // 6A: Thorough peak compaction on current DAG (0 extra ops!)
        // 6B: Bottleneck cross-peak helper elimination (severs long live ranges!)
        // 6C: Direct 1-op rematerialization + immediate Move 5 cone collapse!
        // ====================================================================
        else if (move_type == 5) {
            ++st.peak_shed_tries;
            bool shed_done = false;

            // 6A: Check if cur_V ALREADY admits a strictly lower-peak schedule via Mode::Thorough!
            if (cur_zhash != last_peak_thorough_hash && cur_peak >= ctx.num_registers - 2) {
                last_peak_thorough_hash = cur_zhash;
                reg_sched::ScheduleOptions popts;
                popts.mode = reg_sched::Mode::Thorough;
                popts.target_registers = ctx.num_registers;
                popts.early_stop_at_target = false;
                popts.allow_cross_recipes = (cur_V.size() <= 280);
                popts.prune_dead_nodes = true;
                popts.minimize_peak_strictly = true;
                popts.max_recomputations = 0;
                popts.time_budget_ms = 55.0;
                popts.seed = rng.next_u64();
                popts.verify = true;
                reg_sched::ScheduleResult pres = reg_sched::schedule_value_set(ctx.spec, cur_V, popts);
                if (pres.feasible && pres.verified &&
                    (pres.num_instructions < cur_len ||
                     (pres.num_instructions == cur_len && pres.peak_registers < cur_peak))) {
                    const int old_len = cur_len;
                    const int old_peak = cur_peak;
                    cur_V = values_from_program(ctx, pres.program);
                    cur_prog = pres.program;
                    cur_len = pres.num_instructions;
                    cur_peak = pres.peak_registers;
                    cur_E = energy_of(cur_len, cur_peak);
                    cur_zhash = compute_zobrist(cur_V);
                    if (cur_len < ir.best_len || (cur_len == ir.best_len && cur_peak < ir.best_peak)) {
                        ir.best_V = cur_V;
                        ir.best_sched = pres;
                        ir.best_len = cur_len;
                        ir.best_peak = cur_peak;
                        record_lineage(ir.best_len, ir.best_peak, ir.best_V);
                    }
                    ++st.peak_shed_accepts;
                    if (cur_peak < old_peak) ++st.peak_shed_drops;
                    if (cur_len < old_len) ++st.peak_shed_improves;
                    shed_done = true;
                }
            }

            // 6B & 6C: Live-range bottleneck analysis on cur_prog
            const auto& active_prog = !cur_prog.empty() ? cur_prog : ir.best_sched.program;
            if (!shed_done && !active_prog.empty()) {
                BottleneckAnalysis ba = analyze_program_bottlenecks(ctx, active_prog);

                // 6B: Sever a bottleneck helper u spanning the peak window by rebuilding its consumer cone(s) without u!
                if (!ba.nodes.empty()) {
                    const int pick_lim = std::min<int>(6, static_cast<int>(ba.nodes.size()));
                    const int pick_idx = rng.next_int(pick_lim);
                    const uint64_t bn_val = ba.nodes[static_cast<std::size_t>(pick_idx)].val;
                    if (!ctx.is_start(bn_val) && !ctx.is_target(bn_val)) {
                        DestroyResult dr = destroy_cone(ctx, cur_V, {}, {bn_val}, 2, sc);
                        if (dr.ok && !dr.destroyed_targets.empty() && dr.freed_ops >= 2) {
                            StampedU64Map ban_u;
                            ban_u.init(8);
                            ban_u.insert_or_assign(bn_val, 1ULL);
                            // Allow +0 (neutral) or +1 op when peak == 48 to shed >= 2 regs!
                            const int allow_ops = dr.freed_ops + (cur_peak >= ctx.num_registers ? 1 : 0);
                            MultiRebuildResult mr = rebuild_multi_targets(
                                ctx, dr.surviving_pool, dr.destroyed_targets, allow_ops,
                                &ban_u, true, rng, pi_work, true, true, 16, true, cfg.enable_d2_mitm, cfg.enable_d2_local);

                            // If single target destroyed, also try Move 5 Shifted Pollard-Rho banning bn_val!
                            std::vector<uint64_t> best_add;
                            if (mr.ok) best_add = mr.added;
                            if (cfg.enable_shifted_factor && dr.destroyed_targets.size() == 1 && dr.freed_ops >= 3) {
                                ff_work.build(ctx, dr.surviving_pool, nullptr, true);
                                ShiftedFactorOptions sfo;
                                sfo.max_shifts = 40;
                                sfo.max_div_lifts = 4;
                                sfo.strict_tabu = true;
                                sfo.rho_r_cap = (1ULL << 14);
                                sfo.max_returned = 3;
                                auto scands = ff_work.solve_shifted_factor(
                                    dr.destroyed_targets[0], allow_ops, sfo, rng, &ban_u);
                                if (!scands.empty() &&
                                    (best_add.empty() || scands[0].added.size() < best_add.size())) {
                                    best_add = scands[0].added;
                                }
                            }

                            if (!best_add.empty()) {
                                std::vector<uint64_t> cand_V = dr.surviving_pool;
                                cand_V.insert(cand_V.end(), best_add.begin(), best_add.end());
                                if (fast_quench_value_set(ctx, cand_V, sc, 24)) {
                                    reg_sched::ScheduleOptions popts;
                                    popts.mode = reg_sched::Mode::Thorough;
                                    popts.target_registers = ctx.num_registers;
                                    popts.early_stop_at_target = false;
                                    popts.allow_cross_recipes = (cand_V.size() <= 260);
                                    popts.prune_dead_nodes = true;
                                    popts.minimize_peak_strictly = true;
                                    popts.max_recomputations = 0;
                                    popts.time_budget_ms = 55.0;
                                    popts.seed = rng.next_u64();
                                    popts.verify = true;
                                    reg_sched::ScheduleResult pres = reg_sched::schedule_value_set(ctx.spec, cand_V, popts);
                                    if (pres.feasible && pres.verified) {
                                        const int new_len = pres.num_instructions;
                                        const int new_peak = pres.peak_registers;
                                        if (new_len < cur_len ||
                                            (new_len == cur_len && new_peak < cur_peak)) {
                                            const int old_len = cur_len;
                                            const int old_peak = cur_peak;
                                            cur_V = values_from_program(ctx, pres.program);
                                            cur_prog = pres.program;
                                            cur_len = new_len;
                                            cur_peak = new_peak;
                                            cur_E = energy_of(cur_len, cur_peak);
                                            cur_zhash = compute_zobrist(cur_V);
                                            recent.push(cur_zhash);
                                            ++moves_since_cost_refresh;
                                            if (cur_len < ir.best_len ||
                                                (cur_len == ir.best_len && cur_peak < ir.best_peak)) {
                                                ir.best_V = cur_V;
                                                ir.best_sched = pres;
                                                ir.best_len = cur_len;
                                                ir.best_peak = cur_peak;
                                                moves_since_best = 0;
                                                record_lineage(ir.best_len, ir.best_peak, ir.best_V);
                                            }
                                            ++st.peak_shed_accepts;
                                            if (cur_peak < old_peak) ++st.peak_shed_drops;
                                            if (cur_len < old_len) ++st.peak_shed_improves;
                                            shed_done = true;
                                        } else if (new_len == cur_len + 1 && new_peak <= cur_peak - 2) {
                                            // +1 op shed >= 2 regs! Immediately probe top 4 targets for a >= 2-op collapse!
                                            std::vector<uint64_t> shed_V = values_from_program(ctx, pres.program);
                                            std::vector<int> tc_shed = compute_target_exclusive_costs(ctx, shed_V, sc);
                                            std::vector<std::size_t> tord(ctx.missing_targets.size());
                                            std::iota(tord.begin(), tord.end(), 0);
                                            std::sort(tord.begin(), tord.end(), [&](std::size_t a, std::size_t b) {
                                                return tc_shed[a] > tc_shed[b];
                                            });
                                            bool unlocked = false;
                                            for (std::size_t ti = 0; ti < std::min<std::size_t>(4, tord.size()) && !unlocked; ++ti) {
                                                const uint64_t tv = ctx.missing_targets[tord[ti]];
                                                DestroyResult dr2 = destroy_cone(ctx, shed_V, {tv}, {}, 1, sc);
                                                if (!dr2.ok || dr2.destroyed_targets.size() != 1 || dr2.freed_ops < 4) continue;
                                                ff_work.build(ctx, dr2.surviving_pool, nullptr, true);
                                                ShiftedFactorOptions sfo2;
                                                sfo2.max_shifts = 40;
                                                sfo2.max_div_lifts = 4;
                                                sfo2.rho_r_cap = (1ULL << 14);
                                                sfo2.max_returned = 3;
                                                auto sc2 = ff_work.solve_shifted_factor(
                                                    dr2.destroyed_targets[0], dr2.freed_ops - 2, sfo2, rng, nullptr);
                                                for (const auto& cc2 : sc2) {
                                                    std::vector<uint64_t> cV2 = dr2.surviving_pool;
                                                    cV2.insert(cV2.end(), cc2.added.begin(), cc2.added.end());
                                                    const int before_len = cur_len;
                                                    // Temporarily pass pres.program as splice incumbent via cur_prog swap
                                                    auto saved_prog = cur_prog;
                                                    cur_prog = pres.program;
                                                    const int acc2 = try_accept_candidate(std::move(cV2), 0.0, false);
                                                    if (acc2 > 0 && cur_len < before_len) {
                                                        ++st.peak_shed_accepts;
                                                        ++st.peak_shed_drops;
                                                        ++st.peak_shed_improves;
                                                        unlocked = true;
                                                        shed_done = true;
                                                        break;
                                                    }
                                                    cur_prog = std::move(saved_prog);
                                                }
                                            }
                                            // Even without immediate collapse, allow SA uphill accept when lateral enabled!
                                            if (!unlocked && cfg.enable_lateral && !recent.contains(compute_zobrist(shed_V))) {
                                                cur_V = std::move(shed_V);
                                                cur_prog = pres.program;
                                                cur_len = new_len;
                                                cur_peak = new_peak;
                                                cur_E = energy_of(cur_len, cur_peak);
                                                cur_zhash = compute_zobrist(cur_V);
                                                recent.push(cur_zhash);
                                                ++moves_since_cost_refresh;
                                                ++st.peak_shed_accepts;
                                                ++st.peak_shed_drops;
                                                shed_done = true;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }

                // 6C: Direct 1-op rematerialization of 1..2 bottleneck nodes in active_prog + Move 5 probe!
                if (!shed_done && cur_peak >= ctx.num_registers - 1 && !ba.nodes.empty()) {
                    reg_sched::ScheduleResult remat = try_rematerialize_peak_shed(ctx, active_prog, ba);
                    if (remat.feasible && remat.verified && remat.peak_registers < cur_peak) {
                        // Use lower-peak rematerialized program as splice template to unlock cone collapses!
                        std::vector<std::size_t> tord(ctx.missing_targets.size());
                        std::iota(tord.begin(), tord.end(), 0);
                        std::sort(tord.begin(), tord.end(), [&](std::size_t a, std::size_t b) {
                            return target_costs[a] > target_costs[b];
                        });
                        auto saved_prog = cur_prog;
                        cur_prog = remat.program;
                        bool unlocked = false;
                        for (std::size_t ti = 0; ti < std::min<std::size_t>(4, tord.size()) && !unlocked; ++ti) {
                            const uint64_t tv = ctx.missing_targets[tord[ti]];
                            DestroyResult dr2 = destroy_cone(ctx, cur_V, {tv}, {}, 1, sc);
                            if (!dr2.ok || dr2.destroyed_targets.size() != 1 || dr2.freed_ops < 4) continue;
                            ff_work.build(ctx, dr2.surviving_pool, nullptr, true);
                            ShiftedFactorOptions sfo2;
                            sfo2.max_shifts = 40;
                            sfo2.max_div_lifts = 4;
                            sfo2.rho_r_cap = (1ULL << 14);
                            sfo2.max_returned = 3;
                            auto sc2 = ff_work.solve_shifted_factor(
                                dr2.destroyed_targets[0], dr2.freed_ops - 1, sfo2, rng, nullptr);
                            for (const auto& cc2 : sc2) {
                                std::vector<uint64_t> cV2 = dr2.surviving_pool;
                                cV2.insert(cV2.end(), cc2.added.begin(), cc2.added.end());
                                const int before_len = cur_len;
                                const int acc2 = try_accept_candidate(std::move(cV2), 0.0, false);
                                if (acc2 > 0 && cur_len < before_len) {
                                    ++st.peak_shed_accepts;
                                    ++st.peak_shed_drops;
                                    ++st.peak_shed_improves;
                                    unlocked = true;
                                    break;
                                }
                            }
                        }
                        if (!unlocked && cfg.enable_exact_d2) {
                            if (global_exact_d2_sweep(true, 3, 4, 25.0)) unlocked = true;
                        }
                        if (!unlocked && cfg.enable_move18 && cfg.enable_v8_d2 && cfg.enable_exact_d2) {
                            if (global_move18_cf_d2_sweep(true, 2, 25.0)) unlocked = true;
                        }
                        if (!unlocked) cur_prog = std::move(saved_prog);
                    }
                }
            }
        }
        // ====================================================================
        // MOVE 7: 2-Target Joint Ruin-and-Recreate (R&R-2)
        // Smart pair selection + simultaneous 2-cone destroy + direct bridges
        // (T2-T1, q*T1+-r, affine shifted-GCD/CF latent hubs) + bidirectional
        // sequential synthesis WITH Move 5 Shifted Pollard-Rho & Deep MITM!
        // ====================================================================
        else if (move_type == 6) {
            ++st.rr2_tries;
            const int nT = static_cast<int>(ctx.missing_targets.size());
            if (nT < 2) continue;

            std::vector<uint8_t> used(static_cast<std::size_t>(nT), 0);
            const int idx1 = pick_weighted_target(used);
            if (idx1 < 0) continue;
            used[static_cast<std::size_t>(idx1)] = 1;
            const uint64_t tv1 = ctx.missing_targets[static_cast<std::size_t>(idx1)];

            int idx2 = -1;
            const int strat = rng.next_int(100);
            if (strat < 40) {
                // High combined private-cone cost (prefer C_i + C_j >= 8)
                int best_c2 = -1;
                for (int att = 0; att < 8; ++att) {
                    int cand = pick_weighted_target(used);
                    if (cand >= 0 && target_costs[static_cast<std::size_t>(cand)] > best_c2) {
                        best_c2 = target_costs[static_cast<std::size_t>(cand)];
                        idx2 = cand;
                    }
                }
            } else if (strat < 70) {
                // Closest in value / ratio proximity
                double best_d = 1e18;
                const double l1 = std::log2(static_cast<double>(tv1) + 1.0);
                for (int j = 0; j < nT; ++j) {
                    if (used[static_cast<std::size_t>(j)]) continue;
                    const uint64_t tvj = ctx.missing_targets[static_cast<std::size_t>(j)];
                    const double lj = std::log2(static_cast<double>(tvj) + 1.0);
                    double d = std::abs(l1 - lj) + 0.12 * rng.next_double();
                    // Bonus if ratio is near small integer 2..16
                    const uint64_t lo = std::min(tv1, tvj), hi = std::max(tv1, tvj);
                    if (lo > 0ULL && hi / lo <= 16ULL) {
                        const double rem_frac = static_cast<double>(hi % lo) / static_cast<double>(lo);
                        d = std::min(d, std::min(rem_frac, 1.0 - rem_frac) * 2.0 + 0.05 * rng.next_double());
                    }
                    if (d < best_d) { best_d = d; idx2 = j; }
                }
            } else {
                // Max direct GCD or small shifted GCD(T1 +- p, T2 +- p)
                uint64_t best_g = 0ULL;
                for (int j = 0; j < nT; ++j) {
                    if (used[static_cast<std::size_t>(j)]) continue;
                    const uint64_t tvj = ctx.missing_targets[static_cast<std::size_t>(j)];
                    uint64_t g = gcd_u64(tv1, tvj);
                    if (g > best_g) { best_g = g; idx2 = j; }
                }
                if (best_g < 8ULL) idx2 = pick_weighted_target(used);
            }
            if (idx2 < 0) continue;
            const uint64_t tv2 = ctx.missing_targets[static_cast<std::size_t>(idx2)];

            DestroyResult dr = destroy_cone(ctx, cur_V, {tv1, tv2}, {}, 2, sc);
            if (!dr.ok || dr.destroyed_targets.size() != 2 || dr.freed_ops < 4) continue;

            const uint64_t T1 = std::min(dr.destroyed_targets[0], dr.destroyed_targets[1]);
            const uint64_t T2 = std::max(dr.destroyed_targets[0], dr.destroyed_targets[1]);
            const uint64_t L = ctx.value_limit;

            ClosureDag cur_dag;
            std::vector<uint64_t> core_vals;
            if (run_forward_closure(ctx, cur_V, ctx.unique_targets, cur_dag, sc, false)) {
                build_dag_children(cur_dag);
                core_vals = extract_core_values(cur_dag, 56);
            }

            pi_work.build(ctx, dr.surviving_pool, {T1, T2});
            if (cfg.enable_d2_local) pi_work.ensure_d2_local(&core_vals, 16384);
            else pi_work.clear_d2_local();
            ff_work.build(ctx, dr.surviving_pool, &core_vals, true);

            const int max_total = dr.freed_ops + (cfg.enable_lateral && temp > 0.25 && rng.next_int(100) < 25 ? 1 : (cfg.enable_lateral ? 0 : -1));
            if (max_total < 2) continue;

            int best_joint_cost = max_total + 1;
            std::vector<uint64_t> best_joint_added;

            auto consider_joint = [&](const std::vector<uint64_t>& raw) {
                std::vector<uint64_t> clean;
                clean.reserve(raw.size());
                bool h1 = ff_work.P_set.contains(T1), h2 = ff_work.P_set.contains(T2);
                for (uint64_t v : raw) {
                    if (v == 0ULL || v > L) return;
                    if (ff_work.P_set.contains(v)) continue;
                    bool dup = false;
                    for (uint64_t e : clean) if (e == v) { dup = true; break; }
                    if (!dup) {
                        clean.push_back(v);
                        if (v == T1) h1 = true;
                        if (v == T2) h2 = true;
                    }
                }
                if (!h1 || !h2) return;
                const int c = static_cast<int>(clean.size());
                if (c < best_joint_cost) {
                    best_joint_cost = c;
                    best_joint_added = std::move(clean);
                }
            };

            // Unified single-target solver combining Deep MITM (pi_work) + Shifted Pollard-Rho (ff_work)
            auto solve_one = [&](uint64_t target_v, int budget, bool allow_sf) -> std::vector<std::vector<uint64_t>> {
                std::vector<std::vector<uint64_t>> res;
                if (budget <= 0 || ff_work.in_P(target_v)) return res;
                std::unordered_set<uint64_t> seen;

                auto push_sol = [&](const std::vector<uint64_t>& s) {
                    if (s.empty() || static_cast<int>(s.size()) > budget) return;
                    uint64_t h = compute_zobrist(s);
                    if (seen.insert(h).second) res.push_back(s);
                };

                RebuildOptions ro;
                ro.max_cost = std::min(budget, 9);
                ro.strict_tabu = false;
                ro.enable_layer3b = (ro.max_cost >= 3);
                ro.full_layer3b = (ro.max_cost == 3);
                ro.enable_layer4 = (ro.max_cost >= 4);
                ro.enable_d2_mitm = cfg.enable_d2_mitm && (ro.max_cost >= 4);
                ro.enable_d2_local = cfg.enable_d2_local;
            ro.enable_mitm3 = cfg.enable_mitm3;
                ro.enable_beam = (ro.max_cost >= 5 && pi_work.K_sorted.size() <= 190);
                ro.beam_width = 10;
                ro.max_returned = 3;
                auto rc = rebuild_single_target(pi_work, target_v, ro, nullptr, rng);
                for (const auto& c : rc) push_sol(c.added);

                if (allow_sf && cfg.enable_shifted_factor && budget >= 2) {
                    int sf_cap = budget;
                    if (!res.empty()) sf_cap = std::min(sf_cap, static_cast<int>(res[0].size()));
                    ShiftedFactorOptions sfo;
                    sfo.max_shifts = (sf_cap >= 6) ? 28 : 20;
                    sfo.max_div_lifts = 3;
                    sfo.max_div_shifts = 4;
                    sfo.max_s1_shifts = 2;
                    sfo.enable_three_factor = true;
                    sfo.enable_two_level = false;
                    sfo.rho_r_cap = (1ULL << 13);
                    sfo.max_returned = 3;
                    auto scands = ff_work.solve_shifted_factor(target_v, sf_cap, sfo, rng, nullptr);
                    for (const auto& c : scands) push_sol(c.added);
                }

                std::sort(res.begin(), res.end(), [](const auto& a, const auto& b) {
                    return a.size() < b.size();
                });
                if (res.size() > 2) res.resize(2);
                return res;
            };

            // Helper: cheap derivation of a bridge value `v` (cost 0..3) from base P
            auto cheap_val = [&](uint64_t v, int max_c, std::vector<uint64_t>& out_add) -> bool {
                out_add.clear();
                if (v == 0ULL || v > L || max_c < 0) return false;
                if (ff_work.in_P(v)) return true;
                if (max_c >= 1 && ff_work.in_S1(v)) {
                    out_add.push_back(v);
                    return true;
                }
                if (max_c >= 2) {
                    uint64_t u = 0ULL;
                    if (ff_work.in_D2_cache(v, u) || ff_work.check_cost2_full(v, nullptr, false, u)) {
                        out_add.push_back(u);
                        out_add.push_back(v);
                        return true;
                    }
                }
                if (max_c >= 3 && cfg.enable_shifted_factor) {
                    ShiftedFactorOptions sfo;
                    sfo.max_shifts = 18;
                    sfo.max_div_lifts = 2;
                    sfo.max_div_shifts = 4;
                    sfo.max_s1_shifts = 2;
                    sfo.enable_two_level = false;
                    sfo.rho_r_cap = (1ULL << 13);
                    sfo.max_returned = 1;
                    auto scands = ff_work.solve_shifted_factor(v, max_c, sfo, rng, nullptr);
                    if (!scands.empty()) {
                        out_add = scands[0].added;
                        return true;
                    }
                }
                return false;
            };

            // --- Path 7A-1: Direct Additive Bridge d = T2 - T1 ---
            if (T2 > T1) {
                std::vector<uint64_t> d_add;
                if (cheap_val(T2 - T1, std::min(3, best_joint_cost - 2), d_add)) {
                    const int b_rem = best_joint_cost - static_cast<int>(d_add.size()) - 2;
                    if (b_rem >= 1) {
                        auto s1 = solve_one(T1, b_rem, true);
                        if (!s1.empty()) {
                            std::vector<uint64_t> comb = s1[0];
                            comb.insert(comb.end(), d_add.begin(), d_add.end());
                            comb.push_back(T2);
                            consider_joint(comb);
                        }
                        const int b_rem2 = best_joint_cost - static_cast<int>(d_add.size()) - 2;
                        if (b_rem2 >= 1) {
                            auto s2 = solve_one(T2, b_rem2, true);
                            if (!s2.empty()) {
                                std::vector<uint64_t> comb = s2[0];
                                comb.insert(comb.end(), d_add.begin(), d_add.end());
                                comb.push_back(T1);
                                consider_joint(comb);
                            }
                        }
                    }
                }
            }

            // --- Path 7A-2: Direct Multiplicative / Divmod Bridge T2 = q * T1 +- r ---
            if (T1 >= 2ULL && T2 > T1) {
                const uint64_t q0 = T2 / T1;
                const uint64_t qs[2] = {q0, q0 + 1ULL};
                for (int qi = 0; qi < 2; ++qi) {
                    const uint64_t q = qs[qi];
                    if (q < 2ULL) continue;
                    const u128 p128 = static_cast<u128>(q) * static_cast<u128>(T1);
                    if (p128 > static_cast<u128>(L)) continue;
                    const uint64_t prod = static_cast<uint64_t>(p128);
                    const uint64_t rem = (T2 >= prod) ? (T2 - prod) : (prod - T2);

                    std::vector<uint64_t> q_add, r_add;
                    if (!cheap_val(q, 1, q_add)) continue;
                    if (rem > 0ULL && !cheap_val(rem, 2, r_add)) continue;
                    const int bridge_ops = static_cast<int>(q_add.size()) + static_cast<int>(r_add.size()) +
                                           (rem > 0ULL ? 2 : 1);
                    const int b_rem = best_joint_cost - bridge_ops - 1;
                    if (b_rem >= 1) {
                        auto s1 = solve_one(T1, b_rem, true);
                        if (!s1.empty()) {
                            std::vector<uint64_t> comb = s1[0];
                            comb.insert(comb.end(), q_add.begin(), q_add.end());
                            if (rem > 0ULL) {
                                comb.push_back(prod);
                                comb.insert(comb.end(), r_add.begin(), r_add.end());
                            }
                            comb.push_back(T2);
                            consider_joint(comb);
                        }
                    }
                }
            }

            // --- Path 7A-3: Shared Latent Hub H (GCD, Shifted-GCD, Continued-Fraction Convergents) ---
            {
                std::vector<uint64_t> hubs;
                StampedU64Set h_seen;
                h_seen.init(32);
                auto add_hub = [&](uint64_t h) {
                    if (h < 4ULL || h >= T1 || h > L || ff_work.in_P(h)) return;
                    if (h_seen.insert(h)) hubs.push_back(h);
                };

                // Direct GCD
                const uint64_t g0 = gcd_u64(T1, T2);
                if (g0 >= 4ULL) add_hub(g0);

                // Affine Shifted-GCD: gcd(T1 +- p1, T2 +- p2) over smallest 6 P values!
                const std::size_t nps = std::min<std::size_t>(6, ff_work.P_small.size());
                uint64_t best_sg = 7ULL;
                uint64_t best_sg_h = 0ULL;
                for (std::size_t i = 0; i < nps; ++i) {
                    const uint64_t p1 = ff_work.P_small[i];
                    const uint64_t a_cands[2] = {T1 > p1 ? T1 - p1 : 0ULL, T1 <= L - p1 ? T1 + p1 : 0ULL};
                    for (std::size_t j = 0; j < nps; ++j) {
                        const uint64_t p2 = ff_work.P_small[j];
                        const uint64_t b_cands[2] = {T2 > p2 ? T2 - p2 : 0ULL, T2 <= L - p2 ? T2 + p2 : 0ULL};
                        for (int ka = 0; ka < 2; ++ka) {
                            if (a_cands[ka] < 8ULL) continue;
                            for (int kb = 0; kb < 2; ++kb) {
                                if (b_cands[kb] < 8ULL) continue;
                                const uint64_t g = gcd_u64(a_cands[ka], b_cands[kb]);
                                if (g > best_sg && g < T1) {
                                    best_sg = g;
                                    best_sg_h = g;
                                }
                            }
                        }
                    }
                }
                if (best_sg_h >= 8ULL) add_hub(best_sg_h);

                // Continued-fraction convergents p/q ~= T2 / T1 -> H ~= T1 / q
                {
                    uint64_t num = T2, den = T1;
                    uint64_t q_prev = 0ULL, q_cur = 1ULL;
                    for (int step = 0; step < 6 && den > 0ULL; ++step) {
                        const uint64_t a = num / den;
                        const uint64_t rem = num % den;
                        const uint64_t q_next = a * q_cur + q_prev;
                        if (q_next >= 2ULL && q_next <= 64ULL) {
                            add_hub(T1 / q_next);
                            if (T1 / q_next + 1ULL < T1) add_hub(T1 / q_next + 1ULL);
                        }
                        if (q_next > 64ULL) break;
                        q_prev = q_cur;
                        q_cur = q_next;
                        num = den;
                        den = rem;
                    }
                }

                int hubs_tested = 0;
                for (uint64_t H : hubs) {
                    if (hubs_tested >= 3 || best_joint_cost <= 3) break;
                    const int h_bud = std::min(4, best_joint_cost - 3);
                    if (h_bud < 1) break;
                    auto hs = solve_one(H, h_bud, true);
                    if (hs.empty()) continue;
                    ++hubs_tested;

                    pi_work.clear_overlay();
                    ff_work.clear_overlay();
                    pi_work.add_overlay_values(hs[0]);
                    ff_work.add_overlay_values(hs[0]);

                    const int rem1 = best_joint_cost - static_cast<int>(hs[0].size()) - 2;
                    if (rem1 >= 1) {
                        auto s1 = solve_one(T1, rem1, false);
                        if (!s1.empty()) {
                            pi_work.add_overlay_values(s1[0]);
                            ff_work.add_overlay_values(s1[0]);
                            const int rem2 = best_joint_cost - static_cast<int>(hs[0].size()) -
                                             static_cast<int>(s1[0].size()) - 1;
                            if (rem2 >= 1) {
                                auto s2 = solve_one(T2, rem2, false);
                                if (!s2.empty()) {
                                    std::vector<uint64_t> comb = hs[0];
                                    comb.insert(comb.end(), s1[0].begin(), s1[0].end());
                                    comb.insert(comb.end(), s2[0].begin(), s2[0].end());
                                    consider_joint(comb);
                                }
                            }
                        }
                    }
                    pi_work.clear_overlay();
                    ff_work.clear_overlay();
                }
            }

            // --- Path 7B: Bidirectional Sequential Synthesis (T1->T2 AND T2->T1) WITH Move 5 Pollard-Rho! ---
            const std::array<std::pair<uint64_t, uint64_t>, 2> orders = {{{T1, T2}, {T2, T1}}};
            for (const auto& [first_T, second_T] : orders) {
                if (best_joint_cost <= 2) break;
                const int b1 = best_joint_cost - 2;
                if (b1 < 1) break;
                auto first_sols = solve_one(first_T, b1, true);
                for (const auto& s1 : first_sols) {
                    const int rem2 = best_joint_cost - static_cast<int>(s1.size()) - 1;
                    if (rem2 < 1) continue;
                    pi_work.clear_overlay();
                    ff_work.clear_overlay();
                    pi_work.add_overlay_values(s1);
                    ff_work.add_overlay_values(s1);

                    auto second_sols = solve_one(second_T, rem2, true);
                    pi_work.clear_overlay();
                    ff_work.clear_overlay();

                    if (!second_sols.empty()) {
                        std::vector<uint64_t> comb = s1;
                        comb.insert(comb.end(), second_sols[0].begin(), second_sols[0].end());
                        consider_joint(comb);
                    }
                }
            }

            if (!best_joint_added.empty() && best_joint_cost <= max_total) {
                std::vector<uint64_t> cand_V = dr.surviving_pool;
                cand_V.insert(cand_V.end(), best_joint_added.begin(), best_joint_added.end());
                const int before_len = cur_len;
                const int acc = try_accept_candidate(std::move(cand_V), temp, true);
                if (acc > 0) {
                    ++st.rr2_accepts;
                    if (acc == 2 || cur_len < before_len) ++st.rr2_improves;
                }
            }
        }
        // ====================================================================
        // MOVE 8: Cross-Cone Private Intermediate Merging ("Birthday Braider")
        // ====================================================================
        else if (move_type == 7) {
            if (cur_zhash != last_cm_hash) {
                global_cross_merge_sweep(false, false, 4);
            } else if (cur_zhash != last_cm_deep_hash) {
                global_cross_merge_sweep(true, cfg.enable_ils && cfg.enable_lateral, 3);
            }
        }
        // ====================================================================
        // MOVE 9: Multi-Target (K = 3..4) Joint Ruin-and-Recreate (R&R-K)
        // Destroys 3..4 related targets simultaneously (freeing 15..35 ops and
        // 6..12 peak regs) and rebuilds across 3 dynamic cone orderings with
        // zero-copy overlay (Deep MITM + Move 5 Pollard-Rho + Move 8 braiding)!
        // ====================================================================
        else if (move_type == 8) {
            ++st.rrk_tries;
            const int nT = static_cast<int>(ctx.missing_targets.size());
            if (nT < 3) continue;

            const int K = (nT >= 4 && (cur_peak >= ctx.num_registers - 1 || rng.next_int(100) < 35)) ? 4 : 3;
            std::vector<uint8_t> used(static_cast<std::size_t>(nT), 0);
            std::vector<uint64_t> seed_targets;
            seed_targets.reserve(static_cast<std::size_t>(K));

            const auto& active_prog = !cur_prog.empty() ? cur_prog : ir.best_sched.program;
            const int strat = rng.next_int(100);
            if (strat < (cur_peak >= ctx.num_registers - 2 ? 40 : 12) && !active_prog.empty()) {
                // Strategy A: Shared peak-live window overlap (frees 6..12 peak registers at once!)
                BottleneckAnalysis ba = analyze_program_bottlenecks(ctx, active_prog);
                const int peak_mid = (ba.peak_lo + ba.peak_hi) / 2;
                std::unordered_map<uint64_t, int> def_pos;
                std::vector<uint64_t> regs(static_cast<std::size_t>(ctx.num_registers), 0ULL);
                for (std::size_t i = 0; i < ctx.spec.starting_values.size() && i < regs.size(); ++i) {
                    regs[i] = ctx.spec.starting_values[i];
                }
                for (int step = 0; step < static_cast<int>(active_prog.size()); ++step) {
                    const auto& ins = active_prog[static_cast<std::size_t>(step)];
                    const uint64_t va = regs[static_cast<std::size_t>(ins.i)];
                    const uint64_t vb = regs[static_cast<std::size_t>(ins.j)];
                    uint64_t val = 0ULL;
                    if (!reg_sched::eval_op(ins.op, va, vb, ctx.value_limit, val)) break;
                    regs[static_cast<std::size_t>(ins.d)] = val;
                    if (ctx.is_target(val) && !def_pos.count(val)) def_pos[val] = step;
                }
                std::vector<std::pair<double, int>> scored;
                scored.reserve(static_cast<std::size_t>(nT));
                for (int i = 0; i < nT; ++i) {
                    const uint64_t tv = ctx.missing_targets[static_cast<std::size_t>(i)];
                    const int dp = def_pos.count(tv) ? def_pos[tv] : peak_mid;
                    const double sc_pk = static_cast<double>(target_costs[static_cast<std::size_t>(i)]) * 2.6 -
                                         0.14 * static_cast<double>(std::abs(dp - peak_mid)) +
                                         2.0 * rng.next_double();
                    scored.push_back({sc_pk, i});
                }
                std::sort(scored.begin(), scored.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
                for (int k = 0; k < K && k < static_cast<int>(scored.size()); ++k) {
                    const int ti = scored[static_cast<std::size_t>(k)].second;
                    used[static_cast<std::size_t>(ti)] = 1;
                    seed_targets.push_back(ctx.missing_targets[static_cast<std::size_t>(ti)]);
                }
            } else if (strat < 72) {
                // Strategy B: Closest log-value / ratio cluster around a high-cost seed
                const int s0 = pick_weighted_target(used);
                if (s0 >= 0) {
                    used[static_cast<std::size_t>(s0)] = 1;
                    const uint64_t t0v = ctx.missing_targets[static_cast<std::size_t>(s0)];
                    seed_targets.push_back(t0v);
                    const double l0 = std::log2(static_cast<double>(t0v) + 1.0);
                    for (int k = 1; k < K; ++k) {
                        int best_j = -1;
                        double best_d = 1e18;
                        for (int j = 0; j < nT; ++j) {
                            if (used[static_cast<std::size_t>(j)]) continue;
                            const uint64_t tvj = ctx.missing_targets[static_cast<std::size_t>(j)];
                            const double lj = std::log2(static_cast<double>(tvj) + 1.0);
                            double d = std::abs(l0 - lj) + 0.18 * rng.next_double();
                            const uint64_t lo = std::min(t0v, tvj), hi = std::max(t0v, tvj);
                            if (lo > 0ULL && hi / lo <= 16ULL) {
                                const double rf = static_cast<double>(hi % lo) / static_cast<double>(lo);
                                d = std::min(d, std::min(rf, 1.0 - rf) * 2.2 + 0.06 * rng.next_double());
                            }
                            if (d < best_d) { best_d = d; best_j = j; }
                        }
                        if (best_j < 0) break;
                        used[static_cast<std::size_t>(best_j)] = 1;
                        seed_targets.push_back(ctx.missing_targets[static_cast<std::size_t>(best_j)]);
                    }
                }
            } else {
                // Strategy C: Highest combined private-cone cost cluster (prefer sum >= 18 ops)
                for (int k = 0; k < K; ++k) {
                    int best_j = -1, best_c = -1;
                    for (int att = 0; att < 6; ++att) {
                        const int cand = pick_weighted_target(used);
                        if (cand >= 0 && target_costs[static_cast<std::size_t>(cand)] > best_c) {
                            best_c = target_costs[static_cast<std::size_t>(cand)];
                            best_j = cand;
                        }
                    }
                    if (best_j < 0) break;
                    used[static_cast<std::size_t>(best_j)] = 1;
                    seed_targets.push_back(ctx.missing_targets[static_cast<std::size_t>(best_j)]);
                }
            }
            if (seed_targets.size() < 3) continue;

            DestroyResult dr = destroy_cone(ctx, cur_V, seed_targets, {}, K + 1, sc);
            if (!dr.ok || dr.destroyed_targets.size() < 3 ||
                dr.freed_ops < static_cast<int>(dr.destroyed_targets.size()) + 2) {
                continue;
            }

            ClosureDag cur_dag;
            std::vector<uint64_t> core_vals;
            if (run_forward_closure(ctx, cur_V, ctx.unique_targets, cur_dag, sc, false)) {
                build_dag_children(cur_dag);
                core_vals = extract_core_values(cur_dag, 56);
            }

            pi_work.build(ctx, dr.surviving_pool, dr.destroyed_targets);
            if (cfg.enable_d2_local) pi_work.ensure_d2_local(&core_vals, 16384);
            else pi_work.clear_d2_local();
            ff_work.build(ctx, dr.surviving_pool, &core_vals, true);

            const int slack = (cfg.enable_lateral && temp > 0.25 && rng.next_int(100) < 20)
                                  ? 1
                                  : (cfg.enable_lateral ? 0 : -1);
            const int max_total = dr.freed_ops + slack;
            if (max_total < static_cast<int>(dr.destroyed_targets.size())) continue;

            // Build up to 3 distinct candidate target orderings:
            //   0: Smallest-first (ascending value)
            //   1: Largest-first (descending value)
            //   2: Highest-shared-factor / highest-pair-affinity first
            std::vector<std::vector<uint64_t>> orderings;
            orderings.reserve(3);
            {
                std::vector<uint64_t> asc = dr.destroyed_targets;
                std::sort(asc.begin(), asc.end());
                orderings.push_back(asc);

                std::vector<uint64_t> desc = asc;
                std::reverse(desc.begin(), desc.end());
                if (desc != asc) orderings.push_back(desc);

                std::vector<uint64_t> aff = asc;
                const std::size_t m = aff.size();
                std::vector<std::pair<double, uint64_t>> aff_sc(m);
                for (std::size_t i = 0; i < m; ++i) {
                    double best_a = 0.0;
                    const double li = std::log2(static_cast<double>(aff[i]) + 1.0);
                    for (std::size_t j = 0; j < m; ++j) {
                        if (i == j) continue;
                        const uint64_t g = gcd_u64(aff[i], aff[j]);
                        double s_g = (g >= 4ULL) ? std::log2(static_cast<double>(g)) * 2.0 : 0.0;
                        const double lj = std::log2(static_cast<double>(aff[j]) + 1.0);
                        double s_l = 6.0 / (1.0 + std::abs(li - lj));
                        best_a += s_g + s_l;
                    }
                    aff_sc[i] = {best_a, aff[i]};
                }
                std::sort(aff_sc.begin(), aff_sc.end(), [](const auto& a, const auto& b) {
                    if (a.first != b.first) return a.first > b.first;
                    return a.second < b.second;
                });
                for (std::size_t i = 0; i < m; ++i) aff[i] = aff_sc[i].second;
                if (aff != orderings[0] && (orderings.size() < 2 || aff != orderings[1])) {
                    orderings.push_back(std::move(aff));
                }
            }

            // Optional helper: inline 1-2 op bridge from already-synthesized overlay intermediates
            const uint64_t L = ctx.value_limit;
            auto try_inline_overlay_bridge = [&](uint64_t tv, const std::vector<uint64_t>& ov_vals,
                                                 std::vector<uint64_t>& out_add) -> bool {
                out_add.clear();
                for (uint64_t u : ov_vals) {
                    if (u == 0ULL || u == tv) continue;
                    const uint64_t d = (tv > u) ? (tv - u) : (u - tv);
                    if (ff_work.in_P(d)) {
                        out_add = {tv};
                        return true;
                    }
                    if (u <= L - tv && ff_work.in_P(u + tv)) {
                        out_add = {tv};
                        return true;
                    }
                    if (u >= 2ULL && tv > u && (tv % u) == 0ULL && ff_work.in_P(tv / u)) {
                        out_add = {tv};
                        return true;
                    }
                    if (tv >= 2ULL && u > tv && (u % tv) == 0ULL && ff_work.in_P(u / tv)) {
                        out_add = {tv};
                        return true;
                    }
                }
                for (uint64_t u : ov_vals) {
                    if (u == 0ULL || u == tv) continue;
                    const uint64_t d = (tv > u) ? (tv - u) : (u - tv);
                    if (ff_work.in_S1(d)) {
                        out_add = {d, tv};
                        return true;
                    }
                    if (u <= L - tv && ff_work.in_S1(u + tv)) {
                        out_add = {u + tv, tv};
                        return true;
                    }
                    if (u >= 2ULL && tv > u) {
                        const uint64_t q0 = tv / u;
                        const uint64_t q_pair[2] = {q0, q0 + uint64_t{1}};
                        for (int qi = 0; qi < 2; ++qi) {
                            const uint64_t q = q_pair[qi];
                            if (q < 2ULL) continue;
                            if (q != 2ULL && !ff_work.in_P(q)) continue;
                            const u128 p128 = static_cast<u128>(q) * static_cast<u128>(u);
                            if (p128 > static_cast<u128>(L)) continue;
                            const uint64_t prod = static_cast<uint64_t>(p128);
                            const uint64_t rem = (tv >= prod) ? (tv - prod) : (prod - tv);
                            if (rem == 0ULL) {
                                out_add = {tv};
                                return true;
                            }
                            if (ff_work.in_P(rem)) {
                                out_add = {prod, tv};
                                return true;
                            }
                        }
                    }
                }
                return false;
            };

            int best_rrk_cost = max_total + 1;
            std::vector<uint64_t> best_rrk_added;

            // Build tabu map on destroyed private helpers so ordering 1+ can force the lead target
            // onto a genuinely new intermediate chain that the other K-1 targets can then share!
            StampedU64Map rrk_tabu;
            const bool has_rrk_tabu = !dr.removed_helpers.empty();
            if (has_rrk_tabu) {
                rrk_tabu.init(dr.removed_helpers.size() + 16);
                for (uint64_t hv : dr.removed_helpers) rrk_tabu.insert_or_assign(hv, 1ULL);
            }

            auto eval_rrk_ordering = [&](const std::vector<uint64_t>& ord,
                                         const std::vector<uint64_t>& preseed_hub,
                                         bool tabu_lead) {
                pi_work.clear_overlay();
                ff_work.clear_overlay();
                std::vector<uint64_t> added_all;
                if (!preseed_hub.empty()) {
                    pi_work.add_overlay_values(preseed_hub);
                    ff_work.add_overlay_values(preseed_hub);
                    added_all.insert(added_all.end(), preseed_hub.begin(), preseed_hub.end());
                }

                bool ok = true;
                for (std::size_t ti = 0; ti < ord.size(); ++ti) {
                    const uint64_t tv = ord[ti];
                    if (ff_work.in_P(tv)) continue;
                    const int rem_t = static_cast<int>(ord.size() - ti - 1);
                    const int bud = best_rrk_cost - 1 - static_cast<int>(added_all.size()) - rem_t;
                    if (bud < 1) { ok = false; break; }

                    const bool use_t = tabu_lead && has_rrk_tabu && (ti == 0);
                    const StampedU64Map* tptr = use_t ? &rrk_tabu : nullptr;

                    std::vector<uint64_t> best_s;
                    // Fast 1-2 op inline bridge from earlier rebuilt cones
                    std::vector<uint64_t> br;
                    if (!added_all.empty() && try_inline_overlay_bridge(tv, added_all, br) &&
                        static_cast<int>(br.size()) <= bud) {
                        best_s = std::move(br);
                    }

                    // Deep MITM (pi_work with zero-copy overlay!)
                    const int mitm_bud = best_s.empty()
                                             ? std::min(bud, 9)
                                             : std::min(bud, static_cast<int>(best_s.size()) - 1);
                    if (mitm_bud >= 1) {
                        RebuildOptions ro;
                        ro.max_cost = mitm_bud;
                        ro.strict_tabu = use_t;
                        ro.enable_layer3b = (ro.max_cost >= 3);
                        ro.full_layer3b = (ro.max_cost == 3);
                        ro.enable_layer4 = (ro.max_cost >= 4);
                        ro.enable_d2_mitm = cfg.enable_d2_mitm && (ro.max_cost >= 4 && cur_V.size() < 230);
                        ro.enable_d2_local = cfg.enable_d2_local;
            ro.enable_mitm3 = cfg.enable_mitm3;
                        ro.enable_beam = false;
                        ro.beam_width = 8;
                        ro.max_returned = 2;
                        auto rc = rebuild_single_target(pi_work, tv, ro, tptr, rng);
                        if (!rc.empty() && (best_s.empty() || rc[0].added.size() < best_s.size())) {
                            best_s = rc[0].added;
                        }
                    }

                    // Move 5 Shifted Pollard-Rho (ff_work with zero-copy overlay!)
                    if (cfg.enable_shifted_factor) {
                        const int sf_bud = best_s.empty()
                                               ? std::min(bud, 9)
                                               : std::min(bud, static_cast<int>(best_s.size()) - 1);
                        if (sf_bud >= 2) {
                            ShiftedFactorOptions sfo;
                            sfo.max_shifts = (sf_bud >= 6) ? 16 : 12;
                            sfo.max_div_lifts = 2;
                            sfo.max_div_shifts = 4;
                            sfo.max_s1_shifts = 2;
                            sfo.strict_tabu = use_t;
                            sfo.enable_three_factor = true;
                            sfo.enable_two_level = false;
                            sfo.rho_r_cap = (1ULL << 13);
                            sfo.max_returned = 1;
                            auto scands = ff_work.solve_shifted_factor(tv, sf_bud, sfo, rng, tptr);
                            if (!scands.empty() && (best_s.empty() || scands[0].added.size() < best_s.size())) {
                                best_s = scands[0].added;
                            }
                        }
                    }

                    if (best_s.empty()) { ok = false; break; }
                    pi_work.add_overlay_values(best_s);
                    ff_work.add_overlay_values(best_s);
                    added_all.insert(added_all.end(), best_s.begin(), best_s.end());
                }
                pi_work.clear_overlay();
                ff_work.clear_overlay();

                if (ok) {
                    // Deduplicate against surviving pool
                    std::vector<uint64_t> clean;
                    clean.reserve(added_all.size());
                    for (uint64_t v : added_all) {
                        if (v == 0ULL || v > L) return;
                        if (ff_work.P_set.contains(v)) continue;
                        if (std::find(clean.begin(), clean.end(), v) == clean.end()) {
                            clean.push_back(v);
                        }
                    }
                    const int c = static_cast<int>(clean.size());
                    if (c < best_rrk_cost) {
                        best_rrk_cost = c;
                        best_rrk_added = std::move(clean);
                    }
                }
            };

            const std::vector<uint64_t> empty_hub;
            const std::size_t max_ords = (cur_V.size() >= 200) ? 2ULL : orderings.size();
            for (std::size_t oi = 0; oi < std::min(max_ords, orderings.size()); ++oi) {
                if (best_rrk_cost <= static_cast<int>(dr.destroyed_targets.size())) break;
                eval_rrk_ordering(orderings[oi], empty_hub, (oi == 1 && cfg.enable_lateral));
            }

            // Optional shared latent hub pre-seed (best joint hub across the K ruined targets)
            if (best_rrk_cost > static_cast<int>(dr.destroyed_targets.size()) + 1) {
                auto jhubs = discover_joint_hubs(pi_work, dr.destroyed_targets, 3);
                for (uint64_t H : jhubs) {
                    if (H < 4ULL || H > L || ff_work.in_P(H)) continue;
                    std::vector<uint64_t> h_add;
                    if (ff_work.in_S1(H)) {
                        h_add = {H};
                    } else {
                        uint64_t u_p = 0ULL;
                        if (ff_work.in_D2_cache(H, u_p)) h_add = {u_p, H};
                    }
                    if (!h_add.empty() && !orderings.empty()) {
                        eval_rrk_ordering(orderings.back(), h_add, false);
                        break;
                    }
                }
            }

            if (!best_rrk_added.empty() && best_rrk_cost <= max_total) {
                std::vector<uint64_t> cand_V = dr.surviving_pool;
                cand_V.insert(cand_V.end(), best_rrk_added.begin(), best_rrk_added.end());

                // Quick Move 8 CrossMerge micro-pass on the newly rebuilt K-cone candidate!
                if (cfg.enable_cross_merge && best_rrk_cost <= dr.freed_ops + 1 &&
                    fast_quench_value_set(ctx, cand_V, sc, 16)) {
                    ClosureDag micro_dag;
                    if (run_forward_closure(ctx, cand_V, ctx.unique_targets, micro_dag, sc, false)) {
                        build_dag_children(micro_dag);
                        CrossMergeOptions cmo_m;
                        cmo_m.allow_neutral = false;
                        cmo_m.enable_birthday_4node = false;
                        cmo_m.enable_dual_parent = true;
                        cmo_m.enable_deep_probe = false;
                        cmo_m.enable_d2_local = cfg.enable_d2_local;
                        cmo_m.max_returned = 2;
                        auto mc = find_cross_merge_candidates(ctx, micro_dag, cm_sc, cmo_m, nullptr, nullptr);
                        if (!mc.empty() && mc[0].net_saving >= 1) {
                            cand_V = std::move(mc[0].cand_V);
                        }
                    }
                }

                const int before_len = cur_len;
                const int acc = try_accept_candidate(std::move(cand_V), temp, true);
                if (acc > 0) {
                    ++st.rrk_accepts;
                    if (acc == 2 || cur_len < before_len) ++st.rrk_improves;
                }
            }
        }
        // ====================================================================
        // MOVE 10 (Triwalk v5): Brand-New Shared-Hub / Common-Factor Insertion
        // ====================================================================
        else if (move_type == 9) {
            if (cur_zhash != last_hi_hash) {
                global_hub_insert_sweep(false, 6, 2);
            } else if (cfg.enable_lateral && cfg.enable_ils) {
                global_hub_insert_sweep(true, 4, 1);
            }
        }
        // ====================================================================
        // MOVE 13 (Triwalk v5): Deep K=4..6 Connected Shared-Backbone R&R
        // Targets connected shared-ancestor backbone clusters (4..6 targets/nodes)
        // on shared & multiplicative puzzles, proposes brand-new backbone hubs
        // (banning old backbone), and rebuilds jointly with D2_local + Pollard-Rho!
        // ====================================================================
        else if (move_type == 10) {
            ++st.backbone_rrk_tries;
            const int nT = static_cast<int>(ctx.missing_targets.size());
            if (nT < 4) continue;

            ClosureDag bdag;
            if (!run_forward_closure(ctx, cur_V, ctx.unique_targets, bdag, sc, false)) continue;
            build_dag_children(bdag);

            const int N = static_cast<int>(bdag.vals.size());
            const int n_words = (nT + 63) >> 6;

            std::unordered_map<uint64_t, int> tgt_to_idx;
            tgt_to_idx.reserve(static_cast<std::size_t>(nT) * 2 + 8);
            for (int i = 0; i < nT; ++i) {
                tgt_to_idx[ctx.missing_targets[static_cast<std::size_t>(i)]] = i;
            }

            // Compute exact downstream missing-target bitmask for every node via reverse topo pass
            std::vector<uint64_t> down_mask(static_cast<std::size_t>(N) * static_cast<std::size_t>(n_words), 0ULL);
            auto mask_ptr = [&](int u) -> uint64_t* {
                return &down_mask[static_cast<std::size_t>(u) * static_cast<std::size_t>(n_words)];
            };
            auto mask_count = [&](int u) -> int {
                const uint64_t* mp = mask_ptr(u);
                int cnt = 0;
                for (int w = 0; w < n_words; ++w) cnt += std::popcount(mp[w]);
                return cnt;
            };

            for (int k = static_cast<int>(bdag.topo_order.size()) - 1; k >= 0; --k) {
                const int u = bdag.topo_order[static_cast<std::size_t>(k)];
                uint64_t* mu = mask_ptr(u);
                if (bdag.is_target[static_cast<std::size_t>(u)]) {
                    auto it = tgt_to_idx.find(bdag.vals[static_cast<std::size_t>(u)]);
                    if (it != tgt_to_idx.end()) {
                        const int ti = it->second;
                        mu[ti >> 6] |= (1ULL << static_cast<unsigned>(ti & 63));
                    }
                }
                for (int ch : bdag.children[static_cast<std::size_t>(u)]) {
                    const uint64_t* mc = mask_ptr(ch);
                    for (int w = 0; w < n_words; ++w) mu[w] |= mc[w];
                }
            }

            // Collect internal shared-backbone candidates (fanout >= 2, value >= 8, covering 2..6 targets)
            struct BackboneCand {
                int node = -1;
                int t_cnt = 0;
                double score = 0.0;
            };
            std::vector<BackboneCand> bcands;
            bcands.reserve(64);
            for (int u = 0; u < N; ++u) {
                if (bdag.is_start[static_cast<std::size_t>(u)] || bdag.is_target[static_cast<std::size_t>(u)]) continue;
                if (bdag.consumer_count[static_cast<std::size_t>(u)] < 2) continue;
                if (bdag.vals[static_cast<std::size_t>(u)] < 8ULL) continue;
                const int tc = mask_count(u);
                if (tc >= 2 && tc <= 6) {
                    double sc_b = static_cast<double>(tc) * 4.5 +
                                  static_cast<double>(bdag.consumer_count[static_cast<std::size_t>(u)]) * 1.6 +
                                  static_cast<double>(bdag.depth[static_cast<std::size_t>(u)]) * 0.6 +
                                  2.5 * rng.next_double();
                    if (tc >= 4) sc_b += 6.0;  // strongly prefer 4..6 target backbone clusters
                    bcands.push_back(BackboneCand{u, tc, sc_b});
                }
            }

            std::vector<uint64_t> seed_targets;
            std::vector<uint64_t> ban_backbone;
            const int target_K = (nT >= 6 && rng.next_int(100) < 40) ? 6 : ((nT >= 5 && rng.next_int(100) < 55) ? 5 : 4);

            if (!bcands.empty() && rng.next_int(100) < 72) {
                std::sort(bcands.begin(), bcands.end(), [](const BackboneCand& a, const BackboneCand& b) {
                    return a.score > b.score;
                });
                const int pick_top = std::min<int>(static_cast<int>(bcands.size()), 6);
                const int root_u = bcands[static_cast<std::size_t>(rng.next_int(pick_top))].node;

                // Grow a connected shared-backbone cluster around root_u (up to 6 internal nodes, union targets <= 6)
                std::vector<uint64_t> union_mask(static_cast<std::size_t>(n_words), 0ULL);
                const uint64_t* rmp = mask_ptr(root_u);
                for (int w = 0; w < n_words; ++w) union_mask[static_cast<std::size_t>(w)] = rmp[w];

                std::vector<int> cluster_nodes = {root_u};
                std::vector<uint8_t> in_cluster(static_cast<std::size_t>(N), 0);
                in_cluster[static_cast<std::size_t>(root_u)] = 1;

                auto union_popcount = [&](int cand_u) -> int {
                    const uint64_t* mp = mask_ptr(cand_u);
                    int cnt = 0;
                    for (int w = 0; w < n_words; ++w) cnt += std::popcount(union_mask[static_cast<std::size_t>(w)] | mp[w]);
                    return cnt;
                };

                for (std::size_t qi = 0; qi < cluster_nodes.size() && cluster_nodes.size() < 6; ++qi) {
                    const int cur_u = cluster_nodes[qi];
                    auto try_expand = [&](int nb) {
                        if (nb < 0 || nb >= N || in_cluster[static_cast<std::size_t>(nb)]) return;
                        if (bdag.is_start[static_cast<std::size_t>(nb)] || bdag.is_target[static_cast<std::size_t>(nb)]) return;
                        if (bdag.vals[static_cast<std::size_t>(nb)] < 8ULL) return;
                        if (cluster_nodes.size() >= 6) return;
                        const int upc = union_popcount(nb);
                        if (upc <= 6) {
                            in_cluster[static_cast<std::size_t>(nb)] = 1;
                            cluster_nodes.push_back(nb);
                            const uint64_t* mp = mask_ptr(nb);
                            for (int w = 0; w < n_words; ++w) union_mask[static_cast<std::size_t>(w)] |= mp[w];
                        }
                    };
                    try_expand(bdag.pred_a[static_cast<std::size_t>(cur_u)]);
                    try_expand(bdag.pred_b[static_cast<std::size_t>(cur_u)]);
                    for (int ch : bdag.children[static_cast<std::size_t>(cur_u)]) try_expand(ch);
                }

                // If cluster covers fewer than 4 targets, merge with a second high-overlap backbone candidate
                int cur_tc = 0;
                for (int w = 0; w < n_words; ++w) cur_tc += std::popcount(union_mask[static_cast<std::size_t>(w)]);
                if (cur_tc < 4) {
                    for (const auto& bc : bcands) {
                        if (in_cluster[static_cast<std::size_t>(bc.node)]) continue;
                        const int upc = union_popcount(bc.node);
                        if (upc > cur_tc && upc <= 6) {
                            in_cluster[static_cast<std::size_t>(bc.node)] = 1;
                            cluster_nodes.push_back(bc.node);
                            const uint64_t* mp = mask_ptr(bc.node);
                            for (int w = 0; w < n_words; ++w) union_mask[static_cast<std::size_t>(w)] |= mp[w];
                            cur_tc = upc;
                            if (cur_tc >= target_K || cluster_nodes.size() >= 6) break;
                        }
                    }
                }

                for (int cu : cluster_nodes) ban_backbone.push_back(bdag.vals[static_cast<std::size_t>(cu)]);
                for (int ti = 0; ti < nT; ++ti) {
                    if ((union_mask[static_cast<std::size_t>(ti >> 6)] >> static_cast<unsigned>(ti & 63)) & 1ULL) {
                        seed_targets.push_back(ctx.missing_targets[static_cast<std::size_t>(ti)]);
                    }
                }
            }

            // Fallback / Strategy 13B: Shared-ancestor affinity cluster of K=4..6 targets
            if (seed_targets.size() < 4) {
                seed_targets.clear();
                ban_backbone.clear();
                std::vector<uint8_t> used(static_cast<std::size_t>(nT), 0);
                const int s0 = pick_weighted_target(used);
                if (s0 < 0) continue;
                used[static_cast<std::size_t>(s0)] = 1;
                seed_targets.push_back(ctx.missing_targets[static_cast<std::size_t>(s0)]);

                // Score every other target by number of shared internal ancestors with currently chosen cluster
                for (int k = 1; k < target_K; ++k) {
                    int best_j = -1;
                    double best_aff = -1.0;
                    for (int j = 0; j < nT; ++j) {
                        if (used[static_cast<std::size_t>(j)]) continue;
                        int shared_anc = 0;
                        const int wj = j >> 6;
                        const uint64_t bj = 1ULL << static_cast<unsigned>(j & 63);
                        for (int u = 0; u < N; ++u) {
                            if (bdag.is_start[static_cast<std::size_t>(u)] || bdag.is_target[static_cast<std::size_t>(u)]) continue;
                            if (bdag.consumer_count[static_cast<std::size_t>(u)] < 2) continue;
                            const uint64_t* mu = mask_ptr(u);
                            if ((mu[wj] & bj) == 0ULL) continue;
                            // Check if u also feeds any already-selected target
                            bool hits_sel = false;
                            for (int si = 0; si < nT; ++si) {
                                if (used[static_cast<std::size_t>(si)] &&
                                    ((mu[si >> 6] >> static_cast<unsigned>(si & 63)) & 1ULL)) {
                                    hits_sel = true;
                                    break;
                                }
                            }
                            if (hits_sel) ++shared_anc;
                        }
                        const double aff = static_cast<double>(shared_anc) * 3.0 +
                                           static_cast<double>(target_costs[static_cast<std::size_t>(j)]) * 0.8 +
                                           rng.next_double();
                        if (aff > best_aff) {
                            best_aff = aff;
                            best_j = j;
                        }
                    }
                    if (best_j < 0) break;
                    used[static_cast<std::size_t>(best_j)] = 1;
                    seed_targets.push_back(ctx.missing_targets[static_cast<std::size_t>(best_j)]);
                }
            }
            if (seed_targets.size() < 4) continue;

            DestroyResult dr = destroy_cone(ctx, cur_V, seed_targets, ban_backbone, 6, sc);
            if (!dr.ok || dr.destroyed_targets.size() < 4 ||
                dr.freed_ops < static_cast<int>(dr.destroyed_targets.size()) + 3) {
                continue;
            }

            std::vector<uint64_t> core_vals = extract_core_values(bdag, 56);
            pi_work.build(ctx, dr.surviving_pool, dr.destroyed_targets);
            if (cfg.enable_d2_local) pi_work.ensure_d2_local(&core_vals, 16384);
            else pi_work.clear_d2_local();
            ff_work.build(ctx, dr.surviving_pool, &core_vals, true);

            const int slack = (cfg.enable_lateral && temp > 0.25 && rng.next_int(100) < 15)
                                  ? 1
                                  : (cfg.enable_lateral ? 0 : -1);
            const int max_total = dr.freed_ops + slack;
            if (max_total < static_cast<int>(dr.destroyed_targets.size())) continue;

            // Build tabu on removed backbone helpers so new backbone actually restructures!
            StampedU64Map bb_tabu;
            const bool has_bb_tabu = !dr.removed_helpers.empty();
            if (has_bb_tabu) {
                bb_tabu.init(dr.removed_helpers.size() + 16);
                for (uint64_t hv : dr.removed_helpers) bb_tabu.insert_or_assign(hv, 1ULL);
            }

            // Build 2 fast orderings: ascending & highest-GCD/scale-affinity
            std::vector<uint64_t> ord_asc = dr.destroyed_targets;
            std::sort(ord_asc.begin(), ord_asc.end());
            std::vector<uint64_t> ord_aff = ord_asc;
            {
                const std::size_t m = ord_aff.size();
                std::vector<std::pair<double, uint64_t>> asc_sc(m);
                for (std::size_t i = 0; i < m; ++i) {
                    double s = 0.0;
                    const double li = std::log2(static_cast<double>(ord_aff[i]) + 1.0);
                    for (std::size_t j = 0; j < m; ++j) {
                        if (i == j) continue;
                        const uint64_t g = gcd_u64(ord_aff[i], ord_aff[j]);
                        if (g >= 4ULL) s += std::log2(static_cast<double>(g)) * 2.2;
                        const double lj = std::log2(static_cast<double>(ord_aff[j]) + 1.0);
                        s += 5.0 / (1.0 + std::abs(li - lj));
                    }
                    asc_sc[i] = {s, ord_aff[i]};
                }
                std::sort(asc_sc.begin(), asc_sc.end(), [](const auto& a, const auto& b) {
                    if (a.first != b.first) return a.first > b.first;
                    return a.second < b.second;
                });
                for (std::size_t i = 0; i < m; ++i) ord_aff[i] = asc_sc[i].second;
            }

            const uint64_t L = ctx.value_limit;
            int best_bb_cost = max_total + 1;
            std::vector<uint64_t> best_bb_added;

            auto eval_bb_order = [&](const std::vector<uint64_t>& ord,
                                     uint64_t seeded_H,
                                     const std::vector<uint64_t>& preseed_hub,
                                     bool tabu_lead) {
                pi_work.clear_overlay();
                ff_work.clear_overlay();
                std::vector<uint64_t> added_all;
                if (!preseed_hub.empty()) {
                    pi_work.add_overlay_values(preseed_hub);
                    ff_work.add_overlay_values(preseed_hub);
                    added_all.insert(added_all.end(), preseed_hub.begin(), preseed_hub.end());
                }

                bool ok = true;
                for (std::size_t ti = 0; ti < ord.size(); ++ti) {
                    const uint64_t tv = ord[ti];
                    if (ff_work.in_P(tv)) continue;
                    const int rem_t = static_cast<int>(ord.size() - ti - 1);
                    const int bud = best_bb_cost - 1 - static_cast<int>(added_all.size()) - rem_t;
                    if (bud < 1) { ok = false; break; }

                    const bool use_t = tabu_lead && has_bb_tabu && (ti < 2);
                    const StampedU64Map* tptr = use_t ? &bb_tabu : nullptr;

                    std::vector<uint64_t> best_s;
                    if (seeded_H >= 4ULL) {
                        std::vector<uint64_t> hdir;
                        if (hub_detail::try_direct_from_hub(pi_work, seeded_H, tv, std::min(bud, 5), hdir)) {
                            best_s = std::move(hdir);
                        }
                    }

                    const int mitm_bud = best_s.empty()
                                             ? std::min(bud, 8)
                                             : std::min(bud, static_cast<int>(best_s.size()) - 1);
                    if (mitm_bud >= 1) {
                        RebuildOptions ro;
                        ro.max_cost = mitm_bud;
                        ro.strict_tabu = use_t;
                        ro.enable_layer3b = (ro.max_cost >= 3);
                        ro.full_layer3b = (ro.max_cost == 3);
                        ro.enable_layer4 = (ro.max_cost >= 4);
                        ro.enable_d2_mitm = cfg.enable_d2_mitm && (ro.max_cost >= 4 && cur_V.size() < 220);
                        ro.enable_d2_local = cfg.enable_d2_local;
            ro.enable_mitm3 = cfg.enable_mitm3;
                        ro.enable_beam = false;
                        ro.max_returned = 1;
                        auto rc = rebuild_single_target(pi_work, tv, ro, tptr, rng);
                        if (!rc.empty() && (best_s.empty() || rc[0].added.size() < best_s.size())) {
                            best_s = std::move(rc[0].added);
                        }
                    }

                    if (cfg.enable_shifted_factor) {
                        const int sf_bud = best_s.empty()
                                               ? std::min(bud, 8)
                                               : std::min(bud, static_cast<int>(best_s.size()) - 1);
                        if (sf_bud >= 2) {
                            ShiftedFactorOptions sfo;
                            sfo.max_shifts = 12;
                            sfo.max_div_lifts = 2;
                            sfo.max_div_shifts = 4;
                            sfo.max_s1_shifts = 2;
                            sfo.strict_tabu = use_t;
                            sfo.enable_three_factor = true;
                            sfo.enable_two_level = false;
                            sfo.rho_r_cap = (1ULL << 12);
                            sfo.max_returned = 1;
                            auto scands = ff_work.solve_shifted_factor(tv, sf_bud, sfo, rng, tptr);
                            if (!scands.empty() && (best_s.empty() || scands[0].added.size() < best_s.size())) {
                                best_s = std::move(scands[0].added);
                            }
                        }
                    }

                    if (best_s.empty()) { ok = false; break; }
                    pi_work.add_overlay_values(best_s);
                    ff_work.add_overlay_values(best_s);
                    added_all.insert(added_all.end(), best_s.begin(), best_s.end());
                }
                pi_work.clear_overlay();
                ff_work.clear_overlay();

                if (ok) {
                    std::vector<uint64_t> clean;
                    clean.reserve(added_all.size());
                    for (uint64_t v : added_all) {
                        if (v == 0ULL || v > L) return;
                        if (ff_work.P_set.contains(v)) continue;
                        if (std::find(clean.begin(), clean.end(), v) == clean.end()) clean.push_back(v);
                    }
                    const int c = static_cast<int>(clean.size());
                    if (c < best_bb_cost) {
                        best_bb_cost = c;
                        best_bb_added = std::move(clean);
                    }
                }
            };

            // Step A: Brand-new backbone hub proposal (explicitly banning old removed backbone!)
            if (cfg.enable_hub_insert) {
                std::vector<int> dummy_costs(dr.destroyed_targets.size(), 4);
                auto hprops = harvest_brand_new_hubs(
                    ctx, pi_work, dr.destroyed_targets, dummy_costs, nullptr,
                    static_cast<int>(dr.destroyed_targets.size()), 3,
                    has_bb_tabu ? &bb_tabu : nullptr);
                int hubs_run = 0;
                for (const auto& hp : hprops) {
                    if (hubs_run >= 2) break;
                    const uint64_t H = hp.hub;
                    if (H < 4ULL || H > L || ff_work.in_P(H)) continue;
                    std::vector<uint64_t> h_add;
                    if (pi_work.in_S1(H)) {
                        h_add = {H};
                    } else {
                        uint64_t u2 = 0ULL;
                        if (pi_work.in_D2_local(H, u2)) h_add = {u2, H};
                        else if (check_cost2_fast(pi_work, H, nullptr, false, u2)) h_add = {u2, H};
                        else {
                            RebuildOptions hro;
                            hro.max_cost = 3;
                            hro.strict_tabu = false;
                            hro.enable_layer3b = true;
                            hro.full_layer3b = true;
                            hro.enable_layer4 = false;
                            hro.enable_d2_mitm = false;
                            hro.enable_d2_local = cfg.enable_d2_local;
                            hro.enable_mitm3 = cfg.enable_mitm3;
                            hro.enable_beam = false;
                            hro.max_returned = 1;
                            auto hc = rebuild_single_target(pi_work, H, hro, nullptr, rng);
                            if (!hc.empty()) h_add = std::move(hc[0].added);
                        }
                    }
                    if (!h_add.empty()) {
                        ++hubs_run;
                        eval_bb_order(ord_aff, H, h_add, false);
                    }
                }
            }

            // Step B: Direct multi-order joint rebuild (tabu-lead + ascending)
            const std::vector<uint64_t> empty_h;
            eval_bb_order(ord_aff, 0ULL, empty_h, cfg.enable_lateral);
            if (ord_asc != ord_aff && best_bb_cost > static_cast<int>(dr.destroyed_targets.size()) + 1) {
                eval_bb_order(ord_asc, 0ULL, empty_h, false);
            }

            if (!best_bb_added.empty() && best_bb_cost <= max_total) {
                std::vector<uint64_t> cand_V = dr.surviving_pool;
                cand_V.insert(cand_V.end(), best_bb_added.begin(), best_bb_added.end());

                if (cfg.enable_cross_merge && best_bb_cost <= dr.freed_ops + 1 &&
                    fast_quench_value_set(ctx, cand_V, sc, 16)) {
                    ClosureDag micro_dag;
                    if (run_forward_closure(ctx, cand_V, ctx.unique_targets, micro_dag, sc, false)) {
                        build_dag_children(micro_dag);
                        CrossMergeOptions cmo_m;
                        cmo_m.allow_neutral = false;
                        cmo_m.enable_birthday_4node = false;
                        cmo_m.enable_dual_parent = true;
                        cmo_m.enable_deep_probe = false;
                        cmo_m.enable_d2_local = cfg.enable_d2_local;
                        cmo_m.max_returned = 2;
                        auto mc = find_cross_merge_candidates(ctx, micro_dag, cm_sc, cmo_m, nullptr, nullptr);
                        if (!mc.empty() && mc[0].net_saving >= 1) {
                            cand_V = std::move(mc[0].cand_V);
                        }
                    }
                }

                const int before_len = cur_len;
                const int acc = try_accept_candidate(std::move(cand_V), temp, true);
                if (acc > 0) {
                    ++st.backbone_rrk_accepts;
                    if (acc == 2 || cur_len < before_len) ++st.backbone_rrk_improves;
                }
            }
        }
        // ====================================================================
        // MOVE 14 (Triwalk v6): Mid-Tree Off1 x Off1 Exact-Div + Bilinear MITM
        // ====================================================================
        else if (move_type == 11) {
            ++st.mitm3_tries;
            ClosureDag mdag;
            if (!run_forward_closure(ctx, cur_V, ctx.unique_targets, mdag, sc, false)) continue;
            build_dag_children(mdag);
            auto mvs = find_mitm3_midtree_moves(ctx, mdag, mitm3_work, rng, cfg.enable_lateral, 6, 3);
            for (const auto& mv : mvs) {
                const int before_len = cur_len;
                const int acc = try_accept_candidate(mv.cand_V, temp, cfg.enable_lateral);
                if (acc > 0) {
                    ++st.mitm3_accepts;
                    if (acc == 2 || cur_len < before_len) ++st.mitm3_improves;
                    break;
                }
            }
        }
        // ====================================================================
        // MOVE 15 (Triwalk v6): Internal-Node Algebraic & 2D/3D LLL Shared Hub
        // ====================================================================
        else if (move_type == 12) {
            ++st.illl_tries;
            ClosureDag idag;
            if (!run_forward_closure(ctx, cur_V, ctx.unique_targets, idag, sc, false)) continue;
            build_dag_children(idag);
            auto mvs = find_internal_lll_hub_moves(ctx, idag, mitm3_work, rng, cfg.enable_lateral, 2, 3);
            for (const auto& mv : mvs) {
                const int before_len = cur_len;
                const int acc = try_accept_candidate(mv.cand_V, temp, cfg.enable_lateral);
                if (acc > 0) {
                    ++st.illl_accepts;
                    if (acc == 2 || cur_len < before_len) ++st.illl_improves;
                    break;
                }
            }
        }
        // ====================================================================
        // MOVE 16 (Triwalk v6): Multi-Node Mid-Tree Dominator Sub-DAG R&R
        // ====================================================================
        else if (move_type == 13) {
            ++st.mtrr_tries;
            ClosureDag rdag;
            if (!run_forward_closure(ctx, cur_V, ctx.unique_targets, rdag, sc, false)) continue;
            build_dag_children(rdag);
            auto mvs = find_midtree_rr_moves(ctx, rdag, mitm3_work, rng, cfg.enable_lateral, 2, 3);
            for (const auto& mv : mvs) {
                const int before_len = cur_len;
                const int acc = try_accept_candidate(mv.cand_V, temp, cfg.enable_lateral);
                if (acc > 0) {
                    ++st.mtrr_accepts;
                    if (acc == 2 || cur_len < before_len) ++st.mtrr_improves;
                    break;
                }
            }
        }
        // ====================================================================
        // MOVE 17 (Triwalk v8): Implicit Exact-D2(V_rem) 17A/17B/17B-rev/17C/17D
        // ====================================================================
        else if (move_type == 14) {
            ++st.exact_d2_tries;
            ClosureDag edag;
            if (!run_forward_closure(ctx, cur_V, ctx.unique_targets, edag, sc, false)) continue;
            build_dag_children(edag);
            const auto& live_prog = !cur_prog.empty() ? cur_prog : ir.best_sched.program;
            ed2_live.build(ctx, live_prog);
            const bool allow_tie = cfg.enable_lateral || (cur_peak >= ctx.num_registers - 1);
            ExactD2V8Telemetry telem;
            auto mvs = find_exact_d2_v8_moves(
                ctx, edag, ed2_work, ed2_live.valid ? &ed2_live : nullptr, rng,
                cfg.enable_v8_d2, allow_tie, 2, 4, 20.0, 3, &telem,
                cfg.enable_17d, cfg.enable_17e, cfg.enable_17f, cfg.enable_17g, island_tabu_hubs);
            st.exact_d2_hits_17a += telem.hits_17a;
            st.exact_d2_hits_17b += telem.hits_17b;
            st.exact_d2_hits_17b_rev += telem.hits_17b_rev;
            st.exact_d2_hits_17c += telem.hits_17c;
            st.exact_d2_hits_17d += telem.hits_17d;
            st.exact_d2_hits_17e += telem.hits_17e;
            st.exact_d2_hits_17f += telem.hits_17f;
            st.exact_d2_hits_17e_s1 += telem.hits_17e_s1;
            st.exact_d2_hits_17f_wide += telem.hits_17f_wide;
            for (const auto& mv : mvs) {
                const int before_len = cur_len;
                const int before_best = ir.best_len;
                const int acc = try_accept_candidate(mv.cand_V, temp, allow_tie);
                if (acc > 0) {
                    ++st.exact_d2_accepts;
                    if (mv.kind == 5) ++st.exact_d2_accepts_17b_rev;
                    else if (mv.kind == 6) ++st.exact_d2_accepts_17d;
                    else if (mv.kind == 8) ++st.exact_d2_accepts_17e;
                    else if (mv.kind == 9) ++st.exact_d2_accepts_17f;
                    else if (mv.kind == 10) ++st.exact_d2_accepts_17e_s1;
                    else if (mv.kind == 11) ++st.exact_d2_accepts_17f_wide;
                    if (acc == 2 || cur_len < before_len) {
                        const uint64_t saved = (cur_len < before_len)
                                                   ? static_cast<uint64_t>(before_len - cur_len)
                                                   : ((ir.best_len < before_best)
                                                          ? static_cast<uint64_t>(before_best - ir.best_len)
                                                          : 0ULL);
                        ++st.exact_d2_improves;
                        if (mv.kind == 5) ++st.exact_d2_improves_17b_rev;
                        else if (mv.kind == 6) ++st.exact_d2_improves_17d;
                        else if (mv.kind == 8) ++st.exact_d2_improves_17e;
                        else if (mv.kind == 9) ++st.exact_d2_improves_17f;
                        else if (mv.kind == 10) { ++st.exact_d2_improves_17e_s1; st.exact_d2_saved_ops_17e_s1 += saved; }
                        else if (mv.kind == 11) { ++st.exact_d2_improves_17f_wide; st.exact_d2_saved_ops_17f_wide += saved; }
                    }
                    break;
                }
            }
        }
        // ====================================================================
        // MOVE 18 (Triwalk v8): 2-Target Joint CF / Shared-Hub Exact-D2 Rebuild
        // ====================================================================
        else if (move_type == 15) {
            ++st.move18_tries;
            ClosureDag edag;
            if (!run_forward_closure(ctx, cur_V, ctx.unique_targets, edag, sc, false)) continue;
            build_dag_children(edag);
            const auto& live_prog = !cur_prog.empty() ? cur_prog : ir.best_sched.program;
            ed2_live.build(ctx, live_prog);
            const bool allow_tie = cfg.enable_lateral || (cur_peak >= ctx.num_registers - 1);
            ExactD2V8Telemetry telem;
            auto mvs = find_move18_cf_d2_moves(
                ctx, edag, ed2_work, ed2_live.valid ? &ed2_live : nullptr, rng,
                allow_tie, 2, 22.0, 3, &telem);
            st.move18_cf_pairs += telem.move18_cf_pairs;
            st.move18_hits += telem.move18_hits;
            for (const auto& mv : mvs) {
                const int before_len = cur_len;
                const int acc = try_accept_candidate(mv.cand_V, temp, allow_tie);
                if (acc > 0) {
                    ++st.move18_accepts;
                    if (acc == 2 || cur_len < before_len) ++st.move18_improves;
                    break;
                }
            }
        }
        // ====================================================================
        // MOVE 20 (Triwalk v10): Joint 2-Helper Pair-Collapse (2 -> 0 / 2 -> 1)
        // ====================================================================
        else if (move_type == 16) {
            ++st.pair_collapse_tries;
            ClosureDag pdag;
            if (!run_forward_closure(ctx, cur_V, ctx.unique_targets, pdag, sc, false)) continue;
            build_dag_children(pdag);
            last_pc_hash = cur_zhash;
            PairCollapseOptions popts;
            popts.max_pairs = 120;
            popts.max_broken = 6;
            popts.max_returned = 3;
            popts.time_cap_ms = 18.0;
            PairCollapseTelemetry ptelem;
            auto mvs = find_pair_collapse_moves(ctx, pdag, ed2_work, sc, rng, popts, &ptelem);
            st.pair_collapse_pairs_tested += ptelem.pairs_tested;
            st.pair_collapse_hits_2to0 += ptelem.hits_2to0;
            st.pair_collapse_hits_2to1 += ptelem.hits_2to1;
            for (const auto& mv : mvs) {
                const int before_len = cur_len;
                const int before_best = ir.best_len;
                const int acc = try_accept_candidate(mv.cand_V, 0.0, false);
                if (acc > 0) {
                    ++st.pair_collapse_accepts;
                    if (acc == 2 || cur_len < before_len) {
                        const uint64_t saved = (cur_len < before_len)
                                                   ? static_cast<uint64_t>(before_len - cur_len)
                                                   : ((ir.best_len < before_best)
                                                          ? static_cast<uint64_t>(before_best - ir.best_len)
                                                          : 0ULL);
                        ++st.pair_collapse_improves;
                        st.pair_collapse_saved_ops += saved;
                    }
                    break;
                }
            }
        }
    }

    // Final rescue on best_soft_V (if soft-register walk found a shorter DAG!)
    if (!best_soft_V.empty() && best_soft_len < ir.best_len) {
        std::vector<uint64_t> sV = best_soft_V;
        if (quench_value_set(ctx, sV, sc, nullptr, false)) {
            const int slen = non_start_count(ctx, sV);
            if (slen < ir.best_len) {
                reg_sched::ScheduleOptions ropts;
                ropts.mode = reg_sched::Mode::Thorough;
                ropts.target_registers = ctx.num_registers;
                ropts.early_stop_at_target = true;
                ropts.allow_cross_recipes = true;
                ropts.prune_dead_nodes = true;
                ropts.minimize_peak_strictly = true;
                ropts.max_recomputations = std::min(6, std::max(0, ir.best_len - slen - 1));
                ropts.time_budget_ms = 140.0;
                ropts.seed = island_seed ^ 0x55aa55aaULL;
                ropts.verify = true;
                reg_sched::ScheduleResult rres = reg_sched::schedule_value_set(ctx.spec, sV, ropts);
                bool rescued_via_m19 = false;
                int m19_kind = 0;
                if (cfg.enable_move19 && (!rres.feasible || !rres.verified || rres.num_instructions >= ir.best_len)) {
                    ++st.soft_cap_rescue_tries;
                    Move19RescueResult m19 = try_move19_soft_cap_rescue(
                        ctx, sV, rres.valid_program ? &rres.program : nullptr,
                        ir.best_len, std::max(52, cfg.soft_reg_cap),
                        island_seed ^ 0x9999aaaaULL, sc, 35.0);
                    if (m19.rescued_by > 0 && m19.sched.feasible && m19.sched.verified &&
                        m19.sched.num_instructions < ir.best_len) {
                        rres = std::move(m19.sched);
                        rescued_via_m19 = true;
                        m19_kind = m19.rescued_by;
                    }
                }
                if (rres.feasible && rres.verified && rres.num_instructions < ir.best_len) {
                    if (rescued_via_m19) {
                        if (m19_kind == 1) ++st.soft_cap_rescued_sched;
                        else if (m19_kind == 2) ++st.soft_cap_rescued_remat;
                    } else {
                        ++st.thorough_rescues;
                    }
                    ir.best_V = values_from_program(ctx, rres.program);
                    ir.best_sched = std::move(rres);
                    ir.best_len = ir.best_sched.num_instructions;
                    ir.best_peak = ir.best_sched.peak_registers;
                    ir.best_peak_prof = compute_peak_profile(ctx, ir.best_sched.program);
                    if (ir.best_peak_prof.peak_live < ir.best_peak) ir.best_peak_prof.peak_live = ir.best_peak;
                    record_lineage(ir.best_len, ir.best_peak, ir.best_V);
                }
            }
        }
    }

    // Final multi-order quench + Thorough register polish on best_V
    {
        std::vector<uint64_t> qV = ir.best_V;
        if (quench_multi_order(ctx, qV, sc, rng, 3)) {
            reg_sched::ScheduleOptions fopts;
            fopts.mode = reg_sched::Mode::Thorough;
            fopts.target_registers = ctx.num_registers;
            fopts.early_stop_at_target = false;
            fopts.allow_cross_recipes = true;
            fopts.prune_dead_nodes = true;
            fopts.minimize_peak_strictly = false;
            fopts.max_recomputations = std::min(3, std::max(0, ir.best_len - non_start_count(ctx, qV) - 1));
            fopts.time_budget_ms = 80.0;
            fopts.seed = island_seed ^ 0xfeedfaceULL;
            fopts.verify = true;
            reg_sched::ScheduleResult fres = reg_sched::schedule_value_set(ctx.spec, qV, fopts);
            if (fres.feasible && fres.verified &&
                (fres.num_instructions < ir.best_len ||
                 (fres.num_instructions == ir.best_len && fres.peak_registers < ir.best_peak))) {
                ir.best_V = values_from_program(ctx, fres.program);
                ir.best_sched = std::move(fres);
                ir.best_len = ir.best_sched.num_instructions;
                ir.best_peak = ir.best_sched.peak_registers;
                ir.best_peak_prof = compute_peak_profile(ctx, ir.best_sched.program);
                if (ir.best_peak_prof.peak_live < ir.best_peak) ir.best_peak_prof.peak_live = ir.best_peak;
                record_lineage(ir.best_len, ir.best_peak, ir.best_V);
            }
        }
    }

    st.best_length = ir.best_len;
    st.best_peak = ir.best_peak;
    st.elapsed_sec = elapsed_sec(t0);
    return ir;
}

// ============================================================================
// Triwalk v10 Upgrade 1: Tabu-Hub Basin Escaper (Diverger Island Seed Builder)
// Selects 2-4 non-core weakly-shared hubs (rc = 2..6) from current global best,
// forces a 20-35% cone ruin-and-recreate around those tabu hubs with strict tabu
// (including Exact-D2 tabu_helpers), and returns both the new basin seed and
// the persistent tabu_hubs list for the diverger island's search!
// ============================================================================

struct TabuHubDivergeResult {
    bool ok = false;
    std::vector<uint64_t> values;
    reg_sched::ScheduleResult sched;
    std::vector<uint64_t> tabu_hubs;
    int destroyed_targets = 0;
};

inline TabuHubDivergeResult build_tabu_hub_divergent_seed(
    const PuzzleContext& ctx,
    const std::vector<uint64_t>& best_V,
    const EngineConfig& cfg,
    uint64_t seed,
    int gen_idx) {
    TabuHubDivergeResult out;
    const int nT = static_cast<int>(ctx.missing_targets.size());
    if (nT < 3 || best_V.size() < 8) return out;

    FastRng rng(splitmix64(seed ^ (0x6a09e667f3bcc909ULL * static_cast<uint64_t>(gen_idx + 1))));
    ClosureScratch sc;
    ClosureDag dag;
    if (!run_forward_closure(ctx, best_V, ctx.unique_targets, dag, sc, false)) return out;
    build_dag_children(dag);

    const int N = static_cast<int>(dag.vals.size());

    // Compute per-node reachable target mask (up to 128 targets)
    std::vector<std::array<uint64_t, 2>> tmask(static_cast<std::size_t>(N), {0ULL, 0ULL});
    int tb = 0;
    for (int u = 0; u < N; ++u) {
        if (dag.reached[static_cast<std::size_t>(u)] && dag.is_target[static_cast<std::size_t>(u)]) {
            const int b = tb & 127;
            tmask[static_cast<std::size_t>(u)][static_cast<std::size_t>(b >> 6)] |= (1ULL << (b & 63));
            ++tb;
        }
    }
    for (int k = static_cast<int>(dag.topo_order.size()) - 1; k >= 0; --k) {
        const int u = dag.topo_order[static_cast<std::size_t>(k)];
        const auto m = tmask[static_cast<std::size_t>(u)];
        if ((m[0] | m[1]) == 0ULL) continue;
        const int pa = dag.pred_a[static_cast<std::size_t>(u)];
        const int pb = dag.pred_b[static_cast<std::size_t>(u)];
        if (pa >= 0) {
            tmask[static_cast<std::size_t>(pa)][0] |= m[0];
            tmask[static_cast<std::size_t>(pa)][1] |= m[1];
        }
        if (pb >= 0 && pb != pa) {
            tmask[static_cast<std::size_t>(pb)][0] |= m[0];
            tmask[static_cast<std::size_t>(pb)][1] |= m[1];
        }
    }

    // Collect non-core weakly-shared hubs (rc = 2..6, affecting <= 35% of targets individually)
    struct HubCand {
        int node = -1;
        int rc = 0;
        int n_tgts = 0;
        std::array<uint64_t, 2> mask = {0ULL, 0ULL};
        double score = 0.0;
    };
    const int max_single_t = std::max(2, (nT * 35 + 99) / 100);
    std::vector<HubCand> hubs;
    hubs.reserve(static_cast<std::size_t>(N));
    for (int u = 0; u < N; ++u) {
        if (!dag.reached[static_cast<std::size_t>(u)]) continue;
        if (dag.is_start[static_cast<std::size_t>(u)] || dag.is_target[static_cast<std::size_t>(u)]) continue;
        const int rc = dag.consumer_count[static_cast<std::size_t>(u)];
        const int nt = std::popcount(tmask[static_cast<std::size_t>(u)][0]) +
                       std::popcount(tmask[static_cast<std::size_t>(u)][1]);
        if (rc >= 2 && rc <= 6 && nt >= 1 && nt <= max_single_t) {
            double sc_h = static_cast<double>(dag.depth[static_cast<std::size_t>(u)]) * 0.4 +
                          static_cast<double>(nt) * 1.1 + rng.next_double() * 3.0;
            hubs.push_back(HubCand{u, rc, nt, tmask[static_cast<std::size_t>(u)], sc_h});
        }
    }
    // Fallback if DAG has no rc=2..6 non-core hubs (e.g., pure independent trees)
    if (hubs.size() < 2) {
        for (int u = 0; u < N; ++u) {
            if (!dag.reached[static_cast<std::size_t>(u)]) continue;
            if (dag.is_start[static_cast<std::size_t>(u)] || dag.is_target[static_cast<std::size_t>(u)]) continue;
            const int rc = dag.consumer_count[static_cast<std::size_t>(u)];
            const int nt = std::popcount(tmask[static_cast<std::size_t>(u)][0]) +
                           std::popcount(tmask[static_cast<std::size_t>(u)][1]);
            if (rc >= 1 && rc <= 8 && nt >= 1 && nt <= max_single_t) {
                double sc_h = static_cast<double>(rc) * 1.5 +
                              static_cast<double>(dag.depth[static_cast<std::size_t>(u)]) * 0.3 +
                              rng.next_double() * 3.0;
                hubs.push_back(HubCand{u, rc, nt, tmask[static_cast<std::size_t>(u)], sc_h});
            }
        }
    }
    if (hubs.empty()) return out;

    std::sort(hubs.begin(), hubs.end(), [](const HubCand& a, const HubCand& b) {
        return a.score > b.score;
    });

    // Greedily pick 2..4 hubs whose combined affected targets hit 20-35% of missing targets
    const int goal_lo = std::max(2, (nT * 20) / 100);
    const int goal_hi = std::max(goal_lo + 1, std::min(12, (nT * 35 + 99) / 100));
    std::array<uint64_t, 2> cov = {0ULL, 0ULL};
    std::vector<uint64_t> chosen_hubs;
    chosen_hubs.reserve(4);
    for (const auto& hc : hubs) {
        if (chosen_hubs.size() >= 4) break;
        const std::array<uint64_t, 2> next_cov = {cov[0] | hc.mask[0], cov[1] | hc.mask[1]};
        const int next_cnt = std::popcount(next_cov[0]) + std::popcount(next_cov[1]);
        if (!chosen_hubs.empty() && next_cnt > goal_hi && chosen_hubs.size() >= 2) continue;
        chosen_hubs.push_back(dag.vals[static_cast<std::size_t>(hc.node)]);
        cov = next_cov;
        if (chosen_hubs.size() >= 2 && next_cnt >= goal_lo) break;
    }
    if (chosen_hubs.empty()) return out;

    // Force cone ruin around the chosen tabu hubs
    DestroyResult dr = destroy_cone(ctx, best_V, {}, chosen_hubs, goal_hi + 2, sc);
    if (!dr.ok || dr.destroyed_targets.empty()) {
        // If banning those hubs left targets reachable via alternative recipes, also seed 2-3 high-cost targets
        std::vector<int> tc = compute_target_exclusive_costs(ctx, best_V, sc);
        std::vector<std::pair<double, int>> tord;
        for (int i = 0; i < nT; ++i) {
            tord.push_back({static_cast<double>(tc[static_cast<std::size_t>(i)]) + 2.0 * rng.next_double(), i});
        }
        std::sort(tord.begin(), tord.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
        std::vector<uint64_t> seed_t;
        const int k_add = std::min(nT, std::max(2, goal_lo));
        for (int i = 0; i < k_add; ++i) {
            seed_t.push_back(ctx.missing_targets[static_cast<std::size_t>(tord[static_cast<std::size_t>(i)].second)]);
        }
        dr = destroy_cone(ctx, best_V, seed_t, chosen_hubs, goal_hi + 2, sc);
    }
    if (!dr.ok || dr.destroyed_targets.empty()) return out;

    // Populate strict tabu map with chosen tabu hubs + removed cone helpers
    StampedU64Map tabu_map;
    tabu_map.init(chosen_hubs.size() + dr.removed_helpers.size() + 16);
    for (uint64_t hv : chosen_hubs) tabu_map.insert_or_assign(hv, 1ULL);
    for (uint64_t hv : dr.removed_helpers) tabu_map.insert_or_assign(hv, 1ULL);

    PoolIndex pi_w;
    FullDagFactorIndex ff_w;
    pi_w.build(ctx, dr.surviving_pool, dr.destroyed_targets);
    ff_w.build(ctx, dr.surviving_pool, nullptr, true);

    std::vector<uint64_t> ord = dr.destroyed_targets;
    for (int i = static_cast<int>(ord.size()) - 1; i > 0; --i) {
        std::swap(ord[static_cast<std::size_t>(i)], ord[static_cast<std::size_t>(rng.next_int(i + 1))]);
    }

    const int max_total_bud = dr.freed_ops + 5;
    std::vector<uint64_t> added_all;
    ExactD2Index ed2_loc;
    bool rebuild_ok = true;

    for (std::size_t ti = 0; ti < ord.size(); ++ti) {
        const uint64_t tv = ord[ti];
        if (ff_w.in_P(tv)) continue;
        const int rem_t = static_cast<int>(ord.size() - ti - 1);
        const int bud = max_total_bud - static_cast<int>(added_all.size()) - rem_t;
        if (bud < 1) { rebuild_ok = false; break; }

        std::vector<uint64_t> sol;
        RebuildOptions ro;
        ro.max_cost = std::min(bud, 10);
        ro.strict_tabu = true;
        ro.enable_layer3b = (ro.max_cost >= 3);
        ro.enable_layer4 = (ro.max_cost >= 4);
        ro.enable_d2_mitm = cfg.enable_d2_mitm && (ro.max_cost >= 4 && best_V.size() < 240);
        ro.enable_d2_local = cfg.enable_d2_local;
        ro.enable_mitm3 = cfg.enable_mitm3;
        ro.enable_beam = false;
        ro.max_returned = 2;
        auto rc = rebuild_single_target(pi_w, tv, ro, &tabu_map, rng);
        if (!rc.empty()) sol = rc[0].added;

        if (cfg.enable_shifted_factor && bud >= 2) {
            const int sf_bud = sol.empty() ? std::min(bud, 10) : std::min(bud, static_cast<int>(sol.size()) - 1);
            if (sf_bud >= 2) {
                ShiftedFactorOptions sfo;
                sfo.max_shifts = 20;
                sfo.max_div_lifts = 2;
                sfo.max_div_shifts = 4;
                sfo.max_s1_shifts = 2;
                sfo.strict_tabu = true;
                sfo.enable_three_factor = true;
                sfo.enable_two_level = false;
                sfo.rho_r_cap = (1ULL << 13);
                sfo.max_returned = 1;
                auto scands = ff_w.solve_shifted_factor(tv, sf_bud, sfo, rng, &tabu_map);
                if (!scands.empty() && (sol.empty() || scands[0].added.size() < sol.size())) {
                    sol = scands[0].added;
                }
            }
        }

        // Also query Exact-D2 with explicit `tabu_helpers = &tabu_map` to discover novel algebraic routes!
        if (cfg.enable_exact_d2 && (sol.empty() || static_cast<int>(sol.size()) >= 4) && ti < 4) {
            std::vector<uint64_t> cur_pool = dr.surviving_pool;
            cur_pool.insert(cur_pool.end(), added_all.begin(), added_all.end());
            const uint64_t sq = isqrt_u64(tv);
            const uint64_t b_lo = std::max<uint64_t>(2ULL, sq >> 6);
            const uint64_t b_hi = (tv > 2ULL) ? std::max(b_lo, static_cast<uint64_t>(std::min<u128>(static_cast<u128>(sq) << 3, tv - 1ULL))) : 0ULL;
            ed2_loc.build(ctx, cur_pool, b_lo, b_hi, 8000, sq, cfg.enable_17f ? tv : 0ULL);
            ExactD2V8SearchOptions sopts;
            sopts.max_new_ops = sol.empty() ? std::min(6, bud) : std::min(6, static_cast<int>(sol.size()));
            sopts.dk_max = 4;
            sopts.enable_17a = (sopts.max_new_ops >= 3);
            sopts.enable_17a_div = (sopts.max_new_ops >= 4);
            sopts.enable_17b = (sopts.max_new_ops >= 3 && b_hi >= b_lo);
            sopts.enable_17b_rev = (cfg.enable_v8_d2 && sopts.max_new_ops >= 3 && b_hi >= b_lo);
            sopts.enable_17c = (sopts.max_new_ops >= 3);
            sopts.enable_17e = (cfg.enable_17e && sopts.max_new_ops >= 4 && tv <= (ctx.value_limit >> 1));
            sopts.enable_17e_s1 = (cfg.enable_17g && (cfg.enable_17e || tv <= (1ULL << 55)) &&
                                   sopts.max_new_ops >= 3 && tv <= (ctx.value_limit >> 1));
            sopts.enable_17f = (cfg.enable_17f && sopts.max_new_ops >= 4);
            sopts.time_cap_ms = 12.0;
            auto ec = search_exact_d2_v8_single(ed2_loc, tv, sopts, nullptr, true, &tabu_map, nullptr, &rng);
            if (!ec.empty() && (sol.empty() || ec[0].cost() < static_cast<int>(sol.size()))) {
                sol = ec[0].added;
            }
        }

        // Relax strict_tabu only if strict failed completely on this target
        if (sol.empty()) {
            ro.strict_tabu = false;
            rc = rebuild_single_target(pi_w, tv, ro, &tabu_map, rng);
            if (!rc.empty()) sol = rc[0].added;
        }
        if (sol.empty()) { rebuild_ok = false; break; }
        pi_w.add_overlay_values(sol);
        ff_w.add_overlay_values(sol);
        added_all.insert(added_all.end(), sol.begin(), sol.end());
    }

    if (!rebuild_ok) return out;

    std::vector<uint64_t> cand_V = dr.surviving_pool;
    cand_V.insert(cand_V.end(), added_all.begin(), added_all.end());
    if (!quench_value_set(ctx, cand_V, sc, nullptr, false)) return out;

    reg_sched::ScheduleResult sres = reg_sched::try_schedule_48(ctx.spec, cand_V, 0, seed ^ 0x99887766ULL);
    if (!sres.feasible || !sres.verified) {
        reg_sched::ScheduleOptions topts;
        topts.mode = reg_sched::Mode::Thorough;
        topts.target_registers = ctx.num_registers;
        topts.early_stop_at_target = true;
        topts.allow_cross_recipes = (cand_V.size() <= 320);
        topts.prune_dead_nodes = true;
        topts.minimize_peak_strictly = true;
        topts.max_recomputations = 2;
        topts.time_budget_ms = 55.0;
        topts.seed = seed ^ 0x55443322ULL;
        topts.verify = true;
        sres = reg_sched::schedule_value_set(ctx.spec, cand_V, topts);
    }
    if (!sres.feasible || !sres.verified) return out;

    out.ok = true;
    out.values = values_from_program(ctx, sres.program);
    out.sched = std::move(sres);
    out.tabu_hubs = std::move(chosen_hubs);
    out.destroyed_targets = static_cast<int>(dr.destroyed_targets.size());
    return out;
}

}  // namespace detail

// ============================================================================
// Public Single-Puzzle Entry Point
// ============================================================================

inline SolveOutcome solve_puzzle(
    const PuzzleRecord& pz,
    const std::vector<reg_sched::Instruction>* init_program,
    const EngineConfig& cfg,
    uint64_t puzzle_seed,
    const std::vector<std::vector<reg_sched::Instruction>>* pool_programs = nullptr) {
    auto t0 = detail::SteadyClock::now();
    SolveOutcome out;
    out.stats.id = pz.id;
    out.stats.family = pz.family;

    PuzzleContext ctx;
    ctx.init(pz.spec);
    out.stats.n_targets = static_cast<int>(ctx.unique_targets.size());
    out.stats.missing_lb = static_cast<int>(ctx.missing_targets.size());

    std::vector<uint64_t> start_V;
    reg_sched::ScheduleResult start_sched;
    std::vector<reg_sched::Instruction> fallback_init_prog;
    int init_len = 0;
    int init_peak = 0;

    // 1. Load & compact --init if provided, else build clean-room internal seed
    if (init_program != nullptr) {
        DualVerifyOutcome ivo = strict_verify_program(pz, *init_program);
        if (ivo.valid) {
            out.stats.used_init = true;
            init_len = ivo.length;
            init_peak = ivo.peak_live_regs;
            fallback_init_prog = *init_program;

            // Lift to deduplicated ValueGraph & compact/quench!
            reg_sched::ScheduleOptions copts;
            copts.mode = reg_sched::Mode::Fast;
            copts.target_registers = ctx.num_registers;
            copts.early_stop_at_target = true;
            copts.allow_cross_recipes = (ivo.length <= 450);
            copts.prune_dead_nodes = true;
            copts.minimize_peak_strictly = false;
            copts.max_recomputations = 0;
            copts.seed = puzzle_seed;
            copts.verify = true;

            reg_sched::ScheduleResult cres = reg_sched::compact_program(ctx.spec, *init_program, copts);
            if (cres.feasible && cres.verified && cres.num_instructions <= ivo.length) {
                start_sched = std::move(cres);
            } else {
                start_sched.feasible = true;
                start_sched.valid_program = true;
                start_sched.verified = true;
                start_sched.peak_registers = ivo.peak_live_regs;
                start_sched.num_instructions = ivo.length;
                start_sched.program = *init_program;
            }
            start_V = detail::values_from_program(ctx, start_sched.program);
            ClosureScratch sc;
            std::vector<uint64_t> qV = start_V;
            if (quench_value_set(ctx, qV, sc, nullptr, false)) {
                reg_sched::ScheduleResult qres = reg_sched::try_schedule_48(ctx.spec, qV, 0, puzzle_seed ^ 17ULL);
                if (qres.feasible && qres.verified && qres.num_instructions < start_sched.num_instructions) {
                    start_sched = std::move(qres);
                    start_V = std::move(qV);
                }
            }
        }
    }

    // Optional direct cold-start mode (--cold-seed-only) or missing --init fallback
    if (cfg.cold_seed_only || !start_sched.feasible) {
        uint64_t mx_t0 = 0;
        for (uint64_t t : ctx.missing_targets) if (t > mx_t0) mx_t0 = t;
        const bool use_rcap = (mx_t0 >= (1ULL << 32)) && (ctx.missing_targets.size() >= 12);
        bool ok = generate_multiscale_cold_seed(pz, ctx, puzzle_seed, start_V, start_sched, 0, use_rcap);
        if (!ok) ok = generate_clean_room_seed(pz, ctx, puzzle_seed, start_V, start_sched);
        if (!ok) {
            out.stats.error = "Failed to generate valid initial seed for " + pz.id;
            return out;
        }
        init_len = start_sched.num_instructions;
        init_peak = start_sched.peak_registers;
        if (cfg.cold_seed_only) {
            out.stats.init_length = init_len;
            out.stats.init_peak = init_peak;
            out.best_program = std::move(start_sched.program);
            out.best_values = std::move(start_V);
            out.verify = strict_verify_program(pz, out.best_program);
            out.stats.best_length = out.verify.length;
            out.stats.best_peak = out.verify.peak_live_regs;
            out.stats.valid = out.verify.valid;
            out.stats.error = out.verify.error;
            out.stats.cold_seed_won = true;
            out.stats.elapsed_sec = detail::elapsed_sec(t0);
            return out;
        }
    }

    out.stats.init_length = init_len;
    out.stats.init_peak = init_peak;

    // Probe clean-room multi-scale cold-start seed when enabled and budget permits (>= 2.0s)
    std::vector<uint64_t> cold_V;
    reg_sched::ScheduleResult cold_sched;
    bool has_cold_seed = false;
    uint64_t max_T = 0;
    for (uint64_t t : ctx.missing_targets) if (t > max_T) max_T = t;

    // Probe clean-room multi-scale cold-start seed:
    // - Always fast (~0.02s) on <=36-bit puzzles;
    // - On large >=45-bit puzzles with an already-strong --init (ops/T < 11.2), only probe when
    //   budget >= 25s so 15s runs keep 100% of search time for v3 Pollard-Rho & R&R-2!
    const double init_ops_per_t = ctx.unique_targets.empty()
                                      ? 0.0
                                      : static_cast<double>(start_sched.num_instructions) /
                                            static_cast<double>(ctx.unique_targets.size());
    const bool allow_cold_probe =
        !cfg.seed_only && cfg.enable_cold_island && out.stats.used_init && max_T > 1024ULL &&
        ((max_T < (1ULL << 36) && cfg.seconds_per_puzzle >= 2.0) ||
         (max_T < (1ULL << 45) && cfg.seconds_per_puzzle >= 8.0) ||
         (max_T >= (1ULL << 45) && (cfg.seconds_per_puzzle >= 25.0 || init_ops_per_t >= 11.2)));
    if (allow_cold_probe) {
        const bool fast_cap = (max_T >= (1ULL << 45)) && (ctx.missing_targets.size() >= 16);
        if (generate_multiscale_cold_seed(pz, ctx, puzzle_seed ^ 0x243f6a8885a308d3ULL,
                                          cold_V, cold_sched, 0, fast_cap)) {
            has_cold_seed = true;
            // If cold-start multi-scale seed ALREADY beats --init, immediately adopt as primary!
            if (cold_sched.num_instructions < start_sched.num_instructions ||
                (cold_sched.num_instructions == start_sched.num_instructions &&
                 cold_sched.peak_registers < start_sched.peak_registers)) {
                start_V = cold_V;
                start_sched = cold_sched;
                out.stats.cold_seed_won = true;
            }
        }
    }

    double spent = detail::elapsed_sec(t0);
    double rem_budget = std::max(0.0, cfg.seconds_per_puzzle - spent);

    // Move 11 (Triwalk v5): Build deduplicated Multi-Parent Pool (--init + --pool-csvs + cold seed)
    // and run Exact Sub-DAG Memetic Crossover before launching islands!
    std::vector<TracedParent> parent_pool;
    std::vector<uint64_t> mem_div_V;
    reg_sched::ScheduleResult mem_div_sched;
    bool has_mem_div = false;

    if (!cfg.seed_only && cfg.enable_memetic && ctx.missing_targets.size() >= 2) {
        ClosureScratch msc;
        std::unordered_set<uint64_t> seen_pzh;

        // Parent 0: primary start_sched / start_V
        TracedParent p0 = !start_sched.program.empty()
                              ? trace_parent_program(ctx, start_sched.program)
                              : trace_parent_values(ctx, start_V, msc);
        if (p0.valid && seen_pzh.insert(p0.zhash).second) {
            parent_pool.push_back(std::move(p0));
        }

        // Extra parents from --pool-csvs
        if (pool_programs != nullptr) {
            for (const auto& pprog : *pool_programs) {
                if (pprog.empty()) continue;
                DualVerifyOutcome pvo = strict_verify_program(pz, pprog);
                if (!pvo.valid) continue;
                TracedParent tp = trace_parent_program(ctx, pprog);
                if (tp.valid && seen_pzh.insert(tp.zhash).second) {
                    parent_pool.push_back(std::move(tp));
                }
                // If an external pool parent strictly beats start_sched, immediately adopt it!
                if (pvo.length < start_sched.num_instructions ||
                    (pvo.length == start_sched.num_instructions &&
                     pvo.peak_live_regs < start_sched.peak_registers)) {
                    start_sched.feasible = true;
                    start_sched.valid_program = true;
                    start_sched.verified = true;
                    start_sched.num_instructions = pvo.length;
                    start_sched.peak_registers = pvo.peak_live_regs;
                    start_sched.program = pprog;
                    start_V = detail::values_from_program(ctx, pprog);
                    out.stats.memetic_won = true;
                    ++out.stats.memetic_accepts;
                    ++out.stats.memetic_improves;
                }
            }
        }

        // Internal multi-scale cold seed as a diverse parent (even without --pool-csvs!)
        if (has_cold_seed && !cold_V.empty()) {
            TracedParent pc = trace_parent_values(ctx, cold_V, msc);
            if (pc.valid && seen_pzh.insert(pc.zhash).second) {
                parent_pool.push_back(std::move(pc));
            }
        }

        if (parent_pool.size() >= 2 && rem_budget >= 0.8) {
            FastRng mrng(splitmix64(puzzle_seed ^ 0xa5a5a5a55a5a5a5aULL));
            MemeticCrossOptions mopts;
            mopts.num_subset_trials = 6;
            mopts.max_returned = 6;
            mopts.max_len_slack = 12;
            mopts.enable_union_prune = true;
            mopts.enable_set_cover = true;

            auto offspring = generate_memetic_offspring(ctx, parent_pool, mopts, msc, mrng);
            out.stats.memetic_offspring += static_cast<uint64_t>(offspring.size());

            int sched_tried = 0;
            for (const auto& off : offspring) {
                if (sched_tried >= 4) break;
                if (off.raw_len > start_sched.num_instructions + 6) continue;
                ++sched_tried;

                reg_sched::ScheduleResult os = reg_sched::try_schedule_48(
                    ctx.spec, off.values, 0, puzzle_seed ^ (0x31415926ULL + static_cast<uint64_t>(sched_tried)));
                if ((!os.feasible || !os.verified || os.num_instructions > off.raw_len + 2) &&
                    off.raw_len <= start_sched.num_instructions) {
                    reg_sched::ScheduleOptions topts;
                    topts.mode = reg_sched::Mode::Thorough;
                    topts.target_registers = ctx.num_registers;
                    topts.early_stop_at_target = true;
                    topts.allow_cross_recipes = (off.values.size() <= 320);
                    topts.prune_dead_nodes = true;
                    topts.minimize_peak_strictly = true;
                    topts.max_recomputations = std::min(3, std::max(0, start_sched.num_instructions - off.raw_len));
                    topts.time_budget_ms = 55.0;
                    topts.seed = puzzle_seed ^ (0x27182818ULL + static_cast<uint64_t>(sched_tried));
                    topts.verify = true;
                    reg_sched::ScheduleResult ts = reg_sched::schedule_value_set(ctx.spec, off.values, topts);
                    if (ts.feasible && ts.verified &&
                        (!os.feasible || !os.verified || ts.num_instructions < os.num_instructions ||
                         (ts.num_instructions == os.num_instructions && ts.peak_registers < os.peak_registers))) {
                        os = std::move(ts);
                    }
                }
                if (!os.feasible || !os.verified) continue;

                const bool strictly_better =
                    (os.num_instructions < start_sched.num_instructions) ||
                    (os.num_instructions == start_sched.num_instructions &&
                     os.peak_registers < start_sched.peak_registers);
                if (strictly_better) {
                    start_V = detail::values_from_program(ctx, os.program);
                    start_sched = std::move(os);
                    out.stats.memetic_won = true;
                    ++out.stats.memetic_accepts;
                    ++out.stats.memetic_improves;
                } else if (!has_mem_div && os.num_instructions <= start_sched.num_instructions + 4) {
                    mem_div_V = detail::values_from_program(ctx, os.program);
                    mem_div_sched = std::move(os);
                    has_mem_div = true;
                    ++out.stats.memetic_accepts;
                }
            }
        }
        spent = detail::elapsed_sec(t0);
        rem_budget = std::max(0.0, cfg.seconds_per_puzzle - spent);
    }
    const std::vector<TracedParent>* extra_p_ptr = parent_pool.empty() ? nullptr : &parent_pool;

    // ========================================================================
    // 2. Multi-Island Schedule:
    //    - Triwalk v10 Upgrade 1 (--gen-memetic ON): Continuous 2-3 Generation
    //      Multi-Island Memetic Evolution + Tabu-Hub Basin Escaper + 12-Parent Elite Archive!
    //    - Legacy v9 fallback (--no-gen-memetic or short budget < 6s)
    // ========================================================================
    std::vector<detail::IslandResult> island_results;
    const int n_par_islands = std::max(1, cfg.islands_per_puzzle);

    auto aggregate_island_stats = [&](const detail::IslandResult& ir) {
        out.stats.total_moves += ir.stats.total_moves;
        out.stats.cone_tries += ir.stats.cone_tries;
        out.stats.cone_accepts += ir.stats.cone_accepts;
        out.stats.cone_improves += ir.stats.cone_improves;
        out.stats.lateral_tries += ir.stats.lateral_tries;
        out.stats.lateral_accepts += ir.stats.lateral_accepts;
        out.stats.lateral_improves += ir.stats.lateral_improves;
        out.stats.hub_tries += ir.stats.hub_tries;
        out.stats.hub_accepts += ir.stats.hub_accepts;
        out.stats.hub_improves += ir.stats.hub_improves;
        out.stats.hdrop_tries += ir.stats.hdrop_tries;
        out.stats.hdrop_accepts += ir.stats.hdrop_accepts;
        out.stats.hdrop_improves += ir.stats.hdrop_improves;
        out.stats.sfactor_tries += ir.stats.sfactor_tries;
        out.stats.sfactor_accepts += ir.stats.sfactor_accepts;
        out.stats.sfactor_improves += ir.stats.sfactor_improves;
        out.stats.peak_shed_tries += ir.stats.peak_shed_tries;
        out.stats.peak_shed_accepts += ir.stats.peak_shed_accepts;
        out.stats.peak_shed_improves += ir.stats.peak_shed_improves;
        out.stats.peak_shed_drops += ir.stats.peak_shed_drops;
        out.stats.rr2_tries += ir.stats.rr2_tries;
        out.stats.rr2_accepts += ir.stats.rr2_accepts;
        out.stats.rr2_improves += ir.stats.rr2_improves;
        out.stats.cross_merge_tries += ir.stats.cross_merge_tries;
        out.stats.cross_merge_accepts += ir.stats.cross_merge_accepts;
        out.stats.cross_merge_improves += ir.stats.cross_merge_improves;
        out.stats.ils_kicks += ir.stats.ils_kicks;
        out.stats.ils_accepts += ir.stats.ils_accepts;
        out.stats.ils_improves += ir.stats.ils_improves;
        out.stats.neutral_accepts += ir.stats.neutral_accepts;
        out.stats.rrk_tries += ir.stats.rrk_tries;
        out.stats.rrk_accepts += ir.stats.rrk_accepts;
        out.stats.rrk_improves += ir.stats.rrk_improves;
        out.stats.hub_insert_tries += ir.stats.hub_insert_tries;
        out.stats.hub_insert_accepts += ir.stats.hub_insert_accepts;
        out.stats.hub_insert_improves += ir.stats.hub_insert_improves;
        out.stats.memetic_offspring += ir.stats.memetic_offspring;
        out.stats.memetic_accepts += ir.stats.memetic_accepts;
        out.stats.memetic_improves += ir.stats.memetic_improves;
        out.stats.peak48_decomp_accepts += ir.stats.peak48_decomp_accepts;
        out.stats.backbone_rrk_tries += ir.stats.backbone_rrk_tries;
        out.stats.backbone_rrk_accepts += ir.stats.backbone_rrk_accepts;
        out.stats.backbone_rrk_improves += ir.stats.backbone_rrk_improves;
        out.stats.mitm3_tries += ir.stats.mitm3_tries;
        out.stats.mitm3_accepts += ir.stats.mitm3_accepts;
        out.stats.mitm3_improves += ir.stats.mitm3_improves;
        out.stats.illl_tries += ir.stats.illl_tries;
        out.stats.illl_accepts += ir.stats.illl_accepts;
        out.stats.illl_improves += ir.stats.illl_improves;
        out.stats.mtrr_tries += ir.stats.mtrr_tries;
        out.stats.mtrr_accepts += ir.stats.mtrr_accepts;
        out.stats.mtrr_improves += ir.stats.mtrr_improves;
        out.stats.exact_d2_tries += ir.stats.exact_d2_tries;
        out.stats.exact_d2_hits_17a += ir.stats.exact_d2_hits_17a;
        out.stats.exact_d2_hits_17b += ir.stats.exact_d2_hits_17b;
        out.stats.exact_d2_hits_17b_rev += ir.stats.exact_d2_hits_17b_rev;
        out.stats.exact_d2_hits_17c += ir.stats.exact_d2_hits_17c;
        out.stats.exact_d2_hits_17d += ir.stats.exact_d2_hits_17d;
        out.stats.exact_d2_hits_17e += ir.stats.exact_d2_hits_17e;
        out.stats.exact_d2_hits_17f += ir.stats.exact_d2_hits_17f;
        out.stats.exact_d2_hits_17e_s1 += ir.stats.exact_d2_hits_17e_s1;
        out.stats.exact_d2_hits_17f_wide += ir.stats.exact_d2_hits_17f_wide;
        out.stats.exact_d2_accepts += ir.stats.exact_d2_accepts;
        out.stats.exact_d2_improves += ir.stats.exact_d2_improves;
        out.stats.exact_d2_accepts_17b_rev += ir.stats.exact_d2_accepts_17b_rev;
        out.stats.exact_d2_improves_17b_rev += ir.stats.exact_d2_improves_17b_rev;
        out.stats.exact_d2_accepts_17d += ir.stats.exact_d2_accepts_17d;
        out.stats.exact_d2_improves_17d += ir.stats.exact_d2_improves_17d;
        out.stats.exact_d2_accepts_17e += ir.stats.exact_d2_accepts_17e;
        out.stats.exact_d2_improves_17e += ir.stats.exact_d2_improves_17e;
        out.stats.exact_d2_accepts_17f += ir.stats.exact_d2_accepts_17f;
        out.stats.exact_d2_improves_17f += ir.stats.exact_d2_improves_17f;
        out.stats.exact_d2_accepts_17e_s1 += ir.stats.exact_d2_accepts_17e_s1;
        out.stats.exact_d2_improves_17e_s1 += ir.stats.exact_d2_improves_17e_s1;
        out.stats.exact_d2_saved_ops_17e_s1 += ir.stats.exact_d2_saved_ops_17e_s1;
        out.stats.exact_d2_accepts_17f_wide += ir.stats.exact_d2_accepts_17f_wide;
        out.stats.exact_d2_improves_17f_wide += ir.stats.exact_d2_improves_17f_wide;
        out.stats.exact_d2_saved_ops_17f_wide += ir.stats.exact_d2_saved_ops_17f_wide;
        out.stats.move18_tries += ir.stats.move18_tries;
        out.stats.move18_cf_pairs += ir.stats.move18_cf_pairs;
        out.stats.move18_hits += ir.stats.move18_hits;
        out.stats.move18_accepts += ir.stats.move18_accepts;
        out.stats.move18_improves += ir.stats.move18_improves;
        out.stats.pair_collapse_tries += ir.stats.pair_collapse_tries;
        out.stats.pair_collapse_pairs_tested += ir.stats.pair_collapse_pairs_tested;
        out.stats.pair_collapse_hits_2to0 += ir.stats.pair_collapse_hits_2to0;
        out.stats.pair_collapse_hits_2to1 += ir.stats.pair_collapse_hits_2to1;
        out.stats.pair_collapse_accepts += ir.stats.pair_collapse_accepts;
        out.stats.pair_collapse_improves += ir.stats.pair_collapse_improves;
        out.stats.pair_collapse_saved_ops += ir.stats.pair_collapse_saved_ops;
        out.stats.sweep_improves += ir.stats.sweep_improves;
        out.stats.soft_reg_accepts += ir.stats.soft_reg_accepts;
        out.stats.splice_saves += ir.stats.splice_saves;
        out.stats.thorough_rescues += ir.stats.thorough_rescues;
        out.stats.soft_cap_rescue_tries += ir.stats.soft_cap_rescue_tries;
        out.stats.soft_cap_rescued_sched += ir.stats.soft_cap_rescued_sched;
        out.stats.soft_cap_rescued_remat += ir.stats.soft_cap_rescued_remat;
        for (const auto& lr : ir.lineages) out.lineages.push_back(lr);
    };

    const bool use_gen_memetic =
        !cfg.seed_only && cfg.enable_memetic && cfg.enable_gen_memetic &&
        cfg.enable_multi_island && rem_budget >= 6.0 && ctx.missing_targets.size() >= 2;

    if (use_gen_memetic) {
        // Build shared global elite archive (cap = 12 unique traced parents)
        std::vector<TracedParent> elite_archive;
        elite_archive.reserve(12);
        {
            ClosureScratch asc;
            for (const auto& p : parent_pool) {
                add_to_elite_archive(elite_archive, p, 12);
            }
            TracedParent p_start = !start_sched.program.empty()
                                       ? trace_parent_program(ctx, start_sched.program)
                                       : trace_parent_values(ctx, start_V, asc);
            add_to_elite_archive(elite_archive, std::move(p_start), 12);
            if (has_mem_div && !mem_div_sched.program.empty()) {
                add_to_elite_archive(elite_archive, trace_parent_program(ctx, mem_div_sched.program), 12);
            }
        }

        std::vector<uint64_t> gbest_V = start_V;
        reg_sched::ScheduleResult gbest_sched = start_sched;
        int gbest_len = start_sched.num_instructions;
        int gbest_peak = start_sched.peak_registers;
        detail::PeakProfile gbest_prof = detail::compute_peak_profile(ctx, start_sched.program);
        if (gbest_prof.peak_live < gbest_peak) gbest_prof.peak_live = gbest_peak;

        auto maybe_adopt_global = [&](const std::vector<uint64_t>& cV,
                                      const reg_sched::ScheduleResult& csched,
                                      int& out_saved_ops) -> bool {
            out_saved_ops = 0;
            if (!csched.feasible || !csched.verified) return false;
            const int clen = csched.num_instructions;
            const int cpk = csched.peak_registers;
            detail::PeakProfile cprof = detail::compute_peak_profile(ctx, csched.program);
            if (cprof.peak_live < cpk) cprof.peak_live = cpk;
            const bool strict_better =
                (clen < gbest_len) ||
                (clen == gbest_len && cpk < gbest_peak) ||
                (cfg.enable_peak48_decomp && clen == gbest_len && cpk == gbest_peak &&
                 cpk >= ctx.num_registers - 1 &&
                 detail::is_peak_lex_better(clen, cprof, gbest_len, gbest_prof, ctx.num_registers));
            if (strict_better) {
                if (clen < gbest_len) out_saved_ops = gbest_len - clen;
                gbest_V = cV;
                gbest_sched = csched;
                gbest_len = clen;
                gbest_peak = cpk;
                gbest_prof = cprof;
                return true;
            }
            return false;
        };

        std::vector<uint64_t> queued_div_V = mem_div_V;
        reg_sched::ScheduleResult queued_div_sched = mem_div_sched;
        bool has_queued_div = has_mem_div;

        const int num_gens = (rem_budget >= 18.0) ? 3 : 2;
        ClosureScratch gsc;

        for (int gen = 0; gen < num_gens; ++gen) {
            const double left_total = std::max(0.0, cfg.seconds_per_puzzle - detail::elapsed_sec(t0));
            if (left_total <= 0.4) break;
            const int gens_rem = num_gens - gen;
            // Reserve ~0.55s at end of each generation for cross-generation memetic recombination
            const double recomb_reserve = std::min(0.65, left_total * 0.08);
            const double gen_budget = std::max(0.3, (left_total / static_cast<double>(gens_rem)) - recomb_reserve);

            const uint64_t gen_salt = splitmix64(puzzle_seed ^ (0x517cc1b727220a95ULL * static_cast<uint64_t>(gen + 1)));
            const std::vector<TracedParent>* arch_ptr = elite_archive.empty() ? nullptr : &elite_archive;

            // Prepare Tabu-Hub Diverger seed for this generation
            ++out.stats.tabu_hub_tries;
            detail::TabuHubDivergeResult th = detail::build_tabu_hub_divergent_seed(
                ctx, gbest_V, cfg, gen_salt, gen);
            if (th.ok) {
                ++out.stats.tabu_hub_accepts;
                int th_saved = 0;
                if (maybe_adopt_global(th.values, th.sched, th_saved)) {
                    if (th_saved > 0) {
                        ++out.stats.tabu_hub_improves;
                        out.stats.tabu_hub_saved_ops += static_cast<uint64_t>(th_saved);
                        out.stats.gen_memetic_won = true;
                        out.stats.memetic_won = true;
                    }
                }
                add_to_elite_archive(elite_archive, trace_parent_program(ctx, th.sched.program), 12);
            }

            // Pick diverger island starting basin (prefer fresh Tabu-Hub basin; alternate with queued diverse offspring)
            std::vector<uint64_t> div_start_V;
            reg_sched::ScheduleResult div_start_sched;
            const std::vector<uint64_t>* div_tabu_ptr = nullptr;
            bool div_is_tabu_hub = false;
            if (th.ok && (gen != 1 || !has_queued_div)) {
                div_start_V = th.values;
                div_start_sched = th.sched;
                div_tabu_ptr = th.tabu_hubs.empty() ? nullptr : &th.tabu_hubs;
                div_is_tabu_hub = true;
            } else if (has_queued_div && queued_div_sched.num_instructions <= gbest_len + 5) {
                div_start_V = queued_div_V;
                div_start_sched = queued_div_sched;
                if (th.ok && !th.tabu_hubs.empty()) div_tabu_ptr = &th.tabu_hubs;
                div_is_tabu_hub = (div_tabu_ptr != nullptr);
            } else if (th.ok) {
                div_start_V = th.values;
                div_start_sched = th.sched;
                div_tabu_ptr = th.tabu_hubs.empty() ? nullptr : &th.tabu_hubs;
                div_is_tabu_hub = true;
            } else if (has_cold_seed && cold_sched.num_instructions <= static_cast<int>(gbest_len * 1.15)) {
                div_start_V = cold_V;
                div_start_sched = cold_sched;
            } else {
                div_start_V = gbest_V;
                div_start_sched = gbest_sched;
            }

            std::vector<detail::IslandResult> gen_irs;
            if (n_par_islands == 1) {
                const bool run_soft = cfg.enable_soft_reg;
                const double fA = run_soft ? 0.42 : 0.62;
                const double fB = run_soft ? 0.28 : 0.0;
                const double fC = 1.0 - fA - fB;

                // Island A: Strict <=48 exploitation from current global best
                EngineConfig cfgA = cfg;
                cfgA.enable_soft_reg = false;
                detail::IslandResult irA = detail::run_triwalk_island(
                    pz, ctx, gbest_V, gbest_sched, cfgA, gen * 3 + 0, gen_budget * fA,
                    splitmix64(gen_salt ^ 0x123456789abcdef0ULL), arch_ptr, nullptr);
                int sA = 0;
                maybe_adopt_global(irA.best_V, irA.best_sched, sA);
                aggregate_island_stats(irA);
                gen_irs.push_back(std::move(irA));

                // Island B: Soft-register barrier crosser continuing from Island A's best
                if (run_soft && (cfg.seconds_per_puzzle - detail::elapsed_sec(t0)) > 0.25) {
                    EngineConfig cfgB = cfg;
                    cfgB.enable_soft_reg = true;
                    detail::IslandResult irB = detail::run_triwalk_island(
                        pz, ctx, gbest_V, gbest_sched, cfgB, gen * 3 + 1, gen_budget * fB,
                        splitmix64(gen_salt ^ 0x9e3779b97f4a7c15ULL), arch_ptr, nullptr);
                    int sB = 0;
                    maybe_adopt_global(irB.best_V, irB.best_sched, sB);
                    aggregate_island_stats(irB);
                    gen_irs.push_back(std::move(irB));
                }

                // Island C: Tabu-Hub Diverger / Diverse Memetic Offspring Island!
                const double leftC = std::min(gen_budget * fC,
                                              std::max(0.0, cfg.seconds_per_puzzle - detail::elapsed_sec(t0) - recomb_reserve));
                if (leftC > 0.20) {
                    EngineConfig cfgC = cfg;
                    cfgC.enable_soft_reg = false;
                    detail::IslandResult irC = detail::run_triwalk_island(
                        pz, ctx, div_start_V, div_start_sched, cfgC, gen * 3 + 2, leftC,
                        splitmix64(gen_salt ^ 0xbf58476d1ce4e5b9ULL), arch_ptr, div_tabu_ptr);
                    int sC = 0;
                    if (maybe_adopt_global(irC.best_V, irC.best_sched, sC) && sC > 0) {
                        if (div_is_tabu_hub) {
                            ++out.stats.tabu_hub_improves;
                            out.stats.tabu_hub_saved_ops += static_cast<uint64_t>(sC);
                        }
                        out.stats.gen_memetic_won = true;
                        out.stats.memetic_won = true;
                    }
                    aggregate_island_stats(irC);
                    gen_irs.push_back(std::move(irC));
                }
            } else {
                // Parallel multi-island execution for this generation
                gen_irs.resize(static_cast<std::size_t>(n_par_islands));
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(n_par_islands)
#endif
                for (int k = 0; k < n_par_islands; ++k) {
                    const uint64_t iseed = splitmix64(gen_salt ^ (0x9e3779b97f4a7c15ULL * static_cast<uint64_t>(k + 1)));
                    EngineConfig icfg = cfg;
                    if ((k % 3) == 0) {
                        icfg.enable_soft_reg = false;
                        gen_irs[static_cast<std::size_t>(k)] = detail::run_triwalk_island(
                            pz, ctx, gbest_V, gbest_sched, icfg, gen * n_par_islands + k, gen_budget, iseed, arch_ptr, nullptr);
                    } else if ((k % 3) == 1) {
                        icfg.enable_soft_reg = cfg.enable_soft_reg;
                        gen_irs[static_cast<std::size_t>(k)] = detail::run_triwalk_island(
                            pz, ctx, gbest_V, gbest_sched, icfg, gen * n_par_islands + k, gen_budget, iseed, arch_ptr, nullptr);
                    } else {
                        icfg.enable_soft_reg = false;
                        gen_irs[static_cast<std::size_t>(k)] = detail::run_triwalk_island(
                            pz, ctx, div_start_V, div_start_sched, icfg, gen * n_par_islands + k, gen_budget, iseed, arch_ptr, div_tabu_ptr);
                    }
                }
                for (int k = 0; k < n_par_islands; ++k) {
                    const auto& ir = gen_irs[static_cast<std::size_t>(k)];
                    int sk = 0;
                    if (maybe_adopt_global(ir.best_V, ir.best_sched, sk) && sk > 0 && (k % 3) == 2) {
                        if (div_is_tabu_hub) {
                            ++out.stats.tabu_hub_improves;
                            out.stats.tabu_hub_saved_ops += static_cast<uint64_t>(sk);
                        }
                        out.stats.gen_memetic_won = true;
                        out.stats.memetic_won = true;
                    }
                    aggregate_island_stats(ir);
                }
            }

            // Insert all distinct island winners into the 12-parent global elite archive
            add_to_elite_archive(elite_archive, trace_parent_program(ctx, gbest_sched.program), 12);
            for (const auto& ir : gen_irs) {
                if (!ir.best_sched.program.empty()) {
                    add_to_elite_archive(elite_archive, trace_parent_program(ctx, ir.best_sched.program), 12);
                }
            }

            // Cross-Generation Memetic Recombination Round (12 parents, 16 subset trials, bidirectional quench!)
            if (elite_archive.size() >= 2) {
                ++out.stats.gen_memetic_rounds;
                FastRng mrng(splitmix64(gen_salt ^ 0x5555aaaa5555aaaaULL));
                MemeticCrossOptions gmopts;
                gmopts.max_parents = 12;
                gmopts.max_elite_pairs = 18;
                gmopts.num_subset_trials = 16;
                gmopts.max_returned = 10;
                gmopts.max_len_slack = (gen + 1 == num_gens) ? 1 : 6;
                gmopts.time_cap_ms = 450.0;
                gmopts.enable_union_prune = true;
                gmopts.enable_set_cover = true;

                auto goff = generate_memetic_offspring(ctx, elite_archive, gmopts, gsc, mrng);
                out.stats.gen_memetic_offspring += static_cast<uint64_t>(goff.size());
                out.stats.memetic_offspring += static_cast<uint64_t>(goff.size());

                has_queued_div = false;
                int sched_tried = 0;
                const int max_sched = (gen + 1 == num_gens) ? 6 : 5;
                for (const auto& off : goff) {
                    if (sched_tried >= max_sched) break;
                    if (off.raw_len > gbest_len + ((gen + 1 == num_gens) ? 0 : 4)) continue;
                    ++sched_tried;

                    reg_sched::ScheduleResult os = reg_sched::try_schedule_48(
                        ctx.spec, off.values, 0, gen_salt ^ (0x31415926ULL + static_cast<uint64_t>(sched_tried)));
                    if ((!os.feasible || !os.verified || os.num_instructions >= gbest_len) &&
                        off.raw_len <= gbest_len) {
                        reg_sched::ScheduleOptions topts;
                        topts.mode = reg_sched::Mode::Thorough;
                        topts.target_registers = ctx.num_registers;
                        topts.early_stop_at_target = true;
                        topts.allow_cross_recipes = (off.values.size() <= 320);
                        topts.prune_dead_nodes = true;
                        topts.minimize_peak_strictly = true;
                        topts.max_recomputations = std::min(3, std::max(0, gbest_len - off.raw_len));
                        topts.time_budget_ms = 55.0;
                        topts.seed = gen_salt ^ (0x27182818ULL + static_cast<uint64_t>(sched_tried));
                        topts.verify = true;
                        reg_sched::ScheduleResult ts = reg_sched::schedule_value_set(ctx.spec, off.values, topts);
                        if (ts.feasible && ts.verified &&
                            (!os.feasible || !os.verified || ts.num_instructions < os.num_instructions ||
                             (ts.num_instructions == os.num_instructions && ts.peak_registers < os.peak_registers))) {
                            os = std::move(ts);
                        }
                    }
                    if (!os.feasible || !os.verified) continue;

                    std::vector<uint64_t> os_V = detail::values_from_program(ctx, os.program);
                    add_to_elite_archive(elite_archive, trace_parent_program(ctx, os.program), 12);

                    int g_saved = 0;
                    if (maybe_adopt_global(os_V, os, g_saved)) {
                        ++out.stats.gen_memetic_accepts;
                        ++out.stats.memetic_accepts;
                        ++out.stats.gen_memetic_improves;
                        ++out.stats.memetic_improves;
                        out.stats.gen_memetic_saved_ops += static_cast<uint64_t>(g_saved);
                        out.stats.gen_memetic_won = true;
                        out.stats.memetic_won = true;
                    } else if (!has_queued_div && os.num_instructions <= gbest_len + 4) {
                        // Compute diversity vs gbest_V
                        std::size_t i = 0, j = 0;
                        int sdiff = 0;
                        while (i < os_V.size() && j < gbest_V.size()) {
                            if (os_V[i] < gbest_V[j]) { ++sdiff; ++i; }
                            else if (gbest_V[j] < os_V[i]) { ++sdiff; ++j; }
                            else { ++i; ++j; }
                        }
                        sdiff += static_cast<int>((os_V.size() - i) + (gbest_V.size() - j));
                        if (sdiff >= 4) {
                            queued_div_V = std::move(os_V);
                            queued_div_sched = std::move(os);
                            has_queued_div = true;
                            ++out.stats.gen_memetic_accepts;
                            ++out.stats.memetic_accepts;
                        }
                    }
                }
            }
        }

        out.best_program = std::move(gbest_sched.program);
        out.best_values = std::move(gbest_V);
    } else {
    // Legacy v9 Multi-Island Schedule (used when --no-gen-memetic or short budget < 6s)

    if (cfg.seed_only || rem_budget <= 0.05 || !cfg.enable_multi_island ||
        (n_par_islands == 1 && cfg.seconds_per_puzzle < 8.0)) {
        island_results.resize(static_cast<std::size_t>(n_par_islands));
        if (n_par_islands == 1) {
            island_results[0] = detail::run_triwalk_island(
                pz, ctx, start_V, start_sched, cfg, 0, rem_budget,
                splitmix64(puzzle_seed ^ 0x123456789abcdef0ULL), extra_p_ptr);
        } else {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(n_par_islands)
#endif
            for (int k = 0; k < n_par_islands; ++k) {
                uint64_t iseed = splitmix64(puzzle_seed ^ (0x9e3779b97f4a7c15ULL * static_cast<uint64_t>(k + 1)));
                island_results[static_cast<std::size_t>(k)] = detail::run_triwalk_island(
                    pz, ctx, start_V, start_sched, cfg, k, rem_budget, iseed, extra_p_ptr);
            }
        }
    } else if (n_par_islands == 1) {
        // Adaptive sequential multi-island schedule (zero OpenMP nested overhead!)
        const double init_ops_t = ctx.unique_targets.empty()
                                      ? 0.0
                                      : static_cast<double>(start_sched.num_instructions) /
                                            static_cast<double>(ctx.unique_targets.size());
        const bool run_cold_island =
            has_cold_seed && !out.stats.cold_seed_won && (rem_budget >= 3.0) &&
            (cold_sched.num_instructions <= static_cast<int>(start_sched.num_instructions * 1.22) ||
             (max_T >= (1ULL << 40) && init_ops_t >= 7.0 &&
              cold_sched.num_instructions <= static_cast<int>(start_sched.num_instructions * 1.38)));
        const bool run_p2_candidate = (has_mem_div || run_cold_island) && (rem_budget >= 3.0);

        // Phase 0: Strict <=48-reg (--no-soft-reg) + Splice + Move 10 Hub-Insert + Shared-Core D2 sweep!
        EngineConfig cfg_strict = cfg;
        cfg_strict.enable_soft_reg = false;
        double frac0 = run_p2_candidate ? 0.48 : (cfg.enable_soft_reg ? 0.58 : 1.0);
        detail::IslandResult ir0 = detail::run_triwalk_island(
            pz, ctx, start_V, start_sched, cfg_strict, 0, rem_budget * frac0,
            splitmix64(puzzle_seed ^ 0x123456789abcdef0ULL), extra_p_ptr);
        island_results.push_back(std::move(ir0));

        // Choose best diverse Phase 2 seed: competitive memetic offspring preferred over cold seed!
        const bool use_mem_p2 = has_mem_div &&
                                (mem_div_sched.num_instructions <= island_results[0].best_len + 4);
        const bool do_cold_p2 = !use_mem_p2 && run_cold_island &&
                                (cold_sched.num_instructions <= static_cast<int>(island_results[0].best_len * 1.08));
        const bool do_p2 = use_mem_p2 || do_cold_p2;

        // Phase 1: Soft-register (soft=50) island continuing from Phase 0's best to cross register barriers!
        double left1 = std::max(0.0, cfg.seconds_per_puzzle - detail::elapsed_sec(t0));
        if (cfg.enable_soft_reg && left1 > 0.15) {
            EngineConfig cfg_soft = cfg;
            cfg_soft.enable_soft_reg = true;
            double b1 = do_p2 ? (left1 * 0.68) : left1;
            const auto& prev = island_results.back();
            detail::IslandResult ir1 = detail::run_triwalk_island(
                pz, ctx, prev.best_V, prev.best_sched, cfg_soft, 1, b1,
                splitmix64(puzzle_seed ^ 0x9e3779b97f4a7c15ULL), extra_p_ptr);
            island_results.push_back(std::move(ir1));
        }

        // Phase 2: Diverse Memetic Offspring or Multi-Scale Cold-Start Island!
        double left2 = std::max(0.0, cfg.seconds_per_puzzle - detail::elapsed_sec(t0));
        if (do_p2 && left2 > 0.25) {
            EngineConfig cfg_p2 = cfg;
            cfg_p2.enable_soft_reg = false;
            detail::IslandResult ir2 = detail::run_triwalk_island(
                pz, ctx,
                use_mem_p2 ? mem_div_V : cold_V,
                use_mem_p2 ? mem_div_sched : cold_sched,
                cfg_p2, 2, left2,
                splitmix64(puzzle_seed ^ 0xbf58476d1ce4e5b9ULL), extra_p_ptr);
            island_results.push_back(std::move(ir2));
        }
    } else {
        // Parallel multi-island schedule: mix strict (--no-soft-reg), soft=50, and memetic/cold islands!
        island_results.resize(static_cast<std::size_t>(n_par_islands));
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(n_par_islands)
#endif
        for (int k = 0; k < n_par_islands; ++k) {
            uint64_t iseed = splitmix64(puzzle_seed ^ (0x9e3779b97f4a7c15ULL * static_cast<uint64_t>(k + 1)));
            EngineConfig icfg = cfg;
            if ((k % 3) == 0) {
                icfg.enable_soft_reg = false;
                island_results[static_cast<std::size_t>(k)] = detail::run_triwalk_island(
                    pz, ctx, start_V, start_sched, icfg, k, rem_budget, iseed, extra_p_ptr);
            } else if ((k % 3) == 1) {
                icfg.enable_soft_reg = cfg.enable_soft_reg;
                island_results[static_cast<std::size_t>(k)] = detail::run_triwalk_island(
                    pz, ctx, start_V, start_sched, icfg, k, rem_budget, iseed, extra_p_ptr);
            } else if (has_mem_div) {
                icfg.enable_soft_reg = false;
                island_results[static_cast<std::size_t>(k)] = detail::run_triwalk_island(
                    pz, ctx, mem_div_V, mem_div_sched, icfg, k, rem_budget, iseed, extra_p_ptr);
            } else if (has_cold_seed) {
                icfg.enable_soft_reg = false;
                island_results[static_cast<std::size_t>(k)] = detail::run_triwalk_island(
                    pz, ctx, cold_V, cold_sched, icfg, k, rem_budget, iseed, extra_p_ptr);
            } else {
                icfg.enable_soft_reg = false;
                island_results[static_cast<std::size_t>(k)] = detail::run_triwalk_island(
                    pz, ctx, start_V, start_sched, icfg, k, rem_budget, iseed, extra_p_ptr);
            }
        }
    }

    // 3. Pick best feasible island result & aggregate move counts (legacy branch)
    int best_idx = 0;
    for (std::size_t k = 0; k < island_results.size(); ++k) {
        const auto& ir = island_results[k];
        aggregate_island_stats(ir);


        const auto& cur_best = island_results[static_cast<std::size_t>(best_idx)];
        const bool is_better =
            (ir.best_len < cur_best.best_len) ||
            (ir.best_len == cur_best.best_len && ir.best_peak < cur_best.best_peak) ||
            (cfg.enable_peak48_decomp &&
             ir.best_len == cur_best.best_len && ir.best_peak == cur_best.best_peak &&
             ir.best_peak >= ctx.num_registers - 1 &&
             detail::is_peak_lex_better(ir.best_len, ir.best_peak_prof,
                                        cur_best.best_len, cur_best.best_peak_prof, ctx.num_registers));
        if (is_better) {
            best_idx = static_cast<int>(k);
        }
    }
    if (best_idx == 2 && has_mem_div) out.stats.memetic_won = true;
    else if (best_idx == 2 && has_cold_seed) out.stats.cold_seed_won = true;

    auto& winner = island_results[static_cast<std::size_t>(best_idx)];
    out.best_program = std::move(winner.best_sched.program);
    out.best_values = std::move(winner.best_V);

    // Move 11 Final Cross-Island Memetic Recombination (combines distinct island winners + pool parents!)
    if (!cfg.seed_only && cfg.enable_memetic && ctx.missing_targets.size() >= 2 &&
        (island_results.size() >= 2 || parent_pool.size() >= 2)) {
        ClosureScratch msc;
        std::vector<TracedParent> fin_parents;
        std::unordered_set<uint64_t> fseen;

        TracedParent wtp = trace_parent_program(ctx, out.best_program);
        if (wtp.valid && fseen.insert(wtp.zhash).second) fin_parents.push_back(std::move(wtp));
        for (std::size_t k = 0; k < island_results.size(); ++k) {
            if (static_cast<int>(k) == best_idx) continue;
            TracedParent itp = trace_parent_program(ctx, island_results[k].best_sched.program);
            if (itp.valid && fseen.insert(itp.zhash).second) fin_parents.push_back(std::move(itp));
        }
        for (const auto& ep : parent_pool) {
            if (fin_parents.size() >= 4) break;
            if (ep.valid && fseen.insert(ep.zhash).second) fin_parents.push_back(ep);
        }

        if (fin_parents.size() >= 2) {
            FastRng mrng(splitmix64(puzzle_seed ^ 0x5555aaaa5555aaaaULL));
            MemeticCrossOptions fmopts;
            fmopts.num_subset_trials = 4;
            fmopts.max_returned = 3;
            fmopts.max_len_slack = 0;
            fmopts.enable_union_prune = true;
            fmopts.enable_set_cover = true;
            auto foff = generate_memetic_offspring(ctx, fin_parents, fmopts, msc, mrng);
            out.stats.memetic_offspring += static_cast<uint64_t>(foff.size());

            const int cur_win_len = static_cast<int>(out.best_program.size());
            const int cur_win_pk = winner.best_peak;
            for (const auto& off : foff) {
                if (off.raw_len > cur_win_len) continue;
                reg_sched::ScheduleResult fs = reg_sched::try_schedule_48(
                    ctx.spec, off.values, 0, puzzle_seed ^ 0x77777777ULL);
                if ((!fs.feasible || !fs.verified || fs.num_instructions >= cur_win_len) &&
                    off.raw_len < cur_win_len) {
                    reg_sched::ScheduleOptions ftopts;
                    ftopts.mode = reg_sched::Mode::Thorough;
                    ftopts.target_registers = ctx.num_registers;
                    ftopts.early_stop_at_target = true;
                    ftopts.allow_cross_recipes = (off.values.size() <= 320);
                    ftopts.prune_dead_nodes = true;
                    ftopts.minimize_peak_strictly = true;
                    ftopts.max_recomputations = std::min(3, cur_win_len - off.raw_len - 1);
                    ftopts.time_budget_ms = 55.0;
                    ftopts.seed = puzzle_seed ^ 0x88888888ULL;
                    ftopts.verify = true;
                    reg_sched::ScheduleResult ts = reg_sched::schedule_value_set(ctx.spec, off.values, ftopts);
                    if (ts.feasible && ts.verified &&
                        (!fs.feasible || !fs.verified || ts.num_instructions < fs.num_instructions)) {
                        fs = std::move(ts);
                    }
                }
                if (fs.feasible && fs.verified &&
                    (fs.num_instructions < cur_win_len ||
                     (fs.num_instructions == cur_win_len && fs.peak_registers < cur_win_pk))) {
                    out.best_program = std::move(fs.program);
                    out.best_values = detail::values_from_program(ctx, out.best_program);
                    out.stats.memetic_won = true;
                    ++out.stats.memetic_accepts;
                    ++out.stats.memetic_improves;
                    break;
                }
            }
        }
    }

    }  // end if (use_gen_memetic) else

    // Never regress worse than valid fallback init program!
    DualVerifyOutcome vo = strict_verify_program(pz, out.best_program);
    if (!fallback_init_prog.empty() &&
        (!vo.valid || vo.length > init_len)) {
        out.best_program = fallback_init_prog;
        vo = strict_verify_program(pz, out.best_program);
    }

    out.verify = vo;
    out.stats.best_length = vo.length;
    out.stats.best_peak = vo.peak_live_regs;
    out.stats.valid = vo.valid;
    out.stats.error = vo.error;
    out.stats.elapsed_sec = detail::elapsed_sec(t0);

    // Optionally write lineage JSONL for downstream CP-SAT recombination
    if (!cfg.save_lineages_dir.empty() && !out.lineages.empty()) {
        namespace fs = std::filesystem;
        fs::create_directories(cfg.save_lineages_dir);
        std::string lpath = (fs::path(cfg.save_lineages_dir) / (pz.id + "_lineage.jsonl")).string();
        std::ofstream lfs(lpath);
        if (lfs.is_open()) {
            for (const auto& lr : out.lineages) {
                lfs << "{\"id\":\"" << pz.id << "\",\"island\":" << lr.island
                    << ",\"elapsed_sec\":" << std::fixed << std::setprecision(4) << lr.elapsed_sec
                    << ",\"length\":" << lr.length << ",\"peak\":" << lr.peak << ",\"values\":[";
                for (std::size_t i = 0; i < lr.values.size(); ++i) {
                    if (i > 0) lfs << ',';
                    lfs << lr.values[i];
                }
                lfs << "]}\n";
            }
        }
    }

    return out;
}

}  // namespace triwalk
