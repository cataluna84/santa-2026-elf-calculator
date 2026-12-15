#pragma once

// Mode 1: Warm-Start Target-Rip & 2-Target Joint Horner Optimizer (--init-csv).
//
// Features:
//   - Exact register-level def-use dependency cone analysis (dynamic bitset for up to 128 targets).
//   - Safe O(L) target ripping directly on register programs (guaranteed <= 48 regs on rem_prog!).
//   - Multi-pool Horner attacks:
//       (a) P_emit  (exact live + resident register pool at T_u's emission point)
//       (b) P_end   (register file at end of rem_prog: 0 live regs, all 48 regs free!)
//       (c) P_rich  (richest Horner-band cut in rem_prog with >= 4 free scratch regs)
//       (d) P_vrem  (top-44 global Horner pool across all values in rem_steps + reg_sched)
//   - Two-tier speed: fast F0..F2 sweep across all 4 pools first (~3 ms), then F3 Blocked Bloom
//     + exact witness resolver (B1..B5 intersect F0..F3) on the best pools.
//   - 2-Target Joint Horner Sharing: sequential chain + augmented pool AND Backward-Backward
//     shared-hub intersection B(T_u) intersect B(T_v).
//   - Peak-48 decompression tie-breaking and bounded neutral diversity hops across passes.

#include "arith.hpp"
#include "backward_horner.hpp"
#include "forward_oracle.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <random>
#include <vector>

namespace horner_mitm {

struct WarmOptions {
    double time_budget_sec = 30.0;
    uint64_t seed = 42;
    uint32_t f3_log2_blocks = 20;  // 16 MiB (L3-friendly with 4 parallel puzzles)
    int f3_threads = 1;
    int beam_pass1 = 320;
    int beam_deep = 512;
    bool enable_joint_pairs = true;
    bool enable_neutral_hops = true;
    bool quiet = true;
};

struct WarmStats {
    bool valid = false;
    int init_ops = 0;
    int init_peak = 0;
    int best_ops = 0;
    int best_peak = 0;
    int passes = 0;
    int single_tested = 0;
    int single_wins = 0;
    int single_ops_saved = 0;
    int f3_wins = 0;
    int pair_tested = 0;
    int pair_wins = 0;
    int pair_ops_saved = 0;
    int hub_wins = 0;
    int peak_decomp_wins = 0;
    int neutral_hops = 0;
    uint64_t bloom_probes = 0;
    uint64_t bloom_hits = 0;
    uint64_t f3_verified = 0;
    double elapsed_sec = 0.0;
    std::vector<reg_sched::Instruction> best_program;
    std::string error;
};

namespace warm_detail {

struct TargetMask {
    uint64_t lo = 0;
    uint64_t hi = 0;

    inline bool empty() const noexcept { return lo == 0 && hi == 0; }
    inline bool operator==(const TargetMask& o) const noexcept { return lo == o.lo && hi == o.hi; }
    inline void set(int bit) noexcept {
        if (bit < 64) lo |= (uint64_t{1} << bit);
        else if (bit < 128) hi |= (uint64_t{1} << (bit - 64));
    }
    inline void or_with(const TargetMask& o) noexcept {
        lo |= o.lo;
        hi |= o.hi;
    }
    inline bool is_subset_of(const TargetMask& o) const noexcept {
        return ((lo & ~o.lo) == 0) && ((hi & ~o.hi) == 0);
    }
};

struct ProgConeInfo {
    std::vector<uint64_t> unique_targets;
    std::vector<RecipeStep> steps;
    std::vector<TargetMask> step_mask;
    std::vector<int> target_emit_step;  // first step producing target k (-1 if start)
    std::vector<int> target_excl_size;
};

// Exact register-level def-use cone analysis of a verified program.
// Guarantees that removing every step whose mask is a subset of S yields a 100% valid
// register-level sub-program computing all targets outside S!
inline ProgConeInfo analyze_program_cones(
    const PuzzleRecord& pz,
    const std::vector<reg_sched::Instruction>& prog) {
    ProgConeInfo info;
    info.unique_targets = pz.spec.targets;
    std::sort(info.unique_targets.begin(), info.unique_targets.end());
    info.unique_targets.erase(
        std::unique(info.unique_targets.begin(), info.unique_targets.end()),
        info.unique_targets.end());

    const int nt = static_cast<int>(info.unique_targets.size());
    const int n_ops = static_cast<int>(prog.size());
    const int n_regs = pz.spec.num_registers;

    FlatU64Map<int> t_map;
    t_map.reserve(static_cast<std::size_t>(nt) + 8);
    for (int k = 0; k < nt; ++k) {
        t_map.emplace_if_absent(info.unique_targets[static_cast<std::size_t>(k)], k);
    }

    info.steps.resize(static_cast<std::size_t>(n_ops));
    info.step_mask.assign(static_cast<std::size_t>(n_ops), TargetMask{});
    info.target_emit_step.assign(static_cast<std::size_t>(nt), -1);
    info.target_excl_size.assign(static_cast<std::size_t>(nt), 0);

    std::array<uint64_t, 64> reg_val{};
    std::array<int, 64> reg_def_step{};
    reg_def_step.fill(-1);

    std::vector<int> pred_a(static_cast<std::size_t>(n_ops), -1);
    std::vector<int> pred_b(static_cast<std::size_t>(n_ops), -1);
    std::vector<uint8_t> target_covered(static_cast<std::size_t>(nt), 0);

    for (std::size_t i = 0; i < pz.spec.starting_values.size(); ++i) {
        uint64_t v = pz.spec.starting_values[i];
        reg_val[i] = v;
        if (int* tk = t_map.find(v)) {
            target_covered[static_cast<std::size_t>(*tk)] = 1;
            info.target_emit_step[static_cast<std::size_t>(*tk)] = -1;
        }
    }

    for (int t = 0; t < n_ops; ++t) {
        const auto& ins = prog[static_cast<std::size_t>(t)];
        uint64_t a = reg_val[ins.i];
        uint64_t b = reg_val[ins.j];
        uint64_t v = 0;
        eval_op(ins.op, a, b, pz.spec.value_limit, v);
        info.steps[static_cast<std::size_t>(t)] = RecipeStep{v, a, b, ins.op};
        pred_a[static_cast<std::size_t>(t)] = reg_def_step[ins.i];
        pred_b[static_cast<std::size_t>(t)] = reg_def_step[ins.j];

        reg_val[ins.d] = v;
        reg_def_step[ins.d] = t;

        if (int* tk = t_map.find(v)) {
            int k = *tk;
            if (!target_covered[static_cast<std::size_t>(k)]) {
                target_covered[static_cast<std::size_t>(k)] = 1;
                info.target_emit_step[static_cast<std::size_t>(k)] = t;
                info.step_mask[static_cast<std::size_t>(t)].set(k);
            }
        }
    }

    // Backward propagation along exact register def-use edges
    for (int t = n_ops - 1; t >= 0; --t) {
        const TargetMask& m = info.step_mask[static_cast<std::size_t>(t)];
        if (m.empty()) continue;
        int pa = pred_a[static_cast<std::size_t>(t)];
        int pb = pred_b[static_cast<std::size_t>(t)];
        if (pa >= 0) info.step_mask[static_cast<std::size_t>(pa)].or_with(m);
        if (pb >= 0) info.step_mask[static_cast<std::size_t>(pb)].or_with(m);
    }

    (void)n_regs;
    for (int k = 0; k < nt; ++k) {
        TargetMask single;
        single.set(k);
        int cnt = 0;
        for (int t = 0; t < n_ops; ++t) {
            if (info.step_mask[static_cast<std::size_t>(t)] == single) ++cnt;
        }
        info.target_excl_size[static_cast<std::size_t>(k)] = cnt;
    }

    return info;
}

// Score how Horner-rich a pool of values is (prefers diverse 2..17b radices+residues, 18..32b mid, 33..60b high).
inline double score_horner_pool(const std::vector<uint64_t>& vals) noexcept {
    int b_low = 0, b_mid = 0, b_hi = 0;
    uint64_t bit_hist = 0;
    for (uint64_t v : vals) {
        int bl = bit_len(v);
        if (bl >= 1 && bl <= 63) bit_hist |= (uint64_t{1} << bl);
        if (bl <= 17) ++b_low;
        else if (bl <= 32) ++b_mid;
        else ++b_hi;
    }
    int distinct_bits = std::popcount(bit_hist);
    double s = 2.0 * static_cast<double>(std::min(b_low, 24)) +
               1.5 * static_cast<double>(std::min(b_mid, 14)) +
               0.8 * static_cast<double>(std::min(b_hi, 8)) +
               1.2 * static_cast<double>(distinct_bits);
    return s;
}

// Select up to `cap` (<= 44) Horner-optimal unique values from a candidate vector,
// always preserving any values in `must_keep` (e.g. starting_values).
inline std::vector<uint64_t> select_horner_subset(
    const std::vector<uint64_t>& cands,
    std::size_t cap,
    uint64_t value_limit,
    const std::vector<uint64_t>& must_keep = {}) {
    std::vector<uint64_t> uniq;
    uniq.reserve(cands.size() + must_keep.size());
    for (uint64_t v : cands) {
        if (v >= 1 && v <= value_limit) uniq.push_back(v);
    }
    for (uint64_t v : must_keep) {
        if (v >= 1 && v <= value_limit) uniq.push_back(v);
    }
    std::sort(uniq.begin(), uniq.end());
    uniq.erase(std::unique(uniq.begin(), uniq.end()), uniq.end());
    if (uniq.size() <= cap) return uniq;

    // Partition into 3 Horner bit-bands: [1..17], [18..32], [33..64]
    std::vector<uint64_t> b1, b2, b3;
    for (uint64_t v : uniq) {
        int bl = bit_len(v);
        if (bl <= 17) b1.push_back(v);
        else if (bl <= 32) b2.push_back(v);
        else b3.push_back(v);
    }

    auto pick_spread = [](const std::vector<uint64_t>& src, std::size_t k, std::vector<uint64_t>& dst) {
        if (src.size() <= k) {
            dst.insert(dst.end(), src.begin(), src.end());
            return;
        }
        if (k == 0) return;
        for (std::size_t i = 0; i < k; ++i) {
            std::size_t idx = (i * (src.size() - 1)) / std::max<std::size_t>(1, k - 1);
            dst.push_back(src[idx]);
        }
    };

    std::size_t q1 = std::min(b1.size(), (cap * 52) / 100);  // ~23 for cap=44
    std::size_t q2 = std::min(b2.size(), (cap * 32) / 100);  // ~14 for cap=44
    std::size_t q3 = std::min(b3.size(), cap - q1 - q2);     // ~7 for cap=44
    // Redistribute unused quota
    std::size_t rem = cap - (q1 + q2 + q3);
    if (rem > 0 && b1.size() > q1) {
        std::size_t add = std::min(rem, b1.size() - q1);
        q1 += add; rem -= add;
    }
    if (rem > 0 && b2.size() > q2) {
        std::size_t add = std::min(rem, b2.size() - q2);
        q2 += add; rem -= add;
    }
    if (rem > 0 && b3.size() > q3) {
        std::size_t add = std::min(rem, b3.size() - q3);
        q3 += add; rem -= add;
    }

    std::vector<uint64_t> out;
    out.reserve(cap + must_keep.size());
    for (uint64_t v : must_keep) {
        if (v >= 1 && v <= value_limit && out.size() < cap) out.push_back(v);
    }
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    std::size_t keep_n = out.size();
    std::size_t avail = (cap > keep_n) ? (cap - keep_n) : 0;
    if (avail > 0) {
        std::size_t a1 = (q1 * avail) / std::max<std::size_t>(1, cap);
        std::size_t a2 = (q2 * avail) / std::max<std::size_t>(1, cap);
        std::size_t a3 = avail - a1 - a2;
        pick_spread(b1, a1, out);
        pick_spread(b2, a2, out);
        pick_spread(b3, a3, out);
        std::sort(out.begin(), out.end());
        out.erase(std::unique(out.begin(), out.end()), out.end());
        if (out.size() > cap) out.resize(cap);
    }
    return out;
}

// Extract unique values present in a hardware RegFileSnapshot (prioritizing live + diverse).
inline std::vector<uint64_t> pool_from_snapshot(
    const RegFileSnapshot& snap,
    std::size_t cap,
    uint64_t value_limit) {
    std::vector<uint64_t> all_vals;
    all_vals.reserve(static_cast<std::size_t>(snap.num_regs));
    for (int r = 0; r < snap.num_regs; ++r) {
        if (snap.defined_mask & (uint64_t{1} << r)) {
            uint64_t v = snap.regs[static_cast<std::size_t>(r)];
            if (v >= 1 && v <= value_limit) all_vals.push_back(v);
        }
    }
    return select_horner_subset(all_vals, cap, value_limit);
}

// Find the richest safe splice position t_rich in rem_prog where popcount(live_in[t]) <= n_regs - 4.
inline std::size_t find_richest_cut(
    const reg_sched::PuzzleSpec& spec,
    const std::vector<reg_sched::Instruction>& rem_prog,
    const std::vector<uint64_t>& live_in) {
    const int max_live = std::max(1, spec.num_registers - 4);
    std::array<uint64_t, 64> regs{};
    uint64_t def_mask = 0;
    for (std::size_t i = 0; i < spec.starting_values.size(); ++i) {
        regs[i] = spec.starting_values[i];
        def_mask |= (uint64_t{1} << i);
    }

    std::size_t best_t = rem_prog.size();
    double best_score = -1.0;

    std::vector<uint64_t> tmp;
    tmp.reserve(static_cast<std::size_t>(spec.num_registers));

    const std::size_t m = rem_prog.size();
    const std::size_t stride = (m > 80) ? 2 : 1;

    for (std::size_t t = 0; t <= m; ++t) {
        if (t == m || (t % stride) == 0) {
            int live_cnt = (t < live_in.size()) ? std::popcount(live_in[t]) : 0;
            if (live_cnt <= max_live) {
                tmp.clear();
                for (int r = 0; r < spec.num_registers; ++r) {
                    if (def_mask & (uint64_t{1} << r)) {
                        tmp.push_back(regs[static_cast<std::size_t>(r)]);
                    }
                }
                std::sort(tmp.begin(), tmp.end());
                tmp.erase(std::unique(tmp.begin(), tmp.end()), tmp.end());
                double sc = score_horner_pool(tmp);
                // Slight preference for cuts with more free scratch regs
                sc += 0.15 * static_cast<double>(spec.num_registers - live_cnt);
                if (sc > best_score) {
                    best_score = sc;
                    best_t = t;
                }
            }
        }
        if (t < m) {
            const auto& ins = rem_prog[t];
            uint64_t v = 0;
            eval_op(ins.op, regs[ins.i], regs[ins.j], spec.value_limit, v);
            regs[ins.d] = v;
            def_mask |= (uint64_t{1} << ins.d);
        }
    }
    return best_t;
}

// Try to materialize a candidate chain for ripped target(s) using:
//   (1) Direct hardware-register in-place splice on rem_prog at t_pos (<0.02 ms),
//   (2) Fast Belady / reg_sched on rem_steps with chain spliced at t_pos.
inline SchedOutcome materialize_replacement(
    const PuzzleRecord& pz,
    const std::vector<reg_sched::Instruction>& rem_prog,
    const std::vector<RecipeStep>& rem_steps,
    const RegFileSnapshot* snap_opt,
    std::size_t t_pos,
    const std::vector<RecipeStep>& chain,
    uint64_t seed) {
    SchedOutcome best;

    if (snap_opt != nullptr) {
        SchedOutcome direct = try_direct_reg_splice(pz, rem_prog, *snap_opt, t_pos, chain);
        if (direct.valid) {
            best = std::move(direct);
        }
    }

    // Also try DAG splice + prune + fast Belady (and reg_sched if direct failed)
    std::vector<RecipeStep> combined;
    combined.reserve(rem_steps.size() + chain.size());
    if (snap_opt != nullptr && t_pos <= rem_steps.size()) {
        combined.insert(combined.end(), rem_steps.begin(),
                        rem_steps.begin() + static_cast<std::ptrdiff_t>(t_pos));
        combined.insert(combined.end(), chain.begin(), chain.end());
        combined.insert(combined.end(),
                        rem_steps.begin() + static_cast<std::ptrdiff_t>(t_pos), rem_steps.end());
    } else {
        combined.insert(combined.end(), rem_steps.begin(), rem_steps.end());
        combined.insert(combined.end(), chain.begin(), chain.end());
    }

    std::vector<RecipeStep> pruned = prune_recipe_dag(pz.spec, combined);
    SchedOutcome bel = fast_belady_allocate(pz, pruned);
    if (bel.valid) {
        if (!best.valid || bel.length < best.length ||
            (bel.length == best.length && bel.peak_live_regs < best.peak_live_regs)) {
            best = std::move(bel);
        }
    } else if (!best.valid) {
        SchedOutcome rs = schedule_and_verify_dag(pz, pruned, false, seed);
        if (rs.valid) {
            best = std::move(rs);
        }
    }

    return best;
}

}  // namespace warm_detail

inline WarmStats run_horner_warm(
    const PuzzleRecord& pz,
    const std::vector<reg_sched::Instruction>& init_prog,
    const WarmOptions& opts = WarmOptions{}) {
    using Clock = std::chrono::steady_clock;
    const auto t_start = Clock::now();
    auto elapsed_sec = [&]() -> double {
        return std::chrono::duration<double>(Clock::now() - t_start).count();
    };

    WarmStats st;
    DualVerifyOutcome init_dv = strict_verify_program(pz, init_prog);
    if (!init_dv.valid) {
        st.error = "Invalid warm-start program: " + init_dv.error;
        return st;
    }

    st.valid = true;
    st.init_ops = init_dv.length;
    st.init_peak = init_dv.peak_live_regs;
    st.best_ops = init_dv.length;
    st.best_peak = init_dv.peak_live_regs;
    st.best_program = init_prog;

    std::vector<reg_sched::Instruction> cur_prog = init_prog;
    int cur_ops = init_dv.length;
    int cur_peak = init_dv.peak_live_regs;

    std::mt19937_64 rng(splitmix64(opts.seed ^ fnv1a_hash(pz.id)));
    const std::size_t pool_cap = static_cast<std::size_t>(std::max(8, pz.spec.num_registers - 4));

    auto try_commit_candidate = [&](const SchedOutcome& cand, bool allow_neutral,
                                    bool is_f3, bool is_pair, bool is_hub) -> bool {
        if (!cand.valid) return false;
        bool strict_better = (cand.length < cur_ops);
        bool peak_better = (cand.length == cur_ops && cand.peak_live_regs < cur_peak);
        bool neutral = (allow_neutral && cand.length == cur_ops && cand.peak_live_regs <= cur_peak);
        if (!strict_better && !peak_better && !neutral) return false;

        int saved = cur_ops - cand.length;
        cur_prog = cand.program;
        cur_ops = cand.length;
        cur_peak = cand.peak_live_regs;

        if (strict_better) {
            if (is_pair) {
                ++st.pair_wins;
                st.pair_ops_saved += saved;
                if (is_hub) ++st.hub_wins;
            } else {
                ++st.single_wins;
                st.single_ops_saved += saved;
                if (is_f3) ++st.f3_wins;
            }
        } else if (peak_better) {
            ++st.peak_decomp_wins;
        } else {
            ++st.neutral_hops;
        }

        if (cur_ops < st.best_ops || (cur_ops == st.best_ops && cur_peak < st.best_peak)) {
            st.best_ops = cur_ops;
            st.best_peak = cur_peak;
            st.best_program = cur_prog;
        }
        return strict_better || peak_better;
    };

    ForwardOracle oracle_fast;
    ForwardOracle oracle_f3;

    int no_improve_passes = 0;

    for (int pass = 0; elapsed_sec() < opts.time_budget_sec * 0.96 && no_improve_passes < 3; ++pass) {
        ++st.passes;
        int pass_start_ops = st.best_ops;
        int pass_start_peak = st.best_peak;

        const bool deep_pass = (pass >= 1);
        const int beam_w = deep_pass ? opts.beam_deep : opts.beam_pass1;

        // ====================================================================
        // Phase A: Single-Target Exclusive Cone Rip & Multi-Stage Horner MITM
        // ====================================================================
        auto cones = warm_detail::analyze_program_cones(pz, cur_prog);
        const int nt = static_cast<int>(cones.unique_targets.size());

        std::vector<int> order(static_cast<std::size_t>(nt));
        for (int k = 0; k < nt; ++k) order[static_cast<std::size_t>(k)] = k;
        std::sort(order.begin(), order.end(), [&](int a, int b) {
            int ea = cones.target_excl_size[static_cast<std::size_t>(a)];
            int eb = cones.target_excl_size[static_cast<std::size_t>(b)];
            if (ea != eb) return ea > eb;
            return cones.unique_targets[static_cast<std::size_t>(a)] >
                   cones.unique_targets[static_cast<std::size_t>(b)];
        });

        for (int k : order) {
            if (elapsed_sec() >= opts.time_budget_sec * 0.95) break;

            // Recompute cones if program changed (fast O(L))
            const int excl_sz = cones.target_excl_size[static_cast<std::size_t>(k)];
            const uint64_t target_val = cones.unique_targets[static_cast<std::size_t>(k)];
            if (excl_sz <= 1) continue;

            ++st.single_tested;

            warm_detail::TargetMask single_mask;
            single_mask.set(k);

            std::vector<reg_sched::Instruction> rem_prog;
            std::vector<RecipeStep> rem_steps;
            rem_prog.reserve(cur_prog.size());
            rem_steps.reserve(cur_prog.size());

            std::size_t t_emit_rem = 0;
            const int orig_emit = cones.target_emit_step[static_cast<std::size_t>(k)];
            for (std::size_t t = 0; t < cur_prog.size(); ++t) {
                if (cones.step_mask[t] == single_mask) continue;
                if (static_cast<int>(t) < orig_emit) ++t_emit_rem;
                rem_prog.push_back(cur_prog[t]);
                rem_steps.push_back(cones.steps[t]);
            }

            const std::vector<uint64_t> live_in = compute_reg_live_in(rem_prog);
            const std::size_t t_end = rem_prog.size();
            const std::size_t t_rich = warm_detail::find_richest_cut(pz.spec, rem_prog, live_in);

            struct PoolCand {
                std::size_t t_pos = 0;
                bool has_snap = false;
                RegFileSnapshot snap;
                std::vector<uint64_t> pool;
                double richness = 0.0;
            };

            std::vector<PoolCand> pools;
            pools.reserve(4);

            auto add_snap_pool = [&](std::size_t t_pos) {
                for (const auto& ex : pools) {
                    if (ex.has_snap && ex.t_pos == t_pos) return;
                }
                RegFileSnapshot sn = snapshot_reg_file(pz.spec, rem_prog, live_in, t_pos);
                int live_cnt = std::popcount(sn.live_mask);
                if (live_cnt > pz.spec.num_registers - 3) return;
                std::vector<uint64_t> p = warm_detail::pool_from_snapshot(sn, pool_cap, pz.spec.value_limit);
                if (p.size() < 2) return;
                double sc = warm_detail::score_horner_pool(p);
                pools.push_back(PoolCand{t_pos, true, sn, std::move(p), sc});
            };

            // (a) Exact emission-point pool P_emit, (b) Prefix-end pool P_end, (c) Richest cut P_rich
            add_snap_pool(t_emit_rem);
            add_snap_pool(t_end);
            add_snap_pool(t_rich);
            if (pz.spec.starting_values.size() >= 4) {
                add_snap_pool(0);
            }

            // (d) Global V_rem top-44 pool (preserving starting_values, scheduled via reg_sched if it wins)
            if (excl_sz >= 4) {
                std::vector<uint64_t> all_v;
                all_v.reserve(pz.spec.starting_values.size() + rem_steps.size());
                for (uint64_t sv : pz.spec.starting_values) all_v.push_back(sv);
                for (const auto& rs : rem_steps) all_v.push_back(rs.val);
                std::vector<uint64_t> p_glob = warm_detail::select_horner_subset(
                    all_v, pool_cap, pz.spec.value_limit, pz.spec.starting_values);
                if (p_glob.size() >= 2) {
                    double sc = warm_detail::score_horner_pool(p_glob);
                    pools.push_back(PoolCand{t_end, false, RegFileSnapshot{}, std::move(p_glob), sc});
                }
            }

            if (pools.empty()) continue;

            // Allow tie when peak is high (decompression) or neutral diversity on pass >= 1
            const bool allow_tie = (cur_peak >= pz.spec.num_registers - 1) ||
                                   (deep_pass && opts.enable_neutral_hops && (rng() % 3 == 0));
            const int raw_cutoff = allow_tie ? excl_sz : (excl_sz - 1);
            const int cutoff = std::min(raw_cutoff, 10);
            if (cutoff < 1) continue;

            bool committed = false;

            // Tier 1: Ultra-fast F0..F2 pass across ALL candidate pools (~3 ms each!)
            OracleBuildOptions fast_opts;
            fast_opts.build_f2 = true;
            fast_opts.build_f3 = false;

            HornerSearchOptions hs_opts;
            hs_opts.max_ops = cutoff;
            hs_opts.max_b_cost = std::min(6, cutoff);
            hs_opts.max_depth = (bit_len(target_val) >= 45) ? 4 : 3;
            hs_opts.beam_width = beam_w;
            hs_opts.allow_f1_mults = true;
            hs_opts.allow_f1_m_f1_r = (excl_sz >= 5);
            hs_opts.allow_div_dual = true;
            hs_opts.stop_at_first_hit = false;

            int best_cand_ops = cur_ops + 1;
            int best_cand_peak = 99;
            SchedOutcome best_outcome;
            bool best_is_f3 = false;

            for (const auto& pc : pools) {
                if (elapsed_sec() >= opts.time_budget_sec * 0.95) break;
                oracle_fast.build(pc.pool, pz.spec.value_limit, fast_opts);
                hs_opts.max_ops = std::min(cutoff, best_cand_ops - cur_ops + excl_sz);
                if (hs_opts.max_ops < 1) break;

                auto res = backward_horner_search(oracle_fast, target_val, hs_opts);
                if (res.found) {
                    SchedOutcome cand = warm_detail::materialize_replacement(
                        pz, rem_prog, rem_steps,
                        pc.has_snap ? &pc.snap : nullptr,
                        pc.t_pos, res.best.steps, rng());
                    if (cand.valid) {
                        if (cand.length < best_cand_ops ||
                            (cand.length == best_cand_ops && cand.peak_live_regs < best_cand_peak)) {
                            best_cand_ops = cand.length;
                            best_cand_peak = cand.peak_live_regs;
                            best_outcome = std::move(cand);
                            best_is_f3 = false;
                        }
                    }
                }
            }

            // Tier 2: Full B1..B5 intersect F0..F3 (Blocked Bloom + Exact Witness Resolver!)
            // Run on the richest snapshot pool (and second-best on deep passes) when excl_sz >= 4!
            if (excl_sz >= 4 && elapsed_sec() < opts.time_budget_sec * 0.92) {
                // Sort pool indices by richness descending (preferring snap-backed pools)
                std::vector<std::size_t> pidx(pools.size());
                for (std::size_t i = 0; i < pools.size(); ++i) pidx[i] = i;
                std::sort(pidx.begin(), pidx.end(), [&](std::size_t a, std::size_t b) {
                    double sa = pools[a].richness + (pools[a].has_snap ? 4.0 : 0.0);
                    double sb = pools[b].richness + (pools[b].has_snap ? 4.0 : 0.0);
                    return sa > sb;
                });

                int f3_pools_to_try = deep_pass ? std::min<int>(2, static_cast<int>(pidx.size())) : 1;
                OracleBuildOptions f3_opts;
                f3_opts.build_f2 = true;
                f3_opts.build_f3 = true;
                f3_opts.bloom_log2_blocks = deep_pass ? std::min<uint32_t>(21, opts.f3_log2_blocks + 1)
                                                      : opts.f3_log2_blocks;
                f3_opts.f3_threads = opts.f3_threads;

                for (int pi = 0; pi < f3_pools_to_try; ++pi) {
                    if (elapsed_sec() >= opts.time_budget_sec * 0.93) break;
                    const auto& pc = pools[pidx[static_cast<std::size_t>(pi)]];

                    // Only worth searching for strictly better than best_cand_ops (or tie if not yet found)
                    int cur_target_cutoff = (best_cand_ops < cur_ops)
                                                ? (excl_sz - (cur_ops - best_cand_ops) - 1)
                                                : cutoff;
                    if (cur_target_cutoff < 3) break;

                    oracle_f3.build(pc.pool, pz.spec.value_limit, f3_opts);
                    hs_opts.max_ops = cur_target_cutoff;
                    hs_opts.max_b_cost = std::min(6, cur_target_cutoff);

                    auto res = backward_horner_search(oracle_f3, target_val, hs_opts);
                    st.bloom_probes += res.bloom_probes;
                    st.bloom_hits += res.bloom_hits;
                    st.f3_verified += res.f3_verified;

                    if (res.found) {
                        SchedOutcome cand = warm_detail::materialize_replacement(
                            pz, rem_prog, rem_steps,
                            pc.has_snap ? &pc.snap : nullptr,
                            pc.t_pos, res.best.steps, rng());
                        if (cand.valid) {
                            if (cand.length < best_cand_ops ||
                                (cand.length == best_cand_ops && cand.peak_live_regs < best_cand_peak)) {
                                best_cand_ops = cand.length;
                                best_cand_peak = cand.peak_live_regs;
                                best_outcome = std::move(cand);
                                best_is_f3 = (res.best.f_cost == 3);
                            }
                        }
                    }
                }
            }

            if (best_outcome.valid) {
                bool allow_n = (deep_pass && opts.enable_neutral_hops && best_cand_ops == cur_ops &&
                                best_cand_peak <= cur_peak);
                if (try_commit_candidate(best_outcome, allow_n, best_is_f3, false, false)) {
                    committed = true;
                }
            }

            if (committed) {
                cones = warm_detail::analyze_program_cones(pz, cur_prog);
            }
        }

        // ====================================================================
        // Phase B: 2-Target Joint Horner Sharing & B(T_u) intersect B(T_v) Hubs
        // ====================================================================
        if (opts.enable_joint_pairs && elapsed_sec() < opts.time_budget_sec * 0.90) {
            cones = warm_detail::analyze_program_cones(pz, cur_prog);
            const int nt2 = static_cast<int>(cones.unique_targets.size());

            struct PairCand {
                int u = 0;
                int v = 0;
                int joint_excl = 0;
                int shared = 0;
                int score = 0;
            };

            std::vector<PairCand> pairs;
            pairs.reserve(static_cast<std::size_t>(nt2 * nt2 / 2));

            for (int u = 0; u < nt2; ++u) {
                for (int v = u + 1; v < nt2; ++v) {
                    warm_detail::TargetMask pair_mask;
                    pair_mask.set(u);
                    pair_mask.set(v);
                    int jcnt = 0;
                    for (std::size_t t = 0; t < cur_prog.size(); ++t) {
                        if (!cones.step_mask[t].empty() && cones.step_mask[t].is_subset_of(pair_mask)) {
                            ++jcnt;
                        }
                    }
                    int sh = jcnt - cones.target_excl_size[static_cast<std::size_t>(u)] -
                             cones.target_excl_size[static_cast<std::size_t>(v)];
                    if (jcnt >= 7 || sh >= 2) {
                        int sc = jcnt * 2 + sh * 5;
                        pairs.push_back(PairCand{u, v, jcnt, sh, sc});
                    }
                }
            }

            std::sort(pairs.begin(), pairs.end(), [](const PairCand& a, const PairCand& b) {
                return a.score > b.score;
            });

            const int max_pairs = std::min<int>(static_cast<int>(pairs.size()), deep_pass ? 18 : 12);
            for (int pi = 0; pi < max_pairs; ++pi) {
                if (elapsed_sec() >= opts.time_budget_sec * 0.93) break;
                const int u = pairs[static_cast<std::size_t>(pi)].u;
                const int v = pairs[static_cast<std::size_t>(pi)].v;
                if (u >= static_cast<int>(cones.unique_targets.size()) ||
                    v >= static_cast<int>(cones.unique_targets.size())) continue;

                warm_detail::TargetMask pair_mask;
                pair_mask.set(u);
                pair_mask.set(v);

                std::vector<reg_sched::Instruction> rem_prog;
                std::vector<RecipeStep> rem_steps;
                int jcnt = 0;
                for (std::size_t t = 0; t < cur_prog.size(); ++t) {
                    if (!cones.step_mask[t].empty() && cones.step_mask[t].is_subset_of(pair_mask)) {
                        ++jcnt;
                        continue;
                    }
                    rem_prog.push_back(cur_prog[t]);
                    rem_steps.push_back(cones.steps[t]);
                }
                if (jcnt < 6) continue;
                ++st.pair_tested;

                const uint64_t tu = cones.unique_targets[static_cast<std::size_t>(u)];
                const uint64_t tv = cones.unique_targets[static_cast<std::size_t>(v)];
                const std::vector<uint64_t> live_in = compute_reg_live_in(rem_prog);
                const std::size_t t_rich = warm_detail::find_richest_cut(pz.spec, rem_prog, live_in);
                RegFileSnapshot snap = snapshot_reg_file(pz.spec, rem_prog, live_in, t_rich);
                std::vector<uint64_t> pool = warm_detail::pool_from_snapshot(snap, pool_cap, pz.spec.value_limit);
                if (pool.size() < 2) continue;

                // Build F0..F2 + fast F3 for the joint pool
                OracleBuildOptions p_opts;
                p_opts.build_f2 = true;
                p_opts.build_f3 = (jcnt >= 10);
                p_opts.bloom_log2_blocks = opts.f3_log2_blocks;
                p_opts.f3_threads = opts.f3_threads;
                oracle_f3.build(pool, pz.spec.value_limit, p_opts);

                bool pair_improved = false;

                // Strategy 1: Sequential chain C_u + augmented pool P U C_u -> C_v (try both orders!)
                for (int ord = 0; ord < 2 && !pair_improved; ++ord) {
                    if (elapsed_sec() >= opts.time_budget_sec * 0.95) break;
                    uint64_t t1 = (ord == 0) ? tu : tv;
                    uint64_t t2 = (ord == 0) ? tv : tu;

                    HornerSearchOptions hs1;
                    hs1.max_ops = std::min(9, jcnt - 2);
                    hs1.max_b_cost = 5;
                    hs1.max_depth = 3;
                    hs1.beam_width = 256;
                    hs1.max_alt_chains = 3;
                    auto r1 = backward_horner_search(oracle_f3, t1, hs1);
                    st.bloom_probes += r1.bloom_probes;
                    st.bloom_hits += r1.bloom_hits;
                    st.f3_verified += r1.f3_verified;
                    if (!r1.found) continue;

                    std::vector<HornerChain> cands1 = r1.alts;
                    if (cands1.empty()) cands1.push_back(r1.best);

                    for (const auto& c1 : cands1) {
                        int rem_budget = jcnt - c1.ops - 1;
                        if (rem_budget < 1) continue;

                        std::vector<uint64_t> aug_pool = pool;
                        for (const auto& step : c1.steps) aug_pool.push_back(step.val);
                        OracleBuildOptions aug_opts;
                        aug_opts.build_f2 = true;
                        aug_opts.build_f3 = false;
                        oracle_fast.build(aug_pool, pz.spec.value_limit, aug_opts);

                        HornerSearchOptions hs2;
                        hs2.max_ops = rem_budget;
                        hs2.max_b_cost = std::min(5, rem_budget);
                        hs2.max_depth = 3;
                        hs2.beam_width = 256;
                        auto r2 = backward_horner_search(oracle_fast, t2, hs2);
                        if (!r2.found) continue;

                        std::vector<RecipeStep> joint_chain = c1.steps;
                        joint_chain.insert(joint_chain.end(), r2.best.steps.begin(), r2.best.steps.end());
                        SchedOutcome cand = warm_detail::materialize_replacement(
                            pz, rem_prog, rem_steps, &snap, t_rich, joint_chain, rng());
                        if (cand.valid && cand.length < cur_ops) {
                            if (try_commit_candidate(cand, false, false, true, false)) {
                                pair_improved = true;
                                cones = warm_detail::analyze_program_cones(pz, cur_prog);
                                break;
                            }
                        }
                    }
                }

                // Strategy 2: Backward-Backward Shared Horner Hub B(T_u) intersect B(T_v)
                if (!pair_improved && elapsed_sec() < opts.time_budget_sec * 0.92) {
                    BackFrontier bfu = collect_backward_frontier(oracle_f3, tu, 4, 140);
                    BackFrontier bfv = collect_backward_frontier(oracle_f3, tv, 4, 140);

                    struct SharedHub {
                        uint64_t mid = 0;
                        int sidu = -1;
                        int sidv = -1;
                        int bu = 0;
                        int bv = 0;
                        double est = 0.0;
                    };
                    std::vector<SharedHub> hubs;
                    bfu.val_to_sid.for_each([&](uint64_t x, int sidu) {
                        if (x == tu || x == tv) return;
                        if (const int* sidv = bfv.val_to_sid.find(x)) {
                            int bu = bfu.arena[static_cast<std::size_t>(sidu)].b_cost;
                            int bv = bfv.arena[static_cast<std::size_t>(*sidv)].b_cost;
                            if (bu + bv < jcnt) {
                                double est = static_cast<double>(bu + bv) +
                                             static_cast<double>(bit_len(x)) / 8.5;
                                hubs.push_back(SharedHub{x, sidu, *sidv, bu, bv, est});
                            }
                        }
                    });
                    std::sort(hubs.begin(), hubs.end(),
                              [](const SharedHub& a, const SharedHub& b) { return a.est < b.est; });

                    const int max_hubs = std::min<int>(static_cast<int>(hubs.size()), 6);
                    for (int hi = 0; hi < max_hubs && !pair_improved; ++hi) {
                        const auto& h = hubs[static_cast<std::size_t>(hi)];
                        int mid_budget = jcnt - h.bu - h.bv - 1;
                        if (mid_budget < 0) continue;

                        HornerSearchOptions hsm;
                        hsm.max_ops = mid_budget;
                        hsm.max_b_cost = std::min(5, mid_budget);
                        hsm.max_depth = 3;
                        hsm.beam_width = 256;
                        auto rm = backward_horner_search(oracle_f3, h.mid, hsm);
                        st.bloom_probes += rm.bloom_probes;
                        st.bloom_hits += rm.bloom_hits;
                        st.f3_verified += rm.f3_verified;
                        if (!rm.found) continue;

                        // Reconstruct mid -> tu and mid -> tv
                        std::vector<RecipeStep> chain_u, chain_v;
                        if (!detail::reconstruct_from_back_node(oracle_f3, bfu.arena, h.sidu, tu, rm.best.steps, chain_u)) {
                            continue;
                        }
                        if (!detail::reconstruct_from_back_node(oracle_f3, bfv.arena, h.sidv, tv, rm.best.steps, chain_v)) {
                            continue;
                        }

                        std::vector<RecipeStep> joint_chain = chain_u;
                        joint_chain.insert(joint_chain.end(), chain_v.begin(), chain_v.end());
                        SchedOutcome cand = warm_detail::materialize_replacement(
                            pz, rem_prog, rem_steps, &snap, t_rich, joint_chain, rng());
                        if (cand.valid && cand.length < cur_ops) {
                            if (try_commit_candidate(cand, false, false, true, true)) {
                                pair_improved = true;
                                cones = warm_detail::analyze_program_cones(pz, cur_prog);
                                break;
                            }
                        }
                    }
                }
            }
        }

        if (st.best_ops < pass_start_ops ||
            (st.best_ops == pass_start_ops && st.best_peak < pass_start_peak)) {
            no_improve_passes = 0;
        } else {
            ++no_improve_passes;
        }
    }

    st.elapsed_sec = elapsed_sec();
    return st;
}

}  // namespace horner_mitm
