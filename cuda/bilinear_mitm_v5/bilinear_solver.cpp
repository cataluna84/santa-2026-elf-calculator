#include "bilinear_solver.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <unordered_map>
#include <unordered_set>

#include "ssa_sched.hpp"

namespace bilinear_mitm {

namespace {

using Clock = std::chrono::steady_clock;

inline double sec_since(Clock::time_point t0) {
    return std::chrono::duration<double>(Clock::now() - t0).count();
}

struct Rng64 {
    uint64_t s;
    explicit Rng64(uint64_t seed) : s(seed ? seed : 0x9e3779b97f4a7c15ULL) {}
    uint64_t next() {
        s = splitmix64(s);
        return s;
    }
    double uniform() {
        return static_cast<double>(next() >> 11) * (1.0 / 9007199254740992.0);
    }
    int randint(int lo, int hi) {
        if (hi <= lo) return lo;
        return lo + static_cast<int>(next() % static_cast<uint64_t>(hi - lo + 1));
    }
};

void accumulate_build_stats(PuzzleReport& rep, const BankBuildStats& bst, uint8_t window_kind = WIN_FULL) {
    ++rep.gpu_bank_builds;
    rep.total_build_ms += bst.total_ms;
    if (bst.bloom_tier == 3) {
        ++rep.d3_bank_builds;
        if (window_kind != WIN_FULL) ++rep.windowed_d3_builds;
    } else if (bst.bloom_tier == 2) {
        ++rep.d2_bank_builds;
    }
}

void accumulate_query_stats(PuzzleReport& rep, const QueryStats& qst) {
    ++rep.gpu_target_queries;
    rep.total_query_ms += qst.total_ms;
    rep.total_k0_ms += qst.k0_ms;
    rep.total_k1_ms += qst.k1_ms;
    rep.total_k2_ms += qst.k2_ms;
    rep.total_k3_ms += qst.k3_ms;
    rep.total_k4_ms += qst.k4_ms;
    rep.total_k5_ms += qst.k5_ms;
    rep.total_ediv_k5_ms += qst.ediv_k5_ms;
    rep.total_k6_ms += qst.k6_ms;
    rep.total_k7_ms += qst.k7_ms;
    rep.total_k8_ms += qst.k8_ms;
    rep.total_k9_ms += qst.k9_ms;
    rep.total_k10_ms += qst.k10_ms;
    rep.total_cpu_verify_ms += qst.cpu_verify_ms;
    rep.total_d3_bloom_cands += qst.d3_bloom_candidates;
    rep.total_d3_false_pos += qst.d3_false_positives;
    rep.total_verified_hits += qst.verified_hits;
    rep.total_pollard_factors += qst.pollard_factors_run;
    rep.total_pollard_pairs += qst.pollard_pairs_probed;
    rep.total_k9_peels_found += qst.k9_peels_found;
    rep.total_k10_div_goals += qst.k10_div_goals;
    rep.k5_stream_hits += qst.k5_stream_hits;
    rep.ediv_k5_goals += qst.ediv_k5_goals;
    rep.ediv_k5_hits += qst.ediv_k5_hits;
    for (int k = 0; k < kNumKernels; ++k) rep.hits_by_kernel[k] += static_cast<int>(qst.hits_by_kernel[k]);
}

void record_win_meta(PuzzleReport& rep, const VerifiedBilinearCandidate& cand, int ops_saved = 0) {
    if (cand.kernel_id < kNumKernels) {
        ++rep.wins_by_kernel[cand.kernel_id];
        if (ops_saved > 0) rep.ops_saved_by_kernel[cand.kernel_id] += ops_saved;
    }
    if (cand.r_src < kNumReportedRsrc) ++rep.wins_by_rsrc[cand.r_src];
    int c = std::min<int>(15, cand.net_ops);
    ++rep.wins_by_ops[c];
    if (cand.shared_d1_saved > 0) ++rep.shared_d1_wins;
    if (cand.r_src == 2 || cand.r_src == 3) {
        ++rep.d3_bloom_wins;
        if (ops_saved > 0) rep.d3_bloom_ops_saved += ops_saved;
    }
    if (cand.window_kind != WIN_FULL && cand.window_kind < kNumWindowKinds) {
        ++rep.windowed_d3_wins;
        ++rep.windowed_d3_wins_by_kind[cand.window_kind];
        if (ops_saved > 0) rep.windowed_d3_ops_saved += ops_saved;
    }
    if (cand.used_exact_div_scale || cand.kernel_id == KERN_EXACT_DIV_SCALE) {
        ++rep.exact_div_scale_wins;
        if (ops_saved > 0) rep.exact_div_scale_ops_saved += ops_saved;
    }
    if (cand.k5_subkind == K5_SUB_STREAM) {
        ++rep.k5_stream_wins;
        if (ops_saved > 0) rep.k5_stream_ops_saved += ops_saved;
    } else if (cand.k5_subkind == K5_SUB_EDIV) {
        ++rep.ediv_k5_wins;
        if (ops_saved > 0) rep.ediv_k5_ops_saved += ops_saved;
    }
}

void record_soft_res(
    PuzzleReport& rep,
    const SoftRegCapResult& sr,
    bool committed,
    int ops_saved,
    bool was_decomp) {
    if (sr.attempted) ++rep.soft_reg_cap_attempts;
    if (!sr.succeeded || !committed) return;
    if (ops_saved > 0) {
        ++rep.soft_reg_cap_wins;
        rep.soft_reg_cap_ops_saved += ops_saved;
    } else if (was_decomp) {
        ++rep.soft_reg_cap_decomps;
    }
    if (sr.rescue_kind == 1) ++rep.soft_reg_cap_topo_wins;
    else if (sr.rescue_kind == 2) ++rep.soft_reg_cap_remat_wins;
    else if (sr.rescue_kind == 3) ++rep.soft_reg_cap_regsched_wins;
}

uint64_t hash_vec(const std::vector<uint64_t>& v) {
    uint64_t h = 0x517cc1b727220a95ULL ^ static_cast<uint64_t>(v.size());
    for (uint64_t x : v) h = splitmix64(h ^ x);
    return h;
}

// Build a target-scale-focused <= 64 subset from K_kept (emphasizing small, b/4, b/2, and 3b/4 scales for target T)
std::vector<uint64_t> build_scale_focused_pool(
    const santa2026::Puzzle& puzzle,
    const std::vector<uint64_t>& K_kept_sorted,
    uint64_t target_val,
    int cap = 64) {
    if (static_cast<int>(K_kept_sorted.size()) <= cap) return K_kept_sorted;

    int tb = std::max(8, bit_length_u64(target_val));
    int b_half = tb / 2;
    int b_qtr = tb / 4;
    int b_3q = (3 * tb) / 4;

    struct Scored { double score; uint64_t v; };
    std::vector<Scored> items;
    items.reserve(K_kept_sorted.size());
    std::unordered_set<uint64_t> starts;
    for (int64_t sv : puzzle.starting_values) starts.insert(static_cast<uint64_t>(sv));

    for (uint64_t v : K_kept_sorted) {
        int b = bit_length_u64(v);
        double sc = 0.0;
        if (starts.count(v)) sc += 100.0;
        if (v <= 64ULL) sc += 8.0;
        sc += std::max(0.0, 12.0 - 2.0 * std::abs(b - b_half));
        sc += std::max(0.0, 8.0 - 2.0 * std::abs(b - b_qtr));
        sc += std::max(0.0, 6.0 - 1.5 * std::abs(b - b_3q));
        if ((v & 1ULL) != 0ULL) sc += 0.5;
        items.push_back(Scored{sc, v});
    }
    std::sort(items.begin(), items.end(), [](const Scored& a, const Scored& b) {
        if (a.score != b.score) return a.score > b.score;
        return a.v < b.v;
    });

    std::vector<uint64_t> out;
    out.reserve(static_cast<size_t>(cap));
    for (int i = 0; i < cap && i < static_cast<int>(items.size()); ++i) {
        out.push_back(items[i].v);
    }
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    return out;
}

// Build a clean-room ceiling-safe fallback seed when neither warm-start nor cold-start exists
std::vector<santa2026::Instruction> build_ceiling_safe_horner_fallback(
    const santa2026::Puzzle& puzzle) {
    const uint64_t L = static_cast<uint64_t>(puzzle.value_limit);
    std::vector<santa2026::Instruction> prog;
    int reg_one = -1;
    for (size_t i = 0; i < puzzle.starting_values.size(); ++i) {
        if (puzzle.starting_values[i] == 1) { reg_one = static_cast<int>(i); break; }
    }
    int r_acc = static_cast<int>(puzzle.starting_values.size());
    if (r_acc >= puzzle.registers) r_acc = puzzle.registers - 1;
    if (reg_one < 0) {
        reg_one = r_acc;
        prog.push_back(santa2026::Instruction{'/', 0, 0, reg_one});
        r_acc = (reg_one + 1 < puzzle.registers) ? (reg_one + 1) : 0;
    }
    int r_tmp = (r_acc + 1 < puzzle.registers && r_acc + 1 != reg_one) ? (r_acc + 1)
                : ((reg_one == 0) ? 1 : 0);
    if (r_tmp == r_acc) r_tmp = (r_acc + 1) % puzzle.registers;

    std::unordered_set<uint64_t> done;
    for (int64_t s : puzzle.starting_values) done.insert(static_cast<uint64_t>(s));
    done.insert(1ULL);

    for (int64_t ts : puzzle.targets) {
        uint64_t t = static_cast<uint64_t>(ts);
        if (done.count(t) || t > L) continue;
        int msb = bit_length_u64(t) - 1;
        // Start from 1 in reg_one
        int cur_reg = reg_one;
        for (int b = msb - 1; b >= 0; --b) {
            prog.push_back(santa2026::Instruction{'+', cur_reg, cur_reg, r_acc});
            cur_reg = r_acc;
            if ((t >> b) & 1ULL) {
                prog.push_back(santa2026::Instruction{'+', r_acc, reg_one, r_acc});
            }
        }
        done.insert(t);
    }
    return prog;
}

// ============================================================================
// Mode 1: Warm-Start Lateral Bilinear Re-Synthesis (+ 2-Target Joint)
// ============================================================================

void run_warm_start_lateral(
    const santa2026::Puzzle& puzzle,
    const std::vector<santa2026::Instruction>& init_prog,
    GpuBilinearOracle& oracle,
    const SolverOptions& opts,
    double time_budget_sec,
    PuzzleReport& rep,
    std::vector<santa2026::Instruction>& best_prog) {
    auto t0 = Clock::now();
    const uint64_t L = static_cast<uint64_t>(puzzle.value_limit);
    Rng64 rng(opts.seed ^ 0xabcdef0123456789ULL);

    const int R = puzzle.registers;
    std::vector<santa2026::Instruction> curr_prog = prune_dead_ops(puzzle, init_prog);
    {
        auto vr = santa2026::verify_program(puzzle, curr_prog, false);
        if (!vr.valid) curr_prog = init_prog;
    }

    int curr_peak = 999, curr_at_peak = 999999, curr_near_peak = 999999;
    compute_prog_pressure(puzzle, curr_prog, curr_peak, curr_at_peak, curr_near_peak);

    int best_peak = 999, best_at_peak = 999999, best_near_peak = 999999;
    if (!best_prog.empty()) {
        compute_prog_pressure(puzzle, best_prog, best_peak, best_at_peak, best_near_peak);
    }

    auto is_strictly_lower_pressure = [](int pk_n, int apk_n, int npk_n,
                                         int pk_o, int apk_o, int npk_o) -> bool {
        if (pk_n != pk_o) return pk_n < pk_o;
        if (npk_n != npk_o) return npk_n < npk_o;
        return apk_n < apk_o;
    };

    auto is_better_best = [&](size_t len_n, int pk_n, int apk_n, int npk_n) -> bool {
        if (best_prog.empty()) return true;
        if (len_n < best_prog.size()) return true;
        if (opts.enable_peak_decomp && len_n == best_prog.size()) {
            return is_strictly_lower_pressure(pk_n, apk_n, npk_n, best_peak, best_at_peak, best_near_peak);
        }
        return false;
    };

    if (is_better_best(curr_prog.size(), curr_peak, curr_at_peak, curr_near_peak)) {
        best_prog = curr_prog;
        best_peak = curr_peak;
        best_at_peak = curr_at_peak;
        best_near_peak = curr_near_peak;
    }

    const int d3_wcap = std::clamp(opts.d3_window_cap, 40, 64);
    SoftRegCapConfig soft_cfg{};
    soft_cfg.enable = opts.enable_soft_reg_cap;
    soft_cfg.soft_cap = std::max(R, opts.soft_reg_cap);
    soft_cfg.beam_width = std::max(4, opts.soft_beam_width);
    soft_cfg.allow_reg_sched_fallback = true;

    uint64_t last_bank_hash = 0ULL;
    auto ensure_bank = [&](const std::vector<uint64_t>& K_sorted,
                           const std::vector<uint64_t>& prefetch_targets = {},
                           uint8_t window_kind = WIN_FULL) {
        uint64_t h = hash_vec(K_sorted);
        if (h == last_bank_hash && !oracle.host_K().empty()) return;
        auto bst = oracle.build_bank(K_sorted, L, prefetch_targets, window_kind);
        accumulate_build_stats(rep, bst, window_kind);
        last_bank_hash = h;
    };

    // Helper: compute sorted list of targets by descending exclusive_ops
    auto get_ranked_targets = [&](const std::vector<santa2026::Instruction>& prog) {
        std::vector<TargetConeInfo> cones;
        cones.reserve(puzzle.targets.size());
        for (int64_t ts : puzzle.targets) {
            TargetConeInfo ci;
            if (compute_strip_cone(puzzle, prog, static_cast<uint64_t>(ts), 0ULL, ci) &&
                ci.exclusive_ops >= 3) {
                cones.push_back(std::move(ci));
            }
        }
        std::sort(cones.begin(), cones.end(), [](const TargetConeInfo& a, const TargetConeInfo& b) {
            if (a.exclusive_ops != b.exclusive_ops) return a.exclusive_ops > b.exclusive_ops;
            return a.target > b.target;
        });
        return cones;
    };

    // Helper: try splicing a list of verified candidates for target T.
    // Supports Upgrade 3 Peak-48 Decompression: when `curr_peak >= R - 1` and `opts.enable_peak_decomp`,
    // accepts equal-length moves that strictly reduce (peak_live, near_peak_steps) even in strict mode!
    auto try_apply_candidates = [&](
        uint64_t T,
        int S_ops,
        const std::vector<VerifiedBilinearCandidate>& cands,
        bool strict_only,
        bool& out_was_strict,
        bool* out_was_decomp = nullptr) -> bool {
        out_was_strict = false;
        if (out_was_decomp) *out_was_decomp = false;
        const int curr_len = static_cast<int>(curr_prog.size());
        const bool want_decomp = opts.enable_peak_decomp && (curr_peak >= std::max(1, R - 1));

        auto commit_prog = [&](std::vector<santa2026::Instruction>& next_p,
                               const VerifiedBilinearCandidate& c,
                               bool allow_equal_lateral,
                               bool require_decomp_if_equal,
                               int remats,
                               const SoftRegCapResult& soft_res) -> bool {
            next_p = prune_dead_ops(puzzle, next_p);
            auto vr = santa2026::verify_program(puzzle, next_p, false);
            if (!vr.valid) return false;
            int nlen = static_cast<int>(next_p.size());
            if (nlen > curr_len) return false;

            int npk = 999, napk = 999999, nnpk = 999999;
            compute_prog_pressure(puzzle, next_p, npk, napk, nnpk);
            bool strictly_shorter = (nlen < curr_len);
            bool strictly_decomp = (nlen == curr_len) &&
                                   is_strictly_lower_pressure(npk, napk, nnpk, curr_peak, curr_at_peak, curr_near_peak);

            if (!strictly_shorter) {
                if (require_decomp_if_equal && !strictly_decomp) return false;
                if (!allow_equal_lateral && !strictly_decomp) return false;
                bool same = (next_p.size() == curr_prog.size());
                if (same) {
                    for (size_t i = 0; i < next_p.size(); ++i) {
                        if (next_p[i].op != curr_prog[i].op || next_p[i].i != curr_prog[i].i ||
                            next_p[i].j != curr_prog[i].j || next_p[i].d != curr_prog[i].d) {
                            same = false;
                            break;
                        }
                    }
                    if (same) return false;
                }
            }

            int ops_saved = std::max(0, curr_len - nlen);
            curr_prog = std::move(next_p);
            curr_peak = npk;
            curr_at_peak = napk;
            curr_near_peak = nnpk;
            out_was_strict = strictly_shorter;
            if (out_was_decomp) *out_was_decomp = strictly_decomp;

            record_soft_res(rep, soft_res, true, ops_saved, strictly_decomp);

            if (strictly_shorter) {
                ++rep.warm_strict_wins;
                if (remats > 0) ++rep.warm_remat_rescues;
                record_win_meta(rep, c, ops_saved);
                if (is_better_best(curr_prog.size(), curr_peak, curr_at_peak, curr_near_peak)) {
                    best_prog = curr_prog;
                    best_peak = curr_peak;
                    best_at_peak = curr_at_peak;
                    best_near_peak = curr_near_peak;
                    if (opts.verbose) {
                        std::cout << "  [warm-win] " << puzzle.id << " -> " << best_prog.size()
                                  << " ops (pk=" << best_peak
                                  << ", at48=" << best_at_peak
                                  << ", K" << static_cast<int>(c.kernel_id)
                                  << ", rsrc=" << static_cast<int>(c.r_src)
                                  << ", win=" << static_cast<int>(c.window_kind)
                                  << ", soft=" << static_cast<int>(soft_res.rescue_kind)
                                  << ", saved=" << ops_saved
                                  << ", d1_saved=" << static_cast<int>(c.shared_d1_saved)
                                  << ", t=" << sec_since(t0) << "s)\n";
                    }
                }
            } else if (strictly_decomp) {
                ++rep.warm_peak_decomps;
                if (is_better_best(curr_prog.size(), curr_peak, curr_at_peak, curr_near_peak)) {
                    best_prog = curr_prog;
                    best_peak = curr_peak;
                    best_at_peak = curr_at_peak;
                    best_near_peak = curr_near_peak;
                    if (opts.verbose) {
                        std::cout << "  [peak-decomp] " << puzzle.id << " len=" << best_prog.size()
                                  << " pk=" << best_peak << " at48=" << best_at_peak
                                  << " near_pk=" << best_near_peak
                                  << " (K" << static_cast<int>(c.kernel_id)
                                  << ", soft=" << static_cast<int>(soft_res.rescue_kind)
                                  << ", t=" << sec_since(t0) << "s)\n";
                    }
                }
            } else {
                ++rep.warm_lateral_moves;
            }
            return true;
        };

        // Stage 1: fast linear-scan + v4 Soft-Reg-Cap Topo/Beam Re-Scheduler & Cheap-Node Remat
        int tried = 0;
        int equal_decomp_tried = 0;
        std::vector<size_t> strict_indices;
        for (size_t ci = 0; ci < cands.size(); ++ci) {
            const auto& c = cands[ci];
            bool is_strict = (c.net_ops < S_ops);
            if (c.net_ops > S_ops) break;
            if (strict_only && !is_strict) {
                if (!want_decomp || equal_decomp_tried >= 8) break;
                ++equal_decomp_tried;
            }
            if (++tried > 44) break;

            if (is_strict && strict_indices.size() < 3) strict_indices.push_back(ci);
            int max_final = (is_strict && !want_decomp) ? (curr_len - 1) : curr_len;
            int saving = S_ops - static_cast<int>(c.net_ops);
            int max_remat = (opts.enable_remat_rescue && is_strict && saving >= 2)
                ? std::min(3, saving - 1) : 0;

            std::vector<santa2026::Instruction> next_p;
            int pk = 999, remats = 0;
            SoftRegCapResult sres{};
            if (try_splice_new_vals(
                    puzzle, curr_prog, T, 0ULL, c.new_vals,
                    max_remat, max_final, rng.next(), next_p, pk, remats, false,
                    &soft_cfg, &sres)) {
                bool allow_lat = !strict_only;
                bool req_decomp_eq = strict_only;
                if (commit_prog(next_p, c, allow_lat, req_decomp_eq, remats, sres)) return true;
            } else if (sres.attempted) {
                ++rep.soft_reg_cap_attempts;
            }
        }

        // Stage 2: thorough Soft-Reg-Cap + reg_sched::schedule_fixed_dag on up to 3 strict candidates
        for (size_t ci : strict_indices) {
            const auto& c = cands[ci];
            int saving = S_ops - static_cast<int>(c.net_ops);
            int max_remat = (opts.enable_remat_rescue && saving >= 2) ? std::min(3, saving - 1) : 0;
            std::vector<santa2026::Instruction> next_p;
            int pk = 999, remats = 0;
            SoftRegCapResult sres{};
            if (try_splice_new_vals(
                    puzzle, curr_prog, T, 0ULL, c.new_vals,
                    max_remat, curr_len - 1, rng.next(), next_p, pk, remats, true,
                    &soft_cfg, &sres)) {
                if (commit_prog(next_p, c, false, true, remats, sres)) return true;
            } else if (sres.attempted) {
                ++rep.soft_reg_cap_attempts;
            }
        }
        return false;
    };

    // Helper shared by Pass C3, Pass C1 & Pass C2: commit a multi-target splice (strict win or peak decompression)
    auto commit_multi_target_splice = [&](
        const std::vector<uint64_t>& rep_targets,
        const std::vector<uint64_t>& kept_vals_sorted,
        int S_cl,
        const std::vector<uint64_t>& combined,
        const VerifiedBilinearCandidate& meta_cand,
        bool is_pass_c2,
        const char* tag,
        bool is_pass_c3 = false) -> bool {
        std::unordered_set<uint64_t> kept_s(kept_vals_sorted.begin(), kept_vals_sorted.end());
        std::unordered_set<uint64_t> seen;
        std::vector<uint64_t> dedup;
        for (uint64_t v : combined) {
            if (!kept_s.count(v) && seen.insert(v).second) dedup.push_back(v);
        }
        int saving = S_cl - static_cast<int>(dedup.size());
        bool want_decomp = opts.enable_peak_decomp && (curr_peak >= std::max(1, R - 1));
        if (saving < 0) return false;
        if (saving == 0 && !want_decomp) return false;

        int curr_len = static_cast<int>(curr_prog.size());
        int max_final = (saving > 0) ? (curr_len - 1) : curr_len;
        int max_remat = (opts.enable_remat_rescue && saving >= 2) ? std::min(3, saving - 1) : 0;
        std::vector<santa2026::Instruction> next_p;
        int pk = 999, remats = 0;
        SoftRegCapResult sres{};
        if (try_splice_new_vals_multi(
                puzzle, curr_prog, rep_targets, dedup,
                max_remat, max_final, rng.next(), next_p, pk, remats, (saving > 0),
                &soft_cfg, &sres)) {
            next_p = prune_dead_ops(puzzle, next_p);
            auto vr = santa2026::verify_program(puzzle, next_p, false);
            if (!vr.valid) return false;
            int nlen = static_cast<int>(next_p.size());
            int npk = 999, napk = 999999, nnpk = 999999;
            compute_prog_pressure(puzzle, next_p, npk, napk, nnpk);
            bool strictly_shorter = (nlen < curr_len);
            bool strictly_decomp = (nlen == curr_len) &&
                                   is_strictly_lower_pressure(npk, napk, nnpk, curr_peak, curr_at_peak, curr_near_peak);
            if (!strictly_shorter && !strictly_decomp) return false;

            int ops_saved = std::max(0, curr_len - nlen);
            curr_prog = std::move(next_p);
            curr_peak = npk;
            curr_at_peak = napk;
            curr_near_peak = nnpk;
            record_soft_res(rep, sres, true, ops_saved, strictly_decomp);
            if (strictly_shorter) {
                ++rep.warm_strict_wins;
                ++rep.warm_joint_wins;
                if (is_pass_c2) ++rep.warm_pass_c2_wins;
                if (is_pass_c3) {
                    ++rep.c3_wins;
                    rep.c3_ops_saved += ops_saved;
                }
                if (remats > 0) ++rep.warm_remat_rescues;
                record_win_meta(rep, meta_cand, ops_saved);
            } else {
                ++rep.warm_peak_decomps;
                if (is_pass_c2) ++rep.warm_pass_c2_wins;
            }
            if (is_better_best(curr_prog.size(), curr_peak, curr_at_peak, curr_near_peak)) {
                best_prog = curr_prog;
                best_peak = curr_peak;
                best_at_peak = curr_at_peak;
                best_near_peak = curr_near_peak;
                if (opts.verbose) {
                    std::cout << "  [" << tag << "] " << puzzle.id
                              << " -> " << best_prog.size()
                              << " ops (pk=" << best_peak
                              << ", S_cl=" << S_cl
                              << ", saved=" << (curr_len - static_cast<int>(curr_prog.size()))
                              << ", K" << static_cast<int>(meta_cand.kernel_id)
                              << ", rsrc=" << static_cast<int>(meta_cand.r_src)
                              << ", t=" << sec_since(t0) << "s)\n";
                }
            }
            return true;
        } else if (sres.attempted) {
            ++rep.soft_reg_cap_attempts;
        }
        return false;
    };

    auto hash_prog_insts = [](const std::vector<santa2026::Instruction>& p) -> uint64_t {
        uint64_t h = 0x243f6a8885a308d3ULL ^ static_cast<uint64_t>(p.size());
        for (const auto& ins : p) {
            uint64_t w = (static_cast<uint64_t>(static_cast<uint8_t>(ins.op)) << 48) |
                         (static_cast<uint64_t>(ins.i & 0xFFFF) << 32) |
                         (static_cast<uint64_t>(ins.j & 0xFFFF) << 16) |
                         static_cast<uint64_t>(ins.d & 0xFFFF);
            h = splitmix64(h ^ w);
        }
        return h;
    };

    int pass = 0;
    int stagnant_lateral = 0;
    bool need_backbone_sweep = true;
    uint64_t last_c3_prog_hash = 0ULL;

    while (sec_since(t0) < time_budget_sec) {
        ++pass;
        bool improved_this_pass = false;

        // Pass A1: Shared-Backbone Batch Sweep (Full Backbone + optional Windowed D3)
        if (need_backbone_sweep) {
            need_backbone_sweep = false;
            auto K_bb_full = compute_shared_backbone(puzzle, curr_prog, kMaxK);
            if (K_bb_full.size() >= 6) {
                auto cones_a1 = get_ranked_targets(curr_prog);
                std::vector<uint64_t> pref_a1;
                for (size_t i = 0; i < std::min<size_t>(8, cones_a1.size()); ++i) {
                    if (cones_a1[i].exclusive_ops >= 4) pref_a1.push_back(cones_a1[i].target);
                }
                bool decomp_mode = opts.enable_peak_decomp && (curr_peak >= std::max(1, R - 1));

                if (opts.enable_windowed_d3 && static_cast<int>(K_bb_full.size()) > d3_wcap) {
                    auto K_core = build_core_d3_window(puzzle, curr_prog, d3_wcap);
                    if (K_core.size() >= 6) {
                        ensure_bank(K_core, pref_a1, WIN_CORE);
                        for (const auto& ci : cones_a1) {
                            if (sec_since(t0) >= time_budget_sec) break;
                            if (ci.exclusive_ops < 4) break;
                            QueryStats qst{};
                            int qbud = decomp_mode ? ci.exclusive_ops : (ci.exclusive_ops - 1);
                            auto cands = oracle.query_target(ci.target, qbud, &qst);
                            accumulate_query_stats(rep, qst);
                            if (!cands.empty()) {
                                bool was_strict = false, was_decomp = false;
                                if (try_apply_candidates(ci.target, ci.exclusive_ops, cands, true, was_strict, &was_decomp)) {
                                    improved_this_pass = true;
                                    stagnant_lateral = 0;
                                    need_backbone_sweep = true;
                                    break;
                                }
                            }
                        }
                    }
                }

                // Full shared-backbone sweep (D3 when |K_bb_full| <= 64, else full D2)
                if (!improved_this_pass && sec_since(t0) < time_budget_sec) {
                    uint8_t bb_wk = (opts.enable_windowed_d3 && K_bb_full.size() <= 64) ? WIN_CORE : WIN_FULL;
                    ensure_bank(K_bb_full, pref_a1, bb_wk);
                    for (const auto& ci : cones_a1) {
                        if (sec_since(t0) >= time_budget_sec) break;
                        if (ci.exclusive_ops < 4) break;
                        QueryStats qst{};
                        int qbud = decomp_mode ? ci.exclusive_ops : (ci.exclusive_ops - 1);
                        auto cands = oracle.query_target(ci.target, qbud, &qst);
                        accumulate_query_stats(rep, qst);
                        if (!cands.empty()) {
                            bool was_strict = false, was_decomp = false;
                            if (try_apply_candidates(ci.target, ci.exclusive_ops, cands, true, was_strict, &was_decomp)) {
                                improved_this_pass = true;
                                stagnant_lateral = 0;
                                need_backbone_sweep = true;
                                break;
                            }
                        }
                    }
                }
            }
            if (improved_this_pass) continue;
        }

        // Pass C3 (v5 Upgrade 3): Full-DAG GPU Multi-Target Backward Hub Collision via cub::DeviceRadixSort!
        // Runs directly on the FULL warm backbone K_bb (zero warm nodes discarded; reuses Pass A1's loaded bank!).
        if (opts.enable_pass_c3 && !improved_this_pass && sec_since(t0) < time_budget_sec) {
            uint64_t cur_ph = hash_prog_insts(curr_prog);
            if (cur_ph != last_c3_prog_hash) {
                last_c3_prog_hash = cur_ph;
                auto t_c3 = Clock::now();
                auto cones_c3 = get_ranked_targets(curr_prog);
                std::vector<uint64_t> c3_targets;
                std::vector<int> c3_excl;
                const int max_mt = std::min<int>(kMaxC3Targets, std::max(2, opts.c3_max_targets));
                for (const auto& ci : cones_c3) {
                    if (ci.exclusive_ops >= 5 && static_cast<int>(c3_targets.size()) < max_mt) {
                        c3_targets.push_back(ci.target);
                        c3_excl.push_back(ci.exclusive_ops);
                    }
                }
                if (c3_targets.size() < 2) {
                    c3_targets.clear();
                    c3_excl.clear();
                    for (const auto& ci : cones_c3) {
                        if (ci.exclusive_ops >= 4 && static_cast<int>(c3_targets.size()) < max_mt) {
                            c3_targets.push_back(ci.target);
                            c3_excl.push_back(ci.exclusive_ops);
                        }
                    }
                }

                if (c3_targets.size() >= 2) {
                    auto K_bb_c3 = compute_shared_backbone(puzzle, curr_prog, kMaxK);
                    if (K_bb_c3.size() < 4) {
                        TargetConeInfo ci_all;
                        if (compute_strip_cone_multi(puzzle, curr_prog, c3_targets, ci_all) &&
                            ci_all.kept_vals_sorted.size() >= 4) {
                            K_bb_c3 = ci_all.kept_vals_sorted;
                            if (static_cast<int>(K_bb_c3.size()) > kMaxK) {
                                K_bb_c3 = build_scale_focused_pool(puzzle, K_bb_c3, c3_targets[0], kMaxK);
                            }
                        }
                    }

                    if (K_bb_c3.size() >= 4) {
                        ensure_bank(K_bb_c3, {}, WIN_FULL);
                        ++rep.c3_runs;
                        auto c3_res = oracle.collect_c3_bwd_hubs(
                            c3_targets, c3_excl, opts.c3_samples_per_target);
                        rep.c3_tuples_collected += c3_res.tuples_collected;
                        rep.c3_collided_hubs_2t += c3_res.collided_hubs_2t;
                        rep.c3_collided_hubs_3t += c3_res.collided_hubs_3t;

                        if (!c3_res.hubs.empty()) {
                            std::unordered_set<uint64_t> kbb_set(K_bb_c3.begin(), K_bb_c3.end());
                            bool want_decomp_c3 = opts.enable_peak_decomp && (curr_peak >= std::max(1, R - 1));

                            struct RankedC3Hub {
                                size_t idx;
                                bool q_cheap;
                                int est_gain;
                                int k;
                            };
                            std::vector<RankedC3Hub> ranked;
                            ranked.reserve(c3_res.hubs.size());
                            for (size_t hi = 0; hi < c3_res.hubs.size(); ++hi) {
                                const auto& h = c3_res.hubs[hi];
                                if (h.n_members < 2) continue;
                                int gains[kMaxC3HubMembers];
                                int ng = 0;
                                for (uint8_t m = 0; m < h.n_members; ++m) {
                                    uint8_t ti = h.members[m].target_idx;
                                    if (ti >= c3_targets.size()) continue;
                                    int lc = static_cast<int>(meta_tier(h.members[m].m_meta)) +
                                             static_cast<int>(h.members[m].r_cost) +
                                             ((h.members[m].flags & 2U) ? 1 : 2);
                                    gains[ng++] = c3_excl[ti] - lc;
                                }
                                if (ng < 2) continue;
                                for (int gi = 1; gi < ng; ++gi) {
                                    int gv = gains[gi];
                                    int gj = gi - 1;
                                    while (gj >= 0 && gains[gj] < gv) {
                                        gains[gj + 1] = gains[gj];
                                        --gj;
                                    }
                                    gains[gj + 1] = gv;
                                }
                                int best_sum = gains[0] + gains[1];
                                int sum = best_sum;
                                for (int m = 2; m < std::min(4, ng); ++m) {
                                    sum += gains[m];
                                    if (sum > best_sum) best_sum = sum;
                                }
                                bool q_cheap = (h.q_meta != kMetaNone || h.q_in_bloom != 0U);
                                int est_q = q_cheap ? static_cast<int>(h.q_est_cost) : 3;
                                int eg = best_sum - est_q;
                                if (eg < -1) continue;
                                ranked.push_back(RankedC3Hub{hi, q_cheap, eg, static_cast<int>(h.total_k)});
                            }

                            std::sort(ranked.begin(), ranked.end(),
                                      [](const RankedC3Hub& a, const RankedC3Hub& b) {
                                          if (a.q_cheap != b.q_cheap) return a.q_cheap > b.q_cheap;
                                          if (a.est_gain != b.est_gain) return a.est_gain > b.est_gain;
                                          return a.k > b.k;
                                      });

                            int tier1_tried = 0;
                            int tier2_tried = 0;
                            for (const auto& rh : ranked) {
                                if (improved_this_pass || sec_since(t0) >= time_budget_sec) break;
                                if (rh.q_cheap) {
                                    if (tier1_tried >= 24) continue;
                                    ++tier1_tried;
                                } else {
                                    if (tier2_tried >= 8) continue;
                                    if (rh.est_gain < 0) continue;
                                    ++tier2_tried;
                                }

                                const auto& hub = c3_res.hubs[rh.idx];
                                uint64_t q = hub.q_val;
                                if (q < 2ULL || q > L || kbb_set.count(q)) continue;

                                struct VerifiedMember {
                                    uint64_t target;
                                    int excl;
                                    int loc_cost;
                                    int marg;
                                    uint8_t rsrc;
                                    std::vector<uint64_t> loc_seq;
                                };
                                std::vector<VerifiedMember> vms;
                                vms.reserve(hub.n_members);

                                for (uint8_t m = 0; m < hub.n_members; ++m) {
                                    const auto& mem = hub.members[m];
                                    if (mem.target_idx >= c3_targets.size()) continue;
                                    uint64_t Ti = c3_targets[mem.target_idx];
                                    uint64_t Mi = 0ULL;
                                    std::vector<uint64_t> m_seq;
                                    if (!oracle.reconstruct_le2_meta(mem.m_meta, Mi, m_seq)) continue;
                                    uint64_t Pi = 0ULL;
                                    if (!mul_le_limit(q, Mi, L, Pi)) continue;

                                    bool r_zero = (mem.flags & 2U) != 0U;
                                    uint64_t Ri = 0ULL;
                                    OpCode comb_op = (mem.sign == 0U) ? OP_ADD : OP_SUB;
                                    if (r_zero) {
                                        if (Pi != Ti) continue;
                                    } else {
                                        if (mem.sign == 0U) {
                                            if (Ti <= Pi) continue;
                                            Ri = Ti - Pi;
                                        } else {
                                            if (Pi <= Ti) continue;
                                            Ri = Pi - Ti;
                                        }
                                        uint64_t chk = 0ULL;
                                        if (!eval_op_u64(comb_op, Pi, Ri, L, chk) || chk != Ti) continue;
                                    }

                                    std::vector<uint64_t> r_seq;
                                    uint8_t r_rs = 0;
                                    if (!r_zero) {
                                        if (!oracle.resolve_value_from_bank(Ri, kMetaNone, r_seq, &r_rs)) continue;
                                    }

                                    std::vector<uint64_t> lseq;
                                    lseq.reserve(m_seq.size() + r_seq.size() + 2);
                                    for (uint64_t v : m_seq) lseq.push_back(v);
                                    for (uint64_t v : r_seq) lseq.push_back(v);
                                    lseq.push_back(Pi);
                                    if (!r_zero) lseq.push_back(Ti);

                                    std::unordered_set<uint64_t> lseen;
                                    int lcost = 0;
                                    for (uint64_t v : lseq) {
                                        if (!kbb_set.count(v) && v != q && lseen.insert(v).second) ++lcost;
                                    }
                                    int ex = c3_excl[mem.target_idx];
                                    vms.push_back(VerifiedMember{Ti, ex, lcost, ex - lcost, r_rs, std::move(lseq)});
                                }

                                if (vms.size() < 2) continue;
                                std::sort(vms.begin(), vms.end(),
                                          [](const VerifiedMember& a, const VerifiedMember& b) {
                                              return a.marg > b.marg;
                                          });

                                int best_sum_marg = vms[0].marg + vms[1].marg;
                                int cur_sm = best_sum_marg;
                                for (size_t k = 2; k < std::min<size_t>(4, vms.size()); ++k) {
                                    cur_sm += vms[k].marg;
                                    if (cur_sm > best_sum_marg) best_sum_marg = cur_sm;
                                }

                                // Synthesize hub q (Tier 1: instant le2/Bloom; Tier 2: fast K0..K4 GPU probe)
                                std::vector<uint64_t> q_seq;
                                uint8_t q_rs = 1;
                                if (rh.q_cheap) {
                                    if (!oracle.resolve_value_from_bank(q, hub.q_meta, q_seq, &q_rs)) continue;
                                } else {
                                    if (best_sum_marg < 2) continue;
                                    int max_q_bud = std::clamp(best_sum_marg + 1, 2, 5);
                                    QueryStats qst_q{};
                                    auto qcands = oracle.query_target(q, max_q_bud, &qst_q, nullptr, true);
                                    accumulate_query_stats(rep, qst_q);
                                    if (qcands.empty()) continue;
                                    q_seq = qcands[0].new_vals;
                                    q_rs = qcands[0].r_src;
                                }

                                // Try clusters of size min(4, vms.size()) down to 2
                                size_t max_k = std::min<size_t>(4, vms.size());
                                for (size_t k_sz = max_k; k_sz >= 2; --k_sz) {
                                    std::vector<uint64_t> cl_ts;
                                    cl_ts.reserve(k_sz);
                                    std::vector<uint64_t> comb = q_seq;
                                    uint8_t worst_rs = q_rs;
                                    for (size_t j = 0; j < k_sz; ++j) {
                                        cl_ts.push_back(vms[j].target);
                                        for (uint64_t v : vms[j].loc_seq) comb.push_back(v);
                                        if (vms[j].rsrc > worst_rs) worst_rs = vms[j].rsrc;
                                    }

                                    TargetConeInfo cl_ci;
                                    if (!compute_strip_cone_multi(puzzle, curr_prog, cl_ts, cl_ci)) continue;
                                    int S_cl = cl_ci.exclusive_ops;

                                    std::unordered_set<uint64_t> kept_s(cl_ci.kept_vals_sorted.begin(),
                                                                        cl_ci.kept_vals_sorted.end());
                                    std::unordered_set<uint64_t> dseen;
                                    int dedup_sz = 0;
                                    for (uint64_t v : comb) {
                                        if (!kept_s.count(v) && dseen.insert(v).second) ++dedup_sz;
                                    }
                                    if (dedup_sz > S_cl) continue;
                                    if (dedup_sz == S_cl && !want_decomp_c3) continue;

                                    ++rep.c3_splices_attempted;
                                    VerifiedBilinearCandidate meta_cand{};
                                    meta_cand.target = cl_ts[0];
                                    meta_cand.kernel_id = KERN_D2_MULT;
                                    meta_cand.r_src = worst_rs;
                                    meta_cand.net_ops = static_cast<uint8_t>(std::min(255, dedup_sz));
                                    meta_cand.k5_subkind = K5_SUB_NONE;

                                    if (commit_multi_target_splice(
                                            cl_ts, cl_ci.kept_vals_sorted, S_cl, comb,
                                            meta_cand, false, "pass-c3", /*is_pass_c3=*/true)) {
                                        improved_this_pass = true;
                                        stagnant_lateral = 0;
                                        need_backbone_sweep = true;
                                        break;
                                    }
                                }
                            }
                        }
                    }
                }
                rep.total_c3_ms += std::chrono::duration<double, std::milli>(Clock::now() - t_c3).count();
                if (improved_this_pass) continue;
            }
        }

        // Helper shared by Pass E1 & Pass E2: commit an internal backbone cut splice (strict win or peak decomp)
        auto commit_internal_cut_splice = [&](
            const std::vector<int>& cut_nodes,
            const std::vector<uint64_t>& cut_vals,
            const std::vector<uint64_t>& k_safe_sorted,
            int S_cut,
            const std::vector<uint64_t>& combined,
            const VerifiedBilinearCandidate& meta_cand,
            bool is_e2,
            bool used_d3,
            const char* tag) -> bool {
            std::unordered_set<uint64_t> safe_s(k_safe_sorted.begin(), k_safe_sorted.end());
            std::unordered_set<uint64_t> seen;
            std::vector<uint64_t> dedup;
            for (uint64_t v : combined) {
                if (!safe_s.count(v) && seen.insert(v).second) dedup.push_back(v);
            }
            int saving = S_cut - static_cast<int>(dedup.size());
            bool want_decomp = opts.enable_peak_decomp && (curr_peak >= std::max(1, R - 1));
            if (saving < 0) return false;
            if (saving == 0 && !want_decomp) return false;

            int curr_len = static_cast<int>(curr_prog.size());
            int max_final = (saving > 0) ? (curr_len - 1) : curr_len;
            int max_remat = (opts.enable_remat_rescue && saving >= 2) ? std::min(3, saving - 1) : 0;

            std::vector<santa2026::Instruction> next_p;
            int pk = 999, remats = 0;
            SoftRegCapResult sres{};
            if (try_splice_internal_cut(
                    puzzle, curr_prog, cut_nodes, cut_vals, dedup,
                    max_remat, max_final, rng.next(), next_p, pk, remats, (saving > 0),
                    &soft_cfg, &sres)) {
                next_p = prune_dead_ops(puzzle, next_p);
                auto vr = santa2026::verify_program(puzzle, next_p, false);
                if (!vr.valid) return false;
                int nlen = static_cast<int>(next_p.size());
                int npk = 999, napk = 999999, nnpk = 999999;
                compute_prog_pressure(puzzle, next_p, npk, napk, nnpk);
                bool strictly_shorter = (nlen < curr_len);
                bool strictly_decomp = (nlen == curr_len) &&
                                       is_strictly_lower_pressure(npk, napk, nnpk, curr_peak, curr_at_peak, curr_near_peak);
                if (!strictly_shorter && !strictly_decomp) return false;

                int ops_saved = std::max(0, curr_len - nlen);
                curr_prog = std::move(next_p);
                curr_peak = npk;
                curr_at_peak = napk;
                curr_near_peak = nnpk;
                record_soft_res(rep, sres, true, ops_saved, strictly_decomp);
                bool is_d3_hit = used_d3 || (meta_cand.r_src == 2) || (meta_cand.r_src == 3);
                if (strictly_shorter) {
                    ++rep.warm_strict_wins;
                    if (is_e2) {
                        ++rep.warm_e2_wins;
                        if (is_d3_hit) ++rep.warm_e2_d3_wins;
                    } else {
                        ++rep.warm_e1_wins;
                        if (is_d3_hit) ++rep.warm_e1_d3_wins;
                    }
                    if (remats > 0) ++rep.warm_remat_rescues;
                    record_win_meta(rep, meta_cand, ops_saved);
                } else {
                    ++rep.warm_peak_decomps;
                }
                if (is_better_best(curr_prog.size(), curr_peak, curr_at_peak, curr_near_peak)) {
                    best_prog = curr_prog;
                    best_peak = curr_peak;
                    best_at_peak = curr_at_peak;
                    best_near_peak = curr_near_peak;
                    if (opts.verbose) {
                        std::cout << "  [" << tag << "] " << puzzle.id
                                  << " -> " << best_prog.size()
                                  << " ops (pk=" << best_peak
                                  << ", S_cut=" << S_cut
                                  << ", saved=" << (curr_len - static_cast<int>(curr_prog.size()))
                                  << ", K" << static_cast<int>(meta_cand.kernel_id)
                                  << ", rsrc=" << static_cast<int>(meta_cand.r_src)
                                  << ", d3=" << (is_d3_hit ? 1 : 0)
                                  << ", t=" << sec_since(t0) << "s)\n";
                    }
                }
                return true;
            } else if (sres.attempted) {
                ++rep.soft_reg_cap_attempts;
            }
            return false;
        };

        // Pass E1 (v3): Dominator-Exact Internal Shared-Backbone Node GPU Re-Synthesis!
        // Automatically unlocks bloom_tier=3 (D3_tree U D3_chain) when |K_prefix(u)| <= 64 or |K_safe(u)| <= 64!
        bool had_backbone_work = false;
        if (opts.enable_backbone_pass && opts.enable_pass_e1 && sec_since(t0) < time_budget_sec) {
            bool decomp_mode = opts.enable_peak_decomp && (curr_peak >= std::max(1, R - 1));
            auto e1_cands = find_internal_e1_candidates(puzzle, curr_prog, decomp_mode);
            if (!e1_cands.empty()) {
                had_backbone_work = true;
                int max_e1 = std::min<int>(10, static_cast<int>(e1_cands.size()));
                int e1_off = (pass > 1 && static_cast<int>(e1_cands.size()) > max_e1)
                    ? ((pass - 1) * 6) % static_cast<int>(e1_cands.size()) : 0;

                for (int ei = 0; ei < max_e1 && !improved_this_pass && sec_since(t0) < time_budget_sec; ++ei) {
                    const auto& ec = e1_cands[(e1_off + ei) % static_cast<int>(e1_cands.size())];
                    const uint64_t u_val = ec.cut_vals[0];
                    const int S_u = ec.excl_ops;

                    // Fast 0-op CSE check: val(u) already exists in SafeNodes(u)!
                    if (std::binary_search(ec.k_safe_sorted.begin(), ec.k_safe_sorted.end(), u_val)) {
                        VerifiedBilinearCandidate zero_c{};
                        zero_c.target = u_val;
                        zero_c.kernel_id = KERN_DIRECT;
                        zero_c.r_src = 0;
                        zero_c.net_ops = 0;
                        if (commit_internal_cut_splice(
                                ec.cut_nodes, ec.cut_vals, ec.k_safe_sorted, S_u,
                                {}, zero_c, false, false, "pass-e1-cse")) {
                            improved_this_pass = true;
                            stagnant_lateral = 0;
                            need_backbone_sweep = true;
                            break;
                        }
                    }

                    int qbud = decomp_mode ? S_u : (S_u - 1);
                    if (qbud <= 0) continue;

                    // Assemble deduplicated banks: prioritize compact <=60 D3 window (WIN_E1E2), then full K_safe!
                    std::vector<std::pair<std::vector<uint64_t>, uint8_t>> e1_banks;
                    std::unordered_set<uint64_t> seen_bh;
                    auto add_e1_bank = [&](const std::vector<uint64_t>& b, uint8_t wk) {
                        if (b.size() < 4) return;
                        uint64_t h = hash_vec(b);
                        if (seen_bh.insert(h).second) e1_banks.push_back({b, wk});
                    };

                    if (ec.k_prefix_sorted.size() <= 64) {
                        add_e1_bank(ec.k_prefix_sorted, opts.enable_windowed_d3 ? WIN_E1E2 : WIN_FULL);
                    } else if (opts.enable_windowed_d3) {
                        add_e1_bank(build_scale_focused_pool(puzzle, ec.k_prefix_sorted, u_val, d3_wcap), WIN_E1E2);
                    }
                    auto K_safe_full = (static_cast<int>(ec.k_safe_sorted.size()) <= kMaxK)
                        ? ec.k_safe_sorted
                        : build_scale_focused_pool(puzzle, ec.k_safe_sorted, u_val, kMaxK);
                    add_e1_bank(K_safe_full, (opts.enable_windowed_d3 && K_safe_full.size() <= 64) ? WIN_E1E2 : WIN_FULL);
                    if (opts.enable_windowed_d3 && ec.k_safe_sorted.size() > 64 && S_u >= 3 && (pass % 2 == 0)) {
                        add_e1_bank(build_scale_focused_pool(puzzle, ec.k_safe_sorted, u_val, d3_wcap), WIN_BAND);
                    }

                    for (const auto& bw : e1_banks) {
                        if (sec_since(t0) >= time_budget_sec) break;
                        ensure_bank(bw.first, {u_val}, bw.second);
                        QueryStats qst{};
                        ++rep.warm_e1_queries;
                        auto cands = oracle.query_target(u_val, qbud, &qst);
                        accumulate_query_stats(rep, qst);
                        if (cands.empty()) continue;

                        int n_try = std::min<int>(8, static_cast<int>(cands.size()));
                        for (int ci = 0; ci < n_try; ++ci) {
                            if (cands[ci].net_ops > qbud) break;
                            bool is_d3 = (cands[ci].r_src == 2 || cands[ci].r_src == 3);
                            if (commit_internal_cut_splice(
                                    ec.cut_nodes, ec.cut_vals, ec.k_safe_sorted, S_u,
                                    cands[ci].new_vals, cands[ci], false, is_d3,
                                    is_d3 ? "pass-e1-d3" : "pass-e1")) {
                                improved_this_pass = true;
                                stagnant_lateral = 0;
                                need_backbone_sweep = true;
                                break;
                            }
                        }
                        if (improved_this_pass) break;
                    }
                }
            }
            if (improved_this_pass) continue;
        }

        // Pass E2 (v3): Internal Hub-Consumer Joint Cluster Re-Synthesis!
        // Strips internal hub u + its 2-3 immediate consumers C = {c_1..c_m} (+ exclusive ancestors)
        // and jointly re-synthesizes {val(c_1)..val(c_m)} from K_prefix (D3!) / K_safe!
        if (opts.enable_backbone_pass && opts.enable_pass_e2 && sec_since(t0) < time_budget_sec) {
            auto e2_clusters = find_internal_e2_clusters(puzzle, curr_prog);
            if (!e2_clusters.empty()) {
                had_backbone_work = true;
                auto leaf_check = get_ranked_targets(curr_prog);
                bool backbone_heavy = (leaf_check.size() <= 4) || (curr_prog.size() <= 180);
                int max_e2 = std::min<int>(backbone_heavy ? 12 : 7, static_cast<int>(e2_clusters.size()));
                int e2_step = backbone_heavy ? 8 : 5;
                int e2_off = (pass > 1 && static_cast<int>(e2_clusters.size()) > max_e2)
                    ? ((pass - 1) * e2_step) % static_cast<int>(e2_clusters.size()) : 0;
                bool decomp_mode = opts.enable_peak_decomp && (curr_peak >= std::max(1, R - 1));

                for (int ei = 0; ei < max_e2 && !improved_this_pass && sec_since(t0) < time_budget_sec; ++ei) {
                    const auto& ec = e2_clusters[(e2_off + ei) % static_cast<int>(e2_clusters.size())];
                    const int m = static_cast<int>(ec.cut_nodes.size());
                    const int S_cl = ec.excl_ops;
                    if (m < 2 || S_cl < m + 1) continue;

                    // Pick bank: prefer compact <=60 D3 window on odd passes (or when K_safe <= 64),
                    // full acyclic K_safe on even passes!
                    std::vector<uint64_t> K_bank;
                    uint8_t e2_wk = WIN_FULL;
                    if (ec.k_safe_sorted.size() <= 64) {
                        K_bank = ec.k_safe_sorted;
                        e2_wk = opts.enable_windowed_d3 ? WIN_E1E2 : WIN_FULL;
                    } else if ((pass % 2 == 1) && ec.k_prefix_sorted.size() >= 4 && ec.k_prefix_sorted.size() <= 64) {
                        K_bank = ec.k_prefix_sorted;
                        e2_wk = opts.enable_windowed_d3 ? WIN_E1E2 : WIN_FULL;
                    } else if (opts.enable_windowed_d3 && (pass % 2 == 1) && ec.k_prefix_sorted.size() > 64) {
                        K_bank = build_scale_focused_pool(puzzle, ec.k_prefix_sorted, ec.cut_vals[0], d3_wcap);
                        e2_wk = WIN_E1E2;
                    } else if (static_cast<int>(ec.k_safe_sorted.size()) <= kMaxK) {
                        K_bank = ec.k_safe_sorted;
                    } else {
                        K_bank = build_scale_focused_pool(puzzle, ec.k_safe_sorted, ec.cut_vals[0], kMaxK);
                    }
                    if (K_bank.size() < 4) continue;
                    ensure_bank(K_bank, ec.cut_vals, e2_wk);

                    std::unordered_set<uint64_t> kbank_set(K_bank.begin(), K_bank.end());
                    int per_c_bud = std::min(10, std::max(1, S_cl - (m - 1)));
                    std::vector<std::vector<VerifiedBilinearCandidate>> dc(static_cast<size_t>(m));
                    bool all_hit = true;
                    int direct_sum = 0;
                    for (int j = 0; j < m; ++j) {
                        if (sec_since(t0) >= time_budget_sec) { all_hit = false; break; }
                        uint64_t cv = ec.cut_vals[j];
                        if (kbank_set.count(cv)) {
                            VerifiedBilinearCandidate zc{};
                            zc.target = cv;
                            zc.kernel_id = KERN_DIRECT;
                            zc.r_src = 0;
                            zc.net_ops = 0;
                            dc[j].push_back(zc);
                            continue;
                        }
                        QueryStats qst{};
                        ++rep.warm_e2_queries;
                        dc[j] = oracle.query_target(cv, per_c_bud, &qst);
                        accumulate_query_stats(rep, qst);
                        if (dc[j].empty()) {
                            all_hit = false;
                        } else {
                            direct_sum += static_cast<int>(dc[j][0].net_ops);
                        }
                    }

                    // 1) Direct joint combination from K_bank
                    if (all_hit && direct_sum <= S_cl) {
                        if (m == 2) {
                            int n0 = std::min<int>(3, static_cast<int>(dc[0].size()));
                            int n1 = std::min<int>(3, static_cast<int>(dc[1].size()));
                            for (int a = 0; a < n0 && !improved_this_pass; ++a) {
                                for (int b = 0; b < n1 && !improved_this_pass; ++b) {
                                    if (static_cast<int>(dc[0][a].net_ops + dc[1][b].net_ops) > S_cl) continue;
                                    std::vector<uint64_t> comb = dc[0][a].new_vals;
                                    for (uint64_t v : dc[1][b].new_vals) comb.push_back(v);
                                    bool used_d3 = (dc[0][a].r_src == 2 || dc[0][a].r_src == 3 ||
                                                    dc[1][b].r_src == 2 || dc[1][b].r_src == 3);
                                    const auto& meta = (dc[0][a].net_ops >= dc[1][b].net_ops) ? dc[0][a] : dc[1][b];
                                    if (commit_internal_cut_splice(
                                            ec.cut_nodes, ec.cut_vals, ec.k_safe_sorted, S_cl,
                                            comb, meta, true, used_d3, "pass-e2-2c")) {
                                        improved_this_pass = true;
                                        stagnant_lateral = 0;
                                        need_backbone_sweep = true;
                                    }
                                }
                            }
                        } else {
                            std::vector<uint64_t> comb;
                            bool used_d3 = false;
                            const VerifiedBilinearCandidate* best_meta = &dc[0][0];
                            for (int j = 0; j < m; ++j) {
                                for (uint64_t v : dc[j][0].new_vals) comb.push_back(v);
                                if (dc[j][0].r_src == 2 || dc[j][0].r_src == 3) used_d3 = true;
                                if (dc[j][0].net_ops > best_meta->net_ops) best_meta = &dc[j][0];
                            }
                            if (commit_internal_cut_splice(
                                    ec.cut_nodes, ec.cut_vals, ec.k_safe_sorted, S_cl,
                                    comb, *best_meta, true, used_d3, "pass-e2-3c")) {
                                improved_this_pass = true;
                                stagnant_lateral = 0;
                                need_backbone_sweep = true;
                            }
                        }
                    }
                    if (improved_this_pass || sec_since(t0) >= time_budget_sec) continue;

                    // 2) Multi-Anchor Progressive Augmentation (cheapest-anchor first, capped to avoid bank thrash):
                    // Add anchor consumer's witness into K_bank -> re-query remaining consumers!
                    std::vector<int> anchor_ord;
                    anchor_ord.reserve(static_cast<size_t>(m));
                    for (int a = 0; a < m; ++a) {
                        if (!dc[a].empty() && !dc[a][0].new_vals.empty()) anchor_ord.push_back(a);
                    }
                    std::sort(anchor_ord.begin(), anchor_ord.end(), [&](int a, int b) {
                        return dc[a][0].new_vals.size() < dc[b][0].new_vals.size();
                    });
                    int max_anchors = std::min<int>(static_cast<int>(anchor_ord.size()), (m == 2) ? 2 : 1);
                    for (int ai = 0; ai < max_anchors && !improved_this_pass && sec_since(t0) < time_budget_sec; ++ai) {
                        int anchor = anchor_ord[ai];
                        const auto& sol_a = dc[anchor][0];
                        int ca = static_cast<int>(sol_a.new_vals.size());
                        int rem_bud = S_cl - ca;
                        if (rem_bud < (decomp_mode ? 1 : 2)) continue;

                        std::vector<uint64_t> K_aug = K_bank;
                        for (uint64_t v : sol_a.new_vals) K_aug.push_back(v);
                        std::sort(K_aug.begin(), K_aug.end());
                        K_aug.erase(std::unique(K_aug.begin(), K_aug.end()), K_aug.end());
                        if (static_cast<int>(K_aug.size()) > kMaxK) K_aug.resize(kMaxK);

                        std::vector<uint64_t> other_vs;
                        for (int j = 0; j < m; ++j) if (j != anchor) other_vs.push_back(ec.cut_vals[j]);
                        ensure_bank(K_aug, other_vs);

                        std::unordered_set<uint64_t> kaug_set(K_aug.begin(), K_aug.end());
                        if (m == 2) {
                            int other = 1 - anchor;
                            uint64_t ov = ec.cut_vals[other];
                            if (kaug_set.count(ov)) {
                                bool used_d3 = (sol_a.r_src == 2 || sol_a.r_src == 3);
                                if (commit_internal_cut_splice(
                                        ec.cut_nodes, ec.cut_vals, ec.k_safe_sorted, S_cl,
                                        sol_a.new_vals, sol_a, true, used_d3, "pass-e2-2c-aug")) {
                                    improved_this_pass = true;
                                    stagnant_lateral = 0;
                                    need_backbone_sweep = true;
                                    break;
                                }
                            } else {
                                int b2 = std::min(10, std::max(1, rem_bud));
                                QueryStats qst2{};
                                ++rep.warm_e2_queries;
                                auto c2 = oracle.query_target(ov, b2, &qst2);
                                accumulate_query_stats(rep, qst2);
                                for (int k = 0; k < std::min<int>(3, static_cast<int>(c2.size())); ++k) {
                                    std::vector<uint64_t> comb = sol_a.new_vals;
                                    for (uint64_t v : c2[k].new_vals) comb.push_back(v);
                                    bool used_d3 = (sol_a.r_src == 2 || sol_a.r_src == 3 ||
                                                    c2[k].r_src == 2 || c2[k].r_src == 3);
                                    if (commit_internal_cut_splice(
                                            ec.cut_nodes, ec.cut_vals, ec.k_safe_sorted, S_cl,
                                            comb, c2[k], true, used_d3, "pass-e2-2c-aug")) {
                                        improved_this_pass = true;
                                        stagnant_lateral = 0;
                                        need_backbone_sweep = true;
                                        break;
                                    }
                                }
                            }
                        } else {
                            // m == 3: query remaining two consumers against K_aug (with optional 2nd-hop D3 aug!)
                            int o1 = (anchor + 1) % 3;
                            int o2 = (anchor + 2) % 3;
                            int others[2] = {o1, o2};
                            std::vector<VerifiedBilinearCandidate> best_o(2);
                            bool has_o[2] = {false, false};
                            for (int oi = 0; oi < 2; ++oi) {
                                if (sec_since(t0) >= time_budget_sec) break;
                                uint64_t ov = ec.cut_vals[others[oi]];
                                if (kaug_set.count(ov)) {
                                    best_o[oi].target = ov;
                                    best_o[oi].kernel_id = KERN_DIRECT;
                                    best_o[oi].r_src = 0;
                                    best_o[oi].net_ops = 0;
                                    has_o[oi] = true;
                                    continue;
                                }
                                QueryStats qsto{};
                                ++rep.warm_e2_queries;
                                auto co = oracle.query_target(ov, std::min(10, std::max(1, rem_bud)), &qsto);
                                accumulate_query_stats(rep, qsto);
                                if (!co.empty()) {
                                    best_o[oi] = std::move(co[0]);
                                    has_o[oi] = true;
                                } else if (!dc[others[oi]].empty()) {
                                    best_o[oi] = dc[others[oi]][0];
                                    has_o[oi] = true;
                                }
                            }
                            if (has_o[0] && has_o[1]) {
                                std::vector<uint64_t> comb = sol_a.new_vals;
                                for (uint64_t v : best_o[0].new_vals) comb.push_back(v);
                                for (uint64_t v : best_o[1].new_vals) comb.push_back(v);
                                bool used_d3 = (sol_a.r_src == 2 || sol_a.r_src == 3 ||
                                                best_o[0].r_src == 2 || best_o[0].r_src == 3 ||
                                                best_o[1].r_src == 2 || best_o[1].r_src == 3);
                                const auto& meta = (best_o[1].net_ops >= best_o[0].net_ops) ? best_o[1] : best_o[0];
                                if (commit_internal_cut_splice(
                                        ec.cut_nodes, ec.cut_vals, ec.k_safe_sorted, S_cl,
                                        comb, meta, true, used_d3, "pass-e2-3c-aug")) {
                                    improved_this_pass = true;
                                    stagnant_lateral = 0;
                                    need_backbone_sweep = true;
                                    break;
                                }
                            }
                            // Optional fast 2nd-hop D3 augmentation when |K_aug| <= 60!
                            if (!improved_this_pass && has_o[0] && !best_o[0].new_vals.empty() &&
                                K_aug.size() + best_o[0].new_vals.size() <= 64 &&
                                ca + static_cast<int>(best_o[0].new_vals.size()) < S_cl &&
                                sec_since(t0) < time_budget_sec) {
                                std::vector<uint64_t> K_aug2 = K_aug;
                                for (uint64_t v : best_o[0].new_vals) K_aug2.push_back(v);
                                std::sort(K_aug2.begin(), K_aug2.end());
                                K_aug2.erase(std::unique(K_aug2.begin(), K_aug2.end()), K_aug2.end());
                                ensure_bank(K_aug2, {ec.cut_vals[o2]});
                                int rem2 = S_cl - ca - static_cast<int>(best_o[0].new_vals.size());
                                QueryStats qst3{};
                                ++rep.warm_e2_queries;
                                auto c3 = oracle.query_target(ec.cut_vals[o2], std::min(10, std::max(1, rem2)), &qst3);
                                accumulate_query_stats(rep, qst3);
                                if (!c3.empty()) {
                                    std::vector<uint64_t> comb = sol_a.new_vals;
                                    for (uint64_t v : best_o[0].new_vals) comb.push_back(v);
                                    for (uint64_t v : c3[0].new_vals) comb.push_back(v);
                                    bool used_d3 = (sol_a.r_src == 2 || sol_a.r_src == 3 ||
                                                    best_o[0].r_src == 2 || best_o[0].r_src == 3 ||
                                                    c3[0].r_src == 2 || c3[0].r_src == 3);
                                    if (commit_internal_cut_splice(
                                            ec.cut_nodes, ec.cut_vals, ec.k_safe_sorted, S_cl,
                                            comb, c3[0], true, used_d3, "pass-e2-3c-aug2")) {
                                        improved_this_pass = true;
                                        stagnant_lateral = 0;
                                        need_backbone_sweep = true;
                                        break;
                                    }
                                }
                            }
                        }
                    }
                }
            }
            if (improved_this_pass) continue;
        }

        // Pass A2: 4-Quarter Disjoint Batch Sweep (4 Full-D2 builds + 4 Small-K D3 builds -> ALL targets!)
        {
            auto cones_a2 = get_ranked_targets(curr_prog);
            if (!cones_a2.empty() && sec_since(t0) < time_budget_sec) {
                int n_groups = (cones_a2.size() >= 12) ? 4 : ((cones_a2.size() >= 4) ? 2 : 1);
                std::vector<size_t> perm(cones_a2.size());
                std::iota(perm.begin(), perm.end(), 0);
                // Shuffle deterministically per pass so different target subsets share banks across passes!
                for (size_t i = perm.size(); i > 1; --i) {
                    size_t j = static_cast<size_t>(rng.randint(0, static_cast<int>(i - 1)));
                    std::swap(perm[i - 1], perm[j]);
                }

                for (int g = 0; g < n_groups && !improved_this_pass && sec_since(t0) < time_budget_sec; ++g) {
                    std::vector<size_t> g_idx;
                    std::vector<uint64_t> g_targets;
                    for (size_t p = static_cast<size_t>(g); p < perm.size(); p += static_cast<size_t>(n_groups)) {
                        g_idx.push_back(perm[p]);
                        g_targets.push_back(cones_a2[perm[p]].target);
                    }
                    if (g_targets.empty()) continue;

                    TargetConeInfo g_ci;
                    if (!compute_strip_cone_multi(puzzle, curr_prog, g_targets, g_ci)) continue;
                    if (g_ci.kept_vals_sorted.size() < 4) continue;

                    bool decomp_mode = opts.enable_peak_decomp && (curr_peak >= std::max(1, R - 1));

                    // 1) Full-D2 Bloom bank over ~92% of the entire program!
                    auto K_gq_full = (static_cast<int>(g_ci.kept_vals_sorted.size()) <= kMaxK)
                        ? g_ci.kept_vals_sorted
                        : build_scale_focused_pool(puzzle, g_ci.kept_vals_sorted, g_targets[0], kMaxK);
                    ensure_bank(K_gq_full, g_targets);

                    for (size_t ci_idx : g_idx) {
                        if (sec_since(t0) >= time_budget_sec) break;
                        const auto& ci = cones_a2[ci_idx];
                        QueryStats qst{};
                        int qbud = decomp_mode ? ci.exclusive_ops : (ci.exclusive_ops - 1);
                        auto cands = oracle.query_target(ci.target, qbud, &qst);
                        accumulate_query_stats(rep, qst);
                        if (!cands.empty() && (cands[0].net_ops < ci.exclusive_ops || decomp_mode)) {
                            bool was_strict = false, was_decomp = false;
                            if (try_apply_candidates(ci.target, ci.exclusive_ops, cands, true, was_strict, &was_decomp)) {
                                improved_this_pass = true;
                                stagnant_lateral = 0;
                                need_backbone_sweep = true;
                                break;
                            }
                        }
                    }
                    if (improved_this_pass || sec_since(t0) >= time_budget_sec) break;

                    // 2) Compact Windowed (<=60) D3_tree U D3_chain Bloom bank for deep 7-8 op hits + K8/K9/K10!
                    if (g_ci.kept_vals_sorted.size() > 64) {
                        int a2_cap = opts.enable_windowed_d3 ? d3_wcap : 64;
                        auto K_gq_64 = build_scale_focused_pool(puzzle, g_ci.kept_vals_sorted, g_targets[0], a2_cap);
                        ensure_bank(K_gq_64, g_targets, opts.enable_windowed_d3 ? WIN_BAND : WIN_FULL);
                        for (size_t ci_idx : g_idx) {
                            if (sec_since(t0) >= time_budget_sec) break;
                            const auto& ci = cones_a2[ci_idx];
                            if (ci.exclusive_ops < 5) continue;
                            QueryStats qst{};
                            int qbud = decomp_mode ? ci.exclusive_ops : (ci.exclusive_ops - 1);
                            auto cands = oracle.query_target(ci.target, qbud, &qst);
                            accumulate_query_stats(rep, qst);
                            if (!cands.empty() && (cands[0].net_ops < ci.exclusive_ops || decomp_mode)) {
                                bool was_strict = false, was_decomp = false;
                                if (try_apply_candidates(ci.target, ci.exclusive_ops, cands, true, was_strict, &was_decomp)) {
                                    improved_this_pass = true;
                                    stagnant_lateral = 0;
                                    need_backbone_sweep = true;
                                    break;
                                }
                            }
                        }
                    }
                }
            }
            if (improved_this_pass) continue;
        }

        // Pass C1 (v2): Generalized Fanout-2..4 Shared-Cluster Re-Synthesis with Multi-Anchor Progressive Augmentation!
        if (opts.enable_joint_2target && sec_since(t0) < time_budget_sec) {
            std::vector<TargetClusterInfo> pairs, triples, quads;
            find_shared_target_clusters(puzzle, curr_prog, pairs, triples, &quads);

            auto try_cluster = [&](const TargetClusterInfo& cl, bool use_small_d3) -> bool {
                TargetConeInfo cl_ci;
                if (!compute_strip_cone_multi(puzzle, curr_prog, cl.targets, cl_ci)) return false;
                const int S_cl = cl_ci.exclusive_ops;
                const int k_sz = static_cast<int>(cl.targets.size());
                if (S_cl < k_sz * 4) return false;

                int cap = use_small_d3 ? (opts.enable_windowed_d3 ? d3_wcap : 64) : kMaxK;
                auto K_cl = (static_cast<int>(cl_ci.kept_vals_sorted.size()) <= cap)
                    ? cl_ci.kept_vals_sorted
                    : build_scale_focused_pool(puzzle, cl_ci.kept_vals_sorted, cl.targets[0], cap);
                if (K_cl.size() < 4) return false;
                uint8_t cl_wk = (use_small_d3 && opts.enable_windowed_d3 && cl_ci.kept_vals_sorted.size() > 64) ? WIN_BAND : WIN_FULL;
                ensure_bank(K_cl, cl.targets, cl_wk);

                int per_t_budget = std::min(10, S_cl - 2 * (k_sz - 1));
                std::vector<std::vector<VerifiedBilinearCandidate>> direct_cands(static_cast<size_t>(k_sz));
                int direct_sum = 0;
                bool all_hit = true;
                for (int ti = 0; ti < k_sz; ++ti) {
                    if (sec_since(t0) >= time_budget_sec) return false;
                    QueryStats qst{};
                    direct_cands[ti] = oracle.query_target(cl.targets[ti], per_t_budget, &qst);
                    accumulate_query_stats(rep, qst);
                    if (direct_cands[ti].empty()) {
                        all_hit = false;
                    } else {
                        direct_sum += static_cast<int>(direct_cands[ti][0].net_ops);
                    }
                }

                // 1) Immediate direct hit on all targets in cluster from ONE single GPU build
                if (all_hit && direct_sum <= S_cl) {
                    if (k_sz == 2) {
                        int n0 = std::min<int>(4, static_cast<int>(direct_cands[0].size()));
                        int n1 = std::min<int>(4, static_cast<int>(direct_cands[1].size()));
                        int tried_combos = 0;
                        for (int a = 0; a < n0 && tried_combos < 8; ++a) {
                            for (int b = 0; b < n1 && tried_combos < 8; ++b) {
                                if (static_cast<int>(direct_cands[0][a].net_ops + direct_cands[1][b].net_ops) > S_cl) continue;
                                ++tried_combos;
                                std::vector<uint64_t> comb = direct_cands[0][a].new_vals;
                                for (uint64_t v : direct_cands[1][b].new_vals) comb.push_back(v);
                                if (commit_multi_target_splice(cl.targets, cl_ci.kept_vals_sorted, S_cl,
                                                               comb, direct_cands[0][a], false, "cluster-2t")) {
                                    return true;
                                }
                            }
                        }
                    } else {
                        std::vector<uint64_t> comb;
                        for (int ti = 0; ti < k_sz; ++ti) {
                            for (uint64_t v : direct_cands[ti][0].new_vals) comb.push_back(v);
                        }
                        const char* tag = (k_sz == 3) ? "cluster-3t" : "cluster-4t";
                        if (commit_multi_target_splice(cl.targets, cl_ci.kept_vals_sorted, S_cl,
                                                       comb, direct_cands[0][0], false, tag)) {
                            return true;
                        }
                    }
                }

                // 2) Generalized Progressive Augmentation for fanout-2..4:
                // Try each cluster member `anchor` first -> augment K_aug = K_cl U sol_anchor -> re-query others!
                if (sec_since(t0) < time_budget_sec) {
                    const char* tag = (k_sz == 2) ? "cluster-2t-aug" : ((k_sz == 3) ? "cluster-3t-aug" : "cluster-4t-aug");
                    for (int anchor = 0; anchor < k_sz && sec_since(t0) < time_budget_sec; ++anchor) {
                        if (direct_cands[anchor].empty()) continue;
                        int n_try_a = (k_sz == 2) ? std::min<int>(2, static_cast<int>(direct_cands[anchor].size())) : 1;
                        for (int cai = 0; cai < n_try_a && sec_since(t0) < time_budget_sec; ++cai) {
                            const auto& sol_a = direct_cands[anchor][cai];
                            int ca = static_cast<int>(sol_a.new_vals.size());
                            int rem_bud = S_cl - ca;
                            if (rem_bud < k_sz - 1) continue;

                            std::vector<uint64_t> K_aug = K_cl;
                            for (uint64_t v : sol_a.new_vals) K_aug.push_back(v);
                            std::sort(K_aug.begin(), K_aug.end());
                            K_aug.erase(std::unique(K_aug.begin(), K_aug.end()), K_aug.end());
                            if (static_cast<int>(K_aug.size()) > kMaxK) K_aug.resize(kMaxK);

                            std::vector<uint64_t> other_ts;
                            for (int ti = 0; ti < k_sz; ++ti) if (ti != anchor) other_ts.push_back(cl.targets[ti]);
                            ensure_bank(K_aug, other_ts);

                            if (k_sz == 2) {
                                int other = 1 - anchor;
                                int b2 = std::min(10, rem_bud);
                                QueryStats qst2{};
                                auto cands2 = oracle.query_target(cl.targets[other], b2, &qst2);
                                accumulate_query_stats(rep, qst2);
                                for (int c2i = 0; c2i < std::min<int>(3, static_cast<int>(cands2.size())); ++c2i) {
                                    std::vector<uint64_t> comb = sol_a.new_vals;
                                    for (uint64_t v : cands2[c2i].new_vals) comb.push_back(v);
                                    if (commit_multi_target_splice(cl.targets, cl_ci.kept_vals_sorted, S_cl,
                                                                   comb, cands2[c2i], false, tag)) {
                                        return true;
                                    }
                                }
                            } else {
                                // Fanout-3 / Fanout-4: query all remaining targets against K_aug
                                std::vector<uint64_t> comb = sol_a.new_vals;
                                int acc_cost = ca;
                                bool ok_all = true;
                                VerifiedBilinearCandidate last_meta = sol_a;
                                for (int ti = 0; ti < k_sz; ++ti) {
                                    if (ti == anchor) continue;
                                    if (sec_since(t0) >= time_budget_sec) { ok_all = false; break; }
                                    int per_b = std::min(10, std::max(1, S_cl - acc_cost));
                                    QueryStats qst_o{};
                                    auto co = oracle.query_target(cl.targets[ti], per_b, &qst_o);
                                    accumulate_query_stats(rep, qst_o);
                                    if (co.empty()) {
                                        if (!direct_cands[ti].empty()) {
                                            for (uint64_t v : direct_cands[ti][0].new_vals) comb.push_back(v);
                                            acc_cost += static_cast<int>(direct_cands[ti][0].net_ops);
                                        } else {
                                            ok_all = false;
                                            break;
                                        }
                                    } else {
                                        for (uint64_t v : co[0].new_vals) comb.push_back(v);
                                        acc_cost += static_cast<int>(co[0].net_ops);
                                        last_meta = co[0];
                                    }
                                }
                                if (ok_all && commit_multi_target_splice(cl.targets, cl_ci.kept_vals_sorted, S_cl,
                                                                         comb, last_meta, false, tag)) {
                                    return true;
                                }
                            }
                        }
                    }
                }
                return false;
            };

            // Try top fanout-2 pairs (balanced per-pass budget so Pass C2 & Pass E1/E2 never starve)
            int max_p = std::min<int>(6, static_cast<int>(pairs.size()));
            int p_off = (pass > 1 && static_cast<int>(pairs.size()) > max_p)
                ? ((pass - 1) * 4) % static_cast<int>(pairs.size()) : 0;
            for (int pi = 0; pi < max_p && !improved_this_pass && sec_since(t0) < time_budget_sec; ++pi) {
                const auto& cl = pairs[(p_off + pi) % static_cast<int>(pairs.size())];
                if (try_cluster(cl, (pass % 2 == 0))) {
                    improved_this_pass = true;
                    stagnant_lateral = 0;
                    need_backbone_sweep = true;
                    break;
                }
            }

            // Try top fanout-3 triples (rotating across passes so ALL triples get explored!)
            int max_t = std::min<int>(4, static_cast<int>(triples.size()));
            int t_off = (pass > 1 && static_cast<int>(triples.size()) > max_t)
                ? ((pass - 1) * 3) % static_cast<int>(triples.size()) : 0;
            for (int ti = 0; ti < max_t && !improved_this_pass && sec_since(t0) < time_budget_sec; ++ti) {
                if (try_cluster(triples[(t_off + ti) % static_cast<int>(triples.size())], (pass % 2 == 0))) {
                    improved_this_pass = true;
                    stagnant_lateral = 0;
                    need_backbone_sweep = true;
                    break;
                }
            }

            // Try top fanout-4 quads (v2, rotating across passes!)
            int max_q = std::min<int>(2, static_cast<int>(quads.size()));
            int q_off = (pass > 1 && static_cast<int>(quads.size()) > max_q)
                ? ((pass - 1) * 2) % static_cast<int>(quads.size()) : 0;
            for (int qi = 0; qi < max_q && !improved_this_pass && sec_since(t0) < time_budget_sec; ++qi) {
                if (try_cluster(quads[(q_off + qi) % static_cast<int>(quads.size())], (pass % 2 == 0))) {
                    improved_this_pass = true;
                    stagnant_lateral = 0;
                    need_backbone_sweep = true;
                    break;
                }
            }
            if (improved_this_pass) continue;
        }

        // Pass C2 (v3 repaired): Cross-Target Disjoint-Pair/Triple New Shared-Hub Discovery!
        // Fixes from v2 telemetry:
        //   1) Raise max_h_cost from 4 -> min(7, S_pair - 3) so 50-60b CF-ratio hubs can actually hit!
        //   2) Batch-evaluate all top hubs on the ALREADY-LOADED K_base first (zero wasted bank builds!).
        //   3) Harvest CF (gain>=8), gcd, |ta-tb|, midpoint (ta+tb)/2, and shared-witness/small-rem hubs!
        if (opts.enable_pass_c2 && sec_since(t0) < time_budget_sec) {
            auto cones_c2 = get_ranked_targets(curr_prog);
            size_t n_top = std::min<size_t>(18, cones_c2.size());
            struct DisjointPair {
                size_t ia;
                size_t ib;
                double score;
                std::vector<uint64_t> cf_hubs;
            };
            std::vector<DisjointPair> dpairs;
            for (size_t i = 0; i < n_top; ++i) {
                if (cones_c2[i].exclusive_ops < 3) break;
                for (size_t j = i + 1; j < n_top; ++j) {
                    if (cones_c2[j].exclusive_ops < 3) break;
                    int priv_sum = cones_c2[i].exclusive_ops + cones_c2[j].exclusive_ops;
                    uint64_t ta = cones_c2[i].target;
                    uint64_t tb = cones_c2[j].target;
                    uint64_t tmax = std::max(ta, tb);
                    uint64_t tmin = std::min(ta, tb);
                    int bmax = bit_length_u64(tmax);
                    int bmin = bit_length_u64(tmin);

                    double cf_bonus = 0.0;
                    std::vector<uint64_t> cf_hubs;
                    uint64_t g = gcd_u64(tmax, tmin);
                    if (g > 3ULL && g < tmin) {
                        cf_bonus += 6.0;
                        cf_hubs.push_back(g);
                    }
                    std::vector<CfConvergent> convs;
                    cf_convergents_u64(tmax, tmin, 2048ULL, convs);
                    for (const auto& pq : convs) {
                        uint64_t p = pq.p;
                        uint64_t q = pq.q;
                        if (p < 2ULL || q < 1ULL) continue;
                        __uint128_t lhs = static_cast<__uint128_t>(q) * static_cast<__uint128_t>(tmax);
                        __uint128_t rhs = static_cast<__uint128_t>(p) * static_cast<__uint128_t>(tmin);
                        __uint128_t diff = (lhs >= rhs) ? (lhs - rhs) : (rhs - lhs);
                        uint64_t d64 = (diff > static_cast<__uint128_t>(UINT64_MAX)) ? UINT64_MAX : static_cast<uint64_t>(diff);
                        int gain = bmax - bit_length_u64(d64);
                        if (gain >= 8) {
                            double b_sc = static_cast<double>(gain) * 0.65;
                            if (b_sc > cf_bonus) cf_bonus = b_sc;
                            uint64_t h1 = (tmax + (p >> 1)) / p;
                            uint64_t h2 = (tmin + (q >> 1)) / q;
                            if (h1 > 3ULL && h1 <= L) cf_hubs.push_back(h1);
                            if (h2 > 3ULL && h2 <= L && h2 != h1) cf_hubs.push_back(h2);
                        }
                    }

                    if (priv_sum < 8 && cf_bonus < 5.0) continue;
                    double scale_bonus = (std::abs(bmax - bmin) <= 3) ? 1.5 : 0.0;
                    double sc = static_cast<double>(priv_sum) + cf_bonus + scale_bonus;
                    dpairs.push_back(DisjointPair{i, j, sc, std::move(cf_hubs)});
                }
            }
            std::sort(dpairs.begin(), dpairs.end(), [](const DisjointPair& a, const DisjointPair& b) {
                return a.score > b.score;
            });

            int max_c2_pairs = std::min<int>(3, static_cast<int>(dpairs.size()));
            int c2_off = (pass > 1 && static_cast<int>(dpairs.size()) > max_c2_pairs)
                ? ((pass - 1) * 2) % static_cast<int>(dpairs.size()) : 0;

            for (int pi = 0; pi < max_c2_pairs && !improved_this_pass && sec_since(t0) < time_budget_sec; ++pi) {
                const auto& dp = dpairs[(c2_off + pi) % static_cast<int>(dpairs.size())];
                uint64_t ta = cones_c2[dp.ia].target;
                uint64_t tb = cones_c2[dp.ib].target;
                std::vector<uint64_t> pair_ts{ta, tb};

                TargetConeInfo pair_ci;
                if (!compute_strip_cone_multi(puzzle, curr_prog, pair_ts, pair_ci)) continue;
                const int S_pair = pair_ci.exclusive_ops;
                if (S_pair < 8) continue;

                int cap = (pass % 2 == 0) ? (opts.enable_windowed_d3 ? d3_wcap : 64) : kMaxK;
                auto K_base = (static_cast<int>(pair_ci.kept_vals_sorted.size()) <= cap)
                    ? pair_ci.kept_vals_sorted
                    : build_scale_focused_pool(puzzle, pair_ci.kept_vals_sorted, ta, cap);
                if (K_base.size() < 4) continue;
                uint8_t c2_wk = ((pass % 2 == 0) && opts.enable_windowed_d3 && pair_ci.kept_vals_sorted.size() > 64) ? WIN_BAND : WIN_FULL;
                ensure_bank(K_base, pair_ts, c2_wk);

                int q_bud = std::min(10, S_pair - 2);
                QueryStats qst_a{}, qst_b{};
                std::vector<SmallRemRecord> sr_a, sr_b;
                auto ca = oracle.query_target(ta, q_bud, &qst_a, &sr_a);
                accumulate_query_stats(rep, qst_a);
                if (sec_since(t0) >= time_budget_sec) break;
                auto cb = oracle.query_target(tb, q_bud, &qst_b, &sr_b);
                accumulate_query_stats(rep, qst_b);

                // Quick direct check first (in case stripping both cones already gave a better pair)
                if (!ca.empty() && !cb.empty() &&
                    static_cast<int>(ca[0].net_ops + cb[0].net_ops) <= S_pair) {
                    std::vector<uint64_t> comb = ca[0].new_vals;
                    for (uint64_t v : cb[0].new_vals) comb.push_back(v);
                    if (commit_multi_target_splice(pair_ts, pair_ci.kept_vals_sorted, S_pair,
                                                   comb, ca[0], true, "pass-c2-direct")) {
                        improved_this_pass = true;
                        stagnant_lateral = 0;
                        need_backbone_sweep = true;
                        break;
                    }
                }

                // Harvest candidate shared hubs H not already in K_base
                std::unordered_set<uint64_t> in_kbase(K_base.begin(), K_base.end());
                std::unordered_map<uint64_t, int> hub_score;
                auto add_hub = [&](uint64_t h, int pts) {
                    if (h <= 3ULL || h > L || h == ta || h == tb || in_kbase.count(h)) return;
                    hub_score[h] += pts;
                };

                // Source 1: CF convergent hubs, |ta - tb|, and midpoint (ta + tb) / 2
                for (uint64_t h : dp.cf_hubs) add_hub(h, 10);
                uint64_t tdiff = (ta > tb) ? (ta - tb) : (tb - ta);
                if (tdiff > 3ULL && tdiff <= L) add_hub(tdiff, 5);
                if (((ta ^ tb) & 1ULL) == 0ULL) {
                    uint64_t mid = (ta / 2ULL) + (tb / 2ULL) + (ta & 1ULL);
                    if (mid > 3ULL && mid <= L) add_hub(mid, 5);
                }

                // Source 2: Partial witnesses of T_a and T_b (strongly boost shared intermediates!)
                std::unordered_set<uint64_t> seen_a, seen_b;
                for (size_t ci = 0; ci < std::min<size_t>(6, ca.size()); ++ci) {
                    for (uint64_t v : ca[ci].new_vals) {
                        if (seen_a.insert(v).second) add_hub(v, 5);
                    }
                }
                for (size_t ci = 0; ci < std::min<size_t>(6, cb.size()); ++ci) {
                    for (uint64_t v : cb[ci].new_vals) {
                        if (seen_b.insert(v).second) add_hub(v, seen_a.count(v) ? 24 : 5);
                    }
                }

                // Source 3: Small-remainder / quotient-peel A, B, P = A*B
                auto harvest_sr = [&](const std::vector<SmallRemRecord>& srs, bool is_b) {
                    for (size_t si = 0; si < std::min<size_t>(6, srs.size()); ++si) {
                        std::vector<uint64_t> tmp;
                        uint64_t av = 0ULL, bv = 0ULL;
                        if (oracle.reconstruct_le2_meta(srs[si].a_meta, av, tmp)) {
                            add_hub(av, (is_b && seen_a.count(av)) ? 18 : 3);
                        }
                        if (oracle.reconstruct_le2_meta(srs[si].b_meta, bv, tmp)) {
                            add_hub(bv, (is_b && seen_a.count(bv)) ? 18 : 3);
                        }
                        if (srs[si].p_val > 3ULL && srs[si].p_val <= L) {
                            add_hub(srs[si].p_val, 3);
                        }
                    }
                };
                harvest_sr(sr_a, false);
                harvest_sr(sr_b, true);

                std::vector<std::pair<int, uint64_t>> ranked_hubs;
                ranked_hubs.reserve(hub_score.size());
                for (const auto& kv : hub_score) ranked_hubs.push_back({kv.second, kv.first});
                std::sort(ranked_hubs.begin(), ranked_hubs.end(), [](const auto& a, const auto& b) {
                    if (a.first != b.first) return a.first > b.first;
                    return a.second < b.second;
                });

                // Batch-first hub filtering on ALREADY-LOADED K_base (0 extra bank builds!)
                // Fix v2 bug: raise max_h_cost from 4 -> min(7, S_pair - 3) so 50-60b CF hubs hit!
                int max_h_eval = std::min<int>(5, static_cast<int>(ranked_hubs.size()));
                int max_h_cost = std::clamp(S_pair - 3, 2, 7);
                struct HitHub {
                    int score;
                    VerifiedBilinearCandidate sol;
                };
                std::vector<HitHub> hitting_hubs;
                for (int hi = 0; hi < max_h_eval && sec_since(t0) < time_budget_sec; ++hi) {
                    uint64_t H = ranked_hubs[hi].second;
                    QueryStats qst_h{};
                    auto ch = oracle.query_target(H, max_h_cost, &qst_h);
                    accumulate_query_stats(rep, qst_h);
                    if (!ch.empty() && !ch[0].new_vals.empty() && static_cast<int>(ch[0].new_vals.size()) <= max_h_cost) {
                        hitting_hubs.push_back(HitHub{ranked_hubs[hi].first, std::move(ch[0])});
                    }
                }
                std::sort(hitting_hubs.begin(), hitting_hubs.end(), [](const HitHub& a, const HitHub& b) {
                    if (a.sol.net_ops != b.sol.net_ops) return a.sol.net_ops < b.sol.net_ops;
                    return a.score > b.score;
                });

                int max_hub_banks = std::min<int>(2, static_cast<int>(hitting_hubs.size()));
                for (int hi = 0; hi < max_hub_banks && !improved_this_pass && sec_since(t0) < time_budget_sec; ++hi) {
                    const auto& hsol = hitting_hubs[hi].sol;
                    int cH = static_cast<int>(hsol.new_vals.size());

                    // Augment K_hub = K_base U new_vals_H
                    std::vector<uint64_t> K_hub = K_base;
                    for (uint64_t v : hsol.new_vals) K_hub.push_back(v);
                    std::sort(K_hub.begin(), K_hub.end());
                    K_hub.erase(std::unique(K_hub.begin(), K_hub.end()), K_hub.end());
                    if (static_cast<int>(K_hub.size()) > kMaxK) K_hub.resize(kMaxK);

                    ensure_bank(K_hub, pair_ts);

                    int rem_bud = std::min(10, S_pair - cH);
                    if (rem_bud < 2) continue;
                    QueryStats qha{}, qhb{};
                    auto ha = oracle.query_target(ta, rem_bud, &qha);
                    accumulate_query_stats(rep, qha);
                    if (ha.empty() || sec_since(t0) >= time_budget_sec) continue;

                    int rem_b = std::min(10, S_pair - cH - static_cast<int>(ha[0].net_ops));
                    if (rem_b < 1) rem_b = std::min(10, S_pair - cH);
                    auto hb = oracle.query_target(tb, rem_b, &qhb);
                    accumulate_query_stats(rep, qhb);
                    if (hb.empty()) continue;

                    int na = std::min<int>(2, static_cast<int>(ha.size()));
                    int nb = std::min<int>(2, static_cast<int>(hb.size()));
                    for (int ai = 0; ai < na && !improved_this_pass; ++ai) {
                        for (int bi = 0; bi < nb && !improved_this_pass; ++bi) {
                            std::vector<uint64_t> comb = hsol.new_vals;
                            for (uint64_t v : ha[ai].new_vals) comb.push_back(v);
                            for (uint64_t v : hb[bi].new_vals) comb.push_back(v);
                            if (commit_multi_target_splice(pair_ts, pair_ci.kept_vals_sorted, S_pair,
                                                           comb, ha[ai], true, "pass-c2-hub")) {
                                improved_this_pass = true;
                                stagnant_lateral = 0;
                                need_backbone_sweep = true;
                                break;
                            }
                        }
                    }

                    // Opportunistic Disjoint-Triple extension: if H helped both T_a and T_b (within +1 of S_pair),
                    // check if a 3rd high-cost target T_c also benefits from the ALREADY-LOADED K_hub!
                    if (!improved_this_pass &&
                        cH + static_cast<int>(ha[0].net_ops) + static_cast<int>(hb[0].net_ops) <= S_pair + 1 &&
                        sec_since(t0) < time_budget_sec) {
                        for (size_t ic = 0; ic < std::min<size_t>(10, cones_c2.size()) && !improved_this_pass; ++ic) {
                            if (ic == dp.ia || ic == dp.ib) continue;
                            if (cones_c2[ic].exclusive_ops < 5) continue;
                            uint64_t tc = cones_c2[ic].target;
                            QueryStats qhc{};
                            auto hc = oracle.query_target(tc, cones_c2[ic].exclusive_ops - 1, &qhc);
                            accumulate_query_stats(rep, qhc);
                            if (hc.empty()) continue;

                            std::vector<uint64_t> tri_ts{ta, tb, tc};
                            TargetConeInfo tri_ci;
                            if (!compute_strip_cone_multi(puzzle, curr_prog, tri_ts, tri_ci)) continue;
                            std::vector<uint64_t> comb3 = hsol.new_vals;
                            for (uint64_t v : ha[0].new_vals) comb3.push_back(v);
                            for (uint64_t v : hb[0].new_vals) comb3.push_back(v);
                            for (uint64_t v : hc[0].new_vals) comb3.push_back(v);
                            if (commit_multi_target_splice(tri_ts, tri_ci.kept_vals_sorted, tri_ci.exclusive_ops,
                                                           comb3, hc[0], true, "pass-c2-triple")) {
                                improved_this_pass = true;
                                stagnant_lateral = 0;
                                need_backbone_sweep = true;
                                break;
                            }
                        }
                    }
                }
            }
            if (improved_this_pass) continue;
        }

        // Pass B: Focused Per-Target Windowed-K Deep Polish & Lateral Escape (top 10 expensive targets)
        auto cones = get_ranked_targets(curr_prog);
        if (cones.empty() && !had_backbone_work) break;

        if (pass > 1 && cones.size() > 2) {
            size_t top_n = std::min<size_t>(cones.size(), 14);
            for (size_t i = 0; i < top_n; ++i) {
                size_t j = static_cast<size_t>(rng.randint(static_cast<int>(i), static_cast<int>(top_n - 1)));
                if (std::abs(cones[i].exclusive_ops - cones[j].exclusive_ops) <= 2) {
                    std::swap(cones[i], cones[j]);
                }
            }
        }

        size_t per_target_limit = std::min<size_t>(cones.size(), 10);
        for (size_t idx = 0; idx < per_target_limit; ++idx) {
            const auto& ci = cones[idx];
            if (sec_since(t0) >= time_budget_sec) break;
            if (ci.exclusive_ops < 3) continue;

            WindowedKPools wpools;
            build_windowed_k_pools(puzzle, curr_prog, ci.kept_vals_sorted, ci.target, wpools,
                                   opts.enable_windowed_d3 ? d3_wcap : 48);
            auto K_full = (static_cast<int>(ci.kept_vals_sorted.size()) <= kMaxK)
                ? ci.kept_vals_sorted
                : build_scale_focused_pool(puzzle, ci.kept_vals_sorted, ci.target, kMaxK);

            std::vector<std::pair<std::vector<uint64_t>, uint8_t>> pools;
            std::unordered_set<uint64_t> seen_h;
            auto add_pool = [&](const std::vector<uint64_t>& p, uint8_t wk) {
                if (p.size() < 4) return;
                uint64_t h = hash_vec(p);
                if (seen_h.insert(h).second) pools.push_back({p, wk});
            };
            if (opts.enable_windowed_d3) {
                // Upgrade 1: Multi-window <=60 D3 Bloom sweeps (W_live, W_band, W_tail/W_core) + K_full
                add_pool(wpools.K_local, WIN_LIVE);
                add_pool(wpools.K_band, WIN_BAND);
                if (pass % 2 == 1) add_pool(wpools.K_tail, WIN_TAIL);
                else add_pool(wpools.K_core, WIN_CORE);
                if (pass % 2 == 1 || K_full.size() <= 64) add_pool(K_full, WIN_FULL);
            } else {
                add_pool(wpools.K_local, WIN_FULL);
                if (pass % 2 == 1) add_pool(K_full, WIN_FULL);
                else add_pool(wpools.K_tail, WIN_FULL);
            }

            bool target_changed = false;
            std::vector<VerifiedBilinearCandidate> lateral_buf;
            bool decomp_mode = opts.enable_peak_decomp && (curr_peak >= std::max(1, R - 1));

            for (const auto& pw : pools) {
                if (sec_since(t0) >= time_budget_sec) break;
                ensure_bank(pw.first, {ci.target}, pw.second);

                int budget = (opts.enable_lateral_walk || decomp_mode) ? ci.exclusive_ops : (ci.exclusive_ops - 1);
                QueryStats qst{};
                auto cands = oracle.query_target(ci.target, budget, &qst);
                accumulate_query_stats(rep, qst);

                if (cands.empty()) continue;

                if (cands[0].net_ops < ci.exclusive_ops || decomp_mode) {
                    bool was_strict = false, was_decomp = false;
                    if (try_apply_candidates(ci.target, ci.exclusive_ops, cands, true, was_strict, &was_decomp)) {
                        improved_this_pass = true;
                        stagnant_lateral = 0;
                        need_backbone_sweep = true;
                        target_changed = true;
                        break;
                    }
                }

                if (opts.enable_lateral_walk && lateral_buf.size() < 6) {
                    for (const auto& c : cands) {
                        if (c.net_ops == ci.exclusive_ops) {
                            lateral_buf.push_back(c);
                            if (lateral_buf.size() >= 6) break;
                        }
                    }
                }
            }

            if (target_changed) break;

            if (opts.enable_lateral_walk && !lateral_buf.empty() && ci.exclusive_ops >= 5 &&
                rng.uniform() < 0.45) {
                bool was_strict = false, was_decomp = false;
                if (try_apply_candidates(ci.target, ci.exclusive_ops, lateral_buf, false, was_strict, &was_decomp)) {
                    if (was_decomp) stagnant_lateral = 0;
                    else ++stagnant_lateral;
                    need_backbone_sweep = true;
                    break;
                }
            }
        }

        if (!improved_this_pass) {
            // Pass E1 Lateral Backbone Escape: when leaf lateral walk did not fire (e.g. backbone-dominated DAGs
            // like struct_hard20 where leaf S <= 4), perturb ONE internal hub at equal cost with a genuinely
            // distinct intermediate set so subsequent passes see brand-new K_safe values!
            if (opts.enable_lateral_walk && opts.enable_backbone_pass && opts.enable_pass_e1 &&
                sec_since(t0) < time_budget_sec) {
                auto e1_lat = find_internal_e1_candidates(puzzle, curr_prog, true);
                if (!e1_lat.empty()) {
                    // Pick a random high-leverage internal hub from top 16
                    int pool_n = std::min<int>(16, static_cast<int>(e1_lat.size()));
                    int start_idx = rng.randint(0, pool_n - 1);
                    bool did_e1_lat = false;
                    for (int tries = 0; tries < std::min(3, pool_n) && !did_e1_lat && sec_since(t0) < time_budget_sec; ++tries) {
                        const auto& ec = e1_lat[(start_idx + tries) % pool_n];
                        if (ec.excl_ops < 2) continue;
                        uint64_t u_val = ec.cut_vals[0];
                        std::vector<uint64_t> K_lat = (ec.k_prefix_sorted.size() >= 4 && ec.k_prefix_sorted.size() <= 64)
                            ? ec.k_prefix_sorted
                            : ((static_cast<int>(ec.k_safe_sorted.size()) <= kMaxK)
                                ? ec.k_safe_sorted
                                : build_scale_focused_pool(puzzle, ec.k_safe_sorted, u_val, kMaxK));
                        if (K_lat.size() < 4) continue;
                        ensure_bank(K_lat, {u_val});
                        QueryStats qst_l{};
                        ++rep.warm_e1_queries;
                        auto clat = oracle.query_target(u_val, ec.excl_ops, &qst_l);
                        accumulate_query_stats(rep, qst_l);
                        // Collect distinct equal-cost candidates
                        for (size_t ci = 0; ci < std::min<size_t>(6, clat.size()); ++ci) {
                            if (static_cast<int>(clat[ci].net_ops) != ec.excl_ops) continue;
                            std::vector<santa2026::Instruction> next_p;
                            int pk = 999, remats = 0;
                            int max_final = static_cast<int>(curr_prog.size());
                            if (try_splice_internal_cut(puzzle, curr_prog, ec.cut_nodes, ec.cut_vals,
                                                        clat[ci].new_vals, 0, max_final,
                                                        rng.next(), next_p, pk, remats, false)) {
                                next_p = prune_dead_ops(puzzle, next_p);
                                auto vr = santa2026::verify_program(puzzle, next_p, false);
                                if (!vr.valid) continue;
                                if (next_p.size() > curr_prog.size()) continue;
                                // Verify DAG actually changed (at least one different instruction)
                                if (next_p.size() == curr_prog.size()) {
                                    bool same = true;
                                    for (size_t k = 0; k < next_p.size(); ++k) {
                                        if (next_p[k].op != curr_prog[k].op ||
                                            next_p[k].d != curr_prog[k].d ||
                                            next_p[k].i != curr_prog[k].i ||
                                            next_p[k].j != curr_prog[k].j) { same = false; break; }
                                    }
                                    if (same) continue;
                                }
                                int npk = 999, napk = 999999, nnpk = 999999;
                                compute_prog_pressure(puzzle, next_p, npk, napk, nnpk);
                                int ops_saved = std::max(0, static_cast<int>(curr_prog.size()) - static_cast<int>(next_p.size()));
                                bool shorter = next_p.size() < curr_prog.size();
                                curr_prog = std::move(next_p);
                                curr_peak = npk;
                                curr_at_peak = napk;
                                curr_near_peak = nnpk;
                                if (shorter) {
                                    ++rep.warm_strict_wins;
                                    ++rep.warm_e1_wins;
                                    if (clat[ci].r_src == 2 || clat[ci].r_src == 3) ++rep.warm_e1_d3_wins;
                                    record_win_meta(rep, clat[ci], ops_saved);
                                    stagnant_lateral = 0;
                                    if (is_better_best(curr_prog.size(), curr_peak, curr_at_peak, curr_near_peak)) {
                                        best_prog = curr_prog;
                                        best_peak = curr_peak;
                                        best_at_peak = curr_at_peak;
                                        best_near_peak = curr_near_peak;
                                    }
                                } else {
                                    ++rep.warm_lateral_moves;
                                    ++stagnant_lateral;
                                }
                                need_backbone_sweep = true;
                                did_e1_lat = true;
                                break;
                            }
                        }
                    }
                }
            }
            if (stagnant_lateral >= opts.max_lateral_without_best) {
                curr_prog = best_prog;
                curr_peak = best_peak;
                curr_at_peak = best_at_peak;
                curr_near_peak = best_near_peak;
                stagnant_lateral = 0;
                need_backbone_sweep = true;
            }
            // Stop early if no lateral walk and we've completed enough passes to sweep backbone + leaves
            if (!opts.enable_lateral_walk && pass >= (had_backbone_work ? 6 : 2)) break;
            if (cones.empty() && had_backbone_work && pass >= 10) break;
        }
    }
}

// ============================================================================
// Mode 2: Cold-Start Scale-Engineered Bank + Progressive Bilinear-MITM
// ============================================================================

struct ScaleBank {
    std::vector<uint64_t> values;  // ordered: starts first, then built values
    std::vector<SsaOp> ssa_ops;    // ops building values[S .. M-1]
};

// Build a scale-engineered bank K of size target_M in (target_M - S) ops (1 op per new bank entry!)
ScaleBank build_scale_engineered_bank(
    const santa2026::Puzzle& puzzle,
    int target_M,
    int template_id,
    Rng64& rng) {
    const int S = static_cast<int>(puzzle.starting_values.size());
    const uint64_t L = static_cast<uint64_t>(puzzle.value_limit);

    // Compute target bit-width distribution
    std::vector<int> t_bits;
    t_bits.reserve(puzzle.targets.size());
    int max_b = 8;
    for (int64_t ts : puzzle.targets) {
        int b = bit_length_u64(static_cast<uint64_t>(ts));
        t_bits.push_back(b);
        if (b > max_b) max_b = b;
    }
    std::sort(t_bits.begin(), t_bits.end());
    int med_b = t_bits.empty() ? max_b : t_bits[t_bits.size() / 2];

    ScaleBank bank;
    std::unordered_set<uint64_t> in_bank;
    for (int i = 0; i < S; ++i) {
        uint64_t v = static_cast<uint64_t>(puzzle.starting_values[i]);
        bank.values.push_back(v);
        in_bank.insert(v);
    }

    auto append_bank_op = [&](char op, int ida, int idb, uint64_t v) {
        bank.ssa_ops.push_back(SsaOp{op, ida, idb, v});
        bank.values.push_back(v);
        in_bank.insert(v);
    };

    // Always include 1 = s0 / s0 if not in starts (1 op, essential for +/-1 and small scales!)
    if (!in_bank.count(1ULL) && static_cast<int>(bank.values.size()) < target_M && S > 0) {
        append_bank_op('/', 0, 0, 1ULL);
    }

    int rem_slots = target_M - static_cast<int>(bank.values.size());
    if (rem_slots <= 0) return bank;

    // Build desired bit-width schedule according to template_id (ordered small -> large!)
    std::vector<int> want_bits;
    want_bits.reserve(static_cast<size_t>(rem_slots));

    int b_qtr = std::max(4, max_b / 4);
    int b_half = std::max(6, max_b / 2);
    int b_3q = std::max(8, (3 * max_b) / 4 - 2);
    int b_small_hi = std::min(11, std::max(4, b_qtr - 1));

    int n_small = 0, n_qtr = 0, n_half = 0, n_3q = 0;
    switch (template_id % 4) {
        case 0:  // Balanced Bilinear (b/4 + b/2 + 3b/4)
            n_small = std::max(2, (rem_slots * 22) / 100);
            n_qtr   = std::max(2, (rem_slots * 28) / 100);
            n_half  = std::max(2, (rem_slots * 35) / 100);
            n_3q    = std::max(0, rem_slots - n_small - n_qtr - n_half);
            break;
        case 1:  // Heavy sqrt(T) Specialist (maximizes D2 density near sqrt(T))
            n_small = std::max(2, (rem_slots * 18) / 100);
            n_qtr   = std::max(2, (rem_slots * 24) / 100);
            n_half  = std::max(3, (rem_slots * 48) / 100);
            n_3q    = std::max(0, rem_slots - n_small - n_qtr - n_half);
            break;
        case 2:  // Ceiling-Aware Small-Multiplier Bank (boosts Kernel 2 T*k <= L)
            n_small = std::max(3, (rem_slots * 34) / 100);
            n_qtr   = std::max(2, (rem_slots * 24) / 100);
            n_half  = std::max(2, (rem_slots * 32) / 100);
            n_3q    = std::max(0, rem_slots - n_small - n_qtr - n_half);
            break;
        default:  // Target-Informed Multi-Scale Bank (ideal for mixed bit-widths)
            n_small = std::max(2, (rem_slots * 20) / 100);
            n_qtr   = std::max(2, (rem_slots * 25) / 100);
            n_half  = std::max(3, (rem_slots * 40) / 100);
            n_3q    = std::max(0, rem_slots - n_small - n_qtr - n_half);
            break;
    }

    for (int i = 0; i < n_small; ++i) {
        int b = 2 + ((b_small_hi - 2) * i) / std::max(1, n_small - 1);
        want_bits.push_back(std::clamp(b, 2, max_b - 1));
    }
    for (int i = 0; i < n_qtr; ++i) {
        int off = -3 + (6 * i) / std::max(1, n_qtr - 1);
        want_bits.push_back(std::clamp(b_qtr + off, 3, max_b - 1));
    }
    for (int i = 0; i < n_half; ++i) {
        int base_h = (template_id % 4 == 3 && !t_bits.empty())
            ? (t_bits[(static_cast<size_t>(i) * t_bits.size()) / static_cast<size_t>(std::max(1, n_half))] / 2)
            : b_half;
        int off = -4 + (8 * i) / std::max(1, n_half - 1);
        want_bits.push_back(std::clamp(base_h + off, 4, max_b - 1));
    }
    for (int i = 0; i < n_3q; ++i) {
        int off = -3 + (6 * i) / std::max(1, n_3q - 1);
        want_bits.push_back(std::clamp(b_3q + off, std::min(med_b / 2, max_b - 1), max_b - 1));
    }
    std::sort(want_bits.begin(), want_bits.end());

    // Track bit-bucket counts and small-prime residue counts for entropy maximization
    int bit_counts[65] = {0};
    int mod3_cnt[3] = {0}, mod5_cnt[5] = {0}, mod7_cnt[7] = {0};
    for (uint64_t v : bank.values) {
        ++bit_counts[std::clamp(bit_length_u64(v), 0, 64)];
        ++mod3_cnt[v % 3ULL];
        ++mod5_cnt[v % 5ULL];
        ++mod7_cnt[v % 7ULL];
    }

    // Greedily build each slot in 1 op from current bank.values
    for (int wb : want_bits) {
        int cur_n = static_cast<int>(bank.values.size());
        struct Cand {
            double score;
            char op;
            int ia;
            int ib;
            uint64_t val;
        };
        Cand best{-1e18, '+', 0, 0, 0ULL};
        bool found = false;

        auto consider = [&](char op, int ia, int ib, uint64_t v) {
            if (v == 0ULL || v > L || in_bank.count(v)) return;
            int b = bit_length_u64(v);
            double sc = -3.2 * std::abs(b - wb);
            // Prefer under-populated bit buckets
            sc -= 0.7 * bit_counts[std::clamp(b, 0, 64)];
            // Reward odd / non-power-of-two / diverse residues mod 3,5,7 (higher D1/D2 entropy!)
            if ((v & 1ULL) != 0ULL) sc += 1.1;
            if ((v & (v - 1ULL)) != 0ULL) sc += 0.8;
            sc -= 0.15 * mod3_cnt[v % 3ULL] + 0.15 * mod5_cnt[v % 5ULL] + 0.15 * mod7_cnt[v % 7ULL];
            // Small randomized jitter so restarts explore genuinely distinct banks
            sc += rng.uniform() * 1.8;
            if (!found || sc > best.score) {
                found = true;
                best = Cand{sc, op, ia, ib, v};
            }
        };

        for (int i = 0; i < cur_n; ++i) {
            uint64_t a = bank.values[i];
            if (a <= L - a) consider('+', i, i, a + a);
            uint64_t sq = 0ULL;
            if (a >= 2ULL && mul_le_limit(a, a, L, sq)) consider('*', i, i, sq);
            for (int j = i + 1; j < cur_n; ++j) {
                uint64_t b = bank.values[j];
                if (a <= L - b) consider('+', i, j, a + b);
                if (a > b) consider('-', i, j, a - b);
                else if (b > a) consider('-', j, i, b - a);
                uint64_t p = 0ULL;
                if (a >= 2ULL && b >= 2ULL && mul_le_limit(a, b, L, p)) consider('*', i, j, p);
                if (b >= 2ULL && (a % b) == 0ULL) consider('/', i, j, a / b);
                if (a >= 2ULL && (b % a) == 0ULL) consider('/', j, i, b / a);
            }
        }

        if (!found) break;
        append_bank_op(best.op, best.ia, best.ib, best.val);
        int b = std::clamp(bit_length_u64(best.val), 0, 64);
        ++bit_counts[b];
        ++mod3_cnt[best.val % 3ULL];
        ++mod5_cnt[best.val % 5ULL];
        ++mod7_cnt[best.val % 7ULL];
    }
    return bank;
}

// Helper: append ordered new_vals into an SSA sequence using currently active SSA nodes
bool append_new_vals_to_ssa(
    int S,
    uint64_t L,
    const std::unordered_map<uint64_t, int>& active_val_to_ssa,
    const std::vector<uint64_t>& new_vals,
    std::vector<SsaOp>& ssa_seq,
    std::unordered_map<uint64_t, int>& out_new_ids) {
    out_new_ids.clear();
    std::unordered_map<uint64_t, int> avail = active_val_to_ssa;
    std::vector<SsaOp> patch;
    patch.reserve(new_vals.size());

    for (uint64_t v : new_vals) {
        if (avail.count(v)) {
            out_new_ids[v] = avail[v];
            continue;
        }
        bool found = false;
        SsaOp op{'+', 0, 0, v};
        if (v == 1ULL && !avail.empty()) {
            int any_id = avail.begin()->second;
            op = SsaOp{'/', any_id, any_id, 1ULL};
            found = true;
        } else {
            for (const auto& kv : avail) {
                uint64_t a = kv.first;
                int ida = kv.second;
                if (v > a) {
                    auto it = avail.find(v - a);
                    if (it != avail.end()) { op = SsaOp{'+', ida, it->second, v}; found = true; break; }
                }
                if (v <= L - a) {
                    auto it = avail.find(v + a);
                    if (it != avail.end()) { op = SsaOp{'-', it->second, ida, v}; found = true; break; }
                }
                if (a > v) {
                    auto it = avail.find(a - v);
                    if (it != avail.end()) { op = SsaOp{'-', ida, it->second, v}; found = true; break; }
                }
                if (a >= 2ULL && (v % a) == 0ULL) {
                    auto it = avail.find(v / a);
                    if (it != avail.end()) { op = SsaOp{'*', ida, it->second, v}; found = true; break; }
                }
                uint64_t va = 0ULL;
                if (a >= 2ULL && mul_le_limit(v, a, L, va)) {
                    auto it = avail.find(va);
                    if (it != avail.end()) { op = SsaOp{'/', it->second, ida, v}; found = true; break; }
                }
            }
        }
        if (!found) return false;
        int nid = S + static_cast<int>(ssa_seq.size() + patch.size());
        patch.push_back(op);
        avail[v] = nid;
        out_new_ids[v] = nid;
    }

    for (const auto& op : patch) ssa_seq.push_back(op);
    return true;
}

// Helper: emit a single target via ceiling-safe binary chain from active SSA nodes (always succeeds!)
bool emit_binary_target_to_ssa(
    int S,
    uint64_t L,
    uint64_t target,
    const std::unordered_map<uint64_t, int>& active_val_to_ssa,
    std::vector<SsaOp>& ssa_seq) {
    if (active_val_to_ssa.count(target)) return true;
    int id_one = -1;
    auto it1 = active_val_to_ssa.find(1ULL);
    if (it1 != active_val_to_ssa.end()) {
        id_one = it1->second;
    } else if (!active_val_to_ssa.empty()) {
        int any_id = active_val_to_ssa.begin()->second;
        id_one = S + static_cast<int>(ssa_seq.size());
        ssa_seq.push_back(SsaOp{'/', any_id, any_id, 1ULL});
    } else {
        return false;
    }

    // Start from the largest active value <= target if helpful, else from 1
    int cur_id = id_one;
    uint64_t cur_v = 1ULL;
    int msb = bit_length_u64(target) - 1;
    for (int b = msb - 1; b >= 0; --b) {
        if (cur_v > L - cur_v) return false;
        int nxt = S + static_cast<int>(ssa_seq.size());
        cur_v += cur_v;
        ssa_seq.push_back(SsaOp{'+', cur_id, cur_id, cur_v});
        cur_id = nxt;
        if ((target >> b) & 1ULL) {
            if (cur_v > L - 1ULL) return false;
            int nxt2 = S + static_cast<int>(ssa_seq.size());
            cur_v += 1ULL;
            ssa_seq.push_back(SsaOp{'+', cur_id, id_one, cur_v});
            cur_id = nxt2;
        }
    }
    return cur_v == target;
}

}  // namespace

bool run_cold_start_restart(
    const santa2026::Puzzle& puzzle,
    GpuBilinearOracle& oracle,
    int restart_idx,
    uint64_t seed,
    double time_limit_sec,
    PuzzleReport& stats_out,
    std::vector<santa2026::Instruction>& out_prog) {
    auto t0 = Clock::now();
    const int S = static_cast<int>(puzzle.starting_values.size());
    const int R = puzzle.registers;
    const uint64_t L = static_cast<uint64_t>(puzzle.value_limit);
    Rng64 rng(seed ^ (static_cast<uint64_t>(restart_idx + 1) * 0x9e3779b97f4a7c15ULL));

    int max_b = 8;
    for (int64_t ts : puzzle.targets) max_b = std::max(max_b, bit_length_u64(static_cast<uint64_t>(ts)));
    const int nt = static_cast<int>(puzzle.targets.size());

    // Choose bank size M <= R - 5 (leaving >= 5 scratch registers so peak_live <= R ALWAYS!)
    int max_safe_M = std::max(S + 2, R - 5);
    int target_M = max_safe_M;
    if (max_b <= 26) {
        int choices[] = {12, 16, 20, 14};
        target_M = std::min(max_safe_M, choices[restart_idx % 4]);
    } else if (max_b <= 40) {
        int choices[] = {22, 26, 30, 24};
        target_M = std::min(max_safe_M, choices[restart_idx % 4]);
    } else if (nt <= 14) {
        int choices[] = {26, 30, 34, 28};
        target_M = std::min(max_safe_M, choices[restart_idx % 4]);
    } else {
        // 50-60b, 15-32 targets: sweet spot M in [32..42]
        int choices[] = {36, 40, 34, 42, 38, 32};
        target_M = std::min(max_safe_M, choices[restart_idx % 6]);
    }
    target_M = std::max(target_M, std::min(max_safe_M, S + 2));

    ScaleBank bank = build_scale_engineered_bank(puzzle, target_M, restart_idx, rng);

    // Initialize SSA sequence and active bank map (value -> SSA node id)
    std::vector<SsaOp> ssa_seq = bank.ssa_ops;
    std::unordered_map<uint64_t, int> active_map;
    for (int i = 0; i < static_cast<int>(bank.values.size()); ++i) {
        active_map[bank.values[i]] = i;
    }

    // Track unsolved targets
    std::vector<uint64_t> unsolved;
    for (int64_t ts : puzzle.targets) {
        uint64_t tv = static_cast<uint64_t>(ts);
        if (!active_map.count(tv)) unsolved.push_back(tv);
    }
    // Remove duplicate targets if any
    std::sort(unsolved.begin(), unsolved.end());
    unsolved.erase(std::unique(unsolved.begin(), unsolved.end()), unsolved.end());

    // Progressive Bilinear-MITM solving loop!
    int bank_evolutions = 0;
    while (!unsolved.empty() && sec_since(t0) < time_limit_sec) {
        std::vector<uint64_t> K_active;
        K_active.reserve(active_map.size());
        for (const auto& kv : active_map) K_active.push_back(kv.first);
        std::sort(K_active.begin(), K_active.end());

        auto bst = oracle.build_bank(K_active, L);
        accumulate_build_stats(stats_out, bst);

        struct TargetHit {
            uint64_t target;
            bool has_cand = false;
            VerifiedBilinearCandidate best_cand;
            std::vector<SmallRemRecord> small_rems;
        };
        std::vector<TargetHit> results(unsolved.size());

        int min_ops_found = 999;
        for (size_t i = 0; i < unsolved.size(); ++i) {
            results[i].target = unsolved[i];
            QueryStats qst{};
            auto cands = oracle.query_target(unsolved[i], 10, &qst, &results[i].small_rems);
            accumulate_query_stats(stats_out, qst);
            if (!cands.empty()) {
                results[i].has_cand = true;
                results[i].best_cand = std::move(cands[0]);
                if (results[i].best_cand.net_ops < min_ops_found) {
                    min_ops_found = results[i].best_cand.net_ops;
                }
            }
        }

        // Collect all solved targets whose cost is <= threshold (commit cheapest batch!)
        std::vector<size_t> to_commit;
        int commit_thresh = (min_ops_found <= 6) ? 7 : ((min_ops_found <= 8) ? 8 : min_ops_found);
        for (size_t i = 0; i < results.size(); ++i) {
            if (results[i].has_cand && results[i].best_cand.net_ops <= commit_thresh) {
                to_commit.push_back(i);
            }
        }

        // Sort to_commit by ascending net_ops
        std::sort(to_commit.begin(), to_commit.end(), [&](size_t a, size_t b) {
            return results[a].best_cand.net_ops < results[b].best_cand.net_ops;
        });

        // If we haven't evolved the bank yet and some targets remain expensive (>= 9 ops or unsolved),
        // commit up to half (or up to 10 cheap hits), swap 2 newly computed targets/helpers into K_active,
        // and re-query the remaining unsolved targets!
        bool will_evolve = (bank_evolutions < 5) &&
                           (to_commit.size() < unsolved.size()) &&
                           (sec_since(t0) < time_limit_sec * 0.85);
        if (will_evolve && to_commit.size() > 10) {
            to_commit.resize(10);
        }

        std::unordered_set<uint64_t> committed_targets;
        std::vector<std::pair<uint64_t, int>> newly_born_candidates;

        for (size_t idx : to_commit) {
            const auto& th = results[idx];
            std::unordered_map<uint64_t, int> new_ids;
            if (append_new_vals_to_ssa(S, L, active_map, th.best_cand.new_vals, ssa_seq, new_ids)) {
                committed_targets.insert(th.target);
                record_win_meta(stats_out, th.best_cand);
                for (const auto& kv : new_ids) {
                    if (!active_map.count(kv.first)) {
                        newly_born_candidates.push_back(kv);
                    }
                }
            }
        }

        // If NO target got a direct <=10-op hit, solve the remaining targets via 1-step Small-Remainder MITM
        // (querying the smallest r = |T - A*B| against the ALREADY-LOADED GPU oracle!) or Horner fallback!
        if (committed_targets.empty()) {
            for (const auto& th : results) {
                bool solved_rem = false;
                VerifiedBilinearCandidate best_rem_cand;
                best_rem_cand.net_ops = 99;

                int n_sr = std::min<int>(12, static_cast<int>(th.small_rems.size()));
                for (int sri = 0; sri < n_sr; ++sri) {
                    const auto& sr = th.small_rems[sri];
                    QueryStats qst_r{};
                    auto r_cands = oracle.query_target(sr.r_val, 9, &qst_r);
                    accumulate_query_stats(stats_out, qst_r);
                    if (r_cands.empty()) continue;

                    // Reconstruct A, B, P=A*B, r_cands[0], T = P +- r
                    std::vector<uint64_t> seq;
                    uint64_t Av = 0ULL, Bv = 0ULL;
                    if (!oracle.reconstruct_le2_meta(sr.a_meta, Av, seq)) continue;
                    if (!oracle.reconstruct_le2_meta(sr.b_meta, Bv, seq)) continue;
                    uint64_t Pv = 0ULL;
                    if (!eval_op_u64(OP_MUL, Av, Bv, L, Pv)) continue;
                    seq.push_back(Pv);
                    for (uint64_t rv : r_cands[0].new_vals) seq.push_back(rv);
                    uint64_t chk = 0ULL;
                    bool ok = (sr.dir_flag == 0)
                        ? eval_op_u64(static_cast<OpCode>(sr.combine_op), Pv, sr.r_val, L, chk)
                        : eval_op_u64(static_cast<OpCode>(sr.combine_op), sr.r_val, Pv, L, chk);
                    if (!ok || chk != th.target) continue;
                    seq.push_back(th.target);

                    // Deduplicate against active_map
                    std::vector<uint64_t> dedup;
                    std::unordered_set<uint64_t> seen;
                    for (uint64_t v : seq) {
                        if (!active_map.count(v) && seen.insert(v).second) dedup.push_back(v);
                    }
                    if (dedup.size() < best_rem_cand.net_ops) {
                        best_rem_cand.target = th.target;
                        best_rem_cand.kernel_id = KERN_BILINEAR;
                        best_rem_cand.r_src = r_cands[0].r_src;
                        best_rem_cand.net_ops = static_cast<uint8_t>(std::min<size_t>(255, dedup.size()));
                        best_rem_cand.new_vals = std::move(dedup);
                        solved_rem = true;
                    }
                }

                if (solved_rem) {
                    std::unordered_map<uint64_t, int> new_ids;
                    if (append_new_vals_to_ssa(S, L, active_map, best_rem_cand.new_vals, ssa_seq, new_ids)) {
                        committed_targets.insert(th.target);
                        ++stats_out.cold_targets_via_rem_mitm;
                        record_win_meta(stats_out, best_rem_cand);
                        continue;
                    }
                }
                // Ultimate ceiling-safe binary fallback
                if (emit_binary_target_to_ssa(S, L, th.target, active_map, ssa_seq)) {
                    committed_targets.insert(th.target);
                    ++stats_out.cold_targets_via_horner;
                }
            }
        }

        // Remove committed targets from unsolved
        std::vector<uint64_t> next_unsolved;
        for (uint64_t tv : unsolved) {
            if (!committed_targets.count(tv)) next_unsolved.push_back(tv);
        }
        unsolved.swap(next_unsolved);

        // Evolve active bank K_active (0 extra ops, 0 extra register pressure!)
        if (!unsolved.empty() && !newly_born_candidates.empty() && bank_evolutions < 5) {
            ++bank_evolutions;
            // Pick up to 3 newly born values near median sqrt(remaining targets)
            int rem_max_b = 8;
            for (uint64_t tv : unsolved) rem_max_b = std::max(rem_max_b, bit_length_u64(tv));
            int want_b = rem_max_b / 2;

            std::sort(newly_born_candidates.begin(), newly_born_candidates.end(),
                      [&](const auto& a, const auto& b) {
                          return std::abs(bit_length_u64(a.first) - want_b) <
                                 std::abs(bit_length_u64(b.first) - want_b);
                      });

            int swaps = 0;
            for (const auto& nb : newly_born_candidates) {
                if (swaps >= 3) break;
                if (active_map.count(nb.first)) continue;
                if (static_cast<int>(active_map.size()) < max_safe_M) {
                    active_map[nb.first] = nb.second;
                    ++swaps;
                } else {
                    // Evict one non-unit entry from the most crowded bit-bucket (never evict 1!)
                    int b_cnt[65] = {0};
                    for (const auto& kv : active_map) ++b_cnt[std::clamp(bit_length_u64(kv.first), 0, 64)];
                    uint64_t evict_v = 0ULL;
                    int best_c = -1;
                    for (const auto& kv : active_map) {
                        if (kv.first == 1ULL) continue;
                        int c = b_cnt[std::clamp(bit_length_u64(kv.first), 0, 64)];
                        if (c > best_c) { best_c = c; evict_v = kv.first; }
                    }
                    if (evict_v != 0ULL) {
                        active_map.erase(evict_v);
                        active_map[nb.first] = nb.second;
                        ++swaps;
                    }
                }
            }
        }
    }

    // Finish any leftover unsolved targets if time expired mid-restart
    for (uint64_t tv : unsolved) {
        emit_binary_target_to_ssa(S, L, tv, active_map, ssa_seq);
        ++stats_out.cold_targets_via_horner;
    }

    // Allocate registers via exact linear scan (guaranteed peak <= R!) + dead-bank pruning
    int pk = 999;
    std::vector<santa2026::Instruction> prog;
    if (!alloc_ssa_linear_scan(puzzle, ssa_seq, prog, pk)) {
        // Fallback: try Belady remat rescue or reg_sched on the value set
        int remats = 0;
        if (!try_belady_remat_rescue(puzzle, ssa_seq, 4, static_cast<int>(ssa_seq.size()) + 4, prog, pk, remats)) {
            std::unordered_set<uint64_t> vset;
            for (int64_t sv : puzzle.starting_values) vset.insert(static_cast<uint64_t>(sv));
            for (const auto& op : ssa_seq) vset.insert(op.val);
            std::vector<uint64_t> vals(vset.begin(), vset.end());
            if (!schedule_value_set_48(puzzle, vals, rng.next(), true, 2, prog, pk)) {
                return false;
            }
        }
    }

    prog = prune_dead_ops(puzzle, prog);
    auto vr = santa2026::verify_program(puzzle, prog, false);
    if (!vr.valid) return false;

    out_prog = std::move(prog);
    return true;
}

// ============================================================================
// Main Entry Point: Solve Single Puzzle (Warm-Start + Cold-Start + Polish)
// ============================================================================

PuzzleReport solve_puzzle_bilinear_mitm(
    const santa2026::Puzzle& puzzle,
    const std::vector<santa2026::Instruction>& warm_start_prog,
    GpuBilinearOracle& oracle,
    const SolverOptions& opts) {
    auto t_start = Clock::now();
    oracle.reset_pollard_cache();

    PuzzleReport rep{};
    rep.id = puzzle.id;
    rep.n_targets = static_cast<int>(puzzle.targets.size());
    uint64_t max_t = 0ULL;
    for (int64_t ts : puzzle.targets) max_t = std::max(max_t, static_cast<uint64_t>(ts));
    rep.max_target_bits = bit_length_u64(max_t);
    rep.ceiling_ratio = (puzzle.value_limit > 0)
        ? (static_cast<double>(max_t) / static_cast<double>(puzzle.value_limit))
        : 0.0;

    std::vector<santa2026::Instruction> best_prog;
    bool has_valid_warm = false;

    if (!warm_start_prog.empty()) {
        auto vr = santa2026::verify_program(puzzle, warm_start_prog, true);
        if (vr.valid) {
            has_valid_warm = true;
            best_prog = warm_start_prog;
            rep.init_len = static_cast<int>(warm_start_prog.size());
            rep.init_peak_regs = vr.peak_live_regs;
            rep.warm_best_len = rep.init_len;
            rep.winning_mode = "init";
        }
    }

    // Split time budget smartly between Mode 1 (Warm-Start) and Mode 2 (Cold-Start + Polish)
    const double total_budget = std::max(0.5, opts.seconds_per_puzzle);
    const bool do_warm = opts.enable_warm_start && has_valid_warm;
    const bool do_cold = opts.enable_cold_start && (opts.cold_restarts > 0 || !has_valid_warm);

    double warm_budget = 0.0;
    double cold_budget = 0.0;
    double polish_budget = 0.0;

    if (do_warm && do_cold) {
        // On high ops/target puzzles (>= 6.5 ops/t), give generous budget to BOTH Mode 1 and Mode 2!
        double ops_per_t = (rep.n_targets > 0) ? (static_cast<double>(rep.init_len) / rep.n_targets) : 0.0;
        if (ops_per_t >= 6.5 && rep.n_targets >= 16) {
            warm_budget = total_budget * 0.60;
            cold_budget = total_budget * 0.22;
            polish_budget = total_budget * 0.18;
        } else {
            // Multiplicative/shared/small puzzles already near optimal: focus on warm-start lateral + quick cold probe
            warm_budget = total_budget * 0.72;
            cold_budget = total_budget * 0.20;
            polish_budget = total_budget * 0.08;
        }
    } else if (do_warm) {
        warm_budget = total_budget;
    } else if (do_cold) {
        cold_budget = total_budget * 0.70;
        polish_budget = total_budget * 0.30;
    }

    // Mode 1: Warm-Start Lateral Bilinear Re-Synthesis
    if (do_warm && warm_budget > 0.1) {
        std::vector<santa2026::Instruction> warm_best = best_prog;
        int init_pk = 999, init_apk = 999999, init_npk = 999999;
        compute_prog_pressure(puzzle, best_prog, init_pk, init_apk, init_npk);
        run_warm_start_lateral(puzzle, best_prog, oracle, opts, warm_budget, rep, warm_best);
        rep.warm_best_len = static_cast<int>(warm_best.size());
        int w_pk = 999, w_apk = 999999, w_npk = 999999;
        compute_prog_pressure(puzzle, warm_best, w_pk, w_apk, w_npk);
        bool better_warm = (warm_best.size() < best_prog.size()) ||
                           (opts.enable_peak_decomp && warm_best.size() == best_prog.size() &&
                            (w_pk < init_pk || (w_pk == init_pk && w_apk < init_apk) ||
                             (w_pk == init_pk && w_apk == init_apk && w_npk < init_npk)));
        if (better_warm) {
            best_prog = std::move(warm_best);
            rep.winning_mode = "warm";
        }
    }

    // Mode 2: Cold-Start Scale-Engineered Bank + Progressive Bilinear-MITM
    std::vector<santa2026::Instruction> cold_best;
    if (do_cold && cold_budget > 0.1) {
        int n_restarts = std::max(1, opts.cold_restarts);
        auto t_cold0 = Clock::now();
        for (int r = 0; r < n_restarts; ++r) {
            double rem = cold_budget - sec_since(t_cold0);
            if (rem < 0.25 && !cold_best.empty()) break;
            double per_r = std::max(0.5, rem / static_cast<double>(n_restarts - r));
            std::vector<santa2026::Instruction> cand_prog;
            ++rep.cold_restarts_run;
            if (run_cold_start_restart(puzzle, oracle, r, opts.seed, per_r, rep, cand_prog)) {
                if (cold_best.empty() || cand_prog.size() < cold_best.size()) {
                    cold_best = std::move(cand_prog);
                    rep.cold_best_len = static_cast<int>(cold_best.size());
                    if (opts.verbose) {
                        std::cout << "  [cold-restart " << r << "] " << puzzle.id
                                  << " -> " << cold_best.size() << " ops (warm_best="
                                  << best_prog.size() << ")\n";
                    }
                }
            }
        }
    }

    // Polish best cold restart (if it beats or is within 10% of warm_best!) OR continue polishing best_prog
    if (!cold_best.empty()) {
        bool cold_competitive = best_prog.empty() ||
                                (cold_best.size() <= best_prog.size() + std::max<size_t>(12, best_prog.size() / 12));
        if (cold_competitive && polish_budget > 0.15) {
            std::vector<santa2026::Instruction> polished = cold_best;
            run_warm_start_lateral(puzzle, cold_best, oracle, opts, polish_budget, rep, polished);
            if (polished.size() < cold_best.size()) {
                cold_best = std::move(polished);
                rep.cold_best_len = static_cast<int>(cold_best.size());
            }
        }
        if (best_prog.empty() || cold_best.size() < best_prog.size()) {
            best_prog = cold_best;
            rep.winning_mode = (polish_budget > 0.15) ? "cold+warm" : "cold";
        } else if (polish_budget > 0.15 && do_warm && !cold_competitive) {
            // Spend remaining polish budget continuing Mode 1 on best_prog!
            double rem_total = total_budget - sec_since(t_start);
            if (rem_total > 0.2) {
                std::vector<santa2026::Instruction> extra = best_prog;
                run_warm_start_lateral(puzzle, best_prog, oracle, opts, rem_total, rep, extra);
                if (extra.size() < best_prog.size()) {
                    best_prog = std::move(extra);
                    rep.warm_best_len = static_cast<int>(best_prog.size());
                    rep.winning_mode = "warm";
                }
            }
        }
    }

    // Ultimate safety fallback if no valid program yet
    if (best_prog.empty()) {
        best_prog = build_ceiling_safe_horner_fallback(puzzle);
        rep.winning_mode = "fallback";
    }

    // Final strict verification
    auto vr = santa2026::verify_program(puzzle, best_prog, true);
    rep.verified_ok = vr.valid;
    rep.final_len = static_cast<int>(best_prog.size());
    rep.final_peak_regs = vr.peak_live_regs;
    rep.elapsed_sec = sec_since(t_start);
    rep.best_program = std::move(best_prog);
    return rep;
}

}  // namespace bilinear_mitm
