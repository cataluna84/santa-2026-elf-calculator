#include "basis_solver.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <unordered_map>
#include <unordered_set>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace dense_pool {

namespace {

using Clock = std::chrono::steady_clock;

double elapsed_since(Clock::time_point t0) noexcept {
    return std::chrono::duration<double>(Clock::now() - t0).count();
}

int64_t gcd64(int64_t a, int64_t b) noexcept {
    if (a < 0) a = -a;
    if (b < 0) b = -b;
    while (b != 0) {
        const int64_t t = a % b;
        a = b;
        b = t;
    }
    return a;
}

std::vector<int64_t> unique_sorted_targets(const santa2026::Puzzle& pz) {
    std::vector<int64_t> t = pz.targets;
    std::sort(t.begin(), t.end());
    t.erase(std::unique(t.begin(), t.end()), t.end());
    return t;
}

std::vector<int> make_pool_regs(int B) {
    std::vector<int> regs(static_cast<std::size_t>(B));
    std::iota(regs.begin(), regs.end(), 0);
    return regs;
}

std::vector<int> make_scratch_regs(int B, int num_regs) {
    std::vector<int> s;
    for (int r = B; r < num_regs; ++r) s.push_back(r);
    return s;
}

struct EvalOutput {
    bool valid = false;
    int preamble_ops = 0;
    int target_ops_sum = 0;
    int unpruned_ops = 0;
    int pruned_ops = 0;
    int peak_live_regs = 0;
    std::vector<Recipe> recipes;
    std::vector<Instruction> program;
    SynthTelemetry telem;
};

int64_t compute_c3_cap(const santa2026::Puzzle& pz, const std::vector<int64_t>& targets) {
    int max_b = 16;
    for (int64_t t : targets) max_b = std::max(max_b, bit_width_u64(t));
    if (max_b < 34) return pz.value_limit;
    const int half_b = (max_b + 1) / 2;
    const int cap_bits = std::min(61, half_b + 1);
    return std::min<int64_t>(pz.value_limit, 1LL << cap_bits);
}

EvalOutput evaluate_basis_full(const santa2026::Puzzle& pz,
                               const BasisSpec& spec,
                               const std::vector<int64_t>& targets,
                               ExactC3Table& tbl,
                               int table_bits,
                               bool deep_mode,
                               int64_t c3_cap) {
    EvalOutput out;
    const int B = spec.size();
    const auto pool_regs = make_pool_regs(B);
    const auto scratch = make_scratch_regs(B, pz.registers);
    const int max_scratch = static_cast<int>(scratch.size());

    tbl.build(spec.vals, pool_regs, pz.value_limit, table_bits, true, true, c3_cap);

    const int nT = static_cast<int>(targets.size());
    out.recipes.resize(static_cast<std::size_t>(nT));
    std::vector<SynthTelemetry> thread_telem(static_cast<std::size_t>(nT));

    TargetSynthesizer synth(tbl, max_scratch);
    #pragma omp parallel for schedule(dynamic, 1)
    for (int ti = 0; ti < nT; ++ti) {
        out.recipes[static_cast<std::size_t>(ti)] =
            synth.synthesize(targets[static_cast<std::size_t>(ti)], deep_mode,
                             &thread_telem[static_cast<std::size_t>(ti)]);
    }

    for (const auto& tt : thread_telem) {
        out.telem.direct_hits += tt.direct_hits;
        out.telem.binary_hits += tt.binary_hits;
        out.telem.qr_hits += tt.qr_hits;
        out.telem.factor_down_hits += tt.factor_down_hits;
        out.telem.overshoot_hits += tt.overshoot_hits;
        out.telem.shift_hits += tt.shift_hits;
        out.telem.shift_overshoot_hits += tt.shift_overshoot_hits;
        out.telem.cascaded_hits += tt.cascaded_hits;
        out.telem.fallback_hits += tt.fallback_hits;
    }

    // Assemble complete straight-line program: preamble P_0 + each target recipe in scratch[0..S-1]
    std::vector<Instruction> prog = spec.ops;
    int t_ops = 0;
    for (int ti = 0; ti < nT; ++ti) {
        const auto& rec = out.recipes[static_cast<std::size_t>(ti)];
        if (!rec.valid()) return out;
        const std::size_t before = prog.size();
        compile_recipe(tbl, rec, scratch, 0, -1, prog);
        t_ops += static_cast<int>(prog.size() - before);
    }

    out.preamble_ops = spec.preamble_ops();
    out.target_ops_sum = t_ops;
    out.unpruned_ops = static_cast<int>(prog.size());

    auto pruned = prune_dead_ops(pz, prog);
    const auto vr = santa2026::verify_program(pz, pruned, true);
    if (!vr.valid) {
        // Fallback check on unpruned to diagnose
        const auto vr0 = santa2026::verify_program(pz, prog, true);
        if (vr0.valid) {
            out.valid = true;
            out.pruned_ops = vr0.length;
            out.peak_live_regs = vr0.peak_live_regs;
            out.program = std::move(prog);
        }
        return out;
    }

    out.valid = true;
    out.pruned_ops = vr.length;
    out.peak_live_regs = vr.peak_live_regs;
    out.program = std::move(pruned);
    return out;
}

// Fast C2-only surrogate score for screening candidate basis swaps in Arm B.
int evaluate_basis_surrogate_c2(const santa2026::Puzzle& pz,
                                const BasisSpec& spec,
                                const std::vector<int64_t>& sample_targets,
                                ExactC3Table& fast_tbl) {
    const int B = spec.size();
    const auto pool_regs = make_pool_regs(B);
    const auto scratch = make_scratch_regs(B, pz.registers);
    const int max_scratch = static_cast<int>(scratch.size());

    fast_tbl.build(spec.vals, pool_regs, pz.value_limit, 21, false, false);
    TargetSynthesizer synth(fast_tbl, max_scratch);

    const int nS = static_cast<int>(sample_targets.size());
    int total_score = 0;
    #pragma omp parallel for reduction(+ : total_score) schedule(dynamic, 1)
    for (int i = 0; i < nS; ++i) {
        Recipe best;
        best.value = sample_targets[static_cast<std::size_t>(i)];
        synth.search_core(best.value, false, true, 8, 2, best, 14);
        total_score += best.valid() ? best.cost : 14;
    }
    return total_score;
}

}  // namespace

std::vector<int> find_basis_leaves(const BasisSpec& spec) {
    const int B = spec.size();
    std::vector<int> out_deg(static_cast<std::size_t>(B), 0);
    for (const auto& ins : spec.ops) {
        if (ins.i >= 0 && ins.i < B) ++out_deg[static_cast<std::size_t>(ins.i)];
        if (ins.j >= 0 && ins.j < B) ++out_deg[static_cast<std::size_t>(ins.j)];
    }
    std::vector<int> leaves;
    for (int k = spec.n_starts; k < B; ++k) {
        if (out_deg[static_cast<std::size_t>(k)] == 0) {
            leaves.push_back(k);
        }
    }
    return leaves;
}

bool replace_leaf_in_basis(BasisSpec& spec,
                           int leaf_idx,
                           char op,
                           int src_a,
                           int src_b,
                           int64_t new_val) {
    const int B = spec.size();
    if (leaf_idx < spec.n_starts || leaf_idx >= B) return false;
    if (src_a < 0 || src_a >= B || src_b < 0 || src_b >= B) return false;
    if (src_a == leaf_idx || src_b == leaf_idx) return false;

    // Verify leaf_idx is truly unused by all ops in P_0
    for (const auto& ins : spec.ops) {
        if (ins.i == leaf_idx || ins.j == leaf_idx) return false;
    }

    auto remap = [&](int r) -> int { return (r > leaf_idx) ? (r - 1) : r; };

    BasisSpec next;
    next.n_starts = spec.n_starts;
    next.vals.reserve(static_cast<std::size_t>(B));
    next.ops.reserve(spec.ops.size());

    for (int k = 0; k < B; ++k) {
        if (k == leaf_idx) continue;
        next.vals.push_back(spec.vals[static_cast<std::size_t>(k)]);
    }
    for (int k = spec.n_starts; k < B; ++k) {
        if (k == leaf_idx) continue;
        Instruction ins = spec.ops[static_cast<std::size_t>(k - spec.n_starts)];
        ins.i = remap(ins.i);
        ins.j = remap(ins.j);
        ins.d = remap(ins.d);
        next.ops.push_back(ins);
    }

    const int ra = remap(src_a);
    const int rb = remap(src_b);
    next.vals.push_back(new_val);
    next.ops.push_back(Instruction{op, ra, rb, B - 1});
    spec = std::move(next);
    return true;
}

BasisSpec build_universal_basis(const santa2026::Puzzle& pz,
                                int target_B,
                                int profile,
                                uint64_t seed) {
    BasisSpec spec;
    spec.n_starts = static_cast<int>(pz.starting_values.size());
    spec.vals = pz.starting_values;
    if (target_B > pz.registers - 4) target_B = pz.registers - 4;
    if (target_B < spec.n_starts) target_B = spec.n_starts;

    std::unordered_set<int64_t> seen(spec.vals.begin(), spec.vals.end());
    std::mt19937_64 rng(seed);

    auto find_val_idx = [&](int64_t v) -> int {
        for (int i = 0; i < spec.size(); ++i) {
            if (spec.vals[static_cast<std::size_t>(i)] == v) return i;
        }
        return -1;
    };

    auto append_op = [&](char op, int ri, int rj, int64_t v) -> bool {
        if (spec.size() >= target_B) return false;
        if (v < 1 || v > pz.value_limit) return false;
        if (seen.count(v)) return false;
        const int dst = spec.size();
        spec.vals.push_back(v);
        spec.ops.push_back(Instruction{op, ri, rj, dst});
        seen.insert(v);
        return true;
    };

    // Step 1: Ensure core small coprime/divisor seeds {1, 2, 3, 5, 6, 7, 13} exist!
    // These give rich C1/C2 density AND free C0 divisors for Factor-Down & Overshoot-QR.
    if (find_val_idx(1) < 0 && spec.size() > 0) {
        append_op('/', 0, 0, 1);
    }
    const int i1 = find_val_idx(1);
    if (i1 >= 0) {
        if (find_val_idx(2) < 0) append_op('+', i1, i1, 2);
        const int i2 = find_val_idx(2);
        if (i2 >= 0 && find_val_idx(3) < 0) append_op('+', i2, i1, 3);
        const int i3 = find_val_idx(3);
        if (i2 >= 0 && i3 >= 0) {
            if (find_val_idx(5) < 0) append_op('+', i3, i2, 5);
            if (find_val_idx(6) < 0) append_op('*', i3, i2, 6);
        }
        const int i5 = find_val_idx(5);
        const int i6 = find_val_idx(6);
        if (i5 >= 0 && i2 >= 0 && find_val_idx(7) < 0) append_op('+', i5, i2, 7);
        const int i7 = find_val_idx(7);
        if (i7 >= 0 && i6 >= 0 && find_val_idx(13) < 0) append_op('+', i7, i6, 13);
    }

    const auto targets = unique_sorted_targets(pz);
    int max_t_bits = 16;
    for (int64_t t : targets) {
        max_t_bits = std::max(max_t_bits, bit_width_u64(t));
    }
    const int half_bits = std::max(8, max_t_bits / 2);

    // Step 2: Construct bit-width schedule for remaining slots
    const int rem = target_B - spec.size();
    std::vector<int> want_bits;
    std::vector<int64_t> quantile_targets;  // non-zero when slot should hug a target quantile
    want_bits.reserve(static_cast<std::size_t>(std::max(0, rem)));
    quantile_targets.assign(static_cast<std::size_t>(std::max(0, rem)), 0);

    const int n_quant = (profile == 2 && rem >= 12 && !targets.empty()) ? 6 : 0;
    const int ladder_rem = rem - n_quant;

    for (int k = 0; k < ladder_rem; ++k) {
        const double frac = (ladder_rem <= 1) ? 0.5 : (static_cast<double>(k) / (ladder_rem - 1));
        int wb = 6;
        if (profile == 0) {
            // Log-uniform across [5, max_t_bits - 1]
            wb = static_cast<int>(std::llround(5.0 + frac * (max_t_bits - 6)));
        } else if (profile == 3) {
            // Pure-Sqrt Concentrated: 100% of basis in [5, half_bits], packing ~50% right at [half_bits-3, half_bits]
            // -> maximizes <= (half_bits+1)-bit C3 density by >1000x AND auto-generates ~180 C1 2*half_bits anchors!
            if (frac < 0.18) {
                wb = static_cast<int>(std::llround(5.0 + (frac / 0.18) * std::max(4, half_bits - 16)));
            } else if (frac < 0.50) {
                const double u = (frac - 0.18) / 0.32;
                wb = static_cast<int>(std::llround(std::max(8, half_bits - 12) + u * 8.0));
            } else {
                const double u = (frac - 0.50) / 0.50;
                wb = static_cast<int>(std::llround((half_bits - 3) + u * 3.0));
            }
        } else {
            // Sqrt-concentrated: dense around [half_bits - 10, half_bits + 5]
            if (frac < 0.15) {
                wb = static_cast<int>(std::llround(5.0 + (frac / 0.15) * (half_bits - 15)));
            } else if (frac < 0.78) {
                const double u = (frac - 0.15) / 0.63;
                wb = static_cast<int>(std::llround((half_bits - 10) + u * 16.0));
            } else {
                const double u = (frac - 0.78) / 0.22;
                wb = static_cast<int>(std::llround((half_bits + 7) + u * (max_t_bits - 1 - (half_bits + 7))));
            }
        }
        wb = std::clamp(wb, 5, std::max(5, max_t_bits - 1));
        want_bits.push_back(wb);
    }

    for (int q = 0; q < n_quant; ++q) {
        const std::size_t tidx =
            ((2 * static_cast<std::size_t>(q) + 1) * targets.size()) / (2 * static_cast<std::size_t>(n_quant));
        const int64_t qt = targets[std::min(tidx, targets.size() - 1)];
        want_bits.push_back(bit_width_u64(qt));
        quantile_targets[static_cast<std::size_t>(ladder_rem + q)] = qt;
    }

    // Step 3: Greedily fill each slot with highest-diversity coprime candidate in target band
    std::uniform_real_distribution<double> jitter_dist(0.0, 1.5);
    for (int slot = 0; slot < rem && spec.size() < target_B; ++slot) {
        const int wb = want_bits[static_cast<std::size_t>(slot)];
        const int64_t qt = quantile_targets[static_cast<std::size_t>(slot)];
        const int cur = spec.size();

        char best_op = '+';
        int best_i = -1;
        int best_j = -1;
        int64_t best_v = 0;
        double best_score = -1e18;

        auto consider = [&](char op, int ri, int rj, int64_t v) {
            if (v < 2 || v > pz.value_limit || seen.count(v)) return;
            const int bv = bit_width_u64(v);
            double sc = 0.0;
            if (qt > 0) {
                const int64_t diff = (v > qt) ? (v - qt) : (qt - v);
                if (diff == 0) {
                    sc = 10000.0;  // Direct target hit in P_0!
                } else {
                    // Reward smaller bit-width of |v - qt|
                    sc = 500.0 - 12.0 * static_cast<double>(bit_width_u64(diff)) -
                         static_cast<double>(diff) / static_cast<double>(qt);
                }
            } else {
                const int berr = std::abs(bv - wb);
                sc = -14.0 * static_cast<double>(berr);
                // Prefer odd & coprime to small primes -> avoids duplicate C1/C2 products
                if ((v & 1LL) != 0) sc += 3.5;
                if ((v % 3) != 0) sc += 2.0;
                if ((v % 5) != 0) sc += 1.2;
                if ((v % 7) != 0) sc += 0.8;
                // Mild penalty for sharing large gcd with recent pool values
                int shared = 0;
                for (int k = std::max(0, cur - 8); k < cur; ++k) {
                    const int64_t g = gcd64(v, spec.vals[static_cast<std::size_t>(k)]);
                    if (g > 3) ++shared;
                }
                sc -= 1.8 * static_cast<double>(shared);
                // Target alignment bonus for Profile 2 (factor of target)
                if (profile == 2 && bv <= 20) {
                    int div_hits = 0;
                    for (int64_t t : targets) {
                        if ((t % v) == 0) ++div_hits;
                    }
                    sc += 4.0 * static_cast<double>(div_hits);
                }
                sc += jitter_dist(rng);
            }

            if (sc > best_score) {
                best_score = sc;
                best_op = op;
                best_i = ri;
                best_j = rj;
                best_v = v;
            }
        };

        for (int i = 0; i < cur; ++i) {
            const int64_t a = spec.vals[static_cast<std::size_t>(i)];
            int64_t v = 0;
            if (safe_add(a, a, pz.value_limit, v)) consider('+', i, i, v);
            if (safe_mul(a, a, pz.value_limit, v)) consider('*', i, i, v);
            for (int j = i + 1; j < cur; ++j) {
                const int64_t b = spec.vals[static_cast<std::size_t>(j)];
                if (safe_add(a, b, pz.value_limit, v)) consider('+', i, j, v);
                if (safe_mul(a, b, pz.value_limit, v)) consider('*', i, j, v);
                if (safe_sub(a, b, v)) consider('-', i, j, v);
                if (safe_sub(b, a, v)) consider('-', j, i, v);
                if (safe_div_nontrivial(a, b, v)) consider('/', i, j, v);
                if (safe_div_nontrivial(b, a, v)) consider('/', j, i, v);
            }
        }

        if (best_i < 0) break;
        append_op(best_op, best_i, best_j, best_v);
    }

    return spec;
}

SolveSummary solve_puzzle_cold(const santa2026::Puzzle& pz, const SolveConfig& cfg) {
    const auto t_start = Clock::now();
#ifdef _OPENMP
    if (cfg.threads > 0) omp_set_num_threads(cfg.threads);
#endif

    const auto targets = unique_sorted_targets(pz);
    const int nT = static_cast<int>(targets.size());

    SolveSummary sum;
    sum.puzzle_id = pz.id;
    sum.n_starts = static_cast<int>(pz.starting_values.size());
    sum.n_targets = nT;
    int64_t max_t = 1;
    for (int64_t t : targets) {
        if (t > max_t) max_t = t;
    }
    sum.max_target_bits = bit_width_u64(max_t);
    sum.value_limit_headroom = static_cast<double>(pz.value_limit) / static_cast<double>(max_t);

    const int64_t c3_cap = compute_c3_cap(pz, targets);
    // On <= 52-bit puzzles (ind50), 2^{26}=67M fits easily inside table_bits=27 (74M slots);
    // keep table_bits=28 (155M slots, 3.0 GiB RAM) for 53..60-bit puzzles (ind60)!
    const int eff_table_bits = (sum.max_target_bits <= 52 && cfg.table_bits > 27) ? 27 : cfg.table_bits;
    ExactC3Table tbl;
    ExactC3Table fast_tbl;

    const double arm_a_deadline = cfg.time_budget_sec * 0.25;
    const double arm_b_deadline = cfg.time_budget_sec * 0.62;
    const double arm_c_deadline = cfg.time_budget_sec * 0.96;

    // =========================================================================
    // ARM A: Universal Multi-Scale Dense Ladder P_0 (pure target-blind sweep)
    // =========================================================================
    {
        const auto t_a0 = Clock::now();
        sum.arm_a.arm_name = "arm_a_universal";
        const std::vector<int> sweep_B = {42, 38, 34, 30, 26};
        const std::array<std::pair<int, const char*>, 3> profiles = {{
            {3, "pure_sqrt"},
            {1, "sqrt_concentrated"},
            {0, "log_uniform"},
        }};

        for (int prof_idx = 0; prof_idx < 3; ++prof_idx) {
            for (int B : sweep_B) {
                if (B > pz.registers - 4) continue;
                if (sum.arm_a.valid && elapsed_since(t_start) >= arm_a_deadline) break;

                const auto t_row0 = Clock::now();
                const uint64_t s = cfg.seed ^ (static_cast<uint64_t>(B) * 0x9e3779b97f4a7c15ULL) ^
                                   (static_cast<uint64_t>(prof_idx + 1) * 0xbf58476d1ce4e5b9ULL);
                BasisSpec spec = build_universal_basis(pz, B, profiles[static_cast<std::size_t>(prof_idx)].first, s);
                EvalOutput ev = evaluate_basis_full(pz, spec, targets, tbl, eff_table_bits, true, c3_cap);
                ++sum.arm_a.full_evals;

                ArmARow row;
                row.basis_size = spec.size();
                row.profile = profiles[static_cast<std::size_t>(prof_idx)].second;
                row.preamble_ops = ev.preamble_ops;
                row.unpruned_total_ops = ev.unpruned_ops;
                row.pruned_total_ops = ev.pruned_ops;
                row.target_ops_sum = ev.target_ops_sum;
                row.mean_target_ops = nT > 0 ? static_cast<double>(ev.target_ops_sum) / nT : 0.0;
                row.peak_live_regs = ev.peak_live_regs;
                row.c1_count = tbl.c1_end - tbl.c1_begin;
                row.c2_count = tbl.c2_end - tbl.c2_begin;
                row.c3_count = tbl.c3_entries;
                row.elapsed_sec = elapsed_since(t_row0);
                row.synth_telem = ev.telem;
                sum.arm_a_sweep.push_back(row);

                if (cfg.verbose) {
                    std::fprintf(stderr,
                                 "[%s][ArmA] B=%d prof=%s pre=%d t_sum=%d (%.2f/T) pruned=%d pk=%d C3=%zu dt=%.1fs\n",
                                 pz.id.c_str(), row.basis_size, row.profile.c_str(), row.preamble_ops,
                                 row.target_ops_sum, row.mean_target_ops, row.pruned_total_ops,
                                 row.peak_live_regs, row.c3_count, row.elapsed_sec);
                }

                if (ev.valid && ev.pruned_ops < sum.arm_a.total_ops) {
                    sum.arm_a.valid = true;
                    sum.arm_a.total_ops = ev.pruned_ops;
                    sum.arm_a.preamble_ops = ev.preamble_ops;
                    sum.arm_a.target_ops_sum = ev.target_ops_sum;
                    sum.arm_a.mean_target_ops = row.mean_target_ops;
                    sum.arm_a.basis_size = spec.size();
                    sum.arm_a.peak_live_regs = ev.peak_live_regs;
                    sum.arm_a.synth_telem = ev.telem;
                    sum.arm_a.program = std::move(ev.program);
                    sum.arm_a.best_basis = std::move(spec);
                }
            }
        }
        sum.arm_a.elapsed_sec = elapsed_since(t_a0);
    }

    // =========================================================================
    // ARM B: Target-Adapted Basis Coordinate Ascent + Shared-Hub Promotion
    // =========================================================================
    {
        const auto t_b0 = Clock::now();
        sum.arm_b.arm_name = "arm_b_target_adapted";

        // Seed Arm B from Arm A's best + pure_sqrt/TargetBandAware warm starts
        BasisSpec cur_spec = sum.arm_a.best_basis;
        EvalOutput cur_ev = evaluate_basis_full(pz, cur_spec, targets, tbl, eff_table_bits, true, c3_cap);
        ++sum.arm_b.full_evals;

        auto accept_arm_b = [&](const BasisSpec& sp, const EvalOutput& ev) {
            if (!ev.valid) return;
            if (!sum.arm_b.valid || ev.pruned_ops < sum.arm_b.total_ops ||
                (ev.pruned_ops == sum.arm_b.total_ops && ev.target_ops_sum < sum.arm_b.target_ops_sum)) {
                sum.arm_b.valid = true;
                sum.arm_b.total_ops = ev.pruned_ops;
                sum.arm_b.preamble_ops = ev.preamble_ops;
                sum.arm_b.target_ops_sum = ev.target_ops_sum;
                sum.arm_b.mean_target_ops = nT > 0 ? static_cast<double>(ev.target_ops_sum) / nT : 0.0;
                sum.arm_b.basis_size = sp.size();
                sum.arm_b.peak_live_regs = ev.peak_live_regs;
                sum.arm_b.synth_telem = ev.telem;
                sum.arm_b.program = ev.program;
                sum.arm_b.best_basis = sp;
            }
        };
        accept_arm_b(cur_spec, cur_ev);

        // Try Pure-Sqrt (Profile 3) + TargetBandAware (Profile 2) warm starts
        const std::vector<std::pair<int, int>> warm_starts = {
            {36, 3}, {32, 3}, {40, 3}, {42, 2}, {28, 3}
        };
        for (const auto& [B, prof] : warm_starts) {
            if (B > pz.registers - 4) continue;
            if (elapsed_since(t_start) >= arm_b_deadline * 0.70) break;
            const uint64_t s = cfg.seed ^ (static_cast<uint64_t>(B * 31 + prof) * 0x94d049bb133111ebULL);
            BasisSpec sp = build_universal_basis(pz, B, prof, s);
            EvalOutput ev = evaluate_basis_full(pz, sp, targets, tbl, eff_table_bits, true, c3_cap);
                ++sum.arm_b.full_evals;
                if (ev.valid) {
                    if (cfg.verbose) {
                        std::fprintf(stderr,
                                     "[%s][ArmB-init] B=%d prof=%d pre=%d t_sum=%d pruned=%d\n",
                                     pz.id.c_str(), sp.size(), prof, ev.preamble_ops, ev.target_ops_sum,
                                     ev.pruned_ops);
                    }
                    accept_arm_b(sp, ev);
                    if (ev.pruned_ops < cur_ev.pruned_ops ||
                        (ev.pruned_ops == cur_ev.pruned_ops && ev.target_ops_sum < cur_ev.target_ops_sum)) {
                        cur_spec = std::move(sp);
                        cur_ev = std::move(ev);
                }
            }
        }

        // Coordinate ascent + shared-hub promotion loop
        std::mt19937_64 rng(cfg.seed ^ 0xB1A5B1A5ULL);
        int stall_iters = 0;
        while (elapsed_since(t_start) < arm_b_deadline) {
            // Rebuild tbl for cur_spec if needed so collect_recipe_usage matches exact indices
            if (tbl.pool_vals != cur_spec.vals) {
                tbl.build(cur_spec.vals, make_pool_regs(cur_spec.size()), pz.value_limit,
                          eff_table_bits, false, false);
            }

            // Collect per-pool usage and shared C1 hubs across current 30 recipes
            std::vector<int> pool_hits(static_cast<std::size_t>(cur_spec.size()), 0);
            std::unordered_map<uint32_t, int> c1_target_freq;
            std::vector<int> target_order(static_cast<std::size_t>(nT));
            std::iota(target_order.begin(), target_order.end(), 0);
            std::sort(target_order.begin(), target_order.end(), [&](int a, int b) {
                return cur_ev.recipes[static_cast<std::size_t>(a)].cost >
                       cur_ev.recipes[static_cast<std::size_t>(b)].cost;
            });

            for (int ti = 0; ti < nT; ++ti) {
                std::vector<uint32_t> c1_used;
                std::vector<int64_t> hubs;
                collect_recipe_usage(tbl, cur_ev.recipes[static_cast<std::size_t>(ti)],
                                     pool_hits, c1_used, hubs);
                std::sort(c1_used.begin(), c1_used.end());
                c1_used.erase(std::unique(c1_used.begin(), c1_used.end()), c1_used.end());
                for (uint32_t ci : c1_used) ++c1_target_freq[ci];
            }

            auto leaves = find_basis_leaves(cur_spec);
            if (leaves.empty()) break;
            std::sort(leaves.begin(), leaves.end(), [&](int a, int b) {
                return pool_hits[static_cast<std::size_t>(a)] < pool_hits[static_cast<std::size_t>(b)];
            });

            // Pick a leaf to replace (bias strongly toward lowest-usage leaves)
            const int max_leaf_pick = std::min<int>(static_cast<int>(leaves.size()),
                                                    stall_iters >= 3 ? 6 : 3);
            const int leaf_idx = leaves[static_cast<std::size_t>(rng() % static_cast<uint64_t>(max_leaf_pick))];

            // Gather candidate C1 hubs valid WITHOUT leaf_idx
            struct HubCand {
                char op;
                int a;
                int b;
                int64_t val;
                double prior;
            };
            std::vector<HubCand> cands;
            std::unordered_set<int64_t> existing(cur_spec.vals.begin(), cur_spec.vals.end());
            existing.erase(cur_spec.vals[static_cast<std::size_t>(leaf_idx)]);

            // 1) Shared C1 hubs from current recipes (highest priority!)
            for (const auto& [ci, freq] : c1_target_freq) {
                if (freq < 2) continue;
                if (ci < tbl.c1_begin || ci >= tbl.c1_end) continue;
                const SmallNode& n = tbl.small_nodes[ci];
                const int la = static_cast<int>(n.left);
                const int rb = static_cast<int>(n.right);
                if (la == leaf_idx || rb == leaf_idx || existing.count(n.val)) continue;
                cands.push_back(HubCand{n.op, la, rb, n.val, 100.0 * static_cast<double>(freq)});
            }

            // 2) Target-aligned C1 hubs (near worst targets, or dividing worst targets)
            const int n_worst = std::min(8, nT);
            std::vector<int64_t> hard_targets;
            for (int k = 0; k < n_worst; ++k) {
                hard_targets.push_back(targets[static_cast<std::size_t>(target_order[static_cast<std::size_t>(k)])]);
            }

            for (uint32_t ci = tbl.c1_begin; ci < tbl.c1_end; ++ci) {
                const SmallNode& n = tbl.small_nodes[ci];
                const int la = static_cast<int>(n.left);
                const int rb = static_cast<int>(n.right);
                if (la == leaf_idx || rb == leaf_idx || existing.count(n.val)) continue;
                double sc = 0.0;
                for (int64_t ht : hard_targets) {
                    const int64_t diff = (ht > n.val) ? (ht - n.val) : (n.val - ht);
                    if (diff < ht / 16) {
                        sc = std::max(sc, 80.0 - static_cast<double>(bit_width_u64(diff)));
                    }
                    if (n.val >= 3 && n.val < (1LL << 22) && (ht % n.val) == 0) {
                        sc += 25.0;
                    }
                }
                if (sc > 15.0) {
                    cands.push_back(HubCand{n.op, la, rb, n.val, sc});
                }
            }

            // 3) Diverse sqrt-band random C1 hubs for exploration
            const int half_b = sum.max_target_bits / 2;
            const uint32_t c1_cnt = tbl.c1_end - tbl.c1_begin;
            for (int k = 0; k < 40 && c1_cnt > 0; ++k) {
                const uint32_t ci = tbl.c1_begin + static_cast<uint32_t>(rng() % c1_cnt);
                const SmallNode& n = tbl.small_nodes[ci];
                const int la = static_cast<int>(n.left);
                const int rb = static_cast<int>(n.right);
                if (la == leaf_idx || rb == leaf_idx || existing.count(n.val)) continue;
                const int bw = bit_width_u64(n.val);
                if (std::abs(bw - half_b) <= 10 && (n.val & 1LL) != 0) {
                    cands.push_back(HubCand{n.op, la, rb, n.val, 5.0 + static_cast<double>(rng() % 10)});
                }
            }

            if (cands.empty()) break;
            std::sort(cands.begin(), cands.end(), [](const HubCand& x, const HubCand& y) {
                return x.prior > y.prior;
            });
            // Deduplicate candidate values
            std::vector<HubCand> uniq_cands;
            std::unordered_set<int64_t> seen_c;
            for (const auto& c : cands) {
                if (seen_c.insert(c.val).second) {
                    uniq_cands.push_back(c);
                    if (uniq_cands.size() >= 14) break;
                }
            }

            // Screen top candidates with fast C2 surrogate on hard_targets
            int best_cand_idx = 0;
            int best_surr = 1000000;
            const int n_screen = std::min<int>(static_cast<int>(uniq_cands.size()), 10);
            for (int ci = 0; ci < n_screen; ++ci) {
                BasisSpec trial = cur_spec;
                if (!replace_leaf_in_basis(trial, leaf_idx, uniq_cands[static_cast<std::size_t>(ci)].op,
                                           uniq_cands[static_cast<std::size_t>(ci)].a,
                                           uniq_cands[static_cast<std::size_t>(ci)].b,
                                           uniq_cands[static_cast<std::size_t>(ci)].val)) {
                    continue;
                }
                const int sc = evaluate_basis_surrogate_c2(pz, trial, hard_targets, fast_tbl);
                if (sc < best_surr) {
                    best_surr = sc;
                    best_cand_idx = ci;
                }
            }

            // Full exact C3 evaluation on the winning candidate (plus #0 shared hub if different)
            std::vector<int> eval_indices = {best_cand_idx};
            if (best_cand_idx != 0 && uniq_cands[0].prior >= 200.0) {
                eval_indices.push_back(0);
            }

            bool improved = false;
            for (int ci : eval_indices) {
                if (elapsed_since(t_start) >= arm_b_deadline) break;
                BasisSpec trial = cur_spec;
                const auto& hc = uniq_cands[static_cast<std::size_t>(ci)];
                if (!replace_leaf_in_basis(trial, leaf_idx, hc.op, hc.a, hc.b, hc.val)) continue;
                EvalOutput ev = evaluate_basis_full(pz, trial, targets, tbl, eff_table_bits, true, c3_cap);
                ++sum.arm_b.full_evals;
                if (!ev.valid) continue;

                accept_arm_b(trial, ev);
                if (ev.pruned_ops < cur_ev.pruned_ops ||
                    (ev.pruned_ops == cur_ev.pruned_ops && ev.target_ops_sum < cur_ev.target_ops_sum)) {
                    if (cfg.verbose) {
                        std::fprintf(stderr,
                                     "[%s][ArmB] ACCEPT swap leaf=%d -> val=%lld (prior=%.0f) ops %d -> %d (t_sum %d -> %d)\n",
                                     pz.id.c_str(), leaf_idx, static_cast<long long>(hc.val), hc.prior,
                                     cur_ev.pruned_ops, ev.pruned_ops, cur_ev.target_ops_sum, ev.target_ops_sum);
                    }
                    cur_spec = std::move(trial);
                    cur_ev = std::move(ev);
                    ++sum.arm_b.accepted_swaps;
                    improved = true;
                    break;
                }
            }

            if (improved) {
                stall_iters = 0;
            } else {
                ++stall_iters;
                if (stall_iters >= 8 && elapsed_since(t_start) < arm_b_deadline - 10.0) {
                    // Perturb by restarting from fresh TargetBandAware basis
                    const int alt_B = (cur_spec.size() >= 36) ? 32 : 38;
                    if (alt_B <= pz.registers - 4) {
                        BasisSpec fresh = build_universal_basis(pz, alt_B, 3, rng());
                        EvalOutput ev = evaluate_basis_full(pz, fresh, targets, tbl, eff_table_bits, true, c3_cap);
                        ++sum.arm_b.full_evals;
                        if (ev.valid) {
                            accept_arm_b(fresh, ev);
                            cur_spec = std::move(fresh);
                            cur_ev = std::move(ev);
                            stall_iters = 0;
                        }
                    }
                }
            }
        }
        sum.arm_b.elapsed_sec = elapsed_since(t_b0);
    }

    // =========================================================================
    // ARM C: Fast Live-Anchor Evolving Pool (0-op target anchor injection + periodic C3 refresh!)
    // =========================================================================
    {
        const auto t_c0 = Clock::now();
        sum.arm_c.arm_name = "arm_c_evolving_pool";

        auto recipe_uses_extra = [](const Recipe& rec, int reg) -> bool {
            const Recipe* cur = &rec;
            while (cur != nullptr) {
                if (cur->extra_reg == reg) return true;
                cur = cur->sub.get();
            }
            return false;
        };

        struct ArmCConfig {
            const char* name;
            int b_core;
            int k_anc;       // dedicated live completed-target anchor registers (0 extra ops!)
            int order_mode;  // 0=easiest, 1=cluster_proximity, 2=sorted_asc, 3=sorted_desc
            int profile;
            int refresh_every;  // 0 = pure live-anchor (ultra fast ~3s!), >0 = also absorb anchors into C3
        };
        const std::vector<ArmCConfig> trajs = {
            {"psqrt_40c_4a_cluster", 40, 4, 1, 3, 0},
            {"psqrt_41c_3a_easiest", 41, 3, 0, 3, 0},
            {"psqrt_38c_6a_cluster", 38, 6, 1, 3, 0},
            {"psqrt_34c_9a_cluster", 34, 9, 1, 3, 0},
            {"psqrt_30c_12a_cluster", 30, 12, 1, 3, 0},
            {"psqrt_38c_6a_sorted",  38, 6, 2, 3, 0},
            {"psqrt_26c_14a_cluster", 26, 14, 1, 3, 0},
            {"psqrt_38c_6a_r8",      38, 6, 1, 3, 8},
            {"psqrt_36c_8a_desc",    36, 8, 3, 3, 0},
        };

        for (std::size_t ti_cfg = 0; ti_cfg < trajs.size(); ++ti_cfg) {
            if (sum.arm_c.valid && elapsed_since(t_start) >= arm_c_deadline) break;
            const auto& tc = trajs[ti_cfg];
            const int b_core = std::min(tc.b_core, pz.registers - 6);
            const int k_anc = std::min(tc.k_anc, pz.registers - b_core - 4);
            if (k_anc < 1) continue;

            const uint64_t s = cfg.seed ^ (static_cast<uint64_t>(ti_cfg + 91) * 0xbf58476d1ce4e5b9ULL);
            BasisSpec core_spec = build_universal_basis(pz, b_core, tc.profile, s);
            const int actual_core = core_spec.size();

            std::vector<int64_t> pool_vals = core_spec.vals;
            std::vector<int> pool_regs = make_pool_regs(actual_core);
            std::vector<int> anc_regs;
            for (int k = 0; k < k_anc; ++k) anc_regs.push_back(actual_core + k);
            std::vector<int> scratch;
            for (int r = actual_core + k_anc; r < pz.registers; ++r) scratch.push_back(r);
            const int max_scratch = static_cast<int>(scratch.size());
            if (max_scratch < 4) continue;

            std::vector<LiveAnchor> live_anchors;
            std::vector<Instruction> prog = core_spec.ops;

            std::vector<uint8_t> solved(static_cast<std::size_t>(nT), 0);
            int remaining = nT;
            for (int ti = 0; ti < nT; ++ti) {
                for (int64_t pv : pool_vals) {
                    if (pv == targets[static_cast<std::size_t>(ti)]) {
                        solved[static_cast<std::size_t>(ti)] = 1;
                        --remaining;
                        break;
                    }
                }
            }

            // Build C3(P_core) ONCE (fast, concentrated in [1, c3_cap]!)
            tbl.build(pool_vals, pool_regs, pz.value_limit, eff_table_bits, true, true, c3_cap);
            ++sum.arm_c.full_evals;

            std::vector<Recipe> cached_recipes(static_cast<std::size_t>(nT));
            std::vector<int> cached_win(static_cast<std::size_t>(nT), 0);
            TargetSynthesizer synth(tbl, max_scratch);

            auto resynth_all_unsolved = [&]() {
                #pragma omp parallel for schedule(dynamic, 1)
                for (int ti = 0; ti < nT; ++ti) {
                    if (solved[static_cast<std::size_t>(ti)]) continue;
                    SynthTelemetry tmp;
                    cached_recipes[static_cast<std::size_t>(ti)] =
                        synth.synthesize(targets[static_cast<std::size_t>(ti)], true, &tmp, &live_anchors);
                    if (tmp.direct_hits) cached_win[static_cast<std::size_t>(ti)] = 1;
                    else if (tmp.binary_hits) cached_win[static_cast<std::size_t>(ti)] = 2;
                    else if (tmp.qr_hits) cached_win[static_cast<std::size_t>(ti)] = 3;
                    else if (tmp.factor_down_hits) cached_win[static_cast<std::size_t>(ti)] = 4;
                    else if (tmp.overshoot_hits) cached_win[static_cast<std::size_t>(ti)] = 5;
                    else if (tmp.shift_hits) cached_win[static_cast<std::size_t>(ti)] = 6;
                    else if (tmp.shift_overshoot_hits) cached_win[static_cast<std::size_t>(ti)] = 7;
                    else if (tmp.cascaded_hits) cached_win[static_cast<std::size_t>(ti)] = 8;
                    else cached_win[static_cast<std::size_t>(ti)] = 9;
                }
            };
            resynth_all_unsolved();

            SynthTelemetry traj_telem;
            int steps_done = 0;
            bool traj_ok = true;

            while (remaining > 0) {
                // Pick next target according to order_mode
                int pick = -1;
                double best_rank = 1e18;
                for (int ti = 0; ti < nT; ++ti) {
                    if (solved[static_cast<std::size_t>(ti)]) continue;
                    const auto& rec = cached_recipes[static_cast<std::size_t>(ti)];
                    if (!rec.valid()) continue;
                    double rank = static_cast<double>(rec.cost);
                    if (tc.order_mode == 1 && remaining > 1) {
                        int64_t min_d = std::numeric_limits<int64_t>::max();
                        const int64_t tv = targets[static_cast<std::size_t>(ti)];
                        for (int tj = 0; tj < nT; ++tj) {
                            if (tj == ti || solved[static_cast<std::size_t>(tj)]) continue;
                            const int64_t d = std::llabs(tv - targets[static_cast<std::size_t>(tj)]);
                            if (d < min_d) min_d = d;
                        }
                        if (min_d < (tv / 8)) {
                            rank -= 0.40 * static_cast<double>(sum.max_target_bits - bit_width_u64(min_d));
                        }
                    } else if (tc.order_mode == 2) {
                        // Sorted ascending with mild cost tie-break
                        rank = static_cast<double>(ti) + 0.15 * static_cast<double>(rec.cost);
                    } else if (tc.order_mode == 3) {
                        // Sorted descending with mild cost tie-break
                        rank = static_cast<double>(nT - 1 - ti) + 0.15 * static_cast<double>(rec.cost);
                    }
                    if (rank < best_rank) {
                        best_rank = rank;
                        pick = ti;
                    }
                }
                if (pick < 0) {
                    traj_ok = false;
                    break;
                }

                const int64_t T_val = targets[static_cast<std::size_t>(pick)];
                const Recipe rec = cached_recipes[static_cast<std::size_t>(pick)];
                const int wk = cached_win[static_cast<std::size_t>(pick)];
                if (wk == 1) ++traj_telem.direct_hits;
                else if (wk == 2) ++traj_telem.binary_hits;
                else if (wk == 3) ++traj_telem.qr_hits;
                else if (wk == 4) ++traj_telem.factor_down_hits;
                else if (wk == 5) ++traj_telem.overshoot_hits;
                else if (wk == 6) ++traj_telem.shift_hits;
                else if (wk == 7) ++traj_telem.shift_overshoot_hits;
                else if (wk == 8) ++traj_telem.cascaded_hits;
                else ++traj_telem.fallback_hits;

                solved[static_cast<std::size_t>(pick)] = 1;
                --remaining;
                ++steps_done;

                // Decide which live anchor slot (if any) receives T_val for 0 extra ops!
                int final_dst = -1;
                int evicted_reg = -1;
                int updated_slot = -1;
                if (rec.cost > 0 && remaining > 0) {
                    if (static_cast<int>(live_anchors.size()) < k_anc) {
                        final_dst = anc_regs[live_anchors.size()];
                        updated_slot = static_cast<int>(live_anchors.size());
                    } else {
                        int64_t t_min_dist = std::numeric_limits<int64_t>::max();
                        for (int tj = 0; tj < nT; ++tj) {
                            if (solved[static_cast<std::size_t>(tj)]) continue;
                            const int64_t d = std::llabs(T_val - targets[static_cast<std::size_t>(tj)]);
                            if (d < t_min_dist) t_min_dist = d;
                        }
                        int worst_s = -1;
                        int64_t worst_md = -1;
                        for (int s = 0; s < static_cast<int>(live_anchors.size()); ++s) {
                            int64_t md = std::numeric_limits<int64_t>::max();
                            const int64_t av = live_anchors[static_cast<std::size_t>(s)].val;
                            for (int tj = 0; tj < nT; ++tj) {
                                if (solved[static_cast<std::size_t>(tj)]) continue;
                                const int64_t d = std::llabs(av - targets[static_cast<std::size_t>(tj)]);
                                if (d < md) md = d;
                            }
                            if (md > worst_md) {
                                worst_md = md;
                                worst_s = s;
                            }
                        }
                        if (worst_s >= 0 && t_min_dist < worst_md) {
                            updated_slot = worst_s;
                            final_dst = live_anchors[static_cast<std::size_t>(worst_s)].reg;
                            evicted_reg = final_dst;
                        }
                    }
                }

                if (rec.cost > 0) {
                    compile_recipe(tbl, rec, scratch, 0, final_dst, prog);
                }

                if (updated_slot >= 0) {
                    if (updated_slot == static_cast<int>(live_anchors.size())) {
                        live_anchors.push_back(LiveAnchor{T_val, final_dst});
                    } else {
                        live_anchors[static_cast<std::size_t>(updated_slot)].val = T_val;
                    }

                    // Optionally absorb live_anchors into full C3 table every `refresh_every` steps!
                    if (tc.refresh_every > 0 && (steps_done % tc.refresh_every) == 0 && remaining >= 4 &&
                        elapsed_since(t_start) < arm_c_deadline) {
                        std::vector<int64_t> full_vals = pool_vals;
                        std::vector<int> full_regs = pool_regs;
                        for (const auto& la : live_anchors) {
                            full_vals.push_back(la.val);
                            full_regs.push_back(la.reg);
                        }
                        tbl.build(full_vals, full_regs, pz.value_limit, eff_table_bits, true, true, c3_cap);
                        ++sum.arm_c.full_evals;
                        // All live_anchors are now inside tbl; clear extra_anchors until new targets arrive
                        // Wait: keep pool_vals as core so next eviction only touches anc_regs,
                        // and note any future eviction invalidates tbl if it was absorbed -> rebuild back to core!
                        // Simpler & 100% invariant-safe: after absorbing, resynth with empty extra_anchors,
                        // and rebuild tbl on the next eviction!
                        std::vector<LiveAnchor> empty_la;
                        #pragma omp parallel for schedule(dynamic, 1)
                        for (int ti = 0; ti < nT; ++ti) {
                            if (solved[static_cast<std::size_t>(ti)]) continue;
                            SynthTelemetry tmp;
                            cached_recipes[static_cast<std::size_t>(ti)] =
                                synth.synthesize(targets[static_cast<std::size_t>(ti)], true, &tmp, &empty_la);
                        }
                        // Note: since tbl now includes anc_regs, next eviction MUST rebuild tbl!
                        // Keep live_anchors tracking anc_regs; rebuild below handles it cleanly.
                    } else if (tbl.pool_size > actual_core && evicted_reg >= 0) {
                        // Previous refresh had absorbed anc_regs into tbl; rebuild tbl with current live_anchors!
                        std::vector<int64_t> full_vals = pool_vals;
                        std::vector<int> full_regs = pool_regs;
                        for (const auto& la : live_anchors) {
                            full_vals.push_back(la.val);
                            full_regs.push_back(la.reg);
                        }
                        tbl.build(full_vals, full_regs, pz.value_limit, eff_table_bits, true, true, c3_cap);
                        ++sum.arm_c.full_evals;
                        std::vector<LiveAnchor> empty_la;
                        #pragma omp parallel for schedule(dynamic, 1)
                        for (int ti = 0; ti < nT; ++ti) {
                            if (solved[static_cast<std::size_t>(ti)]) continue;
                            SynthTelemetry tmp;
                            cached_recipes[static_cast<std::size_t>(ti)] =
                                synth.synthesize(targets[static_cast<std::size_t>(ti)], true, &tmp, &empty_la);
                        }
                    } else {
                        // ULTRA-FAST incremental update (0 C3 rebuilds!):
                        // Re-synth only recipes invalidated by evicted_reg, and try new anchor on all unsolved!
                        const LiveAnchor new_la{T_val, final_dst};
                        #pragma omp parallel for schedule(dynamic, 1)
                        for (int ti = 0; ti < nT; ++ti) {
                            if (solved[static_cast<std::size_t>(ti)]) continue;
                            const int64_t Tu = targets[static_cast<std::size_t>(ti)];
                            if (evicted_reg >= 0 && recipe_uses_extra(cached_recipes[static_cast<std::size_t>(ti)], evicted_reg)) {
                                SynthTelemetry tmp;
                                cached_recipes[static_cast<std::size_t>(ti)] =
                                    synth.synthesize(Tu, true, &tmp, &live_anchors);
                                if (tmp.shift_hits) cached_win[static_cast<std::size_t>(ti)] = 6;
                                else if (tmp.shift_overshoot_hits) cached_win[static_cast<std::size_t>(ti)] = 7;
                            } else {
                                int wk_u = cached_win[static_cast<std::size_t>(ti)];
                                synth.try_single_live_anchor(Tu, new_la, true,
                                                             cached_recipes[static_cast<std::size_t>(ti)], wk_u);
                                cached_win[static_cast<std::size_t>(ti)] = wk_u;
                            }
                        }
                    }
                }
            }

            if (!traj_ok) continue;

            auto pruned = prune_dead_ops(pz, prog);
            auto vr = santa2026::verify_program(pz, pruned, true);
            if (!vr.valid) {
                vr = santa2026::verify_program(pz, prog, true);
                if (vr.valid) pruned = std::move(prog);
            }

            if (vr.valid) {
                const int pre_ops = core_spec.preamble_ops();
                const int t_sum = vr.length - pre_ops;
                if (cfg.verbose) {
                    std::fprintf(stderr,
                                 "[%s][ArmC:%s] core=%d anc=%d pre=%d total=%d (%.2f/T) pk=%d\n",
                                 pz.id.c_str(), tc.name, actual_core, k_anc,
                                 pre_ops, vr.length, nT > 0 ? static_cast<double>(vr.length) / nT : 0.0,
                                 vr.peak_live_regs);
                }
                if (!sum.arm_c.valid || vr.length < sum.arm_c.total_ops) {
                    sum.arm_c.valid = true;
                    sum.arm_c.total_ops = vr.length;
                    sum.arm_c.preamble_ops = pre_ops;
                    sum.arm_c.target_ops_sum = std::max(0, t_sum);
                    sum.arm_c.mean_target_ops = nT > 0 ? static_cast<double>(std::max(0, t_sum)) / nT : 0.0;
                    sum.arm_c.basis_size = actual_core + static_cast<int>(live_anchors.size());
                    sum.arm_c.peak_live_regs = vr.peak_live_regs;
                    sum.arm_c.synth_telem = traj_telem;
                    sum.arm_c.program = std::move(pruned);
                    sum.arm_c.best_basis = core_spec;
                }
            }
        }
        sum.arm_c.elapsed_sec = elapsed_since(t_c0);
    }

    // Pick overall best valid arm
    const std::array<const ArmResult*, 3> arms = {&sum.arm_a, &sum.arm_b, &sum.arm_c};
    for (const ArmResult* ar : arms) {
        if (ar->valid && ar->total_ops < sum.best_ops) {
            sum.best_ops = ar->total_ops;
            sum.best_arm = ar->arm_name;
            sum.best_peak_live = ar->peak_live_regs;
            sum.best_program = ar->program;
        }
    }
    sum.total_elapsed_sec = elapsed_since(t_start);
    return sum;
}

}  // namespace dense_pool
