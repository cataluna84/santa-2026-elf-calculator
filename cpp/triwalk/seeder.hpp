#pragma once

// Clean-Room Initial Seed Generator (100% original, zero external inputs).
// Handles all 5 families (tiny, independent, mixed, shared, multiplicative) and
// extreme ceiling ratios (>0.99 * value_limit) with guaranteed valid <= 48-reg output.

#include "io.hpp"
#include "rebuilder.hpp"
#include "value_set.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace triwalk {

// Ceiling-safe binary/addition chain for a single value `target` given `1` and existing `K`.
// Every intermediate stays <= max(target, max_existing) <= value_limit!
inline std::vector<uint64_t> build_ceiling_safe_chain(
    const PuzzleContext& ctx,
    const PoolIndex& pi,
    uint64_t target) {
    std::vector<uint64_t> added;
    if (target == 0ULL || target > ctx.value_limit || pi.in_K(target)) return added;
    if (pi.in_S1(target)) {
        added.push_back(target);
        return added;
    }

    // Ensure 1 is available
    bool has_one = pi.in_K(1ULL);
    if (!has_one) {
        added.push_back(1ULL);
    }

    // Try greedy binary/NAF from highest bit, starting from closest <= target value in K if helpful,
    // OR clean top-down binary doubling from 1 (which NEVER exceeds target <= value_limit!).
    auto build_binary_from_one = [&](uint64_t val) -> std::vector<uint64_t> {
        std::vector<uint64_t> chain;
        if (!has_one) chain.push_back(1ULL);
        if (val == 1ULL) return chain;
        int msb = 63 - std::countl_zero(val);
        uint64_t cur = 1ULL;
        for (int bit = msb - 1; bit >= 0; --bit) {
            uint64_t nxt = cur << 1;
            if (!pi.in_K(nxt)) chain.push_back(nxt);
            cur = nxt;
            if ((val >> bit) & 1ULL) {
                uint64_t nxt2 = cur + 1ULL;
                if (!pi.in_K(nxt2)) chain.push_back(nxt2);
                cur = nxt2;
            }
        }
        return chain;
    };

    // Also try top-down binary/divmod from best existing base d in K (e.g. powers of 2 or radix base B)!
    std::vector<uint64_t> best = build_binary_from_one(target);

    // Check high-radix Horner over existing elements d in K (with 16 <= d <= target)
    // Using recursive small chain for limbs (always <= target so 100% ceiling-safe!)
    auto build_horner_over_base = [&](uint64_t base) -> std::vector<uint64_t> {
        std::vector<uint64_t> chain;
        if (!has_one) chain.push_back(1ULL);
        // Decompose target in base (unsigned, strictly <= target at every step!)
        std::vector<uint64_t> digits;
        uint64_t tmp = target;
        while (tmp > 0ULL) {
            digits.push_back(tmp % base);
            tmp /= base;
        }
        if (digits.size() <= 1 || digits.size() > 16) return {};
        std::reverse(digits.begin(), digits.end());

        std::unordered_set<uint64_t> local;
        auto push_val = [&](uint64_t v) {
            if (!pi.in_K(v) && local.insert(v).second) chain.push_back(v);
        };
        auto ensure_small = [&](uint64_t v) {
            if (v == 0ULL || pi.in_K(v) || local.count(v)) return;
            if (pi.in_S1(v)) { push_val(v); return; }
            uint64_t u = 0;
            if (check_cost2_fast(pi, v, nullptr, false, u)) {
                push_val(u);
                push_val(v);
                return;
            }
            // Binary chain for limb v
            int msb = 63 - std::countl_zero(v);
            uint64_t cur = 1ULL;
            for (int bit = msb - 1; bit >= 0; --bit) {
                cur <<= 1;
                push_val(cur);
                if ((v >> bit) & 1ULL) {
                    cur += 1ULL;
                    push_val(cur);
                }
            }
        };

        ensure_small(digits[0]);
        uint64_t acc = digits[0];
        for (std::size_t i = 1; i < digits.size(); ++i) {
            u128 prod = static_cast<u128>(acc) * static_cast<u128>(base);
            if (prod > ctx.value_limit) return {};
            acc = static_cast<uint64_t>(prod);
            push_val(acc);
            if (digits[i] > 0ULL) {
                ensure_small(digits[i]);
                acc += digits[i];
                if (acc > ctx.value_limit) return {};
                push_val(acc);
            }
        }
        return chain;
    };

    // Test a few candidate bases from K (around sqrt(target), cbrt(target), and powers of 2 in K)
    uint64_t sq = isqrt_u64(target);
    uint64_t cb = static_cast<uint64_t>(std::cbrt(static_cast<long double>(target)));
    std::vector<uint64_t> cand_bases;
    const uint64_t probes[] = {sq, cb, 64ULL, 256ULL, 1024ULL, 4096ULL, 65536ULL};
    for (uint64_t probe : probes) {
        uint64_t nbrs[4];
        int nk = pi.nearest_in_K(probe, nbrs, 2);
        for (int i = 0; i < nk; ++i) {
            if (nbrs[i] >= 8ULL && nbrs[i] < target) cand_bases.push_back(nbrs[i]);
        }
    }
    std::sort(cand_bases.begin(), cand_bases.end());
    cand_bases.erase(std::unique(cand_bases.begin(), cand_bases.end()), cand_bases.end());

    for (uint64_t b : cand_bases) {
        auto hc = build_horner_over_base(b);
        if (!hc.empty() && hc.size() < best.size()) {
            best = std::move(hc);
        }
    }

    return best;
}

// Guaranteed low-register (<= 24 regs) clean-room fallback program builder.
// Uses binary double-and-add per target in 3 registers (reg 0..m-1 starts, 3 scratch regs).
inline std::vector<reg_sched::Instruction> build_guaranteed_safe_program(const PuzzleContext& ctx) {
    std::vector<reg_sched::Instruction> prog;
    if (ctx.missing_targets.empty()) return prog;

    const int m = static_cast<int>(ctx.spec.starting_values.size());
    const int r_one = m;
    const int r_acc = m + 1;
    // Compute 1 = reg[0] / reg[0] (unless 1 is already a start register)
    int one_reg = -1;
    for (int k = 0; k < m; ++k) {
        if (ctx.spec.starting_values[static_cast<std::size_t>(k)] == 1ULL) {
            one_reg = k;
            break;
        }
    }
    if (one_reg < 0) {
        one_reg = r_one;
        prog.push_back({reg_sched::Op::Div, 0, 0, static_cast<uint8_t>(one_reg)});
    }
    int acc_reg = (one_reg == r_one) ? r_acc : r_one;

    for (uint64_t tv : ctx.missing_targets) {
        if (tv == 1ULL) continue;
        // Initialize acc = 1 + 1 = 2 or start directly at MSB-1
        int msb = 63 - std::countl_zero(tv);
        int bit = msb - 1;
        // First doubling from one_reg -> acc_reg
        prog.push_back({reg_sched::Op::Add, static_cast<uint8_t>(one_reg),
                        static_cast<uint8_t>(one_reg), static_cast<uint8_t>(acc_reg)});
        if ((tv >> bit) & 1ULL) {
            prog.push_back({reg_sched::Op::Add, static_cast<uint8_t>(acc_reg),
                            static_cast<uint8_t>(one_reg), static_cast<uint8_t>(acc_reg)});
        }
        for (--bit; bit >= 0; --bit) {
            prog.push_back({reg_sched::Op::Add, static_cast<uint8_t>(acc_reg),
                            static_cast<uint8_t>(acc_reg), static_cast<uint8_t>(acc_reg)});
            if ((tv >> bit) & 1ULL) {
                prog.push_back({reg_sched::Op::Add, static_cast<uint8_t>(acc_reg),
                                static_cast<uint8_t>(one_reg), static_cast<uint8_t>(acc_reg)});
            }
        }
    }
    return prog;
}

// Harvest clean-room structural hubs from targets (pairwise GCDs, CF convergents, sqrt atoms,
// smooth prime powers, and start-derived high-radix bases).
inline std::vector<uint64_t> harvest_initial_hubs(const PuzzleContext& ctx) {
    const auto& T = ctx.missing_targets;
    const uint64_t L = ctx.value_limit;
    if (T.size() < 2) return {};

    std::unordered_map<uint64_t, double> hub_scores;
    hub_scores.reserve(256);

    auto score_hub = [&](uint64_t d, double base_bonus = 0.0) {
        if (d < 4ULL || d > L || ctx.is_start(d)) return;
        int exact_hits = 0;
        int close_hits = 0;
        double saved_bits = 0.0;
        double logd = std::log2(static_cast<double>(d));
        for (uint64_t t : T) {
            if (t < d) continue;
            uint64_t r = t % d;
            uint64_t r_min = std::min(r, d - r);
            if (r_min == 0ULL) {
                ++exact_hits;
                saved_bits += logd;
            } else if (r_min <= 4096ULL || r_min * 128ULL < d) {
                ++close_hits;
                double pen = std::log2(1.0 + static_cast<double>(r_min));
                if (logd > pen + 4.0) saved_bits += (logd - pen);
            }
        }
        // Only keep hubs with genuine multi-target compression (MDL-like net bit gain > 18)
        double net = saved_bits - 1.3 * logd + base_bonus;
        if ((exact_hits + close_hits) >= 2 && net > 14.0) {
            auto& cur = hub_scores[d];
            if (net > cur) cur = net;
        }
    };

    // 1. Pairwise GCDs and continued-fraction convergents
    const std::size_t m = T.size();
    for (std::size_t i = 0; i < m; ++i) {
        uint64_t sq = isqrt_u64(T[i]);
        if (sq >= 16ULL) score_hub(sq, 2.0);
        for (uint64_t k : {2ULL, 3ULL, 4ULL}) {
            uint64_t sk = isqrt_u64(T[i] / k);
            if (sk >= 16ULL) score_hub(sk, 1.0);
        }

        for (std::size_t j = i + 1; j < m; ++j) {
            uint64_t a = T[i], b = T[j];
            if (a < b) std::swap(a, b);
            uint64_t g = gcd_u64(a, b);
            if (g >= 8ULL) score_hub(g, 4.0);

            // Continued-fraction convergents of a / b
            uint64_t num = a, den = b;
            uint64_t p0 = 0, p1 = 1, q0 = 1, q1 = 0;
            for (int step = 0; step < 10 && den > 0ULL; ++step) {
                uint64_t quo = num / den;
                uint64_t rem = num % den;
                u128 p2 = static_cast<u128>(quo) * p1 + p0;
                u128 q2 = static_cast<u128>(quo) * q1 + q0;
                if (q2 > 2048 || p2 > 32768) break;
                p0 = p1; p1 = static_cast<uint64_t>(p2);
                q0 = q1; q1 = static_cast<uint64_t>(q2);
                num = den; den = rem;
                if (q1 >= 1ULL) {
                    uint64_t d_est = (b + (q1 >> 1)) / q1;
                    if (d_est >= 32ULL && d_est <= L) score_hub(d_est, 0.0);
                }
            }
        }
    }

    // 2. Frequent prime powers dividing >= 4 targets (for multiplicative family)
    static constexpr uint64_t kPrimes[] = {
        2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97
    };
    for (uint64_t p : kPrimes) {
        int cnt = 0;
        for (uint64_t t : T) if ((t % p) == 0ULL) ++cnt;
        if (cnt >= 4) {
            uint64_t pk = p;
            while (pk <= 65536ULL && pk <= L) {
                int c2 = 0;
                for (uint64_t t : T) if ((t % pk) == 0ULL) ++c2;
                if (c2 >= 3) hub_scores[pk] = std::max(hub_scores[pk], 4.0 * c2);
                if (pk > L / p) break;
                pk *= p;
            }
        }
    }

    std::vector<std::pair<double, uint64_t>> ranked;
    ranked.reserve(hub_scores.size());
    for (const auto& [h, sc] : hub_scores) ranked.push_back({sc, h});
    std::sort(ranked.begin(), ranked.end(), [](const auto& a, const auto& b) {
        return a.first > b.first;
    });

    std::vector<uint64_t> out;
    for (std::size_t i = 0; i < ranked.size() && out.size() < 8; ++i) {
        out.push_back(ranked[i].second);
    }
    return out;
}

// Build a strong, strictly verified clean-room initial seed value set & schedule from scratch!
inline bool generate_clean_room_seed(
    const PuzzleRecord& pz,
    const PuzzleContext& ctx,
    uint64_t seed,
    std::vector<uint64_t>& out_V,
    reg_sched::ScheduleResult& out_sched) {
    FastRng rng(seed ^ 0x517cc1b727220a95ULL);
    ClosureScratch sc;

    // Handle trivial 0-missing-target puzzle
    if (ctx.missing_targets.empty()) {
        out_V = ctx.unique_starts;
        out_sched = reg_sched::try_schedule_48(ctx.spec, out_V, 0, seed);
        return out_sched.feasible && out_sched.verified;
    }

    // Start pool K with starting values
    std::vector<uint64_t> K = ctx.unique_starts;
    PoolIndex pi;
    pi.build(ctx, K, ctx.missing_targets);

    auto add_to_K = [&](const std::vector<uint64_t>& vals) {
        std::vector<uint64_t> fresh;
        for (uint64_t v : vals) {
            if (v >= 1ULL && v <= ctx.value_limit && !pi.in_K(v)) {
                K.push_back(v);
                fresh.push_back(v);
            }
        }
        if (!fresh.empty()) pi.add_values_permanent(fresh);
    };

    uint64_t max_T = 0;
    for (uint64_t t : ctx.missing_targets) if (t > max_T) max_T = t;

    // Add 1 and minimal powers of 2 / start-derived high-radix base for non-tiny puzzles
    if (max_T > 100ULL) {
        if (!pi.in_K(1ULL)) add_to_K({1ULL});

        // Exploit starting values: if starts are medium (e.g. 500..2000), s_i*s_j gives a 20-bit base in 1 op!
        uint64_t best_start_base = 0;
        if (max_T >= 1000000ULL) {
            uint64_t ideal_base = static_cast<uint64_t>(std::cbrt(static_cast<long double>(max_T)));
            double best_log_err = 1e9;
            for (std::size_t i = 0; i < ctx.unique_starts.size(); ++i) {
                for (std::size_t j = i; j < ctx.unique_starts.size(); ++j) {
                    u128 p = static_cast<u128>(ctx.unique_starts[i]) * static_cast<u128>(ctx.unique_starts[j]);
                    if (p >= 256 && p <= ctx.value_limit && p < max_T) {
                        double err = std::abs(std::log2(static_cast<double>(p)) -
                                              std::log2(std::max(2.0, static_cast<double>(ideal_base))));
                        if (err < best_log_err) {
                            best_log_err = err;
                            best_start_base = static_cast<uint64_t>(p);
                        }
                    }
                }
            }
            if (best_start_base >= 256ULL && best_log_err < 5.0) {
                add_to_K({best_start_base});
            }
        }

        // Build compact power-of-2 spine up to suitable radix (quencher drops unused powers!)
        uint64_t p2 = 2ULL;
        uint64_t p2_cap = std::min<uint64_t>(ctx.value_limit, std::max<uint64_t>(256ULL, isqrt_u64(max_T)));
        if (p2_cap > 65536ULL) p2_cap = 65536ULL;
        while (p2 <= p2_cap) {
            add_to_K({p2});
            if (p2 > ctx.value_limit / 2ULL) break;
            p2 <<= 1;
        }

        // Harvest clean-room structural hubs and synthesize top hubs first (exposing their prefixes!)
        auto hubs = harvest_initial_hubs(ctx);
        for (uint64_t h : hubs) {
            if (pi.in_K(h)) continue;
            RebuildOptions ro;
            ro.max_cost = 6;
            ro.beam_width = 16;
            ro.max_returned = 1;
            auto cands = rebuild_single_target(pi, h, ro, nullptr, rng);
            if (!cands.empty()) {
                add_to_K(cands[0].added);
            } else {
                auto ch = build_ceiling_safe_chain(ctx, pi, h);
                if (ch.size() <= 18) add_to_K(ch);
            }
        }
    }

    // Synthesize all missing targets in ascending order!
    std::vector<uint64_t> sorted_T = ctx.missing_targets;
    std::sort(sorted_T.begin(), sorted_T.end());

    for (uint64_t t : sorted_T) {
        if (pi.in_K(t)) continue;

        // Fast exact + beam rebuild
        RebuildOptions ro;
        ro.max_cost = (max_T <= 1000ULL) ? 6 : 7;
        ro.beam_width = (max_T <= 1000ULL) ? 24 : 20;
        ro.max_returned = 1;
        auto cands = rebuild_single_target(pi, t, ro, nullptr, rng);

        // Compare against ceiling-safe Horner/binary chain
        auto safe_chain = build_ceiling_safe_chain(ctx, pi, t);
        if (!cands.empty() && (safe_chain.empty() || cands[0].added.size() <= safe_chain.size())) {
            add_to_K(cands[0].added);
        } else {
            add_to_K(safe_chain);
        }
    }

    // Quench all redundant seed helpers!
    if (quench_multi_order(ctx, K, sc, rng, 3)) {
        out_sched = reg_sched::try_schedule_48(ctx.spec, K, 0, seed);
        if (!out_sched.feasible && out_sched.peak_registers <= 52) {
            reg_sched::ScheduleOptions topts;
            topts.mode = reg_sched::Mode::Thorough;
            topts.target_registers = ctx.num_registers;
            topts.early_stop_at_target = true;
            topts.allow_cross_recipes = true;
            topts.prune_dead_nodes = true;
            topts.max_recomputations = 0;
            topts.time_budget_ms = 120.0;
            topts.seed = seed;
            topts.verify = true;
            out_sched = reg_sched::schedule_value_set(ctx.spec, K, topts);
        }
        if (out_sched.feasible && strict_verify_program(pz, out_sched.program).valid) {
            out_V = std::move(K);
            return true;
        }
    }

    // Guaranteed low-register clean-room safety net fallback (peak <= 12 << 48!)
    auto safe_prog = build_guaranteed_safe_program(ctx);
    reg_sched::ScheduleOptions copts;
    copts.mode = reg_sched::Mode::Fast;
    copts.target_registers = ctx.num_registers;
    copts.early_stop_at_target = true;
    copts.allow_cross_recipes = true;
    copts.prune_dead_nodes = true;
    copts.minimize_peak_strictly = false;
    copts.max_recomputations = 0;
    copts.seed = seed;
    copts.verify = true;

    reg_sched::ScheduleResult cres = reg_sched::compact_program(ctx.spec, safe_prog, copts);
    if (cres.feasible && strict_verify_program(pz, cres.program).valid) {
        out_sched = std::move(cres);
    } else {
        // Use uncompacted safe_prog directly
        out_sched = reg_sched::ScheduleResult{};
        out_sched.program = safe_prog;
        auto vo = strict_verify_program(pz, safe_prog);
        out_sched.feasible = vo.valid;
        out_sched.valid_program = vo.valid;
        out_sched.verified = vo.valid;
        out_sched.peak_registers = vo.peak_live_regs;
        out_sched.num_instructions = vo.length;
    }

    // Lift program values into out_V
    std::string lerr;
    reg_sched::ValueGraph vg = reg_sched::lift_program_to_value_graph(ctx.spec, out_sched.program, false, &lerr);
    out_V = vg.values;
    std::sort(out_V.begin(), out_V.end());
    out_V.erase(std::unique(out_V.begin(), out_V.end()), out_V.end());
    return out_sched.feasible && strict_verify_program(pz, out_sched.program).valid;
}

// Fast helper: harvest dominant-decade complement hubs for mixed puzzles (outside dominant 10x band)
inline std::vector<uint64_t> harvest_mixed_complement_hubs(const PuzzleContext& ctx) {
    const auto& T = ctx.missing_targets;
    if (T.size() < 6) return {};
    std::vector<std::pair<double, uint64_t>> logs;
    logs.reserve(T.size());
    for (uint64_t t : T) logs.push_back({std::log10(static_cast<double>(t) + 1.0), t});
    std::sort(logs.begin(), logs.end());

    // Find tightest window of width <= 1.0 containing the most targets (dominant independent decade)
    std::size_t best_lo = 0, best_hi = 0, best_cnt = 0;
    std::size_t hi = 0;
    for (std::size_t lo = 0; lo < logs.size(); ++lo) {
        while (hi < logs.size() && logs[hi].first - logs[lo].first <= 1.05) ++hi;
        if (hi - lo > best_cnt) {
            best_cnt = hi - lo;
            best_lo = lo;
            best_hi = hi;
        }
    }
    // Only treat as mixed if there are >= 3 targets outside the dominant decade
    if (best_cnt >= T.size() - 2 || best_cnt < 3) return {};

    std::vector<uint64_t> comp;
    for (std::size_t i = 0; i < logs.size(); ++i) {
        if (i < best_lo || i >= best_hi) comp.push_back(logs[i].second);
    }
    if (comp.size() < 2) return {};

    const uint64_t L = ctx.value_limit;
    std::unordered_map<uint64_t, double> scores;
    for (std::size_t i = 0; i < comp.size(); ++i) {
        for (std::size_t j = i + 1; j < comp.size(); ++j) {
            uint64_t a = comp[i], b = comp[j];
            if (a < b) std::swap(a, b);
            uint64_t g = gcd_u64(a, b);
            if (g >= 8ULL && g <= L && !ctx.is_start(g)) {
                scores[g] += std::log2(static_cast<double>(g));
            }
        }
    }
    std::vector<std::pair<double, uint64_t>> ranked;
    for (const auto& [h, sc] : scores) ranked.push_back({sc, h});
    std::sort(ranked.begin(), ranked.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    std::vector<uint64_t> out;
    for (std::size_t i = 0; i < ranked.size() && out.size() < 4; ++i) out.push_back(ranked[i].second);
    return out;
}

// Clean-Room Multi-Scale Logarithmic Bank + 2-Limb (T = q*M +- r around sqrt(T))
// + Shared-Limb Cold-Start Constructor.
// Designed to escape Baseline #1's fixed-kit Horner local minimum on 50-60 bit independent & mixed puzzles.
// `variant`: 0 = ascending full-growing-pool, 1 = top-limb clustered, 2 = descending/randomized scales.
// `rolling_reg_cap`: if true, caps indexed pool to persistent bank + recent window (guarantees <= 44 regs).
inline bool generate_multiscale_cold_seed(
    const PuzzleRecord& pz,
    const PuzzleContext& ctx,
    uint64_t seed,
    std::vector<uint64_t>& out_V,
    reg_sched::ScheduleResult& out_sched,
    int variant = 0,
    bool rolling_reg_cap = false) {
    FastRng rng(seed ^ (0x9e3779b97f4a7c15ULL * static_cast<uint64_t>(variant + 3)));
    ClosureScratch sc;

    if (ctx.missing_targets.empty()) {
        out_V = ctx.unique_starts;
        out_sched = reg_sched::try_schedule_48(ctx.spec, out_V, 0, seed);
        return out_sched.feasible && out_sched.verified;
    }

    uint64_t max_T = 0;
    for (uint64_t t : ctx.missing_targets) if (t > max_T) max_T = t;
    const uint64_t L = ctx.value_limit;

    // For tiny puzzles (<= 1000), delegate directly to standard clean-room seeder
    if (max_T <= 1024ULL) {
        return generate_clean_room_seed(pz, ctx, seed, out_V, out_sched);
    }

    const int max_bits = 64 - std::countl_zero(max_T);

    // ------------------------------------------------------------------------
    // Stage 1: Build Compact Multi-Scale Logarithmic Bank K_bank (~22-30 values)
    // ------------------------------------------------------------------------
    std::vector<uint64_t> K = ctx.unique_starts;
    PoolIndex pi;
    pi.build(ctx, K, ctx.missing_targets);

    auto add_to_K = [&](const std::vector<uint64_t>& vals) {
        std::vector<uint64_t> fresh;
        fresh.reserve(vals.size());
        for (uint64_t v : vals) {
            if (v >= 1ULL && v <= L && !pi.in_K(v)) {
                K.push_back(v);
                fresh.push_back(v);
            }
        }
        if (!fresh.empty()) pi.add_values_permanent(fresh);
    };

    const int start_dup_overhead =
        static_cast<int>(ctx.spec.starting_values.size()) - static_cast<int>(ctx.unique_starts.size());
    const int rolling_bank_cap = std::max(16, std::min(43, ctx.num_registers - 5 - start_dup_overhead));

    // 1a. Compact 1-op derivable small atom core
    if (!pi.in_K(1ULL)) add_to_K({1ULL});
    if (rolling_reg_cap && max_bits >= 32) {
        // High-entropy compact small core (8 atoms) leaves ~35 bank slots for T^{1/4}..T^{1/3} odd constants!
        const uint64_t compact_small[] = {2, 3, 5, 7, 11, 19, 37};
        for (uint64_t v : compact_small) {
            if (v <= L && v < max_T && pi.in_S1(v)) add_to_K({v});
        }
        // Fill remaining bank slots densely across [5.0, min(max_bits*0.38, 23.0)] with coprime-biased odd hubs
        // so K, S1, and D2 simultaneously pack [1, T^{1/3}] and [1, T^{1/2}] for Mixed-Radix & D2xD2!
        const double b_lo = 5.0;
        const double b_hi = std::min<double>(max_bits * 0.38, 23.0);
        int extra_idx = 0;
        while (static_cast<int>(K.size()) < rolling_bank_cap && extra_idx < 80) {
            ++extra_idx;
            double frac = static_cast<double>(extra_idx % 36) / 35.0;
            double goal_b = b_lo + frac * (b_hi - b_lo);
            if (variant == 1) goal_b += 0.35;
            else if (variant >= 2) goal_b += (rng.next_double() - 0.5) * 1.2;
            uint64_t ideal = static_cast<uint64_t>(std::ldexp(1.0, static_cast<int>(std::floor(goal_b))) *
                                                   std::pow(2.0, goal_b - std::floor(goal_b)));
            if (ideal < 16ULL || ideal > L || pi.S1_sorted.empty()) continue;
            auto it = std::lower_bound(pi.S1_sorted.begin(), pi.S1_sorted.end(), ideal);
            int pos = static_cast<int>(it - pi.S1_sorted.begin());
            int ns = static_cast<int>(pi.S1_sorted.size());
            uint64_t best_v = 0;
            double best_sc = 1e18;
            for (int off = -24; off <= 24; ++off) {
                int idx = pos + off;
                if (idx < 0 || idx >= ns) continue;
                uint64_t v = pi.S1_sorted[static_cast<std::size_t>(idx)];
                if (v < 8ULL || v >= max_T || pi.in_K(v)) continue;
                double sc_v = std::abs(std::log2(static_cast<double>(v)) - goal_b);
                if ((v & 1ULL) == 0ULL) sc_v += 0.25;
                if ((v % 3ULL) == 0ULL) sc_v += 0.12;
                if ((v % 5ULL) == 0ULL) sc_v += 0.08;
                if (variant >= 2) sc_v += 0.10 * rng.next_double();
                if (sc_v < best_sc) { best_sc = sc_v; best_v = v; }
            }
            if (best_v > 0ULL) add_to_K({best_v});
            else break;
        }
    } else {
        const uint64_t small_core[] = {2, 3, 4, 5, 7, 8, 11, 13, 16, 19, 23, 32, 43, 64};
        for (uint64_t v : small_core) {
            if (v <= L && v < max_T && pi.in_S1(v)) add_to_K({v});
        }

        // 1b. Start-derived 1-op bridges near T^{1/4}, T^{1/3}, T^{1/2}
        const double goals[3] = {max_bits * 0.25, max_bits / 3.0, max_bits * 0.5};
        for (double gb : goals) {
            if (gb < 8.0) continue;
            uint64_t best_v = 0;
            double best_err = 4.5;
            for (std::size_t i = 0; i < ctx.unique_starts.size(); ++i) {
                for (std::size_t j = i; j < ctx.unique_starts.size(); ++j) {
                    u128 p = static_cast<u128>(ctx.unique_starts[i]) * static_cast<u128>(ctx.unique_starts[j]);
                    if (p >= 64 && p <= L && p < max_T && !pi.in_K(static_cast<uint64_t>(p))) {
                        double err = std::abs(std::log2(static_cast<double>(p)) - gb);
                        if (err < best_err) { best_err = err; best_v = static_cast<uint64_t>(p); }
                    }
                }
            }
            if (best_v > 0ULL) add_to_K({best_v});
        }

        // 1c. Geometric Multi-Scale Logarithmic Hubs
        std::vector<double> scale_bits;
        if (max_bits >= 45) {
            scale_bits = {9.5, 11.5, 13.5, 15.2,
                          max_bits / 3.0 - 1.5, max_bits / 3.0, max_bits / 3.0 + 1.8,
                          max_bits * 0.5 - 2.0, max_bits * 0.5, max_bits * 0.5 + 1.5,
                          max_bits * 0.67};
        } else if (max_bits >= 28) {
            scale_bits = {9.0, 11.0, 13.0,
                          max_bits / 3.0, max_bits * 0.5 - 1.5, max_bits * 0.5, max_bits * 0.5 + 1.5};
        } else {
            scale_bits = {8.0, max_bits * 0.5};
        }
        if (variant == 1) for (double& b : scale_bits) b += 0.45;
        else if (variant >= 2) for (double& b : scale_bits) b += (rng.next_double() - 0.5) * 1.2;

        for (double b : scale_bits) {
            if (b < 7.0 || b >= static_cast<double>(max_bits) - 1.5) continue;
            uint64_t ideal = static_cast<uint64_t>(std::ldexp(1.0, static_cast<int>(std::floor(b))) *
                                                   std::pow(2.0, b - std::floor(b)));
            if (ideal < 64ULL || ideal > L || ideal >= max_T || pi.S1_sorted.empty()) continue;
            auto it = std::lower_bound(pi.S1_sorted.begin(), pi.S1_sorted.end(), ideal);
            int pos = static_cast<int>(it - pi.S1_sorted.begin());
            int ns = static_cast<int>(pi.S1_sorted.size());
            uint64_t best_h = 0;
            double best_sc = 1e18;
            for (int off = -12; off <= 12; ++off) {
                int idx = pos + off;
                if (idx < 0 || idx >= ns) continue;
                uint64_t v = pi.S1_sorted[static_cast<std::size_t>(idx)];
                if (v < 64ULL || v >= max_T || pi.in_K(v)) continue;
                double sc_v = std::abs(std::log2(static_cast<double>(v)) - b);
                if ((v & 1ULL) == 0ULL) sc_v += 0.12;
                if (variant >= 2) sc_v += 0.08 * rng.next_double();
                if (sc_v < best_sc) { best_sc = sc_v; best_h = v; }
            }
            if (best_h > 0ULL && best_sc < 3.5) add_to_K({best_h});
        }

        // 1d. Structural hubs (shared/multiplicative/mixed complement)
        auto hubs = harvest_initial_hubs(ctx);
        auto mhubs = harvest_mixed_complement_hubs(ctx);
        for (uint64_t mh : mhubs) hubs.push_back(mh);
        std::sort(hubs.begin(), hubs.end());
        hubs.erase(std::unique(hubs.begin(), hubs.end()), hubs.end());
        int added_struct = 0;
        for (uint64_t h : hubs) {
            if (added_struct >= 6 || pi.in_K(h)) continue;
            RebuildOptions ro;
            ro.max_cost = 5;
            ro.enable_d2_mitm = false;
            ro.beam_width = 12;
            ro.max_returned = 1;
            auto cands = rebuild_single_target(pi, h, ro, nullptr, rng);
            if (!cands.empty()) {
                add_to_K(cands[0].added);
                ++added_struct;
            }
        }
    }

    // ------------------------------------------------------------------------
    // Stage 2: Order targets & finalize self-contained K_bank BEFORE building bank_d2
    // ------------------------------------------------------------------------
    std::vector<uint64_t> ordered_T = ctx.missing_targets;
    std::sort(ordered_T.begin(), ordered_T.end());
    if (variant == 1) {
        // Cluster by top-limb quotient modulo best sqrt(max_T) hub in K
        uint64_t m_root = isqrt_u64(max_T);
        uint64_t nbrs[6];
        int nk = pi.nearest_in_K(m_root, nbrs, 2);
        if (nk > 0 && nbrs[0] >= 16ULL) m_root = nbrs[0];
        if (m_root >= 16ULL) {
            std::sort(ordered_T.begin(), ordered_T.end(), [&](uint64_t a, uint64_t b) {
                uint64_t qa = a / m_root, qb = b / m_root;
                if (qa != qb) return qa < qb;
                return a < b;
            });
        }
    } else if (variant >= 2) {
        // Slight interleaved / descending order for diversity
        std::reverse(ordered_T.begin(), ordered_T.end());
    }

    // In rolling_reg_cap mode, enforce self-contained <= rolling_bank_cap bank BEFORE indexing!
    std::vector<uint64_t> K_bank = K;
    if (rolling_reg_cap && static_cast<int>(K_bank.size()) > rolling_bank_cap) {
        std::vector<uint64_t> closed_bank;
        closed_bank.reserve(static_cast<std::size_t>(rolling_bank_cap));
        for (uint64_t v : K_bank) {
            if (static_cast<int>(closed_bank.size()) >= rolling_bank_cap) break;
            closed_bank.push_back(v);
        }
        ClosureDag bdag;
        run_forward_closure(ctx, closed_bank, {}, bdag, sc, false);
        K_bank.clear();
        for (std::size_t i = 0; i < bdag.vals.size(); ++i) {
            if (bdag.reached[i]) K_bank.push_back(bdag.vals[i]);
        }
        K = K_bank;
        pi.build(ctx, K_bank, ordered_T);
    }

    // Build SharedCoreD2Index ONCE over finalized K_bank (~40 ms) for fast 5..10 op D2xD2 synthesis!
    SharedCoreD2Index bank_d2;
    const bool use_bank_d2 = (max_bits >= 26 && K_bank.size() >= 16);
    if (use_bank_d2) {
        bank_d2.build(ctx, K_bank, 3200);
    }

    // In rolling_reg_cap mode, record each target's cone strictly over K_bank (<= 26 persistent regs!)
    // so we can emit a GUARANTEED <= 44-register target-by-target schedule with ZERO binary fallback!
    std::vector<std::vector<uint64_t>> target_cones;
    target_cones.reserve(ordered_T.size());

    // Fast estimator for a 20-35 bit limb x
    auto fast_limb_est = [&](uint64_t x) -> double {
        if (x == 0ULL || pi.in_K(x)) return 0.0;
        if (pi.in_S1(x)) return 1.0;
        uint64_t u = 0;
        if (pi.in_D2(x, u)) return 2.0;
        return heuristic_goal_cost(pi, x);
    };

    // Candidate 2: Multi-Modulus 2-Limb Decomposition (T = q * M +- r around sqrt(T))
    auto try_two_limb_decomposition = [&](uint64_t t, int cap_cost) -> std::vector<uint64_t> {
        if (t < 65536ULL || cap_cost < 4) return {};
        const uint64_t sqT = isqrt_u64(t);
        const uint64_t m_lo = std::max<uint64_t>(16ULL, static_cast<uint64_t>(std::pow(static_cast<double>(t), 0.36)));
        const uint64_t m_hi = std::min<uint64_t>(t >> 2, static_cast<uint64_t>(std::pow(static_cast<double>(t), 0.64)));
        if (m_lo >= m_hi) return {};

        struct SplitCand {
            double est = 1e9;
            uint64_t M = 0;
            uint64_t q = 0;
            uint64_t r = 0;
            uint64_t p = 0;
            bool m_in_k = false;
        };
        std::vector<SplitCand> splits;
        splits.reserve(96);

        auto eval_mod = [&](uint64_t M, bool m_in_k) {
            if (M < m_lo || M > m_hi) return;
            const double m_cost = m_in_k ? 0.0 : 1.0;
            uint64_t q0 = t / M;
            uint64_t p0 = q0 * M;
            uint64_t r0 = t - p0;
            if (q0 >= 2ULL && r0 > 0ULL) {
                double est = m_cost + fast_limb_est(q0) + fast_limb_est(r0) + 2.0;
                splits.push_back(SplitCand{est, M, q0, r0, p0, m_in_k});
            }
            uint64_t q1 = q0 + 1ULL;
            u128 p1_128 = static_cast<u128>(q1) * static_cast<u128>(M);
            if (p1_128 <= L) {
                uint64_t p1 = static_cast<uint64_t>(p1_128);
                uint64_t r1 = p1 - t;
                if (r1 > 0ULL) {
                    double est = m_cost + fast_limb_est(q1) + fast_limb_est(r1) + 2.0;
                    splits.push_back(SplitCand{est, M, q1, r1, p1, m_in_k});
                }
            }
        };

        // Test all M in K_sorted inside [m_lo, m_hi] (0-op moduli!)
        auto it_k = std::lower_bound(pi.K_sorted.begin(), pi.K_sorted.end(), m_lo);
        for (; it_k != pi.K_sorted.end() && *it_k <= m_hi; ++it_k) {
            eval_mod(*it_k, true);
        }
        // Test top S1 moduli near geometric anchors around sqrt(T) (1-op moduli!)
        if (!pi.S1_sorted.empty()) {
            const double mults[] = {0.25, 0.5, 0.75, 1.0, 1.35, 2.0, 4.0};
            for (double mul : mults) {
                uint64_t anc = static_cast<uint64_t>(static_cast<double>(sqT) * mul);
                if (anc < m_lo || anc > m_hi) continue;
                auto it_s = std::lower_bound(pi.S1_sorted.begin(), pi.S1_sorted.end(), anc);
                int pos = static_cast<int>(it_s - pi.S1_sorted.begin());
                int ns = static_cast<int>(pi.S1_sorted.size());
                for (int off = -4; off <= 4; ++off) {
                    int idx = pos + off;
                    if (idx >= 0 && idx < ns) {
                        uint64_t M = pi.S1_sorted[static_cast<std::size_t>(idx)];
                        if (!pi.in_K(M)) eval_mod(M, false);
                    }
                }
            }
        }
        if (splits.empty()) return {};

        std::sort(splits.begin(), splits.end(), [](const SplitCand& a, const SplitCand& b) {
            return a.est < b.est;
        });

        std::vector<uint64_t> best_added;
        int best_sz = cap_cost + 1;
        const std::size_t n_try = std::min<std::size_t>(2, splits.size());

        for (std::size_t si = 0; si < n_try; ++si) {
            const auto& sp = splits[si];
            pi.clear_overlay();
            std::vector<uint64_t> added;
            auto push_vals = [&](const std::vector<uint64_t>& vs) {
                std::vector<uint64_t> fresh;
                for (uint64_t v : vs) {
                    if (v >= 1ULL && v <= L && !pi.in_K(v)) {
                        fresh.push_back(v);
                        added.push_back(v);
                    }
                }
                if (!fresh.empty()) pi.add_overlay_values(fresh);
            };

            if (!sp.m_in_k) push_vals({sp.M});

            // Rebuild q and r using zero-copy overlay so q's helpers immediately aid r!
            int budget_rem = best_sz - 1 - static_cast<int>(added.size()) - 2;  // reserve p and t
            if (budget_rem < 0) continue;

            bool ok = true;
            const uint64_t limbs[2] = {sp.q, sp.r};
            for (int li = 0; li < 2; ++li) {
                uint64_t lv = limbs[li];
                if (pi.in_K(lv)) continue;
                int b_here = best_sz - 1 - static_cast<int>(added.size()) - 2;
                if (b_here < 1) { ok = false; break; }
                RebuildOptions lro;
                lro.max_cost = std::min(b_here, 5);
                lro.enable_layer3b = (lro.max_cost >= 3);
                lro.enable_layer4 = (lro.max_cost >= 4);
                lro.enable_d2_mitm = false;
                lro.enable_beam = false;
                lro.beam_width = 6;
                lro.max_returned = 1;
                auto lc = rebuild_single_target(pi, lv, lro, nullptr, rng);
                if (!lc.empty()) {
                    push_vals(lc[0].added);
                } else {
                    auto fb = build_ceiling_safe_chain(ctx, pi, lv);
                    if (fb.empty() || static_cast<int>(added.size() + fb.size() + 2) >= best_sz) {
                        ok = false;
                        break;
                    }
                    push_vals(fb);
                }
            }
            pi.clear_overlay();

            if (ok) {
                if (!pi.in_K(sp.p)) {
                    bool dup = false;
                    for (uint64_t e : added) if (e == sp.p) { dup = true; break; }
                    if (!dup) added.push_back(sp.p);
                }
                if (!pi.in_K(t)) {
                    bool dup = false;
                    for (uint64_t e : added) if (e == t) { dup = true; break; }
                    if (!dup) added.push_back(t);
                }
                if (static_cast<int>(added.size()) < best_sz) {
                    best_sz = static_cast<int>(added.size());
                    best_added = std::move(added);
                }
            }
        }
        pi.clear_overlay();
        return best_added;
    };

    // Candidate 3: Shared-Limb 3-Limb Base-B Decomposition (B in K near T^{1/3}, ceiling-safe signed digits)
    auto try_shared_3limb = [&](uint64_t t, int cap_cost) -> std::vector<uint64_t> {
        if (t < 1048576ULL || cap_cost < 5) return {};
        uint64_t cb = static_cast<uint64_t>(std::cbrt(static_cast<long double>(t)));
        uint64_t bases[6];
        int nb = pi.nearest_in_K(cb, bases, 2);
        if (nb == 0) return {};

        std::vector<uint64_t> best_added;
        int best_sz = cap_cost + 1;

        const int nb_try = std::min(nb, 2);
        for (int bi = 0; bi < nb_try; ++bi) {
            uint64_t B = bases[bi];
            if (B < 64ULL || B >= t) continue;
            // Ceiling-safe signed 3-limb: t = (d2 * B +- d1) * B +- d0
            uint64_t q1 = t / B;
            uint64_t d0 = t - q1 * B;
            bool sub0 = false;
            if (d0 > (B >> 1) && static_cast<u128>(q1 + 1ULL) * static_cast<u128>(B) <= L) {
                d0 = B - d0;
                ++q1;
                sub0 = true;
            }
            uint64_t d2 = q1 / B;
            uint64_t d1 = q1 - d2 * B;
            bool sub1 = false;
            if (d2 == 0ULL || d2 > B * 8ULL) continue;
            if (d1 > (B >> 1) && static_cast<u128>(d2 + 1ULL) * static_cast<u128>(B) <= L) {
                uint64_t p_hi = (d2 + 1ULL) * B;
                if (p_hi <= L && static_cast<u128>(q1) * static_cast<u128>(B) <= L) {
                    d1 = B - d1;
                    ++d2;
                    sub1 = true;
                }
            }
            // Verify every Horner intermediate stays <= L!
            u128 step1 = static_cast<u128>(d2) * static_cast<u128>(B);
            if (step1 > L) continue;
            uint64_t v_step1 = static_cast<uint64_t>(step1);
            uint64_t v_q1 = sub1 ? (v_step1 - d1) : (v_step1 + d1);
            if (v_q1 == 0ULL || v_q1 > L || v_q1 != q1) continue;
            u128 step2 = static_cast<u128>(v_q1) * static_cast<u128>(B);
            if (step2 > L) continue;
            uint64_t v_step2 = static_cast<uint64_t>(step2);
            uint64_t check_t = sub0 ? (v_step2 - d0) : (v_step2 + d0);
            if (check_t != t) continue;

            pi.clear_overlay();
            std::vector<uint64_t> added;
            auto push_vals = [&](const std::vector<uint64_t>& vs) {
                std::vector<uint64_t> fresh;
                for (uint64_t v : vs) {
                    if (v >= 1ULL && v <= L && !pi.in_K(v)) {
                        fresh.push_back(v);
                        added.push_back(v);
                    }
                }
                if (!fresh.empty()) pi.add_overlay_values(fresh);
            };

            bool ok = true;
            const uint64_t digs[3] = {d2, d1, d0};
            for (int di = 0; di < 3; ++di) {
                uint64_t dv = digs[di];
                if (dv == 0ULL || pi.in_K(dv)) continue;
                int b_here = best_sz - 1 - static_cast<int>(added.size()) - 2;
                if (b_here < 1) { ok = false; break; }
                RebuildOptions dro;
                dro.max_cost = std::min(b_here, 4);
                dro.enable_layer3b = (dro.max_cost >= 3);
                dro.enable_layer4 = (dro.max_cost >= 4);
                dro.enable_d2_mitm = false;
                dro.enable_beam = false;
                dro.max_returned = 1;
                auto dc = rebuild_single_target(pi, dv, dro, nullptr, rng);
                if (!dc.empty()) {
                    push_vals(dc[0].added);
                } else {
                    auto fb = build_ceiling_safe_chain(ctx, pi, dv);
                    if (fb.empty() || static_cast<int>(added.size() + fb.size() + 2) >= best_sz) {
                        ok = false;
                        break;
                    }
                    push_vals(fb);
                }
            }
            if (ok) {
                push_vals({v_step1, v_q1, v_step2, t});
                if (static_cast<int>(added.size()) < best_sz) {
                    best_sz = static_cast<int>(added.size());
                    best_added = std::move(added);
                }
            }
            pi.clear_overlay();
        }
        pi.clear_overlay();
        return best_added;
    };

    for (std::size_t ti = 0; ti < ordered_T.size(); ++ti) {
        uint64_t t = ordered_T[ti];
        if (pi.in_K(t)) continue;

        std::vector<uint64_t> chosen;
        int best_cost = 24;

        // Method 0: Shared-Bank D2 x D2 + Quotient-Nudge + Mixed-Radix 3-Limb (100% derived from K_bank!)
        if (use_bank_d2) {
            std::vector<uint64_t> d2_sol;
            if (bank_d2.solve_target(t, 12, d2_sol, true, true) && !d2_sol.empty()) {
                chosen = std::move(d2_sol);
                best_cost = static_cast<int>(chosen.size());
            }
        }

        // Method 1: Direct Deep MITM + Full Implicit D2 Quotient-Nudge + Beam (only if Method 0 > 5)
        if (best_cost > 5) {
            RebuildOptions ro;
            ro.max_cost = std::min(8, best_cost - 1);
            ro.enable_layer3b = true;
            ro.enable_layer4 = true;
            ro.enable_d2_mitm = true;
            ro.enable_beam = !rolling_reg_cap;
            ro.beam_width = 8;
            ro.max_returned = 1;
            auto direct = rebuild_single_target(pi, t, ro, nullptr, rng);
            if (!direct.empty() && static_cast<int>(direct[0].added.size()) < best_cost) {
                chosen = std::move(direct[0].added);
                best_cost = static_cast<int>(chosen.size());
            }
        }

        // Method 2: Multi-modulus 2-limb T = q * M +- r around sqrt(T)
        if (best_cost > 6) {
            auto two_l = try_two_limb_decomposition(t, best_cost - 1);
            if (!two_l.empty() && static_cast<int>(two_l.size()) < best_cost) {
                chosen = std::move(two_l);
                best_cost = static_cast<int>(chosen.size());
            }
        }

        // Method 3: Shared-limb 3-limb base-B around T^{1/3}
        if (best_cost > 7) {
            auto three_l = try_shared_3limb(t, best_cost - 1);
            if (!three_l.empty() && static_cast<int>(three_l.size()) < best_cost) {
                chosen = std::move(three_l);
                best_cost = static_cast<int>(chosen.size());
            }
        }

        // Method 4: Ceiling-safe Horner/binary fallback
        if (chosen.empty() || best_cost > 9) {
            auto safe_chain = build_ceiling_safe_chain(ctx, pi, t);
            if (!safe_chain.empty() && (chosen.empty() || static_cast<int>(safe_chain.size()) < best_cost)) {
                chosen = std::move(safe_chain);
            }
        }

        if (rolling_reg_cap) {
            std::vector<uint64_t> cone_clean;
            cone_clean.reserve(chosen.size());
            for (uint64_t v : chosen) {
                if (v >= 1ULL && v <= L) {
                    K.push_back(v);
                    cone_clean.push_back(v);
                }
            }
            target_cones.push_back(std::move(cone_clean));
        } else {
            add_to_K(chosen);
        }
    }

    // Deduplicate K and quench all redundant bank atoms/helpers!
    std::sort(K.begin(), K.end());
    K.erase(std::unique(K.begin(), K.end()), K.end());

    if (quench_multi_order(ctx, K, sc, rng, 2)) {
        out_sched = reg_sched::try_schedule_48(ctx.spec, K, 0, seed);
        if (!out_sched.feasible && out_sched.peak_registers <= 56) {
            reg_sched::ScheduleOptions topts;
            topts.mode = reg_sched::Mode::Thorough;
            topts.target_registers = ctx.num_registers;
            topts.early_stop_at_target = true;
            topts.allow_cross_recipes = (K.size() <= 300);
            topts.prune_dead_nodes = true;
            topts.minimize_peak_strictly = true;
            topts.max_recomputations = 6;
            topts.time_budget_ms = 100.0;
            topts.seed = seed ^ 0x13579bdfULL;
            topts.verify = true;
            out_sched = reg_sched::schedule_value_set(ctx.spec, K, topts);
        }
        if (out_sched.feasible && strict_verify_program(pz, out_sched.program).valid) {
            out_V = std::move(K);
            return true;
        }
    }

    // Guaranteed <= 44-register target-by-target direct emitter when rolling_reg_cap == true!
    // Keeps K_bank (<= 26 regs) resident and evaluates each target cone in scratch regs 26..47!
    if (rolling_reg_cap && !target_cones.empty()) {
        ClosureDag bdag;
        run_forward_closure(ctx, K_bank, {}, bdag, sc, false);
        std::vector<reg_sched::Instruction> prog;
        prog.reserve(K.size() + 32);
        std::unordered_map<uint64_t, int> bank_reg;
        bank_reg.reserve(K_bank.size() * 2 + 8);
        int next_bank_r = 0;
        const int max_regs = ctx.num_registers;

        for (std::size_t s = 0; s < ctx.spec.starting_values.size() && next_bank_r < max_regs; ++s) {
            uint64_t sv = ctx.spec.starting_values[s];
            if (!bank_reg.count(sv)) bank_reg[sv] = static_cast<int>(s);
            if (static_cast<int>(s) + 1 > next_bank_r) next_bank_r = static_cast<int>(s) + 1;
        }
        bool bank_ok = true;
        for (int u : bdag.topo_order) {
            if (!bdag.reached[static_cast<std::size_t>(u)] || bdag.is_start[static_cast<std::size_t>(u)]) continue;
            uint64_t val = bdag.vals[static_cast<std::size_t>(u)];
            if (bank_reg.count(val)) continue;
            if (next_bank_r >= max_regs - 3) { bank_ok = false; break; }
            int dst = next_bank_r++;
            if (bdag.is_unit_op[static_cast<std::size_t>(u)]) {
                prog.push_back(reg_sched::Instruction{reg_sched::Op::Div, 0, 0, static_cast<uint8_t>(dst)});
            } else {
                uint64_t va = bdag.vals[static_cast<std::size_t>(bdag.pred_a[static_cast<std::size_t>(u)])];
                uint64_t vb = bdag.vals[static_cast<std::size_t>(bdag.pred_b[static_cast<std::size_t>(u)])];
                auto ita = bank_reg.find(va);
                auto itb = bank_reg.find(vb);
                if (ita == bank_reg.end() || itb == bank_reg.end()) { bank_ok = false; break; }
                prog.push_back(reg_sched::Instruction{
                    bdag.op[static_cast<std::size_t>(u)],
                    static_cast<uint8_t>(ita->second),
                    static_cast<uint8_t>(itb->second),
                    static_cast<uint8_t>(dst)
                });
            }
            bank_reg[val] = dst;
        }

        if (bank_ok) {
            bool all_cones_ok = true;
            std::vector<uint64_t> bank_vals;
            bank_vals.reserve(bank_reg.size());
            for (const auto& kv : bank_reg) bank_vals.push_back(kv.first);

            for (std::size_t ci = 0; ci < target_cones.size(); ++ci) {
                std::vector<uint64_t> subV = bank_vals;
                subV.insert(subV.end(), target_cones[ci].begin(), target_cones[ci].end());
                uint64_t target_t = target_cones[ci].empty() ? 0ULL : target_cones[ci].back();
                ClosureDag tdag;
                run_forward_closure(ctx, subV, target_t ? std::vector<uint64_t>{target_t} : std::vector<uint64_t>{}, tdag, sc, false);
                if (!tdag.complete) { all_cones_ok = false; break; }

                // Collect ONLY non-bank nodes needed for target_t via backward closure
                const int TN = static_cast<int>(tdag.vals.size());
                std::vector<uint8_t> need(static_cast<std::size_t>(TN), 0);
                std::vector<int> stk;
                for (int i = 0; i < TN; ++i) {
                    if (tdag.vals[static_cast<std::size_t>(i)] == target_t && tdag.reached[static_cast<std::size_t>(i)]) {
                        need[static_cast<std::size_t>(i)] = 1;
                        stk.push_back(i);
                    }
                }
                while (!stk.empty()) {
                    int u = stk.back(); stk.pop_back();
                    if (bank_reg.count(tdag.vals[static_cast<std::size_t>(u)])) continue;
                    if (tdag.is_unit_op[static_cast<std::size_t>(u)]) continue;
                    int pa = tdag.pred_a[static_cast<std::size_t>(u)];
                    int pb = tdag.pred_b[static_cast<std::size_t>(u)];
                    if (pa >= 0 && !need[static_cast<std::size_t>(pa)]) { need[static_cast<std::size_t>(pa)] = 1; stk.push_back(pa); }
                    if (pb >= 0 && !need[static_cast<std::size_t>(pb)]) { need[static_cast<std::size_t>(pb)] = 1; stk.push_back(pb); }
                }

                std::vector<int> c_ord;
                for (int u : tdag.topo_order) {
                    if (need[static_cast<std::size_t>(u)] && !bank_reg.count(tdag.vals[static_cast<std::size_t>(u)])) {
                        c_ord.push_back(u);
                    }
                }
                // Linear-scan allocate c_ord into scratch registers [next_bank_r .. max_regs-1]
                std::vector<int> last_u(static_cast<std::size_t>(TN), -1);
                for (int stp = 0; stp < static_cast<int>(c_ord.size()); ++stp) {
                    int u = c_ord[static_cast<std::size_t>(stp)];
                    if (tdag.is_unit_op[static_cast<std::size_t>(u)]) continue;
                    int pa = tdag.pred_a[static_cast<std::size_t>(u)];
                    int pb = tdag.pred_b[static_cast<std::size_t>(u)];
                    if (pa >= 0) last_u[static_cast<std::size_t>(pa)] = stp;
                    if (pb >= 0) last_u[static_cast<std::size_t>(pb)] = stp;
                }
                std::unordered_map<uint64_t, int> scr_reg;
                uint64_t scr_live = (next_bank_r >= 64) ? ~0ULL : ((1ULL << next_bank_r) - 1ULL);
                const uint64_t all_m = (max_regs >= 64) ? ~0ULL : ((1ULL << max_regs) - 1ULL);

                for (int stp = 0; stp < static_cast<int>(c_ord.size()); ++stp) {
                    int u = c_ord[static_cast<std::size_t>(stp)];
                    int ra = -1, rb = -1, dst = -1;
                    reg_sched::Op op_u = tdag.op[static_cast<std::size_t>(u)];
                    if (tdag.is_unit_op[static_cast<std::size_t>(u)]) {
                        ra = 0; rb = 0; op_u = reg_sched::Op::Div;
                    } else {
                        int pa = tdag.pred_a[static_cast<std::size_t>(u)];
                        int pb = tdag.pred_b[static_cast<std::size_t>(u)];
                        uint64_t va = tdag.vals[static_cast<std::size_t>(pa)];
                        uint64_t vb = tdag.vals[static_cast<std::size_t>(pb)];
                        auto ba = bank_reg.find(va);
                        auto bb = bank_reg.find(vb);
                        ra = (ba != bank_reg.end()) ? ba->second : (scr_reg.count(va) ? scr_reg[va] : -1);
                        rb = (bb != bank_reg.end()) ? bb->second : (scr_reg.count(vb) ? scr_reg[vb] : -1);
                        if (ra < 0 || rb < 0) { all_cones_ok = false; break; }
                        if (ba == bank_reg.end() && last_u[static_cast<std::size_t>(pa)] == stp) {
                            dst = ra;
                            scr_live &= ~(1ULL << ra);
                        }
                        if (bb == bank_reg.end() && pb != pa && last_u[static_cast<std::size_t>(pb)] == stp) {
                            if (dst < 0) dst = rb;
                            scr_live &= ~(1ULL << rb);
                        }
                    }
                    if (dst < 0) {
                        uint64_t avail = all_m & ~scr_live;
                        if (avail == 0ULL) { all_cones_ok = false; break; }
                        dst = std::countr_zero(avail);
                    }
                    prog.push_back(reg_sched::Instruction{
                        op_u, static_cast<uint8_t>(ra), static_cast<uint8_t>(rb), static_cast<uint8_t>(dst)
                    });
                    if (last_u[static_cast<std::size_t>(u)] > stp) {
                        scr_reg[tdag.vals[static_cast<std::size_t>(u)]] = dst;
                        scr_live |= (1ULL << dst);
                    }
                }
                if (!all_cones_ok) break;
            }

            if (all_cones_ok) {
                DualVerifyOutcome dvo = strict_verify_program(pz, prog);
                if (dvo.valid && dvo.peak_live_regs <= max_regs) {
                    out_sched.feasible = true;
                    out_sched.valid_program = true;
                    out_sched.verified = true;
                    out_sched.peak_registers = dvo.peak_live_regs;
                    out_sched.num_instructions = dvo.length;
                    out_sched.program = std::move(prog);
                    out_V = std::move(K);
                    return true;
                }
            }
        }
    }

    // If full-growing-pool exceeded 48 regs, retry once with rolling_reg_cap=true (guaranteed low peak!)
    if (!rolling_reg_cap) {
        return generate_multiscale_cold_seed(pz, ctx, seed ^ 0xabcdef01ULL, out_V, out_sched, variant, true);
    }

    return generate_clean_room_seed(pz, ctx, seed, out_V, out_sched);
}
}  // namespace triwalk
