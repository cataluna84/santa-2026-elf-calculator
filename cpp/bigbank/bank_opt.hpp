#pragma once

// Multi-Scale Bank Generator, Per-Puzzle Bank Coordinate Descent / SA,
// Target Chaining, 2-Phase Rolling Bank Polish, and Verified Program Emitter.

#include "bigbank_index.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <random>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace bigbank {

struct SolveConfig {
    double seconds_budget = 5.0;
    uint64_t seed = 42;
    bool enable_chaining = true;
    bool enable_two_phase = true;
    bool verbose = false;
};

struct SolveStats {
    int best_ops = kInfCost;
    int bank_K = 0;
    int active_bank_ops = 0;
    std::size_t best_u2_size = 0;
    int bank_evals = 0;
    int two_phase_gain = 0;
    double elapsed_sec = 0.0;
};

enum class BankProfile {
    PureGapQuarter = 0,  // ~85% at G/4 so ZERO L-overflows & max D2 density at G/2 (chained Delta!)
    PureQuarter = 1,     // ~85% at M/4 so ZERO L-overflows & max D2 density at M/2 (direct T!)
    SubThird = 2,        // 1..M/3 spread so 100% of b_i*b_j*b_k <= L (max total |U2| ~500k!)
    QuarterHalf = 3,     // M/4 + M/2 mix (strong for D3*B and S1+-B)
    WideGeometric = 4    // Geometric spread 1..3M/4 (strong on mixed/shared/multiplicative)
};

// Analyze puzzle bit-widths and target gap statistics.
struct PuzzleProfile {
    int n_starts = 0;
    int n_targets = 0;
    int max_t_bits = 1;
    int min_t_bits = 60;
    int med_gap_bits = 1;
    int limit_bits = 1;
    bool narrow_band = false;  // true if max_t_bits - min_t_bits <= 6 (e.g. independent)
    std::vector<uint64_t> sorted_targets;  // unique, sorted ascending
};

inline PuzzleProfile analyze_puzzle(const santa2026::Puzzle& pz) {
    PuzzleProfile pp;
    pp.n_starts = static_cast<int>(pz.starting_values.size());
    pp.limit_bits = static_cast<int>(std::bit_width(static_cast<uint64_t>(pz.value_limit)));
    pp.sorted_targets.reserve(pz.targets.size());
    for (int64_t t : pz.targets) {
        pp.sorted_targets.push_back(static_cast<uint64_t>(t));
    }
    std::sort(pp.sorted_targets.begin(), pp.sorted_targets.end());
    pp.sorted_targets.erase(
        std::unique(pp.sorted_targets.begin(), pp.sorted_targets.end()),
        pp.sorted_targets.end());
    pp.n_targets = static_cast<int>(pp.sorted_targets.size());
    for (uint64_t t : pp.sorted_targets) {
        int bw = static_cast<int>(std::bit_width(t));
        if (bw > pp.max_t_bits) pp.max_t_bits = bw;
        if (bw < pp.min_t_bits) pp.min_t_bits = bw;
    }
    pp.narrow_band = (pp.max_t_bits - pp.min_t_bits <= 6);
    if (pp.n_targets >= 2) {
        std::vector<int> gb;
        gb.reserve(pp.n_targets - 1);
        for (int i = 1; i < pp.n_targets; ++i) {
            uint64_t d = pp.sorted_targets[i] - pp.sorted_targets[i - 1];
            gb.push_back(static_cast<int>(std::bit_width(d)));
        }
        std::sort(gb.begin(), gb.end());
        pp.med_gap_bits = gb[gb.size() / 2];
    } else {
        pp.med_gap_bits = pp.max_t_bits;
    }
    return pp;
}

// Compute desired target bit-width band for bank slot `slot` (out of `K`).
inline std::pair<int, int> desired_bit_band(
    BankProfile prof,
    const PuzzleProfile& pp,
    int slot,
    int n_starts,
    int K) noexcept {
    const int rem = std::max(1, K - n_starts);
    const double frac = static_cast<double>(slot - n_starts) / static_cast<double>(rem);
    const int M = pp.max_t_bits;
    const int G = std::max(8, pp.med_gap_bits);
    const int cap = std::max(4, pp.limit_bits - 1);

    auto clamp_band = [&](int lo, int hi) -> std::pair<int, int> {
        lo = std::clamp(lo, 1, cap);
        hi = std::clamp(hi, lo, cap);
        return {lo, hi};
    };

    const int third_cap = std::max(4, (pp.limit_bits - 1) / 3);
    if (prof == BankProfile::PureGapQuarter) {
        // Keep ~10% small (1..6b), ~90% tightly around G/4 so D2 peaks massively at G/2!
        const int gq = std::clamp(G / 4, 4, third_cap);
        if (frac < 0.10) return clamp_band(1, std::max(5, gq - 4));
        return clamp_band(gq - 2, gq + 1);
    }
    if (prof == BankProfile::PureQuarter) {
        // Keep ~10% small (1..6b), ~90% tightly around M/4 so D2 peaks massively at M/2!
        const int mq = std::clamp(M / 4, 4, third_cap);
        if (frac < 0.10) return clamp_band(1, std::max(5, mq - 4));
        return clamp_band(mq - 2, mq + 1);
    }
    if (prof == BankProfile::SubThird) {
        // Spread across 1..M/3 so almost ALL triple products fit in L (|U2| ~ 450k..550k!)
        if (frac < 0.12) return clamp_band(1, std::max(6, third_cap / 2));
        if (frac < 0.55) return clamp_band(std::max(4, M / 4 - 2), std::min(third_cap, M / 4 + 2));
        return clamp_band(std::max(4, third_cap - 3), third_cap);
    }
    if (prof == BankProfile::QuarterHalf) {
        if (frac < 0.10) return clamp_band(1, std::max(6, M / 6));
        if (frac < 0.72) return clamp_band(M / 4 - 2, M / 4 + 1);
        return clamp_band(M / 2 - 2, M / 2 + 1);
    }
    // WideGeometric
    int hi_target = std::min(cap, std::max(M / 2 + 4, (M * 3) / 4));
    int center = 1 + static_cast<int>(frac * static_cast<double>(hi_target - 1));
    return clamp_band(center - 2, center + 2);
}

struct CandOp {
    uint64_t val;
    char op;
    int i;
    int j;
};

// Enumerate valid candidate 1-op values from bank[0..limit_r-1] not in `used`.
inline std::vector<CandOp> collect_bank_candidates(
    const Bank& bank,
    int limit_r,
    const std::unordered_set<uint64_t>& used,
    int lo_bw,
    int hi_bw,
    std::mt19937_64& rng,
    bool prefer_shallow = true) {
    std::vector<CandOp> cands;
    const __uint128_t L128 = static_cast<__uint128_t>(bank.limit);

    // Prefer operands from earlier backbone registers to keep leaves shallow (out_degree == 0)
    const int shallow_cap = prefer_shallow ? std::min(limit_r, std::max(bank.n_starts + 14, limit_r / 2))
                                           : limit_r;

    auto try_add = [&](uint64_t v, char op, int i, int j) {
        if (v < 1 || v > bank.limit) return;
        if (used.count(v)) return;
        const int bw = static_cast<int>(std::bit_width(v));
        if (bw >= lo_bw && bw <= hi_bw) {
            cands.push_back(CandOp{v, op, i, j});
        }
    };

    for (int pass = 0; pass < 2; ++pass) {
        const int rmax = (pass == 0) ? shallow_cap : limit_r;
        for (int i = 0; i < rmax; ++i) {
            const uint64_t a = bank.vals[i];
            if (static_cast<__uint128_t>(a) + a <= L128) try_add(a + a, '+', i, i);
            if (static_cast<__uint128_t>(a) * a <= L128) try_add(a * a, '*', i, i);
            try_add(1ULL, '/', i, i);
            for (int j = i + 1; j < rmax; ++j) {
                const uint64_t b = bank.vals[j];
                if (static_cast<__uint128_t>(a) + b <= L128) try_add(a + b, '+', i, j);
                if (a > b) {
                    try_add(a - b, '-', i, j);
                    if (b > 1 && (a % b) == 0) try_add(a / b, '/', i, j);
                } else if (b > a) {
                    try_add(b - a, '-', j, i);
                    if (a > 1 && (b % a) == 0) try_add(b / a, '/', j, i);
                }
                if (static_cast<__uint128_t>(a) * b <= L128) try_add(a * b, '*', i, j);
            }
        }
        if (cands.size() >= 12) break;
    }

    if (cands.size() > 64) {
        std::shuffle(cands.begin(), cands.end(), rng);
        cands.resize(64);
    }
    return cands;
}

// Generate a valid multi-scale bank of size K from puzzle.starting_values.
inline Bank generate_bank(
    const santa2026::Puzzle& pz,
    const PuzzleProfile& pp,
    int K,
    BankProfile prof,
    std::mt19937_64& rng) {
    Bank bank;
    bank.n_starts = static_cast<int>(pz.starting_values.size());
    bank.limit = static_cast<uint64_t>(pz.value_limit);
    const int max_k = std::min(46, pz.registers - 2);
    K = std::clamp(K, bank.n_starts, max_k);
    bank.K = K;

    std::unordered_set<uint64_t> used;
    used.reserve(128);
    std::unordered_set<uint64_t> s1_seen;
    s1_seen.reserve(4096);
    const __uint128_t L128 = static_cast<__uint128_t>(bank.limit);

    auto record_s1_for = [&](int idx_new) {
        const uint64_t v = bank.vals[idx_new];
        if (static_cast<__uint128_t>(v) + v <= L128) s1_seen.insert(v + v);
        if (static_cast<__uint128_t>(v) * v <= L128) s1_seen.insert(v * v);
        for (int e = 0; e < idx_new; ++e) {
            const uint64_t a = bank.vals[e];
            if (static_cast<__uint128_t>(a) + v <= L128) s1_seen.insert(a + v);
            if (a > v) s1_seen.insert(a - v);
            else if (v > a) s1_seen.insert(v - a);
            if (static_cast<__uint128_t>(a) * v <= L128) s1_seen.insert(a * v);
        }
    };

    for (int i = 0; i < bank.n_starts; ++i) {
        bank.vals[i] = static_cast<uint64_t>(pz.starting_values[i]);
        used.insert(bank.vals[i]);
        record_s1_for(i);
    }

    int cur = bank.n_starts;

    // Ensure 1 is in the bank early (1 op: reg[0]/reg[0]) if not already present and we have room.
    // Having 1 in B guarantees 1-reg fallback AND unlocks +-1 shifts across all of S1/D2!
    if (cur < K && !used.count(1ULL)) {
        bank.vals[cur] = 1ULL;
        bank.ops[cur] = santa2026::Instruction{'/', 0, 0, cur};
        used.insert(1ULL);
        record_s1_for(cur);
        ++cur;
    }

    // Also include 2 = 1 + 1 if K >= n_starts + 8 and 2 not present
    if (cur < K && K >= bank.n_starts + 8 && !used.count(2ULL)) {
        int one_idx = -1;
        for (int i = 0; i < cur; ++i) {
            if (bank.vals[i] == 1ULL) {
                one_idx = i;
                break;
            }
        }
        if (one_idx >= 0 && 2ULL <= bank.limit) {
            bank.vals[cur] = 2ULL;
            bank.ops[cur] = santa2026::Instruction{'+', one_idx, one_idx, cur};
            used.insert(2ULL);
            record_s1_for(cur);
            ++cur;
        }
    }

    // Bootstrap ladder to make sure we can reach M/4 and M/2 scales even from nS=1 or small starts
    const int target_top_bw = std::min(pp.limit_bits - 1, std::max(pp.max_t_bits / 2, 10));
    while (cur < K) {
        int cur_max_bw = 1;
        for (int i = 0; i < cur; ++i) {
            cur_max_bw = std::max(cur_max_bw, static_cast<int>(std::bit_width(bank.vals[i])));
        }
        auto [lo_bw, hi_bw] = desired_bit_band(prof, pp, cur, bank.n_starts, K);
        // If we haven't reached lo_bw yet, take a stepping stone upward toward lo_bw
        int eff_lo = lo_bw;
        int eff_hi = hi_bw;
        if (cur_max_bw * 2 < lo_bw) {
            eff_lo = std::min(target_top_bw, cur_max_bw + 1);
            eff_hi = std::min(pp.limit_bits - 1, cur_max_bw * 2);
        }

        // First try exact band
        auto cands = collect_bank_candidates(bank, cur, used, eff_lo, eff_hi, rng, true);
        if (cands.empty()) {
            // Widen band
            cands = collect_bank_candidates(bank, cur, used, std::max(1, eff_lo - 4),
                                            std::min(pp.limit_bits, eff_hi + 4), rng, false);
        }
        if (cands.empty()) {
            // Any valid distinct value
            cands = collect_bank_candidates(bank, cur, used, 1, pp.limit_bits, rng, false);
        }
        if (cands.empty()) {
            bank.K = cur;
            break;
        }

        // Score candidates: maximize NEW distinct S1 values + target scale diversity!
        const double mid = 0.5 * static_cast<double>(eff_lo + eff_hi);
        int best_idx = 0;
        double best_score = -1e18;
        std::uniform_real_distribution<double> noise(0.0, 1.2);
        const int n_eval = std::min(static_cast<int>(cands.size()), 36);
        for (int ci = 0; ci < n_eval; ++ci) {
            const auto& cd = cands[ci];
            const uint64_t v = cd.val;
            const int bw = static_cast<int>(std::bit_width(v));
            double sc = -0.8 * std::abs(static_cast<double>(bw) - mid);
            if (cd.op == '*') sc += 1.5;
            else if (cd.op == '/') sc += 0.8;
            if (v & 1ULL) sc += 0.5;

            // Count how many genuinely NEW S1 values v adds (collision avoidance!)
            int new_s1 = 0;
            int total_s1 = 0;
            for (int e = 0; e < cur; ++e) {
                const uint64_t a = bank.vals[e];
                if (static_cast<__uint128_t>(a) + v <= L128) {
                    ++total_s1;
                    if (!s1_seen.count(a + v)) ++new_s1;
                }
                const uint64_t diff = (a > v) ? (a - v) : (v - a);
                if (diff >= 1) {
                    ++total_s1;
                    if (!s1_seen.count(diff)) ++new_s1;
                }
                if (static_cast<__uint128_t>(a) * v <= L128) {
                    ++total_s1;
                    if (!s1_seen.count(a * v)) ++new_s1;
                }
            }
            if (total_s1 > 0) {
                sc += 6.0 * (static_cast<double>(new_s1) / static_cast<double>(3 * cur));
            }
            // Penalize values very close (within 2%) to existing bank values
            for (int e = 0; e < cur; ++e) {
                uint64_t diff = (v > bank.vals[e]) ? (v - bank.vals[e]) : (bank.vals[e] - v);
                if (diff * 48 < std::max(v, bank.vals[e])) {
                    sc -= 2.0;
                    break;
                }
            }
            sc += noise(rng);
            if (sc > best_score) {
                best_score = sc;
                best_idx = ci;
            }
        }

        const auto& pick = cands[best_idx];
        bank.vals[cur] = pick.val;
        bank.ops[cur] = santa2026::Instruction{pick.op, pick.i, pick.j, cur};
        used.insert(pick.val);
        record_s1_for(cur);
        ++cur;
    }

    return bank;
}

// Compute out-degree of each bank register inside the bank DAG itself.
inline std::array<int, 48> bank_internal_children(const Bank& bank) noexcept {
    std::array<int, 48> ch{};
    for (int r = bank.n_starts; r < bank.K; ++r) {
        ++ch[bank.ops[r].i];
        ++ch[bank.ops[r].j];
    }
    return ch;
}

struct TargetSolution {
    std::vector<santa2026::Instruction> ops;
    int result_reg = -1;
    int cost = kInfCost;
    bool chained = false;
};

struct EvalResult {
    int total_ops = kInfCost;
    int active_bank_ops = 0;
    int sum_target_ops = kInfCost;
    int max_target_cost = 0;
    int n_le7 = 0;
    std::array<int, 48> bank_ref_count{};
    std::vector<TargetSolution> target_sols;
    std::vector<int> active_bank_regs;  // indices in [0..K-1] that are actually used
};

// Solve a single target T, optionally chaining off `prev_val` in `prev_reg`
// using anchor register `r_cur` and 2 scratch regs `r0, r1` (or pure 2-scratch if !can_chain).
inline TargetSolution solve_one_target(
    BigBankIndex& idx,
    uint64_t T,
    bool has_prev,
    uint64_t prev_val,
    int prev_reg,
    int r_cur,
    int r0,
    int r1,
    int num_regs,
    bool fast_mode) {
    const int K = idx.bank.K;
    const bool has_3_scratch = (K <= num_regs - 3) && (r_cur >= 0);
    const bool can_chain = has_prev && has_3_scratch && (prev_reg >= 0);
    const int max_direct_scratch = has_3_scratch ? 3 : 2;
    const int d_r0 = has_3_scratch ? r_cur : r0;
    const int d_r1 = has_3_scratch ? r0 : r1;
    const int d_r2 = has_3_scratch ? r1 : -1;

    TargetSolution best;
    best.cost = kInfCost;

    const uint64_t delta = (can_chain && T > prev_val) ? (T - prev_val) : 0;
    const bool chain_first =
        can_chain && delta > 0 &&
        (static_cast<int>(std::bit_width(delta)) + 2 <= static_cast<int>(std::bit_width(T)));

    auto run_chain = [&](int budget) {
        if (!can_chain || delta == 0 || budget <= 0) return;
        // 1. Additive chain: T = prev + Delta
        ExprPlan dp = idx.match_target(delta, r0, r1, -1, 2, budget - 1, fast_mode, 0);
        if (dp.valid && dp.cost + 1 < best.cost) {
            best.ops = std::move(dp.ops);
            best.ops.push_back(santa2026::Instruction{'+', prev_reg, dp.result_reg, r_cur});
            best.result_reg = r_cur;
            best.cost = static_cast<int>(best.ops.size());
            best.chained = true;
        }
        // 1b. Near-doubling chain: T = (prev + prev) - r_minus when 2*prev <= L and r_minus < delta
        if (T > prev_val && best.cost > 2 &&
            static_cast<__uint128_t>(prev_val) * 2 <= static_cast<__uint128_t>(idx.bank.limit)) {
            const uint64_t two_prev = prev_val * 2;
            if (two_prev > T) {
                const uint64_t r_minus = two_prev - T;
                if (r_minus < delta) {
                    ExprPlan rp = idx.match_target(r_minus, r0, r1, -1, 2,
                                                   std::min(budget - 2, best.cost - 3), fast_mode,
                                                   0);
                    if (rp.valid && rp.cost + 2 < best.cost) {
                        best.ops = std::move(rp.ops);
                        int r_rem = rp.result_reg;
                        // Avoid clobbering r_rem: put 2*prev into the other scratch or r_cur
                        int tmp = (r_rem == r0) ? r1 : r0;
                        best.ops.push_back(santa2026::Instruction{'+', prev_reg, prev_reg, tmp});
                        best.ops.push_back(santa2026::Instruction{'-', tmp, r_rem, r_cur});
                        best.result_reg = r_cur;
                        best.cost = static_cast<int>(best.ops.size());
                        best.chained = true;
                    }
                }
            }
        }
        // 2. Multiplicative / Divmod chain when T >= 2 * prev_val
        if (prev_val >= 2 && T >= 2 * prev_val && best.cost > 2) {
            const uint64_t q = T / prev_val;
            const uint64_t rem = T % prev_val;
            const __uint128_t L128 = static_cast<__uint128_t>(idx.bank.limit);
            if (rem == 0) {
                ExprPlan qp = idx.match_target(q, r0, r1, -1, 2, std::min(best.cost - 2, 8),
                                               fast_mode, 0);
                if (qp.valid && qp.cost + 1 < best.cost) {
                    best.ops = std::move(qp.ops);
                    best.ops.push_back(
                        santa2026::Instruction{'*', prev_reg, qp.result_reg, r_cur});
                    best.result_reg = r_cur;
                    best.cost = static_cast<int>(best.ops.size());
                    best.chained = true;
                }
            } else {
                // T = prev * q + rem (when q in U2 and rem solvable in 2 scratch)
                uint32_t q_rec = 0;
                if (idx.find_u2(q, q_rec)) {
                    const int cq = recipe_cost(q_rec);
                    if (cq + 2 < best.cost) {
                        ExprPlan rp = idx.match_target(rem, r0, r1, -1, 2,
                                                       best.cost - cq - 3, fast_mode, 0);
                        if (rp.valid && cq + 1 + rp.cost + 1 < best.cost) {
                            best.ops.clear();
                            int rq = idx.emit_u2_into(q_rec, r0, best.ops);
                            best.ops.push_back(santa2026::Instruction{'*', prev_reg, rq, r_cur});
                            best.ops.insert(best.ops.end(), rp.ops.begin(), rp.ops.end());
                            best.ops.push_back(
                                santa2026::Instruction{'+', r_cur, rp.result_reg, r_cur});
                            best.result_reg = r_cur;
                            best.cost = static_cast<int>(best.ops.size());
                            best.chained = true;
                        }
                    }
                }
                // T = prev * (q+1) - r_minus (STRICT ceiling guard!)
                if (static_cast<__uint128_t>(q + 1) * prev_val <= L128) {
                    uint32_t q1_rec = 0;
                    if (idx.find_u2(q + 1, q1_rec)) {
                        const int cq = recipe_cost(q1_rec);
                        const uint64_t r_minus = prev_val - rem;
                        if (cq + 2 < best.cost) {
                            ExprPlan rp = idx.match_target(r_minus, r0, r1, -1, 2,
                                                           best.cost - cq - 3, fast_mode, 0);
                            if (rp.valid && cq + 1 + rp.cost + 1 < best.cost) {
                                best.ops.clear();
                                int rq = idx.emit_u2_into(q1_rec, r0, best.ops);
                                best.ops.push_back(
                                    santa2026::Instruction{'*', prev_reg, rq, r_cur});
                                best.ops.insert(best.ops.end(), rp.ops.begin(), rp.ops.end());
                                best.ops.push_back(
                                    santa2026::Instruction{'-', r_cur, rp.result_reg, r_cur});
                                best.result_reg = r_cur;
                                best.cost = static_cast<int>(best.ops.size());
                                best.chained = true;
                            }
                        }
                    }
                }
            }
        }
    };

    auto run_direct = [&](int budget) {
        if (budget < 0) return;
        ExprPlan dp = idx.match_target(T, d_r0, d_r1, d_r2, max_direct_scratch, budget,
                                       fast_mode, 0);
        if (dp.valid && dp.cost < best.cost) {
            best.ops = std::move(dp.ops);
            best.result_reg = dp.result_reg;
            best.cost = dp.cost;
            best.chained = false;
        }
    };

    const int init_budget = (fast_mode && static_cast<int>(std::bit_width(T)) < 50) ? 8 : 9;
    if (chain_first) {
        run_chain(init_budget);
        int dir_budget = (best.cost <= init_budget) ? (best.cost - 1) : init_budget;
        run_direct(dir_budget);
    } else {
        run_direct(init_budget);
        int ch_budget = (best.cost <= init_budget) ? (best.cost - 1) : init_budget;
        run_chain(ch_budget);
    }

    // In fast_mode, if neither hit <= 8 ops, estimate cost as 9 (or 10 if T > 55b)
    // without spending time on expensive fallback; in full_mode, guarantee a valid plan!
    if (best.cost == kInfCost) {
        if (fast_mode) {
            best.cost = (static_cast<int>(std::bit_width(T)) >= 55) ? 10 : 9;
            best.result_reg = can_chain ? r_cur : r0;
        } else {
            ExprPlan fb = idx.match_target(T, d_r0, d_r1, d_r2, max_direct_scratch, 12, false, 0);
            best.ops = std::move(fb.ops);
            best.result_reg = fb.result_reg;
            best.cost = fb.cost;
            best.chained = false;
        }
    }

    return best;
}

// Evaluate a bank on all sorted targets (with dead-bank-register pruning!).
inline EvalResult evaluate_bank(
    BigBankIndex& idx,
    const std::vector<uint64_t>& sorted_targets,
    int num_regs,
    bool enable_chaining,
    bool fast_mode) {
    EvalResult ev;
    const int K = idx.bank.K;
    const bool use_anchor = enable_chaining && (K <= num_regs - 3);
    const int r_cur = use_anchor ? K : -1;
    const int r0 = use_anchor ? (K + 1) : K;
    const int r1 = use_anchor ? (K + 2) : (K + 1);

    ev.target_sols.resize(sorted_targets.size());
    ev.sum_target_ops = 0;
    ev.max_target_cost = 0;
    ev.n_le7 = 0;

    bool has_prev = false;
    uint64_t prev_val = 0;
    int prev_reg = -1;
    int n_estimated = 0;

    for (std::size_t ti = 0; ti < sorted_targets.size(); ++ti) {
        const uint64_t T = sorted_targets[ti];
        TargetSolution sol = solve_one_target(
            idx, T, use_anchor && has_prev, prev_val, prev_reg, r_cur, r0, r1, num_regs,
            fast_mode);

        if (fast_mode && sol.ops.empty() && sol.cost > 0) {
            ++n_estimated;
        }
        ev.sum_target_ops += sol.cost;
        if (sol.cost > ev.max_target_cost) ev.max_target_cost = sol.cost;
        if (sol.cost <= 7) ++ev.n_le7;

        // Track direct bank references from target instructions
        for (const auto& inst : sol.ops) {
            if (inst.i < K) ++ev.bank_ref_count[inst.i];
            if (inst.j < K) ++ev.bank_ref_count[inst.j];
        }
        if (sol.ops.empty() && sol.result_reg >= 0 && sol.result_reg < K) {
            ++ev.bank_ref_count[sol.result_reg];
        }

        // In fast_mode, only propagate chain anchor if we actually have a valid result_reg
        if (use_anchor) {
            has_prev = true;
            prev_val = T;
            prev_reg = sol.result_reg;
        }
        ev.target_sols[ti] = std::move(sol);
    }

    // Dead-bank-register pruning (backward transitive closure over bank DAG)
    std::array<uint8_t, 48> alive{};
    for (int r = 0; r < idx.bank.n_starts; ++r) alive[r] = 1;
    for (int r = idx.bank.n_starts; r < K; ++r) {
        if (ev.bank_ref_count[r] > 0) alive[r] = 1;
    }
    // Also mark any bank register that itself equals a target (covered for 0 target ops!)
    for (int r = idx.bank.n_starts; r < K; ++r) {
        if (std::binary_search(sorted_targets.begin(), sorted_targets.end(), idx.bank.vals[r])) {
            alive[r] = 1;
        }
    }
    for (int r = K - 1; r >= idx.bank.n_starts; --r) {
        if (alive[r]) {
            alive[idx.bank.ops[r].i] = 1;
            alive[idx.bank.ops[r].j] = 1;
        }
    }

    ev.active_bank_ops = 0;
    for (int r = 0; r < K; ++r) {
        if (alive[r]) {
            ev.active_bank_regs.push_back(r);
            if (r >= idx.bank.n_starts) ++ev.active_bank_ops;
        }
    }
    // CRITICAL: In fast_mode, if any target used an estimated cost (no ops emitted),
    // do not falsely prune bank ops down to 0!
    if (fast_mode && n_estimated > 0) {
        ev.active_bank_ops = K - idx.bank.n_starts;
    }
    ev.total_ops = ev.active_bank_ops + ev.sum_target_ops;
    return ev;
}

// Emit a complete, compacted 48-register program from a full-mode EvalResult.
inline std::vector<santa2026::Instruction> emit_full_program(
    const Bank& bank,
    const EvalResult& ev,
    int num_regs) {
    const int K = bank.K;
    // Remap active bank registers to 0 .. new_K-1 (starts stay 0 .. n_starts-1)
    std::array<int, 48> remap{};
    remap.fill(-1);
    int new_K = 0;
    for (int r : ev.active_bank_regs) {
        remap[r] = new_K++;
    }
    // Remap scratch registers K .. num_regs-1 to new_K .. new_K + (num_regs - K) - 1
    for (int s = K; s < num_regs; ++s) {
        remap[s] = new_K + (s - K);
    }

    std::vector<santa2026::Instruction> prog;
    prog.reserve(ev.total_ops + 8);

    // 1. Bank instructions
    for (int r : ev.active_bank_regs) {
        if (r < bank.n_starts) continue;
        const auto& inst = bank.ops[r];
        prog.push_back(santa2026::Instruction{inst.op, remap[inst.i], remap[inst.j], remap[r]});
    }

    // 2. Target instructions
    for (const auto& tsol : ev.target_sols) {
        for (const auto& inst : tsol.ops) {
            prog.push_back(
                santa2026::Instruction{inst.op, remap[inst.i], remap[inst.j], remap[inst.d]});
        }
    }

    return prog;
}

// Strip any dead non-target instructions (post-pass cleanup).
inline std::vector<santa2026::Instruction> strip_dead_instructions(
    const santa2026::Puzzle& pz,
    std::vector<santa2026::Instruction> prog) {
    while (!prog.empty()) {
        // Replay to find which steps cover a new target
        std::vector<int64_t> ut = pz.targets;
        std::sort(ut.begin(), ut.end());
        ut.erase(std::unique(ut.begin(), ut.end()), ut.end());
        std::vector<uint8_t> covered(ut.size(), 0);
        std::array<int64_t, 64> regs{};
        auto mark = [&](int64_t v) -> bool {
            auto it = std::lower_bound(ut.begin(), ut.end(), v);
            if (it != ut.end() && *it == v) {
                std::size_t idx = static_cast<std::size_t>(it - ut.begin());
                if (!covered[idx]) {
                    covered[idx] = 1;
                    return true;
                }
            }
            return false;
        };
        for (std::size_t i = 0; i < pz.starting_values.size(); ++i) {
            regs[i] = pz.starting_values[i];
            mark(regs[i]);
        }
        std::vector<uint8_t> newly(prog.size(), 0);
        for (std::size_t t = 0; t < prog.size(); ++t) {
            const auto& in = prog[t];
            int64_t a = regs[in.i], b = regs[in.j], v = 0;
            if (in.op == '+') v = a + b;
            else if (in.op == '-') v = a - b;
            else if (in.op == '*') v = a * b;
            else v = a / b;
            regs[in.d] = v;
            if (mark(v)) newly[t] = 1;
        }
        // Backward liveness
        uint64_t live = 0;
        std::vector<uint8_t> keep(prog.size(), 1);
        int dropped = 0;
        for (int t = static_cast<int>(prog.size()) - 1; t >= 0; --t) {
            const auto& in = prog[t];
            uint64_t bd = uint64_t{1} << in.d;
            if ((live & bd) == 0 && !newly[t]) {
                keep[t] = 0;
                ++dropped;
            } else {
                live = (live & ~bd) | (uint64_t{1} << in.i) | (uint64_t{1} << in.j);
            }
        }
        if (dropped == 0) break;
        std::vector<santa2026::Instruction> next;
        next.reserve(prog.size() - dropped);
        for (std::size_t t = 0; t < prog.size(); ++t) {
            if (keep[t]) next.push_back(prog[t]);
        }
        prog = std::move(next);
    }
    return prog;
}

// Multi-Stage Rolling 1-Op Bank Pivots (Exact Monotone Split Theorem!):
// Given a chain B_0 -> B_1 -> ... -> B_m connected by 1-op bank overwrites,
// every target t is emitted at whichever stage s in {0..m} minimizes cost(t, B_s),
// using ONLY scratch registers K..num_regs-1 so Bank B_s is never clobbered.
// Total cost = (K - n_starts) + m + sum_t min_{0<=s<=m} cost(t, B_s).
inline bool try_two_phase_polish(
    const santa2026::Puzzle& pz,
    const PuzzleProfile& pp,
    const Bank& bank0,
    const EvalResult& /*ev0*/,
    BigBankIndex& idx,
    double extra_seconds,
    std::mt19937_64& rng,
    std::vector<santa2026::Instruction>& best_prog) {
    const int nT = static_cast<int>(pp.sorted_targets.size());
    const int K = bank0.K;
    if (nT < 8 || K < bank0.n_starts + 6 || K > pz.registers - 2 || extra_seconds <= 0.05) {
        return false;
    }

    const auto t_start = std::chrono::steady_clock::now();
    auto elapsed = [&]() -> double {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
    };

    const int max_scratch = std::min(3, pz.registers - K);
    const int r0 = K;
    const int r1 = K + 1;
    const int r2 = (max_scratch >= 3) ? (K + 2) : -1;

    // Stage 0: seed direct solutions on bank0 fast (reuse ev0 non-chained plans or quick match!)
    idx.build(bank0);
    std::vector<ExprPlan> best_sol(nT);
    std::vector<int> best_stage(nT, 0);
    int cur_sum_cost = 0;
    for (int ti = 0; ti < nT; ++ti) {
        // First try fast_mode (<= 9 ops, ~2ms/target); only fall back to full_mode for hard misses!
        best_sol[ti] =
            idx.match_target(pp.sorted_targets[ti], r0, r1, r2, max_scratch, 9, true, 0);
        if (!best_sol[ti].valid) {
            best_sol[ti] =
                idx.match_target(pp.sorted_targets[ti], r0, r1, r2, max_scratch, 12, false, 0);
        }
        if (!best_sol[ti].valid) return false;
        cur_sum_cost += best_sol[ti].cost;
    }

    const int base_total = static_cast<int>(best_prog.size());
    std::vector<Bank> stages = {bank0};
    std::vector<santa2026::Instruction> pivot_ops;  // pivot_ops[s-1] transforms stages[s-1] -> stages[s]

    const int third_cap = std::max(4, (pp.limit_bits - 1) / 3);
    const int band_lo = std::max(4, std::min(pp.max_t_bits / 4 - 2, third_cap - 4));
    const int band_hi = std::min(third_cap, std::max(band_lo + 2, pp.max_t_bits / 4 + 2));
    std::uniform_int_distribution<int> reg_dist(0, K - 1);

    const int kMaxStages = 48;
    int consecutive_empty = 0;
    while (static_cast<int>(stages.size()) < kMaxStages && elapsed() < extra_seconds * 0.90) {
        const Bank& cur_bank = stages.back();
        std::unordered_set<uint64_t> cur_vals;
        cur_vals.reserve(64);
        for (int r = 0; r < K; ++r) cur_vals.insert(cur_bank.vals[r]);

        // Test a batch of candidate 1-op pivots and commit the best one with net gain >= 1!
        // Also track a 0-net-gain lateral bridge pivot so we never stall prematurely!
        int best_net_gain = -1000;
        Bank best_cand_bank{};
        santa2026::Instruction best_piv_inst{'+', 0, 0, 0};
        std::vector<std::pair<int, ExprPlan>> best_improvements;

        const int batch_size = 18;
        for (int attempt = 0; attempt < batch_size; ++attempt) {
            if (elapsed() >= extra_seconds * 0.90) break;

            // Sample a valid 1-op overwrite victim = r_i op r_j
            int victim = reg_dist(rng);
            if (cur_bank.vals[victim] == 1ULL) continue;  // preserve 1

            bool found_piv = false;
            santa2026::Instruction piv{'+', 0, 0, victim};
            uint64_t new_val = 0;
            const bool strict_band = ((attempt % 5) != 4);  // 80% in M/4 band, 20% broader

            for (int tries = 0; tries < 50; ++tries) {
                int i = reg_dist(rng);
                int j = reg_dist(rng);
                uint64_t a = cur_bank.vals[i];
                uint64_t b = cur_bank.vals[j];
                static constexpr char kOps[4] = {'+', '-', '*', '/'};
                char op = kOps[rng() & 3u];
                __uint128_t res = 0;
                if (op == '+') {
                    res = static_cast<__uint128_t>(a) + b;
                } else if (op == '-') {
                    if (a <= b) continue;
                    res = a - b;
                } else if (op == '*') {
                    res = static_cast<__uint128_t>(a) * b;
                } else {
                    if (b == 0 || (a % b) != 0) continue;
                    res = a / b;
                }
                if (res < 2 || res > static_cast<__uint128_t>(cur_bank.limit)) continue;
                uint64_t v = static_cast<uint64_t>(res);
                if (cur_vals.count(v)) continue;
                int bw = static_cast<int>(std::bit_width(v));
                if (strict_band && (bw < band_lo || bw > band_hi)) continue;
                if (!strict_band && bw > std::min(pp.limit_bits - 1, pp.max_t_bits / 2 + 2)) {
                    continue;
                }
                piv = santa2026::Instruction{op, i, j, victim};
                new_val = v;
                found_piv = true;
                break;
            }
            if (!found_piv) continue;

            Bank cand_bank = cur_bank;
            cand_bank.vals[victim] = new_val;
            idx.build(cand_bank);

            // Evaluate ONLY for strict improvements (budget = best_sol[ti].cost - 1) -> BLAZING FAST!
            int gross_gain = 0;
            std::vector<std::pair<int, ExprPlan>> imps;
            for (int ti = 0; ti < nT; ++ti) {
                const int cur_c = best_sol[ti].cost;
                if (cur_c <= 3) continue;
                ExprPlan p = idx.match_target(pp.sorted_targets[ti], r0, r1, r2, max_scratch,
                                              cur_c - 1, true, 0);
                if (p.valid && p.cost < cur_c) {
                    gross_gain += (cur_c - p.cost);
                    imps.emplace_back(ti, std::move(p));
                }
            }
            const int net_gain = gross_gain - 1;
            if (net_gain > best_net_gain) {
                best_net_gain = net_gain;
                best_cand_bank = cand_bank;
                best_piv_inst = piv;
                best_improvements = std::move(imps);
                if (best_net_gain >= 6) break;  // strong win -> commit immediately!
            }
        }

        if (best_net_gain >= 1) {
            consecutive_empty = 0;
            const int new_stage_id = static_cast<int>(stages.size());
            stages.push_back(best_cand_bank);
            pivot_ops.push_back(best_piv_inst);
            for (auto& [ti, plan] : best_improvements) {
                cur_sum_cost -= (best_sol[ti].cost - plan.cost);
                best_sol[ti] = std::move(plan);
                best_stage[ti] = new_stage_id;
            }
        } else if (best_net_gain == 0 && consecutive_empty < 2) {
            // Lateral bridge pivot (0 net cost, unused trailing stages trimmed at assembly!)
            ++consecutive_empty;
            const int new_stage_id = static_cast<int>(stages.size());
            stages.push_back(best_cand_bank);
            pivot_ops.push_back(best_piv_inst);
            for (auto& [ti, plan] : best_improvements) {
                cur_sum_cost -= (best_sol[ti].cost - plan.cost);
                best_sol[ti] = std::move(plan);
                best_stage[ti] = new_stage_id;
            }
        } else {
            ++consecutive_empty;
            if (consecutive_empty >= 4) break;
        }
    }

    // Trim trailing stages that have 0 assigned targets
    int last_used_stage = 0;
    for (int ti = 0; ti < nT; ++ti) {
        if (best_stage[ti] > last_used_stage) last_used_stage = best_stage[ti];
    }

    // Assemble the verified multi-stage rolling bank program!
    std::vector<santa2026::Instruction> prog;
    prog.reserve((K - bank0.n_starts) + last_used_stage + cur_sum_cost + 8);
    for (int r = bank0.n_starts; r < K; ++r) {
        prog.push_back(bank0.ops[r]);
    }
    for (int s = 0; s <= last_used_stage; ++s) {
        if (s > 0) {
            prog.push_back(pivot_ops[s - 1]);
        }
        // Emit all targets assigned to stage s (also check intra-stage chaining if >= 2 targets!)
        std::vector<int> stage_targets;
        for (int ti = 0; ti < nT; ++ti) {
            if (best_stage[ti] == s) stage_targets.push_back(ti);
        }
        if (stage_targets.size() >= 2 && K <= pz.registers - 3) {
            // Optional intra-stage chaining pass (strictly monotone!)
            idx.build(stages[s]);
            const int c_anchor = K;
            const int c_r0 = K + 1;
            const int c_r1 = K + 2;
            bool has_prev = false;
            uint64_t prev_val = 0;
            int prev_reg = -1;
            for (int ti : stage_targets) {
                const uint64_t T = pp.sorted_targets[ti];
                if (has_prev && prev_reg >= 0 && T > prev_val) {
                    const uint64_t delta = T - prev_val;
                    const int cur_c = best_sol[ti].cost;
                    if (cur_c >= 2) {
                        ExprPlan dp = idx.match_target(delta, c_r0, c_r1, -1, 2, cur_c - 2, false, 0);
                        if (dp.valid && dp.cost + 1 < cur_c) {
                            best_sol[ti].ops = std::move(dp.ops);
                            best_sol[ti].ops.push_back(
                                santa2026::Instruction{'+', prev_reg, dp.result_reg, c_anchor});
                            best_sol[ti].result_reg = c_anchor;
                            best_sol[ti].cost = static_cast<int>(best_sol[ti].ops.size());
                        }
                    }
                }
                // Check if this target's result lands in c_anchor (or a bank reg) so next target can chain!
                const auto& ops_t = best_sol[ti].ops;
                prog.insert(prog.end(), ops_t.begin(), ops_t.end());
                if (best_sol[ti].result_reg == c_anchor || best_sol[ti].result_reg < K) {
                    has_prev = true;
                    prev_val = T;
                    prev_reg = best_sol[ti].result_reg;
                } else {
                    has_prev = false;
                    prev_reg = -1;
                }
            }
        } else {
            for (int ti : stage_targets) {
                const auto& ops_t = best_sol[ti].ops;
                prog.insert(prog.end(), ops_t.begin(), ops_t.end());
            }
        }
    }

    prog = strip_dead_instructions(pz, std::move(prog));
    auto vr = santa2026::verify_program(pz, prog, false);
    if (vr.valid && static_cast<int>(prog.size()) < base_total) {
        best_prog = std::move(prog);
        return true;
    }
    return false;
}

// Progressive Target-Into-Bank Solver (devastates multiplicative / shared / mixed puzzles!):
// Starts with a compact seed bank (K_init = n_starts + seed_ops), then greedily solves
// the cheapest remaining target T* using BigBankIndex over the CURRENT bank (which includes
// ALL previously solved targets!) and writes T* directly into the next bank register (0 extra ops!).
inline std::vector<santa2026::Instruction> solve_progressive_target_bank(
    const santa2026::Puzzle& pz,
    const PuzzleProfile& pp,
    int seed_ops,
    BankProfile seed_prof,
    BigBankIndex& idx,
    std::mt19937_64& rng,
    double time_limit_sec) {
    const auto t0 = std::chrono::steady_clock::now();
    auto elapsed = [&]() -> double {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    };

    const int nT = static_cast<int>(pp.sorted_targets.size());
    const int max_bank_k = std::min(45, pz.registers - 3);
    const int init_k = std::clamp(pp.n_starts + seed_ops, pp.n_starts, max_bank_k);

    Bank bank = generate_bank(pz, pp, init_k, seed_prof, rng);
    std::vector<santa2026::Instruction> prog;
    prog.reserve(nT * 8 + init_k);
    for (int r = bank.n_starts; r < bank.K; ++r) {
        prog.push_back(bank.ops[r]);
    }

    std::vector<uint8_t> solved(nT, 0);
    int n_solved = 0;

    // Mark any target already covered by starts or seed bank
    auto mark_existing = [&]() {
        for (int r = 0; r < bank.K; ++r) {
            auto it = std::lower_bound(pp.sorted_targets.begin(), pp.sorted_targets.end(),
                                       bank.vals[r]);
            if (it != pp.sorted_targets.end() && *it == bank.vals[r]) {
                int ti = static_cast<int>(it - pp.sorted_targets.begin());
                if (!solved[ti]) {
                    solved[ti] = 1;
                    ++n_solved;
                }
            }
        }
    };
    mark_existing();

    const int r0 = pz.registers - 3;
    const int r1 = pz.registers - 2;
    const int r2 = pz.registers - 1;
    const int core_keep = bank.K;  // protect seed bank slots when rotating past max_bank_k
    int next_evict = core_keep;

    while (n_solved < nT) {
        if (elapsed() > time_limit_sec) return {};
        idx.build(bank);

        // Pick the cheapest unsolved target (fast screen across all remaining, tie-break smallest T)
        int best_ti = -1;
        ExprPlan best_plan;
        best_plan.cost = kInfCost;

        // First quick pass (budget <= 5) to immediately harvest cheap 1..5 op hits!
        for (int ti = 0; ti < nT; ++ti) {
            if (solved[ti]) continue;
            const int bud = std::min(5, best_plan.cost - 1);
            if (bud < 0) break;
            ExprPlan p = idx.match_target(pp.sorted_targets[ti], r0, r1, r2, 3, bud, true, 0);
            if (p.valid && p.cost < best_plan.cost) {
                best_plan = std::move(p);
                best_ti = ti;
                if (best_plan.cost <= 1) break;
            }
        }

        // If no <=5 op hit, check broader budget across smallest 6 unsolved targets (builds bases first!)
        if (best_ti < 0) {
            int checked = 0;
            for (int ti = 0; ti < nT && checked < 6; ++ti) {
                if (solved[ti]) continue;
                ++checked;
                const int bud = std::min(10, best_plan.cost - 1);
                if (bud < 0) break;
                ExprPlan p = idx.match_target(pp.sorted_targets[ti], r0, r1, r2, 3, bud, true, 0);
                if (p.valid && p.cost < best_plan.cost) {
                    best_plan = std::move(p);
                    best_ti = ti;
                }
            }
        }

        // Still none? Run full_mode on the smallest unsolved target!
        if (best_ti < 0) {
            for (int ti = 0; ti < nT; ++ti) {
                if (!solved[ti]) {
                    best_ti = ti;
                    break;
                }
            }
            best_plan =
                idx.match_target(pp.sorted_targets[best_ti], r0, r1, r2, 3, 12, false, 0);
            if (!best_plan.valid) return {};
        } else if (best_plan.cost >= 6 && elapsed() < time_limit_sec * 0.85) {
            // Confirm / tighten best_ti in full_mode if it wasn't already super cheap
            ExprPlan fp = idx.match_target(pp.sorted_targets[best_ti], r0, r1, r2, 3,
                                           best_plan.cost - 1, false, 0);
            if (fp.valid && fp.cost < best_plan.cost) {
                best_plan = std::move(fp);
            }
        }

        // Choose destination bank register for T* (0 extra ops: redirect final instruction's dst!)
        int dst_slot = -1;
        if (bank.K < max_bank_k) {
            dst_slot = bank.K++;
        } else if (core_keep < max_bank_k) {
            dst_slot = next_evict;
            next_evict = core_keep + ((next_evict - core_keep + 1) % (max_bank_k - core_keep));
        } else {
            dst_slot = bank.K - 1;
            if (bank.vals[dst_slot] == 1ULL && dst_slot > 0) --dst_slot;
        }

        if (!best_plan.ops.empty()) {
            best_plan.ops.back().d = dst_slot;
            prog.insert(prog.end(), best_plan.ops.begin(), best_plan.ops.end());
            bank.vals[dst_slot] = pp.sorted_targets[best_ti];
        }
        solved[best_ti] = 1;
        ++n_solved;
    }

    prog = strip_dead_instructions(pz, std::move(prog));
    auto vr = santa2026::verify_program(pz, prog, false);
    if (!vr.valid) return {};
    return prog;
}

// In-Order Chained Suffix Rolling Pivots:
// Starts from the already-strong Chained Phase 2 solution (e.g. 345 on scored_0255, 267 on scored_0702)
// and walks targets in sorted order, emitting a 1-op bank pivot whenever it strictly reduces
// the remaining suffix cost (including the +1 pivot op)!
inline bool try_chained_rolling_polish(
    const santa2026::Puzzle& pz,
    const PuzzleProfile& pp,
    const Bank& bank0,
    BigBankIndex& idx,
    double extra_seconds,
    std::mt19937_64& rng,
    std::vector<santa2026::Instruction>& best_prog) {
    const int nT = static_cast<int>(pp.sorted_targets.size());
    const int K = bank0.K;
    if (nT < 10 || K < bank0.n_starts + 6 || K > pz.registers - 3 || extra_seconds <= 0.08) {
        return false;
    }

    const auto t_start = std::chrono::steady_clock::now();
    auto elapsed = [&]() -> double {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
    };

    const int r_cur = K;
    const int r0 = K + 1;
    const int r1 = K + 2;

    Bank cur_bank = bank0;
    idx.build(cur_bank);

    // Compute initial per-target chained solutions on cur_bank
    std::vector<TargetSolution> cur_sols(nT);
    bool has_prev = false;
    uint64_t prev_val = 0;
    int prev_reg = -1;
    for (int ti = 0; ti < nT; ++ti) {
        cur_sols[ti] = solve_one_target(idx, pp.sorted_targets[ti], has_prev, prev_val, prev_reg,
                                        r_cur, r0, r1, pz.registers, false);
        has_prev = true;
        prev_val = pp.sorted_targets[ti];
        prev_reg = cur_sols[ti].result_reg;
    }

    const int base_total = static_cast<int>(best_prog.size());
    std::vector<santa2026::Instruction> prog;
    prog.reserve(base_total + 16);
    for (int r = bank0.n_starts; r < K; ++r) prog.push_back(bank0.ops[r]);

    const int third_cap = std::max(4, (pp.limit_bits - 1) / 3);
    const int band_lo = std::max(4, std::min(pp.med_gap_bits / 4 - 2, third_cap - 4));
    const int band_hi = std::min(third_cap, std::max(band_lo + 2, pp.max_t_bits / 4 + 2));
    std::uniform_int_distribution<int> reg_dist(0, K - 1);

    const int hard_trigger = (pp.max_t_bits >= 54) ? 10 : 9;
    int pivots_taken = 0;
    has_prev = false;
    prev_val = 0;
    prev_reg = -1;

    for (int ti = 0; ti < nT; ++ti) {
        const uint64_t T = pp.sorted_targets[ti];

        // If current target is expensive and we have time, test 1-op pivots on remaining suffix [ti..nT-1]!
        if (cur_sols[ti].cost >= hard_trigger && pivots_taken < 12 &&
            elapsed() < extra_seconds * 0.88) {
            int cur_suffix_sum = 0;
            for (int k = ti; k < nT; ++k) cur_suffix_sum += cur_sols[k].cost;

            std::unordered_set<uint64_t> cur_vals;
            cur_vals.reserve(64);
            for (int r = 0; r < K; ++r) cur_vals.insert(cur_bank.vals[r]);

            int best_gain = 0;
            Bank best_nb{};
            santa2026::Instruction best_piv{'+', 0, 0, 0};

            for (int attempt = 0; attempt < 10; ++attempt) {
                if (elapsed() >= extra_seconds * 0.88) break;
                int victim = reg_dist(rng);
                if (cur_bank.vals[victim] == 1ULL || victim == prev_reg) continue;

                bool ok = false;
                santa2026::Instruction piv{'+', 0, 0, victim};
                uint64_t nv = 0;
                for (int tries = 0; tries < 40; ++tries) {
                    int i = reg_dist(rng);
                    int j = reg_dist(rng);
                    uint64_t a = cur_bank.vals[i];
                    uint64_t b = cur_bank.vals[j];
                    static constexpr char kOps[4] = {'+', '-', '*', '/'};
                    char op = kOps[rng() & 3u];
                    __uint128_t res = 0;
                    if (op == '+') res = static_cast<__uint128_t>(a) + b;
                    else if (op == '-') { if (a <= b) continue; res = a - b; }
                    else if (op == '*') res = static_cast<__uint128_t>(a) * b;
                    else { if (b == 0 || (a % b) != 0) continue; res = a / b; }
                    if (res < 2 || res > static_cast<__uint128_t>(cur_bank.limit)) continue;
                    uint64_t v = static_cast<uint64_t>(res);
                    if (cur_vals.count(v)) continue;
                    int bw = static_cast<int>(std::bit_width(v));
                    if (bw < band_lo || bw > band_hi) continue;
                    piv = santa2026::Instruction{op, i, j, victim};
                    nv = v;
                    ok = true;
                    break;
                }
                if (!ok) continue;

                Bank cand = cur_bank;
                cand.vals[victim] = nv;
                idx.build(cand);

                // Quick suffix evaluation in fast_mode
                int cand_sum = 0;
                bool hp = has_prev;
                uint64_t pv = prev_val;
                int pr = prev_reg;
                for (int k = ti; k < nT; ++k) {
                    auto sol = solve_one_target(idx, pp.sorted_targets[k], hp, pv, pr, r_cur, r0,
                                                r1, pz.registers, true);
                    cand_sum += sol.cost;
                    hp = true;
                    pv = pp.sorted_targets[k];
                    pr = sol.result_reg;
                }
                int gain = cur_suffix_sum - (1 + cand_sum);
                if (gain > best_gain) {
                    best_gain = gain;
                    best_nb = cand;
                    best_piv = piv;
                    if (best_gain >= 5) break;
                }
            }

            if (best_gain >= 1) {
                // Confirm in full_mode before committing!
                idx.build(best_nb);
                std::vector<TargetSolution> nb_sols(nT - ti);
                int exact_sum = 0;
                bool hp = has_prev;
                uint64_t pv = prev_val;
                int pr = prev_reg;
                for (int k = ti; k < nT; ++k) {
                    nb_sols[k - ti] = solve_one_target(idx, pp.sorted_targets[k], hp, pv, pr, r_cur,
                                                       r0, r1, pz.registers, false);
                    exact_sum += nb_sols[k - ti].cost;
                    hp = true;
                    pv = pp.sorted_targets[k];
                    pr = nb_sols[k - ti].result_reg;
                }
                if (1 + exact_sum < cur_suffix_sum) {
                    cur_bank = best_nb;
                    prog.push_back(best_piv);
                    for (int k = ti; k < nT; ++k) cur_sols[k] = std::move(nb_sols[k - ti]);
                    ++pivots_taken;
                }
            }
        }

        // Emit target ti
        prog.insert(prog.end(), cur_sols[ti].ops.begin(), cur_sols[ti].ops.end());
        has_prev = true;
        prev_val = T;
        prev_reg = cur_sols[ti].result_reg;
    }

    if (pivots_taken == 0) return false;
    prog = strip_dead_instructions(pz, std::move(prog));
    auto vr = santa2026::verify_program(pz, prog, false);
    if (vr.valid && static_cast<int>(prog.size()) < base_total) {
        best_prog = std::move(prog);
        return true;
    }
    return false;
}

// Main per-puzzle BigBank-D2 solver: multi-profile screening + Bank SA + Progressive Target Bank + Rolling Bank Polish.
inline std::vector<santa2026::Instruction> solve_puzzle_bigbank(
    const santa2026::Puzzle& pz,
    const SolveConfig& cfg,
    SolveStats* stats_out = nullptr) {
    const auto t0 = std::chrono::steady_clock::now();
    auto elapsed_sec = [&]() -> double {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    };

    const PuzzleProfile pp = analyze_puzzle(pz);
    std::mt19937_64 rng(cfg.seed ^ splitmix64(std::hash<std::string>{}(pz.id)));
    BigBankIndex idx;

    // Choose adaptive K candidates based on n_targets and max_t_bits
    const int max_k_chain = std::min(45, pz.registers - 3);
    const int max_k_2reg = std::min(46, pz.registers - 2);
    std::vector<int> k_cands;
    if (pp.n_targets <= 8) {
        k_cands = {std::min(max_k_chain, pp.n_starts + 6),
                   std::min(max_k_chain, pp.n_starts + 10),
                   std::min(max_k_chain, pp.n_starts + 14)};
    } else if (pp.n_targets <= 14) {
        k_cands = {std::min(max_k_chain, pp.n_starts + 10),
                   std::min(max_k_chain, pp.n_starts + 16),
                   std::min(max_k_chain, pp.n_starts + 22)};
    } else if (pp.max_t_bits <= 42) {
        k_cands = {std::min(max_k_chain, 44), std::min(max_k_chain, 38),
                   std::min(max_k_chain, 32), std::min(max_k_chain, 26)};
    } else {
        k_cands = {max_k_chain, std::min(max_k_chain, 43), std::min(max_k_chain, 40),
                   max_k_2reg, std::min(max_k_chain, 36)};
    }
    // Clamp and deduplicate while preserving high-K-first order!
    {
        std::vector<int> dedup;
        for (int k : k_cands) {
            k = std::clamp(k, pp.n_starts + 2, max_k_2reg);
            if (std::find(dedup.begin(), dedup.end(), k) == dedup.end()) dedup.push_back(k);
        }
        k_cands = std::move(dedup);
    }

    // Profiles to screen (high-|U2| zero-overflow profiles first!)
    const std::array<BankProfile, 5> profiles = {
        BankProfile::PureGapQuarter,
        BankProfile::PureQuarter,
        BankProfile::SubThird,
        BankProfile::QuarterHalf,
        BankProfile::WideGeometric,
    };

    struct TopBank {
        Bank bank{};
        int total_ops = kInfCost;
        int n_le7 = 0;
        std::size_t u2_sz = 0;
    };
    std::vector<TopBank> top_banks;
    auto record_top = [&](const Bank& b, const EvalResult& ev, std::size_t u2_sz) {
        // Avoid exact duplicate banks
        for (const auto& tb : top_banks) {
            if (tb.bank.K == b.K && tb.u2_sz == u2_sz && tb.total_ops == ev.total_ops) return;
        }
        top_banks.push_back(TopBank{b, ev.total_ops, ev.n_le7, u2_sz});
        std::sort(top_banks.begin(), top_banks.end(), [](const TopBank& a, const TopBank& b) {
            if (a.total_ops != b.total_ops) return a.total_ops < b.total_ops;
            if (a.n_le7 != b.n_le7) return a.n_le7 > b.n_le7;
            return a.u2_sz > b.u2_sz;
        });
        if (top_banks.size() > 3) top_banks.resize(3);
    };

    Bank best_bank{};
    EvalResult best_ev{};
    BankProfile best_prof = BankProfile::PureGapQuarter;
    std::size_t best_u2_sz = 0;
    int total_evals = 0;

    // ---- Phase 0: Multi-Profile & Multi-K Screening (up to ~18% of budget) ----
    const double screen_deadline =
        std::min(cfg.seconds_budget * 0.18, std::max(0.15, cfg.seconds_budget * 0.30));
    for (int round = 0; round < 3; ++round) {
        for (int K : k_cands) {
            for (BankProfile prof : profiles) {
                if (total_evals >= 3 && elapsed_sec() >= screen_deadline) break;
                Bank b = generate_bank(pz, pp, K, prof, rng);
                idx.build(b);
                bool chain = cfg.enable_chaining && (b.K <= pz.registers - 3);
                EvalResult ev = evaluate_bank(idx, pp.sorted_targets, pz.registers, chain, true);
                ++total_evals;
                record_top(b, ev, idx.u2_count);

                bool better = (ev.total_ops < best_ev.total_ops) ||
                              (ev.total_ops == best_ev.total_ops &&
                               (ev.n_le7 > best_ev.n_le7 ||
                                (ev.n_le7 == best_ev.n_le7 && idx.u2_count > best_u2_sz)));
                if (better) {
                    best_bank = b;
                    best_ev = std::move(ev);
                    best_prof = prof;
                    best_u2_sz = idx.u2_count;
                }
            }
            if (round > 0 && elapsed_sec() >= screen_deadline) break;
        }
        if (elapsed_sec() >= screen_deadline) break;
    }

    // ---- Phase 1: Per-Puzzle Bank Coordinate Descent / SA ----
    const double sa_deadline =
        (cfg.enable_two_phase && pp.n_targets >= 8) ? cfg.seconds_budget * 0.36
                                                    : cfg.seconds_budget * 0.88;
    Bank cur_bank = best_bank;
    EvalResult cur_ev = best_ev;
    BankProfile cur_prof = best_prof;
    std::uniform_real_distribution<double> u01(0.0, 1.0);

    while (elapsed_sec() < sa_deadline) {
        const double progress = std::clamp(
            (elapsed_sec() - screen_deadline) / std::max(0.05, sa_deadline - screen_deadline),
            0.0, 1.0);
        const double temp = 0.8 * (1.0 - progress) + 0.05;

        Bank cand = cur_bank;
        auto ch = bank_internal_children(cand);

        // Collect leaf bank registers (out_degree == 0 in bank DAG, r >= n_starts)
        std::vector<int> leaves;
        for (int r = cand.n_starts; r < cand.K; ++r) {
            if (ch[r] == 0 && cand.vals[r] != 1ULL) {
                leaves.push_back(r);
            }
        }
        if (leaves.empty()) {
            // Fall back to mutating the last bank register
            if (cand.K > cand.n_starts) leaves.push_back(cand.K - 1);
            else break;
        }

        // Helper: pick a leaf weighted inversely by target ref count
        auto pick_low_ref_leaf = [&]() -> int {
            int best_r = leaves[rng() % leaves.size()];
            int best_ref = cur_ev.bank_ref_count[best_r];
            for (int t = 0; t < 3; ++t) {
                int r = leaves[rng() % leaves.size()];
                if (cur_ev.bank_ref_count[r] < best_ref) {
                    best_ref = cur_ev.bank_ref_count[r];
                    best_r = r;
                }
            }
            return best_r;
        };

        std::unordered_set<uint64_t> used;
        used.reserve(64);
        for (int r = 0; r < cand.K; ++r) used.insert(cand.vals[r]);

        const double move_roll = u01(rng);
        bool mutated = false;

        if (move_roll < 0.12 && cand.K > cand.n_starts + 4) {
            // Move A: Shrink K by dropping a leaf (swap with K-1 if needed)
            int r_drop = pick_low_ref_leaf();
            if (r_drop == cand.K - 1) {
                --cand.K;
                mutated = true;
            } else if (ch[cand.K - 1] == 0) {
                // Only drop last reg cleanly if it's also a leaf (or shift-compact)
                // Actually check if we can just drop any leaf by shifting r_drop+1..K-1 down!
                Bank shrunk;
                shrunk.n_starts = cand.n_starts;
                shrunk.limit = cand.limit;
                shrunk.K = cand.K - 1;
                std::array<int, 48> mp{};
                int dst = 0;
                for (int r = 0; r < cand.K; ++r) {
                    if (r == r_drop) continue;
                    mp[r] = dst;
                    shrunk.vals[dst] = cand.vals[r];
                    if (r >= cand.n_starts) {
                        shrunk.ops[dst] = santa2026::Instruction{
                            cand.ops[r].op, mp[cand.ops[r].i], mp[cand.ops[r].j], dst};
                    }
                    ++dst;
                }
                cand = shrunk;
                mutated = true;
            }
        } else if (move_roll < 0.24 && cand.K < max_k_chain) {
            // Move B: Grow K by adding a new leaf in a productive scale band
            auto [lo_bw, hi_bw] =
                desired_bit_band(cur_prof, pp, cand.K, cand.n_starts, cand.K + 1);
            auto cands = collect_bank_candidates(cand, cand.K, used, lo_bw, hi_bw, rng, false);
            if (!cands.empty()) {
                const auto& pick = cands[rng() % cands.size()];
                int nr = cand.K;
                cand.vals[nr] = pick.val;
                cand.ops[nr] = santa2026::Instruction{pick.op, pick.i, pick.j, nr};
                cand.K = nr + 1;
                mutated = true;
            }
        } else {
            // Move C: Replace 1 leaf (or 2 leaves with 25% prob)
            const int n_rep = (move_roll > 0.80 && leaves.size() >= 2) ? 2 : 1;
            for (int rep = 0; rep < n_rep; ++rep) {
                int r_mod = pick_low_ref_leaf();
                used.erase(cand.vals[r_mod]);
                auto [lo_bw, hi_bw] =
                    desired_bit_band(cur_prof, pp, r_mod, cand.n_starts, cand.K);
                // Occasionally explore adjacent band
                if ((rng() & 3u) == 0) {
                    lo_bw = std::max(1, lo_bw - 4);
                    hi_bw = std::min(pp.limit_bits - 1, hi_bw + 4);
                }
                auto cands =
                    collect_bank_candidates(cand, r_mod, used, lo_bw, hi_bw, rng, false);
                if (!cands.empty()) {
                    const auto& pick = cands[rng() % cands.size()];
                    cand.vals[r_mod] = pick.val;
                    cand.ops[r_mod] = santa2026::Instruction{pick.op, pick.i, pick.j, r_mod};
                    used.insert(pick.val);
                    mutated = true;
                } else {
                    used.insert(cand.vals[r_mod]);
                }
            }
        }

        if (!mutated || !cand.validate()) continue;

        idx.build(cand);
        bool chain = cfg.enable_chaining && (cand.K <= pz.registers - 3);
        EvalResult ev = evaluate_bank(idx, pp.sorted_targets, pz.registers, chain, true);
        ++total_evals;

        const int delta = ev.total_ops - cur_ev.total_ops;
        bool accept = false;
        if (delta < 0) {
            accept = true;
        } else if (delta == 0) {
            accept = (ev.n_le7 >= cur_ev.n_le7) || (u01(rng) < 0.35);
        } else if (delta == 1 && u01(rng) < std::exp(-static_cast<double>(delta) / temp)) {
            accept = true;
        }

        if (accept) {
            cur_bank = cand;
            cur_ev = std::move(ev);
            record_top(cur_bank, cur_ev, idx.u2_count);
            bool is_new_best = (cur_ev.total_ops < best_ev.total_ops) ||
                               (cur_ev.total_ops == best_ev.total_ops &&
                                cur_ev.n_le7 > best_ev.n_le7);
            if (is_new_best) {
                best_bank = cur_bank;
                best_ev = cur_ev;
                best_u2_sz = idx.u2_count;
            }
        }
    }

    // ---- Phase 2: Full-Mode Finalization of Best Bank (and 2nd if plenty of budget left) ----
    std::vector<santa2026::Instruction> best_prog;
    EvalResult full_ev{};
    bool have_valid = false;
    const int n_final = std::min(static_cast<int>(top_banks.size()), 2);
    for (int fi = 0; fi < n_final; ++fi) {
        if (fi > 0 && elapsed_sec() >= cfg.seconds_budget * 0.46) break;
        const Bank& tb = top_banks[fi].bank;
        idx.build(tb);
        bool chain = cfg.enable_chaining && (tb.K <= pz.registers - 3);
        EvalResult ev = evaluate_bank(idx, pp.sorted_targets, pz.registers, chain, false);
        std::vector<santa2026::Instruction> prog = emit_full_program(tb, ev, pz.registers);
        prog = strip_dead_instructions(pz, std::move(prog));
        auto vr_cand = santa2026::verify_program(pz, prog, false);
        if (!vr_cand.valid) {
            EvalResult safe_ev = evaluate_bank(idx, pp.sorted_targets, pz.registers, false, false);
            prog = emit_full_program(tb, safe_ev, pz.registers);
            prog = strip_dead_instructions(pz, std::move(prog));
            vr_cand = santa2026::verify_program(pz, prog, false);
            ev = std::move(safe_ev);
        }
        if (vr_cand.valid && (!have_valid || prog.size() < best_prog.size())) {
            have_valid = true;
            best_prog = std::move(prog);
            best_bank = tb;
            full_ev = std::move(ev);
            best_u2_sz = idx.u2_count;
        }
    }
    auto vr = santa2026::verify_program(pz, best_prog, false);

    // ---- Phase 2b: Progressive Target-Into-Bank Solver (only for structured/wide-band puzzles!) ----
    if (!pp.narrow_band && pp.n_targets >= 8) {
        const double prog_budget = std::min(1.2, std::max(0.25, cfg.seconds_budget * 0.18));
        const std::array<int, 2> seed_sizes = {
            (pp.max_t_bits <= 35) ? 8 : 16,
            (pp.max_t_bits <= 35) ? 14 : 22,
        };
        for (int si = 0; si < 2; ++si) {
            if (elapsed_sec() >= cfg.seconds_budget * 0.55 && have_valid) break;
            auto p_cand = solve_progressive_target_bank(pz, pp, seed_sizes[si],
                                                        BankProfile::WideGeometric, idx, rng,
                                                        prog_budget * 0.5 + 0.15);
            if (!p_cand.empty() && (!have_valid || p_cand.size() < best_prog.size())) {
                best_prog = std::move(p_cand);
                have_valid = true;
                vr.valid = true;
            }
        }
    }

    const int before_two_phase = static_cast<int>(best_prog.size());
    int two_phase_gain = 0;

    // ---- Phase 3: Multi-Stage Rolling 1-Op Bank Pivots (Direct Out-of-Order + Chained Suffix!) ----
    if (cfg.enable_two_phase && vr.valid) {
        const double rem_sec = cfg.seconds_budget - elapsed_sec();
        if (rem_sec > 0.10) {
            // For Direct Rolling Pivots on narrow-band hard puzzles, prefer a high-|U2| PureQuarter K=46 seed!
            Bank roll_seed = best_bank;
            if (pp.narrow_band && pp.max_t_bits >= 44 && best_prof != BankProfile::PureQuarter) {
                roll_seed = generate_bank(pz, pp, max_k_2reg, BankProfile::PureQuarter, rng);
            }
            try_two_phase_polish(pz, pp, roll_seed, full_ev, idx, rem_sec * 0.68, rng, best_prog);
            const double rem2 = cfg.seconds_budget - elapsed_sec();
            if (rem2 > 0.10) {
                try_chained_rolling_polish(pz, pp, best_bank, idx, rem2 * 0.92, rng, best_prog);
            }
            two_phase_gain = before_two_phase - static_cast<int>(best_prog.size());
        }
    }

    if (stats_out) {
        stats_out->best_ops = static_cast<int>(best_prog.size());
        stats_out->bank_K = best_bank.K;
        stats_out->active_bank_ops = full_ev.active_bank_ops;
        stats_out->best_u2_size = best_u2_sz;
        stats_out->bank_evals = total_evals;
        stats_out->two_phase_gain = two_phase_gain;
        stats_out->elapsed_sec = elapsed_sec();
    }

    return best_prog;
}

}  // namespace bigbank
