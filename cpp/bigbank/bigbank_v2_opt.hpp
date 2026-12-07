#pragma once

// BigBank-v2.2 Multi-Scale Bank Engineering, Adaptive-K Bank SA, Progressive Target-Into-Bank v2,
// Out-of-Order Multi-Stage Rolling 1-Op Bank Pivots (Exact Monotone Split Theorem + 0-Op Promotion),
// In-Order Dynamic Bank Co-Optimization, and Strictly Verified Emitter.

#include "bigbank_v2_index.hpp"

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

namespace bbv2 {

struct SolveConfig {
    double seconds_budget = 10.0;
    uint64_t seed = 42;
    bool enable_chaining = true;
    bool enable_dynamic_bank = true;
    bool enable_exact_div = true;
    int max_k_cap = 45;  // Direct rolling uses up to K=45 (3 scratch regs); chained uses <= 44 (anchor+3 scratch)
    std::size_t max_ext_entries = 1350000;
    bool verbose = false;
};

struct SolveStats {
    int best_ops = kInfCost;
    int bank_K = 0;
    int active_bank_ops = 0;
    std::size_t best_u2_size = 0;
    std::size_t best_ext_size = 0;
    int bank_evals = 0;
    int dynamic_gain = 0;
    int promotions = 0;
    int pivots = 0;
    double elapsed_sec = 0.0;
    std::array<int, 9> method_counts{};
};

enum class BankTemplate {
    QuarterCore = 0,       // 16% small, 68% M/4 core, 16% anchors
    GapQuarterCore = 1,    // 16% small, 68% G/4 core (tuned for delta chaining), 16% anchors
    DenseDualZone = 2,     // 35% dense small/med [1..13b] + 40% M/4 + 25% [M/3..M/2] anchors
    HeavyMultiAnchor = 3,  // Small + M/5..M/4 + heavy [M/3..M/2+3] Horner/QR anchors
    SubThirdMaxD2 = 4,     // Zero-overflow [1..(L-1)/3] for max |D2| & |Ext3|
    WideMixed = 5,         // Structural GCD seeds + geometric span for mixed puzzles
    PureQuarter = 6,       // 10% small + 90% tight M/4 -> MAXIMUM |U2| (~200k!) & M/2 peak
    PureGapQuarter = 7     // 10% small + 90% tight G/4 -> MAXIMUM |U2| for delta chaining
};

struct PuzzleProfile {
    int n_starts = 0;
    int n_targets = 0;
    int max_t_bits = 1;
    int min_t_bits = 60;
    int med_gap_bits = 1;
    int limit_bits = 1;
    double max_t_ratio = 0.0;
    bool narrow_band = false;
    std::vector<uint64_t> sorted_targets;
    std::vector<uint64_t> shared_gcds;
    std::vector<uint8_t> has_close_descendant;
    std::vector<std::vector<uint64_t>> target_divs;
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
    pp.has_close_descendant.assign(pp.n_targets, 0);

    uint64_t max_t = 0;
    for (uint64_t t : pp.sorted_targets) {
        if (t > max_t) max_t = t;
        int bw = static_cast<int>(std::bit_width(t));
        if (bw > pp.max_t_bits) pp.max_t_bits = bw;
        if (bw < pp.min_t_bits) pp.min_t_bits = bw;
    }
    pp.max_t_ratio =
        static_cast<double>(max_t) / std::max(1.0, static_cast<double>(pz.value_limit));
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

        std::unordered_map<uint64_t, int> gcnt;
        for (int i = 0; i < pp.n_targets; ++i) {
            const uint64_t ti = pp.sorted_targets[i];
            const int bwi = static_cast<int>(std::bit_width(ti));
            for (int j = i + 1; j < pp.n_targets; ++j) {
                const uint64_t tj = pp.sorted_targets[j];
                const int bwj = static_cast<int>(std::bit_width(tj));
                uint64_t g = std::gcd(ti, tj);
                if (g >= 3) ++gcnt[g];
                if (ti >= 16) {
                    const uint64_t q = tj / ti;
                    const uint64_t rem = tj % ti;
                    const uint64_t rmin = std::min(rem, ti - rem);
                    const int rb = (rmin == 0) ? 0 : static_cast<int>(std::bit_width(rmin));
                    const int qb = static_cast<int>(std::bit_width(q));
                    if (rmin == 0 ||
                        (qb <= 20 && rb <= std::min(26, std::max(4, bwj - 22)))) {
                        pp.has_close_descendant[i] = 1;
                    }
                    if (bwi >= 16 && static_cast<int>(std::bit_width(tj - ti)) <= bwj - 14) {
                        pp.has_close_descendant[i] = 1;
                    }
                }
            }
        }
        std::vector<std::pair<int, uint64_t>> gv;
        for (const auto& kv : gcnt) {
            if (kv.second >= 2 || kv.first >= 100) gv.push_back({kv.second, kv.first});
        }
        std::sort(gv.begin(), gv.end(), [](const auto& a, const auto& b) {
            if (a.first != b.first) return a.first > b.first;
            return a.second > b.second;
        });
        for (std::size_t i = 0; i < std::min<std::size_t>(gv.size(), 8); ++i) {
            pp.shared_gcds.push_back(gv[i].second);
        }
    } else {
        pp.med_gap_bits = pp.max_t_bits;
    }

    // Precompute proper divisors for every target ONCE per puzzle (<0.5ms total!)
    pp.target_divs.resize(pp.n_targets);
    std::unordered_map<uint64_t, int> pf_cnt;
    std::vector<uint64_t> pfs;
    for (int i = 0; i < pp.n_targets; ++i) {
        const uint64_t t = pp.sorted_targets[i];
        enumerate_divisors_u64(t, pp.target_divs[i], 384);
        factor_u64(t, pfs);
        pfs.erase(std::unique(pfs.begin(), pfs.end()), pfs.end());
        for (uint64_t p : pfs) {
            if (p >= 5 && p <= (uint64_t{1} << 20)) ++pf_cnt[p];
        }
    }
    std::vector<std::pair<int, uint64_t>> shared_pf;
    for (const auto& kv : pf_cnt) {
        if (kv.second >= 2) shared_pf.emplace_back(kv.second, kv.first);
    }
    std::sort(shared_pf.begin(), shared_pf.end(), [](const auto& a, const auto& b) {
        if (a.first != b.first) return a.first > b.first;
        return a.second > b.second;
    });
    for (std::size_t i = 0; i < std::min<std::size_t>(shared_pf.size(), 6); ++i) {
        if (std::find(pp.shared_gcds.begin(), pp.shared_gcds.end(), shared_pf[i].second) ==
            pp.shared_gcds.end()) {
            pp.shared_gcds.push_back(shared_pf[i].second);
        }
    }
    return pp;
}

inline std::pair<int, int> desired_bit_band(
    BankTemplate tmpl,
    const PuzzleProfile& pp,
    int slot,
    int n_starts,
    int K) noexcept {
    const int rem = std::max(1, K - n_starts);
    const double frac = static_cast<double>(slot - n_starts) / static_cast<double>(rem);
    const int M = pp.max_t_bits;
    const int G = std::max(8, pp.med_gap_bits);
    const int cap = std::max(4, pp.limit_bits - 1);
    const int third_cap = std::max(4, (pp.limit_bits - 1) / 3);

    auto clamp_band = [&](int lo, int hi) -> std::pair<int, int> {
        lo = std::clamp(lo, 1, cap);
        hi = std::clamp(hi, lo, cap);
        return {lo, hi};
    };

    if (tmpl == BankTemplate::PureQuarter) {
        const int mq = std::clamp(M / 4, 4, third_cap);
        if (frac < 0.10) return clamp_band(1, std::max(5, mq - 4));
        return clamp_band(mq - 2, mq + 1);
    }
    if (tmpl == BankTemplate::PureGapQuarter) {
        const int gq = std::clamp(G / 4, 4, third_cap);
        if (frac < 0.10) return clamp_band(1, std::max(5, gq - 4));
        return clamp_band(gq - 2, gq + 1);
    }
    if (tmpl == BankTemplate::QuarterCore) {
        const int mq = std::clamp(M / 4, 4, third_cap);
        if (frac < 0.16) return clamp_band(1, std::max(5, mq - 4));
        if (frac < 0.84) return clamp_band(mq - 2, mq + 1);
        return clamp_band(std::max(mq + 1, M / 3 - 1), std::min(cap, M / 2 + 1));
    }
    if (tmpl == BankTemplate::GapQuarterCore) {
        const int gq = std::clamp(G / 4, 4, third_cap);
        if (frac < 0.16) return clamp_band(1, std::max(5, gq - 4));
        if (frac < 0.84) return clamp_band(gq - 2, gq + 1);
        return clamp_band(std::max(gq + 1, G / 3 - 1), std::min(cap, G / 2 + 1));
    }
    if (tmpl == BankTemplate::DenseDualZone) {
        const int sm_hi = std::clamp(M / 4 - 1, 5, 13);
        const int mq = std::clamp(M / 4, 4, third_cap);
        if (frac < 0.12) return clamp_band(1, std::max(4, sm_hi / 2));
        if (frac < 0.34) return clamp_band(std::max(4, sm_hi / 2), sm_hi);
        if (frac < 0.76) return clamp_band(mq - 2, mq + 2);
        return clamp_band(std::max(mq + 2, M / 3 - 1), std::min(cap, std::max(M / 2 - 1, mq + 5)));
    }
    if (tmpl == BankTemplate::HeavyMultiAnchor) {
        const int mq = std::clamp(M / 4, 5, third_cap);
        if (frac < 0.22) return clamp_band(1, std::min(11, std::max(5, mq - 3)));
        if (frac < 0.56) return clamp_band(std::max(4, M / 5 - 1), mq + 1);
        if (frac < 0.85) return clamp_band(std::max(mq + 1, M / 3 - 2), std::min(cap, M / 3 + 5));
        return clamp_band(std::max(M / 3 + 3, M / 2 - 2), std::min(cap, M / 2 + 4));
    }
    if (tmpl == BankTemplate::SubThirdMaxD2) {
        if (frac < 0.16) return clamp_band(1, std::max(5, third_cap / 2));
        if (frac < 0.62) return clamp_band(std::max(4, M / 5), std::min(third_cap, M / 4 + 2));
        return clamp_band(std::max(4, third_cap - 3), third_cap);
    }
    // WideMixed
    int hi_target = std::min(cap, std::max(M / 2 + 4, (M * 3) / 4));
    if (frac < 0.22) return clamp_band(1, std::min(10, std::max(5, pp.min_t_bits / 2)));
    double f2 = (frac - 0.22) / 0.78;
    int center = 4 + static_cast<int>(f2 * static_cast<double>(std::max(4, hi_target - 4)));
    return clamp_band(center - 2, center + 3);
}

struct CandOp {
    uint64_t val = 0;
    char op = '+';
    int i = 0;
    int j = 0;
};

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
    const int shallow_cap =
        prefer_shallow ? std::min(limit_r, std::max(bank.n_starts + 14, limit_r / 2)) : limit_r;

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
        if (cands.size() >= 14) break;
    }

    if (cands.size() > 72) {
        std::shuffle(cands.begin(), cands.end(), rng);
        cands.resize(72);
    }
    return cands;
}

inline Bank generate_bank(
    const santa2026::Puzzle& pz,
    const PuzzleProfile& pp,
    int K,
    BankTemplate tmpl,
    std::mt19937_64& rng) {
    Bank bank;
    bank.n_starts = static_cast<int>(pz.starting_values.size());
    bank.limit = static_cast<uint64_t>(pz.value_limit);
    const int max_k = std::min(46, pz.registers - 2);
    K = std::clamp(K, bank.n_starts, max_k);
    bank.K = K;

    std::unordered_set<uint64_t> used;
    std::unordered_set<uint64_t> s1_seen;
    used.reserve(128);
    s1_seen.reserve(4096);

    const __uint128_t L128 = static_cast<__uint128_t>(bank.limit);

    auto record_s1_with = [&](int r_new) {
        const uint64_t a = bank.vals[r_new];
        if (static_cast<__uint128_t>(a) + a <= L128) s1_seen.insert(a + a);
        if (static_cast<__uint128_t>(a) * a <= L128) s1_seen.insert(a * a);
        s1_seen.insert(1ULL);
        for (int j = 0; j < r_new; ++j) {
            const uint64_t b = bank.vals[j];
            if (static_cast<__uint128_t>(a) + b <= L128) s1_seen.insert(a + b);
            if (a > b) {
                s1_seen.insert(a - b);
                if (b > 1 && (a % b) == 0) s1_seen.insert(a / b);
            } else if (b > a) {
                s1_seen.insert(b - a);
                if (a > 1 && (b % a) == 0) s1_seen.insert(b / a);
            }
            if (static_cast<__uint128_t>(a) * b <= L128) s1_seen.insert(a * b);
        }
    };

    for (int i = 0; i < bank.n_starts; ++i) {
        bank.vals[i] = static_cast<uint64_t>(pz.starting_values[i]);
        used.insert(bank.vals[i]);
        s1_seen.insert(bank.vals[i]);
        record_s1_with(i);
    }

    int r = bank.n_starts;

    // Step 1: Always materialize 1 if absent
    if (r < K && !used.count(1ULL)) {
        bank.vals[r] = 1ULL;
        bank.ops[r] = santa2026::Instruction{'/', 0, 0, r};
        used.insert(1ULL);
        s1_seen.insert(1ULL);
        record_s1_with(r);
        ++r;
    }

    // Step 2: Materialize 2 (and optionally 3) early when starts are large
    int one_r = -1;
    for (int i = 0; i < r; ++i) {
        if (bank.vals[i] == 1ULL) {
            one_r = i;
            break;
        }
    }
    uint64_t min_start = bank.vals[0];
    for (int i = 1; i < bank.n_starts; ++i) min_start = std::min(min_start, bank.vals[i]);
    if (one_r >= 0 && min_start >= 16 && r + 3 < K) {
        int r2 = -1;
        if (!used.count(2ULL) && r < K) {
            bank.vals[r] = 2ULL;
            bank.ops[r] = santa2026::Instruction{'+', one_r, one_r, r};
            used.insert(2ULL);
            record_s1_with(r);
            r2 = r++;
        }
        if (r2 >= 0 && !used.count(3ULL) && r < K && (rng() & 1u)) {
            bank.vals[r] = 3ULL;
            bank.ops[r] = santa2026::Instruction{'+', r2, one_r, r};
            used.insert(3ULL);
            record_s1_with(r);
            ++r;
        }
    }

    // Step 3: Seed 1-op reachable shared GCDs
    if (!pp.shared_gcds.empty() && r < K) {
        for (uint64_t g : pp.shared_gcds) {
            if (r >= K || used.count(g) || g > bank.limit) continue;
            bool placed = false;
            for (int i = 0; i < r && !placed; ++i) {
                const uint64_t a = bank.vals[i];
                for (int j = i; j < r && !placed; ++j) {
                    const uint64_t b = bank.vals[j];
                    if (static_cast<__uint128_t>(a) + b == g) {
                        bank.vals[r] = g;
                        bank.ops[r] = santa2026::Instruction{'+', i, j, r};
                        placed = true;
                    } else if (a > b && a - b == g) {
                        bank.vals[r] = g;
                        bank.ops[r] = santa2026::Instruction{'-', i, j, r};
                        placed = true;
                    } else if (b > a && b - a == g) {
                        bank.vals[r] = g;
                        bank.ops[r] = santa2026::Instruction{'-', j, i, r};
                        placed = true;
                    } else if (static_cast<__uint128_t>(a) * b == g) {
                        bank.vals[r] = g;
                        bank.ops[r] = santa2026::Instruction{'*', i, j, r};
                        placed = true;
                    }
                }
            }
            if (placed) {
                used.insert(g);
                record_s1_with(r);
                ++r;
            }
        }
    }

    // Step 4: Fill remaining slots with greedy S1-uniqueness maximization!
    const int target_top_bw = std::min(pp.limit_bits - 1, std::max(pp.max_t_bits / 2, 10));
    for (; r < K; ++r) {
        int cur_max_bw = 1;
        for (int i = 0; i < r; ++i) {
            cur_max_bw = std::max(cur_max_bw, static_cast<int>(std::bit_width(bank.vals[i])));
        }
        auto [lo_bw, hi_bw] = desired_bit_band(tmpl, pp, r, bank.n_starts, K);
        int eff_lo = lo_bw;
        int eff_hi = hi_bw;
        if (cur_max_bw * 2 < lo_bw) {
            eff_lo = std::min(target_top_bw, cur_max_bw + 1);
            eff_hi = std::min(pp.limit_bits - 1, cur_max_bw * 2);
        }

        std::vector<CandOp> cands;
        for (int expand = 0; expand <= 40 && cands.empty(); expand += 3) {
            cands = collect_bank_candidates(
                bank, r, used, std::max(1, eff_lo - expand),
                std::min(pp.limit_bits, eff_hi + expand), rng, r > bank.n_starts + 10);
        }
        if (cands.empty()) {
            bank.K = r;
            break;
        }

        const std::size_t n_score = std::min<std::size_t>(cands.size(), 24);
        int best_idx = 0;
        double best_sc = -1e18;
        const double mid = 0.5 * static_cast<double>(eff_lo + eff_hi);
        std::uniform_real_distribution<double> noise(0.0, 2.0);

        for (std::size_t ci = 0; ci < n_score; ++ci) {
            const uint64_t v = cands[ci].val;
            const int bw = static_cast<int>(std::bit_width(v));
            int new_s1 = 0;
            for (int j = 0; j < r; ++j) {
                const uint64_t b = bank.vals[j];
                if (static_cast<__uint128_t>(v) + b <= L128 && !s1_seen.count(v + b)) ++new_s1;
                if (v > b && !s1_seen.count(v - b)) ++new_s1;
                else if (b > v && !s1_seen.count(b - v)) ++new_s1;
                if (static_cast<__uint128_t>(v) * b <= L128 && !s1_seen.count(v * b)) new_s1 += 2;
            }
            double sc = static_cast<double>(new_s1) - 1.2 * std::abs(static_cast<double>(bw) - mid);
            if (v & 1ULL) sc += 1.5;
            if (cands[ci].op == '*') sc += 1.0;
            sc += noise(rng);
            if (sc > best_sc) {
                best_sc = sc;
                best_idx = static_cast<int>(ci);
            }
        }

        const auto& chosen = cands[best_idx];
        bank.vals[r] = chosen.val;
        bank.ops[r] = santa2026::Instruction{chosen.op, chosen.i, chosen.j, r};
        used.insert(chosen.val);
        s1_seen.insert(chosen.val);
        record_s1_with(r);
    }

    return bank;
}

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
    MethodTag method = MethodTag::None;
    bool chained = false;
};

inline TargetSolution solve_one_target(
    const BigBankV2Index& idx,
    uint64_t T,
    bool has_prev,
    uint64_t prev_val,
    int prev_reg,
    int r_cur,
    int r0,
    int r1,
    int r2,
    int avail_scratch,
    int num_regs,
    bool fast_mode,
    bool allow_exact_div,
    const std::vector<uint64_t>* target_divs = nullptr) {
    TargetSolution sol;

    // 1. Direct synthesis
    int direct_cap = fast_mode ? 10 : 12;
    ExprPlan p_dir = idx.match_target(T, r0, r1, r2, avail_scratch, direct_cap, fast_mode,
                                      num_regs, allow_exact_div, target_divs);
    if (p_dir.valid) {
        sol.ops = std::move(p_dir.ops);
        sol.result_reg = p_dir.result_reg;
        sol.cost = p_dir.cost;
        sol.method = p_dir.method;
        sol.chained = false;
        if (r_cur >= 0 && !sol.ops.empty() && sol.result_reg == r0 && sol.ops.back().d == r0) {
            sol.ops.back().d = r_cur;
            sol.result_reg = r_cur;
        }
    }

    // 2. Chaining from prev_val (held in prev_reg)
    if (has_prev && prev_reg >= 0 && sol.cost > 2) {
        const uint64_t L = idx.bank.limit;
        const __uint128_t L128 = static_cast<__uint128_t>(L);
        const int dst_out = (r_cur >= 0) ? r_cur : r0;

        // 2a. Delta chaining: T = prev_val +- delta
        if (T != prev_val) {
            const bool add_d = (T > prev_val);
            const uint64_t delta = add_d ? (T - prev_val) : (prev_val - T);
            const int cap_d = sol.cost - 2;
            if (cap_d >= 0) {
                ExprPlan pd = idx.match_target(delta, r0, r1, r2, avail_scratch, cap_d, fast_mode,
                                               num_regs, allow_exact_div && (!fast_mode || delta < T / 2));
                if (pd.valid && pd.cost + 1 < sol.cost) {
                    std::vector<santa2026::Instruction> ops = std::move(pd.ops);
                    ops.push_back(santa2026::Instruction{
                        add_d ? '+' : '-', prev_reg, pd.result_reg, dst_out});
                    if (check_plan_exec(idx.bank, ops, dst_out, T, num_regs, prev_reg, prev_val)) {
                        sol.ops = std::move(ops);
                        sol.result_reg = dst_out;
                        sol.cost = static_cast<int>(sol.ops.size());
                        sol.method = MethodTag::Chained;
                        sol.chained = true;
                    }
                }
            }
        }

        // 2b. Near-doubling chain: T = (prev + prev) - r_minus when prev < T < 2*prev <= L
        if (T > prev_val && sol.cost > 2 &&
            static_cast<__uint128_t>(prev_val) * 2 <= L128) {
            const uint64_t two_prev = prev_val * 2;
            if (two_prev > T) {
                const uint64_t r_minus = two_prev - T;
                if (r_minus < T - prev_val) {
                    const int cap_r = sol.cost - 3;
                    if (cap_r >= 0) {
                        ExprPlan pr = idx.match_target(r_minus, r0, r1, r2, avail_scratch, cap_r,
                                                       fast_mode, num_regs, false);
                        if (pr.valid && pr.cost + 2 < sol.cost) {
                            std::vector<santa2026::Instruction> ops = std::move(pr.ops);
                            int r_rem = pr.result_reg;
                            int tmp = (r_rem == r0) ? r1 : r0;
                            ops.push_back(santa2026::Instruction{'+', prev_reg, prev_reg, tmp});
                            ops.push_back(santa2026::Instruction{'-', tmp, r_rem, dst_out});
                            if (check_plan_exec(idx.bank, ops, dst_out, T, num_regs, prev_reg,
                                                prev_val)) {
                                sol.ops = std::move(ops);
                                sol.result_reg = dst_out;
                                sol.cost = static_cast<int>(sol.ops.size());
                                sol.method = MethodTag::Chained;
                                sol.chained = true;
                            }
                        }
                    }
                }
            }
        }

        // 2c. Sum chaining (full mode only for speed)
        if (!fast_mode && static_cast<__uint128_t>(T) + prev_val <= L128 && sol.cost > 2) {
            const uint64_t S = T + prev_val;
            const int cap_s = sol.cost - 2;
            if (cap_s >= 0) {
                ExprPlan ps = idx.match_target(S, r0, r1, r2, avail_scratch, cap_s, true,
                                               num_regs, false);
                if (ps.valid && ps.cost + 1 < sol.cost) {
                    std::vector<santa2026::Instruction> ops = std::move(ps.ops);
                    ops.push_back(santa2026::Instruction{'-', ps.result_reg, prev_reg, dst_out});
                    if (check_plan_exec(idx.bank, ops, dst_out, T, num_regs, prev_reg, prev_val)) {
                        sol.ops = std::move(ops);
                        sol.result_reg = dst_out;
                        sol.cost = static_cast<int>(sol.ops.size());
                        sol.method = MethodTag::Chained;
                        sol.chained = true;
                    }
                }
            }
        }

        // 2d. Ratio / Linear chaining: T = prev_val * q +- r
        if (prev_val >= 2 && T > prev_val && sol.cost > 2) {
            const uint64_t q0 = T / prev_val;
            const uint64_t rem = T % prev_val;
            auto try_ratio = [&](uint64_t q, uint64_t r_val, bool is_sub) {
                if (q < 2 || static_cast<__uint128_t>(q) * prev_val > L128) return;
                uint64_t qrec = 0, qd3 = 0;
                char qop = '+';
                int qb = 0;
                bool qrev = false, qdyn = false;
                if (!idx.find_any_le3(q, std::min(3, sol.cost - 2), avail_scratch, qrec, qd3, qop,
                                      qb, qrev, qdyn, !fast_mode)) {
                    return;
                }
                const int cq = qdyn ? (rec_cost(qd3) + 1) : rec_cost(qrec);
                if (r_val == 0) {
                    if (cq + 1 < sol.cost) {
                        std::vector<santa2026::Instruction> ops;
                        int rq = qdyn ? idx.emit_dyn_d3(qd3, qop, qb, qrev, r0, ops)
                                      : idx.emit_recipe(qrec, r0, r1, ops);
                        ops.push_back(santa2026::Instruction{'*', prev_reg, rq, dst_out});
                        if (check_plan_exec(idx.bank, ops, dst_out, T, num_regs, prev_reg,
                                            prev_val)) {
                            sol.ops = std::move(ops);
                            sol.result_reg = dst_out;
                            sol.cost = static_cast<int>(sol.ops.size());
                            sol.method = MethodTag::Chained;
                            sol.chained = true;
                        }
                    }
                    return;
                }
                const int r_cap = sol.cost - cq - 3;
                if (r_cap < 0) return;
                uint64_t rrec = 0;
                if (idx.find_o1_le3(r_val, std::min(3, r_cap), avail_scratch - 1, rrec)) {
                    std::vector<santa2026::Instruction> ops;
                    int rq = qdyn ? idx.emit_dyn_d3(qd3, qop, qb, qrev, r0, ops)
                                  : idx.emit_recipe(qrec, r0, r1, ops);
                    ops.push_back(santa2026::Instruction{'*', prev_reg, rq, r0});
                    int rr = idx.emit_recipe(rrec, r1, r2, ops);
                    ops.push_back(santa2026::Instruction{is_sub ? '-' : '+', r0, rr, dst_out});
                    if (check_plan_exec(idx.bank, ops, dst_out, T, num_regs, prev_reg, prev_val)) {
                        sol.ops = std::move(ops);
                        sol.result_reg = dst_out;
                        sol.cost = static_cast<int>(sol.ops.size());
                        sol.method = MethodTag::Chained;
                        sol.chained = true;
                    }
                }
            };
            try_ratio(q0, rem, false);
            if (rem > 0) try_ratio(q0 + 1, prev_val - rem, true);
        }
    }

    return sol;
}

struct EvalResult {
    int bank_ops = 0;
    int target_ops = 0;
    int total_ops = kInfCost;
    int n_le6 = 0;
    int n_le7 = 0;
    std::array<int, 48> bank_ref_count{};
    std::vector<TargetSolution> sols;
    std::array<int, 9> method_counts{};
};

inline void assign_scratch_regs(
    int K,
    int num_regs,
    bool enable_chaining,
    int& r_cur,
    int& r0,
    int& r1,
    int& r2,
    int& avail_scratch) noexcept {
    const int free_regs = num_regs - K;
    if (enable_chaining && free_regs >= 4) {
        r_cur = K;
        r0 = K + 1;
        r1 = K + 2;
        r2 = K + 3;
        avail_scratch = 3;
    } else if (enable_chaining && free_regs == 3) {
        r_cur = K;
        r0 = K + 1;
        r1 = K + 2;
        r2 = -1;
        avail_scratch = 2;
    } else if (free_regs >= 3) {
        r_cur = -1;
        r0 = K;
        r1 = K + 1;
        r2 = K + 2;
        avail_scratch = 3;
    } else {
        r_cur = -1;
        r0 = K;
        r1 = K + 1;
        r2 = -1;
        avail_scratch = 2;
    }
}

inline EvalResult evaluate_bank(
    const BigBankV2Index& idx,
    const std::vector<uint64_t>& sorted_targets,
    int num_regs,
    bool enable_chaining,
    bool fast_mode,
    bool allow_exact_div = true,
    const std::vector<std::vector<uint64_t>>* all_divs = nullptr) {
    EvalResult ev;
    const int K = idx.bank.K;
    ev.sols.resize(sorted_targets.size());

    int r_cur = -1, r0 = -1, r1 = -1, r2 = -1, avail_scratch = 2;
    assign_scratch_regs(K, num_regs, enable_chaining, r_cur, r0, r1, r2, avail_scratch);

    bool has_prev = false;
    uint64_t prev_val = 0;
    int prev_reg = -1;

    for (std::size_t ti = 0; ti < sorted_targets.size(); ++ti) {
        const uint64_t T = sorted_targets[ti];
        const std::vector<uint64_t>* tdivs =
            (all_divs && ti < all_divs->size()) ? &(*all_divs)[ti] : nullptr;
        auto sol = solve_one_target(idx, T, has_prev, prev_val, prev_reg, r_cur, r0, r1, r2,
                                    avail_scratch, num_regs, fast_mode, allow_exact_div, tdivs);
        ev.target_ops += sol.cost;
        if (sol.cost <= 6) ++ev.n_le6;
        if (sol.cost <= 7) ++ev.n_le7;
        ++ev.method_counts[static_cast<std::size_t>(sol.method)];
        for (const auto& ins : sol.ops) {
            if (ins.i < K) ++ev.bank_ref_count[ins.i];
            if (ins.j < K) ++ev.bank_ref_count[ins.j];
        }
        if (sol.ops.empty() && sol.result_reg >= 0 && sol.result_reg < K) {
            ++ev.bank_ref_count[sol.result_reg];
        }
        prev_val = T;
        prev_reg = sol.result_reg;
        has_prev = (prev_reg >= 0);
        ev.sols[ti] = std::move(sol);
    }

    // Exact active bank op count via backward transitive closure over bank DAG
    std::array<uint8_t, 48> alive{};
    for (int r = 0; r < idx.bank.n_starts; ++r) alive[r] = 1;
    for (int r = idx.bank.n_starts; r < K; ++r) {
        if (ev.bank_ref_count[r] > 0 ||
            std::binary_search(sorted_targets.begin(), sorted_targets.end(), idx.bank.vals[r])) {
            alive[r] = 1;
        }
    }
    for (int r = K - 1; r >= idx.bank.n_starts; --r) {
        if (alive[r]) {
            alive[idx.bank.ops[r].i] = 1;
            alive[idx.bank.ops[r].j] = 1;
        }
    }
    int active_bank_ops = 0;
    for (int r = idx.bank.n_starts; r < K; ++r) {
        if (alive[r]) ++active_bank_ops;
    }
    ev.bank_ops = active_bank_ops;
    ev.total_ops = ev.bank_ops + ev.target_ops;
    return ev;
}

inline std::vector<santa2026::Instruction> strip_dead_instructions(
    const santa2026::Puzzle& pz,
    std::vector<santa2026::Instruction> prog) {
    while (!prog.empty()) {
        std::unordered_set<int64_t> target_set(pz.targets.begin(), pz.targets.end());
        std::unordered_set<int64_t> covered;
        std::array<int64_t, 64> regs{};
        for (std::size_t i = 0; i < pz.starting_values.size(); ++i) {
            regs[i] = pz.starting_values[i];
            if (target_set.count(regs[i])) covered.insert(regs[i]);
        }

        const int n = static_cast<int>(prog.size());
        std::vector<uint8_t> must_keep(n, 0);
        for (int t = 0; t < n; ++t) {
            const auto& ins = prog[t];
            int64_t a = regs[ins.i];
            int64_t b = regs[ins.j];
            int64_t v = 0;
            if (ins.op == '+') v = a + b;
            else if (ins.op == '-') v = a - b;
            else if (ins.op == '*') v = a * b;
            else v = a / b;
            regs[ins.d] = v;
            if (target_set.count(v) && covered.insert(v).second) {
                must_keep[t] = 1;
            }
        }

        std::vector<uint8_t> keep(n, 0);
        uint64_t live = 0;
        int dropped = 0;
        for (int t = n - 1; t >= 0; --t) {
            const auto& ins = prog[t];
            const uint64_t bd = uint64_t{1} << ins.d;
            if (must_keep[t] || (live & bd) != 0) {
                keep[t] = 1;
                live = (live & ~bd) | (uint64_t{1} << ins.i) | (uint64_t{1} << ins.j);
            } else {
                ++dropped;
            }
        }
        if (dropped == 0) break;
        std::vector<santa2026::Instruction> clean;
        clean.reserve(n - dropped);
        for (int t = 0; t < n; ++t) {
            if (keep[t]) clean.push_back(prog[t]);
        }
        prog = std::move(clean);
    }
    return prog;
}

inline std::vector<santa2026::Instruction> emit_full_program(
    const santa2026::Puzzle& pz,
    const Bank& bank,
    const EvalResult& ev) {
    std::vector<santa2026::Instruction> prog;
    prog.reserve(ev.total_ops + 32);
    for (int r = bank.n_starts; r < bank.K; ++r) {
        prog.push_back(bank.ops[r]);
    }
    for (const auto& s : ev.sols) {
        prog.insert(prog.end(), s.ops.begin(), s.ops.end());
    }
    return strip_dead_instructions(pz, std::move(prog));
}

// ---- Phase 2b: Progressive Target-Into-Bank v2 (Crushes wide-band / mixed puzzles!) ----
// Starts with a compact seed bank, greedily solves the cheapest unsolved target T* using
// BigBankV2Index over the CURRENT bank (which includes ALL previously solved targets!),
// and writes T* directly into the next bank register for 0 extra ops!
inline std::vector<santa2026::Instruction> solve_progressive_target_bank_v2(
    const santa2026::Puzzle& pz,
    const PuzzleProfile& pp,
    int seed_ops,
    BankTemplate seed_tmpl,
    const SolveConfig& cfg,
    BigBankV2Index& idx,
    std::mt19937_64& rng,
    double time_limit_sec) {
    const auto t0 = std::chrono::steady_clock::now();
    auto elapsed = [&]() -> double {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    };

    const int nT = static_cast<int>(pp.sorted_targets.size());
    const int max_bank_k = std::min(std::min(cfg.max_k_cap, 45), pz.registers - 3);
    const int init_k = std::clamp(pp.n_starts + seed_ops, pp.n_starts, max_bank_k);

    Bank bank = generate_bank(pz, pp, init_k, seed_tmpl, rng);
    std::vector<santa2026::Instruction> prog;
    prog.reserve(nT * 8 + init_k + 32);
    for (int r = bank.n_starts; r < bank.K; ++r) {
        prog.push_back(bank.ops[r]);
    }

    std::vector<uint8_t> solved(nT, 0);
    int n_solved = 0;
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

    const int r0 = pz.registers - 3;
    const int r1 = pz.registers - 2;
    const int r2 = pz.registers - 1;
    const int core_keep = std::min(bank.K, max_bank_k - 2);
    int next_evict = core_keep;

    while (n_solved < nT) {
        if (elapsed() > time_limit_sec) return {};
        idx.build_core(bank);

        int best_ti = -1;
        ExprPlan best_plan;
        best_plan.cost = kInfCost;

        // Pass 1: fast harvest of <= 5 op hits across ALL unsolved targets
        for (int ti = 0; ti < nT; ++ti) {
            if (solved[ti]) continue;
            const int bud = std::min(5, best_plan.cost - 1);
            if (bud < 0) break;
            ExprPlan p = idx.match_target(pp.sorted_targets[ti], r0, r1, r2, 3, bud, true,
                                          pz.registers, cfg.enable_exact_div, &pp.target_divs[ti]);
            if (p.valid && p.cost < best_plan.cost) {
                best_plan = std::move(p);
                best_ti = ti;
                if (best_plan.cost <= 1) break;
            }
        }

        // Pass 2: broader screen on smallest 8 unsolved targets (builds ancestors early!)
        if (best_ti < 0) {
            int checked = 0;
            for (int ti = 0; ti < nT && checked < 8; ++ti) {
                if (solved[ti]) continue;
                ++checked;
                const int bud = std::min(11, best_plan.cost - 1);
                if (bud < 0) break;
                ExprPlan p = idx.match_target(pp.sorted_targets[ti], r0, r1, r2, 3, bud, true,
                                              pz.registers, cfg.enable_exact_div, &pp.target_divs[ti]);
                if (p.valid && p.cost < best_plan.cost) {
                    best_plan = std::move(p);
                    best_ti = ti;
                }
            }
        }

        // Pass 3: fallback solve on smallest unsolved (keep loop blazing fast: only build_extended if needed!)
        if (best_ti < 0) {
            for (int ti = 0; ti < nT; ++ti) {
                if (!solved[ti]) {
                    best_ti = ti;
                    break;
                }
            }
            best_plan = idx.match_target(pp.sorted_targets[best_ti], r0, r1, r2, 3, 12, true,
                                         pz.registers, cfg.enable_exact_div);
            if (!best_plan.valid || best_plan.method == MethodTag::Fallback || best_plan.cost > 12) {
                idx.build_extended(pp.max_t_bits, std::min<std::size_t>(cfg.max_ext_entries, 600000));
                best_plan = idx.match_target(pp.sorted_targets[best_ti], r0, r1, r2, 3, 14, false,
                                             pz.registers, cfg.enable_exact_div);
            }
            if (!best_plan.valid) return {};
        } else if (best_plan.cost >= 8 && n_solved >= nT - 8 && elapsed() < time_limit_sec * 0.65) {
            idx.build_extended(pp.max_t_bits, std::min<std::size_t>(cfg.max_ext_entries, 600000));
            ExprPlan fp = idx.match_target(pp.sorted_targets[best_ti], r0, r1, r2, 3,
                                           best_plan.cost - 1, false, pz.registers,
                                           cfg.enable_exact_div);
            if (fp.valid && fp.cost < best_plan.cost) {
                best_plan = std::move(fp);
            }
        }

        // Choose destination bank register for T* (0 extra ops!)
        int dst_slot = -1;
        if (bank.K < max_bank_k) {
            dst_slot = bank.K++;
        } else if (core_keep < max_bank_k) {
            // Prefer evicting a non-ancestor reg with no future descendants
            dst_slot = next_evict;
            next_evict = core_keep + ((next_evict - core_keep + 1) % (max_bank_k - core_keep));
        } else {
            dst_slot = bank.K - 1;
            if (bank.vals[dst_slot] == 1ULL && dst_slot > 0) --dst_slot;
        }

        if (!best_plan.ops.empty()) {
            // Safe 0-op redirect ONLY when result_reg == ops.back().d (always true for scratch outputs!)
            if (best_plan.result_reg == best_plan.ops.back().d && best_plan.result_reg >= bank.K) {
                best_plan.ops.back().d = dst_slot;
                prog.insert(prog.end(), best_plan.ops.begin(), best_plan.ops.end());
                bank.vals[dst_slot] = pp.sorted_targets[best_ti];
            } else {
                prog.insert(prog.end(), best_plan.ops.begin(), best_plan.ops.end());
            }
        }
        solved[best_ti] = 1;
        ++n_solved;
    }

    prog = strip_dead_instructions(pz, std::move(prog));
    auto vr = santa2026::verify_program(pz, prog, false);
    if (cfg.verbose) {
        std::fprintf(stderr, "  [prog-dbg %s] seed=%d ops=%zu valid=%d err=%s t=%.2fs\n",
                     pz.id.c_str(), seed_ops, prog.size(), vr.valid ? 1 : 0, vr.error.c_str(), elapsed());
    }
    if (!vr.valid) return {};
    return prog;
}

// ---- Phase 3a: Out-of-Order Multi-Stage Rolling 1-Op Bank Pivots (Exact Monotone Split Theorem!) ----
// Given a chain B_0 -> B_1 -> ... -> B_m where each transition is a 1-op bank overwrite (or 0-op
// target promotion!), EVERY target t is emitted at whichever stage s in {0..m} minimizes cost(t, B_s),
// using ONLY scratch registers K..num_regs-1 so bank B_s is never clobbered.
// Total cost = (K - n_starts) + paid_pivots + sum_t min_s cost(t, B_s).
inline bool try_rolling_bank_pivots_v2(
    const santa2026::Puzzle& pz,
    const PuzzleProfile& pp,
    const Bank& bank0,
    const SolveConfig& cfg,
    BigBankV2Index& idx,
    double extra_seconds,
    std::mt19937_64& rng,
    std::vector<santa2026::Instruction>& best_prog,
    int& pivots_out,
    int& promos_out) {
    const int nT = static_cast<int>(pp.sorted_targets.size());
    const int K = bank0.K;
    if (nT < 6 || K < bank0.n_starts + 4 || K > pz.registers - 2 || extra_seconds <= 0.12) {
        return false;
    }

    const auto t_start = std::chrono::steady_clock::now();
    auto elapsed = [&]() -> double {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
    };

    const int avail_scratch = std::min(3, pz.registers - K);
    const int r0 = K;
    const int r1 = K + 1;
    const int r2 = (avail_scratch >= 3) ? (K + 2) : -1;

    // Stage 0: Seed direct solutions on bank0 in fast_mode (apples-to-apples with rolling pivots, ~30ms!)
    idx.build_core(bank0);
    std::vector<ExprPlan> best_sol(nT);
    std::vector<int> best_stage(nT, 0);
    int cur_sum_cost = 0;
    bool built_ext0 = false;
    for (int ti = 0; ti < nT; ++ti) {
        best_sol[ti] = idx.match_target(pp.sorted_targets[ti], r0, r1, r2, avail_scratch, 11,
                                        true, pz.registers, cfg.enable_exact_div, &pp.target_divs[ti]);
        if (!best_sol[ti].valid || best_sol[ti].method == MethodTag::Fallback ||
            best_sol[ti].cost > 11) {
            if (!built_ext0) {
                idx.build_extended(pp.max_t_bits,
                                   std::min<std::size_t>(cfg.max_ext_entries, 900000));
                built_ext0 = true;
            }
            best_sol[ti] = idx.match_target(pp.sorted_targets[ti], r0, r1, r2, avail_scratch, 14,
                                            false, pz.registers, cfg.enable_exact_div);
        }
        if (!best_sol[ti].valid) return false;
        cur_sum_cost += best_sol[ti].cost;
    }

    const int base_total = static_cast<int>(best_prog.size());
    std::vector<Bank> stages = {bank0};
    std::vector<santa2026::Instruction> pivot_ops;  // transition stages[s-1] -> stages[s]
    std::vector<int> promo_target_idx;              // >= 0 if transition s-1 -> s is a 0-op target promotion!
    std::vector<int> promo_victim_reg;              // victim reg overwritten by promoted target

    const int third_cap = std::max(4, (pp.limit_bits - 1) / 3);
    const int band_lo = std::max(4, std::min(pp.max_t_bits / 4 - 2, third_cap - 4));
    const int band_hi = std::min(third_cap, std::max(band_lo + 2, pp.max_t_bits / 4 + 2));
    std::uniform_int_distribution<int> reg_dist(0, K - 1);

    const int kMaxStages = 56;
    const double roll_deadline = extra_seconds * 0.65;
    int consecutive_empty = 0;
    std::vector<uint8_t> target_promoted(nT, 0);

    while (static_cast<int>(stages.size()) < kMaxStages && elapsed() < roll_deadline) {
        const Bank& cur_bank = stages.back();
        const int cur_stage_id = static_cast<int>(stages.size()) - 1;
        std::unordered_set<uint64_t> cur_vals;
        cur_vals.reserve(64);
        for (int r = 0; r < K; ++r) cur_vals.insert(cur_bank.vals[r]);

        int best_net_gain = -1000;
        Bank best_cand_bank{};
        santa2026::Instruction best_piv_inst{'+', 0, 0, 0};
        int best_promo_ti = -1;
        int best_promo_vic = -1;
        std::vector<std::pair<int, ExprPlan>> best_improvements;

        // First: test 0-op target promotion for any unpromoted structural ancestor solved at cur_stage_id!
        for (int ti = 0; ti < nT && elapsed() < roll_deadline; ++ti) {
            if (target_promoted[ti] || best_stage[ti] != cur_stage_id) continue;
            if (!pp.has_close_descendant[ti]) continue;
            const uint64_t tv = pp.sorted_targets[ti];
            if (cur_vals.count(tv)) continue;
            if (best_sol[ti].ops.empty() || best_sol[ti].result_reg < K ||
                best_sol[ti].ops.back().d != best_sol[ti].result_reg) {
                continue;
            }
            // Pick a non-1 victim register
            int vic = reg_dist(rng);
            if (cur_bank.vals[vic] == 1ULL) vic = (vic + 1) % K;
            if (cur_bank.vals[vic] == 1ULL) continue;

            Bank cand_bank = cur_bank;
            cand_bank.vals[vic] = tv;
            idx.build_core(cand_bank);

            int gross_gain = 0;
            std::vector<std::pair<int, ExprPlan>> imps;
            for (int tj = 0; tj < nT; ++tj) {
                if (tj == ti || target_promoted[tj]) continue;
                const int cur_c = best_sol[tj].cost;
                if (cur_c <= 2) continue;
                ExprPlan p = idx.match_target(pp.sorted_targets[tj], r0, r1, r2, avail_scratch,
                                              cur_c - 1, true, pz.registers, cfg.enable_exact_div,
                                              &pp.target_divs[tj]);
                if (p.valid && p.cost < cur_c) {
                    gross_gain += (cur_c - p.cost);
                    imps.emplace_back(tj, std::move(p));
                }
            }
            // Net gain = gross_gain (0 op cost for promotion!)
            if (gross_gain > best_net_gain && gross_gain >= 1) {
                best_net_gain = gross_gain;
                best_cand_bank = cand_bank;
                best_promo_ti = ti;
                best_promo_vic = vic;
                best_improvements = std::move(imps);
            }
        }

        // Second: test a batch of 1-op bank overwrite pivots!
        const int batch_size = 18;
        for (int attempt = 0; attempt < batch_size && best_net_gain < 6; ++attempt) {
            if (elapsed() >= roll_deadline) break;

            int victim = reg_dist(rng);
            if (cur_bank.vals[victim] == 1ULL) continue;

            bool found_piv = false;
            santa2026::Instruction piv{'+', 0, 0, victim};
            uint64_t new_val = 0;
            const bool strict_band = ((attempt % 5) != 4);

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
            idx.build_core(cand_bank);

            int gross_gain = 0;
            std::vector<std::pair<int, ExprPlan>> imps;
            for (int ti = 0; ti < nT; ++ti) {
                if (target_promoted[ti]) continue;  // pinned at its promotion stage!
                const int cur_c = best_sol[ti].cost;
                if (cur_c <= 3) continue;
                ExprPlan p = idx.match_target(pp.sorted_targets[ti], r0, r1, r2, avail_scratch,
                                              cur_c - 1, true, pz.registers, cfg.enable_exact_div,
                                              &pp.target_divs[ti]);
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
                best_promo_ti = -1;
                best_promo_vic = -1;
                best_improvements = std::move(imps);
                if (best_net_gain >= 5 || (attempt >= 5 && best_net_gain >= 3)) break;
            }
        }

        if (best_net_gain >= 1 || (best_net_gain == 0 && best_promo_ti < 0 && consecutive_empty < 2)) {
            consecutive_empty = (best_net_gain >= 1) ? 0 : (consecutive_empty + 1);
            const int new_stage_id = static_cast<int>(stages.size());
            stages.push_back(best_cand_bank);
            pivot_ops.push_back(best_piv_inst);
            promo_target_idx.push_back(best_promo_ti);
            promo_victim_reg.push_back(best_promo_vic);
            if (best_promo_ti >= 0) {
                target_promoted[best_promo_ti] = 1;
            }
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

    // Trim trailing stages with no assigned targets (respecting pinned promotions)
    int last_used_stage = 0;
    for (int ti = 0; ti < nT; ++ti) {
        if (best_stage[ti] > last_used_stage) last_used_stage = best_stage[ti];
    }

    // Final Full-Mode Refinement Sweep on Stage 0 + top 2 later stages for remaining expensive targets!
    if (elapsed() < extra_seconds * 0.92) {
        const int refine_thresh = (pp.max_t_bits >= 52) ? 9 : ((pp.max_t_bits >= 42) ? 7 : 6);
        std::vector<int> hard_targets;
        for (int ti = 0; ti < nT; ++ti) {
            if (!target_promoted[ti] && best_sol[ti].cost >= refine_thresh) {
                hard_targets.push_back(ti);
            }
        }
        std::sort(hard_targets.begin(), hard_targets.end(),
                  [&](int a, int b) { return best_sol[a].cost > best_sol[b].cost; });
        if (!hard_targets.empty()) {
            std::vector<int> check_stages;
            check_stages.push_back(last_used_stage);
            if (last_used_stage >= 2) check_stages.push_back(last_used_stage / 2);
            if (last_used_stage >= 1) check_stages.push_back(0);
            for (int s : check_stages) {
                if (elapsed() >= extra_seconds * 0.92) break;
                idx.build_core(stages[s]);
                idx.build_extended(pp.max_t_bits,
                                   std::min<std::size_t>(cfg.max_ext_entries, 1000000));
                for (int ti : hard_targets) {
                    if (elapsed() >= extra_seconds * 0.95) break;
                    const int cur_c = best_sol[ti].cost;
                    if (cur_c <= 4) continue;
                    ExprPlan p = idx.match_target(pp.sorted_targets[ti], r0, r1, r2, avail_scratch,
                                                  cur_c - 1, false, pz.registers,
                                                  cfg.enable_exact_div, &pp.target_divs[ti]);
                    if (p.valid && p.cost < cur_c) {
                        cur_sum_cost -= (cur_c - p.cost);
                        best_sol[ti] = std::move(p);
                        best_stage[ti] = s;
                    }
                }
            }
        }
    }

    // Assemble the verified multi-stage rolling bank program!
    std::vector<santa2026::Instruction> prog;
    prog.reserve((K - bank0.n_starts) + last_used_stage + cur_sum_cost + 32);
    for (int r = bank0.n_starts; r < K; ++r) {
        prog.push_back(bank0.ops[r]);
    }

    int n_piv = 0, n_prom = 0;
    for (int s = 0; s <= last_used_stage; ++s) {
        if (s > 0) {
            const int pti = promo_target_idx[s - 1];
            if (pti >= 0) {
                // Target pti was emitted at end of stage s-1 directly into promo_victim_reg[s-1]!
                ++n_prom;
            } else {
                prog.push_back(pivot_ops[s - 1]);
                ++n_piv;
            }
        }

        const int next_pti = (s < last_used_stage) ? promo_target_idx[s] : -1;
        const int next_pvic = (s < last_used_stage) ? promo_victim_reg[s] : -1;

        std::vector<int> stage_targets;
        for (int ti = 0; ti < nT; ++ti) {
            if (best_stage[ti] == s && ti != next_pti) stage_targets.push_back(ti);
        }

        // Optional intra-stage chaining (strictly monotone!) when >= 2 targets and 3+ scratch regs
        if (stage_targets.size() >= 2 && K <= pz.registers - 3) {
            idx.build_core(stages[s]);
            const int c_anchor = K;
            const int c_r0 = K + 1;
            const int c_r1 = K + 2;
            const int c_r2 = (K <= pz.registers - 4) ? (K + 3) : -1;
            const int c_sc = (c_r2 >= 0) ? 3 : 2;
            bool has_prev = false;
            uint64_t prev_val = 0;
            int prev_reg = -1;
            for (int ti : stage_targets) {
                const uint64_t T = pp.sorted_targets[ti];
                if (has_prev && prev_reg >= 0 && T > prev_val && best_sol[ti].cost >= 2) {
                    const uint64_t delta = T - prev_val;
                    ExprPlan dp = idx.match_target(delta, c_r0, c_r1, c_r2, c_sc,
                                                   best_sol[ti].cost - 2, true, pz.registers,
                                                   false);
                    if (dp.valid && dp.cost + 1 < best_sol[ti].cost) {
                        std::vector<santa2026::Instruction> cops = std::move(dp.ops);
                        cops.push_back(
                            santa2026::Instruction{'+', prev_reg, dp.result_reg, c_anchor});
                        if (check_plan_exec(stages[s], cops, c_anchor, T, pz.registers, prev_reg,
                                            prev_val)) {
                            best_sol[ti].ops = std::move(cops);
                            best_sol[ti].result_reg = c_anchor;
                            best_sol[ti].cost = static_cast<int>(best_sol[ti].ops.size());
                        }
                    }
                }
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

        // Emit the promoted target LAST in stage s, redirecting its final dst into next_pvic (0 extra ops!)
        if (next_pti >= 0) {
            auto pops = best_sol[next_pti].ops;
            pops.back().d = next_pvic;
            prog.insert(prog.end(), pops.begin(), pops.end());
        }
    }

    prog = strip_dead_instructions(pz, std::move(prog));
    auto vr = santa2026::verify_program(pz, prog, false);
    if (cfg.verbose) {
        std::fprintf(stderr, "  [roll-dbg %s] stages=%zu last=%d piv=%d prom=%d sum=%d prog=%zu base=%d valid=%d err=%s t=%.2fs\n",
                     pz.id.c_str(), stages.size(), last_used_stage, n_piv, n_prom, cur_sum_cost, prog.size(),
                     base_total, vr.valid ? 1 : 0, vr.error.c_str(), elapsed());
    }
    if (vr.valid && (best_prog.empty() || static_cast<int>(prog.size()) < base_total)) {
        best_prog = std::move(prog);
        pivots_out = n_piv;
        promos_out = n_prom;
        return true;
    }
    return false;
}

// ---- Phase 3b: In-Order Dynamic Bank Co-Optimization (0-Op Promotion + Chained Suffix Pivots) ----
inline bool try_dynamic_bank_polish(
    const santa2026::Puzzle& pz,
    const PuzzleProfile& pp,
    const Bank& init_bank,
    const EvalResult& init_ev,
    const SolveConfig& cfg,
    double extra_seconds,
    std::mt19937_64& /*rng*/,
    std::vector<santa2026::Instruction>& best_prog,
    int& promotions_out,
    int& pivots_out) {
    const auto t0 = std::chrono::steady_clock::now();
    auto elapsed = [&]() -> double {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    };

    const int nT = static_cast<int>(pp.sorted_targets.size());
    if (nT < 4 || extra_seconds <= 0.12) return false;

    const int K = init_bank.K;
    int r_cur = -1, r0 = -1, r1 = -1, r2 = -1, avail_scratch = 2;
    assign_scratch_regs(K, pz.registers, cfg.enable_chaining, r_cur, r0, r1, r2, avail_scratch);

    Bank cur_bank = init_bank;
    std::vector<TargetSolution> cur_sols = init_ev.sols;

    std::vector<santa2026::Instruction> prog;
    prog.reserve(init_ev.total_ops + 32);
    for (int r = cur_bank.n_starts; r < K; ++r) {
        prog.push_back(cur_bank.ops[r]);
    }

    BigBankV2Index idx;
    int prev_reg = -1;
    int promotions = 0;
    int pivots = 0;

    auto count_suffix_reg_reads = [&](int from_ti) -> std::array<int, 48> {
        std::array<int, 48> cnt{};
        for (int k = from_ti; k < nT; ++k) {
            for (const auto& ins : cur_sols[k].ops) {
                if (ins.i < K) ++cnt[ins.i];
                if (ins.j < K) ++cnt[ins.j];
            }
        }
        return cnt;
    };

    const int base_total = static_cast<int>(best_prog.size());
    std::uniform_int_distribution<int> reg_dist(0, K - 1);

    for (int ti = 0; ti < nT; ++ti) {
        const uint64_t T = pp.sorted_targets[ti];

        // 0-Op Online Target Promotion (prioritize true structural ancestors!)
        bool promoted = false;
        const bool is_ancestor = (pp.has_close_descendant[ti] != 0);
        if (ti + 1 < nT && !cur_sols[ti].ops.empty() && cur_sols[ti].result_reg >= K &&
            cur_sols[ti].ops.back().d == cur_sols[ti].result_reg && promotions < 16 &&
            elapsed() < extra_seconds * 0.90) {
            bool already_in_bank = false;
            for (int r = 0; r < K; ++r) {
                if (cur_bank.vals[r] == T) {
                    already_in_bank = true;
                    break;
                }
            }
            if (!already_in_bank) {
                auto reads = count_suffix_reg_reads(ti + 1);
                int vic = -1;
                int min_reads = std::numeric_limits<int>::max();
                for (int r = 0; r < K; ++r) {
                    if (cur_bank.vals[r] == 1ULL || r == prev_reg) continue;
                    if (reads[r] < min_reads) {
                        min_reads = reads[r];
                        vic = r;
                    }
                }
                if (vic >= 0 && (is_ancestor || min_reads <= 1)) {
                    int cur_rem_sum = 0;
                    for (int k = ti + 1; k < nT; ++k) cur_rem_sum += cur_sols[k].cost;
                    idx.build_core(cur_bank);
                    int cur_fast_rem = 0;
                    {
                        bool hp = true;
                        uint64_t pv = T;
                        int pr = cur_sols[ti].result_reg;
                        for (int k = ti + 1; k < nT; ++k) {
                            auto s = solve_one_target(idx, pp.sorted_targets[k], hp, pv, pr, r_cur,
                                                      r0, r1, r2, avail_scratch, pz.registers, true,
                                                      cfg.enable_exact_div, &pp.target_divs[k]);
                            cur_fast_rem += s.cost;
                            hp = (s.result_reg >= 0);
                            pv = pp.sorted_targets[k];
                            pr = s.result_reg;
                        }
                    }

                    Bank cand = cur_bank;
                    cand.vals[vic] = T;
                    idx.build_core(cand);

                    int fast_rem_sum = 0;
                    bool hp = true;
                    uint64_t pv = T;
                    int pr = vic;
                    for (int k = ti + 1; k < nT; ++k) {
                        auto s = solve_one_target(idx, pp.sorted_targets[k], hp, pv, pr, r_cur, r0,
                                                  r1, r2, avail_scratch, pz.registers, true,
                                                  cfg.enable_exact_div, &pp.target_divs[k]);
                        fast_rem_sum += s.cost;
                        hp = (s.result_reg >= 0);
                        pv = pp.sorted_targets[k];
                        pr = s.result_reg;
                        if (!is_ancestor && fast_rem_sum >= cur_fast_rem) break;
                    }

                    if (is_ancestor || fast_rem_sum < cur_fast_rem) {
                        idx.build_extended(pp.max_t_bits, cfg.max_ext_entries);
                        std::vector<TargetSolution> nb_sols(nT - (ti + 1));
                        int exact_rem_sum = 0;
                        hp = true;
                        pv = T;
                        pr = vic;
                        for (int k = ti + 1; k < nT; ++k) {
                            nb_sols[k - (ti + 1)] = solve_one_target(
                                idx, pp.sorted_targets[k], hp, pv, pr, r_cur, r0, r1, r2,
                                avail_scratch, pz.registers, false, cfg.enable_exact_div,
                                &pp.target_divs[k]);
                            exact_rem_sum += nb_sols[k - (ti + 1)].cost;
                            hp = (nb_sols[k - (ti + 1)].result_reg >= 0);
                            pv = pp.sorted_targets[k];
                            pr = nb_sols[k - (ti + 1)].result_reg;
                        }
                        if (exact_rem_sum < cur_rem_sum) {
                            cur_sols[ti].ops.back().d = vic;
                            cur_sols[ti].result_reg = vic;
                            prog.insert(prog.end(), cur_sols[ti].ops.begin(),
                                        cur_sols[ti].ops.end());
                            cur_bank = cand;
                            for (int k = ti + 1; k < nT; ++k) {
                                cur_sols[k] = std::move(nb_sols[k - (ti + 1)]);
                            }
                            prev_reg = vic;
                            ++promotions;
                            promoted = true;
                        }
                    }
                }
            }
        }

        // 0-Op Intermediate Value Harvesting: reuse a 10..30b intermediate value computed by cur_sols[ti]
        // by redirecting its dst into a dead/single-use bank register (0 EXTRA OPS!)
        if (!promoted && ti + 3 < nT && cur_sols[ti].ops.size() >= 2 && promotions < 16 &&
            elapsed() < extra_seconds * 0.85) {
            // Replay cur_sols[ti].ops to record intermediate values
            std::array<uint64_t, 48> sim{};
            for (int r = 0; r < K; ++r) sim[r] = cur_bank.vals[r];
            if (prev_reg >= K && ti > 0) sim[prev_reg] = pp.sorted_targets[ti - 1];
            const auto& ops_t = cur_sols[ti].ops;
            const int n_ops_t = static_cast<int>(ops_t.size());
            const int hi_bw = std::min(pp.limit_bits - 1, pp.max_t_bits / 2 + 3);
            std::vector<std::pair<int, uint64_t>> cand_steps;
            bool sim_ok = true;
            for (int s = 0; s < n_ops_t; ++s) {
                const auto& ins = ops_t[s];
                uint64_t a = sim[ins.i], b = sim[ins.j];
                uint64_t v = 0;
                if (ins.op == '+') v = a + b;
                else if (ins.op == '-') { if (a <= b) { sim_ok = false; break; } v = a - b; }
                else if (ins.op == '*') v = a * b;
                else { if (b == 0 || (a % b) != 0) { sim_ok = false; break; } v = a / b; }
                sim[ins.d] = v;
                if (s + 1 < n_ops_t && ins.d >= K && v >= 64) {
                    int bw = static_cast<int>(std::bit_width(v));
                    if (bw >= 8 && bw <= hi_bw) {
                        bool dup = false;
                        for (int r = 0; r < K; ++r) {
                            if (cur_bank.vals[r] == v) { dup = true; break; }
                        }
                        if (!dup) cand_steps.emplace_back(s, v);
                    }
                }
            }
            if (sim_ok && !cand_steps.empty()) {
                auto reads = count_suffix_reg_reads(ti + 1);
                // Try at most 1 best-band intermediate value per target
                std::sort(cand_steps.begin(), cand_steps.end(), [&](const auto& x, const auto& y) {
                    int bx = static_cast<int>(std::bit_width(x.second));
                    int by = static_cast<int>(std::bit_width(y.second));
                    return std::abs(bx - pp.max_t_bits / 4) < std::abs(by - pp.max_t_bits / 4);
                });
                const int step = cand_steps[0].first;
                const uint64_t iv = cand_steps[0].second;
                const int old_d = ops_t[step].d;
                // Find a dead/single-use bank register NOT read in ops_t[step .. end-1]
                std::array<uint8_t, 48> read_later{};
                for (int s = step; s < n_ops_t; ++s) {
                    if (ops_t[s].i < K) read_later[ops_t[s].i] = 1;
                    if (ops_t[s].j < K) read_later[ops_t[s].j] = 1;
                }
                int vic = -1;
                int min_reads = 4;  // evict dead or low-read (<=3) bank regs; verified strictly!
                for (int r = 0; r < K; ++r) {
                    if (cur_bank.vals[r] == 1ULL || r == prev_reg || read_later[r]) continue;
                    if (reads[r] < min_reads) {
                        min_reads = reads[r];
                        vic = r;
                    }
                }
                if (vic >= 0) {
                    auto mod_ops = ops_t;
                    mod_ops[step].d = vic;
                    int mod_res = cur_sols[ti].result_reg;
                    bool redefined = false;
                    for (int s = step + 1; s < n_ops_t; ++s) {
                        if (mod_ops[s].i == old_d) mod_ops[s].i = vic;
                        if (mod_ops[s].j == old_d) mod_ops[s].j = vic;
                        if (mod_ops[s].d == old_d) { redefined = true; break; }
                    }
                    if (!redefined && mod_res == old_d) mod_res = vic;
                    const uint64_t prev_v_arg = (ti > 0) ? pp.sorted_targets[ti - 1] : 0ULL;
                    if (check_plan_exec(cur_bank, mod_ops, mod_res, T, pz.registers,
                                        (prev_reg >= K) ? prev_reg : -1, prev_v_arg)) {
                        int cur_rem_sum = 0;
                        for (int k = ti + 1; k < nT; ++k) cur_rem_sum += cur_sols[k].cost;
                        idx.build_core(cur_bank);
                        int cur_fast_rem = 0;
                        {
                            bool hp = true;
                            uint64_t pv = T;
                            int pr = mod_res;
                            for (int k = ti + 1; k < nT; ++k) {
                                auto s = solve_one_target(idx, pp.sorted_targets[k], hp, pv, pr,
                                                          r_cur, r0, r1, r2, avail_scratch,
                                                          pz.registers, true, cfg.enable_exact_div,
                                                          &pp.target_divs[k]);
                                cur_fast_rem += s.cost;
                                hp = (s.result_reg >= 0);
                                pv = pp.sorted_targets[k];
                                pr = s.result_reg;
                            }
                        }
                        Bank cand = cur_bank;
                        cand.vals[vic] = iv;
                        idx.build_core(cand);
                        int fast_rem_sum = 0;
                        bool hp = true;
                        uint64_t pv = T;
                        int pr = mod_res;
                        for (int k = ti + 1; k < nT; ++k) {
                            auto s = solve_one_target(idx, pp.sorted_targets[k], hp, pv, pr, r_cur,
                                                      r0, r1, r2, avail_scratch, pz.registers, true,
                                                      cfg.enable_exact_div, &pp.target_divs[k]);
                            fast_rem_sum += s.cost;
                            hp = (s.result_reg >= 0);
                            pv = pp.sorted_targets[k];
                            pr = s.result_reg;
                            if (fast_rem_sum >= cur_fast_rem) break;
                        }
                        if (fast_rem_sum < cur_fast_rem) {
                            idx.build_extended(pp.max_t_bits, cfg.max_ext_entries);
                            std::vector<TargetSolution> nb_sols(nT - (ti + 1));
                            int exact_rem_sum = 0;
                            hp = true;
                            pv = T;
                            pr = mod_res;
                            for (int k = ti + 1; k < nT; ++k) {
                                nb_sols[k - (ti + 1)] = solve_one_target(
                                    idx, pp.sorted_targets[k], hp, pv, pr, r_cur, r0, r1, r2,
                                    avail_scratch, pz.registers, false, cfg.enable_exact_div,
                                    &pp.target_divs[k]);
                                exact_rem_sum += nb_sols[k - (ti + 1)].cost;
                                hp = (nb_sols[k - (ti + 1)].result_reg >= 0);
                                pv = pp.sorted_targets[k];
                                pr = nb_sols[k - (ti + 1)].result_reg;
                            }
                            if (exact_rem_sum < cur_rem_sum) {
                                prog.insert(prog.end(), mod_ops.begin(), mod_ops.end());
                                cur_bank = cand;
                                for (int k = ti + 1; k < nT; ++k) {
                                    cur_sols[k] = std::move(nb_sols[k - (ti + 1)]);
                                }
                                prev_reg = mod_res;
                                ++promotions;
                                promoted = true;
                            }
                        }
                    }
                }
            }
        }

        if (!promoted) {
            prog.insert(prog.end(), cur_sols[ti].ops.begin(), cur_sols[ti].ops.end());
            prev_reg = cur_sols[ti].result_reg;
        }
    }

    (void)reg_dist;
    if (promotions == 0 && pivots == 0) return false;
    prog = strip_dead_instructions(pz, std::move(prog));
    auto vr = santa2026::verify_program(pz, prog, false);
    if (vr.valid && static_cast<int>(prog.size()) < base_total) {
        best_prog = std::move(prog);
        promotions_out = promotions;
        pivots_out = pivots;
        return true;
    }
    return false;
}

// ---- Main Per-Puzzle BigBank-v2.2 Solver ----
inline std::vector<santa2026::Instruction> solve_puzzle_bigbank_v2(
    const santa2026::Puzzle& pz,
    const SolveConfig& cfg,
    SolveStats* stats_out = nullptr) {
    const auto t0 = std::chrono::steady_clock::now();
    auto elapsed = [&]() -> double {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    };

    const PuzzleProfile pp = analyze_puzzle(pz);
    std::mt19937_64 rng(cfg.seed ^ splitmix64(std::hash<std::string>{}(pz.id)));
    BigBankV2Index idx;

    // For chained evaluation, K <= 44 leaves anchor + 3 scratch regs; direct rolling uses up to 45!
    const int k_max_chain = std::min(std::min(cfg.max_k_cap, 44), pz.registers - 4);
    const int k_max_direct = std::min(std::min(cfg.max_k_cap, 45), pz.registers - 3);
    std::vector<int> k_cands;
    if (pp.n_targets <= 8) {
        k_cands = {pp.n_starts + 4, pp.n_starts + 7, pp.n_starts + 10, pp.n_starts + 14};
    } else if (pp.n_targets <= 14) {
        k_cands = {pp.n_starts + 8, pp.n_starts + 12, pp.n_starts + 16, pp.n_starts + 22};
    } else if (pp.max_t_bits <= 42) {
        k_cands = {42, 38, 44, 34};
    } else {
        k_cands = {44, 42, 40, 38};
    }
    {
        std::vector<int> dedup;
        for (int k : k_cands) {
            k = std::clamp(k, pp.n_starts + 2, std::max(pp.n_starts + 2, k_max_chain));
            if (std::find(dedup.begin(), dedup.end(), k) == dedup.end()) dedup.push_back(k);
        }
        k_cands = std::move(dedup);
    }

    std::array<BankTemplate, 8> templates{};
    if (pp.narrow_band) {
        templates = {
            BankTemplate::PureQuarter,
            BankTemplate::PureGapQuarter,
            BankTemplate::QuarterCore,
            BankTemplate::GapQuarterCore,
            BankTemplate::SubThirdMaxD2,
            BankTemplate::DenseDualZone,
            BankTemplate::HeavyMultiAnchor,
            BankTemplate::WideMixed,
        };
    } else {
        templates = {
            BankTemplate::WideMixed,
            BankTemplate::PureQuarter,
            BankTemplate::QuarterCore,
            BankTemplate::DenseDualZone,
            BankTemplate::HeavyMultiAnchor,
            BankTemplate::SubThirdMaxD2,
            BankTemplate::PureGapQuarter,
            BankTemplate::GapQuarterCore,
        };
    }

    struct TopBank {
        Bank bank{};
        BankTemplate tmpl = BankTemplate::PureQuarter;
        int total_ops = kInfCost;
        int n_le7 = 0;
        std::size_t u2_sz = 0;
    };
    std::vector<TopBank> top_banks;
    auto record_top = [&](const Bank& b, BankTemplate tmpl, const EvalResult& ev,
                          std::size_t u2_sz) {
        for (const auto& tb : top_banks) {
            if (tb.bank.K == b.K && tb.u2_sz == u2_sz && tb.total_ops == ev.total_ops) return;
        }
        top_banks.push_back(TopBank{b, tmpl, ev.total_ops, ev.n_le7, u2_sz});
        std::sort(top_banks.begin(), top_banks.end(), [](const TopBank& a, const TopBank& b) {
            if (a.total_ops != b.total_ops) return a.total_ops < b.total_ops;
            if (a.n_le7 != b.n_le7) return a.n_le7 > b.n_le7;
            return a.u2_sz > b.u2_sz;
        });
        if (top_banks.size() > 3) top_banks.resize(3);
    };

    Bank best_bank{};
    EvalResult best_ev{};
    BankTemplate best_tmpl = templates[0];
    std::size_t best_u2_sz = 0;
    int total_evals = 0;

    // ---- Phase 0: Multi-Template & Multi-K Fast Screening (~14% budget) ----
    const double screen_deadline = std::min(cfg.seconds_budget * 0.14, 2.0);
    for (int round = 0; round < 2; ++round) {
        for (int K : k_cands) {
            for (BankTemplate tmpl : templates) {
                if (total_evals >= 4 && elapsed() >= screen_deadline) break;
                Bank b = generate_bank(pz, pp, K, tmpl, rng);
                idx.build_core(b);
                EvalResult ev = evaluate_bank(idx, pp.sorted_targets, pz.registers,
                                              cfg.enable_chaining, true, cfg.enable_exact_div,
                                              &pp.target_divs);
                ++total_evals;
                record_top(b, tmpl, ev, idx.u2_count);

                if (ev.total_ops < best_ev.total_ops ||
                    (ev.total_ops == best_ev.total_ops &&
                     (ev.n_le7 > best_ev.n_le7 ||
                      (ev.n_le7 == best_ev.n_le7 && idx.u2_count > best_u2_sz)))) {
                    best_bank = b;
                    best_ev = std::move(ev);
                    best_tmpl = tmpl;
                    best_u2_sz = idx.u2_count;
                }
            }
            if (round > 0 && elapsed() >= screen_deadline) break;
        }
        if (elapsed() >= screen_deadline) break;
    }

    // ---- Phase 1: Adaptive-K Bank SA with Low-Ref Leaf Selection (~20% budget) ----
    const double sa_frac = (pp.n_targets <= 14) ? 0.55 : 0.34;
    const double sa_deadline =
        cfg.enable_dynamic_bank ? cfg.seconds_budget * sa_frac : cfg.seconds_budget * 0.72;
    Bank cur_bank = best_bank;
    EvalResult cur_ev = best_ev;
    BankTemplate cur_tmpl = best_tmpl;
    std::uniform_real_distribution<double> u01(0.0, 1.0);

    while (elapsed() < sa_deadline) {
        const double progress = std::clamp(
            (elapsed() - screen_deadline) / std::max(0.05, sa_deadline - screen_deadline), 0.0,
            1.0);
        const double temp = 0.85 * (1.0 - progress) + 0.05;

        Bank cand = cur_bank;
        auto ch = bank_internal_children(cand);

        std::vector<int> leaves;
        for (int r = cand.n_starts; r < cand.K; ++r) {
            if (ch[r] == 0 && cand.vals[r] != 1ULL) leaves.push_back(r);
        }
        if (leaves.empty()) break;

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
        for (int r = 0; r < cand.K; ++r) used.insert(cand.vals[r]);

        const double roll = u01(rng);
        bool mutated = false;

        if (roll < 0.10 && cand.K > cand.n_starts + 4) {
            // Shrink K by removing a low-ref leaf
            int r_drop = pick_low_ref_leaf();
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
        } else if (roll < 0.22 && cand.K < k_max_chain) {
            // Grow K by adding a new leaf
            auto [lo_bw, hi_bw] =
                desired_bit_band(cur_tmpl, pp, cand.K, cand.n_starts, cand.K + 1);
            auto cands = collect_bank_candidates(cand, cand.K, used, lo_bw, hi_bw, rng, false);
            if (!cands.empty()) {
                const auto& chosen = cands[rng() % cands.size()];
                int nr = cand.K;
                cand.vals[nr] = chosen.val;
                cand.ops[nr] = santa2026::Instruction{chosen.op, chosen.i, chosen.j, nr};
                cand.K = nr + 1;
                mutated = true;
            }
        } else {
            // Replace 1 leaf (or 2 leaves with 20% prob)
            const int n_rep = (roll > 0.80 && leaves.size() >= 2) ? 2 : 1;
            for (int rep = 0; rep < n_rep; ++rep) {
                int slot = pick_low_ref_leaf();
                used.erase(cand.vals[slot]);
                BankTemplate bt = (u01(rng) < 0.70) ? cur_tmpl : templates[rng() % templates.size()];
                auto [lo_bw, hi_bw] = desired_bit_band(bt, pp, slot, cand.n_starts, cand.K);
                auto cands = collect_bank_candidates(cand, slot, used, lo_bw, hi_bw, rng, false);
                if (cands.empty()) {
                    cands = collect_bank_candidates(cand, slot, used, 1, pp.limit_bits - 1, rng, false);
                }
                if (!cands.empty()) {
                    const auto& chosen = cands[rng() % cands.size()];
                    cand.vals[slot] = chosen.val;
                    cand.ops[slot] = santa2026::Instruction{chosen.op, chosen.i, chosen.j, slot};
                    used.insert(chosen.val);
                    mutated = true;
                } else {
                    used.insert(cand.vals[slot]);
                }
            }
        }

        if (!mutated || !cand.validate()) continue;

        idx.build_core(cand);
        EvalResult ev = evaluate_bank(idx, pp.sorted_targets, pz.registers, cfg.enable_chaining,
                                      true, cfg.enable_exact_div, &pp.target_divs);
        ++total_evals;

        const int delta = ev.total_ops - cur_ev.total_ops;
        bool accept = false;
        if (delta < 0) {
            accept = true;
        } else if (delta == 0 && (ev.n_le7 >= cur_ev.n_le7 || u01(rng) < 0.30)) {
            accept = true;
        } else if (delta > 0 && u01(rng) < std::exp(-static_cast<double>(delta) / temp)) {
            accept = true;
        }

        if (accept) {
            cur_bank = cand;
            cur_ev = ev;
        }
        if (ev.total_ops < best_ev.total_ops ||
            (ev.total_ops == best_ev.total_ops &&
             (ev.n_le7 > best_ev.n_le7 ||
              (ev.n_le7 == best_ev.n_le7 && idx.u2_count > best_u2_sz)))) {
            best_bank = cand;
            best_ev = ev;
            best_u2_sz = idx.u2_count;
            record_top(cand, cur_tmpl, ev, idx.u2_count);
        }
    }

    // ---- Phase 2: Full-Mode Deep Evaluation on Top Banks (up to 2 finalists) ----
    std::vector<Bank> finalists;
    finalists.push_back(best_bank);
    for (const auto& tb : top_banks) {
        if (finalists.size() >= 2) break;
        bool dup = false;
        for (const auto& f : finalists) {
            if (f.K == tb.bank.K && f.vals[f.K - 1] == tb.bank.vals[tb.bank.K - 1] &&
                f.vals[f.K / 2] == tb.bank.vals[tb.bank.K / 2]) {
                dup = true;
                break;
            }
        }
        if (!dup) finalists.push_back(tb.bank);
    }

    Bank win_bank = best_bank;
    EvalResult win_ev{};
    std::vector<santa2026::Instruction> best_prog;
    std::size_t win_u2 = 0, win_ext = 0;

    for (std::size_t fi = 0; fi < finalists.size(); ++fi) {
        if (fi > 0 && elapsed() > cfg.seconds_budget * 0.50) break;
        const Bank& fb = finalists[fi];
        idx.build_core(fb);
        idx.build_extended(pp.max_t_bits, cfg.max_ext_entries);
        EvalResult fev = evaluate_bank(idx, pp.sorted_targets, pz.registers, cfg.enable_chaining,
                                       false, cfg.enable_exact_div, &pp.target_divs);
        auto fprog = emit_full_program(pz, fb, fev);
        auto vr = santa2026::verify_program(pz, fprog, false);
        if (vr.valid &&
            (best_prog.empty() ||
             static_cast<int>(fprog.size()) < static_cast<int>(best_prog.size()))) {
            best_prog = std::move(fprog);
            win_bank = fb;
            win_ev = std::move(fev);
            win_u2 = idx.u2_count;
            win_ext = idx.ext_count;
        }
    }

    // ---- Phase 2b: Progressive Target-Into-Bank v2 (for wide-band / mixed puzzles!) ----
    if (!pp.narrow_band && pp.n_targets >= 6 && elapsed() < cfg.seconds_budget * 0.78) {
        const double prog_budget = std::min(2.4, std::max(0.5, cfg.seconds_budget * 0.24));
        const std::array<int, 2> seed_sizes = {
            (pp.max_t_bits <= 35) ? 8 : 12,
            (pp.max_t_bits <= 35) ? 14 : 20,
        };
        for (int si = 0; si < 2; ++si) {
            if (elapsed() >= cfg.seconds_budget * 0.80 && !best_prog.empty()) break;
            auto p_cand = solve_progressive_target_bank_v2(
                pz, pp, seed_sizes[si], BankTemplate::WideMixed, cfg, idx, rng,
                prog_budget * 0.5 + 0.15);
            if (!p_cand.empty() &&
                (best_prog.empty() || p_cand.size() < best_prog.size())) {
                best_prog = std::move(p_cand);
            }
        }
    }

    // ---- Phase 3: Out-of-Order Rolling 1-Op Bank Pivots + In-Order Dynamic Promotions ----
    int dyn_gain = 0;
    int promos = 0;
    int pivs = 0;
    const double rem_sec = cfg.seconds_budget - elapsed();
    if (cfg.enable_dynamic_bank && !best_prog.empty() && rem_sec > 0.15) {
        const int before = static_cast<int>(best_prog.size());

        // Phase 3a: In-Order Dynamic Target & 0-Op Intermediate Value Promotion polish FIRST!
        int d_prom = 0, d_piv = 0;
        if (try_dynamic_bank_polish(pz, pp, win_bank, win_ev, cfg, rem_sec * 0.55, rng, best_prog,
                                    d_prom, d_piv)) {
            promos += d_prom;
            pivs += d_piv;
        }

        // Phase 3b: Out-of-Order Multi-Stage Rolling 1-Op Bank Pivots (Exact Monotone Split Theorem!)
        const double rem2 = cfg.seconds_budget - elapsed();
        (void)k_max_direct;
        if (rem2 > 0.25) {
            int r_piv = 0, r_prom = 0;
            if (try_rolling_bank_pivots_v2(pz, pp, win_bank, cfg, idx, rem2 * 0.90, rng, best_prog,
                                           r_piv, r_prom)) {
                pivs += r_piv;
                promos += r_prom;
            }
        }

        dyn_gain = before - static_cast<int>(best_prog.size());
    }

    if (stats_out) {
        stats_out->best_ops = static_cast<int>(best_prog.size());
        stats_out->bank_K = win_bank.K;
        stats_out->active_bank_ops = win_ev.bank_ops;
        stats_out->best_u2_size = win_u2;
        stats_out->best_ext_size = win_ext;
        stats_out->bank_evals = total_evals;
        stats_out->dynamic_gain = dyn_gain;
        stats_out->promotions = promos;
        stats_out->pivots = pivs;
        stats_out->elapsed_sec = elapsed();
        stats_out->method_counts = win_ev.method_counts;
    }

    return best_prog;
}

}  // namespace bbv2
