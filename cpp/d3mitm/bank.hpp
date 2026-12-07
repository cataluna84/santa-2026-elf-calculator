#pragma once

// Clean-room multi-scale algebraically diverse Bank Builder for D3-MITM.

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <random>
#include <unordered_set>
#include <vector>

#include "verifier.hpp"

namespace d3mitm {

using i128 = __int128;
using u128 = unsigned __int128;

inline int bit_len(uint64_t x) noexcept {
    return x == 0 ? 0 : (64 - std::countl_zero(x));
}

struct BankPlan {
    int num_starts = 0;
    std::vector<uint64_t> vals;                       // size K <= 46
    std::vector<santa2026::Instruction> build_ops;    // size K - num_starts
    // For each bank reg r >= num_starts, build_ops[r - num_starts] defines reg r.
};

enum class BankProfile {
    Auto = 0,
    HalfScale = 1,      // 72% at ~0.22..0.28*B, 28% at ~0.46..0.53*B
    HalfScalePure = 2,  // 90% at ~0.18..0.275*B (strongest D3 peak at B/2 for Factor + 9E!)
    UltraPure = 9,      // 100% <= 0.265*B (ZERO B/2 overflowers -> maximum |D3| packed into B/2!)
    HalfScaleDelta = 3, // Tuned to (B - 4.5) bits for sequential-target delta gaps
    FactPeak = 4,       // Tightly concentrated 72% at B/4 + 16% at B/2 (maximizes Fact-sh4 + 9Q4!)
    HalfCore = 5,       // Dual peak: 50% at B/4 + 38% at B/2 (maximizes 9Q4, 8A-qr, 8E/9E, Fact-sh4!)
    Balanced = 6,       // Spread across [small, mid, high] bands
    Concentrated = 7,   // Tighter band around B/3
    LowMidHeavy = 8,    // Multi-cluster for hybrid reach
};

inline const char* profile_name(BankProfile p) {
    switch (p) {
        case BankProfile::Auto: return "auto";
        case BankProfile::HalfScale: return "half_scale";
        case BankProfile::HalfScalePure: return "half_pure";
        case BankProfile::UltraPure: return "ultra_pure";
        case BankProfile::HalfScaleDelta: return "half_delta";
        case BankProfile::FactPeak: return "fact_peak";
        case BankProfile::HalfCore: return "half_core";
        case BankProfile::Balanced: return "balanced";
        case BankProfile::Concentrated: return "concentrated";
        case BankProfile::LowMidHeavy: return "low_mid_heavy";
    }
    return "unknown";
}

// Compute desired target bit-lengths for the non-start bank registers.
inline std::vector<double> make_bit_schedule(
    int n_build,
    int max_target_bits,
    int limit_bits,
    BankProfile profile) {
    std::vector<double> sched;
    sched.reserve(static_cast<std::size_t>(n_build));
    if (n_build <= 0) return sched;

    const double B = static_cast<double>(max_target_bits);
    const double capB = static_cast<double>(limit_bits) - 0.5;

    if (profile == BankProfile::Auto) {
        profile = BankProfile::HalfScale;
    }

    auto clampB = [&](double x) {
        return std::clamp(x, 2.0, capB);
    };

    if (profile == BankProfile::HalfScale) {
        // First 12% low helpers (~0.10..0.18*B), next 60% quarter-scale core (~0.21..0.28*B -> b*b ~ 0.48*B, D3 packed at <=0.52*B!),
        // last 28% half-scale multipliers (~0.45..0.53*B -> direct u*b+-v and u*b+-w!).
        for (int i = 0; i < n_build; ++i) {
            double u = (i + 0.5) / static_cast<double>(n_build);
            double tb = 0.0;
            if (u < 0.12) {
                double t = u / 0.12;
                tb = B * (0.10 + 0.09 * t);
            } else if (u < 0.72) {
                double t = (u - 0.12) / 0.60;
                tb = B * (0.21 + 0.07 * t);
            } else {
                double t = (u - 0.72) / 0.28;
                tb = B * (0.45 + 0.08 * t);
            }
            sched.push_back(clampB(tb));
        }
    } else if (profile == BankProfile::HalfScalePure) {
        // Almost all bank entries around 0.18..0.27*B (plus a few small ones):
        // Zero multiplication overflow in D1, D2, and D3!
        // D1 has ~1,000 products right at B/2; D2 & D3 pack maximum distinct values into [1, 2^(B/2)]!
        for (int i = 0; i < n_build; ++i) {
            double u = (i + 0.5) / static_cast<double>(n_build);
            double tb = 0.0;
            if (u < 0.15) {
                double t = u / 0.15;
                tb = B * (0.09 + 0.08 * t);
            } else if (u < 0.90) {
                double t = (u - 0.15) / 0.75;
                tb = B * (0.20 + 0.075 * t);
            } else {
                double t = (u - 0.90) / 0.10;
                tb = B * (0.46 + 0.06 * t);
            }
            sched.push_back(clampB(tb));
        }
    } else if (profile == BankProfile::HalfScaleDelta) {
        // Tuned to gap bit-width B_eff = max(20, B - 4.5)
        const double Be = std::max(20.0, B - 4.5);
        for (int i = 0; i < n_build; ++i) {
            double u = (i + 0.5) / static_cast<double>(n_build);
            double tb = 0.0;
            if (u < 0.12) {
                double t = u / 0.12;
                tb = Be * (0.10 + 0.09 * t);
            } else if (u < 0.72) {
                double t = (u - 0.12) / 0.60;
                tb = Be * (0.21 + 0.075 * t);
            } else {
                double t = (u - 0.72) / 0.28;
                tb = Be * (0.45 + 0.08 * t);
            }
            sched.push_back(clampB(tb));
        }
    } else if (profile == BankProfile::UltraPure) {
        // 15% low climbers (0.08..0.17*B), 85% pure quarter-scale (0.19..0.265*B) -> zero overflow, max |D3|!
        for (int i = 0; i < n_build; ++i) {
            double u = (i + 0.5) / static_cast<double>(n_build);
            double tb = 0.0;
            if (u < 0.15) {
                double t = u / 0.15;
                tb = B * (0.08 + 0.09 * t);
            } else {
                double t = (u - 0.15) / 0.85;
                tb = B * (0.19 + 0.075 * t);
            }
            sched.push_back(clampB(tb));
        }
    } else if (profile == BankProfile::FactPeak) {
        // Tight B/4 peak (72%) + B/2 anchors (16%) + climbers (12%)
        for (int i = 0; i < n_build; ++i) {
            double u = (i + 0.5) / static_cast<double>(n_build);
            double tb = 0.0;
            if (u < 0.12) {
                double t = u / 0.12;
                tb = B * (0.09 + 0.10 * t);
            } else if (u < 0.84) {
                double t = (u - 0.12) / 0.72;
                tb = B * (0.225 + 0.045 * t);
            } else {
                double t = (u - 0.84) / 0.16;
                tb = B * (0.46 + 0.06 * t);
            }
            sched.push_back(clampB(tb));
        }
    } else if (profile == BankProfile::HalfCore) {
        // Dual peak: 12% climbers + 50% at B/4 + 38% at B/2
        for (int i = 0; i < n_build; ++i) {
            double u = (i + 0.5) / static_cast<double>(n_build);
            double tb = 0.0;
            if (u < 0.12) {
                double t = u / 0.12;
                tb = B * (0.09 + 0.10 * t);
            } else if (u < 0.62) {
                double t = (u - 0.12) / 0.50;
                tb = B * (0.215 + 0.060 * t);
            } else {
                double t = (u - 0.62) / 0.38;
                tb = B * (0.45 + 0.08 * t);
            }
            sched.push_back(clampB(tb));
        }
    } else if (profile == BankProfile::Balanced) {
        for (int i = 0; i < n_build; ++i) {
            double u = (i + 0.5) / static_cast<double>(n_build);
            double tb = 0.0;
            if (u < 0.15) {
                double t = u / 0.15;
                tb = B * (0.14 + 0.12 * t);
            } else if (u < 0.65) {
                double t = (u - 0.15) / 0.50;
                tb = B * (0.26 + 0.24 * t);
            } else {
                double t = (u - 0.65) / 0.35;
                tb = B * (0.50 + 0.24 * t);
            }
            sched.push_back(clampB(tb));
        }
    } else if (profile == BankProfile::Concentrated) {
        for (int i = 0; i < n_build; ++i) {
            double u = (i + 0.5) / static_cast<double>(n_build);
            double tb = 0.0;
            if (u < 0.20) {
                double t = u / 0.20;
                tb = B * (0.18 + 0.12 * t);
            } else if (u < 0.80) {
                double t = (u - 0.20) / 0.60;
                tb = B * (0.29 + 0.13 * t);
            } else {
                double t = (u - 0.80) / 0.20;
                tb = B * (0.45 + 0.20 * t);
            }
            sched.push_back(clampB(tb));
        }
    } else {
        for (int i = 0; i < n_build; ++i) {
            double u = (i + 0.5) / static_cast<double>(n_build);
            double tb = 0.0;
            if (u < 0.45) {
                double t = u / 0.45;
                tb = B * (0.22 + 0.09 * t);
            } else if (u < 0.80) {
                double t = (u - 0.45) / 0.35;
                tb = B * (0.42 + 0.14 * t);
            } else {
                double t = (u - 0.80) / 0.20;
                tb = B * (0.64 + 0.14 * t);
            }
            sched.push_back(clampB(tb));
        }
    }
    return sched;
}

inline BankPlan build_bank(
    const santa2026::Puzzle& puzzle,
    int target_k,
    BankProfile profile,
    uint64_t seed) {
    BankPlan plan;
    const int n_starts = static_cast<int>(puzzle.starting_values.size());
    const int max_k = std::min(target_k, puzzle.registers - 2);
    plan.num_starts = n_starts;
    plan.vals.reserve(static_cast<std::size_t>(max_k));
    plan.build_ops.reserve(static_cast<std::size_t>(std::max(0, max_k - n_starts)));

    std::unordered_set<uint64_t> present;
    present.reserve(128);
    for (int64_t v : puzzle.starting_values) {
        plan.vals.push_back(static_cast<uint64_t>(v));
        present.insert(static_cast<uint64_t>(v));
    }

    const uint64_t limit = static_cast<uint64_t>(puzzle.value_limit);
    uint64_t max_t = 1;
    for (int64_t t : puzzle.targets) {
        if (static_cast<uint64_t>(t) > max_t) max_t = static_cast<uint64_t>(t);
    }
    const int max_t_bits = bit_len(max_t);
    const int lim_bits = bit_len(limit);

    // Always ensure 1 is present if we have room and either gcd(starts) > 1 or starts == 1 or !present.count(1).
    // Having 1 in the bank guarantees coprimality, odd parity, and guaranteed fallback termination!
    if (static_cast<int>(plan.vals.size()) < max_k && !present.count(1)) {
        const int dst = static_cast<int>(plan.vals.size());
        plan.build_ops.push_back(santa2026::Instruction{'/', 0, 0, dst});
        plan.vals.push_back(1);
        present.insert(1);
    }

    const int remaining = max_k - static_cast<int>(plan.vals.size());
    if (remaining <= 0) return plan;

    auto sched = make_bit_schedule(remaining, max_t_bits, lim_bits, profile);

    std::mt19937_64 rng(seed ^ 0x9e3779b97f4a7c15ULL);
    std::uniform_real_distribution<double> noise_dist(0.0, 0.35);

    // Small primes for diversity scoring
    static constexpr std::array<uint64_t, 8> kSmallPrimes = {2, 3, 5, 7, 11, 13, 17, 19};

    // Track D1 values already reachable from current bank to avoid redundant bank additions
    std::unordered_set<uint64_t> d1_seen;
    d1_seen.reserve(4096);
    auto refresh_d1_for_new = [&](int idx) {
        const uint64_t v = plan.vals[static_cast<std::size_t>(idx)];
        for (int i = 0; i <= idx; ++i) {
            const uint64_t a = plan.vals[static_cast<std::size_t>(i)];
            if (static_cast<u128>(a) + v <= limit) d1_seen.insert(a + v);
            if (a > v) d1_seen.insert(a - v);
            else if (v > a) d1_seen.insert(v - a);
            if (static_cast<u128>(a) * v <= limit) d1_seen.insert(a * v);
        }
    };
    for (int i = 0; i < static_cast<int>(plan.vals.size()); ++i) {
        refresh_d1_for_new(i);
    }

    struct Cand {
        uint64_t val;
        char op;
        int i;
        int j;
        double score;
    };

    for (int step = 0; step < remaining; ++step) {
        const double target_b = sched[static_cast<std::size_t>(step)];
        const int cur_k = static_cast<int>(plan.vals.size());

        // Count odd entries > 1 and check parity balance!
        int n_odd_gt1 = 0;
        double max_cur_b = 0.0;
        for (uint64_t v : plan.vals) {
            if (v > 1 && (v & 1ULL) == 1ULL) ++n_odd_gt1;
            double lb = std::log2(static_cast<double>(v));
            if (lb > max_cur_b) max_cur_b = lb;
        }
        const bool need_climb = (max_cur_b + 1.5 < target_b);
        const bool need_parity = (n_odd_gt1 == 0);

        std::vector<Cand> top_cands;
        top_cands.reserve(256);
        auto consider = [&](uint64_t val, char op, int i, int j) {
            if (val < 1 || val > limit) return;
            if (present.count(val)) return;

            double lb = std::log2(static_cast<double>(val));
            double sc = 0.0;

            if (need_climb) {
                // Climb efficiently toward target_b without overshooting wildly
                double err = std::abs(lb - target_b);
                sc = -2.0 * err;
                if (lb > target_b + 3.0) sc -= 3.0 * (lb - target_b);
            } else {
                double err = std::abs(lb - target_b);
                sc = -3.0 * err;
            }

            // Reward odd / non-smooth numbers (fewer small prime factors -> way fewer collisions in D2/D3!)
            const bool is_odd = ((val & 1ULL) == 1ULL);
            int small_div_cnt = 0;
            for (uint64_t p : kSmallPrimes) {
                if (val % p == 0) ++small_div_cnt;
            }
            sc -= 0.55 * small_div_cnt;
            if (is_odd) {
                if (need_parity && val > 1) sc += 6.5;       // Guarantee breaking all-even start lattices!
                else if (n_odd_gt1 * 2 < cur_k) sc += 1.6;
                else sc += 0.65;
            } else if (need_parity && step >= 1) {
                sc -= 1.5;
            }

            // Penalize sharing a large GCD with existing bank entries of similar magnitude
            int coprime_pen = 0;
            double min_log_dist = 1e9;
            for (uint64_t bv : plan.vals) {
                if (bv <= 1) continue;
                double d = std::abs(lb - std::log2(static_cast<double>(bv)));
                if (d < min_log_dist) min_log_dist = d;
                if (d < 4.0) {
                    uint64_t g = std::gcd(val, bv);
                    if (g > 1) {
                        coprime_pen += (g >= 8 ? 2 : 1);
                    }
                }
            }
            sc -= 0.30 * std::min(coprime_pen, 8);
            // Discourage arithmetic crowding, EXCEPT when breaking an all-even lattice via odd +-1!
            if (!(need_parity && is_odd && val > 1)) {
                if (min_log_dist < 0.04) sc -= 3.2;
                else if (min_log_dist < 0.12) sc -= 1.0;
                else sc += std::min(min_log_dist, 1.2) * 0.5;

                if ((op == '+' || op == '-') && (plan.vals[static_cast<std::size_t>(i)] <= 4 || plan.vals[static_cast<std::size_t>(j)] <= 4)) {
                    sc -= 2.2;
                }
            }
            if (i == j && op == '+') sc -= 0.8;
            if (op == '-' && (val <= 4)) sc -= 0.5;

            // Small deterministic noise for seed exploration
            sc += noise_dist(rng);

            top_cands.push_back(Cand{val, op, i, j, sc});
        };

        for (int i = 0; i < cur_k; ++i) {
            const uint64_t a = plan.vals[static_cast<std::size_t>(i)];
            for (int j = i; j < cur_k; ++j) {
                const uint64_t b = plan.vals[static_cast<std::size_t>(j)];
                if (static_cast<u128>(a) + b <= limit) {
                    consider(a + b, '+', i, j);
                }
                if (a > b) {
                    consider(a - b, '-', i, j);
                } else if (b > a) {
                    consider(b - a, '-', j, i);
                }
                if (static_cast<u128>(a) * b <= limit) {
                    consider(a * b, '*', i, j);
                }
                if (b > 1 && a % b == 0) {
                    consider(a / b, '/', i, j);
                }
                if (i != j && a > 1 && b % a == 0) {
                    consider(b / a, '/', j, i);
                }
            }
        }

        if (top_cands.empty()) break;  // No more unique values possible

        // Two-stage exact |D1| diversity re-ranking on the top 24 bit-length/parity candidates!
        const std::size_t k_rerank = std::min<std::size_t>(top_cands.size(), 24);
        std::partial_sort(top_cands.begin(), top_cands.begin() + static_cast<std::ptrdiff_t>(k_rerank), top_cands.end(),
                          [](const Cand& x, const Cand& y) { return x.score > y.score; });

        Cand best = top_cands[0];
        double best_final = -1e18;
        const double inv_max_d1 = 1.0 / static_cast<double>(std::max(1, 3 * cur_k));
        for (std::size_t ci = 0; ci < k_rerank; ++ci) {
            const Cand& c = top_cands[ci];
            int new_d1 = 0;
            for (int i = 0; i < cur_k; ++i) {
                const uint64_t a = plan.vals[static_cast<std::size_t>(i)];
                if (static_cast<u128>(a) + c.val <= limit && !d1_seen.count(a + c.val)) ++new_d1;
                uint64_t diff = (a > c.val) ? (a - c.val) : (c.val - a);
                if (diff > 0 && !d1_seen.count(diff)) ++new_d1;
                if (static_cast<u128>(a) * c.val <= limit && !d1_seen.count(a * c.val)) ++new_d1;
            }
            // Combine base schedule/parity score with exact new-D1 uniqueness ratio (up to +5.0 bonus!)
            double final_sc = c.score + 5.0 * (static_cast<double>(new_d1) * inv_max_d1);
            if (final_sc > best_final) {
                best_final = final_sc;
                best = c;
            }
        }

        const int dst = cur_k;
        plan.build_ops.push_back(santa2026::Instruction{best.op, best.i, best.j, dst});
        plan.vals.push_back(best.val);
        present.insert(best.val);
        refresh_d1_for_new(dst);
    }

    return plan;
}

// Dead-bank elimination + register compaction:
// Given bank build_ops (defining regs num_starts..K-1) and target_ops (using regs 0..regs-1),
// drop any bank reg r >= num_starts that is never read by target_ops (transitively),
// reindex remaining bank regs densely, and keep scratch regs above them.
inline std::vector<santa2026::Instruction> compact_dead_bank(
    const BankPlan& bank,
    const std::vector<santa2026::Instruction>& target_ops,
    int total_regs) {
    const int K = static_cast<int>(bank.vals.size());
    const int S = bank.num_starts;

    std::vector<uint8_t> needed(static_cast<std::size_t>(K), 0);
    for (int r = 0; r < S; ++r) needed[static_cast<std::size_t>(r)] = 1;
    for (const auto& inst : target_ops) {
        if (inst.i < K) needed[static_cast<std::size_t>(inst.i)] = 1;
        if (inst.j < K) needed[static_cast<std::size_t>(inst.j)] = 1;
    }
    // Propagate backward through bank build ops
    for (int r = K - 1; r >= S; --r) {
        if (!needed[static_cast<std::size_t>(r)]) continue;
        const auto& op = bank.build_ops[static_cast<std::size_t>(r - S)];
        if (op.i < K) needed[static_cast<std::size_t>(op.i)] = 1;
        if (op.j < K) needed[static_cast<std::size_t>(op.j)] = 1;
    }

    std::vector<int> remap(static_cast<std::size_t>(total_regs), -1);
    int next_reg = 0;
    for (int r = 0; r < K; ++r) {
        if (needed[static_cast<std::size_t>(r)]) {
            remap[static_cast<std::size_t>(r)] = next_reg++;
        }
    }
    for (int r = K; r < total_regs; ++r) {
        remap[static_cast<std::size_t>(r)] = next_reg++;
    }

    std::vector<santa2026::Instruction> out;
    out.reserve(bank.build_ops.size() + target_ops.size());
    for (int r = S; r < K; ++r) {
        if (!needed[static_cast<std::size_t>(r)]) continue;
        auto inst = bank.build_ops[static_cast<std::size_t>(r - S)];
        inst.i = remap[static_cast<std::size_t>(inst.i)];
        inst.j = remap[static_cast<std::size_t>(inst.j)];
        inst.d = remap[static_cast<std::size_t>(inst.d)];
        out.push_back(inst);
    }
    for (auto inst : target_ops) {
        inst.i = remap[static_cast<std::size_t>(inst.i)];
        inst.j = remap[static_cast<std::size_t>(inst.j)];
        inst.d = remap[static_cast<std::size_t>(inst.d)];
        out.push_back(inst);
    }
    return out;
}

}  // namespace d3mitm
