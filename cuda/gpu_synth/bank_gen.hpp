#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <unordered_set>
#include <vector>

#include "arith.hpp"

namespace gpu_synth {

struct BankOp {
    int a = -1;       // index into bank.vals (-1 for start value)
    int b = -1;       // index into bank.vals (-1 for start value)
    uint8_t op = 0;   // OpCode
};

// A straight-line base bank B starting from puzzle starts.
// vals[0..n_starts-1] are unique starting values (ops[k].a == -1).
// vals[n_starts..size-1] are computed in order from earlier bank entries.
struct Bank {
    int n_starts = 0;
    std::vector<uint64_t> vals;
    std::vector<BankOp> ops;

    int size() const { return static_cast<int>(vals.size()); }
    int num_ops() const { return static_cast<int>(vals.size()) - n_starts; }
};

struct BankScaleProfile {
    int target_size = 38;
    double max_log2_val = 28.0;  // top anchor scale in log2
    double small_frac = 0.35;    // fraction of bank slots in small scale [1, 256]
    double mid_frac = 0.35;      // fraction in mid scale [256, 2^(max/2)]
    bool prefer_coprime = true;  // avoid duplicate powers of 2 / heavy collisions
};

inline bool bank_contains(const Bank& b, uint64_t v) {
    for (uint64_t x : b.vals) {
        if (x == v) return true;
    }
    return false;
}

inline int bank_find(const Bank& b, uint64_t v) {
    for (int i = 0; i < b.size(); ++i) {
        if (b.vals[static_cast<size_t>(i)] == v) return i;
    }
    return -1;
}

inline bool bank_try_push(Bank& b, int ia, int ib, uint8_t op, uint64_t limit) {
    if (ia < 0 || ib < 0 || ia >= b.size() || ib >= b.size()) return false;
    uint64_t out = 0;
    if (!apply_op_exact(b.vals[static_cast<size_t>(ia)],
                        b.vals[static_cast<size_t>(ib)], op, limit, out)) {
        return false;
    }
    if (bank_contains(b, out)) return false;
    b.vals.push_back(out);
    b.ops.push_back(BankOp{ia, ib, op});
    return true;
}

inline Bank make_start_bank(const std::vector<uint64_t>& starts, uint64_t limit) {
    Bank b;
    for (uint64_t s : starts) {
        if (s >= 1ULL && s <= limit && !bank_contains(b, s)) {
            b.vals.push_back(s);
            b.ops.push_back(BankOp{-1, -1, OP_ADD});
        }
    }
    b.n_starts = b.size();
    return b;
}

// Compute recommended (min_size, max_size, max_log2) for a puzzle.
inline void recommend_bank_bounds(
    int n_targets,
    int n_starts,
    uint64_t max_target,
    uint64_t limit,
    int max_regs,
    int& out_min_size,
    int& out_max_size,
    double& out_max_log2) {
    int bits = bit_width64(max_target);
    double log2_l = std::log2(std::max<double>(2.0, static_cast<double>(limit)));
    // High-scale ceiling so D2/D3 spans target scale without overflowing L too often.
    // Keep B mostly <= L^(1/2.5) so D1=B*B, D2=D1*B, and D3=D1*D1 rarely overflow L!
    out_max_log2 = std::min(log2_l * 0.50, std::max(8.0, static_cast<double>(bits) * 0.48));
    if (bits >= 55) out_max_log2 = std::min(log2_l * 0.50, 29.0);
    else if (bits >= 45) out_max_log2 = std::min(log2_l * 0.50, 24.5);
    else if (bits >= 36) out_max_log2 = std::min(log2_l * 0.52, 20.5);

    int hard_cap = std::min(43, std::max(n_starts + 4, max_regs - 5));
    if (n_targets <= 8) {
        out_min_size = std::max(n_starts + 4, 10);
        out_max_size = std::min(hard_cap, 22);
    } else if (n_targets <= 16) {
        out_min_size = std::max(n_starts + 6, 14);
        out_max_size = std::min(hard_cap, 28);
    } else if (bits <= 34) {
        out_min_size = std::max(n_starts + 8, 18);
        out_max_size = std::min(hard_cap, 30);
    } else if (bits <= 44) {
        out_min_size = std::max(n_starts + 10, 24);
        out_max_size = std::min(hard_cap, 38);
    } else if (bits <= 54) {
        out_min_size = std::max(n_starts + 12, 32);
        out_max_size = std::min(hard_cap, 42);
    } else {
        out_min_size = std::max(n_starts + 14, 35);
        out_max_size = std::min(hard_cap, 43);
    }
    if (out_min_size > out_max_size) out_min_size = out_max_size;
}

// Score a candidate new value v against desired log2 goal and diversity relative to current bank.
inline double score_bank_candidate(
    const Bank& b,
    uint64_t v,
    double goal_log2,
    bool prefer_coprime,
    std::mt19937_64& rng) {
    double lv = std::log2(static_cast<double>(v));
    double err = std::abs(lv - goal_log2);
    double score = -2.2 * err;

    // Reward log-spacing diversity from existing bank values.
    double min_dist = 1e9;
    int pow2_penalty = 0;
    for (uint64_t x : b.vals) {
        double d = std::abs(lv - std::log2(static_cast<double>(x)));
        if (d < min_dist) min_dist = d;
        if (prefer_coprime && x > 1ULL && v > 1ULL) {
            if ((v % x) == 0ULL || (x % v) == 0ULL) ++pow2_penalty;
        }
    }
    score += std::min(min_dist, 1.5) * 1.4;
    if (prefer_coprime) {
        // Penalize pure powers of 2 (high D2/D3 collision) and heavy multiples.
        if ((v & (v - 1ULL)) == 0ULL && v >= 16ULL) score -= 0.7;
        if ((v & 1ULL) == 1ULL && v > 2ULL) score += 0.25;
        score -= 0.12 * std::min(pow2_penalty, 6);
    }

    // Small jitter for evolutionary diversity.
    std::uniform_real_distribution<double> u01(0.0, 0.45);
    score += u01(rng);
    return score;
}

// Add one step to bank aiming at desired log2 target scale.
inline bool bank_add_guided_step(
    Bank& b,
    double goal_log2,
    uint64_t limit,
    bool prefer_coprime,
    std::mt19937_64& rng) {
    const int n = b.size();
    double best_score = -1e18;
    int best_a = -1;
    int best_b = -1;
    uint8_t best_op = OP_ADD;

    // Enumerate candidate 1-op extensions (bounded, since n <= 44 -> n^2 <= 1936).
    for (int i = 0; i < n; ++i) {
        uint64_t va = b.vals[static_cast<size_t>(i)];
        for (int j = i; j < n; ++j) {
            uint64_t vb = b.vals[static_cast<size_t>(j)];
            uint64_t out = 0;
            // ADD
            if (add_le_limit(va, vb, limit, out) && !bank_contains(b, out)) {
                double sc = score_bank_candidate(b, out, goal_log2, prefer_coprime, rng);
                if (sc > best_score) {
                    best_score = sc; best_a = i; best_b = j; best_op = OP_ADD;
                }
            }
            // MUL
            if (mul_le_limit(va, vb, limit, out) && !bank_contains(b, out)) {
                double sc = score_bank_candidate(b, out, goal_log2, prefer_coprime, rng);
                if (sc > best_score) {
                    best_score = sc; best_a = i; best_b = j; best_op = OP_MUL;
                }
            }
            // SUB (larger - smaller)
            if (va != vb) {
                int hi = (va > vb) ? i : j;
                int lo = (va > vb) ? j : i;
                out = b.vals[static_cast<size_t>(hi)] - b.vals[static_cast<size_t>(lo)];
                if (out >= 1ULL && out <= limit && !bank_contains(b, out)) {
                    double sc = score_bank_candidate(b, out, goal_log2, prefer_coprime, rng);
                    if (sc > best_score) {
                        best_score = sc; best_a = hi; best_b = lo; best_op = OP_SUB;
                    }
                }
                // DIV (exact)
                uint64_t vhi = b.vals[static_cast<size_t>(hi)];
                uint64_t vlo = b.vals[static_cast<size_t>(lo)];
                if (vlo > 0ULL && (vhi % vlo) == 0ULL) {
                    out = vhi / vlo;
                    if (out >= 1ULL && out <= limit && !bank_contains(b, out)) {
                        double sc = score_bank_candidate(b, out, goal_log2, prefer_coprime, rng);
                        if (sc > best_score) {
                            best_score = sc; best_a = hi; best_b = lo; best_op = OP_DIV;
                        }
                    }
                }
            }
        }
    }

    if (best_a < 0) return false;
    return bank_try_push(b, best_a, best_b, best_op, limit);
}

// Generate a fresh multi-scale engineered base bank B.
inline Bank generate_bank(
    const std::vector<uint64_t>& starts,
    uint64_t limit,
    const BankScaleProfile& prof,
    std::mt19937_64& rng) {
    Bank b = make_start_bank(starts, limit);
    if (b.size() == 0) return b;

    const int target_n = std::max(b.size(), std::min(44, prof.target_size));

    // Step 1: Ensure value 1 is in the bank (crucial for +/-1, building small odd primes, fallback).
    if (!bank_contains(b, 1ULL) && b.size() < target_n) {
        bank_try_push(b, 0, 0, OP_DIV, limit);
    }

    // Step 2: Build a crisp small-integer seed (2, 3, 5, 7 or similar varied odd/small constants)
    // so D1/D2/D3 have rich coprime multipliers and dense low-order residues.
    int idx1 = bank_find(b, 1ULL);
    if (idx1 >= 0 && b.size() < target_n) {
        // 2 = 1 + 1
        if (!bank_contains(b, 2ULL) && b.size() < target_n) {
            bank_try_push(b, idx1, idx1, OP_ADD, limit);
        }
        int idx2 = bank_find(b, 2ULL);
        // 3 = 2 + 1
        if (idx2 >= 0 && !bank_contains(b, 3ULL) && b.size() < target_n) {
            bank_try_push(b, idx2, idx1, OP_ADD, limit);
        }
        int idx3 = bank_find(b, 3ULL);
        // Randomly choose a rich small-prime / coprime seed pattern
        int variant = static_cast<int>(rng() % 4ULL);
        if (variant == 0) {
            // 5 = 3+2, 7 = 5+2, 11 = 7+3+1 -> 7+3=10, etc.
            if (idx3 >= 0 && idx2 >= 0 && b.size() < target_n) bank_try_push(b, idx3, idx2, OP_ADD, limit); // 5
            int idx5 = bank_find(b, 5ULL);
            if (idx5 >= 0 && idx2 >= 0 && b.size() < target_n) bank_try_push(b, idx5, idx2, OP_ADD, limit); // 7
            int idx7 = bank_find(b, 7ULL);
            if (idx7 >= 0 && idx5 >= 0 && b.size() < target_n) bank_try_push(b, idx7, idx5, OP_ADD, limit); // 12
        } else if (variant == 1) {
            // 4 = 2+2, 5 = 4+1, 7 = 4+3, 11 = 7+4
            if (idx2 >= 0 && b.size() < target_n) bank_try_push(b, idx2, idx2, OP_ADD, limit); // 4
            int idx4 = bank_find(b, 4ULL);
            if (idx4 >= 0 && idx1 >= 0 && b.size() < target_n) bank_try_push(b, idx4, idx1, OP_ADD, limit); // 5
            if (idx4 >= 0 && idx3 >= 0 && b.size() < target_n) bank_try_push(b, idx4, idx3, OP_ADD, limit); // 7
            int idx7 = bank_find(b, 7ULL);
            if (idx7 >= 0 && idx4 >= 0 && b.size() < target_n) bank_try_push(b, idx7, idx4, OP_ADD, limit); // 11
        } else if (variant == 2) {
            // 5 = 3+2, 8 = 5+3, 13 = 8+5 (Fibonacci-like coprime growth!)
            if (idx3 >= 0 && idx2 >= 0 && b.size() < target_n) bank_try_push(b, idx3, idx2, OP_ADD, limit); // 5
            int idx5 = bank_find(b, 5ULL);
            if (idx5 >= 0 && idx3 >= 0 && b.size() < target_n) bank_try_push(b, idx5, idx3, OP_ADD, limit); // 8
            int idx8 = bank_find(b, 8ULL);
            if (idx8 >= 0 && idx5 >= 0 && b.size() < target_n) bank_try_push(b, idx8, idx5, OP_ADD, limit); // 13
        } else {
            // 6 = 3+3, 7 = 6+1, 13 = 7+6, 19 = 13+6
            if (idx3 >= 0 && b.size() < target_n) bank_try_push(b, idx3, idx3, OP_ADD, limit); // 6
            int idx6 = bank_find(b, 6ULL);
            if (idx6 >= 0 && idx1 >= 0 && b.size() < target_n) bank_try_push(b, idx6, idx1, OP_ADD, limit); // 7
            int idx7 = bank_find(b, 7ULL);
            if (idx7 >= 0 && idx6 >= 0 && b.size() < target_n) bank_try_push(b, idx7, idx6, OP_ADD, limit); // 13
        }
    }

    // Step 3: Fill remaining slots following an exponentially spaced multi-scale schedule.
    int rem = target_n - b.size();
    if (rem <= 0) return b;

    int n_small = static_cast<int>(std::round(rem * prof.small_frac));
    int n_mid   = static_cast<int>(std::round(rem * prof.mid_frac));
    int n_high  = std::max(0, rem - n_small - n_mid);

    double lo_mid = 8.0;
    double hi_mid = std::max(lo_mid + 2.0, prof.max_log2_val * 0.55);
    double hi_max = std::max(hi_mid + 1.0, prof.max_log2_val);

    std::vector<double> goals;
    goals.reserve(static_cast<size_t>(rem));
    for (int k = 0; k < n_small; ++k) {
        double frac = (n_small <= 1) ? 0.5 : static_cast<double>(k) / (n_small - 1);
        goals.push_back(3.5 + frac * (lo_mid - 3.5));
    }
    for (int k = 0; k < n_mid; ++k) {
        double frac = (n_mid <= 1) ? 0.5 : static_cast<double>(k) / (n_mid - 1);
        goals.push_back(lo_mid + frac * (hi_mid - lo_mid));
    }
    for (int k = 0; k < n_high; ++k) {
        double frac = (n_high <= 1) ? 0.5 : static_cast<double>(k) / (n_high - 1);
        goals.push_back(hi_mid + frac * (hi_max - hi_mid));
    }

    // Add small jitter to goals so each bank explores a fresh scale grid.
    std::uniform_real_distribution<double> jdist(-0.9, 0.9);
    for (double g : goals) {
        if (b.size() >= target_n) break;
        double goal = std::max(1.5, std::min(prof.max_log2_val + 1.5, g + jdist(rng)));
        if (!bank_add_guided_step(b, goal, limit, prof.prefer_coprime, rng)) {
            // Fallback: any valid new step
            if (!bank_add_guided_step(b, goal * 0.5, limit, false, rng)) break;
        }
    }

    return b;
}

// Prune bank to keep only ancestors of `keep_mask` (always keeping starts).
inline Bank prune_bank_to_mask(const Bank& src, const std::vector<uint8_t>& keep_mask) {
    const int n = src.size();
    std::vector<uint8_t> needed(static_cast<size_t>(n), 0);
    for (int i = 0; i < src.n_starts && i < n; ++i) needed[static_cast<size_t>(i)] = 1;
    for (int i = src.n_starts; i < n; ++i) {
        if (i < static_cast<int>(keep_mask.size()) && keep_mask[static_cast<size_t>(i)]) {
            needed[static_cast<size_t>(i)] = 1;
        }
    }
    // Backward closure
    for (int i = n - 1; i >= src.n_starts; --i) {
        if (!needed[static_cast<size_t>(i)]) continue;
        int a = src.ops[static_cast<size_t>(i)].a;
        int b = src.ops[static_cast<size_t>(i)].b;
        if (a >= 0) needed[static_cast<size_t>(a)] = 1;
        if (b >= 0) needed[static_cast<size_t>(b)] = 1;
    }

    Bank out;
    out.n_starts = src.n_starts;
    std::vector<int> remap(static_cast<size_t>(n), -1);
    for (int i = 0; i < n; ++i) {
        if (!needed[static_cast<size_t>(i)]) continue;
        remap[static_cast<size_t>(i)] = out.size();
        out.vals.push_back(src.vals[static_cast<size_t>(i)]);
        if (i < src.n_starts) {
            out.ops.push_back(BankOp{-1, -1, OP_ADD});
        } else {
            BankOp op = src.ops[static_cast<size_t>(i)];
            out.ops.push_back(BankOp{remap[static_cast<size_t>(op.a)],
                                     remap[static_cast<size_t>(op.b)], op.op});
        }
    }
    return out;
}

// Utility-guided evolutionary mutation of an elite bank.
// Keeps high-utility backbone nodes and replaces low-utility tail/leaf nodes,
// optionally adjusting bank size within [min_size, max_size] and injecting a promoted intermediate.
inline Bank mutate_bank(
    const Bank& parent,
    const std::vector<int>& node_utility,
    const std::vector<std::vector<std::tuple<uint64_t, uint64_t, uint8_t, uint64_t>>>& promote_d1_d2,
    uint64_t limit,
    int min_size,
    int max_size,
    double max_log2,
    std::mt19937_64& rng) {
    const int n = parent.size();
    std::vector<uint8_t> keep(static_cast<size_t>(n), 1);

    // Choose how many non-start nodes to drop (2..7) weighted toward lowest utility.
    int n_non_start = std::max(0, n - parent.n_starts);
    int n_drop = std::min(n_non_start, static_cast<int>(2 + (rng() % 6ULL)));

    // Identify leaf or low-utility nodes to drop.
    std::vector<std::pair<double, int>> scored_nodes;
    std::uniform_real_distribution<double> noise(0.0, 2.0);
    for (int i = parent.n_starts; i < n; ++i) {
        int u = (i < static_cast<int>(node_utility.size())) ? node_utility[static_cast<size_t>(i)] : 0;
        // Prefer keeping very small foundational nodes (1, 2, 3) and high-utility nodes.
        double protect = (parent.vals[static_cast<size_t>(i)] <= 3ULL) ? 10.0 : 0.0;
        scored_nodes.push_back({static_cast<double>(u) + protect + noise(rng), i});
    }
    std::sort(scored_nodes.begin(), scored_nodes.end());
    for (int k = 0; k < n_drop && k < static_cast<int>(scored_nodes.size()); ++k) {
        keep[static_cast<size_t>(scored_nodes[static_cast<size_t>(k)].second)] = 0;
    }

    // Keep closure of surviving high-utility nodes.
    Bank child = prune_bank_to_mask(parent, keep);

    // Target size mutation: +/- 0..2 within [min_size, max_size].
    int delta = static_cast<int>(rng() % 5ULL) - 2;
    int goal_n = std::max(min_size, std::min(max_size, n + delta));
    goal_n = std::min(44, std::max(child.size(), goal_n));

    // Optionally promote a popular shared intermediate chain (1-2 ops) into the bank!
    if (!promote_d1_d2.empty() && (rng() % 3ULL) == 0ULL && child.size() + 2 <= goal_n) {
        const auto& chain = promote_d1_d2[rng() % promote_d1_d2.size()];
        for (const auto& step : chain) {
            if (child.size() >= goal_n) break;
            uint64_t va = std::get<0>(step);
            uint64_t vb = std::get<1>(step);
            uint8_t op = std::get<2>(step);
            int ia = bank_find(child, va);
            int ib = bank_find(child, vb);
            if (ia >= 0 && ib >= 0) {
                bank_try_push(child, ia, ib, op, limit);
            }
        }
    }

    // Refill missing slots with scale-diverse guided steps.
    std::uniform_real_distribution<double> log_dist(2.0, std::max(4.0, max_log2));
    bool coprime = ((rng() % 5ULL) != 0ULL);
    while (child.size() < goal_n) {
        double g = log_dist(rng);
        if (!bank_add_guided_step(child, g, limit, coprime, rng)) {
            if (!bank_add_guided_step(child, g * 0.5, limit, false, rng)) break;
        }
    }
    return child;
}

// Crossover two elite banks: take prefix of A, inject high-utility valid steps from B, refill.
inline Bank crossover_banks(
    const Bank& a,
    const Bank& b,
    uint64_t limit,
    int min_size,
    int max_size,
    double max_log2,
    std::mt19937_64& rng) {
    int cut_a = a.n_starts + std::max(1, (a.size() - a.n_starts) / 2);
    if (cut_a > a.size()) cut_a = a.size();
    std::vector<uint8_t> keep(static_cast<size_t>(a.size()), 0);
    for (int i = 0; i < cut_a; ++i) keep[static_cast<size_t>(i)] = 1;
    Bank child = prune_bank_to_mask(a, keep);

    int goal_n = std::max(min_size, std::min(max_size, (a.size() + b.size()) / 2));
    goal_n = std::min(44, std::max(child.size(), goal_n));

    // Try replaying ops from B whose operand values exist in child.
    for (int i = b.n_starts; i < b.size() && child.size() < goal_n; ++i) {
        uint64_t va = b.vals[static_cast<size_t>(b.ops[static_cast<size_t>(i)].a)];
        uint64_t vb = b.vals[static_cast<size_t>(b.ops[static_cast<size_t>(i)].b)];
        int ia = bank_find(child, va);
        int ib = bank_find(child, vb);
        if (ia >= 0 && ib >= 0) {
            bank_try_push(child, ia, ib, b.ops[static_cast<size_t>(i)].op, limit);
        }
    }

    std::uniform_real_distribution<double> log_dist(2.0, std::max(4.0, max_log2));
    while (child.size() < goal_n) {
        double g = log_dist(rng);
        if (!bank_add_guided_step(child, g, limit, true, rng)) {
            if (!bank_add_guided_step(child, g * 0.5, limit, false, rng)) break;
        }
    }
    return child;
}

}  // namespace gpu_synth
