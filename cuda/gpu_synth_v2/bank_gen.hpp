#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <tuple>
#include <unordered_set>
#include <vector>

#include "arith.hpp"

namespace gpu_synth_v2 {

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

enum BankFamily : uint8_t {
    BANK_HALF_WIDTH  = 0,  // 3-tier (1, T^(1/4), T^(1/2)) packing D1/D2/D3 around sqrt(T)
    BANK_MULTI_SCALE = 1,  // Exponential log-grid (proven for <=55b and multi-scale mixed)
    BANK_SQRT_ANCHOR = 2   // Compact square tower + hubs at sqrt(T) and sqrt(median_gap)
};

struct BankScaleProfile {
    BankFamily family = BANK_HALF_WIDTH;
    int target_size = 28;
    int target_bits = 60;
    double max_log2_val = 32.0;   // top hub scale in log2
    double median_sqrt_log2 = 29.5;
    double gap_sqrt_log2 = 27.0;
    double small_frac = 0.25;
    double mid_frac = 0.35;
    bool prefer_coprime = true;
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

inline bool verify_bank_valid(const Bank& b, uint64_t limit) {
    if (b.vals.size() != b.ops.size()) return false;
    if (b.n_starts < 0 || b.n_starts > b.size()) return false;
    std::unordered_set<uint64_t> seen;
    for (int i = 0; i < b.size(); ++i) {
        uint64_t v = b.vals[static_cast<size_t>(i)];
        if (v == 0ULL || v > limit || seen.count(v)) return false;
        if (i >= b.n_starts) {
            const BankOp& op = b.ops[static_cast<size_t>(i)];
            if (op.a < 0 || op.b < 0 || op.a >= i || op.b >= i) return false;
            uint64_t chk = 0;
            if (!apply_op_exact(b.vals[static_cast<size_t>(op.a)],
                                b.vals[static_cast<size_t>(op.b)], op.op, limit, chk) ||
                chk != v) {
                return false;
            }
        }
        seen.insert(v);
    }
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
    // Half-width target scale: hubs up to ~0.55*bits so B, D1, D2, D3 pack [sqrt(T)/16, sqrt(T)*8].
    out_max_log2 = std::min(log2_l * 0.50, std::max(8.0, static_cast<double>(bits) * 0.48));
    if (bits >= 56) out_max_log2 = std::min(log2_l * 0.50, 29.0);
    else if (bits >= 46) out_max_log2 = std::min(log2_l * 0.50, 24.5);
    else if (bits >= 36) out_max_log2 = std::min(log2_l * 0.50, 19.5);

    int hard_cap = std::min(39, std::max(n_starts + 4, max_regs - 7));
    if (n_targets <= 10) {
        out_min_size = std::max(n_starts + 4, 10);
        out_max_size = std::min(hard_cap, 22);
    } else if (bits <= 34) {
        out_min_size = std::max(n_starts + 6, 14);
        out_max_size = std::min(hard_cap, 26);
    } else if (bits <= 44) {
        out_min_size = std::max(n_starts + 8, 18);
        out_max_size = std::min(hard_cap, 30);
    } else if (bits <= 54) {
        out_min_size = std::max(n_starts + 10, 22);
        out_max_size = std::min(hard_cap, 35);
    } else {
        out_min_size = std::max(n_starts + 12, 24);
        out_max_size = std::min(hard_cap, 37);
    }
    if (out_min_size > out_max_size) out_min_size = out_max_size;
}

inline double score_bank_candidate(
    const Bank& b,
    uint64_t v,
    double goal_log2,
    bool prefer_coprime,
    std::mt19937_64& rng) {
    double lv = std::log2(static_cast<double>(v));
    double err = std::abs(lv - goal_log2);
    double score = -2.3 * err;

    double min_dist = 1e9;
    int div_penalty = 0;
    for (uint64_t x : b.vals) {
        double d = std::abs(lv - std::log2(static_cast<double>(x)));
        if (d < min_dist) min_dist = d;
        if (prefer_coprime && x > 1ULL && v > 1ULL) {
            if ((v % x) == 0ULL || (x % v) == 0ULL) ++div_penalty;
        }
    }
    score += std::min(min_dist, 1.5) * 1.35;
    if (prefer_coprime) {
        if ((v & (v - 1ULL)) == 0ULL && v >= 16ULL) score -= 0.75;
        if ((v & 1ULL) == 1ULL && v > 2ULL) score += 0.30;
        if ((v % 3ULL) != 0ULL && v > 3ULL) score += 0.10;
        score -= 0.14 * std::min(div_penalty, 6);
    }

    std::uniform_real_distribution<double> u01(0.0, 0.45);
    score += u01(rng);
    return score;
}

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

    for (int i = 0; i < n; ++i) {
        uint64_t va = b.vals[static_cast<size_t>(i)];
        for (int j = i; j < n; ++j) {
            uint64_t vb = b.vals[static_cast<size_t>(j)];
            uint64_t out = 0;
            if (add_le_limit(va, vb, limit, out) && !bank_contains(b, out)) {
                double sc = score_bank_candidate(b, out, goal_log2, prefer_coprime, rng);
                if (sc > best_score) {
                    best_score = sc; best_a = i; best_b = j; best_op = OP_ADD;
                }
            }
            if (mul_le_limit(va, vb, limit, out) && !bank_contains(b, out)) {
                double sc = score_bank_candidate(b, out, goal_log2, prefer_coprime, rng);
                if (sc > best_score) {
                    best_score = sc; best_a = i; best_b = j; best_op = OP_MUL;
                }
            }
            if (va != vb) {
                int hi = (va > vb) ? i : j;
                int lo = (va > vb) ? j : i;
                uint64_t vhi = b.vals[static_cast<size_t>(hi)];
                uint64_t vlo = b.vals[static_cast<size_t>(lo)];
                out = vhi - vlo;
                if (out >= 1ULL && out <= limit && !bank_contains(b, out)) {
                    double sc = score_bank_candidate(b, out, goal_log2, prefer_coprime, rng);
                    if (sc > best_score) {
                        best_score = sc; best_a = hi; best_b = lo; best_op = OP_SUB;
                    }
                }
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

inline void seed_compact_foundation(Bank& b, int target_n, uint64_t limit, std::mt19937_64& rng) {
    if (!bank_contains(b, 1ULL) && b.size() < target_n) {
        bank_try_push(b, 0, 0, OP_DIV, limit);
    }
    int idx1 = bank_find(b, 1ULL);
    if (idx1 < 0 || b.size() >= target_n) return;

    if (!bank_contains(b, 2ULL) && b.size() < target_n) {
        bank_try_push(b, idx1, idx1, OP_ADD, limit);
    }
    int idx2 = bank_find(b, 2ULL);
    if (idx2 >= 0 && !bank_contains(b, 3ULL) && b.size() < target_n) {
        bank_try_push(b, idx2, idx1, OP_ADD, limit);
    }
    int idx3 = bank_find(b, 3ULL);
    int variant = static_cast<int>(rng() % 5ULL);
    if (variant == 0) {
        // 5 = 3+2, 7 = 5+2, 11 = 7+3+1 -> 12 = 7+5
        if (idx3 >= 0 && idx2 >= 0 && b.size() < target_n) bank_try_push(b, idx3, idx2, OP_ADD, limit);
        int idx5 = bank_find(b, 5ULL);
        if (idx5 >= 0 && idx2 >= 0 && b.size() < target_n) bank_try_push(b, idx5, idx2, OP_ADD, limit);
        int idx7 = bank_find(b, 7ULL);
        if (idx7 >= 0 && idx5 >= 0 && b.size() < target_n) bank_try_push(b, idx7, idx5, OP_ADD, limit);
    } else if (variant == 1) {
        // 4 = 2+2, 5 = 4+1, 7 = 4+3, 11 = 7+4
        if (idx2 >= 0 && b.size() < target_n) bank_try_push(b, idx2, idx2, OP_ADD, limit);
        int idx4 = bank_find(b, 4ULL);
        if (idx4 >= 0 && idx1 >= 0 && b.size() < target_n) bank_try_push(b, idx4, idx1, OP_ADD, limit);
        if (idx4 >= 0 && idx3 >= 0 && b.size() < target_n) bank_try_push(b, idx4, idx3, OP_ADD, limit);
        int idx7 = bank_find(b, 7ULL);
        if (idx7 >= 0 && idx4 >= 0 && b.size() < target_n) bank_try_push(b, idx7, idx4, OP_ADD, limit);
    } else if (variant == 2) {
        // 5 = 3+2, 8 = 5+3, 13 = 8+5, 21 = 13+8 (Fibonacci coprime backbone)
        if (idx3 >= 0 && idx2 >= 0 && b.size() < target_n) bank_try_push(b, idx3, idx2, OP_ADD, limit);
        int idx5 = bank_find(b, 5ULL);
        if (idx5 >= 0 && idx3 >= 0 && b.size() < target_n) bank_try_push(b, idx5, idx3, OP_ADD, limit);
        int idx8 = bank_find(b, 8ULL);
        if (idx8 >= 0 && idx5 >= 0 && b.size() < target_n) bank_try_push(b, idx8, idx5, OP_ADD, limit);
        int idx13 = bank_find(b, 13ULL);
        if (idx13 >= 0 && idx8 >= 0 && b.size() < target_n) bank_try_push(b, idx13, idx8, OP_ADD, limit);
    } else if (variant == 3) {
        // 6 = 3+3, 7 = 6+1, 13 = 7+6, 19 = 13+6
        if (idx3 >= 0 && b.size() < target_n) bank_try_push(b, idx3, idx3, OP_ADD, limit);
        int idx6 = bank_find(b, 6ULL);
        if (idx6 >= 0 && idx1 >= 0 && b.size() < target_n) bank_try_push(b, idx6, idx1, OP_ADD, limit);
        int idx7 = bank_find(b, 7ULL);
        if (idx7 >= 0 && idx6 >= 0 && b.size() < target_n) bank_try_push(b, idx7, idx6, OP_ADD, limit);
        int idx13 = bank_find(b, 13ULL);
        if (idx13 >= 0 && idx6 >= 0 && b.size() < target_n) bank_try_push(b, idx13, idx6, OP_ADD, limit);
    } else {
        // Ultra-compact square starter: 5=3+2, 25=5*5, 23=25-2 or 27=25+2 (fast ramp to T^(1/4)!)
        if (idx3 >= 0 && idx2 >= 0 && b.size() < target_n) bank_try_push(b, idx3, idx2, OP_ADD, limit);
        int idx5 = bank_find(b, 5ULL);
        if (idx5 >= 0 && b.size() < target_n) bank_try_push(b, idx5, idx5, OP_MUL, limit);
        int idx25 = bank_find(b, 25ULL);
        if (idx25 >= 0 && idx2 >= 0 && b.size() < target_n) {
            bank_try_push(b, idx25, idx2, (rng() & 1ULL) ? OP_ADD : OP_SUB, limit);
        }
    }
}

// Generate a fresh engineered base bank B across 3 complementary scale families.
inline Bank generate_bank(
    const std::vector<uint64_t>& starts,
    uint64_t limit,
    const BankScaleProfile& prof,
    std::mt19937_64& rng) {
    Bank b = make_start_bank(starts, limit);
    if (b.size() == 0) return b;

    const int target_n = std::max(b.size(), std::min(38, prof.target_size));
    seed_compact_foundation(b, target_n, limit, rng);

    int rem = target_n - b.size();
    if (rem <= 0) return b;

    std::vector<double> goals;
    goals.reserve(static_cast<size_t>(rem));
    const double bits = static_cast<double>(std::max(16, prof.target_bits));
    const double log2_l = std::log2(std::max<double>(4.0, static_cast<double>(limit)));
    const double cap_log2 = std::min(log2_l * 0.58, prof.max_log2_val + 1.5);

    if (prof.family == BANK_HALF_WIDTH) {
        // Scale-matched 3-tier Bilinear Bank for D1/D2/D3 density at sqrt(T) = 2^(b/2):
        //   - Small coprime tier [3.5, b*0.18] (~30%) -> keeps D2=D1*B & D3=D2*B overflow-free!
        //   - Quarter-width T^(1/4) tier [b*0.18, b*0.32] (~45%) -> D1=Q*Q & D3=D1+/-D1 pack sqrt(T)!
        //   - Direct sqrt(T) divisor hubs [b*0.35, b*0.49] (~25%) -> cost-0 x in B near sqrt(T) without overflowing D2!
        double sm_hi = std::max(6.5, bits * 0.18);
        double qtr_lo = sm_hi;
        double qtr_hi = std::max(qtr_lo + 3.0, bits * 0.32);
        double half_lo = std::max(qtr_hi + 1.5, bits * 0.35);
        double half_hi = std::min(cap_log2, std::max(half_lo + 2.5, bits * 0.49));

        int n_sm = std::max(2, static_cast<int>(std::round(rem * 0.30)));
        int n_qtr = std::max(3, static_cast<int>(std::round(rem * 0.45)));
        int n_half = std::max(0, rem - n_sm - n_qtr);

        for (int k = 0; k < n_sm; ++k) {
            double frac = (n_sm <= 1) ? 0.5 : static_cast<double>(k) / (n_sm - 1);
            goals.push_back(3.5 + frac * (sm_hi - 3.5));
        }
        for (int k = 0; k < n_qtr; ++k) {
            double frac = (n_qtr <= 1) ? 0.5 : static_cast<double>(k) / (n_qtr - 1);
            goals.push_back(qtr_lo + frac * (qtr_hi - qtr_lo));
        }
        for (int k = 0; k < n_half; ++k) {
            double frac = (n_half <= 1) ? 0.5 : static_cast<double>(k) / (n_half - 1);
            goals.push_back(half_lo + frac * (half_hi - half_lo));
        }
    } else if (prof.family == BANK_SQRT_ANCHOR) {
        // Dense T^(1/4) + T^(1/3) core (~65%) + targeted gap_sqrt & median_sqrt divisor hubs (~35%)!
        double s_gap = std::max(6.0, std::min(cap_log2 - 1.5, prof.gap_sqrt_log2));
        double s_med = std::max(s_gap + 1.0, std::min(cap_log2, prof.median_sqrt_log2 - 1.0));
        double qtr = std::max(5.0, s_med * 0.50);

        int n_low = std::max(2, static_cast<int>(std::round(rem * 0.32)));
        int n_qtr = std::max(3, static_cast<int>(std::round(rem * 0.36)));
        int rem2 = std::max(0, rem - n_low - n_qtr);
        int n_gap = rem2 / 2;
        int n_med = rem2 - n_gap;
        for (int k = 0; k < n_low; ++k) {
            double frac = (n_low <= 1) ? 0.5 : static_cast<double>(k) / (n_low - 1);
            goals.push_back(3.5 + frac * (std::max(5.5, qtr - 2.0) - 3.5));
        }
        for (int k = 0; k < n_qtr; ++k) {
            double frac = (n_qtr <= 1) ? 0.5 : static_cast<double>(k) / (n_qtr - 1);
            goals.push_back(std::max(5.5, qtr - 2.0) + frac * 6.5);
        }
        for (int k = 0; k < n_gap; ++k) {
            double frac = (n_gap <= 1) ? 0.5 : static_cast<double>(k) / (n_gap - 1);
            goals.push_back(std::max(6.0, s_gap - 2.5) + frac * 4.5);
        }
        for (int k = 0; k < n_med; ++k) {
            double frac = (n_med <= 1) ? 0.5 : static_cast<double>(k) / (n_med - 1);
            goals.push_back(std::max(7.0, s_med - 2.5) + frac * 4.5);
        }
    } else {
        // Proven multi-scale log-grid family
        int n_small = static_cast<int>(std::round(rem * prof.small_frac));
        int n_mid = static_cast<int>(std::round(rem * prof.mid_frac));
        int n_high = std::max(0, rem - n_small - n_mid);

        double lo_mid = 8.0;
        double hi_mid = std::max(lo_mid + 2.0, prof.max_log2_val * 0.55);
        double hi_max = std::max(hi_mid + 1.0, prof.max_log2_val);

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
    }

    std::uniform_real_distribution<double> jdist(-0.85, 0.85);
    for (double g : goals) {
        if (b.size() >= target_n) break;
        double goal = std::max(1.5, std::min(cap_log2, g + jdist(rng)));
        if (!bank_add_guided_step(b, goal, limit, prof.prefer_coprime, rng)) {
            if (!bank_add_guided_step(b, goal * 0.5, limit, false, rng)) break;
        }
    }

    return b;
}

inline Bank prune_bank_to_mask(const Bank& src, const std::vector<uint8_t>& keep_mask) {
    const int n = src.size();
    std::vector<uint8_t> needed(static_cast<size_t>(n), 0);
    for (int i = 0; i < src.n_starts && i < n; ++i) needed[static_cast<size_t>(i)] = 1;
    for (int i = src.n_starts; i < n; ++i) {
        if (i < static_cast<int>(keep_mask.size()) && keep_mask[static_cast<size_t>(i)]) {
            needed[static_cast<size_t>(i)] = 1;
        }
    }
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

// Real utility-guided evolutionary / hill-climbing bank mutation.
// Mutates 1-3 low-utility top-tier bank ops (or a foundation/mid atom), optionally resizes B by +/-1..2,
// and injects promoted shared intermediates from elite rollouts!
inline Bank mutate_bank_v2(
    const Bank& parent,
    const std::vector<int>& node_utility,
    const std::vector<std::vector<std::tuple<uint64_t, uint64_t, uint8_t, uint64_t>>>& promote_chains,
    uint64_t limit,
    int min_size,
    int max_size,
    int target_bits,
    double max_log2,
    std::mt19937_64& rng) {
    const int n = parent.size();
    const int n_non_start = std::max(0, n - parent.n_starts);
    if (n_non_start <= 1) return parent;

    // Identify out-degree in parent DAG so surgical mutations can target leaf / top-tier hubs first!
    std::vector<int> out_deg(static_cast<size_t>(n), 0);
    for (int i = parent.n_starts; i < n; ++i) {
        int a = parent.ops[static_cast<size_t>(i)].a;
        int b = parent.ops[static_cast<size_t>(i)].b;
        if (a >= 0) out_deg[static_cast<size_t>(a)]++;
        if (b >= 0) out_deg[static_cast<size_t>(b)]++;
    }

    uint64_t mode = rng() % 100ULL;
    std::vector<uint8_t> keep(static_cast<size_t>(n), 1);

    if (mode < 55ULL) {
        // Surgical hill-climbing: replace 1-3 lowest-utility top-tier / leaf bank ops!
        int n_drop = std::min(n_non_start, static_cast<int>(1 + (rng() % 3ULL)));
        std::vector<std::pair<double, int>> scored;
        std::uniform_real_distribution<double> noise(0.0, 1.5);
        for (int i = parent.n_starts; i < n; ++i) {
            int u = (i < static_cast<int>(node_utility.size())) ? node_utility[static_cast<size_t>(i)] : 0;
            double prot = (parent.vals[static_cast<size_t>(i)] <= 3ULL) ? 50.0 : 0.0;
            prot += 3.0 * static_cast<double>(out_deg[static_cast<size_t>(i)]);
            scored.push_back({static_cast<double>(u) + prot + noise(rng), i});
        }
        std::sort(scored.begin(), scored.end());
        for (int k = 0; k < n_drop && k < static_cast<int>(scored.size()); ++k) {
            keep[static_cast<size_t>(scored[static_cast<size_t>(k)].second)] = 0;
        }
    } else if (mode < 80ULL) {
        // Deeper utility-weighted refresh: drop 3-6 low-utility nodes
        int n_drop = std::min(n_non_start, static_cast<int>(3 + (rng() % 4ULL)));
        std::vector<std::pair<double, int>> scored;
        std::uniform_real_distribution<double> noise(0.0, 2.5);
        for (int i = parent.n_starts; i < n; ++i) {
            int u = (i < static_cast<int>(node_utility.size())) ? node_utility[static_cast<size_t>(i)] : 0;
            double prot = (parent.vals[static_cast<size_t>(i)] <= 3ULL) ? 30.0 : 0.0;
            scored.push_back({static_cast<double>(u) + prot + noise(rng), i});
        }
        std::sort(scored.begin(), scored.end());
        for (int k = 0; k < n_drop && k < static_cast<int>(scored.size()); ++k) {
            keep[static_cast<size_t>(scored[static_cast<size_t>(k)].second)] = 0;
        }
    } else {
        // Foundation / mid-tier shake-up: cut after a mid point and re-grow top-tier hubs!
        int cut = parent.n_starts + std::max(2, (n_non_start * static_cast<int>(45 + (rng() % 35ULL))) / 100);
        for (int i = cut; i < n; ++i) keep[static_cast<size_t>(i)] = 0;
    }

    Bank child = prune_bank_to_mask(parent, keep);

    // Resize B by +/-0..2 within [min_size, max_size]
    int delta = static_cast<int>(rng() % 5ULL) - 2;
    int goal_n = std::max(min_size, std::min(max_size, n + delta));
    goal_n = std::min(38, std::max(child.size(), goal_n));

    // Promote a popular shared D1/D2 intermediate chain from elite rollouts!
    if (!promote_chains.empty() && (rng() % 2ULL) == 0ULL && child.size() + 1 <= goal_n) {
        const auto& chain = promote_chains[rng() % promote_chains.size()];
        for (const auto& step : chain) {
            if (child.size() >= goal_n) break;
            int ia = bank_find(child, std::get<0>(step));
            int ib = bank_find(child, std::get<1>(step));
            if (ia >= 0 && ib >= 0) {
                bank_try_push(child, ia, ib, std::get<2>(step), limit);
            }
        }
    }

    // Refill with half-width focused or broad scale-matched hubs!
    const double bits = static_cast<double>(std::max(16, target_bits));
    const double log2_l = std::log2(std::max<double>(4.0, static_cast<double>(limit)));
    const double cap_log2 = std::min(log2_l * 0.58, max_log2 + 1.5);
    const bool focus_half = (target_bits >= 44 && (rng() % 3ULL) != 0ULL);

    std::uniform_real_distribution<double> half_dist(
        std::max(6.0, bits * 0.34), std::max(8.0, std::min(cap_log2, bits * 0.49)));
    std::uniform_real_distribution<double> qtr_dist(
        std::max(4.0, bits * 0.14), std::max(6.5, bits * 0.32));
    std::uniform_real_distribution<double> full_dist(2.5, std::max(4.5, cap_log2));

    bool coprime = ((rng() % 5ULL) != 0ULL);
    while (child.size() < goal_n) {
        double g = 0.0;
        if (focus_half) {
            g = ((rng() % 3ULL) != 0ULL) ? qtr_dist(rng) : half_dist(rng);
        } else {
            g = full_dist(rng);
        }
        if (!bank_add_guided_step(child, g, limit, coprime, rng)) {
            if (!bank_add_guided_step(child, g * 0.5, limit, false, rng)) break;
        }
    }
    return child;
}

inline Bank crossover_banks(
    const Bank& a,
    const Bank& b,
    uint64_t limit,
    int min_size,
    int max_size,
    int target_bits,
    double max_log2,
    std::mt19937_64& rng) {
    int cut_a = a.n_starts + std::max(1, (a.size() - a.n_starts) / 2);
    if (cut_a > a.size()) cut_a = a.size();
    std::vector<uint8_t> keep(static_cast<size_t>(a.size()), 0);
    for (int i = 0; i < cut_a; ++i) keep[static_cast<size_t>(i)] = 1;
    Bank child = prune_bank_to_mask(a, keep);

    int goal_n = std::max(min_size, std::min(max_size, (a.size() + b.size()) / 2));
    goal_n = std::min(38, std::max(child.size(), goal_n));

    for (int i = b.n_starts; i < b.size() && child.size() < goal_n; ++i) {
        uint64_t va = b.vals[static_cast<size_t>(b.ops[static_cast<size_t>(i)].a)];
        uint64_t vb = b.vals[static_cast<size_t>(b.ops[static_cast<size_t>(i)].b)];
        int ia = bank_find(child, va);
        int ib = bank_find(child, vb);
        if (ia >= 0 && ib >= 0) {
            bank_try_push(child, ia, ib, b.ops[static_cast<size_t>(i)].op, limit);
        }
    }

    const double bits = static_cast<double>(std::max(16, target_bits));
    const double log2_l = std::log2(std::max<double>(4.0, static_cast<double>(limit)));
    const double cap_log2 = std::min(log2_l * 0.58, max_log2 + 1.5);
    std::uniform_real_distribution<double> log_dist(
        (target_bits >= 46) ? std::max(6.0, bits * 0.25) : 2.5,
        std::max(5.0, cap_log2));
    while (child.size() < goal_n) {
        double g = log_dist(rng);
        if (!bank_add_guided_step(child, g, limit, true, rng)) {
            if (!bank_add_guided_step(child, g * 0.5, limit, false, rng)) break;
        }
    }
    return child;
}

}  // namespace gpu_synth_v2
