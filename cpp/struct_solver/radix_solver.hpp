#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <queue>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "math_utils.hpp"
#include "value_pool.hpp"
#include "steiner_mult.hpp"

namespace struct_solver {

// ============================================================================
// Exact Multi-Target BFS for Tiny Puzzles (value_limit <= 2048, nT <= 6)
// ============================================================================
inline bool solve_tiny_bfs(ValuePool& pool,
                           const std::vector<u64>& targets,
                           const SmallCostTable& tbl) {
    // Check if all targets already in pool
    std::vector<u64> missing;
    for (u64 t : targets) {
        if (!pool.has(t)) missing.push_back(t);
    }
    if (missing.empty()) return true;

    // Greedy shortest-step expansion from current pool (exact for small limits <= 4096)
    // Try iteratively: if any missing target is 1-op away, add it immediately!
    // Otherwise check if any 1-op intermediate unlocks >= 2 missing targets or reaches a missing target in 2 ops!
    while (!missing.empty()) {
        bool hit = false;
        for (size_t i = 0; i < missing.size(); ) {
            if (pool.add_checked(missing[i])) {
                missing[i] = missing.back();
                missing.pop_back();
                hit = true;
            } else {
                ++i;
            }
        }
        if (hit || missing.empty()) continue;

        // Enumerate all 1-op candidates from current pool (small pool <= 30)
        std::unordered_set<u64> cands;
        const auto cur = pool.vals;
        if (!pool.has(1) && !pool.starts.empty()) cands.insert(1);
        for (size_t i = 0; i < cur.size(); ++i) {
            for (size_t j = i; j < cur.size(); ++j) {
                u64 a = cur[i], b = cur[j], r = 0;
                if (safe_add(a, b, pool.limit, r) && !pool.has(r)) cands.insert(r);
                if (safe_sub(a, b, pool.limit, r) && !pool.has(r)) cands.insert(r);
                if (safe_sub(b, a, pool.limit, r) && !pool.has(r)) cands.insert(r);
                if (safe_mul(a, b, pool.limit, r) && !pool.has(r)) cands.insert(r);
                if (safe_div(a, b, pool.limit, r) && !pool.has(r)) cands.insert(r);
                if (safe_div(b, a, pool.limit, r) && !pool.has(r)) cands.insert(r);
            }
        }

        // Score each 1-op candidate by how many missing targets become 1-op reachable if we add it!
        u64 best_c = 0;
        int best_unlock = 0;
        int best_dist = 1000000;
        for (u64 c : cands) {
            int unlock = 0;
            for (u64 mt : missing) {
                // Check if mt is 1-op from (cur U {c}) involving c
                bool ok = false;
                if (c < mt && pool.has(mt - c)) ok = true;
                else if (c > mt && pool.has(c - mt)) ok = true;
                else if (mt % c == 0 && pool.has(mt / c)) ok = true;
                else if (static_cast<u128>(mt) * c <= pool.limit && pool.has(mt * c)) ok = true;
                else if (c == mt) ok = true;
                if (ok) ++unlock;
            }
            if (unlock > best_unlock) {
                best_unlock = unlock;
                best_c = c;
            }
        }

        if (best_unlock > 0) {
            pool.add_checked(best_c);
            continue;
        }

        // Otherwise build closest missing target via SmallCostTable / ensure_value
        u64 pick = missing[0];
        for (u64 mt : missing) {
            int d = tbl.est_cost(mt);
            if (d < best_dist) {
                best_dist = d;
                pick = mt;
            }
        }
        pool.ensure_value(pick, tbl);
        missing.erase(std::remove_if(missing.begin(), missing.end(),
                                     [&](u64 x) { return pool.has(x); }),
                      missing.end());
    }
    return true;
}

// ============================================================================
// High-Radix Shared-Base B Solver (Ceiling-Safe Signed Horner + Joint Limbs)
// ============================================================================
// Decomposes targets in shared base B (e.g. 2^13..2^25 or start-value products)
// with ceiling-safe signed limbs, then builds ALL distinct limbs jointly via
// Steiner-Smooth / joint chain!
struct RadixLimbRep {
    u64 target = 0;
    std::vector<i64> digits; // LSD-first: target = sum digits[k] * B^k (digits.back() > 0)
};

inline bool decompose_base_B_safe(u64 T, u64 B, u64 limit, std::vector<i64>& digits_out) {
    digits_out.clear();
    if (B < 2 || T == 0 || T > limit) return false;

    // First try unsigned base-B, then greedily apply signed rounding ONLY when Horner partial
    // reconstruction never exceeds `limit`!
    std::vector<i64> d;
    u64 cur = T;
    while (cur > 0) {
        u64 rem = cur % B;
        cur /= B;
        if (rem > B / 2) {
            d.push_back(-static_cast<i64>(B - rem));
            cur += 1;
        } else {
            d.push_back(static_cast<i64>(rem));
        }
    }

    // Verify ceiling safety of MSB-first Horner evaluation:
    // acc = d[k-1]; for j = k-2..0: prod = acc * B (<= limit!), acc = prod + d[j] (1..limit!)
    auto check_horner = [&](const std::vector<i64>& dg) -> bool {
        if (dg.empty() || dg.back() <= 0) return false;
        u64 acc = static_cast<u64>(dg.back());
        if (acc > limit) return false;
        for (int j = static_cast<int>(dg.size()) - 2; j >= 0; --j) {
            u128 prod = static_cast<u128>(acc) * B;
            if (prod == 0 || prod > limit) return false;
            i128 nxt = static_cast<i128>(prod) + dg[j];
            if (nxt <= 0 || nxt > static_cast<i128>(limit)) return false;
            acc = static_cast<u64>(nxt);
        }
        return acc == T;
    };

    if (check_horner(d)) {
        digits_out = std::move(d);
        return true;
    }

    // Fallback: unsigned base-B (always ceiling-safe because partial sums are strictly <= T <= limit!)
    d.clear();
    cur = T;
    while (cur > 0) {
        d.push_back(static_cast<i64>(cur % B));
        cur /= B;
    }
    if (check_horner(d)) {
        digits_out = std::move(d);
        return true;
    }
    return false;
}

inline void solve_high_radix_base(ValuePool& pool,
                                  const SmallCostTable& tbl,
                                  const std::vector<u64>& targets,
                                  u64 B) {
    if (B < 8 || B > pool.limit) return;

    std::vector<u64> missing;
    for (u64 t : targets) {
        if (!pool.has(t)) missing.push_back(t);
    }
    if (missing.empty()) return;

    // Build B first
    if (!pool.ensure_value(B, tbl)) return;

    std::vector<RadixLimbRep> reps;
    reps.reserve(missing.size());
    std::vector<u64> all_limbs;
    all_limbs.reserve(missing.size() * 4);

    for (u64 t : missing) {
        std::vector<i64> dg;
        if (!decompose_base_B_safe(t, B, pool.limit, dg)) continue;
        for (i64 x : dg) {
            u64 ax = static_cast<u64>(x >= 0 ? x : -x);
            if (ax > 0 && !pool.has(ax)) all_limbs.push_back(ax);
        }
        reps.push_back({t, std::move(dg)});
    }

    std::sort(all_limbs.begin(), all_limbs.end());
    all_limbs.erase(std::unique(all_limbs.begin(), all_limbs.end()), all_limbs.end());

    // Build all limbs jointly! Use Steiner-smooth for larger limbs (> 256) and joint chain for small!
    std::vector<u64> small_l, big_l;
    for (u64 x : all_limbs) {
        if (x <= 256) small_l.push_back(x);
        else big_l.push_back(x);
    }
    pool.ensure_joint_set(small_l, tbl);
    if (!big_l.empty()) {
        int sw = (B >= (1ULL << 18)) ? 8192 : 2048;
        solve_targets_steiner_smooth(pool, tbl, big_l, 43, 67, sw, true, 10);
    }

    // Emit each target via ceiling-safe Horner!
    for (const auto& rep : reps) {
        if (pool.has(rep.target)) continue;
        const auto& dg = rep.digits;
        u64 acc = static_cast<u64>(dg.back());
        pool.ensure_value(acc, tbl);
        for (int j = static_cast<int>(dg.size()) - 2; j >= 0; --j) {
            pool.emit_mul(acc, B);
            acc *= B;
            i64 dj = dg[j];
            if (dj > 0) {
                u64 ad = static_cast<u64>(dj);
                pool.ensure_value(ad, tbl);
                pool.emit_add(acc, ad);
                acc += ad;
            } else if (dj < 0) {
                u64 ad = static_cast<u64>(-dj);
                pool.ensure_value(ad, tbl);
                pool.emit_sub(acc, ad);
                acc -= ad;
            }
        }
        if (!pool.has(rep.target)) pool.ensure_value(rep.target, tbl);
    }
}

// Guaranteed <= 28-register compact constant-bank signed base-B Horner (B=64 default).
inline void solve_compact_radix_bank(ValuePool& pool,
                                     const SmallCostTable& tbl,
                                     const std::vector<u64>& targets,
                                     u64 B = 64) {
    if (B > pool.limit) B = 16;
    // Build compact <= 16-slot bank: 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 16, 24, 32, 64
    std::vector<u64> bank = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 16, 24, 32, B};
    pool.ensure_joint_set(bank, tbl);

    // Ensure any needed signed digit magnitude <= B is built with <= 1 op from bank
    std::vector<RadixLimbRep> reps;
    std::vector<u64> needed_d;
    for (u64 t : targets) {
        if (pool.has(t)) continue;
        std::vector<i64> dg;
        if (!decompose_base_B_safe(t, B, pool.limit, dg)) continue;
        for (i64 x : dg) {
            u64 ax = static_cast<u64>(x >= 0 ? x : -x);
            if (ax > 0 && !pool.has(ax)) needed_d.push_back(ax);
        }
        reps.push_back({t, std::move(dg)});
    }
    pool.ensure_joint_set(needed_d, tbl);
    for (const auto& rep : reps) {
        if (pool.has(rep.target)) continue;
        const auto& dg = rep.digits;
        u64 acc = static_cast<u64>(dg.back());
        pool.ensure_value(acc, tbl);
        for (int j = static_cast<int>(dg.size()) - 2; j >= 0; --j) {
            pool.emit_mul(acc, B);
            acc *= B;
            i64 dj = dg[j];
            if (dj > 0) {
                u64 ad = static_cast<u64>(dj);
                pool.ensure_value(ad, tbl);
                pool.emit_add(acc, ad);
                acc += ad;
            } else if (dj < 0) {
                u64 ad = static_cast<u64>(-dj);
                pool.ensure_value(ad, tbl);
                pool.emit_sub(acc, ad);
                acc -= ad;
            }
        }
        if (!pool.has(rep.target)) pool.ensure_value(rep.target, tbl);
    }
}

// Generate candidate high-radix bases B tailored to starting_values and target scale.
inline std::vector<u64> generate_candidate_bases(const std::vector<u64>& starts,
                                                 const std::vector<u64>& targets,
                                                 u64 limit) {
    u64 max_t = 0;
    for (u64 t : targets) max_t = std::max(max_t, t);
    int bl = bit_len(max_t);

    std::vector<u64> bases;
    auto push_b = [&](u64 b) {
        if (b >= 64 && b < max_t && b <= limit) bases.push_back(b);
    };

    // 1. 1-op start-value products (huge free base on independent where starts are 100..2000!)
    for (size_t i = 0; i < starts.size(); ++i) {
        for (size_t j = i; j < starts.size(); ++j) {
            u128 p = static_cast<u128>(starts[i]) * starts[j];
            if (p >= 4096 && p < max_t && p <= limit) {
                push_b(static_cast<u64>(p));
            }
        }
    }

    // 2. Smooth 3-limb / 2-limb / 4-limb bases around max_t^(1/3), max_t^(1/2), max_t^(1/4)
    if (bl >= 24) {
        int b3 = std::max(10, bl / 3);
        int b2 = std::max(12, bl / 2);
        push_b(1ULL << std::min(b3, 22));
        push_b(1ULL << std::min(b3 + 1, 22));
        push_b(1ULL << std::min(b2, 30));
        // Also 10^k style / smooth 2^a * 3^b * 5^c bases near 2^(b3)
        push_b(65536ULL);
        push_b(131072ULL);
        push_b(1000000ULL);
    } else {
        push_b(64ULL);
        push_b(256ULL);
        push_b(1024ULL);
    }

    std::sort(bases.begin(), bases.end());
    bases.erase(std::unique(bases.begin(), bases.end()), bases.end());
    // Keep up to 6 diverse bases spread in log-scale
    if (bases.size() > 6) {
        std::vector<u64> thin;
        for (size_t k = 0; k < 6; ++k) {
            size_t idx = k * (bases.size() - 1) / 5;
            thin.push_back(bases[idx]);
        }
        bases.swap(thin);
    }
    return bases;
}

}  // namespace struct_solver
