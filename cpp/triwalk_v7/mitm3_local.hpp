#pragma once

// Triwalk v6 — Move 14: Fast Mid-Tree Off1 x Off1 3-Op Exact MITM + Exact Division
// + Scale-Matched Bilinear (q*x +- r) & Exact-Div Bilinear ((q*x +- r) / d).
//
// 100% clean-room C++20, zero external dependencies, zero per-move heap churn
// (reusable StampedU64Map / StampedU64Set buffers).

#include "value_set.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

namespace triwalk {

struct Mitm3Candidate {
    std::vector<uint64_t> added;  // distinct values NOT in V_all deriving target T
    int kind = 0;                 // 1=D1, 2=V_op_D1, 3=Off1xOff1_pm, 4=Off1xOff1_mul, 5=Off1xOff1_div, 6=bilinear, 7=div_bilinear
    int cost() const noexcept { return static_cast<int>(added.size()); }
};

struct Mitm3MidtreeMove {
    std::vector<uint64_t> cand_V;
    uint64_t node_val = 0ULL;
    int freed_ops = 0;
    int added_ops = 0;
    int kind = 0;
    int net_saving() const noexcept { return freed_ops - added_ops; }
};

// Reusable preallocated flat open-addressed D1(V_sel) table + overlay for zero alloc churn.
struct Mitm3Table {
    uint64_t value_limit = 0ULL;
    bool has_starts = false;

    std::vector<uint64_t> V_all;     // full sorted unique prefix pool
    std::vector<uint64_t> V_sel;     // focused subset (|V_sel| <= 56)
    StampedU64Set V_set;             // membership for V_all

    // D1(V_sel): val -> packed (idx_a << 16) | (idx_b << 4) | op
    // (we only need val membership to emit ValueSet additions; packing also lets us verify/debug)
    StampedU64Map D1_map;
    std::vector<uint64_t> D1_vals;   // sorted unique D1 values (<= ~6400)
    uint64_t max_d1 = 0ULL;

    // Lightweight O(1)-clear temporary overlay (for multi-node frontier & hub synthesis!)
    bool has_overlay = false;
    std::vector<uint64_t> ov_V;
    StampedU64Set ov_V_set;
    StampedU64Map ov_D1_map;
    std::vector<uint64_t> ov_D1_vals;
    uint64_t ov_max_d1 = 0ULL;

    // Reusable scratch for focus selection
    StampedU64Set sel_seen;
    std::vector<uint64_t> focus_buf;

    static constexpr std::size_t kDefaultMaxV = 56;
    static constexpr std::size_t kDefaultMaxD1 = 6400;

    bool in_V(uint64_t v) const noexcept {
        return V_set.contains(v) || (has_overlay && ov_V_set.contains(v));
    }

    bool in_D1(uint64_t v) const noexcept {
        return D1_map.contains(v) || (has_overlay && ov_D1_map.contains(v));
    }

    uint64_t cur_max_d1() const noexcept {
        return (has_overlay && ov_max_d1 > max_d1) ? ov_max_d1 : max_d1;
    }

    void clear_overlay() noexcept {
        if (!has_overlay) return;
        has_overlay = false;
        ov_V.clear();
        ov_V_set.clear();
        ov_D1_map.clear();
        ov_D1_vals.clear();
        ov_max_d1 = 0ULL;
    }

    void build(
        const PuzzleContext& ctx,
        const std::vector<uint64_t>& prefix_pool,
        const std::vector<uint64_t>& focus_vals = {},
        std::size_t max_v = kDefaultMaxV,
        std::size_t max_d1_cap = kDefaultMaxD1) {
        clear_overlay();
        value_limit = ctx.value_limit;
        has_starts = ctx.has_starts;

        V_all.clear();
        V_all.reserve(prefix_pool.size() + ctx.unique_starts.size());
        for (uint64_t sv : ctx.unique_starts) {
            if (sv > 0ULL && sv <= value_limit) V_all.push_back(sv);
        }
        for (uint64_t v : prefix_pool) {
            if (v > 0ULL && v <= value_limit) V_all.push_back(v);
        }
        std::sort(V_all.begin(), V_all.end());
        V_all.erase(std::unique(V_all.begin(), V_all.end()), V_all.end());

        V_set.init(V_all.size() + 32);
        for (uint64_t v : V_all) V_set.insert(v);

        // Select top-max_v most relevant prefix values
        V_sel.clear();
        if (V_all.size() <= max_v) {
            V_sel = V_all;
        } else {
            V_sel.reserve(max_v);
            sel_seen.init(max_v + 32);
            auto add_sel = [&](uint64_t v) {
                if (V_sel.size() < max_v && sel_seen.insert(v)) V_sel.push_back(v);
            };
            // 1. All starts
            for (uint64_t sv : ctx.unique_starts) {
                if (V_set.contains(sv)) add_sel(sv);
            }
            // 2. Smallest 16 prefix values (crucial for shifts, small multipliers & exact divisors)
            const std::size_t n_small = std::min<std::size_t>(16, V_all.size());
            for (std::size_t i = 0; i < n_small; ++i) add_sel(V_all[i]);

            // 3. Closest-scale neighbors to each focus value, its sqrt, cbrt, and small quotients
            const int n_all = static_cast<int>(V_all.size());
            auto add_neighbors = [&](uint64_t probe, int radius) {
                if (probe == 0ULL || V_all.empty()) return;
                auto it = std::lower_bound(V_all.begin(), V_all.end(), probe);
                const int pos = static_cast<int>(it - V_all.begin());
                for (int d = -radius; d <= radius; ++d) {
                    const int idx = pos + d;
                    if (idx >= 0 && idx < n_all) add_sel(V_all[static_cast<std::size_t>(idx)]);
                }
            };
            for (uint64_t fv : focus_vals) {
                if (V_sel.size() >= max_v) break;
                add_neighbors(fv, 3);
                add_neighbors(isqrt_u64(fv), 2);
                const uint64_t cb = static_cast<uint64_t>(std::cbrt(static_cast<long double>(fv)));
                add_neighbors(cb, 1);
                for (std::size_t si = 0; si < std::min<std::size_t>(5, V_all.size()); ++si) {
                    const uint64_t sv = V_all[si];
                    if (sv >= 2ULL && fv > sv) add_neighbors(fv / sv, 1);
                }
            }

            // 4. Stratified geometric fill up to max_v
            if (V_sel.size() < max_v) {
                const std::size_t rem = max_v - V_sel.size();
                const std::size_t step = std::max<std::size_t>(1, V_all.size() / rem);
                for (std::size_t i = 0; i < V_all.size() && V_sel.size() < max_v; i += step) {
                    add_sel(V_all[i]);
                }
                for (std::size_t i = 0; i < V_all.size() && V_sel.size() < max_v; ++i) {
                    add_sel(V_all[i]);
                }
            }
            std::sort(V_sel.begin(), V_sel.end());
        }

        // Build flat open-addressed D1(V_sel)
        const std::size_t M = V_sel.size();
        const std::size_t est = std::min<std::size_t>(max_d1_cap + 64, std::max<std::size_t>(512, M * M * 2));
        D1_map.init(est);
        D1_vals.clear();
        D1_vals.reserve(std::min<std::size_t>(max_d1_cap, M * M * 2 + 16));
        max_d1_ = 0ULL;

        auto emit = [&](uint64_t z, uint32_t ia, uint32_t ib, uint32_t op_code) {
            if (z == 0ULL || z > value_limit || V_set.contains(z)) return;
            if (D1_vals.size() >= max_d1_cap) return;
            const uint64_t packed = (static_cast<uint64_t>(ia) << 16) |
                                    (static_cast<uint64_t>(ib) << 4) |
                                    static_cast<uint64_t>(op_code & 15U);
            if (D1_map.insert_if_absent(z, packed)) {
                D1_vals.push_back(z);
                if (z > max_d1_) max_d1_ = z;
            }
        };

        if (has_starts && !V_set.contains(1ULL)) emit(1ULL, 0U, 0U, 4U);

        for (std::size_t i = 0; i < M; ++i) {
            const uint64_t x = V_sel[i];
            if (x <= value_limit - x) emit(x + x, static_cast<uint32_t>(i), static_cast<uint32_t>(i), 0U);
            if (static_cast<u128>(x) * static_cast<u128>(x) <= static_cast<u128>(value_limit)) {
                emit(x * x, static_cast<uint32_t>(i), static_cast<uint32_t>(i), 2U);
            }
            bool add_ok = true;
            bool mul_ok = true;
            for (std::size_t j = i + 1; j < M; ++j) {
                const uint64_t y = V_sel[j];
                if (add_ok) {
                    if (x <= value_limit - y) emit(x + y, static_cast<uint32_t>(i), static_cast<uint32_t>(j), 0U);
                    else add_ok = false;
                }
                emit(y - x, static_cast<uint32_t>(j), static_cast<uint32_t>(i), 1U);
                if (mul_ok) {
                    const u128 p = static_cast<u128>(x) * static_cast<u128>(y);
                    if (p <= static_cast<u128>(value_limit)) {
                        emit(static_cast<uint64_t>(p), static_cast<uint32_t>(i), static_cast<uint32_t>(j), 2U);
                    } else {
                        mul_ok = false;
                    }
                }
                if (x >= 2ULL && x <= (y >> 1) &&
                    std::countr_zero(x) <= std::countr_zero(y) &&
                    (y % x) == 0ULL) {
                    emit(y / x, static_cast<uint32_t>(j), static_cast<uint32_t>(i), 3U);
                }
            }
        }
        std::sort(D1_vals.begin(), D1_vals.end());
        max_d1 = max_d1_;
    }

    void add_overlay(const std::vector<uint64_t>& vals, std::size_t max_ov_d1 = 2048) {
        if (!has_overlay) {
            has_overlay = true;
            ov_V.clear();
            ov_V_set.init(64);
            ov_D1_map.init(max_ov_d1 + 64);
            ov_D1_vals.clear();
            ov_max_d1 = 0ULL;
        }
        std::vector<uint64_t> fresh;
        fresh.reserve(vals.size());
        for (uint64_t v : vals) {
            if (v == 0ULL || v > value_limit) continue;
            if (!V_set.contains(v) && ov_V_set.insert(v)) {
                ov_V.push_back(v);
                fresh.push_back(v);
            }
        }
        if (fresh.empty()) return;
        std::sort(ov_V.begin(), ov_V.end());

        auto emit_ov = [&](uint64_t z) {
            if (z == 0ULL || z > value_limit) return;
            if (V_set.contains(z) || ov_V_set.contains(z) || D1_map.contains(z)) return;
            if (ov_D1_vals.size() >= max_ov_d1) return;
            if (ov_D1_map.insert_if_absent(z, 1ULL)) {
                ov_D1_vals.push_back(z);
                if (z > ov_max_d1) ov_max_d1 = z;
            }
        };

        auto pair_ops = [&](uint64_t a, uint64_t b) {
            if (a <= value_limit - b) emit_ov(a + b);
            if (a != b) emit_ov(a > b ? (a - b) : (b - a));
            const u128 p = static_cast<u128>(a) * static_cast<u128>(b);
            if (p <= static_cast<u128>(value_limit)) emit_ov(static_cast<uint64_t>(p));
            if (a > b && b >= 2ULL && (a % b) == 0ULL) emit_ov(a / b);
            else if (b > a && a >= 2ULL && (b % a) == 0ULL) emit_ov(b / a);
        };

        for (uint64_t nv : fresh) {
            if (nv <= value_limit - nv) emit_ov(nv + nv);
            if (static_cast<u128>(nv) * static_cast<u128>(nv) <= static_cast<u128>(value_limit)) {
                emit_ov(nv * nv);
            }
            for (uint64_t x : V_all) pair_ops(nv, x);
            for (uint64_t x : ov_V) {
                if (x != nv) pair_ops(nv, x);
            }
        }
        std::sort(ov_D1_vals.begin(), ov_D1_vals.end());
    }

    // Check if T is derivable in 1 op from FULL V_all U ov_V (covers values outside V_sel!)
    bool is_1op_from_full_V(uint64_t T) const noexcept {
        if (T == 0ULL || T > value_limit) return false;
        if (T == 1ULL && has_starts) return true;
        if (in_D1(T)) return true;
        const uint64_t L = value_limit;
        const uint64_t half_T = T >> 1;
        const uint64_t sq_T = isqrt_u64(T);
        const uint64_t max_add = L - T;
        const uint64_t max_mul = L / T;
        const int tz_T = std::countr_zero(T);

        auto scan_v = [&](const std::vector<uint64_t>& vec) -> bool {
            for (uint64_t a : vec) {
                if (a <= half_T && in_V(T - a)) return true;
                if (a <= max_add && in_V(T + a)) return true;
                if (a > T && in_V(a - T)) return true;
                if (a >= 2ULL && a <= sq_T && std::countr_zero(a) <= tz_T && (T % a) == 0ULL && in_V(T / a)) {
                    return true;
                }
                if (a >= 2ULL && a <= max_mul && in_V(T * a)) return true;
                if (a >= (T << 1) && T <= (L >> 1) && tz_T <= std::countr_zero(a) && (a % T) == 0ULL && in_V(a / T)) {
                    return true;
                }
            }
            return false;
        };
        if (scan_v(V_all)) return true;
        if (has_overlay && scan_v(ov_V)) return true;
        return false;
    }

    // Solve target T in <= max_cost (1..4) ops using:
    //   - 1-op full V_all
    //   - 2-op V_all op D1(V_sel) (all 4 ops + exact div)
    //   - 3-op EXACT Off1 x Off1 (+, -, *, and EXACT DIVISION!)
    //   - 2..4-op Scale-Matched Bilinear T = q*x +- r & Exact-Div Bilinear (q*x +- r)/d
    bool solve_target(
        uint64_t T,
        int max_cost,
        const StampedU64Map* tabu,
        bool strict_tabu,
        std::vector<Mitm3Candidate>& out_cands,
        int max_returned = 4) const {
        out_cands.clear();
        if (T == 0ULL || T > value_limit) return false;
        if (in_V(T)) {
            out_cands.push_back(Mitm3Candidate{{}, 0});
            return true;
        }
        if (max_cost < 1) return false;

        if (is_1op_from_full_V(T)) {
            out_cands.push_back(Mitm3Candidate{{T}, 1});
            return true;
        }
        if (max_cost < 2) return false;

        const uint64_t L = value_limit;
        auto is_tabu = [&](uint64_t v) -> bool {
            return strict_tabu && tabu != nullptr && tabu->contains(v);
        };

        int best_cost = max_cost + 1;
        auto push_cand = [&](std::initializer_list<uint64_t> seq, int kind) {
            std::vector<uint64_t> added;
            added.reserve(seq.size());
            for (uint64_t v : seq) {
                if (v == 0ULL || v > L) return;
                if (in_V(v)) continue;
                if (v != T && is_tabu(v)) return;
                bool dup = false;
                for (uint64_t e : added) {
                    if (e == v) { dup = true; break; }
                }
                if (!dup) added.push_back(v);
            }
            const int c = static_cast<int>(added.size());
            if (c == 0 || c > max_cost || c > best_cost) return;
            for (const auto& ex : out_cands) {
                if (ex.added == added) return;
            }
            if (c < best_cost) best_cost = c;
            out_cands.push_back(Mitm3Candidate{std::move(added), kind});
        };

        // --------------------------------------------------------------------
        // Step 2: 2-op V_all op D1 (all 4 ops including exact division!)
        // --------------------------------------------------------------------
        {
            auto check_d1_2 = [&](uint64_t u) {
                if (u == 0ULL || u > L || u == T || is_tabu(u)) return;
                if (in_D1(u)) push_cand({u, T}, 2);
            };
            if ((T & 1ULL) == 0ULL) check_d1_2(T >> 1);
            if (T >= 4ULL) {
                const uint64_t sq = isqrt_u64(T);
                if (sq * sq == T) check_d1_2(sq);
            }
            const uint64_t max_add = L - T;
            const uint64_t max_mul = L / T;
            const int tz_T = std::countr_zero(T);
            auto scan_v2 = [&](const std::vector<uint64_t>& vec) {
                for (uint64_t x : vec) {
                    if (static_cast<int>(out_cands.size()) >= max_returned && best_cost <= 2) return;
                    if (T > x) check_d1_2(T - x);
                    if (x <= max_add) check_d1_2(T + x);
                    if (x > T) check_d1_2(x - T);
                    if (x >= 2ULL && x <= (T >> 1) && std::countr_zero(x) <= tz_T && (T % x) == 0ULL) {
                        check_d1_2(T / x);
                    }
                    if (x >= (T << 1) && T <= (L >> 1) && tz_T <= std::countr_zero(x) && (x % T) == 0ULL) {
                        check_d1_2(x / T);
                    }
                    if (x >= 2ULL && x <= max_mul) check_d1_2(T * x);
                }
            };
            scan_v2(V_all);
            if (has_overlay) scan_v2(ov_V);
        }

        if (best_cost <= 2 || max_cost < 3) {
            finalize_cands(out_cands, max_returned);
            return !out_cands.empty();
        }

        // --------------------------------------------------------------------
        // Step 3: Exact 3-op Parallel Off1 x Off1 MITM (+, -, *, EXACT /)
        // Zero striding: complete scan over D1_vals (<= 6400 entries)!
        // --------------------------------------------------------------------
        const uint64_t md1 = cur_max_d1();
        if (md1 > 0ULL) {
            auto scan_d1_3 = [&](const std::vector<uint64_t>& vec) {
                if (vec.empty()) return;

                // 3a. EXACT DIVISION: d1_b / d1_a = T  <=>  d1_b = T * d1_a <= min(L, md1)
                const uint64_t max_div = std::min(L, md1) / T;
                if (max_div >= 2ULL) {
                    for (uint64_t x : vec) {
                        if (x > max_div) break;
                        if (x < 2ULL || is_tabu(x)) continue;
                        const uint64_t y = T * x;
                        if (y != x && !is_tabu(y) && in_D1(y)) {
                            push_cand({x, y, T}, 5);
                            if (static_cast<int>(out_cands.size()) >= max_returned * 2) return;
                        }
                    }
                }

                // 3b. ADDITION: d1_a + d1_b = T  (x in [max(1, T - md1), T/2])
                const uint64_t half_T = T >> 1;
                const uint64_t min_x_add = (T > md1) ? (T - md1) : 1ULL;
                if (min_x_add <= half_T) {
                    auto it = std::lower_bound(vec.begin(), vec.end(), min_x_add);
                    for (; it != vec.end() && *it <= half_T; ++it) {
                        const uint64_t x = *it;
                        if (is_tabu(x)) continue;
                        const uint64_t y = T - x;
                        if (y > 0ULL && !is_tabu(y) && in_D1(y)) {
                            push_cand({x, y, T}, 3);
                            if (static_cast<int>(out_cands.size()) >= max_returned * 2) return;
                        }
                    }
                }

                // 3c. SUBTRACTION: d1_a - d1_b = T  <=>  d1_a = T + d1_b (scan smaller tail!)
                if (vec.back() > T) {
                    auto it_hi = std::upper_bound(vec.begin(), vec.end(), T);
                    const std::ptrdiff_t hi_cnt = vec.end() - it_hi;
                    const uint64_t max_y_sub = (md1 > T) ? (md1 - T) : 0ULL;
                    auto it_lo_end = std::upper_bound(vec.begin(), vec.end(), max_y_sub);
                    const std::ptrdiff_t lo_cnt = it_lo_end - vec.begin();

                    if (hi_cnt <= lo_cnt) {
                        for (auto it = it_hi; it != vec.end(); ++it) {
                            const uint64_t x = *it;
                            if (is_tabu(x)) continue;
                            const uint64_t y = x - T;
                            if (!is_tabu(y) && in_D1(y)) {
                                push_cand({y, x, T}, 3);
                                if (static_cast<int>(out_cands.size()) >= max_returned * 2) return;
                            }
                        }
                    } else {
                        for (auto it = vec.begin(); it != it_lo_end; ++it) {
                            const uint64_t y = *it;
                            if (is_tabu(y)) continue;
                            const uint64_t x = T + y;
                            if (x <= L && !is_tabu(x) && in_D1(x)) {
                                push_cand({y, x, T}, 3);
                                if (static_cast<int>(out_cands.size()) >= max_returned * 2) return;
                            }
                        }
                    }
                }

                // 3d. MULTIPLICATION: d1_a * d1_b = T  (x in [max(2, ceil(T/md1)), isqrt(T)])
                const uint64_t sqT = isqrt_u64(T);
                const uint64_t min_x_mul = std::max<uint64_t>(2ULL, (T + md1 - 1ULL) / md1);
                if (min_x_mul <= sqT) {
                    const int tz_T = std::countr_zero(T);
                    auto it = std::lower_bound(vec.begin(), vec.end(), min_x_mul);
                    for (; it != vec.end() && *it <= sqT; ++it) {
                        const uint64_t x = *it;
                        if (is_tabu(x)) continue;
                        if (std::countr_zero(x) <= tz_T && (T % x) == 0ULL) {
                            const uint64_t y = T / x;
                            if (!is_tabu(y) && in_D1(y)) {
                                push_cand({x, y, T}, 4);
                                if (static_cast<int>(out_cands.size()) >= max_returned * 2) return;
                            }
                        }
                    }
                }
            };

            scan_d1_3(D1_vals);
            if (has_overlay && static_cast<int>(out_cands.size()) < max_returned * 2) {
                scan_d1_3(ov_D1_vals);
            }
        }

        // --------------------------------------------------------------------
        // Step 4: Scale-Matched Bilinear T = q * x +- r (2..4 ops for 50..60b!)
        //   - q in V U D1, r in V U D1 (with ceiling guard prod = q*x <= L!)
        //   - Plus Exact-Div Bilinear: T = (q * x +- r) / d for small d in V (3 ops)
        // --------------------------------------------------------------------
        if (best_cost > 3 || static_cast<int>(out_cands.size()) < max_returned) {
            auto probe_bilinear_vec = [&](const std::vector<uint64_t>& vec) {
                for (uint64_t x : vec) {
                    if (x < 2ULL || x > T) continue;
                    const uint64_t q0 = T / x;
                    const uint64_t r0 = T - q0 * x;
                    const uint64_t max_q = L / x;

                    // Floor pair (q0, r0): T = q0 * x + r0
                    if (q0 >= 2ULL && q0 <= max_q) {
                        const bool q_in_v = in_V(q0);
                        const bool q_in_d1 = !q_in_v && in_D1(q0);
                        if (q_in_v || q_in_d1) {
                            const uint64_t prod = q0 * x;
                            if (r0 == 0ULL) {
                                if (q_in_v) push_cand({T}, 6);
                                else push_cand({q0, T}, 6);
                            } else {
                                const bool r_in_v = in_V(r0);
                                const bool r_in_d1 = !r_in_v && in_D1(r0);
                                if (r_in_v || r_in_d1) {
                                    const int est_c = (q_in_d1 ? 1 : 0) + (r_in_d1 ? 1 : 0) +
                                                      (in_V(prod) ? 0 : 1) + 1;
                                    if (est_c <= max_cost && est_c <= best_cost) {
                                        if (q_in_d1 && r_in_d1) push_cand({q0, r0, prod, T}, 6);
                                        else if (q_in_d1) push_cand({q0, prod, T}, 6);
                                        else if (r_in_d1) push_cand({r0, prod, T}, 6);
                                        else push_cand({prod, T}, 6);
                                    }
                                }
                            }
                        }
                    }

                    // Ceiling pair (q1 = q0 + 1, r1 = q1*x - T): T = q1*x - r1 (ceiling-guarded!)
                    if (r0 > 0ULL && q0 < max_q) {
                        const uint64_t q1 = q0 + 1ULL;
                        const bool q_in_v = in_V(q1);
                        const bool q_in_d1 = !q_in_v && in_D1(q1);
                        if (q_in_v || q_in_d1) {
                            const uint64_t prod = q1 * x;
                            const uint64_t r1 = prod - T;
                            const bool r_in_v = in_V(r1);
                            const bool r_in_d1 = !r_in_v && in_D1(r1);
                            if (r_in_v || r_in_d1) {
                                const int est_c = (q_in_d1 ? 1 : 0) + (r_in_d1 ? 1 : 0) +
                                                  (in_V(prod) ? 0 : 1) + 1;
                                if (est_c <= max_cost && est_c <= best_cost) {
                                    if (q_in_d1 && r_in_d1) push_cand({q1, r1, prod, T}, 6);
                                    else if (q_in_d1) push_cand({q1, prod, T}, 6);
                                    else if (r_in_d1) push_cand({r1, prod, T}, 6);
                                    else push_cand({prod, T}, 6);
                                }
                            }
                        }
                    }
                }
            };

            probe_bilinear_vec(V_all);
            if (has_overlay) probe_bilinear_vec(ov_V);

            // Reverse Exact-Div Bilinear: T = (q * x +- r) / d  (3 ops: prod, T*d, T)
            if (max_cost >= 3 && best_cost >= 3) {
                const uint64_t max_d = L / T;
                int d_tried = 0;
                for (uint64_t d : V_all) {
                    if (d < 2ULL) continue;
                    if (d > max_d || d_tried >= 10) break;
                    ++d_tried;
                    const uint64_t T2 = T * d;
                    if (in_V(T2) || is_tabu(T2)) continue;
                    for (uint64_t x : V_all) {
                        if (x < 2ULL || x > T2) continue;
                        const uint64_t q0 = T2 / x;
                        const uint64_t r0 = T2 - q0 * x;
                        if (q0 >= 2ULL && in_V(q0)) {
                            const uint64_t prod = q0 * x;
                            if (r0 == 0ULL) {
                                push_cand({T2, T}, 7);
                            } else if (in_V(r0)) {
                                push_cand({prod, T2, T}, 7);
                            }
                        }
                        if (r0 > 0ULL && q0 < L / x) {
                            const uint64_t q1 = q0 + 1ULL;
                            if (in_V(q1)) {
                                const uint64_t prod = q1 * x;
                                const uint64_t r1 = prod - T2;
                                if (in_V(r1)) {
                                    push_cand({prod, T2, T}, 7);
                                }
                            }
                        }
                        if (best_cost <= 3 && static_cast<int>(out_cands.size()) >= max_returned) break;
                    }
                }
            }
        }

        finalize_cands(out_cands, max_returned);
        return !out_cands.empty();
    }

private:
    uint64_t max_d1_ = 0ULL;

    static void finalize_cands(std::vector<Mitm3Candidate>& out_cands, int max_returned) {
        if (out_cands.empty()) return;
        std::sort(out_cands.begin(), out_cands.end(),
                  [](const Mitm3Candidate& a, const Mitm3Candidate& b) {
                      if (a.cost() != b.cost()) return a.cost() < b.cost();
                      return a.kind < b.kind;
                  });
        if (static_cast<int>(out_cands.size()) > max_returned) {
            out_cands.resize(static_cast<std::size_t>(max_returned));
        }
    }
};

// ============================================================================
// Shared Exact Reverse-Topo Exclusive Cone & Descendant Bitset Helpers
// Used cleanly by Move 14 (mitm3), Move 15 (internal_lll), and Move 16 (midtree_rr)
// ============================================================================

namespace midtree_detail {

struct DagBitRow {
    std::vector<uint64_t> w;
    void reset(std::size_t nw) { w.assign(nw, 0ULL); }
    void set(int idx) noexcept {
        w[static_cast<std::size_t>(idx) >> 6] |= (1ULL << (static_cast<unsigned>(idx) & 63U));
    }
    bool test(int idx) const noexcept {
        return ((w[static_cast<std::size_t>(idx) >> 6] >> (static_cast<unsigned>(idx) & 63U)) & 1ULL) != 0ULL;
    }
    void or_with(const DagBitRow& o) noexcept {
        for (std::size_t i = 0; i < w.size(); ++i) w[i] |= o.w[i];
    }
};

struct DagReachInfo {
    int N = 0;
    std::size_t n_words = 0;
    std::vector<int> topo_pos;
    std::vector<DagBitRow> desc_bits;  // desc_bits[u] includes u and all descendants of u

    void build(const ClosureDag& dag) {
        N = static_cast<int>(dag.vals.size());
        n_words = (static_cast<std::size_t>(N) + 63ULL) >> 6;
        topo_pos.assign(static_cast<std::size_t>(N), N);
        for (std::size_t ti = 0; ti < dag.topo_order.size(); ++ti) {
            topo_pos[static_cast<std::size_t>(dag.topo_order[ti])] = static_cast<int>(ti);
        }
        desc_bits.resize(static_cast<std::size_t>(N));
        for (int i = 0; i < N; ++i) {
            desc_bits[static_cast<std::size_t>(i)].reset(n_words);
            desc_bits[static_cast<std::size_t>(i)].set(i);
        }
        for (int k = static_cast<int>(dag.topo_order.size()) - 1; k >= 0; --k) {
            const int u = dag.topo_order[static_cast<std::size_t>(k)];
            auto& du = desc_bits[static_cast<std::size_t>(u)];
            for (int ch : dag.children[static_cast<std::size_t>(u)]) {
                du.or_with(desc_bits[static_cast<std::size_t>(ch)]);
            }
        }
    }
};

// Compute exact joint exclusive upstream cone E(seed_nodes) in O(N):
//   - Starts with in_E[u] = 1 for every u in seed_nodes (excluding starts).
//   - In reverse topo order, a non-start, non-target node w (with >= 1 child) enters E
//     iff ALL of its children are already in E!
// Every node in E \ seed_nodes has ZERO consumers outside E and is NOT a target.
// Returns count of nodes in E (out_in_E has size N).
inline int compute_exclusive_cone_mask(
    const ClosureDag& dag,
    const std::vector<int>& seed_nodes,
    std::vector<uint8_t>& out_in_E) {
    const int N = static_cast<int>(dag.vals.size());
    out_in_E.assign(static_cast<std::size_t>(N), 0);
    int cnt = 0;
    for (int u : seed_nodes) {
        if (u >= 0 && u < N && !dag.is_start[static_cast<std::size_t>(u)] &&
            !out_in_E[static_cast<std::size_t>(u)]) {
            out_in_E[static_cast<std::size_t>(u)] = 1;
            ++cnt;
        }
    }
    for (int k = static_cast<int>(dag.topo_order.size()) - 1; k >= 0; --k) {
        const int w = dag.topo_order[static_cast<std::size_t>(k)];
        if (out_in_E[static_cast<std::size_t>(w)]) continue;
        if (dag.is_start[static_cast<std::size_t>(w)] || dag.is_target[static_cast<std::size_t>(w)]) continue;
        const auto& chs = dag.children[static_cast<std::size_t>(w)];
        if (chs.empty()) continue;
        bool all_in = true;
        for (int ch : chs) {
            if (!out_in_E[static_cast<std::size_t>(ch)]) {
                all_in = false;
                break;
            }
        }
        if (all_in) {
            out_in_E[static_cast<std::size_t>(w)] = 1;
            ++cnt;
        }
    }
    return cnt;
}

// Build guaranteed-acyclic safe prefix pool V_prefix = V \ (in_E U desc(anchor_nodes))
inline void extract_safe_prefix(
    const ClosureDag& dag,
    const DagReachInfo& ri,
    const std::vector<uint8_t>& in_E,
    const std::vector<int>& anchor_nodes,
    std::vector<uint64_t>& out_prefix) {
    DagBitRow forbid;
    forbid.reset(ri.n_words);
    for (int a : anchor_nodes) {
        if (a >= 0 && a < ri.N) forbid.or_with(ri.desc_bits[static_cast<std::size_t>(a)]);
    }
    out_prefix.clear();
    out_prefix.reserve(static_cast<std::size_t>(ri.N));
    for (int i = 0; i < ri.N; ++i) {
        if (!dag.reached[static_cast<std::size_t>(i)]) continue;
        if (dag.is_start[static_cast<std::size_t>(i)]) {
            out_prefix.push_back(dag.vals[static_cast<std::size_t>(i)]);
            continue;
        }
        if (in_E[static_cast<std::size_t>(i)] || forbid.test(i)) continue;
        out_prefix.push_back(dag.vals[static_cast<std::size_t>(i)]);
    }
}

}  // namespace midtree_detail

// ============================================================================
// Standalone Move 14: Mid-Tree Off1 x Off1 Exact-Div & Bilinear Cone Rewiring
// Targets internal mid-tree nodes AND targets with exclusive cone >= 3 ops!
// ============================================================================

inline std::vector<Mitm3MidtreeMove> find_mitm3_midtree_moves(
    const PuzzleContext& ctx,
    const ClosureDag& dag,
    Mitm3Table& mt,
    FastRng& rng,
    bool allow_neutral = true,
    int max_nodes_to_probe = 10,
    int max_returned = 6) {
    std::vector<Mitm3MidtreeMove> moves;
    const int N = static_cast<int>(dag.vals.size());
    if (N < 5) return moves;

    midtree_detail::DagReachInfo ri;
    ri.build(dag);

    struct NodeCone {
        int node = -1;
        int excl_ops = 0;
        bool is_internal = false;
        double score = 0.0;
    };
    std::vector<NodeCone> ranked;
    ranked.reserve(static_cast<std::size_t>(N));
    std::vector<uint8_t> in_E;

    for (int u = 0; u < N; ++u) {
        if (!dag.reached[static_cast<std::size_t>(u)] || dag.is_start[static_cast<std::size_t>(u)]) continue;
        const int freed = midtree_detail::compute_exclusive_cone_mask(dag, {u}, in_E);
        if (freed < (allow_neutral ? 3 : 4)) continue;
        const bool is_int = (dag.is_target[static_cast<std::size_t>(u)] == 0);
        // Slightly boost internal mid-tree hubs & high-exclusive-cost cones
        const double sc_val = static_cast<double>(freed) * 2.0 +
                              (is_int ? 1.5 : 0.0) +
                              0.5 * static_cast<double>(std::min(4, dag.consumer_count[static_cast<std::size_t>(u)])) +
                              rng.next_double() * 1.2;
        ranked.push_back(NodeCone{u, freed, is_int, sc_val});
    }
    if (ranked.empty()) return moves;

    std::sort(ranked.begin(), ranked.end(), [](const NodeCone& a, const NodeCone& b) {
        return a.score > b.score;
    });

    std::vector<uint64_t> prefix;
    std::vector<Mitm3Candidate> cands;
    StampedU64Map tabu_map;
    const int probe_lim = std::min<int>(max_nodes_to_probe, static_cast<int>(ranked.size()));

    for (int pi = 0; pi < probe_lim; ++pi) {
        const int u = ranked[static_cast<std::size_t>(pi)].node;
        const uint64_t T = dag.vals[static_cast<std::size_t>(u)];
        const int freed = midtree_detail::compute_exclusive_cone_mask(dag, {u}, in_E);
        if (freed < (allow_neutral ? 3 : 4)) continue;

        midtree_detail::extract_safe_prefix(dag, ri, in_E, {u}, prefix);
        if (prefix.size() < 2) continue;

        // Build tabu over old exclusive upstream helpers so neutral moves genuinely rewire!
        tabu_map.init(static_cast<std::size_t>(freed) + 8);
        for (int i = 0; i < N; ++i) {
            if (in_E[static_cast<std::size_t>(i)] && i != u) {
                tabu_map.insert_or_assign(dag.vals[static_cast<std::size_t>(i)], 1ULL);
            }
        }

        mt.build(ctx, prefix, {T}, Mitm3Table::kDefaultMaxV, Mitm3Table::kDefaultMaxD1);

        // First try strict improvement (max_cost = min(4, freed - 1)), no tabu needed
        const int strict_max = std::min(4, freed - 1);
        bool got_strict = false;
        if (strict_max >= 1 && mt.solve_target(T, strict_max, nullptr, false, cands, 2)) {
            for (const auto& cc : cands) {
                if (cc.cost() < freed) {
                    std::vector<uint64_t> cand_V;
                    cand_V.reserve(static_cast<std::size_t>(N - freed + cc.cost() + 4));
                    for (int i = 0; i < N; ++i) {
                        if (!dag.reached[static_cast<std::size_t>(i)]) continue;
                        if (in_E[static_cast<std::size_t>(i)]) continue;
                        cand_V.push_back(dag.vals[static_cast<std::size_t>(i)]);
                    }
                    cand_V.insert(cand_V.end(), cc.added.begin(), cc.added.end());
                    moves.push_back(Mitm3MidtreeMove{std::move(cand_V), T, freed, cc.cost(), cc.kind});
                    got_strict = true;
                    break;
                }
            }
        }

        // If neutral allowed and no strict improvement on this node, try tabu-enforced neutral basin hop!
        if (!got_strict && allow_neutral && freed <= 4 &&
            static_cast<int>(moves.size()) < max_returned) {
            if (mt.solve_target(T, freed, &tabu_map, true, cands, 1) && !cands.empty() &&
                cands[0].cost() == freed) {
                std::vector<uint64_t> cand_V;
                cand_V.reserve(static_cast<std::size_t>(N + 4));
                for (int i = 0; i < N; ++i) {
                    if (!dag.reached[static_cast<std::size_t>(i)]) continue;
                    if (in_E[static_cast<std::size_t>(i)]) continue;
                    cand_V.push_back(dag.vals[static_cast<std::size_t>(i)]);
                }
                cand_V.insert(cand_V.end(), cands[0].added.begin(), cands[0].added.end());
                moves.push_back(Mitm3MidtreeMove{std::move(cand_V), T, freed, cands[0].cost(), cands[0].kind});
            }
        }

        if (static_cast<int>(moves.size()) >= max_returned && moves[0].net_saving() > 0) break;
    }

    std::sort(moves.begin(), moves.end(), [](const Mitm3MidtreeMove& a, const Mitm3MidtreeMove& b) {
        if (a.net_saving() != b.net_saving()) return a.net_saving() > b.net_saving();
        return a.freed_ops > b.freed_ops;
    });
    if (static_cast<int>(moves.size()) > max_returned) {
        moves.resize(static_cast<std::size_t>(max_returned));
    }
    return moves;
}

}  // namespace triwalk
