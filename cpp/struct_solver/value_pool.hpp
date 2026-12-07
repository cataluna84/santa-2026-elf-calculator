#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <queue>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "math_utils.hpp"
#include "../include/verifier.hpp"
#include "../scheduler/reg_sched.hpp"

namespace struct_solver {

// Precomputed shortest-chain table for small integers [1..MAX_SMALL] from starting_values.
struct SmallCostTable {
    static constexpr int MAX_SMALL = 4096;
    std::array<uint8_t, MAX_SMALL + 1> dist{};
    std::array<uint16_t, MAX_SMALL + 1> pa{};
    std::array<uint16_t, MAX_SMALL + 1> pb{};
    std::array<char, MAX_SMALL + 1> pop{};
    u64 limit = 0;
    bool built = false;

    void build(const std::vector<u64>& starts, u64 value_limit) {
        limit = value_limit;
        dist.fill(255);
        pa.fill(0);
        pb.fill(0);
        pop.fill(0);
        int cap = static_cast<int>(std::min<u64>(MAX_SMALL, value_limit));
        std::vector<int> frontier;
        frontier.reserve(512);

        auto push_init = [&](int v, uint8_t d, uint16_t a, uint16_t b, char op) {
            if (v < 1 || v > cap) return;
            if (dist[v] > d) {
                dist[v] = d;
                pa[v] = a;
                pb[v] = b;
                pop[v] = op;
                frontier.push_back(v);
            }
        };

        for (u64 sv : starts) {
            if (sv >= 1 && sv <= static_cast<u64>(cap)) {
                push_init(static_cast<int>(sv), 0, 0, 0, 'S');
            }
        }
        // Zero-dependency 1 = reg[0] / reg[0]
        if (!starts.empty() && cap >= 1 && dist[1] > 1) {
            push_init(1, 1, 0, 0, '1');
        }
        // Also 1-op pairs of large starts (e.g. s_i - s_j or s_i / s_j landing <= cap)
        for (size_t i = 0; i < starts.size(); ++i) {
            for (size_t j = 0; j < starts.size(); ++j) {
                u64 a = starts[i], b = starts[j];
                if (a > b && a - b <= static_cast<u64>(cap)) {
                    // Mark distance 1 with special sentinel 'X' (derived directly from starts)
                    int d = static_cast<int>(a - b);
                    if (dist[d] > 1) {
                        dist[d] = 1;
                        pa[d] = static_cast<uint16_t>(i);
                        pb[d] = static_cast<uint16_t>(j);
                        pop[d] = 'D';
                        frontier.push_back(d);
                    }
                }
                if (b > 0 && a % b == 0 && a / b <= static_cast<u64>(cap)) {
                    int q = static_cast<int>(a / b);
                    if (dist[q] > 1) {
                        dist[q] = 1;
                        pa[q] = static_cast<uint16_t>(i);
                        pb[q] = static_cast<uint16_t>(j);
                        pop[q] = 'Q';
                        frontier.push_back(q);
                    }
                }
            }
        }

        // Layered BFS over values with small distance (up to dist 5, bounded frontier)
        // Collect all nodes by distance layer so combinations are accurate.
        std::vector<int> known;
        known.reserve(cap + 1);
        for (int v = 1; v <= cap; ++v) {
            if (dist[v] <= 1) known.push_back(v);
        }

        auto try_add = [&](int res, int d_new, int a, int b, char op, std::vector<int>& next_layer) {
            if (res < 1 || res > cap) return;
            if (dist[res] > d_new) {
                dist[res] = static_cast<uint8_t>(d_new);
                pa[res] = static_cast<uint16_t>(a);
                pb[res] = static_cast<uint16_t>(b);
                pop[res] = op;
                next_layer.push_back(res);
            }
        };

        // Run up to 5 expansion rounds; keep active anchor set compact (<= 220 smallest/cheapest)
        for (int round = 0; round < 5; ++round) {
            std::sort(known.begin(), known.end(), [&](int x, int y) {
                if (dist[x] != dist[y]) return dist[x] < dist[y];
                return x < y;
            });
            size_t lim_a = std::min<size_t>(known.size(), 220);
            std::vector<int> next_layer;
            for (size_t i = 0; i < lim_a; ++i) {
                int a = known[i];
                int da = dist[a];
                if (da > 4) break;
                for (size_t j = i; j < lim_a; ++j) {
                    int b = known[j];
                    int db = dist[b];
                    int d_new = std::max(da, db) + 1;
                    if (d_new > 6) continue;
                    // Heuristic cost upper bound for chain length
                    int sum = a + b;
                    if (sum <= cap) try_add(sum, d_new, a, b, '+', next_layer);
                    if (b > a) try_add(b - a, d_new, b, a, '-', next_layer);
                    else if (a > b) try_add(a - b, d_new, a, b, '-', next_layer);
                    if (static_cast<u64>(a) * b <= static_cast<u64>(cap)) {
                        try_add(a * b, d_new, a, b, '*', next_layer);
                    }
                    if (b >= a && a > 0 && b % a == 0) try_add(b / a, d_new, b, a, '/', next_layer);
                    else if (a > b && b > 0 && a % b == 0) try_add(a / b, d_new, a, b, '/', next_layer);
                }
            }
            if (next_layer.empty()) break;
            for (int v : next_layer) known.push_back(v);
        }
        built = true;
    }

    int est_cost(u64 v) const noexcept {
        if (v == 0) return 0;
        if (v <= MAX_SMALL && dist[v] < 255) return dist[v];
        int bl = bit_len(v);
        return std::max(2, bl + std::popcount(v) / 2 - 2);
    }
};

// Acyclic candidate ValuePool backed by exact provenance checking.
struct ValuePool {
    std::vector<u64> starts;
    u64 limit = 0;
    std::vector<u64> vals;  // unique values in insertion order (starts first)
    std::unordered_set<u64> vset;

    ValuePool() = default;
    ValuePool(const std::vector<u64>& starting_values, u64 value_limit)
        : starts(starting_values), limit(value_limit) {
        vals.reserve(512);
        vset.reserve(1024);
        for (u64 sv : starts) {
            if (sv >= 1 && sv <= limit && vset.insert(sv).second) {
                vals.push_back(sv);
            }
        }
    }

    bool has(u64 v) const noexcept {
        return vset.find(v) != vset.end();
    }

    size_t non_start_count() const noexcept {
        return vals.size() - unique_starts_count();
    }

    size_t unique_starts_count() const noexcept {
        std::array<u64, 16> seen{};
        size_t n = 0;
        for (u64 sv : starts) {
            bool dup = false;
            for (size_t i = 0; i < n; ++i) {
                if (seen[i] == sv) { dup = true; break; }
            }
            if (!dup && n < seen.size()) seen[n++] = sv;
        }
        return n;
    }

    // Add value v ONLY if it is already present OR validly derivable in 1 op from current pool (or v==1 via s0/s0).
    bool add_checked(u64 v) {
        if (v == 0 || v > limit) return false;
        if (has(v)) return true;
        if (v == 1 && !starts.empty()) {
            vset.insert(1);
            vals.push_back(1);
            return true;
        }
        // Verify 1-op derivability from current vals (fast check)
        for (u64 a : vals) {
            if (a < v && has(v - a)) {
                vset.insert(v);
                vals.push_back(v);
                return true;
            }
            if (a > v && has(a - v)) {
                vset.insert(v);
                vals.push_back(v);
                return true;
            }
            if (v % a == 0 && has(v / a)) {
                vset.insert(v);
                vals.push_back(v);
                return true;
            }
            u128 prod = static_cast<u128>(v) * a;
            if (prod <= limit && has(static_cast<u64>(prod))) {
                vset.insert(v);
                vals.push_back(v);
                return true;
            }
        }
        return false;
    }

    // Direct trusted add when caller already checked a, b in pool and valid op -> v.
    bool emit_add(u64 a, u64 b) {
        u64 r = 0;
        if (!has(a) || !has(b) || !safe_add(a, b, limit, r)) return false;
        if (vset.insert(r).second) vals.push_back(r);
        return true;
    }

    bool emit_sub(u64 a, u64 b) {
        u64 r = 0;
        if (!has(a) || !has(b) || !safe_sub(a, b, limit, r)) return false;
        if (vset.insert(r).second) vals.push_back(r);
        return true;
    }

    bool emit_mul(u64 a, u64 b) {
        u64 r = 0;
        if (!has(a) || !has(b) || !safe_mul(a, b, limit, r)) return false;
        if (vset.insert(r).second) vals.push_back(r);
        return true;
    }

    bool emit_div(u64 a, u64 b) {
        u64 r = 0;
        if (!has(a) || !has(b) || !safe_div(a, b, limit, r)) return false;
        if (vset.insert(r).second) vals.push_back(r);
        return true;
    }

    bool ensure_one() {
        if (has(1)) return true;
        if (starts.empty()) return false;
        vset.insert(1);
        vals.push_back(1);
        return true;
    }

    // Fast check if x is reachable in 0 or 1 op from current pool.
    bool can_make_in_1(u64 x) const noexcept {
        if (x == 0 || x > limit) return false;
        if (has(x)) return true;
        if (x == 1 && !starts.empty()) return true;
        for (u64 a : vals) {
            if (a < x && has(x - a)) return true;
            if (a > x && has(a - x)) return true;
            if (x % a == 0 && has(x / a)) return true;
            u128 p = static_cast<u128>(x) * a;
            if (p <= limit && has(static_cast<u64>(p))) return true;
        }
        return false;
    }

    // Try to build x in <= 2 ops directly from current pool (returns true if built).
    bool try_build_in_2(u64 x) {
        if (x == 0 || x > limit) return false;
        if (add_checked(x)) return true;

        // Collect compact pool slice for fast 2-op check (prefer smaller/recent + all values if <= 200)
        const size_t n = vals.size();
        // 1) x = a * b +- c, or (a +- c) * b, or a + b +- c
        // Check multiplicative 2-op first: for each small/medium a in pool, check x = q*a +- c with q or c in pool
        for (size_t i = 0; i < n; ++i) {
            u64 a = vals[i];
            if (a <= 1) continue;
            // x = p +- a  where p = b * c (or b +- c) in 1 op? Check x +- a in 1 op!
            u64 u1 = 0, u2 = 0;
            if (safe_add(x, a, limit, u1) && can_make_in_1(u1)) {
                add_checked(u1);
                return emit_sub(u1, a);
            }
            if (safe_sub(x, a, limit, u2) && can_make_in_1(u2)) {
                add_checked(u2);
                return emit_add(u2, a);
            }
            // x = q * a  where q is 1-op!
            if (x % a == 0 && can_make_in_1(x / a)) {
                add_checked(x / a);
                return emit_mul(x / a, a);
            }
            // x = u / a  where u = x * a <= limit is 1-op!
            u128 prod = static_cast<u128>(x) * a;
            if (prod <= limit && can_make_in_1(static_cast<u64>(prod))) {
                add_checked(static_cast<u64>(prod));
                return emit_div(static_cast<u64>(prod), a);
            }
        }
        // Also check x +- 1 in 1 op if 1 is in pool (or 1 can be made)
        if (has(1)) {
            u64 u1 = 0, u2 = 0;
            if (safe_add(x, 1, limit, u1) && can_make_in_1(u1)) {
                add_checked(u1);
                return emit_sub(u1, 1);
            }
            if (safe_sub(x, 1, limit, u2) && can_make_in_1(u2)) {
                add_checked(u2);
                return emit_add(u2, 1);
            }
        }
        return false;
    }

    // Build x via SmallCostTable (recursive replay into pool).
    bool build_from_small_table(u64 x, const SmallCostTable& tbl) {
        if (has(x)) return true;
        if (add_checked(x)) return true;
        if (x > SmallCostTable::MAX_SMALL || tbl.dist[x] == 255) return false;
        char op = tbl.pop[x];
        if (op == 'S') return has(x);
        if (op == '1') return ensure_one();
        if (op == 'D') {
            return emit_sub(starts[tbl.pa[x]], starts[tbl.pb[x]]);
        }
        if (op == 'Q') {
            return emit_div(starts[tbl.pa[x]], starts[tbl.pb[x]]);
        }
        u64 a = tbl.pa[x], b = tbl.pb[x];
        if (!build_from_small_table(a, tbl) || !build_from_small_table(b, tbl)) return false;
        if (op == '+') return emit_add(a, b);
        if (op == '-') return emit_sub(a, b);
        if (op == '*') return emit_mul(a, b);
        if (op == '/') return emit_div(a, b);
        return false;
    }

    // Build any positive integer x <= limit using shortest of:
    //  0/1/2-op from pool, SmallCostTable, shifted-factorization, or ceiling-safe signed binary/NAF chain.
    bool ensure_value(u64 x, const SmallCostTable& tbl, int depth = 0) {
        if (x == 0 || x > limit) return false;
        if (has(x)) return true;
        if (add_checked(x)) return true;
        if (try_build_in_2(x)) return true;

        // If x is in small table and table distance is very small (<= 4), compare with binary/factor
        if (x <= SmallCostTable::MAX_SMALL && tbl.dist[x] <= 4) {
            if (build_from_small_table(x, tbl)) return true;
        }

        // Try shifted 2-factor decomposition for medium values (depth <= 2)
        if (depth <= 2 && x >= 16 && x <= (1ULL << 36)) {
            // Check small shifts c in pool (plus 0) for nice factorization x +- c = u * v
            int best_score = 1000000;
            u64 best_u = 0, best_v = 0, best_c = 0;
            int best_sign = 0; // +1: x = u*v - c, -1: x = u*v + c, 0: x = u*v

            std::vector<u64> cand_shifts;
            cand_shifts.push_back(0);
            for (u64 sv : vals) {
                if (sv <= 256 && sv < x) cand_shifts.push_back(sv);
                if (cand_shifts.size() >= 24) break;
            }
            if (cand_shifts.size() < 8) {
                for (u64 c : {1ULL, 2ULL, 3ULL, 4ULL, 5ULL, 6ULL, 8ULL, 9ULL}) {
                    if (c < x) cand_shifts.push_back(c);
                }
            }

            auto score_val = [&](u64 w) -> int {
                if (has(w)) return 0;
                if (can_make_in_1(w)) return 1;
                if (w <= SmallCostTable::MAX_SMALL && tbl.dist[w] < 255) return tbl.dist[w];
                return bit_len(w) + std::popcount(w) / 2;
            };

            for (u64 c : cand_shifts) {
                int c_cost = (c == 0) ? 0 : (score_val(c) + 1);
                if (c_cost >= best_score) continue;
                for (int sgn : {0, 1, -1}) {
                    if (c == 0 && sgn != 0) continue;
                    if (c != 0 && sgn == 0) continue;
                    u64 target_u = 0;
                    if (sgn == 0) target_u = x;
                    else if (sgn == 1) {
                        if (!safe_add(x, c, limit, target_u)) continue;
                    } else {
                        if (!safe_sub(x, c, limit, target_u)) continue;
                    }
                    // Quick factorize target_u (only if reasonable or small-prime divisible)
                    if (target_u < 16) continue;
                    std::vector<std::pair<u64, int>> pf;
                    u64 cof = trial_factor_bounded(target_u, 1024, pf);
                    if (cof > 1 && cof < target_u && cof <= (1ULL << 26)) {
                        auto pf2 = factorize(cof);
                        for (auto& kv : pf2) pf.push_back(kv);
                        cof = 1;
                    }
                    if (cof > 1 && pf.empty()) continue;
                    // Partition prime factors into balanced (u, v) near isqrt(target_u)
                    u64 sr = isqrt_u64(target_u);
                    u64 u = 1, v = target_u;
                    // Greedy descending assignment
                    std::vector<u64> atoms;
                    for (auto& [p, e] : pf) {
                        for (int k = 0; k < e; ++k) atoms.push_back(p);
                    }
                    if (cof > 1) atoms.push_back(cof);
                    if (atoms.size() < 2) continue;
                    std::sort(atoms.rbegin(), atoms.rend());
                    u64 a_acc = 1, b_acc = 1;
                    for (u64 f : atoms) {
                        if (a_acc <= b_acc) a_acc *= f;
                        else b_acc *= f;
                    }
                    u = std::min(a_acc, b_acc);
                    v = std::max(a_acc, b_acc);
                    (void)sr;
                    if (u <= 1 || v <= 1) continue;
                    int sc = score_val(u) + score_val(v) + 1 + c_cost;
                    if (sc < best_score) {
                        best_score = sc;
                        best_u = u;
                        best_v = v;
                        best_c = c;
                        best_sign = sgn;
                    }
                }
            }

            // Compare best factored score against NAF binary chain estimate
            int bin_est = bit_len(x) + std::popcount(x) / 2;
            if (best_u > 1 && best_score + 1 < bin_est) {
                if (ensure_value(best_u, tbl, depth + 1) && ensure_value(best_v, tbl, depth + 1)) {
                    u64 prod = best_u * best_v;
                    if (emit_mul(best_u, best_v)) {
                        if (best_sign == 0) return true;
                        if (ensure_value(best_c, tbl, depth + 1)) {
                            if (best_sign == 1) return emit_sub(prod, best_c);
                            else return emit_add(prod, best_c);
                        }
                    }
                }
            }
        }

        if (x <= SmallCostTable::MAX_SMALL && tbl.dist[x] < 255) {
            if (build_from_small_table(x, tbl)) return true;
        }

        // Fallback: ceiling-safe binary / NAF-like chain starting from best prefix already in pool!
        return ensure_binary_chain(x);
    }

    // Ceiling-safe binary double-and-add (with opportunistic reuse of any already-present prefix of x!)
    bool ensure_binary_chain(u64 x) {
        if (x == 0 || x > limit) return false;
        if (has(x)) return true;
        if (add_checked(x)) return true;
        if (!ensure_one()) return false;

        int bl = bit_len(x);
        // Find longest MSB prefix of x already in pool
        int start_shift = bl - 1;
        u64 cur = 1;
        for (int s = 1; s < bl; ++s) {
            u64 pref = x >> s;
            if (pref >= 1 && has(pref)) {
                cur = pref;
                start_shift = s;
                break;
            }
            // Also check pref + 1 if safe (ceiling-safe NAF prefix)
            if (pref + 1 <= limit && has(pref + 1)) {
                // Only use pref+1 if doubling down won't exceed limit!
                u128 test_hi = static_cast<u128>(pref + 1) << s;
                if (test_hi <= limit) {
                    // Actually we can do signed step at each bit; keep simple MSB prefix when exact
                }
            }
        }

        for (int s = start_shift - 1; s >= 0; --s) {
            // Double cur (guarding limit!)
            u64 nxt = 0;
            if (!safe_add(cur, cur, limit, nxt)) {
                // Should never happen because cur = x >> (s+1) => 2*cur <= x <= limit!
                return false;
            }
            emit_add(cur, cur);
            cur = nxt;
            if ((x >> s) & 1ULL) {
                if (!emit_add(cur, 1)) return false;
                cur += 1;
            }
        }
        return has(x);
    }

    // Build a set of positive integers jointly using greedy shortest-marginal-cost order
    // (each newly added value immediately becomes available as a 0/1-op building block for the rest!).
    void ensure_joint_set(std::vector<u64> req, const SmallCostTable& tbl) {
        // Deduplicate and remove already-present values
        std::sort(req.begin(), req.end());
        req.erase(std::unique(req.begin(), req.end()), req.end());
        std::vector<u64> pending;
        pending.reserve(req.size());
        for (u64 v : req) {
            if (v >= 1 && v <= limit && !has(v)) pending.push_back(v);
        }
        if (pending.empty()) return;

        // Iteratively pick the pending value with minimum marginal cost (0/1-op first, then smallest gap/factor)
        while (!pending.empty()) {
            // First greedily drain ALL 1-op reachable values!
            bool progressed = true;
            while (progressed && !pending.empty()) {
                progressed = false;
                for (size_t i = 0; i < pending.size(); ) {
                    if (add_checked(pending[i])) {
                        pending[i] = pending.back();
                        pending.pop_back();
                        progressed = true;
                    } else {
                        ++i;
                    }
                }
            }
            if (pending.empty()) break;

            // Pick smallest / cheapest remaining value (or one whose difference to an existing value is smallest!)
            size_t best_idx = 0;
            int best_score = 1000000000;
            u64 best_partner = 0;
            int best_mode = 0; // 0=direct, 1=partner+d, 2=partner-d, 3=partner*q
            u64 best_aux = 0;

            for (size_t i = 0; i < pending.size(); ++i) {
                u64 v = pending[i];
                int sc = (v <= SmallCostTable::MAX_SMALL && tbl.dist[v] < 255)
                             ? static_cast<int>(tbl.dist[v]) * 10
                             : (bit_len(v) * 12);
                if (sc < best_score) {
                    best_score = sc;
                    best_idx = i;
                    best_mode = 0;
                }
                // Check close additive/multiplicative neighbor in pool
                if (vals.size() <= 256) {
                    for (u64 u : vals) {
                        u64 diff = (v > u) ? (v - u) : (u - v);
                        if (diff > 0 && diff < v) {
                            int dsc = 10 + ((diff <= SmallCostTable::MAX_SMALL && tbl.dist[diff] < 255)
                                                ? static_cast<int>(tbl.dist[diff]) * 10
                                                : bit_len(diff) * 12);
                            if (dsc < best_score) {
                                best_score = dsc;
                                best_idx = i;
                                best_partner = u;
                                best_aux = diff;
                                best_mode = (v > u) ? 1 : 2;
                            }
                        }
                        if (u > 1 && v % u == 0) {
                            u64 q = v / u;
                            int qsc = 10 + ((q <= SmallCostTable::MAX_SMALL && tbl.dist[q] < 255)
                                                ? static_cast<int>(tbl.dist[q]) * 10
                                                : bit_len(q) * 12);
                            if (qsc < best_score) {
                                best_score = qsc;
                                best_idx = i;
                                best_partner = u;
                                best_aux = q;
                                best_mode = 3;
                            }
                        }
                    }
                }
            }

            u64 target = pending[best_idx];
            pending[best_idx] = pending.back();
            pending.pop_back();

            if (best_mode == 1 && ensure_value(best_aux, tbl)) {
                emit_add(best_partner, best_aux);
            } else if (best_mode == 2 && ensure_value(best_aux, tbl)) {
                emit_sub(best_partner, best_aux);
            } else if (best_mode == 3 && ensure_value(best_aux, tbl)) {
                emit_mul(best_partner, best_aux);
            }
            if (!has(target)) {
                ensure_value(target, tbl);
            }
        }
    }
};

// ============================================================================
// Exact Reachability-Preserving Greedy Node Pruner (O(|V|) per candidate drop)
// ============================================================================
// Given a valid value set V, discovers all legal cross-recipes inside V and
// greedily drops any non-start, non-target node whose removal still leaves
// ALL targets acyclically derivable from starting_values (+ 1 = s0/s0).
inline std::vector<u64> prune_value_set(const reg_sched::PuzzleSpec& spec,
                                        const std::vector<u64>& raw_vals) {
    reg_sched::ValueGraph vg = reg_sched::build_value_graph(spec, raw_vals, true);
    const int N = static_cast<int>(vg.values.size());
    if (N == 0) return {};

    std::vector<uint8_t> alive(N, 1);

    // Check if all targets are acyclically reachable from starts using only `alive` nodes.
    auto all_targets_reachable = [&]() -> bool {
        std::vector<uint8_t> reach(N, 0);
        int rem_targets = 0;
        for (int tid : vg.target_node_ids) {
            if (!alive[tid]) return false;
            ++rem_targets;
        }
        // Build quick adjacency from alive nodes
        std::vector<int> q;
        q.reserve(N);
        auto mark = [&](int u) {
            if (reach[u]) return;
            reach[u] = 1;
            if (vg.is_target[u]) --rem_targets;
            q.push_back(u);
        };
        for (int u = 0; u < N; ++u) {
            if (alive[u] && vg.is_start[u]) mark(u);
        }
        if (vg.has_unit_zero_dep && vg.unit_node >= 0 && alive[vg.unit_node]) {
            mark(vg.unit_node);
        }
        if (rem_targets <= 0) return true;

        // Iterative monotone closure (fast because N <= 350 and recipes per node is small)
        bool changed = true;
        while (changed && rem_targets > 0) {
            changed = false;
            for (int u = 0; u < N; ++u) {
                if (!alive[u] || reach[u]) continue;
                for (const auto& r : vg.recipes[u]) {
                    if (reach[r.a] && reach[r.b]) {
                        mark(u);
                        changed = true;
                        break;
                    }
                }
            }
        }
        return rem_targets <= 0;
    };

    if (!all_targets_reachable()) {
        return raw_vals;
    }

    // First remove unreachable non-start nodes (dead nodes)
    {
        // Backward reachability from targets along default acyclic recipes? Better: forward + greedy drop!
        std::vector<int> order;
        order.reserve(N);
        // Count how many recipes reference each node; try dropping least-used non-target nodes first
        std::vector<int> use_cnt(N, 0);
        for (int u = 0; u < N; ++u) {
            for (const auto& r : vg.recipes[u]) {
                use_cnt[r.a]++;
                use_cnt[r.b]++;
            }
        }
        for (int u = 0; u < N; ++u) {
            if (!vg.is_start[u] && !vg.is_target[u]) order.push_back(u);
        }
        std::sort(order.begin(), order.end(), [&](int x, int y) {
            if (use_cnt[x] != use_cnt[y]) return use_cnt[x] < use_cnt[y];
            return vg.values[x] > vg.values[y];
        });

        for (int u : order) {
            alive[u] = 0;
            if (!all_targets_reachable()) {
                alive[u] = 1;
            }
        }
    }

    std::vector<u64> out;
    out.reserve(N);
    for (int u = 0; u < N; ++u) {
        if (alive[u]) out.push_back(vg.values[u]);
    }
    return out;
}

// ============================================================================
// Bridge to reg_sched.hpp + Exact Double-Verification via verifier.hpp
// ============================================================================
struct CompiledProgram {
    bool valid = false;
    int ops = 1000000000;
    int peak_regs = 999;
    std::vector<santa2026::Instruction> program;
    std::vector<u64> value_set;
    std::string strategy;
    std::string error;
};

inline reg_sched::PuzzleSpec to_sched_spec(const santa2026::Puzzle& p) {
    reg_sched::PuzzleSpec spec;
    spec.starting_values.reserve(p.starting_values.size());
    for (int64_t v : p.starting_values) spec.starting_values.push_back(static_cast<u64>(v));
    spec.targets.reserve(p.targets.size());
    for (int64_t v : p.targets) spec.targets.push_back(static_cast<u64>(v));
    spec.value_limit = static_cast<u64>(p.value_limit);
    spec.num_registers = p.registers;
    return spec;
}

inline std::vector<santa2026::Instruction> convert_program(
    const std::vector<reg_sched::Instruction>& in) {
    std::vector<santa2026::Instruction> out;
    out.reserve(in.size());
    for (const auto& inst : in) {
        out.push_back(santa2026::Instruction{
            reg_sched::op_to_char(inst.op),
            static_cast<int>(inst.i),
            static_cast<int>(inst.j),
            static_cast<int>(inst.d)
        });
    }
    return out;
}

inline CompiledProgram compile_and_verify(const santa2026::Puzzle& puzzle,
                                          const std::vector<u64>& raw_vals,
                                          const std::string& strategy_name,
                                          double thorough_budget_ms = 60.0,
                                          u64 seed = 1,
                                          bool do_prune = true) {
    CompiledProgram out;
    out.strategy = strategy_name;
    reg_sched::PuzzleSpec spec = to_sched_spec(puzzle);

    std::vector<u64> vals = do_prune ? prune_value_set(spec, raw_vals) : raw_vals;

    // Fast schedule first (prefer fewer instructions while staying <= 48 registers)
    reg_sched::ScheduleOptions opts;
    opts.mode = reg_sched::Mode::Fast;
    opts.target_registers = spec.num_registers;
    opts.early_stop_at_target = true;
    opts.allow_cross_recipes = (vals.size() <= 900);
    opts.prune_dead_nodes = true;
    opts.minimize_peak_strictly = false;
    opts.max_recomputations = 0;
    opts.seed = seed;
    opts.verify = true;
    opts.check_competition_limits = true;

    reg_sched::ScheduleResult sr = reg_sched::schedule_value_set(spec, vals, opts);

    // If Fast failed 48-reg cap, escalate to Thorough with strict peak minimization!
    if (!sr.feasible) {
        opts.mode = reg_sched::Mode::Thorough;
        opts.minimize_peak_strictly = true;
        opts.early_stop_at_target = true;
        opts.time_budget_ms = thorough_budget_ms;
        opts.allow_cross_recipes = (vals.size() <= 900);
        opts.max_recomputations = 0;
        sr = reg_sched::schedule_value_set(spec, vals, opts);
    }
    // If Thorough was within 4 registers of feasible (e.g. peak 49..52), give recomputation repair a dedicated budget!
    if (!sr.feasible && sr.peak_registers <= spec.num_registers + 5) {
        for (int rc : {3, 8}) {
            if (sr.feasible) break;
            opts.max_recomputations = rc;
            opts.time_budget_ms = std::max(thorough_budget_ms, 180.0);
            sr = reg_sched::schedule_value_set(spec, vals, opts);
        }
    }

    if (!sr.feasible || !sr.verified) {
        out.error = sr.error.empty()
                        ? ("Schedule peak " + std::to_string(sr.peak_registers) + " > " +
                           std::to_string(spec.num_registers))
                        : sr.error;
        return out;
    }

    auto prog = convert_program(sr.program);
    auto vr = santa2026::verify_program(puzzle, prog, true);
    if (!vr.valid) {
        out.error = "verifier.hpp rejected: " + vr.error;
        return out;
    }

    out.valid = true;
    out.ops = vr.length;
    out.peak_regs = vr.peak_live_regs;
    out.program = std::move(prog);
    out.value_set = std::move(vals);
    return out;
}

}  // namespace struct_solver
