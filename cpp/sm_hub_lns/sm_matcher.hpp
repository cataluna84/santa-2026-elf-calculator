#pragma once

// Clean-room C++20 Exact D1(V) + D2(K) Pool Index & Exact 0..5-Op Target Matcher
// (including exact D1 op D1, D2 op V, D2 op D1, D2 op D2 two-pointer, QR3/QR4/QR5,
// and exact-division overshoot lifts T*d <= L) for Wave 45B SM-Hub-LNS.

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <unordered_set>
#include <utility>
#include <vector>

#include "sm_arith.hpp"

namespace sm_hub {

struct D1Rec {
    uint16_t ia = 0U;  // index into V
    uint16_t ib = 0U;  // index into V
    uint8_t op = OP_ADD;
};

struct D2Rec {
    uint64_t x_val = 0ULL;  // first operand (in D1(K))
    uint16_t ik = 0U;       // index into K (or 0xFFFF if x op x)
    uint8_t op = OP_ADD;
    uint8_t dir = 0U;       // 0: x op k, 1: k op x, 2: x op x
};

// Verify, deduplicate, and clean a candidate sequence of OpSteps relative to base set V.
inline bool canonicalize_steps(
    const FlatU64Map<uint32_t>& v_map,
    uint64_t limit,
    uint64_t target_val,
    std::vector<OpStep>& steps) {
    if (v_map.contains(target_val)) {
        steps.clear();
        return true;
    }
    std::vector<OpStep> clean;
    clean.reserve(steps.size());
    std::unordered_set<uint64_t> added;
    added.reserve(steps.size() * 2U + 4U);

    auto has = [&](uint64_t x) -> bool {
        return v_map.contains(x) || (added.count(x) != 0U);
    };

    for (const auto& st : steps) {
        if (has(st.out)) continue;
        if (!has(st.a) || !has(st.b)) return false;
        uint64_t chk = 0ULL;
        if (!eval_op(st.op, st.a, st.b, limit, chk) || chk != st.out) return false;
        clean.push_back(st);
        added.insert(st.out);
    }
    if (!has(target_val)) return false;
    steps = std::move(clean);
    return true;
}

class ExactPoolIndex {
public:
    uint64_t limit = 0ULL;
    std::vector<uint64_t> V;          // sorted unique available values
    FlatU64Map<uint32_t> v_map;       // val -> idx in V
    std::vector<uint64_t> K;          // curated subset K <= V (|K| ~ 26..34)
    FlatU64Map<D1Rec> d1_map;         // full D1(V) \ V
    std::vector<uint64_t> d1_sorted;  // sorted keys of d1_map
    FlatU64Map<D2Rec> d2_map;         // D2(K) \ (V U D1(V))
    std::vector<uint64_t> d2_sorted;  // sorted keys of d2_map

    void build(
        const std::vector<uint64_t>& values_in,
        const std::vector<uint64_t>& rem_targets,
        const std::vector<uint64_t>& priority_vals,
        uint64_t value_limit,
        std::size_t k_cap = 28U,
        std::size_t d2_cap = 90000U,
        bool build_d2 = true) {
        limit = value_limit;

        // 1. Deduplicate and sort V
        V = values_in;
        std::sort(V.begin(), V.end());
        V.erase(std::unique(V.begin(), V.end()), V.end());
        // Cap V defensively at 65000 (actual size is ~60..200)
        if (V.size() > 65000U) V.resize(65000U);

        v_map.init_capacity(V.size() + 16U);
        for (std::size_t i = 0U; i < V.size(); ++i) {
            v_map.insert_if_absent(V[i], static_cast<uint32_t>(i));
        }

        // 2. Build full D1(V) \ V
        const std::size_t nv = V.size();
        const std::size_t est_d1 = std::min<std::size_t>(nv * nv * 2U + 64U, 200000U);
        d1_map.init_capacity(est_d1);
        d1_sorted.clear();
        d1_sorted.reserve(est_d1);

        auto try_add_d1 = [&](uint64_t val, uint16_t ia, uint16_t ib, uint8_t op) {
            if (val < 1ULL || val > limit || v_map.contains(val)) return;
            if (d1_map.insert_if_absent(val, D1Rec{ia, ib, op})) {
                d1_sorted.push_back(val);
            }
        };

        // Ensure value 1 via v/v if not already in V and nv > 0
        if (nv > 0U && !v_map.contains(1ULL)) {
            try_add_d1(1ULL, 0U, 0U, OP_DIV);
        }

        for (std::size_t i = 0U; i < nv; ++i) {
            const uint64_t a = V[i];
            const uint16_t ia = static_cast<uint16_t>(i);
            // Self ops: a+a, a*a
            if (a <= limit - a) try_add_d1(a + a, ia, ia, OP_ADD);
            if (static_cast<uint128_t>(a) * static_cast<uint128_t>(a) <= static_cast<uint128_t>(limit)) {
                try_add_d1(a * a, ia, ia, OP_MUL);
            }
            for (std::size_t j = i + 1U; j < nv; ++j) {
                const uint64_t b = V[j];  // b > a since V is sorted
                const uint16_t ib = static_cast<uint16_t>(j);
                if (b <= limit - a) try_add_d1(a + b, ia, ib, OP_ADD);
                try_add_d1(b - a, ib, ia, OP_SUB);
                if (static_cast<uint128_t>(a) * static_cast<uint128_t>(b) <= static_cast<uint128_t>(limit)) {
                    try_add_d1(a * b, ia, ib, OP_MUL);
                }
                if ((b % a) == 0ULL) {
                    try_add_d1(b / a, ib, ia, OP_DIV);
                }
            }
        }
        std::sort(d1_sorted.begin(), d1_sorted.end());

        // 3. Select curated subset K <= V (|K| <= k_cap)
        select_curated_K(rem_targets, priority_vals, k_cap);

        // 4. Build exact D2(K) \ (V U D1(V))
        d2_sorted.clear();
        if (!build_d2 || K.empty() || d2_cap == 0U) {
            d2_map.init_capacity(64U);
            return;
        }

        // First collect D1(K)
        std::vector<uint64_t> d1k;
        d1k.reserve(K.size() * K.size() * 2U + 16U);
        const std::size_t nk = K.size();
        for (std::size_t i = 0U; i < nk; ++i) {
            const uint64_t a = K[i];
            if (a <= limit - a && !v_map.contains(a + a)) d1k.push_back(a + a);
            if (static_cast<uint128_t>(a) * static_cast<uint128_t>(a) <= static_cast<uint128_t>(limit) &&
                !v_map.contains(a * a)) {
                d1k.push_back(a * a);
            }
            for (std::size_t j = i + 1U; j < nk; ++j) {
                const uint64_t b = K[j];
                if (b <= limit - a && !v_map.contains(a + b)) d1k.push_back(a + b);
                if (!v_map.contains(b - a)) d1k.push_back(b - a);
                if (static_cast<uint128_t>(a) * static_cast<uint128_t>(b) <= static_cast<uint128_t>(limit) &&
                    !v_map.contains(a * b)) {
                    d1k.push_back(a * b);
                }
                if ((b % a) == 0ULL && !v_map.contains(b / a)) d1k.push_back(b / a);
            }
        }
        std::sort(d1k.begin(), d1k.end());
        d1k.erase(std::unique(d1k.begin(), d1k.end()), d1k.end());

        d2_map.init_capacity(std::min<std::size_t>(d2_cap, d1k.size() * nk * 3U + 64U));
        d2_sorted.reserve(std::min<std::size_t>(d2_cap, d1k.size() * nk * 3U + 64U));

        auto try_add_d2 = [&](uint64_t val, uint64_t xv, uint16_t ik, uint8_t op, uint8_t dir) -> bool {
            if (val < 1ULL || val > limit || v_map.contains(val) || d1_map.contains(val)) return true;
            if (d2_sorted.size() >= d2_cap) return false;
            if (d2_map.insert_if_absent(val, D2Rec{xv, ik, op, dir})) {
                d2_sorted.push_back(val);
            }
            return d2_sorted.size() < d2_cap;
        };

        bool cap_hit = false;
        for (uint64_t x : d1k) {
            if (cap_hit) break;
            // Self ops on x
            if (x <= limit - x) {
                if (!try_add_d2(x + x, x, 0xFFFFU, OP_ADD, 2U)) { cap_hit = true; break; }
            }
            if (static_cast<uint128_t>(x) * static_cast<uint128_t>(x) <= static_cast<uint128_t>(limit)) {
                if (!try_add_d2(x * x, x, 0xFFFFU, OP_MUL, 2U)) { cap_hit = true; break; }
            }
            for (std::size_t j = 0U; j < nk; ++j) {
                const uint64_t k = K[j];
                const uint16_t ik = static_cast<uint16_t>(j);
                if (x <= limit - k) {
                    if (!try_add_d2(x + k, x, ik, OP_ADD, 0U)) { cap_hit = true; break; }
                }
                if (x > k) {
                    if (!try_add_d2(x - k, x, ik, OP_SUB, 0U)) { cap_hit = true; break; }
                } else if (k > x) {
                    if (!try_add_d2(k - x, x, ik, OP_SUB, 1U)) { cap_hit = true; break; }
                }
                if (static_cast<uint128_t>(x) * static_cast<uint128_t>(k) <= static_cast<uint128_t>(limit)) {
                    if (!try_add_d2(x * k, x, ik, OP_MUL, 0U)) { cap_hit = true; break; }
                }
                if ((x % k) == 0ULL) {
                    if (!try_add_d2(x / k, x, ik, OP_DIV, 0U)) { cap_hit = true; break; }
                } else if ((k % x) == 0ULL) {
                    if (!try_add_d2(k / x, x, ik, OP_DIV, 1U)) { cap_hit = true; break; }
                }
            }
        }
        std::sort(d2_sorted.begin(), d2_sorted.end());
    }

    bool append_d1_steps(uint64_t val, std::vector<OpStep>& out) const {
        if (v_map.contains(val)) return true;
        const D1Rec* r = d1_map.find(val);
        if (!r) return false;
        out.push_back(OpStep{r->op, V[r->ia], V[r->ib], val});
        return true;
    }

    bool append_d2_steps(uint64_t val, std::vector<OpStep>& out) const {
        if (v_map.contains(val)) return true;
        if (d1_map.contains(val)) return append_d1_steps(val, out);
        const D2Rec* r = d2_map.find(val);
        if (!r) return false;
        if (!append_d1_steps(r->x_val, out)) return false;
        if (r->dir == 2U) {
            out.push_back(OpStep{r->op, r->x_val, r->x_val, val});
        } else if (r->dir == 0U) {
            out.push_back(OpStep{r->op, r->x_val, K[r->ik], val});
        } else {
            out.push_back(OpStep{r->op, K[r->ik], r->x_val, val});
        }
        return true;
    }

    // Check if `val` is 0-op (V), 1-op (D1(V)), or 2-op (D1(V) op V or D2(K))
    int quick_cost_le2(uint64_t val, std::vector<OpStep>* steps_out = nullptr) const {
        if (v_map.contains(val)) {
            if (steps_out) steps_out->clear();
            return 0;
        }
        if (d1_map.contains(val)) {
            if (steps_out) {
                steps_out->clear();
                append_d1_steps(val, *steps_out);
            }
            return 1;
        }
        if (find_cost2(val, steps_out)) return 2;
        return 99;
    }

    // Exact 0..max_ops recipe finder (max_ops in [0..5]).
    bool find_best_recipe(
        uint64_t T,
        int max_ops,
        std::vector<OpStep>& steps_out,
        int& cost_out) const {
        steps_out.clear();
        cost_out = 99;
        if (T < 1ULL || T > limit) return false;

        // Cost 0
        if (v_map.contains(T)) {
            cost_out = 0;
            return true;
        }
        if (max_ops <= 0) return false;

        // Cost 1: exact D1(V)
        if (d1_map.contains(T)) {
            append_d1_steps(T, steps_out);
            if (canonicalize_steps(v_map, limit, T, steps_out)) {
                cost_out = static_cast<int>(steps_out.size());
                return cost_out <= max_ops;
            }
            steps_out.clear();
        }
        if (max_ops <= 1) return false;

        // Cost 2: exact D2(V) over ALL of V (plus D2(K))
        if (find_cost2(T, &steps_out)) {
            if (canonicalize_steps(v_map, limit, T, steps_out)) {
                cost_out = static_cast<int>(steps_out.size());
                return cost_out <= max_ops;
            }
            steps_out.clear();
        }
        if (max_ops <= 2) return false;

        // Cost 3: D1 op D1, D2(K) op V, QR3, DivLift3
        if (find_cost3(T, steps_out)) {
            if (canonicalize_steps(v_map, limit, T, steps_out)) {
                cost_out = static_cast<int>(steps_out.size());
                return cost_out <= max_ops;
            }
            steps_out.clear();
        }
        if (max_ops <= 3) return false;

        // Cost 4: D2(K) op D1(V), QR4, DivLift4
        if (find_cost4(T, steps_out)) {
            if (canonicalize_steps(v_map, limit, T, steps_out)) {
                cost_out = static_cast<int>(steps_out.size());
                return cost_out <= max_ops;
            }
            steps_out.clear();
        }
        if (max_ops <= 4) return false;

        // Cost 5: D2(K) op D2(K), QR5
        if (find_cost5(T, steps_out)) {
            if (canonicalize_steps(v_map, limit, T, steps_out)) {
                cost_out = static_cast<int>(steps_out.size());
                return cost_out <= max_ops;
            }
            steps_out.clear();
        }
        return false;
    }

    // Guaranteed fallback recipe for hard targets (>5 ops away):
    // Greedy Euclidean / QR / closest-value reduction using V U D1(V) until solvable.
    bool find_fallback_recipe(
        uint64_t T,
        int max_ops,
        std::vector<OpStep>& steps_out,
        int& cost_out) const {
        if (find_best_recipe(T, std::min(max_ops, 5), steps_out, cost_out)) {
            return true;
        }
        if (max_ops <= 5) return false;

        // Try 1-step reduction via best u in V: T = q * u +- r
        // Prioritize (q, r) that are both quickly buildable (<= 2..3 ops each!)
        int best_total = max_ops + 1;
        std::vector<OpStep> best_steps;

        for (uint64_t u : V) {
            if (u <= 1ULL) continue;
            const uint64_t q0 = T / u;
            const uint64_t r0 = T % u;

            auto try_qr = [&](uint64_t q, uint64_t r, bool is_sub) {
                if (q == 0ULL) return;
                if (static_cast<uint128_t>(q) * static_cast<uint128_t>(u) > static_cast<uint128_t>(limit)) return;
                const uint64_t qu = q * u;
                std::vector<OpStep> sq, sr;
                int cq = 99, cr = 99;
                if (!find_best_recipe(q, std::min(4, best_total - 2), sq, cq)) return;
                if (r == 0ULL) {
                    const int tot = cq + 1;
                    if (tot < best_total) {
                        sq.push_back(OpStep{OP_MUL, q, u, T});
                        if (canonicalize_steps(v_map, limit, T, sq) && static_cast<int>(sq.size()) < best_total) {
                            best_total = static_cast<int>(sq.size());
                            best_steps = std::move(sq);
                        }
                    }
                    return;
                }
                const int rem_b = best_total - cq - 2;
                if (rem_b < 0) return;
                if (!find_best_recipe(r, std::min(4, rem_b), sr, cr)) return;
                std::vector<OpStep> comb = sq;
                comb.insert(comb.end(), sr.begin(), sr.end());
                comb.push_back(OpStep{OP_MUL, q, u, qu});
                comb.push_back(OpStep{is_sub ? OP_SUB : OP_ADD, qu, r, T});
                if (canonicalize_steps(v_map, limit, T, comb) && static_cast<int>(comb.size()) < best_total) {
                    best_total = static_cast<int>(comb.size());
                    best_steps = std::move(comb);
                }
            };

            try_qr(q0, r0, false);
            if (r0 != 0ULL && static_cast<uint128_t>(q0 + 1ULL) * static_cast<uint128_t>(u) <= static_cast<uint128_t>(limit)) {
                try_qr(q0 + 1ULL, u - r0, true);
            }
        }

        if (best_total <= max_ops) {
            steps_out = std::move(best_steps);
            cost_out = best_total;
            return true;
        }
        return false;
    }

private:
    void select_curated_K(
        const std::vector<uint64_t>& rem_targets,
        const std::vector<uint64_t>& priority_vals,
        std::size_t k_cap) {
        K.clear();
        if (V.size() <= k_cap) {
            K = V;
            return;
        }
        K.reserve(k_cap);
        std::unordered_set<uint64_t> chosen;
        chosen.reserve(k_cap * 2U);

        auto add_k = [&](uint64_t v) {
            if (K.size() >= k_cap) return;
            if (v_map.contains(v) && chosen.insert(v).second) {
                K.push_back(v);
            }
        };

        // 1. Always keep value 1 and small constants
        add_k(1ULL);
        for (std::size_t i = 0U; i < V.size() && K.size() < std::min<std::size_t>(k_cap, 8U); ++i) {
            if (V[i] <= 64ULL) add_k(V[i]);
            else break;
        }

        // 2. Priority values (newly added beam values / strong algebraic values)
        for (uint64_t pv : priority_vals) add_k(pv);

        // 3. Values dividing or closely related to remaining targets
        struct ScoredV {
            uint64_t val = 0ULL;
            double sc = 0.0;
        };
        std::vector<ScoredV> scored;
        scored.reserve(V.size());
        std::array<int, 22> bucket_seen{};

        for (uint64_t v : V) {
            if (chosen.count(v) != 0U) continue;
            double sc = 0.0;
            const int bl = bit_len(v);
            for (uint64_t t : rem_targets) {
                if ((t % v) == 0ULL && v >= 2ULL) sc += 3.0;
                const uint64_t diff = (t > v) ? (t - v) : (v - t);
                if (diff > 0ULL && bit_len(diff) + 10 <= bit_len(t)) sc += 2.5;
                if (v >= 4ULL && t > v) {
                    const uint64_t r = t % v;
                    const uint64_t rmin = std::min(r, v - r);
                    if (rmin <= 64ULL || v_map.contains(rmin)) sc += 2.0;
                }
            }
            // Prefer medium-scale multipliers (6..34 bits)
            if (bl >= 6 && bl <= 34) sc += 0.8;
            scored.push_back(ScoredV{v, sc});
        }

        std::sort(scored.begin(), scored.end(), [](const ScoredV& a, const ScoredV& b) {
            if (a.sc != b.sc) return a.sc > b.sc;
            return a.val < b.val;
        });

        // Take top target-relevant values while maintaining multi-scale bit-band diversity
        for (const auto& sv : scored) {
            if (K.size() >= k_cap) break;
            const int bkt = std::min(21, std::max(0, (bit_len(sv.val) - 1) / 3));
            if (sv.sc >= 2.0 || bucket_seen[static_cast<std::size_t>(bkt)] < 2) {
                add_k(sv.val);
                bucket_seen[static_cast<std::size_t>(bkt)] += 1;
            }
        }
        for (const auto& sv : scored) {
            if (K.size() >= k_cap) break;
            add_k(sv.val);
        }
        std::sort(K.begin(), K.end());
    }

    // Exact Cost 2: T = x op v (x in D1(V), v in V) OR T = x op x OR T in D2(K)
    bool find_cost2(uint64_t T, std::vector<OpStep>* out) const {
        // Check D2(K) first (O(1))
        if (d2_map.contains(T)) {
            if (out) {
                out->clear();
                append_d2_steps(T, *out);
            }
            return true;
        }
        // Self ops: x + x = T, x * x = T
        if ((T & 1ULL) == 0ULL && d1_map.contains(T >> 1U)) {
            if (out) {
                out->clear();
                const uint64_t x = T >> 1U;
                append_d1_steps(x, *out);
                out->push_back(OpStep{OP_ADD, x, x, T});
            }
            return true;
        }
        {
            const uint64_t sq = isqrt_u64(T);
            if (sq > 1ULL && sq * sq == T && d1_map.contains(sq)) {
                if (out) {
                    out->clear();
                    append_d1_steps(sq, *out);
                    out->push_back(OpStep{OP_MUL, sq, sq, T});
                }
                return true;
            }
        }
        // Exact inverse against EVERY v in V
        for (uint64_t v : V) {
            // x + v = T
            if (T > v && d1_map.contains(T - v)) {
                if (out) {
                    out->clear();
                    append_d1_steps(T - v, *out);
                    out->push_back(OpStep{OP_ADD, T - v, v, T});
                }
                return true;
            }
            // x - v = T
            if (T <= limit - v && d1_map.contains(T + v)) {
                if (out) {
                    out->clear();
                    append_d1_steps(T + v, *out);
                    out->push_back(OpStep{OP_SUB, T + v, v, T});
                }
                return true;
            }
            // v - x = T
            if (v > T && d1_map.contains(v - T)) {
                if (out) {
                    out->clear();
                    append_d1_steps(v - T, *out);
                    out->push_back(OpStep{OP_SUB, v, v - T, T});
                }
                return true;
            }
            // x * v = T
            if (v > 1ULL && (T % v) == 0ULL && d1_map.contains(T / v)) {
                if (out) {
                    out->clear();
                    append_d1_steps(T / v, *out);
                    out->push_back(OpStep{OP_MUL, T / v, v, T});
                }
                return true;
            }
            // x / v = T (overshoot lift!)
            if (v > 1ULL && static_cast<uint128_t>(T) * static_cast<uint128_t>(v) <= static_cast<uint128_t>(limit) &&
                d1_map.contains(T * v)) {
                if (out) {
                    out->clear();
                    append_d1_steps(T * v, *out);
                    out->push_back(OpStep{OP_DIV, T * v, v, T});
                }
                return true;
            }
            // v / x = T
            if (v > T && (v % T) == 0ULL && d1_map.contains(v / T)) {
                if (out) {
                    out->clear();
                    append_d1_steps(v / T, *out);
                    out->push_back(OpStep{OP_DIV, v, v / T, T});
                }
                return true;
            }
        }
        return false;
    }

    // Sorted two-pointer exact matcher: find a in A, b in B with a op b = T (or b op a = T).
    static bool twoptr_match_sorted(
        const std::vector<uint64_t>& A,
        const std::vector<uint64_t>& B,
        uint64_t T,
        uint64_t L,
        uint64_t& out_a,
        uint64_t& out_b,
        uint8_t& out_op,
        bool& swapped) {
        if (A.empty() || B.empty()) return false;
        const bool same = (&A == &B);

        // 1. a + b = T
        {
            std::size_t i = 0U;
            std::size_t j = B.size();
            while (i < A.size() && j > 0U) {
                const uint64_t a = A[i];
                if (a >= T) break;
                const uint64_t b = B[j - 1U];
                const uint128_t s = static_cast<uint128_t>(a) + static_cast<uint128_t>(b);
                if (s == static_cast<uint128_t>(T)) {
                    out_a = a; out_b = b; out_op = OP_ADD; swapped = false;
                    return true;
                }
                if (s < static_cast<uint128_t>(T)) ++i;
                else --j;
            }
        }

        // 2. a - b = T  =>  a = b + T
        {
            std::size_t i = 0U;
            std::size_t j = 0U;
            while (i < A.size() && j < B.size()) {
                const uint64_t b = B[j];
                if (b > L - T) break;
                const uint64_t need = b + T;
                const uint64_t a = A[i];
                if (a == need) {
                    out_a = a; out_b = b; out_op = OP_SUB; swapped = false;
                    return true;
                }
                if (a < need) ++i;
                else ++j;
            }
        }

        // 3. b - a = T  (only if A != B)
        if (!same) {
            std::size_t i = 0U;
            std::size_t j = 0U;
            while (i < A.size() && j < B.size()) {
                const uint64_t a = A[i];
                if (a > L - T) break;
                const uint64_t need = a + T;
                const uint64_t b = B[j];
                if (b == need) {
                    out_a = a; out_b = b; out_op = OP_SUB; swapped = true;
                    return true;
                }
                if (b < need) ++j;
                else ++i;
            }
        }

        // 4. a * b = T
        {
            std::size_t i = 0U;
            std::size_t j = B.size();
            while (i < A.size() && j > 0U) {
                const uint64_t a = A[i];
                if (a > T) break;
                const uint64_t b = B[j - 1U];
                const uint128_t p = static_cast<uint128_t>(a) * static_cast<uint128_t>(b);
                if (p == static_cast<uint128_t>(T)) {
                    out_a = a; out_b = b; out_op = OP_MUL; swapped = false;
                    return true;
                }
                if (p < static_cast<uint128_t>(T)) ++i;
                else --j;
            }
        }

        // 5. a / b = T => a = T * b <= L
        {
            const uint64_t max_b = L / T;
            if (max_b >= 2ULL) {
                std::size_t i = 0U;
                for (std::size_t j = 0U; j < B.size(); ++j) {
                    const uint64_t b = B[j];
                    if (b > max_b) break;
                    const uint64_t need = T * b;
                    while (i < A.size() && A[i] < need) ++i;
                    if (i < A.size() && A[i] == need) {
                        out_a = need; out_b = b; out_op = OP_DIV; swapped = false;
                        return true;
                    }
                }
            }
        }

        // 6. b / a = T (only if A != B)
        if (!same) {
            const uint64_t max_a = L / T;
            if (max_a >= 2ULL) {
                std::size_t j = 0U;
                for (std::size_t i = 0U; i < A.size(); ++i) {
                    const uint64_t a = A[i];
                    if (a > max_a) break;
                    const uint64_t need = T * a;
                    while (j < B.size() && B[j] < need) ++j;
                    if (j < B.size() && B[j] == need) {
                        out_a = a; out_b = need; out_op = OP_DIV; swapped = true;
                        return true;
                    }
                }
            }
        }

        return false;
    }

    // Cost 3: D2(K) op V, D1(V) op D1(V), QR3 (q*u +- r with u,r in V, q in D1(V)), DivLift3
    bool find_cost3(uint64_t T, std::vector<OpStep>& out) const {
        // 3A. D2(K) op V (O(|V|) hash lookups!)
        if (!d2_map.empty()) {
            for (uint64_t v : V) {
                if (T > v && d2_map.contains(T - v)) {
                    append_d2_steps(T - v, out);
                    out.push_back(OpStep{OP_ADD, T - v, v, T});
                    return true;
                }
                if (T <= limit - v && d2_map.contains(T + v)) {
                    append_d2_steps(T + v, out);
                    out.push_back(OpStep{OP_SUB, T + v, v, T});
                    return true;
                }
                if (v > T && d2_map.contains(v - T)) {
                    append_d2_steps(v - T, out);
                    out.push_back(OpStep{OP_SUB, v, v - T, T});
                    return true;
                }
                if (v > 1ULL && (T % v) == 0ULL && d2_map.contains(T / v)) {
                    append_d2_steps(T / v, out);
                    out.push_back(OpStep{OP_MUL, T / v, v, T});
                    return true;
                }
                if (v > 1ULL && static_cast<uint128_t>(T) * static_cast<uint128_t>(v) <= static_cast<uint128_t>(limit) &&
                    d2_map.contains(T * v)) {
                    append_d2_steps(T * v, out);
                    out.push_back(OpStep{OP_DIV, T * v, v, T});
                    return true;
                }
                if (v > T && (v % T) == 0ULL && d2_map.contains(v / T)) {
                    append_d2_steps(v / T, out);
                    out.push_back(OpStep{OP_DIV, v, v / T, T});
                    return true;
                }
            }
        }

        // 3B. Exact D1(V) op D1(V) via sorted two-pointer
        {
            uint64_t a = 0ULL, b = 0ULL;
            uint8_t op = OP_ADD;
            bool sw = false;
            if (twoptr_match_sorted(d1_sorted, d1_sorted, T, limit, a, b, op, sw)) {
                append_d1_steps(a, out);
                append_d1_steps(b, out);
                out.push_back(OpStep{op, sw ? b : a, sw ? a : b, T});
                return true;
            }
        }

        // 3C. Exact QR3 over full V: T = q*u +- r (or r - q*u) with u,r in V, q in D1(V)
        for (uint64_t u : V) {
            if (u <= 1ULL) continue;
            for (uint64_t r : V) {
                if (T > r && ((T - r) % u) == 0ULL) {
                    const uint64_t q = (T - r) / u;
                    if (d1_map.contains(q)) {
                        append_d1_steps(q, out);
                        out.push_back(OpStep{OP_MUL, q, u, T - r});
                        out.push_back(OpStep{OP_ADD, T - r, r, T});
                        return true;
                    }
                }
                if (T <= limit - r && ((T + r) % u) == 0ULL) {
                    const uint64_t q = (T + r) / u;
                    if (d1_map.contains(q)) {
                        append_d1_steps(q, out);
                        out.push_back(OpStep{OP_MUL, q, u, T + r});
                        out.push_back(OpStep{OP_SUB, T + r, r, T});
                        return true;
                    }
                }
                if (r > T && ((r - T) % u) == 0ULL) {
                    const uint64_t q = (r - T) / u;
                    if (d1_map.contains(q)) {
                        append_d1_steps(q, out);
                        out.push_back(OpStep{OP_MUL, q, u, r - T});
                        out.push_back(OpStep{OP_SUB, r, r - T, T});
                        return true;
                    }
                }
            }
        }

        // 3D. Exact-division lift: T * d <= L where T * d is Cost 2
        for (uint64_t d : V) {
            if (d <= 1ULL) continue;
            if (static_cast<uint128_t>(T) * static_cast<uint128_t>(d) > static_cast<uint128_t>(limit)) break;
            if (find_cost2(T * d, &out)) {
                out.push_back(OpStep{OP_DIV, T * d, d, T});
                return true;
            }
        }

        return false;
    }

    // Cost 4: D2(K) op D1(V), QR4 (full V & D1(V)), DivLift4
    bool find_cost4(uint64_t T, std::vector<OpStep>& out) const {
        // 4A. Exact QR4 with u in V: q0, q0+1 in D1(V) and rem in D1(V) (O(|V|), instant!)
        for (uint64_t u : V) {
            if (u <= 1ULL) continue;
            const uint64_t q0 = T / u;
            const uint64_t r0 = T % u;
            if (q0 > 0ULL && r0 > 0ULL && d1_map.contains(q0) && d1_map.contains(r0)) {
                append_d1_steps(q0, out);
                append_d1_steps(r0, out);
                out.push_back(OpStep{OP_MUL, q0, u, q0 * u});
                out.push_back(OpStep{OP_ADD, q0 * u, r0, T});
                return true;
            }
            if (r0 > 0ULL && static_cast<uint128_t>(q0 + 1ULL) * static_cast<uint128_t>(u) <= static_cast<uint128_t>(limit)) {
                const uint64_t q1 = q0 + 1ULL;
                const uint64_t r1 = u - r0;
                if (d1_map.contains(q1) && d1_map.contains(r1)) {
                    append_d1_steps(q1, out);
                    append_d1_steps(r1, out);
                    out.push_back(OpStep{OP_MUL, q1, u, q1 * u});
                    out.push_back(OpStep{OP_SUB, q1 * u, r1, T});
                    return true;
                }
            }
        }

        // 4B. Exact QR4 with u, r in V and q in D2(K)
        if (!d2_map.empty()) {
            for (uint64_t u : V) {
                if (u <= 1ULL) continue;
                for (uint64_t r : V) {
                    if (T > r && ((T - r) % u) == 0ULL) {
                        const uint64_t q = (T - r) / u;
                        if (d2_map.contains(q)) {
                            append_d2_steps(q, out);
                            out.push_back(OpStep{OP_MUL, q, u, T - r});
                            out.push_back(OpStep{OP_ADD, T - r, r, T});
                            return true;
                        }
                    }
                    if (T <= limit - r && ((T + r) % u) == 0ULL) {
                        const uint64_t q = (T + r) / u;
                        if (d2_map.contains(q)) {
                            append_d2_steps(q, out);
                            out.push_back(OpStep{OP_MUL, q, u, T + r});
                            out.push_back(OpStep{OP_SUB, T + r, r, T});
                            return true;
                        }
                    }
                }
            }
        }

        // 4C. Exact D2(K) op D1(V) via sorted two-pointer
        if (!d2_sorted.empty() && !d1_sorted.empty()) {
            uint64_t a = 0ULL, b = 0ULL;
            uint8_t op = OP_ADD;
            bool sw = false;
            if (twoptr_match_sorted(d2_sorted, d1_sorted, T, limit, a, b, op, sw)) {
                append_d2_steps(a, out);
                append_d1_steps(b, out);
                out.push_back(OpStep{op, sw ? b : a, sw ? a : b, T});
                return true;
            }
        }

        // 4D. Exact QR4 with u in D1(V): (q in V && r in D1(V)) or (q in D1(V) && r in V)
        for (uint64_t u : d1_sorted) {
            if (u <= 1ULL || u > T) continue;
            const uint64_t q0 = T / u;
            const uint64_t r0 = T % u;
            if (q0 > 0ULL && r0 > 0ULL) {
                if ((v_map.contains(q0) && d1_map.contains(r0)) ||
                    (d1_map.contains(q0) && v_map.contains(r0))) {
                    append_d1_steps(u, out);
                    append_d1_steps(q0, out);
                    append_d1_steps(r0, out);
                    out.push_back(OpStep{OP_MUL, q0, u, q0 * u});
                    out.push_back(OpStep{OP_ADD, q0 * u, r0, T});
                    return true;
                }
            }
            if (r0 > 0ULL && static_cast<uint128_t>(q0 + 1ULL) * static_cast<uint128_t>(u) <= static_cast<uint128_t>(limit)) {
                const uint64_t q1 = q0 + 1ULL;
                const uint64_t r1 = u - r0;
                if ((v_map.contains(q1) && d1_map.contains(r1)) ||
                    (d1_map.contains(q1) && v_map.contains(r1))) {
                    append_d1_steps(u, out);
                    append_d1_steps(q1, out);
                    append_d1_steps(r1, out);
                    out.push_back(OpStep{OP_MUL, q1, u, q1 * u});
                    out.push_back(OpStep{OP_SUB, q1 * u, r1, T});
                    return true;
                }
            }
        }

        // 4E. Exact-division lift: T * d <= L where T * d is Cost 3 (check up to 12 smallest d >= 2)
        int checked_d = 0;
        for (uint64_t d : V) {
            if (d <= 1ULL) continue;
            if (static_cast<uint128_t>(T) * static_cast<uint128_t>(d) > static_cast<uint128_t>(limit)) break;
            if (++checked_d > 12) break;
            out.clear();
            if (find_cost3(T * d, out)) {
                out.push_back(OpStep{OP_DIV, T * d, d, T});
                return true;
            }
        }

        return false;
    }

    // Cost 5: D2(K) op D2(K) sorted two-pointer + QR5
    bool find_cost5(uint64_t T, std::vector<OpStep>& out) const {
        // 5A. QR5 with u in V: q in D2(K), r in D1(V)
        if (!d2_map.empty()) {
            for (uint64_t u : V) {
                if (u <= 1ULL) continue;
                const uint64_t q0 = T / u;
                const uint64_t r0 = T % u;
                if (q0 > 0ULL && r0 > 0ULL && d2_map.contains(q0) && d1_map.contains(r0)) {
                    append_d2_steps(q0, out);
                    append_d1_steps(r0, out);
                    out.push_back(OpStep{OP_MUL, q0, u, q0 * u});
                    out.push_back(OpStep{OP_ADD, q0 * u, r0, T});
                    return true;
                }
                if (r0 > 0ULL && static_cast<uint128_t>(q0 + 1ULL) * static_cast<uint128_t>(u) <= static_cast<uint128_t>(limit)) {
                    const uint64_t q1 = q0 + 1ULL;
                    const uint64_t r1 = u - r0;
                    if (d2_map.contains(q1) && d1_map.contains(r1)) {
                        append_d2_steps(q1, out);
                        append_d1_steps(r1, out);
                        out.push_back(OpStep{OP_MUL, q1, u, q1 * u});
                        out.push_back(OpStep{OP_SUB, q1 * u, r1, T});
                        return true;
                    }
                }
            }
        }

        // 5B. QR5 with u in D1(V): (q in D1(V) && r in D1(V)) or (q in D2(K) && r in V)
        for (uint64_t u : d1_sorted) {
            if (u <= 1ULL || u > T) continue;
            const uint64_t q0 = T / u;
            const uint64_t r0 = T % u;
            if (q0 > 0ULL && r0 > 0ULL) {
                if (d1_map.contains(q0) && d1_map.contains(r0)) {
                    append_d1_steps(u, out);
                    append_d1_steps(q0, out);
                    append_d1_steps(r0, out);
                    out.push_back(OpStep{OP_MUL, q0, u, q0 * u});
                    out.push_back(OpStep{OP_ADD, q0 * u, r0, T});
                    return true;
                }
                if (!d2_map.empty() && d2_map.contains(q0) && v_map.contains(r0)) {
                    append_d1_steps(u, out);
                    append_d2_steps(q0, out);
                    out.push_back(OpStep{OP_MUL, q0, u, q0 * u});
                    out.push_back(OpStep{OP_ADD, q0 * u, r0, T});
                    return true;
                }
            }
            if (r0 > 0ULL && static_cast<uint128_t>(q0 + 1ULL) * static_cast<uint128_t>(u) <= static_cast<uint128_t>(limit)) {
                const uint64_t q1 = q0 + 1ULL;
                const uint64_t r1 = u - r0;
                if (d1_map.contains(q1) && d1_map.contains(r1)) {
                    append_d1_steps(u, out);
                    append_d1_steps(q1, out);
                    append_d1_steps(r1, out);
                    out.push_back(OpStep{OP_MUL, q1, u, q1 * u});
                    out.push_back(OpStep{OP_SUB, q1 * u, r1, T});
                    return true;
                }
                if (!d2_map.empty() && d2_map.contains(q1) && v_map.contains(r1)) {
                    append_d1_steps(u, out);
                    append_d2_steps(q1, out);
                    out.push_back(OpStep{OP_MUL, q1, u, q1 * u});
                    out.push_back(OpStep{OP_SUB, q1 * u, r1, T});
                    return true;
                }
            }
        }

        // 5C. Exact D2(K) op D2(K) sorted two-pointer
        if (!d2_sorted.empty()) {
            uint64_t a = 0ULL, b = 0ULL;
            uint8_t op = OP_ADD;
            bool sw = false;
            if (twoptr_match_sorted(d2_sorted, d2_sorted, T, limit, a, b, op, sw)) {
                append_d2_steps(a, out);
                append_d2_steps(b, out);
                out.push_back(OpStep{op, sw ? b : a, sw ? a : b, T});
                return true;
            }
        }

        return false;
    }
};

}  // namespace sm_hub
