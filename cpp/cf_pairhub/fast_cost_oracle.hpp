#pragma once

// Fast Multi-Level Value-Cost Oracle & Shared-Witness Synthesizer for CF-PairHub.
//
// Given any live pool V (small bank B in Cold mode, |V|<=48; or live DAG prefix V
// in Warm mode, |V|~120..300), builds exact open-addressing witness tables:
//   - Level 0: V (cost 0), plus sorted V_sorted and V_small (<= 2^26)
//   - Level 1: D1(V) (cost 1), plus sorted D1_sorted for O(log |D1|) nearest-hub lookup
//   - Level 2: D2(V) (cost 2, prioritized to [1, 2^25] + H-scale products in cold mode)
// Plus on-the-fly exact synthesis up to cost 5+ (D1 op V, D2 op V, bilinear v*q +/- r,
// Off1 x Off1 +/- D1, V-offset, and infallible quotient fallback).

#include "arith.hpp"
#include "cf_convergents.hpp"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <vector>

namespace cf_pairhub {

inline constexpr int kInfCost = 1000000;

struct D1Witness {
    uint64_t a = 0;
    uint64_t b = 0;
    Op op = Op::Add;
};

struct D2Witness {
    uint64_t a = 0;
    uint64_t b = 0;
    Op op = Op::Add;
    uint8_t cost = 2;  // 2: D1 op V; 3: D1 op D1
};

class FastCostOracle {
public:
    void build(
        const std::vector<uint64_t>& pool_vals,
        uint64_t value_limit,
        bool build_rich_d2 = true,
        std::size_t max_d2_entries = 220000) {
        limit_ = value_limit;
        v_list_.clear();
        v_small_.clear();
        v_map_.clear();
        d1_map_.clear();
        d2_map_.clear();
        d1_sorted_.clear();

        // 1. Deduplicate V
        v_map_.reserve(pool_vals.size() + 32);
        v_list_.reserve(pool_vals.size());
        for (uint64_t v : pool_vals) {
            if (v >= 1 && v <= limit_ && v_map_.emplace_if_absent(v, 1)) {
                v_list_.push_back(v);
            }
        }
        std::sort(v_list_.begin(), v_list_.end());
        for (uint64_t v : v_list_) {
            if (v <= (uint64_t{1} << 26)) v_small_.push_back(v);
        }

        // 2. Build exact D1(V)
        const std::size_t nv = v_list_.size();
        d1_map_.reserve(std::min<std::size_t>(nv * nv * 2 + 256, 262144));
        d1_sorted_.reserve(std::min<std::size_t>(nv * nv * 2 + 256, 262144));

        auto add_d1 = [&](uint64_t val, uint64_t a, uint64_t b, Op op) {
            if (val == 0 || val > limit_) return;
            if (v_map_.contains(val)) return;
            if (d1_map_.emplace_if_absent(val, D1Witness{a, b, op})) {
                d1_sorted_.push_back(val);
            }
        };

        // Ensure value 1 via v/v if not in V
        if (!v_list_.empty() && !v_map_.contains(1)) {
            add_d1(1, v_list_[0], v_list_[0], Op::Div);
        }

        for (std::size_t i = 0; i < nv; ++i) {
            uint64_t a = v_list_[i];
            // Self ops: a + a, a * a
            uint64_t r = 0;
            if (eval_op(Op::Add, a, a, limit_, r)) add_d1(r, a, a, Op::Add);
            if (eval_op(Op::Mul, a, a, limit_, r)) add_d1(r, a, a, Op::Mul);

            for (std::size_t j = i + 1; j < nv; ++j) {
                uint64_t b = v_list_[j];  // b > a since v_list_ is sorted
                if (eval_op(Op::Add, a, b, limit_, r)) add_d1(r, a, b, Op::Add);
                add_d1(b - a, b, a, Op::Sub);
                if (eval_op(Op::Mul, a, b, limit_, r)) add_d1(r, a, b, Op::Mul);
                if (b % a == 0) add_d1(b / a, b, a, Op::Div);
            }
        }
        std::sort(d1_sorted_.begin(), d1_sorted_.end());

        // 3. Build D2(V) prioritized to small values [1, 2^25] (plus H-scale products in cold mode)
        if (!build_rich_d2 || d1_sorted_.empty()) return;

        d2_map_.reserve(max_d2_entries);
        const uint64_t small_cap = uint64_t{1} << 25;

        // Collect bit-band stratified small/medium D1 entries across ALL bit lengths [1..25]
        std::vector<uint64_t> d1_small;
        if (nv <= 64) {
            d1_small.reserve(std::min<std::size_t>(d1_sorted_.size(), 8000));
            for (uint64_t x : d1_sorted_) {
                if (x <= small_cap) {
                    d1_small.push_back(x);
                    if (d1_small.size() >= 8000) break;
                }
            }
        } else {
            // Stratified across bit-lengths 1..25 (up to 180 per bit band -> ~3500 spanning full [1, 2^25]!)
            std::array<int, 27> band_cnt{};
            d1_small.reserve(4500);
            for (uint64_t x : d1_sorted_) {
                if (x > small_cap) break;
                int bl = bit_len(x);
                if (bl >= 1 && bl <= 25 && band_cnt[static_cast<std::size_t>(bl)] < 180) {
                    ++band_cnt[static_cast<std::size_t>(bl)];
                    d1_small.push_back(x);
                }
            }
        }

        auto add_d2 = [&](uint64_t val, uint64_t a, uint64_t b, Op op, uint8_t cost) -> bool {
            if (val == 0 || val > limit_) return false;
            if (v_map_.contains(val) || d1_map_.contains(val)) return false;
            if (d2_map_.size() >= max_d2_entries) return false;
            return d2_map_.emplace_if_absent(val, D2Witness{a, b, op, cost});
        };

        // Pass A: D1_small op V_small -> cost 2 (dense stratified coverage of [1, 2^25]!)
        const std::size_t v_small_lim = std::min<std::size_t>(v_small_.size(), 96);
        const std::size_t d1_pass_lim = d1_small.size();

        for (std::size_t di = 0; di < d1_pass_lim && d2_map_.size() < max_d2_entries; ++di) {
            uint64_t d = d1_small[di];
            uint64_t r = 0;
            // Self ops on d1: 2*d, d*d (cost 2!)
            if (d * 2 <= small_cap && eval_op(Op::Add, d, d, limit_, r)) {
                add_d2(r, d, d, Op::Add, 2);
            }
            if (eval_op(Op::Mul, d, d, limit_, r)) {
                if (r <= small_cap || nv <= 64) add_d2(r, d, d, Op::Mul, 2);
            }
            for (std::size_t vi = 0; vi < v_small_lim && d2_map_.size() < max_d2_entries; ++vi) {
                uint64_t v = v_small_[vi];
                if (eval_op(Op::Add, d, v, limit_, r) && r <= small_cap) {
                    add_d2(r, d, v, Op::Add, 2);
                }
                if (d > v && (d - v) <= small_cap) {
                    add_d2(d - v, d, v, Op::Sub, 2);
                } else if (v > d && (v - d) <= small_cap) {
                    add_d2(v - d, v, d, Op::Sub, 2);
                }
                if (eval_op(Op::Mul, d, v, limit_, r)) {
                    if (r <= small_cap || (nv <= 64 && r <= (uint64_t{1} << 46))) {
                        add_d2(r, d, v, Op::Mul, 2);
                    }
                }
                if (v > 1 && d % v == 0) add_d2(d / v, d, v, Op::Div, 2);
                if (d > 1 && v % d == 0) add_d2(v / d, v, d, Op::Div, 2);
            }
        }

        // Pass B (cold mode only, small |V|): also allow D1_small * D1_small -> cost 3 for [1, 2^25]
        if (nv <= 52 && d2_map_.size() < max_d2_entries) {
            const std::size_t d1_tiny_lim = std::min<std::size_t>(d1_small.size(), 450);
            for (std::size_t i = 0; i < d1_tiny_lim && d2_map_.size() < max_d2_entries; ++i) {
                uint64_t a = d1_small[i];
                for (std::size_t j = i + 1; j < d1_tiny_lim && d2_map_.size() < max_d2_entries; ++j) {
                    uint64_t b = d1_small[j];
                    uint64_t r = 0;
                    if (eval_op(Op::Mul, a, b, limit_, r) && r <= small_cap) {
                        add_d2(r, a, b, Op::Mul, 3);
                    }
                    if (a + b <= small_cap && eval_op(Op::Add, a, b, limit_, r)) {
                        add_d2(r, a, b, Op::Add, 3);
                    }
                    if (b > a && (b - a) <= small_cap) {
                        add_d2(b - a, b, a, Op::Sub, 3);
                    }
                }
            }
        }
    }

    uint64_t limit() const noexcept { return limit_; }
    const std::vector<uint64_t>& v_list() const noexcept { return v_list_; }
    const std::vector<uint64_t>& v_small() const noexcept { return v_small_; }
    const std::vector<uint64_t>& d1_sorted() const noexcept { return d1_sorted_; }
    std::size_t d1_size() const noexcept { return d1_map_.size(); }
    std::size_t d2_size() const noexcept { return d2_map_.size(); }

    bool in_v(uint64_t x) const noexcept { return v_map_.contains(x); }
    bool in_d1(uint64_t x) const noexcept { return d1_map_.contains(x); }

    // Ultra-fast table-only cost estimate (0, 1, 2, 3, or heuristic fallback).
    int quick_cost(uint64_t x) const noexcept {
        if (x == 0) return 0;
        if (v_map_.contains(x)) return 0;
        if (d1_map_.contains(x)) return 1;
        if (const D2Witness* w = d2_map_.find(x)) return static_cast<int>(w->cost);
        int bl = bit_len(x);
        if (bl <= 16) return 3;
        if (bl <= 24) return 3;
        if (bl <= 32) return 4;
        if (bl <= 44) return 5;
        return 6;
    }

    // Exact 0/1/2 lookup including on-the-fly D1 op V for arbitrary 60-bit values.
    int exact_cost_le2(uint64_t x, D2Witness* out_w = nullptr) const noexcept {
        if (x == 0) return 0;
        if (v_map_.contains(x)) return 0;
        if (d1_map_.contains(x)) return 1;
        if (const D2Witness* w = d2_map_.find(x)) {
            if (w->cost == 2) {
                if (out_w) *out_w = *w;
                return 2;
            }
        }
        // On-the-fly exact D1 op V check (handles arbitrary 60-bit x!)
        for (uint64_t v : v_list_) {
            if (x > v && d1_map_.contains(x - v)) {
                if (out_w) *out_w = D2Witness{x - v, v, Op::Add, 2};
                return 2;
            }
            if (x <= limit_ - v && d1_map_.contains(x + v)) {
                if (out_w) *out_w = D2Witness{x + v, v, Op::Sub, 2};
                return 2;
            }
            if (v > x && d1_map_.contains(v - x)) {
                if (out_w) *out_w = D2Witness{v, v - x, Op::Sub, 2};
                return 2;
            }
            if (v > 1 && x % v == 0 && d1_map_.contains(x / v)) {
                if (out_w) *out_w = D2Witness{x / v, v, Op::Mul, 2};
                return 2;
            }
            uint64_t prod = 0;
            if (v > 1 && mul_fits(x, v, limit_, prod) && d1_map_.contains(prod)) {
                if (out_w) *out_w = D2Witness{prod, v, Op::Div, 2};
                return 2;
            }
        }
        return kInfCost;
    }

    // Find up to `k` nearest values in V around `target` via binary search.
    void nearest_in_v(uint64_t target, int k, std::vector<uint64_t>& out) const {
        out.clear();
        if (v_list_.empty()) return;
        auto it = std::lower_bound(v_list_.begin(), v_list_.end(), target);
        std::size_t pos = static_cast<std::size_t>(it - v_list_.begin());
        int lo = static_cast<int>(pos) - 1;
        int hi = static_cast<int>(pos);
        while (static_cast<int>(out.size()) < k && (lo >= 0 || hi < static_cast<int>(v_list_.size()))) {
            bool pick_lo = false;
            if (lo >= 0 && hi < static_cast<int>(v_list_.size())) {
                uint64_t dlo = target - v_list_[static_cast<std::size_t>(lo)];
                uint64_t dhi = v_list_[static_cast<std::size_t>(hi)] - target;
                pick_lo = (dlo <= dhi);
            } else if (lo >= 0) {
                pick_lo = true;
            }
            if (pick_lo) {
                out.push_back(v_list_[static_cast<std::size_t>(lo--)]);
            } else {
                out.push_back(v_list_[static_cast<std::size_t>(hi++)]);
            }
        }
    }

    // Find up to `k` nearest values in D1 around `target` via O(log |D1|) binary search.
    void nearest_in_d1(uint64_t target, int k, std::vector<uint64_t>& out) const {
        out.clear();
        if (d1_sorted_.empty()) return;
        auto it = std::lower_bound(d1_sorted_.begin(), d1_sorted_.end(), target);
        std::size_t pos = static_cast<std::size_t>(it - d1_sorted_.begin());
        int lo = static_cast<int>(pos) - 1;
        int hi = static_cast<int>(pos);
        while (static_cast<int>(out.size()) < k && (lo >= 0 || hi < static_cast<int>(d1_sorted_.size()))) {
            bool pick_lo = false;
            if (lo >= 0 && hi < static_cast<int>(d1_sorted_.size())) {
                uint64_t dlo = target - d1_sorted_[static_cast<std::size_t>(lo)];
                uint64_t dhi = d1_sorted_[static_cast<std::size_t>(hi)] - target;
                pick_lo = (dlo <= dhi);
            } else if (lo >= 0) {
                pick_lo = true;
            }
            if (pick_lo) {
                out.push_back(d1_sorted_[static_cast<std::size_t>(lo--)]);
            } else {
                out.push_back(d1_sorted_[static_cast<std::size_t>(hi++)]);
            }
        }
    }

    // Emit witness steps for a value known to be in V, D1, or D2, deduplicating against `known`.
    bool emit_table_witness(
        uint64_t x,
        std::vector<RecipeStep>& steps,
        FlatU64Map<uint8_t>& known) const {
        if (x == 0 || v_map_.contains(x) || known.contains(x)) return true;
        if (const D1Witness* w1 = d1_map_.find(x)) {
            steps.push_back(RecipeStep{x, w1->a, w1->b, w1->op});
            known.emplace_if_absent(x, 1);
            return true;
        }
        if (const D2Witness* w2 = d2_map_.find(x)) {
            if (!emit_table_witness(w2->a, steps, known)) return false;
            if (!emit_table_witness(w2->b, steps, known)) return false;
            if (!known.contains(x) && !v_map_.contains(x)) {
                steps.push_back(RecipeStep{x, w2->a, w2->b, w2->op});
                known.emplace_if_absent(x, 1);
            }
            return true;
        }
        D2Witness w2;
        if (exact_cost_le2(x, &w2) == 2) {
            if (!emit_table_witness(w2.a, steps, known)) return false;
            if (!emit_table_witness(w2.b, steps, known)) return false;
            if (!known.contains(x) && !v_map_.contains(x)) {
                steps.push_back(RecipeStep{x, w2.a, w2.b, w2.op});
                known.emplace_if_absent(x, 1);
            }
            return true;
        }
        return false;
    }

    // Synthesize arbitrary target X within `max_ops` (or infallible fallback if `allow_fallback`).
    // Appends ONLY new steps not already in V or `known`, updates `known`, and returns
    // number of newly added steps (or kInfCost on failure).
    int synthesize(
        uint64_t X,
        int max_ops,
        std::vector<RecipeStep>& out_steps,
        FlatU64Map<uint8_t>& known,
        bool allow_fallback = false,
        const std::vector<uint64_t>* extra_live = nullptr) const {
        if (X == 0 || X > limit_) return kInfCost;
        if (v_map_.contains(X) || known.contains(X)) return 0;
        if (max_ops <= 0 && !allow_fallback) return kInfCost;

        const std::size_t base_sz = out_steps.size();

        // Cost 1: D1 or extra_live op V
        if (const D1Witness* w1 = d1_map_.find(X)) {
            out_steps.push_back(RecipeStep{X, w1->a, w1->b, w1->op});
            known.emplace_if_absent(X, 1);
            return 1;
        }
        if (extra_live != nullptr) {
            for (uint64_t e : *extra_live) {
                if (e == 0 || e == X) continue;
                if (X > e && (v_map_.contains(X - e) || known.contains(X - e))) {
                    out_steps.push_back(RecipeStep{X, e, X - e, Op::Add});
                    known.emplace_if_absent(X, 1);
                    return 1;
                }
                if (e > X && (v_map_.contains(e - X) || known.contains(e - X))) {
                    out_steps.push_back(RecipeStep{X, e, e - X, Op::Sub});
                    known.emplace_if_absent(X, 1);
                    return 1;
                }
                if (X <= limit_ - e && (v_map_.contains(X + e) || known.contains(X + e))) {
                    out_steps.push_back(RecipeStep{X, X + e, e, Op::Sub});
                    known.emplace_if_absent(X, 1);
                    return 1;
                }
                if (e > 1 && X % e == 0 && (v_map_.contains(X / e) || known.contains(X / e))) {
                    out_steps.push_back(RecipeStep{X, e, X / e, Op::Mul});
                    known.emplace_if_absent(X, 1);
                    return 1;
                }
                uint64_t prod = 0;
                if (e > 1 && mul_fits(X, e, limit_, prod) && (v_map_.contains(prod) || known.contains(prod))) {
                    out_steps.push_back(RecipeStep{X, prod, e, Op::Div});
                    known.emplace_if_absent(X, 1);
                    return 1;
                }
            }
        }
        if (max_ops <= 1 && !allow_fallback) return kInfCost;

        // Cost 2: D2 (cost 2) or on-the-fly D1 op V
        D2Witness w2;
        if (exact_cost_le2(X, &w2) == 2) {
            emit_table_witness(w2.a, out_steps, known);
            emit_table_witness(w2.b, out_steps, known);
            if (!known.contains(X) && !v_map_.contains(X)) {
                out_steps.push_back(RecipeStep{X, w2.a, w2.b, w2.op});
                known.emplace_if_absent(X, 1);
            }
            return static_cast<int>(out_steps.size() - base_sz);
        }
        // Also check extra_live op D1 (cost 2)
        if (extra_live != nullptr) {
            for (uint64_t e : *extra_live) {
                if (e == 0 || e == X) continue;
                uint64_t partner = 0;
                Op op = Op::Add;
                uint64_t lhs = 0, rhs = 0;
                bool hit = false;
                if (X > e && d1_map_.contains(X - e)) {
                    partner = X - e; lhs = e; rhs = partner; op = Op::Add; hit = true;
                } else if (e > X && d1_map_.contains(e - X)) {
                    partner = e - X; lhs = e; rhs = partner; op = Op::Sub; hit = true;
                } else if (X <= limit_ - e && d1_map_.contains(X + e)) {
                    partner = X + e; lhs = partner; rhs = e; op = Op::Sub; hit = true;
                } else if (e > 1 && X % e == 0 && d1_map_.contains(X / e)) {
                    partner = X / e; lhs = e; rhs = partner; op = Op::Mul; hit = true;
                }
                if (hit) {
                    emit_table_witness(partner, out_steps, known);
                    out_steps.push_back(RecipeStep{X, lhs, rhs, op});
                    known.emplace_if_absent(X, 1);
                    return static_cast<int>(out_steps.size() - base_sz);
                }
            }
        }
        if (max_ops <= 2 && !allow_fallback) return kInfCost;

        // Cost 3+: collect best candidate up to `eff_cap`
        int best_cost = allow_fallback ? kInfCost : (max_ops + 1);
        std::vector<RecipeStep> best_steps;

        auto consider_candidate = [&](const std::vector<RecipeStep>& cand) {
            int c = static_cast<int>(cand.size());
            if (c < best_cost) {
                best_cost = c;
                best_steps = cand;
            }
        };

        // Helper: materialize a D0/D1/D2 value into a local scratch vector + known set
        auto build_local_witness = [&](uint64_t val, std::vector<RecipeStep>& local_steps, FlatU64Map<uint8_t>& local_known) -> bool {
            if (val == 0 || v_map_.contains(val) || known.contains(val) || local_known.contains(val)) return true;
            if (const D1Witness* dw1 = d1_map_.find(val)) {
                local_steps.push_back(RecipeStep{val, dw1->a, dw1->b, dw1->op});
                local_known.emplace_if_absent(val, 1);
                return true;
            }
            if (const D2Witness* dw2 = d2_map_.find(val)) {
                auto add_d1_or_v = [&](uint64_t p) -> bool {
                    if (v_map_.contains(p) || known.contains(p) || local_known.contains(p)) return true;
                    if (const D1Witness* p1 = d1_map_.find(p)) {
                        local_steps.push_back(RecipeStep{p, p1->a, p1->b, p1->op});
                        local_known.emplace_if_absent(p, 1);
                        return true;
                    }
                    return false;
                };
                if (!add_d1_or_v(dw2->a) || !add_d1_or_v(dw2->b)) return false;
                local_steps.push_back(RecipeStep{val, dw2->a, dw2->b, dw2->op});
                local_known.emplace_if_absent(val, 1);
                return true;
            }
            D2Witness tw2;
            if (exact_cost_le2(val, &tw2) == 2) {
                auto add_d1_or_v = [&](uint64_t p) -> bool {
                    if (v_map_.contains(p) || known.contains(p) || local_known.contains(p)) return true;
                    if (const D1Witness* p1 = d1_map_.find(p)) {
                        local_steps.push_back(RecipeStep{p, p1->a, p1->b, p1->op});
                        local_known.emplace_if_absent(p, 1);
                        return true;
                    }
                    return false;
                };
                if (!add_d1_or_v(tw2.a) || !add_d1_or_v(tw2.b)) return false;
                local_steps.push_back(RecipeStep{val, tw2.a, tw2.b, tw2.op});
                local_known.emplace_if_absent(val, 1);
                return true;
            }
            return false;
        };

        // 3a. Direct D2 (cost 3: D1 op D1)
        if (const D2Witness* dw3 = d2_map_.find(X)) {
            std::vector<RecipeStep> cand;
            FlatU64Map<uint8_t> lk;
            if (build_local_witness(dw3->a, cand, lk) && build_local_witness(dw3->b, cand, lk)) {
                cand.push_back(RecipeStep{X, dw3->a, dw3->b, dw3->op});
                consider_candidate(cand);
            }
        }

        // 3b. On-the-fly D2(cost 2) op V -> cost 3
        if (best_cost > 3) {
            for (uint64_t v : v_list_) {
                uint64_t partner = 0;
                uint64_t lhs = 0, rhs = 0;
                Op op = Op::Add;
                bool hit = false;
                if (X > v) {
                    if (const D2Witness* w = d2_map_.find(X - v); w && w->cost == 2) {
                        partner = X - v; lhs = partner; rhs = v; op = Op::Add; hit = true;
                    }
                }
                if (!hit && X <= limit_ - v) {
                    if (const D2Witness* w = d2_map_.find(X + v); w && w->cost == 2) {
                        partner = X + v; lhs = partner; rhs = v; op = Op::Sub; hit = true;
                    }
                }
                if (!hit && v > X) {
                    if (const D2Witness* w = d2_map_.find(v - X); w && w->cost == 2) {
                        partner = v - X; lhs = v; rhs = partner; op = Op::Sub; hit = true;
                    }
                }
                if (!hit && v > 1 && X % v == 0) {
                    if (const D2Witness* w = d2_map_.find(X / v); w && w->cost == 2) {
                        partner = X / v; lhs = partner; rhs = v; op = Op::Mul; hit = true;
                    }
                }
                if (hit) {
                    std::vector<RecipeStep> cand;
                    FlatU64Map<uint8_t> lk;
                    if (build_local_witness(partner, cand, lk)) {
                        cand.push_back(RecipeStep{X, lhs, rhs, op});
                        consider_candidate(cand);
                        if (best_cost <= 3) break;
                    }
                }
            }
        }

        // 3c. Scale-matched bilinear X = v * q +/- r for v in V (covers cost 3, 4, 5, 6!)
        auto table_cost_fast = [&](uint64_t z) -> int {
            if (z == 0 || v_map_.contains(z) || known.contains(z)) return 0;
            if (d1_map_.contains(z)) return 1;
            if (const D2Witness* w = d2_map_.find(z)) return static_cast<int>(w->cost);
            return kInfCost;
        };

        for (uint64_t v : v_list_) {
            if (v < 2 || v >= X) continue;
            uint64_t q0 = X / v;
            uint64_t qs[2] = {q0, q0 + 1};
            for (int qi = 0; qi < 2; ++qi) {
                uint64_t q = qs[qi];
                if (q == 0) continue;
                uint64_t prod = 0;
                if (!mul_fits(q, v, limit_, prod)) continue;
                bool is_add = (X >= prod);
                uint64_t r = is_add ? (X - prod) : (prod - X);
                int emit = (q > 1 ? 1 : 0) + (r > 0 ? 1 : 0);
                if (emit >= best_cost) continue;

                int cq = table_cost_fast(q);
                if (cq + emit >= best_cost) {
                    // Try on-the-fly cost-2 for q when q is large (outside D2 small cap)
                    if (q > (uint64_t{1} << 25) && 2 + emit < best_cost) {
                        cq = exact_cost_le2(q);
                    }
                }
                if (cq + emit >= best_cost) continue;

                int cr = (r == 0) ? 0 : table_cost_fast(r);
                if (r > 0 && cq + cr + emit >= best_cost) {
                    if (r > (uint64_t{1} << 25) && cq + 2 + emit < best_cost) {
                        cr = exact_cost_le2(r);
                    }
                }
                if (cq + cr + emit >= best_cost) continue;

                std::vector<RecipeStep> cand;
                FlatU64Map<uint8_t> lk;
                if (build_local_witness(q, cand, lk) && (r == 0 || build_local_witness(r, cand, lk))) {
                    if (q > 1 && !v_map_.contains(prod) && !known.contains(prod) && !lk.contains(prod)) {
                        cand.push_back(RecipeStep{prod, q, v, Op::Mul});
                        lk.emplace_if_absent(prod, 1);
                    }
                    if (r > 0) {
                        cand.push_back(RecipeStep{X, prod, r, is_add ? Op::Add : Op::Sub});
                    }
                    consider_candidate(cand);
                }
            }
        }

        // 3d. Off1 x Off1 (+/- D1/D2) MITM: X = d1 * q +/- r expanding outward from isqrt64(X)
        if (best_cost > 3 && !d1_sorted_.empty() && X >= 16) {
            uint64_t sq = isqrt64(X);
            auto it_mid = std::lower_bound(d1_sorted_.begin(), d1_sorted_.end(), sq);
            std::size_t mid = static_cast<std::size_t>(it_mid - d1_sorted_.begin());
            const std::size_t nd1 = d1_sorted_.size();
            const std::size_t half_win = (best_cost <= 4) ? 260 : 520;
            std::size_t idx_lo = (mid > half_win) ? (mid - half_win) : 0;
            std::size_t idx_hi = std::min(nd1, mid + half_win);

            for (std::size_t idx = idx_lo; idx < idx_hi; ++idx) {
                uint64_t d1 = d1_sorted_[idx];
                if (d1 < 2 || d1 >= X) continue;
                uint64_t q0 = X / d1;
                uint64_t qs[2] = {q0, q0 + 1};
                for (int qi = 0; qi < 2; ++qi) {
                    uint64_t q = qs[qi];
                    if (q < 2) continue;
                    uint64_t prod = 0;
                    if (!mul_fits(q, d1, limit_, prod)) continue;
                    bool is_add = (X >= prod);
                    uint64_t r = is_add ? (X - prod) : (prod - X);
                    int base_op = 1 + 1 + (r > 0 ? 1 : 0);  // d1 (1) + mul (1) + add/sub (0 or 1)
                    if (base_op >= best_cost) continue;

                    int cq = table_cost_fast(q);
                    if (base_op + cq >= best_cost) continue;
                    int cr = (r == 0) ? 0 : table_cost_fast(r);
                    if (base_op + cq + cr >= best_cost) continue;

                    std::vector<RecipeStep> cand;
                    FlatU64Map<uint8_t> lk;
                    if (build_local_witness(d1, cand, lk) &&
                        build_local_witness(q, cand, lk) &&
                        (r == 0 || build_local_witness(r, cand, lk))) {
                        if (!v_map_.contains(prod) && !known.contains(prod) && !lk.contains(prod)) {
                            cand.push_back(RecipeStep{prod, d1, q, Op::Mul});
                            lk.emplace_if_absent(prod, 1);
                        }
                        if (r > 0) {
                            cand.push_back(RecipeStep{X, prod, r, is_add ? Op::Add : Op::Sub});
                        }
                        consider_candidate(cand);
                    }
                }
            }
        }

        // 3e. Nearest-V additive/subtractive shift: X = v_near +/- |X - v_near|
        if (best_cost > 3 && !v_list_.empty()) {
            std::vector<uint64_t> near_v;
            nearest_in_v(X, 6, near_v);
            for (uint64_t vn : near_v) {
                if (vn == X) continue;
                bool is_add = (X > vn);
                uint64_t diff = is_add ? (X - vn) : (vn - X);
                if (diff >= X) continue;
                int cd = table_cost_fast(diff);
                if (cd == kInfCost && best_cost > 3) cd = exact_cost_le2(diff);
                if (cd + 1 < best_cost) {
                    std::vector<RecipeStep> cand;
                    FlatU64Map<uint8_t> lk;
                    if (build_local_witness(diff, cand, lk)) {
                        cand.push_back(RecipeStep{X, vn, diff, is_add ? Op::Add : Op::Sub});
                        consider_candidate(cand);
                    }
                }
            }
        }

        if (best_cost <= max_ops || (allow_fallback && best_cost < kInfCost)) {
            for (const auto& st : best_steps) {
                if (!v_map_.contains(st.val) && !known.contains(st.val)) {
                    out_steps.push_back(st);
                    known.emplace_if_absent(st.val, 1);
                }
            }
            return static_cast<int>(out_steps.size() - base_sz);
        }

        if (!allow_fallback) return kInfCost;

        // 4. Infallible ceiling-safe recursive quotient fallback (guaranteed <= ~2*bit_len(X) ops)
        if (!fallback_synthesize(X, out_steps, known)) return kInfCost;
        return static_cast<int>(out_steps.size() - base_sz);
    }

    // Evaluate a PairHubCandidate (H, q_u, q_v, r_u, r_v) with joint shared-witness deduplication.
    // Returns exact total added ops (<= max_budget) and fills `out_steps`, or returns kInfCost.
    int eval_pair_candidate(
        uint64_t T_u,
        uint64_t T_v,
        const PairHubCandidate& c,
        int max_budget,
        std::vector<RecipeStep>& out_steps,
        bool allow_fallback = false) const {
        out_steps.clear();
        if (max_budget <= 0 && !allow_fallback) return kInfCost;

        FlatU64Map<uint8_t> known;
        known.reserve(64);
        std::vector<uint64_t> extra_live;
        extra_live.reserve(8);

        auto add_comp = [&](uint64_t val, int comp_cap) -> bool {
            if (val == 0 || v_map_.contains(val) || known.contains(val)) return true;
            int rem = allow_fallback ? comp_cap : std::min(comp_cap, max_budget - static_cast<int>(out_steps.size()));
            if (rem < 0 && !allow_fallback) return false;
            int added = synthesize(val, rem, out_steps, known, allow_fallback, &extra_live);
            if (added >= kInfCost) return false;
            extra_live.push_back(val);
            return allow_fallback || (static_cast<int>(out_steps.size()) <= max_budget);
        };

        // Synthesize small components first so shared witnesses & extra_live help each other!
        if (c.q_u > 1 && !add_comp(c.q_u, 4)) return kInfCost;
        if (c.q_v > 1 && !add_comp(c.q_v, 4)) return kInfCost;
        if (c.r_u > 0 && !add_comp(c.r_u, 4)) return kInfCost;
        if (c.r_v > 0 && !add_comp(c.r_v, 4)) return kInfCost;

        // Calculate exact remaining emit ops (skipping products/targets already in V or known)
        uint64_t pu = c.q_u * c.H;
        uint64_t pv = c.q_v * c.H;
        int emit_need = 0;
        if (c.q_u > 1 && !v_map_.contains(pu) && !known.contains(pu)) ++emit_need;
        if (c.r_u > 0 && !v_map_.contains(T_u) && !known.contains(T_u)) ++emit_need;
        if (c.q_v > 1 && pv != pu && !v_map_.contains(pv) && !known.contains(pv)) ++emit_need;
        if (c.r_v > 0 && T_v != T_u && !v_map_.contains(T_v) && !known.contains(T_v)) ++emit_need;

        int h_rem = max_budget - static_cast<int>(out_steps.size()) - emit_need;
        if (h_rem < 0 && !allow_fallback) return kInfCost;

        int h_added = synthesize(c.H, allow_fallback ? std::max(h_rem, 6) : h_rem,
                                 out_steps, known, allow_fallback, &extra_live);
        if (h_added >= kInfCost) return kInfCost;

        // Emit T_u and T_v
        auto emit_one = [&](uint64_t T, uint64_t q, uint64_t r, bool is_add) -> bool {
            uint64_t prod = c.H;
            if (q > 1) {
                if (!mul_fits(q, c.H, limit_, prod)) return false;
                if (!v_map_.contains(prod) && !known.contains(prod)) {
                    out_steps.push_back(RecipeStep{prod, q, c.H, Op::Mul});
                    known.emplace_if_absent(prod, 1);
                }
            }
            if (r > 0) {
                uint64_t chk = 0;
                Op op = is_add ? Op::Add : Op::Sub;
                if (!eval_op(op, prod, r, limit_, chk) || chk != T) return false;
                if (!v_map_.contains(T) && !known.contains(T)) {
                    out_steps.push_back(RecipeStep{T, prod, r, op});
                    known.emplace_if_absent(T, 1);
                }
            } else {
                if (prod != T) return false;
            }
            return true;
        };

        if (!emit_one(T_u, c.q_u, c.r_u, c.add_u)) return kInfCost;
        if (!emit_one(T_v, c.q_v, c.r_v, c.add_v)) return kInfCost;

        int total = static_cast<int>(out_steps.size());
        if (!allow_fallback && total > max_budget) return kInfCost;
        return total;
    }

    // Evaluate only the (q_u, q_v, r_u, r_v) + emit portion of a PairHubCandidate (excluding H),
    // used in Cold mode to decouple Level-1 emission from Level-2 recursive hub synthesis!
    int eval_pair_qr_only(
        const PairHubCandidate& c,
        int max_budget,
        std::vector<RecipeStep>& out_qr_steps,
        FlatU64Map<uint8_t>& out_known,
        bool allow_fallback = false) const {
        out_qr_steps.clear();
        out_known.clear();
        out_known.reserve(32);
        std::vector<uint64_t> extra_live;
        extra_live.reserve(4);

        auto add_comp = [&](uint64_t val) -> bool {
            if (val == 0 || v_map_.contains(val) || out_known.contains(val)) return true;
            int rem = allow_fallback ? 5 : std::min(4, max_budget - static_cast<int>(out_qr_steps.size()));
            if (rem < 0 && !allow_fallback) return false;
            int added = synthesize(val, rem, out_qr_steps, out_known, allow_fallback, &extra_live);
            if (added >= kInfCost) return false;
            extra_live.push_back(val);
            return allow_fallback || (static_cast<int>(out_qr_steps.size()) <= max_budget);
        };

        if (c.q_u > 1 && !add_comp(c.q_u)) return kInfCost;
        if (c.q_v > 1 && !add_comp(c.q_v)) return kInfCost;
        if (c.r_u > 0 && !add_comp(c.r_u)) return kInfCost;
        if (c.r_v > 0 && !add_comp(c.r_v)) return kInfCost;

        int total = static_cast<int>(out_qr_steps.size()) + static_cast<int>(c.emit_ops);
        if (!allow_fallback && total > max_budget) return kInfCost;
        return total;
    }

    // Evaluate a 3-target LLL TripleHubCandidate (H, q0..2, r0..2) with joint witness sharing.
    int eval_triple_candidate(
        const std::array<uint64_t, 3>& T,
        const TripleHubCandidate& c,
        int max_budget,
        std::vector<RecipeStep>& out_steps,
        bool allow_fallback = false) const {
        out_steps.clear();
        if (max_budget <= 0 && !allow_fallback) return kInfCost;

        FlatU64Map<uint8_t> known;
        known.reserve(64);
        std::vector<uint64_t> extra_live;
        extra_live.reserve(10);

        auto add_comp = [&](uint64_t val, int comp_cap) -> bool {
            if (val == 0 || v_map_.contains(val) || known.contains(val)) return true;
            int rem = allow_fallback ? comp_cap : std::min(comp_cap, max_budget - static_cast<int>(out_steps.size()));
            if (rem < 0 && !allow_fallback) return false;
            int added = synthesize(val, rem, out_steps, known, allow_fallback, &extra_live);
            if (added >= kInfCost) return false;
            extra_live.push_back(val);
            return allow_fallback || (static_cast<int>(out_steps.size()) <= max_budget);
        };

        for (int m = 0; m < 3; ++m) {
            if (c.q[m] > 1 && !add_comp(c.q[m], 4)) return kInfCost;
        }
        for (int m = 0; m < 3; ++m) {
            if (c.r[m] > 0 && !add_comp(c.r[m], 4)) return kInfCost;
        }

        int h_rem = max_budget - static_cast<int>(out_steps.size()) - static_cast<int>(c.emit_ops);
        if (h_rem < 0 && !allow_fallback) return kInfCost;

        int h_added = synthesize(c.H, allow_fallback ? std::max(h_rem, 6) : h_rem,
                                 out_steps, known, allow_fallback, &extra_live);
        if (h_added >= kInfCost) return kInfCost;

        for (int m = 0; m < 3; ++m) {
            uint64_t prod = c.H;
            if (c.q[m] > 1) {
                if (!mul_fits(c.q[m], c.H, limit_, prod)) return kInfCost;
                if (!v_map_.contains(prod) && !known.contains(prod)) {
                    out_steps.push_back(RecipeStep{prod, c.q[m], c.H, Op::Mul});
                    known.emplace_if_absent(prod, 1);
                }
            }
            if (c.r[m] > 0) {
                uint64_t chk = 0;
                Op op = c.is_add[m] ? Op::Add : Op::Sub;
                if (!eval_op(op, prod, c.r[m], limit_, chk) || chk != T[m]) return kInfCost;
                if (!v_map_.contains(T[m]) && !known.contains(T[m])) {
                    out_steps.push_back(RecipeStep{T[m], prod, c.r[m], op});
                    known.emplace_if_absent(T[m], 1);
                }
            } else {
                if (prod != T[m]) return kInfCost;
            }
        }

        int total = static_cast<int>(out_steps.size());
        if (!allow_fallback && total > max_budget) return kInfCost;
        return total;
    }

private:
    bool ensure_one_and_two(std::vector<RecipeStep>& steps, FlatU64Map<uint8_t>& known) const {
        if (v_list_.empty()) return false;
        if (!v_map_.contains(1) && !known.contains(1)) {
            steps.push_back(RecipeStep{1, v_list_[0], v_list_[0], Op::Div});
            known.emplace_if_absent(1, 1);
        }
        if (limit_ >= 2 && !v_map_.contains(2) && !known.contains(2)) {
            steps.push_back(RecipeStep{2, 1, 1, Op::Add});
            known.emplace_if_absent(2, 1);
        }
        return true;
    }

    bool fallback_synthesize(
        uint64_t X,
        std::vector<RecipeStep>& steps,
        FlatU64Map<uint8_t>& known,
        int depth = 0) const {
        if (X == 0 || X > limit_) return false;
        if (v_map_.contains(X) || known.contains(X)) return true;
        if (emit_table_witness(X, steps, known)) return true;
        if (depth > 32) return false;

        // Pick largest base b in V with 2 <= b < X (preferring b near sqrt(X) or <= X/2)
        uint64_t best_b = 0;
        for (auto it = v_list_.rbegin(); it != v_list_.rend(); ++it) {
            if (*it >= 2 && *it <= X / 2) {
                best_b = *it;
                break;
            }
        }
        if (best_b < 2) {
            if (!ensure_one_and_two(steps, known)) return false;
            best_b = 2;
        }

        uint64_t q = X / best_b;
        uint64_t r = X % best_b;
        if (!fallback_synthesize(q, steps, known, depth + 1)) return false;
        uint64_t prod = q * best_b;
        if (q > 1 && !v_map_.contains(prod) && !known.contains(prod)) {
            steps.push_back(RecipeStep{prod, q, best_b, Op::Mul});
            known.emplace_if_absent(prod, 1);
        }
        if (r > 0) {
            if (!fallback_synthesize(r, steps, known, depth + 1)) return false;
            if (!v_map_.contains(X) && !known.contains(X)) {
                steps.push_back(RecipeStep{X, prod, r, Op::Add});
                known.emplace_if_absent(X, 1);
            }
        }
        return true;
    }

    uint64_t limit_ = 0;
    std::vector<uint64_t> v_list_;
    std::vector<uint64_t> v_small_;
    std::vector<uint64_t> d1_sorted_;
    FlatU64Map<uint8_t> v_map_;
    FlatU64Map<D1Witness> d1_map_;
    FlatU64Map<D2Witness> d2_map_;
};

}  // namespace cf_pairhub
