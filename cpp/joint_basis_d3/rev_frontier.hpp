#pragma once

// Clean-room Simultaneous All-Target Reverse-Frontier Union (U RevD0/D1/D2(T_i)),
// Unrestricted Overshoot-Division Lifts (T * d <= L), Cross-Target Pairwise Bridges,
// and MultiQR Shared-Modulus / Shared-Quotient Clustering for JointBasis-D3-Exact.

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <unordered_map>
#include <utility>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "exact_d3_table.hpp"

namespace joint_basis_d3 {

enum HitKind : uint8_t {
    HIT_DIRECT_D3 = 0,
    HIT_REV1_D3 = 1,
    HIT_REV2_D3 = 2,
    HIT_OVERSHOOT_DIV = 3,
    HIT_MULTI_BRIDGE = 4,
    HIT_MULTI_QR_SINGLE = 5,
    HIT_MULTI_QR_PAIR = 6
};

struct SynthHit {
    uint64_t target_mask = 0ULL;
    std::vector<StepOp> steps;
    int net_ops = 0;
    HitKind kind = HIT_DIRECT_D3;
    bool uses_overshoot_div = false;
    uint64_t shared_hub = 0ULL;

    double ops_per_target() const noexcept {
        const int n = std::popcount(target_mask);
        return (n > 0) ? (static_cast<double>(net_ops) / static_cast<double>(n)) : 1e9;
    }
};

// Verify and deduplicate a candidate sequence of StepOps against sorted_K.
inline bool verify_and_compact_steps(
    const std::vector<StepOp>& raw_steps,
    const std::vector<uint64_t>& sorted_K,
    uint64_t value_limit,
    const std::vector<uint64_t>& active_targets,
    std::vector<StepOp>& out_steps,
    uint64_t& out_target_mask,
    int& out_net_ops) {
    out_steps.clear();
    out_target_mask = 0ULL;
    out_net_ops = 0;

    auto in_K = [&](uint64_t v) -> bool {
        return std::binary_search(sorted_K.begin(), sorted_K.end(), v);
    };

    std::vector<uint64_t> avail;
    avail.reserve(raw_steps.size());
    auto is_avail = [&](uint64_t v) -> bool {
        if (in_K(v)) return true;
        for (uint64_t x : avail) {
            if (x == v) return true;
        }
        return false;
    };

    for (const auto& st : raw_steps) {
        if (!is_avail(st.a) || !is_avail(st.b)) return false;
        uint64_t chk = 0ULL;
        if (!eval_op(st.op, st.a, st.b, value_limit, chk) || chk != st.out) return false;
        if (!is_avail(st.out)) {
            avail.push_back(st.out);
            out_steps.push_back(st);
            ++out_net_ops;
        }
    }

    const std::size_t m = std::min<std::size_t>(active_targets.size(), 64U);
    for (std::size_t i = 0; i < m; ++i) {
        if (is_avail(active_targets[i]) && !in_K(active_targets[i])) {
            out_target_mask |= (uint64_t{1} << i);
        }
    }
    return out_target_mask != 0ULL;
}

struct RevTargetEdge {
    uint64_t aux_val = 0ULL;  // companion operand in K or D1(K)
    uint64_t mid_val = 0ULL;  // for cost == 2: intermediate value in RevD1
    uint8_t tidx = 0U;
    uint8_t cost = 0U;        // 0 = target itself, 1 = RevD1, 2 = RevD2
    uint8_t op = 0U;          // forward Op producing next_val from (val, aux_val) or (aux_val, val)
    uint8_t flags = 0U;       // bit 0: swap (aux op val), bit 1: overshoot_div, bit 2: aux in D1
};

struct RevSlot {
    uint64_t key = 0ULL;
    uint64_t target_mask = 0ULL;
    RevTargetEdge best{};
};

struct PairBridge {
    uint64_t val = 0ULL;
    uint8_t ti = 0U;
    uint8_t tj = 0U;
    uint8_t bridge_type = 0U;  // 0: |Ti - Tj|, 1: Ti + Tj, 2: gcd(Ti, Tj), 3: exact ratio
};

struct HubSuggestion {
    uint64_t val = 0ULL;
    double score = 0.0;
    uint64_t target_mask = 0ULL;
    bool from_multi_qr = false;
};

// L1-resident O(1) open-addressing hash set for surviving pool K_avail (~50..500 values).
class SmallHashSet64 {
public:
    SmallHashSet64() = default;

    void build(const std::vector<uint64_t>& vals) {
        std::size_t cap = 64U;
        while (cap < vals.size() * 3U + 16U) cap <<= 1U;
        table_.assign(cap, 0ULL);
        mask_ = cap - 1U;
        for (uint64_t v : vals) {
            if (v == 0ULL) continue;
            std::size_t pos = static_cast<std::size_t>(fib_hash64(v)) & mask_;
            while (table_[pos] != 0ULL && table_[pos] != v) {
                pos = (pos + 1U) & mask_;
            }
            table_[pos] = v;
        }
    }

    inline bool contains(uint64_t v) const noexcept {
        if (v == 0ULL || table_.empty()) return false;
        std::size_t pos = static_cast<std::size_t>(fib_hash64(v)) & mask_;
        while (true) {
            const uint64_t cur = table_[pos];
            if (cur == v) return true;
            if (cur == 0ULL) return false;
            pos = (pos + 1U) & mask_;
        }
    }

    bool empty() const noexcept { return table_.empty(); }

private:
    std::vector<uint64_t> table_;
    std::size_t mask_ = 0U;
};

struct RevFrontierConfig {
    bool enable_overshoot_div = true;
    bool enable_overshoot_multi_qr = true;
    bool enable_rev2 = true;
    int qr_band_half_width = 5;
    std::size_t max_rev1_per_target = 160U;
    std::size_t max_rev2_per_target = 1200U;
    std::size_t max_d1_div_lifts = 2048U;
    std::size_t max_d2_qr_divisors = 80000U;
};

class RevFrontier {
public:
    RevFrontier() = default;

    void clear() {
        targets_.clear();
        slots_.clear();
        mask_ = 0U;
        size_ = 0U;
        multi_edges_.clear();
        pair_bridges_.clear();
        overshoot_lift_count_ = 0U;
        multi_target_value_count_ = 0U;
        value_limit_ = 0ULL;
    }

    // Build simultaneous reverse-frontier union U_{i=0}^{m-1} RevD0/D1/D2(T_i)
    // + unrestricted overshoot-division lifts T_i * d <= L + cross-target bridges.
    void build(
        const std::vector<uint64_t>& active_targets,
        const ExactD3Table& d3,
        const RevFrontierConfig& cfg = RevFrontierConfig{},
        const std::vector<uint8_t>& pool_ripped = {},
        const std::vector<uint64_t>* k_avail_override = nullptr) {
        clear();
        value_limit_ = d3.value_limit();
        const std::size_t m = std::min<std::size_t>(active_targets.size(), 64U);
        targets_.assign(active_targets.begin(), active_targets.begin() + static_cast<std::ptrdiff_t>(m));
        if (m == 0U || value_limit_ == 0ULL) return;

        std::vector<uint64_t> k_local;
        const std::vector<uint64_t>* k_ptr = nullptr;
        if (k_avail_override != nullptr) {
            k_ptr = k_avail_override;
        } else if (pool_ripped.empty()) {
            k_ptr = &d3.pool();
        } else {
            const auto& dp = d3.pool();
            k_local.reserve(dp.size());
            for (std::size_t i = 0; i < dp.size(); ++i) {
                if (!d3.pool_index_ripped(i, pool_ripped)) k_local.push_back(dp[i]);
            }
            k_ptr = &k_local;
        }
        const auto& K = *k_ptr;
        const auto& D1 = d3.d1_entries();

        // Pre-allocate open-addressing table generously to keep probing O(1).
        const std::size_t est_items =
            m * (1U + cfg.max_rev1_per_target + (cfg.enable_rev2 ? cfg.max_rev2_per_target : 0U)) + 256U;
        std::size_t cap = 256U;
        while (cap < est_items * 2U + 64U && cap < (std::size_t{1} << 22)) {
            cap <<= 1U;
        }
        slots_.assign(cap, RevSlot{});
        mask_ = cap - 1U;

        // Precompute FastDiv64 for K to speed up exact divisor extraction T_i / k.
        std::vector<FastDiv64> k_fdiv(K.size());
        for (std::size_t i = 0; i < K.size(); ++i) {
            k_fdiv[i] = make_fast_div64(K[i], value_limit_);
        }

        // Collect small/medium D1 values eligible for overshoot-division lifts T_i * d <= L.
        uint64_t min_target = targets_[0];
        for (uint64_t t : targets_) min_target = std::min(min_target, t);
        const uint64_t max_possible_d = (min_target > 0ULL) ? (value_limit_ / min_target) : 0ULL;

        std::vector<uint64_t> d1_lift_divs;
        if (cfg.enable_overshoot_div && max_possible_d >= 2ULL) {
            d1_lift_divs.reserve(std::min<std::size_t>(D1.size(), cfg.max_d1_div_lifts));
            for (std::size_t di = 0; di < D1.size(); ++di) {
                const auto& e = D1[di];
                if (e.val >= 2ULL && e.val <= max_possible_d &&
                    d3.d1_allowed(static_cast<uint32_t>(di), pool_ripped)) {
                    d1_lift_divs.push_back(e.val);
                    if (d1_lift_divs.size() >= cfg.max_d1_div_lifts) break;
                }
            }
            std::sort(d1_lift_divs.begin(), d1_lift_divs.end());
            d1_lift_divs.erase(std::unique(d1_lift_divs.begin(), d1_lift_divs.end()), d1_lift_divs.end());
        }

        // ---- RevD0: targets themselves ----
        for (std::size_t ti = 0; ti < m; ++ti) {
            RevTargetEdge e{};
            e.tidx = static_cast<uint8_t>(ti);
            e.cost = 0U;
            add_rev_value(targets_[ti], e);
        }

        // ---- RevD1: overshoot-div lifts + exact divisors + T_i +/- x + x - T_i ----
        std::vector<std::vector<uint64_t>> rev1_nodes(m);
        for (std::size_t ti = 0; ti < m; ++ti) {
            const uint64_t T = targets_[ti];
            auto& r1 = rev1_nodes[ti];
            r1.reserve(cfg.max_rev1_per_target);

            auto push_r1 = [&](uint64_t v, Op fwd_op, bool swap, bool is_odiv, bool aux_d1, uint64_t aux) {
                if (v == 0ULL || v > value_limit_ || v == T) return;
                RevTargetEdge e{};
                e.aux_val = aux;
                e.tidx = static_cast<uint8_t>(ti);
                e.cost = 1U;
                e.op = static_cast<uint8_t>(fwd_op);
                e.flags = static_cast<uint8_t>((swap ? 1U : 0U) | (is_odiv ? 2U : 0U) | (aux_d1 ? 4U : 0U));
                if (add_rev_value(v, e)) {
                    if (is_odiv) ++overshoot_lift_count_;
                }
                if (r1.size() < cfg.max_rev1_per_target) {
                    r1.push_back(v);
                }
            };

            // 1. Unrestricted overshoot-division lifts: T * d <= L for d in K U D1(K)
            if (cfg.enable_overshoot_div && T > 0ULL) {
                const uint64_t d_cap = value_limit_ / T;
                if (d_cap >= 2ULL) {
                    for (uint64_t d : K) {
                        if (d < 2ULL) continue;
                        if (d > d_cap) break;  // K is sorted ascending
                        const uint64_t lifted = T * d;
                        push_r1(lifted, OP_DIV, false, true, false, d);
                    }
                    for (uint64_t d : d1_lift_divs) {
                        if (d > d_cap) break;
                        const uint64_t lifted = T * d;
                        push_r1(lifted, OP_DIV, false, true, true, d);
                    }
                }
            }

            // 2. Exact divisors of T in K: v = T / k  =>  v * k = T
            for (std::size_t ki = 0; ki < K.size(); ++ki) {
                const uint64_t k = K[ki];
                if (k < 2ULL) continue;
                uint64_t q = 0ULL;
                if (k_fdiv[ki].try_div(T, q) && q >= 1ULL && q <= value_limit_) {
                    push_r1(q, OP_MUL, false, false, false, k);
                }
            }

            // 3. Additive / subtractive reverse steps with K
            for (uint64_t k : K) {
                // v = T + k <= L  =>  v - k = T
                if (T <= value_limit_ - k) {
                    push_r1(T + k, OP_SUB, false, false, false, k);
                }
                // v = T - k >= 1  =>  v + k = T
                if (T > k) {
                    push_r1(T - k, OP_ADD, false, false, false, k);
                }
                // v = k - T >= 1  =>  k - v = T
                if (k > T) {
                    push_r1(k - T, OP_SUB, true, false, false, k);
                }
            }
        }

        // ---- Cross-Target Pairwise Bridges ----
        for (std::size_t i = 0; i < m; ++i) {
            for (std::size_t j = i + 1U; j < m; ++j) {
                const uint64_t a = targets_[i];
                const uint64_t b = targets_[j];
                if (a == b) continue;
                const uint64_t hi = std::max(a, b);
                const uint64_t lo = std::min(a, b);
                pair_bridges_.push_back(PairBridge{hi - lo, static_cast<uint8_t>(i), static_cast<uint8_t>(j), 0U});
                if (hi <= value_limit_ - lo) {
                    pair_bridges_.push_back(PairBridge{hi + lo, static_cast<uint8_t>(i), static_cast<uint8_t>(j), 1U});
                }
                const uint64_t g = std::gcd(hi, lo);
                if (g > 1ULL && g != lo) {
                    pair_bridges_.push_back(PairBridge{g, static_cast<uint8_t>(i), static_cast<uint8_t>(j), 2U});
                }
                if ((hi % lo) == 0ULL) {
                    pair_bridges_.push_back(PairBridge{hi / lo, static_cast<uint8_t>(i), static_cast<uint8_t>(j), 3U});
                }
            }
        }

        // ---- RevD2: one more reverse step from prioritized RevD1 nodes ----
        if (cfg.enable_rev2 && !K.empty()) {
            const std::size_t k_stride = std::max<std::size_t>(1U, K.size() / 24U);
            for (std::size_t ti = 0; ti < m; ++ti) {
                const auto& r1 = rev1_nodes[ti];
                std::size_t emitted = 0U;
                const std::size_t r1_lim = std::min<std::size_t>(r1.size(), 48U);
                for (std::size_t ri = 0; ri < r1_lim && emitted < cfg.max_rev2_per_target; ++ri) {
                    const uint64_t mid = r1[ri];
                    auto push_r2 = [&](uint64_t v, Op fwd_op, bool swap, bool is_odiv, uint64_t aux) {
                        if (v == 0ULL || v > value_limit_ || v == mid || emitted >= cfg.max_rev2_per_target) return;
                        RevTargetEdge e{};
                        e.aux_val = aux;
                        e.mid_val = mid;
                        e.tidx = static_cast<uint8_t>(ti);
                        e.cost = 2U;
                        e.op = static_cast<uint8_t>(fwd_op);
                        e.flags = static_cast<uint8_t>((swap ? 1U : 0U) | (is_odiv ? 2U : 0U));
                        add_rev_value(v, e);
                        ++emitted;
                    };

                    for (std::size_t ki = 0; ki < K.size() && emitted < cfg.max_rev2_per_target; ki += k_stride) {
                        const uint64_t k = K[ki];
                        if (mid <= value_limit_ - k) {
                            push_r2(mid + k, OP_SUB, false, false, k);
                        }
                        if (mid > k) {
                            push_r2(mid - k, OP_ADD, false, false, k);
                        }
                        if (k > mid) {
                            push_r2(k - mid, OP_SUB, true, false, k);
                        }
                        if (k >= 2ULL) {
                            uint64_t q = 0ULL;
                            if (k_fdiv[ki].try_div(mid, q) && q >= 1ULL) {
                                push_r2(q, OP_MUL, false, false, k);
                            }
                            if (cfg.enable_overshoot_div && mid <= k_fdiv[ki].mul_lim) {
                                push_r2(mid * k, OP_DIV, false, true, k);
                            }
                        }
                    }
                }
            }
        }

        // Count values tagged with >= 2 targets.
        multi_target_value_count_ = 0U;
        for (const auto& sl : slots_) {
            if (sl.key != 0ULL && std::popcount(sl.target_mask) >= 2) {
                ++multi_target_value_count_;
            }
        }
    }

    inline bool find(uint64_t key, RevSlot& out_slot) const noexcept {
        if (key == 0ULL || mask_ == 0U) return false;
        std::size_t pos = static_cast<std::size_t>(fib_hash64(key)) & mask_;
        while (true) {
            const RevSlot& sl = slots_[pos];
            if (sl.key == key) {
                out_slot = sl;
                return true;
            }
            if (sl.key == 0ULL) return false;
            pos = (pos + 1U) & mask_;
        }
    }

    // Reconstruct forward steps from val -> targets_[edge.tidx] (appending to steps).
    bool append_edge_steps(
        uint64_t val,
        const RevTargetEdge& edge,
        const ExactD3Table& d3,
        std::vector<StepOp>& steps,
        const std::vector<uint8_t>& pool_ripped = {},
        const SmallHashSet64* k_avail_set = nullptr) const {
        if (edge.cost == 0U) return val == targets_[edge.tidx];

        auto ensure_aux = [&](uint64_t aux, bool aux_d1) -> bool {
            if (!aux_d1) return true;
            if (k_avail_set != nullptr && k_avail_set->contains(aux)) return true;
            std::vector<StepOp> d1_steps;
            if (!d3.reconstruct_allowed(aux, pool_ripped, d1_steps)) return false;
            for (const auto& s : d1_steps) steps.push_back(s);
            return true;
        };

        if (edge.cost == 1U) {
            const bool swap = (edge.flags & 1U) != 0U;
            const bool aux_d1 = (edge.flags & 4U) != 0U;
            if (!ensure_aux(edge.aux_val, aux_d1)) return false;
            const uint64_t lhs = swap ? edge.aux_val : val;
            const uint64_t rhs = swap ? val : edge.aux_val;
            uint64_t out = 0ULL;
            if (!eval_op(static_cast<Op>(edge.op), lhs, rhs, value_limit_, out)) return false;
            if (out != targets_[edge.tidx]) return false;
            steps.push_back(StepOp{static_cast<Op>(edge.op), lhs, rhs, out});
            return true;
        }

        // edge.cost == 2U: val -> mid_val -> target
        const bool swap = (edge.flags & 1U) != 0U;
        const uint64_t lhs = swap ? edge.aux_val : val;
        const uint64_t rhs = swap ? val : edge.aux_val;
        uint64_t mid = 0ULL;
        if (!eval_op(static_cast<Op>(edge.op), lhs, rhs, value_limit_, mid) || mid != edge.mid_val) {
            return false;
        }
        steps.push_back(StepOp{static_cast<Op>(edge.op), lhs, rhs, mid});

        // Look up the cost-1 edge for (mid, edge.tidx)
        RevTargetEdge e1{};
        if (!find_edge_for_target(mid, edge.tidx, e1) || e1.cost > 1U) return false;
        return append_edge_steps(mid, e1, d3, steps, pool_ripped, k_avail_set);
    }

    // Intersect entire reverse-frontier union with ExactD3Table (O(1) is_ripped-checked!)
    // to harvest direct D3 hits, overshoot-division hits, and multi-target bridge hits.
    std::vector<SynthHit> intersect_with_d3(
        const ExactD3Table& d3,
        std::size_t max_hits = 64U,
        const std::vector<uint8_t>& pool_ripped = {},
        const std::vector<uint64_t>* k_avail_override = nullptr) const {
        std::vector<SynthHit> hits;
        if (targets_.empty() || slots_.empty()) return hits;

        std::vector<uint64_t> k_local;
        const std::vector<uint64_t>* k_sorted = nullptr;
        if (k_avail_override != nullptr) {
            k_sorted = k_avail_override;
        } else if (pool_ripped.empty()) {
            k_sorted = &d3.pool();
        } else {
            const auto& dp = d3.pool();
            k_local.reserve(dp.size());
            for (std::size_t i = 0; i < dp.size(); ++i) {
                if (!d3.pool_index_ripped(i, pool_ripped)) k_local.push_back(dp[i]);
            }
            k_sorted = &k_local;
        }
        SmallHashSet64 k_set;
        k_set.build(*k_sorted);

        auto get_prefix = [&](uint64_t v, std::vector<StepOp>& out) -> bool {
            out.clear();
            if (k_set.contains(v)) return true;
            return d3.reconstruct_allowed(v, pool_ripped, out);
        };

        std::vector<SynthHit> best_single(targets_.size());
        std::vector<bool> has_single(targets_.size(), false);
        std::vector<SynthHit> multi_hits;

        for (const auto& sl : slots_) {
            if (sl.key == 0ULL) continue;
            if (!k_set.contains(sl.key) && !d3.contains_allowed(sl.key, pool_ripped)) continue;

            std::vector<StepOp> prefix;
            if (!get_prefix(sl.key, prefix)) continue;

            const int n_t = std::popcount(sl.target_mask);
            if (n_t >= 2) {
                std::vector<StepOp> joint = prefix;
                bool any_odiv = false;
                auto it = multi_edges_.find(sl.key);
                if (it != multi_edges_.end()) {
                    for (const auto& e : it->second) {
                        std::vector<StepOp> tail;
                        if (append_edge_steps(sl.key, e, d3, tail, pool_ripped, &k_set)) {
                            for (const auto& s : tail) joint.push_back(s);
                            if ((e.flags & 2U) != 0U) any_odiv = true;
                        }
                    }
                } else {
                    std::vector<StepOp> tail;
                    if (append_edge_steps(sl.key, sl.best, d3, tail, pool_ripped, &k_set)) {
                        for (const auto& s : tail) joint.push_back(s);
                        if ((sl.best.flags & 2U) != 0U) any_odiv = true;
                    }
                }
                SynthHit sh{};
                if (verify_and_compact_steps(
                        joint, *k_sorted, value_limit_, targets_,
                        sh.steps, sh.target_mask, sh.net_ops)) {
                    sh.kind = (std::popcount(sh.target_mask) >= 2) ? HIT_MULTI_BRIDGE
                                                                   : (any_odiv ? HIT_OVERSHOOT_DIV : HIT_REV1_D3);
                    sh.uses_overshoot_div = any_odiv;
                    sh.shared_hub = sl.key;
                    if (std::popcount(sh.target_mask) >= 2) {
                        multi_hits.push_back(std::move(sh));
                    } else {
                        const std::size_t ti = static_cast<std::size_t>(std::countr_zero(sh.target_mask));
                        if (ti < targets_.size() && (!has_single[ti] || sh.net_ops < best_single[ti].net_ops)) {
                            best_single[ti] = std::move(sh);
                            has_single[ti] = true;
                        }
                    }
                }
            } else {
                std::vector<StepOp> full = prefix;
                if (!append_edge_steps(sl.key, sl.best, d3, full, pool_ripped, &k_set)) continue;
                SynthHit sh{};
                if (verify_and_compact_steps(
                        full, *k_sorted, value_limit_, targets_,
                        sh.steps, sh.target_mask, sh.net_ops)) {
                    bool odiv = (sl.best.flags & 2U) != 0U;
                    if (!odiv && sl.best.tidx < targets_.size()) {
                        const uint64_t t_val = targets_[sl.best.tidx];
                        for (const auto& st_op : sh.steps) {
                            if (st_op.op == OP_DIV && st_op.a > t_val) {
                                odiv = true;
                                break;
                            }
                        }
                    }
                    sh.uses_overshoot_div = odiv;
                    sh.shared_hub = sl.key;
                    if (odiv) sh.kind = HIT_OVERSHOOT_DIV;
                    else if (sl.best.cost == 0U) sh.kind = HIT_DIRECT_D3;
                    else if (sl.best.cost == 1U) sh.kind = HIT_REV1_D3;
                    else sh.kind = HIT_REV2_D3;

                    const std::size_t ti = sl.best.tidx;
                    if (ti < targets_.size() && (!has_single[ti] || sh.net_ops < best_single[ti].net_ops)) {
                        best_single[ti] = std::move(sh);
                        has_single[ti] = true;
                    }
                }
            }
        }

        // Cross-target bridge upgrade
        for (const auto& pb : pair_bridges_) {
            if (!k_set.contains(pb.val) && !d3.contains_allowed(pb.val, pool_ripped)) continue;
            if (!has_single[pb.ti] && !has_single[pb.tj]) continue;
            const uint8_t src_t = has_single[pb.ti] ? pb.ti : pb.tj;
            const uint8_t dst_t = (src_t == pb.ti) ? pb.tj : pb.ti;
            const uint64_t t_src = targets_[src_t];
            const uint64_t t_dst = targets_[dst_t];

            std::vector<StepOp> bridge_steps;
            if (!get_prefix(pb.val, bridge_steps)) continue;
            std::vector<StepOp> joint = best_single[src_t].steps;
            for (const auto& s : bridge_steps) joint.push_back(s);

            uint64_t out = 0ULL;
            bool ok = false;
            if (pb.bridge_type == 0U) {
                if (t_dst > t_src && eval_op(OP_ADD, t_src, pb.val, value_limit_, out) && out == t_dst) {
                    joint.push_back(StepOp{OP_ADD, t_src, pb.val, t_dst});
                    ok = true;
                } else if (t_src > t_dst && eval_op(OP_SUB, t_src, pb.val, value_limit_, out) && out == t_dst) {
                    joint.push_back(StepOp{OP_SUB, t_src, pb.val, t_dst});
                    ok = true;
                }
            } else if (pb.bridge_type == 1U) {
                if (pb.val > t_src && eval_op(OP_SUB, pb.val, t_src, value_limit_, out) && out == t_dst) {
                    joint.push_back(StepOp{OP_SUB, pb.val, t_src, t_dst});
                    ok = true;
                }
            } else if (pb.bridge_type == 3U) {
                if (t_dst > t_src && eval_op(OP_MUL, t_src, pb.val, value_limit_, out) && out == t_dst) {
                    joint.push_back(StepOp{OP_MUL, t_src, pb.val, t_dst});
                    ok = true;
                } else if (t_src > t_dst && eval_op(OP_DIV, t_src, pb.val, value_limit_, out) && out == t_dst) {
                    joint.push_back(StepOp{OP_DIV, t_src, pb.val, t_dst});
                    ok = true;
                }
            }
            if (!ok) continue;

            SynthHit sh{};
            if (verify_and_compact_steps(
                    joint, *k_sorted, value_limit_, targets_,
                    sh.steps, sh.target_mask, sh.net_ops) &&
                std::popcount(sh.target_mask) >= 2) {
                sh.kind = HIT_MULTI_BRIDGE;
                sh.shared_hub = pb.val;
                multi_hits.push_back(std::move(sh));
            }
        }

        hits.reserve(multi_hits.size() + targets_.size());
        for (auto& mh : multi_hits) hits.push_back(std::move(mh));
        for (std::size_t ti = 0; ti < targets_.size(); ++ti) {
            if (has_single[ti]) hits.push_back(std::move(best_single[ti]));
        }
        std::sort(hits.begin(), hits.end(), [](const SynthHit& a, const SynthHit& b) {
            const double ra = a.ops_per_target();
            const double rb = b.ops_per_target();
            if (std::abs(ra - rb) > 1e-9) return ra < rb;
            const int ca = std::popcount(a.target_mask);
            const int cb = std::popcount(b.target_mask);
            if (ca != cb) return ca > cb;
            return a.net_ops < b.net_ops;
        });
        if (hits.size() > max_hits) hits.resize(max_hits);
        return hits;
    }

    // ========================================================================
    // MultiQR-v2: 100% sqrt(T)-Band Divisor Focus + Overshoot-MultiQR
    // Sweeps >=80K sqrt(T)-band divisors u in K_avail U D1 U D2(bit-indexed)
    // across both direct T_i and overshoot-lifted T_i' = T_i * d <= L!
    // ========================================================================
    void scan_multi_qr(
        const ExactD3Table& d3,
        const RevFrontierConfig& cfg,
        int num_threads,
        std::vector<SynthHit>& out_hits,
        std::vector<HubSuggestion>& out_hubs,
        const std::vector<uint8_t>& pool_ripped = {},
        const std::vector<uint64_t>* k_avail_override = nullptr) const {
        out_hits.clear();
        out_hubs.clear();
        const std::size_t m = targets_.size();
        if (m == 0U || value_limit_ == 0ULL) return;

        std::vector<uint64_t> k_local;
        const std::vector<uint64_t>* k_sorted = nullptr;
        if (k_avail_override != nullptr) {
            k_sorted = k_avail_override;
        } else if (pool_ripped.empty()) {
            k_sorted = &d3.pool();
        } else {
            const auto& dp = d3.pool();
            k_local.reserve(dp.size());
            for (std::size_t i = 0; i < dp.size(); ++i) {
                if (!d3.pool_index_ripped(i, pool_ripped)) k_local.push_back(dp[i]);
            }
            k_sorted = &k_local;
        }
        SmallHashSet64 k_set;
        k_set.build(*k_sorted);

        auto lookup_depth = [&](uint64_t v) noexcept -> int {
            if (k_set.contains(v)) return 0;
            return d3.depth_of_allowed(v, pool_ripped);
        };

        auto reconstruct_val = [&](uint64_t v, std::vector<StepOp>& steps) -> bool {
            if (k_set.contains(v)) return true;
            std::vector<StepOp> tmp;
            if (!d3.reconstruct_allowed(v, pool_ripped, tmp)) return false;
            for (const auto& s : tmp) steps.push_back(s);
            return true;
        };

        // Build per-target evaluation variants: base T_i plus Overshoot-MultiQR lifts T_i * d <= L!
        struct TargetVariant {
            uint64_t T_eff = 0ULL;
            uint64_t lift_d = 1ULL;
            uint8_t ti = 0U;
            uint8_t d_cost = 0U;  // 0 if d==1 or d in K_avail, 1 if d in D1
        };
        std::vector<TargetVariant> variants;
        variants.reserve(m * 6U);

        // Collect a few small valid D1 multipliers in case K_avail lacks small lift factors
        std::vector<uint64_t> small_d1_lifts;
        if (cfg.enable_overshoot_multi_qr) {
            const auto& D1 = d3.d1_entries();
            small_d1_lifts.reserve(16U);
            for (std::size_t di = 0; di < D1.size(); ++di) {
                const uint64_t v = D1[di].val;
                if (v >= 2ULL && v <= 64ULL && !k_set.contains(v) &&
                    d3.d1_allowed(static_cast<uint32_t>(di), pool_ripped)) {
                    small_d1_lifts.push_back(v);
                }
            }
            std::sort(small_d1_lifts.begin(), small_d1_lifts.end());
            small_d1_lifts.erase(std::unique(small_d1_lifts.begin(), small_d1_lifts.end()), small_d1_lifts.end());
        }

        int sum_bits = 0;
        int max_t_bits = 0;
        for (std::size_t ti = 0; ti < m; ++ti) {
            const uint64_t T = targets_[ti];
            const int tb = bit_len(T);
            sum_bits += tb;
            max_t_bits = std::max(max_t_bits, tb);
            variants.push_back(TargetVariant{T, 1ULL, static_cast<uint8_t>(ti), 0U});

            if (cfg.enable_overshoot_multi_qr && T > 0ULL) {
                const uint64_t d_cap = value_limit_ / T;
                if (d_cap >= 2ULL) {
                    int added_k = 0;
                    for (uint64_t d : *k_sorted) {
                        if (d < 2ULL) continue;
                        if (d > d_cap) break;
                        variants.push_back(TargetVariant{T * d, d, static_cast<uint8_t>(ti), 0U});
                        if (++added_k >= 5) break;
                    }
                    if (added_k < 3) {
                        int added_d1 = 0;
                        for (uint64_t d : small_d1_lifts) {
                            if (d > d_cap) break;
                            variants.push_back(TargetVariant{T * d, d, static_cast<uint8_t>(ti), 1U});
                            if (++added_d1 >= 2) break;
                        }
                    }
                }
            }
        }

        const int avg_bits = std::max(4, sum_bits / static_cast<int>(m));
        const bool narrow_band = (max_t_bits >= 20);
        const int half_w = std::max(2, cfg.qr_band_half_width);
        const int center_b = avg_bits / 2;
        const int lo_b = narrow_band ? std::max(3, center_b - half_w) : 2;
        const int hi_b = narrow_band ? std::min(std::max(lo_b + 1, max_t_bits - 2), center_b + half_w)
                                     : std::max(3, max_t_bits - 1);

        // Gather 100% sqrt(T)-band divisors u from K_avail, D1(bit-indexed), and D2(bit-indexed) center-out!
        struct DivCand {
            uint64_t u;
            uint8_t depth;
        };
        std::vector<DivCand> divs;
        divs.reserve(k_sorted->size() + 4096U + cfg.max_d2_qr_divisors);

        for (uint64_t v : *k_sorted) {
            if (v < 2ULL) continue;
            const int b = bit_len(v);
            if (!narrow_band || (b >= std::max(2, lo_b - 4) && b <= std::min(62, hi_b + 4))) {
                divs.push_back(DivCand{v, 0U});
            }
        }

        const auto& D1 = d3.d1_entries();
        const auto& d1_buckets = d3.d1_by_bitlen();
        const int d1_lo = narrow_band ? std::max(2, lo_b - 3) : 2;
        const int d1_hi = narrow_band ? std::min(63, hi_b + 3) : 63;
        for (int b = d1_lo; b <= d1_hi; ++b) {
            for (uint32_t di : d1_buckets[static_cast<std::size_t>(b)]) {
                if (D1[di].val >= 2ULL && d3.d1_allowed(di, pool_ripped)) {
                    divs.push_back(DivCand{D1[di].val, 1U});
                }
            }
        }

        // Center-out bit-width order inside [lo_b .. hi_b] so exact sqrt(T) divisors come FIRST!
        const auto& D2 = d3.d2_entries();
        const auto& d2_buckets = d3.d2_by_bitlen();
        if (!D2.empty() && cfg.max_d2_qr_divisors > 0U) {
            std::vector<int> b_order;
            b_order.reserve(static_cast<std::size_t>(hi_b - lo_b + 1));
            for (int delta = 0; delta <= (hi_b - lo_b + 2); ++delta) {
                if (delta == 0) {
                    if (center_b >= lo_b && center_b <= hi_b) b_order.push_back(center_b);
                } else {
                    if (center_b - delta >= lo_b && center_b - delta <= hi_b) b_order.push_back(center_b - delta);
                    if (center_b + delta >= lo_b && center_b + delta <= hi_b) b_order.push_back(center_b + delta);
                }
            }
            // Count total entries in band to compute uniform stride when band exceeds max_d2_qr_divisors
            std::size_t band_total = 0U;
            for (int b : b_order) band_total += d2_buckets[static_cast<std::size_t>(b)].size();

            if (band_total > 0U) {
                const std::size_t stride = std::max<std::size_t>(1U, band_total / cfg.max_d2_qr_divisors);
                std::size_t added = 0U;
                for (int b : b_order) {
                    const auto& bkt = d2_buckets[static_cast<std::size_t>(b)];
                    for (std::size_t idx = 0; idx < bkt.size() && added < cfg.max_d2_qr_divisors; idx += stride) {
                        const uint32_t d2i = bkt[idx];
                        if (D2[d2i].val >= 2ULL && d3.d2_allowed(d2i, pool_ripped)) {
                            divs.push_back(DivCand{D2[d2i].val, 2U});
                            ++added;
                        }
                    }
                    if (added >= cfg.max_d2_qr_divisors) break;
                }
            }
        }

        if (divs.empty()) return;

        int threads = num_threads;
        if (threads <= 0) {
#ifdef _OPENMP
            threads = std::max(1, omp_get_max_threads());
#else
            threads = 1;
#endif
        }

        struct QRPairRecord {
            uint64_t u = 0ULL;
            uint8_t ti = 0U;
            uint8_t tj = 0U;
            uint64_t di = 1ULL;
            uint64_t dj = 1ULL;
            uint64_t qi = 0ULL;
            uint64_t qj = 0ULL;
            uint64_t ri = 0ULL;
            uint64_t rj = 0ULL;
            bool neg_i = false;
            bool neg_j = false;
            int est_ops = 999;
        };

        struct QRSingleRecord {
            uint64_t u = 0ULL;
            uint8_t ti = 0U;
            uint64_t lift_d = 1ULL;
            uint64_t q = 0ULL;
            uint64_t r = 0ULL;
            bool neg = false;
            int est_ops = 999;
        };

        std::vector<std::vector<QRSingleRecord>> t_singles(static_cast<std::size_t>(threads));
        std::vector<std::vector<QRPairRecord>> t_pairs(static_cast<std::size_t>(threads));
        std::vector<std::vector<HubSuggestion>> t_hubs(static_cast<std::size_t>(threads));

        struct VarQR {
            uint64_t q = 0ULL;
            uint64_t abs_r = 0ULL;
            uint64_t lift_d = 1ULL;
            uint8_t ti = 0U;
            uint8_t d_cost = 0U;
            bool neg_r = false;
            int dq = -1;
            int dr = -1;
            bool valid = false;
        };

        const int n_divs = static_cast<int>(divs.size());
        const std::size_t nv = variants.size();

#ifdef _OPENMP
#pragma omp parallel num_threads(threads)
#endif
        {
            int tid = 0;
#ifdef _OPENMP
            tid = omp_get_thread_num();
#endif
            auto& my_singles = t_singles[static_cast<std::size_t>(tid)];
            auto& my_pairs = t_pairs[static_cast<std::size_t>(tid)];
            auto& my_hubs = t_hubs[static_cast<std::size_t>(tid)];

            std::vector<int> best_s_cost(m, 999);
            std::vector<QRSingleRecord> best_s_rec(m);
            // Keep candidate variants per target for cross-target pair check
            std::vector<VarQR> cand_vars;
            cand_vars.reserve(nv);

#ifdef _OPENMP
#pragma omp for schedule(dynamic, 128)
#endif
            for (int di = 0; di < n_divs; ++di) {
                const uint64_t u = divs[static_cast<std::size_t>(di)].u;
                const int du = static_cast<int>(divs[static_cast<std::size_t>(di)].depth);
                const uint64_t max_q_lim = value_limit_ / u;
                if (max_q_lim == 0ULL) continue;

                int hit_targets = 0;
                uint64_t hit_mask = 0ULL;
                cand_vars.clear();

                for (std::size_t vi = 0; vi < nv; ++vi) {
                    const auto& tv = variants[vi];
                    const uint64_t T = tv.T_eff;
                    VarQR vqr{};
                    vqr.ti = tv.ti;
                    vqr.lift_d = tv.lift_d;
                    vqr.d_cost = tv.d_cost;

                    if (T < u) {
                        const uint64_t r = u - T;
                        if (r >= 1ULL) {
                            vqr.q = 1ULL;
                            vqr.abs_r = r;
                            vqr.neg_r = true;
                            vqr.dq = 0;
                            vqr.dr = lookup_depth(r);
                            vqr.valid = true;
                        }
                    } else {
                        uint64_t q = T / u;
                        uint64_t rem = T - q * u;
                        bool neg = false;
                        if (rem > (u / 2ULL) && q < max_q_lim) {
                            ++q;
                            rem = q * u - T;
                            neg = true;
                        }
                        vqr.q = q;
                        vqr.abs_r = rem;
                        vqr.neg_r = neg;
                        vqr.dq = (q == 1ULL) ? 0 : lookup_depth(q);
                        vqr.dr = (rem == 0ULL) ? 0 : lookup_depth(rem);
                        vqr.valid = (q >= 1ULL && q <= max_q_lim);
                    }

                    if (!vqr.valid) continue;

                    const bool q_ok = (vqr.dq >= 0);
                    const bool r_ok = (vqr.dr >= 0);
                    if (q_ok && r_ok) {
                        const int mul_op = (vqr.q == 1ULL) ? 0 : 1;
                        const int add_op = (vqr.abs_r == 0ULL) ? 0 : 1;
                        const int div_op = (vqr.lift_d > 1ULL) ? (1 + static_cast<int>(vqr.d_cost)) : 0;
                        const int est = du + vqr.dq + vqr.dr + mul_op + add_op + div_op;
                        if ((hit_mask & (uint64_t{1} << tv.ti)) == 0ULL) {
                            ++hit_targets;
                            hit_mask |= (uint64_t{1} << tv.ti);
                        }
                        if (est < best_s_cost[tv.ti]) {
                            best_s_cost[tv.ti] = est;
                            best_s_rec[tv.ti] = QRSingleRecord{
                                u, tv.ti, tv.lift_d, vqr.q, vqr.abs_r, vqr.neg_r, est};
                        }
                    }

                    // Keep any variant where at least q or r hit D3 (or base variant when m <= 16) for pair matching!
                    if (q_ok || r_ok || (tv.lift_d == 1ULL && m <= 16U)) {
                        cand_vars.push_back(vqr);
                    }
                }

                // Multi-target pairwise quotient/remainder collision detection for this shared divisor u!
                double hub_bonus = 0.0;
                uint64_t pair_mask = hit_mask;
                const std::size_t nc = cand_vars.size();
                for (std::size_t i = 0; i < nc; ++i) {
                    const auto& vi = cand_vars[i];
                    for (std::size_t j = i + 1U; j < nc; ++j) {
                        const auto& vj = cand_vars[j];
                        if (vi.ti == vj.ti) continue;

                        const int div_extra = ((vi.lift_d > 1ULL) ? (1 + static_cast<int>(vi.d_cost)) : 0) +
                                              ((vj.lift_d > 1ULL) ? (1 + static_cast<int>(vj.d_cost)) : 0);

                        const bool eq_q = (vi.q == vj.q);
                        const uint64_t dq_diff = (vi.q > vj.q) ? (vi.q - vj.q) : (vj.q - vi.q);
                        const int dq_diff_d = (!eq_q && dq_diff >= 1ULL && (vi.dr >= 0 && vj.dr >= 0))
                                                  ? lookup_depth(dq_diff)
                                                  : -1;
                        const bool close_q = (!eq_q && dq_diff_d >= 0 && dq_diff_d <= 1);

                        const bool eq_r = (vi.abs_r == vj.abs_r && vi.abs_r > 0ULL);
                        const uint64_t dr_diff = (vi.abs_r > vj.abs_r) ? (vi.abs_r - vj.abs_r)
                                                                       : (vj.abs_r - vi.abs_r);
                        const int dr_diff_d = (!eq_r && dr_diff >= 1ULL && (vi.dq >= 0 && vj.dq >= 0))
                                                  ? lookup_depth(dr_diff)
                                                  : -1;
                        const bool close_r = (!eq_r && dr_diff_d >= 0 && dr_diff_d <= 1);

                        // Case A: Shared exact quotient q_i == q_j (shares BOTH u and u*q!)
                        if (eq_q && vi.dq >= 0 && vi.dr >= 0 && vj.dr >= 0) {
                            const int est = du + vi.dq + vi.dr + vj.dr + 3 + div_extra;
                            if (my_pairs.size() < 96U) {
                                my_pairs.push_back(QRPairRecord{
                                    u, vi.ti, vj.ti, vi.lift_d, vj.lift_d,
                                    vi.q, vj.q, vi.abs_r, vj.abs_r,
                                    vi.neg_r, vj.neg_r, est});
                            }
                            hub_bonus += 5.0;
                            pair_mask |= (uint64_t{1} << vi.ti) | (uint64_t{1} << vj.ti);
                        }
                        // Case B: Close quotient |q_i - q_j| in K U D1(K)
                        else if (close_q && vi.dr >= 0 && vj.dr >= 0 && (vi.dq >= 0 || vj.dq >= 0)) {
                            const int base_dq = (vi.dq >= 0 && (vj.dq < 0 || vi.dq <= vj.dq)) ? vi.dq : vj.dq;
                            const int est = du + base_dq + dq_diff_d + 1 + vi.dr + vj.dr + 4 + div_extra;
                            if (my_pairs.size() < 96U) {
                                my_pairs.push_back(QRPairRecord{
                                    u, vi.ti, vj.ti, vi.lift_d, vj.lift_d,
                                    vi.q, vj.q, vi.abs_r, vj.abs_r,
                                    vi.neg_r, vj.neg_r, est});
                            }
                            hub_bonus += 3.5;
                            pair_mask |= (uint64_t{1} << vi.ti) | (uint64_t{1} << vj.ti);
                        }
                        // Case C: Shared/close remainder with both quotients in D3(K)
                        else if ((eq_r || close_r) && vi.dq >= 0 && vj.dq >= 0 && (vi.dr >= 0 || vj.dr >= 0)) {
                            const int base_dr = (vi.dr >= 0 && (vj.dr < 0 || vi.dr <= vj.dr)) ? vi.dr : vj.dr;
                            const int extra_r = eq_r ? 0 : (dr_diff_d + 1);
                            const int est = du + vi.dq + vj.dq + base_dr + extra_r + 4 + div_extra;
                            if (my_pairs.size() < 96U) {
                                my_pairs.push_back(QRPairRecord{
                                    u, vi.ti, vj.ti, vi.lift_d, vj.lift_d,
                                    vi.q, vj.q, vi.abs_r, vj.abs_r,
                                    vi.neg_r, vj.neg_r, est});
                            }
                            hub_bonus += 2.5;
                            pair_mask |= (uint64_t{1} << vi.ti) | (uint64_t{1} << vj.ti);
                        }
                        // Case D: Both targets have complete exact QR hits on the SAME divisor u!
                        else if (vi.dq >= 0 && vi.dr >= 0 && vj.dq >= 0 && vj.dr >= 0) {
                            const int est = du + vi.dq + vi.dr + vj.dq + vj.dr + 4 + div_extra;
                            if (est <= 16 && my_pairs.size() < 96U) {
                                my_pairs.push_back(QRPairRecord{
                                    u, vi.ti, vj.ti, vi.lift_d, vj.lift_d,
                                    vi.q, vj.q, vi.abs_r, vj.abs_r,
                                    vi.neg_r, vj.neg_r, est});
                            }
                            hub_bonus += 2.0;
                            pair_mask |= (uint64_t{1} << vi.ti) | (uint64_t{1} << vj.ti);
                        } else if (eq_q || close_q) {
                            hub_bonus += eq_q ? 1.8 : 0.8;
                            pair_mask |= (uint64_t{1} << vi.ti) | (uint64_t{1} << vj.ti);
                        }
                    }
                }

                if (du >= 1 && (hit_targets >= 2 || hub_bonus >= 2.5)) {
                    if (my_hubs.size() < 128U) {
                        my_hubs.push_back(HubSuggestion{
                            u, static_cast<double>(hit_targets) * 2.5 + hub_bonus - static_cast<double>(du) * 0.6,
                            pair_mask, true});
                    }
                }
            }

            for (std::size_t ti = 0; ti < m; ++ti) {
                if (best_s_cost[ti] < 999) {
                    my_singles.push_back(best_s_rec[ti]);
                }
            }
        }

        // Helper to emit exact steps for T = (u * q +/- r) / lift_d
        auto emit_qr_target = [&](uint64_t u, uint64_t q, uint64_t abs_r, bool neg_r,
                                  uint64_t lift_d, uint64_t T,
                                  std::vector<StepOp>& steps, bool u_done, bool q_done, bool r_done) -> bool {
            if (!u_done && !reconstruct_val(u, steps)) return false;
            const uint64_t T_eff = T * lift_d;
            uint64_t prod = u;
            if (q > 1ULL) {
                if (!q_done && !reconstruct_val(q, steps)) return false;
                if (!eval_op(OP_MUL, u, q, value_limit_, prod)) return false;
                steps.push_back(StepOp{OP_MUL, u, q, prod});
            }
            uint64_t cur = prod;
            if (abs_r > 0ULL) {
                if (!r_done && !reconstruct_val(abs_r, steps)) return false;
                const Op rop = neg_r ? OP_SUB : OP_ADD;
                if (!eval_op(rop, prod, abs_r, value_limit_, cur) || cur != T_eff) return false;
                steps.push_back(StepOp{rop, prod, abs_r, cur});
            } else {
                if (cur != T_eff) return false;
            }
            if (lift_d > 1ULL) {
                if (!reconstruct_val(lift_d, steps)) return false;
                uint64_t out = 0ULL;
                if (!eval_op(OP_DIV, cur, lift_d, value_limit_, out) || out != T) return false;
                steps.push_back(StepOp{OP_DIV, cur, lift_d, out});
            }
            return true;
        };

        // Reconstruct & verify best single-target QR hits per target.
        std::vector<QRSingleRecord> global_singles(m);
        std::vector<int> global_s_cost(m, 999);
        for (const auto& tv : t_singles) {
            for (const auto& r : tv) {
                if (r.est_ops < global_s_cost[r.ti]) {
                    global_s_cost[r.ti] = r.est_ops;
                    global_singles[r.ti] = r;
                }
            }
        }
        for (std::size_t ti = 0; ti < m; ++ti) {
            if (global_s_cost[ti] >= 999) continue;
            const auto& r = global_singles[ti];
            std::vector<StepOp> raw;
            if (!emit_qr_target(r.u, r.q, r.r, r.neg, r.lift_d, targets_[ti], raw, false, false, false)) continue;
            SynthHit sh{};
            if (verify_and_compact_steps(
                    raw, *k_sorted, value_limit_, targets_,
                    sh.steps, sh.target_mask, sh.net_ops)) {
                sh.kind = HIT_MULTI_QR_SINGLE;
                sh.uses_overshoot_div = (r.lift_d > 1ULL);
                sh.shared_hub = r.u;
                out_hits.push_back(std::move(sh));
            }
        }

        // Reconstruct & verify top multi-target QR pair hits (including Overshoot-MultiQR!).
        std::vector<QRPairRecord> all_pairs;
        for (const auto& tv : t_pairs) {
            for (const auto& p : tv) all_pairs.push_back(p);
        }
        std::sort(all_pairs.begin(), all_pairs.end(), [](const QRPairRecord& a, const QRPairRecord& b) {
            return a.est_ops < b.est_ops;
        });

        const std::size_t max_pairs_eval = std::min<std::size_t>(all_pairs.size(), 96U);
        for (std::size_t pi = 0; pi < max_pairs_eval; ++pi) {
            const auto& pr = all_pairs[pi];
            std::vector<StepOp> raw;
            if (!reconstruct_val(pr.u, raw)) continue;

            const int dqi = (pr.qi == 1ULL) ? 0 : lookup_depth(pr.qi);
            const int dqj = (pr.qj == 1ULL) ? 0 : lookup_depth(pr.qj);
            const int dri = (pr.ri == 0ULL) ? 0 : lookup_depth(pr.ri);
            const int drj = (pr.rj == 0ULL) ? 0 : lookup_depth(pr.rj);
            const bool qi_in = (dqi >= 0);
            const bool qj_in = (dqj >= 0);
            const bool ri_in = (dri >= 0);
            const bool rj_in = (drj >= 0);

            bool qi_done = false;
            bool qj_done = false;
            bool ri_done = false;
            bool rj_done = false;

            if (pr.qi != pr.qj && (!qi_in || !qj_in || dqi >= 2 || dqj >= 2)) {
                const uint64_t dq = (pr.qi > pr.qj) ? (pr.qi - pr.qj) : (pr.qj - pr.qi);
                const int ddq = (dq >= 1ULL) ? lookup_depth(dq) : -1;
                if (ddq >= 0 && ddq <= 1) {
                    const bool build_i_first = qi_in && (!qj_in || dqi <= dqj);
                    if (build_i_first && pr.qi > 1ULL) {
                        std::vector<StepOp> tmp;
                        if (reconstruct_val(pr.qi, tmp) && reconstruct_val(dq, tmp)) {
                            const Op qop = (pr.qj > pr.qi) ? OP_ADD : OP_SUB;
                            uint64_t chk = 0ULL;
                            if (eval_op(qop, pr.qi, dq, value_limit_, chk) && chk == pr.qj) {
                                for (const auto& s : tmp) raw.push_back(s);
                                raw.push_back(StepOp{qop, pr.qi, dq, pr.qj});
                                qi_done = true;
                                qj_done = true;
                            }
                        }
                    } else if (qj_in && pr.qj > 1ULL) {
                        std::vector<StepOp> tmp;
                        if (reconstruct_val(pr.qj, tmp) && reconstruct_val(dq, tmp)) {
                            const Op qop = (pr.qi > pr.qj) ? OP_ADD : OP_SUB;
                            uint64_t chk = 0ULL;
                            if (eval_op(qop, pr.qj, dq, value_limit_, chk) && chk == pr.qi) {
                                for (const auto& s : tmp) raw.push_back(s);
                                raw.push_back(StepOp{qop, pr.qj, dq, pr.qi});
                                qi_done = true;
                                qj_done = true;
                            }
                        }
                    }
                }
            }

            if (pr.ri > 0ULL && pr.rj > 0ULL && pr.ri != pr.rj && (!ri_in || !rj_in)) {
                const uint64_t dr = (pr.ri > pr.rj) ? (pr.ri - pr.rj) : (pr.rj - pr.ri);
                const int ddr = (dr >= 1ULL) ? lookup_depth(dr) : -1;
                if (ddr >= 0 && ddr <= 1) {
                    if (ri_in) {
                        std::vector<StepOp> tmp;
                        if (reconstruct_val(pr.ri, tmp) && reconstruct_val(dr, tmp)) {
                            const Op rop = (pr.rj > pr.ri) ? OP_ADD : OP_SUB;
                            uint64_t chk = 0ULL;
                            if (eval_op(rop, pr.ri, dr, value_limit_, chk) && chk == pr.rj) {
                                for (const auto& s : tmp) raw.push_back(s);
                                raw.push_back(StepOp{rop, pr.ri, dr, pr.rj});
                                ri_done = true;
                                rj_done = true;
                            }
                        }
                    } else if (rj_in) {
                        std::vector<StepOp> tmp;
                        if (reconstruct_val(pr.rj, tmp) && reconstruct_val(dr, tmp)) {
                            const Op rop = (pr.ri > pr.rj) ? OP_ADD : OP_SUB;
                            uint64_t chk = 0ULL;
                            if (eval_op(rop, pr.rj, dr, value_limit_, chk) && chk == pr.ri) {
                                for (const auto& s : tmp) raw.push_back(s);
                                raw.push_back(StepOp{rop, pr.rj, dr, pr.ri});
                                ri_done = true;
                                rj_done = true;
                            }
                        }
                    }
                }
            }

            if (!emit_qr_target(pr.u, pr.qi, pr.ri, pr.neg_i, pr.di, targets_[pr.ti], raw, true, qi_done, ri_done)) continue;
            if (!emit_qr_target(pr.u, pr.qj, pr.rj, pr.neg_j, pr.dj, targets_[pr.tj], raw, true,
                                qj_done || (pr.qi == pr.qj), rj_done || (pr.ri == pr.rj))) {
                continue;
            }

            SynthHit sh{};
            if (verify_and_compact_steps(
                    raw, *k_sorted, value_limit_, targets_,
                    sh.steps, sh.target_mask, sh.net_ops) &&
                std::popcount(sh.target_mask) >= 2) {
                sh.kind = HIT_MULTI_QR_PAIR;
                sh.uses_overshoot_div = (pr.di > 1ULL || pr.dj > 1ULL);
                sh.shared_hub = pr.u;
                out_hits.push_back(std::move(sh));
            }
        }

        std::sort(out_hits.begin(), out_hits.end(), [](const SynthHit& a, const SynthHit& b) {
            const double ra = a.ops_per_target();
            const double rb = b.ops_per_target();
            if (std::abs(ra - rb) > 1e-9) return ra < rb;
            return a.net_ops < b.net_ops;
        });

        for (const auto& tv : t_hubs) {
            for (const auto& h : tv) out_hubs.push_back(h);
        }
        std::sort(out_hubs.begin(), out_hubs.end(), [](const HubSuggestion& a, const HubSuggestion& b) {
            return a.score > b.score;
        });
        if (out_hubs.size() > 64U) out_hubs.resize(64U);
    }

    const std::vector<uint64_t>& targets() const noexcept { return targets_; }
    const std::vector<PairBridge>& pair_bridges() const noexcept { return pair_bridges_; }
    std::size_t size() const noexcept { return size_; }
    std::size_t overshoot_lift_count() const noexcept { return overshoot_lift_count_; }
    std::size_t multi_target_value_count() const noexcept { return multi_target_value_count_; }

private:
    bool find_edge_for_target(uint64_t key, uint8_t tidx, RevTargetEdge& out) const {
        RevSlot sl{};
        if (!find(key, sl)) return false;
        if (sl.best.tidx == tidx) {
            out = sl.best;
            return true;
        }
        auto it = multi_edges_.find(key);
        if (it == multi_edges_.end()) return false;
        for (const auto& e : it->second) {
            if (e.tidx == tidx) {
                out = e;
                return true;
            }
        }
        return false;
    }

    // Insert or merge target_mask into open-addressing RevSlot table. Returns true if new key or new target bit.
    bool add_rev_value(uint64_t val, const RevTargetEdge& edge) {
        if (val == 0ULL || mask_ == 0U) return false;
        if (size_ * 10U >= slots_.size() * 7U) return false;  // keep load <= 0.70

        const uint64_t tbit = uint64_t{1} << edge.tidx;
        std::size_t pos = static_cast<std::size_t>(fib_hash64(val)) & mask_;
        while (true) {
            RevSlot& sl = slots_[pos];
            if (sl.key == 0ULL) {
                sl.key = val;
                sl.target_mask = tbit;
                sl.best = edge;
                ++size_;
                return true;
            }
            if (sl.key == val) {
                const bool is_new_target = (sl.target_mask & tbit) == 0ULL;
                const bool had_multi = std::popcount(sl.target_mask) >= 2;
                sl.target_mask |= tbit;
                if (edge.cost < sl.best.cost) {
                    const RevTargetEdge prev = sl.best;
                    sl.best = edge;
                    if (!had_multi && std::popcount(sl.target_mask) >= 2) {
                        auto& vec = multi_edges_[val];
                        vec.push_back(prev);
                        vec.push_back(edge);
                    } else if (had_multi) {
                        upsert_multi_edge(val, edge);
                    }
                } else if (std::popcount(sl.target_mask) >= 2) {
                    if (!had_multi) {
                        auto& vec = multi_edges_[val];
                        vec.push_back(sl.best);
                        vec.push_back(edge);
                    } else {
                        upsert_multi_edge(val, edge);
                    }
                }
                return is_new_target;
            }
            pos = (pos + 1U) & mask_;
        }
    }

    void upsert_multi_edge(uint64_t val, const RevTargetEdge& edge) {
        auto& vec = multi_edges_[val];
        for (auto& existing : vec) {
            if (existing.tidx == edge.tidx) {
                if (edge.cost < existing.cost) existing = edge;
                return;
            }
        }
        vec.push_back(edge);
    }

    std::vector<uint64_t> targets_;
    std::vector<RevSlot> slots_;
    std::size_t mask_ = 0U;
    std::size_t size_ = 0U;
    std::unordered_map<uint64_t, std::vector<RevTargetEdge>> multi_edges_;
    std::vector<PairBridge> pair_bridges_;
    std::size_t overshoot_lift_count_ = 0U;
    std::size_t multi_target_value_count_ = 0U;
    uint64_t value_limit_ = 0ULL;
};

}  // namespace joint_basis_d3
