#pragma once

// Clean-room C++20 Step B: Fast Multi-Target D1/D2/QR Beam Re-Synthesis
// for Wave 45B SM-Hub-LNS (zero-GPU, tiny |K| ~ 24-32 register pools).

#include <algorithm>
#include <bit>
#include <cstdint>
#include <random>
#include <utility>
#include <vector>

#include "sm_algebra.hpp"
#include "sm_arith.hpp"
#include "sm_matcher.hpp"

namespace sm_hub {

struct BeamConfig {
    int beam_width = 48;
    int max_recipe_ops = 6;
    int budget_ops = 0;      // max added ops (= freed_ops - 1, strict improvement only)
    int max_anchors = 3;
    bool use_anchors = true;
};

struct BeamStats {
    int states_expanded = 0;
    int completes_found = 0;
    int anchors_seeded = 0;
};

struct BeamResult {
    bool complete = false;
    int ops_used = 0;
    int anchors_committed = 0;
    std::vector<OpStep> steps;
};

namespace beam_detail {

// Cheap optimistic bound (0..2) on ops needed to build T from V U extras.
// Deliberately kept LOW: over-estimates would prune valid QR-with-extras
// rebuilds (e.g. T = q*u +- r with u a committed extra), so the floor is 2.
inline int quick_lb_cost(const ExactPoolIndex& idx,
                         const std::vector<uint64_t>& sorted_extras,
                         uint64_t T) {
    if (idx.v_map.contains(T)) return 0;
    if (std::binary_search(sorted_extras.begin(), sorted_extras.end(), T)) return 0;
    if (idx.d1_map.contains(T)) return 1;
    const auto avail = [&](uint64_t y) {
        return idx.v_map.contains(y) ||
               std::binary_search(sorted_extras.begin(), sorted_extras.end(), y);
    };
    for (uint64_t x : sorted_extras) {
        if (T > x && avail(T - x)) return 1;
        if (x > T && avail(x - T)) return 1;
        if (T <= idx.limit - x && avail(T + x)) return 1;
        if (x > 1ULL && (T % x) == 0ULL && avail(T / x)) return 1;
        if (x > T && (x % T) == 0ULL && avail(x / T)) return 1;
        if (x > 1ULL &&
            static_cast<uint128_t>(T) * static_cast<uint128_t>(x) <= static_cast<uint128_t>(idx.limit) &&
            avail(T * x)) {
            return 1;
        }
    }
    return 2;
}

// Exact recipe for one target using base pool V plus already-committed extras.
// Returned steps reference only V values and append-ordered extras.
inline bool solve_target(
    const ExactPoolIndex& idx,
    const std::vector<uint64_t>& sorted_extras,
    uint64_t T,
    int max_ops,
    std::vector<OpStep>& recipe_out,
    int& cost_out) {
    recipe_out.clear();
    cost_out = 99;
    if (T < 1ULL || T > idx.limit) return false;
    if (max_ops < 0) return false;

    if (idx.v_map.contains(T) ||
        std::binary_search(sorted_extras.begin(), sorted_extras.end(), T)) {
        cost_out = 0;
        return true;
    }
    if (max_ops <= 0) return false;

    std::vector<OpStep> best;
    int best_c = 99;
    const uint64_t L = idx.limit;

    // (a) one op combining an extra with a value in V
    for (uint64_t x : sorted_extras) {
        std::vector<OpStep> cand;
        if (T > x && idx.v_map.contains(T - x)) {
            cand.push_back(OpStep{OP_ADD, x, T - x, T});
        } else if (x > T && idx.v_map.contains(x - T)) {
            cand.push_back(OpStep{OP_SUB, x, x - T, T});
        } else if (T <= L - x && idx.v_map.contains(T + x)) {
            cand.push_back(OpStep{OP_SUB, T + x, x, T});
        } else if (x > 1ULL && (T % x) == 0ULL && idx.v_map.contains(T / x)) {
            cand.push_back(OpStep{OP_MUL, x, T / x, T});
        } else if (x > T && (x % T) == 0ULL && idx.v_map.contains(x / T)) {
            cand.push_back(OpStep{OP_DIV, x, x / T, T});
        } else if (x > 1ULL &&
                   static_cast<uint128_t>(T) * static_cast<uint128_t>(x) <= static_cast<uint128_t>(L) &&
                   idx.v_map.contains(T * x)) {
            cand.push_back(OpStep{OP_DIV, T * x, x, T});
        }
        if (!cand.empty() && 1 < best_c) {
            best_c = 1;
            best = std::move(cand);
        }
    }

    // (b) one op combining two extras (target-reuses-target!)
    if (best_c > 1) {
        const int ne = static_cast<int>(sorted_extras.size());
        for (int a = 0; a < ne && best_c > 1; ++a) {
            for (int b = a; b < ne && best_c > 1; ++b) {
                const uint64_t x = sorted_extras[static_cast<std::size_t>(a)];
                const uint64_t y = sorted_extras[static_cast<std::size_t>(b)];
                if (static_cast<uint128_t>(x) + static_cast<uint128_t>(y) ==
                    static_cast<uint128_t>(T)) {
                    best.assign(1, OpStep{OP_ADD, x, y, T});
                    best_c = 1;
                } else if (x > y && x - y == T) {
                    best.assign(1, OpStep{OP_SUB, x, y, T});
                    best_c = 1;
                } else if (y > x && y - x == T) {
                    best.assign(1, OpStep{OP_SUB, y, x, T});
                    best_c = 1;
                } else if (y > 1ULL && (T % y) == 0ULL && T / y == x) {
                    best.assign(1, OpStep{OP_MUL, x, y, T});
                    best_c = 1;
                } else if (x > 1ULL && (y % x) == 0ULL && y / x == T) {
                    best.assign(1, OpStep{OP_DIV, y, x, T});
                    best_c = 1;
                }
            }
        }
    }

    // (c) base pool recipe (V / D1(V) / D2(K) / QR / DivLift patterns)
    {
        std::vector<OpStep> s;
        int c = 99;
        if (idx.find_best_recipe(T, max_ops, s, c)) {
            if (c < best_c) {
                best_c = c;
                best = std::move(s);
            }
        }
    }

    // (d) QR with divider u taken from extras: T = q*u +- r (q, r from V/D1/D2/extras)
    if (max_ops >= 2 && best_c > 2) {
        for (uint64_t u : sorted_extras) {
            if (u <= 1ULL || u > T) continue;
            const uint64_t q0 = T / u;
            if (q0 == 0ULL) continue;
            const uint64_t r0 = T % u;

            auto build_qr = [&](uint64_t q, uint64_t r, bool is_sub) {
                if (q == 0ULL) return;
                if (static_cast<uint128_t>(q) * static_cast<uint128_t>(u) >
                    static_cast<uint128_t>(L)) {
                    return;
                }
                std::vector<OpStep> outp;
                if (idx.v_map.contains(q) ||
                    std::binary_search(sorted_extras.begin(), sorted_extras.end(), q)) {
                    // q already available at 0 ops
                } else if (idx.d1_map.contains(q)) {
                    idx.append_d1_steps(q, outp);
                } else if (idx.d2_map.contains(q)) {
                    if (!idx.append_d2_steps(q, outp)) return;
                } else {
                    return;
                }
                if (r != 0ULL) {
                    if (idx.v_map.contains(r) ||
                        std::binary_search(sorted_extras.begin(), sorted_extras.end(), r)) {
                        // r already available at 0 ops
                    } else if (idx.d1_map.contains(r)) {
                        idx.append_d1_steps(r, outp);
                    } else if (idx.d2_map.contains(r)) {
                        if (!idx.append_d2_steps(r, outp)) return;
                    } else {
                        return;
                    }
                }
                const uint64_t qu = q * u;
                outp.push_back(OpStep{OP_MUL, q, u, qu});
                if (r != 0ULL) {
                    outp.push_back(OpStep{is_sub ? OP_SUB : OP_ADD, qu, r, T});
                }
                const int c = static_cast<int>(outp.size());
                if (c < best_c && c <= max_ops) {
                    best_c = c;
                    best = std::move(outp);
                }
            };

            if (r0 == 0ULL) {
                build_qr(q0, 0ULL, false);
            } else {
                build_qr(q0, r0, false);
                if (q0 + 1ULL <= L / u) {
                    build_qr(q0 + 1ULL, u - r0, true);
                }
            }
            if (best_c <= 2) break;
        }
    }

    if (best_c <= max_ops && best_c < 99 && !best.empty()) {
        recipe_out = std::move(best);
        cost_out = best_c;
        return true;
    }
    return false;
}

}  // namespace beam_detail

// Multi-target beam: commit shared anchors first, then solve targets cheapest-first,
// keeping the top-B states ranked by the sum of their standalone target estimates.
// Shared intermediates make this sum unsafe for rejecting states on budget.
inline BeamResult run_multi_target_beam(
    const ExactPoolIndex& idx,
    const std::vector<AlgebraicAnchor>& anchors,
    const std::vector<uint64_t>& rem_targets,
    const BeamConfig& cfg,
    std::mt19937_64& rng,
    BeamStats* stats_out) {
    BeamResult result{};
    BeamStats stats{};

    const int m = static_cast<int>(rem_targets.size());
    const int budget = cfg.budget_ops;
    if (m <= 0) {
        result.complete = true;
        if (stats_out) *stats_out = stats;
        return result;
    }
    if (m > 16 || budget < 0) {
        if (stats_out) *stats_out = stats;
        return result;
    }

    using beam_detail::quick_lb_cost;
    using beam_detail::solve_target;

    struct St {
        std::vector<OpStep> steps;
        std::vector<uint64_t> extras;  // sorted unique committed step outputs
        uint64_t rem_mask = 0ULL;
        int ops_used = 0;
        int anchors = 0;
    };

    // One operation produces at most one distinct missing target, even with sharing.
    uint64_t full_mask = 0ULL;
    for (int i = 0; i < m; ++i) {
        const auto it = rem_targets.begin() + i;
        if (std::find(rem_targets.begin(), it, *it) == it) full_mask |= uint64_t{1} << i;
    }
    auto over_budget = [budget](const St& s) {
        return std::popcount(s.rem_mask) > budget - s.ops_used;
    };

    auto drop_free_targets = [&idx, &rem_targets, m](St& s) {
        for (int ti = 0; ti < m; ++ti) {
            const uint64_t t = rem_targets[static_cast<std::size_t>(ti)];
            if (idx.v_map.contains(t) ||
                std::binary_search(s.extras.begin(), s.extras.end(), t)) {
                s.rem_mask &= ~(uint64_t{1} << ti);
            }
        }
    };

    auto ranking_cost = [&idx, &rem_targets, m](const St& s) {
        int lb = 0;
        for (int ti = 0; ti < m; ++ti) {
            if (((s.rem_mask >> ti) & 1ULL) != 0ULL) {
                lb += quick_lb_cost(idx, s.extras, rem_targets[static_cast<std::size_t>(ti)]);
            }
        }
        return lb;
    };

    std::vector<St> cur;
    {
        St root{};
        root.rem_mask = full_mask;
        drop_free_targets(root);
        if (over_budget(root)) {
            if (stats_out) *stats_out = stats;
            return result;
        }
        cur.push_back(std::move(root));
    }

    if (cfg.use_anchors) {
        const int take = std::min<int>(static_cast<int>(anchors.size()), cfg.max_anchors);
        for (int i = 0; i < take; ++i) {
            const int c = static_cast<int>(anchors[static_cast<std::size_t>(i)].steps.size());
            if (c <= 0 || c > budget) continue;
            St s{};
            s.steps = anchors[static_cast<std::size_t>(i)].steps;
            s.ops_used = c;
            s.anchors = 1;
            for (const auto& st : s.steps) s.extras.push_back(st.out);
            std::sort(s.extras.begin(), s.extras.end());
            s.extras.erase(std::unique(s.extras.begin(), s.extras.end()), s.extras.end());
            s.rem_mask = full_mask;
            drop_free_targets(s);
            if (over_budget(s)) continue;
            cur.push_back(std::move(s));
            ++stats.anchors_seeded;
        }
    }

    int guard = 0;
    while (!cur.empty() && guard < 4096) {
        ++guard;
        std::vector<St> next;
        next.reserve(cur.size() * 4 + 8);

        for (const St& s : cur) {
            if (s.rem_mask == 0ULL) {
                if (!result.complete || s.ops_used < result.ops_used) {
                    result.complete = true;
                    result.ops_used = s.ops_used;
                    result.anchors_committed = s.anchors;
                    result.steps = s.steps;
                }
                ++stats.completes_found;
                continue;
            }
            ++stats.states_expanded;
            const int slack = budget - s.ops_used;
            if (slack <= 0) continue;
            const int max_o = std::min(cfg.max_recipe_ops, slack);

            // Order remaining targets by optimistic cost; expand the 3 cheapest + 1 diverse.
            std::vector<std::pair<int, int>> order;  // (lb, ti)
            order.reserve(static_cast<std::size_t>(m));
            for (int ti = 0; ti < m; ++ti) {
                if (((s.rem_mask >> ti) & 1ULL) != 0ULL) {
                    order.emplace_back(
                        quick_lb_cost(idx, s.extras, rem_targets[static_cast<std::size_t>(ti)]), ti);
                }
            }
            std::sort(order.begin(), order.end());

            std::vector<int> sel;
            for (std::size_t k = 0U; k < order.size() && k < 3U; ++k) {
                sel.push_back(order[k].second);
            }
            if (order.size() > 3U && (rng() & 1ULL) != 0ULL) {
                const std::size_t off =
                    3U + static_cast<std::size_t>(rng()) % std::min<std::size_t>(order.size() - 3U, 4U);
                sel.push_back(order[off].second);
            }

            for (int ti : sel) {
                std::vector<OpStep> rec;
                int cost = 99;
                if (!solve_target(idx, s.extras, rem_targets[static_cast<std::size_t>(ti)],
                                  max_o, rec, cost)) {
                    continue;
                }
                if (cost > slack) continue;

                St child = s;
                child.steps.insert(child.steps.end(), rec.begin(), rec.end());
                for (const auto& st : rec) child.extras.push_back(st.out);
                std::sort(child.extras.begin(), child.extras.end());
                child.extras.erase(std::unique(child.extras.begin(), child.extras.end()),
                                   child.extras.end());
                child.ops_used += cost;
                child.rem_mask &= ~(uint64_t{1} << ti);
                drop_free_targets(child);
                if (over_budget(child)) continue;
                next.push_back(std::move(child));
            }
        }

        if (next.empty()) break;

        // Dedup identical (rem_mask, ops_used) frontier states, then keep the beam top.
        std::sort(next.begin(), next.end(), [](const St& a, const St& b) {
            if (a.rem_mask != b.rem_mask) return a.rem_mask < b.rem_mask;
            return a.ops_used < b.ops_used;
        });
        std::vector<St> uniq;
        uniq.reserve(next.size());
        for (St& s : next) {
            if (!uniq.empty() && uniq.back().rem_mask == s.rem_mask &&
                uniq.back().ops_used >= s.ops_used) {
                continue;
            }
            uniq.push_back(std::move(s));
        }

        std::vector<std::pair<int, std::size_t>> scored;
        scored.reserve(uniq.size());
        for (std::size_t k = 0U; k < uniq.size(); ++k) {
            scored.emplace_back(uniq[k].ops_used + ranking_cost(uniq[k]), k);
        }
        std::sort(scored.begin(), scored.end());
        const std::size_t keep =
            std::min<std::size_t>(static_cast<std::size_t>(cfg.beam_width), uniq.size());
        cur.clear();
        for (std::size_t k = 0U; k < keep; ++k) {
            cur.push_back(std::move(uniq[scored[k].second]));
        }
    }

    if (stats_out) *stats_out = stats;
    return result;
}

}  // namespace sm_hub
