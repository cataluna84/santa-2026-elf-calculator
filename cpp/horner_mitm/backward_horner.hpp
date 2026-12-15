#pragma once

// Multi-Stage Backward Horner Meet-in-the-Middle (B1..B5 intersect F0..F3).
//
// Core backward transitions from state (y, b_cost):
//   1. Fast Granlund-Montgomery exact-divisibility peel over ALL (m, r) in P x P
//      (y = q*m, y = q*m + r, y = q*m - r with ceiling check q*m <= limit) + O(|P|) mod peel
//      for r in F1 (r0, m-r0, r0+m, 2m-r0).
//   2. Modular Horner peel over m in F1 (D1(P)) with r in {0} U P (and r in F1 at depth 0).
//   3. Additive/subtractive 1-op shift (y +/- p, p - y) and ceiling-safe exact Division Dual
//      (y = x / m, y = (x +/- r) / m when y*m <= limit).
//   4. Immediate F0, F1, F2, and Blocked-Bloom+Exact-Witness F3 meet check at EVERY generated state.
//   5. Stratified beam (B = 128..512) recursing 1..4 stages (60b -> 44b -> 28b -> F0..F3).

#include "arith.hpp"
#include "forward_oracle.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <functional>
#include <vector>

namespace horner_mitm {

enum class BackKind : uint8_t {
    Root = 0,
    MulOnly = 1,  // parent_x = x * m
    MulAdd = 2,   // parent_x = x * m + r
    MulSub = 3,   // parent_x = x * m - r  (x*m <= limit)
    AddM = 4,     // parent_x = x + m
    SubXM = 5,    // parent_x = x - m
    SubMX = 6,    // parent_x = m - x
    DivOnly = 7,  // parent_x = x / m
    DivAdd = 8,   // parent_x = (x + r) / m
    DivSub = 9,   // parent_x = (x - r) / m
    DivMX = 10    // parent_x = m / x
};

struct BackNode {
    int parent = -1;
    uint64_t x = 0;
    uint64_t parent_x = 0;
    uint64_t m = 0;
    uint64_t r = 0;
    BackKind kind = BackKind::Root;
    uint8_t b_cost = 0;
    uint8_t depth = 0;
    uint8_t is_div_dual = 0;
};

struct HornerSearchOptions {
    int max_ops = 9;                // inclusive upper bound on total chain ops
    int max_b_cost = 6;             // max backward cost (B1..B6)
    int max_depth = 4;              // max backward Horner stages (1..4)
    int beam_width = 384;           // stratified beam width per depth
    bool allow_f1_mults = true;     // modular peel over m in F1
    bool allow_f1_m_f1_r = true;    // at depth 0, also test m in F1 & r in F1 (+4 ops)
    bool allow_div_dual = true;     // ceiling-safe exact division dual
    bool stop_at_first_hit = false; // if true, stop as soon as any valid chain <= max_ops is found
    int max_alt_chains = 1;         // keep up to K distinct best/near-best chains
};

struct HornerChain {
    int ops = 0;
    int b_cost = 0;
    int f_cost = 0;
    int depth = 0;
    std::vector<RecipeStep> steps;
};

struct HornerSearchResult {
    bool found = false;
    HornerChain best;
    std::vector<HornerChain> alts;
    uint64_t bloom_probes = 0;
    uint64_t bloom_hits = 0;
    uint64_t f3_verified = 0;
    uint64_t states_generated = 0;
    uint64_t states_expanded = 0;
};

namespace detail {

// Deduplicate, verify arithmetic & ceiling, and backward-prune a small forward chain from target.
inline bool finalize_chain_from_pool(
    const ForwardOracle& oracle,
    uint64_t target,
    const std::vector<RecipeStep>& raw,
    std::vector<RecipeStep>& out_clean) {
    out_clean.clear();
    if (oracle.in_f0(target)) return true;

    std::vector<RecipeStep> dedup;
    dedup.reserve(raw.size());

    auto is_avail = [&](uint64_t v) -> bool {
        if (oracle.in_f0(v)) return true;
        for (const auto& s : dedup) {
            if (s.val == v) return true;
        }
        return false;
    };

    for (const auto& st : raw) {
        if (st.val == 0 || st.val > oracle.limit) return false;
        if (is_avail(st.val)) continue;
        if (!is_avail(st.a) || !is_avail(st.b)) return false;
        uint64_t chk = 0;
        if (!eval_op(st.op, st.a, st.b, oracle.limit, chk) || chk != st.val) return false;
        dedup.push_back(st);
    }

    int target_idx = -1;
    for (int i = 0; i < static_cast<int>(dedup.size()); ++i) {
        if (dedup[static_cast<std::size_t>(i)].val == target) {
            target_idx = i;
            break;
        }
    }
    if (target_idx < 0) return false;

    // Backward liveness inside this tiny chain
    std::vector<uint8_t> need(dedup.size(), 0);
    need[static_cast<std::size_t>(target_idx)] = 1;
    for (int i = target_idx; i >= 0; --i) {
        if (!need[static_cast<std::size_t>(i)]) continue;
        const auto& st = dedup[static_cast<std::size_t>(i)];
        for (int k = i - 1; k >= 0; --k) {
            if (dedup[static_cast<std::size_t>(k)].val == st.a ||
                dedup[static_cast<std::size_t>(k)].val == st.b) {
                need[static_cast<std::size_t>(k)] = 1;
            }
        }
    }

    out_clean.reserve(static_cast<std::size_t>(target_idx + 1));
    for (int i = 0; i <= target_idx; ++i) {
        if (need[static_cast<std::size_t>(i)]) {
            out_clean.push_back(dedup[static_cast<std::size_t>(i)]);
        }
    }
    return true;
}

// Reconstruct exact forward RecipeStep sequence from backward arena node `sid` + `fwd_steps`.
inline bool reconstruct_from_back_node(
    const ForwardOracle& oracle,
    const std::vector<BackNode>& arena,
    int sid,
    uint64_t target,
    const std::vector<RecipeStep>& fwd_steps,
    std::vector<RecipeStep>& out_steps) {
    std::vector<int> path;
    path.reserve(8);
    int cur = sid;
    while (cur > 0) {
        path.push_back(cur);
        cur = arena[static_cast<std::size_t>(cur)].parent;
    }

    std::vector<RecipeStep> raw;
    raw.reserve(fwd_steps.size() + path.size() * 4 + 2);
    for (const auto& s : fwd_steps) raw.push_back(s);

    auto ensure_operand = [&](uint64_t v) -> bool {
        if (v == 0) return true;
        if (oracle.in_f0(v)) return true;
        for (const auto& s : raw) {
            if (s.val == v) return true;
        }
        return oracle.emit_f012(v, raw);
    };

    // path[0] is deepest leaf (x -> parent_x), path.back() produces target: already in forward order!
    for (std::size_t idx = 0; idx < path.size(); ++idx) {
        const BackNode& e = arena[static_cast<std::size_t>(path[idx])];
        if (!ensure_operand(e.m)) return false;
        if (!ensure_operand(e.r)) return false;

        uint64_t x = e.x;
        uint64_t px = e.parent_x;
        uint64_t m = e.m;
        uint64_t r = e.r;

        switch (e.kind) {
            case BackKind::MulOnly: {
                raw.push_back(RecipeStep{px, x, m, Op::Mul});
                break;
            }
            case BackKind::MulAdd: {
                uint64_t t = 0;
                if (!mul_fits(x, m, oracle.limit, t)) return false;
                raw.push_back(RecipeStep{t, x, m, Op::Mul});
                raw.push_back(RecipeStep{px, t, r, Op::Add});
                break;
            }
            case BackKind::MulSub: {
                uint64_t t = 0;
                if (!mul_fits(x, m, oracle.limit, t)) return false;
                raw.push_back(RecipeStep{t, x, m, Op::Mul});
                raw.push_back(RecipeStep{px, t, r, Op::Sub});
                break;
            }
            case BackKind::AddM: {
                raw.push_back(RecipeStep{px, x, m, Op::Add});
                break;
            }
            case BackKind::SubXM: {
                raw.push_back(RecipeStep{px, x, m, Op::Sub});
                break;
            }
            case BackKind::SubMX: {
                raw.push_back(RecipeStep{px, m, x, Op::Sub});
                break;
            }
            case BackKind::DivOnly: {
                raw.push_back(RecipeStep{px, x, m, Op::Div});
                break;
            }
            case BackKind::DivAdd: {
                uint64_t t = 0;
                if (!add_fits(x, r, oracle.limit, t)) return false;
                raw.push_back(RecipeStep{t, x, r, Op::Add});
                raw.push_back(RecipeStep{px, t, m, Op::Div});
                break;
            }
            case BackKind::DivSub: {
                if (x <= r) return false;
                uint64_t t = x - r;
                raw.push_back(RecipeStep{t, x, r, Op::Sub});
                raw.push_back(RecipeStep{px, t, m, Op::Div});
                break;
            }
            case BackKind::DivMX: {
                raw.push_back(RecipeStep{px, m, x, Op::Div});
                break;
            }
            case BackKind::Root:
                break;
        }
    }

    return finalize_chain_from_pool(oracle, target, raw, out_steps);
}

inline uint64_t chain_signature(const std::vector<RecipeStep>& steps) noexcept {
    uint64_t h = 0x9e3779b97f4a7c15ULL;
    for (const auto& s : steps) {
        h ^= splitmix64(s.val + 0x517cc1b727220a95ULL);
        h = (h << 13) | (h >> 51);
    }
    return h;
}

}  // namespace detail

// Multi-Stage Backward Horner MITM (B1..B5 intersect F0..F3) for a single target `T`.
inline HornerSearchResult backward_horner_search(
    const ForwardOracle& oracle,
    uint64_t target,
    const HornerSearchOptions& opts = HornerSearchOptions{}) {
    HornerSearchResult res;
    if (target == 0 || target > oracle.limit || opts.max_ops < 0) return res;

    int cur_max_ops = opts.max_ops;
    std::vector<uint64_t> alt_sigs;

    auto record_chain = [&](int b_cost, int f_cost, int depth, std::vector<RecipeStep>&& steps) {
        int ops = static_cast<int>(steps.size());
        if (ops > cur_max_ops) return;
        if (!res.found || ops < res.best.ops) {
            res.found = true;
            res.best = HornerChain{ops, b_cost, f_cost, depth, steps};
            if (opts.max_alt_chains <= 1) {
                cur_max_ops = ops - 1;
            } else {
                cur_max_ops = std::min(cur_max_ops, ops);
            }
        }
        if (opts.max_alt_chains > 1) {
            uint64_t sig = detail::chain_signature(steps);
            bool dup = false;
            for (uint64_t s : alt_sigs) {
                if (s == sig) {
                    dup = true;
                    break;
                }
            }
            if (!dup) {
                alt_sigs.push_back(sig);
                res.alts.push_back(HornerChain{ops, b_cost, f_cost, depth, std::move(steps)});
                if (static_cast<int>(res.alts.size()) > opts.max_alt_chains) {
                    std::sort(res.alts.begin(), res.alts.end(),
                              [](const HornerChain& a, const HornerChain& b) { return a.ops < b.ops; });
                    res.alts.resize(static_cast<std::size_t>(opts.max_alt_chains));
                }
            }
        }
    };

    // ------------------------------------------------------------------------
    // Stage 0: Direct Forward Meet B0 intersect F0..F3
    // ------------------------------------------------------------------------
    {
        std::vector<RecipeStep> fwd;
        int f_max = std::min(3, cur_max_ops);
        if (f_max >= 3 && oracle.has_f3() && !oracle.in_f0(target) && !oracle.in_f1(target) &&
            !oracle.in_f2(target)) {
            ++res.bloom_probes;
            if (oracle.f3_might_contain(target)) ++res.bloom_hits;
        }
        int fc = oracle.resolve_forward(target, f_max, fwd);
        if (fc >= 0) {
            if (fc == 3) ++res.f3_verified;
            std::vector<RecipeStep> clean;
            if (detail::finalize_chain_from_pool(oracle, target, fwd, clean)) {
                record_chain(0, fc, 0, std::move(clean));
                if (cur_max_ops < 1 || (opts.stop_at_first_hit && res.found)) {
                    return res;
                }
            }
        }
    }

    if (cur_max_ops < 1 || opts.max_depth < 1 || opts.max_b_cost < 1) return res;

    // ------------------------------------------------------------------------
    // Multi-Stage Backward Beam Arena & Visited Table
    // ------------------------------------------------------------------------
    std::vector<BackNode> arena;
    arena.reserve(static_cast<std::size_t>(opts.beam_width) * 16 + 1024);
    arena.push_back(BackNode{-1, target, target, 0, 0, BackKind::Root, 0, 0, 0});

    FlatU64Map<uint8_t> best_seen_cost;
    best_seen_cost.reserve(static_cast<std::size_t>(opts.beam_width) * 12 + 1024);
    best_seen_cost.emplace_if_absent(target, uint8_t{0});

    std::vector<int> frontier;
    frontier.push_back(0);

    std::vector<int> next_candidates;
    next_candidates.reserve(static_cast<std::size_t>(opts.beam_width) * 8 + 1024);

    std::vector<RecipeStep> fwd_buf;
    fwd_buf.reserve(8);
    std::vector<RecipeStep> clean_buf;
    clean_buf.reserve(16);

    const std::size_t np = oracle.pool.size();
    const uint64_t limit = oracle.limit;
    const int eff_max_b = std::min(opts.max_b_cost, cur_max_ops);

    auto try_emit_state = [&](int parent_id, uint64_t x, uint64_t parent_x,
                              uint64_t m, uint64_t r, BackKind kind,
                              int new_b_cost, int new_depth, uint8_t is_div_dual,
                              bool push_to_beam) -> bool {
        if (x == 0 || x > limit) return false;
        if (new_b_cost > cur_max_ops || new_b_cost > eff_max_b) return false;

        ++res.states_generated;

        // Immediate forward meet check F0, F1, F2, F3
        const int rem_f = cur_max_ops - new_b_cost;
        int hit_f = -1;
        fwd_buf.clear();

        if (oracle.in_f0(x)) {
            hit_f = 0;
        } else if (rem_f >= 1 && oracle.in_f1(x)) {
            oracle.emit_f012(x, fwd_buf);
            hit_f = 1;
        } else if (rem_f >= 2 && oracle.in_f2(x)) {
            oracle.emit_f012(x, fwd_buf);
            hit_f = 2;
        } else if (rem_f >= 3 && oracle.has_f3()) {
            ++res.bloom_probes;
            if (oracle.f3_might_contain(x)) {
                ++res.bloom_hits;
                if (oracle.resolve_d3(x, fwd_buf)) {
                    ++res.f3_verified;
                    hit_f = 3;
                } else {
                    fwd_buf.clear();
                }
            }
        }

        if (hit_f >= 0) {
            int sid = static_cast<int>(arena.size());
            arena.push_back(BackNode{
                parent_id, x, parent_x, m, r, kind,
                static_cast<uint8_t>(new_b_cost), static_cast<uint8_t>(new_depth), is_div_dual
            });
            if (detail::reconstruct_from_back_node(oracle, arena, sid, target, fwd_buf, clean_buf)) {
                record_chain(new_b_cost, hit_f, new_depth, std::move(clean_buf));
                if (opts.stop_at_first_hit && res.found) return true;
                if (cur_max_ops < 1) return true;
            }
            // No need to expand a state already in F0; F1/F2/F3 already gave exact total cost
            return false;
        }

        // Only keep for further backward expansion if strictly < cur_max_ops and < max_depth
        if (!push_to_beam || new_b_cost >= cur_max_ops || new_depth >= opts.max_depth) {
            return false;
        }

        if (uint8_t* prev = best_seen_cost.find(x)) {
            if (*prev <= static_cast<uint8_t>(new_b_cost)) return false;
            *prev = static_cast<uint8_t>(new_b_cost);
        } else {
            best_seen_cost.emplace_if_absent(x, static_cast<uint8_t>(new_b_cost));
        }

        int sid = static_cast<int>(arena.size());
        arena.push_back(BackNode{
            parent_id, x, parent_x, m, r, kind,
            static_cast<uint8_t>(new_b_cost), static_cast<uint8_t>(new_depth), is_div_dual
        });
        next_candidates.push_back(sid);
        return false;
    };

    for (int depth = 0; depth < opts.max_depth && !frontier.empty(); ++depth) {
        next_candidates.clear();
        const int next_depth = depth + 1;

        for (int sid : frontier) {
            // Read by value since arena may reallocate
            const BackNode cur = arena[static_cast<std::size_t>(sid)];
            if (cur.b_cost >= cur_max_ops) continue;
            ++res.states_expanded;

            const uint64_t y = cur.x;
            const int bc = cur.b_cost;

            // ----------------------------------------------------------------
            // Family 1A: Exact divisibility y = q * m (+1 op) and
            //            y = q * m +/- r (+2 ops) for ALL (m, r) in P x P
            //            using 3-cycle Granlund-Montgomery FastExactDiv!
            // ----------------------------------------------------------------
            if (bc + 1 <= cur_max_ops) {
                for (std::size_t mi = 0; mi < np; ++mi) {
                    const uint64_t m = oracle.pool[mi];
                    if (m < 2 || m > y) continue;
                    uint64_t q = 0;
                    if (oracle.pool_div[mi].divides(y, q) && q >= 1) {
                        if (try_emit_state(sid, q, y, m, 0, BackKind::MulOnly,
                                           bc + 1, next_depth, 0, true)) {
                            return res;
                        }
                    }
                }
            }

            if (bc + 2 <= cur_max_ops) {
                for (std::size_t ri = 0; ri < np; ++ri) {
                    const uint64_t r = oracle.pool[ri];
                    // Case +r: y = q*m + r => m | (y - r)
                    if (y > r) {
                        const uint64_t ym = y - r;
                        for (std::size_t mi = 0; mi < np; ++mi) {
                            const uint64_t m = oracle.pool[mi];
                            if (m < 2 || m > ym) continue;
                            uint64_t q = 0;
                            if (oracle.pool_div[mi].divides(ym, q) && q >= 1) {
                                if (try_emit_state(sid, q, y, m, r, BackKind::MulAdd,
                                                   bc + 2, next_depth, 0, true)) {
                                    return res;
                                }
                            }
                        }
                    }
                    // Case -r: y = q*m - r => m | (y + r), ceiling check y + r <= limit!
                    uint64_t yp = 0;
                    if (add_fits(y, r, limit, yp)) {
                        for (std::size_t mi = 0; mi < np; ++mi) {
                            const uint64_t m = oracle.pool[mi];
                            if (m < 2 || m > yp) continue;
                            uint64_t q = 0;
                            if (oracle.pool_div[mi].divides(yp, q) && q >= 1) {
                                if (try_emit_state(sid, q, y, m, r, BackKind::MulSub,
                                                   bc + 2, next_depth, 0, true)) {
                                    return res;
                                }
                            }
                        }
                    }
                }
            }

            // ----------------------------------------------------------------
            // Family 1B: O(|P|) Modular Horner peel for m in P, r in F1 (+3 ops)
            //            Checks q0, q0+1, q0-1, q0+2 with strict ceiling guard!
            // ----------------------------------------------------------------
            if (bc + 3 <= cur_max_ops) {
                for (std::size_t mi = 0; mi < np; ++mi) {
                    const uint64_t m = oracle.pool[mi];
                    if (m < 2 || m >= y) continue;
                    const uint64_t q0 = y / m;
                    const uint64_t r0 = y % m;
                    if (r0 == 0) continue;

                    // q0, +r0
                    if (q0 >= 1 && oracle.in_f1(r0)) {
                        if (try_emit_state(sid, q0, y, m, r0, BackKind::MulAdd,
                                           bc + 3, next_depth, 0, true)) {
                            return res;
                        }
                    }
                    // q0 + 1, -(m - r0)
                    const uint64_t r1 = m - r0;
                    if (static_cast<u128>(q0 + 1) * static_cast<u128>(m) <= static_cast<u128>(limit) &&
                        oracle.in_f1(r1)) {
                        if (try_emit_state(sid, q0 + 1, y, m, r1, BackKind::MulSub,
                                           bc + 3, next_depth, 0, true)) {
                            return res;
                        }
                    }
                    // q0 - 1, +(r0 + m)
                    if (q0 >= 2) {
                        u128 rm = static_cast<u128>(r0) + static_cast<u128>(m);
                        if (rm <= static_cast<u128>(limit) && oracle.in_f1(static_cast<uint64_t>(rm))) {
                            if (try_emit_state(sid, q0 - 1, y, m, static_cast<uint64_t>(rm),
                                               BackKind::MulAdd, bc + 3, next_depth, 0, true)) {
                                return res;
                            }
                        }
                    }
                    // q0 + 2, -(2m - r0)
                    if (static_cast<u128>(q0 + 2) * static_cast<u128>(m) <= static_cast<u128>(limit)) {
                        u128 r2 = static_cast<u128>(m) * 2 - static_cast<u128>(r0);
                        if (r2 <= static_cast<u128>(limit) && oracle.in_f1(static_cast<uint64_t>(r2))) {
                            if (try_emit_state(sid, q0 + 2, y, m, static_cast<uint64_t>(r2),
                                               BackKind::MulSub, bc + 3, next_depth, 0, true)) {
                                return res;
                            }
                        }
                    }
                }
            }

            // ----------------------------------------------------------------
            // Family 2: Modular Horner peel over m in F1 (D1(P))
            // ----------------------------------------------------------------
            if (opts.allow_f1_mults && bc + 2 <= cur_max_ops) {
                const bool do_r_f0 = (bc + 3 <= cur_max_ops);
                const bool do_r_f1 = (opts.allow_f1_m_f1_r && bc == 0 && bc + 4 <= cur_max_ops);
                for (uint64_t m : oracle.f1_mults) {
                    if (m >= y) break;
                    const uint64_t q0 = y / m;
                    const uint64_t r0 = y % m;
                    if (r0 == 0) {
                        if (try_emit_state(sid, q0, y, m, 0, BackKind::MulOnly,
                                           bc + 2, next_depth, 0, true)) {
                            return res;
                        }
                        continue;
                    }
                    if (!do_r_f0) continue;

                    // q0, +r0
                    if (oracle.in_f0(r0)) {
                        if (try_emit_state(sid, q0, y, m, r0, BackKind::MulAdd,
                                           bc + 3, next_depth, 0, true)) {
                            return res;
                        }
                    } else if (do_r_f1 && oracle.in_f1(r0)) {
                        int d_cost = (r0 == m) ? 3 : 4;
                        if (try_emit_state(sid, q0, y, m, r0, BackKind::MulAdd,
                                           bc + d_cost, next_depth, 0, true)) {
                            return res;
                        }
                    }

                    // q0 + 1, -(m - r0) with strict ceiling check!
                    if (static_cast<u128>(q0 + 1) * static_cast<u128>(m) <= static_cast<u128>(limit)) {
                        const uint64_t r1 = m - r0;
                        if (oracle.in_f0(r1)) {
                            if (try_emit_state(sid, q0 + 1, y, m, r1, BackKind::MulSub,
                                               bc + 3, next_depth, 0, true)) {
                                return res;
                            }
                        } else if (do_r_f1 && oracle.in_f1(r1)) {
                            int d_cost = (r1 == m) ? 3 : 4;
                            if (try_emit_state(sid, q0 + 1, y, m, r1, BackKind::MulSub,
                                               bc + d_cost, next_depth, 0, true)) {
                                return res;
                            }
                        }
                    }

                    // q0 - 1, +(r0 + m) in F0
                    if (q0 >= 2) {
                        u128 rm = static_cast<u128>(r0) + static_cast<u128>(m);
                        if (rm <= static_cast<u128>(limit) && oracle.in_f0(static_cast<uint64_t>(rm))) {
                            if (try_emit_state(sid, q0 - 1, y, m, static_cast<uint64_t>(rm),
                                               BackKind::MulAdd, bc + 3, next_depth, 0, true)) {
                                return res;
                            }
                        }
                    }

                    // q0 + 2, -(2m - r0) in F0 with strict ceiling check!
                    if (static_cast<u128>(q0 + 2) * static_cast<u128>(m) <= static_cast<u128>(limit)) {
                        u128 r2 = static_cast<u128>(m) * 2 - static_cast<u128>(r0);
                        if (r2 <= static_cast<u128>(limit) && oracle.in_f0(static_cast<uint64_t>(r2))) {
                            if (try_emit_state(sid, q0 + 2, y, m, static_cast<uint64_t>(r2),
                                               BackKind::MulSub, bc + 3, next_depth, 0, true)) {
                                return res;
                            }
                        }
                    }
                }
            }

            // ----------------------------------------------------------------
            // Family 3A: 1-op Additive / Subtractive shift over p in P (+1 op)
            //            Unlocks double-residue stages like (14b*15b - 14b + 9b)!
            // ----------------------------------------------------------------
            if (bc + 1 <= cur_max_ops) {
                for (std::size_t pi = 0; pi < np; ++pi) {
                    const uint64_t p = oracle.pool[pi];
                    // y = x + p => x = y - p
                    if (y > p) {
                        if (try_emit_state(sid, y - p, y, p, 0, BackKind::AddM,
                                           bc + 1, next_depth, 0, true)) {
                            return res;
                        }
                    }
                    // y = x - p => x = y + p
                    uint64_t yp = 0;
                    if (add_fits(y, p, limit, yp)) {
                        if (try_emit_state(sid, yp, y, p, 0, BackKind::SubXM,
                                           bc + 1, next_depth, 0, true)) {
                            return res;
                        }
                    }
                    // y = p - x => x = p - y
                    if (p > y) {
                        if (try_emit_state(sid, p - y, y, p, 0, BackKind::SubMX,
                                           bc + 1, next_depth, 0, true)) {
                            return res;
                        }
                    }
                    // y = p / x => x = p / y
                    if (p > y && (p % y) == 0) {
                        if (try_emit_state(sid, p / y, y, p, 0, BackKind::DivMX,
                                           bc + 1, next_depth, 0, true)) {
                            return res;
                        }
                    }
                }
            }

            // ----------------------------------------------------------------
            // Family 3B: Ceiling-safe Exact Division Dual (y = x / m, (x +/- r) / m)
            //            Unlocks <= 0.5 ceiling puzzles!
            // ----------------------------------------------------------------
            if (opts.allow_div_dual && bc + 1 <= cur_max_ops) {
                const bool do_div_r = (bc + 2 <= cur_max_ops && depth <= 1);
                for (std::size_t mi = 0; mi < np; ++mi) {
                    const uint64_t m = oracle.pool[mi];
                    if (m < 2) continue;
                    uint64_t ym = 0;
                    if (!mul_fits(y, m, limit, ym)) break;  // pool is sorted!

                    // y = x / m (+1 op) -> push into div_dual beam slot too
                    if (try_emit_state(sid, ym, y, m, 0, BackKind::DivOnly,
                                       bc + 1, next_depth, 1, true)) {
                        return res;
                    }

                    // y = (x + r) / m and (x - r) / m (+2 ops): immediate F0..F3 meet check!
                    if (do_div_r) {
                        for (std::size_t ri = 0; ri < np; ++ri) {
                            const uint64_t r = oracle.pool[ri];
                            if (ym > r) {
                                if (try_emit_state(sid, ym - r, y, m, r, BackKind::DivAdd,
                                                   bc + 2, next_depth, 1, false)) {
                                    return res;
                                }
                            }
                            uint64_t ymr = 0;
                            if (add_fits(ym, r, limit, ymr)) {
                                if (try_emit_state(sid, ymr, y, m, r, BackKind::DivSub,
                                                   bc + 2, next_depth, 1, false)) {
                                    return res;
                                }
                            }
                        }
                    }
                }
            }
        }

        if (next_candidates.empty() || next_depth >= opts.max_depth) break;

        // --------------------------------------------------------------------
        // Stratified Beam Selection for next_depth:
        //   Bucket by b_cost so +1 shifts, +2 P-peels, +3 F1-peels, and +1 div-duals
        //   each get dedicated slots, ranked by (est_total_cost, bit_len(x), smoothness)!
        // --------------------------------------------------------------------
        std::array<std::vector<int>, 8> buckets;
        std::vector<int> div_bucket;

        for (int cid : next_candidates) {
            const BackNode& n = arena[static_cast<std::size_t>(cid)];
            if (n.b_cost >= cur_max_ops) continue;
            if (n.is_div_dual) {
                div_bucket.push_back(cid);
            } else {
                int b = std::min<int>(7, static_cast<int>(n.b_cost));
                buckets[static_cast<std::size_t>(b)].push_back(cid);
            }
        }

        auto rank_key = [&](int cid) -> double {
            const BackNode& n = arena[static_cast<std::size_t>(cid)];
            int bl = bit_len(n.x);
            int tz = std::countr_zero(n.x);
            // Smoothness bonus for shifts (e.g. high trailing zeros or divisible by 3 or 5)
            double smooth = 0.08 * static_cast<double>(std::min(tz, 12));
            if ((n.x % 3ULL) == 0) smooth += 0.12;
            if ((n.x % 5ULL) == 0) smooth += 0.10;
            return static_cast<double>(n.b_cost) + static_cast<double>(bl) / 8.5 - smooth;
        };

        auto cmp_cand = [&](int a, int b) {
            double ka = rank_key(a);
            double kb = rank_key(b);
            if (ka != kb) return ka < kb;
            return arena[static_cast<std::size_t>(a)].x < arena[static_cast<std::size_t>(b)].x;
        };

        frontier.clear();
        const int B = opts.beam_width;
        const int div_quota = std::min<int>(static_cast<int>(div_bucket.size()), std::max(8, B / 10));
        if (div_quota > 0) {
            if (static_cast<int>(div_bucket.size()) > div_quota) {
                std::nth_element(div_bucket.begin(), div_bucket.begin() + div_quota, div_bucket.end(), cmp_cand);
                div_bucket.resize(static_cast<std::size_t>(div_quota));
            }
            for (int id : div_bucket) frontier.push_back(id);
        }

        int active_buckets = 0;
        for (int b = 1; b <= 7; ++b) {
            if (!buckets[static_cast<std::size_t>(b)].empty()) ++active_buckets;
        }
        if (active_buckets == 0) continue;

        int rem_budget = std::max(1, B - static_cast<int>(frontier.size()));
        int per_bucket = std::max(16, rem_budget / active_buckets);

        // First pass: guarantee each active b_cost bucket its fair share
        std::vector<int> overflow;
        for (int b = 1; b <= 7; ++b) {
            auto& vec = buckets[static_cast<std::size_t>(b)];
            if (vec.empty()) continue;
            std::sort(vec.begin(), vec.end(), cmp_cand);
            int take = std::min<int>(static_cast<int>(vec.size()), per_bucket);
            for (int i = 0; i < take; ++i) frontier.push_back(vec[static_cast<std::size_t>(i)]);
            for (int i = take; i < static_cast<int>(vec.size()) && i < take + 64; ++i) {
                overflow.push_back(vec[static_cast<std::size_t>(i)]);
            }
        }
        // Fill any remaining beam slots globally by rank_key
        if (static_cast<int>(frontier.size()) < B && !overflow.empty()) {
            int need = B - static_cast<int>(frontier.size());
            if (static_cast<int>(overflow.size()) > need) {
                std::nth_element(overflow.begin(), overflow.begin() + need, overflow.end(), cmp_cand);
                overflow.resize(static_cast<std::size_t>(need));
            }
            for (int id : overflow) frontier.push_back(id);
        }
        if (static_cast<int>(frontier.size()) > B) {
            std::sort(frontier.begin(), frontier.end(), cmp_cand);
            frontier.resize(static_cast<std::size_t>(B));
        }
    }

    return res;
}

// ============================================================================
// Backward-Backward Frontier Collector for 2-Target Joint Shared-Hub Search
// ============================================================================

struct BackFrontier {
    uint64_t target = 0;
    std::vector<BackNode> arena;
    FlatU64Map<int> val_to_sid;  // value x -> best (lowest b_cost) node id in arena
};

inline BackFrontier collect_backward_frontier(
    const ForwardOracle& oracle,
    uint64_t target,
    int max_b_cost = 4,
    int beam_width = 160) {
    BackFrontier bf;
    bf.target = target;
    bf.arena.reserve(static_cast<std::size_t>(beam_width) * 8 + 256);
    bf.arena.push_back(BackNode{-1, target, target, 0, 0, BackKind::Root, 0, 0, 0});
    bf.val_to_sid.reserve(static_cast<std::size_t>(beam_width) * 8 + 256);
    bf.val_to_sid.emplace_if_absent(target, 0);

    std::vector<int> frontier{0};
    std::vector<int> next_cands;
    const std::size_t np = oracle.pool.size();
    const uint64_t limit = oracle.limit;

    auto add_node = [&](int pid, uint64_t x, uint64_t px, uint64_t m, uint64_t r,
                        BackKind kind, int bc, int depth) {
        if (x == 0 || x > limit || bc > max_b_cost) return;
        if (int* ex = bf.val_to_sid.find(x)) {
            if (bf.arena[static_cast<std::size_t>(*ex)].b_cost <= static_cast<uint8_t>(bc)) return;
            int sid = static_cast<int>(bf.arena.size());
            bf.arena.push_back(BackNode{pid, x, px, m, r, kind, static_cast<uint8_t>(bc), static_cast<uint8_t>(depth), 0});
            *ex = sid;
            next_cands.push_back(sid);
        } else {
            int sid = static_cast<int>(bf.arena.size());
            bf.arena.push_back(BackNode{pid, x, px, m, r, kind, static_cast<uint8_t>(bc), static_cast<uint8_t>(depth), 0});
            bf.val_to_sid.emplace_if_absent(x, sid);
            next_cands.push_back(sid);
        }
    };

    for (int depth = 0; depth < 2 && !frontier.empty(); ++depth) {
        next_cands.clear();
        for (int sid : frontier) {
            const BackNode cur = bf.arena[static_cast<std::size_t>(sid)];
            const uint64_t y = cur.x;
            const int bc = cur.b_cost;
            if (bc >= max_b_cost) continue;

            // Exact m | y (+1)
            for (std::size_t mi = 0; mi < np; ++mi) {
                const uint64_t m = oracle.pool[mi];
                if (m < 2 || m > y) continue;
                uint64_t q = 0;
                if (oracle.pool_div[mi].divides(y, q) && q >= 1) {
                    add_node(sid, q, y, m, 0, BackKind::MulOnly, bc + 1, depth + 1);
                }
            }
            // y +/- p (+1)
            for (std::size_t pi = 0; pi < np; ++pi) {
                const uint64_t p = oracle.pool[pi];
                if (y > p) add_node(sid, y - p, y, p, 0, BackKind::AddM, bc + 1, depth + 1);
                uint64_t yp = 0;
                if (add_fits(y, p, limit, yp)) add_node(sid, yp, y, p, 0, BackKind::SubXM, bc + 1, depth + 1);
            }
            // (y +/- r) / m (+2)
            if (bc + 2 <= max_b_cost) {
                for (std::size_t ri = 0; ri < np; ++ri) {
                    const uint64_t r = oracle.pool[ri];
                    if (y > r) {
                        uint64_t ym = y - r;
                        for (std::size_t mi = 0; mi < np; ++mi) {
                            const uint64_t m = oracle.pool[mi];
                            if (m < 2 || m > ym) continue;
                            uint64_t q = 0;
                            if (oracle.pool_div[mi].divides(ym, q) && q >= 1) {
                                add_node(sid, q, y, m, r, BackKind::MulAdd, bc + 2, depth + 1);
                            }
                        }
                    }
                    uint64_t yp = 0;
                    if (add_fits(y, r, limit, yp)) {
                        for (std::size_t mi = 0; mi < np; ++mi) {
                            const uint64_t m = oracle.pool[mi];
                            if (m < 2 || m > yp) continue;
                            uint64_t q = 0;
                            if (oracle.pool_div[mi].divides(yp, q) && q >= 1) {
                                add_node(sid, q, y, m, r, BackKind::MulSub, bc + 2, depth + 1);
                            }
                        }
                    }
                }
            }
            // m in F1, r in {0} U P
            if (bc + 2 <= max_b_cost && depth == 0) {
                for (uint64_t m : oracle.f1_mults) {
                    if (m >= y) break;
                    uint64_t q0 = y / m;
                    uint64_t r0 = y % m;
                    if (r0 == 0) {
                        add_node(sid, q0, y, m, 0, BackKind::MulOnly, bc + 2, depth + 1);
                    } else if (bc + 3 <= max_b_cost) {
                        if (oracle.in_f0(r0)) {
                            add_node(sid, q0, y, m, r0, BackKind::MulAdd, bc + 3, depth + 1);
                        }
                        if (static_cast<u128>(q0 + 1) * static_cast<u128>(m) <= static_cast<u128>(limit) &&
                            oracle.in_f0(m - r0)) {
                            add_node(sid, q0 + 1, y, m, m - r0, BackKind::MulSub, bc + 3, depth + 1);
                        }
                    }
                }
            }
        }
        if (static_cast<int>(next_cands.size()) > beam_width) {
            std::nth_element(next_cands.begin(), next_cands.begin() + beam_width, next_cands.end(),
                             [&](int a, int b) {
                                 const auto& na = bf.arena[static_cast<std::size_t>(a)];
                                 const auto& nb = bf.arena[static_cast<std::size_t>(b)];
                                 double ka = static_cast<double>(na.b_cost) + static_cast<double>(bit_len(na.x)) / 8.5;
                                 double kb = static_cast<double>(nb.b_cost) + static_cast<double>(bit_len(nb.x)) / 8.5;
                                 return ka < kb;
                             });
            next_cands.resize(static_cast<std::size_t>(beam_width));
        }
        frontier = std::move(next_cands);
    }
    return bf;
}

// ============================================================================
// Guaranteed Deterministic Fallback Synthesizer (always succeeds from any pool)
// ============================================================================

inline bool deterministic_horner_fallback(
    const ForwardOracle& oracle,
    uint64_t target,
    std::vector<RecipeStep>& out_steps) {
    out_steps.clear();
    if (target == 0 || target > oracle.limit || oracle.pool.empty()) return false;
    if (oracle.in_f0(target)) return true;

    std::vector<RecipeStep> raw;
    FlatU64Map<uint8_t> have;
    have.reserve(256);
    for (uint64_t p : oracle.pool) have.emplace_if_absent(p, 1);

    auto add_step = [&](Op op, uint64_t a, uint64_t b) -> uint64_t {
        uint64_t v = 0;
        if (!eval_op(op, a, b, oracle.limit, v)) return 0;
        if (!have.contains(v)) {
            have.emplace_if_absent(v, 1);
            raw.push_back(RecipeStep{v, a, b, op});
        }
        return v;
    };

    // Ensure 1 is available
    if (!have.contains(1ULL)) {
        uint64_t p0 = oracle.pool[0];
        if (add_step(Op::Div, p0, p0) != 1ULL) return false;
    }

    // Recursive helper: synthesize any x >= 1 using F0..F2 or largest radix / binary
    std::function<bool(uint64_t)> build_val = [&](uint64_t x) -> bool {
        if (have.contains(x)) return true;
        if (oracle.in_f1(x) || oracle.in_f2(x)) {
            std::vector<RecipeStep> tmp;
            if (oracle.emit_f012(x, tmp)) {
                for (const auto& s : tmp) {
                    if (!have.contains(s.val)) {
                        have.emplace_if_absent(s.val, 1);
                        raw.push_back(s);
                    }
                }
                return true;
            }
        }
        // Try largest pool value m <= x that yields small remainder or good radix
        uint64_t best_m = 0;
        for (uint64_t p : oracle.pool) {
            if (p >= 2 && p <= x && p <= (uint64_t{1} << 20)) best_m = p;
        }
        if (best_m >= 2 && x >= best_m * 2) {
            uint64_t q = x / best_m;
            uint64_t r = x % best_m;
            if (!build_val(q)) return false;
            uint64_t qm = add_step(Op::Mul, q, best_m);
            if (qm == 0) return false;
            if (r == 0) return true;
            if (!build_val(r)) return false;
            return add_step(Op::Add, qm, r) == x;
        }
        // Standard binary doubling
        if (!have.contains(2ULL)) {
            if (add_step(Op::Add, 1ULL, 1ULL) != 2ULL) return false;
        }
        uint64_t half = x >> 1;
        if (!build_val(half)) return false;
        uint64_t dbl = add_step(Op::Add, half, half);
        if (dbl == 0) return false;
        if (x & 1ULL) {
            return add_step(Op::Add, dbl, 1ULL) == x;
        }
        return true;
    };

    if (!build_val(target)) return false;
    return detail::finalize_chain_from_pool(oracle, target, raw, out_steps);
}

}  // namespace horner_mitm
