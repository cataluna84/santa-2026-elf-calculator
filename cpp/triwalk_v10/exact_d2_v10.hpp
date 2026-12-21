#pragma once

// Triwalk v8 — Next-2x Exact-D2 Extensions (17B-rev, Move 18 2-Target CF Exact-D2, 17D Shifted Exact-D2)
//
// Builds directly on ExactD2Index / LivenessTable / FastDiv64 from exact_d2_bilin.hpp:
//   1) Move 17B-rev (Reverse-Checked D1 * D2 +- (K U S1), 5-6 ops in ~0.25 ms):
//      Loops x in S1_band centered around isqrt(T), checks r in K U S1 FIRST (10 ns),
//      and only on those ~20-150 hits probes in_D2_exact(q) (~1.5 us)!
//   2) Move 18 (2-Target Joint Continued-Fraction / Shared-Hub Exact-D2 Rebuild):
//      Rips pair (T_u, T_v), generates CF convergents & semi-convergents (q_u, q_v)
//      with H = min(T_u/q_u, T_v/q_v) (+ H+1, H_mid if ceiling-safe), fast-verifies
//      q_u, q_v, r_u, r_v in K U S1 U D2_exact(V_rem), and synthesizes reduced 25-42b
//      shared hub H via K / S1 / D2_exact / 17A / 17B / 17B-rev / 17C!
//   3) Move 17D (1-Step T +- v Shifted Exact-D2 for Stubborn >=56b Cones with excl >= 8):
//      Tries top-24 lowest-liveness-span v in K_sorted (T' = T - v and T' = T + v <= limit)
//      with fast 17B-rev + fast 17A (dk in [-2..+2]) to find 6-7 op rebuilds for 9-12 op cones!
//
// 100% clean-room C++20, zero external dependencies, strict ceiling & acyclicity safety.

#include "exact_d2_bilin.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

namespace triwalk {

// Candidate / Move kind IDs (extending exact_d2_bilin.hpp):
//   1 = 17C (3-op D2 op V / direct cost 1..2)
//   2 = 17A (bilinear q*x +- r)
//   3 = 17A-div (division dual (q +- r)/x)
//   4 = 17B (D1 * D1 +- D2)
//   5 = 17B-rev (Reverse-checked D1 * D2 +- (K U S1))
//   6 = 17D (1-step T +- v shifted Exact-D2)
//   7 = Move 18 (2-target joint CF / shared-hub Exact-D2)
//   8 = 17E (Exact-Division target scaling T' = T * b via 17A/17B/17B-rev/17C)
//   9 = 17F (Full-DAG 6-op D1 * D2 +- D1 via Multi-Band Scan + FastDiv64 Shifted-Remainder)
//  10 = 17E-S1 (Triwalk v10 Move 17G: 1-op exact-div scaling b in S1)
//  11 = 17F-Wide (Triwalk v10 Move 17G: excl==4..5 leaf or internal rc>=2 hub 17F)

struct ExactD2V8Telemetry {
    uint64_t hits_17a = 0;
    uint64_t hits_17b = 0;
    uint64_t hits_17b_rev = 0;
    uint64_t hits_17c = 0;
    uint64_t hits_17d = 0;
    uint64_t hits_17e = 0;
    uint64_t hits_17f = 0;
    uint64_t hits_17e_s1 = 0;
    uint64_t hits_17f_wide = 0;
    uint64_t move18_cf_pairs = 0;
    uint64_t move18_hits = 0;
};
using ExactD2V9Telemetry = ExactD2V8Telemetry;
using ExactD2V10Telemetry = ExactD2V8Telemetry;

struct ExactD2V8SearchOptions {
    int max_new_ops = 6;        // direct Move 17A/17B/17B-rev/17C/17E/17F/17G budget (<= 6)
    int max_new_ops_17d = 7;    // shifted Move 17D budget (<= 7)
    int dk_max = 6;             // quotient shift radius in Move 17A ([-dk_max..+dk_max])
    int max_hits = 8;           // collect up to K=8 hits for liveness ranking
    int max_returned = 3;       // return top-3 lowest (cost, liveness_score) candidates
    int shift_17d_count = 24;   // top-24 lowest-liveness shifts v in K_sorted for 17D
    int div_17e_count = 24;     // top-24 lowest-liveness/small b in K_sorted for 17E (T' = T * b <= L)
    int div_17e_s1_count = 32;  // top-32 small/low-liveness b in S1 for 17E-S1 (T' = T * b <= L)
    bool enable_17a = true;
    bool enable_17a_div = true;
    bool enable_17b = true;
    bool enable_17b_rev = true;
    bool enable_17c = true;
    bool enable_17d = false;    // enabled on stubborn >=56b cones (excl >= 8)
    bool enable_17e = false;    // enabled on excl >= 4 targets with T * 2 <= L
    bool enable_17f = false;    // enabled on excl >= 6 leaf targets (or excl >= 4 / internal hubs when 17G)
    bool enable_17e_s1 = false; // Move 17G: 1-op exact-div scaling b in S1
    bool is_17f_wide = false;   // Move 17G: attribute 17F hits to kind=11 (excl 4..5 leaf or internal rc>=2 hub)
    double time_cap_ms = 25.0;  // per-node hard time cap
};
using ExactD2V9SearchOptions = ExactD2V8SearchOptions;
using ExactD2V10SearchOptions = ExactD2V8SearchOptions;

// ============================================================================
// Single-Node Exact-D2 v8 Search: 17C + Fused (17B + 17B-rev) + 17A + 17A-div + 17D
// ============================================================================

inline std::vector<ExactD2Candidate> search_exact_d2_v8_single(
    const ExactD2Index& idx,
    uint64_t T,
    const ExactD2V8SearchOptions& opts,
    const LivenessTable* liveness = nullptr,
    bool is_leaf_target = true,
    const StampedU64Map* tabu_helpers = nullptr,
    ExactD2V8Telemetry* telem = nullptr,
    FastRng* rng = nullptr) {
    std::vector<ExactD2Candidate> pool;
    if (T == 0ULL || T > idx.value_limit || opts.max_new_ops <= 0) return pool;
    if (idx.in_K(T)) return pool;

    using Clock = std::chrono::steady_clock;
    const auto t_start = Clock::now();
    const double cap_ms = std::max(0.5, opts.time_cap_ms);
    auto timed_out = [&]() noexcept -> bool {
        const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t_start).count();
        return ms >= cap_ms;
    };

    const uint64_t L = idx.value_limit;
    const int kMaxPool = std::max(1, opts.max_hits);
    int cur_max_ops = std::min(6, opts.max_new_ops);
    int best_cost_seen = std::max(cur_max_ops, std::min(7, opts.max_new_ops_17d)) + 1;
    int best_cost_count = 0;

    std::vector<uint64_t> refs_buf;
    refs_buf.reserve(16);

    auto record_cand_with_cap = [&](const uint64_t* raw_vals, int n_raw,
                                    const uint64_t* direct_refs, int n_drefs,
                                    const uint64_t* s1_vals, int n_s1,
                                    int kind, int active_cap, int tie_cap) {
        std::vector<uint64_t> added;
        added.reserve(static_cast<std::size_t>(n_raw));
        for (int i = 0; i < n_raw; ++i) {
            const uint64_t v = raw_vals[i];
            if (v == 0ULL || v > L) return;
            if (idx.in_K(v)) continue;
            bool dup = false;
            for (uint64_t e : added) {
                if (e == v) {
                    dup = true;
                    break;
                }
            }
            if (!dup) added.push_back(v);
        }
        if (added.empty() || static_cast<int>(added.size()) > active_cap) return;

        // On equal-cost ties, skip identical rewiring using only old cone helpers
        if (tabu_helpers != nullptr && static_cast<int>(added.size()) == tie_cap) {
            bool any_fresh = false;
            for (uint64_t v : added) {
                if (v != T && !tabu_helpers->contains(v)) {
                    any_fresh = true;
                    break;
                }
            }
            if (!any_fresh && added.size() > 1) return;
        }

        // Canonical sorted signature for deduplication
        std::vector<uint64_t> sig = added;
        std::sort(sig.begin(), sig.end());
        for (const auto& existing : pool) {
            if (existing.added.size() == sig.size()) {
                std::vector<uint64_t> esig = existing.added;
                std::sort(esig.begin(), esig.end());
                if (esig == sig) return;
            }
        }

        // Compute liveness-span penalty using direct V_rem refs + S1 parents
        int lscore = 0;
        if (liveness != nullptr && liveness->valid) {
            refs_buf.clear();
            for (int i = 0; i < n_drefs; ++i) {
                if (direct_refs[i] != 0ULL && idx.in_K(direct_refs[i])) {
                    refs_buf.push_back(direct_refs[i]);
                }
            }
            for (int i = 0; i < n_s1; ++i) {
                if (s1_vals[i] != 0ULL) {
                    idx.append_s1_parents(s1_vals[i], liveness, T, is_leaf_target, refs_buf);
                }
            }
            std::sort(refs_buf.begin(), refs_buf.end());
            refs_buf.erase(std::unique(refs_buf.begin(), refs_buf.end()), refs_buf.end());
            lscore = liveness->score_refs(refs_buf, T, is_leaf_target);
        }

        const int c = static_cast<int>(added.size());
        if (telem != nullptr) {
            if (kind == 1) ++telem->hits_17c;
            else if (kind == 4) ++telem->hits_17b;
            else if (kind == 5) ++telem->hits_17b_rev;
            else if (kind == 6) ++telem->hits_17d;
            else if (kind == 8) ++telem->hits_17e;
            else if (kind == 9) ++telem->hits_17f;
            else if (kind == 10) ++telem->hits_17e_s1;
            else if (kind == 11) ++telem->hits_17f_wide;
            else ++telem->hits_17a;
        }

        if (c < best_cost_seen) {
            best_cost_seen = c;
            best_cost_count = 1;
        } else if (c == best_cost_seen) {
            ++best_cost_count;
        }

        pool.push_back(ExactD2Candidate{std::move(added), lscore, kind});
        std::sort(pool.begin(), pool.end(), [](const ExactD2Candidate& a, const ExactD2Candidate& b) {
            if (a.cost() != b.cost()) return a.cost() < b.cost();
            if (a.liveness_score != b.liveness_score) return a.liveness_score < b.liveness_score;
            return a.kind < b.kind;
        });
        if (static_cast<int>(pool.size()) > kMaxPool) {
            pool.resize(static_cast<std::size_t>(kMaxPool));
        }

        if (best_cost_count >= 3 && best_cost_seen < cur_max_ops) {
            cur_max_ops = best_cost_seen;
        }
    };

    auto record_cand = [&](const uint64_t* raw_vals, int n_raw,
                           const uint64_t* direct_refs, int n_drefs,
                           const uint64_t* s1_vals, int n_s1,
                           int kind) {
        record_cand_with_cap(raw_vals, n_raw, direct_refs, n_drefs, s1_vals, n_s1,
                             kind, cur_max_ops, opts.max_new_ops);
    };

    // Quick exact cost 1 / cost 2 check on T itself
    {
        D2Hit thits[4];
        const int nh = idx.query_cost_le2(T, thits, 4, std::min(2, cur_max_ops));
        for (int i = 0; i < nh; ++i) {
            if (thits[i].cost == 1) {
                const uint64_t vals[1] = {T};
                const uint64_t s1s[1] = {T};
                record_cand(vals, 1, nullptr, 0, s1s, 1, 1);
            } else if (thits[i].cost == 2) {
                const uint64_t vals[2] = {thits[i].d1, T};
                const uint64_t drefs[1] = {thits[i].v_ref};
                const uint64_t s1s[1] = {thits[i].d1};
                record_cand(vals, 2, drefs, thits[i].v_ref ? 1 : 0, s1s, 1, 1);
            }
        }
        if (best_cost_seen <= 2) {
            if (static_cast<int>(pool.size()) > opts.max_returned) {
                pool.resize(static_cast<std::size_t>(opts.max_returned));
            }
            return pool;
        }
    }

    // ========================================================================
    // Move 17C: Exact 3-op D2(V_rem) op V_rem Direct Cone Collapse (~0.4 ms)
    // ========================================================================
    if (opts.enable_17c && cur_max_ops >= 3 && !timed_out()) {
        auto emit_17c = [&](uint64_t sub, uint64_t v_outer) {
            D2Hit hits[3];
            const int nh = idx.query_cost_le2(sub, hits, 3, std::min(2, cur_max_ops - 1));
            for (int k = 0; k < nh; ++k) {
                const auto& h = hits[k];
                if (h.cost == 0) {
                    const uint64_t vals[1] = {T};
                    const uint64_t drefs[2] = {sub, v_outer};
                    record_cand(vals, 1, drefs, v_outer ? 2 : 1, nullptr, 0, 1);
                } else if (h.cost == 1) {
                    const uint64_t vals[2] = {sub, T};
                    const uint64_t drefs[1] = {v_outer};
                    const uint64_t s1s[1] = {sub};
                    record_cand(vals, 2, drefs, v_outer ? 1 : 0, s1s, 1, 1);
                } else {
                    const uint64_t vals[3] = {h.d1, sub, T};
                    const uint64_t drefs[2] = {h.v_ref, v_outer};
                    const uint64_t s1s[1] = {h.d1};
                    record_cand(vals, 3, drefs, 2, s1s, 1, 1);
                }
            }
        };

        if ((T & 1ULL) == 0ULL) emit_17c(T >> 1, 0ULL);
        if (((ExactD2Index::kQuadRes64Mask >> static_cast<unsigned>(T & 63ULL)) & 1ULL) != 0ULL) {
            const uint64_t sq = isqrt_u64(T);
            if (sq >= 2ULL && static_cast<u128>(sq) * static_cast<u128>(sq) == T) {
                emit_17c(sq, 0ULL);
            }
        }

        const std::size_t M = idx.K_sorted.size();
        const uint64_t max_add = L - T;
        const uint64_t half_T = T >> 1;
        const uint64_t max_mul = L / T;

        for (std::size_t i = 0; i < M; ++i) {
            if ((i & 31U) == 31U && timed_out()) break;
            if (cur_max_ops < 3 && best_cost_count >= 3) break;
            const uint64_t v = idx.K_sorted[i];
            if (v < T) {
                emit_17c(T - v, v);
                if (v >= 2ULL && v <= half_T) {
                    uint64_t d = 0;
                    if (idx.K_fdiv[i].divides(T, d)) emit_17c(d, v);
                }
            } else if (v > T) {
                emit_17c(v - T, v);
            }
            if (v <= max_add) {
                emit_17c(T + v, v);
            }
            if (v >= 2ULL && v <= max_mul) {
                emit_17c(T * v, v);
            }
        }
        if (T <= (L >> 1) && !idx.K_sorted.empty() && idx.K_sorted.back() >= (T << 1)) {
            auto it = std::lower_bound(idx.K_sorted.begin(), idx.K_sorted.end(), T << 1);
            if (it != idx.K_sorted.end()) {
                const FastDiv64 fT = FastDiv64::make(T);
                for (; it != idx.K_sorted.end(); ++it) {
                    uint64_t d = 0;
                    if (fT.divides(*it, d) && d >= 2ULL) emit_17c(d, *it);
                }
            }
        }
    }

    // ========================================================================
    // Fused Move 17B (D1 * D1 +- D2) + Move 17B-rev (D1 * D2 +- (K U S1))
    // Single pass over S1_band so T / x is computed ONCE per x (~0.25-0.45 ms)!
    // ========================================================================
    if ((opts.enable_17b || opts.enable_17b_rev) && cur_max_ops >= 3 &&
        !idx.S1_band.empty() && !timed_out()) {
        int d2_probes_17b = 0;
        int d2_probes_17brev = 0;
        constexpr int kMax17BD2Probes = 256;
        constexpr int kMax17BRevD2Probes = 256;
        const uint64_t sq_T = isqrt_u64(T);

        auto test_17b_pair = [&](uint64_t x, uint64_t q, uint64_t prod, uint64_t r) {
            if (r == 0ULL) {
                const uint64_t vals[3] = {x, q, T};
                const uint64_t s1s[2] = {x, q};
                record_cand(vals, 3, nullptr, 0, s1s, 2, 4);
                return;
            }
            const int base_ops = (x == q ? 1 : 2) + (idx.in_K(prod) ? 0 : 1) + 1;
            const int rem_budget = cur_max_ops - base_ops;
            if (rem_budget < 0) return;
            if (rem_budget >= 2) {
                if (d2_probes_17b >= kMax17BD2Probes) return;
                ++d2_probes_17b;
            }
            D2Hit rhits[2];
            const int nr = idx.query_cost_le2(r, rhits, 2, std::min(2, rem_budget));
            for (int k = 0; k < nr; ++k) {
                const auto& rh = rhits[k];
                if (rh.cost == 0) {
                    const uint64_t vals[4] = {x, q, prod, T};
                    const uint64_t drefs[1] = {r};
                    const uint64_t s1s[2] = {x, q};
                    record_cand(vals, 4, drefs, 1, s1s, 2, 4);
                } else if (rh.cost == 1) {
                    const uint64_t vals[5] = {x, q, r, prod, T};
                    const uint64_t s1s[3] = {x, q, r};
                    record_cand(vals, 5, nullptr, 0, s1s, 3, 4);
                } else {
                    const uint64_t vals[6] = {x, q, rh.d1, r, prod, T};
                    const uint64_t drefs[1] = {rh.v_ref};
                    const uint64_t s1s[3] = {x, q, rh.d1};
                    record_cand(vals, 6, drefs, rh.v_ref ? 1 : 0, s1s, 3, 4);
                }
            }
        };

        auto test_17b_rev_pair = [&](uint64_t x, uint64_t q, uint64_t prod, uint64_t r) {
            if (r == 0ULL) {
                if (q < 2ULL) return;
                if (q == 2ULL) {
                    // T = x + x (2 ops)
                    const uint64_t vals[2] = {x, T};
                    const uint64_t s1s[1] = {x};
                    record_cand(vals, 2, nullptr, 0, s1s, 1, 5);
                    return;
                }
                const int cq_fast = idx.in_K(q) ? 0 : (idx.in_S1_fast(q) ? 1 : 2);
                if (cq_fast == 1 && opts.enable_17b && x <= sq_T + 1ULL) return;  // handled by 17B
                if (1 + cq_fast + 1 > cur_max_ops) return;
                D2Hit qhits[2];
                int nq = 0;
                if (cq_fast <= 1) {
                    qhits[0] = D2Hit{q, 0ULL, 0ULL, cq_fast};
                    nq = 1;
                } else {
                    if (d2_probes_17brev >= kMax17BRevD2Probes) return;
                    ++d2_probes_17brev;
                    nq = idx.query_cost_le2(q, qhits, 2, 2);
                }
                for (int k = 0; k < nq; ++k) {
                    const auto& qh = qhits[k];
                    if (qh.cost == 0) {
                        const uint64_t vals[2] = {x, T};
                        const uint64_t drefs[1] = {q};
                        const uint64_t s1s[1] = {x};
                        record_cand(vals, 2, drefs, 1, s1s, 1, 5);
                    } else if (qh.cost == 1) {
                        const uint64_t vals[3] = {x, q, T};
                        const uint64_t s1s[2] = {x, q};
                        record_cand(vals, 3, nullptr, 0, s1s, 2, 5);
                    } else {
                        const uint64_t vals[4] = {x, qh.d1, q, T};
                        const uint64_t drefs[1] = {qh.v_ref};
                        const uint64_t s1s[2] = {x, qh.d1};
                        record_cand(vals, 4, drefs, qh.v_ref ? 1 : 0, s1s, 2, 5);
                    }
                }
                return;
            }

            // STEP 1 (10 ns!): Check r in K U S1 FIRST before touching q!
            const int cr = idx.in_K(r) ? 0 : (idx.in_S1_fast(r) ? 1 : 2);
            if (cr >= 2) return;

            if (q == 1ULL) {
                // T = x + r (D1 + D1 -> 3 ops!)
                if (cr == 1 && cur_max_ops >= 3) {
                    const uint64_t vals[3] = {x, r, T};
                    const uint64_t s1s[2] = {x, r};
                    record_cand(vals, 3, nullptr, 0, s1s, 2, 5);
                }
                return;
            }
            if (q == 2ULL) {
                // prod = x + x (self-add, 0 ops for q=2!)
                const int need_prod = idx.in_K(prod) ? 0 : 1;
                if (1 + cr + need_prod + 1 > cur_max_ops) return;
                if (cr == 0) {
                    const uint64_t vals[3] = {x, prod, T};
                    const uint64_t drefs[1] = {r};
                    const uint64_t s1s[1] = {x};
                    record_cand(vals, 3, drefs, 1, s1s, 1, 5);
                } else {
                    const uint64_t vals[4] = {x, r, prod, T};
                    const uint64_t s1s[2] = {x, r};
                    record_cand(vals, 4, nullptr, 0, s1s, 2, 5);
                }
                return;
            }

            const int cq_fast = idx.in_K(q) ? 0 : (idx.in_S1_fast(q) ? 1 : 2);
            if (cq_fast == 1 && opts.enable_17b && x <= sq_T + 1ULL) return;  // already tested by 17B
            const int need_prod = idx.in_K(prod) ? 0 : 1;
            const int min_ops = 1 /*x*/ + cq_fast + cr + need_prod + 1 /*T*/;
            if (min_ops > cur_max_ops) return;

            D2Hit qhits[2];
            int nq = 0;
            if (cq_fast <= 1) {
                qhits[0] = D2Hit{q, 0ULL, 0ULL, cq_fast};
                nq = 1;
            } else {
                if (d2_probes_17brev >= kMax17BRevD2Probes) return;
                ++d2_probes_17brev;
                nq = idx.query_cost_le2(q, qhits, 2, 2);
            }
            for (int k = 0; k < nq; ++k) {
                const auto& qh = qhits[k];
                uint64_t vals[6];
                int nv = 0;
                uint64_t drefs[4];
                int nd = 0;
                uint64_t s1s[3];
                int ns1 = 0;

                vals[nv++] = x;
                s1s[ns1++] = x;
                if (qh.cost == 0) {
                    drefs[nd++] = q;
                } else if (qh.cost == 1) {
                    vals[nv++] = q;
                    s1s[ns1++] = q;
                } else {
                    vals[nv++] = qh.d1;
                    vals[nv++] = q;
                    if (qh.v_ref != 0ULL) drefs[nd++] = qh.v_ref;
                    s1s[ns1++] = qh.d1;
                }
                if (cr == 0) {
                    drefs[nd++] = r;
                } else {
                    vals[nv++] = r;
                    s1s[ns1++] = r;
                }
                if (idx.in_K(prod)) drefs[nd++] = prod;
                vals[nv++] = prod;
                vals[nv++] = T;
                record_cand(vals, nv, drefs, nd, s1s, ns1, 5);
            }
        };

        for (std::size_t i = 0; i < idx.S1_band.size(); ++i) {
            if ((i & 255U) == 255U && timed_out()) break;
            if (cur_max_ops < 3) break;
            const uint64_t x = idx.S1_band[i];
            if (x < 2ULL || x >= T) continue;

            const uint64_t q0 = T / x;
            const uint64_t prod0 = q0 * x;
            const uint64_t r0 = T - prod0;
            const bool has_q1 = (r0 > 0ULL &&
                                 q0 < std::numeric_limits<uint64_t>::max() &&
                                 static_cast<u128>(q0 + 1ULL) * static_cast<u128>(x) <= L);
            const uint64_t q1 = has_q1 ? (q0 + 1ULL) : 0ULL;
            const uint64_t prod1 = has_q1 ? (q1 * x) : 0ULL;
            const uint64_t r1 = has_q1 ? (prod1 - T) : 0ULL;

            if (opts.enable_17b && x <= sq_T + 1ULL) {
                if (q0 >= 2ULL && idx.in_S1_fast(q0)) {
                    test_17b_pair(x, q0, prod0, r0);
                }
                if (has_q1 && idx.in_S1_fast(q1)) {
                    test_17b_pair(x, q1, prod1, r1);
                }
            }
            if (opts.enable_17b_rev) {
                test_17b_rev_pair(x, q0, prod0, r0);
                if (has_q1) {
                    test_17b_rev_pair(x, q1, prod1, r1);
                }
            }
        }
    }

    // ========================================================================
    // Move 17F (Triwalk v9): Full-DAG 6-op T = m(D1) * q(D2) +- r(D1)
    //   17F-1: Multi-band D1 multiplier scan (S1_17f_low + S1_17f_high + S1_band dk={-1,+2})
    //          using O(1) Bloom+S1 remainder lookup + Exact-D2(q) oracle (~0.2 ms)
    //   17F-2: FastDiv64 exact-divisibility shifted-remainder probe q = (T +- r) / m
    //          over compact D1 multiplier/shift sets M_sub x R_sub (covers r > m!) (~0.15 ms)
    // ========================================================================
    if (opts.enable_17f && cur_max_ops >= 3 && !timed_out()) {
        const int kind_17f = opts.is_17f_wide ? 11 : 9;
        int d2_probes_17f = 0;
        const int max_17f_probes = (opts.is_17f_wide && cur_max_ops <= 4) ? 128 : 256;

        auto test_17f_pair = [&](uint64_t m, uint64_t q, uint64_t prod, uint64_t r) {
            if (prod == 0ULL || prod > L) return;
            if (r == 0ULL) {
                if (q < 2ULL) return;
                if (q == 2ULL) {
                    const uint64_t vals[2] = {m, T};
                    const uint64_t s1s[1] = {m};
                    record_cand(vals, 2, nullptr, 0, s1s, 1, kind_17f);
                    return;
                }
                const int cqf = idx.in_K(q) ? 0 : (idx.in_S1_fast(q) ? 1 : 2);
                if (1 + cqf + 1 > cur_max_ops) return;
                D2Hit qh[2];
                int nq = 0;
                if (cqf <= 1) {
                    qh[0] = D2Hit{q, 0ULL, 0ULL, cqf};
                    nq = 1;
                } else {
                    if (d2_probes_17f >= max_17f_probes) return;
                    ++d2_probes_17f;
                    nq = idx.query_cost_le2(q, qh, 2, 2);
                }
                for (int k = 0; k < nq; ++k) {
                    if (qh[k].cost == 0) {
                        const uint64_t vals[2] = {m, T};
                        const uint64_t drefs[1] = {q};
                        const uint64_t s1s[1] = {m};
                        record_cand(vals, 2, drefs, 1, s1s, 1, kind_17f);
                    } else if (qh[k].cost == 1) {
                        const uint64_t vals[3] = {m, q, T};
                        const uint64_t s1s[2] = {m, q};
                        record_cand(vals, 3, nullptr, 0, s1s, 2, kind_17f);
                    } else {
                        const uint64_t vals[4] = {m, qh[k].d1, q, T};
                        const uint64_t drefs[1] = {qh[k].v_ref};
                        const uint64_t s1s[2] = {m, qh[k].d1};
                        record_cand(vals, 4, drefs, qh[k].v_ref ? 1 : 0, s1s, 2, kind_17f);
                    }
                }
                return;
            }

            // O(1) D1 membership check on remainder r FIRST
            const int cr = idx.in_K(r) ? 0 : (idx.in_S1_fast(r) ? 1 : 2);
            if (cr >= 2) return;
            if (q < 2ULL) return;
            if (q == 2ULL) {
                const int need_prod = idx.in_K(prod) ? 0 : 1;
                if (1 + cr + need_prod + 1 > cur_max_ops) return;
                if (cr == 0) {
                    const uint64_t vals[3] = {m, prod, T};
                    const uint64_t drefs[1] = {r};
                    const uint64_t s1s[1] = {m};
                    record_cand(vals, 3, drefs, 1, s1s, 1, kind_17f);
                } else {
                    const uint64_t vals[4] = {m, r, prod, T};
                    const uint64_t s1s[2] = {m, r};
                    record_cand(vals, 4, nullptr, 0, s1s, 2, kind_17f);
                }
                return;
            }

            const int cqf = idx.in_K(q) ? 0 : (idx.in_S1_fast(q) ? 1 : 2);
            const int need_prod = idx.in_K(prod) ? 0 : 1;
            if (1 + cqf + cr + need_prod + 1 > cur_max_ops) return;

            D2Hit qh[2];
            int nq = 0;
            if (cqf <= 1) {
                qh[0] = D2Hit{q, 0ULL, 0ULL, cqf};
                nq = 1;
            } else {
                if (d2_probes_17f >= max_17f_probes) return;
                ++d2_probes_17f;
                nq = idx.query_cost_le2(q, qh, 2, 2);
            }
            for (int k = 0; k < nq; ++k) {
                uint64_t vals[6];
                int nv = 0;
                uint64_t drefs[4];
                int nd = 0;
                uint64_t s1s[3];
                int ns1 = 0;
                vals[nv++] = m;
                s1s[ns1++] = m;
                if (qh[k].cost == 0) {
                    drefs[nd++] = q;
                } else if (qh[k].cost == 1) {
                    vals[nv++] = q;
                    s1s[ns1++] = q;
                } else {
                    vals[nv++] = qh[k].d1;
                    vals[nv++] = q;
                    if (qh[k].v_ref != 0ULL) drefs[nd++] = qh[k].v_ref;
                    s1s[ns1++] = qh[k].d1;
                }
                if (cr == 0) {
                    drefs[nd++] = r;
                } else {
                    vals[nv++] = r;
                    s1s[ns1++] = r;
                }
                if (idx.in_K(prod)) drefs[nd++] = prod;
                vals[nv++] = prod;
                vals[nv++] = T;
                record_cand(vals, nv, drefs, nd, s1s, ns1, kind_17f);
            }
        };

        const std::size_t mult_scan_lim = (opts.is_17f_wide && cur_max_ops <= 4) ? 1024U : 4096U;
        auto scan_17f_mults = [&](const std::vector<uint64_t>& mults) {
            const std::size_t lim = std::min<std::size_t>(mults.size(), mult_scan_lim);
            for (std::size_t i = 0; i < lim; ++i) {
                if ((i & 255U) == 255U && timed_out()) break;
                if (cur_max_ops < 3) break;
                const uint64_t m = mults[i];
                if (m < 3ULL || m >= T) continue;
                const uint64_t q0 = T / m;
                const uint64_t prod0 = q0 * m;
                const uint64_t r0 = T - prod0;
                test_17f_pair(m, q0, prod0, r0);
                if (r0 > 0ULL && q0 < std::numeric_limits<uint64_t>::max() &&
                    static_cast<u128>(q0 + 1ULL) * static_cast<u128>(m) <= L) {
                    const uint64_t q1 = q0 + 1ULL;
                    const uint64_t prod1 = q1 * m;
                    test_17f_pair(m, q1, prod1, prod1 - T);
                }
            }
        };

        // 17F-1a & 17F-1b: Complementary lower [T^0.20, band_lo) and upper (band_hi, T^0.78] D1 bands
        scan_17f_mults(idx.S1_17f_low);
        if (!timed_out() && cur_max_ops >= 3) {
            scan_17f_mults(idx.S1_17f_high);
        }

        // 17F-1c: dk = -1 and dk = +2 shifts (r in [m, 2m)) on top-2048 S1_band multipliers
        if (!timed_out() && cur_max_ops >= 5 && !idx.S1_band.empty()) {
            const std::size_t lim_dk = std::min<std::size_t>(idx.S1_band.size(), 2048);
            for (std::size_t i = 0; i < lim_dk; ++i) {
                if ((i & 255U) == 255U && timed_out()) break;
                const uint64_t m = idx.S1_band[i];
                if (m < 3ULL || m >= T) continue;
                const uint64_t q0 = T / m;
                if (q0 >= 3ULL) {
                    const uint64_t qm = q0 - 1ULL;
                    const uint64_t pm = qm * m;
                    test_17f_pair(m, qm, pm, T - pm);
                }
                if (q0 <= std::numeric_limits<uint64_t>::max() - 2ULL &&
                    static_cast<u128>(q0 + 2ULL) * static_cast<u128>(m) <= L) {
                    const uint64_t qp = q0 + 2ULL;
                    const uint64_t pp = qp * m;
                    test_17f_pair(m, qp, pp, pp - T);
                }
            }
        }

        // 17F-2: FastDiv64 exact-divisibility shifted-remainder probe q = (T +- r) / m & (r - T) / m
        // Unlocks 6-op D1 * D2 +- D1 where remainder r > m!
        if (!timed_out() && cur_max_ops >= 5) {
            std::vector<uint64_t> m_sub;
            m_sub.reserve(128);
            // Prioritize lower-band D1 multipliers (higher exact-div hit probability 1/m!)
            // plus S1_band entries if lower band is sparse (e.g., compact pools)
            for (uint64_t m : idx.S1_17f_low) {
                if (m >= 3ULL && m < T) m_sub.push_back(m);
            }
            if (m_sub.size() < 128) {
                for (uint64_t m : idx.S1_band) {
                    if (m >= 3ULL && m < T) {
                        m_sub.push_back(m);
                        if (m_sub.size() >= 256) break;
                    }
                }
            }
            std::sort(m_sub.begin(), m_sub.end());
            m_sub.erase(std::unique(m_sub.begin(), m_sub.end()), m_sub.end());
            if (m_sub.size() > 128) {
                // Keep 64 smallest (highest exact-div density) + 64 evenly strided across remaining
                std::vector<uint64_t> picked;
                picked.reserve(128);
                for (std::size_t i = 0; i < 64; ++i) picked.push_back(m_sub[i]);
                const std::size_t rem_n = m_sub.size() - 64;
                for (std::size_t k = 0; k < 64; ++k) {
                    picked.push_back(m_sub[64 + (k * rem_n) / 64]);
                }
                m_sub.swap(picked);
            }

            std::vector<uint64_t> r_sub;
            r_sub.reserve(160);
            for (uint64_t r : idx.S1_17f_shifts) {
                if (r >= 2ULL && r <= L && r != T) {
                    r_sub.push_back(r);
                    if (r_sub.size() >= 160) break;
                }
            }
            if (r_sub.size() < 96) {
                for (uint64_t r : idx.S1_17f_high) {
                    if (r >= 2ULL && r <= L && r != T) {
                        r_sub.push_back(r);
                        if (r_sub.size() >= 160) break;
                    }
                }
            }
            if (r_sub.size() < 96) {
                for (uint64_t r : idx.S1_band) {
                    if (r >= 2ULL && r <= L && r != T) {
                        r_sub.push_back(r);
                        if (r_sub.size() >= 160) break;
                    }
                }
            }
            std::sort(r_sub.begin(), r_sub.end());
            r_sub.erase(std::unique(r_sub.begin(), r_sub.end()), r_sub.end());

            if (!m_sub.empty() && !r_sub.empty()) {
                int d2_probes_17f2 = 0;
                constexpr int kMax17F2D2Probes = 192;
                const uint64_t max_add_T = L - T;

                auto emit_17f2 = [&](uint64_t m, uint64_t q, uint64_t prod, uint64_t r) {
                    if (q < 2ULL || prod == 0ULL || prod > L) return;
                    const int cqf = idx.in_K(q) ? 0 : (idx.in_S1_fast(q) ? 1 : 2);
                    const int need_prod = idx.in_K(prod) ? 0 : 1;
                    if (1 + cqf + 1 + need_prod + 1 > cur_max_ops) return;

                    D2Hit qh[2];
                    int nq = 0;
                    if (cqf <= 1) {
                        qh[0] = D2Hit{q, 0ULL, 0ULL, cqf};
                        nq = 1;
                    } else {
                        if (d2_probes_17f2 >= kMax17F2D2Probes) return;
                        ++d2_probes_17f2;
                        nq = idx.query_cost_le2(q, qh, 2, 2);
                    }
                    for (int k = 0; k < nq; ++k) {
                        uint64_t vals[6];
                        int nv = 0;
                        uint64_t drefs[3];
                        int nd = 0;
                        uint64_t s1s[3];
                        int ns1 = 0;
                        vals[nv++] = m;
                        s1s[ns1++] = m;
                        if (qh[k].cost == 0) {
                            drefs[nd++] = q;
                        } else if (qh[k].cost == 1) {
                            vals[nv++] = q;
                            s1s[ns1++] = q;
                        } else {
                            vals[nv++] = qh[k].d1;
                            vals[nv++] = q;
                            if (qh[k].v_ref != 0ULL) drefs[nd++] = qh[k].v_ref;
                            s1s[ns1++] = qh[k].d1;
                        }
                        vals[nv++] = r;
                        s1s[ns1++] = r;
                        if (idx.in_K(prod)) drefs[nd++] = prod;
                        vals[nv++] = prod;
                        vals[nv++] = T;
                        record_cand(vals, nv, drefs, nd, s1s, ns1, kind_17f);
                    }
                };

                for (std::size_t mi = 0; mi < m_sub.size(); ++mi) {
                    if ((mi & 15U) == 15U && timed_out()) break;
                    if (cur_max_ops < 5 || d2_probes_17f2 >= kMax17F2D2Probes) break;
                    const uint64_t m = m_sub[mi];
                    const FastDiv64 fdm = FastDiv64::make(m);
                    for (uint64_t r : r_sub) {
                        uint64_t q = 0ULL;
                        if (r < T) {
                            const uint64_t tp = T - r;
                            if (fdm.divides(tp, q) && q >= 2ULL) {
                                emit_17f2(m, q, tp, r);
                            }
                        } else if (r > T) {
                            const uint64_t tp = r - T;
                            if (fdm.divides(tp, q) && q >= 2ULL) {
                                emit_17f2(m, q, tp, r);
                            }
                        }
                        if (r <= max_add_T) {
                            const uint64_t tp = T + r;
                            if (fdm.divides(tp, q) && q >= 2ULL) {
                                emit_17f2(m, q, tp, r);
                            }
                        }
                    }
                }
            }
        }
    }

    // ========================================================================
    // Move 17A: Full-DAG Exact-D2 Bilinear T = q * x +- r (3..6 ops!)
    // Also retains x_order (sorted by proximity to isqrt(T)) for reuse by Move 17D!
    // ========================================================================
    std::vector<std::pair<double, uint64_t>> x_order;
    if ((opts.enable_17a || opts.enable_17d || opts.enable_17e) && !idx.K_sorted.empty()) {
        const double half_logT = 0.5 * std::log2(static_cast<double>(T) + 1.0);
        x_order.reserve(idx.K_sorted.size());
        for (uint64_t x : idx.K_sorted) {
            if (x < 2ULL || x >= T) continue;
            const double dlog = std::abs(std::log2(static_cast<double>(x)) - half_logT);
            x_order.push_back({dlog, x});
        }
        std::sort(x_order.begin(), x_order.end(), [](const auto& a, const auto& b) {
            return a.first < b.first;
        });
    }

    if (opts.enable_17a && cur_max_ops >= 3 && !timed_out()) {
        const int dkm = std::clamp(opts.dk_max, 0, 12);
        std::vector<int> shifts;
        shifts.reserve(static_cast<std::size_t>(2 * dkm + 1));
        shifts.push_back(0);
        for (int s = 1; s <= dkm; ++s) {
            shifts.push_back(s);
            shifts.push_back(-s);
        }

        auto emit_bilin = [&](uint64_t x, uint64_t q, const D2Hit& qh,
                              uint64_t prod, uint64_t r, const D2Hit* rh_ptr) {
            uint64_t vals[6];
            int nv = 0;
            uint64_t drefs[5];
            int nd = 0;
            uint64_t s1s[3];
            int ns1 = 0;

            drefs[nd++] = x;
            if (qh.cost == 0) {
                drefs[nd++] = q;
            } else if (qh.cost == 1) {
                vals[nv++] = q;
                s1s[ns1++] = q;
            } else {
                vals[nv++] = qh.d1;
                vals[nv++] = q;
                if (qh.v_ref != 0ULL) drefs[nd++] = qh.v_ref;
                s1s[ns1++] = qh.d1;
            }

            if (rh_ptr != nullptr && r > 0ULL) {
                const D2Hit& rh = *rh_ptr;
                if (rh.cost == 0) {
                    drefs[nd++] = r;
                } else if (rh.cost == 1) {
                    vals[nv++] = r;
                    s1s[ns1++] = r;
                } else {
                    vals[nv++] = rh.d1;
                    vals[nv++] = r;
                    if (rh.v_ref != 0ULL) drefs[nd++] = rh.v_ref;
                    s1s[ns1++] = rh.d1;
                }
                if (idx.in_K(prod)) drefs[nd++] = prod;
                vals[nv++] = prod;
            }
            vals[nv++] = T;
            record_cand(vals, nv, drefs, nd, s1s, ns1, 2);
        };

        for (std::size_t xi = 0; xi < x_order.size(); ++xi) {
            if ((xi & 15U) == 15U && timed_out()) break;
            if (cur_max_ops < 3) break;
            const uint64_t x = x_order[xi].second;
            const uint64_t q0 = T / x;
            const uint64_t max_q = L / x;

            for (int dk : shifts) {
                if (dk < 0 && q0 <= static_cast<uint64_t>(-dk)) continue;
                const uint64_t q = (dk >= 0) ? (q0 + static_cast<uint64_t>(dk))
                                             : (q0 - static_cast<uint64_t>(-dk));
                if (q < 2ULL || q > max_q) continue;
                const uint64_t prod = q * x;
                const uint64_t r = (T >= prod) ? (T - prod) : (prod - T);

                if (r == 0ULL) {
                    D2Hit qhits[2];
                    const int nq = idx.query_cost_le2(q, qhits, 2, std::min(2, cur_max_ops - 1));
                    for (int qi = 0; qi < nq; ++qi) {
                        emit_bilin(x, q, qhits[qi], prod, 0ULL, nullptr);
                    }
                    continue;
                }

                const int base_ops = (idx.in_K(prod) ? 0 : 1) + 1;
                const int qr_budget = cur_max_ops - base_ops;
                if (qr_budget < 0) continue;

                const int cq_fast = idx.in_K(q) ? 0 : (idx.in_S1_fast(q) ? 1 : 2);
                const int cr_fast = idx.in_K(r) ? 0 : (idx.in_S1_fast(r) ? 1 : 2);
                if (cq_fast + cr_fast > qr_budget) continue;

                const bool test_q_first = (cq_fast <= 1) || ((cr_fast >= 2) && (q >= r));
                D2Hit qhits[2];
                D2Hit rhits[2];
                int nq = 0;
                int nr = 0;

                if (test_q_first) {
                    const int max_cq = std::min(2, qr_budget - std::min(cr_fast, 2));
                    if (cq_fast == 0) {
                        qhits[0] = D2Hit{q, 0ULL, 0ULL, 0};
                        nq = 1;
                    } else if (cq_fast == 1) {
                        qhits[0] = D2Hit{q, 0ULL, 0ULL, 1};
                        nq = 1;
                    } else if (max_cq >= 2) {
                        nq = idx.query_cost_le2(q, qhits, 2, 2);
                    }
                    if (nq == 0) continue;

                    const int max_cr = std::min(2, qr_budget - qhits[0].cost);
                    if (cr_fast == 0) {
                        rhits[0] = D2Hit{r, 0ULL, 0ULL, 0};
                        nr = 1;
                    } else if (cr_fast == 1 && max_cr >= 1) {
                        rhits[0] = D2Hit{r, 0ULL, 0ULL, 1};
                        nr = 1;
                    } else if (max_cr >= 2) {
                        nr = idx.query_cost_le2(r, rhits, 2, 2);
                    }
                } else {
                    const int max_cr = std::min(2, qr_budget - std::min(cq_fast, 2));
                    if (cr_fast == 0) {
                        rhits[0] = D2Hit{r, 0ULL, 0ULL, 0};
                        nr = 1;
                    } else if (cr_fast == 1) {
                        rhits[0] = D2Hit{r, 0ULL, 0ULL, 1};
                        nr = 1;
                    } else if (max_cr >= 2) {
                        nr = idx.query_cost_le2(r, rhits, 2, 2);
                    }
                    if (nr == 0) continue;

                    const int max_cq = std::min(2, qr_budget - rhits[0].cost);
                    if (cq_fast == 0) {
                        qhits[0] = D2Hit{q, 0ULL, 0ULL, 0};
                        nq = 1;
                    } else if (cq_fast == 1 && max_cq >= 1) {
                        qhits[0] = D2Hit{q, 0ULL, 0ULL, 1};
                        nq = 1;
                    } else if (max_cq >= 2) {
                        nq = idx.query_cost_le2(q, qhits, 2, 2);
                    }
                }

                for (int qi = 0; qi < nq; ++qi) {
                    for (int ri = 0; ri < nr; ++ri) {
                        emit_bilin(x, q, qhits[qi], prod, r, &rhits[ri]);
                    }
                }
            }
        }
    }

    // ========================================================================
    // Move 17A Division Dual: T = (q +- r) / x (when x * T <= value_limit)
    // ========================================================================
    if (opts.enable_17a_div && cur_max_ops >= 4 && !timed_out()) {
        const uint64_t max_x = std::min<uint64_t>(4096ULL, L / T);
        int x_cnt = 0;
        for (uint64_t x : idx.K_sorted) {
            if (x < 2ULL) continue;
            if (x > max_x || x_cnt >= 6 || timed_out()) break;
            ++x_cnt;
            const uint64_t P = x * T;
            if (idx.in_K(P)) {
                const uint64_t vals[1] = {T};
                const uint64_t drefs[2] = {P, x};
                record_cand(vals, 1, drefs, 2, nullptr, 0, 3);
                continue;
            }
            {
                D2Hit phits[2];
                const int np = idx.query_cost_le2(P, phits, 2, std::min(2, cur_max_ops - 1));
                for (int k = 0; k < np; ++k) {
                    if (phits[k].cost == 1) {
                        const uint64_t vals[2] = {P, T};
                        const uint64_t drefs[1] = {x};
                        const uint64_t s1s[1] = {P};
                        record_cand(vals, 2, drefs, 1, s1s, 1, 3);
                    } else if (phits[k].cost == 2) {
                        const uint64_t vals[3] = {phits[k].d1, P, T};
                        const uint64_t drefs[2] = {phits[k].v_ref, x};
                        const uint64_t s1s[1] = {phits[k].d1};
                        record_cand(vals, 3, drefs, 2, s1s, 1, 3);
                    }
                }
            }
            if (cur_max_ops >= 4) {
                const uint64_t max_add_P = L - P;
                auto probe_p_sub = [&](uint64_t sub, uint64_t v) {
                    D2Hit sh[1];
                    const int ns = idx.query_cost_le2(sub, sh, 1, std::min(2, cur_max_ops - 2));
                    if (ns == 0) return;
                    if (sh[0].cost == 1) {
                        const uint64_t vals[3] = {sub, P, T};
                        const uint64_t drefs[2] = {v, x};
                        const uint64_t s1s[1] = {sub};
                        record_cand(vals, 3, drefs, 2, s1s, 1, 3);
                    } else if (sh[0].cost == 2) {
                        const uint64_t vals[4] = {sh[0].d1, sub, P, T};
                        const uint64_t drefs[3] = {sh[0].v_ref, v, x};
                        const uint64_t s1s[1] = {sh[0].d1};
                        record_cand(vals, 4, drefs, 3, s1s, 1, 3);
                    }
                };
                for (std::size_t vi = 0; vi < idx.K_sorted.size(); ++vi) {
                    if ((vi & 63U) == 63U && timed_out()) break;
                    const uint64_t v = idx.K_sorted[vi];
                    if (v < P) probe_p_sub(P - v, v);
                    else if (v > P) probe_p_sub(v - P, v);
                    if (v <= max_add_P) probe_p_sub(P + v, v);
                }
            }
            if (cur_max_ops >= 5 && x_cnt <= 3 && !timed_out()) {
                const int qr_lim = cur_max_ops - 3;
                for (std::size_t yi = 0; yi < idx.K_sorted.size(); ++yi) {
                    if ((yi & 31U) == 31U && timed_out()) break;
                    const uint64_t y = idx.K_sorted[yi];
                    if (y < 2ULL || y >= P || y == x) continue;
                    const uint64_t q0 = P / y;
                    const uint64_t max_qy = L / y;
                    for (int dk : {0, 1, -1, 2, -2}) {
                        if (dk < 0 && q0 <= static_cast<uint64_t>(-dk)) continue;
                        const uint64_t q = (dk >= 0) ? (q0 + static_cast<uint64_t>(dk))
                                                     : (q0 - static_cast<uint64_t>(-dk));
                        if (q < 2ULL || q > max_qy) continue;
                        const uint64_t py = q * y;
                        const uint64_t r = (P >= py) ? (P - py) : (py - P);
                        if (r == 0ULL) continue;
                        const int cqf = idx.in_K(q) ? 0 : (idx.in_S1_fast(q) ? 1 : 2);
                        const int crf = idx.in_K(r) ? 0 : (idx.in_S1_fast(r) ? 1 : 2);
                        if (cqf + crf > qr_lim) continue;

                        D2Hit qh[1], rh[1];
                        int nq = 0, nr = 0;
                        if (cqf <= 1) {
                            qh[0] = D2Hit{q, 0ULL, 0ULL, cqf};
                            nq = 1;
                        } else if (qr_lim - crf >= 2) {
                            nq = idx.query_cost_le2(q, qh, 1, 2);
                        }
                        if (nq == 0) continue;
                        if (crf <= 1) {
                            rh[0] = D2Hit{r, 0ULL, 0ULL, crf};
                            nr = 1;
                        } else if (qr_lim - qh[0].cost >= 2) {
                            nr = idx.query_cost_le2(r, rh, 1, 2);
                        }
                        if (nr == 0) continue;

                        uint64_t vals[6];
                        int nv = 0;
                        uint64_t drefs[5];
                        int nd = 0;
                        uint64_t s1s[2];
                        int ns1 = 0;
                        drefs[nd++] = x;
                        drefs[nd++] = y;
                        if (qh[0].cost == 0) drefs[nd++] = q;
                        else if (qh[0].cost == 1) { vals[nv++] = q; s1s[ns1++] = q; }
                        else { vals[nv++] = qh[0].d1; vals[nv++] = q; if (qh[0].v_ref) drefs[nd++] = qh[0].v_ref; s1s[ns1++] = qh[0].d1; }
                        if (rh[0].cost == 0) drefs[nd++] = r;
                        else if (rh[0].cost == 1) { vals[nv++] = r; s1s[ns1++] = r; }
                        else { vals[nv++] = rh[0].d1; vals[nv++] = r; if (rh[0].v_ref) drefs[nd++] = rh[0].v_ref; s1s[ns1++] = rh[0].d1; }
                        vals[nv++] = py;
                        vals[nv++] = P;
                        vals[nv++] = T;
                        record_cand(vals, nv, drefs, nd, s1s, ns1, 3);
                    }
                }
            }
        }
    }

    // ========================================================================
    // Move 17E (Triwalk v9): Exact-Division Target Scaling inside Implicit Exact-D2
    // Probes T' = T * b (b in V_rem, b >= 2, T * b <= value_limit) through
    // 17C + 17B + 17B-rev + fast 17A, reconstructing exact T = expr / b (+1 op)!
    // ========================================================================
    if (opts.enable_17e && cur_max_ops >= 2 && T <= (L >> 1) && !timed_out()) {
        const uint64_t max_b = L / T;
        struct DivPick {
            int lscore = 0;
            uint64_t b = 0ULL;
        };
        std::vector<DivPick> b_cands;
        b_cands.reserve(idx.K_sorted.size());
        std::vector<uint64_t> single_ref(1);
        for (uint64_t b : idx.K_sorted) {
            if (b < 2ULL) continue;
            if (b > max_b) break;
            int ls = 0;
            if (liveness != nullptr && liveness->valid) {
                single_ref[0] = b;
                ls = liveness->score_refs(single_ref, T, is_leaf_target);
            }
            b_cands.push_back(DivPick{ls, b});
        }
        std::sort(b_cands.begin(), b_cands.end(), [](const DivPick& a, const DivPick& b) {
            if (a.lscore != b.lscore) return a.lscore < b.lscore;
            return a.b < b.b;
        });

        const int n_divs = std::min<int>(std::max(1, opts.div_17e_count), static_cast<int>(b_cands.size()));
        if (rng != nullptr && static_cast<int>(b_cands.size()) > n_divs) {
            const int fixed_head = std::min(12, n_divs / 2);
            const int pool_end = std::min<int>(static_cast<int>(b_cands.size()), n_divs * 2 + 12);
            for (int i = fixed_head; i < n_divs; ++i) {
                const int j = i + rng->next_int(pool_end - i);
                std::swap(b_cands[static_cast<std::size_t>(i)], b_cands[static_cast<std::size_t>(j)]);
            }
        }

        int d2_probes_17e = 0;
        constexpr int kMax17ED2Probes = 224;
        int hits_17e_local = 0;

        for (int bi = 0; bi < n_divs; ++bi) {
            if (timed_out() || hits_17e_local >= 4 || cur_max_ops < 2) break;
            const uint64_t b = b_cands[static_cast<std::size_t>(bi)].b;
            const uint64_t Tp = T * b;
            if (Tp == 0ULL || Tp > L) continue;

            // Direct 1-op T = Tp / b
            if (idx.in_K(Tp)) {
                const uint64_t vals[1] = {T};
                const uint64_t drefs[2] = {Tp, b};
                record_cand(vals, 1, drefs, 2, nullptr, 0, 8);
                ++hits_17e_local;
                continue;
            }

            const int sub_cap = cur_max_ops - 1;  // +1 op for T = Tp / b
            if (sub_cap < 1) continue;

            // Direct cost 1..2 for Tp => cost 2..3 for T = Tp / b
            {
                D2Hit ph[2];
                const int np = idx.query_cost_le2(Tp, ph, 2, std::min(2, sub_cap));
                for (int k = 0; k < np; ++k) {
                    if (ph[k].cost == 1) {
                        const uint64_t vals[2] = {Tp, T};
                        const uint64_t drefs[1] = {b};
                        const uint64_t s1s[1] = {Tp};
                        record_cand(vals, 2, drefs, 1, s1s, 1, 8);
                        ++hits_17e_local;
                    } else if (ph[k].cost == 2) {
                        const uint64_t vals[3] = {ph[k].d1, Tp, T};
                        const uint64_t drefs[2] = {ph[k].v_ref, b};
                        const uint64_t s1s[1] = {ph[k].d1};
                        record_cand(vals, 3, drefs, ph[k].v_ref ? 2 : 1, s1s, 1, 8);
                        ++hits_17e_local;
                    }
                }
            }
            if (sub_cap < 3 || timed_out()) continue;

            // 17E Sub-pass A: 17C on Tp (Tp = d2 op v -> total <= 4 ops!)
            if (bi < 12) {
                auto emit_17e_c = [&](uint64_t sub, uint64_t v_outer) {
                    if (sub == T || sub == 0ULL || sub > L) return;
                    const int csub = idx.in_K(sub) ? 0 : (idx.in_S1_fast(sub) ? 1 : 2);
                    if (csub + 2 > cur_max_ops) return;
                    D2Hit sh[1];
                    int ns = 0;
                    if (csub <= 1) {
                        sh[0] = D2Hit{sub, 0ULL, 0ULL, csub};
                        ns = 1;
                    } else {
                        if (d2_probes_17e >= kMax17ED2Probes) return;
                        ++d2_probes_17e;
                        ns = idx.query_cost_le2(sub, sh, 1, 2);
                    }
                    if (ns == 0) return;
                    if (sh[0].cost == 0) {
                        const uint64_t vals[2] = {Tp, T};
                        const uint64_t drefs[3] = {sub, v_outer, b};
                        record_cand(vals, 2, drefs, v_outer ? 3 : 2, nullptr, 0, 8);
                        ++hits_17e_local;
                    } else if (sh[0].cost == 1) {
                        const uint64_t vals[3] = {sub, Tp, T};
                        const uint64_t drefs[2] = {v_outer, b};
                        const uint64_t s1s[1] = {sub};
                        record_cand(vals, 3, drefs, v_outer ? 2 : 1, s1s, 1, 8);
                        ++hits_17e_local;
                    } else {
                        const uint64_t vals[4] = {sh[0].d1, sub, Tp, T};
                        const uint64_t drefs[3] = {sh[0].v_ref, v_outer, b};
                        const uint64_t s1s[1] = {sh[0].d1};
                        record_cand(vals, 4, drefs, 3, s1s, 1, 8);
                        ++hits_17e_local;
                    }
                };

                if ((Tp & 1ULL) == 0ULL) emit_17e_c(Tp >> 1, 0ULL);
                if (((ExactD2Index::kQuadRes64Mask >> static_cast<unsigned>(Tp & 63ULL)) & 1ULL) != 0ULL) {
                    const uint64_t sqp = isqrt_u64(Tp);
                    if (sqp >= 2ULL && static_cast<u128>(sqp) * static_cast<u128>(sqp) == Tp) {
                        emit_17e_c(sqp, 0ULL);
                    }
                }
                const uint64_t max_add_p = L - Tp;
                const uint64_t half_p = Tp >> 1;
                const uint64_t max_mul_p = L / Tp;
                for (std::size_t vi = 0; vi < idx.K_sorted.size(); ++vi) {
                    if ((vi & 63U) == 63U && timed_out()) break;
                    const uint64_t v = idx.K_sorted[vi];
                    if (v == b) continue;
                    if (v < Tp) {
                        emit_17e_c(Tp - v, v);
                        if (v >= 2ULL && v <= half_p) {
                            uint64_t d = 0ULL;
                            if (idx.K_fdiv[vi].divides(Tp, d)) emit_17e_c(d, v);
                        }
                    } else if (v > Tp) {
                        emit_17e_c(v - Tp, v);
                    }
                    if (v <= max_add_p) emit_17e_c(Tp + v, v);
                    if (v >= 2ULL && v <= max_mul_p) emit_17e_c(Tp * v, v);
                }
            }

            // 17E Sub-pass B: Fused 17B + 17B-rev on Tp (reuses S1_band!)
            if (!idx.S1_band.empty() && !timed_out() && hits_17e_local < 4 && sub_cap >= 3) {
                const std::size_t band_lim = std::min<std::size_t>(
                    idx.S1_band.size(), (bi < 8) ? 4096U : 1536U);
                const uint64_t sq_tp = isqrt_u64(Tp);

                auto try_17e_band = [&](uint64_t x, uint64_t q, uint64_t prod, uint64_t r) {
                    if (q < 2ULL || prod == T || prod > L) return;
                    // Exact product Tp = x * q
                    if (r == 0ULL) {
                        const int cqf = (q == 2ULL) ? 0 : (idx.in_K(q) ? 0 : (idx.in_S1_fast(q) ? 1 : 2));
                        if (1 + cqf + 1 > sub_cap) return;
                        D2Hit qh[1];
                        int nq = 0;
                        if (q == 2ULL || cqf <= 1) {
                            qh[0] = D2Hit{q, 0ULL, 0ULL, cqf};
                            nq = 1;
                        } else {
                            if (d2_probes_17e >= kMax17ED2Probes) return;
                            ++d2_probes_17e;
                            nq = idx.query_cost_le2(q, qh, 1, 2);
                        }
                        if (nq == 0) return;
                        uint64_t vals[5];
                        int nv = 0;
                        uint64_t drefs[3];
                        int nd = 0;
                        uint64_t s1s[2];
                        int ns1 = 0;
                        drefs[nd++] = b;
                        vals[nv++] = x;
                        s1s[ns1++] = x;
                        if (q != 2ULL) {
                            if (qh[0].cost == 0) drefs[nd++] = q;
                            else if (qh[0].cost == 1) { vals[nv++] = q; s1s[ns1++] = q; }
                            else { vals[nv++] = qh[0].d1; vals[nv++] = q; if (qh[0].v_ref) drefs[nd++] = qh[0].v_ref; s1s[ns1++] = qh[0].d1; }
                        }
                        vals[nv++] = Tp;
                        vals[nv++] = T;
                        const std::size_t before_sz = pool.size();
                        record_cand(vals, nv, drefs, nd, s1s, ns1, 8);
                        if (pool.size() > before_sz) ++hits_17e_local;
                        return;
                    }

                    // 17B on Tp: x in S1, q in S1, r in K U S1 (<= 6 ops total with / b!)
                    if (x <= sq_tp + 1ULL && idx.in_S1_fast(q)) {
                        const int cr = idx.in_K(r) ? 0 : (idx.in_S1_fast(r) ? 1 : 2);
                        const int need_prod = idx.in_K(prod) ? 0 : 1;
                        const int base_ops = (x == q ? 1 : 2) + need_prod + 1;
                        if (base_ops + cr <= sub_cap && cr <= 1) {
                            uint64_t vals[6];
                            int nv = 0;
                            uint64_t drefs[3];
                            int nd = 0;
                            uint64_t s1s[3];
                            int ns1 = 0;
                            drefs[nd++] = b;
                            vals[nv++] = x;
                            s1s[ns1++] = x;
                            if (q != x) { vals[nv++] = q; s1s[ns1++] = q; }
                            if (cr == 0) drefs[nd++] = r;
                            else { vals[nv++] = r; s1s[ns1++] = r; }
                            if (idx.in_K(prod)) drefs[nd++] = prod;
                            vals[nv++] = prod;
                            vals[nv++] = Tp;
                            vals[nv++] = T;
                            const std::size_t before_sz = pool.size();
                            record_cand(vals, nv, drefs, nd, s1s, ns1, 8);
                            if (pool.size() > before_sz) ++hits_17e_local;
                            return;
                        }
                    }

                    // 17B-rev on Tp: r in K U S1 first (10ns), then q in K U S1 U D2!
                    const int cr = idx.in_K(r) ? 0 : (idx.in_S1_fast(r) ? 1 : 2);
                    if (cr >= 2) return;
                    const int cqf = (q == 2ULL) ? 0 : (idx.in_K(q) ? 0 : (idx.in_S1_fast(q) ? 1 : 2));
                    const int need_prod = idx.in_K(prod) ? 0 : 1;
                    if (1 + cqf + cr + need_prod + 1 > sub_cap) return;

                    D2Hit qh[1];
                    int nq = 0;
                    if (q == 2ULL || cqf <= 1) {
                        qh[0] = D2Hit{q, 0ULL, 0ULL, cqf};
                        nq = 1;
                    } else {
                        if (d2_probes_17e >= kMax17ED2Probes) return;
                        ++d2_probes_17e;
                        nq = idx.query_cost_le2(q, qh, 1, 2);
                    }
                    if (nq == 0) return;

                    uint64_t vals[6];
                    int nv = 0;
                    uint64_t drefs[4];
                    int nd = 0;
                    uint64_t s1s[3];
                    int ns1 = 0;
                    drefs[nd++] = b;
                    vals[nv++] = x;
                    s1s[ns1++] = x;
                    if (q != 2ULL) {
                        if (qh[0].cost == 0) drefs[nd++] = q;
                        else if (qh[0].cost == 1) { vals[nv++] = q; s1s[ns1++] = q; }
                        else { vals[nv++] = qh[0].d1; vals[nv++] = q; if (qh[0].v_ref) drefs[nd++] = qh[0].v_ref; s1s[ns1++] = qh[0].d1; }
                    }
                    if (cr == 0) drefs[nd++] = r;
                    else { vals[nv++] = r; s1s[ns1++] = r; }
                    if (idx.in_K(prod)) drefs[nd++] = prod;
                    vals[nv++] = prod;
                    vals[nv++] = Tp;
                    vals[nv++] = T;
                    const std::size_t before_sz = pool.size();
                    record_cand(vals, nv, drefs, nd, s1s, ns1, 8);
                    if (pool.size() > before_sz) ++hits_17e_local;
                };

                auto scan_tp_band = [&](const std::vector<uint64_t>& vec, std::size_t lim) {
                    const std::size_t n_sc = std::min(vec.size(), lim);
                    for (std::size_t xi = 0; xi < n_sc; ++xi) {
                        if ((xi & 255U) == 255U && timed_out()) break;
                        if (hits_17e_local >= 4) break;
                        const uint64_t x = vec[xi];
                        if (x < 2ULL || x >= Tp) continue;
                        const uint64_t q0 = Tp / x;
                        const uint64_t prod0 = q0 * x;
                        const uint64_t r0 = Tp - prod0;
                        try_17e_band(x, q0, prod0, r0);
                        if (r0 > 0ULL && q0 < std::numeric_limits<uint64_t>::max() &&
                            static_cast<u128>(q0 + 1ULL) * static_cast<u128>(x) <= L) {
                            const uint64_t q1 = q0 + 1ULL;
                            const uint64_t prod1 = q1 * x;
                            try_17e_band(x, q1, prod1, prod1 - Tp);
                        }
                    }
                };
                scan_tp_band(idx.S1_band, band_lim);
                if (b >= 16ULL && !idx.S1_17f_high.empty() && !timed_out() && hits_17e_local < 4) {
                    scan_tp_band(idx.S1_17f_high, (bi < 8) ? 1024U : 384U);
                }
            }

            // 17E Sub-pass C: Fast 17A on Tp (top-32 x in x_order, dk in {-2..+2})
            if (bi < 12 && !x_order.empty() && !timed_out() && hits_17e_local < 4 && sub_cap >= 3) {
                const std::size_t xlim = std::min<std::size_t>(x_order.size(), 32);
                for (std::size_t xi = 0; xi < xlim && hits_17e_local < 4; ++xi) {
                    if ((xi & 15U) == 15U && timed_out()) break;
                    const uint64_t x = x_order[xi].second;
                    if (x < 2ULL || x >= Tp || x == b) continue;
                    const uint64_t q0 = Tp / x;
                    const uint64_t max_q = L / x;
                    for (int dk : {0, 1, -1, 2, -2}) {
                        if (dk < 0 && q0 <= static_cast<uint64_t>(-dk)) continue;
                        const uint64_t q = (dk >= 0) ? (q0 + static_cast<uint64_t>(dk))
                                                     : (q0 - static_cast<uint64_t>(-dk));
                        if (q < 2ULL || q > max_q) continue;
                        const uint64_t prod = q * x;
                        if (prod == T) continue;
                        const uint64_t r = (Tp >= prod) ? (Tp - prod) : (prod - Tp);
                        if (r == 0ULL) {
                            const int cqf = idx.in_K(q) ? 0 : (idx.in_S1_fast(q) ? 1 : 2);
                            if (cqf + 1 > sub_cap) continue;
                            D2Hit qh[1];
                            int nq = 0;
                            if (cqf <= 1) { qh[0] = D2Hit{q, 0ULL, 0ULL, cqf}; nq = 1; }
                            else if (d2_probes_17e < kMax17ED2Probes) {
                                ++d2_probes_17e;
                                nq = idx.query_cost_le2(q, qh, 1, 2);
                            }
                            if (nq == 0) continue;
                            uint64_t vals[4];
                            int nv = 0;
                            uint64_t drefs[4];
                            int nd = 0;
                            uint64_t s1s[1];
                            int ns1 = 0;
                            drefs[nd++] = b;
                            drefs[nd++] = x;
                            if (qh[0].cost == 0) drefs[nd++] = q;
                            else if (qh[0].cost == 1) { vals[nv++] = q; s1s[ns1++] = q; }
                            else { vals[nv++] = qh[0].d1; vals[nv++] = q; if (qh[0].v_ref) drefs[nd++] = qh[0].v_ref; s1s[ns1++] = qh[0].d1; }
                            vals[nv++] = Tp;
                            vals[nv++] = T;
                            const std::size_t before_sz = pool.size();
                            record_cand(vals, nv, drefs, nd, s1s, ns1, 8);
                            if (pool.size() > before_sz) ++hits_17e_local;
                            continue;
                        }
                        const int base_ops = (idx.in_K(prod) ? 0 : 1) + 1;
                        const int qr_budget = sub_cap - base_ops;
                        if (qr_budget < 0) continue;
                        const int cqf = idx.in_K(q) ? 0 : (idx.in_S1_fast(q) ? 1 : 2);
                        const int crf = idx.in_K(r) ? 0 : (idx.in_S1_fast(r) ? 1 : 2);
                        if (cqf + crf > qr_budget) continue;

                        D2Hit qh[1], rh[1];
                        int nq = 0, nr = 0;
                        if (cqf <= 1) { qh[0] = D2Hit{q, 0ULL, 0ULL, cqf}; nq = 1; }
                        else if (qr_budget - crf >= 2 && d2_probes_17e < kMax17ED2Probes) {
                            ++d2_probes_17e;
                            nq = idx.query_cost_le2(q, qh, 1, 2);
                        }
                        if (nq == 0) continue;
                        if (crf <= 1) { rh[0] = D2Hit{r, 0ULL, 0ULL, crf}; nr = 1; }
                        else if (qr_budget - qh[0].cost >= 2 && d2_probes_17e < kMax17ED2Probes) {
                            ++d2_probes_17e;
                            nr = idx.query_cost_le2(r, rh, 1, 2);
                        }
                        if (nr == 0) continue;

                        uint64_t vals[6];
                        int nv = 0;
                        uint64_t drefs[6];
                        int nd = 0;
                        uint64_t s1s[2];
                        int ns1 = 0;
                        drefs[nd++] = b;
                        drefs[nd++] = x;
                        if (qh[0].cost == 0) drefs[nd++] = q;
                        else if (qh[0].cost == 1) { vals[nv++] = q; s1s[ns1++] = q; }
                        else { vals[nv++] = qh[0].d1; vals[nv++] = q; if (qh[0].v_ref) drefs[nd++] = qh[0].v_ref; s1s[ns1++] = qh[0].d1; }
                        if (rh[0].cost == 0) drefs[nd++] = r;
                        else if (rh[0].cost == 1) { vals[nv++] = r; s1s[ns1++] = r; }
                        else { vals[nv++] = rh[0].d1; vals[nv++] = r; if (rh[0].v_ref) drefs[nd++] = rh[0].v_ref; s1s[ns1++] = rh[0].d1; }
                        if (idx.in_K(prod)) drefs[nd++] = prod;
                        vals[nv++] = prod;
                        vals[nv++] = Tp;
                        vals[nv++] = T;
                        const std::size_t before_sz = pool.size();
                        record_cand(vals, nv, drefs, nd, s1s, ns1, 8);
                        if (pool.size() > before_sz) ++hits_17e_local;
                    }
                }
            }
        }
    }

    // ========================================================================
    // Move 17E-S1 (Triwalk v10 / Move 17G): 1-Op Exact-Division Scaling (b in S1)
    // Probes top-32 small / low-liveness 1-op derived values b in idx.S1_small
    // with T' = T * b <= L via direct + D2 + fast 17C + fast 17B-rev (strict ms cap)!
    // ========================================================================
    if (opts.enable_17e_s1 && cur_max_ops >= 3 && T <= (L >> 1) && !idx.S1_small.empty() && !timed_out()) {
        const auto t_17es1 = Clock::now();
        const double sub_ms_cap = std::min(45.0, std::max(4.5, cap_ms * 0.22));
        auto timed_out_17es1 = [&]() noexcept -> bool {
            if (timed_out()) return true;
            return std::chrono::duration<double, std::milli>(Clock::now() - t_17es1).count() >= sub_ms_cap;
        };

        const uint64_t max_b = L / T;
        struct S1DivPick {
            int lscore = 0;
            uint64_t b = 0ULL;
        };
        std::vector<S1DivPick> s1_cands;
        s1_cands.reserve(idx.S1_small.size());
        std::vector<uint64_t> p_refs;
        p_refs.reserve(2);
        for (const auto& se : idx.S1_small) {
            if (se.val < 2ULL) continue;
            if (se.val > max_b) break;  // S1_small is sorted ascending!
            int ls = 0;
            if (liveness != nullptr && liveness->valid) {
                p_refs.clear();
                if (se.p1 != 0ULL) p_refs.push_back(se.p1);
                if (se.p2 != 0ULL && se.p2 != se.p1) p_refs.push_back(se.p2);
                ls = liveness->score_refs(p_refs, T, is_leaf_target);
            }
            s1_cands.push_back(S1DivPick{ls, se.val});
        }
        std::sort(s1_cands.begin(), s1_cands.end(), [](const S1DivPick& a, const S1DivPick& b) {
            if (a.lscore != b.lscore) return a.lscore < b.lscore;
            return a.b < b.b;
        });

        const int n_s1_divs = std::min<int>(std::max(1, opts.div_17e_s1_count), static_cast<int>(s1_cands.size()));
        if (rng != nullptr && static_cast<int>(s1_cands.size()) > n_s1_divs) {
            const int fixed_head = std::min(16, n_s1_divs / 2);
            const int pool_end = std::min<int>(static_cast<int>(s1_cands.size()), n_s1_divs * 2 + 12);
            for (int i = fixed_head; i < n_s1_divs; ++i) {
                const int j = i + rng->next_int(pool_end - i);
                std::swap(s1_cands[static_cast<std::size_t>(i)], s1_cands[static_cast<std::size_t>(j)]);
            }
        }

        int d2_probes_17es1 = 0;
        constexpr int kMax17ES1D2Probes = 256;
        constexpr int kMaxPerBD2Probes = 16;
        int hits_17es1_local = 0;

        for (int bi = 0; bi < n_s1_divs; ++bi) {
            if (timed_out_17es1() || hits_17es1_local >= 3 || cur_max_ops < 3) break;
            int d2_probes_this_b = 0;
            const uint64_t b = s1_cands[static_cast<std::size_t>(bi)].b;
            const uint64_t Tp = T * b;
            if (Tp == 0ULL || Tp > L) continue;

            // Direct 2-op: b (S1) + T = Tp / b (when Tp in K)
            if (idx.in_K(Tp)) {
                const uint64_t vals[2] = {b, T};
                const uint64_t drefs[1] = {Tp};
                const uint64_t s1s[1] = {b};
                record_cand(vals, 2, drefs, 1, s1s, 1, 10);
                ++hits_17es1_local;
                continue;
            }

            const int sub_cap = cur_max_ops - 2;  // +1 op for b in S1, +1 op for T = Tp / b
            if (sub_cap < 1) continue;

            // Direct cost 1..2 for Tp => 3..4 ops total
            {
                D2Hit ph[2];
                const int np = idx.query_cost_le2(Tp, ph, 2, std::min(2, sub_cap));
                for (int k = 0; k < np; ++k) {
                    if (ph[k].cost == 1) {
                        const uint64_t vals[3] = {b, Tp, T};
                        const uint64_t s1s[2] = {b, Tp};
                        record_cand(vals, 3, nullptr, 0, s1s, 2, 10);
                        ++hits_17es1_local;
                    } else if (ph[k].cost == 2) {
                        const uint64_t vals[4] = {b, ph[k].d1, Tp, T};
                        const uint64_t drefs[1] = {ph[k].v_ref};
                        const uint64_t s1s[2] = {b, ph[k].d1};
                        record_cand(vals, 4, drefs, ph[k].v_ref ? 1 : 0, s1s, 2, 10);
                        ++hits_17es1_local;
                    }
                }
            }
            if (sub_cap < 3 || timed_out_17es1()) continue;

            // 17E-S1 Sub-pass A: Fast 17C on Tp (Tp = sub op v -> total <= 5..6 ops!)
            if (bi < 16) {
                auto emit_17es1_c = [&](uint64_t sub, uint64_t v_outer) {
                    if (sub == T || sub == b || sub == 0ULL || sub > L) return;
                    const int csub = idx.in_K(sub) ? 0 : (idx.in_S1_fast(sub) ? 1 : 2);
                    if (csub + 3 > cur_max_ops) return;
                    D2Hit sh[1];
                    int ns = 0;
                    if (csub <= 1) {
                        sh[0] = D2Hit{sub, 0ULL, 0ULL, csub};
                        ns = 1;
                    } else {
                        if (d2_probes_17es1 >= kMax17ES1D2Probes || d2_probes_this_b >= kMaxPerBD2Probes) return;
                        ++d2_probes_17es1;
                        ++d2_probes_this_b;
                        ns = idx.query_cost_le2(sub, sh, 1, 2);
                    }
                    if (ns == 0) return;
                    if (sh[0].cost == 0) {
                        const uint64_t vals[3] = {b, Tp, T};
                        const uint64_t drefs[2] = {sub, v_outer};
                        const uint64_t s1s[1] = {b};
                        record_cand(vals, 3, drefs, v_outer ? 2 : 1, s1s, 1, 10);
                        ++hits_17es1_local;
                    } else if (sh[0].cost == 1) {
                        const uint64_t vals[4] = {b, sub, Tp, T};
                        const uint64_t drefs[1] = {v_outer};
                        const uint64_t s1s[2] = {b, sub};
                        record_cand(vals, 4, drefs, v_outer ? 1 : 0, s1s, 2, 10);
                        ++hits_17es1_local;
                    } else {
                        const uint64_t vals[5] = {b, sh[0].d1, sub, Tp, T};
                        uint64_t drefs[2];
                        int nd = 0;
                        if (sh[0].v_ref != 0ULL) drefs[nd++] = sh[0].v_ref;
                        if (v_outer != 0ULL) drefs[nd++] = v_outer;
                        const uint64_t s1s[2] = {b, sh[0].d1};
                        record_cand(vals, 5, drefs, nd, s1s, 2, 10);
                        ++hits_17es1_local;
                    }
                };

                if ((Tp & 1ULL) == 0ULL) emit_17es1_c(Tp >> 1, 0ULL);
                if (((ExactD2Index::kQuadRes64Mask >> static_cast<unsigned>(Tp & 63ULL)) & 1ULL) != 0ULL) {
                    const uint64_t sqp = isqrt_u64(Tp);
                    if (sqp >= 2ULL && static_cast<u128>(sqp) * static_cast<u128>(sqp) == Tp) {
                        emit_17es1_c(sqp, 0ULL);
                    }
                }
                const uint64_t max_add_p = L - Tp;
                const uint64_t half_p = Tp >> 1;
                const uint64_t max_mul_p = L / Tp;
                // Check exact divisors Tp / v FIRST (highest hit density, fewest D2 probes)
                for (std::size_t vi = 0; vi < idx.K_sorted.size(); ++vi) {
                    const uint64_t v = idx.K_sorted[vi];
                    if (v < 2ULL) continue;
                    if (v > half_p) break;
                    uint64_t d = 0ULL;
                    if (idx.K_fdiv[vi].divides(Tp, d)) emit_17es1_c(d, v);
                }
                for (std::size_t vi = 0; vi < idx.K_sorted.size(); ++vi) {
                    if ((vi & 63U) == 63U && timed_out_17es1()) break;
                    if (d2_probes_this_b >= kMaxPerBD2Probes) break;
                    const uint64_t v = idx.K_sorted[vi];
                    if (v < Tp) emit_17es1_c(Tp - v, v);
                    else if (v > Tp) emit_17es1_c(v - Tp, v);
                    if (v <= max_add_p) emit_17es1_c(Tp + v, v);
                    if (v >= 2ULL && v <= max_mul_p) emit_17es1_c(Tp * v, v);
                }
            }

            // 17E-S1 Sub-pass B: Fast 17B-rev on Tp (top-12 b, top-1024 S1_band)
            if (bi < 12 && !idx.S1_band.empty() && !timed_out_17es1() && hits_17es1_local < 3 && sub_cap >= 3) {
                const std::size_t band_lim = std::min<std::size_t>(idx.S1_band.size(), 1024U);
                auto try_17es1_band = [&](uint64_t x, uint64_t q, uint64_t prod, uint64_t r) {
                    if (q < 2ULL || prod == T || prod > L) return;
                    if (r == 0ULL) {
                        const int cqf = (q == 2ULL) ? 0 : (idx.in_K(q) ? 0 : (idx.in_S1_fast(q) ? 1 : 2));
                        if (1 + cqf + 1 > sub_cap) return;
                        D2Hit qh[1];
                        int nq = 0;
                        if (q == 2ULL || cqf <= 1) {
                            qh[0] = D2Hit{q, 0ULL, 0ULL, cqf};
                            nq = 1;
                        } else {
                            if (d2_probes_17es1 >= kMax17ES1D2Probes) return;
                            ++d2_probes_17es1;
                            nq = idx.query_cost_le2(q, qh, 1, 2);
                        }
                        if (nq == 0) return;
                        uint64_t vals[8];
                        int nv = 0;
                        uint64_t drefs[2];
                        int nd = 0;
                        uint64_t s1s[3];
                        int ns1 = 0;
                        vals[nv++] = b;
                        s1s[ns1++] = b;
                        vals[nv++] = x;
                        s1s[ns1++] = x;
                        if (q != 2ULL) {
                            if (qh[0].cost == 0) drefs[nd++] = q;
                            else if (qh[0].cost == 1) { vals[nv++] = q; s1s[ns1++] = q; }
                            else { vals[nv++] = qh[0].d1; vals[nv++] = q; if (qh[0].v_ref) drefs[nd++] = qh[0].v_ref; s1s[ns1++] = qh[0].d1; }
                        }
                        vals[nv++] = Tp;
                        vals[nv++] = T;
                        record_cand(vals, nv, drefs, nd, s1s, ns1, 10);
                        ++hits_17es1_local;
                        return;
                    }
                    // O(1) remainder check r in K U S1 FIRST (10ns)
                    const int cr = idx.in_K(r) ? 0 : (idx.in_S1_fast(r) ? 1 : 2);
                    if (cr >= 2) return;
                    const int need_prod = idx.in_K(prod) ? 0 : 1;
                    const int cqf = (q == 2ULL) ? 0 : (idx.in_K(q) ? 0 : (idx.in_S1_fast(q) ? 1 : 2));
                    if (1 + cqf + cr + need_prod + 1 > sub_cap) return;
                    if (cqf >= 2) return;  // with b in S1 (+2 ops), sub_cap <= 4 so cqf <= 1 (<=6 ops total)
                    uint64_t vals[8];
                    int nv = 0;
                    uint64_t drefs[3];
                    int nd = 0;
                    uint64_t s1s[4];
                    int ns1 = 0;
                    vals[nv++] = b;
                    s1s[ns1++] = b;
                    vals[nv++] = x;
                    s1s[ns1++] = x;
                    if (q != 2ULL) {
                        if (cqf == 0) drefs[nd++] = q;
                        else { vals[nv++] = q; s1s[ns1++] = q; }
                    }
                    if (cr == 0) drefs[nd++] = r;
                    else { vals[nv++] = r; s1s[ns1++] = r; }
                    if (idx.in_K(prod)) drefs[nd++] = prod;
                    else vals[nv++] = prod;
                    vals[nv++] = Tp;
                    vals[nv++] = T;
                    record_cand(vals, nv, drefs, nd, s1s, ns1, 10);
                    ++hits_17es1_local;
                };

                for (std::size_t xi = 0; xi < band_lim; ++xi) {
                    if ((xi & 127U) == 127U && timed_out_17es1()) break;
                    if (hits_17es1_local >= 3) break;
                    const uint64_t x = idx.S1_band[xi];
                    if (x < 3ULL || x >= Tp) continue;
                    const uint64_t q0 = Tp / x;
                    const uint64_t p0 = q0 * x;
                    try_17es1_band(x, q0, p0, Tp - p0);
                    if (Tp > p0 && q0 < std::numeric_limits<uint64_t>::max() &&
                        static_cast<u128>(q0 + 1ULL) * static_cast<u128>(x) <= L) {
                        const uint64_t q1 = q0 + 1ULL;
                        const uint64_t p1 = q1 * x;
                        try_17es1_band(x, q1, p1, p1 - Tp);
                    }
                }
            }
        }
    }

    // ========================================================================
    // Move 17D: 1-Step T +- v Shifted Exact-D2 for Stubborn >=56b Cones (6-7 ops!)
    // Triggers ONLY when direct 17A/17B/17B-rev/17C found NO <= 6-op replacement!
    // Picks top-24 lowest-liveness-span v in K_sorted, tries T' = T - v and
    // T' = T + v <= limit (+1 op) with fast 17B-rev + fast 17A (dk in [-2..+2]).
    // ========================================================================
    const int cap_17d_init = std::min(7, opts.max_new_ops_17d);
    if (opts.enable_17d && cap_17d_init >= 4 && best_cost_seen > cur_max_ops && !timed_out()) {
        int cur_max_17d = cap_17d_init;
        struct ShiftPick {
            int lscore = 0;
            uint64_t v = 0ULL;
        };
        std::vector<ShiftPick> v_cands;
        v_cands.reserve(idx.K_sorted.size());
        std::vector<uint64_t> single_ref(1);
        for (uint64_t v : idx.K_sorted) {
            if (v == 0ULL || v >= T) continue;
            int ls = 0;
            if (liveness != nullptr && liveness->valid) {
                single_ref[0] = v;
                ls = liveness->score_refs(single_ref, T, is_leaf_target);
            }
            v_cands.push_back(ShiftPick{ls, v});
        }
        std::sort(v_cands.begin(), v_cands.end(), [](const ShiftPick& a, const ShiftPick& b) {
            if (a.lscore != b.lscore) return a.lscore < b.lscore;
            return a.v < b.v;
        });

        const int n_shifts = std::min<int>(std::max(1, opts.shift_17d_count), static_cast<int>(v_cands.size()));
        // Keep top half strictly lowest liveness; lightly diversify the second half across nearby-liveness pool
        if (rng != nullptr && static_cast<int>(v_cands.size()) > n_shifts) {
            const int fixed_head = std::min(12, n_shifts / 2);
            const int pool_end = std::min<int>(static_cast<int>(v_cands.size()), n_shifts * 2 + 12);
            for (int i = fixed_head; i < n_shifts; ++i) {
                const int j = i + rng->next_int(pool_end - i);
                std::swap(v_cands[static_cast<std::size_t>(i)], v_cands[static_cast<std::size_t>(j)]);
            }
        }

        const std::size_t x_17d_lim = std::min<std::size_t>(x_order.size(), 48);
        const std::size_t band_17d_lim = std::min<std::size_t>(idx.S1_band.size(), 8192);
        int hits_17d_local = 0;

        auto tighten_17d = [&]() {
            if (best_cost_seen < cur_max_17d && best_cost_count >= 2) {
                cur_max_17d = best_cost_seen;
            }
        };

        for (int si = 0; si < n_shifts; ++si) {
            if (timed_out() || hits_17d_local >= 4) break;
            const uint64_t v_shift = v_cands[static_cast<std::size_t>(si)].v;

            uint64_t t_primes[2];
            int n_tp = 0;
            if (T > v_shift + 1ULL) t_primes[n_tp++] = T - v_shift;
            if (v_shift <= L - T) t_primes[n_tp++] = T + v_shift;

            for (int ti = 0; ti < n_tp; ++ti) {
                if (timed_out() || hits_17d_local >= 4) break;
                const uint64_t Tp = t_primes[ti];
                if (Tp < 4ULL || Tp == T || idx.in_K(Tp) || idx.in_S1_fast(Tp)) continue;

                const int sub_max = cur_max_17d - 1;  // +1 op for T = Tp +- v_shift
                if (sub_max < 3) continue;

                // Sub-pass A: Fast 17B-rev on Tp (reuses idx.S1_band, 10ns r in K U S1 filter first!)
                int rev_probes_tp = 0;
                constexpr int kMax17DRevProbes = 40;
                for (std::size_t bi = 0; bi < band_17d_lim; ++bi) {
                    if ((bi & 255U) == 255U && timed_out()) break;
                    const uint64_t x = idx.S1_band[bi];
                    if (x < 2ULL || x >= Tp) continue;
                    const uint64_t q0 = Tp / x;
                    const uint64_t prod0 = q0 * x;
                    const uint64_t r0 = Tp - prod0;

                    auto try_tp_rev = [&](uint64_t q, uint64_t prod, uint64_t r) {
                        if (prod == T || q < 2ULL) return;
                        if (r == 0ULL) {
                            const int cqf = idx.in_K(q) ? 0 : (idx.in_S1_fast(q) ? 1 : 2);
                            if (1 + cqf + 1 > sub_max) return;
                            D2Hit qh[1];
                            int nq = 0;
                            if (cqf <= 1) { qh[0] = D2Hit{q, 0ULL, 0ULL, cqf}; nq = 1; }
                            else {
                                if (rev_probes_tp >= kMax17DRevProbes) return;
                                ++rev_probes_tp;
                                nq = idx.query_cost_le2(q, qh, 1, 2);
                            }
                            if (nq == 0) return;
                            uint64_t vals[6];
                            int nv = 0;
                            uint64_t drefs[3];
                            int nd = 0;
                            uint64_t s1s[2];
                            int ns1 = 0;
                            drefs[nd++] = v_shift;
                            vals[nv++] = x;
                            s1s[ns1++] = x;
                            if (qh[0].cost == 0) drefs[nd++] = q;
                            else if (qh[0].cost == 1) { vals[nv++] = q; s1s[ns1++] = q; }
                            else { vals[nv++] = qh[0].d1; vals[nv++] = q; if (qh[0].v_ref) drefs[nd++] = qh[0].v_ref; s1s[ns1++] = qh[0].d1; }
                            vals[nv++] = Tp;
                            vals[nv++] = T;
                            const std::size_t before_sz = pool.size();
                            record_cand_with_cap(vals, nv, drefs, nd, s1s, ns1, 6, cur_max_17d, cap_17d_init);
                            if (pool.size() > before_sz) { ++hits_17d_local; tighten_17d(); }
                            return;
                        }
                        const int cr = idx.in_K(r) ? 0 : (idx.in_S1_fast(r) ? 1 : 2);
                        if (cr >= 2) return;
                        const int cqf = (q == 2ULL) ? 0 : (idx.in_K(q) ? 0 : (idx.in_S1_fast(q) ? 1 : 2));
                        const int need_prod = idx.in_K(prod) ? 0 : 1;
                        if (1 + cqf + cr + need_prod + 1 > sub_max) return;
                        D2Hit qh[1];
                        int nq = 0;
                        if (q == 2ULL || cqf <= 1) {
                            qh[0] = D2Hit{q, 0ULL, 0ULL, cqf};
                            nq = 1;
                        } else {
                            if (rev_probes_tp >= kMax17DRevProbes) return;
                            ++rev_probes_tp;
                            nq = idx.query_cost_le2(q, qh, 1, 2);
                        }
                        if (nq == 0) return;

                        uint64_t vals[7];
                        int nv = 0;
                        uint64_t drefs[4];
                        int nd = 0;
                        uint64_t s1s[3];
                        int ns1 = 0;
                        drefs[nd++] = v_shift;
                        vals[nv++] = x;
                        s1s[ns1++] = x;
                        if (q != 2ULL) {
                            if (qh[0].cost == 0) drefs[nd++] = q;
                            else if (qh[0].cost == 1) { vals[nv++] = q; s1s[ns1++] = q; }
                            else { vals[nv++] = qh[0].d1; vals[nv++] = q; if (qh[0].v_ref) drefs[nd++] = qh[0].v_ref; s1s[ns1++] = qh[0].d1; }
                        }
                        if (cr == 0) drefs[nd++] = r;
                        else { vals[nv++] = r; s1s[ns1++] = r; }
                        if (idx.in_K(prod)) drefs[nd++] = prod;
                        vals[nv++] = prod;
                        vals[nv++] = Tp;
                        vals[nv++] = T;
                        const std::size_t before_sz = pool.size();
                        record_cand_with_cap(vals, nv, drefs, nd, s1s, ns1, 6, cur_max_17d, cap_17d_init);
                        if (pool.size() > before_sz) { ++hits_17d_local; tighten_17d(); }
                    };

                    try_tp_rev(q0, prod0, r0);
                    if (r0 > 0ULL && q0 < std::numeric_limits<uint64_t>::max() &&
                        static_cast<u128>(q0 + 1ULL) * static_cast<u128>(x) <= L) {
                        const uint64_t q1 = q0 + 1ULL;
                        const uint64_t prod1 = q1 * x;
                        try_tp_rev(q1, prod1, prod1 - Tp);
                    }
                    if (hits_17d_local >= 4) break;
                }

                // Sub-pass B: Fast 17A on Tp (dk in [-2..+2], top-48 x closest to isqrt(T))
                int a_probes_tp = 0;
                constexpr int kMax17DAProbes = 48;
                for (std::size_t xi = 0; xi < x_17d_lim && hits_17d_local < 4; ++xi) {
                    if ((xi & 15U) == 15U && timed_out()) break;
                    const uint64_t x = x_order[xi].second;
                    if (x < 2ULL || x >= Tp) continue;
                    const uint64_t q0 = Tp / x;
                    const uint64_t max_q = L / x;
                    for (int dk : {0, 1, -1, 2, -2}) {
                        if (dk < 0 && q0 <= static_cast<uint64_t>(-dk)) continue;
                        const uint64_t q = (dk >= 0) ? (q0 + static_cast<uint64_t>(dk))
                                                     : (q0 - static_cast<uint64_t>(-dk));
                        if (q < 2ULL || q > max_q) continue;
                        const uint64_t prod = q * x;
                        if (prod == T) continue;
                        const uint64_t r = (Tp >= prod) ? (Tp - prod) : (prod - Tp);
                        if (r == 0ULL) {
                            const int cqf = idx.in_K(q) ? 0 : (idx.in_S1_fast(q) ? 1 : 2);
                            if (cqf + 1 > sub_max) continue;
                            D2Hit qh[1];
                            int nq = 0;
                            if (cqf <= 1) { qh[0] = D2Hit{q, 0ULL, 0ULL, cqf}; nq = 1; }
                            else if (a_probes_tp < kMax17DAProbes) {
                                ++a_probes_tp;
                                nq = idx.query_cost_le2(q, qh, 1, 2);
                            }
                            if (nq == 0) continue;
                            uint64_t vals[5];
                            int nv = 0;
                            uint64_t drefs[4];
                            int nd = 0;
                            uint64_t s1s[1];
                            int ns1 = 0;
                            drefs[nd++] = v_shift;
                            drefs[nd++] = x;
                            if (qh[0].cost == 0) drefs[nd++] = q;
                            else if (qh[0].cost == 1) { vals[nv++] = q; s1s[ns1++] = q; }
                            else { vals[nv++] = qh[0].d1; vals[nv++] = q; if (qh[0].v_ref) drefs[nd++] = qh[0].v_ref; s1s[ns1++] = qh[0].d1; }
                            vals[nv++] = Tp;
                            vals[nv++] = T;
                            const std::size_t before_sz = pool.size();
                            record_cand_with_cap(vals, nv, drefs, nd, s1s, ns1, 6, cur_max_17d, cap_17d_init);
                            if (pool.size() > before_sz) { ++hits_17d_local; tighten_17d(); }
                            continue;
                        }

                        const int base_ops = (idx.in_K(prod) ? 0 : 1) + 1;
                        const int qr_budget = sub_max - base_ops;
                        if (qr_budget < 0) continue;
                        const int cqf = idx.in_K(q) ? 0 : (idx.in_S1_fast(q) ? 1 : 2);
                        const int crf = idx.in_K(r) ? 0 : (idx.in_S1_fast(r) ? 1 : 2);
                        if (cqf + crf > qr_budget) continue;

                        D2Hit qh[1], rh[1];
                        int nq = 0, nr = 0;
                        const bool q_first = (cqf <= 1) || ((crf >= 2) && (q >= r));
                        if (q_first) {
                            if (cqf <= 1) { qh[0] = D2Hit{q, 0ULL, 0ULL, cqf}; nq = 1; }
                            else if (qr_budget - crf >= 2 && a_probes_tp < kMax17DAProbes) {
                                ++a_probes_tp;
                                nq = idx.query_cost_le2(q, qh, 1, 2);
                            }
                            if (nq == 0) continue;
                            if (crf <= 1) { rh[0] = D2Hit{r, 0ULL, 0ULL, crf}; nr = 1; }
                            else if (qr_budget - qh[0].cost >= 2 && a_probes_tp < kMax17DAProbes) {
                                ++a_probes_tp;
                                nr = idx.query_cost_le2(r, rh, 1, 2);
                            }
                        } else {
                            if (crf <= 1) { rh[0] = D2Hit{r, 0ULL, 0ULL, crf}; nr = 1; }
                            else if (qr_budget - cqf >= 2 && a_probes_tp < kMax17DAProbes) {
                                ++a_probes_tp;
                                nr = idx.query_cost_le2(r, rh, 1, 2);
                            }
                            if (nr == 0) continue;
                            if (cqf <= 1) { qh[0] = D2Hit{q, 0ULL, 0ULL, cqf}; nq = 1; }
                            else if (qr_budget - rh[0].cost >= 2 && a_probes_tp < kMax17DAProbes) {
                                ++a_probes_tp;
                                nq = idx.query_cost_le2(q, qh, 1, 2);
                            }
                        }
                        if (nq == 0 || nr == 0) continue;

                        uint64_t vals[7];
                        int nv = 0;
                        uint64_t drefs[6];
                        int nd = 0;
                        uint64_t s1s[3];
                        int ns1 = 0;
                        drefs[nd++] = v_shift;
                        drefs[nd++] = x;
                        if (qh[0].cost == 0) drefs[nd++] = q;
                        else if (qh[0].cost == 1) { vals[nv++] = q; s1s[ns1++] = q; }
                        else { vals[nv++] = qh[0].d1; vals[nv++] = q; if (qh[0].v_ref) drefs[nd++] = qh[0].v_ref; s1s[ns1++] = qh[0].d1; }
                        if (rh[0].cost == 0) drefs[nd++] = r;
                        else if (rh[0].cost == 1) { vals[nv++] = r; s1s[ns1++] = r; }
                        else { vals[nv++] = rh[0].d1; vals[nv++] = r; if (rh[0].v_ref) drefs[nd++] = rh[0].v_ref; s1s[ns1++] = rh[0].d1; }
                        if (idx.in_K(prod)) drefs[nd++] = prod;
                        vals[nv++] = prod;
                        vals[nv++] = Tp;
                        vals[nv++] = T;
                        const std::size_t before_sz = pool.size();
                        record_cand_with_cap(vals, nv, drefs, nd, s1s, ns1, 6, cur_max_17d, cap_17d_init);
                        if (pool.size() > before_sz) { ++hits_17d_local; tighten_17d(); }
                        if (hits_17d_local >= 4) break;
                    }
                }
            }
        }
    }

    if (static_cast<int>(pool.size()) > opts.max_returned) {
        pool.resize(static_cast<std::size_t>(opts.max_returned));
    }
    return pool;
}

// ============================================================================
// Move 17 (v8) Full-DAG Sweep / Targeted Move Generator
// Runs v7 Move 17A/17B/17C + v8 Move 17B-rev + v8 Move 17D (when enable_v8_d2)
// ============================================================================

inline std::vector<ExactD2Move> find_exact_d2_v8_moves(
    const PuzzleContext& ctx,
    const ClosureDag& dag,
    ExactD2Index& ed2,
    const LivenessTable* liveness,
    FastRng& rng,
    bool enable_v8_d2 = true,
    bool allow_neutral_tie = false,
    int max_nodes_to_probe = 8,
    int dk_max = 6,
    double total_time_cap_ms = 80.0,
    int max_returned = 6,
    ExactD2V8Telemetry* telem = nullptr,
    bool enable_17d_flag = true,
    bool enable_17e_flag = true,
    bool enable_17f_flag = true,
    bool enable_17g_flag = true,
    const std::vector<uint64_t>* extra_tabu_helpers = nullptr) {
    std::vector<ExactD2Move> moves;
    const int N = static_cast<int>(dag.vals.size());
    if (N < 5) return moves;

    using Clock = std::chrono::steady_clock;
    const auto t_all = Clock::now();
    auto rem_ms = [&]() noexcept -> double {
        const double used = std::chrono::duration<double, std::milli>(Clock::now() - t_all).count();
        return total_time_cap_ms - used;
    };

    midtree_detail::DagReachInfo ri;
    ri.build(dag);

    struct NodeCone {
        int node = -1;
        int excl_ops = 0;
        int consumer_cnt = 0;
        bool is_leaf_target = false;
        double score = 0.0;
    };
    std::vector<NodeCone> ranked;
    ranked.reserve(static_cast<std::size_t>(N));
    std::vector<uint8_t> in_E;

    const int min_excl = allow_neutral_tie ? 3 : 4;
    for (int u = 0; u < N; ++u) {
        if (!dag.reached[static_cast<std::size_t>(u)] || dag.is_start[static_cast<std::size_t>(u)]) continue;
        const int freed = midtree_detail::compute_exclusive_cone_mask(dag, {u}, in_E);
        if (freed < min_excl) continue;
        const bool is_tgt = (dag.is_target[static_cast<std::size_t>(u)] != 0);
        const int rc = dag.consumer_count[static_cast<std::size_t>(u)];
        const bool is_leaf = is_tgt && dag.children[static_cast<std::size_t>(u)].empty();
        // Move 17G: boost internal shared hubs (rc >= 2, excl >= 4) so 17F-Wide reaches them!
        const double hub_bonus = (enable_17g_flag && !is_leaf && rc >= 2 && freed >= 4)
                                     ? (0.45 * static_cast<double>(std::min(4, rc)))
                                     : 0.0;
        const double sc = static_cast<double>(freed) * 2.5 +
                          (is_tgt ? 1.0 : 0.6) + hub_bonus +
                          rng.next_double() * 1.6;
        ranked.push_back(NodeCone{u, freed, rc, is_leaf, sc});
    }
    if (ranked.empty()) return moves;

    std::sort(ranked.begin(), ranked.end(), [](const NodeCone& a, const NodeCone& b) {
        return a.score > b.score;
    });

    std::vector<uint64_t> prefix;
    StampedU64Map tabu_map;
    const int probe_lim = std::min<int>(max_nodes_to_probe, static_cast<int>(ranked.size()));

    for (int pi = 0; pi < probe_lim; ++pi) {
        const double left_ms = rem_ms();
        if (left_ms <= 1.0) break;

        const auto& nc = ranked[static_cast<std::size_t>(pi)];
        const int u = nc.node;
        const uint64_t T = dag.vals[static_cast<std::size_t>(u)];
        const int freed = midtree_detail::compute_exclusive_cone_mask(dag, {u}, in_E);
        if (freed < min_excl) continue;

        midtree_detail::extract_safe_prefix(dag, ri, in_E, {u}, prefix);
        if (prefix.size() < 2) continue;

        const std::size_t extra_tabu_n = (extra_tabu_helpers != nullptr) ? extra_tabu_helpers->size() : 0;
        tabu_map.init(static_cast<std::size_t>(freed) + extra_tabu_n + 8);
        for (int i = 0; i < N; ++i) {
            if (in_E[static_cast<std::size_t>(i)] && i != u) {
                tabu_map.insert_or_assign(dag.vals[static_cast<std::size_t>(i)], 1ULL);
            }
        }
        if (extra_tabu_helpers != nullptr) {
            for (uint64_t hv : *extra_tabu_helpers) {
                if (hv != 0ULL && hv != T) tabu_map.insert_or_assign(hv, 1ULL);
            }
        }

        // Band centered around isqrt(T):
        //   - v7 mode (--no-v8-d2): [max(2, sq >> 6), min(T - 1, sq + 1)]
        //   - v8 mode: [max(2, sq >> 6), min(T - 1, sq << 3)] centered at sq (covers both 17B and 17B-rev!)
        const uint64_t sq = isqrt_u64(T);
        const uint64_t band_lo = std::max<uint64_t>(2ULL, sq >> 6);
        uint64_t band_hi = 0ULL;
        uint64_t band_tgt = 0ULL;
        if (T > 2ULL) {
            if (enable_v8_d2) {
                const u128 hi128 = static_cast<u128>(sq) << 3;
                const uint64_t hi_clamped = (hi128 < static_cast<u128>(T - 1ULL))
                                                ? static_cast<uint64_t>(hi128)
                                                : (T - 1ULL);
                band_hi = std::max(band_lo, hi_clamped);
                band_tgt = std::max<uint64_t>(2ULL, sq);
            } else {
                band_hi = std::min<uint64_t>(T - 1ULL, sq + 1ULL);
                band_tgt = 0ULL;
            }
        }

        const bool want_17f_orig = (enable_v8_d2 && enable_17f_flag && freed >= 6 && (nc.is_leaf_target || !enable_17g_flag));
        const bool want_17f_wide = (enable_v8_d2 && enable_17f_flag && enable_17g_flag && freed >= 4 &&
                                    (!nc.is_leaf_target ? (nc.consumer_cnt >= 2 || freed >= 5) : (freed == 4 || freed == 5)));
        const bool want_17f = want_17f_orig || want_17f_wide;
        ed2.build(ctx, prefix, band_lo, band_hi, 16000, band_tgt, want_17f ? T : 0ULL);

        ExactD2V8SearchOptions sopts;
        sopts.max_new_ops = allow_neutral_tie ? std::min(6, freed) : std::min(6, freed - 1);
        if (sopts.max_new_ops < 1) continue;
        sopts.max_new_ops_17d = allow_neutral_tie ? std::min(7, freed) : std::min(7, freed - 1);
        sopts.dk_max = dk_max;
        sopts.max_hits = 8;
        sopts.max_returned = 3;
        sopts.shift_17d_count = 24;
        sopts.div_17e_count = 24;
        sopts.div_17e_s1_count = 32;
        sopts.enable_17a = (sopts.max_new_ops >= 3);
        sopts.enable_17a_div = (sopts.max_new_ops >= 4);
        sopts.enable_17b = (sopts.max_new_ops >= 3 && band_hi >= band_lo);
        sopts.enable_17b_rev = (enable_v8_d2 && sopts.max_new_ops >= 3 && band_hi >= band_lo);
        sopts.enable_17c = (sopts.max_new_ops >= 3);
        // Move 17D triggers on stubborn >=56b cones (bit_length(T) >= 56 <=> T >= 2^55) with excl >= 8!
        sopts.enable_17d = (enable_v8_d2 && enable_17d_flag && freed >= 8 && T >= (1ULL << 55) && sopts.max_new_ops_17d >= 6);
        // Move 17E triggers on excl >= 4 targets with ceiling room for T * b <= value_limit
        sopts.enable_17e = (enable_v8_d2 && enable_17e_flag && freed >= 4 && sopts.max_new_ops >= 4 && T <= (ctx.value_limit >> 1));
        // Move 17G (17E-S1): 1-op exact-div scaling b in S1 on shared/mult & <=55b ind+mix!
        sopts.enable_17e_s1 = (enable_v8_d2 && enable_17g_flag && (enable_17e_flag || T <= (1ULL << 55)) &&
                               freed >= 4 && sopts.max_new_ops >= 3 && T <= (ctx.value_limit >> 1));
        // Move 17F (orig excl>=6 leaf) & Move 17G (17F-Wide: excl 4..5 leaf + internal rc>=2 hubs)
        sopts.enable_17f = (want_17f_orig && sopts.max_new_ops >= 5) ||
                           (want_17f_wide && sopts.max_new_ops >= 3);
        sopts.is_17f_wide = want_17f_wide && !want_17f_orig;
        const int rem_nodes = std::max(1, probe_lim - pi);
        sopts.time_cap_ms = std::min(left_ms - 0.5, std::max(6.0, left_ms / static_cast<double>(rem_nodes) * 1.4));

        auto cands = search_exact_d2_v8_single(
            ed2, T, sopts, liveness, nc.is_leaf_target, &tabu_map, telem, &rng);

        for (const auto& c : cands) {
            const int added_ops = c.cost();
            if (added_ops > freed) continue;
            if (!allow_neutral_tie && added_ops >= freed) continue;

            std::vector<uint64_t> cand_V;
            cand_V.reserve(static_cast<std::size_t>(N - freed + added_ops + 2));
            for (int i = 0; i < N; ++i) {
                if (!dag.reached[static_cast<std::size_t>(i)]) continue;
                if (dag.is_start[static_cast<std::size_t>(i)] || !in_E[static_cast<std::size_t>(i)]) {
                    cand_V.push_back(dag.vals[static_cast<std::size_t>(i)]);
                }
            }
            for (uint64_t v : c.added) cand_V.push_back(v);
            std::sort(cand_V.begin(), cand_V.end());
            cand_V.erase(std::unique(cand_V.begin(), cand_V.end()), cand_V.end());

            moves.push_back(ExactD2Move{
                std::move(cand_V), T, freed, added_ops, c.liveness_score, c.kind
            });
        }

        bool found_strong = false;
        for (const auto& mv : moves) {
            if (mv.net_saving() >= 2) {
                found_strong = true;
                break;
            }
        }
        if (found_strong && static_cast<int>(moves.size()) >= 3) break;
    }

    std::sort(moves.begin(), moves.end(), [](const ExactD2Move& a, const ExactD2Move& b) {
        if (a.net_saving() != b.net_saving()) return a.net_saving() > b.net_saving();
        if (a.liveness_score != b.liveness_score) return a.liveness_score < b.liveness_score;
        return a.added_ops < b.added_ops;
    });
    if (static_cast<int>(moves.size()) > max_returned) {
        moves.resize(static_cast<std::size_t>(max_returned));
    }
    return moves;
}

// ============================================================================
// Move 18: 2-Target Joint Continued-Fraction / Shared-Hub Exact-D2 Rebuild
//
// Rips pair (T_u, T_v), generates CF convergents & semi-convergents (q_u, q_v)
// with 1 <= q_u, q_v <= 2^24, H = min(T_u/q_u, T_v/q_v) (+ H+1, H_mid if safe),
// checks q_u, q_v, r_u, r_v in K U S1 U D2_exact(V_rem), and synthesizes the
// reduced 25-42b shared hub H via K / S1 / D2_exact / 17A / 17B / 17B-rev / 17C!
// ============================================================================

namespace move18_detail {

struct CfRatio {
    uint64_t qu = 0ULL;
    uint64_t qv = 0ULL;
};

// Generate exact continued-fraction convergents & log/tail semi-convergents for (T_u, T_v)
// satisfying 1 <= q_u, q_v <= max_q and q_u + q_v >= 3.
inline std::vector<CfRatio> generate_cf_ratios(
    uint64_t Tu,
    uint64_t Tv,
    uint64_t max_q = (1ULL << 24),
    std::size_t max_out = 96) {
    std::vector<CfRatio> out;
    if (Tu == 0ULL || Tv == 0ULL || Tu == Tv) return out;
    const bool swapped = (Tu < Tv);
    uint64_t a = swapped ? Tv : Tu;
    uint64_t b = swapped ? Tu : Tv;
    if (a / b > max_q) return out;

    out.reserve(max_out);
    auto push_ratio = [&](u128 p, u128 q) {
        if (out.size() >= max_out) return;
        if (p < 1 || q < 1 || p > max_q || q > max_q) return;
        if (p + q < 3) return;
        const uint64_t qu = static_cast<uint64_t>(swapped ? q : p);
        const uint64_t qv = static_cast<uint64_t>(swapped ? p : q);
        if (!out.empty() && out.back().qu == qu && out.back().qv == qv) return;
        out.push_back(CfRatio{qu, qv});
    };

    u128 p_prev2 = 0, p_prev1 = 1;
    u128 q_prev2 = 1, q_prev1 = 0;

    for (int step = 0; step < 96 && b > 0ULL && out.size() < max_out; ++step) {
        const uint64_t ak = a / b;
        const uint64_t rem = a % b;

        // Semi-convergents for step >= 1 when ak >= 2 (smoothly spans bit-scales!)
        if (step >= 1 && ak >= 2ULL && p_prev1 <= max_q) {
            uint64_t ms[32];
            int nm = 0;
            auto add_m = [&](uint64_t m) {
                if (m < 1ULL || m >= ak || nm >= 32) return;
                for (int i = 0; i < nm; ++i) {
                    if (ms[i] == m) return;
                }
                ms[nm++] = m;
            };
            add_m(1ULL);
            add_m(2ULL);
            add_m(3ULL);
            for (uint64_t m = 4ULL; m < ak && nm < 24; m <<= 1) {
                add_m(m);
                if (m + (m >> 1) < ak) add_m(m + (m >> 1));
            }
            add_m(ak >> 1);
            if (ak >= 3ULL) add_m(ak - 2ULL);
            add_m(ak - 1ULL);
            std::sort(ms, ms + nm);

            for (int i = 0; i < nm; ++i) {
                const u128 ps = p_prev2 + static_cast<u128>(ms[i]) * p_prev1;
                const u128 qs = q_prev2 + static_cast<u128>(ms[i]) * q_prev1;
                if (ps > max_q || qs > max_q) break;
                push_ratio(ps, qs);
            }
        }

        const u128 pk = p_prev2 + static_cast<u128>(ak) * p_prev1;
        const u128 qk = q_prev2 + static_cast<u128>(ak) * q_prev1;
        if (pk > max_q || qk > max_q) break;
        push_ratio(pk, qk);

        p_prev2 = p_prev1;
        p_prev1 = pk;
        q_prev2 = q_prev1;
        q_prev1 = qk;
        a = b;
        b = rem;
    }

    return out;
}

}  // namespace move18_detail

struct Move18Candidate {
    std::vector<uint64_t> added;
    uint64_t hub_val = 0ULL;
    uint64_t q_u = 0ULL;
    uint64_t q_v = 0ULL;
    int liveness_score = 0;
    int cost() const noexcept { return static_cast<int>(added.size()); }
};

// Direct 2-target CF shared-hub Exact-D2 search on a prebuilt ExactD2Index `ed2`.
inline std::vector<Move18Candidate> search_move18_cf_pair(
    const ExactD2Index& ed2,
    uint64_t Tu,
    uint64_t Tv,
    int max_total_ops,
    const LivenessTable* liveness = nullptr,
    const StampedU64Map* tabu_helpers = nullptr,
    int tie_ops_cap = -1,
    double time_cap_ms = 20.0,
    int max_returned = 3,
    ExactD2V8Telemetry* telem = nullptr) {
    std::vector<Move18Candidate> results;
    const uint64_t L = ed2.value_limit;
    if (Tu < 2ULL || Tv < 2ULL || Tu == Tv || Tu > L || Tv > L || max_total_ops < 4) return results;

    using Clock = std::chrono::steady_clock;
    const auto t_start = Clock::now();
    const double cap_ms = std::max(1.0, time_cap_ms);
    auto rem_ms = [&]() noexcept -> double {
        return cap_ms - std::chrono::duration<double, std::milli>(Clock::now() - t_start).count();
    };

    const auto ratios = move18_detail::generate_cf_ratios(Tu, Tv, 1ULL << 24, 96);
    if (ratios.empty()) return results;

    struct HubSpec {
        uint64_t H = 0ULL;
        uint64_t qu = 0ULL;
        uint64_t qv = 0ULL;
        uint64_t prod_u = 0ULL;
        uint64_t prod_v = 0ULL;
        uint64_t ru = 0ULL;
        uint64_t rv = 0ULL;
        int wrapper_cost = 0;
        int h_budget = 0;
        std::vector<uint64_t> aux_added;
        std::vector<uint64_t> aux_drefs;
        std::vector<uint64_t> aux_s1s;
    };

    std::vector<HubSpec> hubs;
    hubs.reserve(24);

    int aux_d2_probes = 0;
    constexpr int kMaxAuxD2Probes = 420;

    for (std::size_t ri = 0; ri < ratios.size(); ++ri) {
        if ((ri & 7U) == 7U && rem_ms() <= 1.5) break;
        const uint64_t qu = ratios[ri].qu;
        const uint64_t qv = ratios[ri].qv;
        const uint64_t hu = Tu / qu;
        const uint64_t hv = Tv / qv;
        const uint64_t h_lo = std::min(hu, hv);
        const uint64_t h_hi = std::max(hu, hv);
        if (h_lo < 2ULL) continue;

        uint64_t h_cands[3];
        int nh = 0;
        auto add_h = [&](uint64_t hc) {
            if (hc < 2ULL || hc > L) return;
            if (static_cast<u128>(qu) * static_cast<u128>(hc) > L) return;
            if (static_cast<u128>(qv) * static_cast<u128>(hc) > L) return;
            for (int i = 0; i < nh; ++i) {
                if (h_cands[i] == hc) return;
            }
            h_cands[nh++] = hc;
        };
        add_h(h_lo);
        if (h_lo < L) add_h(h_lo + 1ULL);
        if (h_hi > h_lo + 1ULL) add_h(h_lo + ((h_hi - h_lo) >> 1));

        for (int hi = 0; hi < nh; ++hi) {
            const uint64_t H = h_cands[hi];
            const uint64_t prod_u = qu * H;
            const uint64_t prod_v = qv * H;
            const uint64_t ru = (Tu >= prod_u) ? (Tu - prod_u) : (prod_u - Tu);
            const uint64_t rv = (Tv >= prod_v) ? (Tv - prod_v) : (prod_v - Tv);

            // Structural ops (distinct non-K, non-H nodes among {prod_u, prod_v, Tu, Tv})
            const bool need_Tu = (H != Tu && !ed2.in_K(Tu));
            const bool need_Tv = (H != Tv && !ed2.in_K(Tv));
            const bool need_pu = (qu >= 2ULL && ru > 0ULL && prod_u != H &&
                                  prod_u != Tu && prod_u != Tv && !ed2.in_K(prod_u));
            const bool need_pv = (qv >= 2ULL && rv > 0ULL && prod_v != H &&
                                  prod_v != Tu && prod_v != Tv && prod_v != prod_u && !ed2.in_K(prod_v));
            const int ops_struct = (need_Tu ? 1 : 0) + (need_Tv ? 1 : 0) +
                                   (need_pu ? 1 : 0) + (need_pv ? 1 : 0);

            // Distinct required auxiliary operands from {qu (if >= 3), qv (if >= 3), ru, rv}
            // Note: q == 2 can be computed as H + H (self-add, 0 ops for q == 2!)
            uint64_t aux[4];
            int n_aux = 0;
            auto add_aux = [&](uint64_t v) {
                if (v == 0ULL) return;
                for (int i = 0; i < n_aux; ++i) {
                    if (aux[i] == v) return;
                }
                aux[n_aux++] = v;
            };
            if (qu >= 3ULL) add_aux(qu);
            if (qv >= 3ULL) add_aux(qv);
            if (ru > 0ULL) add_aux(ru);
            if (rv > 0ULL) add_aux(rv);

            int aux_fc[4] = {0, 0, 0, 0};
            int aux_fast_sum = 0;
            for (int i = 0; i < n_aux; ++i) {
                aux_fc[i] = ed2.in_K(aux[i]) ? 0 : (ed2.in_S1_fast(aux[i]) ? 1 : 2);
                aux_fast_sum += aux_fc[i];
            }
            const int h_fast = ed2.in_K(H) ? 0 : (ed2.in_S1_fast(H) ? 1 : 2);
            if (aux_fast_sum + ops_struct + h_fast > max_total_ops) continue;

            // Check largest / sparsest D2 aux operands FIRST for instant reject!
            int ord[4] = {0, 1, 2, 3};
            for (int i = 0; i < n_aux; ++i) {
                for (int j = i + 1; j < n_aux; ++j) {
                    if (aux_fc[ord[j]] > aux_fc[ord[i]] ||
                        (aux_fc[ord[j]] == aux_fc[ord[i]] && aux[ord[j]] > aux[ord[i]])) {
                        std::swap(ord[i], ord[j]);
                    }
                }
            }

            D2Hit aux_hits[4];
            bool all_ok = true;
            for (int oi = 0; oi < n_aux; ++oi) {
                const int idx_a = ord[oi];
                if (aux_fc[idx_a] <= 1) {
                    aux_hits[idx_a] = D2Hit{aux[idx_a], 0ULL, 0ULL, aux_fc[idx_a]};
                } else {
                    if (aux_d2_probes >= kMaxAuxD2Probes) {
                        all_ok = false;
                        break;
                    }
                    ++aux_d2_probes;
                    D2Hit hh[1];
                    if (ed2.query_cost_le2(aux[idx_a], hh, 1, 2) == 0) {
                        all_ok = false;
                        break;
                    }
                    aux_hits[idx_a] = hh[0];
                }
            }
            if (!all_ok) continue;

            // Exact deduplicated aux_added cost
            std::vector<uint64_t> aux_added;
            std::vector<uint64_t> aux_drefs;
            std::vector<uint64_t> aux_s1s;
            aux_added.reserve(8);
            auto push_u = [](std::vector<uint64_t>& vec, uint64_t v) {
                if (v == 0ULL) return;
                for (uint64_t e : vec) if (e == v) return;
                vec.push_back(v);
            };
            for (int i = 0; i < n_aux; ++i) {
                const auto& ah = aux_hits[i];
                if (ah.cost == 0) {
                    push_u(aux_drefs, ah.val);
                } else if (ah.cost == 1) {
                    push_u(aux_added, ah.val);
                    push_u(aux_s1s, ah.val);
                } else {
                    push_u(aux_added, ah.d1);
                    push_u(aux_added, ah.val);
                    if (ah.v_ref != 0ULL) push_u(aux_drefs, ah.v_ref);
                    push_u(aux_s1s, ah.d1);
                }
            }

            const int wrapper_cost = static_cast<int>(aux_added.size()) + ops_struct;
            const int h_budget = max_total_ops - wrapper_cost;
            if (h_budget < 0 || (h_budget == 0 && !ed2.in_K(H))) continue;

            hubs.push_back(HubSpec{
                H, qu, qv, prod_u, prod_v, ru, rv, wrapper_cost, h_budget,
                std::move(aux_added), std::move(aux_drefs), std::move(aux_s1s)
            });
        }
    }

    if (hubs.empty()) return results;

    // Rank surviving hubs by (h_budget DESC, H ASC) and deduplicate identical H
    std::sort(hubs.begin(), hubs.end(), [](const HubSpec& a, const HubSpec& b) {
        if (a.h_budget != b.h_budget) return a.h_budget > b.h_budget;
        return a.H < b.H;
    });
    std::vector<HubSpec> uniq_hubs;
    uniq_hubs.reserve(10);
    for (auto& hs : hubs) {
        bool dup = false;
        for (const auto& u : uniq_hubs) {
            if (u.H == hs.H) {
                dup = true;
                break;
            }
        }
        if (!dup) {
            uniq_hubs.push_back(std::move(hs));
            if (uniq_hubs.size() >= 10) break;
        }
    }

    int cur_best_total = max_total_ops + 1;
    int cur_best_cnt = 0;

    auto record_m18 = [&](const HubSpec& hs, const std::vector<uint64_t>& h_added, int h_lscore) {
        std::vector<uint64_t> added;
        added.reserve(h_added.size() + hs.aux_added.size() + 4);
        auto add_v = [&](uint64_t v) {
            if (v == 0ULL || v > L || ed2.in_K(v)) return;
            for (uint64_t e : added) if (e == v) return;
            added.push_back(v);
        };
        for (uint64_t v : h_added) add_v(v);
        for (uint64_t v : hs.aux_added) add_v(v);
        if (hs.qu >= 2ULL && hs.ru > 0ULL) add_v(hs.prod_u);
        if (hs.qv >= 2ULL && hs.rv > 0ULL) add_v(hs.prod_v);
        add_v(Tu);
        add_v(Tv);

        const int tot = static_cast<int>(added.size());
        if (tot <= 0 || tot > max_total_ops) return;
        if (cur_best_cnt >= 2 && tot > cur_best_total) return;

        if (tabu_helpers != nullptr && tie_ops_cap > 0 && tot == tie_ops_cap) {
            bool any_fresh = false;
            for (uint64_t v : added) {
                if (v != Tu && v != Tv && !tabu_helpers->contains(v)) {
                    any_fresh = true;
                    break;
                }
            }
            if (!any_fresh) return;
        }

        // Deduplicate by canonical sorted value set
        std::vector<uint64_t> sig = added;
        std::sort(sig.begin(), sig.end());
        for (const auto& ex : results) {
            if (ex.added.size() == sig.size()) {
                std::vector<uint64_t> esig = ex.added;
                std::sort(esig.begin(), esig.end());
                if (esig == sig) return;
            }
        }

        int lscore = h_lscore;
        if (liveness != nullptr && liveness->valid) {
            std::vector<uint64_t> refs = hs.aux_drefs;
            for (uint64_t s1 : hs.aux_s1s) {
                ed2.append_s1_parents(s1, liveness, Tu, true, refs);
            }
            std::sort(refs.begin(), refs.end());
            refs.erase(std::unique(refs.begin(), refs.end()), refs.end());
            lscore += liveness->score_refs(refs, Tu, true);
        }

        if (telem != nullptr) ++telem->move18_hits;

        if (tot < cur_best_total) {
            cur_best_total = tot;
            cur_best_cnt = 1;
        } else if (tot == cur_best_total) {
            ++cur_best_cnt;
        }

        results.push_back(Move18Candidate{std::move(added), hs.H, hs.qu, hs.qv, lscore});
        std::sort(results.begin(), results.end(), [](const Move18Candidate& a, const Move18Candidate& b) {
            if (a.cost() != b.cost()) return a.cost() < b.cost();
            return a.liveness_score < b.liveness_score;
        });
        if (static_cast<int>(results.size()) > std::max(max_returned, 4)) {
            results.resize(static_cast<std::size_t>(std::max(max_returned, 4)));
        }
    };

    // Synthesize H for each top surviving HubSpec!
    for (std::size_t hi = 0; hi < uniq_hubs.size(); ++hi) {
        const double left = rem_ms();
        if (left <= 0.5) break;
        const auto& hs = uniq_hubs[hi];
        const int eff_max_total = (cur_best_cnt >= 2) ? std::min(max_total_ops, cur_best_total) : max_total_ops;
        const int h_bud = eff_max_total - hs.wrapper_cost;
        if (h_bud < 0) continue;

        if (ed2.in_K(hs.H)) {
            std::vector<uint64_t> empty_h;
            record_m18(hs, empty_h, 0);
            continue;
        }
        if (h_bud == 0) continue;

        // Fast exact cost <= 2 check on H
        D2Hit hh[2];
        const int nh = ed2.query_cost_le2(hs.H, hh, 2, std::min(2, h_bud));
        if (nh > 0) {
            for (int k = 0; k < nh; ++k) {
                std::vector<uint64_t> h_added;
                if (hh[k].cost == 1) {
                    h_added = {hs.H};
                } else if (hh[k].cost == 2) {
                    h_added = {hh[k].d1, hs.H};
                }
                record_m18(hs, h_added, 0);
            }
            continue;
        }
        if (h_bud < 3) continue;

        // Synthesize reduced 25-42b hub H using fast 17C / 17B / 17B-rev / 17A!
        ExactD2V8SearchOptions hopts;
        hopts.max_new_ops = std::min(6, h_bud);
        hopts.dk_max = 3;
        hopts.max_hits = 4;
        hopts.max_returned = 2;
        hopts.enable_17a = true;
        hopts.enable_17a_div = (hopts.max_new_ops >= 4);
        hopts.enable_17b = !ed2.S1_band.empty();
        hopts.enable_17b_rev = !ed2.S1_band.empty();
        hopts.enable_17c = true;
        hopts.enable_17d = false;
        const int rem_h = std::max(1, static_cast<int>(uniq_hubs.size() - hi));
        hopts.time_cap_ms = std::min(left - 0.2, std::max(1.5, left / static_cast<double>(rem_h) * 1.4));

        auto hcands = search_exact_d2_v8_single(ed2, hs.H, hopts, liveness, false, nullptr, nullptr, nullptr);
        for (const auto& hc : hcands) {
            record_m18(hs, hc.added, hc.liveness_score);
        }
    }

    if (static_cast<int>(results.size()) > max_returned) {
        results.resize(static_cast<std::size_t>(max_returned));
    }
    return results;
}

inline std::vector<ExactD2Move> find_move18_cf_d2_moves(
    const PuzzleContext& ctx,
    const ClosureDag& dag,
    ExactD2Index& ed2,
    const LivenessTable* liveness,
    FastRng& rng,
    bool allow_neutral_tie = false,
    int max_pairs_to_probe = 3,
    double total_time_cap_ms = 50.0,
    int max_returned = 4,
    ExactD2V8Telemetry* telem = nullptr) {
    std::vector<ExactD2Move> moves;
    const int N = static_cast<int>(dag.vals.size());
    if (N < 6 || ctx.missing_targets.size() < 2) return moves;

    using Clock = std::chrono::steady_clock;
    const auto t_all = Clock::now();
    auto rem_ms = [&]() noexcept -> double {
        return total_time_cap_ms - std::chrono::duration<double, std::milli>(Clock::now() - t_all).count();
    };

    midtree_detail::DagReachInfo ri;
    ri.build(dag);

    std::vector<uint8_t> in_E;
    struct TgtInfo {
        int node = -1;
        uint64_t val = 0ULL;
        int excl = 0;
    };
    std::vector<TgtInfo> tgts;
    tgts.reserve(ctx.missing_targets.size());
    for (int u = 0; u < N; ++u) {
        if (!dag.reached[static_cast<std::size_t>(u)] ||
            dag.is_start[static_cast<std::size_t>(u)] ||
            !dag.is_target[static_cast<std::size_t>(u)]) {
            continue;
        }
        const uint64_t tv = dag.vals[static_cast<std::size_t>(u)];
        if (tv < 1024ULL) continue;
        const int ex = midtree_detail::compute_exclusive_cone_mask(dag, {u}, in_E);
        if (ex >= 3) tgts.push_back(TgtInfo{u, tv, ex});
    }
    if (tgts.size() < 2) return moves;

    std::sort(tgts.begin(), tgts.end(), [](const TgtInfo& a, const TgtInfo& b) {
        if (a.excl != b.excl) return a.excl > b.excl;
        return a.val > b.val;
    });
    if (tgts.size() > 18) tgts.resize(18);

    struct PairPick {
        int u = -1;
        int v = -1;
        uint64_t Tu = 0ULL;
        uint64_t Tv = 0ULL;
        int freed_pair = 0;
        double score = 0.0;
    };
    std::vector<PairPick> pairs;
    pairs.reserve(tgts.size() * tgts.size() / 2);
    const int min_pair_excl = allow_neutral_tie ? 7 : 8;

    for (std::size_t i = 0; i < tgts.size(); ++i) {
        for (std::size_t j = i + 1; j < tgts.size(); ++j) {
            const int u = tgts[i].node;
            const int v = tgts[j].node;
            if (ri.desc_bits[static_cast<std::size_t>(u)].test(v) ||
                ri.desc_bits[static_cast<std::size_t>(v)].test(u)) {
                continue;
            }
            const uint64_t Tu = tgts[i].val;
            const uint64_t Tv = tgts[j].val;
            const uint64_t T_big = std::max(Tu, Tv);
            const uint64_t T_small = std::min(Tu, Tv);
            if ((T_big / T_small) > (1ULL << 23)) continue;

            const int freed = midtree_detail::compute_exclusive_cone_mask(dag, {u, v}, in_E);
            if (freed < min_pair_excl) continue;
            const int shared_bonus = std::max(0, freed - tgts[i].excl - tgts[j].excl);
            const double sc = static_cast<double>(freed) * 2.5 +
                              static_cast<double>(shared_bonus) * 1.5 +
                              rng.next_double() * 3.0;
            pairs.push_back(PairPick{u, v, Tu, Tv, freed, sc});
        }
    }
    if (pairs.empty()) return moves;

    std::sort(pairs.begin(), pairs.end(), [](const PairPick& a, const PairPick& b) {
        return a.score > b.score;
    });

    std::vector<uint64_t> prefix;
    StampedU64Map tabu_map;
    const int probe_lim = std::min<int>(max_pairs_to_probe, static_cast<int>(pairs.size()));

    for (int pi = 0; pi < probe_lim; ++pi) {
        const double left = rem_ms();
        if (left <= 1.5) break;

        const auto& pp = pairs[static_cast<std::size_t>(pi)];
        const int freed = midtree_detail::compute_exclusive_cone_mask(dag, {pp.u, pp.v}, in_E);
        if (freed < min_pair_excl) continue;

        midtree_detail::extract_safe_prefix(dag, ri, in_E, {pp.u, pp.v}, prefix);
        if (prefix.size() < 2) continue;

        if (telem != nullptr) ++telem->move18_cf_pairs;

        tabu_map.init(static_cast<std::size_t>(freed) + 8);
        for (int i = 0; i < N; ++i) {
            if (in_E[static_cast<std::size_t>(i)] && i != pp.u && i != pp.v) {
                tabu_map.insert_or_assign(dag.vals[static_cast<std::size_t>(i)], 1ULL);
            }
        }

        // Hub-oriented S1_band around expected isqrt(H) for 25-42b shared hubs
        const uint64_t T_big = std::max(pp.Tu, pp.Tv);
        const uint64_t sq_big = isqrt_u64(T_big);
        const uint64_t h_band_lo = std::max<uint64_t>(2ULL, sq_big >> 10);
        const uint64_t h_band_hi = std::max(h_band_lo, std::min<uint64_t>(T_big - 1ULL, sq_big >> 1));
        const uint64_t h_band_tgt = std::max<uint64_t>(2ULL, sq_big >> 5);
        ed2.build(ctx, prefix, h_band_lo, h_band_hi, 12000, h_band_tgt);

        const int max_total_ops = allow_neutral_tie ? freed : (freed - 1);
        const int rem_pairs = std::max(1, probe_lim - pi);
        const double pair_cap_ms = std::min(left - 0.5, std::max(5.0, left / static_cast<double>(rem_pairs) * 1.4));

        auto cands = search_move18_cf_pair(
            ed2, pp.Tu, pp.Tv, max_total_ops, liveness, &tabu_map,
            allow_neutral_tie ? freed : -1, pair_cap_ms, 2, telem);

        for (const auto& c : cands) {
            const int added_ops = c.cost();
            if (added_ops > freed) continue;
            if (!allow_neutral_tie && added_ops >= freed) continue;

            std::vector<uint64_t> cand_V;
            cand_V.reserve(static_cast<std::size_t>(N - freed + added_ops + 2));
            for (int i = 0; i < N; ++i) {
                if (!dag.reached[static_cast<std::size_t>(i)]) continue;
                if (dag.is_start[static_cast<std::size_t>(i)] || !in_E[static_cast<std::size_t>(i)]) {
                    cand_V.push_back(dag.vals[static_cast<std::size_t>(i)]);
                }
            }
            for (uint64_t v : c.added) cand_V.push_back(v);
            std::sort(cand_V.begin(), cand_V.end());
            cand_V.erase(std::unique(cand_V.begin(), cand_V.end()), cand_V.end());

            moves.push_back(ExactD2Move{
                std::move(cand_V), pp.Tu, freed, added_ops, c.liveness_score, 7
            });
        }

        bool found_strong = false;
        for (const auto& mv : moves) {
            if (mv.net_saving() >= 2) {
                found_strong = true;
                break;
            }
        }
        if (found_strong && static_cast<int>(moves.size()) >= 2) break;
    }

    std::sort(moves.begin(), moves.end(), [](const ExactD2Move& a, const ExactD2Move& b) {
        if (a.net_saving() != b.net_saving()) return a.net_saving() > b.net_saving();
        if (a.liveness_score != b.liveness_score) return a.liveness_score < b.liveness_score;
        return a.added_ops < b.added_ops;
    });
    if (static_cast<int>(moves.size()) > max_returned) {
        moves.resize(static_cast<std::size_t>(max_returned));
    }
    return moves;
}

}  // namespace triwalk
