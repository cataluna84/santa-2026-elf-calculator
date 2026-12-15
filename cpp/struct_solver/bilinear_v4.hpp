#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "math_utils.hpp"
#include "value_pool.hpp"
#include "steiner_mult.hpp"
#include "bank_beam.hpp"
#include "rational_hub_v3.hpp"
#include "offset_compress_v4.hpp"
#include "multi_hub_v4.hpp"

namespace struct_solver {

// ============================================================================
// StructSolver v4 — Component 1B: Bilinear Atom-Basis Discovery & Synthesis
// Recovers 10-21 bit multiplicative basis atoms A = {a_1, ..., a_k} hidden
// behind additive noise (T_i = q_i * a_u * a_v + r_i) via pairwise continued-
// fraction convergents (p, q <= 1.2e6), near-squares, scale-invariant
// log-likelihood MDL scoring, primitive reduction, and 2-pass cofactor
// propagation — reducing 35-42 bit hubs from ~15 ops each down to 1 op each!
// ============================================================================

struct BilinearAtomV4 {
    u64 val = 0;
    double score = 0.0;
    int hits = 0;
};

struct BilinearScoreRes {
    double score = 0.0;
    int hits = 0;
};

inline BilinearScoreRes score_bilinear_atom_v4(u64 A,
                                               const std::vector<u64>& T_sorted,
                                               const std::vector<u64>* hubs_opt = nullptr) {
    BilinearScoreRes res;
    if (A < 1000ULL || A > 2500000ULL) return res;
    const double dA = static_cast<double>(A);
    double score = 0.0;
    int hits = 0;
    for (u64 t : T_sorted) {
        if (t < A * 8ULL) continue;
        u64 q = (t + A / 2ULL) / A;
        u64 prod = q * A;
        u64 r = (t >= prod) ? (t - prod) : (prod - t);
        if (r > 50000ULL) continue;
        double bits = std::log2(dA / (2.0 * static_cast<double>(r) + 1.0));
        if (bits >= 3.8) {
            ++hits;
            score += (bits - 2.8);
        }
    }
    int hub_hits = 0;
    if (hubs_opt) {
        for (u64 h : *hubs_opt) {
            if (h < A * 4ULL) continue;
            u64 q = (h + A / 2ULL) / A;
            u64 prod = q * A;
            u64 r = (h >= prod) ? (h - prod) : (prod - h);
            if (r > 50000ULL) continue;
            double bits = std::log2(dA / (2.0 * static_cast<double>(r) + 1.0));
            if (bits >= 4.2) {
                ++hub_hits;
                score += 1.35 * (bits - 2.8);
            }
        }
    }
    if (hits + hub_hits < 3) return res;
    res.score = score - 0.15 * std::log2(dA);
    res.hits = hits + hub_hits;
    return res;
}

inline void collect_cf_bilinear_cands_v4(u64 a,
                                         u64 b,
                                         std::unordered_set<u64>& cands,
                                         u64 max_pq = 1200000ULL) {
    if (a < 10000000ULL || b < 10000000ULL) return;
    u64 p0 = 0, p1 = 1;
    u64 q0 = 1, q1 = 0;
    u64 x = a, y = b;
    static constexpr u64 kDivs[] = {2, 3, 4, 5, 6, 8, 10, 12, 16};
    while (y > 0) {
        u64 k = x / y;
        u128 p2_128 = static_cast<u128>(k) * p1 + p0;
        u128 q2_128 = static_cast<u128>(k) * q1 + q0;
        if (p2_128 > max_pq || q2_128 > max_pq) break;
        u64 p = static_cast<u64>(p2_128);
        u64 q = static_cast<u64>(q2_128);
        if (p >= 200ULL && q >= 200ULL) {
            u64 A = (a + p / 2ULL) / p;
            if (A >= 1000ULL) {
                u128 ap = static_cast<u128>(A) * p;
                u128 aq = static_cast<u128>(A) * q;
                u64 r1 = (static_cast<u128>(a) >= ap)
                             ? static_cast<u64>(static_cast<u128>(a) - ap)
                             : static_cast<u64>(ap - static_cast<u128>(a));
                u64 r2 = (static_cast<u128>(b) >= aq)
                             ? static_cast<u64>(static_cast<u128>(b) - aq)
                             : static_cast<u64>(aq - static_cast<u128>(b));
                if (r1 <= 40000ULL && r2 <= 40000ULL &&
                    r1 * 8ULL < std::min(p, A) && r2 * 8ULL < std::min(q, A)) {
                    auto add_cand = [&](u64 v) {
                        if (v >= 1000ULL && v <= 2500000ULL) cands.insert(v);
                    };
                    add_cand(A);
                    add_cand(p);
                    add_cand(q);
                    for (u64 d : kDivs) {
                        if (A % d == 0) add_cand(A / d);
                        if (p % d == 0) add_cand(p / d);
                        if (q % d == 0) add_cand(q / d);
                    }
                    for (u64 m : {2ULL, 3ULL, 4ULL}) {
                        add_cand(p * m);
                        add_cand(q * m);
                    }
                }
            }
        }
        p0 = p1; p1 = p;
        q0 = q1; q1 = q;
        u64 rem = x - k * y;
        x = y;
        y = rem;
    }
}

inline std::vector<BilinearAtomV4> discover_bilinear_atoms_v4(const std::vector<u64>& targets,
                                                              const std::vector<MdlHub>& extra_hubs,
                                                              const std::vector<u64>& v4_hubs = {},
                                                              int max_atoms = 12) {
    std::vector<u64> T = targets;
    std::sort(T.begin(), T.end());
    T.erase(std::unique(T.begin(), T.end()), T.end());
    const size_t n = T.size();
    if (n < 4) return {};

    std::unordered_set<u64> cands;
    cands.reserve(4096);

    // 1. Near-squares isqrt(T / q) for small q
    static constexpr u64 kSqQ[] = {1, 2, 3, 4, 5, 6, 8, 9, 10, 12, 16, 18, 20, 24, 32, 40};
    auto add_sq_cands = [&](u64 v) {
        if (v < 10000000ULL) return;
        for (u64 q : kSqQ) {
            u64 base = v / q;
            u64 s = isqrt_u64(base);
            for (u64 sc = s; sc <= s + 1ULL; ++sc) {
                if (sc < 1000ULL || sc > 2500000ULL) continue;
                u128 prod = static_cast<u128>(q) * sc * sc;
                u64 diff = (static_cast<u128>(v) >= prod)
                               ? static_cast<u64>(static_cast<u128>(v) - prod)
                               : static_cast<u64>(prod - static_cast<u128>(v));
                if (diff <= 50000ULL && diff * 16ULL < sc) {
                    cands.insert(sc);
                }
            }
        }
    };
    for (u64 t : T) add_sq_cands(t);
    for (size_t hi = 0; hi < std::min<size_t>(extra_hubs.size(), 16); ++hi) {
        add_sq_cands(extra_hubs[hi].d);
    }

    // 2. All-pairs CF convergents on targets (capped at 40 targets -> <= 780 pairs, <2ms)
    size_t step_n = std::min<size_t>(n, 42);
    for (size_t i = 0; i < step_n; ++i) {
        for (size_t j = i + 1; j < step_n; ++j) {
            collect_cf_bilinear_cands_v4(T[i], T[j], cands, 1200000ULL);
            u64 g = std::gcd(T[i], T[j]);
            if (g >= 1000ULL && g <= 2500000ULL) cands.insert(g);
        }
    }
    // Collect deduplicated multiplier-free hubs (v4_hubs + extra_hubs)
    std::vector<u64> all_hubs;
    {
        std::unordered_set<u64> seen_h;
        for (u64 h : v4_hubs) {
            if (h >= 10000000ULL && seen_h.insert(h).second) all_hubs.push_back(h);
        }
        for (size_t hi = 0; hi < std::min<size_t>(extra_hubs.size(), 16); ++hi) {
            u64 h = extra_hubs[hi].d;
            if (h >= 10000000ULL && seen_h.insert(h).second) all_hubs.push_back(h);
        }
        if (all_hubs.size() > 20) all_hubs.resize(20);
        for (u64 h : all_hubs) add_sq_cands(h);
        for (size_t i = 0; i < all_hubs.size(); ++i) {
            for (size_t j = i + 1; j < all_hubs.size(); ++j) {
                u64 ha = all_hubs[i], hb = all_hubs[j];
                if (ha > hb) std::swap(ha, hb);
                collect_cf_bilinear_cands_v4(ha, hb, cands, 1200000ULL);
                u64 g = std::gcd(ha, hb);
                if (g >= 1000ULL && g <= 2500000ULL) cands.insert(g);
                // Check small shifts on hubs (e.g. H_a +- d exact GCD!)
                for (int d = -8; d <= 8; ++d) {
                    if (d == 0) continue;
                    u64 ha2 = (d > 0) ? (ha + static_cast<u64>(d)) : (ha > static_cast<u64>(-d) ? ha - static_cast<u64>(-d) : 0ULL);
                    if (ha2 > 0) {
                        u64 g2 = std::gcd(ha2, hb);
                        if (g2 >= 1000ULL && g2 <= 2500000ULL) cands.insert(g2);
                    }
                }
            }
        }
    }

    // 2-pass scoring + primitive reduction + cofactor propagation
    std::vector<BilinearAtomV4> chosen;
    static constexpr u64 kPrimDivs[] = {2, 3, 4, 5, 6, 8, 10, 12, 16};
    static constexpr u64 kPropDivs[] = {2, 3, 4, 5, 6, 8, 10, 12, 16, 18, 20, 24, 32};

    for (int pass = 0; pass < 2; ++pass) {
        std::vector<BilinearAtomV4> scored;
        scored.reserve(cands.size());
        const std::vector<u64>* hptr = v4_hubs.empty() ? nullptr : &all_hubs;
        for (u64 A : cands) {
            auto sr = score_bilinear_atom_v4(A, T, hptr);
            if (sr.score > 5.0) {
                scored.push_back({A, sr.score, sr.hits});
            }
        }
        std::sort(scored.begin(), scored.end(), [](const BilinearAtomV4& x, const BilinearAtomV4& y) {
            if (x.score != y.score) return x.score > y.score;
            return x.val < y.val;
        });

        chosen.clear();
        for (auto item : scored) {
            // Primitive reduction: prefer A/d when A/d covers at least as many targets (or almost as well)
            u64 best_a = item.val;
            double best_s = item.score;
            int best_h = item.hits;
            for (u64 d : kPrimDivs) {
                if (item.val % d != 0) continue;
                u64 ad = item.val / d;
                if (ad < 1000ULL) continue;
                auto sr = score_bilinear_atom_v4(ad, T, hptr);
                if (sr.hits > best_h || (sr.hits == best_h && sr.score >= 0.80 * best_s)) {
                    best_a = ad;
                    best_s = std::max(sr.score, best_s * 0.90);
                    best_h = sr.hits;
                }
            }
            bool dup = false;
            for (const auto& ex : chosen) {
                if ((best_a % ex.val == 0 && best_a / ex.val <= 64ULL) ||
                    (ex.val % best_a == 0 && ex.val / best_a <= 64ULL)) {
                    dup = true;
                    break;
                }
            }
            if (dup) continue;
            chosen.push_back({best_a, best_s, best_h});
            if (static_cast<int>(chosen.size()) >= max_atoms) break;
        }

        if (pass == 0) {
            auto propagate_from = [&](u64 A, u64 v) {
                if (v < A * 500ULL) return;
                u64 q = (v + A / 2ULL) / A;
                u64 prod = q * A;
                u64 r = (v >= prod) ? (v - prod) : (prod - v);
                if (r <= 50000ULL && r * 12ULL < A) {
                    if (q >= 1000ULL && q <= 2500000ULL) cands.insert(q);
                    for (u64 d : kPropDivs) {
                        if (q % d == 0 && q / d >= 1000ULL && q / d <= 2500000ULL) {
                            cands.insert(q / d);
                        }
                    }
                }
            };
            for (const auto& ex : chosen) {
                for (u64 t : T) propagate_from(ex.val, t);
                for (u64 h : all_hubs) propagate_from(ex.val, h);
            }
        }
    }

    return chosen;
}

struct BilinearTargetPlan {
    int target_idx = -1;
    u64 target = 0;
    int ai = -1;          // index into atoms_used (-1 if none)
    int aj = -1;          // index into atoms_used (-1 if single-atom)
    int ak = -1;          // optional 3rd atom (-1 normally)
    u64 base_prod = 0;    // a_i * a_j (or a_i)
    u64 q = 1;            // multiplier on base_prod
    i64 r = 0;            // residual T - q * base_prod
    bool use_pre = false; // T = q * (base_prod + d_pre) + d_post
    i64 d_pre = 0;
    i64 d_post = 0;
    bool use_atom_shift = false; // T = (a_i + d_atom) * a_j + d_post (only when q==1, aj>=0)
    i64 d_atom = 0;
    double est_cost = 1e9;
};

inline bool solve_bilinear_hubs_v4(ValuePool& pool,
                                   const SmallCostTable& tbl,
                                   const std::vector<u64>& targets,
                                   const std::vector<MdlHub>& hubs_mdl,
                                   const SharedAtomPlan& atoms_v3,
                                   int max_atoms = 10,
                                   int bank_cap = 20,
                                   int max_regs = 48,
                                   bool use_v4_hubs = false) {
    if (targets.size() < 4) return false;
    std::vector<u64> T = targets;
    std::sort(T.begin(), T.end());
    T.erase(std::unique(T.begin(), T.end()), T.end());
    const size_t nT = T.size();
    const u64 limit = pool.limit;

    BankContext init_ctx;
    init_ctx.build(pool.vals, limit, 5);
    DagOffsetBank bank;
    bank.build_from_pool(pool, limit);

    std::vector<u64> v4_hubs;
    if (use_v4_hubs) {
        v4_hubs = discover_multi_hubs_v4(T, limit, pool, bank, init_ctx, tbl, nullptr);
    }
    auto atoms = discover_bilinear_atoms_v4(T, hubs_mdl, v4_hubs, max_atoms);
    if (atoms.size() < 2 || atoms[0].score < 16.0) return false;

    // Baseline independent cost per target
    std::vector<double> indep(nT, 18.0);
    for (size_t i = 0; i < nT; ++i) {
        indep[i] = v2_est_cost(T[i], pool, init_ctx, tbl);
    }

    // Active atom mask (we will iteratively prune atoms that don't pay for themselves!)
    const size_t nA = atoms.size();
    std::vector<bool> active_atom(nA, true);
    std::vector<double> atom_build_cost(nA, 6.0);
    for (size_t i = 0; i < nA; ++i) {
        atom_build_cost[i] = std::min(7.5, v2_est_cost(atoms[i].val, pool, init_ctx, tbl));
    }

    auto est_small_cost = [&](u64 v) -> double {
        if (v == 0) return 0.0;
        return std::min(est_offset_cost_v4(v, bank, tbl, 2), v2_est_cost(v, pool, init_ctx, tbl));
    };

    auto eval_target_on_pair = [&](int ti, u64 t, int ai, int aj, u64 P) -> BilinearTargetPlan {
        BilinearTargetPlan best;
        best.target_idx = ti;
        best.target = t;
        best.ai = ai;
        best.aj = aj;
        best.base_prod = P;
        best.est_cost = 1e9;
        if (P < 1000ULL || t * 2ULL < P) return best;

        u64 q = 0;
        i64 r = 0;
        signed_divmod_safe(t, P, limit, q, r);
        if (q == 0 || q > 524288ULL) return best;

        u64 ar = static_cast<u64>(r >= 0 ? r : -r);
        double qc = (q == 1) ? 0.0 : (1.0 + std::min(2.5, est_small_cost(q)));

        // (1) Direct: T = q * P + r
        if (ar < t / 4ULL) {
            double c = qc + (ar == 0 ? 0.0 : (1.0 + est_small_cost(ar)));
            best.q = q;
            best.r = r;
            best.use_pre = false;
            best.use_atom_shift = false;
            best.est_cost = c;
        }

        // (2) Pre-mul shift on P: T = q * (P + d_pre) + d_post
        if (q >= 2 && ar >= 8 && ar < t / 2ULL) {
            i64 sq = static_cast<i64>(q);
            i64 d0 = (r >= 0) ? (r + sq / 2) / sq : -((-r + sq / 2) / sq);
            for (i64 dd = d0 - 1; dd <= d0 + 1; ++dd) {
                if (dd == 0) continue;
                bool p_ok = (dd > 0) ? (P <= limit - static_cast<u64>(dd))
                                     : (P > static_cast<u64>(-dd));
                if (!p_ok) continue;
                u64 P2 = (dd > 0) ? (P + static_cast<u64>(dd)) : (P - static_cast<u64>(-dd));
                if (static_cast<u128>(q) * P2 > limit) continue;
                i64 e = r - dd * sq;
                u64 ad = static_cast<u64>(dd > 0 ? dd : -dd);
                u64 ae = static_cast<u64>(e >= 0 ? e : -e);
                if (ad >= P / 4ULL) continue;
                double cf = (1.0 + est_small_cost(ad)) + qc + (ae == 0 ? 0.0 : (1.0 + est_small_cost(ae)));
                if (cf + 0.15 < best.est_cost) {
                    best.q = q;
                    best.r = r;
                    best.use_pre = true;
                    best.use_atom_shift = false;
                    best.d_pre = dd;
                    best.d_post = e;
                    best.est_cost = cf;
                }
            }
        }

        // (3) Atom-factor shift when q == 1 and aj >= 0: T = (a_i + d_atom) * a_j + d_post
        if (q == 1 && aj >= 0 && ar >= 16) {
            u64 a_i = atoms[ai].val;
            u64 a_j = atoms[aj].val;
            i64 sa = static_cast<i64>(a_j);
            i64 d0 = (r >= 0) ? (r + sa / 2) / sa : -((-r + sa / 2) / sa);
            if (d0 != 0 && std::abs(d0) < static_cast<i64>(a_i / 4ULL)) {
                bool ok = (d0 > 0) ? (a_i <= limit - static_cast<u64>(d0)) : (a_i > static_cast<u64>(-d0));
                if (ok) {
                    u64 ai2 = (d0 > 0) ? (a_i + static_cast<u64>(d0)) : (a_i - static_cast<u64>(-d0));
                    if (static_cast<u128>(ai2) * a_j <= limit) {
                        i64 e = r - d0 * sa;
                        u64 ad = static_cast<u64>(d0 > 0 ? d0 : -d0);
                        u64 ae = static_cast<u64>(e >= 0 ? e : -e);
                        double cf = (1.0 + est_small_cost(ad)) + 1.0 + (ae == 0 ? 0.0 : (1.0 + est_small_cost(ae)));
                        if (cf + 0.15 < best.est_cost) {
                            best.q = 1;
                            best.r = r;
                            best.use_pre = false;
                            best.use_atom_shift = true;
                            best.d_atom = d0;
                            best.d_post = e;
                            best.est_cost = cf;
                        }
                    }
                }
            }
        }

        return best;
    };

    std::vector<BilinearTargetPlan> best_plan(nT);

    // Iteratively assign targets and prune atoms that do not yield positive net savings!
    for (int iter = 0; iter < 6; ++iter) {
        std::vector<std::tuple<int, int, u64>> pairs; // (ai, aj, P)
        for (size_t i = 0; i < nA; ++i) {
            if (!active_atom[i]) continue;
            // Single atom
            pairs.emplace_back(static_cast<int>(i), -1, atoms[i].val);
            for (size_t j = i; j < nA; ++j) {
                if (!active_atom[j]) continue;
                u128 prod = static_cast<u128>(atoms[i].val) * atoms[j].val;
                if (prod <= limit) {
                    pairs.emplace_back(static_cast<int>(i), static_cast<int>(j), static_cast<u64>(prod));
                }
            }
        }

        // Track how many targets use each pair P (pair creation costs 1 op once!)
        for (size_t ti = 0; ti < nT; ++ti) {
            BilinearTargetPlan bp;
            bp.target_idx = static_cast<int>(ti);
            bp.target = T[ti];
            bp.est_cost = indep[ti];
            for (const auto& [ai, aj, P] : pairs) {
                auto pl = eval_target_on_pair(static_cast<int>(ti), T[ti], ai, aj, P);
                // Add amortized 0.5 op for building the pair product if aj >= 0
                double adj = pl.est_cost + (aj >= 0 && !pl.use_atom_shift ? 0.5 : 0.0);
                if (adj + 1.0 < bp.est_cost) {
                    bp = pl;
                    bp.est_cost = adj;
                }
            }
            best_plan[ti] = bp;
        }

        // Compute net contribution of each active atom
        std::vector<double> atom_gain(nA, 0.0);
        std::vector<int> atom_uses(nA, 0);
        for (size_t ti = 0; ti < nT; ++ti) {
            const auto& bp = best_plan[ti];
            if (bp.ai < 0) continue;
            double sav = indep[ti] - bp.est_cost;
            if (sav <= 0.0) continue;
            if (bp.aj < 0 || bp.aj == bp.ai) {
                atom_gain[bp.ai] += sav;
                atom_uses[bp.ai] += 1;
            } else {
                atom_gain[bp.ai] += 0.55 * sav;
                atom_gain[bp.aj] += 0.55 * sav;
                atom_uses[bp.ai] += 1;
                atom_uses[bp.aj] += 1;
            }
        }

        int worst = -1;
        double worst_net = 0.0;
        for (size_t i = 0; i < nA; ++i) {
            if (!active_atom[i]) continue;
            double net = atom_gain[i] - atom_build_cost[i];
            if (atom_uses[i] < 2 || net < 0.0) {
                if (worst < 0 || net < worst_net) {
                    worst = static_cast<int>(i);
                    worst_net = net;
                }
            }
        }
        if (worst < 0) break;
        active_atom[worst] = false;
    }

    int covered_cnt = 0;
    double total_sav = 0.0;
    for (size_t ti = 0; ti < nT; ++ti) {
        if (best_plan[ti].ai >= 0) {
            ++covered_cnt;
            total_sav += std::max(0.0, indep[ti] - best_plan[ti].est_cost);
        }
    }
    double total_atom_cost = 0.0;
    std::vector<int> used_atoms;
    for (size_t i = 0; i < nA; ++i) {
        if (active_atom[i]) {
            used_atoms.push_back(static_cast<int>(i));
            total_atom_cost += atom_build_cost[i];
        }
    }
    if (covered_cnt < 3 || used_atoms.empty() || total_sav <= total_atom_cost + 2.0) {
        return false;
    }

    // ========================================================================
    // JOINT EMISSION:
    //   1) Build active bilinear atoms jointly (ascending, sharing intermediates)
    //   2) Build ALL multipliers q across ALL bilinear targets in ONE pooled chain
    //   3) Build active bilinear products P = a_i * a_j (1 op each!)
    //   4) Emit covered targets (ascending, with sibling + pre-mul + DagOffsetBank)
    //   5) Check 3-layer products & delegate remaining targets to multi_hub_v4!
    // ========================================================================
    std::sort(used_atoms.begin(), used_atoms.end(), [&](int a, int b) {
        return atoms[a].val < atoms[b].val;
    });

    // Small helper seed: shared small atoms + pooled multipliers
    std::vector<u64> pooled_mults;
    for (size_t ti = 0; ti < nT; ++ti) {
        if (best_plan[ti].ai >= 0 && best_plan[ti].q > 1) {
            pooled_mults.push_back(best_plan[ti].q);
        }
    }
    for (u64 a : atoms_v3.atoms) {
        if (a >= 2 && a <= 65536ULL) pooled_mults.push_back(a);
    }
    BankContext ctx;
    ctx.build(pool.vals, limit, 5);

    if (!pooled_mults.empty()) {
        build_pooled_multiplier_chain_v4(pool, bank, ctx, tbl, pooled_mults, 28);
        bank.build_from_pool(pool, limit);
        ctx.build(pool.vals, limit, 5);
    }

    auto promote_all = [&](size_t prev_sz) {
        for (size_t k = prev_sz; k < pool.vals.size(); ++k) {
            bank.promote(pool.vals[k]);
        }
        if (pool.vals.size() > prev_sz + 3) {
            ctx.build(pool.vals, limit, 5);
        }
    };

    // Step 1: Emit bilinear atoms jointly!
    std::vector<u64> emitted_atoms;
    for (int idx : used_atoms) {
        u64 a = atoms[idx].val;
        size_t prev_sz = pool.vals.size();
        if (!pool.has(a)) {
            // Check relation to already-emitted atoms: a = m * b +- d
            bool built_rel = false;
            if (!emitted_atoms.empty()) {
                u64 best_b = 0, best_m = 1;
                i64 best_d = 0;
                double best_c = 1e9;
                for (u64 b : emitted_atoms) {
                    if (b < 100ULL) continue;
                    u64 m = 0;
                    i64 d = 0;
                    signed_divmod_safe(a, b, limit, m, d);
                    if (m >= 1 && m <= 64ULL) {
                        u64 ad = static_cast<u64>(d >= 0 ? d : -d);
                        double c = (m == 1 ? 0.0 : (1.0 + est_offset_cost_v4(m, bank, tbl, 2)))
                                 + (ad == 0 ? 0.0 : (1.0 + est_offset_cost_v4(ad, bank, tbl, 2)));
                        if (c < best_c && c <= 3.5) {
                            best_c = c; best_b = b; best_m = m; best_d = d;
                        }
                    }
                }
                if (best_b > 0) {
                    u64 cur = best_b;
                    if (best_m > 1) {
                        emit_offset_smart_v4(pool, bank, ctx, tbl, best_m, 18);
                        pool.emit_mul(best_m, best_b);
                        cur = best_m * best_b;
                    }
                    if (best_d != 0) {
                        u64 ad = static_cast<u64>(best_d > 0 ? best_d : -best_d);
                        emit_offset_smart_v4(pool, bank, ctx, tbl, ad, 18);
                        if (best_d > 0) pool.emit_add(cur, ad);
                        else pool.emit_sub(cur, ad);
                    }
                    built_rel = pool.has(a);
                }
            }
            if (!built_rel) {
                emit_offset_smart_v4(pool, bank, ctx, tbl, a, 24);
            }
            if (!pool.has(a)) {
                pool.ensure_value(a, tbl);
            }
        }
        if (pool.has(a)) emitted_atoms.push_back(a);
        promote_all(prev_sz);
    }

    // Step 2: Emit all needed bilinear products P = a_i * a_j (1 op each!)
    std::unordered_set<u64> built_prods;
    for (size_t ti = 0; ti < nT; ++ti) {
        const auto& bp = best_plan[ti];
        if (bp.ai < 0 || bp.aj < 0 || bp.use_atom_shift) continue;
        u64 a_i = atoms[bp.ai].val;
        u64 a_j = atoms[bp.aj].val;
        u64 P = bp.base_prod;
        if (pool.has(a_i) && pool.has(a_j) && !pool.has(P)) {
            size_t prev_sz = pool.vals.size();
            pool.emit_mul(a_i, a_j);
            promote_all(prev_sz);
        }
        if (pool.has(P)) built_prods.insert(P);
    }

    // Step 3: Emit covered targets in ascending order (with sibling & pre-mul reuse!)
    std::vector<u64> emitted_targets;
    std::vector<u64> uncovered;
    for (size_t ti = 0; ti < nT; ++ti) {
        u64 t = T[ti];
        const auto& bp = best_plan[ti];
        if (pool.has(t)) {
            emitted_targets.push_back(t);
            continue;
        }
        if (bp.ai < 0) {
            uncovered.push_back(t);
            continue;
        }
        size_t prev_sz = pool.vals.size();

        // Check fast 0/1/2-op DagOffsetBank hit first
        auto pl_fast = plan_offset_v4(t, bank, 2);
        if (pl_fast.cost <= 2) {
            emit_offset_plan_v4(pool, bank, pl_fast);
        }

        // Check sibling shortcut from already-emitted targets (cheap exact/pre-mul)
        if (!pool.has(t) && !emitted_targets.empty()) {
            u64 best_s = 0, best_q = 1;
            i64 best_r = 0;
            double best_sc = bp.est_cost + 0.25;
            for (u64 s : emitted_targets) {
                if (s < 64ULL || t * 2ULL < s) continue;
                u64 q = 0;
                i64 r = 0;
                signed_divmod_safe(t, s, limit, q, r);
                if (q >= 1 && q <= 1048576ULL) {
                    u64 ar = static_cast<u64>(r >= 0 ? r : -r);
                    if (ar < t / 4ULL) {
                        double c = (q == 1 ? 0.0 : (1.0 + est_offset_cost_v4(q, bank, tbl, 2)))
                                 + (ar == 0 ? 0.0 : (1.0 + est_offset_cost_v4(ar, bank, tbl, 2)));
                        if (c + 0.25 < best_sc) {
                            best_sc = c; best_s = s; best_q = q; best_r = r;
                        }
                    }
                }
            }
            if (best_s > 0) {
                u64 cur = best_s;
                if (best_q > 1) {
                    emit_offset_smart_v4(pool, bank, ctx, tbl, best_q, 18);
                    pool.emit_mul(best_q, best_s);
                    cur = best_q * best_s;
                }
                if (best_r != 0) {
                    u64 ar = static_cast<u64>(best_r > 0 ? best_r : -best_r);
                    emit_offset_smart_v4(pool, bank, ctx, tbl, ar, 18);
                    if (best_r > 0) pool.emit_add(cur, ar);
                    else pool.emit_sub(cur, ar);
                }
            }
        }

        // Otherwise emit via bilinear plan
        if (!pool.has(t)) {
            if (bp.use_atom_shift && bp.aj >= 0) {
                u64 a_i = atoms[bp.ai].val;
                u64 a_j = atoms[bp.aj].val;
                u64 ad = static_cast<u64>(bp.d_atom > 0 ? bp.d_atom : -bp.d_atom);
                emit_offset_smart_v4(pool, bank, ctx, tbl, ad, 18);
                u64 ai2 = (bp.d_atom > 0) ? (a_i + ad) : (a_i - ad);
                if (bp.d_atom > 0) pool.emit_add(a_i, ad);
                else pool.emit_sub(a_i, ad);
                pool.emit_mul(ai2, a_j);
                u64 prod = ai2 * a_j;
                if (bp.d_post != 0) {
                    u64 ae = static_cast<u64>(bp.d_post > 0 ? bp.d_post : -bp.d_post);
                    emit_offset_smart_v4(pool, bank, ctx, tbl, ae, 18);
                    if (bp.d_post > 0) pool.emit_add(prod, ae);
                    else pool.emit_sub(prod, ae);
                }
            } else {
                u64 P = bp.base_prod;
                if (!pool.has(P) && bp.aj >= 0) {
                    pool.emit_mul(atoms[bp.ai].val, atoms[bp.aj].val);
                }
                if (pool.has(P)) {
                    // Re-evaluate against live DagOffsetBank (may have cheaper pre-mul or direct!)
                    auto live_pl = eval_child_on_hub_v4(static_cast<int>(ti), t, 0, P, limit,
                                                        pool, bank, ctx, tbl, nullptr, 2);
                    if (live_pl.use_pre) {
                        u64 ad = static_cast<u64>(live_pl.d_pre > 0 ? live_pl.d_pre : -live_pl.d_pre);
                        u64 P2 = (live_pl.d_pre > 0) ? (P + ad) : (P - ad);
                        if (!pool.has(P2)) {
                            emit_offset_smart_v4(pool, bank, ctx, tbl, ad, 18);
                            if (live_pl.d_pre > 0) pool.emit_add(P, ad);
                            else pool.emit_sub(P, ad);
                        }
                        if (live_pl.q > 1) emit_offset_smart_v4(pool, bank, ctx, tbl, live_pl.q, 18);
                        u64 prod = (live_pl.q > 1) ? (live_pl.q * P2) : P2;
                        if (live_pl.q > 1) pool.emit_mul(live_pl.q, P2);
                        if (live_pl.d_post != 0) {
                            u64 ae = static_cast<u64>(live_pl.d_post > 0 ? live_pl.d_post : -live_pl.d_post);
                            emit_offset_smart_v4(pool, bank, ctx, tbl, ae, 18);
                            if (live_pl.d_post > 0) pool.emit_add(prod, ae);
                            else pool.emit_sub(prod, ae);
                        }
                    } else {
                        u64 cur = P;
                        if (live_pl.q > 1) {
                            emit_offset_smart_v4(pool, bank, ctx, tbl, live_pl.q, 18);
                            pool.emit_mul(live_pl.q, P);
                            cur = live_pl.q * P;
                        }
                        if (live_pl.r != 0) {
                            u64 ar = static_cast<u64>(live_pl.r > 0 ? live_pl.r : -live_pl.r);
                            emit_offset_smart_v4(pool, bank, ctx, tbl, ar, 18);
                            if (live_pl.r > 0) pool.emit_add(cur, ar);
                            else pool.emit_sub(cur, ar);
                        }
                    }
                }
            }
        }
        if (pool.has(t)) {
            emitted_targets.push_back(t);
        } else {
            uncovered.push_back(t);
        }
        promote_all(prev_sz);
    }

    // Step 4: Try 3-layer products on uncovered targets against ANY large value already in pool!
    // (Catches T = q * V + r where V is a bilinear product, emitted target, or atom!)
    std::vector<u64> still_uncov;
    for (u64 t : uncovered) {
        if (pool.has(t)) continue;
        size_t prev_sz = pool.vals.size();
        // Check large pool values V >= 1e5
        ChildHubPlanV4 best_c;
        best_c.est_cost = v2_est_cost(t, pool, ctx, tbl) - 1.5;
        u64 best_V = 0;
        for (u64 V : pool.vals) {
            if (V < 100000ULL || t * 2ULL < V) continue;
            auto pl = eval_child_on_hub_v4(0, t, 0, V, limit, pool, bank, ctx, tbl, nullptr, 2);
            if (pl.est_cost < best_c.est_cost) {
                best_c = pl;
                best_V = V;
            }
        }
        if (best_V > 0) {
            if (best_c.use_pre) {
                u64 ad = static_cast<u64>(best_c.d_pre > 0 ? best_c.d_pre : -best_c.d_pre);
                u64 V2 = (best_c.d_pre > 0) ? (best_V + ad) : (best_V - ad);
                if (!pool.has(V2)) {
                    emit_offset_smart_v4(pool, bank, ctx, tbl, ad, 18);
                    if (best_c.d_pre > 0) pool.emit_add(best_V, ad);
                    else pool.emit_sub(best_V, ad);
                }
                if (best_c.q > 1) emit_offset_smart_v4(pool, bank, ctx, tbl, best_c.q, 18);
                u64 prod = (best_c.q > 1) ? (best_c.q * V2) : V2;
                if (best_c.q > 1) pool.emit_mul(best_c.q, V2);
                if (best_c.d_post != 0) {
                    u64 ae = static_cast<u64>(best_c.d_post > 0 ? best_c.d_post : -best_c.d_post);
                    emit_offset_smart_v4(pool, bank, ctx, tbl, ae, 18);
                    if (best_c.d_post > 0) pool.emit_add(prod, ae);
                    else pool.emit_sub(prod, ae);
                }
            } else {
                u64 cur = best_V;
                if (best_c.q > 1) {
                    emit_offset_smart_v4(pool, bank, ctx, tbl, best_c.q, 18);
                    pool.emit_mul(best_c.q, best_V);
                    cur = best_c.q * best_V;
                }
                if (best_c.r != 0) {
                    u64 ar = static_cast<u64>(best_c.r > 0 ? best_c.r : -best_c.r);
                    emit_offset_smart_v4(pool, bank, ctx, tbl, ar, 18);
                    if (best_c.r > 0) pool.emit_add(cur, ar);
                    else pool.emit_sub(cur, ar);
                }
            }
            promote_all(prev_sz);
        }
        if (!pool.has(t)) still_uncov.push_back(t);
    }

    // Step 5: Delegate remaining uncovered targets to multi_hub_v4 (reusing everything already in pool!)
    if (!still_uncov.empty()) {
        auto rem_hubs = discover_mdl_hubs(still_uncov, limit, 8.5, 20);
        auto rem_atoms = recover_shared_atoms(still_uncov, rem_hubs, limit);
        solve_multi_hub_v4(pool, tbl, still_uncov, rem_hubs, rem_atoms, false, 8, bank_cap, max_regs);
    }

    for (u64 t : targets) {
        if (!pool.has(t)) return false;
    }
    return true;
}

} // namespace struct_solver
