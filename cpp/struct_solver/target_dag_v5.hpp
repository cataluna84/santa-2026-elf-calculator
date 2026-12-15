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
#include "atom_dag_v5.hpp"

namespace struct_solver {

// ============================================================================
// StructSolver v5 — Component 2: Recursive Target-to-Target & Rational-Ratio
// DAG + Shifted Pollard-Rho Cofactor Sharing Solver
//   Targets both `shared` and `multiplicative` puzzles where targets share:
//     - Direct & pre-shifted multiples: T_j = q*(T_i + d_pre) + d_post
//     - Exact/near-exact rational ratios: T_j = p*((T_i + d_pre)/q) + d_post (q <= 32)
//     - Common rational hubs: T_i ~ q*H + r_i, T_j ~ p*H + r_j
//     - Target products: T_k = T_i * T_j + r
//     - Shifted Pollard-Rho shared cofactors across T_i +- s
// ============================================================================

struct RatHubCandV5 {
    u64 H = 0;
    double net_sav = 0.0;
    int hits = 0;
};

// Discover common rational-ratio hubs H (from T_j / T_i ~ p/q, q <= 32) AND shifted Pollard-Rho
// shared cofactors across targets.
inline std::vector<RatHubCandV5> discover_rational_and_cofactor_hubs_v5(
    const std::vector<u64>& T_sorted,
    u64 limit,
    const ValuePool& pool,
    const DagOffsetBank& bank,
    const BankContext& ctx,
    const SmallCostTable& tbl,
    int max_hubs = 12) {
    const size_t n = T_sorted.size();
    if (n < 3) return {};

    std::unordered_set<u64> cand_set;
    cand_set.reserve(4096);
    auto add_h = [&](u64 h) {
        if (h >= 128ULL && h <= limit) cand_set.insert(h);
    };

    // 1. Pairwise rational ratios T_j / T_i ~ p / q for q <= 32 -> common hub H = round(T_i / q)
    const size_t pair_n = std::min<size_t>(n, 36);
    for (size_t i = 0; i < pair_n; ++i) {
        u64 ti = T_sorted[i];
        if (ti < 256ULL) continue;
        for (size_t j = i + 1; j < pair_n; ++j) {
            u64 tj = T_sorted[j];
            if (tj / ti > 2048ULL) break;
            for (u64 q = 1; q <= 32; ++q) {
                if (ti < q * 128ULL) break;
                u64 H = (ti + q / 2ULL) / q;
                if (H < 128ULL) continue;
                u128 qH = static_cast<u128>(q) * H;
                u64 ri = (ti >= qH) ? static_cast<u64>(ti - qH) : static_cast<u64>(qH - ti);
                if (ri > 4096ULL || ri * 8ULL >= H) continue;
                u64 p = (tj + H / 2ULL) / H;
                if (p < 1 || p > 4096ULL) continue;
                if (q > 1 && std::gcd(p, q) > 1) continue;
                u128 pH = static_cast<u128>(p) * H;
                u64 rj = (static_cast<u128>(tj) >= pH)
                             ? static_cast<u64>(static_cast<u128>(tj) - pH)
                             : static_cast<u64>(pH - static_cast<u128>(tj));
                if (rj <= 4096ULL && rj * 8ULL < H) {
                    add_h(H);
                    if (H % 2 == 0) add_h(H / 2ULL);
                }
            }
        }
    }

    // 2. Shifted Pollard-Rho cofactor sharing across T_i +- s (|s| <= 20)
    {
        std::unordered_map<u64, int> cfreq;
        cfreq.reserve(4096);
        std::vector<std::pair<u64, int>> pf;
        const size_t scan_n = std::min<size_t>(n, 36);
        for (size_t i = 0; i < scan_n; ++i) {
            u64 t = T_sorted[i];
            std::unordered_set<u64> seen;
            auto harvest = [&](u64 val, u64 p_lim, u64 rho_lim) {
                u64 cof = trial_factor_bounded(val, p_lim, pf);
                for (const auto& [p, e] : pf) {
                    (void)e;
                    if (p >= 128ULL) seen.insert(p);
                }
                if (cof >= 128ULL && cof <= 500000000ULL) seen.insert(cof);
                if (cof > p_lim && cof <= rho_lim && !is_prime(cof)) {
                    std::vector<u64> rf;
                    factor_rec(cof, rf, 2500);
                    for (u64 f : rf) {
                        if (f >= 128ULL && f <= 500000000ULL) seen.insert(f);
                    }
                    if (rf.size() >= 2 && rf.size() <= 5) {
                        for (size_t a = 0; a < rf.size(); ++a) {
                            for (size_t b = a + 1; b < rf.size(); ++b) {
                                u128 p2 = static_cast<u128>(rf[a]) * rf[b];
                                if (p2 >= 128ULL && p2 <= 500000000ULL) seen.insert(static_cast<u64>(p2));
                            }
                        }
                    }
                }
                // Medium prime products (e.g. 89*293, 7*107*8)
                if (pf.size() >= 2 && pf.size() <= 10) {
                    for (size_t a = 0; a < pf.size(); ++a) {
                        if (pf[a].first < 5) continue;
                        for (size_t b = a + 1; b < pf.size(); ++b) {
                            u128 p2 = static_cast<u128>(pf[a].first) * pf[b].first;
                            if (p2 >= 128ULL && p2 <= 500000000ULL) seen.insert(static_cast<u64>(p2));
                        }
                    }
                }
            };
            harvest(t, 8192ULL, 10000000000000ULL);
            for (int s = -20; s <= 20; ++s) {
                if (s == 0) continue;
                if (s < 0 && t <= static_cast<u64>(-s) + 128ULL) continue;
                u64 u = (s > 0) ? (t + static_cast<u64>(s)) : (t - static_cast<u64>(-s));
                if (u <= limit) harvest(u, 1024ULL, 2000000000ULL);
            }
            for (u64 f : seen) cfreq[f]++;
        }
        for (const auto& [f, cnt] : cfreq) {
            if (cnt >= 2) {
                add_h(f);
                if (f <= limit / 2ULL) add_h(f * 2ULL);
            }
        }
    }

    // 3. Pairwise exact & small-shift GCDs
    for (size_t i = 0; i < pair_n; ++i) {
        for (size_t j = i + 1; j < pair_n; ++j) {
            u64 g = std::gcd(T_sorted[i], T_sorted[j]);
            if (g >= 128ULL && g < T_sorted[j]) add_h(g);
        }
    }

    // Baseline independent cost per target
    std::vector<double> indep(n, 16.0);
    for (size_t i = 0; i < n; ++i) {
        indep[i] = v2_est_cost(T_sorted[i], pool, ctx, tbl);
    }

    // Score every candidate hub by actual net savings across targets!
    std::vector<RatHubCandV5> scored;
    scored.reserve(cand_set.size());
    for (u64 H : cand_set) {
        double build_c = pool.has(H) ? 0.0 : est_mult_cost_v5(H, pool, bank, ctx, tbl);
        double sav = 0.0;
        int hits = 0;
        for (size_t i = 0; i < n; ++i) {
            u64 t = T_sorted[i];
            if (t * 2ULL < H) continue;
            u64 q = 0;
            i64 r = 0;
            signed_divmod_safe(t, H, limit, q, r);
            if (q == 0) continue;
            u64 ar = static_cast<u64>(r >= 0 ? r : -r);
            if (ar > 4096ULL || ar >= t / 4ULL) continue;
            double qc = (q == 1) ? 0.0 : (1.0 + est_mult_cost_v5(q, pool, bank, ctx, tbl));
            double rc = (ar == 0) ? 0.0 : (1.0 + est_offset_cost_v4(ar, bank, tbl, 2));
            double c = qc + rc;
            if (c + 1.0 < indep[i]) {
                sav += (indep[i] - c);
                ++hits;
            }
        }
        double net = sav - build_c;
        if (hits >= 2 && net >= 2.0) {
            scored.push_back({H, net, hits});
        }
    }

    std::sort(scored.begin(), scored.end(), [](const RatHubCandV5& a, const RatHubCandV5& b) {
        if (a.net_sav != b.net_sav) return a.net_sav > b.net_sav;
        return a.H < b.H;
    });

    // Deduplicate closely related hubs (small multiples or within +-8)
    std::vector<RatHubCandV5> out;
    for (const auto& sc : scored) {
        bool dup = false;
        for (const auto& ex : out) {
            u64 diff = (sc.H > ex.H) ? (sc.H - ex.H) : (ex.H - sc.H);
            if (diff <= 8ULL) { dup = true; break; }
            if ((sc.H % ex.H == 0 && sc.H / ex.H <= 16ULL) ||
                (ex.H % sc.H == 0 && ex.H / sc.H <= 16ULL)) {
                dup = true;
                break;
            }
        }
        if (dup) continue;
        out.push_back(sc);
        if (static_cast<int>(out.size()) >= max_hubs) break;
    }
    return out;
}

// Fast best shifted smooth factorization for a single target t against live pool/bank!
struct ShiftedFactorPlanV5 {
    bool valid = false;
    i64 shift = 0;  // U = t + shift => t = U - shift
    u64 U = 0;
    std::vector<u64> factors; // factors whose product == U
    double est_cost = 1e9;
};

inline ShiftedFactorPlanV5 eval_shifted_factor_v5(u64 t,
                                                  u64 limit,
                                                  const ValuePool& pool,
                                                  const DagOffsetBank& bank,
                                                  const BankContext& ctx,
                                                  const SmallCostTable& tbl,
                                                  double cost_cap) {
    ShiftedFactorPlanV5 best;
    best.est_cost = cost_cap;
    if (t < 64ULL) return best;

    // Candidate shifts: 0, +-1..+-24, plus small values already in pool (<= 1024)
    std::vector<i64> shifts;
    shifts.reserve(96);
    shifts.push_back(0);
    for (int d = 1; d <= 24; ++d) {
        shifts.push_back(d);
        shifts.push_back(-d);
    }
    for (u64 v : pool.vals) {
        if (v > 24ULL && v <= 512ULL) {
            shifts.push_back(static_cast<i64>(v));
            shifts.push_back(-static_cast<i64>(v));
            if (shifts.size() >= 90) break;
        }
    }

    auto factor_cost = [&](u64 f) -> double {
        if (pool.has(f)) return 0.0;
        if (f <= SmallCostTable::MAX_SMALL && tbl.dist[f] < 255) {
            return std::min(static_cast<double>(tbl.dist[f]), est_offset_cost_v4(f, bank, tbl, 2));
        }
        return est_mult_cost_v5(f, pool, bank, ctx, tbl);
    };

    std::vector<std::pair<u64, int>> pf;
    for (i64 sh : shifts) {
        if (sh < 0 && t <= static_cast<u64>(-sh) + 16ULL) continue;
        if (sh > 0 && t > limit - static_cast<u64>(sh)) continue;
        u64 U = (sh >= 0) ? (t + static_cast<u64>(sh)) : (t - static_cast<u64>(-sh));
        u64 ash = static_cast<u64>(sh >= 0 ? sh : -sh);
        double sh_c = (ash == 0) ? 0.0 : (1.0 + factor_cost(ash));
        if (sh_c >= best.est_cost) continue;

        u64 cof = trial_factor_bounded(U, 1024ULL, pf);
        if (pf.empty()) continue;
        if (cof > 100000000ULL && cof > U / 32ULL) continue; // not smooth enough

        // Also check if any large value already in pool divides cof!
        std::vector<u64> facs;
        for (const auto& [p, e] : pf) {
            // Merge powers of p into <= 4096 chunks
            u64 pe = 1;
            int rem = e;
            while (rem > 0) {
                if (pe * p <= 4096ULL) { pe *= p; --rem; }
                else {
                    if (pe > 1) facs.push_back(pe);
                    pe = p;
                    --rem;
                }
            }
            if (pe > 1) facs.push_back(pe);
        }
        if (cof > 1) {
            for (u64 v : pool.vals) {
                if (v >= 64ULL && v <= cof && cof % v == 0) {
                    facs.push_back(v);
                    cof /= v;
                    if (cof == 1) break;
                }
            }
        }
        if (cof > 1) {
            if (cof <= 1000000000ULL && !is_prime(cof)) {
                std::vector<u64> rf;
                factor_rec(cof, rf, 2000);
                for (u64 f : rf) facs.push_back(f);
            } else {
                facs.push_back(cof);
            }
        }
        if (facs.size() < 2) continue;

        // Greedily merge pairs of small factors that are already in pool or dist <= 2!
        std::sort(facs.begin(), facs.end());
        bool changed = true;
        while (changed && facs.size() >= 2) {
            changed = false;
            for (size_t i = 0; i + 1 < facs.size(); ++i) {
                u128 prod = static_cast<u128>(facs[i]) * facs[i + 1];
                if (prod <= 65536ULL) {
                    u64 p64 = static_cast<u64>(prod);
                    if (pool.has(p64) || (p64 <= SmallCostTable::MAX_SMALL && tbl.dist[p64] <= 2)) {
                        facs[i] = p64;
                        facs.erase(facs.begin() + static_cast<ptrdiff_t>(i + 1));
                        changed = true;
                        break;
                    }
                }
            }
        }
        if (facs.size() < 2) continue;

        // Score deduplicated leaves + (facs.size() - 1) multiplications
        double c = sh_c + static_cast<double>(facs.size() - 1);
        std::unordered_set<u64> uniq_f;
        for (u64 f : facs) {
            if (uniq_f.insert(f).second) c += factor_cost(f);
        }
        if (c < best.est_cost) {
            best.valid = true;
            best.shift = sh;
            best.U = U;
            best.factors = std::move(facs);
            best.est_cost = c;
        }
    }
    return best;
}

// ============================================================================
// Main Recursive Target-to-Target & Rational-Ratio DAG Solver (v5)
// ============================================================================
inline void solve_target_dag_v5(ValuePool& pool,
                                const SmallCostTable& tbl,
                                const std::vector<u64>& targets,
                                const std::vector<MdlHub>& hubs_mdl,
                                int max_hubs = 10,
                                int beam_width = 20,
                                int num_regs = 48,
                                bool tight_mode = false) {
    (void)num_regs;
    std::vector<u64> T;
    T.reserve(targets.size());
    for (u64 t : targets) {
        if (t >= 1 && t <= pool.limit && !pool.has(t)) T.push_back(t);
    }
    if (T.empty()) return;
    std::sort(T.begin(), T.end());
    T.erase(std::unique(T.begin(), T.end()), T.end());
    const u64 limit = pool.limit;

    BankContext ctx;
    ctx.build(pool.vals, limit, 5);
    DagOffsetBank bank;
    bank.build_from_pool(pool, limit);

    auto promote_all = [&](size_t prev_sz) {
        for (size_t k = prev_sz; k < pool.vals.size(); ++k) {
            bank.promote(pool.vals[k]);
        }
        if (pool.vals.size() > prev_sz + 3) {
            // Keep BankContext compact (<= 24 small/medium anchors for register hygiene)
            std::vector<u64> bv;
            std::unordered_set<u64> seen;
            for (u64 sv : pool.starts) if (seen.insert(sv).second) bv.push_back(sv);
            for (u64 v : pool.vals) {
                if (v <= 65536ULL && seen.insert(v).second && bv.size() < 24) bv.push_back(v);
            }
            ctx.build(bv, limit, 5);
        }
    };

    // 1. Discover rational-ratio hubs & shifted Pollard-Rho shared cofactors (+ top MDL hubs!)
    int eff_hubs = tight_mode ? std::min(max_hubs, 5) : max_hubs;
    auto rat_hubs = discover_rational_and_cofactor_hubs_v5(T, limit, pool, bank, ctx, tbl, eff_hubs);

    // Also evaluate top MDL hubs and merge if strongly net-positive
    std::vector<u64> selected_hubs;
    {
        std::unordered_set<u64> seen_h;
        for (const auto& rh : rat_hubs) {
            if (seen_h.insert(rh.H).second) selected_hubs.push_back(rh.H);
        }
        for (size_t hi = 0; hi < std::min<size_t>(hubs_mdl.size(), 4); ++hi) {
            if (hubs_mdl[hi].mdl >= 12.0 && hubs_mdl[hi].d >= 128ULL && hubs_mdl[hi].d <= limit) {
                if (seen_h.insert(hubs_mdl[hi].d).second &&
                    static_cast<int>(selected_hubs.size()) < eff_hubs + 2) {
                    selected_hubs.push_back(hubs_mdl[hi].d);
                }
            }
        }
        std::sort(selected_hubs.begin(), selected_hubs.end());
    }

    // 2. Emit selected hubs ascending (reusing earlier hubs via q*H_prev +- r!)
    for (u64 H : selected_hubs) {
        if (pool.has(H)) continue;
        size_t prev_sz = pool.vals.size();
        // Check if H connects cheaply to an already-built hub/value in pool
        u64 best_p = 0, best_q = 1;
        i64 best_r = 0;
        double best_c = est_mult_cost_v5(H, pool, bank, ctx, tbl) - 0.5;
        for (u64 V : pool.vals) {
            if (V < 64ULL || V >= H * 2ULL) continue;
            u64 q = 0;
            i64 r = 0;
            signed_divmod_safe(H, V, limit, q, r);
            if (q >= 1 && q <= 4096ULL) {
                u64 ar = static_cast<u64>(r >= 0 ? r : -r);
                if (ar < H / 4ULL) {
                    double c = (q == 1 ? 0.0 : (1.0 + est_offset_cost_v4(q, bank, tbl, 2))) +
                               (ar == 0 ? 0.0 : (1.0 + est_offset_cost_v4(ar, bank, tbl, 2)));
                    if (c < best_c) { best_c = c; best_p = V; best_q = q; best_r = r; }
                }
            }
        }
        if (best_p > 0) {
            u64 cur = best_p;
            if (best_q > 1) {
                emit_offset_smart_v4(pool, bank, ctx, tbl, best_q, beam_width);
                if (pool.emit_mul(best_q, best_p)) cur = best_q * best_p;
            }
            if (best_r != 0 && pool.has(cur)) {
                u64 ar = static_cast<u64>(best_r > 0 ? best_r : -best_r);
                emit_offset_smart_v4(pool, bank, ctx, tbl, ar, beam_width);
                if (best_r > 0) pool.emit_add(cur, ar);
                else pool.emit_sub(cur, ar);
            }
        }
        if (!pool.has(H)) {
            emit_mult_smart_v5(pool, bank, ctx, tbl, H, beam_width);
        }
        if (!pool.has(H)) pool.ensure_value(H, tbl);
        promote_all(prev_sz);
    }

    auto est_small_cost = [&](u64 v) -> double {
        if (v == 0) return 0.0;
        return std::min(est_offset_cost_v4(v, bank, tbl, 2), v2_est_cost(v, pool, ctx, tbl));
    };

    // 3. Emit targets in ascending order via dynamic minimum-cost DAG derivation!
    for (u64 t : T) {
        if (pool.has(t) || pool.add_checked(t)) {
            bank.promote(t);
            continue;
        }
        size_t prev_sz = pool.vals.size();

        // Fast 0/1/2-op DagOffsetBank hit
        auto pl_fast = plan_offset_v4(t, bank, 2);
        if (pl_fast.cost <= 2 && emit_offset_plan_v4(pool, bank, pl_fast)) {
            promote_all(prev_sz);
            continue;
        }

        double best_c = v2_est_cost(t, pool, ctx, tbl);
        int best_mode = 0; // 1=direct, 2=premul, 3=rational, 4=prod, 5=shifted_factor
        u64 best_V = 0, best_V2 = 0, best_q = 1, best_p = 1;
        i64 best_dpre = 0, best_dpost = 0;
        ShiftedFactorPlanV5 best_sf;

        // Collect large pool values (hubs, already-built targets, intermediates >= 128)
        std::vector<u64> big_v;
        big_v.reserve(pool.vals.size());
        for (u64 V : pool.vals) {
            if (V >= 128ULL) big_v.push_back(V);
        }

        for (u64 V : big_v) {
            // Mode 1 & 2: Direct & Pre-Mul shift: t = q * V + r  or  t = q * (V + d_pre) + d_post
            if (t * 2ULL >= V) {
                u64 q = 0;
                i64 r = 0;
                signed_divmod_safe(t, V, limit, q, r);
                if (q >= 1) {
                    u64 ar = static_cast<u64>(r >= 0 ? r : -r);
                    if (ar < t / 3ULL) {
                        double qc = (q == 1) ? 0.0 : (1.0 + est_mult_cost_v5(q, pool, bank, ctx, tbl));
                        if (qc < best_c) {
                            double rc = (ar == 0) ? 0.0 : (1.0 + est_small_cost(ar));
                            if (qc + rc < best_c) {
                                best_c = qc + rc;
                                best_mode = 1;
                                best_V = V;
                                best_q = q;
                                best_dpost = r;
                            }
                            if (q >= 2 && q <= 1048576ULL && ar >= 4) {
                                i64 sq = static_cast<i64>(q);
                                i64 d0 = (r >= 0) ? (r + sq / 2) / sq : -((-r + sq / 2) / sq);
                                for (i64 dd = d0 - 1; dd <= d0 + 1; ++dd) {
                                    if (dd == 0) continue;
                                    bool ok = (dd > 0) ? (V <= limit - static_cast<u64>(dd))
                                                       : (V > static_cast<u64>(-dd));
                                    if (!ok) continue;
                                    u64 V2 = (dd > 0) ? (V + static_cast<u64>(dd)) : (V - static_cast<u64>(-dd));
                                    if (static_cast<u128>(q) * V2 > limit) continue;
                                    i64 e = r - dd * sq;
                                    u64 ad = static_cast<u64>(dd > 0 ? dd : -dd);
                                    u64 ae = static_cast<u64>(e >= 0 ? e : -e);
                                    if (ad >= V / 4ULL) continue;
                                    double cf = (1.0 + est_small_cost(ad)) + qc +
                                                (ae == 0 ? 0.0 : (1.0 + est_small_cost(ae)));
                                    if (cf < best_c) {
                                        best_c = cf;
                                        best_mode = 2;
                                        best_V = V;
                                        best_q = q;
                                        best_dpre = dd;
                                        best_dpost = e;
                                    }
                                }
                            }
                        }
                    }
                }
            }

            // Mode 3: Rational-Ratio Edge: t = p * ((V + d_pre) / q) + d_post (q <= 32)
            if (V >= 1024ULL && t * 32ULL >= V && t <= V * 4096ULL) {
                for (u64 q = 2; q <= 32; ++q) {
                    u64 rem = V % q;
                    i64 dpre = 0;
                    if (rem != 0) {
                        if (rem <= q - rem) dpre = -static_cast<i64>(rem);
                        else dpre = static_cast<i64>(q - rem);
                    }
                    if (dpre < 0 && V <= static_cast<u64>(-dpre)) continue;
                    if (dpre > 0 && V > limit - static_cast<u64>(dpre)) continue;
                    u64 Vadj = (dpre >= 0) ? (V + static_cast<u64>(dpre)) : (V - static_cast<u64>(-dpre));
                    u64 U = Vadj / q;
                    if (U < 64ULL) continue;
                    u64 p = 0;
                    i64 e = 0;
                    signed_divmod_safe(t, U, limit, p, e);
                    if (p < 1 || p > 4096ULL || std::gcd(p, q) > 1) continue;
                    u64 ae = static_cast<u64>(e >= 0 ? e : -e);
                    if (ae > 4096ULL || ae >= U / 4ULL) continue;
                    double c = (dpre == 0 ? 0.0 : (1.0 + est_small_cost(static_cast<u64>(dpre > 0 ? dpre : -dpre)))) +
                               (1.0 + est_small_cost(q)) +
                               (p == 1 ? 0.0 : (1.0 + est_mult_cost_v5(p, pool, bank, ctx, tbl))) +
                               (ae == 0 ? 0.0 : (1.0 + est_small_cost(ae)));
                    if (c < best_c) {
                        best_c = c;
                        best_mode = 3;
                        best_V = V;
                        best_p = p;
                        best_q = q;
                        best_dpre = dpre;
                        best_dpost = e;
                    }
                }
            }
        }

        // Mode 4: Product of two large values: t = q * V_a * V_b + r (q in {1..16})
        if (t >= 100000ULL && big_v.size() >= 2) {
            std::vector<u64> bv_top = big_v;
            if (bv_top.size() > 72) {
                std::sort(bv_top.rbegin(), bv_top.rend());
                bv_top.resize(72);
            }
            for (size_t i = 0; i < bv_top.size(); ++i) {
                u64 va = bv_top[i];
                if (va > t / 64ULL) continue;
                for (size_t j = i; j < bv_top.size(); ++j) {
                    u64 vb = bv_top[j];
                    u128 p128 = static_cast<u128>(va) * vb;
                    if (p128 > limit || p128 > static_cast<u128>(t) * 2ULL) continue;
                    u64 P = static_cast<u64>(p128);
                    u64 q = 0;
                    i64 r = 0;
                    signed_divmod_safe(t, P, limit, q, r);
                    if (q < 1 || q > 16ULL) continue;
                    u64 ar = static_cast<u64>(r >= 0 ? r : -r);
                    if (ar > 4096ULL || ar >= P / 16ULL) continue;
                    double c = 1.0 + (q == 1 ? 0.0 : (1.0 + est_small_cost(q))) +
                               (ar == 0 ? 0.0 : (1.0 + est_small_cost(ar)));
                    if (c < best_c) {
                        best_c = c;
                        best_mode = 4;
                        best_V = va;
                        best_V2 = vb;
                        best_q = q;
                        best_dpost = r;
                    }
                }
            }
        }

        // Mode 5: Shifted smooth/semi-smooth factorization (only if best_c > 3.5!)
        if (best_c > 3.5) {
            auto sf = eval_shifted_factor_v5(t, limit, pool, bank, ctx, tbl, best_c - 0.1);
            if (sf.valid && sf.est_cost < best_c) {
                best_c = sf.est_cost;
                best_mode = 5;
                best_sf = std::move(sf);
            }
        }

        // Emit winning mode
        if (best_mode == 1) {
            u64 cur = best_V;
            if (best_q > 1) {
                emit_mult_smart_v5(pool, bank, ctx, tbl, best_q, beam_width);
                if (pool.emit_mul(best_q, best_V)) cur = best_q * best_V;
            }
            if (best_dpost != 0 && pool.has(cur)) {
                u64 ar = static_cast<u64>(best_dpost > 0 ? best_dpost : -best_dpost);
                emit_offset_smart_v4(pool, bank, ctx, tbl, ar, beam_width);
                if (best_dpost > 0) pool.emit_add(cur, ar);
                else pool.emit_sub(cur, ar);
            }
        } else if (best_mode == 2) {
            u64 ad = static_cast<u64>(best_dpre > 0 ? best_dpre : -best_dpre);
            u64 V2 = (best_dpre > 0) ? (best_V + ad) : (best_V - ad);
            if (!pool.has(V2)) {
                emit_offset_smart_v4(pool, bank, ctx, tbl, ad, beam_width);
                if (best_dpre > 0) pool.emit_add(best_V, ad);
                else pool.emit_sub(best_V, ad);
            }
            u64 cur = V2;
            if (best_q > 1 && pool.has(V2)) {
                emit_mult_smart_v5(pool, bank, ctx, tbl, best_q, beam_width);
                if (pool.emit_mul(best_q, V2)) cur = best_q * V2;
            }
            if (best_dpost != 0 && pool.has(cur)) {
                u64 ae = static_cast<u64>(best_dpost > 0 ? best_dpost : -best_dpost);
                emit_offset_smart_v4(pool, bank, ctx, tbl, ae, beam_width);
                if (best_dpost > 0) pool.emit_add(cur, ae);
                else pool.emit_sub(cur, ae);
            }
        } else if (best_mode == 3) {
            u64 cur = best_V;
            if (best_dpre != 0) {
                u64 ad = static_cast<u64>(best_dpre > 0 ? best_dpre : -best_dpre);
                emit_offset_smart_v4(pool, bank, ctx, tbl, ad, beam_width);
                if (best_dpre > 0) { if (pool.emit_add(cur, ad)) cur += ad; }
                else { if (pool.emit_sub(cur, ad)) cur -= ad; }
            }
            emit_offset_smart_v4(pool, bank, ctx, tbl, best_q, beam_width);
            if (pool.has(cur) && pool.emit_div(cur, best_q)) {
                cur /= best_q;
                if (best_p > 1) {
                    emit_mult_smart_v5(pool, bank, ctx, tbl, best_p, beam_width);
                    if (pool.emit_mul(cur, best_p)) cur *= best_p;
                }
                if (best_dpost != 0 && pool.has(cur)) {
                    u64 ae = static_cast<u64>(best_dpost > 0 ? best_dpost : -best_dpost);
                    emit_offset_smart_v4(pool, bank, ctx, tbl, ae, beam_width);
                    if (best_dpost > 0) pool.emit_add(cur, ae);
                    else pool.emit_sub(cur, ae);
                }
            }
        } else if (best_mode == 4) {
            if (pool.emit_mul(best_V, best_V2)) {
                u64 cur = best_V * best_V2;
                if (best_q > 1) {
                    emit_offset_smart_v4(pool, bank, ctx, tbl, best_q, beam_width);
                    if (pool.emit_mul(best_q, cur)) cur *= best_q;
                }
                if (best_dpost != 0 && pool.has(cur)) {
                    u64 ae = static_cast<u64>(best_dpost > 0 ? best_dpost : -best_dpost);
                    emit_offset_smart_v4(pool, bank, ctx, tbl, ae, beam_width);
                    if (best_dpost > 0) pool.emit_add(cur, ae);
                    else pool.emit_sub(cur, ae);
                }
            }
        } else if (best_mode == 5 && best_sf.valid) {
            std::sort(best_sf.factors.rbegin(), best_sf.factors.rend());
            u64 acc = 1;
            bool ok = true;
            for (u64 f : best_sf.factors) {
                if (!pool.has(f)) {
                    if (!emit_mult_smart_v5(pool, bank, ctx, tbl, f, beam_width)) {
                        ok = false;
                        break;
                    }
                }
                if (acc == 1) acc = f;
                else {
                    if (!pool.emit_mul(acc, f)) { ok = false; break; }
                    acc *= f;
                    bank.promote(acc);
                }
            }
            if (ok && pool.has(best_sf.U) && best_sf.shift != 0) {
                u64 ash = static_cast<u64>(best_sf.shift > 0 ? best_sf.shift : -best_sf.shift);
                emit_offset_smart_v4(pool, bank, ctx, tbl, ash, beam_width);
                if (best_sf.shift > 0) pool.emit_sub(best_sf.U, ash);
                else pool.emit_add(best_sf.U, ash);
            }
        }

        if (!pool.has(t)) {
            synthesize_via_bank_beam(pool, ctx, tbl, t, beam_width, 12, false);
            if (!pool.has(t)) pool.ensure_value(t, tbl);
        }
        promote_all(prev_sz);
    }
}

}  // namespace struct_solver
