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
#include "recursive_hub_v2.hpp"
#include "rational_hub_v3.hpp"
#include "offset_compress_v4.hpp"
#include "multi_hub_v4.hpp"

namespace struct_solver {

// ============================================================================
// StructSolver v4 — Component 2: Smooth & Shifted-Smooth Factor-Tree Steiner
// Solver + 2-Level Cofactor Shift + Exact-Division Shortcuts + Hybrid Mixed
// ============================================================================

inline u64 limit_div_safe(u64 limit, u64 p) noexcept {
    return (p == 0) ? 0 : (limit / p);
}

struct FactorCandV4 {
    i64 shift = 0;                 // U = T + shift  (so T = U - shift)
    u64 U = 0;
    std::vector<u64> all_primes;   // complete prime multiset of U / raw_cof (for popularity discovery)
    u64 raw_cof = 1;               // unfactored cofactor > p_trial (if any)

    // Resolved split after global popularity is known:
    std::vector<u64> shared_bag;   // primes entering shared Steiner DAG
    u64 sp = 1;                    // product of shared_bag
    u64 cof = 1;                   // unshared cofactor (built directly, via 2-level smooth shift, or split)

    // Optional 2nd-level smooth shift on cof: cof + shift2 = prod(bag2) * cof2
    bool has_lvl2 = false;
    i64 shift2 = 0;
    std::vector<u64> bag2;
    u64 cof2 = 1;

    double score = 1e18;
};

// Fast complete factorization up to p_trial (default 8192) + shared big atoms + bounded Pollard-Rho.
inline void factor_semi_smooth_v4(u64 n,
                                  u64 p_trial,
                                  u64 rho_cap,
                                  const std::vector<u64>& extra_primes,
                                  std::vector<u64>& factors_out,
                                  u64& cof_out) {
    factors_out.clear();
    cof_out = 1;
    if (n <= 1) return;

    u64 rem = n;
    for (u64 ep : extra_primes) {
        if (ep <= p_trial || ep > rem) continue;
        while (rem % ep == 0) {
            factors_out.push_back(ep);
            rem /= ep;
        }
    }

    const auto& primes = small_primes_16k();
    for (uint32_t sp : primes) {
        if (sp > p_trial || static_cast<u64>(sp) * sp > rem) break;
        if (rem % sp == 0) {
            while (rem % sp == 0) {
                factors_out.push_back(sp);
                rem /= sp;
            }
        }
    }

    if (rem <= 1) return;
    if (rem <= p_trial) {
        factors_out.push_back(rem);
        return;
    }
    if (is_prime(rem)) {
        cof_out = rem;
        return;
    }

    if (rem <= rho_cap) {
        std::vector<u64> rem_f;
        factor_rec(rem, rem_f, 4000);
        std::sort(rem_f.begin(), rem_f.end());
        for (u64 f : rem_f) {
            if (f <= p_trial) factors_out.push_back(f);
            else if (cof_out == 1) cof_out = f;
            else factors_out.push_back(f);
        }
    } else {
        cof_out = rem;
    }
}

// Resolve a FactorCandV4 into (shared_bag, cof) given global prime popularity `pfreq`,
// strictly separating genuinely shared/small primes from unshared large primes!
inline double resolve_and_score_cand_v4(FactorCandV4& c,
                                        const std::unordered_map<u64, int>& pfreq,
                                        const std::unordered_set<u64>& start_set,
                                        const SmallCostTable& tbl,
                                        u64 limit) {
    c.shared_bag.clear();
    c.sp = 1;
    c.cof = c.raw_cof;
    c.has_lvl2 = false;
    c.bag2.clear();
    c.shift2 = 0;
    c.cof2 = 1;

    auto est_small = [&](u64 v) -> double {
        if (v == 0) return 0.0;
        if (start_set.count(v)) return 0.0;
        if (v <= SmallCostTable::MAX_SMALL && tbl.dist[v] < 255) return static_cast<double>(tbl.dist[v]);
        return 1.8 + 0.34 * bit_len(v);
    };

    std::vector<u64> unshared_primes;
    for (u64 p : c.all_primes) {
        int gf = 0;
        auto it = pfreq.find(p);
        if (it != pfreq.end()) gf = it->second;

        bool is_shared = (p <= 23) ||
                         (p <= 67 && gf >= 2) ||
                         (p <= 16384 && gf >= 2) ||
                         (gf >= 2) ||
                         start_set.count(p) ||
                         (p <= 109 && tbl.dist[p] <= 2);
        if (is_shared) {
            c.shared_bag.push_back(p);
            c.sp *= p;
        } else {
            unshared_primes.push_back(p);
        }
    }

    // Decide whether unshared_primes should stay as separate leaves or fold into c.cof:
    // If folding into cof gives a cheaper single Bank-Beam/2-level-shift value, fold them!
    // Otherwise keep individual medium primes ONLY if they are strictly cheaper than folding.
    u64 folded = c.cof;
    bool fold_overflow = false;
    for (u64 p : unshared_primes) {
        if (folded > limit / p) { fold_overflow = true; break; }
        folded *= p;
    }

    if (!unshared_primes.empty()) {
        double cost_sep = (c.cof > 1 ? (est_small(c.cof) + 1.0) : 0.0);
        for (u64 p : unshared_primes) cost_sep += est_small(p) + 1.0;
        double cost_fold = fold_overflow ? 1e9 : (est_small(folded) + (c.shared_bag.empty() ? 0.0 : 1.0));
        if (cost_fold <= cost_sep + 0.25) {
            c.cof = folded;
        } else {
            for (u64 p : unshared_primes) {
                c.shared_bag.push_back(p);
                c.sp *= p;
            }
        }
    }

    double sc = 0.0;
    u64 ac = static_cast<u64>(c.shift >= 0 ? c.shift : -c.shift);
    if (ac > 0) {
        sc += 1.0 + est_small(ac) * 0.85;
    }

    // Score shared_bag (each factor costs ~0.50..0.78 ops after Steiner contraction + amortized leaf build)
    std::unordered_map<u64, int> lexp;
    for (u64 p : c.shared_bag) lexp[p]++;
    for (const auto& [p, e] : lexp) {
        int gf = 1;
        auto it = pfreq.find(p);
        if (it != pfreq.end()) gf = std::max(1, it->second);
        double leaf_amort = (p <= 23 || start_set.count(p))
                                ? 0.0
                                : (est_small(p) / static_cast<double>(std::min(gf, 5)));
        double mul_c = (p <= 19) ? 0.50 : ((p <= 67) ? 0.62 : 0.78);
        sc += leaf_amort + mul_c + 0.50 * static_cast<double>(e - 1);
    }

    // Score c.cof (and test fast 2-level smooth shift on c.cof when 256 < c.cof <= 10^9!)
    if (c.cof > 1) {
        double direct_cof = est_small(c.cof) + (c.shared_bag.empty() ? 0.0 : 1.0);
        double best_cof = direct_cof;

        if (c.cof > 256 && c.cof <= 1000000000ULL) {
            const auto& primes = small_primes_16k();
            int best_d = 0;
            std::vector<u64> best_b2;
            u64 best_c2 = c.cof;
            for (int d = 1; d <= 32; ++d) {
                for (int sgn : {-1, +1}) {
                    if (sgn < 0 && c.cof <= static_cast<u64>(d) + 1) continue;
                    if (sgn > 0 && c.cof > limit - static_cast<u64>(d)) continue;
                    u64 U2 = (sgn > 0) ? (c.cof + static_cast<u64>(d)) : (c.cof - static_cast<u64>(d));
                    u64 rem = U2;
                    std::vector<u64> b2;
                    for (uint32_t sp : primes) {
                        if (sp > 67 || static_cast<u64>(sp) * sp > rem) break;
                        while (rem % sp == 0) { b2.push_back(sp); rem /= sp; }
                    }
                    if (rem > 1 && rem <= 67) { b2.push_back(rem); rem = 1; }
                    if (rem > 1 && pfreq.count(rem) && pfreq.at(rem) >= 2) { b2.push_back(rem); rem = 1; }
                    if (rem == 1 && b2.size() >= 2) {
                        double l2c = 1.0 + est_small(static_cast<u64>(d)) * 0.75 +
                                     0.58 * static_cast<double>(b2.size()) +
                                     (c.shared_bag.empty() ? 0.0 : 1.0);
                        if (l2c + 0.35 < best_cof) {
                            best_cof = l2c;
                            best_d = sgn * d;
                            best_b2 = std::move(b2);
                            best_c2 = 1;
                        }
                    }
                }
            }
            if (best_d != 0) {
                c.has_lvl2 = true;
                c.shift2 = best_d;
                c.bag2 = std::move(best_b2);
                c.cof2 = best_c2;
            }
        }
        sc += best_cof;
    }

    if (!c.shared_bag.empty() && c.cof == 1) sc = std::max(0.0, sc - 0.35);
    c.score = sc;
    return sc;
}

// ============================================================================
// Main Smooth & Shifted-Smooth Factor-Tree Steiner Solver (v4)
// ============================================================================
inline void solve_factor_tree_v4(ValuePool& pool,
                                 const SmallCostTable& tbl,
                                 const std::vector<u64>& targets,
                                 const std::vector<MdlHub>& hubs,
                                 int max_contractions = 28,
                                 int beam_width = 20,
                                 int num_regs = 48,
                                 bool tight_mode = false) {
    (void)num_regs;
    std::vector<u64> missing;
    for (u64 t : targets) {
        if (t >= 1 && t <= pool.limit && !pool.has(t)) missing.push_back(t);
    }
    if (missing.empty()) return;
    std::sort(missing.begin(), missing.end());
    missing.erase(std::unique(missing.begin(), missing.end()), missing.end());
    const size_t nM = missing.size();

    std::unordered_set<u64> start_set(pool.starts.begin(), pool.starts.end());

    // 1. Pairwise target GCDs + strong MDL hubs -> global shared big atoms!
    std::vector<u64> global_big_atoms;
    {
        std::unordered_set<u64> gset;
        for (size_t i = 0; i < nM; ++i) {
            for (size_t j = i + 1; j < nM; ++j) {
                u64 g = std::gcd(missing[i], missing[j]);
                if (g > 8192 && g < missing[j]) {
                    auto gf = factorize(g);
                    for (const auto& [p, e] : gf) {
                        (void)e;
                        if (p > 8192 && gset.insert(p).second) global_big_atoms.push_back(p);
                    }
                }
            }
        }
        for (size_t hi = 0; hi < std::min<size_t>(hubs.size(), 4); ++hi) {
            if (hubs[hi].mdl >= 14.0 && hubs[hi].d > 64 && hubs[hi].d <= pool.limit) {
                if (gset.insert(hubs[hi].d).second) global_big_atoms.push_back(hubs[hi].d);
            }
        }
        std::sort(global_big_atoms.begin(), global_big_atoms.end());
    }

    // 2. Full unshifted exact factorization (p <= 8192 + Pollard-Rho <= 10^13)
    std::vector<FactorCandV4> unshifted(nM);
    std::unordered_map<u64, int> pfreq_pass1;
    for (size_t i = 0; i < nM; ++i) {
        unshifted[i].shift = 0;
        unshifted[i].U = missing[i];
        factor_semi_smooth_v4(missing[i], 8192, 10000000000000ULL, global_big_atoms,
                              unshifted[i].all_primes, unshifted[i].raw_cof);
        std::unordered_set<u64> uniq_p(unshifted[i].all_primes.begin(), unshifted[i].all_primes.end());
        if (unshifted[i].raw_cof > 1) uniq_p.insert(unshifted[i].raw_cof);
        for (u64 p : uniq_p) pfreq_pass1[p]++;
    }

    // Build compact L1 sieve prime table: primes <= 109 + ALL shared unshifted primes <= 8192!
    std::vector<uint32_t> sieve_primes;
    std::vector<uint16_t> sieve_logp;
    {
        const auto& all_p = small_primes_16k();
        for (uint32_t p : all_p) {
            if (p > 8192) break;
            if (p <= 109 || (pfreq_pass1.count(p) && pfreq_pass1[p] >= 2)) {
                sieve_primes.push_back(p);
                sieve_logp.push_back(static_cast<uint16_t>(std::lround(16.0 * std::log2(static_cast<double>(p)))));
            }
        }
    }

    // 3. Pass 1: Shifted-smooth L1 sieve (|d| <= 512..1024 + all |d| <= 48 + start shifts)
    std::vector<std::vector<FactorCandV4>> all_cands(nM);
    std::unordered_map<u64, int> pfreq_pass2;

    for (size_t i = 0; i < nM; ++i) {
        u64 T = missing[i];
        resolve_and_score_cand_v4(unshifted[i], pfreq_pass1, start_set, tbl, pool.limit);
        all_cands[i].push_back(unshifted[i]);

        if (unshifted[i].cof > 32 && T >= 128) {
            int W = (bit_len(T) >= 42) ? 1024 : 512;
            if (static_cast<u64>(W) >= T / 2) W = static_cast<int>(std::max<u64>(8, T / 4));
            u64 lo = (T > static_cast<u64>(W)) ? (T - static_cast<u64>(W)) : 1ULL;
            u64 hi = std::min(pool.limit, T + static_cast<u64>(W));
            size_t len = static_cast<size_t>(hi - lo + 1);

            std::vector<uint16_t> log_acc(len, 0);
            for (size_t pi = 0; pi < sieve_primes.size(); ++pi) {
                u64 p = sieve_primes[pi];
                uint16_t lp = sieve_logp[pi];
                u64 pk = p;
                while (true) {
                    u64 rem = lo % pk;
                    size_t off = (rem == 0) ? 0 : static_cast<size_t>(pk - rem);
                    for (size_t idx = off; idx < len; idx += static_cast<size_t>(pk)) {
                        log_acc[idx] += lp;
                    }
                    if (pk > 2048 || pk > limit_div_safe(pool.limit, p)) break;
                    pk *= p;
                }
            }

            double base_b = std::log2(static_cast<double>(T));
            std::vector<std::pair<float, size_t>> ranked;
            ranked.reserve(len);
            for (size_t idx = 0; idx < len; ++idx) {
                u64 U = lo + idx;
                if (U == T) continue;
                u64 ac = (U > T) ? (U - T) : (T - U);
                float rem_b = static_cast<float>(base_b - static_cast<double>(log_acc[idx]) / 16.0);
                float sc_sh = (ac <= SmallCostTable::MAX_SMALL && tbl.dist[ac] < 255)
                                  ? (1.8f * static_cast<float>(tbl.dist[ac]))
                                  : 7.0f;
                ranked.emplace_back(rem_b + sc_sh, idx);
            }
            size_t keep = std::min<size_t>(ranked.size(), 18);
            if (keep > 0) {
                std::nth_element(ranked.begin(), ranked.begin() + keep, ranked.end());
                ranked.resize(keep);
            }

            std::vector<size_t> to_check;
            std::vector<uint8_t> seen_idx(len, 0);
            auto push_idx = [&](size_t idx) {
                if (idx < len && !seen_idx[idx] && (lo + idx) != T) {
                    seen_idx[idx] = 1;
                    to_check.push_back(idx);
                }
            };
            for (int d = 1; d <= 48; ++d) {
                if (T + static_cast<u64>(d) <= hi) push_idx(static_cast<size_t>(T + static_cast<u64>(d) - lo));
                if (T > static_cast<u64>(d) && T - static_cast<u64>(d) >= lo) push_idx(static_cast<size_t>(T - static_cast<u64>(d) - lo));
            }
            for (u64 sv : pool.starts) {
                if (sv <= static_cast<u64>(W)) {
                    if (T + sv <= hi) push_idx(static_cast<size_t>(T + sv - lo));
                    if (T > sv && T - sv >= lo) push_idx(static_cast<size_t>(T - sv - lo));
                }
            }
            for (const auto& [sc, idx] : ranked) { (void)sc; push_idx(idx); }

            for (size_t idx : to_check) {
                u64 U = lo + idx;
                i64 sh = static_cast<i64>(U) - static_cast<i64>(T);
                FactorCandV4 fc;
                fc.shift = sh;
                fc.U = U;
                factor_semi_smooth_v4(U, 8192, 5000000000ULL, global_big_atoms, fc.all_primes, fc.raw_cof);
                resolve_and_score_cand_v4(fc, pfreq_pass1, start_set, tbl, pool.limit);
                all_cands[i].push_back(std::move(fc));
            }

            std::sort(all_cands[i].begin(), all_cands[i].end(), [](const FactorCandV4& a, const FactorCandV4& b) {
                return a.score < b.score;
            });
            if (all_cands[i].size() > 5) all_cands[i].resize(5);
        }

        // Accumulate Pass-2 prime popularity across top-3 candidates per target
        std::unordered_set<u64> t_seen;
        for (size_t k = 0; k < std::min<size_t>(all_cands[i].size(), 3); ++k) {
            for (u64 p : all_cands[i][k].all_primes) {
                if (t_seen.insert(p).second) pfreq_pass2[p]++;
            }
            if (all_cands[i][k].raw_cof > 1 && t_seen.insert(all_cands[i][k].raw_cof).second) {
                pfreq_pass2[all_cands[i][k].raw_cof]++;
            }
        }
    }

    // 4. Pass 2: Re-resolve and select globally aligned best factorization per target!
    std::vector<FactorCandV4> chosen(nM);
    for (size_t i = 0; i < nM; ++i) {
        size_t best_k = 0;
        double best_sc = 1e18;
        for (size_t k = 0; k < all_cands[i].size(); ++k) {
            double sc = resolve_and_score_cand_v4(all_cands[i][k], pfreq_pass2, start_set, tbl, pool.limit);
            if (sc < best_sc) { best_sc = sc; best_k = k; }
        }
        chosen[i] = all_cands[i][best_k];
    }

    // 4b. Pairwise GCD across remaining large cofactors > 257 (catches newly aligned shifted targets!)
    {
        std::unordered_set<u64> shared_cofs;
        for (size_t i = 0; i < nM; ++i) {
            if (chosen[i].cof <= 257 || chosen[i].has_lvl2) continue;
            for (size_t j = i + 1; j < nM; ++j) {
                if (chosen[j].cof <= 257 || chosen[j].has_lvl2) continue;
                u64 g = std::gcd(chosen[i].cof, chosen[j].cof);
                if (g >= 17) {
                    auto gf = factorize(g);
                    for (const auto& [p, e] : gf) {
                        (void)e;
                        if (p >= 17) shared_cofs.insert(p);
                    }
                }
            }
        }
        for (u64 p : shared_cofs) {
            for (size_t i = 0; i < nM; ++i) {
                if (chosen[i].has_lvl2) continue;
                while (chosen[i].cof >= p && chosen[i].cof % p == 0) {
                    chosen[i].cof /= p;
                    chosen[i].shared_bag.push_back(p);
                    chosen[i].sp *= p;
                }
            }
        }
    }

    // 5. Exact-Division Shortcuts between factored targets: U_j = (U_i / q) * p!
    struct DivShortcut {
        int parent = -1;
        u64 p = 1;
        u64 q = 1;
        int ops = 99;
    };
    std::vector<DivShortcut> shortcuts(nM);
    {
        std::vector<size_t> uord(nM);
        std::iota(uord.begin(), uord.end(), 0);
        std::sort(uord.begin(), uord.end(), [&](size_t a, size_t b) {
            return chosen[a].U < chosen[b].U;
        });
        for (size_t jj = 1; jj < nM; ++jj) {
            size_t j = uord[jj];
            u64 Uj = chosen[j].U;
            if (chosen[j].shared_bag.size() < 4 || chosen[j].cof > 1) continue;
            int raw_muls = static_cast<int>(chosen[j].shared_bag.size()) - 1;
            for (size_t ii = 0; ii < jj; ++ii) {
                size_t i = uord[ii];
                u64 Ui = chosen[i].U;
                if (Ui < 64 || Ui == Uj) continue;
                u64 g = std::gcd(Ui, Uj);
                if (g < 64) continue;
                u64 q = Ui / g;
                u64 p = Uj / g;
                if (q > 4096 || p > 4096) continue;
                int ops = 0;
                if (q > 1) ops += 1 + (q <= SmallCostTable::MAX_SMALL && tbl.dist[q] < 255 ? tbl.dist[q] : 4);
                if (p > 1) ops += 1 + (p <= SmallCostTable::MAX_SMALL && tbl.dist[p] < 255 ? tbl.dist[p] : 4);
                if (ops <= 2 && ops + 1 < raw_muls && ops < shortcuts[j].ops) {
                    shortcuts[j] = {static_cast<int>(i), p, q, ops};
                }
            }
        }
    }

    // 6. Build ONE Joint Multiplicative Steiner Plan over ALL shared_bags + lvl2 bags!
    //    (Zero bloat: ONLY build primes actually used by the Steiner plan!)
    std::vector<ProductTask> tasks;
    std::vector<int> task_for_target(nM, -1);
    std::vector<int> task_for_lvl2(nM, -1);
    std::vector<u64> extra_leaves;

    for (size_t i = 0; i < nM; ++i) {
        if (shortcuts[i].parent >= 0) {
            if (shortcuts[i].p > 1) extra_leaves.push_back(shortcuts[i].p);
            if (shortcuts[i].q > 1) extra_leaves.push_back(shortcuts[i].q);
            continue;
        }
        if (chosen[i].shared_bag.size() >= 2 && chosen[i].sp <= pool.limit) {
            task_for_target[i] = static_cast<int>(tasks.size());
            tasks.push_back({chosen[i].sp, chosen[i].shared_bag});
        } else if (chosen[i].shared_bag.size() == 1) {
            extra_leaves.push_back(chosen[i].shared_bag[0]);
        }
        if (chosen[i].has_lvl2 && chosen[i].bag2.size() >= 2) {
            u64 prod2 = 1;
            for (u64 f : chosen[i].bag2) prod2 *= f;
            if (prod2 <= pool.limit) {
                task_for_lvl2[i] = static_cast<int>(tasks.size());
                tasks.push_back({prod2, chosen[i].bag2});
            }
        }
    }

    int eff_contractions = tight_mode ? std::min(max_contractions, 14) : max_contractions;
    auto plan = build_steiner_plan(tasks, pool.vals, pool.limit, eff_contractions);

    std::vector<u64> all_leaves = plan.leaves;
    for (u64 v : extra_leaves) all_leaves.push_back(v);
    std::sort(all_leaves.begin(), all_leaves.end());
    all_leaves.erase(std::unique(all_leaves.begin(), all_leaves.end()), all_leaves.end());

    // Build small leaves (<= 4096) jointly FIRST without adding unused constants!
    std::vector<u64> sm_leaves, bg_leaves;
    for (u64 lv : all_leaves) {
        if (lv <= 4096) sm_leaves.push_back(lv);
        else bg_leaves.push_back(lv);
    }
    pool.ensure_joint_set(sm_leaves, tbl);

    // Build DagOffsetBank & lean BankContext over starts + actual Steiner leaves!
    std::vector<u64> core_b;
    std::unordered_set<u64> seen_cb;
    for (u64 sv : pool.starts) if (seen_cb.insert(sv).second) core_b.push_back(sv);
    for (u64 lv : sm_leaves) if (pool.has(lv) && seen_cb.insert(lv).second && core_b.size() < 22) core_b.push_back(lv);
    if (core_b.size() < 6) {
        std::vector<u64> tiny = {1, 2, 3, 4, 6, 8};
        pool.ensure_joint_set(tiny, tbl);
        for (u64 v : tiny) if (pool.has(v) && seen_cb.insert(v).second) core_b.push_back(v);
    }
    BankContext ctx;
    ctx.build(core_b, pool.limit, 6);
    DagOffsetBank bank;
    bank.build_from_pool(pool, pool.limit);

    if (!bg_leaves.empty()) {
        emit_offsets_joint_v4(pool, bank, ctx, tbl, bg_leaves, beam_width);
    }

    // 7. Emit Steiner contractions in topological order (promoting into DagOffsetBank!)
    for (const auto& c : plan.contractions) {
        if (pool.has(c[2])) { bank.promote(c[2]); continue; }
        if (!pool.has(c[0])) emit_offset_smart_v4(pool, bank, ctx, tbl, c[0], beam_width);
        if (!pool.has(c[1])) emit_offset_smart_v4(pool, bank, ctx, tbl, c[1], beam_width);
        if (pool.emit_mul(c[0], c[1])) bank.promote(c[2]);
    }

    // 8. Jointly emit shifts & small unshared cofactors (<= 65536) via DagOffsetBank!
    {
        std::vector<u64> small_aux;
        for (size_t i = 0; i < nM; ++i) {
            u64 ac = static_cast<u64>(chosen[i].shift >= 0 ? chosen[i].shift : -chosen[i].shift);
            if (ac > 0 && !pool.has(ac)) small_aux.push_back(ac);
            if (chosen[i].has_lvl2) {
                u64 ac2 = static_cast<u64>(chosen[i].shift2 >= 0 ? chosen[i].shift2 : -chosen[i].shift2);
                if (ac2 > 0 && !pool.has(ac2)) small_aux.push_back(ac2);
            } else if (chosen[i].cof > 1 && chosen[i].cof <= 65536 && !pool.has(chosen[i].cof)) {
                small_aux.push_back(chosen[i].cof);
            }
        }
        if (!small_aux.empty()) {
            emit_offsets_joint_v4(pool, bank, ctx, tbl, small_aux, beam_width);
        }
    }

    // Refresh BankContext with starts + top small leaves + top small contractions (<= 24 for 48-reg hygiene!)
    {
        std::vector<u64> bv;
        std::unordered_set<u64> seen;
        for (u64 sv : pool.starts) if (seen.insert(sv).second) bv.push_back(sv);
        for (u64 v : sm_leaves) if (pool.has(v) && seen.insert(v).second && bv.size() < 18) bv.push_back(v);
        for (const auto& c : plan.contractions) {
            if (pool.has(c[2]) && c[2] <= 65536 && seen.insert(c[2]).second && bv.size() < 24) bv.push_back(c[2]);
        }
        ctx.build(bv, pool.limit, 6);
    }

    // 9. Emit targets in shared-subproduct locality order (+ exact-div shortcut targets last)
    std::vector<size_t> emit_ord;
    emit_ord.reserve(nM);
    for (size_t i = 0; i < nM; ++i) if (shortcuts[i].parent < 0) emit_ord.push_back(i);
    std::sort(emit_ord.begin(), emit_ord.end(), [&](size_t a, size_t b) {
        u64 ka = (task_for_target[a] >= 0 && !plan.reduced_bags[static_cast<size_t>(task_for_target[a])].empty())
                     ? plan.reduced_bags[static_cast<size_t>(task_for_target[a])].back() : 0;
        u64 kb = (task_for_target[b] >= 0 && !plan.reduced_bags[static_cast<size_t>(task_for_target[b])].empty())
                     ? plan.reduced_bags[static_cast<size_t>(task_for_target[b])].back() : 0;
        if (ka != kb) return ka > kb;
        return chosen[a].U < chosen[b].U;
    });
    std::vector<size_t> sc_ord;
    for (size_t i = 0; i < nM; ++i) if (shortcuts[i].parent >= 0) sc_ord.push_back(i);
    std::sort(sc_ord.begin(), sc_ord.end(), [&](size_t a, size_t b) { return chosen[a].U < chosen[b].U; });
    for (size_t idx : sc_ord) emit_ord.push_back(idx);

    std::vector<u64> built_targets;
    built_targets.reserve(nM);

    auto emit_bag = [&](const std::vector<u64>& bag) -> u64 {
        u64 acc = 1;
        for (u64 f : bag) {
            if (f <= 1) continue;
            if (!pool.has(f)) emit_offset_smart_v4(pool, bank, ctx, tbl, f, beam_width);
            if (acc == 1) acc = f;
            else {
                if (pool.emit_mul(acc, f)) acc *= f;
                else return 0;
            }
        }
        return acc;
    };

    for (size_t i : emit_ord) {
        u64 T = missing[i];
        if (pool.has(T) || pool.add_checked(T)) {
            built_targets.push_back(T);
            continue;
        }

        // For hard targets with huge unshared cofactor > 4096, check if T connects cheaply to an already-built target!
        if (chosen[i].cof > 4096 && !chosen[i].has_lvl2 && !built_targets.empty()) {
            u64 best_u = 0, best_q = 1;
            i64 best_r = 0;
            int best_tc = 5;
            for (u64 u : built_targets) {
                if (u < 64) continue;
                u64 diff = (T > u) ? (T - u) : (u - T);
                if (diff < u / 4) {
                    auto pl = plan_offset_v4(diff, bank, 2);
                    if (pl.cost <= 2 && pl.cost + 1 < best_tc) {
                        best_tc = pl.cost + 1; best_u = u; best_q = 1;
                        best_r = (T > u) ? static_cast<i64>(diff) : -static_cast<i64>(diff);
                    }
                }
                if (T > u && T / u <= 4096ULL) {
                    u64 q = 0; i64 r = 0;
                    signed_divmod_safe(T, u, pool.limit, q, r);
                    if (q >= 2 && (bank.has_k(q) || bank.find_d1(q) != nullptr)) {
                        u64 ar = static_cast<u64>(r >= 0 ? r : -r);
                        auto rpl = (ar == 0) ? OffsetPlan{0, 0, {}, {}, {}, {}} : plan_offset_v4(ar, bank, 1);
                        int qc = (bank.has_k(q) ? 1 : 2) + (ar == 0 ? 0 : (rpl.cost + 1));
                        if (rpl.cost <= 1 && qc < best_tc) {
                            best_tc = qc; best_u = u; best_q = q; best_r = r;
                        }
                    }
                }
            }
            if (best_u > 0) {
                u64 base = best_u;
                if (best_q > 1) {
                    emit_offset_smart_v4(pool, bank, ctx, tbl, best_q, beam_width);
                    if (pool.emit_mul(best_q, best_u)) base = best_q * best_u;
                }
                if (pool.has(base) && best_r != 0) {
                    u64 ar = static_cast<u64>(best_r > 0 ? best_r : -best_r);
                    emit_offset_smart_v4(pool, bank, ctx, tbl, ar, beam_width);
                    if (best_r > 0) pool.emit_add(base, ar);
                    else pool.emit_sub(base, ar);
                }
                if (pool.has(T)) { built_targets.push_back(T); continue; }
            }
        }

        u64 U = chosen[i].U;
        if (!pool.has(U)) {
            if (shortcuts[i].parent >= 0) {
                u64 Ui = chosen[static_cast<size_t>(shortcuts[i].parent)].U;
                u64 p = shortcuts[i].p;
                u64 q = shortcuts[i].q;
                if (pool.has(Ui)) {
                    u64 cur = Ui;
                    if (q > 1) {
                        emit_offset_smart_v4(pool, bank, ctx, tbl, q, beam_width);
                        if (pool.emit_div(cur, q)) cur /= q;
                    }
                    if (p > 1 && pool.has(cur)) {
                        emit_offset_smart_v4(pool, bank, ctx, tbl, p, beam_width);
                        pool.emit_mul(cur, p);
                    }
                }
            }
            if (!pool.has(U)) {
                // First build shared product sp
                u64 sp_val = 1;
                if (task_for_target[i] >= 0) {
                    if (pool.has(chosen[i].sp)) sp_val = chosen[i].sp;
                    else sp_val = emit_bag(plan.reduced_bags[static_cast<size_t>(task_for_target[i])]);
                } else if (chosen[i].shared_bag.size() == 1) {
                    u64 f = chosen[i].shared_bag[0];
                    if (!pool.has(f)) emit_offset_smart_v4(pool, bank, ctx, tbl, f, beam_width);
                    sp_val = f;
                }

                // Then build cof (via 2nd-level smooth shift if available, else DagOffsetBank / Bank-Beam!)
                if (chosen[i].cof > 1 && !pool.has(U)) {
                    u64 C = chosen[i].cof;
                    if (!pool.has(C)) {
                        if (chosen[i].has_lvl2 && task_for_lvl2[i] >= 0) {
                            u64 U2 = emit_bag(plan.reduced_bags[static_cast<size_t>(task_for_lvl2[i])]);
                            if (U2 > 0 && pool.has(U2) && chosen[i].shift2 != 0) {
                                u64 ac2 = static_cast<u64>(chosen[i].shift2 > 0 ? chosen[i].shift2 : -chosen[i].shift2);
                                emit_offset_smart_v4(pool, bank, ctx, tbl, ac2, beam_width);
                                if (chosen[i].shift2 > 0) pool.emit_sub(U2, ac2);
                                else pool.emit_add(U2, ac2);
                            }
                        }
                        if (!pool.has(C)) {
                            emit_offset_smart_v4(pool, bank, ctx, tbl, C, beam_width);
                        }
                    }
                    if (pool.has(C) && sp_val > 1 && pool.has(sp_val)) {
                        pool.emit_mul(sp_val, C);
                    }
                }
            }
            if (!pool.has(U)) {
                synthesize_via_bank_beam(pool, ctx, tbl, U, beam_width, 12, false);
                if (!pool.has(U)) pool.ensure_value(U, tbl);
            }
        }

        if (chosen[i].shift != 0 && pool.has(U)) {
            u64 ac = static_cast<u64>(chosen[i].shift > 0 ? chosen[i].shift : -chosen[i].shift);
            if (!pool.has(ac)) emit_offset_smart_v4(pool, bank, ctx, tbl, ac, beam_width);
            if (chosen[i].shift > 0) pool.emit_sub(U, ac);
            else pool.emit_add(U, ac);
        }
        if (!pool.has(T)) {
            synthesize_via_bank_beam(pool, ctx, tbl, T, beam_width, 12, false);
            if (!pool.has(T)) pool.ensure_value(T, tbl);
        }
        if (pool.has(T)) built_targets.push_back(T);
    }
}

// ============================================================================
// Hybrid Mixed Mode (v4): Automatic Structured-Core Detection + Bank-Beam Handoff
// ============================================================================
inline bool solve_mixed_v4(ValuePool& pool,
                           const SmallCostTable& tbl,
                           const std::vector<u64>& targets,
                           int beam_width = 20,
                           int num_regs = 48) {
    std::vector<u64> uniq_t;
    for (u64 t : targets) if (t >= 1 && t <= pool.limit) uniq_t.push_back(t);
    std::sort(uniq_t.begin(), uniq_t.end());
    uniq_t.erase(std::unique(uniq_t.begin(), uniq_t.end()), uniq_t.end());
    if (uniq_t.size() < 8) return false;

    ValuePool probe(pool.starts, pool.limit);
    std::vector<u64> tiny = {1, 2, 3, 4, 5, 6, 8, 10, 12, 16};
    std::vector<u64> ib = pool.starts;
    for (u64 v : tiny) if (v <= pool.limit) ib.push_back(v);
    probe.ensure_joint_set(ib, tbl);

    BankContext ctx;
    ctx.build(ib, pool.limit, 5);
    DagOffsetBank bank;
    bank.build_from_pool(probe, pool.limit);

    std::vector<MultiHubClusterV4> clusters;
    discover_multi_hubs_v4(uniq_t, pool.limit, probe, bank, ctx, tbl, &clusters);

    std::unordered_set<int> struct_idx;
    std::vector<u64> anchor_hubs;
    for (const auto& cl : clusters) {
        if (cl.net_saving >= 3.0 && cl.members.size() >= 2) {
            anchor_hubs.push_back(cl.H);
            for (const auto& m : cl.members) struct_idx.insert(m.target_idx);
        }
        if (anchor_hubs.size() >= 8) break;
    }

    for (size_t i = 0; i < uniq_t.size(); ++i) {
        if (struct_idx.count(static_cast<int>(i))) continue;
        std::vector<std::pair<u64, int>> pf;
        u64 cof = trial_factor_bounded(uniq_t[i], 2048, pf);
        if (cof == 1 && pf.size() >= 2) struct_idx.insert(static_cast<int>(i));
    }

    if (struct_idx.size() < 4 || uniq_t.size() - struct_idx.size() < 4) {
        return false;
    }

    std::vector<u64> struct_t, indep_t;
    for (size_t i = 0; i < uniq_t.size(); ++i) {
        if (struct_idx.count(static_cast<int>(i))) struct_t.push_back(uniq_t[i]);
        else indep_t.push_back(uniq_t[i]);
    }

    auto hubs_st = discover_mdl_hubs(struct_t, pool.limit, 8.5, 24);
    auto atoms_st = recover_shared_atoms(struct_t, hubs_st, pool.limit);

    ValuePool p_mh(pool.starts, pool.limit);
    solve_multi_hub_v4(p_mh, tbl, struct_t, hubs_st, atoms_st, false, 8, beam_width, num_regs);

    ValuePool p_ft(pool.starts, pool.limit);
    solve_factor_tree_v4(p_ft, tbl, struct_t, hubs_st, 16, beam_width, num_regs, true);

    ValuePool& best_core = (p_ft.non_start_count() < p_mh.non_start_count()) ? p_ft : p_mh;
    pool = std::move(best_core);

    std::vector<u64> out_anchors;
    for (u64 h : anchor_hubs) {
        if (pool.has(h) && out_anchors.size() < 4) out_anchors.push_back(h);
    }

    std::vector<u64> rem_indep;
    for (u64 t : indep_t) {
        if (!pool.has(t) && !pool.try_build_in_2(t)) rem_indep.push_back(t);
    }
    int locked_cnt = static_cast<int>(uniq_t.size() - rem_indep.size());
    if (!rem_indep.empty()) {
        solve_targets_bank_beam(pool, tbl, rem_indep, 3, 24, 4, 2, beam_width,
                                out_anchors, num_regs, locked_cnt, true);
    }
    return true;
}

}  // namespace struct_solver
