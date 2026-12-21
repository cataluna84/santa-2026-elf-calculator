#pragma once

// Clean-room C++20 Module 1 (Warm High-MDL Hub & Monomial Splicer)
// + Module 4 (Prefix-Lock Mixed Split-Synthesis with Guaranteed Register Isolation).

#include "common.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace struct_lns {

struct HubHit {
    int target_idx = -1;
    u64 q = 0;
    i64 r = 0;
    double indiv_bits = 0.0;
};

struct ScoredHub {
    u64 d = 0;
    double mdl = -1e9;
    std::vector<HubHit> hits;
};

inline ScoredHub mdl_score_hub(const std::vector<u64>& T, u64 d) {
    ScoredHub out;
    out.d = d;
    if (d < 16) return out;
    const double logd = std::log2(static_cast<double>(d));
    std::vector<HubHit> hits;
    hits.reserve(T.size());
    for (int i = 0; i < static_cast<int>(T.size()); ++i) {
        u64 t = T[static_cast<size_t>(i)];
        if (static_cast<u128>(t) * 2 < static_cast<u128>(d)) continue;
        auto [q, r] = signed_mod(t, d);
        if (q == 0) continue;
        u64 ar = static_cast<u64>(r >= 0 ? r : -r);
        if (static_cast<u128>(ar) * 4 >= static_cast<u128>(d)) continue;
        double t_bits = std::log2(static_cast<double>(t) + 1.0);
        double q_bits = std::log2(static_cast<double>(q) + 1.0);
        double r_bits = (ar == 0) ? 0.0 : (std::log2(static_cast<double>(ar) + 1.0) + 1.5);
        double indiv = t_bits - (q_bits + r_bits + 2.0);
        if (indiv > 1.5) {
            hits.push_back(HubHit{i, q, r, indiv});
        }
    }
    if (hits.size() < 2) return out;
    std::sort(hits.begin(), hits.end(), [](const HubHit& a, const HubHit& b) {
        return a.indiv_bits > b.indiv_bits;
    });
    const int n = static_cast<int>(T.size());
    double best_mdl = -1e9;
    int best_k = 0;
    double cum = 0.0;
    for (int k = 1; k <= static_cast<int>(hits.size()); ++k) {
        cum += hits[static_cast<size_t>(k - 1)].indiv_bits;
        if (k >= 2) {
            double comb_bits = (std::lgamma(n + 1.0) - std::lgamma(k + 1.0) -
                                std::lgamma(n - k + 1.0)) / std::log(2.0);
            double mdl = cum - logd - comb_bits;
            if (mdl > best_mdl) {
                best_mdl = mdl;
                best_k = k;
            }
        }
    }
    if (best_k < 2) return out;
    out.mdl = best_mdl;
    out.hits.assign(hits.begin(), hits.begin() + best_k);
    std::sort(out.hits.begin(), out.hits.end(), [](const HubHit& a, const HubHit& b) {
        return a.target_idx < b.target_idx;
    });
    return out;
}

// Native C++20 hub discovery + merge with optional Python pre-extracted hints
inline std::vector<ScoredHub> discover_candidate_hubs(
    const PuzzleRecord& pz,
    const DagState& dag,
    const PuzzleHints* hints,
    double min_mdl = 11.0,
    size_t max_hubs = 64) {
    const auto& T = dag.targets;
    const size_t n = T.size();
    const u64 limit = pz.spec.value_limit;

    std::unordered_set<u64> cands;
    cands.reserve(2048);

    // 0) Pre-extracted hints (multi-scale LLL SDA-ACD + quotient graph + atoms)
    if (hints != nullptr) {
        for (const auto& hh : hints->hubs) {
            if (hh.d >= 16 && hh.d <= limit) cands.insert(hh.d);
        }
        for (size_t i = 0; i < hints->atoms.size(); ++i) {
            u64 a = hints->atoms[i];
            if (a >= 16 && a <= limit) cands.insert(a);
            for (size_t j = i; j < hints->atoms.size(); ++j) {
                u64 m = 0;
                if (safe_mul(a, hints->atoms[j], limit, m) && m >= 16) cands.insert(m);
            }
        }
    }

    // 1) Direct targets, pairwise GCDs, pairwise CF convergents, isqrt(t/k)
    for (u64 t : T) {
        if (t >= 32) cands.insert(t);
        static constexpr u64 ks[] = {1, 2, 3, 4, 6, 8, 9};
        for (u64 k : ks) {
            u64 s = isqrt64((t + k / 2) / k);
            for (i64 ds = -1; ds <= 1; ++ds) {
                if (ds < 0 && s < static_cast<u64>(-ds)) continue;
                u64 d = static_cast<u64>(static_cast<i64>(s) + ds);
                if (d >= 32 && d <= limit) cands.insert(d);
            }
        }
    }
    for (size_t i = 0; i < n; ++i) {
        for (size_t j = i + 1; j < n; ++j) {
            u64 ti = T[i], tj = T[j];
            u64 g = gcd64(ti, tj);
            if (g >= 32) cands.insert(g);
            auto convs = cf_convergents(tj, ti, 96);
            for (auto [p, q] : convs) {
                if (p == 0 || q == 0 || p > 4096) continue;
                u128 num = static_cast<u128>(ti) * q + static_cast<u128>(tj) * p;
                u128 den = static_cast<u128>(q) * q + static_cast<u128>(p) * p;
                u128 M128 = (num + den / 2) / den;
                if (M128 < 32 || M128 > limit) continue;
                u64 M = static_cast<u64>(M128);
                i128 ri = static_cast<i128>(ti) - static_cast<i128>(q) * M;
                i128 rj = static_cast<i128>(tj) - static_cast<i128>(p) * M;
                u128 ari = static_cast<u128>(ri >= 0 ? ri : -ri);
                u128 arj = static_cast<u128>(rj >= 0 ? rj : -rj);
                if ((ari + 1) * (arj + 1) * 64 < static_cast<u128>(M)) {
                    cands.insert(M);
                }
            }
        }
    }

    // Score & shift-refine initial candidates
    std::vector<ScoredHub> prelim;
    prelim.reserve(cands.size());
    for (u64 d : cands) {
        ScoredHub sh = mdl_score_hub(T, d);
        if (sh.mdl >= min_mdl) {
            // Median r/q shift refinement
            std::vector<double> ratios;
            ratios.reserve(sh.hits.size());
            for (const auto& h : sh.hits) {
                ratios.push_back(static_cast<double>(h.r) / static_cast<double>(h.q));
            }
            std::sort(ratios.begin(), ratios.end());
            i64 sh0 = static_cast<i64>(std::llround(ratios[ratios.size() / 2]));
            ScoredHub best = std::move(sh);
            for (i64 delta = sh0 - 2; delta <= sh0 + 2; ++delta) {
                if (delta == 0) continue;
                i128 nd = static_cast<i128>(d) + delta;
                if (nd < 16 || nd > static_cast<i128>(limit)) continue;
                ScoredHub alt = mdl_score_hub(T, static_cast<u64>(nd));
                if (alt.mdl > best.mdl) best = std::move(alt);
            }
            prelim.push_back(std::move(best));
        }
    }

    std::sort(prelim.begin(), prelim.end(), [](const ScoredHub& a, const ScoredHub& b) {
        return a.mdl > b.mdl;
    });

    // Split top hubs via pairwise GCDs and small divisors to reveal base hubs
    std::unordered_set<u64> extra;
    const size_t top_n = std::min<size_t>(prelim.size(), 32);
    for (size_t i = 0; i < top_n; ++i) {
        u64 d1 = prelim[i].d;
        for (size_t j = i + 1; j < top_n; ++j) {
            u64 g = gcd64(d1, prelim[j].d);
            if (g >= 32 && !cands.count(g)) extra.insert(g);
        }
        for (u64 k = 2; k <= 24; ++k) {
            if (d1 % k == 0 && d1 / k >= 32 && !cands.count(d1 / k)) extra.insert(d1 / k);
        }
    }
    for (u64 d : extra) {
        ScoredHub sh = mdl_score_hub(T, d);
        if (sh.mdl >= min_mdl) prelim.push_back(std::move(sh));
    }

    // Prioritize absent hubs slightly in ranking while keeping high MDL first
    std::sort(prelim.begin(), prelim.end(), [&](const ScoredHub& a, const ScoredHub& b) {
        bool a_in = dag.val_to_node.count(a.d) > 0;
        bool b_in = dag.val_to_node.count(b.d) > 0;
        double sa = a.mdl + (a_in ? 0.0 : 4.0);
        double sb = b.mdl + (b_in ? 0.0 : 4.0);
        return sa > sb;
    });

    std::vector<ScoredHub> out;
    std::unordered_set<u64> seen_d;
    for (auto& h : prelim) {
        if (!seen_d.insert(h.d).second) continue;
        out.push_back(std::move(h));
        if (out.size() >= max_hubs) break;
    }
    return out;
}

// Synthesize a single target t from K_active with an emphasized hub H
// Tries: (a) direct FastSynth(t), (b) q*H ± r (reusing multiples of H already in K_active!),
//        (c) exact-div H/d ± r or (a*H ± r)/b, (d) shifted-hub (H ± s)*q ± r'.
inline bool synth_target_via_hub(
    u64 t,
    u64 H,
    const FastSynth& fs,
    const std::vector<std::pair<u64, u64>>& h_multiples,  // (q_prev, q_prev * H) already in fs
    u64 limit,
    std::vector<u64>& out_vals,
    int max_cost) {
    out_vals.clear();
    if (fs.base_set.count(t)) return true;

    std::vector<u64> best;
    int best_cost = max_cost + 1;

    auto consider = [&](std::vector<u64> cand) {
        // Dedup against fs.base_set while preserving order
        std::vector<u64> clean;
        clean.reserve(cand.size());
        std::unordered_set<u64> seen(fs.base_set.begin(), fs.base_set.end());
        for (u64 v : cand) {
            if (v >= 1 && v <= limit && seen.insert(v).second) clean.push_back(v);
        }
        if (static_cast<int>(clean.size()) < best_cost) {
            best = std::move(clean);
            best_cost = static_cast<int>(best.size());
        }
    };

    // (a) Direct FastSynth (captures 1-2 op hits & target-to-target reuse!)
    {
        std::vector<u64> direct;
        if (fs.synth(t, direct, std::min(max_cost, 6))) {
            consider(std::move(direct));
        }
    }
    if (best_cost <= 1) {
        out_vals = std::move(best);
        return true;
    }

    // (b) t = q * H ± r (with quotient chain reuse from h_multiples!)
    if (H >= 2 && static_cast<u128>(t) * 2 >= static_cast<u128>(H)) {
        auto [q, r] = signed_mod(t, H);
        u64 qH = 0;
        if (q >= 1 && safe_mul(q, H, limit, qH)) {
            u64 ar = static_cast<u64>(r >= 0 ? r : -r);
            // Best way to build qH
            std::vector<u64> p_qH;
            int c_qH = 999;
            if (fs.base_set.count(qH)) {
                c_qH = 0;
            } else {
                // Direct q * H
                std::vector<u64> pq;
                if (q == 1) {
                    c_qH = 0;  // qH == H which is in fs
                } else if (fs.synth(q, pq, std::min(5, best_cost - 1))) {
                    pq.push_back(qH);
                    c_qH = static_cast<int>(pq.size());
                    p_qH = std::move(pq);
                }
                // Reuse existing multiple (qp, qp*H): if q % qp == 0 or qp % q == 0 or |q - qp| cheap
                for (auto [qp, qpH] : h_multiples) {
                    if (qp == 0 || qpH == 0) continue;
                    if (q % qp == 0 && q > qp) {
                        u64 mult = q / qp;
                        std::vector<u64> pm;
                        if (fs.synth(mult, pm, std::min(3, c_qH - 1))) {
                            pm.push_back(qH);
                            if (static_cast<int>(pm.size()) < c_qH) {
                                c_qH = static_cast<int>(pm.size());
                                p_qH = std::move(pm);
                            }
                        }
                    } else if (qp % q == 0 && qp > q) {
                        u64 div = qp / q;
                        std::vector<u64> pd;
                        if (fs.synth(div, pd, std::min(3, c_qH - 1))) {
                            pd.push_back(qH);
                            if (static_cast<int>(pd.size()) < c_qH) {
                                c_qH = static_cast<int>(pd.size());
                                p_qH = std::move(pd);
                            }
                        }
                    }
                }
            }

            if (c_qH < best_cost) {
                if (ar == 0) {
                    consider(p_qH);
                } else {
                    int rem_bud = best_cost - c_qH - 2;
                    if (rem_bud >= 0) {
                        std::vector<u64> pr;
                        if (fs.synth(ar, pr, std::min(5, rem_bud))) {
                            std::vector<u64> comb = p_qH;
                            comb.insert(comb.end(), pr.begin(), pr.end());
                            comb.push_back(t);
                            consider(std::move(comb));
                        }
                    }
                }
            }

            // (d) Shifted hub bilinear form: t = (H ± s) * q ± r' when q >= 2 and |r| >= q
            if (q >= 2 && ar >= q && best_cost >= 4) {
                i64 s = (r >= 0) ? static_cast<i64>((ar + q / 2) / q)
                                 : -static_cast<i64>((ar + q / 2) / q);
                i128 Hs128 = static_cast<i128>(H) + s;
                if (s != 0 && Hs128 >= 1 && Hs128 <= static_cast<i128>(limit)) {
                    u64 Hs = static_cast<u64>(Hs128);
                    u64 qHs = 0;
                    if (safe_mul(q, Hs, limit, qHs)) {
                        u64 abs_s = static_cast<u64>(s >= 0 ? s : -s);
                        u64 ar2 = (t >= qHs) ? (t - qHs) : (qHs - t);
                        std::vector<u64> ps, pq, pr2;
                        if (fs.synth_le2(abs_s, ps) && fs.synth_le2(q, pq)) {
                            if (ar2 == 0) {
                                std::vector<u64> comb = ps;
                                comb.push_back(Hs);
                                comb.insert(comb.end(), pq.begin(), pq.end());
                                comb.push_back(t);
                                consider(std::move(comb));
                            } else if (fs.synth_le2(ar2, pr2)) {
                                std::vector<u64> comb = ps;
                                comb.push_back(Hs);
                                comb.insert(comb.end(), pq.begin(), pq.end());
                                comb.push_back(qHs);
                                comb.insert(comb.end(), pr2.begin(), pr2.end());
                                comb.push_back(t);
                                consider(std::move(comb));
                            }
                        }
                    }
                }
            }
        }
    }

    // (c) Exact-division forms:
    //   c1) t = H / d ± r (when H > t)
    if (H > t && t >= 1) {
        u64 d = (H + t / 2) / t;
        if (d >= 2 && d <= 256 && H % d == 0) {
            u64 Hd = H / d;
            u64 ar = (t >= Hd) ? (t - Hd) : (Hd - t);
            std::vector<u64> pd, pr;
            if (fs.synth_le2(d, pd)) {
                if (ar == 0) {
                    pd.push_back(t);
                    consider(std::move(pd));
                } else if (fs.synth_le2(ar, pr)) {
                    std::vector<u64> comb = pd;
                    comb.push_back(Hd);
                    comb.insert(comb.end(), pr.begin(), pr.end());
                    comb.push_back(t);
                    consider(std::move(comb));
                }
            }
        }
    }
    //   c2) t = (a * H ± r) / b  <=>  t * b = a * H ± r  (for small b in {2..16})
    if (best_cost >= 4) {
        static constexpr u64 bs[] = {2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 15, 16};
        for (u64 b : bs) {
            u64 tb = 0;
            if (!safe_mul(t, b, limit, tb)) continue;
            auto [a, r] = signed_mod(tb, H);
            if (a == 0 || gcd64(a, b) != 1) continue;
            u64 aH = 0;
            if (!safe_mul(a, H, limit, aH)) continue;
            u64 ar = static_cast<u64>(r >= 0 ? r : -r);
            if (ar > 1000000ULL && ar * 64 > H) continue;
            std::vector<u64> pa, pb, pr;
            if (!fs.synth_le2(b, pb)) continue;
            if (!fs.synth_le2(a, pa)) continue;
            if (ar == 0) {
                std::vector<u64> comb = pa;
                if (a > 1) comb.push_back(aH);
                comb.insert(comb.end(), pb.begin(), pb.end());
                comb.push_back(t);
                consider(std::move(comb));
            } else if (fs.synth_le2(ar, pr)) {
                std::vector<u64> comb = pa;
                if (a > 1) comb.push_back(aH);
                comb.insert(comb.end(), pr.begin(), pr.end());
                comb.push_back(tb);
                comb.insert(comb.end(), pb.begin(), pb.end());
                comb.push_back(t);
                consider(std::move(comb));
            }
        }
    }

    if (best_cost <= max_cost) {
        out_vals = std::move(best);
        return true;
    }
    return false;
}

// Synthesize a hub H from K_keep, also exploiting any near-hit value v in K_keep (v ≈ k*H or H/k)
inline bool synth_hub_from_base(
    u64 H,
    const FastSynth& fs,
    u64 limit,
    std::vector<u64>& out_vals,
    int max_cost = 9) {
    out_vals.clear();
    if (fs.base_set.count(H)) return true;

    std::vector<u64> best;
    int best_cost = max_cost + 1;

    auto consider = [&](const std::vector<u64>& cand) {
        std::vector<u64> clean;
        std::unordered_set<u64> seen(fs.base_set.begin(), fs.base_set.end());
        for (u64 v : cand) {
            if (v >= 1 && v <= limit && seen.insert(v).second) clean.push_back(v);
        }
        if (static_cast<int>(clean.size()) < best_cost) {
            best = std::move(clean);
            best_cost = static_cast<int>(best.size());
        }
    };

    // 1) Direct FastSynth
    {
        std::vector<u64> p;
        if (fs.synth(H, p, max_cost)) consider(p);
    }
    if (best_cost <= 2) {
        out_vals = std::move(best);
        return true;
    }

    // 2) Near-hit exact-div / shift from existing values in fs.base:
    //    If v in base satisfies v = k*H ± r -> H = (v ∓ r) / k!
    static constexpr u64 ks[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 15, 16, 18, 20, 24, 28, 30, 32};
    for (u64 k : ks) {
        u64 kH = 0;
        if (!safe_mul(k, H, limit, kH)) continue;
        auto it = std::lower_bound(fs.base.begin(), fs.base.end(), kH);
        std::array<u64, 2> nears{0, 0};
        int nn = 0;
        if (it != fs.base.end()) nears[nn++] = *it;
        if (it != fs.base.begin()) nears[nn++] = *std::prev(it);
        for (int idx = 0; idx < nn; ++idx) {
            u64 nv = nears[static_cast<size_t>(idx)];
            u64 diff = (nv >= kH) ? (nv - kH) : (kH - nv);
            if (diff > H) continue;
            std::vector<u64> pd, pk;
            if (diff == 0) {
                if (k == 1) {
                    out_vals.clear();
                    return true;
                }
                if (fs.synth_le2(k, pk)) {
                    pk.push_back(H);
                    consider(pk);
                }
            } else if (fs.synth_le2(diff, pd)) {
                if (k == 1) {
                    pd.push_back(H);
                    consider(pd);
                } else if (fs.synth_le2(k, pk)) {
                    std::vector<u64> comb = pd;
                    comb.push_back(kH);
                    comb.insert(comb.end(), pk.begin(), pk.end());
                    comb.push_back(H);
                    consider(comb);
                }
            }
        }
    }

    if (best_cost <= max_cost) {
        out_vals = std::move(best);
        return true;
    }
    return false;
}

struct HubSpliceStats {
    int attempts = 0;
    int wins = 0;
    int ops_saved = 0;
    int prefix_wins = 0;
    int prefix_ops_saved = 0;
    int monomial_wins = 0;
    int monomial_ops_saved = 0;
};

// Try splicing a single hub H across a target subset C_sub into warm `best_sol` / `dag`
inline bool try_splice_hub_subset(
    const PuzzleRecord& pz,
    const DagState& dag,
    u64 H,
    const std::vector<HubHit>& subset_hits,
    VerifiedSolution& best_sol,
    u64 seed) {
    if (subset_hits.size() < 2) return false;
    std::vector<int> tids;
    tids.reserve(subset_hits.size());
    for (const auto& h : subset_hits) tids.push_back(h.target_idx);

    auto only_c = dag.only_cluster_mask(tids);
    int freed = 0;
    for (uint8_t x : only_c) freed += x;
    if (freed < 2) return false;

    auto keep_vals = dag.kept_values(only_c);
    FastSynth fs;
    fs.init(keep_vals, pz.spec.value_limit, 72);

    // Synthesize H from K_keep
    std::vector<u64> h_path;
    int h_budget = std::min(10, freed - 1);
    if (!synth_hub_from_base(H, fs, pz.spec.value_limit, h_path, h_budget)) {
        return false;
    }

    std::vector<u64> added = h_path;
    for (u64 v : h_path) fs.add_value(v);

    // Sort hits by ascending q, then ascending |r| so smaller multiples build chain for larger ones
    std::vector<HubHit> ordered = subset_hits;
    std::sort(ordered.begin(), ordered.end(), [](const HubHit& a, const HubHit& b) {
        if (a.q != b.q) return a.q < b.q;
        return std::llabs(a.r) < std::llabs(b.r);
    });

    // Check for a shared quotient GCD g > 1 appearing in >= 3 targets' quotients
    std::vector<std::pair<u64, u64>> h_multiples;
    h_multiples.push_back({1ULL, H});
    if (ordered.size() >= 3) {
        std::unordered_map<u64, int> gcnt;
        for (size_t i = 0; i < ordered.size(); ++i) {
            for (size_t j = i + 1; j < ordered.size(); ++j) {
                u64 g = gcd64(ordered[i].q, ordered[j].q);
                if (g >= 2) ++gcnt[g];
            }
        }
        u64 best_g = 0;
        int best_gc = 2;
        for (auto [g, c] : gcnt) {
            if (c > best_gc) {
                best_gc = c;
                best_g = g;
            }
        }
        u64 gH = 0;
        if (best_g >= 2 && safe_mul(best_g, H, pz.spec.value_limit, gH) && !fs.base_set.count(gH)) {
            std::vector<u64> pg;
            if (fs.synth_le2(best_g, pg)) {
                pg.push_back(gH);
                for (u64 v : pg) {
                    if (!fs.base_set.count(v)) {
                        added.push_back(v);
                        fs.add_value(v);
                    }
                }
                h_multiples.push_back({best_g, gH});
            }
        }
    }

    // Allow +1 slack over `freed` because reg_sched cross-recipes & DCE often recover 1-2 ops
    const int total_budget = freed + 1;
    for (const auto& hh : ordered) {
        u64 tv = dag.targets[static_cast<size_t>(hh.target_idx)];
        if (fs.base_set.count(tv)) continue;
        int rem_budget = total_budget - static_cast<int>(added.size());
        if (rem_budget <= 0) return false;
        std::vector<u64> tpath;
        if (!synth_target_via_hub(tv, H, fs, h_multiples, pz.spec.value_limit, tpath,
                                  std::min(rem_budget, 9))) {
            return false;
        }
        for (u64 v : tpath) {
            if (!fs.base_set.count(v)) {
                added.push_back(v);
                fs.add_value(v);
            }
        }
        u64 qH = 0;
        if (hh.q >= 2 && safe_mul(hh.q, H, pz.spec.value_limit, qH) && fs.base_set.count(qH)) {
            h_multiples.push_back({hh.q, qH});
        }
    }

    if (static_cast<int>(added.size()) > total_budget) return false;

    std::vector<u64> cand_vals = keep_vals;
    cand_vals.insert(cand_vals.end(), added.begin(), added.end());

    VerifiedSolution vs = schedule_and_verify_values(
        pz, cand_vals, best_sol.ops, best_sol.peak_live, seed, true);
    if (vs.valid && (vs.ops < best_sol.ops ||
                     (vs.ops == best_sol.ops && vs.peak_live < best_sol.peak_live))) {
        best_sol = std::move(vs);
        return true;
    }
    return false;
}

// Helper for Prefix-Lock: rename destination/temp registers in a prefix program so registers
// 0..n_starts-1 (holding starting_values) are NEVER overwritten!
inline bool remap_preserve_starts(
    const std::vector<reg_sched::Instruction>& in_prog,
    int n_starts,
    int num_regs,
    std::vector<reg_sched::Instruction>& out_prog) {
    out_prog.clear();
    out_prog.reserve(in_prog.size());
    std::array<int, 64> reg_map{};
    for (int r = 0; r < 64; ++r) reg_map[static_cast<size_t>(r)] = r;

    // Registers [0..n_starts-1] remain reserved for starting_values

    // Liveness on input program to know when a physical register can be freed
    const int L = static_cast<int>(in_prog.size());
    std::vector<uint64_t> live_after(static_cast<size_t>(L), 0);
    uint64_t live = 0;
    for (int t = L - 1; t >= 0; --t) {
        live_after[static_cast<size_t>(t)] = live;
        const auto& ins = in_prog[static_cast<size_t>(t)];
        live = (live & ~(uint64_t{1} << ins.d)) | (uint64_t{1} << ins.i) | (uint64_t{1} << ins.j);
    }

    for (int t = 0; t < L; ++t) {
        const auto& ins = in_prog[static_cast<size_t>(t)];
        int pi = reg_map[ins.i];
        int pj = reg_map[ins.j];
        int pd = reg_map[ins.d];

        // If instruction overwrites a start register (pd < n_starts), redirect logical ins.d to a free scratch reg!
        if (pd < n_starts) {
            // Recompute which physical regs >= n_starts are still live
            uint64_t busy_mask = 0;
            uint64_t cur_live = live_after[static_cast<size_t>(t)] & ~(uint64_t{1} << ins.d);
            for (int r = 0; r < num_regs; ++r) {
                if (cur_live & (uint64_t{1} << r)) {
                    busy_mask |= (uint64_t{1} << reg_map[static_cast<size_t>(r)]);
                }
            }
            int free_r = -1;
            for (int r = n_starts; r < num_regs; ++r) {
                if ((busy_mask & (uint64_t{1} << r)) == 0) {
                    free_r = r;
                    break;
                }
            }
            if (free_r < 0) return false;
            pd = free_r;
            reg_map[ins.d] = pd;
        }
        out_prog.push_back(reg_sched::Instruction{
            ins.op,
            static_cast<uint8_t>(pi),
            static_cast<uint8_t>(pj),
            static_cast<uint8_t>(pd)
        });
    }
    return true;
}

// Prefix-Lock Split-Synthesis for high-register-pressure mixed puzzles:
// Synthesize structured targets T_struct cleanly FIRST from `starts` (preserving starts!),
// evict all hub temporaries, then run the pruned warm suffix for T \ T_struct!
inline bool try_prefix_lock_split(
    const PuzzleRecord& pz,
    const DagState& dag,
    const std::vector<ScoredHub>& hubs,
    VerifiedSolution& best_sol,
    u64 seed) {
    if (hubs.empty()) return false;

    // Collect top 1..2 high-MDL hubs covering targets with non-trivial freed cost
    const size_t n_try = std::min<size_t>(hubs.size(), 6);
    for (size_t hi = 0; hi < n_try; ++hi) {
        const auto& hub = hubs[hi];
        if (hub.mdl < 15.0 || hub.hits.size() < 3) continue;

        std::vector<int> tids;
        for (const auto& h : hub.hits) tids.push_back(h.target_idx);
        auto only_c = dag.only_cluster_mask(tids);
        int freed = 0;
        for (uint8_t x : only_c) freed += x;
        if (freed < 5) continue;

        // Build clean prefix value set from starts ONLY (+ tiny constants + H + covered targets)
        FastSynth fs_pre;
        fs_pre.init(pz.spec.starting_values, pz.spec.value_limit, 64);
        std::vector<u64> h_path;
        if (!synth_hub_from_base(hub.d, fs_pre, pz.spec.value_limit, h_path, std::min(12, freed))) {
            continue;
        }
        std::vector<u64> pre_vals = pz.spec.starting_values;
        for (u64 v : h_path) {
            pre_vals.push_back(v);
            fs_pre.add_value(v);
        }

        std::vector<HubHit> ordered = hub.hits;
        std::sort(ordered.begin(), ordered.end(), [](const HubHit& a, const HubHit& b) {
            return a.q < b.q;
        });
        std::vector<std::pair<u64, u64>> h_mults{{1ULL, hub.d}};
        bool ok = true;
        int pre_added = static_cast<int>(h_path.size());
        for (const auto& hh : ordered) {
            u64 tv = dag.targets[static_cast<size_t>(hh.target_idx)];
            if (fs_pre.base_set.count(tv)) continue;
            int rem = freed + 2 - pre_added;
            if (rem <= 0) {
                ok = false;
                break;
            }
            std::vector<u64> tp;
            if (!synth_target_via_hub(tv, hub.d, fs_pre, h_mults, pz.spec.value_limit, tp,
                                      std::min(rem, 9))) {
                ok = false;
                break;
            }
            for (u64 v : tp) {
                if (!fs_pre.base_set.count(v)) {
                    pre_vals.push_back(v);
                    fs_pre.add_value(v);
                    ++pre_added;
                }
            }
            u64 qH = 0;
            if (hh.q >= 2 && safe_mul(hh.q, hub.d, pz.spec.value_limit, qH) && fs_pre.base_set.count(qH)) {
                h_mults.push_back({hh.q, qH});
            }
        }
        if (!ok) continue;

        auto suffix_vals = dag.kept_values(only_c);

        // Option A: Combined value set (allows sharing small constants cleanly!)
        {
            std::vector<u64> comb = suffix_vals;
            comb.insert(comb.end(), pre_vals.begin(), pre_vals.end());
            VerifiedSolution vs = schedule_and_verify_values(
                pz, comb, best_sol.ops, best_sol.peak_live, seed ^ (hi * 0x9e3779b9ULL), true);
            if (vs.valid && (vs.ops < best_sol.ops ||
                             (vs.ops == best_sol.ops && vs.peak_live < best_sol.peak_live))) {
                best_sol = std::move(vs);
                return true;
            }
        }

        // Option B: Explicit Prefix-then-Suffix concatenated program (guaranteed peak_live isolation!)
        if (pre_added < freed) {
            reg_sched::PuzzleSpec pre_spec = pz.spec;
            pre_spec.targets.clear();
            for (const auto& hh : ordered) {
                pre_spec.targets.push_back(dag.targets[static_cast<size_t>(hh.target_idx)]);
            }
            reg_sched::ScheduleOptions popts;
            popts.mode = reg_sched::Mode::Fast;
            popts.target_registers = std::max(8, pz.spec.num_registers - dag.n_starts);
            popts.early_stop_at_target = true;
            popts.allow_cross_recipes = true;
            popts.prune_dead_nodes = true;
            popts.time_budget_ms = 20.0;
            popts.seed = seed ^ 0x123456789abcdef0ULL;
            auto sr_pre = reg_sched::schedule_value_set(pre_spec, pre_vals, popts);
            if (!sr_pre.feasible || !sr_pre.valid_program) continue;

            std::vector<reg_sched::Instruction> safe_pre;
            if (!remap_preserve_starts(sr_pre.program, dag.n_starts, pz.spec.num_registers, safe_pre)) {
                continue;
            }

            // Schedule pruned suffix for remaining targets T \ T_struct
            std::unordered_set<int> cov_set(tids.begin(), tids.end());
            reg_sched::PuzzleSpec suf_spec = pz.spec;
            suf_spec.targets.clear();
            for (int ti = 0; ti < static_cast<int>(dag.targets.size()); ++ti) {
                if (!cov_set.count(ti)) suf_spec.targets.push_back(dag.targets[static_cast<size_t>(ti)]);
            }
            reg_sched::ScheduleOptions sopts;
            sopts.mode = reg_sched::Mode::Fast;
            sopts.target_registers = pz.spec.num_registers;
            sopts.early_stop_at_target = true;
            sopts.allow_cross_recipes = true;
            sopts.prune_dead_nodes = true;
            sopts.time_budget_ms = 35.0;
            sopts.seed = seed ^ 0xfedcba9876543210ULL;
            auto sr_suf = reg_sched::schedule_value_set(suf_spec, suffix_vals, sopts);
            if (!sr_suf.feasible || !sr_suf.valid_program) continue;

            int tot_ops = static_cast<int>(safe_pre.size() + sr_suf.program.size());
            if (tot_ops < best_sol.ops ||
                (tot_ops == best_sol.ops &&
                 std::max(sr_pre.peak_registers + dag.n_starts, sr_suf.peak_registers) < best_sol.peak_live)) {
                std::vector<reg_sched::Instruction> concat = safe_pre;
                concat.insert(concat.end(), sr_suf.program.begin(), sr_suf.program.end());
                VerifiedSolution vs = dual_verify(pz, concat);
                if (vs.valid && (vs.ops < best_sol.ops ||
                                 (vs.ops == best_sol.ops && vs.peak_live < best_sol.peak_live))) {
                    best_sol = std::move(vs);
                    return true;
                }
            }
        }
    }
    return false;
}

// Joint Atom-Pair Monomial Splicer: tests {a, b, a^2, a*b, b^2} jointly
inline bool try_splice_atom_monomials(
    const PuzzleRecord& pz,
    const DagState& dag,
    const PuzzleHints* hints,
    VerifiedSolution& best_sol,
    u64 seed) {
    if (hints == nullptr || hints->atoms.empty()) return false;
    const u64 limit = pz.spec.value_limit;
    const size_t na = std::min<size_t>(hints->atoms.size(), 4);

    for (size_t i = 0; i < na; ++i) {
        for (size_t j = i; j < na; ++j) {
            u64 a = hints->atoms[i];
            u64 b = hints->atoms[j];
            std::vector<u64> monos;
            monos.push_back(a);
            if (b != a) monos.push_back(b);
            u64 m = 0;
            if (safe_mul(a, a, limit, m)) monos.push_back(m);
            if (b != a && safe_mul(a, b, limit, m)) monos.push_back(m);
            if (b != a && safe_mul(b, b, limit, m)) monos.push_back(m);

            // Match each target to its best monomial in `monos`
            struct MonoMatch {
                int ti;
                u64 mono;
                u64 q;
                i64 r;
            };
            std::vector<MonoMatch> matches;
            for (int ti = 0; ti < static_cast<int>(dag.targets.size()); ++ti) {
                if (dag.exclusive_cost[static_cast<size_t>(ti)] == 0) continue;
                u64 tv = dag.targets[static_cast<size_t>(ti)];
                double best_gain = 3.0;
                MonoMatch bm{-1, 0, 0, 0};
                for (u64 mo : monos) {
                    if (mo < 32 || static_cast<u128>(tv) * 2 < static_cast<u128>(mo)) continue;
                    auto [q, r] = signed_mod(tv, mo);
                    if (q == 0) continue;
                    u64 ar = static_cast<u64>(r >= 0 ? r : -r);
                    if (static_cast<u128>(ar) * 16 >= static_cast<u128>(mo)) continue;
                    double gain = std::log2(static_cast<double>(tv) + 1.0) -
                                  (std::log2(static_cast<double>(q) + 1.0) +
                                   (ar == 0 ? 0.0 : std::log2(static_cast<double>(ar) + 1.0) + 1.5) + 2.0);
                    if (gain > best_gain) {
                        best_gain = gain;
                        bm = MonoMatch{ti, mo, q, r};
                    }
                }
                if (bm.ti >= 0) matches.push_back(bm);
            }
            if (matches.size() < 4) continue;

            std::vector<int> tids;
            for (const auto& mm : matches) tids.push_back(mm.ti);
            auto only_c = dag.only_cluster_mask(tids);
            int freed = 0;
            for (uint8_t x : only_c) freed += x;
            if (freed < 5) continue;

            auto keep_vals = dag.kept_values(only_c);
            FastSynth fs;
            fs.init(keep_vals, limit, 72);
            std::vector<u64> added;

            // Build base atoms a, b first
            std::vector<u64> pa, pb;
            if (!synth_hub_from_base(a, fs, limit, pa, std::min(7, freed))) continue;
            for (u64 v : pa) { added.push_back(v); fs.add_value(v); }
            if (b != a) {
                if (!synth_hub_from_base(b, fs, limit, pb, std::min(7, freed - static_cast<int>(added.size())))) continue;
                for (u64 v : pb) { added.push_back(v); fs.add_value(v); }
            }
            // Emit only monomials actually referenced in matches
            std::unordered_set<u64> used_m;
            for (const auto& mm : matches) used_m.insert(mm.mono);
            for (u64 mo : used_m) {
                if (!fs.base_set.count(mo)) {
                    added.push_back(mo);
                    fs.add_value(mo);
                }
            }

            bool ok = true;
            const int budget = freed + 1;
            std::vector<std::pair<u64, u64>> empty_mults;
            for (const auto& mm : matches) {
                u64 tv = dag.targets[static_cast<size_t>(mm.ti)];
                if (fs.base_set.count(tv)) continue;
                int rem = budget - static_cast<int>(added.size());
                if (rem <= 0) { ok = false; break; }
                std::vector<u64> tp;
                if (!synth_target_via_hub(tv, mm.mono, fs, empty_mults, limit, tp, std::min(rem, 8))) {
                    ok = false;
                    break;
                }
                for (u64 v : tp) {
                    if (!fs.base_set.count(v)) {
                        added.push_back(v);
                        fs.add_value(v);
                    }
                }
            }
            if (!ok || static_cast<int>(added.size()) > budget) continue;

            std::vector<u64> cand = keep_vals;
            cand.insert(cand.end(), added.begin(), added.end());
            VerifiedSolution vs = schedule_and_verify_values(
                pz, cand, best_sol.ops, best_sol.peak_live, seed ^ ((i * 7 + j) * 0x517cc1b7ULL), true);
            if (vs.valid && (vs.ops < best_sol.ops ||
                             (vs.ops == best_sol.ops && vs.peak_live < best_sol.peak_live))) {
                best_sol = std::move(vs);
                return true;
            }
        }
    }
    return false;
}

// Main Module 1 + Module 4 pass: iteratively splices high-MDL hubs, monomials, and prefix-lock splits
inline void run_hub_splicer_pass(
    const PuzzleRecord& pz,
    const PuzzleHints* hints,
    VerifiedSolution& best_sol,
    HubSpliceStats& stats,
    Clock::time_point deadline,
    u64 seed) {
    for (int round = 0; round < 4; ++round) {
        if (Clock::now() >= deadline) break;
        DagState dag;
        if (!dag.build(pz, best_sol.program)) break;

        auto hubs = discover_candidate_hubs(pz, dag, hints, 11.0, 48);
        bool any_improved = false;

        // 1A) Warm High-MDL Hub Splicing (full cluster + exclusive subsets + greedy marginal subset)
        for (size_t hi = 0; hi < hubs.size(); ++hi) {
            if (Clock::now() >= deadline) break;
            const auto& hub = hubs[hi];
            if (hub.hits.size() < 2) continue;

            // Build 3 distinct candidate subsets of hub.hits
            std::vector<std::vector<HubHit>> subsets;
            subsets.push_back(hub.hits);

            std::vector<HubHit> sub_excl1, sub_excl2;
            for (const auto& h : hub.hits) {
                int ex = dag.exclusive_cost[static_cast<size_t>(h.target_idx)];
                if (ex >= 1) sub_excl1.push_back(h);
                if (ex >= 2) sub_excl2.push_back(h);
            }
            if (sub_excl1.size() >= 2 && sub_excl1.size() < hub.hits.size()) {
                subsets.push_back(std::move(sub_excl1));
            }
            if (sub_excl2.size() >= 2 && sub_excl2.size() < subsets.back().size()) {
                subsets.push_back(std::move(sub_excl2));
            }

            bool hub_won = false;
            for (size_t si = 0; si < subsets.size(); ++si) {
                if (Clock::now() >= deadline) break;
                ++stats.attempts;
                int before = best_sol.ops;
                u64 sub_seed = seed ^ (static_cast<u64>(round) * 10007ULL + hi * 131ULL + si * 17ULL);
                if (try_splice_hub_subset(pz, dag, hub.d, subsets[si], best_sol, sub_seed)) {
                    int saved = before - best_sol.ops;
                    if (saved > 0) {
                        ++stats.wins;
                        stats.ops_saved += saved;
                    }
                    any_improved = true;
                    hub_won = true;
                    break;
                }
            }
            if (hub_won) {
                // Rebuild DAG immediately so next hub sees the updated warm DAG!
                if (!dag.build(pz, best_sol.program)) break;
            }
        }

        // 1B) Joint Atom-Pair Monomial Splicing
        if (Clock::now() < deadline && hints != nullptr && !hints->atoms.empty()) {
            int before = best_sol.ops;
            if (try_splice_atom_monomials(pz, dag, hints, best_sol, seed ^ (static_cast<u64>(round) * 99991ULL))) {
                int saved = before - best_sol.ops;
                if (saved > 0) {
                    ++stats.monomial_wins;
                    stats.monomial_ops_saved += saved;
                    stats.wins++;
                    stats.ops_saved += saved;
                }
                any_improved = true;
                if (!dag.build(pz, best_sol.program)) break;
            }
        }

        // 1C) Prefix-Lock Split-Synthesis (especially potent on mixed with pk >= 40)
        if (Clock::now() < deadline && !hubs.empty()) {
            int before = best_sol.ops;
            if (try_prefix_lock_split(pz, dag, hubs, best_sol, seed ^ (static_cast<u64>(round) * 77773ULL))) {
                int saved = before - best_sol.ops;
                if (saved > 0) {
                    ++stats.prefix_wins;
                    stats.prefix_ops_saved += saved;
                }
                any_improved = true;
            }
        }

        if (!any_improved) break;
    }
}

}  // namespace struct_lns
