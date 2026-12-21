#pragma once

// Module 2: Multiplicative Joint Smooth-Factor Vector Addition Chain (JVASC) +
// Rational-Ratio Exact-Div Graph Compiler (exact & shifted-smooth prime-power targets).

#include "common.hpp"
#include "dag_builder.hpp"
#include "module_shared.hpp"
#include "nt.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace struct_inv {

struct MultTelemetry {
    int exact_smooth_targets = 0;
    int shifted_smooth_targets = 0;
    int jvasc_contractions = 0;
    int exact_div_edges = 0;
    int gcd_hubs_used = 0;
    int basis_primes = 0;
    std::string winning_strategy;
};

struct SmoothCand {
    int64_t shift_c = 0;   // X = T + shift_c (so T = X - shift_c)
    uint64_t core_x = 0;
    std::vector<std::pair<uint64_t, int>> facs;  // full prime factorization of core_x
    uint64_t max_prime = 1;
    double raw_cost = 1e9;
};

// Generate top K shifted-smooth factorizations X = t + c for a target t
inline std::vector<SmoothCand> find_smooth_candidates(
    uint64_t t,
    uint64_t value_limit,
    int max_c,
    uint32_t B_smooth,
    bool prefer_exact) {
    std::vector<SmoothCand> cands;

    auto eval_cand = [&](int64_t c, bool force_full) {
        if (c < 0 && t <= static_cast<uint64_t>(-c) + 1ULL) return;
        if (c > 0 && t + static_cast<uint64_t>(c) > value_limit) return;
        uint64_t x = static_cast<uint64_t>(static_cast<int64_t>(t) + c);
        if (x < 2) return;

        auto [facs, cof] = smooth_trial(x, B_smooth);
        if (cof > 1) {
            if (!force_full && cof > 65536ULL) {
                // Skip non-smooth shifted candidates with huge cofactors
                return;
            }
            if (cof > 1) {
                auto cf = factorize_u64(cof);
                for (const auto& kv : cf) {
                    if (!facs.empty() && facs.back().first == kv.first) {
                        facs.back().second += kv.second;
                    } else {
                        facs.push_back(kv);
                    }
                }
            }
        }

        uint64_t mp = 1;
        int total_exp = 0;
        double cost = 0.0;
        for (const auto& [p, e] : facs) {
            if (p > mp) mp = p;
            total_exp += e;
            // Weight prime cost: tiny primes very cheap, large primes cost ~bit_len/2
            double p_cost = (p <= 31) ? 0.4 : (p <= 256 ? 1.2 : (p <= 4096 ? 2.2 : 0.65 * bit_len(p)));
            cost += p_cost + 0.85 * static_cast<double>(e);
        }
        uint64_t ac = static_cast<uint64_t>(c < 0 ? -c : c);
        if (ac > 0) {
            cost += (prefer_exact ? 2.2 : 1.0) + 0.25 * static_cast<double>(bit_len(ac));
        }
        if (total_exp > 0) cost -= 0.5;

        SmoothCand sc;
        sc.shift_c = c;
        sc.core_x = x;
        sc.facs = std::move(facs);
        sc.max_prime = mp;
        sc.raw_cost = cost;
        cands.push_back(std::move(sc));
    };

    // Always evaluate exact c = 0
    eval_cand(0, true);
    // Scan shifted c = +1, -1, +2, -2, ... up to max_c
    int found_smooth = (!cands.empty() && cands[0].max_prime <= B_smooth) ? 1 : 0;
    for (int k = 1; k <= max_c; ++k) {
        eval_cand(k, false);
        eval_cand(-k, false);
        if (k >= 64 && found_smooth >= 4 && cands.size() >= 12) break;
        if (cands.size() >= 24 && k >= 128) break;
    }

    std::sort(cands.begin(), cands.end(), [](const SmoothCand& a, const SmoothCand& b) {
        return a.raw_cost < b.raw_cost;
    });
    if (cands.size() > 6) cands.resize(6);
    return cands;
}

// Core Module 2 JVASC + Exact-Div Rational-Ratio Compiler for a subset of targets
inline void compile_mult_subset_into_dag(
    const PuzzleData& pz,
    const std::vector<uint64_t>& subset_T,
    int max_c,
    bool prefer_exact,
    bool use_mdl_prefilter,
    uint64_t seed,
    ValueDag& vd,
    MultTelemetry& tel) {
    std::vector<uint64_t> T = subset_T;
    std::sort(T.begin(), T.end());
    T.erase(std::unique(T.begin(), T.end()), T.end());
    const int n = static_cast<int>(T.size());
    if (n == 0) return;

    // Optional hybrid MDL hub lock-in for large multiplicative hubs (e.g. scored_0477, scored_0488)
    std::unordered_set<uint64_t> handled_targets;
    if (use_mdl_prefilter && n >= 6) {
        auto hubs = discover_mdl_hubs(T, seed, 64, 16.0);
        std::vector<uint64_t> strong_hubs;
        for (const auto& h : hubs) {
            if (h.mdl >= 20.0 && h.hits.size() >= 3 && h.d >= 10000ULL) {
                // Avoid near-duplicate multiples
                bool dup = false;
                for (uint64_t sh : strong_hubs) {
                    if (sh == h.d || (sh > h.d && sh % h.d == 0) || (h.d > sh && h.d % sh == 0)) {
                        dup = true;
                        break;
                    }
                }
                if (!dup) {
                    strong_hubs.push_back(h.d);
                    if (strong_hubs.size() >= 3) break;
                }
            }
        }
        if (!strong_hubs.empty()) {
            // Build strong hubs compactly (factoring them if smooth!)
            std::unordered_set<uint64_t> want_h;
            for (uint64_t sh : strong_hubs) {
                auto scs = find_smooth_candidates(sh, pz.value_limit, 64, 4096, true);
                if (!scs.empty() && scs[0].max_prime <= 4096) {
                    std::vector<uint64_t> ps;
                    for (const auto& [p, e] : scs[0].facs) ps.push_back(p);
                    if (scs[0].shift_c != 0) {
                        uint64_t ac = static_cast<uint64_t>(scs[0].shift_c < 0 ? -scs[0].shift_c : scs[0].shift_c);
                        ps.push_back(ac);
                    }
                    vd.synth_small_batch(ps, want_h);
                    uint64_t cur = 1;
                    bool first = true;
                    for (const auto& [p, e] : scs[0].facs) {
                        for (int k = 0; k < e; ++k) {
                            if (first) {
                                cur = p;
                                first = false;
                            } else {
                                uint64_t nxt = 0;
                                if (safe_mul(cur, p, pz.value_limit, nxt)) {
                                    vd.insert_unchecked(nxt);
                                    cur = nxt;
                                }
                            }
                        }
                    }
                    vd.try_d1(sh);
                }
                if (!vd.has(sh)) vd.synth_number(sh, &want_h, 0);
            }
            // Immediately cover targets cleanly explained by strong_hubs (q * H +- r or exact-div)
            std::unordered_set<uint64_t> empty_w;
            for (uint64_t t : T) {
                auto ed = best_derivation_from_pool(t, vd, strong_hubs, true, pz.value_limit);
                if (ed.score <= 3.8) {
                    emit_derivation_edge(t, ed, vd, empty_w);
                    if (vd.has(t)) {
                        handled_targets.insert(t);
                        if (ed.type == DerivationEdge::Type::ExactDiv) tel.exact_div_edges++;
                    }
                }
            }
        }
    }

    // Build remaining target list
    std::vector<uint64_t> rem_T;
    for (uint64_t t : T) {
        if (!vd.has(t) && !handled_targets.count(t)) rem_T.push_back(t);
    }
    if (rem_T.empty()) return;

    // Step 1: Collect candidate shifted-smooth factorizations for each remaining target
    std::vector<std::vector<SmoothCand>> all_cands(rem_T.size());
    std::unordered_map<uint64_t, int> prime_freq;
    std::unordered_map<uint64_t, int> shift_freq;

    for (std::size_t i = 0; i < rem_T.size(); ++i) {
        all_cands[i] = find_smooth_candidates(rem_T[i], pz.value_limit, max_c, 4096, prefer_exact);
        std::unordered_set<uint64_t> seen_p;
        for (const auto& sc : all_cands[i]) {
            for (const auto& [p, e] : sc.facs) {
                if (seen_p.insert(p).second) prime_freq[p]++;
            }
            uint64_t ac = static_cast<uint64_t>(sc.shift_c < 0 ? -sc.shift_c : sc.shift_c);
            if (ac > 0) shift_freq[ac]++;
        }
    }

    // Step 2: Re-select the best SmoothCand per target using puzzle-wide shared prime & shift votes
    std::vector<SmoothCand> chosen(rem_T.size());
    std::unordered_map<uint64_t, int> used_prime_cnt;
    std::vector<uint64_t> need_smalls;
    std::unordered_set<uint64_t> bonus_pool;

    for (std::size_t i = 0; i < rem_T.size(); ++i) {
        double best_sc = 1e9;
        std::size_t best_k = 0;
        for (std::size_t k = 0; k < all_cands[i].size(); ++k) {
            const auto& sc = all_cands[i][k];
            double score = 0.0;
            for (const auto& [p, e] : sc.facs) {
                int freq = prime_freq[p];
                double nov = (vd.has(p) || freq >= 4) ? 0.15 : (freq >= 2 ? 0.65 : (p <= 128 ? 1.3 : 0.65 * bit_len(p)));
                score += nov + 0.85 * static_cast<double>(e);
            }
            uint64_t ac = static_cast<uint64_t>(sc.shift_c < 0 ? -sc.shift_c : sc.shift_c);
            if (ac > 0) {
                int sf = shift_freq[ac];
                score += (vd.has(ac) ? 0.9 : (sf >= 3 ? 1.2 : 1.5 + 0.2 * bit_len(ac)));
                if (prefer_exact) score += 0.9;
            }
            if (score < best_sc) {
                best_sc = score;
                best_k = k;
            }
        }
        chosen[i] = all_cands[i][best_k];
        if (chosen[i].max_prime <= 4096) {
            if (chosen[i].shift_c == 0) tel.exact_smooth_targets++;
            else tel.shifted_smooth_targets++;
        }
        for (const auto& [p, e] : chosen[i].facs) {
            used_prime_cnt[p]++;
            if (p <= 65536ULL) bonus_pool.insert(p);
        }
        uint64_t ac = static_cast<uint64_t>(chosen[i].shift_c < 0 ? -chosen[i].shift_c : chosen[i].shift_c);
        if (ac > 0 && ac <= 65536ULL) bonus_pool.insert(ac);
    }

    // Step 3: Register-lean upfront prime basis (top <= 12 highest-frequency primes <= 4096)
    // plus top <= 4 recurring shifts so peak registers stay well below 48!
    std::vector<std::pair<int, uint64_t>> ranked_primes;
    for (const auto& [p, cnt] : used_prime_cnt) {
        if (p <= 4096 && (cnt >= 2 || p <= 19)) {
            ranked_primes.push_back({cnt * 10 - bit_len(p), p});
        }
    }
    std::sort(ranked_primes.begin(), ranked_primes.end(), [](const auto& a, const auto& b) {
        return a.first > b.first;
    });
    for (int i = 0; i < std::min<int>(12, static_cast<int>(ranked_primes.size())); ++i) {
        need_smalls.push_back(ranked_primes[static_cast<std::size_t>(i)].second);
        tel.basis_primes++;
    }
    std::vector<std::pair<int, uint64_t>> ranked_shifts;
    for (const auto& [ac, cnt] : shift_freq) {
        if (ac >= 1 && ac <= 512 && cnt >= 3) ranked_shifts.push_back({cnt, ac});
    }
    std::sort(ranked_shifts.begin(), ranked_shifts.end(), [](const auto& a, const auto& b) {
        return a.first > b.first;
    });
    for (int i = 0; i < std::min<int>(4, static_cast<int>(ranked_shifts.size())); ++i) {
        need_smalls.push_back(ranked_shifts[static_cast<std::size_t>(i)].second);
    }
    vd.synth_small_batch(need_smalls, bonus_pool);

    // Step 4: Initialize JVASC factor multisets for all chosen smooth cores
    struct CoreState {
        uint64_t target = 0;
        uint64_t core_x = 0;
        int64_t shift_c = 0;
        bool done = false;
        std::map<uint64_t, int> factors;  // factor value -> multiplicity
    };
    std::vector<CoreState> cores(rem_T.size());
    for (std::size_t i = 0; i < rem_T.size(); ++i) {
        cores[i].target = rem_T[i];
        cores[i].core_x = chosen[i].core_x;
        cores[i].shift_c = chosen[i].shift_c;
        for (const auto& [p, e] : chosen[i].facs) {
            cores[i].factors[p] += e;
        }
    }

    // Track already-built large nodes (cores + targets) for Exact-Div Rational-Ratio & Affine shortcuts
    std::vector<uint64_t> built_large;
    std::unordered_set<uint64_t> built_set;
    for (uint64_t v : vd.vals) {
        if (v >= 256 && built_set.insert(v).second) built_large.push_back(v);
    }

    auto mark_core_done = [&](CoreState& cs) {
        cs.done = true;
        if (vd.has(cs.core_x) && cs.core_x >= 256 && built_set.insert(cs.core_x).second) {
            built_large.push_back(cs.core_x);
        }
        // Derive target T = core_x - shift_c
        if (!vd.has(cs.target)) {
            if (cs.shift_c != 0) {
                uint64_t ac = static_cast<uint64_t>(cs.shift_c < 0 ? -cs.shift_c : cs.shift_c);
                vd.synth_number(ac, &bonus_pool, 0);
            }
            if (!vd.try_d1(cs.target)) {
                vd.synth_number(cs.target, &bonus_pool, 0);
            }
        }
        if (vd.has(cs.target) && cs.target >= 256 && built_set.insert(cs.target).second) {
            built_large.push_back(cs.target);
        }
    };

    // Helper: try exact rational-ratio edge core_x = (B * p) / q from any built_large B
    auto try_rational_shortcut = [&](CoreState& cs, int max_extra_ops) -> bool {
        uint64_t best_B = 0, best_p = 1, best_q = 1;
        int best_cost = max_extra_ops + 1;
        for (uint64_t B : built_large) {
            uint64_t g = gcd_u64(B, cs.core_x);
            if (g < 32) continue;
            uint64_t p = cs.core_x / g;
            uint64_t q = B / g;
            if (p > 4096ULL || q > 4096ULL) continue;
            u128 Bp = static_cast<u128>(B) * p;
            if (Bp > pz.value_limit) continue;
            int c = (p == 1 ? 0 : (1 + (vd.has(p) ? 0 : (vd.is_d1(p) ? 1 : 3)))) +
                    (q == 1 ? 0 : (1 + (vd.has(q) ? 0 : (vd.is_d1(q) ? 1 : 3))));
            if (c < best_cost) {
                best_cost = c;
                best_B = B;
                best_p = p;
                best_q = q;
            }
        }
        if (best_B == 0) return false;
        uint64_t cur = best_B;
        if (best_p > 1) {
            vd.synth_number(best_p, &bonus_pool, 0);
            uint64_t prod = 0;
            if (safe_mul(best_B, best_p, pz.value_limit, prod)) {
                vd.insert_unchecked(prod);
                cur = prod;
            }
        }
        if (best_q > 1) {
            vd.synth_number(best_q, &bonus_pool, 0);
            uint64_t qv = 0;
            if (safe_div_exact(cur, best_q, pz.value_limit, qv)) {
                vd.insert_unchecked(qv);
                tel.exact_div_edges++;
            }
        }
        if (vd.has(cs.core_x)) {
            mark_core_done(cs);
            return true;
        }
        return false;
    };

    // Step 4b: Pairwise GCD Steiner Hub Extraction across all smooth cores!
    // Extract up to 4 high-compression GCD hubs G = gcd(core_i, core_j) dividing >= 3 cores,
    // synthesize G once, and contract G's prime factors out of every divisible core!
    {
        std::unordered_map<uint64_t, int> gcd_votes;
        const std::size_t nC = cores.size();
        for (std::size_t i = 0; i < nC; ++i) {
            for (std::size_t j = i + 1; j < nC; ++j) {
                uint64_t g = gcd_u64(cores[i].core_x, cores[j].core_x);
                if (g >= 256) gcd_votes[g]++;
            }
        }
        std::vector<std::pair<double, uint64_t>> gcd_ranked;
        for (const auto& [g, votes] : gcd_votes) {
            (void)votes;
            int div_cnt = 0;
            for (const auto& cs : cores) {
                if (cs.core_x % g == 0) div_cnt++;
            }
            if (div_cnt >= 2) {
                double sc = static_cast<double>(div_cnt - 1) * static_cast<double>(bit_len(g));
                gcd_ranked.push_back({sc, g});
            }
        }
        std::sort(gcd_ranked.begin(), gcd_ranked.end(), [](const auto& a, const auto& b) {
            return a.first > b.first;
        });

        int extracted = 0;
        for (const auto& [sc, g] : gcd_ranked) {
            (void)sc;
            if (extracted >= 4) break;
            if (vd.has(g)) continue;
            // Check how many cores currently contain ALL prime factors of g
            auto gfacs = factorize_u64(g);
            int fit_cnt = 0;
            for (const auto& cs : cores) {
                if (cs.done) continue;
                bool fits = true;
                for (const auto& [p, e] : gfacs) {
                    auto it = cs.factors.find(p);
                    if (it == cs.factors.end() || it->second < e) {
                        fits = false;
                        break;
                    }
                }
                if (fits) fit_cnt++;
            }
            if (fit_cnt < 2) continue;

            // Build g cleanly from its prime factors (reusing already-built primes)
            std::vector<uint64_t> flist;
            for (const auto& [p, e] : gfacs) {
                vd.synth_number(p, &bonus_pool, 0);
                for (int k = 0; k < e; ++k) flist.push_back(p);
            }
            if (!flist.empty()) {
                uint64_t cur = flist[0];
                for (std::size_t k = 1; k < flist.size(); ++k) {
                    uint64_t nxt = 0;
                    if (safe_mul(cur, flist[k], pz.value_limit, nxt)) {
                        vd.insert_unchecked(nxt);
                        cur = nxt;
                    }
                }
            }
            if (!vd.has(g)) continue;
            if (built_set.insert(g).second) built_large.push_back(g);
            tel.jvasc_contractions++;
            extracted++;

            // Replace g's prime factors with {g: 1} in every fitting core!
            for (auto& cs : cores) {
                if (cs.done) continue;
                bool fits = true;
                for (const auto& [p, e] : gfacs) {
                    auto it = cs.factors.find(p);
                    if (it == cs.factors.end() || it->second < e) {
                        fits = false;
                        break;
                    }
                }
                if (!fits) continue;
                for (const auto& [p, e] : gfacs) {
                    auto it = cs.factors.find(p);
                    it->second -= e;
                    if (it->second == 0) cs.factors.erase(it);
                }
                cs.factors[g] += 1;
            }
        }
    }

    // Step 5: Main JVASC (Bos-Coster / Max-Savings Factor-Pair Contraction) + Rational-Ratio Loop!
    int iter_guard = 0;
    while (iter_guard < 4000) {
        ++iter_guard;

        // 5a) Drain any immediately completable cores (0-op, 1-op, 2-factor product, or <= 2-op exact-div / affine!)
        bool progressed = true;
        while (progressed) {
            progressed = false;
            for (auto& cs : cores) {
                if (cs.done) continue;
                if (vd.has(cs.target) || vd.try_d1(cs.target)) {
                    mark_core_done(cs);
                    progressed = true;
                    continue;
                }
                if (vd.has(cs.core_x) || vd.try_d1(cs.core_x)) {
                    mark_core_done(cs);
                    progressed = true;
                    continue;
                }
                // Check total remaining factor count
                int fcnt = 0;
                uint64_t f1 = 0, f2 = 0;
                for (const auto& [f, e] : cs.factors) {
                    for (int k = 0; k < e; ++k) {
                        if (fcnt == 0) f1 = f;
                        else if (fcnt == 1) f2 = f;
                        ++fcnt;
                    }
                }
                if (fcnt == 1 && vd.has(f1)) {
                    mark_core_done(cs);
                    progressed = true;
                    continue;
                }
                if (fcnt == 2 && vd.has(f1) && vd.has(f2)) {
                    uint64_t prod = 0;
                    if (safe_mul(f1, f2, pz.value_limit, prod)) {
                        vd.insert_unchecked(prod);
                        mark_core_done(cs);
                        progressed = true;
                        continue;
                    }
                }
                // Check cheap exact-div rational shortcut (<= 2 ops) from already-built cores!
                if (fcnt >= 3 && try_rational_shortcut(cs, 2)) {
                    progressed = true;
                    continue;
                }
                // Check cheap exact-div / affine edge directly to cs.target from built_large!
                if (fcnt >= 3 && !built_large.empty()) {
                    auto ed = best_derivation_from_pool(cs.target, vd, built_large, true, pz.value_limit);
                    if (ed.score <= 2.1) {
                        emit_derivation_edge(cs.target, ed, vd, bonus_pool);
                        if (vd.has(cs.target)) {
                            if (ed.type == DerivationEdge::Type::ExactDiv) tel.exact_div_edges++;
                            mark_core_done(cs);
                            progressed = true;
                            continue;
                        }
                    }
                }
            }
        }

        // Count remaining undone cores
        int undone = 0;
        for (const auto& cs : cores) {
            if (!cs.done) ++undone;
        }
        if (undone == 0) break;

        // 5b) Bos-Coster / Max-Savings Factor-Pair Contraction across ALL remaining cores!
        // Only consider pairs (u, v) whose factors are ALREADY in V (or both <= 4096)
        struct PairHash {
            std::size_t operator()(const std::pair<uint64_t, uint64_t>& pr) const noexcept {
                return std::hash<uint64_t>{}(pr.first * 1315423911ULL ^ pr.second);
            }
        };
        std::unordered_map<std::pair<uint64_t, uint64_t>, int, PairHash> pair_occ;
        for (const auto& cs : cores) {
            if (cs.done) continue;
            std::vector<std::pair<uint64_t, int>> vec(cs.factors.begin(), cs.factors.end());
            for (std::size_t a = 0; a < vec.size(); ++a) {
                uint64_t fa = vec[a].first;
                int ea = vec[a].second;
                if (ea >= 2) {
                    u128 sq = static_cast<u128>(fa) * fa;
                    if (sq <= pz.value_limit) {
                        pair_occ[{fa, fa}] += (ea / 2);
                    }
                }
                for (std::size_t b = a + 1; b < vec.size(); ++b) {
                    uint64_t fb = vec[b].first;
                    int eb = vec[b].second;
                    u128 pr = static_cast<u128>(fa) * fb;
                    if (pr <= pz.value_limit) {
                        uint64_t lo = std::min(fa, fb);
                        uint64_t hi = std::max(fa, fb);
                        pair_occ[{lo, hi}] += std::min(ea, eb);
                    }
                }
            }
        }

        // Pick best pair maximizing (occurrences - cost_to_ensure_u_and_v)
        std::pair<uint64_t, uint64_t> best_pair{0, 0};
        double best_gain = 1.1;  // require >= 2 occurrences (or strong ready pair)
        for (const auto& [pr, occ] : pair_occ) {
            if (occ < 2) continue;
            uint64_t u = pr.first, v = pr.second;
            double pen = (vd.has(u) ? 0.0 : (vd.is_d1(u) ? 0.8 : 2.5)) +
                         (u == v ? 0.0 : (vd.has(v) ? 0.0 : (vd.is_d1(v) ? 0.8 : 2.5)));
            double gain = static_cast<double>(occ) - pen;
            if (gain > best_gain) {
                best_gain = gain;
                best_pair = pr;
            }
        }

        if (best_pair.first != 0) {
            uint64_t u = best_pair.first;
            uint64_t v = best_pair.second;
            vd.synth_number(u, &bonus_pool, 0);
            if (v != u) vd.synth_number(v, &bonus_pool, 0);
            uint64_t F = 0;
            if (safe_mul(u, v, pz.value_limit, F)) {
                vd.insert_unchecked(F);
                tel.jvasc_contractions++;
                if (F >= 256 && built_set.insert(F).second) built_large.push_back(F);
                // Replace all non-overlapping occurrences of (u, v) in every undone core with F!
                for (auto& cs : cores) {
                    if (cs.done) continue;
                    if (u == v) {
                        auto it = cs.factors.find(u);
                        if (it != cs.factors.end() && it->second >= 2) {
                            int pairs = it->second / 2;
                            it->second -= pairs * 2;
                            if (it->second == 0) cs.factors.erase(it);
                            cs.factors[F] += pairs;
                        }
                    } else {
                        auto itu = cs.factors.find(u);
                        auto itv = cs.factors.find(v);
                        if (itu != cs.factors.end() && itv != cs.factors.end()) {
                            int cnt = std::min(itu->second, itv->second);
                            itu->second -= cnt;
                            itv->second -= cnt;
                            if (itu->second == 0) cs.factors.erase(itu);
                            if (itv->second == 0) cs.factors.erase(itv);
                            cs.factors[F] += cnt;
                        }
                    }
                }
                continue;
            }
        }

        // 5c) No shared pair >= 2: finish the cheapest remaining core!
        // Compare (1) exact-div / affine from built_large vs (2) completing smallest factor multiset
        int best_ci = -1;
        double best_c_cost = 1e9;
        bool best_via_deriv = false;
        DerivationEdge best_deriv;

        for (int i = 0; i < static_cast<int>(cores.size()); ++i) {
            if (cores[static_cast<std::size_t>(i)].done) continue;
            const auto& cs = cores[static_cast<std::size_t>(i)];

            // Cost via factor completion
            int fcnt = 0;
            double fcost = 0.0;
            for (const auto& [f, e] : cs.factors) {
                fcnt += e;
                if (!vd.has(f)) fcost += static_cast<double>(vd.est_cost(f));
            }
            fcost += std::max(0, fcnt - 1);
            if (cs.shift_c != 0) {
                uint64_t ac = static_cast<uint64_t>(cs.shift_c < 0 ? -cs.shift_c : cs.shift_c);
                fcost += 1.0 + (vd.has(ac) ? 0.0 : 1.0);
            }
            if (fcost < best_c_cost) {
                best_c_cost = fcost;
                best_ci = i;
                best_via_deriv = false;
            }

            // Cost via exact-div / affine derivation from built_large
            if (!built_large.empty()) {
                auto ed = best_derivation_from_pool(cs.target, vd, built_large, true, pz.value_limit);
                if (ed.score < best_c_cost) {
                    best_c_cost = ed.score;
                    best_ci = i;
                    best_via_deriv = true;
                    best_deriv = ed;
                }
            }
        }

        if (best_ci < 0) break;
        auto& cs = cores[static_cast<std::size_t>(best_ci)];
        if (best_via_deriv) {
            if (best_deriv.type == DerivationEdge::Type::ExactDiv) tel.exact_div_edges++;
            emit_derivation_edge(cs.target, best_deriv, vd, bonus_pool);
            mark_core_done(cs);
        } else {
            // Synthesize any missing factors of cs and multiply them up
            std::vector<uint64_t> flist;
            for (const auto& [f, e] : cs.factors) {
                vd.synth_number(f, &bonus_pool, 0);
                for (int k = 0; k < e; ++k) flist.push_back(f);
            }
            if (!flist.empty()) {
                std::sort(flist.begin(), flist.end());
                uint64_t cur = flist[0];
                for (std::size_t k = 1; k < flist.size(); ++k) {
                    uint64_t nxt = 0;
                    if (safe_mul(cur, flist[k], pz.value_limit, nxt)) {
                        vd.insert_unchecked(nxt);
                        cur = nxt;
                    }
                }
            }
            mark_core_done(cs);
        }
    }
}

// Top-level Module 2 Cold Compiler (3-strategy portfolio + local polish)
inline CompileOutcome compile_mult_cold(
    const PuzzleData& pz,
    uint64_t seed,
    MultTelemetry& best_tel) {
    struct StratCfg {
        const char* name;
        int max_c;
        bool prefer_exact;
        bool use_mdl;
    };
    static constexpr StratCfg cfgs[3] = {
        {"M2_jvasc_shifted512", 512, false, false},
        {"M2_jvasc_exact_pref", 1024, true, false},
        {"M2_hybrid_hub_jvasc", 512, false, true},
    };

    CompileOutcome best;
    for (int s = 0; s < 3; ++s) {
        ValueDag vd;
        vd.init(pz);
        MultTelemetry tel;
        tel.winning_strategy = cfgs[s].name;

        compile_mult_subset_into_dag(
            pz, pz.targets, cfgs[s].max_c, cfgs[s].prefer_exact, cfgs[s].use_mdl,
            seed + static_cast<uint64_t>(s) * 17ULL, vd, tel);
        auto co = schedule_and_verify(pz, vd.vals, cfgs[s].name, false);
        if (is_better(co, best)) {
            best = std::move(co);
            best_tel = std::move(tel);
        }
    }

    if (best.valid) {
        best = polish_outcome(pz, best);
    }
    return best;
}

}  // namespace struct_inv
